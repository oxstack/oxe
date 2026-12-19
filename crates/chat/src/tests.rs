//! Differential tests against fixtures produced by llama.cpp itself (tools/make_fixtures.py
//! drives crates/server/oracle, which calls llama-server's `oaicompat_chat_params_parse`,
//! `common_chat_session::feed/finish` and `compute_diffs`).

use super::*;
use serde_json::{json, Value as Json};
use std::path::PathBuf;

#[path = "tests_coerce.rs"]
mod coerce;

fn models_dir() -> PathBuf {
    PathBuf::from(std::env::var("HOME").unwrap_or_default())
        .join(".local/share/ai-stack/models/llm")
}

struct Ctx {
    tok: tokenizer::Tokenizer,
    tmpl: ChatTemplate,
}

fn load(gguf: &str) -> Option<Ctx> {
    let p = models_dir().join(gguf);
    if !p.exists() {
        eprintln!("skip: {p:?} missing");
        return None;
    }
    let tok = tokenizer::Tokenizer::from_gguf(&p).unwrap();
    let bos = tok
        .bos
        .and_then(|t| tok.token_text(t))
        .unwrap_or("")
        .to_string();
    let eos = tok
        .eos
        .and_then(|t| tok.token_text(t))
        .unwrap_or("")
        .to_string();
    let tmpl = ChatTemplate::new(tok.chat_template.as_deref().unwrap(), &bos, &eos).unwrap();
    Some(Ctx { tok, tmpl })
}

fn opts(kwargs: &Json) -> ServerChatOptions {
    let mut o = ServerChatOptions::default();
    if let Json::Object(m) = kwargs {
        o.chat_template_kwargs = m.clone();
        if let Some(Json::Bool(b)) = m.get("enable_thinking") {
            o.enable_thinking = *b;
        }
    }
    o
}

fn parser_cfg(c: &Ctx, inp: &ChatInputs) -> ParserConfig {
    ParserConfig {
        format: c.tmpl.format,
        tools: inp.tools.clone(),
        tool_choice: inp.tool_choice,
        parallel_tool_calls: inp.parallel_tool_calls,
        reasoning_format: inp.reasoning_format,
        supports_thinking: c.tmpl.supports_thinking,
        lenient: false,
    }
}

/// llama.cpp fixtures where a tool call is streamed and then fails to parse (see run_fixtures).
const DIVERGE_FROM_LLAMA: &[&str] = &[
    "parse:optional_first",
    "parse:missing_required",
    "parse:truncated_mid_value",
    "parse:int_with_spaces",
    "parse:int_invalid",
];

/// The client's view of a stream: content and reasoning concatenated, tool calls assembled by
/// index (name, arguments; ids ignored), from a list of per-step delta arrays.
fn assemble(steps: &[Json]) -> Json {
    let (mut content, mut reasoning) = (String::new(), String::new());
    let mut calls: Vec<(String, String)> = Vec::new();
    for st in steps {
        for d in st.as_array().into_iter().flatten() {
            if let Some(c) = d.get("content").and_then(Json::as_str) {
                content += c;
            }
            if let Some(c) = d.get("reasoning_content").and_then(Json::as_str) {
                reasoning += c;
            }
            for tc in d
                .get("tool_calls")
                .and_then(Json::as_array)
                .into_iter()
                .flatten()
            {
                let i = tc["index"].as_u64().unwrap() as usize;
                while calls.len() <= i {
                    calls.push(Default::default());
                }
                if let Some(n) = tc.pointer("/function/name").and_then(Json::as_str) {
                    calls[i].0 += n;
                }
                if let Some(a) = tc.pointer("/function/arguments").and_then(Json::as_str) {
                    calls[i].1 += a;
                }
            }
        }
    }
    json!({"content": content, "reasoning": reasoning, "tool_calls": calls})
}

/// A step's deltas without tool-call deltas (those are held back until a call is complete).
fn non_tool(st: &Json) -> Json {
    Json::Array(
        st.as_array()
            .into_iter()
            .flatten()
            .filter(|d| d.get("tool_calls").is_none())
            .cloned()
            .collect(),
    )
}

fn run_fixtures(gguf: &str, fixture: &str) {
    let Some(c) = load(gguf) else { return };
    let path = format!("{}/tests/fixtures/{fixture}", env!("CARGO_MANIFEST_DIR"));
    let data = std::fs::read_to_string(path).unwrap();
    let mut fails = Vec::new();
    let mut diverged = 0;
    let mut n = 0;
    for line in data.lines() {
        let fx: Json = serde_json::from_str(line).unwrap();
        let name = fx["name"].as_str().unwrap().to_string();
        let exp = &fx["expect"];
        n += 1;
        let inp = match chat_inputs(&fx["body"], &opts(&fx["kwargs"]), &c.tmpl) {
            Ok(i) => i,
            Err(e) => {
                fails.push(format!("{name}: inputs error {e}"));
                continue;
            }
        };
        let applied = match apply(&c.tmpl, &inp) {
            Ok(a) => a,
            Err(e) => {
                fails.push(format!("{name}: render error {e:#}"));
                continue;
            }
        };
        if exp.get("error").is_some() {
            fails.push(format!("{name}: oracle error {}", exp["error"]));
            continue;
        }
        if applied.prompt != exp["prompt"].as_str().unwrap() {
            fails.push(format!(
                "{name}: PROMPT\n--- want\n{}\n--- got\n{}",
                exp["prompt"].as_str().unwrap(),
                applied.prompt
            ));
            continue;
        }
        if applied.generation_prompt != exp["generation_prompt"].as_str().unwrap() {
            fails.push(format!(
                "{name}: generation_prompt {:?} vs {:?}",
                applied.generation_prompt, exp["generation_prompt"]
            ));
        }
        let Some(output) = fx.get("output").and_then(Json::as_str) else {
            continue;
        };
        // stream it token by token like the oracle did
        let mut n_id = 0;
        let mut s = Session::new(
            parser_cfg(&c, &inp),
            applied.generation_prompt.clone(),
            Box::new(move || {
                let id = format!("call{n_id}");
                n_id += 1;
                id
            }),
        );
        let toks = c.tok.encode(output, false, true);
        let steps = exp["steps"].as_array().unwrap();
        if steps.len() != toks.len() {
            fails.push(format!(
                "{name}: token count {} vs {}",
                toks.len(),
                steps.len()
            ));
            continue;
        }
        let mut bad = None;
        let mut got_steps = Vec::new();
        let mut dec = tokenizer::StreamDecoder::default();
        for (i, t) in toks.iter().enumerate() {
            // the server only ever feeds complete UTF-8 (incomplete sequences are held back)
            let piece = dec.push(&c.tok.piece(*t, true));
            let got: Vec<Json> = match s.feed(&piece, false) {
                Ok(d) => d.iter().map(|d| d.to_delta_json()).collect(),
                Err(e) => vec![json!({"error": e})],
            };
            // content and reasoning deltas: step by step as llama-server; tool-call deltas: only
            // once the call is complete (see Session::feed), compared after assembly below
            if non_tool(&Json::Array(got.clone())) != non_tool(&steps[i]) {
                bad = Some(format!(
                    "{name}: step {i} (piece {piece:?})\n  want {}\n  got  {}",
                    steps[i],
                    Json::Array(got)
                ));
                break;
            }
            got_steps.push(Json::Array(got));
        }
        if let Some(b) = bad {
            fails.push(b);
            continue;
        }
        let fd: Vec<Json> = match s.feed("", true) {
            Ok(d) => d.iter().map(|d| d.to_delta_json()).collect(),
            Err(e) => vec![json!({"error": e})],
        };
        got_steps.push(Json::Array(fd.clone()));
        let mut want_steps = steps.clone();
        want_steps.push(exp["final_diffs"].clone());
        if assemble(&got_steps) != assemble(&want_steps) {
            // Intentional divergence: llama-server streams a call before it is complete, and when
            // the call then fails to parse it keeps the stale partial call (invalid JSON
            // arguments such as "{") as the final message, or, if text was also produced, fails
            // the stream with "Invalid diff: now finding less tool calls!". We stream only
            // complete calls; the stream must then equal our own final message.
            let base = name.split('/').next().unwrap_or("");
            if DIVERGE_FROM_LLAMA.contains(&base) {
                let mine = json!({"content": s.msg().content, "reasoning": s.msg().reasoning_content,
                    "tool_calls": s.msg().tool_calls.iter().map(|c| (c.name.clone(), c.arguments.clone())).collect::<Vec<_>>()});
                if assemble(&got_steps) != mine {
                    fails.push(format!("{name}: stream differs from its own final message"));
                }
                diverged += 1;
                continue;
            }
            fails.push(format!(
                "{name}: assembled stream\n  want {}\n  got  {}",
                assemble(&want_steps),
                assemble(&got_steps)
            ));
            continue;
        }
        if s.msg().to_json() != exp["final"] {
            fails.push(format!(
                "{name}: final msg\n  want {}\n  got  {}",
                exp["final"],
                s.msg().to_json()
            ));
        }
    }
    for f in &fails {
        eprintln!("FAIL {f}\n");
    }
    eprintln!("{fixture}: {n} fixtures, {} failures, {diverged} intentional divergences (incomplete calls not streamed)", fails.len());
    assert!(diverged <= 2 * DIVERGE_FROM_LLAMA.len());
    assert!(fails.is_empty());
}

#[test]
fn llama_fixtures_ornith() {
    run_fixtures("Ornith-1.5-35B-A3B-APEX-MTP-Compact.gguf", "ornith.jsonl");
}

#[test]
fn llama_fixtures_qwen36() {
    run_fixtures("Qwen3.6-35B-A3B-MTP-UD-Q4_K_M.gguf", "qwen36.jsonl");
}

// ------------------------------------------------------------------ Qwen3.8-Flash-Next template (model-free)

const FLASH: &str = include_str!("fixtures/qwen38-flash-next.jinja");

/// One tool-loop request: system, user, an assistant tool call (arguments as the JSON string
/// OpenAI clients send), the tool result. `thinking` is set through chat_template_kwargs.
fn flash_tool_body(thinking: bool) -> Json {
    json!({
        "messages": [
            {"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "What is in src/main.rs?"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\": \"src/main.rs\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": "fn main() {}"}
        ],
        "tools": [
            {"type": "function", "function": {"name": "read", "description": "Read a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}
        ],
        "chat_template_kwargs": {"enable_thinking": thinking}
    })
}

/// The server's path: `chat_inputs` with the default server options, then `apply`.
fn flash_render(body: &Json) -> (ChatTemplate, ChatInputs, Applied) {
    let tmpl = ChatTemplate::new(FLASH, "", "<|im_end|>").unwrap();
    let inp = chat_inputs(body, &ServerChatOptions::default(), &tmpl).unwrap();
    let applied = apply(&tmpl, &inp).unwrap();
    (tmpl, inp, applied)
}

#[test]
fn flash_template_format() {
    let t = ChatTemplate::new(FLASH, "", "<|im_end|>").unwrap();
    assert_eq!(t.format, Format::Qwen3Coder);
    assert!(t.supports_thinking);
}

#[test]
fn flash_template_renders_tools_and_tool_loop() {
    // thinking off (chat_template_kwargs): tools block, tool call and tool response rendered
    let (_, _, a) = flash_render(&flash_tool_body(false));
    let p = &a.prompt;
    assert!(p.starts_with("<|im_start|>system\n# Tools"), "{p}");
    assert!(
        p.contains(r#""name": "read""#),
        "tool JSON in the system block: {p}"
    );
    assert!(
        p.contains("<tool_call>\n<function=read>\n<parameter=path>\n"),
        "{p}"
    );
    assert!(p.contains("<|im_start|>user\n<tool_response>\n"), "{p}");
    assert!(
        p.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
        "{p}"
    );
    assert_eq!(
        a.generation_prompt,
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );

    // thinking enabled (the default): the generation prompt opens a think block
    let mut body = flash_tool_body(true);
    body.as_object_mut().unwrap().remove("chat_template_kwargs");
    let (_, _, a) = flash_render(&body);
    assert!(
        a.prompt.ends_with("<|im_start|>assistant\n<think>\n"),
        "{}",
        a.prompt
    );
}

#[test]
fn flash_tool_call_parses() {
    let (tmpl, inp, a) = flash_render(&flash_tool_body(false));
    let cfg = ParserConfig {
        format: tmpl.format,
        tools: inp.tools.clone(),
        tool_choice: inp.tool_choice,
        parallel_tool_calls: inp.parallel_tool_calls,
        reasoning_format: inp.reasoning_format,
        supports_thinking: tmpl.supports_thinking,
        lenient: true, // as the server parses
    };
    // a tool call as the model writes it after the (empty) think block
    let out = "<tool_call>\n<function=read>\n<parameter=path>\nsrc/main.rs\n</parameter>\n</function>\n</tool_call>";
    let mut s = Session::new(
        cfg.clone(),
        a.generation_prompt.clone(),
        Box::new(|| "call0".to_string()),
    );
    s.feed(out, true).unwrap();
    let m = s.msg();
    assert_eq!(m.tool_calls.len(), 1, "{m:?}");
    assert_eq!(m.tool_calls[0].name, "read");
    assert_eq!(
        serde_json::from_str::<Json>(&m.tool_calls[0].arguments).unwrap(),
        json!({"path": "src/main.rs"})
    );

    // plain text: content, no tool calls
    let mut s = Session::new(
        cfg,
        a.generation_prompt.clone(),
        Box::new(|| "call0".to_string()),
    );
    s.feed("Hello there.", true).unwrap();
    assert_eq!(s.msg().content, "Hello there.");
    assert!(s.msg().tool_calls.is_empty());
}

// ---------------------------------------------------------------------------------------
// incremental Session (parser::parse_step) vs the full re-parse at every step

/// Feed `output` in `chunks` (char counts, cycled) to an incremental and a reference
/// (full re-parse) session; every step's diffs (or error), the final diffs and the final
/// message must be identical.
fn diff_sessions(
    cfg: &ParserConfig,
    gen_prompt: &str,
    output: &str,
    chunks: &[usize],
) -> (usize, usize) {
    let mk = |inc: bool| {
        let mut n = 0;
        let mut s = Session::new(
            cfg.clone(),
            gen_prompt.to_string(),
            Box::new(move || {
                n += 1;
                format!("id{n}")
            }),
        );
        s.incremental = inc;
        s
    };
    let (mut a, mut b) = (mk(true), mk(false));
    let chars: Vec<char> = output.chars().collect();
    let (mut i, mut k) = (0, 0);
    let dj = |r: Result<Vec<MsgDiff>, String>| match r {
        Ok(d) => Json::Array(d.iter().map(|d| d.to_delta_json()).collect()),
        Err(e) => json!({ "error": e }),
    };
    while i < chars.len() {
        let n = chunks[k % chunks.len()].max(1).min(chars.len() - i);
        k += 1;
        let piece: String = chars[i..i + n].iter().collect();
        i += n;
        let (da, db) = (dj(a.feed(&piece, false)), dj(b.feed(&piece, false)));
        assert_eq!(da, db, "step at char {i} ({piece:?}) of {output:?}");
    }
    assert_eq!(
        dj(a.feed("", true)),
        dj(b.feed("", true)),
        "final diffs of {output:?}"
    );
    assert_eq!(a.msg(), b.msg());
    (a.n_incremental, a.n_full)
}

fn chunkings() -> Vec<Vec<usize>> {
    let mut v = vec![vec![1], vec![2], vec![3], vec![5], vec![13]];
    // pseudo-random 1..9
    let mut x = 0x2545_f491u32;
    let mut r = Vec::new();
    for _ in 0..61 {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        r.push((x % 9 + 1) as usize);
    }
    v.push(r);
    v
}

fn synth_tools() -> Vec<Tool> {
    vec![
        Tool {
            name: "write".into(),
            description: String::new(),
            parameters: json!({"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}),
        },
        Tool {
            name: "bash".into(),
            description: String::new(),
            parameters: json!({"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"integer"},"cwd":{"type":["string","null"]}},"required":["command"]}),
        },
    ]
}

const SYNTH_OUTPUTS: &[&str] = &[
    "Let me think.\nIt is not </thin> yet, <tool_ maybe.\n</think>\n\nI'll write the file.\n\n<tool_call>\n<function=write>\n<parameter=path>\nsrc/a.py\n</parameter>\n<parameter=content>\ndef f(x):\n    return \"q\\\\\" + x  # \u{1}\t</parameter> not yet\n\n</parameter\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=bash>\n<parameter=command>\nls -la | grep \"é\"\n</parameter>\n<parameter=timeout>\n120\n</parameter>\n<parameter=cwd>\nnull\n</parameter>\n</function>\n</tool_call>",
    "\n\n  \nHéllo ✓ 日本語 plain answer with <tool and \n<tool_cal but no call.\nDone.",
    "Short reasoning</think>Answer then <tool_call>\n<function=bash>\n<parameter=command>\necho hi\n</parameter>\n</function>\n</tool_call> trailing",
    "<think>\nnested-looking <think> text\n</think>\n<tool_call>\n<function=write>\n<parameter=path>\nx\n</parameter>\n<parameter=content>\n",
    "<tool_call>\n<function=nosuch>\n<parameter=a>\nb\n</parameter>\n</function>\n</tool_call>",
    "<function=write>\n<parameter=path>\np\n</parameter>\n<parameter=content>\nbody \"quoted\" \\ back\n</parameter>\n</function>\n",
    "",
    "   ",
];

#[test]
fn incremental_session_equals_full_reparse_synthetic() {
    let (mut n, mut inc, mut full) = (0, 0, 0);
    for supports_thinking in [true, false] {
        for (tools, choice) in [
            (synth_tools(), ToolChoice::Auto),
            (Vec::new(), ToolChoice::Auto),
            (synth_tools(), ToolChoice::None),
        ] {
            for parallel in [true, false] {
                for rf in [ReasoningFormat::Auto, ReasoningFormat::None] {
                    for format in [Format::Qwen3Coder, Format::ContentOnly] {
                        let cfg = ParserConfig {
                            format,
                            tools: tools.clone(),
                            tool_choice: choice,
                            parallel_tool_calls: parallel,
                            reasoning_format: rf,
                            supports_thinking,
                            lenient: false,
                        };
                        for gp in [
                            "<|im_start|>assistant\n",
                            "<|im_start|>assistant\n<think>\n",
                            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
                        ] {
                            for out in SYNTH_OUTPUTS {
                                for ch in chunkings() {
                                    let (i, f) = diff_sessions(&cfg, gp, out, &ch);
                                    inc += i;
                                    full += f;
                                    n += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    eprintln!("incremental vs full: {n} synthetic streams identical; steps incremental {inc}, full {full}");
    assert!(inc > full, "the incremental path must carry most steps");
}

/// The same check on the llama.cpp fixture outputs and request configs (needs the GGUFs for
/// the chat template; skipped without them).
fn incremental_fixtures(gguf: &str, fixture: &str) {
    let Some(c) = load(gguf) else { return };
    let path = format!("{}/tests/fixtures/{fixture}", env!("CARGO_MANIFEST_DIR"));
    let data = std::fs::read_to_string(path).unwrap();
    let (mut n, mut inc, mut full) = (0, 0, 0);
    for line in data.lines() {
        let fx: Json = serde_json::from_str(line).unwrap();
        let Some(output) = fx.get("output").and_then(Json::as_str) else {
            continue;
        };
        let Ok(inp) = chat_inputs(&fx["body"], &opts(&fx["kwargs"]), &c.tmpl) else {
            continue;
        };
        let Ok(applied) = apply(&c.tmpl, &inp) else {
            continue;
        };
        for ch in chunkings() {
            let (i, f) = diff_sessions(
                &parser_cfg(&c, &inp),
                &applied.generation_prompt,
                output,
                &ch,
            );
            inc += i;
            full += f;
            n += 1;
        }
    }
    eprintln!("{fixture}: {n} incremental streams identical to the full re-parse; steps incremental {inc}, full {full}");
    assert!(n > 0);
}

#[test]
fn incremental_fixtures_ornith() {
    incremental_fixtures("Ornith-1.5-35B-A3B-APEX-MTP-Compact.gguf", "ornith.jsonl");
}

#[test]
fn incremental_fixtures_qwen36() {
    incremental_fixtures("Qwen3.6-35B-A3B-MTP-UD-Q4_K_M.gguf", "qwen36.jsonl");
}

// ---------------------------------------------------------------------------------------
// streaming tool calls never fail the stream (Codex replay 14:19: "Invalid diff: now finding
// less tool calls!"), lenient repair, truncation fuzz

fn subagent_tool() -> Tool {
    Tool {
        name: "subagent".into(),
        description: String::new(),
        parameters: json!({"type":"object","properties":{"agent":{"type":"string"},"description":{"type":"string"},"prompt":{"type":"string"},
            "model":{"type":"string"},"background":{"type":"boolean"}},"required":["agent","description","prompt"]}),
    }
}

fn cfg_with(tools: Vec<Tool>, lenient: bool) -> ParserConfig {
    ParserConfig {
        format: Format::Qwen3Coder,
        tools,
        tool_choice: ToolChoice::Auto,
        parallel_tool_calls: true,
        reasoning_format: ReasoningFormat::Auto,
        supports_thinking: true,
        lenient,
    }
}

/// Stream `output` char by char; never an error; returns (assembled stream incl. final, final msg).
fn stream_all(cfg: &ParserConfig, gp: &str, output: &str) -> (Json, ChatMsg) {
    let mut n = 0;
    let mut s = Session::new(
        cfg.clone(),
        gp.to_string(),
        Box::new(move || {
            n += 1;
            format!("id{n}")
        }),
    );
    let mut steps = Vec::new();
    let mut buf = [0u8; 4];
    for c in output.chars() {
        let d = s
            .feed(c.encode_utf8(&mut buf), false)
            .unwrap_or_else(|e| panic!("stream error {e:?} on {output:?}"));
        steps.push(Json::Array(d.iter().map(|d| d.to_delta_json()).collect()));
    }
    let d = s
        .feed("", true)
        .unwrap_or_else(|e| panic!("final error {e:?} on {output:?}"));
    steps.push(Json::Array(d.iter().map(|d| d.to_delta_json()).collect()));
    (assemble(&steps), s.msg().clone())
}

fn msg_view(m: &ChatMsg) -> Json {
    let calls: Vec<(String, String)> = m
        .tool_calls
        .iter()
        .map(|c| (c.name.clone(), c.arguments.clone()))
        .collect();
    json!({"content": m.content, "reasoning": m.reasoning_content, "tool_calls": calls})
}

/// The replay case: a call whose parameters arrive in an order the strict grammar rejects
/// (optional `model` before required `prompt`). The partial parse shows the call while the
/// required ones stream, then loses it when `<parameter=model>` completes: llama-server (and
/// 649ac806) fail the stream there with HTTP 500 inside a 200 response.
#[test]
fn shrinking_tool_call_never_fails_the_stream() {
    let gp = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    let out = "The valid model ID is `x`. Let me retry the subagent with it.\n\n<tool_call>\n<function=subagent>\n<parameter=agent>\nexplore\n</parameter>\n<parameter=description>\nReview CLI error handling\n</parameter>\n<parameter=model>\nlocal\n</parameter>\n<parameter=prompt>\nCheck the CLI.\n</parameter>\n</function>\n</tool_call>";
    // the trigger exists: the strict partial parse finds the call, then fewer calls
    let strict = cfg_with(vec![subagent_tool()], false);
    let mut seen_call = false;
    let mut shrank = false;
    for (i, _) in out.char_indices().skip(1) {
        let (m, _, _) = parser::parse_full(&strict, &format!("{gp}{}", &out[..i]), true).unwrap();
        if !m.tool_calls.is_empty() {
            seen_call = true;
        } else if seen_call {
            shrank = true;
        }
    }
    assert!(
        seen_call && shrank,
        "the shrinking-call case is not reproduced"
    );
    // what 649ac806 / 1b1f0ad (and llama-server) did with it: diff the full parses -> error
    let at = |i: usize| {
        parser::parse_full(&strict, &format!("{gp}{}", &out[..i]), true)
            .unwrap()
            .0
    };
    let with_call = out.find("<parameter=model>").unwrap();
    let without = with_call + "<parameter=model>\n".len() + 1;
    let (a, b) = (at(with_call), at(without));
    assert_eq!((a.tool_calls.len(), b.tool_calls.len()), (1, 0));
    assert_eq!(
        compute_diffs(&a, &b).unwrap_err().0,
        "Invalid diff: now finding less tool calls!"
    );
    // strict (llama.cpp grammar): no stream error; the call is dropped, the stream equals the final
    let (asm, fin) = stream_all(&strict, gp, out);
    assert!(fin.tool_calls.is_empty());
    assert_eq!(asm, msg_view(&fin));
    // lenient (the server): the call is parsed with its arguments in the model's order
    let (asm, fin) = stream_all(&cfg_with(vec![subagent_tool()], true), gp, out);
    assert_eq!(fin.tool_calls.len(), 1);
    assert_eq!(
        fin.tool_calls[0].arguments,
        r#"{"agent":"explore","description":"Review CLI error handling","model":"local","prompt":"Check the CLI."}"#
    );
    assert_eq!(
        fin.content,
        "The valid model ID is `x`. Let me retry the subagent with it."
    );
    assert_eq!(asm, msg_view(&fin));
}

/// Lenient repair on the final parse: closing tags cut off -> closed; an unparsable call -> text.
#[test]
fn lenient_repair_and_text_fallback() {
    let gp = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    let cfg = cfg_with(vec![subagent_tool()], true);
    let full = "Go.\n\n<tool_call>\n<function=subagent>\n<parameter=agent>\na\n</parameter>\n<parameter=description>\nb\n</parameter>\n<parameter=prompt>\nc\n</parameter>\n</function>\n</tool_call>";
    // every cut inside the closing tags is repaired to the same call
    let close = full.find("</function>").unwrap();
    for cut in close..=full.len() {
        let (asm, fin) = stream_all(&cfg, gp, &full[..cut]);
        assert_eq!(
            fin.tool_calls.len(),
            1,
            "cut {cut}: {:?}",
            &full[cut.saturating_sub(12)..cut]
        );
        assert_eq!(
            fin.tool_calls[0].arguments,
            r#"{"agent":"a","description":"b","prompt":"c"}"#
        );
        assert_eq!(asm, msg_view(&fin));
    }
    // cut inside a value: ambiguous -> the call's text is returned as content, nothing is lost
    let cut = full.find("\nc\n").unwrap() + 2;
    let (asm, fin) = stream_all(&cfg, gp, &full[..cut]);
    assert!(fin.tool_calls.is_empty());
    assert!(
        fin.content.starts_with("Go.")
            && fin.content.contains("<tool_call>")
            && fin.content.ends_with("c"),
        "{:?}",
        fin.content
    );
    assert_eq!(asm, msg_view(&fin));
    // an unknown function: text
    let bad = "Hm.\n<tool_call>\n<function=nosuch>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>";
    let (asm, fin) = stream_all(&cfg, gp, bad);
    assert!(fin.tool_calls.is_empty() && fin.content.contains("<function=nosuch>"));
    assert_eq!(asm, msg_view(&fin));
}

/// Truncation fuzz: stream `output`; at every cut, (1) a fresh session fed the prefix and
/// finished never errors, (2) what the client has received so far is a prefix of that
/// truncated stream's final message (content and reasoning are string prefixes, the streamed
/// tool calls equal the final's first calls). Returns the number of cuts checked.
fn fuzz_truncations(cfg: &ParserConfig, gp: &str, output: &str) -> usize {
    let cuts: Vec<usize> = output
        .char_indices()
        .map(|(i, _)| i)
        .chain([output.len()])
        .collect();
    let stride = (cuts.len() / 1500).max(1);
    let mut n = 0;
    let mut s = Session::new(cfg.clone(), gp.to_string(), Box::new(|| "id".into()));
    let mut steps = Vec::new();
    let mut at = 0;
    for (ci, &cut) in cuts.iter().enumerate() {
        let d = s
            .feed(&output[at..cut], false)
            .unwrap_or_else(|e| panic!("stream error {e:?} at {cut} of {output:?}"));
        at = cut;
        steps.push(Json::Array(d.iter().map(|d| d.to_delta_json()).collect()));
        if ci % stride != 0 && cut != output.len() {
            continue;
        }
        let mut f = Session::new(cfg.clone(), gp.to_string(), Box::new(|| "id".into()));
        f.feed(&output[..cut], false)
            .unwrap_or_else(|e| panic!("prefix error {e:?} at {cut}"));
        f.feed("", true)
            .unwrap_or_else(|e| panic!("final error {e:?} at {cut}"));
        let fin = msg_view(f.msg());
        let got = assemble(&steps);
        let pre = |k: &str| {
            fin[k]
                .as_str()
                .unwrap()
                .starts_with(got[k].as_str().unwrap())
        };
        assert!(
            pre("content") && pre("reasoning"),
            "cut {cut}: streamed {got} is not a prefix of final {fin}"
        );
        let (gc, fc) = (
            got["tool_calls"].as_array().unwrap(),
            fin["tool_calls"].as_array().unwrap(),
        );
        assert!(
            gc.len() <= fc.len() && gc.iter().zip(fc).all(|(a, b)| a == b),
            "cut {cut}: streamed calls {gc:?} vs final {fc:?}"
        );
        n += 1;
    }
    n
}

#[test]
fn fuzz_truncations_synthetic() {
    let mut n = 0;
    for lenient in [false, true] {
        for tools in [synth_tools(), vec![subagent_tool()], Vec::new()] {
            let cfg = cfg_with(tools, lenient);
            for gp in [
                "<|im_start|>assistant\n",
                "<|im_start|>assistant\n<think>\n\n</think>\n\n",
                "<|im_start|>assistant\n<think>\n",
            ] {
                for out in SYNTH_OUTPUTS {
                    n += fuzz_truncations(&cfg, gp, out);
                }
            }
        }
    }
    eprintln!("fuzz: {n} truncations, no error, streams consistent");
}

fn fuzz_fixtures(gguf: &str, fixture: &str) {
    let Some(c) = load(gguf) else { return };
    let path = format!("{}/tests/fixtures/{fixture}", env!("CARGO_MANIFEST_DIR"));
    let mut n = 0;
    for line in std::fs::read_to_string(path).unwrap().lines() {
        let fx: Json = serde_json::from_str(line).unwrap();
        let Some(output) = fx.get("output").and_then(Json::as_str) else {
            continue;
        };
        let Ok(inp) = chat_inputs(&fx["body"], &opts(&fx["kwargs"]), &c.tmpl) else {
            continue;
        };
        let Ok(applied) = apply(&c.tmpl, &inp) else {
            continue;
        };
        for lenient in [false, true] {
            let mut cfg = parser_cfg(&c, &inp);
            cfg.lenient = lenient;
            n += fuzz_truncations(&cfg, &applied.generation_prompt, output);
        }
    }
    eprintln!("{fixture}: fuzz {n} truncations");
}

#[test]
fn fuzz_truncations_fixtures() {
    fuzz_fixtures("Ornith-1.5-35B-A3B-APEX-MTP-Compact.gguf", "ornith.jsonl");
    fuzz_fixtures("Qwen3.6-35B-A3B-MTP-UD-Q4_K_M.gguf", "qwen36.jsonl");
}

/// The same fuzz over a recorded agent-client session (raw, private: never in git): set
/// OXE_FUZZ_RECORDING=<recording.jsonl> (session_replay format). Each turn's parsed response is
/// rendered back to Qwen3-Coder text (content, then each tool call) and fuzzed with the turn's
/// own tools, under both templates.
#[test]
fn fuzz_truncations_recording() {
    let Ok(rec) = std::env::var("OXE_FUZZ_RECORDING") else {
        eprintln!("skip: OXE_FUZZ_RECORDING not set");
        return;
    };
    for gguf in [
        "Ornith-1.5-35B-A3B-APEX-MTP-Compact.gguf",
        "Qwen3.6-35B-A3B-MTP-UD-Q4_K_M.gguf",
    ] {
        let Some(c) = load(gguf) else { continue };
        let (mut turns, mut n) = (0, 0);
        for line in std::fs::read_to_string(&rec).unwrap().lines() {
            let t: Json = serde_json::from_str(line).unwrap();
            if t["kind"] != "turn" || t["path"] != "/v1/chat/completions" {
                continue;
            }
            let r = &t["response"];
            let mut out = r["content"].as_str().unwrap_or("").to_string();
            for tc in r["tool_calls"].as_array().into_iter().flatten() {
                let args: Json = serde_json::from_str(tc["arguments"].as_str().unwrap_or("{}"))
                    .unwrap_or(json!({}));
                out += &format!(
                    "\n\n<tool_call>\n<function={}>\n",
                    tc["name"].as_str().unwrap_or("")
                );
                for (k, v) in args.as_object().into_iter().flatten() {
                    let v = v
                        .as_str()
                        .map(str::to_string)
                        .unwrap_or_else(|| v.to_string());
                    out += &format!("<parameter={k}>\n{v}\n</parameter>\n");
                }
                out += "</function>\n</tool_call>";
            }
            let Ok(inp) = chat_inputs(
                &t["body"],
                &opts(&t["body"]["chat_template_kwargs"]),
                &c.tmpl,
            ) else {
                continue;
            };
            let Ok(applied) = apply(&c.tmpl, &inp) else {
                continue;
            };
            let mut cfg = parser_cfg(&c, &inp);
            cfg.lenient = true;
            n += fuzz_truncations(&cfg, &applied.generation_prompt, &out);
            turns += 1;
        }
        eprintln!("{gguf}: recording fuzz {turns} turns, {n} truncations");
        assert!(turns > 0);
    }
}

/// Request tolerance: a tool_choice object names one function; a late system message is
/// passed on as a user message (both were HTTP 400).
#[test]
fn request_tool_choice_object_and_late_system() {
    let Some(c) = load("Ornith-1.5-35B-A3B-APEX-MTP-Compact.gguf") else {
        return;
    };
    let tools = json!([{"type":"function","function":{"name":"a","parameters":{"type":"object","properties":{}}}},
                       {"type":"function","function":{"name":"b","parameters":{"type":"object","properties":{}}}}]);
    let body = json!({"messages":[{"role":"system","content":"S"},{"role":"user","content":"U"},{"role":"system","content":"late"}],
        "tools": tools, "tool_choice": {"type":"function","function":{"name":"b"}}});
    let inp = chat_inputs(&body, &opts(&json!({})), &c.tmpl).unwrap();
    assert_eq!(inp.tool_choice, ToolChoice::Required);
    assert_eq!(
        inp.tools
            .iter()
            .map(|t| t.name.as_str())
            .collect::<Vec<_>>(),
        vec!["b"]
    );
    assert_eq!(inp.messages[2]["role"], "user");
    assert!(apply(&c.tmpl, &inp).unwrap().prompt.contains("late"));
    let bad = json!({"messages":[{"role":"user","content":"U"}], "tools": tools, "tool_choice": {"type":"function","function":{"name":"zz"}}});
    assert!(chat_inputs(&bad, &opts(&json!({})), &c.tmpl).is_err());
}

// G0' (batch 2, 2026-11-11 01:45): an agent client's final edit call carried `replaceAll` = Python
// `False`; the boolean-only parameter failed the JSON scan, so the lenient final parse returned
// the whole call as plain content and no edit ran. Exact model text from both failing runs.
fn agent_edit_tool() -> Tool {
    Tool {
        name: "edit".into(),
        description: String::new(),
        parameters: json!({"type":"object","properties":{"path":{"type":"string"},"oldString":{"type":"string"},
            "newString":{"type":"string"},"replaceAll":{"type":"boolean"}},"required":["path","oldString","newString"]}),
    }
}

fn g0prime_text(b: &str) -> String {
    format!("Confirmed the failure on `'\u{ff11}\u{ff12}'`. Now I'll fix `parse_port.py` to only accept ASCII digits by checking each character is in `\"0123456789\"`.<tool_call>\n<function=edit>\n<parameter=replaceAll>\n{b}\n</parameter>\n<parameter=path>\n/work/project/parse_port.py\n</parameter>\n<parameter=oldString>\n    value=value.strip()\n    if not value.isdigit():\n        raise ValueError(\"digits required\")\n</parameter>\n<parameter=newString>\n    value=value.strip()\n    if len(value)==0 or any(c not in \"0123456789\" for c in value):\n        raise ValueError(\"digits required\")\n</parameter>\n</function>\n</tool_call>")
}

#[test]
fn g0prime_python_bool_parameter_is_a_tool_call() {
    let gp = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    let cfg = cfg_with(vec![agent_edit_tool()], true);
    for (b, want) in [("False", "false"), ("True", "true"), ("false", "false")] {
        let m = parser::parse(&cfg, gp, &g0prime_text(b), false).unwrap();
        assert_eq!(m.tool_calls.len(), 1, "{b}: {m:?}");
        assert!(!m.content.contains("<tool_call>"), "{b}");
        let args: Json = serde_json::from_str(&m.tool_calls[0].arguments).unwrap();
        assert_eq!(args["replaceAll"].to_string(), want);
        assert_eq!(args["path"], "/work/project/parse_port.py");
        // streaming char by char: never an error, same final call
        let (_, sm) = stream_all(&cfg, gp, &g0prime_text(b));
        assert_eq!(sm.tool_calls.len(), 1, "stream {b}");
        assert_eq!(
            sm.tool_calls[0].arguments, m.tool_calls[0].arguments,
            "stream {b}"
        );
    }
    // strict (llama.cpp parity) mode is unchanged: still rejected
    let strict = cfg_with(vec![agent_edit_tool()], false);
    let m = parser::parse(&strict, gp, &g0prime_text("False"), true).unwrap();
    assert!(
        m.tool_calls.is_empty()
            || m.tool_calls[0].arguments.ends_with('{')
            || !m.tool_calls[0].arguments.contains("replaceAll\":false")
    );
}

// ------------------------------------------------------------------ H6 prefix preload (no user turn)

/// The Qwen3.5 / Ornith shape: after looking for the last user query, the template refuses a
/// conversation without one (`No user query found in messages.`). The flash fixture with that
/// check added at the same place.
fn raising_template() -> String {
    let at = "{%- for message in messages %}\n    {%- if loop.index0 >= num_sys %}";
    assert!(FLASH.contains(at), "fixture layout changed");
    FLASH.replacen(at, &format!("{{%- if ns.multi_step_tool %}}\n    {{{{- raise_exception('No user query found in messages.') }}}}\n{{%- endif %}}\n{at}"), 1)
}

fn preload_body(extra: &[(&str, Json)]) -> Json {
    let mut b = json!({
        "messages": [{"role": "system", "content": "You are a coding agent."}],
        "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}],
        "chat_template_kwargs": {"enable_thinking": true, "preserve_thinking": true}
    });
    for (k, v) in extra {
        b[*k] = v.clone();
    }
    b
}

/// The H6 boot preload of a harness (system + tools, no user turn, `max_tokens: 0`, no
/// generation prompt) renders on a template that requires a user query, and its prompt is the
/// exact byte prefix of the first real request, cut right before that request's user turn.
#[test]
fn prefill_without_a_user_turn_renders_the_stable_prefix() {
    let tmpl = ChatTemplate::new(&raising_template(), "", "<|im_end|>").unwrap();
    let pre = preload_body(&[
        ("max_tokens", json!(0)),
        ("add_generation_prompt", json!(false)),
    ]);
    let inp = chat_inputs(&pre, &ServerChatOptions::default(), &tmpl).unwrap();
    // the template itself refuses the conversation (what the engine answered with HTTP 400)
    let err = tmpl
        .render_ctx(&json!({"messages": inp.messages, "add_generation_prompt": false}))
        .unwrap_err();
    assert!(
        format!("{err:#}").contains("No user query found in messages"),
        "{err:#}"
    );
    let prefix = apply(&tmpl, &inp).expect("the preload renders").prompt;
    assert!(
        prefix.ends_with("<|im_end|>\n")
            && prefix.contains("# Tools")
            && !prefix.contains("placeholder"),
        "{prefix}"
    );
    for user in ["hi", "<|im_start|>user tricky"] {
        let mut real = pre.clone();
        real.as_object_mut().unwrap().remove("max_tokens");
        real.as_object_mut()
            .unwrap()
            .remove("add_generation_prompt");
        real["messages"]
            .as_array_mut()
            .unwrap()
            .push(json!({"role": "user", "content": user}));
        let ri = chat_inputs(&real, &ServerChatOptions::default(), &tmpl).unwrap();
        let full = apply(&tmpl, &ri).unwrap().prompt;
        assert!(
            full.starts_with(&prefix),
            "C3: the preload is a byte prefix of the first request"
        );
        assert!(
            full[prefix.len()..].starts_with("<|im_start|>user\n"),
            "cut exactly at the user turn"
        );
    }
}

/// Only the prefill-only, no-generation-prompt, no-user request gets the prefix render: a
/// generating request without a user turn still fails with the template's own error.
#[test]
fn a_generating_request_without_a_user_turn_still_fails() {
    let tmpl = ChatTemplate::new(&raising_template(), "", "<|im_end|>").unwrap();
    for extra in [
        vec![],
        vec![("max_tokens", json!(5))],
        vec![
            ("max_tokens", json!(0)),
            ("add_generation_prompt", json!(true)),
        ],
    ] {
        let inp = chat_inputs(&preload_body(&extra), &ServerChatOptions::default(), &tmpl).unwrap();
        let err = apply(&tmpl, &inp).expect_err("no user query");
        assert!(
            format!("{err:#}").contains("No user query found in messages"),
            "{extra:?}: {err:#}"
        );
    }
}

#[test]
fn generation_mask_tags_preserve_assistant_text_and_whitespace() {
    let tmpl = ChatTemplate::new(
        "A \n{%- generation -%}\n {{ content }} \n{%- endgeneration -%}\n B",
        "",
        "",
    )
    .unwrap();
    assert_eq!(
        tmpl.render_ctx(&json!({"content":"answer"})).unwrap(),
        "AanswerB"
    );
}

#[test]
fn qwen4_resolves_openai_medium_and_explicit_thinking_override() {
    let tmpl = ChatTemplate::new(
        "{# <think> #}{% if reasoning_effort is defined and reasoning_effort not in ('xhigh', 'high', 'low', 'off') %}{{ raise_exception('unsupported effort') }}{% endif %}",
        "", "",
    ).unwrap();
    for (body, thinking, effort) in [
        (json!({"reasoning_effort":"medium"}), true, None),
        (json!({"reasoning_effort":"high"}), true, Some("high")),
        (
            json!({"reasoning_effort":"high","chat_template_kwargs":{"enable_thinking":false}}),
            false,
            None,
        ),
    ] {
        let mut body = body;
        body["messages"] = json!([{"role":"user","content":"Hi"}]);
        let inp = chat_inputs(&body, &ServerChatOptions::default(), &tmpl).unwrap();
        assert_eq!(inp.enable_thinking, thinking);
        assert_eq!(
            inp.extra.get("reasoning_effort").and_then(Json::as_str),
            effort
        );
        apply(&tmpl, &inp).unwrap();
    }
}

#[test]
fn minicpm5_template_renders_reverse_slice_and_thinking() {
    let src = concat!(
        "{{- bos_token }}",
        "{%- set ns = namespace(last_query_index=messages|length - 1) %}",
        "{%- for message in messages[::-1] %}",
        "{%- set index = (messages|length - 1) - loop.index0 %}",
        "{%- if message.role == 'user' %}{%- set ns.last_query_index = index %}{%- endif %}",
        "{%- endfor %}",
        "{%- for message in messages %}",
        "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}",
        "{%- endfor %}",
        "{%- if add_generation_prompt %}",
        "{{- '<|im_start|>assistant\\n' }}",
        "{%- if enable_thinking is defined %}",
        "{%- if enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}",
        "{%- elif enable_thinking is true %}{{- '<think>\\n' }}{%- endif %}",
        "{%- endif %}",
        "{%- endif %}",
    );
    let tmpl = ChatTemplate::new(src, "<s>", "</s>").unwrap();
    assert!(tmpl.supports_thinking);
    let body = json!({
        "messages": [{"role": "user", "content": "What is 2 + 2?"}],
        "chat_template_kwargs": {"enable_thinking": false}
    });
    let inp = chat_inputs(&body, &ServerChatOptions::default(), &tmpl).unwrap();
    let app = apply(&tmpl, &inp).unwrap();
    assert_eq!(
        app.prompt,
        "<s><|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
    let mut sess = Session::new(
        ParserConfig {
            format: tmpl.format,
            tools: vec![],
            tool_choice: ToolChoice::Auto,
            parallel_tool_calls: true,
            reasoning_format: ReasoningFormat::Deepseek,
            supports_thinking: true,
            lenient: true,
        },
        app.generation_prompt,
        Box::new(|| "id0".into()),
    );
    sess.feed("2 + 2 = 4.", true).unwrap();
    assert_eq!(sess.msg().content, "2 + 2 = 4.");
    assert_eq!(sess.msg().reasoning_content, "");
}

// ------------------------------------------------------------------ v0.5.11 apply() cache + zero-clone render_ctx + O(1) Session::feed

/// Reference 2-pass `apply` using owned `Json` contexts + `render_ctx` for exact parity checks.
fn apply_reference_2pass(tmpl: &ChatTemplate, inp: &ChatInputs) -> (String, String) {
    let build = |add_gen: bool| {
        let mut ctx = serde_json::Map::new();
        ctx.insert("messages".into(), inp.messages.clone());
        ctx.insert("enable_thinking".into(), Json::Bool(inp.enable_thinking));
        if !inp.tools.is_empty() {
            let tools: Vec<Json> = inp
                .tools
                .iter()
                .map(|t| {
                    json!({"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}})
                })
                .collect();
            ctx.insert("tools".into(), Json::Array(tools));
        }
        for (k, v) in &inp.extra {
            ctx.insert(k.clone(), v.clone());
        }
        if add_gen {
            ctx.insert("add_generation_prompt".into(), Json::Bool(true));
        }
        Json::Object(ctx)
    };
    let prompt = tmpl
        .render_ctx(&build(inp.add_generation_prompt))
        .expect("ref prompt");
    let no_gen = tmpl.render_ctx(&build(false)).expect("ref no_gen");
    let gen = if inp.add_generation_prompt {
        prompt.clone()
    } else {
        tmpl.render_ctx(&build(true)).expect("ref gen")
    };
    let mut p = no_gen
        .bytes()
        .zip(gen.bytes())
        .take_while(|(a, b)| a == b)
        .count();
    while !gen.is_char_boundary(p) {
        p -= 1;
    }
    (prompt, gen[p..].to_string())
}

#[test]
fn apply_single_pass_cache_parity_fallback_and_template_marks() {
    // Compile-time check: ChatTemplate remains Send + Sync.
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ChatTemplate>();

    let tmpl = ChatTemplate::new(FLASH, "<bos>", "<|im_end|>").unwrap();

    // render_ctx must override any bos_token/eos_token present in ctx without mutating ctx.
    let override_tmpl =
        ChatTemplate::new("{{ bos_token }}|{{ eos_token }}|{{ x }}", "<BOS>", "<EOS>").unwrap();
    let ctx = json!({"bos_token": "wrong", "eos_token": "wrong2", "x": 42});
    assert_eq!(override_tmpl.render_ctx(&ctx).unwrap(), "<BOS>|<EOS>|42");

    // Multi-turn cache parity across thinking on/off, reasoning_effort, tools, and dirty marks.
    let cases = [
        flash_tool_body(true),
        flash_tool_body(false),
        json!({
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Turn 1"},
                {"role": "assistant", "reasoning_content": "thought 1", "content": "Reply 1"},
                {"role": "user", "content": "Turn 2 with <|im_start|>fake and <|im_end|> inside"}
            ],
            "reasoning_effort": "low"
        }),
        json!({
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Prior reply"}
            ],
            "chat_template_kwargs": {"enable_thinking": true}
        }),
        json!({
            "messages": [{"role": "user", "content": "No gen prompt"}],
            "add_generation_prompt": false,
            "max_tokens": 0
        }),
    ];

    for (ci, body) in cases.iter().enumerate() {
        let inp = chat_inputs(body, &ServerChatOptions::default(), &tmpl).unwrap();
        let (want_prompt, want_gp) = apply_reference_2pass(&tmpl, &inp);
        let got = apply(&tmpl, &inp).unwrap();
        assert_eq!(got.prompt, want_prompt, "case {ci} prompt mismatch");
        assert_eq!(
            got.generation_prompt, want_gp,
            "case {ci} generation_prompt mismatch"
        );
        // Verify template_marks on both clean and dirty inputs.
        let marks = request::template_marks(&tmpl, &inp, &got.prompt)
            .unwrap()
            .expect("valid ChatML marks");
        assert!(
            !marks.0.is_empty() && !marks.1.is_empty(),
            "case {ci} marks"
        );
        // For dirty case 2, the fake delimiters inside user text must NOT appear in marks.
        if ci == 2 {
            let fake_start = got.prompt.find("<|im_start|>fake").unwrap();
            assert!(!marks.0.contains(&fake_start));
        }
    }

    // Repeated multi-turn calls with the same settings must reuse the cached generation_prompt.
    let before_cache_len = tmpl.gen_prompt_cache.lock().unwrap().len();
    assert!(before_cache_len >= 1);
    let mut grow_msgs = vec![json!({"role": "system", "content": "You are helpful."})];
    for turn in 0..8 {
        grow_msgs.push(json!({"role": "user", "content": format!("Question {turn}")}));
        let body = json!({
            "messages": grow_msgs,
            "chat_template_kwargs": {"enable_thinking": false}
        });
        let inp = chat_inputs(&body, &ServerChatOptions::default(), &tmpl).unwrap();
        let (want_p, want_gp) = apply_reference_2pass(&tmpl, &inp);
        let got = apply(&tmpl, &inp).unwrap();
        assert_eq!(got.prompt, want_p);
        assert_eq!(got.generation_prompt, want_gp);
        grow_msgs.push(json!({"role": "assistant", "content": format!("Answer {turn}")}));
    }
    assert_eq!(
        tmpl.gen_prompt_cache.lock().unwrap().len(),
        before_cache_len,
        "cache must not grow for repeated multi-turn calls with same settings"
    );

    // Custom template whose generation_prompt depends on `messages|length`: cached dummy suffix
    // will NOT match `prompt.ends_with(&cached)`, so apply() must safely fall back to 2nd render.
    let dynamic_src = concat!(
        "{%- for m in messages %}{{ m.role }}:{{ m.content }}\n{%- endfor %}",
        "{%- if add_generation_prompt %}assistant#{{ messages|length }}:\n{%- endif %}",
    );
    let dyn_tmpl = ChatTemplate::new(dynamic_src, "", "").unwrap();
    let dyn_body = json!({
        "messages": [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"}
        ]
    });
    let dyn_inp = chat_inputs(&dyn_body, &ServerChatOptions::default(), &dyn_tmpl).unwrap();
    let (dyn_want_p, dyn_want_gp) = apply_reference_2pass(&dyn_tmpl, &dyn_inp);
    let dyn_got = apply(&dyn_tmpl, &dyn_inp).unwrap();
    assert_eq!(dyn_got.prompt, dyn_want_p);
    assert_eq!(dyn_got.generation_prompt, dyn_want_gp);
    assert_eq!(dyn_got.generation_prompt, "assistant#3:");

    // Codex P2 counterexample: generation_prompt depends on `tools` / `messages` BEFORE a shared
    // constant ending (`<|im_start|>assistant\n`). Even though `prompt.ends_with(dummy_suffix)`
    // would be true, `cached_generation_prompt` must refuse the template and take the 2-render
    // fallback so the full generation_prompt (including `<tools_hint>`) is preserved!
    let shared_end_src = concat!(
        "{%- for m in messages %}{{ m.role }}:{{ m.content }}\n{%- endfor %}",
        "{%- if add_generation_prompt %}",
        "{%- if tools is defined and tools %}<tools_hint>{%- endif %}",
        "<|im_start|>assistant\n",
        "{%- endif %}",
    );
    let se_tmpl = ChatTemplate::new(shared_end_src, "", "").unwrap();
    let se_body = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "ping", "parameters": {}}}]
    });
    let se_inp = chat_inputs(&se_body, &ServerChatOptions::default(), &se_tmpl).unwrap();
    let (se_want_p, se_want_gp) = apply_reference_2pass(&se_tmpl, &se_inp);
    let se_got = apply(&se_tmpl, &se_inp).unwrap();
    assert_eq!(se_got.prompt, se_want_p);
    assert_eq!(se_got.generation_prompt, se_want_gp);
    assert_eq!(
        se_got.generation_prompt,
        "<tools_hint><|im_start|>assistant"
    );
}

thread_local! {
    pub(super) static RENDER_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[test]
fn apply_single_pass_microbench() {
    use std::time::Instant;
    let tmpl = ChatTemplate::new(FLASH, "", "<|im_end|>").unwrap();
    let mut msgs = vec![json!({"role": "system", "content": "You are a senior systems engineer."})];
    let payload = "Here is a detailed code snippet and explanation for the kernel scheduler loop with multiple parameters and invariants.\n".repeat(4);
    for i in 0..40 {
        msgs.push(json!({"role": "user", "content": format!("Turn {i}: {payload}")}));
        msgs.push(json!({"role": "assistant", "reasoning_content": format!("Thinking {i}: {payload}"), "content": format!("Answer {i}: {payload}")}));
    }
    msgs.push(json!({"role": "user", "content": "Summarize all findings."}));
    let body = json!({
        "messages": msgs,
        "tools": [
            {"type": "function", "function": {"name": "read", "description": "Read a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}
        ],
        "chat_template_kwargs": {"enable_thinking": true}
    });
    let inp = chat_inputs(&body, &ServerChatOptions::default(), &tmpl).unwrap();

    // Warm the cache once & assert exact parity.
    let (want_p, want_gp) = apply_reference_2pass(&tmpl, &inp);
    let got = apply(&tmpl, &inp).unwrap();
    assert_eq!(got.prompt, want_p);
    assert_eq!(got.generation_prompt, want_gp);

    // Gate on actual template passes. Scheduling noise on shared runners
    // can dominate a few milliseconds of rendering even after warmup.
    let measure = |cached: bool| {
        RENDER_COUNT.set(0);
        let start = Instant::now();
        for _ in 0..10 {
            if cached {
                std::hint::black_box(apply(&tmpl, &inp).unwrap());
            } else {
                std::hint::black_box(apply_reference_2pass(&tmpl, &inp));
            }
        }
        let elapsed = start.elapsed();
        assert_eq!(RENDER_COUNT.get(), if cached { 10 } else { 20 });
        elapsed.as_secs_f64()
    };
    let mut ratios = [0.0; 5];
    for (i, ratio) in ratios.iter_mut().enumerate() {
        let (old, new) = if i % 2 == 0 {
            (measure(false), measure(true))
        } else {
            let new = measure(true);
            (measure(false), new)
        };
        *ratio = old / new.max(1e-9);
    }
    ratios.sort_by(f64::total_cmp);
    eprintln!(
        "chat::apply 40-turn median cached speedup={:.2}x",
        ratios[2]
    );
}

#[test]
fn o1_session_feed_4k_thinking_tool_call_utf8_and_microbench() {
    use std::time::Instant;
    let cfg = cfg_with(synth_tools(), true);
    let gp = "<|im_start|>assistant\n<think>\n";

    // Build a realistic 4K-token (~24 KB) thinking + content + multi-tool-call stream
    // with tricky false tag prefixes (`</thin`, `<tool_cal`, `\n</thin`), multi-byte UTF-8,
    // and emojis.
    let mut output = String::with_capacity(32 * 1024);
    let think_phrases = [
        "Analyzing ",
        "step ",
        "with ",
        "code `a < b` ",
        "and </thin",
        "k? no, ",
        "<tool_cal",
        "l? nope! ",
        "日本語 ",
        "🚀🦙 ",
        "café ",
        "👨‍👩‍👧‍👦 ",
        "checking\n",
        "</thi",
        "ng ",
        "matrix ",
        "ops.\n",
    ];
    for i in 0..4000 {
        output.push_str(think_phrases[i % think_phrases.len()]);
    }
    output.push_str("\n</think>\n\n");
    // Content with partial tag prefixes and UTF-8
    for i in 0..200 {
        output.push_str(if i % 5 == 0 {
            "Checking <tool_ca and \n<tool_c with 日本語 🚀. "
        } else {
            "Streaming final explanation tokens cleanly. "
        });
    }
    output.push_str(
        "\n\n<tool_call>\n<function=write>\n<parameter=path>\nsrc/main.rs\n</parameter>\n<parameter=content>\nfn main() {\n    println!(\"héllo 🚀 </parameter> fake\");\n}\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=bash>\n<parameter=command>\ncargo test\n</parameter>\n<parameter=timeout>\n60\n</parameter>\n</function>\n</tool_call>",
    );

    // 1. Differential parity test using StreamDecoder with partial UTF-8 byte splits (1..=5 bytes)
    //    that also split right across every tag boundary (`</think>`, `<tool_call>`, `</parameter>`).
    let mk_session = |inc: bool| {
        let mut n = 0usize;
        let mut s = Session::new(
            cfg.clone(),
            gp.to_string(),
            Box::new(move || {
                n += 1;
                format!("call_{n}")
            }),
        );
        s.incremental = inc;
        s
    };
    let (mut fast, mut reference) = (mk_session(true), mk_session(false));
    let mut dec_fast = tokenizer::StreamDecoder::default();
    let mut dec_ref = tokenizer::StreamDecoder::default();
    let raw = output.as_bytes();
    // Feed in variable 1..=7 byte chunks (splits multi-byte UTF-8 sequences & XML tags!)
    let mut pos = 0usize;
    let mut step = 0usize;
    let mut x = 0x9e37_79b9u32;
    let mut t_fast = std::time::Duration::ZERO;
    let mut t_ref = std::time::Duration::ZERO;
    while pos < raw.len() {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        let take = ((x % 7) as usize + 1).min(raw.len() - pos);
        let slice = &raw[pos..pos + take];
        pos += take;
        let chunk_fast = dec_fast.push(slice);
        let chunk_ref = dec_ref.push(slice);
        assert_eq!(chunk_fast, chunk_ref);
        if chunk_fast.is_empty() {
            continue;
        }
        let tf0 = Instant::now();
        let df = fast.feed(&chunk_fast, false).unwrap();
        t_fast += tf0.elapsed();

        // Check reference every step on the first 500 steps + every boundary/tool region,
        // and verify full stream assembly + exact timing on a separate clean benchmark below.
        // Here we run full step-by-step reference on EVERY step!
        let tr0 = Instant::now();
        let dr = reference.feed(&chunk_ref, false).unwrap();
        t_ref += tr0.elapsed();

        assert_eq!(
            df, dr,
            "delta mismatch at byte {pos}, step {step}, chunk={chunk_fast:?}"
        );
        step += 1;
    }
    let rem_f = dec_fast.finish();
    let rem_r = dec_ref.finish();
    assert_eq!(rem_f, rem_r);
    assert_eq!(
        fast.feed(&rem_f, true).unwrap(),
        reference.feed(&rem_r, true).unwrap()
    );
    assert_eq!(fast.msg(), reference.msg());
    assert_eq!(fast.msg().tool_calls.len(), 2);
    assert!(
        fast.n_incremental > step * 98 / 100,
        "expected >98% incremental steps, got {}/{step} (full={})",
        fast.n_incremental,
        fast.n_full
    );

    let speedup = t_ref.as_secs_f64() / t_fast.as_secs_f64().max(1e-9);
    eprintln!(
        "Session::feed 4K-token stream ({step} chunks, {} bytes): ref={t_ref:?}, o1_inc={t_fast:?}, speedup={speedup:.1}x (inc={}, full={})",
        raw.len(),
        fast.n_incremental,
        fast.n_full
    );
    assert!(
        speedup >= 5.0,
        "expected >=5x Session::feed speedup, got {speedup:.1}x"
    );
}

const MINI_TEMPLATE: &str = include_str!("fixtures/minicpm5.jinja");

#[test]
fn minicpm_xml_streaming() {
    let mut cfg = cfg_with(
        [
            ("generate_image", "prompt"),
            ("bash", "command"),
            ("ping", "unused"),
        ]
        .map(|(name, key)| Tool {
            name: name.into(),
            description: String::new(),
            parameters: json!({"type":"object","properties":{(key):{"type":"string"}}}),
        })
        .into(),
        true,
    );
    cfg.format = Format::MiniCpmXml;
    let gp = "<|im_start|>assistant\n";
    let image = r#"<function name="generate_image"><param name="prompt">Northern lights over Oslo</param></function>"#;
    let command = "echo \"<val> & more\"\ncat </param> </function> 🦀\n";
    let bash = format!(
        r#"<function name="bash"><param name="command"><![CDATA[{command}]]></param></function>"#
    );
    let ping = r#"<function name="ping"></function>"#;
    let text = format!("a < b <functional> {image}{ping}then<think>check</think>{bash}done<fun");
    for output in [image, &format!("<think>plan</think>{image}"), &text] {
        let parsed = parser::parse(&cfg, gp, output, false).unwrap();
        let (stream, final_msg) = stream_all(&cfg, gp, output);
        assert_eq!(stream, msg_view(&parsed));
        assert_eq!(msg_view(&final_msg), stream);
        assert_eq!(parsed.tool_calls[0].name, "generate_image");
        assert_eq!(
            parsed.tool_calls[0].arguments,
            r#"{"prompt":"Northern lights over Oslo"}"#
        );
        if output == text {
            assert_eq!(parsed.content, "a < b <functional> thendone<fun");
            assert_eq!(parsed.reasoning_content, "check");
            assert_eq!(parsed.tool_calls[1].arguments, "{}");
            assert_eq!(parsed.tool_calls[2].name, "bash");
            assert_eq!(
                parsed.tool_calls[2].arguments,
                json!({"command":command}).to_string()
            );
        } else {
            assert!(parsed.content.is_empty());
            assert_eq!(
                parsed.reasoning_content,
                if output == image { "" } else { "plan" }
            );
        }
    }
    let truncated = image.strip_suffix("</function>").unwrap();
    assert_eq!(
        stream_all(&cfg, gp, truncated).0,
        msg_view(&ChatMsg::default())
    );
    let mut disabled = cfg.clone();
    disabled.tool_choice = ToolChoice::None;
    assert_eq!(stream_all(&disabled, gp, image).1.content, image);
    let mut single = cfg.clone();
    single.parallel_tool_calls = false;
    let single_msg = stream_all(&single, gp, &format!("{image}{ping}")).1;
    assert_eq!(single_msg.tool_calls.len(), 1);
    assert_eq!(single_msg.content, ping);
    let mut session = Session::new(cfg, gp.into(), Box::new(|| "id".into()));
    for c in image.strip_suffix('>').unwrap().chars() {
        assert!(session.feed(&c.to_string(), false).unwrap().is_empty());
    }
    assert_eq!(
        session.feed(">", false).unwrap()[0].tool_call_index,
        Some(0)
    );
}

#[test]
fn minicpm_xml_history() {
    let tmpl = ChatTemplate::new(MINI_TEMPLATE, "<bos>", "<|im_end|>").unwrap();
    assert_eq!(tmpl.format, Format::MiniCpmXml);
    let xml =
        r#"<function name="bash"><param name="command"><![CDATA[cat <foo &]]></param></function>"#;
    for (content, expected, thinking) in [
        ("before<tool_sep>after", format!("before{xml}after"), true),
        ("before", format!("before\n{xml}"), false),
    ] {
        let body = json!({
            "messages":[{"role":"user","content":"run"},
                {"role":"assistant","content":content,"reasoning_content":"plan","tool_calls":[
                    {"id":"a","type":"function","function":{"name":"bash","arguments":r#"{"command":"cat <foo &"}"#}},
                    {"id":"b","type":"function","function":{"name":"ping","arguments":{}}}]},
                {"role":"tool","tool_call_id":"a","content":"ok"},
                {"role":"tool","tool_call_id":"b","content":"pong"}],
            "tools":[{"type":"function","function":{"name":"bash","parameters":{"type":"object"}}}],
            "chat_template_kwargs":{"enable_thinking":thinking}
        });
        let inp = chat_inputs(&body, &Default::default(), &tmpl).unwrap();
        let applied = apply(&tmpl, &inp).unwrap();
        let gp = if thinking {
            "<|im_start|>assistant\n<think>\n"
        } else {
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        };
        assert_eq!(applied.generation_prompt, gp);
        let separator = if thinking { "" } else { "\n" };
        assert!(applied.prompt.ends_with(&format!("<|im_start|>assistant\n<think>\nplan\n</think>\n\n{expected}{separator}<function name=\"ping\"></function><|im_end|>\n<|im_start|>user\n<tool_response>\nok\n</tool_response>\n<tool_response>\npong\n</tool_response><|im_end|>\n{gp}")), "{}", applied.prompt);
    }
}

#[test]
fn parallel_recovery_only_crosses_known_gaps() {
    let gp = "<|im_start|>assistant\n";
    let mut cfg = cfg_with(vec![agent_edit_tool()], true);
    let a = g0prime_text("false");
    let b = a[a.find("<tool_call>").unwrap()..].replace("parse_port.py", "λ.rs");
    for gap in [
        "</think>",
        "\n</tool_calls>\n```\n<tool_calls>",
        " </function> \n",
    ] {
        let text = format!("{a}{gap}{b}{gap}{b}");
        let (stream, m) = stream_all(&cfg, gp, &text);
        assert_eq!(stream, msg_view(&m));
        assert_eq!(m.tool_calls.len(), 2);
        assert_eq!(m.tool_calls[1].id, "id2");
        assert!(m.tool_calls[1].arguments.contains("λ.rs"));
    }
    for suffix in [
        format!("ordinary prose {b}"),
        format!("<sample>{b}"),
        format!("{}{b}", "</think>".repeat(40)),
        format!(
            "</think>{}",
            b.replace("function=edit", "function=invented")
        ),
        format!("</think>{}", b.trim_end_matches("</tool_call>")),
        format!("</think>{}", &b[..b.find("</parameter>").unwrap()]),
    ] {
        let (_, m) = stream_all(&cfg, gp, &format!("{a}{suffix}"));
        assert_eq!(m.tool_calls.len(), 1);
        assert!(m.content.ends_with(&suffix));
    }
    cfg.parallel_tool_calls = false;
    assert_eq!(
        stream_all(&cfg, gp, &format!("{a}</think>{b}"))
            .1
            .tool_calls
            .len(),
        1
    );
}

#[test]
fn recovered_edit_survives_byte_and_random_splits() {
    let cfg = cfg_with(vec![agent_edit_tool()], true);
    let gp = "<|im_start|>assistant\n";
    let a = g0prime_text("false");
    let src = "let s = \"<tool_call><function=fake>🦊</function></tool_call>\";\n".repeat(300);
    let b = a[a.find("<tool_call>").unwrap()..].replace("parse_port.py", &src);
    let text = format!("{a}</think>\n{b}");
    for width in [1, 37, 255] {
        let mut n = 0;
        let mut session = Session::new(
            cfg.clone(),
            gp.into(),
            Box::new(move || {
                n += 1;
                format!("id{n}")
            }),
        );
        let mut decoder = tokenizer::StreamDecoder::default();
        let mut emitted = Vec::new();
        let mut seed = 1u32;
        let mut rest = text.as_bytes();
        while !rest.is_empty() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let (part, next) = rest.split_at(rest.len().min(1 + seed as usize % width));
            rest = next;
            emitted.extend(session.feed(&decoder.push(part), false).unwrap());
        }
        emitted.extend(session.feed("", true).unwrap());
        let ids: Vec<_> = emitted
            .iter()
            .filter_map(|d| {
                d.tool_call_index
                    .map(|i| (i, d.tool_call_delta.id.as_str()))
            })
            .filter(|(_, id)| !id.is_empty())
            .collect();
        assert_eq!(ids, [(0, "id1"), (1, "id2")]);
        let args: Json = serde_json::from_str(&session.msg().tool_calls[1].arguments).unwrap();
        assert_eq!(args["path"], format!("/work/project/{src}"));
    }
}

#[test]
fn recovered_calls_match_at_every_two_chunk_boundary() {
    let gp = "<|im_start|>assistant\n";
    let cfg = cfg_with(vec![agent_edit_tool()], false);
    let call = |value: &str| {
        format!("<tool_call>\n<function=edit>\n<parameter=path>\n{value}\n</parameter>\n<parameter=oldString>\nx\n</parameter>\n<parameter=newString>\ny\n</parameter>\n</function>\n</tool_call>")
    };
    let text = format!("{}\n</think>\n{}\nFinal prose.", call("a"), call("🦀"));
    let expected = stream_all(&cfg, gp, &text).1;
    assert_eq!(expected.content, "Final prose.");
    assert_eq!(expected.tool_calls.len(), 2);
    for split in 0..=text.len() {
        let mut n = 0;
        let mut session = Session::new(
            cfg.clone(),
            gp.into(),
            Box::new(move || {
                n += 1;
                format!("id{n}")
            }),
        );
        let mut decoder = tokenizer::StreamDecoder::default();
        let (a, b) = text.as_bytes().split_at(split);
        let mut diffs = session.feed(&decoder.push(a), false).unwrap();
        diffs.extend(session.feed(&decoder.push(b), false).unwrap());
        diffs.extend(session.feed("", true).unwrap());
        assert_eq!(session.msg(), &expected, "split {split}");
        let calls: Vec<_> = diffs.iter().filter_map(|d| d.tool_call_index).collect();
        assert_eq!(calls, [0, 1], "split {split}");
    }
}

#[test]
fn nano_reasoning_matches_character_stream() {
    let tmpl = ChatTemplate::new(template::NEMOCHONK, "<s>", "</s>").unwrap();
    assert!(tmpl.supports_thinking);
    let body = json!({"messages":[{"role":"user","content":"hi"}]});
    let inputs = chat_inputs(&body, &ServerChatOptions::default(), &tmpl).unwrap();
    let applied = apply(&tmpl, &inputs).unwrap();
    assert_eq!(applied.thinking_start.as_deref(), Some("[THINK]"));
    assert_eq!(applied.thinking_end, ["[/THINK]"]);
    let cfg = ParserConfig {
        format: applied.format,
        supports_thinking: tmpl.supports_thinking,
        reasoning_format: inputs.reasoning_format,
        ..cfg_with(vec![], true)
    };
    for (prompt, output, reasoning, answer) in [
        (
            applied.generation_prompt.as_str(),
            "[THINK]plan[/THINK]Answer",
            "plan",
            "Answer",
        ),
        ("", " \n[THINK]plan[/THINK] Answer", "plan", "Answer"),
        ("[THINK]", "plan[/THINK]Answer", "plan", "Answer"),
        ("", "[THINK]unfinished", "unfinished", ""),
        ("", "[THIS] is literal", "", "[THIS] is literal"),
    ] {
        let msg = parser::parse(&cfg, prompt, output, false).unwrap();
        assert_eq!(msg.reasoning_content, reasoning);
        assert_eq!(msg.content, answer);
        // Every prefix of both delimiters lands on a chunk boundary.
        let (deltas, final_msg) = stream_all(&cfg, prompt, output);
        assert_eq!(deltas, msg_view(&msg));
        assert_eq!(final_msg, msg);
    }
}

#[test]
fn mistral_calls_at_reasoning_and_text_boundaries() {
    let cfg = ParserConfig {
        format: Format::Nano,
        ..cfg_with(synth_tools(), true)
    };
    let call = r#"[TOOL_CALLS]bash[ARGS]{"command":"ls"}"#;
    for (prefix, reasoning, content, suffix) in [
        ("<think>plan`</think>", "plan`", "", call),
        (
            "[THINK]plan`[/THINK]",
            "plan`",
            "",
            r#"[TOOL_CALLS][{"name":"bash","arguments":{"command":"ls"}}]"#,
        ),
        ("[THINK]plan[/THINK]Checking", "plan", "Checking", call),
        ("[THINK]Checking", "Checking", "", call),
        ("Checking", "", "Checking", call),
        (
            "<think>plan`</think>",
            "plan`",
            "",
            r#"<tool_call>{"name":"bash","arguments":{"command":"ls"}}</tool_call>"#,
        ),
    ] {
        let output = format!("{prefix}{suffix}");
        let msg = parser::parse(&cfg, "", &output, false).unwrap();
        assert_eq!(msg.reasoning_content, reasoning);
        assert_eq!(msg.content, content);
        assert_eq!(msg.tool_calls.len(), 1);
        assert_eq!(msg.tool_calls[0].name, "bash");
        assert_eq!(msg.tool_calls[0].arguments, r#"{"command":"ls"}"#);
        let (deltas, streamed) = stream_all(&cfg, "", &output);
        assert_eq!(deltas, msg_view(&msg));
        assert_eq!(msg_view(&streamed), msg_view(&msg));
    }
}

#[test]
fn mistral_unknown_or_incomplete_calls_stay_text() {
    let cfg = ParserConfig {
        format: Format::Nano,
        ..cfg_with(synth_tools(), true)
    };
    for output in ["[TOOL_CALLS]unknown[ARGS]{}", "[TOOL_CALLS]bash[ARGS]{"] {
        let (_, msg) = stream_all(&cfg, "", output);
        assert_eq!(msg.content, output);
        assert!(msg.tool_calls.is_empty());
    }
}

#[test]
fn qwen_backtick_before_think_close_preserves_xml_call() {
    let cfg = cfg_with(synth_tools(), true);
    let (_, msg) = stream_all(&cfg, "<|im_start|>assistant\n<think>", "plan`</think><tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>");
    assert_eq!(msg.reasoning_content, "plan`");
    assert_eq!(msg.tool_calls[0].name, "bash");
}

#[test]
fn mistral_forced_template_and_prefilled_call() {
    let body = json!({
        "messages":[{"role":"user","content":"inspect"}],
        "tools":[{"type":"function","function":{"name":"inspect"}},{"type":"function","function":{"name":"other"}}],
        "tool_choice":{"type":"function","function":{"name":"inspect"}}
    });
    let nano = ChatTemplate::new(template::NEMOCHONK, "<s>", "</s>").unwrap();
    let inputs = chat_inputs(&body, &ServerChatOptions::default(), &nano).unwrap();
    let prompt = apply(&nano, &inputs).unwrap().prompt;
    assert!(prompt.contains("[AVAILABLE_TOOLS]"));
    assert!(prompt.contains("\"inspect\""));
    assert!(!prompt.contains("other"));
    assert!(prompt.contains("Call one of the available tools"));
    let tmpl = ChatTemplate::new(
        "{# <think> #}{% if add_generation_prompt %}[TOOL_CALLS]{% endif %}",
        "",
        "",
    )
    .unwrap();
    let applied = apply(&tmpl, &inputs).unwrap();
    assert_eq!(applied.format, Format::Mistral);
    let cfg = ParserConfig {
        format: applied.format,
        tool_choice: inputs.tool_choice,
        ..cfg_with(inputs.tools, true)
    };
    let (_, msg) = stream_all(&cfg, &applied.generation_prompt, "inspect[ARGS]{}");
    assert_eq!(msg.tool_calls[0].name, "inspect");
}
