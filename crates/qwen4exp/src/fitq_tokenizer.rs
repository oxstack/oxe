//! Native text-only Qwen4 tiktoken ranks. Never import checkpoint Python.
use crate::fitq_model::invalid;
use base64::{engine::general_purpose::STANDARD, Engine};
use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::{Error, Read, Result},
    path::Path,
};
use tokenizer::{gguf_meta::Meta, Tokenizer};

pub const CHAT: &str = r#"{%- if reasoning_effort is defined and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}{{ raise_exception('unsupported reasoning effort') }}{%- endif -%}
{%- set effort = reasoning_effort|default('high') if enable_thinking|default(true) else 'off' -%}
{{- '<|im_start|>system\nReasoning effort is set to ' ~ effort ~ '.' -}}
{%- if tools -%}
{{- '\n\n# Tools\n<tools>' -}}
{%- for tool in tools -%}{{- '\n' ~ (tool|tojson) -}}{%- endfor -%}
{{- '\n</tools>\n\nUse this format for a tool call, with one parameter block per argument.\n<tool_call>\n<function=name>\n<parameter=key>\nvalue\n</parameter>\n</function>\n</tool_call>' -}}
{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- for m in messages -%}
{%- if m.role not in ('system','assistant','user','tool') or (m.tool_calls and m.role != 'assistant') or m.content is not string -%}{{ raise_exception('expected a text message') }}{%- endif -%}
{%- if m.role == 'tool' -%}
{%- if loop.first or messages[loop.index0-1].role != 'tool' -%}{{- '<|im_start|>user' -}}{%- endif -%}
{{- '\n<tool_response>\n' ~ m.content ~ '\n</tool_response>' -}}
{%- if loop.last or messages[loop.index0+1].role != 'tool' -%}{{- '<|im_end|>\n' -}}{%- endif -%}
{%- else -%}
{{- '<|im_start|>' ~ m.role ~ '\n' -}}
{%- if m.role == 'assistant' -%}
{{- '<think>' ~ (m.reasoning_content|default('', true)|trim) ~ '</think>' ~ (m.content|trim) -}}
{%- for call in m.tool_calls -%}
{%- set fn = call.function -%}
{%- if fn.arguments is not mapping or '<' in fn.name or '>' in fn.name or '\n' in fn.name or '\r' in fn.name -%}{{ raise_exception('invalid tool call') }}{%- endif -%}
{{- '\n<tool_call>\n<function=' ~ fn.name ~ '>\n' -}}
{%- for k, v in fn.arguments.items() -%}
{%- if '<' in k or '>' in k or '\n' in k or '\r' in k -%}{{ raise_exception('invalid parameter name') }}{%- endif -%}
{{- '<parameter=' ~ k ~ '>\n' ~ (v if v is string else v|tojson) ~ '\n</parameter>\n' -}}
{%- endfor -%}
{{- '</function>\n</tool_call>' -}}
{%- endfor -%}
{%- else -%}{{- m.content -}}{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\n<think>' -}}{%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}{%- endif -%}"#;

fn read(path: &Path, max: u64) -> Result<String> {
    let mut data = String::new();
    File::open(path)?.take(max + 1).read_to_string(&mut data)?;
    if data.len() as u64 > max {
        return Err(invalid());
    }
    Ok(data)
}
pub fn load(dir: &Path) -> Result<Tokenizer> {
    const N: usize = 248320;
    let map = tokenizer::unicode::byte_to_cpt_table();
    let mut words = Vec::with_capacity(248044);
    let cfg: serde_json::Value = if dir.join("tiktoken.model").try_exists()? {
        let ranks = read(&dir.join("tiktoken.model"), 8 << 20)?;
        for (i, line) in ranks.lines().enumerate() {
            let (b, id) = line.split_once(' ').ok_or_else(invalid)?;
            if i >= 248044 || id.parse::<usize>().ok() != Some(i) || b.len() > 1024 {
                return Err(invalid());
            }
            let bytes = STANDARD.decode(b).map_err(Error::other)?;
            words.push(bytes.iter().map(|&b| map[b as usize]).collect::<String>());
        }
        serde_json::from_str(&read(&dir.join("tokenizer_config.json"), 1 << 20)?)?
    } else {
        // Qwen4 byte-level BPE exports use the same rank IDs. Rebuild
        // native splits below rather than applying a generic HF pre-tokenizer.
        let json: serde_json::Value =
            serde_json::from_str(&read(&dir.join("tokenizer.json"), 64 << 20)?)?;
        let model = &json["model"];
        let vocab = model["vocab"].as_object().ok_or_else(invalid)?;
        if model["type"] != "BPE" || vocab.len() != 248044 {
            return Err(invalid());
        }
        let alphabet: HashSet<_> = map.iter().copied().collect();
        words.resize(vocab.len(), String::new());
        for (word, id) in vocab {
            let i = id.as_u64().filter(|&i| i < 248044).ok_or_else(invalid)? as usize;
            if !words[i].is_empty()
                || word.is_empty()
                || word.len() > 1536
                || !word.chars().all(|c| alphabet.contains(&c))
            {
                return Err(invalid());
            }
            words[i].clone_from(word);
        }
        let mut decoder = serde_json::Map::new();
        for entry in json["added_tokens"].as_array().ok_or_else(invalid)? {
            let id = entry["id"]
                .as_u64()
                .filter(|i| (248044..N as u64).contains(i))
                .ok_or_else(invalid)?;
            if decoder.insert(id.to_string(), entry.clone()).is_some() {
                return Err(invalid());
            }
        }
        serde_json::json!({"added_tokens_decoder":decoder})
    };
    let mut tokens = Vec::with_capacity(N);
    let mut seen = HashSet::with_capacity(N);
    let mut merges = Vec::new();
    for word in words {
        // tiktoken scores a pair by the concatenated byte string's rank.
        // Preserve rank order across all valid splits of that string.
        for (j, _) in word.char_indices().skip(1) {
            let (l, r) = word.split_at(j);
            if seen.contains(l) && seen.contains(r) {
                if merges.len() >= 2_000_000 {
                    return Err(invalid());
                }
                merges.push(Meta::Str(format!("{l} {r}")));
            }
        }
        if word.is_empty() || !seen.insert(word.clone()) {
            return Err(invalid());
        }
        tokens.push(Meta::Str(word));
    }
    if tokens.len() != 248044 || map.iter().any(|c| !seen.contains(&c.to_string())) {
        return Err(invalid());
    }
    let mut types = vec![Meta::Int(1); tokens.len()];
    tokens.resize(N, Meta::Str(String::new()));
    types.resize(N, Meta::Int(5));
    for (id, v) in cfg["added_tokens_decoder"]
        .as_object()
        .ok_or_else(invalid)?
    {
        let i = id
            .parse::<usize>()
            .ok()
            .filter(|i| (248044..N).contains(i))
            .ok_or_else(invalid)?;
        let word = v["content"]
            .as_str()
            .filter(|x| !x.is_empty() && x.len() <= 256)
            .ok_or_else(invalid)?;
        if !seen.insert(word.to_owned()) || types[i].as_i64() != Some(5) {
            return Err(invalid());
        }
        tokens[i] = Meta::Str(word.into());
        types[i] = Meta::Int(3);
    }
    for (id, s) in [
        (248044, "<|endoftext|>"),
        (248045, "<|im_start|>"),
        (248046, "<|im_end|>"),
        (248068, "<think>"),
        (248069, "</think>"),
    ] {
        if tokens[id].as_str() != Some(s) {
            return Err(invalid());
        }
    }
    drop(seen);
    let md = HashMap::from([
        ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Meta::Str("qwen4".into())),
        ("tokenizer.ggml.tokens".into(), Meta::Array(tokens)),
        ("tokenizer.ggml.token_type".into(), Meta::Array(types)),
        ("tokenizer.ggml.merges".into(), Meta::Array(merges)),
        ("tokenizer.ggml.bos_token_id".into(), Meta::Int(248044)),
        ("tokenizer.ggml.eos_token_id".into(), Meta::Int(248044)),
        ("tokenizer.ggml.eot_token_id".into(), Meta::Int(248046)),
        ("tokenizer.ggml.padding_token_id".into(), Meta::Int(248044)),
        ("tokenizer.chat_template".into(), Meta::Str(CHAT.into())),
    ]);
    Tokenizer::from_metadata(&md).map_err(Error::other)
}

#[test]
fn standalone_json_ranks() -> Result<()> {
    use serde_json::{json, Value};
    let dir = tempfile::tempdir()?;
    let source = dir.path();
    // A complete byte alphabet and synthetic rank IDs exercise the native
    // tokenizer without using checkpoint files or loading inference weights.
    let alphabet = tokenizer::unicode::byte_to_cpt_table();
    let mut vocab = serde_json::Map::new();
    for (i, c) in alphabet.iter().enumerate() {
        vocab.insert(c.to_string(), json!(i));
    }
    for i in 256..248044 {
        vocab.insert(format!("x{i}"), json!(i));
    }
    let specials = [
        (248044, "<|endoftext|>"),
        (248045, "<|im_start|>"),
        (248046, "<|im_end|>"),
        (248068, "<think>"),
        (248069, "</think>"),
    ]
    .map(|(id, content)| json!({"id":id,"content":content,"special":true}));
    let mut tokenizer = json!({"model":{"type":"BPE"},"added_tokens":specials});
    tokenizer["model"]["vocab"] = Value::Object(vocab);
    std::fs::write(
        source.join("tokenizer.json"),
        serde_json::to_vec(&tokenizer)?,
    )?;
    drop(tokenizer);
    std::fs::write(source.join("tokenizer_config.json"), "{}")?;
    let tok = load(source)?;
    assert_eq!(tok.token_id("</think>"), Some(248069));
    Ok(())
}
