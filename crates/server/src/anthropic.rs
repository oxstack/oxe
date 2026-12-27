//! Anthropic Messages wire format over the native chat template and incremental parser.
use crate::generate::GenResult;
use serde_json::{json, Value as Json};

pub fn is_messages(path: &str) -> bool {
    matches!(path, "/v1/messages" | "/v1/messages/count_tokens")
}

pub fn error(code: u16, message: &str) -> Json {
    let kind = match code {
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        429 | 502..=504 | 529 => "overloaded_error",
        500.. => "api_error",
        _ => "invalid_request_error",
    };
    json!({"type":"error","error":{"type":kind,"message":message}})
}

fn field<'a>(v: &'a Json, key: &str) -> Result<&'a str, String> {
    v[key]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| format!("expected non-empty string for {key}"))
}

fn text(v: &Json) -> Result<String, String> {
    if let Some(s) = v.as_str() {
        return Ok(s.into());
    }
    let mut parts = Vec::new();
    for b in v.as_array().ok_or("expected string or text blocks")? {
        if b["type"] != "text" {
            return Err("expected a text block".into());
        }
        parts.push(b["text"].as_str().ok_or("expected text string")?);
    }
    Ok(parts.join("\n"))
}

fn collect_blocks(m: &Json) -> Result<(&str, Vec<Json>), String> {
    let role = field(m, "role")?;
    if !matches!(role, "user" | "assistant") {
        return Err("expected user or assistant role".into());
    }
    let content = &m["content"];
    if let Some(s) = content.as_str() {
        return Ok((role, vec![json!({"type": "text", "text": s})]));
    }
    let blocks = content
        .as_array()
        .filter(|a| !a.is_empty())
        .ok_or("expected content string or non-empty blocks")?;
    Ok((role, blocks.clone()))
}

fn turn(role: &str, blocks: &[Json], out: &mut Vec<Json>) -> Result<(), String> {
    let mut body = String::new();
    let mut reasoning = String::new();
    let mut calls = Vec::new();
    let before = out.len();
    for b in blocks {
        match field(b, "type")? {
            "text" => body.push_str(b["text"].as_str().ok_or("expected text string")?),
            "thinking" if role == "assistant" => {
                reasoning.push_str(b["thinking"].as_str().ok_or("expected thinking string")?)
            }
            "tool_use" if role == "assistant" => {
                if !b["input"].is_object() {
                    return Err("tool input must be an object".into());
                }
                calls.push(json!({
                    "type": "function",
                    "id": field(b, "id")?,
                    "function": {
                        "name": field(b, "name")?,
                        "arguments": b["input"].to_string()
                    }
                }));
            }
            "tool_result" if role == "user" => {
                if !body.is_empty() {
                    out.push(json!({"role":"user","content":std::mem::take(&mut body)}));
                }
                let result = b.get("content").map(text).transpose()?.unwrap_or_default();
                out.push(
                    json!({"role":"tool","tool_call_id":field(b,"tool_use_id")?,"content":result}),
                );
            }
            kind => return Err(format!("unsupported {role} content block: {kind}")),
        }
    }
    if out.len() == before || !body.is_empty() {
        let mut msg = json!({"role":role,"content":body});
        if !reasoning.is_empty() {
            msg["reasoning_content"] = reasoning.into();
        }
        if !calls.is_empty() {
            msg["tool_calls"] = calls.into();
        }
        out.push(msg);
    }
    Ok(())
}

pub(crate) fn translate(b: &Json, count: bool) -> Result<Json, String> {
    marks(b)?;
    let mut chat = json!({"model":field(b,"model")?});
    if !count {
        chat["max_tokens"] = b["max_tokens"]
            .as_i64()
            .filter(|n| *n > 0)
            .ok_or("max_tokens must be a positive integer")?
            .into();
        for key in ["priority", "service_tier", "oxe_fast", "oxe_mode"] {
            if let Some(value) = b.get(key) {
                chat[key] = value.clone();
            }
        }
        for key in [
            "temperature",
            "top_p",
            "top_k",
            "repetition_penalty",
            "stream",
            "stop_sequences",
            "verify",
            "exactness",
        ] {
            if let Some(v) = b.get(key) {
                let valid = match key {
                    "repetition_penalty" => v
                        .as_f64()
                        .is_some_and(|x| (x as f32).is_finite() && (x as f32) > 0.),
                    "stream" | "verify" | "exactness" => v.is_boolean(),
                    "top_k" => v.as_u64().is_some_and(|n| n <= i32::MAX as u64),
                    "stop_sequences" => v.as_array().is_some_and(|a| {
                        a.iter().all(|s| s.as_str().is_some_and(|s| !s.is_empty()))
                    }),
                    _ => v.as_f64().is_some_and(|f| (0.0..=1.0).contains(&f)),
                };
                if !valid {
                    return Err(format!("invalid {key}"));
                }
                chat[if key == "stop_sequences" { "stop" } else { key }] = v.clone();
            }
        }
    }
    let mut messages = Vec::new();
    if let Some(s) = b.get("system") {
        messages.push(json!({"role":"system","content":text(s)?}));
    }
    let raw_messages = b["messages"]
        .as_array()
        .filter(|a| !a.is_empty())
        .ok_or("messages must be a non-empty array")?;
    let mut merged: Vec<(&str, Vec<Json>)> = Vec::new();
    for m in raw_messages {
        let (role, mut blocks) = collect_blocks(m)?;
        if let Some((prev_role, prev_blocks)) = merged.last_mut() {
            if *prev_role == role {
                prev_blocks.append(&mut blocks);
                continue;
            }
        }
        merged.push((role, blocks));
    }
    if merged.last().map(|(role, _)| *role) == Some("assistant") {
        return Err(
            "assistant message prefill is not supported; the last message must have role \"user\""
                .into(),
        );
    }
    for (role, blocks) in &merged {
        turn(role, blocks, &mut messages)?;
    }
    chat["messages"] = messages.into();
    let enabled = match b.get("thinking") {
        None => false,
        Some(t) => match field(t, "type")? {
            "disabled" => false,
            "enabled" => {
                let budget = t["budget_tokens"]
                    .as_i64()
                    .filter(|n| *n > 0)
                    .ok_or("budget_tokens must be a positive integer")?;
                if chat["max_tokens"]
                    .as_i64()
                    .is_some_and(|limit| budget >= limit)
                {
                    return Err("budget_tokens must be less than max_tokens".into());
                }
                chat["thinking_budget"] = budget.into();
                true
            }
            _ => return Err("invalid thinking type".into()),
        },
    };
    chat["chat_template_kwargs"] = json!({"enable_thinking":enabled});
    if let Some(tools) = b.get("tools") {
        // Use input_schema as the shared chat parameters for rendering and tool drafts.
        let mut defs = Vec::new();
        for t in tools.as_array().ok_or("expected tools array")? {
            if !t["input_schema"].is_object() {
                return Err("expected input_schema object".into());
            }
            defs.push(json!({
                "type": "function",
                "function": {
                    "name": field(t, "name")?,
                    "description": t["description"].as_str().unwrap_or(""),
                    "parameters": t["input_schema"]
                }
            }));
        }
        chat["tools"] = defs.into();
    }
    if let Some(c) = b.get("tool_choice") {
        chat["tool_choice"] = match c.as_str().or_else(|| c["type"].as_str()) {
            Some("auto") => json!("auto"),
            Some("any") => json!("required"),
            Some("none") => json!("none"),
            Some("tool") => json!({"type":"function","function":{"name":field(c,"name")?}}),
            _ => return Err("invalid tool_choice".into()),
        };
        if c["disable_parallel_tool_use"] == true {
            chat["parallel_tool_calls"] = false.into();
        }
    }
    Ok(chat)
}

/// An input location, never a client-supplied token offset. Preserve the
/// existing native template (including its order of tools and system text).
#[derive(Debug, Clone, Copy, PartialEq)]
enum Mark {
    Tool(usize),
    System(usize),
    Content(usize, usize),
}

fn marks(b: &Json) -> Result<Vec<Mark>, String> {
    let mut out = Vec::new();
    let mut visit = |block: &Json, mark| -> Result<(), String> {
        if let Some(c) = block.get("cache_control") {
            if c["type"] != "ephemeral" || c.get("ttl").is_some_and(|v| v != "5m" && v != "1h") {
                return Err("expected ephemeral cache_control".into());
            }
            if out.len() == 4 {
                return Err("at most four cache_control breakpoints".into());
            }
            out.push(mark);
        }
        Ok(())
    };
    for (i, t) in b["tools"].as_array().into_iter().flatten().enumerate() {
        visit(t, Mark::Tool(i))?;
    }
    for (i, s) in b["system"].as_array().into_iter().flatten().enumerate() {
        visit(s, Mark::System(i))?;
    }
    for (i, m) in b["messages"].as_array().into_iter().flatten().enumerate() {
        for (j, c) in m["content"].as_array().into_iter().flatten().enumerate() {
            visit(c, Mark::Content(i, j))?;
        }
    }
    Ok(out)
}

impl Mark {
    /// Perturb only the suffix in a throwaway render. A longest common
    /// token prefix handles repeated text, escaping, BPE merges at the
    /// cut and tools reordered by the template. No probe enters the KV.
    fn probe(self, b: &Json) -> Option<Json> {
        let mut copy = b.clone();
        let marker = format!("__oxe_{}", chat::random_string());
        match self {
            Self::Tool(i) => {
                let tools = copy["tools"].as_array_mut()?;
                tools.truncate(i + 1);
                tools.push(json!({"name":marker,"input_schema":{"type":"object"}}));
            }
            Self::System(i) => {
                let v = &mut copy["system"][i]["text"];
                *v = format!("{}{marker}", v.as_str()?).into();
            }
            Self::Content(i, j) => {
                let blocks = copy["messages"][i]["content"].as_array_mut()?;
                let key = match blocks[j]["type"].as_str()? {
                    "text" => Some("text"),
                    "thinking" => Some("thinking"),
                    _ => None,
                };
                if let Some(k) = key {
                    let v = &mut blocks[j][k];
                    *v = format!("{}{marker}", v.as_str()?).into();
                } else {
                    // A text suffix can move before calls during translation.
                    // Keep the probe in the same native block group.
                    let suffix = match blocks[j]["type"].as_str()? {
                        "tool_use" => {
                            json!({"type":"tool_use","id":marker,"name":marker,"input":{}})
                        }
                        "tool_result" => {
                            json!({"type":"tool_result","tool_use_id":marker,"content":marker})
                        }
                        _ => return None,
                    };
                    blocks.insert(j + 1, suffix);
                }
            }
        }
        Some(copy)
    }
}

use crate::service::{Reply, State, Tenant};
use std::sync::Arc;

const MISSING_CALL: &str = "Model stopped without producing the required tool call";
struct MarkedRequest {
    require_call: bool,
    named_tool: Option<String>,
    gp: crate::generate::GenParams,
    prompt: Vec<tokenizer::Token>,
    model: String,
    parser: chat::Session,
    stream: bool,
    history: History,
}

struct History {
    session: Option<String>,
    unspliced: Vec<(usize, usize, usize)>,
    messages: Json,
    reasoning: Vec<Option<String>>,
}

impl History {
    // Keep original generated token IDs for multi-turn marked requests. Do not
    // publish a length-cut record when the stream withheld a partial stop.
    fn record<E: crate::engine::Engine>(
        &self,
        st: &State<E>,
        prompt: &[tokenizer::Token],
        msg: &chat::ChatMsg,
        r: &GenResult,
        delivered: bool,
    ) {
        use crate::{echo::TurnEnd, generate::StopType};
        let (Some(delim), Some(end_id)) = (&st.asst_delim, st.im_end) else {
            return;
        };
        let end = if r.stop == StopType::Eos && r.tokens.last().is_some_and(|&t| st.tok.is_eog(t)) {
            TurnEnd::Eog
        } else if r.stop == StopType::Limit
            && delivered
            && !r.tokens.iter().any(|&t| st.tok.is_eog(t))
        {
            TurnEnd::Length
        } else {
            TurnEnd::Other
        };
        let session = self.session.as_deref();
        let mut store = st.echo.lock().unwrap_or_else(|e| e.into_inner());
        let mut appends = store.adopt(
            prompt,
            &self.unspliced,
            &self.messages,
            &self.reasoning,
            session,
        );
        let (_, record) =
            store.record_deferred(prompt, delim, end_id, msg, &r.tokens, end, session);
        drop(store);
        appends.extend(record);
        let files: Vec<_> = appends
            .into_iter()
            .filter_map(|a| a.write_buffered())
            .collect();
        if !files.is_empty() {
            tokio::task::spawn_blocking(move || {
                for f in files {
                    let _ = f.sync_data();
                }
            });
        }
    }
}

/// The generic service exposes only an end-of-turn hint. For explicit
/// block hints use the HTTP worker runner with the native scheduling marks.
/// Unsupported template/features fall back to the normal service unchanged.
fn prepare_marked<E: crate::engine::Engine>(
    st: &State<E>,
    body: &[u8],
    session: Option<&str>,
    tenant: Tenant,
    mode: Option<&str>,
) -> Option<MarkedRequest> {
    let raw: Json = serde_json::from_slice(body).ok()?;
    let points = marks(&raw).ok()?;
    if points.is_empty() || raw["verify"] == true || !st.prompt_cache {
        return None;
    }
    let b = translate(&raw, false).ok()?;
    let tmpl = st.tmpl.as_ref()?;
    let inputs = chat::chat_inputs(&b, &st.cfg.chat_opts, tmpl).ok()?;
    let applied = chat::apply(tmpl, &inputs).ok()?;
    let text = &applied.prompt;
    // Mistral templates need the normal chat path's forced_tool token
    // schedule. Never bypass it for a cache marker.
    if applied.format.mistral_tools() || st.asst_delim.is_none() {
        return None;
    }
    let (starts, ends) = chat::request::template_marks(tmpl, &inputs, text).ok()??;
    let bos = !st
        .tok
        .bos
        .and_then(|t| st.tok.token_text(t))
        .is_some_and(|b| !b.is_empty() && text.starts_with(b));
    let mut cuts: Vec<_> = starts.iter().chain(&ends).copied().collect();
    cuts.sort_unstable();
    cuts.dedup();
    let (tokens, at) = st.tok.encode_cuts(text, bos, true, &cuts);
    if tokens.is_empty() || tokens.len() >= st.n_ctx {
        return None;
    }
    let pos = |b| at[cuts.binary_search(&b).ok()?];
    // The worker accepts one upper bound. Pick the deepest renderable
    // cut. Its normal grid/message schedule determines the actual snapshot.
    let mut snap = 0;
    for mark in points {
        let probe = translate(&mark.probe(&raw)?, false).ok()?;
        let probe = chat::chat_inputs(&probe, &st.cfg.chat_opts, tmpl).ok()?;
        let other = chat::apply(tmpl, &probe).ok()?;
        if other.prompt == *text {
            continue;
        }
        let prefix = st.tok.encode(&other.prompt, bos, true);
        let common = tokens
            .iter()
            .zip(&prefix)
            .take_while(|(x, y)| x == y)
            .count();
        snap = snap.max(common);
    }
    if snap == 0 {
        return None;
    }
    let role = |b: usize| &text[b + chat::request::IM_START.len()..];
    let mut spans = Vec::new();
    for (i, &start) in starts.iter().enumerate() {
        if !role(start).starts_with("assistant") {
            continue;
        }
        let limit = starts.get(i + 1).copied().unwrap_or(text.len());
        if let Some(&end) = ends.iter().find(|&&e| e > start && e < limit) {
            spans.push((pos(start)?, pos(end)?));
        } else if i + 1 != starts.len() || !inputs.add_generation_prompt {
            return None;
        }
    }
    let (prompt, echo) = st.echo.lock().unwrap_or_else(|e| e.into_inner()).splice(
        &tokens,
        &inputs.messages,
        &inputs.reasoning_sent,
        Some(&spans),
    );
    if prompt.is_empty()
        || prompt.len() >= st.n_ctx
        || prompt.iter().any(|&t| t as usize >= st.n_vocab)
        || echo.edits.iter().any(|&(a, b, _)| a < snap && snap < b)
    {
        return None;
    }
    let mut gp = crate::api::gen_params(&b, true).ok()?;
    let (fast, model) = st.resolve_request_mode(&b, mode);
    gp.fast_mode = fast;
    gp.check_exactness(prompt.len()).ok()?;
    gp.special = false;
    gp.session = session.map(str::to_owned);
    gp.sam_scope = match tenant {
        Tenant::KeyHash(h) => st.sam_scope(h, session, false),
        Tenant::LocalLoopback => st.sam_scope(0, session, false).map(|mut s| {
            s.local_loopback = true;
            s
        }),
    };
    if let Some(s) = &mut gp.sam_scope {
        s.key.mode = fast.as_str();
        if !fast.is_fast() {
            s.match_prior(&prompt);
        }
    }
    gp.snap_keep = true;
    gp.snap_at = Some(echo.map_pos(snap));
    gp.query_start = inputs.messages.as_array()?.last()?["role"] == "user";
    for &start in &starts {
        let t = echo.map_pos(pos(start)?);
        gp.msg_starts.push(t);
        let r = role(start);
        if r.starts_with("user") {
            gp.user_starts.push(t);
        }
        if r.starts_with("tool\n")
            || r.starts_with("user\n<tool_response>")
            || r.starts_with("function\n")
        {
            gp.tool_starts.push(t);
        }
    }
    gp.first_user = gp.user_starts.first().copied();
    gp.preserved_tokens.extend(
        applied
            .format
            .preserved_tokens()
            .iter()
            .filter_map(|s| st.tok.token_id(s)),
    );
    let markers = applied.format.thinking_markers();
    if applied.thinking_start.is_some() {
        gp.preserved_tokens
            .extend(markers.iter().filter_map(|s| st.tok.token_id(s)));
    }
    let generation = &applied.generation_prompt;
    if let Some(i) = generation.rfind("<think>") {
        let tail = &generation[i..];
        let t = st.tok.encode(tail, false, true);
        if !tail.contains("</think>")
            && !t.is_empty()
            && t.len() < prompt.len()
            && prompt.ends_with(&t)
        {
            gp.pre_think = Some(prompt.len() - t.len());
        }
    }
    if gp.thinking_budget.is_some() {
        if gp.n_predict == 1 || !tmpl.supports_thinking || st.n_ctx - prompt.len() < 2 {
            return None;
        }
        let [open, close] = markers;
        gp.thinking_markers = inputs
            .enable_thinking
            .then_some(crate::thinking_budget::Markers {
                start: st.tok.token_id(open)?,
                end: st.tok.token_id(close)?,
                opened: generation
                    .rfind(open)
                    .is_some_and(|i| !generation[i..].contains(close)),
            });
    }
    let cfg = chat::ParserConfig {
        format: applied.format,
        tools: inputs.tools,
        tool_choice: inputs.tool_choice,
        parallel_tool_calls: inputs.parallel_tool_calls,
        reasoning_format: inputs.reasoning_format,
        supports_thinking: tmpl.supports_thinking,
        lenient: true,
    };
    let mut parser = chat::Session::new(
        cfg,
        applied.generation_prompt,
        Box::new(chat::random_string),
    );
    parser.incremental = !st.diag.legacy;
    let history = History {
        session: gp.session.clone(),
        unspliced: echo.unspliced,
        messages: inputs.messages,
        reasoning: inputs.reasoning_sent,
    };
    Some(MarkedRequest {
        require_call: inputs.tool_choice == chat::ToolChoice::Required,
        named_tool: b
            .pointer("/tool_choice/function/name")
            .and_then(Json::as_str)
            .map(str::to_owned),
        gp,
        prompt,
        parser,
        model,
        stream: b["stream"] == true,
        history,
    })
}

pub(crate) async fn cached<E: crate::engine::Engine>(
    st: Arc<State<E>>,
    body: &[u8],
    session: Option<&str>,
    tenant: Tenant,
    mode: Option<&str>,
) -> Option<Reply> {
    let MarkedRequest {
        require_call,
        named_tool,
        mut gp,
        prompt,
        mut parser,
        model,
        stream,
        history,
    } = prepare_marked(&st, body, session, tenant, mode)?;
    let timing = gp.request_timing.clone();
    let note_call = move |msg: &chat::ChatMsg| {
        if let Some(request) = timing.as_ref().filter(|_| !msg.tool_calls.is_empty()) {
            request.note_tool_call();
        }
    };
    let missing = move |msg: &chat::ChatMsg, stop| {
        (require_call && crate::api::finish_reason(stop, !msg.tool_calls.is_empty()) == "stop")
            || named_tool
                .as_ref()
                .is_some_and(|name| msg.tool_calls.iter().any(|call| &call.name != name))
    };
    let kept = prompt.clone();
    st.interrupt_future_turn(true);
    gp.req_no = Some(st.preempt_idle());
    let work = Arc::new(st.begin_work());
    if !stream {
        return Some(
            match crate::http::run_structured_blocking(st.clone(), work, prompt, gp, |_| true).await
            {
                Ok(r) => match parser
                    .feed(&r.text, true)
                    .inspect(|_| note_call(parser.msg()))
                {
                    Ok(_) if missing(parser.msg(), r.stop) => {
                        Reply::Json(500, error(500, MISSING_CALL))
                    }
                    Ok(_) => {
                        history.record(&st, &kept, parser.msg(), &r, true);
                        Reply::Json(
                            200,
                            response(
                                &model,
                                parser.msg(),
                                &r,
                                crate::api::finish_reason(
                                    r.stop,
                                    !parser.msg().tool_calls.is_empty(),
                                ),
                            ),
                        )
                    }
                    Err(e) => Reply::Json(500, error(500, &e)),
                },
                Err(e) => {
                    let status = if matches!(e, crate::generate::GenError::ExceedContext(_, _)) {
                        400
                    } else {
                        500
                    };
                    Reply::Json(
                        status,
                        error(
                            status,
                            crate::http::structured_gen_error_json(e)["error"]["message"]
                                .as_str()
                                .unwrap_or("generation failed"),
                        ),
                    )
                }
            },
        );
    }
    let (tx, rx) = tokio::sync::mpsc::channel(256);
    tx.try_send(start(&model, prompt.len())).ok()?;
    let stall = st.partial_stall();
    let timeout = st.stream_stall;
    tokio::spawn(async move {
        let state = Arc::new(std::sync::Mutex::new((parser, Stream::default(), 0usize)));
        let partial = state.clone();
        let note_delta = note_call.clone();
        let sender = tx.clone();
        let mut job = std::pin::pin!(crate::http::run_structured_blocking(
            st.clone(),
            work,
            prompt,
            gp,
            move |p| {
                let mut guard = partial.lock().unwrap();
                let (parser, stream, fed) = &mut *guard;
                *fed += p.text.len();
                match parser
                    .feed(&p.text, false)
                    .inspect(|_| note_delta(parser.msg()))
                {
                    Ok(ds) => ds
                        .iter()
                        .all(|d| crate::service::send_frame(&sender, stream.delta(d), stall)),
                    Err(e) => {
                        let _ = crate::service::send_frame(&sender, stream_error(&e), stall);
                        false
                    }
                }
            }
        ));
        let result = loop {
            tokio::select! {
                _=tx.closed()=>return,
                r=&mut job=>break r,
                _=tokio::time::sleep(st.sse_keepalive),if !st.sse_keepalive.is_zero()=>{let _=tx.try_send(": keepalive\n\n".into());}
            }
        };
        let frame = match result {
            Ok(r) => {
                let mut guard = state.lock().unwrap();
                let (parser, stream, fed) = &mut *guard;
                match parser
                    .feed(r.text.get(*fed..).unwrap_or_default(), true)
                    .inspect(|_| note_call(parser.msg()))
                {
                    Ok(_) if missing(parser.msg(), r.stop) => stream_error(MISSING_CALL),
                    Ok(ds) => {
                        history.record(&st, &kept, parser.msg(), &r, *fed == r.text.len());
                        let mut tail = String::new();
                        for d in ds {
                            tail.push_str(&stream.delta(&d));
                        }
                        tail.push_str(&stream.end(
                            &r,
                            crate::api::finish_reason(r.stop, !parser.msg().tool_calls.is_empty()),
                        ));
                        tail
                    }
                    Err(e) => stream_error(&e),
                }
            }
            Err(crate::generate::GenError::Cancelled) => return,
            Err(e) => stream_error(
                crate::http::structured_gen_error_json(e)["error"]["message"]
                    .as_str()
                    .unwrap_or("generation failed"),
            ),
        };
        let _ = tokio::time::timeout(timeout, tx.send(frame)).await;
    });
    Some(Reply::Stream(rx))
}

fn usage_counts(n_prompt: usize, n_decoded: usize, cache_n: usize, snap: Option<usize>) -> Json {
    let cached = cache_n.min(n_prompt);
    let created = snap.unwrap_or(0).min(n_prompt).saturating_sub(cached);
    let uncached = n_prompt - cached - created;
    json!({"input_tokens":uncached,"output_tokens":n_decoded,"cache_read_input_tokens":cached,"cache_creation_input_tokens":created})
}

fn usage(r: &GenResult) -> Json {
    usage_counts(
        r.n_prompt,
        r.n_decoded,
        r.timings.cache_n,
        r.timings.snap_pos,
    )
}

fn finish(v: &mut Json, r: &GenResult, reason: &str) {
    let (stop, seq) = match reason {
        "length" => ("max_tokens", None),
        "tool_calls" => ("tool_use", None),
        _ if !r.stopping_word.is_empty() => ("stop_sequence", Some(&r.stopping_word)),
        _ => ("end_turn", None),
    };
    v["stop_reason"] = stop.into();
    v["stop_sequence"] = json!(seq);
}

fn envelope(model: &str) -> Json {
    json!({"id":format!("msg_{}",chat::random_string()),"type":"message","role":"assistant","model":model,"content":[],"stop_reason":null,"stop_sequence":null})
}

fn tool(tc: &chat::ToolCall, input: Json) -> Json {
    json!({"type":"tool_use","id":format!("toolu_{}",tc.id),"name":tc.name,"input":input})
}

pub(crate) fn response(model: &str, msg: &chat::ChatMsg, r: &GenResult, reason: &str) -> Json {
    let mut v = envelope(model);
    let mut blocks = Vec::new();
    if !msg.reasoning_content.is_empty() {
        blocks.push(json!({"type":"thinking","thinking":msg.reasoning_content}));
    }
    if !msg.content.is_empty() {
        blocks.push(json!({"type":"text","text":msg.content}));
    }
    for tc in &msg.tool_calls {
        let input = serde_json::from_str::<Json>(&tc.arguments)
            .ok()
            .filter(Json::is_object)
            .unwrap_or_else(|| json!({}));
        blocks.push(tool(tc, input));
    }
    v["content"] = blocks.into();
    v["usage"] = usage(r);
    if r.timings.exactness_sha256.is_some() {
        v["timings"] = crate::api::timings_json(&r.timings);
    }
    finish(&mut v, r, reason);
    v
}

fn event(mut data: Json, kind: &str) -> String {
    data["type"] = kind.into();
    format!("event: {kind}\ndata: {data}\n\n")
}

pub(crate) fn stream_error(message: &str) -> String {
    event(error(500, message), "error")
}

pub(crate) fn start(model: &str, input: usize) -> String {
    // Cache hits are known after the worker runs. Send final usage in message_delta.
    let mut msg = envelope(model);
    msg["usage"] = usage_counts(input, 0, 0, None);
    event(json!({"message":msg}), "message_start")
}

#[derive(PartialEq)]
enum Block {
    Thinking,
    Text,
    Tool(usize),
}

#[derive(Default)]
pub(crate) struct Stream {
    active: Option<Block>,
    index: usize,
}

impl Stream {
    fn close(&mut self, out: &mut String) {
        if self.active.take().is_some() {
            out.push_str(&event(json!({"index":self.index}), "content_block_stop"));
            self.index += 1;
        }
    }

    pub fn delta(&mut self, d: &chat::MsgDiff) -> String {
        let mut out = String::new();
        let (kind, delta) = if let Some(i) = d.tool_call_index {
            (
                Block::Tool(i),
                json!({"type":"input_json_delta","partial_json":d.tool_call_delta.arguments}),
            )
        } else if !d.reasoning_content_delta.is_empty() {
            (
                Block::Thinking,
                json!({"type":"thinking_delta","thinking":d.reasoning_content_delta}),
            )
        } else if !d.content_delta.is_empty() {
            (
                Block::Text,
                json!({"type":"text_delta","text":d.content_delta}),
            )
        } else {
            return out;
        };
        if self.active.as_ref() != Some(&kind) {
            self.close(&mut out);
            let block = match kind {
                Block::Thinking => json!({"type":"thinking","thinking":""}),
                Block::Text => json!({"type":"text","text":""}),
                Block::Tool(_) => tool(&d.tool_call_delta, json!({})),
            };
            out.push_str(&event(
                json!({"index":self.index,"content_block":block}),
                "content_block_start",
            ));
            self.active = Some(kind);
        }
        if d.tool_call_index.is_none() || !d.tool_call_delta.arguments.is_empty() {
            out.push_str(&event(
                json!({"index":self.index,"delta":delta}),
                "content_block_delta",
            ));
        }
        out
    }

    pub fn end(&mut self, r: &GenResult, reason: &str) -> String {
        let mut out = String::new();
        self.close(&mut out);
        let mut delta = json!({});
        finish(&mut delta, r, reason);
        let mut message = json!({"delta":delta,"usage":usage(r)});
        if r.timings.exactness_sha256.is_some() {
            message["timings"] = crate::api::timings_json(&r.timings);
        }
        out.push_str(&event(message, "message_delta"));
        out.push_str(&event(json!({}), "message_stop"));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests_state_v013::srv;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    fn total(u: &Json) -> u64 {
        [
            "input_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
        ]
        .iter()
        .map(|k| u[*k].as_u64().unwrap())
        .sum()
    }

    #[test]
    fn marked_blocks_preserve_native_prompt() {
        let control = json!({"type":"ephemeral"});
        let mut req = json!({"model":"synth","max_tokens":3,"system":[{"type":"text","text":"static"},{"type":"text","text":"dynamic"}],
            "tools":[{"name":"lookup","input_schema":{"type":"object"}}],
            "messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}]});
        let plain = translate(&req, false).unwrap();
        req["system"][0]["cache_control"] = control.clone();
        req["tools"][0]["cache_control"] = control.clone();
        req["messages"][0]["content"][0]["cache_control"] = control;
        assert_eq!(
            marks(&req).unwrap(),
            [Mark::Tool(0), Mark::System(0), Mark::Content(0, 0)]
        );
        assert_eq!(translate(&req, false).unwrap(), plain);
        assert_eq!(plain["messages"][0]["content"], "static\ndynamic");
        req["tools"][0]["cache_control"]["type"] = "forever".into();
        assert!(translate(&req, true).is_err());
        assert_eq!(
            usage_counts(200, 1, 40, Some(150)),
            json!({"input_tokens":50,"cache_creation_input_tokens":110,"cache_read_input_tokens":40,"output_tokens":1})
        );
    }

    #[test]
    fn marked_request_supplies_tool_draft_schema() {
        let st = srv(false, &[], None);
        let request = json!({"model":"synth","max_tokens":32,"temperature":0,
            "tools":[{"name":"lookup","input_schema":{"type":"object","required":["path"],
                "properties":{"path":{"type":"string"}}},"cache_control":{"type":"ephemeral"}}],
            "messages":[{"role":"user","content":"inspect a file"}]});
        let bytes = serde_json::to_vec(&request).unwrap();
        let prepared = prepare_marked(&st, &bytes, None, Tenant::LocalLoopback, None).unwrap();
        let templates = prepared.gp.tool_templates.unwrap();
        assert!(templates
            .iter()
            .any(|t| t == "{\"name\":\"lookup\",\"arguments\":{\"path\":\""));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn http_breakpoints() {
        for kind in ["system", "tools", "message"] {
            let st = srv(false, &["ok", "ok"], None);
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            let server = tokio::spawn(crate::http::serve_with(
                st,
                listener,
                crate::http::Access {
                    port,
                    keys: vec![b"test".to_vec()],
                    extra_hosts: vec![],
                },
            ));
            let mut b = json!({"model":"synth","max_tokens":5,"temperature":0,
                "messages":[{"role":"user","content":[{"type":"text","text":"a".repeat(384)},{"type":"text","text":"first"}]}]});
            let c = json!({"type":"ephemeral"});
            match kind {
                "system" => {
                    b["system"] = json!([{"type":"text","text":"s".repeat(384),"cache_control":c},{"type":"text","text":"first"}])
                }
                "tools" => {
                    b["tools"] = json!([{"name":"lookup","description":"d".repeat(384),"input_schema":{"type":"object"},"cache_control":c},{"name":"second","input_schema":{"type":"object"}}])
                }
                _ => b["messages"][0]["content"][0]["cache_control"] = c,
            }
            let count = post(port, "/count_tokens", &b, 200).await;
            let cold = post(port, "", &b, 200).await;
            let u = &cold["usage"];
            assert_eq!(total(u), count["input_tokens"]);
            assert_eq!(u["cache_read_input_tokens"], 0);
            let created = u["cache_creation_input_tokens"].as_u64().unwrap();
            assert!(created > 0, "{kind}: {cold}");
            match kind {
                "system" => b["system"][1]["text"] = "second".into(),
                "tools" => b["tools"][1]["name"] = "other".into(),
                _ => b["messages"][0]["content"][1]["text"] = "second".into(),
            }
            b["stream"] = true.into();
            let count = post(port, "/count_tokens", &b, 200).await;
            let events = post(port, "", &b, 200).await;
            assert_eq!(total(&events[0]["message"]["usage"]), count["input_tokens"]);
            let delta = events
                .as_array()
                .unwrap()
                .iter()
                .find(|v| v["type"] == "message_delta")
                .unwrap();
            let u = &delta["usage"];
            assert_eq!(total(u), count["input_tokens"]);
            assert!(
                u["cache_read_input_tokens"].as_u64().unwrap() >= created,
                "{kind}: {u}, created {created}"
            );
            assert_eq!(u["cache_creation_input_tokens"], 0);
            server.abort();
        }
    }

    #[test]
    fn exactness_flags() {
        let mut b = json!({"model":"nano","max_tokens":4,"messages":[{"role":"user","content":"go"}],"exactness":true,"verify":true});
        let c = translate(&b, false).unwrap();
        assert_eq!(c["verify"], true);
        assert_eq!(c["exactness"], true);
        b["verify"] = json!(1);
        assert!(translate(&b, false).is_err());
    }
    #[test]
    fn translation() {
        let mut b = json!({"model":"synth","system":"be brief","max_tokens":32,"temperature":0.25,"top_p":0.7,"top_k":3,"stop_sequences":["!"],"thinking":{"type":"disabled"},
        "messages":[{"role":"user","content":"go"},{"role":"assistant","content":[{"type":"thinking","thinking":"plan"},{"type":"text","text":"ok"},{"type":"tool_use","name":"f","id":"abc","input":{"x":1}}]},
        {"role":"user","content":[{"type":"tool_result","tool_use_id":"abc","content":"one"},{"type":"text","text":"next"}]}]});
        for (choice, expected) in [
            (json!("any"), json!("required")),
            (json!({"type":"none"}), json!("none")),
            (json!("auto"), json!("auto")),
            (
                json!({"type":"tool","name":"f"}),
                json!({"type":"function","function":{"name":"f"}}),
            ),
        ] {
            b["tool_choice"] = choice;
            let c = translate(&b, false).unwrap();
            assert_eq!(c["tool_choice"], expected);
            assert_eq!(
                c["messages"][0],
                json!({"role":"system","content":"be brief"})
            );
            assert_eq!(c["messages"][2]["reasoning_content"], "plan");
            assert_eq!(
                c["messages"][2]["tool_calls"][0]["function"]["arguments"],
                r#"{"x":1}"#
            );
            assert_eq!(
                c["messages"][3],
                json!({"role":"tool","content":"one","tool_call_id":"abc"})
            );
            assert_eq!(c["messages"][4]["content"], "next");
            assert_eq!(c["stop"], json!(["!"]));
            for key in ["temperature", "top_p", "top_k"] {
                assert_eq!(c[key], b[key]);
            }
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cached_first_tool_call_is_recorded_once() {
        let script = "<tool_call>\n<function=lookup>\n<parameter=key>\nvalue\n</parameter>\n</function>\n</tool_call>";
        for stream in [false, true] {
            let st = srv(false, &[script], None);
            let body = json!({"model":"synth","temperature":0,"max_tokens":256,"stream":stream,
                "system":[{"type":"text","text":"static","cache_control":{"type":"ephemeral"}}],
                "tools":[{"name":"lookup","input_schema":{"type":"object","properties":{"key":{"type":"string"}}}}],
                "messages":[{"role":"user","content":"hi"}]});
            let before = crate::telemetry::tool_observations();
            let response = cached(
                st,
                &serde_json::to_vec(&body).unwrap(),
                None,
                Tenant::LocalLoopback,
                None,
            )
            .await;
            match response {
                Some(Reply::Json(200, message)) if !stream => {
                    assert_eq!(message["stop_reason"], "tool_use")
                }
                Some(Reply::Stream(mut rx)) if stream => {
                    let mut seen = false;
                    while let Some(event) = rx.recv().await {
                        if event.contains("tool_use") {
                            seen = true;
                            assert_eq!(crate::telemetry::tool_observations(), before + 1);
                        }
                    }
                    assert!(seen);
                }
                _ => panic!("cached tool request failed"),
            }
            assert_eq!(crate::telemetry::tool_observations(), before + 1);
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cached_named_tool_requires_a_call() {
        let st = srv(false, &["plain"], None);
        let b = json!({"model":"synth","temperature":0,"max_tokens":32,
            "system":[{"type":"text","text":"static","cache_control":{"type":"ephemeral"}}],
            "tools":[{"name":"lookup","input_schema":{"type":"object"}}],
            "tool_choice":{"type":"tool","name":"lookup"},
            "messages":[{"role":"user","content":"hi"}]});
        let response = cached(
            st,
            &serde_json::to_vec(&b).unwrap(),
            None,
            Tenant::LocalLoopback,
            None,
        )
        .await;
        assert!(matches!(response, Some(Reply::Json(500, _))));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cache_controls_respect_taint_and_request_isolation() {
        let st = srv(false, &["ok", "ok", "ok", "ok"], None);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(crate::http::serve_with(
            st.clone(),
            listener,
            crate::http::Access {
                port,
                keys: vec![b"test".to_vec()],
                extra_hosts: vec![],
            },
        ));
        let mut b = json!({"model":"synth","max_tokens":4,"temperature":0,
            "system":[{"type":"text","text":"x".repeat(512),"cache_control":{"type":"ephemeral"}}],
            "messages":[{"role":"user","content":"first"}]});
        let cold = post(port, "", &b, 200).await;
        assert!(
            cold["usage"]["cache_creation_input_tokens"]
                .as_u64()
                .unwrap()
                > 128
        );
        st.lock_worker().cache.mark_fast_taint(128);
        b["messages"][0]["content"] = "different".into();
        let strict = post(port, "", &b, 200).await;
        assert!(strict["usage"]["cache_read_input_tokens"].as_u64().unwrap() <= 128);
        // The default stub budget is zero. Exercise hold/restore as well
        // as bypassing all reads and writes for this private request.
        st.lock_worker().cache.park_budget = 1 << 24;
        let live = st.lock_worker().cache.tokens.clone();
        assert!(!live.is_empty());
        b["messages"][0]["content"] = "private".into();
        let private = post_with(port, "", &b, 200, "X-Oxe-State-Policy: ephemeral\r\n").await;
        assert_eq!(private["usage"]["cache_read_input_tokens"], 0);
        assert_eq!(private["usage"]["cache_creation_input_tokens"], 0);
        assert_eq!(st.lock_worker().cache.tokens, live);
        b["system"][0]["cache_control"]["type"] = "invalid".into();
        assert_eq!(
            post(port, "", &b, 400).await["error"]["type"],
            "invalid_request_error"
        );
        server.abort();
    }

    async fn post(port: u16, suffix: &str, b: &Json, status: u16) -> Json {
        post_with(port, suffix, b, status, "").await
    }
    async fn post_with(port: u16, suffix: &str, b: &Json, status: u16, extra: &str) -> Json {
        let mut sock = tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .unwrap();
        let body = b.to_string();
        let req=format!("POST /v1/messages{suffix} HTTP/1.1\r\nHost: localhost:{port}\r\nx-api-key: test\r\nanthropic-version: 2023-06-01\r\nanthropic-beta: prompt-caching-2024-07-31\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{extra}Connection: close\r\n\r\n{body}",body.len());
        sock.write_all(req.as_bytes()).await.unwrap();
        let mut resp = String::new();
        sock.read_to_string(&mut resp).await.unwrap();
        assert!(resp.starts_with(&format!("HTTP/1.1 {status} ")), "{resp}");
        let (head, body) = resp.split_once("\r\n\r\n").unwrap();
        let mut decoded = String::new();
        let body = if head
            .to_ascii_lowercase()
            .contains("transfer-encoding: chunked")
        {
            let mut rest = body;
            loop {
                let (size, data) = rest.split_once("\r\n").unwrap();
                let n = usize::from_str_radix(size, 16).unwrap();
                if n == 0 {
                    break;
                }
                decoded.push_str(&data[..n]);
                rest = data[n..].strip_prefix("\r\n").unwrap();
            }
            decoded.as_str()
        } else {
            body
        };
        if !head.contains("text/event-stream") {
            return serde_json::from_str(body).unwrap();
        }
        assert!(!body.contains("[DONE]"));
        let mut events = vec![];
        let mut lines = body.lines();
        while let Some(line) = lines.next() {
            if let Some(kind) = line.strip_prefix("event: ") {
                let event: Json =
                    serde_json::from_str(lines.next().unwrap().strip_prefix("data: ").unwrap())
                        .unwrap();
                assert_eq!(event["type"], kind);
                events.push(event);
            }
        }
        Json::Array(events)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn messages_receipts() {
        for stream in [false, true] {
            let st = srv(false, &["xyz", "xyz"], None);
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            let server = tokio::spawn(crate::http::serve_with(
                st,
                listener,
                crate::http::Access {
                    port,
                    keys: vec![b"test".to_vec()],
                    extra_hosts: vec![],
                },
            ));
            let body = json!({"model":"synth","temperature":0,"stream":stream,"max_tokens":3,"verify":true,"messages":[{"role":"user","content":"hi"}]});
            let response = post(port, "", &body, 200).await;
            let event = if stream {
                response
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|e| e["type"] == "message_delta")
                    .unwrap()
            } else {
                &response
            };
            assert_eq!(event["timings"]["exactness_verified"], true);
            assert_eq!(event["timings"]["exactness_tokens"], 3);
            server.abort();
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn messages_http() {
        let script="plan</think>\n\nChecking.\n\n<tool_call>\n<function=weather>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>";
        let st = srv(
            true,
            &[script, "Sunny!STOPmore", script, "hello", "long"],
            None,
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(crate::http::serve_with(
            st,
            listener,
            crate::http::Access {
                port,
                keys: vec![b"test".to_vec()],
                extra_hosts: vec![],
            },
        ));
        let mut b = json!({"model":"synth","system":[{"type":"text","text":"test","cache_control":{"type":"ephemeral"}}],"temperature":0,"messages":[{"role":"user","content":"Weather?"}],
            "thinking":{"type":"enabled","budget_tokens":64},
            "tools":[{"name":"weather","description":"forecast","input_schema":{"type":"object","properties":{"city":{"type":"string"}}}}]});
        let count = post(port, "/count_tokens", &b, 200).await;
        for invalid in [
            None,
            Some(json!(0)),
            Some(json!(-1)),
            Some(json!(2.5)),
            Some(json!("12")),
        ] {
            if let Some(n) = invalid {
                b["max_tokens"] = n;
            }
            let e = post(port, "", &b, 400).await;
            assert_eq!(e["type"], "error");
            assert_eq!(e["error"]["type"], "invalid_request_error");
            assert!(e["error"]["message"]
                .as_str()
                .unwrap()
                .contains("max_tokens"));
        }
        b["max_tokens"] = 256.into();
        let reply = post(port, "", &b, 200).await;
        assert_eq!(total(&reply["usage"]), count["input_tokens"]);
        assert_eq!(reply["stop_reason"], "tool_use", "{reply}");
        let blocks = &reply["content"];
        assert_eq!(blocks[0]["thinking"], "plan");
        assert!(blocks[1]["text"].as_str().unwrap().contains("Checking."));
        let call = &blocks[2];
        assert_eq!(call["name"], "weather");
        assert_eq!(call["input"], json!({"city":"Oslo"}));
        assert!(call["id"].as_str().unwrap().starts_with("toolu_"));
        let mut next = b.clone();
        next["thinking"] = json!({"type":"disabled"});
        next["stop_sequences"] = json!(["STOP"]);
        let history = next["messages"].as_array_mut().unwrap();
        history.push(json!({"role":"assistant","content":blocks}));
        history.push(json!({"role":"user","content":[{"type":"tool_result","tool_use_id":call["id"],"content":[{"type":"text","text":"sunny"}]}]}));
        let n = post(port, "/count_tokens", &next, 200).await;
        let result = post(port, "", &next, 200).await;
        assert_eq!(total(&result["usage"]), n["input_tokens"]);
        assert_eq!(result["content"][0]["text"], "Sunny!", "{result}");
        assert_eq!(result["stop_reason"], "stop_sequence");
        assert_eq!(result["stop_sequence"], "STOP");

        b["stream"] = true.into();
        let events = post(port, "", &b, 200).await;
        let mut iter = events.as_array().unwrap().iter().peekable();
        let start = iter.next().unwrap();
        assert_eq!(start["type"], "message_start");
        assert_eq!(
            start["message"]["usage"]["input_tokens"],
            count["input_tokens"]
        );
        for (index, (kind, delta)) in [
            ("thinking", "thinking_delta"),
            ("text", "text_delta"),
            ("tool_use", "input_json_delta"),
        ]
        .into_iter()
        .enumerate()
        {
            let open = iter.next().unwrap();
            assert_eq!(open["type"], "content_block_start", "{events}");
            assert_eq!(open["index"], index);
            assert_eq!(open["content_block"]["type"], kind);
            if index == 2 {
                assert_eq!(open["content_block"]["name"], "weather");
            }
            let mut args = String::new();
            assert_eq!(iter.peek().unwrap()["type"], "content_block_delta");
            while iter.peek().unwrap()["type"] == "content_block_delta" {
                let d = iter.next().unwrap();
                assert_eq!(d["index"], index);
                assert_eq!(d["delta"]["type"], delta);
                if index == 2 {
                    args.push_str(d["delta"]["partial_json"].as_str().unwrap());
                }
            }
            if index == 2 {
                assert_eq!(serde_json::from_str::<Json>(&args).unwrap(), call["input"]);
            }
            let close = iter.next().unwrap();
            assert_eq!(close["type"], "content_block_stop");
            assert_eq!(close["index"], index);
        }
        let end = iter.next().unwrap();
        assert_eq!(end["type"], "message_delta");
        assert_eq!(end["delta"]["stop_reason"], "tool_use");
        assert_eq!(
            end["usage"]["output_tokens"],
            reply["usage"]["output_tokens"]
        );
        assert_eq!(iter.next().unwrap()["type"], "message_stop");
        assert!(iter.next().is_none());
        let mut plain =
            json!({"model":"synth","messages":[{"role":"user","content":"hi"}],"max_tokens":10});
        assert_eq!(post(port, "", &plain, 200).await["stop_reason"], "end_turn");
        plain["max_tokens"] = 1.into();
        assert_eq!(
            post(port, "", &plain, 200).await["stop_reason"],
            "max_tokens"
        );
    }

    #[test]
    fn rejects_trailing_assistant_prefill_and_excludes_cached_input_tokens() {
        let prefill = json!({
            "model": "synth",
            "max_tokens": 32,
            "messages": [
                {"role": "user", "content": "Return JSON"},
                {"role": "assistant", "content": "{"}
            ]
        });
        let err = translate(&prefill, false).unwrap_err();
        assert!(err.contains("prefill"), "{err}");

        assert_eq!(
            usage_counts(1000, 42, 900, None),
            json!({"input_tokens": 100, "output_tokens": 42, "cache_read_input_tokens": 900,"cache_creation_input_tokens":0})
        );
        assert_eq!(
            usage_counts(100, 10, 250, Some(90)),
            json!({"input_tokens": 0, "output_tokens": 10, "cache_read_input_tokens": 100,"cache_creation_input_tokens":0})
        );
    }

    #[test]
    fn merges_consecutive_same_role_messages() {
        let req = json!({
            "model": "synth",
            "max_tokens": 32,
            "messages": [
                {"role": "user", "content": "Hello "},
                {"role": "user", "content": [{"type": "text", "text": "world"}]},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": "plan"}]},
                {"role": "assistant", "content": [
                    {"type": "text", "text": "Checking."},
                    {"type": "tool_use", "id": "toolu_1", "name": "weather", "input": {"city": "Oslo"}}
                ]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "sunny"}]},
                {"role": "user", "content": "Thanks!"}
            ]
        });
        let translated = translate(&req, false).unwrap();
        let msgs = translated["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 4, "{msgs:?}");
        assert_eq!(msgs[0], json!({"role": "user", "content": "Hello world"}));
        assert_eq!(msgs[1]["role"], "assistant");
        assert_eq!(msgs[1]["reasoning_content"], "plan");
        assert_eq!(msgs[1]["content"], "Checking.");
        assert_eq!(msgs[1]["tool_calls"][0]["id"], "toolu_1");
        assert_eq!(msgs[2]["role"], "tool");
        assert_eq!(msgs[2]["tool_call_id"], "toolu_1");
        assert_eq!(msgs[3], json!({"role": "user", "content": "Thanks!"}));
    }
}

#[test]
fn preserves_modes_through_translation() {
    let raw = json!({"model":"fast-default-model","max_tokens":8,"messages":[{"role":"user","content":"hi"}],"oxe_mode":"strict","oxe_fast":true,"service_tier":"priority"});
    let chat = translate(&raw, false).unwrap();
    for key in ["oxe_mode", "oxe_fast", "service_tier"] {
        assert_eq!(chat[key], raw[key]);
    }
}
