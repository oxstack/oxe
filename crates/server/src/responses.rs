//! OpenAI Responses API (`POST /v1/responses`) adapter over `oxe-server`'s chat engine.
//!
//! Translates OpenAI Responses API requests (including `codex-cli` `wire_api = "responses"`
//! payloads with `developer` messages, flat `function` / `custom` / `namespace` tools,
//! `function_call`, `function_call_output`, `custom_tool_call`, `custom_tool_call_output`,
//! `instructions`, `max_output_tokens`, and `prompt_cache_key`) into the server's internal
//! `/v1/chat/completions` pipeline, then maps both JSON and SSE streaming replies back to
//! OpenAI Responses API JSON and `event: response.*` SSE streams.

use crate::api;
use crate::service::Reply;
use serde_json::{json, Map, Value as Json};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;

/// Detect Codex CLI's `GET /v1/models?client_version=...` model-picker discovery probe.
pub fn has_client_version(query: &str) -> bool {
    query
        .split('&')
        .any(|pair| pair.starts_with("client_version=") || pair == "client_version")
}

/// Build a Codex CLI `ModelInfo` entry for the `/model` picker (`GET /v1/models?client_version=`).
pub fn codex_model_info(
    slug: &str,
    mode: &str,
    context_window: u64,
    priority: usize,
    has_fast_tier: bool,
    reload_on_switch: bool,
) -> Json {
    use oxe_control::opt_ins;
    let display_name = match opt_ins::mode(mode) {
        Some(info) if mode != "strict" => format!("{slug} ({})", info.title),
        _ => slug.to_owned(),
    };
    let summary = opt_ins::mode(mode).map_or("Local OXE model.", |info| info.summary);
    let description = format!("{summary} {}.", opt_ins::switch_label(reload_on_switch));
    let (additional_speed_tiers, service_tiers) = if has_fast_tier {
        (
            json!(["fast"]),
            json!([{
                "id": "priority",
                "name": "Fast",
                "description": "Use faster replies in the loaded model."
            }]),
        )
    } else {
        (json!([]), json!([]))
    };
    json!({
        "slug": slug,
        "display_name": display_name,
        "description": description,
        "default_reasoning_level": "medium",
        "supported_reasoning_levels": [],
        "default_reasoning_summary": "none",
        "support_verbosity": false,
        "shell_type": "unified_exec",
        "visibility": "list",
        "supported_in_api": true,
        "priority": priority,
        "additional_speed_tiers": additional_speed_tiers,
        "service_tiers": service_tiers,
        "context_window": context_window,
        "effective_context_window_percent": 95,
        "experimental_supported_tools": [],
        "input_modalities": ["text"],
        "truncation_policy": {"mode": "tokens", "limit": 10000},
    })
}

#[derive(Default, Clone)]
pub struct ToolRegistry {
    pub custom_tools: HashSet<String>,
    /// Internal qualified name (`ns.local`) -> `(namespace, local_name)`.
    pub namespaced_tools: HashMap<String, (String, String)>,
}

impl ToolRegistry {
    fn resolve_output<'a>(&'a self, internal: &'a str) -> (&'a str, Option<&'a str>) {
        match self.namespaced_tools.get(internal) {
            Some((ns, local)) => (local.as_str(), Some(ns.as_str())),
            None => (internal, None),
        }
    }

    fn tool_call_item(
        &self,
        item_id: &str,
        call_id: &str,
        internal_name: &str,
        arguments: &str,
        status: &str,
    ) -> Json {
        let (local_name, ns) = self.resolve_output(internal_name);
        let is_custom = self.custom_tools.contains(internal_name);
        let mut obj = Map::new();
        obj.insert("id".into(), item_id.into());
        obj.insert(
            "type".into(),
            if is_custom {
                "custom_tool_call"
            } else {
                "function_call"
            }
            .into(),
        );
        obj.insert("status".into(), status.into());
        obj.insert("call_id".into(), call_id.into());
        obj.insert("name".into(), local_name.into());
        if let Some(ns) = ns {
            obj.insert("namespace".into(), ns.into());
        }
        if is_custom {
            let inp = if status == "in_progress" {
                String::new()
            } else {
                extract_custom_input(arguments)
            };
            obj.insert("input".into(), inp.into());
        } else {
            obj.insert("arguments".into(), arguments.into());
        }
        Json::Object(obj)
    }
}

pub struct PreparedResponses {
    pub chat_body: Json,
    pub stream: bool,
    pub tools: ToolRegistry,
    pub prompt_cache_key: Option<String>,
    pub requested_model: Option<String>,
}

fn bad(msg: impl Into<String>) -> Reply {
    Reply::Json(400, api::error_json(400, &msg.into()))
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn extract_text_content(v: &Json) -> Result<String, String> {
    match v {
        Json::Null => Ok(String::new()),
        Json::String(s) => Ok(s.clone()),
        Json::Array(parts) => {
            let mut out = String::new();
            for p in parts {
                match p {
                    Json::String(s) => out.push_str(s),
                    Json::Object(obj) => {
                        let ty = obj.get("type").and_then(Json::as_str).unwrap_or("");
                        match ty {
                            "input_text" | "output_text" | "text" | "summary_text" => {
                                if let Some(t) = obj.get("text").and_then(Json::as_str) {
                                    out.push_str(t);
                                }
                            }
                            "refusal" => {
                                if let Some(t) = obj.get("refusal").and_then(Json::as_str) {
                                    out.push_str(t);
                                }
                            }
                            other => {
                                return Err(format!(
                                    "unsupported content part type {other:?} (this model takes text only)"
                                ));
                            }
                        }
                    }
                    _ => return Err("input content parts must be strings or objects".into()),
                }
            }
            Ok(out)
        }
        other => Ok(other.to_string()),
    }
}

fn push_assistant_tool_call(messages: &mut Vec<Json>, tc: Json) {
    if let Some(last) = messages.last_mut() {
        if last.get("role").and_then(Json::as_str) == Some("assistant") {
            if let Some(obj) = last.as_object_mut() {
                let calls = obj
                    .entry("tool_calls")
                    .or_insert_with(|| Json::Array(Vec::new()));
                if let Some(arr) = calls.as_array_mut() {
                    arr.push(tc);
                    return;
                }
            }
        }
    }
    messages.push(json!({
        "role": "assistant",
        "content": "",
        "tool_calls": [tc],
    }));
}

fn translate_tool(
    item: &Json,
    out: &mut Vec<Json>,
    registry: &mut ToolRegistry,
    prefix: Option<&str>,
) {
    let Some(obj) = item.as_object() else {
        return;
    };
    let ty = obj.get("type").and_then(Json::as_str).unwrap_or("function");
    match ty {
        "function" => {
            if let Some(func) = obj.get("function").and_then(Json::as_object) {
                let mut f = func.clone();
                if let (Some(pfx), Some(name)) = (prefix, f.get("name").and_then(Json::as_str)) {
                    let full = format!("{pfx}.{name}");
                    registry
                        .namespaced_tools
                        .insert(full.clone(), (pfx.to_owned(), name.to_owned()));
                    f.insert("name".into(), Json::String(full));
                }
                out.push(json!({"type": "function", "function": Json::Object(f)}));
            } else if let Some(raw_name) = obj.get("name").and_then(Json::as_str) {
                let name = match prefix {
                    Some(pfx) => {
                        let full = format!("{pfx}.{raw_name}");
                        registry
                            .namespaced_tools
                            .insert(full.clone(), (pfx.to_owned(), raw_name.to_owned()));
                        full
                    }
                    None => raw_name.to_owned(),
                };
                let mut f = Map::new();
                f.insert("name".into(), Json::String(name));
                if let Some(desc) = obj.get("description") {
                    f.insert("description".into(), desc.clone());
                }
                if let Some(params) = obj.get("parameters") {
                    f.insert("parameters".into(), params.clone());
                } else {
                    f.insert(
                        "parameters".into(),
                        json!({"type": "object", "properties": {}}),
                    );
                }
                if let Some(strict) = obj.get("strict") {
                    f.insert("strict".into(), strict.clone());
                }
                out.push(json!({"type": "function", "function": Json::Object(f)}));
            }
        }
        "custom" => {
            if let Some(raw_name) = obj.get("name").and_then(Json::as_str) {
                let name = match prefix {
                    Some(pfx) => {
                        let full = format!("{pfx}.{raw_name}");
                        registry
                            .namespaced_tools
                            .insert(full.clone(), (pfx.to_owned(), raw_name.to_owned()));
                        full
                    }
                    None => raw_name.to_owned(),
                };
                registry.custom_tools.insert(name.clone());
                let mut f = Map::new();
                f.insert("name".into(), Json::String(name));
                if let Some(desc) = obj.get("description") {
                    f.insert("description".into(), desc.clone());
                }
                f.insert(
                    "parameters".into(),
                    json!({
                        "type": "object",
                        "properties": {
                            "input": { "type": "string", "description": "Freeform tool input" }
                        },
                        "required": ["input"]
                    }),
                );
                out.push(json!({"type": "function", "function": Json::Object(f)}));
            }
        }
        "namespace" => {
            let ns = obj.get("name").and_then(Json::as_str);
            if let Some(inner) = obj.get("tools").and_then(Json::as_array) {
                for t in inner {
                    translate_tool(t, out, registry, ns);
                }
            }
        }
        // Server-side built-ins (e.g. `web_search`) are not local function declarations.
        _ => {}
    }
}

pub fn parse_request(body: &Json) -> Result<PreparedResponses, Reply> {
    let Some(obj) = body.as_object() else {
        return Err(bad("request body must be a JSON object"));
    };
    if let Some(prev) = obj.get("previous_response_id") {
        if !prev.is_null() && prev.as_str().is_some_and(|s| !s.is_empty()) {
            return Err(bad(
                "previous_response_id is not supported on stateless local server; pass full input history",
            ));
        }
    }
    if let Some(fmt) = obj
        .get("text")
        .and_then(|t| t.get("format"))
        .filter(|f| !f.is_null())
    {
        let ty = fmt.get("type").and_then(Json::as_str).unwrap_or("");
        if ty != "text" {
            return Err(bad(format!(
                "unsupported text.format type {ty:?} on /v1/responses; use /v1/chat/completions for structured outputs"
            )));
        }
    }

    let mut messages: Vec<Json> = Vec::new();
    if let Some(inst) = obj.get("instructions").and_then(Json::as_str) {
        if !inst.is_empty() {
            messages.push(json!({"role": "system", "content": inst}));
        }
    }

    let input = obj
        .get("input")
        .ok_or_else(|| bad("missing required field \"input\""))?;
    match input {
        Json::String(s) => {
            messages.push(json!({"role": "user", "content": s}));
        }
        Json::Array(items) => {
            for item in items {
                let Some(io) = item.as_object() else {
                    return Err(bad("each element of \"input\" must be an object"));
                };
                let ty = io.get("type").and_then(Json::as_str).unwrap_or("message");
                match ty {
                    "message" => {
                        let role = match io.get("role").and_then(Json::as_str).unwrap_or("user") {
                            "developer" => "system",
                            other => other,
                        };
                        let content = match io.get("content") {
                            Some(c) => extract_text_content(c).map_err(|e| {
                                if e.contains("(this model takes text only)") {
                                    Reply::Json(
                                        400,
                                        api::error_json_with(
                                            400,
                                            &e,
                                            "unsupported_content_type",
                                            Some("input"),
                                        ),
                                    )
                                } else {
                                    bad(e)
                                }
                            })?,
                            None => String::new(),
                        };
                        messages.push(json!({"role": role, "content": content}));
                    }
                    "function_call" => {
                        let call_id = io
                            .get("call_id")
                            .or_else(|| io.get("id"))
                            .and_then(Json::as_str)
                            .unwrap_or("call_0");
                        let raw_name = io.get("name").and_then(Json::as_str).unwrap_or("");
                        let name = match io
                            .get("namespace")
                            .and_then(Json::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            Some(ns) => format!("{ns}.{raw_name}"),
                            None => raw_name.to_owned(),
                        };
                        let arguments = match io.get("arguments") {
                            Some(Json::String(s)) => s.clone(),
                            Some(v) => v.to_string(),
                            None => "{}".into(),
                        };
                        push_assistant_tool_call(
                            &mut messages,
                            json!({
                                "id": call_id,
                                "type": "function",
                                "function": { "name": name, "arguments": arguments }
                            }),
                        );
                    }
                    "custom_tool_call" => {
                        let call_id = io
                            .get("call_id")
                            .or_else(|| io.get("id"))
                            .and_then(Json::as_str)
                            .unwrap_or("call_0");
                        let raw_name = io.get("name").and_then(Json::as_str).unwrap_or("");
                        let name = match io
                            .get("namespace")
                            .and_then(Json::as_str)
                            .filter(|s| !s.is_empty())
                        {
                            Some(ns) => format!("{ns}.{raw_name}"),
                            None => raw_name.to_owned(),
                        };
                        let raw_in = io.get("input").and_then(Json::as_str).unwrap_or("");
                        let arguments = json!({"input": raw_in}).to_string();
                        push_assistant_tool_call(
                            &mut messages,
                            json!({
                                "id": call_id,
                                "type": "function",
                                "function": { "name": name, "arguments": arguments }
                            }),
                        );
                    }
                    "function_call_output" | "custom_tool_call_output" => {
                        let call_id = io.get("call_id").and_then(Json::as_str).unwrap_or("call_0");
                        let output = match io.get("output") {
                            Some(v) => extract_text_content(v).map_err(bad)?,
                            None => String::new(),
                        };
                        messages.push(json!({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": output,
                        }));
                    }
                    // Skip replayed reasoning / reference items that are not chat turns.
                    "reasoning" | "item_reference" => {}
                    _ => {}
                }
            }
        }
        _ => return Err(bad("\"input\" must be a string or an array")),
    }

    if messages.is_empty() {
        return Err(bad("responses \"input\" produced no messages"));
    }

    let mut chat = Map::new();
    chat.insert("messages".into(), Json::Array(messages));

    let requested_model = obj.get("model").and_then(Json::as_str).map(str::to_owned);
    if let Some(m) = obj.get("model") {
        chat.insert("model".into(), m.clone());
    }
    let stream = obj.get("stream").and_then(Json::as_bool).unwrap_or(false);
    chat.insert("stream".into(), Json::Bool(stream));
    if stream {
        chat.insert("stream_options".into(), json!({"include_usage": true}));
    }

    if let Some(v) = obj.get("max_output_tokens") {
        if !v.is_null() {
            chat.insert("max_tokens".into(), v.clone());
        }
    }
    for key in [
        "temperature",
        "top_p",
        "seed",
        "stop",
        "parallel_tool_calls",
        "oxe_mode",
        "oxe_fast",
        "service_tier",
        "chat_template_kwargs",
        "cache_prompt",
    ] {
        if let Some(v) = obj.get(key) {
            if !v.is_null() {
                chat.insert(key.into(), v.clone());
            }
        }
    }
    if let Some(effort) = obj
        .get("reasoning")
        .and_then(|r| r.get("effort"))
        .and_then(Json::as_str)
    {
        if !effort.is_empty() {
            chat.insert(
                "reasoning_effort".into(),
                Json::String(effort.to_ascii_lowercase()),
            );
        }
    }

    let mut registry = ToolRegistry::default();
    if let Some(tools) = obj.get("tools").and_then(Json::as_array) {
        // Use the names and schemas the model will see, including custom tools and namespaces.
        let mut out_tools = Vec::new();
        for t in tools {
            translate_tool(t, &mut out_tools, &mut registry, None);
        }
        if !out_tools.is_empty() {
            chat.insert("tools".into(), Json::Array(out_tools));
        }
    }
    if let Some(tc) = obj.get("tool_choice").filter(|v| !v.is_null()) {
        if tc.is_string() {
            chat.insert("tool_choice".into(), tc.clone());
        } else if let Some(tco) = tc.as_object() {
            let ty = tco.get("type").and_then(Json::as_str).unwrap_or("");
            match ty {
                "function" | "custom" => {
                    let Some(raw_name) = tco.get("name").and_then(Json::as_str) else {
                        return Err(bad("tool_choice object missing \"name\""));
                    };
                    let name = match tco
                        .get("namespace")
                        .and_then(Json::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        Some(ns) => format!("{ns}.{raw_name}"),
                        None => raw_name.to_owned(),
                    };
                    chat.insert(
                        "tool_choice".into(),
                        json!({"type": "function", "function": {"name": name}}),
                    );
                }
                other => {
                    return Err(bad(format!(
                        "unsupported tool_choice type {other:?} on /v1/responses"
                    )));
                }
            }
        } else {
            return Err(bad("tool_choice must be a string or object"));
        }
    }

    let prompt_cache_key = obj
        .get("prompt_cache_key")
        .and_then(Json::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.chars().take(128).collect::<String>());

    Ok(PreparedResponses {
        chat_body: Json::Object(chat),
        stream,
        tools: registry,
        prompt_cache_key,
        requested_model,
    })
}

fn to_resp_id(chat_id: &str) -> String {
    if chat_id.starts_with("resp_") {
        chat_id.to_owned()
    } else if let Some(rest) = chat_id.strip_prefix("chatcmpl-") {
        format!("resp_{rest}")
    } else if chat_id.is_empty() {
        format!("resp_{}", unix_secs())
    } else {
        format!("resp_{chat_id}")
    }
}

fn extract_custom_input(arguments: &str) -> String {
    if let Ok(Json::Object(map)) = serde_json::from_str::<Json>(arguments) {
        if let Some(s) = map.get("input").and_then(Json::as_str) {
            return s.to_owned();
        }
    }
    arguments.to_owned()
}

fn map_usage(chat_usage: Option<&Json>) -> Json {
    let prompt = chat_usage
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(Json::as_u64)
        .unwrap_or(0);
    let completion = chat_usage
        .and_then(|u| u.get("completion_tokens"))
        .and_then(Json::as_u64)
        .unwrap_or(0);
    let total = chat_usage
        .and_then(|u| u.get("total_tokens"))
        .and_then(Json::as_u64)
        .unwrap_or(prompt + completion);
    let cached = chat_usage
        .and_then(|u| u.get("prompt_tokens_details"))
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Json::as_u64)
        .unwrap_or(0);
    let reasoning = chat_usage
        .and_then(|u| u.get("completion_tokens_details"))
        .and_then(|d| d.get("reasoning_tokens"))
        .and_then(Json::as_u64)
        .unwrap_or(0);
    json!({
        "input_tokens": prompt,
        "input_tokens_details": { "cached_tokens": cached },
        "output_tokens": completion,
        "output_tokens_details": { "reasoning_tokens": reasoning },
        "total_tokens": total,
    })
}

fn generation_status(reason: &str) -> &'static str {
    if reason == "length" {
        "incomplete"
    } else {
        "completed"
    }
}

fn build_output_items(
    resp_id: &str,
    status: &str,
    reasoning: &str,
    content: &str,
    tool_calls: &[(String, String, String)],
    tools: &ToolRegistry,
) -> Vec<Json> {
    let mut items = Vec::new();
    if !reasoning.is_empty() {
        items.push(json!({
            "id": format!("rs_{resp_id}"),
            "type": "reasoning",
            "status": if content.is_empty() && tool_calls.is_empty() { status } else { "completed" },
            "summary": [{ "type": "summary_text", "text": reasoning }],
        }));
    }
    if !content.is_empty() || (tool_calls.is_empty() && reasoning.is_empty()) {
        items.push(json!({
            "id": format!("msg_{resp_id}"),
            "type": "message",
            "status": status,
            "role": "assistant",
            "content": [{
                "type": "output_text",
                "text": content,
                "annotations": [],
            }],
        }));
    }
    for (idx, (call_id, name, arguments)) in tool_calls.iter().enumerate() {
        let cid = if call_id.is_empty() {
            format!("call_{resp_id}_{idx}")
        } else {
            call_id.clone()
        };
        let item_id = if tools.custom_tools.contains(name) {
            format!("ctc_{resp_id}_{idx}")
        } else {
            format!("fc_{resp_id}_{idx}")
        };
        items.push(tools.tool_call_item(&item_id, &cid, name, arguments, status));
    }
    items
}

#[expect(clippy::too_many_arguments)]
fn build_response_object(
    resp_id: &str,
    created_at: u64,
    model: &str,
    status: &str,
    output: Vec<Json>,
    output_text: &str,
    usage: Option<Json>,
    timings: Option<&Json>,
) -> Json {
    let incomplete_details = if status == "incomplete" {
        json!({"reason": "max_output_tokens"})
    } else {
        Json::Null
    };
    let mut obj = Map::new();
    obj.insert("id".into(), resp_id.into());
    obj.insert("object".into(), "response".into());
    obj.insert("created_at".into(), created_at.into());
    obj.insert("status".into(), status.into());
    obj.insert("error".into(), Json::Null);
    obj.insert("incomplete_details".into(), incomplete_details);
    obj.insert("model".into(), model.into());
    obj.insert("output".into(), Json::Array(output));
    obj.insert("output_text".into(), output_text.into());
    if let Some(u) = usage {
        obj.insert("usage".into(), u);
    }
    if let Some(t) = timings {
        obj.insert("timings".into(), t.clone());
    }
    Json::Object(obj)
}

pub fn chat_json_to_response(chat: &Json, tools: &ToolRegistry) -> Json {
    let resp_id = to_resp_id(chat.get("id").and_then(Json::as_str).unwrap_or(""));
    let created_at = chat
        .get("created")
        .and_then(Json::as_u64)
        .unwrap_or_else(unix_secs);
    let model = chat.get("model").and_then(Json::as_str).unwrap_or("");
    let choice = chat
        .get("choices")
        .and_then(Json::as_array)
        .and_then(|a| a.first());
    let finish = choice
        .and_then(|c| c.get("finish_reason"))
        .and_then(Json::as_str)
        .unwrap_or("stop");
    let status = generation_status(finish);
    let msg = choice.and_then(|c| c.get("message"));
    let content = msg
        .and_then(|m| m.get("content"))
        .and_then(Json::as_str)
        .unwrap_or("");
    let reasoning = msg
        .and_then(|m| m.get("reasoning_content"))
        .and_then(Json::as_str)
        .unwrap_or("");
    let mut calls = Vec::new();
    if let Some(arr) = msg
        .and_then(|m| m.get("tool_calls"))
        .and_then(Json::as_array)
    {
        for tc in arr {
            let cid = tc.get("id").and_then(Json::as_str).unwrap_or("").to_owned();
            let func = tc.get("function");
            let name = func
                .and_then(|f| f.get("name"))
                .and_then(Json::as_str)
                .unwrap_or("")
                .to_owned();
            let arguments = func
                .and_then(|f| f.get("arguments"))
                .and_then(Json::as_str)
                .unwrap_or("{}")
                .to_owned();
            calls.push((cid, name, arguments));
        }
    }
    let output = build_output_items(&resp_id, status, reasoning, content, &calls, tools);
    build_response_object(
        &resp_id,
        created_at,
        model,
        status,
        output,
        content,
        Some(map_usage(chat.get("usage"))),
        chat.get("timings"),
    )
}

fn sse_event(event: &str, payload: &Json) -> String {
    let mut s = String::with_capacity(event.len() + 128);
    s.push_str("event: ");
    s.push_str(event);
    s.push_str("\ndata: ");
    s.push_str(&payload.to_string());
    s.push_str("\n\n");
    s
}

#[derive(Default)]
struct StreamToolAcc {
    call_id: String,
    name: String,
    arguments: String,
    item_id: String,
    output_index: usize,
    opened: bool,
    closed: bool,
}

pub fn bridge_chat_stream(
    mut rx: mpsc::Receiver<String>,
    fallback_model: String,
    tools: ToolRegistry,
) -> mpsc::Receiver<String> {
    let (tx, out_rx) = mpsc::channel::<String>(64);
    tokio::spawn(async move {
        let mut resp_id = format!("resp_{}", unix_secs());
        let mut created_at = unix_secs();
        let mut model = fallback_model;
        let mut started = false;
        let mut seq: u64 = 0;
        let mut next_output_index: usize = 0;

        let mut reasoning_open = false;
        let mut reasoning_closed = false;
        let mut reasoning_index: usize = 0;
        let mut reasoning_text = String::new();

        let mut msg_open = false;
        let mut msg_index: usize = 0;
        let mut msg_text = String::new();

        let mut tool_acc: BTreeMap<usize, StreamToolAcc> = BTreeMap::new();
        let mut finish_reason: Option<String> = None;
        let mut upstream_error: Option<Json> = None;
        let mut last_usage: Option<Json> = None;
        let mut last_timings: Option<Json> = None;
        let mut completed_items: BTreeMap<usize, Json> = BTreeMap::new();

        let send_ev = async |tx: &mpsc::Sender<String>, ev: &str, mut val: Json, seq: &mut u64| {
            if let Some(o) = val.as_object_mut() {
                o.insert("type".into(), Json::String(ev.to_owned()));
                o.insert("sequence_number".into(), (*seq).into());
            }
            *seq += 1;
            tx.send(sse_event(ev, &val)).await.is_ok()
        };

        let mut buf = String::new();
        'outer: loop {
            let chunk = tokio::select! {
                biased;
                _ = tx.closed() => return,
                item = rx.recv() => match item {
                    Some(c) => c,
                    None => break,
                },
            };
            buf.push_str(&chunk);
            let Some(end) = buf.rfind('\n') else {
                continue;
            };
            // Borrow complete SSE lines, retaining any partial tail for the next chunk.
            for line in buf[..=end].split_terminator('\n') {
                let line = line.trim_end_matches('\r');
                if line.starts_with(':') {
                    if tx.send(format!("{line}\n\n")).await.is_err() {
                        return;
                    }
                    continue;
                }
                let Some(data) = line.strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data.is_empty() {
                    continue;
                }
                if data == "[DONE]" {
                    break 'outer;
                }
                let Ok(v) = serde_json::from_str::<Json>(data) else {
                    continue;
                };
                if let Some(err) = v.get("error").filter(|e| !e.is_null()) {
                    upstream_error = Some(err.clone());
                    break 'outer;
                }
                if !started {
                    if let Some(id) = v.get("id").and_then(Json::as_str) {
                        resp_id = to_resp_id(id);
                    }
                    if let Some(c) = v.get("created").and_then(Json::as_u64) {
                        created_at = c;
                    }
                    if let Some(m) = v.get("model").and_then(Json::as_str) {
                        model = m.to_owned();
                    }
                    let base = build_response_object(
                        &resp_id,
                        created_at,
                        &model,
                        "in_progress",
                        Vec::new(),
                        "",
                        None,
                        None,
                    );
                    if !send_ev(&tx, "response.created", json!({"response": base}), &mut seq).await
                    {
                        return;
                    }
                    if !send_ev(
                        &tx,
                        "response.in_progress",
                        json!({"response": base}),
                        &mut seq,
                    )
                    .await
                    {
                        return;
                    }
                    started = true;
                }
                if let Some(u) = v.get("usage") {
                    if !u.is_null() {
                        last_usage = Some(u.clone());
                    }
                }
                if let Some(t) = v.get("timings") {
                    if !t.is_null() {
                        last_timings = Some(t.clone());
                    }
                }
                let Some(choice) = v
                    .get("choices")
                    .and_then(Json::as_array)
                    .and_then(|a| a.first())
                else {
                    continue;
                };
                if let Some(fr) = choice.get("finish_reason").and_then(Json::as_str) {
                    finish_reason = Some(fr.to_owned());
                }
                let Some(delta) = choice.get("delta") else {
                    continue;
                };

                // 1. Reasoning delta
                if let Some(rd) = delta.get("reasoning_content").and_then(Json::as_str) {
                    if !rd.is_empty() {
                        if !reasoning_open {
                            reasoning_index = next_output_index;
                            next_output_index += 1;
                            let item = json!({
                                "id": format!("rs_{resp_id}"),
                                "type": "reasoning",
                                "status": "in_progress",
                                "summary": [],
                            });
                            if !send_ev(
                                &tx,
                                "response.output_item.added",
                                json!({"output_index": reasoning_index, "item": item}),
                                &mut seq,
                            )
                            .await
                            {
                                return;
                            }
                            if !send_ev(
                                &tx,
                                "response.reasoning_summary_part.added",
                                json!({
                                    "item_id": format!("rs_{resp_id}"),
                                    "output_index": reasoning_index,
                                    "summary_index": 0,
                                    "part": {"type": "summary_text", "text": ""},
                                }),
                                &mut seq,
                            )
                            .await
                            {
                                return;
                            }
                            reasoning_open = true;
                        }
                        reasoning_text.push_str(rd);
                        if !send_ev(
                            &tx,
                            "response.reasoning_summary_text.delta",
                            json!({
                                "item_id": format!("rs_{resp_id}"),
                                "output_index": reasoning_index,
                                "summary_index": 0,
                                "delta": rd,
                            }),
                            &mut seq,
                        )
                        .await
                        {
                            return;
                        }
                    }
                }

                // 2. Assistant output_text delta
                if let Some(cd) = delta.get("content").and_then(Json::as_str) {
                    if !cd.is_empty() {
                        if reasoning_open && !reasoning_closed {
                            let item = json!({
                                "id": format!("rs_{resp_id}"),
                                "type": "reasoning",
                                "status": "completed",
                                "summary": [{"type": "summary_text", "text": reasoning_text}],
                            });
                            if !send_ev(
                                &tx,
                                "response.reasoning_summary_text.done",
                                json!({
                                    "item_id": format!("rs_{resp_id}"),
                                    "output_index": reasoning_index,
                                    "summary_index": 0,
                                    "text": reasoning_text,
                                }),
                                &mut seq,
                            )
                            .await
                                || !send_ev(
                                    &tx,
                                    "response.reasoning_summary_part.done",
                                    json!({
                                        "item_id": format!("rs_{resp_id}"),
                                        "output_index": reasoning_index,
                                        "summary_index": 0,
                                        "part": {"type": "summary_text", "text": reasoning_text},
                                    }),
                                    &mut seq,
                                )
                                .await
                                || !send_ev(
                                    &tx,
                                    "response.output_item.done",
                                    json!({"output_index": reasoning_index, "item": item}),
                                    &mut seq,
                                )
                                .await
                            {
                                return;
                            }
                            completed_items.insert(reasoning_index, item);
                            reasoning_closed = true;
                        }
                        if !msg_open {
                            msg_index = next_output_index;
                            next_output_index += 1;
                            let item = json!({
                                "id": format!("msg_{resp_id}"),
                                "type": "message",
                                "status": "in_progress",
                                "role": "assistant",
                                "content": [],
                            });
                            if !send_ev(
                                &tx,
                                "response.output_item.added",
                                json!({"output_index": msg_index, "item": item}),
                                &mut seq,
                            )
                            .await
                                || !send_ev(
                                    &tx,
                                    "response.content_part.added",
                                    json!({
                                        "item_id": format!("msg_{resp_id}"),
                                        "output_index": msg_index,
                                        "content_index": 0,
                                        "part": {"type": "output_text", "text": "", "annotations": []},
                                    }),
                                    &mut seq,
                                )
                                .await
                            {
                                return;
                            }
                            msg_open = true;
                        }
                        msg_text.push_str(cd);
                        if !send_ev(
                            &tx,
                            "response.output_text.delta",
                            json!({
                                "item_id": format!("msg_{resp_id}"),
                                "output_index": msg_index,
                                "content_index": 0,
                                "delta": cd,
                            }),
                            &mut seq,
                        )
                        .await
                        {
                            return;
                        }
                    }
                }

                // 3. Tool call deltas
                if let Some(tcs) = delta.get("tool_calls").and_then(Json::as_array) {
                    if reasoning_open && !reasoning_closed {
                        let item = json!({
                            "id": format!("rs_{resp_id}"),
                            "type": "reasoning",
                            "status": "completed",
                            "summary": [{"type": "summary_text", "text": reasoning_text}],
                        });
                        if !send_ev(
                            &tx,
                            "response.reasoning_summary_text.done",
                            json!({
                                "item_id": format!("rs_{resp_id}"),
                                "output_index": reasoning_index,
                                "summary_index": 0,
                                "text": reasoning_text,
                            }),
                            &mut seq,
                        )
                        .await
                            || !send_ev(
                                &tx,
                                "response.reasoning_summary_part.done",
                                json!({
                                    "item_id": format!("rs_{resp_id}"),
                                    "output_index": reasoning_index,
                                    "summary_index": 0,
                                    "part": {"type": "summary_text", "text": reasoning_text},
                                }),
                                &mut seq,
                            )
                            .await
                            || !send_ev(
                                &tx,
                                "response.output_item.done",
                                json!({"output_index": reasoning_index, "item": item}),
                                &mut seq,
                            )
                            .await
                        {
                            return;
                        }
                        completed_items.insert(reasoning_index, item);
                        reasoning_closed = true;
                    }
                    for tc in tcs {
                        let idx = tc.get("index").and_then(Json::as_u64).unwrap_or(0) as usize;
                        let entry = tool_acc.entry(idx).or_default();
                        if let Some(id) = tc.get("id").and_then(Json::as_str) {
                            if !id.is_empty() {
                                entry.call_id = id.to_owned();
                            }
                        }
                        if let Some(func) = tc.get("function") {
                            if let Some(name) = func.get("name").and_then(Json::as_str) {
                                if !name.is_empty() {
                                    entry.name.push_str(name);
                                }
                            }
                            if let Some(args) = func.get("arguments").and_then(Json::as_str) {
                                if !entry.opened && !entry.name.is_empty() {
                                    entry.output_index = next_output_index;
                                    next_output_index += 1;
                                    if entry.call_id.is_empty() {
                                        entry.call_id = format!("call_{resp_id}_{idx}");
                                    }
                                    let is_custom = tools.custom_tools.contains(&entry.name);
                                    entry.item_id = if is_custom {
                                        format!("ctc_{resp_id}_{idx}")
                                    } else {
                                        format!("fc_{resp_id}_{idx}")
                                    };
                                    let item = tools.tool_call_item(
                                        &entry.item_id,
                                        &entry.call_id,
                                        &entry.name,
                                        "",
                                        "in_progress",
                                    );
                                    if !send_ev(
                                        &tx,
                                        "response.output_item.added",
                                        json!({"output_index": entry.output_index, "item": item}),
                                        &mut seq,
                                    )
                                    .await
                                    {
                                        return;
                                    }
                                    entry.opened = true;
                                }
                                if !args.is_empty() {
                                    entry.arguments.push_str(args);
                                    if entry.opened
                                        && !tools.custom_tools.contains(&entry.name)
                                        && !send_ev(
                                            &tx,
                                            "response.function_call_arguments.delta",
                                            json!({
                                                "item_id": entry.item_id,
                                                "output_index": entry.output_index,
                                                "delta": args,
                                            }),
                                            &mut seq,
                                        )
                                        .await
                                    {
                                        return;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            buf.drain(..=end);
        }

        // Emit start events if the stream completed before producing any chunk.
        if !started {
            let base = build_response_object(
                &resp_id,
                created_at,
                &model,
                "in_progress",
                Vec::new(),
                "",
                None,
                None,
            );
            if !send_ev(&tx, "response.created", json!({"response": base}), &mut seq).await
                || !send_ev(
                    &tx,
                    "response.in_progress",
                    json!({"response": base}),
                    &mut seq,
                )
                .await
            {
                return;
            }
        }

        let status = generation_status(finish_reason.as_deref().unwrap_or("stop"));
        let item_status = if upstream_error.is_some() || finish_reason.is_none() {
            "incomplete"
        } else {
            status
        };
        // Close any open items cleanly.
        if reasoning_open && !reasoning_closed {
            let item = json!({
                "id": format!("rs_{resp_id}"),
                "type": "reasoning",
                "status": item_status,
                "summary": [{"type": "summary_text", "text": reasoning_text}],
            });
            if !send_ev(
                &tx,
                "response.reasoning_summary_text.done",
                json!({
                    "item_id": format!("rs_{resp_id}"),
                    "output_index": reasoning_index,
                    "summary_index": 0,
                    "text": reasoning_text,
                }),
                &mut seq,
            )
            .await
                || !send_ev(
                    &tx,
                    "response.reasoning_summary_part.done",
                    json!({
                        "item_id": format!("rs_{resp_id}"),
                        "output_index": reasoning_index,
                        "summary_index": 0,
                        "part": {"type": "summary_text", "text": reasoning_text},
                    }),
                    &mut seq,
                )
                .await
                || !send_ev(
                    &tx,
                    "response.output_item.done",
                    json!({"output_index": reasoning_index, "item": item}),
                    &mut seq,
                )
                .await
            {
                return;
            }
            completed_items.insert(reasoning_index, item);
        }
        if msg_open {
            let item = json!({
                "id": format!("msg_{resp_id}"),
                "type": "message",
                "status": item_status,
                "role": "assistant",
                "content": [{"type": "output_text", "text": msg_text, "annotations": []}],
            });
            if !send_ev(
                &tx,
                "response.output_text.done",
                json!({
                    "item_id": format!("msg_{resp_id}"),
                    "output_index": msg_index,
                    "content_index": 0,
                    "text": msg_text,
                }),
                &mut seq,
            )
            .await
                || !send_ev(
                    &tx,
                    "response.content_part.done",
                    json!({
                        "item_id": format!("msg_{resp_id}"),
                        "output_index": msg_index,
                        "content_index": 0,
                        "part": {"type": "output_text", "text": msg_text, "annotations": []},
                    }),
                    &mut seq,
                )
                .await
                || !send_ev(
                    &tx,
                    "response.output_item.done",
                    json!({"output_index": msg_index, "item": item}),
                    &mut seq,
                )
                .await
            {
                return;
            }
            completed_items.insert(msg_index, item);
        }
        for (idx, acc) in &mut tool_acc {
            if acc.closed || acc.name.is_empty() {
                continue;
            }
            let is_custom = tools.custom_tools.contains(&acc.name);
            if !acc.opened {
                acc.output_index = next_output_index;
                next_output_index += 1;
                if acc.call_id.is_empty() {
                    acc.call_id = format!("call_{resp_id}_{idx}");
                }
                acc.item_id = if is_custom {
                    format!("ctc_{resp_id}_{idx}")
                } else {
                    format!("fc_{resp_id}_{idx}")
                };
                let added =
                    tools.tool_call_item(&acc.item_id, &acc.call_id, &acc.name, "", "in_progress");
                if !send_ev(
                    &tx,
                    "response.output_item.added",
                    json!({"output_index": acc.output_index, "item": added}),
                    &mut seq,
                )
                .await
                {
                    return;
                }
                acc.opened = true;
            }
            let (local_name, _) = tools.resolve_output(&acc.name);
            let done_item = tools.tool_call_item(
                &acc.item_id,
                &acc.call_id,
                &acc.name,
                &acc.arguments,
                item_status,
            );
            if is_custom {
                let raw_in = extract_custom_input(&acc.arguments);
                if !send_ev(
                    &tx,
                    "response.custom_tool_call_input.done",
                    json!({
                        "item_id": acc.item_id,
                        "output_index": acc.output_index,
                        "input": raw_in,
                    }),
                    &mut seq,
                )
                .await
                {
                    return;
                }
            } else if !send_ev(
                &tx,
                "response.function_call_arguments.done",
                json!({
                    "item_id": acc.item_id,
                    "output_index": acc.output_index,
                    "name": local_name,
                    "arguments": acc.arguments,
                }),
                &mut seq,
            )
            .await
            {
                return;
            }
            if !send_ev(
                &tx,
                "response.output_item.done",
                json!({"output_index": acc.output_index, "item": done_item}),
                &mut seq,
            )
            .await
            {
                return;
            }
            completed_items.insert(acc.output_index, done_item);
            acc.closed = true;
        }

        if upstream_error.is_some() || finish_reason.is_none() {
            let err_obj = match upstream_error {
                Some(Json::Object(mut m)) => {
                    m.entry("code")
                        .or_insert_with(|| Json::String("server_error".into()));
                    m.entry("message")
                        .or_insert_with(|| Json::String("upstream generation failed".into()));
                    Json::Object(m)
                }
                Some(other) => json!({"code": "server_error", "message": other.to_string()}),
                None => json!({
                    "code": "stream_error",
                    "message": "upstream generation ended before completion"
                }),
            };
            let mut failed_resp = build_response_object(
                &resp_id,
                created_at,
                &model,
                "failed",
                completed_items.into_values().collect(),
                &msg_text,
                last_usage.as_ref().map(|u| map_usage(Some(u))),
                last_timings.as_ref(),
            );
            if let Some(o) = failed_resp.as_object_mut() {
                o.insert("error".into(), err_obj);
            }
            let _ = send_ev(
                &tx,
                "response.failed",
                json!({"response": failed_resp}),
                &mut seq,
            )
            .await;
            return;
        }

        let done_event = if status == "incomplete" {
            "response.incomplete"
        } else {
            "response.completed"
        };
        let final_resp = build_response_object(
            &resp_id,
            created_at,
            &model,
            status,
            completed_items.into_values().collect(),
            &msg_text,
            Some(map_usage(last_usage.as_ref())),
            last_timings.as_ref(),
        );
        let _ = send_ev(&tx, done_event, json!({"response": final_resp}), &mut seq).await;
    });
    out_rx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translates_codex_responses_payload() {
        let req = json!({
            "model": "qwen4-35b-a3b-local",
            "stream": true,
            "instructions": "Be concise.",
            "prompt_cache_key": "sess-abc",
            "max_output_tokens": 256,
            "tools": [
                {
                    "type": "function",
                    "name": "exec_command",
                    "description": "Run shell command",
                    "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}
                },
                {
                    "type": "namespace",
                    "name": "mcp_ns",
                    "tools": [
                        {"type": "function", "name": "ping", "parameters": {"type": "object"}}
                    ]
                },
                {"type": "web_search", "external_web_access": true}
            ],
            "input": [
                {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "System policy"}]},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "List files"}]},
                {"type": "function_call", "call_id": "c1", "name": "exec_command", "arguments": "{\"cmd\":\"ls\"}"},
                {"type": "function_call_output", "call_id": "c1", "output": "README.md\n"}
            ]
        });
        let prep = parse_request(&req).ok().unwrap();
        assert!(prep.stream);
        assert_eq!(prep.prompt_cache_key.as_deref(), Some("sess-abc"));
        let msgs = prep.chat_body["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 5);
        assert_eq!(msgs[0]["role"], "system");
        assert_eq!(msgs[1]["role"], "system");
        assert_eq!(msgs[2]["role"], "user");
        assert_eq!(msgs[3]["role"], "assistant");
        assert_eq!(msgs[3]["tool_calls"][0]["id"], "c1");
        assert_eq!(msgs[4]["role"], "tool");
        assert_eq!(msgs[4]["tool_call_id"], "c1");
        let tools = prep.chat_body["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0]["function"]["name"], "exec_command");
        assert_eq!(tools[1]["function"]["name"], "mcp_ns.ping");
        assert_eq!(prep.chat_body["max_tokens"], 256);
    }

    #[test]
    fn translated_namespaced_custom_tool_supplies_a_draft_schema() {
        let request = json!({"input":"edit a file","tools":[{"type":"namespace","name":"editor",
            "tools":[{"type":"custom","name":"patch","description":"Apply an edit"}]}]});
        let prepared = parse_request(&request).ok().unwrap();
        let params = api::gen_params(&prepared.chat_body, true).unwrap();
        let templates = params.tool_templates.unwrap();
        assert!(templates
            .iter()
            .any(|t| t == "{\"name\":\"editor.patch\",\"arguments\":{\"input\":\""));
        assert!(templates.iter().all(|t| !t.contains("Apply an edit")));
    }

    #[test]
    fn converts_chat_json_with_tool_call_to_responses_object() {
        let chat = json!({
            "id": "chatcmpl-42",
            "created": 1700000000u64,
            "model": "qwen4-35b-a3b-local",
            "choices": [{
                "finish_reason": "tool_calls",
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Running now.",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "exec_command", "arguments": "{\"cmd\":\"pwd\"}"}
                    }]
                }
            }],
            "usage": {"prompt_tokens": 120, "completion_tokens": 15, "total_tokens": 135}
        });
        let resp = chat_json_to_response(&chat, &ToolRegistry::default());
        assert_eq!(resp["id"], "resp_42");
        assert_eq!(resp["object"], "response");
        assert_eq!(resp["status"], "completed");
        assert_eq!(resp["output_text"], "Running now.");
        assert_eq!(resp["output"].as_array().unwrap().len(), 2);
        assert_eq!(resp["output"][0]["type"], "message");
        assert_eq!(resp["output"][1]["type"], "function_call");
        assert_eq!(resp["output"][1]["call_id"], "call_1");
        assert_eq!(resp["usage"]["input_tokens"], 120);
        assert_eq!(resp["usage"]["output_tokens"], 15);
    }

    #[tokio::test]
    async fn token_limit_marks_only_unfinished_items_in_json_and_stream() {
        for (message, expected) in [
            (json!({"reasoning_content":"thinking"}), vec!["incomplete"]),
            (
                json!({"reasoning_content":"done", "content":"partial"}),
                vec!["completed", "incomplete"],
            ),
            (
                json!({"tool_calls":[{"index":0,"id":"call_a","function":{"name":"test","arguments":"{"}}]}),
                vec!["incomplete"],
            ),
        ] {
            let chat =
                json!({"choices":[{"message":message,"delta":message,"finish_reason":"length"}]});
            let response = chat_json_to_response(&chat, &ToolRegistry::default());
            let check = |value: &Json| {
                assert_eq!(value["status"], "incomplete");
                assert_eq!(value["incomplete_details"]["reason"], "max_output_tokens");
                assert_eq!(
                    value["output"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|i| i["status"].as_str().unwrap())
                        .collect::<Vec<_>>(),
                    expected
                );
            };
            check(&response);
            let (tx, rx) = mpsc::channel(1);
            tx.send(format!("data: {chat}\n\ndata: [DONE]\n\n"))
                .await
                .unwrap();
            drop(tx);
            let mut events = bridge_chat_stream(rx, "test".into(), ToolRegistry::default());
            let mut statuses = Vec::new();
            let mut terminal = None;
            while let Some(frame) = events.recv().await {
                let (_, data) = frame.split_once("data: ").unwrap();
                let event: Json = serde_json::from_str(data).unwrap();
                match event["type"].as_str().unwrap() {
                    "response.output_item.done" => {
                        statuses.push(event["item"]["status"].as_str().unwrap().to_owned())
                    }
                    "response.incomplete" => terminal = Some(event),
                    _ => {}
                }
            }
            assert_eq!(statuses, expected);
            check(&terminal.unwrap()["response"]);
        }
    }

    #[tokio::test]
    async fn bridges_chat_sse_stream_to_responses_events() {
        let (tx, rx) = mpsc::channel(16);
        let chunks = [
            json!({
                "id": "chatcmpl-9",
                "created": 1700000001u64,
                "model": "qwen4-35b-a3b-local",
                "choices": [{"index": 0, "finish_reason": null, "delta": {"role": "assistant", "content": "Hi "}}]
            }),
            json!({
                "id": "chatcmpl-9",
                "created": 1700000001u64,
                "model": "qwen4-35b-a3b-local",
                "choices": [{"index": 0, "finish_reason": null, "delta": {"content": "there"}}]
            }),
            json!({
                "id": "chatcmpl-9",
                "created": 1700000001u64,
                "model": "qwen4-35b-a3b-local",
                "choices": [{"index": 0, "finish_reason": "stop", "delta": {}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
            }),
        ];
        // Split a line across chunks and coalesce multiple events in one read.
        tx.send(format!("data: {}\r\n\r\nda", chunks[0]))
            .await
            .unwrap();
        tx.send(format!(
            "ta: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
            chunks[1], chunks[2]
        ))
        .await
        .unwrap();
        drop(tx);

        let mut out_rx = bridge_chat_stream(rx, "fallback".into(), ToolRegistry::default());
        let mut all = String::new();
        while let Some(b) = out_rx.recv().await {
            all.push_str(&b);
        }
        assert!(all.contains("event: response.created\n"));
        assert!(all.contains("event: response.output_text.delta\n"));
        assert!(all.contains("\"delta\":\"Hi \""));
        assert!(all.contains("\"delta\":\"there\""));
        assert!(all.contains("event: response.output_text.done\n"));
        assert!(all.contains("event: response.completed\n"));
        assert!(all.contains("\"output_text\":\"Hi there\""));
    }

    #[tokio::test]
    async fn forwards_keepalive_comments_and_propagates_upstream_error_as_failed() {
        let (tx, rx) = mpsc::channel(16);
        tx.send(": prefill\n\n".into()).await.unwrap();
        tx.send(
            "data: {\"error\":{\"message\":\"context exceeded\",\"type\":\"server_error\"}}\n\n"
                .into(),
        )
        .await
        .unwrap();
        drop(tx);

        let mut out_rx = bridge_chat_stream(rx, "test-model".into(), ToolRegistry::default());
        let mut all = String::new();
        while let Some(b) = out_rx.recv().await {
            all.push_str(&b);
        }
        assert!(all.contains(": prefill\n\n"));
        assert!(all.contains("event: response.failed\n"));
        assert!(all.contains("context exceeded"));
        assert!(!all.contains("event: response.completed\n"));
    }

    #[tokio::test]
    async fn drops_upstream_receiver_immediately_when_downstream_closes() {
        let (tx, rx) = mpsc::channel::<String>(4);
        let out_rx = bridge_chat_stream(rx, "test-model".into(), ToolRegistry::default());
        drop(out_rx);
        tokio::time::timeout(std::time::Duration::from_secs(2), tx.closed())
            .await
            .expect("upstream receiver should drop on downstream close");
    }

    #[test]
    fn roundtrips_namespaced_tool_calls() {
        let req = json!({
            "model": "qwen4-35b-a3b-local",
            "tools": [{
                "type": "namespace",
                "name": "mcp_ns",
                "tools": [{"type": "function", "name": "ping", "parameters": {"type": "object"}}]
            }],
            "input": [
                {"type": "message", "role": "user", "content": "ping"},
                {"type": "function_call", "call_id": "c1", "namespace": "mcp_ns", "name": "ping", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1", "output": "pong"}
            ]
        });
        let prep = parse_request(&req).ok().unwrap();
        assert_eq!(
            prep.chat_body["messages"][1]["tool_calls"][0]["function"]["name"],
            "mcp_ns.ping"
        );
        let chat = json!({
            "id": "chatcmpl-ns",
            "created": 1700000002u64,
            "model": "qwen4-35b-a3b-local",
            "choices": [{
                "finish_reason": "tool_calls",
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": "call_ns",
                        "type": "function",
                        "function": {"name": "mcp_ns.ping", "arguments": "{}"}
                    }]
                }
            }],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}
        });
        let resp = chat_json_to_response(&chat, &prep.tools);
        assert_eq!(resp["output"][0]["type"], "function_call");
        assert_eq!(resp["output"][0]["namespace"], "mcp_ns");
        assert_eq!(resp["output"][0]["name"], "ping");
    }

    #[test]
    fn codex_discovery_helpers_and_service_tier_forwarding() {
        assert!(has_client_version("client_version=0.177.4"));
        assert!(has_client_version("foo=1&client_version=0.177.4&bar=2"));
        assert!(!has_client_version(""));
        assert!(!has_client_version("foo=bar"));

        let strict = codex_model_info("nemochonk-nano-95b", "strict", 65536, 0, true, false);
        assert_eq!(strict["slug"], "nemochonk-nano-95b");
        assert_eq!(strict["display_name"], "nemochonk-nano-95b");
        assert_eq!(strict["visibility"], "list");
        assert_eq!(strict["supported_in_api"], true);
        assert_eq!(strict["context_window"], 65536);
        assert_eq!(strict["additional_speed_tiers"], json!(["fast"]));
        assert_eq!(strict["service_tiers"][0]["id"], "priority");

        let fast = codex_model_info("nemochonk-nano-95b:fast", "fast", 65536, 1, false, false);
        assert_eq!(fast["slug"], "nemochonk-nano-95b:fast");
        assert_eq!(fast["display_name"], "nemochonk-nano-95b:fast (Fast)");
        assert_eq!(fast["visibility"], "list");
        assert_eq!(fast["priority"], 1);
        assert_eq!(fast["additional_speed_tiers"], json!([]));
        assert_eq!(fast["service_tiers"], json!([]));

        let req = json!({
            "model": "nemochonk-nano-95b",
            "input": "hello",
            "service_tier": "priority",
            "oxe_fast": false,
            "oxe_mode": "strict"
        });
        let prep = parse_request(&req).ok().unwrap();
        assert_eq!(prep.chat_body["service_tier"], "priority");
        assert_eq!(prep.chat_body["oxe_fast"], false);
        assert_eq!(prep.chat_body["oxe_mode"], "strict");
    }

    #[test]
    fn codex_descriptions_distinguish_instant_and_reloadable_modes() {
        for mode in ["strict", "fast", "turbo", "1m"] {
            let instant = codex_model_info("demo", mode, 4096, 0, false, false);
            let reload = codex_model_info("demo", mode, 4096, 0, false, true);
            assert!(instant["description"]
                .as_str()
                .unwrap()
                .ends_with("Instant switch."));
            assert!(reload["description"]
                .as_str()
                .unwrap()
                .ends_with("Reloads on switch."));
        }
    }

    #[test]
    fn codex_model_info_satisfies_strict_codex_0177_schema() {
        for (slug, mode, has_fast) in [
            ("nemochonk-nano-95b", "strict", true),
            ("nemochonk-nano-95b:fast", "fast", false),
        ] {
            let entry = codex_model_info(slug, mode, 65536, 0, has_fast, false);
            let obj = entry.as_object().expect("ModelInfo must be a JSON object");
            assert_eq!(obj["slug"].as_str(), Some(slug));
            assert!(obj["display_name"].as_str().is_some());
            assert!(obj["description"].as_str().is_some());
            assert!(obj["default_reasoning_level"].as_str().is_some());
            assert!(obj["supported_reasoning_levels"].is_array());
            assert!(obj["default_reasoning_summary"].as_str().is_some());
            assert_eq!(obj["support_verbosity"].as_bool(), Some(false));
            assert_eq!(obj["shell_type"].as_str(), Some("unified_exec"));
            assert_eq!(obj["visibility"].as_str(), Some("list"));
            assert_eq!(obj["supported_in_api"].as_bool(), Some(true));
            assert!(obj["priority"].as_i64().is_some());
            assert_eq!(obj["context_window"].as_u64(), Some(65536));
            assert_eq!(obj["effective_context_window_percent"].as_u64(), Some(95));
            assert_eq!(
                obj["experimental_supported_tools"].as_array().map(Vec::len),
                Some(0)
            );
            assert!(obj["input_modalities"].is_array());
            let trunc = obj["truncation_policy"]
                .as_object()
                .expect("truncation_policy object");
            assert_eq!(trunc["mode"].as_str(), Some("tokens"));
            assert!(trunc["limit"].as_u64().is_some());
        }
    }
}
