//! OpenAI chat body -> template context, the way llama-server's `oaicompat_chat_params_parse`
//! and `common_chat_templates_apply_jinja` do it (messages are round-tripped through
//! `common_chat_msg` and its `to_json_oaicompat`, tools through `common_chat_tool`, then the
//! llama.cpp workarounds are applied).

use crate::template::{ChatTemplate, Format, GenPromptKey};
use minijinja::Value;
use serde_json::{json, Map, Value as Json};

#[derive(Debug)]
pub struct BadRequest(pub String);
impl std::fmt::Display for BadRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for BadRequest {}
fn bad(s: impl Into<String>) -> BadRequest {
    BadRequest(s.into())
}

#[derive(Clone, Debug, PartialEq)]
pub struct Tool {
    pub name: String,
    pub description: String,
    /// JSON schema of the parameters (`{}` -> `{"type":"object","properties":{}}` only for the parser)
    pub parameters: Json,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolChoice {
    Auto,
    Required,
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningFormat {
    None,
    Auto,
    Deepseek,
    DeepseekLegacy,
}

/// Server-level defaults (CLI flags of llama-server).
#[derive(Clone, Debug)]
pub struct ServerChatOptions {
    /// `--chat-template-kwargs` (values are JSON)
    pub chat_template_kwargs: Map<String, Json>,
    pub reasoning_format: ReasoningFormat,
    /// `--reasoning` default (true unless disabled); combined with the template's support
    pub enable_thinking: bool,
}

impl Default for ServerChatOptions {
    fn default() -> Self {
        ServerChatOptions {
            chat_template_kwargs: Map::new(),
            reasoning_format: ReasoningFormat::Deepseek,
            enable_thinking: true,
        }
    }
}

/// Everything the template, the parser and the sampler need from a chat request.
#[derive(Clone, Debug)]
pub struct ChatInputs {
    /// normalized messages as given to the template
    pub messages: Json,
    pub tools: Vec<Tool>,
    pub tool_choice: ToolChoice,
    pub parallel_tool_calls: bool,
    pub add_generation_prompt: bool,
    pub enable_thinking: bool,
    pub reasoning_format: ReasoningFormat,
    /// extra context: datetime/date_string + chat_template_kwargs
    pub extra: Map<String, Json>,
    /// per message (same index as `messages`): the `reasoning_content` string exactly as the
    /// client sent it, None when the field was absent or null. Normalization drops an empty
    /// string; ECHO needs the difference (Codex P1 review 1): absent = not sent (the engine may
    /// restore its own reasoning, O-96), an explicit string, the empty one included, is the
    /// client's edit and must match.
    pub reasoning_sent: Vec<Option<String>>,
    /// v0.2.0 H6: the request only prefills (`max_tokens: 0`), it generates nothing. Such a request
    /// may carry no user turn (a client preloading its system + tools prefix); see [`apply`].
    pub prefill_only: bool,
}

/// Result of applying the template.
#[derive(Clone, Debug)]
pub struct Applied {
    pub prompt: String,
    /// the part of the prompt added by add_generation_prompt (prepended to the output for parsing)
    pub generation_prompt: String,
    pub format: Format,
    pub thinking_start: Option<String>,
    pub thinking_end: Vec<String>,
}

fn tools_to_json(tools: &[Tool]) -> Json {
    Json::Array(
        tools
            .iter()
            .map(|t| {
                json!({"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}})
            })
            .collect(),
    )
}

/// `common_chat_tools_parse_oaicompat`
pub fn parse_tools(tools: &Json) -> Result<Vec<Tool>, BadRequest> {
    let mut out = Vec::new();
    match tools {
        Json::Null => {}
        Json::Array(a) => {
            for t in a {
                if t.get("type").and_then(Json::as_str) != Some("function") {
                    return Err(bad(format!(
                        "Failed to parse tools: Unsupported tool type: {t}"
                    )));
                }
                let f = t.get("function").ok_or_else(|| {
                    bad(format!("Failed to parse tools: Missing tool function: {t}"))
                })?;
                let name = f
                    .get("name")
                    .and_then(Json::as_str)
                    .ok_or_else(|| bad("Failed to parse tools: missing name"))?;
                out.push(Tool {
                    name: name.to_string(),
                    description: f
                        .get("description")
                        .and_then(Json::as_str)
                        .unwrap_or("")
                        .to_string(),
                    parameters: f.get("parameters").cloned().unwrap_or_else(|| json!({})),
                });
            }
        }
        _ => {
            return Err(bad(format!(
                "Failed to parse tools: Expected 'tools' to be an array, got {tools}"
            )))
        }
    }
    Ok(out)
}

/// `common_chat_msgs_parse_oaicompat` + `common_chat_msg::to_json_oaicompat` + workarounds
/// (developer->system, func_args_not_string).
pub fn normalize_messages(messages: &Json) -> Result<Json, BadRequest> {
    let arr = messages
        .as_array()
        .ok_or_else(|| bad("Expected 'messages' to be an array"))?;
    let mut out = Vec::with_capacity(arr.len());
    for m in arr {
        let m = m
            .as_object()
            .ok_or_else(|| bad(format!("Expected 'message' to be an object, got {m}")))?;
        let role = m
            .get("role")
            .and_then(Json::as_str)
            .ok_or_else(|| bad("Missing 'role' in message"))?;
        let has_content = m.contains_key("content");
        let has_tool_calls = m.contains_key("tool_calls");
        if !has_content && !has_tool_calls {
            return Err(bad("Expected 'content' or 'tool_calls'"));
        }
        let mut j = Map::new();
        j.insert(
            "role".into(),
            Json::String(if role == "developer" {
                "system".into()
            } else {
                role.into()
            }),
        );
        let content = match m.get("content") {
            Some(Json::String(s)) => Json::String(s.clone()),
            Some(Json::Array(parts)) => {
                let mut ps = Vec::new();
                for p in parts {
                    let ty = p
                        .get("type")
                        .and_then(Json::as_str)
                        .ok_or_else(|| bad(format!("Missing content part type: {p}")))?;
                    match ty {
                        "text" | "media_marker" => {
                            let text = p.get("text").and_then(Json::as_str).unwrap_or("");
                            ps.push(json!({"type": ty, "text": text}));
                        }
                        "tool_reference" => {
                            ps.push(json!({"type": ty, "name": p.get("name").cloned().unwrap_or(Json::Null)}));
                        }
                        // OpenAI answers a non-vision model's image part with a 400 too
                        "image_url" | "input_audio" | "file" | "image" | "video" | "audio"
                        | "input_image" => {
                            return Err(bad(format!(
                            "Unsupported content part type: \"{ty}\" (this model takes text only)"
                        )))
                        }
                        _ => return Err(bad(format!("Unsupported content part type: \"{ty}\""))),
                    }
                }
                if ps.is_empty() {
                    Json::String(String::new())
                } else {
                    Json::Array(ps)
                }
            }
            Some(Json::Null) | None => Json::String(String::new()),
            Some(c) => {
                return Err(bad(format!(
                    "Invalid 'content' type: expected string or array, got {c}"
                )))
            }
        };
        j.insert("content".into(), content);
        if let Some(r) = m.get("reasoning_content").and_then(Json::as_str) {
            if !r.is_empty() {
                j.insert("reasoning_content".into(), Json::String(r.into()));
            }
        }
        if let Some(n) = m.get("name").and_then(Json::as_str) {
            if !n.is_empty() {
                j.insert("name".into(), Json::String(n.into()));
            }
        }
        if let Some(n) = m.get("tool_call_id").and_then(Json::as_str) {
            if !n.is_empty() {
                j.insert("tool_call_id".into(), Json::String(n.into()));
            }
        }
        if let Some(tcs) = m.get("tool_calls").and_then(Json::as_array) {
            if !tcs.is_empty() {
                let mut v = Vec::new();
                for tc in tcs {
                    if tc.get("type").and_then(Json::as_str) != Some("function") {
                        return Err(bad(format!("Unsupported tool call type: {tc}")));
                    }
                    let f = tc
                        .get("function")
                        .ok_or_else(|| bad("Missing tool call function"))?;
                    let name = f
                        .get("name")
                        .and_then(Json::as_str)
                        .ok_or_else(|| bad("Missing tool call name"))?;
                    // func_args_not_string: the template sees parsed arguments
                    let args = match f.get("arguments") {
                        Some(Json::String(s)) => serde_json::from_str::<Json>(s).map_err(|e| {
                            bad(format!("Failed to parse tool call arguments as JSON: {e}"))
                        })?,
                        Some(a) => a.clone(),
                        None => return Err(bad("Missing tool call arguments")),
                    };
                    let mut o = Map::new();
                    o.insert("type".into(), "function".into());
                    o.insert("function".into(), json!({"name": name, "arguments": args}));
                    if let Some(id) = tc.get("id").and_then(Json::as_str) {
                        if !id.is_empty() {
                            o.insert("id".into(), Json::String(id.into()));
                        }
                    }
                    v.push(Json::Object(o));
                }
                j.insert("tool_calls".into(), Json::Array(v));
            }
        }
        out.push(Json::Object(j));
    }
    Ok(Json::Array(out))
}

fn reasoning_format_from_name(s: &str) -> Result<ReasoningFormat, BadRequest> {
    Ok(match s {
        "none" => ReasoningFormat::None,
        "auto" => ReasoningFormat::Auto,
        "deepseek" => ReasoningFormat::Deepseek,
        "deepseek-legacy" => ReasoningFormat::DeepseekLegacy,
        _ => return Err(bad(format!("Unknown reasoning format: {s}"))),
    })
}

/// `oaicompat_chat_params_parse` (the template-related part).
pub fn chat_inputs(
    body: &Json,
    opt: &ServerChatOptions,
    tmpl: &ChatTemplate,
) -> Result<ChatInputs, BadRequest> {
    let messages = body
        .get("messages")
        .ok_or_else(|| bad("'messages' is required"))?;
    for m in messages
        .as_array()
        .ok_or_else(|| bad("Expected 'messages' to be an array"))?
    {
        let role = m.get("role").and_then(Json::as_str).unwrap_or("");
        if role != "assistant" && m.get("content").is_none() {
            return Err(bad("All non-assistant messages must contain 'content'"));
        }
        if role == "assistant" && m.get("content").is_none() && m.get("tool_calls").is_none() {
            return Err(bad(
                "Assistant message must contain either 'content' or 'tool_calls'!",
            ));
        }
    }
    let mut tools = parse_tools(body.get("tools").unwrap_or(&Json::Null))?;
    let tool_choice = match body.get("tool_choice") {
        None | Some(Json::Null) => ToolChoice::Auto,
        Some(Json::String(s)) => match s.as_str() {
            "auto" => ToolChoice::Auto,
            "none" => ToolChoice::None,
            "required" => ToolChoice::Required,
            _ => return Err(bad(format!("Invalid tool_choice: {s}"))),
        },
        // OpenAI's named-function form {"type":"function","function":{"name":N}} (llama-server
        // rejects it): call N, i.e. tool_choice "required" with the tool list cut to N
        Some(o) => match o.pointer("/function/name").and_then(Json::as_str) {
            Some(name)
                if o.get("type").and_then(Json::as_str).unwrap_or("function") == "function" =>
            {
                if !tools.iter().any(|t| t.name == name) {
                    return Err(bad(format!(
                        "Invalid tool_choice: function {name} is not in 'tools'"
                    )));
                }
                tools.retain(|t| t.name == name);
                ToolChoice::Required
            }
            _ => match o.get("type").and_then(Json::as_str) {
                Some("auto") => ToolChoice::Auto,
                Some("none") => ToolChoice::None,
                Some("required") | Some("any") => ToolChoice::Required,
                _ => return Err(bad(format!("Invalid tool_choice: {o}"))),
            },
        },
    };
    let mut msgs = normalize_messages(messages)?;
    let reasoning_sent = messages
        .as_array()
        .map(|a| {
            a.iter()
                .map(|m| {
                    m.get("reasoning_content")
                        .and_then(Json::as_str)
                        .map(str::to_string)
                })
                .collect()
        })
        .unwrap_or_default();
    // a system message after the first message (agents insert reminders mid-conversation): the
    // Qwen templates reject it, so it is passed on as a user message at the same position
    if let Json::Array(a) = &mut msgs {
        for m in a.iter_mut().skip(1) {
            if m.get("role").and_then(Json::as_str) == Some("system") {
                if let Some(o) = m.as_object_mut() {
                    o.insert("role".into(), Json::String("user".into()));
                }
            }
        }
    }
    // A trailing assistant message (F9, OpenAI v1): with the generation prompt (the default) it is a
    // finished history turn and the reply is a NEW assistant turn after it, as the OpenAI API does;
    // ECHO treats it like any earlier turn (it is history, never a continuation prefix). This also
    // covers the v0.2.0 H6 prefill-only request (`max_tokens: 0`, `add_generation_prompt` false by
    // default there), which renders it as a finished turn without an opener. Only an explicit
    // continuation (llama-server's assistant prefill: `add_generation_prompt: false` on a request
    // that generates) is refused: the reply would extend the client's message in place.
    let limit = ["n_predict", "max_completion_tokens", "max_tokens"]
        .iter()
        .find_map(|k| body.get(*k).and_then(Json::as_i64));
    let continuation = limit != Some(0)
        && body.get("add_generation_prompt").and_then(Json::as_bool) == Some(false);
    if let Some(last) = msgs
        .as_array()
        .and_then(|a| a.last())
        .filter(|_| continuation)
    {
        if last.get("role").and_then(Json::as_str) == Some("assistant") {
            return Err(bad("continuing a trailing assistant message in place (add_generation_prompt: false) is not supported by this server; send it with the generation prompt (the default) to get a new assistant turn"));
        }
    }
    let mut extra = Map::new();
    extra.insert(
        "datetime".into(),
        Json::String(crate::template::strftime_now("%b %d %Y")),
    );
    extra.insert(
        "date_string".into(),
        Json::String(crate::template::strftime_now("%d %b %Y")),
    );
    let mut kwargs = opt.chat_template_kwargs.clone();
    if let Some(Json::Object(k)) = body.get("chat_template_kwargs") {
        for (a, b) in k {
            kwargs.insert(a.clone(), b.clone());
        }
    }
    let mut enable_thinking = opt.enable_thinking && tmpl.supports_thinking;
    match kwargs.get("enable_thinking") {
        Some(Json::Bool(b)) => enable_thinking = *b,
        Some(Json::String(_)) => {
            return Err(bad(
                "invalid type for \"enable_thinking\" (expected boolean, got string)",
            ))
        }
        _ => {}
    }
    // OpenAI `reasoning_effort` is the standard thinking switch (the model has an on/off switch, no
    // budget levels): `none` / `minimal` = off, `low` / `medium` / `high` / `xhigh` = on; absent or
    // null = the server default. An explicit `chat_template_kwargs.enable_thinking` in the request
    // wins. An unknown word switches nothing.
    let explicit = matches!(
        body.pointer("/chat_template_kwargs/enable_thinking"),
        Some(Json::Bool(_))
    );
    match body.get("reasoning_effort") {
        None | Some(Json::Null) => {}
        Some(Json::String(re)) => {
            let switch = match re.as_str() {
                "none" | "minimal" => Some(false),
                "low" | "medium" | "high" | "xhigh" => Some(tmpl.supports_thinking),
                _ => None,
            };
            if let (Some(on), false) = (switch, explicit) {
                enable_thinking = on;
            }
            // the template sees only the effort levels (`low` .. `xhigh`); the off words and an
            // unknown word are not passed on (a template that lists its efforts raises on any other)
            // Qwen4 has low, high (its default), xhigh and off. Let its template
            // choose the default for medium and resolve off from the explicit switch.
            if tmpl.source.contains("[MODEL_SETTINGS]") && tmpl.source.contains("[INST]") {
                let effort = match re.as_str() {
                    "max" | "xhigh" => "max",
                    "low" => "low",
                    _ => "high",
                };
                kwargs.insert("reasoning_effort".into(), Json::String(effort.into()));
            } else if tmpl.qwen4_efforts && (!enable_thinking || re == "medium") {
                kwargs.remove("reasoning_effort");
            } else if matches!(re.as_str(), "low" | "medium" | "high" | "xhigh") {
                kwargs.insert("reasoning_effort".into(), Json::String(re.clone()));
            } else {
                kwargs.remove("reasoning_effort");
            }
        }
        Some(_) => return Err(bad("\"reasoning_effort\" must be a string")),
    }
    for (k, v) in kwargs {
        extra.insert(k, v);
    }
    if tmpl.format.mistral_tools() {
        match tool_choice {
            ToolChoice::Required if tools.is_empty() => {
                return Err(bad("tool_choice requires tools"))
            }
            ToolChoice::Required => {
                extra.insert("tool_choice".into(), json!("required"));
            }
            ToolChoice::None => tools.clear(),
            ToolChoice::Auto => {}
        }
    }
    let reasoning_format = match body.get("reasoning_format").and_then(Json::as_str) {
        Some(s) => reasoning_format_from_name(s)?,
        None => opt.reasoning_format,
    };
    // llama.cpp: parallel_tool_calls defaults to the template caps (Qwen templates: true)
    let parallel_tool_calls = body
        .get("parallel_tool_calls")
        .and_then(Json::as_bool)
        .unwrap_or(true);
    let add_generation_prompt = body
        .get("add_generation_prompt")
        .and_then(Json::as_bool)
        .unwrap_or(true);
    if let Json::Array(a) = &mut msgs {
        let _ = a;
    }
    Ok(ChatInputs {
        messages: msgs,
        tools,
        tool_choice,
        parallel_tool_calls,
        add_generation_prompt,
        enable_thinking,
        reasoning_format,
        extra,
        reasoning_sent,
        prefill_only: limit == Some(0),
    })
}

#[derive(Debug)]
struct OrderedMap(Vec<(String, Value)>);

impl minijinja::value::Object for OrderedMap {
    fn repr(self: &std::sync::Arc<Self>) -> minijinja::value::ObjectRepr {
        minijinja::value::ObjectRepr::Map
    }

    fn get_value(self: &std::sync::Arc<Self>, key: &Value) -> Option<Value> {
        let k = key.as_str()?;
        self.0
            .iter()
            .find(|(ek, _)| ek == k)
            .map(|(_, v)| v.clone())
    }

    fn enumerate(self: &std::sync::Arc<Self>) -> minijinja::value::Enumerator {
        minijinja::value::Enumerator::Values(
            self.0
                .iter()
                .map(|(k, _)| Value::from(k.as_str()))
                .collect(),
        )
    }
}

fn tools_to_value(tools: &[Tool]) -> Value {
    let items: Vec<Value> = tools
        .iter()
        .map(|t| {
            let func = Value::from_object(OrderedMap(vec![
                ("name".into(), Value::from(t.name.as_str())),
                ("description".into(), Value::from(t.description.as_str())),
                (
                    "parameters".into(),
                    Value::from(minijinja::value::Serde(&t.parameters)),
                ),
            ]));
            Value::from_object(OrderedMap(vec![
                ("type".into(), Value::from("function")),
                ("function".into(), func),
            ]))
        })
        .collect();
    Value::from(items)
}

/// Build the minijinja context directly from `&ChatInputs` without cloning `messages`,
/// `tools` parameters, or `extra` JSON trees. Key precedence matches [`context`].
fn inputs_value(inp: &ChatInputs, add_generation_prompt: bool) -> Value {
    let mut pairs: Vec<(String, Value)> = Vec::with_capacity(inp.extra.len() + 4);
    if !inp.extra.contains_key("messages") {
        pairs.push((
            "messages".into(),
            Value::from(minijinja::value::Serde(&inp.messages)),
        ));
    }
    if !inp.extra.contains_key("enable_thinking") {
        pairs.push(("enable_thinking".into(), Value::from(inp.enable_thinking)));
    }
    if !inp.tools.is_empty() && !inp.extra.contains_key("tools") {
        pairs.push(("tools".into(), tools_to_value(&inp.tools)));
    }
    for (k, v) in &inp.extra {
        if add_generation_prompt && k == "add_generation_prompt" {
            continue;
        }
        pairs.push((k.clone(), Value::from(minijinja::value::Serde(v))));
    }
    if add_generation_prompt {
        pairs.push(("add_generation_prompt".into(), Value::from(true)));
    }
    Value::from_object(OrderedMap(pairs))
}

fn context(inp: &ChatInputs, add_generation_prompt: bool) -> Json {
    let mut ctx = Map::new();
    ctx.insert("messages".into(), inp.messages.clone());
    ctx.insert("enable_thinking".into(), Json::Bool(inp.enable_thinking));
    if !inp.tools.is_empty() {
        ctx.insert("tools".into(), tools_to_json(&inp.tools));
    }
    for (k, v) in &inp.extra {
        ctx.insert(k.clone(), v.clone());
    }
    if add_generation_prompt {
        ctx.insert("add_generation_prompt".into(), Json::Bool(true));
    }
    Json::Object(ctx)
}

fn diff_generation_prompt(no_gen: &str, gen: &str) -> String {
    let mut p = no_gen
        .bytes()
        .zip(gen.bytes())
        .take_while(|(a, b)| a == b)
        .count();
    while !gen.is_char_boundary(p) {
        p -= 1;
    }
    gen[p..].to_string()
}

/// Cache the template's `generation_prompt` suffix per `(enable_thinking, last_is_assistant, extra)`
/// using a tiny 1- or 2-message dummy render. Returns `Some(suffix)` when the template appends a
/// Statically prove that `source`'s `add_generation_prompt` branch is a top-level trailing block
/// whose output depends ONLY on `(add_generation_prompt, enable_thinking, bos_token, eos_token)`
/// and never on `messages`, `tools`, template namespace variables, or `extra` kwargs.
fn is_proven_constant_gen_prompt(source: &str) -> bool {
    let mut matches = source.match_indices("add_generation_prompt");
    let Some((first_idx, _)) = matches.next() else {
        return false;
    };
    if matches.next().is_some() {
        return false;
    }
    let Some(tag_start) = source[..first_idx].rfind("{%") else {
        return false;
    };
    if source[tag_start..first_idx].contains("%}") {
        return false;
    }

    // Check that all `{% if ... %}` and `{% for ... %}` blocks before `tag_start` are balanced
    // (so the `add_generation_prompt` block is strictly top-level, not nested under `if tools` etc.).
    let prefix = &source[..tag_start];
    let mut if_depth: isize = 0;
    let mut for_depth: isize = 0;
    let mut pos = 0usize;
    while let Some(rel) = prefix[pos..].find("{%") {
        let s = pos + rel + 2;
        let Some(end_rel) = prefix[s..].find("%}") else {
            return false;
        };
        let body = prefix[s..s + end_rel].trim_matches(|c: char| c.is_whitespace() || c == '-');
        let kw = body.split_whitespace().next().unwrap_or("");
        match kw {
            "if" => if_depth += 1,
            "endif" => {
                if_depth -= 1;
                if if_depth < 0 {
                    return false;
                }
            }
            "for" => for_depth += 1,
            "endfor" => {
                for_depth -= 1;
                if for_depth < 0 {
                    return false;
                }
            }
            _ => {}
        }
        pos = s + end_rel + 2;
    }
    if if_depth != 0 || for_depth != 0 {
        return false;
    }

    // Scan every Jinja `{% ... %}` and `{{ ... }}` tag in `source[tag_start..]`, skipping comments
    // `{# ... #}` and string literals, and require every identifier to be in the static allowlist.
    let tail = &source[tag_start..];
    let bytes = tail.as_bytes();
    let mut i = 0usize;
    let mut tail_if_depth: isize = 0;
    while i + 1 < bytes.len() {
        if bytes[i] == b'{' && matches!(bytes[i + 1], b'%' | b'{' | b'#') {
            let kind = bytes[i + 1];
            let close = match kind {
                b'%' => b"%} ",
                b'{' => b"}} ",
                _ => b"#} ",
            };
            i += 2;
            if kind == b'#' {
                while i + 1 < bytes.len() && !(bytes[i] == b'#' && bytes[i + 1] == b'}') {
                    i += 1;
                }
                i = (i + 2).min(bytes.len());
                continue;
            }
            let tag_body_start = i;
            let mut in_quote: u8 = 0;
            let mut tag_body_end = None;
            while i + 1 < bytes.len() {
                let b = bytes[i];
                if in_quote != 0 {
                    if b == b'\\' && i + 1 < bytes.len() {
                        i += 2;
                        continue;
                    }
                    if b == in_quote {
                        in_quote = 0;
                    }
                    i += 1;
                    continue;
                }
                if b == b'\'' || b == b'"' {
                    in_quote = b;
                    i += 1;
                    continue;
                }
                if b == close[0] && bytes[i + 1] == close[1] {
                    tag_body_end = Some(i);
                    i += 2;
                    break;
                }
                i += 1;
            }
            let Some(end) = tag_body_end else {
                return false;
            };
            // Tokenize identifiers inside `tail[tag_body_start..end]` outside string literals.
            let tb = &bytes[tag_body_start..end];
            let mut j = 0usize;
            let mut first_ident = true;
            while j < tb.len() {
                let b = tb[j];
                if b == b'\'' || b == b'"' {
                    let q = b;
                    j += 1;
                    while j < tb.len() {
                        if tb[j] == b'\\' && j + 1 < tb.len() {
                            j += 2;
                            continue;
                        }
                        if tb[j] == q {
                            j += 1;
                            break;
                        }
                        j += 1;
                    }
                    continue;
                }
                if b.is_ascii_alphabetic() || b == b'_' {
                    let s = j;
                    j += 1;
                    while j < tb.len() && (tb[j].is_ascii_alphanumeric() || tb[j] == b'_') {
                        j += 1;
                    }
                    let ident = &tail[tag_body_start + s..tag_body_start + j];
                    if kind == b'%' && first_ident {
                        match ident {
                            "if" => tail_if_depth += 1,
                            "endif" => {
                                tail_if_depth -= 1;
                                if tail_if_depth < 0 {
                                    return false;
                                }
                            }
                            "elif" | "else" => {}
                            _ => return false,
                        }
                    }
                    first_ident = false;
                    let allowed = matches!(
                        ident,
                        "if" | "elif"
                            | "else"
                            | "endif"
                            | "is"
                            | "not"
                            | "and"
                            | "or"
                            | "in"
                            | "defined"
                            | "undefined"
                            | "true"
                            | "false"
                            | "none"
                            | "True"
                            | "False"
                            | "None"
                            | "add_generation_prompt"
                            | "enable_thinking"
                            | "bos_token"
                            | "eos_token"
                    );
                    if !allowed {
                        return false;
                    }
                } else {
                    j += 1;
                }
            }
        } else {
            i += 1;
        }
    }
    tail_if_depth == 0
}

/// Fast-path cached generation prompt lookup: returns `Some(suffix)` when `tmpl` is statically
/// proven to emit a constant suffix for `add_generation_prompt = true` independent of `messages`,
/// `tools`, and `extra`, or `None` when the caller should fall back to a full second render.
fn cached_generation_prompt(tmpl: &ChatTemplate, inp: &ChatInputs) -> Option<String> {
    if !tmpl.source.contains("add_generation_prompt") {
        return Some(String::new());
    }
    if !is_proven_constant_gen_prompt(&tmpl.source) {
        return None;
    }
    if inp.extra.contains_key("messages")
        || inp.extra.contains_key("add_generation_prompt")
        || inp.extra.contains_key("tools")
    {
        return None;
    }
    let last_is_assistant = inp
        .messages
        .as_array()
        .and_then(|a| a.last())
        .and_then(|m| m.get("role"))
        .and_then(Json::as_str)
        == Some("assistant");
    let extra_key = serde_json::to_string(&inp.extra).unwrap_or_default();
    let key = GenPromptKey {
        enable_thinking: inp.enable_thinking,
        last_is_assistant,
        extra_key,
    };
    if let Some(hit) = tmpl.gen_prompt_cache.lock().unwrap().get(&key).cloned() {
        return hit;
    }
    let dummy_msgs = if last_is_assistant {
        json!([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "ok"}
        ])
    } else {
        json!([{"role": "user", "content": "hi"}])
    };
    let dummy_val = |add_gen: bool| -> Value {
        let mut pairs: Vec<(String, Value)> = Vec::with_capacity(inp.extra.len() + 3);
        pairs.push((
            "messages".into(),
            Value::from(minijinja::value::Serde(&dummy_msgs)),
        ));
        if !inp.extra.contains_key("enable_thinking") {
            pairs.push(("enable_thinking".into(), Value::from(inp.enable_thinking)));
        }
        for (k, v) in &inp.extra {
            pairs.push((k.clone(), Value::from(minijinja::value::Serde(v))));
        }
        if add_gen {
            pairs.push(("add_generation_prompt".into(), Value::from(true)));
        }
        Value::from_object(OrderedMap(pairs))
    };
    let computed = match (
        tmpl.render_value(dummy_val(false)),
        tmpl.render_value(dummy_val(true)),
    ) {
        (Ok(no_gen), Ok(gen)) if gen.len() > no_gen.len() && gen.starts_with(&no_gen) => {
            Some(gen[no_gen.len()..].to_string())
        }
        _ => None,
    };
    let mut cache = tmpl.gen_prompt_cache.lock().unwrap();
    if cache.len() >= 64 {
        cache.clear();
    }
    cache.insert(key, computed.clone());
    computed
}

/// Placeholder user turn of [`prefix_only_render`] (never part of the returned prompt).
const PREFIX_PLACEHOLDER: [&str; 2] = ["prefix placeholder A", "prefix placeholder B"];

/// v0.2.0 H6 prefix preload: a prefill-only request without a generation prompt and without any
/// user message (a client warming its frozen system + tools prefix before the first prompt).
/// Templates that look for the last user query (Qwen3.5, Ornith: `No user query found in
/// messages.`) refuse to render such a conversation. The prefix is then rendered with one
/// placeholder user turn appended and cut at that turn's opener (`<|im_start|>user`), which is
/// exactly where the real first request (the same messages + the user's prompt) first differs:
/// the cut is a byte prefix of it, at a special token, so the tokens match too. Checked with two
/// different placeholders (the cut must not depend on the user text). None when the request does
/// not qualify or the template is not ChatML-shaped.
fn prefix_only_render(tmpl: &ChatTemplate, inp: &ChatInputs) -> Option<String> {
    let msgs = inp.messages.as_array()?;
    if !inp.prefill_only
        || inp.add_generation_prompt
        || msgs
            .iter()
            .any(|m| m.get("role").and_then(Json::as_str) == Some("user"))
    {
        return None;
    }
    let opener = format!("{IM_START}user");
    let cut = |text: &str| -> Option<String> {
        let mut with = inp.clone();
        let mut m = msgs.clone();
        m.push(json!({"role": "user", "content": text}));
        with.messages = Json::Array(m);
        let full = tmpl.render_ctx(&context(&with, false)).ok()?;
        let at = full.rfind(&opener)?;
        full[at..].contains(text).then(|| full[..at].to_string())
    };
    let a = cut(PREFIX_PLACEHOLDER[0])?;
    (cut(PREFIX_PLACEHOLDER[1])? == a).then_some(a)
}

/// `common_chat_templates_apply` for the supported formats.
pub fn apply(tmpl: &ChatTemplate, inp: &ChatInputs) -> Result<Applied, minijinja::Error> {
    let prompt = match tmpl.render_value(inputs_value(inp, inp.add_generation_prompt)) {
        Ok(p) => p,
        Err(e) => match prefix_only_render(tmpl, inp) {
            // nothing is generated, so there is no generation prompt to parse
            Some(prefix) => {
                let (thinking_start, thinking_end) = thinking_marks(tmpl);
                return Ok(Applied {
                    prompt: prefix,
                    generation_prompt: String::new(),
                    format: tmpl.format,
                    thinking_start,
                    thinking_end,
                });
            }
            None => return Err(e),
        },
    };
    let generation_prompt = if inp.add_generation_prompt {
        match cached_generation_prompt(tmpl, inp) {
            Some(cached) if prompt.ends_with(&cached) => cached,
            _ => {
                let no_gen = tmpl.render_value(inputs_value(inp, false))?;
                diff_generation_prompt(&no_gen, &prompt)
            }
        }
    } else if !tmpl.source.contains("add_generation_prompt") {
        String::new()
    } else {
        let gen = tmpl.render_value(inputs_value(inp, true))?;
        diff_generation_prompt(&prompt, &gen)
    };
    let (thinking_start, thinking_end) = thinking_marks(tmpl);
    Ok(Applied {
        prompt,
        generation_prompt,
        format: tmpl.format,
        thinking_start,
        thinking_end,
    })
}

fn thinking_marks(tmpl: &ChatTemplate) -> (Option<String>, Vec<String>) {
    if !tmpl.supports_thinking {
        return (None, vec![]);
    }
    (
        Some(tmpl.format.thinking_markers()[0].into()),
        tmpl.format
            .reasoning_ends()
            .iter()
            .map(|s| s.to_string())
            .collect(),
    )
}

/// Turn delimiters of ChatML templates (Qwen3.x, Ornith).
pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";

/// Byte offsets of the turn delimiters that the TEMPLATE wrote into `prompt` (CACHE-PERFECT M1).
/// Message text that holds delimiter text (`<|im_start|>assistant` in a user message, a tool
/// result that reads a chat template) becomes real delimiter tokens when the prompt is tokenized
/// with special parsing, so counting delimiters in the tokens cannot find the message spans.
/// When any string of the request holds delimiter text, the template is rendered once more with
/// that text replaced by same-length look-alikes (`<|im_xtart|>`, `<|im_exd|>`): every delimiter
/// left in that render is the template's own, at the same byte offset as in `prompt` (checked:
/// equal length, and the delimiter text sits at each offset in `prompt` too). Returns
/// (opener offsets, turn-end offsets), sorted; None when the check fails (the caller then treats
/// the layout as unknown and never splices).
#[expect(clippy::type_complexity)]
pub fn template_marks(
    tmpl: &ChatTemplate,
    inp: &ChatInputs,
    prompt: &str,
) -> Result<Option<(Vec<usize>, Vec<usize>)>, minijinja::Error> {
    fn dirty_str(s: &str) -> bool {
        s.contains(IM_START) || s.contains(IM_END)
    }
    fn dirty(v: &Json) -> bool {
        match v {
            Json::String(s) => dirty_str(s),
            Json::Array(a) => a.iter().any(dirty),
            Json::Object(m) => m.iter().any(|(k, v)| dirty_str(k) || dirty(v)),
            _ => false,
        }
    }
    fn dirty_inputs(inp: &ChatInputs) -> bool {
        dirty(&inp.messages)
            || inp
                .tools
                .iter()
                .any(|t| dirty_str(&t.name) || dirty_str(&t.description) || dirty(&t.parameters))
            || inp.extra.iter().any(|(k, v)| dirty_str(k) || dirty(v))
    }
    fn clean(v: &mut Json) {
        match v {
            Json::String(s) => {
                if s.contains(IM_START) || s.contains(IM_END) {
                    *s = s
                        .replace(IM_START, "<|im_xtart|>")
                        .replace(IM_END, "<|im_exd|>");
                }
            }
            Json::Array(a) => a.iter_mut().for_each(clean),
            // keys too (P2 review): `dirty` counts them, and a key left as it was would be read
            // as a delimiter of the template
            Json::Object(m) => {
                *m = std::mem::take(m)
                    .into_iter()
                    .map(|(k, mut v)| {
                        clean(&mut v);
                        (
                            k.replace(IM_START, "<|im_xtart|>")
                                .replace(IM_END, "<|im_exd|>"),
                            v,
                        )
                    })
                    .collect();
            }
            _ => {}
        }
    }
    let owned;
    let san: &str = if dirty_inputs(inp) {
        let mut c = context(inp, inp.add_generation_prompt);
        clean(&mut c);
        owned = tmpl.render_ctx(&c)?;
        if owned.len() != prompt.len() {
            return Ok(None);
        }
        &owned
    } else {
        prompt
    };
    let find = |pat: &str| -> Option<Vec<usize>> {
        let v: Vec<usize> = san.match_indices(pat).map(|(i, _)| i).collect();
        v.iter()
            .all(|&i| prompt.get(i..i + pat.len()) == Some(pat))
            .then_some(v)
    };
    match (find(IM_START), find(IM_END)) {
        (Some(s), Some(e)) => Ok(Some((s, e))),
        _ => Ok(None),
    }
}
