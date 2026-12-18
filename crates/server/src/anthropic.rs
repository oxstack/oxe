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
    let mut chat = json!({"model":field(b,"model")?});
    if !count {
        chat["max_tokens"] = b["max_tokens"]
            .as_i64()
            .filter(|n| *n > 0)
            .ok_or("max_tokens must be a positive integer")?
            .into();
        if let Some(priority) = b.get("priority") {
            chat["priority"] = priority.clone();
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

fn usage_counts(n_prompt: usize, n_decoded: usize, cache_n: usize) -> Json {
    let cached = cache_n.min(n_prompt);
    let uncached = n_prompt - cached;
    json!({"input_tokens":uncached,"output_tokens":n_decoded,"cache_read_input_tokens":cached})
}

fn usage(r: &GenResult) -> Json {
    usage_counts(r.n_prompt, r.n_decoded, r.timings.cache_n)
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
    msg["usage"] = json!({"input_tokens":input,"output_tokens":0,"cache_read_input_tokens":0});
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

    async fn post(port: u16, suffix: &str, b: &Json, status: u16) -> Json {
        let mut sock = tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .unwrap();
        let body = b.to_string();
        let req=format!("POST /v1/messages{suffix} HTTP/1.1\r\nHost: localhost:{port}\r\nx-api-key: test\r\nanthropic-version: 2023-06-01\r\nanthropic-beta: prompt-caching-2024-07-31\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len());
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
        assert_eq!(reply["usage"]["input_tokens"], count["input_tokens"]);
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
        assert_eq!(result["usage"]["input_tokens"], n["input_tokens"]);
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
            usage_counts(1000, 42, 900),
            json!({"input_tokens": 100, "output_tokens": 42, "cache_read_input_tokens": 900})
        );
        assert_eq!(
            usage_counts(100, 10, 250),
            json!({"input_tokens": 0, "output_tokens": 10, "cache_read_input_tokens": 100})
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
