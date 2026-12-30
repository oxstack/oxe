//! A line at a time, with one in-flight request and no background runtime.
use base64::{engine::general_purpose::STANDARD, Engine};
use oxe_control::{catalog::ModelRoute, launch::endpoint};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    fs::OpenOptions,
    io::{self, BufRead, Read, Write},
    os::unix::fs::{MetadataExt, OpenOptionsExt},
    time::Duration,
};

const HELP: &str = "usage: oxe mcp [--endpoint http://127.0.0.1:8090] [--fleet]
       oxe mcp print-config --client claude|codex
Image paths are relative to the workspace. Audio outputs use new flat filenames.
--fleet also lists the local Arcade master's catalog on port 8095.";
const PROTOCOL: &str = "2025-11-25";
const MAX_LINE: u64 = 256 << 10;
type Result<T> = std::result::Result<T, String>;

pub fn run(args: &[String]) -> Result<()> {
    let mut args = args.iter().map(String::as_str);
    let mut addr = endpoint(
        &crate::preferences::load()
            .unwrap_or_default()
            .local_endpoint(),
    )?;
    let print_config = args.clone().next() == Some("print-config");
    let mut fleet = false;
    while let Some(arg) = args.next() {
        match arg {
            "--endpoint" => addr = endpoint(args.next().ok_or(HELP)?)?,
            "--fleet" => fleet = true,
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            "print-config" if print_config => {
                match args.collect::<Vec<_>>().as_slice() {
                    ["--client", "claude"] => println!(
                        "{}",
                        json!({"mcpServers":{"oxe":{"command":"oxe","args":["mcp"]}}})
                    ),
                    ["--client", "codex"] => {
                        println!("[mcp_servers.oxe]\ncommand = \"oxe\"\nargs = [\"mcp\"]\ntool_timeout_sec = 1800")
                    }
                    _ => return Err(HELP.into()),
                }
                return Ok(());
            }
            _ => return Err(HELP.into()),
        }
    }
    let keys = oxe_supervisor::client_auth::load_keys(None, "oxe mcp")?;
    let bearer = keys
        .first()
        .map(|k| {
            std::str::from_utf8(k)
                .map(|v| format!("Bearer {v}"))
                .map_err(|_| "invalid API key encoding")
        })
        .transpose()?;
    let server = Server {
        bearer,
        base: format!("http://{addr}"),
        fleet,
        http: ureq::Agent::config_builder()
            .http_status_as_error(false)
            .proxy(None)
            .max_redirects(0)
            .timeout_connect(Some(Duration::from_secs(3)))
            .timeout_global(Some(Duration::from_secs(900)))
            .build()
            .new_agent(),
    };
    serve(io::stdin().lock(), io::stdout().lock(), &server).map_err(|e| e.to_string())
}

#[path = "mcp_images.rs"]
mod visual;
fn tool(name: &str, description: &str, properties: Value, required: &[&str]) -> Value {
    json!({
        "name":name, "description":description,
        "inputSchema":{"type":"object","properties":properties,"required":required,"additionalProperties":false}
    })
}

fn tools() -> Value {
    let string = json!({"type":"string","minLength":1});
    let model = json!({"type":"string","description":"Exact installed route ID from oxe_list_models, including any mode suffix"});
    let output = json!({"type":"string","description":"New filename in the MCP working directory, no path separators"});
    let mut list=json!([
        tool("oxe_list_models","List installed routes, capabilities, memory fit where reported and optional Home Fleet nodes.",json!({}),&[]),
        tool("oxe_speak","Synthesize local S2-Pro speech. Use .wav (default) or .pcm.",json!({"model":model,"input":string,"voice":string,"format":{"type":"string","enum":["wav","pcm"]},"output":output}),&["model","input","output"]),
        tool("oxe_chat","Ask an installed strict local text model. Returns the assistant text.",json!({"model":model,"prompt":string,"max_tokens":{"type":"integer","minimum":1,"maximum":8192}}),&["model","prompt"])
    ]);
    list.as_array_mut().unwrap().extend(visual::definitions());
    list
}

fn filename(name: &str, extensions: &[&str]) -> Result<()> {
    if name.starts_with('.')
        || name.len() > 200
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._- ".contains(&b))
        || !extensions.iter().any(|ext| {
            name.rsplit_once('.')
                .is_some_and(|(_, suffix)| suffix.eq_ignore_ascii_case(ext))
        })
    {
        return Err(format!(
            "expected a workspace filename ending in {}",
            extensions.join(" or ")
        ));
    }
    Ok(())
}

fn new_output(name: &str, extension: &str) -> Result<()> {
    filename(name, &[extension])?;
    // Avoid expensive inference for collisions. persist_noclobber also checks at commit time.
    match std::fs::symlink_metadata(name) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.to_string()),
        Ok(_) => Err("choose a new output filename".into()),
    }
}

// Hold each directory open while resolving the next component. Never
// follow a client-controlled symlink or reopen an ancestor by path.
fn workspace(name: &str, extensions: &[&str], create: bool) -> Result<(std::fs::File, String)> {
    use nix::{
        errno::Errno,
        fcntl::{openat, OFlag},
        sys::stat::{mkdirat, Mode},
    };
    let mut parts = name.split('/');
    let leaf = parts.next_back().unwrap_or_default();
    filename(leaf, extensions)?;
    if name.len() > 1024
        || parts.clone().any(|part| {
            part.is_empty()
                || part.starts_with('.')
                || part.len() > 200
                || !part
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._- ".contains(&b))
        })
    {
        return Err(
            "expected a relative workspace path without absolute, empty, dot or drive components"
                .into(),
        );
    }
    let mut parent = std::fs::File::open(".").map_err(|e| e.to_string())?;
    for part in parts {
        if create {
            match mkdirat(&parent, part, Mode::S_IRWXU) {
                Ok(()) | Err(Errno::EEXIST) => {}
                Err(e) => return Err(format!("cannot create output directory: {e}")),
            }
        }
        parent = openat(
            &parent,
            part,
            OFlag::O_NOFOLLOW | OFlag::O_DIRECTORY | OFlag::O_CLOEXEC,
            Mode::empty(),
        )
        .map_err(|e| format!("expected workspace directory without symlinks: {e}"))?
        .into();
    }
    Ok((parent, leaf.to_owned()))
}

fn reference(name: &str, remaining: &mut u64, mask: bool) -> Result<String> {
    let invalid = if mask {
        "expected PNG up to 4 MiB"
    } else {
        "expected PNG or JPEG up to 20 MiB"
    };
    use nix::{
        fcntl::{openat, OFlag},
        sys::stat::Mode,
    };
    let (dir, leaf) = workspace(
        name,
        if mask {
            &["png"]
        } else {
            &["png", "jpg", "jpeg"]
        },
        false,
    )
    .map_err(|e| if mask { invalid.to_owned() } else { e })?;
    let file: std::fs::File = openat(
        &dir,
        leaf.as_str(),
        OFlag::O_NOFOLLOW | OFlag::O_NONBLOCK | OFlag::O_CLOEXEC,
        Mode::empty(),
    )
    .map_err(|e| format!("cannot read {name}: {e}"))?
    .into();
    if !file.metadata().is_ok_and(|m| m.is_file()) {
        return Err("expected a regular image".into());
    }
    let max = *remaining;
    let mut bytes = Vec::new();
    file.take(max + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() > max as usize
        || !(bytes.starts_with(b"\x89PNG\r\n\x1a\n") || !mask && bytes.starts_with(b"\xff\xd8\xff"))
    {
        return Err(invalid.into());
    }
    *remaining -= bytes.len() as u64;
    Ok(STANDARD.encode(bytes))
}

fn save(name: &str, bytes: &[u8]) -> Result<()> {
    let mut file = tempfile::NamedTempFile::new_in(".").map_err(|e| e.to_string())?;
    file.write_all(bytes).map_err(|e| e.to_string())?;
    file.persist_noclobber(name)
        .map_err(|e| e.error.to_string())?;
    Ok(())
}

struct Server {
    bearer: Option<String>,
    base: String,
    fleet: bool,
    http: ureq::Agent,
}

fn read(mut response: ureq::http::Response<ureq::Body>, limit: u64) -> Result<Vec<u8>> {
    if response.status().is_redirection() {
        return Err("MCP redirects disabled".into());
    }
    oxe_control::check_response(&mut response)?;
    response
        .into_body()
        .into_with_config()
        .limit(limit)
        .read_to_vec()
        .map_err(|e| e.to_string())
}

impl Server {
    fn get(&self, path: &str) -> Result<Value> {
        let mut req = self.http.get(format!("{}{path}", self.base));
        if let Some(key) = &self.bearer {
            req = req.header("Authorization", key.as_str());
        }
        let response = req.call().map_err(|e| e.to_string())?;
        serde_json::from_slice(&read(response, 2 << 20)?).map_err(|e| e.to_string())
    }
    fn post(&self, path: &str, body: Value, limit: u64) -> Result<Vec<u8>> {
        let mut req = self.http.post(format!("{}/v1/{path}", self.base));
        if let Some(key) = &self.bearer {
            req = req.header("Authorization", key.as_str());
        }
        let req = if path.starts_with("images/") {
            req.config()
                .timeout_global(Some(visual::timeout()?))
                .build()
        } else {
            req
        };
        let response = req
            .content_type("application/json")
            .send(body.to_string())
            .map_err(|e| e.to_string())?;
        read(response, limit)
    }
    fn fleet_catalog(&self) -> Result<Value> {
        // Only the fixed Arcade master receives its inference credential.
        let file = crate::models_cmd::config_home().join("oxe/cluster-api.key");
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(nix::libc::O_NOFOLLOW | nix::libc::O_NONBLOCK)
            .open(file)
            .map_err(|_| "missing Arcade master key")?;
        let meta = file.metadata().map_err(|_| "invalid Arcade key file")?;
        if !meta.is_file() || meta.mode() & 0o777 != 0o600 || meta.nlink() != 1 {
            return Err("expected a private Arcade key file (0600)".into());
        }
        let mut key = String::new();
        let len = file
            .take(258)
            .read_to_string(&mut key)
            .map_err(|_| "invalid Arcade key")?;
        if len > 257 {
            return Err("oversized Arcade key".into());
        }
        let key = key.trim();
        if key.len() != 64 || !key.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("invalid Arcade key".into());
        }
        let response = self
            .http
            .get("http://127.0.0.1:8095/v1/models")
            .header("Authorization", format!("Bearer {key}"))
            .call()
            .map_err(|_| "Fleet master unavailable")?;
        serde_json::from_slice(&read(response, 2 << 20)?).map_err(|e| e.to_string())
    }
    fn call(&self, name: &str, a: &Value) -> Result<Value> {
        let model = &a["model"];
        let output = a["output"].as_str().unwrap_or_default();
        match name {
            "oxe_list_models" => {
                let mut catalog = self.get("/v1/models")?;
                if !catalog["data"].is_array() {
                    return Err("invalid local model catalog".into());
                }
                if let Ok(control) = self.get("/_control/v1/models") {
                    enrich_catalog(&mut catalog, &control);
                }
                filter_catalog(&mut catalog);
                if self.fleet {
                    let mut fleet = self.fleet_catalog().unwrap_or_else(|e| json!({"error":e}));
                    filter_catalog(&mut fleet);
                    catalog["fleet"] = fleet;
                }
                Ok(catalog)
            }
            "oxe_chat" => {
                let catalog = self.get("/v1/models")?;
                if !catalog["data"].as_array().is_some_and(|rows| {
                    rows.iter().any(|r| {
                        r["id"] == *model
                            && r.get("nodes").is_none()
                            && r.get("oxe_hints").is_none()
                            && ModelRoute::deserialize(r).is_ok_and(|route| route.strict_text())
                    })
                }) {
                    return Err("choose a strict local text route from oxe_list_models".into());
                }
                let max = a["max_tokens"].as_u64().unwrap_or(512);
                if !(1..=8192).contains(&max) {
                    return Err("invalid max_tokens".into());
                }
                let body = json!({
                    "model": model,
                    "messages": [{"role":"user","content":a["prompt"]}],
                    "max_tokens": max,
                    "stream": false
                });
                let bytes = self.post("chat/completions", body, 4 << 20)?;
                let reply: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
                reply["choices"][0]["message"]["content"]
                    .as_str()
                    .map(Value::from)
                    .ok_or("missing assistant text".into())
            }
            "oxe_speak" => {
                let format = a["format"].as_str().unwrap_or("wav");
                if !matches!(format, "wav" | "pcm") {
                    return Err("unsupported audio format".into());
                }
                new_output(output, format)?;
                let body = json!({
                    "model": model, "input": a["input"],
                    "voice": a["voice"].as_str().unwrap_or("fish"),
                    "response_format": format
                });
                let bytes = self.post("audio/speech", body, 64 << 20)?;
                if bytes.is_empty()
                    || (format == "wav"
                        && (!bytes.starts_with(b"RIFF") || bytes.get(8..12) != Some(b"WAVE")))
                    || (format == "pcm" && bytes.len() % 2 != 0)
                {
                    return Err("invalid audio response".into());
                }
                save(output, &bytes)?;
                Ok(
                    json!({"path":output,"output_path":output,"model":model,"bytes":bytes.len(),"metadata":{"format":format}}),
                )
            }
            _ => Err("unknown tool".into()),
        }
    }
}

fn error(id: &Value, code: i32, message: &str) -> Value {
    json!({"jsonrpc":"2.0","id":id,"error":{"code":code,"message":message}})
}

fn dispatch(server: &Server, request: Value, output: &mut dyn Write) -> Option<Value> {
    let id = &request["id"];
    if request["jsonrpc"] != "2.0"
        || !request["method"].is_string()
        || !(id.is_null() || id.is_string() || id.is_number())
    {
        return Some(error(&Value::Null, -32600, "Invalid Request"));
    }
    // Notifications never trigger tool execution or produce replies.
    request.get("id")?;
    let params = &request["params"];
    let invalid = || Some(error(id, -32602, "Invalid params"));
    if !params.is_null() && !params.is_object() {
        return invalid();
    }
    let result = match request["method"].as_str()? {
        "initialize" => {
            let version = match params["protocolVersion"].as_str() {
                Some(v @ ("2024-11-05" | "2025-03-26" | "2025-06-18")) => v,
                _ => PROTOCOL,
            };
            json!({"protocolVersion":version,"capabilities":{"tools":{},"prompts":{}},"serverInfo":{"name":"oxe","version":crate::build_version()}})
        }
        "ping" => json!({}),
        "prompts/list" => visual::prompts(),
        "prompts/get" => match visual::prompt(params) {
            Some(v) => v,
            None => return invalid(),
        },
        "tools/list" => json!({"tools":tools()}),
        "tools/call" => {
            let Some(name) = params["name"].as_str() else {
                return invalid();
            };
            let name = if name == "oxe_local_chat" {
                "oxe_chat"
            } else {
                name
            };
            let definitions = tools();
            let Some(tool) = definitions.as_array()?.iter().find(|t| t["name"] == name) else {
                return invalid();
            };
            let schema = &tool["inputSchema"];
            let empty = json!({});
            let args = params.get("arguments").unwrap_or(&empty);
            let Some(fields) = args.as_object() else {
                return invalid();
            };
            let bad = |message: &str| Some(error(id, -32602, message));
            for key in schema["required"].as_array()? {
                if args.get(key.as_str()?).is_none() {
                    return bad(&format!("missing required field {key}"));
                }
            }
            for (key, value) in fields {
                let spec = &schema["properties"][key];
                if spec.is_null() {
                    return bad(&format!("unknown field {key} for {name}"));
                }
                let valid = match spec["type"].as_str() {
                    Some("string") => value.as_str().is_some_and(|s| !s.trim().is_empty()),
                    Some("integer") => value.is_u64(),
                    Some("boolean") => value.is_boolean(),
                    Some("array") => value.as_array().is_some_and(|a| {
                        a.iter()
                            .all(|v| v.as_str().is_some_and(|s| !s.trim().is_empty()))
                    }),
                    _ => {
                        key == "caption"
                            && (value.is_object()
                                || value.as_str().is_some_and(|s| !s.trim().is_empty()))
                    }
                };
                if !valid {
                    return bad(&format!("{key} requires {}", spec["type"]));
                }
                if let Some(allowed) = spec["enum"].as_array() {
                    if !allowed.contains(value) {
                        return bad(&format!("{key} must be one of {}", spec["enum"]));
                    }
                }
                if let Some(n) = value.as_u64() {
                    let min = spec["minimum"].as_u64().unwrap_or(0);
                    let max = spec["maximum"].as_u64().unwrap_or(u64::MAX);
                    if !(min..=max).contains(&n) {
                        return bad(&format!("{key} must be {min}..{max}"));
                    }
                }
            }
            let token = params["_meta"].get("progressToken");
            if token.is_some_and(|v| !v.is_number() && !v.is_string()) {
                return bad("_meta.progressToken must be a number or string");
            }
            let mut progress = 0u64;
            let result = match name {
                "oxe_generate_image"
                | "oxe_edit_image"
                | "edit_image"
                | "inpaint"
                | "oxe_magic_prompt"
                | "oxe_list_image_models" => {
                    visual::call(server, name, args, token.is_some(), &mut |event| {
                        let notification = match event {
                            visual::Event::Preview(png) => {
                                json!({"jsonrpc":"2.0","method":"notifications/oxe/image_preview","params":{"requestId":id,"mimeType":"image/png","data":png}})
                            }
                            visual::Event::Progress(message) => {
                                let Some(token) = token else { return Ok(()) };
                                // A batch restarts step numbering for every image.
                                progress += 1;
                                json!({"jsonrpc":"2.0","method":"notifications/progress","params":{"progressToken":token,"progress":progress,"message":message}})
                            }
                        };
                        writeln!(output, "{notification}")
                            .and_then(|_| output.flush())
                            .map_err(|e| e.to_string())
                    })
                }
                _ => server.call(name, args).map(|v| {
                    let text = match v {
                        Value::String(s) => s,
                        _ => v.to_string(),
                    };
                    json!({"content":[{"type":"text","text":text}],"isError":false})
                }),
            };
            result.unwrap_or_else(
                |message| json!({"content":[{"type":"text","text":message}],"isError":true}),
            )
        }
        _ => return Some(error(id, -32601, "Method not found")),
    };
    Some(json!({"jsonrpc":"2.0","id":id,"result":result}))
}

fn serve(mut input: impl BufRead, mut output: impl Write, server: &Server) -> io::Result<()> {
    let mut line = Vec::new();
    loop {
        line.clear();
        let n = input
            .by_ref()
            .take(MAX_LINE + 1)
            .read_until(b'\n', &mut line)?;
        if n == 0 {
            return Ok(());
        }
        let reply = if n as u64 > MAX_LINE {
            if !line.ends_with(b"\n") {
                input.skip_until(b'\n')?;
            }
            error(&Value::Null, -32600, "Request too large")
        } else if let Ok(request) = serde_json::from_slice(&line) {
            let Some(reply) = dispatch(server, request, &mut output) else {
                continue;
            };
            reply
        } else {
            error(&Value::Null, -32700, "Parse error")
        };
        serde_json::to_writer(&mut output, &reply)?;
        output.write_all(b"\n")?;
        output.flush()?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn flat_media_names() {
        for bad in [
            "/x.png", "..", "../x.png", "a/x.png", "a\\x.png", ".x.png", "x.png.sh", "x\0.png",
        ] {
            assert!(filename(bad, &["png"]).is_err());
        }
        assert!(filename("draft 1.PNG", &["png"]).is_ok());
    }
    #[test]
    fn recovers_after_oversized_or_malformed_line() {
        let server = Server {
            bearer: None,
            http: ureq::Agent::new_with_defaults(),
            base: String::new(),
            fleet: false,
        };
        let mut input = vec![b'x'; MAX_LINE as usize + 5];
        input.extend_from_slice(b"\n?\n{\"jsonrpc\":\"2.0\",\"id\":7,\"method\":\"ping\"}\n");
        let mut out = Vec::new();
        serve(&input[..], &mut out, &server).unwrap();
        let replies: Vec<Value> = serde_json::Deserializer::from_slice(&out)
            .into_iter()
            .map(|v| v.unwrap())
            .collect();
        assert_eq!(replies[0]["error"]["code"], -32600);
        assert_eq!(replies[1]["error"]["code"], -32700);
        assert_eq!(replies[2]["id"], 7);
    }
}

fn enrich_catalog(catalog: &mut Value, control: &Value) {
    let Some(installed) = control["installed"].as_array() else {
        return;
    };
    let metadata: std::collections::BTreeMap<_, _> = installed
        .iter()
        .filter_map(|row| Some((row["id"].as_str()?, row.as_object()?)))
        .collect();
    if let Some(rows) = catalog["data"].as_array_mut() {
        for row in rows {
            if let Some(installed) = row["id"].as_str().and_then(|id| metadata.get(id)) {
                if let Some(public) = row.as_object_mut() {
                    for (key, value) in *installed {
                        public.entry(key.clone()).or_insert_with(|| value.clone());
                    }
                }
            }
        }
    }
}

fn filter_catalog(catalog: &mut Value) {
    if let Some(rows) = catalog["data"].as_array_mut() {
        rows.retain(|row| {
            if row["advertised"] == false {
                return false;
            }
            matches!(
                row["kind"].as_str(),
                Some("image" | "audio" | "speech" | "realtime" | "tts")
            ) || row["oxe_hints"]["speech"] == true
                || oxe_control::catalog::visible_text(
                    row["id"].as_str().unwrap_or_default(),
                    row["mode"].as_str(),
                )
        });
    }
}

#[test]
fn fleet_and_local_hide_relaxed_text_only() {
    let mut catalog = json!({"data":[{"id":"custom","kind":"text","mode":"fast"},
        {"id":"alias","mode":"turbo"},{"id":"legacy:fast"},{"id":"art","kind":"image","mode":"fast"},
        {"id":"voice","kind":"audio"},{"id":"ok","mode":"strict"}]});
    filter_catalog(&mut catalog);
    assert_eq!(catalog["data"].as_array().unwrap().len(), 3);
    assert_eq!(catalog["data"][0]["id"], "art");
    assert_eq!(catalog["data"][2]["id"], "ok");
}
