use crate::{models_cmd, pull_cmd, serve_cmd};
use serde_json::{json, Value};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener};

const HELP: &str = "usage: oxe run <model|GGUF|FITQ|checkpoint-directory> [prompt] [--endpoint URL] [--config PATH]
       oxe chat [model] [prompt] [--endpoint URL] [--config PATH]
Bare oxe chat uses auto. Use a registered model or auto, qwen4, minicpm5, nanbeige. Missing local presets download automatically.
With no prompt, chat using /clear, /model, /stats, /exit or Ctrl-D.
Default: http://127.0.0.1:8090 (starts a temporary local server if needed).";

pub fn run(args: &[String]) -> Result<(), String> {
    let mut endpoint = None;
    let mut config = models_cmd::default_config_path();
    let mut pos = Vec::new();
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--endpoint" => endpoint = Some(args.next().ok_or("--endpoint needs a URL")?.as_str()),
            "--config" => config = args.next().ok_or("--config needs a path")?.into(),
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            "--" => {
                pos.extend(args);
                break;
            }
            s if s.starts_with('-') => return Err(format!("unknown option {arg}\n{HELP}")),
            _ => pos.push(arg),
        }
    }
    let requested = pos.first().ok_or(HELP)?.as_str();
    let (preset, suffix) = [":fast", ":turbo", ":strict", ":1m"]
        .into_iter()
        .find_map(|s| requested.strip_suffix(s).map(|p| (p, s)))
        .unwrap_or((requested, ""));
    let preset = pull_cmd::alias(preset)?;
    let model = format!("{preset}{suffix}");
    let prompt = (pos.len() > 1).then(|| {
        pos[1..]
            .iter()
            .map(|s| s.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    });
    let default = crate::preferences::load()
        .unwrap_or_default()
        .local_endpoint();
    let endpoint = endpoint.unwrap_or(&default).trim_end_matches('/');
    let endpoint = endpoint.strip_suffix("/v1").unwrap_or(endpoint);
    let base = if endpoint.contains("://") {
        endpoint.to_owned()
    } else {
        format!("http://{endpoint}")
    };
    // Binding is also the availability check. Never launch a second engine
    // on a failed chat request or expose a temporary listener off loopback.
    let local = base
        .strip_prefix("http://")
        .and_then(|s| {
            s.strip_prefix("localhost:").map_or_else(
                || s.parse::<SocketAddr>().ok(),
                |port| Some(SocketAddr::from(([127, 0, 0, 1], port.parse().ok()?))),
            )
        })
        .filter(|a| a.ip().is_loopback());
    // A direct path is local to this process. Never send it as a model
    // alias to an existing (possibly remote) endpoint.
    if is_direct_model(&model) {
        let cfg = models_cmd::direct_config(&model)?;
        let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
        let url = format!(
            "http://{}",
            listener.local_addr().map_err(|e| e.to_string())?
        );
        return serve_cmd::temporary(cfg, listener, move || chat(&url, "local", prompt));
    }
    let listener = match local.map(TcpListener::bind).transpose() {
        Ok(listener) => listener,
        Err(e) if e.kind() == io::ErrorKind::AddrInUse => None,
        Err(e) => return Err(e.to_string()),
    };
    // Only a temporary server uses the local catalog.
    if let Some(listener) = listener {
        let mut cfg = models_cmd::load_or_empty(&config)?;
        let registered = cfg.models.iter().any(|(id, m)| {
            m.routes(id).iter().any(|(route, _)| route == &model)
                || (id == preset
                    && (suffix == ":1m" && m.long_ctx_1m
                        || suffix == ":strict" && m.strict_profile.enabled.unwrap_or(true)))
        });
        if !registered && pull_cmd::curated(preset) && !cfg.models.contains_key(preset) {
            eprintln!("{model} is not installed. Pulling model and companion...");
            pull_cmd::install(preset, &config)?;
            cfg = models_cmd::Config::load(&config)?;
        } else if !registered {
            return Err(format!(
                "unknown model {model}. See oxe models list or oxe pull --list"
            ));
        }
        let url = format!(
            "http://{}",
            listener.local_addr().map_err(|e| e.to_string())?
        );
        return serve_cmd::temporary(cfg, listener, move || chat(&url, &model, prompt));
    }
    chat(&base, &model, prompt)
}

fn is_direct_model(model: &str) -> bool {
    std::fs::metadata(model).is_ok_and(|path| path.is_file() || path.is_dir())
}

#[test]
fn run_cmd_recognizes_hf_mlx_checkpoint_directory() {
    let dir = tempfile::tempdir().unwrap();
    for file in ["config.json", "tokenizer.json", "model.safetensors"] {
        std::fs::write(dir.path().join(file), []).unwrap();
    }
    assert!(is_direct_model(dir.path().to_str().unwrap()));
    assert!(!is_direct_model(
        dir.path().join("missing").to_str().unwrap()
    ));
}

const LIMIT: u64 = 8 << 20;
fn line(reader: &mut impl BufRead) -> Result<Option<String>, String> {
    let mut buf = String::new();
    let n = reader
        .take(LIMIT + 1)
        .read_line(&mut buf)
        .map_err(|e| e.to_string())?;
    if n as u64 > LIMIT {
        return Err("line too long".into());
    }
    Ok((n != 0).then_some(buf))
}

fn is_loopback_endpoint(base: &str) -> bool {
    if base.contains('#') || base.contains('\\') {
        return false;
    }
    let Ok(uri) = base.parse::<ureq::http::Uri>() else {
        return false;
    };
    if uri.query().is_some()
        || !uri
            .scheme_str()
            .is_some_and(|s| s.eq_ignore_ascii_case("http") || s.eq_ignore_ascii_case("https"))
    {
        return false;
    }
    let Some(authority) = uri.authority() else {
        return false;
    };
    if authority.as_str().contains('@') {
        return false;
    }
    let host = authority.host();
    let expected = match authority.port() {
        Some(port) => format!("{host}:{}", port.as_str()),
        None => host.to_owned(),
    };
    if authority.as_str() != expected {
        return false;
    }
    let host = host
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(host);
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    host.parse::<std::net::IpAddr>()
        .is_ok_and(|ip| ip.is_loopback())
}

fn chat(base: &str, model: &str, prompt: Option<String>) -> Result<(), String> {
    let keys = if is_loopback_endpoint(base) {
        oxe_supervisor::client_auth::load_keys(None, "oxe run")?
    } else {
        Vec::new()
    };
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_connect(Some(std::time::Duration::from_secs(10)))
        .timeout_per_read(Some(std::time::Duration::from_secs(300)))
        .timeout_global(Some(std::time::Duration::from_secs(1800)))
        .proxy(None)
        .max_redirects(0)
        .http_status_as_error(false)
        .build()
        .into();
    let mut history: Vec<Value> = Vec::new();
    let mut stats = None;
    let mut input = io::stdin().lock();
    if prompt.is_none() {
        eprintln!("{model}  /clear  /model  /stats  /exit")
    }
    loop {
        let text = if let Some(s) = &prompt {
            s.clone()
        } else {
            eprint!(">>> ");
            let Some(s) = line(&mut input)? else {
                return Ok(());
            };
            match s.trim() {
                "/exit" => return Ok(()),
                "/clear" => {
                    history.clear();
                    stats = None;
                    continue;
                }
                "/model" => {
                    eprintln!("{model}");
                    continue;
                }
                "/stats" => {
                    if let Some((prefill, decode)) = stats {
                        eprintln!("prefill {prefill:.1} tok/s  decode {decode:.1} tok/s")
                    } else {
                        eprintln!("No timing data yet")
                    }
                    continue;
                }
                "" => continue,
                text => text.to_owned(),
            }
        };
        history.push(json!({"role":"user","content":text}));
        let body = json!({
            "model": model, "messages": history, "stream": true,
            "stream_options": {"include_usage": true}
        })
        .to_string();
        if body.len() as u64 > LIMIT {
            return Err("chat history too large, start a new chat".into());
        }
        let mut request = agent
            .post(format!("{base}/v1/chat/completions"))
            .header("Content-Type", "application/json")
            .header("Accept", "text/event-stream");
        if let Some(key) = keys.first() {
            request = request.header(
                "Authorization",
                format!(
                    "Bearer {}",
                    std::str::from_utf8(key).map_err(|_| "invalid API key")?
                ),
            );
        }
        let mut response = request
            .send(body.as_bytes())
            .map_err(|e| format!("{base}: {e}"))?;
        if !response.status().is_success() {
            let status = response.status();
            let error = response
                .body_mut()
                .with_config()
                .limit(8192)
                .read_to_string()
                .unwrap_or_default();
            if status.as_u16() == 404 {
                return Err(format!("{status}: {error}. If {model} was just added, restart oxe serve to reload models.toml"));
            }
            return Err(format!("{status}: {error}"));
        }
        let mut events = BufReader::new(response.body_mut().as_reader());
        let mut reply = String::new();
        let mut out = io::stdout().lock();
        stats = None;
        loop {
            let frame = line(&mut events)?.ok_or("stream ended before [DONE]")?;
            let Some(data) = frame.strip_prefix("data:").map(str::trim) else {
                continue;
            };
            if data == "[DONE]" {
                break;
            }
            let chunk: Value =
                serde_json::from_str(data).map_err(|e| format!("invalid SSE data: {e}"))?;
            if let Some(error) = chunk.get("error") {
                return Err(error.to_string());
            }
            if let Some(t) = chunk.get("timings") {
                stats = t["prompt_per_second"]
                    .as_f64()
                    .zip(t["predicted_per_second"].as_f64());
            }
            let delta = &chunk["choices"][0]["delta"];
            for key in ["reasoning_content", "content"] {
                if let Some(s) = delta[key].as_str() {
                    out.write_all(s.as_bytes())
                        .and_then(|_| out.flush())
                        .map_err(|e| e.to_string())?;
                    if key == "content" {
                        if reply.len() + s.len() > LIMIT as usize {
                            return Err("reply too long".into());
                        }
                        reply.push_str(s);
                    }
                }
            }
        }
        writeln!(out).map_err(|e| e.to_string())?;
        if prompt.is_some() {
            return Ok(());
        }
        history.push(json!({"role":"assistant","content":reply}));
    }
}

#[cfg(test)]
mod tests {
    use super::is_loopback_endpoint;

    #[test]
    fn loopback_endpoint_rejects_remote_and_ambiguous_urls() {
        for ok in [
            "http://127.0.0.1:8090",
            "HTTP://127.0.0.1:8090",
            "http://localhost:8090",
            "http://LOCALHOST",
            "https://[::1]:8090",
            "http://[::1]",
            "http://127.0.0.2:8090/v1",
        ] {
            assert!(is_loopback_endpoint(ok), "expected loopback: {ok}");
        }
        for bad in [
            "http://evil.com?@127.0.0.1:8090",
            "http://evil.com?@localhost:8090",
            "http://evil.com#@127.0.0.1:8090",
            "http://evil.com\\@127.0.0.1:8090",
            "http://user@127.0.0.1:8090",
            "http://localhost@evil.com:8090",
            "http://localhost.evil.com:8090",
            "http://[::1]evil.com:8090",
            "http://127.0.0.1:notaport",
            "http://localhost:99999",
            "http://192.168.1.5:8090",
            "https://example.com",
            "ftp://127.0.0.1:8090",
            "127.0.0.1:8090",
        ] {
            assert!(!is_loopback_endpoint(bad), "expected non-loopback: {bad}");
        }
    }
}
