//! Local onboarding uses the same HTTP routes and supervisor as normal serving.
use crate::{
    models_cmd::{self, Config},
    serve_cmd,
};
use serde_json::{json, Value};
use std::{
    net::{SocketAddr, TcpStream},
    path::PathBuf,
    time::Duration,
};

const USAGE: &str = "usage: oxe start [--check] [--model ID] [--config PATH] [--listen ADDR]
Start the foreground router. With --check, verify one chat on a running or temporary local router.
--model selects the text model for the check.";
const EMPTY: &str = "No text model registered. Run `install.sh --with-model auto` or `oxe models add <model.gguf>`, then retry `oxe start --check`.";

pub fn run(args: &[String]) -> Result<(), String> {
    let mut check = false;
    let mut model = None;
    let mut config = models_cmd::default_config_path();
    let mut listen = None;
    let mut iter = args.iter();
    let mut serve_args = vec![];
    while let Some(flag) = iter.next() {
        match flag.as_str() {
            "--check" => check = true,
            "--model" | "--config" | "--listen" => {
                let v = iter
                    .next()
                    .ok_or_else(|| format!("{flag} requires a value"))?;
                match flag.as_str() {
                    "--model" => {
                        model = Some(v.clone());
                        continue;
                    }
                    "--config" => config = PathBuf::from(v),
                    _ => listen = Some(v.clone()),
                }
                serve_args.extend([flag.clone(), v.clone()]);
            }
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            _ => return Err(format!("unknown argument {flag}\n{USAGE}")),
        }
    }
    if !check {
        if model.is_some() {
            return Err("--model selects a verification model and requires --check".into());
        }
        serve_cmd::run(&serve_args)
    }
    let cfg = if config.exists() {
        Config::load(&config)?
    } else {
        Config::empty(config)
    };
    let address: SocketAddr = listen
        .as_deref()
        .unwrap_or(&cfg.listen)
        .parse()
        .map_err(|_| "expected --listen IP:PORT")?;
    if !address.ip().is_loopback() {
        return Err("--check requires a loopback address, e.g. --listen 127.0.0.1:8090".into());
    }
    let keys = oxe_supervisor::client_auth::load_keys(None, "oxe start")?;
    let ram = server::cache::meminfo()
        .0
        .map_or("unknown".to_string(), |n| {
            format!("{:.1} GiB", n as f64 / 1073741824.)
        });
    println!(
        "Hardware: {}, {} CPUs, {ram} RAM",
        std::env::consts::ARCH,
        std::thread::available_parallelism().map_or(1, usize::from)
    );
    if address.port() != 0 {
        match TcpStream::connect_timeout(&address, Duration::from_secs(2)) {
            Ok(_) => return verify(address, model, keys.first().map(Vec::as_slice)),
            Err(e) if e.kind() == std::io::ErrorKind::ConnectionRefused => {}
            Err(e) => return Err(format!("cannot reach {address}: {e}")),
        }
    }
    if !cfg
        .models
        .values()
        .any(|m| !m.image() && m.audio_kind().is_none())
    {
        return Err(EMPTY.into());
    }
    serve_cmd::check(cfg, address, keys, model)
}

pub fn verify(
    address: SocketAddr,
    model: Option<String>,
    key: Option<&[u8]>,
) -> Result<(), String> {
    let agent = ureq::Agent::config_builder()
        .proxy(None)
        .max_redirects(0)
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_secs(300)))
        .build()
        .new_agent();
    let request = |path: &str, body: Option<Value>| -> Result<Value, String> {
        let url = format!("http://{address}{path}");
        let auth = format!(
            "Bearer {}",
            key.map_or("local-only", |k| std::str::from_utf8(k).unwrap_or_default())
        );
        let mut response = match body {
            Some(data) => agent
                .post(&url)
                .header("Authorization", auth)
                .header("Content-Type", "application/json")
                .send(data.to_string()),
            None => agent
                .get(&url)
                .header("Authorization", auth)
                .config()
                .timeout_global(Some(Duration::from_secs(5)))
                .build()
                .call(),
        }
        .map_err(|e| format!("{url}: {e}"))?;
        let status = response.status();
        if status.as_u16() == 401 {
            return Err(format!(
                "{url}: authentication required, set OXE_API_KEY_FILE"
            ));
        }
        let text = response
            .body_mut()
            .with_config()
            .limit(1 << 20)
            .read_to_string()
            .map_err(|e| format!("{url}: {e}"))?;
        let value: Value = serde_json::from_str(&text)
            .map_err(|_| format!("{url}: HTTP {status}, expected JSON from oxe serve"))?;
        if !status.is_success() || value.get("error").is_some() {
            return Err(format!(
                "{url}: HTTP {status}: {}",
                value["error"]["message"]
                    .as_str()
                    .unwrap_or("check the router logs")
            ));
        }
        Ok(value)
    };
    if request("/health", None)?["status"] != "ok" {
        return Err(format!("router at {address} is unhealthy"));
    }
    let catalog = request("/v1/models", None)?;
    let mut models = catalog["data"]
        .as_array()
        .ok_or("invalid /v1/models response")?
        .iter()
        .filter(|row| matches!(row["kind"].as_str(), None | Some("chat" | "text" | "llm")))
        .filter_map(|row| Some((row["id"].as_str()?, row)));
    let (id, selected) = match model.as_deref() {
        Some(id) => models.clone().find(|(candidate, _)| *candidate == id).ok_or_else(|| {
            format!("unknown text model {id:?}, check /v1/models or run `oxe models add <model.gguf>`")
        })?,
        None => models.next().ok_or(EMPTY)?,
    };
    let reply = request(
        "/v1/chat/completions",
        Some(json!({
            "model":id,"temperature":0,"max_tokens":32,"stream":false,
            "chat_template_kwargs":{"enable_thinking":false},
            "messages":[{"role":"user","content":"Say hello in one short sentence."}]
        })),
    )?;
    let content = reply["choices"][0]["message"]["content"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("empty chat reply, check the model's chat template")?;
    let rate = |name: &str| {
        reply["timings"][name]
            .as_f64()
            .map_or_else(|| "unavailable".to_owned(), |v| format!("{v:.2} tok/s"))
    };
    println!("Model  {}", route_label(id, selected));
    if let Some(base) = selected["base_id"].as_str().filter(|base| !base.is_empty()) {
        let siblings: Vec<_> = models
            .filter(|(other, row)| *other != id && row["base_id"].as_str() == Some(base))
            .map(|(other, row)| route_label(other, row))
            .collect();
        if !siblings.is_empty() {
            println!("Other routes  {}", siblings.join(" · "));
        }
    }
    println!(
        "Verified reply: {content}\nPrefill: {}  Decode: {}",
        rate("prompt_per_second"),
        rate("predicted_per_second")
    );
    Ok(())
}

fn route_label(id: &str, row: &Value) -> String {
    row["oxe_mode_info"]["title"]
        .as_str()
        .or_else(|| oxe_control::opt_ins::mode(row["mode"].as_str()?).map(|info| info.title))
        .map_or_else(|| id.to_owned(), |title| format!("{id} ({title})"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_model_titles_support_new_and_older_servers() {
        assert_eq!(
            route_label(
                "quick",
                &json!({"mode":"fast","oxe_mode_info":{"title":"Fast"}})
            ),
            "quick (Fast)"
        );
        assert_eq!(
            route_label("demo:1m", &json!({"mode":"1m"})),
            "demo:1m (1M Context)"
        );
        assert_eq!(route_label("demo", &json!({"id":"demo"})), "demo");
    }
}
