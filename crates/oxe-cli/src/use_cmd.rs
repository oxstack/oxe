use oxe_control::catalog::ModelRoute;
use oxe_control::launch::{endpoint, select, Integration};
use serde::Deserialize;
use serde_json::Value;
use std::os::unix::process::CommandExt;
use std::time::Duration;

const HELP: &str =
    "usage: oxe use claude|codex [--model ID] [--endpoint http://127.0.0.1:8090] [--print-command]";

pub fn run(args: &[String]) -> Result<(), String> {
    let mut args = args.iter().map(String::as_str);
    let integration = match args.next() {
        Some("claude") => Integration::Claude,
        Some("codex") => Integration::Codex,
        Some("-h" | "--help") => {
            println!("{HELP}");
            return Ok(());
        }
        _ => return Err(HELP.into()),
    };
    let mut requested = None;
    let default = crate::preferences::load()
        .unwrap_or_default()
        .local_endpoint();
    let mut url = default.as_str();
    let mut print = false;
    while let Some(arg) = args.next() {
        match arg {
            "--model" => requested = Some(args.next().ok_or(HELP)?),
            "--endpoint" => url = args.next().ok_or(HELP)?,
            "--print-command" => print = true,
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            _ => return Err(HELP.into()),
        }
    }
    let addr = endpoint(url)?;
    let agent = ureq::Agent::config_builder()
        .proxy(None)
        .max_redirects(0)
        .timeout_global(Some(Duration::from_secs(3)))
        .build()
        .new_agent();
    let mut response = agent.get(format!("http://{addr}/v1/models")).call().map_err(|_| {
        format!("cannot list local models at {addr}. Start `oxe serve` on a keyless loopback listener or check --endpoint")
    })?;
    if !response.status().is_success() {
        return Err("expected local oxe serve, refusing redirects".into());
    }
    let body = response
        .body_mut()
        .with_config()
        .limit(2 << 20)
        .read_to_vec()
        .map_err(|e| e.to_string())?;
    let catalog: Value =
        serde_json::from_slice(&body).map_err(|_| "invalid /v1/models response")?;
    let rows = catalog["data"]
        .as_array()
        .ok_or("missing /v1/models data")?;
    let text: Vec<_> = rows
        .iter()
        .filter(|r| {
            ModelRoute::deserialize(*r).is_ok_and(|route| route.selectable_text())
                && r.get("oxe_hints").is_none()
                && r["owned_by"].as_str().is_none_or(|v| v == "local")
        })
        .filter_map(|r| r["id"].as_str())
        .collect();
    let preferred = catalog["recommended"]
        .as_str()
        .or_else(|| {
            rows.iter()
                .find(|r| r["ready"] == true || r["recommended"] == true || r["state"] == "ready")
                .and_then(|r| r["id"].as_str())
        })
        .or_else(|| {
            rows.iter()
                .find(|r| {
                    ModelRoute::deserialize(*r).is_ok_and(|route| route.strict_text())
                        && r.get("oxe_hints").is_none()
                        && r["owned_by"].as_str().is_none_or(|v| v == "local")
                })
                .and_then(|r| r["id"].as_str())
        });
    let model = select(&text, requested, preferred)?;
    let plan = integration.plan(addr, &text, model)?;
    if print {
        println!("{}", plan.command());
        return Ok(());
    }
    Err(format!(
        "cannot launch {}: {}",
        integration.binary(),
        plan.child()?.exec()
    ))
}
