use oxe_control::catalog::ModelRoute;
use oxe_control::{
    launch::{endpoint, select, Integration},
    opt_ins,
};
use serde::Deserialize;
use serde_json::Value;
use std::os::unix::process::CommandExt;
use std::time::Duration;

const HELP: &str = "usage: oxe use claude|codex [--model ID] [--endpoint URL] [--print-command]
       oxe use [claude|codex] --list [--endpoint URL]
Exact and Fast are eligible for automatic selection. Choose any listed text route with --model.";

pub fn run(args: &[String]) -> Result<(), String> {
    let mut args = args.iter().map(String::as_str).peekable();
    let integration = match args.peek().copied() {
        Some("claude") => Some(Integration::Claude),
        Some("codex") => Some(Integration::Codex),
        Some("--list") => None,
        Some("-h" | "--help") => {
            println!("{HELP}");
            return Ok(());
        }
        _ => return Err(HELP.into()),
    };
    if integration.is_some() {
        args.next();
    }
    let mut requested = None;
    let default = crate::preferences::load()
        .unwrap_or_default()
        .local_endpoint();
    let mut url = default.as_str();
    let mut print = false;
    let mut list = false;
    while let Some(arg) = args.next() {
        match arg {
            "--model" => requested = Some(args.next().ok_or(HELP)?),
            "--endpoint" => url = args.next().ok_or(HELP)?,
            "--print-command" => print = true,
            "--list" => list = true,
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            _ => return Err(HELP.into()),
        }
    }
    if list && (requested.is_some() || print) {
        return Err(HELP.into());
    }
    let addr = endpoint(url)?;
    let agent = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .proxy(None)
        .max_redirects(0)
        .timeout_global(Some(Duration::from_secs(3)))
        .build()
        .new_agent();
    let mut response = oxe_control::local_get(&agent, &format!("http://{addr}/v1/models"))?
        .call()
        .map_err(|e| {
            format!("cannot list models at {addr}: {e}. Start `oxe serve` or check --endpoint.")
        })?;
    oxe_control::check_response(&mut response)?;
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
    let routes = text_routes(rows);
    if list {
        println!("{}", available_routes(&routes));
        return Ok(());
    }
    let integration = integration.ok_or(HELP)?;
    let (text, model) = select_route(&routes, requested, catalog["recommended"].as_str())?;
    let plan = integration.plan(addr, &text, model)?;
    if let Some(route) = requested.and_then(|id| routes.iter().find(|r| r.id == id)) {
        eprintln!("{}", route.label());
    }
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

struct TextRoute<'a> {
    id: &'a str,
    route: ModelRoute<'a>,
    ready: bool,
    reload: Option<bool>,
}

impl TextRoute<'_> {
    fn label(&self) -> String {
        let mut label = self.id.to_owned();
        if let (Some(info), Some(tradeoff)) = (
            opt_ins::mode(self.route.mode),
            opt_ins::mode_tradeoff(self.route.mode),
        ) {
            label.push_str(&format!(
                " ({}) · {} · {}",
                info.title, tradeoff.quality, tradeoff.speed
            ));
        }
        if let Some(reload) = self.reload {
            label.push_str(&format!(" · {}", opt_ins::switch_label(reload)));
        }
        label
    }
}

fn text_routes(rows: &[Value]) -> Vec<TextRoute<'_>> {
    rows.iter()
        .filter_map(|row| {
            let route = ModelRoute::deserialize(row).ok()?;
            (route.explicit_text()
                && row.get("oxe_hints").is_none()
                && row["owned_by"].as_str().is_none_or(|v| v == "local"))
            .then_some(TextRoute {
                id: row["id"].as_str()?,
                route,
                ready: row["ready"] == true
                    || row["recommended"] == true
                    || row["state"] == "ready",
                reload: row["reload_on_switch"].as_bool(),
            })
        })
        .collect()
}

fn available_routes(routes: &[TextRoute<'_>]) -> String {
    if routes.is_empty() {
        return "No local text routes are advertised.".into();
    }
    let labels: Vec<_> = routes.iter().map(TextRoute::label).collect();
    format!("Available text routes\n  {}", labels.join("\n  "))
}

fn select_route<'a>(
    routes: &[TextRoute<'a>],
    requested: Option<&str>,
    recommended: Option<&str>,
) -> Result<(Vec<&'a str>, &'a str), String> {
    let mut eligible = routes
        .iter()
        .filter(|r| requested.is_some() || r.route.selectable_text());
    let ids: Vec<_> = eligible.clone().map(|r| r.id).collect();
    let preferred = recommended
        .filter(|id| ids.contains(id))
        .or_else(|| eligible.find(|r| r.ready).map(|r| r.id))
        .or_else(|| routes.iter().find(|r| r.route.strict_text()).map(|r| r.id));
    let id = select(&ids, requested, preferred)
        .map_err(|error| format!("{error}\n{}", available_routes(routes)))?;
    Ok((ids, id))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn explicit_modes_are_listed_and_never_selected_automatically() {
        let rows = [
            json!({"id":"demo:1m", "base_id":"demo", "mode":"1m", "kind":"text", "ready":true,"reload_on_switch":true}),
            json!({"id":"demo:turbo", "base_id":"demo", "mode":"turbo", "kind":"text"}),
            json!({"id":"quick", "base_id":"demo", "mode":"fast", "kind":"text","reload_on_switch":false}),
            json!({"id":"demo", "base_id":"demo", "mode":"strict", "kind":"text"}),
            json!({"id":"art", "base_id":"art", "mode":"fast", "kind":"image"}),
            json!({"id":"remote", "base_id":"remote", "mode":"strict", "kind":"text","owned_by":"remote"}),
        ];
        let routes = text_routes(&rows);
        assert_eq!(
            select_route(&routes, None, Some("demo:1m")).unwrap().1,
            "demo"
        );
        assert_eq!(
            select_route(&routes, None, Some("quick")).unwrap().1,
            "quick"
        );
        for id in ["demo", "quick", "demo:turbo", "demo:1m"] {
            assert_eq!(select_route(&routes, Some(id), None).unwrap().1, id);
        }
        let error = select_route(&routes, Some("missing"), None).unwrap_err();
        assert!(error.contains(&available_routes(&routes)));
        assert!(error.contains("demo:1m (1M Context)"));
        assert!(error.contains("Reloads on switch"));
        assert!(error.contains("Instant switch"));
        assert!(!error.contains("art (") && !error.contains("remote ("));
    }
}
