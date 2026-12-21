//! Read the local supervisor without starting or switching models.
use oxe_control::status::ControlStatus;
use serde_json::Value;
use std::time::Duration;

const HELP: &str = "usage: oxe status [--endpoint http://127.0.0.1:8090] [--json]
Show effective vocabulary settings, live Hexagon v73 capabilities and sibling STQ files.";

pub fn run(args: &[String]) -> Result<(), String> {
    let mut endpoint = None;
    let mut json = false;
    let mut args = args.iter().map(String::as_str);
    while let Some(arg) = args.next() {
        match arg {
            "--endpoint" => endpoint = Some(args.next().ok_or(HELP)?),
            "--json" => json = true,
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            _ => return Err(HELP.into()),
        }
    }
    let default = crate::preferences::load()
        .unwrap_or_default()
        .local_endpoint();
    let addr = oxe_control::launch::endpoint(endpoint.unwrap_or(&default))?;
    let agent = ureq::Agent::config_builder()
        .proxy(None)
        .max_redirects(0)
        .timeout_global(Some(Duration::from_secs(3)))
        .build()
        .new_agent();
    let get = |route: &str| -> Result<Value, String> {
        let mut response = agent
            .get(format!("http://{addr}/_control/v1/{route}"))
            .call()
            .map_err(|e| format!("cannot read {route} from local oxe serve at {addr}: {e}"))?;
        oxe_control::check_response(&mut response)?;
        let body = response
            .body_mut()
            .with_config()
            .limit(2 << 20)
            .read_to_vec()
            .map_err(|e| e.to_string())?;
        serde_json::from_slice(&body).map_err(|e| format!("invalid {route} response: {e}"))
    };
    let mut status = get("status")?;
    let snapshot: ControlStatus =
        serde_json::from_value(status.clone()).map_err(|e| format!("invalid status: {e}"))?;
    let catalog = get("models")?;
    let installed = catalog["installed"]
        .as_array()
        .ok_or("missing installed models")?;
    if json {
        status["installed"] = catalog["installed"].clone();
        println!("{status:#}");
        return Ok(());
    }
    println!(
        "{:?}  {}",
        snapshot.state,
        snapshot.model.as_deref().unwrap_or("—")
    );
    if let Some(latin) = snapshot.latin_vocab_only {
        println!(
            "latin_vocab_only  Qwen4={}  Nemo={}",
            latin.qwen4, latin.nemo
        );
    } else {
        println!("latin_vocab_only  unknown");
    }
    if let Some(h) = snapshot.hardware.engine.hexagon_v73 {
        println!(
            "Hexagon v73  HMX W4A8={}  DSA={}  VTCM Draft={}",
            h.hmx_w4a8, h.dsa, h.vtcm_draft
        );
    } else {
        println!("Hexagon v73  no live report");
    }
    for row in installed {
        if row["mode"] != "strict" {
            continue;
        }
        if let (Some(id), Some(bytes)) = (row["id"].as_str(), row["stq_sidecar_bytes"].as_u64()) {
            let badge = match row["stq_sidecar_extension"].as_str() {
                Some("oxq2h") => ".oxq2h",
                Some("oxqstq") => ".oxqstq",
                Some("oxstq") => ".oxstq",
                _ => "STQ",
            };
            println!("{id}  [{badge} sibling, {bytes} bytes]");
        }
    }
    Ok(())
}
