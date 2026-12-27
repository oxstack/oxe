//! Read the local supervisor without starting or switching models.
use oxe_control::opt_ins;
use oxe_control::status::{ControlStatus, ThroughputPhase, ThroughputTelemetry};
use serde_json::Value;
use std::io::{self, BufRead, BufReader, IsTerminal, Read, Write};
use std::net::SocketAddr;
use std::time::Duration;

const HELP: &str =
    "usage: oxe status [--endpoint http://127.0.0.1:8090] [--json] [--verbose] [--watch|-w]
Show live throughput, language settings, AI chip features and speed helpers.
Watch streams status updates and uses newline-delimited JSON with --json.";

pub fn run(args: &[String]) -> Result<(), String> {
    let mut endpoint = None;
    let mut json = false;
    let mut verbose = false;
    let mut watch = false;
    let mut args = args.iter().map(String::as_str);
    while let Some(arg) = args.next() {
        match arg {
            "--endpoint" => endpoint = Some(args.next().ok_or(HELP)?),
            "--json" => json = true,
            "--verbose" => verbose = true,
            "--watch" | "-w" => watch = true,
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
    if watch {
        return watch_status(addr, json);
    }
    let get = |route: &str| control_get(addr, route);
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
    println!("{}", status_line(&snapshot));
    if let Some(line) = snapshot
        .hardware
        .engine
        .throughput
        .as_ref()
        .and_then(throughput_line)
    {
        println!("{line}");
    }
    for line in runtime_lines(&snapshot) {
        println!("{line}");
    }
    if let Some(latin) = snapshot.latin_vocab_only {
        println!(
            "English-only boost  Qwen4 {}  Nano {}",
            if latin.qwen4 { "on" } else { "off" },
            if latin.nemo { "on" } else { "off" }
        );
    } else {
        println!("English-only boost unknown");
    }
    if let Some(name) = &snapshot.hardware.adreno_vulkan {
        println!("GPU compute available · {name} (Vulkan)");
    }
    if let Some(h) = snapshot.hardware.engine.hexagon_v73 {
        for (label, available) in [
            (opt_ins::COMPACT_PROMPTS, h.fitq_hmx),
            (opt_ins::EIGHT_BIT_COMPUTE, h.w8a8),
        ] {
            if let Some(yes) = available {
                println!(
                    "{label} · {}",
                    if yes { "available" } else { "unavailable" }
                );
            }
        }
        if verbose {
            println!(
                "Hexagon v73  HMX W4A8={}  DSA={}  VTCM Draft={}",
                h.hmx_w4a8, h.dsa, h.vtcm_draft
            );
        } else {
            println!(
                "AI chip detected · fast prompt reading {} · faster drafting {}",
                if h.hmx_w4a8 {
                    "available"
                } else {
                    "unavailable"
                },
                if h.vtcm_draft {
                    "available"
                } else {
                    "unavailable"
                }
            );
        }
    } else {
        println!(
            "{}",
            accelerator_line(&snapshot.hardware.available_accelerators)
        );
    }
    for row in installed {
        if row["mode"] != "strict" {
            continue;
        }
        if let (Some(id), Some(bytes)) = (row["id"].as_str(), row["stq_sidecar_bytes"].as_u64()) {
            if !verbose {
                println!(
                    "{id}  Speed helper attached · {:.1} MiB",
                    bytes as f64 / 1048576.
                );
                continue;
            }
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

pub fn unload(args: &[String]) -> Result<(), String> {
    const HELP: &str = "usage: oxe unload [--endpoint URL] [--json]";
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
    let result = oxe_control::unload(addr)?;
    if json {
        println!("{result}");
    } else {
        println!("{}", oxe_control::unload_message(&result));
    }
    Ok(())
}

fn accelerator_line(names: &[String]) -> String {
    if names.is_empty() {
        "AI chip status unavailable".into()
    } else {
        format!("Available accelerators · {}", names.join(", "))
    }
}

fn runtime_lines(snapshot: &ControlStatus) -> Vec<String> {
    let hw = &snapshot.hardware;
    let throughput = hw.engine.throughput.as_ref();
    let mut runtime = throughput
        .and_then(|t| t.runtime.clone())
        .unwrap_or_default();
    // The silicon snapshot counts admitted mirrors. The runtime counter
    // counts successful dispatches and can still be zero after strict work.
    let admission = throughput.and_then(|t| t.silicon.as_ref()).and_then(|s| {
        let layers = s["w4a8_layers"].as_u64()?;
        let total = s["total_layers"].as_u64()?;
        let tail = s["cpu_tail_layers"].as_u64()?;
        let mut line = format!("MoE layers  {layers}/{total} W4A8 prepared · CPU tail {tail}");
        if let Some(moe) = runtime.moe.take() {
            line.push_str(&format!(" · {} used since load", moe.w4a8_layers));
        }
        Some(line)
    });
    let mut lines = runtime.lines();
    lines.extend(admission);
    if let Some(event) = hw.desktop_reclaim {
        lines.push(event.to_string());
    }
    lines
}

fn status_line(snapshot: &ControlStatus) -> String {
    format!(
        "{:?}  {}",
        snapshot.state,
        snapshot.model.as_deref().unwrap_or("—")
    )
}

fn rate(value: Option<f64>) -> String {
    value.map_or_else(|| "—".into(), |rate| format!("{rate:.1} tok/s"))
}

fn throughput_line(throughput: &ThroughputTelemetry) -> Option<String> {
    Some(match throughput.phase {
        ThroughputPhase::Prefill => format!(
            "Throughput  PREFILL {}  ({}/{} tok, {} cached)",
            rate(throughput.prefill_tok_s),
            throughput.prompt_tokens,
            throughput.prompt_total,
            throughput.cached_tokens,
        ),
        ThroughputPhase::Decode => {
            let prefill = throughput
                .prefill_tok_s
                .map_or_else(String::new, |value| format!(" · prefill {value:.1} tok/s"));
            format!(
                "Throughput  DECODE {}  ({} tok{prefill})",
                rate(throughput.decode_tok_s),
                throughput.generated_tokens,
            )
        }
        ThroughputPhase::Idle => {
            let last = throughput.last.as_ref()?;
            format!(
                "Last turn   prefill {} ({} tok) · decode {} ({} tok)",
                rate(last.prefill_tok_s),
                last.prompt_tokens,
                rate(last.decode_tok_s),
                last.generated_tokens,
            )
        }
    })
}

fn watch_status(addr: SocketAddr, json: bool) -> Result<(), String> {
    let agent = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .proxy(None)
        .max_redirects(0)
        .timeout_connect(Some(Duration::from_secs(3)))
        .timeout_recv_response(Some(Duration::from_secs(3)))
        .build()
        .new_agent();
    let mut response = agent
        .get(format!("http://{addr}/_control/v1/events"))
        .header("Accept", "text/event-stream")
        .call()
        .map_err(|e| format!("cannot watch local oxe serve at {addr}: {e}"))?;
    oxe_control::check_response(&mut response)?;
    let mut reader = BufReader::new(response.body_mut().as_reader());
    let stdout = io::stdout();
    let tty = !json && stdout.is_terminal();
    let mut out = stdout.lock();
    while let Some(status) = read_status_event(&mut reader)? {
        let write = if json {
            writeln!(out, "{status}")
        } else {
            let snapshot: ControlStatus =
                serde_json::from_value(status).map_err(|e| format!("invalid status: {e}"))?;
            let line = status_line(&snapshot);
            let throughput = snapshot
                .hardware
                .engine
                .throughput
                .as_ref()
                .and_then(throughput_line);
            let mut lines = vec![line];
            lines.extend(throughput);
            lines.extend(runtime_lines(&snapshot));
            if tty {
                writeln!(out, "\x1b[2J\x1b[H{}", lines.join("\n"))
            } else {
                writeln!(out, "{}", lines.join("  ·  "))
            }
        };
        if let Err(e) = write.and_then(|()| out.flush()) {
            return if e.kind() == io::ErrorKind::BrokenPipe {
                Ok(())
            } else {
                Err(e.to_string())
            };
        }
    }
    Ok(())
}

fn read_status_event(reader: &mut impl BufRead) -> Result<Option<Value>, String> {
    const LIMIT: usize = 4 << 20;
    let mut line = String::new();
    let mut event = String::new();
    let mut data = String::new();
    loop {
        line.clear();
        if Read::take(&mut *reader, LIMIT as u64 + 1)
            .read_line(&mut line)
            .map_err(|e| e.to_string())?
            == 0
        {
            return Ok(None);
        }
        if line.len() > LIMIT {
            return Err("oversized control event".into());
        }
        let field = line.trim_end_matches(['\r', '\n']);
        if field.is_empty() {
            if !data.is_empty() && matches!(event.as_str(), "snapshot" | "status") {
                let mut value: Value = serde_json::from_str(&data)
                    .map_err(|e| format!("invalid {event} event: {e}"))?;
                if event == "snapshot" {
                    value = value
                        .get_mut("status")
                        .ok_or("snapshot missing status")?
                        .take();
                }
                return Ok(Some(value));
            }
            event.clear();
            data.clear();
        } else if let Some(name) = field.strip_prefix("event:") {
            event = name.trim().to_owned();
        } else if let Some(part) = field.strip_prefix("data:") {
            if data.len() + part.len() >= LIMIT {
                return Err("oversized control event".into());
            }
            data.push_str(part.strip_prefix(' ').unwrap_or(part));
            data.push('\n');
        }
    }
}

fn control_get(addr: SocketAddr, route: &str) -> Result<Value, String> {
    let agent = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .proxy(None)
        .max_redirects(0)
        .timeout_global(Some(Duration::from_secs(3)))
        .build()
        .new_agent();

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
}

pub fn decisions(args: &[String]) -> Result<(), String> {
    const USAGE:&str="usage: oxe decisions [--limit N] [--json] [--endpoint URL]\nShow recent text and image routing decisions, newest first.";
    let mut endpoint = None;
    let mut route = "decisions".to_string();
    let mut json = false;
    let mut args = args.iter().map(String::as_str);
    while let Some(arg) = args.next() {
        match arg {
            "--endpoint" => endpoint = Some(args.next().ok_or(USAGE)?),
            "--limit" if route == "decisions" => {
                let raw = args.next().ok_or(USAGE)?;
                let query = format!("limit={raw}");
                let limit = oxe_control::decision_limit(Some(&query))
                    .map_err(|_| "expected --limit N (1..=256)".to_string())?;
                route = format!("decisions?limit={limit}");
            }
            "--json" => json = true,
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            _ => return Err(USAGE.into()),
        }
    }
    let default = crate::preferences::load()
        .unwrap_or_default()
        .local_endpoint();
    let addr = oxe_control::launch::endpoint(endpoint.unwrap_or(&default))?;
    let payload = control_get(addr, &route)?;
    if json {
        println!("{payload:#}");
        return Ok(());
    }
    let rows = payload["decisions"].as_array().ok_or("missing decisions")?;
    if rows.is_empty() {
        println!("No decisions recorded yet.");
    }
    for row in rows {
        let field = |key: &str| row[key].as_str().unwrap_or("unknown");
        let mut state = match row["receipt"]["fallback_reason"].as_str() {
            Some(reason) if reason != "Incomplete" => format!("fallback ({reason})"),
            _ if row["warm"] == true => "warm".to_owned(),
            _ => "cold".to_owned(),
        };
        let r = &row["receipt"];
        let ledger =
            serde_json::from_value::<oxe_core::receipt::CriticalPathLedger>(r["ledger"].clone())
                .ok();
        if ledger.as_ref().is_some_and(|l| l.wall_ns == 0) {
            state.push_str(" incomplete (missing wall time)");
        } else if ledger.as_ref().is_some_and(|l| l.overcounted()) {
            state.push_str(" incomplete (overcounted)");
        } else if let Some(ledger) = ledger.filter(|_| r["status"] == "Complete") {
            let (value, unit) = if let Some(ms) = r["image_ms"].as_f64() {
                (ms, "ms")
            } else {
                (r["tok_per_s"].as_f64().unwrap_or_default(), "tok/s")
            };
            state.push_str(&format!(
                " Complete {value:.2} {unit} {:.3}% unexplained",
                ledger.unexplained_pct()
            ));
            if let Some(fp) = r["calibration_fingerprint"].as_str() {
                state.push_str(&format!(" profile {fp}"));
            }
        }
        println!(
            "#{} {} {} {} {state} — {}",
            row["seq"],
            field("kind"),
            field("mode"),
            field("backend"),
            field("explanation")
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accelerators_without_live_engine_telemetry() {
        assert_eq!(
            accelerator_line(&["Metal".into(), "Apple Neural Engine".into()]),
            "Available accelerators · Metal, Apple Neural Engine"
        );
        assert_eq!(
            accelerator_line(&["Hexagon CDSP".into()]),
            "Available accelerators · Hexagon CDSP"
        );
        assert_eq!(accelerator_line(&[]), "AI chip status unavailable");
    }

    #[test]
    fn human_status_omits_missing_measurements_and_survives_json_round_trip() {
        let mut value = serde_json::json!({"hardware":{"silicon":"test","os":"linux","available_accelerators":[]},
            "state":"Ready","active_requests":0,"queued_requests":0});
        let old: ControlStatus = serde_json::from_value(value.clone()).unwrap();
        assert!(runtime_lines(&old).is_empty());
        assert!(serde_json::to_value(old).unwrap()["hardware"]
            .get("desktop_reclaim")
            .is_none());
        value["hardware"]["throughput"] = serde_json::json!({"phase":"idle","active_requests":0,
            "prompt_tokens":0,"prompt_total":0,"cached_tokens":0,"generated_tokens":0,
            "runtime":{"cascade":{"tool_sam":{"proposed":4,"accepted":3}},
            "experts":{"resident":256,"total":256,"all_warm":40,"layers":40},
            "moe":{"w4a8_layers":30,"native_cpu_layers":10},
            "ttft":{"last_ms":72,"ema_ms":60},"first_tool_call":{"last_ms":121,"ema_ms":134},
            "batch":{"active":0,"peak":8}}});
        value["hardware"]["desktop_reclaim"] = serde_json::json!({"freed_mib":2890,"before_mib":23000,
            "after_mib":25890,"elapsed_ms":1020,"oxe_swap_bytes":0});
        let snapshot: ControlStatus = serde_json::from_value(value).unwrap();
        let text = runtime_lines(&snapshot).join("\n");
        for field in [
            "256/256",
            "40/40",
            "30 W4A8",
            "10 native/CPU",
            "ToolSam  3/4 accepted (75.0%)",
            "72 ms",
            "EMA 60 ms",
            "121 ms",
            "EMA 134 ms",
            "B=0",
            "peak 8",
            "2890 MiB",
            "23000 → 25890",
            "1020 ms",
            "swap=0",
        ] {
            assert!(text.contains(field), "{field} missing from {text}");
        }
        let json = serde_json::to_value(snapshot).unwrap();
        let cascade = &json["hardware"]["throughput"]["runtime"]["cascade"];
        assert_eq!(cascade["tool_sam"]["rate"], 0.75);
        assert!(cascade.get("mtp").is_none());
    }

    #[test]
    fn status_distinguishes_w4a8_admission_from_observed_dispatch() {
        for layers in [0, 24, 40] {
            let snapshot: ControlStatus = serde_json::from_value(serde_json::json!({
                "state":"Ready","active_requests":0,"queued_requests":0,
                "hardware":{"silicon":"test","os":"linux","available_accelerators":[],
                    "throughput":{"phase":"idle","active_requests":0,"prompt_tokens":0,
                    "prompt_total":0,"cached_tokens":0,"generated_tokens":0,
                    "silicon":{"w4a8_layers":layers,"total_layers":40,"cpu_tail_layers":40-layers},
                    "runtime":{"moe":{"w4a8_layers":0,"native_cpu_layers":40}}}}
            }))
            .unwrap();
            assert_eq!(
                runtime_lines(&snapshot),
                vec![format!(
                    "MoE layers  {layers}/40 W4A8 prepared · CPU tail {} · 0 used since load",
                    40 - layers
                )]
            );
        }
    }

    #[test]
    fn watch_reads_complete_sse_status_frames() {
        let mut stream = &b": keep-alive\r\nevent: snapshot\r\ndata: {\r\ndata: \"status\": {\"state\":\"Ready\"}, \"jobs\":[] }\r\n\r\nevent: jobs\ndata: []\n\nevent: status\ndata: {\"state\":\"Busy\"}\n\n"[..];
        assert_eq!(
            read_status_event(&mut stream).unwrap().unwrap()["state"],
            "Ready"
        );
        assert_eq!(
            read_status_event(&mut stream).unwrap().unwrap()["state"],
            "Busy"
        );
        assert_eq!(read_status_event(&mut stream).unwrap(), None);
    }
}
