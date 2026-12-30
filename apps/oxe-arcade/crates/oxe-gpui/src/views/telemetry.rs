use super::*;

pub(super) fn silicon_name(node: &Json) -> String {
    let chip = node["silicon"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("Silicon unavailable");
    let family = if chip.starts_with("qcom,x1") || chip.starts_with("qcom,x2") {
        if chip.starts_with("qcom,x1e") {
            "Snapdragon X Elite".into()
        } else if chip.starts_with("qcom,x1p") {
            "Snapdragon X Plus".into()
        } else {
            "Snapdragon X".into()
        }
    } else if chip.starts_with("apple,t") {
        "Apple silicon".into()
    } else {
        chip.to_owned()
    };
    match node["platform"].as_str() {
        Some("linux") => format!("{family} · Linux"),
        Some("macos") => format!("{family} · macOS"),
        _ => family,
    }
}

pub(super) fn latin_status(local: &Json) -> Option<String> {
    let switches = &local["latin_vocab_only"];
    let state = |on| if on { "On" } else { "Off" };
    Some(format!(
        "English-only boost on server · Qwen4 {} · Mistral Nano {}",
        state(switches["qwen4"].as_bool()?),
        state(switches["nemo"].as_bool()?),
    ))
}

pub(super) fn accelerator_status(local: &Json) -> Option<String> {
    let hw = &local["hardware"];
    let mut parts = Vec::new();
    for (key, label) in [
        ("fitq_hmx", oxe_control::opt_ins::COMPACT_PROMPTS),
        ("w8a8", oxe_control::opt_ins::EIGHT_BIT_COMPUTE),
    ] {
        if let Some(yes) = hw["hexagon_v73"][key].as_bool() {
            parts.push(format!(
                "{label} {}",
                if yes { "available" } else { "unavailable" }
            ));
        }
    }
    if hw["hexagon_v73"].is_null()
        && let Some(names) = hw["available_accelerators"].as_array()
    {
        let names: Vec<_> = names
            .iter()
            .filter_map(Json::as_str)
            .filter(|s| !s.is_empty())
            .collect();
        if !names.is_empty() {
            parts.push(format!("Available accelerators · {}", names.join(", ")));
        }
    }
    if let Some(name) = hw["adreno_vulkan"].as_str() {
        parts.push(format!("GPU compute · {name} (Vulkan)"));
    }
    (!parts.is_empty()).then(|| parts.join(" · "))
}

pub(super) fn hexagon_status(local: &Json) -> Option<String> {
    let caps = &local["hardware"]["hexagon_v73"];
    let support = |yes| if yes { "yes" } else { "no" };
    Some(format!(
        "AI chip · fast prompts {} · attention {} · local guesses {}",
        support(caps["hmx_w4a8"].as_bool()?),
        support(caps["dsa"].as_bool()?),
        support(caps["vtcm_draft"].as_bool()?),
    ))
}

pub(super) fn throughput(local: &Json) -> &Json {
    let hardware = &local["hardware"]["throughput"];
    if hardware.is_object() {
        hardware
    } else {
        &local["throughput"]
    }
}

pub(super) fn runtime_lines(live: &Json, local: &Json) -> Vec<String> {
    use oxe_control::status::{DesktopReclaim, RuntimeTelemetry};
    let mut lines = serde_json::from_value::<RuntimeTelemetry>(throughput(live)["runtime"].clone())
        .map(|runtime| runtime.lines())
        .unwrap_or_default();
    let reclaim = live["hardware"]
        .get("desktop_reclaim")
        .or_else(|| live.get("desktop_reclaim"))
        .or_else(|| local["hardware"].get("desktop_reclaim"));
    if let Some(event) =
        reclaim.and_then(|v| serde_json::from_value::<DesktopReclaim>(v.clone()).ok())
    {
        lines.push(event.to_string());
    }
    lines
}

pub(super) fn throughput_status(local: &Json) -> Option<String> {
    let live = throughput(local);
    let rate = |rate: &Json| {
        rate.as_f64()
            .map_or_else(|| "—".into(), |value| format!("{value:.1} tok/s"))
    };
    Some(match live["phase"].as_str()? {
        "prefill" => {
            let done = live["prompt_tokens"].as_u64()?;
            let total = live["prompt_total"].as_u64()?;
            let cached = match live["cached_tokens"].as_u64() {
                Some(n) if n > 0 => format!("  ·  {n} cached"),
                _ => String::new(),
            };
            format!(
                "PREFILL {}  ·  {done}/{total} tok{cached}",
                rate(&live["prefill_tok_s"])
            )
        }
        "decode" => {
            let generated = live["generated_tokens"].as_u64()?;
            let prefill = live["prefill_tok_s"]
                .as_f64()
                .map_or_else(String::new, |value| {
                    format!("  ·  prefill {value:.1} tok/s")
                });
            format!(
                "DECODE {}  ·  {generated} tok{prefill}",
                rate(&live["decode_tok_s"])
            )
        }
        "idle" if live["last"].is_object() => format!(
            "Last turn  ·  prefill {}  ·  decode {}",
            rate(&live["last"]["prefill_tok_s"]),
            rate(&live["last"]["decode_tok_s"]),
        ),
        _ => return None,
    })
}

pub(super) fn throughput_nav_badge(local: &Json) -> Option<String> {
    let live = throughput(local);
    match live["phase"].as_str()? {
        "prefill" => Some(
            live["prefill_tok_s"]
                .as_f64()
                .map_or_else(|| "PF —".into(), |rate| format!("PF {rate:.0} t/s")),
        ),
        "decode" => Some(
            live["decode_tok_s"]
                .as_f64()
                .map_or_else(|| "— t/s".into(), |rate| format!("{rate:.1} t/s")),
        ),
        _ => None,
    }
}

pub(super) fn prefill_progress(local: &Json) -> Option<f32> {
    let live = throughput(local);
    if live["phase"] != "prefill" {
        return None;
    }
    let total = live["prompt_total"].as_u64()?;
    let done = live["prompt_tokens"].as_u64()?;
    (total > 0).then(|| done.min(total) as f32 / total as f32)
}

pub(super) fn stq_badge(row: &Json) -> Option<String> {
    let bytes = row["stq_sidecar_bytes"].as_u64()?;
    Some(format!(
        "Fast-mode helper file · {:.2} GB",
        bytes as f64 / 1e9
    ))
}

pub(super) fn residency(local: &Json) -> String {
    let hw = &local["hardware"];
    let swap = match hw["process_swap_bytes"].as_u64() {
        Some(n) => format!("{n} B"),
        None => "unreported".into(),
    };
    let experts = match (
        hw["expert_slots_per_layer"].as_u64(),
        hw["experts_per_layer"].as_u64(),
    ) {
        (Some(n), Some(total)) if n <= total && total > 0 => format!("{n}/{total} slots per layer"),
        _ => "unreported".into(),
    };
    let mut line = format!("Disk swap {swap}   ·   Active experts {experts}");
    if let Some(tokens) = local["warm_kv_tokens"].as_u64() {
        line.push_str(&format!("   ·   Remembered {tokens} tokens"));
    }
    line
}

pub(super) fn node_metrics(node: &Json) -> Vec<String> {
    let mut lines = Vec::new();
    if node["healthy"] != true {
        return lines;
    }
    if let Some(ms) = node["rtt_ms"].as_f64().filter(|n| *n >= 0.) {
        lines.push(format!("RTT {ms:.2} ms"));
    }
    if let Some(rate) = node["link_mbps"].as_f64().filter(|n| *n > 0.) {
        lines.push(format!("Link probe {rate:.1} Mbps"));
    }
    let prefix = &node["prefix"];
    if let Some(model) = prefix["model"].as_str()
        && prefix["epoch"].is_u64()
        && prefix["epoch"] == node["cache_epoch"]
        && prefix["ttl_ms"].as_u64().is_some_and(|ttl| ttl > 0)
        && prefix["blocks"].as_array().is_some_and(|b| !b.is_empty())
    {
        lines.push(format!("Warm prefix hint · {model}"));
    }
    lines
}

pub(super) fn prefill(plan: &Json) -> Vec<String> {
    let Some(policy) = plan["policy"].as_str() else {
        return vec![];
    };
    let decision = match plan["last_decision"].as_str() {
        Some("fallback") => "fallback to local decode",
        Some(d) => d,
        None if plan["enabled"] == true => "ready",
        None => "inactive",
    };
    let mut lines = vec![format!("Shared prefill · {policy} · {decision}")];
    if let Some(helper) = plan["helper_node"].as_str() {
        let decode = plan["decode_node"].as_str().unwrap_or("—");
        lines.push(format!("Helper {helper} → decode {decode}"));
    }
    if let Some(ms) = plan["predicted_ttft_saving_ms"]
        .as_f64()
        .filter(|n| *n > 0.)
    {
        lines.push(format!("Predicted first token saving {ms:.0} ms"));
    }
    if let Some(n) = plan["active_transfers"].as_u64() {
        lines.push(format!("Active transfers {n}"));
    }
    lines
}

pub(super) fn backend(local: &Json) -> &str {
    local["hardware"]["active_backend"]
        .as_str()
        .filter(|b| !b.trim().is_empty())
        .unwrap_or_else(|| {
            if local["state"]
                .as_str()
                .is_some_and(|s| s.eq_ignore_ascii_case("empty") || s.eq_ignore_ascii_case("idle"))
            {
                "Idle · loads on first request"
            } else {
                "Backend unreported"
            }
        })
}
pub(super) fn memory(node: &Json) -> (String, f32) {
    let Some(free) = node["available_memory_bytes"].as_u64() else {
        return ("Memory unavailable".into(), 0.);
    };
    let gib = free as f32 / 1073741824.;
    let Some(total) = node["total_memory_bytes"]
        .as_u64()
        .filter(|n| *n > 0 && *n >= free)
    else {
        return (format!("{gib:.1} GiB available"), 0.);
    };
    let capacity = total as f32 / 1073741824.;
    (
        format!("{gib:.1} GiB available of {capacity:.1} GiB"),
        gib / capacity,
    )
}
pub(super) fn link(node: &Json, plan: &Json) -> Link {
    if node["healthy"] == false {
        return Link::Unknown;
    }
    if node["name"].is_string()
        && plan["last_decision"] == "streaming"
        && (node["name"] == plan["helper_node"] || node["name"] == plan["decode_node"])
    {
        return Link::Streaming;
    }
    match node["transport"].as_str() {
        Some("direct" | "p2p") => Link::Direct,
        Some("relay" | "helsinki" | "relay-hel1") => Link::Relay,
        _ if node["healthy"] == true => Link::Online,
        _ => Link::Unknown,
    }
}

pub(super) fn format_name(row: &Json) -> Option<&'static str> {
    match row["format"].as_str()?.to_ascii_lowercase().as_str() {
        "gguf" => Some("GGUF"),
        "mlx" => Some("MLX"),
        "fitq" => Some("FITQ"),
        "fitq2" => Some("FITQ2"),
        _ => None,
    }
}

pub(super) fn roof_gauge(local: &Json) -> Option<(String, f32)> {
    let live = throughput(local);
    if live["phase"] != "decode" {
        return None;
    }
    let s = &live["silicon"];
    let rate = s["achieved_gbps"].as_f64()?;
    let roof = s["roof_gbps"].as_f64()?;
    if roof <= 0. || rate < 0. {
        return None;
    }
    let pct = rate / roof * 100.;
    let backend = s["active_backend"].as_str().unwrap_or("Decode");
    Some((
        format!("{backend}  ·  {rate:.1} / {roof:.1} GB/s  ·  {pct:.0}% of roof (est.)"),
        (pct / 100.).min(1.) as f32,
    ))
}
