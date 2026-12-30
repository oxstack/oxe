//! Read-only host diagnostics and authenticated local router probes.
use crate::models_cmd::{default_config_path, Config};
use oxe_control::opt_ins;
use serde::Serialize;
use serde_json::Value;
#[cfg(any(target_os = "linux", test))]
use std::path::Path;
use std::{
    env,
    fmt::Write as _,
    io::Read,
    process::{Command, Stdio},
    time::{Duration, Instant},
};

#[derive(Default, Serialize)]
struct Service {
    state: String,
    swap_current: Option<String>,
    swap_max: Option<String>,
    update_timer: Option<String>,
}

#[derive(Serialize)]
struct Model {
    id: String,
    kind: String,
    context_window: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mode: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reload_on_switch: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mode_title: Option<String>,
}

impl Model {
    fn from_row(row: &Value) -> Option<Self> {
        Some(Self {
            id: row["id"].as_str()?.into(),
            kind: row["kind"].as_str().unwrap_or("text").into(),
            context_window: row["context_window"]
                .as_u64()
                .or_else(|| row["context_length"].as_u64()),
            mode: row["mode"].as_str().map(str::to_owned),
            reload_on_switch: row["reload_on_switch"].as_bool(),
            mode_title: row["oxe_mode_info"]["title"].as_str().map(str::to_owned),
        })
    }
}

#[derive(Default, Serialize)]
struct Report {
    os: String,
    arch: String,
    cores: usize,
    ram_total: Option<u64>,
    ram_available: Option<u64>,
    features: Vec<String>,
    accelerators: std::collections::BTreeMap<String, bool>,
    service: Service,
    listen: String,
    health: bool,
    models: Option<Vec<Model>>,
    tips: Vec<String>,
}

fn command(name: &str, args: &[&str]) -> Option<String> {
    // A stalled user bus or graphics driver must not hang the report.
    let deadline = Instant::now() + Duration::from_millis(150);
    let mut child = Command::new(name)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let stdout = child.stdout.take()?;
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    std::thread::spawn(move || {
        let mut output = String::new();
        if stdout.take(512 << 10).read_to_string(&mut output).is_ok() {
            let _ = tx.send(output.trim().to_owned());
        }
    });
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => {
                return rx
                    .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                    .ok()
            }
            Ok(Some(_)) => return None,
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(3)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn service() -> Service {
    let s = command(
        "systemctl",
        &[
            "--user",
            "show",
            "oxe.service",
            "-p",
            "ActiveState,MemorySwapCurrent,MemorySwapMax",
        ],
    )
    .unwrap_or_default();
    let field = |key: &str| {
        s.lines()
            .find_map(|l| l.strip_prefix(key))
            .map(String::from)
    };
    Service {
        state: field("ActiveState=").unwrap_or("unknown".into()),
        swap_current: field("MemorySwapCurrent="),
        swap_max: field("MemorySwapMax="),
        update_timer: Some(
            command("systemctl", &["--user", "is-active", "oxe-update.timer"])
                .unwrap_or("inactive or unavailable".into()),
        ),
    }
}

#[cfg(any(target_os = "macos", test))]
fn engine_launch_agent_state(list: &str) -> &'static str {
    list.lines()
        .filter_map(|line| {
            let mut fields = line.split_whitespace();
            let pid = fields.next()?;
            let _status = fields.next()?;
            let label = fields.next()?;
            matches!(label, "eu.oxstack.oxe" | "eu.oxstack.oxe.serve").then_some(if pid == "-" {
                "idle"
            } else {
                "running"
            })
        })
        .max_by_key(|state| *state == "running")
        .unwrap_or("not loaded")
}

#[cfg(target_os = "macos")]
fn service() -> Service {
    let state = command("launchctl", &["list"])
        .as_deref()
        .map(engine_launch_agent_state)
        .unwrap_or("unknown");
    Service {
        state: state.into(),
        ..Default::default()
    }
}

#[cfg(target_os = "linux")]
fn hardware(r: &mut Report) {
    let info = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let flags = info
        .lines()
        .find(|s| s.starts_with("Features"))
        .unwrap_or_default();
    for (flag, label) in [
        ("asimddp", "DotProd"),
        ("i8mm", "I8MM"),
        ("bf16", "BF16"),
        ("sme2", "SME2"),
    ] {
        if flags.split_whitespace().any(|v| v == flag) {
            r.features.push(label.into());
        }
    }
    let mut dirs: Vec<_> = env::var("DSP_LIBRARY_PATH")
        .unwrap_or_default()
        .split([';', ':'])
        .filter(|s| !s.is_empty())
        .map(std::path::PathBuf::from)
        .collect();
    dirs.extend([
        "/usr/lib/oxe/dsp".into(),
        "/usr/share/qcom/hexagon/v73".into(),
    ]);
    if let Some(home) = env::var_os("HOME") {
        dirs.push(Path::new(&home).join(".local/lib/oxe/dsp"));
    }
    if let Ok(exe) = env::current_exe() {
        dirs.push(exe.with_file_name("dsp"));
    }
    let device = Path::new("/dev/fastrpc-cdsp").exists();
    let skeleton = dirs.iter().any(|p| p.join("liboxn_skel_v73.so").is_file());
    r.accelerators
        .insert("Hexagon AI chip device (/dev/fastrpc-cdsp)".into(), device);
    r.accelerators.insert(
        "Hexagon AI chip worker library (liboxn_skel_v73.so)".into(),
        skeleton,
    );
    if device {
        r.tips.push(r#"On Linux and Omarchy, TAG+="uaccess" grants AI chip access to the active desktop session. Headless services or services running after logout may need a udev group rule."#.into());
    } else if cfg!(target_arch = "aarch64") {
        r.tips.push("If this is a Snapdragon host, check that the Linux FastRPC driver and CDSP firmware are installed and that /dev/fastrpc-cdsp appears.".into());
    }
    if !skeleton && (device || cfg!(target_arch = "aarch64")) {
        r.tips.push("To enable Hexagon acceleration, build the matching worker library with your Qualcomm SDK and add its directory to DSP_LIBRARY_PATH. See docs/HEXAGON-NPU.md.".into());
    }
    let (ane, accessible) = oxe_ane::drm::probe();
    r.accelerators.insert(ane, accessible);
    if let Some(info) = command("vulkaninfo", &["--summary"]) {
        r.accelerators
            .insert("Vulkan".into(), info.contains("deviceName"));
    } else {
        let icd = ["/etc/vulkan/icd.d", "/usr/share/vulkan/icd.d"]
            .iter()
            .any(|p| {
                std::fs::read_dir(p).is_ok_and(|entries| {
                    entries
                        .flatten()
                        .any(|e| e.path().extension().is_some_and(|x| x == "json"))
                })
            });
        r.accelerators.insert(
            "Vulkan (ICD and render node)".into(),
            icd && Path::new("/dev/dri/renderD128").exists(),
        );
    }
}

#[cfg(target_os = "macos")]
fn hardware(r: &mut Report) {
    #[cfg(target_arch = "aarch64")]
    r.accelerators.insert(
        "Apple Neural Engine (Core ML)".into(),
        oxe_ane::macos::available(),
    );
    for flag in ["DotProd", "I8MM", "BF16", "SME2"] {
        if command("sysctl", &["-n", &format!("hw.optional.arm.FEAT_{flag}")]).as_deref()
            == Some("1")
        {
            r.features.push(flag.into());
        }
    }
    r.accelerators.insert(
        "Metal".into(),
        command("ioreg", &["-r", "-c", "IOAccelerator", "-d", "1"]).is_some_and(|v| !v.is_empty()),
    );
}

fn config_tips(cfg: &Config) -> Vec<String> {
    let mut tips = Vec::new();
    for (id, m) in &cfg.models {
        if m.image() && m.fast_mode {
            tips.push(format!(
                "{id} defaults to fast image generation. Use {id}:strict for the FP32 reference."
            ));
        }
        if m.image() || m.audio_kind().is_some() {
            continue;
        }
        for pair in m.arguments.windows(2) {
            if pair[0] == "--draft-model" && pair[1] != "none" {
                let status =
                    if std::fs::metadata(&pair[1]).is_ok_and(|m| m.is_file() && m.len() > 0) {
                        "present"
                    } else {
                        "missing or empty"
                    };
                tips.push(format!("{id} companion drafter {status}"));
            }
        }
        let compact = m.arguments.windows(2).any(|p| p == ["--engine", "qwen4"])
            && m.arguments
                .windows(2)
                .any(|p| p == ["--session-ram-bytes", "0"]);
        if m.arguments.windows(2).any(|p| {
            p[0] == "--ctx-checkpoints"
                && p[1]
                    .parse::<usize>()
                    .is_ok_and(|n| n < 8 && !(compact && n == 2))
        }) {
            tips.push(format!("{id} uses fewer than 8 checkpoints. Consider --ctx-checkpoints 8 if memory permits."));
        }
        if m.context_window > 65536
            && (id.to_lowercase().contains("qwen4") || m.arguments.iter().any(|s| s == "qwen4"))
            && !cfg.environment.contains_key("OXE_QWEN4_NVME_KV")
        {
            tips.push(format!("{id} can move older chat history to disk on Linux. Check free space on your SSD before using long chats."));
        }
    }
    tips
}

fn router(listen: &str) -> (bool, Option<Vec<Model>>) {
    let Ok(mut addr) = listen.parse::<std::net::SocketAddr>() else {
        return (false, None);
    };
    if addr.ip().is_unspecified() {
        addr.set_ip(if addr.is_ipv4() {
            std::net::Ipv4Addr::LOCALHOST.into()
        } else {
            std::net::Ipv6Addr::LOCALHOST.into()
        });
    }
    let agent = ureq::Agent::config_builder()
        .proxy(None)
        .max_redirects(0)
        .timeout_global(Some(Duration::from_millis(350)))
        .build()
        .new_agent();
    let health = oxe_control::local_get(&agent, &format!("http://{addr}/health"))
        .is_ok_and(|req| req.call().is_ok_and(|r| r.status().is_success()));
    let models = (|| {
        let body = oxe_control::local_get(&agent, &format!("http://{addr}/v1/models"))
            .ok()?
            .call()
            .ok()?
            .body_mut()
            .with_config()
            .limit(1 << 20)
            .read_to_string()
            .ok()?;
        let catalog: Value = serde_json::from_str(&body).ok()?;
        catalog["data"]
            .as_array()?
            .iter()
            .map(Model::from_row)
            .collect()
    })();
    (health, models)
}

fn human(r: &Report) -> String {
    let gib = |n: Option<u64>| {
        n.map_or("unknown".into(), |n| {
            format!("{:.1} GiB", n as f64 / 1073741824.)
        })
    };
    let yes = |v| if v { "yes" } else { "no" };
    let mut s = format!(
        "{} {} · {} cores · {} RAM ({} available)\n",
        r.os,
        r.arch,
        r.cores,
        gib(r.ram_total),
        gib(r.ram_available)
    );
    if !r.features.is_empty() {
        writeln!(s, "CPU  {}", r.features.join("  ")).unwrap();
    }
    for (name, ok) in &r.accelerators {
        writeln!(s, "{name}  {}", yes(*ok)).unwrap();
    }
    let svc = &r.service;
    writeln!(
        s,
        "{}  {}",
        if r.os == "macos" {
            "oxe LaunchAgent"
        } else {
            "oxe.service"
        },
        svc.state
    )
    .unwrap();
    if let Some(t) = &svc.update_timer {
        writeln!(
            s,
            "MemorySwapCurrent  {}  MemorySwapMax  {}\noxe-update.timer  {t}",
            svc.swap_current.as_deref().unwrap_or("unknown"),
            svc.swap_max.as_deref().unwrap_or("unknown")
        )
        .unwrap();
    }
    writeln!(
        s,
        "{}  /health {}  /v1/models {}",
        r.listen,
        yes(r.health),
        yes(r.models.is_some())
    )
    .unwrap();
    for m in r.models.iter().flatten() {
        write!(
            s,
            "  {}  {}  {}",
            m.id,
            m.kind,
            m.context_window
                .map_or("—".into(), |v| format!("{v} tokens"))
        )
        .unwrap();
        let title = m
            .mode_title
            .as_deref()
            .or_else(|| opt_ins::mode(m.mode.as_deref()?).map(|info| info.title));
        for label in title
            .into_iter()
            .chain(m.reload_on_switch.map(opt_ins::switch_label))
        {
            write!(s, " · {label}").unwrap();
        }
        s.push('\n');
    }
    for tip in &r.tips {
        writeln!(s, "Tip  {tip}").unwrap();
    }
    s
}

pub fn run(args: &[String]) -> Result<(), String> {
    const HELP: &str = "usage: oxe doctor [--json]";
    let json = match args {
        [] => false,
        [arg] if arg == "--json" => true,
        [arg] if arg == "-h" || arg == "--help" => {
            println!("{HELP}");
            return Ok(());
        }
        _ => return Err(HELP.into()),
    };
    let path = default_config_path();
    let mut cfg = Config::empty(path.clone());
    let mut tips = Vec::new();
    if path.exists() {
        match Config::load(&path) {
            Ok(mut c) => {
                if let Ok(mode) = env::var("OXE_QWEN4_NVME_KV") {
                    c.environment
                        .entry("OXE_QWEN4_NVME_KV".into())
                        .or_insert(mode);
                }
                tips = config_tips(&c);
                cfg = c;
            }
            Err(e) => tips.push(format!(
                "Fix {} ({})",
                path.display(),
                e.lines().next().unwrap_or("invalid config")
            )),
        }
    }
    let listen = cfg.listen;
    let address = listen.clone();
    let probe = std::thread::spawn(move || router(&address));
    let svc = std::thread::spawn(service);
    let (ram_total, ram_available) = server::cache::meminfo();
    let mut r = Report {
        os: env::consts::OS.into(),
        arch: env::consts::ARCH.into(),
        cores: std::thread::available_parallelism().map_or(0, usize::from),
        ram_total,
        ram_available,
        listen,
        tips,
        ..Default::default()
    };
    hardware(&mut r);
    server::upgrade::doctor(&mut r.tips);
    r.service = svc.join().unwrap_or_default();
    (r.health, r.models) = probe.join().unwrap_or_default();
    if r.service
        .swap_max
        .as_deref()
        .is_some_and(|s| s != "0" && s != "[not set]")
    {
        r.tips
            .push("Swap allowed. Set MemorySwapMax=0 in the oxe.service override.".into());
    }
    if !env::split_paths(&env::var_os("PATH").unwrap_or_default())
        .any(|dir| dir.join("gh").is_file())
    {
        r.tips
            .push("Install gh for provenance-verified updates.".into());
    }
    if r.service.update_timer.as_deref() == Some("inactive or unavailable") {
        r.tips
            .push("For automatic updates, check systemctl --user status oxe-update.timer.".into());
    }
    if json {
        println!("{}", serde_json::to_string(&r).map_err(|e| e.to_string())?);
    } else {
        print!("{}", human(&r));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inherited_stdout_cannot_extend_command_deadline() {
        let start = Instant::now();
        assert_eq!(command("sh", &["-c", "sleep 2 & echo done"]), None);
        assert!(start.elapsed() < Duration::from_secs(1));
        assert_eq!(command("echo", &["done"]).as_deref(), Some("done"));
    }

    #[test]
    fn offline_report_formats() {
        let r = Report {
            cores: 8,
            models: Some(vec![Model::from_row(
                &serde_json::json!({"id":"demo","context_window":4096}),
            )
            .unwrap()]),
            ..Default::default()
        };
        assert!(human(&r).contains("demo  text  4096 tokens"));
        let j = serde_json::to_value(r).unwrap();
        assert_eq!(j["cores"], 8);
        assert_eq!(
            j["models"][0],
            serde_json::json!({"id":"demo","kind":"text","context_window":4096})
        );
        assert_eq!(j["health"], false);
    }
    #[test]
    fn discovers_optional_mode_metadata_without_replacing_legacy_fields() {
        let row = serde_json::json!({
            "id":"demo:1m","kind":"text","context_length":1048576,
            "mode":"1m","reload_on_switch":true,"oxe_mode_info":{"title":"1M Context"}
        });
        let model = Model::from_row(&row).unwrap();
        assert_eq!(
            serde_json::to_value(&model).unwrap(),
            serde_json::json!({
                "id":"demo:1m","kind":"text","context_window":1048576,
                "mode":"1m","reload_on_switch":true,"mode_title":"1M Context"
            })
        );
        let report = Report {
            models: Some(vec![model]),
            ..Default::default()
        };
        assert!(human(&report)
            .contains("demo:1m  text  1048576 tokens · 1M Context · Reloads on switch"));
    }
    #[test]
    fn only_images_get_the_fast_default_tip() {
        let cfg = Config::parse(
            Path::new("models.toml"),
            r#"
[models.art]
kind = "image"
model = "/art.json"
[models.lab]
model = "/model.gguf"
fast_mode = true
context_window = 4096
max_output = 64
[models.lab.allocation_budget]
kv_bytes_per_position = 1
scratch_bytes = 0
mtp_state_bytes = 0
margin_bytes = 1
"#,
        )
        .unwrap();
        assert_eq!(
            config_tips(&cfg),
            ["art defaults to fast image generation. Use art:strict for the FP32 reference."]
        );
    }
    #[test]
    fn config_warnings() {
        let mut c = Config::parse(
            Path::new("models.toml"),
            r#"
[models.qwen4]
model="/demo"
arguments=["--ctx-checkpoints","2"]
context_window=131072
max_output=1024
[models.qwen4.allocation_budget]
kv_bytes_per_position=11520
scratch_bytes=1
mtp_state_bytes=0
margin_bytes=1
"#,
        )
        .unwrap();
        assert_eq!(config_tips(&c).len(), 2);
        c.environment
            .insert("OXE_QWEN4_NVME_KV".into(), "auto".into());
        c.models.get_mut("qwen4").unwrap().arguments.extend([
            "--engine".into(),
            "qwen4".into(),
            "--session-ram-bytes".into(),
            "0".into(),
        ]);
        assert!(config_tips(&c).is_empty());
        c.models.get_mut("qwen4").unwrap().arguments[1] = "8".into();
        assert!(config_tips(&c).is_empty());
        let args = &mut c.models.get_mut("qwen4").unwrap().arguments;
        args.extend([
            "--draft-model".into(),
            std::env::current_exe().unwrap().display().to_string(),
        ]);
        assert_eq!(config_tips(&c), ["qwen4 companion drafter present"]);
        c.models
            .get_mut("qwen4")
            .unwrap()
            .arguments
            .last_mut()
            .unwrap()
            .clear();
        assert_eq!(
            config_tips(&c),
            ["qwen4 companion drafter missing or empty"]
        );
    }
}

#[test]
fn launch_agent_probe_selects_only_the_engine() {
    let other = "123 0 eu.oxstack.oxe.arcade
456 0 eu.oxstack.oxe.update
";
    assert_eq!(engine_launch_agent_state(other), "not loaded");
    assert_eq!(
        engine_launch_agent_state(&format!(
            "{other}- 0 eu.oxstack.oxe
"
        )),
        "idle"
    );
    assert_eq!(
        engine_launch_agent_state(&format!(
            "{other}- 0 eu.oxstack.oxe
123 0 eu.oxstack.oxe.serve
"
        )),
        "running"
    );
}
