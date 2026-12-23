use oxe_control::settings::write_calibration;
use oxe_core::calibrate::{calibrate, CalibrationReport};
use serde_json::{json, Value};
use std::path::Path;

const HELP: &str = "usage: oxe calibrate [--write PATH] [--json] [--verbose]
Measure memory speed on Linux and preview oxe.toml. Use --write oxe.toml to save it.";

fn hardware(compatible: &[u8]) -> &'static str {
    for id in compatible.split(|&b| b == 0) {
        if id.starts_with(b"qcom,x1p") {
            return "Snapdragon X Plus";
        }
        if id.starts_with(b"qcom,x1e") {
            return "Snapdragon X Elite";
        }
    }
    std::env::consts::ARCH
}

fn report(r: &CalibrationReport, chip: &str) -> Value {
    let samples: Vec<_> = r
        .samples
        .iter()
        .map(|s| {
            json!({
                "workers": s.workers, "read_gb_s": s.read_gb_s,
                "barrier_ns": s.barrier_ns, "wake_ns": s.wake_ns
            })
        })
        .collect();
    json!({
        "hardware": chip, "os":"Linux", "samples":samples,
        "online_cpus":r.online_cpus, "available_cpus":r.available_cpus,
        "ram_bytes":r.ram_bytes, "available_ram_bytes":r.available_ram_bytes,
        "cgroup_max":r.cgroup_max, "cgroup_free":r.cgroup_free,
        "cgroup_swap_max":r.cgroup_swap_max, "stream_bytes":r.stream_bytes,
        "workers":r.config.workers, "memory_bytes":r.config.memory_bytes,
        "toml":r.config.to_string()
    })
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut args = args.iter();
    let (mut json, mut verbose, mut path) = (false, false, None);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--write" if path.is_none() => {
                path = Some(
                    args.next()
                        .filter(|v| !v.starts_with('-') && !v.is_empty())
                        .ok_or(HELP)?,
                )
            }
            "--json" => json = true,
            "--verbose" => verbose = true,
            "--help" | "-h" => {
                println!("{HELP}");
                return Ok(());
            }
            _ => return Err(HELP.into()),
        }
    }
    if !cfg!(target_os = "linux") {
        return Err("Calibration currently requires Linux.".into());
    }
    let chip = hardware(&std::fs::read("/proc/device-tree/compatible").unwrap_or_default());
    let r = calibrate().map_err(|e| format!("Cannot measure this system: {e}"))?;
    let body = r.config.to_string();
    if let Some(p) = path {
        write_calibration(Path::new(p), &r.config)
            .map_err(|e| format!("Cannot save calibration: {e}"))?;
    }
    if json {
        println!("{}", report(&r, chip));
        return Ok(());
    }
    println!("{chip} · Linux\nSustained memory reads");
    for s in &r.samples {
        println!(
            "  {:2} {:7}  {:6.2} GB/s",
            s.workers,
            if s.workers == 1 { "worker" } else { "workers" },
            s.read_gb_s
        );
    }
    println!(
        "Best measured team · {} workers\nRecommended RAM ceiling without swap · {:.2} GiB",
        r.config.workers,
        r.config.memory_bytes.get() as f64 / 1073741824.
    );
    if verbose {
        match r.cgroup_swap_max {
            Some(bytes) => println!("MemorySwapMax={bytes} bytes"),
            None => println!("No finite swap limit detected"),
        }
    }
    println!(
        "\noxe.toml · {}\n{body}",
        if path.is_some() { "saved" } else { "preview" }
    );
    Ok(())
}

#[test]
fn generic_labels_and_arguments() {
    assert_eq!(
        hardware(b"vendor,device\0qcom,x1p42100\0"),
        "Snapdragon X Plus"
    );
    assert_eq!(hardware(b"qcom,x1e80100"), "Snapdragon X Elite");
    assert!(run(&["--write".into(), "--json".into()]).is_err());
}

#[test]
fn calibration_file_round_trip() {
    use oxe_control::settings::read_calibration;
    use oxe_core::config::EngineConfig;
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("oxe.toml");
    let config: EngineConfig = "workers=4\nmemory_bytes=123".parse().unwrap();
    write_calibration(&file, &config).unwrap();
    assert_eq!(read_calibration::<EngineConfig>(&file).unwrap(), config);
    std::fs::write(&file, "workers=0\nmemory_bytes=123").unwrap();
    assert!(read_calibration::<EngineConfig>(&file).is_err());
}
