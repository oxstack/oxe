use oxe_control::settings::write_calibration;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
use oxe_core::calibrate::{calibrate_apple, AppleMeasurements};
use oxe_core::calibrate::{Accelerator, CalibrationReport, PackForecast, PlanProfile};
use serde_json::{json, Value};
use std::path::Path;

const HELP: &str = "usage: oxe calibrate [--plan] [--write PATH] [--json] [--verbose]
Measure memory speed on Linux or Apple Silicon macOS and preview oxe.toml. Use --write oxe.toml to save it.
--plan saves a whole-plan profile (default oxe/plan.json in the config directory).
Set measured device policy with --ycol-3pd, --prfm-distance BYTES and --gpu-cpu-split PCT (0..50).
--accelerator cpu|adreno|metal|hexagon|hexagon_v73|hexagon_v81 selects plan policy.
--forecast REUSE SAVED_MS_PER_RUN PACK_MS supplies measured packing costs (default disabled).";

#[cfg(any(test, not(all(target_os = "macos", target_arch = "aarch64"))))]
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

const OS: &str = if cfg!(target_os = "macos") {
    "macOS"
} else {
    "Linux"
};

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn apple(plan: bool) -> std::io::Result<(CalibrationReport, Option<AppleMeasurements>)> {
    use std::io::Error;
    fn counter(name: &str) -> std::io::Result<usize> {
        let out = std::process::Command::new("/usr/sbin/sysctl")
            .args(["-n", name])
            .output()?;
        if !out.status.success() {
            return Err(Error::other(format!("unavailable counter {name}")));
        }
        String::from_utf8_lossy(&out.stdout)
            .trim()
            .parse()
            .map_err(Error::other)
    }
    let logical_cpus = counter("hw.logicalcpu")?;
    let performance_cpus = counter("hw.perflevel0.logicalcpu")?;
    let ram = sched::physical_memory().ok_or_else(|| Error::other("missing RAM size"))?;
    let r = calibrate_apple(
        logical_cpus,
        performance_cpus,
        ram,
        sched::available_memory()?,
    )?;
    if !plan {
        return Ok((r, None));
    }
    let sme2 = counter("hw.optional.arm.FEAT_SME2").unwrap_or(0) == 1;
    let best = r
        .samples
        .iter()
        .find(|s| s.workers == r.config.workers.get())
        .ok_or_else(|| Error::other("missing selected CPU measurement"))?;
    let cpu_read_mb_s = (best.read_gb_s * 1000.).round() as u64;
    let rate =
        oxe_metal::copy_bandwidth_gb_s().ok_or_else(|| Error::other("Metal copy probe failed"))?;
    Ok((
        r,
        Some(AppleMeasurements {
            logical_cpus,
            performance_cpus,
            sme2,
            cpu_read_mb_s,
            metal_copy_mb_s: (rate * 1000.).round() as u64,
        }),
    ))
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
        "hardware": chip, "os":OS, "samples":samples,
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
    let mut plan = false;
    let mut accelerator = None;
    let mut forecast = None;
    let (mut ycol, mut prfm, mut split) = (false, None, None);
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
            "--plan" => plan = true,
            "--accelerator" if accelerator.is_none() => {
                accelerator = Some(
                    serde_json::from_value::<Accelerator>(json!(args.next().ok_or(HELP)?))
                        .map_err(|_| HELP)?,
                );
            }
            "--forecast" if forecast.is_none() => {
                let expected_reuse = args.next().ok_or(HELP)?.parse().map_err(|_| HELP)?;
                let mut cost = || {
                    args.next()
                        .and_then(|s| s.parse::<f64>().ok())
                        .filter(|n| n.is_finite() && *n >= 0.)
                        .ok_or(HELP)
                };
                forecast = Some(PackForecast {
                    expected_reuse,
                    saved_ms_per_run: cost()?,
                    pack_ms: cost()?,
                });
            }
            "--ycol-3pd" => ycol = true,
            "--prfm-distance" if prfm.is_none() => {
                prfm = Some(args.next().ok_or(HELP)?.parse::<u32>().map_err(|_| HELP)?)
            }
            "--gpu-cpu-split" if split.is_none() => {
                split = Some(
                    args.next()
                        .and_then(|x| x.parse::<u8>().ok())
                        .filter(|x| *x <= 50)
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
    if !plan
        && (accelerator.is_some()
            || forecast.is_some()
            || ycol
            || prfm.is_some()
            || split.is_some())
    {
        return Err(HELP.into());
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let (chip, r, measurements) = {
        let (r, m) = apple(plan).map_err(|e| format!("Cannot measure this system: {e}"))?;
        ("Apple Silicon", r, m)
    };
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    let (chip, r, measurements) = {
        if !cfg!(target_os = "linux") {
            return Err("Calibration requires Linux or Apple Silicon macOS.".into());
        }
        if matches!(accelerator, Some(Accelerator::Metal)) {
            return Err("--accelerator metal requires Apple Silicon macOS measurements".into());
        }
        let chip = hardware(&std::fs::read("/proc/device-tree/compatible").unwrap_or_default());
        let r = oxe_core::calibrate::calibrate()
            .map_err(|e| format!("Cannot measure this system: {e}"))?;
        (chip, r, None)
    };
    if plan {
        let mut profile = PlanProfile::measured(&r);
        if measurements.is_some() {
            profile.schema = 3;
            profile.apple = measurements;
        }
        profile.accelerator = accelerator.unwrap_or(if measurements.is_some() {
            Accelerator::Metal
        } else if split.unwrap_or_default() > 0 || chip.starts_with("Snapdragon X") {
            Accelerator::Adreno
        } else {
            Accelerator::Cpu
        });
        profile.forecast = Some(forecast.unwrap_or_default());
        profile.ycol_3pd = ycol;
        profile.prfm_distance_bytes = prfm.unwrap_or_default();
        profile.gpu_cpu_split_pct = split.unwrap_or_default();
        let default = oxe_control::settings::config().with_file_name("plan.json");
        if path.is_none() {
            std::fs::create_dir_all(default.parent().unwrap()).map_err(|e| e.to_string())?;
        }
        let dest = path.map(Path::new).unwrap_or(&default);
        write_calibration(dest, &profile).map_err(|e| format!("Cannot save plan: {e}"))?;
        if json {
            let mut value = report(&r, chip);
            value["plan"] = json!(profile);
            value["fingerprint"] = profile.fingerprint().into();
            println!("{value}");
        } else {
            println!(
                "Saved plan {profile}\nFingerprint {}",
                profile.fingerprint()
            );
        }
        return Ok(());
    }
    let body = r.config.to_string();
    if let Some(p) = path {
        write_calibration(Path::new(p), &r.config)
            .map_err(|e| format!("Cannot save calibration: {e}"))?;
    }
    if json {
        println!("{}", report(&r, chip));
        return Ok(());
    }
    println!("{chip} · {OS}\nSustained memory reads");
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
    assert!(run(&["--plan".into(), "--gpu-cpu-split".into(), "51".into()]).is_err());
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

#[test]
fn atomic_plan_round_trip() {
    use oxe_control::settings::read_calibration;
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("plan.json");
    let mut p:PlanProfile=r#"{"schema":2,"core_team":7,"ycol_3pd":true,"prfm_distance_bytes":256,"gpu_cpu_split_pct":25}"#.parse().unwrap();
    write_calibration(&file, &p).unwrap();
    let original = read_calibration::<PlanProfile>(&file).unwrap();
    assert_eq!(original, p);
    p.gpu_cpu_split_pct = 100;
    assert!(write_calibration(&file, &p).is_err());
    assert_eq!(read_calibration::<PlanProfile>(&file).unwrap(), original);
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore = "requires a Metal device and idle CPU"]
fn apple_plan_replaces_legacy_profile_atomically() {
    use oxe_control::settings::read_calibration;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("plan.json");
    std::fs::write(&path, r#"{"workers":2}"#).unwrap();
    run(&[
        "--plan".into(),
        "--write".into(),
        path.to_str().unwrap().into(),
    ])
    .unwrap();
    let p = read_calibration::<PlanProfile>(&path).unwrap();
    assert_eq!(p.schema, 3);
    let metrics = p.apple.unwrap();
    assert!(metrics.cpu_read_mb_s > 0 && metrics.metal_copy_mb_s > 0);
    assert!(p.core_team <= metrics.logical_cpus);
    let mut invalid = p;
    invalid.apple = None;
    assert!(write_calibration(&path, &invalid).is_err());
    assert_eq!(read_calibration::<PlanProfile>(&path).unwrap(), p);
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
}

#[cfg(target_os = "linux")]
#[test]
fn calibrated_plan_reaches_router_packer_and_adreno() {
    use server::routing::{Geometry, PlanRouter};
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("plan.json");
    run(&[
        "--plan",
        "--write",
        file.to_str().unwrap(),
        "--accelerator",
        "adreno",
        "--gpu-cpu-split",
        "25",
        "--forecast",
        "4",
        "1.5",
        "3",
    ]
    .map(String::from))
    .unwrap();
    let mut profile: PlanProfile = oxe_control::settings::read_calibration(&file).unwrap();
    assert_eq!(profile.schema, 3);
    assert!(profile.roof_gbps.unwrap() > 0.);
    assert!(profile.available_ram_bytes.unwrap() > 0);
    for schema in [3, 2] {
        profile.schema = schema;
        let text = profile.to_string();
        let router: PlanRouter = text.parse().unwrap();
        assert_eq!(router.profile, profile);
        assert_eq!(router.roof_gbps, profile.roof_gbps);
        let policy = router.route(
            Geometry {
                total_bytes: 1024,
                active_bytes: 512,
                is_moe: true,
                context_len: 2048,
                batch_size: 1,
                quality_profile: Default::default(),
            },
            1024,
            None,
        );
        assert_eq!(
            (policy.workers, policy.gpu_split_pct),
            (profile.core_team, 25)
        );
        assert!(server::bg_pack::eligible(Some(policy), router.profile.forecast).is_some());
        assert!(server::bg_pack::eligible(Some(policy), Some(PackForecast::default())).is_none());
        assert_eq!(
            oxe_core::calibrate::plan_columns(Ok(text.as_bytes()), 2048),
            512
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn metal_requires_apple_measurements() {
    assert!(
        run(&["--plan".into(), "--accelerator".into(), "metal".into()])
            .unwrap_err()
            .contains("Apple Silicon")
    );
}
