//! Native FITQ admission uses the KV and staging layout of each serving graph.
use super::{default_session_ram_bytes, qwen4_workspace_bytes, Parsed, SCHEMA};
use oxe_control::checkpoint::{Checkpoint, MANIFEST};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

pub(crate) use oxe_control::checkpoint::inspect;

#[path = "../../qwen4exp/src/fitq_admission/verify.rs"]
mod verify;

fn companion(
    path: &Path,
    target: &Checkpoint,
    p: &Parsed,
) -> Result<Option<(PathBuf, u64)>, String> {
    if p.spec_mtp == Some(false) || p.draft_model.as_deref() == Some("none") {
        return Ok(None);
    }
    if let Some(name) = &p.draft_model {
        let path = std::fs::canonicalize(name).map_err(|e| format!("FITQ drafter: {e}"))?;
        let draft = inspect(&path)
            .map_err(|e| e.to_string())?
            .ok_or("expected a FITQ drafter")?;
        if !target.matches_draft(&draft) || (target.format == "fitq2" && draft.format != "fitq2") {
            return Err("FITQ DFlash2 config_sha256 mismatch".into());
        }
        return Ok(Some((path, draft.disk_bytes)));
    }
    if target.config_sha256.is_none() || (target.format == "fitq2" && !p.force_dflash2) {
        return Ok(None);
    }
    // Hub pulls are sibling directories. Never guess among several matches.
    let mut found = None;
    let absolute = std::path::absolute(path).map_err(|e| e.to_string())?;
    // A single-file Hub pull lives one level below the repository root.
    let absolute = if absolute.is_file()
        && absolute
            .parent()
            .and_then(Path::file_name)
            .is_some_and(|name| name.to_string_lossy().contains("--"))
    {
        absolute.parent().unwrap().to_owned()
    } else {
        absolute
    };
    if let Some(parent) = absolute.parent() {
        for entry in std::fs::read_dir(parent)
            .map_err(|e| e.to_string())?
            .flatten()
        {
            let candidate = entry.path();
            if candidate == absolute || entry.file_type().map_or(true, |t| t.is_symlink()) {
                continue;
            }
            if !candidate.join(MANIFEST).is_file()
                && !candidate.extension().is_some_and(|ext| ext == "fitq")
                && !entry
                    .file_name()
                    .to_string_lossy()
                    .to_ascii_lowercase()
                    .contains("dflash")
            {
                continue;
            }
            if let Ok(Some(draft)) = inspect(&candidate) {
                if target.matches_draft(&draft)
                    && (target.format != "fitq2" || draft.format == "fitq2")
                    && found.replace((candidate, draft.disk_bytes)).is_some()
                {
                    return Err("multiple FITQ companions; specify --draft-model".into());
                }
            }
        }
    }
    Ok(found)
}

pub(super) fn report(
    path: &Path,
    target: &Checkpoint,
    p: &Parsed,
    total: Option<u64>,
    available: Option<u64>,
) -> Result<Value, String> {
    report_with_sessions(
        path,
        target,
        p,
        total,
        available,
        std::env::var("OXN_DEVICE_SESSIONS").ok().as_deref(),
    )
}

fn report_with_sessions(
    path: &Path,
    target: &Checkpoint,
    p: &Parsed,
    total: Option<u64>,
    available: Option<u64>,
    sessions: Option<&str>,
) -> Result<Value, String> {
    if target.dflash2 {
        return Err("DFlash2 is a companion, not a target".into());
    }
    let ctx = p.ctx.unwrap_or(16384);
    use oxe_control::checkpoint::NativeFamily::*;
    let native = target.format == "fitq2";
    let family = if native {
        target
            .native_family()
            .ok_or("unsupported FITQ2 text architecture")?
    } else if matches!(
        target.architecture.as_str(),
        "qwen4_moe" | "qwen4" | "qwen4exp"
    ) {
        Qwen
    } else {
        return Err("unsupported FITQ architecture".into());
    };
    let max_ctx = if family == Mini { 524288 } else { 1048576 };
    if !(1..=max_ctx).contains(&ctx)
        || (family == Mini && p.streamed)
        || (cfg!(target_os = "macos")
            && native
            && (p.streamed || p.npu_prefill.as_deref() == Some("device")))
        || p.draft_n_max.is_some_and(|n| !(1..=8).contains(&n))
        || p.engine.as_deref() == Some("nemochonk")
        || (p.engine.as_deref() == Some("qwen4") && family != Qwen)
        || p.cache_k.is_some()
        || p.cache_v.is_some()
        || p.mtp_head.is_some()
        || p.mtp_tune.is_some()
        || p.cpus.is_some()
        || p.prefill_cpus.is_some()
        || p.ctx_checkpoints
            .is_some_and(|n| n > 2 || (!native && n != 2))
        || p.ubatch.is_some_and(|n| !(1..=4096).contains(&n))
        || p.npu_prefill
            .as_deref()
            .is_some_and(|s| !matches!(s, "auto" | "device" | "emu" | "none" | "off"))
    {
        return Err("unsupported FITQ architecture, context or launch options".into());
    }
    if native
        && (p.multimodal
            || p.kv_quant
                .as_deref()
                .is_some_and(|s| family != Qwen || s != "q4_0"))
    {
        return Err("FITQ2 requires text serving and the native cache layout".into());
    }
    let draft = companion(path, target, p)?;
    if p.force_dflash2 && draft.is_none() {
        return Err("no matching FITQ DFlash2 companion".into());
    }
    let mtp = draft.is_none() && target.mtp_bytes != 0 && p.spec_mtp != Some(false);
    if p.spec_mtp == Some(true) && draft.is_none() && !mtp {
        return Err("no matching FITQ speculative head".into());
    }
    let active = target
        .disk_bytes
        .checked_sub(target.ple_bytes)
        .and_then(|n| n.checked_sub(if p.multimodal { 0 } else { target.vision_bytes }))
        .and_then(|n| {
            n.checked_sub(if mtp || family != Qwen {
                0
            } else {
                target.mtp_bytes
            })
        })
        .ok_or("invalid FITQ groups")?;
    let hot = if p.streamed {
        let limit = p.hot.unwrap_or(4 << 30);
        if limit == 0 || limit > 6 << 30 || target.experts_bytes == 0 {
            return Err("FITQ streaming requires experts and a positive cache up to 6 GiB".into());
        }
        limit.min(target.experts_bytes)
    } else {
        if p.hot.is_some() {
            return Err("--hot-experts-bytes requires --streamed-experts".into());
        }
        0
    };
    let ple_cache = target
        .ple_bytes
        .min(if p.streamed { 64 << 20 } else { 256 << 20 });
    let draft_bytes = draft.as_ref().map_or(0, |d| d.1);
    let resident = active
        .checked_sub(if p.streamed { target.experts_bytes } else { 0 })
        .and_then(|n| n.checked_add(hot))
        .and_then(|n| n.checked_add(ple_cache))
        .and_then(|n| n.checked_add(draft_bytes))
        .ok_or("FITQ weight overflow")?;
    let session = p
        .session_ram
        .unwrap_or_else(|| default_session_ram_bytes(total));
    let quant = p
        .kv_quant
        .as_deref()
        .unwrap_or(if native { "q4_0" } else { "q8_0" });
    let staging = matches!(p.npu_prefill.as_deref(), Some("device" | "emu"))
        || (cfg!(target_os = "linux") && matches!(p.npu_prefill.as_deref(), None | Some("auto")));
    let padded = (ctx as u64).next_multiple_of(2048);
    let mut depth = p.draft_n_max;
    let draft_workspace = match &draft {
        Some((dir, _)) if native => {
            let limits =
                fitq::dflash::admission(dir, ctx).map_err(|e| format!("FITQ DFlash2: {e}"))?;
            if depth.is_some_and(|k| k > limits.max_depth) {
                return Err(format!(
                    "FITQ DFlash2 supports at most {} drafts per block",
                    limits.max_depth
                ));
            }
            depth.get_or_insert(verify::DEFAULT_DRAFT_DEPTH.min(limits.max_depth));
            limits.workspace
        }
        _ if family == Mini && mtp => ctx as u64 * 2048 * 4,
        _ => 0,
    };
    let (kv, workspace, layout) = match family {
        Mini => {
            let b =
                model::fitq_minicpm5::Minicpm5FitqBudget::new(0, ctx).map_err(|e| e.to_string())?;
            (
                b.kv / ctx as u64,
                b.workspace + if staging { 132 << 20 } else { 0 },
                "f32",
            )
        }
        Nano => (
            nemoexp::kv_budget_mode(nemoexp::KvMode::Tq4),
            nemoexp::RESERVE + (1 << 30) + if staging { 68 << 20 } else { 0 },
            "tq4",
        ),
        Qwen if native => {
            let kv = 8960;
            let journal = if mtp || draft.is_some() {
                let k = verify::qwen_depth(
                    depth.unwrap_or(verify::DEFAULT_DRAFT_DEPTH),
                    draft.is_some(),
                );
                verify::verify_workspace(k).map_err(|e| e.to_string())? as u64
            } else {
                0
            };
            let teacher = if mtp { 896 * padded + (68 << 20) } else { 0 };
            (
                kv,
                (2 << 30) + journal + teacher + (padded - (ctx as u64).next_multiple_of(256)) * kv,
                "q4_0",
            )
        }
        Qwen => {
            let v = match quant {
                "q8_0" => 34,
                "q4_0" => 18,
                _ => return Err("FITQ requires q8_0 or q4_0 KV".into()),
            };
            (
                10 * (16 * (34 + v) + 64),
                qwen4_workspace_bytes(ctx, false, false),
                quant,
            )
        }
    };
    let scratch = workspace
        .checked_add(draft_workspace)
        .and_then(|v| v.checked_add(session))
        .ok_or("FITQ workspace overflow")?;
    let mut budget = json!({
        "kv_bytes_per_position": kv,
        "scratch_bytes": scratch,
        "mtp_state_bytes": 0,
        "margin_bytes": p.margin.unwrap_or(1 << 30),
    });
    let mut required = oxe_supervisor::admission::required(&budget, ctx as u32, resident)
        .map_err(|e| e.to_string())?;
    let limit = total.into_iter().chain(available).min();
    if native && family == Qwen && staging {
        let dense = (209u64 << 20) + 40960 + if p.streamed { 128 << 20 } else { 0 };
        let headroom = limit.unwrap_or(u64::MAX).saturating_sub(required);
        let backend = p.npu_prefill.as_deref().unwrap_or("auto");
        let pipeline = if cfg!(target_os = "linux") && matches!(backend, "device" | "auto") {
            oxn::fitq::Staging::pipeline_plan(sessions, headroom.saturating_sub(dense))?.1
        } else {
            0
        };
        // Like the server, streamed auto can fall back to CPU if even the
        // selected pipeline does not fit. Explicit backends must fit in full.
        let extra = dense + pipeline;
        if !(p.streamed && backend == "auto" && extra > headroom) {
            required = required
                .checked_add(extra)
                .ok_or("FITQ workspace overflow")?;
            budget["scratch_bytes"] = json!(scratch + extra);
        }
    }
    let mode = if p.streamed {
        "streamed-experts"
    } else {
        "resident"
    };
    if let Some(limit) = limit.filter(|limit| *limit < required) {
        return Err(format!("FITQ {mode} requires {required} bytes, only {limit} available; use --streamed-experts with a bounded --hot-experts-bytes or reduce context"));
    }
    let engine = if native {
        "fitq2"
    } else if family == Qwen {
        "qwen4"
    } else {
        "oxe"
    };
    let mut arguments = p.launch_args(engine, ctx);
    if let Some(npu) = &p.npu_prefill {
        arguments.extend(["--oxe-npu-prefill".into(), npu.clone()]);
    }
    let spec = if draft.is_some() {
        "draft-dflash2"
    } else if mtp {
        "mtp"
    } else {
        "none"
    };
    arguments.extend([
        "--spec-type".into(),
        spec.into(),
        "--session-ram-bytes".into(),
        session.to_string(),
        "--ctx-checkpoints".into(),
        p.ctx_checkpoints.unwrap_or(2).to_string(),
    ]);
    if family == Qwen || !native {
        arguments.extend(["--oxe-kv-quant".into(), quant.into()]);
    }
    if let Some((path, _)) = &draft {
        arguments.extend(["--draft-model".into(), path.display().to_string()]);
    }
    if let Some(depth) = depth {
        arguments.extend(["--spec-draft-n-max".into(), depth.to_string()]);
    }
    if let Some(size) = p.ubatch {
        arguments.extend(["--ubatch-size".into(), size.to_string()]);
    }
    if p.streamed {
        arguments.extend([
            "--streamed-experts".into(),
            "--hot-experts-bytes".into(),
            hot.to_string(),
        ]);
    }
    if p.multimodal {
        arguments.push("--multimodal".into());
    }
    Ok(json!({
        "schema": SCHEMA,
        "engine": engine,
        "engine_version": env!("CARGO_PKG_VERSION"),
        "model": {
            "path": path,
            "architecture": target.architecture,
            "format": target.format,
            "file_bytes": target.disk_bytes,
            "disk_bytes": target.disk_bytes,
            "config_sha256": target.config_sha256,
            "active_bytes": active,
            "resident_weight_bytes": resident,
            "ple_disk_bytes": target.ple_bytes,
            "ple_cache_bytes": ple_cache,
            "vision_bytes": if p.multimodal { target.vision_bytes } else { 0 },
            "mtp_bytes": if mtp { target.mtp_bytes } else { 0 },
            "expert_bytes": target.experts_bytes,
            "hot_experts_bytes": hot,
            "draft_bytes": draft_bytes,
            "n_ctx_train": max_ctx,"kv":layout,
        },
        "residency_mode": mode,
        "required_bytes": required,
        "mtp": mtp,
        "speculative": mtp || draft.is_some(),
        "arguments": arguments,
        "warnings": [],
        "limits": {
            "context_window": ctx,
            "max_output": ctx.min(4096),
            "allocation_budget": budget,
        }
    }))
}

#[test]
fn recursive_and_hybrid_budgets() {
    for (arch, kv, stride) in [
        ("minicpm5_moe", "f32", 57344),
        (
            "nemochonk",
            "tq4",
            nemoexp::kv_budget_mode(nemoexp::KvMode::Tq4),
        ),
    ] {
        let target = Checkpoint {
            architecture: arch.into(),
            format: "fitq2".into(),
            disk_bytes: 1 << 30,
            ..Default::default()
        };
        let r = report(Path::new("model"), &target, &Parsed::default(), None, None).unwrap();
        assert_eq!(r["engine"], "fitq2");
        assert_eq!(r["model"]["kv"], kv);
        let no_cache = Parsed {
            ctx_checkpoints: Some(0),
            ..Default::default()
        };
        let args = report(Path::new("model"), &target, &no_cache, None, None).unwrap();
        assert!(args["arguments"]
            .as_array()
            .unwrap()
            .windows(2)
            .any(|pair| pair == ["--ctx-checkpoints", "0"]));
        assert_eq!(
            r["limits"]["allocation_budget"]["kv_bytes_per_position"],
            stride
        );
    }
    for unsupported in ["minicpm", "minicpm5", "unknown"] {
        let target = Checkpoint {
            architecture: unsupported.into(),
            format: "fitq2".into(),
            disk_bytes: 1 << 30,
            mtp_bytes: 1 << 20,
            attention_shape: Some((24, 4, 128)),
            ..Default::default()
        };
        assert!(report(Path::new("model"), &target, &Parsed::default(), None, None).is_err());
    }
    let target = Checkpoint {
        architecture: "qwen4_moe".into(),
        format: "fitq2".into(),
        disk_bytes: 1 << 30,
        mtp_bytes: 1 << 20,
        attention_shape: Some((24, 4, 128)),
        ..Default::default()
    };
    for backend in ["auto", "device", "emu", "off", "none"] {
        let mut p = Parsed {
            ctx: Some(4096),
            session_ram: Some(0),
            npu_prefill: Some(backend.into()),
            ..Default::default()
        };
        let run = |p: &Parsed| {
            report_with_sessions(Path::new("model"), &target, p, None, None, Some("2")).unwrap()
        };
        if cfg!(target_os = "macos") && backend == "device" {
            continue;
        }
        let staging = if matches!(backend, "none" | "off")
            || (cfg!(target_os = "macos") && backend == "auto")
        {
            0
        } else {
            (209u64 << 20)
                + 40960
                + if cfg!(target_os = "linux") && backend != "emu" {
                    oxn::fitq::Staging::pipeline_bytes(2).unwrap() as u64
                } else {
                    0
                }
        };
        let r = run(&p);
        assert_eq!(r["speculative"], true);
        let budget = &r["limits"]["allocation_budget"];
        let base = (2u64 << 30) + (68 << 20) + 896 * 4096 + staging;
        let journal =
            |depth| verify::verify_workspace(verify::qwen_depth(depth, false)).unwrap() as u64;
        assert_eq!(budget["scratch_bytes"], base + journal(5));
        for depth in [1, 2, 3, 5, 8] {
            p.draft_n_max = Some(depth);
            let r = run(&p);
            assert_eq!(
                r["limits"]["allocation_budget"]["scratch_bytes"],
                base + journal(depth)
            );
            let required = r["required_bytes"].as_u64().unwrap();
            assert!(report_with_sessions(
                Path::new("model"),
                &target,
                &p,
                None,
                Some(required - 1),
                Some("2")
            )
            .is_err());
        }
        p.draft_n_max = None;
        p.spec_mtp = Some(false);
        let r = run(&p);
        assert_eq!(r["speculative"], false);
        assert_eq!(
            r["limits"]["allocation_budget"]["scratch_bytes"],
            (2u64 << 30) + staging
        );
    }
}

#[cfg(target_os = "linux")]
#[test]
fn fitq2_pipeline_admission() {
    use oxn::fitq::Staging;
    let target = Checkpoint {
        architecture: "qwen4_moe".into(),
        format: "fitq2".into(),
        disk_bytes: 12 << 30,
        experts_bytes: 8 << 30,
        ple_bytes: 1 << 30,
        ..Default::default()
    };
    for streamed in [false, true] {
        let run = |backend: &str, sessions: Option<&str>, available| {
            let p = Parsed {
                streamed,
                ctx: Some(4096),
                session_ram: Some(0),
                npu_prefill: Some(backend.into()),
                ..Default::default()
            };
            report_with_sessions(Path::new("model"), &target, &p, None, available, sessions)
        };
        let cpu = run("off", Some("invalid"), None).unwrap();
        let emu = run("emu", Some("invalid"), None).unwrap();
        let base = emu["required_bytes"].as_u64().unwrap();
        let scratch = (2u64 << 30) + (209 << 20) + 40960 + if streamed { 128 << 20 } else { 0 };
        assert_eq!(emu["limits"]["allocation_budget"]["scratch_bytes"], scratch);
        assert_eq!(
            emu["model"]["ple_cache_bytes"],
            if streamed { 64 << 20 } else { 256 << 20 }
        );
        let required = |n| base + Staging::pipeline_bytes(n).unwrap() as u64;
        for backend in ["auto", "device"] {
            for n in [1, 2, 4] {
                let plan = run(backend, Some(&n.to_string()), Some(required(n))).unwrap();
                assert_eq!(plan["required_bytes"], required(n));
                assert_eq!(
                    plan["limits"]["allocation_budget"]["scratch_bytes"],
                    scratch + Staging::pipeline_bytes(n).unwrap() as u64
                );
            }
            for invalid in ["0", "5", "bogus"] {
                assert!(run(backend, Some(invalid), None).is_err());
            }
            assert_eq!(
                run(backend, None, Some(required(2))).unwrap()["required_bytes"],
                required(2)
            );
            assert_eq!(
                run(backend, None, Some(required(2) - 1)).unwrap()["required_bytes"],
                required(1)
            );
            let short = run(backend, None, Some(required(1) - 1));
            if streamed && backend == "auto" {
                assert_eq!(short.unwrap()["required_bytes"], cpu["required_bytes"]);
            } else {
                assert!(short.is_err());
            }
        }
        assert!(run("device", Some("4"), Some(required(4) - 1)).is_err());
    }
}

#[test]
fn resident_and_streamed_tiers() {
    let gib = 1u64 << 30;
    let active = 1439 * gib / 100;
    let target = Checkpoint {
        architecture: "qwen4_moe".into(),
        disk_bytes: active + 21 * gib,
        ple_bytes: 20 * gib,
        vision_bytes: gib,
        experts_bytes: 12 * gib,
        ..Default::default()
    };
    for ctx in [131072, 262144] {
        let run =
            |p: &Parsed, ram: u64| report(Path::new("target"), &target, p, Some(ram * gib), None);
        let mut p = Parsed {
            ctx: Some(ctx),
            ..Default::default()
        };
        let resident = run(&p, 32).unwrap();
        assert_eq!(
            resident["model"]["resident_weight_bytes"],
            active + (256 << 20)
        );
        assert!(run(&p, 16).unwrap_err().contains("--streamed-experts"));
        p.streamed = true;
        let streamed = run(&p, 16).unwrap();
        assert_eq!(streamed["model"]["ple_cache_bytes"], 64 << 20);
        assert_eq!(
            streamed["model"]["resident_weight_bytes"],
            active - 8 * gib + (64 << 20)
        );
        let required = streamed["required_bytes"].as_u64().unwrap();
        assert_eq!(
            required,
            active - 8 * gib + (64 << 20) + (256 << 20) + 3 * gib + ctx as u64 * (2048 + 11520)
        );
        assert!(report(
            Path::new("target"),
            &target,
            &p,
            Some(16 * gib),
            Some(required - 1)
        )
        .is_err());
        p.multimodal = true;
        assert_eq!(run(&p, 16).unwrap()["model"]["active_bytes"], active + gib);
        p.hot = Some(7 * gib);
        assert!(run(&p, 16).is_err());
    }
}

#[test]
fn packed_qwen_resident_admission() -> Result<(), Box<dyn std::error::Error>> {
    use sha2::{Digest, Sha256};
    use std::fs;
    let tmp = tempfile::tempdir()?;
    let input = tmp.path().join("model.safetensors");
    let out = tmp.path().join("packed");
    let table = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
    let expert = "model.language_model.layers.0.mlp.experts.0.up_proj.weight";
    let head = "mtp.fc_hidden.weight";
    let mtp_expert = "mtp.layers.0.mlp.experts.0.down_proj.weight";
    let mut metadata = json!({
        (table): {"dtype":"F8_E4M3","shape":[1,128],"data_offsets":[0,128]}
    });
    let mut body = vec![0; 128];
    for (name, n) in [(expert, 128), (head, 1), (mtp_expert, 128)] {
        let start = body.len();
        for i in 0..n * 128 {
            body.extend(((i % 251) as f32 - 125.).to_le_bytes());
        }
        metadata[name] = json!({"dtype":"F32","shape":[n,128],"data_offsets":[start,body.len()]});
    }
    let header = serde_json::to_vec(&metadata)?;
    fs::write(
        &input,
        [&(header.len() as u64).to_le_bytes()[..], &header, &body].concat(),
    )?;
    fs::write(
        tmp.path().join("config.json"),
        br#"{"model_type":"qwen4_moe","text_config":{"hidden_size":2048,"num_hidden_layers":40}}"#,
    )?;
    let pack = |profile: &str| {
        crate::fitq_cmd::run(&[
            input.to_str().unwrap().into(),
            "--out".into(),
            out.to_str().unwrap().into(),
            "--profile".into(),
            profile.into(),
        ])
    };
    for profile in ["fast", "turbo"] {
        assert!(pack(profile)
            .unwrap_err()
            .to_string()
            .contains("resident-32g"));
        assert!(!out.exists());
    }
    pack("resident-32g-3.5")?;
    let folder = fitq::container_v2::Folder::open(&out)?;
    let root = folder.manifest();
    for (name, group, role) in [
        (table, "tables", "table"),
        (expert, "experts", "expert"),
        (head, "mtp", "native"),
        (mtp_expert, "mtp", "expert"),
    ] {
        assert_eq!(
            root["meta"]["shards"][folder.shard_for(name).unwrap()]["group"],
            group
        );
        assert_eq!(root["tensors"][name]["role"], role);
    }
    assert_eq!(root["tensors"][expert]["sign_in"], "L0.in.experts.k128");
    assert_eq!(root["tensors"][mtp_expert]["sign_in"], "L40.in.mtp.k128");
    assert_eq!(root["tensors"][expert]["rot_out"], 128);
    let check = || -> Result<Checkpoint, Box<dyn std::error::Error>> {
        let target = inspect(&out)?.unwrap();
        assert!(target.ple_bytes > 0 && target.mtp_bytes > 0 && target.experts_bytes > 0);
        let ram = 32 << 30;
        let r = report(&out, &target, &Parsed::default(), Some(ram), Some(ram))?;
        assert_eq!(r["residency_mode"], "resident");
        assert_eq!(
            r["model"]["active_bytes"],
            target.disk_bytes - target.ple_bytes
        );
        assert_eq!(r["model"]["mtp_bytes"], target.mtp_bytes);
        assert!(r["required_bytes"].as_u64().unwrap() <= ram);
        assert_eq!(r["mtp"], true);
        assert!(r["arguments"]
            .as_array()
            .unwrap()
            .windows(2)
            .any(|v| v == ["--spec-type", "mtp"]));
        Ok(target)
    };
    let target = check()?;

    // Re-sign the same payload with legacy groups, including a head in
    // the expert bank. Its bytes must only be charged to MTP once.
    let path = out.join(MANIFEST);
    let legacy = fs::read_to_string(&path)?
        .replace(r#""group":"tables""#, r#""group":"table""#)
        .replace(r#""group":"experts""#, r#""group":"expert""#)
        .replace(r#""group":"mtp""#, r#""group":"expert""#)
        .replace(root["meta"]["signature"].as_str().unwrap(), &"0".repeat(64));
    let signature = format!("{:x}", Sha256::digest(&legacy));
    fs::write(path, legacy.replacen(&"0".repeat(64), &signature, 1))?;
    let old = check()?;
    assert_eq!(old.ple_bytes, target.ple_bytes);
    assert_eq!(
        old.experts_bytes + old.mtp_bytes,
        target.experts_bytes + target.mtp_bytes
    );
    assert_eq!(
        old.mtp_bytes,
        (folder.tensor_bytes(head)?
            + folder.tensor_bytes(mtp_expert)?
            + folder.tensor_bytes("L40.in.mtp.k128")?) as u64
    );
    Ok(())
}
