// SPDX-License-Identifier: MIT
use gguf::{GgmlType, Gguf};
use sha2::{Digest, Sha256};
use std::{io::Read, path::Path};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub fn run(args: &[String]) -> Result<()> {
    use fitq::rco::Budget;
    const USAGE: &str = "pack-fitq2 MODEL|HF_DIR|model.safetensors.index.json --out DIR|MODEL.fitq2 [--hessian H.oxh|H.safetensors] [--output-rotation] [--beam-width 1..16] [--sqnr-db N | --rco-budget-bpw N | --rco-budget-gib N | --target-bpw 3.0..4.5 | --profile fast|turbo|resident-32g-3|resident-32g-3.5|resident-32g-3.75] [--rco-draft-weight W]";
    if matches!(args, [flag] if flag == "--help" || flag == "-h") {
        println!("{USAGE}\nResident profiles budget routed weights with output rotation. The 3.5 and 3.75 profiles use Fq3p5 or better and report mandatory scale/sign overhead. Beam width defaults to 4. Named Hessians use F32[K] in the rotated input basis.");
        return Ok(());
    }
    let mut beam = None;
    let (model, rest) = args.split_first().ok_or(USAGE)?;
    let (mut out, mut hessian, mut gate, mut budget, mut draft) = (None, None, None, None, None);
    let mut rotation = false;
    let mut iter = rest.iter().map(String::as_str);
    while let Some(flag) = iter.next() {
        if flag == "--output-rotation" && !rotation {
            rotation = true;
            continue;
        }
        let value = iter.next().ok_or(USAGE)?;
        match flag {
            "--beam-width" if beam.is_none() => {
                let width = value.parse::<usize>()?;
                if !(1..=16).contains(&width) {
                    return Err(USAGE.into());
                }
                beam = Some(width);
            }
            "--out" if out.is_none() => out = Some(Path::new(value)),
            "--hessian" if hessian.is_none() => hessian = Some(Path::new(value)),
            "--rco-draft-weight" if draft.is_none() => draft = Some(value.parse()?),
            "--sqnr-db" if gate.is_none() && budget.is_none() => gate = Some(value.parse()?),
            _ if budget.is_none() && gate.is_none() => {
                budget = Some(match flag {
                    "--rco-budget-bpw" => Budget::Bpw(value.parse()?),
                    "--rco-budget-gib" => Budget::Gib(value.parse()?),
                    "--target-bpw" => {
                        let bpw = value.parse()?;
                        fitq::rco::mixed_bytes(8, bpw)?;
                        Budget::Mixed(bpw)
                    }
                    "--profile" => match value {
                        "fast" => Budget::Bpw(3.5),
                        "turbo" => Budget::Bpw(2.5),
                        "resident-32g-3" => Budget::Resident(3.0),
                        "resident-32g-3.5" => Budget::Resident(3.5),
                        "resident-32g-3.75" => Budget::Resident(3.75),
                        _ => return Err(USAGE.into()),
                    },
                    _ => return Err(USAGE.into()),
                })
            }
            _ => return Err(USAGE.into()),
        }
    }
    let budget = match (budget, draft) {
        (Some(Budget::Bpw(x)), Some(w)) => Some(Budget::JointBpw(x, w)),
        (Some(Budget::Gib(x)), Some(w)) => Some(Budget::JointGib(x, w)),
        (b, None) => b,
        _ => return Err("draft weighting requires --rco-budget-bpw or --rco-budget-gib".into()),
    };
    pack_budget(
        model.as_ref(),
        hessian,
        out.ok_or(USAGE)?,
        gate,
        budget,
        rotation,
        beam.unwrap_or(4),
    )
}

#[cfg(test)]
fn pack(path: &Path, hessian: Option<&Path>, out: &Path, gate: Option<f64>) -> Result<()> {
    pack_budget(path, hessian, out, gate, None, false, 4)
}
pub fn pack_budget(
    path: &Path,
    hessian: Option<&Path>,
    out: &Path,
    gate: Option<f64>,
    budget: Option<fitq::rco::Budget>,
    output_rotation: bool,
    beam_width: usize,
) -> Result<()> {
    let overlay = out.extension().is_some_and(|s| s == "fitq2");
    if overlay && budget.is_some() {
        return Err("RCO requires a standalone output directory".into());
    }
    if gate.is_some() && !overlay {
        return Err("SQNR option requires .fitq2".into());
    }
    let gate = overlay.then_some(gate.unwrap_or(22.));
    let mut magic = [0; 4];
    if !path.is_dir() {
        std::fs::File::open(path)?.read_exact(&mut magic)?;
    }
    if &magic != b"GGUF" {
        if gate.is_some() {
            return Err("sidecars require GGUF".into());
        }
        return Ok(fitq::pack::pack_with_beam(
            path,
            hessian,
            out,
            budget,
            output_rotation,
            beam_width,
        )?);
    }
    let g = Gguf::open(path)?;
    if !overlay
        && gguf::qwen4::is_35b(&g.header)
        && !matches!(budget, Some(fitq::rco::Budget::Resident(_)))
    {
        return Err(
            "Qwen4-35B requires --profile resident-32g-3, resident-32g-3.5 or resident-32g-3.75"
                .into(),
        );
    }
    let mut hasher = Sha256::new();
    std::io::copy(&mut std::io::BufReader::new(g.file()), &mut hasher)?;
    let digest = format!("{:x}", hasher.finalize());
    let mut writer = fitq::pack::Writer::new(out)?;
    writer.beam_width(beam_width)?;
    let mut calibration = None;
    if let Some(h) = hessian {
        let mut magic = [0; 4];
        use nix::libc;
        use std::os::unix::fs::OpenOptionsExt;
        let mut file = std::fs::File::options()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(h)?;
        if !file.metadata()?.is_file() {
            return Err("Hessian must be a regular file".into());
        }
        file.read_exact(&mut magic)?;
        if &magic == b"OXH1" {
            if g.header.architecture() != Some("minicpm5_moe") {
                return Err("OXH1 requires MiniCPM5".into());
            }
            calibration = Some(model::engine::oxq2h_cpm5::fitq_curvature(h, &digest)?);
        } else {
            writer.hessian(h)?;
        }
    }
    writer.output_rotation(output_rotation);
    if let Some(db) = gate {
        writer.sidecar(&digest, db)?;
    } else if matches!(g.header.architecture(), Some("dflash" | "dflash2")) {
        use gguf::Value;
        use serde_json::json;
        let target = g
            .header
            .get("dflash.config_sha256")
            .or_else(|| g.header.get("dflash.target_config_sha256"))
            .and_then(Value::as_str)
            .ok_or("DFlash2 requires a target config SHA-256")?;
        let mut config = json!({});
        for (key, value) in &g.header.metadata {
            let key = match key.as_str() {
                "tokenizer.ggml.mask_token_id" => "mask_token_id",
                key => {
                    let Some(k) = key.strip_prefix("dflash.") else {
                        continue;
                    };
                    k
                }
            };
            config[key] = match (key, value) {
                ("target_layers", Value::Array(a)) => json!(a
                    .iter()
                    .map(Value::as_u64)
                    .collect::<Option<Vec<_>>>()
                    .ok_or("invalid DFlash2 tap")?),
                ("target_feature", Value::Str(v)) => json!(v),
                ("attention.causal", Value::Bool(b)) => json!(b),
                (_, v) if v.as_u64().is_some() => json!(v.as_u64()),
                (_, v) if v.as_f64().is_some() => json!(v.as_f64()),
                _ => continue,
            };
        }
        writer.dflash(config, target)?;
    } else {
        writer.checkpoint(path, g.header.architecture())?;
    }
    if let Some(b) = budget {
        writer.start_budget(b)?;
    }
    for pass in 0..=usize::from(budget.is_some()) {
        for t in &g.header.tensors {
            let dims = t
                .shape
                .iter()
                .rev()
                .map(|&n| usize::try_from(n))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let bytes = g.tensor_data(t);
            let layer = t
                .name
                .strip_prefix("blk.")
                .and_then(|s| s.split('.').next()?.parse::<usize>().ok()?.checked_sub(1));
            // Capture is at the input to routed gate/up projections only.
            let h = calibration
                .as_ref()
                .and_then(|c| c.get(layer?))
                .filter(|_| {
                    t.name.ends_with("ffn_gate_exps.weight")
                        || t.name.ends_with("ffn_up_exps.weight")
                })
                .map(Vec::as_slice);
            let (groups, n, k) = match *dims.as_slice() {
                [e, n, k] if t.name.ends_with("_exps.weight") => (e, n, k),
                [n, k] => (1, n, k),
                _ => {
                    if gate.is_some() {
                        writer.original(&t.name)?;
                        continue;
                    }
                    let (dt, block, _) = t.ty.info().ok_or("unknown GGML type")?;
                    if block != 1 {
                        return Err("unsupported quantized tensor rank".into());
                    }
                    writer.tensor(&t.name, dt, dims, bytes, None)?;
                    continue;
                }
            };
            let rows = groups
                .checked_mul(n)
                .filter(|&r| r > 0)
                .ok_or("invalid GGUF shape")?;
            if !bytes.len().is_multiple_of(rows) || bytes.is_empty() {
                return Err("invalid matrix extent".into());
            }
            let stride = bytes.len() / rows;
            for (i, data) in bytes.chunks_exact(stride * n).enumerate() {
                let name = if groups == 1 {
                    t.name.clone()
                } else {
                    format!("{}.expert.{i}", t.name)
                };
                if gate.is_some()
                    && (!matches!(t.ty.0,0..=3|6..=8|10..=15|20|23|30)
                        || !n.is_multiple_of(16)
                        || !k.is_multiple_of(128)
                        || k > 131072)
                {
                    writer.original(&name)?;
                    continue;
                }
                match t.ty {
                    GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => {
                        writer.tensor(&name, t.ty.info().unwrap().0, vec![n, k], data, h)?
                    }
                    _ => {
                        writer.tensor_rows(&name, n, k, h, |i, decoded| {
                            let row = &data[i * stride..][..stride];
                            #[cfg(target_arch = "aarch64")]
                            if let Some(q) = model::desc::qtype(t.ty).filter(|q| q.row_major()) {
                                if !k.is_multiple_of(q.qk()) || q.row_bytes(k) != row.len() {
                                    return Err(std::io::Error::other("invalid quantized row"));
                                }
                                kernels_sys::dequantize_row(q, row, decoded);
                                return Ok(());
                            }
                            let values = oxe2::decode_row(t.ty.0, k, row)
                                .map_err(|e| std::io::Error::other(e.to_string()))?;
                            if values.len() != k {
                                return Err(std::io::Error::other("invalid decoded width"));
                            }
                            decoded.copy_from_slice(&values);
                            Ok(())
                        })?;
                    }
                }
                g.release_range(t, i * data.len(), data.len());
            }
        }
        if let Some(b) = budget.filter(|_| pass == 0) {
            writer.solve_rco(b)?;
        }
    }
    Ok(writer.finish()?)
}

#[test]
fn gguf_oxh_roundtrip() -> Result<()> {
    use model::testkit::GgufWriter;
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("fixture.gguf");
    let h = dir.path().join("H.oxh");
    let out = dir.path().join("packed");
    let mut g = GgufWriter {
        kv: vec![],
        n_kv: 0,
        tensors: vec![],
    };
    g.str("general.architecture", "minicpm5_moe");
    g.u32("minicpm5_moe.embedding_length", 2048);
    g.tensor(
        "blk.1.ffn_up_exps.weight",
        &[2048, 16, 2],
        GgmlType::Q4_K,
        73,
    );
    g.tensor("token_embd.weight", &[2048, 16], GgmlType::BF16, 91);
    g.write(&path);
    let sha = format!("{:x}", Sha256::digest(std::fs::read(&path)?));
    let mut side = format!("OXH1{sha}").into_bytes();
    for _ in 0..27 {
        side.extend(2048u32.to_le_bytes());
        side.extend(1f32.to_le_bytes().repeat(2048));
        side.extend((0..2048).flat_map(|i| ((i as f32).sin()).to_le_bytes()));
        side.extend(1f32.to_le_bytes().repeat(160));
    }
    std::fs::write(&h, &side)?;
    let link = dir.path().join("linked.oxh");
    std::os::unix::fs::symlink(&h, &link)?;
    assert!(pack(&path, Some(&link), &out, None).is_err());
    pack(&path, Some(&h), &out, None)?;
    let f = fitq::container_v2::Folder::open(&out)?;
    let name = "token_embd.weight";
    assert_eq!(
        f.load(f.shard_for(name).unwrap())?
            .part(name, "data")
            .unwrap(),
        g.tensors[1].3
    );
    for i in 0..2 {
        assert!(f
            .shard_for(&format!("blk.1.ffn_up_exps.weight.expert.{i}"))
            .is_some());
    }
    side[4] ^= 1;
    std::fs::write(&h, &side)?;
    assert!(pack(&path, Some(&h), &dir.path().join("wrong"), None).is_err());
    Ok(())
}

#[test]
fn gguf_overlay_roundtrip() -> Result<()> {
    use server::fitq_sidecar::discover;
    let d = tempfile::tempdir()?;
    let path = d.path().join("fixture.gguf");
    let out = path.with_extension("fitq2");
    let mut g = model::testkit::GgufWriter {
        kv: vec![],
        n_kv: 0,
        tensors: vec![],
    };
    g.str("general.architecture", "minicpm5_moe");
    for layer in 0..2 {
        g.tensor(
            &format!("blk.{layer}.ffn_up.weight"),
            &[256, 16],
            GgmlType::Q4_K,
            layer + 41,
        );
    }
    g.write(&path);
    assert!(discover(&path, "auto")?.is_none());
    assert!(discover(&path, "on").is_err());
    assert!(pack(&path, None, &out, Some(f64::NAN)).is_err());
    assert!(!out.exists());
    pack(&path, None, &out, Some(-100.))?;
    assert!(discover(&path, "off")?.is_none());
    let folder = discover(&path, "on")?.unwrap();
    for layer in 0..2 {
        let name = format!("blk.{layer}.ffn_up.weight");
        let row = &folder.manifest()["meta"]["quality"][&name];
        assert_eq!(row["source"], "fq3p5");
        assert!(row["kl"].as_f64().unwrap() >= 0.);
        let p = folder
            .mapped(folder.shard_for(&name).unwrap())
            .unwrap()
            .projection(&name)?;
        assert_eq!((p.plan.n, p.plan.k), (16, 256));
    }
    drop(folder);
    let other = d.path().join("other.gguf");
    std::fs::write(&other, b"GGUF")?;
    let original = other.with_extension("fitq2");
    pack(&path, None, &original, Some(1000.))?;
    assert!(discover(&other, "auto").is_err());
    std::fs::copy(&path, &other)?;
    let fallback = discover(&other, "auto")?.unwrap();
    assert_eq!(
        fallback.manifest()["meta"]["quality"]["blk.0.ffn_up.weight"]["source"],
        "gguf"
    );
    assert!(fallback.plan("blk.0.ffn_up.weight").is_none());
    let shard = out.join("model-000000.safetensors");
    let mut data = std::fs::read(&shard)?;
    *data.last_mut().unwrap() ^= 1;
    std::fs::write(shard, data)?;
    assert!(discover(&path, "auto").is_err());
    std::fs::write(out.join("fitq_manifest.json"), b"{")?;
    assert!(discover(&path, "on").is_err());
    Ok(())
}

#[cfg(all(test, target_arch = "aarch64"))]
#[test]
fn gguf_overlay_engine() -> Result<()> {
    use server::{
        engine::{Engine, FastConfig, FastMode},
        oxe_engine::OxeEngine,
    };
    let d = tempfile::tempdir()?;
    let path = d.path().join("dense.gguf");
    model::testkit::mini_dense_model(&path);
    pack(&path, None, &path.with_extension("fitq2"), Some(-100.))?;
    let folder = server::fitq_sidecar::discover(&path, "on")?.unwrap();
    assert!(folder.plan("blk.0.ffn_up.weight").is_some());
    let cpus = sched::online_allowed_cpus();
    let mut engine = OxeEngine::open_cache(
        &path,
        None,
        &cpus[..1],
        None,
        16,
        256,
        0,
        Some(d.path().join("cache")),
    )?;
    let run = |engine: &mut OxeEngine, mode| -> Result<Vec<u32>> {
        engine.set_fast_mode(FastMode::Strict);
        engine.reset();
        engine.prefill(&[1, 2, 3])?;
        engine.set_fast_mode(mode);
        let logits = engine.decode(4)?;
        assert!(logits.iter().all(|x| x.is_finite()));
        Ok(logits.iter().map(|v| v.to_bits()).collect())
    };
    let strict = run(&mut engine, FastMode::Strict)?;
    engine.attach_fitq2(folder)?;
    let fast = FastMode::NearLossless(FastConfig::default_near_lossless());
    let output = run(&mut engine, fast)?;
    assert_ne!(strict, output);
    assert_eq!(output, run(&mut engine, fast)?);
    assert_eq!(strict, run(&mut engine, FastMode::Strict)?);
    assert_eq!(fitq::counters::scalar_fallbacks(), 0);
    Ok(())
}

#[test]
#[ignore = "large GGUF streaming qualification"]
fn wide_gguf_rotated_across_old_limit() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let source = tmp.path().join("large.gguf");
    let output = source.with_extension("fitq2");
    let mut g = model::testkit::GgufWriter {
        kv: vec![],
        n_kv: 0,
        tensors: vec![],
    };
    g.str("general.architecture", "qwen4_moe");
    let (k, n) = (2048, 32896);
    g.tensor("output.weight", &[k, n], GgmlType::Q4_K, 317);
    g.write(&source);
    drop(g);
    pack_budget(&source, None, &output, Some(-100.), None, true, 4)?;
    let f = fitq::container_v2::Folder::open_with_options(&output, Default::default())?;
    let name = "output.weight";
    let matrix = f
        .mapped(f.shard_for(name).unwrap())
        .unwrap()
        .projection(name)?;
    assert_eq!(matrix.out_signs.unwrap().len(), n as usize / 8);
    assert_eq!((matrix.plan.k, matrix.plan.n), (k as usize, n as usize));
    assert_eq!(matrix.weights.len(), matrix.plan.bytes()?);
    Ok(())
}

#[test]
fn qwen4_35b_gguf_rejects_incompatible_profiles_before_packing() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("model.gguf");
    let mut g = model::testkit::GgufWriter {
        kv: vec![],
        n_kv: 0,
        tensors: vec![],
    };
    g.str("general.architecture", "qwen4exp");
    g.u32("qwen4exp.embedding_length", 2048);
    g.tensor("output.weight", &[128, 16], GgmlType::BF16, 8);
    g.write(&path);
    let out = tmp.path().join("packed");
    let err = pack_budget(
        &path,
        None,
        &out,
        None,
        Some(fitq::rco::Budget::Mixed(3.5)),
        true,
        4,
    )
    .unwrap_err();
    assert!(err.to_string().contains("resident-32g"));
    assert!(!out.exists());
    Ok(())
}

#[test]
fn gguf_mixed_targets() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("experts.gguf");
    let mut g = model::testkit::GgufWriter {
        kv: vec![],
        n_kv: 0,
        tensors: vec![],
    };
    g.str("general.architecture", "qwen4_moe");
    g.tensor(
        "blk.0.ffn_up_exps.weight",
        &[128, 16, 3],
        GgmlType::BF16,
        27,
    );
    g.tensor("blk.0.attn_norm.weight", &[16], GgmlType::BF16, 8);
    g.write(&path);
    for (flag, value, scope) in [
        ("--target-bpw", "3.0", "all"),
        ("--target-bpw", "4.5", "all"),
        ("--profile", "resident-32g-3", "routed"),
        ("--profile", "resident-32g-3.5", "routed"),
        ("--profile", "resident-32g-3.75", "routed"),
    ] {
        let out = tmp.path().join(value);
        run(&[
            path.to_str().unwrap().into(),
            flag.into(),
            value.into(),
            "--out".into(),
            out.to_str().unwrap().into(),
        ])?;
        let folder = fitq::container_v2::Folder::open(&out)?;
        let rco = &folder.manifest()["meta"]["rco"];
        assert_eq!(rco["scope"], scope);
        assert_eq!(rco["fixed_bytes"], if scope == "all" { 0 } else { 32 });
        let mut routed = folder.tensor_bytes("fitq_signs.128")?;
        for i in 0..3 {
            let name = format!("blk.0.ffn_up_exps.weight.expert.{i}");
            assert!(folder.plan(&name).is_some());
            routed += folder.tensor_bytes(&name)?;
        }
        assert_eq!(rco["payload_bytes"], routed + 32);
        assert!(rco["budgeted_bytes"].as_u64().unwrap() <= rco["limit_bytes"].as_u64().unwrap());
    }
    // Named calibration is independent of the MiniCPM5 OXH1 reader.
    let hessian = tmp.path().join("experts.safetensors");
    let header = serde_json::to_vec(&serde_json::json!({
        "blk.0.ffn_up_exps.weight.expert.1":{"shape":[128],"dtype":"F32","data_offsets":[0,512]}
    }))?;
    std::fs::write(
        &hessian,
        [
            &(header.len() as u64).to_le_bytes()[..],
            &header,
            &1f32.to_le_bytes().repeat(128),
        ]
        .concat(),
    )?;
    let out = tmp.path().join("calibrated");
    pack_budget(
        &path,
        Some(&hessian),
        &out,
        None,
        Some(fitq::rco::Budget::Resident(3.75)),
        true,
        8,
    )?;
    let f = fitq::container_v2::Folder::open(&out)?;
    for i in 0..3 {
        let name = format!("blk.0.ffn_up_exps.weight.expert.{i}");
        assert_eq!(
            f.manifest()["meta"]["rco"]["tensors"][&name]["calibrated"],
            i == 1
        );
        assert_eq!(f.manifest()["tensors"][&name]["effort"], "8");
    }
    for bad in [
        "--target-bpw NaN",
        "--target-bpw 2.99",
        "--target-bpw 4.51",
        "--beam-width 0",
        "--beam-width 17",
        "--beam-width 8 --beam-width 4",
        "--target-bpw 3 --profile fast",
        "--profile resident-32g-3 --sqnr-db 12",
    ] {
        let args = format!("model --out dir {bad}")
            .split_whitespace()
            .map(str::to_string)
            .collect::<Vec<_>>();
        let err = run(&args).unwrap_err();
        assert!(err
            .downcast_ref::<std::io::Error>()
            .is_none_or(|e| e.kind() != std::io::ErrorKind::NotFound));
    }
    Ok(())
}

#[test]
fn hf_index_beam_and_bf16_mtp() -> Result<()> {
    use serde_json::json;
    use std::fs;
    let temp = tempfile::tempdir()?;
    let dir = temp.path();
    let index = dir.join("model.safetensors.index.json");
    let gate = "model.language_model.layers.0.mlp.experts.gate_up_proj";
    let mtp = "mtp.fc_embedding.weight";
    let key = "mtp.layers.0.self_attn.k_proj.weight";
    let query = "mtp.layers.0.self_attn.q_proj.weight";
    let router = "mtp.layers.0.mlp.gate.weight";
    let table = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
    let write =
        |path: &Path, header: serde_json::Value, data: &[u8], prefix: &[u8]| -> Result<()> {
            let raw = serde_json::to_vec(&header)?;
            fs::write(
                path,
                [prefix, &(raw.len() as u64).to_le_bytes(), &raw, data].concat(),
            )?;
            Ok(())
        };
    fs::write(
        &index,
        serde_json::to_vec(&json!({"weight_map":{
            (gate):"a.safetensors",(mtp):"b.safetensors",(router):"b.safetensors",(table):"b.safetensors",
            (key):"b.safetensors",(query):"b.safetensors"
        }}))?,
    )?;
    let data: Vec<_> = (0..65792)
        .flat_map(|i| half::bf16::from_f32((i as f32 * 0.71).sin()).to_le_bytes())
        .collect();
    write(
        &dir.join("a.safetensors"),
        json!({
            (gate):{"dtype":"BF16","shape":[1,256,128],"data_offsets":[0,65536]}
        }),
        &data[..65536],
        &[],
    )?;
    write(
        &dir.join("b.safetensors"),
        json!({
            (mtp):{"dtype":"BF16","shape":[128,128],"data_offsets":[0,32768]},
            (router):{"dtype":"BF16","shape":[128,128],"data_offsets":[32768,65536]},
            (table):{"dtype":"BF16","shape":[2,128],"data_offsets":[65536,66048]},
            (key):{"dtype":"BF16","shape":[128,128],"data_offsets":[66048,98816]},
            (query):{"dtype":"BF16","shape":[128,128],"data_offsets":[98816,131584]}
        }),
        &data,
        &[],
    )?;
    let h = dir.join("h.oxh");
    write(
        &h,
        json!({(gate):{"dtype":"F32","shape":[128],"data_offsets":[0,512]}}),
        &1f32.to_le_bytes().repeat(128),
        b"OXH2",
    )?;
    for (path, width) in [(dir, 8), (index.as_path(), 16)] {
        let out = dir.join(format!("packed-{width}"));
        run(&[
            path.to_str().unwrap().into(),
            "--profile".into(),
            "resident-32g-3.75".into(),
            "--out".into(),
            out.to_str().unwrap().into(),
            "--output-rotation".into(),
            "--beam-width".into(),
            width.to_string(),
            "--hessian".into(),
            h.to_str().unwrap().into(),
        ])?;
        let f = fitq::container_v2::Folder::open_with_options(&out, Default::default())?;
        let m = f.manifest();
        assert_eq!(m["meta"]["names"]["experts"], "mlp.experts");
        assert_eq!(m["meta"]["names"]["head"], "lm_head.weight");
        for name in [mtp, key, query, router, "L40.in.mtp.k128"] {
            assert_eq!(m["tensors"][name]["layer"], 40, "{name}");
        }
        assert_eq!(m["tensors"][key]["kind"], "exact");
        assert_eq!(m["tensors"][key]["dtype"], "BF16");
        assert_eq!(
            f.mapped(f.shard_for(key).unwrap())
                .unwrap()
                .part(key, "data")
                .unwrap(),
            &data[66048..98816]
        );
        assert_eq!(m["tensors"][query]["code"], "fq6");
        assert_eq!(m["tensors"][mtp]["code"], "fq6");
        assert_eq!(m["tensors"][mtp]["effort"], width.to_string());
        assert_eq!(m["tensors"][mtp]["sign_in"], "L40.in.mtp.k128");
        assert_eq!(m["tensors"][router]["dtype"], "BF16");
        assert_eq!(
            f.mapped(f.shard_for(table).unwrap())
                .unwrap()
                .part(table, "data")
                .unwrap(),
            &data[65536..66048]
        );
        for proj in ["gate", "up"] {
            let name = format!("model.language_model.layers.0.mlp.experts.0.{proj}_proj.weight");
            assert_eq!(m["tensors"][&name]["code"], "fq3p5");
            assert_eq!(m["tensors"][&name]["rot_out"], 128);
            assert_eq!(m["meta"]["rco"]["tensors"][&name]["calibrated"], true);
        }
    }
    Ok(())
}
