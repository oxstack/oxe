// SPDX-License-Identifier: MIT
use gguf::{GgmlType, Gguf};
use sha2::{Digest, Sha256};
use std::{io::Read, path::Path};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[cfg(test)]
fn pack(path: &Path, hessian: Option<&Path>, out: &Path, gate: Option<f64>) -> Result<()> {
    pack_budget(path, hessian, out, gate, None, false)
}
pub fn pack_budget(
    path: &Path,
    hessian: Option<&Path>,
    out: &Path,
    gate: Option<f64>,
    budget: Option<fitq::rco::Budget>,
    output_rotation: bool,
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
    std::fs::File::open(path)?.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        if gate.is_some() {
            return Err("sidecars require GGUF".into());
        }
        return Ok(fitq::pack::pack_options(
            path,
            hessian,
            out,
            budget,
            output_rotation,
        )?);
    }
    let g = Gguf::open(path)?;
    let mut hasher = Sha256::new();
    std::io::copy(&mut std::io::BufReader::new(g.file()), &mut hasher)?;
    let digest = format!("{:x}", hasher.finalize());
    let calibration = hessian
        .map(|h| -> Result<_> {
            if g.header.architecture() != Some("minicpm5_moe") {
                return Err("OXH1 requires MiniCPM5".into());
            }

            Ok(model::engine::oxq2h_cpm5::fitq_curvature(h, &digest)?)
        })
        .transpose()?;
    let mut writer = fitq::pack::Writer::new(out)?;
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
    if budget.is_some() {
        writer.start_rco();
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
    pack_budget(&source, None, &output, Some(-100.), None, true)?;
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
