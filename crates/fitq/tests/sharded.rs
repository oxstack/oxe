// SPDX-License-Identifier: MIT
use fitq::{
    code::CodeId,
    container_v2::Folder,
    pack::{encode, pack_with_beam},
    rco::{divergence, Budget},
    reference, rotation, Result,
};
use serde_json::{json, Value};
use std::{fs, path::Path};

const INDEX: &str = "model.safetensors.index.json";
const BASE: &str = "model.language_model.layers.0.mlp.experts";
const TABLE: &str =
    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
const VISUAL: &str = "model.visual.merger.norm.weight";

#[derive(Default)]
struct Shard {
    header: Value,
    data: Vec<u8>,
}
impl Shard {
    fn add(&mut self, name: &str, dt: &str, dims: &[usize], data: &[u8]) {
        let start = self.data.len();
        self.data.extend(data);
        self.header[name] = json!({"dtype":dt,"shape":dims,"data_offsets":[start,self.data.len()]});
    }
    fn write(&self, path: &Path, prefix: &[u8]) -> Result<()> {
        let mut header = serde_json::to_vec(&self.header)?;
        header.resize(header.len().next_multiple_of(8), b' ');
        fs::write(
            path,
            [
                prefix,
                &(header.len() as u64).to_le_bytes(),
                &header,
                &self.data,
            ]
            .concat(),
        )
    }
    fn shard(&self, dir: &Path, file: &str, map: &mut Value) -> Result<()> {
        for name in self.header.as_object().unwrap().keys() {
            map[name] = json!(file);
        }
        self.write(&dir.join(file), &[])
    }
}

fn draw(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    *seed as i32 as f32 / 2147483648.
}

fn decode(
    code: CodeId,
    scales: &[f32],
    streams: &[u8],
    k: usize,
    signs: Option<&[u8]>,
) -> Result<Vec<f64>> {
    let n = scales.len();
    let mut w = vec![0.; n * k];
    for (t, tile) in streams.chunks_exact(code.spec().tile_bytes).enumerate() {
        for (i, q) in reference::decode(code, tile, 256)?.into_iter().enumerate() {
            let row = t % (n / 16) * 16 + i / 16;
            let col = t / (n / 16) * 16 + i % 16;
            w[row * k + col] = reference::weight(code, q, code.spec().unit, scales[row]) as f64;
        }
    }
    rotation::unrotate(
        &mut w,
        k,
        (128, &vec![0; k / 8]),
        signs.map_or((1, &[][..]), |s| (128, s)),
    )?;
    Ok(w)
}

#[derive(Default)]
struct Probes {
    signal: f64,
    error: f64,
    kl: f64,
}
impl Probes {
    fn add(&mut self, a: &[f64], b: &[f64], x: &[f64]) {
        for (a, b) in a
            .chunks_exact(128 * x.len())
            .zip(b.chunks_exact(128 * x.len()))
        {
            let project = |matrix: &[f64]| -> [f64; 128] {
                std::array::from_fn(|i| {
                    matrix[i * x.len()..][..x.len()]
                        .iter()
                        .zip(x)
                        .map(|(w, x)| w * x)
                        .sum()
                })
            };
            let (u, v) = (project(a), project(b));
            self.kl += divergence(u, v);
            for (u, v) in u.into_iter().zip(v) {
                self.signal += u * u;
                self.error += (u - v).powi(2);
            }
        }
    }
    fn db(&self) -> f64 {
        10. * (self.signal / self.error).log10()
    }
}

#[test]
fn global_oxh2_fused_experts_and_held_out_projections() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let mut seed = 587;
    let mut index = Value::Null;
    let mut h = Shard::default();
    let mut originals = Vec::new();
    let mut total = 0;
    for (part, (file, projections, n, k)) in [
        ("gate_up_proj", vec!["gate_proj", "up_proj"], 128, 256),
        ("down_proj", vec!["down_proj"], 256, 128),
    ]
    .into_iter()
    .enumerate()
    {
        let mut shard = Shard::default();
        let mut fused = Vec::new();
        for e in 0..3 {
            for proj in &projections {
                let name = format!("{BASE}.{e}.{proj}.weight");
                let values: Vec<_> = (0..n * k)
                    .map(|_| half::bf16::from_f32(draw(&mut seed) * 0.08))
                    .collect();
                fused.extend(values.iter().flat_map(|x| x.to_le_bytes()));
                // A late shard has the most sensitive expert. The global
                // budget has room for exactly one 3.5 -> 4 promotion.
                let scale = if e == 2 && part == 1 { 1000. } else { 1. };
                let diag: Vec<_> = (0..k)
                    .flat_map(|i| (scale * (1. + (i % 4) as f32 / 8.)).to_le_bytes())
                    .collect();
                h.add(&name, "F32", &[k], &diag);
                originals.push((
                    name,
                    k,
                    values.into_iter().map(|v| v.to_f32()).collect::<Vec<_>>(),
                ));
            }
        }
        shard.add(
            &format!("{BASE}.{file}"),
            "BF16",
            &[3, n * projections.len(), k],
            &fused,
        );
        if part == 0 {
            shard.add(VISUAL, "BF16", &[64], &[23; 128]);
            shard.add(TABLE, "F8_E4M3", &[2, 128], &[45; 256]);
        } else {
            shard.add("mtp.fc_hidden.weight", "BF16", &[128, 128], &fused[..32768]);
            shard.add(
                "model.language_model.layers.0.mlp.gate.weight",
                "BF16",
                &[3, 256],
                &[19; 1536],
            );
        }
        total += shard.data.len();
        shard.shard(dir, &format!("model-{part}.safetensors"), &mut index)?;
    }
    let files = [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "tiktoken.model",
        "chat_template.jinja",
        "generation_config.json",
    ];
    for file in files {
        fs::write(
            dir.join(file),
            if file == "config.json" {
                r#"{"model_type":"qwen4_moe","text_config":{"hidden_size":2048}}"#
            } else {
                file
            },
        )?;
    }
    fs::write(
        dir.join(INDEX),
        serde_json::to_vec(&json!({"metadata":{"total_size":total as f64},"weight_map":index}))?,
    )?;
    let calib = dir.join("H.oxh");
    h.write(&calib, b"OXH2")?;
    let out = dir.join("packed");
    pack_with_beam(
        dir,
        Some(&calib),
        &out,
        Some(Budget::Resident(3.75)),
        true,
        4,
    )?;
    let f = Folder::open_with_options(&out, Default::default())?;
    let m = f.manifest();
    let audit = &m["meta"]["rco"];
    assert_eq!(audit["budgeted_weights"], 9 * 128 * 256);
    assert_eq!(audit["limit_bytes"], 138240);
    assert_eq!(
        audit["budgeted_bytes"],
        9 * 128 * 256 * 7 / 16 + 3 * 512 * 33 / 8 + 48 + 2048
    );
    assert!(audit["budgeted_bpw"].as_f64().unwrap() <= 3.75);
    assert!(f.shard_for(VISUAL).is_none());
    assert_eq!(m["tensors"]["mtp.fc_hidden.weight"]["dtype"], "BF16");
    assert_eq!(
        m["tensors"]["model.language_model.layers.0.mlp.gate.weight"]["dtype"],
        "BF16"
    );
    let table = f.shard_for(TABLE).unwrap();
    assert_eq!(m["meta"]["shards"][table]["group"], "tables");
    assert_eq!(
        f.mapped(table).unwrap().part(TABLE, "data").unwrap(),
        [45; 256]
    );
    for file in files {
        assert_eq!(fs::read(dir.join(file))?, fs::read(out.join(file))?);
    }
    let schema: Value = serde_json::from_str(include_str!(
        "../../qwen4exp/src/fitq_engine/schema_35b.json"
    ))?;
    let mut uniform = Probes::default();
    let mut mixed = Probes::default();
    for (name, k, values) in originals {
        let row = &m["tensors"][&name];
        let proj = name
            .strip_prefix(BASE)
            .unwrap()
            .trim_start_matches('.')
            .split_once('.')
            .unwrap()
            .1;
        let template = format!("model.language_model.layers.@.mlp.experts.#.{proj}");
        assert_eq!(schema[&template][0], "expert");
        assert_eq!(row["role"], schema[&template][0]);
        assert_eq!(row["shape"], json!([values.len() / k, k]));
        assert_eq!(row["sign_in"], format!("L0.in.experts.k{k}"));
        assert_eq!(row["rot_out"], 128);
        assert_eq!(audit["tensors"][&name]["calibrated"], true);
        let p = f
            .mapped(f.shard_for(&name).unwrap())
            .unwrap()
            .projection(&name)?;
        assert_eq!(
            p.plan.code,
            if name.ends_with(".2.down_proj.weight") {
                CodeId::Fq4
            } else {
                CodeId::Fq3p5
            }
        );
        let q = decode(p.plan.code, p.scales, p.weights, k, p.out_signs)?;
        let baseline = encode(&values, k, CodeId::Fq3, None)?;
        let b = decode(baseline.code, &baseline.scales, &baseline.streams, k, None)?;
        let w: Vec<_> = values.into_iter().map(f64::from).collect();
        for _ in 0..32 {
            let x: Vec<_> = (0..k).map(|_| f64::from(draw(&mut seed))).collect();
            uniform.add(&w, &b, &x);
            mixed.add(&w, &q, &x);
        }
    }
    eprintln!(
        "Held out uniform {:.4} dB KL {:.8}, resident {:.4} dB KL {:.8}",
        uniform.db(),
        uniform.kl / 384.,
        mixed.db(),
        mixed.kl / 384.
    );
    assert!(mixed.db() > uniform.db() && mixed.kl < uniform.kl);
    Ok(())
}

#[test]
fn invalid_indices_and_calibration_never_publish() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let name = format!("{BASE}.gate_up_proj");
    let mut shard = Shard::default();
    shard.add(&name, "BF16", &[1, 32, 128], &[0; 8192]);
    let mut map = Value::Null;
    shard.shard(dir, "part.safetensors", &mut map)?;
    let out = dir.join("out");
    let index = dir.join(INDEX);
    let pack =
        |h: Option<&Path>| pack_with_beam(&index, h, &out, Some(Budget::Resident(3.75)), true, 4);
    for invalid in [
        json!({"weight_map":{(name.clone()):"../part.safetensors"}}),
        json!({"weight_map":{(name.clone()):"missing.safetensors"}}),
        json!({"weight_map":{"wrong":"part.safetensors"}}),
        json!({"weight_map":map,"metadata":{"total_size":8191}}),
        json!({"weight_map":{"extra":"part.safetensors",(name.clone()):"part.safetensors"}}),
    ] {
        fs::write(&index, serde_json::to_vec(&invalid)?)?;
        assert!(pack(None).is_err());
        assert!(!out.exists());
    }
    fs::write(&index, serde_json::to_vec(&json!({"weight_map":map}))?)?;
    let h = dir.join("h.safetensors");
    for (v, k) in [
        (0., 128),
        (1., 256),
        (-1., 128),
        (f32::NAN, 128),
        (f32::INFINITY, 128),
    ] {
        let mut d = Shard::default();
        d.add(&name, "F32", &[k], &v.to_le_bytes().repeat(k));
        d.write(&h, &[])?;
        assert!(pack(Some(&h)).is_err());
        assert!(!out.exists());
    }
    fs::write(&h, b"OXH2bad")?;
    assert!(pack(Some(&h)).is_err());
    shard.header[&name]["shape"] = json!([1, 1, 4096]);
    shard.write(&dir.join("part.safetensors"), &[])?;
    assert!(pack(None).is_err());
    shard.header[&name]["data_offsets"] = json!([0, usize::MAX]);
    shard.write(&dir.join("part.safetensors"), &[])?;
    assert!(pack(None).is_err());
    assert!(!out.exists());
    assert!(!fs::read_dir(dir)?
        .flatten()
        .any(|e| e.file_name().to_string_lossy().contains("fitq-stage")));
    Ok(())
}
