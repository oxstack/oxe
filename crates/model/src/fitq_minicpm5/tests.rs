use super::*;
#[cfg(target_arch = "aarch64")]
mod aarch64 {
    use super::*;
    use serde_json::{json, Value};
    use sha2::{Digest, Sha256};
    use std::{collections::BTreeMap, fs, time::Duration};
    const MINI: Geometry = Geometry {
        hidden: 128,
        heads: 2,
        kv: 1,
        layers: 2,
        experts: 4,
        top: 2,
        ff: 128,
        dense: 128,
        vocab: 128,
    };
    fn canon(v: &Value) -> String {
        match v {
            Value::Object(m) => {
                let mut sorted: Vec<_> = m.iter().collect();
                sorted.sort_by(|(a, _), (b, _)| a.cmp(b));
                let inner: Vec<_> = sorted
                    .into_iter()
                    .map(|(k, x)| format!("{}:{}", serde_json::to_string(k).unwrap(), canon(x)))
                    .collect();
                format!("{{{}}}", inner.join(","))
            }
            Value::Array(a) => {
                let inner: Vec<_> = a.iter().map(canon).collect();
                format!("[{}]", inner.join(","))
            }
            _ => v.to_string(),
        }
    }
    fn sha(b: &[u8]) -> String {
        format!("{:x}", Sha256::digest(b))
    }
    struct Part {
        dtype: &'static str,
        shape: Vec<usize>,
        data: Vec<u8>,
    }
    struct Writer {
        v2: bool,
        records: BTreeMap<String, (Value, BTreeMap<&'static str, Part>)>,
        seed: u32,
    }
    impl Writer {
        fn bytes(&mut self, n: usize) -> Vec<u8> {
            (0..n)
                .map(|_| {
                    self.seed = self.seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (self.seed >> 24) as u8
                })
                .collect()
        }
        fn exact(&mut self, name: &str, shape: Vec<usize>, random: bool) {
            let data = self
                .bytes(shape.iter().product())
                .into_iter()
                .flat_map(|b| {
                    if random {
                        ((b as f32 - 128.) / 512.).to_le_bytes()
                    } else {
                        1f32.to_le_bytes()
                    }
                })
                .collect();
            let record = json!({"kind":"exact","shape":shape,"dtype":"F32"});
            self.records.insert(
                name.into(),
                (
                    record,
                    BTreeMap::from([(
                        "data",
                        Part {
                            dtype: "F32",
                            shape,
                            data,
                        },
                    )]),
                ),
            );
        }
        fn matrix(&mut self, name: String, n: usize, k: usize, rate: usize) {
            let id = if self.v2 {
                [CodeId::Fq2p5, CodeId::Fq3p5, CodeId::Fq6]
            } else {
                [CodeId::T2p5, CodeId::T3p5, CodeId::T6]
            }[rate % 3];
            let c = id.spec();
            let rotated = rate % 3 == 1;
            let mut r = json!({"kind":"packed","shape":[n,k],"code":id.name(),"effort":"1","rot_in":128,"rot_out":if rotated{128}else{1},"sign_in":format!("sign{k}")});
            if self.v2 {
                r["tile_order"] = json!("input_major");
            } else {
                r["L"] = json!(c.l);
                r["V"] = json!(4);
                r["kS"] = json!(c.b + 4 * c.fine);
                r["centre"] = json!(c.centre as f64);
                r["unit"] = json!(0.0625);
            }
            let mut parts = BTreeMap::new();
            if rotated {
                parts.insert(
                    "out_signs",
                    Part {
                        dtype: "U32",
                        shape: vec![n / 32],
                        data: self.bytes(n / 8),
                    },
                );
            }
            let (dtype, data) = if self.v2 {
                ("F32", 0.03125f32.to_le_bytes().repeat(n))
            } else {
                ("F16", 0x2800u16.to_le_bytes().repeat(n))
            };
            parts.insert(
                "s_row",
                Part {
                    dtype,
                    shape: vec![n],
                    data,
                },
            );
            let mut shape = vec![k / 16, n / 16, c.tile_bytes / 4];
            if !self.v2 {
                shape.swap(0, 1);
            }
            parts.insert(
                "streams",
                Part {
                    dtype: "U32",
                    shape,
                    data: self.bytes(n * k / 256 * c.tile_bytes),
                },
            );
            self.records.insert(name, (r, parts));
        }
        fn tensors(&mut self) {
            for k in [128, 256] {
                let bits = Part {
                    dtype: "U32",
                    shape: vec![k / 32],
                    data: self.bytes(k / 8),
                };
                self.records.insert(
                    format!("sign{k}"),
                    (
                        json!({"kind":"signs","shape":[k],"n":k,"block":128}),
                        BTreeMap::from([("bits", bits)]),
                    ),
                );
            }
            self.exact("model.embed_tokens.weight", vec![128, 128], true);
            self.exact("model.norm.weight", vec![128], false);
            self.matrix("lm_head.weight".into(), 128, 128, 2);
            for l in 0..2 {
                let p = format!("model.layers.{l}");
                for norm in ["input", "post_attention"] {
                    self.exact(&format!("{p}.{norm}_layernorm.weight"), vec![128], false);
                }
                for (i, (proj, n, k)) in [
                    ("q", 512, 128),
                    ("k", 128, 128),
                    ("v", 128, 128),
                    ("o", 128, 256),
                ]
                .into_iter()
                .enumerate()
                {
                    self.matrix(format!("{p}.self_attn.{proj}_proj.weight"), n, k, i);
                }
                let mlp = format!("{p}.mlp");
                let names = if l == 0 {
                    vec![mlp]
                } else {
                    self.exact(&format!("{mlp}.gate.weight"), vec![4, 128], true);
                    self.exact(
                        &format!("{mlp}.gate.e_score_correction_bias"),
                        vec![4],
                        true,
                    );
                    (0..4)
                        .map(|i| format!("{mlp}.experts.{i}"))
                        .chain([format!("{mlp}.shared_experts")])
                        .collect()
                };
                for (e, name) in names.iter().enumerate() {
                    for (i, proj) in ["gate", "up", "down"].iter().enumerate() {
                        self.matrix(format!("{name}.{proj}_proj.weight"), 128, 128, i + e);
                    }
                }
            }
        }
        fn write(mut self, path: &Path) {
            self.tensors();
            let v2 = self.v2;
            let snapshot = if v2 { "2.0" } else { "1.0" };
            let mut root = json!({"format":"FITQ","version":if v2{2}else{1},"tensors":{},"meta":{"snapshot":snapshot,"names":{"head":"lm_head","embedding":"model.embed_tokens","experts":"experts","layers":"model.layers"},"tensor_sha256":{}}});
            let mut header = json!({"__metadata__":{"format":"fitq","version":snapshot,"manifest":"fitq_manifest.json","tile_order":"input_major"}});
            let mut data = Vec::new();
            let mut identity = json!({});
            for (name, (mut r, parts)) in self.records {
                r["layer"] = json!(0);
                r["role"] = json!("core");
                let mut digest = Sha256::new();
                if v2 {
                    identity[&name] = r.clone();
                    r["shard"] = json!(0);
                }
                for (key, p) in parts {
                    let start = data.len().next_multiple_of(if v2 { 256 } else { 64 });
                    let end = start + p.data.len();
                    if v2 {
                        if start > data.len() {
                            header[format!("__fitq_pad_{start}")] = json!({"dtype":"U8","shape":[start-data.len()],"data_offsets":[data.len(),start]});
                        }
                        let id = format!("{name}.{key}");
                        r["parts"][key] = json!(id);
                        header[id] =
                            json!({"dtype":p.dtype,"shape":p.shape,"data_offsets":[start,end]});
                    } else {
                        r["parts"][key] = json!([start, p.data.len()]);
                    }
                    data.resize(start, 0);
                    digest.update(&p.data);
                    data.extend(p.data);
                }
                if !v2 {
                    identity[&name] = r.clone();
                }
                root["tensors"][&name] = r;
                root["meta"]["tensor_sha256"][name] = json!(format!("{:x}", digest.finalize()));
            }
            if v2 {
                let base = 65536usize;
                let end = (data.len() + 1).next_multiple_of(16384);
                header["__fitq_shard_pad"] =
                    json!({"dtype":"U8","shape":[end-data.len()],"data_offsets":[data.len(),end]});
                let mut file = ((base - 8) as u64).to_le_bytes().to_vec();
                file.extend(header.to_string().bytes());
                assert!(file.len() < base);
                file.resize(base, 32);
                file.extend(&data);
                file.resize(base + end, 0);
                root["tile_order"] = json!("input_major");
                root["meta"]["shards"] = json!([{"file":"mini.safetensors","bytes":file.len(),"data_offset":base,"sha256":sha(&file),"group":"core"}]);
                fs::write(path.join("mini.safetensors"), file).unwrap();
            }
            let id = json!({"tensors":identity,"tensor_sha256":root["meta"]["tensor_sha256"]});
            root["meta"]["weights_sha256"] = json!(sha(canon(&id).as_bytes()));
            root["meta"]["signature"] = json!("0".repeat(64));
            root["meta"]["signature"] = json!(sha(canon(&root).as_bytes()));
            let doc = canon(&root);
            if v2 {
                fs::write(path.join("fitq_manifest.json"), doc).unwrap();
            } else {
                let base = (16 + doc.len()).next_multiple_of(64);
                let mut file = b"FITQ\x01\0\0\0".to_vec();
                file.extend(((base - 16) as u64).to_le_bytes());
                file.extend(doc.bytes());
                file.resize(base, 32);
                file.extend(data);
                fs::write(path.join("mini.fitq"), file).unwrap();
            }
        }
    }
    fn equal(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "lane {i}: {x} vs {y}");
        }
    }
    fn exercise(v2: bool) -> Result<()> {
        let dir = std::env::temp_dir().join(format!("fitq-mini-{}-{v2}", std::process::id()));
        fs::create_dir(&dir)?;
        Writer {
            v2,
            records: BTreeMap::new(),
            seed: 321,
        }
        .write(&dir);
        let path = if v2 {
            dir.clone()
        } else {
            dir.join("mini.fitq")
        };
        let checkpoint = Checkpoint::open(&path, 1 << 25);
        fs::remove_dir_all(dir)?;
        let checkpoint = checkpoint?;
        assert!(checkpoint.bind(MODEL).is_err());
        let mut serial = Engine::bind(&checkpoint, MINI, 32, None)?;
        let tokens: Vec<_> = (0..17).map(|i| i * 7 % 128).collect();
        let mut expected = Vec::new();
        for &token in &tokens {
            expected.push(serial.decode(token)?);
        }
        assert_ne!(expected[0], expected[1]);
        let cpus = sched::online_allowed_cpus();
        let pool = sched::Pool::new(&cpus[..cpus.len().min(3)], Duration::ZERO)?;
        let mut engine = Engine::bind(&checkpoint, MINI, 32, Some(&pool))?;
        let mut groups = Groups::default();
        for e in &engine.w.experts[1..] {
            groups.add(&e.gate);
            groups.add(&e.up);
        }
        assert_eq!(groups.entries.len(), 1);
        let mut emu = oxn::emu::Emu::new(1 << 20, 1);
        if v2 {
            equal(
                &engine.prefill(&tokens[..16], &mut Prefill::Emulator(&mut emu))?,
                &expected[15],
            );
        } else {
            assert!(engine
                .prefill(&tokens, &mut Prefill::Emulator(&mut emu))
                .is_err());
            assert_eq!(engine.position(), 0);
        }
        engine.rewind(0, None)?;
        let batched = engine.forward(&tokens[..16], 0, &mut Prefill::Cpu)?;
        let logits = engine.w.head.apply(&norm(&batched, &engine.w.norm))?;
        for (row, target) in logits.as_chunks::<128>().0.iter().zip(&expected) {
            equal(row, target);
        }
        equal(&engine.prefill(&tokens, &mut Prefill::Cpu)?, &expected[16]);
        engine.rewind(16, Some(3))?;
        assert_eq!(engine.position(), 3);
        for i in 3..17 {
            equal(&engine.decode(tokens[i])?, &expected[i]);
        }
        for temperature in [0., 0.8] {
            engine.rewind(0, None)?;
            serial.rewind(0, None)?;
            let first = verify(&serial.decode(7)?, temperature, Proposal::None, || 0.41)?.token;
            let second =
                verify(&serial.decode(first)?, temperature, Proposal::None, || 0.41)?.token;
            let drafts = [
                Proposal::Point { token: first },
                Proposal::Point {
                    token: (second + 1) % 128,
                },
                Proposal::Point { token: 3 },
            ];
            assert_eq!(
                engine.verify_burst(7, &drafts, temperature, || 0.41)?,
                [first, second]
            );
            assert_eq!(engine.position(), 2);
            equal(&engine.decode(second)?, &serial.decode(second)?);
        }
        assert!(engine.decode(128).is_err());
        assert_eq!(engine.position(), 3);
        assert_eq!(fitq::counters::scalar_fallbacks(), 0);
        Ok(())
    }
    #[test]
    fn native_v1() -> Result<()> {
        exercise(false)
    }
    #[test]
    fn native_v2() -> Result<()> {
        exercise(true)
    }
    #[test]
    fn emulator_doubled_integers() -> Result<()> {
        use fitq::descriptor::{MatrixPlan, TileOrder};
        let mut emu = oxn::emu::Emu::new(1 << 20, 1);
        let mut writer = Writer {
            v2: true,
            records: BTreeMap::new(),
            seed: 987,
        };
        let x: Vec<_> = writer
            .bytes(BATCH * 128)
            .iter()
            .map(|&v| v as f32 - 128.)
            .collect();
        let mut a = ActivationCache::default();
        let mut blocks = a
            .prepare(
                ActivationKey {
                    activation_id: 1,
                    dim: 128,
                    sign_group_id: 0,
                    rot: 128,
                    block_size: 128,
                },
                &x,
                &[0x96; 16],
            )?
            .to_vec();
        // With alpha=2, unit=row=1 and a single K128 block, every doubled
        // integer is exactly representable and observable through the public API.
        for b in &mut blocks {
            b.scale = 2.;
        }
        for code in [
            CodeId::Fq2,
            CodeId::Fq2p5,
            CodeId::Fq3,
            CodeId::Fq3p5,
            CodeId::Fq4,
            CodeId::Fq6,
            CodeId::Plain8,
        ] {
            let plan = MatrixPlan {
                code,
                order: TileOrder::InputMajor,
                n: 128,
                k: 128,
                unit: 1.,
            };
            let w = writer.bytes(plan.bytes()?);
            let m = Matrix {
                plan,
                weights: &w,
                scales: std::borrow::Cow::Borrowed(&[1.; 128]),
                signs: &[0x96; 16],
                out_signs: None,
            };
            let expected = m.cpu(&blocks)?;
            assert!(expected.iter().all(|x| x.fract() == 0.));
            equal(
                &expected,
                &Prefill::Emulator(&mut emu).project(&m, &blocks)?,
            );
        }
        assert_eq!(fitq::counters::scalar_fallbacks(), 0);
        Ok(())
    }
}

#[test]
fn admission() -> Result<()> {
    let b = Minicpm5FitqBudget::three_bpw(8192)?;
    assert!(((11 << 29)..=(13 << 29)).contains(&b.resident));
    assert_eq!(b.kv, 448 << 20);
    for gb in [16, 32] {
        b.admit(gb << 30)?;
    }
    assert!(b.admit(4 << 30).is_err());
    assert!(Minicpm5FitqBudget::new(u64::MAX, 1).is_err());
    Ok(())
}
#[test]
fn strict_drafts() -> Result<()> {
    let l = [1., 2., 3.];
    let point = Proposal::Point { token: 0 };
    assert_eq!(
        verify(&l, 0., point, || panic!())?,
        Decision {
            token: 2,
            accepted: false
        }
    );
    for i in 0..1000 {
        let draw = || i as f64 / 1000.;
        assert_eq!(
            verify(&l, 1., point, draw)?.token,
            verify(&l, 1., Proposal::None, draw)?.token
        );
    }
    let q = Proposal::Dense {
        token: 0,
        probs: &[0.9, 0.1, 0.],
    };
    let d = verify(&l, 1., q, || 0.95)?;
    assert!(!d.accepted);
    assert_eq!(d.token, 2);
    Ok(())
}
