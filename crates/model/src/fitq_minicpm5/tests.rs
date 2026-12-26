use super::*;
#[cfg(target_arch = "aarch64")]
mod aarch64 {
    use super::*;
    use fitq::activation::{ActivationCache, ActivationKey};
    use std::alloc::{GlobalAlloc, Layout, System};
    thread_local! {static ALLOCATIONS:std::cell::Cell<usize>=const {std::cell::Cell::new(0)};}
    #[global_allocator]
    static PROBE: Probe = Probe;
    struct Probe;
    // SAFETY: preserve the system allocator's layout and pointer contract.
    unsafe impl GlobalAlloc for Probe {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            ALLOCATIONS.with(|n| n.set(n.get().wrapping_add(1)));
            unsafe { System.alloc(layout) }
        }
        unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
            unsafe { System.dealloc(p, layout) }
        }
    }

    #[test]
    fn dense_fitq_zero_alloc_reduction_order() {
        let x: Vec<f32> = (0..16 * 256)
            .map(|i| ((i * 13 + i / 31) % 113) as f32 - 55.)
            .collect();
        let packed = fitq::pack::encode(&x, 256, fitq::code::CodeId::Fq3p5, None).unwrap();
        let up = packed.projection();
        let mut scratch = fitq::activation::DenseScratch::new(256, 16).unwrap();
        let mut single = Vec::new();
        for row in x.as_chunks::<256>().0 {
            single.extend_from_slice(
                scratch
                    .project(&up, 0, 16, std::iter::once(row.as_slice()))
                    .unwrap(),
            );
        }
        for lanes in [1, 4, 8, 16] {
            let before = ALLOCATIONS.with(|n| n.get());
            let out = scratch
                .project(
                    &up,
                    0,
                    16,
                    x[..lanes * 256]
                        .as_chunks::<256>()
                        .0
                        .iter()
                        .map(|r| r.as_slice()),
                )
                .unwrap();
            assert_eq!(before, ALLOCATIONS.with(|n| n.get()));
            assert!(out
                .iter()
                .zip(&single)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }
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
        dense: 384, // Three independently rotated output blocks in the up projection.
        vocab: 128,
    };
    fn canon(v: &Value) -> String {
        match v {
            Value::Object(m) => {
                let mut sorted: Vec<_> = m.iter().collect();
                sorted.sort_by_key(|(a, _)| *a);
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
        fn tensors(&mut self, g: Geometry) {
            let d = g.hidden;
            let q = g.heads * HEAD;
            let kv = g.kv * HEAD;
            for k in [d, q, g.ff, g.dense] {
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
            self.exact("model.embed_tokens.weight", vec![g.vocab, d], true);
            self.exact("model.norm.weight", vec![d], false);
            self.matrix("lm_head.weight".into(), g.vocab, d, 2);
            for l in 0..2 {
                let p = format!("model.layers.{l}");
                for norm in ["input", "post_attention"] {
                    self.exact(&format!("{p}.{norm}_layernorm.weight"), vec![d], false);
                }
                for (i, (proj, n, k)) in [("q", 2 * q, d), ("k", kv, d), ("v", kv, d), ("o", d, q)]
                    .into_iter()
                    .enumerate()
                {
                    self.matrix(format!("{p}.self_attn.{proj}_proj.weight"), n, k, i);
                }
                let mlp = format!("{p}.mlp");
                let names = if l == 0 {
                    vec![mlp]
                } else {
                    self.exact(&format!("{mlp}.gate.weight"), vec![g.experts, d], true);
                    self.exact(
                        &format!("{mlp}.gate.e_score_correction_bias"),
                        vec![g.experts],
                        true,
                    );
                    (0..g.experts)
                        .map(|i| format!("{mlp}.experts.{i}"))
                        .chain([format!("{mlp}.shared_experts")])
                        .collect()
                };
                for (e, name) in names.iter().enumerate() {
                    for (i, proj) in ["gate", "up", "down"].iter().enumerate() {
                        let ff = if l == 0 { g.dense } else { g.ff };
                        let (n, k) = if i == 2 { (d, ff) } else { (ff, d) };
                        self.matrix(format!("{name}.{proj}_proj.weight"), n, k, i + e);
                    }
                }
            }
        }
        fn write(mut self, path: &Path, g: Geometry) {
            self.tensors(g);
            if self.v2 && g.hidden == MINI.hidden {
                self.exact("mtp.proj.weight", vec![g.hidden, 2 * g.hidden], true);
            }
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
    #[test]
    #[ignore = "release timing on seven available cores"]
    fn synthetic_decode() -> Result<()> {
        let g = Geometry {
            layers: 2,
            experts: 24,
            vocab: 8192,
            ..MODEL
        };
        let dir = std::env::temp_dir().join(format!("fitq-timing-{}", std::process::id()));
        fs::create_dir(&dir)?;
        Writer {
            v2: true,
            records: BTreeMap::new(),
            seed: 321,
        }
        .write(&dir, g);
        let checkpoint = Checkpoint::open(&dir, 1 << 30);
        fs::remove_dir_all(dir)?;
        let checkpoint = checkpoint?;
        let cpus = sched::online_allowed_cpus();
        let mut reference = None;
        for threads in [1, 7] {
            let pool = sched::Pool::new(&cpus[..threads], Duration::ZERO)?;
            let mut engine = Engine::bind(&checkpoint, g, 32, Some(&pool))?;
            let mut times = Vec::new();
            for _ in 0..6 {
                engine.rewind(0, None)?;
                let start = std::time::Instant::now();
                for i in 0..16 {
                    std::hint::black_box(engine.decode(i)?);
                }
                times.push(start.elapsed().as_secs_f64() * 1000. / 16.);
            }
            let row = engine.decode(16)?;
            assert_eq!(reference.get_or_insert_with(|| row.clone()), &row);
            times[1..].sort_by(f64::total_cmp);
            println!(
                "{threads} threads median {:.3} ms/token, scalar fallbacks {}",
                times[3],
                fitq::counters::scalar_fallbacks()
            );
            assert_eq!(fitq::counters::scalar_fallbacks(), 0);
        }
        Ok(())
    }

    #[cfg(feature = "npu-device")]
    #[test]
    #[ignore = "requires attended v73 hardware"]
    fn live_tile() -> Result<()> {
        let mut device = oxn::device::Device::open(1).map_err(Error::other)?;
        let tokens = [1u32; 64];

        let g = Geometry {
            layers: 2,
            experts: 24,
            vocab: 8192,
            ..MODEL
        };
        let dir = std::env::temp_dir().join(format!("fitq-live-{}", std::process::id()));
        fs::create_dir(&dir)?;
        Writer {
            v2: true,
            records: BTreeMap::new(),
            seed: 321,
        }
        .write(&dir, g);
        let checkpoint = Checkpoint::open(&dir, 1 << 30);
        fs::remove_dir_all(dir)?;
        let checkpoint = checkpoint?;
        let cpus = sched::online_allowed_cpus();
        let pool = sched::Pool::new(&cpus[..cpus.len().min(7)], Duration::ZERO)?;
        let mut engine = Engine::bind(&checkpoint, g, 64, Some(&pool))?;
        let mut run = || {
            engine.rewind(0, None)?;
            engine.prefill(&tokens, &mut Prefill::Device(&mut device))
        };

        let expected = run()?;
        let mut times = [0.; 5];
        for ms in &mut times {
            let start = std::time::Instant::now();
            let row = run()?;
            *ms = start.elapsed().as_secs_f64() * 1000.;
            assert_eq!(row, expected);
        }
        times.sort_by(f64::total_cmp);
        println!(
            "64 rows median {:.3} ms, scalar fallbacks {}",
            times[2],
            fitq::counters::scalar_fallbacks()
        );

        engine.rewind(0, None)?;
        let native = engine.prefill(&tokens, &mut Prefill::Cpu)?;
        assert!(native == expected);
        engine.rewind(0, None)?;
        engine.set_qfloat(true)?;
        // Give the mixed-rotation fixture one fully rotated shared expert.
        let e = engine.w.experts.last_mut().unwrap();
        e.gate.out_signs = Some(&[0; 64]);
        e.up.out_signs = Some(&[0; 64]);
        e.down.out_signs = Some(&[0; 256]);
        let row = engine.prefill(&tokens, &mut Prefill::Device(&mut device))?;
        assert!(row.iter().all(|x| x.is_finite()));
        assert_eq!(fitq::counters::scalar_fallbacks(), 0);
        Ok(())
    }
    fn exercise(v2: bool) -> Result<()> {
        let dir = std::env::temp_dir().join(format!("fitq-mini-{}-{v2}", std::process::id()));
        fs::create_dir(&dir)?;
        Writer {
            v2,
            records: BTreeMap::new(),
            seed: 321,
        }
        .write(&dir, MINI);
        let path = if v2 {
            dir.clone()
        } else {
            dir.join("mini.fitq")
        };
        assert!(Checkpoint::open(&path, 1).is_err());
        let checkpoint = Checkpoint::open(&path, 1 << 25);
        fs::remove_dir_all(dir)?;
        let checkpoint = checkpoint?;
        assert!(checkpoint.bind(MODEL).is_err());

        if v2 {
            for external in [false, true] {
                let mut engine = Engine::bind_mode(&checkpoint, MINI, 32, None, KvQuant::F32)?;
                let tmp = tempfile::tempdir()?;
                if external {
                    let dir = tmp.path().join("companion");
                    fitq::pack::draft_fixture(&dir, MINI.hidden, false, &"a".repeat(64))?;
                    engine.attach_dflash(fitq::dflash::DFlash2::open(&dir, 32, 1 << 30)?, 3)?;
                } else {
                    engine.enable_mtp(1 << 20)?;
                }
                engine.prefill(&[3, 6, 7], &mut Prefill::Cpu)?;
                let mut state = vec![];
                engine.transfer_state(fitq::state::Transfer::Save(&mut state), 3)?;
                let ids = engine.speculative(4, 3)?;
                engine.rewind(3, None)?;
                let mut id = 4;
                for &next in &ids {
                    assert_eq!(
                        next,
                        verify(&engine.decode(id)?, 0., Proposal::None, || unreachable!())?.token
                    );
                    id = next;
                }
                engine.transfer_state(fitq::state::Transfer::Load(&state), 3)?;
                assert_eq!(engine.speculative(4, 3)?, ids);
            }
        }
        for mode in [KvQuant::F32, KvQuant::Q8_0, KvQuant::Q4_0] {
            let mut engine = Engine::bind_mode(&checkpoint, MINI, 80, None, mode)?;
            let prompt = [3; 65];
            let last = engine.prefill(&prompt, &mut Prefill::Cpu)?;
            let mut state = vec![];
            engine.transfer_state(fitq::state::Transfer::Save(&mut state), prompt.len())?;
            assert_eq!(state.len(), engine.state_layout().bytes(prompt.len()));
            let next = engine.decode(4)?;
            engine.rewind(0, None)?;
            engine.decode(6)?;
            engine.transfer_state(fitq::state::Transfer::Load(&state), prompt.len())?;
            equal(&next, &engine.decode(4)?);
            assert!(engine.set_qfloat(true).is_err());
            engine.rewind(0, None)?;
            for &id in &prompt[..64] {
                engine.decode(id)?;
            }
            equal(&last, &engine.decode(3)?);
            if v2 {
                engine.rewind(0, None)?;
                engine.set_qfloat(true)?;
                assert_eq!(engine.prefill_identity(), (mode, true));
                let mut emu = oxn::emu::Emu::new(8 << 20, 1);
                let out = engine.prefill(&prompt, &mut Prefill::Emulator(&mut emu))?;
                assert!(out.iter().all(|x| x.is_finite()));
            }
        }
        let mut serial = Engine::bind(&checkpoint, MINI, 80, None)?;
        let tokens: Vec<_> = (0..17).map(|i| i * 7 % 128).collect();
        let mut expected = Vec::new();
        for &token in &tokens {
            expected.push(serial.decode(token)?);
        }
        assert_ne!(expected[0], expected[1]);
        let cpus = sched::online_allowed_cpus();
        let pool = sched::Pool::new(&cpus[..cpus.len().min(3)], Duration::ZERO)?;
        let mut engine = Engine::bind(&checkpoint, MINI, 80, Some(&pool))?;
        let input = [1.; MINI.hidden];
        let mut groups = Groups::default();
        for expert in &engine.w.experts[1..] {
            assert_eq!(groups.get(&expert.gate, &input)?, 0);
            assert_eq!(groups.get(&expert.up, &input)?, 0);
        }
        assert_eq!(groups.blocks.len(), 1);
        for (i, &token) in tokens.iter().enumerate() {
            equal(&engine.decode(token)?, &expected[i]);
        }
        engine.rewind(0, None)?;
        let mut emu = oxn::emu::Emu::new(1 << 20, 1);
        if v2 {
            let prompt: Vec<_> = tokens.iter().copied().cycle().take(65).collect();
            serial.rewind(0, None)?;
            let mut last = Vec::new();
            for &token in &prompt {
                serial.prefill_into(&[token], &mut Prefill::Cpu, &mut last)?;
            }
            equal(
                &engine.prefill(&prompt, &mut Prefill::Emulator(&mut emu))?,
                &last,
            );
            engine.rewind(0, None)?;
            equal(
                &engine.prefill(&tokens[..16], &mut Prefill::Emulator(&mut emu))?,
                &expected[15],
            );
        } else {
            assert!(engine
                .prefill(&[1; 64], &mut Prefill::Emulator(&mut emu))
                .is_err());
            assert_eq!(engine.position(), 0);
        }
        engine.rewind(0, None)?;
        engine.forward(&tokens[..16], 0, None)?;
        let mut logits = Vec::new();
        engine.head(false, &mut logits)?;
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
        if v2 {
            let mut reference = Engine::bind(&checkpoint, MINI, 132, None)?;
            let mut trajectory = vec![7];
            for i in 0..129 {
                let row = reference.decode(trajectory[i])?;
                trajectory.push(verify(&row, 0., Proposal::None, || unreachable!())?.token);
            }
            let mut wide = Engine::bind(&checkpoint, MINI, 132, None)?;
            let mut emu = oxn::emu::Emu::new(8 << 20, 1);
            let drafts: Vec<_> = trajectory[1..128]
                .iter()
                .map(|&token| Proposal::Point { token })
                .collect();
            assert_eq!(
                wide.verify_with_backend(
                    7,
                    &drafts,
                    0.,
                    || unreachable!(),
                    &mut Prefill::Emulator(&mut emu)
                )?,
                trajectory[1..129]
            );
            for width in [16, 32, 64, 104, 128] {
                for keep in [width, width - 1, width / 2] {
                    wide.rewind(0, None)?;
                    let mut draft: Vec<_> = trajectory[1..width]
                        .iter()
                        .map(|&token| Proposal::Point { token })
                        .collect();
                    if keep < width {
                        draft[keep - 1] = Proposal::Point {
                            token: trajectory[keep] ^ 1,
                        };
                    }
                    let result = wide.verify_burst(7, &draft, 0., || unreachable!())?;
                    assert_eq!(result, trajectory[1..=keep]);
                    assert_eq!(wide.position(), keep);
                    reference.rewind(0, None)?;
                    let want = reference.prefill(&trajectory[..=keep], &mut Prefill::Cpu)?;
                    equal(&wide.decode(trajectory[keep])?, &want);
                }
            }
        }
        let before = engine.kv.clone();
        let mut excessive = [0.; 128];
        excessive[0] = 1. + 5e-11;
        let invalid_dense = Proposal::Dense {
            token: 0,
            probs: &excessive,
        };
        let bad = Proposal::Sparse {
            token: 0,
            probs: &[(0, 1. + 5e-11)],
        };
        for temperature in [0., 0.8] {
            assert!(engine
                .verify_burst(7, &[invalid_dense], temperature, || panic!())
                .is_err());
            assert!(engine
                .verify_burst(
                    7,
                    &[Proposal::Point { token: 0 }, bad],
                    temperature,
                    || panic!()
                )
                .is_err());
        }
        assert!(engine.verify_burst(7, &[], f32::NAN, || panic!()).is_err());
        assert_eq!(engine.kv, before);
        assert!(engine.decode(128).is_err());
        assert_eq!(engine.position(), 3);
        let mut dense = [0.; 128];
        dense[3] = 1.;
        let sparse = [(3, 1.)];
        for draft in [
            Proposal::Dense {
                token: 3,
                probs: &dense,
            },
            Proposal::Sparse {
                token: 3,
                probs: &sparse,
            },
        ] {
            engine.rewind(0, None)?;
            let first = verify(&expected[0], 1., draft, || 0.).unwrap();
            assert!(first.accepted);
            let result = engine.verify_burst(0, &[draft], 1., || 0.)?;
            assert_eq!(result.len(), 2);
            assert_eq!(result[0], 3);
            assert_eq!(engine.position(), 2);
        }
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
            .bytes(CPU_TILE * 128)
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
            CodeId::T1p5,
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
            let mut expected = Vec::new();
            expected.resize(blocks.len() / (m.plan.k / 128) * 128, 0.);
            let mut tile = Vec::with_capacity(m.plan.k / 128 * CPU_TILE);
            let before = ALLOCATIONS.get();
            m.project(&blocks, 0, 128, &mut expected, &mut tile)?;
            assert_eq!(ALLOCATIONS.get(), before);
            #[cfg(target_arch = "aarch64")]
            assert_eq!(fitq::counters::scalar_fallbacks(), 0);
            let mut actual = Vec::new();
            let mut backend = Prefill::Emulator(&mut emu);
            let mut stage = npu::staging(&mut backend, MINI)?;
            npu::Buffers::default().project(&mut stage, &mut actual, &m, &blocks)?;
            if code != CodeId::T1p5 {
                assert!(expected.iter().all(|x| x.fract() == 0.));
            }
            equal(&expected, &actual);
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
    assert_eq!(Minicpm5FitqBudget::new(0, 524288)?.kv, 28u64 << 30);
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

#[test]
fn finite_large_norm() {
    let mut out = Vec::new();
    norm(&[1e20, -1e20], &[1., 1.], &mut out);
    assert_eq!(out, [1., -1.]);
}
#[test]
fn reject_excess_probability() {
    for t in [0., 1.] {
        for d in [
            Proposal::Dense {
                token: 0,
                probs: &[1. + 5e-11],
            },
            Proposal::Sparse {
                token: 0,
                probs: &[(0, 1. + 5e-11)],
            },
        ] {
            assert!(verify(&[0.], t, d, || panic!()).is_err());
        }
    }
}

#[test]
fn ordered_neon_arithmetic() {
    let x: [f32; 2048] = std::array::from_fn(|i| (i as f32 * 0.731).sin());
    let w: [f32; 2048] = std::array::from_fn(|i| (i as f32 * 0.243).cos());
    for n in [HEAD, 2048] {
        let expected = x[..n].iter().zip(&w).map(|(x, w)| x * w).sum::<f32>();
        assert_eq!(dot(&x[..n], &w[..n]).to_bits(), expected.to_bits());
    }
    let mut out = x;
    add_value(&mut out[..HEAD], &w[..HEAD], 0.271);
    for i in 0..HEAD {
        assert_eq!(out[i].to_bits(), (x[i] + w[i] * 0.271).to_bits());
    }
}
