use gguf::{oxe2::Archive, Gguf};
use kernels_sys::{gemv, quantize_act, repack, QType};
use sha2::{Digest, Sha256};
use std::{fs, path::Path, process::Command};

fn string(out: &mut Vec<u8>, v: &str) {
    out.extend((v.len() as u64).to_le_bytes());
    out.extend(v.as_bytes());
}

fn fixture(arch: &str) -> Vec<u8> {
    let mut file = b"GGUF".to_vec();
    file.extend(3u32.to_le_bytes());
    file.extend(4u64.to_le_bytes());
    file.extend(2u64.to_le_bytes());
    string(&mut file, "general.architecture");
    file.extend(8u32.to_le_bytes());
    string(&mut file, arch);
    string(&mut file, &format!("{arch}.embedding_length"));
    file.extend(4u32.to_le_bytes());
    file.extend(512u32.to_le_bytes());
    let mut data = Vec::new();
    for (name, ty) in [
        ("blk.0.ffn_gate_exps.weight", 12u32),
        ("blk.0.ffn_up_exps.weight", 14),
        ("blk.0.ffn_down_exps.weight", 12),
        ("output.weight", 14),
    ] {
        let head = name == "output.weight";
        string(
            &mut file,
            if head && arch == "minicpm5_moe" {
                "token_embd.weight"
            } else {
                name
            },
        );
        file.extend(if head { 2u32 } else { 3 }.to_le_bytes());
        file.extend(512u64.to_le_bytes());
        file.extend(8u64.to_le_bytes());
        if !head {
            file.extend(2u64.to_le_bytes());
        }
        file.extend(ty.to_le_bytes());
        data.resize(data.len().next_multiple_of(32), 0xab);
        file.extend((data.len() as u64).to_le_bytes());
        for i in 0..if head { 16 } else { 32 } {
            let mut block: Vec<_> = (0..if ty == 12 { 144 } else { 210 })
                .map(|j| (i * 43 + j * 71 + 11) as u8)
                .collect();
            if ty == 12 {
                block[..4].copy_from_slice(&[0, 60, 0, 56]);
                if i < 2 {
                    block[..4].fill(0);
                }
                if i == 4 {
                    block[4] = 0;
                    block[8] = 0;
                }
            } else {
                block[208..].copy_from_slice(&[0, 60]);
                if i == 6 {
                    block[194] = 0;
                }
                if i == 8 {
                    block[..16].iter_mut().for_each(|b| *b &= 240);
                    block[128..144].iter_mut().for_each(|b| *b = (*b & 252) | 2);
                }
                if i == 2 || i == 3 {
                    block[192..208].fill(0);
                }
            }
            data.extend(block);
        }
    }
    file.resize(file.len().next_multiple_of(32), 0xcd);
    file.extend(data);
    file.extend(b"tail");
    file
}

fn run(dir: &Path, args: &[&str], ok: bool) {
    let out = Command::new(env!("CARGO_BIN_EXE_oxe"))
        .current_dir(dir)
        .arg("compile")
        .args(args)
        .output()
        .unwrap();
    assert_eq!(
        out.status.success(),
        ok,
        "{args:?} {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn matvec(model: &Gguf, name: &str, ty: QType) -> Vec<u32> {
    let w = model.tensor_data(model.header.tensor(name).unwrap());
    let rows = w.len() / ty.row_bytes(512);
    let mut packed = vec![0; w.len()];
    repack(ty, w, &mut packed, rows, 512);
    let mut a = vec![0; ty.act().bytes(512)];
    let x: Vec<_> = (0..512).map(|i| (i as f32).sin()).collect();
    quantize_act(ty.act(), &x, &mut a);
    let mut y = vec![0.; rows];
    gemv(ty, 512, &mut y, &packed, &a);
    assert!(y.iter().all(|n| n.is_finite()) && y.iter().any(|&n| n != 0.));
    y.into_iter().map(f32::to_bits).collect()
}

#[test]
fn strict_and_census() {
    for arch in ["minicpm5_moe", "qwen4exp"] {
        let dir = std::env::temp_dir().join(format!("oxe2-{arch}-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let original = fixture(arch);
        fs::write(dir.join("m.gguf"), &original).unwrap();
        let args = ["--strict", "m.gguf", "--out", "m.oxe2"];
        run(&dir, &args, true);
        run(&dir, &args, false);
        run(
            &dir,
            &["--strict", "--dense", "m.gguf", "--out", "v2.oxe2"],
            true,
        );
        run(&dir, &["--verify", "v2.oxe2", "--out", "v2.gguf"], true);
        assert_eq!(fs::read(dir.join("v2.gguf")).unwrap(), original);
        // This fixture has only heads and experts, with the same chunk
        // boundaries as legacy v2. Recreate its unextended header.
        let mut legacy = fs::read(dir.join("v2.oxe2")).unwrap();
        legacy[48..56].fill(0);
        let end = legacy.len() - 32;
        let digest = Sha256::digest(&legacy[..end]);
        legacy[end..].copy_from_slice(&digest);
        fs::write(dir.join("legacy.oxe2"), legacy).unwrap();
        let legacy = Archive::open(dir.join("legacy.oxe2")).unwrap();
        assert_eq!(legacy.stats().cold_rows, 6);
        run(&dir, &["--verify", "--dense", "v2.oxe2"], false);
        let archive = Archive::open(dir.join("m.oxe2")).unwrap();
        assert_eq!(archive.stats().cold_rows, 6);
        assert!(archive.stats().cold_groups >= 5);
        archive
            .visit(|c| {
                for plane in [c.index, c.low, c.high, c.cold] {
                    assert_eq!(plane.encoded().as_ptr().align_offset(4096), 0);
                }
                if c.name == "output.weight" {
                    assert_eq!(c.low.decoded_len(), (14 * 16 - 2) * 8);
                    assert_eq!(c.high.decoded_len(), (14 * 16 - 2) * 4);
                }
            })
            .unwrap();
        run(&dir, &["--verify", "m.oxe2", "--out", "r.gguf"], true);
        assert_eq!(fs::read(dir.join("r.gguf")).unwrap(), original);
        let a = Gguf::open(dir.join("m.gguf")).unwrap();
        let b = Gguf::open(dir.join("r.gguf")).unwrap();
        // The x86_64 build exposes panicking FFI stubs only. Check every
        // tensor's raw bytes there and run the native matvec on ARM.
        for t in &a.header.tensors {
            assert_eq!(a.tensor_data(t), b.tensor_data(t));
            if !cfg!(target_arch = "aarch64") {
                continue;
            }
            let ty = if t.ty.0 == 12 { QType::Q4K } else { QType::Q6K };
            assert_eq!(matvec(&a, &t.name, ty), matvec(&b, &t.name, ty));
        }
        for (ext, data) in [
            ("csv", "layer,expert\n0,1\n"),
            ("json", r#"[{"layer":0,"expert":1}]"#),
        ] {
            let trace = format!("routes.{ext}");
            let output = format!("{ext}.json");
            fs::write(dir.join(&trace), data).unwrap();
            run(
                &dir,
                &["m.gguf", "--prune-report", &trace, "--out", &output],
                true,
            );
            let report: serde_json::Value =
                serde_json::from_slice(&fs::read(dir.join(output)).unwrap()).unwrap();
            assert_eq!(
                report["layers"][0]["never_routed_in_trace"],
                serde_json::json!([0])
            );
            assert_eq!(
                report["source_sha256"],
                format!("{:x}", Sha256::digest(&original))
            );
            assert_eq!(
                report["trace_sha256"],
                format!("{:x}", Sha256::digest(data))
            );
            assert_eq!(report["pruning_authorized"], false);
        }
        fs::write(dir.join("bad.csv"), "layer,expert\n0,2\n").unwrap();
        run(
            &dir,
            &["m.gguf", "--prune-report", "bad.csv", "--out", "bad.json"],
            false,
        );
        assert!(!dir.join("bad.json").exists());
        let mut bytes = fs::read(dir.join("m.oxe2")).unwrap();
        assert_eq!(bytes.len() % 4096, 0);
        let bad = dir.join("bad.oxe2");
        for n in [1, 4096, bytes.len() - 1] {
            fs::write(&bad, &bytes[..n]).unwrap();
            assert!(Archive::open(&bad).is_err());
        }
        let end = bytes.len() - 32;
        for i in [16, 8192, 8200, 8208] {
            let prior = bytes[i..i + 8].to_vec();
            bytes[i..i + 8].fill(255);
            fs::write(&bad, &bytes).unwrap();
            assert!(Archive::open(&bad).is_err());
            let hash = Sha256::digest(&bytes[..end]);
            bytes[end..].copy_from_slice(&hash);
            fs::write(&bad, &bytes).unwrap();
            assert!(Archive::open(&bad).is_err());
            bytes[i..i + 8].copy_from_slice(&prior);
        }
        // Alter just the peer bit in a cold gate row. The raw GGUF bytes
        // still match so only cross-checking the peer can reject this.
        assert_eq!(bytes[12288], 1);
        bytes[12288] = 3;
        let hash = Sha256::digest(&bytes[..end]);
        bytes[end..].copy_from_slice(&hash);
        fs::write(&bad, &bytes).unwrap();
        assert!(Archive::open(&bad).is_err());
        fs::remove_dir_all(dir).unwrap();
    }
}

// Portable layer check for mini_dense_model. The fixture uses binary16
// 0x2000 (1/128) for every block scale and minimum. Small signed Q8_K
// inputs keep every partial sum exactly representable in binary32.
fn check_fixture_projection(chunk: &gguf::oxe2::Chunk<'_>, raw: &[u8]) {
    use gguf::oxe2::Kind;
    let n = chunk.blocks_per_row;
    let mut act = vec![[0u8; 292]; n];
    for (b, a) in act.iter_mut().enumerate() {
        a[..4].copy_from_slice(&1f32.to_le_bytes());
        for j in 0..16 {
            let mut sum = 0i16;
            for i in 0..16 {
                let x = ((b * 11 + j * 7 + i * 5) % 9) as i8 - 4;
                a[4 + j * 16 + i] = x as u8;
                sum += i16::from(x);
            }
            a[260 + j * 2..262 + j * 2].copy_from_slice(&sum.to_le_bytes());
        }
    }
    let mut asm = vec![0.; chunk.rows.len()];
    let streamed = kernels_sys::wave5::stream_gemv(chunk, act.as_flattened(), &mut asm);
    assert_eq!(streamed, kernels_sys::fused::enabled());
    let panels = chunk.low.raw().unwrap();
    let size = chunk.kind.size();
    let stride = 4 * chunk.kind.dense_bytes();
    for (r, row) in chunk.rows.clone().enumerate() {
        let lane = r % 4;
        let (mut baseline, mut panel) = (0f32, 0f32);
        for (b, a) in act.iter().enumerate() {
            let w = &raw[(row * n + b) * size..][..size];
            let p = &panels[(r / 4 * n + b) * stride..][..stride];
            let word = |i: usize| 16 * (i / 4) + 4 * lane + i % 4;
            let scale = |bytes: &[u8]| {
                assert_eq!(bytes[..2], [0, 0x20]);
                1.0 / 128.0f32
            };
            let d = scale(&p[64 + 2 * lane..]);
            for (i, &x) in a[4..260].iter().enumerate() {
                let x = x as i8 as f32;
                match chunk.kind {
                    Kind::Q4 => {
                        let g = i / 32;
                        let (s, m) = if g < 4 {
                            (w[4 + g] & 63, w[8 + g] & 63)
                        } else {
                            (
                                (w[8 + g] & 15) | (w[g] >> 6 << 4),
                                (w[8 + g] >> 4) | (w[g + 4] >> 6 << 4),
                            )
                        };
                        let j = 32 * (g / 2) + i % 32;
                        let nibble = |v: u8| ((v >> (4 * (g % 2))) & 15) as f32;
                        baseline += x
                            * (scale(w) * s as f32 * nibble(w[16 + j]) - scale(&w[2..]) * m as f32);
                        panel += x
                            * (d * p[4 * g + lane] as f32 * nibble(p[80 + word(j)])
                                - scale(&p[72 + 2 * lane..]) * p[32 + 4 * g + lane] as f32);
                    }
                    Kind::Q6 => {
                        let lo = w[64 * (i / 128) + i % 64] >> (4 * (i / 64 % 2));
                        let hi = w[128 + 32 * (i / 128) + i % 32] >> (2 * (i / 32 % 4));
                        let q = ((lo & 15) | ((hi & 3) << 4)) as i32 - 32;
                        baseline += x * scale(&w[208..]) * w[192 + i / 16] as i8 as f32 * q as f32;
                        let group = i / 16 % 4;
                        let v = &p[72 + 192 * (i / 64) + word(i % 16)..];
                        let signed = if group == 3 {
                            (v[0] & 3) | ((v[64] & 3) << 2) | ((v[128] & 3) << 4)
                        } else {
                            v[64 * group] >> 2
                        };
                        panel += x
                            * d
                            * p[4 * (i / 16) + lane] as i8 as f32
                            * ((signed << 2) as i8 >> 2) as f32;
                    }
                }
            }
        }
        assert_eq!(
            baseline.to_bits(),
            panel.to_bits(),
            "{} row {row}",
            chunk.name
        );
        if streamed {
            assert_eq!(
                baseline.to_bits(),
                asm[r].to_bits(),
                "{} row {row}",
                chunk.name
            );
        }
    }
}

#[test]
fn dense_serving() {
    use gguf::oxe2::DenseImage;
    let dir = std::env::temp_dir().join(format!("oxe2-serving-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let source = dir.join("tiny.gguf");
    let path = dir.join("tiny.oxe2");
    model::testkit::mini_dense_model(&source);
    let g = Gguf::open(&source).unwrap();
    #[cfg(target_arch = "aarch64")]
    let baseline = decode(&source, &dir, false, 16);
    #[cfg(target_arch = "aarch64")]
    let narrow = decode(&source, &dir, false, 2);
    run(&dir, &["--dense", "tiny.gguf", "--out", "tiny.oxe2"], true);
    run(
        &dir,
        &["--verify", "tiny.oxe2", "--out", "restored.gguf"],
        true,
    );
    assert_eq!(
        fs::read(&source).unwrap(),
        fs::read(dir.join("restored.gguf")).unwrap()
    );
    let image = DenseImage::open(&path, &g).unwrap();
    assert!(image.matrix("blk.2.ffn_gate.weight").is_none()); // Q8_0
    assert!(image.matrix("output_norm.weight").is_none());
    assert!(image.matrix("output.weight").is_some()); // tied head
    for (name, ty) in [
        ("blk.0.ffn_gate.weight", QType::Q4K),
        ("blk.0.ffn_down.weight", QType::Q6K),
    ] {
        let t = g.header.tensor(name).unwrap();
        let (k, rows) = (t.shape[0] as usize, t.shape[1] as usize);
        let matrix = image.matrix(name).unwrap();
        assert!(!matrix.visit(1..5, |_| unreachable!()));
        assert!(!matrix.visit(rows..rows + 4, |_| unreachable!()));
        let mut act = vec![0; ty.act().bytes(k)];
        let mut out = vec![0.; rows];
        let mut expected = out.clone();
        if cfg!(target_arch = "aarch64") {
            let x: Vec<_> = (0..k).map(|i| (i as f32).sin()).collect();
            quantize_act(ty.act(), &x, &mut act);
            let raw = g.tensor_data(t);
            let mut packed = vec![0; raw.len()];
            repack(ty, raw, &mut packed, rows, k);
            gemv(ty, k, &mut expected, &packed, &act);
        }
        assert!(matrix.visit(0..rows, |chunk| {
            check_fixture_projection(&chunk, g.tensor_data(t));
            true
        }));
        let mut count = 0;
        assert!(matrix.visit(4..rows - 4, |chunk| {
            count += chunk.rows.len();
            let streamed =
                kernels_sys::wave5::stream_gemv(&chunk, &act, &mut out[chunk.rows.clone()]);
            assert_eq!(streamed, kernels_sys::fused::enabled());
            true
        }));
        assert_eq!(count, rows - 8);
        if kernels_sys::fused::enabled() {
            for i in 4..rows - 4 {
                assert_eq!(out[i].to_bits(), expected[i].to_bits(), "{name} row {i}");
            }
        }
    }
    drop(image);
    #[cfg(target_arch = "aarch64")]
    {
        assert_eq!(baseline, decode(&path, &dir, true, 16));
        assert_eq!(baseline, decode(&source, &dir, true, 16));
        assert_eq!(narrow, decode(&source, &dir, true, 2));
        let cache = |mode: &str, file: &str| {
            Command::new(env!("CARGO_BIN_EXE_oxe"))
                .current_dir(&dir)
                .env("OXE_OXE2_SIDECAR", mode)
                .args([
                    "cache",
                    "--model",
                    file,
                    "--cache-dir",
                    "cache",
                    "--threads",
                    "1",
                ])
                .output()
                .unwrap()
        };
        for mode in ["on", "off"] {
            let output = cache(mode, "tiny.gguf");
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
            assert_eq!(
                report["oxe2_matrices"].as_u64().unwrap() > 0,
                mode == "on" && kernels_sys::fused::enabled()
            );
        }
        assert!(!cache("on", "restored.gguf").status.success());
    }
    let mut bytes = fs::read(&source).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    let other = dir.join("other.gguf");
    fs::write(&other, bytes).unwrap();
    assert!(DenseImage::open(&path, &Gguf::open(&other).unwrap()).is_err());
    #[cfg(target_arch = "aarch64")]
    {
        let stale = dir.join("other.oxe2");
        fs::hard_link(&path, &stale).unwrap();
        assert!(model::load::open(&stale, 1, 512, &Default::default()).is_err());
        decode(&other, &dir, false, 16);
    }
    let mut bytes = fs::read(&path).unwrap();
    bytes[52] ^= 1; // corrupt header CRC, repair outer digest
    let n = bytes.len() - 32;
    let digest = Sha256::digest(&bytes[..n]);
    bytes[n..].copy_from_slice(&digest);
    let bad = dir.join("corrupt.oxe2");
    fs::write(&bad, bytes).unwrap();
    assert!(Archive::open(bad).is_err());
    fs::remove_dir_all(dir).unwrap();
}

#[cfg(target_arch = "aarch64")]
fn decode(model: &Path, dir: &Path, compiled: bool, capacity: usize) -> Vec<u32> {
    use model::{
        engine::{Engine, EngineConfig, EngineOptions},
        weights::LoadOptions,
    };
    let opt = LoadOptions {
        cache_dir: Some(dir.join("cache")),
        sha_from_env: false,
        ..Default::default()
    };
    let loaded = model::load::open(model, 1, 512, &opt).unwrap();
    assert_eq!(
        loaded.ws.streaming_matrices() > 0,
        compiled && kernels_sys::fused::enabled()
    );
    let engine = Engine::with_options(
        &loaded.plan,
        &loaded.ws,
        EngineConfig {
            n_ctx: 512,
            logits: true,
            trace: false,
            profile: false,
        },
        EngineOptions {
            verify_lanes: capacity,
            ..Default::default()
        },
    )
    .unwrap();
    let pool = sched::Pool::new(&[0], std::time::Duration::ZERO).unwrap();
    let mut bits = Vec::new();
    for token in [1, 7, 3] {
        bits.push(engine.step(&pool, token));
        bits.extend(engine.logits().iter().map(|v| v.to_bits()));
    }
    // Exercise both directions, including a return to single-lane decode
    // between prefill and wide verification. Compare every output bit.
    let image = model.with_extension("oxe2");
    let check_residency = |streaming: bool| {
        if loaded.ws.streaming_matrices() == 0 {
            return;
        }
        // Linux exposes resident pages per mapping. Some CI environments
        // disable smaps, so keep numerical coverage independent of procfs.
        if let Ok(smaps) = fs::read_to_string("/proc/thread-self/smaps") {
            let rss = |p: &Path| {
                let mut lines = smaps.lines();
                let header = lines.find(|l| l.ends_with(p.to_str().unwrap()))?;
                assert!(header.split_whitespace().nth(1).unwrap().starts_with("r--"));
                lines
                    .find_map(|l| l.strip_prefix("Rss:"))?
                    .split_whitespace()
                    .next()?
                    .parse::<usize>()
                    .ok()
            };
            if let Some(kib) = rss(&image) {
                eprintln!(
                    "streaming={streaming} image={kib} KiB packed={:?} KiB",
                    rss(Path::new(&loaded.ws.info.cache_path))
                );
                assert_eq!(kib > 0, streaming);
            }
        }
    };
    let direct = loaded.ws.streams_for_capacity(capacity);
    assert!(capacity > 2 || !compiled || !kernels_sys::fused::enabled() || direct);
    check_residency(direct);
    bits.push(engine.prefill(&pool, &[3, 4, 5], 16).unwrap());
    bits.extend(engine.logits().iter().map(|v| v.to_bits()));
    check_residency(false);
    bits.push(engine.step(&pool, 6));
    bits.extend(engine.logits().iter().map(|v| v.to_bits()));
    check_residency(direct);
    for n in 2..=capacity {
        let tokens: Vec<_> = (0..n).map(|i| (i % 7 + 1) as u32).collect();
        bits.extend_from_slice(&engine.verify(&pool, &tokens)[..n]);
        for lane in 0..n {
            bits.extend(engine.logits_lane(lane).iter().map(|v| v.to_bits()));
        }
        engine.commit(n);
        check_residency(direct);
    }
    bits.push(engine.step(&pool, 9));
    bits.extend(engine.logits().iter().map(|v| v.to_bits()));
    check_residency(direct);
    bits
}

#[test]
fn dense_paired_experts_across_chunks() {
    let dir = std::env::temp_dir().join(format!("oxe2-paired-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let mut writer = model::testkit::GgufWriter {
        kv: vec![],
        n_kv: 0,
        tensors: vec![],
    };
    // 8192 / 12 = 682. The second expert starts inside the first 680-row chunk.
    let names = ["blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight"];
    for (name, ty) in names
        .into_iter()
        .zip([gguf::GgmlType::Q4_K, gguf::GgmlType::Q6_K])
    {
        writer.tensor(name, &[3072, 344, 2], ty, 99);
    }
    writer.write(&dir.join("pair.gguf"));
    run(&dir, &["--dense", "pair.gguf", "--out", "pair.oxe2"], true);
    let path = dir.join("pair.oxe2");
    let archive = Archive::open(&path).unwrap();
    assert_eq!(archive.stats().cold_rows, 0);
    assert_eq!(archive.stats().active_rows, 1376);
    let g = Gguf::open(dir.join("pair.gguf")).unwrap();
    let image = gguf::oxe2::DenseImage::open(&path, &g).unwrap();
    for name in names {
        let mut ranges = Vec::new();
        assert!(image.matrix(name).unwrap().visit(672..688, |c| {
            assert!(c.paired);
            assert_eq!(c.low.raw().unwrap().len(), 8 * 12 * c.kind.dense_bytes());
            ranges.push(c.rows);
            true
        }));
        assert_eq!(ranges, [672..680, 680..688]);
        if kernels_sys::fused::enabled() {
            // Sixteen tokens routed to expert 1. Compare both sides of the
            // archive boundary against independent single-vector GEMVs.
            let ty = if name == names[0] {
                QType::Q4K
            } else {
                QType::Q6K
            };
            let t = g.header.tensor(name).unwrap();
            let raw = &g.tensor_data(t)[672 * ty.row_bytes(3072)..];
            let mut packed = vec![0; raw.len()];
            repack(ty, raw, &mut packed, 16, 3072);
            let mut expected = [[0f32; 16]; 16];
            let mut acts = vec![vec![0; ty.act().bytes(3072)]; 16];
            for (lane, act) in acts.iter_mut().enumerate() {
                let x: Vec<_> = (0..3072).map(|i| ((i + lane) as f32).sin()).collect();
                quantize_act(ty.act(), &x, act);
                gemv(ty, 3072, &mut expected[lane], &packed, act);
            }
            let a: Vec<_> = acts.iter().map(Vec::as_slice).collect();
            let mut actual = [[f32::NAN; 16]; 16];
            assert!(image.matrix(name).unwrap().visit(672..688, |chunk| {
                let range = chunk.rows.start - 672..chunk.rows.end - 672;
                let mut outputs: Vec<_> =
                    actual.iter_mut().map(|y| &mut y[range.clone()]).collect();
                kernels_sys::wave5::stream_lanes(&chunk, &a, &mut outputs, ty == QType::Q4K)
            }));
            assert_eq!(
                actual.map(|v| v.map(f32::to_bits)),
                expected.map(|v| v.map(f32::to_bits))
            );
        }
    }
    fs::remove_dir_all(dir).unwrap();
}
