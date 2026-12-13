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
        for t in &a.header.tensors {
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
