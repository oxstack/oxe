use oxw::{binding, compile, inspect, Cache, Layout};
use std::{
    fs::{self, File},
    io::{BufWriter, Read, Write},
    process::Command,
};
const ALL: [Layout; 5] = [
    Layout::MetalQ4k8x256,
    Layout::MetalQ5k8x256,
    Layout::MetalIq4xs,
    Layout::Aarch64Q2kInterleaved,
    Layout::Aarch64Q20Interleaved,
];

#[test]
fn ordered_dot_and_inverse() {
    let tmp = tempfile::tempdir().unwrap();
    let exe = tmp.path().join("ref");
    let mut c = Command::new("c++");
    c.args([
        "-std=c++17",
        "-O2",
        "-ffp-contract=off",
        "tests/reference.cpp",
        "-o",
    ])
    .arg(&exe);
    if let Ok(root) = std::env::var("GGML_SOURCE") {
        let bin = std::env::var("GGML_BIN").unwrap();
        c.args([
            "-DOXW_GGML",
            &format!("-I{root}/src"),
            &format!("-I{root}/include"),
            &format!("-L{bin}"),
            &format!("-Wl,-rpath,{bin}"),
            "-lggml-base",
        ]);
    }
    assert!(c.status().unwrap().success());
    let mut real = std::env::var_os("GGML_FIXTURES").map(|p| File::open(p).unwrap());
    let path = tmp.path().join("cases");
    let mut w = BufWriter::new(File::create(&path).unwrap());
    let mut seed = 17u32;
    for l in ALL {
        let mut rows = vec![0; l.block() * 8];
        let mut tile = vec![0; l.stride()];
        let mut back = vec![0; l.block()];
        for n in 0..128 {
            for x in &mut rows {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                *x = match n {
                    0 => 0,
                    1 => 255,
                    _ => seed as u8,
                };
            }
            if n == 127 {
                if let Some(f) = &mut real {
                    f.read_exact(&mut rows).unwrap();
                }
            }
            for (r, b) in rows.chunks_mut(l.block()).enumerate() {
                if n == 2 {
                    let p = if l == ALL[3] { 80 } else { 0 };
                    let bits = [0u16, 0x8000, 1, 0x3ff, 0x7c00, 0x7e01, 0x7dff, 0xffff][r];
                    b[p..p + 2].copy_from_slice(&bits.to_le_bytes());
                }
                l.pack(b, &mut tile, r);
            }
            w.write_all(&tile).unwrap();
            for (r, b) in rows.chunks(l.block()).enumerate() {
                l.inverse(&tile, r, &mut back);
                assert_eq!(b, back);
                w.write_all(b).unwrap();
                for i in 0..l.width() {
                    w.write_all(&l.value(&tile, r, i).to_ne_bytes()).unwrap();
                }
            }
        }
    }
    w.flush().unwrap();
    let status = Command::new(exe)
        .stdin(File::open(path).unwrap())
        .status()
        .unwrap();
    assert!(status.success(), "{status}");
}

fn fixture(ty: u32, m: u64, cols: u64) -> Vec<u8> {
    let (_, k, n) = gguf::GgmlType(ty).info().unwrap();
    let mut v = b"GGUF".to_vec();
    v.extend(3u32.to_le_bytes());
    let name = b"blk.0.ffn_up_exps.weight";
    let key = b"model.expert_used_count";
    for x in [1, 1, key.len() as u64] {
        v.extend(x.to_le_bytes());
    }
    v.extend(key);
    v.extend(4u32.to_le_bytes());
    v.extend(1u32.to_le_bytes());
    v.extend((name.len() as u64).to_le_bytes());
    v.extend(name);
    v.extend(3u32.to_le_bytes());
    for x in [k * cols, m, 2] {
        v.extend(x.to_le_bytes());
    }
    v.extend(ty.to_le_bytes());
    v.extend([0; 8]);
    v.resize(v.len().next_multiple_of(32), 0);
    v.extend((0..n * cols * m * 2).map(|i| (i * 71 + i / 17) as u8));
    v
}

#[test]
fn all_tails_and_boundaries() {
    let tmp = tempfile::tempdir().unwrap();
    let src = tmp.path().join("s");
    let dst = tmp.path().join("d");
    for ty in [12, 13, 23, 10, 42, 8] {
        let target = if matches!(ty, 10 | 42) {
            "aarch64-apple-v1"
        } else {
            "metal-agx-v1"
        };
        for m in 1..=9 {
            let cols = if m == 1 { 1025 } else { 3 };
            let input = fixture(ty, m, cols);
            fs::write(&src, &input).unwrap();
            compile(&src, &dst, target).unwrap();
            let sha = binding(&File::open(&src).unwrap()).unwrap();
            // SAFETY: these temporary files have no concurrent writers.
            let c = unsafe { Cache::open(&dst, target, &sha) }.unwrap();
            let (e, data) = c.tensors().next().unwrap();
            assert_eq!(data.as_ptr().align_offset(4096), 0);
            let raw = &input[input.len() - e.source_bytes().unwrap() as usize..];
            let l = e.layout;
            let inv = unsafe { inspect(&dst) }.unwrap();
            assert_eq!(
                inv.values().next().unwrap().active,
                Some(raw.len() as u64 / 2)
            );
            if l == Layout::Raw {
                assert_eq!(raw, data);
                continue;
            }
            let mut back = vec![0; l.block()];
            for (idx, b) in raw.chunks(l.block()).enumerate() {
                let x = idx % cols as usize;
                let y = idx / cols as usize;
                let row = y % m as usize;
                let plane = y / m as usize;
                let tile = (plane * (m as usize).div_ceil(8) + row / 8) * cols as usize + x;
                l.inverse(
                    &data[tile * l.stride()..(tile + 1) * l.stride()],
                    row % 8,
                    &mut back,
                );
                assert_eq!(b, back);
            }
        }
    }
}

#[test]
fn rejects_stale_corruption_and_failed_replacement() {
    let tmp = tempfile::tempdir().unwrap();
    let s = tmp.path().join("s");
    let d = tmp.path().join("d");
    let t = "metal-agx-v1";
    fs::write(&s, fixture(12, 9, 2)).unwrap();
    compile(&s, &d, t).unwrap();
    let sha = binding(&File::open(&s).unwrap()).unwrap();
    let good = fs::read(&d).unwrap();
    fs::write(&s, b"GGUF").unwrap();
    assert!(compile(&s, &d, t).is_err());
    assert_eq!(fs::read(&d).unwrap(), good);
    // SAFETY: each mapping is dropped before modifying the file.
    assert!(unsafe { Cache::open(&d, t, &[0; 32]) }.is_err());
    assert!(unsafe { Cache::open(&d, "vulkan-coop-v1", &sha) }.is_err());
    for i in [0, 32, 64, 96, 4096, 4264, 4500, 8192, 9000, good.len() - 1] {
        let mut bad = good.clone();
        bad[i] ^= 1;
        fs::write(&d, bad).unwrap();
        assert!(unsafe { Cache::open(&d, t, &sha) }.is_err());
    }
    for n in [1, 4096, good.len() - 1] {
        fs::write(&d, &good[..n]).unwrap();
        assert!(unsafe { Cache::open(&d, t, &sha) }.is_err());
    }
}

#[test]
#[ignore = "microbenchmark; run with --ignored --nocapture"]
fn tile_benchmark() {
    use std::{hint::black_box, time::Instant};
    for l in ALL {
        let b: Vec<_> = (0..l.block()).map(|i| ((i * 17 + 3) % 61) as u8).collect();
        let mut t = vec![0; l.stride()];
        let start = Instant::now();
        for _ in 0..8192 {
            for r in 0..8 {
                l.pack(black_box(&b), black_box(&mut t), r);
            }
        }
        let ns = start.elapsed().as_nanos() / 8192;
        let start = Instant::now();
        for _ in 0..512 {
            for r in 0..8 {
                let mut sum = 0.;
                for i in 0..l.width() {
                    sum += l.value(&t, r, i) * black_box((i as f32 - 32.) / 97.);
                }
                black_box(sum);
            }
        }
        println!(
            "{l:?} pack {ns} ns/tile, scalar dot {} ns/tile",
            start.elapsed().as_nanos() / 512
        );
    }
}

#[test]
fn every_binary16_encoding_survives() {
    for l in ALL {
        let mut tile = vec![0; l.stride()];
        let mut b = vec![0xa5; l.block()];
        let mut inverse = b.clone();
        let p = if l == Layout::Aarch64Q2kInterleaved {
            80
        } else {
            0
        };
        for bits in 0..=u16::MAX {
            b[p..p + 2].copy_from_slice(&bits.to_le_bytes());
            if matches!(
                l,
                Layout::MetalQ4k8x256 | Layout::MetalQ5k8x256 | Layout::Aarch64Q2kInterleaved
            ) {
                b[p + 2..p + 4].copy_from_slice(&(!bits).to_le_bytes());
            }
            let row = usize::from(bits % 8);
            l.pack(&b, &mut tile, row);
            l.inverse(&tile, row, &mut inverse);
            assert_eq!(b, inverse);
        }
    }
}
