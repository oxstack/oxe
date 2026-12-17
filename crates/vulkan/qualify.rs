//! Linux-only standalone lab. No server registration or persistent KV.
mod device;
mod reference;
use device::{Device, WORDS};
use reference::*;
use std::time::Instant;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn compare(label: &str, x: &[f32], y: &[f32], width: usize) -> Result<()> {
    assert_eq!(x.len(), y.len());
    let mut diff = 0f32;
    let mut bits = 0;
    let mut kl = 0f64;
    let mut mismatch = 0;
    for (a, b) in x.chunks_exact(width).zip(y.chunks_exact(width)) {
        let mut u = 0;
        let mut v = 0;
        for j in 0..width {
            if !a[j].is_finite() || !b[j].is_finite() {
                return Err(format!("nonfinite {label}").into());
            }
            if a[j] > a[u] {
                u = j
            }
            if b[j] > b[v] {
                v = j
            }
            bits += usize::from(a[j].to_bits() != b[j].to_bits());
            diff = diff.max((a[j] - b[j]).abs());
        }
        mismatch += usize::from(u != v);
        let logz = |r: &[f32], k: usize| {
            let peak = f64::from(r[k]);
            peak + r
                .iter()
                .map(|&s| (f64::from(s) - peak).exp())
                .sum::<f64>()
                .ln()
        };
        let p = logz(a, u);
        let q = logz(b, v);
        kl = kl.max(
            a.iter()
                .zip(b)
                .map(|(&l, &r)| {
                    let z = f64::from(l) - p;
                    z.exp() * (z - (f64::from(r) - q))
                })
                .sum(),
        );
    }
    println!(
        "check {label} {} {bits} {diff:e} {kl:e} {mismatch}",
        x.len()
    );
    if diff > 0.0001 || mismatch != 0 || (width == N && bits != 0) {
        return Err(format!("failed {label}").into());
    }
    Ok(())
}
fn bench(
    g: &mut Device,
    passes: &[(usize, u32, u32, u32)],
    payload: usize,
    mut cpu: impl FnMut(),
) -> Result<()> {
    let mut gpu = [0.; 5];
    let mut host = [0.; 5];
    for i in 0..5 {
        gpu[i] = g.run(passes)?;
        let start = Instant::now();
        cpu();
        host[i] = start.elapsed().as_secs_f64() * 1e6;
    }
    gpu.sort_by(f64::total_cmp);
    host.sort_by(f64::total_cmp);
    println!("time {payload} {} {}", gpu[2], host[2]);
    Ok(())
}
const WEIGHTS: usize = 900000;
const _: () = assert!(WEIGHTS + N * N / 32 * 34 / 4 <= WORDS && 860000 + 8 * N <= WEIGHTS);
fn pack(a: &mut [f32], w: &[u8]) {
    assert!(w.len().is_multiple_of(4));
    for (f, b) in a[WEIGHTS..WEIGHTS + w.len() / 4]
        .iter_mut()
        .zip(w.as_chunks::<4>().0)
    {
        *f = f32::from_le_bytes(*b)
    }
}
fn matrix(g: &mut Device, a: &mut [f32], q: usize, w: &[u8], source: &str) -> Result<()> {
    assert_eq!(w.len(), bytes(q));
    pack(a, w);
    let input = a[840000..840000 + 8 * N].to_vec();
    for t in [1, 4, 8, 2, 3, 5, 6, 7] {
        println!("case {} {source} {t}", NAMES[q]);
        let passes = [(0, q as u32, 32, t as u32)];
        a[860000..860000 + 8 * N].fill(f32::NAN);
        g.transfer(a, true)?;
        g.run(&passes)?;
        g.transfer(a, false)?;
        let x = &input[..N * t];
        let oracle = project(q, w, x, t);
        compare("dot", &oracle, &a[860000..860000 + t * N], N)?;
        if source == "random" && matches!(t, 1 | 4 | 8) {
            bench(g, &passes, w.len(), || {
                std::hint::black_box(project(q, w, x, t));
            })?
        }
    }
    Ok(())
}
fn hybrid(g: &mut Device, a: &mut [f32], seed: &mut u32) -> Result<()> {
    for f in a.iter_mut() {
        *f = (random(seed) as i32 as f32) * 2f32.powi(-34)
    }
    for n in 0..8 {
        a[4900 + n] = (n / 2) as f32;
        a[4910 + n] = 0.9;
        a[4920 + n] = 0.75;
        for k in 0..16 {
            a[20500 + n * 16 + k] = ((n + 3 * k) % 64) as f32
        }
    }
    let weights = synthetic(0, seed);
    pack(a, &weights);
    let mut oracle = a.to_vec();
    let branch = project(0, &weights, &a[840000..], 8);
    oracle[860000..860000 + 8 * N].copy_from_slice(&branch);
    step(&mut oracle, 8);
    for t in [1, 2, 3, 4, 5, 6, 7, 8, 3] {
        println!("case hybrid random {t}");
        let mut schedule = [
            (0, 32),
            (0, 4),
            (1, 1),
            (8, 1),
            (2, 1),
            (3, 1),
            (4, 8),
            (5, 1),
            (6, 8),
            (7, 1),
            (9, 1),
        ]
        .map(|(op, x)| (1, op, x, t as u32));
        schedule[0].0 = 0;
        let outputs = [
            ("projection", 860000, N),
            ("norm", 2048, 128),
            ("mix", 3072, 32),
            ("query", 4096, 32),
            ("state", 6024, 1024),
            ("gdn", 15000, 32),
            ("qsa", 21000, 32),
            ("scores", 21500, 256),
            ("ids", 24000, 8),
            ("mass", 24100, 8),
            ("swiglu", 25000, 256),
            ("down", 28000, 32),
            ("residual", 28500, 32),
        ];
        // A shorter replay must overwrite every output, including snapshots.
        for (_, base, width) in outputs {
            a[base..base + 8 * width].fill(f32::NAN);
        }
        g.transfer(a, true)?;
        g.run(&schedule)?;
        g.transfer(a, false)?;
        for (name, base, width) in outputs {
            let range = base..base + width * t;
            compare(name, &oracle[range.clone()], &a[range], width)?;
        }
        if matches!(t, 1 | 4 | 8) {
            println!("case GDN random {t}");
            bench(g, &schedule[4..5], (2048 + 96) * 4 * t, || {
                gdn(std::hint::black_box(&mut oracle), t)
            })?;
            println!("case QSA random {t}");
            bench(g, &schedule[5..6], (16 * 64 + 64) * 4 * t, || {
                qsa(std::hint::black_box(&mut oracle), t)
            })?;
        }
        if t == 8 && g.cooperative() {
            println!("case cooperative random 8");
            a[4096..4352].fill(f32::NAN);
            g.transfer(a, true)?;
            g.run(&[(2, 0, 4, 1)])?;
            g.transfer(a, false)?;
            compare("query", &oracle[4096..4352], &a[4096..4352], 32)?;
        }
    }
    Ok(())
}
fn cpu_ticks() -> Result<u64> {
    let stat = std::fs::read_to_string("/proc/self/stat")?;
    let fields: Vec<_> = stat
        .rsplit_once(')')
        .ok_or("invalid stat")?
        .1
        .split_whitespace()
        .collect();
    Ok(fields[11].parse::<u64>()? + fields[12].parse::<u64>()?)
}
fn main() -> Result<()> {
    if std::env::var("OXE_VULKAN_QWEN_STEP").as_deref() != Ok("1") {
        return Err("qualification disabled".into());
    }
    let mut g = Device::new()?;
    let mut seed = 0xc0de1234;
    let mut a = vec![0.; WORDS];
    hybrid(&mut g, &mut a, &mut seed)?;
    for q in 0..7 {
        matrix(&mut g, &mut a, q, &synthetic(q, &mut seed), "random")?
    }
    for (index, path) in std::env::args_os().skip(1).enumerate() {
        let f = gguf::Gguf::open(path)?;
        for (q, &name) in NAMES[..6].iter().enumerate() {
            if let Some(t) = f.header.tensors.iter().find(|t| {
                t.ty.name() == name && t.checked_bytes().is_some_and(|n| n >= bytes(q) as u64)
            }) {
                eprintln!("model {index} {name} {}", t.name);
                matrix(
                    &mut g,
                    &mut a,
                    q,
                    &f.tensor_data(t)[..bytes(q)],
                    &format!("model{index}"),
                )?;
            }
        }
    }
    let before = cpu_ticks()?;
    std::thread::sleep(std::time::Duration::from_secs(2));
    eprintln!("idle_ticks_2s={}", cpu_ticks()? - before);
    Ok(())
}
