#![cfg(feature = "hyperdrive")]
use oxe_gpu::fitq2::{CodeId::*, *};
use std::time::Instant;
const CODES: [CodeId; 6] = [Fq2, Fq2p5, Fq3, Fq3p5, Fq4, Fq6];

// Independent scalar oracle: read the circular history one bit at a time,
// then evaluate each lane separately (including the centre correction).
fn decode(code: CodeId, w: &[u32]) -> [i16; 256] {
    let (b, f, terms, c2) = match code {
        Fq2 => (8, 0, 3, 45),
        Fq2p5 => (10, 0, 3, 45),
        Fq3 => (8, 1, 2, 38),
        Fq3p5 => (6, 2, 2, 42),
        Fq4 => (8, 2, 3, 57),
        Fq6 => (8, 4, 4, 240),
    };
    let mut out = [0; 256];
    for t in 0..64 {
        let end = (t + 65) * b;
        let mut x = 0u32;
        for i in end - if b == 6 { 24 } else { 32 }..end {
            let j = i % (64 * b);
            x = (x << 1) | ((w[j / 32] >> (31 - j % 32)) & 1);
        }
        let a = x
            .wrapping_mul([0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423][t % 4])
            .to_le_bytes();
        let d = x
            .wrapping_mul([0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37][t % 4])
            .to_le_bytes();
        for v in 0..4 {
            let coarse = (a[v] & 15)
                + (a[v] >> 4)
                + match terms {
                    2 => 0,
                    3 => d[v] & 15,
                    _ => (d[v] & 15) + (d[v] >> 4),
                };
            let fine = if f == 0 {
                0
            } else {
                (w[2 * b + t * f / 8].to_le_bytes()[v] >> (t * f % 8)) & ((1 << f) - 1)
            };
            let q = coarse * if terms == 4 { 3 } else { 1 } + fine * if f == 1 { 8 } else { 4 };
            out[t * 4 + v] = 2 * i16::from(q) - c2;
        }
    }
    out
}
fn random(i: usize) -> u32 {
    let x = (i as u32).wrapping_add(12345).wrapping_mul(0x9e3779b9);
    (x ^ (x >> 16)).wrapping_mul(0x85ebca6b).rotate_left(13)
}
#[test]
fn descriptors() {
    for (code, bytes) in CODES.into_iter().zip([64, 80, 96, 112, 128, 192]) {
        let shape = Shape {
            code,
            m: 1,
            k: 128,
            n: 16,
        };
        assert_eq!(shape.stream_words().unwrap() * 4, 8 * bytes);
        assert!(Plan::upload(shape, Mode::Raw, &[]).is_err());
        for (m, k, n) in [
            (0, 128, 16),
            (65, 128, 16),
            (1, 127, 16),
            (1, 128, 17),
            (1, 128, usize::MAX),
        ] {
            assert!(Shape { code, m, k, n }.stream_words().is_err());
        }
        assert!(Plan::import(shape, Mode::Scaled, Box::default()).is_err());
    }
}

#[test]
fn missing_driver_is_an_error() {
    // Keep the loader override local to a child, even in parallel test runs.
    let missing = "/dev/null/fitq-no-icd.json";
    if std::env::var("VK_DRIVER_FILES").as_deref() == Ok(missing) {
        let shape = Shape {
            code: Fq2,
            m: 1,
            k: 128,
            n: 16,
        };
        let result = Plan::load(shape, Mode::Raw, |_, _| {
            panic!("must reject before loading")
        });
        assert!(matches!(result, Err(e) if e.contains("Adreno Vulkan")));
        return;
    }
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "missing_driver_is_an_error"])
        .env("VK_DRIVER_FILES", missing)
        .env("VK_ICD_FILENAMES", missing)
        .status()
        .unwrap();
    assert!(status.success());
}

#[test]
fn whole_ring_vectors() {
    // Weighted sums of 2*(q-centre) for the FITQ 2.0 whole-ring test
    // pattern, derived independently with a big-integer circular shift.
    let bytes: [u8; 192] = std::array::from_fn(|i| (7 * i * i + 31 * i + 211) as u8);
    let words: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    for (code, expected) in CODES
        .into_iter()
        .zip([-5912, -7070, 20236, 47622, 16640, 75098])
    {
        let q = decode(code, &words[..code.tile_words()]);
        let sum: i32 = q.into_iter().zip(1..).map(|(v, i)| i32::from(v) * i).sum();
        assert_eq!(sum, expected, "{code:?}");
    }
}

struct Batch {
    a: Vec<i8>,
    s: Vec<i32>,
    alpha: Vec<f32>,
    scale: Vec<f32>,
}
impl Batch {
    fn new(Shape { m, k, n, .. }: Shape) -> Self {
        let a: Vec<_> = (0..m * k).map(|i| random(i + 77) as i8).collect();
        let s = a
            .as_chunks::<128>()
            .0
            .iter()
            .map(|r| r.iter().map(|&v| i32::from(v)).sum())
            .collect();
        Self {
            a,
            s,
            alpha: (0..m * k / 128)
                .map(|i| (i % 7 + 1) as f32 / 128.)
                .collect(),
            scale: (0..n).map(|i| (i % 11 + 1) as f32 / 16.).collect(),
        }
    }
    fn input(&self) -> Input<'_> {
        Input {
            a_i8: &self.a,
            sum_a: &self.s,
            alpha_b: &self.alpha,
            s_row: &self.scale,
            unit: 0.125,
        }
    }
}

#[test]
#[ignore = "requires live Adreno Vulkan 1.3; run in release mode"]
fn parity() {
    for code in CODES {
        let tw = code.tile_words();
        // A prime-size set of distinct random tiles keeps the full reference
        // independent of GPU panel boundaries without a dense head allocation.
        let words: Vec<_> = (0..tw * 1021).map(random).collect();
        let tiles: Vec<_> = words.chunks_exact(tw).map(|w| decode(code, w)).collect();
        for (k, n) in [
            (2048, 512),
            (512, 2048),
            (2048, 2048),
            (128, 65552), // partial workgroup must participate in both LDS barriers
            (2048, 65536),
            (2048, 248320),
        ] {
            let batch = Batch::new(Shape { code, m: 64, k, n });
            let mut raw = vec![0; 64 * k / 128 * n];
            for m in [1, 4, 8, 9, 16, 64] {
                let shape = Shape { code, m, k, n };
                let read = |start: usize, dst: &mut [u32]| {
                    for (i, v) in dst.iter_mut().enumerate() {
                        *v = words[(start + i) % words.len()]
                    }
                    Ok(())
                };
                let mut plan = Plan::load(shape, Mode::Raw, read).unwrap();
                let x = Input {
                    a_i8: &batch.a[..m * k],
                    sum_a: &batch.s[..m * k / 128],
                    alpha_b: &batch.alpha[..m * k / 128],
                    ..batch.input()
                };
                let out = &mut raw[..m * k / 128 * n];
                plan.run(&x, Output::Raw(out)).unwrap();
                drop(plan);
                for (mb, row) in out.chunks_exact(n).enumerate() {
                    let a = &x.a_i8[mb * 128..][..128];
                    for (col, &v) in row.iter().enumerate() {
                        let mut expected = 0;
                        for j in 0..8 {
                            let tile =
                                ((mb % (k / 128) * 8 + j) * (n / 16) + col / 16) % tiles.len();
                            let w = &tiles[tile][col % 16 * 16..][..16];
                            for l in 0..16 {
                                expected += i32::from(a[j * 16 + l]) * i32::from(w[l]);
                            }
                        }
                        assert_eq!(v, expected, "{shape:?} mb={mb} col={col}");
                    }
                }
                if (n == 512 && m == 8) || (n == 248320 && matches!(m, 1 | 8)) {
                    let mut scaled = Plan::load(shape, Mode::Scaled, read).unwrap();
                    let mut z = vec![0.; m * n];
                    scaled.run(&x, Output::Scaled(&mut z)).unwrap();
                    for (i, &value) in z.iter().enumerate() {
                        let mut sum = 0.;
                        for b in 0..k / 128 {
                            let mb = i / n * (k / 128) + b;
                            sum += x.alpha_b[mb] * 0.5 * out[mb * n + i % n] as f32;
                        }
                        assert_eq!(value, x.s_row[i % n] * x.unit * sum);
                    }
                }
            }
            eprintln!("{code:?} K={k} N={n} M=1,4,8,9,16,64: zero integer mismatches");
        }
    }
}

#[test]
#[ignore = "requires live Adreno Vulkan 1.3"]
fn tails_and_reuse() {
    let shape = Shape {
        code: Fq6,
        m: 5,
        k: 128,
        n: 48,
    };
    let mut plan = Plan::upload(shape, Mode::Raw, &vec![0; shape.stream_words().unwrap()]).unwrap();
    let mut batch = Batch::new(shape);
    let mut raw = [0; 5 * 48];
    assert!(plan
        .run(&batch.input(), Output::Raw(&mut raw[..239]))
        .is_err());
    for a in [-128i8, 127, 0] {
        batch.a.fill(a);
        batch.s.fill(128 * i32::from(a));
        plan.run(&batch.input(), Output::Raw(&mut raw)).unwrap();
        assert_eq!(raw, [-240 * 128 * i32::from(a); 5 * 48]);
        batch.s[0] += 1;
        assert!(plan.run(&batch.input(), Output::Raw(&mut raw)).is_err());
    }
}

#[test]
#[ignore = "requires live Adreno Vulkan 1.3; run in release mode"]
fn benchmark() {
    for (code, n, ms) in [
        (Fq2p5, 512, [8, 16, 32, 64]),
        (Fq3p5, 512, [8, 16, 32, 64]),
        (Fq6, 248320, [1, 4, 8, 16]),
    ] {
        for m in ms {
            let shape = Shape {
                code,
                m,
                k: 2048,
                n,
            };
            let mut plan = Plan::load(shape, Mode::Scaled, |start, dst| {
                for (i, v) in dst.iter_mut().enumerate() {
                    *v = random(start + i);
                }
                Ok(())
            })
            .unwrap();
            let batch = Batch::new(shape);
            let mut out = vec![0.; m * n];
            let mut times = Vec::new();
            for i in 0..13 {
                let t = Instant::now();
                plan.run(&batch.input(), Output::Scaled(&mut out)).unwrap();
                if i >= 2 {
                    times.push(t.elapsed());
                }
            }
            assert!(out.iter().all(|v| v.is_finite()) && out.iter().any(|&v| v != 0.));
            times.sort();
            let s = times[5].as_secs_f64();
            eprintln!(
                "{code:?} N={n} M={m}: {:.3} ms {:.3} GB/s {:.4} TOPS",
                s * 1e3,
                shape.stream_words().unwrap() as f64 * 4e-9 / s,
                2. * m as f64 * n as f64 * 2048e-12 / s
            );
        }
    }
}
