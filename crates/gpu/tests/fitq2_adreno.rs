#![cfg(feature = "hyperdrive")]
use oxe_gpu::fitq2::{CodeId::*, *};
use std::time::Instant;
const CODES: [CodeId; 7] = [T1p5, Fq2, Fq2p5, Fq3, Fq3p5, Fq4, Fq6];

// Independent scalar oracle: read the circular history one bit at a time,
// then evaluate each lane separately (including the centre correction).
fn decode(code: CodeId, w: &[u32]) -> [i32; 256] {
    let (b, f, terms, c2) = match code {
        T1p5 => (6, 0, 0, 32347),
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
        if terms == 0 {
            let r = x.wrapping_mul([0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED][t % 4]);
            for (i, q) in r
                .wrapping_add((r & 0x87878787).wrapping_mul(17))
                .to_le_bytes()
                .into_iter()
                .enumerate()
            {
                out[4 * t + i] = 256 * i32::from(q) - c2;
            }
            continue;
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
            out[t * 4 + v] = 2 * i32::from(q) - c2;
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
    for (code, bytes) in CODES.into_iter().zip([48, 64, 80, 96, 112, 128, 192]) {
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
        .zip([41968512, -5912, -7070, 20236, 47622, 16640, 75098])
    {
        let q = decode(code, &words[..code.tile_words()]);
        let sum: i32 = q.into_iter().zip(1..).map(|(v, i)| v * i).sum();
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
            for m in [1, 4, 6, 8, 9, 12, 16, 64] {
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
                                expected += i32::from(a[j * 16 + l]) * w[l];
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
                            let inv = if matches!(code, T1p5) { 1. / 256. } else { 0.5 };
                            sum += x.alpha_b[mb] * inv * out[mb * n + i % n] as f32;
                        }
                        assert_eq!(value, x.s_row[i % n] * x.unit * sum);
                    }
                }
            }
            eprintln!("{code:?} K={k} N={n} M=1,4,6,8,9,12,16,64: zero integer mismatches");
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
    assert!(plan.submit_async(0, &batch.input(), false).is_err());
    assert!(plan.submit_async(6, &batch.input(), false).is_err());
    drop(plan.submit_async(5, &batch.input(), false).unwrap());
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
#[ignore = "requires live Adreno Vulkan 1.3"]
fn scale_reuse() {
    let shape = Shape {
        code: Fq2,
        m: 1,
        k: 128,
        n: 16,
    };
    let mut plan =
        Plan::upload(shape, Mode::Scaled, &vec![0; shape.stream_words().unwrap()]).unwrap();
    let mut batch = Batch::new(shape);
    batch.a.fill(1);
    batch.s.fill(128);
    let mut out = [0.; 16];
    plan.run(&batch.input(), Output::Scaled(&mut out)).unwrap();
    let base = out[15];
    assert_ne!(base, 0.);
    batch.scale[15] *= 2.;
    plan.run(&batch.input(), Output::Scaled(&mut out)).unwrap();
    assert_eq!(out[15], 2. * base);
    let other = Batch::new(shape);
    let mut resident = plan.resident(&batch.scale);
    for (input, expected) in [
        (batch.input(), 2. * base),
        (batch.input(), 2. * base),
        (
            Input {
                s_row: &other.scale,
                ..batch.input()
            },
            base,
        ),
        (batch.input(), 2. * base),
    ] {
        resident
            .submit_async(1, &input, false)
            .unwrap()
            .finish(Output::Scaled(&mut out))
            .unwrap();
        assert_eq!(out[15], expected);
    }
    batch.scale[15] = f32::NAN;
    assert!(plan.submit_async(1, &batch.input(), false).is_err());
}

#[test]
#[ignore = "requires live Adreno Vulkan 1.3; run in release mode"]
fn benchmark() {
    for (code, n, ms) in [
        (Fq2p5, 512, [8, 16, 32, 64]),
        (Fq3p5, 512, [8, 16, 32, 64]),
        (Fq6, 248320, [1, 4, 8, 16]),
        (Fq6, 4096, [8, 16, 32, 64]),
        (Fq6, 8192, [8, 16, 32, 64]),
        (Fq6, 16384, [8, 16, 32, 64]),
        (Fq6, 32768, [8, 16, 32, 64]),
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

#[test]
#[ignore = "Adreno X1-45 full-width resident panels"]
fn wide_async() {
    for code in [Fq6, T1p5] {
        let (k, n) = (2048, 248320);
        let shape = Shape { code, m: 64, k, n };
        let tw = code.tile_words();
        // Repeat a 256-column pattern. The panel splits need not align to its period.
        let words: Vec<_> = (0..k * tw).map(random).collect();
        let tiles: Vec<_> = words.chunks_exact(tw).map(|w| decode(code, w)).collect();
        let mut plan = Plan::load(shape, Mode::Scaled, |start, dst| {
            for (i, v) in dst.iter_mut().enumerate() {
                let stride = n / 16 * tw;
                let pos = start + i;
                *v = words[(pos / stride) * 16 * tw + pos % (16 * tw)];
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(plan.weight_bytes(), shape.stream_words().unwrap() * 4);
        for m in [1, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 32, 64] {
            let batch = Batch::new(Shape { m, ..shape });
            let input = batch.input();
            let mut out = vec![0.; m * n];
            let mut times = vec![];
            let mut submits = vec![];
            let mut resident = plan.resident(input.s_row);
            for i in 0..6 {
                let t = Instant::now();
                let pending = resident.submit_async(m, &input, true).unwrap();
                let submitted = t.elapsed();
                pending.finish(Output::Scaled(&mut out)).unwrap();
                if i > 0 {
                    times.push(t.elapsed());
                    submits.push(submitted);
                }
            }
            times.sort();
            submits.sort();
            eprintln!(
                "{code:?} M={m} bytes={} submit={:?} ms/tok={:.4}",
                plan.weight_bytes(),
                submits[2],
                times[2].as_secs_f64() * 1000. / m as f64
            );
            for (row, values) in out.chunks_exact(n).enumerate() {
                let mut expected = [0.; 256];
                for (c, z) in expected.iter_mut().enumerate() {
                    for b in 0..k / 128 {
                        let mb = row * (k / 128) + b;
                        let mut dot = 0;
                        for j in 0..8 {
                            let tile = &tiles[(8 * b + j) * 16 + c / 16];
                            for l in 0..16 {
                                dot += i32::from(batch.a[mb * 128 + j * 16 + l])
                                    * tile[c % 16 * 16 + l];
                            }
                        }
                        *z += batch.alpha[mb]
                            * if matches!(code, T1p5) { 1. / 256. } else { 0.5 }
                            * dot as f32;
                    }
                }
                for (c, &v) in values.iter().enumerate() {
                    assert_eq!(
                        v.to_bits(),
                        (batch.scale[c] * input.unit * expected[c % 256]).to_bits(),
                        "{code:?} {m} {row} {c}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires live Adreno Vulkan 1.3"]
fn inverse_greedy_six_rows() {
    let shape = Shape {
        m: 6,
        k: 256,
        n: 512,
        code: Fq6,
    };
    let weights: Vec<_> = (0..shape.stream_words().unwrap()).map(random).collect();
    let mut batch = Batch::new(shape);
    let signs: Vec<_> = (0..shape.n / 8).map(|i| random(i) as u8).collect();
    let mut plan = Plan::upload(shape, Mode::Scaled, &weights).unwrap();
    let mut reference = vec![0f32; shape.n * 6];
    plan.run(&batch.input(), Output::Scaled(&mut reference))
        .unwrap();
    let mut plan = OwnedResidentPlan::new(plan, &batch.scale)
        .unwrap()
        .with_inverse(&signs)
        .unwrap();
    let mut run = |b: &Batch| {
        plan.submit_greedy(6, &b.a, &b.s, &b.alpha, 0.125, false)
            .unwrap()
            .finish_greedy()
            .unwrap()
    };
    let winners = run(&batch);
    for (row, actual) in reference.chunks_exact_mut(shape.n).zip(winners) {
        check_inverse(row, &signs, actual);
    }
    batch.alpha.fill(0.);
    assert!(run(&batch).iter().all(|v| v.unwrap().1 == 0));
    batch.alpha.fill(f32::MAX);
    assert!(run(&batch).iter().all(Option::is_none));

    // A finite pre-FWHT block whose DC lane overflows to -inf while AC lanes
    // cancel to finite 0.0 must still propagate -inf through `wins()` to None.
    let neg_inf_shape = Shape {
        m: 1,
        k: 128,
        n: 128,
        code: Fq6,
    };
    let zero_weights = vec![0u32; neg_inf_shape.stream_words().unwrap()];
    let unit_scales = vec![1.0f32; neg_inf_shape.n];
    let pos_signs = vec![0u8; neg_inf_shape.n / 8];
    let mut neg_inf_plan = OwnedResidentPlan::new(
        Plan::upload(neg_inf_shape, Mode::Scaled, &zero_weights).unwrap(),
        &unit_scales,
    )
    .unwrap()
    .with_inverse(&pos_signs)
    .unwrap();
    let ones = vec![1i8; neg_inf_shape.k];
    let out = neg_inf_plan
        .submit_greedy(1, &ones, &[128], &[1.0e34], 1.0, false)
        .unwrap()
        .finish_greedy()
        .unwrap();
    assert_eq!(out, vec![None]);
}

#[test]
#[ignore = "requires full-width Adreno Vulkan FITQ panels"]
fn greedy_across_panels() {
    let shape = Shape {
        m: 16,
        k: 2048,
        n: 248320,
        code: Fq6,
    };
    let scales = vec![1.; shape.n];
    let signs = vec![0; shape.n / 8];
    // A 25% calibrated CPU suffix creates nonuniform descriptor widths.
    let prefix = shape.n - shape.n / 4 / 128 * 128;
    let plan = Plan::load_prefix(shape, Mode::Scaled, prefix, |offset, dst| {
        for (i, x) in dst.iter_mut().enumerate() {
            *x = random(i + offset);
        }
        Ok(())
    })
    .unwrap();
    eprintln!("subgroup={}", plan.subgroup_size());
    let mut plan = OwnedResidentPlan::new(plan, &scales)
        .unwrap()
        .with_inverse(&signs)
        .unwrap();
    for m in [1, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16] {
        let b = Batch::new(Shape { m, ..shape });
        let mut reference = vec![0.; shape.n * m];
        plan.submit_async(m, &b.a, &b.s, &b.alpha, 0.125, false)
            .unwrap()
            .finish(Output::Scaled(&mut reference))
            .unwrap();
        let mut project = || {
            plan.submit_greedy(m, &b.a, &b.s, &b.alpha, 0.125, false)
                .unwrap()
                .finish_greedy()
                .unwrap()
        };
        let winners = project();
        let mut times = std::array::from_fn::<_, 7, _>(|_| {
            let start = Instant::now();
            let repeat = project();
            let elapsed = start.elapsed();
            assert_eq!(repeat, winners);
            elapsed
        });
        times.sort_unstable();
        eprintln!("greedy m={m} median_ms={:.4}", times[3].as_secs_f64() * 1e3);
        let partial = plan
            .submit_packed(m, 0.125, PackedOutput::GreedyPrefix(prefix), |records| {
                for (i, record) in records.iter_mut().enumerate() {
                    record[0] = b.s[i] as u32;
                    record[1] = b.alpha[i].to_bits();
                    for (word, four) in record[2..]
                        .iter_mut()
                        .zip(b.a[i * 128..].as_chunks::<4>().0)
                    {
                        *word = u32::from_le_bytes(four.map(|v| v as u8));
                    }
                }
                Ok(())
            })
            .unwrap()
            .finish_greedy()
            .unwrap();
        for ((row, winner), part) in reference
            .chunks_exact_mut(shape.n)
            .zip(winners)
            .zip(partial)
        {
            for block in row.as_chunks_mut::<128>().0 {
                for step in [1, 2, 4, 8, 16, 32, 64] {
                    for pair in block.chunks_exact_mut(step * 2) {
                        let (a, b) = pair.split_at_mut(step);
                        for (x, y) in a.iter_mut().zip(b) {
                            (*x, *y) = (*x + *y, *x - *y);
                        }
                    }
                }
                for x in block {
                    *x *= 0.088388346;
                }
            }
            let id = (1..row.len()).fold(0, |i, j| if row[j] > row[i] { j } else { i });
            assert_eq!(
                winner.map(|(v, i)| (v.to_bits(), i)),
                Some((row[id].to_bits(), id as u32))
            );
            let id_prefix = (1..prefix).fold(0, |i, j| if row[j] > row[i] { j } else { i });
            assert_eq!(
                part.map(|(v, i)| (v.to_bits(), i)),
                Some((row[id_prefix].to_bits(), id_prefix as u32))
            );
            if m == 1 {
                let second = row[..id]
                    .iter()
                    .chain(&row[id + 1..])
                    .copied()
                    .fold(f32::NEG_INFINITY, f32::max);
                let result = plan
                    .submit_packed(1, 0.125, PackedOutput::GreedyMargin, |records| {
                        for (i, record) in records.iter_mut().enumerate() {
                            record[0] = b.s[i] as u32;
                            record[1] = b.alpha[i].to_bits();
                            for (word, four) in record[2..]
                                .iter_mut()
                                .zip(b.a[i * 128..].as_chunks::<4>().0)
                            {
                                *word = u32::from_le_bytes(four.map(|v| v as u8));
                            }
                        }
                        Ok(())
                    })
                    .unwrap()
                    .finish_margin()
                    .unwrap();
                assert_eq!(result, (id as u32, row[id] - second));
                assert!(plan
                    .submit_packed(2, 0.125, PackedOutput::GreedyMargin, |_| unreachable!())
                    .is_err());
            }
        }
    }
}

fn check_inverse(row: &mut [f32], signs: &[u8], actual: Option<(f32, u32)>) {
    for step in [1, 2, 4, 8, 16, 32, 64] {
        for pair in row.chunks_exact_mut(step * 2) {
            let (a, b) = pair.split_at_mut(step);
            for (x, y) in a.iter_mut().zip(b) {
                (*x, *y) = (*x + *y, *x - *y);
            }
        }
    }
    for (i, v) in row.iter_mut().enumerate() {
        *v *= if signs[i / 8] >> (i % 8) & 1 != 0 {
            -0.088388346
        } else {
            0.088388346
        };
    }
    let id = (1..row.len()).fold(0, |i, j| if row[j] > row[i] { j } else { i });
    let (value, token) = actual.unwrap();
    assert_eq!((value.to_bits(), token), (row[id].to_bits(), id as u32));
}

// A small prime period keeps the independent bit-by-bit oracle bounded
// while exercising circular histories across every panel and block edge.
#[cfg(target_arch = "aarch64")]
#[test]
#[ignore = "live KHR cooperative matrix and ARM64 FWHT-128, run in release"]
fn fitq_cooperative_parity() {
    use fitq::{activation::Activation128, code::CodeId as Cpu};
    let mut checked = 0;
    for (code, cpu) in [
        (Fq3p5, Cpu::Fq3p5),
        (Fq3, Cpu::Fq3),
        (Fq4, Cpu::Fq4),
        (Fq6, Cpu::Fq6),
    ] {
        let tw = code.tile_words();
        let words: Vec<_> = (0..1021 * tw).map(random).collect();
        let tiles: Vec<_> = words.chunks_exact(tw).map(|w| decode(code, w)).collect();
        let unit = cpu.spec().unit;
        for (k, n) in [(2048, 512), (512, 2048), (2048, 2048), (2048, 16384)] {
            let scales: Vec<_> = (0..n).map(|i| (1 + i % 19) as f32 / 97.).collect();
            let signs: Vec<_> = (0..k / 8).map(|i| random(i + 83) as u8).collect();
            let inverse: Vec<_> = (0..n / 8).map(|i| random(i + 11) as u8).collect();
            for m in [1, 4, 8] {
                let shape = Shape { code, m, k, n };
                for rotate in [false, true] {
                    let plan = Plan::load_partitioned(shape, Mode::Scaled, rotate, |start, dst| {
                        for (i, v) in dst.iter_mut().enumerate() {
                            *v = words[(start + i) % words.len()];
                        }
                        Ok(())
                    })
                    .unwrap();
                    assert_eq!(plan.weight_bytes(), shape.stream_words().unwrap() * 4);
                    let coop = plan.uses_cooperative(m);
                    assert_eq!(coop, m == 8 || (m == 4 && n <= 2048), "{shape:?}");
                    let mut plan = OwnedResidentPlan::new(plan, &scales).unwrap();
                    if rotate {
                        plan = plan.with_inverse(&inverse).unwrap();
                    }
                    let mut batch = Batch::new(shape);
                    for (mb, a) in batch.a.as_chunks_mut::<128>().0.iter_mut().enumerate() {
                        let x = std::array::from_fn(|i| {
                            (random(mb * 128 + i + 1) as i16) as f32 / 17003.
                        });
                        let start = mb % (k / 128) * 16;
                        let block = Activation128::prepare(
                            &x,
                            rotate.then(|| signs[start..start + 16].try_into().unwrap()),
                        )
                        .unwrap();
                        *a = block.q;
                        batch.alpha[mb] = block.scale;
                        batch.s[mb] = block.sum;
                    }
                    let mut out = vec![f32::NAN; m * n];
                    plan.submit_async(m, &batch.a, &batch.s, &batch.alpha, unit, false)
                        .unwrap()
                        .finish(Output::Scaled(&mut out))
                        .unwrap();
                    for (i, &v) in out.iter().enumerate() {
                        let col = i % n;
                        let mut z = 0.;
                        for b in 0..k / 128 {
                            let mb = i / n * (k / 128) + b;
                            let mut dot = 0;
                            for j in 0..8 {
                                let w = &tiles[((8 * b + j) * (n / 16) + col / 16) % tiles.len()];
                                for l in 0..16 {
                                    dot += i32::from(batch.a[mb * 128 + j * 16 + l])
                                        * w[col % 16 * 16 + l];
                                }
                            }
                            z += (batch.alpha[mb] * 0.5) * dot as f32;
                        }
                        let expected = scales[col] * unit * z;
                        assert!(v.is_finite());
                        assert_eq!(
                            v.to_bits(),
                            expected.to_bits(),
                            "{shape:?} rotated={rotate} i={i}"
                        );
                    }
                    if rotate {
                        let winners = plan
                            .submit_greedy(m, &batch.a, &batch.s, &batch.alpha, unit, false)
                            .unwrap()
                            .finish_greedy()
                            .unwrap();
                        assert_eq!(winners.len(), m);
                        for (row, winner) in out.chunks_exact_mut(n).zip(winners) {
                            check_inverse(row, &inverse, winner);
                        }
                    }
                    checked += out.len();
                    eprintln!(
                        "{shape:?} rotated={rotate} cooperative={coop} exact={}",
                        out.len()
                    );
                }
            }
        }
    }
    assert_eq!(checked, 4 * 2 * (1 + 4 + 8) * (512 + 2048 + 2048 + 16384));
}
