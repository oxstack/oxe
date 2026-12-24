//! Deterministic full expert comparison. Baselines use scalar packed rows.
use half::f16;
use oxq2h::{Coding, Expert, Profile, Rank, Weights};
use std::{hint::black_box, time::Instant};

const LEVEL: [f32; 16] = [
    0., 0.5, 1., 1.5, 2., 3., 4., 6., -0., -0.5, -1., -1.5, -2., -3., -4., -6.,
];
fn pack(w: &[f32], mx: bool) -> Vec<u8> {
    let mut out = Vec::new();
    for block in w.as_chunks::<32>().0 {
        let peak = *block
            .iter()
            .max_by(|a, b| a.abs().total_cmp(&b.abs()))
            .unwrap();
        let s = if mx {
            let e = (peak.abs().log2().floor() as i32 + 125).clamp(1, 254) as u8;
            out.push(e);
            f32::from_bits((e as u32) << 23)
        } else {
            let d = peak / (-8.);
            out.extend(f16::from_f32(d).to_le_bytes());
            d
        };
        let code = |v: f32| {
            if mx {
                (0..16)
                    .min_by(|&a, &b| {
                        (LEVEL[a] * s - v)
                            .abs()
                            .total_cmp(&(LEVEL[b] * s - v).abs())
                    })
                    .unwrap() as u8
            } else {
                (v / s + 8.5).clamp(0., 15.) as u8
            }
        };
        for i in 0..16 {
            out.push(code(block[i]) | (code(block[i + 16]) << 4))
        }
    }
    out
}
fn project(w: &[u8], x: &[f32], mx: bool) -> Vec<f32> {
    let b = if mx { 17 } else { 18 };
    let stride = x.len() / 32 * b;
    w.chunks_exact(stride)
        .map(|row| {
            let mut sum = 0.;
            for (block, input) in row.chunks_exact(b).zip(x.as_chunks::<32>().0) {
                let s = if mx {
                    f32::from_bits((block[0] as u32) << 23)
                } else {
                    f16::from_le_bytes([block[0], block[1]]).to_f32()
                };
                for (i, &v) in input.iter().enumerate() {
                    let q = (block[b - 16 + i % 16] >> (4 * (i / 16)) & 15) as usize;
                    sum += s * v * if mx { LEVEL[q] } else { q as f32 - 8. };
                }
            }
            sum
        })
        .collect()
}
fn activate(up: Vec<f32>, gate: Option<Vec<f32>>) -> Vec<f32> {
    up.into_iter()
        .enumerate()
        .map(|(i, u)| match &gate {
            Some(g) => u * g[i] / (1. + (-g[i]).exp()),
            None => u.max(0.).powi(2),
        })
        .collect()
}
fn dense(w: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len())
        .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
        .collect()
}
fn report(
    label: &str,
    bpw: f64,
    inputs: &[f32],
    reference: &[f32],
    run: impl Fn(&[f32]) -> Vec<f32>,
) -> f64 {
    let y = run(inputs);
    assert_eq!(reference.len(), y.len());
    let energy: f64 = reference.iter().map(|&v| f64::from(v).powi(2)).sum();
    let noise: f64 = reference
        .iter()
        .zip(y)
        .map(|(v, w)| f64::from(v - w).powi(2))
        .sum();
    let db = 10. * (energy / noise).log10();
    assert!(db.is_finite() && db > 0., "{label} {db}");
    let start = Instant::now();
    for _ in 0..3 {
        black_box(run(black_box(inputs)));
    }
    println!(
        "{label} {bpw:.3} bpw {db:.2} dB {:.1} expert tokens/s",
        24. / start.elapsed().as_secs_f64()
    );
    db
}
fn compare(k: usize, n: usize, swiglu: bool) {
    let mut seed = 13213u32;
    let mut sample = || {
        let mut s = 0.;
        for _ in 0..6 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            s += (seed >> 8) as f32 / 16777216. - 0.5;
        }
        s * std::f32::consts::SQRT_2
    };
    let mut weights = |width: usize| {
        let mut w = Vec::new();
        for _ in 0..n {
            let gain = (0.55 * sample()).exp() / (width as f32).sqrt();
            w.extend((0..k).map(|_| sample() * gain));
        }
        w
    };
    let up = weights(k);
    let gate = swiglu.then(|| weights(k));
    let down = weights(n);
    let d: Vec<_> = (0..k * n).map(|i| down[i % n * k + i / n]).collect();
    let w = Weights {
        k,
        up: &up,
        gate: gate.as_deref(),
        down: &down,
    };
    let count = (2 + usize::from(swiglu)) * k * n;
    let mut cases = Vec::new();
    for correlated in [false, true] {
        let mut inputs = Vec::new();
        let mut reference = Vec::new();
        for _ in 0..8 {
            let mut x = Vec::new();
            for _ in 0..k / 16 {
                let common = sample();
                x.extend((0..16).map(|_| {
                    if correlated {
                        0.8 * common + 0.6 * sample()
                    } else {
                        sample()
                    }
                }));
            }
            reference.extend(dense(
                &d,
                &activate(dense(&up, &x), gate.as_ref().map(|g| dense(g, &x))),
            ));
            inputs.extend(x);
        }
        cases.push((if correlated { "corr" } else { "flat" }, inputs, reference));
    }
    println!("K={k} N={n} swiglu={swiglu}");
    for mx in [false, true] {
        let a = pack(&up, mx);
        let g = gate.as_ref().map(|v| pack(v, mx));
        let b = pack(&d, mx);
        let bpw = 8. * (a.len() + b.len() + g.as_ref().map_or(0, Vec::len)) as f64 / count as f64;
        for (case, x, r) in &cases {
            report(
                &format!("{} {case}", if mx { "MXFP4" } else { "Q4_0" }),
                bpw,
                x,
                r,
                |batch| {
                    batch
                        .chunks_exact(k)
                        .flat_map(|t| {
                            project(
                                &b,
                                &activate(
                                    project(&a, t, mx),
                                    g.as_ref().map(|v| project(v, t, mx)),
                                ),
                                mx,
                            )
                        })
                        .collect()
                },
            );
        }
    }
    for profile in [Profile::Titan32, Profile::Titan48] {
        for rank in [Rank::Sum, Rank::Product] {
            if !swiglu && matches!(rank, Rank::Product) {
                continue;
            }
            let mut before = [0.; 2];
            for (coding, prior) in [
                (Coding::Legacy, false),
                (Coding::Vq, false),
                (Coding::Vq, true),
                (Coding::Trellis, false),
                (Coding::Trellis, true),
            ] {
                if swiglu && matches!(rank, Rank::Sum) && coding != Coding::Legacy {
                    continue;
                }
                let bytes = w
                    .pack_coded(profile, rank, [1; 32], coding, |kind, _, _, _| {
                        if prior && !matches!(kind, oxq2h::Projection::Down) {
                            // Population covariance, independent of evaluation
                            // samples. The outer FWHT mixes independent blocks
                            // with equal covariance and preserves this moment.
                            let v = oxq2h::rotate(&[1.; 16]);
                            Some(std::array::from_fn(|i| {
                                std::array::from_fn(|j| {
                                    0.64 * v[i] * v[j] + if i == j { 0.36 } else { 0. }
                                })
                            }))
                        } else {
                            None
                        }
                    })
                    .unwrap();
                let e = Expert::open(&bytes, [1; 32]).unwrap();
                for (index, (case, x, r)) in cases.iter().enumerate() {
                    let db = report(
                        &format!("{profile:?} {rank:?} {coding:?} prior={prior} {case}"),
                        8. * bytes.len() as f64 / count as f64,
                        x,
                        r,
                        |batch| e.forward(batch).unwrap(),
                    );
                    if coding == Coding::Legacy {
                        before[index] = db;
                    } else if k >= 2048 && coding == Coding::Vq && prior == (*case == "corr") {
                        assert!(db > before[index] + 1., "{profile:?} {case} VQ regression");
                    }
                }
            }
        }
    }
}
#[test]
fn smoke() {
    compare(128, 96, true);
    compare(128, 96, false);
}
#[test]
#[cfg_attr(debug_assertions, ignore = "full-shape release benchmark")]
fn full_shapes() {
    compare(2048, 512, true);
    compare(4096, 768, false);
}

#[cfg(oxq2h_asm)]
#[test]
fn cpm31_native_panel() {
    if !std::arch::is_aarch64_feature_detected!("dotprod") {
        return;
    }
    let mut seed = 1234567u32;
    let mut sample = |n: usize| {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32 as f32) * 2e-11
            })
            .collect::<Vec<_>>()
    };
    let k = 2048;
    let n = 512;
    let up = sample(k * n);
    let gate = sample(k * n);
    let down = sample(k * n);
    let x = sample(k * 8);
    let w = Weights {
        k,
        up: &up,
        gate: Some(&gate),
        down: &down,
    };
    let bytes = w
        .pack_coded(
            Profile::Cpm31,
            Rank::Product,
            [0; 32],
            Coding::Vq,
            |_, _, _, _| None,
        )
        .unwrap();
    let e = Expert::open(&bytes, [0; 32]).unwrap();
    let d: Vec<_> = (0..k * n).map(|i| down[i % n * k + i / n]).collect();
    let dense_y: Vec<_> = x
        .chunks_exact(k)
        .flat_map(|x| dense(&d, &activate(dense(&up, x), Some(dense(&gate, x)))))
        .collect();
    let mut work = oxq2h::Workspace::default();
    for m in 1..=8 {
        let input = &x[..m * k];
        let before = e.forward(input).unwrap();
        let after = e.forward_panel(input, &mut work).unwrap();
        let noise = |y: &[f32]| {
            y.iter()
                .zip(&dense_y)
                .map(|(a, b)| f64::from(a - b).powi(2))
                .sum::<f64>()
        };
        let delta = 10. * (noise(&before) / noise(after)).log10();
        assert!(delta.abs() < 0.05, "{m} {delta}");
        let mut time = |panel: bool| {
            let now = Instant::now();
            for _ in 0..12 {
                black_box(
                    if panel {
                        e.forward_panel(input, &mut work)
                    } else {
                        e.forward_with(input, &mut work)
                    }
                    .unwrap(),
                );
            }
            now.elapsed().as_secs_f64()
        };
        eprintln!(
            "M={m} SQNR delta={delta:.5} dB speedup={:.3}x",
            time(false) / time(true)
        );
    }
}

#[test]
fn routed_gate_checks_worst_row() {
    let native = [1., -1., 2., -2.];
    assert_eq!(oxq2h::layer_kl(&native, &native, 2).unwrap(), 0.);
    assert!(oxq2h::layer_kl(&native, &[1., -1., -2., 2.], 2).unwrap() > 0.01);
    assert!(oxq2h::layer_kl(&native, &[f32::NAN; 4], 2).is_err());
}
