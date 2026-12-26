use super::*;
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

struct Probe;
#[global_allocator]
static PROBE: Probe = Probe;
thread_local! { pub(super) static ALLOCS:Cell<usize>=const{Cell::new(0)}; }
// SAFETY: counts only this thread and forwards layouts and pointers unchanged.
unsafe impl GlobalAlloc for Probe {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.with(|n| n.set(n.get().wrapping_add(1)));
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}
fn random(seed: &mut u32) -> u8 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 17;
    *seed ^= *seed << 5;
    *seed as u8
}
const RATES: [Rate; 4] = Rate::ALL;

#[cfg(qsa_asm)]
#[test]
fn rotation_bits() {
    let mut seed = 513;
    for i in 0..2054 {
        let n = [0, 1, 31, FF_EXP - 1, N_EMBD + 1, 768]
            .get(i)
            .copied()
            .unwrap_or([FF_EXP, N_EMBD][i % 2]);
        let mut data = vec![1.; n + 2];
        for v in &mut data[1..1 + n] {
            *v = match random(&mut seed) {
                0 => -0.,
                1 => 0.,
                2 => f32::from_bits(1),
                3 => -f32::from_bits(0x7fffff),
                _ => seed as i32 as f32 / 12345.,
            };
        }
        let mut expected = data.clone();
        rotate_ref(&mut expected[1..1 + n]);
        rotate(&mut data[1..1 + n]);
        assert!(data
            .iter()
            .zip(expected)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}

#[test]
fn full_projections() {
    let mut seed = 777;
    let mut s = Scratch::new();
    for cols in [N_EMBD, FF_EXP] {
        for rate in RATES {
            let mut w = vec![0; MATRIX / 512 * rate.tile()];
            for (i, block) in w.chunks_exact_mut(rate.tile()).enumerate() {
                block[..8].copy_from_slice(if i % 7 == 0 {
                    &[0, 0, 1, 0, 255, 3, 255, 123]
                } else {
                    &[0, 32, 1, 29, 22, 27, 55, 31]
                });
                for x in &mut block[8..] {
                    *x = random(&mut seed);
                }
            }
            for m in [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16] {
                s.rows.fill_with(|| random(&mut seed) as i8 as f32);
                s.prepare(cols, m);
                s.project::<true>(rate, &w, cols, m);
                let reference = s.rows[..m * MATRIX / cols].to_vec();
                let before = ALLOCS.get();
                s.project::<false>(rate, &w, cols, m);
                assert_eq!(ALLOCS.get(), before);
                assert!(reference
                    .iter()
                    .zip(&s.rows)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
#[ignore = "CPU-pinned release measurement"]
fn measure() {
    use crate::ffi::{self, W};
    use kernels_sys::{ActType, QType};
    use std::{hint::black_box, time::Instant};
    fn time(mut run: impl FnMut()) -> f64 {
        run();
        let mut samples = [0.; 21];
        for v in &mut samples {
            let start = Instant::now();
            run();
            *v = start.elapsed().as_secs_f64() * 1e6;
        }
        samples.sort_by(f64::total_cmp);
        samples[10]
    }
    let mut seed = 2026;
    let mut s = Scratch::new();
    for cols in [N_EMBD, FF_EXP] {
        let rows = MATRIX / cols;
        let mut draw = || (random(&mut seed) as f32 - 127.5) / 128.;
        let x: Vec<_> = (0..cols * 8).map(|_| draw()).collect();
        let weights: Vec<_> = (0..MATRIX).map(|_| draw() * 0.05).collect();
        let exact: Vec<_> = x
            .chunks_exact(cols)
            .flat_map(|a| {
                weights
                    .chunks_exact(cols)
                    .map(move |w| a.iter().zip(w).map(|(v, u)| v * u).sum::<f32>())
            })
            .collect();
        let mut mixed = [0f64; 4];
        for rate in RATES {
            let w = pack_matrix(Format::V1, rate, &mut weights.clone(), cols, None).unwrap();
            for m in [1, 4, 8] {
                let mut run = |reference| {
                    s.rows[..m * cols].copy_from_slice(&x[..m * cols]);
                    s.prepare(cols, m);
                    if reference {
                        s.project::<true>(rate, &w, cols, m)
                    } else {
                        s.project::<false>(rate, &w, cols, m)
                    }
                    black_box(&s.rows);
                };
                let portable = time(|| run(true));
                let native = time(|| run(false));
                println!("time {cols} {rate:?} {m} {native:.2} {portable:.2}");
            }
            let mut stats = [0f64; 4];
            for (&a, &b) in exact.iter().zip(&s.rows) {
                let (a, b) = (a as f64, b as f64);
                stats[0] += a * a;
                stats[1] += (a - b).powi(2);
                stats[2] += b * b;
                stats[3] += a * b;
            }
            let report = |name: &str, [a, e, b, d]: [f64; 4]| {
                println!(
                    "quality {cols} {name} {:.3} {:.6} {:.6}",
                    10. * (a / e).log10(),
                    (e / exact.len() as f64).sqrt(),
                    d / (a * b).sqrt()
                )
            };
            report(&format!("{rate:?}"), stats);
            if rate != Rate::Three {
                for (a, b) in mixed.iter_mut().zip(stats) {
                    *a += b / 2.;
                }
            }
            if rate == Rate::TwoAndHalf {
                report("mixed", mixed);
            }
        }
        for (ty, bytes) in [(W::Iq4Xs, 136), (W::Q4K, 144)] {
            let mut raw = vec![0; MATRIX / 256 * bytes];
            raw.fill_with(|| random(&mut seed));
            for b in raw.chunks_exact_mut(bytes) {
                b[..4].copy_from_slice(&[0, 32, 0, 32]);
            }
            let mut packed = vec![0; MATRIX / 256 * if bytes == 136 { 140 } else { 144 }];
            if bytes == 136 {
                // SAFETY: full rows of IQ4_XS and 140-byte LUT4 output blocks.
                assert_eq!(
                    unsafe {
                        ffi::pf_lut4_transcode_rows(
                            0,
                            cols as i64,
                            rows as i64,
                            raw.as_ptr(),
                            packed.as_mut_ptr(),
                        )
                    },
                    0
                );
            } else {
                kernels_sys::repack_8x8(QType::Q4K, &raw, &mut packed, rows, cols);
            }
            let stride = ActType::Q8K.bytes(cols);
            let mut q = vec![0; stride * 8];
            let acts: Vec<_> = q.chunks_exact(stride).map(|a| a.as_ptr()).collect();
            let outs: Vec<_> = s
                .rows
                .chunks_exact_mut(rows)
                .map(|a| a.as_mut_ptr())
                .collect();
            for m in [1, 4, 8] {
                let us = time(|| {
                    for (a, b) in x.chunks_exact(cols).zip(q.chunks_exact_mut(stride)).take(m) {
                        kernels_sys::quantize_act(ActType::Q8K, a, b);
                    }
                    // SAFETY: matching production layout, initialized Q8K rows and disjoint outputs.
                    unsafe {
                        crate::qwen4_experts::stq_baseline(
                            ty,
                            cols,
                            &packed,
                            &acts[..m],
                            &outs[..m],
                        )
                    }
                });
                println!("base {cols} {ty:?} {m} {us:.2}");
            }
        }
    }
}
#[test]
fn optimal_survivor() {
    let x: [f32; 32] = std::array::from_fn(|i| (i * 37 % 150) as f32 - 75.);
    let mut w = [0; 32];
    search(Rate::Two, &x, 1., &mut w, 0);
    let lut = Rate::Two.levels();
    let score = |path: usize| {
        let mut state = 0;
        let mut cost = 0.;
        for t in 0..8 {
            let q = (path >> (2 * t)) & 3;
            cost += (x[t * 4] - lut[2 * q + state] as f32).powi(2);
            state = q & 1;
        }
        cost
    };
    let path = w[0] as usize + 256 * w[16] as usize;
    assert_eq!(
        score(path),
        (0..65536).map(score).fold(f32::INFINITY, f32::min)
    );
}

// Compare the full routed SwiGLU output against unquantized FP32,
// including activation quantization and both rotations.
#[test]
fn expert_cosine() {
    let mut seed = 2026;
    let mut draw = || (random(&mut seed) as f32 - 127.5) / 128.;
    let [gate, up, down]: [Vec<f32>; 3] =
        std::array::from_fn(|_| (0..MATRIX).map(|_| draw() * 0.05).collect());
    let x: Vec<_> = (0..MAX_BATCH * N_EMBD).map(|_| draw()).collect();
    let project = |w: &[f32], x: &[f32]| -> Vec<f32> {
        w.chunks_exact(x.len())
            .map(|row| row.iter().zip(x).map(|(w, x)| w * x).sum())
            .collect()
    };
    let mut exact = Vec::new();
    for row in x.as_chunks::<N_EMBD>().0 {
        let mut h = project(&up, row);
        for (u, g) in h.iter_mut().zip(project(&gate, row)) {
            *u *= g / (1. + (-g).exp());
        }
        exact.extend(project(&down, &h));
    }
    let mut scratch = Scratch::new();
    for rate in RATES {
        let [v1, v2] = [Format::V1, Format::V2].map(|format| {
            let mut w = match format {
                Format::V1 => {
                    let mut w = pack_matrix(format, rate, &mut gate.clone(), N_EMBD, None).unwrap();
                    w.extend(pack_matrix(format, rate, &mut up.clone(), N_EMBD, None).unwrap());
                    w
                }
                Format::V2 => pack_matrix(
                    format,
                    rate,
                    &mut gate.clone(),
                    N_EMBD,
                    Some(&mut up.clone()),
                )
                .unwrap(),
            };
            w.extend(pack_matrix(format, rate, &mut down.clone(), FF_EXP, None).unwrap());
            assert_eq!(w.len(), 3 * MATRIX / 512 * rate.tile());
            scratch.rows.copy_from_slice(&x);
            scratch.expert(format, rate, &w, MAX_BATCH);
            let mut aa = 0.;
            let mut ab = 0.;
            let mut bb = 0.;
            for (&a, &b) in exact.iter().zip(&scratch.rows) {
                let (a, b) = (a as f64, b as f64);
                aa += a * a;
                ab += a * b;
                bb += b * b;
            }
            ab / (aa * bb).sqrt()
        });
        println!("{rate:?} v1={v1:.8} v2={v2:.8}");
        assert!(v2 > v1);
    }
}

#[test]
fn signed_zero_rows() {
    for rate in RATES {
        let mut zeros = vec![0.; 4 * FF_EXP];
        let v1 = pack_matrix(Format::V1, rate, &mut zeros, FF_EXP, None).unwrap();
        let v2 = pack_matrix(Format::V2, rate, &mut zeros, FF_EXP, None).unwrap();
        assert_eq!(v1.len(), v2.len());
        for tile in v1.chunks_exact(rate.tile()) {
            assert_eq!(&tile[..8], &[0; 8]);
        }
        for tile in v2.chunks_exact(rate.tile()) {
            assert_eq!(&tile[..8], &[1, 0, 1, 128, 1, 0, 1, 128]);
        }
    }
}

#[cfg(qsa_asm)]
#[test]
fn packed_window_panels() {
    if !std::arch::is_aarch64_feature_detected!("dotprod") {
        return;
    }
    fn check<const M: usize>(seed: &mut u32, rate: Rate, tiles: usize) {
        let mut bytes = vec![0; 1 + tiles * rate.tile()];
        let w = &mut bytes[1..];
        let mut q = vec![[0; 32]; tiles * 4 * M];
        let mut factors = vec![0.; q.len()];
        for case in 0..64 {
            for tile in w.chunks_exact_mut(rate.tile()) {
                tile.fill_with(|| random(seed));
                for pair in tile[..8].as_chunks_mut::<2>().0 {
                    // Keep half scales finite, including signed zero and subnormals.
                    pair[1] &= 0xfb;
                }
                tile[..2].copy_from_slice(&[0u16, 0x8000, 1, 0x83ff][case % 4].to_le_bytes());
            }
            if case != 0 {
                q.as_flattened_mut().fill_with(|| random(seed) as i8);
            }
            factors.fill_with(|| random(seed) as i8 as f32 / 128.);
            factors[0] = [0., -0., f32::from_bits(1), -f32::from_bits(1)][case % 4];
            let expected = Scratch::dots::<M, true>(rate, w, &q, &factors, M);
            let actual = Scratch::dots::<M, false>(rate, w, &q, &factors, M);
            assert_eq!(
                actual.map(|v| v.map(f32::to_bits)),
                expected.map(|v| v.map(f32::to_bits)),
                "{rate:?} M={M} tiles={tiles} case={case}"
            );
        }
    }
    let mut seed = 49;
    for rate in RATES {
        for tiles in [4, 16] {
            check::<1>(&mut seed, rate, tiles);
            check::<2>(&mut seed, rate, tiles);
            check::<3>(&mut seed, rate, tiles);
            check::<4>(&mut seed, rate, tiles);
            check::<5>(&mut seed, rate, tiles);
            check::<6>(&mut seed, rate, tiles);
            check::<7>(&mut seed, rate, tiles);
            check::<8>(&mut seed, rate, tiles);
        }
    }
    // Empty batches issue no calls. Every tail uses only complete panels.
    for m in 0..=MAX_BATCH {
        let mut covered = 0;
        panels(m, |start, width| {
            assert_eq!(start, covered);
            assert!((1..=8).contains(&width));
            covered += width;
        });
        assert_eq!(covered, m);
    }
}

#[test]
fn first_shard_sidecar_priority() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model.v2-00001-of-00002.gguf");
    let legacy = model.with_extension("oxstq");
    let preferred = model.with_extension("oxqstq");
    assert_eq!(store::discover(&model).unwrap(), None);
    std::fs::write(&legacy, []).unwrap();
    assert_eq!(store::discover(&model).unwrap(), Some(legacy.clone()));
    assert!(check_mapped_fallback(&model).is_err());
    std::fs::write(&preferred, []).unwrap();
    assert_eq!(store::discover(&model).unwrap(), Some(preferred));
    std::fs::remove_file(legacy).unwrap();
    assert!(check_mapped_fallback(&model).is_err());
}

#[test]
fn clamped_fisher_reconstruction() {
    let mut seed = 7921;
    let mut matrix = || {
        (0..64 * 128)
            .map(|_| (random(&mut seed) as f32 - 127.5) / 128.)
            .collect::<Vec<_>>()
    };
    let (gate, up) = (matrix(), matrix());
    let mut rows = Vec::new();
    for (g, u) in gate
        .as_chunks::<128>()
        .0
        .iter()
        .zip(up.as_chunks::<128>().0)
    {
        for mut row in [*g, *u] {
            rotate(&mut row);
            rows.push(row);
        }
    }
    fisher::reconstruction(&rows, true, |rate, importance| {
        pack_weighted(
            Format::V2,
            rate,
            &mut gate.clone(),
            128,
            Some(&mut up.clone()),
            importance,
        )
        .unwrap()
    });
}

#[test]
fn fourth_bit_roundtrip() {
    let rate = Rate::ThreeAndHalf;
    let mut bytes = [0; 56];
    let mut seed = 1507;
    let x = [std::array::from_fn(|_| random(&mut seed) as i8)];
    let mut expected = [0; 4];
    for (row, sum) in expected.iter_mut().enumerate() {
        let src = std::array::from_fn(|_| random(&mut seed) as i8 as f32);
        let paths = search(rate, &src, 1., &mut bytes, row);
        for (lane, path) in paths.into_iter().enumerate() {
            let mut state = 0;
            for step in 0..8 {
                let choice = ((path >> (step * 4)) & 15) as usize;
                if step % 2 == 0 {
                    assert!(choice < 8);
                }
                let level = rate.levels()[2 * choice + state];
                *sum += i32::from(level) * i32::from(x[0][4 * step + lane]);
                state = choice & 1;
            }
        }
    }
    assert!(bytes[48..].iter().any(|&x| x != 0));
    let mut actual = [[0; 4]];
    dot(rate, &bytes, &x, &mut actual);
    assert_eq!(actual[0], expected);
    let mut weighted = vec![0.125; 4 * FF_EXP];
    let payload = pack_weighted(
        Format::V2,
        rate,
        &mut weighted,
        FF_EXP,
        None,
        Some(&[1.; 4]),
    )
    .unwrap();
    assert_eq!(payload.len(), 4 * 232);
}
