//! Synthetic full-width Nano tests, compiled as a graph child to exercise
//! the actual cache packers and an independent original-space CPU attention.
use super::*;
use crate::{
    metal::dsa::{self, Diagnostics},
    tq4, KvMode, NANO,
};

fn supported() -> bool {
    unsafe extern "C" {
        fn nemo_dsa_supported() -> bool;
    }
    // SAFETY: this only queries Metal device availability, with no borrowed data.
    unsafe { nemo_dsa_supported() }
}

fn fixture(mode: KvMode, n: usize, m: usize) -> (Kv, Batch, Batch, Batch) {
    let mut seed = 314159u32;
    let mut fill = |x: &mut [f32]| {
        for v in x {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            *v = (seed as i32) as f32 / (1u32 << 30) as f32;
        }
    };
    let mut kv = Kv::new(mode);
    kv.reserve(NANO, n).unwrap();
    for _ in 0..n {
        let mut data = [0.; 640];
        fill(&mut data);
        let (index, row) = data.split_at(128);
        match mode {
            KvMode::F16 => {
                kv.index.extend(index.iter().copied().map(f16::from_f32));
                kv.rows.extend(row.iter().copied().map(f16::from_f32));
            }
            KvMode::Fp8 => {
                pack_index(&mut kv.index, index);
                for x in row.as_chunks::<256>().0 {
                    pack_head(&mut kv.rows, x)
                }
            }
            KvMode::Tq4 => {
                tq4::pack_vec_words(&mut kv.index, index);
                for x in row.as_chunks::<256>().0 {
                    tq4::pack_vec_words(&mut kv.rows, x)
                }
            }
        }
    }
    let mut batch = |d| {
        (0..m)
            .map(|_| {
                let mut x = vec![0.; d];
                fill(&mut x);
                x
            })
            .collect()
    };
    (kv, batch(4096), batch(512), batch(4))
}

fn cpu_ids(kv: &Kv, n: usize, iq: &[f32], proj: &[f32]) -> Vec<usize> {
    let norm = 512f32.sqrt();
    let mut scores = vec![0.; n];
    if kv.mode == KvMode::Tq4 {
        let mut dots = vec![0.; n];
        for (query, &p) in iq.as_chunks::<128>().0.iter().zip(proj) {
            let mut rot = [0.; 128];
            tq4::rotate_query(query, &mut rot);
            tq4::qk_dots(&rot, tq4::words_as_bytes(&kv.index), n, 2, 68, &mut dots);
            for (s, &v) in scores.iter_mut().zip(&dots) {
                *s += v.max(0.) * (p * norm.recip());
            }
        }
    } else {
        scores
            .par_iter_mut()
            .zip(kv.index.par_chunks_exact(kv.index_words(128)))
            .for_each(|(s, src)| {
                let mut k = [0.; 128];
                if kv.mode == KvMode::Fp8 {
                    unpack_index(src, &mut k)
                } else {
                    widen(src, &mut k)
                }
                *s = iq
                    .as_chunks::<128>()
                    .0
                    .iter()
                    .zip(proj)
                    .map(|(x, p)| dot(x, &k).max(0.) * (p / norm))
                    .sum();
            });
    }
    top_ids(
        scores
            .into_iter()
            .enumerate()
            .map(|(i, s)| (s, i))
            .collect(),
        2048,
    )
}

fn check(mode: KvMode, n: usize, m: usize, bench: bool) {
    let (kv, q, iq, proj) = fixture(mode, n, m);

    let mut ids = vec![0; m * 2048];
    let output = dsa::run(
        &kv,
        NANO,
        &q,
        &iq,
        &proj,
        Diagnostics {
            ids: Some(&mut ids),
            ..Default::default()
        },
    )
    .expect("Metal DSA dispatch");
    let mut error = 0f32;
    for t in 0..m {
        let expected = cpu_ids(&kv, n - m + 1 + t, &iq[t], &proj[t]);
        for (j, &id) in expected.iter().enumerate() {
            assert_eq!(
                ids[t * 2048 + j] as usize,
                id,
                "{mode:?} {n} query {t} rank {j}"
            );
        }
        let w = kv.words(256);
        let mut selected = vec![0f32; 2048 * 512];
        for (dst, i) in selected.as_chunks_mut::<512>().0.iter_mut().zip(expected) {
            for (x, src) in dst
                .as_chunks_mut::<256>()
                .0
                .iter_mut()
                .zip(kv.rows[i * 2 * w..].chunks_exact(w))
            {
                match mode {
                    KvMode::Tq4 => tq4::unpack_vec_words(src, x),
                    KvMode::Fp8 => unpack_head(src, x),
                    KvMode::F16 => widen(src, x),
                }
            }
        }
        for (head, out) in q[t]
            .as_chunks::<256>()
            .0
            .iter()
            .zip(output[t].as_chunks::<256>().0.iter())
        {
            let mut scores: Vec<_> = selected
                .as_chunks::<512>()
                .0
                .iter()
                .map(|row| dot(head, &row[..256]) / 16.)
                .collect();
            softmax(&mut scores);
            let mut cpu = [0.; 256];
            for (row, p) in selected.as_chunks::<512>().0.iter().zip(scores) {
                add_value(&mut cpu, p, &row[256..]);
            }
            for (a, b) in cpu.into_iter().zip(out) {
                assert!(a.is_finite() && b.is_finite());
                error = error.max((a - b).abs());
            }
        }
    }
    assert!(error <= 1e-4, "{mode:?} {n} {m} error {error}");
    eprintln!(
        "{mode:?} n={n} m={m} IDs={} exact max_abs={error:e}",
        ids.len()
    );
    if bench {
        let mut samples = [[0.; 11]; 4];
        for i in 0..13 {
            let mut times = [0.; 3];
            let split = dsa::run(
                &kv,
                NANO,
                &q,
                &iq,
                &proj,
                Diagnostics {
                    times: Some(&mut times),
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(split, output);
            let start = Instant::now();
            let fused = dsa::run(&kv, NANO, &q, &iq, &proj, Diagnostics::default()).unwrap();
            let wall = start.elapsed().as_secs_f64() * 1000.;
            assert_eq!(fused, output);
            if i >= 2 {
                for (dst, v) in samples.iter_mut().zip(times.into_iter().chain([wall])) {
                    dst[i - 2] = v;
                }
            }
        }
        let [index, radix, mqa, wall] = samples.map(|mut s| {
            s.sort_by(f64::total_cmp);
            s[5]
        });
        eprintln!(
            "BENCH {mode:?} {n} {m} {index:.4} {radix:.4} {mqa:.4} {wall:.4} {:.4}",
            wall * 8.
        );
    }
}

#[test]
fn nano_metal_dsa_parity() {
    if !supported() {
        return;
    }
    check(KvMode::Tq4, 2051, 2, false);
    check(KvMode::F16, 3073, 3, false);
    for mode in [KvMode::F16, KvMode::Fp8, KvMode::Tq4] {
        check(mode, 4099, 4, false);
    }
}

#[test]
fn cutoff_ties_and_causality() {
    if !supported() {
        return;
    }
    for n in [16384, 65536, 131072, 262144, 524288] {
        let (mut kv, q, iq, proj) = fixture(KvMode::Tq4, 1, 4);
        kv.rows.resize(n * 136, f16::ZERO);
        kv.index.resize(n * 34, f16::ZERO);
        let scores: Vec<_> = (0..4 * n)
            .map(|j| {
                let i = j % n;
                if i >= n - 4 {
                    return f32::INFINITY;
                }
                match j / n {
                    0 => [0., -0., f32::NAN, -1.][i % 4],
                    1 => f32::NAN,
                    2 => -((i % 513) as f32),
                    _ => {
                        if i.is_multiple_of(317) {
                            1.
                        } else {
                            0.
                        }
                    }
                }
            })
            .collect();
        let mut ids = vec![0; 8192];
        dsa::run(
            &kv,
            NANO,
            &q,
            &iq,
            &proj,
            Diagnostics {
                ids: Some(&mut ids),
                scores: Some(&scores),
                times: None,
            },
        )
        .unwrap();
        for t in 0..4 {
            let ranked = scores[t * n..t * n + n - 3 + t]
                .iter()
                .enumerate()
                .map(|(i, &x)| {
                    (
                        if x.is_nan() {
                            f32::NEG_INFINITY
                        } else if x == 0. {
                            0.
                        } else {
                            x
                        },
                        i,
                    )
                })
                .collect();
            let expected = top_ids(ranked, 2048);
            assert!(ids[t * 2048..][..2048]
                .iter()
                .map(|&x| x as usize)
                .eq(expected));
        }
    }
}

#[test]
#[ignore = "full synthetic Metal benchmark, run with --release --ignored --nocapture"]
fn nano_metal_dsa_bench() {
    for mode in [KvMode::Tq4, KvMode::Fp8, KvMode::F16] {
        for n in [16384, 65536, 131072, 262144, 524288] {
            for m in [1, 4] {
                check(mode, n, m, true)
            }
        }
    }
}
