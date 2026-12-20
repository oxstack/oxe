//! Differential checks against the 4e77d922 scan, selection and single-head path.
//! Run ignored benchmarks in release mode with --nocapture and one test thread.
use super::*;

fn baseline(
    s: Shape,
    state: &mut [f32],
    heads: &mut [f32],
    mixed: &[f32],
    alpha: &Batch,
    beta: &Batch,
) {
    let rows = alpha.len();
    let n = s.heads * (4 * s.dk + 3 * s.dv);
    state
        .par_chunks_mut(s.dk * s.dv)
        .zip(heads.par_chunks_mut(rows * s.dv))
        .enumerate()
        .for_each(|(h, (state, output))| {
            for (t, (row, out)) in mixed
                .chunks_exact(n)
                .zip(output.chunks_exact_mut(s.dv))
                .enumerate()
            {
                let (qk, val) = row.split_at(4 * s.heads * s.dk);
                let mut keys = [[0.; crate::NANO.dk]; 4];
                for (key, index) in keys.iter_mut().zip([1, 2, 3, 0]) {
                    let x = &qk[(index * s.heads + h) * s.dk..][..s.dk];
                    let r = (dot(x, x) + 1e-6).sqrt().recip();
                    for (y, &v) in key.iter_mut().zip(x) {
                        *y = v * r;
                    }
                }
                decay_project(state, alpha[t][h], &keys[0], out);
                let mut diff = [0.; crate::NANO.dv];
                for i in 0..3 {
                    let j = i * s.heads + h;
                    for ((d, &p), v) in diff.iter_mut().zip(out.iter()).zip(&val[j * s.dv..]) {
                        *d = (v - p) * beta[t][j];
                    }
                    reflect_project(state, &keys[i], &diff, &keys[i + 1], out);
                }
                for x in out {
                    *x /= (s.dk as f32).sqrt();
                }
            }
        });
}

pub(crate) fn data(n: usize, mut seed: u32) -> Row {
    (0..n)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed as i32 as f32 / 2147483648.
        })
        .collect()
}

fn bits(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert_eq!(x.to_bits(), y.to_bits(), "at {i}: {x} vs {y}");
    }
}

fn sorted(mut ranked: Vec<(f32, usize)>, top: usize) -> Vec<usize> {
    ranked.select_nth_unstable_by(top, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut ids: Vec<_> = ranked[..top].iter().map(|v| v.1).collect();
    ids.sort_unstable();
    ids
}

fn select(n: usize, seed: u32, old: bool) -> Vec<usize> {
    if n <= 2048 {
        return (0..n).collect();
    }
    let ranked = data(n, seed)
        .into_iter()
        .enumerate()
        .map(|(i, x)| (x, i))
        .collect();
    if old {
        sorted(ranked, 2048)
    } else {
        top_ids(ranked, 2048)
    }
}

pub(crate) fn gdp_inputs(t: usize, s: Shape) -> (Row, Batch, Batch) {
    (
        data(t * s.heads * 704, 51),
        (0..t)
            .map(|i| vec![0.93 + (i % 6) as f32 * 0.01; s.heads])
            .collect(),
        (0..t)
            .map(|i| {
                data(s.heads * 3, i as u32 + 9)
                    .into_iter()
                    .map(f32::abs)
                    .collect()
            })
            .collect(),
    )
}

// Benchmark only. Include the cost of packing and restoring canonical state.
// Each head shares its normalized keys across 4 x 16 or 2 x 32 channels.
fn strip<const W: usize>(
    s: Shape,
    state: &mut [f32],
    heads: &mut [f32],
    mixed: &[f32],
    alpha: &Batch,
    beta: &Batch,
) {
    let rows = alpha.len();
    let n = s.heads * 704;
    state
        .par_chunks_mut(8192)
        .zip(heads.par_chunks_mut(rows * 64))
        .enumerate()
        .for_each(|(h, (state, output))| {
            let keys: Vec<_> = mixed
                .chunks_exact(n)
                .map(|row| normalized_keys(s, row, h))
                .collect();
            let pieces: Vec<_> = (0..64 / W)
                .into_par_iter()
                .map(|k| {
                    let mut st = vec![[0.; W]; 128];
                    for (r, src) in st.iter_mut().zip(state.as_chunks::<64>().0.iter()) {
                        r.copy_from_slice(&src[k * W..][..W]);
                    }
                    let mut dst = vec![[0.; W]; rows];
                    for (t, (keys, out)) in keys.iter().zip(&mut dst).enumerate() {
                        let val = &mixed[t * n + s.heads * 512..];
                        let mut sums = [-0.; W];
                        let a = alpha[t][h];
                        for (r, &v) in st.iter_mut().zip(&keys[0]) {
                            for j in 0..W {
                                r[j] *= a;
                                sums[j] += r[j] * v;
                            }
                        }
                        for i in 0..3 {
                            let idx = i * s.heads + h;
                            let mut d = [0.; W];
                            for j in 0..W {
                                d[j] = (val[idx * 64 + k * W + j] - sums[j]) * beta[t][idx];
                            }
                            sums = [-0.; W];
                            for ((r, &v), &q) in st.iter_mut().zip(&keys[i]).zip(&keys[i + 1]) {
                                for j in 0..W {
                                    r[j] += d[j] * v;
                                    sums[j] += r[j] * q;
                                }
                            }
                        }
                        for j in 0..W {
                            out[j] = sums[j] / 128f32.sqrt();
                        }
                    }
                    (st, dst)
                })
                .collect();
            for (k, (st, dst)) in pieces.into_iter().enumerate() {
                for (r, src) in state.as_chunks_mut::<64>().0.iter_mut().zip(st) {
                    r[k * W..][..W].copy_from_slice(&src);
                }
                for (r, src) in output.as_chunks_mut::<64>().0.iter_mut().zip(dst) {
                    r[k * W..][..W].copy_from_slice(&src);
                }
            }
        });
}

#[test]
#[ignore]
fn bench_gdp() {
    let s = crate::NANO;
    let (mixed, a, b) = gdp_inputs(512, s);
    let mut output = vec![0.; 24 * 64 * 512];
    let mut reference = None;
    for round in 0..6 {
        for method in 0..4 {
            let m = (round + method) % 4;
            let mut state = data(24 * 8192, 4);
            let now = Instant::now();
            for _ in 0..8 {
                match m {
                    0 => baseline(s, &mut state, &mut output, &mixed, &a, &b),
                    1 => scan(s, &mut state, &mut output, &mixed, &a, &b),
                    2 => strip::<16>(s, &mut state, &mut output, &mixed, &a, &b),
                    _ => strip::<32>(s, &mut state, &mut output, &mixed, &a, &b),
                }
                std::hint::black_box(&output);
            }
            let name = ["original", "norm4", "strip16", "strip32"][m];
            eprintln!("gdp {round} {name} {:?}", now.elapsed());
            let (y, st) = reference.get_or_insert_with(|| (output.clone(), state.clone()));
            bits(y, &output);
            bits(st, &state);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
#[ignore]
fn density() {
    let keys = data(4096 * 256, 7);
    let values = data(4096 * 256, 8);
    for n in [
        2064, 2304, 2368, 2400, 2432, 2464, 2496, 2528, 2560, 2816, 3072, 3328, 3584, 3840, 4096,
    ] {
        let ids = select(n, 7, false);
        for sparse in [false, true] {
            let mut times = vec![];
            for _ in 0..5 {
                let mut row = data(4096, 93);
                let now = Instant::now();
                for _ in 0..8 {
                    neon::attention(&mut row, &keys, &values, &ids, n, sparse);
                }
                std::hint::black_box(row);
                times.push(now.elapsed());
            }
            times.sort();
            eprintln!("{n} {sparse} {:?}", times[2]);
        }
    }
}

#[test]
fn gdp_wy_matches_reference() {
    let s = crate::NANO;
    for rows in [8, 9, 15, 16, 17, 32, 33, 64, 512] {
        let (mixed, a, b) = gdp_inputs(rows, s);
        let mut expected_state = data(s.heads * 8192, 313);
        let mut expected_out = vec![0.; s.heads * 64 * rows];
        baseline(s, &mut expected_state, &mut expected_out, &mixed, &a, &b);

        for wy_kind in [8usize, 16, 32] {
            let mut st = data(s.heads * 8192, 313);
            let mut out = vec![0.; s.heads * 64 * rows];
            match wy_kind {
                8 => gdp_wy::scan_wy::<8, 24>(s, &mut st, &mut out, &mixed, &a, &b),
                16 => gdp_wy::scan_wy::<16, 48>(s, &mut st, &mut out, &mixed, &a, &b),
                _ => gdp_wy::scan_wy::<32, 96>(s, &mut st, &mut out, &mixed, &a, &b),
            }
            let max_out = out
                .iter()
                .zip(&expected_out)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            let max_st = st
                .iter()
                .zip(&expected_state)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_out <= 1e-6 && max_st <= 1e-6,
                "C={wy_kind} rows={rows}: max_out={max_out:e} max_st={max_st:e}"
            );
        }
    }
    // Edge case: zero decay (alpha=0) and full Householder reflections (beta=2.0).
    let rows = 32;
    let (mixed, mut a, mut b) = gdp_inputs(rows, s);
    a[5].fill(0.0);
    a[15].fill(0.0);
    for row in &mut b {
        for v in row {
            *v = (*v * 2.0).min(2.0);
        }
    }
    let mut expected_state = data(s.heads * 8192, 999);
    let mut expected_out = vec![0.; s.heads * 64 * rows];
    baseline(s, &mut expected_state, &mut expected_out, &mixed, &a, &b);
    let mut st = data(s.heads * 8192, 999);
    let mut out = vec![0.; s.heads * 64 * rows];
    gdp_wy::scan_wy::<16, 48>(s, &mut st, &mut out, &mixed, &a, &b);
    let max_out = out
        .iter()
        .zip(&expected_out)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    let max_st = st
        .iter()
        .zip(&expected_state)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_out <= 1e-5 && max_st <= 1e-5,
        "edge alpha=0 beta=2: max_out={max_out:e} max_st={max_st:e}"
    );
}

#[test]
#[ignore]
fn bench_gdp_wy_4k() {
    let s = crate::NANO;
    let (mixed, a, b) = gdp_inputs(4096, s);
    let mut output = vec![0.; s.heads * 64 * 4096];
    let mut ref_out = output.clone();
    let mut ref_state = data(s.heads * 8192, 4);
    scan(s, &mut ref_state, &mut ref_out, &mixed, &a, &b);
    for round in 0..5 {
        for m in 0..4 {
            let mut state = data(s.heads * 8192, 4);
            let now = Instant::now();
            match m {
                0 => scan(s, &mut state, &mut output, &mixed, &a, &b),
                1 => gdp_wy::scan_wy::<8, 24>(s, &mut state, &mut output, &mixed, &a, &b),
                2 => gdp_wy::scan_wy::<16, 48>(s, &mut state, &mut output, &mixed, &a, &b),
                _ => gdp_wy::scan_wy::<32, 96>(s, &mut state, &mut output, &mixed, &a, &b),
            }
            let elapsed = now.elapsed();
            std::hint::black_box(&output);
            let max_out = output
                .iter()
                .zip(&ref_out)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            let name = ["scan_ref", "wy_c8", "wy_c16", "wy_c32"][m];
            eprintln!("gdp4k r{round} {name} {:?} max_err={max_out:e}", elapsed);
        }
    }
}

#[test]
fn gdp_bits() {
    let s = crate::NANO;
    for rows in (1..=8).chain([64, 512, 1024]) {
        let (mixed, a, b) = gdp_inputs(rows, s);
        let mut state = data(s.heads * 8192, 313);
        let mut expected = state.clone();
        let mut output = vec![0.; s.heads * 64 * rows];
        let mut reference = output.clone();
        baseline(s, &mut expected, &mut reference, &mixed, &a, &b);
        scan(s, &mut state, &mut output, &mixed, &a, &b);
        bits(&output, &reference);
        bits(&state, &expected);
    }
}

#[test]
fn bitmap_ties() {
    for n in [2049, 4096, 4097, 8257] {
        let all: Vec<_> = (0..n).rev().map(|i| (0., i)).collect();
        assert_eq!(top_ids(all, 2048), (0..2048).collect::<Vec<_>>());
        let ties: Vec<_> = (0..n)
            .rev()
            .map(|i| ([0., -0., 1., -1., f32::NAN][i % 5], i))
            .collect();
        assert_eq!(top_ids(ties.clone(), 2048), sorted(ties, 2048));
    }
}

#[test]
fn attention_bits() {
    let keys = data(4096 * 256, 15);
    let values = data(4096 * 256, 21);
    for n in [1, 17, 64, 512, 2048, 2049, 2500, 4096] {
        let ids = select(n, 21, false);
        assert_eq!(ids, select(n, 21, true));
        let query = data(4096, 17);
        let mut reference = query.clone();
        independent(crate::NANO, &mut reference, &keys, &values, &ids, n);
        let mut actual = query.clone();
        attend(crate::NANO, &mut actual, &keys, &values, &ids, n);
        bits(&actual, &reference);
        #[cfg(target_arch = "aarch64")]
        if n > 2048 {
            for sparse in [true, false] {
                let mut row = query.clone();
                neon::attention(&mut row, &keys, &values, &ids, n, sparse);
                bits(&row, &reference);
            }
        }
    }
}

#[test]
#[ignore]
fn bench_dsa() {
    let keys = data(4096 * 256, 15);
    let values = data(4096 * 256, 21);
    let input: Batch = (0..512).map(|i| data(4096, i + 17)).collect();
    let mut reference = Vec::new();
    for old in [true, false, false, true, true, false] {
        let mut q = input.clone();
        let mut elapsed = std::time::Duration::ZERO;
        for base in (1..=4096).step_by(512) {
            let now = Instant::now();
            let ids: Vec<_> = (base..base + 512)
                .into_par_iter()
                .map(|n| select(n, n as u32, old))
                .collect();
            q.par_iter_mut().enumerate().for_each(|(t, row)| {
                let f = if old { independent } else { attend };
                f(crate::NANO, row, &keys, &values, &ids[t], base + t);
            });
            elapsed += now.elapsed();
            if reference.len() < base {
                reference.extend(q.clone());
            } else {
                for (actual, expected) in q.iter().zip(&reference[base - 1..]) {
                    bits(actual, expected);
                }
            }
        }
        eprintln!("dsa old={old} {elapsed:?}");
    }
}
