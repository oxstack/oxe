//! Dense FA-off attention for one KV head. Caller supplies one immutable,
//! authorized prefix (same generation, model, adapter, positions, RoPE, mask
//! and precision). No lookup, queue, cache persistence or implicit matching.
//! Output is before gating. The standalone scan uses FP16 QK. The live tile also supports FP32 QK.

#[cfg(target_arch = "aarch64")]
use kernels_sys::ffi;

#[derive(Clone, Copy, Default)]
pub struct Kv<'a> {
    /// Binary16 [position, dimension].
    pub k: &'a [u16],
    /// Binary16 [dimension, position], tightly packed.
    pub vt: &'a [u16],
}

impl Kv<'_> {
    fn len(self, d: usize) -> Option<usize> {
        (self.k.len() == self.vt.len() && self.k.len().is_multiple_of(d))
            .then_some(self.k.len() / d)
    }
}

// y consists of 1..=8 consecutive rows of x.len() halves.
fn dots(x: &[u16], y: &[u16], lanes: usize) -> [f32; 8] {
    let n = x.len();
    assert!(n > 0 && n <= 32768 && n.is_multiple_of(32) && lanes <= 8 && y.len() == lanes * n);
    let mut out = [0.; 8];
    #[cfg(target_arch = "aarch64")]
    // SAFETY: sizes and alignment of all rows and output checked above. No tail.
    unsafe {
        if lanes == 8 {
            ffi::oxe_cohort_dot8(x.as_ptr(), y.as_ptr(), n as i32, out.as_mut_ptr());
        } else {
            ffi::oxe_dot_f16_tile(
                n as i32,
                x.as_ptr(),
                n as i64,
                1,
                y.as_ptr(),
                n as i64,
                lanes as i32,
                out.as_mut_ptr(),
                1,
                1,
                std::ptr::null(),
            );
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        use crate::dflash::{f16_bits_to_f32 as f, f32_to_f16_bits as h};
        let round = |v| f(h(v));
        let mut acc = [[0f32; 32]; 8];
        for (i, &key) in x.iter().enumerate() {
            let k = f(key);
            for j in 0..lanes {
                let a = &mut acc[j][i % 32];
                *a = round(k.mul_add(f(y[j * n + i]), *a));
            }
        }
        for j in 0..lanes {
            let a = &mut acc[j];
            for width in [16, 8] {
                for i in 0..width {
                    a[i] = round(a[i] + a[i + width]);
                }
            }
            for i in 0..4 {
                a[i] += a[i + 4];
            }
            out[j] = (a[0] + a[1]) + (a[2] + a[3]);
        }
    }
    out
}

/// Queries and result are [group head, continuation, dimension]. Up to 32K
/// total positions per lane, bounding score + probability storage to 24 MiB.
/// None means ineligible. Fall back to individual scans.
pub fn scan(d: usize, scale: f32, prefix: Kv<'_>, tails: &[Kv<'_>], q: &[u16]) -> Option<Vec<f32>> {
    let group = match d {
        128 => 16,
        256 => 8,
        _ => return None,
    };
    let lanes = tails.len();
    if !(1..=8).contains(&lanes) || !scale.is_finite() || q.len() != group * lanes * d {
        return None;
    }
    let shared = prefix.len(d)?;
    let mut lengths = Vec::with_capacity(lanes);
    for tail in tails {
        let n = shared.checked_add(tail.len(d)?)?;
        if !(1..=32768).contains(&n) {
            return None;
        }
        lengths.push(n);
    }
    let stride = lengths.iter().max()?.next_multiple_of(32);
    let mut scores = vec![0.; group * lanes * stride];
    let mut row = vec![0u16; stride.max(d)];
    // Stage a cache row once, then consume it for every group before eviction.
    for (p, key) in prefix.k.chunks_exact(d).enumerate() {
        row[..d].copy_from_slice(key);
        for (g, queries) in q.chunks_exact(lanes * d).enumerate() {
            let s = dots(&row[..d], queries, lanes);
            for j in 0..lanes {
                scores[(g * lanes + j) * stride + p] = s[j];
            }
        }
    }
    let mut probs = vec![0u16; scores.len()];
    let mut wp = vec![0.; stride];
    let mut dp = vec![0.; stride];
    for (c, queries) in q.chunks_exact(d).enumerate() {
        let j = c % lanes;
        let n = lengths[j];
        let s = &mut scores[c * stride..][..stride];
        for (i, key) in tails[j].k.chunks_exact(d).enumerate() {
            s[shared + i] = dots(key, queries, 1)[0];
        }
        let p = &mut probs[c * stride..][..stride];
        #[cfg(target_arch = "aarch64")]
        // SAFETY: all four buffers have stride elements, n <= stride <= 32768.
        unsafe {
            ffi::oxe_attn_softmax_row_f16(
                s.as_ptr(),
                (n - 1) as i32,
                stride as i32,
                scale,
                wp.as_mut_ptr(),
                dp.as_mut_ptr(),
                p.as_mut_ptr(),
                stride as i32,
            );
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            // Stub hosts have no ggml exp kernel. Keep each lane's scalar order.
            for i in 0..n {
                wp[i] = s[i] * scale;
            }
            let m = wp[..n].iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0f64;
            for i in 0..n {
                dp[i] = (wp[i] - m).exp();
                sum += dp[i] as f64;
            }
            for i in 0..n {
                p[i] = crate::dflash::f32_to_f16_bits(dp[i] * (1. / sum) as f32);
            }
        }
    }
    let mut out = vec![0.; q.len()];
    row.fill(0);
    for i in 0..d {
        row[..shared].copy_from_slice(&prefix.vt[i * shared..][..shared]);
        if shared == *lengths.iter().max()? {
            for (g, p) in probs.chunks_exact(lanes * stride).enumerate() {
                let values = dots(&row[..stride], p, lanes);
                for j in 0..lanes {
                    out[(g * lanes + j) * d + i] = values[j];
                }
            }
        } else {
            // Append private values without splitting or rounding a partial dot.
            for (j, tail) in tails.iter().enumerate() {
                let t = lengths[j] - shared;
                row[shared..shared + t].copy_from_slice(&tail.vt[i * t..][..t]);
                let padded = lengths[j].next_multiple_of(32);
                row[lengths[j]..padded].fill(0);
                for g in 0..group {
                    let c = g * lanes + j;
                    out[c * d + i] = dots(&row[..padded], &probs[c * stride..][..padded], 1)[0];
                }
            }
        }
    }
    Some(out)
}

#[cfg(test)]
#[expect(clippy::items_after_test_module)]
mod tests {
    use super::*;

    fn data(n: usize, mut seed: u32) -> Vec<u16> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                crate::dflash::f32_to_f16_bits((seed as i32 as f32) * 2.0f32.powi(-32))
            })
            .collect()
    }

    #[test]
    fn independent_scans() {
        for (d, group) in [(128, 16), (256, 8)] {
            for (lanes, n, private) in [(8, 65, false), (8, 31, true), (3, 32, true), (1, 1, false)]
            {
                let k = data(n * d, 1);
                let v = data(n * d, 2);
                let q = data(lanes * group * d, 3);
                let tk = data(lanes * 6 * d, 4);
                let tv = data(lanes * 6 * d, 5);
                let tails: Vec<_> = (0..lanes)
                    .map(|j| {
                        let len = if private { j * 5 * d } else { 0 };
                        Kv {
                            k: &tk[..len],
                            vt: &tv[..len],
                        }
                    })
                    .collect();
                let scale = 1. / (d as f32).sqrt();
                let got = scan(d, scale, Kv { k: &k, vt: &v }, &tails, &q).unwrap();
                for (j, tail) in tails.iter().enumerate() {
                    let keys = [k.as_slice(), tail.k].concat();
                    let mut vt = Vec::new();
                    let t = tail.k.len() / d;
                    for i in 0..d {
                        vt.extend_from_slice(&v[i * n..][..n]);
                        vt.extend_from_slice(&tail.vt[i * t..][..t]);
                    }
                    let query: Vec<_> = q
                        .chunks_exact(d)
                        .skip(j)
                        .step_by(lanes)
                        .flatten()
                        .copied()
                        .collect();
                    let single =
                        scan(d, scale, Kv { k: &keys, vt: &vt }, &[Kv::default()], &query).unwrap();
                    for g in 0..group {
                        for i in 0..d {
                            assert_eq!(
                                got[(g * lanes + j) * d + i].to_bits(),
                                single[g * d + i].to_bits(),
                                "d={d} n={n} lane={j} head={g} dim={i}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rejects_invalid_inputs() {
        let q = vec![0; 2048];
        let empty = Kv::default();
        assert!(scan(128, 1., empty, &[empty], &q).is_none());
        assert!(scan(128, 1., Kv { k: &q, vt: &[] }, &[empty], &q).is_none());
        assert!(scan(128, 1., empty, &[empty; 9], &q).is_none());
        assert!(scan(0, 1., empty, &[empty], &q).is_none());
    }

    // Incumbent dense FA-off kernels, one full tile per stage. This avoids
    // sharing the candidate's loop structure or its K/V staging.
    #[cfg(target_arch = "aarch64")]
    fn tiled(d: usize, prefix: Kv<'_>, q: &[u16], scale: f32) -> Vec<f32> {
        let n = prefix.len(d).unwrap();
        let cols = q.len() / d;
        assert!(n.is_multiple_of(32) && n <= 32768 && cols <= 128 && cols * d == q.len());
        let mut scores = vec![0.; n * cols];
        let mut p = vec![0; n * cols];
        let mut wp = vec![0.; n];
        let mut dp = vec![0.; n];
        let mut out = vec![0.; q.len()];
        // SAFETY: test matrices are tightly packed, sizes checked above.
        unsafe {
            ffi::oxe_dot_f16_tile(
                d as i32,
                prefix.k.as_ptr(),
                d as i64,
                n as i32,
                q.as_ptr(),
                d as i64,
                cols as i32,
                scores.as_mut_ptr(),
                1,
                n as i64,
                std::ptr::null(),
            );
            for c in 0..cols {
                ffi::oxe_attn_softmax_row_f16(
                    scores[c * n..].as_ptr(),
                    n as i32 - 1,
                    n as i32,
                    scale,
                    wp.as_mut_ptr(),
                    dp.as_mut_ptr(),
                    p[c * n..].as_mut_ptr(),
                    n as i32,
                );
            }
            ffi::oxe_dot_f16_tile(
                n as i32,
                prefix.vt.as_ptr(),
                n as i64,
                d as i32,
                p.as_ptr(),
                n as i64,
                cols as i32,
                out.as_mut_ptr(),
                1,
                d as i64,
                std::ptr::null(),
            );
        }
        out
    }

    #[cfg(target_arch = "aarch64")]
    fn compare_tiled(n: usize, runs: usize) {
        use std::time::Instant;
        for d in [128usize, 256] {
            let k = data(n * d, 21);
            let v = data(n * d, 22);
            let prefix = Kv { k: &k, vt: &v };
            let q = data(8 * 2048, 23);
            let scale = 1. / (d as f32).sqrt();
            let queries: Vec<Vec<u16>> = (0..8)
                .map(|j| {
                    q.chunks_exact(d)
                        .skip(j)
                        .step_by(8)
                        .flatten()
                        .copied()
                        .collect()
                })
                .collect();
            let mut samples = [vec![], vec![], vec![]];
            for run in 0..runs {
                let start = Instant::now();
                let serial: Vec<_> = queries
                    .iter()
                    .map(|query| tiled(d, prefix, query, scale))
                    .collect();
                samples[0].push(start.elapsed().as_micros());
                let start = Instant::now();
                let batch = tiled(d, prefix, &q, scale);
                samples[1].push(start.elapsed().as_micros());
                let start = Instant::now();
                let got = scan(d, scale, prefix, &[Kv::default(); 8], &q).unwrap();
                samples[2].push(start.elapsed().as_micros());
                for (i, &x) in got.iter().enumerate() {
                    let expected = serial[i / d % 8][i / (8 * d) * d + i % d].to_bits();
                    assert_eq!(batch[i].to_bits(), expected);
                    assert_eq!(x.to_bits(), expected, "run={run} d={d} i={i}");
                }
            }
            let [serial, batch, cohort] = samples.map(|mut v| {
                v.sort_unstable();
                v[runs / 2]
            });
            eprintln!("median_us n={n} d={d} serial={serial} batch={batch} cohort={cohort}");
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn matches_ggml_tiles() {
        compare_tiled(256, 1);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    #[ignore = "live silicon timing"]
    fn bench_cohort() {
        compare_tiled(16384, 7);
    }
}

/// Live, strided variant of the dense scan. The engine supplies its existing
/// score/probability arena so there is no per-layer packed KV allocation.
///
/// # Safety
/// x holds rows contiguous vectors of width n, y holds cols at stride ys.
/// Output strides must address disjoint writable elements for the entire tile.
/// All dimensions must fit i32 and n must be a positive multiple of 32.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn tile(
    fp32: bool,
    n: usize,
    x: *const u16,
    rows: usize,
    y: *const u16,
    ys: usize,
    cols: usize,
    out: *mut f32,
    rs: usize,
    cs: usize,
) {
    #[cfg(target_arch = "aarch64")]
    if !fp32 && rows == 1 && cs == 1 && cols.is_multiple_of(8) {
        for col in (0..cols).step_by(8) {
            // SAFETY: each call consumes eight complete rows at the supplied stride.
            unsafe {
                ffi::oxe_cohort_dot8_strided(x, y.add(col * ys), n as i32, ys as i64, out.add(col));
            }
        }
        return;
    }
    let dot = if fp32 {
        kernels_sys::ffi::oxe_dot_f16_tile_f32
    } else {
        kernels_sys::ffi::oxe_dot_f16_tile
    };
    dot(
        n as i32,
        x,
        n as i64,
        rows as i32,
        y,
        ys as i64,
        cols as i32,
        out,
        rs as i64,
        cs as i64,
        std::ptr::null(),
    );
}
