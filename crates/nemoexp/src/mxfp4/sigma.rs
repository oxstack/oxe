//! Experimental local MXFP4 decode. The compact path uses the actual
//! quantized activation, including its per-block multiplier.
use super::*;
use crate::stats::Stats;

pub(crate) fn tail_norms(up: &[u8], k: usize) -> Vec<f32> {
    let stride = k / 32 * 17;
    up.chunks_exact(stride)
        .map(|row| {
            let mut sum = 0f64;
            for b in row[stride / 2..].as_chunks::<17>().0 {
                let squares: i32 = b[1..]
                    .iter()
                    .map(|&v| {
                        let a = i32::from(LUT[(v & 15) as usize]);
                        let b = i32::from(LUT[(v >> 4) as usize]);
                        a * a + b * b
                    })
                    .sum();
                sum += f64::from(squares) * f64::from(scale(b[0])).powi(2);
            }
            sum.sqrt() as f32
        })
        .collect()
}

pub(crate) fn enabled(sigma: f32, b: usize, nt: usize, stats: &Stats) -> bool {
    // The checked 40-block Nano descriptor has edge MoEs at 3 and 37.
    sigma > 0.
        && sigma.is_finite()
        && stats.fast_sigma
        && !stats.prefilling
        && (1..=16).contains(&nt)
        && (4..37).contains(&b)
}

// Stable order within each shared expert preserves panel packing and token order.
// Decode has ten routes per token, with at most sixteen tokens here.
pub(crate) fn partition(order: &mut [usize], ids: &[usize]) -> usize {
    let mut shared = [0; 160];
    let (mut single, mut n) = (0, 0);
    let mut i = 0;
    while i < order.len() {
        let start = i;
        i += 1;
        while i < order.len() && ids[order[start]] == ids[order[i]] {
            i += 1;
        }
        if i == start + 1 {
            order[single] = order[start];
            single += 1;
        } else {
            shared[n..n + i - start].copy_from_slice(&order[start..i]);
            n += i - start;
        }
    }
    order[single..].copy_from_slice(&shared[..n]);
    single
}

pub(crate) fn tail(x: &Input<'_>) -> f64 {
    let sum = if x.blocks.is_empty() {
        x.x[x.x.len() / 2..]
            .iter()
            .map(|&v| f64::from(v).powi(2))
            .sum::<f64>()
    } else {
        x.blocks[x.blocks.len() / 2..]
            .iter()
            .map(|b| {
                f64::from(b.scale).powi(2)
                    * b.values.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>()
            })
            .sum()
    };
    sum.sqrt()
}

#[derive(Default, Clone, Copy)]
pub(crate) struct Counts {
    pruned: usize,
    cs: usize,
}
impl Counts {
    pub fn record(self, stats: &mut Stats, n: usize) {
        stats.w1_sigma_rows_total += n as u64;
        stats.w1_sigma_rows_pruned += self.pruned as u64;
        stats.w1_sigma_exact_cs_pruned += self.cs as u64;
    }
}

#[inline]
fn partial(row: &[u8], x: &Input<'_>, start: usize, acc: &mut [f32; 4]) {
    for (i, b) in row.as_chunks::<17>().0.iter().enumerate() {
        if x.blocks.is_empty() {
            let values = &x.x[(start + i) * 32..][..32];
            for j in 0..32 {
                acc[j % 4] += dequant(b[0], nibble(b, j)) * values[j]
            }
        } else {
            let v = &x.blocks[start + i];
            acc[0] += (integer_dot(b, &v.values) as f32 * scale(b[0])) * v.scale;
        }
    }
}
fn reduce([a, b, c, d]: [f32; 4]) -> f32 {
    (a + b) + (c + d)
}

#[cfg(nemo_block_asm)]
fn half(rows: [&[u8]; 4], x: &[crate::q8::Block], acc: &mut [f32; 4]) {
    unsafe extern "C" {
        fn nemo_mx_up_sigma_half(
            w: *const *const u8,
            x: *const crate::q8::Block,
            bytes: usize,
            y: *mut f32,
        );
    }
    let bytes = x.len() * 17;
    assert!(bytes > 0 && rows.iter().all(|r| r.len() >= bytes));
    let ptrs = rows.map(<[u8]>::as_ptr);
    // SAFETY: caller checks dotprod. Four complete rows, one block per
    // 17 bytes and four distinct writable sums live through the call.
    unsafe { nemo_mx_up_sigma_half(ptrs.as_ptr(), x.as_ptr(), bytes, acc.as_mut_ptr()) }
}

#[cfg(nemo_block_asm)]
fn compact(
    up: &[u8],
    norms: &[f32],
    x: &Input<'_>,
    rem: f64,
    factor: f64,
    out: &mut [f32],
) -> (Counts, usize, [u64; 64]) {
    let mut mask = [0u64; 64];
    let mut c = Counts::default();
    let mut active = 0;
    let (head, tail) = x.blocks.split_at(x.blocks.len() / 2);
    let stride = x.blocks.len() * 17;
    let row = |i: usize| &up[i * stride..][..stride];
    let mut pending = [0usize; 4];
    let mut sums = [0.; 4];
    let mut n = 0;
    for i in (0..out.len()).step_by(4) {
        let mut acc = [0.; 4];
        half(std::array::from_fn(|j| row(i + j)), head, &mut acc);
        for (j, v) in acc.into_iter().enumerate() {
            let r = i + j;
            let p = f64::from(v);
            let bound = rem * f64::from(norms[r]);
            let cs = p < -bound - (0.0001 * (bound + p.abs()) + 1e-40);
            if p.is_finite() && (cs || p < -factor * bound) {
                mask[r / 64] |= 1 << (r % 64);
                out[r] = 0.;
                c.pruned += 1;
                c.cs += usize::from(cs);
            } else {
                pending[n] = r;
                sums[n] = v;
                n += 1;
            }
            if n == 4 || (n > 0 && r + 1 == out.len()) {
                half(pending.map(|idx| &row(idx)[stride / 2..]), tail, &mut sums);
                for k in 0..n {
                    let y = squared_relu(sums[k]);
                    out[pending[k]] = y;
                    active += usize::from(y > 0.);
                }
                n = 0;
            }
        }
    }
    (c, active, mask)
}

pub(crate) fn run(
    up: &[u8],
    norms: &[f32],
    x: &Input<'_>,
    rem: f64,
    sigma: f32,
    out: &mut [f32],
) -> Counts {
    let stride = up.len() / out.len();
    let factor = f64::from(sigma) / ((stride / 34 * 32) as f64).sqrt();
    assert!(out.len() <= 4096);
    let mut mask = [0u64; 64];
    #[cfg(nemo_block_asm)]
    if !x.blocks.is_empty()
        && stride == x.blocks.len() * 17
        && stride.is_multiple_of(34)
        && out.len().is_multiple_of(4)
        && std::arch::is_aarch64_feature_detected!("dotprod")
    {
        let (counts, active, mask) = compact(up, norms, x, rem, factor, out);
        return rescue(up, stride, x, out, counts, active, mask);
    }
    let mut counts = Counts::default();
    let mut active = 0;
    for (r, ((row, &norm), y)) in up
        .chunks_exact(stride)
        .zip(norms)
        .zip(out.iter_mut())
        .enumerate()
    {
        let (head, tail) = row.split_at(stride / 2);
        let mut acc = [0.; 4];
        partial(head, x, 0, &mut acc);
        let p = f64::from(reduce(acc));
        let bound = rem * f64::from(norm);
        // Include accumulation and norm rounding headroom before counting a
        // deterministic skip. Ambiguous rows only qualify statistically.
        let margin =
            0.0001 * (bound + acc.iter().map(|&v| f64::from(v).abs()).sum::<f64>()) + 1e-40;
        let cs = p < -bound - margin;
        if p.is_finite() && (cs || p < -factor * bound) {
            *y = 0.;
            mask[r / 64] |= 1 << (r % 64);
            counts.pruned += 1;
            counts.cs += usize::from(cs);
        } else {
            partial(tail, x, stride / 34, &mut acc);
            *y = squared_relu(reduce(acc));
            active += usize::from(*y > 0.);
        }
    }
    rescue(up, stride, x, out, counts, active, mask)
}

fn rescue(
    up: &[u8],
    stride: usize,
    x: &Input<'_>,
    out: &mut [f32],
    counts: Counts,
    active: usize,
    mask: [u64; 64],
) -> Counts {
    // A weak expert must keep all its genuine positives. Never synthesize
    // nonzero activations for an intrinsically silent expert.
    if active < 32 && counts.pruned != 0 {
        for (word, mut bits) in mask.into_iter().enumerate() {
            while bits != 0 {
                let i = word * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                up_rows(
                    &up[i * stride..][..stride],
                    stride,
                    &[x],
                    &mut [&mut out[i..=i]],
                );
            }
        }
        return Counts::default();
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oxmx4z::{
        tests::{fixture, parity, random},
        Record,
    };

    #[cfg(nemo_block_asm)]
    #[test]
    fn sigma_half_matches_integer_reference() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        for n in [1, 2, 3, 12, 13, 48] {
            let values: Vec<_> = (0..n * 64).map(|i| ((i * 23) % 149) as f32 - 72.).collect();
            let input = Input::new(&values, true);
            let up: Vec<u8> = (0..4 * n * 34)
                .map(|i| {
                    if i % 17 == 0 {
                        119 + (i % 14) as u8
                    } else {
                        (i * 113) as u8
                    }
                })
                .collect();
            let mut acc = [0.; 4];
            let mut reference = [0.; 4];
            for part in 0..2 {
                let rows: [&[u8]; 4] =
                    std::array::from_fn(|r| &up[(2 * r + part) * n * 17..][..n * 17]);
                let x = &input.blocks[part * n..][..n];
                half(rows, x, &mut acc);
                for (v, row) in reference.iter_mut().zip(rows) {
                    for (b, q) in row.as_chunks::<17>().0.iter().zip(x) {
                        *v += (integer_ref(b, &q.values) as f32 * scale(b[0])) * q.scale;
                    }
                }
                assert_eq!(acc.map(f32::to_bits), reference.map(f32::to_bits));
            }
        }
    }

    #[test]
    fn shared_experts_stay_grouped() {
        let mut ranks = [0, 1, 2, 3, 4, 5, 6];
        assert_eq!(partition(&mut ranks, &[0, 0, 1, 2, 2, 2, 3]), 2);
        assert_eq!(ranks, [2, 6, 0, 1, 3, 4, 5]);
    }

    #[test]
    fn phase_and_layer_guards() {
        let mut stats = Stats::default();
        assert!(!enabled(4., 4, 1, &stats));
        stats.fast_sigma = true;
        assert!(enabled(4., 4, 16, &stats));
        for b in [0, 3, 37, 40] {
            assert!(!enabled(4., b, 1, &stats))
        }
        for n in [0, 17, 24] {
            assert!(!enabled(4., 4, n, &stats))
        }
        for v in [0., -1., f32::NAN, f32::INFINITY] {
            assert!(!enabled(v, 4, 1, &stats))
        }
        stats.prefilling = true;
        assert!(!enabled(4., 4, 1, &stats));
    }
    #[test]
    fn cs_bitwise_and_floor() {
        let mut up = vec![0; 64 * 34];
        let x = [1.; 64];
        for compact in [false, true] {
            for collapse in [false, true] {
                for (i, row) in up.as_chunks_mut::<34>().0.iter_mut().enumerate() {
                    row[0] = 127;
                    row[17] = 127;
                    row[1..17].fill(if i < 32 {
                        0xaa
                    } else if collapse {
                        0x99
                    } else {
                        0x11
                    });
                    row[18..].fill(if collapse { 0x22 } else { 0x11 });
                }
                let input = Input::new(&x, compact);
                let mut reference = [0.; 64];
                let mut actual = [0.; 64];
                up_rows(&up, 34, &[&input], &mut [&mut reference]);
                let c = run(
                    &up,
                    &tail_norms(&up, 64),
                    &input,
                    tail(&input),
                    if collapse { 1. } else { 10. },
                    &mut actual,
                );
                assert_eq!(actual.map(f32::to_bits), reference.map(f32::to_bits));
                assert_eq!(c.cs, if collapse { 0 } else { 32 });
                assert_eq!(c.cs, c.pruned);
            }
        }
    }
    fn metrics(a: &[f32], b: &[f32]) -> (f64, f64) {
        let dot = |x: &[f32], y: &[f32]| {
            x.iter()
                .zip(y)
                .map(|(&u, &v)| f64::from(u) * f64::from(v))
                .sum::<f64>()
        };
        (
            dot(a, b) / (dot(a, a) * dot(b, b)).sqrt(),
            a.iter()
                .zip(b)
                .map(|(&x, &y)| f64::from(x - y).powi(2))
                .sum::<f64>()
                / a.len() as f64,
        )
    }
    fn median(mut f: impl FnMut()) -> f64 {
        f();
        let mut times = [0.; 15];
        for v in &mut times {
            let start = std::time::Instant::now();
            f();
            *v = start.elapsed().as_secs_f64()
        }
        times.sort_by(f64::total_cmp);
        times[7]
    }
    #[test]
    #[ignore = "optimized single-core Nano microbenchmark"]
    fn bench_oxmx4z_sigma() {
        use std::hint::black_box;
        let (k, h) = (768, 4096);
        let mut raw = fixture(k, h);
        let r = Record::encode(&raw).unwrap();
        let mut dst = vec![0; raw.len()];
        let t = median(|| r.decode(black_box(&mut dst)));
        parity(&raw, &dst, k, h);
        println!(
            "raw={} zipped={} savings={:.4}% decode={:.5} GB/s W1+W2=0 ULP",
            raw.len(),
            r.len(),
            100. * (1. - r.len() as f64 / raw.len() as f64),
            raw.len() as f64 / t / 1e9
        );
        let mut seed = 451;
        let x: Vec<_> = (0..k)
            .map(|_| f32::from(random(&mut seed)) / 128. - 1.)
            .collect();
        let input = Input::new(&x, false);
        let stride = k / 32 * 17;
        let (up, down) = raw.split_at_mut(h * stride);
        let (scales, codes) = down.split_at(h * k / 32);
        let project = |a: &[f32]| {
            let mut y = vec![0.; k];
            apply(h, k, scales, codes, a, &mut y).unwrap();
            y
        };
        for correlated in [false, true] {
            if correlated {
                // Stress case only. Bias one fifth of signs against x in 3/4 of rows.
                for row in up.chunks_exact_mut(stride).take(3 * h / 4) {
                    for (i, b) in row.as_chunks_mut::<17>().0.iter_mut().enumerate() {
                        for j in 0..32 {
                            if random(&mut seed) < 51 {
                                let bit = 8 << (4 * (j / 16));
                                let v = &mut b[1 + j % 16];
                                *v = (*v & !bit) | if x[i * 32 + j] > 0. { bit } else { 0 };
                            }
                        }
                    }
                }
            }
            let norms = tail_norms(up, k);
            let mut reference = vec![0.; h];
            let base = median(|| {
                up_rows(
                    black_box(up),
                    stride,
                    &[&input],
                    &mut [black_box(&mut reference)],
                )
            });
            let y = project(&reference);
            let dense_ffn = median(|| {
                up_rows(black_box(up), stride, &[&input], &mut [&mut reference]);
                black_box(project(&reference));
            });
            for sigma in [3.5, 4.] {
                let mut actual = vec![0.; h];
                let mut counts = Counts::default();
                let t = median(|| {
                    counts = run(
                        black_box(up),
                        &norms,
                        &input,
                        tail(&input),
                        sigma,
                        black_box(&mut actual),
                    )
                });
                let (cos, mse) = metrics(&y, &project(&actual));
                let fast_ffn = median(|| {
                    run(
                        black_box(up),
                        &norms,
                        &input,
                        tail(&input),
                        sigma,
                        &mut actual,
                    );
                    black_box(project(&actual));
                });
                println!(
                    "correlated={correlated} sigma={sigma} pruned={}/{h} {:.4}% cs={} W1 {:.4} -> {:.4} ms {:.4}x FFN {:.4}x cosine={cos:.10} MSE={mse:e}",
                    counts.pruned,100.*counts.pruned as f64/h as f64,counts.cs,
                    base*1e3,t*1e3,base/t,dense_ffn/fast_ffn
                );
                assert!(cos > 0.999);
            }
        }
    }
}
