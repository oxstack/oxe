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
    let mut counts = Counts::default();
    let mut active = 0;
    for ((row, &norm), y) in up.chunks_exact(stride).zip(norms).zip(out.iter_mut()) {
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
            counts.pruned += 1;
            counts.cs += usize::from(cs);
        } else {
            partial(tail, x, stride / 34, &mut acc);
            *y = squared_relu(reduce(acc));
            active += usize::from(*y > 0.);
        }
    }
    // A weak expert must keep all its genuine positives. Never synthesize
    // nonzero activations for an intrinsically silent expert.
    if active < 32 && counts.pruned != 0 {
        up_rows(up, stride, &[x], &mut [out]);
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
