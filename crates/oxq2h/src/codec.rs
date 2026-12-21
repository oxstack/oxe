use crate::{trellis, Coding, Result};
pub type Hessian = [[f32; 16]; 16];
pub(crate) type Block = [f32; 16];

pub(crate) fn had(mut x: Block) -> Block {
    for (i, v) in x.iter_mut().enumerate() {
        *v *= if 0x96b5 & (1 << i) != 0 { -0.25 } else { 0.25 };
    }
    for d in [1, 2, 4, 8] {
        for p in x.chunks_exact_mut(d * 2) {
            for i in 0..d {
                (p[i], p[i + d]) = (p[i] + p[i + d], p[i] - p[i + d]);
            }
        }
    }
    x
}

pub(crate) fn syav(win: u32) -> [i8; 4] {
    let r = win.wrapping_mul(0x8754c449);
    let y = r & 0x87878787;
    y.wrapping_add(y << 4)
        .wrapping_add(r)
        .to_le_bytes()
        .map(|x| x as i8)
}

#[cfg(any(test, not(oxq2h_asm)))]
pub(crate) fn decode_q4(data: &[u8]) -> Block {
    std::array::from_fn(|i| ((data[i / 2] >> (4 * (i % 2)) & 15) as i8 - 8) as f32)
}

/// H = LLᵀ. Identity is implicit for the prompt-free path.
pub(crate) struct Metric(pub(crate) Option<Hessian>);
impl Metric {
    pub fn new(h: Option<Hessian>) -> Result<Self> {
        let Some(h) = h else { return Ok(Self(None)) };
        let damping = (0..16).map(|i| h[i][i]).sum::<f32>() * 0.000625 + 1e-8;
        let mut l = [[0.; 16]; 16];
        for i in 0..16 {
            for j in 0..=i {
                if h[i][j] != h[j][i] || !h[i][j].is_finite() {
                    return Err("invalid Hessian");
                }
                let a = h[i][j] - (0..j).map(|k| l[i][k] * l[j][k]).sum::<f32>();
                if i == j && (a + damping <= 0. || !damping.is_finite()) {
                    return Err("indefinite Hessian");
                }
                l[i][j] = if i == j {
                    (a + damping).sqrt()
                } else {
                    a / l[j][j]
                };
                if !l[i][j].is_finite() {
                    return Err("unstable factor");
                }
            }
        }
        Ok(Self(Some(l)))
    }
    fn project(&self, x: Block) -> Block {
        match &self.0 {
            None => x,
            Some(l) => std::array::from_fn(|j| (j..16).map(|i| x[i] * l[i][j]).sum()),
        }
    }
    // Solve from right to left. Later residuals shift each conditional target.
    fn quant(&self, w: Block, s: f32, q4: bool, coding: Coding, out: &mut Vec<u8>) -> Block {
        if !q4 && coding == Coding::Vq {
            return trellis::vq(w, s, self, out);
        }
        if !q4 && coding == Coding::Trellis {
            return trellis::beam(w, s, self, out);
        }
        let mut q = [0.; 16];
        let mut bits = 0u64;
        if q4 {
            for i in (0..16).rev() {
                let mut target = w[i];
                if let Some(l) = &self.0 {
                    target += (i + 1..16)
                        .map(|j| (w[j] - s * q[j]) * l[j][i])
                        .sum::<f32>()
                        / l[i][i];
                }
                q[i] = (target / s).round().clamp(-8., 7.);
                bits |= ((q[i] + 8.) as u64) << (4 * i);
            }
        } else {
            for start in [12, 8, 4, 0] {
                let end = start + 4;
                let mut best = f32::INFINITY;
                let mut index = 0;
                for code in 0..64 {
                    let v = syav(code).map(f32::from);
                    let mut cost = 0.;
                    for i in start..end {
                        let e = if let Some(l) = &self.0 {
                            (i..16)
                                .map(|j| {
                                    (w[j] - s * if j < end { v[j - start] } else { q[j] }) * l[j][i]
                                })
                                .sum()
                        } else {
                            w[i] - s * v[i - start]
                        };
                        cost += e * e;
                    }
                    if cost < best {
                        best = cost;
                        index = code;
                        q[start..end].copy_from_slice(&v);
                    }
                }
                bits |= (index as u64) << (6 * (start / 4));
            }
        }
        out.extend_from_slice(&bits.to_le_bytes()[..if q4 { 8 } else { 3 }]);
        q
    }
}

pub(crate) fn encode_row(
    row: &[f32],
    metrics: &[Metric],
    q4: bool,
    coding: Coding,
    out: &mut Vec<u8>,
) -> Result<()> {
    let rotated;
    let row = if coding == Coding::Legacy {
        row
    } else {
        rotated = trellis::rotate(row);
        &rotated
    };
    let at = out.len();
    out.extend([0; 4]);
    let rms = (row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32).sqrt();
    if !rms.is_finite() {
        return Err("invalid weight energy");
    }
    let s = (rms
        / if q4 {
            2.8
        } else {
            match coding {
                Coding::Legacy => 85.,
                Coding::Vq => 48.,
                Coding::Trellis => 84.,
            }
        })
    .max(f32::MIN_POSITIVE);
    // Try both signs because offset binary has one extra negative level.
    let trials: &[f32] = if q4 && coding != Coding::Legacy {
        &[0.9, 1., 1.1, 1.2, -0.9, -1., -1.1, -1.2]
    } else {
        &[1.]
    };
    let mut best = f64::NEG_INFINITY;
    let mut scratch = Vec::new();
    let single = trials.len() == 1;
    for &factor in trials {
        scratch.clear();
        let dst = if single { &mut *out } else { &mut scratch };
        let s = s * factor;
        let (mut num, mut den) = (0., 0.);
        for (w, h) in row.chunks(16).zip(metrics) {
            let mut x = [0.; 16];
            x[..w.len()].copy_from_slice(w);
            let x = if coding == Coding::Legacy { had(x) } else { x };
            let q = h.quant(x, s, q4, coding, dst);
            for (a, b) in h.project(x).into_iter().zip(h.project(q)) {
                num += a * b;
                den += b * b;
            }
        }
        let scale = if den == 0. { 0. } else { num / den };
        if !scale.is_finite() || !den.is_finite() {
            return Err("invalid scale");
        }
        // Optimized loss = wHwᵀ - (wHqᵀ)² / (qHqᵀ).
        let score = f64::from(num) * f64::from(scale);
        if score > best {
            best = score;
            out[at..at + 4].copy_from_slice(&scale.to_le_bytes());
            if !single {
                out.truncate(at + 4);
                out.extend_from_slice(&scratch);
            }
        }
    }
    Ok(())
}

#[test]
fn weighted_fit_and_feedback() {
    // Dominant common direction plus independent noise. Evaluate directly
    // against H + damping, independently of the factorization.
    let h: Hessian =
        std::array::from_fn(|i| std::array::from_fn(|j| if i == j { 1. } else { 0.95 }));
    let metric = Metric::new(Some(h)).unwrap();
    let mut seed = 43u32;
    for (q4, coding) in [
        (true, Coding::Legacy),
        (false, Coding::Legacy),
        (true, Coding::Vq),
        (false, Coding::Vq),
        (false, Coding::Trellis),
    ] {
        let (mut plain, mut weighted) = (0., 0.);
        for _ in 0..128 {
            let row: Block = std::array::from_fn(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed as i32 as f32 / 2147483648.
            });
            let x = if coding == Coding::Legacy {
                had(row)
            } else {
                trellis::rotate(&row).try_into().unwrap()
            };
            let fit = |m: &Metric| {
                let mut bytes = Vec::new();
                encode_row(&row, std::slice::from_ref(m), q4, coding, &mut bytes).unwrap();
                let q = if q4 {
                    decode_q4(&bytes[4..])
                } else {
                    trellis::decode(&bytes[4..], coding)
                };
                let s = crate::scale(&bytes);
                let loss = |scale: f32| {
                    let e: Block = std::array::from_fn(|i| x[i] - scale * q[i]);
                    0.95 * e.iter().sum::<f32>().powi(2)
                        + 0.06 * e.iter().map(|a| a * a).sum::<f32>()
                };
                (loss(s), loss(0.99 * s), loss(1.01 * s))
            };
            let (best, left, right) = fit(&metric);
            assert!(best <= left + 1e-5 && best <= right + 1e-5);
            weighted += best;
            plain += fit(&Metric(None)).0;
        }
        assert!(weighted < plain);
        println!(
            "{coding:?} Q4={q4} weighted error gain {:.2} dB",
            10. * (plain / weighted).log10()
        );
    }
}
