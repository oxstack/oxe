use crate::Result;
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

fn syav(win: u32) -> [i8; 4] {
    let r = win.wrapping_mul(0x8754c449);
    let y = r & 0x87878787;
    y.wrapping_add(y << 4)
        .wrapping_add(r)
        .to_le_bytes()
        .map(|x| x as i8)
}

#[cfg(any(test, not(oxq2h_asm)))]
pub(crate) fn decode(data: &[u8]) -> Block {
    if data.len() == 8 {
        std::array::from_fn(|i| ((data[i / 2] >> (4 * (i % 2)) & 15) as i8 - 8) as f32)
    } else {
        let bits = u32::from_le_bytes([data[0], data[1], data[2], 0]);
        let mut q = [0.; 16];
        for (i, p) in q.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            p.copy_from_slice(&syav((bits >> (6 * i)) & 63).map(f32::from));
        }
        q
    }
}

/// H = LLᵀ. Identity is implicit for the prompt-free path.
pub(crate) struct Metric(Option<Hessian>);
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
    fn quant(&self, w: Block, s: f32, q4: bool, out: &mut Vec<u8>) -> Block {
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
    out: &mut Vec<u8>,
) -> Result<()> {
    let at = out.len();
    out.extend([0; 4]);
    let rms = (row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32).sqrt();
    if !rms.is_finite() {
        return Err("invalid weight energy");
    }
    let s = (rms / if q4 { 2.8 } else { 85. }).max(f32::MIN_POSITIVE);
    let (mut num, mut den) = (0., 0.);
    for (w, h) in row.chunks(16).zip(metrics) {
        let mut x = [0.; 16];
        x[..w.len()].copy_from_slice(w);
        let x = had(x);
        let q = h.quant(x, s, q4, out);
        for (a, b) in h.project(x).into_iter().zip(h.project(q)) {
            num += a * b;
            den += b * b;
        }
    }
    let scale = if den == 0. { 0. } else { num / den };
    if !scale.is_finite() || !den.is_finite() {
        return Err("invalid scale");
    }
    out[at..at + 4].copy_from_slice(&scale.to_le_bytes());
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
    for q4 in [true, false] {
        let (mut plain, mut weighted) = (0., 0.);
        for _ in 0..128 {
            let row: Block = std::array::from_fn(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed as i32 as f32 / 2147483648.
            });
            let x = had(row);
            let fit = |m: &Metric| {
                let mut bytes = Vec::new();
                encode_row(&row, std::slice::from_ref(m), q4, &mut bytes).unwrap();
                let q = decode(&bytes[4..]);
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
            "Q4={q4} weighted error gain {:.2} dB",
            10. * (plain / weighted).log10()
        );
    }
}
