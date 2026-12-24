use super::*;
pub struct Quality {
    /// Gate, balanced up and complete down output on captured rows.
    pub sqnr: [f64; 3],
    pub kl: f64,
    pub reference: Vec<f32>,
    pub candidate: Vec<f32>,
}
impl Quality {
    pub fn accepts(&self, min: f64, max: f64) -> bool {
        self.kl.is_finite()
            && self.kl <= max
            && self.sqnr.iter().all(|&x| x.is_finite() && x >= min)
    }
}
// The signed FWHT cancels input signs in R diag(h) R^T.
// Within each 16-wide principal block only the low four bits vary.
fn rotated(h: &[f32]) -> Hessian {
    let mut sums = [0f64; 16];
    for (i, &v) in h.iter().enumerate() {
        sums[i % 16] += f64::from(v)
    }
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            (sums
                .iter()
                .enumerate()
                .map(|(a, x)| {
                    if (a & (i ^ j)).count_ones() % 2 == 0 {
                        *x
                    } else {
                        -*x
                    }
                })
                .sum::<f64>()
                / h.len() as f64) as f32
        })
    })
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn log_z(x: &[f32]) -> f64 {
    let m = f64::from(x.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    m + x
        .iter()
        .map(|&a| (f64::from(a) - m).exp())
        .sum::<f64>()
        .ln()
}
impl Weights<'_> {
    pub fn calibrated(
        &self,
        profile: Profile,
        tag: [u8; 32],
        h: &[f32],
        samples: &[f32],
    ) -> Result<(Vec<u8>, Quality)> {
        if !self.k.is_power_of_two()
            || self.k < 16
            || h.len() != self.k
            || h.iter().any(|&a| !a.is_finite() || a < 0.)
            || h.iter().all(|&a| a == 0.)
            || !samples.len().is_multiple_of(self.k)
            || !(1..=8).contains(&(samples.len() / self.k))
            || !samples.iter().all(|a| a.is_finite())
        {
            return Err("invalid calibration");
        }
        let metric = rotated(h);
        let gate = self.gate.ok_or("requires SwiGLU")?;
        let mut down_metrics = Vec::new();
        let bytes = self.pack_coded(
            profile,
            Rank::Product,
            tag,
            Coding::Trellis,
            |p, group, gains, block| {
                if !matches!(p, Projection::Down) {
                    return Some(metric);
                }
                // The down projection sees balanced SwiGLU activations.
                // Build its diagonal once per ranked group, in group order.
                if block == 0 {
                    let mut hidden = vec![0.; group.len().next_multiple_of(16)];
                    for ((v, &id), gain) in hidden.iter_mut().zip(group).zip(gains) {
                        let i = id * self.k;
                        for x in samples.chunks_exact(self.k) {
                            let g = dot(&gate[i..][..self.k], x);
                            let u = dot(&self.up[i..][..self.k], x);
                            *v += (gain * u * g / (1. + (-g).exp())).powi(2);
                        }
                        *v /= (samples.len() / self.k) as f32;
                    }
                    down_metrics.clear();
                    let mut tail = &hidden[..];
                    while !tail.is_empty() {
                        let (chunk, rest) = tail.split_at(1 << tail.len().ilog2());
                        down_metrics.extend(std::iter::repeat_n(rotated(chunk), chunk.len() / 16));
                        tail = rest;
                    }
                }
                Some(down_metrics[block])
            },
        )?;
        let q = self.measure(&Expert::open(&bytes, tag)?, samples)?;
        Ok((bytes, q))
    }
    fn measure(&self, expert: &Expert<'_>, samples: &[f32]) -> Result<Quality> {
        let ids = self.rank(Rank::Product)?;
        let k = self.k;
        let gate = self.gate.ok_or("requires SwiGLU")?;
        let mut energy = [0f64; 3];
        let mut noise = [0f64; 3];
        let mut kl = 0f64;
        let mut add = |j: usize, a: f32, b: f32| {
            energy[j] += f64::from(a).powi(2);
            noise[j] += f64::from(a - b).powi(2)
        };
        let mut native = Vec::new();
        let mut packed = Vec::new();
        for x in samples.chunks_exact(k) {
            let mut reference = vec![0.; k];
            let input = rotate(x);
            expert.visit(|data, width, rows, q4, kind| {
                if matches!(kind, Projection::Down) {
                    return;
                }
                let group = if q4 {
                    &ids[..expert.hi]
                } else {
                    &ids[expert.hi..]
                };
                let gains = trellis::gains(self, group, Coding::Trellis);
                for ((r, &id), gain) in data
                    .chunks_exact(stride(width, q4))
                    .zip(group)
                    .zip(gains)
                    .take(rows)
                {
                    let v = kernel::dot(&r[4..], input.as_chunks::<16>().0, 1, q4, Coding::Trellis)
                        [0]
                        * scale(r);
                    let g = dot(&gate[id * k..][..k], x);
                    if matches!(kind, Projection::Gate) {
                        add(0, g, v);
                        continue;
                    }
                    let u = dot(&self.up[id * k..][..k], x);
                    add(1, u * gain, v);
                    let hidden = u * g / (1. + (-g).exp());
                    for (y, w) in reference.iter_mut().zip(&self.down[id * k..][..k]) {
                        *y += hidden * w
                    }
                }
            });
            let out = expert.forward_fp32(x)?;
            let (a, b) = (log_z(&reference), log_z(&out));
            let mut divergence = 0.;
            for (&r, &v) in reference.iter().zip(&out) {
                add(2, r, v);
                let lp = f64::from(r) - a;
                divergence += lp.exp() * (lp - (f64::from(v) - b))
            }
            if !divergence.is_finite() {
                return Err("nonfinite output");
            }
            kl = kl.max(divergence);
            native.extend(reference);
            packed.extend(out);
        }
        Ok(Quality {
            reference: native,
            candidate: packed,
            sqnr: std::array::from_fn(|i| 10. * (energy[i] / (noise[i] + 1e-30)).log10()),
            kl,
        })
    }
}

#[test]
fn outlier() {
    let mut seed = 1u32;
    let mut val = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed as i32 as f32) * 4e-11
    };
    let [up, gate, down] =
        std::array::from_fn(|_| (0..16 * 192).map(|_| val()).collect::<Vec<_>>());
    let w = Weights {
        k: 16,
        gate: Some(&gate),
        up: &up,
        down: &down,
    };
    let mut h = [0.; 16];
    h[0] = 100.;
    let mut x = [0.; 16];
    x[0] = 10.;
    let plain = w
        .pack_coded(
            Profile::Cpm25,
            Rank::Product,
            [0; 32],
            Coding::Trellis,
            |_, _, _, _| None,
        )
        .unwrap();
    let a = w
        .measure(&Expert::open(&plain, [0; 32]).unwrap(), &x)
        .unwrap();
    let (_, b) = w.calibrated(Profile::Cpm25, [0; 32], &h, &x).unwrap();
    eprintln!("plain {:?} {} weighted {:?} {}", a.sqnr, a.kl, b.sqnr, b.kl);
    assert!(b.sqnr[2] > a.sqnr[2] && b.kl < a.kl);
    assert!(!b.accepts(100., 0.));
}

/// Worst per-token KL of softmax over the routed FFN output channels.
pub fn layer_kl(native: &[f32], candidate: &[f32], width: usize) -> Result<f64> {
    if width == 0
        || native.is_empty()
        || !native.len().is_multiple_of(width)
        || native.len() != candidate.len()
    {
        return Err("layer output shape");
    }
    let mut worst = 0f64;
    for (a, b) in native
        .chunks_exact(width)
        .zip(candidate.chunks_exact(width))
    {
        let (za, zb) = (log_z(a), log_z(b));
        let kl = a
            .iter()
            .zip(b)
            .map(|(&x, &y)| {
                let lp = f64::from(x) - za;
                lp.exp() * (lp - (f64::from(y) - zb))
            })
            .sum::<f64>();
        if !kl.is_finite() {
            return Err("nonfinite routed layer");
        }
        worst = worst.max(kl)
    }
    Ok(worst)
}
