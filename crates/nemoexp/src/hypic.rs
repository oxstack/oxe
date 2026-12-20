//! Reference operators for fixed-input suffixes. These are not a certificate
//! that a contextual model produces the same projections after an edit.
use crate::gdp_ref::{State, Step, DK, DV};

/// Standard adjacent rotary pairs, radians per position. The phase addition
/// identity holds in real arithmetic, not bitwise after a cache conversion.
pub fn rotate(key: &mut [[f32; 2]], frequencies: &[f64], delta: i32) -> bool {
    if key.len() != frequencies.len()
        || key
            .iter()
            .flatten()
            .any(|x| !x.is_finite() || x.abs() > f32::MAX / 2.)
        || frequencies
            .iter()
            .any(|w| !(w * f64::from(delta)).is_finite())
    {
        return false;
    }
    if delta != 0 {
        for ([x, y], w) in key.iter_mut().zip(frequencies) {
            let (s, c) = (w * f64::from(delta)).sin_cos();
            let (a, b) = (f64::from(*x), f64::from(*y));
            *x = (a * c - b * s) as f32;
            *y = (a * s + b * c) as f32;
        }
    }
    true
}

/// One GDP head in native [value][key] orientation. The first DK rows
/// encode A and the remaining DV rows B for M_out = M_in A + B.
/// Storage is independent of prompt length. Never cache a matrix per token.
pub struct Body(Vec<[f64; DK]>);
impl Body {
    pub fn identity() -> Self {
        let mut rows = vec![[0.; DK]; DK + DV];
        for (i, row) in rows[..DK].iter_mut().enumerate() {
            row[i] = 1.;
        }
        Self(rows)
    }
    /// Decay once, then apply the three GDP reflections in order.
    /// Set the last two beta coefficients to zero for a single delta rule.
    pub fn append(&mut self, step: &Step<'_>) {
        for (i, row) in self.0.iter_mut().enumerate() {
            for x in row.iter_mut() {
                *x *= f64::from(step.decay);
            }
            for j in 0..3 {
                let k = &step.keys[j];
                let v = if i < DK {
                    0.
                } else {
                    f64::from(step.values[j][i - DK])
                };
                let dot = row
                    .iter()
                    .zip(k)
                    .map(|(x, y)| x * f64::from(*y))
                    .sum::<f64>();
                let d = f64::from(step.beta[j]) * (v - dot);
                for (x, y) in row.iter_mut().zip(k) {
                    *x += d * f64::from(*y);
                }
            }
        }
    }
    pub fn apply(&self, seam: &State) -> Option<Box<State>> {
        let mut out = Box::new([[0.; DK]; DV]);
        for (i, dst) in out.iter_mut().enumerate() {
            let mut row = self.0[DK + i];
            for (&x, a) in seam[i].iter().zip(&self.0) {
                for (v, y) in row.iter_mut().zip(a) {
                    *v += f64::from(x) * y;
                }
            }
            *dst = row.map(|v| v as f32);
            if dst.iter().any(|x| !x.is_finite()) {
                return None;
            }
        }
        Some(out)
    }
}

#[test]
fn phase() {
    let freq = [1., 0.01, 0.000123, 0.375];
    let plain = [[0.35, -0.9], [0.5, 0.3], [-0.7, 0.2], [0.123, 0.987]];
    let mut max = 0f32;
    for pos in [32768, 200000] {
        for delta in [-16384, -1, 0, 1, 9987] {
            let mut cached = plain;
            assert!(rotate(&mut cached, &freq, pos));
            let mut shifted = cached;
            assert!(rotate(&mut shifted, &freq, delta));
            let mut fresh = plain;
            assert!(rotate(&mut fresh, &freq, pos + delta));
            let mut inverse = shifted;
            assert!(rotate(&mut inverse, &freq, -delta));
            for (a, b) in [(shifted, fresh), (inverse, cached)] {
                for (x, y) in a.iter().flatten().zip(b.iter().flatten()) {
                    max = max.max((x - y).abs());
                }
            }
        }
    }
    eprintln!("phase and inverse max absolute error {max:e}");
    assert!(max < 1e-6);
}

#[test]
fn composition() {
    for decay in [0.9999, 0.75] {
        for beta in [[0.4, 0., 0.], [0.4, 0.6, 0.8]] {
            let seam =
                std::array::from_fn(|i| std::array::from_fn(|j| ((i + j) % 11) as f32 / 17.));
            let mut sequential = seam;
            let mut body = Body::identity();
            for t in 0..64 {
                let keys = std::array::from_fn(|j| {
                    let mut k = [0.; DK];
                    k[(t + j) % DK] = 0.6;
                    k[(t + j + 1) % DK] = 0.8;
                    k
                });
                let values = std::array::from_fn(|j| {
                    std::array::from_fn(|i| ((t + i + j) % 9) as f32 / 10.)
                });
                let step = Step {
                    decay,
                    beta,
                    keys: &keys,
                    values: &values,
                    query: &keys[0],
                };
                body.append(&step);
                crate::gdp_ref::step(&mut sequential, &step, &mut [0.; DV]);
            }
            let composed = body.apply(&seam).unwrap();
            let max = composed
                .iter()
                .flatten()
                .zip(sequential.iter().flatten())
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
            eprintln!("decay {decay} beta {beta:?} max absolute error {max:e}");
            assert!(max < 1e-6);
        }
    }
}
