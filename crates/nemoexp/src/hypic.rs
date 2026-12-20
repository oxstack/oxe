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

/// One GDP head in reference [value][key] orientation. The first DK rows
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
    // Contiguous independent columns let LLVM emit NEON FMLA on AArch64.
    // Keep the reduction over keys in order and round only the final state.
    fn product(&self, input: impl Iterator<Item = f64>, mut row: [f64; DK]) -> [f64; DK] {
        for (x, a) in input.zip(&self.0[..DK]) {
            for (v, &y) in row.iter_mut().zip(a) {
                *v = x.mul_add(y, *v);
            }
        }
        row
    }

    /// Concatenate two fixed-input spans in time order. The upper block is
    /// A1 A2 and the lower block is B1 A2 + B2. Both spans belong to one head.
    pub fn then(&self, next: &Self) -> Option<Self> {
        let mut rows = Vec::with_capacity(DK + DV);
        for (i, input) in self.0.iter().enumerate() {
            let bias = if i < DK { [0.; DK] } else { next.0[i] };
            let row = next.product(input.iter().copied(), bias);
            if !row.iter().all(|x| x.is_finite()) {
                return None;
            }
            rows.push(row);
        }
        Some(Self(rows))
    }

    /// Apply to a single graph head in contiguous [key][value] order.
    /// Return a separate buffer so a rejected candidate cannot taint live KV.
    pub fn apply_graph(&self, seam: &[f32]) -> Option<Vec<f32>> {
        if seam.len() != DK * DV {
            return None;
        }
        let mut out = vec![0.; DK * DV];
        for i in 0..DV {
            let row = self.product(
                seam.as_chunks::<DV>().0.iter().map(|r| f64::from(r[i])),
                self.0[DK + i],
            );
            for (dst, x) in out.as_chunks_mut::<DV>().0.iter_mut().zip(row) {
                dst[i] = x as f32;
                if !dst[i].is_finite() {
                    return None;
                }
            }
        }
        Some(out)
    }

    pub fn apply(&self, seam: &State) -> Option<Box<State>> {
        let mut out = Box::new([[0.; DK]; DV]);
        for (i, dst) in out.iter_mut().enumerate() {
            let row = self.product(seam[i].iter().copied().map(f64::from), self.0[DK + i]);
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

#[test]
fn graph_heads_and_split_spans_match_scan() {
    let mut seed = 23u32;
    let mut sample = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed as i32 as f32 / 2147483648.
    };
    let transpose = |state: &State| -> Vec<f32> {
        (0..DK)
            .flat_map(|k| state.iter().map(move |row| row[k]))
            .collect()
    };
    let mut max = 0f32;
    for head in 0..24 {
        let mut sequential: State = std::array::from_fn(|_| std::array::from_fn(|_| sample()));
        let mut graph = transpose(&sequential);
        // Chain two independently generated operators, carrying the rounded
        // output forward. Real layers need their own projected inputs.
        for layer in 0..2 {
            let mut first = Body::identity();
            let mut second = Body::identity();
            for t in 0..8 {
                let keys = std::array::from_fn(|_| {
                    let mut k: [f32; DK] = std::array::from_fn(|_| sample());
                    let norm = k.iter().map(|x| x * x).sum::<f32>().sqrt();
                    for x in &mut k {
                        *x /= norm;
                    }
                    k
                });
                let values = std::array::from_fn(|_| std::array::from_fn(|_| sample()));
                let step = Step {
                    decay: if head == 0 && layer == 1 && t == 4 {
                        0.
                    } else {
                        0.99
                    },
                    beta: [2., 0.3, 1.5],
                    keys: &keys,
                    values: &values,
                    query: &keys[0],
                };
                crate::gdp_ref::step(&mut sequential, &step, &mut [0.; DV]);
                if t < 3 {
                    first.append(&step);
                } else {
                    second.append(&step);
                }
            }
            graph = first.then(&second).unwrap().apply_graph(&graph).unwrap();
            for (a, b) in graph.iter().zip(transpose(&sequential)) {
                max = max.max((a - b).abs());
            }
        }
    }
    eprintln!("24-head split GDP max absolute error {max:e}");
    assert!(max <= 1e-5);
}

#[test]
fn reject_invalid_candidates() {
    let body = Body::identity();
    assert!(body.apply_graph(&[0.; DK]).is_none());
    assert!(body.apply_graph(&vec![f32::NAN; DK * DV]).is_none());
    let mut key = [[1., 2.], [3., 4.]];
    let old = key;
    assert!(!rotate(&mut key, &[1., f64::INFINITY], -1));
    assert_eq!(key, old);
    assert!(!rotate(&mut key, &[1.], 1));
    assert_eq!(key, old);
}
