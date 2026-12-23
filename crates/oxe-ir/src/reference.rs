//! Independent plain f32 oracle for the reduced-width fixture weights.
//! Takes caller-owned workspace, never invokes a binder or tape callback.
use crate::{graph::*, Error};
pub fn step(op: MacroOp, x: &mut [f32], workspace: &mut [f32]) -> Result<(), Error> {
    if x.is_empty() || !x.len().is_multiple_of(8) || workspace.len() < x.len() {
        return Err(Error::Graph);
    }
    let src = &mut workspace[..x.len()];
    src.copy_from_slice(x);
    for (idx, out) in x.iter_mut().enumerate() {
        let i = idx % 8;
        let row = idx / 8;
        let a = &src[row * 8..row * 8 + 8];
        let v = a[i];
        *out = match op {
            MacroOp::RmsNormLinear => {
                let mut squares = 0.;
                for z in a {
                    squares += z * z
                }
                v * (1. / (squares / 8. + 0.00001).sqrt()) * 0.875
            }
            MacroOp::QkvNormRope => {
                let (s, c) = (row as f32 / 8.).sin_cos();
                let mut sum = 0.;
                let h = i / 4 * 4;
                for z in &a[h..h + 4] {
                    sum += z * z;
                }
                let inv = 1. / (sum / 4. + 0.00001).sqrt();
                if i.is_multiple_of(2) {
                    v * inv * c - a[i + 1] * inv * s
                } else {
                    a[i - 1] * inv * s + v * inv * c
                }
            }
            MacroOp::GatedAttn {
                causal: true,
                gqa: 2,
                head_dim: 4,
                kv_fmt: Dtype::F32,
            } => {
                let mut numerator = 0.;
                let mut denominator = 0.;
                for kv in src.as_chunks::<8>().0.iter().take(row + 1) {
                    let mut dot = 0.;
                    for k in 0..4 {
                        dot += kv[k] * a[i / 4 * 4 + k]
                    }
                    let weight = (dot / 2.).exp();
                    numerator += weight * kv[i % 4];
                    denominator += weight;
                }
                numerator / denominator / (1. + (-v).exp())
            }
            crate::family::GDN | crate::family::GDP => {
                let decay = if op == crate::family::GDN { 0.5 } else { 0.25 };
                src.as_chunks::<8>()
                    .0
                    .iter()
                    .take(row + 1)
                    .fold(0., |carry, row| carry * decay + row[i])
            }
            crate::family::QSA => (v + src[idx.saturating_sub(8).max(i)]) / 2.,
            crate::family::DSA => (v + src[i]) / 2.,
            crate::family::QMOE | crate::family::NMOE => {
                let swiglu = op == crate::family::QMOE;
                (1..=if swiglu { 9 } else { 11 }).fold(v, |acc, e| {
                    let z = v * (e as f32 * 0.03125);
                    let activated = if swiglu {
                        z / (1. + (-z).exp())
                    } else {
                        z.max(0.).powi(2)
                    };
                    acc + activated * v * 0.03125
                })
            }
            MacroOp::HyperConnChain => v + a[(i + 1) & 7] / 8.,
            MacroOp::MoEBlock {
                routed: 16,
                shared: 1,
                act: Activation::SwiGlu,
            } => (1..=17).fold(v, |acc, expert| {
                let z = v * (expert as f32 * 0.03125);
                acc + z / (1. + (-z).exp()) * v * 0.03125
            }),
            MacroOp::DitBlock {
                double: true,
                adaln: true,
                ras_mask: false,
            } => v + (v / 4. + a[7 - i] / 8.).tanh() / 8.,
            MacroOp::DitBlock {
                double: false,
                adaln: true,
                ras_mask: false,
            } => v + (v / 4. + 1. / 16.).tanh() / 8.,
            MacroOp::VaeConvTile { i8: true, halo: 1 } => {
                let q =
                    |j: usize| (src.get(j).copied().unwrap_or_default() * 32.).round() as i8 as i32;
                (q(idx.wrapping_sub(8)) + 2 * q(idx) + q(idx + 8)) as f32 / 128.
            }
            _ => return Err(Error::Coverage),
        }
    }
    Ok(())
}
