//! Fixed-weight pilot kernels, eight channels per row. This ABI is
//! deliberately closed over the pilot adapters, not a GGUF loader.
use crate::{
    adapters::{klein, minicpm5},
    graph::*,
    plan::*,
    Error,
};
use oxe_core::{
    plan::PlanKey,
    receipt::KernelId,
    tape::{Error as Fault, TapeStep},
    Mode,
};
pub fn tensor(rows: u32) -> Tensor {
    Tensor {
        rows,
        width: 8,
        dtype: Dtype::F32,
    }
}
pub fn bind(
    g: &SemanticGraph,
    ops: &[MacroOp],
    key: PlanKey,
    budget: u64,
) -> Result<PhysicalPlan, Error> {
    let t = g.regions[0].tensor;
    let mut catalog = vec![];
    for &op in ops {
        let id = match op {
            crate::family::GDN => 9,
            crate::family::GDP => 10,
            crate::family::QSA => 11,
            crate::family::DSA => 12,
            crate::family::QMOE => 13,
            crate::family::NMOE => 14,
            klein::DOUBLE => 6,
            klein::SINGLE => 7,
            klein::DECODE => 8,
            _ => {
                minicpm5::BLOCK
                    .iter()
                    .position(|&m| m == op)
                    .ok_or(Error::Coverage)? as u32
                    + 1
            }
        };
        catalog.push(Candidate {
            op,
            tensor: t,
            mode: Mode::Strict,
            reduction: Reduction::Ordered,
            backend: BackendKind::Cpu,
            layout: LayoutId(1),
            kernel: KernelId(id.try_into().unwrap()),
            run,
            scratch: match id {
                3 | 11 | 12 => t.bytes()?,
                8 => 6 * 32,
                _ => 0,
            },
            cost: 1,
            tile_rows: std::num::NonZeroU32::new(if id == 8 { 4 } else { 1 }).unwrap(),
            // INT8 tiles stage four rows, two halo rows (except the
            // zero-padded right edge), and save the next left halo.
            copied_bytes: match id {
                3 | 11 | 12 => t.bytes()?,
                8 => (u64::from(t.rows) / 4 * 7).saturating_sub(1) * 32,
                _ => 0,
            },
        });
    }
    crate::plan::bind(g, key, &catalog, budget)
}
fn read(b: &[u8], i: usize) -> f32 {
    f32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap())
}
fn write(b: &mut [u8], i: usize, x: f32) {
    b[4 * i..4 * i + 4].copy_from_slice(&x.to_le_bytes())
}
fn run(s: &TapeStep, arena: &mut [u8]) -> Result<(), Fault> {
    let (data, tmp) = arena.split_at_mut(s.scratch.offset as usize);
    let start = s.operands.offset as usize;
    let x = &mut data[start..start + s.operands.len as usize];
    let id = s.kernel.0.get();
    let rows = x.len() / 32;
    if id == 8 {
        // Four output rows and a one-row receptive field on each side.
        // Preserve the previous tile's last original row before overwriting.
        let mut left = [0; 32];
        for first in (0..rows).step_by(4) {
            tmp[..32].copy_from_slice(&left);
            let n = (rows - first).min(5) * 32;
            tmp[32..32 + n].copy_from_slice(&x[first * 32..first * 32 + n]);
            tmp[32 + n..192].fill(0);
            left.copy_from_slice(&tmp[128..160]);
            for i in 0..32 {
                let q = |k| (read(tmp, k) * 32.).round().clamp(-128., 127.) as i32;
                write(
                    x,
                    first * 8 + i,
                    (q(i) + 2 * q(i + 8) + q(i + 16)) as f32 / 128.,
                );
            }
        }
        return Ok(());
    }
    if matches!(id, 3 | 11 | 12) {
        tmp[..x.len()].copy_from_slice(x)
    }
    let mut state = [0f32; 8];
    for (r, row) in x.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let a: [f32; 8] = std::array::from_fn(|i| read(row, i));
        match id {
            1 => {
                let scale = 1. / (a.iter().fold(0., |s, x| s + x * x) / 8. + 1e-5).sqrt();
                for (i, v) in a.iter().enumerate() {
                    write(row, i, v * scale * 0.875)
                }
            }
            2 => {
                let (sin, cos) = (r as f32 * 0.125).sin_cos();
                for h in [0, 4] {
                    let norm =
                        1. / (a[h..h + 4].iter().fold(0., |s, x| s + x * x) * 0.25 + 1e-5).sqrt();
                    for i in [h, h + 2] {
                        let (u, v) = (a[i] * norm, a[i + 1] * norm);
                        write(row, i, u * cos - v * sin);
                        write(row, i + 1, u * sin + v * cos);
                    }
                }
            }
            3 => {
                for h in [0, 4] {
                    let mut sum = [0.; 4];
                    let mut den = 0.;
                    for t in 0..=r {
                        let w = ((0..4).fold(0., |s, j| s + a[h + j] * read(tmp, t * 8 + j)) * 0.5)
                            .exp();
                        den += w;
                        for (j, acc) in sum.iter_mut().enumerate() {
                            *acc += w * read(tmp, t * 8 + j)
                        }
                    }
                    for j in 0..4 {
                        write(row, h + j, sum[j] / den / (1. + (-a[h + j]).exp()))
                    }
                }
            }
            9 | 10 => {
                for i in 0..8 {
                    state[i] = state[i] * if id == 9 { 0.5 } else { 0.25 } + a[i];
                    write(row, i, state[i]);
                }
            }
            // Fixed two-key causal selection for the fixture indexer.
            11 | 12 => {
                let other = if id == 11 { r.saturating_sub(1) } else { 0 };
                for (i, v) in a.iter().enumerate() {
                    write(row, i, (v + read(tmp, other * 8 + i)) * 0.5)
                }
            }
            13 | 14 => {
                for (i, &v) in a.iter().enumerate() {
                    let mut sum = v;
                    for e in 1..=if id == 13 { 9 } else { 11 } {
                        let z = v * (e as f32 / 32.);
                        let act = if id == 13 {
                            z / (1. + (-z).exp())
                        } else {
                            z.max(0.) * z.max(0.)
                        };
                        sum += act * v / 32.;
                    }
                    write(row, i, sum)
                }
            }
            4..=7 => {
                for (i, &v) in a.iter().enumerate() {
                    let y = match id {
                        4 => v + 0.125 * a[(i + 1) % 8],
                        5 => {
                            let mut y = v;
                            for e in 1..=17 {
                                let gate = v * (e as f32 / 32.);
                                y += gate / (1. + (-gate).exp()) * v / 32.;
                            }
                            y
                        }
                        6 => v + (v * 0.25 + a[7 - i] * 0.125).tanh() * 0.125,
                        _ => v + (v * 0.25 + 0.0625).tanh() * 0.125,
                    };
                    write(row, i, y)
                }
            }
            _ => return Err(Fault::Kernel),
        }
    }
    Ok(())
}
