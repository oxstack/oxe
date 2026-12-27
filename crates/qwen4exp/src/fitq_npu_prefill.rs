//! Explicit Hexagon v73 prefill. Never retry a failed RPC on CPU.
use fitq::{activation::Activation128, code::CodeId, cpu::Projection, descriptor::TileOrder};
use oxn::fitq::{Code, Shape, Staging, Stats};
use std::io::{Error, Result};
pub const UBATCH: usize = 2048;
/// Allocate once per session, including both 64 MiB weight slots.
pub const CAPACITY: Shape = Shape {
    m: UBATCH,
    k: 8192,
    n: 8192,
    code: Code::Plain8,
};
fn unsupported() -> Error {
    Error::other("unsupported FITQ HMX projection")
}
fn shape(p: &Projection<'_>, tokens: usize) -> Result<Shape> {
    let plan = p.plan;
    if plan.order != TileOrder::InputMajor
        || !(1..=UBATCH).contains(&tokens)
        || plan.bytes()? != p.weights.len()
    {
        return Err(unsupported());
    }
    let code = match plan.code {
        CodeId::T1p5 => Code::T1p5,
        CodeId::Fq2 => Code::Fq2,
        CodeId::Fq2p5 => Code::Fq2p5,
        CodeId::Fq3 => Code::Fq3,
        CodeId::Fq3p5 => Code::Fq3p5,
        CodeId::Fq4 => Code::Fq4,
        CodeId::Fq6 => Code::Fq6,
        _ => return Err(unsupported()),
    };
    let s = Shape {
        m: tokens.next_multiple_of(64),
        k: plan.k,
        n: plan.n,
        code,
    };
    s.sizes(true).map_err(Error::other)?;
    Ok(s)
}
pub(super) fn expert<'a>(
    row: &'a [crate::fitq_model::Matrix<'_>; 3],
    act: &'a [i8],
    alpha: &'a [f32],
) -> Result<oxn::fitq::Expert<'a>> {
    for m in row {
        m.checked()?.ok_or_else(unsupported)?;
    }
    streamed_expert(row, act, alpha)
}

/// Only describe the streams. For paged weights, the loader checks scales
/// after the adjacent direct read and before publishing the command.
pub(super) fn streamed_expert<'a>(
    row: &'a [crate::fitq_model::Matrix<'_>; 3],
    act: &'a [i8],
    alpha: &'a [f32],
) -> Result<oxn::fitq::Expert<'a>> {
    let projection = |i: usize| -> Result<oxn::fitq::Projection<'a>> {
        let p = row[i].projection();
        if p.out_signs.is_none() {
            return Err(unsupported());
        }
        Ok(oxn::fitq::Projection {
            code: shape(&p, 64)?.code,
            weights: p.weights,
            unit: p.plan.unit,
            row: p.scales,
            out_signs: p.out_signs,
        })
    };
    Ok(oxn::fitq::Expert {
        act,
        alpha,
        gate: projection(0)?,
        up: projection(1)?,
        down: projection(2)?,
        down_signs: Some(row[2].signs),
    })
}
use crate::fitq_experts::{parallel, CpuTeam};
type Team<'a> = Option<&'a CpuTeam<'a>>;
fn copy(
    team: Team<'_>,
    src: &[u8],
    dst: &mut [u8],
    limit: usize,
) -> std::result::Result<(), String> {
    if src.len() != dst.len() {
        return Err("FITQ length mismatch".into());
    }
    parallel(
        team.filter(|_| src.len() >= limit),
        dst,
        65536,
        |off, part| {
            part.copy_from_slice(&src[off..off + part.len()]);
            Ok(())
        },
    )
    .map_err(|e| e.to_string())
}
pub(super) fn submit(
    stage: &mut Staging<'_>,
    team: Team<'_>,
    p: &Projection<'_>,
    tokens: usize,
    a: Option<&[Activation128]>,
    qfloat: bool,
) -> Result<()> {
    submit_columns(stage, team, p, tokens, a, qfloat, 0)
}

pub(super) fn submit_columns(
    stage: &mut Staging<'_>,
    team: Team<'_>,
    p: &Projection<'_>,
    tokens: usize,
    a: Option<&[Activation128]>,
    qfloat: bool,
    first: usize,
) -> Result<()> {
    let mut s = shape(p, tokens)?;
    let signs = p.out_signs.ok_or_else(unsupported)?;
    if !p.plan.unit.is_normal()
        || p.plan.unit <= 0.
        || p.scales.len() != s.n
        || signs.len() != s.n / 8
        || !p.scales.iter().all(|&x| x.is_normal() && x > 0.)
    {
        return Err(unsupported());
    }
    if first != 0 {
        if first >= s.n || !first.is_multiple_of(128) || p.plan.code != CodeId::Fq6 {
            return Err(unsupported());
        }
        s.n -= first;
    }
    let slot = stage
        .prepare_buffers(s, true, a.is_none())
        .map_err(Error::other)?;
    if let Some(a) = a {
        if a.len() != tokens * s.k / 128 {
            return Err(unsupported());
        }
        // SAFETY: both types are repr(C) with identical q, scale, sum fields.
        let blocks = unsafe {
            std::slice::from_raw_parts(a.as_ptr().cast::<oxn::fitq::BlockAct>(), a.len())
        };
        let mut jobs: Vec<_> = slot
            .croutons
            .chunks_exact_mut(s.m * 128)
            .zip(slot.sums.chunks_exact_mut(s.m))
            .zip(slot.alphas.chunks_exact_mut(s.m))
            .zip(blocks.chunks_exact(tokens))
            .collect();
        parallel(team, &mut jobs, 1, |_, part| {
            for (((x, sum), alpha), src) in part {
                if !src.iter().all(|v| {
                    v.scale.is_normal() && v.scale > 0. && (-16384..=16384).contains(&v.sum)
                }) {
                    return Err(unsupported());
                }
                oxn::fitq::pack_crouton_k_block(x, sum, alpha, src, s.m).map_err(Error::other)?;
            }
            Ok(())
        })?;
    }
    let (scales, tail) = slot.tail.split_at_mut(4 * (1 + s.n));
    scales[..4].copy_from_slice(&p.plan.unit.to_le_bytes());
    scales[4..].copy_from_slice(bytemuck::cast_slice(&p.scales[first..]));
    tail.copy_from_slice(&signs[first / 8..]);
    if first == 0 {
        copy(team, p.weights, slot.weights, 1 << 20).map_err(Error::other)?;
    } else {
        // Input-major FQ6 stores twelve bytes per column per 16 K values.
        let stride = p.plan.n * 12;
        let width = s.n * 12;
        parallel(team, slot.weights, width, |off, part| {
            let src = &p.weights[off / width * stride..];
            for (dst, row) in part.chunks_exact_mut(width).zip(src.chunks_exact(stride)) {
                dst.copy_from_slice(&row[first * 12..]);
            }
            Ok(())
        })?;
    }
    stage.submit_scaled(qfloat).map_err(Error::other)
}
pub(super) fn wait(
    stage: &mut Staging<'_>,
    team: Team<'_>,
    tokens: usize,
    out: &mut [f32],
) -> Result<Stats> {
    let (stats, padded) = stage.wait_scaled_rows().map_err(Error::other)?;
    if !(1..=UBATCH).contains(&tokens)
        || !out.len().is_multiple_of(tokens)
        || (out.len() / tokens).checked_mul(tokens.next_multiple_of(64)) != Some(padded.len())
    {
        return Err(unsupported());
    }
    copy(
        team,
        bytemuck::cast_slice(&padded[..out.len()]),
        bytemuck::cast_slice_mut(out),
        4 << 20,
    )
    .map_err(Error::other)?;
    Ok(stats)
}
/// Input is block-major A8; zero rows pad the last physical HMX stripe.
pub fn project(
    stage: &mut Staging<'_>,
    p: &Projection<'_>,
    tokens: usize,
    a: &[Activation128],
    out: &mut [f32],
) -> Result<Stats> {
    project_impl(stage, p, tokens, a, out, false)
}
/// Approximate v73 output scaling. Keep its prefill state separate from Scaled.
pub fn project_qfloat(
    stage: &mut Staging<'_>,
    p: &Projection<'_>,
    tokens: usize,
    a: &[Activation128],
    out: &mut [f32],
) -> Result<Stats> {
    project_impl(stage, p, tokens, a, out, true)
}
fn project_impl(
    stage: &mut Staging<'_>,
    p: &Projection<'_>,
    tokens: usize,
    a: &[Activation128],
    out: &mut [f32],
    qfloat: bool,
) -> Result<Stats> {
    if out.len() != tokens.checked_mul(p.plan.n).ok_or_else(unsupported)? {
        return Err(unsupported());
    }
    submit(stage, None, p, tokens, Some(a), qfloat)?;
    wait(stage, None, tokens, out)
}
#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::*;
    use fitq::{cpu::Backend, descriptor::MatrixPlan};
    use oxn::fitq::Output;
    fn parity(stage: &mut Staging<'_>) {
        for code in [
            CodeId::T1p5,
            CodeId::Fq2,
            CodeId::Fq2p5,
            CodeId::Fq3,
            CodeId::Fq3p5,
            CodeId::Fq4,
            CodeId::Fq6,
        ] {
            // A unit of two makes the CPU output the exact doubled centred integer dot.
            let plan = MatrixPlan {
                code,
                k: 128,
                n: 128,
                unit: 2.,
                order: TileOrder::InputMajor,
            };
            let weights: Vec<_> = (0..plan.bytes().unwrap())
                .map(|i| (i * 97 + i / 17) as u8)
                .collect();
            let mut p = Projection {
                plan,
                weights: &weights,
                scales: &[1.; 128],
                out_signs: None,
            };
            let eligible = shape(&p, 17).unwrap();
            assert_eq!(eligible.m, 64);
            assert_eq!(eligible.code as usize * 16, code.spec().tile_bytes);
            assert!(shape(&p, UBATCH + 1).is_err());
            let mut a = Vec::new();
            let mut q = Vec::new();
            for r in 0..64 {
                let v = Activation128::prepare(
                    &std::array::from_fn(|i| {
                        if i == 0 {
                            127.
                        } else {
                            ((i * 31 + r * 17) % 255) as f32 - 127.
                        }
                    }),
                    None,
                )
                .unwrap();
                q.extend(v.q);
                a.push(v)
            }
            let mut cpu = vec![0.; 8192];
            for (rows, y) in a.chunks(16).zip(cpu.chunks_mut(2048)) {
                p.project(rows, y, Backend::Sdot).unwrap()
            }
            let mut raw = vec![0; 8192];
            stage
                .run(shape(&p, 64).unwrap(), &q, &weights, Output::Raw(&mut raw))
                .unwrap();
            for (i, (&v, &w)) in cpu.iter().zip(&raw).enumerate() {
                assert_eq!(
                    v,
                    shape(&p, 64)
                        .unwrap()
                        .code
                        .scale_raw_block(w, a[i / 128].sum, 2.),
                    "{code:?} lane {i}"
                )
            }
            p.out_signs = Some(&[0x55; 16]);
            let mut out = vec![0.; 2048];
            for bad in [
                0.,
                -1.,
                f32::from_bits(1),
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
            ] {
                let scales = [bad; 128];
                let invalid = Projection {
                    scales: &scales,
                    ..p
                };
                assert!(project(stage, &invalid, 16, &a[..16], &mut out).is_err());
                assert!(project_qfloat(stage, &invalid, 16, &a[..16], &mut out).is_err());
                let mut bad_a = a[..16].to_vec();
                bad_a[0].scale = bad;
                assert!(project(stage, &p, 16, &bad_a, &mut out).is_err());
                assert!(project_qfloat(stage, &p, 16, &bad_a, &mut out).is_err());
            }
            let mut bad_sum = a[..16].to_vec();
            bad_sum[0].sum = 16385;
            assert!(project(stage, &p, 16, &bad_sum, &mut out).is_err());
            assert!(project_qfloat(stage, &p, 16, &bad_sum, &mut out).is_err());
            project(stage, &p, 16, &a[..16], &mut out).unwrap();
            p.project(&a[..16], &mut cpu[..2048], Backend::Sdot)
                .unwrap();
            assert!(
                out.iter().zip(&cpu).all(|(x, y)| (x - y).abs() <= 0.01),
                "{code:?}"
            );
            project_qfloat(stage, &p, 16, &a[..16], &mut out).unwrap();
            assert!(out.iter().zip(&cpu).all(|(x, y)| (x - y).abs() <= 0.1));
        }
        assert_eq!(fitq::counters::scalar_fallbacks(), 0)
    }
    #[test]
    fn emulator() {
        let mut e = oxn::emu::Emu::new(1 << 20, 1);
        parity(
            &mut Staging::new(
                &mut e,
                Shape {
                    m: 64,
                    k: 128,
                    n: 128,
                    code: Code::Fq6,
                },
            )
            .unwrap(),
        );
    }
    #[cfg(feature = "npu-device")]
    #[test]
    #[ignore = "requires a Hexagon v73 FITQ skeleton"]
    fn live_fq6_scale_order() {
        let mut device = oxn::device::Device::open(1).unwrap();
        {
            let mut stage = Staging::new(&mut device, CAPACITY).unwrap();
            for k in [128, 2048, 8192] {
                let code = CodeId::Fq6;
                let plan = MatrixPlan {
                    code,
                    k,
                    n: 384,
                    unit: code.spec().unit,
                    order: TileOrder::InputMajor,
                };
                let w: Vec<_> = (0..plan.bytes().unwrap())
                    .map(|i| (i * 97 + i / 17) as u8)
                    .collect();
                let scales: Vec<_> = (0..plan.n).map(|i| (i + 1) as f32 / 131.).collect();
                let p = Projection {
                    plan,
                    weights: &w,
                    scales: &scales,
                    out_signs: Some(&[0x53; 48]),
                };
                let mut a: Vec<_> = (0..k / 128 * 16)
                    .map(|b| {
                        Activation128::prepare(
                            &std::array::from_fn(|i| ((i + b * 7) % 31) as f32 - 15.),
                            None,
                        )
                        .unwrap()
                    })
                    .collect();
                for exponent in [-65, -63, 0, 33, 34] {
                    for (i, x) in a.iter_mut().enumerate() {
                        x.scale = (1. + (i % 7) as f32 / 13.) * 2f32.powi(exponent);
                    }
                    let mut got = vec![0.; 16 * plan.n];
                    let mut want = vec![0.; 16 * plan.n];
                    project(&mut stage, &p, 16, &a, &mut want).unwrap();
                    p.project_hexagon_order(0, plan.n, &a, &mut got, Backend::Sdot)
                        .unwrap();
                    for (lane, (x, y)) in got.iter().zip(&want).enumerate() {
                        assert_eq!(
                            x.to_bits(),
                            y.to_bits(),
                            "K={k}, exponent={exponent}, lane={lane}"
                        );
                    }
                }
            }
        }
        device.close().unwrap();
    }

    #[cfg(feature = "npu-device")]
    #[test]
    #[ignore = "requires a Hexagon v73 FITQ skeleton"]
    fn live_fitq() {
        let mut d = oxn::device::Device::open(1).unwrap();
        parity(&mut Staging::new(&mut d, CAPACITY).unwrap());
        d.close().unwrap()
    }
}
