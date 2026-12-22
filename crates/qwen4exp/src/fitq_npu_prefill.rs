//! Explicit Hexagon v73 prefill. Never retry a failed RPC on CPU.
use fitq::{activation::Activation128, code::CodeId, cpu::Projection, descriptor::TileOrder};
use oxn::fitq::{Code, Output, Scale, Shape, Staging, Stats};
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
        CodeId::Fq2p5 => Code::Fq2p5,
        CodeId::Fq3p5 => Code::Fq3p5,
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
    let projection = |i: usize| -> Result<oxn::fitq::Projection<'a>> {
        let p = row[i].projection();
        if p.out_signs.is_none() || row[i].checked()?.is_none() {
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
#[derive(Default)]
struct Host {
    x: Vec<i8>,
    alpha: Vec<f32>,
    y: Vec<f32>,
}
thread_local! {static HOST:std::cell::RefCell<Host>=std::cell::RefCell::default();}
/// Input is block-major A8; zero rows pad the last physical HMX stripe.
pub fn project(
    stage: &mut Staging<'_>,
    p: &Projection<'_>,
    tokens: usize,
    a: &[Activation128],
    out: &mut [f32],
) -> Result<Stats> {
    let s = shape(p, tokens)?;
    if a.len() != tokens * s.k / 128 || out.len() != tokens * s.n {
        return Err(unsupported());
    }
    HOST.with_borrow_mut(|Host { x, alpha, y }| {
        x.resize(s.m * s.k, 0);
        alpha.resize(s.m * s.k / 128, 1.);
        x[tokens * s.k..].fill(0);
        alpha[tokens * s.k / 128..].fill(1.);
        for (b, block) in a.chunks_exact(tokens).enumerate() {
            for (r, v) in block.iter().enumerate() {
                x[r * s.k + b * 128..][..128].copy_from_slice(&v.q);
                alpha[r * (s.k / 128) + b] = v.scale;
            }
        }
        let scale = Scale {
            alpha,
            unit: p.plan.unit,
            row: p.scales,
            signs: p.out_signs.ok_or_else(unsupported)?,
        };
        y.resize(s.m * s.n, 0.);
        let stats = stage
            .run(s, x, p.weights, Output::Scaled(scale, y))
            .map_err(Error::other)?;
        out.copy_from_slice(&y[..out.len()]);
        Ok(stats)
    })
}
#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::*;
    use fitq::{cpu::Backend, descriptor::MatrixPlan};
    fn parity(stage: &mut Staging<'_>) {
        for code in [CodeId::Fq2p5, CodeId::Fq3p5, CodeId::Fq6] {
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
                assert_eq!(v, w as f32, "{code:?} lane {i}")
            }
            p.out_signs = Some(&[0x55; 16]);
            let mut out = vec![0.; 2048];
            project(stage, &p, 16, &a[..16], &mut out).unwrap();
            p.project(&a[..16], &mut cpu[..2048], Backend::Sdot)
                .unwrap();
            assert!(
                out.iter().zip(&cpu).all(|(x, y)| (x - y).abs() <= 0.01),
                "{code:?}"
            );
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
    fn live_fitq() {
        let mut d = oxn::device::Device::open(1).unwrap();
        parity(&mut Staging::new(&mut d, CAPACITY).unwrap());
        d.close().unwrap()
    }
}
