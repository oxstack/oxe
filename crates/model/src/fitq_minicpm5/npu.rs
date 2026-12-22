//! Full attention microbatches only. A backend failure aborts the prompt.
use super::*;
use oxn::fitq::{Code, Output, Scale, Shape, Staging};

fn staging<'a>(backend: &'a mut Prefill<'_>, shape: Shape) -> Result<Staging<'a>> {
    match backend {
        Prefill::Cpu => return Err(invalid()),
        Prefill::Emulator(e) => Staging::new(*e, shape),
        #[cfg(feature = "npu-device")]
        Prefill::Device(d) => Staging::new(*d, shape),
    }
    .map_err(Error::other)
}
pub(super) fn project(
    backend: &mut Prefill<'_>,
    m: &Matrix<'_>,
    a: &[Activation128],
) -> Result<Vec<f32>> {
    ensure(m.plan.order == fitq::descriptor::TileOrder::InputMajor)?;
    let code = match m.plan.code {
        CodeId::Fq2 => Code::Fq2,
        CodeId::Fq2p5 => Code::Fq2p5,
        CodeId::Fq3 => Code::Fq3,
        CodeId::Fq3p5 => Code::Fq3p5,
        CodeId::Fq4 => Code::Fq4,
        CodeId::Fq6 => Code::Fq6,
        CodeId::Plain8 => Code::Plain8,
        _ => return Err(invalid()),
    };
    let n = m.plan.n;
    let k = m.plan.k;
    let blocks = k / 128;
    let shape = Shape {
        m: BATCH.next_multiple_of(64),
        k,
        n,
        code,
    };
    shape.sizes(m.out_signs.is_some()).map_err(Error::other)?;
    // Match ARM64's parenthesization: partial * (row * unit).
    let scales: Vec<_> = m.scales.iter().map(|v| v * m.plan.unit).collect();
    let mut y = vec![0.; shape.m * n];
    if let Some(signs) = m.out_signs {
        let mut q = vec![0; shape.m * k];
        let mut alpha = vec![0.; shape.m * blocks];
        for (i, b) in a.iter().enumerate() {
            let off = i % BATCH * blocks + i / BATCH;
            q[off * 128..][..128].copy_from_slice(&b.q);
            alpha[off] = b.scale;
        }
        let scale = Scale {
            alpha: &alpha,
            unit: 1.,
            row: &scales,
            signs,
        };
        staging(backend, shape)?
            .run(shape, &q, m.weights, Output::Scaled(scale, &mut y))
            .map_err(Error::other)?;
    } else {
        // Scaled mode unconditionally performs inverse rotation. For an
        // unrotated output, keep each K128 doubled integer separate until
        // its activation scale has been applied, in CPU accumulation order.
        let shape = Shape { k: 128, ..shape };
        let mut stage = staging(backend, shape)?;
        let mut q = vec![0; shape.m * 128];
        let mut raw = vec![0; shape.m * n];
        let stride = m.weights.len() / blocks;
        let mut panel = Vec::new();
        for (i, group) in a.as_chunks::<BATCH>().0.iter().enumerate() {
            for (r, b) in group.iter().enumerate() {
                q[r * 128..][..128].copy_from_slice(&b.q);
            }
            let weights = if code == Code::Plain8 {
                panel.clear();
                for row in m.weights.chunks_exact(k) {
                    panel.extend_from_slice(&row[i * 128..][..128]);
                }
                &panel[..]
            } else {
                &m.weights[i * stride..][..stride]
            };
            stage
                .run(shape, &q, weights, Output::Raw(&mut raw))
                .map_err(Error::other)?;
            for ((dst, src), b) in y.chunks_exact_mut(n).zip(raw.chunks_exact(n)).zip(group) {
                for (o, &v) in dst.iter_mut().zip(src) {
                    *o += v as f32 * (0.5 * b.scale);
                }
            }
        }
        for row in y.chunks_exact_mut(n) {
            for (o, s) in row.iter_mut().zip(&scales) {
                *o *= s;
            }
        }
    }
    y.truncate(BATCH * n);
    ensure(y.iter().all(|x| x.is_finite()))?;
    Ok(y)
}
