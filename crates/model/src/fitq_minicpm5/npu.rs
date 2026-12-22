//! Full attention microbatches only. A backend failure aborts the prompt.
use super::*;
use oxn::fitq::{Code, Output, Scale, Shape, Staging};

pub(super) fn staging<'a>(backend: &'a mut Prefill<'_>, g: Geometry) -> Result<Staging<'a>> {
    // A single envelope covers the widest output (Q), deepest input (O)
    // and any mix of codes, including raw Plain8 panels.
    let shape = Shape {
        m: 64,
        k: g.hidden.max(g.heads * HEAD),
        n: g.hidden.max(2 * g.heads * HEAD),
        code: Code::Plain8,
    };
    match backend {
        Prefill::Cpu => return Err(invalid()),
        Prefill::Emulator(e) => Staging::new(*e, shape),
        #[cfg(feature = "npu-device")]
        Prefill::Device(d) => Staging::new(*d, shape),
    }
    .map_err(Error::other)
}
#[derive(Default)]
pub(super) struct Buffers {
    q: Vec<i8>,
    alpha: Vec<f32>,
    raw: Vec<i32>,
    panel: Vec<u8>,
    scales: Vec<f32>,
}
impl Buffers {
    pub(super) fn project(
        &mut self,
        stage: &mut Staging<'_>,
        y: &mut Vec<f32>,
        m: &Matrix<'_>,
        a: &[Activation128],
    ) -> Result<()> {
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
        let Self {
            q,
            alpha,
            raw,
            panel,
            scales,
        } = self;
        scales.clear();
        scales.extend(m.scales.iter().map(|v| v * m.plan.unit));
        y.clear();
        y.resize(shape.m * n, 0.);
        if let Some(signs) = m.out_signs {
            q.clear();
            q.resize(shape.m * k, 0);
            alpha.clear();
            alpha.resize(shape.m * blocks, 0.);
            for (i, b) in a.iter().enumerate() {
                let off = i % BATCH * blocks + i / BATCH;
                q[off * 128..][..128].copy_from_slice(&b.q);
                alpha[off] = b.scale;
            }
            let scale = Scale {
                alpha,
                unit: 1.,
                row: scales,
                signs,
            };
            stage
                .run(shape, q, m.weights, Output::Scaled(scale, y))
                .map_err(Error::other)?;
        } else {
            // Scaled mode unconditionally performs inverse rotation. For an
            // unrotated output, keep each K128 doubled integer separate until
            // its activation scale has been applied, in CPU accumulation order.
            let shape = Shape { k: 128, ..shape };

            q.clear();
            q.resize(shape.m * 128, 0);
            raw.resize(shape.m * n, 0);
            let stride = m.weights.len() / blocks;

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
                    .run(shape, q, weights, Output::Raw(raw))
                    .map_err(Error::other)?;
                for ((dst, src), b) in y.chunks_exact_mut(n).zip(raw.chunks_exact(n)).zip(group) {
                    for (o, &v) in dst.iter_mut().zip(src) {
                        *o += v as f32 * (0.5 * b.scale);
                    }
                }
            }
            for row in y.chunks_exact_mut(n) {
                for (o, s) in row.iter_mut().zip(scales.iter()) {
                    *o *= s;
                }
            }
        }
        y.truncate(BATCH * n);
        ensure(y.iter().all(|x| x.is_finite()))?;
        Ok(())
    }
}
