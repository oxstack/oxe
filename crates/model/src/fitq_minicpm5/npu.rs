//! Full projection microbatches only. A backend failure aborts the prompt.
use super::*;
use oxn::fitq::{Code, Output, Scale, Shape, Staging};

pub(super) fn staging<'a>(backend: &'a mut Prefill<'_>, g: Geometry) -> Result<Staging<'a>> {
    // A single envelope covers the widest output (Q), deepest input (dense down)
    // and any mix of codes, including raw Plain8 panels.
    let shape = Shape {
        m: 64,
        k: g.dense.max(g.hidden).max(g.heads * HEAD),
        n: g.dense.max(g.hidden).max(2 * g.heads * HEAD),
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
    pub(super) qfloat: bool,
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
        let code = code(m)?;
        let n = m.plan.n;
        let k = m.plan.k;
        let blocks = k / 128;
        let shape = Shape {
            m: BATCH,
            k,
            n,
            code,
        };
        shape.sizes(m.out_signs.is_some()).map_err(Error::other)?;
        ensure(
            blocks > 0
                && !a.is_empty()
                && a.len().is_multiple_of(blocks)
                && a.len() <= blocks * BATCH
                && m.scales.len() == n,
        )?;
        let count = a.len() / blocks;
        // Match ARM64's parenthesization: partial * (row * unit).
        let Self {
            qfloat,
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
                let off = i % count * blocks + i / count;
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
                .run(
                    shape,
                    q,
                    m.weights,
                    if *qfloat {
                        Output::ScaledQFloat(scale, y)
                    } else {
                        Output::Scaled(scale, y)
                    },
                )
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

            for (i, group) in a.chunks_exact(count).enumerate() {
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
                        *o += code.scale_raw_block(v, b.sum, b.scale);
                    }
                }
            }
            for row in y.chunks_exact_mut(n).take(count) {
                for (o, s) in row.iter_mut().zip(scales.iter()) {
                    *o *= s;
                }
            }
        }
        y.truncate(count * n);
        ensure(y.iter().all(|x| x.is_finite()))?;
        Ok(())
    }
}

fn code(m: &Matrix<'_>) -> Result<Code> {
    ensure(m.plan.order == fitq::descriptor::TileOrder::InputMajor)?;
    Ok(match m.plan.code {
        CodeId::Fq2 => Code::Fq2,
        CodeId::T1p5 => Code::T1p5,
        CodeId::Fq2p5 => Code::Fq2p5,
        CodeId::Fq3 => Code::Fq3,
        CodeId::Fq3p5 => Code::Fq3p5,
        CodeId::Fq4 => Code::Fq4,
        CodeId::Fq6 => Code::Fq6,
        CodeId::Plain8 => Code::Plain8,
        _ => return Err(invalid()),
    })
}

fn projection<'a>(m: &'a Matrix<'_>) -> Result<oxn::fitq::Projection<'a>> {
    Ok(oxn::fitq::Projection {
        code: code(m)?,
        weights: m.weights,
        unit: m.plan.unit,
        row: &m.scales,
        out_signs: m.out_signs,
    })
}
impl Buffers {
    // Fused MoE always rotates intermediate values. Mixed rotation and
    // distinct gate/up activation groups stay on the CPU.
    pub(super) fn hot(
        &mut self,
        stage: &mut Staging<'_>,
        e: &load::Expert<'_>,
        rows: &[(usize, f32)],
        input: &[Activation128],
        out: &mut Vec<f32>,
    ) -> Result<bool> {
        let k = e.gate.plan.k;
        let ff = e.gate.plan.n;
        if !self.qfloat
            || rows.len() < 16
            || e.gate.signs != e.up.signs
            || e.down.signs.is_empty()
            || [&e.gate, &e.up, &e.down]
                .iter()
                .any(|m| m.out_signs.is_none() || code(m).is_err())
        {
            return Ok(false);
        }
        ensure(input.len() == BATCH * (k / 128))?;
        self.q.clear();
        self.alpha.clear();
        for &(t, _) in rows {
            for group in input.as_chunks::<BATCH>().0 {
                self.q.extend_from_slice(&group[t].q);
                self.alpha.push(group[t].scale);
            }
        }
        let expert = oxn::fitq::Expert {
            act: &self.q,
            alpha: &self.alpha,
            gate: projection(&e.gate)?,
            up: projection(&e.up)?,
            down: projection(&e.down)?,
            down_signs: Some(e.down.signs),
        };
        out.resize(rows.len() * k, 0.);
        stage.moe(k, ff, &[expert], out).map_err(Error::other)?;
        ensure(out.iter().all(|v| v.is_finite()))?;
        Ok(true)
    }
}
