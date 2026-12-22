//! Explicit 64-row dense placement. Staging owns the four checked mappings;
//! no automatic selection and no retry on the CPU after submission failure.
use super::*;
use fitq::{activation::Activation128, code::CodeId, descriptor::TileOrder};
use oxn::fitq::{Code, Output, Scale, Shape as HmxShape, Staging};

impl NemoFitq {
    /// Bounded-output counterpart for long prompts. A 64 x 4096 x 8192
    /// Plain8 staging envelope covers all Nano panels, including dense down
    /// (submitted as K128 partials).
    pub fn prefill_hexagon_last(&mut self, tokens: &[u32], stage: &mut Staging<'_>) -> Result<Row> {
        let qfloat = self.qfloat;
        self.run(
            tokens,
            Some(&mut |store, id, x| query(store, id, x, stage, qfloat)),
            true,
        )?
        .pop()
        .ok_or_else(invalid)
    }
    /// Submit input-major Q/K/V/O and FFN matrices. The caller
    /// supplies staging for the largest panel. Short tails run on CPU.
    pub fn prefill_hexagon(&mut self, tokens: &[u32], stage: &mut Staging<'_>) -> Result<Batch> {
        let qfloat = self.qfloat;
        self.run(
            tokens,
            Some(&mut |store, id, x| query(store, id, x, stage, qfloat)),
            false,
        )
    }
}
fn query(
    store: &Store,
    id: usize,
    x: &Batch,
    stage: &mut Staging<'_>,
    qfloat: bool,
) -> Result<Batch> {
    let d = store.descriptors[id];
    if d.order != TileOrder::InputMajor {
        return Err(invalid());
    }
    let code = match d.code {
        CodeId::Fq2 => Code::Fq2,
        CodeId::Fq2p5 => Code::Fq2p5,
        CodeId::Fq3 => Code::Fq3,
        CodeId::Fq3p5 => Code::Fq3p5,
        CodeId::Fq4 => Code::Fq4,
        CodeId::Fq6 => Code::Fq6,
        CodeId::Plain8 => Code::Plain8,
        _ => return Err(invalid()),
    };
    let shape = HmxShape {
        m: x.len(),
        n: d.n as usize,
        k: d.k as usize,
        code,
    };
    // An input-major matrix is a sequence of K16 strips. Split wide
    // GDP keys (9216) and dense up (12288) only at rotation boundaries.
    let mut scratch = vec![];
    let p = store.projection(id, &mut scratch)?;
    let signs = store.signs(id)?.as_chunks::<16>().0;
    let mut act = Vec::with_capacity(shape.m * shape.k);
    let mut alpha = Vec::with_capacity(shape.m * shape.k / 128);
    for row in x {
        for (b, block) in row.as_chunks::<128>().0.iter().enumerate() {
            let a = Activation128::prepare(block, signs.get(b))?;
            act.extend(a.q);
            alpha.push(a.scale);
        }
    }
    let row: Row = p.scales.iter().map(|s| s * d.unit).collect();
    let mut rows = vec![vec![0.; shape.n]; shape.m];
    let mut packed = Vec::new();
    let mut out = Vec::new();
    for start in (0..shape.n).step_by(8192) {
        let n = (shape.n - start).min(8192);
        let panel = HmxShape { n, ..shape };
        let weights = if n == shape.n {
            p.weights
        } else if code == Code::Plain8 {
            &p.weights[start * shape.k..][..n * shape.k]
        } else {
            packed.clear();
            let stride = code as usize;
            for strip in p.weights.chunks_exact(shape.n * stride) {
                packed.extend_from_slice(&strip[start * stride..][..n * stride]);
            }
            &packed
        };
        let scales = &row[start..][..n];
        out.resize(shape.m * n, 0.);
        if let Some(bits) = p.out_signs.filter(|_| shape.k <= 8192) {
            let scale = Scale {
                alpha: &alpha,
                unit: 1.,
                row: scales,
                signs: &bits[start / 8..][..n / 8],
            };
            stage
                .run(
                    panel,
                    &act,
                    weights,
                    if qfloat {
                        Output::ScaledQFloat(scale, &mut out)
                    } else {
                        Output::Scaled(scale, &mut out)
                    },
                )
                .map_err(Error::other)?;
        } else {
            // Dense down has K=12288. Preserve the exact K128 reduction
            // order and perform the inverse rotation once after the sum.
            let blocks = shape.k / 128;
            let mut input = Vec::with_capacity(shape.m * 128);
            let mut plain = Vec::with_capacity(n * 128);
            let mut raw = vec![0; out.len()];
            out.fill(0.);
            for b in 0..blocks {
                input.clear();
                for x in act.chunks_exact(shape.k) {
                    input.extend_from_slice(&x[b * 128..][..128]);
                }
                let w = if code == Code::Plain8 {
                    plain.clear();
                    for w in weights.chunks_exact(shape.k) {
                        plain.extend_from_slice(&w[b * 128..][..128]);
                    }
                    &plain[..]
                } else {
                    let stride = weights.len() / blocks;
                    &weights[b * stride..][..stride]
                };
                stage
                    .run(
                        HmxShape { k: 128, ..panel },
                        &input,
                        w,
                        Output::Raw(&mut raw),
                    )
                    .map_err(Error::other)?;
                for ((dst, src), a) in out
                    .chunks_exact_mut(n)
                    .zip(raw.chunks_exact(n))
                    .zip(alpha.chunks_exact(blocks))
                {
                    for (y, &v) in dst.iter_mut().zip(src) {
                        *y += v as f32 * (0.5 * a[b]);
                    }
                }
            }
            for dst in out.chunks_exact_mut(n) {
                for (y, s) in dst.iter_mut().zip(scales) {
                    *y *= s;
                }
                if let Some(bits) = p.out_signs {
                    inverse(dst, &bits[start / 8..]);
                }
            }
        }
        if !out.iter().all(|v| v.is_finite()) {
            return Err(invalid());
        }
        for (dst, y) in rows.iter_mut().zip(out.chunks_exact(n)) {
            dst[start..][..n].copy_from_slice(y);
        }
    }
    Ok(rows)
}

fn inverse(dst: &mut [f32], bits: &[u8]) {
    for (block, signs) in dst
        .as_chunks_mut::<128>()
        .0
        .iter_mut()
        .zip(bits.as_chunks::<16>().0)
    {
        for step in [1, 2, 4, 8, 16, 32, 64] {
            for pair in block.chunks_exact_mut(step * 2) {
                let (l, r) = pair.split_at_mut(step);
                for (a, b) in l.iter_mut().zip(r) {
                    (*a, *b) = (*a + *b, *a - *b);
                }
            }
        }
        for (i, x) in block.iter_mut().enumerate() {
            *x *= 1. / 128f32.sqrt();
            if signs[i / 8] & (1 << (i % 8)) != 0 {
                *x = -*x;
            }
        }
    }
}
#[cfg(all(test, target_arch = "aarch64"))]
#[test]
fn integer_equivalence() {
    use fitq::{
        cpu::{Backend, Projection},
        descriptor::MatrixPlan,
    };
    // Exactly one K block; scale by two to expose the integer numerator
    // via the native FP32 epilogue. Every possible result fits in 24 bits.
    let mut emu = oxn::emu::Emu::new(1 << 20, 1);
    for (code, cpu) in [
        (Code::Fq2, CodeId::Fq2),
        (Code::Fq2p5, CodeId::Fq2p5),
        (Code::Fq3, CodeId::Fq3),
        (Code::Fq3p5, CodeId::Fq3p5),
        (Code::Fq4, CodeId::Fq4),
        (Code::Fq6, CodeId::Fq6),
        (Code::Plain8, CodeId::Plain8),
    ] {
        let shape = HmxShape {
            m: 64,
            k: 128,
            n: 32,
            code,
        };
        let mut stage = Staging::new(&mut emu, shape).unwrap();
        let plan = MatrixPlan {
            code: cpu,
            n: 32,
            k: 128,
            order: TileOrder::InputMajor,
            unit: 1.,
        };
        let weights: Vec<_> = (0..plan.bytes().unwrap())
            .map(|i| (i * 73 + i / 17) as u8)
            .collect();
        let p = Projection {
            plan,
            weights: &weights,
            scales: &[2.; 32],
            out_signs: None,
        };
        let a: Vec<_> = (0..64)
            .map(|i| {
                let mut b = Activation128::prepare(
                    &std::array::from_fn(|j| ((i * 31 + j * 11) % 251) as f32 - 120.),
                    Some(&[0x9c; 16]),
                )
                .unwrap();
                b.scale = 1.;
                b
            })
            .collect();
        let act: Vec<_> = a.iter().flat_map(|x| x.q).collect();
        let mut raw = vec![0; 64 * 32];
        stage
            .run(shape, &act, &weights, Output::Raw(&mut raw))
            .unwrap();
        for (blocks, want) in a.as_chunks::<16>().0.iter().zip(raw.as_chunks::<512>().0) {
            let mut got = vec![0.; 16 * 32];
            p.project(blocks, &mut got, Backend::Auto).unwrap();
            for (x, &y) in got.iter().zip(want) {
                assert_eq!(*x, y as f32, "{code:?}")
            }
        }
    }
    assert_eq!(fitq::counters::scalar_fallbacks(), 0);
}
