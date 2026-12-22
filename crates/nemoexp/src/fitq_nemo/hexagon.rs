//! Explicit 64-row mixer-Q placement. Staging owns the four checked mappings;
//! no automatic selection and no retry on the CPU after submission failure.
use super::*;
use fitq::{activation::Activation128, code::CodeId, descriptor::TileOrder};
use oxn::fitq::{Code, Output, Scale, Shape as HmxShape, Staging};

impl NemoFitq {
    /// Submit each mixer's query projection to a caller-owned v73 session.
    /// Other projections retain their native CPU placement. Requires FITQ2
    /// input-major Q with 128-wide inverse rotations and an HMX code.
    pub fn prefill_hexagon(
        &mut self,
        tokens: &[u32; 64],
        stage: &mut Staging<'_>,
    ) -> Result<Batch> {
        self.run(tokens, Some(&mut |store, id, x| query(store, id, x, stage)))
    }
}
fn query(store: &Store, id: usize, x: &Batch, stage: &mut Staging<'_>) -> Result<Batch> {
    let d = store.descriptors[id];
    if d.order != TileOrder::InputMajor || d.rot_out != 128 {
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
    shape.sizes(true).map_err(Error::other)?;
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
    // Match fitq_scale's multiplication order (unit * row before output).
    let row: Row = p.scales.iter().map(|s| s * d.unit).collect();
    let mut out = vec![0.; shape.m * shape.n];
    stage
        .run(
            shape,
            &act,
            p.weights,
            Output::Scaled(
                Scale {
                    alpha: &alpha,
                    unit: 1.,
                    row: &row,
                    signs: p.out_signs.ok_or_else(invalid)?,
                },
                &mut out,
            ),
        )
        .map_err(Error::other)?;
    Ok(finite(out)?
        .chunks_exact(shape.n)
        .map(<[f32]>::to_vec)
        .collect())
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
