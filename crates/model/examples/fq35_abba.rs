// SPDX-License-Identifier: MIT
//! Single-core hot projection ABBA. Packed weights and activations are prepared off clock.
use fitq::{
    activation::Activation128,
    code::CodeId,
    cpu::{Backend, Projection},
    descriptor::{MatrixPlan, TileOrder},
};
use kernels_sys::{gemv_lanes_raw, quantize_act, repack, QType};
use std::time::Instant;

const N: usize = 2048;
const K: usize = 2048;

fn main() -> std::io::Result<()> {
    let code = CodeId::Fq3p5;
    let plan = MatrixPlan {
        code,
        n: N,
        k: K,
        order: TileOrder::InputMajor,
        unit: code.spec().unit,
    };
    let weights = vec![85; plan.bytes()?];
    let p = Projection {
        plan,
        weights: &weights,
        scales: &[1.; N],
        out_signs: None,
    };
    let x = std::array::from_fn::<_, K, _>(|i| (i % 113) as f32 - 55.);
    for ty in [QType::Q4K, QType::Q6K] {
        let mut raw = vec![37; ty.row_bytes(K) * N];
        for b in raw.chunks_exact_mut(ty.block_bytes()) {
            if ty == QType::Q4K {
                b[..4].copy_from_slice(&[0, 32, 0, 32]);
            } else {
                b[208..].copy_from_slice(&[0, 32]);
            }
        }
        let mut w = vec![0; raw.len()];
        repack(ty, &raw, &mut w, N, K);
        let mut a = vec![0; ty.act().bytes(K)];
        quantize_act(ty.act(), &x, &mut a);
        for m in [1, 4, 8, 16] {
            let mut batch = Vec::new();
            for block in x.as_chunks::<128>().0 {
                batch.extend(std::iter::repeat_n(Activation128::prepare(block, None)?, m));
            }
            let inputs = vec![a.as_ptr(); m];
            let mut y = vec![0.; N * m];
            let mut z = vec![0.; N * m];
            let outputs: Vec<_> = z
                .as_chunks_mut::<N>()
                .0
                .iter_mut()
                .map(|r| r.as_mut_ptr())
                .collect();
            let mut times = [Vec::new(), Vec::new()];
            for round in 0..=10 {
                for i in [0, 1, 1, 0] {
                    let start = Instant::now();
                    if i == 0 {
                        // SAFETY: m disjoint N-row outputs, m live quantized K-vectors
                        // and one repacked N x K matrix of the matching type.
                        assert!(unsafe { gemv_lanes_raw(ty, K, &outputs, w.as_ptr(), &inputs, N) });
                    } else {
                        p.project(&batch, &mut y, Backend::Sdot)?;
                    }
                    let elapsed = start.elapsed().as_secs_f64();
                    if round > 0 {
                        times[i].push(elapsed);
                    }
                }
            }
            assert!(y.iter().chain(&z).all(|v| v.is_finite()));
            let [base, fit] = times.map(|mut v| {
                v.sort_by(f64::total_cmp);
                (v[9] + v[10]) / 2.
            });
            println!(
                "{ty:?} {m} {:.2} {:.2} {:.3}",
                w.len() as f64 / base / 1e9,
                weights.len() as f64 / fit / 1e9,
                base / fit
            );
        }
    }
    assert_eq!(fitq::counters::scalar_fallbacks(), 0);
    Ok(())
}
