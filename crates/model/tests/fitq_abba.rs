// SPDX-License-Identifier: MIT
//! Single-core synthetic projection timing. Both sides start with prepared activations.
#![cfg(all(target_os = "linux", target_arch = "aarch64"))]
use fitq::{
    activation::Activation128,
    code::CodeId,
    cpu::{Backend, Projection},
    descriptor::{MatrixPlan, TileOrder},
};
use kernels_sys::{quantize_act, repack, QType};
use std::time::Instant;

#[test]
#[ignore = "physical ARM64 CPU projection benchmark"]
fn fitq_abba() {
    const K: usize = 2048;
    const N: usize = 8192;
    let code = CodeId::Fq3p5;
    let plan = MatrixPlan {
        code,
        k: K,
        n: N,
        unit: code.spec().unit,
        order: TileOrder::InputMajor,
    };
    let bytes = |len: usize| -> Vec<u8> {
        (0..len)
            .map(|i| (i as u32).wrapping_mul(2654435769).to_be_bytes()[0])
            .collect()
    };
    let weights = bytes(plan.bytes().unwrap());
    let scales = vec![0.01; N];
    let proj = Projection {
        plan,
        weights: &weights,
        scales: &scales,
        out_signs: None,
    };
    for ty in [QType::Q4K, QType::Q6K] {
        let mut source = bytes(N * ty.row_bytes(K));
        for block in source.chunks_exact_mut(ty.block_bytes()) {
            // Finite FP16 scales in each synthetic block.
            if ty == QType::Q4K {
                block[..4].copy_from_slice(&[0, 32, 0, 32]);
            } else {
                block[208..].copy_from_slice(&[0, 32]);
            }
        }
        let mut w = vec![0; source.len()];
        repack(ty, &source, &mut w, N, K);
        for m in [4, 8] {
            let x: Vec<_> = (0..m * K)
                .map(|i| ((i * 71 + i / 97) as i8) as f32 / 128.)
                .collect();
            let mut a = vec![Activation128::prepare(&[0.; 128], None).unwrap(); m * K / 128];
            Activation128::prepare_rows(&x, K, None, &mut a).unwrap();
            let stride = ty.act().bytes(K);
            let mut other = vec![0; m * stride];
            for (input, packed) in x
                .as_chunks::<{ 4 * K }>()
                .0
                .iter()
                .zip(other.chunks_exact_mut(4 * stride))
            {
                let rows: [Vec<u8>; 4] = std::array::from_fn(|i| {
                    let mut row = vec![0; stride];
                    quantize_act(ty.act(), &input[i * K..][..K], &mut row);
                    row
                });
                let ptrs = rows.each_ref().map(|row| row.as_ptr());
                // SAFETY: four full quantized K rows and an equally sized destination.
                unsafe {
                    kernels_sys::interleave_rows4_raw(ty.act(), &ptrs, packed.as_mut_ptr(), K);
                }
            }
            let mut out = vec![0.; m * N];
            for fit in [false, true, true, false] {
                let mut run = || {
                    if fit {
                        proj.project(&a, &mut out, Backend::Sdot).unwrap();
                    } else {
                        for (y, b) in out
                            .as_chunks_mut::<{ 4 * N }>()
                            .0
                            .iter_mut()
                            .zip(other.chunks_exact(4 * stride))
                        {
                            // SAFETY: N complete repacked weight rows, four interleaved
                            // activation rows, and a disjoint 4-by-N result with stride N.
                            unsafe {
                                kernels_sys::gemm_raw(
                                    ty,
                                    K,
                                    y.as_mut_ptr(),
                                    N,
                                    w.as_ptr(),
                                    b.as_ptr(),
                                    4,
                                    N,
                                );
                            }
                        }
                    }
                    std::hint::black_box(&out);
                };
                run();
                let now = Instant::now();
                for _ in 0..16 {
                    run();
                }
                let us = now.elapsed().as_secs_f64() * 1e6 / 16.;
                assert!(out.iter().all(|v| v.is_finite()));
                assert_eq!(fitq::counters::scalar_fallbacks(), 0);
                println!("M={m} base={ty:?} fit={fit} us={us:.2}");
            }
        }
    }
}
