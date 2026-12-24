#![cfg(all(target_arch = "aarch64", forge_asm))]
use kernels_sys::{ffi, forge, gemv_lanes_raw, quantize_act, QType};
#[test]
#[ignore = "run in a fresh process with OXE_FORGE_KERNELS=on"]
fn production_shapes() {
    assert_eq!(std::env::var("OXE_FORBID_FALLBACK").as_deref(), Ok("1"));
    for ty in [QType::Q4K, QType::Q6K, QType::Q8_0] {
        for (k, n) in [
            (2048, 512),
            (2048, 1024),
            (2048, 2048),
            (2048, 4096),
            (2048, 8192),
            (2560, 10240),
            (512, 512),
            (3072, 512),
            (4096, 512),
            (6144, 512),
            (8192, 512),
            (10752, 512),
        ] {
            let mut weights = vec![0u8; n * ty.row_bytes(k)];
            for (i, block) in weights.chunks_exact_mut(ty.block_x_bytes()).enumerate() {
                for (j, b) in block.iter_mut().enumerate() {
                    *b = (i * 97 + j * 31) as u8;
                }
                let scales = if ty == QType::Q4K { 16 } else { ty.nr() };
                for h in block[..2 * scales].as_chunks_mut::<2>().0 {
                    h.copy_from_slice(&0xb019u16.to_le_bytes())
                }
            }
            let mut acts = vec![vec![0; ty.act().bytes(k)]; 8];
            let mut gold = vec![vec![0.; n]; 8];
            for (lane, (act, out)) in acts.iter_mut().zip(&mut gold).enumerate() {
                let x: Vec<_> = (0..k)
                    .map(|i| ((i * 13 + lane * 91) as i8) as f32)
                    .collect();
                quantize_act(ty.act(), &x, act);
                let reference = match ty {
                    QType::Q4K => ffi::ggml_gemv_q4_K_8x8_q8_K,
                    QType::Q6K => ffi::ggml_gemv_q6_K_8x8_q8_K,
                    _ => ffi::ggml_gemv_q8_0_4x8_q8_0,
                };
                // SAFETY: full panels, one complete activation and n writable outputs.
                unsafe {
                    reference(
                        k as i32,
                        out.as_mut_ptr(),
                        0,
                        weights.as_ptr(),
                        act.as_ptr(),
                        1,
                        n as i32,
                    )
                }
            }
            let a: Vec<_> = acts.iter().map(|v| v.as_ptr()).collect();
            for m in 1..=8 {
                let mut got = vec![vec![f32::NAN; n]; m];
                let y: Vec<_> = got.iter_mut().map(|v| v.as_mut_ptr()).collect();
                // SAFETY: same spans as the reference, disjoint rows.
                assert!(unsafe { gemv_lanes_raw(ty, k, &y, weights.as_ptr(), &a[..m], n) });
                for (u, v) in got.iter().flatten().zip(gold.iter().flatten()) {
                    assert_eq!(u.to_bits(), v.to_bits(), "{ty:?} k={k} n={n} m={m}");
                }
            }
        }
    }
    assert_eq!(forge::counters(), [432, 432, 432, 0, 0, 0, 0]);
    // A scheduler can split a projection into smaller ranges. Make that visible.
    let ty = QType::Q8_0;
    let weights = vec![0; 256 * ty.row_bytes(2048)];
    let act = vec![0; ty.act().bytes(2048)];
    let mut out = [f32::NAN; 256];
    // SAFETY: complete packed panels, one activation and 256 writable outputs.
    unsafe {
        kernels_sys::gemv_raw(
            ty,
            2048,
            out.as_mut_ptr(),
            weights.as_ptr(),
            act.as_ptr(),
            256,
        );
    }
    assert_eq!(out, [0.; 256]);
    assert_eq!(forge::counters(), [432, 432, 433, 0, 0, 0, 0]);
}
