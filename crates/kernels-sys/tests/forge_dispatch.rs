#![cfg(all(target_arch = "aarch64", forge_asm))]
use kernels_sys::{ffi, forge, gemv_lanes_raw, quantize_act, QType};

// Dispatch counters are process-wide, including when both ignored tests run together.
static DISPATCH: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn counts_since(start: [u64; 7]) -> [u64; 7] {
    let now = forge::counters();
    std::array::from_fn(|i| now[i] - start[i])
}

#[test]
#[ignore = "run in a fresh process with OXE_FORGE_DISPATCH=on"]
fn production_shapes() {
    let _guard = DISPATCH.lock().unwrap();
    let start = forge::counters();
    let hits_before = forge::forge_hits();
    assert_eq!(std::env::var("OXE_FORBID_FALLBACK").as_deref(), Ok("1"));
    for ty in [QType::Q4K, QType::Q6K, QType::Q8_0] {
        for (k, n) in [
            // Qwen4 experts and MiniCPM5 attention and shared projections.
            (2048, 512),
            (2048, 1024),
            (2048, 2048),
            (2048, 4096),
            (2048, 8192),
            // Nanbeige gate projections.
            (2560, 10240),
            (3072, 10752),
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
            let mut expert = vec![f32::NAN; n];
            // SAFETY: complete expert panel and one packed activation.
            unsafe {
                kernels_sys::gemv_expert_1lane_raw(
                    ty,
                    k,
                    expert.as_mut_ptr(),
                    weights.as_ptr(),
                    acts[0].as_ptr(),
                    n,
                );
            }
            assert!(expert
                .iter()
                .zip(&gold[0])
                .all(|(x, y)| x.to_bits() == y.to_bits()));
            let a: Vec<_> = acts.iter().map(|v| v.as_ptr()).collect();
            let mut packed = vec![0; 4 * acts[0].len()];
            let stride = n + 8;
            let mut reference = vec![0.; 4 * stride];
            let mut got = reference.clone();
            let kernel = match ty {
                QType::Q4K => ffi::ggml_gemm_q4_K_8x8_q8_K,
                QType::Q6K => ffi::ggml_gemm_q6_K_8x8_q8_K,
                _ => ffi::ggml_gemm_q8_0_4x8_q8_0,
            };
            // SAFETY: four complete rows, packed weights and padded output stride.
            unsafe {
                kernels_sys::interleave_rows4_raw(
                    ty.act(),
                    a[..4].try_into().unwrap(),
                    packed.as_mut_ptr(),
                    k,
                );
                kernel(
                    k as i32,
                    reference.as_mut_ptr(),
                    stride,
                    weights.as_ptr(),
                    packed.as_ptr(),
                    4,
                    n as i32,
                );
                kernels_sys::gemm_raw(
                    ty,
                    k,
                    got.as_mut_ptr(),
                    stride,
                    weights.as_ptr(),
                    packed.as_ptr(),
                    4,
                    n,
                );
            }
            for (u, v) in got.iter().zip(&reference) {
                assert_eq!(u.to_bits(), v.to_bits(), "gemm {ty:?} k={k} n={n}");
            }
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
    // Apple Linux auto leaves expert, multi-lane and GEMM paths native.
    // Only the single-lane call for each of thirteen shapes enters Forge.
    let hits = if cfg!(target_os = "linux")
        && env!("FORGE_APPLE") == "true"
        && std::env::var("OXE_FORGE_DISPATCH").as_deref() == Ok("auto")
    {
        13
    } else if sched::is_snapdragon() {
        // Only expert, single-row and GEMM dispatches go through Forge.
        13 * (1 + 1 + 4)
    } else {
        533
    };
    assert_eq!(counts_since(start), [hits, hits, hits, 0, 0, 0, 0]);
    assert_eq!(forge::forge_hits() - hits_before, hits * 3);
    assert_eq!(forge::forge_fallbacks(), 0);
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
    assert_eq!(counts_since(start), [hits, hits, hits + 1, 0, 0, 0, 0]);
}

#[test]
#[ignore = "fresh process with Forge enabled"]
fn mixed_quant_reduction_order() {
    let _guard = DISPATCH.lock().unwrap();
    let hits_before = forge::forge_hits();
    assert!(forge::multi_enabled());
    let (k, n) = (2048, 256);
    for ty in [QType::Q4K, QType::Q6K, QType::Q8_0] {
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
        let mut acts = vec![vec![0; ty.act().bytes(k)]; 16];
        let mut gold = vec![vec![0.; n]; 16];
        for (lane, (act, out)) in acts.iter_mut().zip(&mut gold).enumerate() {
            let x: Vec<_> = (0..k)
                .map(|i| ((i * 13 + lane * 91) as i8) as f32)
                .collect();
            quantize_act(ty.act(), &x, act);
            // SAFETY: a full panel, packed input and disjoint destination.
            assert!(unsafe {
                gemv_lanes_raw(
                    ty,
                    k,
                    &[out.as_mut_ptr()],
                    weights.as_ptr(),
                    &[act.as_ptr()],
                    n,
                )
            });
        }
        let a: Vec<_> = acts.iter().map(|v| v.as_ptr()).collect();
        for m in [4, 8, 16] {
            let mut got = vec![vec![f32::NAN; n]; m];
            let y: Vec<_> = got.iter_mut().map(|v| v.as_mut_ptr()).collect();
            // SAFETY: same spans as the reference, disjoint rows.
            assert!(unsafe { gemv_lanes_raw(ty, k, &y, weights.as_ptr(), &a[..m], n) });
            for (u, v) in got.iter().flatten().zip(gold.iter().flatten()) {
                assert_eq!(u.to_bits(), v.to_bits(), "{ty:?} k={k} n={n} m={m}");
            }
        }
    }
    assert_eq!(forge::forge_fallbacks(), 0);
    assert_eq!(
        forge::forge_hits() - hits_before,
        3 * if sched::is_snapdragon() {
            16
        } else {
            16 + 4 + 8 + 16
        }
    );
}
