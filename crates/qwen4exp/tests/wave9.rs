//! Exercise the actual graph archive (including its private production ggml)
//! and the kernels-sys archive in the same link as the flash server.
#![cfg(target_arch = "aarch64")]
use kernels_sys::{gemv, ops, quantize_act, repack, wave9, ActType, QType};
use qwen4exp::qwen4_experts::{FF_EXP as R, N_EMBD as K};

unsafe extern "C" {
    fn fg_vec_swiglu(n: i32, y: *mut f32, gate: *const f32, up: *const f32);
}

#[test]
fn expert_matches_production_and_packed_down() {
    let mut seed = 12971_u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    for ty in [QType::Q4K, QType::Q6K] {
        let mut panel = || {
            let bytes = ty.row_bytes(K) * R;
            let mut raw: Vec<u8> = (0..bytes).map(|_| (next() >> 24) as u8).collect();
            for b in raw.chunks_exact_mut(ty.row_bytes(256)) {
                // Keep generated scale halves finite. Alternate signs and
                // cover both ordinary logits and the exp overflow split.
                let d = ((next() & 0x83ff) | 0x0c00) as u16;
                if ty == QType::Q4K {
                    b[..2].copy_from_slice(&d.to_le_bytes());
                    b[2..4].copy_from_slice(&0x1000u16.to_le_bytes());
                } else {
                    b[208..].copy_from_slice(&d.to_le_bytes());
                }
            }
            let mut packed = vec![0; bytes + 2];
            repack(ty, &raw, &mut packed[2..], R, K);
            packed
        };
        let (gate, up) = (panel(), panel());
        for scale in [0., 0.125, 1., 64.] {
            let x: Vec<_> = (0..K)
                .map(|_| (next() as i32 as f32) * (scale / 2147483648.))
                .collect();
            let mut a = vec![0; ActType::Q8K.bytes(K) + 4];
            quantize_act(ActType::Q8K, &x, &mut a[4..]);
            let mut g = [0.; R];
            let mut u = [0.; R];
            let mut reference = [0.; R];
            let mut out = [123.; R + 2];
            gemv(ty, K, &mut g, &gate[2..], &a[4..]);
            gemv(ty, K, &mut u, &up[2..], &a[4..]);
            // SAFETY: exactly R complete rows and K Q8_K inputs, all
            // allocations disjoint. The one-float offset tests unaligned SIMD.
            let used = unsafe {
                fg_vec_swiglu(R as i32, reference.as_mut_ptr(), g.as_ptr(), u.as_ptr());
                wave9::expert(
                    ty,
                    gate[2..].as_ptr(),
                    up[2..].as_ptr(),
                    a[4..].as_ptr(),
                    out[1..].as_mut_ptr(),
                )
            };
            assert_eq!(
                used,
                kernels_sys::fused::enabled() && kernels_sys::split_quant_supported()
            );
            if !used {
                assert!(out.iter().all(|v| *v == 123.));
                ops::swiglu(&g, &u, &mut out[1..=R]);
            }
            assert_eq!((out[0], out[R + 1]), (123., 123.));
            for i in 0..R {
                assert_eq!(
                    out[i + 1].to_bits(),
                    reference[i].to_bits(),
                    "{ty:?} row {i} scale {scale}"
                );
            }
            let mut packed = vec![0; ActType::Q8K.bytes(R)];
            let mut expected = packed.clone();
            quantize_act(ActType::Q8K, &out[1..=R], &mut packed);
            if !kernels_sys::wave5::gate(&g, &u, &mut expected, &mut [0.; 256]) {
                quantize_act(ActType::Q8K, &reference, &mut expected);
            }
            assert_eq!(packed, expected);
        }
    }
}
