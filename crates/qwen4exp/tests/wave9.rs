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
            if used {
                for rows in [0..16, 16..80, 80..R - 24, R - 24..R] {
                    let offset = rows.start * ty.row_bytes(K);
                    let mut tile = vec![f32::NAN; rows.len()];
                    // SAFETY: complete packed panels and an exclusive tile output.
                    assert!(unsafe {
                        wave9::expert_slice(
                            ty,
                            gate[2 + offset..].as_ptr(),
                            up[2 + offset..].as_ptr(),
                            a[4..].as_ptr(),
                            tile.as_mut_ptr(),
                            rows.len(),
                        )
                    });
                    for (&actual, &expected) in tile.iter().zip(&reference[rows]) {
                        assert_eq!(actual.to_bits(), expected.to_bits());
                    }
                }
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

#[test]
fn direct_expert_matches_separate_graph_and_down() {
    let mut seed = 0xa553_127fu32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    for ty in [QType::Q4K, QType::Q6K] {
        let mut panel = |rows, cols| {
            let mut raw: Vec<_> = (0..ty.row_bytes(cols) * rows)
                .map(|_| (next() >> 24) as u8)
                .collect();
            for b in raw.chunks_exact_mut(ty.row_bytes(256)) {
                let scale = ((next() & 0x83ff) | 0x0c00) as u16;
                let offset = if ty == QType::Q4K {
                    b[2..4].copy_from_slice(&0x1000u16.to_le_bytes());
                    0
                } else {
                    208
                };
                b[offset..offset + 2].copy_from_slice(&scale.to_le_bytes());
            }
            let mut packed = vec![0; raw.len()];
            repack(ty, &raw, &mut packed, rows, cols);
            packed
        };
        let (gate, up, down) = (panel(R, K), panel(R, K), panel(K, R));
        let mut inputs = vec![[0u8; 2336]; 16];
        let mut expected = vec![[0u8; 584]; 16];
        for (i, a) in inputs.iter_mut().enumerate() {
            let scale = [1., 0., 0.125, 64.][i % 4];
            let x: Vec<_> = (0..K)
                .map(|_| (next() as i32 as f32) * (scale / 2147483648.))
                .collect();
            quantize_act(ActType::Q8K, &x, a);
            if i == 2 {
                // Unordered extrema must preserve the reference scale bits.
                a[..4].copy_from_slice(&0xffc0_0023u32.to_le_bytes());
            }
            let (mut g, mut u, mut h) = ([0.; R], [0.; R], [0.; R]);
            gemv(ty, K, &mut g, &gate, a);
            gemv(ty, K, &mut u, &up, a);
            // SAFETY: complete disjoint activation and projection rows.
            unsafe { fg_vec_swiglu(R as i32, h.as_mut_ptr(), g.as_ptr(), u.as_ptr()) };
            quantize_act(ActType::Q8K, &h, &mut expected[i]);
        }
        let mut gs = vec![[0.; 256]; 16];
        let mut us = gs.clone();
        let a: Vec<_> = inputs.iter().map(|x| x.as_ptr()).collect();
        let g: Vec<_> = gs.iter_mut().map(|x| x.as_mut_ptr()).collect();
        let u: Vec<_> = us.iter_mut().map(|x| x.as_mut_ptr()).collect();
        for m in 1..=16 {
            for half in [false, true] {
                let mut out = vec![[0xa5u8; 592]; m];
                let mut used = false;
                for chunk in 0..=usize::from(half) {
                    let offset = chunk * gate.len() / 2;
                    let dst: Vec<_> = out
                        .iter_mut()
                        .map(|x| x[4 + chunk * 292..].as_mut_ptr())
                        .collect();
                    // SAFETY: each call owns m scratch pairs and independent
                    // complete output blocks, with four-byte guards on both ends.
                    unsafe {
                        let run = if half {
                            kernels_sys::wave10::expert::<256>
                        } else {
                            kernels_sys::wave10::expert::<512>
                        };
                        used = run(
                            ty,
                            gate[offset..].as_ptr(),
                            up[offset..].as_ptr(),
                            &a[..m],
                            &g[..m],
                            &u[..m],
                            &dst,
                        );
                    }
                }
                assert_eq!(
                    used,
                    kernels_sys::fused::enabled() && kernels_sys::split_quant_supported()
                );
                for (i, y) in out.iter().enumerate() {
                    if !used {
                        assert_eq!(y, &[0xa5; 592]);
                        continue;
                    }
                    assert_eq!(&y[..4], &[0xa5; 4]);
                    assert_eq!(&y[588..], &[0xa5; 4]);
                    assert_eq!(
                        &y[4..588],
                        &expected[i],
                        "{ty:?} M={m} lane={i} half={half}"
                    );
                    let (mut actual, mut reference) = ([0.; K], [0.; K]);
                    gemv(ty, R, &mut actual, &down, &y[4..588]);
                    gemv(ty, R, &mut reference, &down, &expected[i]);
                    assert_eq!(actual.map(f32::to_bits), reference.map(f32::to_bits));
                }
            }
        }
    }
}
