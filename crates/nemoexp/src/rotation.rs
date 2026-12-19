//! R = H D. Each input coordinate gets a fixed random sign before the
//! normalized Walsh-Hadamard transform. Weight rows use the same R as inputs.
pub(crate) const SEED: u64 = 0x5e37_79b9_7f4a_7c15;

// Precompute once for the largest supported projection (dense FFN down).
static SIGNS: [f32; crate::NANO.dense] = {
    let mut signs = [1.; crate::NANO.dense];
    let mut state = SEED;
    let mut i = 0;
    while i < signs.len() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        if state >> 63 != 0 {
            signs[i] = -1.;
        }
        i += 1;
    }
    signs
};

#[cfg(nemo_asm)]
pub(crate) fn rotate(x: &mut [f32]) {
    unsafe extern "C" {
        fn nemo_rotate_32(x: *mut f32, signs: *const f32, blocks: usize, norm: f32);
        fn nemo_rotate_64(x: *mut f32, signs: *const f32, blocks: usize, norm: f32);
        fn nemo_rotate_128(x: *mut f32, signs: *const f32, blocks: usize, norm: f32);
    }
    if x.is_empty() {
        return;
    }
    let signs = &SIGNS[..x.len()];
    // SAFETY: NEON is baseline. Both slices span exactly the same
    // positive number of complete transforms and cannot alias.
    unsafe {
        if x.len().is_multiple_of(128) {
            nemo_rotate_128(
                x.as_mut_ptr(),
                signs.as_ptr(),
                x.len() / 128,
                128f32.sqrt().recip(),
            )
        } else if x.len().is_multiple_of(64) {
            nemo_rotate_64(
                x.as_mut_ptr(),
                signs.as_ptr(),
                x.len() / 64,
                64f32.sqrt().recip(),
            )
        } else {
            assert!(x.len().is_multiple_of(32));
            nemo_rotate_32(
                x.as_mut_ptr(),
                signs.as_ptr(),
                x.len() / 32,
                32f32.sqrt().recip(),
            )
        }
    }
}

#[cfg(not(nemo_asm))]
pub(crate) use reference as rotate;

#[cfg(any(test, not(nemo_asm)))]
pub(crate) fn reference(x: &mut [f32]) {
    assert!(x.len().is_multiple_of(32));
    let signs = &SIGNS[..x.len()];
    for (v, sign) in x.iter_mut().zip(signs) {
        *v *= sign;
    }
    if x.len().is_multiple_of(128) {
        transform::<128>(x)
    } else if x.len().is_multiple_of(64) {
        transform::<64>(x)
    } else {
        transform::<32>(x)
    }
}

// R^T = D H. The normalized butterfly is symmetric.
pub(crate) fn inverse(x: &mut [f32]) {
    assert!(x.len().is_multiple_of(128));
    let signs = &SIGNS[..x.len()];
    #[cfg(nemo_asm)]
    if !x.is_empty() {
        unsafe extern "C" {
            fn nemo_inverse_128(x: *mut f32, signs: *const f32, blocks: usize, norm: f32);
        }
        // SAFETY: positive whole 128-element blocks, matching immutable signs.
        unsafe {
            nemo_inverse_128(
                x.as_mut_ptr(),
                signs.as_ptr(),
                x.len() / 128,
                128f32.sqrt().recip(),
            )
        }
    }
    #[cfg(not(nemo_asm))]
    {
        transform::<128>(x);
        for (v, sign) in x.iter_mut().zip(signs) {
            *v *= sign;
        }
    }
}

#[test]
fn inverse_round_trip() {
    let original: Vec<_> = (0..crate::NANO.latent).map(|i| (i as f32).sin()).collect();
    let mut x = original.clone();
    rotate(&mut x);
    inverse(&mut x);
    for (a, b) in x.iter().zip(original) {
        assert!((a - b).abs() < 1e-6);
    }
}

#[cfg(any(test, not(nemo_asm)))]
fn transform<const N: usize>(x: &mut [f32]) {
    for block in x.as_chunks_mut::<N>().0 {
        #[cfg(target_arch = "aarch64")]
        neon(block);
        #[cfg(not(target_arch = "aarch64"))]
        scalar(block);
    }
}

#[cfg(any(test, not(target_arch = "aarch64")))]
fn scalar(x: &mut [f32]) {
    let mut step = 1;
    while step < x.len() {
        for pair in x.chunks_exact_mut(2 * step) {
            let (a, b) = pair.split_at_mut(step);
            for (l, r) in a.iter_mut().zip(b) {
                (*l, *r) = (*l + *r, *l - *r);
            }
        }
        step *= 2;
    }
    let norm = (x.len() as f32).sqrt().recip();
    for v in x {
        *v *= norm;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub(super) fn neon<const N: usize>(x: &mut [f32; N]) {
    use std::arch::aarch64::*;
    // SAFETY: NEON is baseline. All loads and stores below use complete
    // four-float chunks, with disjoint halves for each butterfly.
    unsafe {
        for pair in x.as_chunks_mut::<8>().0 {
            let a = vld1q_f32(pair.as_ptr());
            let b = vld1q_f32(pair[4..].as_ptr());
            let even = vuzp1q_f32(a, b);
            let odd = vuzp2q_f32(a, b);
            let sum = vaddq_f32(even, odd);
            let diff = vsubq_f32(even, odd);
            let a = vzip1q_f32(sum, diff);
            let b = vzip2q_f32(sum, diff);
            let lo = vcombine_f32(vget_low_f32(a), vget_low_f32(b));
            let hi = vcombine_f32(vget_high_f32(a), vget_high_f32(b));
            let sum = vreinterpretq_f64_f32(vaddq_f32(lo, hi));
            let diff = vreinterpretq_f64_f32(vsubq_f32(lo, hi));
            vst1q_f32(
                pair.as_mut_ptr(),
                vreinterpretq_f32_f64(vzip1q_f64(sum, diff)),
            );
            vst1q_f32(
                pair[4..].as_mut_ptr(),
                vreinterpretq_f32_f64(vzip2q_f64(sum, diff)),
            );
        }
        let mut step = 4;
        while step < N {
            for pair in x.chunks_exact_mut(2 * step) {
                let (a, b) = pair.split_at_mut(step);
                for (l, r) in a
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(b.as_chunks_mut::<4>().0)
                {
                    let u = vld1q_f32(l.as_ptr());
                    let v = vld1q_f32(r.as_ptr());
                    vst1q_f32(l.as_mut_ptr(), vaddq_f32(u, v));
                    vst1q_f32(r.as_mut_ptr(), vsubq_f32(u, v));
                }
            }
            step *= 2;
        }
    }
    let norm = (N as f32).sqrt().recip();
    for v in x {
        *v *= norm;
    }
}

#[test]
fn orthogonal() {
    fn dot(a: &[f32], b: &[f32]) -> f64 {
        a.iter().zip(b).map(|(&v, &w)| v as f64 * w as f64).sum()
    }
    for n in [32, 64, 128, 3072] {
        let mut x: Vec<_> = (0..n).map(|i| (i as f32).sin()).collect();
        let mut w: Vec<_> = (0..n).map(|i| (i as f32).cos()).collect();
        let before = dot(&x, &w);
        let mut reference: Vec<_> = x.iter().zip(SIGNS.iter()).map(|(v, s)| v * s).collect();
        for block in reference.chunks_mut(n.min(128)) {
            scalar(block);
        }
        rotate(&mut x);
        rotate(&mut w);
        assert!(x.iter().zip(reference).all(|(a, b)| (a - b).abs() < 1e-5));
        assert!((before - dot(&x, &w)).abs() < 1e-5);
    }
    let basis: Vec<_> = (0..128)
        .map(|i| {
            let mut x = [0.; 128];
            x[i] = 1.;
            rotate(&mut x);
            x
        })
        .collect();
    for (i, a) in basis.iter().enumerate() {
        for (j, b) in basis.iter().enumerate() {
            assert!((dot(a, b) - f64::from(i == j)).abs() < 1e-6);
        }
    }
}

// Model channels with correlated activation and weight outliers. Measure
// projection error against FP32, including Q8 input rounding in both arms.
#[test]
fn outlier_projection_error() {
    use crate::{mxfp4, q8};
    let mut seed = 7u32;
    let mut row = || {
        (0..3072)
            .map(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let z = seed as i32 as f32 / 2147483648.;
                if i % 128 == 17 {
                    z * 32.
                } else {
                    z
                }
            })
            .collect::<Vec<_>>()
    };
    let x = row();
    let mut rx = x.clone();
    rotate(&mut rx);
    let quant = |a: &[f32]| {
        let blocks: Vec<_> = a.as_chunks::<32>().0.iter().map(q8::Block::quant).collect();
        (
            blocks.iter().flat_map(|b| b.values).collect::<Vec<_>>(),
            blocks.iter().map(|b| b.scale).collect::<Vec<_>>(),
        )
    };
    let inputs = [quant(&x), quant(&rx)];
    let mut mse = [0f64; 2];
    let mut packed = vec![0; x.len() / 32 * 17];
    for _ in 0..256 {
        let mut w = row();
        let expected: f64 = x.iter().zip(&w).map(|(&a, &b)| a as f64 * b as f64).sum();
        for (i, (values, scales)) in inputs.iter().enumerate() {
            if i == 1 {
                rotate(&mut w);
            }
            mxfp4::pack_row(&w, &mut packed).unwrap();
            let mut y = [0.];
            mxfp4::gemv_i8(&packed, values, scales, &mut y).unwrap();
            mse[i] += (expected - y[0] as f64).powi(2) / 256.;
        }
    }
    println!(
        "correlated outlier projection MSE plain={} rotated={}",
        mse[0], mse[1]
    );
    assert!(mse[1] < mse[0] * 0.5);
}

#[test]
fn exact_signed_butterflies() {
    for n in [
        0,
        32,
        64,
        96,
        128,
        1024,
        3072,
        3104,
        3136,
        crate::NANO.dense,
    ] {
        let mut x: Vec<_> = (0..n)
            .map(|i| match i % 13 {
                0 => -0.,
                1 => f32::from_bits(1),
                2 => -f32::MIN_POSITIVE,
                _ => ((i * 97) % 503) as f32 / 37. - 7.,
            })
            .collect();
        let mut expected = x.clone();
        reference(&mut expected);
        rotate(&mut x);
        assert!(
            x.iter()
                .zip(expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "width {n}"
        );
    }
}
