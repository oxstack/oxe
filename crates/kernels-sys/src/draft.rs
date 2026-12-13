//! Draft-only dispatch. Keep the unfused kernels available for differential tests.
use crate::ActType;

#[cfg(draft_asm)]
unsafe extern "C" {
    fn oxe_w3_neox(x: *mut f32, w: *const f32, cache: *const f32, n: usize, eps: f32);
    fn oxe_w3_interleaved(x: *mut f32, w: *const f32, cache: *const f32, n: usize, eps: f32);
    fn oxe_w3_gate(gate: *const f32, up: *const f32, y: *mut f32, n: usize);
    fn oxe_w3_mat4(x: *const f32, y: *mut u8, k: usize);
}

#[cfg(draft_asm)]
pub(crate) fn enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("OXE_ASM_KERNELS").is_none_or(|v| v != "off"))
}

/// Returns false with x untouched when the caller should use separate operations.
#[inline]
pub fn try_norm_rope(x: &mut [f32], w: &[f32], cache: &[f32], eps: f32, neox: bool) -> bool {
    #[cfg(draft_asm)]
    if !x.is_empty() && x.len() % 8 == 0 && enabled() {
        assert!(w.len() >= x.len() && cache.len() >= x.len());
        let kernel = if neox {
            oxe_w3_neox
        } else {
            oxe_w3_interleaved
        };
        // SAFETY: complete groups of four pairs. All three slices span n floats.
        unsafe { kernel(x.as_mut_ptr(), w.as_ptr(), cache.as_ptr(), x.len(), eps) };
        return true;
    }
    #[cfg(not(draft_asm))]
    let _ = (x, w, cache, eps, neox);
    false
}

#[inline]
pub fn swiglu(gate: &[f32], up: &[f32], y: &mut [f32]) {
    #[cfg(draft_asm)]
    if !gate.is_empty() && gate.len() % 8 == 0 && enabled() {
        assert!(up.len() >= gate.len() && y.len() >= gate.len());
        // SAFETY: checked whole groups and disjoint output.
        return unsafe { oxe_w3_gate(gate.as_ptr(), up.as_ptr(), y.as_mut_ptr(), gate.len()) };
    }
    crate::ops::swiglu(gate, up, y);
}

/// # Safety
/// Same contiguous inputs and disjoint output as [crate::quantize_mat4_raw].
#[inline]
pub unsafe fn quantize_mat4(at: ActType, x: *const f32, out: *mut u8, k: usize) {
    #[cfg(draft_asm)]
    if at == ActType::Q8K && k > 0 && k % 256 == 0 && enabled() {
        // SAFETY: each group of four blocks writes exactly 4 * 292 bytes.
        return unsafe { oxe_w3_mat4(x, out, k) };
    }
    unsafe { crate::quantize_mat4_raw(at, x, out, k) }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::*;

    fn data(n: usize) -> Vec<f32> {
        let mut seed = n as u32;
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed as i32 as f32 / 16777216.
            })
            .collect()
    }

    #[test]
    fn draft_gate_and_rotations() {
        for n in [
            2, 6, 8, 16, 24, 32, 64, 80, 96, 128, 192, 256, 512, 2048, 6144,
        ] {
            let x = data(n);
            let w = data(n + 1);
            let cache = data(n + 2);
            let mut got = vec![0.; n];
            let mut want = vec![0.; n];
            swiglu(&x, &w, &mut got);
            crate::ops::swiglu(&x, &w, &mut want);
            assert!(
                got.iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "gate n={n}"
            );
            for neox in [false, true] {
                got.copy_from_slice(&x);
                let fused = try_norm_rope(&mut got, &w, &cache, 1e-6, neox);
                #[cfg(draft_asm)]
                assert_eq!(fused, n % 8 == 0 && enabled());
                if !fused {
                    assert_eq!(got, x);
                    continue;
                }
                crate::ops::rms_norm_mul(&x, &w, &mut want, 1e-6);
                if neox {
                    // SAFETY: n even, cache and head have at least n elements.
                    unsafe {
                        crate::ffi::oxe_rope_neox_inplace(
                            want.as_mut_ptr(),
                            n as i32,
                            cache.as_ptr(),
                        )
                    };
                } else {
                    for (pair, cs) in want.chunks_exact_mut(2).zip(cache.chunks_exact(2)) {
                        let (a, b) = (pair[0], pair[1]);
                        pair[0] = a * cs[0] - b * cs[1];
                        pair[1] = a * cs[1] + b * cs[0];
                    }
                }
                assert!(
                    got.iter()
                        .zip(&want)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "rotation n={n} neox={neox}"
                );
            }
        }
    }

    #[test]
    fn draft_q8k_interleave() {
        for k in [256, 512, 768, 1024, 2048, 4096, 6144, 11008] {
            let mut x = data(4 * k);
            for (i, block) in x.chunks_exact_mut(256).enumerate() {
                match i % 5 {
                    0 => block.fill(-0.),
                    1 => {
                        block[0] = -256.;
                        block[255] = 256.;
                    }
                    2 => {
                        block[63] = 256.;
                        block[64] = -256.;
                    }
                    3 => {
                        block.fill(0.5);
                        block[255] = 127.;
                    }
                    _ => (),
                }
            }
            let mut got = vec![0x55; 4 * ActType::Q8K.bytes(k) + 16];
            let mut want = got.clone();
            // SAFETY: four contiguous rows, full packed capacity and guard bytes.
            unsafe {
                quantize_mat4(ActType::Q8K, x.as_ptr(), got.as_mut_ptr(), k);
                crate::quantize_mat4_raw(ActType::Q8K, x.as_ptr(), want.as_mut_ptr(), k);
            }
            assert_eq!(got, want, "packed width {k}");
        }
    }
}
