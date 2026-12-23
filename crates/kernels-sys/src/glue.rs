//! Ordered NEON prefill kernels selected at build time.
pub const ENABLED: bool = cfg!(draft_asm);

unsafe extern "C" {
    pub fn oxe_half_row(src: *const f32, dst: *mut u16, k: usize) -> u32;
    pub fn oxe_half_pair(a: *const f32, b: *const f32, dst: *mut u16, tiles: usize) -> u32;
    pub fn oxe_weighted(
        src: *const u16,
        dst: *mut f32,
        tiles: usize,
        odd: usize,
        init: usize,
        tile_stride_bytes: usize,
        w: f32,
    ) -> u32;
    fn oxe_weighted_f32(src: *const f32, dst: *mut f32, len: usize, init: usize, w: f32);
    fn oxe_stage(src: *const u8, dst: *mut u8, len: usize);
    fn oxe_bf48(w: *const u16, x: *const f32, k: usize, y: *mut f32, os: usize, cols: usize);
    fn oxe_bf14(w: *const u16, x: *const f32, k: usize, y: *mut f32);
    fn oxe_fp48(w: *const f32, x: *const f32, k: usize, y: *mut f32, os: usize, cols: usize);
    fn oxe_fp14(w: *const f32, x: *const f32, k: usize, y: *mut f32);
}

/// Initialize or extend a token accumulator in expert slot order.
pub fn weighted(src: &[f32], dst: &mut [f32], w: f32, init: bool) {
    assert_eq!(src.len(), dst.len());
    if ENABLED && !src.is_empty() && src.len().is_multiple_of(16) {
        // SAFETY: equal, non-overlapping rows of complete vectors.
        unsafe { oxe_weighted_f32(src.as_ptr(), dst.as_mut_ptr(), src.len(), init as usize, w) }
    } else {
        for (&v, d) in src.iter().zip(dst) {
            *d = if init { v * w } else { *d + v * w };
        }
    }
}

/// # Safety
/// Source and destination cover len disjoint readable and writable bytes.
pub unsafe fn stage(src: *const u8, dst: *mut u8, len: usize) {
    // SAFETY: assembly handles complete cache lines only.
    unsafe {
        if ENABLED && len != 0 && len.is_multiple_of(64) {
            oxe_stage(src, dst, len)
        } else {
            std::ptr::copy_nonoverlapping(src, dst, len)
        }
    }
}

/// Cache high words only if the complete matrix round-trips.
pub fn pack(w: &[f32], budget: &mut usize) -> Option<Vec<u16>> {
    if !ENABLED || w.len() > *budget / 2 || w.iter().any(|v| v.to_bits() & 65535 != 0) {
        return None;
    }
    let mut data = Vec::new();
    data.try_reserve_exact(w.len()).ok()?;
    data.extend(w.iter().map(|v| (v.to_bits() >> 16) as u16));
    *budget -= data.len() * 2;
    Some(data)
}

/// # Safety
/// Readable contiguous weights [cols,k], inputs [n,k], disjoint writable
/// output [n,cols] with row stride os. Packed weights come from the same rows.
#[allow(clippy::too_many_arguments)]
pub unsafe fn project(
    w: *const f32,
    b: Option<&[u16]>,
    x: *const f32,
    y: *mut f32,
    k: usize,
    n: usize,
    cols: usize,
    os: usize,
) -> bool {
    if !ENABLED
        || k == 0
        || !k.is_multiple_of(16)
        || !cols.is_multiple_of(4)
        || b.is_some_and(|p| p.len() / k < cols)
    {
        return false;
    }
    // SAFETY: each tile consumes four complete inputs or four
    // complete weights. Keep all sixteen partial sums per dot in registers.
    unsafe {
        let full = n / 4 * 4;
        for base in (0..cols).step_by(8) {
            let end = (base + 8).min(cols);
            for t in (0..full).step_by(4) {
                let out = y.add(t * os + base);
                if let Some(p) = b {
                    oxe_bf48(
                        p.as_ptr().add(base * k),
                        x.add(t * k),
                        k,
                        out,
                        os,
                        end - base,
                    );
                } else {
                    oxe_fp48(w.add(base * k), x.add(t * k), k, out, os, end - base);
                }
            }
            for t in full..n {
                for c in (base..end).step_by(4) {
                    let out = y.add(t * os + c);
                    if let Some(p) = b {
                        oxe_bf14(p.as_ptr().add(c * k), x.add(t * k), k, out)
                    } else {
                        oxe_fp14(w.add(c * k), x.add(t * k), k, out)
                    }
                }
            }
        }
    }
    true
}

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::*;

    #[test]
    fn weighted_bits() {
        let src: Vec<_> = (0..2048).map(|i| (i as f32 - 1024.) / 251.).collect();
        let mut dst = vec![f32::NAN; src.len()];
        weighted(&src, &mut dst, 0.271, true);
        weighted(&src, &mut dst, -0.313, false);
        for (x, y) in src.into_iter().zip(dst) {
            assert_eq!(y.to_bits(), (x * 0.271 + x * (-0.313)).to_bits());
        }
    }

    #[test]
    fn stage_exact_extent() {
        let src: Vec<_> = (0..4096).map(|i| (i * 73) as u8).collect();
        for len in [64, 4095, 4096] {
            let mut dst = vec![19; len + 2];
            // SAFETY: the two guards surround a disjoint len-byte destination.
            unsafe { stage(src.as_ptr(), dst.as_mut_ptr().add(1), len) };
            assert_eq!(&dst[1..=len], &src[..len]);
            assert_eq!((dst[0], dst[len + 1]), (19, 19));
        }
    }

    // Even exact BF16 operands cannot change GGML's reduction tree.
    #[cfg(target_os = "linux")]
    #[test]
    fn bfmmla_order_counterexample() {
        if !std::arch::is_aarch64_feature_detected!("bf16") {
            return;
        }
        let mut x = [0f32; 16];
        x[0] = 1.;
        x[4] = -1.;
        x[8] = 2f32.powi(-26);
        let reference = crate::ops::dot_f32(&[1.; 16], &x);
        let mut acc = [0f32; 4];
        let ones = [0x3f80u16; 8];
        for group in x.as_chunks::<4>().0 {
            let mut a = [0u16; 8];
            for (v, f) in a.iter_mut().zip(group) {
                *v = (f.to_bits() >> 16) as u16;
            }
            // SAFETY: feature checked above. All three arrays span 16 bytes.
            unsafe {
                core::arch::asm!(
                    ".arch_extension bf16",
                    "ldr q0, [{acc}]",
                    "ldr q1, [{a}]",
                    "ldr q2, [{b}]",
                    "bfmmla v0.4s, v1.8h, v2.8h",
                    "str q0, [{acc}]",
                    acc=in(reg) acc.as_mut_ptr(),a=in(reg) a.as_ptr(),b=in(reg) ones.as_ptr(),
                    out("v0") _,out("v1") _,out("v2") _,options(nostack)
                );
            }
        }
        assert_eq!(reference, 0.);
        assert_eq!(acc[0], x[8]);
    }

    fn ordered_reference(w: &[f32], x: &[f32]) -> f32 {
        let mut lanes = [0f32; 16];
        for (i, (&v, &a)) in w.iter().zip(x).enumerate() {
            lanes[i % 16] = v.mul_add(a, lanes[i % 16]);
        }
        for half in [8, 4] {
            for i in 0..half {
                lanes[i] += lanes[i + half];
            }
        }
        (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
    }

    #[test]
    fn ordered_router_bits() {
        let k = 2048;
        let cols = 160;
        let mut seed = 71u32;
        let mut sample = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as i32 as f32) * 1.3e-10
        };
        let x: Vec<_> = (0..7 * k).map(|_| sample()).collect();
        let mut w: Vec<_> = (0..cols * k)
            .map(|_| f32::from_bits(sample().to_bits() & 0xffff0000))
            .collect();
        for exact in [true, false] {
            if !exact {
                w[cols * k - 1] = 0.1234567;
            }
            let mut budget = cols * k * 2;
            let packed = pack(&w, &mut budget);
            assert_eq!(packed.is_some(), ENABLED && exact);
            for n in [1, 4, 7] {
                let stride = cols + 3;
                let mut y = vec![-1.; n * stride];
                // SAFETY: complete packed rows and padded output above.
                let done = unsafe {
                    project(
                        w.as_ptr(),
                        packed.as_deref(),
                        x.as_ptr(),
                        y.as_mut_ptr(),
                        k,
                        n,
                        cols,
                        stride,
                    )
                };
                assert_eq!(done, ENABLED);
                for t in 0..n {
                    for c in 0..cols {
                        let want = ordered_reference(&w[c * k..][..k], &x[t * k..][..k]);
                        if !done {
                            y[t * stride + c] =
                                crate::ops::dot_f32(&w[c * k..][..k], &x[t * k..][..k]);
                        }
                        assert_eq!(want.to_bits(), y[t * stride + c].to_bits(), "{t} {c}");
                    }
                    assert_eq!(&y[t * stride + cols..][..3], &[-1.; 3]);
                }
            }
        }
    }
}
