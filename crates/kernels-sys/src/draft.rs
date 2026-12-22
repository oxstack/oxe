//! Draft-only dispatch. Keep the unfused kernels available for differential tests.
use crate::ActType;

#[cfg(draft_asm)]
unsafe extern "C" {
    fn oxe_w3_neox(x: *mut f32, w: *const f32, cache: *const f32, n: usize, eps: f32);
    fn oxe_w3_interleaved(x: *mut f32, w: *const f32, cache: *const f32, n: usize, eps: f32);
    fn oxe_w3_gate(gate: *const f32, up: *const f32, y: *mut f32, n: usize);
    fn oxe_w4_scaled_max(x: *const f32, n: usize, scale: f32) -> f32;
    fn oxe_w4_normalize(x: *mut f32, n: usize, scale: f32);
    fn oxe_w4_top16(x: *const f32, n: usize, base: usize, scores: *mut f32, ids: *mut u32);
    fn oxe_w4_above(x: *const f32, n: usize, floor: f32) -> usize;
    fn oxe_w4_cdf(x: *const f32, n: usize, exclude: usize, target: f32) -> usize;
}

#[cfg(draft_asm)]
pub(crate) fn enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("OXE_ASM_KERNELS").is_none_or(|v| v != "off"))
}

/// Returns false with x untouched when the caller should use separate operations.
#[inline]
#[cfg_attr(draft_asm, expect(clippy::manual_is_multiple_of))]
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
#[cfg_attr(draft_asm, expect(clippy::manual_is_multiple_of))]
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
    if !enabled() {
        // Keep the process-level draft bypass even in an assembly build.
        let reference = match at {
            ActType::Q8K => crate::ffi::oxe_ref_quantize_mat_q8_K_4x8,
            ActType::Q8_0 => crate::ffi::ggml_quantize_mat_q8_0_4x8,
        };
        // SAFETY: same four-row input and output layout as quantize_mat4_raw.
        return unsafe { reference(x, out, k as i64) };
    }
    unsafe { crate::quantize_mat4_raw(at, x, out, k) }
}

pub fn scaled_max(logits: &[f32], scale: f32) -> f32 {
    #[cfg(draft_asm)]
    if enabled() {
        // SAFETY: reads at most len elements, including the scalar tail.
        let max = unsafe { oxe_w4_scaled_max(logits.as_ptr(), logits.len(), scale) };
        // Preserve the first signed zero on a tie.
        if max != 0.0 {
            return max;
        }
    }
    logits.iter().fold(f32::NEG_INFINITY, |m, &v| {
        let s = v * scale;
        if s > m {
            s
        } else {
            m
        }
    })
}

pub fn normalize(p: &mut [f32], inv: f32) {
    #[cfg(draft_asm)]
    if enabled() {
        // SAFETY: the slice is exclusive and the kernel handles the tail.
        return unsafe { oxe_w4_normalize(p.as_mut_ptr(), p.len(), inv) };
    }
    for v in p {
        *v *= inv;
    }
}

/// Try the 16-slot selector with separate arrays so no tuple layout crosses FFI.
pub fn try_top16(row: &[f32], ranges: [std::ops::Range<usize>; 2], dst: &mut [(u32, f32)]) -> bool {
    #[cfg(draft_asm)]
    if dst.len() == 16 && row.len() <= u32::MAX as usize && enabled() {
        let mut scores = [f32::NEG_INFINITY; 16];
        let mut ids = [u32::MAX; 16];
        for range in ranges {
            if range.is_empty() {
                continue;
            }
            let base = range.start;
            let x = &row[range];
            // SAFETY: both arrays have 16 slots, and the slice bounds every load.
            unsafe {
                oxe_w4_top16(
                    x.as_ptr(),
                    x.len(),
                    base,
                    scores.as_mut_ptr(),
                    ids.as_mut_ptr(),
                )
            };
        }
        for i in 0..16 {
            dst[i] = (ids[i], scores[i]);
        }
        return true;
    }
    #[cfg(not(draft_asm))]
    let _ = (row, ranges, dst);
    false
}

/// First score strictly above the changing top-k floor, or the slice length.
pub fn above(row: &[f32], floor: f32) -> usize {
    #[cfg(draft_asm)]
    if enabled() && row.len() >= 8 {
        // SAFETY: full groups and a bounded scalar tail, read-only.
        return unsafe { oxe_w4_above(row.as_ptr(), row.len(), floor) };
    }
    row.iter().position(|&x| x > floor).unwrap_or(row.len())
}

/// Ordered f32 inverse CDF. Passing len excludes no token.
pub fn cdf(p: &[f32], exclude: usize, target: f32) -> usize {
    #[cfg(draft_asm)]
    if enabled() {
        // SAFETY: scans [0,min(exclude,len)) and, if present, (exclude,len).
        return unsafe { oxe_w4_cdf(p.as_ptr(), p.len(), exclude, target) };
    }
    let mut sum = 0.;
    let mut last = 0;
    for (i, &v) in p.iter().enumerate() {
        if i != exclude {
            last = i;
            sum += v;
            if target < sum {
                break;
            }
        }
    }
    last
}

pub fn q2_panels() -> bool {
    #[cfg(draft_asm)]
    return enabled() && std::arch::is_aarch64_feature_detected!("i8mm");
    #[cfg(not(draft_asm))]
    false
}

/// # Safety
/// Requires q2_panels(), nonzero sizes, 672*blocks bytes per panel,
/// lanes contiguous Q8_K rows, and lanes disjoint outputs of 8*panels floats.
#[cfg_attr(not(draft_asm), allow(unused_variables))]
pub unsafe fn q2_head(
    w: *const u8,
    x: *const u8,
    y: *mut f32,
    stride: usize,
    blocks: usize,
    panels: usize,
    lanes: usize,
) {
    #[cfg(draft_asm)]
    {
        unsafe extern "C" {
            fn oxe_dspark_q2k_8x8_7lane(
                w: *const u8,
                x: *const u8,
                y: *mut f32,
                stride: usize,
                blocks: usize,
                panels: usize,
                lanes: usize,
            );
        }
        unsafe { oxe_dspark_q2k_8x8_7lane(w, x, y, stride, blocks, panels, lanes) };
    }
    #[cfg(not(draft_asm))]
    unreachable!()
}

/// # Safety
/// Same buffers as [gu7_strided], with a 9344-byte output lane stride.
pub unsafe fn gu7(
    gate: *const u8,
    up: *const u8,
    x: *const u8,
    y: *mut u8,
    pack: *mut f32,
    tmp: *mut f32,
) {
    // SAFETY: supplied storage meets the fixed output layout.
    unsafe { gu7_strided(gate, up, x, y, pack, tmp, 9344) }
}

/// # Safety
/// Requires minicpm5::expert_supported(), two packed Q4_K 256x2048
/// tiles and seven contiguous Q8_K input rows. Each scratch has at least
/// 5120 writable bytes. Output spans seven 292-byte blocks at a byte
/// stride of at least 292.
/// Inputs, outputs and scratch must be disjoint.
#[cfg_attr(not(draft_asm), allow(unused_variables))]
pub unsafe fn gu7_strided(
    gate: *const u8,
    up: *const u8,
    x: *const u8,
    y: *mut u8,
    pack: *mut f32,
    tmp: *mut f32,
    stride: usize,
) {
    #[cfg(draft_asm)]
    {
        unsafe extern "C" {
            #[cfg_attr(
                target_os = "macos",
                link_name = "oxe_ggml_cpp_v86_oxe_dspark_gu4_q8k_7lane_strided"
            )]
            fn oxe_dspark_gu4_q8k_7lane_strided(
                gate: *const u8,
                up: *const u8,
                x: *const u8,
                y: *mut u8,
                pack: *mut f32,
                tmp: *mut f32,
                stride: usize,
            );
        }
        unsafe { oxe_dspark_gu4_q8k_7lane_strided(gate, up, x, y, pack, tmp, stride) };
    }
    #[cfg(not(draft_asm))]
    unreachable!()
}

/// Preserve first-minimum ties and initial fill across both ranges.
/// A NaN in the initial set requires the original ordered Rust comparisons.
pub fn try_top64(row: &[f32], ranges: [std::ops::Range<usize>; 2], dst: &mut [(u32, f32)]) -> bool {
    #[cfg(draft_asm)]
    if dst.len() == 64 && row.len() <= u32::MAX as usize && enabled() {
        unsafe extern "C" {
            fn oxe_w4_top64(x: *const f32, n: usize, base: usize, scores: *mut f32, ids: *mut u32);
        }
        let mut ids = [u32::MAX; 64];
        let mut scores = [f32::NEG_INFINITY; 64];
        let mut used = 0;
        for range in ranges {
            if range.is_empty() {
                continue;
            }
            let base = range.start;
            let values = &row[range];
            let take = values.len().min(64 - used);
            for (i, &v) in values[..take].iter().enumerate() {
                if v.is_nan() {
                    return false;
                }
                ids[used] = (base + i) as u32;
                scores[used] = v;
                used += 1;
            }
            let rest = &values[take..];
            if !rest.is_empty() {
                // SAFETY: both outputs now have 64 initialized non-NaN entries.
                unsafe {
                    oxe_w4_top64(
                        rest.as_ptr(),
                        rest.len(),
                        base + take,
                        scores.as_mut_ptr(),
                        ids.as_mut_ptr(),
                    )
                };
            }
        }
        for i in 0..64 {
            dst[i] = (ids[i], scores[i]);
        }
        return true;
    }
    #[cfg(not(draft_asm))]
    let _ = (row, ranges, dst);
    false
}

pub fn vector_exp() -> bool {
    #[cfg(draft_asm)]
    {
        static USE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        enabled()
            && *USE.get_or_init(|| match std::env::var("OXE_DSPARK_VECTOR_EXP").as_deref() {
                Ok("1") => true,
                Ok(_) => false,
                Err(_) => cfg!(all(target_os = "linux", target_env = "gnu")),
            })
    }
    #[cfg(not(draft_asm))]
    false
}

/// First context.len() scores become half probabilities. Remaining
/// scores are normalized in place. Pad both parts to four with -infinity.
#[cfg_attr(not(draft_asm), allow(unused_variables))]
pub fn bidir(scores: &mut [f32], context: &mut [u16], scale: f32) {
    assert!(
        scores.len() >= context.len()
            && !scores.is_empty()
            && scores.len().is_multiple_of(4)
            && context.len().is_multiple_of(4)
    );
    #[cfg(draft_asm)]
    {
        unsafe extern "C" {
            fn oxe_dspark_bidir_softmax_f16(
                x: *mut f32,
                n: usize,
                total: usize,
                out: *mut u16,
                scale: f32,
            );
        }
        // SAFETY: both disjoint slices span whole vectors.
        unsafe {
            oxe_dspark_bidir_softmax_f16(
                scores.as_mut_ptr(),
                context.len(),
                scores.len(),
                context.as_mut_ptr(),
                scale,
            )
        };
    }
    #[cfg(not(draft_asm))]
    unreachable!()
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
    fn swiglu_group_and_tail_bits() {
        for n in [15, 16, 17, 28, 32, 49, 512, 2048] {
            let mut x: Vec<_> = data(n).into_iter().map(|v| v * 0.125).collect();
            let up = data(n + 1);
            x[0] = -0.;
            x[1] = f32::from_bits(1);
            for exceptional in [false, true] {
                if exceptional {
                    x[n / 2] = -100.;
                    x[n / 2 + 1] = 150.;
                }
                let mut want = vec![0.; n];
                let mut got = vec![0.; n];
                // A single vector at a time exercises the original
                // exponent split and preserves the scalar tail.
                for (j, dst) in want.chunks_mut(4).enumerate() {
                    let start = j * 4;
                    crate::ops::swiglu(&x[start..start + dst.len()], &up[start..], dst);
                }
                crate::ops::swiglu(&x, &up, &mut got);
                assert!(
                    got.iter()
                        .zip(&want)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "n={n}"
                );
            }
        }
    }

    #[test]
    #[expect(clippy::chunks_exact_to_as_chunks)]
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
    #[expect(clippy::chunks_exact_to_as_chunks)]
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
                // The off path rounds the product before FCVTNS. Generic
                // ggml can instead contract its magic-bias addition.
                crate::ffi::oxe_ref_quantize_mat_q8_K_4x8(x.as_ptr(), want.as_mut_ptr(), k as i64);
            }
            assert_eq!(got, want, "packed width {k}");
        }
    }

    #[test]
    #[ignore = "native Wave 3 timing, run with --ignored --nocapture"]
    #[expect(clippy::chunks_exact_to_as_chunks)]
    fn wave3_bench() {
        use std::hint::black_box;
        fn time(name: &str, count: u32, mut run: impl FnMut()) {
            let mut samples = [0.; 11];
            for sample in &mut samples {
                let start = std::time::Instant::now();
                for _ in 0..count {
                    run();
                }
                *sample = start.elapsed().as_secs_f64() * 1e9 / f64::from(count);
            }
            samples.sort_by(f64::total_cmp);
            eprintln!("{name} {:.2} ns", samples[5]);
        }

        let x = data(8192);
        let w = data(2049);
        let cache = data(130);
        let mut y = vec![0.; 2048];
        time("gate", 1024, || {
            swiglu(black_box(&x[..2048]), &w, black_box(&mut y))
        });
        for neox in [true, false] {
            time(if neox { "neox" } else { "interleaved" }, 8192, || {
                let out = black_box(&mut y[..128]);
                out.copy_from_slice(black_box(&x[..128]));
                if !try_norm_rope(out, &w, &cache, 1e-6, neox) {
                    crate::ops::rms_norm_mul(&x[..128], &w[..128], out, 1e-6);
                    if neox {
                        // SAFETY: both slices cover 128 floats.
                        unsafe {
                            crate::ffi::oxe_rope_neox_inplace(out.as_mut_ptr(), 128, cache.as_ptr())
                        };
                    } else {
                        for (pair, cs) in out.chunks_exact_mut(2).zip(cache.chunks_exact(2)) {
                            let (a, b) = (pair[0], pair[1]);
                            pair[0] = a * cs[0] - b * cs[1];
                            pair[1] = a * cs[1] + b * cs[0];
                        }
                    }
                }
                black_box(out);
            });
        }
        let mut packed = vec![0; 4 * ActType::Q8K.bytes(2048)];
        time("mat4", 256, || {
            // SAFETY: four 2048-element inputs and four packed rows.
            unsafe {
                quantize_mat4(
                    ActType::Q8K,
                    black_box(x.as_ptr()),
                    black_box(packed.as_mut_ptr()),
                    2048,
                )
            };
        });
    }
}
