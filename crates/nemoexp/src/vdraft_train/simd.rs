//! Narrow SGEMM kernels for 1..3 RHS. All dimensions are multiples of eight.
//! Each worker owns disjoint output rows (forward) or RHS vectors (transpose).
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn inner(a: &[f32], b: &[f32]) -> f32 {
    let mut v = _mm256_setzero_ps();
    // SAFETY: wrapper checked equal lengths and complete vector blocks.
    unsafe {
        for i in (0..a.len()).step_by(8) {
            v = _mm256_fmadd_ps(
                _mm256_loadu_ps(a.as_ptr().add(i)),
                _mm256_loadu_ps(b.as_ptr().add(i)),
                v,
            );
        }
        let mut sum = [0.; 8];
        _mm256_storeu_ps(sum.as_mut_ptr(), v);
        sum.iter().sum()
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn add(y: &mut [f32], x: &[f32], s: f32) {
    let v = _mm256_set1_ps(s);
    // SAFETY: complete nonaliasing blocks as checked by axpy.
    unsafe {
        for i in (0..x.len()).step_by(8) {
            let p = y.as_mut_ptr().add(i);
            _mm256_storeu_ps(
                p,
                _mm256_fmadd_ps(v, _mm256_loadu_ps(x.as_ptr().add(i)), _mm256_loadu_ps(p)),
            );
        }
    }
}
pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    assert!(a.len().is_multiple_of(8));
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: CPU supports both features and slices are complete blocks.
        return unsafe { inner(a, b) };
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: NEON available and each load covers four in-bounds floats.
        unsafe {
            let mut v = vdupq_n_f32(0.);
            for i in (0..a.len()).step_by(4) {
                v = vfmaq_f32(
                    v,
                    vld1q_f32(a.as_ptr().add(i)),
                    vld1q_f32(b.as_ptr().add(i)),
                );
            }
            return vaddvq_f32(v);
        }
    }
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

pub(super) fn axpy(y: &mut [f32], x: &[f32], s: f32) {
    assert_eq!(y.len(), x.len());
    assert!(x.len().is_multiple_of(8));
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: CPU features checked and slices are complete blocks.
        return unsafe { add(y, x, s) };
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: NEON available, slices disjoint and each access in bounds.
        unsafe {
            for i in (0..x.len()).step_by(4) {
                let p = y.as_mut_ptr().add(i);
                vst1q_f32(
                    p,
                    vfmaq_n_f32(vld1q_f32(p), vld1q_f32(x.as_ptr().add(i)), s),
                );
            }
        }
        return;
    }
    for (v, a) in y.iter_mut().zip(x) {
        *v += a * s
    }
}

// 1x3 SGEMM microkernel. Keep all three sums live across K so a single
// load of the weight vector serves every position in the burst.
pub(super) fn triple(row: &[f32], x: &[f32]) -> [f32; 3] {
    let k = row.len();
    assert_eq!(k.checked_mul(3), Some(x.len()));
    assert!(k.is_multiple_of(8));
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: complete blocks, three contiguous inputs, and CPU features checked.
        return unsafe { triple_avx(row, x) };
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: k is a multiple of eight, and x covers all three rows.
        unsafe {
            let mut sums = [vdupq_n_f32(0.); 3];
            for i in (0..k).step_by(4) {
                let w = vld1q_f32(row.as_ptr().add(i));
                for (t, sum) in sums.iter_mut().enumerate() {
                    *sum = vfmaq_f32(*sum, w, vld1q_f32(x.as_ptr().add(i + t * k)));
                }
            }
            return sums.map(|v| vaddvq_f32(v));
        }
    }
    std::array::from_fn(|t| dot(row, &x[t * k..][..k]))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn triple_avx(row: &[f32], x: &[f32]) -> [f32; 3] {
    let k = row.len();
    let mut sums = [_mm256_setzero_ps(); 3];
    // SAFETY: triple checked both lengths and complete unaligned blocks.
    unsafe {
        for i in (0..k).step_by(8) {
            let w = _mm256_loadu_ps(row.as_ptr().add(i));
            for (t, sum) in sums.iter_mut().enumerate() {
                *sum = _mm256_fmadd_ps(w, _mm256_loadu_ps(x.as_ptr().add(i + t * k)), *sum);
            }
        }
        sums.map(|v| {
            let mut a = [0.; 8];
            _mm256_storeu_ps(a.as_mut_ptr(), v);
            a.iter().sum()
        })
    }
}

// Fuse reconstruction with packing. On x86 the baseline target otherwise
// calls a scalar rounding routine for every weight. AArch64 has FRINTN.
pub(super) fn fake_quant(row: &[f32], bytes: &mut [i8], fake: &mut [f32], scale: f32) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && row.len().is_multiple_of(8) {
        // SAFETY: AVX2 is available. The kernel uses only complete chunks.
        return unsafe { fake_avx(row, bytes, fake, scale) };
    }
    for ((&x, b), y) in row.iter().zip(bytes).zip(fake) {
        *b = super::pack::byte(x, scale);
        *y = *b as f32 * scale;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fake_avx(row: &[f32], bytes: &mut [i8], fake: &mut [f32], scale: f32) {
    let s = _mm256_set1_ps(scale);
    for ((x, b), y) in row
        .as_chunks::<8>()
        .0
        .iter()
        .zip(bytes.as_chunks_mut::<8>().0)
        .zip(fake.as_chunks_mut::<8>().0)
    {
        // SAFETY: x and y hold eight floats each and b holds eight bytes.
        // The three slices are disjoint and unaligned accesses are supported.
        unsafe {
            let v = _mm256_div_ps(_mm256_loadu_ps(x.as_ptr()), s);
            let q = _mm256_round_ps::<_MM_FROUND_TO_NEAREST_INT>(_mm256_min_ps(
                _mm256_set1_ps(127.),
                _mm256_max_ps(_mm256_set1_ps(-127.), v),
            ));
            _mm256_storeu_ps(y.as_mut_ptr(), _mm256_mul_ps(q, s));
            let i = _mm256_cvttps_epi32(q);
            let shorts =
                _mm_packs_epi32(_mm256_castsi256_si128(i), _mm256_extracti128_si256::<1>(i));
            _mm_storel_epi64(b.as_mut_ptr().cast(), _mm_packs_epi16(shorts, shorts));
        }
    }
}

#[test]
fn fake_matches_export_at_ties() {
    let row = [-127., -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 127.];
    let mut bytes = [0; 8];
    let mut fake = [0.; 8];
    fake_quant(&row, &mut bytes, &mut fake, super::pack::scale(&row));
    assert_eq!(bytes, row.map(|x| super::pack::byte(x, 1.)));
    assert_eq!(fake, bytes.map(f32::from));
}
