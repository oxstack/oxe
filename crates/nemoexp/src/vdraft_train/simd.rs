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
