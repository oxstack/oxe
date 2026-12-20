//! Four output rows per tile from the same interleaved Q4 data as SDOT.
//! The draft never needs a second resident layout.
use super::{Block, BYTES};
use rayon::prelude::*;
use std::arch::x86_64::*;

pub(super) fn project(x: &[Block], k: usize, w: &[u8], flat: &mut [f32]) -> bool {
    if !is_x86_feature_detected!("avx2") {
        return false;
    }
    let width = x.len() / k;
    if width > 16 || !flat.len().is_multiple_of(4 * width) {
        return false;
    }
    flat.par_chunks_exact_mut(4 * width)
        .with_min_len(4.max(128 / k))
        .enumerate()
        .for_each(|(r, out)| {
            let stride = 4 * k * BYTES;
            let weights = &w[r * stride..][..stride];
            // SAFETY: AVX2 is available on this host. Slice bounds are
            // checked here and each SIMD load below has a fixed-size source.
            unsafe { tile(x, k, weights, out) }
        });
    true
}

#[target_feature(enable = "avx2")]
unsafe fn tile(x: &[Block], k: usize, weights: &[u8], out: &mut [f32]) {
    let width = out.len() / 4;
    let mut sums = [_mm_setzero_ps(); 16];
    let mask = _mm256_set1_epi8(15);
    let zero = _mm256_set1_epi8(8);
    for (j, t) in weights.as_chunks::<72>().0.iter().enumerate() {
        // SAFETY: the 72-byte tile holds four BF16 scales and two
        // unaligned 32-byte nibble planes at offsets 8 and 40.
        let (bits, a, b) = unsafe {
            (
                _mm_loadl_epi64(t.as_ptr().cast()),
                _mm256_loadu_si256(t[8..].as_ptr().cast()),
                _mm256_loadu_si256(t[40..].as_ptr().cast()),
            )
        };
        let scales = _mm_castsi128_ps(_mm_slli_epi32::<16>(_mm_cvtepu16_epi32(bits)));
        let signed = |v| _mm256_sub_epi8(_mm256_and_si256(v, mask), zero);
        let w = [
            signed(a),
            signed(b),
            signed(_mm256_srli_epi16::<4>(a)),
            signed(_mm256_srli_epi16::<4>(b)),
        ];
        for (lane, sum) in sums[..width].iter_mut().enumerate() {
            let input = &x[lane * k + j];
            // SAFETY: values is exactly 32 signed bytes.
            let v = unsafe { _mm256_loadu_si256(input.values.as_ptr().cast()) };
            // Broadcast two successive groups of four bytes, one per
            // 128-bit half. Apply the activation sign to the small
            // operand so even abs(-128) is valid as an unsigned byte.
            let pair = |i: i32, weights| {
                let a = _mm256_permutevar8x32_epi32(
                    v,
                    _mm256_setr_epi32(i, i, i, i, i + 1, i + 1, i + 1, i + 1),
                );
                _mm256_maddubs_epi16(_mm256_abs_epi8(a), _mm256_sign_epi8(weights, a))
            };
            // At most eight products of magnitude <=1024 per i16.
            let low = _mm256_add_epi16(pair(0, w[0]), pair(2, w[1]));
            let high = _mm256_add_epi16(pair(4, w[2]), pair(6, w[3]));
            let dots = _mm256_madd_epi16(_mm256_add_epi16(low, high), _mm256_set1_epi16(1));
            let dot = _mm_add_epi32(
                _mm256_castsi256_si128(dots),
                _mm256_extracti128_si256::<1>(dots),
            );
            let gain = _mm_mul_ps(scales, _mm_set1_ps(input.scale));
            *sum = _mm_add_ps(*sum, _mm_mul_ps(_mm_cvtepi32_ps(dot), gain));
        }
    }
    for (lane, sum) in sums[..width].iter().enumerate() {
        let mut values = [0.; 4];
        // SAFETY: a four-float store into a local array of four floats.
        unsafe {
            _mm_storeu_ps(values.as_mut_ptr(), *sum);
        }
        for (row, value) in out.chunks_exact_mut(width).zip(values) {
            row[lane] = value;
        }
    }
}

#[test]
fn extreme_codes_and_partial_widths() {
    if !is_x86_feature_detected!("avx2") {
        return;
    }
    let mut weights = [0u8; 72];
    for (i, s) in [1f32, -0.5, 0.25, -1.].iter().enumerate() {
        weights[2 * i..][..2].copy_from_slice(&half::bf16::from_f32(*s).to_le_bytes());
    }
    for (i, w) in weights[8..].iter_mut().enumerate() {
        *w = [0, 255, 0x0f, 0xf0][i / 4 % 4];
    }
    for n in 1..=16 {
        let x: Vec<_> = (0..n)
            .map(|i| Block {
                values: std::array::from_fn(|j| {
                    if i % 3 == 0 || (i % 3 == 1 && j < 16) {
                        -128
                    } else {
                        127
                    }
                }),
                scale: (i + 1) as f32,
            })
            .collect();
        let mut flat = vec![0.; 4 * n];
        assert!(project(&x, 1, &weights, &mut flat));
        for (row, scores) in flat.chunks_exact(n).enumerate() {
            for (b, &actual) in scores.iter().enumerate() {
                let expected = super::Inputs([&x[b..=b]]).scalar(&weights, row)[0];
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
    }
}
