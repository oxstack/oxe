//! Each lane follows one scalar reduction. Never fuse the multiply and add.
use super::softmax;
use core::arch::aarch64::*;

pub(super) fn squares(x: [&[f32]; 4]) -> [f32; 4] {
    let mut out = [0.; 4];
    // SAFETY: indexing all four slices checks every source, out holds four lanes.
    unsafe {
        let mut sum = vdupq_n_f32(-0.);
        for i in 0..x[0].len() {
            let v = vld1q_f32([x[0][i], x[1][i], x[2][i], x[3][i]].as_ptr());
            sum = vaddq_f32(sum, vmulq_f32(v, v));
        }
        vst1q_f32(out.as_mut_ptr(), sum);
    }
    out
}

const D: usize = 256;
type Tile = [f32; D * 16];
type Block = [[float32x4_t; 4]; 4];

#[inline(always)]
fn outer(acc: &mut Block, weights: [f32; 4], src: &[f32; 16]) {
    // SAFETY: the four loads partition the 16-element source.
    unsafe {
        let x = vld1q_f32_x4(src.as_ptr());
        for (a, w) in acc.iter_mut().zip(weights) {
            let w = vdupq_n_f32(w);
            a[0] = vaddq_f32(a[0], vmulq_f32(w, x.0));
            a[1] = vaddq_f32(a[1], vmulq_f32(w, x.1));
            a[2] = vaddq_f32(a[2], vmulq_f32(w, x.2));
            a[3] = vaddq_f32(a[3], vmulq_f32(w, x.3));
        }
    }
}

#[cfg(nemo_asm)]
fn qk(query: &[f32; 4 * D], tile: &Tile, scores: &mut [f32], pitch: usize) {
    unsafe extern "C" {
        fn nemo_qk(query: *const f32, keys: *const f32, scores: *mut f32, pitch: usize);
    }
    const {
        assert!(D == 256);
    }
    assert!(pitch >= 16 && pitch <= scores.len().saturating_sub(16) / 3);
    // SAFETY: both fixed-size sources cover all 256 channel steps.
    // The fourth 16-float store ends at 3*pitch+16, within scores.
    unsafe { nemo_qk(query.as_ptr(), tile.as_ptr(), scores.as_mut_ptr(), pitch) }
}

#[cfg(not(nemo_asm))]
use qk_neon as qk;

#[cfg(any(not(nemo_asm), test))]
fn qk_neon(query: &[f32; 4 * D], tile: &Tile, scores: &mut [f32], pitch: usize) {
    // SAFETY: NEON is baseline on aarch64. Stores are bounded by the
    // checked 16-wide slice in each head's padded score row.
    unsafe {
        let mut acc = [[vdupq_n_f32(-0.); 4]; 4];
        for (c, k) in tile.as_chunks::<16>().0.iter().enumerate() {
            outer(
                &mut acc,
                [query[c], query[D + c], query[2 * D + c], query[3 * D + c]],
                k,
            );
        }
        for (h, row) in acc.into_iter().enumerate() {
            let dst = &mut scores[h * pitch..][..16];
            for (j, v) in row.into_iter().enumerate() {
                vst1q_f32(dst.as_mut_ptr().add(j * 4), v);
            }
        }
    }
}

fn pv(out: &mut [f32; 4 * D], values: &[[f32; D]], ids: &[usize], scores: &[f32], pitch: usize) {
    let weights: [&[f32]; 4] = std::array::from_fn(|h| &scores[h * pitch..][..ids.len()]);
    out.fill(0.);
    // Block the ordered position walk so adjacent channel strips reuse L1.
    for base in (0..ids.len()).step_by(64) {
        for c in (0..D).step_by(16) {
            // SAFETY: h < 4 and c + 16 <= D. Each load/store is inside
            // the exclusive four-head output array.
            unsafe {
                let mut acc: Block = std::array::from_fn(|h| {
                    std::array::from_fn(|j| vld1q_f32(out.as_ptr().add(h * D + c + j * 4)))
                });
                for i in base..ids.len().min(base + 64) {
                    let v = &values[ids[i]].as_chunks::<16>().0[c / 16];
                    outer(&mut acc, weights.map(|w| w[i]), v);
                }
                for (h, row) in acc.into_iter().enumerate() {
                    for (j, v) in row.into_iter().enumerate() {
                        vst1q_f32(out.as_mut_ptr().add(h * D + c + j * 4), v);
                    }
                }
            }
        }
    }
}

fn gather(dst: &mut Tile, keys: &[Tile], ids: &[usize; 16]) {
    let src = ids.map(|id| (&keys[id / 16], id % 16));
    for (c, row) in dst.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        for (y, (tile, lane)) in row.iter_mut().zip(src.iter()) {
            *y = tile[c * 16 + lane];
        }
    }
}

pub(super) fn attention(
    row: &mut [f32],
    keys: &[f32],
    values: &[f32],
    ids: &[usize],
    n: usize,
    sparse: bool,
) {
    // At most 160 KiB of scores per active row. Sparse rows reuse one
    // 16 KiB gather across all four groups before moving to the next tile.
    debug_assert_eq!(row.len(), 16 * D);
    debug_assert!(!sparse || ids.len().is_multiple_of(16));
    let keys = keys.as_chunks::<{ D * 16 }>().0;
    let pitch = if sparse { ids.len() } else { n }.next_multiple_of(16);
    let mut scores = vec![0.; 16 * pitch];
    let groups = row.as_chunks_mut::<{ 4 * D }>().0;
    let mut scratch = if sparse { vec![0.; D * 16] } else { vec![] };
    for i in (0..pitch).step_by(16) {
        let tile = if sparse {
            let dst = &mut scratch.as_chunks_mut::<{ D * 16 }>().0[0];
            gather(dst, keys, &ids.as_chunks::<16>().0[i / 16]);
            &*dst
        } else {
            &keys[i / 16]
        };
        for (query, group) in groups.iter().zip(scores.chunks_exact_mut(4 * pitch)) {
            qk(query, tile, &mut group[i..], pitch);
        }
    }
    // Ascending IDs make forward in-place compaction safe. Gathered
    // scores are already in this order. Exclude padding from softmax.
    for head in scores.chunks_exact_mut(pitch) {
        for (j, &id) in ids.iter().enumerate() {
            head[j] = head[if sparse { j } else { id }] / 16.;
        }
        softmax(&mut head[..ids.len()]);
    }
    for (out, group) in groups.iter_mut().zip(scores.chunks_exact(4 * pitch)) {
        pv(out, values.as_chunks::<D>().0, ids, group, pitch);
    }
}

#[test]
fn ordered_products() {
    let mut query = [0.; 4 * D];
    let mut tile = [1.; 16 * D];
    for c in 0..D {
        query[c] = -0.;
        query[D + c] = (c as f32 - 63.) / 37.;
        query[2 * D + c] = 1.0000001;
        query[3 * D + c] = 0.25;
        for j in 1..16 {
            tile[c * 16 + j] = ((c + j) % 7) as f32 / 3. - 1.;
        }
    }
    query[17] = f32::from_bits(1);
    tile[17 * 16] = 0.;
    let mut padded = [42.; 112];
    let mut expected = padded;
    qk_neon(&query, &tile, &mut expected, 32);
    qk(&query, &tile, &mut padded, 32);
    assert_eq!(padded.map(f32::to_bits), expected.map(f32::to_bits));
    query[17] = -0.;
    let mut scores = [0.; 64];
    qk(&query, &tile, &mut scores, 16);
    for (h, head) in query.as_chunks::<D>().0.iter().enumerate() {
        let expected = super::score_tile(head, &tile);
        for j in 0..16 {
            assert_eq!(scores[h * 16 + j].to_bits(), expected[j].to_bits());
        }
    }
    assert_eq!(scores[0].to_bits(), (-0.0f32).to_bits());
    let src = std::array::from_fn(|h| &query[h * D..][..D]);
    assert_eq!(
        squares(src).map(f32::to_bits),
        src.map(|x| super::dot(x, x).to_bits())
    );
}
