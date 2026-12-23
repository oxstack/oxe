//! Each lane follows one scalar reduction. Never fuse the multiply and add.
use super::softmax;
use core::arch::aarch64::*;

pub(super) fn squares(x: [&[f32]; 4]) -> [f32; 4] {
    let mut out = [0.; 4];
    // SAFETY: indexing all four slices checks every source, out holds four lanes.
    unsafe {
        let mut sum = vdupq_n_f32(-0.);
        for (i, &first) in x[0].iter().enumerate() {
            let v = vld1q_f32([first, x[1][i], x[2][i], x[3][i]].as_ptr());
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

#[cfg(nemo_graph_asm)]
pub(super) fn conv(input: [&[f32]; 4], kernel: &[f32], out: &mut [f32]) {
    unsafe extern "C" {
        fn nemo_conv(
            a: *const f32,
            b: *const f32,
            c: *const f32,
            d: *const f32,
            k: *const f32,
            out: *mut f32,
            n: usize,
        );
    }
    let n = out.len();
    assert!(matches!(n, 64 | 128) && input.iter().all(|r| r.len() >= n) && kernel.len() >= 4 * n);
    let [a, b, c, d] = input.map(|r| r.as_ptr());
    // SAFETY: n is a positive multiple of eight with four taps per channel.
    unsafe { nemo_conv(a, b, c, d, kernel.as_ptr(), out.as_mut_ptr(), n) }
}

#[cfg(nemo_graph_asm)]
pub(super) fn index(q: &[f32], proj: &[f32], keys: &[f32], n: usize) -> Vec<f32> {
    let proj: &[f32; 4] = proj.try_into().unwrap();
    let scale = proj.map(|p| p / 512f32.sqrt());
    let tiles = n.div_ceil(16);
    assert!(q.len() == 512 && tiles <= keys.len() / 2048);
    let mut scores = vec![0.; tiles * 16];
    for (dst, tile) in scores
        .as_chunks_mut::<16>()
        .0
        .iter_mut()
        .zip(keys.as_chunks::<2048>().0)
    {
        index_tile(q, tile, &scale, dst);
    }
    scores.truncate(n);
    scores
}

#[cfg(nemo_graph_asm)]
pub(super) fn decode_pv(out: &mut [f32], selected: &[f32], scores: &[f32]) {
    unsafe extern "C" {
        fn nemo_pv(out: *mut f32, kv: *const f32, p: *const f32, n: usize);
    }
    assert!(out.len() == 256 && !scores.is_empty() && scores.len() <= selected.len() / 512);
    // SAFETY: each weight has a complete 256+256 K/V row. The four
    // disjoint 64-channel strips cover the exclusive output exactly.
    unsafe {
        nemo_pv(
            out.as_mut_ptr(),
            selected.as_ptr(),
            scores.as_ptr(),
            scores.len(),
        )
    }
}

#[cfg(nemo_graph_asm)]
pub(super) fn stage(src: &[half::f16], dst: &mut [f32], stride: usize, width: usize) {
    unsafe extern "C" {
        fn nemo_stage(src: *const half::f16, dst: *mut f32, step: usize, width: usize);
    }
    assert!(
        matches!(width, 128 | 256)
            && stride >= width
            && stride <= src.len() / 16
            && dst.len() >= width * 16
    );
    // SAFETY: 16 full rows, each with width readable halves. Transpose
    // stores four lanes at a time into width complete 16-float channels.
    unsafe { nemo_stage(src.as_ptr(), dst.as_mut_ptr(), stride * 2, width) }
}

#[cfg(nemo_graph_asm)]
pub(super) fn widen(src: &[half::f16], dst: &mut [f32]) {
    unsafe extern "C" {
        fn nemo_widen(src: *const half::f16, dst: *mut f32, n: usize);
    }
    assert!(matches!(dst.len(), 256 | 512) && src.len() == dst.len());
    // SAFETY: equal nonempty extents, in complete 32-element groups.
    unsafe { nemo_widen(src.as_ptr(), dst.as_mut_ptr(), dst.len()) }
}

#[test]
fn selected_rows_and_pv_bits() {
    use half::f16;
    let half: Vec<_> = (0..65536).map(|i| f16::from_bits(i as u16)).collect();
    for n in [256, 512] {
        let mut out = vec![0.; n];
        for row in half.chunks_exact(n) {
            super::widen(row, &mut out);
            assert!(out
                .iter()
                .zip(row)
                .all(|(a, b)| a.to_bits() == b.to_f32().to_bits()));
        }
    }
    #[cfg(nemo_graph_asm)]
    for n in [8, 31, 32, 33, 63, 65, 2048] {
        let kv: Vec<_> = (0..512 * n).map(|i| (i as f32).sin()).collect();
        let p: Vec<_> = (0..n).map(|i| (i as f32).cos()).collect();
        let mut expected = [0.; 256];
        let mut actual = expected;
        for (pair, &w) in kv.as_chunks::<512>().0.iter().zip(&p) {
            super::add_value(&mut expected, w, &pair[256..]);
        }
        decode_pv(&mut actual, &kv, &p);
        assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
    }
}

#[cfg(nemo_graph_asm)]
fn index_tile(q: &[f32], tile: &[f32; 2048], scale: &[f32; 4], dst: &mut [f32; 16]) {
    unsafe extern "C" {
        fn nemo_index(q: *const f32, k: *const f32, p: *const f32, out: *mut f32);
    }
    assert_eq!(q.len(), 512);
    // SAFETY: four 128-wide queries, 128 full channels and 16 outputs.
    unsafe { nemo_index(q.as_ptr(), tile.as_ptr(), scale.as_ptr(), dst.as_mut_ptr()) }
}

// Decode reads the rounded FP16 cache directly. Each worker reuses
// a single 8 KiB tile, independent of the context length.
#[cfg(nemo_graph_asm)]
#[cfg(test)]
pub(super) fn rank(q: &[f32], proj: &[f32], keys: &[half::f16]) -> Vec<f32> {
    let mut scores = vec![0.; keys.len() / 128];
    rank_into(q, proj, keys, &mut scores, &mut Vec::new());
    scores
}

#[cfg(nemo_graph_asm)]
pub(super) fn rank_into(
    q: &[f32],
    proj: &[f32],
    keys: &[half::f16],
    ranked: &mut [f32],
    tiles: &mut Vec<f32>,
) {
    let proj: &[f32; 4] = proj.try_into().unwrap();
    let scale = proj.map(|p| p / 512f32.sqrt());
    assert_eq!(ranked.len(), keys.len() / 128);
    let per = ranked
        .len()
        .div_ceil(16 * crate::dispatch::workers())
        .max(1);
    tiles.resize(ranked.len().div_ceil(per * 16) * 2048, 0.);
    crate::dispatch::chunks_pair(ranked, tiles, (per * 16, 2048), 1, |part, chunk, tile| {
        for (j, dst) in chunk.chunks_mut(16).enumerate() {
            let i = part * per + j;
            let block = &keys[i * 2048..][..dst.len() * 128];
            if dst.len() == 16 {
                stage(block, tile, 128, 128);
            } else {
                // The last group has no readable padding. Unused lanes
                // are independent and never enter selection.
                for (j, row) in block.as_chunks::<128>().0.iter().enumerate() {
                    for (c, x) in row.iter().enumerate() {
                        tile[c * 16 + j] = x.to_f32();
                    }
                }
            }
            let mut scores = [0.; 16];
            index_tile(q, (&*tile).try_into().unwrap(), &scale, &mut scores);
            dst.copy_from_slice(&scores[..dst.len()]);
        }
    });
}

#[cfg(nemo_graph_asm)]
#[test]
fn packed_index_matches_cached_keys() {
    use half::f16;
    let n = 4099usize;
    let keys: Vec<_> = (0..128 * n)
        .map(|i| f16::from_f32((i as f32).sin()))
        .collect();
    let q: Vec<_> = (0..512).map(|i| (i as f32).cos()).collect();
    let p = [-0.5, 0.75, 0., 0.125];
    let actual = rank(&q, &p, &keys);
    let mut staged = vec![0.; n.next_multiple_of(16) * 128];
    super::append_keys(&mut staged, &keys[..17 * 128], 128, 128, 0);
    super::append_keys(&mut staged, &keys, 128, 128, 17);
    let wide = index(&q, &p, &staged, n);
    for (i, key) in keys.as_chunks::<128>().0.iter().enumerate() {
        let key = key.map(f16::to_f32);
        let expected: f32 = q
            .as_chunks::<128>()
            .0
            .iter()
            .zip(p)
            .map(|(h, w)| super::dot(h, &key).max(0.) * (w / 512f32.sqrt()))
            .sum();
        assert_eq!(actual[i].to_bits(), expected.to_bits());
        assert_eq!(wide[i].to_bits(), expected.to_bits());
    }
}
