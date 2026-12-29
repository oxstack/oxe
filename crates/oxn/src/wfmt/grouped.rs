//! One pass over native 8x8 records. Retain only integer codes and the affine
//! grid of a row until its peak is known. No per-element float dequantization.
use crate::tiles::half_to_f32;
use std::arch::aarch64::*;

#[derive(Clone, Copy)]
struct Group {
    codes: [uint8x16_t; 2],
    grid: [(f32, f32); 2],
}

// Round 15 * (q - min) / (max - min). A range fitting in four bits
// needs no requantization. The input to TBL is always in 0..=range.
const LEVELS: [[u8; 32]; 32] = {
    let mut table = [[0; 32]; 32];
    let mut r = 0;
    while r < 32 {
        let mut q = 0;
        while q <= r {
            table[r][q] = if r <= 15 { q } else { (15 * q + r / 2) / r } as u8;
            q += 1;
        }
        r += 1;
    }
    table
};

#[inline]
#[target_feature(enable = "neon")]
fn fit(codes: &mut [uint8x16_t], scale: f32, base: f32) -> (f32, f32) {
    let mut low = codes[0];
    let mut high = low;
    if codes.len() == 2 {
        low = vminq_u8(low, codes[1]);
        high = vmaxq_u8(high, codes[1]);
    }
    let min = vminvq_u8(low);
    let range = vmaxvq_u8(high) - min;
    let base = base + min as f32 * scale;
    let n = codes.len() as i32 * 16;
    // SAFETY: each lookup row contains exactly two 16-byte vectors.
    let levels = unsafe { vld1q_u8_x2(LEVELS[range as usize].as_ptr()) };
    let mut sx = 0;
    let mut sy = 0;
    let mut sxx = 0;
    let mut sxy = 0;
    for q in codes {
        let y = vsubq_u8(*q, vdupq_n_u8(min));
        let x = vqtbl2q_u8(levels, y);
        *q = x;
        // One integer least-squares fit on the emitted codes. The largest
        // product sum is 32 * 15 * 31, so u16 reductions are exact.
        sx += i32::from(vaddlvq_u8(x));
        sy += i32::from(vaddlvq_u8(y));
        let dot = |a| {
            let lo = vmull_u8(vget_low_u8(x), vget_low_u8(a));
            i32::from(vaddvq_u16(vmlal_high_u8(lo, x, a)))
        };
        sxx += dot(x);
        sxy += dot(y);
    }
    let det = n * sxx - sx * sx;
    if det == 0 {
        return (0., base);
    }
    let slope = (n * sxy - sx * sy) as f32 / det as f32;
    (
        scale * slope,
        base + scale * ((sy as f32 - slope * sx as f32) / n as f32),
    )
}

#[inline]
#[target_feature(enable = "neon")]
fn read_codes<const Q5: bool>(block: &[u8], row: usize, ib: usize, half: usize) -> uint8x16_t {
    let start = row * 8 + half * 128;
    let load = |off: usize| {
        let bytes = &block[off + start..][..72];
        // SAFETY: two 8-byte row fragments in consecutive 64-byte chunks.
        unsafe { vcombine_u8(vld1_u8(bytes.as_ptr()), vld1_u8(bytes.as_ptr().add(64))) }
    };
    let qs = if Q5 { 384 } else { 128 };
    let raw = load(qs + (ib / 2) * 256);
    let q = if ib & 1 == 0 {
        vandq_u8(raw, vdupq_n_u8(15))
    } else {
        vshrq_n_u8::<4>(raw)
    };
    if Q5 {
        let high = vshlq_u8(load(128), vdupq_n_s8(4 - ib as i8));
        vorrq_u8(q, vandq_u8(high, vdupq_n_u8(16)))
    } else {
        q
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn emit(tile: &mut [u8], lane: usize, group: &Group, fixed: f32, split: bool) -> i32 {
    let mut sum = vdupq_n_s16(0);
    let (mut mult, mut offset) = (0, 0);
    for (part, &q) in group.codes.iter().enumerate() {
        if part == 0 || split {
            let (scale, base) = group.grid[part];
            mult = (scale * fixed).round() as i16;
            offset = (base * fixed).round() as i16;
            let meta = 512 + part * 128 + 2 * lane;
            tile[meta..meta + 2].copy_from_slice(&mult.to_le_bytes());
            tile[meta + 64..meta + 66].copy_from_slice(&offset.to_le_bytes());
        }
        // Match HVX signed halfword arithmetic and rounded saturating shift.
        let expand = |x| {
            let v = vreinterpretq_s16_u16(vmovl_u8(x));
            vqrshrn_n_s16::<7>(vmlaq_n_s16(vdupq_n_s16(offset), v, mult))
        };
        sum = vaddq_s16(
            sum,
            vaddl_s8(expand(vget_low_u8(q)), expand(vget_high_u8(q))),
        );
        let nibbles = vorrq_u8(q, vshlq_n_u8::<4>(vextq_u8::<4>(q, q)));
        let words = vreinterpretq_u32_u8(nibbles);
        let off = part * 256 + lane * 4;
        tile[off..off + 4].copy_from_slice(&vgetq_lane_u32::<0>(words).to_le_bytes());
        tile[off + 128..off + 132].copy_from_slice(&vgetq_lane_u32::<2>(words).to_le_bytes());
    }
    vaddlvq_s16(sum)
}

#[target_feature(enable = "neon")]
pub(super) fn pack<const Q5: bool>(dst: &mut [u8], src: &[u8], o: usize, k: usize) {
    let block = if Q5 { 1408 } else { 1152 };
    let split = crate::moe_w4_group(k as u32) == 16;
    let bytes = if split { 768 } else { 640 };
    let strip = (k / 32) * bytes + 256;
    let stride = k / 256 * block;
    assert_eq!(src.len(), o / 8 * stride);
    assert_eq!(dst.len(), o / 32 * strip);
    let mut groups = vec![
        Group {
            codes: [vdupq_n_u8(0); 2],
            grid: [(0., 0.); 2]
        };
        k / 32
    ];
    for (input, output) in src
        .chunks_exact(4 * stride)
        .zip(dst.chunks_exact_mut(strip))
    {
        for lane in 0..32 {
            let j = lane % 8;
            let row = &input[lane / 8 * stride..][..stride];
            let mut peak = 0f32;
            for (b, chunk) in row.chunks_exact(block).zip(groups.as_chunks_mut::<8>().0) {
                let half = |at| half_to_f32(u16::from_le_bytes([b[at], b[at + 1]]));
                let d = half(2 * j);
                let dmin = half(16 + 2 * j);
                for (ib, group) in chunk.iter_mut().enumerate() {
                    let sc = &b[32 + 12 * ib + j % 4..];
                    let (sv, mv) = if j < 4 {
                        (sc[0] & 63, sc[4] & 63)
                    } else {
                        (
                            (sc[8] & 15) | ((sc[0] >> 6) << 4),
                            (sc[8] >> 4) | ((sc[4] >> 6) << 4),
                        )
                    };
                    let scale = d * f32::from(sv);
                    let base = -dmin * f32::from(mv);
                    let a = read_codes::<Q5>(b, j, ib, 0);
                    let b = read_codes::<Q5>(b, j, ib, 1);
                    let lo = vminvq_u8(vminq_u8(a, b));
                    let hi = vmaxvq_u8(vmaxq_u8(a, b));
                    peak = peak
                        .max((base + scale * f32::from(lo)).abs())
                        .max((base + scale * f32::from(hi)).abs());
                    group.codes = [a, b];
                    if Q5 {
                        for (grid, codes) in group
                            .grid
                            .iter_mut()
                            .zip(group.codes.chunks_mut(if split { 1 } else { 2 }))
                        {
                            *grid = fit(codes, scale, base);
                        }
                    } else {
                        group.grid = [(scale, base); 2];
                    }
                }
            }
            let unit = peak / 127.;
            let fixed = if unit > 0. { 128. / unit } else { 0. };
            let sum: i32 = output
                .chunks_exact_mut(bytes)
                .zip(&groups)
                .map(|(tile, group)| emit(tile, lane, group, fixed, split))
                .sum();
            let end = strip - 256 + lane * 4;
            output[end..end + 4].copy_from_slice(&unit.to_le_bytes());
            output[end + 128..end + 132].copy_from_slice(&(-128 * sum).to_le_bytes());
        }
    }
}
