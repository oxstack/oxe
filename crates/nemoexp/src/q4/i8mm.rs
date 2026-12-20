//! Four output rows by P token pairs from the native SDOT layout.
//! Each activation panel is reused across all rows. Weights stay compressed.
use super::{correction, Batch, Block, Inputs};
use rayon::prelude::*;
use std::arch::aarch64::*;

pub(super) struct Pair {
    x: [[i8; 16]; 4],
    scales: [f32; 2],
    bias: [i32; 2],
}

// vmmlaq_s32 is unstable. SAFETY: only called from the i8mm kernel.
#[inline(always)]
unsafe fn mma(mut d: int32x4_t, x: int8x16_t, w: int8x16_t) -> int32x4_t {
    std::arch::asm!(
        "smmla {d:v}.4s, {x:v}.16b, {w:v}.16b",
        d = inout(vreg) d, x = in(vreg) x, w = in(vreg) w,
        options(pure, nomem, nostack)
    );
    d
}

#[inline(never)]
#[target_feature(enable = "i8mm")]
unsafe fn kernel<const Q5: bool, const P: usize>(
    a: &[[Pair; P]],
    w: &[u8],
    out: &mut [f32],
    stride: usize,
    start: usize,
) {
    let mut sums = [[vdupq_n_f32(0.); 2]; P];
    for (block, t) in a.iter().zip(w.chunks_exact(if Q5 { 88 } else { 72 })) {
        // SAFETY: chunks_exact gives eight scale bytes, an optional
        // 16-byte sign plane and four complete 16-byte nibble vectors.
        // All activation loads use fixed-size arrays of the load width.
        let bits = vld1_u16(t.as_ptr().cast());
        let ws = if Q5 {
            vcvt_f32_f16(vreinterpret_f16_u16(bits))
        } else {
            vreinterpretq_f32_u32(vshll_n_u16::<16>(bits))
        };
        let signs = vld1q_u8(t[8..].as_ptr());
        let dots = std::array::from_fn::<_, P, _>(|i| {
            if Q5 {
                return vdupq_n_s32(0);
            }
            let bias = vcombine_s32(vld1_s32(block[i].bias.as_ptr()), vdup_n_s32(0));
            vzip1q_s32(bias, bias)
        });
        let mut dots = dots.map(|v| [v, v]);
        for j in 0..2 {
            let base = if Q5 { 24 } else { 8 };
            let u = vld1q_u8(t[base + 32 * j..].as_ptr());
            let v = vld1q_u8(t[base + 32 * j + 16..].as_ptr());
            let mask = vdupq_n_u8(15);
            // Adjacent SDOT vectors have four bytes per row each.
            // Zip their 32-bit lanes to form two rows of eight bytes.
            let zip = |x, y| {
                let a = vreinterpretq_s32_u8(x);
                let b = vreinterpretq_s32_u8(y);
                [
                    vreinterpretq_s8_s32(vzip1q_s32(a, b)),
                    vreinterpretq_s8_s32(vzip2q_s32(a, b)),
                ]
            };
            let (low, high) = if Q5 {
                // The two source vectors use different bits of the sign plane.
                let extend = |x, bit| vbslq_u8(mask, x, vtstq_u8(signs, vdupq_n_u8(bit)));
                let shift = 2 * j;
                (
                    zip(extend(u, 1 << shift), extend(v, 2 << shift)),
                    zip(
                        extend(vshrq_n_u8::<4>(u), 16 << shift),
                        extend(vshrq_n_u8::<4>(v), 32 << shift),
                    ),
                )
            } else if P == 4 {
                // Unpack before zipping to shorten live ranges at eight tokens.
                (
                    zip(vandq_u8(u, mask), vandq_u8(v, mask)),
                    zip(vshrq_n_u8::<4>(u), vshrq_n_u8::<4>(v)),
                )
            } else {
                let packed = zip(u, v);
                let packed = packed.map(|v| vreinterpretq_u8_s8(v));
                (
                    packed.map(|v| vreinterpretq_s8_u8(vandq_u8(v, mask))),
                    packed.map(|v| vreinterpretq_s8_u8(vshrq_n_u8::<4>(v))),
                )
            };
            for p in 0..P {
                let x = vld1q_s8(block[p].x[j].as_ptr());
                let y = vld1q_s8(block[p].x[j + 2].as_ptr());
                for r in 0..2 {
                    dots[p][r] = mma(mma(dots[p][r], x, low[r]), y, high[r]);
                }
            }
        }
        for p in 0..P {
            // SMMLA lanes are (token 0 rows 0/1, token 1 rows 0/1)
            // and likewise for 2/3. Restore row order before scaling.
            let [a, b] = dots[p].map(|x| vreinterpretq_s64_s32(x));
            let d = [vzip1q_s64(a, b), vzip2q_s64(a, b)];
            for (i, dot) in d.into_iter().enumerate() {
                let f = vcvtq_f32_s32(vreinterpretq_s32_s64(dot));
                sums[p][i] = vaddq_f32(
                    sums[p][i],
                    vmulq_f32(f, vmulq_n_f32(ws, block[p].scales[i])),
                );
            }
        }
    }
    for (i, v) in sums.into_iter().flatten().enumerate() {
        let mut lanes = [0.; 4];
        vst1q_f32(lanes.as_mut_ptr(), v);
        for (row, x) in out.chunks_mut(stride).zip(lanes) {
            if let Some(y) = row.get_mut(start + i) {
                *y = x;
            }
        }
    }
}

pub(super) fn run<const Q5: bool, const P: usize>(
    x: &[Block],
    k: usize,
    w: &[u8],
    rows: usize,
    buffers: &mut crate::weights::Buffers,
) -> Batch {
    let b = x.len() / k;
    let mut flat = buffers.output(b, rows);
    project_into::<Q5, P>(x, k, w, &mut flat, &mut Vec::new());
    buffers.finish(flat, b)
}

pub(super) fn project_into<const Q5: bool, const P: usize>(
    x: &[Block],
    k: usize,
    w: &[u8],
    flat: &mut [f32],
    packed: &mut Vec<[Pair; P]>,
) {
    let b = x.len() / k;
    let size = k * if Q5 { crate::q5::BYTES } else { super::BYTES };
    packed.clear();
    packed.reserve(b.div_ceil(2 * P) * k);
    packed.extend(x.chunks(2 * P * k).flat_map(|panel| {
        (0..k).map(move |j| {
            std::array::from_fn::<_, P, _>(|p| {
                // Repeat the last valid token for a partial panel.
                // Stores below are bounded by the actual batch width.
                let pair = [2 * p, 2 * p + 1].map(|i| &panel[i.min(panel.len() / k - 1) * k + j]);
                Pair {
                    x: std::array::from_fn(|l| {
                        let mut x = [0; 16];
                        for (part, token) in x.as_chunks_mut::<8>().0.iter_mut().zip(pair) {
                            part.copy_from_slice(&token.values[l * 8..][..8]);
                        }
                        x
                    }),
                    scales: pair.map(|v| v.scale),
                    bias: if Q5 { [0; 2] } else { pair.map(correction) },
                }
            })
        })
    }));
    flat.par_chunks_mut(4 * b)
        .with_min_len(4)
        .enumerate()
        .for_each(|(i, dst)| {
            let row = i * 4;
            if dst.len() == 4 * b {
                for (t, panel) in packed.chunks(k).enumerate() {
                    // SAFETY: project checked i8mm before selecting this path.
                    unsafe {
                        kernel::<Q5, P>(panel, &w[row * size..][..4 * size], dst, b, t * 2 * P)
                    }
                }
            } else {
                for (r, y) in dst.chunks_mut(b).enumerate() {
                    for (z, v) in y.iter_mut().zip(x.chunks(k)) {
                        let a = Inputs([v]);
                        *z = if Q5 {
                            crate::q5::scalar(&a, w, row + r)[0]
                        } else {
                            a.scalar(w, row + r)[0]
                        };
                    }
                }
            }
        });
}
