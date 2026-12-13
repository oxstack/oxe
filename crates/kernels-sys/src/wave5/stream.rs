//! The archive is row-major. Preserve the interleaved native GEMV's
//! accumulation order even for affine Q4 groups marked silent.
use gguf::oxe2::{tiles::Reader, Chunk, Kind};
use std::arch::aarch64::*;
use std::arch::asm;

#[inline(always)]
fn half(h: [u8; 2]) -> f32 {
    let x: f32;
    // SAFETY: scalar half-to-single conversion on AArch64.
    unsafe {
        asm!(
            "fmov {r:s}, {h:w}",
            "fcvt {r:s}, {r:h}",
            r = out(vreg) x,
            h = in(reg) u16::from_le_bytes(h) as u32,
            options(pure,nomem,nostack)
        )
    };
    x
}

#[inline(always)]
unsafe fn dot(w: uint8x16_t, a: &[u8]) -> int32x4_t {
    let mut sum = vdupq_n_s32(0);
    let x = vld1q_u8(a.first_chunk::<16>().unwrap().as_ptr());
    // SAFETY: run requires dotprod. Both operands are register values.
    asm!(
        "sdot {s:v}.4s, {w:v}.16b, {x:v}.16b",
        s = inout(vreg) sum, w = in(vreg) w, x = in(vreg) x,
        options(pure,nomem,nostack)
    );
    sum
}

#[inline(always)]
unsafe fn q4dot(lo: uint8x16_t, hi: uint8x16_t, a: &[u8]) -> i32 {
    vaddvq_s32(vaddq_s32(dot(lo, a), dot(hi, &a[16..])))
}

#[inline(always)]
unsafe fn q4(meta: [u8; 16], dots: [i32; 8], a: &[u8], dx: f32, mut sum: f32) -> f32 {
    let d = half([meta[0], meta[1]]) * dx;
    let m = half([meta[2], meta[3]]) * dx;
    let mut bias = 0;
    for i in 0..8 {
        let (scale, min) = if i < 4 {
            (meta[4 + i] & 63, meta[8 + i] & 63)
        } else {
            (
                (meta[8 + i] & 15) | ((meta[i] >> 6) << 4),
                (meta[8 + i] >> 4) | ((meta[4 + i] >> 6) << 4),
            )
        };
        sum = d.mul_add((dots[i] * scale as i32) as f32, sum);
        let j = 260 + i * 4;
        let b0 = i16::from_le_bytes([a[j], a[j + 1]]) as i32;
        let b1 = i16::from_le_bytes([a[j + 2], a[j + 3]]) as i32;
        bias += (b0 + b1) * min as i32;
    }
    sum - m * bias as f32
}

#[inline(always)]
unsafe fn q6dot(lo: uint8x16_t, hi: uint8x16_t, a: &[u8]) -> i32 {
    let w = vsubq_u8(
        vsliq_n_u8::<4>(lo, vandq_u8(hi, vdupq_n_u8(3))),
        vdupq_n_u8(32),
    );
    vaddvq_s32(dot(w, a))
}

// Whole cold rows retain GGUF coordinates (including a live row paired
// with a silent gate/up peer). Walk the low and high fields independently.
#[inline(never)]
unsafe fn raw(kind: Kind, c: &mut Reader<'_>, a: &[u8], dx: f32, sum: f32) -> Option<f32> {
    let mask = vdupq_n_u8(15);
    match kind {
        Kind::Q4 => {
            let meta = c.read()?;
            let mut dots = [0; 8];
            for i in 0..4 {
                let l = vld1q_u8(c.read::<16>()?.as_ptr());
                let h = vld1q_u8(c.read::<16>()?.as_ptr());
                dots[i * 2] = q4dot(vandq_u8(l, mask), vandq_u8(h, mask), &a[4 + i * 64..]);
                dots[i * 2 + 1] = q4dot(vshrq_n_u8::<4>(l), vshrq_n_u8::<4>(h), &a[36 + i * 64..]);
            }
            Some(q4(meta, dots, a, dx, sum))
        }
        Kind::Q6 => {
            let mut lows = *c;
            for _ in 0..8 {
                c.read::<16>()?;
            }
            let mut highs = *c;
            for _ in 0..4 {
                c.read::<16>()?;
            }
            let sc = c.read::<16>()?;
            let d = half(c.read()?) * dx;
            let mut total = 0;
            for j in 0..2 {
                let upper = highs;
                for i in 0..4 {
                    if i == 2 {
                        highs = upper;
                    }
                    let l = vld1q_u8(lows.read::<16>()?.as_ptr());
                    let h = vld1q_u8(highs.read::<16>()?.as_ptr());
                    let g = j * 8 + i;
                    let h = if i >= 2 { vshrq_n_u8::<2>(h) } else { h };
                    total += sc[g] as i8 as i32 * q6dot(l, h, &a[4 + 16 * g..]);
                    total += sc[g + 4] as i8 as i32
                        * q6dot(vshrq_n_u8::<4>(l), vshrq_n_u8::<4>(h), &a[68 + 16 * g..]);
                }
            }
            Some(sum + d * total as f32)
        }
    }
}

#[target_feature(enable = "dotprod")]
pub(super) unsafe fn run(chunk: &Chunk<'_>, act: &[u8], out: &mut [f32]) -> Option<()> {
    if chunk.cold.zero_runs()
        && (chunk.cold.decoded_len() == 0
            || act
                .as_chunks::<292>()
                .0
                .iter()
                .all(|a| f32::from_le_bytes(a[..4].try_into().unwrap()).is_finite()))
    {
        let fast = match chunk.kind {
            Kind::Q4 => hot::<false>(chunk, act, out),
            Kind::Q6 => hot::<true>(chunk, act, out),
        };
        if fast.is_some() {
            return fast;
        }
    }
    let [mut index, mut low, mut high, mut cold] =
        [chunk.index, chunk.low, chunk.high, chunk.cold].map(|p| p.reader());
    for y in out {
        let flag = index.read::<1>()?[0];
        if flag > if chunk.paired { 3 } else { 1 } {
            return None;
        }
        let mut sum = 0.;
        for a in act.as_chunks::<292>().0 {
            let dx = f32::from_le_bytes(a[..4].try_into().ok()?);
            if flag != 0 {
                sum = raw(chunk.kind, &mut cold, a, dx, sum)?;
                continue;
            }
            let meta = index.read::<16>()?;
            match chunk.kind {
                Kind::Q4 => {
                    let mask = u16::from_le_bytes(index.read()?);
                    if mask > 255 {
                        return None;
                    }
                    if mask == 0 {
                        if let Some(l) = low.run(8) {
                            sum = hot4(l, &meta, a, dx, sum);
                            continue;
                        }
                    }
                    let mut dots = [0; 8];
                    for (i, dot) in dots.iter_mut().enumerate() {
                        let src = if mask & (1 << i) == 0 {
                            &mut low
                        } else {
                            &mut cold
                        };
                        let v = vld1q_u8(src.read::<16>()?.as_ptr());
                        *dot = q4dot(
                            vandq_u8(v, vdupq_n_u8(15)),
                            vshrq_n_u8::<4>(v),
                            &a[4 + 32 * i..],
                        );
                    }
                    sum = q4(meta, dots, a, dx, sum);
                }
                Kind::Q6 => {
                    let scale_bytes = index.read()?;
                    let d = half(scale_bytes) * dx;
                    let mask = u16::from_le_bytes(index.read()?);
                    if mask == 0 {
                        let (mut l, mut h) = (low, high);
                        if let (Some(lo), Some(hi)) = (l.run(8), h.run(4)) {
                            sum = hot6(lo, hi, &meta, a, d, sum);
                            low = l;
                            high = h;
                            continue;
                        }
                    }
                    let mut total = 0;
                    for (i, &scale) in meta.iter().enumerate() {
                        let (l, h) = if mask & (1 << i) == 0 {
                            (low.read::<8>()?, high.read::<4>()?)
                        } else {
                            (cold.read::<8>()?, cold.read::<4>()?)
                        };
                        let v = vld1_u8(l.as_ptr());
                        let lo = vcombine_u8(v, vshr_n_u8::<4>(v));
                        let hi = vreinterpretq_u8_u32(vdupq_n_u32(u32::from_le_bytes(h)));
                        let shifts = [0, 0, 0, 0, -2, -2, -2, -2, -4, -4, -4, -4, -6, -6, -6, -6];
                        let hi = vshlq_u8(hi, vld1q_s8(shifts.as_ptr()));
                        total += scale as i8 as i32 * q6dot(lo, hi, &a[4 + 16 * i..]);
                    }
                    sum += d * total as f32;
                }
            }
        }
        *y = sum;
    }
    (index.remaining() | low.remaining() | high.remaining() | cold.remaining() == 0).then_some(())
}

// Common case: no cold groups and a dense metadata plane. Borrow eight
// low and four high tiles at a time. Any split run goes to the cursor
// implementation, which also handles mixed hot and cold groups.
type Run<'a> = (&'a [u8], usize, &'static [u8; 16]);

#[inline(always)]
unsafe fn tile(r: Run<'_>, i: usize) -> uint8x16_t {
    // SAFETY: Reader::run spans all the 16-byte loads including the
    // last overlapping one. Callers use 0..8 for low and 0..4 for high.
    let v = vld1q_u8(r.0.as_ptr().add(i * r.1));
    if r.1 == 16 {
        v
    } else {
        vqtbl1q_u8(v, vld1q_u8(r.2.as_ptr()))
    }
}

#[inline(always)]
unsafe fn fold4(d: [int32x4_t; 4]) -> int32x4_t {
    vpaddq_s32(vpaddq_s32(d[0], d[1]), vpaddq_s32(d[2], d[3]))
}

#[inline(always)]
unsafe fn hot4(low: Run<'_>, m: &[u8], a: &[u8; 292], dx: f32, mut acc: f32) -> f32 {
    let d = half([m[0], m[1]]) * dx;
    let dm = half([m[2], m[3]]) * dx;
    let first = u32::from_le_bytes(m[4..8].try_into().unwrap());
    let second = u32::from_le_bytes(m[8..12].try_into().unwrap());
    let last = u32::from_le_bytes(m[12..16].try_into().unwrap());
    let unpack = |x: u32, y: u32| {
        (x & 0x3f3f3f3f) as u64 | ((((y & 0x0f0f0f0f) | ((x >> 2) & 0x30303030)) as u64) << 32)
    };
    let scales = vmovl_u8(vcreate_u8(unpack(first, last)));
    let mins = vreinterpretq_s16_u16(vmovl_u8(vcreate_u8(unpack(second, last >> 4))));
    let bs = a.as_ptr().add(260).cast::<i16>();
    let sums = vpaddq_s16(vld1q_s16(bs), vld1q_s16(bs.add(8)));
    let bias = vaddvq_s32(vmlal_high_s16(
        vmull_s16(vget_low_s16(sums), vget_low_s16(mins)),
        sums,
        mins,
    ));
    let group = |i: usize| {
        let w = tile(low, i);
        let x = &a[4 + 32 * i..];
        vaddq_s32(
            dot(vandq_u8(w, vdupq_n_u8(15)), x),
            dot(vshrq_n_u8::<4>(w), &x[16..]),
        )
    };
    let l = fold4([group(0), group(1), group(2), group(3)]);
    let h = fold4([group(4), group(5), group(6), group(7)]);
    let l = vcvtq_f32_s32(vmulq_s32(
        l,
        vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(scales))),
    ));
    let h = vcvtq_f32_s32(vmulq_s32(h, vreinterpretq_s32_u32(vmovl_high_u16(scales))));
    // Each scaled dot is rounded into the scalar accumulator separately.
    for v in [l, h] {
        acc = d.mul_add(vgetq_lane_f32::<0>(v), acc);
        acc = d.mul_add(vgetq_lane_f32::<1>(v), acc);
        acc = d.mul_add(vgetq_lane_f32::<2>(v), acc);
        acc = d.mul_add(vgetq_lane_f32::<3>(v), acc);
    }
    acc - dm * bias as f32
}

#[inline(always)]
unsafe fn hot6(low: Run<'_>, high: Run<'_>, m: &[u8], a: &[u8; 292], d: f32, acc: f32) -> f32 {
    let shifts = [0, 0, 0, 0, -2, -2, -2, -2, -4, -4, -4, -4, -6, -6, -6, -6];
    let four = |i: usize| {
        let l0 = tile(low, 2 * i);
        let l1 = tile(low, 2 * i + 1);
        let h = tile(high, i);
        let codes = |l: uint8x8_t, j: usize| {
            let lo = vcombine_u8(l, vshr_n_u8::<4>(l));
            let w = if high.1 == 0 {
                vandq_u8(lo, vdupq_n_u8(15))
            } else {
                let idx = [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3];
                let p = vqtbl1q_u8(
                    h,
                    vaddq_u8(vld1q_u8(idx.as_ptr()), vdupq_n_u8((4 * j) as u8)),
                );
                let bits = vshlq_u8(p, vld1q_s8(shifts.as_ptr()));
                vsliq_n_u8::<4>(lo, vandq_u8(bits, vdupq_n_u8(3)))
            };
            dot(vsubq_u8(w, vdupq_n_u8(32)), &a[4 + 64 * i + 16 * j..])
        };
        fold4([
            codes(vget_low_u8(l0), 0),
            codes(vget_high_u8(l0), 1),
            codes(vget_low_u8(l1), 2),
            codes(vget_high_u8(l1), 3),
        ])
    };
    let s = vld1q_s8(m.as_ptr().cast());
    let l = vmovl_s8(vget_low_s8(s));
    let h = vmovl_high_s8(s);
    let t = vmulq_s32(four(0), vmovl_s16(vget_low_s16(l)));
    let t = vmlaq_s32(t, four(1), vmovl_high_s16(l));
    let t = vmlaq_s32(t, four(2), vmovl_s16(vget_low_s16(h)));
    let t = vmlaq_s32(t, four(3), vmovl_high_s16(h));
    acc + d * vaddvq_s32(t) as f32
}

#[target_feature(enable = "dotprod")]
unsafe fn hot<const SIX: bool>(chunk: &Chunk<'_>, act: &[u8], out: &mut [f32]) -> Option<()> {
    let mut index = chunk.index.raw()?;
    let mut low = chunk.low.reader();
    let mut high = chunk.high.reader();
    let stride = if SIX { 20 } else { 18 };
    let mut zero_bytes = chunk.cold.decoded_len();
    for y in out {
        let flag = *index.first()?;
        index = &index[1..];
        if flag != 0 {
            if flag > if chunk.paired { 3 } else { 1 } {
                return None;
            }
            zero_bytes = zero_bytes.checked_sub(chunk.blocks_per_row * chunk.kind.size())?;
            *y = 0.;
            continue;
        }
        let mut acc = 0.;
        for a in act.as_chunks::<292>().0 {
            let (m, rest) = index.split_at_checked(stride)?;
            index = rest;
            if m[stride - 2] != 0 || m[stride - 1] != 0 {
                return None;
            }
            let dx = f32::from_le_bytes(a[..4].try_into().ok()?);
            let l = low.run(8)?;
            acc = if SIX {
                hot6(l, high.run(4)?, m, a, half([m[16], m[17]]) * dx, acc)
            } else {
                hot4(l, m, a, dx, acc)
            };
        }
        *y = acc;
    }
    (zero_bytes == 0 && index.is_empty() && low.remaining() == 0 && high.remaining() == 0)
        .then_some(())
}
