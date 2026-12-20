//! GGML MXFP4 rows. A partial final block still occupies 17 bytes.
pub(crate) mod sigma;
use int8_gemm::{Order, Packed};
use rayon::prelude::*;
pub(crate) use sigma::tail_norms;
pub(crate) const LUT: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

#[inline]
const fn scale(e: u8) -> f32 {
    f32::from_bits(match e {
        0 => 1 << 21,
        1 => 1 << 22,
        _ => ((e - 1) as u32) << 23,
    })
}

pub fn dequant(e: u8, code: u8) -> f32 {
    if code == 8 {
        -0.0
    } else {
        LUT[code as usize] as f32 * scale(e)
    }
}
#[inline]
fn nibble(block: &[u8], j: usize) -> u8 {
    (block[1 + j % 16] >> (4 * (j / 16))) & 15
}

// Four independent lanes, reduced pairwise identically on all platforms.
pub(crate) fn dot(x: &[f32], weight: impl Fn(usize) -> f32) -> f32 {
    let mut acc = [0.; 4];
    for (j, &v) in x.iter().enumerate() {
        acc[j % 4] += weight(j) * v;
    }
    (acc[0] + acc[1]) + (acc[2] + acc[3])
}

fn rows<'a>(
    w: &'a [u8],
    k: usize,
    m: usize,
) -> Result<std::slice::ChunksExact<'a, u8>, &'static str> {
    let stride = k.div_ceil(32) * 17;
    if stride == 0 || stride.checked_mul(m) != Some(w.len()) {
        return Err("invalid MXFP4 shape");
    }
    Ok(w.chunks_exact(stride))
}
fn scalar(row: &[u8], x: &[f32]) -> f32 {
    dot(x, |j| {
        let b = &row[j / 32 * 17..];
        dequant(b[0], nibble(b, j % 32))
    })
}

pub fn gemv_ref(w: &[u8], x: &[f32], y: &mut [f32]) -> Result<(), &'static str> {
    let matrix = rows(w, x.len(), y.len())?;
    for (out, row) in y.iter_mut().zip(matrix) {
        *out = scalar(row, x);
    }
    Ok(())
}
pub fn gemv(w: &[u8], x: &[f32], y: &mut [f32]) -> Result<(), &'static str> {
    let matrix = rows(w, x.len(), y.len())?;
    for (out, row) in y.iter_mut().zip(matrix) {
        #[cfg(target_arch = "aarch64")]
        if x.len().is_multiple_of(32) {
            *out = neon::row_dot(row, x);
            continue;
        }
        *out = scalar(row, x);
    }
    Ok(())
}

/// Already-quantized signed inputs with one FP32 multiplier per block.
/// No implicit activation quantization on the strict FP32 path. Each integer
/// sum is bounded by 32 * 12 * 128, exactly representable in FP32.
pub fn gemv_i8(w: &[u8], x: &[i8], multipliers: &[f32], y: &mut [f32]) -> Result<(), &'static str> {
    let matrix = rows(w, x.len(), y.len())?;
    if multipliers.len() != x.len().div_ceil(32) {
        return Err("invalid input scales");
    }
    for (out, row) in y.iter_mut().zip(matrix) {
        *out = 0.;
        for ((block, v), &factor) in row
            .as_chunks::<17>()
            .0
            .iter()
            .zip(x.chunks(32))
            .zip(multipliers)
        {
            let n = integer_dot(block, v);
            *out += (n as f32 * scale(block[0])) * factor;
        }
    }
    Ok(())
}
fn integer_dot(block: &[u8; 17], v: &[i8]) -> i32 {
    #[cfg(target_arch = "aarch64")]
    if v.len() == 32 && std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: CPU feature verified and both input slices are complete.
        return unsafe { neon::integer_dot(&block[1..], v) };
    }
    integer_ref(block, v)
}
fn integer_ref(block: &[u8], v: &[i8]) -> i32 {
    v.iter()
        .enumerate()
        .map(|(i, &a)| i32::from(a) * i32::from(LUT[nibble(block, i) as usize]))
        .sum()
}

/// Run up to 32 Nano inputs with 1..=10 token-major routes each.
/// Each image concatenates W1 and W2 in GGML row order (17 bytes per
/// 32 weights). Returns None for disabled or unsupported Metal calls.
#[cfg(target_os = "macos")]
pub fn metal_moe(images: &[&[u8]], weights: &[f32], x: &[Vec<f32>]) -> Option<Vec<Vec<f32>>> {
    if images.len() > 320 {
        return None;
    }
    let routes: Vec<_> = images
        .iter()
        .copied()
        .map(crate::metal::Expert::RowMajor)
        .collect();
    crate::metal::moe(&routes, weights, x, crate::NANO.hidden)
}

pub fn squared_relu(x: f32) -> f32 {
    if x <= 0. {
        return 0.;
    }
    let u = (16. * (x / 16.).tanh()).max(0.);
    u * u
}

/// Dense reference for finite weights, in increasing hidden-index order.
pub fn dense_w2(w: &[u8], a: &[f32], y: &mut [f32]) -> Result<(), &'static str> {
    let matrix = rows(w, a.len(), y.len())?;
    for (out, row) in y.iter_mut().zip(matrix) {
        *out = 0.;
        for (j, &v) in a.iter().enumerate() {
            let b = &row[j / 32 * 17..];
            let weight = dequant(b[0], nibble(b, j % 32));
            *out += weight * v;
        }
    }
    Ok(())
}

/// Transpose once at expert admission. Each code byte holds two outputs
/// (i and i+16 within a 32-output tile) for the same hidden neuron.
pub struct PackedW2 {
    hidden: usize,
    outputs: usize,
    scales: Vec<u8>,
    codes: Vec<u8>,
}
impl PackedW2 {
    pub fn pack(w: &[u8], hidden: usize, outputs: usize) -> Result<Self, &'static str> {
        if hidden > crate::descriptor::Descriptor::HIDDEN
            || outputs > crate::descriptor::Descriptor::LATENT
        {
            return Err("exceeds one Nano expert");
        }
        if outputs == 0 || !outputs.is_multiple_of(32) {
            return Err("expected complete output tiles");
        }
        let matrix = rows(w, hidden, outputs)?;
        // Both allocations together are bounded by the checked source extent.
        let mut scales = vec![0; hidden.div_ceil(32) * outputs];
        let mut codes = vec![0; hidden * (outputs / 2)];
        // Pair output rows before the transpose so each destination byte
        // is written once. Keep the 32 hidden rows of a block hot together.
        let stride = w.len() / matrix.len();
        for b in 0..hidden.div_ceil(32) {
            for tile in 0..outputs / 32 {
                for i in 0..16 {
                    let index = tile * 32 + i;
                    let off = index * stride + b * 17;
                    let lo = &w[off..][..17];
                    let hi = &w[off + 16 * stride..][..17];
                    scales[b * outputs + index] = lo[0];
                    scales[b * outputs + index + 16] = hi[0];
                    for j in 0..32.min(hidden - b * 32) {
                        codes[(b * 32 + j) * (outputs / 2) + tile * 16 + i] =
                            nibble(lo, j) | (nibble(hi, j) << 4);
                    }
                }
            }
        }
        Ok(Self {
            hidden,
            outputs,
            scales,
            codes,
        })
    }
    pub(crate) fn store(&self, dst: &mut [u8]) {
        let (a, b) = dst.split_at_mut(self.scales.len());
        a.copy_from_slice(&self.scales);
        b.copy_from_slice(&self.codes);
    }
    pub fn apply(&self, a: &[f32], y: &mut [f32]) -> Result<(), &'static str> {
        apply(self.hidden, self.outputs, &self.scales, &self.codes, a, y).map(|_| ())
    }
}
pub(crate) fn apply(
    hidden: usize,
    outputs: usize,
    scales: &[u8],
    codes: &[u8],
    a: &[f32],
    y: &mut [f32],
) -> Result<usize, &'static str> {
    if a.len() != hidden || y.len() != outputs || hidden > crate::descriptor::Descriptor::HIDDEN {
        return Err("invalid w2 buffers");
    }
    let mut storage = [0; crate::descriptor::Descriptor::HIDDEN.div_ceil(32)];
    let masks = &mut storage[..hidden.div_ceil(32)];
    for (mask, values) in masks.iter_mut().zip(a.chunks(32)) {
        *mask = activity(values);
    }
    let width = strip_width(1);
    y.par_chunks_mut(width)
        .enumerate()
        .for_each(|(i, dst)| strip(outputs, scales, codes, a, masks, i * width, dst));
    Ok(hidden - masks.iter().map(|m| m.count_ones() as usize).sum::<usize>())
}

#[cfg(target_arch = "aarch64")]
use neon::factors as tile_factors;
#[cfg(not(target_arch = "aarch64"))]
fn tile_factors(sc: &[u8; 32]) -> [f32; 32] {
    sc.map(scale)
}

const STRIPE: usize = 256;
// A single lane benefits from long strips. Two or more lanes share
// each decoded tile through the ascending neuron and lane bitmaps.
const DECODE_LANES: usize = 1;

// Keep eight independent tasks for a single 768-output expert. With
// enough experts, each full strip consumes two aligned lines in the cache.
fn strip_width(experts: usize) -> usize {
    match experts {
        1 => 96,
        2 => 128,
        _ => STRIPE,
    }
}

fn activity(values: &[f32]) -> u32 {
    let mut mask = 0;
    for (j, &v) in values.iter().enumerate() {
        mask |= u32::from(v != 0.) << j;
    }
    mask
}

fn strip_rows(
    outputs: usize,
    scales: &[u8],
    codes: &[u8],
    values: &[Vec<f32>],
    masks: &[u32],
    offset: usize,
    rows: &mut [&mut [f32]],
) {
    for (lane, (dst, a)) in rows.iter_mut().zip(values).enumerate() {
        let blocks = a.len() / 32;
        strip(
            outputs,
            scales,
            codes,
            a,
            &masks[lane * blocks..][..blocks],
            offset,
            dst,
        );
    }
}

fn strip(
    outputs: usize,
    scales: &[u8],
    codes: &[u8],
    a: &[f32],
    masks: &[u32],
    offset: usize,
    dst: &mut [f32],
) {
    // On sparse strips the whole reduction fits in registers. Dense
    // strips benefit from revisiting adjacent bytes every 64 live rows.
    #[cfg(nemo_block_asm)]
    if masks.len() == 128
        && a.len() >= 4096
        && outputs.is_multiple_of(32)
        && offset.is_multiple_of(32)
        && offset < outputs
        && dst.len() <= outputs - offset
        && dst.len().is_multiple_of(32)
        && outputs <= scales.len() / 128
        && outputs <= codes.len() / (128 * 16)
    {
        let active = masks.iter().map(|m| m.count_ones()).sum::<u32>();
        if active == 0 {
            dst.fill(0.);
            return;
        }
        // On M2 the advantage narrows as the active set grows. Limit the
        // single-pass walk to the low-density end of the measured range.
        if active <= 320
            && dst
                .as_chunks_mut::<32>()
                .0
                .iter_mut()
                .enumerate()
                .all(|(i, tile)| {
                    unsafe extern "C" {
                        fn nemo_mx_down(
                            sc: *const u8,
                            c: *const u8,
                            m: *const u32,
                            n: usize,
                            width: usize,
                            a: *const f32,
                            y: *mut f32,
                        ) -> u32;
                    }
                    let col = offset + 32 * i;
                    // SAFETY: each mask spans 32 valid activations and packed rows.
                    // The aligned tile fits every row. Fallback resets all tiles.
                    unsafe {
                        nemo_mx_down(
                            scales[col..].as_ptr(),
                            codes[col / 2..].as_ptr(),
                            masks.as_ptr(),
                            masks.len(),
                            outputs,
                            a.as_ptr(),
                            tile.as_mut_ptr(),
                        ) != 0
                    }
                })
        {
            return;
        }
    }
    dst.fill(0.);
    let mut end = 0;
    while end < masks.len() {
        let first = end;
        let mut count = 0;
        while end < masks.len() {
            count += masks[end].count_ones();
            if count > 64 {
                break;
            }
            end += 1;
        }
        for (t, out) in dst.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            micro(
                outputs,
                &scales[first * outputs..],
                &codes[first * 16 * outputs..],
                &a[first * 32..],
                &masks[first..end],
                offset + t * 32,
                out,
            );
        }
    }
}

// Eight accumulators and eight scales fit alongside the unpack temporaries.
#[inline(never)]
fn micro(
    outputs: usize,
    scales: &[u8],
    codes: &[u8],
    a: &[f32],
    masks: &[u32],
    offset: usize,
    dst: &mut [f32; 32],
) {
    #[cfg(target_arch = "aarch64")]
    let mut acc = neon::load_tile(dst);
    #[cfg(not(target_arch = "aarch64"))]
    let mut acc = *dst;
    for (b, &active) in masks.iter().enumerate() {
        if active == 0 {
            continue;
        }
        let start = b * outputs + offset;
        let factors = tile_factors(scales[start..].first_chunk::<32>().unwrap());
        let mut mask = active;
        while mask != 0 {
            let j = b * 32 + mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let p = j * (outputs / 2) + offset / 2;
            let code = &codes[p..p + 16];
            #[cfg(target_arch = "aarch64")]
            neon::add(&neon::scaled(code, &factors), a[j], &mut acc);
            #[cfg(not(target_arch = "aarch64"))]
            for i in 0..32 {
                let c = (code[i % 16] >> (4 * (i / 16))) & 15;
                acc[i] += LUT[c as usize] as f32 * factors[i] * a[j];
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    neon::store_tile(acc, dst);
    #[cfg(not(target_arch = "aarch64"))]
    dst.copy_from_slice(&acc);
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::*;
    use std::arch::aarch64::*;

    static SCALES: [f32; 256] = {
        let mut table = [0.; 256];
        let mut i = 0;
        while i < 256 {
            table[i] = scale(i as u8);
            i += 1;
        }
        table
    };

    #[target_feature(enable = "dotprod")]
    pub(super) unsafe fn batch_dot<const LANES: usize>(
        rows: [&[u8]; 4],
        inputs: &[&Input<'_>],
    ) -> [[f32; 4]; LANES] {
        let table = vreinterpretq_u8_s8(vld1q_s8(LUT.as_ptr()));
        let mut sums = [vdupq_n_f32(0.); LANES];
        for j in 0..inputs[0].blocks.len() {
            let blocks = rows.map(|row| &row.as_chunks::<17>().0[j]);
            let scales = blocks.map(|b| SCALES[b[0] as usize]);
            // SAFETY: four scales, 16 packed bytes per block, 32 activation codes.
            let ws = vld1q_f32(scales.as_ptr());
            let weights = blocks.map(|b| {
                let bytes = vld1q_u8(b[1..].as_ptr());
                let lo = vreinterpretq_s8_u8(vqtbl1q_u8(table, vandq_u8(bytes, vdupq_n_u8(15))));
                let hi = vreinterpretq_s8_u8(vqtbl1q_u8(table, vshrq_n_u8::<4>(bytes)));
                (lo, hi)
            });
            for (sum, x) in sums.iter_mut().zip(inputs) {
                let v = &x.blocks[j];
                let a = vld1q_s8(v.values.as_ptr());
                let b = vld1q_s8(v.values[16..].as_ptr());
                let [p, q, r, s] =
                    weights.map(|(lo, hi)| vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, a), hi, b));
                let d = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(p, q), vpaddq_s32(r, s)));
                *sum = vaddq_f32(*sum, vmulq_n_f32(vmulq_f32(d, ws), v.scale));
            }
        }
        sums.map(|sum| {
            let mut lanes = [0.; 4];
            vst1q_f32(lanes.as_mut_ptr(), sum);
            lanes
        })
    }
    #[target_feature(enable = "dotprod")]
    pub(super) unsafe fn integer_dot(codes: &[u8], v: &[i8]) -> i32 {
        let bytes = vld1q_u8(codes.as_ptr());
        let table = vreinterpretq_u8_s8(vld1q_s8(LUT.as_ptr()));
        let lo = vreinterpretq_s8_u8(vqtbl1q_u8(table, vandq_u8(bytes, vdupq_n_u8(15))));
        let hi = vreinterpretq_s8_u8(vqtbl1q_u8(table, vshrq_n_u8::<4>(bytes)));
        let acc = vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(v.as_ptr()));
        vaddvq_s32(vdotq_s32(acc, hi, vld1q_s8(v[16..].as_ptr())))
    }
    #[inline(always)]
    unsafe fn table() -> uint8x16_t {
        // The doubled E2M1 values are small integers. All fit exactly
        // in FP16 with a zero low byte. TBL + SHLL reconstruct their bits
        // before widening to FP32, with no half-precision arithmetic.
        const HIGH: [u8; 16] = [
            0, 0x3c, 0x40, 0x42, 0x44, 0x46, 0x48, 0x4a, 0x80, 0xbc, 0xc0, 0xc2, 0xc4, 0xc6, 0xc8,
            0xca,
        ];
        vld1q_u8(HIGH.as_ptr())
    }
    #[inline(always)]
    unsafe fn unpack(p: *const u8, table: uint8x16_t, adjustment: Option<[uint8x16_t; 2]>) -> Tile {
        let bytes = vld1q_u8(p);
        let mut result = [vdupq_n_f32(0.); 8];
        for (i, (dst, idx)) in result
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip([vandq_u8(bytes, vdupq_n_u8(15)), vshrq_n_u8::<4>(bytes)])
            .enumerate()
        {
            let mut q = vqtbl1q_u8(table, idx);
            if let Some(delta) = adjustment {
                // Subtract four per exponent step in the high byte. At e=114
                // even +/-1 is normal. Saturation handles +0, preserve -0 explicitly.
                q = vbslq_u8(vceqq_u8(q, vdupq_n_u8(0x80)), q, vqsubq_u8(q, delta[i]));
            }
            for (pair, bytes) in dst
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip([vget_low_u8(q), vget_high_u8(q)])
            {
                let h = vreinterpretq_f16_u16(vshll_n_u8::<8>(bytes));
                pair[0] = vcvt_f32_f16(vget_low_f16(h));
                pair[1] = vcvt_high_f32_f16(h);
            }
        }
        result
    }
    #[inline(always)]
    pub(super) fn scaled_block(b: &[u8; 17]) -> Tile {
        // SAFETY: the exponent is followed by exactly 16 packed bytes.
        unsafe {
            let p = b[1..].as_ptr();
            if (114..=128).contains(&b[0]) {
                // W1 shares an exponent across the block. Scale the table once,
                // leaving lane 8 (-0) alone.
                let delta = vsetq_lane_u8::<8>(0, vdupq_n_u8(4 * (128 - b[0])));
                unpack(p, vqsubq_u8(table(), delta), None)
            } else {
                unpack(p, table(), None).map(|q| vmulq_n_f32(q, scale(b[0])))
            }
        }
    }
    pub(super) fn shared_row(row: &[u8], inputs: &[&Input<'_>], sums: &mut [f32; 8]) {
        // SAFETY: complete MX blocks, and four f32 per activation chunk.
        unsafe {
            let mut acc = [vdupq_n_f32(0.); 8];
            for (j, b) in row.as_chunks::<17>().0.iter().enumerate() {
                // On M2, sharing the FP32 multiply across tokens beats
                // the extra exponent branch in this loop.
                let weights =
                    unpack(b[1..].as_ptr(), table(), None).map(|q| vmulq_n_f32(q, scale(b[0])));
                for (dst, v) in acc.iter_mut().zip(inputs) {
                    let x = &v.x.as_chunks::<32>().0[j];
                    for (weight, a) in weights.iter().zip(x.as_chunks::<4>().0) {
                        *dst = vaddq_f32(*dst, vmulq_f32(*weight, vld1q_f32(a.as_ptr())));
                    }
                }
            }
            *sums = acc.map(|v| vaddvq_f32(v));
        }
    }
    pub(super) fn row_dot(row: &[u8], x: &[f32]) -> f32 {
        // SAFETY: chunks prove all 16-byte loads fit. NEON is baseline on AArch64.
        unsafe {
            let mut acc = vdupq_n_f32(0.);
            for (b, inputs) in row
                .as_chunks::<17>()
                .0
                .iter()
                .zip(x.as_chunks::<32>().0.iter())
            {
                for (q, v) in scaled_block(b)
                    .into_iter()
                    .zip(inputs.as_chunks::<4>().0.iter())
                {
                    acc = vaddq_f32(acc, vmulq_f32(q, vld1q_f32(v.as_ptr())));
                }
            }
            vaddvq_f32(acc)
        }
    }
    type Tile = [float32x4_t; 8];
    #[inline(always)]
    pub(super) fn expand(bytes: &[u8; 32]) -> [f32; 32] {
        // The high half of scale(e) is (e-1)*128 for e >= 2.
        // The linear lower bound supplies 32 and 64 for subnormal e=0,1.
        // SAFETY: each iteration reads eight bytes and writes two groups of four floats.
        unsafe {
            let mut dst = [0.; 32];
            for (src, out) in bytes
                .as_chunks::<8>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<8>().0)
            {
                let e = vmovl_u8(vld1_u8(src.as_ptr()));
                let hi = vmaxq_u16(
                    vqsubq_u16(vshlq_n_u16::<7>(e), vdupq_n_u16(128)),
                    vshlq_n_u16::<5>(vaddq_u16(e, vdupq_n_u16(1))),
                );
                vst1q_f32(
                    out.as_mut_ptr(),
                    vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(hi))),
                );
                vst1q_f32(
                    out[4..].as_mut_ptr(),
                    vreinterpretq_f32_u32(vshll_high_n_u16::<16>(hi)),
                );
            }
            dst
        }
    }

    pub(super) fn load_tile(src: &[f32; 32]) -> Tile {
        // SAFETY: each vector reads exactly four elements of the tile.
        std::array::from_fn(|i| unsafe { vld1q_f32(src[i * 4..].as_ptr()) })
    }
    pub(super) fn zero_tile() -> Tile {
        // SAFETY: NEON is baseline on AArch64.
        unsafe { [vdupq_n_f32(0.); 8] }
    }
    pub(super) fn store_tile(acc: Tile, dst: &mut [f32]) {
        for (chunk, v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(acc) {
            // SAFETY: each destination contains four floats.
            unsafe { vst1q_f32(chunk.as_mut_ptr(), v) }
        }
    }
    #[derive(Clone, Copy)]
    pub(super) enum Factors {
        High([uint8x16_t; 2]),
        Full([f32; 32]),
    }
    #[inline(always)]
    pub(super) fn factors(sc: &[u8; 32]) -> Factors {
        // SAFETY: two complete vectors of exponent bytes.
        unsafe {
            let e = [vld1q_u8(sc.as_ptr()), vld1q_u8(sc[16..].as_ptr())];
            let delta = e.map(|v| vsubq_u8(vdupq_n_u8(128), v));
            // Exponents above 128 wrap to a difference larger than 14.
            if vmaxvq_u8(vmaxq_u8(delta[0], delta[1])) <= 14 {
                Factors::High(delta.map(|v| vshlq_n_u8::<2>(v)))
            } else {
                Factors::Full(expand(sc))
            }
        }
    }
    #[inline(always)]
    pub(super) fn scaled(code: &[u8], s: &Factors) -> Tile {
        assert_eq!(code.len(), 16);
        // SAFETY: complete code tile and four scales per vector.
        unsafe {
            let s = match s {
                Factors::High(delta) => return unpack(code.as_ptr(), table(), Some(*delta)),
                Factors::Full(s) => s,
            };
            let mut q = unpack(code.as_ptr(), table(), None);
            for (w, factor) in q.iter_mut().zip(s.as_chunks::<4>().0) {
                *w = vmulq_f32(*w, vld1q_f32(factor.as_ptr()));
            }
            q
        }
    }
    #[inline(always)]
    pub(super) fn add(weights: &Tile, v: f32, out: &mut Tile) {
        for (dst, &w) in out.iter_mut().zip(weights) {
            // SAFETY: AArch64 baseline NEON, register operands only.
            unsafe {
                *dst = vaddq_f32(*dst, vmulq_n_f32(w, v));
            }
        }
    }

    #[inline(never)]
    pub(super) fn token<const N: usize, const SINGLE: bool>(
        ws: &Active<'_>,
        t: usize,
        tile: &[f32],
        dst: &mut [f32],
    ) {
        // SAFETY: baseline NEON. Each load and store uses a checked four-float chunk.
        unsafe {
            let initial = dst.as_chunks::<4>().0;
            let mut acc: [_; N] = std::array::from_fn(|i| vld1q_f32(initial[i].as_ptr()));
            ws.active::<SINGLE>(t, |j, v| {
                let row = &tile[j * N * 4..][..N * 4];
                let chunks = row.as_chunks::<4>().0;
                for i in 0..N {
                    let w = vld1q_f32(chunks[i].as_ptr());
                    acc[i] = vaddq_f32(acc[i], vmulq_f32(w, vdupq_n_f32(v)));
                    // Keep LLVM from scheduling all 16 loads ahead of the adds
                    // (16 weights + 16 sums + the broadcast spills a sum).
                    if N == 16 && i == 7 {
                        std::arch::asm!("/* {0:v} */", in(vreg) acc[i], options(nostack, preserves_flags));
                    }
                }
            });
            for (out, a) in dst.as_chunks_mut::<4>().0.iter_mut().zip(acc) {
                vst1q_f32(out.as_mut_ptr(), a);
            }
        }
    }

    #[inline(always)]
    fn store_steps(steps: &mut [u8], v: usize, lo: int8x16_t, hi: int8x16_t) {
        let lane = (v % 8) * 8;
        let dst = &mut steps[lane..][..3 * 64 + 8];
        // SAFETY: the checked slice covers all four eight-byte stores,
        // spaced 64 bytes apart. NEON permits unaligned stores.
        unsafe {
            let p = dst.as_mut_ptr().cast::<i8>();
            vst1_s8(p, vget_low_s8(lo));
            vst1_s8(p.add(64), vget_high_s8(lo));
            vst1_s8(p.add(128), vget_low_s8(hi));
            vst1_s8(p.add(192), vget_high_s8(hi));
        }
    }

    #[inline(always)]
    pub(super) fn pack_block(b: &[u8; 17], steps: &mut [u8], v: usize) {
        // SAFETY: LUT and the code payload after the exponent each contain 16 bytes.
        unsafe {
            let table = vld1q_s8(LUT.as_ptr());
            let bytes = vld1q_u8(b[1..].as_ptr());
            let lo = vqtbl1q_s8(table, vandq_u8(bytes, vdupq_n_u8(15)));
            let hi = vqtbl1q_s8(table, vshrq_n_u8::<4>(bytes));
            store_steps(steps, v, lo, hi);
        }
    }

    #[inline(always)]
    pub(super) fn pack_input(b: &[i8; 32], steps: &mut [u8], v: usize) {
        // SAFETY: both halves of the fixed-size activation block contain 16 bytes.
        unsafe {
            store_steps(steps, v, vld1q_s8(b.as_ptr()), vld1q_s8(b[16..].as_ptr()));
        }
    }

    pub(super) fn four_float(rows: [&[u8]; 4], x: &[f32]) -> [f32; 4] {
        // SAFETY: fixed chunks bound all activation and code loads.
        unsafe {
            let mut acc = [vdupq_n_f32(0.); 4];
            for (j, block) in x.as_chunks::<32>().0.iter().enumerate() {
                let a: [_; 8] =
                    std::array::from_fn(|i| vld1q_f32(block.as_chunks::<4>().0[i].as_ptr()));
                for (dst, row) in acc.iter_mut().zip(rows) {
                    let b = &row.as_chunks::<17>().0[j];
                    for (q, v) in scaled_block(b).into_iter().zip(a) {
                        *dst = vaddq_f32(*dst, vmulq_f32(q, v));
                    }
                }
            }
            acc.map(|v| vaddvq_f32(v))
        }
    }
}

// Inputs are quantized once per token, shared by its ten routes.
#[derive(Clone)]
pub(crate) struct Input<'a> {
    x: &'a [f32],
    blocks: Vec<crate::q8::Block>,
}
impl<'a> Input<'a> {
    pub(crate) fn batch(rows: &'a [Vec<f32>], compact: bool) -> Vec<Self> {
        rows.iter().map(|r| Self::new(r, compact)).collect()
    }

    pub(crate) fn to_wire(&self) -> Option<oxe_mesh::nemo::CompactRow> {
        if self.blocks.len() != 24 {
            return None;
        }
        Some(oxe_mesh::nemo::CompactRow {
            values: std::array::from_fn(|i| self.blocks[i / 32].values[i % 32]),
            scales: std::array::from_fn(|j| self.blocks[j].scale),
        })
    }

    pub(crate) fn from_wire(row: &oxe_mesh::nemo::CompactRow) -> Self {
        Self {
            x: &[],
            blocks: row
                .values
                .as_chunks::<32>()
                .0
                .iter()
                .zip(row.scales)
                .map(|(&values, scale)| crate::q8::Block { values, scale })
                .collect(),
        }
    }

    pub fn new(x: &'a [f32], compact: bool) -> Self {
        Self {
            x,
            blocks: if compact {
                x.as_chunks::<32>()
                    .0
                    .iter()
                    .map(crate::q8::Block::quant)
                    .collect()
            } else {
                vec![]
            },
        }
    }
}

// Two GEMM token groups, one bit per active lane in the down projection.
pub(crate) const GROUP: usize = u16::BITS as usize;

// Each block spans four K=8 steps in a group of eight vectors.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn packed_block(p: &mut Packed, v: usize, j: usize) -> (&mut [u8], &mut f32) {
    let block = (v / 8) * p.nchunks() + j;
    let (data, scales) = p.parts_mut();
    (
        &mut data[block * 256..][..256],
        &mut scales[block * 8 + v % 8],
    )
}

fn pack_inputs(inputs: &[&Input<'_>]) -> Packed {
    let mut x = Packed::zeroed(inputs.len(), inputs[0].blocks.len() * 32, 32);
    for (lane, input) in inputs.iter().enumerate() {
        for (i, b) in input.blocks.iter().enumerate() {
            #[cfg(target_arch = "aarch64")]
            {
                let (steps, scale) = packed_block(&mut x, lane, i);
                neon::pack_input(&b.values, steps, lane);
                *scale = b.scale;
            }
            #[cfg(not(target_arch = "aarch64"))]
            x.set_codes(lane, i * 32, &b.values, &[b.scale]);
        }
    }
    x
}

fn dense_up(up: &[u8], stride: usize, x: &Packed, a: &mut [&mut [f32]]) {
    wide_up(up, stride, x, |i, first, data| {
        for (dst, row) in a[first..].iter_mut().zip(data.as_chunks::<32>().0) {
            dst[i * 32..][..32].copy_from_slice(&row.map(squared_relu));
        }
    });
}

fn wide_up(up: &[u8], stride: usize, x: &Packed, mut emit: impl FnMut(usize, usize, &[f32])) {
    const PANEL: usize = 32;
    thread_local! {
        static PANEL_BUF: std::cell::RefCell<Option<(Packed,Vec<f32>)>> = const { std::cell::RefCell::new(None) };
    }
    // The GEMM and its sink are serial within this worker.
    PANEL_BUF.with_borrow_mut(|buf| {
        if buf.as_ref().is_none_or(|(w, _)| w.k() != x.k()) {
            *buf = Some((Packed::zeroed(PANEL, x.k(), 32), Vec::new()));
        }
        let (w, scratch) = buf.as_mut().unwrap();
        for (i, panel) in up.chunks_exact(PANEL * stride).enumerate() {
            for (row, bytes) in panel.chunks_exact(stride).enumerate() {
                for (j, b) in bytes.as_chunks::<17>().0.iter().enumerate() {
                    #[cfg(target_arch = "aarch64")]
                    {
                        let (steps, factor) = packed_block(w, row, j);
                        neon::pack_block(b, steps, row);
                        *factor = scale(b[0]);
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        let codes = std::array::from_fn::<_, 32, _>(|k| LUT[nibble(b, k) as usize]);
                        w.set_codes(row, j * 32, &codes, &[scale(b[0])]);
                    }
                }
            }
            let sink = |first: usize, _: usize, data: &[f32]| emit(i, first, data);
            #[cfg(target_arch = "aarch64")]
            int8_gemm::gemm_blocked(
                x,
                w,
                0..x.groups(),
                0..w.groups(),
                2,
                Order::WeightFirst,
                scratch,
                sink,
            );
            #[cfg(not(target_arch = "aarch64"))]
            {
                scratch.resize(x.groups() * 8 * PANEL, 0.);
                int8_gemm::gemm_ref(
                    x,
                    w,
                    0..x.groups(),
                    0..w.groups(),
                    scratch,
                    PANEL,
                    Order::WeightFirst,
                    false,
                );
                let mut sink = sink;
                sink(0, x.n(), scratch);
            }
        }
    });
}

// Split every lane at identical boundaries. Tasks own disjoint destination
// slices, so neither phase needs locks or a parallel iterator inside a job.
fn chunks(rows: &mut crate::Batch, width: usize) -> impl Iterator<Item = [&mut [f32]; GROUP]> {
    let len = rows[0].len();
    lane_chunks(rows.iter_mut().map(Vec::as_mut_slice), len, width)
}

fn lane_chunks<'a, T: 'a, const N: usize>(
    mut rows: impl Iterator<Item = &'a mut [T]>,
    len: usize,
    width: usize,
) -> impl Iterator<Item = [&'a mut [T]; N]> {
    let count = len.div_ceil(width);
    let mut lanes: [_; N] = std::array::from_fn(|_| rows.next().map(|r| r.chunks_mut(width)));
    (0..count).map(move |_| {
        std::array::from_fn(|i| {
            lanes[i]
                .as_mut()
                .and_then(Iterator::next)
                .unwrap_or_default()
        })
    })
}

#[cfg(nemo_block_asm)]
unsafe extern "C" {
    fn nemo_mxfp4_up2(w: *const u8, x: *const *const f32, blocks: usize, y: *mut f32);
    fn nemo_mxfp4_up3(w: *const u8, x: *const *const f32, blocks: usize, y: *mut f32);
    fn nemo_mxfp4_up4(w: *const u8, x: *const *const f32, blocks: usize, y: *mut f32);
    fn nemo_mxfp4_up5(w: *const u8, x: *const *const f32, blocks: usize, y: *mut f32);
    fn nemo_mxfp4_up6(w: *const u8, x: *const *const f32, blocks: usize, y: *mut f32);
    fn nemo_mxfp4_up7(w: *const u8, x: *const *const f32, blocks: usize, y: *mut f32);
    fn nemo_mxfp4_up8(w: *const u8, x: *const *const f32, blocks: usize, y: *mut f32);
    fn nemo_mxfp4_up2_4r(w: *const u8, x: *const *const f32, blocks: usize, y: *mut f32) -> u32;
    fn nemo_mxfp4_up3_2r(w: *const u8, x: *const *const f32, blocks: usize, y: *mut f32) -> u32;
    fn nemo_mxfp4_up4_2r(w: *const u8, x: *const *const f32, blocks: usize, y: *mut f32) -> u32;
}

#[cfg(nemo_block_asm)]
fn shared_asm(row: &[u8], inputs: &[&Input<'_>], sums: &mut [f32; 8]) -> bool {
    let blocks = row.len() / 17;
    if !(2..=8).contains(&inputs.len())
        || blocks == 0
        || inputs.iter().any(|v| v.x.len() / 32 < blocks)
    {
        return false;
    }
    let mut ptrs = [std::ptr::null(); 8];
    for (p, v) in ptrs.iter_mut().zip(inputs) {
        *p = v.x.as_ptr();
    }
    // SAFETY: all input pointers cover 32 floats per complete 17-byte block.
    // Each kernel writes exactly inputs.len() sums and leaves the rest untouched.
    unsafe {
        match inputs.len() {
            2 => nemo_mxfp4_up2(row.as_ptr(), ptrs.as_ptr(), blocks, sums.as_mut_ptr()),
            3 => nemo_mxfp4_up3(row.as_ptr(), ptrs.as_ptr(), blocks, sums.as_mut_ptr()),
            4 => nemo_mxfp4_up4(row.as_ptr(), ptrs.as_ptr(), blocks, sums.as_mut_ptr()),
            5 => nemo_mxfp4_up5(row.as_ptr(), ptrs.as_ptr(), blocks, sums.as_mut_ptr()),
            6 => nemo_mxfp4_up6(row.as_ptr(), ptrs.as_ptr(), blocks, sums.as_mut_ptr()),
            7 => nemo_mxfp4_up7(row.as_ptr(), ptrs.as_ptr(), blocks, sums.as_mut_ptr()),
            8 => nemo_mxfp4_up8(row.as_ptr(), ptrs.as_ptr(), blocks, sums.as_mut_ptr()),
            _ => unreachable!(),
        }
    }
    true
}

#[cfg(nemo_block_asm)]
fn up_rows_shared_asm(
    up: &[u8],
    stride: usize,
    inputs: &[&Input<'_>],
    a: &mut [&mut [f32]],
) -> bool {
    let n = inputs.len();
    if !(2..=4).contains(&n) || stride == 0 || !stride.is_multiple_of(17) || a.len() < n {
        return false;
    }
    let blocks = stride / 17;
    let rows = up.len() / stride;
    if rows == 0
        || inputs.iter().any(|v| v.x.len() / 32 < blocks)
        || a[..n].iter().any(|l| l.len() < rows)
    {
        return false;
    }
    let mut ptrs = [std::ptr::null(); 4];
    for (p, v) in ptrs.iter_mut().zip(inputs) {
        *p = v.x.as_ptr();
    }
    let row_fallback = |w: &[u8], row_idx: usize, a: &mut [&mut [f32]]| {
        let mut sums = [0.; 8];
        if !shared_asm(w, inputs, &mut sums) {
            neon::shared_row(w, inputs, &mut sums);
        }
        for (lane, &v) in a[..n].iter_mut().zip(&sums[..n]) {
            lane[row_idx] = squared_relu(v);
        }
    };
    let mut i = 0;
    if n == 2 {
        while i + 4 <= rows {
            let w = &up[i * stride..][..4 * stride];
            let mut sums = [0.; 8];
            // SAFETY: four full rows, 32 floats per complete 17-byte block, 8 output floats.
            if unsafe { nemo_mxfp4_up2_4r(w.as_ptr(), ptrs.as_ptr(), blocks, sums.as_mut_ptr()) }
                != 0
            {
                let (l0, rest) = a.split_at_mut(1);
                l0[0][i..][..4].copy_from_slice(&[
                    squared_relu(sums[0]),
                    squared_relu(sums[1]),
                    squared_relu(sums[2]),
                    squared_relu(sums[3]),
                ]);
                rest[0][i..][..4].copy_from_slice(&[
                    squared_relu(sums[4]),
                    squared_relu(sums[5]),
                    squared_relu(sums[6]),
                    squared_relu(sums[7]),
                ]);
            } else {
                for r in 0..4 {
                    row_fallback(&w[r * stride..][..stride], i + r, a);
                }
            }
            i += 4;
        }
    } else if n == 3 {
        while i + 2 <= rows {
            let w = &up[i * stride..][..2 * stride];
            let mut sums = [0.; 8];
            // SAFETY: two full rows, 32 floats per complete 17-byte block, writes [0..3] and [4..7].
            if unsafe { nemo_mxfp4_up3_2r(w.as_ptr(), ptrs.as_ptr(), blocks, sums.as_mut_ptr()) }
                != 0
            {
                for (l, lane) in a[..3].iter_mut().enumerate() {
                    lane[i] = squared_relu(sums[l]);
                    lane[i + 1] = squared_relu(sums[4 + l]);
                }
            } else {
                for r in 0..2 {
                    row_fallback(&w[r * stride..][..stride], i + r, a);
                }
            }
            i += 2;
        }
    } else {
        while i + 2 <= rows {
            let w = &up[i * stride..][..2 * stride];
            let mut sums = [0.; 8];
            // SAFETY: two full rows, 32 floats per complete 17-byte block, writes 8 floats.
            if unsafe { nemo_mxfp4_up4_2r(w.as_ptr(), ptrs.as_ptr(), blocks, sums.as_mut_ptr()) }
                != 0
            {
                for (l, lane) in a[..4].iter_mut().enumerate() {
                    lane[i] = squared_relu(sums[l]);
                    lane[i + 1] = squared_relu(sums[4 + l]);
                }
            } else {
                for r in 0..2 {
                    row_fallback(&w[r * stride..][..stride], i + r, a);
                }
            }
            i += 2;
        }
    }
    while i < rows {
        row_fallback(&up[i * stride..][..stride], i, a);
        i += 1;
    }
    true
}

#[cfg(nemo_block_asm)]
unsafe extern "C" {
    fn nemo_mx_up1(w: *const u8, x: *const f32, stride: usize, y: *mut f32) -> u32;
}

pub(crate) fn up_rows(up: &[u8], stride: usize, inputs: &[&Input<'_>], a: &mut [&mut [f32]]) {
    #[cfg(target_arch = "aarch64")]
    let dotprod = std::arch::is_aarch64_feature_detected!("dotprod");
    if let [x] = inputs {
        #[cfg(nemo_block_asm)]
        if x.blocks.is_empty()
            && x.x.len().is_multiple_of(32)
            && stride != 0
            && stride.is_multiple_of(17)
            && x.x.len() / 32 == stride / 17
            && !a[0].is_empty()
            && a[0].len().is_multiple_of(4)
            && a[0].len() <= up.len() / stride
        {
            for (w, dst) in up
                .chunks_exact(4 * stride)
                .zip(a[0].as_chunks_mut::<4>().0.iter_mut())
            {
                let mut sums = [0.; 4];
                // SAFETY: four full rows, 32 floats per block, four sums.
                if unsafe { nemo_mx_up1(w.as_ptr(), x.x.as_ptr(), stride, sums.as_mut_ptr()) } == 0
                {
                    let rows = std::array::from_fn(|k| &w[k * stride..][..stride]);
                    sums = neon::four_float(rows, x.x);
                }
                dst.copy_from_slice(&sums.map(squared_relu));
            }
            return;
        }
        a[0].chunks_mut(4).enumerate().for_each(|(i, dst)| {
            let rows: [&[u8]; 4] = std::array::from_fn(|k| &up[(4 * i + k) * stride..][..stride]);
            let sums = if x.blocks.is_empty() {
                #[cfg(target_arch = "aarch64")]
                {
                    neon::four_float(rows, x.x)
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    let mut acc = [[0.; 4]; 4];
                    for (j, &v) in x.x.iter().enumerate() {
                        for (sum, row) in acc.iter_mut().zip(rows) {
                            let b = &row[j / 32 * 17..];
                            sum[j % 4] += dequant(b[0], nibble(b, j % 32)) * v;
                        }
                    }
                    acc.map(|[a, b, c, d]| (a + b) + (c + d))
                }
            } else {
                #[cfg(target_arch = "aarch64")]
                if dotprod {
                    // SAFETY: runtime feature check and complete MX and activation blocks.
                    let sums = unsafe { neon::batch_dot::<1>(rows, inputs)[0] };
                    dst.copy_from_slice(&sums.map(squared_relu));
                    return;
                }
                let mut sums = [0.; 4];
                for (j, v) in x.blocks.iter().enumerate() {
                    for (sum, row) in sums.iter_mut().zip(rows) {
                        let b = &row.as_chunks::<17>().0[j];
                        *sum += (integer_ref(b, &v.values) as f32 * scale(b[0])) * v.scale;
                    }
                }
                sums
            };
            dst.copy_from_slice(&sums.map(squared_relu));
        });
    } else if !inputs[0].blocks.is_empty() {
        let sums = up.chunks_exact(4 * stride).map(|tile| {
            let rows: [&[u8]; 4] = std::array::from_fn(|i| &tile[i * stride..][..stride]);
            #[cfg(target_arch = "aarch64")]
            if dotprod {
                // SAFETY: runtime dotprod check, four complete rows and at most eight lanes.
                return unsafe { neon::batch_dot::<8>(rows, inputs) };
            }
            let mut sums = [[0.; 4]; 8];
            for (i, row) in rows.into_iter().enumerate() {
                let mut col = [0.; 8];
                batch_scalar(row, inputs, &mut col);
                for (dst, v) in sums.iter_mut().zip(col) {
                    dst[i] = v
                }
            }
            sums
        });
        for (i, tile) in sums.enumerate() {
            for (lane, v) in a.iter_mut().zip(tile) {
                lane[i * 4..][..4].copy_from_slice(&v.map(squared_relu))
            }
        }
    } else {
        #[cfg(nemo_block_asm)]
        if up_rows_shared_asm(up, stride, inputs, a) {
            return;
        }
        let sums = up.chunks_exact(stride).map(|row| {
            let mut sums = [0.; 8];
            {
                #[cfg(target_arch = "aarch64")]
                {
                    #[cfg(nemo_block_asm)]
                    let done = shared_asm(row, inputs, &mut sums);
                    #[cfg(not(nemo_block_asm))]
                    let done = false;
                    if !done {
                        neon::shared_row(row, inputs, &mut sums);
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                for (dst, v) in sums.iter_mut().zip(inputs) {
                    *dst = scalar(row, v.x)
                }
            }
            for v in &mut sums[..inputs.len()] {
                *v = squared_relu(*v);
            }
            sums
        });
        for (i, row) in sums.enumerate() {
            for (lane, v) in a.iter_mut().zip(row) {
                lane[i] = v;
            }
        }
    }
}

// Decode has at most eight tokens and ten routes per token. Process 35
// activations at a time so even dense activations fit the 2 MiB budget.
const WAVE: usize = 35;
const ROUTES: usize = 80;
#[derive(Default)]
pub(crate) struct DecodeScratch {
    hidden: Vec<f32>,
    active: Vec<(Vec<f32>, Vec<u32>)>,
    blocks: [Vec<crate::q8::Block>; 8],
    output: Vec<f32>,
    slots: Vec<usize>,
    pub sum: crate::Batch,
    spare: crate::Batch,
    pub routes: (Vec<usize>, crate::Row),
    pub router: (crate::Row, Vec<usize>),
    pub order: Vec<usize>,
}

impl DecodeScratch {
    pub fn new(s: crate::Shape) -> Self {
        assert!(
            s.hidden <= crate::NANO.hidden && s.latent <= crate::NANO.latent && s.experts <= 512
        );
        Self {
            hidden: vec![0.; WAVE * s.hidden],
            active: (0..WAVE)
                .map(|_| (vec![0.; s.hidden], vec![0; s.hidden / 32]))
                .collect(),
            blocks: std::array::from_fn(|_| Vec::with_capacity(s.latent / 32)),
            output: vec![0.; ROUTES * s.latent],
            slots: vec![0; ROUTES],
            sum: vec![vec![0.; s.latent]; 8],
            spare: Vec::with_capacity(8),
            routes: (Vec::with_capacity(ROUTES), Vec::with_capacity(ROUTES)),
            router: (
                Vec::with_capacity(8 * s.experts),
                Vec::with_capacity(s.experts),
            ),
            order: Vec::with_capacity(320),
        }
    }

    // STQ can reuse the router and rank reduction buffers beyond M8.
    // The MXFP4 projection panels themselves stay at their original width.
    pub(crate) fn reserve_stq(&mut self, s: crate::Shape) {
        let rows = crate::MAX_VERIFY_ROWS + 1;
        self.routes.0.reserve(rows * 10);
        self.routes.1.reserve(rows * 10);
        self.router.0.reserve(rows * s.experts);
        self.spare.reserve(rows);
        self.sum.resize_with(rows, || vec![0.; s.latent]);
    }

    pub fn reset_sum(&mut self, n: usize) {
        while self.sum.len() > n {
            self.spare.push(self.sum.pop().unwrap());
        }
        while self.sum.len() < n {
            self.sum.push(self.spare.pop().unwrap());
        }
        for row in &mut self.sum {
            row.fill(0.);
        }
    }
    pub fn accumulate(&mut self, token: usize, rank: usize, weight: f32) {
        let width = self.sum[token].len();
        let offset = self.slots[rank] * width;
        for (a, &v) in self.sum[token]
            .iter_mut()
            .zip(&self.output[offset..][..width])
        {
            *a += v * weight;
        }
    }

    #[cfg(test)]
    pub fn row(&self, rank: usize) -> &[f32] {
        let width = self.output.len() / ROUTES;
        &self.output[self.slots[rank] * width..][..width]
    }

    // The second (cold) pass appends after the resident rows. Original
    // rank is always used for the final weighted reduction.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &mut self,
        cache: &crate::cache::Cache,
        b: usize,
        ids: &[usize],
        latent: &[crate::Row],
        compact: bool,
        mask: u128,
        base: usize,
        stats: &mut crate::stats::Stats,
    ) {
        let start = std::time::Instant::now();
        let mut order = [0; ROUTES];
        let len = scatter(ids, |i| mask & (1 << i) != 0, &mut order);
        if len == 0 {
            return;
        }
        let s = cache.shape();
        let inputs: [Input; 8] = std::array::from_fn(|i| {
            let x = latent.get(i).map_or(&[][..], Vec::as_slice);
            let mut blocks = std::mem::take(&mut self.blocks[i]);
            blocks.clear();
            if compact {
                blocks.extend(x.as_chunks::<32>().0.iter().map(crate::q8::Block::quant));
            }
            Input { x, blocks }
        });
        stats.activations += (len * s.hidden) as u64;
        for (i, &rank) in order[..len].iter().enumerate() {
            self.slots[rank] = base + i;
        }
        let stride = s.latent / 32 * 17;
        let prune = sigma::enabled(cache.sigma, b, latent.len(), stats);
        let rem: [f64; 8] = if prune {
            std::array::from_fn(|i| sigma::tail(&inputs[i]))
        } else {
            [0.; 8]
        };
        for (wave, ranks) in order[..len].chunks(WAVE).enumerate() {
            let begin = std::time::Instant::now();
            let n = ranks.len();
            let weights: [_; WAVE] = std::array::from_fn(|i| {
                ranks
                    .get(i)
                    .map(|&r| cache.weights(b, ids[r]))
                    .unwrap_or_default()
            });
            let hidden = &mut self.hidden[..n * s.hidden];
            // Lay repeated experts out tile-first so a worker loads the
            // weight tile once for up to eight inputs. The usual single
            // token uses contiguous rows with independent work per expert.
            let shared = !prune && ranks.windows(2).any(|r| ids[r[0]] == ids[r[1]]);
            if prune {
                let mut counts = [sigma::Counts::default(); WAVE];
                hidden
                    .par_chunks_mut(s.hidden)
                    .zip(counts[..n].par_iter_mut())
                    .enumerate()
                    .for_each(|(i, (out, c))| {
                        let rank = ranks[i];
                        let token = rank / 10;
                        *c = sigma::run(
                            weights[i].0,
                            cache.tail_norms(b, ids[rank]),
                            &inputs[token],
                            rem[token],
                            cache.sigma,
                            out,
                        )
                    });
                for c in &counts[..n] {
                    c.record(stats, s.hidden)
                }
            } else if shared {
                crate::dispatch::chunks(hidden, n * 32, 1, |i, dst| {
                    let mut rows = dst.as_chunks_mut::<32>().0.iter_mut();
                    let mut first = 0;
                    for group in ranks
                        .chunk_by(|&a, &b| ids[a] == ids[b])
                        .flat_map(|g| g.chunks(8))
                    {
                        let up = &weights[first].0[i * 32 * stride..][..32 * stride];
                        let x: [_; 8] = std::array::from_fn(|j| {
                            &inputs[group.get(j).copied().unwrap_or(0) / 10]
                        });
                        let mut y: [&mut [f32]; 8] = std::array::from_fn(|j| {
                            if j < group.len() {
                                rows.next().unwrap().as_mut_slice()
                            } else {
                                &mut []
                            }
                        });
                        up_rows(up, stride, &x[..group.len()], &mut y[..group.len()]);
                        first += group.len();
                    }
                });
            } else {
                let tile = if s.hidden.is_multiple_of(ROWS) {
                    ROWS
                } else {
                    32
                };
                crate::dispatch::chunks(hidden, tile, 1, |i, dst| {
                    let lane = i * tile / s.hidden;
                    let offset = i * tile % s.hidden;
                    let up = &weights[lane].0[offset * stride..][..tile * stride];
                    up_rows(up, stride, &[&inputs[ranks[lane] / 10]], &mut [dst]);
                });
            }
            stats.expert_decode_ns += begin.elapsed().as_nanos();
            let begin = std::time::Instant::now();
            let active = &mut self.active[..n];
            crate::dispatch::chunks(active, 1, 1, |i, slot| {
                // Repeated experts produce interleaved tiles. Gather only
                // those lanes so W2 can read contiguous rows and masks.
                let (row, masks) = &mut slot[0];
                for (tile, mask) in masks.iter_mut().enumerate() {
                    let offset = if shared {
                        (tile * n + i) * 32
                    } else {
                        i * s.hidden + tile * 32
                    };
                    let values = &hidden[offset..][..32];
                    if shared {
                        row[tile * 32..][..32].copy_from_slice(values);
                    }
                    *mask = activity(values);
                }
            });
            stats.zeros += active
                .iter()
                .flat_map(|(_, masks)| masks)
                .map(|m| u64::from(m.count_zeros()))
                .sum::<u64>();
            let out = &mut self.output[(base + wave * WAVE) * s.latent..][..n * s.latent];
            let width = strip_width(n);
            let width = if s.latent.is_multiple_of(width) {
                width
            } else {
                32
            };
            crate::dispatch::chunks(out, width, 1, |i, dst| {
                let lane = i * width / s.latent;
                let (scales, codes) = weights[lane].1.split_at(s.hidden * s.latent / 32);
                strip(
                    s.latent,
                    scales,
                    codes,
                    if shared {
                        &active[lane].0
                    } else {
                        &hidden[lane * s.hidden..][..s.hidden]
                    },
                    &active[lane].1,
                    i * width % s.latent,
                    dst,
                );
            });
            stats.expert_act_ns += begin.elapsed().as_nanos();
        }
        for (slot, input) in self.blocks.iter_mut().zip(inputs) {
            *slot = input.blocks;
        }
        stats.expert += start.elapsed();
    }
}

// Stable scatter by expert, then ascending token/rank. Prefixes fit u16
// for both the resident window and the 32-token streaming window.
pub(crate) fn scatter(
    ids: &[usize],
    include: impl Fn(usize) -> bool,
    order: &mut [usize],
) -> usize {
    // A full single-token route fits in ten lanes. Count smaller keys
    // directly to avoid clearing 512 buckets. Low bits break ties by
    // rank, so repeated IDs have exactly the same order as the scatter.
    if ids.len() == 10 && (0..10).all(&include) {
        let keys: [u16; 10] = std::array::from_fn(|i| {
            assert!(ids[i] < 512);
            (ids[i] as u16) << 4 | i as u16
        });
        let mut slots = [0u16; 10];
        for key in keys {
            for i in 0..10 {
                slots[i] += u16::from(keys[i] > key);
            }
        }
        for (i, slot) in slots.into_iter().enumerate() {
            order[usize::from(slot)] = i;
        }
        return 10;
    }
    scatter_into(ids, include, order, &mut [0; 512])
}

// After the scatter each cursor is the exclusive end of its bucket.
pub(crate) fn stream_order(
    ids: &[usize],
    owned: std::ops::Range<usize>,
    order: &mut [usize],
    ends: &mut [u16; 512],
) {
    scatter_into(ids, |i| owned.contains(&ids[i]), order, ends);
}

fn scatter_into(
    ids: &[usize],
    include: impl Fn(usize) -> bool,
    order: &mut [usize],
    next: &mut [u16; 512],
) -> usize {
    assert!(ids.len() <= u16::MAX as usize);
    next.fill(0);
    for (i, &id) in ids.iter().enumerate() {
        if include(i) {
            next[id] += 1;
        }
    }
    let mut end = 0;
    for count in next.iter_mut() {
        let n = *count;
        *count = end;
        end += n;
    }
    for (i, &id) in ids.iter().enumerate() {
        if include(i) {
            order[next[id] as usize] = i;
            next[id] += 1;
        }
    }
    end as usize
}
struct Hidden<'a> {
    values: crate::Batch,
    masks: &'a mut [u32],
    lanes: Vec<u16>,
    packed: Option<Packed>,
}

#[cfg(nemo_block_asm)]
#[repr(C)]
struct DownGroupArgs {
    scales: *const u8,
    codes: *const u8,
    masks: *const u32,
    lanes: *const u16,
    blocks: usize,
    outputs: usize,
    a_ptrs: *const *const f32,
    dst_ptrs: *const *mut f32,
    n: usize,
}

#[cfg(nemo_block_asm)]
unsafe extern "C" {
    fn nemo_mx_down_group1(args: *const DownGroupArgs) -> u32;
    fn nemo_mx_down_group2(args: *const DownGroupArgs) -> u32;
    fn nemo_mx_down_group3(args: *const DownGroupArgs) -> u32;
    fn nemo_mx_down_group4(args: *const DownGroupArgs) -> u32;
}

fn grouped_strip(
    latent: usize,
    scales: &[u8],
    codes: &[u8],
    hidden: &Hidden<'_>,
    tile_start: usize,
    rows: &mut [&mut [f32]],
) {
    let tiles = rows[0].len() / 32;
    #[cfg(nemo_block_asm)]
    {
        let n = hidden.values.len();
        let blocks = hidden.masks.len();
        if (1..=GROUP).contains(&n)
            && rows.len() == n
            && tiles != 0
            && latent.is_multiple_of(32)
            && tile_start + tiles <= latent / 32
            && hidden.lanes.len() >= blocks * 32
            && hidden.values.iter().all(|v| v.len() >= blocks * 32)
            && rows
                .iter()
                .all(|r| r.len() >= tiles * 32 && r.len().is_multiple_of(32))
            && scales.len() >= blocks * latent
            && codes.len() >= blocks * 32 * (latent / 2)
        {
            let mut a_ptrs = [std::ptr::null(); GROUP];
            for (p, v) in a_ptrs.iter_mut().zip(&hidden.values) {
                *p = v.as_ptr();
            }
            let mut done = 0;
            while done < tiles {
                let ntiles = (tiles - done).min(4);
                let t = tile_start + done;
                let mut dst_ptrs = [std::ptr::null_mut(); GROUP];
                for (p, row) in dst_ptrs.iter_mut().zip(rows.iter_mut()) {
                    *p = row[done * 32..][..ntiles * 32].as_mut_ptr();
                }
                let args = DownGroupArgs {
                    scales: scales[t * 32..].as_ptr(),
                    codes: codes[t * 16..].as_ptr(),
                    masks: hidden.masks.as_ptr(),
                    lanes: hidden.lanes.as_ptr(),
                    blocks,
                    outputs: latent,
                    a_ptrs: a_ptrs.as_ptr(),
                    dst_ptrs: dst_ptrs.as_ptr(),
                    n,
                };
                // SAFETY: all slices cover the checked bounds, dst_ptrs are mutually
                // disjoint output strips of ntiles * 32 floats, and the kernels do not
                // retain any pointer past return.
                let ok = unsafe {
                    match ntiles {
                        4 => nemo_mx_down_group4(&args),
                        3 => nemo_mx_down_group3(&args),
                        2 => nemo_mx_down_group2(&args),
                        1 => nemo_mx_down_group1(&args),
                        _ => unreachable!(),
                    }
                };
                if ok == 0 {
                    for dt in 0..ntiles {
                        grouped_tile(
                            latent,
                            scales,
                            codes,
                            hidden,
                            t + dt,
                            (done + dt) * 32,
                            rows,
                        );
                    }
                }
                done += ntiles;
            }
            return;
        }
    }
    for t in 0..tiles {
        grouped_tile(latent, scales, codes, hidden, tile_start + t, t * 32, rows);
    }
}

fn grouped_tile(
    latent: usize,
    scales: &[u8],
    codes: &[u8],
    hidden: &Hidden<'_>,
    tile: usize,
    offset: usize,
    rows: &mut [&mut [f32]],
) {
    #[cfg(target_arch = "aarch64")]
    let mut acc = [neon::zero_tile(); GROUP];
    #[cfg(not(target_arch = "aarch64"))]
    let mut acc = [[0.; 32]; GROUP];
    let Hidden {
        values: a,
        masks,
        lanes,
        ..
    } = hidden;
    for (b, &active) in masks.iter().enumerate() {
        if active == 0 {
            continue;
        }
        let sc = &scales.as_chunks::<32>().0[b * latent / 32 + tile];
        let factors = tile_factors(sc);
        let mut mask = active;
        while mask != 0 {
            let j = b * 32 + mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let code = &codes[j * latent / 2 + tile * 16..][..16];
            #[cfg(target_arch = "aarch64")]
            let weights = neon::scaled(code, &factors);
            #[cfg(not(target_arch = "aarch64"))]
            let weights: [f32; 32] = std::array::from_fn(|i| {
                let c = (code[i % 16] >> (4 * (i / 16))) & 15;
                LUT[c as usize] as f32 * factors[i]
            });
            // Only the token walk is sparse. The outer bit scan always
            // visits hidden columns in ascending order for every token.
            let mut live = lanes[j];
            while live != 0 {
                let l = live.trailing_zeros() as usize;
                live &= live - 1;
                let v = a[l][j];
                #[cfg(target_arch = "aarch64")]
                neon::add(&weights, v, &mut acc[l]);
                #[cfg(not(target_arch = "aarch64"))]
                for (dst, w) in acc[l].iter_mut().zip(weights) {
                    *dst += w * v;
                }
            }
        }
    }
    for (row, &y) in rows.iter_mut().zip(&acc) {
        let dst = &mut row[offset..][..32];
        #[cfg(target_arch = "aarch64")]
        neon::store_tile(y, dst);
        #[cfg(not(target_arch = "aarch64"))]
        dst.copy_from_slice(&y);
    }
}

pub(crate) struct Expert<'a> {
    pub up: &'a [u8],
    pub down: &'a [u8],
    pub inputs: Vec<&'a Input<'a>>,
}

const ROWS: usize = 256;
const SEG: usize = 256;
const COLS: usize = 32;

#[derive(Default)]
pub(crate) struct Wide {
    masks: Vec<u32>,
    cnt: Vec<u16>,
    idx: Vec<u8>,
    val: Vec<f32>,
}

impl Wide {
    fn reset(&mut self, chunks: usize, tokens: usize) {
        const { assert!(SEG == ROWS && SEG <= 256) };
        let lists = chunks * tokens;
        self.cnt.clear();
        self.cnt.resize(lists, 0);
        // Keep both Vec lengths at zero. Only the counted prefixes of
        // their spare capacity are initialized, even on first use.
        let size = lists * SEG;
        self.idx.reserve_exact(size);
        self.val.reserve_exact(size);
    }
}

struct Active<'a> {
    tokens: usize,
    cnt: &'a [u16],
    idx: &'a [std::mem::MaybeUninit<u8>],
    val: &'a [std::mem::MaybeUninit<f32>],
}

impl Active<'_> {
    #[inline(always)]
    fn list(&self, index: usize) -> (&[u8], &[f32]) {
        let start = index * SEG;
        let range = start..start + usize::from(self.cnt[index]);
        // SAFETY: evaluate_wide starts every count at zero and writes
        // both entries before advancing it. The parallel writers have
        // joined and these checked slices cover only that list's prefix.
        unsafe {
            (
                self.idx[range.clone()].assume_init_ref(),
                self.val[range].assume_init_ref(),
            )
        }
    }

    #[inline(always)]
    fn active<const SINGLE: bool>(&self, t: usize, mut visit: impl FnMut(usize, f32)) {
        // A segmented panel passes exactly one list per token. The
        // full-panel test oracle walks every segment in the same order.
        let segments = if SINGLE {
            1
        } else {
            self.cnt.len() / self.tokens
        };
        for p in 0..segments {
            let (indices, values) = self.list(p * self.tokens + t);
            for (&k, &v) in indices.iter().zip(values) {
                visit(p * SEG + k as usize, v);
            }
        }
    }
}

// A worker reuses one 32 KiB expansion across all segments and experts.
fn decode_tile<const SPARSE: bool>(
    s: crate::Shape,
    scales: &[u8],
    codes: &[u8],
    col: usize,
    first: usize,
    tile: &mut [f32],
    masks: Option<&[u32; SEG / 32]>,
) {
    for (i, block) in tile
        .as_chunks_mut::<{ 32 * COLS }>()
        .0
        .iter_mut()
        .enumerate()
    {
        let mut bits = if SPARSE {
            masks.map_or(u32::MAX, |m| m[i])
        } else {
            u32::MAX
        };
        if bits == 0 {
            continue;
        }
        let b = first / 32 + i;
        let factors = tile_factors(scales[b * s.latent + col..].first_chunk::<32>().unwrap());
        let decode = |k: usize, dst: &mut [f32; COLS]| {
            let pos = ((b * 32 + k) * s.latent + col) / 2;
            let code = &codes[pos..][..16];
            #[cfg(target_arch = "aarch64")]
            neon::store_tile(neon::scaled(code, &factors), dst);
            #[cfg(not(target_arch = "aarch64"))]
            for i in 0..COLS {
                let c = (code[i % 16] >> (4 * (i / 16))) & 15;
                dst[i] = LUT[c as usize] as f32 * factors[i];
            }
        };
        let rows = block.as_chunks_mut::<COLS>().0;
        if SPARSE && bits != u32::MAX {
            // Keep the original offsets. Reduction reads only active rows
            // and still visits each token's list in its original order.
            while bits != 0 {
                let k = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                decode(k, &mut rows[k]);
            }
        } else {
            for (k, dst) in rows.iter_mut().enumerate() {
                decode(k, dst);
            }
        }
    }
}

// Only form a union for lightly populated segments. The sum of
// list lengths bounds both the construction cost and the union size.
fn sparse_rows(ws: &Active<'_>) -> Vec<Option<[u32; SEG / 32]>> {
    ws.cnt
        .chunks_exact(ws.tokens)
        .enumerate()
        .map(|(p, counts)| {
            let total: usize = counts.iter().map(|&n| usize::from(n)).sum();
            if total == 0 || total > SEG / 2 {
                return None;
            }
            let mut masks = [0u32; SEG / 32];
            for t in 0..ws.tokens {
                for &index in ws.list(p * ws.tokens + t).0 {
                    masks[usize::from(index / 32)] |= 1 << (index % 32);
                }
            }
            Some(masks)
        })
        .collect()
}

fn wide_down<const SPARSE: bool>(
    jobs: &[Expert<'_>],
    s: crate::Shape,
    ws: &Active<'_>,
) -> Vec<crate::Batch> {
    thread_local! {
        static TILE: std::cell::RefCell<Vec<f32>> = std::cell::RefCell::new(vec![0.; SEG * COLS]);
    }
    let (scales, codes) = jobs[0].down.split_at(s.hidden * s.latent / 32);
    let mut outputs: Vec<_> = jobs
        .iter()
        .map(|job| vec![vec![0.; s.latent]; job.inputs.len()])
        .collect();
    let sparse = if SPARSE { sparse_rows(ws) } else { Vec::new() };
    let mut panels: Vec<Vec<&mut [f32]>> = (0..s.latent.div_ceil(COLS))
        .map(|_| Vec::with_capacity(ws.tokens))
        .collect();
    for row in outputs.iter_mut().flatten() {
        for (panel, dst) in panels.iter_mut().zip(row.chunks_mut(COLS)) {
            panel.push(dst);
        }
    }
    panels
        .into_par_iter()
        .enumerate()
        .for_each(|(i, mut rows)| {
            // Leaf task: never enter Rayon while this worker's tile is borrowed.
            TILE.with_borrow_mut(|tile| {
                // Each task owns its output columns for the entire reduction.
                // SEG matches W1's sparse lists, whose indices are segment-local.
                for (p, cnt) in ws.cnt.chunks_exact(ws.tokens).enumerate() {
                    if cnt.iter().all(|&n| n == 0) {
                        continue;
                    }
                    let first = p * SEG;
                    let start = first * ws.tokens;
                    let segment = Active {
                        tokens: ws.tokens,
                        cnt,
                        idx: &ws.idx[start..],
                        val: &ws.val[start..],
                    };
                    let tile = &mut tile[..SEG.min(s.hidden - first) * COLS];
                    let masks = if SPARSE { sparse[p].as_ref() } else { None };
                    decode_tile::<SPARSE>(s, scales, codes, i * COLS, first, tile, masks);
                    for (t, dst) in rows.iter_mut().enumerate() {
                        if cnt[t] == 0 {
                            continue;
                        }
                        #[cfg(target_arch = "aarch64")]
                        neon::token::<8, true>(&segment, t, tile, dst);
                        #[cfg(not(target_arch = "aarch64"))]
                        segment.active::<true>(t, |j, v| {
                            for (y, &w) in dst.iter_mut().zip(&tile[j * COLS..][..COLS]) {
                                *y += w * v;
                            }
                        });
                    }
                }
            });
        });
    outputs
}

pub(crate) fn evaluate(
    ws: &mut Wide,
    jobs: &[Expert<'_>],
    s: crate::Shape,
    timing: &mut crate::stats::Stats,
) -> (Vec<crate::Batch>, usize) {
    let start = std::time::Instant::now();

    #[cfg(target_arch = "aarch64")]
    let native = std::arch::is_aarch64_feature_detected!("i8mm");
    #[cfg(not(target_arch = "aarch64"))]
    let native = cfg!(test);
    // A streamed expert owns all groups, including any short tail.
    // Decode jobs may refer to different weights and stay independent.
    let together = native
        && jobs.len() > 1
        && jobs[0].inputs.len() == GROUP
        && !jobs[0].inputs[0].blocks.is_empty()
        && jobs
            .iter()
            .all(|job| std::ptr::eq(job.up, jobs[0].up) && std::ptr::eq(job.down, jobs[0].down));
    if together {
        return evaluate_wide(jobs, s, timing, start, ws);
    }
    evaluate_grouped(jobs, s, timing, start, native, &mut ws.masks)
}

fn evaluate_wide(
    jobs: &[Expert<'_>],
    s: crate::Shape,
    timing: &mut crate::stats::Stats,
    start: std::time::Instant,
    ws: &mut Wide,
) -> (Vec<crate::Batch>, usize) {
    let stride = s.latent / 32 * 17;

    let inputs: Vec<_> = jobs
        .iter()
        .flat_map(|job| job.inputs.iter().copied())
        .collect();
    let packed = pack_inputs(&inputs);
    let n = inputs.len();
    ws.reset(s.hidden.div_ceil(SEG), n);
    let size = ws.cnt.len() * SEG;
    let indices = &mut ws.idx.spare_capacity_mut()[..size];
    let values = &mut ws.val.spare_capacity_mut()[..size];
    // One writer per hidden segment. Panels arrive in ascending order,
    // so the lists preserve the exact single-row reduction order.
    (
        ws.cnt.par_chunks_mut(n),
        indices.par_chunks_mut(n * SEG),
        values.par_chunks_mut(n * SEG),
        jobs[0].up.par_chunks(ROWS * stride),
    )
        .into_par_iter()
        .for_each(|(cnt, idx, val, up)| {
            wide_up(up, stride, &packed, |i, first, data| {
                for (t, (count, row)) in cnt[first..]
                    .iter_mut()
                    .zip(data.as_chunks::<32>().0)
                    .enumerate()
                {
                    let base = (first + t) * SEG;
                    let mut c = *count as usize;
                    for (k, &x) in row.iter().enumerate() {
                        // NaNs must go through the same tanh/max as dense_up.
                        if x <= 0. {
                            continue;
                        }
                        let a = squared_relu(x);
                        idx[base + c].write((i * 32 + k) as u8);
                        val[base + c].write(a);
                        c += usize::from(a != 0.);
                    }
                    *count = c as u16;
                }
            });
        });
    let entries = ws.cnt.iter().map(|&c| c as usize).sum::<usize>();
    let zeros = n * s.hidden - entries;
    timing.expert_decode_ns += start.elapsed().as_nanos();
    let start = std::time::Instant::now();
    let active = Active {
        tokens: n,
        cnt: &ws.cnt,
        idx: indices,
        val: values,
    };
    // Dense routes bypass mask construction and all per-panel checks.
    let outputs = if entries <= s.hidden / 2 {
        wide_down::<true>(jobs, s, &active)
    } else {
        wide_down::<false>(jobs, s, &active)
    };
    timing.expert_act_ns += start.elapsed().as_nanos();
    (outputs, zeros)
}

fn evaluate_grouped(
    jobs: &[Expert<'_>],
    s: crate::Shape,
    timing: &mut crate::stats::Stats,
    start: std::time::Instant,
    native: bool,
    scratch: &mut Vec<u32>,
) -> (Vec<crate::Batch>, usize) {
    const TILES: usize = 3;
    let stride = s.latent / 32 * 17;
    // Decode needs one mask per lane. Larger groups use a single union.
    let mask_len = |n| (if n <= DECODE_LANES { n } else { 1 }) * (s.hidden / 32);
    scratch.clear();
    scratch.resize(jobs.iter().map(|job| mask_len(job.inputs.len())).sum(), 0);
    let mut remaining = scratch.as_mut_slice();
    let mut hidden: Vec<_> = jobs
        .iter()
        .map(|job| {
            assert!((1..=GROUP).contains(&job.inputs.len()));
            let n = job.inputs.len();
            Hidden {
                values: vec![vec![0.; s.hidden]; n],
                masks: remaining.split_off_mut(..mask_len(n)).unwrap(),
                lanes: vec![0u16; if n > DECODE_LANES { s.hidden } else { 0 }],
                // At least one full 8-token tile. Keep short and float groups
                // on the decode kernels, with SDOT where supported.
                packed: (native && n >= 8 && !job.inputs[0].blocks.is_empty())
                    .then(|| pack_inputs(&job.inputs)),
            }
        })
        .collect();
    let mut tasks = Vec::with_capacity(jobs.len() * s.hidden.div_ceil(ROWS));
    for (
        slot,
        Hidden {
            values: a,
            masks,
            lanes,
            packed,
            ..
        },
    ) in hidden.iter_mut().enumerate()
    {
        let packed = packed.as_ref();
        let mut live = lanes.chunks_mut(ROWS);
        let blocks = s.hidden / 32;
        let mask_rows = lane_chunks::<_, DECODE_LANES>(masks.chunks_mut(blocks), blocks, ROWS / 32);
        for (i, (rows, mask)) in chunks(a, ROWS).zip(mask_rows).enumerate() {
            tasks.push((slot, i, rows, mask, live.next().unwrap_or_default(), packed));
        }
    }
    // Capture decode masks while W1 rows are hot. Larger groups also
    // need the union and the set of live lanes for each neuron.
    let zeros: usize = tasks
        .into_par_iter()
        .map(|(slot, i, mut rows, masks, lanes, packed)| {
            let job = &jobs[slot];
            let a = &mut rows[..job.inputs.len()];
            let up = &job.up[i * ROWS * stride..][..a[0].len() * stride];
            if let Some(x) = packed {
                dense_up(up, stride, x, a);
            } else {
                for (inputs, dst) in job.inputs.chunks(8).zip(a.chunks_mut(8)) {
                    up_rows(up, stride, inputs, dst);
                }
            }
            let mut zeros = 0;
            for (l, lane) in a.iter().enumerate() {
                let dst = if lanes.is_empty() { l } else { 0 };
                for (b, (active, values)) in masks[dst]
                    .iter_mut()
                    .zip(lane.as_chunks::<32>().0)
                    .enumerate()
                {
                    let mut mask = activity(values);
                    zeros += mask.count_zeros() as usize;
                    *active |= mask;
                    if !lanes.is_empty() {
                        while mask != 0 {
                            lanes[b * 32 + mask.trailing_zeros() as usize] |= 1 << l;
                            mask &= mask - 1;
                        }
                    }
                }
            }
            zeros
        })
        .sum();

    timing.expert_decode_ns += start.elapsed().as_nanos();
    let start = std::time::Instant::now();
    let mut outputs: Vec<_> = jobs
        .iter()
        .map(|job| vec![vec![0.; s.latent]; job.inputs.len()])
        .collect();
    let mut tasks = Vec::with_capacity(jobs.len() * s.latent.div_ceil(TILES * 32));
    for (slot, out) in outputs.iter_mut().enumerate() {
        let width = if out.len() <= DECODE_LANES {
            strip_width(jobs.len())
        } else {
            TILES * 32
        };
        for (i, rows) in chunks(out, width).enumerate() {
            tasks.push((slot, i * width, rows));
        }
    }
    tasks.into_par_iter().for_each(|(slot, offset, mut rows)| {
        let h = &hidden[slot];
        let (scales, codes) = jobs[slot].down.split_at(s.hidden * s.latent / 32);
        if h.values.len() <= DECODE_LANES {
            strip_rows(
                s.latent, scales, codes, &h.values, h.masks, offset, &mut rows,
            );
        } else {
            grouped_strip(
                s.latent,
                scales,
                codes,
                h,
                offset / 32,
                &mut rows[..h.values.len()],
            );
        }
    });
    timing.expert_act_ns += start.elapsed().as_nanos();
    (outputs, zeros)
}

#[cfg(test)]
pub(crate) fn expert(
    up: &[u8],
    down: &[u8],
    inputs: &[&Input<'_>],
    s: crate::Shape,
) -> (crate::Batch, usize) {
    timed_expert(up, down, inputs, s, &mut Default::default())
}

#[cfg(test)]
fn timed_expert(
    up: &[u8],
    down: &[u8],
    inputs: &[&Input<'_>],
    s: crate::Shape,
    timing: &mut crate::stats::Stats,
) -> (crate::Batch, usize) {
    let jobs: Vec<_> = inputs
        .chunks(GROUP)
        .map(|lanes| Expert {
            up,
            down,
            inputs: lanes.to_vec(),
        })
        .collect();
    let (outputs, zeros) = evaluate(&mut Wide::default(), &jobs, s, timing);
    (outputs.into_iter().flatten().collect(), zeros)
}
fn batch_scalar(row: &[u8], inputs: &[&Input<'_>], sums: &mut [f32; 8]) {
    for (j, b) in row.as_chunks::<17>().0.iter().enumerate() {
        for (dst, x) in sums.iter_mut().zip(inputs) {
            let v = &x.blocks[j];
            *dst += (integer_ref(b, &v.values) as f32 * scale(b[0])) * v.scale;
        }
    }
}
#[cfg(test)]
// GGML order: exponent, then paired low/high nibbles 16 columns apart.
pub(crate) fn pack_row(x: &[f32], dst: &mut [u8]) -> crate::Result<()> {
    assert_eq!(x.len(), dst.len() / 17 * 32);
    for (v, b) in x
        .as_chunks::<32>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<17>().0)
    {
        if !v.iter().all(|a| a.is_finite()) {
            return Err("nonfinite MXFP4 projection".into());
        }
        let peak = v.iter().fold(0f32, |m, a| m.max(a.abs()));
        b[0] = ((peak.to_bits() >> 23) as u8).saturating_sub(2);
        let factor = scale(b[0]);
        let code = |a: f32| {
            let z = a.abs() / factor;
            // Nearest E2M1, ties to even, saturating at +/-6.
            let mag = if z <= 0.5 {
                0
            } else if z < 1.5 {
                1
            } else if z <= 2.5 {
                2
            } else if z < 3.5 {
                3
            } else if z <= 5. {
                4
            } else if z < 7. {
                5
            } else if z <= 10. {
                6
            } else {
                7
            };
            mag | (u8::from(a.is_sign_negative()) << 3)
        };
        for j in 0..16 {
            b[1 + j] = code(v[j]) | (code(v[j + 16]) << 4);
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) struct Rotated(Vec<Input<'static>>);
#[cfg(test)]
impl Rotated {
    pub fn new(x: &crate::Batch) -> Self {
        let mut scratch = Vec::new();
        Self(
            x.iter()
                .map(|row| {
                    scratch.clone_from(row);
                    crate::rotation::rotate(&mut scratch);
                    Input {
                        x: &[],
                        blocks: scratch
                            .as_chunks::<32>()
                            .0
                            .iter()
                            .map(crate::q8::Block::quant)
                            .collect(),
                    }
                })
                .collect(),
        )
    }
    pub fn apply(&self, w: &[u8], stride: usize) -> crate::Batch {
        let mut out = Vec::with_capacity(self.0.len());
        for chunk in self.0.chunks(8) {
            #[cfg(target_arch = "aarch64")]
            if let [x] = chunk {
                if std::arch::is_aarch64_feature_detected!("dotprod")
                    && (w.len() / stride).is_multiple_of(4)
                {
                    let mut y = vec![0.; w.len() / stride];
                    y.par_chunks_exact_mut(4)
                        .with_min_len(8)
                        .zip(w.par_chunks_exact(4 * stride))
                        .for_each(|(dst, tile)| {
                            let rows = std::array::from_fn(|i| &tile[i * stride..][..stride]);
                            // SAFETY: dotprod was checked and each row contains
                            // one complete MXFP4 block per activation block.
                            dst.copy_from_slice(&unsafe { neon::batch_dot::<1>(rows, &[x])[0] });
                        });
                    out.push(y);
                    continue;
                }
            }
            let inputs: Vec<_> = chunk.iter().collect();
            #[cfg(target_arch = "aarch64")]
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                let tiles: Vec<_> = w
                    .par_chunks(4 * stride)
                    .with_min_len(8)
                    .map(|tile| {
                        // Repeat the last row for a partial draft vocabulary tile.
                        let rows = std::array::from_fn(|i| {
                            let start = (i * stride).min(tile.len() - stride);
                            &tile[start..][..stride]
                        });
                        // SAFETY: dotprod was checked, four complete rows and at most eight inputs.
                        unsafe { neon::batch_dot::<8>(rows, &inputs) }
                    })
                    .collect();
                for i in 0..chunk.len() {
                    out.push(
                        tiles
                            .iter()
                            .flat_map(|tile| tile[i])
                            .take(w.len() / stride)
                            .collect(),
                    );
                }
                continue;
            }
            let sums: Vec<_> = w
                .par_chunks_exact(stride)
                .with_min_len(32)
                .map(|row| {
                    let mut sums = [0.; 8];
                    batch_scalar(row, &inputs, &mut sums);
                    sums
                })
                .collect();
            for i in 0..chunk.len() {
                out.push(sums.iter().map(|row| row[i]).collect());
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(nemo_block_asm)]
    #[test]
    fn decode_tiles_bits() {
        let mut state = 13579u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state
        };
        for case in 0..1152 {
            let blocks = 1 + case % 5;
            let k = blocks * 32;
            let mut w = vec![0; 1 + 4 * blocks * 17];
            for b in w[1..].as_chunks_mut::<17>().0 {
                b[0] = 114 + (next() % 15) as u8;
                for v in &mut b[1..] {
                    *v = (next() >> 24) as u8;
                }
            }
            if case % 12 == 0 {
                w[1 + (blocks - 1) * 17] = [0, 1, 113, 129][case / 12 % 4];
            }
            let mut input = || match next() % 16 {
                0 => -0.,
                1 => 0.,
                2 => f32::from_bits(1),
                3 => -f32::from_bits(0x7fffff),
                _ => next() as i32 as f32 / 1e9,
            };
            let data: Vec<_> = (0..=k).map(|_| input()).collect();
            let x = &data[1..];
            let stride = blocks * 17;
            let up = &w[1..1 + 4 * stride];
            let rows = std::array::from_fn(|i| &up[i * stride..][..stride]);
            let sums = neon::four_float(rows, x);
            let mut raw = [0.; 4];
            // SAFETY: the generated tile contains four rows with one
            // exponent per 32 floats. Compare before ReLU can hide errors.
            let ok = unsafe { nemo_mx_up1(up.as_ptr(), x.as_ptr(), stride, raw.as_mut_ptr()) };
            assert_eq!(ok != 0, case % 12 != 0);
            if ok != 0 {
                assert_eq!(raw.map(f32::to_bits), sums.map(f32::to_bits));
            }
            let mut y = [0.; 4];
            up_rows(up, stride, &[&Input::new(x, false)], &mut [&mut y]);
            assert_eq!(
                y.map(f32::to_bits),
                sums.map(squared_relu).map(f32::to_bits)
            );
        }
    }

    #[cfg(nemo_block_asm)]
    #[test]
    fn sparse_strip_bits() {
        let mut state = 789u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state
        };
        let mut scales = vec![0; 1 + 128 * 64];
        let mut codes = vec![0; 1 + 4096 * 32];
        let mut a = vec![0.; 4097];
        for case in 0..1152 {
            for v in &mut scales[1..] {
                *v = 114 + (next() % 15) as u8;
            }
            for v in &mut codes[1..] {
                *v = (next() >> 24) as u8;
            }
            a.fill(-0.);
            for _ in 0..case % 321 {
                let j = 1 + (next() >> 20) as usize;
                a[j] = match next() % 16 {
                    0 => f32::from_bits(1),
                    1 => -f32::from_bits(17),
                    _ => next() as i32 as f32 / 1e9,
                };
            }
            if case % 16 == 1 {
                // Fail on the final block of the second tile after the first store.
                scales[128 * 64] = 113;
                a[4096] = 1.;
            }
            let masks: Vec<_> = a[1..]
                .as_chunks::<32>()
                .0
                .iter()
                .map(|b| activity(b))
                .collect();
            let mut actual = [1.; 66];
            strip(
                64,
                &scales[1..],
                &codes[1..],
                &a[1..],
                &masks,
                0,
                &mut actual[1..65],
            );
            let mut expected = [0.; 32];
            for col in [0, 32] {
                expected.fill(0.);
                micro(
                    64,
                    &scales[1..],
                    &codes[1..],
                    &a[1..],
                    &masks,
                    col,
                    &mut expected,
                );
                assert!(
                    actual[1 + col..]
                        .iter()
                        .zip(expected)
                        .all(|(v, e)| v.to_bits() == e.to_bits()),
                    "case {case} col {col}"
                );
            }
            assert_eq!(actual[0], 1.);
            assert_eq!(actual[65], 1.);
        }
    }
    #[cfg(nemo_block_asm)]
    #[test]
    fn shared_up_bits() {
        let mut seed = 7351u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for i in 0..1200 {
            let blocks = i % 33;
            let w: Vec<_> = (0..1 + blocks * 17 + i % 17)
                .map(|_| next() as u8)
                .collect();
            let x: Vec<Vec<_>> = (0..8)
                .map(|_| {
                    (0..1 + blocks * 32 + i % 32)
                        .map(|_| {
                            let r = next();
                            f32::from_bits(match r & 15 {
                                0 => 0,
                                1 => 0x80000000,
                                2 => 1,
                                3 => 0x80000001,
                                _ => (r & 0x807fffff) | 0x3e800000,
                            })
                        })
                        .collect()
                })
                .collect();
            let inputs: Vec<_> = x.iter().map(|a| Input::new(&a[1..], false)).collect();
            let refs: Vec<_> = inputs.iter().collect();

            for refs in [
                &refs[..2],
                &refs[..3],
                &refs[..4],
                &refs[..5],
                &refs[..6],
                &refs[..7],
                &refs[..8],
            ] {
                let mut expected = [0.; 8];
                let mut actual = [0.; 8];
                neon::shared_row(&w[1..], refs, &mut expected);
                assert_eq!(shared_asm(&w[1..], refs, &mut actual), blocks != 0);
                assert_eq!(
                    actual.map(f32::to_bits),
                    expected.map(f32::to_bits),
                    "case {i}, M={}",
                    refs.len()
                );
            }
        }
    }

    fn weights(k: usize, m: usize) -> Vec<u8> {
        let mut seed = 715u32;
        (0..k.div_ceil(32) * 17 * m)
            .map(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                if i % 17 == 0 {
                    119 + (seed % 10) as u8
                } else {
                    (seed >> 24) as u8
                }
            })
            .collect()
    }
    fn acts(k: usize, zeros: usize) -> Vec<f32> {
        (0..k)
            .map(|i| {
                squared_relu(if i * 37 % 100 < zeros {
                    -1.
                } else {
                    (i % 41 + 1) as f32 / 17.
                })
            })
            .collect()
    }
    #[test]
    fn scatter_preserves_expert_and_token_order() {
        let mut out = [0; 320];
        for n in [0, 1, 10, 16, 17, 80, 320] {
            let ids: Vec<_> = (0..n).map(|i| [511, 0, 63, 64, 64, 1, 9][i % 7]).collect();
            let mut reference: Vec<_> = (0..n).filter(|i| i % 3 != 1).collect();
            reference.sort_by_key(|&i| ids[i]);
            let len = scatter(&ids, |i| i % 3 != 1, &mut out);
            assert_eq!(&out[..len], reference);
            let mut all: Vec<_> = (0..n).collect();
            all.sort_by_key(|&i| ids[i]);
            assert_eq!(scatter(&ids, |_| true, &mut out), n);
            assert_eq!(&out[..n], all);
            let mut ends = [0; 512];
            stream_order(&ids, 0..512, &mut out, &mut ends);
            let mut begin = 0;
            for (id, end) in ends.into_iter().enumerate() {
                assert!(out[begin..end as usize]
                    .iter()
                    .copied()
                    .eq((0..n).filter(|&i| ids[i] == id)));
                begin = end as usize;
            }
            assert_eq!(begin, n);
        }
    }

    #[test]
    fn resident_capacity_is_stable() {
        let s = crate::Shape {
            hidden: 64,
            latent: 32,
            ..crate::NANO
        };
        let mut cache = crate::cache::Cache::new(s, 10).unwrap();
        for id in 0..10 {
            cache.admit_hint(id, &vec![0x11; s.hidden * s.latent / 32 * 34]);
        }
        let mut ws = DecodeScratch::new(s);
        let capacity = |w: &DecodeScratch| {
            (
                w.hidden.capacity(),
                w.output.capacity(),
                w.slots.capacity(),
                w.active
                    .iter()
                    .map(|(row, masks)| row.capacity() + masks.capacity())
                    .sum::<usize>(),
                w.blocks.each_ref().map(Vec::capacity),
                w.sum.capacity(),
                w.spare.capacity(),
                w.sum
                    .iter()
                    .chain(&w.spare)
                    .map(Vec::capacity)
                    .sum::<usize>(),
            )
        };
        let before = capacity(&ws);
        let ids: Vec<_> = (0..80).map(|i| i % 10).collect();
        let rows = vec![vec![0.5; s.latent]; 8];
        for n in [1, 8, 3, 1, 8] {
            ws.reset_sum(n);
            ws.run(
                &cache,
                0,
                &ids[..n * 10],
                &rows[..n],
                true,
                !0,
                0,
                &mut Default::default(),
            );
            assert_eq!(capacity(&ws), before);
        }
    }

    #[test]
    fn routed_matches_nested_experts_bitwise() {
        // Cross both task boundaries, leaving short final chunks.
        let s = crate::Shape {
            latent: 128,
            hidden: 288,
            ..crate::NANO
        };
        let mut cache = crate::cache::Cache::new(s, 80).unwrap();
        let down = weights(s.hidden, s.latent);
        let packed = PackedW2::pack(&down, s.hidden, s.latent).unwrap();
        for id in 0..40 {
            let mut data = weights(s.latent, s.hidden);
            // Vary the expert and force a mix of empty and sparse blocks.
            for (i, block) in data.as_chunks_mut::<17>().0.iter_mut().enumerate() {
                if id == 0 || i / 4 % 3 == 0 {
                    block[1..].fill(0);
                } else {
                    block[1] ^= id as u8;
                }
            }
            let half = data.len();
            data.resize(2 * half, 0);
            packed.store(&mut data[half..]);
            cache.admit_hint(id, &data);
        }
        for (width, unique) in [(1, 10), (4, 40), (4, 13), (8, 10), (8, 37)] {
            let ids: Vec<_> = (0..10 * width).map(|i| i * 7 % unique).collect();
            let x: crate::Batch = (0..width).map(|i| acts(s.latent, i * 35)).collect();
            for compact in [false, true] {
                // Original nested scheduling, with an independent W1
                // reference and the single-lane sparse W2 for each route.
                let expected: Vec<_> = ids
                    .par_iter()
                    .enumerate()
                    .map(|(i, &id)| {
                        let (up, _) = cache.weights(0, id);
                        let input = Input::new(&x[i / 10], compact);
                        let mut a = vec![0.; s.hidden];
                        if compact {
                            let bytes: Vec<_> =
                                input.blocks.iter().flat_map(|b| b.values).collect();
                            let scales: Vec<_> = input.blocks.iter().map(|b| b.scale).collect();
                            gemv_i8(up, &bytes, &scales, &mut a).unwrap();
                        } else {
                            gemv_ref(up, input.x, &mut a).unwrap();
                        }
                        for v in &mut a {
                            *v = squared_relu(*v);
                        }
                        let mut row = vec![0.; s.latent];
                        let zeros = a.iter().filter(|&&v| v == 0.).count();
                        packed.apply(&a, &mut row).unwrap();
                        (row, zeros)
                    })
                    .collect();
                let mut stats = crate::stats::Stats::default();
                let got = crate::graph::routed(&mut cache, 0, &ids, &x, compact, &mut stats, None)
                    .unwrap();
                assert_eq!(got.len(), expected.len());
                assert_eq!(
                    stats.zeros,
                    expected.iter().map(|(_, n)| *n as u64).sum::<u64>()
                );
                assert_eq!(expected[0].1, s.hidden);
                assert!(stats.zeros > 0 && stats.zeros < stats.activations);
                for (row, (reference, _)) in got.iter().zip(expected) {
                    assert!(row
                        .iter()
                        .map(|v| v.to_bits())
                        .eq(reference.into_iter().map(f32::to_bits)));
                }
            }
        }
    }
    #[test]
    fn grouped_experts_match_independent_rows() {
        let s = crate::Shape {
            latent: 64,
            hidden: 96,
            ..crate::NANO
        };
        let up = weights(64, 96);
        let down = weights(96, 64);
        let mut packed = vec![0; down.len()];
        PackedW2::pack(&down, 96, 64).unwrap().store(&mut packed);
        let x: crate::Batch = (0..32).map(|i| acts(64, i * 3)).collect();
        for compact in [false, true] {
            let inputs: Vec<_> = x.iter().map(|v| Input::new(v, compact)).collect();
            let refs: Vec<_> = inputs.iter().collect();
            for n in 1..=32 {
                let (out, zeros) = expert(&up, &packed, &refs[..n], s);
                assert_eq!(out.len(), n);
                let mut expected = 0;
                for (input, y) in refs.iter().zip(out) {
                    let (single, _) = expert(&up, &packed, &[*input], s);
                    assert!(single[0]
                        .iter()
                        .zip(&y)
                        .all(|(a, b)| a.to_bits() == b.to_bits()));
                    let mut a = vec![0.; 96];
                    if compact {
                        let bytes: Vec<_> = input.blocks.iter().flat_map(|b| b.values).collect();
                        let scales: Vec<_> = input.blocks.iter().map(|b| b.scale).collect();
                        gemv_i8(&up, &bytes, &scales, &mut a).unwrap()
                    } else {
                        gemv_ref(&up, input.x, &mut a).unwrap()
                    }
                    for v in &mut a {
                        *v = squared_relu(*v);
                        expected += usize::from(*v == 0.)
                    }
                    let mut reference = vec![0.; 64];
                    dense_w2(&down, &a, &mut reference).unwrap();
                    assert!(reference
                        .iter()
                        .zip(y)
                        .all(|(a, b)| a.to_bits() == b.to_bits()));
                }
                assert_eq!(zeros, expected);
            }
        }
    }
    #[test]
    fn decode_mask_reuse_across_experts() {
        let s = crate::Shape {
            latent: 128,
            hidden: 288,
            ..crate::NANO
        };
        let up = weights(s.latent, s.hidden);
        let raw = weights(s.hidden, s.latent);
        let mut down = vec![0; raw.len()];
        PackedW2::pack(&raw, s.hidden, s.latent)
            .unwrap()
            .store(&mut down);
        let x: crate::Batch = (0..8).map(|i| acts(s.latent, i * 15)).collect();
        let inputs: Vec<_> = x.iter().map(|v| Input::new(v, false)).collect();
        let expected: Vec<_> = x
            .iter()
            .map(|v| {
                let mut a = vec![0.; s.hidden];
                gemv_ref(&up, v, &mut a).unwrap();
                for value in &mut a {
                    *value = squared_relu(*value);
                }
                let mut y = vec![0.; s.latent];
                dense_w2(&raw, &a, &mut y).unwrap();
                (y, a.iter().filter(|&&v| v == 0.).count())
            })
            .collect();
        let mut ws = Wide::default();
        for n in [8, 1, 4, 2] {
            for experts in [10, 1, 3, 2] {
                let jobs: Vec<_> = (0..experts)
                    .map(|e| Expert {
                        up: &up,
                        down: &down,
                        inputs: (0..n).map(|l| &inputs[(e + l) % 8]).collect(),
                    })
                    .collect();
                let (got, zeros) = evaluate(&mut ws, &jobs, s, &mut Default::default());
                let mut count = 0;
                for (e, batch) in got.iter().enumerate() {
                    for (l, row) in batch.iter().enumerate() {
                        let (reference, z) = &expected[(e + l) % 8];
                        count += z;
                        for (value, want) in row.iter().zip(reference) {
                            assert_eq!(value.to_bits(), want.to_bits());
                        }
                    }
                }
                assert_eq!(zeros, count);
            }
        }
    }

    #[test]
    fn equal_up_different_down_stays_grouped() {
        let s = crate::Shape {
            latent: 32,
            hidden: 32,
            ..crate::NANO
        };
        let mut up = vec![0x11; 32 * 17];
        for b in up.as_chunks_mut::<17>().0 {
            b[0] = 127;
        }
        let mut down = vec![0; up.len()];
        PackedW2::pack(&up, 32, 32).unwrap().store(&mut down);
        let silent = vec![0; down.len()];
        let x = Input::new(&[1.; 32], true);
        let jobs = [
            Expert {
                up: &up,
                down: &down,
                inputs: vec![&x; GROUP],
            },
            Expert {
                up: &up,
                down: &silent,
                inputs: vec![&x],
            },
        ];
        let (out, _) = evaluate(&mut Wide::default(), &jobs, s, &mut Default::default());
        assert!(out[0][0].iter().all(|&v| v > 0.));
        assert!(out[1][0].iter().all(|&v| v.to_bits() == 0));
    }

    #[test]
    fn wide_sparse_tails_and_exceptional_weights() {
        let s = crate::Shape {
            latent: 96,
            hidden: 288,
            ..crate::NANO
        };
        let mut up = weights(s.latent, s.hidden);
        for row in up.as_chunks_mut::<51>().0 {
            row[0] = 127;
            row[1] = 0x11;
        }
        let mut x: crate::Batch = (0..300).map(|i| acts(96, i % 101)).collect();
        x[0].fill(0.);
        x[1].fill(0.);
        x[1][0] = 1.;
        x[2][32] = f32::NAN;
        let inputs: Vec<_> = x.iter().map(|v| Input::new(v, true)).collect();
        let refs: Vec<_> = inputs.iter().collect();
        let mut ws = Wide::default();
        let mut raw = weights(s.hidden, s.latent);
        for n in [300, 17] {
            if n == 17 {
                for (i, row) in raw.as_chunks_mut::<{ 9 * 17 }>().0.iter_mut().enumerate() {
                    row[0] = 255;
                    row[1..17].fill(0x77);
                    if i % 2 == 1 {
                        row[2] = 0xff;
                    }
                }
            }
            let packed = PackedW2::pack(&raw, s.hidden, s.latent).unwrap();
            let mut down = vec![0; raw.len()];
            packed.store(&mut down);
            let jobs: Vec<_> = refs[..n]
                .chunks(GROUP)
                .map(|r| Expert {
                    up: &up,
                    down: &down,
                    inputs: r.to_vec(),
                })
                .collect();
            let mut stats = Default::default();
            let (wide, z) = evaluate_wide(&jobs, s, &mut stats, std::time::Instant::now(), &mut ws);
            let (grouped, gz) = evaluate_grouped(
                &jobs,
                s,
                &mut stats,
                std::time::Instant::now(),
                true,
                &mut Vec::new(),
            );
            assert_eq!(z, gz);
            assert_eq!((ws.cnt[0], ws.cnt[1], ws.cnt[n + 1]), (0, 256, 32));
            if n == 17 {
                assert!(wide[0][1][0].is_infinite());
                assert!(wide[0][1][1].is_nan());
            }
            let mut zeros = 0;
            for ((y, g), &input) in wide
                .iter()
                .flatten()
                .zip(grouped.iter().flatten())
                .zip(&refs)
            {
                let hidden: Vec<_> = up
                    .as_chunks::<51>()
                    .0
                    .iter()
                    .map(|row| {
                        let mut sum = [0.; 8];
                        batch_scalar(row, &[input], &mut sum);
                        squared_relu(sum[0])
                    })
                    .collect();
                zeros += hidden.iter().filter(|&&v| v == 0.).count();
                let mut single = vec![0.; 96];
                packed.apply(&hidden, &mut single).unwrap();
                for (((v, b), a), row) in y
                    .iter()
                    .zip(g)
                    .zip(single)
                    .zip(raw.as_chunks::<{ 9 * 17 }>().0)
                {
                    let mut scalar = 0.;
                    for (j, &h) in hidden.iter().enumerate() {
                        if h != 0. {
                            let block = &row[j / 32 * 17..];
                            scalar += dequant(block[0], nibble(block, j % 32)) * h;
                        }
                    }
                    assert_eq!(v.to_bits(), b.to_bits());
                    assert_eq!(v.to_bits(), a.to_bits());
                    assert_eq!(v.to_bits(), scalar.to_bits());
                }
            }
            assert_eq!(z, zeros);
        }
    }

    // Frozen full-height W2 expansion from 717fd50e.
    fn decode_panel(
        s: crate::Shape,
        scales: &[u8],
        codes: &[u8],
        out0: usize,
        width: usize,
        tile: &mut Vec<f32>,
    ) {
        let len = s.hidden * width;
        if tile.len() < len {
            tile.reserve_exact(len - tile.len());
            tile.resize(len, 0.);
        }
        for (b, block) in tile[..len].chunks_exact_mut(32 * width).enumerate() {
            for off in (0..width).step_by(32) {
                let col = out0 + off;
                let sc = scales[b * s.latent + col..].first_chunk::<32>().unwrap();
                let factors = sc.map(scale);
                for (k, row) in block.chunks_exact_mut(width).enumerate() {
                    let pos = ((b * 32 + k) * s.latent + col) / 2;
                    let code = &codes[pos..][..16];
                    let dst = &mut row[off..][..32];
                    #[cfg(target_arch = "aarch64")]
                    neon::store_tile(neon::scaled(code, &neon::Factors::Full(factors)), dst);
                    #[cfg(not(target_arch = "aarch64"))]
                    for i in 0..32 {
                        let c = (code[i % 16] >> (4 * (i / 16))) & 15;
                        dst[i] = LUT[c as usize] as f32 * factors[i];
                    }
                }
            }
        }
    }

    fn panel_down(jobs: &[Expert<'_>], s: crate::Shape, ws: &Active<'_>) -> Vec<crate::Batch> {
        thread_local! {
            static TILE: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let (scales, codes) = jobs[0].down.split_at(s.hidden * s.latent / 32);
        let mut outputs: Vec<_> = jobs
            .iter()
            .map(|job| vec![vec![0.; s.latent]; job.inputs.len()])
            .collect();
        let mut panels: Vec<Vec<&mut [f32]>> = (0..s.latent.div_ceil(64))
            .map(|_| Vec::with_capacity(ws.tokens))
            .collect();
        for row in outputs.iter_mut().flatten() {
            for (panel, dst) in panels.iter_mut().zip(row.chunks_mut(64)) {
                panel.push(dst);
            }
        }
        panels.into_par_iter().enumerate().for_each(|(i, rows)| {
            // Leaf task: never enter Rayon while this worker's tile is borrowed.
            TILE.with_borrow_mut(|tile| {
                let width = rows[0].len();
                decode_panel(s, scales, codes, i * 64, width, tile);
                for (t, dst) in rows.into_iter().enumerate() {
                    #[cfg(target_arch = "aarch64")]
                    match width {
                        64 => neon::token::<16, false>(ws, t, tile, dst),
                        32 => neon::token::<8, false>(ws, t, tile, dst),
                        _ => unreachable!(),
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    ws.active::<false>(t, |j, v| {
                        for (y, &w) in dst.iter_mut().zip(&tile[j * width..][..width]) {
                            *y += w * v;
                        }
                    });
                }
            });
        });
        outputs
    }

    #[test]
    fn segmented_panel_bits() {
        let s = crate::Shape {
            hidden: 4096,
            latent: 64,
            ..crate::NANO
        };
        let mut down = weights(s.hidden, s.latent);
        PackedW2::pack(&down, s.hidden, s.latent)
            .unwrap()
            .store(&mut down);
        for (i, e) in down[..s.hidden * s.latent / 32].iter_mut().enumerate() {
            if i % 64 < 8 {
                *e = [0, 1, 2, 3, 249, 252, 254, 255][i % 64];
            }
        }
        let input = Input::new(&[1.; 64], true);
        for n in [16, 64, 128, 256, 512] {
            let jobs = [Expert {
                up: &[],
                down: &down,
                inputs: vec![&input; n],
            }];
            let mut ws = Wide::default();
            ws.reset(s.hidden / SEG, n);
            let idx = ws.idx.spare_capacity_mut();
            let val = ws.val.spare_capacity_mut();
            for (i, count) in ws.cnt.iter_mut().enumerate() {
                let step = if i / n % 3 == 0 {
                    SEG
                } else {
                    [1, 2, 7, 31, 63, 127, 251, 256][i % 8]
                };
                if i / n == 7 || i % n == 0 {
                    continue;
                }
                for k in ((i % step)..SEG).step_by(step) {
                    let j = i * SEG + *count as usize;
                    idx[j].write(k as u8);
                    val[j].write(((i * 17 + k * 13) % 997 + 1) as f32 / 997.);
                    *count += 1;
                }
            }
            let active = Active {
                tokens: n,
                cnt: &ws.cnt,
                idx,
                val,
            };
            let expected = panel_down(&jobs, s, &active);
            let got = wide_down::<true>(&jobs, s, &active);
            for t in 0..n {
                for c in 0..s.latent {
                    assert_eq!(
                        got[0][t][c].to_bits(),
                        expected[0][t][c].to_bits(),
                        "B={n} t={t} c={c}"
                    );
                }
            }
        }
    }

    #[test]
    fn wide_expert_bits() {
        let s = crate::Shape {
            latent: 64,
            hidden: 96,
            ..crate::NANO
        };
        let up = weights(s.latent, s.hidden);
        let down = weights(s.hidden, s.latent);
        let mut packed = vec![0; down.len()];
        PackedW2::pack(&down, s.hidden, s.latent)
            .unwrap()
            .store(&mut packed);
        let x: crate::Batch = (0..256).map(|i| acts(s.latent, i % 101)).collect();
        let inputs: Vec<_> = x.iter().map(|v| Input::new(v, true)).collect();
        let refs: Vec<_> = inputs.iter().collect();
        for n in [1, 8, 16, 17, 32, 64, 80, 128, 256] {
            let (out, zeros) = expert(&up, &packed, &refs[..n], s);
            let mut count = 0;
            {
                let group = &refs[..n];
                let y = &out;
                let mut hidden = vec![vec![0.; s.hidden]; group.len()];
                let mut dst: Vec<_> = hidden.iter_mut().map(Vec::as_mut_slice).collect();
                dense_up(&up, 34, &pack_inputs(group), &mut dst);
                for ((input, h), row) in group.iter().zip(hidden).zip(y) {
                    let mut reference = vec![0.; s.hidden];
                    for (dst, weights) in reference.iter_mut().zip(up.as_chunks::<34>().0) {
                        let mut sums = [0.; 8];
                        batch_scalar(weights, &[*input], &mut sums);
                        *dst = squared_relu(sums[0]);
                    }
                    assert!(
                        h.iter()
                            .zip(&reference)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "w1 B={n}"
                    );
                    count += reference.iter().filter(|&&v| v == 0.).count();
                    let mut expected = vec![0.; s.latent];
                    dense_w2(&down, &reference, &mut expected).unwrap();
                    assert!(
                        row.iter()
                            .zip(expected)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "w2 B={n}"
                    );
                }
            }
            assert_eq!(count, zeros);
        }
    }

    #[test]
    fn parallel_tiles_match_serial_reference() {
        let s = crate::Shape {
            latent: 192,
            hidden: 512,
            ..crate::NANO
        };
        let up = weights(s.latent, s.hidden);
        let down = weights(s.hidden, s.latent);
        let mut packed = vec![0; down.len()];
        PackedW2::pack(&down, s.hidden, s.latent)
            .unwrap()
            .store(&mut packed);
        let x = acts(s.latent, 3);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        for compact in [false, true] {
            let input = Input::new(&x, compact);
            let mut a = vec![0.; s.hidden];
            if compact {
                let bytes: Vec<_> = input.blocks.iter().flat_map(|b| b.values).collect();
                let scales: Vec<_> = input.blocks.iter().map(|b| b.scale).collect();
                gemv_i8(&up, &bytes, &scales, &mut a).unwrap();
            } else {
                gemv_ref(&up, &x, &mut a).unwrap();
            }
            for v in &mut a {
                let u = (16. * (*v / 16.).tanh()).max(0.);
                *v = u * u;
            }
            let mut y = vec![0.; s.latent];
            dense_w2(&down, &a, &mut y).unwrap();
            for n in [1, 3, 8, 13, 16, 25] {
                let (out, _) = pool.install(|| expert(&up, &packed, &vec![&input; n], s));
                for row in out {
                    assert!(row.iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits()));
                }
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn scaled_weights_match_all_encodings() {
        let codes: [u8; 16] = std::array::from_fn(|i| (i as u8) | ((15 - i as u8) << 4));
        let check = |tile, exponents: &[u8; 32]| {
            let mut weights = [0.; 32];
            neon::store_tile(tile, &mut weights);
            for (i, (&v, &e)) in weights.iter().zip(exponents).enumerate() {
                let c = if i < 16 { i } else { 31 - i } as u8;
                assert_eq!(v.to_bits(), dequant(e, c).to_bits(), "e={e} c={c}");
            }
        };
        for e in 0..=255 {
            let mut sc = [e; 32];
            check(neon::scaled(&codes, &neon::factors(&sc)), &sc);
            let mut b = [e; 17];
            b[1..].copy_from_slice(&codes);
            check(neon::scaled_block(&b), &sc);
            // Mix high and low nibbles with different scales and one
            // potentially exceptional exponent in either vector.
            sc = std::array::from_fn(|i| 114 + (i % 15) as u8);
            sc[e as usize % 32] = e;
            check(neon::scaled(&codes, &neon::factors(&sc)), &sc);
        }
    }

    #[test]
    fn encoding() {
        assert_eq!(dequant(127, 8).to_bits(), (-0f32).to_bits());
        assert_eq!(dequant(0, 1).to_bits(), 1 << 21);
        assert_eq!(dequant(1, 1).to_bits(), 1 << 22);
        assert_eq!(dequant(2, 1), f32::MIN_POSITIVE);
        assert_eq!(dequant(255, 1).to_bits(), 254 << 23);
        for (i, x) in [0., 0.5, 1., 1.5, 2., 3., 4., 6.].into_iter().enumerate() {
            assert_eq!(dequant(127, i as u8), x);
            assert_eq!(dequant(127, i as u8 + 8), -x);
        }
        let mut w = [0; 17];
        w[0] = 127;
        w[1] = 0x31;
        let mut x = [0.; 32];
        x[0] = 1.;
        x[16] = 2.;
        let mut y = [0.];
        gemv(&w, &x, &mut y).unwrap();
        assert_eq!(y, [3.5]);
        assert!(gemv(&w[..16], &x, &mut y).is_err());
        assert!(PackedW2::pack(&[], usize::MAX, 32).is_err());
    }
    #[test]
    fn compare_rows() {
        for k in [1, 17, 31, 32, 33, 768, 4096] {
            let x = acts(k, 0);
            let mut w = weights(k, 8);
            for e in [
                None,
                Some(0),
                Some(1),
                Some(2),
                Some(127),
                Some(254),
                Some(255),
            ] {
                if let Some(e) = e {
                    for b in w.as_chunks_mut::<17>().0.iter_mut() {
                        b[0] = e;
                    }
                }
                let mut a = [0.; 8];
                let mut b = a;
                gemv_ref(&w, &x, &mut a).unwrap();
                gemv(&w, &x, &mut b).unwrap();
                for (x, y) in a.into_iter().zip(b) {
                    assert!(x.to_bits() == y.to_bits() || x.is_nan() && y.is_nan());
                }
            }
        }
    }
    #[test]
    fn integer_blocks() {
        for k in [13usize, 32, 63, 768, 4096] {
            let mut w = weights(k, 1);
            let x: Vec<_> = (0..k).map(|i| i as i8).collect();
            let factors = vec![0.125; k.div_ceil(32)];
            for e in [0, 1, 2, 127, 254, 255] {
                for b in w.as_chunks_mut::<17>().0.iter_mut() {
                    b[0] = e
                }
                let mut out = [0.];
                gemv_i8(&w, &x, &factors, &mut out).unwrap();
                let expected = w
                    .as_chunks::<17>()
                    .0
                    .iter()
                    .zip(x.chunks(32))
                    .fold(0., |acc, (b, v)| {
                        acc + integer_ref(b, v) as f32 * scale(e) * 0.125
                    });
                assert!(
                    expected.to_bits() == out[0].to_bits() || expected.is_nan() && out[0].is_nan()
                );
            }
        }
    }
    fn shared_hidden(values: crate::Batch, masks: &mut [u32]) -> (Hidden<'_>, Vec<u32>) {
        let k = values[0].len();
        let mut lanes = vec![0u16; k];
        let mut individual = Vec::new();
        for (l, lane) in values.iter().enumerate() {
            for (b, block) in lane.chunks(32).enumerate() {
                let mut mask = activity(block);
                individual.push(mask);
                masks[b] |= mask;
                while mask != 0 {
                    lanes[b * 32 + mask.trailing_zeros() as usize] |= 1 << l;
                    mask &= mask - 1;
                }
            }
        }
        (
            Hidden {
                values,
                lanes,
                masks,
                packed: None,
            },
            individual,
        )
    }

    fn down_only(
        w: &PackedW2,
        (h, individual): &(Hidden<'_>, Vec<u32>),
        out: &mut crate::Batch,
        shared: bool,
    ) {
        let m = w.outputs;
        let width = strip_width(1);
        for (i, mut rows) in chunks(out, width).enumerate() {
            if shared {
                grouped_strip(
                    m,
                    &w.scales,
                    &w.codes,
                    h,
                    i * width / 32,
                    &mut rows[..h.values.len()],
                );
            } else {
                strip_rows(
                    m,
                    &w.scales,
                    &w.codes,
                    &h.values,
                    individual,
                    i * width,
                    &mut rows,
                );
            }
        }
    }

    #[test]
    fn shared_sparse_bitwise() {
        let k = 288;
        let m = 128;
        let w = PackedW2::pack(&weights(k, m), k, m).unwrap();
        for n in [2, 4, 8, 16] {
            for disjoint in [true, false] {
                let mut masks = vec![0; k / 32];
                let h = shared_hidden(
                    (0..n)
                        .map(|l| {
                            let mut a = acts(k, 0);
                            for (j, v) in a.iter_mut().enumerate() {
                                if if disjoint {
                                    j % n != l
                                } else {
                                    (j + l) % 5 == 0
                                } {
                                    *v = -0.;
                                } else {
                                    *v *= (l + 1) as f32 / 13.;
                                }
                            }
                            a
                        })
                        .collect(),
                    &mut masks,
                );
                let mut out = vec![vec![0.; m]; n];
                down_only(&w, &h, &mut out, true);
                for (row, a) in out.iter().zip(&h.0.values) {
                    let mut reference = vec![0.; m];
                    w.apply(a, &mut reference).unwrap();
                    assert!(row
                        .iter()
                        .zip(reference)
                        .all(|(x, y)| x.to_bits() == y.to_bits()));
                }
            }
        }
    }

    #[test]
    #[ignore = "release microbenchmark, single worker, warm W2, precomputed sparsity"]
    fn bench_shared_w2() {
        use std::hint::black_box;
        let (k, m) = (crate::NANO.hidden, crate::NANO.latent);
        let w = PackedW2::pack(&weights(k, m), k, m).unwrap();
        for n in [8usize, 16, 24] {
            let mut masks = vec![0; n.div_ceil(GROUP) * (k / 32)];
            let groups: Vec<_> = (0..n)
                .collect::<Vec<_>>()
                .chunks(GROUP)
                .zip(masks.chunks_mut(k / 32))
                .map(|(g, masks)| {
                    shared_hidden(
                        g.iter()
                            .map(|&l| {
                                let mut a = acts(k, 86);
                                a.rotate_left(l);
                                a
                            })
                            .collect(),
                        masks,
                    )
                })
                .collect();
            let mut outputs: Vec<_> = groups
                .iter()
                .map(|h| vec![vec![0.; m]; h.0.values.len()])
                .collect();
            let mut times = [Vec::new(), Vec::new()];
            for i in 0..22 {
                for arm in [i % 2, 1 - i % 2] {
                    let start = std::time::Instant::now();
                    for _ in 0..5 {
                        for (h, out) in groups.iter().zip(&mut outputs) {
                            down_only(black_box(&w), h, black_box(out), arm == 1);
                        }
                    }
                    if i > 0 {
                        times[arm].push(start.elapsed().as_secs_f64() * 2e5);
                    }
                }
            }
            let [before, after] = times.map(|mut t| {
                t.sort_by(f64::total_cmp);
                t[10]
            });
            println!(
                "B={n} strip={before:.3} us shared={after:.3} us {:.4}x",
                before / after
            );
        }
    }

    #[cfg(nemo_block_asm)]
    #[test]
    fn shared_up_multi_row_bits() {
        let mut seed = 918273645u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        for case in 0..240 {
            let blocks = 1 + (case % 25);
            let rows = 1 + (case % 9);
            let stride = blocks * 17;
            let mut up: Vec<u8> = (0..rows * stride)
                .map(|i| {
                    let r = next();
                    if i % stride % 17 == 0 {
                        if case % 5 == 0 {
                            (r & 255) as u8
                        } else {
                            114 + (r % 15) as u8
                        }
                    } else {
                        (r >> 24) as u8
                    }
                })
                .collect();
            if case % 7 == 0 {
                // Force a rare exponent on the final block of the last row.
                up[(rows - 1) * stride + (blocks - 1) * 17] = if case % 14 == 0 { 0 } else { 255 };
            }
            let xs: Vec<Vec<f32>> = (0..4)
                .map(|_| {
                    (0..blocks * 32)
                        .map(|_| {
                            let r = next();
                            f32::from_bits(match r & 15 {
                                0 => 0,
                                1 => 0x80000000,
                                2 => 1,
                                3 => 0x80000001,
                                _ => (r & 0x807fffff) | 0x3e800000,
                            })
                        })
                        .collect()
                })
                .collect();
            let inputs: Vec<_> = xs.iter().map(|v| Input::new(v, false)).collect();
            let refs: Vec<_> = inputs.iter().collect();
            for n in [2usize, 3, 4] {
                let mut got = vec![vec![f32::NAN; rows]; n];
                let mut got_refs: Vec<&mut [f32]> = got.iter_mut().map(Vec::as_mut_slice).collect();
                assert!(up_rows_shared_asm(&up, stride, &refs[..n], &mut got_refs));
                for (r, row) in up.chunks_exact(stride).enumerate() {
                    let mut exp = [0.; 8];
                    neon::shared_row(row, &refs[..n], &mut exp);
                    for (l, &e) in exp[..n].iter().enumerate() {
                        assert_eq!(
                            got[l][r].to_bits(),
                            squared_relu(e).to_bits(),
                            "case={case} n={n} rows={rows} r={r} l={l}"
                        );
                    }
                }
            }
        }
    }

    #[cfg(nemo_block_asm)]
    #[test]
    fn grouped_strip_bitwise() {
        let k = 128;
        for m in [32usize, 64, 96, 128, 160, 224, 256] {
            let mut raw = weights(k, m);
            for (i, row) in raw.chunks_exact_mut(k / 32 * 17).enumerate() {
                for b in row.as_chunks_mut::<17>().0 {
                    match i % 32 {
                        0 | 1 => b[0] = (i % 32) as u8,
                        2 | 3 => {
                            b[0] = 255;
                            b[1..].fill(if i % 32 == 2 { 0x11 } else { 0x19 });
                        }
                        _ => (),
                    }
                }
            }
            let w = PackedW2::pack(&raw, k, m).unwrap();
            for n in [1usize, 2, 3, 4, 7, 8, 13, 16] {
                for mode in 0..3 {
                    let mut masks = vec![0; k / 32];
                    let h = shared_hidden(
                        (0..n)
                            .map(|l| {
                                let mut a = acts(k, if mode == 2 { 100 } else { 0 });
                                if mode != 2 {
                                    for (j, v) in a.iter_mut().enumerate() {
                                        if (mode == 0 && j % n != l)
                                            || (mode == 1 && (j + l) % 3 == 0)
                                        {
                                            *v = -0.;
                                        } else {
                                            *v *= (l + 1) as f32 / 11.;
                                        }
                                    }
                                }
                                a
                            })
                            .collect(),
                        &mut masks,
                    );
                    let mut got = vec![vec![1234.5f32; m]; n];
                    let mut exp = vec![vec![-987.5f32; m]; n];
                    {
                        let mut got_refs: Vec<&mut [f32]> =
                            got.iter_mut().map(Vec::as_mut_slice).collect();
                        grouped_strip(m, &w.scales, &w.codes, &h.0, 0, &mut got_refs);
                    }
                    {
                        let mut exp_refs: Vec<&mut [f32]> =
                            exp.iter_mut().map(Vec::as_mut_slice).collect();
                        for t in 0..m / 32 {
                            grouped_tile(m, &w.scales, &w.codes, &h.0, t, t * 32, &mut exp_refs);
                        }
                    }
                    for l in 0..n {
                        assert_eq!(
                            got[l].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            exp[l].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            "m={m} n={n} mode={mode} l={l}"
                        );
                    }
                }
            }
        }
        // Verify rare exponent fallback returns 0 and grouped_strip recovers bit-exactness.
        let raw = weights(k, 128);
        let w_clean = PackedW2::pack(&raw, k, 128).unwrap();
        let mut scales = w_clean.scales.clone();
        // Force a rare exponent only in the final block and final tile.
        scales[(k / 32 - 1) * 128 + 127] = 113;
        let mut masks = vec![0; k / 32];
        let h = shared_hidden((0..8).map(|_| acts(k, 50)).collect(), &mut masks);
        let mut got = vec![vec![999.0f32; 128]; 8];
        let mut exp = vec![vec![-999.0f32; 128]; 8];
        {
            let mut got_refs: Vec<&mut [f32]> = got.iter_mut().map(Vec::as_mut_slice).collect();
            grouped_strip(128, &scales, &w_clean.codes, &h.0, 0, &mut got_refs);
        }
        {
            let mut exp_refs: Vec<&mut [f32]> = exp.iter_mut().map(Vec::as_mut_slice).collect();
            for t in 0..4 {
                grouped_tile(128, &scales, &w_clean.codes, &h.0, t, t * 32, &mut exp_refs);
            }
        }
        for l in 0..8 {
            assert_eq!(
                got[l].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                exp[l].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "fallback l={l}"
            );
        }
        // Also assert raw asm fails on rare exponent and succeeds on clean scales.
        let a_ptrs: [*const f32; 8] = std::array::from_fn(|l| h.0.values[l].as_ptr());
        let mut out_clean = vec![vec![0.0f32; 128]; 8];
        let dst_ptrs: [*mut f32; 8] = std::array::from_fn(|l| out_clean[l].as_mut_ptr());
        let args_fail = DownGroupArgs {
            scales: scales.as_ptr(),
            codes: w_clean.codes.as_ptr(),
            masks: h.0.masks.as_ptr(),
            lanes: h.0.lanes.as_ptr(),
            blocks: k / 32,
            outputs: 128,
            a_ptrs: a_ptrs.as_ptr(),
            dst_ptrs: dst_ptrs.as_ptr(),
            n: 8,
        };
        assert_eq!(unsafe { nemo_mx_down_group4(&args_fail) }, 0);
        let args_ok = DownGroupArgs {
            scales: w_clean.scales.as_ptr(),
            ..args_fail
        };
        assert_eq!(unsafe { nemo_mx_down_group4(&args_ok) }, 1);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    #[ignore = "release microbenchmark for strict FP32 verify kernels (W1 & W2)"]
    fn bench_verify_fp32() {
        use std::hint::black_box;
        let (k, h_dim, m) = (crate::NANO.latent, crate::NANO.hidden, crate::NANO.latent);
        let w_up = weights(k, h_dim);
        let stride = k / 32 * 17;
        let xs: Vec<Vec<f32>> = (0..8)
            .map(|i| {
                acts(k, 0)
                    .into_iter()
                    .map(|v| v + i as f32 * 0.01)
                    .collect()
            })
            .collect();
        let inputs: Vec<_> = xs.iter().map(|v| Input::new(v, false)).collect();
        let refs: Vec<_> = inputs.iter().collect();
        println!("=== strict FP32 W1 (768 -> 4096) ===");
        for n in [1usize, 2, 3, 4, 5, 6, 7, 8] {
            let mut dst = vec![vec![0.; h_dim]; n];
            let mut before_us = Vec::new();
            let mut after_us = Vec::new();
            for i in 0..16 {
                for arm in [i % 2, 1 - i % 2] {
                    let t0 = std::time::Instant::now();
                    for _ in 0..5 {
                        let mut a_refs: Vec<&mut [f32]> =
                            dst.iter_mut().map(Vec::as_mut_slice).collect();
                        if arm == 0 {
                            for (r, row) in w_up.chunks_exact(stride).enumerate() {
                                let mut sums = [0.; 8];
                                if n == 1 {
                                    sums[0] = neon::row_dot(row, refs[0].x);
                                } else {
                                    neon::shared_row(row, &refs[..n], &mut sums);
                                }
                                for (l, &v) in sums[..n].iter().enumerate() {
                                    a_refs[l][r] = squared_relu(v);
                                }
                            }
                        } else {
                            up_rows(
                                black_box(&w_up),
                                stride,
                                black_box(&refs[..n]),
                                black_box(&mut a_refs),
                            );
                        }
                    }
                    if i > 0 {
                        let us = t0.elapsed().as_secs_f64() * 2e5;
                        if arm == 0 {
                            before_us.push(us);
                        } else {
                            after_us.push(us);
                        }
                    }
                }
            }
            before_us.sort_by(f64::total_cmp);
            after_us.sort_by(f64::total_cmp);
            let b = before_us[before_us.len() / 2];
            let a = after_us[after_us.len() / 2];
            println!(
                "W1 M={n}: rust_neon={b:.1} us opt_asm={a:.1} us {:.2}x",
                b / a
            );
        }
        println!("=== strict FP32 W2 (4096 -> 768, single worker) ===");
        let w = PackedW2::pack(&weights(h_dim, m), h_dim, m).unwrap();
        for z in [80usize, 86] {
            for n in [2usize, 4, 8, 16] {
                let mut masks = vec![0; h_dim / 32];
                let h = shared_hidden(
                    (0..n)
                        .map(|l| {
                            let mut a = acts(h_dim, z);
                            a.rotate_left(l);
                            a
                        })
                        .collect(),
                    &mut masks,
                );
                let mut out = vec![vec![0.; m]; n];
                let width = strip_width(1);
                let mut rust_us = Vec::new();
                let mut strip_us = Vec::new();
                let mut asm_us = Vec::new();
                for i in 0..16 {
                    for arm in [0, 1, 2] {
                        let t0 = std::time::Instant::now();
                        for _ in 0..5 {
                            for (c, mut rows) in chunks(&mut out, width).enumerate() {
                                let t0_idx = c * width / 32;
                                if arm == 0 {
                                    for t in 0..rows[0].len() / 32 {
                                        grouped_tile(
                                            m,
                                            &w.scales,
                                            &w.codes,
                                            &h.0,
                                            t0_idx + t,
                                            t * 32,
                                            &mut rows[..n],
                                        );
                                    }
                                } else if arm == 1 {
                                    strip_rows(
                                        m,
                                        &w.scales,
                                        &w.codes,
                                        &h.0.values,
                                        &h.1,
                                        c * width,
                                        &mut rows,
                                    );
                                } else {
                                    grouped_strip(
                                        m,
                                        &w.scales,
                                        &w.codes,
                                        &h.0,
                                        t0_idx,
                                        &mut rows[..n],
                                    );
                                }
                            }
                            black_box(&out);
                        }
                        if i > 0 {
                            let us = t0.elapsed().as_secs_f64() * 2e5;
                            match arm {
                                0 => rust_us.push(us),
                                1 => strip_us.push(us),
                                _ => asm_us.push(us),
                            }
                        }
                    }
                }
                for v in [&mut rust_us, &mut strip_us, &mut asm_us] {
                    v.sort_by(f64::total_cmp);
                }
                let r = rust_us[rust_us.len() / 2];
                let s = strip_us[strip_us.len() / 2];
                let a = asm_us[asm_us.len() / 2];
                println!(
                    "W2 z={z}% M={n}: rust_grouped={r:.1} us strip={s:.1} us asm_grouped={a:.1} us (vs rust {:.2}x, vs strip {:.2}x)",
                    r / a,
                    s / a
                );
            }
        }
    }

    #[test]
    fn decode_strips_bitwise() {
        const K: usize = 128;
        for m in [32, 64, 96, 128, 256, 288, 768] {
            let mut raw = weights(K, m);
            // Include subnormals and finite +/- 2^127 weights. Overflow
            // on active lanes gives both infinities and opposing infinities
            // (NaN), without making the dense reference evaluate inf * 0.
            for (i, row) in raw
                .as_chunks_mut::<{ K / 32 * 17 }>()
                .0
                .iter_mut()
                .enumerate()
            {
                for b in row.as_chunks_mut::<17>().0 {
                    match i % 32 {
                        0 | 1 => b[0] = (i % 32) as u8,
                        2 | 3 => {
                            b[0] = 255;
                            b[1..].fill(if i % 32 == 2 { 0x11 } else { 0x19 });
                        }
                        _ => (),
                    }
                }
            }
            let packed = PackedW2::pack(&raw, K, m).unwrap();
            let (sc, codes) = (&packed.scales, &packed.codes);
            for n in [1, 2, 4, 8] {
                const SINGLE: usize = 101;
                const ALTERNATING: usize = 102;
                for z in [
                    0,
                    1,
                    10,
                    15,
                    25,
                    50,
                    75,
                    85,
                    90,
                    99,
                    100,
                    SINGLE,
                    ALTERNATING,
                ] {
                    let inputs: Vec<_> = (0..n)
                        .map(|l| {
                            let mut a = acts(K, z.min(100));
                            match z {
                                SINGLE => a[(l * 17 + 31) % K] = 1.,
                                ALTERNATING => {
                                    a = acts(K, 0);
                                    for block in a.chunks_mut(32).skip(l % 2).step_by(2) {
                                        block.fill(0.);
                                    }
                                }
                                _ => a.rotate_left(l * 7),
                            }
                            a
                        })
                        .collect();
                    let masks: Vec<_> = inputs
                        .iter()
                        .flat_map(|a| a.chunks(32).map(activity))
                        .collect();
                    let mut expected = vec![vec![0.; m]; n];
                    for (a, dense) in inputs.iter().zip(&mut expected) {
                        dense_w2(&raw, a, dense).unwrap();
                    }
                    for experts in [1, 2, 3, 10] {
                        let width = strip_width(experts);
                        let mut got = vec![vec![f32::NAN; m]; n];
                        for (i, mut rows) in chunks(&mut got, width).enumerate() {
                            strip_rows(m, sc, codes, &inputs, &masks, i * width, &mut rows);
                        }
                        for (dense, row) in expected.iter().zip(got) {
                            if z == 0 {
                                assert!(dense[2].is_infinite() && dense[3].is_nan());
                            }
                            for i in 0..m {
                                assert_eq!(
                                    row[i].to_bits(),
                                    dense[i].to_bits(),
                                    "dense {m}/{n}/{z}/{experts}/{i}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn every_scale_bitwise() {
        for base in (0..256).step_by(32) {
            let bytes = std::array::from_fn(|i| (base + i) as u8);
            assert_eq!(
                neon::expand(&bytes).map(f32::to_bits),
                bytes.map(scale).map(f32::to_bits)
            );
        }
    }
    #[test]
    fn sparse_bitwise() {
        assert_eq!(squared_relu(-3.), 0.);
        assert_eq!(squared_relu(1e6), 256.);
        for (k, m) in [(39, 64), (4096, 768)] {
            let w = weights(k, m);
            let packed = PackedW2::pack(&w, k, m).unwrap();
            for zeros in [0, 50, 80, 90, 100] {
                let x = acts(k, zeros);
                let mut a = vec![0.; m];
                let mut b = a.clone();
                dense_w2(&w, &x, &mut a).unwrap();
                packed.apply(&x, &mut b).unwrap();
                assert!(a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }
    #[test]
    #[ignore = "release microbenchmark, parallel warm expert"]
    fn bench_wide() {
        let s = crate::Shape {
            latent: 768,
            hidden: 4096,
            ..crate::NANO
        };
        let mut up = weights(s.latent, s.hidden);
        // A negative bias on the first block gives about 86% zeros,
        // with different active columns for each token.
        for row in up.as_chunks_mut::<{ 24 * 17 }>().0 {
            row[0] = 127;
            row[1..17].fill(0xbb);
        }
        let mut down = weights(s.hidden, s.latent);
        PackedW2::pack(&down, s.hidden, s.latent)
            .unwrap()
            .store(&mut down);
        let mut seed = 71u32;
        let x: crate::Batch = (0..365)
            .map(|_| {
                (0..768)
                    .map(|j| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        if j < 32 {
                            0.732
                        } else {
                            seed as i32 as f32 / i32::MAX as f32
                        }
                    })
                    .collect()
            })
            .collect();
        let inputs: Vec<_> = x.iter().map(|v| Input::new(v, true)).collect();
        let refs: Vec<_> = inputs.iter().collect();
        for n in [17, 64, 128, 365] {
            let (_, zeros) = expert(&up, &down, &refs[..n], s);
            let mut decode = [0; 21];
            let mut act = decode;
            for (d, a) in decode.iter_mut().zip(&mut act) {
                let mut stats = crate::stats::Stats::default();
                std::hint::black_box(timed_expert(&up, &down, &refs[..n], s, &mut stats));
                *d = stats.expert_decode_ns / n as u128;
                *a = stats.expert_act_ns / n as u128;
            }
            decode.sort_unstable();
            act.sort_unstable();
            println!(
                "R={n} zeros={:.2}% per row expert_decode_ns={} expert_act_ns={}",
                zeros as f64 * 100. / (s.hidden * n) as f64,
                decode[10],
                act[10]
            );
        }
    }

    #[test]
    #[ignore = "release microbenchmark, single thread, warm expert"]
    fn bench_expert() {
        use std::{hint::black_box, time::Instant};
        fn measure(name: &str, bytes: usize, mut f: impl FnMut()) {
            for _ in 0..5 {
                f()
            }
            let mut samples = [0.; 41];
            for time in &mut samples {
                let start = Instant::now();
                f();
                *time = start.elapsed().as_secs_f64();
            }
            samples.sort_by(f64::total_cmp);
            let t = samples[20];
            println!(
                "{name}: {:.4} ms, {:.3} GB/s",
                t * 1e3,
                bytes as f64 / t / 1e9
            );
        }
        let w = weights(768, 4096);
        let mut temp = vec![0.; 4096];
        let bytes: Vec<_> = (0..768).map(|i| i as i8).collect();
        measure("w1 i8 inputs", w.len(), || {
            gemv_i8(black_box(&w), &bytes, &[0.125; 24], black_box(&mut temp)).unwrap()
        });
        let x = acts(768, 0);
        // Include activation and weight packing in the crossover measurement.
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("i8mm") {
            let input = Input::new(&x, true);
            for n in [1, 2, 4, 6, 8, 9, 12, 16, 80] {
                let inputs = vec![&input; n];
                let mut rows = vec![vec![0.; 4096]; n];
                let mut dst: Vec<_> = rows.iter_mut().map(Vec::as_mut_slice).collect();
                measure(&format!("w1 SDOT M={n}"), w.len(), || {
                    for (r, d) in inputs.chunks(8).zip(dst.chunks_mut(8)) {
                        up_rows(black_box(&w), 24 * 17, r, black_box(d));
                    }
                });
                if n > GROUP {
                    measure(&format!("w1 SMMLA repeated panels M={n}"), w.len(), || {
                        for (r, d) in inputs.chunks(GROUP).zip(dst.chunks_mut(GROUP)) {
                            dense_up(black_box(&w), 24 * 17, &pack_inputs(r), black_box(d));
                        }
                    });
                }
                measure(&format!("w1 SMMLA M={n}"), w.len(), || {
                    dense_up(
                        black_box(&w),
                        24 * 17,
                        &pack_inputs(&inputs),
                        black_box(&mut dst),
                    );
                });
            }
        }
        let mut hidden = vec![0.; 4096];
        measure("w1", w.len(), || {
            gemv(black_box(&w), &x, black_box(&mut hidden)).unwrap()
        });
        let packed = PackedW2::pack(&weights(4096, 768), 4096, 768).unwrap();
        let mut y = vec![0.; 768];
        for z in [0, 50, 80, 90] {
            let a = acts(4096, z);
            let bytes = a.iter().filter(|&&v| v != 0.).count() * 384
                + a.chunks(32).filter(|b| b.iter().any(|&v| v != 0.)).count() * 768;
            measure(&format!("w2 {z}%"), bytes, || {
                packed.apply(black_box(&a), black_box(&mut y)).unwrap()
            });
        }
    }
}
