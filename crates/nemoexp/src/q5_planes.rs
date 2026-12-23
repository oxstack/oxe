//! Progressive `4+1` exact Q5Had planes for `0-ULP` greedy `lm_head` screening.
//!
//! Splits each signed 5-bit Q5Had weight `q ∈ [-15, 15]` into:
//! - `hi`: `u = (q + 16) >> 1 ∈ [0, 15]` (4-row interleaved 72 B/block tile, exact same
//!   nibble layout as `q4.S`! `453.0 MB` at `262,144 × 3,072`)
//! - `b0`: `q & 1 ∈ {0, 1}` (row-major 4 B/block = `384 B` = 6×64 B cache lines/row,
//!   `100.6 MB` at `262,144 × 3,072`)
//!
//! Identity: `q == 2 * (u - 8) + b0` identically for every weight.
//! Total weight bytes: `18 + 4 = 22 B/32 weights` (zero weight overhead vs packed Q5Had),
//! plus `1.05 MB` for per-row `err1_l2` upper bounds.
//!
//! Why `4+1` beats `3+1+1` on physical Oryon:
//! - `hi` unpack is just `and #15` + `ushr #4` (8 ops vs 23 ops for 3-bit sign-extended planes),
//!   running faster than `nemo_q5_1` even on 1T physical Oryon!
//! - Exact L2 residual bound `||r_1||_2 / ||w||_2 ≈ 0.0806` (tighter than `Q6_K` `plane_head`
//!   `0.0921`, which pruned `99.83%` of rows on real Qwen4 `lm_head`!), skipping `100.6 MB` of
//!   `b0` reads even on low-confidence tokens (`cos >= 0.10`).
//! - Guarantees exact `0-ULP` `(best_id, best_score)` matching `q5::scalar` and `winner()`.

use crate::{q8::Block, Batch};
use half::f16;
use rayon::prelude::*;

pub(crate) const HI_TILE: usize = 72; // 4 rows * 18 B/block (8 B f16 scales + 64 B nibbles)
pub(crate) const BIT_BYTES: usize = 4; // 1 row * 4 B/block
const MAX_SCALE_OK: f32 = 1e15;
const SUBNORMAL_SLACK: f32 = 1024.0 * f32::MIN_POSITIVE;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Act41 {
    x: [i8; 32],
    half_scale: f32,
    bias: i32,
}
const _: () = assert!(size_of::<Act41>() == 40);

impl Act41 {
    fn from_block(b: &Block) -> Self {
        let sum_x: i32 = b.values.iter().map(|&v| i32::from(v)).sum();
        Self {
            x: b.values,
            half_scale: 0.5 * b.scale,
            bias: -31 * sum_x,
        }
    }
}

// Every discarded bit has the same absolute weight within a K32 block.
// Hence |r.x| <= sum_b |d_b|/2 * ||x_b||_1. Applying Cauchy-Schwarz
// across blocks gives ||r||_2 * sqrt(sum_b ||x_b||_1^2 / 32).
// Keep the original FP32 rounding allowance: |w_i| <= 32 |r_i|,
// so gamma*(||w||+||r||) <= 33*gamma*||r||. Take the tighter of
// the original and blockwise bounds. Both use the same stored err1_l2.
fn x_l2_upper(blocks: &[Block]) -> Option<(f32, f64)> {
    let mut sq = 0.0f64;
    let mut grouped = 0.0f64;
    for b in blocks {
        if !b.scale.is_finite() || b.scale.abs() > MAX_SCALE_OK {
            return None;
        }
        let s = f64::from(b.scale);
        let bsq: i64 = b.values.iter().map(|&v| i64::from(v) * i64::from(v)).sum();
        sq += s * s * bsq as f64;
        let l1: i32 = b.values.iter().map(|&v| i32::from(v).abs()).sum();
        grouped += s * s * f64::from(l1 * l1) / 32.;
    }
    if !sq.is_finite() {
        return None;
    }
    if sq == 0. {
        return Some((0., 0.));
    }
    let gamma = (2 * blocks.len() + 8) as f64 * f64::from(f32::EPSILON);
    let rounding = 33. * gamma * sq.sqrt();
    let root = sq.sqrt().min(grouped.sqrt() + rounding) as f32;
    root.is_finite()
        .then(|| ((root * (1.0 + 4.0 * f32::EPSILON)).next_up(), rounding))
}

// On a weak cutoff read only the contiguous residual bits. If s_b is
// the vector of 32 signs for block b, its correction is d_b (s_b.x_b)/2.
// Cauchy-Schwarz gives the same bound as above with ||x_b||_1 replaced
// by |s_b.x_b|. Keep the original rounding allowance even for exact
// cancellation. The integer dot is at most 4096 in absolute value.
#[cfg(nemo_block_asm)]
#[target_feature(enable = "dotprod")]
unsafe fn signed_bound(bits: &[u8], x: &[Block], rounding: f64) -> f32 {
    use std::arch::aarch64::*;
    debug_assert_eq!(bits.len(), x.len() * 4);
    // Each bit position applies to four consecutive activation bytes.
    let masks = [0x01010101, 0x02020202, 0x04040404, 0x08080808];
    // SAFETY: four initialized u32 lanes.
    let lo = vreinterpretq_u8_u32(unsafe { vld1q_u32(masks.as_ptr()) });
    let hi = vshlq_n_u8::<4>(lo);
    let mut squares = 0.;
    for (&word, b) in bits.as_chunks::<4>().0.iter().zip(x) {
        let v = vreinterpretq_u8_u32(vdupq_n_u32(u32::from_le_bytes(word)));
        // Reversing all signs leaves the square unchanged.
        let signs = |m| vreinterpretq_s8_u8(vorrq_u8(vtstq_u8(v, m), vdupq_n_u8(1)));
        // SAFETY: the block owns exactly 32 contiguous activation bytes.
        let (a, c) = unsafe {
            (
                vld1q_s8(b.values.as_ptr()),
                vld1q_s8(b.values[16..].as_ptr()),
            )
        };
        let dot = vdotq_s32(vdupq_n_s32(0), signs(lo), a);
        let d = f64::from(vaddvq_s32(vdotq_s32(dot, signs(hi), c))) * f64::from(b.scale);
        squares += d * d;
    }
    let upper = ((squares / 32.).sqrt() + rounding) as f32;
    (upper * (1. + 4. * f32::EPSILON)).next_up()
}

pub(crate) struct Q5Planes {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    /// Interleaved 4-row tiles: `[rows / 4][k][72]` (8 B f16 scales + 64 B q4-layout nibbles).
    pub(crate) hi: Vec<u8>,
    /// Row-major bit-0 plane: `[rows][k][4]`.
    pub(crate) b0: Vec<u8>,
    /// Exact upper bound on `||r_1||_2 + gamma*(||w||_2 + ||r_1||_2)` per row.
    pub(crate) err1_l2: Vec<f32>,
}

impl Q5Planes {
    /// Convert interleaved Q5Had data (`4 * 22 = 88 B` per 4-row tile) into `4+1` planes.
    pub(crate) fn from_interleaved_q5(data: &[u8], rows: usize, cols: usize) -> Self {
        assert!(rows.is_multiple_of(4) && cols.is_multiple_of(32));
        let k = cols / 32;
        assert_eq!(data.len(), rows * k * crate::q5::BYTES);
        let groups = rows / 4;
        let gamma = f64::from((2 * k + 8) as f32 * f32::EPSILON);
        let mut hi = vec![0u8; groups * k * HI_TILE];
        let mut b0 = vec![0u8; rows * k * BIT_BYTES];
        let mut err1_l2 = vec![0.0f32; rows];

        hi.par_chunks_exact_mut(k * HI_TILE)
            .zip(b0.par_chunks_exact_mut(4 * k * BIT_BYTES))
            .zip(err1_l2.par_chunks_exact_mut(4))
            .enumerate()
            .for_each(|(g, ((hi_g, b0_g), e1_g))| {
                let src_g = &data[g * 4 * k * crate::q5::BYTES..][..4 * k * crate::q5::BYTES];
                let mut sqw = [0.0f64; 4];
                let mut sq1 = [0.0f64; 4];
                for j in 0..k {
                    let t = &src_g[j * 88..][..88];
                    let dst = &mut hi_g[j * HI_TILE..][..HI_TILE];
                    dst[..8].copy_from_slice(&t[..8]);
                    let signs = &t[8..24];
                    let codes = &t[24..88];
                    for r in 0..4 {
                        let d32 = f16::from_le_bytes([t[2 * r], t[2 * r + 1]]).to_f32();
                        let d = f64::from(d32);
                        let mut b0_row = [0u8; 4];
                        let mut bw = 0.0f64;
                        for i in 0..32 {
                            let gr = i % 4;
                            let q_lane = i / 4;
                            let lo = (codes[i % 16 / 4 * 16 + 4 * r + gr] >> (4 * (i / 16))) & 15;
                            let sign = (signs[4 * r + gr] >> q_lane) & 1;
                            let q = i32::from(lo) - 16 * i32::from(sign);
                            let v = (q + 16) as u8;
                            let u = v >> 1;
                            let bit0 = v & 1;
                            b0_row[gr] |= bit0 << q_lane;
                            let pos = 8 + (i % 16 / 4) * 16 + 4 * r + gr;
                            dst[pos] |= u << (4 * (i / 16));
                            let qf = f64::from(q);
                            bw += qf * qf;
                        }
                        if d32.is_finite() && d32.abs() <= MAX_SCALE_OK {
                            sqw[r] += d * d * bw;
                            // Exact: every coordinate has |b0 - 0.5| == 0.5 => sum e^2 == 32 * 0.25 == 8.0.
                            sq1[r] += d * d * 8.0;
                        } else {
                            sqw[r] = f64::INFINITY;
                            sq1[r] = f64::INFINITY;
                        }
                        b0_g[(r * k + j) * 4..][..4].copy_from_slice(&b0_row);
                    }
                }
                for r in 0..4 {
                    e1_g[r] = if sq1[r].is_finite() && sqw[r].is_finite() {
                        let rn = sq1[r].sqrt();
                        let wn = sqw[r].sqrt();
                        let f = (rn + gamma * (wn + rn)) as f32;
                        if f.is_finite() {
                            (f * (1.0 + 4.0 * f32::EPSILON)).next_up()
                        } else {
                            f32::INFINITY
                        }
                    } else {
                        f32::INFINITY
                    };
                }
            });

        Self {
            rows,
            cols,
            hi,
            b0,
            err1_l2,
        }
    }

    #[inline]
    fn hi_dot_scalar_tile(&self, tile: usize, act: &[Act41], out: &mut [f32; 4]) {
        let k = self.cols / 32;
        let base = &self.hi[tile * k * HI_TILE..][..k * HI_TILE];
        *out = [0.0; 4];
        for (j, a) in act.iter().enumerate() {
            let t = &base[j * HI_TILE..][..HI_TILE];
            for r in 0..4 {
                let d = f16::from_le_bytes([t[2 * r], t[2 * r + 1]]).to_f32();
                let mut dot_u = 0i32;
                for i in 0..16 {
                    let byte = t[8 + i / 4 * 16 + r * 4 + i % 4];
                    dot_u += i32::from(byte & 15) * i32::from(a.x[i])
                        + i32::from(byte >> 4) * i32::from(a.x[i + 16]);
                }
                out[r] += (4 * dot_u + a.bias) as f32 * (d * a.half_scale);
            }
        }
    }

    #[inline]
    fn exact_tile_m1(&self, tile: usize, x: &[Block], out: &mut [f32; 4]) {
        #[cfg(nemo_block_asm)]
        if crate::q8::use_dotprod() && !x.is_empty() {
            unsafe extern "C" {
                fn nemo_q5_41_exact_tile_m1(
                    hi: *const u8,
                    b0: *const u8,
                    x: *const Block,
                    k: usize,
                    out: *mut f32,
                );
            }
            let k = self.cols / 32;
            unsafe {
                nemo_q5_41_exact_tile_m1(
                    self.hi[tile * k * HI_TILE..].as_ptr(),
                    self.b0[tile * 4 * k * BIT_BYTES..].as_ptr(),
                    x.as_ptr(),
                    k,
                    out.as_mut_ptr(),
                );
            }
            return;
        }
        for (r, y) in out.iter_mut().enumerate() {
            *y = self.row_dot_exact(tile * 4 + r, x);
        }
    }

    #[inline]
    fn row_dot_exact(&self, row: usize, x: &[Block]) -> f32 {
        let k = self.cols / 32;
        let tile = row / 4;
        let r = row % 4;
        let hi_base = &self.hi[tile * k * HI_TILE..][..k * HI_TILE];
        let b0_row = &self.b0[row * k * BIT_BYTES..][..k * BIT_BYTES];
        let mut sum = 0.0f32;
        for (j, bx) in x.iter().enumerate() {
            let t = &hi_base[j * HI_TILE..][..HI_TILE];
            let d = f16::from_le_bytes([t[2 * r], t[2 * r + 1]]).to_f32();
            let b0 = &b0_row[j * 4..][..4];
            let mut dot = 0i32;
            for i in 0..32 {
                let gr = i % 4;
                let q_lane = i / 4;
                let u = (t[8 + i % 16 / 4 * 16 + r * 4 + gr] >> (4 * (i / 16))) & 15;
                let bit0 = (b0[gr] >> q_lane) & 1;
                let q = 2 * (i32::from(u) - 8) + i32::from(bit0);
                dot += q * i32::from(bx.values[i]);
            }
            sum += dot as f32 * (d * bx.scale);
        }
        sum
    }

    pub(crate) fn unpack_row(&self, row: usize, dst: &mut [f32]) {
        let k = self.cols / 32;
        let tile = row / 4;
        let r = row % 4;
        let hi_base = &self.hi[tile * k * HI_TILE..][..k * HI_TILE];
        let b0_row = &self.b0[row * k * BIT_BYTES..][..k * BIT_BYTES];
        for (j, out) in dst.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            let t = &hi_base[j * HI_TILE..][..HI_TILE];
            let d = f16::from_le_bytes([t[2 * r], t[2 * r + 1]]).to_f32();
            let b0 = &b0_row[j * 4..][..4];
            for (i, v) in out.iter_mut().enumerate() {
                let gr = i % 4;
                let q_lane = i / 4;
                let u = (t[8 + i % 16 / 4 * 16 + r * 4 + gr] >> (4 * (i / 16))) & 15;
                let bit0 = (b0[gr] >> q_lane) & 1;
                let q = 2 * (i32::from(u) - 8) + i32::from(bit0);
                *v = q as f32 * d;
            }
        }
    }

    #[inline]
    fn exact_tile_4(&self, tile: usize, ptrs: [*const Block; 4], out: &mut [[f32; 4]; 4]) {
        #[cfg(nemo_block_asm)]
        if crate::q8::use_dotprod() && self.cols > 0 {
            unsafe extern "C" {
                fn nemo_q5_41_4(
                    hi: *const u8,
                    b0: *const u8,
                    x: *const *const Block,
                    k: usize,
                    dst: *mut f32,
                );
            }
            let k = self.cols / 32;
            unsafe {
                nemo_q5_41_4(
                    self.hi[tile * k * HI_TILE..].as_ptr(),
                    self.b0[tile * 4 * k * BIT_BYTES..].as_ptr(),
                    ptrs.as_ptr(),
                    k,
                    out.as_mut_ptr().cast(),
                );
            }
            return;
        }
        for (r, dst) in out.iter_mut().enumerate() {
            for (y, &ptr) in dst.iter_mut().zip(&ptrs) {
                let bx = unsafe { std::slice::from_raw_parts(ptr, self.cols / 32) };
                *y = self.row_dot_exact(tile * 4 + r, bx);
            }
        }
    }

    #[inline]
    fn exact_tile_8(&self, tile: usize, ptrs: [*const Block; 8], out: &mut [[f32; 8]; 4]) {
        #[cfg(nemo_block_asm)]
        if crate::q8::use_dotprod() && self.cols > 0 {
            unsafe extern "C" {
                fn nemo_q5_41_8(
                    hi: *const u8,
                    b0: *const u8,
                    x: *const *const Block,
                    k: usize,
                    dst: *mut f32,
                );
            }
            let k = self.cols / 32;
            unsafe {
                nemo_q5_41_8(
                    self.hi[tile * k * HI_TILE..].as_ptr(),
                    self.b0[tile * 4 * k * BIT_BYTES..].as_ptr(),
                    ptrs.as_ptr(),
                    k,
                    out.as_mut_ptr().cast(),
                );
            }
            return;
        }
        for (r, dst) in out.iter_mut().enumerate() {
            for (y, &ptr) in dst.iter_mut().zip(&ptrs) {
                let bx = unsafe { std::slice::from_raw_parts(ptr, self.cols / 32) };
                *y = self.row_dot_exact(tile * 4 + r, bx);
            }
        }
    }

    /// Vectorized multi-lane 4-row tile projection for any `width >= 1` using `nemo_q5_41_8`,
    /// `nemo_q5_41_4`, and `nemo_q5_41_exact_tile_m1` (zero extra weight RAM, zero scalar fallback
    /// on aligned 4-row tiles).
    fn exact_tile_lanes(&self, tile: usize, blocks: &[Block], width: usize, dst: &mut [f32]) {
        let k = self.cols / 32;
        let mut lane = 0;
        while lane < width {
            let rem = width - lane;
            if rem >= 8 {
                let ptrs = std::array::from_fn(|i| blocks[(lane + i) * k..].as_ptr());
                let mut out = [[0.0f32; 8]; 4];
                self.exact_tile_8(tile, ptrs, &mut out);
                for (r, vals) in out.iter().enumerate() {
                    dst[r * width + lane..][..8].copy_from_slice(vals);
                }
                lane += 8;
            } else if rem == 1 {
                let mut out = [0.0f32; 4];
                self.exact_tile_m1(tile, &blocks[lane * k..][..k], &mut out);
                for (r, &v) in out.iter().enumerate() {
                    dst[r * width + lane] = v;
                }
                lane += 1;
            } else if rem <= 4 {
                let last = width - 1;
                let ptrs = std::array::from_fn(|i| blocks[(lane + i).min(last) * k..].as_ptr());
                let mut out = [[0.0f32; 4]; 4];
                self.exact_tile_4(tile, ptrs, &mut out);
                for (r, vals) in out.iter().enumerate() {
                    dst[r * width + lane..][..rem].copy_from_slice(&vals[..rem]);
                }
                lane += rem;
            } else {
                let last = width - 1;
                let ptrs = std::array::from_fn(|i| blocks[(lane + i).min(last) * k..].as_ptr());
                let mut out = [[0.0f32; 8]; 4];
                self.exact_tile_8(tile, ptrs, &mut out);
                for (r, vals) in out.iter().enumerate() {
                    dst[r * width + lane..][..rem].copy_from_slice(&vals[..rem]);
                }
                lane += rem;
            }
        }
    }

    pub(crate) fn project_exact(
        &self,
        blocks: &[Block],
        rows: usize,
        buffers: &mut crate::weights::Buffers,
    ) -> Batch {
        let rows = rows.min(self.rows);
        let k = self.cols / 32;
        let width = blocks.len() / k;
        let mut flat = buffers.output(width, rows);
        let full = rows / 4 * 4;
        #[cfg(all(target_arch = "aarch64", nemo_q4_asm))]
        // On Oryon a padded p4 beats SDOT for five through seven lanes.
        // Keep narrow remainders on the existing m1/m4 tile path.
        let paired = width >= 5
            && matches!(width % 8, 0 | 5..=7)
            && std::arch::is_aarch64_feature_detected!("i8mm");
        #[cfg(not(all(target_arch = "aarch64", nemo_q4_asm)))]
        let paired = false;
        if paired {
            #[cfg(all(target_arch = "aarch64", nemo_q4_asm))]
            crate::q4::i8mm::planes8(blocks, k, &self.hi, &self.b0, &mut flat[..full * width]);
        } else if width == 1 {
            crate::dispatch::chunks(&mut flat[..full], 4, 64, |t, dst| {
                self.exact_tile_m1(t, blocks, dst.try_into().unwrap());
            });
        } else if width > 0 {
            crate::dispatch::chunks(&mut flat[..full * width], 4 * width, 64, |t, dst| {
                self.exact_tile_lanes(t, blocks, width, dst);
            });
        }
        for r in full..rows {
            for lane in 0..width {
                flat[r * width + lane] = self.row_dot_exact(r, &blocks[lane * k..][..k]);
            }
        }
        buffers.finish(flat, width)
    }

    pub(crate) fn tile_exact<const B: usize>(
        &self,
        inputs: [&[Block]; B],
        offset: usize,
        dst: &mut [[f32; B]],
    ) {
        if dst.len() == 4 && offset.is_multiple_of(4) && B > 0 {
            let tile = offset / 4;
            if B == 1 {
                let mut out = [0.0f32; 4];
                self.exact_tile_m1(tile, inputs[0], &mut out);
                for (row, v) in dst.iter_mut().zip(out) {
                    row[0] = v;
                }
                return;
            }
            let mut lane = 0;
            while lane < B {
                let rem = B - lane;
                if rem <= 4 {
                    let last = B - 1;
                    let ptrs = std::array::from_fn(|i| inputs[(lane + i).min(last)].as_ptr());
                    let mut out = [[0.0f32; 4]; 4];
                    self.exact_tile_4(tile, ptrs, &mut out);
                    for (row, vals) in dst.iter_mut().zip(&out) {
                        row[lane..lane + rem].copy_from_slice(&vals[..rem]);
                    }
                    lane += rem;
                } else {
                    let take = rem.min(8);
                    let last = B - 1;
                    let ptrs = std::array::from_fn(|i| inputs[(lane + i).min(last)].as_ptr());
                    let mut out = [[0.0f32; 8]; 4];
                    self.exact_tile_8(tile, ptrs, &mut out);
                    for (row, vals) in dst.iter_mut().zip(&out) {
                        row[lane..lane + take].copy_from_slice(&vals[..take]);
                    }
                    lane += take;
                }
            }
            return;
        }
        for (j, out) in dst.iter_mut().enumerate() {
            for (lane, y) in out.iter_mut().enumerate() {
                *y = self.row_dot_exact(offset + j, inputs[lane]);
            }
        }
    }

    /// Exact `0-ULP` `4+1` argmax screen for `M=1` (merged partition seeds).
    /// Returns `(best_id, best_score)` and `b0_rows_evaluated`.
    pub(crate) fn argmax_m1(
        &self,
        blocks: &[Block],
        rows: usize,
        top_k: usize,
    ) -> ((u32, f32), u64) {
        let (mut res, b0) = self.argmax_batch(blocks, rows, top_k);
        (res.pop().unwrap_or((0, 0.0)), b0)
    }

    /// Exact `0-ULP` `4+1` argmax screen for `B = blocks.len() / k` tokens.
    /// Returns `(winners, b0_rows_evaluated)`.
    pub(crate) fn argmax_batch(
        &self,
        blocks: &[Block],
        rows: usize,
        top_k: usize,
    ) -> (Vec<(u32, f32)>, u64) {
        let rows = rows.min(self.rows);
        let k = self.cols / 32;
        let width = blocks.len() / k;
        if rows == 0 {
            return (vec![(0, 0.0); width], 0);
        }
        let full_tiles = rows / 4;
        let n_hi = full_tiles * 4;
        let x_l2: Vec<_> = blocks.chunks_exact(k).map(x_l2_upper).collect();

        if x_l2.iter().all(|&v| v == Some((0., 0.)))
            && self.err1_l2[..rows].iter().all(|e| e.is_finite())
        {
            return (vec![(0, 0.); width], 0);
        }
        if full_tiles == 0 || x_l2.iter().any(Option::is_none) {
            let full = self.project_exact(blocks, rows, &mut Default::default());
            let out = full
                .iter()
                .map(|row| {
                    if !crate::engine::finite_row(row) {
                        return (0, f32::NAN);
                    }
                    let id = crate::engine::winner_row(row);
                    (id, row[id as usize])
                })
                .collect();
            return (out, rows as u64);
        }

        // Each lane uses contiguous midpoints so the native scan applies
        // to every width and scratch stays bounded by one vocabulary.
        type Seed = (f32, usize);
        const EMPTY: Seed = (f32::NEG_INFINITY, usize::MAX);
        #[derive(Default)]
        struct Partition {
            seeds: [Seed; 8],
            list: Vec<usize>,
            scores: Vec<[f32; 4]>,
            best: Seed,
            count: u64,
        }
        type Work = (Vec<f32>, Vec<Partition>, Vec<Act41>);
        thread_local! {
            static WORK: std::cell::RefCell<Work> = const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
        }
        let per_tiles = full_tiles.div_ceil(crate::dispatch::workers().max(1));
        let mut results = Vec::with_capacity(width);
        let mut total_b0 = 0;
        #[cfg(nemo_block_asm)]
        let use_asm = crate::q8::use_dotprod();
        #[cfg(not(nemo_block_asm))]
        let use_asm = false;
        WORK.with(|cell| {
            let (mids, parts, acts) = &mut *cell.borrow_mut();
            mids.resize(n_hi, 0.);
            parts.resize_with(full_tiles.div_ceil(per_tiles), Partition::default);
            for (bx, l2) in blocks.chunks_exact(k).zip(x_l2) {
                let (l2, _rounding) = l2.unwrap();
                acts.clear();
                acts.extend(bx.iter().map(Act41::from_block));
                crate::dispatch::chunks_pair(mids, parts, (per_tiles * 4, 1), 1, |ci, md, part| {
                    let tiles = md.len() / 4;
                    let t_start = ci * per_tiles;
                    if use_asm {
                        #[cfg(nemo_block_asm)]
                        // SAFETY: each partition covers complete four-row tiles and k activations.
                        unsafe {
                            unsafe extern "C" {
                                fn nemo_q5_41_hi_m1_tiles(
                                    hi: *const u8,
                                    act: *const Act41,
                                    k: usize,
                                    out: *mut f32,
                                    tiles: usize,
                                );
                            }
                            nemo_q5_41_hi_m1_tiles(
                                self.hi[t_start * k * HI_TILE..].as_ptr(),
                                acts.as_ptr(),
                                k,
                                md.as_mut_ptr(),
                                tiles,
                            );
                        }
                    } else {
                        for t in 0..tiles {
                            let mut out = [0.0f32; 4];
                            self.hi_dot_scalar_tile(t_start + t, acts, &mut out);
                            md[t * 4..t * 4 + 4].copy_from_slice(&out);
                        }
                    }

                    let mut top = [EMPTY; 8];
                    for (i, &score) in md.iter().enumerate() {
                        // Reject the common case before the fixed compare/select network.
                        if score <= top[7].0 {
                            continue;
                        }
                        let mut entry = (score, t_start * 4 + i);
                        for slot in &mut top {
                            let swap = entry.0 > slot.0;
                            let old = *slot;
                            *slot = if swap { entry } else { old };
                            entry = if swap { old } else { entry };
                        }
                    }
                    part[0].seeds = top;
                });
                let mut top = [EMPTY; 32];
                let cap = top_k.clamp(16, 32);
                for seed in parts
                    .iter()
                    .flat_map(|p| p.seeds)
                    .filter(|s| s.1 != usize::MAX)
                {
                    let pos = top[..cap].partition_point(|s| s.0 >= seed.0);
                    if pos < cap {
                        top.copy_within(pos..cap - 1, pos + 1);
                        top[pos] = seed;
                    }
                }
                let mut best = EMPTY;
                let update = |best: &mut Seed, s: f32, id: usize| {
                    if s.is_nan() || s > best.0 || (s == best.0 && id < best.1) {
                        *best = (s, id);
                    }
                };
                for &(_, id) in top[..cap].iter().take_while(|s| s.1 != usize::MAX) {
                    let mut scores = [0.; 4];
                    self.exact_tile_m1(id / 4, bx, &mut scores);
                    total_b0 += 4;
                    for (r, s) in scores.into_iter().enumerate() {
                        update(&mut best, s, id / 4 * 4 + r);
                    }
                }
                for id in n_hi..rows {
                    update(&mut best, self.row_dot_exact(id, bx), id);
                    total_b0 += 1;
                }
                let cutoff = best.0;
                crate::dispatch::chunks(parts, 1, 1, |ci, part| {
                    let p = &mut part[0];
                    p.list.clear();
                    p.best = EMPTY;
                    p.count = 0;
                    let start = ci * per_tiles;
                    for t in start..(start + per_tiles).min(full_tiles) {
                        let mut mask = 0usize;
                        for r in 0..4 {
                            let id = t * 4 + r;
                            let u = mids[id] + self.err1_l2[id] * l2 + SUBNORMAL_SLACK;
                            mask |= usize::from(!u.is_finite() || u >= cutoff) << r;
                        }
                        if mask != 0 {
                            p.list.push(t * 16 + mask);
                        }
                    }
                    #[cfg(nemo_block_asm)]
                    if use_asm && p.list.len() > 16 {
                        p.list.retain_mut(|entry| {
                            let tile = *entry / 16;
                            let mut mask = *entry % 16;
                            p.count += u64::from(mask.count_ones());
                            for r in 0..4 {
                                if mask & (1 << r) == 0 {
                                    continue;
                                }
                                let id = tile * 4 + r;
                                let bits = &self.b0[id * k * 4..][..k * 4];
                                // SAFETY: runtime dotprod check and exactly four bytes per block.
                                let refined = unsafe { signed_bound(bits, bx, _rounding) };
                                let u = mids[id] + self.err1_l2[id] * refined + SUBNORMAL_SLACK;
                                if u.is_finite() && u < cutoff {
                                    mask &= !(1 << r);
                                }
                            }
                            *entry = tile * 16 + mask;
                            mask != 0
                        });
                    }
                    if p.list.is_empty() {
                        return;
                    }
                    p.scores.resize(p.list.len(), [0.; 4]);
                    #[cfg(nemo_block_asm)]
                    if use_asm {
                        unsafe extern "C" {
                            fn nemo_q5_41_exact_list(
                                hi: *const u8,
                                b0: *const u8,
                                x: *const Block,
                                k: usize,
                                out: *mut [f32; 4],
                                list: *const usize,
                                n: usize,
                            );
                        }
                        // SAFETY: every entry indexes a complete four-row tile.
                        // The kernel writes one four-float slot per entry or
                        // just its singleton lane, consumed under the same mask.
                        unsafe {
                            nemo_q5_41_exact_list(
                                self.hi.as_ptr(),
                                self.b0.as_ptr(),
                                bx.as_ptr(),
                                k,
                                p.scores.as_mut_ptr(),
                                p.list.as_ptr(),
                                p.list.len(),
                            );
                        }
                    }
                    for (&item, scores) in p.list.iter().zip(&mut p.scores) {
                        let t = item / 16;
                        let mask = item % 16;
                        if !use_asm {
                            self.exact_tile_m1(t, bx, scores);
                        }
                        if mask.is_power_of_two() {
                            let r = mask.trailing_zeros() as usize;
                            update(&mut p.best, scores[r], 4 * t + r);
                            p.count += 1;
                        } else {
                            for (r, &s) in scores.iter().enumerate() {
                                update(&mut p.best, s, t * 4 + r);
                            }
                            p.count += 4;
                        }
                    }
                });
                for p in parts.iter() {
                    total_b0 += p.count;
                    update(&mut best, p.best.0, p.best.1);
                }
                results.push(if best.0.is_nan() {
                    (0, f32::NAN)
                } else {
                    (best.1 as u32, best.0)
                });
            }
        });
        (results, total_b0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{q5, q8, Row};

    #[cfg(target_os = "linux")]
    #[test]
    fn exact_spin_matches_rayon() {
        compare_exact(516, 256, 1);
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "full Nano vocabulary projection timings"]
    fn bench_exact_spin() {
        compare_exact(262144, 3072, 7);
    }

    #[cfg(target_os = "linux")]
    fn compare_exact(rows: usize, cols: usize, reps: usize) {
        let cpus = sched::online_allowed_cpus();
        if cpus.len() < 2 {
            return;
        }
        let k = cols / 32;
        let mut data = vec![0; rows * k * q5::BYTES];
        for (i, tile) in data.as_chunks_mut::<88>().0.iter_mut().enumerate() {
            tile[..8].copy_from_slice(&[0, 60, 0, 56, 0, 188, 0, 52]);
            for (j, b) in tile[8..].iter_mut().enumerate() {
                *b = (i * 31 + j * 73) as u8;
            }
        }
        let planes = Q5Planes::from_interleaved_q5(&data, rows, cols);
        let batch: Batch = (0..8)
            .map(|l| (0..cols).map(|i| ((i * 19 + l * 7) as f32).sin()).collect())
            .collect();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let run = |label: &str| {
            let shared = q8::Shared::new(&batch);
            let mut result = Vec::new();
            for w in [1, 4, 8] {
                let x = &shared.blocks()[..w * k];
                let mut times = Vec::new();
                for i in 0..=reps {
                    let start = std::time::Instant::now();
                    let out = planes.project_exact(x, rows, &mut Default::default());
                    if i != 0 {
                        times.push(start.elapsed().as_micros());
                    }
                    if i == reps {
                        result.extend(out.into_iter().flatten().map(f32::to_bits));
                    }
                }
                times.sort_unstable();
                println!("{label} Q5 width={w} median_us={}", times[reps / 2]);
            }
            result
        };
        let reference = pool.install(|| run("rayon1"));
        std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    crate::dispatch::start(&cpus[..cpus.len().min(8)]).unwrap();
                    assert!(reference == run("spin"));
                })
                .join()
                .unwrap()
        });
    }

    #[cfg(all(target_arch = "aarch64", nemo_q4_asm, target_os = "linux"))]
    #[test]
    #[ignore = "compare padded I8MM to SDOT on Nano head tiles"]
    fn bench_padded_pairs() {
        if !std::arch::is_aarch64_feature_detected!("i8mm") {
            return;
        }
        let cpus = sched::online_allowed_cpus();
        let (rows, k) = (32768, 96);
        let mut data = vec![0; rows * k * q5::BYTES];
        for (i, tile) in data.as_chunks_mut::<88>().0.iter_mut().enumerate() {
            tile[..8].copy_from_slice(&[0, 60, 0, 56, 0, 188, 0, 52]);
            for (j, b) in tile[8..].iter_mut().enumerate() {
                *b = (i * 31 + j * 73) as u8;
            }
        }
        let planes = Q5Planes::from_interleaved_q5(&data, rows, k * 32);
        let batch: Batch = (0..8)
            .map(|l| {
                (0..k * 32)
                    .map(|i| ((i * 19 + l * 7) as f32).sin())
                    .collect()
            })
            .collect();
        crate::dispatch::start(&cpus[..cpus.len().min(8)]).unwrap();
        for w in 4..=8 {
            let shared = q8::Shared::new(&batch[..w]);
            let x = shared.blocks();
            let mut out = [vec![0.; rows * w], vec![0.; rows * w]];
            let mut times = [Vec::new(), Vec::new()];
            for i in 0..21 {
                for j in [i % 2, 1 - i % 2] {
                    let start = std::time::Instant::now();
                    if j == 0 {
                        crate::dispatch::chunks(&mut out[j], 4 * w, 64, |t, dst| {
                            planes.exact_tile_lanes(t, x, w, dst)
                        });
                    } else {
                        crate::q4::i8mm::planes8(x, k, &planes.hi, &planes.b0, &mut out[j]);
                    }
                    times[j].push(start.elapsed().as_micros());
                }
            }
            assert!(out[0]
                .iter()
                .zip(&out[1])
                .all(|(a, b)| a.to_bits() == b.to_bits()));
            println!(
                "planes w={w} sdot/i8mm us {:?}",
                times.map(|mut v| {
                    v.sort_unstable();
                    v[10]
                })
            );
            if w == 7 {
                let mut times = [Vec::new(), Vec::new()];
                for i in 0..21 {
                    for j in [i % 2, 1 - i % 2] {
                        let start = std::time::Instant::now();
                        let result = crate::q4::compare_q5_seven(&shared, &data, rows, j == 1);
                        times[j].push(start.elapsed().as_micros());
                        out[j] = result.into_iter().flatten().collect();
                    }
                }
                assert!(out[0]
                    .iter()
                    .zip(&out[1])
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
                println!(
                    "interleaved w=7 sdot/i8mm us {:?}",
                    times.map(|mut v| {
                        v.sort_unstable();
                        v[10]
                    })
                );
            }
        }
    }
    #[test]
    fn q5_planes_exact_parity_and_adversarial_bounds() {
        let rows = 512;
        let cols = 3072;
        let k = cols / 32;
        let mut raw = vec![0u8; rows * k * q5::BYTES];
        let mut seed = 0x1234_5678u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };
        for r in 0..rows {
            for j in 0..k {
                let b = &mut raw[(r * k + j) * q5::BYTES..][..q5::BYTES];
                let scale = match r {
                    0 => f16::from_bits(0x0001),
                    1 => f16::from_bits(0x8000),
                    2 => f16::from_bits(0x7bff),
                    _ => f16::from_f32(((next() % 1000) as f32 - 500.0) / 10000.0),
                };
                b[..2].copy_from_slice(&scale.to_le_bytes());
                for byte in &mut b[2..6] {
                    *byte = (next() >> 24) as u8;
                }
                for byte in &mut b[6..22] {
                    *byte = (next() >> 24) as u8;
                }
            }
        }
        let mut interleaved = raw.clone();
        q5::interleave(&mut interleaved, cols);
        let planes = Q5Planes::from_interleaved_q5(&interleaved, rows, cols);
        assert_eq!(planes.hi.len() + planes.b0.len(), interleaved.len());
        let mut row511 = vec![0.0f32; cols];
        planes.unpack_row(511, &mut row511);
        let mut inputs = vec![
            row511,
            (0..cols).map(|i| ((i * 37) as f32).sin()).collect(),
            (0..cols).map(|i| ((i * 11) as f32).cos() * 1e-4).collect(),
            vec![0.0f32; cols],
        ];
        for j in 0..k {
            let v = if j % 2 == 0 { 10.0 } else { -10.0 };
            inputs[2][j * 32..j * 32 + 32].fill(v);
        }
        let shared = q8::Shared::new(&inputs);
        let blocks = shared.blocks();
        #[cfg(nemo_block_asm)]
        if crate::q8::use_dotprod() {
            unsafe extern "C" {
                fn nemo_q5_41_exact_list(
                    hi: *const u8,
                    b0: *const u8,
                    x: *const Block,
                    k: usize,
                    out: *mut [f32; 4],
                    list: *const usize,
                    n: usize,
                );
            }
            // Check every bound, including rows the screen does not visit.
            for bx in blocks.chunks_exact(k) {
                let (_, rounding) = x_l2_upper(bx).unwrap();
                let act: Vec<_> = bx.iter().map(Act41::from_block).collect();
                for t in 0..rows / 4 {
                    let mut mid = [0.; 4];
                    planes.hi_dot_scalar_tile(t, &act, &mut mid);
                    for (r, m) in mid.into_iter().enumerate() {
                        let id = t * 4 + r;
                        let bits = &planes.b0[id * k * 4..][..k * 4];
                        // SAFETY: complete block slice and runtime dotprod guard.
                        let norm = unsafe { signed_bound(bits, bx, rounding) };
                        let upper = m + planes.err1_l2[id] * norm + SUBNORMAL_SLACK;
                        assert!(planes.row_dot_exact(id, bx) <= upper, "row {id}");
                    }
                }
            }
            let list = [1usize, 18, 36, 56, 67, 95];
            let mut scores = [[f32::NAN; 4]; 6];
            // SAFETY: six full tiles, distinct writable slots and one complete activation.
            unsafe {
                nemo_q5_41_exact_list(
                    planes.hi.as_ptr(),
                    planes.b0.as_ptr(),
                    blocks.as_ptr(),
                    k,
                    scores.as_mut_ptr(),
                    list.as_ptr(),
                    list.len(),
                );
            }
            for (t, values) in scores.iter().enumerate() {
                for (r, v) in values.iter().enumerate() {
                    if t < 4 && t != r {
                        assert!(v.is_nan());
                    } else {
                        assert_eq!(
                            v.to_bits(),
                            planes.row_dot_exact(t * 4 + r, &blocks[..k]).to_bits()
                        );
                    }
                }
            }
        }
        for w in [1, 2, 3, 4] {
            let (winners, b0) = planes.argmax_batch(&blocks[..w * k], rows, 16);
            let exact = planes.project_exact(&blocks[..w * k], rows, &mut Default::default());
            for lane in 0..w {
                let ref_id = crate::engine::winner_row(&exact[lane]);
                let ref_score = exact[lane][ref_id as usize];
                assert_eq!(winners[lane].0, ref_id, "w={w} lane={lane} winner mismatch");
                assert_eq!(
                    winners[lane].1.to_bits(),
                    ref_score.to_bits(),
                    "w={w} lane={lane} score bits mismatch"
                );
                if w == 1 {
                    let (w1, _) = planes.argmax_m1(&blocks[..k], rows, 16);
                    assert_eq!(w1.0, ref_id, "m1 winner mismatch");
                    assert_eq!(w1.1.to_bits(), ref_score.to_bits(), "m1 score mismatch");
                }
                for r in (0..8).chain(rows - 8..rows).chain([ref_id as usize]) {
                    let s = q5::scalar(
                        &crate::q4::Inputs([&blocks[lane * k..][..k]]),
                        &interleaved,
                        r,
                    )[0];
                    assert_eq!(exact[lane][r].to_bits(), s.to_bits(), "r={r} lane={lane}");
                }
            }
            if w == 1 {
                assert!(
                    b0 < rows as u64 / 4,
                    "expected >=75% b0 prune, got {b0}/{rows}"
                );
            }
        }
        for n in [1, 2, 3, 4, 5, 7, 31, 63, 127, 511] {
            let (got, _) = planes.argmax_m1(&blocks[..k], n, 1);
            let exact = planes.project_exact(&blocks[..k], n, &mut Default::default());
            let id = crate::engine::winner_row(&exact[0]);
            assert_eq!(
                (got.0, got.1.to_bits()),
                (id, exact[0][id as usize].to_bits())
            );
        }
        let zero = &blocks[3 * k..4 * k];
        assert_eq!(planes.argmax_m1(zero, rows, 16), ((0, 0.), 0));
        // Verify a non-finite scale anywhere in a row causes `argmax_m1` to report NaN,
        // matching `finite_logits` even when other rows are finite.
        let mut nan_raw = raw;
        nan_raw[(rows - 1) * k * q5::BYTES..][..2].copy_from_slice(&0x7e00u16.to_le_bytes());
        q5::interleave(&mut nan_raw, cols);
        let nan_planes = Q5Planes::from_interleaved_q5(&nan_raw, rows, cols);
        let ((_, nan_score), _) = nan_planes.argmax_m1(&blocks[..k], rows, 16);
        assert!(nan_planes.argmax_m1(zero, rows, 16).0 .1.is_nan());
        assert!(nan_score.is_nan(), "expected NaN sentinel, got {nan_score}");
        // Verify vectorized multi-lane `project_exact` and `tile_exact` match `q5::scalar` 0-ULP
        // across every width 1..=17 (covering m1, m4, m8, partial-lane clamping, and tail rows).
        let many: Vec<Vec<f32>> = (0..17)
            .map(|l| (0..cols).map(|i| ((i * 19 + l * 7) as f32).sin()).collect())
            .collect();
        let sh_many = q8::Shared::new(&many);
        let bl_many = sh_many.blocks();
        for w in 1..=17 {
            let got = planes.project_exact(&bl_many[..w * k], rows - 1, &mut Default::default());
            for (lane, row) in got.iter().enumerate() {
                assert_eq!(row.len(), rows - 1);
                for r in (0..12).chain(rows - 8..rows - 1) {
                    let want = q5::scalar(
                        &crate::q4::Inputs([&bl_many[lane * k..][..k]]),
                        &interleaved,
                        r,
                    )[0];
                    assert_eq!(
                        row[r].to_bits(),
                        want.to_bits(),
                        "proj w={w} lane={lane} r={r}"
                    );
                }
            }
        }
        let eight = planes.project_exact(&bl_many[..8 * k], rows, &mut Default::default());
        for (lane, values) in eight.iter().enumerate() {
            for (r, &value) in values.iter().enumerate() {
                assert_eq!(
                    value.to_bits(),
                    planes.row_dot_exact(r, &bl_many[lane * k..][..k]).to_bits()
                );
            }
        }
        let mut t4 = [[0.0f32; 4]; 4];
        planes.tile_exact(std::array::from_fn(|i| &bl_many[i * k..][..k]), 8, &mut t4);
        for (r, vals) in t4.iter().enumerate() {
            for (l, &v) in vals.iter().enumerate() {
                let want = q5::scalar(
                    &crate::q4::Inputs([&bl_many[l * k..][..k]]),
                    &interleaved,
                    8 + r,
                )[0];
                assert_eq!(v.to_bits(), want.to_bits(), "tile4 r={r} l={l}");
            }
        }
        let mut t8 = [[0.0f32; 8]; 4];
        planes.tile_exact(std::array::from_fn(|i| &bl_many[i * k..][..k]), 12, &mut t8);
        for (r, vals) in t8.iter().enumerate() {
            for (l, &v) in vals.iter().enumerate() {
                let want = q5::scalar(
                    &crate::q4::Inputs([&bl_many[l * k..][..k]]),
                    &interleaved,
                    12 + r,
                )[0];
                assert_eq!(v.to_bits(), want.to_bits(), "tile8 r={r} l={l}");
            }
        }
        let mut t9 = [[0.0f32; 9]; 4];
        planes.tile_exact(std::array::from_fn(|i| &bl_many[i * k..][..k]), 16, &mut t9);
        for (r, vals) in t9.iter().enumerate() {
            for (l, &v) in vals.iter().enumerate() {
                let want = q5::scalar(
                    &crate::q4::Inputs([&bl_many[l * k..][..k]]),
                    &interleaved,
                    16 + r,
                )[0];
                assert_eq!(v.to_bits(), want.to_bits(), "tile9 r={r} l={l}");
            }
        }
    }

    #[test]
    #[ignore = "pinned Nano pool, native 262K x 3072 head benchmark"]
    fn bench_pinned_screen() {
        let cpus = sched::online_allowed_cpus();
        crate::dispatch::start(&cpus[..cpus.len().min(8)]).unwrap();
        bench_lm_head_screen();
    }

    #[test]
    #[ignore = "native 262K x 3072 Oryon lm_head benchmark"]
    fn bench_lm_head_screen() {
        use std::{hint::black_box, time::Instant};
        let (rows, cols) = (262144, 3072);
        let k = cols / 32;
        let mut data = vec![0u8; rows * k * q5::BYTES];
        for (i, tile) in data.as_chunks_mut::<88>().0.iter_mut().enumerate() {
            let s = f16::from_f32(0.004 + (i % 11) as f32 * 0.001).to_le_bytes();
            tile[..2].copy_from_slice(&s);
            tile[2..4].copy_from_slice(&s);
            tile[4..6].copy_from_slice(&s);
            tile[6..8].copy_from_slice(&s);
            let v = i.wrapping_mul(2654435761) as u32;
            for (j, b) in tile[8..].iter_mut().enumerate() {
                *b = ((v.rotate_left(j as u32 * 3)) ^ (j as u32 * 73)) as u8;
            }
        }
        let planes = Q5Planes::from_interleaved_q5(&data, rows, cols);
        let mut winner_row = vec![0.0f32; cols];
        planes.unpack_row(rows - 17, &mut winner_row);
        crate::rotation::inverse(&mut winner_row);
        let noise: Row = (0..cols)
            .map(|i| (((i as u32).wrapping_mul(2654435761) as i32) as f32) / 2147483648.0)
            .collect();
        let wn = winner_row.iter().map(|v| v * v).sum::<f32>().sqrt();
        let nn = noise.iter().map(|v| v * v).sum::<f32>().sqrt();
        println!(
            "Q5 raw={:.2} MB | Q5Planes 4+1 hi={:.2} MB b0={:.2} MB err1={:.2} MB",
            data.len() as f64 / 1e6,
            planes.hi.len() as f64 / 1e6,
            planes.b0.len() as f64 / 1e6,
            planes.err1_l2.len() as f64 * 4.0 / 1e6
        );
        // Interleaved 1T 16K-row kernel comparison.
        #[cfg(nemo_block_asm)]
        {
            let test_tiles = 4096usize;
            let x0: Batch = vec![(0..cols).map(|i| (i as f32 * 0.01).sin()).collect()];
            let sh0 = q8::Shared::new(&x0);
            let bl0 = sh0.rotated();
            let a0: Vec<Act41> = bl0.iter().map(Act41::from_block).collect();
            let mut out_q5 = [[0.0f32; 1]; 4];
            let mut out_hi = vec![0.0f32; test_tiles * 4];
            let mut t5 = Vec::new();
            let mut thi = Vec::new();
            for _ in 0..9 {
                let t = Instant::now();
                for tile in 0..test_tiles {
                    unsafe {
                        crate::q5::sdot::<1, true>(
                            &crate::q4::Inputs([bl0]),
                            &data,
                            tile * 4,
                            &mut out_q5,
                        )
                    };
                }
                black_box(&out_q5);
                t5.push(t.elapsed().as_secs_f64() * 1000.0);
                {
                    unsafe extern "C" {
                        fn nemo_q5_41_hi_m1_tiles(
                            hi: *const u8,
                            act: *const Act41,
                            k: usize,
                            out: *mut f32,
                            tiles: usize,
                        );
                    }
                    let t = Instant::now();
                    unsafe {
                        nemo_q5_41_hi_m1_tiles(
                            planes.hi.as_ptr(),
                            a0.as_ptr(),
                            k,
                            out_hi.as_mut_ptr(),
                            test_tiles,
                        )
                    };
                    black_box(&out_hi);
                    thi.push(t.elapsed().as_secs_f64() * 1000.0);
                }
            }
            t5.sort_by(f64::total_cmp);
            thi.sort_by(f64::total_cmp);
            let b5 = test_tiles as f64 * k as f64 * 88.0 / 1e6;
            let bhi = test_tiles as f64 * k as f64 * 72.0 / 1e6;
            println!(
                "1T 16K-row kernel: Q5_1={:.3} ms ({:.1} GB/s, {b5:.1} MB) | Q5_41_hi={:.3} ms ({:.1} GB/s, {bhi:.1} MB, {:.3}x)",
                t5[4], b5 / t5[4], thi[4], bhi / thi[4], t5[4] / thi[4]
            );
        }
        // Interleaved 8T full 262K x 3072 A/B across cosine regimes.
        for (label, cos) in [
            ("cos=0.00", 0.0f32),
            ("cos=0.10", 0.10),
            ("cos=0.15", 0.15),
            ("cos=0.25", 0.25),
            ("cos=0.50", 0.50),
            ("cos=0.75", 0.75),
            ("cos=0.95", 0.95),
        ] {
            let s_n = (1.0 - cos * cos).sqrt();
            let x: Batch = vec![(0..cols)
                .map(|i| cos * winner_row[i] / wn + s_n * noise[i] / nn)
                .collect()];
            let shared = q8::Shared::new(&x);
            let blocks = shared.rotated();
            let mut buffers = Default::default();
            for _ in 0..2 {
                black_box(crate::q4::project::<true>(
                    &shared,
                    &data,
                    rows,
                    &mut buffers,
                ));
                black_box(planes.argmax_batch(blocks, rows, 64));
            }
            let mut base_ms = Vec::new();
            let mut scr_ms = Vec::new();
            let mut last = 0u64;
            let mut win = (0u32, 0.0f32);
            for _ in 0..9 {
                let t = Instant::now();
                let y = crate::q4::project::<true>(&shared, &data, rows, &mut buffers);
                black_box(&y);
                base_ms.push(t.elapsed().as_secs_f64() * 1000.0);
                buffers.recycle(y.into_iter().next().unwrap());

                let t = Instant::now();
                let (w, cnt) = planes.argmax_m1(blocks, rows, 64);
                black_box(&w);
                scr_ms.push(t.elapsed().as_secs_f64() * 1000.0);
                last = cnt;
                win = w;
            }
            base_ms.sort_by(f64::total_cmp);
            scr_ms.sort_by(f64::total_cmp);
            let ref_y = crate::q4::project::<true>(&shared, &data, rows, &mut buffers);
            let ref_id = crate::engine::winner_row(&ref_y[0]);
            assert_eq!(win.0, ref_id, "{label} argmax mismatch");
            assert_eq!(win.1.to_bits(), ref_y[0][ref_id as usize].to_bits());
            let eff_mb = (planes.hi.len() as f64
                + last as f64 * (k * BIT_BYTES + k * HI_TILE / 4) as f64)
                / 1e6;
            println!(
                "M=1 {label}: base={:.3} ms (553.6 MB) | 4+1_2pass={:.3} ms (b0={last} {eff_mb:.1} MB, {:.3}x) EXACT=OK",
                base_ms[4], scr_ms[4], base_ms[4] / scr_ms[4]
            );
        }
        // M=4 and M=8 verify batch using vectorized 4+1 multi-lane SDOT kernels vs q5_batch.S.
        for width in [4usize, 8usize] {
            let xs: Batch = (0..width)
                .map(|l| {
                    let cos = 0.20f32;
                    let s_n = (1.0 - cos * cos).sqrt();
                    (0..cols)
                        .map(|i| {
                            cos * winner_row[i] / wn
                                + s_n
                                    * (((i + l * 997) as u32).wrapping_mul(2654435761) as i32
                                        as f32
                                        / 2147483648.0)
                                    / nn
                        })
                        .collect()
                })
                .collect();
            let shared = q8::Shared::new(&xs);
            let blocks = shared.rotated();
            let mut buffers = Default::default();
            for _ in 0..2 {
                black_box(crate::q4::project::<true>(
                    &shared,
                    &data,
                    rows,
                    &mut buffers,
                ));
                black_box(planes.project_exact(blocks, rows, &mut buffers));
            }
            let mut base_ms = Vec::new();
            let mut vec_ms = Vec::new();
            for _ in 0..7 {
                let t = Instant::now();
                let y = crate::q4::project::<true>(&shared, &data, rows, &mut buffers);
                black_box(&y);
                base_ms.push(t.elapsed().as_secs_f64() * 1000.0);
                let t = Instant::now();
                let y = planes.project_exact(blocks, rows, &mut buffers);
                black_box(&y);
                vec_ms.push(t.elapsed().as_secs_f64() * 1000.0);
            }
            base_ms.sort_by(f64::total_cmp);
            vec_ms.sort_by(f64::total_cmp);
            let want = crate::q4::project::<true>(&shared, &data, rows, &mut buffers);
            let got = planes.project_exact(blocks, rows, &mut buffers);
            assert_eq!(got.len(), want.len());
            for (l, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(g.len(), w.len());
                for (r, (&gv, &wv)) in g.iter().zip(w).enumerate() {
                    assert_eq!(gv.to_bits(), wv.to_bits(), "M={width} l={l} r={r}");
                }
            }
            println!(
                "M={width} vectorized exact (553.6 MB): q5_batch={:.3} ms | q5_41_vec={:.3} ms | ratio={:.3}x EXACT=OK",
                base_ms[3],
                vec_ms[3],
                base_ms[3] / vec_ms[3]
            );
        }
    }
}
