//! Native exact (unpacked) projections, including the BF16 hyperconnections.
//! Four output lanes per vector keep the original left-to-right FP32 sum for
//! every token. Parallelism partitions N, never the reduction dimension.
use super::*;

#[cfg(target_arch = "aarch64")]
impl Exact<'_> {
    pub(super) fn columns(&self, x: &[f32], k: usize, start: usize, width: usize, y: &mut [f32]) {
        use std::arch::aarch64::*;
        // Each SIMD lane holds an independent output. Keep up to eight
        // tokens in registers across the ordered reduction.
        for j in (0..width).step_by(4) {
            let count = (width - j).min(4);
            if self.dtype == "BF16" && count == 4 && k.is_multiple_of(8) {
                let base = (start + j) * k * 2;
                let weights = &self.bytes[base..][..8 * k];
                for (xs, ys) in x.chunks(8 * k).zip(y.chunks_mut(8 * width)) {
                    let t = xs.len() / k;
                    // SAFETY: four complete BF16 rows, K divisible by eight.
                    // Destination contains four columns at j for every token.
                    unsafe {
                        let mut sums = [vdupq_n_f32(0.); 8];
                        for b in (0..k).step_by(8) {
                            let load =
                                |r: usize| vld1q_u16(weights.as_ptr().add(2 * (r * k + b)).cast());
                            let [a, c, d, e] = [load(0), load(1), load(2), load(3)];
                            let zip = |u, v| vreinterpretq_u32_u16(vzip1q_u16(u, v));
                            let high = |u, v| vreinterpretq_u32_u16(vzip2q_u16(u, v));
                            for (half, (l, r)) in [(zip(a, c), zip(d, e)), (high(a, c), high(d, e))]
                                .into_iter()
                                .enumerate()
                            {
                                for (pair, vec) in
                                    [vzip1q_u32(l, r), vzip2q_u32(l, r)].into_iter().enumerate()
                                {
                                    let v = vreinterpretq_u16_u32(vec);
                                    let lo =
                                        vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(v)));
                                    let hi = vreinterpretq_f32_u32(vshll_high_n_u16::<16>(v));
                                    let off = b + half * 4 + pair * 2;
                                    let update = |i: usize, sum: float32x4_t| {
                                        let ptr = xs.as_ptr().add(i * k + off);
                                        let s = vaddq_f32(sum, vmulq_n_f32(lo, *ptr));
                                        vaddq_f32(s, vmulq_n_f32(hi, *ptr.add(1)))
                                    };
                                    if t == 1 {
                                        sums[0] = update(0, sums[0]);
                                    } else if t == 8 {
                                        for (i, sum) in sums.iter_mut().enumerate() {
                                            *sum = update(i, *sum);
                                        }
                                    } else {
                                        for (i, sum) in sums[..t].iter_mut().enumerate() {
                                            *sum = update(i, *sum);
                                        }
                                    }
                                }
                            }
                        }
                        for (dst, sum) in ys.chunks_exact_mut(width).zip(sums) {
                            vst1q_f32(dst[j..].as_mut_ptr(), sum);
                        }
                    }
                }
                continue;
            }
            // Other exact dtypes and incomplete output tiles.
            for b in (0..k).step_by(64) {
                let size = 64.min(k - b);
                let mut panel = [[0.; 4]; 64];
                for (r, tmp) in [[0.; 64]; 4].iter_mut().enumerate().take(count) {
                    self.expand((start + j + r) * k + b, &mut tmp[..size]);
                    for i in 0..size {
                        panel[i][r] = tmp[i];
                    }
                }
                for (src, dst) in x.chunks_exact(k).zip(y.chunks_exact_mut(width)) {
                    let mut values = [0.; 4];
                    if b != 0 {
                        values[..count].copy_from_slice(&dst[j..j + count]);
                    }
                    // SAFETY: each access covers one four-float array.
                    unsafe {
                        let mut sum = vld1q_f32(values.as_ptr());
                        for (w, &v) in panel[..size].iter().zip(&src[b..]) {
                            sum = vaddq_f32(sum, vmulq_n_f32(vld1q_f32(w.as_ptr()), v));
                        }
                        vst1q_f32(values.as_mut_ptr(), sum);
                    }
                    dst[j..j + count].copy_from_slice(&values[..count]);
                }
            }
        }
    }
    pub(super) fn project(
        &self,
        exec: &Executor<'_, '_>,
        x: &[f32],
        k: usize,
        n: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let t = x.len() / k;
        if t >= 32 || n < 64 {
            crate::fitq_experts::parallel(
                exec.team().filter(|_| t >= 8),
                out,
                if t < 96 { 2 * n } else { 8 * n },
                |off, dst| {
                    self.columns(&x[off / n * k..][..dst.len() / n * k], k, 0, n, dst);
                    Ok(())
                },
            )
        } else {
            crate::fitq_experts::columns(exec.team(), out, 4, t, false, |off, dst| {
                self.columns(x, k, off, dst.len() / t, dst);
                Ok(())
            })
        }
    }
}
#[cfg(not(target_arch = "aarch64"))]
impl Exact<'_> {
    pub(super) fn project(
        &self,
        _exec: &Executor<'_, '_>,
        _x: &[f32],
        _k: usize,
        _n: usize,
        _out: &mut [f32],
    ) -> Result<()> {
        Err(Error::other("FITQ requires ARM64"))
    }
}

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
core::arch::global_asm!(include_str!("fitq_bf16.S"));

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
pub(super) struct Panels(Vec<u16>);
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
impl Panels {
    pub(super) fn new(w: &Exact<'_>, k: usize) -> Result<Self> {
        let mut packed = Vec::new();
        packed
            .try_reserve_exact(w.bytes.len() / 2)
            .map_err(|_| invalid())?;
        for panel in w.bytes.chunks_exact(16 * k) {
            for i in 0..k {
                for row in panel.chunks_exact(2 * k) {
                    packed.push(u16::from_le_bytes([row[i * 2], row[i * 2 + 1]]));
                }
            }
        }
        Ok(Self(packed))
    }
    pub(super) fn columns(&self, x: &[f32], k: usize, start: usize, width: usize, y: &mut [f32]) {
        unsafe extern "C" {
            fn fitq_bf16_ordered(
                w: *const u16,
                x: *const f32,
                y: *mut f32,
                k: usize,
                stride: usize,
                t: usize,
            );
            fn fitq_bf16_decode(w: *const u16, x: *const f32, y: *mut f32, k: usize);
        }
        assert!(
            k > 0
                && start.is_multiple_of(8)
                && width.is_multiple_of(8)
                && x.len().is_multiple_of(k)
        );
        assert_eq!(y.len(), x.len() / k * width);
        let w = &self.0[start * k..][..width * k];
        // Reuse a weight stripe across token tiles before advancing N. Each
        // stripe is 512 KiB at K=2048 and 2 MiB at K=8192. The output stride
        // remains the entire worker width, including for the final stripe.
        const STRIPE: usize = 128;
        for base in (0..width).step_by(STRIPE) {
            let end = width.min(base + STRIPE);
            for (src, dst) in x.chunks(8 * k).zip(y.chunks_mut(8 * width)) {
                let t = src.len() / k;
                let mut j = base;
                while j < end {
                    let ptr = w[j * k..].as_ptr();
                    let out = dst[j..].as_mut_ptr();
                    // SAFETY: each tile has 8 or 32 complete K-wide rows. The
                    // output spans T rows of width columns and src has T*K values.
                    unsafe {
                        if t == 1 && end - j >= 32 {
                            fitq_bf16_decode(ptr, src.as_ptr(), out, k);
                            j += 32;
                        } else {
                            fitq_bf16_ordered(ptr, src.as_ptr(), out, k, width * 4, t);
                            j += 8;
                        }
                    }
                }
            }
        }
    }
    pub(super) fn project(
        &self,
        exec: &Executor<'_, '_>,
        x: &[f32],
        k: usize,
        n: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let t = x.len() / k;
        // Keep each worker on a contiguous weight slab across token tiles.
        crate::fitq_experts::columns(
            exec.team(),
            out,
            if n == 256 && exec.team().is_some_and(|team| team.pool.nthreads() > 8) {
                16
            } else if t == 1 && n > 256 {
                32
            } else {
                8
            },
            t,
            false,
            |off, dst| {
                self.columns(x, k, off, dst.len() / t, dst);
                Ok(())
            },
        )
    }
}
