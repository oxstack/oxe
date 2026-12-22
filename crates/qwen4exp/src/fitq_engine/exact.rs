//! Native exact (unpacked) projections, including the BF16 hyperconnections.
//! Four output lanes per vector keep the original left-to-right FP32 sum for
//! every token. Parallelism partitions N, never the reduction dimension.
use super::*;

#[cfg(target_arch = "aarch64")]
fn lanes(weights: &[[f32; 4]], x: &[f32]) -> [f32; 4] {
    use std::arch::aarch64::*;
    let mut out = [0.; 4];
    // SAFETY: NEON is baseline. Each load/store accesses one complete array.
    unsafe {
        let mut sum = vdupq_n_f32(0.);
        for (w, &v) in weights.iter().zip(x) {
            sum = vaddq_f32(sum, vmulq_n_f32(vld1q_f32(w.as_ptr()), v));
        }
        vst1q_f32(out.as_mut_ptr(), sum);
    }
    out
}

#[cfg(target_arch = "aarch64")]
impl Exact<'_> {
    fn columns(&self, x: &[f32], k: usize, start: usize, width: usize, y: &mut [f32]) {
        let mut rows = vec![0.; 4 * k];
        let mut panel = vec![[0.; 4]; k];
        for j in (0..width).step_by(4) {
            let count = (width - j).min(4);
            self.expand((start + j) * k, &mut rows[..count * k]);
            for (i, w) in panel.iter_mut().enumerate() {
                *w = [rows[i], rows[k + i], rows[2 * k + i], rows[3 * k + i]];
            }
            for (src, dst) in x.chunks_exact(k).zip(y.chunks_exact_mut(width)) {
                dst[j..j + count].copy_from_slice(&lanes(&panel, src)[..count]);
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
        if let Executor::CpuTeam(team) = exec {
            if n >= 64 && team.pool.nthreads() > 1 {
                let step = n.div_ceil(team.pool.nthreads()).next_multiple_of(4);
                let parts: Vec<_> = (0..n)
                    .step_by(step)
                    .map(|_| std::sync::OnceLock::new())
                    .collect();
                team.pool.run_active(parts.len(), |ctx| {
                    let start = ctx.tid * step;
                    let width = step.min(n - start);
                    let mut y = vec![0.; x.len() / k * width];
                    self.columns(x, k, start, width, &mut y);
                    let _ = parts[ctx.tid].set(y);
                });
                for (j, part) in parts.into_iter().enumerate() {
                    let start = j * step;
                    let width = step.min(n - start);
                    for (row, src) in out
                        .chunks_exact_mut(n)
                        .zip(part.into_inner().ok_or_else(invalid)?.chunks_exact(width))
                    {
                        row[start..start + width].copy_from_slice(src);
                    }
                }
                return Ok(());
            }
        }
        self.columns(x, k, 0, n, out);
        Ok(())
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
