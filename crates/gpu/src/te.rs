//! Fixed 512-token Qwen3-4B graph. Binding 2 owns all residuals and taps.
use super::*;
use half::{f16, slice::HalfFloatSliceExt};
use std::time::Instant;
pub(super) const CODE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/te.spv"));
const N: usize = 512;
const H: usize = 2560;
const Q: usize = 4096;
const K: usize = 1024;
const F: usize = 9728;
const X: usize = 0;
const NORMAL: usize = N * H;
const QUERY: usize = NORMAL + N * H;
const KEY: usize = QUERY + N * Q;
const VALUE: usize = KEY + N * K;
const ATTN: usize = VALUE + N * K;
const GATE: usize = ATTN + N * Q;
const TAPS: usize = GATE + N * F;
const GROUPS: usize = 128;

pub struct Klein {
    queue: Queue,
    real: usize,
    taps: usize,
    pub peak_ms: f64,
    pub submits: usize,
}
impl Klein {
    pub fn new(x: &[f32], real: usize, cos: &[f32], sin: &[f32]) -> R<Self> {
        if x.len() != N * H
            || !(1..=N).contains(&real)
            || cos.len() != N * 64
            || sin.len() != N * 64
        {
            return Err("invalid Klein input".into());
        }
        let mut queue = image::open_compute(
            CODE,
            [(8 + H + N * 128) * 4, H * F * 2, (TAPS + 3 * N * H) * 4],
            Some([GROUPS as u32, 1]),
            true,
            false,
        )
        .ok_or("Klein Vulkan unavailable")?;
        // SAFETY: fixed coherent buffers above are idle and sized for these slices.
        unsafe {
            let params = queue.mapped::<f32>(0);
            params[8 + H..8 + H + N * 64].copy_from_slice(cos);
            params[8 + H + N * 64..].copy_from_slice(sin);
            queue.mapped::<f32>(2)[..N * H].copy_from_slice(x);
        }
        Ok(Self {
            queue,
            real,
            taps: 0,
            peak_ms: 0.,
            submits: 0,
        })
    }

    fn run(
        &mut self,
        op: usize,
        src: usize,
        dst: usize,
        width: usize,
        outputs: usize,
        groups: usize,
    ) -> R<()> {
        // Probe each operation with a small tile. Never batch across projections.
        let mut first = 0;
        let mut limit = 16;
        while first < groups {
            let count = limit.min(groups - first);
            // SAFETY: all shapes and buffer offsets are internal constants. The
            // previous dispatch completed before this header can be changed.
            unsafe {
                self.queue.mapped::<u32>(0)[..8].copy_from_slice(
                    &[op, first, count, src, dst, width, outputs, self.real].map(|v| v as u32),
                );
            }
            let t = Instant::now();
            self.queue.dispatch()?;
            let ms = t.elapsed().as_secs_f64() * 1000.;
            self.peak_ms = self.peak_ms.max(ms);
            self.submits += 1;
            if ms >= 90. {
                self.queue.failed = true;
                return Err(format!("Klein submit exceeded budget ({ms:.2} ms)"));
            }
            limit = ((count as f64 * 12. / ms.max(0.01)) as usize).clamp(1, GROUPS.min(count * 2));
            first += count;
        }
        Ok(())
    }

    fn norm(&mut self, src: usize, dst: usize, heads: usize, w: &[f32]) -> R<()> {
        let width = if heads == 1 { H } else { 128 };
        if w.len() != width {
            return Err("Klein norm shape".into());
        }
        // SAFETY: fixed header plus H floats, idle after the last fence.
        unsafe {
            self.queue.mapped::<f32>(0)[8..8 + width].copy_from_slice(w);
        }
        self.run(3, src, dst, width, heads, N * heads)
    }

    /// Weight callback receives projection index, row number and one row.
    pub fn layer(
        &mut self,
        norms: [&[f32]; 4],
        tap: bool,
        mut read: impl FnMut(usize, usize, &mut [f32]) -> R<()>,
    ) -> R<()> {
        if self.queue.failed || (tap && self.taps == 3) {
            return Err("invalid Klein state".into());
        }
        let mut row = vec![0.; F];
        for (i, (src, dst, k, o, op)) in [
            (NORMAL, QUERY, H, Q, 0),
            (NORMAL, KEY, H, K, 0),
            (NORMAL, VALUE, H, K, 0),
            (ATTN, X, Q, H, 1),
            (NORMAL, GATE, H, F, 0),
            (NORMAL, GATE, H, F, 2),
            (GATE, X, F, H, 1),
        ]
        .into_iter()
        .enumerate()
        {
            match i {
                0 => self.norm(X, NORMAL, 1, norms[0])?,
                3 => {
                    self.norm(QUERY, QUERY, 32, norms[1])?;
                    self.norm(KEY, KEY, 8, norms[2])?;
                    self.run(4, QUERY, ATTN, KEY, VALUE, N * 32)?;
                }
                4 => self.norm(X, NORMAL, 1, norms[3])?,
                _ => {}
            }
            // SAFETY: k*o <= H*F. Only weights are updated between fenced dispatches.
            let w = unsafe { self.queue.mapped::<f16>(1) };
            for r in 0..o {
                read(i, r, &mut row[..k])?;
                w[r * k..][..k].convert_from_f32_slice(&row[..k]);
            }
            self.run(op, src, dst, k, o, N / 32 * (o / 64))?;
        }
        if tap {
            self.run(5, X, TAPS + self.taps * N * H, 0, 0, N * H / 512)?;
            self.taps += 1;
        }
        Ok(())
    }

    pub fn finish(mut self) -> R<Vec<f32>> {
        if self.queue.failed {
            return Err("failed Klein queue".into());
        }
        let mut out = vec![0.; self.taps * N * H];
        self.queue.read(TAPS, &mut out);
        if !out.iter().all(|x| x.is_finite()) {
            return Err("nonfinite Klein output".into());
        }
        Ok(out)
    }
}
