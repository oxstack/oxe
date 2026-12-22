//! Zero-repack `OXN_OP_NEMO_MXFP4_MOE` dispatch behind `OXN_NEMO_MXFP4_HMX=off|auto|on`.
//!
//! Stages packed MXFP4 expert weights (`W1` row-major + `W2` cache-transposed) directly
//! into reusable rpcmem buffers and submits up to 16 active routed experts in one DSP call.
use super::*;
use crate::{cache::Cache, graph::check_cancel};
use oxn::{Buf, NemoMxfp4Args, NemoMxfp4Desc, NemoMxfp4Route};

const BATCH_E: usize = 16;
const MAX_X_ROWS: usize = crate::graph::MAX_PREFILL_BATCH;
const MAX_R_PER_BATCH: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Auto,
    On,
}

impl Mode {
    pub fn read(get: impl Fn(&str) -> Option<String>) -> Result<Self> {
        match get("OXN_NEMO_MXFP4_HMX")
            .unwrap_or_else(|| "auto".into())
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "" | "off" => Ok(Self::Off),
            "auto" => Ok(Self::Auto),
            "on" => Ok(Self::On),
            other => Err(format!(
                "invalid OXN_NEMO_MXFP4_HMX={other:?} (expected off|auto|on)"
            )),
        }
    }

    pub fn from_env() -> Result<Self> {
        Self::read(|k| std::env::var(k).ok())
    }

    pub const fn enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Minimum tokens routed to an expert before dispatching to Hexagon v73 HMX.
    pub const fn min_rows(self) -> usize {
        match self {
            Self::Off => usize::MAX,
            Self::Auto => 32,
            Self::On => 16,
        }
    }

    pub fn hash(self, h: &mut blake3::Hasher) {
        match self {
            Self::Off => {}
            Self::Auto => {
                h.update(b":mxfp4_hmx:auto:fp16-v1");
            }
            Self::On => {
                h.update(b":mxfp4_hmx:on:fp16-v1");
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Layout {
    k: usize,
    ff: usize,
    mat_bytes: usize,
    w_buf_bytes: usize,
    x_bytes: usize,
    y_bytes: usize,
    d_bytes: usize,
    r_bytes: usize,
    io_buf_bytes: usize,
}

impl Layout {
    fn new(s: Shape) -> Result<Self> {
        if s.latent == 0
            || s.hidden == 0
            || s.latent > oxn::NEMO_MOE_MAX_K as usize
            || s.hidden > oxn::NEMO_MOE_MAX_FF as usize
            || !s.latent.is_multiple_of(32)
            || !s.hidden.is_multiple_of(32)
        {
            return Err("invalid Nano MXFP4 HMX expert dimensions".into());
        }
        let mat_bytes = oxn::nemo_mxfp4_matrix_bytes(s.latent as u32, s.hidden as u32) as usize;
        if mat_bytes == 0 || !mat_bytes.is_multiple_of(128) {
            return Err("invalid Nano MXFP4 matrix alignment".into());
        }
        let w_buf_bytes = (BATCH_E * 2 * mat_bytes).next_multiple_of(4096);
        let x_bytes = (MAX_X_ROWS * s.latent * 4).next_multiple_of(128);
        let y_bytes = (MAX_R_PER_BATCH * s.latent * 4).next_multiple_of(128);
        let d_bytes = (BATCH_E * size_of::<NemoMxfp4Desc>()).next_multiple_of(128);
        let r_bytes = (MAX_R_PER_BATCH * size_of::<NemoMxfp4Route>()).next_multiple_of(128);
        let io_buf_bytes = (x_bytes + y_bytes + d_bytes + r_bytes).next_multiple_of(4096);
        Ok(Self {
            k: s.latent,
            ff: s.hidden,
            mat_bytes,
            w_buf_bytes,
            x_bytes,
            y_bytes,
            d_bytes,
            r_bytes,
            io_buf_bytes,
        })
    }
}

pub fn planned(s: Shape) -> Result<usize> {
    let l = Layout::new(s)?;
    Ok(l.w_buf_bytes + l.io_buf_bytes)
}

struct Staging {
    w_buf: Buf,
    io_buf: Buf,
}

pub(crate) struct Mxfp4Experts {
    pub mode: Mode,
    layout: Layout,
    staging: Mutex<Staging>,
}

impl Mxfp4Experts {
    pub fn new(ctx: &NpuCtx, mode: Mode, s: Shape) -> Result<Self> {
        let layout = Layout::new(s)?;
        let w_buf = ctx.alloc_aux_buf(0, layout.w_buf_bytes)?;
        let io_buf = ctx.alloc_aux_buf(0, layout.io_buf_bytes)?;
        if w_buf.len < layout.w_buf_bytes
            || io_buf.len < layout.io_buf_bytes
            || w_buf.slot as usize >= oxn::MAX_SLOTS - 1
            || io_buf.slot as usize >= oxn::MAX_SLOTS - 1
        {
            return Err("Nano MXFP4 HMX staging exceeds session".into());
        }
        Ok(Self {
            mode,
            layout,
            staging: Mutex::new(Staging { w_buf, io_buf }),
        })
    }

    /// Select resident experts whose routed token count meets `self.mode.min_rows()`.
    pub fn select(&self, b: usize, cache: &Cache, ends: &[u16]) -> Vec<usize> {
        let min_rows = self.mode.min_rows();
        let mut ids: Vec<_> = (0..ends.len() - 1)
            .filter(|&id| usize::from(ends[id + 1] - ends[id]) >= min_rows && cache.resident(b, id))
            .collect();
        ids.sort_unstable_by_key(|&id| (std::cmp::Reverse(ends[id + 1] - ends[id]), id));
        ids
    }
}

pub(crate) struct Mxfp4Sweep<'a> {
    pub layer: Layer<'a>,
    pub cache: &'a Cache,
    pub latent: &'a Batch,
    pub cancel: Option<&'a AtomicBool>,
}

impl Mxfp4Sweep<'_> {
    pub fn run(
        &self,
        experts: &Mxfp4Experts,
        jobs: &[(usize, Vec<usize>)],
        dst: &mut [crate::Row],
    ) -> Result<()> {
        if jobs.is_empty() {
            return Ok(());
        }
        let l = experts.layout;
        let n_x = self.latent.len();
        if n_x == 0 || n_x > MAX_X_ROWS {
            return Err("invalid Nano MXFP4 HMX latent row count".into());
        }
        let staging = experts
            .staging
            .lock()
            .map_err(|_| "MXFP4 HMX staging poisoned")?;
        let x_off = 0usize;
        let y_off = l.x_bytes;
        let d_off = y_off + l.y_bytes;
        let r_off = d_off + l.d_bytes;
        debug_assert!(r_off + l.r_bytes <= staging.io_buf.len);

        // SAFETY: staging mutex gives exclusive access to io_buf/w_buf; all offsets checked.
        unsafe {
            let x_slice = std::slice::from_raw_parts_mut(
                staging.io_buf.ptr.add(x_off).cast::<f32>(),
                n_x * l.k,
            );
            for (row_dst, src) in x_slice.chunks_exact_mut(l.k).zip(self.latent) {
                if src.len() != l.k || src.iter().any(|v| !v.is_finite()) {
                    FAILED.store(true, Ordering::Release);
                    return Err("invalid Nano MXFP4 HMX input".into());
                }
                if src.iter().any(|v| v.abs() > 65_504.0) {
                    return Err("Nano MXFP4 HMX input exceeds FP16 range".into());
                }
                row_dst.copy_from_slice(src);
            }
        }

        // Flatten experts whose route counts exceed MAX_R_PER_BATCH into sub-jobs.
        let mut flat: Vec<(usize, &[usize])> = Vec::with_capacity(jobs.len());
        for (id, routes) in jobs {
            for chunk in routes.chunks(MAX_R_PER_BATCH) {
                flat.push((*id, chunk));
            }
        }
        let mut dst_cursor = 0usize;
        let mut idx = 0usize;
        while idx < flat.len() {
            check_cancel(self.cancel)?;
            let mut batch_e = 0usize;
            let mut total_r = 0usize;
            let mut w_off = 0usize;
            // SAFETY: exclusive staging access for the duration of the synchronous RPC.
            unsafe {
                let d_slice = std::slice::from_raw_parts_mut(
                    staging.io_buf.ptr.add(d_off).cast::<NemoMxfp4Desc>(),
                    BATCH_E,
                );
                let r_slice = std::slice::from_raw_parts_mut(
                    staging.io_buf.ptr.add(r_off).cast::<NemoMxfp4Route>(),
                    MAX_R_PER_BATCH,
                );
                while idx < flat.len()
                    && batch_e < BATCH_E
                    && total_r + flat[idx].1.len() <= MAX_R_PER_BATCH
                {
                    let (id, routes) = flat[idx];
                    let (w1, w2_tr) = self.cache.weights(self.layer.1, id);
                    if w1.len() != l.mat_bytes || w2_tr.len() != l.mat_bytes {
                        return Err("unexpected cached MXFP4 expert size".into());
                    }
                    std::ptr::copy_nonoverlapping(
                        w1.as_ptr(),
                        staging.w_buf.ptr.add(w_off),
                        l.mat_bytes,
                    );
                    std::ptr::copy_nonoverlapping(
                        w2_tr.as_ptr(),
                        staging.w_buf.ptr.add(w_off + l.mat_bytes),
                        l.mat_bytes,
                    );
                    d_slice[batch_e] = NemoMxfp4Desc {
                        w1_slot: staging.w_buf.slot,
                        w1_off: w_off as u32,
                        w2_slot: staging.w_buf.slot,
                        w2_off: (w_off + l.mat_bytes) as u32,
                        route_off: (total_r * size_of::<NemoMxfp4Route>()) as u32,
                        m_rows: routes.len() as u32,
                        reserved: [0, 0],
                    };
                    for (local_i, &route_id) in routes.iter().enumerate() {
                        r_slice[total_r + local_i] = NemoMxfp4Route {
                            src_idx: (route_id / 10) as u32,
                            dst_idx: (total_r + local_i) as u32,
                            weight: 1.0,
                            reserved: 0,
                        };
                    }
                    w_off += 2 * l.mat_bytes;
                    total_r += routes.len();
                    batch_e += 1;
                    idx += 1;
                }
            }

            let args = NemoMxfp4Args {
                x_slot: staging.io_buf.slot,
                x_off: x_off as u32,
                y_slot: staging.io_buf.slot,
                y_off: y_off as u32,
                d_slot: staging.io_buf.slot,
                d_off: d_off as u32,
                r_slot: staging.io_buf.slot,
                r_off: r_off as u32,
                n_x: n_x as u32,
                n_y: total_r as u32,
                k: l.k as u32,
                ff: l.ff as u32,
                e: batch_e as u32,
                flags: oxn::NEMO_MOE_F_W2_TRANSPOSED,
                total_r: total_r as u32,
            };
            let result = self.layer.0.submit.project(Priority::Normal, || {
                let mut rt = self
                    .layer
                    .0
                    .runtime
                    .lock()
                    .map_err(|_| "HMX mutex poisoned")?;
                let ctx = &mut rt.ctx;
                let (res, failed) = self.layer.0.submit.install(move || {
                    let res = ctx.nemo_mxfp4_moe(&args);
                    let failed = res.is_err() && ctx.session_failed();
                    (res, failed)
                });
                if failed {
                    FAILED.store(true, Ordering::Release);
                }
                res
            });
            result?;

            // SAFETY: synchronous RPC completed; y_off covers total_r * l.k f32 elements.
            unsafe {
                let y_slice = std::slice::from_raw_parts(
                    staging.io_buf.ptr.add(y_off).cast::<f32>(),
                    total_r * l.k,
                );
                for (row_dst, row_src) in dst[dst_cursor..dst_cursor + total_r]
                    .iter_mut()
                    .zip(y_slice.chunks_exact(l.k))
                {
                    if row_src.iter().any(|v| !v.is_finite()) {
                        FAILED.store(true, Ordering::Release);
                        return Err("nonfinite Nano MXFP4 HMX output".into());
                    }
                    row_dst.copy_from_slice(row_src);
                }
            }
            dst_cursor += total_r;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_parsing_and_thresholds() {
        assert_eq!(Mode::read(|_| None).unwrap(), Mode::Auto);
        assert_eq!(Mode::read(|_| Some("off".into())).unwrap(), Mode::Off);
        assert_eq!(Mode::read(|_| Some(" AUTO ".into())).unwrap(), Mode::Auto);
        assert_eq!(Mode::read(|_| Some("on".into())).unwrap(), Mode::On);
        assert!(Mode::read(|_| Some("invalid".into())).is_err());
        assert_eq!(Mode::Auto.min_rows(), 32);
        assert_eq!(Mode::On.min_rows(), 16);
    }

    #[test]
    fn planned_budget_for_nano() {
        let b = planned(crate::NANO).unwrap();
        assert_eq!(b, 78_712_832);
    }
}
