//! Zero-repack `OXN_OP_NEMO_MXFP4_MOE` dispatch behind `OXN_NEMO_MXFP4_HMX=off|auto|on|slabs:N|accum:N`.
//!
//! Stages packed MXFP4 expert weights (`W1` row-major + `W2` cache-transposed) directly
//! into reusable rpcmem buffers and submits up to 16 active routed experts in one DSP call.
use super::*;
use crate::{
    cache::{Cache, Expert, Image},
    graph::check_cancel,
};
use oxn::{Buf, NemoMxfp4Args, NemoMxfp4Desc, NemoMxfp4Route};

const BATCH_E: usize = 16;
const MAX_X_ROWS: usize = crate::graph::MAX_PREFILL_BATCH;
const MAX_R_PER_BATCH: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    Auto,
    On,
    Slabs(u8),
    Accum(u8),
}

impl Mode {
    pub fn read(get: impl Fn(&str) -> Option<String>) -> Result<Self> {
        match get("OXN_NEMO_MXFP4_HMX")
            .unwrap_or_else(|| "off".into())
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "" | "off" => Ok(Self::Off),
            "auto" => Ok(Self::Auto),
            "on" => Ok(Self::On),
            v if v.starts_with("slabs:") || v.starts_with("accum:") => v[6..]
                .parse::<u8>()
                .ok()
                .filter(|n| (1..=32).contains(n))
                .map(|n| {
                    if v.starts_with("accum:") {
                        Self::Accum(n)
                    } else {
                        Self::Slabs(n)
                    }
                })
                .ok_or_else(|| "expected slabs:1..32 or accum:1..32".into()),
            other => Err(format!(
                "invalid OXN_NEMO_MXFP4_HMX={other:?} (expected off|auto|on|slabs:N|accum:N)"
            )),
        }
    }

    pub fn slabs(self) -> usize {
        match self {
            Self::Slabs(n) | Self::Accum(n) => usize::from(n),
            _ => 0,
        }
    }

    pub fn pools(self) -> usize {
        self.slabs().div_ceil(16)
    }

    pub const fn enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Minimum tokens routed to an expert before dispatching to Hexagon v73 HMX.
    pub const fn min_rows(self) -> usize {
        match self {
            Self::Off => usize::MAX,
            Self::Auto => 32,
            Self::On | Self::Slabs(_) | Self::Accum(_) => 16,
        }
    }

    pub fn hash(self, h: &mut blake3::Hasher) {
        match self {
            Self::Off => {}
            Self::Auto => {
                h.update(b":mxfp4_hmx:auto:fp16-strip-v3");
            }
            Self::Accum(n) => {
                h.update(b":mxfp4_hmx:accum:fp16-expert-order-v2");
                h.update(&[n]);
            }
            Self::Slabs(n) => {
                h.update(b":mxfp4_hmx:slabs:fp16-strip-v3");
                h.update(&[n]);
            }
            Self::On => {
                h.update(b":mxfp4_hmx:on:fp16-strip-v3");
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

pub fn planned(s: Shape, mode: Mode) -> Result<usize> {
    let l = Layout::new(s)?;
    let per_pool = l.w_buf_bytes + l.io_buf_bytes;
    Ok(per_pool * mode.pools().max(1)
        + mode.slabs() * SLAB
        + mode.pools() * (ACT + OUT + COMMANDS + 8 * l.mat_bytes))
}

// One byte per output tile. Nano needs 128 for W1 and 24 for W2.
// Keep both planes 128-byte aligned for the device.
const EMAX_BYTES: usize = 256;
const EMAX_TAG: u32 = 0x454d4158;

fn tile_maxima(w1: &[u8], w2: &[u8], k: usize, ff: usize, dst: &mut [u8]) {
    dst.fill(0);
    for (out, strip) in dst.iter_mut().zip(w1.chunks_exact(k * 17)) {
        *out = strip
            .iter()
            .step_by(17)
            .copied()
            .filter(|&v| v != 255)
            .max()
            .unwrap_or(0);
    }
    for row in w2[..ff / 32 * k].chunks_exact(k) {
        for (out, col) in dst[128..].iter_mut().zip(row.as_chunks::<32>().0) {
            for &v in col {
                if v != 255 {
                    *out = (*out).max(v);
                }
            }
        }
    }
}

fn slab_range(layer: usize, pools: usize, capacity: usize) -> std::ops::Range<usize> {
    let layers = MOE_LAYERS.div_ceil(pools);
    let i = layer / pools;
    i * capacity / layers..(i + 1) * capacity / layers
}

struct Staging {
    w_buf: Buf,
    io_buf: Buf,
    slabs: Vec<Buf>,
    // Immutable once populated. Each layer gets an equal share, filled in
    // descending route count. A later miss cannot evict an in-flight weight.
    pinned: HashMap<(usize, usize), usize>,
    per_slab: usize,
    used: [usize; 40],
    pools: usize,
}

impl Staging {
    fn new(ctx: &NpuCtx, session: usize, count: usize, l: Layout) -> Result<Self> {
        let alloc = |len| -> Result<Buf> {
            let buf = ctx.alloc_aux_buf(session, len)?;
            if buf.len < len || buf.slot as usize >= oxn::MAX_SLOTS - 1 {
                return Err("Nano MXFP4 HMX staging exceeds session".into());
            }
            Ok(buf)
        };
        let w_buf = alloc(l.w_buf_bytes)?;
        let io_buf = alloc(l.io_buf_bytes)?;
        let slabs = (0..count)
            .map(|_| alloc(SLAB))
            .collect::<Result<Vec<_>>>()?;
        let pools = (ctx.sessions() - 1).max(1);
        let per_slab = SLAB / (2 * l.mat_bytes + EMAX_BYTES);

        Ok(Self {
            w_buf,
            io_buf,
            slabs,
            pinned: HashMap::new(),
            per_slab,
            used: [0; 40],
            pools,
        })
    }

    fn weight(
        &mut self,
        layer: usize,
        id: usize,
        scratch: usize,
        sweep: &Mxfp4Sweep<'_>,
        bytes: usize,
        image: Option<&Image>,
    ) -> Result<(u32, usize, [u32; 2])> {
        let pair = 2 * bytes;
        let locate = |index: usize| {
            (
                self.slabs[index / self.per_slab],
                (index % self.per_slab) * (pair + EMAX_BYTES),
            )
        };
        if let Some(&index) = self.pinned.get(&(layer, id)) {
            let (buf, off) = locate(index);
            return Ok((buf.slot, off, [EMAX_TAG, 0]));
        }
        let cache = sweep.cache;

        let (w1, w2) = if cache.resident(layer, id) {
            cache.weights(layer, id)
        } else {
            let data: &[u8] = match image.ok_or("missing cold expert")? {
                Image::Slot(v) => v,
                Image::Converted(v) => v,
            };
            if data.len() != pair {
                return Err("unexpected cold MXFP4 expert size".into());
            }
            data.split_at(bytes)
        };
        if w1.len() != bytes || w2.len() != bytes {
            return Err("unexpected cached MXFP4 expert size".into());
        }
        let mut range = slab_range(
            moe_index(layer)?,
            self.pools,
            self.slabs.len() * self.per_slab,
        );
        let index = range.nth(self.used[layer]);
        let (buf, off) = index.map(locate).unwrap_or((self.w_buf, scratch * pair));
        let len = pair + if index.is_some() { EMAX_BYTES } else { 0 };
        if off + len > buf.len {
            return Err("short Nano expert slab".into());
        }
        // SAFETY: exclusive staging lock, fresh disjoint slab entry or unique
        // scratch row. The source belongs to the separate CPU expert cache.
        let dst = unsafe { std::slice::from_raw_parts_mut(buf.ptr.add(off), len) };
        dst[..bytes].copy_from_slice(w1);
        dst[bytes..pair].copy_from_slice(w2);
        if let Some(index) = index {
            let shape = cache.shape();
            tile_maxima(w1, w2, shape.latent, shape.hidden, &mut dst[pair..]);
            self.used[layer] += 1;
            self.pinned.insert((layer, id), index);
        }
        Ok((
            buf.slot,
            off,
            if index.is_some() {
                [EMAX_TAG, 0]
            } else {
                [0, 0]
            },
        ))
    }
}

pub(crate) struct Mxfp4Experts {
    pub mode: Mode,
    layout: Layout,
    staging: Vec<Mutex<Staging>>,
    aux: Option<oxn::linear::NanoAux>,
}

impl Mxfp4Experts {
    pub fn new(ctx: &NpuCtx, mode: Mode, s: Shape) -> Result<Self> {
        let layout = Layout::new(s)?;
        let mut staging = Vec::new();
        if mode.pools() == 0 {
            staging.push(Mutex::new(Staging::new(ctx, 0, 0, layout)?));
        } else {
            for session in 1..=mode.pools() {
                let count = (mode.slabs() + mode.pools() - session) / mode.pools();
                staging.push(Mutex::new(Staging::new(ctx, session, count, layout)?));
            }
        }
        Ok(Self {
            mode,
            layout,
            staging,
            aux: ctx.nano_aux(),
        })
    }

    pub fn pinned(&self, layer: usize, id: usize) -> bool {
        moe_index(layer).is_ok_and(|i| {
            self.staging[i % self.staging.len()]
                .lock()
                .is_ok_and(|s| s.pinned.contains_key(&(layer, id)))
        })
    }

    /// Slabs also serve cold experts. Legacy modes retain the LFU gate.
    pub fn select(&self, b: usize, cache: &Cache, ends: &[u16]) -> Vec<usize> {
        let min_rows = self.mode.min_rows();
        let mut ids: Vec<_> = (0..ends.len() - 1)
            .filter(|&id| {
                usize::from(ends[id + 1] - ends[id]) >= min_rows
                    && (self.mode.pools() > 0 || cache.resident(b, id))
            })
            .collect();
        ids.sort_unstable_by_key(|&id| (std::cmp::Reverse(ends[id + 1] - ends[id]), id));
        ids
    }
}

pub(crate) struct Mxfp4Sweep<'a> {
    pub layer: Layer<'a>,
    pub cache: &'a Cache,
    pub weights: &'a [Expert],
    pub latent: &'a Batch,
    pub cancel: Option<&'a AtomicBool>,
}

impl Mxfp4Sweep<'_> {
    pub fn run(
        &self,
        experts: &Mxfp4Experts,
        jobs: &[(usize, Vec<usize>)],
        dst: &mut [crate::Row],
        route_weights: Option<&[f32]>,
    ) -> Result<()> {
        if jobs.is_empty() {
            return Ok(());
        }
        let l = experts.layout;
        let n_x = self.latent.len();
        if self.layer.1 >= 40 || n_x == 0 || n_x > MAX_X_ROWS {
            return Err("invalid Nano MXFP4 HMX latent row count".into());
        }
        let mut staging = experts.staging[moe_index(self.layer.1)? % experts.staging.len()]
            .lock()
            .map_err(|_| "MXFP4 HMX staging poisoned")?;
        let x_off = 0usize;
        let y_off = l.x_bytes;
        let d_off = y_off + l.y_bytes;
        let r_off = d_off + l.d_bytes;
        debug_assert!(r_off + l.r_bytes <= staging.io_buf.len);

        // SAFETY: staging mutex gives exclusive access to io_buf/w_buf; all offsets checked.
        unsafe {
            if let Some(weights) = route_weights {
                if weights.len() != 10 * n_x || dst.len() != n_x || n_x > MAX_R_PER_BATCH {
                    return Err("invalid Nano accumulated output".into());
                }
                // Y is shared by all synchronous batches of this layer.
                staging
                    .io_buf
                    .ptr
                    .add(y_off)
                    .write_bytes(0, n_x * l.k * size_of::<f32>());
            }
            let x_slice = std::slice::from_raw_parts_mut(
                staging.io_buf.ptr.add(x_off).cast::<f32>(),
                n_x * l.k,
            );
            x_slice
                .chunks_exact_mut(l.k)
                .zip(self.latent.iter())
                .try_for_each(|(row_dst, src)| -> Result<()> {
                    if src.len() != l.k || src.iter().any(|v| !v.is_finite()) {
                        FAILED.store(true, Ordering::Release);
                        return Err("invalid Nano MXFP4 HMX input".into());
                    }
                    if src.iter().any(|v| v.abs() > 65_504.0) {
                        return Err("Nano MXFP4 HMX input exceeds FP16 range".into());
                    }
                    row_dst.copy_from_slice(src);
                    Ok(())
                })?;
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
            // Bound outstanding images to four pairs, matching the planned
            // transient budget. Use the dedicated I/O pool, not compute workers.
            let cache = self.cache;
            let layer = self.layer.1;
            let mut end = idx;
            let mut rows = 0;
            for &(_, routes) in flat[idx..].iter().take(BATCH_E) {
                if rows + routes.len() > MAX_R_PER_BATCH {
                    break;
                }
                rows += routes.len();
                end += 1;
            }
            let shape = cache.shape();
            let sidecar = cache.sidecar.as_deref();
            let weights = self.weights;
            let mut staged = Vec::with_capacity(end - idx);
            for group in flat[idx..end].chunks(4) {
                check_cancel(self.cancel)?;
                let missing: Vec<_> = group
                    .iter()
                    .map(|j| j.0)
                    .filter(|&id| {
                        !staging.pinned.contains_key(&(layer, id)) && !cache.resident(layer, id)
                    })
                    .collect();
                let images = if missing.is_empty() {
                    HashMap::new()
                } else {
                    cache.io.readers.install(|| {
                        missing
                            .par_iter()
                            .map(|&id| {
                                crate::cache::load_hint(
                                    layer * shape.experts + id,
                                    &weights[id],
                                    shape,
                                    sidecar,
                                )
                                .map(|v| (id, v))
                            })
                            .collect::<Result<HashMap<_, _>>>()
                    })?
                };
                for &(id, _) in group {
                    staged.push(staging.weight(
                        layer,
                        id,
                        staged.len(),
                        self,
                        l.mat_bytes,
                        images.get(&id),
                    )?);
                }
            }
            let mut batch_e = 0usize;
            let mut total_r = 0usize;
            let session = staging.io_buf.session as usize;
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
                for (slot, w_off, reserved) in staged {
                    let (_, routes) = flat[idx];
                    d_slice[batch_e] = NemoMxfp4Desc {
                        w1_slot: slot,
                        w1_off: w_off as u32,
                        w2_slot: slot,
                        w2_off: (w_off + l.mat_bytes) as u32,
                        route_off: (total_r * size_of::<NemoMxfp4Route>()) as u32,
                        m_rows: routes.len() as u32,
                        reserved,
                    };
                    for (local_i, &route_id) in routes.iter().enumerate() {
                        r_slice[total_r + local_i] = NemoMxfp4Route {
                            src_idx: (route_id / 10) as u32,
                            dst_idx: if route_weights.is_some() {
                                route_id / 10
                            } else {
                                total_r + local_i
                            } as u32,
                            weight: route_weights.map_or(1., |weights| weights[route_id]),
                            reserved: 0,
                        };
                    }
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
                n_y: if route_weights.is_some() {
                    n_x
                } else {
                    total_r
                } as u32,
                k: l.k as u32,
                ff: l.ff as u32,
                e: batch_e as u32,
                flags: oxn::NEMO_MOE_F_W2_TRANSPOSED
                    | if route_weights.is_some() {
                        oxn::NEMO_MOE_F_Y_ACCUM
                    } else {
                        0
                    },
                total_r: total_r as u32,
            };
            let result = self.layer.0.submit.project(Priority::Normal, || {
                let (res, failed) = self.layer.0.submit.install(|| -> Result<_> {
                    if let Some(aux) = &experts.aux {
                        let res = aux.run(session, &args);
                        let failed = res.is_err() && aux.failed();
                        Ok((res, failed))
                    } else {
                        let mut rt = self
                            .layer
                            .0
                            .runtime
                            .lock()
                            .map_err(|_| "HMX mutex poisoned")?;
                        let res = rt.ctx.nemo_mxfp4_moe(&args);
                        let failed = res.is_err() && rt.ctx.session_failed();
                        Ok((res, failed))
                    }
                })?;
                if failed {
                    FAILED.store(true, Ordering::Release);
                }
                res
            });
            result?;

            if route_weights.is_some() && idx < flat.len() {
                continue;
            }
            let read_rows = args.n_y as usize;
            // SAFETY: synchronous RPC completed and both possible row counts
            // fit the fixed Y mapping. Accumulated output is read only once.
            unsafe {
                let y_slice = std::slice::from_raw_parts(
                    staging.io_buf.ptr.add(y_off).cast::<f32>(),
                    read_rows * l.k,
                );
                for (row_dst, row_src) in dst[dst_cursor..dst_cursor + read_rows]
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
            dst_cursor += read_rows;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_parsing_and_thresholds() {
        assert_eq!(Mode::read(|_| None).unwrap(), Mode::Off);
        assert_eq!(Mode::read(|_| Some("off".into())).unwrap(), Mode::Off);
        assert_eq!(Mode::read(|_| Some(" AUTO ".into())).unwrap(), Mode::Auto);
        assert_eq!(Mode::read(|_| Some("on".into())).unwrap(), Mode::On);
        assert!(Mode::read(|_| Some("invalid".into())).is_err());
        assert_eq!(Mode::Auto.min_rows(), 32);
        assert_eq!(Mode::On.min_rows(), 16);
    }

    #[test]
    fn arithmetic_modes_isolate_snapshots() {
        let mut seen = std::collections::HashSet::new();
        for value in ["off", "on", "auto", "slabs:4", "slabs:17", "accum:4"] {
            let mut h = blake3::Hasher::new();
            Mode::read(|_| Some(value.into())).unwrap().hash(&mut h);
            assert!(seen.insert(h.finalize()));
        }
    }

    #[test]
    fn tile_maxima_ignore_reserved_codes_and_padding() {
        let mut w1 = vec![0; 64 * 2 * 17];
        w1[17] = 255;
        w1[1] = 254;
        w1[34] = 132;
        w1[64 * 17] = 146;
        let mut w2 = vec![0; w1.len()];
        w2[31] = 125;
        w2[32] = 255;
        w2[96] = 144;
        w2[128] = 250;
        let mut out = [0xff; EMAX_BYTES];
        tile_maxima(&w1, &w2, 64, 64, &mut out);
        assert_eq!(&out[..3], &[132, 146, 0]);
        assert_eq!(&out[128..131], &[125, 144, 0]);
    }

    #[test]
    fn slab_ranges_cover_each_pool_once() {
        for pools in 1..=2 {
            for capacity in [1, 39, 78, 624] {
                for pd in 0..pools {
                    let slots: Vec<_> = (pd..MOE_LAYERS)
                        .step_by(pools)
                        .flat_map(|layer| slab_range(layer, pools, capacity))
                        .collect();
                    assert_eq!(slots, (0..capacity).collect::<Vec<_>>());
                }
            }
        }
    }

    #[test]
    fn planned_budget_for_nano() {
        let b = planned(crate::NANO, Mode::On).unwrap();
        assert_eq!(b, 78_712_832);
        for n in [1, 16, 17, 32] {
            let mode = Mode::read(|_| Some(format!("slabs:{n}"))).unwrap();
            assert_eq!(
                planned(crate::NANO, mode).unwrap(),
                n * SLAB
                    + mode.pools()
                        * (ACT
                            + OUT
                            + COMMANDS
                            + b
                            + 8 * Layout::new(crate::NANO).unwrap().mat_bytes)
            );
        }
        for bad in ["slabs:0", "slabs:33", "slabs:"] {
            assert!(Mode::read(|_| Some(bad.into())).is_err());
        }
    }
}
