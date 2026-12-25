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
use std::time::{Duration, Instant};

const BATCH_E: usize = 16;
#[cfg(target_os = "linux")]
const _: () = assert!(BATCH_E == crate::cache::STREAM_SLOTS);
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
        let w_buf_bytes = BATCH_E * stride(2 * mat_bytes);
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
        + mode.pools() * (ACT + OUT + COMMANDS + (8 + 2 * BATCH_E) * l.mat_bytes))
}

// 128 W1 maxima in 96 bytes plus up to 32 W2 maxima. Fall back to the
// original full-width trailer if any W1 exponent is outside 96..=159.
const EMAX_BYTES: usize = 128;
const EMAX_TAG: u32 = 0x364d4158;
const FULL_TAG: u32 = 0x454d4158;

// Keep every packed sidecar destination page aligned for O_DIRECT.
fn stride(pair: usize) -> usize {
    (pair + 2 * EMAX_BYTES).next_multiple_of(4096)
}

fn tile_maxima(w1: &[u8], k: usize, dst: &mut [u8]) {
    dst.fill(0);
    for (out, strip) in dst.iter_mut().zip(w1.chunks_exact(k * 17)) {
        let mut lanes = [0u8; 16];
        for block in strip.as_chunks::<{ 16 * 17 }>().0 {
            for (i, lane) in lanes.iter_mut().enumerate() {
                let e = block[i * 17];
                if e != 255 {
                    *lane = (*lane).max(e);
                }
            }
        }
        *out = lanes.into_iter().max().unwrap();
    }
}

fn trailer(data: &[u8], k: usize, ff: usize, dst: &mut [u8]) -> u32 {
    let (w1, w2) = data.split_at(data.len() / 2);
    let (up, down) = dst.split_at_mut(EMAX_BYTES);
    tile_maxima(w1, k, up);
    down.fill(0);
    for row in w2[..ff / 32 * k].chunks_exact(k) {
        for (out, col) in down.iter_mut().zip(row.as_chunks::<32>().0) {
            for &v in col {
                if v != 255 {
                    *out = (*out).max(v);
                }
            }
        }
    }
    if !up[..ff / 32].iter().all(|v| (96..160).contains(v)) {
        return FULL_TAG;
    }
    up[ff / 32..].fill(96);
    // Pack in place from the front. Four 6-bit indices occupy three bytes.
    for i in 0..32 {
        let mut bits = 0u32;
        for j in 0..4 {
            bits |= u32::from(up[4 * i + j] - 96) << (6 * j);
        }
        up[3 * i..3 * i + 3].copy_from_slice(&bits.to_le_bytes()[..3]);
    }
    up[96..].copy_from_slice(&down[..32]);
    EMAX_TAG
}

fn slab_range(layer: usize, pools: usize, capacity: usize) -> std::ops::Range<usize> {
    let layers = MOE_LAYERS.div_ceil(pools);
    let i = layer / pools;
    i * capacity / layers..(i + 1) * capacity / layers
}

fn image_bytes(image: &Image) -> &[u8] {
    match image {
        Image::Slot(v) => v,
        Image::Converted(v) => v,
    }
}

#[derive(Clone, Copy)]
enum Input<'a> {
    Legacy,
    // Only Linux supplies completed asynchronous reads.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    Packed(&'a [u8]),
    #[cfg(target_os = "linux")]
    Short,
    #[cfg(target_os = "linux")]
    Invalid,
    #[cfg(target_os = "linux")]
    Missing,
}

type BatchWeights = [(u32, usize, [u32; 2]); BATCH_E];

struct Staging {
    alternate: Option<[Buf; 2]>,
    w_buf: Buf,
    io_buf: Buf,
    slabs: Vec<Buf>,
    // A layer's first sweep measures the demand beyond its guaranteed
    // share. Freeze the weights before lending any spare slots.
    demand: Option<[usize; MOE_LAYERS]>,
    pinned: HashMap<(usize, usize), (usize, u32)>,
    per_slab: usize,
    used: [usize; 40],
    compact: u64,
    ring_pairs: u64,
    fallback: [u64; 3],
    in_place: u64,
    hits: u64,
    pools: usize,
    copy_pack: Duration,
    sync_wait: Duration,
    rpc: Duration,
    dsp_us: u64,
}

fn slab_slots(
    layer: usize,
    pools: usize,
    capacity: usize,
    demand: Option<&[usize; MOE_LAYERS]>,
) -> impl ExactSizeIterator<Item = usize> {
    let base = if demand.is_some() {
        capacity * 3 / 4
    } else {
        capacity
    };
    let fixed = slab_range(layer, pools, base);
    let mut bonus = 0..0;
    if let Some(scores) = demand {
        let mut total = 0;
        let mut before = 0;
        for i in (layer % pools..MOE_LAYERS).step_by(pools) {
            if scores[i] == 0 {
                total = 0;
                break;
            }
            if i < layer {
                before += scores[i];
            }
            total += scores[i];
        }
        if total > 0 {
            let boundary = |n| base + (capacity - base) * n / total;
            bonus = boundary(before)..boundary(before + scores[layer]);
        }
    }
    (0..fixed.len() + bonus.len()).map(move |i| {
        if i < fixed.len() {
            fixed.start + i
        } else {
            bonus.start + (i - fixed.len())
        }
    })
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
        let per_slab = SLAB / stride(2 * l.mat_bytes);

        Ok(Self {
            // Auxiliary sessions are exclusively MXFP4. Dense operations use PD 0.
            alternate: if session != 0 && pools == 2 {
                Some([ctx.act_buf_info(session, 0)?, ctx.out_buf_info(session)?])
            } else {
                None
            },
            w_buf,
            io_buf,
            slabs,
            demand: (std::env::var("OXE_NEMO_HOT_SLABS").as_deref() == Ok("1"))
                .then_some([0; MOE_LAYERS]),
            pinned: HashMap::with_capacity(count * per_slab),
            per_slab,
            used: [0; 40],
            compact: 0,
            ring_pairs: 0,
            fallback: [0; 3],
            in_place: 0,
            hits: 0,
            pools,
            copy_pack: Duration::ZERO,
            sync_wait: Duration::ZERO,
            rpc: Duration::ZERO,
            dsp_us: 0,
        })
    }

    #[cfg(target_os = "linux")]
    fn submit(
        &self,
        sweep: &Mxfp4Sweep<'_>,
        batch: &[(usize, &[usize])],
        bank: usize,
        ring: &mut crate::cache::SlabStream,
        pack: &crate::pack_cache::PackCache,
    ) -> Result<()> {
        let layer = sweep.layer.1;
        let cache = sweep.cache;
        // Route chunks from one expert are consecutive.
        let jobs = batch.iter().enumerate().filter_map(|(i, &(id, _))| {
            if (i != 0 && batch[i - 1].0 == id)
                || self.pinned.contains_key(&(layer, id))
                || cache.resident(layer, id)
            {
                return None;
            }
            let key = layer * cache.shape().experts + id;
            Some((key, pack.span(key)?))
        });
        ring.start(bank, jobs).map_err(|e| e.to_string())
    }

    #[cfg(target_os = "linux")]
    fn prepare(
        &mut self,
        sweep: &Mxfp4Sweep<'_>,
        batch: &[(usize, &[usize])],
        following: &[(usize, &[usize])],
        bank: usize,
        ring: &mut crate::cache::SlabStream,
        pack: &crate::pack_cache::PackCache,
    ) -> Result<BatchWeights> {
        let start = Instant::now();
        ring.finish().map_err(|e| e.to_string())?;
        // The previous RPC reads its own copy. Its anonymous bank is already
        // free, so issue the following batch before validating this one.
        if !following.is_empty() {
            self.submit(sweep, following, 1 - bank, ring, pack)?;
        }
        self.sync_wait += start.elapsed();
        let start = Instant::now();
        let layer = sweep.layer.1;
        let mut valid = [false; BATCH_E];
        let validate = |offset: usize, inputs: &mut [bool]| {
            for (i, slot) in inputs.iter_mut().enumerate() {
                let key = layer * sweep.cache.shape().experts + batch[offset + i].0;
                *slot = ring
                    .get(bank, key)
                    .is_some_and(|data| pack.valid(key, data));
            }
        };
        let (left, right) = valid[..batch.len()].split_at_mut(batch.len() / 2);
        let workers = sweep
            .layer
            .0
            .mxfp4_experts
            .as_ref()
            .and_then(|e| e.workers.as_ref())
            .ok_or("missing Nano slab workers")?;
        workers.in_place_scope(|scope| {
            scope.spawn(|_| validate(0, left));
            validate(batch.len() / 2, right);
        });
        let mut staged = [(0, 0, [0; 2]); BATCH_E];
        for (i, &(id, _)) in batch.iter().enumerate() {
            let key = layer * sweep.cache.shape().experts + id;
            let input = match ring.get(bank, key) {
                Some(data) if valid[i] => Input::Packed(data),
                Some(_) => Input::Invalid,
                None if ring.short(bank, key) => Input::Short,
                None => Input::Missing,
            };
            staged[i] = self.weight(
                layer,
                id,
                bank * BATCH_E + i,
                sweep,
                crate::cache::SLAB_PAIR_BYTES / 2,
                input,
            )?;
        }
        self.copy_pack += start.elapsed();
        Ok(staged)
    }

    fn weight(
        &mut self,
        layer: usize,
        id: usize,
        scratch: usize,
        sweep: &Mxfp4Sweep<'_>,
        bytes: usize,
        image: Input<'_>,
    ) -> Result<(u32, usize, [u32; 2])> {
        let pair = 2 * bytes;
        let locate = |index: usize| {
            (
                self.slabs[index / self.per_slab],
                (index % self.per_slab) * stride(pair),
            )
        };
        if let Some(&(index, tag)) = self.pinned.get(&(layer, id)) {
            self.hits += 1;
            let (buf, off) = locate(index);
            return Ok((buf.slot, off, [tag, 0]));
        }
        let cache = sweep.cache;

        let mut range = slab_slots(
            moe_index(layer)?,
            self.pools,
            self.slabs.len() * self.per_slab,
            self.demand.as_ref(),
        );
        let index = range.nth(self.used[layer]);
        let (buf, off) = if let Some(index) = index {
            locate(index)
        } else if scratch < BATCH_E {
            (self.w_buf, scratch * stride(pair))
        } else {
            let [act, out] = self.alternate.ok_or("missing auxiliary buffers")?;
            let row = scratch - BATCH_E;
            let split = act.len / stride(pair);
            if row < split {
                (act, row * stride(pair))
            } else {
                (out, (row - split) * stride(pair))
            }
        };
        let tagged = !self.slabs.is_empty();
        let len = pair + if tagged { 2 * EMAX_BYTES } else { 0 };
        if off + len > buf.len {
            return Err("short Nano expert slab".into());
        }
        // SAFETY: exclusive staging lock, fresh disjoint slab entry or unique
        // scratch row in the bank opposite any in-flight RPC.
        let dst = unsafe { std::slice::from_raw_parts_mut(buf.ptr.add(off), len) };
        let shape = cache.shape();
        let key = layer * shape.experts + id;
        if cache.resident(layer, id) {
            let (w1, w2) = cache.weights(layer, id);
            if w1.len() != bytes || w2.len() != bytes {
                return Err("unexpected cached MXFP4 expert size".into());
            }
            dst[..bytes].copy_from_slice(w1);
            dst[bytes..pair].copy_from_slice(w2);
        } else if !matches!(image, Input::Legacy)
            || !cache.sidecar.as_deref().is_some_and(|pack| {
                pack.span(key).is_some_and(|span| {
                    span.len == pair
                        && span
                            .read_into(&mut dst[..pair])
                            .is_ok_and(|r| r == (0..pair))
                        && pack.valid(key, &dst[..pair])
                })
            })
        {
            let loaded;
            let data = if let Input::Packed(v) = image {
                self.ring_pairs += 1;
                v
            } else {
                let pack = match image {
                    #[cfg(target_os = "linux")]
                    Input::Short | Input::Invalid => {
                        self.fallback[usize::from(matches!(image, Input::Invalid))] += 1;
                        // Bypass the failed sidecar, including inside Job::load.
                        None
                    }
                    #[cfg(target_os = "linux")]
                    Input::Missing => {
                        self.fallback[2] += 1;
                        cache.sidecar.as_deref()
                    }
                    _ => cache.sidecar.as_deref(),
                };
                loaded = crate::cache::load_hint(key, &sweep.weights[id], shape, pack)?;
                image_bytes(&loaded)
            };
            if data.len() != pair {
                return Err("unexpected cold MXFP4 expert size".into());
            }
            dst[..pair].copy_from_slice(data);
        } else {
            self.in_place += 1;
        }
        let tag = if tagged {
            let (data, meta) = dst.split_at_mut(pair);
            trailer(data, shape.latent, shape.hidden, meta)
        } else {
            0
        };
        // SAFETY: `dst` points to mapped `rpcmem` slab/scratch exclusively owned under `Staging`.
        unsafe {
            oxn::cache::dcache_clean(dst.as_ptr(), dst.len());
        }
        self.compact += u64::from(tag == EMAX_TAG);
        if let Some(index) = index {
            self.used[layer] += 1;
            self.pinned.insert((layer, id), (index, tag));
        }
        Ok((buf.slot, off, [tag, 0]))
    }
}

pub(crate) struct Mxfp4Experts {
    pub mode: Mode,
    layout: Layout,
    staging: Vec<Mutex<Staging>>,
    #[cfg(target_os = "linux")]
    stream: Option<Mutex<crate::cache::SlabStream>>,
    aux: Option<oxn::linear::NanoAux>,
    #[cfg(target_os = "linux")]
    workers: Option<rayon::ThreadPool>,
}

#[cfg(target_os = "linux")]
fn open_stream(
    request: &str,
    mode: Mode,
    layout: Layout,
    open: impl FnOnce() -> std::io::Result<crate::cache::SlabStream>,
) -> Result<Option<Mutex<crate::cache::SlabStream>>> {
    if !matches!(request, "1" | "auto") {
        return Ok(None);
    }
    if mode.pools() != 2 || layout.mat_bytes * 2 != crate::cache::SLAB_PAIR_BYTES {
        if request == "1" {
            eprintln!("OXE_NEMO_EARLY_SLAB_IO=1 requires two pools and 816-page pairs (got {} pools, {} bytes)",mode.pools(),layout.mat_bytes*2);
        }
        return Ok(None);
    }
    match open() {
        Ok(stream) => Ok(Some(Mutex::new(stream))),
        Err(e) if request == "auto" => {
            eprintln!("Nano slab io_uring unavailable ({e}), using legacy I/O");
            Ok(None)
        }
        Err(e) => Err(format!("OXE_NEMO_EARLY_SLAB_IO=1: {e}")),
    }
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
        #[cfg(target_os = "linux")]
        let stream = open_stream(
            &std::env::var("OXE_NEMO_EARLY_SLAB_IO").unwrap_or_default(),
            mode,
            layout,
            crate::cache::SlabStream::new,
        )?;
        #[cfg(target_os = "linux")]
        let workers = stream
            .as_ref()
            .map(|_| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(2)
                    .thread_name(|i| format!("nano-slab-{i}"))
                    .build()
            })
            .transpose()
            .map_err(|e| e.to_string())?;
        Ok(Self {
            mode,
            layout,
            staging,
            #[cfg(target_os = "linux")]
            stream,
            aux: ctx.nano_aux(),
            #[cfg(target_os = "linux")]
            workers,
        })
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn fixed_slots(&self) -> usize {
        self.stream.as_ref().map_or(0, |r| r.lock().unwrap().fixed)
    }

    pub fn append_stats(&self, stats: &mut String) {
        use std::fmt::Write;
        #[cfg(target_os = "linux")]
        if let Some(stream) = &self.stream {
            if let Ok(r) = stream.try_lock() {
                let _ = write!(
                    stats,
                    " slab_fixed_pairs={} slab_ordinary_pairs={}",
                    r.fixed_pairs, r.ordinary_pairs
                );
            }
        }
        let mut counts = [0u64; 4];
        let mut fallback = [0u64; 3];
        let mut copy = Duration::ZERO;
        let mut wait = Duration::ZERO;
        let mut rpc = Duration::ZERO;
        let mut dsp = 0;
        for slot in &self.staging {
            let Ok(s) = slot.try_lock() else { return };
            for (sum, n) in fallback.iter_mut().zip(s.fallback) {
                *sum += n;
            }
            copy += s.copy_pack;
            wait += s.sync_wait;
            rpc += s.rpc;
            dsp += s.dsp_us;
            for (total, n) in counts
                .iter_mut()
                .zip([s.hits, s.in_place, s.ring_pairs, s.compact])
            {
                *total += n;
            }
        }
        let [short, invalid, missing] = fallback;
        let _=write!(stats," slab_fallback_pairs={} slab_short_pairs={short} slab_invalid_pairs={invalid} slab_missing_pairs={missing}",short+invalid+missing);
        let [hits, in_place, ring, compact] = counts;
        let _ = write!(
            stats,
            " slab_hits={hits} slab_in_place={in_place} slab_ring_pairs={ring} emax_128={compact} \
             copy_pack_ms={:.3} sync_wait_ms={:.3} aux_session_ms={:.3} mxfp4_hmx_dsp_ms={:.3}",
            copy.as_secs_f64() * 1000.,
            wait.as_secs_f64() * 1000.,
            rpc.as_secs_f64() * 1000.,
            dsp as f64 / 1000.
        );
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
        let ordinal = moe_index(self.layer.1)?;
        let cap = staging.slabs.len() * staging.per_slab;
        let guaranteed = slab_range(ordinal, staging.pools, cap * 3 / 4).len();
        if let Some(scores) = staging.demand.as_mut() {
            // Jobs are ranked by route count. Bound the score even for
            // synthetic inputs. Zero denotes a layer not yet observed.
            if scores[ordinal] == 0 {
                scores[ordinal] = 1 + jobs
                    .iter()
                    .skip(guaranteed)
                    .map(|j| j.1.len())
                    .sum::<usize>()
                    .min(10 * MAX_X_ROWS);
            }
        }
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
                let y_bytes = n_x * l.k * size_of::<f32>();
                staging.io_buf.ptr.add(y_off).write_bytes(0, y_bytes);
                oxn::cache::dcache_clean_invalidate(staging.io_buf.ptr.add(y_off), y_bytes);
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
            oxn::cache::dcache_clean(staging.io_buf.ptr.add(x_off), n_x * l.k * size_of::<f32>());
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
        #[cfg(target_os = "linux")]
        let cache = self.cache;
        let layer = self.layer.1;
        let batch_end = |start: usize| {
            let mut rows = 0;
            start
                + flat[start..]
                    .iter()
                    .take(BATCH_E)
                    .take_while(|(_, routes)| {
                        rows += routes.len();
                        rows <= MAX_R_PER_BATCH
                    })
                    .count()
        };
        #[cfg(target_os = "linux")]
        let mut pending: Option<crate::cache::PackedBatch> = None;
        #[cfg(target_os = "linux")]
        let mut stream = experts
            .stream
            .as_ref()
            .zip(cache.sidecar.as_deref())
            .map(|(r, pack)| {
                r.lock()
                    .map(|guard| (guard, pack))
                    .map_err(|_| "Nano slab ring poisoned")
            })
            .transpose()?;
        #[cfg(target_os = "linux")]
        let mut bank = 0;
        #[cfg(target_os = "linux")]
        let mut ready = None;
        while idx < flat.len() {
            check_cancel(self.cancel)?;
            let end = batch_end(idx);
            #[cfg(target_os = "linux")]
            let images = {
                let start = Instant::now();
                let images = pending
                    .take()
                    .zip(cache.sidecar.as_deref())
                    .map(|(batch, pack)| batch.finish(pack));
                if let Some((r, pack)) = &mut stream {
                    if idx == 0 {
                        staging.submit(self, &flat[idx..end], bank, r, pack)?;
                        staging.sync_wait += start.elapsed();
                        ready = Some(staging.prepare(
                            self,
                            &flat[idx..end],
                            &flat[end..batch_end(end)],
                            bank,
                            r,
                            pack,
                        )?);
                    }
                } else {
                    staging.sync_wait += start.elapsed();
                }
                images
            };
            #[cfg(not(target_os = "linux"))]
            let mut ready: Option<BatchWeights> = None;
            let staged = if let Some(staged) = ready.take() {
                staged
            } else {
                let mut staged = [(0, 0, [0; 2]); BATCH_E];
                let start = Instant::now();
                for (i, &(id, _)) in flat[idx..end].iter().enumerate() {
                    #[cfg(target_os = "linux")]
                    let image = images
                        .as_ref()
                        .and_then(|m| m.get(&id))
                        .map_or(Input::Legacy, |v| Input::Packed(image_bytes(v)));
                    #[cfg(not(target_os = "linux"))]
                    let image = Input::Legacy;
                    staged[i] = staging.weight(layer, id, i, self, l.mat_bytes, image)?;
                }
                staging.copy_pack += start.elapsed();
                staged
            };
            #[cfg(target_os = "linux")]
            {
                bank = 1 - bank;
                drop(images);
                if stream.is_none()
                    && end < flat.len()
                    && !staging.slabs.is_empty()
                    && staging.used[layer]
                        == slab_slots(
                            moe_index(layer)?,
                            staging.pools,
                            staging.slabs.len() * staging.per_slab,
                            staging.demand.as_ref(),
                        )
                        .len()
                {
                    pending = cache.start_packed(
                        layer,
                        flat[end..batch_end(end)].iter().map(|j| j.0).filter(|&id| {
                            !staging.pinned.contains_key(&(layer, id)) && !cache.resident(layer, id)
                        }),
                    );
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
                for &(slot, w_off, reserved) in &staged[..end - idx] {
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
                oxn::cache::dcache_clean_nodsb(
                    staging.io_buf.ptr.add(d_off),
                    batch_e * size_of::<NemoMxfp4Desc>(),
                );
                oxn::cache::dcache_clean_nodsb(
                    staging.io_buf.ptr.add(r_off),
                    total_r * size_of::<NemoMxfp4Route>(),
                );
                oxn::cache::dcache_dsb();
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
            let start = Instant::now();
            let dispatch = || {
                if let Some(aux) = &experts.aux {
                    // Auxiliary sessions own disjoint mappings. They do
                    // not use the dense bank or its single submit worker.
                    self.layer.0.submit.mark_vtcm_evicted();
                    let result = aux.run(session, &args);
                    if result.is_err() && aux.failed() {
                        FAILED.store(true, Ordering::Release);
                    }
                    return (result, start.elapsed());
                }
                let result = self.layer.0.submit.project(Priority::Normal, || {
                    let (res, failed) = self.layer.0.submit.install(|| -> Result<_> {
                        let mut rt = self
                            .layer
                            .0
                            .runtime
                            .lock()
                            .map_err(|_| "HMX mutex poisoned")?;
                        let res = rt.ctx.nemo_mxfp4_moe(&args);
                        let failed = res.is_err() && rt.ctx.session_failed();
                        Ok((res, failed))
                    })?;
                    if failed {
                        FAILED.store(true, Ordering::Release);
                    }
                    res
                });
                (result, start.elapsed())
            };
            #[cfg(target_os = "linux")]
            let (result, rpc) =
                if let Some((r, pack)) = stream.as_mut().filter(|_| idx < flat.len()) {
                    // Only descriptors, routes and the current scratch bank are live.
                    // Join before touching output, even if the next read fails.
                    let workers = experts
                        .workers
                        .as_ref()
                        .ok_or("missing Nano slab workers")?;
                    let mut done = None;
                    workers.in_place_scope(|scope| {
                        scope.spawn(|_| done = Some(dispatch()));
                        let end = batch_end(idx);
                        let next = staging.prepare(
                            self,
                            &flat[idx..end],
                            &flat[end..batch_end(end)],
                            bank,
                            r,
                            pack,
                        );
                        ready = Some(next?);
                        Ok::<_, String>(())
                    })?;
                    done.ok_or("Nano dispatch did not finish")?
                } else {
                    dispatch()
                };
            #[cfg(not(target_os = "linux"))]
            let (result, rpc) = dispatch();
            staging.rpc += rpc;
            staging.dsp_us += u64::from(result?.dsp_us);

            if route_weights.is_some() && idx < flat.len() {
                continue;
            }
            let read_rows = args.n_y as usize;
            // SAFETY: synchronous RPC completed and both possible row counts
            // fit the fixed Y mapping. Accumulated output is read only once.
            unsafe {
                oxn::cache::dcache_clean_invalidate(
                    staging.io_buf.ptr.add(y_off),
                    read_rows * l.k * size_of::<f32>(),
                );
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
        let mut out = [0xff; EMAX_BYTES];
        tile_maxima(&w1, 64, &mut out);
        assert_eq!(&out[..3], &[132, 146, 0]);
        assert_eq!(stride(816 * 4096), 817 * 4096);
    }

    #[test]
    fn compact_exponents_roundtrip_and_escape_without_clipping() {
        let k = 32;
        let ff = 4096;
        let mut data = vec![0; 2 * ff * 17];
        for i in 0..128 {
            data[i * k * 17] = 96 + (i % 64) as u8;
        }
        data[ff * 17] = 255;
        data[ff * 17 + 1] = 201;
        let mut dst = [0; 256];
        assert_eq!(trailer(&data, k, ff, &mut dst), EMAX_TAG);
        for i in 0..128 {
            let bit = i * 6;
            let x = u16::from_le_bytes([dst[bit / 8], dst[bit / 8 + 1]]);
            assert_eq!((x >> (bit % 8)) & 63, (i % 64) as u16);
        }
        assert_eq!(dst[96], 201);
        for e in [0, 95, 160, 254] {
            data[0] = e;
            assert_eq!(trailer(&data, k, ff, &mut dst), FULL_TAG);
            assert_eq!((dst[0], dst[128]), (e, 201));
        }
    }

    #[test]
    fn weighted_slots_are_disjoint_and_stable() {
        let mut scores = [1; MOE_LAYERS];
        scores[0] = 100;
        scores[26] = 0;
        let first = slab_slots(0, 2, 560, Some(&scores)).collect::<Vec<_>>();
        assert_eq!(first.len(), 30);
        scores[26] = 1;
        let warmed = slab_slots(0, 2, 560, Some(&scores)).collect::<Vec<_>>();
        assert!(warmed.starts_with(&first) && warmed.len() > 40);
        for pd in 0..2 {
            let mut all: Vec<_> = (pd..MOE_LAYERS)
                .step_by(2)
                .flat_map(|i| slab_slots(i, 2, 560, Some(&scores)))
                .collect();
            all.sort_unstable();
            assert_eq!(all, (0..560).collect::<Vec<_>>());
        }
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
    #[cfg(target_os = "linux")]
    fn early_stream_policy_and_budget() {
        let l = Layout::new(crate::NANO).unwrap();
        assert_eq!(
            2 * crate::cache::STREAM_SLOTS * crate::cache::SLAB_PAIR_BYTES,
            2 * 2 * BATCH_E * l.mat_bytes
        );
        let denied = || Err(std::io::ErrorKind::PermissionDenied.into());
        let mode = Mode::Slabs(28);
        assert!(open_stream("1", mode, l, denied).is_err());
        assert!(open_stream("auto", mode, l, denied).unwrap().is_none());
        assert!(open_stream("", mode, l, || panic!()).unwrap().is_none());
        assert!(open_stream("1", Mode::Slabs(16), l, || panic!())
            .unwrap()
            .is_none());
        assert!(open_stream(
            "1",
            mode,
            Layout {
                mat_bytes: 128,
                ..l
            },
            || panic!()
        )
        .unwrap()
        .is_none());
    }

    #[test]
    fn planned_budget_for_nano() {
        let b = planned(crate::NANO, Mode::On).unwrap();
        assert_eq!(b, 78_778_368);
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
                            + (8 + 2 * BATCH_E) * Layout::new(crate::NANO).unwrap().mat_bytes)
            );
        }
        for bad in ["slabs:0", "slabs:33", "slabs:"] {
            assert!(Mode::read(|_| Some(bad.into())).is_err());
        }
    }
}
