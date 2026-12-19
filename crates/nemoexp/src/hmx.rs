//! Set A and B prefill with a single dedicated FastRPC submitter.
use crate::stats::Stats;
use crate::{
    descriptor::{Descriptor, Ffn, Mixer},
    weights::Matrix,
    Batch, Result, Shape,
};
use oxn::{
    linear::{NpuConfig, NpuCtx, NpuLinear, WeightRows},
    wfmt::{DenseWFmt, WFmt},
};
use rayon::prelude::*;
use std::time::Instant;
use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
};

pub(crate) const MIN_ROWS: usize = 64;
const SLAB: usize = 128 << 20;
const ACT: usize = 16 << 20;
const OUT: usize = 32 << 20;
const COMMANDS: usize = oxn::FULL_PASS_MAX * size_of::<oxn::BatchCmd>();
const GROUP: [&str; 4] = ["attn_q", "attn_k", "attn_v", "attn_gate"];
static FAILED: AtomicBool = AtomicBool::new(false);
pub(crate) fn failed() -> bool {
    FAILED.load(Ordering::Acquire)
}

fn geometry(o: usize, k: usize) -> (usize, usize, u32) {
    let k = k.next_multiple_of(64);
    let blk = (1..=8)
        .rev()
        .map(|i| i * 64)
        .find(|&b| k.is_multiple_of(b))
        .unwrap();
    (o.next_multiple_of(32), k, blk as u32)
}

// Only the validated Nano descriptor and the internal test fixture reach here.
pub(crate) fn matrices(desc: &Descriptor, s: Shape) -> Vec<(usize, &'static str, usize, usize)> {
    let mut list = vec![];
    for (b, block) in desc.trunk.iter().enumerate() {
        if block.mixer == Mixer::Gdp {
            let (k, v) = (s.heads * s.dk, s.heads * s.dv);
            for (name, o) in GROUP.into_iter().zip([k, 3 * k, 3 * v, v]) {
                list.push((b, name, o, s.d));
            }
            list.push((b, "attn_output", s.d, v));
        }
        let (up, down, n) = match block.ffn {
            Ffn::None => continue,
            Ffn::Dense => ("ffn_up", "ffn_down", s.dense),
            Ffn::Moe => {
                list.extend([
                    (b, "ffn_latent_down", s.latent, s.d),
                    (b, "ffn_latent_up", s.d, s.latent),
                ]);
                ("ffn_up_shexp", "ffn_down_shexp", s.hidden)
            }
        };
        list.extend([(b, up, n, s.d), (b, down, s.d, n)]);
    }
    list
}
pub(crate) fn planned(desc: &Descriptor, s: Shape, experts: bool) -> usize {
    // Each record is 32 rows of K_blk INT8 weights and 256 bytes of metadata.
    let bytes: usize = matrices(desc, s)
        .into_iter()
        .map(|(_, _, o, k)| {
            let (o, k, blk) = geometry(o, k);
            oxn::w8a8_weight_bytes(o as u32, k as u32, blk)
        })
        .sum();
    (bytes + if experts { expert_bytes(s) } else { 0 }).next_multiple_of(SLAB)
        + ACT
        + OUT
        + COMMANDS
}

struct Rows<'a>(&'a Matrix, Option<usize>);
impl WeightRows for Rows<'_> {
    fn shape(&self) -> (usize, usize) {
        let (o, k, _) = geometry(self.0.rows, self.0.cols);
        (o, k)
    }
    fn read_row(&self, i: usize, dst: &mut [f32]) -> Result<()> {
        let m = self.0;
        dst.fill(0.);
        if i < m.rows {
            let src = if let Some(h) = self.1 {
                let n = m.rows / (3 * h);
                let j = i / n;
                ((j % h) * 3 + j / h) * n + i % n
            } else {
                i
            };
            m.row(src, &mut dst[..m.cols]);
            if dst.iter().any(|v| !v.is_finite()) {
                return Err("nonfinite HMX weight".into());
            }
        }
        Ok(())
    }
}

const RECORD: usize = 2048 + 256;

// The mini fixture has a single 32-weight block. Pad its missing half
// with zero codes at the first block's exponent.
fn merge(pair: &[u8]) -> Result<([i8; 64], f32)> {
    use crate::mxfp4::{scale, LUT};
    let e = [pair[0], pair.get(17).copied().unwrap_or(pair[0])];
    let lo = e[0].min(e[1]);
    let hi = e[0].max(e[1]);
    if hi == 255 {
        return Err("nonfinite MXFP4 expert exponent".into());
    }
    let mut q = [0i8; 64];
    for (b, block) in pair.as_chunks::<17>().0.iter().enumerate() {
        let dst = &mut q[b * 32..][..32];
        for (j, &v) in block[1..].iter().enumerate() {
            dst[j] = LUT[(v & 15) as usize];
            dst[j + 16] = LUT[(v >> 4) as usize];
        }
    }
    if hi - lo <= 3 {
        for (block, exp) in q.as_chunks_mut::<32>().0.iter_mut().zip(e) {
            for v in block {
                *v <<= exp - lo;
            }
        }
        if hi >= 252 && q.iter().any(|&v| !(v as f32 * scale(lo)).is_finite()) {
            return Err("overflowing MXFP4 expert weight".into());
        }
        return Ok((q, scale(lo)));
    }
    let mut w = [0f32; 64];
    let mut peak = 0f32;
    for (i, v) in w.iter_mut().enumerate() {
        *v = q[i] as f32 * scale(e[i / 32]);
        peak = peak.max(v.abs());
    }
    if !peak.is_finite() {
        return Err("overflowing MXFP4 expert weight".into());
    }
    let factor = peak / 127.;
    if peak > 0. {
        if factor == 0. {
            return Err("underflowing MXFP4 expert scale".into());
        }
        for (dst, v) in q.iter_mut().zip(w) {
            *dst = (v / factor).round().clamp(-127., 127.) as i8;
        }
    }
    Ok((q, factor))
}

fn pack_expert(dst: &mut [u8], up: &[u8], o: usize, k: usize) -> Result<()> {
    if o == 0
        || o > crate::NANO.hidden
        || !o.is_multiple_of(32)
        || k == 0
        || k > crate::NANO.latent
        || !k.is_multiple_of(32)
        || up.len() != o * (k / 32) * 17
        || dst.len() != o / 32 * k.div_ceil(64) * RECORD
    {
        return Err("invalid expert W1 geometry".into());
    }
    let stride = k / 32 * 17;
    // Wire order [K/64][O/32]. Each worker owns whole output tiles.
    dst.par_chunks_exact_mut(RECORD)
        .enumerate()
        .try_for_each(|(i, rec)| {
            let tile = i % (o / 32);
            let offset = i / (o / 32) * 34;
            for lane in 0..32 {
                let start = (tile * 32 + lane) * stride + offset;
                let (q, scale) = merge(&up[start..][..34.min(stride - offset)])?;
                let sum: i32 = q.iter().map(|&v| i32::from(v)).sum();
                // Four adjacent K bytes per lane, then advance by 32 lanes.
                for (j, word) in q.as_chunks::<4>().0.iter().enumerate() {
                    let pos = j * 128 + lane * 4;
                    rec[pos..pos + 4].copy_from_slice(&word.map(|v| v as u8));
                }
                let at = 2048 + lane * 4;
                rec[at..at + 4].copy_from_slice(&scale.to_le_bytes());
                rec[at + 128..at + 132].copy_from_slice(&(-128 * sum).to_le_bytes());
            }
            Ok(())
        })
}

struct Staging(Shape);
impl WeightRows for Staging {
    fn shape(&self) -> (usize, usize) {
        (self.0.hidden, self.0.latent.next_multiple_of(64))
    }
    fn read_row(&self, _: usize, dst: &mut [f32]) -> Result<()> {
        dst.fill(0.);
        Ok(())
    }
}
pub(crate) fn expert_bytes(s: Shape) -> usize {
    oxn::w8a8_weight_bytes(s.hidden as u32, s.latent.next_multiple_of(64) as u32, 64)
}

pub(crate) struct HmxRuntime {
    expert: Option<(NpuLinear, Shape)>,
    layers: Vec<HashMap<&'static str, (NpuLinear, usize, usize)>>,
    ctx: NpuCtx,
    submit: Arc<Submit>,
}
impl HmxRuntime {
    pub fn open(emu: bool, experts: bool, desc: &Descriptor, s: Shape) -> Result<Self> {
        if FAILED.load(Ordering::Acquire) {
            return Err("Nano HMX disabled after failure".into());
        }
        let backend: Box<dyn oxn::Backend> = if emu {
            Box::new(oxn::emu::Emu::with_moe_caps(
                8 << 20,
                1,
                oxn::CAP_BATCH | oxn::CAP_FULL_PASS | oxn::CAP_GEMM_W8A8,
            ))
        } else {
            #[cfg(feature = "npu-device")]
            {
                Box::new(oxn::device::Device::open(1)?)
            }
            #[cfg(not(feature = "npu-device"))]
            return Err("Nano HMX requires npu-device".into());
        };
        let budget = planned(desc, s, experts);
        let mut ctx = NpuCtx::single_activation(
            backend,
            NpuConfig {
                budget_bytes: budget - ACT - OUT - COMMANDS,
                kc_max: 0,
                ycol: true,
                pack_threads: 0,
                cpu_rows_pct: 0,
                weights: WFmt::W8,
                max_blob_bytes: 0,
                audit: false,
                act_bytes: ACT,
                out_bytes: OUT,
            },
        )?;
        if !ctx.full_pass_enabled() || !ctx.supports_w8a8() {
            return Err("Nano requires W8A8 full pass".into());
        }
        ctx.alloc_batch_cmd_buf(0)?;
        let mut lens = vec![];
        if experts {
            lens.push(expert_bytes(s));
        }
        for (_, _, o, k) in matrices(desc, s) {
            let (o, k, k_blk) = geometry(o, k);
            let fmt = DenseWFmt::W8A8 {
                k_blk,
                fwht64: true,
                two_pass: false,
            };
            lens.extend(
                ctx.linear_blob_lens(o, k, fmt, 1)
                    .ok_or("invalid HMX geometry")?,
            );
        }
        // Preflight the whole set together. This includes all four GDP siblings
        // and prevents partial placement on machines with insufficient mappings.
        if ctx.reserve_session_for_blobs(Some(0), &lens)? != Some(0)
            || ctx.stats().allocated_bytes > budget
        {
            return Err("Nano HMX exceeds planned session".into());
        }
        let expert = if experts {
            let lin = ctx
                .add_linear_w8a8_rows_on_session(
                    "expert_w1",
                    &Staging(s),
                    64,
                    false,
                    false,
                    Some(0),
                )?
                .ok_or("expert staging placement failed")?;
            if lin.blobs.len() != 1 || lin.kc != lin.k || expert_bytes(s) > 16 << 20 {
                return Err("invalid expert staging allocation".into());
            }
            Some((lin, s))
        } else {
            None
        };
        Ok(Self {
            expert,
            ctx,
            submit: Arc::new(Submit::new()?),
            layers: vec![HashMap::new(); 40],
        })
    }

    pub fn add(
        &mut self,
        b: usize,
        key: &'static str,
        m: &Matrix,
        rank: Option<usize>,
    ) -> Result<()> {
        let (_, _, blk) = geometry(m.rows, m.cols);
        let lin = self
            .ctx
            .add_linear_w8a8_rows_on_session(
                &format!("blk.{b}.{key}"),
                &Rows(m, rank),
                blk,
                true,
                false,
                Some(0),
            )?
            .ok_or("HMX placement failed")?;
        self.layers[b].insert(key, (lin, m.rows, m.cols));
        Ok(())
    }

    pub fn check(&self, desc: &Descriptor, s: Shape) -> Result<()> {
        if self.ctx.stats().allocated_bytes > planned(desc, s, self.expert.is_some()) {
            return Err("Nano HMX exceeded planned allocation".into());
        }
        for (b, key, o, k) in matrices(desc, s) {
            let placed = self.layers[b]
                .get(key)
                .map(|(_, rows, cols)| (*rows, *cols));
            if placed != Some((o, k)) {
                return Err(format!("Nano HMX placement mismatch at blk.{b}.{key}"));
            }
        }
        Ok(())
    }
    #[cfg(test)]
    pub(crate) fn remove_expert(&mut self) {
        self.expert = None;
    }
    #[cfg(test)]
    pub(crate) fn mapped_slots(&self) -> usize {
        self.ctx.stats().mapped_slots
    }
    #[cfg(test)]
    pub(crate) fn calls(&self) -> u64 {
        self.ctx.stats().calls
    }

    fn stream(&mut self, active: bool) {
        let ctx = &mut self.ctx;
        self.submit.install(move || ctx.prefill_stream(active));
    }

    fn project_group_into(
        &mut self,
        b: usize,
        names: &[&str],
        x: &[&[f32]],
        dst: Destination<'_>,
        stats: &mut Stats,
    ) -> Result<()> {
        let mut group = vec![];
        let mut widths = vec![];
        for &name in names {
            let (lin, o, k) = self.layers[b].get(name).ok_or("missing HMX matrix")?;
            if x.iter().any(|r| r.len() != *k) {
                return Err("HMX input width mismatch".into());
            }
            group.push(lin);
            widths.push(*o);
        }
        Self::dispatch(
            (&mut self.ctx, &self.submit),
            &group,
            &widths,
            x,
            dst,
            stats,
        )
    }
    fn expert_tile(
        &mut self,
        packed: Option<&[u8]>,
        x: &[&[f32]],
        stats: &mut Stats,
    ) -> Result<Batch> {
        let (lin, s) = self.expert.as_mut().ok_or("missing expert staging")?;
        if x.iter().any(|r| r.len() != s.latent) {
            return Err("invalid expert activation".into());
        }
        if let Some(src) = packed {
            let start = Instant::now();
            // SAFETY: private single-blob mapping sized at placement. Only the
            // submitter accesses it, after the previous synchronous RPC and unpack.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(lin.blobs[0].ptr.cast_mut(), expert_bytes(*s))
            };
            dst.copy_from_slice(src);
            std::sync::atomic::fence(Ordering::SeqCst);
            stats.hmx_expert_repack_ns += start.elapsed().as_nanos();
        }
        let before = stats.hmx_dsp_ns;
        let mut rows = vec![];
        Self::dispatch(
            (&mut self.ctx, &self.submit),
            &[lin],
            &[s.hidden],
            x,
            Destination::Rows(&mut rows),
            stats,
        )?;
        stats.hmx_expert_w1_calls += 1;
        stats.hmx_expert_w1_rows += x.len() as u64;
        stats.hmx_expert_dsp_ns += stats.hmx_dsp_ns - before;
        Ok(rows)
    }
    fn dispatch(
        (ctx, submit): (&mut NpuCtx, &Submit),
        group: &[&NpuLinear],
        widths: &[usize],
        x: &[&[f32]],
        mut dst: Destination<'_>,
        stats: &mut Stats,
    ) -> Result<()> {
        let start = Instant::now();
        let k = group[0].k;
        if x.is_empty() || x.len() > crate::graph::MIXER_TILE {
            return Err("invalid HMX tile".into());
        }
        let act = ctx.act_zero_pad(0, 0, x.len(), k, k)?;
        // act_zero_pad clears the last partial tile. Allocate scratch only
        // for matrices whose activation width requires column padding.
        let valid = x.par_chunks(32).enumerate().all(|(rt, rows)| {
            #[cfg(target_arch = "aarch64")]
            if rows.len() == 32 && rows[0].len() == k {
                let refs = std::array::from_fn(|i| rows[i]);
                // SAFETY: distinct complete tiles, no submission until all writes finish.
                return unsafe { act.put_scattered_checked(rt, &refs) };
            }
            if rows[0].len() == k {
                return rows.iter().enumerate().all(|(r, row)| {
                    // SAFETY: one writer per real row, no device access until join.
                    unsafe { act.put_checked(rt * 32 + r, 0, row) }
                });
            }
            let mut tile = vec![0.; 32 * k];
            for (dst, src) in tile.chunks_exact_mut(k).zip(rows) {
                dst[..src.len()].copy_from_slice(src)
            }
            // SAFETY: disjoint padded tiles inside the exclusive activation.
            unsafe { act.put_tile_rows_checked(rt, 0, k, &tile) }
        });
        if !valid {
            return Err("invalid HMX activation".into());
        }
        stats.hmx_marshal_ns += start.elapsed().as_nanos();
        let submit = || {
            submit.install(move || {
                let before = ctx.stats().dsp_us;
                let outputs = if group.len() == 1 {
                    ctx.run(group[0], &act).map(|out| vec![out])
                } else {
                    ctx.run_w8a8_group(group, &act)
                };
                (outputs, ctx.stats().dsp_us.saturating_sub(before))
            })
        };
        // Only host-owned storage is prepared during submission. The session
        // has one output bank, so no tile may be read until submit returns.
        let (outputs, dsp) = if let Destination::Rows(rows) = &mut dst {
            let ((result, done), ()) = rayon::join(
                || (submit(), Instant::now()),
                || {
                    **rows = (0..x.len())
                        .into_par_iter()
                        .map(|_| vec![0.; widths[0]])
                        .collect();
                },
            );
            // Count only exposed allocation time after submission.
            stats.hmx_marshal_ns += done.elapsed().as_nanos();
            result
        } else {
            submit()
        };
        stats.hmx_dsp_ns += u128::from(dsp) * 1000;
        let outputs = outputs?;
        let start = Instant::now();
        let valid = match dst {
            Destination::Gdp(raw, gate) => {
                let (a, b) = rayon::join(
                    || unpack(&outputs[..3], &widths[..3], x.len(), raw),
                    || unpack(&outputs[3..], &widths[3..], x.len(), gate),
                );
                a && b
            }
            Destination::Flat(buf) => unpack(&outputs, widths, x.len(), buf),
            Destination::Rows(rows) => {
                rows.par_chunks_mut(32).enumerate().all(|(rt, tile)| {
                    #[cfg(target_arch = "aarch64")]
                    if tile.len() == 32 {
                        let mut iter = tile.iter_mut();
                        let refs = std::array::from_fn(|_| iter.next().unwrap().as_mut_slice());
                        // SAFETY: completed output stays exclusive through the join.
                        unsafe {
                            return outputs[0].scattered_checked(rt, refs);
                        }
                    }
                    tile.iter_mut().enumerate().all(|(r, row)| {
                        // SAFETY: only real rows of the completed output are read.
                        unsafe { outputs[0].row_checked(rt * 32 + r, 0, row) }
                    })
                })
            }
        };
        stats.hmx_marshal_ns += start.elapsed().as_nanos();
        if !valid {
            return Err("nonfinite HMX output".into());
        }
        Ok(())
    }
}

fn unpack(outputs: &[oxn::linear::NpuOut], widths: &[usize], rows: usize, dst: &mut [f32]) -> bool {
    let stride = widths.iter().sum::<usize>();
    assert_eq!(dst.len(), rows * stride);
    dst.par_chunks_mut(32 * stride)
        .enumerate()
        .all(|(rt, tile)| {
            let mut offset = 0;
            for (out, &width) in outputs.iter().zip(widths) {
                // SAFETY: exclusive runtime ownership lasts through this parallel join.
                // Each projection occupies disjoint columns of the same real token rows.
                #[cfg(target_arch = "aarch64")]
                if tile.len() == 32 * stride {
                    if !unsafe { out.tile_strided_checked(rt, width, stride, &mut tile[offset..]) }
                    {
                        return false;
                    }
                    offset += width;
                    continue;
                }
                for (r, row) in tile.chunks_exact_mut(stride).enumerate() {
                    // SAFETY: tail rows exclude padding and width is the original matrix height.
                    if !unsafe { out.row_checked(rt * 32 + r, 0, &mut row[offset..offset + width]) }
                    {
                        return false;
                    }
                }
                offset += width;
            }
            true
        })
}

enum Destination<'a> {
    Gdp(&'a mut [f32], &'a mut [f32]),
    Flat(&'a mut [f32]),
    Rows(&'a mut Batch),
}

// Cross-pool install lets the calling Rayon worker steal CPU work during RPC.
// One synchronous job at a time, with no detached tasks or borrowed buffers left
// on cancellation. Explicitly join the OS thread after signalling pool shutdown.
struct Submit {
    pool: Option<rayon::ThreadPool>,
    thread: Option<std::thread::JoinHandle<()>>,
}
impl Submit {
    fn new() -> Result<Self> {
        let mut thread = None;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .spawn_handler(|worker| {
                thread = Some(
                    std::thread::Builder::new()
                        .name("nemo-hmx".into())
                        .spawn(move || worker.run())?,
                );
                Ok(())
            })
            .build()
            .map_err(|e| e.to_string())?;
        Ok(Self {
            pool: Some(pool),
            thread,
        })
    }
    fn install<T: Send>(&self, f: impl FnOnce() -> T + Send) -> T {
        self.pool.as_ref().unwrap().install(f)
    }
}
impl Drop for Submit {
    fn drop(&mut self) {
        drop(self.pool.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

pub(crate) struct Slot {
    runtime: Mutex<Option<HmxRuntime>>,
    queue: Option<Arc<Submit>>,
}
impl Slot {
    pub fn new(rt: HmxRuntime) -> Self {
        Self {
            queue: rt.expert.as_ref().map(|_| Arc::clone(&rt.submit)),
            runtime: Mutex::new(Some(rt)),
        }
    }

    fn with_owner<T>(&self, run: impl FnOnce(&mut HmxRuntime) -> Result<T>) -> Result<T> {
        // The arena serializes forwards. Move out the staging owner, releasing
        // the slot lock before doing any Rayon work or blocking submission.
        let mut rt = self
            .lock()
            .map_err(|_| "HMX mutex poisoned")?
            .take()
            .ok_or("HMX unavailable")?;
        let result = run(&mut rt);
        *self.lock().map_err(|_| "HMX mutex poisoned")? = Some(rt);
        result
    }

    pub(crate) fn lock(
        &self,
    ) -> std::sync::LockResult<std::sync::MutexGuard<'_, Option<HmxRuntime>>> {
        self.runtime.lock()
    }
}
#[derive(Clone, Copy)]
pub(crate) struct Layer<'a>(pub &'a Slot, pub usize);
impl Layer<'_> {
    fn run(
        self,
        names: &[&str],
        x: &[&[f32]],
        dst: Destination<'_>,
        stats: &mut Stats,
    ) -> Result<()> {
        self.with_runtime(|rt| rt.project_group_into(self.1, names, x, dst, stats))
    }
    pub fn expert_w1(
        self,
        s: Shape,
        up: &[u8],
        x: &[&[f32]],
        scratch: &mut Vec<u8>,
        stats: &mut Stats,
    ) -> Result<Batch> {
        if x.is_empty() || x.len() > 4096 {
            FAILED.store(true, Ordering::Release);
            return Err("invalid expert row count".into());
        }
        let start = Instant::now();
        scratch.resize(expert_bytes(s), 0);
        if let Err(e) = pack_expert(scratch, up, s.hidden, s.latent) {
            FAILED.store(true, Ordering::Release);
            return Err(e);
        }
        stats.hmx_expert_repack_ns += start.elapsed().as_nanos();
        let mut result = Vec::with_capacity(x.len());
        // One sweep owns the expert weight mapping across tiles. Mixer jobs
        // may reuse activation/output slots between tiles, never this weight.
        for (i, tile) in x.chunks(crate::graph::MIXER_TILE).enumerate() {
            let packed = (i == 0).then_some(scratch.as_slice());
            result.extend(self.with_runtime(|rt| rt.expert_tile(packed, tile, stats))?);
        }
        Ok(result)
    }
    fn with_runtime<T: Send>(
        self,
        run: impl FnOnce(&mut HmxRuntime) -> Result<T> + Send,
    ) -> Result<T> {
        // Queue before taking the runtime. A waiting Rayon worker may execute
        // the sibling branch, so it must own neither a lock nor the mappings.
        // Dense-only plans retain parallel host marshalling on the caller pool.
        if let Some(queue) = &self.0.queue {
            queue.install(|| self.execute(run))
        } else {
            self.execute(run)
        }
    }
    fn execute<T>(self, run: impl FnOnce(&mut HmxRuntime) -> Result<T>) -> Result<T> {
        if FAILED.load(Ordering::Acquire) {
            return Err("Nano HMX disabled after failure".into());
        }
        let result = self.0.with_owner(run);
        if result.is_err() {
            FAILED.store(true, Ordering::Release)
        }
        result
    }
    pub fn gdp(
        self,
        x: &Batch,
        raw: &mut [f32],
        gate: &mut [f32],
        stats: &mut Stats,
    ) -> Result<()> {
        self.run(
            &GROUP,
            &x.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            Destination::Gdp(raw, gate),
            stats,
        )
    }
    pub fn output(self, x: &[f32], width: usize, out: &mut [f32], stats: &mut Stats) -> Result<()> {
        self.run(
            &["attn_output"],
            &x.chunks_exact(width).collect::<Vec<_>>(),
            Destination::Flat(out),
            stats,
        )
    }
    pub fn project_one(self, name: &str, x: &Batch, stats: &mut Stats) -> Result<Batch> {
        let mut rows = vec![];
        self.run(
            &[name],
            &x.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            Destination::Rows(&mut rows),
            stats,
        )?;
        Ok(rows)
    }
}
pub(crate) struct Stream<'a>(&'a Slot);
impl<'a> Stream<'a> {
    pub fn start(rt: &'a Slot) -> Result<Self> {
        if FAILED.load(Ordering::Acquire) {
            return Err("Nano HMX disabled after failure".into());
        }
        rt.with_owner(|owner| {
            owner.stream(true);
            Ok(())
        })?;
        Ok(Self(rt))
    }
}
impl Drop for Stream<'_> {
    fn drop(&mut self) {
        let _ = self.0.with_owner(|owner| {
            owner.stream(false);
            Ok(())
        });
    }
}

#[cfg(test)]
pub(crate) static TEST_LOCK: Mutex<()> = Mutex::new(());
#[cfg(test)]
pub(crate) fn clear_failure() {
    FAILED.store(false, Ordering::Release)
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxn::wfmt::{pack_w8a8_from_f32, w8a8_dequant_row};

    #[test]
    fn half_conversion_bits() {
        use half::f16;
        let bits: Vec<_> = (0..=u16::MAX).collect();
        let mut values = vec![0.; bits.len()];
        oxn::tiles::halfs_to_f32s(&bits, &mut values);
        for (&b, &v) in bits.iter().zip(&values) {
            assert_eq!(v.to_bits(), f16::from_bits(b).to_f32().to_bits());
        }
        // Both sides of halfway, subnormal ties, overflow and a scalar tail.
        values.extend([
            1.0004882,
            1.0004883,
            1.0004884,
            1.0014648,
            2f32.powi(-25),
            -2f32.powi(-25),
            65520.,
            -65520.,
            -0.,
        ]);
        let mut packed = vec![0; values.len()];
        oxn::tiles::f32s_to_halfs(&values, &mut packed);
        for (&v, b) in values.iter().zip(packed) {
            assert_eq!(b, f16::from_f32(v).to_bits());
        }
    }

    #[test]
    fn set_a_and_b_budget() {
        let d = Descriptor::from_params(include_bytes!("../tests/nano.json")).unwrap();
        let list = matrices(&d, crate::NANO);
        assert_eq!(list.len(), 32 * 5 + 28 * 4 + 4 * 2);
        assert_eq!(geometry(768, 3072), (768, 3072, 512));
        assert_eq!(geometry(3072, 768), (3072, 768, 384));
        assert!(list.iter().all(|(_, name, _, _)| *name != "ffn_gate_inp"));
        let weights: usize = list.iter().map(|(_, _, o, k)| o * k).sum();
        assert_eq!(weights, 2958 << 20);
        assert_eq!(
            planned(&d, crate::NANO, false),
            24 * SLAB + ACT + OUT + COMMANDS
        );
    }

    #[test]
    #[ignore = "reserves the full Nano mapping in Emu"]
    fn nano_reserves_24_slabs() {
        let _guard = TEST_LOCK.lock().unwrap();
        let d = Descriptor::from_params(include_bytes!("../tests/nano.json")).unwrap();
        let rt = HmxRuntime::open(true, false, &d, crate::NANO).unwrap();
        let stats = rt.ctx.stats();
        assert_eq!(stats.weight_capacity_bytes, 24 * SLAB);
        assert!(stats.allocated_bytes <= 3584 << 20);
    }

    #[test]
    fn project_group_matches_w8a8_dequant() {
        let _guard = TEST_LOCK.lock().unwrap();
        let d = Descriptor::from_params(include_bytes!("../tests/nano.json")).unwrap();
        let shape = Shape {
            d: 512,
            heads: 1,
            dk: 32,
            dv: 32,
            dense: 64,
            hidden: 64,
            ..crate::NANO
        };
        let mut rt = HmxRuntime::open(true, false, &d, shape).unwrap();
        let mut references = vec![];
        for (id, name) in GROUP.into_iter().enumerate() {
            let o = 32 * (id + 1);
            let mut m = crate::weights::bench_decay(o, 512);
            let mut w = vec![0.; o * 512];
            for (i, v) in w.iter_mut().enumerate() {
                *v = (((i * 137 + id * 53) % 251) as f32 - 125.) / 128.;
            }
            m.set_test_weights(&w);
            rt.add(0, name, &m, None).unwrap();
            let mut packed = vec![0; oxn::w8a8_weight_bytes(o as u32, 512, 512)];
            pack_w8a8_from_f32(&mut packed, &w, o, 512, 512, true);
            references.push((packed, o));
        }
        // One-hot rows are exactly representable after FWHT64 and A8.
        let x: Batch = (0..65)
            .map(|i| {
                let mut v = vec![0.; 512];
                v[i * 7] = 1.;
                v
            })
            .collect();
        let refs = x.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let mut raw = vec![f32::NAN; 192 * x.len()];
        let mut gate = vec![f32::NAN; 128 * x.len()];
        let mut stats = Stats::default();
        rt.project_group_into(
            0,
            &GROUP,
            &refs,
            Destination::Gdp(&mut raw, &mut gate),
            &mut stats,
        )
        .unwrap();
        assert_eq!(rt.calls(), 1);
        assert!(stats.hmx_marshal_ns > 0);
        for ((name, (blob, o)), offset) in GROUP.into_iter().zip(references).zip([0, 32, 96, 0]) {
            let mut batch = vec![];
            rt.project_group_into(0, &[name], &refs, Destination::Rows(&mut batch), &mut stats)
                .unwrap();
            let (flat, stride) = if name == "attn_gate" {
                (&gate, 128)
            } else {
                (&raw, 192)
            };
            for (row, expected) in flat.chunks_exact(stride).zip(&batch) {
                assert!(row[offset..offset + o]
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(expected.iter().map(|x| x.to_bits())));
            }
            for j in 0..o {
                let mut row = vec![0.; 512];
                w8a8_dequant_row(&blob, o, 512, 512, true, j, &mut row);
                for (i, y) in batch.iter().enumerate() {
                    let reference = row[i * 7];
                    assert!(
                        (y[j] - reference).abs() <= 0.0005,
                        "{} vs {}",
                        y[j],
                        reference
                    );
                }
            }
        }
        for bad in [f32::NAN, 65505., f32::NEG_INFINITY] {
            assert!(rt
                .project_group_into(
                    0,
                    &GROUP,
                    &[&[bad; 512]],
                    Destination::Gdp(&mut raw, &mut gate),
                    &mut stats
                )
                .is_err());
        }
    }

    #[test]
    fn caller_can_run_cpu_jobs_during_submit() {
        let cpu = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let submit = Submit::new().unwrap();
        cpu.install(|| {
            let (tx, rx) = std::sync::mpsc::channel();
            rayon::spawn(move || tx.send(std::thread::current().id()).unwrap());
            let id = submit
                .install(move || rx.recv_timeout(std::time::Duration::from_secs(5)))
                .unwrap();
            assert_eq!(id, std::thread::current().id());
        });
    }

    #[test]
    fn submit_reuses_thread_and_joins_on_drop() {
        use std::sync::atomic::AtomicUsize;
        use std::sync::Arc;
        struct OnExit(Arc<AtomicUsize>);
        impl Drop for OnExit {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        thread_local! {static EXIT:std::cell::OnceCell<OnExit>=const{std::cell::OnceCell::new()};}
        let exits = Arc::new(AtomicUsize::new(0));
        for n in 1..=8 {
            let submit = Submit::new().unwrap();
            let id = submit.install(|| {
                EXIT.with(|slot| {
                    slot.get_or_init(|| OnExit(exits.clone()));
                });
                std::thread::current().id()
            });
            assert_ne!(id, std::thread::current().id());
            assert!(submit.install(|| Err::<(), _>("rpc")).is_err());
            assert_eq!(id, submit.install(|| std::thread::current().id()));
            drop(submit);
            assert_eq!(exits.load(Ordering::SeqCst), n);
        }
    }
}

#[cfg(test)]
mod expert_tests {
    use super::*;
    #[test]
    fn merge_accuracy() {
        for (a, b) in [
            (0, 1),
            (1, 0),
            (0, 3),
            (1, 4),
            (127, 127),
            (126, 128),
            (130, 127),
            (119, 125),
            (130, 124),
            (0, 9),
        ] {
            let mut src = [0u8; 34];
            src[0] = a;
            src[17] = b;
            for block in src.as_chunks_mut::<17>().0 {
                for (i, v) in block[1..].iter_mut().enumerate() {
                    *v = i as u8 | ((15 - i) as u8) << 4;
                }
            }
            let (q, d) = merge(&src).unwrap();
            let mut peak = 0f32;
            for (j, v) in q.into_iter().enumerate() {
                let w = crate::mxfp4::dequant(
                    if j < 32 { a } else { b },
                    if j % 32 < 16 { j % 16 } else { 15 - j % 16 } as u8,
                );
                peak = peak.max(w.abs());
                let err = (w - v as f32 * d).abs();
                if a.abs_diff(b) <= 3 {
                    assert_eq!(err, 0.)
                } else {
                    assert!(err <= d * 0.50001)
                }
            }
            if a.abs_diff(b) > 3 {
                assert_eq!(d, peak / 127.)
            }
        }
        let mut src = [0; 34];
        src[17] = 255;
        assert!(merge(&src).is_err());
        assert!(merge(&[255; 34]).is_err());
        assert!(merge(&[254; 34]).is_err());
    }

    #[test]
    fn expert_wire_layout() {
        let mut up = weights(Shape {
            hidden: 64,
            latent: 128,
            ..crate::NANO
        });
        let mut wire = vec![0; 4 * RECORD];
        pack_expert(&mut wire, &up, 64, 128).unwrap();
        for o in 0..64 {
            for g in 0..2 {
                let rec = &wire[(2 * g + o / 32) * RECORD..];
                let pair = &up[(o * 2 + g) * 34..][..34];
                let lane = o % 32;
                let at = 2048 + 4 * lane;
                let scale = f32::from_le_bytes(rec[at..at + 4].try_into().unwrap());
                let mut sum = 0i32;
                for k in 0..64 {
                    let idx = k / 32 * 1024 + oxn::wfmt::w8a8_wt_byte_idx(k % 32, lane);
                    let q = rec[idx] as i8;
                    sum += i32::from(q);
                    let block = &pair[k / 32 * 17..];
                    let code = (block[1 + k % 16] >> (k % 32 / 16 * 4)) & 15;
                    assert_eq!(q as f32 * scale, crate::mxfp4::dequant(block[0], code));
                }
                assert_eq!(&rec[at + 128..at + 132], &(-128 * sum).to_le_bytes());
            }
        }
        up[17] = 255;
        assert!(pack_expert(&mut wire, &up, 64, 128).is_err());
    }

    fn weights(s: Shape) -> Vec<u8> {
        let mut up = vec![0; s.latent / 32 * 17 * s.hidden];
        let mut seed = 42u32;
        for (i, block) in up.as_chunks_mut::<17>().0.iter_mut().enumerate() {
            block[0] = 119 + (i % 4) as u8;
            for v in &mut block[1..] {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *v = (seed >> 24) as u8;
            }
        }
        up
    }
    #[test]
    #[ignore = "Nano expert repack benchmark"]
    fn expert_repack_bench() {
        let s = crate::NANO;
        let up = weights(s);
        let mut dst = vec![0; expert_bytes(s)];
        assert_eq!(dst.len(), 3_538_944);
        let mut times = vec![];
        for i in 0..110 {
            let start = Instant::now();
            pack_expert(std::hint::black_box(&mut dst), &up, s.hidden, s.latent).unwrap();
            if i >= 10 {
                times.push(start.elapsed().as_nanos());
            }
        }
        times.sort_unstable();
        eprintln!(
            "{} threads, 100 warm repacks, median {} us, mean {} us",
            rayon::current_num_threads(),
            times[50] / 1000,
            times.iter().sum::<u128>() / 100000
        );
    }
    #[test]
    #[ignore = "full Nano mapping and expert GEMMs"]
    fn nano_expert_emu() {
        let _guard = TEST_LOCK.lock().unwrap();
        let desc = Descriptor::from_params(include_bytes!("../tests/nano.json")).unwrap();
        let s = crate::NANO;
        let rt = HmxRuntime::open(true, true, &desc, s).unwrap();
        let before = rt.ctx.stats();
        eprintln!(
            "{} weight slabs, {} slots",
            before.weight_capacity_bytes / SLAB,
            before.mapped_slots
        );
        assert!(before.mapped_slots < oxn::MAX_SLOTS && before.weight_capacity_bytes <= 25 * SLAB);
        let slot = Slot::new(rt);
        let up = weights(s);
        let mut stats = Stats::default();
        for m in [64, 128, 129, 256, 365] {
            let x: Batch = (0..m)
                .map(|r| {
                    (0..s.latent)
                        .map(|i| (((i * 97 + r * 13 + i * r) % 251) as f32 - 125.) / 128.)
                        .collect()
                })
                .collect();
            let refs: Vec<_> = x.iter().map(Vec::as_slice).collect();
            let y = Layer(&slot, 0)
                .expert_w1(s, &up, &refs, &mut Vec::new(), &mut stats)
                .unwrap();
            let (aa, ab, bb) = x
                .par_iter()
                .zip(&y)
                .map(|(row, out)| {
                    let mut cpu = vec![0.; s.hidden];
                    crate::mxfp4::gemv(&up, row, &mut cpu).unwrap();
                    cpu.iter()
                        .zip(out)
                        .fold((0., 0., 0.), |(aa, ab, bb), (&a, &b)| {
                            let (a, b) = (a as f64, b as f64);
                            (aa + a * a, ab + a * b, bb + b * b)
                        })
                })
                .reduce(
                    || (0., 0., 0.),
                    |(a, b, c), (x, y, z)| (a + x, b + y, c + z),
                );
            let cos = ab / (aa * bb).sqrt();
            eprintln!("M={m} cosine {cos:.10}");
            assert!(cos >= 0.9999);
        }
        assert_eq!(
            before.mapped_slots,
            slot.lock().unwrap().as_ref().unwrap().mapped_slots()
        );
    }
}
