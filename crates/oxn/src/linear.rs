//! The accelerator path of the fast model: the big linears run as oxn GEMMs on an
//! [`crate::Backend`] (the CPU emulator `crate::emu::Emu`, or the DSP behind the `device` feature).
//!
//! One [`NpuCtx`] per model. Weights are placed once at load ([`NpuCtx::add_linear`]), in 128 MiB
//! weight buffers, as blobs: one per (K chunk, output part). An output part is a run of whole output
//! tiles whose blob fits `max_blob_bytes`. A whole linear lives on one session: a backend session has a
//! 32-bit address space of its own, so the model's weights are spread over `backend.sessions()` of them.
//! Each session has two activation buffers (64 MiB) and one output buffer (128 MiB), reused by every
//! linear of that session: a linear's activation must not be overwritten before its run has finished,
//! and its output must be read out before the next run (the fast model does both).
//!
//! Layouts are those of `crate::tiles`: activations (fp16, K chunks side by side), weight blobs in the
//! format of [`NpuConfig::weights`] (W8 records or fp16 tiles), outputs column-major (`GF_YCOL`) with
//! one partial sum per K chunk, summed by `NpuOut::row`.

pub mod stream;

use std::collections::BTreeMap;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Instant;

use crate::tiles::{self, ActLayout, OutLayout};
use crate::wfmt::{self, DenseWFmt, W8a8Mode, WFmt};
use crate::{
    AttnFlags, AttnParams, Backend, BatchArgs, BatchCmd, Buf, GemmArgs, GemmStats, GemmW8a8Args,
    HcChainArgs, MoeFfnArgs, BATCH_MAX, GF_YCOL, W8A8_F_2PASS, W8A8_F_FWHT64, W8A8_F_SWIGLU,
    W8A8_F_X_TILES, W8A8_F_YCOL,
};

/// Default activation buffer size per session (two buffers `a0`, `a1` are allocated per session).
pub const DEFAULT_ACT_BYTES: usize = 64 << 20;
/// Default output buffer size per session.
pub const DEFAULT_OUT_BYTES: usize = 128 << 20;
const ACT_BYTES: usize = DEFAULT_ACT_BYTES;
const OUT_BYTES: usize = DEFAULT_OUT_BYTES;
const WEIGHT_BYTES: usize = 128 << 20;
/// Alignment of every offset handed to the backend (oxn GEMM_ALIGN).
const ALIGN: usize = 128;
/// Page size required by `oxn_host_alloc_map` (4 KiB).
const PAGE: usize = 4096;

#[derive(Clone, Copy, Debug)]
pub struct NpuConfig {
    /// Max total bytes of weights placed on the backend (the weight bytes of every placed linear, in `weights`
    /// format), split evenly over the sessions: each session takes at most `budget_bytes / sessions`.
    pub budget_bytes: usize,
    /// K chunk limit: kc is the largest multiple of 32 that divides K and is <= kc_max. 0 = no K chunking (kc = K).
    pub kc_max: usize,
    /// Output tiles in column order (`GF_YCOL`). Must be true: [`NpuCtx::new`] rejects false, because the output
    /// parts of a linear are written as column-major tile runs.
    pub ycol: bool,
    /// Threads that pack a linear's weights into its blobs (0 = pool CPU count when provided,
    /// otherwise `std::thread::available_parallelism()`).
    pub pack_threads: usize,
    /// Token-row split (0 = off): with `p > 0` an accelerator linear also keeps its CPU copy and each
    /// call computes about `p` percent of its token rows on the CPU, at the same time as the accelerator.
    pub cpu_rows_pct: u32,
    /// Weight format of the blobs: W8 records (`GF_W8`) or fp16 tiles.
    pub weights: WFmt,
    /// Largest weight blob in bytes (0 = 128 MiB, the weight buffer size). A linear whose blobs would be larger is
    /// split into output parts of whole output tiles.
    pub max_blob_bytes: usize,
    /// Accuracy audit (see [`NpuCtx::audit_rows`]): the audited outputs are compared with an exact f32 reference.
    /// Changes no output.
    pub audit: bool,
    /// Per-session activation buffer size in bytes (two buffers allocated per session; 0 = [`DEFAULT_ACT_BYTES`] = 64 MiB).
    pub act_bytes: usize,
    /// Per-session output buffer size in bytes (0 = [`DEFAULT_OUT_BYTES`] = 128 MiB).
    pub out_bytes: usize,
}

/// A logical, row-major weight source. Implementations may dequantize one GGUF row
/// at a time; accelerator packing never needs a full f32 tensor copy. The source
/// must stay immutable while packing workers read distinct rows concurrently.
pub trait WeightRows: Sync {
    /// Optional little-endian BF16 view for streamed image weights.
    fn bf16_row(&self, _row: usize) -> Option<&[u8]> {
        None
    }

    fn shape(&self) -> (usize, usize);
    /// Fill every element of `dst`, or return an error.
    fn read_row(&self, row: usize, dst: &mut [f32]) -> Result<(), String>;
}

/// One weight blob of a linear: the strips of output tiles `ot0 .. ot0 + nt` of K chunk `chunk`.
#[derive(Clone, Copy, Debug)]
pub struct NpuBlob {
    /// slot of the weight buffer, in the linear's session
    pub slot: u32,
    /// byte offset in the slot
    pub off: u32,
    pub chunk: u32,
    pub ot0: u32,
    pub nt: u32,
    /// start of the blob in the shared buffer (for the audit and for tests)
    pub ptr: *const u8,
}

// SAFETY: the pointer is into a backend buffer that lives as long as the backend (owned by NpuCtx) and is only read.
unsafe impl Send for NpuBlob {}
unsafe impl Sync for NpuBlob {}

/// A linear placed on the backend: one blob per (K chunk, output part), all on one session.
#[derive(Clone, Debug)]
pub struct NpuLinear {
    /// the tensor name (for the audit)
    pub name: String,
    pub o: usize,
    pub k: usize,
    pub kc: usize,
    /// the session that holds the blobs, activations and outputs of this linear
    pub session: usize,
    pub blobs: Vec<NpuBlob>,
    pub(crate) fmt: DenseWFmt,
    certified_shift: Option<u32>,
    weight_outer: bool,
}

impl NpuLinear {
    // All K blocks and output slabs contribute to the same maximum.
    // Leave the three-pass descriptor intact unless every dot fits.
    fn certify_image(&mut self, max_l1: usize) {
        if let DenseWFmt::W8A8 {
            k_blk: k_blk @ (256 | 512),
            fwht64: true,
            ref mut two_pass,
        } = self.fmt
        {
            let bound = 127usize.saturating_mul(max_l1);
            self.certified_shift =
                (crate::w8a8_auto_shift(k_blk)..=8).find(|s| bound < (1usize << (15 + s)));
            *two_pass = self.certified_shift.is_some();
        }
    }

    /// Explicit signed readout shift selected from the packed weights.
    pub fn certified_shift(&self) -> Option<u32> {
        self.certified_shift
    }

    /// One independently packed K-major slab, rebased to output column zero.
    pub fn image_columns(&self, index: usize) -> Option<Self> {
        if !self.weight_outer || self.k != self.kc {
            return None;
        }
        let mut part = self.clone();
        let mut blob = *self.blobs.get(index)?;
        part.o = blob.nt as usize * 32;
        blob.ot0 = 0;
        part.blobs = vec![blob];
        Some(part)
    }

    fn readout(&self) -> Option<(u32, u32, u32)> {
        let (blk, flags, shift) = dense_readout(self.fmt)?;
        let flags = if self.weight_outer {
            flags | crate::W8A8_F_WEIGHT_OUTER
        } else {
            flags
        };
        Some((blk, flags, self.certified_shift.map_or(shift, |s| s + 1)))
    }

    /// Effective dense weight format stored in this linear's blobs (`W8`, `Fp16`, native quant, or `W8A8`).
    #[inline]
    pub fn dense_fmt(&self) -> DenseWFmt {
        self.fmt
    }
}

/// Counters. The per-forward ones (`calls`, `gemm_s`, `dsp_us`, `pcycles`, `hmx_pcycles`, `deq_cycles`,
/// `unpack_s`, `nonfinite`, `max_abs`, `npu_rows`, `cpu_rows`, `split_cpu_s`) are reset by
/// `NpuCtx::reset_step_stats`; the rest are for the whole model.
#[derive(Clone, Copy, Debug, Default)]
pub struct NpuStats {
    /// backend GEMM calls (one per weight blob of a linear)
    pub calls: u64,
    /// wall time of the backend GEMM calls, seconds
    pub gemm_s: f64,
    /// DSP-side time reported by the backend, microseconds
    pub dsp_us: u64,
    /// DSP cycles of the GEMM calls (total, the sum of `GemmStats::pcycles`)
    pub pcycles: u64,
    /// DSP cycles of the HMX part of the GEMM calls
    pub hmx_pcycles: u64,
    /// DSP cycles of the W8 expansion of the GEMM calls
    pub deq_cycles: u64,
    /// CPU time delivering the outputs to the sinks, seconds
    pub unpack_s: f64,
    /// wall time spent placing linears (packing and copying into the weight buffers), seconds
    pub pack_s: f64,
    /// Portion of pack_s spent reserving slabs, including allocation and mapping.
    pub reserve_s: f64,
    /// Number of mapped weight, activation, output and batch buffers.
    pub mapped_slots: usize,
    /// Largest worker count used for a weight blob (not the pool caller's inherited CPU count).
    pub pack_threads: usize,
    pub weights_bytes: usize,
    /// Actual reserved shared-buffer bytes, including activation/output buffers and weight slack.
    pub allocated_bytes: usize,
    /// Reserved weight-buffer capacity (distinct from occupied `weights_bytes`).
    pub weight_capacity_bytes: usize,
    /// linears placed on the accelerator
    pub linears: usize,
    /// Subset placed in the HMX integer format after capability checks.
    pub w8a8_linears: usize,
    /// linears offered to the accelerator that did not fit (shape or budget): they stay on the CPU
    pub cpu_linears: usize,
    /// sessions of the backend
    pub sessions: usize,
    /// weight format of the blobs
    pub weights: WFmt,
    /// the configured K chunk limit (0 = no K chunking)
    pub kc_max: usize,
    /// weight blobs placed (one per K chunk and output part of each linear)
    pub blobs: usize,
    /// output parts placed, summed over the linears (a linear that is not split has one)
    pub parts: usize,
    /// delivered values that were not finite (only counted with OXI_NPU_STATS=1)
    pub nonfinite: u64,
    /// largest finite |value| delivered (only counted with OXI_NPU_STATS=1)
    pub max_abs: f32,
    /// token rows the accelerator computed (all accelerator calls; the rows of a split call are `n_npu`)
    pub npu_rows: u64,
    /// token rows the CPU computed in split calls (`cpu_rows_pct > 0`)
    pub cpu_rows: u64,
    /// wall time of the CPU phase of the split calls, seconds
    pub split_cpu_s: f64,
}

/// One accuracy line of the audit (see [`NpuCtx::audit_report`]). Errors are relative to the exact f32 product
/// of the audited input row with the weights (`ref`), in the same units as the outputs.
#[derive(Clone, Debug)]
pub struct AuditLine {
    pub name: String,
    /// audited output values
    pub samples: u64,
    /// RMS(y - ref) / RMS(ref) over the samples
    pub rel_rmse: f64,
    /// predicted relative RMSE from the fp16 rounding of every K-chunk partial sum (and of the output)
    pub pred_rel_rmse_chunks: f64,
    /// largest |x| of the audited input rows
    pub max_x: f64,
    /// largest |ref|
    pub max_ref: f64,
    /// largest |partial| / max(|ref|, 1e-6): how much the K-chunk partials exceed the result
    pub cancel: f64,
    /// largest |y - ref|
    pub max_abs_err: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct AuditAcc {
    samples: u64,
    se: f64,
    sr: f64,
    pred_err2: f64,
    max_x: f64,
    max_ref: f64,
    cancel: f64,
    max_abs_err: f64,
}

impl AuditAcc {
    fn merge(&mut self, o: &AuditAcc) {
        self.samples += o.samples;
        self.se += o.se;
        self.sr += o.sr;
        self.pred_err2 += o.pred_err2;
        self.max_x = self.max_x.max(o.max_x);
        self.max_ref = self.max_ref.max(o.max_ref);
        self.cancel = self.cancel.max(o.cancel);
        self.max_abs_err = self.max_abs_err.max(o.max_abs_err);
    }
}

/// The audit accumulators per linear name, and the names in order of first use.
#[derive(Default)]
struct AuditStore {
    order: Vec<String>,
    acc: BTreeMap<String, AuditAcc>,
}

struct WeightBuf {
    buf: Buf,
    used: usize,
}

/// The buffers and the placed weights of one backend session.
struct Session {
    /// Activation buffer 0 and optionally 1.
    act: Vec<Buf>,
    out: Buf,
    weights: Vec<WeightBuf>,
    /// bytes of weights placed on this session
    weight_bytes: usize,
    /// current slab size for new weight buffers (steps down 128 -> 64 -> 32 MiB on fastrpc_mmap ENOMEM)
    weight_slab_bytes: usize,
    /// true once even a minimal weight slab allocation failed on this session
    alloc_full: bool,
}

impl Session {
    fn weight_headroom(&self) -> usize {
        // Reserve the host stream ring (OXN_RING_BYTES) and the largest
        // lazy command mapping even before the first batch is submitted.
        const RING_BYTES: usize = 16 << 10;
        let commands = align_up_page(crate::FULL_PASS_MAX * std::mem::size_of::<BatchCmd>());
        self.weights
            .iter()
            .map(|w| w.buf.len)
            .chain(self.act.iter().map(|b| b.len))
            .chain([self.out.len])
            .fold((3328usize << 20) - RING_BYTES - commands, |left, bytes| {
                left.saturating_sub(bytes.div_ceil(PAGE).saturating_mul(PAGE))
            })
    }
}

// The state mutex controls admission. General commands drain outstanding
// auxiliary leases while holding it, so no new lease can start until they
// finish. Only independent PEROP work on PD 0 may skip the drain.
struct BackendGate {
    state: Mutex<BackendState>,
    epoch: std::sync::RwLock<()>,
    pd: Vec<Mutex<()>>,
}

impl BackendGate {
    fn lock(&self) -> std::sync::LockResult<std::sync::MutexGuard<'_, BackendState>> {
        let state = self.state.lock();
        if !matches!(&state, Ok(s) if !s.nano_perop) {
            drop(self.epoch.write().unwrap_or_else(|e| e.into_inner()));
        }
        state
    }
}

struct BackendState {
    #[cfg(test)]
    last_batch: Option<BatchArgs>,
    nano_perop: bool,
    be: Box<dyn Backend>,
    /// One shared command mapping per session, including full passes.
    batch_cmd: Vec<Option<Buf>>,
    /// For multi-session backends (`sessions > 1`), the single session currently holding
    /// `OXN_RES_HOLD` (VTCM+HMX). `None` for single-session backends (permanently `HOLD` at
    /// `START`) or when all multi-session PDs are released back to `OXN_RES_PEROP`.
    active_hold_session: Option<usize>,
}

impl BackendState {
    fn ensure_hold_session(&mut self, session: usize) -> Result<(), String> {
        if self.be.sessions() <= 1 {
            return Ok(());
        }
        if self.active_hold_session == Some(session) {
            return Ok(());
        }
        self.release_resmode()?;
        self.be.set_resmode(session, true)?;
        self.active_hold_session = Some(session);
        Ok(())
    }

    fn release_resmode(&mut self) -> Result<(), String> {
        if let Some(prev) = self.active_hold_session {
            self.be.set_resmode(prev, false)?;
            self.active_hold_session = None;
        }
        Ok(())
    }

    fn batch_cmd_buf(&mut self, session: usize) -> Result<Buf, String> {
        let slot = self
            .batch_cmd
            .get_mut(session)
            .ok_or_else(|| format!("npu: no session {session}"))?;
        if let Some(buf) = *slot {
            return Ok(buf);
        }
        let size = if self.be.supports_full_pass() {
            crate::FULL_PASS_MAX * std::mem::size_of::<BatchCmd>()
        } else {
            PAGE
        };
        let buf = self.be.alloc_commands(session, size)?;
        *slot = Some(buf);
        Ok(buf)
    }

    fn submit(
        &mut self,
        session: usize,
        cmds: &[BatchCmd],
        flags: u32,
    ) -> Result<GemmStats, String> {
        self.submit_with_prepare(session, cmds, flags, None)
    }

    fn submit_with_prepare(
        &mut self,
        session: usize,
        cmds: &[BatchCmd],
        flags: u32,
        mut prepare: Option<&mut dyn FnMut()>,
    ) -> Result<GemmStats, String> {
        if cmds.is_empty() {
            return Err("npu: empty batch command list".into());
        }
        if !self.be.supports_batch() {
            return Err("oxn: batch unsupported by backend".into());
        }
        let limit = if flags == crate::BATCH_F_FULL_PASS {
            if cmds.len() > crate::FULL_PASS_MAX || !self.be.supports_full_pass() {
                return Err("npu: full pass too long or unsupported".into());
            }
            crate::FULL_PASS_MAX
        } else {
            BATCH_MAX as usize
        };
        let cmd_buf = self.batch_cmd_buf(session)?;
        if self.nano_perop
            && session == 0
            && matches!(flags, crate::BATCH_F_VTCM_FFN | crate::BATCH_F_MULTI_FFN)
        {
            self.release_resmode()?;
        } else {
            self.ensure_hold_session(session)?;
        }
        let mut tot = GemmStats::default();
        for chunk in cmds.chunks(limit) {
            let bytes = std::mem::size_of_val(chunk);
            if bytes > cmd_buf.len {
                return Err("npu: short command mapping".into());
            }
            // SAFETY: checked mapped length and exclusive backend access.
            unsafe {
                ptr::copy_nonoverlapping(chunk.as_ptr() as *const u8, cmd_buf.ptr, bytes);
                crate::cache::dcache_clean(cmd_buf.ptr, bytes);
            }
            let args = BatchArgs {
                cmd_slot: cmd_buf.slot,
                cmd_off: 0,
                count: chunk.len() as u32,
                flags,
            };
            let s = if let Some(init) = prepare.take().filter(|_| self.be.stream_ready(session)) {
                self.be.stream_submit_batch(session, &args)?;
                init();
                self.be.stream_wait_stats(session)?
            } else {
                self.be.batch(session, &args)?
            };
            #[cfg(test)]
            {
                self.last_batch = Some(args);
            }
            tot.wall_s += s.wall_s;
            tot.dsp_us = tot.dsp_us.saturating_add(s.dsp_us);
            tot.pcycles = tot.pcycles.saturating_add(s.pcycles);
            tot.wait_pcycles = tot.wait_pcycles.saturating_add(s.wait_pcycles);
            tot.hmx_pcycles = tot.hmx_pcycles.saturating_add(s.hmx_pcycles);
            tot.deq_pcycles = tot.deq_pcycles.saturating_add(s.deq_pcycles);
            tot.steps = tot.steps.saturating_add(s.steps);
            tot.r = tot.r.saturating_add(s.r);
        }
        Ok(tot)
    }
}

/// One worker submission owns at most two staging banks. Only the first
/// wave can have a second descriptor table for the pipelined A/B split.
pub struct MoeDispatch {
    pub session: usize,
    pub first: MoeFfnArgs,
    pub split: Option<MoeFfnArgs>,
    pub next_bank: Option<MoeFfnArgs>,
    /// Optional second descriptor table of the second physical bank.
    pub next_split: Option<MoeFfnArgs>,
}

/// One FIFO entry per bank, with physical RPC statistics charged once.
pub struct MoeCompletion {
    pub charged: bool,
    pub result: Result<GemmStats, String>,
}

impl MoeDispatch {
    /// Extend an unclaimed full-pass job. Completion stays one entry per
    /// bank, while the worker counts only one physical submission.
    pub fn try_append_bank(&mut self, session: usize, args: MoeFfnArgs) -> bool {
        if session != self.session || self.next_bank.is_some() {
            return false;
        }
        self.next_bank = Some(args);
        true
    }

    pub fn run(&self, ctx: &NpuCtx) -> Result<GemmStats, String> {
        if self.next_bank.is_none() && self.next_split.is_some() {
            return Err("npu: missing second MoE bank".into());
        }
        if self.split.is_none() && self.next_bank.is_none() {
            return ctx.run_moe_ffn(self.session, &self.first);
        }
        if !ctx.full_pass || ctx.packing_failed {
            return Err("npu: resident MoE pass unavailable".into());
        }
        let mut cmds = [BatchCmd::moe_ffn(&self.first); 4];
        let mut count = 1;
        for args in [self.split, self.next_bank, self.next_split]
            .into_iter()
            .flatten()
        {
            cmds[count] = BatchCmd::moe_ffn(&args);
            count += 1;
        }
        // MoE counters are separate from dense GEMM counters.
        ctx.backend
            .lock()
            .map_err(|_| "npu: backend mutex poisoned")?
            .submit(self.session, &cmds[..count], crate::BATCH_F_FULL_PASS)
    }

    /// A failed pass invalidates every participating bank. Never replay it.
    pub fn complete(
        self,
        result: Result<GemmStats, String>,
        queue: &mut std::collections::VecDeque<MoeCompletion>,
    ) -> usize {
        let extra = self.next_bank.map(|_| {
            result
                .as_ref()
                .map(|_| GemmStats::default())
                .map_err(Clone::clone)
        });
        queue.push_back(MoeCompletion {
            charged: true,
            result,
        });
        if let Some(result) = extra {
            queue.push_back(MoeCompletion {
                charged: false,
                result,
            });
            2
        } else {
            1
        }
    }
}

// The private builder emits all gates before all down partials. Interleave
// only one-to-one edges. Each down writes a distinct output chunk and the
// host still sums those chunks in the original order.
fn interleave_private_edges(cmds: &mut [BatchCmd], chunks: usize, vtcm: u32) -> bool {
    if !(2..=BATCH_MAX as usize / 2).contains(&chunks) || cmds.len() != 2 * chunks {
        return false;
    }
    let (gates, downs) = cmds.split_at(chunks);
    if gates
        .iter()
        .zip(downs)
        .any(|(&g, &d)| crate::ffn_edge_bytes(&[g, d], vtcm).is_none())
    {
        return false;
    }
    for i in 1..chunks {
        cmds[2 * i - 1..chunks + i].rotate_right(1);
    }
    true
}

/// Split private W8A8 edges on complete 32-token tiles. The activation
/// layout is row-major within each K chunk. Emit down tiles in that same
/// order so the returned OutLayout describes one contiguous output.
fn tiled_edges(cmds: &[BatchCmd], chunks: usize, vtcm: u32) -> Option<Vec<BatchCmd>> {
    if chunks == 0
        || cmds.len() != 2 * chunks
        || cmds.iter().any(|cmd| cmd.op != crate::OP_GEMM_W8A8)
    {
        return None;
    }
    let (gates, downs) = cmds.split_at(chunks);
    let rows = cmds[0].a[6];
    let kc = downs[0].a[7];
    if kc == 0 || kc > 8192 || !rows.is_multiple_of(32) {
        return None;
    }
    let tile = (1u32 << 20).checked_div(kc)?.min(512) / 32 * 32;
    let count = cmds.len().checked_mul(rows.div_ceil(tile) as usize)?;
    if rows <= tile || count > BATCH_MAX as usize {
        return None;
    }
    let mut result = Vec::with_capacity(count);
    for (&g, &d) in gates.iter().zip(downs) {
        if g.a[6] != rows || d.a[6] != rows || d.a[7] != kc {
            return None;
        }
        for start in (0..rows).step_by(tile as usize) {
            let mut pair = [g, d];
            let advance =
                |off: u32, width: u32| off.checked_add(start.checked_mul(width)?.checked_mul(2)?);
            for cmd in &mut pair {
                cmd.a[6] = (rows - start).min(tile);
                cmd.a[1] = advance(cmd.a[1], cmd.a[7])?;
            }
            pair[0].a[5] = advance(g.a[5], kc)?;
            pair[1].a[5] = advance(d.a[5], d.a[8])?;
            pair[1].a[10] &= !W8A8_F_YCOL;
            crate::ffn_edge_bytes(&pair, vtcm)?;
            result.extend(pair);
        }
    }
    Some(result)
}

pub struct NpuCtx {
    weight_slot_limit: usize,
    image_session: Option<usize>,
    image_slab_cap: Option<usize>,
    full_pass: bool,
    vtcm_ffn: bool,
    backend: Arc<BackendGate>,
    cfg: NpuConfig,
    sess: Vec<Session>,
    stats: Mutex<NpuStats>,
    audit: Mutex<AuditStore>,
    pack_cpus: Vec<usize>,
    packing_failed: bool,
}

/// Narrow synchronous dispatch for Nano auxiliary PDs.
pub struct NanoAux(Weak<BackendGate>);
impl NanoAux {
    pub fn run(
        &self,
        session: usize,
        args: &crate::NemoMxfp4Args,
    ) -> Result<crate::GemmStats, String> {
        let backend = self.0.upgrade().ok_or("closed Nano context")?;
        let index = session
            .checked_sub(1)
            .ok_or("invalid Nano auxiliary session")?;
        let _pd = backend
            .pd
            .get(index)
            .ok_or("invalid Nano auxiliary session")?
            .lock()
            .map_err(|_| "poisoned Nano PD")?;
        let mut st = backend.state.lock().map_err(|_| "npu: poisoned backend")?;
        st.release_resmode()?;
        #[cfg(feature = "device")]
        if let Some(device) =
            (&*st.be as &dyn std::any::Any).downcast_ref::<crate::device::Device>()
        {
            let ticket = device.nano_call(session, args)?;
            let _lease = backend.epoch.read().map_err(|_| "poisoned Nano epoch")?;
            st.nano_perop = true;
            drop(st);
            // SAFETY: backend owns Device until this Arc drops. _pd serializes
            // this handle, _lease excludes stream changes, HOLD, mapping and
            // teardown. Host failure and invocation counters are atomic.
            return unsafe { ticket.invoke(args) };
        }
        st.be.nemo_mxfp4_moe(session, args)
    }
    pub fn failed(&self) -> bool {
        self.0
            .upgrade()
            .is_none_or(|b| b.lock().map_or(true, |s| s.be.session_failed()))
    }
}

impl Drop for NpuCtx {
    fn drop(&mut self) {
        if let Ok(mut st) = self.backend.lock() {
            let _ = st.release_resmode();
        }
    }
}

/// Wire values are shared with oxn_vae_layout in oxn_proto.h.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub enum VaeBand {
    Same = 0,
    Reduce = 1,
    Shortcut = 2,
    Folded = 3,
    Norm = 4,
    NormResidual = 5,
    Up2xPhase = 6,
    NormStats = 7,
    ResAct = 8,
}

impl VaeBand {
    pub fn fused(self) -> bool {
        matches!(
            self,
            Self::Norm | Self::NormResidual | Self::NormStats | Self::ResAct
        )
    }

    // Called only after width and channels pass the band bounds.
    pub fn input_bytes(self, pitch: usize, k: usize, half: bool) -> usize {
        if matches!(self, Self::NormStats | Self::ResAct) {
            (if self == Self::ResAct { 36 } else { 20 }) * pitch + 16 * k + 128
        } else if self.fused() {
            (if self == Self::NormResidual { 36 } else { 20 }) * pitch + 12 * k + 128
        } else {
            let channels = match self {
                Self::Folded | Self::Up2xPhase => 4 * k,
                Self::Reduce | Self::Shortcut => k / 2,
                _ => k,
            };
            (self.rows(pitch) + 2) * pitch + usize::from(half) * 8 * channels
        }
    }

    pub fn rows(self, pitch: usize) -> usize {
        if pitch > 131072 || matches!(self, Self::Folded | Self::Up2xPhase) {
            4
        } else {
            8
        }
    }
}

#[test]
fn resblock_wire_bounds() {
    for k in [128, 256, 512] {
        for width in (64..=131072 / k).step_by(64) {
            let pitch = width * k;
            let metadata = 12 * k + 128;
            let input = 10 * 2 * pitch + metadata;
            assert_eq!(VaeBand::Norm.input_bytes(pitch, k, true), input);
            assert_eq!(
                VaeBand::NormResidual.input_bytes(pitch, k, true),
                input + 8 * 2 * pitch
            );
            let wide = 16 * k + 128;
            assert_eq!(
                VaeBand::NormStats.input_bytes(pitch, k, true),
                20 * pitch + wide
            );
            assert_eq!(
                VaeBand::ResAct.input_bytes(pitch, k, true),
                36 * pitch + wide
            );
            assert_eq!(
                VaeBand::Up2xPhase.input_bytes(pitch, k, true),
                6 * pitch + 32 * k
            );
            let filter = 9 * k * k + (k / 32 * 768).next_multiple_of(2048);
            let end = 30 * pitch + filter + 7 * pitch + metadata.next_multiple_of(2048);
            assert!(end <= 8 << 20);
            assert_eq!(end % 2048, 0);
            let stats_end = 33 * pitch
                + filter
                + 2 * (2 * pitch + 8 * k).next_multiple_of(2048)
                + wide.next_multiple_of(2048);
            let phase_end = 25 * pitch
                + 16 * k * k
                + (k / 8 * 768).next_multiple_of(2048)
                + (32 * k).next_multiple_of(2048);
            for end in [stats_end, phase_end] {
                assert_eq!(end % 2048, 0);
                assert!(end <= 8 << 20);
            }
        }
    }
}

impl NpuCtx {
    /// Increase allocation granularity only for fully budgeted image models.
    pub fn with_image_slabs(mut self) -> Self {
        if self.cfg.budget_bytes as u64 >= 4096u64 << 20 {
            for s in &mut self.sess {
                s.weight_slab_bytes = 256 << 20;
            }
        }
        self
    }

    pub fn new(backend: Box<dyn Backend>, cfg: NpuConfig) -> Result<NpuCtx, String> {
        Self::with_activations(backend, cfg, 2)
    }

    /// For synchronous graphs that never use activation buffer 1.
    pub fn single_activation(backend: Box<dyn Backend>, cfg: NpuConfig) -> Result<NpuCtx, String> {
        Self::with_activations(backend, cfg, 1)
    }

    fn with_activations(
        mut backend: Box<dyn Backend>,
        cfg: NpuConfig,
        count: usize,
    ) -> Result<NpuCtx, String> {
        if cfg.kc_max != 0 && cfg.kc_max < 32 {
            return Err(format!(
                "npu: kc_max {} is below 32 (0 = no K chunking)",
                cfg.kc_max
            ));
        }
        if !cfg.ycol {
            return Err(
                "npu: ycol must be true (the output parts of a linear are column-major tile runs)"
                    .into(),
            );
        }
        if cfg.max_blob_bytes > WEIGHT_BYTES {
            return Err(format!(
                "npu: max_blob_bytes {} is more than a weight buffer ({WEIGHT_BYTES})",
                cfg.max_blob_bytes
            ));
        }
        let act_bytes = if cfg.act_bytes == 0 {
            ACT_BYTES
        } else {
            cfg.act_bytes
        };
        let out_bytes = if cfg.out_bytes == 0 {
            OUT_BYTES
        } else {
            cfg.out_bytes
        };
        if act_bytes % ALIGN != 0 || out_bytes % ALIGN != 0 {
            return Err(format!(
                "npu: act_bytes ({act_bytes}) and out_bytes ({out_bytes}) must be multiples of {ALIGN}"
            ));
        }
        let n = backend.sessions();
        if n == 0 {
            return Err("npu: the backend has no sessions".into());
        }
        let init_slab = if cfg.max_blob_bytes >= (32 << 20) {
            cfg.max_blob_bytes
                .min(WEIGHT_BYTES)
                .next_power_of_two()
                .min(WEIGHT_BYTES)
        } else {
            WEIGHT_BYTES
        };
        let mut sess = Vec::with_capacity(n);
        for s in 0..n {
            let act = (0..count)
                .map(|_| backend.alloc(s, act_bytes))
                .collect::<Result<_, _>>()?;
            let out = backend.alloc(s, out_bytes)?;
            sess.push(Session {
                act,
                out,
                weights: Vec::new(),
                weight_bytes: 0,
                weight_slab_bytes: init_slab,
                alloc_full: false,
            });
        }
        let stats = NpuStats {
            sessions: n,
            weights: cfg.weights,
            kc_max: cfg.kc_max,
            ..Default::default()
        };
        let full_pass = !std::env::var("OXN_WAVE16_PASS")
            .is_ok_and(|v| v.trim().eq_ignore_ascii_case("off"))
            && backend.supports_full_pass();
        Ok(NpuCtx {
            image_session: None,
            image_slab_cap: None,
            // Keep one slot spare after two inputs, one output and a batch command.
            weight_slot_limit: crate::MAX_SLOTS - 1 - 3 - 1,
            full_pass,
            vtcm_ffn: std::env::var("OXN_WAVE18_FFN").is_ok_and(|s| s == "1")
                && backend.supports_vtcm_ffn(),
            backend: Arc::new(BackendGate {
                pd: (1..n).map(|_| Mutex::new(())).collect(),
                epoch: Default::default(),
                state: Mutex::new(BackendState {
                    #[cfg(test)]
                    last_batch: None,
                    nano_perop: false,
                    be: backend,
                    batch_cmd: vec![None; n],
                    active_hold_session: None,
                }),
            }),
            cfg,
            sess,
            stats: Mutex::new(stats),
            audit: Mutex::new(AuditStore::default()),
            pack_cpus: Vec::new(),
            packing_failed: false,
        })
    }

    /// Use the image pool's CPUs for packing. Pool construction pins its caller to one CPU;
    /// workers must explicitly pin themselves rather than inherit that caller's narrow mask.
    /// The caller's mask is never changed by packing.
    pub fn with_pack_cpus(mut self, cpus: &[usize]) -> Self {
        self.pack_cpus = cpus.to_vec();
        self
    }

    /// Synchronous DSA using this context's staging slots. An exclusive borrow
    /// keeps concurrent linear submissions off the same activation and output.
    pub fn dsa(&mut self, params: &crate::DsaParams) -> Result<crate::GemmStats, String> {
        self.backend
            .lock()
            .map_err(|_| "npu: poisoned backend")?
            .be
            .dsa(0, params)
    }

    /// Execute `OXN_OP_NEMO_MXFP4_MOE = 27` on session 0.
    pub fn nemo_mxfp4_moe(
        &mut self,
        args: &crate::NemoMxfp4Args,
    ) -> Result<crate::GemmStats, String> {
        let mut st = self.backend.lock().map_err(|_| "npu: poisoned backend")?;
        st.ensure_hold_session(0)?;
        st.be.nemo_mxfp4_moe(0, args)
    }

    /// Auxiliary PDs own separate staging mappings. The handle cannot keep a
    /// closed context alive or submit commands on the dense session.
    pub fn nano_aux(&self) -> Option<NanoAux> {
        (self.sessions() > 1).then(|| NanoAux(Arc::downgrade(&self.backend)))
    }

    /// Acquired VTCM capacity reported by the backend.
    pub fn vtcm_bytes(&mut self) -> Result<u32, String> {
        Ok(self
            .backend
            .lock()
            .map_err(|_| "npu: poisoned backend")?
            .be
            .vtcm_bytes())
    }

    /// True when the loaded backend advertises `OXN_CAP_NEMO_GDP` (`OXN_OP_NEMO_GDP = 28`).
    pub fn supports_nemo_gdp(&mut self) -> bool {
        self.backend
            .lock()
            .is_ok_and(|mut s| s.be.supports_nemo_gdp())
    }

    /// Synchronous in-VTCM HVX FP32/qf32 NemoChonk GDP recurrence using this context's staging slots.
    pub fn nemo_gdp(
        &mut self,
        params: &crate::NemoGdpParams,
    ) -> Result<crate::NemoGdpStats, String> {
        let mut st = self.backend.lock().map_err(|_| "npu: poisoned backend")?;
        st.ensure_hold_session(0)?;
        st.be.nemo_gdp(0, params)
    }

    // Single-session VTCM commands reuse activation 0. Never expose ownership
    // of the backend (or allow callers to unmap a placed weight).
    pub(crate) fn draft_backend(&mut self) -> Result<&mut dyn Backend, String> {
        if self.sessions() != 1 {
            return Err("VTCM draft needs one HOLD session".into());
        }
        Ok(Arc::get_mut(&mut self.backend)
            .ok_or("shared draft backend")?
            .state
            .get_mut()
            .map_err(|_| "npu: poisoned backend")?
            .be
            .as_mut())
    }

    /// Exclusive reuse of session zero's existing bounded ACT and OUT mappings.
    pub fn certified_tiles(&mut self, input: &[u8], out: &mut [i32]) -> Result<(), String> {
        use crate::hmx_cert::*;
        let blocks = input.len() / RECORD;
        if !(1..=MAX_BLOCKS).contains(&blocks)
            || input.len() != blocks * RECORD
            || out.len() != blocks * DOTS
        {
            return Err("invalid integer tile dimensions".into());
        }
        let y = self.out_buf_info(0)?;
        if y.len < std::mem::size_of_val(out) {
            return Err("short integer output".into());
        }
        let x = self.stage_draft(input)?;
        self.draft_backend()?.cert_int(x, y.slot, blocks as u32)?;
        // SAFETY: exclusive context, synchronous completion and checked output extent.
        unsafe { std::ptr::copy_nonoverlapping(y.ptr.cast::<i32>(), out.as_mut_ptr(), out.len()) }
        Ok(())
    }

    pub fn supports_vtcm_draft(&mut self) -> bool {
        self.draft_backend()
            .is_ok_and(|be| be.supports_vtcm_draft())
    }

    pub(crate) fn stage_draft(&mut self, bytes: &[u8]) -> Result<u32, String> {
        let buf = self.act_buf_info(0, 0)?;
        if bytes.len() > buf.len {
            return Err("short VTCM staging buffer".into());
        }
        // SAFETY: exclusive context, live activation mapping of checked length.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.ptr, bytes.len()) };
        Ok(buf.slot)
    }

    pub fn vtcm_draft_load(&mut self, pack: &crate::vdraft::OxvdPack) -> Result<(), String> {
        let len = crate::vdraft::VDRAFT_PAYLOAD_BYTES;
        if pack.payload.len() != len {
            return Err("bad VTCM payload size".into());
        }
        let slot = self.stage_draft(&pack.payload)?;
        let r =
            self.draft_backend()?
                .vtcm_draft_load(0, slot, 0, len as u32, Some(pack.checksum))?;
        if r.magic != crate::vdraft::VDRAFT_MAGIC || r.crc != pack.checksum {
            return Err("VTCM load mismatch".into());
        }
        Ok(())
    }

    pub fn vtcm_draft_step(
        &mut self,
        steps: u32,
        seed: u32,
        hidden: &[u8],
    ) -> Result<crate::VtcmDraftStepStats, String> {
        let len = crate::vdraft::VDRAFT_TARGET_H_BYTES;
        if hidden.len() != len {
            return Err("bad VTCM hidden size".into());
        }
        let slot = self.stage_draft(hidden)?;
        self.draft_backend()?
            .vtcm_draft_step(0, slot, 0, len as u32, steps, seed)
    }

    pub fn vtcm_draft_crc(&mut self) -> Result<crate::VtcmDraftCrcStats, String> {
        self.draft_backend()?.vtcm_draft_crc(0)
    }

    pub fn vtcm_draft_reset_kv(&mut self) -> Result<crate::VtcmDraftKvStats, String> {
        self.draft_backend()?.vtcm_draft_reset_kv(0)
    }
    pub fn vtcm_draft_rewind_kv(&mut self, pos: u32) -> Result<crate::VtcmDraftKvStats, String> {
        self.draft_backend()?.vtcm_draft_rewind_kv(0, pos)
    }

    /// Number of backend sessions managed by this context.
    pub fn sessions(&self) -> usize {
        self.sess.len()
    }

    /// Called at the outer prefill lease boundaries, after draining work on exit.
    pub fn nano_power(&self, active: bool) {
        self.backend
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .be
            .nano_power(active);
    }
    pub fn prefill_stream(&self, active: bool) {
        let mut st = self.backend.lock().unwrap_or_else(|e| e.into_inner());
        st.nano_perop = false;
        st.be.prefill_stream(active);
    }

    /// True when the loaded accelerator skeleton advertises `OXN_CAP_STREAM`.
    pub fn supports_stream(&self) -> bool {
        self.backend
            .lock()
            .map(|mut st| st.be.supports_stream())
            .unwrap_or(false)
    }

    /// True when `session` has an active `OXN_OP_STREAM` doorbell ring ready for non-blocking submit.
    pub fn stream_ready(&self, session: usize) -> bool {
        self.backend
            .lock()
            .map(|st| st.be.stream_ready(session))
            .unwrap_or(false)
    }

    /// Non-blocking single-flight `OXN_OP_HC_CHAIN` doorbell submit when stream-ready.
    /// Returns `Ok(None)` when the stream ring is not active or arguments require fallback.
    pub fn try_stream_submit_hc_chain(
        &self,
        down: &NpuLinear,
        up: &NpuLinear,
        x: &NpuAct,
        scale: f32,
        pre_gated: bool,
    ) -> Result<Option<(usize, NpuOut)>, String> {
        if down.session != up.session || down.blobs.len() != 1 || up.blobs.len() != 1 {
            return Ok(None);
        }
        let out = self.sess[down.session].out;
        let flags = if pre_gated { crate::HC_F_PRE_GATED } else { 0 };
        let (args, lay) =
            self.build_hc_chain_args(down, up, x, scale, flags, out.slot, 0, out.len)?;
        let mut st = self
            .backend
            .lock()
            .map_err(|_| "npu: backend mutex poisoned")?;
        if !st.be.stream_ready(down.session) {
            return Ok(None);
        }
        st.ensure_hold_session(down.session)?;
        st.be.stream_submit_hc_chain(down.session, &args)?;
        Ok(Some((
            down.session,
            NpuOut {
                ptr: out.ptr as *const u16,
                lay,
            },
        )))
    }

    /// Wait for the in-flight async doorbell op on `session` and record GEMM stats.
    pub fn stream_wait_and_record(&self, session: usize) -> Result<crate::GemmStats, String> {
        let s = {
            let mut st = self
                .backend
                .lock()
                .map_err(|_| "npu: backend mutex poisoned")?;
            st.be.stream_wait_stats(session)?
        };
        self.record_gemm_stats(1, &s);
        Ok(s)
    }

    /// Non-blocking single-flight `OXN_OP_HC_CHAIN` doorbell submit (requires `stream_ready(lin.session)`).
    pub fn stream_submit_hc_chain(
        &self,
        session: usize,
        args: &crate::HcChainArgs,
    ) -> Result<(), String> {
        let mut st = self
            .backend
            .lock()
            .map_err(|_| "npu: backend mutex poisoned")?;
        st.be.stream_submit_hc_chain(session, args)
    }

    /// Non-blocking single-flight `OXN_OP_GEMM` doorbell submit.
    pub fn stream_submit_gemm(&self, session: usize, args: &crate::GemmArgs) -> Result<(), String> {
        let mut st = self
            .backend
            .lock()
            .map_err(|_| "npu: backend mutex poisoned")?;
        st.be.stream_submit_gemm(session, args)
    }

    /// Non-blocking single-flight `OXN_OP_GEMM_W8A8` doorbell submit.
    pub fn stream_submit_gemm_w8a8(
        &self,
        session: usize,
        args: &crate::GemmW8a8Args,
    ) -> Result<(), String> {
        let mut st = self
            .backend
            .lock()
            .map_err(|_| "npu: backend mutex poisoned")?;
        st.be.stream_submit_gemm_w8a8(session, args)
    }

    /// Wait for the in-flight async doorbell op on `session`.
    pub fn stream_wait_stats(&self, session: usize) -> Result<crate::GemmStats, String> {
        let mut st = self
            .backend
            .lock()
            .map_err(|_| "npu: backend mutex poisoned")?;
        st.be.stream_wait_stats(session)
    }

    /// Explicitly release any multi-session `OXN_RES_HOLD` lock back to `OXN_RES_PEROP`.
    /// No-op for single-session contexts (which hold VTCM+HMX for the lifetime of the session).
    pub fn release_resmode(&self) -> Result<(), String> {
        let mut st = self
            .backend
            .lock()
            .map_err(|_| "npu: backend mutex poisoned")?;
        st.release_resmode()
    }

    /// Raw activation staging buffer descriptor for `session` and ping-pong buffer `id` (`0` or `1`).
    /// Valid for the lifetime of this [`NpuCtx`]; callers must ensure no backend op reads this
    /// buffer while host threads write to it.
    pub fn act_buf_info(&self, session: usize, id: usize) -> Result<Buf, String> {
        let s = self
            .sess
            .get(session)
            .ok_or_else(|| format!("npu: no session {session}"))?;
        s.act
            .get(id)
            .copied()
            .ok_or_else(|| format!("npu: no activation buffer {id}"))
    }

    /// Raw output staging buffer descriptor for `session`.
    pub fn out_buf_info(&self, session: usize) -> Result<Buf, String> {
        let s = self
            .sess
            .get(session)
            .ok_or_else(|| format!("npu: no session {session}"))?;
        Ok(s.out)
    }

    /// Per-session activation staging buffer size in bytes.
    pub fn act_bytes(&self) -> usize {
        self.sess.first().map_or(0, |s| s.act[0].len)
    }

    /// Per-session output staging buffer size in bytes.
    pub fn out_bytes(&self) -> usize {
        self.sess.first().map_or(0, |s| s.out.len)
    }

    /// True if the underlying backend advertises `OXN_OP_MOE_FFN` support.
    pub fn supports_moe_ffn(&self) -> bool {
        self.backend
            .lock()
            .map(|mut b| b.be.supports_moe_ffn())
            .unwrap_or(false)
    }

    /// True if the underlying backend advertises `MOE_F_PER_EXPERT_WSLOT` zero-copy slab support.
    pub fn supports_moe_ffn_slab(&self) -> bool {
        self.backend
            .lock()
            .map(|mut b| b.be.supports_moe_ffn_slab())
            .unwrap_or(false)
    }

    /// True if the underlying backend advertises `MOE_KIND_Q6K_8X8` (`kind = 6`) support.
    pub fn supports_moe_ffn_q6k(&self) -> bool {
        self.backend
            .lock()
            .map(|mut b| b.be.supports_moe_ffn_q6k())
            .unwrap_or(false)
    }

    pub fn supports_moe_w4a8_grouped(&self) -> bool {
        self.backend
            .lock()
            .is_ok_and(|mut b| b.be.supports_moe_w4a8_grouped())
    }

    /// True if the underlying backend advertises Wave 12 `MOE_KIND_W4A8` (`CAP_W4A8_MOE`) support.
    pub fn supports_moe_ffn_w4a8(&self) -> bool {
        self.backend
            .lock()
            .map(|mut b| b.be.supports_moe_ffn_w4a8())
            .unwrap_or(false)
    }

    /// True if the underlying backend advertises `OXN_OP_HC_CHAIN` support and weights are W8.
    pub fn supports_hc_chain(&self) -> bool {
        self.cfg.weights == WFmt::W8
            && self
                .backend
                .lock()
                .map(|mut b| b.be.supports_hc_chain())
                .unwrap_or(false)
    }

    /// True if the underlying backend advertises `OXN_CAP_HC_PRE_GATED` support and weights are W8.
    pub fn supports_hc_pre_gated(&self) -> bool {
        self.cfg.weights == WFmt::W8
            && self
                .backend
                .lock()
                .map(|mut b| b.be.supports_hc_pre_gated())
                .unwrap_or(false)
    }

    /// True if the underlying backend advertises `OXN_CAP_HC_SWIGLU` support and weights are W8.
    pub fn supports_hc_swiglu(&self) -> bool {
        self.cfg.weights == WFmt::W8
            && self
                .backend
                .lock()
                .map(|mut b| b.be.supports_hc_swiglu())
                .unwrap_or(false)
    }

    /// True if the underlying backend advertises native dense quantized GEMM (`Q4_K`/`Q5_K`/`Q6_K`/`LUT4`
    /// via `OXN_GF_*` flags + `cb`-outer weight-stationary loop).
    pub fn supports_gemm_native_quant(&self) -> bool {
        self.backend
            .lock()
            .map(|mut b| b.be.supports_gemm_native_quant())
            .unwrap_or(false)
    }

    /// True if the underlying backend advertises `OXN_OP_BATCH` multi-op command list support.
    pub fn supports_batch(&self) -> bool {
        self.backend
            .lock()
            .map(|mut b| b.be.supports_batch())
            .unwrap_or(false)
    }

    /// True if the underlying backend advertises `OXN_OP_GEMM_W8A8` 45 TOPS INT8 HMX support.
    pub fn supports_w8a8(&self) -> bool {
        self.backend
            .lock()
            .map(|mut b| b.be.supports_w8a8())
            .unwrap_or(false)
    }

    /// True if the underlying backend advertises `OXN_HC_F_OUT_ACT` + `abuf[2]` inter-slice overlap.
    pub fn supports_hc_out_act(&self) -> bool {
        self.cfg.weights == WFmt::W8
            && self
                .backend
                .lock()
                .map(|mut b| b.be.supports_hc_out_act())
                .unwrap_or(false)
    }

    /// True if the underlying backend advertises `OXN_GF_SWIGLU` fused gate+up HVX SwiGLU epilogue.
    pub fn supports_gemm_swiglu(&self) -> bool {
        self.backend
            .lock()
            .map(|mut b| b.be.supports_gemm_swiglu())
            .unwrap_or(false)
    }

    /// True if the underlying backend advertises `OXN_MOE_F_GATHER_ROWS` DSP-side row gather.
    pub fn supports_moe_ffn_gather_rows(&self) -> bool {
        self.backend
            .lock()
            .map(|mut b| b.be.supports_moe_ffn_gather_rows())
            .unwrap_or(false)
    }

    /// True if the underlying backend advertises `OXN_CAP_ATTN` (Wave 10 HMX FlashAttention-2).
    pub fn supports_attn(&self) -> bool {
        self.backend
            .lock()
            .map(|mut b| b.be.supports_attn())
            .unwrap_or(false)
    }

    /// True if the underlying backend advertises `OXN_CAP_ATTN_V2` (Wave 10B: `ATTN_F_KV_Q8` + `D=256`).
    pub fn supports_attn_v2(&self) -> bool {
        self.backend
            .lock()
            .map(|mut b| b.be.supports_attn_v2())
            .unwrap_or(false)
    }

    /// Fatal session state after an unsuccessful submission. Never replay it.
    pub fn session_failed(&self) -> bool {
        self.backend
            .lock()
            .map(|st| st.be.session_failed())
            .unwrap_or(true)
    }

    pub fn supports_multi_ffn(&self) -> bool {
        self.backend
            .lock()
            .map(|mut st| st.be.supports_multi_ffn())
            .unwrap_or(false)
    }

    /// Submit a producer and consumer with a private VTCM intermediate.
    pub fn run_vtcm_ffn(&self, session: usize, pair: &[BatchCmd; 2]) -> Result<GemmStats, String> {
        self.run_vtcm_ffns(session, pair)
    }

    /// One atomic validation boundary. Never split a list across submissions.
    pub fn run_vtcm_ffns(&self, session: usize, cmds: &[BatchCmd]) -> Result<GemmStats, String> {
        let mut st = if session == 0 {
            let st = self
                .backend
                .state
                .lock()
                .map_err(|_| "npu: backend mutex poisoned")?;
            if st.nano_perop
                && (st.batch_cmd.first().is_some_and(Option::is_none)
                    || st.active_hold_session.is_some())
            {
                drop(
                    self.backend
                        .epoch
                        .write()
                        .unwrap_or_else(|e| e.into_inner()),
                );
            }
            st
        } else {
            self.backend
                .lock()
                .map_err(|_| "npu: backend mutex poisoned")?
        };
        let flags = match cmds.len() {
            2 if st.be.supports_vtcm_ffn() => crate::BATCH_F_VTCM_FFN,
            n if (4..=BATCH_MAX as usize).contains(&n)
                && n.is_multiple_of(2)
                && st.be.supports_multi_ffn() =>
            {
                crate::BATCH_F_MULTI_FFN
            }
            _ => return Err("npu: unsupported FFN list".into()),
        };
        if self.packing_failed
            || cmds
                .as_chunks::<2>()
                .0
                .iter()
                .any(|pair| crate::ffn_edge_bytes(pair, st.be.vtcm_bytes()).is_none())
        {
            return Err("npu: unsupported private FFN edge".into());
        }
        let stats = st.submit(session, cmds, flags)?;
        self.record_gemm_stats(1, &stats);
        Ok(stats)
    }

    /// Whether W8A8 producers can apply a RELU2T16 table.
    pub fn supports_w8a8_relu2(&self) -> bool {
        self.backend
            .lock()
            .map(|mut b| b.be.supports_w8a8_relu2())
            .unwrap_or(false)
    }

    /// True if the underlying backend advertises `OXN_CAP_W8A8_SWIGLU` (Wave 11B: `OXN_W8A8_F_SWIGLU`).
    pub fn supports_w8a8_swiglu(&self) -> bool {
        self.backend
            .lock()
            .map(|mut b| b.be.supports_w8a8_swiglu())
            .unwrap_or(false)
    }

    /// Fused in-VTCM HyperConnections chain: `Y = SiLU(scale * (X * W_down^T)) * W_up^T`.
    /// Returns an `NpuOut` with the exact `ycol=1` layout produced by [`NpuCtx::run`].
    pub fn run_hc_chain(
        &self,
        down: &NpuLinear,
        up: &NpuLinear,
        x: &NpuAct,
        scale: f32,
    ) -> Result<NpuOut, String> {
        self.run_hc_chain_inner(down, up, x, scale, crate::HC_F_YCOL)
    }

    /// Fused in-VTCM HyperConnections chain with in-DSP `hc_pre_gated` reduction (`OXN_HC_F_PRE_GATED`):
    /// `Y[T, O/4] = 0.25 * sum_{s=0..3} X[T, s*(O/4)+d] * sigmoid((SiLU(scale*(X*W_down^T))*W_up^T)[T, s*(O/4)+d])`.
    /// Returns a 4x smaller `NpuOut` (`OutLayout { o: up.o / 4, .. }`).
    pub fn hc_chain_pre_gated(
        &self,
        down: &NpuLinear,
        up: &NpuLinear,
        x: &NpuAct,
        scale: f32,
    ) -> Result<NpuOut, String> {
        self.run_hc_chain_inner(down, up, x, scale, crate::HC_F_PRE_GATED)
    }

    #[expect(clippy::manual_is_multiple_of, clippy::too_many_arguments)]
    fn build_hc_chain_args(
        &self,
        down: &NpuLinear,
        up: &NpuLinear,
        x: &NpuAct,
        scale: f32,
        flags: u32,
        y_slot: u32,
        y_off: u32,
        y_cap: usize,
    ) -> Result<(HcChainArgs, OutLayout), String> {
        if self.packing_failed {
            return Err("npu: discard context after packing failure".into());
        }
        if down.fmt != DenseWFmt::W8 || up.fmt != DenseWFmt::W8 {
            return Err(format!(
                "npu: hc_chain requires W8 weights (got down={:?}, up={:?})",
                down.fmt, up.fmt
            ));
        }
        if x.session != down.session || x.session != up.session {
            return Err("npu: hc_chain session mismatch".into());
        }
        let pre_gated = (flags & crate::HC_F_PRE_GATED) != 0;
        let out_act = (flags & crate::HC_F_OUT_ACT) != 0;
        if down.k != down.kc
            || up.k != up.kc
            || down.blobs.len() != 1
            || up.blobs.len() != 1
            || x.lay.k != down.k
            || x.lay.kc != down.kc
            || down.o != up.k
            || down.o > crate::HC_MAX_M as usize
            || !scale.is_finite()
            || (pre_gated && (down.k != up.o || up.o % 128 != 0))
        {
            return Err(format!(
                "npu: hc_chain incompatible shapes down={}x{} (blobs={}) up={}x{} (blobs={}) flags=0x{:x}",
                down.k,
                down.o,
                down.blobs.len(),
                up.k,
                up.o,
                up.blobs.len(),
                flags
            ));
        }
        let out_o = if pre_gated { up.o / 4 } else { up.o };
        let lay = OutLayout {
            t_pad: x.lay.t_pad,
            o: out_o,
            nchunks: 1,
            ycol: !out_act,
        };
        if (y_off as usize) % ALIGN != 0 || y_off as usize + lay.bytes() > y_cap {
            return Err(format!(
                "npu: hc_chain output ({} + {} B) does not fit destination buffer ({y_cap} B)",
                y_off,
                lay.bytes()
            ));
        }
        if x.slot == y_slot {
            let x0 = x.buf_off as usize;
            let x1 = x0 + x.lay.bytes();
            let y0 = y_off as usize;
            let y1 = y0 + lay.bytes();
            if x0 < y1 && y0 < x1 {
                return Err("npu: hc_chain input and output buffers overlap".into());
            }
        }
        let wd = down.blobs[0];
        let wu = up.blobs[0];
        let args = HcChainArgs {
            x_slot: x.slot,
            x_off: x.buf_off,
            wd_slot: wd.slot,
            wd_off: wd.off,
            wu_slot: wu.slot,
            wu_off: wu.off,
            y_slot,
            y_off,
            r_tot: (x.lay.t_pad / 32) as u32,
            k: down.k as u32,
            m: down.o as u32,
            o: up.o as u32,
            scale_f32_bits: scale.to_bits(),
            flags,
        };
        Ok((args, lay))
    }

    fn run_hc_chain_inner(
        &self,
        down: &NpuLinear,
        up: &NpuLinear,
        x: &NpuAct,
        scale: f32,
        flags: u32,
    ) -> Result<NpuOut, String> {
        let out = self.sess[down.session].out;
        let (args, lay) =
            self.build_hc_chain_args(down, up, x, scale, flags, out.slot, 0, out.len)?;
        let s = {
            let mut st = self.backend.lock().expect("npu backend");
            st.ensure_hold_session(down.session)?;
            st.be.hc_chain(down.session, &args)?
        };
        self.record_gemm_stats(1, &s);
        Ok(NpuOut {
            ptr: out.ptr as *const u16,
            lay,
        })
    }

    /// Fused in-VTCM HyperConnections chain writing `[rt][ot]` FP16 activation tiles directly into
    /// `dst` (`OXN_HC_F_OUT_ACT`, optionally combined with `OXN_HC_F_PRE_GATED`), so subsequent
    /// dense GEMM / `shexp_chain` ops can consume `dst` directly with zero CPU unpack/repack.
    /// Also returns an `NpuOut` (`ycol = false`) over `dst` for callers that need CPU access to
    /// the intermediate activations (e.g. Qwen4 router / `ssm_beta` / `qsa_sel`).
    pub fn hc_chain_to_act(
        &self,
        down: &NpuLinear,
        up: &NpuLinear,
        x: &NpuAct,
        scale: f32,
        pre_gated: bool,
        dst: &NpuAct,
    ) -> Result<NpuOut, String> {
        let (args, out) = self.prepare_hc_to_act(down, up, x, scale, pre_gated, dst)?;
        let s = {
            let mut st = self.backend.lock().expect("npu backend");
            st.ensure_hold_session(down.session)?;
            st.be.hc_chain(down.session, &args)?
        };
        self.record_gemm_stats(1, &s);
        Ok(out)
    }

    fn prepare_hc_to_act(
        &self,
        down: &NpuLinear,
        up: &NpuLinear,
        x: &NpuAct,
        scale: f32,
        pre_gated: bool,
        dst: &NpuAct,
    ) -> Result<(HcChainArgs, NpuOut), String> {
        if dst.session != down.session {
            return Err("npu: hc_chain_to_act destination session mismatch".into());
        }
        let out_o = if pre_gated { up.o / 4 } else { up.o };
        if dst.lay.t_pad != x.lay.t_pad || dst.lay.k != out_o || dst.lay.kc != out_o {
            return Err(format!(
                "npu: hc_chain_to_act dst shape (t_pad={}, k={}, kc={}) != expected ({}, {}, {})",
                dst.lay.t_pad, dst.lay.k, dst.lay.kc, x.lay.t_pad, out_o, out_o
            ));
        }
        let flags = crate::HC_F_OUT_ACT | if pre_gated { crate::HC_F_PRE_GATED } else { 0 };
        let (args, lay) = self.build_hc_chain_args(
            down,
            up,
            x,
            scale,
            flags,
            dst.slot,
            dst.buf_off,
            dst.buf_off as usize + dst.lay.bytes(),
        )?;
        Ok((
            args,
            NpuOut {
                ptr: dst.as_mut_ptr(),
                lay,
            },
        ))
    }

    /// Qwen4 HC mix, interleaved shared expert SwiGLU and down projection.
    /// The HC output stays readable for the CPU router after submission.
    #[allow(clippy::too_many_arguments)]
    pub fn run_hc_swiglu_down(
        &self,
        hc_down: &NpuLinear,
        hc_up: &NpuLinear,
        x: &NpuAct,
        scale: f32,
        mixed: &NpuAct,
        gate_up: &NpuLinear,
        down: &NpuLinear,
        mid: &NpuAct,
    ) -> Result<(NpuOut, NpuOut), String> {
        if mixed.slot == mid.slot || mixed.slot == self.out_buf_info(mixed.session)?.slot {
            return Err("npu: HC mix must have dedicated storage".into());
        }
        let (args, output) = self.prepare_hc_to_act(hc_down, hc_up, x, scale, true, mixed)?;
        let y = self.swiglu_down_inner(gate_up, down, mixed, mid, Some(args), None)?;
        Ok((output, y))
    }

    #[expect(clippy::manual_is_multiple_of)]
    fn build_shexp_chain_args(
        &self,
        gate_up: &NpuLinear,
        down: &NpuLinear,
        x: &NpuAct,
        y_slot: u32,
        y_off: u32,
        y_cap: usize,
    ) -> Result<(HcChainArgs, OutLayout), String> {
        if self.packing_failed {
            return Err("npu: discard context after packing failure".into());
        }
        if gate_up.fmt != DenseWFmt::W8 || down.fmt != DenseWFmt::W8 {
            return Err(format!(
                "npu: shexp_chain requires W8 weights (got gate_up={:?}, down={:?})",
                gate_up.fmt, down.fmt
            ));
        }
        if x.session != gate_up.session || x.session != down.session {
            return Err("npu: shexp_chain session mismatch".into());
        }
        if gate_up.k != gate_up.kc
            || down.k != down.kc
            || gate_up.blobs.len() != 1
            || down.blobs.len() != 1
            || x.lay.k != gate_up.k
            || x.lay.kc != gate_up.kc
            || gate_up.o != 2 * down.k
            || down.k > crate::HC_MAX_M as usize
        {
            return Err(format!(
                "npu: shexp_chain incompatible shapes gate_up={}x{} (blobs={}) down={}x{} (blobs={})",
                gate_up.k,
                gate_up.o,
                gate_up.blobs.len(),
                down.k,
                down.o,
                down.blobs.len()
            ));
        }
        let lay = OutLayout {
            t_pad: x.lay.t_pad,
            o: down.o,
            nchunks: 1,
            ycol: true,
        };
        if (y_off as usize) % ALIGN != 0 || y_off as usize + lay.bytes() > y_cap {
            return Err(format!(
                "npu: shexp_chain output ({} + {} B) does not fit destination buffer ({y_cap} B)",
                y_off,
                lay.bytes()
            ));
        }
        let wgu = gate_up.blobs[0];
        let wd = down.blobs[0];
        let args = HcChainArgs {
            x_slot: x.slot,
            x_off: x.buf_off,
            wd_slot: wgu.slot,
            wd_off: wgu.off,
            wu_slot: wd.slot,
            wu_off: wd.off,
            y_slot,
            y_off,
            r_tot: (x.lay.t_pad / 32) as u32,
            k: gate_up.k as u32,
            m: down.k as u32,
            o: down.o as u32,
            scale_f32_bits: 1.0f32.to_bits(),
            flags: crate::HC_F_SWIGLU,
        };
        Ok((args, lay))
    }

    /// Fused in-VTCM shared-expert FFN chain (`OXN_HC_F_SWIGLU`):
    /// `Y[T, O] = (SiLU(X * W_gate^T) * (X * W_up^T)) * W_down^T`
    /// where `gate_up` holds `[W_gate; W_up]` (`o == 2 * M`) and `down` holds `W_down` (`k == M, o == O`).
    pub fn shexp_chain(
        &self,
        gate_up: &NpuLinear,
        down: &NpuLinear,
        x: &NpuAct,
    ) -> Result<NpuOut, String> {
        let out = self.sess[gate_up.session].out;
        let (args, lay) = self.build_shexp_chain_args(gate_up, down, x, out.slot, 0, out.len)?;
        let s = {
            let mut st = self.backend.lock().expect("npu backend");
            st.ensure_hold_session(gate_up.session)?;
            st.be.hc_chain(gate_up.session, &args)?
        };
        self.record_gemm_stats(1, &s);
        Ok(NpuOut {
            ptr: out.ptr as *const u16,
            lay,
        })
    }

    fn record_gemm_stats(&self, calls: u64, s: &GemmStats) {
        let mut st = self.stats.lock().expect("npu stats");
        st.calls += calls;
        st.gemm_s += s.wall_s;
        st.dsp_us += s.dsp_us as u64;
        st.pcycles += s.pcycles;
        st.hmx_pcycles += s.hmx_pcycles;
        st.deq_cycles += s.deq_pcycles;
    }

    fn push_linear_cmds(
        lin: &NpuLinear,
        x: &NpuAct,
        y_slot: u32,
        y_base_off: u32,
        lay: &OutLayout,
        vtcm_bytes: usize,
        cmds: &mut Vec<BatchCmd>,
    ) {
        let col_bytes = (x.lay.t_pad / 32) * tiles::TILE_BYTES;
        match lin.readout() {
            Some((k_blk, flags, shift_plus_1)) => {
                for b in &lin.blobs {
                    let c = b.chunk as usize;
                    let a = GemmW8a8Args {
                        x_slot: x.slot,
                        x_off: x.buf_off + (c * x.lay.chunk_bytes()) as u32,
                        w_slot: b.slot,
                        w_off: b.off,
                        y_slot,
                        y_off: y_base_off
                            + (c * lay.chunk_bytes() + b.ot0 as usize * col_bytes) as u32,
                        t: x.lay.t_pad as u32,
                        k: lin.kc as u32,
                        o: 32 * b.nt,
                        k_blk,
                        flags,
                        shift_plus_1,
                        vtcm_cap: 0,
                    };
                    cmds.push(BatchCmd::gemm_w8a8(&a));
                }
            }
            None => {
                let fmt = lin.fmt;
                let flags = fmt.gemm_flag() | GF_YCOL;
                for b in &lin.blobs {
                    let c = b.chunk as usize;
                    let a = GemmArgs {
                        x_slot: x.slot,
                        x_off: x.buf_off + (c * x.lay.chunk_bytes()) as u32,
                        w_slot: b.slot,
                        w_off: b.off,
                        y_slot,
                        y_off: y_base_off
                            + (c * lay.chunk_bytes() + b.ot0 as usize * col_bytes) as u32,
                        t: x.lay.t_pad as u32,
                        k: lin.kc as u32,
                        o: 32 * b.nt,
                        flags,
                        r: 0,
                        c: pick_c_dense(vtcm_bytes, x.lay.t_pad, lin.kc, 32 * b.nt as usize, fmt),
                    };
                    cmds.push(BatchCmd::gemm(&a));
                }
            }
        }
    }

    /// Automatic production policy, fixed at context creation. Explicit
    /// run_full_pass remains a capability-checked diagnostic primitive.
    pub fn full_pass_enabled(&self) -> bool {
        self.full_pass
    }

    pub fn batch_limit(&self) -> usize {
        if self.full_pass {
            crate::FULL_PASS_MAX
        } else {
            BATCH_MAX as usize
        }
    }

    fn submit_prepared(
        &self,
        st: &mut BackendState,
        session: usize,
        cmds: &[BatchCmd],
    ) -> Result<(GemmStats, u64), String> {
        // Oversized lists retain legacy chunking. Never replay a failed submission.
        let full = self.full_pass && cmds.len() <= crate::FULL_PASS_MAX;
        let calls = if full {
            1
        } else {
            cmds.len().div_ceil(BATCH_MAX as usize) as u64
        };
        Ok((
            st.submit(
                session,
                cmds,
                if full { crate::BATCH_F_FULL_PASS } else { 0 },
            )?,
            calls,
        ))
    }

    /// Project resident W8A8 siblings in a single submission. All returned views
    /// expire on the next use of the session output buffer, as with `run`.
    pub fn run_w8a8_group(&self, group: &[&NpuLinear], x: &NpuAct) -> Result<Vec<NpuOut>, String> {
        let out = self.out_buf_info(x.session)?;
        if !self.full_pass || group.is_empty() || x.slot == out.slot || x.lay.k != x.lay.kc {
            return Err("npu: incompatible full pass".into());
        }
        let mut cmds = Vec::new();
        let mut views = Vec::new();
        let mut offset = 0usize;
        for lin in group {
            if lin.session != x.session || lin.k != x.lay.k || lin.kc != lin.k || !lin.fmt.is_w8a8()
            {
                return Err("npu: incompatible W8A8 projection".into());
            }
            let lay = OutLayout {
                t_pad: x.lay.t_pad,
                o: lin.o,
                nchunks: 1,
                ycol: true,
            };
            let end = offset
                .checked_add(lay.bytes())
                .filter(|&n| n <= out.len)
                .ok_or("npu: group exceeds output buffer")?;
            Self::push_linear_cmds(
                lin,
                x,
                out.slot,
                u32::try_from(offset).map_err(|_| "npu: output offset overflow")?,
                &lay,
                0,
                &mut cmds,
            );
            // SAFETY: each whole tile is aligned and the entire view fits in out.
            views.push(NpuOut {
                ptr: unsafe { out.ptr.add(offset) }.cast(),
                lay,
            });
            offset = end;
        }
        self.run_full_pass(x.session, &cmds)?;
        Ok(views)
    }

    /// Submit resident commands in order, or fail without splitting. After setup
    /// (capability query, mapping and session HOLD), this issues one FastRPC call.
    /// Adjacent W8A8 projections may share an input. Chain outputs via slot/offset.
    pub fn run_full_pass(&self, session: usize, cmds: &[BatchCmd]) -> Result<GemmStats, String> {
        if self.packing_failed {
            return Err("npu: discard context after packing failure".into());
        }
        let stats = self
            .backend
            .lock()
            .map_err(|_| "npu: backend mutex poisoned")?
            .submit(session, cmds, crate::BATCH_F_FULL_PASS)?;
        self.record_gemm_stats(1, &stats);
        Ok(stats)
    }

    /// Execute a slice of [`BatchCmd`] descriptors on `session` in a single `OXN_OP_BATCH` ioctl
    /// up to the negotiated limit (otherwise legacy chunks), using the session's cached
    /// command buffer.
    pub fn run_batch_cmds(&self, session: usize, cmds: &[BatchCmd]) -> Result<GemmStats, String> {
        if self.packing_failed {
            return Err("npu: discard context after packing failure".into());
        }
        let (s, ioctls) = {
            let mut st = self
                .backend
                .lock()
                .map_err(|_| "npu: backend mutex poisoned")?;
            self.submit_prepared(&mut st, session, cmds)?
        };
        self.record_gemm_stats(ioctls, &s);
        Ok(s)
    }

    /// Execute fused dense FFN in a **single `OXN_OP_BATCH` FastRPC ioctl** (`W9-3` / `Wave 11B`):
    /// `gate_up` (`O = 2 * down.k`, weights packed as interleaved `[g_j, u_j]` 32-col tile pairs)
    /// runs with `OXN_GF_SWIGLU` (for FP16/W8/native-quant) OR `OXN_W8A8_F_SWIGLU` (for `DenseWFmt::W8A8`)
    /// in row-major activation tile order (`ycol = 0`) writing half-width `h[T, down.k]` directly into
    /// `mid_act`, immediately followed by `down` reading `mid_act` and writing into the session output buffer.
    /// Zero host round-trip and zero CPU SwiGLU / repack!
    /// Treat mid_act as scratch. Wave 18 can leave its mapped bytes unchanged.
    pub fn run_swiglu_and_down(
        &self,
        gate_up: &NpuLinear,
        down: &NpuLinear,
        x: &NpuAct,
        mid_act: &NpuAct,
    ) -> Result<NpuOut, String> {
        self.swiglu_down_inner(gate_up, down, x, mid_act, None, None)
    }

    fn swiglu_down_inner(
        &self,
        gate_up: &NpuLinear,
        down: &NpuLinear,
        x: &NpuAct,
        mid_act: &NpuAct,
        hc: Option<HcChainArgs>,
        prepare: Option<&mut dyn FnMut()>,
    ) -> Result<NpuOut, String> {
        if self.packing_failed {
            return Err("npu: discard context after packing failure".into());
        }
        let session = gate_up.session;
        if down.session != session || x.session != session || mid_act.session != session {
            return Err("npu: fused swiglu -> down session mismatch".into());
        }
        if gate_up.k != gate_up.kc || x.lay.k != gate_up.k || x.lay.kc != gate_up.kc {
            return Err(format!(
                "npu: fused swiglu gate_up requires single-chunk K (gate_up={}x{}/{}, x={}x{}/{})",
                gate_up.o, gate_up.k, gate_up.kc, x.lay.t_pad, x.lay.k, x.lay.kc
            ));
        }
        if gate_up.o != 2 * down.k || !gate_up.o.is_multiple_of(64) {
            return Err(format!(
                "npu: fused swiglu gate_up.o ({}) must equal 2 * down.k ({})",
                gate_up.o, down.k
            ));
        }
        if mid_act.lay.t_pad != x.lay.t_pad || mid_act.lay.k != down.k || mid_act.lay.kc != down.kc
        {
            return Err(format!(
                "npu: fused swiglu mid_act ({}x{}/{}) must match down ({}x{}/{})",
                mid_act.lay.t_pad, mid_act.lay.k, mid_act.lay.kc, down.o, down.k, down.kc
            ));
        }
        let nchunks = down.k / down.kc;
        let out = self.sess[session].out;
        let mut out_lay = OutLayout {
            t_pad: mid_act.lay.t_pad,
            o: down.o,
            nchunks,
            ycol: true,
        };
        if out_lay.bytes() > out.len {
            return Err(format!(
                "npu: fused swiglu down output ({} MiB) does not fit the {} MiB buffer",
                out_lay.bytes() >> 20,
                out.len >> 20
            ));
        }
        if mid_act.slot == out.slot {
            let m0 = mid_act.buf_off as usize;
            let m1 = m0 + mid_act.lay.bytes();
            if m0 < out_lay.bytes() && 0 < m1 {
                return Err("npu: fused swiglu mid_act overlaps session output buffer".into());
            }
        }
        let chunk_o = 2 * down.kc;
        let chunk_nt = (chunk_o / 32) as u32;
        let (s, ioctls) = {
            let mut st = self
                .backend
                .lock()
                .map_err(|_| "npu: backend mutex poisoned")?;
            let vtcm = st.be.vtcm_bytes() as usize;
            let mut cmds =
                Vec::with_capacity(nchunks + down.blobs.len() + usize::from(hc.is_some()));
            if let Some(args) = hc {
                cmds.push(BatchCmd::hc_chain(&args));
            }
            if let Some((k_blk, flags, shift_plus_1)) = gate_up.readout() {
                if !st.be.supports_w8a8_swiglu()
                    || !st.be.supports_batch()
                    || (flags & crate::W8A8_F_W4 != 0 && !st.be.supports_gemm_w4a8())
                {
                    return Err("npu: unsupported dense SwiGLU batch".into());
                }
                // The private intermediate must match down's activation layout.
                let gu_flags = (flags & !W8A8_F_YCOL) | W8A8_F_SWIGLU;
                for c in 0..nchunks {
                    let ot_start = (c as u32) * chunk_nt;
                    // W8A8 records are K-block-outer ([K/k_blk][b.nt]), so each down K-chunk
                    // must match an exact W8A8 blob boundary.
                    let blob = gate_up
                        .blobs
                        .iter()
                        .find(|b| b.chunk == 0 && b.ot0 == ot_start && b.nt == chunk_nt)
                        .ok_or_else(|| {
                            format!(
                                "npu: fused W8A8 swiglu chunk {c} (ot {ot_start}, nt {chunk_nt}) does not match a single W8A8 blob"
                            )
                        })?;
                    let y_off = mid_act.buf_off + (c * mid_act.lay.chunk_bytes()) as u32;
                    cmds.push(BatchCmd::gemm_w8a8(&GemmW8a8Args {
                        x_slot: x.slot,
                        x_off: x.buf_off,
                        w_slot: blob.slot,
                        w_off: blob.off,
                        y_slot: mid_act.slot,
                        y_off,
                        t: x.lay.t_pad as u32,
                        k: gate_up.kc as u32,
                        o: chunk_o as u32,
                        k_blk,
                        flags: gu_flags,
                        shift_plus_1,
                        vtcm_cap: 0,
                    }));
                }
            } else {
                if !st.be.supports_gemm_swiglu() || !st.be.supports_batch() {
                    return Err("npu: backend lacks CAP_GEMM_SWIGLU or CAP_BATCH".into());
                }
                let strip_bytes = match gate_up.fmt {
                    DenseWFmt::Fp16 => (gate_up.kc / 32) * tiles::TILE_BYTES,
                    DenseWFmt::W8 => (gate_up.kc / 32) * 1152,
                    DenseWFmt::Q4K => {
                        crate::moe_strip32_bytes(crate::MOE_KIND_Q4K_8X8, gate_up.kc as u32)
                            as usize
                    }
                    DenseWFmt::Q5K => {
                        crate::moe_strip32_bytes(crate::MOE_KIND_Q5K_8X8, gate_up.kc as u32)
                            as usize
                    }
                    DenseWFmt::Q6K => {
                        crate::moe_strip32_bytes(crate::MOE_KIND_Q6K_8X8, gate_up.kc as u32)
                            as usize
                    }
                    DenseWFmt::Lut4Iq4Xs => {
                        crate::moe_strip32_bytes(crate::MOE_KIND_LUT4_IQ4_XS, gate_up.kc as u32)
                            as usize
                    }
                    DenseWFmt::Lut4Iq3S => {
                        crate::moe_strip32_bytes(crate::MOE_KIND_LUT4_IQ3_S, gate_up.kc as u32)
                            as usize
                    }
                    DenseWFmt::Lut4Iq3Xxs => {
                        crate::moe_strip32_bytes(crate::MOE_KIND_LUT4_IQ3_XXS, gate_up.kc as u32)
                            as usize
                    }
                    DenseWFmt::W4A8 { .. } | DenseWFmt::W8A8 { .. } => unreachable!(),
                };
                let gu_flags = gate_up.fmt.gemm_flag() | crate::GF_SWIGLU;
                let mut c_gu = pick_c_dense(vtcm, x.lay.t_pad, gate_up.kc, chunk_o, gate_up.fmt);
                if c_gu != 0 && (c_gu & 1) != 0 {
                    c_gu = (c_gu + 1).min(chunk_nt);
                }
                for c in 0..nchunks {
                    let ot_start = (c as u32) * chunk_nt;
                    let ot_end = ot_start + chunk_nt;
                    let blob = gate_up
                        .blobs
                        .iter()
                        .find(|b| b.chunk == 0 && b.ot0 <= ot_start && b.ot0 + b.nt >= ot_end)
                        .ok_or_else(|| {
                            format!(
                                "npu: fused swiglu chunk {c} (ot {ot_start}..{ot_end}) crosses gate_up weight blob boundary"
                            )
                        })?;
                    let rel_ot = (ot_start - blob.ot0) as usize;
                    let w_off = blob.off + (rel_ot * strip_bytes) as u32;
                    let y_off = mid_act.buf_off + (c * mid_act.lay.chunk_bytes()) as u32;
                    cmds.push(BatchCmd::gemm(&GemmArgs {
                        x_slot: x.slot,
                        x_off: x.buf_off,
                        w_slot: blob.slot,
                        w_off,
                        y_slot: mid_act.slot,
                        y_off,
                        t: x.lay.t_pad as u32,
                        k: gate_up.kc as u32,
                        o: chunk_o as u32,
                        flags: gu_flags,
                        r: 0,
                        c: c_gu,
                    }));
                }
            }
            Self::push_linear_cmds(down, mid_act, out.slot, 0, &out_lay, vtcm, &mut cmds);
            // Only this builder owns the intermediate. Generic command lists
            // promise observable writes, even for an identical pair.
            let multi = self.vtcm_ffn
                && hc.is_none()
                && x.slot != out.slot
                && x.slot != mid_act.slot
                && st.be.supports_multi_ffn();
            if let Some(tiles) = multi
                .then(|| tiled_edges(&cmds, nchunks, st.be.vtcm_bytes()))
                .flatten()
            {
                out_lay.ycol = false;
                (
                    st.submit_with_prepare(session, &tiles, crate::BATCH_F_MULTI_FFN, prepare)?,
                    1,
                )
            } else if self.vtcm_ffn && crate::ffn_edge_bytes(&cmds, st.be.vtcm_bytes()).is_some() {
                (
                    st.submit_with_prepare(session, &cmds, crate::BATCH_F_VTCM_FFN, prepare)?,
                    1,
                )
            } else if multi && interleave_private_edges(&mut cmds, nchunks, st.be.vtcm_bytes()) {
                (
                    st.submit_with_prepare(session, &cmds, crate::BATCH_F_MULTI_FFN, prepare)?,
                    1,
                )
            } else if prepare.is_some() && !self.full_pass {
                (
                    st.submit_with_prepare(session, &cmds, 0, prepare)?,
                    cmds.len().div_ceil(BATCH_MAX as usize) as u64,
                )
            } else {
                self.submit_prepared(&mut st, session, &cmds)?
            }
        };
        self.record_gemm_stats(ioctls, &s);
        Ok(NpuOut {
            ptr: out.ptr as *const u16,
            lay: out_lay,
        })
    }

    /// Execute Wave 10 Hexagon v73 HMX FlashAttention-2 (`OXN_OP_ATTN = 19`) on `session`.
    pub fn run_attn(&self, session: usize, params: &AttnParams) -> Result<GemmStats, String> {
        if self.packing_failed {
            return Err("npu: discard context after packing failure".into());
        }
        let s = {
            let mut st = self
                .backend
                .lock()
                .map_err(|_| "npu: backend mutex poisoned")?;
            st.ensure_hold_session(session)?;
            st.be.attn(session, params)?
        };
        self.record_gemm_stats(1, &s);
        Ok(s)
    }

    /// Execute Wave 10 `OXN_OP_ATTN(OUT_HMX_TILES) -> out_proj` in a **single `OXN_OP_BATCH`
    /// FastRPC ioctl** with zero intermediate DRAM writeback and zero host tile repack!
    ///
    /// `params` must have [`AttnFlags::OUT_HMX_TILES`] set and write into `mid_act` (typically
    /// placed inside `sess.out` past the `out_proj` output region so `act[0]`/`act[1]` stay free),
    /// immediately followed by `out_proj` reading `mid_act` and writing into `sess.out[0..]`.
    pub fn run_attn_and_linear(
        &self,
        params: &AttnParams,
        out_proj: &NpuLinear,
        mid_act: &NpuAct,
    ) -> Result<NpuOut, String> {
        if self.packing_failed {
            return Err("npu: discard context after packing failure".into());
        }
        let session = out_proj.session;
        if mid_act.session != session {
            return Err("npu: chained attn -> out_proj session mismatch".into());
        }
        if !params.flags.contains(AttnFlags::OUT_HMX_TILES) {
            return Err("npu: chained attn -> out_proj requires ATTN_F_OUT_HMX_TILES".into());
        }
        if params.o_slot != mid_act.slot || params.o_off != mid_act.buf_off {
            return Err("npu: chained attn output slot/off must match mid_act".into());
        }
        let att_w = (params.hq as usize).saturating_mul(params.head_dim as usize);
        if out_proj.k != out_proj.kc || out_proj.k != att_w {
            return Err(format!(
                "npu: chained attn -> out_proj requires single-chunk K == Hq*D (out_proj={}x{}/{}, Hq*D={})",
                out_proj.o, out_proj.k, out_proj.kc, att_w
            ));
        }
        let t_pad = (params.nq as usize).div_ceil(32) * 32;
        if mid_act.lay.t_pad != t_pad
            || mid_act.lay.k != out_proj.k
            || mid_act.lay.kc != out_proj.kc
        {
            return Err(format!(
                "npu: chained attn mid_act ({}x{}/{}) must match out_proj ({}x{}/{})",
                mid_act.lay.t_pad, mid_act.lay.k, mid_act.lay.kc, t_pad, out_proj.k, out_proj.kc
            ));
        }
        let out = self.sess[session].out;
        let out_lay = OutLayout {
            t_pad,
            o: out_proj.o,
            nchunks: 1,
            ycol: true,
        };
        if out_lay.bytes() > out.len {
            return Err(format!(
                "npu: chained attn out_proj output ({} MiB) does not fit the {} MiB buffer",
                out_lay.bytes() >> 20,
                out.len >> 20
            ));
        }
        if mid_act.slot == out.slot {
            let m0 = mid_act.buf_off as usize;
            let m1 = m0 + mid_act.lay.bytes();
            if m0 < out_lay.bytes() && 0 < m1 {
                return Err("npu: chained attn mid_act overlaps session output buffer".into());
            }
        }
        let (s, ioctls) = {
            let mut st = self
                .backend
                .lock()
                .map_err(|_| "npu: backend mutex poisoned")?;
            if !st.be.supports_attn() || !st.be.supports_batch() {
                return Err("npu: backend lacks CAP_ATTN or CAP_BATCH".into());
            }
            let vtcm = st.be.vtcm_bytes() as usize;
            let mut cmds = Vec::with_capacity(1 + out_proj.blobs.len());
            cmds.push(BatchCmd::try_attn(params)?);
            Self::push_linear_cmds(out_proj, mid_act, out.slot, 0, &out_lay, vtcm, &mut cmds);
            self.submit_prepared(&mut st, session, &cmds)?
        };
        self.record_gemm_stats(ioctls, &s);
        Ok(NpuOut {
            ptr: out.ptr as *const u16,
            lay: out_lay,
        })
    }

    /// Execute `HC_CHAIN` (`OXN_HC_F_OUT_ACT`, optionally `OXN_HC_F_PRE_GATED`) writing into
    /// `mid_act`, immediately followed by `consumer` reading `mid_act` and writing into the
    /// session's output buffer — all inside a **single `OXN_OP_BATCH` FastRPC ioctl** with zero
    /// CPU unpack/repack between `hc_chain` and `consumer`.
    /// Returns `(mid_out, consumer_out)`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_hc_chain_and_linear(
        &self,
        down: &NpuLinear,
        up: &NpuLinear,
        x: &NpuAct,
        scale: f32,
        pre_gated: bool,
        consumer: &NpuLinear,
        mid_act: &NpuAct,
    ) -> Result<(NpuOut, NpuOut), String> {
        let session = down.session;
        if consumer.session != session || mid_act.session != session {
            return Err("npu: batched hc_chain -> linear session mismatch".into());
        }
        let out_o = if pre_gated { up.o / 4 } else { up.o };
        if mid_act.lay.t_pad != x.lay.t_pad
            || mid_act.lay.k != out_o
            || mid_act.lay.kc != out_o
            || consumer.k != out_o
            || consumer.kc != out_o
        {
            return Err(format!(
                "npu: batched hc_chain -> linear incompatible shapes (out_o={out_o}, mid={}x{}/{}, consumer={}x{}/{})",
                mid_act.lay.t_pad,
                mid_act.lay.k,
                mid_act.lay.kc,
                consumer.o,
                consumer.k,
                consumer.kc
            ));
        }
        let flags = crate::HC_F_OUT_ACT | if pre_gated { crate::HC_F_PRE_GATED } else { 0 };
        let (hc_args, mid_lay) = self.build_hc_chain_args(
            down,
            up,
            x,
            scale,
            flags,
            mid_act.slot,
            mid_act.buf_off,
            mid_act.buf_off as usize + mid_act.lay.bytes(),
        )?;
        let out = self.sess[session].out;
        let out_lay = OutLayout {
            t_pad: mid_act.lay.t_pad,
            o: consumer.o,
            nchunks: 1,
            ycol: true,
        };
        if out_lay.bytes() > out.len {
            return Err(format!(
                "npu: batched consumer output of {} MiB does not fit the {} MiB buffer",
                out_lay.bytes() >> 20,
                out.len >> 20
            ));
        }
        if mid_act.slot == out.slot {
            let m0 = mid_act.buf_off as usize;
            let m1 = m0 + mid_act.lay.bytes();
            if m0 < out_lay.bytes() && 0 < m1 {
                return Err("npu: batched mid_act overlaps session output buffer".into());
            }
        }
        let (s, ioctls) = {
            let mut st = self
                .backend
                .lock()
                .map_err(|_| "npu: backend mutex poisoned")?;
            let vtcm = st.be.vtcm_bytes() as usize;
            let mut cmds = Vec::with_capacity(1 + consumer.blobs.len());
            cmds.push(BatchCmd::hc_chain(&hc_args));
            Self::push_linear_cmds(consumer, mid_act, out.slot, 0, &out_lay, vtcm, &mut cmds);
            self.submit_prepared(&mut st, session, &cmds)?
        };
        self.record_gemm_stats(ioctls, &s);
        Ok((
            NpuOut {
                ptr: mid_act.as_mut_ptr() as *const u16,
                lay: mid_lay,
            },
            NpuOut {
                ptr: out.ptr as *const u16,
                lay: out_lay,
            },
        ))
    }

    /// Execute `HC_CHAIN` (`OXN_HC_F_OUT_ACT`, optionally `OXN_HC_F_PRE_GATED`) writing into
    /// `mid_act`, immediately followed by two same-input consumers `c1` and `c2` (e.g. Qwen4 QSA
    /// `attn_kv_index_qk` + `wq`) packed at disjoint offsets in the session output buffer — all
    /// inside a **single `OXN_OP_BATCH` FastRPC ioctl** with zero CPU repack.
    #[allow(clippy::too_many_arguments)]
    pub fn run_hc_chain_and_two_linears(
        &self,
        down: &NpuLinear,
        up: &NpuLinear,
        x: &NpuAct,
        scale: f32,
        pre_gated: bool,
        c1: &NpuLinear,
        c2: &NpuLinear,
        mid_act: &NpuAct,
    ) -> Result<(NpuOut, NpuOut, NpuOut), String> {
        let session = down.session;
        if c1.session != session || c2.session != session || mid_act.session != session {
            return Err("npu: batched hc_chain -> 2 linears session mismatch".into());
        }
        let out_o = if pre_gated { up.o / 4 } else { up.o };
        if mid_act.lay.t_pad != x.lay.t_pad
            || mid_act.lay.k != out_o
            || mid_act.lay.kc != out_o
            || c1.k != out_o
            || c1.kc != out_o
            || c2.k != out_o
            || c2.kc != out_o
        {
            return Err("npu: batched hc_chain -> 2 linears incompatible shapes".into());
        }
        let flags = crate::HC_F_OUT_ACT | if pre_gated { crate::HC_F_PRE_GATED } else { 0 };
        let (hc_args, mid_lay) = self.build_hc_chain_args(
            down,
            up,
            x,
            scale,
            flags,
            mid_act.slot,
            mid_act.buf_off,
            mid_act.buf_off as usize + mid_act.lay.bytes(),
        )?;
        let (a, b) = self.run_siblings_inner(c1, c2, mid_act, Some(hc_args))?;
        Ok((
            NpuOut {
                ptr: mid_act.as_mut_ptr(),
                lay: mid_lay,
            },
            a,
            b,
        ))
    }

    /// Same-session QSA projections consuming a previously published HC activation.
    pub fn run_siblings(
        &self,
        c1: &NpuLinear,
        c2: &NpuLinear,
        x: &NpuAct,
    ) -> Result<(NpuOut, NpuOut), String> {
        if self.packing_failed
            || !self.full_pass
            || c1.session != x.session
            || c2.session != x.session
            || x.lay.k != x.lay.kc
            || [c1, c2].iter().any(|c| c.k != x.lay.k || c.kc != x.lay.kc)
        {
            return Err("npu: incompatible resident siblings".into());
        }
        self.run_siblings_inner(c1, c2, x, None)
    }

    fn run_siblings_inner(
        &self,
        c1: &NpuLinear,
        c2: &NpuLinear,
        mid_act: &NpuAct,
        hc: Option<HcChainArgs>,
    ) -> Result<(NpuOut, NpuOut), String> {
        let session = mid_act.session;
        let out = self.out_buf_info(session)?;
        let lay1 = OutLayout {
            t_pad: mid_act.lay.t_pad,
            o: c1.o,
            nchunks: 1,
            ycol: true,
        };
        let off2 = align_up(lay1.bytes());
        let lay2 = OutLayout {
            t_pad: mid_act.lay.t_pad,
            o: c2.o,
            nchunks: 1,
            ycol: true,
        };
        let tot_out = off2
            .checked_add(lay2.bytes())
            .ok_or("npu: batched two-linear output overflow")?;
        if tot_out > out.len {
            return Err(format!(
                "npu: batched 2-linear outputs ({} MiB) do not fit the {} MiB buffer",
                tot_out >> 20,
                out.len >> 20
            ));
        }
        if mid_act.slot == out.slot {
            let m0 = mid_act.buf_off as usize;
            let m1 = m0 + mid_act.lay.bytes();
            if m0 < tot_out && 0 < m1 {
                return Err("npu: batched mid_act overlaps session output buffer".into());
            }
        }
        let (s, ioctls) = {
            let mut st = self
                .backend
                .lock()
                .map_err(|_| "npu: backend mutex poisoned")?;
            let vtcm = st.be.vtcm_bytes() as usize;
            let mut cmds = Vec::with_capacity(1 + c1.blobs.len() + c2.blobs.len());
            if let Some(args) = hc {
                cmds.push(BatchCmd::hc_chain(&args));
            }
            Self::push_linear_cmds(c1, mid_act, out.slot, 0, &lay1, vtcm, &mut cmds);
            Self::push_linear_cmds(
                c2,
                mid_act,
                out.slot,
                u32::try_from(off2).map_err(|_| "npu: sibling output offset overflow")?,
                &lay2,
                vtcm,
                &mut cmds,
            );
            self.submit_prepared(&mut st, session, &cmds)?
        };
        self.record_gemm_stats(ioctls, &s);
        // SAFETY: `off2` is 128-byte aligned and `off2 + lay2.bytes() <= out.len`.
        let ptr2 = unsafe { out.ptr.add(off2) } as *const u16;
        Ok((
            NpuOut {
                ptr: out.ptr as *const u16,
                lay: lay1,
            },
            NpuOut {
                ptr: ptr2,
                lay: lay2,
            },
        ))
    }

    /// Execute `HC_CHAIN` (`OXN_HC_F_OUT_ACT`, optionally `OXN_HC_F_PRE_GATED`) writing into
    /// `mid_act`, immediately followed by `SHEXP_CHAIN` (`OXN_HC_F_SWIGLU`, `mid_act -> sess.out`)
    /// — all inside a **single `OXN_OP_BATCH` FastRPC ioctl** with zero CPU unpack/repack.
    #[allow(clippy::too_many_arguments)]
    pub fn run_hc_chain_and_shexp(
        &self,
        hc_down: &NpuLinear,
        hc_up: &NpuLinear,
        x: &NpuAct,
        scale: f32,
        pre_gated: bool,
        shexp_gate_up: &NpuLinear,
        shexp_down: &NpuLinear,
        mid_act: &NpuAct,
    ) -> Result<(NpuOut, NpuOut), String> {
        let session = hc_down.session;
        if shexp_gate_up.session != session
            || shexp_down.session != session
            || mid_act.session != session
        {
            return Err("npu: batched hc_chain -> shexp_chain session mismatch".into());
        }
        let out_o = if pre_gated { hc_up.o / 4 } else { hc_up.o };
        if mid_act.lay.t_pad != x.lay.t_pad || mid_act.lay.k != out_o || mid_act.lay.kc != out_o {
            return Err("npu: batched hc_chain -> shexp_chain mid_act shape mismatch".into());
        }
        let flags = crate::HC_F_OUT_ACT | if pre_gated { crate::HC_F_PRE_GATED } else { 0 };
        let (hc_args, mid_lay) = self.build_hc_chain_args(
            hc_down,
            hc_up,
            x,
            scale,
            flags,
            mid_act.slot,
            mid_act.buf_off,
            mid_act.buf_off as usize + mid_act.lay.bytes(),
        )?;
        let out = self.sess[session].out;
        let (se_args, se_lay) =
            self.build_shexp_chain_args(shexp_gate_up, shexp_down, mid_act, out.slot, 0, out.len)?;
        if mid_act.slot == out.slot {
            let m0 = mid_act.buf_off as usize;
            let m1 = m0 + mid_act.lay.bytes();
            if m0 < se_lay.bytes() && 0 < m1 {
                return Err("npu: batched mid_act overlaps session output buffer".into());
            }
        }
        let cmds = [BatchCmd::hc_chain(&hc_args), BatchCmd::hc_chain(&se_args)];
        let s = {
            let mut st = self
                .backend
                .lock()
                .map_err(|_| "npu: backend mutex poisoned")?;
            self.submit_prepared(&mut st, session, &cmds)?.0
        };
        self.record_gemm_stats(1, &s);
        Ok((
            NpuOut {
                ptr: mid_act.as_mut_ptr() as *const u16,
                lay: mid_lay,
            },
            NpuOut {
                ptr: out.ptr as *const u16,
                lay: se_lay,
            },
        ))
    }

    /// Allocate an auxiliary shared DMA buffer in `session` (e.g. for fused MoE staging).
    pub fn alloc_aux_buf(&self, session: usize, bytes: usize) -> Result<Buf, String> {
        let mut b = self
            .backend
            .lock()
            .map_err(|_| "npu: backend mutex poisoned")?;
        b.be.alloc(session, bytes)
    }

    /// Allocate (or return the cached) `OXN_OP_BATCH` command-list buffer for `session`,
    /// sharing one FastRPC slot across `NpuCtx::run`, `NpuCtx::run_swiglu_and_down`, and callers.
    pub fn alloc_batch_cmd_buf(&self, session: usize) -> Result<Buf, String> {
        let mut b = self
            .backend
            .lock()
            .map_err(|_| "npu: backend mutex poisoned")?;
        b.batch_cmd_buf(session)
    }

    /// Release the most recently allocated auxiliary buffer in `buf.session` (`slot == nbuf - 1`)
    /// so multi-buffer staging sequences can roll back cleanly without leaking IOVA or slots.
    pub fn free_aux_buf(&self, buf: Buf) -> Result<(), String> {
        let mut b = self
            .backend
            .lock()
            .map_err(|_| "npu: backend mutex poisoned")?;
        if b.batch_cmd
            .get(buf.session as usize)
            .and_then(|slot| *slot)
            .is_some_and(|cmd| cmd.slot == buf.slot)
        {
            return Err("npu: session owns the command buffer".into());
        }
        b.be.free_last(buf)
    }

    /// Allocate an auxiliary shared DMA buffer in `session`, stepping down by halves from
    /// `preferred_bytes` to `min_bytes` if `fastrpc_mmap` rejects larger contiguous VA windows.
    pub fn alloc_aux_buf_adaptive(
        &self,
        session: usize,
        preferred_bytes: usize,
        min_bytes: usize,
    ) -> Result<Buf, String> {
        let mut b = self
            .backend
            .lock()
            .map_err(|_| "npu: backend mutex poisoned")?;
        let min_sz = align_up_page(min_bytes.max(PAGE));
        let mut sz = align_up_page(preferred_bytes.max(min_sz));
        loop {
            match b.be.alloc(session, sz) {
                Ok(buf) => return Ok(buf),
                Err(e) => {
                    if sz <= min_sz {
                        return Err(e);
                    }
                    sz = align_up_page((sz / 2).max(min_sz));
                }
            }
        }
    }

    /// Execute fused routed-MoE FFN (`OXN_OP_MOE_FFN`) on `session`.
    pub fn run_moe_ffn(&self, session: usize, args: &MoeFfnArgs) -> Result<GemmStats, String> {
        let mut b = self
            .backend
            .lock()
            .map_err(|_| "npu: backend mutex poisoned")?;
        b.ensure_hold_session(session)?;
        b.be.moe_ffn(session, args)
    }

    /// Execute a multi-op command list (`OXN_OP_BATCH = 17`) on `session`.
    pub fn run_batch(&self, session: usize, args: &BatchArgs) -> Result<GemmStats, String> {
        let mut b = self
            .backend
            .lock()
            .map_err(|_| "npu: backend mutex poisoned")?;
        b.ensure_hold_session(session)?;
        b.be.batch(session, args)
    }

    pub fn supports_vae_band(&self) -> bool {
        self.backend.lock().is_ok_and(|b| b.be.supports_vae_band())
    }

    /// Use only the existing two activation planes and output plane between
    /// synchronous forwards. No extra mappings or changes to weight ownership.
    pub fn vae_band(
        &mut self,
        dimensions: (usize, usize, bool),
        k: usize,
        kind: VaeBand,
        weights: Option<&[u8]>,
        prepare: impl FnOnce(&mut [u8]) -> Result<(), String>,
        consume: impl FnOnce(&[u8]),
    ) -> Result<(u32, usize), String> {
        let (width, remaining, half) = dimensions;
        let folded = matches!(kind, VaeBand::Folded | VaeBand::Up2xPhase);
        let reduce = matches!(kind, VaeBand::Reduce | VaeBand::Shortcut);
        let n = if reduce { k / 2 } else { k };
        let phases = if folded { 4 } else { 1 };
        let taps = if folded {
            4
        } else if kind == VaeBand::Shortcut {
            1
        } else {
            9
        };
        if !matches!(k, 128 | 256 | 512)
            || width == 0
            || !width.is_multiple_of(64)
            || ((kind.fused() || kind == VaeBand::Up2xPhase) && !half)
            || width
                > (if folded || kind.fused() {
                    131072
                } else {
                    262144
                }) / k
            || (reduce && k == 128)
            || weights.is_some_and(|w| w.len() != phases * (taps * k + 24) * n)
        {
            return Err("invalid VAE band".into());
        }
        let mut b = self
            .backend
            .lock()
            .map_err(|_| "npu: backend mutex poisoned")?;
        let session = b.active_hold_session.unwrap_or(0);
        let a = self.act_buf_info(session, 0)?;
        let w = self.act_buf_info(session, 1)?;
        let y = self.out_buf_info(session)?;
        let rows = kind.rows(width * k);
        let input = kind.input_bytes(width * k, k, half);
        let output = (3 - usize::from(half)) * rows * width * n * phases
            + usize::from(matches!(kind, VaeBand::NormStats | VaeBand::ResAct)) * rows * 8 * k;
        let count = remaining.min(32).min(a.len / input).min(y.len / output);
        if count == 0
            || !b.be.supports_vae_band()
            || a.len < input
            || w.len < phases * (taps * k + 24) * n
            || y.len < output
        {
            return Err("VAE staging unavailable".into());
        }
        b.ensure_hold_session(session)?;
        // SAFETY: the owner is exclusively borrowed between completed forwards.
        // Both owned mappings were checked above and are disjoint from caller storage.
        unsafe {
            prepare(std::slice::from_raw_parts_mut(a.ptr, input * count))?;
            if let Some(weights) = weights {
                std::ptr::copy_nonoverlapping(weights.as_ptr(), w.ptr, weights.len());
            }
        }
        let us = b.be.vae_band(
            session,
            [
                a.slot,
                w.slot,
                y.slot,
                width as u32,
                k as u32
                    | ((kind as u32) << 16)
                    | ((half as u32) << 23)
                    | (((count - 1) as u32) << 24),
            ],
        )?;
        // SAFETY: the synchronous command drained output DMA into the checked plane.
        unsafe {
            consume(std::slice::from_raw_parts(y.ptr, output * count));
        }
        Ok((us, count))
    }

    /// Run between forwards without allocating or replacing any mapped buffers.
    pub fn vae_roof(&mut self) -> Result<[u32; 4], String> {
        let mut b = self
            .backend
            .lock()
            .map_err(|_| "npu: backend mutex poisoned")?;
        let session = b.active_hold_session.unwrap_or(0);
        b.ensure_hold_session(session)?;
        b.be.vae_roof(session)
    }

    /// Opt-in tiled prefill. Use the same slot and offsets as a standalone
    /// W8A8 call. The mapped input remains unnormalized after completion.
    pub fn run_rms_w8a8(
        &mut self,
        session: usize,
        args: &GemmW8a8Args,
        gamma_slot: u32,
        gamma_off: u32,
    ) -> Result<GemmStats, String> {
        let pair = BatchCmd::rms_quant_pair(args, gamma_slot, gamma_off, self.vtcm_bytes()?)
            .ok_or("npu: invalid RMSNorm and W8A8 pair")?;
        self.run_vtcm_ffn(session, &pair)
    }

    /// Execute a 45 TOPS INT8xINT8 HMX GEMM (`OXN_OP_GEMM_W8A8 = 18`) on `session`.
    pub fn run_w8a8(&self, session: usize, args: &GemmW8a8Args) -> Result<GemmStats, String> {
        let mut b = self
            .backend
            .lock()
            .map_err(|_| "npu: backend mutex poisoned")?;
        b.ensure_hold_session(session)?;
        b.be.gemm_w8a8(session, args)
    }

    /// K chunk of a linear with reduction size `k`: the largest multiple of 32 that divides `k` and is at most
    /// `kc_max`; `k` itself when `kc_max` is 0.
    #[expect(clippy::manual_is_multiple_of)]
    fn kc_for(&self, k: usize) -> usize {
        if self.cfg.kc_max == 0 {
            return k;
        }
        let mut kc = (self.cfg.kc_max.min(k) / 32) * 32;
        while kc > 32 && k % kc != 0 {
            kc -= 32;
        }
        kc
    }

    /// The largest blob in bytes (`max_blob_bytes`, or the weight buffer size when it is 0).
    pub fn max_blob_bytes(&self) -> usize {
        if self.cfg.max_blob_bytes == 0 {
            WEIGHT_BYTES
        } else {
            self.cfg.max_blob_bytes
        }
    }

    /// Pack an `o x k` Q8_0 linear `name` (`q8` as in the GGUF; packed row n takes source row `perm[n]`) in the
    /// configured weight format and place it on the backend, whole, on the session with the fewest weight bytes
    /// that still has room under its share of the budget. `Ok(None)` when the shape is not a multiple of 32 or no
    /// session has room; the linear then stays on the CPU (counted in `cpu_linears`). An error when one strip
    /// does not fit `max_blob_bytes`.
    ///
    /// Blobs: one per (K chunk, output part); the parts cover the output tiles in order, each with the largest
    /// whole-tile count whose blob fits `max_blob_bytes`. Each blob is reserved in a weight buffer first, then
    /// packed in place by `pack_threads` workers (strips taken from a shared counter); no temporary copy is made.
    pub fn add_linear(
        &mut self,
        name: &str,
        q8: &[u8],
        o: usize,
        k: usize,
        perm: Option<&[u32]>,
    ) -> Result<Option<NpuLinear>, String> {
        self.add_linear_on_session(name, q8, o, k, perm, None)
    }

    /// Like [`Self::add_linear`], preferring `preferred_session` when placing co-located op pairs
    /// (e.g. `hc_down`+`hc_up` or `ffn_gate_up_shexp`+`ffn_down_shexp`) across multi-session PDs.
    /// Packs as W8A8 INT8×INT8 records when `OXN_W8A8` is enabled, `self.cfg.weights == WFmt::W8`,
    /// dimensions divide `k_blk`, and the backend advertises `CAP_GEMM_W8A8`.
    pub fn add_linear_on_session(
        &mut self,
        name: &str,
        q8: &[u8],
        o: usize,
        k: usize,
        perm: Option<&[u32]>,
        preferred_session: Option<usize>,
    ) -> Result<Option<NpuLinear>, String> {
        self.add_linear_q8_inner(
            name,
            q8,
            o,
            k,
            perm,
            preferred_session,
            Some(wfmt::w8a8_env_config()),
            None,
        )
    }

    /// Like [`Self::add_linear_on_session`], defaulting to safe 3-pass exact 24-bit W8A8
    /// (`two_pass = false`, `FWHT64`, `K_blk = 512`) even when `OXN_W8A8` is unset, while still
    /// honoring the `OXN_W8A8=0|off|false` kill-switch and explicit mode overrides (`2pass`, etc.).
    /// Falls back cleanly to `self.cfg.weights` when dimensions do not divide `k_blk` or the
    /// backend does not advertise `CAP_GEMM_W8A8`.
    pub fn add_linear_w8a8_safe_on_session(
        &mut self,
        name: &str,
        q8: &[u8],
        o: usize,
        k: usize,
        perm: Option<&[u32]>,
        preferred_session: Option<usize>,
    ) -> Result<Option<NpuLinear>, String> {
        self.add_linear_q8_inner(
            name,
            q8,
            o,
            k,
            perm,
            preferred_session,
            Some(wfmt::w8a8_env_config_default_safe()),
            None,
        )
    }

    /// Like [`Self::add_linear_on_session`], but forces the configured `W8`/`Fp16` format without
    /// promoting to `W8A8` (required for `OXN_OP_HC_CHAIN` / `shexp_chain` weights, whose in-VTCM
    /// DSP kernel exclusively consumes `DenseWFmt::W8` records).
    pub fn add_linear_w8_on_session(
        &mut self,
        name: &str,
        q8: &[u8],
        o: usize,
        k: usize,
        perm: Option<&[u32]>,
        preferred_session: Option<usize>,
    ) -> Result<Option<NpuLinear>, String> {
        self.add_linear_q8_inner(name, q8, o, k, perm, preferred_session, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    #[expect(clippy::manual_is_multiple_of)]
    fn add_linear_q8_inner<'a>(
        &mut self,
        name: &str,
        q8: &'a [u8],
        o: usize,
        k: usize,
        perm: Option<&[u32]>,
        preferred_session: Option<usize>,
        w8a8_cfg: Option<wfmt::W8a8Config>,
        queue: Option<&std::sync::mpsc::SyncSender<Q8Job<'a>>>,
    ) -> Result<Option<NpuLinear>, String> {
        if o == 0 || k == 0 || o % 32 != 0 || k % 32 != 0 {
            return self.stay_on_cpu();
        }
        if Some(q8.len()) != o.checked_mul(k / 32).and_then(|n| n.checked_mul(34)) {
            return Err(format!(
                "npu: {name}: Q8_0 length {} for a {o}x{k} linear",
                q8.len()
            ));
        }
        if let Some(p) = perm {
            if p.len() != o {
                return Err(format!("npu: {name}: perm length {} for {o} rows", p.len()));
            }
        }
        if let Some(p) = perm {
            if p.iter().any(|&row| row as usize >= o) {
                return Err(format!("npu: {name}: permutation row out of range"));
            }
        }
        if let Some(w8a8) = w8a8_cfg {
            if w8a8.mode != W8a8Mode::Off
                && self.cfg.weights == WFmt::W8
                && k % w8a8.k_blk as usize == 0
                && self.kc_for(k) % w8a8.k_blk as usize == 0
                && self.supports_w8a8()
            {
                if let Some(sender) = queue.filter(|_| w8a8.k_blk == 512 && w8a8.fwht64) {
                    let fmt = DenseWFmt::W8A8 {
                        k_blk: 512,
                        fwht64: true,
                        two_pass: w8a8.two_pass,
                    };
                    let placed = self.place_linear_fmt(
                        name,
                        o,
                        k,
                        fmt,
                        preferred_session,
                        1,
                        |_, _, _, _, threads, _| Ok(threads - 1),
                    )?;
                    if let Some(lin) = &placed {
                        queue_records(sender, lin, q8, k, perm, None)?;
                    }
                    return Ok(placed);
                }
                let rows = Q8LinearRows { q8, o, k, perm };
                return self.add_linear_w8a8_rows_on_session(
                    name,
                    &rows,
                    w8a8.k_blk,
                    w8a8.fwht64,
                    w8a8.two_pass,
                    preferred_session,
                );
            }
        }
        let fmt = self.cfg.weights;
        self.place_linear_fmt(
            name,
            o,
            k,
            DenseWFmt::from(fmt),
            preferred_session,
            1,
            |dst, kc, c, ot0, threads, cpus| {
                pack_blob(dst, fmt, q8, o, k, kc, perm, c, ot0, threads, cpus)
            },
        )
    }

    /// Place mixed-format logical rows as fp16 or w8 tiles (quantizing each 32-element K-block
    /// to symmetric int8 + fp16 scale when `self.cfg.weights == WFmt::W8`, or as W8A8 INT8xINT8
    /// records when `OXN_W8A8` is enabled and the backend advertises `CAP_GEMM_W8A8`). Unsupported
    /// shapes remain on the CPU. A read/conversion failure is an error, never a placed tensor.
    /// On error callers must discard this context (reserved buffers remain owned).
    pub fn add_linear_rows(
        &mut self,
        name: &str,
        rows: &dyn WeightRows,
    ) -> Result<Option<NpuLinear>, String> {
        self.add_linear_rows_on_session(name, rows, None)
    }

    /// Like [`Self::add_linear_rows`], preferring `preferred_session` when placing co-located pairs.
    pub fn add_linear_rows_on_session(
        &mut self,
        name: &str,
        rows: &dyn WeightRows,
        preferred_session: Option<usize>,
    ) -> Result<Option<NpuLinear>, String> {
        self.add_linear_rows_inner(
            name,
            rows,
            preferred_session,
            Some(wfmt::w8a8_env_config()),
            1,
        )
    }

    /// Like [`Self::add_linear_rows_on_session`], defaulting to safe 3-pass exact 24-bit W8A8
    /// (`two_pass = false`, `FWHT64`, `K_blk = 512`) even when `OXN_W8A8` is unset, while still
    /// honoring the `OXN_W8A8=0|off|false` kill-switch and explicit mode overrides (`2pass`, etc.).
    pub fn add_linear_rows_w8a8_safe_on_session(
        &mut self,
        name: &str,
        rows: &dyn WeightRows,
        preferred_session: Option<usize>,
    ) -> Result<Option<NpuLinear>, String> {
        self.add_linear_rows_inner(
            name,
            rows,
            preferred_session,
            Some(wfmt::w8a8_env_config_default_safe()),
            1,
        )
    }

    /// Like [`Self::add_linear_rows_on_session`], forcing `self.cfg.weights` (`W8`/`Fp16`) without
    /// `W8A8` promotion (for `OXN_OP_HC_CHAIN` / `shexp_chain` weights).
    pub fn add_linear_rows_w8_on_session(
        &mut self,
        name: &str,
        rows: &dyn WeightRows,
        preferred_session: Option<usize>,
    ) -> Result<Option<NpuLinear>, String> {
        self.add_linear_rows_inner(name, rows, preferred_session, None, 1)
    }

    /// Like [`Self::add_linear_rows_w8_on_session`], aligning multi-slab output splits to
    /// multiples of `part_align_nt` 32-row output tiles when possible (for `OXN_GF_SWIGLU`).
    pub fn add_linear_rows_w8_on_session_aligned(
        &mut self,
        name: &str,
        rows: &dyn WeightRows,
        preferred_session: Option<usize>,
        part_align_nt: usize,
    ) -> Result<Option<NpuLinear>, String> {
        self.add_linear_rows_inner(name, rows, preferred_session, None, part_align_nt)
    }

    #[expect(clippy::manual_is_multiple_of)]
    fn add_linear_rows_inner(
        &mut self,
        name: &str,
        rows: &dyn WeightRows,
        preferred_session: Option<usize>,
        w8a8_cfg: Option<wfmt::W8a8Config>,
        part_align_nt: usize,
    ) -> Result<Option<NpuLinear>, String> {
        let (o, k) = rows.shape();
        if o == 0 || k == 0 || o % 32 != 0 || k % 32 != 0 {
            return self.stay_on_cpu();
        }
        if let Some(w8a8) = w8a8_cfg {
            if w8a8.mode != W8a8Mode::Off
                && self.cfg.weights == WFmt::W8
                && k % w8a8.k_blk as usize == 0
                && self.kc_for(k) % w8a8.k_blk as usize == 0
                && self.supports_w8a8()
            {
                return self.add_linear_w8a8_rows_on_session(
                    name,
                    rows,
                    w8a8.k_blk,
                    w8a8.fwht64,
                    w8a8.two_pass,
                    preferred_session,
                );
            }
        }
        let fmt = self.cfg.weights;
        self.place_linear_fmt(
            name,
            o,
            k,
            DenseWFmt::from(fmt),
            preferred_session,
            part_align_nt,
            |dst, kc, c, ot0, threads, cpus| {
                pack_rows_blob(dst, fmt, rows, k, kc, c, ot0, threads, cpus)
            },
        )
    }

    /// Place pre-packed native 4/5/6-bit dense weights (`Q4K`/`Q5K`/`Q6K`/`LUT4`) directly for
    /// `OXN_OP_GEMM` (requires `o % 32 == 0`, `k % 256 == 0`, and `CAP_GEMM_NATIVE_QUANT`).
    pub fn add_linear_native_quant(
        &mut self,
        name: &str,
        packed: &[u8],
        o: usize,
        k: usize,
        fmt: DenseWFmt,
    ) -> Result<Option<NpuLinear>, String> {
        self.add_linear_native_quant_on_session(name, packed, o, k, fmt, None)
    }

    /// Like [`Self::add_linear_native_quant`], preferring `preferred_session`.
    pub fn add_linear_native_quant_on_session(
        &mut self,
        name: &str,
        packed: &[u8],
        o: usize,
        k: usize,
        fmt: DenseWFmt,
        preferred_session: Option<usize>,
    ) -> Result<Option<NpuLinear>, String> {
        self.add_linear_native_quant_on_session_aligned(
            name,
            packed,
            o,
            k,
            fmt,
            preferred_session,
            1,
        )
    }

    /// Like [`Self::add_linear_native_quant_on_session`], aligning multi-slab output splits to
    /// multiples of `part_align_nt` 32-row output tiles when possible (for `OXN_GF_SWIGLU`).
    #[allow(clippy::too_many_arguments)]
    #[expect(clippy::manual_is_multiple_of)]
    pub fn add_linear_native_quant_on_session_aligned(
        &mut self,
        name: &str,
        packed: &[u8],
        o: usize,
        k: usize,
        fmt: DenseWFmt,
        preferred_session: Option<usize>,
        part_align_nt: usize,
    ) -> Result<Option<NpuLinear>, String> {
        if !fmt.is_native_quant() {
            return Err(format!("npu: {name}: {fmt:?} is not a native quant format"));
        }
        if o == 0 || k == 0 || o % 32 != 0 || k % 256 != 0 || !self.supports_gemm_native_quant() {
            return self.stay_on_cpu();
        }
        let full_strip = fmt.strip_bytes(k);
        let expected = (o / 32) * full_strip;
        if packed.len() != expected {
            return Err(format!(
                "npu: {name}: native {:?} length {} != expected {}",
                fmt,
                packed.len(),
                expected
            ));
        }
        let kc = self.kc_for(k);
        if kc % 256 != 0 {
            return self.stay_on_cpu();
        }
        let (groups_per_strip, blk_bytes) = match fmt {
            DenseWFmt::Q4K => (4usize, 1152usize),
            DenseWFmt::Q5K => (4usize, 1408usize),
            DenseWFmt::Q6K => (4usize, 1680usize),
            DenseWFmt::Lut4Iq4Xs | DenseWFmt::Lut4Iq3S | DenseWFmt::Lut4Iq3Xxs => {
                (8usize, 560usize)
            }
            _ => unreachable!(),
        };
        let nb_total = k / 256;
        self.place_linear_fmt(
            name,
            o,
            k,
            fmt,
            preferred_session,
            part_align_nt,
            |dst, kc, chunk, ot0, _threads, _cpus| {
                let dst_strip = fmt.strip_bytes(kc);
                let nt = dst.len() / dst_strip;
                if kc == k {
                    let src_off = ot0 * full_strip;
                    dst.copy_from_slice(&packed[src_off..src_off + nt * full_strip]);
                } else {
                    let nb_c = kc / 256;
                    let kb0 = chunk * nb_c;
                    for i in 0..nt {
                        let s_strip = &packed[(ot0 + i) * full_strip..(ot0 + i + 1) * full_strip];
                        let d_strip = &mut dst[i * dst_strip..(i + 1) * dst_strip];
                        for g in 0..groups_per_strip {
                            let s_off = (g * nb_total + kb0) * blk_bytes;
                            let d_off = g * nb_c * blk_bytes;
                            d_strip[d_off..d_off + nb_c * blk_bytes]
                                .copy_from_slice(&s_strip[s_off..s_off + nb_c * blk_bytes]);
                        }
                    }
                }
                Ok(1)
            },
        )
    }

    /// Place logical rows packed into 45 TOPS INT8xINT8 HMX W8A8 records (`OXN_OP_GEMM_W8A8`).
    pub fn add_linear_w8a8_rows(
        &mut self,
        name: &str,
        rows: &dyn WeightRows,
        k_blk: u32,
        fwht64: bool,
        two_pass: bool,
    ) -> Result<Option<NpuLinear>, String> {
        self.add_linear_w8a8_rows_on_session(name, rows, k_blk, fwht64, two_pass, None)
    }

    /// Like [`Self::add_linear_w8a8_rows`], preferring `preferred_session`.
    pub fn add_linear_w8a8_rows_on_session(
        &mut self,
        name: &str,
        rows: &dyn WeightRows,
        k_blk: u32,
        fwht64: bool,
        two_pass: bool,
        preferred_session: Option<usize>,
    ) -> Result<Option<NpuLinear>, String> {
        self.add_linear_w8a8_rows_on_session_aligned(
            name,
            rows,
            k_blk,
            fwht64,
            two_pass,
            preferred_session,
            1,
        )
    }

    /// Like [`Self::add_linear_w8a8_rows_on_session`], aligning multi-slab output splits to
    /// `part_align_nt` 32-row tiles (used by Wave 11B `OXN_W8A8_F_SWIGLU` interleaved `gate+up`).
    #[allow(clippy::too_many_arguments)]
    #[expect(clippy::manual_is_multiple_of)]
    pub fn add_linear_w8a8_rows_on_session_aligned(
        &mut self,
        name: &str,
        rows: &dyn WeightRows,
        k_blk: u32,
        fwht64: bool,
        two_pass: bool,
        preferred_session: Option<usize>,
        part_align_nt: usize,
    ) -> Result<Option<NpuLinear>, String> {
        let (o, k) = rows.shape();
        if o == 0
            || k == 0
            || o % 32 != 0
            || k_blk == 0
            || k_blk % 64 != 0
            || k_blk > crate::W8A8_MAX_K_BLK
            || k % k_blk as usize != 0
            || !self.supports_w8a8()
        {
            return self.stay_on_cpu();
        }
        let kc = self.kc_for(k);
        if kc % k_blk as usize != 0 {
            return self.stay_on_cpu();
        }
        let fmt = DenseWFmt::W8A8 {
            k_blk,
            fwht64,
            two_pass,
        };
        self.place_linear_fmt(
            name,
            o,
            k,
            fmt,
            preferred_session,
            part_align_nt.max(1),
            |dst, kc, chunk, ot0, threads, cpus| {
                pack_w8a8_rows_blob(
                    dst,
                    rows,
                    k,
                    kc,
                    k_blk as usize,
                    false,
                    fwht64,
                    chunk,
                    ot0,
                    threads,
                    cpus,
                    None,
                    None,
                )
            },
        )
    }

    /// Pack a single-blob projection into the space reserved for its safe
    /// divisor (at most 512). Wider records need less metadata, so retries
    /// reuse the same allocation and cannot invalidate session preflight.
    pub fn add_certified_w8a8(
        &mut self,
        name: &str,
        rows: &dyn WeightRows,
        max_blk: u32,
        fwht64: bool,
        two_pass: bool,
        session: usize,
    ) -> Result<Option<NpuLinear>, String> {
        self.add_certified_w8a8_inner(name, rows, max_blk, fwht64, two_pass, session, false)
    }

    /// Like [`Self::add_certified_w8a8`], validating VTCM headroom and tile alignment
    /// for interleaved `[g_j, u_j]` `OXN_W8A8_F_SWIGLU` projections (`O % 64 == 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn add_certified_w8a8_swiglu(
        &mut self,
        name: &str,
        rows: &dyn WeightRows,
        max_blk: u32,
        fwht64: bool,
        two_pass: bool,
        session: usize,
    ) -> Result<Option<NpuLinear>, String> {
        self.add_certified_w8a8_inner(name, rows, max_blk, fwht64, two_pass, session, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn add_certified_w8a8_inner(
        &mut self,
        name: &str,
        rows: &dyn WeightRows,
        max_blk: u32,
        fwht64: bool,
        two_pass: bool,
        session: usize,
        swiglu: bool,
    ) -> Result<Option<NpuLinear>, String> {
        let (o, k) = rows.shape();
        if !(32..=65536).contains(&o)
            || !o.is_multiple_of(32)
            || (swiglu && !o.is_multiple_of(64))
            || !(64..=65536).contains(&k)
            || !k.is_multiple_of(64)
            || self.kc_for(k) != k
            || !self.supports_w8a8()
            || (swiglu && !self.supports_w8a8_swiglu())
        {
            return self.stay_on_cpu();
        }
        let fallback = (1..=8)
            .rev()
            .map(|i| i * 64)
            .find(|&b| k.is_multiple_of(b))
            .unwrap() as u32;
        let fmt = |k_blk| DenseWFmt::W8A8 {
            k_blk,
            fwht64,
            two_pass: two_pass && fwht64,
        };
        let reserved = fmt(fallback);
        if max_blk < fallback || reserved.strip_bytes(k) > self.max_blob_bytes() / (o / 32) {
            return self.stay_on_cpu();
        }
        let vtcm = self.backend.lock().expect("npu backend").be.vtcm_bytes() as usize;
        let mut flags = dense_readout(reserved).unwrap().1;
        if swiglu {
            flags = (flags & !crate::W8A8_F_YCOL) | crate::W8A8_F_SWIGLU;
        }
        let fits = |b| crate::w8a8_vtcm_min(k as u32, b, flags) <= vtcm;
        if !fits(fallback) {
            return self.stay_on_cpu();
        }
        let mut selected = reserved;
        let mut shift = None;
        let mut placed = self.place_linear_fmt(
            name,
            o,
            k,
            reserved,
            Some(session),
            if swiglu { 2 } else { 1 },
            |dst, kc, chunk, ot0, threads, cpus| {
                for b in [1536, 1024, 768, fallback] {
                    if b > max_blk || !k.is_multiple_of(b as usize) || !fits(b) {
                        continue;
                    }
                    let len = fmt(b).strip_bytes(k) * (o / 32);
                    let max_l1 = AtomicUsize::new(0);
                    let workers = pack_w8a8_rows_blob(
                        &mut dst[..len],
                        rows,
                        k,
                        kc,
                        b as usize,
                        false,
                        fwht64,
                        chunk,
                        ot0,
                        threads,
                        cpus,
                        Some(&max_l1),
                        None,
                    )?;
                    // For every activation in [-127,127], |dot| <= 127 * sum |qw|.
                    // Signed 24 bits are always enough at <=512. For two passes
                    // require the SAME worst case to fit after arithmetic shift.
                    let bound = 127 * max_l1.into_inner();
                    if bound >= 1 << 23 {
                        continue;
                    }
                    if two_pass && fwht64 {
                        shift =
                            (crate::w8a8_auto_shift(b)..=8).find(|s| bound < (1usize << (15 + s)));
                        if shift.is_none() {
                            continue;
                        }
                    }
                    selected = fmt(b);
                    return Ok(workers);
                }
                Err("npu: no certified W8A8 divisor".into())
            },
        )?;
        if let Some(lin) = &mut placed {
            lin.fmt = selected;
            lin.certified_shift = shift;
        }
        Ok(placed)
    }

    fn compute_output_parts(
        ntile_o: usize,
        strip: usize,
        max_blob: usize,
        part_align_nt: usize,
    ) -> Vec<(usize, usize)> {
        let mut nt_max = (max_blob / strip).min(ntile_o);
        if nt_max < ntile_o && part_align_nt > 1 && nt_max >= part_align_nt {
            nt_max = (nt_max / part_align_nt) * part_align_nt;
        }
        (0..ntile_o)
            .step_by(nt_max)
            .map(|ot0| (ot0, nt_max.min(ntile_o - ot0)))
            .collect()
    }

    fn blobs_fit_existing(s: &Session, blob_lens: &[usize]) -> bool {
        if blob_lens.is_empty() {
            return true;
        }
        let mut sim: Vec<usize> = s.weights.iter().map(|w| w.used).collect();
        for &len in blob_lens {
            match s
                .weights
                .iter()
                .enumerate()
                .filter_map(|(wi, w)| {
                    let off = align_up(sim[wi]);
                    w.buf.len.checked_sub(off + len).map(|slack| (slack, wi))
                })
                .min_by_key(|&(slack, wi)| (slack, wi))
                .map(|(_, wi)| wi)
            {
                Some(wi) => sim[wi] = align_up(sim[wi]) + len,
                None => return false,
            }
        }
        true
    }

    /// Exact byte lengths of each weight blob that `place_linear_fmt` will reserve for `(o, k, fmt)`.
    /// Returns `None` if the shape is unsupported (stays on CPU) or overflows.
    #[expect(clippy::manual_is_multiple_of)]
    pub fn linear_blob_lens(
        &self,
        o: usize,
        k: usize,
        fmt: DenseWFmt,
        part_align_nt: usize,
    ) -> Option<Vec<usize>> {
        if o == 0 || k == 0 || o % 32 != 0 || k % 32 != 0 {
            return None;
        }
        if fmt.is_native_quant() && (k % 256 != 0 || !self.supports_gemm_native_quant()) {
            return None;
        }
        k.checked_mul(o)?.checked_mul(2)?;
        let kc = self.kc_for(k);
        if fmt.is_native_quant() && kc % 256 != 0 {
            return None;
        }
        if let DenseWFmt::W4A8 { k_blk } = fmt {
            if !matches!(k_blk, 64 | 128) || !self.backend.lock().ok()?.be.supports_gemm_w4a8() {
                return None;
            }
        }
        if let Some((k_blk, _, _)) = dense_readout(fmt) {
            if k_blk == 0
                || k_blk % 64 != 0
                || k_blk > crate::W8A8_MAX_K_BLK
                || k % k_blk as usize != 0
                || kc % k_blk as usize != 0
                || !self.supports_w8a8()
            {
                return None;
            }
        }
        let nchunks = k / kc;
        let strip = fmt.strip_bytes(kc);
        let ntile_o = o / 32;
        nchunks.checked_mul(ntile_o)?.checked_mul(strip)?;
        let max_blob = self.max_blob_bytes();
        if strip > max_blob {
            return None;
        }
        let parts = Self::compute_output_parts(ntile_o, strip, max_blob, part_align_nt);
        let mut lens = Vec::with_capacity(nchunks * parts.len());
        for _ in 0..nchunks {
            for &(_, nt) in &parts {
                lens.push(nt * strip);
            }
        }
        Some(lens)
    }

    /// Atomically select and pre-reserve weight slabs on a single session so EVERY blob in
    /// `blob_lens` fits on that session without cross-session spilling (e.g. guaranteeing
    /// `gate_up.session == down.session` for `OXN_GF_SWIGLU` or whole-block co-location).
    ///
    /// Rolls back newly allocated slabs via [`Backend::free_last`] if a candidate session hits
    /// FastRPC/IOVA capacity mid-group, then tries the next candidate session.
    pub fn reserve_session_for_blobs(
        &mut self,
        preferred_session: Option<usize>,
        blob_lens: &[usize],
    ) -> Result<Option<usize>, String> {
        self.reserve_blobs(preferred_session, blob_lens, None)
    }

    // Single linears can fall back to CPU. Record the simulated best-fit choices
    // so a later, smaller slab cannot change placement when packing begins.
    fn reserve_blobs(
        &mut self,
        preferred_session: Option<usize>,
        blob_lens: &[usize],
        mut placement: Option<&mut Vec<usize>>,
    ) -> Result<Option<usize>, String> {
        if self.packing_failed {
            return Err("npu: discard context after packing failure".into());
        }
        if blob_lens.is_empty() {
            return Ok(preferred_session);
        }
        let total_bytes = blob_lens
            .iter()
            .try_fold(0usize, |acc, &b| acc.checked_add(b))
            .ok_or_else(|| "npu: group blob size overflow".to_string())?;
        let cap = self.cfg.budget_bytes / self.sess.len();
        let mut cand_sessions: Vec<usize> = self
            .sess
            .iter()
            .enumerate()
            // A streaming window owns a separate scratch prefix on each PD.
            .filter(|(i, _)| self.image_session.is_none_or(|s| s == *i))
            .filter(|(_, s)| total_bytes <= cap.saturating_sub(s.weight_bytes))
            .map(|(i, _)| i)
            .collect();
        cand_sessions.sort_by_key(|&i| {
            let s = &self.sess[i];
            let not_pref = usize::from(preferred_session != Some(i));
            let blocked = usize::from(s.alloc_full && !Self::blobs_fit_existing(s, blob_lens));
            let tie = if preferred_session.is_some() {
                i
            } else {
                s.weight_bytes
            };
            (blocked, not_pref, tie)
        });
        if cand_sessions.is_empty() {
            return Ok(None);
        }
        let ns = self.sess.len();
        let mut last_alloc_err: Option<String> = None;
        'session_try: for &session in &cand_sessions {
            let mut be = self.backend.lock().expect("npu backend");
            let s = &mut self.sess[session];
            if let Some(plan) = &mut placement {
                plan.clear();
            }
            let saved_slab = s.weight_slab_bytes;
            let mut sim_used: Vec<(usize, usize)> =
                s.weights.iter().map(|w| (w.used, w.buf.len)).collect();
            let mut newly_allocated = 0usize;
            let mut failed: Option<(String, usize)> = None;
            for &len in blob_lens {
                let fit = sim_used
                    .iter()
                    .enumerate()
                    .filter_map(|(wi, &(u, cap_len))| {
                        let off = align_up(u);
                        cap_len.checked_sub(off + len).map(|slack| (slack, wi))
                    })
                    .min_by_key(|&(slack, wi)| (slack, wi))
                    .map(|(_, wi)| wi);
                if let Some(wi) = fit {
                    if let Some(plan) = &mut placement {
                        plan.push(wi);
                    }
                    sim_used[wi].0 = align_up(sim_used[wi].0) + len;
                    continue;
                }
                if s.alloc_full || s.weights.len() >= self.weight_slot_limit {
                    failed = Some((
                        format!("npu: session {session} weight mappings exhausted"),
                        16 << 20,
                    ));
                    break;
                }
                let min_slab = align_up_page(len)
                    .max(16 << 20)
                    .next_power_of_two()
                    .min(WEIGHT_BYTES);
                let mut slab = s.weight_slab_bytes.max(min_slab);
                let headroom = s.weight_headroom();
                while self.image_slab_cap.is_some() && slab > headroom && slab > min_slab {
                    slab = (slab / 2).max(min_slab);
                }
                if slab > headroom {
                    failed = Some(("session weight window exhausted".into(), min_slab));
                    break;
                }
                let mut retried = false;
                let mut got = None;
                let mut err_msg = String::new();
                loop {
                    match be.be.alloc(session, slab) {
                        Ok(buf) => {
                            // On single-session (`ns == 1`), do not permanently latch slab size
                            // below 64 MiB after a transient single-slab failure.
                            s.weight_slab_bytes = if ns == 1 {
                                slab.max((64 << 20).min(s.weight_slab_bytes))
                            } else {
                                slab
                            };
                            got = Some(buf);
                            break;
                        }
                        Err(e) => {
                            err_msg = e;
                            if self.image_slab_cap.is_some() && (retried || slab <= WEIGHT_BYTES) {
                                break;
                            }
                            retried = true;
                            if slab <= min_slab {
                                break;
                            }
                            slab = (slab / 2).max(min_slab);
                        }
                    }
                }
                match got {
                    Some(buf) => {
                        s.weights.push(WeightBuf { buf, used: 0 });
                        if let Some(plan) = &mut placement {
                            plan.push(sim_used.len());
                        }
                        sim_used.push((len, buf.len));
                        newly_allocated += 1;
                    }
                    None => {
                        failed = Some((err_msg, min_slab));
                        break;
                    }
                }
            }
            if let Some((err_msg, min_slab)) = failed {
                let had_new = newly_allocated > 0;
                while newly_allocated > 0 {
                    newly_allocated -= 1;
                    if let Some(wb) = s.weights.pop() {
                        if be.be.free_last(wb.buf).is_err() {
                            s.weights.push(wb);
                            break;
                        }
                    }
                }
                s.weight_slab_bytes = saved_slab;
                if !had_new && min_slab <= (16 << 20) {
                    s.alloc_full = true;
                }
                last_alloc_err = Some(err_msg);
                continue 'session_try;
            }
            return Ok(Some(session));
        }
        if placement.is_some() {
            return Ok(None);
        }
        Err(last_alloc_err.unwrap_or_else(|| "npu: weight mappings exhausted".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn place_linear_fmt(
        &mut self,
        name: &str,
        o: usize,
        k: usize,
        fmt: DenseWFmt,
        preferred_session: Option<usize>,
        part_align_nt: usize,
        mut pack: impl FnMut(&mut [u8], usize, usize, usize, usize, &[usize]) -> Result<usize, String>,
    ) -> Result<Option<NpuLinear>, String> {
        if self.packing_failed {
            return Err("npu: discard context after packing failure".into());
        }
        k.checked_mul(o)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| format!("npu: {name}: weight shape overflow"))?;
        let kc = self.kc_for(k);
        let nchunks = k / kc;
        let strip = fmt.strip_bytes(kc);
        let ntile_o = o / 32;
        let bytes = nchunks
            .checked_mul(ntile_o)
            .and_then(|n| n.checked_mul(strip))
            .ok_or_else(|| format!("npu: {name}: packed shape overflow"))?;
        let max_blob = self.max_blob_bytes();
        if strip > max_blob {
            return Err(format!(
                "npu: {name}: one {fmt:?} strip of {strip} bytes (kc {kc}) does not fit max_blob_bytes {max_blob}"
            ));
        }
        // output parts: (first output tile, tiles), in order
        let parts = Self::compute_output_parts(ntile_o, strip, max_blob, part_align_nt);
        let mut blob_lens = Vec::with_capacity(nchunks * parts.len());
        for _ in 0..nchunks {
            for &(_, nt) in &parts {
                blob_lens.push(nt * strip);
            }
        }
        let t_pack = Instant::now();
        let mut plan = Vec::with_capacity(blob_lens.len());
        let Some(session) = self.reserve_blobs(preferred_session, &blob_lens, Some(&mut plan))?
        else {
            return self.stay_on_cpu();
        };
        let reserve_s = t_pack.elapsed().as_secs_f64();
        let threads = self.pack_threads();
        self.packing_failed = true;
        let mut workers_used = 0;
        let mut blobs = Vec::with_capacity(plan.len());
        {
            let _backend = self.backend.lock().expect("npu backend");
            let s = &mut self.sess[session];
            for c in 0..nchunks {
                for &(ot0, nt) in &parts {
                    let len = nt * strip;
                    let w = &mut s.weights[plan[blobs.len()]];
                    let off = align_up(w.used);
                    if len > w.buf.len.saturating_sub(off) {
                        return Err("npu: invalid reserved weight range".into());
                    }
                    w.used = off + len;
                    // SAFETY: [off, off + len) lies inside the buffer (checked by the fit test) and is ours. The
                    // slice is the only reference to these bytes while it lives (this loop iteration only), and
                    // nothing else touches the backend buffers: the backend lock is held.
                    let dst = unsafe { std::slice::from_raw_parts_mut(w.buf.ptr.add(off), len) };
                    let packed_workers = pack(dst, kc, c, ot0, threads, &self.pack_cpus)?;
                    workers_used = workers_used.max(packed_workers);
                    blobs.push(NpuBlob {
                        slot: w.buf.slot,
                        off: off as u32,
                        chunk: c as u32,
                        ot0: ot0 as u32,
                        nt: nt as u32,
                        // SAFETY: in bounds of the buffer (as above).
                        ptr: unsafe { w.buf.ptr.add(off) } as *const u8,
                    });
                }
            }
        }
        self.sess[session].weight_bytes += bytes;
        self.packing_failed = false;
        let mut st = self.stats.lock().expect("npu stats");
        st.weights_bytes += bytes;
        st.linears += 1;
        st.w8a8_linears += usize::from(matches!(fmt, DenseWFmt::W8A8 { .. }));
        st.blobs += blobs.len();
        st.parts += parts.len();
        st.pack_s += t_pack.elapsed().as_secs_f64();
        st.reserve_s += reserve_s;
        st.pack_threads = st.pack_threads.max(workers_used);
        if st.linears == 1 && !self.pack_cpus.is_empty() {
            eprintln!(
                "oxi: npu pack: workers {workers_used}, configured CPUs {:?}",
                self.pack_cpus
            );
        }
        Ok(Some(NpuLinear {
            name: name.to_string(),
            o,
            k,
            kc,
            session,
            blobs,
            fmt,
            certified_shift: None,
            weight_outer: false,
        }))
    }

    fn stay_on_cpu(&self) -> Result<Option<NpuLinear>, String> {
        self.stats.lock().expect("npu stats").cpu_linears += 1;
        Ok(None)
    }

    /// Resolve 0 from the explicit pool CPU list, before consulting the inherited caller mask.
    fn pack_threads(&self) -> usize {
        if !self.pack_cpus.is_empty() {
            return if self.cfg.pack_threads == 0 {
                self.pack_cpus.len()
            } else {
                self.cfg.pack_threads.min(self.pack_cpus.len())
            };
        }
        match self.cfg.pack_threads {
            0 => std::thread::available_parallelism().map_or(1, |n| n.get()),
            n => n,
        }
    }

    /// Activation view of `n` tokens x `k` channels in buffer `id` of `session`, with K chunks of `kc`.
    /// The layout's bytes are zeroed first (padding rows stay zero).
    #[expect(clippy::manual_is_multiple_of)]
    pub fn act(
        &self,
        session: usize,
        id: usize,
        n: usize,
        k: usize,
        kc: usize,
    ) -> Result<NpuAct, String> {
        let s = self
            .sess
            .get(session)
            .ok_or_else(|| format!("npu: no session {session}"))?;
        let buf = *s
            .act
            .get(id)
            .ok_or_else(|| format!("npu: no activation buffer {id}"))?;
        if n == 0 || k == 0 || k % 32 != 0 || kc == 0 || kc % 32 != 0 || k % kc != 0 {
            return Err(format!("npu: bad activation shape n {n}, k {k}, kc {kc}"));
        }
        let lay = ActLayout::new(n, k, kc);
        if lay.bytes() > buf.len {
            return Err(format!(
                "npu: {n} tokens x {k} channels need {} MiB of activations, the buffer holds {} MiB",
                lay.bytes() >> 20,
                buf.len >> 20
            ));
        }
        // SAFETY: lay.bytes() <= buf.len, and no run reads this buffer while the caller owns the view.
        unsafe { ptr::write_bytes(buf.ptr, 0, lay.bytes()) };
        Ok(NpuAct {
            ptr: buf.ptr as *mut u16,
            lay,
            buf_off: 0,
            slot: buf.slot,
            session,
        })
    }

    /// Like [`NpuCtx::act`], but only zeroes the trailing partial 32-token tile when `n` is not a
    /// multiple of 32. Callers must overwrite every real row `0..n` across all `k` columns before
    /// calling [`NpuCtx::run`].
    #[expect(clippy::manual_is_multiple_of)]
    pub fn act_zero_pad(
        &self,
        session: usize,
        id: usize,
        n: usize,
        k: usize,
        kc: usize,
    ) -> Result<NpuAct, String> {
        let s = self
            .sess
            .get(session)
            .ok_or_else(|| format!("npu: no session {session}"))?;
        let buf = *s
            .act
            .get(id)
            .ok_or_else(|| format!("npu: no activation buffer {id}"))?;
        if n == 0 || k == 0 || k % 32 != 0 || kc == 0 || kc % 32 != 0 || k % kc != 0 {
            return Err(format!("npu: bad activation shape n {n}, k {k}, kc {kc}"));
        }
        let lay = ActLayout::new(n, k, kc);
        if lay.bytes() > buf.len {
            return Err(format!(
                "npu: {n} tokens x {k} channels need {} MiB of activations, the buffer holds {} MiB",
                lay.bytes() >> 20,
                buf.len >> 20
            ));
        }
        if !n.is_multiple_of(32) {
            let nchunks = k / kc;
            let row_tile_bytes = (kc / 32) * tiles::TILE_BYTES;
            let last_rt = n / 32;
            let chunk_bytes = lay.chunk_bytes();
            for c in 0..nchunks {
                let off = c * chunk_bytes + last_rt * row_tile_bytes;
                // SAFETY: off + row_tile_bytes <= lay.bytes() <= buf.len.
                unsafe { ptr::write_bytes(buf.ptr.add(off), 0, row_tile_bytes) };
            }
        }
        Ok(NpuAct {
            ptr: buf.ptr as *mut u16,
            lay,
            buf_off: 0,
            slot: buf.slot,
            session,
        })
    }

    /// Y = X W^T for `lin`: one backend GEMM per blob on `lin.session` (each writes its output tiles of its K chunk),
    /// partial sums left for `NpuOut::row`. `x` must have been made for the same session.
    pub fn run(&self, lin: &NpuLinear, x: &NpuAct) -> Result<NpuOut, String> {
        self.run_inner(lin, x, None)
    }

    // Only a prepared, infallible host operation may run between submit
    // and wait. No session access or cancellation point in that interval.
    fn run_inner(
        &self,
        lin: &NpuLinear,
        x: &NpuAct,
        mut prepare: Option<&mut dyn FnMut()>,
    ) -> Result<NpuOut, String> {
        if self.packing_failed {
            return Err("npu: discard context after packing failure".into());
        }
        if x.session != lin.session {
            return Err(format!(
                "npu: activation of session {} used by a linear of session {}",
                x.session, lin.session
            ));
        }
        if x.lay.k != lin.k || x.lay.kc != lin.kc {
            return Err(format!(
                "npu: activation k {} kc {} does not match the linear (k {}, kc {})",
                x.lay.k, x.lay.kc, lin.k, lin.kc
            ));
        }
        let out = self.sess[lin.session].out;
        let nchunks = lin.k / lin.kc;
        let lay = OutLayout {
            t_pad: x.lay.t_pad,
            o: lin.o,
            nchunks,
            ycol: true,
        };
        if lay.bytes() > out.len {
            return Err(format!(
                "npu: output of {} MiB does not fit the {} MiB buffer",
                lay.bytes() >> 20,
                out.len >> 20
            ));
        }
        // one row tile of Y is t_pad/32 tiles of 2048 bytes; with column-major tiles, output tile ot0 starts after ot0 such columns
        let col_bytes = (x.lay.t_pad / 32) * tiles::TILE_BYTES;
        let mut calls = 0u64;
        let (mut wall, mut dsp) = (0.0f64, 0u64);
        let (mut pc, mut hmx, mut deq) = (0u64, 0u64, 0u64);
        {
            let mut st = self.backend.lock().expect("npu backend");
            let use_batch = lin.blobs.len() > 1 && st.be.supports_batch();
            let mut batched_done = false;
            if use_batch {
                let vtcm = st.be.vtcm_bytes() as usize;
                let mut cmds = Vec::with_capacity(lin.blobs.len());
                Self::push_linear_cmds(lin, x, out.slot, 0, &lay, vtcm, &mut cmds);
                if st.batch_cmd_buf(lin.session).is_ok() {
                    let (s, count) = self.submit_prepared(&mut st, lin.session, &cmds)?;
                    calls = count;
                    wall = s.wall_s;
                    dsp = s.dsp_us as u64;
                    pc = s.pcycles;
                    hmx = s.hmx_pcycles;
                    deq = s.deq_pcycles;
                    batched_done = true;
                }
            }
            if !batched_done {
                st.ensure_hold_session(lin.session)?;
                match lin.readout() {
                    Some((k_blk, flags, shift_plus_1)) => {
                        for b in &lin.blobs {
                            let c = b.chunk as usize;
                            let a = GemmW8a8Args {
                                x_slot: x.slot,
                                x_off: x.buf_off + (c * x.lay.chunk_bytes()) as u32,
                                w_slot: b.slot,
                                w_off: b.off,
                                y_slot: out.slot,
                                y_off: (c * lay.chunk_bytes() + b.ot0 as usize * col_bytes) as u32,
                                t: x.lay.t_pad as u32,
                                k: lin.kc as u32,
                                o: 32 * b.nt,
                                k_blk,
                                flags,
                                shift_plus_1,
                                vtcm_cap: 0,
                            };
                            let s = if let Some(init) = prepare
                                .take()
                                .filter(|_| lin.blobs.len() == 1 && st.be.stream_ready(lin.session))
                            {
                                st.be.stream_submit_gemm_w8a8(lin.session, &a)?;
                                init();
                                st.be.stream_wait_stats(lin.session)?
                            } else {
                                st.be.gemm_w8a8(lin.session, &a)?
                            };
                            calls += 1;
                            wall += s.wall_s;
                            dsp += s.dsp_us as u64;
                            pc += s.pcycles;
                            hmx += s.hmx_pcycles;
                            deq += s.deq_pcycles;
                        }
                    }
                    None => {
                        let fmt = lin.fmt;
                        let flags = fmt.gemm_flag() | GF_YCOL;
                        for b in &lin.blobs {
                            let c = b.chunk as usize;
                            let a = GemmArgs {
                                x_slot: x.slot,
                                x_off: x.buf_off + (c * x.lay.chunk_bytes()) as u32,
                                w_slot: b.slot,
                                w_off: b.off,
                                y_slot: out.slot,
                                y_off: (c * lay.chunk_bytes() + b.ot0 as usize * col_bytes) as u32,
                                t: x.lay.t_pad as u32,
                                k: lin.kc as u32,
                                o: 32 * b.nt,
                                flags,
                                r: 0,
                                c: pick_c_dense(
                                    st.be.vtcm_bytes() as usize,
                                    x.lay.t_pad,
                                    lin.kc,
                                    32 * b.nt as usize,
                                    fmt,
                                ),
                            };
                            let s = st.be.gemm(lin.session, &a)?;
                            calls += 1;
                            wall += s.wall_s;
                            dsp += s.dsp_us as u64;
                            pc += s.pcycles;
                            hmx += s.hmx_pcycles;
                            deq += s.deq_pcycles;
                        }
                    }
                }
            }
        }
        let mut st = self.stats.lock().expect("npu stats");
        st.calls += calls;
        st.gemm_s += wall;
        st.dsp_us += dsp;
        st.pcycles += pc;
        st.hmx_pcycles += hmx;
        st.deq_cycles += deq;
        Ok(NpuOut {
            ptr: out.ptr as *const u16,
            lay,
        })
    }

    /// Accuracy audit of one delivered token: `x` is the exact f32 input row of the token (length k), `y(n)` the
    /// delivered output n of that token, for every n in `n_list`. For each n the reference is the f64 sum
    /// sum_k x[k] * w(n, k) with the weights read back from the blobs (`wfmt::weight_row`), and the K-chunk partial
    /// sums. Accumulates per linear name; does nothing unless `NpuConfig::audit` is on.
    pub fn audit_rows(
        &self,
        lin: &NpuLinear,
        x: &[f32],
        y: &dyn Fn(usize) -> f32,
        n_list: &[usize],
    ) {
        if !self.cfg.audit || n_list.is_empty() {
            return;
        }
        assert_eq!(x.len(), lin.k, "audit: x length");
        let (fmt, kc) = (self.cfg.weights, lin.kc);
        let nchunks = lin.k / kc;
        let max_x = x.iter().fold(0f64, |m, &v| m.max((v as f64).abs()));
        let mut acc = AuditAcc {
            max_x,
            ..Default::default()
        };
        let mut wrow = vec![0f32; kc];
        for &n in n_list {
            assert!(n < lin.o, "audit: row {n} of {}", lin.o);
            let (mut reference, mut max_part, mut pred) = (0f64, 0f64, 0f64);
            for c in 0..nchunks {
                let t = n / 32;
                let b = lin
                    .blobs
                    .iter()
                    .find(|b| {
                        b.chunk as usize == c
                            && (b.ot0 as usize..(b.ot0 + b.nt) as usize).contains(&t)
                    })
                    .expect("audit: blob of the row");
                // SAFETY: the blob holds output tiles ot0..ot0+nt of chunk c, and t is one of them.
                unsafe { wfmt::weight_row(fmt, b.ptr, kc, b.ot0 as usize, n, &mut wrow) };
                let mut part = 0f64;
                for (kl, &w) in wrow.iter().enumerate() {
                    part += x[c * kc + kl] as f64 * w as f64;
                }
                max_part = max_part.max(part.abs());
                // the accelerator rounds each partial sum to fp16: its error is uniform in +-step/2
                let step = fp16_step(part);
                pred += step * step / 12.0;
                reference += part;
            }
            let yv = y(n) as f64;
            let err = yv - reference;
            acc.samples += 1;
            acc.se += err * err;
            acc.sr += reference * reference;
            acc.pred_err2 += pred;
            acc.max_ref = acc.max_ref.max(reference.abs());
            acc.cancel = acc.cancel.max(max_part / reference.abs().max(1e-6));
            acc.max_abs_err = acc.max_abs_err.max(err.abs());
        }
        let mut st = self.audit.lock().expect("npu audit");
        if !st.acc.contains_key(&lin.name) {
            st.order.push(lin.name.clone());
        }
        st.acc.entry(lin.name.clone()).or_default().merge(&acc);
    }

    /// Whether the accuracy audit is on (`NpuConfig::audit`).
    pub fn audit_on(&self) -> bool {
        self.cfg.audit
    }

    /// The audit lines so far, one per audited linear, in order of first use.
    pub fn audit_report(&self) -> Vec<AuditLine> {
        let st = self.audit.lock().expect("npu audit");
        st.order
            .iter()
            .map(|name| {
                let a = st.acc[name];
                let rel = |num: f64, den: f64| {
                    if den > 0.0 {
                        (num / den).sqrt()
                    } else if num > 0.0 {
                        f64::INFINITY
                    } else {
                        0.0
                    }
                };
                AuditLine {
                    name: name.clone(),
                    samples: a.samples,
                    rel_rmse: rel(a.se, a.sr),
                    pred_rel_rmse_chunks: rel(a.pred_err2, a.sr),
                    max_x: a.max_x,
                    max_ref: a.max_ref,
                    cancel: a.cancel,
                    max_abs_err: a.max_abs_err,
                }
            })
            .collect()
    }

    pub fn stats(&self) -> NpuStats {
        let mut stats = *self.stats.lock().expect("npu stats");
        for session in &self.sess {
            stats.mapped_slots += session.act.len() + 1 + session.weights.len();
            for buffer in &session.act {
                stats.allocated_bytes = stats.allocated_bytes.saturating_add(buffer.len);
            }
            stats.allocated_bytes = stats.allocated_bytes.saturating_add(session.out.len);
            for weight in &session.weights {
                stats.weight_capacity_bytes =
                    stats.weight_capacity_bytes.saturating_add(weight.buf.len);
                stats.allocated_bytes = stats.allocated_bytes.saturating_add(weight.buf.len);
            }
        }
        if let Ok(be) = self.backend.lock() {
            for cmd in be.batch_cmd.iter().flatten() {
                stats.mapped_slots += 1;
                stats.allocated_bytes = stats.allocated_bytes.saturating_add(cmd.len);
            }
        }
        stats
    }

    /// Zero the per-forward counters (not the placement totals, nor `pack_s`).
    pub fn reset_step_stats(&self) {
        let mut st = self.stats.lock().expect("npu stats");
        st.calls = 0;
        st.gemm_s = 0.0;
        st.dsp_us = 0;
        st.pcycles = 0;
        st.hmx_pcycles = 0;
        st.deq_cycles = 0;
        st.unpack_s = 0.0;
        st.nonfinite = 0;
        st.max_abs = 0.0;
        st.npu_rows = 0;
        st.cpu_rows = 0;
        st.split_cpu_s = 0.0;
    }

    /// The token-row split percentage of the configuration (0 = off).
    pub fn cpu_rows_pct(&self) -> u32 {
        self.cfg.cpu_rows_pct
    }

    pub fn add_unpack(&self, secs: f64) {
        self.stats.lock().expect("npu stats").unpack_s += secs;
    }

    /// Row accounting of one accelerator call: `npu_rows` computed on the accelerator, `cpu_rows` on the CPU
    /// in the same call, and the wall time `cpu_s` of that CPU phase.
    pub fn note_rows(&self, npu_rows: u64, cpu_rows: u64, cpu_s: f64) {
        let mut st = self.stats.lock().expect("npu stats");
        st.npu_rows += npu_rows;
        st.cpu_rows += cpu_rows;
        st.split_cpu_s += cpu_s;
    }

    pub fn note_values(&self, nonfinite: u64, max_abs: f32) {
        let mut st = self.stats.lock().expect("npu stats");
        st.nonfinite += nonfinite;
        st.max_abs = st.max_abs.max(max_abs);
    }
}

/// Column tiles per block for one GEMM: the largest C in {4, 2, 1} that needs the fewest weight
/// passes (row blocks). It mirrors `dsp/oxn_gemm.c`'s VTCM budget (all VTCM minus a 4 KiB header;
/// fp16 weights double-buffered, W8 pipelined (`w8_pipe`) with double-buffered staging + fp16
/// `2 * (s_blk + w_blk)`, falling back to single-buffered `s_blk + w_blk` only when double-buffered
/// W8 cannot fit even at C = 1). Wide K (6144, 8192, 9216, 12288) collapses R at C = 4 under
/// `w8_pipe` (e.g. K = 8192 drops R from 9 to 3), and every extra row block streams the whole
/// weight operand again (measured: 3.8 TOPS instead of 10 when the block choice is wrong).
/// 0 = let the kernel decide.
fn pick_c_dense_with_r(
    vtcm: usize,
    t_pad: usize,
    kc: usize,
    o: usize,
    fmt: DenseWFmt,
    q_pipe: bool,
) -> (u32, usize) {
    let (nrt, nkt, not) = (t_pad / 32, kc / 32, o / 32);
    let tk = nkt * 2048;
    let budget = vtcm.saturating_sub(4096);
    if nrt == 0 || budget == 0 {
        return (0, 0);
    }
    let mut best = (usize::MAX, 0u32, 0usize); // (passes, c, r)
    for c in [4usize, 2, 1] {
        let c = c.min(not.max(1));
        let fixed = match fmt {
            DenseWFmt::Fp16 => 2 * c * tk,
            DenseWFmt::W4A8 { .. } | DenseWFmt::W8A8 { .. } => return (0, 0),
            _ => {
                let s_pad = if fmt.is_native_quant() { 128 } else { 0 };
                let s_blk = (c * fmt.strip_bytes(kc) + s_pad).div_ceil(2048) * 2048;
                let w_blk = c * tk;
                if q_pipe {
                    2 * (s_blk + w_blk)
                } else {
                    s_blk + w_blk
                }
            }
        };
        if fixed >= budget {
            continue;
        }
        let r = ((budget - fixed) / (tk + 2 * c * 2048)).min(nrt);
        if r == 0 {
            continue;
        }
        let passes = nrt.div_ceil(r);
        if passes < best.0 {
            best = (passes, c as u32, r);
        }
    }
    (best.1, best.2)
}

fn pick_c_dense(vtcm: usize, t_pad: usize, kc: usize, o: usize, fmt: DenseWFmt) -> u32 {
    let (c, _) = pick_c_dense_with_r(vtcm, t_pad, kc, o, fmt, true);
    if c != 0 || fmt == DenseWFmt::Fp16 || fmt.is_w8a8() {
        return c;
    }
    pick_c_dense_with_r(vtcm, t_pad, kc, o, fmt, false).0
}

#[cfg(test)]
fn pick_c(vtcm: usize, t_pad: usize, kc: usize, o: usize, fmt: crate::wfmt::WFmt) -> u32 {
    pick_c_dense(vtcm, t_pad, kc, o, DenseWFmt::from(fmt))
}

#[inline]
fn align_up(x: usize) -> usize {
    x.div_ceil(ALIGN) * ALIGN
}

#[inline]
fn align_up_page(x: usize) -> usize {
    x.div_ceil(PAGE) * PAGE
}

/// Spacing of fp16 values at `v` (the step of the rounding grid): 2^(e-10) for a normal half with exponent e,
/// 2^-24 in the subnormal range, 0 for 0.
fn fp16_step(v: f64) -> f64 {
    let a = v.abs() as f32;
    if a == 0.0 || !a.is_finite() {
        return 0.0;
    }
    if a < 2f32.powi(-14) {
        return 2f64.powi(-24);
    }
    let e = ((a.to_bits() >> 23) & 0xff) as i32 - 127;
    2f64.powi(e.clamp(-14, 15) - 10)
}

/// One f32 row per worker, reused for all strips. Output strips have disjoint
/// owners. Every worker is joined even after a source error or panic.
#[allow(clippy::too_many_arguments)]
fn pack_rows_blob(
    dst: &mut [u8],
    fmt: WFmt,
    rows: &dyn WeightRows,
    k: usize,
    kc: usize,
    chunk: usize,
    ot0: usize,
    threads: usize,
    cpus: &[usize],
) -> Result<usize, String> {
    let strip = fmt.strip_bytes(kc);
    let strips: Vec<Mutex<&mut [u8]>> = dst.chunks_mut(strip).map(Mutex::new).collect();
    let next = AtomicUsize::new(0);
    let worker = || -> Result<(), String> {
        let mut row = vec![0f32; k];
        let mut q8_strip = if fmt == WFmt::W8 {
            vec![0u8; 32 * (kc / 32) * 34]
        } else {
            Vec::new()
        };
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= strips.len() {
                return Ok(());
            }
            let mut dst = strips[i].lock().map_err(|_| "npu: row strip poisoned")?;
            match fmt {
                WFmt::Fp16 => {
                    for nl in 0..32 {
                        rows.read_row((ot0 + i) * 32 + nl, &mut row)?;
                        for kt in 0..kc / 32 {
                            let src = &row[chunk * kc + kt * 32..chunk * kc + (kt + 1) * 32];
                            if src.iter().any(|x| !x.is_finite() || x.abs() > 65504.0) {
                                return Err("npu: row cannot be represented as finite fp16".into());
                            }
                            let mut half = [0u16; 32];
                            tiles::f32s_to_halfs(src, &mut half);
                            let tile = &mut dst[kt * 2048..(kt + 1) * 2048];
                            for (kl, h) in half.iter().enumerate() {
                                let off = tiles::wt_elem_idx(kl, nl) * 2;
                                tile[off..off + 2].copy_from_slice(&h.to_le_bytes());
                            }
                        }
                    }
                }
                WFmt::W8 => {
                    let nb = kc / 32;
                    for nl in 0..32 {
                        rows.read_row((ot0 + i) * 32 + nl, &mut row)?;
                        let row_q8 = &mut q8_strip[nl * nb * 34..(nl + 1) * nb * 34];
                        for kt in 0..nb {
                            let src = &row[chunk * kc + kt * 32..chunk * kc + (kt + 1) * 32];
                            let mut amax = 0.0f32;
                            for &x in src {
                                if !x.is_finite() {
                                    return Err("npu: row contains non-finite weight".into());
                                }
                                let a = x.abs();
                                if a > amax {
                                    amax = a;
                                }
                            }
                            let d = amax / 127.0;
                            if d > 65504.0 {
                                return Err("npu: row scale overflows fp16".into());
                            }
                            let mut d_h = [0u16; 1];
                            tiles::f32s_to_halfs(&[d], &mut d_h);
                            let d_q = tiles::half_to_f32(d_h[0]);
                            let id = if d_q > 0.0 { 1.0 / d_q } else { 0.0 };
                            let blk = &mut row_q8[kt * 34..(kt + 1) * 34];
                            blk[0..2].copy_from_slice(&d_h[0].to_le_bytes());
                            for (j, &x) in src.iter().enumerate() {
                                let q = (x * id).round().clamp(-127.0, 127.0) as i8;
                                blk[2 + j] = q as u8;
                            }
                        }
                    }
                    wfmt::pack_strip(WFmt::W8, &mut dst, &q8_strip, 32, kc, kc, None, 0, 0);
                }
            }
        }
    };
    let n = threads.clamp(1, strips.len().max(1));
    if n == 1 && cpus.is_empty() {
        worker()?;
        return Ok(1);
    }
    std::thread::scope(|scope| {
        let handles = (0..n)
            .map(|i| {
                let worker = &worker;
                scope.spawn(move || {
                    if !cpus.is_empty() {
                        let cpu = cpus[i % cpus.len()];
                        sched::pin_current_thread(cpu)
                            .map_err(|e| format!("npu pack: pin CPU {cpu}: {e}"))?;
                        #[cfg(target_os = "linux")]
                        if sched::allowed_cpus() != 1 {
                            return Err(format!("npu pack: CPU {cpu} affinity was not applied"));
                        }
                    }
                    worker()
                })
            })
            .collect();
        join_pack_workers(handles)?;
        Ok(n)
    })
}

/// Packs K chunk `chunk` of output tiles `ot0 ..` of an `o x k` linear into `dst`, one blob of
/// `dst.len() / strip` strips, with up to `threads` workers. Workers take strips from a shared counter; strip i
/// is `dst`'s i-th `strip`-byte piece (output tile ot0 + i), behind its own mutex, so each strip has exactly one writer.
#[allow(clippy::too_many_arguments)]
fn pack_blob(
    dst: &mut [u8],
    fmt: WFmt,
    q8: &[u8],
    o: usize,
    k: usize,
    kc: usize,
    perm: Option<&[u32]>,
    chunk: usize,
    ot0: usize,
    threads: usize,
    cpus: &[usize],
) -> Result<usize, String> {
    let strip = fmt.strip_bytes(kc);
    let strips: Vec<Mutex<&mut [u8]>> = dst.chunks_mut(strip).map(Mutex::new).collect();
    let n_strips = strips.len();
    let next = AtomicUsize::new(0);
    let worker = || loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        if i >= n_strips {
            break;
        }
        let mut s = strips[i].lock().expect("npu pack strip");
        wfmt::pack_strip(fmt, &mut s, q8, o, k, kc, perm, chunk, ot0 + i);
    };
    let n = threads.clamp(1, n_strips.max(1));
    if n == 1 && cpus.is_empty() {
        worker();
        Ok(1)
    } else {
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..n)
                .map(|i| {
                    let worker = &worker;
                    s.spawn(move || {
                        if !cpus.is_empty() {
                            let cpu = cpus[i % cpus.len()];
                            sched::pin_current_thread(cpu)
                                .map_err(|e| format!("npu pack: pin CPU {cpu}: {e}"))?;
                            #[cfg(target_os = "linux")]
                            if sched::allowed_cpus() != 1 {
                                return Err(format!(
                                    "npu pack: CPU {cpu} affinity was not applied"
                                ));
                            }
                        }
                        worker();
                        Ok::<(), String>(())
                    })
                })
                .collect();
            join_pack_workers(handles)?;
            Ok(n)
        })
    }
}

/// Shared by single commands and batch publication. Return the K group,
/// format flags and the ABI shift-plus-one (zero selects W8 auto shift).
fn dense_readout(fmt: DenseWFmt) -> Option<(u32, u32, u32)> {
    let mut flags = W8A8_F_YCOL | W8A8_F_X_TILES;
    match fmt {
        DenseWFmt::W4A8 { k_blk } => {
            // 127 * 8 * group fits signed 16 bits after shifting by log2(group/32).
            let shift = if k_blk == 64 { 1 } else { 2 };
            Some((k_blk, flags | crate::W8A8_F_W4 | W8A8_F_2PASS, shift + 1))
        }
        DenseWFmt::W8A8 {
            k_blk,
            fwht64,
            two_pass,
        } => {
            if fwht64 {
                flags |= W8A8_F_FWHT64;
            }
            if two_pass {
                flags |= W8A8_F_2PASS;
            }
            Some((k_blk, flags, 0))
        }
        _ => None,
    }
}

/// A bounded producer/consumer queue. Only the loader may call the backend.
/// Worker lifetimes end before the context can be returned or dropped.
pub struct Q8PackBatch<'ctx, 'a> {
    ctx: &'ctx mut NpuCtx,
    sender: Option<&'ctx std::sync::mpsc::SyncSender<Q8Job<'a>>>,
    prefer_int8: bool,
}
struct Q8LinearRows<'a> {
    q8: &'a [u8],
    o: usize,
    k: usize,
    perm: Option<&'a [u32]>,
}
impl WeightRows for Q8LinearRows<'_> {
    fn shape(&self) -> (usize, usize) {
        (self.o, self.k)
    }
    #[expect(clippy::chunks_exact_to_as_chunks)]
    fn read_row(&self, row: usize, dst: &mut [f32]) -> Result<(), String> {
        let src = self.perm.map_or(row, |p| p[row] as usize);
        let nb = self.k / 32;
        for (i, out) in dst.chunks_exact_mut(32).enumerate() {
            let b = &self.q8[(src * nb + i) * 34..][..34];
            let d = tiles::half_to_f32(u16::from_le_bytes([b[0], b[1]]));
            for (v, &q) in out.iter_mut().zip(&b[2..]) {
                *v = d * (q as i8) as f32;
            }
        }
        Ok(())
    }
}
// A single maximum per matrix. Dropping the last worker reference
// wakes the loader even if a pack worker fails.
struct PackPeak {
    peak: AtomicUsize,
    done: std::sync::mpsc::SyncSender<usize>,
}
impl Drop for PackPeak {
    fn drop(&mut self) {
        let _ = self.done.send(*self.peak.get_mut());
    }
}

fn queue_records<'a>(
    sender: &std::sync::mpsc::SyncSender<Q8Job<'a>>,
    lin: &NpuLinear,
    q8: &'a [u8],
    k: usize,
    perm: Option<&[u32]>,
    report: Option<std::sync::Arc<PackPeak>>,
) -> Result<(), String> {
    let perm = perm.map(std::sync::Arc::<[u32]>::from);
    for &blob in &lin.blobs {
        let count = blob.nt as usize * (lin.kc / 512);
        for start in (0..count).step_by(16) {
            sender
                .send(Q8Job {
                    q8,
                    report: report.clone(),
                    k,
                    kc: lin.kc,
                    perm: perm.clone(),
                    blob,
                    records: start..(start + 16).min(count),
                })
                .map_err(|_| "npu: pack workers stopped")?;
        }
    }
    Ok(())
}
struct Q8Job<'a> {
    report: Option<std::sync::Arc<PackPeak>>,
    q8: &'a [u8],
    k: usize,
    kc: usize,
    perm: Option<std::sync::Arc<[u32]>>,
    blob: NpuBlob,
    records: std::ops::Range<usize>,
}
impl Q8Job<'_> {
    fn pack(self) -> Result<(), String> {
        let Self {
            q8,
            k,
            kc,
            perm,
            blob,
            records,
            report,
        } = self;
        let mut peak = 0;
        let perm = perm.as_deref();
        let nt = blob.nt as usize;
        let bytes = crate::w8a8_kblk_col_bytes(512);
        // SAFETY: only the loader constructs jobs from its own checked,
        // monotonically reserved blob ranges. Each record belongs to one job.
        // Buf addresses are stable through further allocations. The scope
        // joins before backend use for inference or release, including on error.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(
                blob.ptr.cast_mut().add(records.start * bytes),
                records.len() * bytes,
            )
        };
        let mut src = [0f32; 512];
        let mut scratch = [0f32; 512];
        for (index, rec) in records.zip(dst.chunks_exact_mut(bytes)) {
            let kb = blob.chunk as usize * (kc / 512) + index / nt;
            let row0 = (blob.ot0 as usize + index % nt) * tiles::TILE;
            for nl in 0..tiles::TILE {
                let row = perm.map_or(row0 + nl, |p| p[row0 + nl] as usize);
                let offset = (row * (k / 32) + kb * 16) * 34;
                for (out, b) in src
                    .as_chunks_mut::<32>()
                    .0
                    .iter_mut()
                    .zip(q8[offset..offset + 16 * 34].as_chunks::<34>().0)
                {
                    let d = tiles::half_to_f32(u16::from_le_bytes([b[0], b[1]]));
                    if !d.is_finite() {
                        return Err("npu: row contains non-finite weight".into());
                    }
                    for (v, &q) in out.iter_mut().zip(&b[2..]) {
                        *v = d * (q as i8) as f32;
                    }
                }

                if report.is_some() {
                    peak =
                        peak.max(
                            wfmt::pack_w8a8_record_row(rec, nl, &src, 512, true, &mut scratch)
                                as usize,
                        );
                } else {
                    wfmt::pack_w8a8_worker_row(rec, nl, &src, &mut scratch);
                }
            }
        }
        if let Some(report) = report {
            report.peak.fetch_max(peak, Ordering::Relaxed);
        }
        Ok(())
    }
}

// Fix the policy for the process lifetime so packed model and host caches
// cannot silently switch projection arithmetic across warm requests.
pub fn selective_klein_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("OXE_KLEIN_SELECTIVE").as_deref() == Ok("1"))
}

fn selective_klein(name: &str) -> Option<wfmt::W8a8Config> {
    if !(name.starts_with("double_blocks.")
        || name.starts_with("single_blocks.")
        || name.starts_with("proj_out."))
        || !selective_klein_enabled()
    {
        return None;
    }
    let wide = klein_bulk(name);
    Some(wfmt::W8a8Config {
        mode: W8a8Mode::On,
        k_blk: if wide { 512 } else { 256 },
        fwht64: wide,
        two_pass: false,
    })
}

fn klein_bulk(name: &str) -> bool {
    let mut parts = name.splitn(3, '.');
    matches!(
        (
            parts.next(),
            parts.next().and_then(|v| v.parse::<usize>().ok()),
            parts.next()
        ),
        (
            Some("double_blocks"),
            Some(2..=3),
            Some("img_mlp.0.weight" | "img_mlp.2.weight")
        ) | (
            Some("single_blocks"),
            Some(0..=19),
            Some("linear1.weight" | "linear2.weight")
        )
    )
}

#[test]
fn klein_bulk_mask() {
    for i in 0..5 {
        for op in [
            "img_mlp.0",
            "img_mlp.2",
            "txt_attn.qkv",
            "txt_mlp.2",
            "img_attn.proj",
        ] {
            assert_eq!(
                klein_bulk(&format!("double_blocks.{i}.{op}.weight")),
                (2..4).contains(&i) && op.starts_with("img_mlp")
            );
        }
    }
    for i in 0..=20 {
        for op in ["linear1", "linear2"] {
            assert_eq!(
                klein_bulk(&format!("single_blocks.{i}.{op}.weight")),
                i < 20
            );
        }
    }
    assert!(!klein_bulk("proj_out.weight"));
}

fn mixed_image() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("OXE_IMAGE_MIXED").as_deref() == Ok("1"))
}

// Validated Klein 5+20 and Ideogram 34-block graphs only. Unknown names,
// output projections and the first and last two blocks stay narrow.
fn wide_image_projection(key: &str) -> bool {
    let mut parts = key.splitn(3, '.');
    let (Some(stack), Some(index), Some(op)) = (parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    let Ok(i) = index.parse::<usize>() else {
        return false;
    };
    match stack {
        "double_blocks" => {
            (2..5).contains(&i)
                && matches!(
                    op,
                    "img_attn.qkv.weight"
                        | "txt_attn.qkv.weight"
                        | "img_mlp.0.weight"
                        | "txt_mlp.0.weight"
                )
        }
        "single_blocks" => i < 18 && op == "linear1.weight",
        "layers" => {
            (2..32).contains(&i)
                && matches!(
                    op,
                    "attention.qkv.weight"
                        | "feed_forward.w1.weight"
                        | "feed_forward.w3.weight"
                        | "feed_forward.gate_up.weight"
                )
        }
        _ => false,
    }
}

#[test]
fn mixed_image_boundaries() {
    for (key, wide) in [
        ("double_blocks.1.img_attn.qkv.weight", false),
        ("double_blocks.2.txt_mlp.0.weight", true),
        ("double_blocks.4.img_attn.proj.weight", false),
        ("single_blocks.17.linear1.weight", true),
        ("single_blocks.18.linear1.weight", false),
        ("single_blocks.7.linear2.weight", false),
        ("layers.1.attention.qkv.weight", false),
        ("layers.2.attention.qkv.weight", true),
        ("layers.31.feed_forward.gate_up.weight", true),
        ("layers.31.feed_forward.w2.weight", false),
        ("layers.32.feed_forward.w1.weight", false),
        ("proj_out.weight", false),
        ("txt_in.weight", false),
    ] {
        assert_eq!(wide_image_projection(key), wide, "{key}");
    }
}

impl<'a> Q8PackBatch<'_, 'a> {
    pub fn cpu_rows_pct(&self) -> u32 {
        self.ctx.cpu_rows_pct()
    }

    /// Split the interleaved double-block gate/up projection at down's chunk boundaries.
    pub fn offer_klein_gate(
        &mut self,
        name: &str,
        q8: &'a [u8],
        perm: &[u32],
    ) -> Result<Option<NpuLinear>, String> {
        // One K-outer interleaved gate/up blob per down-projection K chunk.
        let previous = self.ctx.cfg.max_blob_bytes;
        let block = if let Some(cfg) = selective_klein(name) {
            cfg.k_blk
        } else if mixed_image() && !wide_image_projection(name) {
            128
        } else {
            512
        };
        self.ctx.cfg.max_blob_bytes = crate::w8a8_weight_bytes(6144, 3072, block);
        let result = self.offer(name, q8, 18432, 3072, Some(perm));
        self.ctx.cfg.max_blob_bytes = previous;
        result
    }

    /// Preserve placement order and CPU fallback. Prefer filling the first
    /// session to keep adjacent projections together on dual-session Klein.
    pub fn offer(
        &mut self,
        name: &str,
        q8: &'a [u8],
        o: usize,
        k: usize,
        perm: Option<&[u32]>,
    ) -> Result<Option<NpuLinear>, String> {
        if !self.prefer_int8 {
            return self.ctx.add_linear(name, q8, o, k, perm);
        }
        if let Some(cfg) = selective_klein(name) {
            let expected = DenseWFmt::W8A8 {
                k_blk: cfg.k_blk,
                fwht64: cfg.fwht64,
                two_pass: false,
            };
            if self.ctx.cfg.weights != WFmt::W8
                || !self.ctx.supports_w8a8()
                || !k.is_multiple_of(cfg.k_blk as usize)
                || !self.ctx.kc_for(k).is_multiple_of(cfg.k_blk as usize)
            {
                return Err(format!("unsupported selective Klein projection {name}"));
            }
            let linear = self.ctx.add_linear_q8_inner(
                name,
                q8,
                o,
                k,
                perm,
                Some(0),
                Some(cfg),
                self.sender,
            )?;
            if linear.as_ref().is_none_or(|l| l.dense_fmt() != expected) {
                return Err(format!("selective Klein placement failed for {name}"));
            }
            return Ok(linear);
        }
        if mixed_image() && !wide_image_projection(name) {
            let mut cfg = wfmt::w8a8_env_config_default_safe();
            cfg.k_blk = 128;
            cfg.fwht64 = false;
            cfg.two_pass = false;
            return self
                .ctx
                .add_linear_q8_inner(name, q8, o, k, perm, Some(0), Some(cfg), None);
        }
        if std::env::var("OXE_KLEIN_CERTIFIED").as_deref() == Ok("1")
            && k.is_multiple_of(512)
            && k != 0
            && o.is_multiple_of(32)
            && o != 0
            && self.ctx.kc_for(k).is_multiple_of(512)
            && self.ctx.supports_w8a8()
            && self.ctx.cfg.weights == WFmt::W8
        {
            if o.checked_mul(k / 32).and_then(|v| v.checked_mul(34)) != Some(q8.len())
                || perm.is_some_and(|p| p.len() != o || p.iter().any(|&i| i as usize >= o))
            {
                return Err("invalid image Q8 matrix".into());
            }
            let rows = Q8LinearRows { q8, o, k, perm };
            let peak = AtomicUsize::new(0);
            let outer = std::env::var("OXE_KLEIN_WEIGHT_OUTER").as_deref() == Ok("1")
                && self.ctx.cpu_rows_pct() == 0
                && k == 3072
                && matches!(o, 9216 | 27648);
            let previous = self.ctx.cfg.max_blob_bytes;
            if outer {
                self.ctx.cfg.max_blob_bytes = self
                    .ctx
                    .max_blob_bytes()
                    .min(crate::w8a8_weight_bytes(9216, 3072, 512));
            }
            let placed = self.ctx.place_linear_fmt(
                name,
                o,
                k,
                DenseWFmt::W8A8 {
                    k_blk: 512,
                    fwht64: true,
                    two_pass: false,
                },
                Some(0),
                1,
                |dst, kc, chunk, ot, threads, cpus| {
                    if self.sender.is_some() {
                        return Ok(threads - 1);
                    }
                    pack_w8a8_rows_blob(
                        dst,
                        &rows,
                        k,
                        kc,
                        512,
                        false,
                        true,
                        chunk,
                        ot,
                        threads,
                        cpus,
                        Some(&peak),
                        None,
                    )
                },
            );
            self.ctx.cfg.max_blob_bytes = previous;
            let mut placed = placed?;
            if let Some(lin) = &mut placed {
                lin.weight_outer = outer;
                if let Some(sender) = self.sender {
                    // Closing the last job sender joins this matrix before certification.
                    let (done, rx) = std::sync::mpsc::sync_channel(1);
                    queue_records(
                        sender,
                        lin,
                        q8,
                        k,
                        perm,
                        Some(std::sync::Arc::new(PackPeak { peak, done })),
                    )?;
                    lin.certify_image(rx.recv().map_err(|_| "pack workers stopped")?);
                } else {
                    lin.certify_image(peak.into_inner());
                }
            }
            return Ok(placed);
        }
        let mut cfg = wfmt::w8a8_env_config_default_safe();
        // A process-wide setting cannot bypass image certification.
        cfg.two_pass = false;
        self.ctx
            .add_linear_q8_inner(name, q8, o, k, perm, Some(0), Some(cfg), self.sender)
    }

    /// Reserve on the caller and pack on the other image CPUs. Returning
    /// either the model or an error always drains the workers first.
    pub fn load<T>(
        mut context: Option<NpuCtx>,
        prefer_int8: bool,
        load: impl FnOnce(&mut Option<Q8PackBatch<'_, 'a>>) -> Result<T, String>,
    ) -> Result<(Option<NpuCtx>, T), String> {
        let Some(ctx) = context.as_mut() else {
            return Ok((None, load(&mut None)?));
        };
        let n = ctx.pack_threads().min(ctx.pack_cpus.len());
        if !prefer_int8 || n < 2 {
            let value = load(&mut Some(Q8PackBatch {
                ctx,
                sender: None,
                prefer_int8,
            }))?;
            return Ok((context, value));
        }
        let before = ctx.stats().pack_s;
        let start = Instant::now();
        let mut last = start;
        let value = std::thread::scope(|scope| -> Result<T, String> {
            // About three 128 MiB slabs of work, only descriptors in the queue.
            // A shorter queue drains before the next rpcmem allocation completes.
            let (tx, rx) = std::sync::mpsc::sync_channel::<Q8Job<'a>>(1536);
            let rx = std::sync::Arc::new(Mutex::new(rx));
            let mut workers = Vec::new();
            for &cpu in &ctx.pack_cpus[1..n] {
                let rx = rx.clone();
                workers.push(scope.spawn(move || -> Result<Instant, String> {
                    sched::pin_current_thread(cpu)
                        .map_err(|e| format!("npu pack: pin CPU {cpu}: {e}"))?;
                    #[cfg(target_os = "linux")]
                    if sched::allowed_cpus() != 1 {
                        return Err(format!("npu pack: CPU {cpu} affinity was not applied"));
                    }
                    let mut end = start;
                    loop {
                        let job = rx.lock().expect("pack queue").recv();
                        let Ok(job) = job else { return Ok(end) };
                        job.pack()?;
                        end = Instant::now();
                    }
                }));
            }
            drop(rx);
            let result = load(&mut Some(Q8PackBatch {
                ctx,
                sender: Some(&tx),
                prefer_int8,
            }));
            drop(tx);
            let mut error = None;
            for worker in workers {
                match worker
                    .join()
                    .unwrap_or_else(|_| Err("npu pack: worker panicked".into()))
                {
                    Ok(end) => last = last.max(end),
                    Err(e) => error = Some(e),
                }
            }
            if let Some(e) = error {
                return Err(e);
            }
            result
        })?;
        // Include pipeline stalls and overlap once. Exclude CPU-only tail
        // projections after the last record was delivered.
        let mut stats = ctx.stats.lock().expect("npu stats");
        stats.pack_s = stats
            .pack_s
            .max(before + last.duration_since(start).as_secs_f64());
        drop(stats);
        Ok((context, value))
    }
}

/// Pack W4A8 or W8A8 records (`[kc / k_blk][nt]` records) for one blob in parallel across output tiles,
/// using only one reusable `k`-element row buffer and one `k_blk`-element scratch buffer per worker
/// (zero full-blob FP32 temporary allocation). W8 produces identical bytes to
/// [`wfmt::pack_w8a8_from_f32`].
#[allow(clippy::too_many_arguments)]
fn pack_w8a8_rows_blob(
    dst: &mut [u8],
    rows: &dyn WeightRows,
    k: usize,
    kc: usize,
    k_blk: usize,
    w4: bool,
    fwht64: bool,
    chunk: usize,
    ot0: usize,
    threads: usize,
    cpus: &[usize],
    max_l1: Option<&AtomicUsize>,
    pool: Option<&sched::DetachedPool>,
) -> Result<usize, String> {
    let nkb = kc / k_blk;
    let rec_bytes = if w4 {
        crate::w4a8_kblk_col_bytes(k_blk as u32)
    } else {
        crate::w8a8_kblk_col_bytes(k_blk as u32)
    };
    let strip = nkb * rec_bytes;
    let nt = dst.len() / strip;
    debug_assert_eq!(dst.len(), nt * strip);
    // Each worker owns a disjoint contiguous band of output tiles in
    // every K block. Transfer those slices once per worker.
    let n = threads.clamp(1, nt.max(1));
    let mut bands: Vec<_> = (0..n).map(|_| Vec::with_capacity(nkb)).collect();
    for plane in dst.chunks_exact_mut(nt * rec_bytes) {
        let mut rest = plane;
        for (i, band) in bands.iter_mut().enumerate() {
            let count = (i + 1) * nt / n - i * nt / n;
            let (part, tail) = rest.split_at_mut(count * rec_bytes);
            band.push(part);
            rest = tail;
        }
    }
    let bands: Vec<_> = bands.into_iter().map(Mutex::new).collect();
    let k0 = chunk * kc;
    let worker = |i: usize| -> Result<(), String> {
        let mut band = bands[i].lock().map_err(|_| "npu pack poisoned")?;
        let mut full_row = vec![0f32; k];
        let mut blk_buf = vec![0f32; k_blk];
        let mut peak = 0;
        let start = i * nt / n;
        for ot in start..(i + 1) * nt / n {
            let offset = (ot - start) * rec_bytes;
            let mut tile_recs: Vec<_> = band
                .iter_mut()
                .map(|plane| &mut plane[offset..offset + rec_bytes])
                .collect();
            if w4 {
                for rec in &mut tile_recs {
                    rec.fill(0);
                }
            }
            for nl in 0..tiles::TILE {
                let row = (ot0 + ot) * tiles::TILE + nl;
                #[cfg(all(
                    target_arch = "aarch64",
                    target_endian = "little",
                    target_feature = "neon"
                ))]
                if !w4 && !fwht64 && k_blk == 128 && max_l1.is_none() {
                    if let Some(bytes) = rows.bf16_row(row) {
                        if bytes.len() != 2 * k {
                            return Err("invalid BF16 row".into());
                        }
                        for (rec, src) in tile_recs
                            .iter_mut()
                            .zip(bytes[2 * k0..][..2 * kc].as_chunks::<256>().0)
                        {
                            // SAFETY: the target enables NEON.
                            unsafe {
                                wfmt::pack_bf16_128(rec, nl, src)?;
                            }
                        }
                        continue;
                    }
                }
                rows.read_row(row, &mut full_row)?;
                let chunk_row = &full_row[k0..k0 + kc];
                if chunk_row.iter().any(|x| !x.is_finite()) {
                    return Err("npu: row contains non-finite weight".into());
                }
                for (kb, rec) in tile_recs.iter_mut().enumerate() {
                    let src = &chunk_row[kb * k_blk..(kb + 1) * k_blk];
                    if w4 {
                        wfmt::pack_w4a8_record_row(rec, nl, src);
                    } else {
                        let l1 =
                            wfmt::pack_w8a8_record_row(rec, nl, src, k_blk, fwht64, &mut blk_buf);
                        peak = peak.max(l1 as usize);
                    }
                }
            }
        }
        if let Some(max_l1) = max_l1 {
            max_l1.fetch_max(peak, Ordering::Relaxed);
        }
        Ok(())
    };
    if n == 1 && cpus.is_empty() {
        worker(0)?;
        return Ok(1);
    }
    if let Some(pool) = pool.filter(|p| p.cpus().len() >= n && cpus.is_empty()) {
        use sched::Team;
        let result = Mutex::new(Ok(()));
        pool.run_job(&|ctx| {
            if ctx.tid < n {
                if let Err(e) = worker(ctx.tid) {
                    *result.lock().unwrap() = Err(e);
                }
            }
        });
        result.into_inner().unwrap()?;
        return Ok(n);
    }
    std::thread::scope(|scope| {
        let handles = (0..n)
            .map(|i| {
                let worker = &worker;
                scope.spawn(move || {
                    if !cpus.is_empty() {
                        let cpu = cpus[i % cpus.len()];
                        sched::pin_current_thread(cpu)
                            .map_err(|e| format!("npu pack: pin CPU {cpu}: {e}"))?;
                        #[cfg(target_os = "linux")]
                        if sched::allowed_cpus() != 1 {
                            return Err(format!("npu pack: CPU {cpu} affinity was not applied"));
                        }
                    }
                    worker(i)
                })
            })
            .collect();
        join_pack_workers(handles)?;
        Ok(n)
    })
}

/// Drain every scoped worker before returning an error. Early return would leave a
/// later panic to `thread::scope`, which re-panics instead of returning our error.
fn join_pack_workers<'scope>(
    handles: Vec<std::thread::ScopedJoinHandle<'scope, Result<(), String>>>,
) -> Result<(), String> {
    let mut first_error = None;
    for handle in handles {
        let result = handle
            .join()
            .unwrap_or_else(|_| Err("npu pack: worker panicked".to_string()));
        if let Err(error) = result {
            if first_error.is_none() {
                first_error = Some(error);
            }
        }
    }
    first_error.map_or(Ok(()), Err)
}

/// An activation in accelerator tiles (`ptr` is the buffer base, the view starts at `buf_off`).
#[derive(Clone, Copy, Debug)]
pub struct NpuAct {
    ptr: *mut u16,
    pub lay: ActLayout,
    pub buf_off: u32,
    pub slot: u32,
    /// the session whose buffer holds this activation
    pub session: usize,
}

// SAFETY: the pointer is into a backend buffer that lives as long as the backend (owned by NpuCtx).
unsafe impl Send for NpuAct {}
unsafe impl Sync for NpuAct {}

impl NpuAct {
    /// Construct an [`NpuAct`] view over a pre-allocated session activation [`Buf`], zeroing only
    /// the trailing partial 32-token row tile when `n % 32 != 0`.
    ///
    /// # Safety
    /// `buf` must belong to `session`, remain live for the duration of the view, and must not be
    /// concurrently read by any in-flight backend operation.
    #[expect(clippy::manual_is_multiple_of)]
    pub unsafe fn from_raw_zero_pad(
        buf: Buf,
        session: usize,
        n: usize,
        k: usize,
        kc: usize,
    ) -> Result<NpuAct, String> {
        if n == 0 || k == 0 || k % 32 != 0 || kc == 0 || kc % 32 != 0 || k % kc != 0 {
            return Err(format!("npu: bad activation shape n {n}, k {k}, kc {kc}"));
        }
        let lay = ActLayout::new(n, k, kc);
        if lay.bytes() > buf.len {
            return Err(format!(
                "npu: {n} tokens x {k} channels need {} MiB of activations, the buffer holds {} MiB",
                lay.bytes() >> 20,
                buf.len >> 20
            ));
        }
        if n % 32 != 0 {
            let nchunks = k / kc;
            let row_tile_bytes = (kc / 32) * tiles::TILE_BYTES;
            let last_rt = n / 32;
            let chunk_bytes = lay.chunk_bytes();
            for c in 0..nchunks {
                let off = c * chunk_bytes + last_rt * row_tile_bytes;
                // SAFETY: off + row_tile_bytes <= lay.bytes() <= buf.len.
                ptr::write_bytes(buf.ptr.add(off), 0, row_tile_bytes);
            }
        }
        Ok(NpuAct {
            ptr: buf.ptr as *mut u16,
            lay,
            buf_off: 0,
            slot: buf.slot,
            session,
        })
    }

    /// Construct an [`NpuAct`] view over a session activation [`Buf`] that has ALREADY been
    /// tile-packed (including zeroed padding rows for `n % 32 != 0`) by a fused producer.
    ///
    /// # Safety
    /// Same as [`NpuAct::from_raw_zero_pad`], plus all `lay.bytes()` must already hold valid
    /// accelerator tiles.
    pub unsafe fn from_raw_prepacked(
        buf: Buf,
        session: usize,
        n: usize,
        k: usize,
        kc: usize,
    ) -> Result<NpuAct, String> {
        Self::from_raw_prepacked_at(buf, 0, session, n, k, kc)
    }

    /// Like [`NpuAct::from_raw_prepacked`], starting at a 128-byte-aligned byte offset `buf_off`
    /// within `buf`.
    ///
    /// # Safety
    /// Same as [`NpuAct::from_raw_prepacked`], for `[buf_off .. buf_off + lay.bytes())`.
    #[expect(clippy::manual_is_multiple_of)]
    pub unsafe fn from_raw_prepacked_at(
        buf: Buf,
        buf_off: u32,
        session: usize,
        n: usize,
        k: usize,
        kc: usize,
    ) -> Result<NpuAct, String> {
        if (buf_off as usize) % ALIGN != 0 {
            return Err(format!(
                "npu: buf_off {buf_off} is not {ALIGN}-byte aligned"
            ));
        }
        if n == 0 || k == 0 || k % 32 != 0 || kc == 0 || kc % 32 != 0 || k % kc != 0 {
            return Err(format!("npu: bad activation shape n {n}, k {k}, kc {kc}"));
        }
        let lay = ActLayout::new(n, k, kc);
        let end = (buf_off as usize)
            .checked_add(lay.bytes())
            .ok_or("npu: activation buffer offset overflow")?;
        if end > buf.len {
            return Err(format!(
                "npu: {n} tokens x {k} channels at offset {buf_off} need {} MiB, buffer holds {} MiB",
                end >> 20,
                buf.len >> 20
            ));
        }
        Ok(NpuAct {
            ptr: buf.ptr as *mut u16,
            lay,
            buf_off,
            slot: buf.slot,
            session,
        })
    }

    /// Mutable pointer to the first `u16` (fp16) element of this activation view.
    #[inline]
    pub fn as_mut_ptr(&self) -> *mut u16 {
        // SAFETY: `buf_off` is byte-aligned and within the backing buffer.
        unsafe { self.ptr.add(self.buf_off as usize / 2) }
    }

    /// Unpack `t` rows of packed fp16 activation tiles back into contiguous row-major f32
    /// (`dst.len() == t * self.lay.k`). Used for exact CPU fallback recovery if a direct-packed
    /// NPU op fails.
    ///
    /// # Safety
    /// No backend op may concurrently mutate this activation buffer.
    pub unsafe fn unpack_to_f32(&self, t: usize, dst: &mut [f32]) {
        assert!(t <= self.lay.t_pad, "unpack_to_f32: t > t_pad");
        assert_eq!(dst.len(), t * self.lay.k, "unpack_to_f32: dst length");
        let base = self.ptr.add(self.buf_off as usize / 2);
        let kct = self.lay.kc / tiles::TILE;
        let rtiles = self.lay.t_pad / tiles::TILE;
        let nkt = self.lay.k / tiles::TILE;
        for m in 0..t {
            let rt = m / tiles::TILE;
            let row_off = tiles::act_elem_idx(m % tiles::TILE, 0);
            let dst_row = &mut dst[m * self.lay.k..(m + 1) * self.lay.k];
            for kt in 0..nkt {
                let c = kt / kct;
                let ktl = kt % kct;
                let tile = c * rtiles * kct + rt * kct + ktl;
                let tbase = tile * tiles::TILE_ELMS + row_off;
                let col0 = kt * tiles::TILE;
                for j in 0..tiles::TILE {
                    dst_row[col0 + j] = tiles::half_to_f32(base.add(tbase + 2 * j).read());
                }
            }
        }
    }

    /// Write f32 `row` of token `t` into columns `k0 ..`. Concurrent calls for different tokens are fine.
    ///
    /// # Safety
    /// No run may read this activation while the write happens, and `k0`/`row.len()` are multiples of 32.
    pub unsafe fn put(&self, t: usize, k0: usize, row: &[f32]) {
        tiles::write_act_row(
            self.ptr.add(self.buf_off as usize / 2),
            &self.lay,
            t,
            k0,
            row,
        )
    }

    /// Write two adjacent full rows, starting at an even token.
    ///
    /// # Safety
    /// As for [`NpuAct::put`], with exclusive access to both rows.
    #[cfg(target_arch = "aarch64")]
    pub unsafe fn put_pair(&self, t: usize, even: &[f32], odd: &[f32]) {
        // SAFETY: caller owns both complete rows in this activation view.
        unsafe {
            tiles::write_act_pair(
                self.ptr.add(self.buf_off as usize / 2),
                &self.lay,
                t,
                even,
                odd,
            )
        };
    }

    /// Like [`NpuAct::put`], returning `false` if any input float is non-finite or `|x| > 65504.0`.
    ///
    /// # Safety
    /// Same as [`NpuAct::put`].
    pub unsafe fn put_checked(&self, t: usize, k0: usize, row: &[f32]) -> bool {
        tiles::write_act_row_checked(
            self.ptr.add(self.buf_off as usize / 2),
            &self.lay,
            t,
            k0,
            row,
        )
    }

    /// Pack 32 independently allocated, full-width activation rows.
    ///
    /// # Safety
    /// Same buffer ownership and device exclusion as put_tile_rows_checked.
    #[cfg(target_arch = "aarch64")]
    pub unsafe fn put_scattered_checked(&self, rt: usize, rows: &[&[f32]; 32]) -> bool {
        assert!(rt < self.lay.t_pad / 32 && rows.iter().all(|r| r.len() == self.lay.k));
        // SAFETY: full-width tile in the checked view, no overlapping writes.
        unsafe {
            tiles::write_tile_from_rows(
                self.ptr.add(self.buf_off as usize / 2),
                &self.lay,
                rt,
                0,
                self.lay.k,
                |i| rows[i],
            )
        }
    }

    /// Write one whole 32-token tile, byte-identical to 32 `put` calls.
    ///
    /// # Safety
    /// As `put`: no device read races, columns are multiples of32 and rows are
    /// exactly32*len elements. Padding tokens must be supplied as zeros.
    pub unsafe fn put_tile_rows(&self, rt: usize, k0: usize, len: usize, rows: &[f32]) {
        tiles::write_act_tile_rows(
            self.ptr.add(self.buf_off as usize / 2),
            &self.lay,
            rt,
            k0,
            len,
            rows,
        )
    }

    /// Like [`NpuAct::put_tile_rows`], returning `false` if any input float is non-finite or `|x| > 65504.0`
    /// in a single NEON pass.
    ///
    /// # Safety
    /// Same as [`NpuAct::put_tile_rows`].
    pub unsafe fn put_tile_rows_checked(
        &self,
        rt: usize,
        k0: usize,
        len: usize,
        rows: &[f32],
    ) -> bool {
        tiles::write_act_tile_rows_checked(
            self.ptr.add(self.buf_off as usize / 2),
            &self.lay,
            rt,
            k0,
            len,
            rows,
        )
    }
}

/// The output of a run (valid until the next run on the same session).
#[derive(Clone, Copy, Debug)]
pub struct NpuOut {
    ptr: *const u16,
    pub lay: OutLayout,
}

// SAFETY: as NpuAct.
unsafe impl Send for NpuOut {}
unsafe impl Sync for NpuOut {}

impl NpuOut {
    /// f32 values of columns `n0 .. n0 + out.len()` of token `t` (the K chunks summed).
    ///
    /// # Safety
    /// The run that produced this output must have finished and no other run may start meanwhile.
    pub unsafe fn row(&self, t: usize, n0: usize, out: &mut [f32]) {
        tiles::read_out_row(self.ptr, &self.lay, t, n0, out)
    }

    /// Like [`NpuOut::row`], returning `false` if any output float is non-finite.
    ///
    /// # Safety
    /// Same as [`NpuOut::row`].
    pub unsafe fn row_checked(&self, t: usize, n0: usize, out: &mut [f32]) -> bool {
        tiles::read_out_row_checked(self.ptr, &self.lay, t, n0, out)
    }

    /// f32 values of columns `n0 .. n0 + len` of the 32 tokens `32*rt .. 32*rt+32` (`out[r * len + i]` is token
    /// `32*rt + r`, column `n0 + i`), bit-identical to 32 calls of [`NpuOut::row`]. `out.len() == 32 * len`.
    /// Tokens beyond the real count are padding: the caller must not deliver them.
    ///
    /// # Safety
    /// As [`NpuOut::row`]; `rt < lay.t_pad / 32` and `n0 + len <= lay.o`.
    pub unsafe fn tile_rows(&self, rt: usize, n0: usize, len: usize, out: &mut [f32]) {
        tiles::read_out_tile_rows(self.ptr, &self.lay, rt, n0, len, out)
    }

    /// Unpack the first columns directly into independently allocated rows.
    ///
    /// # Safety
    /// As for tile_rows_checked, the session must remain idle until all reads finish.
    #[cfg(target_arch = "aarch64")]
    pub unsafe fn scattered_checked(&self, rt: usize, rows: [&mut [f32]; 32]) -> bool {
        let width = rows[0].len();
        assert!(rows.iter().all(|r| r.len() == width));
        // SAFETY: completed output, tile bounds checked by the kernel.
        unsafe { tiles::read_tile_into::<true>(self.ptr, &self.lay, rt, 0, width, rows) }
    }

    /// Write the first len columns into a row-major slice with a larger row stride.
    ///
    /// # Safety
    /// Same session exclusion and tile bounds as tile_rows_checked.
    #[cfg(target_arch = "aarch64")]
    pub unsafe fn tile_strided_checked(
        &self,
        rt: usize,
        len: usize,
        stride: usize,
        out: &mut [f32],
    ) -> bool {
        // SAFETY: caller owns this completed view. The kernel checks the destination span.
        unsafe {
            tiles::read_out_tile_rows_impl::<true>(self.ptr, &self.lay, rt, 0, len, stride, out)
        }
    }

    /// Like [`NpuOut::tile_rows`], returning `false` if any output float is non-finite in a single NEON pass.
    ///
    /// # Safety
    /// Same as [`NpuOut::tile_rows`].
    pub unsafe fn tile_rows_checked(
        &self,
        rt: usize,
        n0: usize,
        len: usize,
        out: &mut [f32],
    ) -> bool {
        tiles::read_out_tile_rows_checked(self.ptr, &self.lay, rt, n0, len, out)
    }
}

#[cfg(test)]
mod tests {
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn verify_scattered_pack() {
        use super::NpuAct;
        use crate::tiles::ActLayout;
        let lay = ActLayout::new(64, 128, 64);
        let mut data = vec![0u16; lay.bytes() / 2 + 64];
        let mut expected = data.clone();
        let mut rows: Vec<_> = (0..32)
            .map(|i| {
                (0..128)
                    .map(|j| (i * 128 + j) as f32 / 256.)
                    .collect::<Vec<_>>()
            })
            .collect();
        let act = NpuAct {
            ptr: data.as_mut_ptr(),
            lay,
            buf_off: 128,
            slot: 0,
            session: 0,
        };
        let control = NpuAct {
            ptr: expected.as_mut_ptr(),
            ..act
        };
        // SAFETY: both vectors cover the view including the offset and stay
        // exclusively owned until all writes complete.
        unsafe {
            for (i, row) in rows.iter().enumerate() {
                assert!(control.put_checked(32 + i, 0, row));
            }
            assert!(act.put_scattered_checked(1, &std::array::from_fn(|i| rows[i].as_slice())));
            assert_eq!(data, expected);
            for v in [f32::NAN, f32::INFINITY, 65505.] {
                rows[31][127] = v;
                assert!(!act.put_scattered_checked(1, &std::array::from_fn(|i| rows[i].as_slice())));
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    #[ignore = "host transfer benchmark, run in release mode"]
    fn verify_transfer_cost() {
        use super::{NpuAct, NpuOut};
        use crate::tiles::{ActLayout, OutLayout};
        use std::{hint::black_box, time::Instant};
        let (n, k) = (128, 2048);
        let rows: Vec<_> = (0..n)
            .map(|i| {
                (0..k)
                    .map(|j| ((i + j) % 4096) as f32 / 512.)
                    .collect::<Vec<_>>()
            })
            .collect();
        let mut data = vec![0u16; n * k];
        let mut floats = vec![0.; n * k];
        let act = NpuAct {
            ptr: data.as_mut_ptr(),
            lay: ActLayout::new(n, k, k),
            buf_off: 0,
            slot: 0,
            session: 0,
        };
        // Treat the packed bytes as a synthetic column-major device response.
        let out = NpuOut {
            ptr: act.ptr,
            lay: OutLayout {
                t_pad: n,
                o: k,
                nchunks: 1,
                ycol: true,
            },
        };
        let mut samples = [Vec::new(), Vec::new()];
        for round in 0..41 {
            for tiled in [round % 2, 1 - round % 2] {
                let start = Instant::now();
                // SAFETY: one thread owns the full buffers, no device accesses.
                unsafe {
                    if tiled == 1 {
                        for (rt, group) in rows.as_chunks::<32>().0.iter().enumerate() {
                            assert!(act.put_scattered_checked(
                                rt,
                                &std::array::from_fn(|i| group[i].as_slice())
                            ));
                        }
                        for (rt, chunk) in floats.chunks_exact_mut(32 * k).enumerate() {
                            assert!(out.tile_rows_checked(rt, 0, k, chunk));
                        }
                    } else {
                        for (i, row) in rows.iter().enumerate() {
                            assert!(act.put_checked(i, 0, row));
                        }
                        for (i, row) in floats.chunks_exact_mut(k).enumerate() {
                            assert!(out.row_checked(i, 0, row));
                        }
                    }
                }
                black_box(&floats);
                if round > 0 {
                    samples[tiled].push(start.elapsed().as_nanos());
                }
            }
        }
        for sample in &mut samples {
            sample.sort_unstable();
        }
        eprintln!(
            "128x2048 checked pack + unpack ns rows={} tiles={}",
            samples[0][20], samples[1][20]
        );
    }

    #[test]
    fn private_edges_require_one_consumer_per_chunk() {
        let gate = |off| {
            BatchCmd::gemm_w8a8(&GemmW8a8Args {
                y_slot: 2,
                y_off: off,
                t: 32,
                k: 64,
                o: 128,
                flags: crate::W8A8_F_SWIGLU,
                ..Default::default()
            })
        };
        let down = |off| {
            BatchCmd::gemm_w8a8(&GemmW8a8Args {
                x_slot: 2,
                x_off: off,
                t: 32,
                k: 64,
                o: 64,
                flags: crate::W8A8_F_X_TILES,
                ..Default::default()
            })
        };
        let mut cmds = [
            gate(0),
            gate(4096),
            gate(8192),
            down(0),
            down(4096),
            down(8192),
        ];
        let original = cmds.map(|c| c.a);
        assert!(!super::interleave_private_edges(&mut cmds, 3, 1 << 20));
        assert_eq!(cmds.map(|c| c.a), original);
        assert!(super::interleave_private_edges(&mut cmds, 3, 8 << 20));
        assert_eq!(cmds.map(|c| c.a), [0, 3, 1, 4, 2, 5].map(|i| original[i]));
    }

    #[test]
    fn ready_bank_pair_preserves_fifo_on_failure() {
        let mut job = super::MoeDispatch {
            session: 0,
            first: Default::default(),
            split: None,
            next_bank: None,
            next_split: None,
        };
        assert!(!job.try_append_bank(1, Default::default()));
        assert!(job.try_append_bank(0, Default::default()));
        assert!(!job.try_append_bank(0, Default::default()));
        let mut fifo = std::collections::VecDeque::new();
        assert_eq!(job.complete(Err("fault".into()), &mut fifo), 2);
        assert!(fifo[0].charged && !fifo[1].charged);
        assert!(fifo.iter().all(|c| c.result.is_err()));
    }

    #[test]
    fn wave17_auto_uses_one_mapping_and_counts_physical_batches() {
        let off =
            std::env::var("OXN_WAVE16_PASS").is_ok_and(|v| v.trim().eq_ignore_ascii_case("off"));
        for caps in [crate::CAP_BATCH, crate::CAPS_ALL] {
            let ctx = NpuCtx::new(
                Box::new(Emu::with_moe_caps(8 << 20, 1, caps)),
                NpuConfig {
                    act_bytes: 4096,
                    out_bytes: 4096,
                    ..emu_cfg(32 << 20, 1, WFmt::Fp16, 0)
                },
            )
            .unwrap();
            let full = caps == crate::CAPS_ALL && !off;
            assert_eq!(ctx.full_pass_enabled(), full);
            let store = ctx.alloc_batch_cmd_buf(0).unwrap();
            assert_eq!(
                store.len,
                if caps == crate::CAPS_ALL { 16384 } else { 4096 }
            );
            let cmd = BatchCmd::gemm(&GemmArgs {
                x_slot: 0,
                w_slot: 1,
                y_slot: 2,
                t: 32,
                k: 32,
                o: 32,
                ..Default::default()
            });
            for n in [64usize, 65, 129, 256, 257] {
                ctx.reset_step_stats();
                ctx.run_batch_cmds(0, &vec![cmd; n]).unwrap();
                assert_eq!(
                    ctx.stats().calls,
                    if full && n <= 256 {
                        1
                    } else {
                        n.div_ceil(64) as u64
                    }
                );
                assert_eq!(ctx.alloc_batch_cmd_buf(0).unwrap().slot, store.slot);
            }
        }
    }

    #[test]
    fn wave16_full_pass_never_chunks_or_falls_back() {
        for caps in [crate::CAP_BATCH, crate::CAPS_ALL] {
            let ctx = NpuCtx::new(
                Box::new(Emu::with_moe_caps(8 << 20, 1, caps)),
                NpuConfig {
                    act_bytes: 4096,
                    out_bytes: 4096,
                    ..emu_cfg(32 << 20, 1, WFmt::Fp16, 0)
                },
            )
            .unwrap();
            let buf = ctx.alloc_batch_cmd_buf(0).unwrap();
            assert!(ctx.free_aux_buf(buf).is_err());
            let cmd = BatchCmd::gemm(&GemmArgs {
                x_slot: 0,
                w_slot: 1,
                y_slot: 2,
                t: 32,
                k: 32,
                o: 32,
                ..Default::default()
            });
            assert!(ctx.run_full_pass(0, &[]).is_err());
            assert!(ctx.run_full_pass(0, &[cmd; 257]).is_err());
            let result = ctx.run_full_pass(0, &[cmd; 256]);
            if caps == crate::CAP_BATCH {
                assert!(result.is_err());
                assert_eq!(ctx.stats().calls, 0);
            } else {
                assert_eq!(result.unwrap().r, 256);
                assert_eq!(ctx.stats().calls, 1);
                assert_eq!(ctx.alloc_batch_cmd_buf(0).unwrap().slot, buf.slot);
            }
        }
    }

    #[test]
    fn pick_c_minimises_weight_passes() {
        use crate::wfmt::WFmt::{Fp16, W8};
        let v = 8 << 20;
        // K = 3072, 1536 tokens: two passes whatever C is -> keep the widest block
        assert_eq!(super::pick_c(v, 1536, 3072, 9216, Fp16), 4);
        // K = 3072, 1024 tokens (32 row tiles): C = 4 holds 31 row tiles (two passes), C = 2 all 32 (one pass)
        assert_eq!(super::pick_c(v, 1024, 3072, 9216, Fp16), 2);
        // 512 tokens: everything fits at C = 4
        assert_eq!(super::pick_c(v, 512, 3072, 9216, Fp16), 4);
        // K = 9216: C = 4 leaves 6 row tiles, C = 2 ten, C = 1 twelve; for 32 row tiles: 6 / 4 / 3 passes
        assert_eq!(super::pick_c(v, 1024, 9216, 3072, Fp16), 1);
        // K = 12288, 48 row tiles: C = 4 -> 2 rows (24 passes), C = 1 -> 8 rows (6 passes)
        assert_eq!(super::pick_c(v, 1536, 12288, 3072, Fp16), 1);
        // W8 pipelined double-buffer (`2 * (s_blk + w_blk)`): K = 3072, 1536 tokens stays at 4 (2 passes)
        assert_eq!(super::pick_c(v, 1536, 3072, 27648, W8), 4);
        // tiny shapes and a VTCM that fits nothing
        assert_eq!(super::pick_c(v, 32, 32, 32, Fp16), 1);
        assert_eq!(super::pick_c(4096, 32, 32, 32, Fp16), 0);
    }

    #[test]
    fn pick_c_w8_pipe_double_buffer_avoids_r_collapse() {
        use crate::wfmt::WFmt::W8;
        let vtcm = 8 << 20;
        let budget = vtcm - 4096;

        // Helper matching `dsp/oxn_gemm.c` (`w8_pipe` double-buffered `2 * (s_blk + w_blk)`).
        let dsp_w8_pipe_r = |kc: usize, c: usize, t_pad: usize| -> (usize, usize) {
            let nkt = kc / 32;
            let nrt = t_pad / 32;
            let tk = nkt * 2048;
            let s_blk = (c * nkt * 1152).div_ceil(2048) * 2048;
            let w_blk = c * tk;
            let fixed = 2 * (s_blk + w_blk);
            let per_r = tk + 2 * c * 2048;
            assert!(fixed < budget, "fixed {fixed} must fit within {budget}");
            let r = ((budget - fixed) / per_r).min(nrt);
            let used = 2048 + r * tk + fixed + 2 * r * c * 2048;
            assert!(used <= vtcm, "VTCM overflow: used={used} > {vtcm}");
            (r, nrt.div_ceil(r))
        };

        // K = 2048: C = 4 fits easily (R = 45 -> 1 pass for T=1024, 2 passes for T=2048)
        assert_eq!(super::pick_c(vtcm, 1024, 2048, 4096, W8), 4);
        let (r2k, p2k) = dsp_w8_pipe_r(2048, 4, 1024);
        assert_eq!((r2k, p2k), (32, 1));
        assert_eq!(super::pick_c(vtcm, 2048, 2048, 4096, W8), 4);
        let (r2k_2k, p2k_2k) = dsp_w8_pipe_r(2048, 4, 2048);
        assert_eq!((r2k_2k, p2k_2k), (45, 2));

        // K = 4096: T=512/1024 stay at C = 4; T=2048 steps down to C = 2 (3 passes vs 4 at C = 4)
        assert_eq!(super::pick_c(vtcm, 512, 4096, 4096, W8), 4);
        assert_eq!(super::pick_c(vtcm, 1024, 4096, 4096, W8), 4);
        assert_eq!(super::pick_c(vtcm, 2048, 4096, 4096, W8), 2);
        let (r4k, p4k) = dsp_w8_pipe_r(4096, 2, 2048);
        assert_eq!((r4k, p4k), (24, 3));

        // K = 6144 (`attn_output`, `hc_down`): under `w8_pipe`, C=4 collapses to R=8 (8 passes @ T=2048),
        // while C=1 achieves R=18 (1 pass @ T=512, 2 passes @ T=1024, 4 passes @ T=2048).
        for &(t_pad, exp_c, exp_r, exp_passes) in &[
            (512usize, 1u32, 16usize, 1usize),
            (1024, 1, 18, 2),
            (2048, 1, 18, 4),
        ] {
            let c = super::pick_c(vtcm, t_pad, 6144, 4096, W8);
            assert_eq!(c, exp_c, "K=6144 T={t_pad}");
            let (r, passes) = dsp_w8_pipe_r(6144, c as usize, t_pad);
            assert_eq!((r, passes), (exp_r, exp_passes), "K=6144 T={t_pad}");
        }

        // K = 8192: old single-buf `pick_c` chose C=4 (thinking R=9), which collapsed to R=3 in DSP
        // (6 passes @ T=512, 11 @ T=1024, 22 @ T=2048). Fixed `pick_c` chooses C=2 (R=9, 2 passes @ T=512)
        // and C=1 (R=12, 3 passes @ T=1024, 6 passes @ T=2048) — zero R collapse!
        let (r8k_c4, _) = dsp_w8_pipe_r(8192, 4, 512);
        assert_eq!(r8k_c4, 3, "sanity: C=4 at K=8192 collapses R to 3");
        for &(t_pad, exp_c, exp_r, exp_passes) in &[
            (512usize, 2u32, 9usize, 2usize),
            (1024, 1, 12, 3),
            (2048, 1, 12, 6),
        ] {
            let c = super::pick_c(vtcm, t_pad, 8192, 4096, W8);
            assert_eq!(c, exp_c, "K=8192 T={t_pad}");
            let (r, passes) = dsp_w8_pipe_r(8192, c as usize, t_pad);
            assert_eq!((r, passes), (exp_r, exp_passes), "K=8192 T={t_pad}");
        }

        // Fallback to single-buffered W8 when VTCM is too small for double-buffered `w8_pipe` even at C=1.
        assert_eq!(super::pick_c(2 << 20, 32, 12288, 32, W8), 1);
    }

    use super::*;
    use crate::emu::Emu;

    struct Rng(u64);

    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next_u64() % n as u64) as usize
        }
    }

    /// Random Q8_0 bytes of an `o x k` linear: a scale and 32 codes per block.
    fn random_q8(rng: &mut Rng, o: usize, k: usize) -> Vec<u8> {
        let mut q8 = Vec::with_capacity(o * (k / 32) * 34);
        for _ in 0..o * (k / 32) {
            let d = tiles::f32_to_half(((rng.below(2000) as f32) - 1000.0) * 1e-4);
            q8.extend_from_slice(&d.to_le_bytes());
            for _ in 0..32 {
                q8.push(rng.next_u64() as u8);
            }
        }
        q8
    }

    fn random_perm(rng: &mut Rng, o: usize) -> Vec<u32> {
        let mut p: Vec<u32> = (0..o as u32).collect();
        for i in (1..o).rev() {
            p.swap(i, rng.below(i + 1));
        }
        p
    }

    fn emu_cfg(
        budget_bytes: usize,
        pack_threads: usize,
        weights: WFmt,
        max_blob_bytes: usize,
    ) -> NpuConfig {
        NpuConfig {
            budget_bytes,
            kc_max: 64,
            ycol: true,
            pack_threads,
            cpu_rows_pct: 0,
            weights,
            max_blob_bytes,
            audit: false,
            act_bytes: 0,
            out_bytes: 0,
        }
    }

    fn emu_ctx(budget_bytes: usize, pack_threads: usize) -> NpuCtx {
        NpuCtx::new(
            Box::new(Emu::new(8 << 20, 1)),
            emu_cfg(budget_bytes, pack_threads, WFmt::W8, 0),
        )
        .expect("npu context")
    }

    /// The bytes of a placed blob, read through its pointer.
    fn blob_bytes(b: &NpuBlob, len: usize) -> Vec<u8> {
        // SAFETY: the blob lies in a backend buffer that lives as long as the context, and nothing writes it during the test.
        unsafe { std::slice::from_raw_parts(b.ptr, len).to_vec() }
    }

    #[test]
    fn add_linear_bytes_match_reference_packer() {
        let (o, k) = (96usize, 256usize);
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        let q8 = random_q8(&mut rng, o, k);
        let perm = random_perm(&mut rng, o);
        let mut want = vec![0u8; tiles::w8_bytes(o, k)];
        tiles::pack_w8_from_q8_0(&mut want, &q8, o, k, 64, Some(&perm[..]));
        let blob = tiles::w8_bytes(o, 64);
        for threads in [1usize, 4] {
            let mut ctx = emu_ctx(1 << 30, threads);
            assert_eq!(ctx.stats().allocated_bytes, 2 * ACT_BYTES + OUT_BYTES);
            assert_eq!(ctx.stats().weight_capacity_bytes, 0);
            let lin = ctx
                .add_linear("t", &q8, o, k, Some(&perm[..]))
                .expect("add_linear")
                .expect("placed on the accelerator");
            assert_eq!((lin.kc, lin.blobs.len()), (64, 4));
            for c in 0..4 {
                let b = &lin.blobs[c];
                assert_eq!((b.chunk as usize, b.ot0 as usize, b.nt as usize), (c, 0, 3));
                assert_eq!(
                    blob_bytes(b, blob),
                    want[c * blob..(c + 1) * blob],
                    "pack_threads {threads}, chunk {c}"
                );
            }
            assert_eq!(ctx.stats().cpu_linears, 0);
            assert_eq!(
                ctx.stats().allocated_bytes,
                2 * ACT_BYTES + OUT_BYTES + WEIGHT_BYTES
            );
            assert_eq!(ctx.stats().weight_capacity_bytes, WEIGHT_BYTES);
            assert!(ctx.stats().weights_bytes < ctx.stats().weight_capacity_bytes);
            ctx.reset_step_stats();
            assert_eq!(
                ctx.stats().allocated_bytes,
                2 * ACT_BYTES + OUT_BYTES + WEIGHT_BYTES
            );
        }
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn pack_workers_escape_pool_caller_mask_without_changing_it() {
        let status = std::fs::read_to_string("/proc/thread-self/status").unwrap();
        let allowed = status
            .lines()
            .find_map(|l| l.strip_prefix("Cpus_allowed_list:"))
            .unwrap();
        let cpus = sched::parse_cpu_list(allowed.trim()).unwrap();
        if cpus.len() < 2 {
            eprintln!("pack affinity regression needs two allowed CPUs");
            return;
        }
        let pool = sched::Pool::new(&cpus[..2], std::time::Duration::ZERO).unwrap();
        let pinned_status = std::fs::read_to_string("/proc/thread-self/status").unwrap();
        let pinned = pinned_status
            .lines()
            .find_map(|l| l.strip_prefix("Cpus_allowed_list:"))
            .unwrap()
            .trim()
            .to_owned();
        assert_eq!(pinned, cpus[0].to_string());
        assert_eq!(sched::allowed_cpus(), 1, "pool caller must start pinned");
        let mut ctx = NpuCtx::new(
            Box::new(Emu::new(8 << 20, 1)),
            emu_cfg(1 << 30, 0, WFmt::Fp16, 0),
        )
        .unwrap()
        .with_pack_cpus(pool.cpus());
        assert_eq!(
            ctx.pack_threads(),
            2,
            "auto packing uses pool CPUs, not the one-CPU caller mask"
        );
        let mut rng = Rng(0x255a_aa55_1234_abcd);
        let q8 = random_q8(&mut rng, 96, 64);
        let lin = ctx
            .add_linear("affinity", &q8, 96, 64, None)
            .unwrap()
            .unwrap();
        assert_eq!(ctx.stats().pack_threads, 2);
        assert_eq!(
            sched::allowed_cpus(),
            1,
            "packing must preserve the caller's CPU0 role"
        );
        let after = std::fs::read_to_string("/proc/thread-self/status").unwrap();
        assert_eq!(
            after
                .lines()
                .find_map(|l| l.strip_prefix("Cpus_allowed_list:"))
                .unwrap()
                .trim(),
            pinned
        );
        let sb = WFmt::Fp16.strip_bytes(64);
        let mut want = vec![0; sb * 3];
        for ot in 0..3 {
            wfmt::pack_strip(
                WFmt::Fp16,
                &mut want[ot * sb..(ot + 1) * sb],
                &q8,
                96,
                64,
                64,
                None,
                0,
                ot,
            );
        }
        assert_eq!(blob_bytes(&lin.blobs[0], want.len()), want);
    }

    #[test]
    fn pack_joins_later_panics_and_workers_after_first_error() {
        let finished = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            let early = scope.spawn(|| Err("pin failed first".to_string()));
            let panic =
                scope.spawn(|| -> Result<(), String> { panic!("packing assertion fixture") });
            let late = scope.spawn(|| {
                finished.store(true, Ordering::SeqCst);
                Ok(())
            });
            let result = join_pack_workers(vec![early, panic, late]);
            assert_eq!(result, Err("pin failed first".into()));
            assert!(finished.load(Ordering::SeqCst));
        });
    }

    #[test]
    fn add_linear_parts_match_reference_packer() {
        let (o, k) = (96usize, 256usize);
        let mut rng = Rng(0x0bad_cafe_1234_5678);
        let q8 = random_q8(&mut rng, o, k);
        let perm = random_perm(&mut rng, o);
        for fmt in [WFmt::W8, WFmt::Fp16] {
            let sb = fmt.strip_bytes(64);
            // two strips per blob: parts of 2 and 1 output tiles
            let mut ctx = NpuCtx::new(
                Box::new(Emu::new(8 << 20, 1)),
                emu_cfg(1 << 30, 3, fmt, 2 * sb),
            )
            .expect("npu context");
            let lin = ctx
                .add_linear("t", &q8, o, k, Some(&perm[..]))
                .expect("add_linear")
                .expect("placed");
            assert_eq!(lin.blobs.len(), 4 * 2, "4 chunks x 2 parts");
            // reference: the whole linear, strip by strip (chunk-major, then output tile)
            let mut want = vec![0u8; 4 * 3 * sb];
            for c in 0..4 {
                for ot in 0..3 {
                    let off = (c * 3 + ot) * sb;
                    wfmt::pack_strip(
                        fmt,
                        &mut want[off..off + sb],
                        &q8,
                        o,
                        k,
                        64,
                        Some(&perm[..]),
                        c,
                        ot,
                    );
                }
            }
            for b in &lin.blobs {
                let off = (b.chunk as usize * 3 + b.ot0 as usize) * sb;
                let len = b.nt as usize * sb;
                assert_eq!(
                    blob_bytes(b, len),
                    want[off..off + len],
                    "{fmt:?} chunk {} ot0 {}",
                    b.chunk,
                    b.ot0
                );
            }
            assert_eq!(ctx.stats().parts, 2);
            assert_eq!(ctx.stats().blobs, 8);
        }
    }

    #[test]
    fn logical_rows_w8_packs_and_runs_accurately() {
        let (o, k, t) = (64, 128, 32);
        let mut rng = Rng(0x55aa_1234_9988_7766);
        let q8 = random_q8(&mut rng, o, k);
        let perm: Vec<u32> = (0..o as u32).collect();
        let rows = Q8Rows {
            raw: &q8,
            o,
            k,
            perm: &perm,
        };
        let cfg = emu_cfg(1 << 30, 2, WFmt::W8, 128 << 20);
        let mut ctx = NpuCtx::new(Box::new(Emu::new(8 << 20, 1)), cfg).unwrap();
        let lin = ctx.add_linear_rows("mixed-w8", &rows).unwrap().unwrap();
        let lin_ref = ctx.add_linear("ref-w8", &q8, o, k, None).unwrap().unwrap();
        let x: Vec<f32> = (0..t * k)
            .map(|_| (rng.below(2000) as f32 - 1000.0) * 1e-3)
            .collect();
        let act = ctx.act_zero_pad(lin.session, 0, t, k, lin.kc).unwrap();
        for tr in 0..t {
            assert!(unsafe { act.put_checked(tr, 0, &x[tr * k..(tr + 1) * k]) });
        }
        let out = ctx.run(&lin, &act).unwrap();
        let mut y_got = vec![0.0f32; t * o];
        for tr in 0..t {
            assert!(unsafe { out.row_checked(tr, 0, &mut y_got[tr * o..(tr + 1) * o]) });
        }
        let out_ref = ctx.run(&lin_ref, &act).unwrap();
        let mut y_ref = vec![0.0f32; t * o];
        for tr in 0..t {
            assert!(unsafe { out_ref.row_checked(tr, 0, &mut y_ref[tr * o..(tr + 1) * o]) });
        }
        let mut max_rel = 0.0f32;
        for i in 0..t * o {
            let err = (y_got[i] - y_ref[i]).abs();
            let denom = y_ref[i].abs().max(25.0);
            let rel = err / denom;
            if rel > max_rel {
                max_rel = rel;
            }
            assert!(
                rel <= 0.025,
                "W8 logical row vs add_linear mismatch at {i}: got={} ref={} err={err} rel={rel}",
                y_got[i],
                y_ref[i]
            );
        }
        assert!(max_rel < 0.025);
    }

    struct Q8Rows<'a> {
        raw: &'a [u8],
        o: usize,
        k: usize,
        perm: &'a [u32],
    }
    impl WeightRows for Q8Rows<'_> {
        fn shape(&self) -> (usize, usize) {
            (self.o, self.k)
        }
        fn read_row(&self, row: usize, dst: &mut [f32]) -> Result<(), String> {
            let src = self.perm[row] as usize;
            for (i, out) in dst.chunks_mut(32).enumerate() {
                let b = &self.raw[(src * (self.k / 32) + i) * 34..][..34];
                let d = tiles::half_to_f32(u16::from_le_bytes([b[0], b[1]]));
                for (v, q) in out.iter_mut().zip(&b[2..]) {
                    *v = d * (*q as i8) as f32;
                }
            }
            Ok(())
        }
    }

    #[test]
    fn logical_rows_match_q8_pack_across_chunks_parts_and_workers() {
        let (o, k) = (96, 256);
        let mut rng = Rng(0xaabb_ccdd_1122_3344);
        let q8 = random_q8(&mut rng, o, k);
        let perm = random_perm(&mut rng, o);
        let rows = Q8Rows {
            raw: &q8,
            o,
            k,
            perm: &perm,
        };
        let sb = WFmt::Fp16.strip_bytes(64);
        for workers in [1, 3] {
            let cfg = emu_cfg(1 << 30, workers, WFmt::Fp16, 2 * sb);
            let mut ctx = NpuCtx::new(Box::new(Emu::new(8 << 20, 1)), cfg).unwrap();
            let lin = ctx.add_linear_rows("mixed", &rows).unwrap().unwrap();
            for b in &lin.blobs {
                let mut want = vec![0; b.nt as usize * sb];
                for i in 0..b.nt as usize {
                    wfmt::pack_fp16_strip(
                        &mut want[i * sb..(i + 1) * sb],
                        &q8,
                        o,
                        k,
                        64,
                        Some(&perm),
                        b.chunk as usize,
                        b.ot0 as usize + i,
                    );
                }
                assert_eq!(blob_bytes(b, want.len()), want);
            }
            assert_eq!(ctx.stats().weights_bytes, o * k * 2);
        }
    }

    struct BadRows {
        shape: (usize, usize),
        value: f32,
        fail: bool,
    }
    impl WeightRows for BadRows {
        fn shape(&self) -> (usize, usize) {
            self.shape
        }
        fn read_row(&self, _: usize, dst: &mut [f32]) -> Result<(), String> {
            if self.fail {
                return Err("source row failure".into());
            }
            dst.fill(self.value);
            Ok(())
        }
    }

    #[test]
    fn logical_rows_fail_closed_on_source_nonfinite_and_shape_overflow() {
        for (value, fail) in [
            (0.0, true),
            (f32::NAN, false),
            (f32::INFINITY, false),
            (65536.0, false),
        ] {
            let mut ctx = NpuCtx::new(
                Box::new(Emu::new(8 << 20, 1)),
                emu_cfg(1 << 30, 3, WFmt::Fp16, 0),
            )
            .unwrap();
            assert!(ctx
                .add_linear_rows(
                    "bad",
                    &BadRows {
                        shape: (96, 64),
                        value,
                        fail
                    }
                )
                .is_err());
            assert_eq!(ctx.stats().linears, 0);
            assert!(ctx
                .add_linear_rows(
                    "after-error",
                    &BadRows {
                        shape: (32, 64),
                        value: 0.0,
                        fail: false
                    }
                )
                .is_err());
        }
        let mut ctx = NpuCtx::new(
            Box::new(Emu::new(8 << 20, 1)),
            emu_cfg(1 << 30, 1, WFmt::Fp16, 0),
        )
        .unwrap();
        assert!(ctx
            .add_linear_rows(
                "overflow",
                &BadRows {
                    shape: (usize::MAX - 31, 64),
                    value: 0.0,
                    fail: false
                }
            )
            .is_err());
        assert!(ctx
            .add_linear_rows(
                "unaligned",
                &BadRows {
                    shape: (33, 64),
                    value: 0.0,
                    fail: false
                }
            )
            .unwrap()
            .is_none());
    }

    #[test]
    fn add_linear_strip_larger_than_blob_is_an_error() {
        let (o, k) = (64usize, 256usize);
        let mut rng = Rng(0x7777_1111_2222_3333);
        let q8 = random_q8(&mut rng, o, k);
        let mut ctx = NpuCtx::new(
            Box::new(Emu::new(8 << 20, 1)),
            emu_cfg(1 << 30, 1, WFmt::Fp16, 1024),
        )
        .expect("npu context");
        assert!(ctx.add_linear("t", &q8, o, k, None).is_err());
    }

    #[test]
    fn add_linear_over_budget_counts_cpu_linear() {
        let (o, k) = (96usize, 256usize);
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let q8 = random_q8(&mut rng, o, k);
        let mut ctx = emu_ctx(0, 2);
        assert!(ctx
            .add_linear("t", &q8, o, k, None)
            .expect("add_linear")
            .is_none());
        let s = ctx.stats();
        assert_eq!((s.linears, s.cpu_linears, s.weights_bytes), (0, 1, 0));
    }

    #[test]
    fn ycol_false_is_rejected() {
        let cfg = NpuConfig {
            ycol: false,
            ..emu_cfg(1 << 30, 1, WFmt::W8, 0)
        };
        assert!(NpuCtx::new(Box::new(Emu::new(8 << 20, 1)), cfg).is_err());
    }

    #[test]
    fn custom_staging_sizes_trim_allocated_bytes_and_enforce_bounds() {
        let cfg = NpuConfig {
            act_bytes: 32 << 20,
            out_bytes: 64 << 20,
            ..emu_cfg(1 << 30, 1, WFmt::W8, 0)
        };
        let mut ctx = NpuCtx::new(Box::new(Emu::new(8 << 20, 1)), cfg).expect("npu ctx");
        assert_eq!(ctx.act_bytes(), 32 << 20);
        assert_eq!(ctx.out_bytes(), 64 << 20);
        assert_eq!(ctx.stats().allocated_bytes, 128 << 20);
        // Fits within 32 MiB act: 64 tokens x 256 channels = 32 KiB.
        assert!(ctx.act(0, 0, 64, 256, 64).is_ok());
        // Exceeds 32 MiB act: 4096 tokens x 8192 channels = 64 MiB -> rejected.
        assert!(ctx.act(0, 0, 4096, 8192, 64).is_err());
        // Fits within 32 MiB act: 2048 tokens x 8192 channels = 32 MiB -> accepted.
        assert!(ctx.act(0, 0, 2048, 8192, 64).is_ok());
        // Verify unaligned staging sizes are rejected.
        let bad_cfg = NpuConfig {
            act_bytes: 100,
            out_bytes: 64 << 20,
            ..emu_cfg(1 << 30, 1, WFmt::W8, 0)
        };
        assert!(NpuCtx::new(Box::new(Emu::new(8 << 20, 1)), bad_cfg).is_err());
        // Place a linear and run a GEMM with trimmed staging.
        let (o, k) = (64usize, 128usize);
        let mut rng = Rng(0x1234_5678_9abc_def0);
        let q8 = random_q8(&mut rng, o, k);
        let lin = ctx
            .add_linear("trimmed", &q8, o, k, None)
            .expect("add_linear")
            .expect("placed");
        let act = ctx.act(0, 0, 32, k, lin.kc).expect("act");
        let out = ctx.run(&lin, &act).expect("run");
        assert_eq!(out.lay.o, o);
    }

    #[test]
    fn fp16_step_is_the_fp16_grid_spacing() {
        assert_eq!(fp16_step(1.0), 2f64.powi(-10));
        assert_eq!(fp16_step(1.9), 2f64.powi(-10));
        assert_eq!(fp16_step(2.0), 2f64.powi(-9));
        assert_eq!(fp16_step(-0.5), 2f64.powi(-11));
        assert_eq!(fp16_step(1e-6), 2f64.powi(-24));
        assert_eq!(fp16_step(0.0), 0.0);
    }

    struct MatRows {
        o: usize,
        k: usize,
        data: Vec<f32>,
    }

    impl WeightRows for MatRows {
        fn shape(&self) -> (usize, usize) {
            (self.o, self.k)
        }
        fn read_row(&self, row: usize, dst: &mut [f32]) -> Result<(), String> {
            dst.copy_from_slice(&self.data[row * self.k..(row + 1) * self.k]);
            Ok(())
        }
    }

    #[test]
    fn session_window_reserves_ring_and_command_pages() {
        let mut ctx = emu_ctx(1 << 26, 1);
        let s = &mut ctx.sess[0];
        let io = s.act.iter().map(|b| align_up_page(b.len)).sum::<usize>();
        let commands = align_up_page(crate::FULL_PASS_MAX * std::mem::size_of::<BatchCmd>());
        let old = s.out.len;
        s.out.len = (3328usize << 20) - (16 << 10) - commands - io - PAGE;
        assert_eq!(s.weight_headroom(), PAGE);
        s.out.len += 1;
        assert_eq!(s.weight_headroom(), 0);
        s.out.len = old;
    }

    #[test]
    fn image_readout_requires_strict_signed_bound() {
        let mut ctx = emu_ctx(1 << 26, 1);
        ctx.cfg.kc_max = 512;
        let mut lin = ctx
            .place_linear_fmt(
                "image",
                32,
                512,
                DenseWFmt::W8A8 {
                    k_blk: 512,
                    fwht64: true,
                    two_pass: false,
                },
                None,
                1,
                |_, _, _, _, _, _| Ok(1),
            )
            .unwrap()
            .unwrap();
        lin.certify_image(512 * 127);
        assert_eq!(lin.certified_shift(), Some(8));
        lin.certify_image((1usize << 23).div_ceil(127));
        assert_eq!(lin.certified_shift(), None);
        assert!(matches!(
            lin.dense_fmt(),
            DenseWFmt::W8A8 {
                two_pass: false,
                ..
            }
        ));
        lin.certify_image(usize::MAX);
        assert_eq!(lin.certified_shift(), None);
    }

    #[test]
    fn certified_w8a8_rejects_dense_blocks_and_unrotated_two_pass() {
        let mut ctx = NpuCtx::new(
            Box::new(Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL)),
            NpuConfig {
                kc_max: 0,
                ..emu_cfg(1 << 30, 2, WFmt::W8, 0)
            },
        )
        .unwrap();
        let (o, k) = (64, 3072);
        for fwht64 in [false, true] {
            let mut rows = MatRows {
                o,
                k,
                data: vec![0.; o * k],
            };
            // Only the last channel is dense. A single impulse per FWHT
            // group rotates to |qw|=127 in every lane.
            for (i, x) in rows.data[(o - 1) * k..].iter_mut().enumerate() {
                if !fwht64 || i % 64 == 0 {
                    *x = -1.;
                }
            }
            for cap in [768, 1024, 1536] {
                let lin = ctx
                    .add_certified_w8a8("dense", &rows, cap, fwht64, true, 0)
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    lin.dense_fmt(),
                    DenseWFmt::W8A8 {
                        k_blk: 512,
                        fwht64,
                        two_pass: fwht64
                    }
                );
                assert_eq!(lin.certified_shift(), fwht64.then_some(8));
                // Align the activation with the dense channel to attain the bound.
                // This would wrap with the ABI auto shift even after rotation.
                let act = ctx.act(0, 0, 32, k, k).unwrap();
                // SAFETY: one complete row written before submission.
                assert!(unsafe { act.put_checked(0, 0, &rows.data[(o - 1) * k..]) });
                let out = ctx.run(&lin, &act).unwrap();
                let mut y = vec![0.; o];
                // SAFETY: copy a complete row from the completed projection.
                assert!(unsafe { out.row_checked(0, 0, &mut y) });
                // Tiled v73 activations reach ±127 with a 126.9 scale divisor.
                // The 512-lane dot is divisible by 256, so shift 8 is exact.
                let energy = if fwht64 { 48. } else { 3072. };
                let expected = tiles::f32_to_half(energy * (127.0 / 126.9));
                assert_eq!(y[o - 1], tiles::half_to_f32(expected));
            }
        }
    }

    #[test]
    fn certified_w8a8_respects_vtcm_and_picks_largest_fitting_divisor() {
        let vtcm = crate::w8a8_vtcm_min(3072, 1024, 0);
        assert!(vtcm < crate::w8a8_vtcm_min(3072, 1536, 0));
        let mut ctx = NpuCtx::new(
            Box::new(Emu::with_moe_caps(vtcm as u32, 1, crate::CAPS_ALL)),
            NpuConfig {
                kc_max: 0,
                ..emu_cfg(1 << 30, 1, WFmt::W8, 0)
            },
        )
        .unwrap();
        // Constant rows rotate to sparse weights and certify at either width.
        let rows = MatRows {
            o: 32,
            k: 3072,
            data: vec![1.; 32 * 3072],
        };
        let lin = ctx
            .add_certified_w8a8("vtcm", &rows, 1536, true, false, 0)
            .unwrap()
            .unwrap();
        assert_eq!(
            lin.dense_fmt(),
            DenseWFmt::W8A8 {
                k_blk: 1024,
                fwht64: true,
                two_pass: false
            }
        );
    }

    #[test]
    fn certified_w8a8_swiglu_aligns_and_certifies_2pass() {
        let mut ctx = NpuCtx::new(
            Box::new(Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL)),
            NpuConfig {
                kc_max: 0,
                ..emu_cfg(1 << 30, 2, WFmt::W8, 0)
            },
        )
        .unwrap();
        let odd_rows = MatRows {
            o: 32,
            k: 2048,
            data: vec![0.02; 32 * 2048],
        };
        assert!(ctx
            .add_certified_w8a8_swiglu("odd", &odd_rows, 1024, true, true, 0)
            .unwrap()
            .is_none());
        let rows = MatRows {
            o: 64,
            k: 2048,
            data: (0..64 * 2048)
                .map(|i| ((i % 19) as f32 - 9.0) * 0.005)
                .collect(),
        };
        let lin = ctx
            .add_certified_w8a8_swiglu("swiglu", &rows, 1024, true, true, 0)
            .unwrap()
            .unwrap();
        assert_eq!(
            lin.dense_fmt(),
            DenseWFmt::W8A8 {
                k_blk: 1024,
                fwht64: true,
                two_pass: true
            }
        );
        assert!(lin.certified_shift().is_some());
    }

    #[test]
    fn image_column_slabs_preserve_certified_output() {
        let k = 512;
        let o = 96;
        let mut ctx = NpuCtx::new(
            Box::new(Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL)),
            NpuConfig {
                kc_max: 0,
                ..emu_cfg(1 << 26, 2, WFmt::W8, crate::w8a8_weight_bytes(32, 512, 512))
            },
        )
        .unwrap();
        let rows = MatRows {
            o,
            k,
            data: (0..k * o)
                .map(|i| (i % 127) as f32 * 0.001 - 0.062)
                .collect(),
        };
        let peak = AtomicUsize::new(0);
        let mut lin = ctx
            .place_linear_fmt(
                "image",
                o,
                k,
                DenseWFmt::W8A8 {
                    k_blk: 512,
                    fwht64: true,
                    two_pass: false,
                },
                Some(0),
                1,
                |dst, kc, chunk, ot, threads, cpus| {
                    pack_w8a8_rows_blob(
                        dst,
                        &rows,
                        k,
                        kc,
                        512,
                        false,
                        true,
                        chunk,
                        ot,
                        threads,
                        cpus,
                        Some(&peak),
                        None,
                    )
                },
            )
            .unwrap()
            .unwrap();
        lin.certify_image(peak.into_inner());
        assert_eq!(lin.blobs.len(), 3);
        assert!(lin.image_columns(0).is_none());
        let act = ctx.act(0, 0, 32, k, k).unwrap();
        for r in 0..32 {
            // SAFETY: each row is initialized once before any device read.
            assert!(unsafe { act.put_checked(r, 0, &rows.data[r * k..][..k]) });
        }
        let read = |l: &NpuLinear| {
            let out = ctx.run(l, &act).unwrap();
            let mut result = vec![0.; l.o * 32];
            for (i, row) in result.chunks_exact_mut(l.o).enumerate() {
                // SAFETY: the whole output is copied before the next submission.
                assert!(unsafe { out.row_checked(i, 0, row) });
            }
            result
        };
        let expected = read(&lin);
        lin.weight_outer = true;
        for i in 0..3 {
            let slab = lin.image_columns(i).unwrap();
            assert_eq!(slab.certified_shift(), lin.certified_shift());
            let actual = read(&slab);
            for (row, reference) in actual.chunks_exact(slab.o).zip(expected.chunks_exact(o)) {
                assert_eq!(row, &reference[i * slab.o..][..slab.o]);
            }
        }
    }

    #[test]
    fn certified_wide_emu_matches_exact_readout() {
        let mut ctx = NpuCtx::new(
            Box::new(Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL)),
            NpuConfig {
                kc_max: 0,
                ..emu_cfg(1 << 30, 2, WFmt::W8, 0)
            },
        )
        .unwrap();
        let mut rng = Rng(0xabcde1239876);
        let mut normal = || {
            (0..12)
                .map(|_| (rng.next_u64() >> 40) as f32 / 16777216.)
                .sum::<f32>()
                - 6.
        };
        for (k, blk) in [(3072, 1536), (4096, 1024)] {
            let o = 64;
            let rows = MatRows {
                o,
                k,
                data: (0..o * k).map(|_| normal() * 0.02).collect(),
            };
            let mut pack = |two_pass| {
                let lin = ctx
                    .add_certified_w8a8("normal", &rows, blk, true, two_pass, 0)
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    lin.dense_fmt(),
                    DenseWFmt::W8A8 {
                        k_blk: blk,
                        fwht64: true,
                        two_pass
                    }
                );
                lin
            };
            let exact = pack(false);
            let shifted = pack(true);
            assert!(matches!(shifted.certified_shift(), Some(6..=8)));
            let act = ctx.act(0, 0, 32, k, k).unwrap();
            for i in 0..32 {
                let x: Vec<_> = (0..k).map(|_| normal()).collect();
                // SAFETY: exclusive full row, before either submission.
                assert!(unsafe { act.put_checked(i, 0, &x) });
            }
            let run = |lin| {
                let out = ctx.run(lin, &act).unwrap();
                let mut y = vec![0.; 32 * o];
                for (i, row) in y.chunks_exact_mut(o).enumerate() {
                    // SAFETY: completed output copied before reuse.
                    assert!(unsafe { out.row_checked(i, 0, row) });
                }
                y
            };
            let a = run(&exact);
            let b = run(&shifted);
            let dot = |x: &[f32], y: &[f32]| {
                x.iter()
                    .zip(y)
                    .map(|(u, v)| f64::from(*u) * f64::from(*v))
                    .sum::<f64>()
            };
            for (x, y) in a.chunks_exact(o).zip(b.chunks_exact(o)) {
                let cos = dot(x, y) / (dot(x, x) * dot(y, y)).sqrt();
                assert!(cos >= 0.9999, "k={k} cosine={cos}");
            }
        }
    }

    #[test]
    #[expect(clippy::chunks_exact_to_as_chunks, clippy::needless_range_loop)]
    fn npu_ctx_w8a8_and_native_quant_linear_roundtrip() {
        let be = Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL);
        let cfg = NpuConfig {
            kc_max: 0,
            ..emu_cfg(1 << 30, 1, WFmt::W8, 0)
        };
        let mut ctx = NpuCtx::new(Box::new(be), cfg).expect("ctx");
        assert!(ctx.supports_w8a8());
        assert!(ctx.supports_batch());
        assert!(ctx.supports_gemm_native_quant());
        assert!(ctx.supports_hc_out_act());

        let (t, k, o) = (48usize, 512usize, 64usize);
        let mut r = Rng(0x2026_0503_cafe_beef);
        let sym = |rng: &mut Rng| (rng.next_u64() >> 40) as f32 / 16_777_216.0 * 2.0 - 1.0;
        let ws = 1.0f32 / (k as f32).sqrt();
        let w_data: Vec<f32> = (0..o * k).map(|_| sym(&mut r) * ws).collect();
        let rows = MatRows {
            o,
            k,
            data: w_data.clone(),
        };
        let lin_w8a8 = ctx
            .add_linear_w8a8_rows("proj_w8a8", &rows, 256, true, true)
            .expect("add w8a8")
            .expect("placed w8a8");
        assert_eq!(
            lin_w8a8.dense_fmt(),
            DenseWFmt::W8A8 {
                k_blk: 256,
                fwht64: true,
                two_pass: true,
            }
        );

        let x_rows: Vec<Vec<f32>> = (0..t)
            .map(|_| {
                (0..k)
                    .map(|kk| sym(&mut r) * if kk % 64 == 0 { 15.0 } else { 1.0 })
                    .collect()
            })
            .collect();
        let act = ctx.act(0, 0, t, k, lin_w8a8.kc).expect("act");
        for (m, row) in x_rows.iter().enumerate() {
            unsafe { act.put(m, 0, row) };
        }
        let out = ctx.run(&lin_w8a8, &act).expect("run w8a8");
        let mut got_row = vec![0f32; o];
        let (mut se, mut sr) = (0f64, 0f64);
        for m in 0..t {
            unsafe { out.row(m, 0, &mut got_row) };
            for n in 0..o {
                let mut ref_v = 0f64;
                for kk in 0..k {
                    ref_v += x_rows[m][kk] as f64 * w_data[n * k + kk] as f64;
                }
                se += (got_row[n] as f64 - ref_v).powi(2);
                sr += ref_v.powi(2);
            }
        }
        let rel = (se / sr).sqrt();
        assert!(rel < 0.02, "NpuCtx W8A8 rel RMSE {rel}");

        // Native Q4_K placement & execution via NpuCtx (including K-chunking kc = 256 < k = 512).
        let q4_bytes = crate::moe_matrix_bytes(crate::MOE_KIND_Q4K_8X8, o as u32, k as u32);
        let mut q4_packed = vec![0u8; q4_bytes];
        for blk in q4_packed.chunks_exact_mut(1152) {
            for j in 0..8 {
                let d = tiles::f32_to_half(0.002).to_le_bytes();
                blk[2 * j..2 * j + 2].copy_from_slice(&d);
            }
            for b in &mut blk[32..] {
                *b = (r.next_u64() & 0xff) as u8;
            }
        }
        let cfg_kc = NpuConfig {
            kc_max: 256,
            ..emu_cfg(1 << 30, 1, WFmt::W8, 0)
        };
        let mut ctx_kc = NpuCtx::new(
            Box::new(Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL)),
            cfg_kc,
        )
        .expect("ctx_kc");
        let lin_q4 = ctx_kc
            .add_linear_native_quant("proj_q4k", &q4_packed, o, k, DenseWFmt::Q4K)
            .expect("add q4k")
            .expect("placed q4k");
        assert_eq!(lin_q4.dense_fmt(), DenseWFmt::Q4K);
        assert_eq!(lin_q4.kc, 256);
        let act_q4 = ctx_kc.act(0, 0, t, k, lin_q4.kc).expect("act q4");
        for (m, row) in x_rows.iter().enumerate() {
            unsafe { act_q4.put(m, 0, row) };
        }
        let out_q4 = ctx_kc.run(&lin_q4, &act_q4).expect("run q4k");
        unsafe { out_q4.row(0, 0, &mut got_row) };
        assert!(got_row.iter().all(|v| v.is_finite()));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn pipelined_q8_records_match_scoped_pack_across_chunks_parts_and_permutation() {
        let cpus = sched::online_allowed_cpus();
        let pool = sched::Pool::new(&cpus[..cpus.len().min(3)], std::time::Duration::ZERO).unwrap();
        let (o, k) = (416, 2048);
        let mut rng = Rng(0x51d0_7273);
        let mut q8 = random_q8(&mut rng, o, k);
        let perm = random_perm(&mut rng, o);
        let rec = crate::w8a8_kblk_col_bytes(512);
        let make = || {
            NpuCtx::new(
                Box::new(Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL)),
                NpuConfig {
                    kc_max: 1024,
                    ..emu_cfg(1 << 30, 3, WFmt::W8, 18 * rec)
                },
            )
            .unwrap()
            .with_pack_cpus(pool.cpus())
        };
        let mut reference = make();
        let cfg = Some(wfmt::W8a8Config::safe_auto());
        let mut refs = Vec::new();
        let (_ctx, placed) = Q8PackBatch::load(Some(make()), true, |batch| {
            let batch = batch.as_mut().unwrap();
            let mut placed = Vec::new();
            for p in [None, Some(perm.as_slice())] {
                refs.push(
                    reference
                        .add_linear_q8_inner("reference", &q8, o, k, p, None, cfg, None)
                        .unwrap()
                        .unwrap(),
                );
                placed.push(
                    batch
                        .ctx
                        .add_linear_q8_inner("pipelined", &q8, o, k, p, None, cfg, batch.sender)?
                        .unwrap(),
                );
            }
            Ok(placed)
        })
        .unwrap();
        for (a, b) in refs.iter().zip(&placed) {
            assert_eq!(a.blobs.len(), 4);
            assert_eq!(a.blobs.len(), b.blobs.len());
            for (x, y) in a.blobs.iter().zip(&b.blobs) {
                assert_eq!(
                    (x.slot, x.off, x.chunk, x.ot0, x.nt),
                    (y.slot, y.off, y.chunk, y.ot0, y.nt)
                );
                let len = x.nt as usize * 2 * rec;
                assert_eq!(blob_bytes(x, len), blob_bytes(y, len));
            }
        }
        let last = q8.len() - 34;
        q8[last..last + 2].copy_from_slice(&0x7c00u16.to_le_bytes());
        let result = Q8PackBatch::load(Some(make()), true, |batch| {
            let batch = batch.as_mut().unwrap();
            batch
                .ctx
                .add_linear_q8_inner("bad", &q8, o, k, None, None, cfg, batch.sender)
        });
        assert!(matches!(result, Err(e) if e.contains("non-finite")));
    }

    #[test]
    fn w8a8_parallel_pack_matches_reference_and_hc_chain_rejects_w8a8() {
        let (o, k, k_blk) = (128usize, 512usize, 256usize);
        let mut r = Rng(0x5150_7788_1122_3344);
        let sym = |rng: &mut Rng| (rng.next_u64() >> 40) as f32 / 16_777_216.0 * 2.0 - 1.0;
        let w_data: Vec<f32> = (0..o * k).map(|_| sym(&mut r) * 0.1).collect();
        let rows = MatRows {
            o,
            k,
            data: w_data.clone(),
        };
        let fmt = DenseWFmt::W8A8 {
            k_blk: k_blk as u32,
            fwht64: true,
            two_pass: false,
        };
        let sb = fmt.strip_bytes(256);
        let mut ref_chunk0 = vec![0u8; crate::w8a8_weight_bytes(o as u32, 256, k_blk as u32)];
        let mut ref_chunk1 = vec![0u8; crate::w8a8_weight_bytes(o as u32, 256, k_blk as u32)];
        let mut c0_f32 = vec![0f32; o * 256];
        let mut c1_f32 = vec![0f32; o * 256];
        for row in 0..o {
            c0_f32[row * 256..(row + 1) * 256].copy_from_slice(&w_data[row * k..row * k + 256]);
            c1_f32[row * 256..(row + 1) * 256]
                .copy_from_slice(&w_data[row * k + 256..row * k + 512]);
        }
        wfmt::pack_w8a8_from_f32(&mut ref_chunk0, &c0_f32, o, 256, k_blk, true);
        wfmt::pack_w8a8_from_f32(&mut ref_chunk1, &c1_f32, o, 256, k_blk, true);

        // Multi-chunk (kc = 256), multi-part (2 strips per blob), parallel (4 workers)
        let cfg = NpuConfig {
            kc_max: 256,
            ..emu_cfg(1 << 30, 4, WFmt::W8, 2 * sb)
        };
        let mut ctx = NpuCtx::new(
            Box::new(Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL)),
            cfg,
        )
        .unwrap();
        let lin_w8a8 = ctx
            .add_linear_w8a8_rows("par_w8a8", &rows, k_blk as u32, true, false)
            .unwrap()
            .unwrap();
        assert_eq!(lin_w8a8.blobs.len(), 4);
        assert_eq!(ctx.stats().pack_threads, 2); // 2 strips per part => min(4, 2) = 2 workers
        let rec_b = crate::w8a8_kblk_col_bytes(k_blk as u32);
        for b in &lin_w8a8.blobs {
            let ref_c = if b.chunk == 0 {
                &ref_chunk0
            } else {
                &ref_chunk1
            };
            let off = b.ot0 as usize * rec_b;
            let len = b.nt as usize * rec_b;
            assert_eq!(
                blob_bytes(b, len),
                ref_c[off..off + len],
                "parallel W8A8 pack mismatch chunk={} ot0={}",
                b.chunk,
                b.ot0
            );
        }

        // Single-chunk W8A8 vs W8: verify `run_hc_chain`, `hc_chain_pre_gated`, and `shexp_chain`
        // reject W8A8 linears even though `self.cfg.weights == WFmt::W8`!
        let mut ctx1 = NpuCtx::new(
            Box::new(Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL)),
            NpuConfig {
                kc_max: 0,
                ..emu_cfg(1 << 30, 4, WFmt::W8, 0)
            },
        )
        .unwrap();
        let w8a8_dn = ctx1
            .add_linear_w8a8_rows("hc_dn_w8a8", &rows, k_blk as u32, true, false)
            .unwrap()
            .unwrap();
        assert_eq!(ctx1.stats().pack_threads, 4);
        let q8_up = random_q8(&mut r, 512, 128);
        let w8_up = ctx1
            .add_linear_w8_on_session("hc_up_w8", &q8_up, 512, 128, None, None)
            .unwrap()
            .unwrap();
        let act = ctx1.act(0, 0, 32, 512, 512).unwrap();
        let err_hc = ctx1.run_hc_chain(&w8a8_dn, &w8_up, &act, 0.25).unwrap_err();
        assert!(
            err_hc.contains("requires W8 weights"),
            "unexpected err: {err_hc}"
        );
        let err_pg = ctx1
            .hc_chain_pre_gated(&w8a8_dn, &w8_up, &act, 0.25)
            .unwrap_err();
        assert!(
            err_pg.contains("requires W8 weights"),
            "unexpected err: {err_pg}"
        );
        let q8_se_dn = random_q8(&mut r, 512, 64);
        let w8_se_dn = ctx1
            .add_linear_w8_on_session("se_dn_w8", &q8_se_dn, 512, 64, None, None)
            .unwrap()
            .unwrap();
        let err_se = ctx1.shexp_chain(&w8a8_dn, &w8_se_dn, &act).unwrap_err();
        assert!(
            err_se.contains("requires W8 weights"),
            "unexpected err: {err_se}"
        );

        // Verify Q8_0 `add_linear_q8_inner` promotes to W8A8 (with `perm`) and runs accurately!
        let q8_trunk = random_q8(&mut r, 64, 512);
        let perm = random_perm(&mut r, 64);
        let w8a8_cfg = wfmt::W8a8Config {
            mode: W8a8Mode::On,
            k_blk: 256,
            fwht64: true,
            two_pass: false,
        };
        let q8_w8a8_lin = ctx1
            .add_linear_q8_inner(
                "q8_trunk_w8a8",
                &q8_trunk,
                64,
                512,
                Some(&perm),
                None,
                Some(w8a8_cfg),
                None,
            )
            .unwrap()
            .unwrap();
        assert_eq!(
            q8_w8a8_lin.dense_fmt(),
            DenseWFmt::W8A8 {
                k_blk: 256,
                fwht64: true,
                two_pass: false,
            }
        );
        let q8_w8_lin = ctx1
            .add_linear_w8_on_session("q8_trunk_w8", &q8_trunk, 64, 512, Some(&perm), None)
            .unwrap()
            .unwrap();
        assert_eq!(q8_w8_lin.dense_fmt(), DenseWFmt::W8);
        let x_q8: Vec<f32> = (0..32 * 512)
            .map(|_| (r.below(2000) as f32 - 1000.0) * 1e-3)
            .collect();
        let act_q8 = ctx1.act(0, 0, 32, 512, 512).unwrap();
        for row in 0..32 {
            unsafe { act_q8.put(row, 0, &x_q8[row * 512..(row + 1) * 512]) };
        }
        let out_w8a8 = ctx1.run(&q8_w8a8_lin, &act_q8).unwrap();
        let mut y_w8a8 = vec![0f32; 32 * 64];
        for row in 0..32 {
            unsafe { out_w8a8.row(row, 0, &mut y_w8a8[row * 64..(row + 1) * 64]) };
        }
        let out_w8 = ctx1.run(&q8_w8_lin, &act_q8).unwrap();
        let mut y_w8 = vec![0f32; 32 * 64];
        for row in 0..32 {
            unsafe { out_w8.row(row, 0, &mut y_w8[row * 64..(row + 1) * 64]) };
        }
        let (mut se, mut sr) = (0f64, 0f64);
        for (&a, &b) in y_w8a8.iter().zip(y_w8.iter()) {
            se += ((a - b) as f64).powi(2);
            sr += (b as f64).powi(2);
        }
        let rel = (se / sr).sqrt();
        assert!(rel < 0.02, "Q8->W8A8 rel RMSE {rel}");

        // Verify safe 3-pass default-on helper (Q8 + WeightRows) + kill-switch + non-512 fallback.
        let q8_safe = ctx1
            .add_linear_q8_inner(
                "q8_safe_3pass",
                &q8_trunk,
                64,
                512,
                Some(&perm),
                None,
                Some(wfmt::parse_w8a8_env_default_safe(None)),
                None,
            )
            .unwrap()
            .unwrap();
        assert_eq!(
            q8_safe.dense_fmt(),
            DenseWFmt::W8A8 {
                k_blk: 512,
                fwht64: true,
                two_pass: false,
            }
        );
        let q8_killed = ctx1
            .add_linear_q8_inner(
                "q8_safe_killed",
                &q8_trunk,
                64,
                512,
                Some(&perm),
                None,
                Some(wfmt::parse_w8a8_env_default_safe(Some("off"))),
                None,
            )
            .unwrap()
            .unwrap();
        assert_eq!(q8_killed.dense_fmt(), DenseWFmt::W8);
        let rows_safe = ctx1
            .add_linear_rows_inner(
                "rows_safe_3pass",
                &rows,
                None,
                Some(wfmt::parse_w8a8_env_default_safe(None)),
                1,
            )
            .unwrap()
            .unwrap();
        assert_eq!(
            rows_safe.dense_fmt(),
            DenseWFmt::W8A8 {
                k_blk: 512,
                fwht64: true,
                two_pass: false,
            }
        );
        let rows_killed = ctx1
            .add_linear_rows_inner(
                "rows_safe_killed",
                &rows,
                None,
                Some(wfmt::parse_w8a8_env_default_safe(Some("0"))),
                1,
            )
            .unwrap()
            .unwrap();
        assert_eq!(rows_killed.dense_fmt(), DenseWFmt::W8);
        let q8_small_k = random_q8(&mut r, 64, 256);
        let q8_fallback = ctx1
            .add_linear_w8a8_safe_on_session("q8_fallback_k256", &q8_small_k, 64, 256, None, None)
            .unwrap()
            .unwrap();
        assert_eq!(q8_fallback.dense_fmt(), DenseWFmt::W8);
    }

    #[test]
    fn run_multi_blob_uses_single_op_batch_ioctl_bit_exact() {
        let (t, o, k) = (45usize, 128usize, 256usize);
        let mut r = Rng(0x1337_beef_cafe_4242);
        let q8 = random_q8(&mut r, o, k);
        let sb_w8 = WFmt::W8.strip_bytes(64);

        let cfg_seq = NpuConfig {
            kc_max: 64,
            ..emu_cfg(1 << 30, 2, WFmt::W8, 2 * sb_w8)
        };
        let mut ctx_seq = NpuCtx::new(Box::new(Emu::new(8 << 20, 1)), cfg_seq).unwrap();
        let mut ctx_bat = NpuCtx::new(
            Box::new(Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL)),
            cfg_seq,
        )
        .unwrap();
        let lin_seq = ctx_seq.add_linear("m", &q8, o, k, None).unwrap().unwrap();
        let lin_bat = ctx_bat.add_linear("m", &q8, o, k, None).unwrap().unwrap();
        assert_eq!(lin_seq.blobs.len(), 8); // 4 chunks x 2 parts
        assert_eq!(lin_bat.blobs.len(), 8);

        let x: Vec<f32> = (0..t * k)
            .map(|_| (r.below(2000) as f32 - 1000.0) * 1e-3)
            .collect();
        let act_seq = ctx_seq.act_zero_pad(0, 0, t, k, lin_seq.kc).unwrap();
        let act_bat = ctx_bat.act_zero_pad(0, 0, t, k, lin_bat.kc).unwrap();
        for row in 0..t {
            unsafe {
                act_seq.put(row, 0, &x[row * k..(row + 1) * k]);
                act_bat.put(row, 0, &x[row * k..(row + 1) * k]);
            }
        }
        let out_seq = ctx_seq.run(&lin_seq, &act_seq).unwrap();
        let out_bat = ctx_bat.run(&lin_bat, &act_bat).unwrap();
        assert_eq!(ctx_seq.stats().calls, 8, "unbatched runs 8 ioctls");
        assert_eq!(
            ctx_bat.stats().calls,
            1,
            "batched runs 1 OXN_OP_BATCH ioctl"
        );
        let mut y_seq = vec![0f32; t * o];
        let mut y_bat = vec![0f32; t * o];
        for row in 0..t {
            unsafe {
                out_seq.row(row, 0, &mut y_seq[row * o..(row + 1) * o]);
                out_bat.row(row, 0, &mut y_bat[row * o..(row + 1) * o]);
            }
        }
        assert_eq!(y_bat, y_seq, "multi-blob OXN_OP_BATCH must match bit-exact");

        // Also test multi-blob W8A8 batching (2 chunks x 2 parts = 4 blobs -> 1 batch ioctl).
        let fmt_w8a8 = DenseWFmt::W8A8 {
            k_blk: 128,
            fwht64: true,
            two_pass: false,
        };
        let sb_w8a8 = fmt_w8a8.strip_bytes(128);
        let sym = |rng: &mut Rng| (rng.next_u64() >> 40) as f32 / 16_777_216.0 * 2.0 - 1.0;
        let w_data: Vec<f32> = (0..o * k).map(|_| sym(&mut r) * 0.05).collect();
        let rows = MatRows { o, k, data: w_data };
        let cfg_w8a8 = NpuConfig {
            kc_max: 128,
            ..emu_cfg(1 << 30, 2, WFmt::W8, 2 * sb_w8a8)
        };
        let mut ctx_w8a8_seq = NpuCtx::new(
            Box::new(Emu::with_moe_caps(8 << 20, 1, crate::CAP_GEMM_W8A8)),
            cfg_w8a8,
        )
        .unwrap();
        let mut ctx_w8a8_bat = NpuCtx::new(
            Box::new(Emu::with_moe_caps(
                8 << 20,
                1,
                crate::CAP_GEMM_W8A8 | crate::CAP_BATCH,
            )),
            cfg_w8a8,
        )
        .unwrap();
        let lw_seq = ctx_w8a8_seq
            .add_linear_w8a8_rows("w8a8_m", &rows, 128, true, false)
            .unwrap()
            .unwrap();
        let lw_bat = ctx_w8a8_bat
            .add_linear_w8a8_rows("w8a8_m", &rows, 128, true, false)
            .unwrap()
            .unwrap();
        assert_eq!(lw_seq.blobs.len(), 4);
        assert_eq!(lw_bat.blobs.len(), 4);
        let aw_seq = ctx_w8a8_seq.act_zero_pad(0, 0, t, k, lw_seq.kc).unwrap();
        let aw_bat = ctx_w8a8_bat.act_zero_pad(0, 0, t, k, lw_bat.kc).unwrap();
        for row in 0..t {
            unsafe {
                aw_seq.put(row, 0, &x[row * k..(row + 1) * k]);
                aw_bat.put(row, 0, &x[row * k..(row + 1) * k]);
            }
        }
        let ow_seq = ctx_w8a8_seq.run(&lw_seq, &aw_seq).unwrap();
        let ow_bat = ctx_w8a8_bat.run(&lw_bat, &aw_bat).unwrap();
        assert_eq!(ctx_w8a8_seq.stats().calls, 4);
        assert_eq!(ctx_w8a8_bat.stats().calls, 1);
        for row in 0..t {
            unsafe {
                ow_seq.row(row, 0, &mut y_seq[row * o..(row + 1) * o]);
                ow_bat.row(row, 0, &mut y_bat[row * o..(row + 1) * o]);
            }
        }
        assert_eq!(y_bat, y_seq, "multi-blob W8A8 batch must match bit-exact");
    }

    #[test]
    fn hc_out_act_chained_batch_matches_unfused_exact_fp16() {
        let (t, embd, m_hc, m_se) = (45usize, 64usize, 32usize, 32usize);
        let k_hc = 4 * embd; // 256
        let o1 = 96usize;
        let o2 = 128usize;
        let mut r = Rng(0x2026_55aa_9876_fedc);

        let q8_hc_dn = random_q8(&mut r, m_hc, k_hc);
        let q8_hc_up = random_q8(&mut r, k_hc, m_hc);
        let q8_c1 = random_q8(&mut r, o1, embd);
        let q8_c2 = random_q8(&mut r, o2, embd);
        let q8_se_gu = random_q8(&mut r, 2 * m_se, embd);
        let q8_se_dn = random_q8(&mut r, embd, m_se);

        let cfg = NpuConfig {
            kc_max: 0,
            ..emu_cfg(1 << 30, 2, WFmt::W8, 0)
        };
        let mut ctx = NpuCtx::new(
            Box::new(Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL)),
            cfg,
        )
        .unwrap();
        let hc_dn = ctx
            .add_linear_w8_on_session("hc_dn", &q8_hc_dn, m_hc, k_hc, None, None)
            .unwrap()
            .unwrap();
        let hc_up = ctx
            .add_linear_w8_on_session("hc_up", &q8_hc_up, k_hc, m_hc, None, None)
            .unwrap()
            .unwrap();
        let c1 = ctx
            .add_linear_w8_on_session("c1", &q8_c1, o1, embd, None, None)
            .unwrap()
            .unwrap();
        let c2 = ctx
            .add_linear_w8_on_session("c2", &q8_c2, o2, embd, None, None)
            .unwrap()
            .unwrap();
        let se_gu = ctx
            .add_linear_w8_on_session("se_gu", &q8_se_gu, 2 * m_se, embd, None, None)
            .unwrap()
            .unwrap();
        let se_dn = ctx
            .add_linear_w8_on_session("se_dn", &q8_se_dn, embd, m_se, None, None)
            .unwrap()
            .unwrap();

        let x: Vec<f32> = (0..t * k_hc)
            .map(|_| (r.below(2000) as f32 - 1000.0) * 1e-3)
            .collect();
        let act0 = ctx.act_zero_pad(0, 0, t, k_hc, k_hc).unwrap();
        for row in 0..t {
            unsafe { act0.put(row, 0, &x[row * k_hc..(row + 1) * k_hc]) };
        }

        // Unfused reference: hc_chain_pre_gated -> CPU unpack -> CPU repack -> c1, c2, shexp_chain.
        let mid_ref_out = ctx.hc_chain_pre_gated(&hc_dn, &hc_up, &act0, 0.25).unwrap();
        let mut mid_ref = vec![0f32; t * embd];
        for row in 0..t {
            unsafe { mid_ref_out.row(row, 0, &mut mid_ref[row * embd..(row + 1) * embd]) };
        }
        let act1 = ctx.act_zero_pad(0, 1, t, embd, embd).unwrap();
        for row in 0..t {
            unsafe { act1.put(row, 0, &mid_ref[row * embd..(row + 1) * embd]) };
        }
        let y1_ref_out = ctx.run(&c1, &act1).unwrap();
        let mut y1_ref = vec![0f32; t * o1];
        for row in 0..t {
            unsafe { y1_ref_out.row(row, 0, &mut y1_ref[row * o1..(row + 1) * o1]) };
        }
        let y2_ref_out = ctx.run(&c2, &act1).unwrap();
        let mut y2_ref = vec![0f32; t * o2];
        for row in 0..t {
            unsafe { y2_ref_out.row(row, 0, &mut y2_ref[row * o2..(row + 1) * o2]) };
        }
        let yse_ref_out = ctx.shexp_chain(&se_gu, &se_dn, &act1).unwrap();
        let mut yse_ref = vec![0f32; t * embd];
        for row in 0..t {
            unsafe { yse_ref_out.row(row, 0, &mut yse_ref[row * embd..(row + 1) * embd]) };
        }

        // 1. Batched hc_chain (HC_F_PRE_GATED | HC_F_OUT_ACT) -> c1 in 1 OXN_OP_BATCH ioctl!
        let mid_buf = ctx.alloc_aux_buf(0, 64 << 10).unwrap();
        let mid_act = unsafe { NpuAct::from_raw_prepacked(mid_buf, 0, t, embd, embd).unwrap() };
        ctx.reset_step_stats();
        let (mid_out_b, y1_out_b) = ctx
            .run_hc_chain_and_linear(&hc_dn, &hc_up, &act0, 0.25, true, &c1, &mid_act)
            .unwrap();
        assert_eq!(
            ctx.stats().calls,
            1,
            "hc_chain -> c1 must use 1 batch ioctl"
        );
        let mut mid_got = vec![0f32; t * embd];
        let mut y1_got = vec![0f32; t * o1];
        for row in 0..t {
            unsafe {
                mid_out_b.row(row, 0, &mut mid_got[row * embd..(row + 1) * embd]);
                y1_out_b.row(row, 0, &mut y1_got[row * o1..(row + 1) * o1]);
            }
        }
        assert_eq!(mid_got, mid_ref, "HC_F_OUT_ACT mid must match bit-exact");
        assert_eq!(y1_got, y1_ref, "HC_F_OUT_ACT -> c1 must match bit-exact");

        // 2. Batched hc_chain -> (c1 + c2) in 1 OXN_OP_BATCH ioctl!
        ctx.reset_step_stats();
        let (mid_out_2, y1_out_2, y2_out_2) = ctx
            .run_hc_chain_and_two_linears(&hc_dn, &hc_up, &act0, 0.25, true, &c1, &c2, &mid_act)
            .unwrap();
        assert_eq!(
            ctx.stats().calls,
            1,
            "hc_chain -> (c1+c2) must use 1 batch ioctl"
        );
        let mut y2_got = vec![0f32; t * o2];
        for row in 0..t {
            unsafe {
                mid_out_2.row(row, 0, &mut mid_got[row * embd..(row + 1) * embd]);
                y1_out_2.row(row, 0, &mut y1_got[row * o1..(row + 1) * o1]);
                y2_out_2.row(row, 0, &mut y2_got[row * o2..(row + 1) * o2]);
            }
        }
        assert_eq!(mid_got, mid_ref);
        assert_eq!(y1_got, y1_ref);
        assert_eq!(y2_got, y2_ref);

        // 3. Batched hc_chain -> shexp_chain in 1 OXN_OP_BATCH ioctl!
        ctx.reset_step_stats();
        let (mid_out_se, yse_out_b) = ctx
            .run_hc_chain_and_shexp(&hc_dn, &hc_up, &act0, 0.25, true, &se_gu, &se_dn, &mid_act)
            .unwrap();
        assert_eq!(
            ctx.stats().calls,
            1,
            "hc_chain -> shexp_chain must use 1 batch ioctl"
        );
        let mut yse_got = vec![0f32; t * embd];
        for row in 0..t {
            unsafe {
                mid_out_se.row(row, 0, &mut mid_got[row * embd..(row + 1) * embd]);
                yse_out_b.row(row, 0, &mut yse_got[row * embd..(row + 1) * embd]);
            }
        }
        assert_eq!(mid_got, mid_ref);
        assert_eq!(yse_got, yse_ref);
    }

    struct ResmodeRecordingBackend {
        inner: Emu,
        events: std::sync::Arc<Mutex<Vec<(usize, bool)>>>,
    }

    impl Backend for ResmodeRecordingBackend {
        fn name(&self) -> &'static str {
            self.inner.name()
        }
        fn sessions(&self) -> usize {
            self.inner.sessions()
        }
        fn vtcm_bytes(&self) -> u32 {
            self.inner.vtcm_bytes()
        }
        fn alloc(&mut self, session: usize, bytes: usize) -> Result<Buf, String> {
            self.inner.alloc(session, bytes)
        }
        fn gemm(&mut self, session: usize, a: &GemmArgs) -> Result<GemmStats, String> {
            self.inner.gemm(session, a)
        }
        fn moe_ffn(&mut self, session: usize, a: &MoeFfnArgs) -> Result<GemmStats, String> {
            self.inner.moe_ffn(session, a)
        }
        fn supports_moe_ffn(&mut self) -> bool {
            self.inner.supports_moe_ffn()
        }
        fn supports_moe_ffn_slab(&mut self) -> bool {
            self.inner.supports_moe_ffn_slab()
        }
        fn supports_moe_ffn_q6k(&mut self) -> bool {
            self.inner.supports_moe_ffn_q6k()
        }
        fn hc_chain(&mut self, session: usize, a: &HcChainArgs) -> Result<GemmStats, String> {
            self.inner.hc_chain(session, a)
        }
        fn supports_hc_chain(&mut self) -> bool {
            self.inner.supports_hc_chain()
        }
        fn supports_hc_pre_gated(&mut self) -> bool {
            self.inner.supports_hc_pre_gated()
        }
        fn supports_hc_swiglu(&mut self) -> bool {
            self.inner.supports_hc_swiglu()
        }
        fn supports_gemm_native_quant(&mut self) -> bool {
            self.inner.supports_gemm_native_quant()
        }
        fn batch(&mut self, session: usize, a: &BatchArgs) -> Result<GemmStats, String> {
            self.inner.batch(session, a)
        }
        fn supports_batch(&mut self) -> bool {
            self.inner.supports_batch()
        }
        fn gemm_w8a8(&mut self, session: usize, a: &GemmW8a8Args) -> Result<GemmStats, String> {
            self.inner.gemm_w8a8(session, a)
        }
        fn supports_w8a8(&mut self) -> bool {
            self.inner.supports_w8a8()
        }
        fn supports_hc_out_act(&mut self) -> bool {
            self.inner.supports_hc_out_act()
        }
        fn set_resmode(&mut self, session: usize, hold: bool) -> Result<(), String> {
            self.inner.set_resmode(session, hold)?;
            self.events.lock().unwrap().push((session, hold));
            Ok(())
        }
        fn free_last(&mut self, buf: Buf) -> Result<(), String> {
            self.inner.free_last(buf)
        }
    }

    #[test]
    fn nano_epoch_excludes_mapping_changes_but_allows_distinct_pds() {
        let ctx = NpuCtx::new(
            Box::new(Emu::new(8 << 20, 3)),
            NpuConfig {
                act_bytes: 1 << 20,
                out_bytes: 1 << 20,
                ..emu_cfg(3 * (64 << 20), 1, WFmt::W8, 0)
            },
        )
        .unwrap();
        let gate = &ctx.backend;
        let pd = gate.pd[0].lock().unwrap();
        let lease = gate.epoch.read().unwrap();
        gate.state.lock().unwrap().nano_perop = true;
        assert!(gate.pd[0].try_lock().is_err());
        assert!(gate.pd[1].try_lock().is_ok());
        assert!(gate.epoch.try_read().is_ok());
        assert!(gate.epoch.try_write().is_err());
        drop(lease);
        drop(pd);
        assert!(gate.lock().is_ok());
    }

    #[test]
    fn nano_aux_releases_dense_once_and_expires_with_context() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let be = ResmodeRecordingBackend {
            inner: Emu::with_moe_caps(8 << 20, 3, crate::CAPS_ALL),
            events: events.clone(),
        };
        let cfg = NpuConfig {
            act_bytes: 1 << 20,
            out_bytes: 1 << 20,
            ..emu_cfg(3 * (64 << 20), 1, WFmt::W8, 0)
        };
        let mut ctx = NpuCtx::new(Box::new(be), cfg).unwrap();
        let aux = ctx.nano_aux().unwrap();
        let args = crate::NemoMxfp4Args::default();
        // The recording backend rejects the command after the resource transition.
        assert!(ctx.nemo_mxfp4_moe(&args).is_err());
        assert!(aux.run(0, &args).is_err());
        assert_eq!(*events.lock().unwrap(), [(0, true)]);
        for pd in [1, 1, 2, 2] {
            assert!(aux.run(pd, &args).is_err());
        }
        assert_eq!(*events.lock().unwrap(), [(0, true), (0, false)]);
        drop(ctx);
        assert!(aux.failed());
        assert_eq!(aux.run(1, &args).unwrap_err(), "closed Nano context");
    }

    #[test]
    fn multi_session_hold_handoff_switches_once_per_session_and_releases_on_drop() {
        let events = std::sync::Arc::new(Mutex::new(Vec::<(usize, bool)>::new()));
        let be = ResmodeRecordingBackend {
            inner: Emu::with_moe_caps(8 << 20, 3, crate::CAPS_ALL),
            events: std::sync::Arc::clone(&events),
        };
        let cfg = NpuConfig {
            kc_max: 0,
            act_bytes: 1 << 20,
            out_bytes: 1 << 20,
            ..emu_cfg(3 * (64 << 20), 1, WFmt::W8, 0)
        };
        let mut r = Rng(0x5600_1234_abcd_ef01);
        let q8 = random_q8(&mut r, 64, 64);
        let q8_dn = random_q8(&mut r, 32, 128);
        let q8_up = random_q8(&mut r, 128, 32);
        {
            let mut ctx = NpuCtx::new(Box::new(be), cfg).unwrap();
            let mut lins = Vec::new();
            let mut hcs = Vec::new();
            for s in 0..3 {
                let lin = ctx
                    .add_linear_w8_on_session(&format!("s{s}.lin"), &q8, 64, 64, None, Some(s))
                    .unwrap()
                    .unwrap();
                assert_eq!(lin.session, s);
                let dn = ctx
                    .add_linear_w8_on_session(&format!("s{s}.dn"), &q8_dn, 32, 128, None, Some(s))
                    .unwrap()
                    .unwrap();
                let up = ctx
                    .add_linear_w8_on_session(&format!("s{s}.up"), &q8_up, 128, 32, None, Some(s))
                    .unwrap()
                    .unwrap();
                assert_eq!((dn.session, up.session), (s, s));
                lins.push(lin);
                hcs.push((dn, up));
            }
            assert!(
                events.lock().unwrap().is_empty(),
                "placement must not touch resmode"
            );

            // Contiguous execution: 10 ops on s0 -> 10 ops on s1 -> 10 ops on s2 (30 ops total).
            for s in 0..3 {
                let act64 = ctx.act(s, 0, 32, 64, 64).unwrap();
                let act128 = ctx.act(s, 1, 32, 128, 128).unwrap();
                for i in 0..10 {
                    if i % 2 == 0 {
                        let _ = ctx.run(&lins[s], &act64).unwrap();
                    } else {
                        let _ = ctx
                            .run_hc_chain(&hcs[s].0, &hcs[s].1, &act128, 0.25)
                            .unwrap();
                    }
                }
            }
            assert_eq!(
                *events.lock().unwrap(),
                vec![(0, true), (0, false), (1, true), (1, false), (2, true)],
                "30 contiguous ops across 3 sessions must issue only 3 HOLD acquisitions"
            );
        }
        assert_eq!(
            *events.lock().unwrap(),
            vec![
                (0, true),
                (0, false),
                (1, true),
                (1, false),
                (2, true),
                (2, false),
            ],
            "dropping NpuCtx must release the active HOLD session back to PEROP"
        );

        // Single-session contexts must NOT issue any OXN_OP_RESMODE calls (already HOLD at START).
        let events1 = std::sync::Arc::new(Mutex::new(Vec::<(usize, bool)>::new()));
        let be1 = ResmodeRecordingBackend {
            inner: Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL),
            events: std::sync::Arc::clone(&events1),
        };
        {
            let mut ctx1 = NpuCtx::new(Box::new(be1), cfg).unwrap();
            let lin = ctx1
                .add_linear_w8_on_session("s0.lin", &q8, 64, 64, None, None)
                .unwrap()
                .unwrap();
            let act = ctx1.act(0, 0, 32, 64, 64).unwrap();
            for _ in 0..5 {
                let _ = ctx1.run(&lin, &act).unwrap();
            }
        }
        assert!(
            events1.lock().unwrap().is_empty(),
            "single-session NpuCtx must never call set_resmode"
        );
    }

    #[test]
    fn contiguous_fallback_packs_session_zero_before_session_one() {
        let mut r = Rng(0x2026_0560_1111_2222);
        let (o, k) = (64usize, 64usize);
        let q8 = random_q8(&mut r, o, k);
        let lin_bytes = WFmt::W8.strip_bytes(k) * (o / 32);
        // Exactly 2 linears fit per session cap; 6 linears across 3 sessions must pack
        // contiguously: [0, 0, 1, 1, 2, 2], NOT round-robin [0, 1, 2, 0, 1, 2].
        let cfg = NpuConfig {
            kc_max: 0,
            act_bytes: 1 << 20,
            out_bytes: 1 << 20,
            ..emu_cfg(3 * (2 * lin_bytes), 1, WFmt::W8, 0)
        };
        let mut ctx = NpuCtx::new(Box::new(Emu::new(8 << 20, 3)), cfg).unwrap();
        let mut got_sessions = Vec::new();
        for i in 0..6 {
            let lin = ctx
                .add_linear_on_session(&format!("l{i}"), &q8, o, k, None, Some(0))
                .unwrap()
                .unwrap();
            got_sessions.push(lin.session);
        }
        assert_eq!(got_sessions, vec![0, 0, 1, 1, 2, 2]);

        // Verify LIFO aux buffer rollback reclaims top slots cleanly.
        let b0 = ctx.alloc_aux_buf(0, 4096).unwrap();
        let b1 = ctx.alloc_aux_buf(0, 8192).unwrap();
        assert_eq!(b1.slot, b0.slot + 1);
        ctx.free_aux_buf(b1).unwrap();
        ctx.free_aux_buf(b0).unwrap();
        let b_reused = ctx.alloc_aux_buf(0, 4096).unwrap();
        assert_eq!(b_reused.slot, b0.slot);
    }

    #[test]
    fn run_swiglu_and_down_matches_unfused_single_and_kchunked() {
        let mut r = Rng(0x2026_0512_9999_1234);
        // Test K-chunked down (down.k = 128, kc = 64 -> 2 chunks) and single-chunk gate_up (k = 64, o = 256).
        let (t, k, ff) = (40usize, 64usize, 128usize);
        let o_gu = 2 * ff;
        let q8_gu = random_q8(&mut r, o_gu, k);
        let q8_dn = random_q8(&mut r, k, ff);
        let cfg = NpuConfig {
            kc_max: 64, // forces down into 2 K-chunks of 64 while gate_up stays 1 chunk of 64
            act_bytes: 1 << 20,
            out_bytes: 1 << 20,
            ..emu_cfg(8 << 20, 1, WFmt::W8, 0)
        };
        let mut ctx = NpuCtx::new(
            Box::new(Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL)),
            cfg,
        )
        .unwrap();
        assert!(ctx.supports_gemm_swiglu());
        assert!(ctx.supports_moe_ffn_gather_rows());

        let lin_gu = ctx
            .add_linear("gate_up", &q8_gu, o_gu, k, None)
            .unwrap()
            .unwrap();
        let lin_dn = ctx
            .add_linear("down", &q8_dn, k, ff, None)
            .unwrap()
            .unwrap();
        assert_eq!(lin_gu.k, lin_gu.kc);
        assert_eq!(lin_dn.k / lin_dn.kc, 2);

        let x_f32: Vec<f32> = (0..t * k)
            .map(|_| (r.below(2000) as f32 - 1000.0) * 4e-4)
            .collect();
        let x_act = ctx.act_zero_pad(0, 0, t, k, k).unwrap();
        for m in 0..t {
            unsafe { x_act.put(m, 0, &x_f32[m * k..(m + 1) * k]) };
        }

        // Reference unfused: run gate_up -> unpack -> SwiGLU -> pack mid_act -> run down.
        let gu_out = ctx.run(&lin_gu, &x_act).unwrap();
        let mut gu_row = vec![0f32; o_gu];
        let mut h_f32 = vec![0f32; t * ff];
        for m in 0..t {
            unsafe { gu_out.row(m, 0, &mut gu_row) };
            for j in 0..(ff / 32) {
                for col in 0..32 {
                    let g = gu_row[(2 * j) * 32 + col];
                    let u = gu_row[(2 * j + 1) * 32 + col];
                    h_f32[m * ff + j * 32 + col] = (g / (1.0f32 + (-g).exp())) * u;
                }
            }
        }
        let h_ref_act = ctx.act_zero_pad(0, 1, t, lin_dn.k, lin_dn.kc).unwrap();
        for m in 0..t {
            unsafe { h_ref_act.put(m, 0, &h_f32[m * ff..(m + 1) * ff]) };
        }
        let dn_ref_out = ctx.run(&lin_dn, &h_ref_act).unwrap();
        let mut ref_rows = vec![0f32; t * k];
        for m in 0..t {
            unsafe { dn_ref_out.row(m, 0, &mut ref_rows[m * k..(m + 1) * k]) };
        }

        // Fused single-ioctl OXN_OP_BATCH: GF_SWIGLU -> down!
        let mid_act = ctx.act_zero_pad(0, 1, t, lin_dn.k, lin_dn.kc).unwrap();
        let calls_before = ctx.stats().calls;
        let fused_out = ctx
            .run_swiglu_and_down(&lin_gu, &lin_dn, &x_act, &mid_act)
            .unwrap();
        assert_eq!(
            ctx.stats().calls - calls_before,
            1,
            "run_swiglu_and_down must execute in a single OXN_OP_BATCH ioctl"
        );
        let mut got_rows = vec![0f32; t * k];
        for m in 0..t {
            unsafe { fused_out.row(m, 0, &mut got_rows[m * k..(m + 1) * k]) };
        }
        assert_eq!(
            ref_rows, got_rows,
            "fused swiglu+down must match unfused bit-exact"
        );
    }

    #[test]
    fn swiglu_aligned_split_avoids_chunk_straddle_and_shares_batch_cmd_slot() {
        // K = 128, FF = 384 (3 K-chunks of dn_kc = 128 -> chunk_nt = (2*128)/32 = 8 tiles).
        // gate+up has O = 768 -> 24 output tiles. W8 strip at K = 128 is 4 * 1088 = 4352 B.
        // Pick max_blob = 19 * 4352 (fits 19 tiles unaligned -> splits [0..19, 19..24], which
        // straddles chunk 2 [16..24]!). With part_align_nt = 8, splits align cleanly to
        // [0..16, 16..24] so every down K-chunk stays inside a single gate+up blob!
        let (t, k, ff) = (32usize, 128usize, 384usize);
        let strip = DenseWFmt::W8.strip_bytes(k);
        let max_blob = 19 * strip;
        let emu = Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL);
        let mut ctx = NpuCtx::new(
            Box::new(emu),
            NpuConfig {
                kc_max: 128,
                max_blob_bytes: max_blob,
                act_bytes: 4 << 20,
                out_bytes: 4 << 20,
                ..emu_cfg(256 << 20, 1, WFmt::W8, 0)
            },
        )
        .unwrap();
        // Pre-allocate shared batch cmd buf and verify reuse returns the exact same slot.
        let cmd0 = ctx.alloc_batch_cmd_buf(0).unwrap();
        let cmd1 = ctx.alloc_batch_cmd_buf(0).unwrap();
        assert_eq!(cmd0.slot, cmd1.slot);

        let mut r = Rng(0x2026_0513_cafe_1234);
        let o_gu = 2 * ff;
        let q8_gu = random_q8(&mut r, o_gu, k);
        let q8_dn = random_q8(&mut r, k, ff);

        struct Q8Rows<'a> {
            q8: &'a [u8],
            o: usize,
            k: usize,
        }
        impl WeightRows for Q8Rows<'_> {
            fn shape(&self) -> (usize, usize) {
                (self.o, self.k)
            }
            #[expect(clippy::chunks_exact_to_as_chunks)]
            fn read_row(&self, row: usize, dst: &mut [f32]) -> Result<(), String> {
                let nb = self.k / 32;
                for (i, out) in dst.chunks_exact_mut(32).enumerate() {
                    let b = &self.q8[(row * nb + i) * 34..][..34];
                    let d = tiles::half_to_f32(u16::from_le_bytes([b[0], b[1]]));
                    for (v, &q) in out.iter_mut().zip(&b[2..]) {
                        *v = d * (q as i8) as f32;
                    }
                }
                Ok(())
            }
        }

        let gu_rows = Q8Rows {
            q8: &q8_gu,
            o: o_gu,
            k,
        };
        let dn_rows = Q8Rows {
            q8: &q8_dn,
            o: k,
            k: ff,
        };
        // Unaligned split produces [0..19, 19..24] (straddles [16..24]).
        let unaligned = ctx
            .add_linear_rows_w8_on_session("gu_unaligned", &gu_rows, Some(0))
            .unwrap()
            .unwrap();
        assert_eq!(
            unaligned
                .blobs
                .iter()
                .map(|b| (b.ot0, b.nt))
                .collect::<Vec<_>>(),
            vec![(0, 19), (19, 5)]
        );

        // Aligned split with part_align_nt = 8 produces [0..16, 16..24]!
        let lin_gu = ctx
            .add_linear_rows_w8_on_session_aligned("gu_aligned", &gu_rows, Some(0), 8)
            .unwrap()
            .unwrap();
        assert_eq!(
            lin_gu
                .blobs
                .iter()
                .map(|b| (b.ot0, b.nt))
                .collect::<Vec<_>>(),
            vec![(0, 16), (16, 8)]
        );
        let lin_dn = ctx
            .add_linear_rows_w8_on_session("dn", &dn_rows, Some(0))
            .unwrap()
            .unwrap();
        assert_eq!(lin_dn.kc, 128);
        assert_eq!(lin_dn.k / lin_dn.kc, 3);

        // Execute `run_swiglu_and_down` end-to-end on the aligned multi-blob W8 pair!
        let x_f32: Vec<f32> = (0..t * k)
            .map(|_| (r.below(2000) as f32 - 1000.0) * 4e-4)
            .collect();
        let x_act = ctx.act_zero_pad(0, 0, t, lin_gu.k, lin_gu.kc).unwrap();
        for m in 0..t {
            unsafe { x_act.put(m, 0, &x_f32[m * k..(m + 1) * k]) };
        }
        let mid_act = ctx.act_zero_pad(0, 1, t, lin_dn.k, lin_dn.kc).unwrap();
        let out = ctx
            .run_swiglu_and_down(&lin_gu, &lin_dn, &x_act, &mid_act)
            .unwrap();
        let mut row = vec![0f32; k];
        unsafe { out.row(0, 0, &mut row) };
        assert!(row.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn run_swiglu_and_down_multi_ffn_matches_materialized_chunks() {
        for t in [64, 544] {
            let (k, ff) = (128, 384);
            let fmt = DenseWFmt::W8A8 {
                k_blk: 64,
                fwht64: true,
                two_pass: true,
            };
            let mut ctx = NpuCtx::new(
                Box::new(Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL)),
                NpuConfig {
                    kc_max: k,
                    max_blob_bytes: 8 * fmt.strip_bytes(k),
                    act_bytes: 1 << 20,
                    out_bytes: 1 << 20,
                    ..emu_cfg(64 << 20, 1, WFmt::W8, 0)
                },
            )
            .unwrap();
            let rows = |o, k| MatRows {
                o,
                k,
                data: (0..o * k)
                    .map(|i| ((i * 19 % 73) as f32 - 36.) * 0.003)
                    .collect(),
            };
            let gu = ctx
                .add_linear_w8a8_rows_on_session_aligned(
                    "gu",
                    &rows(2 * ff, k),
                    64,
                    true,
                    true,
                    Some(0),
                    8,
                )
                .unwrap()
                .unwrap();
            let dn = ctx
                .add_linear_w8a8_rows_on_session("down", &rows(k, ff), 64, true, true, Some(0))
                .unwrap()
                .unwrap();
            let x = ctx.act_zero_pad(0, 0, t, k, k).unwrap();
            let mid = ctx.act_zero_pad(0, 1, t, ff, k).unwrap();
            let input = rows(t, k);
            for (m, row) in input.data.chunks_exact(k).enumerate() {
                // SAFETY: exclusive complete row in the allocated activation.
                unsafe { x.put(m, 0, row) };
            }
            let run = |ctx: &NpuCtx| {
                let out = ctx.run_swiglu_and_down(&gu, &dn, &x, &mid).unwrap();
                let mut values = vec![0.; t * k];
                for (m, row) in values.chunks_exact_mut(k).enumerate() {
                    // SAFETY: the synchronous submission has completed.
                    unsafe { out.row(m, 0, row) };
                }
                values
            };
            ctx.vtcm_ffn = false;
            let reference = run(&ctx);
            assert!(reference.iter().any(|&v| v != 0.));
            ctx.vtcm_ffn = true;
            let before = ctx.stats().calls;
            assert_eq!(run(&ctx), reference);
            assert_eq!(ctx.stats().calls - before, 1);
            let batch = ctx.backend.lock().unwrap().last_batch.unwrap();
            assert_eq!(
                (batch.flags, batch.count),
                (crate::BATCH_F_MULTI_FFN, if t == 64 { 6 } else { 12 })
            );
        }
    }
    #[test]
    fn run_swiglu_and_down_w8a8_single_batch_matches_ref_and_gates_caps() {
        let (t, k, ff) = (64usize, 128usize, 128usize);
        let o_gu = 2 * ff;
        let emu = Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL);
        let mut ctx = NpuCtx::new(
            Box::new(emu),
            NpuConfig {
                kc_max: 0,
                act_bytes: 4 << 20,
                out_bytes: 4 << 20,
                ..emu_cfg(256 << 20, 1, WFmt::W8, 0)
            },
        )
        .unwrap();
        assert!(ctx.supports_w8a8_swiglu());

        let mut r = Rng(0x11b0_beef_9911);
        let w_gate: Vec<f32> = (0..ff * k)
            .map(|_| (r.below(2000) as f32 - 1000.0) * 3e-4)
            .collect();
        let w_up: Vec<f32> = (0..ff * k)
            .map(|_| (r.below(2000) as f32 - 1000.0) * 3e-4)
            .collect();
        let w_dn: Vec<f32> = (0..k * ff)
            .map(|_| (r.below(2000) as f32 - 1000.0) * 3e-4)
            .collect();
        let mut w_inter = vec![0f32; o_gu * k];
        for p in 0..(ff / 32) {
            for rr in 0..32 {
                let s = (p * 32 + rr) * k;
                let dg = ((2 * p) * 32 + rr) * k;
                let du = ((2 * p + 1) * 32 + rr) * k;
                w_inter[dg..dg + k].copy_from_slice(&w_gate[s..s + k]);
                w_inter[du..du + k].copy_from_slice(&w_up[s..s + k]);
            }
        }

        struct F32Rows<'a> {
            data: &'a [f32],
            o: usize,
            k: usize,
        }
        impl WeightRows for F32Rows<'_> {
            fn shape(&self) -> (usize, usize) {
                (self.o, self.k)
            }
            fn read_row(&self, row: usize, dst: &mut [f32]) -> Result<(), String> {
                dst.copy_from_slice(&self.data[row * self.k..(row + 1) * self.k]);
                Ok(())
            }
        }

        let gu_rows = F32Rows {
            data: &w_inter,
            o: o_gu,
            k,
        };
        let dn_rows = F32Rows {
            data: &w_dn,
            o: k,
            k: ff,
        };
        let lin_gu = ctx
            .add_linear_w8a8_rows_on_session("gu_w8a8", &gu_rows, 64, true, true, Some(0))
            .unwrap()
            .unwrap();
        let lin_dn = ctx
            .add_linear_w8a8_rows_on_session("dn_w8a8", &dn_rows, 64, true, true, Some(0))
            .unwrap()
            .unwrap();

        let x_f32: Vec<f32> = (0..t * k)
            .map(|_| (r.below(2000) as f32 - 1000.0) * 5e-4)
            .collect();
        let x_act = ctx.act_zero_pad(0, 0, t, k, k).unwrap();
        for m in 0..t {
            unsafe { x_act.put(m, 0, &x_f32[m * k..(m + 1) * k]) };
        }
        let mid_act = ctx.act_zero_pad(0, 1, t, ff, ff).unwrap();
        let calls_before = ctx.stats().calls;
        let out = ctx
            .run_swiglu_and_down(&lin_gu, &lin_dn, &x_act, &mid_act)
            .unwrap();
        assert_eq!(ctx.stats().calls - calls_before, 1);

        let mut got = vec![0f32; t * k];
        for m in 0..t {
            unsafe { out.row(m, 0, &mut got[m * k..(m + 1) * k]) };
        }
        let mut dot = 0f64;
        let mut g2 = 0f64;
        let mut r2 = 0f64;
        for m in 0..t {
            let mut h = vec![0f64; ff];
            for j in 0..ff {
                let (mut gv, mut uv) = (0f64, 0f64);
                for kk in 0..k {
                    let xv = tiles::half_to_f32(tiles::f32_to_half(x_f32[m * k + kk])) as f64;
                    gv += xv * w_gate[j * k + kk] as f64;
                    uv += xv * w_up[j * k + kk] as f64;
                }
                h[j] = (gv / (1.0 + (-gv).exp())) * uv;
            }
            for o_i in 0..k {
                let mut ref_v = 0f64;
                for j in 0..ff {
                    ref_v += h[j] * w_dn[o_i * ff + j] as f64;
                }
                let gv = got[m * k + o_i] as f64;
                dot += gv * ref_v;
                g2 += gv * gv;
                r2 += ref_v * ref_v;
            }
        }
        let cos = dot / (g2 * r2).sqrt();
        assert!(cos > 0.998, "W8A8 fused FFN cos={cos:.6} too low");

        // Legacy backend without CAP_W8A8_SWIGLU must reject cleanly.
        let leg_emu = Emu::with_moe_caps(8 << 20, 1, crate::CAP_GEMM_W8A8 | crate::CAP_BATCH);
        let mut leg_ctx = NpuCtx::new(
            Box::new(leg_emu),
            NpuConfig {
                kc_max: 0,
                act_bytes: 4 << 20,
                out_bytes: 4 << 20,
                ..emu_cfg(256 << 20, 1, WFmt::W8, 0)
            },
        )
        .unwrap();
        assert!(!leg_ctx.supports_w8a8_swiglu());
        let l_gu = leg_ctx
            .add_linear_w8a8_rows_on_session("gu_w8a8", &gu_rows, 64, true, true, Some(0))
            .unwrap()
            .unwrap();
        let l_dn = leg_ctx
            .add_linear_w8a8_rows_on_session("dn_w8a8", &dn_rows, 64, true, true, Some(0))
            .unwrap()
            .unwrap();
        let lx = leg_ctx.act_zero_pad(0, 0, t, k, k).unwrap();
        let lm = leg_ctx.act_zero_pad(0, 1, t, ff, ff).unwrap();
        assert!(leg_ctx.run_swiglu_and_down(&l_gu, &l_dn, &lx, &lm).is_err());
    }

    #[test]
    fn weight_slots_leave_batch_and_spare() {
        let mut ctx = emu_ctx(512 << 20, 1);
        assert_eq!(ctx.weight_slot_limit, 27);
        assert!(ctx.weight_slot_limit + 3 + 1 < crate::MAX_SLOTS);
        for _ in 0..ctx.weight_slot_limit {
            let buf = ctx.alloc_aux_buf(0, 4096).unwrap();
            ctx.sess[0].weights.push(WeightBuf { buf, used: buf.len });
        }
        assert!(ctx
            .add_linear("limited", &[0; 34 * 32], 32, 32, None)
            .unwrap()
            .is_none());
        assert_eq!(ctx.sess[0].weights.len(), 27);
        assert_eq!(ctx.stats().cpu_linears, 1);
        assert_eq!(ctx.alloc_batch_cmd_buf(0).unwrap().slot, 30);
    }

    #[test]
    fn slab_failure_before_second_chunk_preserves_first_chunk_space() {
        let mut ctx = emu_ctx(512 << 20, 1);
        let mut be = ctx.backend.lock().unwrap();
        let buf = be.be.alloc(0, 4096).unwrap();
        ctx.sess[0].weights.push(WeightBuf { buf, used: 0 });
        // Force all subsequent slab requests to fail inside the emulator.
        for _ in 4..crate::MAX_SLOTS {
            be.be.alloc(0, 4096).unwrap();
        }
        drop(be);
        assert!(ctx
            .add_linear("large", &[0; 34 * 32 * 4], 32, 128, None)
            .unwrap()
            .is_none());
        assert_eq!(ctx.sess[0].weights[0].used, 0);
        assert_eq!(ctx.stats().cpu_linears, 1);
        assert!(ctx
            .add_linear("small", &[0; 34 * 32], 32, 32, None)
            .unwrap()
            .is_some());
    }

    #[test]
    fn v0518_best_fit_slab_packing_and_ns1_non_latching_slab_floor() {
        use std::sync::{Arc, Mutex};

        // 1. Best-fit slab packing: when slab 0 has larger free slack (e.g. 16 MiB free) and
        //    slab 1 has tighter free slack (e.g. 4 MiB free), a 2 MiB blob MUST pick slab 1
        //    instead of first-fit slab 0, leaving slab 0 contiguous for a later 12 MiB blob!
        let mut ctx = NpuCtx::new(
            Box::new(Emu::new(8 << 20, 1)),
            NpuConfig {
                budget_bytes: 512 << 20,
                kc_max: 0,
                max_blob_bytes: 32 << 20,
                act_bytes: 4 << 20,
                out_bytes: 4 << 20,
                ..emu_cfg(512 << 20, 1, WFmt::W8, 0)
            },
        )
        .unwrap();
        // Pre-seed two 32 MiB weight slabs on session 0: slab 0 with 16 MiB free, slab 1 with 4 MiB free.
        {
            let mut be = ctx.backend.lock().unwrap();
            let b0 = be.be.alloc(0, 32 << 20).unwrap();
            let b1 = be.be.alloc(0, 32 << 20).unwrap();
            ctx.sess[0].weights.push(WeightBuf {
                buf: b0,
                used: 16 << 20,
            });
            ctx.sess[0].weights.push(WeightBuf {
                buf: b1,
                used: 28 << 20,
            });
        }
        let slot1 = ctx.sess[0].weights[1].buf.slot;
        // Pack a small ~1 MiB W8 linear (`O=512, K=2048`): best-fit MUST choose slab 1 (`slot1`)!
        let q8_small = vec![0u8; 512 * (2048 / 32) * 34];
        let lin_small = ctx
            .add_linear("bf_small", &q8_small, 512, 2048, None)
            .unwrap()
            .unwrap();
        assert_eq!(
            lin_small.blobs[0].slot, slot1,
            "best-fit packing must choose tighter slab 1 to preserve slab 0's contiguous space"
        );

        // 2. Non-latching slab floor on `ns == 1`: a transient single-slab failure that forces
        //    one slab down to `32 MiB` MUST NOT permanently latch `weight_slab_bytes < 64 MiB`!
        struct TransientFailBackend {
            inner: Emu,
            allocs: Arc<Mutex<Vec<(usize, bool)>>>,
            fail_once_128: bool,
            fail_once_64: bool,
        }
        impl Backend for TransientFailBackend {
            fn name(&self) -> &'static str {
                "transient-fail"
            }
            fn sessions(&self) -> usize {
                1
            }
            fn vtcm_bytes(&self) -> u32 {
                self.inner.vtcm_bytes()
            }
            fn alloc(&mut self, s: usize, n: usize) -> Result<Buf, String> {
                if n == (128 << 20) && self.fail_once_128 {
                    self.fail_once_128 = false;
                    self.allocs.lock().unwrap().push((n, false));
                    return Err("transient 128M fail".into());
                }
                if n == (64 << 20) && self.fail_once_64 {
                    self.fail_once_64 = false;
                    self.allocs.lock().unwrap().push((n, false));
                    return Err("transient 64M fail".into());
                }
                let b = self.inner.alloc(s, n)?;
                if n >= (16 << 20) {
                    self.allocs.lock().unwrap().push((n, true));
                }
                Ok(b)
            }
            fn gemm(&mut self, s: usize, a: &GemmArgs) -> Result<GemmStats, String> {
                self.inner.gemm(s, a)
            }
        }
        let allocs = Arc::new(Mutex::new(Vec::new()));
        let be = TransientFailBackend {
            inner: Emu::new(8 << 20, 1),
            allocs: Arc::clone(&allocs),
            fail_once_128: true,
            fail_once_64: true,
        };
        let mut ctx2 = NpuCtx::new(
            Box::new(be),
            NpuConfig {
                budget_bytes: 512 << 20,
                kc_max: 0,
                max_blob_bytes: 128 << 20,
                act_bytes: 4 << 20,
                out_bytes: 4 << 20,
                ..emu_cfg(512 << 20, 1, WFmt::W8, 0)
            },
        )
        .unwrap();
        // First linear forces transient step-down 128M (fail) -> 64M (fail) -> 32M (ok).
        let q8_big = vec![0u8; 2048 * (8192 / 32) * 34]; // ~16.5 MiB packed W8
        let _ = ctx2
            .add_linear("t1", &q8_big, 2048, 8192, None)
            .unwrap()
            .unwrap();
        // Second linear overflows the 32 MiB slab -> must retry `64 MiB` (NOT stay latched at 32 MiB)!
        let _ = ctx2
            .add_linear("t2", &q8_big, 2048, 8192, None)
            .unwrap()
            .unwrap();
        let log = allocs.lock().unwrap().clone();
        assert_eq!(
            log,
            vec![
                (128 << 20, false),
                (64 << 20, false),
                (32 << 20, true),
                (64 << 20, true),
            ],
            "ns==1 must not permanently latch weight_slab_bytes below 64 MiB after transient failure"
        );
    }
}
