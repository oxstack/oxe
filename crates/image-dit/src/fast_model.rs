//! The whole klein DiT on the int8 SMMLA path (M1): 5 double-stream + 20 single-stream blocks,
//! embedders/modulation/final layer in f32 (they are a rounding error of the cost). Implements
//! [`DitBackend`]. The heavy stages (linears, attention) are work-shared ([`Share`]): fixed work
//! items, claimed by whichever thread is free, so no thread waits for a slower one; results do
//! not depend on who runs what.
//!
//! Built from the same stage functions for both block kinds:
//! - `norm_mod_quant`: LayerNorm + modulation -> packed int8 (scale per token per chunk);
//! - `run_units`: a linear whose weight rows were re-ordered at load into units that are complete
//!   for their consumer (one head of q / k / v, or a block of SiLU-gate rows with their partners),
//!   each unit's f32 tile consumed in cache by a sink;
//! - `attention`: int8 flash attention over an `AttnStore` (steps: query groups of a head);
//! - `run_plain`: a linear with rows in file order (steps: row block x token batch), sink adds the
//!   gated result to the residual stream in place.
//!
//! Double block: per stream qkv (units) -> joint attention -> proj (plain) -> mlp.0 (units,
//! SiLU gate) -> mlp.2 (plain). Single block: linear1 (units: q, k, v and MLP) -> attention ->
//! linear2 (plain). The single-block code in `fast.rs` is the frozen M0 prototype (ticket 015) and
//! is deliberately not touched; this module duplicates its kernels' call patterns.

use crate::attn_float::{AttnPrec, FloatStore};
use crate::fast::{exp_fast, FastConfig};
use crate::model::{DitBackend, ModelInput};
use crate::npu::{AuditLine, NpuAct, NpuConfig, NpuCtx, NpuLinear, NpuOut, NpuStats, Q8PackBatch};
use int8_gemm::{gemm, gemm_rows1, raw, sinks, AlignedBytes, Order, Packed, G};
#[cfg(test)]
use sched::Pool;
type Workers = dyn sched::Team + Sync;
const HMX_ROWS: usize = 2048;
use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Stage clock of the block stages (nanoseconds, summed over a forward). `*_busy` is the sum of
/// the threads' own work times and `*_busy_max` the sum over runs of the slowest thread's time:
/// `busy_max * threads / busy` is the load imbalance of the stage (1.0 = perfect).
#[derive(Default)]
pub struct StageClock {
    quant: AtomicU64,
    alloc: AtomicU64,
    units: AtomicU64,
    units_busy: AtomicU64,
    units_busy_max: AtomicU64,
    plain: AtomicU64,
    plain_busy: AtomicU64,
    plain_busy_max: AtomicU64,
}

fn clk_add(a: &AtomicU64, t0: Instant) {
    a.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
}

fn clk_take(a: &AtomicU64) -> f64 {
    a.swap(0, Relaxed) as f64 * 1e-9
}

// ------------------------------------------------------------------------------------------
// weights
// ------------------------------------------------------------------------------------------

/// Where the model's tensors come from (a GGUF mapping, or memory in tests).
pub trait WeightSource {
    /// A Q8_0 matrix: (bytes, rows = out features, k = in features).
    fn q8(&self, name: &str) -> Result<(&[u8], usize, usize), String>;
    /// A float tensor (F32, F16 or BF16 in the file) as f32: (values, rows, k); 1-D tensors have rows = 1.
    fn f32(&self, name: &str) -> Result<(Vec<f32>, usize, usize), String>;
    fn has(&self, name: &str) -> bool;
    /// Storage type name in the file ("Q8_0", "BF16", "F32", ...), when known (the sd.cpp
    /// arithmetic-parity reference rounds a matmul's activations by it).
    fn dtype(&self, _name: &str) -> Option<String> {
        None
    }
}

/// GGUF-backed source.
pub struct GgufSource<'a>(pub &'a gguf::Gguf);

impl WeightSource for GgufSource<'_> {
    fn q8(&self, name: &str) -> Result<(&[u8], usize, usize), String> {
        let t = self
            .0
            .header
            .tensor(name)
            .ok_or_else(|| format!("{name}: missing"))?;
        if t.ty.name() != "Q8_0" || t.shape.len() != 2 {
            return Err(format!(
                "{name}: expected a 2-D Q8_0 tensor, found {} {:?}",
                t.ty.name(),
                t.shape
            ));
        }
        Ok((
            self.0.tensor_data(t),
            t.shape[1] as usize,
            t.shape[0] as usize,
        ))
    }
    #[expect(clippy::chunks_exact_to_as_chunks)]
    fn f32(&self, name: &str) -> Result<(Vec<f32>, usize, usize), String> {
        let t = self
            .0
            .header
            .tensor(name)
            .ok_or_else(|| format!("{name}: missing"))?;
        let b = self.0.tensor_data(t);
        let v: Vec<f32> = match t.ty.name() {
            "F32" => b
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            "F16" => b
                .chunks_exact(2)
                .map(|c| int8_gemm::f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            "BF16" => b
                .chunks_exact(2)
                .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                .collect(),
            other => return Err(format!("{name}: unsupported float type {other}")),
        };
        let (k, rows) = match t.shape.len() {
            1 => (t.shape[0] as usize, 1),
            2 => (t.shape[0] as usize, t.shape[1] as usize),
            _ => return Err(format!("{name}: unexpected shape {:?}", t.shape)),
        };
        Ok((v, rows, k))
    }
    fn has(&self, name: &str) -> bool {
        self.0.header.tensor(name).is_some()
    }
    fn dtype(&self, name: &str) -> Option<String> {
        self.0.header.tensor(name).map(|t| t.ty.name().to_string())
    }
}

/// In-memory source (tests, synthetic models).
#[derive(Default)]
pub struct MemSource {
    pub q8: HashMap<String, (Vec<u8>, usize, usize)>,
    pub f: HashMap<String, (Vec<f32>, usize, usize)>,
}

impl WeightSource for MemSource {
    fn q8(&self, name: &str) -> Result<(&[u8], usize, usize), String> {
        self.q8
            .get(name)
            .map(|(b, r, k)| (&b[..], *r, *k))
            .ok_or_else(|| format!("{name}: missing"))
    }
    fn f32(&self, name: &str) -> Result<(Vec<f32>, usize, usize), String> {
        self.f
            .get(name)
            .cloned()
            .ok_or_else(|| format!("{name}: missing"))
    }
    fn has(&self, name: &str) -> bool {
        self.q8.contains_key(name) || self.f.contains_key(name)
    }
}

// ------------------------------------------------------------------------------------------
// plumbing shared by the stages
// ------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct SyncPtr<T>(*mut T);
// SAFETY: only used for writes to disjoint regions: every work step is handed out once (see each use).
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}
impl<T> SyncPtr<T> {
    #[inline(always)]
    fn get(self) -> *mut T {
        self.0
    }
}

// Return bounded temporary storage to the executing worker. Ownership is
// moved out of TLS so nested calls never alias or hold a RefCell borrow.
struct JobScratch<T: 'static> {
    buf: Vec<T>,
    slot: &'static std::thread::LocalKey<std::cell::Cell<Vec<T>>>,
}
impl<T: Default> JobScratch<T> {
    fn take(slot: &'static std::thread::LocalKey<std::cell::Cell<Vec<T>>>, n: usize) -> Self {
        let mut buf = slot.take();
        buf.clear();
        buf.resize_with(n, T::default);
        Self { buf, slot }
    }
}
impl<T> std::ops::Deref for JobScratch<T> {
    type Target = Vec<T>;
    fn deref(&self) -> &Vec<T> {
        &self.buf
    }
}
impl<T> std::ops::DerefMut for JobScratch<T> {
    fn deref_mut(&mut self) -> &mut Vec<T> {
        &mut self.buf
    }
}
impl<T> Drop for JobScratch<T> {
    fn drop(&mut self) {
        if self.buf.capacity() * std::mem::size_of::<T>() <= 2 << 20 {
            self.slot.set(std::mem::take(&mut self.buf));
        }
    }
}
thread_local! {
    static TILE_BUF:std::cell::Cell<Vec<f32>>=const{std::cell::Cell::new(Vec::new())};
    static ROW_BUF:std::cell::Cell<Vec<f32>>=const{std::cell::Cell::new(Vec::new())};
    static CODES_BUF:std::cell::Cell<Vec<u8>>=const{std::cell::Cell::new(Vec::new())};
}

fn balanced_panel(n: usize, cap: usize) -> usize {
    if n <= cap {
        n
    } else {
        n.div_ceil(n.div_ceil(cap)).next_multiple_of(32)
    }
}
#[test]
fn balanced_1024() {
    assert_eq!(balanced_panel(4608, 2048), 1536);
    assert_eq!(balanced_panel(513, 2048), 513);
}

fn even_split(n: usize, parts: usize) -> Vec<Range<usize>> {
    (0..parts)
        .map(|p| n * p / parts..n * (p + 1) / parts)
        .collect()
}

/// Work-shared two-level loop for one parallel stage: `n_outer` items (a weight block), each with
/// `n_inner` steps (token batches). A thread claims whole items while there are any (so a weight
/// block normally stays in one core's L2), then helps to finish the items of other threads step
/// by step. So no thread waits at the barrier for more than about one step of another thread:
/// the split does not depend on a cost model, and a core that is slower for a while (another
/// process, frequency) does not hold the stage up. Which thread runs a step never changes a result.
struct Share {
    next_outer: AtomicUsize,
    inner: Vec<sched::Padded<AtomicUsize>>,
    n_inner: usize,
}

impl Share {
    fn new(n_outer: usize, n_inner: usize) -> Share {
        Share {
            next_outer: AtomicUsize::new(0),
            inner: (0..n_outer)
                .map(|_| sched::Padded(AtomicUsize::new(0)))
                .collect(),
            n_inner,
        }
    }
    #[inline]
    fn drain<F: FnMut(usize, usize)>(&self, o: usize, body: &mut F) {
        // the cheap load keeps finished items from being written to by every helper
        while self.inner[o].0.load(Relaxed) < self.n_inner {
            let i = self.inner[o].0.fetch_add(1, Relaxed);
            if i >= self.n_inner {
                break;
            }
            body(o, i);
        }
    }
    /// Call from every thread of the stage: takes unclaimed items, then helps with the rest.
    fn work<F: FnMut(usize, usize)>(&self, mut body: F) {
        let n = self.inner.len();
        loop {
            let o = self.next_outer.fetch_add(1, Relaxed);
            if o >= n {
                break;
            }
            self.drain(o, &mut body);
        }
        for o in 0..n {
            self.drain(o, &mut body);
        }
    }
}

/// Cache-blocking knobs of the linear stages. None of them changes a result (the GEMM's float
/// order is fixed per output element; the knobs only choose which tiles are computed when).
/// Measured 2026-11-10 at klein shapes, variants interleaved [M]: the defaults are the best of batch 2/4/8 and
/// plain rows 64/128; merging units into 384-row passes and software prefetch of the next batch were both slower.
#[derive(Clone, Copy, Debug)]
pub struct LinTune {
    /// Token groups (of 8) per batch of a unit linear (qkv, mlp.0, linear1).
    pub unit_batch: usize,
    /// Token groups per batch of a plain linear (proj, mlp.2, linear2).
    pub plain_batch: usize,
    /// Rows per weight block of a plain linear.
    pub plain_rows: usize,
}

impl LinTune {
    fn from_cfg(cfg: &FastConfig) -> LinTune {
        LinTune {
            unit_batch: cfg.batch_groups,
            plain_batch: cfg.batch_groups,
            plain_rows: cfg.lin2_row_block,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnitKind {
    Q(usize),
    K(usize),
    V(usize),
    Mlp(usize),
}

struct Unit {
    kind: UnitKind,
    rg: Range<usize>,
}

/// A linear with unit-ordered rows.
struct UnitLinear {
    /// the CPU's int8 copy of the rows (in unit order); None when the linear is on the accelerator
    w: Option<Packed>,
    units: Vec<Unit>,
    /// outputs per MLP unit (0 when the linear has no MLP part)
    mlp_unit: usize,
    /// Gate and partner rows alternate in 32-row groups for DSP SwiGLU.
    fused_gate: bool,
    /// Accelerator copy, in unit order unless fused_gate is set.
    npu: Option<NpuLinear>,
}

/// Row layout of a unit linear in the SOURCE matrix.
struct Layout {
    /// first row of q (k follows at +hidden, v at +2*hidden), if the linear has q/k/v
    qkv: Option<usize>,
    /// (first gate row, first partner row, mlp width), if the linear has a gated MLP part
    mlp: Option<(usize, usize, usize)>,
}

/// The row layout of a unit linear: its units, the outputs per MLP unit, and the row permutation
/// (packed row n is source row `perm[n]`). No weights are touched.
struct UnitLayout {
    units: Vec<Unit>,
    mlp_unit: usize,
    perm: Vec<u32>,
}

#[expect(clippy::manual_is_multiple_of)]
fn unit_layout(
    rows: usize,
    chunk_out: usize,
    heads: usize,
    hd: usize,
    layout: &Layout,
) -> UnitLayout {
    let hidden = heads * hd;
    let mut perm: Vec<u32> = Vec::new();
    let mut units = Vec::new();
    let mut push = |kind: UnitKind, rows: &mut dyn Iterator<Item = usize>, perm: &mut Vec<u32>| {
        let g0 = perm.len() / G;
        perm.extend(rows.map(|r| r as u32));
        assert!(perm.len() % G == 0, "unit rows must be a multiple of 8");
        units.push(Unit {
            kind,
            rg: g0..perm.len() / G,
        });
    };
    if let Some(q0) = layout.qkv {
        for head in 0..heads {
            push(
                UnitKind::Q(head),
                &mut (q0 + head * hd..q0 + (head + 1) * hd),
                &mut perm,
            );
            push(
                UnitKind::K(head),
                &mut (q0 + hidden + head * hd..q0 + hidden + (head + 1) * hd),
                &mut perm,
            );
            push(
                UnitKind::V(head),
                &mut (q0 + 2 * hidden + head * hd..q0 + 2 * hidden + (head + 1) * hd),
                &mut perm,
            );
        }
    }
    let mut mlp_unit = 0;
    if let Some((gate0, lin0, mlp)) = layout.mlp {
        mlp_unit = chunk_out;
        while mlp_unit < hd && mlp % (mlp_unit * 2) == 0 {
            mlp_unit *= 2;
        }
        assert!(mlp % mlp_unit == 0 && mlp_unit % G == 0);
        for u in 0..mlp / mlp_unit {
            let gate = gate0 + u * mlp_unit..gate0 + (u + 1) * mlp_unit;
            let lin = lin0 + u * mlp_unit..lin0 + (u + 1) * mlp_unit;
            push(UnitKind::Mlp(u), &mut gate.chain(lin), &mut perm);
        }
    }
    assert_eq!(perm.len(), rows, "layout must cover every row once");
    UnitLayout {
        units,
        mlp_unit,
        perm,
    }
}

/// Run a unit linear over the `n` tokens of `x`, token groups `g_lo..` only (`g_lo = 0`: all of them;
/// tokens `g_lo * 8 ..`). `sink(unit kind, token, row, scratch)` is called exactly once per (unit, real
/// token) of that range, on whichever thread runs that step; `row` is that token's f32 output
/// for the unit's rows; `scratch` has `scratch_len` elements.
#[allow(clippy::too_many_arguments)]
fn run_units<F>(
    pool: &Workers,
    clk: &StageClock,
    tune: &LinTune,
    x: &Packed,
    ul: &UnitLinear,
    n: usize,
    g_lo: usize,
    scratch_len: usize,
    sink: F,
) where
    F: Fn(UnitKind, usize, &[f32], &mut [f32]) + Sync,
{
    let w =
        ul.w.as_ref()
            .expect("CPU weights of a linear that is not on the accelerator");
    let groups = n.div_ceil(G);
    assert!(
        g_lo <= groups,
        "first token group {g_lo} beyond {groups} groups"
    );
    let bg = tune.unit_batch.max(1);
    let t_run = Instant::now();
    let busy_max = AtomicU64::new(0);
    let share = Share::new(ul.units.len(), (groups - g_lo).div_ceil(bg));
    pool.run_job(&|_ctx| {
        let t_me = Instant::now();
        let mut block_buf = JobScratch::take(&TILE_BUF, 0);
        let mut vals = JobScratch::take(&ROW_BUF, scratch_len);
        share.work(|u, b| {
            let unit = &ul.units[u];
            let nr = unit.rg.len() * G;
            let (g0, g1) = (g_lo + b * bg, (g_lo + (b + 1) * bg).min(groups));
            let ntok = (g1 - g0) * G;
            if block_buf.len() < ntok * nr {
                block_buf.resize(ntok * nr, 0.0);
            }
            let block = &mut block_buf[..ntok * nr];
            gemm(
                x,
                w,
                g0..g1,
                unit.rg.clone(),
                block,
                nr,
                Order::MulAdd,
                false,
            );
            for ti in 0..ntok {
                let t = g0 * G + ti;
                if t >= n {
                    break;
                }
                sink(unit.kind, t, &block[ti * nr..(ti + 1) * nr], &mut vals);
            }
        });
        let d = t_me.elapsed().as_nanos() as u64;
        clk.units_busy.fetch_add(d, Relaxed);
        busy_max.fetch_max(d, Relaxed);
    });
    clk.units_busy_max
        .fetch_add(busy_max.load(Relaxed), Relaxed);
    clk_add(&clk.units, t_run);
}

/// A linear with rows in file order.
struct PlainLinear {
    /// the CPU's int8 copy of the rows; None when the linear is on the accelerator
    w: Option<Packed>,
    /// the accelerator copy of the rows, when it fits the budget
    npu: Option<NpuLinear>,
}

/// Run a plain linear over token groups `g_lo..` (see [`run_units`]). `sink(token, first column, z)` gets the
/// f32 outputs `z` of columns `first column .. + z.len()` for one real token; every (row block, token) of
/// that range is delivered exactly once.
#[allow(clippy::too_many_arguments)]
fn run_plain<F>(
    pool: &Workers,
    clk: &StageClock,
    tune: &LinTune,
    x: &Packed,
    pl: &PlainLinear,
    n: usize,
    g_lo: usize,
    sink: F,
) where
    F: Fn(usize, usize, &[f32]) + Sync,
{
    let w =
        pl.w.as_ref()
            .expect("CPU weights of a linear that is not on the accelerator");
    let groups = n.div_ceil(G);
    assert!(
        g_lo <= groups,
        "first token group {g_lo} beyond {groups} groups"
    );
    let rb = (tune.plain_rows / G).max(1);
    let bg = tune.plain_batch.max(1);
    let row_groups = w.groups();
    let t_run = Instant::now();
    let busy_max = AtomicU64::new(0);
    let share = Share::new(row_groups.div_ceil(rb), (groups - g_lo).div_ceil(bg));
    pool.run_job(&|_ctx| {
        let t_me = Instant::now();
        let mut block_buf = JobScratch::take(&TILE_BUF, 0);
        share.work(|o, b| {
            let (r0, r1) = (o * rb, ((o + 1) * rb).min(row_groups));
            let nr = (r1 - r0) * G;
            let (g0, g1) = (g_lo + b * bg, (g_lo + (b + 1) * bg).min(groups));
            let ntok = (g1 - g0) * G;
            if block_buf.len() < ntok * nr {
                block_buf.resize(ntok * nr, 0.0);
            }
            let block = &mut block_buf[..ntok * nr];
            gemm(x, w, g0..g1, r0..r1, block, nr, Order::MulAdd, false);
            for ti in 0..ntok {
                let t = g0 * G + ti;
                if t >= n {
                    break;
                }
                sink(t, r0 * G, &block[ti * nr..(ti + 1) * nr]);
            }
        });
        let d = t_me.elapsed().as_nanos() as u64;
        clk.plain_busy.fetch_add(d, Relaxed);
        busy_max.fetch_max(d, Relaxed);
    });
    clk.plain_busy_max
        .fetch_add(busy_max.load(Relaxed), Relaxed);
    clk_add(&clk.plain, t_run);
}

/// The activation of one linear: the CPU's int8 `Packed`, the accelerator's fp16 tiles, or (token-row
/// split) both: tokens `< n_npu` in the tiles, the others in the `Packed`.
struct ActBuf {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    metal: Option<(AlignedBytes, usize)>,
    packed: Option<Packed>,
    npu: Option<NpuAct>,
    /// tokens below this go to `npu`, the rest to `packed` (0 when there is no accelerator view)
    n_npu: usize,
    /// f32 copies of the rows of the audited tokens (accelerator tokens only), when the audit is on
    audit: Option<ActAudit>,
}

/// Every `AUDIT_TOKEN_STRIDE`-th token's activation row is kept for the accuracy audit (`--npu` with `OXI_NPU_AUDIT=1`).
const AUDIT_TOKEN_STRIDE: usize = 61;
/// Every `AUDIT_OUTPUT_STRIDE`-th output of an audited token is compared with the exact product.
const AUDIT_OUTPUT_STRIDE: usize = 53;
/// Token rows per accelerator output tile: the accelerator outputs are delivered one row tile at a time.
const TILE: usize = oxn::tiles::TILE;

/// The exact f32 rows of the audited tokens of one activation, filled as the activation is written.
struct ActAudit {
    /// K of the activation (the length of every row)
    k: usize,
    rows: Mutex<HashMap<usize, Vec<f32>>>,
}

impl ActAudit {
    /// Copy `row` into columns `k0 ..` of token `t`'s row.
    fn store(&self, t: usize, k0: usize, row: &[f32]) {
        let mut m = self.rows.lock().expect("audit rows");
        let r = m.entry(t).or_insert_with(|| vec![0.0; self.k]);
        r[k0..k0 + row.len()].copy_from_slice(row);
    }

    fn row(&self, t: usize) -> Option<Vec<f32>> {
        self.rows.lock().expect("audit rows").get(&t).cloned()
    }
}

/// The audited f32 row of token `t`, when the activation kept one.
#[expect(clippy::manual_is_multiple_of)]
fn audit_row(audit: Option<&ActAudit>, t: usize) -> Option<Vec<f32>> {
    audit
        .filter(|_| t % AUDIT_TOKEN_STRIDE == 0)
        .and_then(|a| a.row(t))
}

impl ActBuf {
    fn cpu(&self) -> &Packed {
        self.packed
            .as_ref()
            .expect("a CPU linear needs its int8 activation")
    }

    /// Write f32 `row` of token `t` into columns `k0 ..` of whichever activation holds token `t`.
    ///
    /// # Safety
    /// One writer per (token, column range) at a time, and no reader while this runs (as `Packed::quantize_unsync`).
    #[expect(clippy::manual_is_multiple_of)]
    unsafe fn put(&self, t: usize, k0: usize, row: &[f32]) {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if let Some((buf, width)) = &self.metal {
            assert!(t < buf.len() / 4 / width && k0 <= *width && row.len() <= width - k0);
            // SAFETY: the caller owns this disjoint range until the workers join.
            unsafe {
                buf.as_ptr()
                    .cast_mut()
                    .cast::<f32>()
                    .add(t * width + k0)
                    .copy_from_nonoverlapping(row.as_ptr(), row.len())
            };
            return;
        }
        if let (Some(a), true) = (&self.npu, t < self.n_npu) {
            a.put(t, k0, row);
            if let Some(au) = &self.audit {
                if t % AUDIT_TOKEN_STRIDE == 0 {
                    au.store(t, k0, row);
                }
            }
        }
        if let (Some(p), true) = (&self.packed, t >= self.n_npu) {
            p.quantize_unsync(t, k0, row);
        }
    }
}

/// The token-row split of one accelerator linear call over `n` tokens, `(n_npu, n_cpu)`: the CPU takes
/// the token groups from `n_npu / G` on (about `pct` percent of the tokens, rounded down to whole groups),
/// `n_npu` is a multiple of `G`. None (the unsplit path) when `pct` is 0, or when either part would be empty.
fn row_split(pct: u32, n: usize) -> Option<(usize, usize)> {
    if pct == 0 {
        return None;
    }
    let n_cpu = (n * pct.min(100) as usize / 100) / G * G;
    let n_npu = (n - n_cpu) / G * G;
    if n_npu == 0 || n_cpu == 0 {
        return None;
    }
    Some((n_npu, n - n_npu))
}

/// Requantize disjoint groups of rows in the already pinned inference pool.
/// The 32-element mode preserves original Q8 codes, including -128.
fn pack_rows(
    pool: &Workers,
    src: &[u8],
    rows: usize,
    k: usize,
    chunk: usize,
    perm: Option<&[u32]>,
) -> Packed {
    if chunk == 32 || pool.nthreads() == 1 {
        return Packed::from_q8_0(src, rows, k, chunk, perm);
    }
    let stride = k / 32 * 34;
    assert_eq!(src.len(), rows * stride);
    let n = perm.map_or(rows, |p| p.len());
    let packed = Packed::zeroed(n, k, chunk);
    let plan = even_split(n.div_ceil(G), pool.nthreads());
    pool.run_job(&|ctx| {
        let mut values = JobScratch::take(&TILE_BUF, k);
        for group in plan[ctx.tid].clone() {
            for v in group * G..n.min((group + 1) * G) {
                let r = perm.map_or(v, |p| p[v] as usize);
                let row = &src[r * stride..(r + 1) * stride];
                for (block, dst) in row.chunks(34).zip(values.chunks_mut(32)) {
                    let d = int8_gemm::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
                    for (x, &q) in dst.iter_mut().zip(&block[2..]) {
                        *x = d * q as i8 as f32;
                    }
                }
                // SAFETY: even_split assigns each row group to one worker. No
                // slices of packed data or scales exist before the pool joins.
                unsafe { packed.quantize_unsync(v, 0, &values) };
            }
        }
    });
    packed
}

/// Offer a linear to the accelerator in layer order.
fn offer_npu<'a>(
    npu: &mut Option<Q8PackBatch<'_, 'a>>,
    name: &str,
    q8: &'a [u8],
    rows: usize,
    k: usize,
    perm: Option<&[u32]>,
) -> Result<Option<NpuLinear>, String> {
    match npu {
        Some(batch) => batch.offer(name, q8, rows, k, perm),
        None => Ok(None),
    }
}

/// `OXI_NPU_STATS=1`: count non-finite delivered values and track the largest |value| (fp16 overflow check).
fn npu_stats_env() -> bool {
    std::env::var("OXI_NPU_STATS").ok().as_deref() == Some("1")
}

/// Counts the non-finite values of `vals` and folds the largest finite |value| into `max_abs`.
fn scan_values(vals: &[f32], nonfinite: &mut u64, max_abs: &mut f32) {
    for &v in vals {
        if v.is_finite() {
            *max_abs = max_abs.max(v.abs());
        } else {
            *nonfinite += 1;
        }
    }
}

/// LayerNorm (no affine, eps 1e-6) + modulation of the `n` rows of `x` (`[n][h]`), into `dst`.
#[expect(clippy::too_many_arguments)]
fn norm_mod_quant(
    pool: &Workers,
    clk: &StageClock,
    x: &[f32],
    n: usize,
    h: usize,
    shift: &[f32],
    scale: &[f32],
    dst: &ActBuf,
) {
    let t_run = Instant::now();
    let plan = even_split(n.div_ceil(G), pool.nthreads());
    pool.run_job(&|ctx| {
        let mut buf = JobScratch::take(&TILE_BUF, h);
        #[cfg(target_arch = "aarch64")]
        let mut odd = JobScratch::take(&ROW_BUF, h);
        for g in plan[ctx.tid].clone() {
            #[cfg(target_arch = "aarch64")]
            if let Some(a) = dst
                .npu
                .as_ref()
                .filter(|_| dst.audit.is_none() && (g + 1) * G <= dst.n_npu)
            {
                for t in (g * G..(g + 1) * G).step_by(2) {
                    layer_norm_modulate(&x[t * h..][..h], shift, scale, &mut buf);
                    layer_norm_modulate(&x[(t + 1) * h..][..h], shift, scale, &mut odd);
                    // SAFETY: G is eight. The worker owns both complete rows.
                    unsafe { a.put_pair(t, &buf, &odd) };
                }
                continue;
            }
            for t in g * G..((g + 1) * G).min(n) {
                let row = &x[t * h..(t + 1) * h];
                layer_norm_modulate(row, shift, scale, &mut buf);
                // SAFETY: token t belongs to exactly one thread.
                unsafe { dst.put(t, 0, &buf) };
            }
        }
    });
    clk_add(&clk.quant, t_run);
}

fn layer_norm_modulate(x: &[f32], shift: &[f32], scale: &[f32], out: &mut [f32]) {
    let h = x.len();
    let (mut s, mut ss) = (0.0f64, 0.0f64);
    for &v in x {
        s += v as f64;
        ss += v as f64 * v as f64;
    }
    let mean = s / h as f64;
    let var = (ss / h as f64 - mean * mean).max(0.0);
    let (mean, inv) = (mean as f32, (1.0 / (var + 1e-6).sqrt()) as f32);
    for i in 0..h {
        let y = (x[i] - mean) * inv;
        out[i] = (y + y * scale[i]) + shift[i];
    }
}

/// Quantise rows `src[(off + t) * width ..][..width]`, t in 0..n, into columns `k0..k0+width` of `dst`.
#[expect(clippy::too_many_arguments)]
fn quant_rows(
    pool: &Workers,
    clk: &StageClock,
    src: &[f32],
    off: usize,
    width: usize,
    n: usize,
    dst: &ActBuf,
    k0: usize,
) {
    let t_run = Instant::now();
    if let Some(a) = dst
        .npu
        .as_ref()
        .filter(|_| dst.audit.is_none() && dst.n_npu == n && n.is_multiple_of(32))
    {
        let plan = even_split(n / 32, pool.nthreads());
        pool.run_job(&|ctx| {
            for rt in plan[ctx.tid].clone() {
                let rows = &src[(off + rt * 32) * width..][..32 * width];
                // SAFETY: each worker owns complete disjoint row tiles.
                unsafe { a.put_tile_rows(rt, k0, width, rows) };
            }
        });
        clk_add(&clk.quant, t_run);
        return;
    }
    let plan = even_split(n.div_ceil(G), pool.nthreads());
    pool.run_job(&|ctx| {
        for g in plan[ctx.tid].clone() {
            for t in g * G..((g + 1) * G).min(n) {
                // SAFETY: token t belongs to exactly one thread; no one else touches these columns now.
                unsafe { dst.put(t, k0, &src[(off + t) * width..(off + t + 1) * width]) };
            }
        }
    });
    clk_add(&clk.quant, t_run);
}

// ------------------------------------------------------------------------------------------
// attention
// ------------------------------------------------------------------------------------------

struct HeadStore {
    q: Packed,
    k: Packed,
    /// v transposed: `[dim group][key step][64]`
    vt: AlignedBytes,
    /// value scale per key
    sv: AlignedBytes,
}

/// q, k, v of all heads for `n` tokens: int8, or (F-IMG-ATTN) f16/f32 in `float` with `heads` empty.
struct AttnStore {
    hmx: Option<AlignedBytes>,
    // Optional post-RoPE rows for the explicit Vulkan experiment. Retain
    // the regular store so a failed dispatch can fall back immediately.
    gpu: Option<(AlignedBytes, bool)>,
    metal_only: bool,
    qk_panel: bool,
    qk_failed: bool,
    heads: Vec<HeadStore>,
    float: Option<FloatStore>,
    n: usize,
    n_pad: usize,
    hd: usize,
    nsteps: usize,
}

impl AttnStore {
    fn new(heads: usize, hd: usize, n: usize, prec: AttnPrec) -> AttnStore {
        Self::allocate(heads, hd, n, prec, true)
    }

    fn allocate(heads: usize, hd: usize, n: usize, prec: AttnPrec, allow_gpu: bool) -> AttnStore {
        let n_pad = n.div_ceil(G) * G;
        let nsteps = n_pad / G;
        let float = if prec.is_float() {
            Some(FloatStore::new(heads, hd, n, prec))
        } else {
            None
        };
        let heads: Vec<_> = (0..if float.is_some() { 0 } else { heads })
            .map(|_| HeadStore {
                q: Packed::zeroed(n, hd, hd),
                k: Packed::zeroed(n, hd, hd),
                vt: AlignedBytes::zeroed((hd / G) * nsteps * 64),
                sv: AlignedBytes::zeroed(n_pad * 4),
            })
            .collect();
        let gpu = if allow_gpu
            && hd == 128
            && heads.len() == 24
            && n == 4608
            && oxe_gpu::image::enabled()
        {
            match std::env::var("OXE_KLEIN_VULKAN_ATTN").as_deref() {
                Ok(p @ ("f16" | "f32")) => {
                    Some((AlignedBytes::zeroed(3 * 24 * n * 128 * 4), p == "f16"))
                }
                _ => None,
            }
        } else {
            None
        };
        AttnStore {
            hmx: None,
            gpu,
            metal_only: false,
            qk_panel: false,
            qk_failed: false,
            heads,
            float,
            n,
            n_pad,
            hd,
            nsteps,
        }
    }

    /// RMS norm, scale, RoPE, then int8 for one (head, token) of q or k. For q the 1/sqrt(d) of
    /// the logits is folded in.
    ///
    /// # Safety
    /// (head, q|k, token) must be written by one thread only, with no concurrent reader.
    #[expect(clippy::too_many_arguments)]
    unsafe fn put_qk(
        &self,
        head: usize,
        t: usize,
        is_q: bool,
        row: &[f32],
        scale: &[f32],
        pe_t: &[f32],
        vals: &mut [f32],
    ) {
        let hd = self.hd;
        let mut ms = 0.0f32;
        for &v in row {
            ms += v * v;
        }
        let mut r = 1.0 / (ms / hd as f32 + 1e-6).sqrt();
        if is_q {
            r /= (hd as f32).sqrt();
        }
        // per pair: a = row*r*scale, b likewise; vals = [[p0, p1], [p2, p3]] . [a, b] (NEON, bitwise the scalar rule)
        sinks::rope_scale(row, r, scale, pe_t, &mut vals[..hd]);
        if let Some(buf) = &self.hmx {
            // SAFETY: the sink owns this head, token and Q/K plane until the pool joins.
            unsafe { self.put_hmx(buf, usize::from(!is_q), head, t, &vals[..128]) };
            return;
        }
        if let Some(fs) = &self.float {
            if is_q {
                fs.put_q(head, t, &vals[..hd]);
            } else {
                fs.put_k(head, t, &vals[..hd]);
            }
            return;
        }
        if let Some((buf, _)) = &self.gpu {
            assert!(head < 24 && t < self.n);
            let off = ((usize::from(!is_q) * 24 + head) * self.n + t) * 128;
            // SAFETY: the producer owns this complete (Q/K,head,token) row.
            unsafe {
                buf.as_ptr()
                    .cast_mut()
                    .cast::<f32>()
                    .add(off)
                    .copy_from_nonoverlapping(vals.as_ptr(), 128);
            }
            if self.metal_only {
                return;
            }
        }
        let dst = if is_q {
            &self.heads[head].q
        } else {
            &self.heads[head].k
        };
        dst.quantize_unsync(t, 0, &vals[..hd]);
    }

    // SAFETY: each (plane,head,token) must have one exclusive producer.
    unsafe fn put_hmx(&self, buf: &AlignedBytes, plane: usize, head: usize, t: usize, row: &[f32]) {
        assert!(plane < 3 && head < 24 && t < self.n && row.len() == 128);
        let stride = if buf.len() == 24 * self.n * (256 + 2 * 136) && plane != 0 {
            136
        } else {
            256
        };
        let offset = plane.min(1) * 24 * self.n * 256
            + (plane.saturating_sub(1) * 24 * self.n + head * self.n + t) * stride;
        assert!(offset + stride <= buf.len());
        // SAFETY: storage is aligned and every offset is a multiple of eight.
        let dst = unsafe { buf.as_ptr().cast_mut().add(offset) };
        if stride == 256 {
            oxn::tiles::f32s_to_halfs(row, unsafe {
                std::slice::from_raw_parts_mut(dst.cast(), 128)
            });
        } else {
            let bytes = unsafe { std::slice::from_raw_parts_mut(dst, 136) };
            for (b, x) in bytes
                .as_chunks_mut::<34>()
                .0
                .iter_mut()
                .zip(row.as_chunks::<32>().0)
            {
                let mut codes = [0i8; 32];
                let scale = sinks::quant_chunk(x, &mut codes, 8);
                b[..2].copy_from_slice(&oxn::tiles::f32_to_half(scale).to_le_bytes());
                for (dst, q) in b[2..].iter_mut().zip(codes) {
                    *dst = q as u8;
                }
            }
        }
    }

    /// int8 for one (head, token) of v, stored transposed.
    ///
    /// # Safety
    /// (head, token) must be written by one thread only, with no concurrent reader.
    #[expect(clippy::needless_range_loop)]
    unsafe fn put_v(&self, head: usize, t: usize, row: &[f32]) {
        if let Some(buf) = &self.hmx {
            // SAFETY: the V sink owns this head and token until the pool joins.
            unsafe { self.put_hmx(buf, 2, head, t, row) };
            return;
        }
        if let Some(fs) = &self.float {
            fs.put_v(head, t, row);
            return;
        }
        let hs = &self.heads[head];
        if let Some((buf, _)) = &self.gpu {
            assert!(t < self.n);
            let off = ((48 + head) * self.n + t) * 128;
            // SAFETY: the producer owns this complete (V,head,token) row.
            unsafe {
                buf.as_ptr()
                    .cast_mut()
                    .cast::<f32>()
                    .add(off)
                    .copy_from_nonoverlapping(row[..128].as_ptr(), 128);
            }
            if self.metal_only {
                return;
            }
        }
        let vt = hs.vt.as_ptr() as *mut u8;
        let mut codes = [0i8; 512];
        if self.hd <= codes.len() {
            // scale = max|row| / 127, code = round_half_away(row / scale) clamped to +-127 (NEON, same rule as below)
            *(hs.sv.as_ptr() as *mut f32).add(t) =
                sinks::quant_chunk(&row[..self.hd], &mut codes[..self.hd], 8);
            for dg in 0..self.hd / G {
                let dst = vt.add((dg * self.nsteps + t / G) * 64 + t % G);
                for i in 0..G {
                    *dst.add(i * G) = codes[dg * G + i] as u8;
                }
            }
            return;
        }
        let mut amax = 0.0f32;
        for &v in row {
            amax = amax.max(v.abs());
        }
        let (scale, inv) = if amax > 0.0 && amax.is_finite() {
            (amax / 127.0, 127.0 / amax)
        } else {
            (0.0, 0.0)
        };
        *(hs.sv.as_ptr() as *mut f32).add(t) = scale;
        for d in 0..self.hd {
            let code = (row[d] * inv).round().clamp(-127.0, 127.0) as i8;
            *vt.add(((d / G) * self.nsteps + t / G) * 64 + (d % G) * G + t % G) = code as u8;
        }
    }
}

fn panel_chunks<T: Send>(
    pool: &Workers,
    dst: &mut [T],
    width: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    let chunks = std::sync::Mutex::new(dst.chunks_mut(width).enumerate());
    pool.run_job(&|_| loop {
        let next = chunks.lock().unwrap().next();
        let Some((i, chunk)) = next else { break };
        f(i, chunk);
    });
}

/// int8 flash attention; writes `out[t * h + head * hd + d]` for all tokens (`h = heads * hd`).
#[expect(clippy::needless_range_loop)]
fn attention(pool: &Workers, store: &mut AttnStore, key_chunk: usize, out: &mut [f32]) {
    if let Some((buf, half)) = &store.gpu {
        // SAFETY: all producer jobs have joined. Storage is f32 aligned.
        let qkv = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<f32>(), buf.len() / 4) };
        if let Some(peak) = oxe_gpu::image::attention128_profiled(qkv, 24, store.n, *half, out) {
            if std::env::var("OXE_IMAGE_PROFILE").as_deref() == Ok("1") {
                eprintln!("Klein Vulkan attention peak={peak:?}");
            }
            return;
        }
        store.gpu = None;
        eprintln!("Klein Vulkan attention unavailable, using CPU");
    }
    if let Some(fs) = &store.float {
        return attention_float(pool, fs, store.hd, key_chunk, out);
    }
    let (n, n_pad, hd, nsteps) = (store.n, store.n_pad, store.hd, store.nsteps);
    let h = store.heads.len() * hd;
    let queries = out.len() / h;
    assert!(queries <= n && out.len() == queries * h);
    // Bound temporary scores to 54 MiB. A failed panel invalidates the
    // entire batch before any CPU worker consumes its results.
    const ROWS: usize = 128;
    let mut panels = Vec::new();
    if store.qk_panel && !store.qk_failed && n == 4608 && hd == 128 && store.heads.len() == 24 {
        panels.resize(24 * ROWS * n, 0.);
        let mut peak = std::time::Duration::ZERO;
        for (hs, panel) in store.heads.iter().zip(panels.chunks_exact_mut(ROWS * n)) {
            let Some(elapsed) =
                oxe_gpu::image::klein_qk(&hs.q.data()[..ROWS * hd], hs.k.data(), panel)
            else {
                store.qk_failed = true;
                break;
            };
            peak = peak.max(elapsed);
        }
        if store.qk_failed {
            panels.clear();
            eprintln!("Klein QK unavailable, using CPU");
        } else if std::env::var("OXE_IMAGE_PROFILE").as_deref() == Ok("1") {
            eprintln!("Klein QK peak={peak:?}");
        }
    }
    let groups = queries.div_ceil(G);
    let out_ptr = SyncPtr(out.as_mut_ptr());
    let kc_max = key_chunk.min(n_pad);
    // a step = QB query groups of one head (work-shared like the linears: see `Share`)
    const QB: usize = 4;
    let share = Share::new(store.heads.len(), groups.div_ceil(QB));
    pool.run_job(&|_ctx| {
        let mut scores = JobScratch::take(&TILE_BUF, G * kc_max);
        let mut pcodes = JobScratch::take(&CODES_BUF, (kc_max / G) * 64);
        let mut o = JobScratch::take(&ROW_BUF, G * hd);
        let ones = [1.0f32; G];
        share.work(|head, qb| {
            let hs = &store.heads[head];
            // SAFETY: the producing stage has finished (barrier); sv is read-only from here.
            let sv = unsafe { std::slice::from_raw_parts(hs.sv.as_ptr() as *const f32, n_pad) };
            for g in qb * QB..((qb + 1) * QB).min(groups) {
                let mut m = [f32::NEG_INFINITY; G];
                let mut l = [0.0f64; G];
                o.iter_mut().for_each(|v| *v = 0.0);
                let mut c0 = 0;
                while c0 < n_pad {
                    let kc = key_chunk.min(n_pad - c0);
                    if !panels.is_empty() && g * G < ROWS {
                        for qi in 0..G {
                            let row = g * G + qi;
                            let start = (head * ROWS + row) * n + c0;
                            let scale = hs.q.scales()[row];
                            for (j, dst) in scores[qi * kc_max..][..kc].iter_mut().enumerate() {
                                *dst = panels[start + j] * (scale * hs.k.scales()[c0 + j]);
                            }
                        }
                    } else {
                        gemm_rows1(
                            &hs.q,
                            &hs.k,
                            g,
                            c0 / G..(c0 + kc) / G,
                            &mut scores[..(G - 1) * kc_max + kc],
                            kc_max,
                        );
                    }
                    let mut sp = [0.0f32; G];
                    for qi in 0..G {
                        let s = &mut scores[qi * kc_max..qi * kc_max + kc];
                        if c0 + kc > n {
                            for key in n.saturating_sub(c0)..kc {
                                s[key] = f32::NEG_INFINITY; // padding keys
                            }
                        }
                        // SAFETY: s holds kc floats, kc is a multiple of 8.
                        let cmax = unsafe { raw::i8g_row_max(s.as_ptr(), kc) };
                        if cmax > m[qi] {
                            let f = if m[qi] == f32::NEG_INFINITY {
                                0.0
                            } else {
                                exp_fast(m[qi] - cmax)
                            };
                            for v in &mut o[qi * hd..(qi + 1) * hd] {
                                *v *= f;
                            }
                            l[qi] *= f as f64;
                            m[qi] = cmax;
                        }
                        let (mut sum, mut scale) = (0.0f32, 0.0f32);
                        // SAFETY: s and sv[c0..] hold kc floats; pcodes holds kc/8 steps of 64 bytes; qi < 8.
                        unsafe {
                            raw::i8g_softmax_pack(
                                s.as_mut_ptr(),
                                kc,
                                m[qi],
                                sv.as_ptr().add(c0),
                                pcodes.as_mut_ptr(),
                                qi,
                                &mut sum,
                                &mut scale,
                            )
                        };
                        l[qi] += sum as f64;
                        sp[qi] = scale;
                    }
                    for dg in 0..hd / G {
                        // SAFETY: pcodes holds kc/8 steps; vt holds (hd/8) x nsteps steps and
                        // c0/8 + kc/8 <= nsteps; o is 8 x hd with stride hd.
                        unsafe {
                            raw::i8g_utile8x8(
                                pcodes.as_ptr(),
                                (hs.vt.as_ptr() as *const i8).add((dg * nsteps + c0 / G) * 64),
                                kc / G,
                                1,
                                sp.as_ptr(),
                                ones.as_ptr(),
                                o.as_mut_ptr().add(dg * G),
                                hd as isize,
                                1,
                            );
                        }
                    }
                    c0 += kc;
                }
                for qi in 0..G {
                    let t = g * G + qi;
                    if t >= queries {
                        break;
                    }
                    let inv = (1.0 / l[qi]) as f32;
                    // SAFETY: (head, query group) is delivered exactly once: these columns of row t are ours.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(out_ptr.get().add(t * h + head * hd), hd)
                    };
                    for d in 0..hd {
                        dst[d] = o[qi * hd + d] * inv;
                    }
                }
            }
        });
    });
}

/// f16/f32 flash attention (F-IMG-ATTN), work-shared like [`attention`]: a step is QB query groups of one head.
fn attention_float(pool: &Workers, fs: &FloatStore, hd: usize, key_chunk: usize, out: &mut [f32]) {
    let n = fs.n();
    let h = fs.heads() * hd;
    let queries = out.len() / h;
    assert!(queries <= n && out.len() == queries * h);
    let groups = queries.div_ceil(G);
    let out_ptr = SyncPtr(out.as_mut_ptr());
    const QB: usize = 4;
    let share = Share::new(fs.heads(), groups.div_ceil(QB));
    pool.run_job(&|_ctx| {
        let mut sc = fs.scratch(key_chunk);
        share.work(|head, qb| {
            for g in qb * QB..((qb + 1) * QB).min(groups) {
                fs.attend(head, g, key_chunk, &mut sc, |t, row| {
                    if t >= queries {
                        return;
                    }
                    // SAFETY: (head, query group) is delivered exactly once: these columns of row t are ours.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(out_ptr.get().add(t * h + head * hd), hd)
                    };
                    dst.copy_from_slice(row);
                });
            }
        });
    });
}

// ------------------------------------------------------------------------------------------
// small f32 pieces
// ------------------------------------------------------------------------------------------

#[inline]
#[expect(clippy::chunks_exact_to_as_chunks)]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let main = n - n % 8;
    let mut acc = [0.0f32; 8];
    for (ca, cb) in a[..main].chunks_exact(8).zip(b[..main].chunks_exact(8)) {
        for l in 0..8 {
            acc[l] += ca[l] * cb[l];
        }
    }
    let mut tail = 0.0f32;
    for i in main..n {
        tail += a[i] * b[i];
    }
    acc.iter().sum::<f32>() + tail
}

/// Float matrix `[rows][k]`.
struct Mat {
    w: Vec<f32>,
    rows: usize,
    k: usize,
}

impl Mat {
    fn load(src: &dyn WeightSource, name: &str) -> Result<Mat, String> {
        let (w, rows, k) = src.f32(name)?;
        Ok(Mat { w, rows, k })
    }
    fn apply(&self, pool: &Workers, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.k);
        let mut out = vec![0.; self.rows];
        let ptr = SyncPtr(out.as_mut_ptr());
        let plan = even_split(self.rows, pool.nthreads());
        pool.run_job(&|ctx| {
            for r in plan[ctx.tid].clone() {
                let value = dot(&self.w[r * self.k..(r + 1) * self.k], x);
                // SAFETY: even_split assigns each in-bounds row to one worker.
                unsafe { ptr.get().add(r).write(value) };
            }
        });
        out
    }
    /// `[n][k] -> [n][rows]`, parallel over tokens.
    fn apply_tokens(&self, pool: &Workers, x: &[f32], n: usize) -> Vec<f32> {
        assert_eq!(x.len(), n * self.k);
        let mut out = vec![0.0f32; n.checked_mul(self.rows).expect("embedding shape overflow")];
        let ptr = SyncPtr(out.as_mut_ptr());
        // Share each weight load among four tokens. Preserve the same eight
        // independent accumulators and final reduction as dot().
        let plan = even_split(n.div_ceil(4), pool.nthreads());
        pool.run_job(&|ctx| {
            for g in plan[ctx.tid].clone() {
                let first = g * 4;
                let count = (n - first).min(4);
                let input = &x[first * self.k..];
                for (r, w) in self.w.chunks_exact(self.k).take(self.rows).enumerate() {
                    let mut sums = [[0f32; 8]; 4];
                    if count == 4 && self.k.is_multiple_of(8) {
                        for (i, block) in w.as_chunks::<8>().0.iter().enumerate() {
                            for (t, sum) in sums.iter_mut().enumerate() {
                                let offset = t * self.k + i * 8;
                                let row = &input[offset..offset + 8];
                                for l in 0..8 {
                                    sum[l] += block[l] * row[l];
                                }
                            }
                        }
                    }
                    for (t, sum) in sums.iter().enumerate().take(count) {
                        let value = if count == 4 && self.k.is_multiple_of(8) {
                            sum.iter().sum::<f32>() + 0.
                        } else {
                            dot(w, &input[t * self.k..(t + 1) * self.k])
                        };
                        // SAFETY: each token group is assigned once and r < rows.
                        unsafe { ptr.get().add((first + t) * self.rows + r).write(value) };
                    }
                }
            }
        });
        out
    }
}

/// ggml_timestep_embedding of `t * time_factor`: `[cos(t f_j) for j < half] ++ [sin(t f_j)]`, `f_j = exp(-ln(max_period) j / half)`.
pub fn timestep_embedding(t: f32, dim: usize, max_period: f32, time_factor: f32) -> Vec<f32> {
    let half = dim / 2;
    let ts = t * time_factor;
    let mut e = vec![0.0f32; dim];
    for j in 0..half {
        let freq = (-(max_period.ln()) * j as f32 / half as f32).exp();
        let arg = ts * freq;
        e[j] = arg.cos();
        e[j + half] = arg.sin();
    }
    e
}

fn silu_exact(a: f32) -> f32 {
    a / (1.0 + (-a).exp())
}

// ------------------------------------------------------------------------------------------
// the model
// ------------------------------------------------------------------------------------------

struct Stream {
    qkv: UnitLinear,
    proj: PlainLinear,
    mlp0: UnitLinear,
    mlp2: PlainLinear,
    q_scale: Vec<f32>,
    k_scale: Vec<f32>,
}

struct Double {
    img: Stream,
    txt: Stream,
}

struct Single {
    lin1: UnitLinear,
    lin2: PlainLinear,
    q_scale: Vec<f32>,
    k_scale: Vec<f32>,
}

/// Wall time of the last forward by category, seconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct ModelTimes {
    pub embed: f64,
    pub double_blocks: f64,
    pub single_blocks: f64,
    pub final_layer: f64,
    pub attention: f64,
    pub total: f64,
    /// LayerNorm/modulation/re-quantisation stages
    pub quant: f64,
    /// buffer allocation and zeroing
    pub alloc: f64,
    /// unit linears (qkv, mlp.0, linear1) including their sinks: wall, thread-busy sum, slowest-thread sum
    pub units: f64,
    pub units_busy: f64,
    pub units_busy_max: f64,
    /// plain linears (proj, mlp.2, linear2) including their sinks
    pub plain: f64,
    pub plain_busy: f64,
    pub plain_busy_max: f64,
    /// accelerator (`--npu`): backend GEMM wall, output delivery (unpack) wall, GEMM calls, DSP time (seconds)
    pub npu_gemm: f64,
    pub npu_unpack: f64,
    pub npu_calls: u64,
    pub npu_dsp: f64,
    /// token rows computed on the accelerator / on the CPU in split calls, and the CPU phase wall (seconds)
    pub npu_rows: u64,
    pub cpu_rows: u64,
    pub split_cpu_s: f64,
}

/// The whole DiT, int8 fast path.
pub struct FastModel<'p> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    metal: bool,
    pool: &'p Workers,
    cfg: FastConfig,
    hidden: usize,
    heads: usize,
    hd: usize,
    mlp: usize,
    img_in: Mat,
    txt_in: Mat,
    time_in: Mat,
    time_out: Mat,
    mod_img: Mat,
    mod_txt: Mat,
    mod_single: Mat,
    final_ada: Mat,
    final_lin: Mat,
    doubles: Vec<Double>,
    singles: Vec<Single>,
    attention_store: Option<AttnStore>,
    step_scratch: (Vec<f32>, Vec<f32>, Vec<f32>),
    txt_cache: Option<(Vec<f32>, Vec<f32>)>,
    first_block: Option<FirstBlock>,
    clk: StageClock,
    /// Cache-blocking knobs of the linears (defaults from `FastConfig`; results do not depend on them).
    pub tune: LinTune,
    pub last_times: ModelTimes,
    /// The accelerator, when the model was built with one (`from_source_npu`).
    npu: Option<NpuCtx>,
    /// `OXI_NPU_STATS=1`, read at construction.
    npu_check: bool,
    cancel: Option<Arc<AtomicBool>>,
    #[cfg(test)]
    legacy_delivery: bool,
    #[cfg(test)]
    test_panel: Option<usize>,
}

/// Keep packed weights and their owning session together. Worker affinity, cancellation and
/// per-prompt state belong to a single invocation.
pub struct PackedKlein {
    attention_store: Option<AttnStore>,
    npu: Option<NpuCtx>,
    npu_check: bool,
    cfg: FastConfig,
    hidden: usize,
    heads: usize,
    hd: usize,
    mlp: usize,
    img_in: Mat,
    txt_in: Mat,
    time_in: Mat,
    time_out: Mat,
    mod_img: Mat,
    mod_txt: Mat,
    mod_single: Mat,
    final_ada: Mat,
    final_lin: Mat,
    doubles: Vec<Double>,
    singles: Vec<Single>,
}

// Request-local temporal residual cache. `:fast` (default) consumes each delta
// once (`max_chain <= 1`); `:turbo` allows up to 2 chained skips while cumulative
// anchor drift stays within `limit`.
#[derive(Default)]
struct FirstBlock {
    steps: usize,
    step: usize,
    hits: usize,
    chain: usize,
    max_chain: usize,
    limit: f32,
    anchor: Vec<f32>,
    delta: Vec<f32>,
}
impl FirstBlock {
    fn configured(mode: &str, steps: usize, value: Option<&str>) -> Option<Self> {
        let limit = value?
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite() && *v > 0.)?;
        Some(Self {
            limit,
            ..Self::scheduled(mode, steps)?
        })
    }

    fn scheduled(mode: &str, steps: usize) -> Option<Self> {
        let (limit, max_chain) = match mode {
            "fast" => (0.03, 1),
            "turbo" => (0.09, 2),
            _ => return None,
        };
        ((4..=32).contains(&steps) || (mode == "turbo" && steps == 3)).then_some(Self {
            limit,
            max_chain,
            steps,
            ..Default::default()
        })
    }

    fn reuse(&mut self, x: &mut Vec<f32>) -> bool {
        self.step = self.step.saturating_add(1);
        if self.step >= self.steps {
            self.delta.clear();
            self.anchor.clear();
            self.chain = 0;
            return false;
        }
        let allowed = self.max_chain.max(1);
        if self.step > 1
            && self.chain < allowed
            && self.delta.len() == x.len()
            && self.anchor.len() == x.len()
        {
            let drift = crate::ideogram46::relative_l2(&self.anchor, x);
            let hit = drift.is_finite() && drift < f64::from(self.limit);
            if std::env::var("OXE_IMAGE_PROFILE").as_deref() == Ok("1") {
                eprintln!("image klein_first_block_drift={drift} reused={hit}");
            }
            if hit {
                let next_chain = self.chain + 1;
                if next_chain < allowed {
                    // Retain anchor + delta for one more chained skip if finite.
                    let mut out = Vec::with_capacity(x.len());
                    let mut max_bits = 0u32;
                    for (&d, &input) in self.delta.iter().zip(x.iter()) {
                        let v = d + input;
                        max_bits = max_bits.max(v.abs().to_bits());
                        out.push(v);
                    }
                    if max_bits < f32::INFINITY.to_bits() {
                        self.hits += 1;
                        self.chain = next_chain;
                        *x = out;
                        return true;
                    }
                } else {
                    // Final hit in chain: consume the delta buffer in place.
                    let mut max_bits = 0u32;
                    for (v, &input) in self.delta.iter_mut().zip(x.iter()) {
                        *v += input;
                        max_bits = max_bits.max(v.abs().to_bits());
                    }
                    if max_bits < f32::INFINITY.to_bits() {
                        self.hits += 1;
                        self.chain = 0;
                        std::mem::swap(x, &mut self.delta);
                        self.anchor.clear();
                        self.delta.clear();
                        return true;
                    }
                }
            }
        }
        self.chain = 0;
        self.anchor.clear();
        // A final full evaluation cannot consume another residual.
        if self.step + 1 == self.steps {
            return false;
        }
        self.anchor.extend_from_slice(x);
        false
    }
    fn finish(&mut self, x: &[f32]) {
        if self.chain > 0 {
            return;
        }
        self.delta.clear();
        self.delta
            .extend(x.iter().zip(&self.anchor).map(|(v, a)| v - a));
    }
}

impl FastModel<'_> {
    /// Drop request-local activations without giving up the packed model.
    pub fn clear_prompt(&mut self) {
        self.step_scratch = Default::default();
        self.txt_cache = None;
        self.first_block = None;
        self.attention_store = None;
    }

    pub fn into_cpu_weights(self) -> Option<PackedKlein> {
        if self.npu.is_some() {
            return None;
        }
        Some(self.into_packed())
    }
    pub fn into_packed(self) -> PackedKlein {
        PackedKlein {
            // Only export cleared, bounded int8 scratch. A cancelled forward
            // or an experimental layout must release its prompt buffers.
            attention_store: if self.cancelled() {
                None
            } else {
                self.attention_store
                    .filter(|a| {
                        a.n <= 4608 && a.float.is_none() && a.gpu.is_none() && a.hmx.is_none()
                    })
                    .map(|mut a| {
                        for head in &mut a.heads {
                            for m in [&mut head.q, &mut head.k] {
                                let (codes, scales) = m.parts_mut();
                                codes.fill(0);
                                scales.fill(0.);
                            }
                            head.vt.as_mut_slice().fill(0);
                            head.sv.as_mut_slice().fill(0);
                        }
                        a
                    })
            },
            npu: self.npu,
            npu_check: self.npu_check,
            cfg: self.cfg,
            hidden: self.hidden,
            heads: self.heads,
            hd: self.hd,
            mlp: self.mlp,
            img_in: self.img_in,
            txt_in: self.txt_in,
            time_in: self.time_in,
            time_out: self.time_out,
            mod_img: self.mod_img,
            mod_txt: self.mod_txt,
            mod_single: self.mod_single,
            final_ada: self.final_ada,
            final_lin: self.final_lin,
            doubles: self.doubles,
            singles: self.singles,
        }
    }
}

impl PackedKlein {
    pub fn vae_context(&mut self) -> Option<&mut NpuCtx> {
        self.npu.as_mut()
    }

    /// Diagnostic for the attended, matching-skeleton residency test.
    pub fn vae_roof(&mut self) -> Result<[u32; 4], String> {
        let ctx = self.npu.as_mut().ok_or("missing Klein HMX context")?;
        let before = ctx.stats();
        if before.linears != 80 || before.cpu_linears != 0 {
            return Err("expected full Klein placement".into());
        }
        let result = ctx.vae_roof()?;
        let after = ctx.stats();
        if before.mapped_slots != after.mapped_slots || before.weights_bytes != after.weights_bytes
        {
            return Err("Klein mappings changed".into());
        }
        Ok(result)
    }

    /// Live mappings already charged to the worker. Excludes any CPU copies.
    pub fn mapped_bytes(&self) -> u64 {
        self.npu
            .as_ref()
            .map_or(0, |ctx| ctx.stats().allocated_bytes as u64)
    }

    pub fn bind(self, pool: &Workers) -> FastModel<'_> {
        FastModel {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            metal: false,
            pool,
            cfg: self.cfg,
            hidden: self.hidden,
            heads: self.heads,
            hd: self.hd,
            mlp: self.mlp,
            img_in: self.img_in,
            txt_in: self.txt_in,
            time_in: self.time_in,
            time_out: self.time_out,
            mod_img: self.mod_img,
            mod_txt: self.mod_txt,
            mod_single: self.mod_single,
            final_ada: self.final_ada,
            final_lin: self.final_lin,
            doubles: self.doubles,
            singles: self.singles,
            attention_store: self.attention_store,
            step_scratch: Default::default(),
            txt_cache: None,
            first_block: None,
            clk: StageClock::default(),
            tune: LinTune::from_cfg(&self.cfg),
            last_times: ModelTimes::default(),
            npu: self.npu,
            npu_check: self.npu_check,
            cancel: None,
            #[cfg(test)]
            legacy_delivery: false,
            #[cfg(test)]
            test_panel: None,
        }
    }
}

fn count_blocks(src: &dyn WeightSource, prefix: &str, suffix: &str) -> usize {
    let mut n = 0;
    while src.has(&format!("{prefix}.{n}.{suffix}")) {
        n += 1;
    }
    n
}

impl<'p> FastModel<'p> {
    /// Map a klein GGUF and pack every block (int8 codes + chunk scales stay resident).
    pub fn open(
        gguf_path: &Path,
        pool: &'p Workers,
        cfg: FastConfig,
    ) -> Result<FastModel<'p>, String> {
        FastModel::open_npu(gguf_path, pool, cfg, None)
    }

    /// As [`FastModel::open`], with an optional accelerator (see [`FastModel::from_source_npu`]).
    pub fn open_npu(
        gguf_path: &Path,
        pool: &'p Workers,
        cfg: FastConfig,
        npu: Option<(Box<dyn oxn::Backend>, NpuConfig)>,
    ) -> Result<FastModel<'p>, String> {
        let g = gguf::Gguf::open(gguf_path).map_err(|e| e.0)?;
        FastModel::from_source_npu(&GgufSource(&g), pool, cfg, npu)
    }

    pub fn from_source(
        src: &dyn WeightSource,
        pool: &'p Workers,
        cfg: FastConfig,
    ) -> Result<FastModel<'p>, String> {
        FastModel::from_source_npu(src, pool, cfg, None)
    }

    /// As [`FastModel::from_source`], with an optional accelerator. Every linear is offered to the
    /// accelerator in model order (per double block: img qkv, img proj, img mlp.0, img mlp.2, txt ...;
    /// then per single block: linear1, linear2). A linear that fits the budget runs on the accelerator
    /// and gets no CPU copy; every other linear is packed for the CPU as before.
    pub fn from_source_npu(
        src: &dyn WeightSource,
        pool: &'p Workers,
        cfg: FastConfig,
        npu: Option<(Box<dyn oxn::Backend>, NpuConfig)>,
    ) -> Result<FastModel<'p>, String> {
        Self::from_source_hmx(src, pool, cfg, npu, false)
    }

    /// Use the safe three-pass W8A8 default for an accelerated image request.
    /// The research CLI retains explicit format selection.
    #[expect(clippy::manual_is_multiple_of)]
    pub fn from_source_hmx<'a>(
        src: &'a dyn WeightSource,
        pool: &'p Workers,
        cfg: FastConfig,
        npu: Option<(Box<dyn oxn::Backend>, NpuConfig)>,
        prefer_int8: bool,
    ) -> Result<FastModel<'p>, String> {
        let npu = match npu {
            Some((backend, ncfg)) => Some(
                NpuCtx::new(backend, ncfg)?
                    .with_image_slabs()
                    .with_pack_cpus(pool.pinned_cpus()),
            ),
            None => None,
        };
        if let Some(ctx) = &npu {
            if std::env::var("OXE_IMAGE_STREAM").as_deref() == Ok("1") && ctx.supports_stream() {
                ctx.prefill_stream(true);
            }
        }
        // dims from the first block that exists (klein always has both kinds; tests may have one)
        let (hidden, hd, mlp) = if src.has("single_blocks.0.linear1.weight") {
            let (_, _, hd) = src.f32("single_blocks.0.norm.query_norm.scale")?;
            let (_, rows1, hidden) = src.q8("single_blocks.0.linear1.weight")?;
            let (_, _, k2) = src.q8("single_blocks.0.linear2.weight")?;
            if k2 <= hidden || rows1 != 3 * hidden + 2 * (k2 - hidden) {
                return Err(format!(
                    "unexpected single block shapes: hidden {hidden}, linear1 rows {rows1}, linear2 in {k2}"
                ));
            }
            (hidden, hd, k2 - hidden)
        } else {
            let (_, _, hd) = src.f32("double_blocks.0.img_attn.norm.query_norm.scale")?;
            let (_, _, hidden) = src.q8("double_blocks.0.img_attn.qkv.weight")?;
            let (_, _, mlp) = src.q8("double_blocks.0.img_mlp.2.weight")?;
            (hidden, hd, mlp)
        };
        if hd == 0 || hidden % hd != 0 {
            return Err(format!(
                "hidden {hidden} is not a multiple of head_dim {hd}"
            ));
        }
        let heads = hidden / hd;
        if hd % 8 != 0
            || hidden % cfg.chunk1 != 0
            || hidden % cfg.chunk2 != 0
            || mlp % cfg.chunk2 != 0
            || cfg.chunk1 % 32 != 0
            || cfg.chunk2 % 32 != 0
        {
            return Err(format!(
                "chunk sizes {}/{} do not fit hidden {hidden}, mlp {mlp}, head_dim {hd}",
                cfg.chunk1, cfg.chunk2
            ));
        }
        let scale = |name: String| -> Result<Vec<f32>, String> {
            let (v, _, k) = src.f32(&name)?;
            if k != hd {
                return Err(format!("{name}: length {k}, expected {hd}"));
            }
            Ok(v)
        };
        let unit = |name: String,
                    layout: Layout,
                    npu: &mut Option<Q8PackBatch<'_, 'a>>|
         -> Result<UnitLinear, String> {
            let (b, rows, k) = src.q8(&name)?;
            if k != hidden {
                return Err(format!("{name}: in features {k}, expected {hidden}"));
            }
            let lay = unit_layout(rows, cfg.chunk2, heads, hd, &layout);
            let paired = prefer_int8
                && layout.qkv.is_none()
                && k == 3072
                && rows == 18432
                && npu.as_ref().is_some_and(|c| c.cpu_rows_pct() == 0)
                && std::env::var("OXE_KLEIN_SWIGLU").as_deref() == Ok("1");
            let npu_lin = if paired {
                let paired = unit_layout(rows, 32, heads, 32, &layout);
                npu.as_mut()
                    .unwrap()
                    .offer_klein_gate(&name, b, &paired.perm)?
            } else {
                offer_npu(npu, &name, b, rows, k, Some(&lay.perm))?
            };
            // the CPU copy is built for a linear that stays on the CPU, and for an accelerator linear when rows are split
            let keep_cpu = matches!(npu, Some(c) if c.cpu_rows_pct() > 0);
            let w = if npu_lin.is_some() && !keep_cpu {
                None
            } else {
                Some(pack_rows(pool, b, rows, k, cfg.chunk1, Some(&lay.perm)))
            };
            Ok(UnitLinear {
                w,
                units: lay.units,
                mlp_unit: lay.mlp_unit,
                fused_gate: paired && npu_lin.is_some(),
                npu: npu_lin,
            })
        };
        let plain = |name: String,
                     want_rows: usize,
                     want_k: usize,
                     npu: &mut Option<Q8PackBatch<'_, 'a>>|
         -> Result<PlainLinear, String> {
            let (b, rows, k) = src.q8(&name)?;
            if rows != want_rows || k != want_k {
                return Err(format!(
                    "{name}: shape [{rows}][{k}], expected [{want_rows}][{want_k}]"
                ));
            }
            assert!(rows % G == 0);
            let npu_lin = offer_npu(npu, &name, b, rows, k, None)?;
            // the CPU copy is built for a linear that stays on the CPU, and for an accelerator linear when rows are split
            let keep_cpu = matches!(npu, Some(c) if c.cpu_rows_pct() > 0);
            let w = if npu_lin.is_some() && !keep_cpu {
                None
            } else {
                Some(pack_rows(pool, b, rows, k, cfg.chunk2, None))
            };
            Ok(PlainLinear { w, npu: npu_lin })
        };
        let n_double = count_blocks(src, "double_blocks", "img_attn.qkv.weight");
        let n_single = count_blocks(src, "single_blocks", "linear1.weight");
        let (npu, (doubles, singles)) = Q8PackBatch::load(npu, prefer_int8, |npu| {
            let mut doubles = Vec::with_capacity(n_double);
            for i in 0..n_double {
                // Place both attention projections consecutively before the MLPs.
                let proj = |s: &str, npu: &mut Option<Q8PackBatch<'_, 'a>>| {
                    plain(
                        format!("double_blocks.{i}.{s}_attn.proj.weight"),
                        hidden,
                        hidden,
                        npu,
                    )
                };
                let adjacent = prefer_int8 && std::env::var("OXE_KLEIN_ATTN").as_deref() == Ok("1");
                let img = adjacent.then(|| proj("img", npu)).transpose()?;
                let txt = adjacent.then(|| proj("txt", npu)).transpose()?;
                let stream = |s: &str,
                              projection: Option<PlainLinear>,
                              npu: &mut Option<Q8PackBatch<'_, 'a>>|
                 -> Result<Stream, String> {
                    let p = format!("double_blocks.{i}.{s}");
                    Ok(Stream {
                        qkv: unit(
                            format!("{p}_attn.qkv.weight"),
                            Layout {
                                qkv: Some(0),
                                mlp: None,
                            },
                            &mut *npu,
                        )?,
                        proj: match projection {
                            Some(p) => p,
                            None => proj(s, npu)?,
                        },
                        mlp0: unit(
                            format!("{p}_mlp.0.weight"),
                            Layout {
                                qkv: None,
                                mlp: Some((0, mlp, mlp)),
                            },
                            &mut *npu,
                        )?,
                        mlp2: plain(format!("{p}_mlp.2.weight"), hidden, mlp, &mut *npu)?,
                        q_scale: scale(format!("{p}_attn.norm.query_norm.scale"))?,
                        k_scale: scale(format!("{p}_attn.norm.key_norm.scale"))?,
                    })
                };
                doubles.push(Double {
                    img: stream("img", img, npu)?,
                    txt: stream("txt", txt, npu)?,
                });
            }
            let mut singles = Vec::with_capacity(n_single);
            for i in 0..n_single {
                let p = format!("single_blocks.{i}");
                singles.push(Single {
                    lin1: unit(
                        format!("{p}.linear1.weight"),
                        Layout {
                            qkv: Some(0),
                            mlp: Some((3 * hidden, 3 * hidden + mlp, mlp)),
                        },
                        npu,
                    )?,
                    lin2: plain(format!("{p}.linear2.weight"), hidden, hidden + mlp, npu)?,
                    q_scale: scale(format!("{p}.norm.query_norm.scale"))?,
                    k_scale: scale(format!("{p}.norm.key_norm.scale"))?,
                });
            }
            Ok((doubles, singles))
        })?;
        for st in doubles.iter().flat_map(|d| [&d.img, &d.txt]) {
            if st.mlp0.fused_gate {
                let valid =
                    st.mlp0
                        .npu
                        .as_ref()
                        .zip(st.mlp2.npu.as_ref())
                        .is_some_and(|(gate, down)| {
                            gate.session == down.session
                                && gate.dense_fmt().is_w8a8()
                                && gate.blobs.len() == 3
                                && down.kc == 3072
                                && gate.blobs.iter().all(|b| b.nt == 192)
                        });
                if !valid
                    || !npu.as_ref().is_some_and(|c| {
                        c.supports_w8a8_swiglu() && c.supports_batch() && !c.audit_on()
                    })
                {
                    return Err("Klein fused gate requires colocated W8A8 projections".into());
                }
            }
        }
        let m = FastModel {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            metal: false,
            pool,
            cfg,
            hidden,
            heads,
            hd,
            mlp,
            img_in: Mat::load(src, "img_in.weight")?,
            txt_in: Mat::load(src, "txt_in.weight")?,
            time_in: Mat::load(src, "time_in.in_layer.weight")?,
            time_out: Mat::load(src, "time_in.out_layer.weight")?,
            mod_img: Mat::load(src, "double_stream_modulation_img.lin.weight")?,
            mod_txt: Mat::load(src, "double_stream_modulation_txt.lin.weight")?,
            mod_single: Mat::load(src, "single_stream_modulation.lin.weight")?,
            final_ada: Mat::load(src, "final_layer.adaLN_modulation.1.weight")?,
            final_lin: Mat::load(src, "final_layer.linear.weight")?,
            doubles,
            singles,
            attention_store: None,
            step_scratch: Default::default(),
            txt_cache: None,
            first_block: None,
            clk: StageClock::default(),
            tune: LinTune::from_cfg(&cfg),
            last_times: ModelTimes::default(),
            npu,
            npu_check: npu_stats_env(),
            cancel: None,
            #[cfg(test)]
            legacy_delivery: false,
            #[cfg(test)]
            test_panel: None,
        };
        let h = hidden;
        for (name, mat, rows, k) in [
            ("img_in", &m.img_in, h, m.img_in.k),
            ("txt_in", &m.txt_in, h, m.txt_in.k),
            ("time_in.in_layer", &m.time_in, h, 256),
            ("time_in.out_layer", &m.time_out, h, h),
            ("double_stream_modulation_img", &m.mod_img, 6 * h, h),
            ("double_stream_modulation_txt", &m.mod_txt, 6 * h, h),
            ("single_stream_modulation", &m.mod_single, 3 * h, h),
            ("final_layer.adaLN_modulation.1", &m.final_ada, 2 * h, h),
            ("final_layer.linear", &m.final_lin, m.final_lin.rows, h),
        ] {
            if mat.rows != rows || mat.k != k {
                return Err(format!(
                    "{name}: shape [{}][{}], expected [{rows}][{k}]",
                    mat.rows, mat.k
                ));
            }
        }
        Ok(m)
    }

    fn panel_rows(&self) -> usize {
        #[cfg(test)]
        if let Some(rows) = self.test_panel {
            return rows;
        }
        HMX_ROWS
    }
    pub fn n_blocks(&self) -> (usize, usize) {
        (self.doubles.len(), self.singles.len())
    }

    /// Activation of a linear whose consumer is `lin_npu` (accelerator tiles in buffer `id`, or the
    /// CPU's int8 `Packed` with scale chunk `chunk`). Panics on an accelerator error (no error channel in `forward`).
    fn act_for(
        &self,
        lin_npu: Option<&NpuLinear>,
        id: usize,
        n: usize,
        k: usize,
        chunk: usize,
    ) -> ActBuf {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if self.metal {
            assert!(n <= 4608 && (1..=16384).contains(&k));
            return ActBuf {
                metal: Some((AlignedBytes::zeroed(4 * n * k), k)),
                packed: None,
                npu: None,
                n_npu: 0,
                audit: None,
            };
        }
        match (lin_npu, &self.npu) {
            (Some(nl), Some(ctx)) => {
                let audit = ctx.audit_on().then(|| ActAudit {
                    k,
                    rows: Mutex::new(HashMap::new()),
                });
                match self.split_of(lin_npu, n) {
                    Some((n_npu, _)) => {
                        let a = ctx
                            .act_zero_pad(nl.session, id, n_npu, k, nl.kc)
                            .unwrap_or_else(|e| panic!("npu activation: {e}"));
                        ActBuf {
                            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                            metal: None,
                            packed: Some(Packed::zeroed(n, k, chunk)),
                            npu: Some(a),
                            n_npu,
                            audit,
                        }
                    }
                    None => {
                        let a = ctx
                            .act_zero_pad(nl.session, id, n, k, nl.kc)
                            .unwrap_or_else(|e| panic!("npu activation: {e}"));
                        ActBuf {
                            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                            metal: None,
                            packed: None,
                            npu: Some(a),
                            n_npu: n,
                            audit,
                        }
                    }
                }
            }
            _ => ActBuf {
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                metal: None,
                packed: Some(Packed::zeroed(n, k, chunk)),
                npu: None,
                n_npu: 0,
                audit: None,
            },
        }
    }

    /// The token-row split of a call over `n` tokens of the linear `lin_npu` (None: unsplit, or a CPU linear).
    /// Used by both the activation allocation and the run, so that they cannot disagree.
    fn split_of(&self, lin_npu: Option<&NpuLinear>, n: usize) -> Option<(usize, usize)> {
        lin_npu?;
        row_split(self.npu.as_ref()?.cpu_rows_pct(), n)
    }

    /// Accelerator run of `nl` on `x` on a helper thread, while `cpu_phase` runs on this one. Returns the
    /// accelerator output (after the join) and the wall time of `cpu_phase`.
    fn overlapped(&self, nl: &NpuLinear, x: &NpuAct, cpu_phase: impl FnOnce()) -> (NpuOut, f64) {
        let ctx = self.npu.as_ref().expect("npu context");
        std::thread::scope(|s| {
            let helper = s.spawn(move || ctx.run(nl, x));
            let t = Instant::now();
            cpu_phase();
            let cpu_s = t.elapsed().as_secs_f64();
            let out = helper
                .join()
                .unwrap_or_else(|_| panic!("npu helper thread panicked"));
            (
                out.unwrap_or_else(|e| panic!("npu linear failed: {e}")),
                cpu_s,
            )
        })
    }

    fn note_rows(&self, npu_rows: usize, cpu_rows: usize, cpu_s: f64) {
        if let Some(ctx) = &self.npu {
            ctx.note_rows(npu_rows as u64, cpu_rows as u64, cpu_s);
        }
    }

    /// Run the accelerator for `nl` on activation `act`. Panics on error (the forward has no error channel).
    fn npu_run(&self, nl: &NpuLinear, act: &ActBuf) -> NpuOut {
        let ctx = self.npu.as_ref().expect("npu context");
        let x = act
            .npu
            .as_ref()
            .expect("an accelerator linear needs its accelerator activation");
        ctx.run(nl, x)
            .unwrap_or_else(|e| panic!("npu linear failed: {e}"))
    }

    fn full_image_rows(&self, ul: &UnitLinear, n: usize) -> bool {
        let (Some(nl), Some(ctx)) = (&ul.npu, &self.npu) else {
            return false;
        };
        matches!(n, 4096 | 4608)
            && nl.image_columns(0).is_some()
            && ctx.act_bytes() >= 2 * n * nl.k
            && ctx.out_bytes() >= 2 * n * 9216
            && nl.blobs.iter().all(|b| b.nt == 288)
            && ul
                .units
                .iter()
                .all(|u| u.rg.start * G / 9216 == (u.rg.end * G - 1) / 9216)
    }

    /// `run_units` for either path. On the accelerator: one run, then the outputs are delivered to
    /// the same sinks in the same (unit, token) contract, on the CPU pool.
    fn run_units_any<F>(
        &self,
        ul: &UnitLinear,
        act: &ActBuf,
        n: usize,
        scratch_len: usize,
        sink: F,
    ) -> Result<(), &'static str>
    where
        F: Fn(UnitKind, usize, &[f32], &mut [f32]) + Sync,
    {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if self.metal {
            let w = ul.w.as_ref().ok_or("missing packed weights")?;
            let result = metal_linear(self.pool, act, w, n)?;
            let mut vals = JobScratch::take(&ROW_BUF, scratch_len);
            for (t, row) in result.chunks_exact(w.n()).enumerate() {
                for unit in &ul.units {
                    sink(
                        unit.kind,
                        t,
                        &row[unit.rg.start * G..unit.rg.end * G],
                        &mut vals,
                    );
                }
            }
            return Ok(());
        }
        let Some(nl) = &ul.npu else {
            run_units(
                self.pool,
                &self.clk,
                &self.tune,
                act.cpu(),
                ul,
                n,
                0,
                scratch_len,
                sink,
            );
            return Ok(());
        };
        let t_all = Instant::now();
        if self.full_image_rows(ul, n) {
            // Pack X once. Each slab spans complete attention heads or MLP pairs.
            // Consume it before the next synchronous command reuses Y.
            for (i, blob) in nl.blobs.iter().enumerate() {
                let part = nl.image_columns(i).unwrap();
                let start = blob.ot0 as usize * 32 / G;
                let end = start + part.o / G;
                let units = ul
                    .units
                    .iter()
                    .filter(|u| u.rg.start >= start && u.rg.end <= end)
                    .map(|u| Unit {
                        kind: u.kind,
                        rg: u.rg.start - start..u.rg.end - start,
                    })
                    .collect();
                let local = UnitLinear {
                    units,
                    mlp_unit: ul.mlp_unit,
                    w: None,
                    npu: None,
                    fused_gate: false,
                };
                let out = self.npu_run(&part, act);
                self.deliver_units(
                    &local,
                    &part,
                    out,
                    n,
                    scratch_len,
                    act.audit.as_ref(),
                    &sink,
                );
            }
            clk_add(&self.clk.units, t_all);
            self.note_rows(n, 0, 0.);
            return Ok(());
        }
        match self.split_of(ul.npu.as_ref(), n) {
            None => {
                let out = self.npu_run(nl, act);
                self.deliver_units(ul, nl, out, n, scratch_len, act.audit.as_ref(), &sink);
                clk_add(&self.clk.units, t_all);
                self.note_rows(n, 0, 0.0);
            }
            Some((n_npu, _)) => {
                // the CPU phase (token groups n_npu / G ..) runs while the accelerator does tokens ..n_npu;
                // run_units times its own phase, so only the rest of the call is added here
                let x = act
                    .npu
                    .as_ref()
                    .expect("a split linear has an accelerator activation");
                let (out, cpu_s) = self.overlapped(nl, x, || {
                    run_units(
                        self.pool,
                        &self.clk,
                        &self.tune,
                        act.cpu(),
                        ul,
                        n,
                        n_npu / G,
                        scratch_len,
                        &sink,
                    )
                });
                self.deliver_units(ul, nl, out, n_npu, scratch_len, act.audit.as_ref(), &sink);
                let rest = t_all
                    .elapsed()
                    .saturating_sub(Duration::from_secs_f64(cpu_s));
                self.clk.units.fetch_add(rest.as_nanos() as u64, Relaxed);
                self.note_rows(n_npu, n - n_npu, cpu_s);
            }
        }
        Ok(())
    }

    /// `run_plain` for either path (see [`FastModel::run_units_any`]).
    fn run_plain_any<F>(
        &self,
        pl: &PlainLinear,
        act: &ActBuf,
        n: usize,
        sink: F,
    ) -> Result<(), &'static str>
    where
        F: Fn(usize, usize, &[f32]) + Sync,
    {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if self.metal {
            let w = pl.w.as_ref().ok_or("missing packed weights")?;
            let result = metal_linear(self.pool, act, w, n)?;
            for (t, row) in result.chunks_exact(w.n()).enumerate() {
                sink(t, 0, row);
            }
            return Ok(());
        }
        let Some(nl) = &pl.npu else {
            run_plain(self.pool, &self.clk, &self.tune, act.cpu(), pl, n, 0, sink);
            return Ok(());
        };
        let t_all = Instant::now();
        match self.split_of(pl.npu.as_ref(), n) {
            None => {
                let out = self.npu_run(nl, act);
                self.deliver_plain(out, nl, n, act.audit.as_ref(), &sink);
                clk_add(&self.clk.plain, t_all);
                self.note_rows(n, 0, 0.0);
            }
            Some((n_npu, _)) => {
                let x = act
                    .npu
                    .as_ref()
                    .expect("a split linear has an accelerator activation");
                let (out, cpu_s) = self.overlapped(nl, x, || {
                    run_plain(
                        self.pool,
                        &self.clk,
                        &self.tune,
                        act.cpu(),
                        pl,
                        n,
                        n_npu / G,
                        &sink,
                    )
                });
                self.deliver_plain(out, nl, n_npu, act.audit.as_ref(), &sink);
                let rest = t_all
                    .elapsed()
                    .saturating_sub(Duration::from_secs_f64(cpu_s));
                self.clk.plain.fetch_add(rest.as_nanos() as u64, Relaxed);
                self.note_rows(n_npu, n - n_npu, cpu_s);
            }
        }
        Ok(())
    }

    /// Delivers the accelerator output of a unit linear `nl`: every (unit, real token) once. The row tiles
    /// (32 tokens each) are split evenly over the pool threads; a thread reads each unit's columns of its
    /// tile with one `tile_rows` call and then hands out the rows token by token. With the audit on, the
    /// audited tokens (`audit`) are checked against the exact product on every `AUDIT_OUTPUT_STRIDE`-th output.
    #[allow(clippy::too_many_arguments)]
    fn deliver_units<F>(
        &self,
        ul: &UnitLinear,
        nl: &NpuLinear,
        out: NpuOut,
        n: usize,
        scratch_len: usize,
        audit: Option<&ActAudit>,
        sink: F,
    ) where
        F: Fn(UnitKind, usize, &[f32], &mut [f32]) + Sync,
    {
        #[cfg(test)]
        if self.legacy_delivery {
            return self.deliver_units_legacy(ul, nl, out, n, scratch_len, audit, sink);
        }
        let ctx = self.npu.as_ref().expect("npu context");
        let max_nr = ul.units.iter().map(|u| u.rg.len() * G).max().unwrap_or(0);
        let split = even_split(n.div_ceil(TILE), self.pool.nthreads());
        let check = self.npu_check;
        let t_run = Instant::now();
        let busy_max = AtomicU64::new(0);
        self.pool.run_job(&|pc| {
            let t_me = Instant::now();
            let mut block = JobScratch::take(&TILE_BUF, TILE * max_nr);
            let mut vals = JobScratch::take(&ROW_BUF, scratch_len);
            let (mut nonfinite, mut max_abs) = (0u64, 0.0f32);
            for rt in split[pc.tid].clone() {
                // real tokens of this row tile (the rest is padding and is not delivered)
                let rows = (n - TILE * rt).min(TILE);
                let xrows: Vec<Option<Vec<f32>>> =
                    (0..rows).map(|r| audit_row(audit, TILE * rt + r)).collect();
                for unit in &ul.units {
                    let nr = unit.rg.len() * G;
                    let base = unit.rg.start * G;
                    let blk = &mut block[..TILE * nr];
                    // SAFETY: the accelerator run has finished; nothing writes the output meanwhile.
                    unsafe { out.tile_rows(rt, base, nr, blk) };
                    for r in 0..rows {
                        let t = TILE * rt + r;
                        let row: &[f32] = &blk[r * nr..(r + 1) * nr];
                        if check {
                            scan_values(row, &mut nonfinite, &mut max_abs);
                        }
                        if let Some(x) = &xrows[r] {
                            let ns: Vec<usize> = (0..nr)
                                .step_by(AUDIT_OUTPUT_STRIDE)
                                .map(|i| base + i)
                                .collect();
                            ctx.audit_rows(nl, x, &|m: usize| row[m - base], &ns);
                        }
                        sink(unit.kind, t, row, &mut vals);
                    }
                }
            }
            if check {
                ctx.note_values(nonfinite, max_abs);
            }
            let d = t_me.elapsed().as_nanos() as u64;
            self.clk.units_busy.fetch_add(d, Relaxed);
            busy_max.fetch_max(d, Relaxed);
        });
        self.clk
            .units_busy_max
            .fetch_add(busy_max.load(Relaxed), Relaxed);
        ctx.add_unpack(t_run.elapsed().as_secs_f64());
    }

    /// Delivers the accelerator output of a plain linear `nl`: every (token, column) once, as the sink contract
    /// `(token, first column, z)` (audit as in [`FastModel::deliver_units`]). Row tiles are split over the threads
    /// as there; a tile uses a whole row up to 8192 columns, then pieces of 2048 columns
    /// (at most 1 MiB of f32 scratch per tile).
    fn deliver_plain<F>(
        &self,
        out: NpuOut,
        nl: &NpuLinear,
        n: usize,
        audit: Option<&ActAudit>,
        sink: F,
    ) where
        F: Fn(usize, usize, &[f32]) + Sync,
    {
        #[cfg(test)]
        if self.legacy_delivery {
            return self.deliver_plain_legacy(out, nl, n, audit, sink);
        }
        let ctx = self.npu.as_ref().expect("npu context");
        let o = out.lay.o;
        let pw = if TILE * o * 4 <= 1 << 20 {
            o
        } else {
            2048.min(o)
        };
        let split = even_split(n.div_ceil(TILE), self.pool.nthreads());
        let check = self.npu_check;
        let t_run = Instant::now();
        let busy_max = AtomicU64::new(0);
        self.pool.run_job(&|pc| {
            let t_me = Instant::now();
            let mut block = JobScratch::take(&TILE_BUF, TILE * pw);
            // the whole rows of the audited tokens, assembled from the pieces (audit only)
            let mut full = JobScratch::take(&ROW_BUF, if audit.is_some() { TILE * o } else { 0 });
            let (mut nonfinite, mut max_abs) = (0u64, 0.0f32);
            for rt in split[pc.tid].clone() {
                let rows = (n - TILE * rt).min(TILE);
                let xrows: Vec<Option<Vec<f32>>> =
                    (0..rows).map(|r| audit_row(audit, TILE * rt + r)).collect();
                for c0 in (0..o).step_by(pw) {
                    let len = pw.min(o - c0);
                    let blk = &mut block[..TILE * len];
                    // SAFETY: as in `deliver_units`.
                    unsafe { out.tile_rows(rt, c0, len, blk) };
                    for r in 0..rows {
                        let row: &[f32] = &blk[r * len..(r + 1) * len];
                        if check {
                            scan_values(row, &mut nonfinite, &mut max_abs);
                        }
                        if xrows[r].is_some() {
                            full[r * o + c0..r * o + c0 + len].copy_from_slice(row);
                        }
                        sink(TILE * rt + r, c0, row);
                    }
                }
                for (r, x) in xrows.iter().enumerate() {
                    if let Some(x) = x {
                        let row = &full[r * o..(r + 1) * o];
                        let ns: Vec<usize> = (0..o).step_by(AUDIT_OUTPUT_STRIDE).collect();
                        ctx.audit_rows(nl, x, &|m: usize| row[m], &ns);
                    }
                }
            }
            if check {
                ctx.note_values(nonfinite, max_abs);
            }
            let d = t_me.elapsed().as_nanos() as u64;
            self.clk.plain_busy.fetch_add(d, Relaxed);
            busy_max.fetch_max(d, Relaxed);
        });
        self.clk
            .plain_busy_max
            .fetch_add(busy_max.load(Relaxed), Relaxed);
        ctx.add_unpack(t_run.elapsed().as_secs_f64());
    }

    // Frozen 37da7f0 row-wise oracle; compiled only for delivery regression tests.
    #[cfg(test)]
    #[expect(clippy::too_many_arguments)]
    fn deliver_units_legacy<F>(
        &self,
        ul: &UnitLinear,
        nl: &NpuLinear,
        out: NpuOut,
        n: usize,
        scratch_len: usize,
        audit: Option<&ActAudit>,
        sink: F,
    ) where
        F: Fn(UnitKind, usize, &[f32], &mut [f32]) + Sync,
    {
        let ctx = self.npu.as_ref().expect("npu context");
        let max_nr = ul.units.iter().map(|u| u.rg.len() * G).max().unwrap_or(0);
        let split = even_split(n, self.pool.nthreads());
        let check = self.npu_check;
        let t_run = Instant::now();
        let busy_max = AtomicU64::new(0);
        self.pool.run_job(&|pc| {
            let t_me = Instant::now();
            let mut row = JobScratch::take(&TILE_BUF, max_nr);
            let mut vals = JobScratch::take(&ROW_BUF, scratch_len);
            let (mut nonfinite, mut max_abs) = (0u64, 0.0f32);
            for t in split[pc.tid].clone() {
                let xrow = audit_row(audit, t);
                for unit in &ul.units {
                    let nr = unit.rg.len() * G;
                    let base = unit.rg.start * G;
                    let r = &mut row[..nr];
                    // SAFETY: the accelerator run has finished; nothing writes the output meanwhile.
                    unsafe { out.row(t, base, r) };
                    let r: &[f32] = r;
                    if check {
                        scan_values(r, &mut nonfinite, &mut max_abs);
                    }
                    if let Some(x) = &xrow {
                        let ns: Vec<usize> = (0..nr)
                            .step_by(AUDIT_OUTPUT_STRIDE)
                            .map(|i| base + i)
                            .collect();
                        ctx.audit_rows(nl, x, &|m: usize| r[m - base], &ns);
                    }
                    sink(unit.kind, t, r, &mut vals);
                }
            }
            if check {
                ctx.note_values(nonfinite, max_abs);
            }
            let d = t_me.elapsed().as_nanos() as u64;
            self.clk.units_busy.fetch_add(d, Relaxed);
            busy_max.fetch_max(d, Relaxed);
        });
        self.clk
            .units_busy_max
            .fetch_add(busy_max.load(Relaxed), Relaxed);
        ctx.add_unpack(t_run.elapsed().as_secs_f64());
    }

    // Frozen 37da7f0 row-wise oracle; compiled only for delivery regression tests.
    #[cfg(test)]
    fn deliver_plain_legacy<F>(
        &self,
        out: NpuOut,
        nl: &NpuLinear,
        n: usize,
        audit: Option<&ActAudit>,
        sink: F,
    ) where
        F: Fn(usize, usize, &[f32]) + Sync,
    {
        let ctx = self.npu.as_ref().expect("npu context");
        let o = out.lay.o;
        let split = even_split(n, self.pool.nthreads());
        let check = self.npu_check;
        let t_run = Instant::now();
        let busy_max = AtomicU64::new(0);
        self.pool.run_job(&|pc| {
            let t_me = Instant::now();
            let mut row = JobScratch::take(&TILE_BUF, o);
            let (mut nonfinite, mut max_abs) = (0u64, 0.0f32);
            for t in split[pc.tid].clone() {
                // SAFETY: as in `deliver_units`.
                unsafe { out.row(t, 0, &mut row) };
                if check {
                    scan_values(&row, &mut nonfinite, &mut max_abs);
                }
                if let Some(x) = audit_row(audit, t) {
                    let ns: Vec<usize> = (0..o).step_by(AUDIT_OUTPUT_STRIDE).collect();
                    ctx.audit_rows(nl, &x, &|m: usize| row[m], &ns);
                }
                sink(t, 0, &row);
            }
            if check {
                ctx.note_values(nonfinite, max_abs);
            }
            let d = t_me.elapsed().as_nanos() as u64;
            self.clk.plain_busy.fetch_add(d, Relaxed);
            busy_max.fetch_max(d, Relaxed);
        });
        self.clk
            .plain_busy_max
            .fetch_add(busy_max.load(Relaxed), Relaxed);
        ctx.add_unpack(t_run.elapsed().as_secs_f64());
    }

    /// One stream's qkv into the joint attention store at token offset `off`.
    #[allow(clippy::too_many_arguments)]
    fn stream_qkv(
        &self,
        st: &Stream,
        x: &[f32],
        n_s: usize,
        off: usize,
        shift: &[f32],
        scale: &[f32],
        pe: &[f32],
        store: &AttnStore,
    ) -> Result<(), &'static str> {
        let (h, hd) = (self.hidden, self.hd);
        if self.npu.is_some() && n_s > self.panel_rows() && !self.full_image_rows(&st.qkv, n_s) {
            for (i, rows) in x
                .chunks(balanced_panel(n_s, self.panel_rows()) * h)
                .enumerate()
            {
                self.stream_qkv(
                    st,
                    rows,
                    rows.len() / h,
                    off + i * balanced_panel(n_s, self.panel_rows()),
                    shift,
                    scale,
                    pe,
                    store,
                )?;
            }
            return Ok(());
        }
        let x1 = self.act_for(st.qkv.npu.as_ref(), 0, n_s, h, self.cfg.chunk1);
        norm_mod_quant(self.pool, &self.clk, x, n_s, h, shift, scale, &x1);
        let pe_w = (hd / 2) * 4;
        self.run_units_any(&st.qkv, &x1, n_s, hd, |kind, t, row, vals| {
            let tt = off + t;
            // SAFETY: every (unit, token) is delivered exactly once (`Share`), and units write disjoint cells.
            unsafe {
                match kind {
                    UnitKind::Q(head) => store.put_qk(
                        head,
                        tt,
                        true,
                        row,
                        &st.q_scale,
                        &pe[tt * pe_w..(tt + 1) * pe_w],
                        vals,
                    ),
                    UnitKind::K(head) => store.put_qk(
                        head,
                        tt,
                        false,
                        row,
                        &st.k_scale,
                        &pe[tt * pe_w..(tt + 1) * pe_w],
                        vals,
                    ),
                    UnitKind::V(head) => store.put_v(head, tt, row),
                    UnitKind::Mlp(_) => unreachable!("qkv linear has no MLP units"),
                }
            }
        })?;
        Ok(())
    }

    /// `x += gate * W x_q` for a plain linear, in place on the residual stream `x` (`[n][h]`).
    fn plain_residual(
        &self,
        pl: &PlainLinear,
        xq: &ActBuf,
        n_s: usize,
        gate: &[f32],
        x: &mut [f32],
    ) -> Result<(), &'static str> {
        let h = self.hidden;
        let ptr = SyncPtr(x.as_mut_ptr());
        self.run_plain_any(pl, xq, n_s, |t, c0, z| {
            // SAFETY: (row block, token) is delivered exactly once, so these columns of row t are ours; row t is real.
            let dst = unsafe { std::slice::from_raw_parts_mut(ptr.get().add(t * h + c0), z.len()) };
            for j in 0..z.len() {
                dst[j] += gate[c0 + j] * z[j];
            }
        })?;
        Ok(())
    }

    fn image_attention(
        &self,
        store: &mut AttnStore,
        out: &mut [f32],
        double: Option<&Double>,
    ) -> Result<bool, &'static str> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if self.metal {
            use oxe_gpu::image::metal::{Batch, Stage};
            let (buf, _) = store.gpu.as_ref().ok_or("missing Metal QKV")?;
            // SAFETY: all per-row producers have joined. Storage is f32 aligned.
            let x =
                unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<f32>(), buf.len() / 4) };
            let mut plan = Batch::new([1, store.n, 3 * 3072], &[Stage::Attention128], true)?;
            plan.run(x)?;
            out.copy_from_slice(&plan.read()?);
            return Ok(false);
        }
        let Some(src) = &store.hmx else {
            attention(self.pool, store, self.cfg.key_chunk, out);
            return Ok(false);
        };
        // SAFETY: Q/K/V producers have joined and no writer runs during dispatch.
        let src = unsafe { std::slice::from_raw_parts(src.as_ptr(), src.len()) };
        let ctx = self.npu.as_ref().unwrap();
        let q8 = src.len() == 24 * store.n * (256 + 2 * 136);
        let pair = double
            .filter(|_| q8)
            .and_then(|d| Some((d.txt.proj.npu.as_ref()?, d.img.proj.npu.as_ref()?)))
            .filter(|(t, i)| ctx.supports_batch() && t.kc == 3072 && i.kc == 3072);
        let n = store.n;

        let stride = n * if q8 { 136 } else { 128 };
        let kv_bytes = 24 * stride * if q8 { 1 } else { 2 };
        let mut cached = None;
        let mut start = 0;
        while start < n {
            let proj = pair.map(|(t, i)| if start == 0 { t } else { i });
            let session = proj.map_or(0, |l| l.session);
            let count = if proj.is_some() && start == 0 {
                512
            } else {
                (n - start).min(1536)
            };
            // FP16 KV occupies 54 MiB. Use the free 108 MiB projection
            // mapping for Q and KV, returning the panel into activation zero.
            let activation = ctx.act_buf_info(session, 0).unwrap();
            let output = ctx.out_buf_info(session).unwrap();
            let (buf, target) = if q8 {
                (activation, output)
            } else {
                (output, activation)
            };
            const Q_BYTES: usize = 1536 * 3072 * 2;
            let len = Q_BYTES + 2 * kv_bytes;
            assert!(len <= buf.len);
            // SAFETY: activation zero is free after the last QKV projection.
            // Single-block MLP data lives in activation one or CPU scratch.
            let dst = unsafe { std::slice::from_raw_parts_mut(buf.ptr, len) };
            if cached != Some(session) {
                panel_chunks(self.pool, &mut dst[Q_BYTES..], 256 << 10, |i, part| {
                    part.copy_from_slice(&src[n * 3072 * 2 + i * (256 << 10)..][..part.len()]);
                });
                cached = Some(session);
            }
            panel_chunks(
                self.pool,
                &mut dst[..24 * count * 256],
                count * 256,
                |head, part| {
                    let from = (head * n + start) * 256;
                    part.copy_from_slice(&src[from..from + part.len()]);
                },
            );
            let mut flags = if std::env::var("OXE_IMAGE_HMX_FAST_EXP").as_deref() == Ok("0") {
                oxn::AttnFlags(0)
            } else {
                oxn::AttnFlags::FAST_EXP
            };
            if q8 {
                flags |= oxn::AttnFlags::KV_Q8;
            }
            let mut args = oxn::AttnParams {
                q_slot: buf.slot,
                kv_slot: buf.slot,
                k_off: Q_BYTES as u32,
                v_off: (Q_BYTES + kv_bytes) as u32,
                o_slot: target.slot,
                nq: count as u32,
                nkv: n as u32,
                hq: 24,
                hkv: 24,
                head_dim: 128,
                flags,
                kv_head_stride_elems: stride as u32,
                ..Default::default()
            }
            .with_scale(1.);
            let panel = &mut out[start * 3072..(start + count) * 3072];
            if let Some(lin) = proj {
                let mid = ctx.act(session, 1, count, 3072, 3072).unwrap();
                args.o_slot = mid.slot;
                args.flags |= oxn::AttnFlags::OUT_HMX_TILES;
                let result = ctx
                    .run_attn_and_linear(&args, lin, &mid)
                    .expect("Klein attention projection");
                let ptr = SyncPtr(panel.as_mut_ptr());
                self.deliver_plain(result, lin, count, None, |t, c, z| {
                    // SAFETY: each delivered row segment is exclusive in this panel.
                    unsafe {
                        ptr.get()
                            .add(t * 3072 + c)
                            .copy_from_nonoverlapping(z.as_ptr(), z.len())
                    };
                });
            } else {
                ctx.run_attn(session, &args).expect("Klein HMX attention");
                assert!(panel.len() * 2 <= target.len && target.ptr.cast::<u16>().is_aligned());
                // SAFETY: the completed non-tiled output is contiguous FP16.
                let halves = unsafe { std::slice::from_raw_parts(target.ptr.cast(), panel.len()) };
                panel_chunks(self.pool, panel, 32 * 3072, |i, part| {
                    oxn::tiles::halfs_to_f32s(&halves[i * 32 * 3072..][..part.len()], part)
                });
            }
            start += count;
        }
        Ok(pair.is_some())
    }

    /// Second half of a double-block stream: proj of the attention rows, then the gated MLP.
    #[allow(clippy::too_many_arguments)]
    fn stream_post(
        &self,
        st: &Stream,
        x: &mut [f32],
        n_s: usize,
        off: usize,
        attn: &[f32],
        m: &[f32],
        projected: bool,
    ) -> Result<(), &'static str> {
        let (h, mlp) = (self.hidden, self.mlp);
        if self.npu.is_some() && n_s > self.panel_rows() {
            for (i, rows) in x
                .chunks_mut(balanced_panel(n_s, self.panel_rows()) * h)
                .enumerate()
            {
                self.stream_post(
                    st,
                    rows,
                    rows.len() / h,
                    off + i * balanced_panel(n_s, self.panel_rows()),
                    attn,
                    m,
                    projected,
                )?;
            }
            return Ok(());
        }
        let (gate1, shift2, scale2, gate2) = (
            &m[2 * h..3 * h],
            &m[3 * h..4 * h],
            &m[4 * h..5 * h],
            &m[5 * h..6 * h],
        );
        // buffer 0 holds proj's input, then mlp.0's (proj has finished); buffer 1 holds mlp.2's input
        if projected {
            for (row, z) in x.chunks_exact_mut(h).zip(attn[off * h..].chunks_exact(h)) {
                for i in 0..h {
                    row[i] += gate1[i] * z[i];
                }
            }
        } else {
            let xa = self.act_for(st.proj.npu.as_ref(), 0, n_s, h, self.cfg.chunk2);
            quant_rows(self.pool, &self.clk, attn, off, h, n_s, &xa, 0);
            self.plain_residual(&st.proj, &xa, n_s, gate1, x)?;
        }
        let xm = self.act_for(st.mlp0.npu.as_ref(), 0, n_s, h, self.cfg.chunk1);
        norm_mod_quant(self.pool, &self.clk, x, n_s, h, shift2, scale2, &xm);
        let xh = self.act_for(st.mlp2.npu.as_ref(), 1, n_s, mlp, self.cfg.chunk2);
        let u_len = st.mlp0.mlp_unit;
        if st.mlp0.fused_gate {
            let ctx = self.npu.as_ref().unwrap();
            let down = st.mlp2.npu.as_ref().unwrap();
            let out = ctx
                .run_swiglu_and_down(
                    st.mlp0.npu.as_ref().unwrap(),
                    down,
                    xm.npu.as_ref().unwrap(),
                    xh.npu.as_ref().unwrap(),
                )
                .expect("Klein SwiGLU");
            let ptr = SyncPtr(x.as_mut_ptr());
            self.deliver_plain(out, down, n_s, None, |t, c, z| {
                // SAFETY: deliver_plain assigns disjoint residual row segments.
                let dst =
                    unsafe { std::slice::from_raw_parts_mut(ptr.get().add(t * h + c), z.len()) };
                for i in 0..z.len() {
                    dst[i] += gate2[c + i] * z[i];
                }
            });
            return Ok(());
        }
        self.run_units_any(&st.mlp0, &xm, n_s, u_len, |kind, t, row, vals| {
            if let UnitKind::Mlp(u) = kind {
                sinks::silu_gate(&row[..2 * u_len], &mut vals[..u_len]);
                // SAFETY: (MLP unit u, token t) is delivered exactly once; whole chunks of columns u*U.. of token t.
                unsafe { xh.put(t, u * u_len, &vals[..u_len]) };
            }
        })?;
        self.plain_residual(&st.mlp2, &xh, n_s, gate2, x)?;
        Ok(())
    }

    #[expect(clippy::too_many_arguments)]
    fn single_block(
        &self,
        sb: &Single,
        x: &mut [f32],
        n: usize,
        pe: &[f32],
        m: &[f32],
        attn_secs: &mut f64,
        store: &mut AttnStore,
        attn: &mut [f32],
        gated: &mut Vec<f32>,
    ) -> Result<(), &'static str> {
        let (h, hd, mlp) = (self.hidden, self.hd, self.mlp);
        let (shift, scale, gate) = (&m[..h], &m[h..2 * h], &m[2 * h..3 * h]);
        let t_al = Instant::now();
        // buffer 0: linear1's input; buffer 1: linear2's input (filled during linear1)
        // Only linears are panelled. All rows share one attention store.
        // Preserve the gated MLP branch across reuse of the DMA buffers.
        let panel = if sb.lin1.npu.is_some() || sb.lin2.npu.is_some() {
            balanced_panel(n, self.panel_rows())
        } else {
            n
        };
        if panel < n {
            gated.resize(n.checked_mul(mlp).expect("MLP scratch overflow"), 0.);
        }
        let scratch = SyncPtr(gated.as_mut_ptr());
        let mut x2 = (panel == n)
            .then(|| self.act_for(sb.lin2.npu.as_ref(), 1, panel, h + mlp, self.cfg.chunk2));
        clk_add(&self.clk.alloc, t_al);
        let first_panel = if self.full_image_rows(&sb.lin1, n) {
            n
        } else {
            panel
        };
        for (i, rows) in x.chunks(first_panel * h).enumerate() {
            let count = rows.len() / h;
            let x1 = self.act_for(sb.lin1.npu.as_ref(), 0, count, h, self.cfg.chunk1);
            norm_mod_quant(self.pool, &self.clk, rows, count, h, shift, scale, &x1);
            let u_len = sb.lin1.mlp_unit;
            let pe_w = (hd / 2) * 4;
            self.run_units_any(&sb.lin1, &x1, count, hd.max(u_len), |kind, t, row, vals| {
                let t = i * first_panel + t;
                // SAFETY: every (unit, token) is delivered exactly once (`Share`); MLP unit u
                // covers whole chunks of columns h + u*U.. of token t.
                unsafe {
                    match kind {
                        UnitKind::Q(head) => store.put_qk(
                            head,
                            t,
                            true,
                            row,
                            &sb.q_scale,
                            &pe[t * pe_w..(t + 1) * pe_w],
                            vals,
                        ),
                        UnitKind::K(head) => store.put_qk(
                            head,
                            t,
                            false,
                            row,
                            &sb.k_scale,
                            &pe[t * pe_w..(t + 1) * pe_w],
                            vals,
                        ),
                        UnitKind::V(head) => store.put_v(head, t, row),
                        UnitKind::Mlp(u) => {
                            sinks::silu_gate(&row[..2 * u_len], &mut vals[..u_len]);
                            if panel == n {
                                x2.as_ref().unwrap().put(t, h + u * u_len, &vals[..u_len]);
                            } else {
                                // Each delivered token/unit owns this distinct in-bounds slice.
                                scratch
                                    .get()
                                    .add(t * mlp + u * u_len)
                                    .copy_from_nonoverlapping(vals.as_ptr(), u_len);
                            }
                        }
                    }
                }
            })?;
        }
        let t0 = Instant::now();
        self.image_attention(store, attn, None)?;
        *attn_secs += t0.elapsed().as_secs_f64();
        for (i, rows) in x.chunks_mut(panel * h).enumerate() {
            let count = rows.len() / h;
            let tail = (count != panel)
                .then(|| self.act_for(sb.lin2.npu.as_ref(), 1, count, h + mlp, self.cfg.chunk2));
            let dst = tail.as_ref().unwrap_or_else(|| {
                x2.get_or_insert_with(|| {
                    self.act_for(sb.lin2.npu.as_ref(), 1, panel, h + mlp, self.cfg.chunk2)
                })
            });
            quant_rows(self.pool, &self.clk, attn, i * panel, h, count, dst, 0);
            if panel < n {
                quant_rows(self.pool, &self.clk, gated, i * panel, mlp, count, dst, h);
            }
            self.plain_residual(&sb.lin2, dst, count, gate, rows)?;
        }
        Ok(())
    }
}

impl FastModel<'_> {
    /// Reset request state on every bind, including strict and disabled requests.
    pub fn temporal_cache(&mut self, mode: &str, steps: usize) {
        self.first_block =
            FirstBlock::configured(mode, steps, std::env::var("OXE_KLEIN_FBC").ok().as_deref());
    }
    pub fn temporal_hits(&self) -> usize {
        self.first_block.as_ref().map_or(0, |c| c.hits)
    }

    pub fn enable_first_block_cache(&mut self) {
        self.temporal_cache("turbo", 3);
    }
    pub fn with_cancel(mut self, cancel: Arc<AtomicBool>) -> Self {
        self.cancel = Some(cancel);
        self
    }

    fn cancelled(&self) -> bool {
        self.cancel.as_ref().is_some_and(|c| c.load(Relaxed))
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn metal_linear(
    pool: &Workers,
    x: &ActBuf,
    w: &Packed,
    n: usize,
) -> Result<Vec<f32>, &'static str> {
    use oxe_gpu::image::metal::{Batch, Stage};
    let (buf, k) = x.metal.as_ref().ok_or("missing Metal activation")?;
    let k = *k;
    if buf.len() != 4 * n * k || w.k() != k || n > 4608 || k > 16384 || w.n() > 32768 || k == 0 {
        return Err("unsupported Metal projection");
    }
    // SAFETY: producers have joined and the full aligned activation is initialized.
    let input = unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<f32>(), n * k) };
    let mut result = vec![0.; n * w.n()];
    // Keep input, output and weights within the batch allocation limit.
    let width = ((320usize << 20) - 4 * input.len()) / (4 * k + 2 * n);
    let width = width.min(16384) / 64 * 64;
    if width == 0 {
        return Err("Metal projection exceeds budget");
    }
    for start in (0..w.n()).step_by(width) {
        let count = width.min(w.n() - start);
        let mut weights = vec![0.; count * k];
        panel_chunks(pool, &mut weights, 32 * k, |i, part| {
            for (j, row) in part.chunks_exact_mut(k).enumerate() {
                row.copy_from_slice(&w.dequantize(start + i * 32 + j));
            }
        });
        let mut plan = Batch::new(
            [1, n, k],
            &[Stage::Dit {
                weights: &weights,
                channels: count,
            }],
            true,
        )?;
        plan.run(input)?;
        for (row, src) in result
            .chunks_exact_mut(w.n())
            .zip(plan.read()?.chunks_exact(count))
        {
            row[start..start + count].copy_from_slice(src);
        }
    }
    Ok(result)
}

impl DitBackend for FastModel<'_> {
    fn name(&self) -> &'static str {
        "cpu-int8-smmla"
    }

    fn forward(&mut self, input: &ModelInput) -> Vec<f32> {
        self.try_forward(input).expect("CPU or NPU DiT forward")
    }
}
impl FastModel<'_> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    /// Explicit mixed precision Klein forward. Per-call attention and prompt
    /// state cannot be reused by the regular backend.
    pub fn forward_metal(&mut self, input: &ModelInput) -> Result<Vec<f32>, &'static str> {
        if self.npu.is_some()
            || self.cfg.chunk1 != 32
            || self.cfg.chunk2 != 32
            || self.mlp != 9216
            || self.first_block.is_some()
            || self.heads != 24
            || self.hd != 128
            || input.n_img != 4096
            || input.n_txt != 512
        {
            return Err("unsupported Metal Klein configuration");
        }
        self.attention_store = None;
        self.step_scratch = Default::default();
        self.txt_cache = None;
        self.metal = true;
        let result = self.try_forward(input);
        self.metal = false;
        self.attention_store = None;
        self.step_scratch = Default::default();
        self.txt_cache = None;
        result
    }
    fn token_projection(&self, m: &Mat, x: &[f32], n: usize) -> Result<Vec<f32>, &'static str> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if self.metal {
            use oxe_gpu::image::metal::{Batch, Stage};
            let mut batch = Batch::new(
                [1, n, m.k],
                &[Stage::Dit {
                    weights: &m.w,
                    channels: m.rows,
                }],
                true,
            )?;
            batch.run(x)?;
            return batch.read();
        }
        Ok(m.apply_tokens(self.pool, x, n))
    }
    fn try_forward(&mut self, input: &ModelInput) -> Result<Vec<f32>, &'static str> {
        self.forward_rows(input, None)
    }

    /// Session-local stores retain the clean suffix of every block. Text
    /// and the live image prefix overwrite their rows on each call.
    fn forward_rows(
        &mut self,
        input: &ModelInput,
        mut layers: Option<&mut [AttnStore]>,
    ) -> Result<Vec<f32>, &'static str> {
        let (h, hd) = (self.hidden, self.hd);
        let (n_img, n_txt) = (input.n_img, input.n_txt);
        let n = n_img + n_txt;
        assert_eq!(input.img.len(), n_img * self.img_in.k, "img shape");
        assert_eq!(input.txt.len(), n_txt * self.txt_in.k, "txt shape");
        assert_eq!(input.pe.len(), n * (hd / 2) * 4, "pe shape");
        if self.cancelled() {
            return Ok(vec![0.0; n_img * self.final_lin.rows]);
        }
        let mut times = ModelTimes::default();
        if let Some(ctx) = &self.npu {
            ctx.reset_step_stats();
        }
        let t_all = Instant::now();

        // embedders and modulation (f32)
        let t0 = Instant::now();
        let mut img = self.token_projection(&self.img_in, &input.img, n_img)?;
        let cached = matches!(&self.txt_cache, Some((key, _)) if key == &input.txt);
        if !cached {
            let v = self.token_projection(&self.txt_in, &input.txt, n_txt)?;
            self.txt_cache = Some((input.txt.clone(), v));
        }
        // Only retain scratch for a matching shape. Failed and cancelled
        // forwards drop their buffers instead of publishing partial rows.
        let len = n.checked_mul(h).ok_or("activation size overflow")?;
        let (mut txt, mut attn, mut gated) = std::mem::take(&mut self.step_scratch);
        if attn.len() != len {
            txt = Vec::with_capacity(len);
            attn = vec![0.; len];
            gated = Vec::new();
        } else {
            attn.fill(0.);
            txt.clear();
        }
        txt.extend_from_slice(&self.txt_cache.as_ref().expect("set above").1);
        let emb = timestep_embedding(input.timestep, 256, 10000.0, 1000.0);
        let mut vec = self.time_in.apply(self.pool, &emb);
        vec.iter_mut().for_each(|v| *v = silu_exact(*v));
        let vec = self.time_out.apply(self.pool, &vec);
        let sv: Vec<f32> = vec.iter().map(|&v| silu_exact(v)).collect();
        let m_img = self.mod_img.apply(self.pool, &sv);
        let m_txt = self.mod_txt.apply(self.pool, &sv);
        let m_single = self.mod_single.apply(self.pool, &sv);
        times.embed = t0.elapsed().as_secs_f64();

        // Every block replaces all live Q/K/V rows. Padding stays zero.
        // Head layout and precision are immutable for this model. PackedKlein clears scratch before reuse.
        let mut store = self
            .attention_store
            .take()
            .filter(|s| s.n == n)
            .unwrap_or_else(|| AttnStore::new(self.heads, hd, n, self.cfg.attn_prec));
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if self.metal {
            store = AttnStore::new(24, 128, n, AttnPrec::Int8);
            store.metal_only = true;
            store.gpu = Some((AlignedBytes::zeroed(3 * 24 * n * 128 * 4), true));
        }
        let attn_mode = std::env::var("OXE_KLEIN_ATTN");
        let fp16 = attn_mode.as_deref().is_ok_and(klein_f16);
        if store.hmx.is_none()
            && self.heads == 24
            && hd == 128
            && n_txt == 512
            && n == 4608
            && (fp16 || attn_mode.as_deref() == Ok("1"))
            && self.npu.as_ref().is_some_and(|c| {
                c.supports_attn_v2()
                    && c.act_bytes() >= 48 << 20
                    && c.out_bytes() >= (if fp16 { 63 } else { 9 }) << 20
                    && c.cpu_rows_pct() == 0
                    && !c.audit_on()
            })
        {
            let kv = if fp16 { 256 } else { 136 };
            store.hmx = Some(AlignedBytes::zeroed(24 * n * (256 + 2 * kv)));
        }

        // double blocks
        let t0 = Instant::now();
        // Dependent blocks must finish in order. Only offload QK for the
        // selected double blocks. Keep projections and MLPs on their original backend.
        let chunk = match std::env::var("OXE_KLEIN_VULKAN_ATTN").as_deref() {
            Ok("chunk2") => 2,
            Ok("chunk4") => 4,
            _ => 0,
        };
        for (index, db) in self.doubles.iter().enumerate() {
            if self.cancelled() {
                return Ok(vec![0.0; n_img * self.final_lin.rows]);
            }

            let sparse = layers.is_some();
            let store = match layers.as_deref_mut() {
                Some(v) => &mut v[index],
                None => &mut store,
            };
            self.stream_qkv(
                &db.txt,
                &txt,
                n_txt,
                0,
                &m_txt[..h],
                &m_txt[h..2 * h],
                &input.pe,
                store,
            )?;
            self.stream_qkv(
                &db.img,
                &img,
                n_img,
                n_txt,
                &m_img[..h],
                &m_img[h..2 * h],
                &input.pe,
                store,
            )?;

            let ta = Instant::now();
            store.qk_panel =
                !sparse && !store.metal_only && index < chunk && oxe_gpu::image::enabled();
            let projected = self.image_attention(store, &mut attn, Some(db))?;
            store.qk_panel = false;
            times.attention += ta.elapsed().as_secs_f64();

            self.stream_post(&db.img, &mut img, n_img, n_txt, &attn, &m_img, projected)?;
            self.stream_post(&db.txt, &mut txt, n_txt, 0, &attn, &m_txt, projected)?;
        }
        times.double_blocks = t0.elapsed().as_secs_f64();

        // single blocks on concat(txt, img)
        let t0 = Instant::now();
        let mut x = txt;
        x.extend_from_slice(&img);
        drop(img);
        // At most two 4608 x 3072 FP32 buffers per request.
        let mut state = self.first_block.take();
        let cache = state
            .as_mut()
            .filter(|_| n <= 4608 && h == 3072 && self.singles.len() == 20);
        let mut cache = cache;
        for (idx, sb) in self.singles.iter().enumerate() {
            if self.cancelled() {
                return Ok(vec![0.0; n_img * self.final_lin.rows]);
            }
            self.single_block(
                sb,
                &mut x,
                n,
                &input.pe,
                &m_single,
                &mut times.attention,
                match layers.as_deref_mut() {
                    Some(v) => &mut v[self.doubles.len() + idx],
                    None => &mut store,
                },
                &mut attn,
                &mut gated,
            )?;
            if idx == 0 && cache.as_deref_mut().is_some_and(|c| c.reuse(&mut x)) {
                break;
            }
        }
        if let Some(c) = cache {
            c.finish(&x);
        }
        self.first_block = state;
        times.single_blocks = t0.elapsed().as_secs_f64();

        self.attention_store = Some(store);

        // final layer on the image tokens (f32)
        let t0 = Instant::now();
        let ada = self.final_ada.apply(self.pool, &sv);
        let (shift, scale) = (&ada[..h], &ada[h..2 * h]);
        // Attention is dead and the final norm overwrites every image row.
        let xm = &mut attn[..n_img * h];
        let dst = SyncPtr(xm.as_mut_ptr());
        let plan = even_split(n_img, self.pool.nthreads());
        self.pool.run_job(&|ctx| {
            for t in plan[ctx.tid].clone() {
                // SAFETY: the plan assigns each complete h-wide row exactly once.
                let row = unsafe { std::slice::from_raw_parts_mut(dst.get().add(t * h), h) };
                layer_norm_modulate(&x[(n_txt + t) * h..(n_txt + t + 1) * h], shift, scale, row);
            }
        });
        let out = self.token_projection(&self.final_lin, xm, n_img)?;
        if n <= 4608 && h <= 3072 && self.mlp <= 12288 && !self.cancelled() {
            self.step_scratch = (x, attn, gated);
        }
        times.final_layer = t0.elapsed().as_secs_f64();
        times.total = t_all.elapsed().as_secs_f64();
        let c = &self.clk;
        times.quant = clk_take(&c.quant);
        times.alloc = clk_take(&c.alloc);
        times.units = clk_take(&c.units);
        times.units_busy = clk_take(&c.units_busy);
        times.units_busy_max = clk_take(&c.units_busy_max);
        times.plain = clk_take(&c.plain);
        times.plain_busy = clk_take(&c.plain_busy);
        times.plain_busy_max = clk_take(&c.plain_busy_max);
        if let Some(ctx) = &self.npu {
            let s = ctx.stats();
            if npu_stats_env() {
                eprintln!("DiT HMX nonfinite={} max_abs={}", s.nonfinite, s.max_abs);
            }
            times.npu_gemm = s.gemm_s;
            times.npu_unpack = s.unpack_s;
            times.npu_calls = s.calls;
            times.npu_dsp = s.dsp_us as f64 * 1e-6;
            times.npu_rows = s.npu_rows;
            times.cpu_rows = s.cpu_rows;
            times.split_cpu_s = s.split_cpu_s;
        }
        if std::env::var("OXE_IMAGE_PROFILE").as_deref() == Ok("1") {
            eprintln!(
                "image hmx_us={:.0} unpack_us={:.0} attention_us={:.0} norm_quant_us={:.0} forward_us={:.0}",
                times.npu_gemm * 1e6,
                times.npu_unpack * 1e6,
                times.attention * 1e6,
                times.quant * 1e6,
                times.total * 1e6
            );
        }
        self.last_times = times;
        Ok(out)
    }
}

impl FastModel<'_> {
    /// Accelerator counters of the last forward (None on the CPU path).
    pub fn npu_stats(&self) -> Option<NpuStats> {
        self.npu.as_ref().map(|c| c.stats())
    }

    /// The accuracy audit of the accelerator linears: one line per audited linear, in first-use order.
    /// None unless the accelerator was built with `NpuConfig::audit`.
    pub fn npu_audit(&self) -> Option<Vec<AuditLine>> {
        self.npu
            .as_ref()
            .filter(|c| c.audit_on())
            .map(|c| c.audit_report())
    }
}

fn klein_f16(mode: &str) -> bool {
    mode.eq_ignore_ascii_case("f16")
}

#[cfg(test)]
mod tests {
    #[test]
    fn klein_attention_mode_is_case_insensitive() {
        assert!(klein_f16("F16") && klein_f16("f16"));
        assert!(!klein_f16("1") && !klein_f16("0"));
    }
    use super::*;

    #[test]
    fn first_block_requires_explicit_positive_threshold() {
        for (mode, steps) in [("fast", 4), ("turbo", 3), ("turbo", 8)] {
            for value in [
                None,
                Some("0"),
                Some("-1"),
                Some("NaN"),
                Some("inf"),
                Some("bad"),
            ] {
                assert!(FirstBlock::configured(mode, steps, value).is_none());
            }
            assert_eq!(
                FirstBlock::configured(mode, steps, Some("0.02"))
                    .unwrap()
                    .limit,
                0.02
            );
        }
        assert!(FirstBlock::configured("strict", 4, Some("1")).is_none());
    }

    #[test]
    fn first_block_requires_finite_drift_and_consumes_each_delta_once() {
        let mut c = FirstBlock {
            steps: 8,
            limit: 0.1,
            ..Default::default()
        };
        assert!(!c.reuse(&mut vec![1., 2.]));
        c.finish(&[3., 1.]);
        let mut x = vec![1.125, 2.];
        assert!(c.reuse(&mut x));
        assert_eq!(x, [3.125, 1.]);
        c.finish(&x);
        assert!(!c.reuse(&mut x));
        c.finish(&x);
        assert!(!c.reuse(&mut vec![10., 20.]));
        c.finish(&x);
        assert!(!c.reuse(&mut vec![f32::NAN, 20.]));
    }

    #[test]
    fn first_block_turbo_chains_up_to_two_skips() {
        let mut c = FirstBlock::scheduled("turbo", 8).unwrap();
        assert!(!c.reuse(&mut vec![1., 2.]));
        c.finish(&[3., 1.]);
        let mut x1 = vec![1.05, 2.];
        assert!(c.reuse(&mut x1));
        assert_eq!(x1, [3.05, 1.]);
        c.finish(&x1);
        let mut x2 = vec![1.08, 2.];
        assert!(c.reuse(&mut x2));
        assert_eq!(x2, [3.08, 1.]);
        c.finish(&x2);
        // Third consecutive reuse must be rejected and re-anchored.
        assert!(!c.reuse(&mut vec![1.09, 2.]));
        assert_eq!(c.hits, 2);
    }

    #[test]
    #[ignore = "requires a 128-lane Vulkan device"]
    fn vulkan_matches_float_attention() {
        let cpus = sched::online_allowed_cpus();
        let pool = Pool::new(&cpus[..cpus.len().min(4)], Duration::ZERO).unwrap();
        let n = 128;
        let len = n * 128;
        let x: Vec<_> = (0..len * 3)
            .map(|i| ((i as f32) * 0.023).sin() * 0.27)
            .collect();
        for prec in [AttnPrec::F32, AttnPrec::F16] {
            let mut store = AttnStore::new(1, 128, n, prec);
            let fs = store.float.as_ref().unwrap();
            for t in 0..n {
                let row = |i: usize| &x[i * len + t * 128..][..128];
                // SAFETY: single writer to complete rows before attention.
                unsafe {
                    fs.put_q(0, t, row(0));
                    fs.put_k(0, t, row(1));
                    fs.put_v(0, t, row(2));
                }
            }
            let mut expected = vec![0.; len];
            attention(&pool, &mut store, 64, &mut expected);
            let mut actual = vec![0.; len];
            oxe_gpu::image::attention128(&x, 1, n, prec == AttnPrec::F16, &mut actual).unwrap();
            let worst = expected
                .iter()
                .zip(actual)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            eprintln!("{prec:?} maximum absolute error {worst}");
            assert!(
                worst
                    < if prec == AttnPrec::F16 {
                        0.001
                    } else {
                        0.00001
                    }
            );
        }
    }

    #[test]
    #[ignore = "live Vulkan benchmark"]
    fn benchmark_half_attention() {
        let cpus = sched::online_allowed_cpus();
        let pool = Pool::new(&cpus[..cpus.len().min(8)], Duration::ZERO).unwrap();
        for n in [1024, 4096] {
            let len = 24 * n * 128;
            let x: Vec<_> = (0..len * 3)
                .map(|i| ((i as f32) * 0.023).sin() * 0.27)
                .collect();
            let prec = AttnPrec::F32;
            let mut store = AttnStore::new(24, 128, n, prec);
            let fs = store.float.as_ref().unwrap();
            for h in 0..24 {
                for t in 0..n {
                    let row = |i: usize| &x[i * len + (h * n + t) * 128..][..128];
                    // SAFETY: single writer to complete rows before attention.
                    unsafe {
                        fs.put_q(h, t, row(0));
                        fs.put_k(h, t, row(1));
                        fs.put_v(h, t, row(2));
                    }
                }
            }
            let mut expected = vec![0.; len];
            let start = std::time::Instant::now();
            attention(&pool, &mut store, 64, &mut expected);
            let cpu = start.elapsed();
            let mut actual = vec![0.; len];
            let start = std::time::Instant::now();
            let peak = oxe_gpu::image::attention128_profiled(&x, 24, n, true, &mut actual).unwrap();
            let gpu = start.elapsed();
            let dot = |x: &[f32], y: &[f32]| {
                x.iter()
                    .zip(y)
                    .map(|(&a, &b)| a as f64 * b as f64)
                    .sum::<f64>()
            };
            let cosine = dot(&actual, &expected)
                / (dot(&actual, &actual) * dot(&expected, &expected)).sqrt();
            assert!(cosine >= 0.999);
            let worst = expected
                .iter()
                .zip(actual)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            eprintln!("n={n} cpu={cpu:?} gpu={gpu:?} peak={peak:?} cosine={cosine} max={worst}");
        }
    }
    #[test]
    fn parallel_pack_matches_serial_with_permutation_and_tail() {
        use crate::prod_fixture::{random_q8, Rng};
        let cpus = sched::online_allowed_cpus();
        let pool = Pool::new(&cpus[..cpus.len().min(4)], Duration::ZERO).unwrap();
        let src = random_q8(71, 512, &mut Rng(12345));
        let reverse: Vec<_> = (0..71).rev().collect();
        for perm in [None, Some(reverse.as_slice())] {
            for chunk in [32, 64, 256] {
                let want = Packed::from_q8_0(&src, 71, 512, chunk, perm);
                let got = pack_rows(&pool, &src, 71, 512, chunk, perm);
                assert_eq!(got.data(), want.data());
                assert_eq!(got.scales(), want.scales());
            }
        }
    }

    fn tiny_source() -> MemSource {
        use crate::prod_fixture::{random_q8, Rng};
        let mut rng = Rng(0x1234_6789_5678_abcd);
        let mut src = MemSource::default();
        let h = 64;
        for (name, rows, k) in [
            ("img_in.weight", h, 128),
            ("txt_in.weight", h, 64),
            ("time_in.in_layer.weight", h, 256),
            ("time_in.out_layer.weight", h, h),
            ("double_stream_modulation_img.lin.weight", 6 * h, h),
            ("double_stream_modulation_txt.lin.weight", 6 * h, h),
            ("single_stream_modulation.lin.weight", 3 * h, h),
            ("final_layer.adaLN_modulation.1.weight", 2 * h, h),
            ("final_layer.linear.weight", 128, h),
        ] {
            src.f.insert(
                name.into(),
                (
                    (0..rows * k)
                        .map(|_| rng.unit() / (k as f32).sqrt())
                        .collect(),
                    rows,
                    k,
                ),
            );
        }
        for stream in ["img", "txt"] {
            for (suffix, rows, k) in [
                ("attn.qkv", 3 * h, h),
                ("attn.proj", h, h),
                ("mlp.0", 2 * h, h),
                ("mlp.2", h, h),
            ] {
                src.q8.insert(
                    format!("double_blocks.0.{stream}_{suffix}.weight"),
                    (random_q8(rows, k, &mut rng), rows, k),
                );
            }
            for axis in ["query", "key"] {
                src.f.insert(
                    format!("double_blocks.0.{stream}_attn.norm.{axis}_norm.scale"),
                    (vec![1.; 32], 1, 32),
                );
            }
        }
        for (name, rows, k) in [
            ("single_blocks.0.linear1.weight", 5 * h, h),
            ("single_blocks.0.linear2.weight", h, 2 * h),
        ] {
            src.q8
                .insert(name.into(), (random_q8(rows, k, &mut rng), rows, k));
        }
        for axis in ["query", "key"] {
            src.f.insert(
                format!("single_blocks.0.norm.{axis}_norm.scale"),
                (vec![1.; 32], 1, 32),
            );
        }
        src
    }

    fn tiny_npu<'p>(
        src: &MemSource,
        pool: &'p Workers,
        cpu_rows_pct: u32,
        audit: bool,
    ) -> FastModel<'p> {
        let cfg = FastConfig {
            chunk1: 32,
            chunk2: 32,
            attn_prec: crate::attn_float::AttnPrec::F32,
            ..Default::default()
        };
        let ncfg = NpuConfig {
            budget_bytes: 1 << 30,
            kc_max: 0,
            ycol: true,
            pack_threads: 2,
            cpu_rows_pct,
            weights: oxn::wfmt::WFmt::Fp16,
            max_blob_bytes: 8192,
            audit,
            act_bytes: 0,
            out_bytes: 0,
        };
        FastModel::from_source_npu(
            src,
            pool,
            cfg,
            Some((Box::new(oxn::emu::Emu::new(8 << 20, 1)), ncfg)),
        )
        .unwrap()
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn roi_live_queries_reuse_clean_keys_and_values() {
        let cpus = sched::online_allowed_cpus();
        let pool = Pool::new(&cpus[..cpus.len().min(2)], Duration::ZERO).unwrap();
        let src = tiny_source();
        for attn_prec in [AttnPrec::F32, AttnPrec::Int8] {
            let mut model = FastModel::from_source(
                &src,
                &pool,
                FastConfig {
                    chunk1: 32,
                    chunk2: 32,
                    attn_prec,
                    ..Default::default()
                },
            )
            .unwrap();
            let input = |n: usize| ModelInput {
                n_img: n,
                n_txt: 1,
                timestep: 0.6,
                img: (0..n * 128).map(|i| (i % 37) as f32 / 37.).collect(),
                txt: vec![-0.125; 64],
                pe: [1., 0., 0., 1.].repeat((n + 1) * 16),
            };
            let expected = model.forward(&input(17));
            assert!(model.roi_session(17, 1, 1).is_none());
            let mut roi = model.roi_session(17, 1, 4 << 20).unwrap();
            assert!(roi.forward(&input(3)).is_err());
            assert_eq!(roi.forward(&input(17)).unwrap(), expected);
            assert_eq!(roi.forward(&input(3)).unwrap(), expected[..384]);
            assert_eq!(roi.forward(&input(17)).unwrap(), expected);
        }
    }

    #[test]
    fn packed_rebind_is_bit_exact_and_discards_request_state() {
        let cpus = sched::online_allowed_cpus();
        let pool = Pool::new(&cpus[..cpus.len().min(2)], Duration::ZERO).unwrap();
        let src = tiny_source();
        let mut model = FastModel::from_source(
            &src,
            &pool,
            FastConfig {
                chunk1: 32,
                chunk2: 32,
                attn_prec: crate::attn_float::AttnPrec::F32,
                ..Default::default()
            },
        )
        .unwrap();
        let inp = ModelInput {
            n_img: 3,
            n_txt: 1,
            timestep: 0.6,
            img: vec![0.25; 3 * 128],
            txt: vec![-0.125; 64],
            pe: [1., 0., 0., 1.].repeat(4 * 16),
        };
        let want = model.forward(&inp);
        assert!(model.attention_store.is_some());
        let ptr = model.step_scratch.1.as_ptr();
        assert_eq!(model.step_scratch.1.len(), 4 * model.hidden);
        model.step_scratch.1.fill(f32::NAN);
        assert_eq!(want, model.forward(&inp));
        assert_eq!(ptr, model.step_scratch.1.as_ptr());
        model.clear_prompt();
        assert_eq!(model.step_scratch.1.capacity(), 0);
        assert_eq!(want, model.forward(&inp));
        assert!(want.iter().all(|x| x.is_finite()));
        let packed = model
            .with_cancel(Arc::new(AtomicBool::new(true)))
            .into_cpu_weights()
            .unwrap();
        drop(pool);
        let pool = Pool::new(&cpus[..1], Duration::ZERO).unwrap();
        let mut warm = packed.bind(&pool);
        assert!(warm.attention_store.is_none());
        assert!(warm.txt_cache.is_none() && !warm.cancelled());
        let got = warm.forward(&inp);
        assert_eq!(
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        warm.clear_prompt();
        assert!(warm.txt_cache.is_none() && warm.attention_store.is_none());
        assert!(tiny_npu(&src, &pool, 0, false).into_cpu_weights().is_none());
        let mut device = tiny_npu(&src, &pool, 0, false);
        let expected = device.forward(&inp);
        let mut rebound = device
            .with_cancel(Arc::new(AtomicBool::new(true)))
            .into_packed()
            .bind(&pool);
        assert!(rebound.npu.is_some() && rebound.txt_cache.is_none() && !rebound.cancelled());
        assert_eq!(expected, rebound.forward(&inp));
        assert!(rebound.into_packed().attention_store.is_none());
        let mut int8 = FastModel::from_source(
            &src,
            &pool,
            FastConfig {
                chunk1: 32,
                chunk2: 32,
                ..Default::default()
            },
        )
        .unwrap();
        let expected = int8.forward(&inp);
        let mut cleared = int8.into_packed().bind(&pool);
        let store = cleared.attention_store.as_ref().unwrap();
        for head in &store.heads {
            assert!(head.q.data().iter().all(|&x| x == 0));
            assert!(head.k.scales().iter().all(|&x| x == 0.));
        }
        assert_eq!(expected, cleared.forward(&inp));
        cleared.attention_store.as_mut().unwrap().hmx = Some(AlignedBytes::zeroed(256));
        assert!(cleared.into_packed().attention_store.is_none());
    }

    #[test]
    fn emu_tile_delivery_matches_frozen_rowwise_model_with_tails_split_and_audit() {
        use crate::prod_fixture::Rng;
        let cpus = sched::online_allowed_cpus();
        let pool = Pool::new(&cpus[..cpus.len().min(2)], Duration::ZERO).unwrap();
        let src = tiny_source();
        for cpu_pct in [0, 25] {
            for audit in [false, true] {
                let mut old = tiny_npu(&src, &pool, cpu_pct, audit);
                old.legacy_delivery = true;
                let mut new = tiny_npu(&src, &pool, cpu_pct, audit);
                // Compare multiple full panels and a partial tail against
                // an unpanelled reference without changing the split points.
                if cpu_pct == 0 && !audit {
                    new.test_panel = Some(32);
                }
                let mut rng = Rng(0x369f_25ab_1122_3344);
                for (nt, ni) in [(1, 3), (13, 21), (17, 34), (32, 64)] {
                    let mut inp = ModelInput {
                        n_img: ni,
                        n_txt: nt,
                        timestep: 0.6,
                        img: (0..ni * 128).map(|_| rng.unit()).collect(),
                        txt: (0..nt * 64).map(|_| rng.unit()).collect(),
                        pe: Vec::new(),
                    };
                    for _ in 0..(nt + ni) * 16 {
                        let a = rng.unit();
                        inp.pe
                            .extend_from_slice(&[a.cos(), -a.sin(), a.sin(), a.cos()]);
                    }
                    let want = old.forward(&inp);
                    let got = new.forward(&inp);
                    assert!(got.iter().all(|v| v.is_finite()));
                    assert_eq!(new.npu_stats().unwrap().nonfinite, 0);
                    assert_eq!(
                        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "txt {nt} img {ni} cpu {cpu_pct} audit {audit}"
                    );
                }
                if audit {
                    let a = old.npu_audit().unwrap();
                    let b = new.npu_audit().unwrap();
                    assert_eq!(a.len(), b.len());
                    for (a, b) in a.iter().zip(&b) {
                        assert_eq!(
                            (&a.name, a.samples, a.max_abs_err.to_bits()),
                            (&b.name, b.samples, b.max_abs_err.to_bits())
                        );
                        assert!((a.rel_rmse - b.rel_rmse).abs() < 1e-12);
                    }
                }
            }
        }
    }

    #[test]
    fn emu_plain_delivery_column_pieces_cover_tail_once_and_assemble_audit() {
        use crate::prod_fixture::{random_q8, Rng};
        let cpus = sched::online_allowed_cpus();
        let pool = Pool::new(&cpus[..cpus.len().min(2)], Duration::ZERO).unwrap();
        let mut model = tiny_npu(&tiny_source(), &pool, 0, true);
        let (n, o, k) = (62, 8224, 32); // Audited token 61 lies in a partial tile; also a 32-column tail.
        let mut rng = Rng(0x9876_5544_1122_aaab);
        let q8 = random_q8(o, k, &mut rng);
        let ctx = model.npu.as_mut().unwrap();
        let lin = ctx.add_linear("wide", &q8, o, k, None).unwrap().unwrap();
        let ctx = model.npu.as_ref().unwrap();
        let act = ctx.act(lin.session, 0, n, k, k).unwrap();
        let audit = ActAudit {
            k,
            rows: Mutex::new(HashMap::new()),
        };
        for t in 0..n {
            let row: Vec<_> = (0..k).map(|_| rng.unit()).collect();
            unsafe { act.put(t, 0, &row) };
            audit.store(t, 0, &row);
        }
        let out = ctx.run(&lin, &act).unwrap();
        let mut want = vec![0.; n * o];
        for t in 0..n {
            unsafe { out.row(t, 0, &mut want[t * o..(t + 1) * o]) };
        }
        let got = Mutex::new((vec![f32::NAN; n * o], vec![0u8; n * o], false));
        model.deliver_plain(out, &lin, n, Some(&audit), |t, c0, row| {
            assert!(t < n && c0 + row.len() <= o);
            let mut g = got.lock().unwrap();
            if c0 > 0 {
                g.2 = true;
            }
            g.0[t * o + c0..t * o + c0 + row.len()].copy_from_slice(row);
            for v in &mut g.1[t * o + c0..t * o + c0 + row.len()] {
                *v += 1;
            }
        });
        let got = got.into_inner().unwrap();
        assert!(got.2, "fragmented delivery must use nonzero column offsets");
        assert!(
            got.1.iter().all(|&c| c == 1),
            "each real output must be delivered exactly once"
        );
        assert_eq!(
            got.0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        let first = ctx
            .audit_report()
            .into_iter()
            .find(|a| a.name == "wide")
            .unwrap();
        model.deliver_plain_legacy(out, &lin, n, Some(&audit), |_, _, _| {});
        let both = ctx
            .audit_report()
            .into_iter()
            .find(|a| a.name == "wide")
            .unwrap();
        assert_eq!(both.samples, 2 * first.samples);
        assert_eq!(both.max_abs_err.to_bits(), first.max_abs_err.to_bits());
    }

    #[test]
    fn klein_gate_pairs_whole_hmx_tiles() {
        let layout = unit_layout(
            18432,
            32,
            24,
            32,
            &Layout {
                qkv: None,
                mlp: Some((0, 9216, 9216)),
            },
        );
        for (i, pair) in layout.perm.as_chunks::<64>().0.iter().enumerate() {
            for j in 0..32 {
                assert_eq!(pair[j] as usize, i * 32 + j);
                assert_eq!(pair[j + 32] as usize, 9216 + i * 32 + j);
            }
        }
    }

    #[test]
    fn timestep_embedding_layout() {
        let e = timestep_embedding(0.5, 8, 10000.0, 1000.0);
        // half = 4, f_j = 10000^(-j/4)
        for j in 0..4 {
            let arg = 500.0f64 * (10000.0f64).powf(-(j as f64) / 4.0);
            assert!((e[j] as f64 - arg.cos()).abs() < 2e-3, "cos {j}");
            assert!((e[j + 4] as f64 - arg.sin()).abs() < 2e-3, "sin {j}");
        }
    }

    #[test]
    fn row_split_rules() {
        assert_eq!(row_split(25, 96), Some((72, 24)));
        assert_eq!(row_split(25, 34), Some((24, 10)));
        assert_eq!(
            row_split(25, 8),
            None,
            "2 CPU tokens round to no group: unsplit"
        );
        assert_eq!(
            row_split(25, 13),
            None,
            "3 CPU tokens round to no group: unsplit"
        );
        for n in [8usize, 13, 34, 96, 512, 1536] {
            for pct in [0u32, 10, 25, 50, 90] {
                let got = row_split(pct, n);
                if pct == 0 {
                    assert_eq!(got, None, "n {n}: pct 0 is off");
                    continue;
                }
                // the fallback rule, written out independently
                let cpu_groups_tokens = (n * pct as usize / 100) / G * G;
                let npu_tokens = (n - cpu_groups_tokens) / G * G;
                match got {
                    None => assert!(
                        cpu_groups_tokens == 0 || npu_tokens == 0,
                        "n {n} pct {pct}: unsplit without the fallback rule"
                    ),
                    Some((n_npu, n_cpu)) => {
                        assert!(
                            cpu_groups_tokens > 0 && npu_tokens > 0,
                            "n {n} pct {pct}: split without the fallback rule"
                        );
                        assert_eq!(
                            n_npu % G,
                            0,
                            "n {n} pct {pct}: n_npu {n_npu} is not a multiple of {G}"
                        );
                        assert_eq!(n_npu + n_cpu, n, "n {n} pct {pct}");
                        assert_eq!(n_npu, npu_tokens);
                        assert!(n_cpu > 0);
                    }
                }
            }
        }
    }

    #[test]
    fn splits_cover_everything() {
        for (n, p) in [(24usize, 12usize), (5, 12), (384, 10), (0, 3)] {
            let s = even_split(n, p);
            assert_eq!(s.len(), p);
            assert_eq!(s.iter().map(|r| r.len()).sum::<usize>(), n);
            for w in s.windows(2) {
                assert_eq!(w[0].end, w[1].start);
            }
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod resident;

#[cfg(test)]
mod temporal_tests {
    use super::FirstBlock;

    // A deterministic residual trunk. Each of 19 layers uses one
    // multiply-add per element, with a neighbour crossing each row seam.
    fn trace(mode: &str, steps: usize, n: usize) -> (Vec<f32>, usize) {
        let mut cache = FirstBlock::scheduled(mode, steps);
        let mut z: Vec<_> = (0..n).map(|i| 0.5 + (i % 1024) as f32 / 1024.).collect();
        for step in 0..steps {
            let mut x = z.clone();
            let hit = cache.as_mut().is_some_and(|c| c.reuse(&mut x));
            if hit {
                assert!(step > 0 && step + 1 < steps);
            } else {
                for layer in 0..19 {
                    let mut prev = x[n - 1];
                    let scale = 0.002 + 0.00001 * (step + layer) as f32;
                    for v in &mut x {
                        let next = *v;
                        *v += prev * scale;
                        prev = next;
                    }
                }
            }
            if let Some(c) = cache.as_mut() {
                c.finish(&x);
            }
            for (v, y) in z.iter_mut().zip(x) {
                *v += 0.1 * (y - *v);
            }
        }
        (z, cache.map_or(0, |c| c.hits))
    }

    fn check(n: usize) {
        for steps in [4, 8] {
            let start = std::time::Instant::now();
            let (reference, _) = trace("off", steps, n);
            let plain = start.elapsed();
            let (strict, hits) = trace("strict", steps, n);
            assert_eq!(hits, 0);
            assert!(reference
                .iter()
                .zip(strict)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
            for mode in ["fast", "turbo"] {
                let start = std::time::Instant::now();
                let (got, hits) = trace(mode, steps, n);
                let cached = start.elapsed();
                let relative = crate::ideogram46::relative_l2(&reference, &got);
                let mse = reference
                    .iter()
                    .zip(got)
                    .map(|(a, b)| f64::from(a - b).powi(2))
                    .sum::<f64>()
                    / n as f64;
                let psnr = 10. * (4. / mse).log10();
                eprintln!("{mode} steps={steps} skipped={} FLOPs={} relative={relative:.6} PSNR={psnr:.2}dB reference={plain:?} cached={cached:?}",hits,hits*19*2*n);
                let expected_hits = if mode == "turbo" {
                    ((steps - 2) * 2).div_ceil(3)
                } else {
                    steps / 2 - 1
                };
                assert_eq!(hits, expected_hits);
                assert!(relative < 0.001 && psnr > 65.);
            }
        }
    }
    #[test]
    fn temporal_quality() {
        check(4096);
    }
    #[test]
    #[ignore = "release timing"]
    fn temporal_benchmark() {
        check(1 << 20);
    }
}

/// One edit, one model and one fixed patch order. The session cannot escape
/// into the ordinary full-image scratch or another prompt.
pub struct RoiSession<'m, 'p> {
    model: &'m mut FastModel<'p>,
    layers: Vec<AttnStore>,
    full: usize,
    text: usize,
    ready: bool,
}
impl<'p> FastModel<'p> {
    pub fn valid_edit_shape(
        &self,
        images: usize,
        text: usize,
        img_len: usize,
        txt_len: usize,
        pe_len: usize,
    ) -> bool {
        text > 0
            && images > 0
            && self.img_in.k == self.final_lin.rows
            && images.checked_mul(self.img_in.k) == Some(img_len)
            && text.checked_mul(self.txt_in.k) == Some(txt_len)
            && images
                .checked_add(text)
                .and_then(|n| n.checked_mul(self.hd))
                .and_then(|v| v.checked_mul(2))
                == Some(pe_len)
    }
    pub fn roi_session(
        &mut self,
        images: usize,
        text: usize,
        budget: usize,
    ) -> Option<RoiSession<'_, 'p>> {
        let n = images.checked_add(text)?;
        let blocks = self.doubles.len() + self.singles.len();
        // Includes alignment, scales and a full Q plane even though only KV is reused.
        let bytes = n
            .checked_next_multiple_of(G)?
            .checked_mul(self.hidden)?
            .checked_mul(blocks)?
            .checked_mul(if self.cfg.attn_prec.is_float() { 16 } else { 6 })?;
        if images == 0
            || blocks == 0
            || bytes > budget.min(1536 << 20)
            || self.npu.is_some()
            || self.first_block.is_some()
        {
            return None;
        }
        let layers = (0..blocks)
            .map(|_| AttnStore::allocate(self.heads, self.hd, n, self.cfg.attn_prec, false))
            .collect();
        Some(RoiSession {
            model: self,
            layers,
            full: images,
            text,
            ready: false,
        })
    }
}
impl RoiSession<'_, '_> {
    pub fn forward(&mut self, input: &ModelInput) -> Result<Vec<f32>, &'static str> {
        if !self.model.valid_edit_shape(
            input.n_img,
            input.n_txt,
            input.img.len(),
            input.txt.len(),
            input.pe.len(),
        ) || input.n_txt != self.text
            || input.n_img == 0
            || input.n_img > self.full
            || (!self.ready && input.n_img != self.full)
        {
            return Err("ROI requires a full initial refresh");
        }
        self.ready = false;
        let result = self.model.forward_rows(input, Some(&mut self.layers))?;
        if self.model.cancelled() {
            return Err("image job cancelled");
        }
        self.ready = true;
        Ok(result)
    }
}
