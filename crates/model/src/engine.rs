//! The qwen35moe decode engine (M1/M2): the static plan executed with real math.
//!
//! Every op mirrors llama.cpp's CPU graph for one token (see `csrc/oxe_ops.cpp` for the
//! ported f32 ops; the quantised GEMVs are ggml's own kernels on ggml's repacked layouts):
//!
//! layer il (delta-net):  RecMix  -B-  RecOut  -B-  MoE
//! layer il (attention):  AttnQkv -B-  AttnCore -B- AttnOut -B- MoE
//! MoE:                   MoeRouter -B- MoeGateUp -B- MoeDown -B-
//! after the last layer:  Head (pool join)
//!
//! M3.1 (MTP) adds **lanes**: one run may carry up to `MAX_LANES` consecutive tokens
//! (positions pos0, pos0+1, ...). Every lane goes through exactly the per-token arithmetic
//! of a one-token step (same kernels, same inputs, same summation order); lanes only share
//! the weight reads (GEMVs are interleaved over lanes per row chunk, and the MoE runs over
//! the union of the lanes' experts). So `verify(&[t0, t1, t2])` gives bit-identical logits
//! to three `step` calls; tests check it. Recurrent state lives in `n_slots` pre-allocated
//! slots: lane 0 updates the current slot in place, lane i writes slot cur+i, and `commit(m)`
//! makes the slot of lane m-1 current (an index change, no copy).
//!
//! Ownership invariants (all `unsafe` slice accesses rely on these):
//! - `ThreadState` (t, lane) is touched only by worker t (the main thread reads it only between runs).
//! - Shared buffers are written by a thread only in the rows/heads/channels/units its `Work`
//!   slice owns, and read by others only after the barrier that ends that phase.
//! - Recurrent state (conv rows, S of value heads) and KV rows are owned the same way; the K
//!   row of a position of a KV head is written by exactly one designated thread.
//! - Every thread computes the cheap redundant prologues itself (norms, quantisation, routing),
//!   all with identical inputs and code, so they agree bit for bit.

use crate::desc::{ExpertGating, LayerKind, ModelDesc};
use crate::plan::{Ffn, LayerTensors, Mixer, Phase, PhaseKind, Plan, Tid, Work};
use crate::weights::{Mapping, WeightRef, WeightStore};
use kernels_sys::{ffi, gemv_raw, ops, quantize_act, ActType, QType, QK_K};
use sched::{Ctx, Team};
use std::cell::UnsafeCell;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Mutex, RwLock};

mod cohort;
mod cpm_tq4;
pub mod fattn;
mod kv8;
pub mod kv_growth;
pub mod long_ctx;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod metal;
pub mod oxq2h_cpm5;
pub mod pfattn;
mod prefill;

#[cfg(feature = "npu-prefill")]
pub use prefill::is_adreno_x1_85_host;
mod restricted;
#[cfg(feature = "llm-vulkan")]
pub mod vulkan;
#[cfg(all(
    test,
    feature = "npu-device",
    target_os = "linux",
    target_arch = "aarch64"
))]
mod wide_device;
use kv8::Kv8Scratch;
pub use kv8::{KvType, PvMode};
pub use pfattn::{AutoPolicy, GParams, PfAttn, PfKernel, PfPath, PgMk};
pub use prefill::PfKernelUnits;
pub use prefill::{
    group_by_size, pf_group, pf_group_for, pf_group_thresholds, pf_group_unaligned, pf_tiles,
    prefill_rows_hist, reset_prefill_rows_hist, set_pf_group, set_pf_group_thresholds,
    set_pf_group_unaligned, set_pf_tiles, PfProfile, PF_ATTN_PAD, PF_ATTN_PB, PF_ATTN_TT8,
    PF_CONV_FUSE, PF_DYN_SPLIT, PF_F32_CU8, PF_GDN_X4, PF_GROUP_T1_DEFAULT, PF_MMID_GEMV1,
    PF_MMID_TILE, PF_PHASES, PF_Q6K_TILE, PF_SUBS, PF_TILES_DEFAULT, PF_TILE_DENSE, PF_WAIT_DIET,
    UBATCH,
};
#[cfg(any(test, feature = "f32-reference"))]
pub use prefill::{head_logits, PfCounts};

/// CACHE-PERFECT P2: the numerics epoch in the state cache's identity (server `state_store`).
/// Bump by hand whenever the engine's numerics change (any kernel, accumulation order, rounding
/// or default arithmetic path): every state cache of the previous epoch is then orphaned. The
/// golden-state test `tests::longctx::numerics_epoch_golden_state` reads this constant and fails
/// when the state changes without a bump (or after a bump without a new golden).
pub const NUMERICS_EPOCH: u32 = 2;

/// The kernel path this process computes on (P2 review): target, the CPU features the kernels
/// are built for and the machine has, and a probe of the C library's math functions (the golden
/// state differs per platform: toolchain, features and libm all reach the state bytes). In the
/// identity, so a state made on one path is never read on another (a copied cache directory,
/// another build target, a libm update).
pub fn kernel_path() -> String {
    #[cfg(target_arch = "aarch64")]
    let feats = {
        let mut f = Vec::new();
        for (name, on) in [
            (
                "dotprod",
                std::arch::is_aarch64_feature_detected!("dotprod"),
            ),
            ("i8mm", std::arch::is_aarch64_feature_detected!("i8mm")),
            ("fp16", std::arch::is_aarch64_feature_detected!("fp16")),
            ("bf16", std::arch::is_aarch64_feature_detected!("bf16")),
            ("sve", std::arch::is_aarch64_feature_detected!("sve")),
        ] {
            if on {
                f.push(name);
            }
        }
        f.join("+")
    };
    #[cfg(not(target_arch = "aarch64"))]
    let feats = String::new();
    let built: Vec<&str> = [
        ("i8mm", cfg!(target_feature = "i8mm")),
        ("dotprod", cfg!(target_feature = "dotprod")),
        ("sve", cfg!(target_feature = "sve")),
    ]
    .iter()
    .filter(|x| x.1)
    .map(|x| x.0)
    .collect();
    // libm probe: bits of exp / ln / tanh / powf / sin over fixed inputs (black_box: no constant folding)
    let mut h = crate::check::Check64::default();
    for i in 0..64u32 {
        let x = std::hint::black_box(0.037f32 * i as f32 - 1.1);
        for y in [
            x.exp(),
            (x.abs() + 0.5).ln(),
            x.tanh(),
            (x.abs() + 0.25).powf(1.7),
            x.sin(),
            (x as f64).exp() as f32,
        ] {
            h.update(&y.to_bits().to_le_bytes());
        }
    }
    format!(
        "kpath={}-{} cpu=[{feats}] built=[{}] libm={:016x}",
        std::env::consts::ARCH,
        std::env::consts::OS,
        built.join("+"),
        h.finish()
    )
}

/// Default decode cutoff for the tiled attention (padded n_kv); below it the per-head path
/// (fewer barriers) is faster at short context. Codex: Qwen3.6 1K decode -12 % tiled.
pub const ATTN_TILED_MIN_KV: usize = 4096;

/// O70-KEEP: default decode cutoff of the fused attention (padded n_kv, `OXE_ATTN_FUSED_MIN_KV`),
/// its own knob now (it rode `OXE_ATTN_TILED_MIN_KV` before); the same value, so multi-lane runs
/// behave as before by default.
pub const ATTN_FUSED_MIN_KV: usize = 4096;
/// O70-POLICY: single-lane runs take the fused attention only from this padded n_kv
/// (`OXE_ATTN_FUSED_1LANE_MIN_KV`). Codex's chunk-256 numbers: one lane -2.6% at 8K, +2.4% at 32K,
/// while 2-lane verify gains 30-33% at 6-8K; so below 16K one lane stays on the tiled kernel.
pub const ATTN_FUSED_1LANE_MIN_KV: usize = 16_384;

/// Most tokens one run can carry (verify width; MTP catch-up + draft lane; DFlash2 / SAM-15 / Burst-31).
pub const MAX_LANES: usize = 32;

/// Bitmask of the lowest `n` lanes (`0..=32`), avoiding shift overflow when `n >= 32`.
#[inline]
const fn lanes_mask(n: usize) -> u32 {
    if n >= 32 {
        u32::MAX
    } else {
        (1u32 << n) - 1
    }
}

/// DEC-PB: positions per block of the position-blocked V^T . p kernel (`--attn-out pb`).
pub const ATTN_OUT_PB_DEFAULT: usize = 256;

/// DEC-PB (v0.1.4): the kernel of step [3] of the tiled decode / verify attention (V^T . p, f16
/// V). `Legacy` = `oxe_dot_f16_tile` (each 4-row V^T group streams ALL probability columns over
/// n32 positions from L2: ~16 MiB per thread per layer at 64K plain, 32 MiB verify, against
/// 8 MiB of V); `Pb(n)` = `oxe_dot_f16_tile_pb` with blocks of `n` positions of all columns
/// (L1-sized), used by every V^T row of the thread's 32-row tile before moving on. Every
/// accumulator sees the same `vfmaq_f16` sequence: the results are BIT-IDENTICAL for any `n`
/// (tests `dec_pb_*`), so the choice is not part of the state identity (like OXE_KV_V_THP,
/// unlike the lossless-but-listed ARITH_KNOBS). `OXE_ATTN_OUT=legacy|pb|pb<N>` at construction,
/// `--attn-out` on oxe-server / oxe; default `Legacy` until the hardware gate passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnOut {
    Legacy,
    Pb(usize),
}

impl AttnOut {
    /// `legacy`, `pb` (= pb256) or `pb<N>` with N a multiple of 32 in [32, 4096].
    #[expect(clippy::manual_is_multiple_of)]
    pub fn parse(s: &str) -> Option<AttnOut> {
        let s = s.trim().to_ascii_lowercase();
        match s.as_str() {
            "legacy" => Some(AttnOut::Legacy),
            "pb" => Some(AttnOut::Pb(ATTN_OUT_PB_DEFAULT)),
            _ => {
                let n: usize = s.strip_prefix("pb")?.parse().ok()?;
                ((32..=4096).contains(&n) && n % 32 == 0).then_some(AttnOut::Pb(n))
            }
        }
    }

    pub fn name(&self) -> String {
        match self {
            AttnOut::Legacy => "legacy".into(),
            AttnOut::Pb(n) if *n == ATTN_OUT_PB_DEFAULT => "pb".into(),
            AttnOut::Pb(n) => format!("pb{n}"),
        }
    }

    /// `OXE_ATTN_OUT` (unset or unparseable: legacy, with a warning for the latter).
    pub fn from_env() -> AttnOut {
        match std::env::var("OXE_ATTN_OUT") {
            Ok(v) => AttnOut::parse(&v).unwrap_or_else(|| {
                eprintln!("OXE_ATTN_OUT={v}: legacy|pb|pb<N> (N multiple of 32 in [32, 4096]); using legacy");
                AttnOut::Legacy
            }),
            Err(_) => AttnOut::Legacy,
        }
    }
}

/// 16-byte aligned scratch unit (one float16x8 accumulator of `oxe_dot_f16_tile_pb`).
#[derive(Clone, Copy, Default)]
#[repr(C, align(16))]
struct A16([u8; 16]);

// ------------------------------------------------------------------ timing

#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub fn ticks() -> u64 {
    let v: u64;
    // SAFETY: reading the virtual counter is allowed at EL0 on Linux/aarch64.
    unsafe { std::arch::asm!("mrs {}, cntvct_el0", out(reg) v, options(nomem, nostack)) };
    v
}

#[cfg(target_arch = "aarch64")]
pub fn tick_hz() -> u64 {
    let v: u64;
    // SAFETY: as above.
    unsafe { std::arch::asm!("mrs {}, cntfrq_el0", out(reg) v, options(nomem, nostack)) };
    v
}

/// Not aarch64 (O-174: the stub-engine server build): nanoseconds of a monotonic clock.
#[cfg(not(target_arch = "aarch64"))]
pub fn ticks() -> u64 {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_nanos() as u64
}

#[cfg(not(target_arch = "aarch64"))]
pub fn tick_hz() -> u64 {
    1_000_000_000
}

/// Optional server observer. Sample one lead worker periodically to avoid
/// timing every barrier on every worker. The first argument is wall ticks.
pub type DecodeObserver = fn(u64, Option<&Prof>);
pub static DECODE_OBSERVER: std::sync::OnceLock<DecodeObserver> = std::sync::OnceLock::new();

/// Per-thread accumulators (ticks), summed over profiled tokens (runs: a verify run of n lanes
/// counts once). `phase_wait` includes the barriers inside a phase (attention's inner barriers);
/// `phase_bytes` are the bytes this thread asked for (weight rows once per run whatever the lane
/// count, KV positions x row bytes for its share of the heads, delta-net state per lane).
#[derive(Clone, Default, Debug)]
pub struct Prof {
    pub phase_work: [u64; PhaseKind::ALL.len()],
    pub phase_wait: [u64; PhaseKind::ALL.len()],
    pub tokens: u64,
    pub phase_bytes: [u64; PhaseKind::ALL.len()],
    /// work ticks of sub-steps, see [`PROF_SUB_NAMES`]
    pub sub_work: [u64; 2],
}

/// OD-1: sub-steps inside a phase kind (work ticks; they sum to that phase's work).
pub const PROF_SUB_NAMES: [&str; 2] = [
    "deltanet_mix.gemv (qkv, z, beta, alpha rows)",
    "deltanet_mix.recur (conv, l2, gates, delta rule, norm)",
];

/// What a decode phase kind is made of (for the OD-1 table).
pub fn phase_class(k: PhaseKind) -> &'static str {
    match k {
        PhaseKind::RecMix => "dense GEMV + delta-net",
        PhaseKind::RecOut | PhaseKind::AttnQkv | PhaseKind::AttnOut => "dense GEMV",
        PhaseKind::AttnCore => "attention (KV)",
        PhaseKind::MoeRouter => "router + shared gate/up",
        PhaseKind::MoeGateUp => "expert gate/up",
        PhaseKind::MoeDown => "expert down + shared down",
        PhaseKind::Head => "output head",
        PhaseKind::DenseGateUp => "dense FFN gate/up",
        PhaseKind::DenseDown => "dense FFN down",
    }
}

// OD-1 per-thread profile counters of the phase in flight (only touched with `profile` on)
thread_local! {
    static PROF_BYTES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static PROF_IWAIT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static PROF_SUB0: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[inline]
fn prof_add(c: &'static std::thread::LocalKey<std::cell::Cell<u64>>, v: u64) {
    c.with(|x| x.set(x.get() + v));
}

#[inline]
fn prof_take(c: &'static std::thread::LocalKey<std::cell::Cell<u64>>) -> u64 {
    c.with(|x| x.replace(0))
}

// ------------------------------------------------------------------ buffers

struct Raw<T> {
    ptr: *mut T,
    len: usize,
}
impl<T> Clone for Raw<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Raw<T> {}
// SAFETY: see the module-level ownership invariants.
unsafe impl<T> Send for Raw<T> {}
unsafe impl<T> Sync for Raw<T> {}
impl<T> Raw<T> {
    fn new(a: &Mapping, off_bytes: usize, len: usize) -> Raw<T> {
        assert!(off_bytes + len * std::mem::size_of::<T>() <= a.len());
        Raw {
            ptr: (a.base() as usize + off_bytes) as *mut T,
            len,
        }
    }
    /// SAFETY: caller upholds the ownership invariants for `r`.
    #[allow(clippy::mut_from_ref)]
    #[inline]
    unsafe fn at(&self, r: Range<usize>) -> &mut [T] {
        debug_assert!(
            r.end <= self.len && r.start <= r.end,
            "{r:?} of {}",
            self.len
        );
        std::slice::from_raw_parts_mut(self.ptr.add(r.start), r.end - r.start)
    }
    #[inline]
    fn ptr_at(&self, i: usize) -> *mut T {
        debug_assert!(i <= self.len);
        // SAFETY: within the buffer.
        unsafe { self.ptr.add(i) }
    }
}

/// A shared buffer with one 64-byte aligned copy per lane.
struct LBuf<T> {
    raw: Raw<T>,
    stride: usize,
}
// With more workers than experts the entire bank enters the two
// cooperative phases. There is no whole-expert phase in this case.
fn expert_waves(k: usize, nt: usize) -> (usize, usize) {
    let rem = k % nt;
    (k - rem, rem)
}

// Offset consecutive MiniCPM5 slots by one extra cache line.
fn expert_stride(ne: usize) -> usize {
    if ne == 2048 {
        2064
    } else {
        ne
    }
}

impl<T> LBuf<T> {
    /// SAFETY: as [`Raw::at`].
    #[allow(clippy::mut_from_ref)]
    #[inline]
    unsafe fn at(&self, ln: usize, r: Range<usize>) -> &mut [T] {
        debug_assert!(r.end <= self.stride);
        self.raw
            .at(ln * self.stride + r.start..ln * self.stride + r.end)
    }
    #[inline]
    fn ptr_at(&self, ln: usize, i: usize) -> *mut T {
        self.raw.ptr_at(ln * self.stride + i)
    }
}

/// Bump allocator over an arena (64-byte aligned pieces).
struct Carve {
    off: usize,
}
impl Carve {
    fn take<T>(&mut self, n: usize) -> (usize, usize) {
        let o = self.off.div_ceil(64) * 64;
        self.off = o + n * std::mem::size_of::<T>();
        (o, n)
    }
    /// `lanes` copies of `n` elements, each 64-byte aligned: (offset, total len, stride).
    fn lanes<T>(&mut self, n: usize, lanes: usize) -> (usize, usize, usize) {
        let per = (64 / std::mem::size_of::<T>()).max(1);
        let stride = n.div_ceil(per) * per;
        let (o, len) = self.take::<T>(stride * lanes);
        (o, len, stride)
    }
}

/// First strict maximum above -inf. The kernel returns index zero when
/// no element qualifies, so callers still compare the value with their seed.
#[inline]
fn first_max(row: &[f32]) -> usize {
    let n = i32::try_from(row.len()).expect("head slice exceeds kernel range");
    assert!(n > 0);
    // SAFETY: n is the nonzero number of contiguous readable floats.
    unsafe { ffi::oxe_argmax_first(row.as_ptr(), n) as usize }
}

/// A greedy Metal burst leaves the logits arena stale. Fail closed for
/// proposals outside the two returned scores, including ties for second.
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
fn mini_candidate_score([first, next, a, b]: [u32; 4], token: u32) -> f32 {
    if token == first {
        f32::from_bits(a)
    } else if token == next {
        f32::from_bits(b)
    } else {
        f32::NEG_INFINITY
    }
}

/// Merge consecutive head slices in vocabulary order. Only a new winner can
/// require a second scan. Exclude its position, preserving the earlier id on
/// equal logits (including signed zeros) and ignoring NaNs like the scalar loop.
fn head_top2(row: &[f32], base: usize, best: &mut (f32, u32), second: &mut (f32, u32)) {
    if row.is_empty() {
        return;
    }
    let i = first_max(row);
    let value = row[i];
    if value > best.0 {
        *second = *best;
        *best = (value, (base + i) as u32);
        for (start, part) in [(0, &row[..i]), (i + 1, &row[i + 1..])] {
            if !part.is_empty() {
                let j = first_max(part);
                if part[j] > second.0 {
                    *second = (part[j], (base + start + j) as u32);
                }
            }
        }
    } else if value > second.0 {
        *second = (value, (base + i) as u32);
    }
}

/// Activation scratch for both formats, quantised on demand from the current f32 vector.
struct Acts {
    q8k: Vec<u8>,
    q80: Vec<u8>,
    ok: [bool; 2],
    packed_norm: Option<Tid>,
}
impl Acts {
    fn new(n: usize) -> Acts {
        Acts {
            q8k: vec![0; ActType::Q8K.bytes(n)],
            q80: vec![0; ActType::Q8_0.bytes(n)],
            ok: [false; 2],
            packed_norm: None,
        }
    }
    fn invalidate(&mut self) {
        self.ok = [false; 2];
        self.packed_norm = None;
    }
    /// Activation for weight type `q` from `x` (quantised once per invalidation).
    fn get(&mut self, q: QType, x: &[f32]) -> *const u8 {
        let at = q.act();
        let i = (at == ActType::Q8_0) as usize;
        let buf = if i == 0 { &mut self.q8k } else { &mut self.q80 };
        if !self.ok[i] {
            quantize_act(at, x, &mut buf[..at.bytes(x.len())]);
            self.ok[i] = true;
        }
        buf.as_ptr()
    }
}

mod cluster;
mod witness;

#[derive(Clone, Copy, PartialEq, Eq)]
enum HeadScan {
    Full,
    Masked,
    LinearDrop,
}

// Each queue has one consumer phase. Reset it in a different phase
// separated by an existing team barrier. Only ownership needs atomicity.
#[derive(Default)]
struct TileQueues {
    rows: usize,
    qkv: sched::Padded<AtomicUsize>,
    out: sched::Padded<AtomicUsize>,
    gate: sched::Padded<AtomicUsize>,
    down: sched::Padded<AtomicUsize>,
    head: sched::Padded<AtomicUsize>,
}

impl TileQueues {
    #[inline]
    fn ranges<'a>(
        &'a self,
        counter: &'a AtomicUsize,
        total: usize,
        fallback: Range<usize>,
        minimum: usize,
    ) -> impl Iterator<Item = Range<usize>> + 'a {
        let mut fixed = (self.rows == 0).then_some(fallback);
        let step = self.rows.max(minimum);
        std::iter::from_fn(move || {
            if self.rows == 0 {
                return fixed.take();
            }
            let start = counter.fetch_add(1, Relaxed) * step;
            (start < total).then_some(start..(start + step).min(total))
        })
    }
}

struct BudgetUnion {
    selected: [bool; 160],
    scores: [f32; 160],
    freq: [u8; 160],
}
impl Default for BudgetUnion {
    fn default() -> Self {
        Self {
            selected: [false; 160],
            scores: [0.; 160],
            freq: [0; 160],
        }
    }
}
impl BudgetUnion {
    fn add(&mut self, ln: usize, e: usize, score: f32) {
        if ln == 0 {
            self.selected[e] = true
        } else if score.is_finite() {
            self.scores[e] += score;
            self.freq[e] += 1
        }
    }
    fn select(&mut self, budget: usize) {
        for _ in 16..budget {
            let winner = (0..160)
                .filter(|&e| !self.selected[e] && self.freq[e] > 0)
                .max_by(|&a, &b| {
                    self.scores[a]
                        .total_cmp(&self.scores[b])
                        .then(self.freq[a].cmp(&self.freq[b]))
                        .then(b.cmp(&a))
                });
            if let Some(e) = winner {
                self.selected[e] = true
            } else {
                break;
            }
        }
    }
    fn compact(&self, ids: &mut [i32], w: &mut [f32], sum: f32, floor: usize) -> Option<usize> {
        if floor == 0 {
            return Some(ids.len());
        }
        let mut count = 0;
        let mut mass = 0.;
        for i in 0..ids.len() {
            if self.selected[ids[i] as usize] {
                ids[count] = ids[i];
                w[count] = w[i];
                mass += w[i];
                count += 1;
            }
        }
        (count >= floor && mass.is_finite() && mass > 0. && mass >= 0.55 * sum).then_some(count)
    }
}

struct ThreadState {
    dense_fitq: fitq::activation::DenseScratch,
    xin: Vec<f32>,
    xn: Vec<f32>,
    acts: Acts,
    // Retain the producer's choice across speculative lane dropping.
    private_x1: bool,
    /// recurrent: conv input / output channels (global channel index; own channels only)
    qkv: Vec<f32>,
    conv: Vec<f32>,
    z: Vec<f32>,
    zs: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    gate: Vec<f32>,
    beta_s: Vec<f32>,
    delta: Vec<f32>,
    gdn_out: Vec<f32>,
    tmpn: Vec<f32>,
    /// attention: q + gate rows (global index, own heads), roped q, K for the current position
    qg: Vec<f32>,
    q: Vec<f32>,
    /// Row-split `AttnQkvRowSplit`: thread-local packed Q columns (allocated lazily on lane 0 only).
    aq16_local: Vec<u16>,
    aq8_local: Vec<u8>,
    kn: Vec<f32>,
    k16: Vec<u16>,
    q16: Vec<u16>,
    kq: Vec<f32>,
    mask: Vec<f32>,
    wp: Vec<f32>,
    p16: Vec<u16>,
    aout: Vec<f32>,
    gsig: Vec<f32>,
    /// int8 KV (O-13): one quantised row, the dequantisation scratch, output accumulators
    /// (empty in f16 mode)
    kq8: Vec<u8>,
    kv8s: Kv8Scratch,
    kv8acc: Vec<f32>,
    /// O-70 fused attention scratch (grown on first use; lane 0's only)
    fa: fattn::FaScratch,
    /// Fused `AttnCore + AttnOut` T=1 local gated attention output `[n_head * head_dim]` in L1
    o_local: Vec<f32>,
    /// DEC-PB: accumulators of `oxe_dot_f16_tile_pb` (rows x columns x 4 vectors; grown on first
    /// use; lane 0's only)
    pbst: Vec<A16>,
    /// Tree verification lazy scratch (0 bytes until branching `verify_tree` runs; lane 0 only)
    tree_q16: Vec<u16>,
    tree_kq: Vec<f32>,
    tree_p16: Vec<u16>,
    tree_v8: Vec<u8>,
    /// generic GEMV output scratch
    tmp: Vec<f32>,
    g: Vec<f32>,
    u: Vec<f32>,
    /// MoE
    probs: Vec<f32>,
    pwp: Vec<f32>,
    ids: Vec<i32>,
    iscr: Vec<i32>,
    w: Vec<f32>,
    /// Effective active expert count for this lane after optional Lever B weight-threshold pruning
    /// (always equals `d.n_expert_used` in strict mode).
    k_eff: usize,
    sh_gate: f32,
    dtmp: Vec<f32>,
    /// L1-fused expert-parallel MoE scratch: SwiGLU output + quantized act for routed & shared expert
    moe_h: Vec<f32>,
    moe_hq: Vec<u8>,
    sh_hq: Vec<u8>,
    /// multi-lane / dynamic MoE: (expert_id, lane_count) sorted by lane_count descending
    moe_tasks: Vec<(u32, u8)>,
    tq_scores: Vec<f32>,
    cpm_input: Vec<f32>,
    cpm_work: oxq2h::Workspace,
    /// MTP entry: [enorm(embd); hnorm(h)] (empty without MTP)
    cat: Vec<f32>,
    /// multi-lane MoE: union of the lanes' experts, and of their (expert, block) units
    route_lanes: Vec<u128>,
    uni_e: Vec<u32>,
    uni_u: Vec<(u32, u32)>,
    prof: Prof,
}

/// Debug capture of named intermediates (llama.cpp tensor names), enabled per engine.
#[derive(Default)]
pub struct Trace {
    bufs: Mutex<HashMap<String, Vec<f32>>>,
}
impl Trace {
    fn put(&self, name: &str, il: Option<usize>, total: usize, off: usize, data: &[f32]) {
        let key = match il {
            Some(l) => format!("{name}-{l}"),
            None => name.to_string(),
        };
        let mut m = self.bufs.lock().unwrap();
        let v = m.entry(key).or_insert_with(|| vec![f32::NAN; total]);
        v[off..off + data.len()].copy_from_slice(data);
    }
    pub fn take(&self) -> HashMap<String, Vec<f32>> {
        std::mem::take(&mut *self.bufs.lock().unwrap())
    }
}

#[derive(Clone, Debug)]
pub struct EngineConfig {
    /// KV-cache capacity in positions (rounded up to a multiple of 256).
    pub n_ctx: usize,
    /// Keep the full logits of every step (KLD / debugging).
    pub logits: bool,
    pub trace: bool,
    pub profile: bool,
}

/// v0.5.11 per-request `:fast` & `:turbo` acceleration configuration.
/// `FastModeV2Config::strict()` (default) sets every lever to zero/false (100% bit-exact strict).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FastModeV2Config {
    pub turbo_decode: bool,
    /// Permit the optional planar sidecar only in the fast preset.
    pub allow_oxq3p: bool,
    pub adaptive_verify: bool,
    /// Allow fixed-width pruned router during exact-argmax (`relax_delta == 0.0`) SAM copy verify.
    pub pruned_copy_exact: bool,
    /// Allow Gap12-relaxed linear copy verify (`verify_copy_relaxed` + two-sided `accepts_child`).
    pub relaxed_copy_verify: bool,
    /// Candidate width for opt-in MiniCPM5 Metal routing. Zero keeps all experts.
    pub mini_metal_k: u8,
    /// Base logit margin delta for Gap12-adaptive relaxed speculative acceptance (`0.0` = strict).
    pub relax_delta: f32,
    /// Logit gap threshold (`pred_val - second_val >= gap_lock`) above which target tokens lock
    /// strictly (`0.0` = flat `relax_delta` without gap taper).
    pub gap_lock: f32,
    /// Dynamic MoE router weight threshold for decode/verify pruning (`0.0` = strict off).
    pub moe_prune_tau: f32,
    /// Minimum active experts retained when MoE pruning is enabled (`0` = engine default).
    pub moe_min_k: usize,
    /// Number of leading MoE layers (`0..moe_edge_first`) kept at full `k` (`3`: `0..=2`).
    pub moe_edge_first: usize,
    /// Number of trailing MoE layers (`n_layer - moe_edge_last..`) kept at full `k` (`2`).
    pub moe_edge_last: usize,
    /// Target active experts on middle MoE layers (`0` = use `moe_min_k`; `8` `:fast`, `6` `:turbo`).
    pub moe_k_mid: usize,
    /// Maximum unique experts in a MiniCPM5 fast verify layer (zero disables).
    pub moe_union_budget: usize,
    /// Minimum retained experts for each non-anchor verify lane.
    pub moe_budget_lane_floor: usize,
    /// Singleton (`freq[e] == 1`) tail pruning threshold in multi-lane verify batches
    /// (`0.055` `:fast`, `0.075` `:turbo`).
    pub moe_tau_solo: f32,
    /// Hard floor on surviving experts per token during middle-layer singleton pruning (`6`).
    pub moe_k_floor: usize,
    /// Enable per-request Hexagon HMX dense speculative verify (e.g. Nanbeige).
    pub npu_verify: bool,
    /// Enable Nanbeige cascaded split-loop verify (`Loop 1 -> prune dead lanes -> Loop 2 surviving`).
    pub fast_loop1_cascade: bool,
    /// Loop-1 pruning margin (`cand_val_L1 < max_val_L1 - margin` prunes dead suffix lanes; `1.5`).
    pub loop1_prune_delta: f32,
    /// Loop-1 gap12 threshold to skip Loop-2 LM head on confident non-hard-locked lanes (`2.2`).
    pub loop1_skip_head_gap: f32,
    /// Zero-RAM `fattn.rs` sparse attention max mid-chunks (`0` = strict; `2` `:fast`; `1` `:turbo`).
    pub fast_max_mid_chunks: usize,
    /// Zero-RAM draft hot-vocab prefix slice cap (`0` = auto/default; `12_288` DFlash2 / `16_384` DSpark).
    pub fast_vocab_cap: usize,
}

impl FastModeV2Config {
    /// 100% strictly-lossless configuration (every fast lever disabled).
    pub const fn strict() -> Self {
        Self {
            turbo_decode: false,
            allow_oxq3p: false,
            adaptive_verify: false,
            pruned_copy_exact: false,
            relaxed_copy_verify: false,
            relax_delta: 0.0,
            gap_lock: 0.0,
            moe_prune_tau: 0.0,
            moe_min_k: 0,
            moe_edge_first: 0,
            moe_edge_last: 0,
            mini_metal_k: 0,
            moe_k_mid: 0,
            moe_union_budget: 0,
            moe_budget_lane_floor: 0,
            moe_tau_solo: 0.0,
            moe_k_floor: 0,
            npu_verify: false,
            fast_loop1_cascade: false,
            loop1_prune_delta: 0.0,
            loop1_skip_head_gap: 0.0,
            fast_max_mid_chunks: 0,
            fast_vocab_cap: 0,
        }
    }

    /// Near-lossless `:fast` preset (2x-4x decode speedup, 0 B extra model RAM).
    pub const fn fast() -> Self {
        Self {
            turbo_decode: false,
            allow_oxq3p: true,
            adaptive_verify: true,
            pruned_copy_exact: false,
            relaxed_copy_verify: false,
            relax_delta: 0.25,
            gap_lock: 2.0,
            moe_prune_tau: 0.035,
            moe_min_k: 8,
            moe_edge_first: 3,
            moe_edge_last: 2,
            mini_metal_k: 10,
            moe_k_mid: 8,
            moe_union_budget: 20,
            moe_budget_lane_floor: 4,
            moe_tau_solo: 0.055,
            moe_k_floor: 6,
            npu_verify: true,
            fast_loop1_cascade: true,
            loop1_prune_delta: 1.5,
            loop1_skip_head_gap: 2.2,
            fast_max_mid_chunks: 2,
            fast_vocab_cap: 0,
        }
    }

    /// Aggressive `:turbo` preset (4x-10x decode speedup, 0 B extra model RAM).
    pub const fn turbo() -> Self {
        Self {
            turbo_decode: true,
            allow_oxq3p: false,
            adaptive_verify: false,
            pruned_copy_exact: false,
            relaxed_copy_verify: false,
            relax_delta: 0.45,
            gap_lock: 2.5,
            moe_prune_tau: 0.045,
            moe_min_k: 6,
            moe_edge_first: 3,
            moe_edge_last: 2,
            mini_metal_k: 8,
            moe_k_mid: 6,
            moe_union_budget: 0,
            moe_budget_lane_floor: 0,
            moe_tau_solo: 0.075,
            moe_k_floor: 6,
            npu_verify: true,
            fast_loop1_cascade: true,
            loop1_prune_delta: 1.5,
            loop1_skip_head_gap: 2.2,
            fast_max_mid_chunks: 1,
            fast_vocab_cap: 0,
        }
    }
}

/// Apply RoPE in-place to one head (`n_rot` rotated dims): NeoX split-half (`rope_neox = true`)
/// or Llama interleaved pairs (`rope_neox = false`), sharing the same `(cos, sin)` cache.
#[inline]
pub(crate) fn apply_rope_inplace(x: &mut [f32], n_rot: usize, cache: &[f32], rope_neox: bool) {
    if rope_neox {
        // SAFETY: x and cache hold >= n_rot floats.
        unsafe {
            ffi::oxe_rope_neox_inplace(x.as_mut_ptr(), n_rot as i32, cache.as_ptr());
        }
    } else {
        let mut i = 0usize;
        while i < n_rot {
            let c = cache[i];
            let s = cache[i + 1];
            let x0 = x[i];
            let x1 = x[i + 1];
            x[i] = x0 * c - x1 * s;
            x[i + 1] = x0 * s + x1 * c;
            i += 2;
        }
    }
}

/// Optional engine features beyond one-token decode (M3.1).
#[derive(Clone, Copy, Default)]
pub struct EngineOptions<'a> {
    /// Tokens per `verify` run (and recurrent-state slots); 0 or 1 = plain decode only.
    pub verify_lanes: usize,
    /// The MTP head (adds one lane for the MTP catch-up + draft run).
    pub mtp: Option<&'a crate::mtp::MtpWeights>,
    /// KV cache element type; None: `OXE_KV_TYPE` (default f16).
    pub kv_type: Option<KvType>,
}

/// MTP head resources inside the engine.
struct MtpRt<'a> {
    w: &'a crate::mtp::MtpWeights,
    phases: Vec<Phase>,
    entry_rows: Vec<Range<usize>>,
}

/// Mode for **v0.5.17 Two-Wave Split-Loop Strict Verify** (`Arch::Nanbeige`,
/// `OXE_NANBEIGE_SPLIT_VERIFY=off|auto|1`, default `off`): runs Loop 1 (`0..n_blocks`, no `Head`)
/// on all `n` lanes, then Loop 2 (`n_blocks..n_layer`) + `Head` on a causal prefix Wave A (`0..m`),
/// early-exiting with 0-ULP bit-exact parity whenever verification rejects inside Wave A, and
/// running Wave B only on the surviving subtree when Wave A accepts all the way into `m..n`.
/// Defaults to `off` because empirical 8-core `Nanbeige4.3-3B` `Q6_K` testing showed 2× Loop-2
/// weight streaming on Wave-B continuations hurts DRAM-bandwidth-bound decode (`-5%..-39%`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NanbeigeSplitVerifyMode {
    Auto,
    On,
    Off,
}

impl NanbeigeSplitVerifyMode {
    pub fn from_env() -> Self {
        let Ok(raw) = std::env::var("OXE_NANBEIGE_SPLIT_VERIFY") else {
            return Self::Off;
        };
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Self::Auto,
            "1" | "on" | "true" | "yes" | "force" => Self::On,
            "" | "0" | "off" | "false" | "no" => Self::Off,
            _ => Self::Off,
        }
    }
}

/// Auto stays on CPU until a faster packed HMX shape is measured.
pub fn batch_npu_enabled() -> bool {
    cfg!(feature = "npu-prefill")
        && std::env::var("OXE_BATCH_NPU").is_ok_and(|v| v.trim().eq_ignore_ascii_case("on"))
}

/// Maximum number of concurrent independent sequences packed into one multi-slot verify pass.
pub const MAX_BATCH_SLOTS: usize = 32;
/// Packed rows across independent sequences. Each sequence retains the
/// original 32-bit tree and attention limits.
pub const MAX_BATCH_ROWS: usize = kernels_sys::VL_PANEL_MAX_LANES;
/// A COW image can span several independent verifier sweeps.
pub const MAX_FORK_SLOTS: usize = 32;

// A mapping can remain MAP_PRIVATE after its original contents have changed.
// Track the surviving immutable range separately from mapping ownership.
#[derive(Default)]
struct ForkRange {
    image: Option<std::sync::Arc<()>>,
    end: AtomicUsize,
}

impl ForkRange {
    fn common(&self, other: &Self) -> usize {
        match (&self.image, &other.image) {
            (Some(a), Some(b)) if std::sync::Arc::ptr_eq(a, b) => {
                self.end.load(Relaxed).min(other.end.load(Relaxed))
            }
            _ => 0,
        }
    }
}

/// Raw non-owning view of one sequence's KV + recurrent state during a synchronous `thread_run`.
#[derive(Clone, Copy)]
struct KvBacking {
    kcache: Raw<u16>,
    vcache: Raw<u16>,
    kcache8: Raw<u8>,
    vcache8: Raw<u8>,
    conv_state: Raw<f32>,
    ssm_state: Raw<f32>,
    pos0: usize,
    cur_slot: usize,
}

#[derive(Clone, Copy)]
struct MultiSlotSeqMeta {
    kv: KvBacking,
    lane_start: usize,
    lane_end: usize,
}

struct MultiSlotRun {
    routes: Option<[[AtomicU64; 4]; MAX_BATCH_SLOTS]>,
    cohorts: [cohort::Group; MAX_BATCH_SLOTS],
    n_seqs: usize,
    seqs: [MultiSlotSeqMeta; MAX_BATCH_SLOTS],
    lane_seq: [(u8, u8); MAX_BATCH_ROWS],
}

impl MultiSlotRun {
    // Only team member zero writes. The dispatch join publishes the masks.
    // Collisions affect scheduling only. Never observe unverified draft rows.
    fn observe_routes(&self, states: &[ThreadState], layer: usize) {
        let Some(routes) = &self.routes else { return };
        for (seq, row) in self.seqs[..self.n_seqs].iter().zip(routes) {
            let ts = &states[seq.lane_start];
            let mut mask = 0u64;
            for &id in &ts.ids[..ts.k_eff] {
                mask |= 1u64 << ((id as u32).wrapping_mul(0x9e3779b9) >> 26);
            }
            row[layer % 4].store(mask, Relaxed);
        }
    }
}

/// Independent sequence KV + recurrent state for multi-slot continuous batching (`B = 2..=32`).
/// Matches the engine's exact KV & recurrent buffer layout using demand-paged 4 KiB anonymous
/// memory so untouched context positions consume 0 physical RAM.
pub struct SlotKv {
    fork_range: ForkRange,
    shared_prefix: bool,
    _arena: Mapping,
    n_ctx: usize,
    n_att: usize,
    kv: KvType,
    v_stride: usize,
    v_len: usize,
    k8_len: usize,
    v8_len: usize,
    packed_v_row: usize,
    conv_len_all: usize,
    ssm_len_all: usize,
    n_slots: usize,
    kcache: Raw<u16>,
    vcache: Raw<u16>,
    kcache8: Raw<u8>,
    vcache8: Raw<u8>,
    conv_state: Raw<f32>,
    ssm_state: Raw<f32>,
    pos: usize,
    hw: usize,
    cur_slot: usize,
}

// SAFETY: `SlotKv` owns `_arena` exclusively and is only accessed under `&mut` or synchronously
// during `verify_multi_slot`.
unsafe impl Send for SlotKv {}
unsafe impl Sync for SlotKv {}

impl Drop for SlotKv {
    fn drop(&mut self) {
        let base = self._arena.base() as usize;
        let end = base.saturating_add(self._arena.len());
        // SAFETY: SlotKv is being dropped between runs; evict any cached Vulkan host imports.
        unsafe {
            crate::vk_attn::evict_host_range(base, end);
        }
    }
}

/// Packed V is head-major. Clearing the entire buffer on reset would
/// fault in every unused page (or copy every private memfd page).
fn clear_packed_v(bytes: &mut [u8], row: usize, ctx: usize, used: usize) {
    if !bytes.is_empty() && used > 0 {
        for head in bytes.chunks_exact_mut(row * ctx) {
            head[..used * row].fill(0);
        }
    }
}

#[test]
fn mixed_kv_reset_only_touches_written_rows() {
    for ctx in [131072, 262144] {
        for row in [18, 34] {
            let mut bytes = vec![1; 2 * ctx * row];
            clear_packed_v(&mut bytes, row, ctx, 257);
            for head in bytes.chunks_exact(ctx * row) {
                assert!(head[..257 * row].iter().all(|&v| v == 0));
                assert!(head[257 * row..].iter().all(|&v| v == 1));
            }
        }
    }
}

impl SlotKv {
    pub fn shares_prefix(&self) -> bool {
        self.shared_prefix
    }
    /// Current logical sequence length (tokens committed in this slot's KV).
    #[inline]
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// High-water mark of KV positions written since the last reset.
    #[inline]
    pub fn hw(&self) -> usize {
        self.hw
    }

    #[inline]
    pub fn n_ctx(&self) -> usize {
        self.n_ctx
    }

    #[inline]
    fn note_kv(&mut self, end: usize) {
        if end > self.hw {
            self.hw = end;
        }
    }

    #[inline]
    fn backing(&self) -> KvBacking {
        KvBacking {
            kcache: self.kcache,
            vcache: self.vcache,
            kcache8: self.kcache8,
            vcache8: self.vcache8,
            conv_state: self.conv_state,
            ssm_state: self.ssm_state,
            pos0: self.pos,
            cur_slot: self.cur_slot,
        }
    }

    /// Reset this slot to an empty sequence (`pos = 0`), zeroing all touched V/recurrent state so
    /// recycled slots can never leak data across requests or tenants.
    pub fn reset(&mut self) {
        let hw = self.hw.min(self.n_ctx);
        // SAFETY: exclusive `&mut self` access between runs.
        unsafe {
            self.conv_state.at(0..self.conv_state.len).fill(0.0);
            self.ssm_state.at(0..self.ssm_state.len).fill(0.0);
            if hw > 0 && self.vcache.len > 0 {
                for r in 0..self.vcache.len / self.v_stride {
                    self.vcache
                        .at(r * self.v_stride..r * self.v_stride + hw)
                        .fill(0);
                }
            }
            if hw > 0 && self.vcache8.len > 0 {
                clear_packed_v(
                    self.vcache8.at(0..self.vcache8.len),
                    self.packed_v_row,
                    self.n_ctx,
                    hw,
                );
            }
        }
        self.fork_range.end.store(0, Relaxed);
        self.pos = 0;
        self.hw = 0;
        self.cur_slot = 0;
    }

    /// Reset and release physical pages (`MADV_DONTNEED`) back to the OS for idle slots.
    pub fn release_pages(&mut self) {
        if self.shared_prefix {
            self.reset();
            return;
        }
        self.fork_range.end.store(0, Relaxed);
        self.pos = 0;
        self.hw = 0;
        self.cur_slot = 0;
        let len = self._arena.len();
        if len > 0 {
            // SAFETY: advisory on our own anonymous private mapping; pages re-fault as zeros.
            unsafe {
                libc::madvise(
                    self._arena.base() as *mut libc::c_void,
                    len,
                    libc::MADV_DONTNEED,
                );
            }
        }
    }
}

/// One sequence slot packed into a [`Engine::verify_multi_slot`] call.
pub struct MultiSlotSeq<'a> {
    /// Independent KV + recurrent state for this sequence, or `None` to use the engine's primary
    /// KV/recurrent state (Slot 0).
    pub slot: Option<&'a mut SlotKv>,
    /// Tokens to run for this sequence at `pos0..pos0 + tokens.len()`.
    pub tokens: &'a [u32],
}

/// Output of [`Engine::verify_multi_slot`]: greedy argmax per packed lane plus per-sequence lane
/// slices into `argmax`, [`Engine::logits_lane`], and [`Engine::tapped_lane`].
#[derive(Clone, Copy, Debug)]
pub struct MultiSlotVerifyOut {
    pub argmax: [u32; MAX_BATCH_ROWS],
    /// Four recent layer buckets for committed anchors only. Scheduling hint.
    pub routes: [[u64; 4]; MAX_BATCH_SLOTS],
    pub lane_starts: [usize; MAX_BATCH_SLOTS],
    pub lane_counts: [usize; MAX_BATCH_SLOTS],
    pub n_seqs: usize,
}

/// What one run computes.
struct Run<'r> {
    phases: &'r [Phase],
    toks: &'r [u32],
    pos0: usize,
    /// lanes whose output-head logits/argmax are computed
    head_mask: u32,
    head_norm: Tid,
    mtp: bool,
    /// MTP KV seeding only (entry + K/V of the MTP layer; no attention, MoE or head)
    seed: bool,
    /// Optional branching tree topology (`verify_tree`). `None` for linear chains (0 overhead).
    tree: Option<fattn::TreeSpec>,
    /// Live active lane count for Mid-Verify Lane Dropping (starts at `toks.len()`).
    active_lanes: AtomicUsize,
    /// Exact first layer index where Mid-Verify Lane Drop shrank `active_lanes`
    /// (`n_layer` if all trunk layers ran at full width, including Two-Wave `Head`-only skips).
    drop_layer: AtomicUsize,
    /// Optional per-lane survival probabilities (`verify_with_survivals`).
    survivals: Option<&'r [f32]>,
    /// Optional start layer index (e.g., `Some(d.n_blocks)` for Loop-2-only verification).
    start_at_layer: Option<usize>,
    /// Optional early exit after logical layer `stop_after_layer` (e.g., Loop-1 self-spec draft).
    stop_after_layer: Option<usize>,
    /// Persistent output-lane offset (`hidden_tap`, `logits`, `hout`, `argmax`, `cand_val`) for
    /// Wave B of Two-Wave Split-Loop verify so Wave A lanes `0..lane_offset` remain intact.
    lane_offset: usize,
    union_budget: usize,
    /// Preserve the configured fast router only on explicit greedy workspace replay.
    replay_router: bool,
    /// Copy verification keeps full/pruned copy routing and resident-copy dispatch.
    exact_copy: bool,
    /// Allow `cand_val` capture and Gap12-relaxed head decisions (`!exact_copy` or `RelaxedCopy`).
    relaxed_head: bool,
    /// Optional multi-slot packed batch metadata (`verify_multi_slot`); `None` for `B=1` (0 overhead).
    multi_slot: Option<&'r MultiSlotRun>,
}

#[derive(Clone, Copy, PartialEq)]
enum VerifyKind {
    Speculative,
    Copy,
    RelaxedCopy,
    FastReplay,
}

/// Column padding of the decode attention scratch with OXE_DEC_ATTN_PAD=1 (elements; 13 cache
/// lines of f32), so the group's score / probability columns no longer alias one L1 set.
pub const DEC_ATT_PAD: usize = 208;

/// Test / bench reference of one query head's attention: q (f32, roped), K / V of positions
/// [0, n) as f32 [position][dim], scale; writes the head_dim outputs (before the sigmoid gate).
/// Compiled only for tests and the bench-only `f32-reference` feature (never production).
#[cfg(any(test, feature = "f32-reference"))]
pub type AttnRef =
    fn(q: &[f32], k: &[f32], v: &[f32], n: usize, hd: usize, scale: f32, out: &mut [f32]);

/// Optional multi-layer hidden-state tap (DFlash / DSpark): records post-layer residual `x2`
/// (`l_out`) for a set of 0-based target layer indices during `step`, `verify`, and `prefill`.
/// Zero overhead when `layers` is empty.
struct HiddenTap {
    layers: Vec<usize>,
    layer_to_slot: Vec<Option<usize>>,
    n_embd: usize,
    /// `[lanes][layers.len() * n_embd]` written disjointly per `(lane, rows)` in decode/verify.
    lane_buf: UnsafeCell<Vec<f32>>,
    /// `[n_tok][layers.len() * n_embd]` written disjointly per `token` in prefill.
    prefill_buf: UnsafeCell<Vec<f32>>,
}

// SAFETY: reconfigured only under `&mut Engine`, written only to disjoint per-thread/per-row slices
// inside a synchronous `pool.run_job`, and read only after the job completes.
unsafe impl Sync for HiddenTap {}

impl HiddenTap {
    fn empty(n_layer: usize, n_embd: usize) -> Self {
        Self {
            layers: Vec::new(),
            layer_to_slot: vec![None; n_layer],
            n_embd,
            lane_buf: UnsafeCell::new(Vec::new()),
            prefill_buf: UnsafeCell::new(Vec::new()),
        }
    }

    fn set(&mut self, layers: &[usize], lanes: usize) {
        self.layer_to_slot.fill(None);
        for (slot, &l) in layers.iter().enumerate() {
            assert!(
                l < self.layer_to_slot.len(),
                "hidden tap layer {l} >= n_layer {}",
                self.layer_to_slot.len()
            );
            assert!(
                self.layer_to_slot[l].is_none(),
                "duplicate hidden tap layer {l}"
            );
            self.layer_to_slot[l] = Some(slot);
        }
        self.layers.clear();
        self.layers.extend_from_slice(layers);
        let lane_cap = lanes * self.layers.len() * self.n_embd;
        self.lane_buf.get_mut().resize(lane_cap, 0.0);
        self.prefill_buf.get_mut().clear();
    }

    #[inline]
    pub(super) fn is_active(&self) -> bool {
        !self.layers.is_empty()
    }

    #[inline]
    pub(super) fn slot(&self, l: usize) -> Option<usize> {
        if self.layers.is_empty() {
            return None;
        }
        self.layer_to_slot.get(l).copied().flatten()
    }

    #[inline]
    pub(super) fn has_layer(&self, l: usize) -> bool {
        self.slot(l).is_some()
    }

    #[inline]
    fn stride(&self) -> usize {
        self.layers.len() * self.n_embd
    }

    /// # Safety
    /// Caller exclusively owns `(ln, slot, row_start..row_start + src.len())` in `lane_buf`.
    #[inline]
    unsafe fn write_lane_rows(&self, ln: usize, slot: usize, row_start: usize, src: &[f32]) {
        let base = ln * self.stride() + slot * self.n_embd + row_start;
        let ptr = (*self.lane_buf.get()).as_mut_ptr().add(base);
        std::ptr::copy_nonoverlapping(src.as_ptr(), ptr, src.len());
    }

    /// # Safety
    /// No prefill job is in flight (caller holds the `pf` mutex).
    pub(super) unsafe fn resize_prefill(&self, n_tok: usize) {
        (*self.prefill_buf.get()).resize(n_tok * self.stride(), 0.0);
    }

    /// # Safety
    /// Caller exclusively owns `(tok, slot)` in `prefill_buf`; `src.len() == self.n_embd`.
    #[inline]
    pub(super) unsafe fn write_prefill_tok(&self, tok: usize, slot: usize, src: &[f32]) {
        let base = tok * self.stride() + slot * self.n_embd;
        let ptr = (*self.prefill_buf.get()).as_mut_ptr().add(base);
        std::ptr::copy_nonoverlapping(src.as_ptr(), ptr, self.n_embd);
    }
}

// An immutable mapping shared across workers, freed after their last borrow.
struct PlaneHead(usize);
impl Drop for PlaneHead {
    fn drop(&mut self) {
        // SAFETY: unique owner of the handle returned by oxe_plane_open (null is allowed).
        if self.0 != 0 {
            unsafe { ffi::oxe_plane_close(self.0 as *mut _) }
        }
    }
}

/// Each tiled attention lane has independent score and probability columns.
/// Only worker zero advances these counters, after the existing write barriers.
#[derive(Default)]
struct DecodeScratch {
    scores: AtomicUsize,
    probabilities: AtomicUsize,
    v_chunks: AtomicUsize,
}

impl DecodeScratch {
    fn record_rows(&self, scores: usize, probabilities: usize) {
        if scores > self.scores.load(Relaxed) {
            self.scores.store(scores, Relaxed);
        }
        if probabilities > self.probabilities.load(Relaxed) {
            self.probabilities.store(probabilities, Relaxed);
        }
    }

    fn record_chunks(&self, chunks: usize) {
        if chunks > self.v_chunks.load(Relaxed) {
            self.v_chunks.store(chunks, Relaxed);
        }
    }

    fn touched_bytes(&self, n_ctx: usize, stride: usize, heads: usize, hd: usize) -> usize {
        // A full column also covers the sub-page gap to the next column.
        let extent = |n: &AtomicUsize| match n.load(Relaxed).min(n_ctx) {
            n if n == n_ctx => stride,
            n => n,
        };
        heads
            * (4 * extent(&self.scores)
                + 2 * extent(&self.probabilities)
                + 4 * hd * self.v_chunks.load(Relaxed))
    }
}

#[test]
fn decode_scratch_tracks_independent_lane_extents() {
    let ctx = 131_072;
    let stride = ctx + DEC_ATT_PAD;
    let lanes = [DecodeScratch::default(), DecodeScratch::default()];
    let bytes = || {
        lanes
            .iter()
            .map(|l| l.touched_bytes(ctx, stride, 32, 128))
            .sum::<usize>()
    };
    assert_eq!(bytes(), 0);
    for n in 1..=10 {
        lanes[0].record_rows(n, 32);
    }
    assert_eq!(bytes(), 32 * (10 * 4 + 32 * 2));
    lanes[0].record_chunks(1);
    lanes[0].record_rows(1, 32);
    assert_eq!(bytes(), 32 * (10 * 4 + 32 * 2 + 128 * 4));
    let chunks = ctx / kv8::PV_CHUNK;
    let full_lane = 32 * (stride * 6 + chunks * 128 * 4);
    for (i, lane) in lanes.iter().enumerate() {
        lane.record_rows(ctx, ctx);
        lane.record_chunks(chunks);
        assert_eq!(bytes(), (i + 1) * full_lane);
    }
}

// The mapping and all views into it are replaced together between packed runs.
struct LaneScratch {
    _state: Mapping,
    x2: LBuf<f32>,
    x1: LBuf<f32>,
    o: LBuf<f32>,
    kraw: LBuf<f32>,
    /// Row-split `AttnQkvRowSplit`: shared raw Q & gate rows per lane (empty when not row-split).
    qraw: LBuf<f32>,
    graw: LBuf<f32>,
    router: LBuf<f32>,
    hsh: LBuf<f32>,
    hsh_q: LBuf<u8>,
    h: LBuf<f32>,
    hq: LBuf<u8>,
    /// L1-fused expert-parallel MoE partials: per lane, (k_used + 1) x n_embd f32
    /// (slots 0..k_used = routed experts in slot order, slot k_used = shared expert).
    epart: LBuf<f32>,
    logits: LBuf<f32>,
    argmax: LBuf<(f32, u32)>,
    rope: LBuf<f32>,
    /// normalised hidden state after the last layer (llama.cpp `h_nextn`), per lane
    hout: LBuf<f32>,
    /// MTP input hidden state per lane
    hin: LBuf<f32>,
    /// int8 V: raw V rows per lane (f32), quantised after the AttnQkv barrier by the designated
    /// writer of the KV head (whole Q8_0 blocks; the V row split of the plan is by 8 rows)
    vraw: LBuf<f32>,
    /// fused int8 K: Q8_0 query columns (as `aq16`, row_bytes(head_dim) bytes each)
    aq8: Raw<u8>,
    /// fused int8 V: per (KV head, 256-position chunk) partial outputs [col][dim], reduced in
    /// chunk order after a barrier (thread-count invariant)
    vpart: Raw<f32>,
    fpart: Raw<f32>,
    fml: Raw<f32>,
    /// Tiled attention (archived docs/lab-notes/M3-ATTN.md), columns in [kv head][lane][query head in group] order:
    /// f16 q (col * head_dim), sigmoid gate (col * head_dim), scores and f16 probabilities
    /// (col * n_ctx).
    aq16: Raw<u16>,
    agate: Raw<f32>,
    decode_hwm_pos: Box<[DecodeScratch]>,
    akq: Raw<f32>,
    ap16: Raw<u16>,
    /// column stride (elements) of akq / ap16 in the tiled decode attention: n_ctx, or
    /// n_ctx + DEC_ATT_PAD with OXE_DEC_ATTN_PAD=1 (with a power-of-two n_ctx the group's columns
    /// otherwise share one L1 set; the prefill twin is OXE_PF_TILES bit 4 on moe-prefill).
    /// Only addresses change: the results are bit-identical either way.
    acs: usize,
}

#[derive(Clone, Copy)]
struct ScratchShape {
    n_ctx: usize,
    kv: KvType,
    hq_blk: usize,
    hsh_blk: usize,
    row_split_qkv: bool,
    acs: usize,
    logits: bool,
    mtp_width: usize,
}

impl ScratchShape {
    fn allocate(self, d: &ModelDesc, lanes: usize, n: usize) -> Result<LaneScratch, String> {
        let Self {
            n_ctx,
            kv,
            hq_blk,
            hsh_blk,
            row_split_qkv,
            acs,
            logits,
            ..
        } = self;
        let hd = d.head_dim;
        let att_width = d.n_head * hd;
        let k_used = d.n_expert_used;
        let mut c = Carve { off: 0 };
        let x2 = c.lanes::<f32>(d.n_embd, lanes);
        let x1 = c.lanes::<f32>(d.n_embd, lanes);
        let o = c.lanes::<f32>(d.ssm_d_inner.max(att_width), lanes);
        let kraw = c.lanes::<f32>(d.n_head_kv * hd, lanes);
        let qraw = c.lanes::<f32>(if row_split_qkv { att_width } else { 0 }, lanes);
        let graw = c.lanes::<f32>(if row_split_qkv { att_width } else { 0 }, lanes);
        let router = c.lanes::<f32>(d.n_expert, lanes);
        // the shared expert's h row, or the dense FFN's (a model has one of the two)
        let ff_row = d.ff_shexp.max(d.ff_dense);
        let hsh = c.lanes::<f32>(ff_row, lanes);
        let hsh_q = c.lanes::<u8>(ff_row / QK_K * hsh_blk, lanes);
        let h = c.lanes::<f32>(k_used * d.ff_exp, lanes);
        let hq = c.lanes::<u8>(k_used * d.ff_exp / QK_K * hq_blk, lanes);
        let epart = c.lanes::<f32>(
            if k_used > 0 {
                (k_used + 1) * expert_stride(d.n_embd)
            } else {
                0
            },
            lanes,
        );
        let logits = c.lanes::<f32>(if logits { d.n_vocab } else { 0 }, lanes);
        let argmax = c.lanes::<(f32, u32)>(n * 16, lanes);
        let rope = c.lanes::<f32>(hd * (1 + usize::from(d.is_gemma())), lanes);
        let hout = c.lanes::<f32>(d.n_embd, lanes);
        let hin = c.lanes::<f32>(d.n_embd, lanes);
        let aq16 = c.take::<u16>(lanes * att_width);
        let agate = c.take::<f32>(lanes * att_width);
        let akq = c.take::<f32>(lanes * d.n_head * acs);
        let ap16 = c.take::<u16>(lanes * d.n_head * acs);
        let vraw = c.lanes::<f32>(
            if kv.packed_v() || d.arch == "minicpm5_moe" {
                d.n_head_kv * hd
            } else {
                0
            },
            lanes,
        );
        let group = d.n_head / d.n_head_kv;
        let aq8 = c.take::<u8>(if kv.k8() {
            lanes * d.n_head * kv8::row_bytes(hd)
        } else {
            0
        });
        let vpart = c.take::<f32>(if kv.v8() {
            d.n_head_kv * (n_ctx / kv8::PV_CHUNK) * lanes * group * hd
        } else {
            0
        });
        // O-70 / kv8 fused attention partials (after every other buffer; untouched pages unless fused runs)
        let fused_kv_ok = !kv.any8() || kv == KvType::KV8;
        let fpart = c.take::<f32>(if !fused_kv_ok {
            0
        } else {
            fattn::part_len(n_ctx, d.n_head_kv, group, hd, lanes)
        });
        let fml = c.take::<f32>(if !fused_kv_ok {
            0
        } else {
            fattn::ml_len(n_ctx, d.n_head_kv, group, lanes)
        });
        let state = Mapping::anon(c.off, true).map_err(|e| format!("state arena: {e}"))?;
        // Keep decode/verify attention scratch 4 KiB demand-paged (no 2 MiB THP bloat on untouched
        // rows/chunks when `attn_fused` runs or context < n_ctx, saving ~80-100 MiB RSS at 16 lanes).
        if akq.1 > 0 {
            advise_no_thp(&state, akq.0, akq.1 * 4);
        }
        if ap16.1 > 0 {
            advise_no_thp(&state, ap16.0, ap16.1 * 2);
        }
        if vpart.1 > 0 {
            advise_no_thp(&state, vpart.0, vpart.1 * 4);
        }
        if fpart.1 > 0 {
            advise_no_thp(&state, fpart.0, fpart.1 * 4);
        }
        if fml.1 > 0 {
            advise_no_thp(&state, fml.0, fml.1 * 4);
        }
        let f = |p: (usize, usize)| Raw::<f32>::new(&state, p.0, p.1);
        let lf = |p: (usize, usize, usize)| LBuf {
            raw: Raw::<f32>::new(&state, p.0, p.1),
            stride: p.2,
        };
        let lu = |p: (usize, usize, usize)| LBuf {
            raw: Raw::<u8>::new(&state, p.0, p.1),
            stride: p.2,
        };
        let scratch = LaneScratch {
            x2: lf(x2),
            x1: lf(x1),
            o: lf(o),
            kraw: lf(kraw),
            qraw: lf(qraw),
            graw: lf(graw),
            router: lf(router),
            hsh: lf(hsh),
            hsh_q: lu(hsh_q),
            h: lf(h),
            hq: lu(hq),
            epart: lf(epart),
            logits: lf(logits),
            argmax: LBuf {
                raw: Raw::new(&state, argmax.0, argmax.1),
                stride: argmax.2,
            },
            rope: lf(rope),
            hout: lf(hout),
            hin: lf(hin),
            vraw: lf(vraw),
            aq8: Raw::new(&state, aq8.0, aq8.1),
            vpart: f(vpart),
            fpart: f(fpart),
            fml: f(fml),
            aq16: Raw::new(&state, aq16.0, aq16.1),
            agate: Raw::new(&state, agate.0, agate.1),
            decode_hwm_pos: (0..lanes).map(|_| DecodeScratch::default()).collect(),
            akq: Raw::new(&state, akq.0, akq.1),
            ap16: Raw::new(&state, ap16.0, ap16.1),
            acs,
            _state: state,
        };
        if !d.has_attn_gate && att_width > 0 {
            // Ungated attention (e.g. Nanbeige): fill agate once with 1.0f32 so tiled/fused
            // `x * gate` kernels are bit-exact identity without per-token gate writes.
            // SAFETY: exclusive ownership during construction.
            unsafe { scratch.agate.at(0..lanes * att_width).fill(1.0) };
        }
        Ok(scratch)
    }

    fn thread(self, plan: &Plan, lanes: usize, is_lane0: bool) -> ThreadState {
        let Self {
            n_ctx,
            kv,
            hq_blk,
            hsh_blk,
            mtp_width,
            ..
        } = self;
        let d = &plan.desc;
        let hd = d.head_dim;
        let att_width = d.n_head * hd;
        let k_used = d.n_expert_used;
        let hv = d.ssm_head_v_dim();
        let ff_row = d.ff_shexp.max(d.ff_dense);
        let wide = d
            .n_embd
            .max(d.ssm_d_inner)
            .max(att_width)
            .max(d.ff_exp)
            .max(ff_row)
            .max(mtp_width);
        ThreadState {
            dense_fitq: Default::default(),
            xin: vec![0.0; d.n_embd],
            xn: vec![0.0; d.n_embd],
            acts: Acts::new(wide),
            private_x1: false,
            qkv: vec![0.0; d.ssm_conv_channels()],
            conv: vec![0.0; d.ssm_conv_channels()],
            z: vec![0.0; d.ssm_d_inner],
            zs: vec![0.0; hv],
            alpha: vec![0.0; d.ssm_n_vheads.div_ceil(8) * 8],
            beta: vec![0.0; d.ssm_n_vheads.div_ceil(8) * 8],
            gate: vec![0.0; d.ssm_n_vheads],
            beta_s: vec![0.0; d.ssm_n_vheads],
            delta: vec![0.0; hv],
            gdn_out: vec![0.0; hv],
            tmpn: vec![0.0; hv.max(hd)],
            qg: vec![0.0; 2 * att_width],
            q: vec![0.0; att_width],
            aq16_local: Vec::new(),
            aq8_local: Vec::new(),
            kn: vec![0.0; hd],
            k16: vec![0; d.n_head_kv * hd],
            q16: vec![0; hd],
            kq: if is_lane0 {
                vec![0.0; n_ctx]
            } else {
                Vec::new()
            },
            mask: if is_lane0 {
                vec![0.0; n_ctx]
            } else {
                Vec::new()
            },
            wp: if is_lane0 {
                vec![0.0; n_ctx]
            } else {
                Vec::new()
            },
            p16: if is_lane0 { vec![0; n_ctx] } else { Vec::new() },
            aout: vec![0.0; hd],
            gsig: vec![0.0; hd],
            kq8: vec![
                0;
                if kv.any8() {
                    d.n_head_kv * kv8::row_bytes(hd)
                } else {
                    0
                }
            ],
            kv8s: if is_lane0 && kv.any8() {
                Kv8Scratch::new(kv, hd, lanes * (d.n_head / d.n_head_kv))
            } else {
                Kv8Scratch::empty()
            },
            kv8acc: if is_lane0 && kv.packed_v() {
                vec![0.0; kv8::QK * lanes * (d.n_head / d.n_head_kv)]
            } else {
                Vec::new()
            },
            fa: fattn::FaScratch::default(),
            o_local: if is_lane0 {
                vec![0.0; att_width]
            } else {
                Vec::new()
            },
            pbst: Vec::new(),
            tree_q16: Vec::new(),
            tree_kq: Vec::new(),
            tree_p16: Vec::new(),
            tree_v8: Vec::new(),
            tmp: vec![
                0.0;
                d.n_embd
                    .max(plan.head_chunk)
                    .max(2 * att_width)
                    .max(d.ssm_conv_channels())
            ],
            g: vec![0.0; QK_K.max(ff_row).max(d.ff_exp)],
            u: vec![0.0; QK_K.max(ff_row).max(d.ff_exp)],
            probs: vec![0.0; d.n_expert],
            pwp: vec![0.0; d.n_expert],
            ids: vec![0; k_used],
            iscr: vec![0; d.n_expert],
            w: vec![0.0; k_used],
            k_eff: k_used,
            sh_gate: 0.0,
            dtmp: vec![0.0; (k_used + 1) * d.n_embd],
            moe_h: vec![0.0; d.ff_exp.max(d.ff_shexp)],
            moe_hq: vec![0; (d.ff_exp / QK_K) * hq_blk],
            sh_hq: vec![0; (d.ff_shexp / QK_K) * hsh_blk],
            tq_scores: Vec::new(),
            cpm_input: Vec::new(),
            cpm_work: Default::default(),
            moe_tasks: if is_lane0 {
                Vec::with_capacity(lanes * k_used)
            } else {
                Vec::new()
            },
            cat: vec![0.0; mtp_width],
            route_lanes: if is_lane0 && d.n_expert <= 512 {
                vec![0; d.n_expert]
            } else {
                Vec::new()
            },
            uni_e: if is_lane0 {
                Vec::with_capacity(lanes * k_used)
            } else {
                Vec::new()
            },
            uni_u: if is_lane0 {
                Vec::with_capacity(lanes * k_used * (d.ff_exp / QK_K))
            } else {
                Vec::new()
            },
            prof: Prof::default(),
        }
    }
}

fn pack_routers(
    plan: &Plan,
    ws: &WeightStore,
) -> Vec<Option<kernels_sys::packed_router::PackedF32Router>> {
    let d = &plan.desc;
    let mut budget = 64 * 1024 * 1024usize;
    plan.layers
        .iter()
        .map(|layer| {
            let Ffn::Moe(m) = &layer.ffn else { return None };
            let w = ws.refs.get(m.router)?.as_ref()?;
            if !w.is_f32()
                || w.n_expert != 1
                || w.k != d.n_embd
                || w.rows != d.n_expert
                || w.bytes != w.k.checked_mul(w.rows)?.checked_mul(4)?
                || w.bytes.div_ceil(2) > budget
            {
                return None;
            }
            let packed = kernels_sys::packed_router::PackedF32Router::pack(w.f32_slice(), w.k)?;
            budget = budget.checked_sub(packed.bytes())?;
            Some(packed)
        })
        .collect()
}

/// One independently committed KV mapping in a packed Metal burst.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub struct MiniSlot<'b> {
    pub base: usize,
    pub rows: usize,
    pub kv: &'b mut [u8],
}

/// A synchronous target executor borrows the current slot only for one burst.
/// Positions before `base` are committed. Lane i owns provisional row base+i.
/// The engine retains the only commit, compact, rollback and snapshot logic.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[non_exhaustive]
pub struct MiniBurst<'b> {
    /// Horizon, stop IDs, and GPU state (next ID, count, status, eight winners).
    pub chain: Option<(usize, &'b [u32], &'b mut [u32; 11])>,
    /// Match the single-token projection order when checking a copied span.
    pub exact_copy: bool,
    /// Request-local permission for approximate verification. Packed slots stay strict.
    pub relaxed: bool,
    /// Only single-sequence relaxed decode/verify can request a narrower router.
    pub routed_k: u8,
    /// Empty for a single sequence. Otherwise masks restart at each slot
    /// and these mappings replace the single base and KV fields.
    pub slots: &'b mut [MiniSlot<'b>],
    /// In strict greedy scope, return winner and runner-up IDs followed by
    /// their FP32 score bits. Outside that scope fill every logit instead.
    pub top: Option<&'b mut [[u32; 4]]>,
    pub tokens: &'b [u32],
    pub masks: &'b [u32],
    pub pos_ids: &'b [u32],
    pub base: usize,
    pub stride: usize,
    pub kv: &'b mut [u8],
    pub logits: &'b mut [f32],
    pub taps: &'b mut [f32],
    pub hidden: &'b mut [f32],
}

#[cfg_attr(
    not(all(target_os = "macos", target_arch = "aarch64")),
    allow(dead_code)
)]
fn append_mini_metal_state_tag(kv: &mut String, split_attention: bool, pruned_routes: bool) {
    kv.push_str(" decode=mini-metal-f16-kt-vt-v1");
    if split_attention {
        kv.push_str("-split256-v1");
    }
    if pruned_routes {
        kv.push_str("-prune-k10-k8-e3-2-v1");
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub trait MiniBackend: Send {
    fn split_attention(&self) -> bool {
        false
    }
    fn pruned_routes(&self) -> bool {
        false
    }
    /// # Safety
    /// The cache is exclusive to one draft model. Clear it before dropping or
    /// replacing any matrix, norm or KV allocation. Norms must stay immutable.
    unsafe fn draft(&mut self, _batch: crate::dflash::MiniDraft<'_>) -> bool {
        false
    }
    /// Release the no-copy view before moving or replacing its mapping.
    fn unbind(&mut self);
    fn run(&mut self, burst: MiniBurst<'_>) -> Result<(), String>;
}

#[repr(align(128))]
struct LaneScore(AtomicU32);
impl std::ops::Deref for LaneScore {
    type Target = AtomicU32;
    fn deref(&self) -> &AtomicU32 {
        &self.0
    }
}

struct FitqOverlay {
    folder: std::sync::Arc<fitq::container_v2::Folder>,
    up: Vec<Option<(usize, String)>>,
}

#[expect(clippy::vec_box)]
pub struct Engine<'a> {
    fitq2: Option<FitqOverlay>,
    router_high: std::collections::HashMap<usize, std::sync::Arc<Vec<u16>>>,
    pld: bool,
    peaks: std::sync::Mutex<Option<(usize, [i32; 3])>>,
    governor: adaptive::Governor,
    union_core: usize,
    packed_routers: Vec<Option<kernels_sys::packed_router::PackedF32Router>>,
    drafting_quest: bool,
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub(crate) mini: Option<std::sync::Mutex<Box<dyn MiniBackend + 'a>>>,
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    ordered_routers: Vec<Option<kernels_sys::ordered::Router>>,
    #[cfg(all(
        test,
        target_os = "macos",
        target_arch = "aarch64",
        not(feature = "f32-reference")
    ))]
    pub(crate) test_metal: Option<AtomicUsize>,
    #[cfg(feature = "llm-vulkan")]
    vulkan: Option<Box<vulkan::Backend>>,
    #[cfg(all(feature = "llm-vulkan", target_os = "linux"))]
    ane_ffn: Option<Box<vulkan::AneFfn>>,
    #[cfg(feature = "hyperdrive")]
    gpu: crate::hyperdrive::Target,
    planes: std::sync::OnceLock<PlaneHead>,
    #[cfg(test)]
    plane_partitions: [AtomicUsize; 2],
    head_rows: Vec<Vec<u32>>,
    route_forest: bool,
    reject_witness: bool,
    head_live: AtomicU32,
    argmax_scopes: std::sync::Arc<AtomicUsize>,
    pub plan: &'a Plan,
    ws: &'a WeightStore,
    pub cfg: EngineConfig,
    pub n_ctx: usize,
    scratch: LaneScratch,
    shape: ScratchShape,
    fork_range: ForkRange,
    shared_prefix: bool,
    _kv_arena: Mapping,
    /// Dynamic work-stealing counter for MoeFused (reset by tid 0 before MoeRouter barrier).
    moe_next: AtomicUsize,
    moe_cluster_next: [cluster::ClusterQueue; 4],
    moe_placement: [std::sync::OnceLock<cluster::Placement>; 2],
    cluster_local: bool,
    cluster_steal: Option<bool>,
    split_wave2: Option<bool>,
    tiles: TileQueues,
    cpm5_expert: bool,
    planar: Option<crate::weights::expert_arena::Planar>,
    planar_active: bool,
    cpm_source: Option<std::path::PathBuf>,
    expert_arena: Option<crate::weights::expert_arena::ExpertArena>,
    #[cfg(test)]
    cpm5_dispatch: [AtomicUsize; 2],
    cpm5_norm: bool,
    /// L1-fused expert-parallel MoE decode (`OXE_MOE_FUSED=0` disables for A/B; default ON).
    moe_fused: bool,
    verify_panels: bool,
    conv_state: Raw<f32>,
    ssm_state: Raw<f32>,
    kcache: Raw<u16>,
    vcache: Raw<u16>,
    /// V^T cache: elements between consecutive rows (n_ctx + `OXE_KV_VPAD`) and per layer
    v_stride: usize,
    v_len: usize,
    /// KV element type (O-13). In int8 mode K is `kcache8` ([layer][kv head][n_ctx] Q8_0 rows,
    /// `k8_len` bytes per layer) instead of `kcache`, and V is `vcache8` (per position, same
    /// order, `v8_len` bytes per layer) instead of the V^T `vcache`; the replaced buffer is empty.
    kv: KvType,
    kcache8: Raw<u8>,
    vcache8: Raw<u8>,
    k8_len: usize,
    v8_len: usize,
    /// Monotonic KV-cache mutation generation (bumped on reset/read_state/read_kv_rows/compaction)
    /// so persistent Adreno split-Q8 KV staging invalidates stale prefixes cleanly.
    kv_gen: AtomicU64,
    /// attention layers with KV (the MTP layer included)
    n_att: usize,
    /// int8 reads through the fused kernels (`oxe_dot_q8_tile` / `oxe_pv_q8`; `OXE_KV8_FUSED=0`:
    /// the f16-scratch first version)
    kv8_fused: bool,
    /// kernel of the fused int8 V . p (`OXE_KV8_PV`; `Fast` and `Ref` are bit-identical)
    kv8_pv: kv8::PvMode,
    /// O-70 fused decode / verify attention (f16 KV only; `OXE_ATTN=fused`, default off): per
    /// (KV head, chunk) partial outputs and (max, sum) pairs, see [`fattn`]
    attn_fused: bool,
    attn_fused_ch: usize,
    /// fused cutoffs (padded n_kv): any run / single-lane runs (O70-KEEP, O70-POLICY)
    attn_fused_min_kv: usize,
    attn_fused_min_kv1: usize,
    /// PREFILL-LONG: prefill attention kernel choice (`OXE_PF_ATTN`) and the threads that take
    /// attention-core units in prefill (`OXE_PF_ATTN_THREADS`, 0 = all)
    pf_attn: pfattn::PfAttn,
    /// PREFILL-POLICY: what `auto` resolves to (`OXE_PF_ATTN_AUTO_MIN_KV` / `_KERNEL`)
    pf_auto: pfattn::AutoPolicy,
    /// APPEND-PREFILL: fa2x kernel parameters (`OXE_PF_FA2X_FOLD` / `OXE_PF_FA2X_CH`)
    pf_xparams: pfattn::XParams,
    /// v0.1.4 PFG: pfg kernel parameters (`OXE_PF_PFG_FOLD` / `_CH` / `_TB` / `_MK`)
    pf_gparams: pfattn::GParams,
    /// v0.1.4 PFG: prefill attention units per kernel (tiled, fa2, fa2x, pfg), always counted
    /// (bench metadata: a requested arm can never be mislabelled); one cache line per thread slot
    pf_kunits: Vec<sched::Padded<[std::sync::atomic::AtomicU64; 4]>>,
    pf_attn_threads: usize,
    /// test hook: int8 decode attention through the straightforward f32 reference
    #[cfg(any(test, feature = "f32-reference"))]
    attn_ref: Option<AttnRef>,
    /// bench / tests: after each tiled or fused attention core, compare this thread's gated
    /// outputs with the f32-attention reference over the same q / stored KV (sum of squared
    /// errors, sum of squared reference values; `oxe fused-ref`'s attention-level check)
    #[cfg(any(test, feature = "f32-reference"))]
    attn_check: Option<Mutex<(f64, f64)>>,
    /// tests: scale the fused attention output by (1 + this) (a deliberately degraded fused path)
    #[cfg(test)]
    fused_degrade: f32,
    #[cfg(test)]
    overlap_verify_kv8: bool,
    /// O-117 quality runner (bench / tests, `oxe fused-ref --candidate prefill-*`): batched
    /// prefill attention through the f32-attention reference over the same q and stored f16 KV
    #[cfg(any(test, feature = "f32-reference"))]
    pf_ref: bool,
    /// O-117: after each batched prefill attention core, compare the gated outputs of these
    /// absolute positions with the f32-attention reference on the same inputs
    #[cfg(any(test, feature = "f32-reference"))]
    pf_check: Option<prefill::PfCheck>,
    /// O-117: batched-prefill evidence counters (passes, rows, attention units per kernel)
    #[cfg(any(test, feature = "f32-reference"))]
    pf_ctr: prefill::PfCounters,
    /// tests: scale the fa2 / fa2x prefill unit outputs by (1 + this) (a degraded candidate)
    #[cfg(test)]
    pf_degrade: f32,
    /// OXE_ATTN_STATS=1: count 32-position probability blocks of the tiled decode attention
    /// (total, all exactly zero, all below 2^-10): skippable V^T . p work at long context
    att_stats: Option<[AtomicU64; 3]>,
    #[cfg(test)]
    delta_hits: AtomicUsize,
    #[cfg(any(test, feature = "testkit"))]
    cohort_hits: AtomicUsize,
    exact_delta: bool,
    cohort: cohort::Mode,
    /// false: the per-head M1 attention path (`OXE_ATTN=legacy`; always used when tracing)
    attn_tiled: bool,
    /// Optional explicit override for DualPipe (`OXE_DUAL_MICROBATCH`) used by tests.
    #[cfg(feature = "npu-prefill")]
    dual_microbatch: Option<bool>,
    #[cfg(feature = "npu-prefill")]
    hetero_prefill: bool,
    /// DEC-PB: step [3] kernel of the tiled f16 decode / verify attention (bit-identical)
    attn_out: AttnOut,
    /// T=1 `AttnCore + AttnOut` fusion (`OXE_ATTN_OUT_FUSED=1|0`, default ON): merges attention
    /// partials into thread-local L1 `o_local` and immediately runs row-split `o_proj`, saving
    /// 1 barrier per attention layer and eliminating `self.scratch.o` DRAM round-trips (100% bit-exact).
    attn_out_fused: bool,
    f16_local: bool,
    /// OD-2: decode / verify delta-net recurrence through the fused 4-row step
    /// (`oxe_gated_delta_net_step_f32_x4`, prefill bit 64); bitwise equal. Default on; `OXE_DEC_FUSED_DN=0` = off.
    dec_fused_dn: bool,
    /// OD-6b: verify runs of 2+ lanes use the lane GEMVs (`kernels_sys::gemv_lanes_raw`: weight rows
    /// read and unpacked once for 2-4 lanes); bitwise equal to the GEMV per lane. Bits: [`VL_MV`]
    /// dense / router / shared / expert rows, [`VL_HEAD`] the output head, [`VL_Q6K_ONE`] one-lane
    /// Q6_K GEMVs (plain steps too), [`VL_DN_FROM`] delta-net step without the state copy. `OXE_VL=<mask>`, default 0.
    dec_vl: u32,
    /// decode / verify runs use the tiled attention only when the run's padded n_kv is at least
    /// this (`OXE_ATTN_TILED_MIN_KV`, default 4096); prefill always uses it. Both are exact.
    attn_min_kv: usize,
    /// [thread][lane]
    threads: Vec<Box<UnsafeCell<Vec<ThreadState>>>>,
    /// Optional wider phase schedule (`(verify_nthreads, phases)`) for unclamped `T >= 4`
    /// speculative verify on the larger `prefill_pool` (e.g. 12c Yoga / 8c Mini vs 8c / 6c decode).
    verify_phases: Option<(usize, Vec<Phase>)>,
    /// Thread count of the most recent `run_job` (`gather_argmax_top2` scans `0..last_run_nthreads`).
    last_run_nthreads: AtomicUsize,
    rec_index: Vec<usize>,
    att_index: Vec<usize>,
    pos: AtomicUsize,
    /// KV high-water mark: no position >= hw has been written since the last reset
    hw: AtomicUsize,
    pub trace: Option<Trace>,
    lanes: usize,
    max_batch_rows: usize,
    n_slots: usize,
    cur_slot: AtomicUsize,
    /// last verify run: (pos0, slot of lane 0, lanes, lanes committed so far or 0)
    pend: [AtomicUsize; 4],
    /// parent indices of the last `verify_tree` run (for `commit_tree` validation)
    pend_parents: [AtomicI32; MAX_LANES],
    /// Exact first layer where Mid-Verify Lane Drop shrank `active_lanes` in the last `verify*`
    /// (`plan.desc.n_layer` if no mid-verify drop occurred, including Two-Wave `Head`-only skips).
    last_verify_drop_layer: AtomicUsize,
    /// v0.5.10 per-request near-lossless fast-mode configuration (all zero/false in strict default).
    relax_delta: f32,
    /// v0.5.11 Gap12 adaptive lock threshold (`0.0` = disabled / flat `relax_delta`).
    gap_lock: f32,
    /// Sorted list of strict token IDs (EOG/EOS, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`,
    /// `</tool_call>`) for which Lever A relaxed acceptance always enforces `delta = 0.0`.
    strict_tokens: Vec<u32>,
    /// v0.5.11 packed 2-bit per-token lock tiers (4 tokens/byte = 64 KiB for 256K vocab):
    /// `0=open`, `1=soft (0.5x)`, `2=tight (0.35x)`, `3=hard (0.0)`.
    token_lock_tiers: Vec<u8>,
    /// Lever B dynamic MoE pruning threshold (`0.0` = disabled / strict).
    moe_prune_tau: f32,
    /// Lever B hard floor on surviving experts per token (`0` = model default: 10 for k>=16, 3*k/4 else).
    moe_min_k: usize,
    /// v0.5.11 layer-adaptive MoE edge layers (`0..moe_edge_first` and `n_layer - moe_edge_last..`)
    /// kept at full `k`.
    moe_edge_first: usize,
    moe_edge_last: usize,
    mini_metal_k: u8,
    /// v0.5.11 target active experts on middle MoE layers (`0` = disabled; `8` `:fast`, `6` `:turbo`).
    moe_k_mid: usize,
    moe_union_budget: usize,
    moe_budget_lane_floor: usize,
    cpm_store: Option<oxq2h_cpm5::Store>,
    cpm_decode: bool,
    cpm_panel: bool,
    tq4: Option<cpm_tq4::Cache>,
    tq4_stale: std::sync::atomic::AtomicBool,
    tq4_tainted: std::sync::atomic::AtomicBool,
    turbo_decode: bool,
    pruned_copy_exact: bool,
    relaxed_copy_verify: bool,
    tq_requested: bool,
    /// v0.5.11 batch-aware singleton (`freq[e] == 1`) tail pruning threshold (`0.055` `:fast`, `0.075` `:turbo`).
    moe_tau_solo: f32,
    /// v0.5.11 hard floor for middle-layer singleton tail pruning (`6`).
    moe_k_floor: usize,
    /// Lever C per-request Hexagon HMX dense verify toggle (`false` = strict CPU unless `OXE_NPU_VERIFY=1`).
    npu_verify_req: bool,
    #[cfg(feature = "npu-prefill")]
    pub(crate) batch_npu: bool,
    // Published before the team starts so every residual producer and
    // consumer agrees on whether the run needs float rows.
    #[cfg(feature = "npu-prefill")]
    verifying_on_npu: std::sync::atomic::AtomicBool,
    // Separate from `verifying_on_npu` so resident copy-verify MoE offload
    // disables fused `cpm5_post` (keeping float `x1 = xin + proj`) without
    // forcing dense QKV/AttnOut/DenseFFN/Head onto slow dense HMX verify.
    #[cfg(feature = "npu-prefill")]
    verifying_copy_moe: std::sync::atomic::AtomicBool,
    #[cfg(all(test, feature = "npu-prefill"))]
    batch_probe_quarter_tile: bool,
    /// v0.5.11 Nanbeige cascaded split-loop verify toggle (`false` = strict full 2-loop).
    fast_loop1_cascade: bool,
    /// v0.5.17 100% bit-exact Two-Wave Split-Loop strict verify mode (`OXE_NANBEIGE_SPLIT_VERIFY`).
    nanbeige_split_verify: NanbeigeSplitVerifyMode,
    /// v0.5.11 Loop-1 dead-suffix pruning margin (`1.5` default).
    loop1_prune_delta: f32,
    /// v0.5.11 Loop-1 gap12 threshold to skip Loop-2 LM head (`2.2` default; `0.0` disables).
    loop1_skip_head_gap: f32,
    /// v0.5.11 zero-RAM `fattn.rs` sparse attention max mid-chunks (`0` = strict all chunks; `2` `:fast`; `1` `:turbo`).
    fast_max_mid_chunks: usize,
    /// v0.5.11 zero-RAM draft hot-vocab prefix slice cap (`0` = full static slice).
    fast_vocab_cap: usize,
    /// v0.5.15 Rank #6 DuoAttention per-(layer, kv_head) Retrieval vs Streaming head mask
    /// (opt-in via `OXE_DUO_ATTN` or [`Engine::set_duo_mask`]; strictly ignored in `:strict`).
    duo_mask: Option<long_ctx::DuoAttentionMask>,
    /// Lazy page bounds for sparse fast KV8 attention or opt-in F16 self-drafts.
    quest_index: RwLock<Option<long_ctx::QuestEngineIndex>>,
    quest_sync_count: AtomicUsize,
    quest_synced_pos: AtomicUsize,
    quest_dirty_from: AtomicUsize,
    /// Lever A L1-captured candidate logits `logits[parent(ln)][toks[ln]]` (bit-packed f32, 64 B).
    cand_val: [LaneScore; MAX_LANES],
    mtp: Option<MtpRt<'a>>,
    #[cfg(feature = "npu-device")]
    cpm5_draft: Option<cpm5_vdraft::Draft>,
    calibration: Option<std::sync::Mutex<Vec<hydra::LayerCost>>>,
    moments: Option<std::sync::Mutex<Vec<oxq2h_cpm5::Moments>>>,
    hidden_tap: HiddenTap,
    conv_len_all: usize,
    ssm_len_all: usize,
    /// batched-prefill scratch, allocated on the first [`Engine::prefill`]
    /// prefill scratch: slot 0 for the decode team's thread count, slot 1 for any other team (the
    /// larger prefill team), so small turns on the decode team do not rebuild the big scratch
    pf: [Mutex<Option<Box<prefill::Pf>>>; 2],
    #[cfg(feature = "npu-prefill")]
    npu_prefill: Option<crate::npu_prefill::Prefill>,
    #[cfg(feature = "npu-prefill")]
    w4a8_coverage: std::sync::Arc<[std::sync::atomic::AtomicBool]>,
    #[cfg(feature = "f32-reference")]
    f32_reference: Option<crate::f32_reference::Reference>,
}

// SAFETY: see the module-level ownership invariants; ThreadState cells are per-thread.
unsafe impl Sync for Engine<'_> {}

impl Drop for Engine<'_> {
    fn drop(&mut self) {
        evict_mapping(&self._kv_arena);
    }
}

impl Drop for LaneScratch {
    fn drop(&mut self) {
        evict_mapping(&self._state);
    }
}

fn evict_mapping(m: &Mapping) {
    let base = m.base() as usize;
    let end = base.saturating_add(m.len());
    // SAFETY: Mappings are dropped between runs; evict any cached Vulkan host imports
    // and persistent split-Q8 KV entries pointing into our mappings before they unmap.
    unsafe {
        crate::vk_attn::evict_host_range(base, end);
    }
}

fn index_of(d: &ModelDesc, kind: LayerKind) -> Vec<usize> {
    let mut c = 0;
    d.layers
        .iter()
        .map(|k| {
            if *k == kind {
                c += 1;
                c - 1
            } else {
                usize::MAX
            }
        })
        .collect()
}

/// Recurrent state + position at one point of the sequence (see [`Engine::save_recurrent`]).
#[derive(Clone)]
pub struct RecurrentSnapshot {
    pub pos: usize,
    conv: Vec<f32>,
    ssm: Vec<f32>,
}

impl RecurrentSnapshot {
    pub fn bytes(&self) -> usize {
        4 * (self.conv.len() + self.ssm.len())
    }

    /// CACHE-PERFECT P2 snapshot file: u64 pos, u64 conv len, u64 ssm len, conv f32, ssm f32 (LE).
    pub fn write_to(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        for x in [self.pos, self.conv.len(), self.ssm.len()] {
            w.write_all(&(x as u64).to_le_bytes())?;
        }
        for v in [&self.conv, &self.ssm] {
            // SAFETY: f32 slice viewed as bytes (little-endian target).
            w.write_all(unsafe {
                std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4)
            })?;
        }
        Ok(())
    }

    /// Read [`RecurrentSnapshot::write_to`]; the lengths must be this engine's (`want`: conv, ssm).
    pub fn read_from(
        r: &mut dyn std::io::Read,
        want: (usize, usize),
    ) -> std::io::Result<RecurrentSnapshot> {
        let mut u = [0u8; 8];
        let mut get = |r: &mut dyn std::io::Read| -> std::io::Result<usize> {
            r.read_exact(&mut u)?;
            Ok(u64::from_le_bytes(u) as usize)
        };
        let (pos, nc, ns) = (get(r)?, get(r)?, get(r)?);
        if (nc, ns) != want {
            return Err(std::io::Error::other(
                "snapshot of another recurrent layout",
            ));
        }
        let mut conv = vec![0f32; nc];
        let mut ssm = vec![0f32; ns];
        for v in [&mut conv, &mut ssm] {
            // SAFETY: f32 slice viewed as bytes.
            r.read_exact(unsafe {
                std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4)
            })?;
        }
        Ok(RecurrentSnapshot { pos, conv, ssm })
    }
}

/// Sequence state in llama.cpp's `llama_state_seq_get_data` element order, positions [0, n_pos):
/// per attention layer K as [pos][n_embd_k_gqa] and V^T as [n_embd_v_gqa][pos] (f16 bits);
/// per delta-net layer the conv state [channel][d_conv-1] and S [head][S_v*S_v] (f32).
pub struct StateDump {
    pub n_pos: usize,
    pub k: Vec<Vec<u16>>,
    pub v: Vec<Vec<u16>>,
    pub conv: Vec<Vec<f32>>,
    pub ssm: Vec<Vec<f32>>,
}

/// llama_kv_cache::get_n_kv: min(size, max(256, PAD(used_max_p1, 256))).
/// `OXE_KV_VPAD`: extra elements between V^T cache rows (default `KV_VPAD_DEFAULT`); read when an
/// engine is created. [`set_kv_vpad`] overrides the environment (tests, CLI).
/// Default V^T row pad: one cache line (32 f16), so the rows of a tile and the 512 rows a token's
/// V write touches fall in different L1 sets at a power-of-two n_ctx. `OXE_KV_VPAD=0` = stride n_ctx.
pub const KV_VPAD_DEFAULT: usize = 32;
static KV_VPAD: AtomicUsize = AtomicUsize::new(usize::MAX);
/// Decode attention scratch off the power-of-two n_ctx stride: ON by default since MoE candidate 2
/// (batch 1 G1: 26.38 -> 25.43 ms/token at 8K, token-identical); `OXE_DEC_ATTN_PAD=0` turns it off.
pub fn dec_attn_pad_default() -> bool {
    std::env::var("OXE_DEC_ATTN_PAD")
        .map(|v| v.trim() != "0")
        .unwrap_or(true)
}
/// Fused 4-row delta-net step in decode / verify: ON by default since MoE candidate 2 (bitwise
/// equal; with the pad 25.07 ms/token at 8K); `OXE_DEC_FUSED_DN=0` turns it off.
pub fn dec_fused_dn_default() -> bool {
    std::env::var("OXE_DEC_FUSED_DN")
        .map(|v| v.trim() != "0")
        .unwrap_or(true)
}
/// L1-fused expert-parallel MoE decode (`OXE_MOE_FUSED=0` disables; default ON). Bit-identical.
pub fn moe_fused_default() -> bool {
    std::env::var("OXE_MOE_FUSED")
        .map(|v| v.trim() != "0")
        .unwrap_or(true)
}
/// One line with the switches in effect for engines built now, and every OXE_* variable of the
/// environment (W4-5: goes into every result row and the server's start-up log).
pub fn effective_switches() -> String {
    let (t1, t2) = pf_group_thresholds();
    let group = match pf_group() {
        0 => format!(
            "auto(t1={t1},t2={})",
            if t2 == 0 {
                "off".to_string()
            } else {
                t2.to_string()
            }
        ),
        g => g.to_string(),
    };
    let mut env: Vec<String> = std::env::vars()
        .filter(|(k, _)| k.starts_with("OXE_") && k != "OXE_MODEL_SHA256")
        .map(|(k, v)| format!("{k}={v}"))
        .collect();
    env.sort();
    format!(
        "pf_tiles={} pf_group={group} pf_group_unaligned={} dec_attn_pad={} dec_fused_dn={} moe_fused={} dec_vl={} kv_vpad={} kv_v_thp={} env=[{}]",
        pf_tiles(),
        pf_group_unaligned() as u8,
        dec_attn_pad_default() as u8,
        dec_fused_dn_default() as u8,
        moe_fused_default() as u8,
        dec_vl_default(),
        kv_vpad(),
        kv_v_thp() as u8,
        env.join(" ")
    )
}
/// LC-8: `OXE_KV_V_THP=0` = the V^T region of the state arena is advised MADV_NOHUGEPAGE (the rest
/// of the arena stays MADV_HUGEPAGE). With THP, a V^T row (n_ctx * 2 bytes: 256 KiB at 128K) spans
/// many 2 MiB pages and the first positions of every row touch them all, so V^T is resident at
/// the CAP, not at the context in use. Default unchanged (THP on); read when an engine is created;
/// [`set_kv_v_thp`] overrides the environment. Advice only: no layout, result or state change.
static KV_V_THP: AtomicUsize = AtomicUsize::new(usize::MAX);
pub fn set_kv_v_thp(on: bool) {
    KV_V_THP.store(on as usize, Relaxed);
}
pub fn kv_v_thp() -> bool {
    match KV_V_THP.load(Relaxed) {
        usize::MAX => std::env::var("OXE_KV_V_THP")
            .map(|v| v.trim() != "0")
            .unwrap_or(true),
        v => v != 0,
    }
}

/// Require small pages for the whole pages inside [off, off + len) of `m` (LC-8).
#[cfg(target_os = "linux")]
fn advise_no_thp(m: &Mapping, off: usize, len: usize) -> bool {
    // SAFETY: sysconf has no preconditions.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as usize;
    let a = (m.base() as usize + off).div_ceil(page) * page;
    let b = (m.base() as usize + off + len) / page * page;
    if b <= a {
        return false;
    }
    // SAFETY: advisory on whole pages inside our own mapping.
    if unsafe { libc::madvise(a as *mut libc::c_void, b - a, libc::MADV_NOHUGEPAGE) == 0 } {
        return true;
    }
    // With THP compiled out Linux rejects the advice with EINVAL, but anonymous
    // mappings already have the required page policy. Only accept explicit proof
    // from the running kernel. Missing sysfs files or runtime settings can change.
    static NO_THP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    std::io::Error::last_os_error().raw_os_error() == Some(libc::EINVAL)
        && *NO_THP.get_or_init(|| {
            use std::io::Read;
            let Ok(file) = std::fs::File::open("/proc/config.gz") else {
                return false;
            };
            let mut config = String::new();
            flate2::read::GzDecoder::new(file)
                .take(4 << 20)
                .read_to_string(&mut config)
                .is_ok_and(|n| n < 4 << 20)
                && config
                    .lines()
                    .any(|line| line == "# CONFIG_TRANSPARENT_HUGEPAGE is not set")
        })
}

#[cfg(target_os = "macos")]
fn advise_no_thp(_: &Mapping, _: usize, _: usize) -> bool {
    false
}
pub fn set_kv_vpad(n: usize) {
    KV_VPAD.store(n.min(4096), Relaxed);
}
pub fn kv_vpad() -> usize {
    let v = KV_VPAD.load(Relaxed);
    if v != usize::MAX {
        return v;
    }
    let n = std::env::var("OXE_KV_VPAD")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(KV_VPAD_DEFAULT)
        .min(4096);
    KV_VPAD.store(n, Relaxed);
    n
}

fn env_usize(key: &str) -> Option<usize> {
    std::env::var(key).ok().and_then(|v| v.trim().parse().ok())
}

// Fused selection is monotone in both position and width. Only scan
// back near a cutoff or when the one-lane cutoff is higher.
fn fused_stable_width(pos: usize, mut n: usize, fused_at: impl Fn(usize, usize) -> bool) -> usize {
    if n > 1 && !fused_at(pos, 1) {
        while n > 1 && fused_at(pos + n - 1, n) {
            n -= 1;
        }
    }
    n
}

pub fn padded_n_kv(pos: usize, n_ctx: usize) -> usize {
    n_ctx.min(256usize.max((pos + 1).div_ceil(256) * 256))
}

/// LONG-CTX: the context capacity (positions) an engine allocates for a requested `n_ctx`.
/// At least 1 position; at most the model's trained context (GGUF `context_length`,
/// `n_ctx_train`; oxe has no rope scaling / YaRN, so positions beyond it are out of
/// distribution); rounded up to a multiple of 256 (attention tiles, int8 V chunks; the rounding
/// may pad a few positions past `n_ctx_train`, which the caller never fills beyond `n_ctx`).
/// Every context-sized buffer (K / V caches, decode scores, prefill scratch, int8 partials) is
/// sized from the returned value, so this is the one bound on context length in the engine.
pub fn validate_n_ctx(n_ctx: usize, n_ctx_train: usize) -> Result<usize, String> {
    if n_ctx == 0 {
        return Err("n_ctx 0: the context needs at least one position".into());
    }
    if n_ctx_train > 0 && n_ctx > n_ctx_train {
        return Err(format!(
            "n_ctx {n_ctx} exceeds the model's trained context {n_ctx_train} (GGUF context_length; oxe has no rope scaling)"
        ));
    }
    // the C kernels take positions and per-layer row offsets as i32 (n_kv, rows): stay far below
    if n_ctx > MAX_N_CTX {
        return Err(format!("n_ctx {n_ctx} > the engine limit {MAX_N_CTX}"));
    }
    Ok(n_ctx.div_ceil(256) * 256)
}

/// Hard engine bound on n_ctx (the i32 position / n_kv arguments of the kernels; 4x the 256K
/// trained context of Qwen3.6 / Ornith).
pub const MAX_N_CTX: usize = 1 << 20;

/// Recurrent slots and attention lanes of an engine with `verify_lanes` verify lanes (`mtp`: an MTP
/// block is loaded; MTP engines get every lane for catch-up runs). The one rule shared by
/// [`Engine::with_options`] and the admission report (`crate::admission`).
pub fn lane_shape(mtp: bool, verify_lanes: usize) -> (usize, usize) {
    let n_slots = verify_lanes.max(1);
    let lanes = if mtp {
        MAX_LANES.max(n_slots + 1)
    } else {
        n_slots
    };
    (n_slots, lanes)
}

/// LONG-CTX memory of one engine at a context capacity, in bytes (see [`ctx_mem`]). `kv` and
/// `recurrent` are the persistent sequence state; the scratch parts grow with the context in
/// use (anonymous zero pages: only the positions a run touched become resident).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CtxMem {
    /// rounded context capacity (positions)
    pub n_ctx: usize,
    /// K + V caches of every attention layer (MTP layer included), V^T row pad included
    pub kv: usize,
    /// KV bytes per position (without the fixed V^T pad)
    pub kv_per_pos: usize,
    /// recurrent (conv + delta-net) state of all slots: fixed, independent of the context
    pub recurrent: usize,
    /// decode / verify attention scratch in the state arena (scores, f16 probabilities, int8 V partials)
    pub decode_scratch: usize,
    /// per decode thread: score / mask / weight / probability rows
    pub decode_per_thread: usize,
    /// per prefill thread: tiled-attention score and probability tiles + rows (allocated at the
    /// first batched prefill)
    pub prefill_per_thread: usize,
}

impl CtxMem {
    /// Everything context-dependent for `dec` decode threads and `pf` prefill threads (the
    /// prefill scratch of the decode team is counted too when `pf` differs: the engine keeps both).
    pub fn total(&self, dec: usize, pf: usize) -> usize {
        let pf_all = if pf == dec { pf } else { pf + dec };
        self.kv
            + self.recurrent
            + self.decode_scratch
            + dec * self.decode_per_thread
            + pf_all * self.prefill_per_thread
    }
}

/// LONG-CTX: the bytes an engine allocates for context `n_ctx` (validated / rounded as
/// [`validate_n_ctx`] does, without the trained-context bound), KV type `kv`, `n_att` attention
/// layers with KV (the MTP layer included when on), `lanes` attention lanes (MTP engines:
/// `MAX_LANES.max(verify_lanes + 1)`), `n_slots` recurrent slots (verify lanes, at least 1).
/// Mirrors the allocation in [`Engine::with_options`] and `Pf::new`; the tests hold the two equal.
pub fn ctx_mem(
    d: &ModelDesc,
    n_ctx: usize,
    kv: KvType,
    n_att: usize,
    lanes: usize,
    n_slots: usize,
) -> CtxMem {
    ctx_mem_with_auto(
        d,
        n_ctx,
        kv,
        n_att,
        lanes,
        n_slots,
        pfattn::PfAttn::from_env(),
        pfattn::AutoPolicy::from_env(),
    )
}

/// [`ctx_mem`] for an explicit prefill attention mode (PREFILL-LONG: with fa2 active at this
/// n_ctx and f16 KV, the prefill scratch per thread is O(chunk) beyond `pfattn::PFA_MIN_KV`).
pub fn ctx_mem_with(
    d: &ModelDesc,
    n_ctx: usize,
    kv: KvType,
    n_att: usize,
    lanes: usize,
    n_slots: usize,
    pf_attn: pfattn::PfAttn,
) -> CtxMem {
    ctx_mem_with_auto(
        d,
        n_ctx,
        kv,
        n_att,
        lanes,
        n_slots,
        pf_attn,
        pfattn::AutoPolicy::from_env(),
    )
}

/// [`ctx_mem_with`] for an explicit `auto` policy (PREFILL-POLICY: the tiled part of the prefill
/// scratch is sized for the resolved cutoff).
#[allow(clippy::too_many_arguments)]
pub fn ctx_mem_with_auto(
    d: &ModelDesc,
    n_ctx: usize,
    kv: KvType,
    n_att: usize,
    lanes: usize,
    n_slots: usize,
    pf_attn: pfattn::PfAttn,
    auto: pfattn::AutoPolicy,
) -> CtxMem {
    let n_ctx = n_ctx.max(1).div_ceil(256) * 256;
    let hd = d.head_dim;
    let rb = kv8::row_bytes(hd);
    let k_pos = if kv.k8() { rb } else { 2 * hd };
    let v_pos = if kv.packed_v() {
        kv.packed_v_bytes(hd)
    } else {
        2 * hd
    };
    let kv_per_pos = n_att * d.n_head_kv * (k_pos + v_pos);
    let v_pad = if kv.packed_v() {
        0
    } else {
        n_att * d.n_head_kv * hd * kv_vpad() * 2
    };
    let conv = d.ssm_conv_kernel.saturating_sub(1) * d.ssm_conv_channels();
    let ssm = d.ssm_n_vheads * d.ssm_head_v_dim() * d.ssm_head_v_dim();
    let group = d.n_head / d.n_head_kv;
    let acs = if dec_attn_pad_default() {
        n_ctx + DEC_ATT_PAD
    } else {
        n_ctx
    };
    let vpart = if kv.v8() {
        d.n_head_kv * (n_ctx / kv8::PV_CHUNK) * lanes * group * hd * 4
    } else {
        0
    };
    let att_tt = prefill::att_tt_want(d, pf_tiles());
    CtxMem {
        n_ctx,
        kv: n_ctx * kv_per_pos + v_pad,
        kv_per_pos,
        recurrent: n_slots.max(1) * d.n_recurrent() * (conv + ssm) * 4,
        decode_scratch: lanes * d.n_head * acs * (4 + 2) + vpart,
        decode_per_thread: n_ctx * (4 + 4 + 4 + 2),
        prefill_per_thread: prefill::pf_ctx_bytes(
            d,
            n_ctx,
            att_tt,
            if kv.any8() {
                pfattn::PfPath::TILED
            } else {
                pfattn::resolve_for_desc(d, n_ctx, pf_attn, auto)
            },
        ),
    }
}

/// `OXE_VL` bit: lane GEMVs for the dense, router, shared-expert and routed-expert rows of a verify run.
pub const VL_MV: u32 = 1;
/// `OXE_VL` bit: lane GEMVs for the output head of a verify run.
pub const VL_HEAD: u32 = 2;
/// `OXE_VL` bit: every ONE-lane Q6_K and Q4_K GEMV (plain steps too: the output head, shared experts,
/// and routed experts) through the dedicated 1-lane kernels (`oxe_vl_q6k_1lane` / `oxe_vl_q4k_1lane`).
/// Bitwise equal to the reference GEMVs.
pub const VL_Q6K_ONE: u32 = 4;
/// `OXE_VL` bit: a verify lane's delta-net step reads the previous lane's state slot directly
/// (`oxe_gated_delta_net_step_f32*_from`) instead of copying the state into its slot first. Bitwise equal.
pub const VL_DN_FROM: u32 = 8;
/// Default `OXE_VL` mask when unset: fast 1-lane Q6_K/Q4_K + multi-lane verify GEMVs & head.
/// `OXE_VL=0` turns all of them off for A/B comparison.
pub const VL_DEFAULT: u32 = VL_MV | VL_HEAD | VL_Q6K_ONE;

pub fn dec_vl_default() -> u32 {
    std::env::var("OXE_VL")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(VL_DEFAULT)
}

/// Rows per lane-interleaved GEMV chunk: about 24 KiB of weights (stays in L1 across lanes).
#[inline]
fn lane_chunk(w: &WeightRef) -> usize {
    let rb = (w.bytes / w.n_expert / w.rows.max(1)).max(1);
    ((24 * 1024 / rb) / 8 * 8).max(8)
}

/// Rows per L2-resident verify-lane chunk when `n > VL_MAX_LANES` (`T = 9..16`):
/// keeps weights `<= 256 KiB` per core so pass 2 (`l0 = 8..16`) hits 100% L2 cache instead of
/// evicting and re-reading DRAM, while amortizing `oxe_vl` activation hoisting across row groups.
#[inline]
fn vl_l2_chunk(w: &WeightRef) -> usize {
    let nr = if w.is_f32() { 1 } else { w.qtype().nr() };
    let rb = (w.bytes / w.n_expert / w.rows.max(1)).max(1);
    ((256 * 1024 / rb) / nr * nr).max(nr)
}

/// Dense projections amortize a short submission sooner than MiniCPM5's
/// expert buckets. Keep scheduling and the actual KV handoff in sync.
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
pub fn metal_prompt_rows(arch: &str, rows: usize) -> bool {
    match arch {
        "nanbeige" => (32..=4096).contains(&rows),
        "minicpm5_moe" => (128..=if cfg!(feature = "mini-long-prefill") {
            8192
        } else {
            4096
        })
            .contains(&rows),
        _ => false,
    }
}

#[test]
fn metal_cold_prompt_bounds() {
    for (arch, min) in [("nanbeige", 32), ("minicpm5_moe", 128)] {
        assert!(!metal_prompt_rows(arch, min - 1));
        assert!(metal_prompt_rows(arch, min));
        assert!(metal_prompt_rows(arch, 4096));
        assert_eq!(
            metal_prompt_rows(arch, 4097),
            arch == "minicpm5_moe" && cfg!(feature = "mini-long-prefill")
        );
        assert!(!metal_prompt_rows(arch, 8193));
    }
    assert!(!metal_prompt_rows("other", 256));
}

fn cpm_sidecar(path: &std::path::Path, extension: &str) -> Option<std::path::PathBuf> {
    let mut appended = path.as_os_str().to_owned();
    appended.push(".");
    appended.push(extension);
    [path.with_extension(extension), appended.into()]
        .into_iter()
        .find(|p| p.symlink_metadata().is_ok_and(|m| m.is_file()))
}
#[test]
fn cpm_sidecars_are_model_specific() {
    let dir = std::env::temp_dir().join(format!("oxe-sidecars-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join("target.gguf");
    let side = dir.join("target.gguf.oxq2h");
    std::fs::write(&side, []).unwrap();
    assert_eq!(cpm_sidecar(&path, "oxq2h"), Some(side));
    assert_eq!(cpm_sidecar(&path, "oxq3p"), None);
    std::fs::remove_dir_all(dir).unwrap();
}

impl<'a> Engine<'a> {
    /// Register the source GGUF when constructing from a standalone plan.
    /// Expert stores retain their normal fast-mode and model hash checks.
    pub fn discover_cpm5_sidecars(&mut self, path: &std::path::Path) {
        if !self.cpm_shape() {
            return;
        }
        self.cpm_source = Some(path.to_owned());
        #[cfg(feature = "npu-device")]
        if self.is_fast_mode()
            && self.cpm5_draft.is_none()
            && std::env::var_os("OXE_CPM5_VTCM_DRAFT").is_none()
        {
            if let Some(pack) = cpm_sidecar(path, "oxvd01") {
                // An optional sibling still has to pass the current OXVD02 parser.
                if let Err(e) = self.enable_cpm5_draft(&pack) {
                    eprintln!("MiniCPM5 draft disabled: {e}");
                }
            }
        }
    }
    fn cpm_sibling(&self, ext: &str) -> Option<std::ffi::OsString> {
        cpm_sidecar(self.cpm_source.as_deref()?, ext).map(Into::into)
    }
    /// Experimental opt-in. The caller independently verifies `source_sha` for
    /// `g.path`; it must match this engine's loaded CPU model. Exclusive access
    /// prevents changing the work-unit registry while a team is running.
    #[cfg(feature = "npu-prefill")]
    pub fn enable_npu_prefill(
        &mut self,
        g: &gguf::Gguf,
        source_sha: &str,
        backend: Box<dyn oxn::Backend>,
        cfg: crate::npu_prefill::Config,
        pack_cpus: &[usize],
    ) -> Result<crate::npu_prefill::Stats, String> {
        #[cfg(feature = "f32-reference")]
        if self.f32_reference.is_some() {
            return Err("f32 reference cannot offload to NPU".into());
        }
        if self.expert_arena.is_some() {
            return Err("NPU prefill is incompatible with alternate CPU expert layouts".into());
        }
        if self.npu_prefill.is_some() {
            return Err("npu prefill: already prepared".into());
        }
        let mut cfg = cfg;
        cfg.attn_kv_q8 = self.kv == KvType::KV8;
        let p = crate::npu_prefill::Prefill::prepare(
            self.plan, self.ws, g, source_sha, backend, cfg, pack_cpus,
        )?;
        let stats = p.stats();
        self.npu_prefill = Some(p);
        self.discover_cpm5_sidecars(&g.path);
        Ok(stats)
    }

    /// Original-weight f32 proof engine, never a production precision setting.
    /// Only fresh sequential reset/prefill/step is supported; state files and MTP
    /// are rejected because the f32 shadow KV has no production serialization.
    #[cfg(feature = "f32-reference")]
    pub fn enable_f32_reference(&mut self, g: gguf::Gguf, source_sha: &str) -> Result<(), String> {
        if self.f32_reference.is_some()
            || self.expert_arena.is_some()
            || self.planar.is_some()
            || self.pos.load(Relaxed) != 0
            || self.mtp.is_some()
            || self.kv.any8()
            || self.pf.iter().any(|p| p.lock().unwrap().is_some())
        {
            return Err("f32 reference needs a fresh f16-KV, non-MTP engine".into());
        }
        #[cfg(feature = "npu-prefill")]
        if self.npu_prefill.is_some() {
            return Err("f32 reference cannot own an NPU context".into());
        }
        self.f32_reference = Some(crate::f32_reference::Reference::new(
            g, source_sha, self.plan, self.ws, self.n_ctx,
        )?);
        Ok(())
    }

    #[cfg(feature = "npu-prefill")]
    pub fn w4a8_coverage(&self) -> std::sync::Arc<[std::sync::atomic::AtomicBool]> {
        self.w4a8_coverage.clone()
    }

    #[cfg(feature = "npu-prefill")]
    pub fn npu_prefill_stats(&self) -> Option<crate::npu_prefill::Stats> {
        self.npu_prefill.as_ref().map(|p| p.stats())
    }

    /// Exclusive owner-only quiescence. This joins with every borrow of Engine;
    /// no job or checkpoint may be in flight. On a prior fault, the controller
    /// must keep its NPU fault latch and perform the device-clean checks before
    /// granting images; local destruction alone is not a hardware-health proof.
    #[cfg(feature = "npu-prefill")]
    pub fn release_npu_prefill(&mut self) -> Option<crate::npu_prefill::Stats> {
        self.npu_prefill.take().map(|p| {
            let s = p.stats();
            drop(p);
            s
        })
    }

    pub fn new(
        plan: &'a Plan,
        ws: &'a WeightStore,
        cfg: EngineConfig,
    ) -> Result<Engine<'a>, String> {
        Self::with_options(plan, ws, cfg, EngineOptions::default())
    }

    /// Minimum speculative verify width (`T >= 4`) for pure-dense models (e.g. Nanbeige4.3-3B)
    /// at which Oryon cores scale better on `verify_team` (`prefill_pool`) than on `decode_pool`.
    pub const VERIFY_UNCLAMP_MIN_TOKENS: usize = 4;

    /// Minimum speculative verify width (`T >= 12`) for sparse MoE models (e.g. MiniCPM5-15B-A2.5B)
    /// at which full-cluster `verify_team` (12c Yoga) beats 8c `decode_pool`: empirically verified
    /// on 12c Snapdragon X Elite where `T=4..8` (prose/code/cold edit) runs `+5%..+11%` faster on 8c
    /// while wide `T=12..32` Burst-31 warm edits jump `+14.4%` (`173.7 -> 198.7 tok/s`) on 12c!
    pub const VERIFY_UNCLAMP_MIN_TOKENS_MOE: usize = 12;

    /// Select the thread team for a speculative verify pass of `n_tokens` tokens using the
    /// pure-dense threshold (`VERIFY_UNCLAMP_MIN_TOKENS`).
    #[inline]
    pub fn select_verify_team<'p, P: Team + ?Sized>(
        decode_pool: &'p P,
        verify_pool: Option<&'p P>,
        n_tokens: usize,
    ) -> &'p P {
        Self::select_verify_team_with_min(
            decode_pool,
            verify_pool,
            n_tokens,
            Self::VERIFY_UNCLAMP_MIN_TOKENS,
        )
    }

    /// Model-aware speculative verify team selector: uses `VERIFY_UNCLAMP_MIN_TOKENS_MOE` (`12`)
    /// for MoE engines (`n_expert > 0`) and `VERIFY_UNCLAMP_MIN_TOKENS` (`4`) for dense engines.
    #[inline]
    pub fn select_verify_team_for<'p, P: Team + ?Sized>(
        &self,
        decode_pool: &'p P,
        verify_pool: Option<&'p P>,
        n_tokens: usize,
    ) -> &'p P {
        let min_tokens = if self.plan.desc.n_expert > 0 {
            Self::VERIFY_UNCLAMP_MIN_TOKENS_MOE
        } else {
            Self::VERIFY_UNCLAMP_MIN_TOKENS
        };
        Self::select_verify_team_with_min(decode_pool, verify_pool, n_tokens, min_tokens)
    }

    #[inline]
    fn select_verify_team_with_min<'p, P: Team + ?Sized>(
        decode_pool: &'p P,
        verify_pool: Option<&'p P>,
        n_tokens: usize,
        min_tokens: usize,
    ) -> &'p P {
        if n_tokens >= min_tokens {
            if let Some(vp) = verify_pool {
                if vp.nthreads() > decode_pool.nthreads() {
                    return vp;
                }
            }
        }
        decode_pool
    }

    pub fn with_options(
        plan: &'a Plan,
        ws: &'a WeightStore,
        cfg: EngineConfig,
        opt: EngineOptions<'a>,
    ) -> Result<Engine<'a>, String> {
        Self::with_options_and_verify_threads(plan, ws, cfg, opt, 0)
    }

    /// Construct an engine like [`Engine::with_options`], optionally preparing a secondary
    /// `verify_nthreads` phase schedule (when `verify_nthreads > plan.nthreads` and
    /// `opt.verify_lanes >= VERIFY_UNCLAMP_MIN_TOKENS`) so wide speculative verify (`T >= 4`)
    /// dispatches seamlessly on `prefill_pool` with 100% bit-exact Plain<->Verify parity.
    pub fn with_options_and_verify_threads(
        plan: &'a Plan,
        ws: &'a WeightStore,
        cfg: EngineConfig,
        opt: EngineOptions<'a>,
        verify_nthreads: usize,
    ) -> Result<Engine<'a>, String> {
        Self::with_batch_rows(plan, ws, cfg, opt, verify_nthreads, 0)
    }

    /// Reserve independent packed rows without changing single-request draft depth.
    #[expect(clippy::manual_is_multiple_of)]
    pub fn with_batch_rows(
        plan: &'a Plan,
        ws: &'a WeightStore,
        cfg: EngineConfig,
        opt: EngineOptions<'a>,
        verify_nthreads: usize,
        batch_rows: usize,
    ) -> Result<Engine<'a>, String> {
        let d = &plan.desc;
        let cpm5 = d.arch == "minicpm5_moe"
            && d.n_embd == 2048
            && d.ff_exp == 512
            && d.n_expert_used == 16
            && d.n_expert == 160;
        let cpm5_expert = cpm5
            && kernels_sys::minicpm5::expert_supported()
            && std::env::var("OXE_CPM5_MEGAKERNEL").as_deref() != Ok("off");
        let dec_nt = plan.nthreads;
        let n_ctx = validate_n_ctx(cfg.n_ctx, d.n_ctx_train)?;
        let hd = d.head_dim;
        let hv = d.ssm_head_v_dim();
        // MTP engines get every lane for catch-up runs (prompt seeding); verify uses n_slots
        let (n_slots, lanes) = lane_shape(opt.mtp.is_some(), opt.verify_lanes);
        if lanes > MAX_LANES {
            return Err(format!("{lanes} lanes > MAX_LANES {MAX_LANES}"));
        }
        if batch_rows > MAX_BATCH_ROWS
            || (batch_rows > lanes && (opt.mtp.is_some() || d.n_recurrent() != 0))
        {
            return Err(format!("unsupported packed row capacity {batch_rows}"));
        }
        let max_batch_rows = lanes.max(batch_rows);
        let verify_phases =
            if verify_nthreads > dec_nt && max_batch_rows >= Self::VERIFY_UNCLAMP_MIN_TOKENS {
                Some((verify_nthreads, Plan::build_phases(d, verify_nthreads)))
            } else {
                None
            };
        let n = verify_phases.as_ref().map_or(dec_nt, |(vnt, _)| *vnt);
        if n > 255 || d.ssm_conv_kernel > 16 {
            return Err("thread count or conv kernel beyond the engine limits".into());
        }

        // (routed down, down over a full FFN row in hsh): the MoE's experts and shared expert,
        // or the dense FFN's down (no routed experts)
        let mut downs: Vec<(Option<Tid>, Tid)> = plan
            .layers
            .iter()
            .map(|l| match &l.ffn {
                Ffn::Moe(m) => (Some(m.down_exps), m.down_shexp),
                Ffn::Dense(f) => (None, f.down),
            })
            .collect();
        if let Some(m) = opt.mtp {
            downs.push(match &m.layer.ffn {
                Ffn::Dense(f) => (None, f.down),
                Ffn::Moe(mm) => (Some(mm.down_exps), mm.down_shexp),
            });
        }
        let get = |id: Tid| -> &WeightRef {
            if id >= crate::mtp::MTP_TID_BASE {
                return opt
                    .mtp
                    .and_then(|m| m.get(id))
                    .expect("MTP tensor not loaded");
            }
            ws.refs[id].as_ref().expect("tensor not loaded")
        };
        let hq_blk = downs
            .iter()
            .filter_map(|&(a, _)| a)
            .map(|a| get(a).qtype().act().bytes(QK_K))
            .max()
            .unwrap_or(0);
        let hsh_blk = downs
            .iter()
            .map(|&(_, b)| get(b).qtype().act().bytes(QK_K))
            .max()
            .unwrap();
        let n_rec = d.n_recurrent();
        let n_att = d.n_attention() + opt.mtp.is_some() as usize;
        let conv_len = d.ssm_conv_kernel.saturating_sub(1) * d.ssm_conv_channels();
        let ssm_len = d.ssm_n_vheads * hv * hv;
        let kv = match opt.kv_type {
            Some(KvType::Tq4) => KvType::F16,
            Some(t) => t,
            None => KvType::for_model(d)?,
        };
        if d.custom_attention() && kv.any8() {
            return Err("windowed and softcapped attention require F16 KV".into());
        }
        if kv.any8() && hd % kv8::QK != 0 {
            return Err(format!("int8 KV needs head_dim % 32 == 0 (head_dim {hd})"));
        }
        let kv8_len = d.n_head_kv * n_ctx * kv8::row_bytes(hd);
        let kv_len = if kv.k8() { 0 } else { d.n_head_kv * n_ctx * hd };
        // V^T row stride (elements). With a power-of-two n_ctx the rows of a tile (4 V^T rows read
        // together, n_ctx * 2 bytes apart) share one L1 set; `OXE_KV_VPAD=<elements>` (e.g. 32 =
        // one cache line) moves each row off its neighbours. Layout only: no result and no state
        // file changes (state files hold the first n positions of every row, not the stride).
        let v_stride = n_ctx + kv_vpad();
        let v_len = if kv.packed_v() {
            0
        } else {
            d.n_head_kv * hd * v_stride
        };

        let tile_rows = if cfg!(all(target_os = "linux", target_arch = "aarch64"))
            && cpm5
            && d.attn_gate_separate
            && d.has_attn_gate
            && d.n_head * hd == 4096
            && d.n_head_kv * hd == 256
            && !cfg.trace
            && ws.sidecar.is_none()
        {
            match std::env::var("OXE_DYNAMIC_TILES").as_deref() {
                Ok("on" | "128") => 128,
                Ok("64") => 64,
                Ok("256") => 256,
                _ => 0,
            }
        } else {
            0
        };
        let row_split_qkv = tile_rows != 0
            || plan.has_row_split_qkv()
            || verify_phases.as_ref().is_some_and(|(_, ph)| {
                ph.iter()
                    .any(|p| matches!(p.work.first(), Some(Work::AttnQkvRowSplit { .. })))
            });
        let acs = if dec_attn_pad_default() {
            n_ctx + DEC_ATT_PAD
        } else {
            n_ctx
        };
        // int8 KV (after every f16-mode buffer, so the f16 arena layout is unchanged)
        let (k8_len, v8_len) = (
            if kv.k8() { kv8_len } else { 0 },
            if kv.packed_v() {
                d.n_head_kv * n_ctx * kv.packed_v_bytes(hd)
            } else {
                0
            },
        );

        let shape = ScratchShape {
            n_ctx,
            kv,
            hq_blk,
            hsh_blk,
            row_split_qkv,
            acs,
            logits: cfg.logits,
            mtp_width: if opt.mtp.is_some() { 2 * d.n_embd } else { 0 },
        };
        let scratch = shape.allocate(d, lanes, n)?;
        // Sequence KV + recurrent state live in their own arena so `swap_slot_kv` is an O(1)
        // memory-safe arena swap with zero overhead on `B=1`.
        let mut c_kv = Carve { off: 0 };
        let conv_state = c_kv.take::<f32>(n_slots * n_rec * conv_len);
        let ssm_state = c_kv.take::<f32>(n_slots * n_rec * ssm_len);
        let kcache = c_kv.take::<u16>(n_att * kv_len);
        let vcache = c_kv.take::<u16>(n_att * v_len);
        let kcache8 = c_kv.take::<u8>(n_att * k8_len);
        let vcache8 = c_kv.take::<u8>(n_att * v8_len);
        let kv_arena =
            Mapping::anon(c_kv.off.max(64), true).map_err(|e| format!("kv arena: {e}"))?;
        if !kv_v_thp() && vcache.1 > 0 {
            advise_no_thp(&kv_arena, vcache.0, vcache.1 * 2);
        }
        let mut att_index = index_of(d, LayerKind::Attention);
        let mtp = opt.mtp.map(|w| {
            att_index.push(n_att - 1);
            let (phases, entry_rows) =
                crate::mtp::phases(d, dec_nt, w.draft.as_ref().map(|dh| dh.w.rows));
            MtpRt {
                w,
                phases,
                entry_rows,
            }
        });
        let default_tiled_min_kv = ATTN_TILED_MIN_KV;
        // F16 scores use a 256-token padded length. Keep the shortest bucket
        // per-head and share K/V across the 16 queries from the next bucket.
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        let default_tiled_min_kv = if kv == KvType::F16
            && d.arch == "minicpm5_moe"
            && d.n_head_kv != 0
            && d.n_head_kv.checked_mul(16) == Some(d.n_head)
        {
            512
        } else {
            default_tiled_min_kv
        };
        // The per-head single-token path rereads K/V for all 16 query
        // heads after speculative cooldown. Use the exact grouped kernel.
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let default_tiled_min_kv = if d.arch == "minicpm5_moe"
            && d.n_head_kv.checked_mul(16) == Some(d.n_head)
            && d.n_head_kv != 0
            && kernels_sys::sme_enabled()
        {
            1024
        } else {
            default_tiled_min_kv
        };
        let packed_routers = if std::env::var("OXE_ROUTER_PACKED_F32").as_deref() == Ok("1") {
            pack_routers(plan, ws)
        } else {
            Vec::new()
        };
        // Bound the optional cache across all layers. Non-BF16 weights
        // and matrices beyond budget use the full-width NEON kernel.
        let mut router_high = std::collections::HashMap::new();
        if kernels_sys::glue::ENABLED {
            let mut budget = 32 * 1024 * 1024;
            for (l, layer) in plan.layers.iter().enumerate() {
                let crate::plan::Ffn::Moe(m) = &layer.ffn else {
                    continue;
                };
                let Some(Some(w)) = ws.refs.get(m.router) else {
                    continue;
                };
                if w.is_f32()
                    && w.n_expert == 1
                    && w.k.checked_mul(w.rows).and_then(|n| n.checked_mul(4)) == Some(w.bytes)
                {
                    // Reuse decode storage only for matrices without F32 escapes.
                    if let Some(Some(packed)) = packed_routers.get(l) {
                        if let Some(data) = packed.exact_high_words() {
                            router_high.insert(w.ptr, data);
                        }
                        continue;
                    }
                    if let Some(data) = kernels_sys::glue::pack(w.f32_slice(), &mut budget) {
                        router_high.insert(w.ptr, std::sync::Arc::new(data));
                    }
                }
            }
        }
        let e = Engine {
            drafting_quest: false,
            packed_routers,
            router_high,
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            mini: None,
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            ordered_routers: if d.arch != "minicpm5_moe" || !kernels_sys::ordered::routers_enabled()
            {
                Vec::new()
            } else {
                let mut budget = 64 * 1024 * 1024usize;
                plan.layers
                    .iter()
                    .map(|layer| {
                        let crate::plan::Ffn::Moe(m) = &layer.ffn else {
                            return None;
                        };
                        let w = ws.refs.get(m.router)?.as_ref()?;
                        if !w.is_f32()
                            || w.bytes > budget
                            || w.n_expert != 1
                            || w.k != plan.desc.n_embd
                            || w.rows != plan.desc.n_expert
                            || w.bytes != w.k.checked_mul(w.rows)?.checked_mul(4)?
                        {
                            return None;
                        }
                        let panel = kernels_sys::ordered::Router::pack(w.f32_slice(), w.k)?;
                        budget -= w.bytes;
                        Some(panel)
                    })
                    .collect()
            },
            #[cfg(all(
                test,
                target_os = "macos",
                target_arch = "aarch64",
                not(feature = "f32-reference")
            ))]
            test_metal: None,
            #[cfg(feature = "f32-reference")]
            f32_reference: None,
            #[cfg(feature = "npu-prefill")]
            npu_prefill: None,
            #[cfg(feature = "npu-prefill")]
            w4a8_coverage: plan
                .layers
                .iter()
                .map(|_| std::sync::atomic::AtomicBool::new(false))
                .collect(),
            plan,
            ws,
            n_ctx,
            v_stride,
            v_len,
            kv,
            kcache8: Raw::new(&kv_arena, kcache8.0, kcache8.1),
            vcache8: Raw::new(&kv_arena, vcache8.0, vcache8.1),
            k8_len,
            v8_len,
            kv_gen: AtomicU64::new(1),
            n_att,
            kv8_fused: kv8::fused_from_env(),
            kv8_pv: kv8::pv_mode_from_env(),
            // On minicpm5_moe and nanbeige + KvType::KV8, single-pass fattn_q8 saves barriers/token
            // and eliminates akq/ap16 DRAM scratch traffic; OXE_ATTN=tiled overrides. On nanbeige,
            // start fattn_q8 at n_kv >= 1024 to eliminate the 2.3K context decode cliff.
            attn_fused: match std::env::var("OXE_ATTN") {
                Ok(v) => v == "fused",
                Err(_) => {
                    matches!(d.arch.as_str(), "minicpm5_moe" | "nanbeige") && kv == KvType::KV8
                }
            },
            attn_fused_ch: fattn::chunk_from_env(),
            attn_fused_min_kv: env_usize("OXE_ATTN_FUSED_MIN_KV").unwrap_or(
                if matches!(d.arch.as_str(), "minicpm5_moe" | "nanbeige") && kv == KvType::KV8 {
                    1024
                } else {
                    ATTN_FUSED_MIN_KV
                },
            ),
            attn_fused_min_kv1: env_usize("OXE_ATTN_FUSED_1LANE_MIN_KV").unwrap_or(
                if matches!(d.arch.as_str(), "minicpm5_moe" | "nanbeige") && kv == KvType::KV8 {
                    1024
                } else {
                    ATTN_FUSED_1LANE_MIN_KV
                },
            ),
            pf_attn: pfattn::PfAttn::from_env(),
            pf_auto: pfattn::AutoPolicy::from_env(),
            pf_xparams: pfattn::XParams::from_env(),
            pf_gparams: pfattn::GParams::from_env(),
            pf_kunits: (0..prefill::PF_KUNIT_SLOTS)
                .map(|_| sched::Padded(Default::default()))
                .collect(),
            pf_attn_threads: pfattn::pf_attn_threads_from_env(),
            #[cfg(any(test, feature = "f32-reference"))]
            attn_ref: None,
            #[cfg(any(test, feature = "f32-reference"))]
            attn_check: None,
            #[cfg(test)]
            fused_degrade: 0.0,
            #[cfg(test)]
            overlap_verify_kv8: false,
            #[cfg(any(test, feature = "f32-reference"))]
            pf_ref: false,
            #[cfg(any(test, feature = "f32-reference"))]
            pf_check: None,
            #[cfg(any(test, feature = "f32-reference"))]
            pf_ctr: Default::default(),
            #[cfg(test)]
            pf_degrade: 0.0,
            moe_next: AtomicUsize::new(0),
            moe_cluster_next: Default::default(),
            moe_placement: Default::default(),
            cluster_local: cpm5 && std::env::var("OXE_MOE_CLUSTER_LOCAL").as_deref() != Ok("off"),
            tiles: TileQueues {
                rows: tile_rows,
                ..Default::default()
            },
            split_wave2: match std::env::var("OXE_MOE_SPLIT_WAVE2").as_deref() {
                Ok("on") => Some(true),
                Ok("off") => Some(false),
                _ => None,
            },
            cluster_steal: match std::env::var("OXE_MOE_CLUSTER_STEAL").as_deref() {
                Ok("1" | "on") => Some(true),
                Ok("0" | "off") => Some(false),
                _ => None,
            },
            #[cfg(test)]
            cpm5_dispatch: Default::default(),
            planar: None,
            planar_active: false,
            cpm_source: None,
            expert_arena: if cfg!(target_os = "linux")
                && cpm5
                && std::env::var("OXE_EXPERT_THP_ARENA").as_deref() == Ok("on")
            {
                if !cpm5_expert
                    || !moe_fused_default()
                    || cfg.trace
                    || dec_vl_default() & VL_MV == 0
                    || std::env::var("OXE_EXACT_DELTA").as_deref() == Ok("1")
                {
                    return Err("THP arena requires native fused experts".into());
                }
                Some(crate::weights::expert_arena::ExpertArena::load(plan, ws)?)
            } else {
                None
            },
            cpm5_expert,
            cpm5_norm: cpm5
                && kernels_sys::minicpm5::supported()
                && std::env::var("OXE_CPM5_FUSED_NORM").as_deref() != Ok("off"),
            moe_fused: moe_fused_default(),
            #[cfg(feature = "llm-vulkan")]
            vulkan: None,
            #[cfg(all(feature = "llm-vulkan", target_os = "linux"))]
            ane_ffn: None,
            verify_panels: std::env::var("OXE_VERIFY_PANELS").as_deref() == Ok("1"),
            #[cfg(feature = "hyperdrive")]
            gpu: crate::hyperdrive::Target::new(),
            planes: std::sync::OnceLock::new(),
            #[cfg(test)]
            plane_partitions: Default::default(),
            head_rows: Vec::new(),
            route_forest: kernels_sys::forest::enabled(),
            reject_witness: std::env::var("OXE_REJECT_WITNESS").as_deref() == Ok("on"),
            head_live: AtomicU32::new(u32::MAX),
            argmax_scopes: std::sync::Arc::default(),
            conv_state: Raw::new(&kv_arena, conv_state.0, conv_state.1),
            ssm_state: Raw::new(&kv_arena, ssm_state.0, ssm_state.1),
            kcache: Raw::new(&kv_arena, kcache.0, kcache.1),
            vcache: Raw::new(&kv_arena, vcache.0, vcache.1),
            #[cfg(test)]
            delta_hits: AtomicUsize::new(0),
            #[cfg(any(test, feature = "testkit"))]
            cohort_hits: AtomicUsize::new(0),
            exact_delta: std::env::var("OXE_EXACT_DELTA").as_deref() == Ok("1"),
            cohort: cohort::Mode::from_env(d),
            att_stats: std::env::var_os("OXE_ATTN_STATS")
                .map(|_| [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)]),
            attn_tiled: std::env::var("OXE_ATTN")
                .map(|v| v != "legacy")
                .unwrap_or(true),
            #[cfg(feature = "npu-prefill")]
            dual_microbatch: None,
            #[cfg(feature = "npu-prefill")]
            hetero_prefill: std::env::var("OXE_HETERO_PREFILL").as_deref() == Ok("on"),
            attn_out: match std::env::var("OXE_ATTN_OUT") {
                Ok(_) => AttnOut::from_env(),
                Err(_) if d.arch == "nanbeige" && !kv.packed_v() => {
                    AttnOut::Pb(ATTN_OUT_PB_DEFAULT)
                }
                Err(_) => AttnOut::Legacy,
            },
            f16_local: std::env::var("OXE_ATTN_F16_FUSED").as_deref() == Ok("on")
                && d.arch == "minicpm5_moe"
                && !kv.any8(),
            attn_out_fused: std::env::var("OXE_ATTN_OUT_FUSED")
                .map(|v| {
                    !matches!(
                        v.trim().to_ascii_lowercase().as_str(),
                        "0" | "false" | "off"
                    )
                })
                .unwrap_or(matches!(d.arch.as_str(), "minicpm5_moe" | "nanbeige")),
            dec_fused_dn: dec_fused_dn_default(),
            dec_vl: dec_vl_default(),
            attn_min_kv: std::env::var("OXE_ATTN_TILED_MIN_KV")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(default_tiled_min_kv),
            scratch,
            shape,
            fork_range: ForkRange::default(),
            shared_prefix: false,
            _kv_arena: kv_arena,
            threads: (0..n)
                .map(|_| {
                    Box::new(UnsafeCell::new(
                        (0..lanes)
                            .map(|ln| shape.thread(plan, lanes, ln == 0))
                            .collect(),
                    ))
                })
                .collect(),
            verify_phases,
            last_run_nthreads: AtomicUsize::new(dec_nt),
            rec_index: index_of(d, LayerKind::Recurrent),
            att_index,
            pos: AtomicUsize::new(0),
            hw: AtomicUsize::new(0),
            trace: if cfg.trace {
                Some(Trace::default())
            } else {
                None
            },
            cfg,
            lanes,
            max_batch_rows,
            n_slots,
            cur_slot: AtomicUsize::new(0),
            pend: Default::default(),
            pend_parents: std::array::from_fn(|_| AtomicI32::new(-1)),
            last_verify_drop_layer: AtomicUsize::new(plan.desc.n_layer),
            relax_delta: 0.0,
            fitq2: None,
            gap_lock: 0.0,
            strict_tokens: Vec::new(),
            token_lock_tiers: Vec::new(),
            moe_prune_tau: 0.0,
            moe_min_k: 0,
            moe_edge_first: 0,
            moe_edge_last: 0,
            moe_k_mid: 0,
            mini_metal_k: 0,
            cpm_store: None,
            cpm_decode: false,
            cpm_panel: true,
            tq4: None,
            tq4_stale: std::sync::atomic::AtomicBool::new(false),
            tq4_tainted: std::sync::atomic::AtomicBool::new(false),
            turbo_decode: false,
            pruned_copy_exact: false,
            relaxed_copy_verify: false,
            tq_requested: opt.kv_type == Some(KvType::Tq4),
            moe_union_budget: 0,
            moe_budget_lane_floor: 0,
            pld: std::env::var("OXE_PLD_PLUS").as_deref() == Ok("on"),
            peaks: Default::default(),
            governor: Default::default(),
            union_core: 12,
            moe_tau_solo: 0.0,
            moe_k_floor: 0,
            npu_verify_req: false,
            #[cfg(feature = "npu-prefill")]
            batch_npu: batch_npu_enabled(),
            #[cfg(feature = "npu-prefill")]
            verifying_on_npu: Default::default(),
            #[cfg(feature = "npu-prefill")]
            verifying_copy_moe: Default::default(),
            #[cfg(all(test, feature = "npu-prefill"))]
            batch_probe_quarter_tile: false,
            fast_loop1_cascade: false,
            nanbeige_split_verify: NanbeigeSplitVerifyMode::from_env(),
            loop1_prune_delta: 0.0,
            loop1_skip_head_gap: 0.0,
            fast_max_mid_chunks: 0,
            fast_vocab_cap: 0,
            duo_mask: long_ctx::DuoAttentionMask::from_env(n_att, d.n_head_kv),
            quest_index: RwLock::new(None),
            quest_sync_count: AtomicUsize::new(0),
            quest_synced_pos: AtomicUsize::new(0),
            quest_dirty_from: AtomicUsize::new(usize::MAX),
            cand_val: std::array::from_fn(|_| {
                LaneScore(AtomicU32::new(f32::NEG_INFINITY.to_bits()))
            }),
            mtp,
            #[cfg(feature = "npu-device")]
            cpm5_draft: None,
            calibration: None,
            moments: None,
            hidden_tap: HiddenTap::empty(d.n_layer, d.n_embd),
            conv_len_all: n_rec * conv_len,
            ssm_len_all: n_rec * ssm_len,
            pf: [Mutex::new(None), Mutex::new(None)],
        };
        // Pre-build the MiniCPM5 Q6_K bit-plane output head at model load time instead of lazily
        // on the first generated token (which otherwise stalls request #1 by ~1 s during O_TMPFILE
        // packing + fdatasync and skews speculative draft budgeting).
        if d.arch == "minicpm5_moe" && e.trace.is_none() && kernels_sys::plane_head_enabled() {
            if let Some(Some(out_w)) = e.ws.refs.get(e.plan.output) {
                if out_w.layout == crate::weights::Layout::Packed(QType::Q6K)
                    && out_w.k == 2048
                    && out_w.rows == 130560
                    && out_w.n_expert == 1
                    && !e.ws.streams(out_w, e.n_slots)
                {
                    // SAFETY: validated packed output spans out_w.bytes for the lifetime of `e`.
                    let head = unsafe {
                        kernels_sys::open_plane_head(
                            out_w.rows_ptr(0, 0),
                            out_w.bytes,
                            out_w.rows as i32,
                        )
                    } as usize;
                    let _ = e.planes.set(PlaneHead(head));
                }
            }
        }
        Ok(e)
    }

    /// Token lock tier values for the packed 2-bit per-token lock table (4 tokens/byte).
    pub const TOKEN_LOCK_OPEN: u8 = 0;
    pub const TOKEN_LOCK_SOFT: u8 = 1;
    pub const TOKEN_LOCK_TIGHT: u8 = 2;
    pub const TOKEN_LOCK_HARD: u8 = 3;

    /// Configure per-request v0.5.10 near-lossless fast-mode levers.
    /// Strict mode is `(0.0, 0.0, 0, false)` (default: 100% bit-exact vs v0.5.9).
    /// Also resets all v0.5.11 v2 levers so returning to `Strict` guarantees 100% bit-exactness.
    pub fn set_fast_config(
        &mut self,
        relax_delta: f32,
        moe_prune_tau: f32,
        moe_min_k: usize,
        npu_verify: bool,
    ) {
        self.set_fast_config_v2(FastModeV2Config {
            relax_delta,
            moe_prune_tau,
            moe_min_k,
            npu_verify,
            ..FastModeV2Config::strict()
        });
    }

    /// Configure per-request v0.5.11 `:fast` / `:turbo` levers in full.
    pub fn set_fast_config_v2(&mut self, cfg: FastModeV2Config) {
        self.relax_delta = if cfg.relax_delta.is_finite() && cfg.relax_delta > 0.0 {
            cfg.relax_delta
        } else {
            0.0
        };
        self.gap_lock = if cfg.gap_lock.is_finite() && cfg.gap_lock > 0.0 {
            cfg.gap_lock
        } else {
            0.0
        };
        self.moe_prune_tau = if cfg.moe_prune_tau.is_finite() && cfg.moe_prune_tau > 0.0 {
            cfg.moe_prune_tau
        } else {
            0.0
        };
        self.moe_min_k = cfg.moe_min_k;
        self.moe_edge_first = cfg.moe_edge_first;
        self.moe_edge_last = cfg.moe_edge_last;
        self.moe_k_mid = cfg.moe_k_mid;
        self.mini_metal_k = if self.relax_delta > 0.0
            && self.moe_prune_tau > 0.0
            && cfg.moe_edge_first <= 3
            && cfg.moe_edge_last <= 2
        {
            cfg.mini_metal_k
        } else {
            0
        };
        // Drop any stale packed KV left behind by `reset()` or a rewind before `cache.start`.
        if self.tq4_stale.swap(false, AcqRel)
            || self.tq4.as_ref().is_some_and(|c| self.pos() < c.start)
        {
            self.tq4 = None;
        }
        // Within one turbo generation the native attention kernel can keep
        // updating the packed suffix. Always materialize on a mode boundary.
        if !self.turbo_decode || !cfg.turbo_decode {
            self.finish_tq4();
        }
        self.turbo_decode = cfg.turbo_decode;
        self.pruned_copy_exact = cfg.pruned_copy_exact;
        self.relaxed_copy_verify = cfg.relaxed_copy_verify;
        self.cpm_decode = false;
        self.moe_union_budget = 0;
        self.moe_budget_lane_floor = cfg.moe_budget_lane_floor;
        if cfg.moe_union_budget > 0 && self.cpm_shape() {
            self.moe_union_budget = match std::env::var("OXE_MOE_UNION_BUDGET").as_deref() {
                Ok("on" | "1") => cfg.moe_union_budget.min(20),
                Ok(v) => v
                    .parse::<usize>()
                    .ok()
                    .filter(|x| (16..=20).contains(x))
                    .unwrap_or(0),
                _ => 0,
            };
        }
        self.moe_tau_solo = if cfg.moe_tau_solo.is_finite() && cfg.moe_tau_solo > 0.0 {
            cfg.moe_tau_solo
        } else {
            0.0
        };
        self.moe_k_floor = cfg.moe_k_floor;
        let d = &self.plan.desc;
        if cfg.adaptive_verify
            && cfg.relax_delta > 0.
            && d.arch == "minicpm5_moe"
            && d.n_expert_used == 16
            && d.n_expert == 160
            && d.n_layer == 28
        {
            self.governor
                .configure(&std::env::var("OXE_MOE_SPEC_ADAPTIVE").unwrap_or_default());
            self.union_core = std::env::var("OXE_MOE_SPEC_CORE")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(12)
                .clamp(12, 16);
        } else {
            self.governor.configure("off");
        }
        // Looped dense verification needs both passes on the same
        // target, including split waves and exact SAM fallback.
        self.npu_verify_req = cfg.npu_verify && self.plan.desc.num_loops < 2;
        self.fast_loop1_cascade = cfg.fast_loop1_cascade;
        self.loop1_prune_delta = if cfg.loop1_prune_delta.is_finite() && cfg.loop1_prune_delta > 0.0
        {
            cfg.loop1_prune_delta
        } else {
            1.5
        };
        self.loop1_skip_head_gap =
            if cfg.loop1_skip_head_gap.is_finite() && cfg.loop1_skip_head_gap > 0.0 {
                cfg.loop1_skip_head_gap
            } else {
                0.0
            };
        self.fast_max_mid_chunks = cfg.fast_max_mid_chunks;
        self.fast_vocab_cap = cfg.fast_vocab_cap;
        // Mode changes happen outside worker runs. Keep the read-only mapping
        // across requests but detach it before strict prompt or replay work.
        self.planar_active = false;
        if cfg.allow_oxq3p && self.is_fast_mode() && self.plan.desc.arch == "minicpm5_moe" {
            if self.planar.is_none() {
                if let Some(path) =
                    std::env::var_os("OXE_CPM5_OXQ3P_PATH").or_else(|| self.cpm_sibling("oxq3p"))
                {
                    if !self.cpm5_expert
                        || !self.moe_fused
                        || self.exact_delta
                        || self.dec_vl & VL_MV == 0
                        || !self.cpu_projection_available()
                    {
                        eprintln!("OXQ3P disabled: native MiniCPM5 experts unavailable");
                        return;
                    }
                    match crate::weights::expert_arena::Planar::open(
                        path.as_ref(),
                        self.plan,
                        self.ws,
                    ) {
                        Ok(store) => self.planar = Some(store),
                        Err(e) => eprintln!("OXQ3P disabled: {e}"),
                    }
                }
            }
            self.planar_active = self.planar.is_some();
        }
    }

    fn fixed_router_width(&self) -> bool {
        self.moe_k_mid > 0
            && self.moe_k_floor == self.moe_k_mid
            && self.plan.desc.n_expert_used >= 16
    }

    // With relaxation disabled on fixed-width routers, SAM verifies against
    // all target experts unless the caller explicitly opts in via
    // `pruned_copy_exact` (e.g. X Elite DSpark `:turbo` fixed-width `k=11`
    // where cold and warm turns share the exact same router width).
    fn pruned_copy(&self) -> bool {
        (self.relax_delta > 0. || self.pruned_copy_exact) && self.fixed_router_width()
    }

    fn use_cpm_store(&self, multi_slot: bool, exact_copy: bool) -> bool {
        self.cpm_decode && !multi_slot && (!exact_copy || self.pruned_copy())
    }

    pub fn pruned_copy_active(&self) -> bool {
        self.pruned_copy()
    }

    #[inline]
    pub fn relaxed_copy_verify_active(&self) -> bool {
        self.relaxed_copy_verify && self.relax_delta > 0.0 && self.greedy_head_only()
    }

    pub fn oxq3p_active(&self) -> bool {
        self.planar_active
    }

    fn cpm_shape(&self) -> bool {
        let d = &self.plan.desc;
        d.arch == "minicpm5_moe"
            && (
                d.n_layer,
                d.n_expert,
                d.n_expert_used,
                d.n_embd,
                d.ff_exp,
                d.head_dim,
                d.n_head_kv,
            ) == (28, 160, 16, 2048, 512, 128, 2)
            && d.layer_is_dense(0)
            && (1..28).all(|l| !d.layer_is_dense(l))
    }
    /// Called only at the generation boundary for a single fast request.
    pub fn start_cpm_decode(&mut self) -> Result<(), String> {
        if !self.cpm_shape() || !self.is_fast_mode() {
            return Ok(());
        }
        if self.tq4_stale.swap(false, AcqRel)
            || self.tq4.as_ref().is_some_and(|c| self.pos() < c.start)
        {
            self.tq4 = None;
        }
        if self.tq4.is_none()
            && (self.tq_requested || oxe_tq4::enabled() || KvType::from_env()? == KvType::Tq4)
        {
            if self.kv != KvType::F16
                || self.plan.desc.n_head != 32
                || self.plan.desc.has_qk_norm
                || !self.plan.desc.has_attn_gate
            {
                return Err("TQ4 requires MiniCPM5 F16 prompt and GQA 16:1".into());
            }
            self.tq4 = Some(cpm_tq4::Cache::new(self)?);
        }
        let explicit = std::env::var_os("OXE_CPM5_OXQ2H_PATH");
        let automatic = explicit.is_none();
        if let Some(path) = explicit.or_else(|| self.cpm_sibling("oxq2h")).or_else(|| {
            self.turbo_decode
                .then(|| self.cpm_sibling("oxq2z"))
                .flatten()
        }) {
            if !self.moe_fused || self.trace.is_some() || !oxq2h::native_panel_available() {
                if automatic {
                    return Ok(());
                }
                return Err("MiniCPM5 expert store requires fused CPU MoE and native SDOT".into());
            }
            if self.cpm_store.is_none() {
                self.cpm_store = Some(
                    match oxq2h_cpm5::Store::open(path.as_ref(), &self.ws.info.model_sha256) {
                        Ok(store) => store,
                        Err(e) if automatic => {
                            eprintln!("OXQ2H disabled: {e}");

                            return Ok(());
                        }
                        Err(e) => return Err(e),
                    },
                );
            }
            self.cpm_panel = !matches!(
                std::env::var("OXE_CPM5_OXQ2H_PANEL").as_deref(),
                Ok("off" | "0")
            );
            self.cpm_decode = true;
        }

        if std::env::var_os("OXE_DSPARK_LOG").is_some() {
            eprintln!(
                "MiniCPM5 fast decode: expert_store={} panel={} kv={} union_budget={}",
                self.cpm_decode,
                self.cpm_decode && self.cpm_panel,
                self.kv_type().name(),
                self.moe_union_budget
            );
        }
        Ok(())
    }

    /// Attach or clear a calibrated [`long_ctx::DuoAttentionMask`] (active ONLY in `:fast` /
    /// `:turbo`; `:strict` always treats 100% of heads as full retrieval).
    pub fn set_duo_mask(&mut self, mask: Option<long_ctx::DuoAttentionMask>) {
        self.duo_mask = mask;
    }

    /// Current optional DuoAttention head mask.
    pub fn duo_mask(&self) -> Option<&long_ctx::DuoAttentionMask> {
        self.duo_mask.as_ref()
    }

    /// Record that KV rows at or after `from_pos` were mutated or invalidated so the Quest
    /// sub-page index retains the already-indexed prefix `[0..from_pos & !31)` instead of
    /// rebuilding from position 0.
    #[inline]
    fn invalidate_quest_from(&self, from_pos: usize) {
        self.quest_dirty_from.fetch_min(from_pos, Release);
    }

    /// Lazily allocate and incrementally sync the Quest `8×32` sub-page bounding-box index up to
    /// `pos` when `:fast` / `:turbo` sparse Q8_0 attention is active (`0 B` and `0 ns` in `:strict`).
    fn sync_quest_index_if_fast(&self, pos: usize) {
        if self.fast_max_mid_chunks == 0
            || self.kv != KvType::KV8
            || pos < fattn::sparse_start(self.fast_max_mid_chunks)
            || self.n_att == 0
        {
            return;
        }
        // The full index scales with configured context, even for a short
        // request. Keep the existing non-indexed scorer on oversized shapes.
        let d = &self.plan.desc;
        let bytes = self
            .n_ctx
            .div_ceil(long_ctx::QUEST_SUBPAGE_TOKENS)
            .saturating_mul(self.n_att)
            .saturating_mul(d.n_head_kv)
            .saturating_mul(d.head_dim.saturating_mul(2).saturating_add(6));
        if bytes > 512 << 20 {
            return;
        }
        let dirty = self.quest_dirty_from.swap(usize::MAX, AcqRel);
        if dirty >= self.quest_synced_pos.load(Relaxed)
            && self.quest_synced_pos.load(Relaxed) == pos
        {
            return;
        }
        let mut guard = self.quest_index.write().expect("quest_index lock");
        let idx = guard.get_or_insert_with(|| {
            long_ctx::QuestEngineIndex::new(
                self.n_att,
                self.plan.desc.n_head_kv,
                self.plan.desc.head_dim,
                self.n_ctx,
            )
        });
        // SAFETY: called on the owner thread before `pool.run_job`; `kcache8` rows `< pos` are
        // complete and read-only.
        unsafe {
            idx.sync_all_q8(pos, dirty, self.n_ctx, |ai| {
                self.kcache8.ptr_at(self.k8row(ai, 0, 0))
            });
        }
        self.quest_synced_pos.store(pos, Release);
        self.quest_sync_count.fetch_add(1, Relaxed);
    }

    pub fn quest_sync_count(&self) -> usize {
        self.quest_sync_count.load(Relaxed)
    }

    /// Set the packed 2-bit per-token lock tier table (4 tokens/byte, 64 KiB for 256K vocab):
    /// bits `[2*(id%4)..2*(id%4)+2]` of `tiers[id/4]` hold `0=open`, `1=soft`, `2=tight`, `3=hard`.
    pub fn set_token_lock_tiers(&mut self, tiers: &[u8]) {
        self.token_lock_tiers.clear();
        self.token_lock_tiers.extend_from_slice(tiers);
    }

    /// Set the sorted special-token lock list (EOG/EOS, `<|im_end|>`, `<think>`, `</think>`,
    /// `<tool_call>`, `</tool_call>`) that always forces `relax_delta = 0.0`.
    pub fn set_strict_tokens(&mut self, tokens: &[u32]) {
        self.strict_tokens.clear();
        self.strict_tokens.extend_from_slice(tokens);
        self.strict_tokens.sort_unstable();
        self.strict_tokens.dedup();
    }

    #[inline]
    pub fn relax_delta(&self) -> f32 {
        self.relax_delta
    }

    #[inline]
    pub fn gap_lock(&self) -> f32 {
        self.gap_lock
    }

    #[inline]
    pub fn moe_prune_tau(&self) -> f32 {
        self.moe_prune_tau
    }

    #[inline]
    pub fn moe_min_k(&self) -> usize {
        self.moe_min_k
    }

    /// Thread count supported for unclamped wide speculative verify (`>= plan.nthreads`).
    #[inline]
    pub fn verify_nthreads(&self) -> usize {
        self.verify_phases
            .as_ref()
            .map_or(self.plan.nthreads, |(nt, _)| *nt)
    }

    /// True when Hexagon HMX dense speculative verify will dispatch for a pure-dense batch of
    /// `n_tokens` tokens (i.e. `npu_prefill` is ready, `n_tokens >= NPU_DENSE_VERIFY_MIN_T`,
    /// and the relaxed greedy request enables NPU verification).
    #[inline]
    pub fn npu_dense_verify_active(&self, n_tokens: usize) -> bool {
        #[cfg(feature = "npu-prefill")]
        {
            self.is_fast_mode()
                && self.plan.desc.n_expert == 0
                && self.plan.desc.num_loops < 2
                && self.plan.desc.n_recurrent() == 0
                && self.trace.is_none()
                && n_tokens >= crate::npu_prefill::NPU_DENSE_VERIFY_MIN_T
                && self
                    .npu_prefill
                    .as_ref()
                    .is_some_and(|p| p.verify_enabled_for(self.npu_verify_req, self.plan, self.ws))
        }
        #[cfg(not(feature = "npu-prefill"))]
        {
            let _ = n_tokens;
            false
        }
    }

    /// True when resident MiniCPM5 W4A8 copy-verify MoE offload (`OXE_NPU_MOE_VERIFY=1`)
    /// is armed and will dispatch for a linear copy burst of `n_tokens` rows.
    #[inline]
    pub fn resident_copy_verify_active(&self, n_tokens: usize) -> bool {
        #[cfg(feature = "npu-prefill")]
        {
            (4..=MAX_LANES).contains(&n_tokens)
                && self.npu_verify_req
                && self.moe_fused
                && !self.cfg.profile
                && self.trace.is_none()
                && self.plan.desc.arch == "minicpm5_moe"
                && self.plan.desc.ff_shexp > 0
                && self.plan.desc.n_recurrent() == 0
                && self
                    .npu_prefill
                    .as_ref()
                    .is_some_and(|p| p.resident_copy_ready(n_tokens))
        }
        #[cfg(not(feature = "npu-prefill"))]
        {
            let _ = n_tokens;
            false
        }
    }

    /// True when Hexagon HMX dense speculative verify is armed for batches of width
    /// `>= NPU_DENSE_VERIFY_MIN_T` (used by `DFlash2Driver` to switch to HMX flat-tile Tree-DP).
    #[inline]
    pub fn npu_dense_verify_ready(&self) -> bool {
        #[cfg(feature = "npu-prefill")]
        {
            self.npu_dense_verify_active(crate::npu_prefill::NPU_DENSE_VERIFY_MIN_T)
        }
        #[cfg(not(feature = "npu-prefill"))]
        {
            false
        }
    }

    /// Minimum verify batch width at which Hexagon HMX dense verify fires (6).
    #[inline]
    pub fn npu_dense_verify_min_t(&self) -> usize {
        #[cfg(feature = "npu-prefill")]
        {
            crate::npu_prefill::NPU_DENSE_VERIFY_MIN_T
        }
        #[cfg(not(feature = "npu-prefill"))]
        {
            usize::MAX
        }
    }

    #[inline]
    fn phases_for_pool<P: Team + ?Sized>(&self, pool: &P) -> &[Phase] {
        let nt = pool.nthreads();
        if nt == self.plan.nthreads {
            &self.plan.phases
        } else if let Some((vnt, ref phases)) = self.verify_phases {
            assert_eq!(
                nt, vnt,
                "pool nthreads {nt} matches neither decode ({}) nor verify ({vnt})",
                self.plan.nthreads
            );
            phases
        } else {
            assert_eq!(nt, self.plan.nthreads);
            &self.plan.phases
        }
    }

    #[inline]
    pub fn npu_verify_req(&self) -> bool {
        self.npu_verify_req
    }

    #[inline]
    pub fn fast_loop1_cascade(&self) -> bool {
        self.fast_loop1_cascade
    }

    /// Configured v0.5.17 Two-Wave Split-Loop strict verify mode (`OXE_NANBEIGE_SPLIT_VERIFY`).
    #[inline]
    pub fn nanbeige_split_verify(&self) -> NanbeigeSplitVerifyMode {
        self.nanbeige_split_verify
    }

    /// Override Two-Wave Split-Loop strict verify mode for this engine instance.
    #[inline]
    pub fn set_nanbeige_split_verify(&mut self, mode: NanbeigeSplitVerifyMode) {
        self.nanbeige_split_verify = mode;
    }

    /// True when attention kernel selection (`fused_at` and `tiled_at_lanes`) is invariant across
    /// all wave sizes `1..=n` over positions `pos0..=pos0 + max_depth`, guaranteeing 0-ULP bitwise
    /// identity between Two-Wave Split-Loop verify and single-wave full verify.
    #[inline]
    pub fn split_loop_attn_invariant(&self, pos0: usize, max_depth: usize, n: usize) -> bool {
        if self.trace.is_some() || n == 0 {
            return false;
        }
        let last_full = pos0 + max_depth;
        let f_full = self.fused_at(last_full, n);
        let t_full = self.tiled_at_lanes(last_full, n);
        f_full == self.fused_at(pos0, 1)
            && f_full == self.fused_at(last_full, 1)
            && t_full == self.tiled_at_lanes(pos0, 1)
            && t_full == self.tiled_at_lanes(last_full, 1)
    }

    #[inline]
    pub fn loop1_prune_delta(&self) -> f32 {
        self.loop1_prune_delta
    }

    #[inline]
    pub(crate) fn greedy_head_only(&self) -> bool {
        !self.cfg.logits || self.argmax_scopes.load(Relaxed) != 0
    }

    pub fn loop1_skip_gap(&self) -> f32 {
        if self.turbo_decode {
            1.8
        } else {
            3.5
        }
    }
    pub fn loop1_skip_head_gap(&self) -> f32 {
        self.loop1_skip_head_gap
    }

    #[inline]
    pub fn fast_max_mid_chunks(&self) -> usize {
        self.fast_max_mid_chunks
    }

    #[inline]
    pub fn fast_vocab_cap(&self) -> usize {
        self.fast_vocab_cap
    }

    #[inline]
    pub fn is_fast_mode(&self) -> bool {
        self.relax_delta > 0.0
            || self.moe_prune_tau > 0.0
            || self.moe_k_mid > 0
            || self.moe_tau_solo > 0.0
            || self.npu_verify_req
            || self.fast_loop1_cascade
            || self.fast_max_mid_chunks > 0
    }

    #[inline]
    pub fn is_strict_token(&self, tok: u32) -> bool {
        self.strict_tokens.binary_search(&tok).is_ok()
    }

    /// Look up the 2-bit lock tier of `tok` (`0=open`, `1=soft`, `2=tight`, `3=hard`).
    /// Tokens in `strict_tokens` always return `TOKEN_LOCK_HARD` (`3`).
    #[inline]
    pub fn token_lock_tier(&self, tok: u32) -> u8 {
        if self.is_strict_token(tok) {
            return Self::TOKEN_LOCK_HARD;
        }
        let idx = tok as usize;
        let byte_idx = idx >> 2;
        if byte_idx < self.token_lock_tiers.len() {
            (self.token_lock_tiers[byte_idx] >> ((idx & 3) * 2)) & 0x03
        } else {
            Self::TOKEN_LOCK_OPEN
        }
    }

    /// Compute the effective Gap12-adaptive relaxed acceptance margin `delta_eff(gap12, tier)`:
    /// - `tier == 3` (`HARD`) or `relax_delta <= 0.0`: `0.0` (exact match only).
    /// - Tier multipliers: `0 (OPEN) -> 1.0`, `1 (SOFT) -> 0.5`, `2 (TIGHT) -> 0.35`.
    /// - When `gap_lock > 0.0` and `gap12.is_finite()`: smoothly tapers from `1.0` at `gap12 == 0`
    ///   to `0.0` at `gap12 >= gap_lock` (protecting decisive top-1 predictions!).
    #[inline]
    pub fn delta_eff(&self, gap12: f32, tier: u8) -> f32 {
        if self.relax_delta <= 0.0 || tier >= Self::TOKEN_LOCK_HARD {
            return 0.0;
        }
        let tier_scale = match tier {
            Self::TOKEN_LOCK_OPEN => 1.0f32,
            Self::TOKEN_LOCK_SOFT => 0.5f32,
            Self::TOKEN_LOCK_TIGHT => 0.35f32,
            _ => return 0.0,
        };
        let gap_scale = if self.gap_lock > 0.0 && gap12.is_finite() {
            if gap12 >= self.gap_lock {
                return 0.0;
            }
            (1.0 - gap12.max(0.0) / self.gap_lock).clamp(0.0, 1.0)
        } else {
            1.0
        };
        self.relax_delta * tier_scale * gap_scale
    }

    #[inline]
    fn reset_cand_vals(&self) {
        if self.relax_delta > 0.0 || self.fast_loop1_cascade {
            let neg_inf = f32::NEG_INFINITY.to_bits();
            for slot in &self.cand_val {
                slot.store(neg_inf, Relaxed);
            }
        }
    }

    /// Candidate logit `logits[parent(ln)][toks[ln]]` captured in L1 during the last `verify*`
    /// when `relax_delta > 0.0` or `fast_loop1_cascade` (`f32::NEG_INFINITY` if unavailable).
    #[inline]
    pub fn cand_logit(&self, ln: usize) -> f32 {
        if ln < MAX_LANES {
            f32::from_bits(self.cand_val[ln].load(Relaxed))
        } else {
            f32::NEG_INFINITY
        }
    }

    /// Check whether proposed child `(child_ln, child_tok)` under `parent_ln` is accepted given
    /// `parent_ln`'s target argmax `(pred_id, pred_val)` using Gap12-adaptive `delta_eff(gap12, tier)`.
    ///
    /// Shared identically by Two-Wave `Head` (`head_dispatch`) and all speculative verify loops!
    #[inline]
    pub fn accepts_child(
        &self,
        parent_ln: usize,
        child_ln: usize,
        child_tok: u32,
        pred_id: u32,
        pred_val: f32,
    ) -> Option<f32> {
        if child_tok == pred_id {
            return Some(pred_val);
        }
        if self.relax_delta > 0.0 && pred_val.is_finite() {
            let tier = self
                .token_lock_tier(pred_id)
                .max(self.token_lock_tier(child_tok));
            if tier < Self::TOKEN_LOCK_HARD {
                let gap12 = if self.gap_lock > 0.0 {
                    let (_, _, second_val) = self.gather_argmax_top2(parent_ln);
                    if second_val.is_finite() {
                        (pred_val - second_val).max(0.0)
                    } else {
                        f32::NAN
                    }
                } else {
                    f32::NAN
                };
                let eff = self.delta_eff(gap12, tier);
                if eff > 0.0 {
                    let cand_val = self.cand_logit(child_ln);
                    if cand_val.is_finite() && cand_val >= pred_val - eff {
                        return Some(cand_val);
                    }
                }
            }
        }
        None
    }

    /// Check whether a continuation candidate `cand_tok` immediately following the last verified
    /// lane `parent_ln` of a burst is accepted under the exact same two-sided Gap12-adaptive
    /// relaxation rules as [`Engine::accepts_child`], evaluating only the single packed LM-head
    /// row group containing `cand_tok` from `self.hidden(parent_ln)`.
    pub fn accepts_bonus_token(
        &self,
        parent_ln: usize,
        cand_tok: u32,
        pred_id: u32,
        pred_val: f32,
    ) -> Option<f32> {
        if cand_tok == pred_id {
            return Some(pred_val);
        }
        if self.relax_delta <= 0.0 || !pred_val.is_finite() {
            return None;
        }
        let tier = self
            .token_lock_tier(pred_id)
            .max(self.token_lock_tier(cand_tok));
        if tier >= Self::TOKEN_LOCK_HARD {
            return None;
        }
        let gap12 = if self.gap_lock > 0.0 {
            let (_, _, second_val) = self.gather_argmax_top2(parent_ln);
            if second_val.is_finite() {
                (pred_val - second_val).max(0.0)
            } else {
                f32::NAN
            }
        } else {
            f32::NAN
        };
        let eff = self.delta_eff(gap12, tier);
        if eff <= 0.0 {
            return None;
        }
        let w = self.w(self.plan.output);
        let id = cand_tok as usize;
        if id >= w.rows || id >= self.plan.desc.n_vocab {
            return None;
        }
        let h = self.hidden(parent_ln);
        let nr = if w.is_f32() { 1 } else { w.qtype().nr() };
        let base = (id / nr) * nr;
        let end = (base + nr).min(w.rows);
        if end - base > 16 {
            return None;
        }
        let mut out = [0.0f32; 16];
        let mut acts = Acts::new(w.k);
        let act = if w.is_f32() {
            std::ptr::null()
        } else {
            acts.get(w.qtype(), h)
        };
        self.mv(w, 0, base..end, out.as_mut_ptr(), h.as_ptr(), act);
        self.plan.desc.cap_logits(&mut out[..end - base]);
        let cand_val = out[id - base];
        if cand_val.is_finite() && cand_val >= pred_val - eff {
            Some(cand_val)
        } else {
            None
        }
    }

    /// Use the per-head M1 attention path instead of the tiled one (A/B and tests; the results
    /// are bit-identical). Also selected by `OXE_ATTN=legacy` at construction.
    pub fn set_attn_legacy(&mut self, legacy: bool) {
        self.attn_tiled = !legacy;
    }

    /// DEC-PB: the V^T . p kernel of the tiled f16 decode / verify attention ([`AttnOut`]);
    /// bit-identical either way, takes effect at the next run. Default `OXE_ATTN_OUT` (legacy).
    pub fn set_attn_out(&mut self, k: AttnOut) {
        self.attn_out = k;
    }

    pub fn attn_out(&self) -> AttnOut {
        self.attn_out
    }

    /// T=1 `AttnCore + AttnOut` fusion (`OXE_ATTN_OUT_FUSED=1|0`, default ON). Bit-exact with unfused.
    pub fn set_attn_out_fused(&mut self, on: bool) {
        self.attn_out_fused = on;
    }

    pub fn attn_out_fused(&self) -> bool {
        self.attn_out_fused
    }

    /// Maximum partial-buffer float count (`nch * n_head * head_dim`) for thread-local
    /// `AttnCore + AttnOut` fusion (1 MiB -> fits in shared L2, covers up to 16K ctx on MiniCPM5).
    const ATTN_OUT_FUSED_MAX_PART_FLOATS: usize = 262_144;

    /// Whether a 1-lane decode step at position `last` fuses `AttnCore + AttnOut` into a single
    /// barrier-free phase (eliminating 1 barrier per attention layer and `self.scratch.o` DRAM traffic,
    /// 100% bit-exact with the unfused path).
    #[inline]
    fn can_fuse_attn_out(&self, last: usize) -> bool {
        if self.plan.desc.custom_attention() {
            return false;
        }
        if !self.attn_out_fused || self.trace.is_some() {
            return false;
        }
        #[cfg(any(test, feature = "f32-reference"))]
        if self.attn_check.is_some() || self.attn_ref.is_some() {
            return false;
        }
        #[cfg(test)]
        if self.fused_degrade != 0.0 {
            return false;
        }
        let d = &self.plan.desc;
        let width = d.n_head * d.head_dim;
        if width == 0 {
            return false;
        }
        if self.fused_at(last, 1) {
            let nch = ((last + 1).div_ceil(32) * 32).div_ceil(self.attn_fused_ch);
            nch * width <= Self::ATTN_OUT_FUSED_MAX_PART_FLOATS
        } else if self.f16_local && last < 512 && self.tiled_at(last) {
            true
        } else if self.tiled_at(last) && self.kv.v8() && self.kv8_fused {
            let nch = (last + 1).div_ceil(kv8::PV_CHUNK);
            nch * width <= Self::ATTN_OUT_FUSED_MAX_PART_FLOATS
        } else {
            false
        }
    }

    /// O-70: decode / verify attention through the fused single-pass kernel ([`fattn`]) wherever
    /// the tiled path would run with an f16 KV cache (int8 KV keeps its own kernels). NOT bitwise
    /// equal to the tiled path (chunk-local softmax, f16 accumulation per chunk only, f32 merge);
    /// thread-count invariant. Default off; `OXE_ATTN=fused` at construction.
    pub fn set_attn_fused(&mut self, on: bool) {
        self.attn_fused = on;
        if on {
            self.attn_tiled = true;
        }
    }

    pub fn attn_fused(&self) -> bool {
        self.attn_fused && (!self.kv.any8() || (self.kv == KvType::KV8 && self.kv8_fused))
    }

    /// O-70: positions per fused work item (multiple of 32 in [128, 4096]; `OXE_ATTN_FUSED_CH`,
    /// default 256). Changes the summation order (results), not correctness.
    pub fn set_attn_fused_chunk(&mut self, ch: usize) {
        self.attn_fused_ch = fattn::chunk_from(ch);
    }

    pub fn attn_fused_chunk(&self) -> usize {
        self.attn_fused_ch
    }

    /// O70-KEEP / O70-POLICY: fused cutoffs in padded n_kv: `any` for every run, `one_lane` for
    /// single-lane runs (`OXE_ATTN_FUSED_MIN_KV`, default [`ATTN_FUSED_MIN_KV`];
    /// `OXE_ATTN_FUSED_1LANE_MIN_KV`, default [`ATTN_FUSED_1LANE_MIN_KV`]). Below them the run
    /// takes the tiled (or per-head) path. Note: a 1-lane run and a verify lane at the same
    /// position are then different numerics classes between the two cutoffs (fused is batch
    /// invariant only among fused runs); `one_lane = any` restores that.
    pub fn set_attn_fused_min_kv(&mut self, any: usize, one_lane: usize) {
        self.attn_fused_min_kv = any;
        self.attn_fused_min_kv1 = one_lane;
    }

    pub fn attn_fused_min_kv(&self) -> (usize, usize) {
        (self.attn_fused_min_kv, self.attn_fused_min_kv1)
    }

    /// Whether a decode / verify run of `nl` lanes whose last position is `last` takes the fused
    /// attention (the same decision on every thread of the run).
    #[inline]
    fn fused_at(&self, last: usize, nl: usize) -> bool {
        if self.drafting_quest {
            return true;
        }
        if self.plan.desc.custom_attention() {
            return false;
        }
        if !self.attn_tiled || self.trace.is_some() {
            return false;
        }
        // The sparse scorer gates on the first position of the burst.
        if self.fast_max_mid_chunks > 0
            && fattn::sparse_enabled(
                last.saturating_sub(nl.saturating_sub(1)),
                self.fast_max_mid_chunks,
                ((last + 1).div_ceil(32) * 32).div_ceil(self.attn_fused_ch),
            )
            && (!self.kv.any8() || (self.kv == KvType::KV8 && self.kv8_fused))
        {
            return true;
        }
        if !self.attn_fused() {
            return false;
        }
        let nk = padded_n_kv(last, self.n_ctx);
        nk >= self.attn_fused_min_kv && (nl >= 2 || nk >= self.attn_fused_min_kv1)
    }

    /// PREFILL-LONG: the prefill attention kernel choice (see [`pfattn`]); takes effect at the
    /// next batched prefill (the scratch is rebuilt when its size changes). Default `OXE_PF_ATTN`.
    pub fn set_pf_attn(&mut self, mode: pfattn::PfAttn) {
        self.pf_attn = mode;
    }

    pub fn pf_attn(&self) -> pfattn::PfAttn {
        self.pf_attn
    }

    #[cfg(all(test, feature = "npu-prefill", target_arch = "aarch64"))]
    pub(crate) fn set_test_triple_moe(&mut self, enabled: bool) {
        self.npu_prefill.as_mut().unwrap().triple_moe = enabled;
    }

    /// Override `OXE_DUAL_MICROBATCH` for this engine instance (`None` reads env).
    #[cfg(feature = "npu-prefill")]
    pub fn set_dual_microbatch(&mut self, on: Option<bool>) {
        self.dual_microbatch = on;
    }

    /// PREFILL-POLICY: what `auto` resolves to; takes effect at the next batched prefill. Default
    /// `OXE_PF_ATTN_AUTO_MIN_KV` / `OXE_PF_ATTN_AUTO_KERNEL` over [`pfattn::PFA_AUTO_MIN_KV`].
    pub fn set_pf_auto(&mut self, auto: pfattn::AutoPolicy) {
        self.pf_auto = auto;
    }

    pub fn pf_auto(&self) -> pfattn::AutoPolicy {
        self.pf_auto
    }

    /// PREFILL-POLICY: the path this engine's batched prefill takes (mode and auto policy resolved
    /// at this n_ctx; tiled with int8 KV, a trace or the f32 reference). State identity and reports.
    pub fn pf_attn_path(&self) -> pfattn::PfPath {
        self.pf_path()
    }

    /// Whether this engine's batched prefill uses fa2 beyond [`pfattn::PFA_MIN_KV`] (fa2x included:
    /// same units, cutoffs and scratch).
    pub fn pf_attn_fa2(&self) -> bool {
        self.pf_fa2()
    }

    /// APPEND-PREFILL: the fa2x kernel parameters when the fa2 units run fa2x, else None.
    pub fn pf_attn_fa2x(&self) -> Option<pfattn::XParams> {
        self.pf_fa2x()
    }

    /// APPEND-PREFILL: fa2x kernel parameters (default `OXE_PF_FA2X_FOLD` / `OXE_PF_FA2X_CH`).
    pub fn set_pf_xparams(&mut self, xp: pfattn::XParams) {
        self.pf_xparams = xp;
    }

    /// v0.1.4 PFG: the pfg kernel parameters when the units beyond the cutoff run pfg, else None.
    pub fn pf_attn_pfg(&self) -> Option<pfattn::GParams> {
        self.pf_pfg()
    }

    /// v0.1.4 PFG: pfg kernel parameters (default `OXE_PF_PFG_FOLD` / `_CH` / `_TB` / `_MK`).
    pub fn set_pf_gparams(&mut self, gp: pfattn::GParams) {
        self.pf_gparams = gp;
    }

    /// v0.1.4 PFG: prefill attention units run per kernel since [`Engine::reset_pf_kernel_units`]
    /// (always counted, production builds included).
    pub fn pf_kernel_units(&self) -> prefill::PfKernelUnits {
        let mut u = [0u64; 4];
        for slot in &self.pf_kunits {
            for (x, a) in u.iter_mut().zip(slot.0.iter()) {
                *x += a.load(std::sync::atomic::Ordering::Relaxed);
            }
        }
        prefill::PfKernelUnits {
            tiled: u[0],
            fa2: u[1],
            fa2x: u[2],
            pfg: u[3],
        }
    }

    pub fn reset_pf_kernel_units(&self) {
        for slot in &self.pf_kunits {
            for a in slot.0.iter() {
                a.store(0, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    /// The prefill attention kernel past [`pfattn::PFA_MIN_KV`] this engine runs: "tiled", "fa2",
    /// "fa2x" or "pfg" (state identity, reports).
    pub fn pf_attn_kernel(&self) -> &'static str {
        self.pf_path().name()
    }

    /// THREADS-BY-PHASE (F34 / F106): threads of the prefill team that take attention-core units
    /// (0 = all, the default; values above the team size mean all). Bit-identical for any value.
    /// Default `OXE_PF_ATTN_THREADS`.
    pub fn set_pf_attn_threads(&mut self, n: usize) {
        self.pf_attn_threads = n;
    }

    pub fn pf_attn_threads(&self) -> usize {
        self.pf_attn_threads
    }

    /// LC-8 test hook: (address, bytes) of the f16 V^T cache region in the state arena.
    #[cfg(all(test, target_os = "linux"))]
    pub(crate) fn v_region(&self) -> (usize, usize) {
        (self.vcache.ptr_at(0) as usize, self.vcache.len * 2)
    }

    /// OD-2: decode / verify delta-net step through the fused 4-row kernel (bit-identical).
    /// Default on at construction (`OXE_DEC_FUSED_DN=0` = off).
    pub fn set_dec_fused_dn(&mut self, on: bool) {
        self.dec_fused_dn = on;
    }

    pub fn dec_fused_dn(&self) -> bool {
        self.dec_fused_dn
    }

    /// Only a pressure-selected, file-backed MiniCPM5 load uses routed reads.
    pub fn streams_experts(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.ws.info.hint_page != 0
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    /// L1-fused expert-parallel MoE decode (bit-identical, eliminates 1 barrier per MoE layer).
    /// Default on at construction (`OXE_MOE_FUSED=0` = off).
    pub fn set_moe_fused(&mut self, on: bool) {
        self.moe_fused = on;
    }

    pub fn moe_fused(&self) -> bool {
        self.moe_fused
    }

    /// OD-6b: lane GEMVs for verify runs of 2+ lanes ([`VL_MV`] | [`VL_HEAD`]) and for one-lane Q6_K
    /// GEMVs ([`VL_Q6K_ONE`]); bit-identical.
    /// Also selected by `OXE_VL=<mask>` at construction (default 0).
    pub fn set_verify_lane_kernels(&mut self, mask: u32) {
        self.dec_vl = mask;
    }

    pub fn verify_lane_kernels(&self) -> u32 {
        self.dec_vl
    }

    /// Decode cutoff for the tiled attention (padded n_kv; 0 = always tiled).
    pub fn set_attn_tiled_min_kv(&mut self, n_kv: usize) {
        self.attn_min_kv = n_kv;
    }

    pub fn attn_tiled_min_kv(&self) -> usize {
        self.attn_min_kv
    }

    /// Whether decode / prefill use the tiled attention.
    /// Turns the OXE_ATTN_STATS counters on (zeroed) or off (A/B and tests; the environment
    /// variable selects them at construction). Counting never changes a result.
    pub fn set_attn_stats(&mut self, on: bool) {
        self.att_stats = on.then(|| [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)]);
    }

    /// OXE_ATTN_STATS counters: (32-position probability blocks, all exactly zero, all < 2^-10).
    pub fn attn_stats(&self) -> Option<(u64, u64, u64)> {
        self.att_stats
            .as_ref()
            .map(|s| (s[0].load(Relaxed), s[1].load(Relaxed), s[2].load(Relaxed)))
    }
    /// Column stride of the decode attention scratch (n_ctx, or padded with OXE_DEC_ATTN_PAD=1).
    pub fn attn_col_stride(&self) -> usize {
        self.scratch.acs
    }
    pub fn attn_tiled(&self) -> bool {
        self.kv.any8() || (self.attn_tiled && self.trace.is_none())
    }

    /// KV cache element type (O-13).
    pub fn kv_type(&self) -> KvType {
        if self.tq4.is_some() {
            KvType::Tq4
        } else {
            self.kv
        }
    }

    /// Whether a decode / verify run whose last position is `last` with `n_lanes` lanes takes the
    /// tiled attention: always with an int8 KV cache (the per-head C path reads f16 only; cutoff 0).
    /// For multi-lane speculative verify (`n_lanes >= 2`) on high-GQA (`group >= 8`, e.g. MiniCPM5
    /// GQA=16) models with the default cutoff, drop the cutoff from 4096 to 1024 so tree/chain
    /// lanes share K/V reads across the group (100% bit-exact, +11-14% at 1K-2K context).
    #[inline]
    fn tiled_at_lanes(&self, last: usize, n_lanes: usize) -> bool {
        if self.plan.desc.custom_attention() {
            return false;
        }
        if self.kv.any8() {
            return true;
        }
        if !self.attn_tiled || self.trace.is_some() {
            return false;
        }
        let d = &self.plan.desc;
        if self.f16_local && self.attn_out_fused && n_lanes == 1 && last < 512 {
            return true;
        }
        let cutoff = if n_lanes >= 2
            && self.attn_min_kv == ATTN_TILED_MIN_KV
            && d.n_head_kv > 0
            && d.n_head / d.n_head_kv >= 8
        {
            1024
        } else {
            self.attn_min_kv
        };
        padded_n_kv(last, self.n_ctx) >= cutoff
    }

    #[inline]
    fn tiled_at(&self, last: usize) -> bool {
        self.tiled_at_lanes(last, 1)
    }

    /// Barriers per one-token step at the current position: the plan's, plus two inside each
    /// attention phase when the tiled path runs (n_kv >= the cutoff).
    #[expect(clippy::manual_is_multiple_of)]
    pub fn barriers_per_token(&self) -> usize {
        let n_att = self.plan.desc.n_attention();
        let last = self.pos();
        // O-70 fused: one barrier between the chunk items and the merge (its own cutoffs now)
        // fused int8 V: one more barrier before the chunk-ordered reduction
        let per = if self.fused_at(last, 1) {
            1
        } else if self.tiled_at(last) {
            2 + (self.kv.v8() && self.kv8_fused) as usize
        } else {
            0
        };
        let moe_saved = if self.moe_fused && self.trace.is_none() {
            let d = &self.plan.desc;
            let nt = self.plan.nthreads;
            // Hybrid Wave-1 + Wave-2 cooperative split (k > nt && k % nt != 0) uses 1 internal
            // barrier per MoE layer (net 0 barrier delta vs unfused, full 12-core balance).
            let streaming = self.streams_experts();
            if !self.cpm5_expert
                && !self.moe_placement[0]
                    .get()
                    .is_some_and(|p| p.n_l2_clusters > 1)
                && !streaming
                && d.n_expert_used > nt
                && d.n_expert_used % nt != 0
            {
                0
            } else {
                (0..d.n_layer).filter(|&il| !d.layer_is_dense(il)).count()
            }
        } else {
            0
        };
        let attn_out_saved = if self.can_fuse_attn_out(last) {
            n_att
        } else {
            0
        };
        self.plan.barriers_per_token() + per * n_att - moe_saved - attn_out_saved
    }

    /// Test hook: run the int8 decode attention through `f` (a straightforward f32 reference
    /// over the stored, dequantised K / V values) instead of the tiled kernels.
    /// Bench (`f32-reference` feature, `oxe fused-ref`): the f32-attention reference step over
    /// the stored KV. Takes precedence over the fused path while set.
    #[cfg(any(test, feature = "f32-reference"))]
    pub fn set_attn_ref(&mut self, f: Option<AttnRef>) {
        self.attn_ref = f;
    }

    /// Bench (`oxe fused-ref`): attention-output check on / off (see the `attn_check` field).
    #[cfg(any(test, feature = "f32-reference"))]
    pub fn set_attn_check(&mut self, on: bool) {
        self.attn_check = if on {
            Some(Mutex::new((0.0, 0.0)))
        } else {
            None
        };
    }

    /// (sum of squared errors, sum of squared reference values) since the last call; resets.
    #[cfg(any(test, feature = "f32-reference"))]
    pub fn take_attn_check(&self) -> Option<(f64, f64)> {
        self.attn_check
            .as_ref()
            .map(|m| std::mem::take(&mut *m.lock().unwrap()))
    }

    /// Tests: degrade the fused path by scaling its output by (1 + eps).
    #[cfg(test)]
    pub(crate) fn set_fused_degrade(&mut self, eps: f32) {
        self.fused_degrade = eps;
    }

    /// The stored K and V bytes of attention layer `ai` (MTP layer = the last) at positions
    /// < pos, in [kv head][position] order: Q8_0 rows in int8 mode, f16 K rows / V^T rows (each
    /// row's first pos elements) in f16 mode. For tests and debugging.
    pub fn kv_layer_bytes(&self, ai: usize) -> (Vec<u8>, Vec<u8>) {
        let d = &self.plan.desc;
        let (n, hd, rb) = (self.pos(), d.head_dim, kv8::row_bytes(d.head_dim));
        let mut k = Vec::new();
        let mut v = Vec::new();
        // SAFETY: between runs by the owner thread.
        unsafe {
            for h in 0..d.n_head_kv {
                if self.kv.k8() {
                    let at = ai * self.k8_len + h * self.n_ctx * rb;
                    k.extend_from_slice(self.kcache8.at(at..at + n * rb));
                } else {
                    let at = ai * d.n_head_kv * self.n_ctx * hd + h * self.n_ctx * hd;
                    k.extend(
                        self.kcache
                            .at(at..at + n * hd)
                            .iter()
                            .flat_map(|x| x.to_le_bytes()),
                    );
                }
                if self.kv.packed_v() {
                    let rb = self.kv.packed_v_bytes(hd);
                    let at = ai * self.v8_len + h * self.n_ctx * rb;
                    v.extend_from_slice(self.vcache8.at(at..at + n * rb));
                } else {
                    for j in 0..hd {
                        let at = self.vrow(ai, h * hd + j);
                        v.extend(
                            self.vcache
                                .at(at..at + n)
                                .iter()
                                .flat_map(|x| x.to_le_bytes()),
                        );
                    }
                }
            }
        }
        (k, v)
    }

    /// Stored K and V of positions [0, n) of one KV head as f32 ([position][dim] each): the
    /// dequantised Q8_0 rows (q * d) in int8 mode, the f16 values otherwise.
    pub fn kv_head_f32(&self, ai: usize, kvh: usize, n: usize) -> (Vec<f32>, Vec<f32>) {
        let d = &self.plan.desc;
        let (hd, rb) = (d.head_dim, kv8::row_bytes(d.head_dim));
        let mut k = vec![0f32; n * hd];
        let mut v = vec![0f32; n * hd];
        // SAFETY: rows < n are complete (between runs, or after the barrier that ends their writes).
        unsafe {
            for p in 0..n {
                if self.kv.k8() {
                    let at = ai * self.k8_len + (kvh * self.n_ctx + p) * rb;
                    kv8::deq_f32(
                        self.kcache8.at(at..at + rb),
                        hd,
                        &mut k[p * hd..(p + 1) * hd],
                    );
                } else {
                    let at = ai * d.n_head_kv * self.n_ctx * hd + (kvh * self.n_ctx + p) * hd;
                    for (o, &x) in k[p * hd..(p + 1) * hd]
                        .iter_mut()
                        .zip(self.kcache.at(at..at + hd).iter())
                    {
                        *o = kv8::h2f(x);
                    }
                }
                if self.kv.packed_v() {
                    let rb = self.kv.packed_v_bytes(hd);
                    let at = ai * self.v8_len + (kvh * self.n_ctx + p) * rb;
                    self.kv
                        .unpack_v(self.vcache8.at(at..at + rb), &mut v[p * hd..(p + 1) * hd]);
                }
            }
            if !self.kv.packed_v() {
                // f16 V^T: one contiguous row per dimension (read in storage order)
                for j in 0..hd {
                    let at = self.vrow(ai, kvh * hd + j);
                    for (p, &x) in self.vcache.at(at..at + n).iter().enumerate() {
                        v[p * hd + j] = kv8::h2f(x);
                    }
                }
            }
        }
        (k, v)
    }

    /// Byte offset of the Q8_0 K row (attention layer ai, KV head kvh, position p).
    #[inline]
    fn k8row(&self, ai: usize, kvh: usize, p: usize) -> usize {
        ai * self.k8_len + (kvh * self.n_ctx + p) * kv8::row_bytes(self.plan.desc.head_dim)
    }

    /// Byte offset of the packed V row (attention layer ai, KV head kvh, position p).
    #[inline]
    fn v8row(&self, ai: usize, kvh: usize, p: usize) -> usize {
        ai * self.v8_len + (kvh * self.n_ctx + p) * self.kv.packed_v_bytes(self.plan.desc.head_dim)
    }

    /// int8 V: quantise lane ln's raw V row of KV head kvh into the cache at `pos` (designated
    /// writer only; vraw complete after the AttnQkv barrier).
    #[inline(always)]
    fn store_v8_kv(&self, ln: usize, ai: usize, kvh: usize, pos: usize, vcache8: Raw<u8>) {
        let hd = self.plan.desc.head_dim;
        let rb = self.kv.packed_v_bytes(hd);
        let at = self.v8row(ai, kvh, pos);
        // SAFETY: vraw rows complete and read-only after the barrier; the designated writer of
        // (kvh, pos) is the only writer of that cache row and nobody reads it before the next barrier.
        unsafe {
            self.kv.pack_v(
                self.scratch.vraw.at(ln, kvh * hd..(kvh + 1) * hd),
                vcache8.at(at..at + rb),
            )
        };
    }

    fn store_v8(&self, ln: usize, ai: usize, kvh: usize, pos: usize) {
        self.store_v8_kv(ln, ai, kvh, pos, self.vcache8);
    }

    #[inline(always)]
    fn k8_from_kv(
        &self,
        ts: &mut ThreadState,
        kvh: usize,
        store: Option<usize>,
        kcache8: Raw<u8>,
        cache: &[f32],
    ) {
        let hd = self.plan.desc.head_dim;
        let rb = kv8::row_bytes(hd);
        let q = &mut ts.kq8[kvh * rb..(kvh + 1) * rb];
        let d = &self.plan.desc;
        if !kernels_sys::fused::rope_q80(&ts.kn, cache, d.n_rot, d.rope_neox, q) {
            apply_rope_inplace(&mut ts.kn, d.n_rot, cache, d.rope_neox);
            kv8::quant_row(&ts.kn, q);
        }
        if let Some(at) = store {
            // SAFETY: designated writer of this row; no reader before the next barrier.
            unsafe { kcache8.at(at..at + rb).copy_from_slice(q) };
        }
        kv8::deq_f32(q, hd, &mut ts.kn);
        ops::fp32_to_fp16(&ts.kn, &mut ts.k16[kvh * hd..(kvh + 1) * hd]);
    }

    /// Preserve the rotated float row for traces. All other consumers here
    /// read the rounded f16 cache row.
    fn rope_half(&self, x: &mut [f32], cache: &[f32], out: &mut [u16]) {
        let d = &self.plan.desc;
        if self.trace.is_some()
            || !kernels_sys::fused::rope_f16(x, cache, d.n_rot, d.rope_neox, out, None)
        {
            apply_rope_inplace(x, d.n_rot, cache, d.rope_neox);
            ops::fp32_to_fp16(x, out);
        }
    }

    /// Fused int8 kernels on / off (`OXE_KV8_FUSED`, read at construction): A/B and tests.
    pub fn set_kv8_fused(&mut self, on: bool) {
        self.kv8_fused = on;
    }

    /// Kernel of the fused int8 V . p (`OXE_KV8_PV`, read at construction): A/B and tests.
    pub fn set_kv8_pv(&mut self, mode: kv8::PvMode) {
        self.kv8_pv = mode;
    }

    /// Current position (number of tokens already in the state).
    pub fn pos(&self) -> usize {
        self.pos.load(Relaxed)
    }

    /// Tokens one `verify` run may carry.
    pub fn verify_lanes(&self) -> usize {
        self.n_slots
    }

    /// Safe width for the next speculative decode, including the root. Attention
    /// uses the last position for every lane. Bound the longest possible chain
    /// before drafting so even a narrower tree selects the plain step's kernel.
    pub fn speculative_lanes(&self) -> usize {
        self.speculative_lanes_at(self.pos(), self.verify_lanes())
    }

    /// Packed sequences have independent positions and lane budgets.
    pub fn speculative_lanes_at(&self, pos: usize, budget: usize) -> usize {
        let n = budget.min(MAX_LANES).min(self.n_ctx.saturating_sub(pos));
        fused_stable_width(pos, n, |last, lanes| self.fused_at(last, lanes))
    }

    /// Lanes one `mtp_run` may carry (0 without an MTP head).
    pub fn mtp_lanes(&self) -> usize {
        if self.mtp.is_some() {
            self.lanes
        } else {
            0
        }
    }

    #[inline]
    fn w(&self, id: Tid) -> &WeightRef {
        if id >= crate::mtp::MTP_TID_BASE {
            return self
                .mtp
                .as_ref()
                .and_then(|m| m.w.get(id))
                .expect("MTP tensor not loaded");
        }
        self.ws.refs[id].as_ref().expect("tensor not loaded")
    }

    #[inline]
    fn layer(&self, l: usize) -> &LayerTensors {
        if l < self.plan.layers.len() {
            &self.plan.layers[l]
        } else {
            &self
                .mtp
                .as_ref()
                .expect("MTP layer without an MTP head")
                .w
                .layer
        }
    }

    pub(crate) fn recent_peaks(&self, pos: usize) -> Option<[i32; 3]> {
        if !self.pld {
            return None;
        }
        let (root, peaks) = self.peaks.lock().unwrap().take()?;
        (pos > root && pos - root <= MAX_LANES).then_some(peaks)
    }

    fn clear_cpm5_draft(&self) {
        #[cfg(feature = "npu-device")]
        if let Some(d) = &self.cpm5_draft {
            if let Ok(mut ready) = d.ready.lock() {
                ready.take();
            }
        }
    }

    /// Forget everything (recurrent state, KV cache, position). Only V^T rows up to the
    /// high-water mark are zeroed (as a fresh cache, finite); K rows at or past the position
    /// are never weighted (the same invariant `restore_recurrent` relies on), so they are
    /// left as they are. A cold request no longer writes (and makes resident) the whole arena.
    pub fn reset(&self) {
        self.tq4_stale.store(true, Release);
        self.tq4_tainted.store(false, Release);
        self.clear_cpm5_draft();
        if self.pld {
            *self.peaks.lock().unwrap() = None;
        }
        self.fork_range.end.store(0, Relaxed);
        let hw = self.hw.swap(0, Relaxed).min(self.n_ctx);
        // SAFETY: called between runs by the owner thread.
        unsafe {
            self.conv_state.at(0..self.conv_state.len).fill(0.0);
            self.ssm_state.at(0..self.ssm_state.len).fill(0.0);
            if hw > 0 {
                // V^T rows are v_stride apart (n_ctx + OXE_KV_VPAD), not n_ctx
                for r in 0..self.vcache.len / self.v_stride {
                    self.vcache
                        .at(r * self.v_stride..r * self.v_stride + hw)
                        .fill(0);
                }
            }
            // int8 V rows (per position; empty in f16 mode): zero as a fresh cache
            clear_packed_v(
                self.vcache8.at(0..self.vcache8.len),
                self.kv.packed_v_bytes(self.plan.desc.head_dim),
                self.n_ctx,
                hw,
            );
        }
        self.pos.store(0, Relaxed);
        self.kv_gen.fetch_add(1, Release);
        self.invalidate_quest_from(0);
        self.cur_slot.store(0, Relaxed);
        self.pend[2].store(0, Relaxed);
        self.last_verify_drop_layer
            .store(self.plan.desc.n_layer, Relaxed);
    }

    fn slot_ranges(&self) -> (Range<usize>, Range<usize>) {
        let s = self.cur_slot.load(Relaxed);
        (
            s * self.conv_len_all..(s + 1) * self.conv_len_all,
            s * self.ssm_len_all..(s + 1) * self.ssm_len_all,
        )
    }

    /// Save the recurrent state (conv + delta-net S of every layer) and the position. The KV
    /// cache is not copied: attention only reads positions < pos, so restoring a snapshot is
    /// valid as long as KV positions below its `pos` were not rewritten since.
    /// (conv, ssm) element counts of a recurrent snapshot of this engine.
    pub fn recurrent_lens(&self) -> (usize, usize) {
        let (cr, sr) = self.slot_ranges();
        (cr.len(), sr.len())
    }

    pub fn save_recurrent(&self) -> RecurrentSnapshot {
        #[cfg(feature = "f32-reference")]
        assert!(
            self.f32_reference.is_none(),
            "f32 reference snapshots are unsupported"
        );
        let (cr, sr) = self.slot_ranges();
        // SAFETY: called between runs by the owner thread.
        unsafe {
            RecurrentSnapshot {
                pos: self.pos(),
                conv: self.conv_state.at(cr).to_vec(),
                ssm: self.ssm_state.at(sr).to_vec(),
            }
        }
    }

    /// CACHE-PERFECT P2b: write the LIVE recurrent state in the [`RecurrentSnapshot::write_to`]
    /// format without copying it first (the shutdown write's memory floor: no 63 MiB buffer).
    pub fn write_recurrent(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        let (cr, sr) = self.slot_ranges();
        for x in [self.pos(), cr.len(), sr.len()] {
            w.write_all(&(x as u64).to_le_bytes())?;
        }
        // SAFETY: called between runs by the owner thread; f32 slices viewed as bytes (LE target).
        unsafe {
            for v in [self.conv_state.at(cr), self.ssm_state.at(sr)] {
                w.write_all(std::slice::from_raw_parts(
                    v.as_ptr() as *const u8,
                    v.len() * 4,
                ))?;
            }
        }
        Ok(())
    }

    /// As [`Engine::save_recurrent`], reusing `old`'s buffers (an evicted checkpoint) so no
    /// 62.8 MiB allocation and page-fault pass is paid per checkpoint.
    pub fn save_recurrent_into(&self, old: RecurrentSnapshot) -> RecurrentSnapshot {
        #[cfg(feature = "f32-reference")]
        assert!(
            self.f32_reference.is_none(),
            "f32 reference snapshots are unsupported"
        );
        let (cr, sr) = self.slot_ranges();
        let RecurrentSnapshot {
            mut conv, mut ssm, ..
        } = old;
        conv.clear();
        ssm.clear();
        // SAFETY: called between runs by the owner thread.
        unsafe {
            conv.extend_from_slice(self.conv_state.at(cr));
            ssm.extend_from_slice(self.ssm_state.at(sr));
        }
        RecurrentSnapshot {
            pos: self.pos(),
            conv,
            ssm,
        }
    }

    /// Bytes [`Engine::write_state`] writes at the current position (capacity hint). Per
    /// position and attention layer: K and V rows of every KV head, f16 or Q8_0 by the KV type
    /// (LONG-CTX fix: int8 K engines counted no KV at all, so the prefix store's memory floor
    /// check saw a far too small entry).
    pub fn state_bytes(&self) -> usize {
        let d = &self.plan.desc;
        let rb = kv8::row_bytes(d.head_dim);
        let k = if self.kv.k8() { rb } else { 2 * d.head_dim };
        let v = if self.kv.packed_v() {
            self.kv.packed_v_bytes(d.head_dim)
        } else {
            2 * d.head_dim
        };
        self.n_att * d.n_head_kv * (k + v) * self.pos() + 4 * (self.conv_len_all + self.ssm_len_all)
    }

    /// LONG-CTX: the context-dependent memory this engine allocated (from its buffers; the
    /// per-thread and prefill parts by the same expressions as their allocation), for logs and
    /// admission. Equal to [`ctx_mem`] of the same configuration (tests).
    pub fn ctx_mem(&self) -> CtxMem {
        let d = &self.plan.desc;
        let ts = self.threads[0].get();
        // SAFETY: lengths only; thread 0's lane 0 state exists for every engine.
        let per_thread = unsafe {
            (*ts)
                .first()
                .map(|t| t.kq.len() * 4 + t.mask.len() * 4 + t.wp.len() * 4 + t.p16.len() * 2)
                .unwrap_or(0)
        };
        let rb = kv8::row_bytes(d.head_dim);
        let k = if self.kv.k8() { rb } else { 2 * d.head_dim };
        let v = if self.kv.packed_v() {
            self.kv.packed_v_bytes(d.head_dim)
        } else {
            2 * d.head_dim
        };
        CtxMem {
            n_ctx: self.n_ctx,
            kv: self.kcache.len * 2 + self.vcache.len * 2 + self.kcache8.len + self.vcache8.len,
            kv_per_pos: self.n_att * d.n_head_kv * (k + v),
            recurrent: (self.conv_state.len + self.ssm_state.len) * 4,
            decode_scratch: self.scratch.akq.len * 4
                + self.scratch.ap16.len * 2
                + self.scratch.vpart.len * 4,
            decode_per_thread: per_thread,
            prefill_per_thread: prefill::pf_ctx_bytes(
                d,
                self.n_ctx,
                prefill::att_tt_want(d, pf_tiles()),
                self.pf_path(),
            ),
        }
    }

    /// Anonymous rows already written are charged to this process. A
    /// private view of a shared prefix may need a fresh arena on reset.
    pub fn private_kv_positions(&self) -> usize {
        if self.shared_prefix {
            0
        } else {
            self.pos()
        }
    }

    /// Tiled decode/verify scratch written so far. These pages survive KV
    /// resets and rewinds. Prefill and fused attention use separate buffers.
    pub fn touched_decode_scratch_bytes(&self) -> usize {
        let d = &self.plan.desc;
        self.scratch
            .decode_hwm_pos
            .iter()
            .map(|lane| lane.touched_bytes(self.n_ctx, self.scratch.acs, d.n_head, d.head_dim))
            .sum()
    }

    /// Estimated prefill scratch bytes written and retained across calls,
    /// based on the furthest position reached in each scratch slot.
    pub fn retained_pf_scratch_bytes(&self) -> usize {
        let d = &self.plan.desc;
        let path = self.pf_path();
        self.pf
            .iter()
            .map(|slot| {
                slot.lock()
                    .unwrap()
                    .as_ref()
                    .map_or(0, |p| p.written_ctx_bytes(d, path))
            })
            .fold(0usize, usize::saturating_add)
    }

    /// Include alignment, lane buffers and fused attention partials omitted
    /// from CtxMem. The two mappings also contain KV and decode scratch.
    pub fn arena_bytes(&self) -> usize {
        self.scratch
            ._state
            .len()
            .saturating_add(self._kv_arena.len())
    }

    /// Attention layers with KV (the MTP layer included when the engine has one).
    pub fn n_att(&self) -> usize {
        self.n_att
    }

    /// Attention lanes (verify lanes, plus the MTP catch-up lanes of an MTP engine).
    pub fn lanes(&self) -> usize {
        self.lanes
    }

    /// Note that KV positions < `end` are (about to be) written.
    pub(crate) fn note_kv(&self, end: usize) {
        self.hw.fetch_max(end, Relaxed);
    }

    /// Zero V^T of the target's attention layers at positions [a, b) (finite, as a fresh cache).
    fn zero_v_kv(&self, a: usize, b: usize, vcache: Raw<u16>, vcache8: Raw<u8>) {
        if b <= a {
            return;
        }
        let d = &self.plan.desc;
        if self.kv.packed_v() {
            // int8 V rows (scale + quants) of the rejected positions
            let rb = self.kv.packed_v_bytes(d.head_dim);
            for ai in 0..d.n_attention() {
                for kvh in 0..d.n_head_kv {
                    let at = self.v8row(ai, kvh, a);
                    // SAFETY: between runs; rows of the main attention layers.
                    unsafe { vcache8.at(at..at + (b - a) * rb).fill(0) };
                }
            }
            return;
        }
        let rows = d.n_attention() * d.n_head_kv * d.head_dim;
        for r in 0..rows {
            // SAFETY: between runs; rows of the main attention layers.
            unsafe {
                vcache
                    .at(r * self.v_stride + a..r * self.v_stride + b)
                    .fill(0)
            };
        }
    }

    /// Zero V^T of the target's attention layers at positions [a, b) (finite, as a fresh cache).
    fn zero_v(&self, a: usize, b: usize) {
        self.zero_v_kv(a, b, self.vcache, self.vcache8);
    }

    /// Conservative estimate of physical RAM bytes an extra [`SlotKv`] will fault in for a
    /// sequence reaching `seq_tokens` total positions (`prompt + predicted`, clamped to `n_ctx`).
    pub fn estimate_slot_kv_bytes(&self, seq_tokens: usize) -> usize {
        let d = &self.plan.desc;
        let hd = d.head_dim;
        let kv_len = if self.kv.k8() {
            0
        } else {
            d.n_head_kv * self.n_ctx * hd
        };
        let fixed_bytes = self
            .n_slots
            .saturating_mul(self.conv_len_all.saturating_add(self.ssm_len_all))
            .saturating_mul(std::mem::size_of::<f32>());
        let kv_full_bytes = self.n_att.saturating_mul(
            kv_len
                .saturating_mul(std::mem::size_of::<u16>())
                .saturating_add(self.v_len.saturating_mul(std::mem::size_of::<u16>()))
                .saturating_add(self.k8_len)
                .saturating_add(self.v8_len),
        );
        let toks = seq_tokens.clamp(1, self.n_ctx.max(1));
        let kv_per_tok = kv_full_bytes.div_ceil(self.n_ctx.max(1));
        // Account for 4 KiB page-rounding across every (attention layer, KV head, K/V) slice.
        let page_cushion = self
            .n_att
            .saturating_mul(d.n_head_kv)
            .saturating_mul(2)
            .saturating_mul(4096);
        let demand_kv = kv_per_tok
            .saturating_mul(toks)
            .saturating_add(page_cushion)
            .min(kv_full_bytes);
        fixed_bytes.saturating_add(demand_kv)
    }

    /// Number of immutable rows backed by the same sealed image as the primary.
    pub fn shared_prefix_rows(&self, slot: &SlotKv) -> usize {
        self.fork_range.common(&slot.fork_range)
    }

    /// Force the cohort path in integration tests without mutating the
    /// process environment. Return the number of scans since the last reset.
    #[cfg(feature = "testkit")]
    pub fn test_cohort_scans(&mut self) -> usize {
        self.cohort = cohort::Mode::On;
        self.cohort_hits.swap(0, Relaxed)
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    pub fn fork_prefill(&mut self, _followers: usize) -> std::io::Result<(Vec<SlotKv>, usize)> {
        Err(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            "private KV snapshots unavailable",
        ))
    }

    /// Freeze just the initialized rows of a completed strict prefill. One sparse
    /// snapshot backs all B private mappings. Attention sees the ordinary
    /// contiguous layout (including V padding), so the reduction order is unchanged.
    /// No live mapping is replaced until every allocation and copy has succeeded.
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    pub fn fork_prefill(&mut self, followers: usize) -> std::io::Result<(Vec<SlotKv>, usize)> {
        use std::io::Error;
        let invalid = || Error::other("invalid prefill fork layout");
        // Resident decode retains bindings to the original KV arena.
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if self.mini.is_some() {
            return Err(invalid());
        }
        let pos = self.pos();
        let cur = self.cur_slot.load(Relaxed);
        if !(1..MAX_FORK_SLOTS).contains(&followers)
            || pos == 0
            || pos > self.n_ctx
            || cur >= self.n_slots
            || self.is_fast_mode()
            || self.hw.load(Relaxed) != pos
        {
            return Err(invalid());
        }
        // Prove the upper bounds of the shared serializer's index products
        // before it constructs any slices, including transposed and Q8 rows.
        let d = &self.plan.desc;
        let product = |dims: &[usize]| {
            dims.iter()
                .try_fold(1usize, |n, &x| n.checked_mul(x))
                .ok_or_else(invalid)
        };
        let heads = product(&[self.n_att, d.n_head_kv])?;
        let f16 = product(&[heads, self.n_ctx, d.head_dim])?;
        let packed = product(&[heads, self.n_ctx, kv8::row_bytes(d.head_dim)])?;
        if self.v_stride < self.n_ctx && !self.kv.packed_v()
            || (self.kv.k8() || self.kv.packed_v()) && !d.head_dim.is_multiple_of(kv8::QK)
            || self.kcache.len != if self.kv.k8() { 0 } else { f16 }
            || self.kcache8.len != if self.kv.k8() { packed } else { 0 }
            || self.vcache8.len
                != if self.kv.packed_v() {
                    product(&[heads, self.n_ctx, self.kv.packed_v_bytes(d.head_dim)])?
                } else {
                    0
                }
            || self.vcache.len
                != if self.kv.packed_v() {
                    0
                } else {
                    product(&[heads, d.head_dim, self.v_stride])?
                }
            || self.conv_state.len != product(&[self.n_slots, self.conv_len_all])?
            || self.ssm_state.len != product(&[self.n_slots, self.ssm_len_all])?
        {
            return Err(invalid());
        }
        let len = self._kv_arena.len();
        #[cfg(target_os = "linux")]
        use std::os::{fd::AsRawFd, unix::fs::FileExt};
        #[cfg(target_os = "linux")]
        let file = {
            use std::os::fd::FromRawFd;
            // SAFETY: static NUL-terminated name. File exclusively owns the returned fd.
            let fd = unsafe {
                libc::memfd_create(
                    c"oxe-prefix".as_ptr(),
                    libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
                )
            };
            if fd < 0 {
                return Err(Error::last_os_error());
            }
            // SAFETY: successful memfd_create above transferred a fresh descriptor.
            let file = unsafe { std::fs::File::from_raw_fd(fd) };
            file.set_len(u64::try_from(len).map_err(|_| invalid())?)?;
            file
        };
        // Build a sparse, zero-padded anonymous snapshot on Darwin. Copy
        // only initialized rows, never speculative or discarded tails.
        #[cfg(target_os = "macos")]
        let snapshot = Mapping::anon(len, false)?;
        let mut copied = 0usize;
        // Reuse the state serializer's exact layout walk. Preserve each row's
        // original arena offset instead of packing out the unused context.
        self.visit_state_rows(|bytes| {
            let off = (bytes.as_ptr() as usize)
                .checked_sub(self._kv_arena.base() as usize)
                .ok_or_else(invalid)?;
            if off.checked_add(bytes.len()).is_none_or(|end| end > len) {
                return Err(invalid());
            }
            #[cfg(target_os = "macos")]
            // SAFETY: disjoint fresh mapping and checked row bounds above.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    snapshot.base().add(off),
                    bytes.len(),
                );
            }
            #[cfg(target_os = "linux")]
            file.write_all_at(bytes, u64::try_from(off).map_err(|_| invalid())?)?;
            copied = copied.checked_add(bytes.len()).ok_or_else(invalid)?;
            Ok(())
        })?;
        #[cfg(target_os = "linux")]
        {
            // SAFETY: no writable shared mappings, valid fd. Prevent truncation/SIGBUS
            // and mutation even if a descriptor is reopened via /proc.
            let seals =
                libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;
            if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, seals) } < 0 {
                return Err(Error::last_os_error());
            }
        }
        let image = std::sync::Arc::new(());
        let mut slots = Vec::with_capacity(followers + 1);
        for _ in 0..=followers {
            let mut s = self.alloc_slot_kv().map_err(Error::other)?;
            if s._arena.len() != len {
                return Err(invalid());
            }
            #[cfg(target_os = "linux")]
            {
                // SAFETY: replace exactly this fresh, page-aligned, unexposed mapping.
                // Mapping retains sole munmap ownership. All Raw offsets are identical.
                let addr = unsafe {
                    libc::mmap(
                        s._arena.base().cast(),
                        len,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_FIXED | libc::MAP_PRIVATE,
                        file.as_raw_fd(),
                        0,
                    )
                };
                if addr == libc::MAP_FAILED {
                    return Err(Error::last_os_error());
                }
            }
            #[cfg(target_os = "macos")]
            {
                unsafe extern "C" {
                    fn mach_vm_copy(
                        task: libc::mach_port_t,
                        source: u64,
                        size: u64,
                        dest: u64,
                    ) -> i32;
                }
                // SAFETY: both private mmap regions cover len rounded to
                // native pages. Whole-page copies let Mach share pages
                // copy-on-write. Mapping keeps ownership of the destination.
                let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
                if page <= 0 {
                    return Err(invalid());
                }
                let size = len
                    .checked_next_multiple_of(page as usize)
                    .ok_or_else(invalid)?;
                // SAFETY: fresh, equally sized destination as checked above.
                #[allow(deprecated)] // libc still exposes the Mach task port accessor.
                let status = unsafe {
                    mach_vm_copy(
                        libc::mach_task_self(),
                        snapshot.base() as u64,
                        size as u64,
                        s._arena.base() as u64,
                    )
                };
                if status != 0 {
                    return Err(Error::other(format!("mach_vm_copy failed ({status})")));
                }
            }
            s.shared_prefix = true;
            s.fork_range = ForkRange {
                image: Some(image.clone()),
                end: AtomicUsize::new(pos),
            };
            s.pos = pos;
            s.hw = pos;
            s.cur_slot = cur;
            slots.push(s);
        }
        self.swap_slot_kv(&mut slots.pop().unwrap());
        Ok((slots, copied))
    }

    /// Drop a private file mapping before reuse. DONTNEED would restore file
    /// contents, and zero-filling every shared page would unnecessarily COW it.
    pub fn detach_prefix(&mut self) {
        if self.shared_prefix {
            if let Ok(mut fresh) = self.alloc_slot_kv() {
                self.swap_slot_kv(&mut fresh);
            }
        }
    }

    /// Allocate an independent [`SlotKv`] with the exact KV + recurrent layout of this engine,
    /// backed by demand-paged 4 KiB anonymous memory so untouched positions consume 0 physical RAM.
    pub fn alloc_slot_kv(&self) -> Result<SlotKv, String> {
        let d = &self.plan.desc;
        let hd = d.head_dim;
        let kv_len = if self.kv.k8() {
            0
        } else {
            d.n_head_kv * self.n_ctx * hd
        };
        let mut c = Carve { off: 0 };
        let conv_state = c.take::<f32>(self.n_slots * self.conv_len_all);
        let ssm_state = c.take::<f32>(self.n_slots * self.ssm_len_all);
        let kcache = c.take::<u16>(self.n_att * kv_len);
        let vcache = c.take::<u16>(self.n_att * self.v_len);
        let kcache8 = c.take::<u8>(self.n_att * self.k8_len);
        let vcache8 = c.take::<u8>(self.n_att * self.v8_len);
        let arena =
            Mapping::anon(c.off.max(64), false).map_err(|e| format!("slot kv arena: {e}"))?;
        // Keep extra batch slots 4 KiB demand-paged so short concurrent requests do not fault
        // 2 MiB transparent hugepages for untouched positions.
        advise_no_thp(&arena, 0, arena.len());
        Ok(SlotKv {
            fork_range: ForkRange::default(),
            shared_prefix: false,
            n_ctx: self.n_ctx,
            n_att: self.n_att,
            kv: self.kv,
            v_stride: self.v_stride,
            v_len: self.v_len,
            k8_len: self.k8_len,
            v8_len: self.v8_len,
            packed_v_row: self.kv.packed_v_bytes(hd),
            conv_len_all: self.conv_len_all,
            ssm_len_all: self.ssm_len_all,
            n_slots: self.n_slots,
            kcache: Raw::new(&arena, kcache.0, kcache.1),
            vcache: Raw::new(&arena, vcache.0, vcache.1),
            kcache8: Raw::new(&arena, kcache8.0, kcache8.1),
            vcache8: Raw::new(&arena, vcache8.0, vcache8.1),
            conv_state: Raw::new(&arena, conv_state.0, conv_state.1),
            ssm_state: Raw::new(&arena, ssm_state.0, ssm_state.1),
            _arena: arena,
            pos: 0,
            hw: 0,
            cur_slot: 0,
        })
    }

    #[inline]
    fn check_slot_compat(&self, slot: &SlotKv) {
        assert_eq!(slot.n_ctx, self.n_ctx, "SlotKv n_ctx mismatch");
        assert_eq!(slot.n_att, self.n_att, "SlotKv n_att mismatch");
        assert_eq!(slot.kv, self.kv, "SlotKv KvType mismatch");
        assert_eq!(slot.v_stride, self.v_stride, "SlotKv v_stride mismatch");
        assert_eq!(slot.v_len, self.v_len, "SlotKv v_len mismatch");
        assert_eq!(slot.k8_len, self.k8_len, "SlotKv k8_len mismatch");
        assert_eq!(slot.v8_len, self.v8_len, "SlotKv v8_len mismatch");
        assert_eq!(
            slot.conv_len_all, self.conv_len_all,
            "SlotKv conv_len_all mismatch"
        );
        assert_eq!(
            slot.ssm_len_all, self.ssm_len_all,
            "SlotKv ssm_len_all mismatch"
        );
        assert_eq!(slot.n_slots, self.n_slots, "SlotKv n_slots mismatch");
    }

    /// O(1) memory-safe swap of the engine's primary KV + recurrent arena with `slot` (0 bytes
    /// copied). Used to prefill or restore an independent slot through the exact `B=1` prefill
    /// path (CPU or Hexagon HMX NPU).
    pub fn swap_slot_kv(&mut self, slot: &mut SlotKv) {
        self.clear_cpm5_draft();
        self.check_slot_compat(slot);
        std::mem::swap(&mut self.fork_range, &mut slot.fork_range);
        std::mem::swap(&mut self.shared_prefix, &mut slot.shared_prefix);
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if let Some(backend) = &mut self.mini {
            backend.get_mut().unwrap().unbind();
        }
        std::mem::swap(&mut self._kv_arena, &mut slot._arena);
        std::mem::swap(&mut self.kcache, &mut slot.kcache);
        std::mem::swap(&mut self.vcache, &mut slot.vcache);
        std::mem::swap(&mut self.kcache8, &mut slot.kcache8);
        std::mem::swap(&mut self.vcache8, &mut slot.vcache8);
        std::mem::swap(&mut self.conv_state, &mut slot.conv_state);
        std::mem::swap(&mut self.ssm_state, &mut slot.ssm_state);
        let p = self.pos.swap(slot.pos, Relaxed);
        slot.pos = p;
        let h = self.hw.swap(slot.hw, Relaxed);
        slot.hw = h;
        let cs = self.cur_slot.swap(slot.cur_slot, Relaxed);
        slot.cur_slot = cs;
        self.pend[2].store(0, Relaxed);
        self.kv_gen.fetch_add(1, Release);
        self.invalidate_quest_from(0);
    }

    /// Temporarily run `f` with `slot` installed as the engine's active KV + recurrent state,
    /// always swapping back even if `f` unwinds.
    pub fn with_slot_kv<R>(&mut self, slot: &mut SlotKv, f: impl FnOnce(&mut Self) -> R) -> R {
        self.swap_slot_kv(slot);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(self)));
        self.swap_slot_kv(slot);
        match res {
            Ok(v) => v,
            Err(p) => std::panic::resume_unwind(p),
        }
    }

    #[inline]
    fn primary_kv_backing(&self) -> KvBacking {
        KvBacking {
            kcache: self.kcache,
            vcache: self.vcache,
            kcache8: self.kcache8,
            vcache8: self.vcache8,
            conv_state: self.conv_state,
            ssm_state: self.ssm_state,
            pos0: self.pos.load(Relaxed),
            cur_slot: self.cur_slot.load(Relaxed),
        }
    }

    /// Go back to a saved position (see [`Engine::save_recurrent`]). V^T entries at positions
    /// `>=` the snapshot's are zeroed: they get probability 0 in attention anyway, but zero
    /// keeps them finite, as a fresh cache is.
    pub fn restore_recurrent(&self, s: &RecurrentSnapshot) {
        self.clear_cpm5_draft();
        #[cfg(feature = "f32-reference")]
        assert!(
            self.f32_reference.is_none(),
            "f32 reference snapshots are unsupported"
        );
        let (cr, sr) = self.slot_ranges();
        assert!(
            s.conv.len() == cr.len() && s.ssm.len() == sr.len(),
            "snapshot from another model"
        );
        // SAFETY: called between runs by the owner thread.
        unsafe {
            self.conv_state.at(cr).copy_from_slice(&s.conv);
            self.ssm_state.at(sr).copy_from_slice(&s.ssm);
        }
        self.fork_range.end.fetch_min(s.pos, Relaxed);
        let cur = self.pos();
        if cur > s.pos {
            self.zero_v(s.pos, cur);
        }
        self.pos.store(s.pos, Relaxed);
        self.kv_gen.fetch_add(1, Release);
        self.invalidate_quest_from(s.pos);
        self.pend[2].store(0, Relaxed);
    }

    /// Shape of the persistent state ([`Engine::write_state`]): a state written by one engine
    /// can be read by another whose layout string is equal (n_ctx may differ).
    /// Element offset of V^T row `row` (= kv head * head_dim + dim) of attention layer `ai`.
    #[inline]
    fn vrow(&self, ai: usize, row: usize) -> usize {
        ai * self.v_len + row * self.v_stride
    }

    pub fn state_layout(&self) -> String {
        #[cfg(feature = "f32-reference")]
        if self.f32_reference.is_some() {
            return "private-f32-reference-no-state-ABI".into();
        }
        let d = &self.plan.desc;
        // f16: the string of every earlier build (existing prefix stores and session files stay
        // valid); int8 types name themselves (kv=k8|v8|kv8), so no file is read across types
        let mut kv = self.kv_type().state_tag();
        if self.cpm_decode {
            kv.push_str(if self.turbo_decode {
                " decode=turbo-oxq2h-v1"
            } else {
                " decode=fast-oxq2h-v1"
            })
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if let Some(backend) = &self.mini {
            let guard = backend.lock().unwrap();
            append_mini_metal_state_tag(&mut kv, guard.split_attention(), guard.pruned_routes());
        }
        if d.rope_attn_factor != 1. {
            kv.push_str(&format!(" rope_attn={}", d.rope_attn_factor));
        }
        if let Some(t) = &d.transformer {
            if self.plan.rope_factors[1..].iter().any(Option::is_some) {
                kv.push_str(if self.n_ctx > t.original_ctx {
                    " rope=long"
                } else {
                    " rope=short"
                });
            }
        }
        format!(
            "att={} kv_heads={} head_dim={} conv={} ssm={} {kv}",
            self.n_att, d.n_head_kv, d.head_dim, self.conv_len_all, self.ssm_len_all
        )
    }

    /// Write the sequence state of positions < pos to `w` (the prefix store): per attention
    /// layer (MTP layer included when the engine has one) K rows then V^T rows, f16 bits, then
    /// the recurrent state (conv, S) of the current slot, f32; all little-endian, raw.
    pub fn write_state(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        self.visit_state_rows(|bytes| w.write_all(bytes))
    }

    /// Visits live slices in-place, in the disk ABI order. Never stage or
    /// concatenate rows here: the fork also uses their in-arena addresses.
    fn visit_state_rows(
        &self,
        mut visit: impl FnMut(&[u8]) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        if self.tq4.is_some()
            || self.tq4_tainted.load(Acquire)
            || self.cpm_decode
            || self.moe_union_budget > 0
        {
            return Err(std::io::Error::other(
                "request-local fast KV is not exportable",
            ));
        }
        #[cfg(feature = "f32-reference")]
        if self.f32_reference.is_some() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "f32 reference has no parked-state ABI",
            ));
        }
        fn bytes<T>(s: &[T]) -> &[u8] {
            // SAFETY: plain-old-data slices (u16 / f32) viewed as bytes.
            unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
        }
        let d = &self.plan.desc;
        let (n, hd, kvw) = (self.pos(), d.head_dim, d.n_head_kv * d.head_dim);
        let kv_len = d.n_head_kv * self.n_ctx * hd;
        let rb = kv8::row_bytes(hd);
        let (cr, sr) = self.slot_ranges();
        // SAFETY: called between runs by the owner thread.
        unsafe {
            for ai in 0..self.n_att {
                for h in 0..d.n_head_kv {
                    if self.kv.k8() {
                        let at = self.k8row(ai, h, 0);
                        visit(self.kcache8.at(at..at + n * rb))?;
                    } else {
                        let at = ai * kv_len + h * self.n_ctx * hd;
                        visit(bytes(self.kcache.at(at..at + n * hd)))?;
                    }
                }
                if self.kv.packed_v() {
                    let rb = self.kv.packed_v_bytes(hd);
                    for h in 0..d.n_head_kv {
                        let at = self.v8row(ai, h, 0);
                        visit(self.vcache8.at(at..at + n * rb))?;
                    }
                } else {
                    for j in 0..kvw {
                        let at = self.vrow(ai, j);
                        visit(bytes(self.vcache.at(at..at + n)))?;
                    }
                }
            }
            visit(bytes(self.conv_state.at(cr)))?;
            visit(bytes(self.ssm_state.at(sr)))?;
        }
        Ok(())
    }

    /// CACHE-PERFECT P2: K / V rows of positions [a, b) only, per attention layer (MTP layer
    /// included) in [`Engine::write_state`]'s order (K rows per KV head, then V: V^T rows per
    /// (head, dim) for f16, Q8_0 rows per head for int8). A 256-position block of the state store.
    pub fn write_kv_rows(
        &self,
        a: usize,
        b: usize,
        w: &mut dyn std::io::Write,
    ) -> std::io::Result<()> {
        fn bytes<T>(s: &[T]) -> &[u8] {
            // SAFETY: plain-old-data slices (u16 / f32) viewed as bytes.
            unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
        }
        if self.tq4.is_some()
            || self.tq4_tainted.load(Acquire)
            || self.cpm_decode
            || self.moe_union_budget > 0
        {
            return Err(std::io::Error::other(
                "request-local fast KV is not exportable",
            ));
        }
        if a > b || b > self.pos() {
            return Err(std::io::Error::other("kv rows beyond the current position"));
        }
        let d = &self.plan.desc;
        let (n, hd, kvw) = (b - a, d.head_dim, d.n_head_kv * d.head_dim);
        let kv_len = d.n_head_kv * self.n_ctx * hd;
        let rb = kv8::row_bytes(hd);
        // SAFETY: called between runs by the owner thread; rows below pos.
        unsafe {
            for ai in 0..self.n_att {
                for h in 0..d.n_head_kv {
                    if self.kv.k8() {
                        let at = self.k8row(ai, h, a);
                        w.write_all(self.kcache8.at(at..at + n * rb))?;
                    } else {
                        let at = ai * kv_len + h * self.n_ctx * hd + a * hd;
                        w.write_all(bytes(self.kcache.at(at..at + n * hd)))?;
                    }
                }
                if self.kv.packed_v() {
                    let rb = self.kv.packed_v_bytes(hd);
                    for h in 0..d.n_head_kv {
                        let at = self.v8row(ai, h, a);
                        w.write_all(self.vcache8.at(at..at + n * rb))?;
                    }
                } else {
                    for j in 0..kvw {
                        let at = self.vrow(ai, j) + a;
                        w.write_all(bytes(self.vcache.at(at..at + n)))?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Read rows written by [`Engine::write_kv_rows`] for positions [a, b); the position does not
    /// change (a recurrent snapshot, [`Engine::restore_recurrent`], sets it after the rows).
    pub fn read_kv_rows(
        &self,
        a: usize,
        b: usize,
        r: &mut dyn std::io::Read,
    ) -> std::io::Result<()> {
        self.read_kv_layers(a, b, 0..self.n_att, r)
    }

    fn read_kv_layers(
        &self,
        a: usize,
        b: usize,
        layers: Range<usize>,
        r: &mut dyn std::io::Read,
    ) -> std::io::Result<()> {
        fn bytes<T>(s: &mut [T]) -> &mut [u8] {
            // SAFETY: plain-old-data slices (u16 / f32) viewed as bytes.
            unsafe {
                std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, std::mem::size_of_val(s))
            }
        }
        if a > b || b > self.n_ctx {
            return Err(std::io::Error::other("kv rows beyond the context"));
        }
        // rows < b may be written even if the read fails midway: reset must zero them (W4-4 d)
        self.fork_range.end.fetch_min(a, Relaxed);
        self.note_kv(b);
        self.kv_gen.fetch_add(1, Release);
        self.invalidate_quest_from(a);
        let d = &self.plan.desc;
        let (n, hd, kvw) = (b - a, d.head_dim, d.n_head_kv * d.head_dim);
        let kv_len = d.n_head_kv * self.n_ctx * hd;
        let rb = kv8::row_bytes(hd);
        // SAFETY: called between runs by the owner thread.
        unsafe {
            for ai in layers {
                for h in 0..d.n_head_kv {
                    if self.kv.k8() {
                        let at = self.k8row(ai, h, a);
                        r.read_exact(self.kcache8.at(at..at + n * rb))?;
                    } else {
                        let at = ai * kv_len + h * self.n_ctx * hd + a * hd;
                        r.read_exact(bytes(self.kcache.at(at..at + n * hd)))?;
                    }
                }
                if self.kv.packed_v() {
                    let rb = self.kv.packed_v_bytes(hd);
                    for h in 0..d.n_head_kv {
                        let at = self.v8row(ai, h, a);
                        r.read_exact(self.vcache8.at(at..at + n * rb))?;
                    }
                } else {
                    for j in 0..kvw {
                        let at = self.vrow(ai, j) + a;
                        r.read_exact(bytes(self.vcache.at(at..at + n)))?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Bytes [`Engine::write_kv_rows`] writes per position.
    pub fn kv_row_bytes(&self) -> usize {
        self.ctx_mem().kv_per_pos
    }

    /// Read a state written by [`Engine::write_state`] at `n_pos` positions (same
    /// [`Engine::state_layout`]); the position becomes `n_pos`. On error the state is
    /// undefined: reset the engine.
    pub fn read_state(&self, r: &mut dyn std::io::Read, n_pos: usize) -> std::io::Result<()> {
        #[cfg(feature = "f32-reference")]
        if self.f32_reference.is_some() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "f32 reference has no parked-state ABI",
            ));
        }
        fn bytes<T>(s: &mut [T]) -> &mut [u8] {
            // SAFETY: plain-old-data slices (u16 / f32) viewed as bytes.
            unsafe {
                std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, std::mem::size_of_val(s))
            }
        }
        if n_pos > self.n_ctx {
            return Err(std::io::Error::other("state longer than the context"));
        }
        // rows < n_pos may be written even if the read fails midway: reset must zero them (W4-4 d)
        self.fork_range.end.store(0, Relaxed);
        self.note_kv(n_pos);
        let d = &self.plan.desc;
        let (hd, kvw) = (d.head_dim, d.n_head_kv * d.head_dim);
        let kv_len = d.n_head_kv * self.n_ctx * hd;
        let rb = kv8::row_bytes(hd);
        let (cr, sr) = self.slot_ranges();
        let cur = self.pos();
        // SAFETY: called between runs by the owner thread.
        unsafe {
            for ai in 0..self.n_att {
                for h in 0..d.n_head_kv {
                    if self.kv.k8() {
                        let at = self.k8row(ai, h, 0);
                        r.read_exact(self.kcache8.at(at..at + n_pos * rb))?;
                    } else {
                        let at = ai * kv_len + h * self.n_ctx * hd;
                        r.read_exact(bytes(self.kcache.at(at..at + n_pos * hd)))?;
                    }
                }
                if self.kv.packed_v() {
                    let rb = self.kv.packed_v_bytes(hd);
                    for h in 0..d.n_head_kv {
                        let at = self.v8row(ai, h, 0);
                        r.read_exact(self.vcache8.at(at..at + n_pos * rb))?;
                    }
                } else {
                    for j in 0..kvw {
                        let at = self.vrow(ai, j);
                        r.read_exact(bytes(self.vcache.at(at..at + n_pos)))?;
                    }
                }
            }
            r.read_exact(bytes(self.conv_state.at(cr)))?;
            r.read_exact(bytes(self.ssm_state.at(sr)))?;
        }
        if cur > n_pos {
            self.zero_v(n_pos, cur);
        }
        self.note_kv(n_pos);
        self.pos.store(n_pos, Relaxed);
        self.kv_gen.fetch_add(1, Release);
        self.invalidate_quest_from(0);
        self.pend[2].store(0, Relaxed);
        Ok(())
    }

    /// Copy of the sequence state (KV of positions < pos, recurrent state of the current
    /// slot) in llama.cpp's state-file order (see [`StateDump`]).
    pub fn dump_state(&self) -> StateDump {
        #[cfg(feature = "f32-reference")]
        assert!(
            self.f32_reference.is_none(),
            "f32 reference cannot export rounded shadow KV"
        );
        let d = &self.plan.desc;
        let n_pos = self.pos();
        let hd = d.head_dim;
        let kvw = d.n_head_kv * hd;
        let kv_len = d.n_head_kv * self.n_ctx * hd;
        let conv_len = d.ssm_conv_kernel.saturating_sub(1) * d.ssm_conv_channels();
        let ssm_len = d.ssm_n_vheads * d.ssm_head_v_dim() * d.ssm_head_v_dim();
        let (cr, sr) = self.slot_ranges();
        // SAFETY: called between runs by the owner thread.
        unsafe {
            let kc = self.kcache.at(0..self.kcache.len);
            let vc = self.vcache.at(0..self.vcache.len);
            let mut k = Vec::new();
            let mut v = Vec::new();
            // int8 K / V parts are left empty here (see [`Engine::kv_layer_bytes`])
            for ai in 0..d.n_attention() {
                let mut kk = Vec::with_capacity(n_pos * kvw);
                for p in 0..n_pos {
                    for h in 0..d.n_head_kv {
                        if self.kv.k8() {
                            break;
                        }
                        let at = ai * kv_len + (h * self.n_ctx + p) * hd;
                        kk.extend_from_slice(&kc[at..at + hd]);
                    }
                }
                let mut vv = Vec::with_capacity(n_pos * kvw);
                for j in 0..kvw {
                    if self.kv.packed_v() {
                        break;
                    }
                    let at = self.vrow(ai, j);
                    vv.extend_from_slice(&vc[at..at + n_pos]);
                }
                k.push(kk);
                v.push(vv);
            }
            let cs = self.conv_state.at(cr);
            let ss = self.ssm_state.at(sr);
            let n_rec = d.n_recurrent();
            StateDump {
                n_pos,
                k,
                v,
                conv: (0..n_rec)
                    .map(|r| cs[r * conv_len..(r + 1) * conv_len].to_vec())
                    .collect(),
                ssm: (0..n_rec)
                    .map(|r| ss[r * ssm_len..(r + 1) * ssm_len].to_vec())
                    .collect(),
            }
        }
    }

    /// Mark one synchronous greedy server call as consuming only argmax,
    /// runner-up and watched candidates. While held, logits_lane is stale.
    /// The owned guard lets the driver borrow the engine again and restores
    /// exhaustive dispatch on every return, including speculative early exits.
    #[must_use]
    pub fn argmax_head_scope(&mut self) -> impl Drop + 'static {
        self.enter_argmax_scope()
    }

    fn enter_argmax_scope(&self) -> impl Drop + 'static {
        struct Scope(std::sync::Arc<AtomicUsize>);
        impl Drop for Scope {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Relaxed);
            }
        }
        self.argmax_scopes.fetch_add(1, Relaxed);
        Scope(self.argmax_scopes.clone())
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub fn mini_metal_active(&self) -> bool {
        self.mini.is_some()
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub fn install_mini_backend(
        &mut self,
        backend: Box<dyn MiniBackend + 'a>,
    ) -> Result<(), String> {
        let d = &self.plan.desc;
        let k = 28 * 256 * self.n_ctx;
        let v = 28 * 256 * self.v_stride;
        let base = self._kv_arena.base();
        if self.pos() != 0
            || self.shared_prefix
            || self.mtp.is_some()
            || self.trace.is_some()
            || d.arch != "minicpm5_moe"
            || self.kv != KvType::F16
            || self.n_att != 28
            || d.n_embd != 2048
            || d.n_vocab != 130560
            || !(1..=32768).contains(&self.n_ctx)
            || !(self.n_ctx..=65536).contains(&self.v_stride)
            || self.kcache.ptr.cast::<u8>() != base
            || self.vcache.ptr.cast::<u8>() != base.wrapping_add(k * 2)
            || !(2 * (k + v)).is_multiple_of(16384)
            || self.kcache.len != k
            || self.vcache.len != v
            || self._kv_arena.len() < 2 * (k + v)
            || !self.cfg.logits
            || self.scratch.logits.stride != 130560
            || self.scratch.hout.stride != 2048
            || !self.hidden_tap_layers().is_empty()
                && self.hidden_tap_layers() != [1, 7, 13, 19, 25]
        {
            return Err("unsupported MiniCPM5 resident decode layout".into());
        }
        self.mini = Some(std::sync::Mutex::new(backend));
        Ok(())
    }

    #[cfg_attr(
        not(all(target_os = "macos", target_arch = "aarch64")),
        allow(dead_code)
    )]
    #[inline]
    fn mini_verify_mode(&self, exact_copy: bool) -> (bool, u8) {
        if exact_copy {
            (false, 0)
        } else {
            (self.is_fast_mode(), self.mini_metal_k)
        }
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    /// Submit one bounded greedy command. Commit only its live prefix.
    /// A streaming consumer can shrink that commit before the next step.
    pub fn mini_chain(
        &mut self,
        token: u32,
        ticks: usize,
        stops: &[u32],
    ) -> Result<Option<Vec<u32>>, String> {
        let pos = self.pos();
        if self.mini.is_none()
            || self.is_fast_mode()
            || self.shared_prefix
            || !self.hidden_tap_layers().is_empty()
            || token >= 130560
            || !(1..=8).contains(&ticks)
            || ticks > self.n_ctx.saturating_sub(pos)
            || stops.len() > 16
        {
            return Ok(None);
        }
        let _head = self.argmax_head_scope();
        self.note_kv(pos + ticks);
        let mut state = [0; 11];
        if let Err(err) = self.mini_verify(Some((ticks, stops, &mut state)), &[token], None, true) {
            self.zero_v(pos, pos + ticks);
            return Err(err);
        }
        let count = state[1] as usize;
        if !(1..=ticks).contains(&count) || state[3..3 + count].iter().any(|&id| id >= 130560) {
            self.zero_v(pos, pos + ticks);
            return Err("invalid resident chain result".into());
        }
        self.pend[0].store(pos, Relaxed);
        self.pend[1].store(self.cur_slot.load(Relaxed), Relaxed);
        self.pend[2].store(ticks, Relaxed);
        self.pend[3].store(0, Relaxed);
        self.governor.pending.store(false, Relaxed);
        self.commit(count);
        Ok(Some(state[3..3 + count].to_vec()))
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn mini_verify(
        &self,
        chain: Option<(usize, &[u32], &mut [u32; 11])>,
        tokens: &[u32],
        tree: Option<&fattn::TreeSpec>,
        exact_copy: bool,
    ) -> Result<[u32; MAX_LANES], String> {
        let mut backend = self.mini.as_ref().unwrap().lock().unwrap();
        let n = tokens.len();
        let mut masks = [0; MAX_LANES];
        let mut pos_ids = [0; MAX_LANES];
        let base = self.pos();
        for (i, m) in masks[..n].iter_mut().enumerate() {
            pos_ids[i] = (base + tree.map_or(i, |t| t.depth[i] as usize)) as u32;
            *m = tree.map_or_else(|| u32::MAX >> (31 - i), |t| t.mask32[i]);
        }
        let bytes = 2 * (self.kcache.len + self.vcache.len);
        assert!(self._kv_arena.len() >= bytes && !self.shared_prefix);
        let stride = self.hidden_tap.stride();
        assert!(stride == 0 || self.hidden_tap_layers() == [1, 7, 13, 19, 25]);
        // SAFETY: as for CPU dispatch, no run overlaps this call. Slot swaps
        // preserve the checked plane layout. All outputs occupy disjoint lanes.
        let (kv, logits, taps, hidden) = unsafe {
            (
                std::slice::from_raw_parts_mut(self._kv_arena.base(), bytes),
                self.scratch.logits.raw.at(0..n * 130560),
                &mut (&mut *self.hidden_tap.lane_buf.get())[..n * stride],
                self.scratch.hout.raw.at(0..n * 2048),
            )
        };
        let greedy = self.argmax_scopes.load(Relaxed) != 0;
        let mut top = [[0; 4]; MAX_LANES];
        let (relaxed, routed_k) = self.mini_verify_mode(exact_copy);
        let chaining = chain.is_some();
        backend.run(MiniBurst {
            chain,
            exact_copy,
            relaxed,
            routed_k,
            slots: &mut [],
            top: greedy.then_some(&mut top[..n]),
            tokens,
            masks: &masks[..n],
            pos_ids: &pos_ids[..n],
            base,
            stride: self.v_stride,
            kv,
            logits,
            taps,
            hidden,
        })?;
        // Chain records are consumed directly. Neither the last speculative
        // hidden row nor its scores describe the committed stop position.
        if chaining {
            return Ok([u32::MAX; MAX_LANES]);
        }
        self.last_run_nthreads.store(1, Relaxed);
        self.last_verify_drop_layer.store(28, Relaxed);
        let mut out = [u32::MAX; MAX_LANES];
        for (ln, row) in logits.as_chunks::<130560>().0.iter().enumerate() {
            let (best, second) = if greedy {
                let [first, next, a, b] = top[ln];
                assert!(first < 130560 && next < 130560, "non-finite Metal logits");
                ((f32::from_bits(a), first), (f32::from_bits(b), next))
            } else {
                assert!(row.iter().all(|v| v.is_finite()));
                let mut best = (f32::NEG_INFINITY, u32::MAX);
                let mut second = best;
                head_top2(row, 0, &mut best, &mut second);
                (best, second)
            };
            out[ln] = best.1;
            // SAFETY: publish a single worker's top two after completion.
            unsafe {
                self.scratch
                    .argmax
                    .at(ln, 0..2)
                    .copy_from_slice(&[best, second]);
            }
        }
        if self.relax_delta > 0. {
            for (child, &token) in tokens.iter().enumerate().skip(1) {
                let parent = tree.map_or(child - 1, |t| t.parents[child] as usize);
                let score = if greedy {
                    mini_candidate_score(top[parent], token)
                } else {
                    logits[parent * 130560 + token as usize]
                };
                self.cand_val[child].store(score.to_bits(), Relaxed);
            }
        }
        Ok(out)
    }

    /// Lend a fresh KV arena to a synchronous prompt executor.
    /// Only completed, finite results advance the engine. A failed command
    /// can touch padded V rows used by CPU attention, so clear both planes.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub fn with_metal_prompt(
        &mut self,
        rows: usize,
        run: impl FnOnce(
            &Plan,
            &WeightStore,
            &mut [u8],
            &mut [f32],
            &mut [f32],
            usize,
            usize,
        ) -> Option<u32>,
    ) -> Option<u32> {
        let d = &self.plan.desc;
        if self.pos() != 0
            || self.shared_prefix
            || self.mtp.is_some()
            || self.trace.is_some()
            || !self.cfg.logits
            || !metal_prompt_rows(&d.arch, rows)
            || !(rows..=32768).contains(&self.n_ctx)
        {
            return None;
        }
        let base = self._kv_arena.base();
        let taps = self.hidden_tap_layers();
        let bytes = match (d.arch.as_str(), self.kv, self.n_att, d.n_embd, d.n_vocab) {
            ("nanbeige", KvType::KV8, 44, 3072, 166144)
                if taps.is_empty() || taps == [1, 10, 22, 32, 40] =>
            {
                let plane = 44 * 8 * 136 * self.n_ctx;
                if self.kcache8.ptr != base
                    || self.vcache8.ptr != base.wrapping_add(plane)
                    || self.kcache8.len != plane
                    || self.vcache8.len != plane
                {
                    return None;
                }
                2 * plane
            }
            ("minicpm5_moe", KvType::F16, 28, 2048, 130560)
                if taps.is_empty() || taps == [1, 7, 13, 19, 25] =>
            {
                if !(self.n_ctx..=65536).contains(&self.v_stride) {
                    return None;
                }
                let k = 28 * 256 * self.n_ctx;
                let v = 28 * 256 * self.v_stride;
                if self.kcache.ptr.cast::<u8>() != base
                    || self.vcache.ptr.cast::<u8>() != base.wrapping_add(k * 2)
                    || self.kcache.len != k
                    || self.vcache.len != v
                {
                    return None;
                }
                2 * (k + v)
            }
            _ => return None,
        };
        if self._kv_arena.len() < bytes {
            return None;
        }
        self.ws.select_streaming(false);
        self.note_kv(rows);
        // SAFETY: exclusive engine, no outstanding work. Both checked
        // planes belong to one mapping, disjoint from taps and logits.
        let (kv, logits, taps) = unsafe {
            if self.hidden_tap.is_active() {
                self.hidden_tap.resize_prefill(rows);
            }
            (
                std::slice::from_raw_parts_mut(base, bytes),
                self.scratch.logits.at(0, 0..d.n_vocab),
                &mut *self.hidden_tap.prefill_buf.get(),
            )
        };
        let winner = run(
            self.plan,
            self.ws,
            kv,
            logits,
            taps,
            self.n_ctx,
            self.v_stride,
        )
        .filter(|&t| (t as usize) < d.n_vocab && logits.iter().all(|v| v.is_finite()));
        if winner.is_some() {
            self.pos.store(rows, Relaxed);
            self.pend[2].store(0, Relaxed);
        } else {
            kv.fill(0);
        }
        winner
    }

    /// Replace the empty, primary KV mapping with a coherent Vulkan allocation.
    /// The mapping owns the graph, so slot swaps also move its lifetime.
    #[cfg(all(feature = "resident", target_os = "linux", target_arch = "aarch64"))]
    pub fn attach_spirv(&mut self, path: &std::path::Path) -> Result<(), String> {
        let d = &self.plan.desc;
        if self.pos() != 0
            || self.shared_prefix
            || self.mtp.is_some()
            || self.trace.is_some()
            || !self.cfg.logits
            || self.conv_state.len != 0
            || self.ssm_state.len != 0
            || !(128..=8192).contains(&self.n_ctx)
        {
            return Err("unsupported resident engine".into());
        }
        let base = self._kv_arena.base();
        let plane = match (d.arch.as_str(), self.kv, self.n_att, d.n_embd, d.n_vocab) {
            ("nanbeige", KvType::KV8, 44, 3072, 166144)
                if self.kcache8.ptr == base
                    && self.kcache8.len == 44 * 8 * 136 * self.n_ctx
                    && self.vcache8.len == self.kcache8.len
                    && self.vcache8.ptr == base.wrapping_add(self.kcache8.len) =>
            {
                self.kcache8.len
            }
            ("minicpm5_moe", KvType::F16, 28, 2048, 130560)
                if self.kcache.ptr.cast::<u8>() == base
                    && self.kcache.len == 28 * 256 * self.n_ctx
                    && self.vcache.len == 28 * 256 * self.v_stride
                    && self.vcache.ptr.cast::<u8>() == base.wrapping_add(self.kcache.len * 2) =>
            {
                self.kcache.len * 2
            }
            _ => return Err("requires Nanbeige KV8 or MiniCPM5 F16".into()),
        };
        let budget = crate::weights::mem_available_bytes()
            .ok_or("memory budget unavailable")?
            .saturating_sub(1536 << 20);
        let cache = crate::weights::cache_dir(None)?;
        if crate::weights::model_sha256_opt(path, &cache, false)? != self.ws.info.model_sha256 {
            return Err("Vulkan weights differ from CPU model".into());
        }
        let file = gguf::Gguf::open(path).map_err(|e| e.to_string())?;
        if file.header.architecture() != Some(d.arch.as_str()) {
            return Err("model mismatch".into());
        }
        let prompt = oxe_gpu::resident::Prompt::new(
            file,
            budget,
            self.n_ctx,
            self.v_stride,
            self.hidden_tap_layers(),
        )
        .map_err(|e| e.to_string())?;
        let mapped = Mapping::prompt(prompt)?;
        if mapped.len() != self._kv_arena.len() {
            return Err("incompatible KV size".into());
        }
        self.replace_prompt_arena(mapped, plane);
        self.discover_cpm5_sidecars(path);
        Ok(())
    }

    #[cfg(all(feature = "resident", target_os = "linux", target_arch = "aarch64"))]
    fn replace_prompt_arena(&mut self, mapped: Mapping, plane: usize) {
        evict_mapping(&self._kv_arena);
        self.kcache = Raw::new(&mapped, 0, self.kcache.len);
        self.vcache = Raw::new(&mapped, plane, self.vcache.len);
        self.kcache8 = Raw::new(&mapped, 0, self.kcache8.len);
        self.vcache8 = Raw::new(&mapped, plane, self.vcache8.len);
        self.conv_state = Raw::new(&mapped, 0, 0);
        self.ssm_state = Raw::new(&mapped, 0, 0);
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if let Some(backend) = &mut self.mini {
            backend.get_mut().unwrap().unbind();
        }
        self._kv_arena = mapped;
    }

    #[cfg(all(feature = "resident", target_os = "linux", target_arch = "aarch64"))]
    pub fn has_spirv(&self) -> bool {
        self._kv_arena.prompt.is_some() || self._kv_arena.dma.is_some()
    }

    /// Synchronous experimental prompt. Callers must taint the entire prefix.
    #[cfg(all(feature = "resident", target_os = "linux", target_arch = "aarch64"))]
    pub fn spirv_prompt(&mut self, tokens: &[u32]) -> Result<u32, String> {
        if self.pos() != 0
            || self.shared_prefix
            || !(128..=self.n_ctx.min(2560)).contains(&tokens.len())
        {
            return Err("invalid Vulkan prompt".into());
        }
        if let Some((_, path)) = &self._kv_arena.dma {
            self.attach_spirv(&path.clone())?;
        }
        let len = tokens.len() * self.hidden_tap.stride();
        let taps = self.hidden_tap.prefill_buf.get_mut();
        taps.resize(len, 0.);
        let bytes = self._kv_arena.len();
        let graph = self._kv_arena.prompt.as_mut().ok_or("missing graph")?;
        let result = graph.forward(tokens, taps).and_then(|values| {
            let mapped = graph
                .export_kv()?
                .map(|(fd, path)| Mapping::imported(fd, path, bytes))
                .transpose()?;
            Ok((values, mapped))
        });
        let values = match result {
            Ok((v, mapped)) => {
                if let Some(mapped) = mapped {
                    self.replace_prompt_arena(mapped, self.kcache.len * 2);
                }
                v
            }
            Err(e) => {
                // SAFETY: exclusive engine, synchronous graph. Clear padded V
                // as well as K before another request can use this mapping.
                unsafe { self._kv_arena.base().write_bytes(0, self._kv_arena.len()) };
                return Err(e.to_string());
            }
        };
        let winner = values
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
            .unwrap()
            .0;
        // SAFETY: exclusive engine and validated logit shape.
        unsafe {
            self.scratch
                .logits
                .at(0, 0..self.plan.desc.n_vocab)
                .copy_from_slice(&values);
        }
        self.note_kv(tokens.len());
        self.pos.store(tokens.len(), Relaxed);
        self.pend[2].store(0, Relaxed);
        Ok(winner as u32)
    }

    /// Full logits of the last step (lane 0; empty unless `cfg.logits`).
    pub fn logits(&self) -> &[f32] {
        self.logits_lane(0)
    }

    /// Full logits of lane `ln` of the last run.
    pub fn logits_lane(&self, ln: usize) -> &[f32] {
        // SAFETY: read between runs.
        unsafe {
            self.scratch.logits.at(
                ln,
                0..if self.cfg.logits {
                    self.plan.desc.n_vocab
                } else {
                    0
                },
            )
        }
    }

    /// Normalised final hidden state (`h_nextn`) of lane `ln` of the last run: the target's
    /// output_norm(x) after a step/verify, the MTP's shared_head_norm(x) after an MTP run.
    pub fn hidden(&self, ln: usize) -> &[f32] {
        // SAFETY: read between runs.
        unsafe { self.scratch.hout.at(ln, 0..self.plan.desc.n_embd) }
    }

    /// Read-only access to the target model's weight store (used by shared-embedding/head drafters
    /// such as DSpark).
    pub fn weights(&self) -> &'a WeightStore {
        self.ws
    }

    /// Whether this engine can host exclusive `OXS2` L8/L10 advisory taps.
    /// Fixed-tap resident backends (such as MiniCPM5 Metal) must be rejected.
    pub fn supports_advisory_taps(&self) -> bool {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if self.mini.is_some() {
            return false;
        }
        self.plan.desc.n_layer > 10 && self.hidden_tap_layers().is_empty()
    }

    pub fn enable_calibration(&mut self) {
        self.calibration = Some(std::sync::Mutex::new(vec![
            hydra::LayerCost::default();
            self.plan.desc.n_layer
        ]));
    }
    pub fn hydra_slope_us(&self) -> Option<f64> {
        let layers = self
            .calibration
            .as_ref()?
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        layers
            .iter()
            .map(|c| {
                if c.samples() >= 8 {
                    c.marginal_us()
                } else {
                    None
                }
            })
            .sum()
    }
    pub fn layer_costs(&self) -> Option<Vec<hydra::LayerCost>> {
        self.calibration
            .as_ref()
            .map(|c| c.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }
    pub fn prefetch_forecast(&self, layer: usize, ids: &[u16]) {
        #[cfg(target_os = "linux")]
        if layer < self.plan.desc.n_layer
            && matches!(self.layer(layer).ffn, crate::plan::Ffn::Moe(_))
        {
            for &id in ids {
                self.hint_routed_expert(layer, id as usize);
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = (layer, ids);
    }
    /// Configure the optional multi-layer hidden-state tap (0-based post-layer residual `x2`
    /// indices, in output concatenation order). On looped transformers (`num_loops >= 2`, e.g.
    /// `Arch::Nanbeige`), indices are unrolled layer indices `loop_idx * n_blocks + block_idx`
    /// in `0..d.n_layer` (e.g. `[1, 10, 22, 32, 40]` for `Nanbeige4.3-3B-Dflash2`), captured
    /// identically across `prefill`, `step`, `verify`, and `verify_tree` before any inter-loop
    /// `output_norm`. Pass `&[]` to disable with zero runtime overhead.
    pub fn set_hidden_tap(&mut self, layers: &[usize]) {
        self.hidden_tap.set(layers, self.lanes);
    }

    /// Map `(loop_idx, block_idx)` to the unrolled layer index `loop_idx * n_blocks + block_idx`
    /// used by [`Engine::set_hidden_tap`] on looped transformers (`num_loops >= 2`).
    #[inline]
    pub fn unrolled_layer_index(&self, loop_idx: usize, block_idx: usize) -> usize {
        let d = &self.plan.desc;
        assert!(
            loop_idx < d.num_loops && block_idx < d.n_blocks,
            "loop_idx={loop_idx} (num_loops={}) block_idx={block_idx} (n_blocks={})",
            d.num_loops,
            d.n_blocks
        );
        loop_idx * d.n_blocks + block_idx
    }

    /// Currently configured 0-based tapped layer indices.
    pub fn hidden_tap_layers(&self) -> &[usize] {
        &self.hidden_tap.layers
    }

    /// Concatenated tapped hidden states `[n_taps * n_embd]` of lane `ln` from the last
    /// `step` or `verify` call.
    pub fn tapped_lane(&self, ln: usize) -> &[f32] {
        let stride = self.hidden_tap.stride();
        assert!(ln < self.lanes && stride > 0);
        // SAFETY: last decode/verify run is complete.
        let buf = unsafe { &*self.hidden_tap.lane_buf.get() };
        &buf[ln * stride..(ln + 1) * stride]
    }

    /// Concatenated tapped hidden states `[n_tok * n_taps * n_embd]` from the last batched
    /// `prefill` / `prefill_ext` / `prefill_state_only` call.
    pub fn tapped_prefill(&self) -> &[f32] {
        // SAFETY: last prefill run is complete.
        unsafe { &*self.hidden_tap.prefill_buf.get() }
    }

    fn add_bias(&self, l: usize, projection: usize, start: usize, row: &mut [f32]) {
        if let Some(id) = self.plan.biases.get(l).and_then(|ids| ids[projection]) {
            let bias = self.ws.get(id).f32_slice();
            for (x, b) in row.iter_mut().zip(&bias[start..]) {
                *x += b;
            }
        }
    }

    fn transformer_rope(&self, pos: usize, local: bool, out: &mut [f32]) {
        let d = &self.plan.desc;
        let Some(t) = &d.transformer else { return };
        let [freq, short, long] = self.plan.rope_factors;
        let factors = freq
            .or(if self.n_ctx > t.original_ctx {
                long
            } else {
                short
            })
            .map(|id| self.ws.get(id).f32_slice());
        let base = if local {
            t.local_base
        } else {
            d.rope_freq_base
        };
        let mut theta = pos as f32;
        let step = base.powf(-2. / d.n_rot as f32);
        let corr = |beta: f32| {
            d.n_rot as f32 * (t.original_ctx as f32 / (beta * std::f32::consts::TAU)).ln()
                / (2. * base.ln())
        };
        let lo = corr(32.).floor().max(0.);
        let hi = corr(1.).ceil().min((d.n_rot - 1) as f32);
        for (i, pair) in out[..d.n_rot].as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let mut angle = theta / factors.map_or(1., |f| f[i]);
            let mut magnitude = 1.;
            if !local || d.arch != "gemma3" {
                match t.scaling.as_str() {
                    "linear" => angle /= t.factor,
                    "llama3" if freq.is_none() => {
                        let cycles =
                            t.original_ctx as f32 * step.powi(i as i32) / std::f32::consts::TAU;
                        let mix = ((cycles - 1.) / 3.).clamp(0., 1.);
                        angle *= mix + (1. - mix) / t.factor;
                    }
                    "yarn" => {
                        let mix = ((i as f32 - lo) / (hi - lo).max(0.001)).clamp(0., 1.);
                        angle *= 1. - mix + mix / t.factor;
                        magnitude += 0.1 * t.factor.ln();
                    }
                    _ => {}
                }
            }
            magnitude *= d.rope_attn_factor;
            pair[0] = angle.cos() * magnitude;
            pair[1] = angle.sin() * magnitude;
            theta *= step;
        }
    }

    fn rope_init(&self, ln: usize, pos: usize) {
        let d = &self.plan.desc;
        if d.transformer.is_some() {
            // SAFETY: before dispatch, each Gemma lane reserves two head-sized caches.
            unsafe {
                self.transformer_rope(pos, false, self.scratch.rope.at(ln, 0..d.head_dim));
                if d.is_gemma() {
                    self.transformer_rope(
                        pos,
                        true,
                        self.scratch.rope.at(ln, d.head_dim..2 * d.head_dim),
                    );
                }
            }
            return;
        }
        // SAFETY: no run in flight; lane ln's rope cache of head_dim floats.
        unsafe {
            ffi::oxe_mrope_cache_init(
                pos as i64,
                d.rope_sections.as_ptr(),
                d.is_imrope as i32,
                d.n_rot as i32,
                d.n_rot as i64,
                d.rope_freq_base,
                1.0,
                0.0,
                d.rope_attn_factor,
                32.0,
                1.0,
                d.n_ctx_train as i32,
                0,
                self.scratch.rope.ptr_at(ln, 0),
            );
        }
    }

    pub fn gather_argmax_val(&self, ln: usize) -> (u32, f32) {
        let (id, v1, _) = self.gather_argmax_top2(ln);
        (id, v1)
    }

    /// Gather global `(best_id, best_val, second_val)` across all worker threads for lane `ln`
    /// from the 0-byte-overhead `self.scratch.argmax` slots (`t*16` = best1, `t*16+1` = best2).
    pub fn gather_argmax_top2(&self, ln: usize) -> (u32, f32, f32) {
        let nt = self.last_run_nthreads.load(Relaxed);
        // SAFETY: all writers finished (join barrier).
        let am = unsafe { self.scratch.argmax.at(ln, 0..nt * 16) };
        // Tile ownership can vary. Resolve ties by token ID across workers.
        // Nothing above -inf (all -inf or NaN) -> row 0,
        // as sampling::argmax
        let mut best1 = (f32::NEG_INFINITY, u32::MAX);
        let mut best2 = f32::NEG_INFINITY;
        for t in 0..nt {
            let v1 = am[t * 16];
            let v2 = am[t * 16 + 1];
            if v1.1 != u32::MAX {
                if v1.0 > best1.0 || (v1.0 == best1.0 && v1.1 < best1.1) {
                    if best1.0 > best2 {
                        best2 = best1.0;
                    }
                    best1 = v1;
                } else if v1.0 > best2 {
                    best2 = v1.0;
                }
            }
            if v2.1 != u32::MAX && v2.0 > best2 {
                best2 = v2.0;
            }
        }
        if best1.1 == u32::MAX {
            (0, f32::NEG_INFINITY, f32::NEG_INFINITY)
        } else {
            (best1.1, best1.0, best2)
        }
    }

    fn gather_argmax(&self, ln: usize) -> u32 {
        self.gather_argmax_val(ln).0
    }

    /// Run only Loop 1 (`0..n_blocks`) for one token at `pos` on a looped transformer
    /// (`num_loops >= 2`, e.g. `Arch::Nanbeige`), optionally computing `output_norm` + `output.weight`
    /// when `with_head` is true. Leaves Loop-1 KV populated at `pos` and `self.scratch.x2` holding the
    /// exact post-Loop-1 hidden state without advancing `self.pos`.
    fn decode_loop1_only<P: Team + ?Sized>(&self, pool: &P, token: u32, with_head: bool) -> u32 {
        let d = &self.plan.desc;
        assert!(
            d.num_loops >= 2,
            "decode_loop1_logits requires a looped architecture (num_loops >= 2, got {})",
            d.num_loops
        );
        let phases = self.phases_for_pool(pool);
        let pos = self.pos.load(Relaxed);
        assert!(pos < self.n_ctx, "context full ({} positions)", self.n_ctx);
        self.note_kv(pos + 1);
        self.sync_quest_index_if_fast(pos);
        self.rope_init(0, pos);
        let toks = [token];
        let run = Run {
            phases,
            toks: &toks,
            pos0: pos,
            head_mask: u32::from(with_head),
            head_norm: self.plan.out_norm,
            mtp: false,
            seed: false,
            tree: None,
            active_lanes: AtomicUsize::new(1),
            drop_layer: AtomicUsize::new(self.plan.desc.n_layer),
            survivals: None,
            start_at_layer: None,
            stop_after_layer: Some(d.n_blocks - 1),
            lane_offset: 0,
            union_budget: 0,
            replay_router: false,
            exact_copy: false,
            relaxed_head: true,
            multi_slot: None,
        };
        self.dispatch_run(pool, &run);
        if with_head {
            self.gather_argmax(0)
        } else {
            u32::MAX
        }
    }

    /// Run only Loop 1 (`0..n_blocks`) + `output_norm` + `output.weight` for one token at `pos`
    /// on a looped transformer (`num_loops >= 2`, e.g. `Arch::Nanbeige`), returning the Loop-1
    /// argmax token (and populating `self.logits()` if enabled) without advancing `self.pos`.
    /// Uses ZERO extra RAM beyond the model's existing weights and KV cache.
    pub fn decode_loop1_logits<P: Team + ?Sized>(&self, pool: &P, token: u32) -> u32 {
        self.decode_loop1_only(pool, token, true)
    }

    /// Loop-1 Zero-RAM Self-Speculative Draft helper for looped transformers (`Arch::Nanbeige`):
    /// autoregressively proposes `max_draft` draft tokens using only Loop 1 (`0..n_blocks`, 2x
    /// faster, 0 extra RAM), then restores `pos` and zeroes the tentative Loop-1 draft V slots so
    /// a subsequent full 2-loop `verify(&[token0, d0, d1, ...])` + `commit(accepted)` produces
    /// 100% bit-identical output to sequential full-loop `step()`.
    pub fn draft_loop1_self_spec<P: Team + ?Sized>(
        &self,
        pool: &P,
        token0: u32,
        max_draft: usize,
    ) -> Vec<u32> {
        let d = &self.plan.desc;
        assert!(
            d.num_loops >= 2,
            "draft_loop1_self_spec requires a looped architecture (num_loops >= 2)"
        );
        let pos0 = self.pos.load(Relaxed);
        let max_k = max_draft.min(self.n_ctx.saturating_sub(pos0 + 1));
        let mut drafts = Vec::with_capacity(max_k);
        let mut cur_tok = token0;
        for step in 0..max_k {
            self.pos.store(pos0 + step, Relaxed);
            let next_tok = self.decode_loop1_logits(pool, cur_tok);
            drafts.push(next_tok);
            cur_tok = next_tok;
        }
        self.pos.store(pos0, Relaxed);
        if max_k > 0 {
            self.zero_v(pos0, pos0 + max_k);
        }
        drafts
    }

    /// **Loop-1-Cached Self-Speculation** draft step for looped transformers (`Arch::Nanbeige`):
    /// proposes up to `max_draft` tokens using Loop 1 (`0..n_blocks`), **retaining** Loop-1 KV at
    /// `pos0..pos0+1+k` and saving post-Loop-1 hidden states `x_loop1[0..=k]` into `x_loop1_out`
    /// (`(1 + k) * n_embd` floats). The last draft token skips `output.weight` (`with_head = false`).
    ///
    /// Must be followed immediately by [`Engine::verify_loop2_only`] + [`Engine::commit`], which
    /// skips all `n_blocks` Loop-1 layers during verification and rewinds rejected Loop-1 + Loop-2
    /// KV slots `>= pos0 + accepted`, producing 100% bit-identical output and KV state to plain
    /// sequential `step()`.
    pub fn draft_loop1_cached<P: Team + ?Sized>(
        &self,
        pool: &P,
        token0: u32,
        max_draft: usize,
        x_loop1_out: &mut Vec<f32>,
    ) -> Vec<u32> {
        let d = &self.plan.desc;
        assert!(
            d.num_loops >= 2,
            "draft_loop1_cached requires a looped architecture (num_loops >= 2)"
        );
        let pos0 = self.pos.load(Relaxed);
        let max_k = max_draft
            .min(self.n_ctx.saturating_sub(pos0 + 1))
            .min(self.n_slots.saturating_sub(1));
        let ne = d.n_embd;
        x_loop1_out.resize((1 + max_k) * ne, 0.0);
        let mut drafts = Vec::with_capacity(max_k);
        let mut cur_tok = token0;
        for step in 0..max_k {
            self.pos.store(pos0 + step, Relaxed);
            let next_tok = self.decode_loop1_only(pool, cur_tok, true);
            // SAFETY: thread_run finished; lane 0 x2 holds exact post-Loop-1 hidden state.
            let h = unsafe { self.scratch.x2.at(0, 0..ne) };
            x_loop1_out[step * ne..(step + 1) * ne].copy_from_slice(h);
            drafts.push(next_tok);
            cur_tok = next_tok;
        }
        // Final lane `max_k`: compute Loop-1 KV and post-Loop-1 hidden state without Head GEMV.
        self.pos.store(pos0 + max_k, Relaxed);
        let _ = self.decode_loop1_only(pool, cur_tok, false);
        // SAFETY: thread_run finished; lane 0 x2 holds exact post-Loop-1 hidden state.
        let h_last = unsafe { self.scratch.x2.at(0, 0..ne) };
        x_loop1_out[max_k * ne..(max_k + 1) * ne].copy_from_slice(h_last);
        self.pos.store(pos0, Relaxed);
        drafts
    }

    /// **v0.5.11 Cascaded Split-Loop Verify — Stage 1 (`Arch::Nanbeige`)**:
    /// runs Loop 1 (`0..n_blocks`) across `tokens` (linear or tree `tree: Option<&[i32]>`) plus
    /// Loop-1 `output_norm` + `output.weight` `Head`, leaving Loop-1 KV populated at
    /// `pos0..pos0+n` and saving exact post-Loop-1 hidden states `x2[0..n]` into `x_loop1_out`
    /// (`n * n_embd` floats). Does not advance `self.pos`.
    ///
    /// Returns per-lane `(argmax_L1, max_val_L1, second_val_L1, cand_val_L1)` where `cand_val_L1`
    /// for child lane `ln >= 1` is `logits_L1[parent(ln)][tokens[ln]]` (and `-inf` for lane `0`).
    /// Follow with optional [`Engine::compact_loop1_kv`] (if pruning dead suffix lanes) +
    /// [`Engine::verify_loop2_only`] + [`Engine::commit_tree`] / [`Engine::commit`].
    pub fn verify_loop1_cached<P: Team + ?Sized>(
        &self,
        pool: &P,
        tokens: &[u32],
        tree: Option<&[i32]>,
        x_loop1_out: &mut Vec<f32>,
    ) -> [(u32, f32, f32, f32); MAX_LANES] {
        #[cfg(feature = "f32-reference")]
        assert!(
            self.f32_reference.is_none(),
            "f32 reference uses sequential prefill/step, not quantized verify"
        );
        let d = &self.plan.desc;
        assert!(
            d.num_loops >= 2,
            "verify_loop1_cached requires a looped architecture (num_loops >= 2)"
        );
        let phases = self.phases_for_pool(pool);
        let n = tokens.len();
        assert!(
            n >= 1 && n <= self.n_slots,
            "verify_loop1_cached of {n} tokens (engine has {} lanes)",
            self.n_slots
        );
        let spec = if let Some(p) = tree {
            assert_eq!(
                p.len(),
                n,
                "verify_loop1_cached tree len {} != tokens len {n}",
                p.len()
            );
            let s = fattn::TreeSpec::from_parents(p).expect("invalid verify_loop1_cached tree");
            if !s.is_all_linear() {
                assert_eq!(
                    d.n_recurrent(),
                    0,
                    "branching verify_loop1_cached requires a pure-attention model"
                );
            }
            Some(s)
        } else {
            None
        };
        let pos = self.pos.load(Relaxed);
        assert!(
            pos + n <= self.n_ctx,
            "context full ({} positions)",
            self.n_ctx
        );
        self.note_kv(pos + n);
        if let Some(ref s) = spec {
            for ln in 0..n {
                self.rope_init(ln, pos + s.depth[ln] as usize);
                self.pend_parents[ln].store(s.parents[ln], Relaxed);
            }
        } else {
            for ln in 0..n {
                self.rope_init(ln, pos + ln);
                self.pend_parents[ln].store(if ln == 0 { -1 } else { (ln - 1) as i32 }, Relaxed);
            }
        }
        self.pend[0].store(pos, Relaxed);
        self.pend[1].store(self.cur_slot.load(Relaxed), Relaxed);
        self.pend[2].store(n, Relaxed);
        self.pend[3].store(0, Relaxed);
        self.reset_cand_vals();
        self.sync_quest_index_if_fast(pos);
        let run_tree = spec.filter(|s| !s.is_all_linear());
        let run = Run {
            phases,
            toks: tokens,
            pos0: pos,
            head_mask: lanes_mask(n),
            head_norm: self.plan.out_norm,
            mtp: false,
            seed: false,
            tree: run_tree,
            active_lanes: AtomicUsize::new(n),
            drop_layer: AtomicUsize::new(self.plan.desc.n_layer),
            survivals: None,
            start_at_layer: None,
            stop_after_layer: Some(d.n_blocks - 1),
            lane_offset: 0,
            union_budget: 0,
            replay_router: false,
            exact_copy: false,
            relaxed_head: true,
            multi_slot: None,
        };
        self.dispatch_run(pool, &run);
        let ne = d.n_embd;
        x_loop1_out.resize(n * ne, 0.0);
        let mut out = [(
            u32::MAX,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ); MAX_LANES];
        for ln in 0..n {
            // SAFETY: thread_run finished; lane `ln` x2 holds exact post-Loop-1 hidden state.
            let h = unsafe { self.scratch.x2.at(ln, 0..ne) };
            x_loop1_out[ln * ne..(ln + 1) * ne].copy_from_slice(h);
            let (id, v1, v2) = self.gather_argmax_top2(ln);
            let cand = if ln == 0 {
                f32::NEG_INFINITY
            } else {
                self.cand_logit(ln)
            };
            out[ln] = (id, v1, v2, cand);
        }
        out
    }

    /// **v0.5.17 Two-Wave Split-Loop Strict Verify — Stage 1 (`Arch::Nanbeige`)**:
    /// runs Loop 1 (`0..n_blocks`) across `tokens` (linear or tree `tree: Option<&[i32]>`)
    /// **WITHOUT** running `output.weight` `Head` (`head_mask = 0`), leaving Loop-1 KV populated at
    /// `pos0..pos0+n`, Loop-1 `hidden_tap` populated at lanes `0..n`, and saving exact post-Loop-1
    /// hidden states `x2[0..n]` into `x_loop1_out` (`n * n_embd` floats). Does not advance `self.pos`.
    /// 100% 0-ULP bit-identical to Loop 1 of single-wave [`Engine::verify`] / [`Engine::verify_tree`].
    pub fn verify_loop1_no_head<P: Team + ?Sized>(
        &self,
        pool: &P,
        tokens: &[u32],
        tree: Option<&[i32]>,
        x_loop1_out: &mut Vec<f32>,
    ) {
        #[cfg(feature = "f32-reference")]
        assert!(
            self.f32_reference.is_none(),
            "f32 reference uses sequential prefill/step, not quantized verify"
        );
        let d = &self.plan.desc;
        assert!(
            d.num_loops >= 2,
            "verify_loop1_no_head requires a looped architecture (num_loops >= 2)"
        );
        let phases = self.phases_for_pool(pool);
        let n = tokens.len();
        assert!(
            n >= 1 && n <= self.n_slots,
            "verify_loop1_no_head of {n} tokens (engine has {} lanes)",
            self.n_slots
        );
        let spec = if let Some(p) = tree {
            assert_eq!(
                p.len(),
                n,
                "verify_loop1_no_head tree len {} != tokens len {n}",
                p.len()
            );
            let s = fattn::TreeSpec::from_parents(p).expect("invalid verify_loop1_no_head tree");
            if !s.is_all_linear() {
                assert_eq!(
                    d.n_recurrent(),
                    0,
                    "branching verify_loop1_no_head requires a pure-attention model"
                );
            }
            Some(s)
        } else {
            None
        };
        let pos = self.pos.load(Relaxed);
        assert!(
            pos + n <= self.n_ctx,
            "context full ({} positions)",
            self.n_ctx
        );
        self.note_kv(pos + n);
        if let Some(ref s) = spec {
            for ln in 0..n {
                self.rope_init(ln, pos + s.depth[ln] as usize);
                self.pend_parents[ln].store(s.parents[ln], Relaxed);
            }
        } else {
            for ln in 0..n {
                self.rope_init(ln, pos + ln);
                self.pend_parents[ln].store(if ln == 0 { -1 } else { (ln - 1) as i32 }, Relaxed);
            }
        }
        self.pend[0].store(pos, Relaxed);
        self.pend[1].store(self.cur_slot.load(Relaxed), Relaxed);
        self.pend[2].store(n, Relaxed);
        self.pend[3].store(0, Relaxed);
        self.reset_cand_vals();
        self.sync_quest_index_if_fast(pos);
        let run_tree = spec.filter(|s| !s.is_all_linear());
        let run = Run {
            phases,
            toks: tokens,
            pos0: pos,
            head_mask: 0,
            head_norm: self.plan.out_norm,
            mtp: false,
            seed: false,
            tree: run_tree,
            active_lanes: AtomicUsize::new(n),
            drop_layer: AtomicUsize::new(self.plan.desc.n_layer),
            survivals: None,
            start_at_layer: None,
            stop_after_layer: Some(d.n_blocks - 1),
            lane_offset: 0,
            union_budget: 0,
            replay_router: false,
            exact_copy: false,
            relaxed_head: true,
            multi_slot: None,
        };
        self.dispatch_run(pool, &run);
        let ne = d.n_embd;
        x_loop1_out.resize(n * ne, 0.0);
        for ln in 0..n {
            // SAFETY: thread_run finished; lane `ln` x2 holds exact post-Loop-1 hidden state.
            let h = unsafe { self.scratch.x2.at(ln, 0..ne) };
            x_loop1_out[ln * ne..(ln + 1) * ne].copy_from_slice(h);
        }
    }

    /// Compact Loop-1 KV (`0..n_blocks`) and Loop-1 `hidden_tap` lanes after pruning dead suffix
    /// lanes between [`Engine::verify_loop1_cached`] and [`Engine::verify_loop2_only`], and zero
    /// pruned Loop-1 V slots `pos0 + surv_orig.len() .. pos0 + orig_n` so there are ZERO KV holes.
    /// `surv_orig` must be strictly increasing, start with `0`, and have all entries `< orig_n`.
    pub fn compact_loop1_kv(&self, orig_n: usize, surv_orig: &[usize]) {
        let d = &self.plan.desc;
        assert!(
            d.num_loops >= 2,
            "compact_loop1_kv requires a looped architecture (num_loops >= 2)"
        );
        assert_eq!(
            d.n_recurrent(),
            0,
            "compact_loop1_kv requires a pure-attention model"
        );
        let n_surv = surv_orig.len();
        assert!(
            n_surv >= 1 && n_surv <= orig_n && orig_n <= self.n_slots,
            "compact_loop1_kv invalid sizes: n_surv={n_surv} orig_n={orig_n}"
        );
        assert_eq!(surv_orig[0], 0, "compact_loop1_kv must retain root lane 0");
        for s in 1..n_surv {
            assert!(
                surv_orig[s] > surv_orig[s - 1] && surv_orig[s] < orig_n,
                "compact_loop1_kv surv_orig not strictly increasing < {orig_n}"
            );
        }
        let pos0 = self.pos.load(Relaxed);
        let hd = d.head_dim;
        let nkv = d.n_head_kv;
        let n_att_l1 = (0..d.n_blocks)
            .filter(|&l| d.layers[l] == LayerKind::Attention)
            .count();
        let kv_len = nkv * self.n_ctx * hd;
        let rb = kv8::row_bytes(hd);
        let tap_stride = self.hidden_tap.stride();
        let ne = d.n_embd;

        // Ascending order ensures `s <= src`, so source slots are never overwritten before read.
        self.kv_gen.fetch_add(1, Release);
        self.invalidate_quest_from(pos0);
        for (s, &src_ln) in surv_orig.iter().enumerate().skip(1) {
            if src_ln == s {
                continue;
            }
            let src_pos = pos0 + src_ln;
            let dst_pos = pos0 + s;
            for ai in 0..n_att_l1 {
                if self.kv.k8() {
                    for kvh in 0..nkv {
                        let sp = self.k8row(ai, kvh, src_pos);
                        let tp = self.k8row(ai, kvh, dst_pos);
                        // SAFETY: between runs; disjoint rows (src_pos > dst_pos).
                        unsafe {
                            let mut tmp = [0u8; 512];
                            debug_assert!(rb <= tmp.len());
                            tmp[..rb].copy_from_slice(self.kcache8.at(sp..sp + rb));
                            self.kcache8.at(tp..tp + rb).copy_from_slice(&tmp[..rb]);
                        }
                    }
                } else {
                    for kvh in 0..nkv {
                        let sp = ai * kv_len + (kvh * self.n_ctx + src_pos) * hd;
                        let tp = ai * kv_len + (kvh * self.n_ctx + dst_pos) * hd;
                        // SAFETY: between runs; disjoint rows (src_pos > dst_pos).
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                self.kcache.ptr_at(sp),
                                self.kcache.ptr_at(tp),
                                hd,
                            );
                        }
                    }
                }
                if self.kv.packed_v() {
                    let rb = self.kv.packed_v_bytes(hd);
                    for kvh in 0..nkv {
                        let sp = self.v8row(ai, kvh, src_pos);
                        let tp = self.v8row(ai, kvh, dst_pos);
                        // SAFETY: between runs; disjoint rows (src_pos > dst_pos).
                        unsafe {
                            let mut tmp = [0u8; 512];
                            debug_assert!(rb <= tmp.len());
                            tmp[..rb].copy_from_slice(self.vcache8.at(sp..sp + rb));
                            self.vcache8.at(tp..tp + rb).copy_from_slice(&tmp[..rb]);
                        }
                    }
                } else {
                    for rv in 0..nkv * hd {
                        let base = self.vrow(ai, rv);
                        // SAFETY: between runs; own V^T row.
                        unsafe {
                            let v = *self.vcache.ptr_at(base + src_pos);
                            *self.vcache.ptr_at(base + dst_pos) = v;
                        }
                    }
                }
            }
            if tap_stride > 0 {
                // SAFETY: between runs; exclusive access to hidden_tap.lane_buf.
                let buf = unsafe { &mut *self.hidden_tap.lane_buf.get() };
                for (slot, &layer_idx) in self.hidden_tap.layers.iter().enumerate() {
                    if layer_idx < d.n_blocks {
                        let src_off = src_ln * tap_stride + slot * ne;
                        let dst_off = s * tap_stride + slot * ne;
                        buf.copy_within(src_off..src_off + ne, dst_off);
                    }
                }
            }
        }
        if n_surv < orig_n {
            self.zero_v(pos0 + n_surv, pos0 + orig_n);
        }
    }

    /// **v0.5.17 Two-Wave Split-Loop Strict Verify — Wave A -> Wave B KV & Tap Compaction**:
    /// called when Wave A (`0..wave_a_m`) accepted path `path_a` (length `k_a`, entries `< wave_a_m`)
    /// and matched a child `sub_orig[0] >= wave_a_m` with surviving Wave-B subtree `sub_orig[0..rem]`.
    ///
    /// 1. Compacts `path_a` KV rows (`pos0 + path_a[r] -> pos0 + r`) across ALL attention layers
    ///    (Loop 1 + Loop 2) so `0..pos0 + k_a` holds the exact accepted prefix KV.
    /// 2. Compacts `sub_orig` Loop-1 KV rows (`pos0 + sub_orig[i] -> pos0 + k_a + i`) across
    ///    Loop-1 attention layers (`0..n_att_l1`) in ascending order (`k_a + i <= sub_orig[i]`).
    /// 3. Zeroes all rejected V slots `pos0 + k_a + rem .. pos0 + orig_n` across ALL attention layers.
    /// 4. Compacts `sub_orig` Loop-1 `hidden_tap` rows (`lane sub_orig[i] -> lane wave_a_m + i`)
    ///    leaving Wave A lanes `0..wave_a_m` (`logits`, `hout`, `hidden_tap`) 100% untouched.
    ///
    /// Returns `pos_b0 = pos0 + k_a`, the exact KV base position for [`Engine::verify_loop2_wave`].
    /// On a linear chain (`path_a = [0..m]`, `sub_orig = [m..n]`), performs ZERO copies and ZERO fills.
    pub fn prepare_loop2_wave_b(
        &self,
        orig_n: usize,
        wave_a_m: usize,
        path_a: &[usize],
        sub_orig: &[usize],
    ) -> usize {
        let d = &self.plan.desc;
        assert!(
            d.num_loops >= 2,
            "prepare_loop2_wave_b requires a looped architecture (num_loops >= 2)"
        );
        assert_eq!(
            d.n_recurrent(),
            0,
            "prepare_loop2_wave_b requires a pure-attention model"
        );
        let k_a = path_a.len();
        let rem = sub_orig.len();
        assert!(
            k_a >= 1 && k_a <= wave_a_m && wave_a_m < orig_n && orig_n <= self.n_slots,
            "prepare_loop2_wave_b invalid sizes: k_a={k_a} wave_a_m={wave_a_m} orig_n={orig_n}"
        );
        assert!(
            rem >= 1 && wave_a_m + rem <= orig_n,
            "prepare_loop2_wave_b invalid Wave-B size: rem={rem} wave_a_m={wave_a_m} orig_n={orig_n}"
        );
        assert_eq!(path_a[0], 0, "prepare_loop2_wave_b path_a must start at 0");
        for r in 1..k_a {
            assert!(
                path_a[r] > path_a[r - 1] && path_a[r] < wave_a_m,
                "prepare_loop2_wave_b path_a[{r}]={} out of order (< {wave_a_m})",
                path_a[r]
            );
        }
        assert!(
            sub_orig[0] >= wave_a_m && sub_orig[0] < orig_n,
            "prepare_loop2_wave_b sub_orig[0]={} out of {wave_a_m}..{orig_n}",
            sub_orig[0]
        );
        for i in 1..rem {
            assert!(
                sub_orig[i] > sub_orig[i - 1] && sub_orig[i] < orig_n,
                "prepare_loop2_wave_b sub_orig[{i}]={} not strictly increasing < {orig_n}",
                sub_orig[i]
            );
        }

        let pos0 = self.pos.load(Relaxed);
        let hd = d.head_dim;
        let nkv = d.n_head_kv;
        let n_att = d.n_attention();
        let n_att_l1 = (0..d.n_blocks)
            .filter(|&l| d.layers[l] == LayerKind::Attention)
            .count();
        let kv_len = nkv * self.n_ctx * hd;
        let rb = kv8::row_bytes(hd);
        let copy_kv_pos = |ai_end: usize, src_pos: usize, dst_pos: usize| {
            debug_assert!(src_pos > dst_pos);
            for ai in 0..ai_end {
                if self.kv.k8() {
                    for kvh in 0..nkv {
                        let sp = self.k8row(ai, kvh, src_pos);
                        let tp = self.k8row(ai, kvh, dst_pos);
                        // SAFETY: between runs; disjoint rows (src_pos > dst_pos).
                        unsafe {
                            let mut tmp = [0u8; 512];
                            debug_assert!(rb <= tmp.len());
                            tmp[..rb].copy_from_slice(self.kcache8.at(sp..sp + rb));
                            self.kcache8.at(tp..tp + rb).copy_from_slice(&tmp[..rb]);
                        }
                    }
                } else {
                    for kvh in 0..nkv {
                        let sp = ai * kv_len + (kvh * self.n_ctx + src_pos) * hd;
                        let tp = ai * kv_len + (kvh * self.n_ctx + dst_pos) * hd;
                        // SAFETY: between runs; disjoint rows (src_pos > dst_pos).
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                self.kcache.ptr_at(sp),
                                self.kcache.ptr_at(tp),
                                hd,
                            );
                        }
                    }
                }
                if self.kv.packed_v() {
                    let rb = self.kv.packed_v_bytes(hd);
                    for kvh in 0..nkv {
                        let sp = self.v8row(ai, kvh, src_pos);
                        let tp = self.v8row(ai, kvh, dst_pos);
                        // SAFETY: between runs; disjoint rows (src_pos > dst_pos).
                        unsafe {
                            let mut tmp = [0u8; 512];
                            debug_assert!(rb <= tmp.len());
                            tmp[..rb].copy_from_slice(self.vcache8.at(sp..sp + rb));
                            self.vcache8.at(tp..tp + rb).copy_from_slice(&tmp[..rb]);
                        }
                    }
                } else {
                    for rv in 0..nkv * hd {
                        let base = self.vrow(ai, rv);
                        // SAFETY: between runs; own V^T row.
                        unsafe {
                            let v = *self.vcache.ptr_at(base + src_pos);
                            *self.vcache.ptr_at(base + dst_pos) = v;
                        }
                    }
                }
            }
        };

        let mut kv_mutated = false;
        // 1. Compact `path_a` across ALL attention layers (Loop 1 + Loop 2).
        for (r, &src_ln) in path_a.iter().enumerate().skip(1) {
            if src_ln != r {
                if !kv_mutated {
                    self.kv_gen.fetch_add(1, Release);
                    self.invalidate_quest_from(pos0);
                    kv_mutated = true;
                }
                copy_kv_pos(n_att, pos0 + src_ln, pos0 + r);
            }
        }
        // 2. Compact `sub_orig` Loop-1 KV rows to `pos0 + k_a + i` (ascending: k_a + i <= sub_orig[i]).
        for (i, &src_ln) in sub_orig.iter().enumerate() {
            let dst_off = k_a + i;
            if src_ln != dst_off {
                if !kv_mutated {
                    self.kv_gen.fetch_add(1, Release);
                    self.invalidate_quest_from(pos0);
                    kv_mutated = true;
                }
                copy_kv_pos(n_att_l1, pos0 + src_ln, pos0 + dst_off);
            }
        }
        // 3. Zero all pruned V slots beyond `pos0 + k_a + rem .. pos0 + orig_n` across ALL layers.
        if k_a + rem < orig_n {
            if !kv_mutated {
                self.kv_gen.fetch_add(1, Release);
                self.invalidate_quest_from(pos0);
            }
            self.zero_v(pos0 + k_a + rem, pos0 + orig_n);
        }
        // 4. Compact `sub_orig` Loop-1 hidden taps to lanes `wave_a_m + i` (ascending: wave_a_m + i <= sub_orig[i]).
        let tap_stride = self.hidden_tap.stride();
        if tap_stride > 0 {
            let ne = d.n_embd;
            // SAFETY: between runs; exclusive access to hidden_tap.lane_buf.
            let buf = unsafe { &mut *self.hidden_tap.lane_buf.get() };
            for (i, &src_ln) in sub_orig.iter().enumerate() {
                let dst_ln = wave_a_m + i;
                if src_ln == dst_ln {
                    continue;
                }
                for (slot, &layer_idx) in self.hidden_tap.layers.iter().enumerate() {
                    if layer_idx < d.n_blocks {
                        let src_off = src_ln * tap_stride + slot * ne;
                        let dst_off = dst_ln * tap_stride + slot * ne;
                        buf.copy_within(src_off..src_off + ne, dst_off);
                    }
                }
            }
        }
        pos0 + k_a
    }

    /// Restore pending commit metadata after Wave B of Two-Wave Split-Loop verify has committed
    /// `total_commit_m = k_a + k_b` contiguous accepted tokens at `pos0..pos0 + total_commit_m`,
    /// so a subsequent [`Engine::commit`] rewind (e.g. `DFlash2Driver::rewind`) trims cleanly back
    /// to any `1 <= keep < total_commit_m`.
    pub fn finalize_split_loop_pend(&self, pos0: usize, orig_n: usize, total_commit_m: usize) {
        debug_assert_eq!(self.pos.load(Relaxed), pos0 + total_commit_m);
        debug_assert!(total_commit_m >= 1 && total_commit_m <= orig_n);
        self.pend[0].store(pos0, Relaxed);
        self.pend[1].store(self.cur_slot.load(Relaxed), Relaxed);
        self.pend[2].store(orig_n, Relaxed);
        self.pend[3].store(total_commit_m, Relaxed);
    }

    /// **Loop-2-Only Batched Verification** for Loop-1-Cached Self-Speculation & v0.5.11 Cascaded
    /// Split-Loop Verify (`Arch::Nanbeige`): preloads `self.scratch.x2[0..n]` from `x_loop1` (computed by
    /// [`Engine::draft_loop1_cached`] or [`Engine::verify_loop1_cached`], which already populated
    /// Loop-1 KV `0..n_blocks` at `pos0..pos0+n`), runs ONLY Loop 2 (`l = n_blocks..n_layer`:
    /// `inter_loop_norm` -> `blk.0..n_blocks-1` -> optional `output.weight` on lanes in `head_mask`)
    /// across all `n` lanes in one batched pass (supporting both linear and tree topologies via
    /// `tree: Option<&[i32]>`).
    ///
    /// Every lane `0..n` always runs ALL Loop-2 transformer layers (populating Loop-2 KV and
    /// DFlash2 taps with **ZERO KV holes**), while lanes whose bit in `head_mask == 0` skip the
    /// `output.weight` LM-head GEMV (returning `u32::MAX` for those lanes).
    /// Follow with [`Engine::commit_tree`] or [`Engine::commit`] to advance `pos` and zero
    /// rejected Loop-1 + Loop-2 V slots.
    pub fn verify_loop2_only<P: Team + ?Sized>(
        &self,
        pool: &P,
        tokens: &[u32],
        x_loop1: &[f32],
        tree: Option<&[i32]>,
        head_mask: u32,
    ) -> [u32; MAX_LANES] {
        self.verify_loop2_wave(pool, tokens, x_loop1, tree, head_mask, None, 0, None)
    }

    /// **v0.5.17 Two-Wave Split-Loop Verify — Wave A / Wave B Loop-2 Runner (`Arch::Nanbeige`)**:
    /// like [`Engine::verify_loop2_only`], with explicit `pos_override` (for Wave B starting at
    /// `pos0 + k_a`), `lane_offset` (so Wave B writes persistent `hidden_tap`, `logits`, `hout`,
    /// `argmax` into `lane_offset..lane_offset + n` without overwriting Wave A), and optional
    /// `preserve_pend_n` (for Wave A, keeping `pend[2] = orig_n` so an early-exit commit zeroes
    /// ALL `orig_n` Loop-1 V slots).
    #[allow(clippy::too_many_arguments)]
    pub fn verify_loop2_wave<P: Team + ?Sized>(
        &self,
        pool: &P,
        tokens: &[u32],
        x_loop1: &[f32],
        tree: Option<&[i32]>,
        head_mask: u32,
        pos_override: Option<usize>,
        lane_offset: usize,
        preserve_pend_n: Option<usize>,
    ) -> [u32; MAX_LANES] {
        #[cfg(feature = "f32-reference")]
        assert!(
            self.f32_reference.is_none(),
            "f32 reference uses sequential prefill/step, not quantized verify"
        );
        let d = &self.plan.desc;
        assert!(
            d.num_loops >= 2,
            "verify_loop2_wave requires a looped architecture (num_loops >= 2)"
        );
        let phases = self.phases_for_pool(pool);
        let n = tokens.len();
        assert!(
            n >= 1 && lane_offset + n <= self.n_slots,
            "verify_loop2_wave of {n} tokens at lane_offset {lane_offset} (engine has {} lanes)",
            self.n_slots
        );
        let ne = d.n_embd;
        assert!(
            x_loop1.len() >= n * ne,
            "verify_loop2_wave x_loop1 len {} < {}",
            x_loop1.len(),
            n * ne
        );
        let spec = if let Some(p) = tree {
            assert_eq!(
                p.len(),
                n,
                "verify_loop2_wave tree len {} != tokens len {n}",
                p.len()
            );
            let s = fattn::TreeSpec::from_parents(p).expect("invalid verify_loop2_wave tree");
            if !s.is_all_linear() {
                assert_eq!(
                    d.n_recurrent(),
                    0,
                    "branching verify_loop2_wave requires a pure-attention model"
                );
            }
            Some(s)
        } else {
            None
        };
        let pos = pos_override.unwrap_or_else(|| self.pos.load(Relaxed));
        assert!(
            pos + n <= self.n_ctx,
            "context full ({} positions)",
            self.n_ctx
        );
        self.note_kv(pos + n);
        self.sync_quest_index_if_fast(pos);
        for ln in 0..n {
            let depth = spec.as_ref().map_or(ln, |s| s.depth[ln] as usize);
            self.rope_init(ln, pos + depth);
            // SAFETY: no run in flight; lane `ln` x2 feeds Loop 2 (`layer_entry` at `l = n_blocks`).
            unsafe {
                self.scratch
                    .x2
                    .at(ln, 0..ne)
                    .copy_from_slice(&x_loop1[ln * ne..(ln + 1) * ne]);
            }
            let par = spec
                .as_ref()
                .map_or(if ln == 0 { -1 } else { (ln - 1) as i32 }, |s| {
                    s.parents[ln]
                });
            self.pend_parents[ln].store(par, Relaxed);
        }
        let pend_n = preserve_pend_n.unwrap_or(n).max(n);
        self.pend[0].store(pos, Relaxed);
        self.pend[1].store(self.cur_slot.load(Relaxed), Relaxed);
        self.pend[2].store(pend_n, Relaxed);
        self.pend[3].store(0, Relaxed);
        self.reset_cand_vals();
        let eff_mask = head_mask & lanes_mask(n);
        let run_tree = spec.filter(|s| !s.is_all_linear());
        let run = Run {
            phases,
            toks: tokens,
            pos0: pos,
            head_mask: eff_mask,
            head_norm: self.plan.out_norm,
            mtp: false,
            seed: false,
            tree: run_tree,
            active_lanes: AtomicUsize::new(n),
            drop_layer: AtomicUsize::new(self.plan.desc.n_layer),
            survivals: None,
            start_at_layer: Some(d.n_blocks),
            stop_after_layer: None,
            lane_offset,
            union_budget: 0,
            replay_router: false,
            exact_copy: false,
            relaxed_head: true,
            multi_slot: None,
        };
        self.dispatch_run(pool, &run);
        let mut out = [u32::MAX; MAX_LANES];
        for (ln, o) in out.iter_mut().enumerate().take(n) {
            if eff_mask & (1u32 << ln) != 0 {
                *o = self.gather_argmax(lane_offset + ln);
            }
        }
        out
    }

    /// Greedy self-draft on F16 KV. Only full-target rows survive this call.
    /// The returned final winner is the correction or bonus, outside committed KV.
    pub fn triforce_greedy<P: Team + ?Sized>(
        &mut self,
        pool: &P,
        root: u32,
        depth: usize,
    ) -> Option<Vec<u32>> {
        let pos = self.pos();
        let d = &self.plan.desc;
        let count = depth.min(6).min(self.speculative_lanes().saturating_sub(1));
        if pos < 8192
            || count < 4
            || root as usize >= d.n_vocab
            || self.is_fast_mode()
            || self.kv != KvType::F16
            || self.n_att == 0
            || d.n_recurrent() != 0
            || d.custom_attention()
            || !self.attn_tiled
            || self.trace.is_some()
            || self.mtp.is_some()
        {
            return None;
        }
        #[cfg(feature = "f32-reference")]
        if self.f32_reference.is_some() {
            return None;
        }
        let (heads, hd) = (d.n_head_kv, d.head_dim);
        // Bound the extra index, including staging and per-page metadata.
        let bytes = self.n_att.checked_mul(heads)?.checked_mul(
            self.n_ctx
                .div_ceil(64)
                .checked_mul(hd.checked_mul(2)?.checked_add(6)?)?
                .checked_add(hd.checked_mul(8)?.checked_add(256)?)?,
        )?;
        if bytes > 128 * 1024 * 1024 {
            return None;
        }
        {
            let mut guard = self.quest_index.write().expect("quest_index lock");
            let index = guard.get_or_insert_with(|| {
                long_ctx::QuestEngineIndex::draft(self.n_att, heads, hd, self.n_ctx)
            });
            index.sync_f16(
                pos,
                self.quest_dirty_from.swap(usize::MAX, AcqRel),
                |ai, h, p, lo, hi| {
                    let off = ((ai * heads + h) * self.n_ctx + p) * hd;
                    // SAFETY: the owner synchronizes only complete pages below pos, between jobs.
                    let page =
                        unsafe { std::slice::from_raw_parts(self.kcache.ptr_at(off), 64 * hd) };
                    for row in page.chunks_exact(hd) {
                        for (i, &bits) in row.iter().enumerate() {
                            let v = kv8::h2f(bits);
                            lo[i] = lo[i].min(v);
                            hi[i] = hi[i].max(v);
                        }
                    }
                },
            );
            self.quest_synced_pos.store(index.synced_pos(), Release);
        }
        let mut block = [root; 7];
        let slot = self.cur_slot.load(Relaxed);
        self.drafting_quest = true;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            for i in 0..count {
                block[i + 1] = self.step(pool, block[i]);
            }
        }));
        self.drafting_quest = false;
        // K is overwritten by verify before use. Clear even masked V padding.
        self.zero_v(pos, pos + count);
        self.pos.store(pos, Relaxed);
        self.cur_slot.store(slot, Relaxed);
        self.pend[2].store(0, Relaxed);
        if let Err(e) = result {
            std::panic::resume_unwind(e);
        }
        let tokens = &block[..=count];
        let winners = self.verify(pool, tokens);
        let n = 1 + crate::dflash::exact_copy_prefix(tokens, &winners[..tokens.len()]);
        self.commit(n);
        Some(winners[..n].to_vec())
    }

    /// Run one token at the current position on all workers; returns the greedy argmax
    /// (lowest index among equal maxima, like a first-max scan over the vocabulary).
    pub fn step<P: Team + ?Sized>(&self, pool: &P, token: u32) -> u32 {
        #[cfg(feature = "f32-reference")]
        if self.f32_reference.is_some() {
            return self
                .prefill(pool, &[token], 1)
                .expect("nonempty f32 reference step");
        }
        let g = self.verify(pool, &[token]);
        self.commit(1);
        g[0]
    }

    /// Greedy MiniCPM5 copy burst. Each physical verify obeys the current
    /// attention kernel boundary and slot budget. The caller supplies the
    /// output limit and stop predicate since earlier tiles are committed
    /// before later ones are scored. The last output is still pending.
    pub fn verify_context_copy<P: Team + ?Sized>(
        &self,
        pool: &P,
        pending: u32,
        draft: &[u32],
        mut stop: impl FnMut(u32) -> bool,
    ) -> Result<Vec<u32>, String> {
        if self.plan.desc.arch != "minicpm5_moe"
            || (self.is_fast_mode() && !self.fixed_router_width())
            || draft.len() >= 128
            || draft.len() >= self.n_ctx.saturating_sub(self.pos())
            || pending as usize >= self.plan.desc.n_vocab
            || draft
                .iter()
                .any(|&id| id as usize >= self.plan.desc.n_vocab)
        {
            return Err("invalid MiniCPM5 copy window".into());
        }
        #[cfg(feature = "f32-reference")]
        if self.f32_reference.is_some() {
            return Err("reference mode requires sequential steps".into());
        }
        let mut inputs = [pending; 128];
        inputs[1..=draft.len()].copy_from_slice(draft);
        let mut out = Vec::with_capacity(draft.len() + 1);
        loop {
            let base = out.len();
            // The engine owns the physical lane budget. Recheck attention
            // boundaries at each tile even within a single proposal.
            let tile = self.verify_lanes().min(draft.len() + 1 - base);
            let n = self.speculative_lanes_at(self.pos(), tile);
            // Only singleton tails won with the plane screen. Keep the
            // direct wide head for full tiles, even under a joint override.
            let winners = if self.is_fast_mode() {
                // exact_copy disables head relaxation and lane dropping.
                self.verify_impl(pool, &inputs[base..base + n], None, None, VerifyKind::Copy)
                    .0
            } else if n == 1 {
                let _head = self.enter_argmax_scope();
                self.verify(pool, &inputs[base..base + n])
            } else {
                self.verify(pool, &inputs[base..base + n])
            };
            for (i, &id) in winners[..n].iter().enumerate() {
                out.push(id);
                if stop(id) || draft.get(base + i) != Some(&id) {
                    self.commit(i + 1);
                    return Ok(out);
                }
            }
            self.commit(n);
        }
    }

    /// Run `tokens` at positions pos..pos+n as one batch-invariant run (every lane computes
    /// exactly what a one-token `step` at its position would). Returns the argmax per lane.
    /// The position does not move until [`Engine::commit`].
    pub fn verify<P: Team + ?Sized>(&self, pool: &P, tokens: &[u32]) -> [u32; MAX_LANES] {
        #[cfg(feature = "f32-reference")]
        assert!(
            self.f32_reference.is_none(),
            "f32 reference uses sequential prefill/step, not quantized verify"
        );
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if self.mini.is_some() {
            return self
                .verify_impl(pool, tokens, None, None, VerifyKind::Speculative)
                .0;
        }
        self.verify_rows::<false, _>(pool, tokens, &[], None, true)
    }

    #[expect(clippy::needless_range_loop)]
    fn verify_rows<const SHARD: bool, P: Team + ?Sized>(
        &self,
        pool: &P,
        tokens: &[u32],
        input: &[f32],
        blocks: Option<Range<usize>>,
        head: bool,
    ) -> [u32; MAX_LANES] {
        let phases = self.phases_for_pool(pool);
        let n = tokens.len();
        assert!(
            n >= 1 && n <= self.n_slots,
            "verify of {n} tokens (engine has {} lanes)",
            self.n_slots
        );
        let pos = self.pos.load(Relaxed);
        assert!(
            pos + n <= self.n_ctx,
            "context full ({} positions)",
            self.n_ctx
        );
        self.note_kv(pos + n);
        for (ln, _) in tokens.iter().enumerate() {
            self.rope_init(ln, pos + ln);
        }
        self.pend[0].store(pos, Relaxed);
        self.pend[1].store(self.cur_slot.load(Relaxed), Relaxed);
        self.pend[2].store(n, Relaxed);
        self.pend[3].store(0, Relaxed);
        for ln in 0..n {
            self.pend_parents[ln].store(if ln == 0 { -1 } else { (ln - 1) as i32 }, Relaxed);
        }
        self.reset_cand_vals();
        self.sync_quest_index_if_fast(pos);
        let run = Run {
            phases,
            toks: tokens,
            pos0: pos,
            head_mask: if head { lanes_mask(n) } else { 0 },
            head_norm: self.plan.out_norm,
            mtp: false,
            seed: false,
            tree: None,
            active_lanes: AtomicUsize::new(n),
            drop_layer: AtomicUsize::new(self.plan.desc.n_layer),
            survivals: None,
            start_at_layer: blocks.as_ref().map(|b| b.start),
            stop_after_layer: blocks.map(|b| b.end - 1),
            lane_offset: 0,
            union_budget: 0,
            replay_router: false,
            exact_copy: false,
            relaxed_head: true,
            multi_slot: None,
        };
        if SHARD {
            self.last_run_nthreads.store(pool.nthreads(), Relaxed);
            if self.tiles.rows != 0 {
                self.tiles.head.store(0, Relaxed);
            }
            #[cfg(feature = "npu-prefill")]
            self.verifying_on_npu
                .store(self.verify_on_npu(&run), Relaxed);
            pool.run_job(&|ctx| {
                self.thread_run::<true, false>(
                    ctx,
                    &run,
                    input,
                    None,
                    #[cfg(feature = "npu-prefill")]
                    None,
                )
            });
            #[cfg(feature = "npu-prefill")]
            self.verifying_on_npu.store(false, Relaxed);
            return [u32::MAX; MAX_LANES];
        }
        self.dispatch_run(pool, &run);
        self.last_verify_drop_layer
            .store(run.drop_layer.load(Relaxed), Relaxed);
        let mut out = [u32::MAX; MAX_LANES];
        for (ln, o) in out.iter_mut().enumerate().take(n) {
            *o = self.gather_argmax(ln);
        }
        out
    }

    /// Run a speculative verification tree of up to `MAX_LANES` tokens on a pure-attention model
    /// (`n_recurrent() == 0`, e.g. MiniCPM5 or Nanbeige). `parents` defines a rooted tree in
    /// topological order (`parents[0] == -1`, `0 <= parents[ln] < ln` for `ln >= 1`).
    ///
    /// Every lane `ln` receives NeoX RoPE at `pos + depth[ln]` and attends to cached prefix
    /// `0..pos` plus its exact ancestor chain `anc[ln][0..=depth[ln]]`, producing logits
    /// bit-identical to sequential 1-token `step()` along the root-to-lane path.
    /// Does not advance `pos` until [`Engine::commit_tree`] (or [`Engine::commit`] for a chain).
    pub fn verify_tree<P: Team + ?Sized>(
        &self,
        pool: &P,
        tokens: &[u32],
        parents: &[i32],
    ) -> [u32; MAX_LANES] {
        let (out, _) = self.verify_impl(pool, tokens, Some(parents), None, VerifyKind::Speculative);
        out
    }

    /// Like [`Engine::verify`] / [`Engine::verify_tree`] with optional **Mid-Verify Lane
    /// Dropping**: at MoE layers `l >= 4`, if trailing lane `t >= 3` adds `>= 4` unique experts
    /// over lanes `0..t` and `survivals[t] < 0.25`, `active_lanes` shrinks to `t` for remaining
    /// layers `l..n_layer` and `Head`. 100% lossless for surviving lanes `0..active`.
    /// Returns `(argmax_per_lane, active_lanes)` with `argmax[active..MAX_LANES] == u32::MAX`.
    /// In greedy witness scopes, unreachable interior branches also return u32::MAX.
    pub fn verify_with_survivals<P: Team + ?Sized>(
        &self,
        pool: &P,
        tokens: &[u32],
        parents: Option<&[i32]>,
        survivals: &[f32],
    ) -> ([u32; MAX_LANES], usize) {
        assert_eq!(
            survivals.len(),
            tokens.len(),
            "survivals len {} != tokens len {}",
            survivals.len(),
            tokens.len()
        );
        self.verify_impl(
            pool,
            tokens,
            parents,
            Some(survivals),
            VerifyKind::Speculative,
        )
    }

    /// Verify a greedy copy with fixed-width or full routing. Neither the conditional
    /// head nor the commit walk may cross a mismatched edge.
    pub fn verify_copy<P: Team + ?Sized>(
        &self,
        pool: &P,
        tokens: &[u32],
        survivals: &[f32],
    ) -> ([u32; MAX_LANES], usize) {
        assert_eq!(tokens.len(), survivals.len());
        self.verify_impl(pool, tokens, None, Some(survivals), VerifyKind::Copy)
    }

    /// Verify a greedy `:fast`/`:turbo` copy burst while populating `cand_val` and allowing
    /// Gap12-adaptive relaxed head checks (still enforcing two-sided hard/tight locks via
    /// [`Engine::accepts_child`]). Falls back to exact [`VerifyKind::Copy`] when
    /// `self.relax_delta == 0.0`.
    pub fn verify_copy_relaxed<P: Team + ?Sized>(
        &self,
        pool: &P,
        tokens: &[u32],
        survivals: &[f32],
    ) -> ([u32; MAX_LANES], usize) {
        assert_eq!(tokens.len(), survivals.len());
        let kind = if self.relax_delta > 0.0 && self.greedy_head_only() {
            VerifyKind::RelaxedCopy
        } else {
            VerifyKind::Copy
        };
        self.verify_impl(pool, tokens, None, Some(survivals), kind)
    }

    /// Exact first layer index (`0..n_layer`) where Mid-Verify Lane Drop shrank `active_lanes`
    /// during the most recent `verify*` call, or `n_layer` if all trunk layers ran at full width
    /// (including when only Two-Wave Conditional `Head` skipped Wave B).
    #[inline]
    pub fn last_verify_drop_layer(&self) -> usize {
        self.last_verify_drop_layer.load(Relaxed)
    }

    pub(crate) fn verify_draft<P: Team + ?Sized>(
        &self,
        pool: &P,
        tokens: &[u32],
    ) -> [u32; MAX_LANES] {
        if self.governor.budget.load(Relaxed) > 0 {
            self.verify_impl(pool, tokens, None, None, VerifyKind::Speculative)
                .0
        } else {
            self.verify(pool, tokens)
        }
    }

    /// Greedy replay against the same fixed router as ordinary fast decode.
    /// Keep this local to one dispatch so strict and sampled calls cannot inherit it.
    pub fn verify_fast_replay<P: Team + ?Sized>(
        &self,
        pool: &P,
        tokens: &[u32],
        survivals: &[f32],
    ) -> ([u32; MAX_LANES], usize) {
        assert_eq!(tokens.len(), survivals.len());
        let kind = self.replay_kind();
        self.verify_impl(pool, tokens, None, Some(survivals), kind)
    }

    fn replay_kind(&self) -> VerifyKind {
        if self.plan.desc.arch == "minicpm5_moe"
            && self.plan.desc.n_expert_used == 16
            && (14..=15).contains(&self.moe_k_mid)
            && self.fixed_router_width()
            && self.relax_delta == 0.
            && self.greedy_head_only()
        {
            VerifyKind::FastReplay
        } else {
            VerifyKind::Copy
        }
    }

    fn verify_impl<P: Team + ?Sized>(
        &self,
        pool: &P,
        tokens: &[u32],
        parents: Option<&[i32]>,
        survivals: Option<&[f32]>,
        kind: VerifyKind,
    ) -> ([u32; MAX_LANES], usize) {
        let exact_copy = kind != VerifyKind::Speculative;
        #[cfg(feature = "f32-reference")]
        assert!(
            self.f32_reference.is_none(),
            "f32 reference uses sequential prefill/step, not quantized verify"
        );
        let phases = self.phases_for_pool(pool);
        let n = tokens.len();
        assert!(
            n >= 1 && n <= self.n_slots,
            "verify of {n} tokens (engine has {} lanes)",
            self.n_slots
        );
        let spec = if let Some(p) = parents {
            assert_eq!(
                p.len(),
                n,
                "verify_tree parents len {} != tokens len {n}",
                p.len()
            );
            let s = fattn::TreeSpec::from_parents(p).expect("invalid verify_tree parents");
            if !s.is_all_linear() {
                assert_eq!(
                    self.plan.desc.n_recurrent(),
                    0,
                    "branching verify_tree requires a pure-attention model (n_recurrent == 0)"
                );
            }
            Some(s)
        } else {
            None
        };
        let pos = self.pos.load(Relaxed);
        assert!(
            pos + n <= self.n_ctx,
            "context full ({} positions)",
            self.n_ctx
        );
        self.note_kv(pos + n);
        for ln in 0..n {
            self.pend_parents[ln].store(
                spec.as_ref().map_or(ln as i32 - 1, |s| s.parents[ln]),
                Relaxed,
            );
        }
        self.pend[0].store(pos, Relaxed);
        self.pend[1].store(self.cur_slot.load(Relaxed), Relaxed);
        self.pend[2].store(n, Relaxed);
        self.pend[3].store(0, Relaxed);
        self.reset_cand_vals();
        self.sync_quest_index_if_fast(pos);
        self.head_live.store(u32::MAX, Relaxed);
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if self.mini.is_some() {
            self.governor.pending.store(false, Relaxed);
            return (
                self.mini_verify(None, tokens, spec.as_ref(), exact_copy)
                    .expect("resident MiniCPM5 command failed"),
                n,
            );
        }
        for ln in 0..n {
            self.rope_init(ln, pos + spec.as_ref().map_or(ln, |s| s.depth[ln] as usize));
        }
        let union_budget = if !exact_copy && (2..=16).contains(&n) {
            self.governor.budget.load(Relaxed)
        } else {
            0
        };
        self.governor.pending.store(union_budget != 0, Relaxed);
        let tree = spec.filter(|s| !s.is_all_linear());
        let run = Run {
            phases,
            toks: tokens,
            pos0: pos,
            head_mask: lanes_mask(n),
            head_norm: self.plan.out_norm,
            mtp: false,
            seed: false,
            tree,
            active_lanes: AtomicUsize::new(n),
            drop_layer: AtomicUsize::new(self.plan.desc.n_layer),
            survivals,
            start_at_layer: None,
            stop_after_layer: None,
            lane_offset: 0,
            union_budget,
            replay_router: kind == VerifyKind::FastReplay,
            exact_copy,
            relaxed_head: !exact_copy || kind == VerifyKind::RelaxedCopy,
            multi_slot: None,
        };
        self.dispatch_run(pool, &run);
        let active = run.active_lanes.load(Relaxed);
        self.last_verify_drop_layer
            .store(run.drop_layer.load(Relaxed), Relaxed);
        let live = self.head_live.load(Relaxed);
        let mut out = [u32::MAX; MAX_LANES];
        for (ln, o) in out.iter_mut().enumerate().take(active) {
            if live & (1 << ln) != 0 {
                *o = self.gather_argmax(ln);
            }
        }
        (out, active)
    }

    /// Commit an accepted root-to-node `path` from the last [`Engine::verify_tree`] call on a
    /// pure-attention model: compacts accepted KV rows `pos0 + path[r] -> pos0 + r` across all
    /// attention layers (`r = 1..path.len()`), zeroes rejected tail V slots, and advances `pos`
    /// by `path.len()`.
    #[expect(clippy::needless_range_loop)]
    pub fn commit_tree(&self, path: &[usize]) {
        assert_eq!(
            self.plan.desc.n_recurrent(),
            0,
            "commit_tree requires a pure-attention model (n_recurrent == 0)"
        );
        let (pos0, _cur0, n, prev) = (
            self.pend[0].load(Relaxed),
            self.pend[1].load(Relaxed),
            self.pend[2].load(Relaxed),
            self.pend[3].load(Relaxed),
        );
        assert!(n > 0, "commit_tree without a pending verify_tree");
        let hi = if prev == 0 { n } else { prev };
        let m = path.len();
        assert!(m >= 1 && m <= hi, "commit_tree len {m} out of 1..={hi}");
        assert_eq!(path[0], 0, "commit_tree path must start at root lane 0");
        for r in 1..m {
            let src = path[r];
            let par = path[r - 1];
            assert!(
                src > par && src < hi,
                "commit_tree path[{r}] = {src} invalid after {par} (hi={hi})"
            );
            assert_eq!(
                self.pend_parents[src].load(Relaxed),
                par as i32,
                "commit_tree path[{r}] = {src} is not a child of path[{}] = {par}",
                r - 1
            );
        }
        let d = &self.plan.desc;
        let hd = d.head_dim;
        let nkv = d.n_head_kv;
        let n_att = d.n_attention();
        let kv_len = nkv * self.n_ctx * hd;
        let rb = kv8::row_bytes(hd);
        if let Some(cache) = &self.tq4 {
            cache.compact(pos0, path);
        }
        // Since path is strictly increasing (r <= path[r]), ascending copies never overwrite an
        // unread source slot.
        self.kv_gen.fetch_add(1, Release);
        self.invalidate_quest_from(pos0);
        for r in 1..m {
            let src_ln = path[r];
            if src_ln == r {
                continue;
            }
            let src_pos = pos0 + src_ln;
            let dst_pos = pos0 + r;
            for ai in 0..n_att {
                if self.kv.k8() {
                    for kvh in 0..nkv {
                        let s = self.k8row(ai, kvh, src_pos);
                        let t = self.k8row(ai, kvh, dst_pos);
                        // SAFETY: between runs; disjoint rows (src_pos > dst_pos).
                        unsafe {
                            let mut tmp = [0u8; 512];
                            debug_assert!(rb <= tmp.len());
                            tmp[..rb].copy_from_slice(self.kcache8.at(s..s + rb));
                            self.kcache8.at(t..t + rb).copy_from_slice(&tmp[..rb]);
                        }
                    }
                } else {
                    for kvh in 0..nkv {
                        let s = ai * kv_len + (kvh * self.n_ctx + src_pos) * hd;
                        let t = ai * kv_len + (kvh * self.n_ctx + dst_pos) * hd;
                        // SAFETY: between runs; disjoint rows (src_pos > dst_pos).
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                self.kcache.ptr_at(s),
                                self.kcache.ptr_at(t),
                                hd,
                            );
                        }
                    }
                }
                if self.kv.packed_v() {
                    let rb = self.kv.packed_v_bytes(hd);
                    for kvh in 0..nkv {
                        let s = self.v8row(ai, kvh, src_pos);
                        let t = self.v8row(ai, kvh, dst_pos);
                        // SAFETY: between runs; disjoint rows (src_pos > dst_pos).
                        unsafe {
                            let mut tmp = [0u8; 512];
                            debug_assert!(rb <= tmp.len());
                            tmp[..rb].copy_from_slice(self.vcache8.at(s..s + rb));
                            self.vcache8.at(t..t + rb).copy_from_slice(&tmp[..rb]);
                        }
                    }
                } else {
                    for rv in 0..nkv * hd {
                        let base = self.vrow(ai, rv);
                        // SAFETY: between runs; own V^T row.
                        unsafe {
                            let v = *self.vcache.ptr_at(base + src_pos);
                            *self.vcache.ptr_at(base + dst_pos) = v;
                        }
                    }
                }
            }
        }
        self.zero_v(pos0 + m, pos0 + hi);
        self.pos.store(pos0 + m, Relaxed);
        if prev == 0 && self.governor.pending.load(Relaxed) {
            self.governor.commit(m)
        }
        self.pend[3].store(m, Relaxed);
    }

    /// Keep the first `m` tokens of the last `verify` (m >= 1): the position becomes
    /// pos0 + m and the recurrent state is the one after lane m-1 (slot index change). May be
    /// called again with a smaller `m` until the next run (to drop tokens a caller did not use).
    pub fn commit(&self, m: usize) {
        self.clear_cpm5_draft();
        let (pos0, cur0, n, prev) = (
            self.pend[0].load(Relaxed),
            self.pend[1].load(Relaxed),
            self.pend[2].load(Relaxed),
            self.pend[3].load(Relaxed),
        );
        assert!(n > 0, "commit without a pending verify");
        let hi = if prev == 0 { n } else { prev };
        assert!(m >= 1 && m <= hi, "commit({m}) of {hi} lanes");
        self.zero_v(pos0 + m, pos0 + hi);
        self.pos.store(pos0 + m, Relaxed);
        self.cur_slot.store((cur0 + m - 1) % self.n_slots, Relaxed);
        if prev == 0 && self.governor.pending.load(Relaxed) {
            self.governor.commit(m)
        }
        self.pend[3].store(m, Relaxed);
    }

    /// Maximum packed width advertised to the scheduler, including unallocated rows.
    pub fn max_batch_rows(&self) -> usize {
        self.max_batch_rows
    }

    /// Maximum rows owned by one independent verification chain.
    pub fn chain_capacity(&self) -> usize {
        if self.plan.desc.n_recurrent() == 0 {
            MAX_LANES
        } else {
            MAX_LANES.min(self.n_slots)
        }
    }

    /// Admission allowance for a future packed run. The new arena replaces the
    /// old one before use. Count the extra rows plus fresh per-worker vectors.
    pub fn packed_growth_bytes(&self) -> usize {
        let extra = self.max_batch_rows - self.lanes;
        if extra == 0 {
            return 0;
        }
        let d = &self.plan.desc;
        // Only non-recurrent, non-MTP targets grow. Allow for Q/K/V, activations,
        // FFN intermediates, routed outputs, quantization and allocator padding.
        let width = d
            .n_embd
            .max(d.n_head * d.head_dim)
            .max(d.ff_exp)
            .max(d.ff_dense)
            .max(d.ff_shexp)
            .max(d.n_expert)
            .max(QK_K);
        let worker = (24 + d.n_expert_used)
            .saturating_mul(width)
            .saturating_add(self.plan.head_chunk)
            .saturating_mul(4)
            .saturating_add(std::mem::size_of::<ThreadState>());
        self.scratch
            ._state
            .len()
            .div_ceil(self.lanes)
            .saturating_add(worker.saturating_mul(self.threads.len()))
            .saturating_add(self.hidden_tap.stride().saturating_mul(4))
            .saturating_mul(extra)
    }

    // Only scratch is disposable here. Keep the live slot arenas, worker profiles,
    // prefill taps and single-sequence verify depth intact.
    #[cold]
    fn ensure_packed_lanes(&mut self, needed: usize) {
        let lanes = needed.min(self.max_batch_rows);
        let d = &self.plan.desc;
        let scratch = self
            .shape
            .allocate(d, lanes, self.threads.len())
            .expect("packed scratch arena");
        let assignments = lanes * d.n_expert_used;
        let columns = lanes * (d.n_head / d.n_head_kv);
        for worker in &mut self.threads {
            let states = worker.get_mut();
            states.resize_with(lanes, || self.shape.thread(self.plan, lanes, false));
            let first = &mut states[0];
            first
                .moe_tasks
                .reserve_exact(assignments.saturating_sub(first.moe_tasks.len()));
            first
                .uni_e
                .reserve_exact(assignments.saturating_sub(first.uni_e.len()));
            first
                .uni_u
                .reserve_exact((assignments * (d.ff_exp / QK_K)).saturating_sub(first.uni_u.len()));
            if self.kv.any8() {
                first.kv8s = Kv8Scratch::new(self.kv, d.head_dim, columns);
            }
            if self.kv.packed_v() {
                first.kv8acc.resize(kv8::QK * columns, 0.0);
            }
        }
        let tap_len = lanes * self.hidden_tap.stride();
        self.hidden_tap.lane_buf.get_mut().resize(tap_len, 0.0);
        self.scratch = scratch;
        self.lanes = lanes;
    }

    /// One causal copy, with projection panels spanning both attention groups.
    /// Tiled KV8 attention finishes each group and barriers before
    /// the next reads its prefix in the same cache. No separate slots, tree
    /// masks, per-sequence cache ownership changes or approximate head scores.
    pub fn verify_nanbeige_copy<P: Team + ?Sized>(
        &mut self,
        pool: &P,
        tokens: &[u32],
    ) -> Option<[u32; 64]> {
        let n = tokens.len();
        let pos = self.pos();
        let d = &self.plan.desc;
        if d.arch_kind() != crate::desc::Arch::Nanbeige
            || d.num_loops != 2
            || d.n_recurrent() != 0
            || self.mtp.is_some()
            || !self.head_rows.is_empty()
            || self.kv_type() != KvType::KV8
            || !(17..=64).contains(&n)
            || n > self.n_ctx.saturating_sub(pos)
            || n > self.max_batch_rows
            || tokens.iter().any(|&t| t as usize >= d.n_vocab)
            || !self.split_loop_attn_invariant(pos, n - 1, MAX_LANES)
            || (!sched::calibrated_x_plus() && self.fused_at(pos + n - 1, MAX_LANES))
            || !(self.fused_at(pos + n - 1, MAX_LANES)
                || self.tiled_at_lanes(pos + n - 1, MAX_LANES))
        {
            return None;
        }
        #[cfg(feature = "f32-reference")]
        if self.f32_reference.is_some() {
            return None;
        }
        #[cfg(feature = "npu-prefill")]
        if self.npu_prefill.is_some() && !sched::calibrated_x_plus() {
            return None;
        }
        if n > self.lanes {
            let required = self
                .packed_growth_bytes()
                .saturating_add(self.scratch._state.len());
            if crate::weights::mem_available_bytes().unwrap_or_default()
                < (required as u64).saturating_add(512 << 20)
            {
                return None;
            }
            self.ensure_packed_lanes(self.max_batch_rows.min(64));
        }
        let kv = self.primary_kv_backing();
        let mut seqs = [MultiSlotSeqMeta {
            kv,
            lane_start: 0,
            lane_end: n / 2,
        }; MAX_BATCH_SLOTS];
        seqs[1].lane_start = n / 2;
        seqs[1].lane_end = n;
        seqs[1].kv.pos0 += n / 2;
        let mut lane_seq = [(0, 0); MAX_BATCH_ROWS];
        for (i, lane) in lane_seq[..n].iter_mut().enumerate() {
            let group = usize::from(i >= n / 2);
            *lane = (group as u8, (i - seqs[group].lane_start) as u8);
            self.rope_init(i, pos + i);
        }
        let ms = MultiSlotRun {
            routes: None,
            cohorts: [cohort::Group::default(); MAX_BATCH_SLOTS],
            n_seqs: 2,
            seqs,
            lane_seq,
        };
        self.note_kv(pos + n);
        self.reset_cand_vals();
        self.governor.pending.store(false, Relaxed);
        let run = Run {
            phases: self.phases_for_pool(pool),
            toks: tokens,
            pos0: pos,
            head_mask: u32::MAX,
            head_norm: self.plan.out_norm,
            mtp: false,
            seed: false,
            tree: None,
            active_lanes: AtomicUsize::new(n),
            drop_layer: AtomicUsize::new(d.n_layer),
            survivals: None,
            start_at_layer: None,
            stop_after_layer: None,
            lane_offset: 0,
            union_budget: 0,
            replay_router: false,
            exact_copy: true,
            relaxed_head: false,
            multi_slot: Some(&ms),
        };
        self.dispatch_run(pool, &run);
        self.pend[0].store(pos, Relaxed);
        self.pend[1].store(kv.cur_slot, Relaxed);
        self.pend[2].store(n, Relaxed);
        self.pend[3].store(0, Relaxed);
        let mut out = [u32::MAX; 64];
        for (i, id) in out[..n].iter_mut().enumerate() {
            *id = self.gather_argmax(i);
        }
        Some(out)
    }

    /// Strictly-lossless multi-slot packed decode/verify (`B = 1..=MAX_BATCH_SLOTS`):
    /// packs active tokens from `seqs` (each with its own independent [`SlotKv`] or the primary KV
    /// when `slot == None`, and its own logical `pos0`) into ONE shared `thread_run` pass over ONE
    /// target weight store and ONE thread team (tiled SMMLA).
    ///
    /// Every sequence attends strictly to its own KV prefix (zero cross-tenant KV leakage) and
    /// produces 0-ULP bit-identical logits/argmax to isolated `B=1` execution. Positions do not
    /// advance until [`Engine::commit_multi_slot`].
    pub fn verify_multi_slot<P: Team + ?Sized>(
        &mut self,
        pool: &P,
        seqs: &mut [MultiSlotSeq<'_>],
    ) -> MultiSlotVerifyOut {
        self.verify_multi_slot_with_routes(pool, seqs, false)
    }

    /// Collect scheduling hints only when the driver has multiple sweeps to fill.
    #[expect(clippy::needless_range_loop)]
    pub fn verify_multi_slot_with_routes<P: Team + ?Sized>(
        &mut self,
        pool: &P,
        seqs: &mut [MultiSlotSeq<'_>],
        collect: bool,
    ) -> MultiSlotVerifyOut {
        #[cfg(feature = "f32-reference")]
        assert!(
            self.f32_reference.is_none(),
            "f32 reference uses sequential prefill/step, not quantized verify_multi_slot"
        );
        let n_seqs = seqs.len();
        assert!(
            (1..=MAX_BATCH_SLOTS).contains(&n_seqs),
            "verify_multi_slot expects 1..={MAX_BATCH_SLOTS} sequences, got {n_seqs}"
        );
        let needed = seqs.iter().map(|seq| seq.tokens.len()).sum::<usize>();
        assert!(
            needed <= self.max_batch_rows,
            "packed batch exceeds configured capacity"
        );
        if needed > self.lanes {
            self.ensure_packed_lanes(needed);
        }

        let mut toks_buf = [0u32; MAX_BATCH_ROWS];
        let mut lane_starts = [0usize; MAX_BATCH_SLOTS];
        let mut lane_counts = [0usize; MAX_BATCH_SLOTS];
        let mut lane_seq = [(0u8, 0u8); MAX_BATCH_ROWS];
        let dummy_kv = self.primary_kv_backing();
        let mut metas = [MultiSlotSeqMeta {
            kv: dummy_kv,
            lane_start: 0,
            lane_end: 0,
        }; MAX_BATCH_SLOTS];
        let mut primary_used = false;
        let mut seen_arenas = [0usize; MAX_BATCH_SLOTS];
        let mut n_arenas = 0usize;
        let mut total_lanes = 0usize;

        for (s, seq) in seqs.iter_mut().enumerate() {
            let nl = seq.tokens.len();
            assert!(nl >= 1, "verify_multi_slot seq {s} has 0 tokens");
            assert!(
                nl <= MAX_LANES
                    && nl <= self.lanes - total_lanes
                    && (self.plan.desc.n_recurrent() == 0 || nl <= self.n_slots),
                "verify_multi_slot total lanes {} exceeds engine capacity {}",
                total_lanes + nl,
                self.lanes
            );
            let kv = match seq.slot.as_deref_mut() {
                None => {
                    assert!(
                        !primary_used,
                        "verify_multi_slot: duplicate primary slot (None)"
                    );
                    primary_used = true;
                    let pos0 = self.pos.load(Relaxed);
                    assert!(
                        pos0 + nl <= self.n_ctx,
                        "verify_multi_slot seq {s} context full ({} + {nl} > {})",
                        pos0,
                        self.n_ctx
                    );
                    self.note_kv(pos0 + nl);
                    self.primary_kv_backing()
                }
                Some(sl) => {
                    self.check_slot_compat(sl);
                    let base = sl._arena.base() as usize;
                    assert!(
                        !seen_arenas[..n_arenas].contains(&base),
                        "verify_multi_slot: duplicate SlotKv arena"
                    );
                    seen_arenas[n_arenas] = base;
                    n_arenas += 1;
                    let pos0 = sl.pos;
                    assert!(
                        pos0 + nl <= self.n_ctx,
                        "verify_multi_slot seq {s} context full ({} + {nl} > {})",
                        pos0,
                        self.n_ctx
                    );
                    sl.note_kv(pos0 + nl);
                    sl.backing()
                }
            };
            lane_starts[s] = total_lanes;
            lane_counts[s] = nl;
            metas[s] = MultiSlotSeqMeta {
                kv,
                lane_start: total_lanes,
                lane_end: total_lanes + nl,
            };
            for j in 0..nl {
                let gln = total_lanes + j;
                toks_buf[gln] = seq.tokens[j];
                lane_seq[gln] = (s as u8, j as u8);
                self.rope_init(gln, kv.pos0 + j);
            }
            total_lanes += nl;
        }
        self.pend[2].store(0, Relaxed);
        self.reset_cand_vals();
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if let Some(backend) = &mut self.mini {
            let bytes = 2 * (self.kcache.len + self.vcache.len);
            let mut slots = Vec::with_capacity(n_seqs);
            let mut masks = [0; MAX_BATCH_ROWS];
            let mut positions = [0; MAX_BATCH_ROWS];
            for (i, seq) in seqs.iter_mut().enumerate() {
                let arena = match &mut seq.slot {
                    Some(sl) => &sl._arena,
                    None => &self._kv_arena,
                };
                let base = metas[i].kv.pos0;
                let rows = lane_counts[i];
                assert!(arena.len() >= bytes);
                for j in 0..rows {
                    masks[lane_starts[i] + j] = u32::MAX >> (31 - j);
                    positions[lane_starts[i] + j] = (base + j) as u32;
                }
                // SAFETY: unique arenas checked above, with the F16 plane
                // layout validated at install and by check_slot_compat.
                let kv = unsafe { std::slice::from_raw_parts_mut(arena.base(), bytes) };
                slots.push(MiniSlot { base, rows, kv });
            }
            let n = total_lanes;
            let stride = self.hidden_tap.stride();
            // SAFETY: exclusive run with scratch grown to cover all n rows.
            let (logits, hidden) = unsafe {
                (
                    self.scratch.logits.raw.at(0..n * 130560),
                    self.scratch.hout.raw.at(0..n * 2048),
                )
            };
            backend
                .get_mut()
                .unwrap()
                .run(MiniBurst {
                    chain: None,
                    exact_copy: false,
                    relaxed: false,
                    routed_k: 0,
                    slots: &mut slots,
                    top: None,
                    tokens: &toks_buf[..n],
                    masks: &masks[..n],
                    pos_ids: &positions[..n],
                    base: 0,
                    stride: self.v_stride,
                    kv: &mut [],
                    logits,
                    taps: &mut self.hidden_tap.lane_buf.get_mut()[..n * stride],
                    hidden,
                })
                .expect("packed resident MiniCPM5 command failed");
            let mut argmax = [u32::MAX; MAX_BATCH_ROWS];
            for (i, row) in logits.as_chunks::<130560>().0.iter().enumerate() {
                assert!(row.iter().all(|v| v.is_finite()));
                let mut best = (f32::NEG_INFINITY, u32::MAX);
                let mut second = best;
                head_top2(row, 0, &mut best, &mut second);
                argmax[i] = best.1;
                // SAFETY: no worker owns these lanes after synchronous completion.
                unsafe {
                    self.scratch
                        .argmax
                        .at(i, 0..2)
                        .copy_from_slice(&[best, second]);
                }
            }
            self.last_run_nthreads.store(1, Relaxed);
            self.last_verify_drop_layer.store(28, Relaxed);
            return MultiSlotVerifyOut {
                routes: [[0; 4]; MAX_BATCH_SLOTS],
                argmax,
                lane_starts,
                lane_counts,
                n_seqs,
            };
        }
        let phases = self.phases_for_pool(pool);
        let cohorts = if n_seqs >= 2 && self.cohort != cohort::Mode::Off {
            let groups = cohort::group_by_image(&self.fork_range, seqs);
            if self.cohort != cohort::Mode::On
                && (!self.cohort.auto_team(pool.nthreads())
                    || !cohort::measured_shape(&groups[0], &metas[..n_seqs]))
            {
                [cohort::Group::default(); MAX_BATCH_SLOTS]
            } else {
                groups
            }
        } else {
            [cohort::Group::default(); MAX_BATCH_SLOTS]
        };
        let ms = MultiSlotRun {
            routes: collect
                .then(|| std::array::from_fn(|_| std::array::from_fn(|_| AtomicU64::new(0)))),
            cohorts,
            n_seqs,
            seqs: metas,
            lane_seq,
        };
        let run = Run {
            phases,
            toks: &toks_buf[..total_lanes],
            pos0: metas[0].kv.pos0,
            head_mask: lanes_mask(total_lanes),
            head_norm: self.plan.out_norm,
            mtp: false,
            seed: false,
            tree: None,
            active_lanes: AtomicUsize::new(total_lanes),
            drop_layer: AtomicUsize::new(self.plan.desc.n_layer),
            survivals: None,
            start_at_layer: None,
            stop_after_layer: None,
            lane_offset: 0,
            union_budget: 0,
            replay_router: false,
            exact_copy: false,
            relaxed_head: true,
            multi_slot: Some(&ms),
        };
        self.dispatch_run(pool, &run);
        self.last_verify_drop_layer
            .store(run.drop_layer.load(Relaxed), Relaxed);
        let mut argmax = [u32::MAX; MAX_BATCH_ROWS];
        for (ln, o) in argmax.iter_mut().enumerate().take(total_lanes) {
            *o = self.gather_argmax(ln);
        }
        MultiSlotVerifyOut {
            routes: ms.routes.map_or([[0; 4]; MAX_BATCH_SLOTS], |rows| {
                rows.map(|row| row.map(AtomicU64::into_inner))
            }),
            argmax,
            lane_starts,
            lane_counts,
            n_seqs,
        }
    }

    /// Commit `keep_counts[s]` (`1..=seqs[s].tokens.len()`) tokens for every sequence in `seqs`
    /// after [`Engine::verify_multi_slot`]: zeroes rejected V rows in each slot's own KV cache and
    /// advances each slot's `pos` and recurrent `cur_slot` independently.
    pub fn commit_multi_slot(&self, seqs: &mut [MultiSlotSeq<'_>], keep_counts: &[usize]) {
        self.clear_cpm5_draft();
        assert_eq!(
            seqs.len(),
            keep_counts.len(),
            "commit_multi_slot len mismatch"
        );
        for (s, (seq, &keep)) in seqs.iter_mut().zip(keep_counts.iter()).enumerate() {
            let n = seq.tokens.len();
            assert!(
                keep >= 1 && keep <= n,
                "commit_multi_slot seq {s}: keep {keep} out of 1..={n}"
            );
            match seq.slot.as_deref_mut() {
                None => {
                    let pos0 = self.pos.load(Relaxed);
                    let cur0 = self.cur_slot.load(Relaxed);
                    self.zero_v(pos0 + keep, pos0 + n);
                    self.pos.store(pos0 + keep, Relaxed);
                    self.cur_slot
                        .store((cur0 + keep - 1) % self.n_slots, Relaxed);
                }
                Some(sl) => {
                    self.check_slot_compat(sl);
                    let pos0 = sl.pos;
                    let cur0 = sl.cur_slot;
                    self.zero_v_kv(pos0 + keep, pos0 + n, sl.vcache, sl.vcache8);
                    sl.pos = pos0 + keep;
                    sl.cur_slot = (cur0 + keep - 1) % self.n_slots;
                }
            }
        }
    }

    /// Run the MTP head over `toks` at positions pos0.. with input hidden states `hs` (one
    /// per lane). Writes the MTP KV at those positions; `hidden(ln)` is its h_nextn. With
    /// `head_last`, returns the argmax of the last lane's logits (else u32::MAX).
    pub fn mtp_run<P: Team + ?Sized>(
        &self,
        pool: &P,
        toks: &[u32],
        pos0: usize,
        hs: &[&[f32]],
        head_last: bool,
    ) -> u32 {
        let m = self.mtp.as_ref().expect("engine has no MTP head");
        let n = toks.len();
        assert!(n >= 1 && n <= self.lanes && hs.len() == n);
        assert!(pos0 + n <= self.n_ctx);
        self.note_kv(pos0 + n);
        let ne = self.plan.desc.n_embd;
        for (ln, h) in hs.iter().enumerate() {
            // SAFETY: no run in flight.
            unsafe { self.scratch.hin.at(ln, 0..ne).copy_from_slice(&h[..ne]) };
            self.rope_init(ln, pos0 + ln);
        }
        let run = Run {
            phases: &m.phases,
            toks,
            pos0,
            head_mask: if head_last { 1u32 << (n - 1) } else { 0 },
            head_norm: m.w.head_norm,
            mtp: true,
            seed: false,
            tree: None,
            active_lanes: AtomicUsize::new(n),
            drop_layer: AtomicUsize::new(self.plan.desc.n_layer),
            survivals: None,
            start_at_layer: None,
            stop_after_layer: None,
            lane_offset: 0,
            union_budget: 0,
            replay_router: false,
            exact_copy: false,
            relaxed_head: true,
            multi_slot: None,
        };
        assert_eq!(pool.nthreads(), self.plan.nthreads);
        self.dispatch_run(pool, &run);
        if head_last {
            self.gather_argmax(n - 1)
        } else {
            u32::MAX
        }
    }

    /// Seed the MTP KV at positions pos0.. with the pairs (toks[i], hs[i]): only what later
    /// drafts read from these positions (eh_proj entry, attn_norm, K and V of the MTP layer),
    /// with the same code and arithmetic as [`Engine::mtp_run`], so the cache rows are the bits a
    /// full MTP run writes. No Q, attention, MoE or head. `hidden()` is not updated.
    pub fn mtp_seed<P: Team + ?Sized>(&self, pool: &P, toks: &[u32], pos0: usize, hs: &[&[f32]]) {
        let m = self.mtp.as_ref().expect("engine has no MTP head");
        let n = toks.len();
        assert!(n >= 1 && n <= self.lanes && hs.len() == n);
        assert!(pos0 + n <= self.n_ctx);
        self.note_kv(pos0 + n);
        let ne = self.plan.desc.n_embd;
        for (ln, h) in hs.iter().enumerate() {
            // SAFETY: no run in flight.
            unsafe { self.scratch.hin.at(ln, 0..ne).copy_from_slice(&h[..ne]) };
            self.rope_init(ln, pos0 + ln);
        }
        let run = Run {
            phases: &m.phases,
            toks,
            pos0,
            head_mask: 0,
            head_norm: m.w.head_norm,
            mtp: true,
            seed: true,
            tree: None,
            active_lanes: AtomicUsize::new(n),
            drop_layer: AtomicUsize::new(self.plan.desc.n_layer),
            survivals: None,
            start_at_layer: None,
            stop_after_layer: None,
            lane_offset: 0,
            union_budget: 0,
            replay_router: false,
            exact_copy: false,
            relaxed_head: true,
            multi_slot: None,
        };
        assert_eq!(pool.nthreads(), self.plan.nthreads);
        self.dispatch_run(pool, &run);
    }

    /// Configured coarse row count, or zero for static scheduling.
    pub fn dynamic_tile_rows(&self) -> usize {
        self.tiles.rows
    }

    pub fn profile_sum(&self) -> Vec<Prof> {
        // SAFETY: called by the owner thread between runs.
        self.threads
            .iter()
            .map(|c| unsafe { (&*c.get())[0].prof.clone() })
            .collect()
    }
    pub fn reset_profile(&self) {
        for c in &self.threads {
            // SAFETY: as above.
            unsafe { (&mut *c.get())[0].prof = Prof::default() };
        }
    }

    #[inline]
    fn tr(&self, name: &str, il: Option<usize>, total: usize, off: usize, data: &[f32]) {
        if let Some(t) = &self.trace {
            t.put(name, il, total, off, data);
        }
    }

    #[inline]
    fn dispatch_run<P: Team + ?Sized>(&self, pool: &P, run: &Run<'_>) {
        // MTP uses its own weights and must not evict the target between drafts.
        if !run.mtp {
            self.ws.select_streaming(
                (1..=16).contains(&run.toks.len()) && self.ws.streams_for_capacity(self.n_slots),
            );
        }
        self.last_run_nthreads.store(pool.nthreads(), Relaxed);
        let placement = if self.cluster_local
            && run.toks.len() <= 16
            && pool.pinned_cpus().len() == pool.nthreads()
        {
            let slot = usize::from(pool.nthreads() != self.plan.nthreads);
            let p = self.moe_placement[slot]
                .get_or_init(|| cluster::Placement::probe(pool.pinned_cpus()));
            // Static cluster partitioning helps 3+ cluster topologies, whereas
            // 2-cluster 7-core Snapdragon hosts run faster with flat dynamic stealing.
            (p.matches(pool.pinned_cpus()) && (!sched::is_snapdragon() || p.n_l2_clusters > 2))
                .then_some(p)
        } else {
            None
        };
        if self.tiles.rows != 0 {
            self.tiles.head.store(0, Relaxed);
        }
        // Use the same arena slot as prompt prefill. A short prompt can
        // leave the slot smaller than the following speculative burst.
        #[cfg(feature = "npu-prefill")]
        let mut arena = self
            .resident_copy_ready(run)
            .then(|| {
                self.pf[usize::from(pool.nthreads() != self.plan.nthreads)]
                    .try_lock()
                    .ok()
            })
            .flatten();
        #[cfg(feature = "npu-prefill")]
        let copy_pf = arena
            .as_mut()
            .map(|a| self.copy_verify_scratch(a, pool.nthreads(), run.toks.len()));
        #[cfg(feature = "npu-prefill")]
        {
            self.verifying_on_npu
                .store(self.verify_on_npu(run), Relaxed);
            self.verifying_copy_moe.store(copy_pf.is_some(), Relaxed);
        }
        #[cfg(feature = "npu-prefill")]
        let _copy_lease = copy_pf.map(|_| self.npu_prefill.as_ref().unwrap().begin_verify_lease());
        // Select once per dispatch. The default phase loop has no clock,
        // lock or per-phase calibration branch.
        let execute = if self.calibration.is_some() {
            Self::thread_run::<false, true>
        } else {
            Self::thread_run::<false, false>
        };
        pool.run_job(&|ctx: &mut Ctx| {
            execute(
                self,
                ctx,
                run,
                &[],
                placement,
                #[cfg(feature = "npu-prefill")]
                copy_pf,
            )
        });
        #[cfg(feature = "npu-prefill")]
        {
            self.verifying_on_npu.store(false, Relaxed);
            self.verifying_copy_moe.store(false, Relaxed);
        }
    }

    #[cfg(feature = "npu-prefill")]
    fn verify_on_npu(&self, run: &Run<'_>) -> bool {
        let active = run.toks.len();
        self.plan.desc.n_recurrent() == 0
            && !run.mtp
            && !run.seed
            && run.lane_offset == 0
            && self.trace.is_none()
            && active >= crate::npu_prefill::NPU_DENSE_VERIFY_MIN_T
            && self.npu_prefill.as_ref().is_some_and(|p| {
                if p.is_failed() {
                    return false;
                }
                if let Some(ms) = run.multi_slot {
                    // Approximate HMX is never a strict target. Only dispatch
                    // homogeneous relaxed batches with a full hardware tile.
                    let min_rows = 32;
                    #[cfg(test)]
                    let min_rows = if self.batch_probe_quarter_tile {
                        8
                    } else {
                        min_rows
                    };
                    self.batch_npu
                        && self.is_fast_mode()
                        && !run.exact_copy
                        && ms.n_seqs >= 2
                        && active >= min_rows
                } else {
                    self.npu_dense_verify_active(active)
                }
            })
    }

    #[cfg(feature = "npu-prefill")]
    fn resident_copy_ready(&self, run: &Run<'_>) -> bool {
        run.exact_copy
            && !run.replay_router
            && run.multi_slot.is_none()
            && run.lane_offset == 0
            && self.resident_copy_verify_active(run.toks.len())
    }

    fn thread_run<const SHARD: bool, const CALIBRATE: bool>(
        &self,
        ctx: &mut Ctx,
        run: &Run,
        input: &[f32],
        placement: Option<&cluster::Placement>,
        #[cfg(feature = "npu-prefill")] copy_pf: Option<&prefill::Pf>,
    ) {
        #[cfg(all(any(target_os = "linux", target_os = "macos"), target_arch = "aarch64"))]
        if !run.mtp
            && !self.streams_experts()
            && (if sched::is_snapdragon() {
                (1..=64).contains(&run.toks.len())
            } else {
                (1..=16).contains(&run.toks.len()) && self.plan.desc.arch == "minicpm5_moe"
            })
        {
            // On Snapdragon Oryon, share the short-phase wait policy across dense
            // looped models (e.g. Nanbeige) and 1..=64 MoE decode/verify rows;
            // keep the pre-existing minicpm5_moe 1..=16 scope on other platforms.
            ctx.use_short_phase_barriers();
        }
        let tid = ctx.tid;
        // SAFETY: ThreadStates of `tid` are used only by this worker.
        let all = unsafe { &mut *self.threads[tid].get() };
        let mut active = run.toks.len();
        for ts in &mut all[..active] {
            ts.acts.packed_norm = None;
        }
        let observer = if tid == 0
            && !SHARD
            && !run.mtp
            && run.head_mask != 0
            && active <= 16
            && run.start_at_layer.is_none()
            && run.stop_after_layer.is_none()
        {
            DECODE_OBSERVER.get()
        } else {
            None
        };
        let mut calibration = self
            .calibration
            .as_ref()
            .filter(|_| {
                CALIBRATE
                    && tid == 0
                    && !SHARD
                    && !run.mtp
                    && run.head_mask != 0
                    && run.start_at_layer.is_none()
                    && run.stop_after_layer.is_none()
            })
            .map(|_| {
                (
                    Vec::<(usize, usize, std::time::Duration)>::with_capacity(
                        self.plan.desc.n_layer,
                    ),
                    None::<(usize, usize, std::time::Instant)>,
                )
            });
        let started = observer.map(|_| ticks()).unwrap_or_default();
        let sample = observer.is_some() && all[0].prof.tokens.is_multiple_of(32);
        let mut spans = sample.then(Prof::default);
        let prof = self.cfg.profile;
        if run.mtp {
            self.mtp_entry(&mut all[..active], tid, run.toks);
            ctx.barrier();
        }
        if run.seed {
            let tss = &mut all[..active];
            // MTP KV seeding: the AttnQkv phase without Q, then the designated K writes
            let (Work::AttnQkv { k_rows, v_rows, .. }, Work::AttnCore { qheads }) =
                (&run.phases[0].work[tid], &run.phases[1].work[tid])
            else {
                panic!("MTP phases: AttnQkv, AttnCore first")
            };
            let l = run.phases[0].layer;
            let lt = self.layer(l);
            for (ln, ts) in tss.iter_mut().enumerate() {
                self.layer_entry(ts, l, run.toks[ln], ln);
                self.norm(ts, None, lt.attn_norm);
            }
            self.attn_kv(tss, l, run.pos0, k_rows.clone(), v_rows.clone(), None);
            ctx.barrier();
            self.write_k(tss, l, run.pos0, qheads.clone());
            return;
        }
        let use_moe_fused = self.plan.desc.ff_shexp > 0 && self.moe_fused && self.trace.is_none();
        let mut pending_moe_reduce: Option<usize> = None;
        let mut qkv_row_split = false;
        let mut skip_next_attn_out = false;
        let mut skip_next_dense_down = false;
        #[cfg(feature = "npu-prefill")]
        let npu_dense_verify = self.verifying_on_npu.load(Relaxed);
        #[cfg(not(feature = "npu-prefill"))]
        let npu_dense_verify = false;
        for (pi, phase) in run.phases.iter().enumerate() {
            if let Some(start_l) = run.start_at_layer {
                if phase.kind != PhaseKind::Head && phase.layer < start_l {
                    continue;
                }
            }
            if let Some(stop_l) = run.stop_after_layer {
                if phase.kind != PhaseKind::Head && phase.layer > stop_l {
                    continue;
                }
            }
            if phase.kind == PhaseKind::Head && run.head_mask == 0 && !run.mtp {
                continue;
            }
            if phase.kind == PhaseKind::MoeDown && use_moe_fused {
                continue;
            }
            if phase.kind == PhaseKind::AttnOut && skip_next_attn_out {
                skip_next_attn_out = false;
                continue;
            }
            if phase.kind == PhaseKind::DenseDown && skip_next_dense_down {
                skip_next_dense_down = false;
                continue;
            }
            #[cfg(feature = "npu-prefill")]
            if let Some(pf) = copy_pf {
                // The prefill MoE pass includes routing through residual
                // addition and publishes x2 before the next attention phase.
                if phase.kind == PhaseKind::MoeGateUp {
                    continue;
                }
                if phase.kind == PhaseKind::MoeRouter {
                    self.resident_copy_moe(ctx, pf, phase.layer, active);
                    continue;
                }
            }
            let tss = &mut all[..active];
            if let Some((samples, last)) = &mut calibration {
                if last.is_none_or(|(l, _, _)| l != phase.layer) || phase.kind == PhaseKind::Head {
                    if let Some((layer, width, start)) = last.take() {
                        samples.push((layer, width, start.elapsed()));
                    }
                    if phase.kind != PhaseKind::Head {
                        *last = Some((phase.layer, active, std::time::Instant::now()));
                    }
                }
            }
            let t0 = if prof || sample { ticks() } else { 0 };
            let w = &phase.work[tid];
            let l = phase.layer;
            if prof {
                // counters of work outside the phases (MTP entry, prefill) are dropped
                prof_take(&PROF_BYTES);
                prof_take(&PROF_IWAIT);
                prof_take(&PROF_SUB0);
                self.prof_phase_bytes(phase.kind, w, l, run.pos0, tss.len());
            }
            // Head-split and row-split QKV must consume the same boundary.
            let enter_attention = |tss: &mut [ThreadState], prev: Option<usize>| {
                if let Some(prev_l) = prev {
                    let next = self.layer(l);
                    let norm =
                        (self.cpm5_norm && self.q8_attention(next)).then_some(next.attn_norm);
                    self.moe_reduce_into_xin(tss, prev_l, tid, run.lane_offset, norm);
                } else if SHARD && !input.is_empty() && run.start_at_layer == Some(l) {
                    for (ts, row) in tss
                        .iter_mut()
                        .zip(input.chunks_exact(self.plan.desc.n_embd))
                    {
                        ts.xin.copy_from_slice(row);
                    }
                } else {
                    for (ln, ts) in tss.iter_mut().enumerate() {
                        self.layer_entry(ts, l, run.toks[ln], ln);
                    }
                }
                // Same residual as hidden_tap.slot(25), already complete in
                // worker zero's private input. Avoid a prompt-sized tap buffer.
                #[cfg(feature = "npu-device")]
                if tid == 0
                    && l == 26
                    && !SHARD
                    && run.multi_slot.is_none()
                    && !tss.is_empty()
                    && !run.mtp
                {
                    if let Some(d) = &self.cpm5_draft {
                        if let Ok(mut port) = d.port.lock() {
                            port.submit_vtcm_draft_async(
                                &tss[tss.len() - 1].xin[..self.plan.desc.n_embd],
                            );
                        }
                    }
                }
            };
            if self.tiles.rows != 0 && tid == 0 {
                match phase.kind {
                    PhaseKind::AttnQkv => {
                        self.tiles.out.store(0, Relaxed);
                        self.tiles.gate.store(0, Relaxed);
                        self.tiles.down.store(0, Relaxed);
                    }
                    PhaseKind::AttnCore => self.tiles.qkv.store(0, Relaxed),
                    _ => {}
                }
            }
            match (phase.kind, w) {
                (PhaseKind::AttnQkv, Work::AttnQkv { .. } | Work::AttnQkvRowSplit { .. })
                    if self.tiles.rows != 0 && !run.mtp && !npu_dense_verify && active <= 16 =>
                {
                    enter_attention(tss, pending_moe_reduce.take());
                    let lt = self.layer(l);
                    self.attn_norm(tss, lt);
                    let Mixer::Attention {
                        q,
                        gate: Some(gate),
                        ..
                    } = lt.mixer
                    else {
                        unreachable!()
                    };
                    let nq = self.plan.desc.n_head * self.plan.desc.head_dim;
                    let nk = self.plan.desc.n_head_kv * self.plan.desc.head_dim;
                    for r in self.tiles.ranges(&self.tiles.qkv, nq + nk, 0..0, 8) {
                        if r.start < nq {
                            self.attn_q_gate(tss, self.w(q), self.w(gate), r, true);
                        } else {
                            let kv = r.start - nq..r.end - nq;
                            self.attn_kv(tss, l, run.pos0, kv.clone(), kv, run.multi_slot);
                        }
                    }
                    qkv_row_split = true;
                }
                (PhaseKind::RecMix, Work::RecMix { kheads }) => {
                    if let Some(prev_l) = pending_moe_reduce.take() {
                        self.moe_reduce_into_xin(tss, prev_l, tid, run.lane_offset, None);
                    } else {
                        for (ln, ts) in tss.iter_mut().enumerate() {
                            self.layer_entry(ts, l, run.toks[ln], ln);
                        }
                    }
                    self.rec_mix(tss, l, tid, kheads.clone(), run.multi_slot);
                }
                (PhaseKind::RecOut, Work::RecOut { rows }) => {
                    self.mixer_out(tss, l, tid, rows.clone())
                }
                (
                    PhaseKind::AttnQkv,
                    Work::AttnQkv {
                        qheads,
                        k_rows,
                        v_rows,
                    },
                ) => {
                    enter_attention(tss, pending_moe_reduce.take());
                    #[cfg(feature = "npu-prefill")]
                    if npu_dense_verify
                        && self.attn_qkv_npu_verify(
                            ctx,
                            tss,
                            l,
                            tid,
                            run,
                            qheads.clone(),
                            k_rows.clone(),
                            v_rows.clone(),
                        )
                    {
                        qkv_row_split = false;
                    } else {
                        self.attn_qkv(
                            tss,
                            l,
                            tid,
                            run.pos0,
                            qheads.clone(),
                            k_rows.clone(),
                            v_rows.clone(),
                            run.multi_slot,
                        );
                        qkv_row_split = false;
                    }
                    #[cfg(not(feature = "npu-prefill"))]
                    {
                        let _ = npu_dense_verify;
                        self.attn_qkv(
                            tss,
                            l,
                            tid,
                            run.pos0,
                            qheads.clone(),
                            k_rows.clone(),
                            v_rows.clone(),
                            run.multi_slot,
                        );
                        qkv_row_split = false;
                    }
                }
                (
                    PhaseKind::AttnQkv,
                    Work::AttnQkvRowSplit {
                        q_rows,
                        k_rows,
                        v_rows,
                        ..
                    },
                ) => {
                    enter_attention(tss, pending_moe_reduce.take());
                    self.attn_qkv_row_split(
                        tss,
                        l,
                        tid,
                        run.pos0,
                        q_rows.clone(),
                        k_rows.clone(),
                        v_rows.clone(),
                        run.multi_slot,
                    );
                    qkv_row_split = true;
                }
                (PhaseKind::AttnCore, Work::AttnCore { qheads }) => {
                    let rs = std::mem::take(&mut qkv_row_split);
                    if let Some(ms) = run.multi_slot {
                        if rs {
                            self.attn_qkv_post(tss, l, qheads.clone(), false);
                        }
                        self.attn_core_multi_slot(ctx, tss, l, qheads.clone(), rs, ms);
                    } else {
                        let fused_out_rows = if self.tq4.is_none()
                            && active == 1
                            && run.tree.is_none()
                            && self.can_fuse_attn_out(run.pos0)
                        {
                            match run.phases.get(pi + 1) {
                                Some(next_p)
                                    if next_p.kind == PhaseKind::AttnOut && next_p.layer == l =>
                                {
                                    match &next_p.work[tid] {
                                        Work::AttnOut { rows } => {
                                            skip_next_attn_out = true;
                                            Some(rows.clone())
                                        }
                                        _ => None,
                                    }
                                }
                                _ => None,
                            }
                        } else {
                            None
                        };
                        if rs {
                            self.attn_qkv_post(
                                tss,
                                l,
                                qheads.clone(),
                                fused_out_rows.is_some() && !self.kv.any8(),
                            );
                        }
                        self.attn_core(
                            ctx,
                            tss,
                            l,
                            run.pos0,
                            qheads.clone(),
                            rs,
                            run.tree.as_ref(),
                            fused_out_rows,
                        )
                    }
                }
                (PhaseKind::AttnOut, Work::AttnOut { rows }) => {
                    #[cfg(feature = "npu-prefill")]
                    if npu_dense_verify && self.mixer_out_npu_verify(ctx, tss, l, tid) {
                        // Done on Hexagon HMX; `phase.barrier_after` publishes `self.scratch.x1`.
                    } else {
                        self.mixer_out(tss, l, tid, rows.clone());
                    }
                    #[cfg(not(feature = "npu-prefill"))]
                    self.mixer_out(tss, l, tid, rows.clone());
                    if self.plan.desc.is_gemma() {
                        self.finish_residual(ctx, tss, l, 0);
                    }
                }
                (PhaseKind::MoeRouter, Work::MoeRouter { rows, sh_rows }) => {
                    if use_moe_fused && tid == 0 {
                        self.moe_next.store(0, Relaxed);
                        if placement.is_some() {
                            for queue in &self.moe_cluster_next {
                                queue.next.store(0, Relaxed);
                            }
                        }
                    }
                    self.moe_router(tss, l, tid, ctx.nthreads, rows.clone(), sh_rows.clone())
                }
                (PhaseKind::MoeGateUp, Work::MoeGateUp { units }) => {
                    if use_moe_fused {
                        active = self.moe_fused_run(ctx, tss, l, tid, run, placement);
                        pending_moe_reduce = Some(l);
                    } else {
                        active = self.moe_gate_up(tss, l, tid, ctx.nthreads, units.clone(), run);
                    }
                }
                (PhaseKind::MoeDown, Work::MoeDown { rows }) => {
                    self.moe_down(tss, l, rows.clone(), run.lane_offset)
                }
                #[cfg(feature = "llm-vulkan")]
                (PhaseKind::DenseGateUp, Work::DenseGateUp { .. })
                    if self.vk_dense(ctx, tss, l) =>
                {
                    skip_next_dense_down = true;
                }
                (PhaseKind::DenseGateUp, Work::DenseGateUp { rows }) => {
                    #[cfg(feature = "npu-prefill")]
                    if npu_dense_verify && self.dense_ffn_npu_verify(ctx, tss, l, tid) {
                        skip_next_dense_down = true;
                    } else {
                        self.dense_gate_up(tss, l, tid, rows.clone());
                    }
                    #[cfg(not(feature = "npu-prefill"))]
                    self.dense_gate_up(tss, l, tid, rows.clone());
                }
                (PhaseKind::DenseDown, Work::DenseDown { rows }) => {
                    for tile in
                        self.tiles
                            .ranges(&self.tiles.down, self.plan.desc.n_embd, rows.clone(), 8)
                    {
                        self.dense_down(tss, l, tile, run.lane_offset);
                    }
                    if self.plan.desc.is_gemma() {
                        self.finish_residual(ctx, tss, l, 1);
                    }
                }
                (PhaseKind::Head, Work::Head { rows }) => {
                    let xin_ready = if let Some(prev_l) = pending_moe_reduce.take() {
                        let norm =
                            (self.cpm5_norm && !run.mtp && self.only_q8k(self.w(self.plan.output)))
                                .then_some(run.head_norm);
                        self.moe_reduce_into_xin(tss, prev_l, tid, run.lane_offset, norm);
                        true
                    } else {
                        false
                    };
                    let mask = run.head_mask & lanes_mask(active);
                    #[cfg(feature = "npu-prefill")]
                    if npu_dense_verify
                        && !run.mtp
                        && mask.count_ones() as usize >= crate::npu_prefill::NPU_DENSE_VERIFY_MIN_T
                        && self.head_npu_verify(
                            ctx,
                            run,
                            tss,
                            tid,
                            rows.clone(),
                            mask,
                            run.head_norm,
                            xin_ready,
                        )
                    {
                        // Done on Hexagon HMX.
                    } else {
                        self.head_dispatch(
                            ctx,
                            run,
                            tss,
                            tid,
                            rows.clone(),
                            mask,
                            active,
                            xin_ready,
                        );
                    }
                    #[cfg(not(feature = "npu-prefill"))]
                    self.head_dispatch(ctx, run, tss, tid, rows.clone(), mask, active, xin_ready);
                }
                (k, w) => panic!("plan mismatch: {k:?} with {w:?}"),
            }
            if prof {
                let t1 = ticks();
                if phase.barrier_after {
                    ctx.barrier();
                }
                let t2 = ticks();
                let k = phase.kind.index();
                let iw = prof_take(&PROF_IWAIT).min(t1 - t0);
                let p = &mut all[0].prof;
                if let Some(s) = &mut spans {
                    s.phase_work[k] += t1 - t0 - iw;
                    s.phase_wait[k] += t2 - t1 + iw;
                }
                p.phase_work[k] += t1 - t0 - iw;
                p.phase_wait[k] += t2 - t1 + iw;
                p.phase_bytes[k] += prof_take(&PROF_BYTES);
                if phase.kind == PhaseKind::RecMix {
                    let g = prof_take(&PROF_SUB0).min(t1 - t0 - iw);
                    p.sub_work[0] += g;
                    p.sub_work[1] += t1 - t0 - iw - g;
                }
            } else if let Some(s) = &mut spans {
                let t1 = ticks();
                if phase.barrier_after {
                    ctx.barrier();
                }
                let k = phase.kind.index();
                s.phase_work[k] += t1 - t0;
                s.phase_wait[k] += ticks() - t1;
            } else if phase.barrier_after {
                ctx.barrier();
            }
        }
        if let Some((mut samples, last)) = calibration {
            if let Some((layer, width, start)) = last {
                samples.push((layer, width, start.elapsed()));
            }
            if let Some(lock) = &self.calibration {
                let mut costs = lock.lock().unwrap_or_else(|e| e.into_inner());
                for (layer, width, dur) in samples {
                    if let Some(c) = costs.get_mut(layer) {
                        c.observe(width, dur);
                    }
                }
            }
        }
        if let Some(record) = observer {
            record(ticks() - started, spans.as_ref());
        }
        all[0].prof.tokens += 1;
    }

    /// OD-1: a barrier inside a phase; its wait is counted as wait, not work, when profiling.
    #[inline]
    fn ibar(&self, ctx: &mut Ctx) {
        if self.cfg.profile {
            let t = ticks();
            ctx.barrier();
            prof_add(&PROF_IWAIT, ticks() - t);
        } else {
            ctx.barrier();
        }
    }

    /// OD-1: bytes of `rows` weight rows (of one expert) read once.
    #[inline]
    fn prof_w(&self, w: &WeightRef, rows: usize) {
        if self.cfg.profile {
            let rb = w.bytes / w.n_expert.max(1) / w.rows.max(1);
            prof_add(&PROF_BYTES, (rows * rb) as u64);
        }
    }

    /// OD-1: non-weight bytes of this thread's share of a phase (KV rows, delta-net state).
    fn prof_phase_bytes(&self, kind: PhaseKind, w: &Work, l: usize, pos0: usize, lanes: usize) {
        let d = &self.plan.desc;
        match (kind, w) {
            (PhaseKind::AttnCore, Work::AttnCore { qheads }) => {
                // K and V of positions < pos0 + lanes, each row once for its query-head group
                let hd = d.head_dim;
                let kb = if self.kv.k8() {
                    kv8::row_bytes(hd)
                } else {
                    2 * hd
                };
                let vb = if self.kv.packed_v() {
                    self.kv.packed_v_bytes(hd)
                } else {
                    2 * hd
                };
                let total = d.n_head_kv * (pos0 + lanes) * (kb + vb);
                prof_add(&PROF_BYTES, (total * qheads.len() / d.n_head.max(1)) as u64);
            }
            (PhaseKind::RecMix, Work::RecMix { kheads }) => {
                // delta-net state (f32 hv x hv per value head) read per lane
                let (nk, nv, hv) = (d.ssm_n_kheads, d.ssm_n_vheads, d.ssm_head_v_dim());
                let vh = kheads.len() * (nv / nk.max(1));
                prof_add(&PROF_BYTES, (vh * hv * hv * 4 * lanes) as u64);
            }
            _ => {}
        }
        let _ = l;
    }

    /// Layer input: the token embedding (layer 0) or the previous layer's output (applying
    /// `output_norm` between loop passes on looped transformers when `!skip_loop_final_norm`).
    fn layer_entry(&self, ts: &mut ThreadState, l: usize, token: u32, ln: usize) {
        if l == 0 {
            self.embed(ts, token);
            if self.trace.is_some() {
                self.tr("model.input_embed", None, ts.xin.len(), 0, &ts.xin.clone());
            }
        } else {
            // SAFETY: x2 complete (MoeDown/DenseDown barrier) and read-only until the next Down.
            let prev = unsafe { self.scratch.x2.at(ln, 0..self.plan.desc.n_embd) };
            if self.plan.desc.inter_loop_norm_after(l - 1) {
                let w = self.w(self.plan.out_norm).f32_slice();
                ops::rms_norm_mul(prev, w, &mut ts.xin, self.plan.desc.rms_eps);
            } else {
                ts.xin.copy_from_slice(prev);
            }
        }
    }

    fn embed(&self, ts: &mut ThreadState, token: u32) {
        let r = self.ws.get(self.plan.embd);
        let row = self.ws.embedding_row(self.plan, token as usize);
        kernels_sys::dequantize_row(r.qtype(), row, &mut ts.xin);
        self.plan.desc.scale_embedding(&mut ts.xin);
    }

    /// xn = rms_norm(src) * w; invalidates the activation cache.
    fn norm(&self, ts: &mut ThreadState, src: Option<&[f32]>, wid: usize) {
        let w = self.w(wid).f32_slice();
        let eps = self.plan.desc.rms_eps;
        match src {
            Some(s) => ops::rms_norm_mul(s, w, &mut ts.xn, eps),
            None => ops::rms_norm_mul(&ts.xin, w, &mut ts.xn, eps),
        }
        ts.acts.invalidate();
    }

    #[inline]
    fn cpu_projection_available(&self) -> bool {
        #[cfg(feature = "f32-reference")]
        if self.f32_reference.is_some() {
            return false;
        }
        self.trace.is_none()
    }

    /// Only omit the normalized float row when every consumer reads Q8_K.
    /// The optional NPU routes can consume float input even for packed weights.
    #[inline]
    fn only_q8k(&self, w: &WeightRef) -> bool {
        #[cfg(feature = "npu-prefill")]
        if self
            .npu_prefill
            .as_ref()
            .is_some_and(|p| self.verifying_on_npu.load(Relaxed) || p.cpu_f32_selected(w.ptr, true))
        {
            return false;
        }
        self.cpu_projection_available() && !w.is_f32() && w.qtype().act() == ActType::Q8K
    }

    // Planar projections consume Q8_K locally. Keep float staging for
    // every other NPU consumer, including strict prompt and replay.
    #[inline]
    fn expert_panel_input(&self, w: &WeightRef) -> bool {
        self.only_q8k(w) || (self.planar_active && !w.is_f32() && w.qtype().act() == ActType::Q8K)
    }

    fn norm_q8k(&self, ts: &mut ThreadState, src: Option<&[f32]>, wid: Tid) {
        ts.acts.invalidate();
        // Reuse the otherwise dead normalized row for one scratch block.
        ops::rms_norm_mul_q8k(
            src.unwrap_or(&ts.xin),
            self.w(wid).f32_slice(),
            &mut ts.acts.q8k,
            (&mut ts.xn[..QK_K]).try_into().unwrap(),
            self.plan.desc.rms_eps,
        );
        ts.acts.ok[0] = true;
    }

    pub fn attach_fitq2(
        &mut self,
        folder: std::sync::Arc<fitq::container_v2::Folder>,
    ) -> Result<(), String> {
        #[cfg(target_arch = "aarch64")]
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return Err("FITQ2 requires dotprod".into());
        }
        if !cfg!(target_arch = "aarch64") {
            return Err("FITQ2 requires ARM64".into());
        }
        let mut up = vec![None; self.plan.desc.n_layer];
        let mut attached = 0usize;
        for (l, slot) in up.iter_mut().enumerate() {
            let name = format!("blk.{l}.ffn_up.weight");
            if let Some(p) = folder.plan(&name) {
                if p.k != self.plan.desc.n_embd
                    || p.n != self.plan.desc.ff_dense
                    || p.k > 131072
                    || !p.k.is_multiple_of(128)
                    || p.n.checked_mul(p.k).is_none_or(|v| v > 1 << 26)
                {
                    return Err("incompatible FITQ2 dense projection".into());
                }
                let index = folder.shard_for(&name).ok_or("missing FITQ2 record")?;
                folder
                    .mapped(index)
                    .ok_or("missing FITQ2 shard")?
                    .projection(&name)
                    .map_err(|e| e.to_string())?;
                *slot = Some((index, name));
                attached += 1;
            }
        }
        if attached == 0 {
            return Err("FITQ2 archive has no compatible dense FFN up projections".into());
        }
        let d = &self.plan.desc;
        let per_worker = 16 * (d.n_embd / 128 * 136 + d.ff_dense * 4);
        if per_worker
            .checked_mul(self.threads.len())
            .is_none_or(|b| b > 128 << 20)
        {
            return Err("FITQ2 scratch exceeds 128 MiB".into());
        }
        for worker in &mut self.threads {
            worker.get_mut()[0].dense_fitq =
                fitq::activation::DenseScratch::new(d.n_embd, d.ff_dense)
                    .map_err(|e| e.to_string())?;
        }
        self.fitq2 = Some(FitqOverlay { folder, up });
        Ok(())
    }
    fn fast_up(&self, l: usize, lanes: usize) -> Option<fitq::cpu::Projection<'_>> {
        let overlay = self.fitq2.as_ref()?;
        // Fixed-target speculative replay can retain router pruning with zero relaxation.
        if self.relax_delta <= 0. || lanes > 16 || !self.cpu_projection_available() {
            return None;
        }
        let (index, name) = overlay.up.get(l)?.as_ref()?;
        overlay.folder.mapped(*index)?.projection(name).ok()
    }

    // The mixer publishes its projection without the residual only when
    // every worker will consume it into private xin before the dense down.
    fn defer_dense_add(&self, l: usize, lanes: usize) -> bool {
        if self.fast_up(l, lanes).is_some() {
            return false;
        }
        #[cfg(feature = "npu-prefill")]
        if self.plan.desc.arch == "minicpm5_moe" && self.verifying_on_npu.load(Relaxed) {
            return false;
        }
        #[cfg(feature = "llm-vulkan")]
        if self.vk_layer(l).is_some() {
            return false;
        }
        !self.plan.desc.is_gemma()
            && lanes <= 16
            && kernels_sys::fused::enabled()
            && matches!(&self.layer(l).ffn,Ffn::Dense(f)
            if self.only_q8k(self.w(f.gate)) && self.only_q8k(self.w(f.up)))
    }

    fn wave5_norm(&self, tss: &mut [ThreadState], wid: Tid, post: bool, weights: [Tid; 3]) {
        let n = tss.len();
        let d = &self.plan.desc;
        let mut tile = None;
        let mut it = tss.iter_mut().enumerate();
        let mut lane = |_| {
            let Some((ln, ts)) = it.next() else {
                return kernels_sys::wave5::Lane {
                    x: &mut [],
                    add: None,
                    packed: &mut [],
                };
            };
            if ln == 0 {
                tile = Some(ts.xn.as_mut_slice())
            }
            ts.acts.ok = [true, false];
            // SAFETY: projection complete since the mixer barrier, read-only until next layer.
            let add = post.then(|| unsafe {
                std::slice::from_raw_parts(self.scratch.x1.ptr_at(ln, 0), d.n_embd)
            });
            kernels_sys::wave5::Lane {
                x: &mut ts.xin,
                add,
                packed: &mut ts.acts.q8k,
            }
        };
        // Match descriptor setup to the active width, especially single-token decode.
        let (mut one, mut four, mut eight, mut wide);
        let lanes: &mut [_] = match n {
            1 => {
                one = [lane(0)];
                &mut one
            }
            2..=4 => {
                four = std::array::from_fn::<_, 4, _>(lane);
                &mut four[..n]
            }
            5..=8 => {
                eight = std::array::from_fn::<_, 8, _>(lane);
                &mut eight[..n]
            }
            _ => {
                wide = std::array::from_fn::<_, 16, _>(lane);
                &mut wide[..n]
            }
        };
        assert!(kernels_sys::wave5::norm(
            lanes,
            self.w(wid).f32_slice(),
            tile.unwrap(),
            weights.map(|id| self.w(id).ptr),
            d.rms_eps
        ));
    }

    // The verify GEMVs consume independent rows. Process groups of four
    // together, retaining the original single-row path for any remainder.
    #[expect(clippy::chunks_exact_to_as_chunks)]
    fn norm_lanes(&self, tss: &mut [ThreadState], wid: Tid, post: bool) -> usize {
        if !kernels_sys::fused::enabled() {
            return 0;
        }
        let n = tss.len() / 4 * 4;
        let d = &self.plan.desc;
        for (g, group) in tss[..n].chunks_exact_mut(4).enumerate() {
            let [a, b, c, e] = group else { unreachable!() };
            let src = if post {
                // SAFETY: x1 is complete after the mixer barrier, read-only through this phase.
                std::array::from_fn(|i| unsafe { &*self.scratch.x1.at(g * 4 + i, 0..d.n_embd) })
            } else {
                [
                    a.xin.as_slice(),
                    b.xin.as_slice(),
                    c.xin.as_slice(),
                    e.xin.as_slice(),
                ]
            };
            assert!(kernels_sys::fused::lanes(
                src,
                self.w(wid).f32_slice(),
                [
                    &mut a.acts.q8k,
                    &mut b.acts.q8k,
                    &mut c.acts.q8k,
                    &mut e.acts.q8k
                ],
                &mut a.xn,
                d.rms_eps
            ));
            for ts in group {
                ts.acts.ok = [true, false];
            }
        }
        n
    }

    fn cpm5_post(&self, l: usize, lanes: usize) -> bool {
        #[cfg(feature = "npu-prefill")]
        if self.plan.desc.arch == "minicpm5_moe"
            && (self.verifying_on_npu.load(Relaxed) || self.verifying_copy_moe.load(Relaxed))
        {
            return false;
        }
        if !self.cpm5_norm || !self.moe_fused || lanes > 16 || self.plan.desc.ff_shexp == 0 {
            return false;
        }
        let Ffn::Moe(m) = &self.layer(l).ffn else {
            return false;
        };
        // The float router (and any scalar shared gate) still sees all of xn.
        [m.gate_exps, m.up_exps, m.gate_shexp, m.up_shexp]
            .into_iter()
            .all(|id| self.only_q8k(self.w(id)))
    }

    fn q8_attention(&self, lt: &LayerTensors) -> bool {
        let Mixer::Attention { q, k, v, gate, .. } = lt.mixer else {
            unreachable!()
        };
        [q, k, v]
            .into_iter()
            .chain(gate)
            .all(|id| self.only_q8k(self.w(id)))
    }

    fn attn_norm(&self, tss: &mut [ThreadState], lt: &LayerTensors) {
        let Mixer::Attention { q, k, v, .. } = lt.mixer else {
            unreachable!()
        };
        let fused = self.q8_attention(lt);
        if self.cpm5_norm && fused && tss.len() <= 16 {
            for ts in tss {
                if ts.acts.packed_norm.take() != Some(lt.attn_norm) {
                    assert!(kernels_sys::minicpm5::residual(
                        &mut ts.xin,
                        None,
                        self.w(lt.attn_norm).f32_slice(),
                        &mut ts.acts.q8k,
                        &mut ts.xn[..256],
                        self.plan.desc.rms_eps
                    ));
                    ts.acts.ok = [true, false];
                }
            }
            return;
        }
        if fused && tss.len() <= 16 && kernels_sys::fused::enabled() {
            self.wave5_norm(tss, lt.attn_norm, false, [q, k, v]);
            return;
        }
        let done = if fused {
            self.norm_lanes(tss, lt.attn_norm, false)
        } else {
            0
        };
        for ts in &mut tss[done..] {
            if fused {
                self.norm_q8k(ts, None, lt.attn_norm);
            } else {
                self.norm(ts, None, lt.attn_norm);
            }
        }
    }

    /// out[0..rows.len()) = W[rows] . x for expert `e`; `act` must be x quantised for W's type
    /// (ignored for F32 weights, which use ggml_vec_dot_f32 on `x`).
    #[inline]
    fn mv(
        &self,
        w: &WeightRef,
        e: usize,
        rows: Range<usize>,
        out: *mut f32,
        x: *const f32,
        act: *const u8,
    ) {
        if rows.is_empty() {
            return;
        }
        #[cfg(feature = "npu-prefill")]
        if e == 0
            && self.npu_prefill.as_ref().is_some_and(|p| unsafe {
                p.cpu_f32(
                    w.ptr,
                    true,
                    1,
                    rows.start,
                    rows.end,
                    x,
                    out,
                    rows.len(),
                    std::ptr::null(),
                )
            })
        {
            return;
        }
        if w.is_f32() {
            // SAFETY: rows of expert e of a k-wide f32 tensor; x has k floats; out has rows.len() floats.
            unsafe {
                let base = w.f32().add((e * w.rows + rows.start) * w.k);
                if kernels_sys::glue::ENABLED
                    && e == 0
                    && w.rows == self.plan.desc.n_expert
                    && !cfg!(feature = "f32-reference")
                    && kernels_sys::glue::project(
                        base,
                        self.router_high.get(&w.ptr).map(|v| &v[rows.start * w.k..]),
                        x,
                        out,
                        w.k,
                        1,
                        rows.len(),
                        rows.len(),
                    )
                {
                    return;
                }
                ffi::oxe_gemv_f32_4r(w.k as i32, rows.len() as i32, base, x, out);
            }
        } else {
            let q = w.qtype();
            // SAFETY: rows within the tensor (plan coverage, multiples of the row group); the
            // activation holds k values in q's activation format; out has rows.len() floats.
            unsafe {
                if let Some(sidecar) = &self.ws.sidecar {
                    if matches!(q, QType::Q4K | QType::Q6K)
                        && sidecar.gemv(
                            w,
                            e,
                            rows.clone(),
                            std::slice::from_raw_parts(act, ActType::Q8K.bytes(w.k)),
                            std::slice::from_raw_parts_mut(out, rows.len()),
                        )
                    {
                        return;
                    }
                }
                if self.dec_vl & VL_Q6K_ONE != 0
                    && matches!(q, QType::Q6K | QType::Q4K | QType::Q5K | QType::Q8_0)
                {
                    let decode = if w.n_expert > 1 {
                        kernels_sys::gemv_expert_1lane_raw
                    } else {
                        kernels_sys::gemv_1lane_raw
                    };
                    decode(q, w.k, out, w.rows_ptr(e, rows.start), act, rows.len());
                    return;
                }
                gemv_raw(q, w.k, out, w.rows_ptr(e, rows.start), act, rows.len())
            }
        }
    }

    /// `mv` for `n` lanes over the same weight rows. With n > 1 the rows are walked in
    /// chunks (whole row groups) and every lane runs on a chunk while it is in cache. Each
    /// output row is one independent dot product, so the chunking never changes a value.
    #[inline]
    #[expect(clippy::too_many_arguments)]
    fn mv_lanes(
        &self,
        w: &WeightRef,
        e: usize,
        rows: Range<usize>,
        n: usize,
        outs: &[*mut f32],
        xs: &[*const f32],
        acts: &[*const u8],
    ) {
        self.prof_w(w, rows.len());
        if n == 1 {
            self.mv(w, e, rows, outs[0], xs[0], acts[0]);
            return;
        }
        #[cfg(feature = "npu-prefill")]
        if e == 0
            && self
                .npu_prefill
                .as_ref()
                .is_some_and(|p| p.cpu_f32_selected(w.ptr, true))
        {
            for ln in 0..n {
                self.mv(w, e, rows.clone(), outs[ln], xs[ln], acts[ln]);
            }
            return;
        }
        let vl = self.dec_vl & VL_MV != 0 && !w.is_f32();
        let vl_max = if vl {
            kernels_sys::vl_max_lanes_for(w.qtype())
        } else {
            1
        };
        // Prefer the generated packed kernel before delta and sidecar shortcuts.
        // Keep alternate weight layouts and partial panels on their own paths.
        if vl && kernels_sys::forge::multi_enabled() && n<=vl_max && !rows.is_empty()
            && matches!(w.qtype(),QType::Q4K|QType::Q6K|QType::Q8_0)
            && rows.len().is_multiple_of(w.qtype().nr())
            // SAFETY: as in the full-width path below, each output owns a
            // complete row range and each activation covers K columns.
            && unsafe{kernels_sys::gemv_lanes_raw(w.qtype(),w.k,&outs[..n],w.rows_ptr(e,rows.start),&acts[..n],rows.len())}
        {
            return;
        }
        // Only compare siblings of this projection (same layer, expert and rows).
        // SAFETY: same input/output contract as the lane GEMV immediately below.
        if self.exact_delta
            && vl
            && w.qtype() == QType::Q4K
            && unsafe {
                kernels_sys::exact_delta::try_q4k(
                    w.k,
                    outs,
                    w.rows_ptr(e, rows.start),
                    acts,
                    rows.len(),
                )
            }
        {
            #[cfg(test)]
            self.delta_hits.fetch_add(1, Relaxed);
            return;
        }
        if let Some(sidecar) = &self.ws.sidecar {
            // On air the last two Q4 register tiles can lose to resident
            // verify on cache-sized experts. Use the full projection size,
            // not the worker's slice of a much larger streaming matrix.
            let prefer_resident =
                vl && n <= vl_max && n >= 13 && w.rows <= 512 && w.qtype() == QType::Q4K;
            // SAFETY: active lanes own distinct outputs and complete Q8_K inputs.
            if (2..=16).contains(&n)
                && !rows.is_empty()
                && !w.is_f32()
                && matches!(w.qtype(), QType::Q4K | QType::Q6K)
                && !prefer_resident
                && unsafe { sidecar.gemv_lanes(w, e, rows.clone(), &acts[..n], &outs[..n]) }
            {
                return;
            }
        }
        if vl && n <= vl_max {
            // Full-width projection. The backend tiles >16 rows within a weight panel.
            // SAFETY: as mv() for every lane; the lanes' outputs are distinct buffers.
            let ok = unsafe {
                match w.qtype() {
                    QType::Q4K => kernels_sys::gemv_q4k_lanes_raw(
                        w.k,
                        outs,
                        w.rows_ptr(e, rows.start),
                        acts,
                        rows.len(),
                    ),
                    QType::Q6K => kernels_sys::gemv_q6k_lanes_raw(
                        w.k,
                        outs,
                        w.rows_ptr(e, rows.start),
                        acts,
                        rows.len(),
                    ),
                    _ => kernels_sys::gemv_lanes_raw(
                        w.qtype(),
                        w.k,
                        outs,
                        w.rows_ptr(e, rows.start),
                        acts,
                        rows.len(),
                    ),
                }
            };
            if ok {
                return;
            }
        }
        let ch = if vl && n > vl_max {
            vl_l2_chunk(w)
        } else {
            lane_chunk(w)
        };
        let mut r = rows.start;
        while r < rows.end {
            let c = ch.min(rows.end - r);
            let mut l0 = 0;
            while l0 < n {
                // More than `vl_max` lanes (e.g. Burst-31 T=17..32): lane groups of up to `vl_max`
                // (`16` for Q4_K/Q6_K/Q8_0, `8` for others) on the L2-resident chunk while warm.
                let g = if vl { (n - l0).min(vl_max).min(16) } else { 1 };
                let mut go = [std::ptr::null_mut(); 16];
                for (i, o) in go.iter_mut().enumerate().take(g) {
                    // SAFETY: outs[ln] has rows.len() floats.
                    *o = unsafe { outs[l0 + i].add(r - rows.start) };
                }
                // SAFETY: as above, for rows r..r+c.
                let ok = g > 1
                    && unsafe {
                        match w.qtype() {
                            QType::Q4K => kernels_sys::gemv_q4k_lanes_raw(
                                w.k,
                                &go[..g],
                                w.rows_ptr(e, r),
                                &acts[l0..l0 + g],
                                c,
                            ),
                            QType::Q6K => kernels_sys::gemv_q6k_lanes_raw(
                                w.k,
                                &go[..g],
                                w.rows_ptr(e, r),
                                &acts[l0..l0 + g],
                                c,
                            ),
                            _ => kernels_sys::gemv_lanes_raw(
                                w.qtype(),
                                w.k,
                                &go[..g],
                                w.rows_ptr(e, r),
                                &acts[l0..l0 + g],
                                c,
                            ),
                        }
                    };
                if !ok {
                    for i in 0..g {
                        self.mv(w, e, r..r + c, go[i], xs[l0 + i], acts[l0 + i]);
                    }
                }
                l0 += g;
            }
            r += c;
        }
    }

    /// `mv_lanes` with every lane's activation taken from its ts.xn.
    fn mv_xn_lanes(
        &self,
        tss: &mut [ThreadState],
        w: &WeightRef,
        e: usize,
        rows: Range<usize>,
        out: impl Fn(usize, &mut ThreadState) -> *mut f32,
    ) {
        let n = tss.len();
        let mut outs = [std::ptr::null_mut(); MAX_BATCH_ROWS];
        let mut xs = [std::ptr::null(); MAX_BATCH_ROWS];
        let mut acts = [std::ptr::null(); MAX_BATCH_ROWS];
        for (ln, ts) in tss.iter_mut().enumerate() {
            acts[ln] = if w.is_f32() {
                std::ptr::null()
            } else {
                ts.acts.get(w.qtype(), &ts.xn)
            };
            xs[ln] = ts.xn.as_ptr();
            outs[ln] = out(ln, ts);
        }
        self.mv_lanes(w, e, rows, n, &outs[..n], &xs[..n], &acts[..n]);
    }

    // ---------------------------------------------------------------- MTP entry

    /// x2[lane] = eh_proj . [enorm(embd(tok)); hnorm(h)] (rows of this thread).
    fn mtp_entry(&self, tss: &mut [ThreadState], tid: usize, toks: &[u32]) {
        let m = self.mtp.as_ref().unwrap();
        let d = &self.plan.desc;
        let ne = d.n_embd;
        let (en, hn) = (self.w(m.w.enorm).f32_slice(), self.w(m.w.hnorm).f32_slice());
        for (ln, ts) in tss.iter_mut().enumerate() {
            if m.w.embed(toks[ln], &mut ts.xin) {
                d.scale_embedding(&mut ts.xin)
            } else {
                self.embed(ts, toks[ln]);
            }
            ops::rms_norm_mul(&ts.xin, en, &mut ts.cat[..ne], d.rms_eps);
            // SAFETY: hin written before the run, read-only during it.
            let h = unsafe { self.scratch.hin.at(ln, 0..ne) };
            ops::rms_norm_mul(h, hn, &mut ts.cat[ne..2 * ne], d.rms_eps);
            ts.acts.invalidate();
        }
        let w = *self.w(m.w.eh_proj);
        let rows = m.entry_rows[tid].clone();
        let n = tss.len();
        let mut outs = [std::ptr::null_mut(); MAX_LANES];
        let mut xs = [std::ptr::null(); MAX_LANES];
        let mut acts = [std::ptr::null(); MAX_LANES];
        for (ln, ts) in tss.iter_mut().enumerate() {
            acts[ln] = if w.is_f32() {
                std::ptr::null()
            } else {
                ts.acts.get(w.qtype(), &ts.cat)
            };
            xs[ln] = ts.cat.as_ptr();
            outs[ln] = self.scratch.x2.ptr_at(ln, rows.start);
        }
        self.mv_lanes(&w, 0, rows, n, &outs[..n], &xs[..n], &acts[..n]);
        for ts in tss.iter_mut() {
            ts.acts.invalidate();
        }
    }

    // ---------------------------------------------------------------- delta-net

    fn rec_mix(
        &self,
        tss: &mut [ThreadState],
        l: usize,
        tid: usize,
        kheads: Range<usize>,
        multi_slot: Option<&MultiSlotRun>,
    ) {
        let tg0 = if self.cfg.profile { ticks() } else { 0 };
        let d = &self.plan.desc;
        let lt = self.layer(l);
        let Mixer::Recurrent {
            qkv,
            z,
            beta,
            alpha,
            conv1d,
            a,
            dt_bias,
            norm,
            ..
        } = lt.mixer
        else {
            unreachable!()
        };
        for ts in tss.iter_mut() {
            self.norm(ts, None, lt.attn_norm);
        }
        if tid == 0 && self.trace.is_some() {
            self.tr("attn_norm", Some(l), d.n_embd, 0, &tss[0].xn.clone());
        }
        if kheads.is_empty() {
            return;
        }
        let (ds, nk, nv, hv) = (
            d.ssm_d_state,
            d.ssm_n_kheads,
            d.ssm_n_vheads,
            d.ssm_head_v_dim(),
        );
        let vpk = nv / nk;
        let eps = d.rms_eps;
        let nch = d.ssm_conv_channels();
        // channel ranges this thread owns: q of its key heads, k of its key heads, v of the
        // value heads kh + m*nk (llama.cpp: value head v reads key head v % nk)
        let mut ranges: [Range<usize>; 2 + 8] = Default::default();
        ranges[0] = kheads.start * ds..kheads.end * ds;
        ranges[1] = nk * ds + kheads.start * ds..nk * ds + kheads.end * ds;
        assert!(vpk <= 8);
        for m in 0..vpk {
            let (v0, v1) = (kheads.start + m * nk, kheads.end + m * nk);
            ranges[2 + m] = 2 * nk * ds + v0 * hv..2 * nk * ds + v1 * hv;
        }
        let nr = 2 + vpk;
        let wqkv = *self.w(qkv);
        let wz = *self.w(z);
        for r in ranges[..nr].iter().cloned() {
            self.mv_xn_lanes(tss, &wqkv, 0, r.clone(), |_, ts| {
                ts.qkv[r.start..].as_mut_ptr()
            });
        }
        for m in 0..vpk {
            let zr = (kheads.start + m * nk) * hv..(kheads.end + m * nk) * hv;
            self.mv_xn_lanes(tss, &wz, 0, zr.clone(), |_, ts| {
                ts.z[zr.start..].as_mut_ptr()
            });
        }
        // beta / alpha rows of our value heads (whole row groups for quantised weights)
        for (wid, dst_is_beta) in [(beta, true), (alpha, false)] {
            let w = *self.w(wid);
            for m in 0..vpk {
                let (v0, v1) = (kheads.start + m * nk, kheads.end + m * nk);
                let rows = if w.is_f32() {
                    v0..v1
                } else {
                    let g = w.qtype().nr();
                    (v0 / g * g)..(v1.div_ceil(g) * g).min(nv)
                };
                let s = rows.start;
                self.mv_xn_lanes(tss, &w, 0, rows, |_, ts| {
                    if dst_is_beta {
                        ts.beta[s..].as_mut_ptr()
                    } else {
                        ts.alpha[s..].as_mut_ptr()
                    }
                });
            }
        }
        if self.cfg.profile {
            prof_add(&PROF_SUB0, ticks() - tg0);
        }
        // per lane, in order: conv (+ state update), delta rule. Lane 0 updates the current
        // slot in place; lane i copies its rows from lane i-1's slot into its own first.
        let ri = self.rec_index[l];
        let kc = d.ssm_conv_kernel;
        let conv_len = (kc - 1) * nch;
        let ssm_len = nv * hv * hv;
        let wconv = self.w(conv1d).f32_slice();
        let (wa, wdt) = (self.w(a).f32_slice(), self.w(dt_bias).f32_slice());
        let wn = self.w(norm).f32_slice();
        let cur = self.cur_slot.load(Relaxed);
        for (ln, ts) in tss.iter_mut().enumerate() {
            let (conv_state, ssm_state, cur_s, local_ln) = match multi_slot {
                Some(ms) => {
                    let (s, lln) = ms.lane_seq[ln];
                    let kv = ms.seqs[s as usize].kv;
                    (kv.conv_state, kv.ssm_state, kv.cur_slot, lln as usize)
                }
                None => (self.conv_state, self.ssm_state, cur, ln),
            };
            let dst = (cur_s + local_ln) % self.n_slots;
            let src = if local_ln == 0 {
                dst
            } else {
                (cur_s + local_ln - 1) % self.n_slots
            };
            let cbase = dst * self.conv_len_all + ri * conv_len;
            // Only borrow the channels assigned to this worker. Other heads
            // may be updating disjoint parts of the same slot concurrently.
            let history = |r: Range<usize>| {
                // SAFETY: callers pass one of this worker's exclusive Q/K/V ranges.
                unsafe { conv_state.at(cbase + r.start * (kc - 1)..cbase + r.end * (kc - 1)) }
            };
            if src != dst {
                let sbase = src * self.conv_len_all + ri * conv_len;
                for r in ranges[..nr].iter() {
                    // SAFETY: conv-state rows of our channels (both slots) are owned by this thread.
                    let from = unsafe {
                        conv_state.at(sbase + r.start * (kc - 1)..sbase + r.end * (kc - 1))
                    };
                    history(r.clone()).copy_from_slice(from);
                }
            }
            let mega = kc == 4
                && ds == hv
                && hv > 0
                && hv.is_multiple_of(16)
                && self.dec_fused_dn
                && self.trace.is_none()
                && kernels_sys::fused::enabled();
            if !mega {
                for r in ranges[..nr].iter().cloned() {
                    // SAFETY: r within the channel count; state rows r of kc-1 floats; weights rows of kc.
                    unsafe {
                        ffi::oxe_ssm_conv_step_f32(
                            history(r.clone()).as_mut_ptr(),
                            ts.qkv[r.start..].as_ptr(),
                            wconv[r.start * kc..].as_ptr(),
                            r.len() as i32,
                            kc as i32,
                            ts.conv[r.start..].as_mut_ptr(),
                        );
                    }
                    let (a0, b0) = (r.start, r.end);
                    let tmp = &mut ts.tmp[..b0 - a0];
                    ops::silu(&ts.conv[a0..b0], tmp);
                    ts.conv[a0..b0].copy_from_slice(tmp);
                }
                if self.trace.is_some() {
                    for r in ranges[..nr].iter().cloned() {
                        self.tr(
                            "linear_attn_qkv_mixed",
                            Some(l),
                            nch,
                            r.start,
                            &ts.qkv[r.clone()],
                        );
                        self.tr(
                            "conv_output_silu",
                            Some(l),
                            nch,
                            r.start,
                            &ts.conv[r.clone()],
                        );
                    }
                    for m in 0..vpk {
                        let zr = (kheads.start + m * nk) * hv..(kheads.end + m * nk) * hv;
                        self.tr("z", Some(l), d.ssm_d_inner, zr.start, &ts.z[zr.clone()]);
                    }
                }
                // l2 norm of q and k of our key heads
                for g in kheads.clone() {
                    ops::gdn_l2_norm(&mut ts.conv[g * ds..(g + 1) * ds], eps);
                    ops::gdn_l2_norm(&mut ts.conv[nk * ds + g * ds..nk * ds + (g + 1) * ds], eps);
                }
                if self.trace.is_some() {
                    self.tr(
                        "q_conv_predelta",
                        Some(l),
                        nk * ds,
                        ranges[0].start,
                        &ts.conv[ranges[0].clone()],
                    );
                    self.tr(
                        "k_conv_predelta",
                        Some(l),
                        nk * ds,
                        ranges[0].start,
                        &ts.conv[ranges[1].clone()],
                    );
                }
            }
            // gates: g = softplus(alpha + dt_bias) * ssm_a ; beta = sigmoid(beta)
            for m in 0..vpk {
                for vh in kheads.start + m * nk..kheads.end + m * nk {
                    let ab = [ts.alpha[vh] + wdt[vh]];
                    let mut sp = [0f32];
                    ops::softplus(&ab, &mut sp);
                    ts.gate[vh] = sp[0] * wa[vh];
                    ts.beta_s[vh] = ops::sigmoid1(ts.beta[vh]);
                    if self.trace.is_some() {
                        self.tr("beta", Some(l), nv, vh, &[ts.beta[vh]]);
                        self.tr("alpha", Some(l), nv, vh, &[ts.alpha[vh]]);
                        self.tr("gate", Some(l), nv, vh, &[ts.gate[vh]]);
                        self.tr("beta_sigmoid", Some(l), nv, vh, &[ts.beta_s[vh]]);
                    }
                }
            }
            // delta rule per value head, then the gated RMSNorm with z
            for m in 0..vpk {
                for vh in kheads.start + m * nk..kheads.end + m * nk {
                    let kh = vh % nk;
                    let hb = ri * ssm_len + vh * hv * hv;
                    // SAFETY: the state of value head vh (every slot) is owned by this thread.
                    let s = unsafe {
                        ssm_state
                            .at(dst * self.ssm_len_all + hb..dst * self.ssm_len_all + hb + hv * hv)
                    };
                    // the old state: this slot (lane 0), or the previous lane's slot; OD-6b bit 8 reads
                    // it from there in the step instead of copying it over first
                    let mut old = None;
                    if src != dst {
                        let from = unsafe {
                            ssm_state
                                .at(src * self.ssm_len_all + hb
                                    ..src * self.ssm_len_all + hb + hv * hv)
                        };
                        if self.dec_vl & VL_DN_FROM != 0 {
                            old = Some(&*from);
                        } else {
                            s.copy_from_slice(from);
                        }
                    }
                    if mega {
                        // SAFETY: only this worker produces value head vh.
                        let out = unsafe { self.scratch.o.at(ln, vh * hv..(vh + 1) * hv) };
                        let offsets = [kh * ds, (nk + kh) * ds, 2 * nk * ds + vh * hv];
                        let head = kernels_sys::wave5::GdnHead {
                            history: offsets.map(|i| history(i..i + hv)),
                            input: &ts.qkv,
                            weights: wconv,
                            mixed: &mut ts.conv,
                            offsets,
                            reuse_qk: m != 0,
                            dst: s,
                            src: old,
                            norm: wn,
                            z: &ts.z[vh * hv..(vh + 1) * hv],
                            out,
                        };
                        assert!(head.run(ts.gate[vh], ts.beta_s[vh], eps));
                        continue;
                    }
                    let s_in = old.map_or(s.as_ptr(), |row| row.as_ptr());
                    // SAFETY: q/k/v slices of hv/ds floats inside conv; scratch sized hv; s_in is the
                    // slot itself or another slot's hv * hv state of this head (owned by this thread).
                    unsafe {
                        let (q, k, v) = (
                            ts.conv[kh * ds..].as_ptr(),
                            ts.conv[nk * ds + kh * ds..].as_ptr(),
                            ts.conv[2 * nk * ds + vh * hv..].as_ptr(),
                        );
                        let (g, be, dl, at) = (
                            ts.gate[vh],
                            ts.beta_s[vh],
                            ts.delta.as_mut_ptr(),
                            ts.gdn_out.as_mut_ptr(),
                        );
                        if std::ptr::eq(s_in, s.as_ptr()) {
                            // in place: the unchanged step functions
                            let step = if self.dec_fused_dn {
                                ffi::oxe_gated_delta_net_step_f32_x4
                            } else {
                                ffi::oxe_gated_delta_net_step_f32
                            };
                            step(s.as_mut_ptr(), q, k, v, g, be, hv as i64, dl, at);
                        } else {
                            let step = if self.dec_fused_dn {
                                ffi::oxe_gated_delta_net_step_f32_x4_from
                            } else {
                                ffi::oxe_gated_delta_net_step_f32_from
                            };
                            step(s.as_mut_ptr(), s_in, q, k, v, g, be, hv as i64, dl, at);
                        }
                    }
                    if self.trace.is_some() {
                        self.tr(
                            "attn_output",
                            Some(l),
                            nv * hv,
                            vh * hv,
                            &ts.gdn_out.clone(),
                        );
                    }
                    // SAFETY: O rows of value head vh are owned by this thread.
                    let o = unsafe { self.scratch.o.at(ln, vh * hv..(vh + 1) * hv) };
                    if kernels_sys::fused::gdn_gate(
                        &ts.gdn_out,
                        wn,
                        &ts.z[vh * hv..(vh + 1) * hv],
                        o,
                        eps,
                    ) {
                        continue;
                    }
                    ops::rms_norm_mul(&ts.gdn_out, wn, &mut ts.tmpn[..hv], eps);
                    ops::silu(&ts.z[vh * hv..(vh + 1) * hv], &mut ts.zs);
                    for j in 0..hv {
                        o[j] = ts.tmpn[j] * ts.zs[j];
                    }
                }
            }
        }
    }

    /// ssm_out / attn_output rows of this thread, plus the residual: x1 = out + x.
    // A post-projection norm needs the entire row before adding the residual.
    fn finish_residual(&self, ctx: &mut Ctx, tss: &mut [ThreadState], l: usize, stage: usize) {
        let Some(id) = self.plan.residual_norms.get(l).and_then(|r| r[stage]) else {
            return;
        };
        self.ibar(ctx);
        let d = &self.plan.desc;
        for (ln, ts) in tss.iter_mut().enumerate() {
            if ln % ctx.nthreads != ctx.tid {
                continue;
            }
            // SAFETY: completed projections, one owner per lane until the phase barrier.
            unsafe {
                let x1 = self.scratch.x1.at(ln, 0..d.n_embd);
                let (out, skip) = if stage == 0 {
                    (x1, ts.xin.as_slice())
                } else {
                    (self.scratch.x2.at(ln, 0..d.n_embd), &*x1)
                };
                ops::rms_norm_mul(out, self.w(id).f32_slice(), &mut ts.xn, d.rms_eps);
                for ((y, x), r) in out.iter_mut().zip(&ts.xn).zip(skip) {
                    *y = *x + *r;
                }
            }
        }
    }

    fn mixer_out(&self, tss: &mut [ThreadState], l: usize, tid: usize, rows: Range<usize>) {
        let d = &self.plan.desc;
        let (wid, width, name) = match self.layer(l).mixer {
            Mixer::Recurrent { out, .. } => (out, d.ssm_d_inner, "linear_attn_out"),
            Mixer::Attention { out, .. } => (out, d.n_head * d.head_dim, "attn_output"),
        };
        let w = *self.w(wid);
        let n = tss.len();
        let mut outs = [std::ptr::null_mut(); MAX_BATCH_ROWS];
        let mut xs = [std::ptr::null(); MAX_BATCH_ROWS];
        let mut acts = [std::ptr::null(); MAX_BATCH_ROWS];
        for (ln, ts) in tss.iter_mut().enumerate() {
            // SAFETY: O is complete (previous barrier) and read-only in this phase.
            let o = unsafe { self.scratch.o.at(ln, 0..width) };
            ts.acts.invalidate();
            acts[ln] = if w.is_f32() {
                std::ptr::null()
            } else {
                ts.acts.get(w.qtype(), o)
            };
            xs[ln] = o.as_ptr();
            outs[ln] = ts.tmp.as_mut_ptr();
        }
        for rows in self.tiles.ranges(&self.tiles.out, d.n_embd, rows, 8) {
            self.mv_lanes(&w, 0, rows.clone(), n, &outs[..n], &xs[..n], &acts[..n]);
            for (ln, ts) in tss.iter_mut().enumerate() {
                // SAFETY: this thread owns rows of x1.
                let x1 = unsafe { self.scratch.x1.at(ln, rows.clone()) };
                if self.defer_dense_add(l, n)
                    || self.cpm5_post(l, n)
                    || self
                        .plan
                        .residual_norms
                        .get(l)
                        .is_some_and(|r| r[0].is_some())
                {
                    x1.copy_from_slice(&ts.tmp[..rows.len()]);
                    continue;
                }
                for (i, r) in rows.clone().enumerate() {
                    x1[i] = ts.tmp[i] + ts.xin[r];
                }
                if self.trace.is_some() {
                    self.tr(name, Some(l), d.n_embd, rows.start, &ts.tmp[..rows.len()]);
                    self.tr("attn_residual", Some(l), d.n_embd, rows.start, x1);
                    if tid == 0 {
                        // SAFETY: as above.
                        self.tr("attn_out_input", Some(l), width, 0, unsafe {
                            self.scratch.o.at(ln, 0..width)
                        });
                    }
                }
            }
        }
        for ts in tss {
            ts.acts.invalidate();
        }
    }

    /// T=1 `AttnOut` fused directly on top of thread-local L1 `ts.o_local` (100% bit-identical to
    /// [`Self::mixer_out`] reading `self.scratch.o`, without a barrier or DRAM round-trip).
    fn mixer_out_1lane_from_local(
        &self,
        ts: &mut ThreadState,
        l: usize,
        rows: Range<usize>,
        raw_gate: bool,
    ) {
        let d = &self.plan.desc;
        let Mixer::Attention { out: wid, .. } = self.layer(l).mixer else {
            unreachable!()
        };
        let width = d.n_head * d.head_dim;
        let w = *self.w(wid);

        ts.acts.invalidate();
        if raw_gate {
            // SAFETY: one row-split lane, complete since the QKV barrier.
            let raw = unsafe { std::slice::from_raw_parts(self.scratch.graw.ptr_at(0, 0), width) };
            let hd = d.head_dim;
            let pack =
                self.only_q8k(&w) && width.is_multiple_of(256) && 256usize.is_multiple_of(hd);
            let stride = if pack { 256 } else { width };
            for (block, (o, gate)) in ts.o_local[..width]
                .chunks_mut(stride)
                .zip(raw.chunks(stride))
                .enumerate()
            {
                // Preserve the reference per-head sigmoid schedule, then
                // pack the completed block before touching the next one.
                for (head, g) in o.chunks_mut(hd).zip(gate.chunks(hd)) {
                    ops::sigmoid(g, &mut ts.gsig);
                    for (v, &scale) in head.iter_mut().zip(&ts.gsig) {
                        *v *= scale;
                    }
                }
                if pack {
                    let at = block * ActType::Q8K.bytes(256);
                    quantize_act(ActType::Q8K, o, &mut ts.acts.q8k[at..]);
                }
            }
            ts.acts.ok[0] = pack;
        }
        let act = if w.is_f32() {
            std::ptr::null()
        } else {
            ts.acts.get(w.qtype(), &ts.o_local[..width])
        };
        for rows in self.tiles.ranges(&self.tiles.out, d.n_embd, rows, 8) {
            self.prof_w(&w, rows.len());
            self.mv(
                &w,
                0,
                rows.clone(),
                ts.tmp.as_mut_ptr(),
                ts.o_local.as_ptr(),
                act,
            );
            // SAFETY: this thread owns rows of x1[0].
            let x1 = unsafe { self.scratch.x1.at(0, rows.clone()) };
            if self.defer_dense_add(l, 1) || self.cpm5_post(l, 1) {
                x1.copy_from_slice(&ts.tmp[..rows.len()]);
                continue;
            }
            for (i, r) in rows.enumerate() {
                x1[i] = ts.tmp[i] + ts.xin[r];
            }
        }
        ts.acts.invalidate();
    }

    // ---------------------------------------------------------------- attention

    #[inline]
    fn attn_gate_slice<'s>(&self, qg: &'s [f32], h: usize) -> &'s [f32] {
        let hd = self.plan.desc.head_dim;
        if self.plan.desc.attn_gate_separate {
            &qg[h * hd..(h + 1) * hd]
        } else {
            &qg[h * 2 * hd + hd..(h + 1) * 2 * hd]
        }
    }

    fn attn_q_gate(
        &self,
        tss: &mut [ThreadState],
        q: &WeightRef,
        gate: &WeightRef,
        rows: Range<usize>,
        split: bool,
    ) {
        let q_out = |ln, ts: &mut ThreadState| {
            if split {
                self.scratch.qraw.ptr_at(ln, rows.start)
            } else {
                ts.q[rows.start..].as_mut_ptr()
            }
        };
        let gate_out = |ln, ts: &mut ThreadState| {
            if split {
                self.scratch.graw.ptr_at(ln, rows.start)
            } else {
                ts.qg[rows.start..].as_mut_ptr()
            }
        };
        self.mv_xn_pair(tss, q, gate, rows.clone(), q_out, gate_out);
    }

    // Attention Q/gate and dense FFN gate/up share one normalized input.
    // Keep the two destinations separate until their usual consumers run.
    fn mv_xn_pair(
        &self,
        tss: &mut [ThreadState],
        q: &WeightRef,
        gate: &WeightRef,
        rows: Range<usize>,
        q_out: impl Fn(usize, &mut ThreadState) -> *mut f32,
        gate_out: impl Fn(usize, &mut ThreadState) -> *mut f32,
    ) {
        if tss.len() == 1
            && self.dec_vl & VL_Q6K_ONE != 0
            && self.plan.desc.arch == "minicpm5_moe"
            && self.ws.sidecar.is_none()
            && !rows.is_empty()
            && rows.start.is_multiple_of(8)
            && rows.end <= q.rows
            && (matches!(q.rows, 256 | 4096) || (q.rows == 8192 && kernels_sys::wave14_range()))
            && q.layout == crate::weights::Layout::Packed(QType::Q4K)
            && (gate.layout == q.layout
                || (q.rows == 256 && gate.layout == crate::weights::Layout::Packed(QType::Q6K)))
            && [q, gate]
                .iter()
                .all(|w| w.k == 2048 && w.rows == q.rows && w.n_expert == 1 && self.only_q8k(w))
        {
            let ts = &mut tss[0];
            let act = ts.acts.get(QType::Q4K, &ts.xn);
            let kernel = if gate.layout == q.layout {
                kernels_sys::try_q_gate_q4
            } else {
                kernels_sys::try_k4_v6
            };
            // SAFETY: complete packed panels, one cached Q8_K row, and two
            // disjoint output ranges owned by this worker until the barrier.
            if unsafe {
                kernel(
                    q.rows_ptr(0, rows.start),
                    gate.rows_ptr(0, rows.start),
                    act,
                    q_out(0, ts),
                    gate_out(0, ts),
                    rows.len(),
                )
            } {
                self.prof_w(q, rows.len());
                self.prof_w(gate, rows.len());
                return;
            }
        }
        self.mv_xn_lanes(tss, q, 0, rows.clone(), q_out);
        self.mv_xn_lanes(tss, gate, 0, rows.clone(), gate_out);
    }

    fn attention_sigmoid(&self, x: &[f32], y: &mut [f32]) {
        if self.is_fast_mode() {
            ops::fast_sigmoid(x, y);
        } else {
            ops::sigmoid(x, y);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_qkv(
        &self,
        tss: &mut [ThreadState],
        l: usize,
        tid: usize,
        pos0: usize,
        qheads: Range<usize>,
        k_rows: Range<usize>,
        v_rows: Range<usize>,
        multi_slot: Option<&MultiSlotRun>,
    ) {
        let d = &self.plan.desc;
        let lt = self.layer(l);
        let Mixer::Attention {
            q, gate, q_norm, ..
        } = lt.mixer
        else {
            unreachable!()
        };
        self.attn_norm(tss, lt);
        if tid == 0 && self.trace.is_some() {
            self.tr("attn_norm", Some(l), d.n_embd, 0, &tss[0].xn.clone());
        }
        let hd = d.head_dim;
        let eps = d.rms_eps;
        let wq = *self.w(q);
        if let Some(gate_tid) = gate {
            let r = qheads.start * hd..qheads.end * hd;
            self.attn_q_gate(tss, &wq, self.w(gate_tid), r, false);
        } else if !d.has_attn_gate {
            let r = qheads.start * hd..qheads.end * hd;
            self.mv_xn_lanes(tss, &wq, 0, r.clone(), |_, ts| ts.q[r.start..].as_mut_ptr());
        } else {
            let qr = qheads.start * 2 * hd..qheads.end * 2 * hd;
            self.mv_xn_lanes(tss, &wq, 0, qr.clone(), |_, ts| {
                ts.qg[qr.start..].as_mut_ptr()
            });
        }
        let wqn = q_norm.map(|id| self.w(id).f32_slice());
        for (ln, ts) in tss.iter_mut().enumerate() {
            // SAFETY: rope cache written before the run, read-only.
            let offset = usize::from(d.is_gemma() && d.window(l) > 0) * hd;
            let cache = unsafe { self.scratch.rope.at(ln, offset..offset + hd) };
            for h in qheads.clone() {
                self.add_bias(l, 0, h * hd, &mut ts.q[h * hd..(h + 1) * hd]);
                if let Some(wqn) = wqn {
                    if gate.is_some() || !d.has_attn_gate {
                        ts.tmpn[..hd].copy_from_slice(&ts.q[h * hd..(h + 1) * hd]);
                        ops::rms_norm_mul(
                            &ts.tmpn[..hd],
                            wqn,
                            &mut ts.q[h * hd..(h + 1) * hd],
                            eps,
                        );
                    } else {
                        let (a0, b0) = (h * 2 * hd, h * 2 * hd + hd);
                        ops::rms_norm_mul(
                            &ts.qg[a0..b0],
                            wqn,
                            &mut ts.q[h * hd..(h + 1) * hd],
                            eps,
                        );
                    }
                    if self.trace.is_some() {
                        self.tr(
                            "Qcur_normed",
                            Some(l),
                            d.n_head * hd,
                            h * hd,
                            &ts.q[h * hd..(h + 1) * hd],
                        );
                    }
                } else if gate.is_none() && d.has_attn_gate {
                    let (a0, b0) = (h * 2 * hd, h * 2 * hd + hd);
                    ts.q[h * hd..(h + 1) * hd].copy_from_slice(&ts.qg[a0..b0]);
                }
                apply_rope_inplace(&mut ts.q[h * hd..(h + 1) * hd], d.n_rot, cache, d.rope_neox);
                if self.attn_tiled || self.kv.any8() {
                    let c = self.acol(h, ln);
                    // SAFETY: column (lane ln, head h) is written only by the owner of query head h
                    // and read by the attention threads after the AttnQkv barrier.
                    unsafe {
                        ops::fp32_to_fp16(
                            &ts.q[h * hd..(h + 1) * hd],
                            self.scratch.aq16.at(c * hd..(c + 1) * hd),
                        );
                        if d.has_attn_gate {
                            self.attention_sigmoid(
                                self.attn_gate_slice(&ts.qg, h),
                                self.scratch.agate.at(c * hd..(c + 1) * hd),
                            );
                        }
                        if self.kv.k8() {
                            // fused int8 scores: the query as Q8_0 (llama.cpp's q8_0 KV: the vec_dot_type)
                            let rb = kv8::row_bytes(hd);
                            kv8::quant_row(
                                &ts.q[h * hd..(h + 1) * hd],
                                self.scratch.aq8.at(c * rb..(c + 1) * rb),
                            );
                        }
                    }
                }
            }
            if self.trace.is_some() {
                if gate.is_some() {
                    let r = qheads.start * hd..qheads.end * hd;
                    self.tr("attn_gate_proj", Some(l), d.n_head * hd, r.start, &ts.qg[r]);
                } else if d.has_attn_gate {
                    let qr = qheads.start * 2 * hd..qheads.end * 2 * hd;
                    self.tr(
                        "Qcur_full",
                        Some(l),
                        2 * d.n_head * hd,
                        qr.start,
                        &ts.qg[qr],
                    );
                }
                self.tr(
                    "Qcur",
                    Some(l),
                    d.n_head * hd,
                    qheads.start * hd,
                    &ts.q[qheads.start * hd..qheads.end * hd],
                );
            }
        }
        self.attn_kv(tss, l, pos0, k_rows, v_rows, multi_slot);
    }

    /// Row-split `AttnQkv` (when `n_head % nthreads != 0 && attn_gate_separate`): splits `attn_q`
    /// and `attn_gate` evenly by 8-row groups into shared `qraw`/`graw` before the existing
    /// `AttnQkv` barrier; RoPE and pack then run in `attn_qkv_post` / `attn_core_tiled`.
    #[allow(clippy::too_many_arguments)]
    fn attn_qkv_row_split(
        &self,
        tss: &mut [ThreadState],
        l: usize,
        tid: usize,
        pos0: usize,
        q_rows: Range<usize>,
        k_rows: Range<usize>,
        v_rows: Range<usize>,
        multi_slot: Option<&MultiSlotRun>,
    ) {
        let d = &self.plan.desc;
        let lt = self.layer(l);
        let Mixer::Attention { q, gate, .. } = lt.mixer else {
            unreachable!()
        };
        let gate_tid = gate.expect("AttnQkvRowSplit requires separate attn_gate");
        self.attn_norm(tss, lt);
        if tid == 0 && self.trace.is_some() {
            self.tr("attn_norm", Some(l), d.n_embd, 0, &tss[0].xn.clone());
        }
        if !q_rows.is_empty() {
            self.attn_q_gate(tss, self.w(q), self.w(gate_tid), q_rows, true);
        }
        self.attn_kv(tss, l, pos0, k_rows, v_rows, multi_slot);
    }

    /// Post-barrier Q norm + NeoX RoPE + gate sigmoid for `AttnQkvRowSplit` (runs at the start of
    /// `AttnCore` after the existing `AttnQkv` barrier; `agate` is read only after `AttnCore`'s
    /// internal barrier).
    fn attn_qkv_post(
        &self,
        tss: &mut [ThreadState],
        l: usize,
        qheads: Range<usize>,
        local_gate: bool,
    ) {
        let d = &self.plan.desc;
        let lt = self.layer(l);
        let Mixer::Attention { q_norm, .. } = lt.mixer else {
            unreachable!()
        };
        let hd = d.head_dim;
        let eps = d.rms_eps;
        let wqn = q_norm.map(|id| self.w(id).f32_slice());
        for (ln, ts) in tss.iter_mut().enumerate() {
            // SAFETY: rope cache read-only; qraw/graw complete since the AttnQkv barrier.
            let cache = unsafe { self.scratch.rope.at(ln, 0..hd) };
            for h in qheads.clone() {
                // SAFETY: qraw/graw complete since the AttnQkv barrier, read-only here.
                let qr = unsafe { self.scratch.qraw.at(ln, h * hd..(h + 1) * hd) };
                let gr =
                    unsafe { std::slice::from_raw_parts(self.scratch.graw.ptr_at(ln, h * hd), hd) };
                if !local_gate {
                    ts.qg[h * hd..(h + 1) * hd].copy_from_slice(gr);
                }
                if let Some(wqn) = wqn {
                    ops::rms_norm_mul(qr, wqn, &mut ts.q[h * hd..(h + 1) * hd], eps);
                    if self.trace.is_some() {
                        self.tr(
                            "Qcur_normed",
                            Some(l),
                            d.n_head * hd,
                            h * hd,
                            &ts.q[h * hd..(h + 1) * hd],
                        );
                    }
                } else {
                    ts.q[h * hd..(h + 1) * hd].copy_from_slice(qr);
                }
                apply_rope_inplace(&mut ts.q[h * hd..(h + 1) * hd], d.n_rot, cache, d.rope_neox);
                if !local_gate && (self.attn_tiled || self.kv.any8()) {
                    let c = self.acol(h, ln);
                    // SAFETY: column (lane ln, head h) of agate is written only by the owner of
                    // query head h and read after at least one internal barrier inside AttnCore.
                    unsafe {
                        self.attention_sigmoid(gr, self.scratch.agate.at(c * hd..(c + 1) * hd));
                    }
                }
            }
            if self.trace.is_some() {
                let r = qheads.start * hd..qheads.end * hd;
                self.tr("attn_gate_proj", Some(l), d.n_head * hd, r.start, &ts.qg[r]);
                self.tr(
                    "Qcur",
                    Some(l),
                    d.n_head * hd,
                    qheads.start * hd,
                    &ts.q[qheads.start * hd..qheads.end * hd],
                );
            }
        }
    }

    /// Raw K rows of every lane into kraw (normalised and roped after the barrier, see
    /// [`Engine::write_k`]) and V rows straight into the (transposed) V cache at pos0 + lane.
    fn attn_kv(
        &self,
        tss: &mut [ThreadState],
        l: usize,
        pos0: usize,
        k_rows: Range<usize>,
        v_rows: Range<usize>,
        multi_slot: Option<&MultiSlotRun>,
    ) {
        let d = &self.plan.desc;
        let hd = d.head_dim;
        let Mixer::Attention { k, v, .. } = self.layer(l).mixer else {
            unreachable!()
        };
        // raw K rows (normalised and roped by the attention threads after the barrier)
        let wk = *self.w(k);
        let wv = *self.w(v);
        let staged = self.kv.packed_v() || (self.tq4.is_some() && multi_slot.is_none());
        let paired = k_rows == v_rows && !k_rows.is_empty() && tss.len() == 1;
        if paired {
            self.mv_xn_pair(
                tss,
                &wk,
                &wv,
                k_rows.clone(),
                |ln, _| self.scratch.kraw.ptr_at(ln, k_rows.start),
                |ln, ts| {
                    if staged {
                        self.scratch.vraw.ptr_at(ln, v_rows.start)
                    } else {
                        ts.tmp.as_mut_ptr()
                    }
                },
            );
        } else {
            self.mv_xn_lanes(tss, &wk, 0, k_rows.clone(), |ln, _| {
                self.scratch.kraw.ptr_at(ln, k_rows.start)
            });
        }
        if self.plan.biases.get(l).is_some_and(|b| b[1].is_some()) {
            for ln in 0..tss.len() {
                // SAFETY: same disjoint output rows as the K projection.
                self.add_bias(l, 1, k_rows.start, unsafe {
                    self.scratch.kraw.at(ln, k_rows.clone())
                });
            }
        }
        // V rows straight into the (transposed) V cache at `pos`
        if !v_rows.is_empty() {
            if staged {
                // int8 V: raw rows (quantised whole after the barrier, see `store_v8`)
                if !paired {
                    self.mv_xn_lanes(tss, &wv, 0, v_rows.clone(), |ln, _| {
                        self.scratch.vraw.ptr_at(ln, v_rows.start)
                    });
                }
                if self.plan.biases.get(l).is_some_and(|b| b[2].is_some()) {
                    for ln in 0..tss.len() {
                        // SAFETY: same disjoint output rows as the V projection.
                        self.add_bias(l, 2, v_rows.start, unsafe {
                            self.scratch.vraw.at(ln, v_rows.clone())
                        });
                    }
                }
                if self.trace.is_some() {
                    for ln in 0..tss.len() {
                        // SAFETY: this thread's rows of vraw.
                        self.tr("Vcur", Some(l), d.n_head_kv * hd, v_rows.start, unsafe {
                            self.scratch.vraw.at(ln, v_rows.clone())
                        });
                    }
                }
                return;
            }
            if !paired {
                self.mv_xn_lanes(tss, &wv, 0, v_rows.clone(), |_, ts| ts.tmp.as_mut_ptr());
            }
            let ai = self.att_index[l];
            for (ln, ts) in tss.iter_mut().enumerate() {
                self.add_bias(l, 2, v_rows.start, &mut ts.tmp[..v_rows.len()]);
                let (vcache, pos) = match multi_slot {
                    Some(ms) => {
                        let (s, lln) = ms.lane_seq[ln];
                        let kv = ms.seqs[s as usize].kv;
                        (kv.vcache, kv.pos0 + lln as usize)
                    }
                    None => (self.vcache, pos0 + ln),
                };
                if !v_rows.is_empty() {
                    // SAFETY: each worker owns these rows at its assigned slot position.
                    unsafe {
                        ops::half_strided(
                            &ts.tmp[..v_rows.len()],
                            vcache.ptr_at(self.vrow(ai, v_rows.start) + pos),
                            self.v_stride,
                        )
                    };
                }
                if self.trace.is_some() {
                    self.tr(
                        "Vcur",
                        Some(l),
                        d.n_head_kv * hd,
                        v_rows.start,
                        &ts.tmp[..v_rows.len()],
                    );
                }
            }
        }
    }

    /// The designated threads (owners of query head kvh*group) normalise, rope and write the K
    /// rows of lanes `ln0..ln0 + tss_s.len()` at `pos0 + local_ln` into `kv`.
    fn write_k_kv(
        &self,
        tss_s: &mut [ThreadState],
        l: usize,
        pos0: usize,
        qheads: Range<usize>,
        ln0: usize,
        kv: &KvBacking,
    ) {
        let d = &self.plan.desc;
        let Mixer::Attention { k_norm, .. } = self.layer(l).mixer else {
            unreachable!()
        };
        let hd = d.head_dim;
        let group = d.n_head / d.n_head_kv;
        let ai = self.att_index[l];
        let kv_len = d.n_head_kv * self.n_ctx * hd;
        let wkn = k_norm.map(|id| self.w(id).f32_slice());
        for kvh in 0..d.n_head_kv {
            if !qheads.contains(&(kvh * group)) {
                continue;
            }
            for (local_ln, ts) in tss_s.iter_mut().enumerate() {
                let gln = ln0 + local_ln;
                // SAFETY: kraw complete (AttnQkv barrier); rope cache read-only.
                let kr = unsafe { self.scratch.kraw.at(gln, kvh * hd..(kvh + 1) * hd) };
                let offset = usize::from(d.is_gemma() && d.window(l) > 0) * hd;
                let cache = unsafe { self.scratch.rope.at(gln, offset..offset + hd) };
                if let Some(wkn) = wkn {
                    ops::rms_norm_mul(kr, wkn, &mut ts.kn, d.rms_eps);
                } else {
                    ts.kn.copy_from_slice(kr);
                }
                if self.kv.k8() {
                    self.k8_from_kv(
                        ts,
                        kvh,
                        Some(self.k8row(ai, kvh, pos0 + local_ln)),
                        kv.kcache8,
                        cache,
                    );
                } else {
                    self.rope_half(&mut ts.kn, cache, &mut ts.k16[..hd]);
                    let at = ai * kv_len + (kvh * self.n_ctx + pos0 + local_ln) * hd;
                    // SAFETY: designated writer of this row.
                    unsafe { kv.kcache.at(at..at + hd).copy_from_slice(&ts.k16[..hd]) };
                }
                if self.kv.packed_v() {
                    self.store_v8_kv(gln, ai, kvh, pos0 + local_ln, kv.vcache8);
                }
            }
        }
    }

    /// The designated threads (owners of query head kvh*group) normalise, rope and write the K
    /// rows of every lane at pos0 + lane (kraw complete: after the AttnQkv barrier).
    fn write_k(&self, tss: &mut [ThreadState], l: usize, pos0: usize, qheads: Range<usize>) {
        let kv = self.primary_kv_backing();
        self.write_k_kv(tss, l, pos0, qheads, 0, &kv);
    }

    /// Column of (query head h, lane ln) in the tiled-attention buffers: [kv head][lane][h in group].
    #[inline]
    fn acol(&self, h: usize, ln: usize) -> usize {
        let group = self.plan.desc.n_head / self.plan.desc.n_head_kv;
        ((h / group) * self.lanes + ln) * group + h % group
    }

    /// Adreno Vulkan Split-KV Flash-Decoding speculative tree/chain verify (`T = 8..16` auto at
    /// `pos0 >= 4096`, or `T = 2..16` when `OXE_VK_ATTN=1`). Computes exact FP32 split partials
    /// over the shared prefix `[0..pos0)` on Adreno, then merges them cooperatively on CPU with
    /// the exact tree/causal local suffix `[pos0..pos0+T)` and optional `agate`.
    #[allow(clippy::too_many_arguments)]
    fn try_vk_attn_verify(
        &self,
        ctx: &mut Ctx,
        tss: &mut [ThreadState],
        l: usize,
        pos0: usize,
        qheads: Range<usize>,
        qkv_row_split: bool,
        tree: Option<&fattn::TreeSpec>,
    ) -> bool {
        if self.trace.is_some() || pos0 == 0 || !matches!(self.kv, KvType::F16 | KvType::KV8) {
            return false;
        }
        #[cfg(any(test, feature = "f32-reference"))]
        if self.attn_check.is_some() || self.attn_ref.is_some() {
            return false;
        }
        #[cfg(test)]
        if self.fused_degrade != 0.0 {
            return false;
        }
        let nl = tss.len();
        if nl == 0 || nl > 16 {
            return false;
        }
        let d = &self.plan.desc;
        let hd = d.head_dim;
        let nkv = d.n_head_kv;
        let group = d.n_head / nkv;
        let is_q8 = matches!(self.kv, KvType::KV8);
        // KV8 GPU prefix scores differ from plain CPU decode even when
        // staged. Never let the experimental override change strict IDs.
        if is_q8 && !self.is_fast_mode() {
            return false;
        }
        let vk_verify_forced = crate::vk_attn::verify_enabled_from_env();
        // When Hexagon NPU owns prefill, avoid cold-initializing Adreno Vulkan inside
        // speculative verify unless explicitly requested via `OXE_VK_VERIFY=1`.
        #[cfg(feature = "npu-prefill")]
        if self.npu_prefill.is_some() && !vk_verify_forced {
            return false;
        }
        let vk_mode = crate::vk_attn::VkAttnMode::from_env()
            .effective_for_verify(self.is_fast_mode(), vk_verify_forced);
        if vk_mode == crate::vk_attn::VkAttnMode::Off {
            return false;
        }
        let q8_dp4a_verify = is_q8
            && vk_mode == crate::vk_attn::VkAttnMode::Auto
            && !d.has_qk_norm
            && nl >= crate::vk_attn::VK_ATTN_VERIFY_Q8_MIN_T
            && pos0 >= crate::vk_attn::VK_ATTN_VERIFY_Q8_MIN_KV;
        let zc_verify_kv = !is_q8
            && vk_mode == crate::vk_attn::VkAttnMode::Auto
            && !d.has_qk_norm
            && nl >= crate::vk_attn::VK_ATTN_VERIFY_MIN_T
            && (crate::vk_attn::VK_ATTN_VERIFY_MIN_KV_ZEROCOPY
                ..crate::vk_attn::VK_ATTN_VERIFY_MIN_KV)
                .contains(&pos0)
            && crate::vk_attn::verify_zerocopy_active();
        if q8_dp4a_verify {
            if nl == 0
                || nl > 16
                || pos0 == 0
                || hd != crate::vk_attn::VK_ATTN_HD
                || !crate::vk_attn::is_supported_group(group)
            {
                return false;
            }
        } else if !vk_mode.should_try_verify_with_zc(
            nl,
            pos0,
            hd,
            group,
            !d.has_qk_norm,
            zc_verify_kv,
        ) {
            return false;
        }
        let (tid, nth) = (ctx.tid, ctx.nthreads);
        let scale = 1.0 / (hd as f32).sqrt();
        let ai = self.att_index[l];

        // The attended ABBA probe can defer the local suffix. Keep production
        // scheduling unchanged until that wins consistently on device.
        #[cfg(test)]
        let overlap = is_q8 && self.overlap_verify_kv8;
        #[cfg(not(test))]
        let overlap = false;
        if !overlap {
            self.write_k(tss, l, pos0, qheads.clone());
        }
        if d.has_attn_gate && !self.attn_tiled && !self.kv.any8() {
            for (ln, ts) in tss.iter().enumerate() {
                for h in qheads.clone() {
                    let c = self.acol(h, ln);
                    let gslice = if qkv_row_split {
                        &ts.qg[h * hd..(h + 1) * hd]
                    } else {
                        self.attn_gate_slice(&ts.qg, h)
                    };
                    // SAFETY: column (ln, h) owned by this thread; published by ibar below.
                    unsafe {
                        self.attention_sigmoid(gslice, self.scratch.agate.at(c * hd..(c + 1) * hd));
                    }
                }
            }
        }
        if tid == 0 {
            let kv_hints = if !is_q8 {
                Some(crate::vk_attn::VerifyKv::F16(
                    self.kcache.ptr_at(ai * nkv * self.n_ctx * hd).cast_const(),
                    self.n_ctx * hd,
                    self.vcache.ptr_at(self.vrow(ai, 0)).cast_const(),
                    self.v_stride,
                ))
            } else {
                Some(crate::vk_attn::VerifyKv::Packed(
                    self.kcache8.ptr_at(self.k8row(ai, 0, 0)),
                    self.vcache8.ptr_at(self.v8row(ai, 0, 0)),
                    self.n_ctx,
                    hd,
                ))
            };
            // SAFETY: tid == 0 owns Vulkan prepare; slot_ok published by ibar below.
            unsafe {
                crate::vk_attn::prepare_verify_kv(is_q8, nl, d.n_head, nkv, pos0, scale, kv_hints);
            }
        }
        self.ibar(ctx);
        if !crate::vk_attn::mt_slot_ok(0) {
            return false;
        }

        // Stage exact FP32 Q for owned heads and cooperatively stage shared prefix KV [0..pos0)
        // (skipped automatically when zero-copy KV host import succeeded in `mt_verify_prepare`).
        for (ln, ts) in tss.iter().enumerate() {
            for h in qheads.clone() {
                // SAFETY: disjoint (ln, h) heads per thread; buf_q sized for T * H * 128.
                unsafe {
                    crate::vk_attn::mt_verify_stage_q_head(ln, h, ts.q[h * hd..].as_ptr());
                }
            }
        }
        if !is_q8 {
            // SAFETY: prefix KV [0..pos0) complete and read-only; threads write disjoint staging slices.
            unsafe {
                crate::vk_attn::mt_verify_stage_kv_f16_vt(
                    self.kcache.ptr_at(ai * nkv * self.n_ctx * hd),
                    self.n_ctx * hd,
                    self.vcache.ptr_at(self.vrow(ai, 0)),
                    self.v_stride,
                    tid,
                    nth,
                );
            }
        } else {
            let rb = kv8::row_bytes(hd);
            // SAFETY: prefix Q8 KV [0..pos0) complete and read-only; threads write disjoint staging slices.
            unsafe {
                crate::vk_attn::mt_verify_stage_kv_q8(
                    self.kcache8.ptr_at(self.k8row(ai, 0, 0)),
                    self.n_ctx * rb,
                    self.vcache8.ptr_at(self.v8row(ai, 0, 0)),
                    self.n_ctx * rb,
                    tid,
                    nth,
                );
            }
        }
        // Zero-copy VerifyKv::Packed imports the live KV8 slab where row
        // pos0 - 1 (GPU read) and row pos0 (CPU write_k) share a 64 B cache
        // line (Q8_0_ROW_BYTES = 136). Only defer write_k across GPU execution
        // when prefix KV was staged into a disjoint GPU buffer.
        let defer_write_k = overlap && !crate::vk_attn::mt_slot_uses_zc(0);
        if overlap && !defer_write_k {
            self.write_k(tss, l, pos0, qheads.clone());
        }
        self.ibar(ctx);

        // SAFETY: the staging barrier publishes Q and prefix KV to thread 0.
        let submitted = tid == 0 && unsafe { crate::vk_attn::mt_verify_submit_only() };
        // Disjoint staging buffer guarantees CPU writes to [pos0..) never share
        // a cache line with GPU reads of [0..pos0). The post-wait ibar publishes both.
        if defer_write_k {
            self.write_k(tss, l, pos0, qheads.clone());
        }
        if tid == 0 {
            // SAFETY: only the submitting thread waits for this slot.
            let ok = submitted && unsafe { crate::vk_attn::mt_wait(0) };
            crate::vk_attn::set_last_ok(ok);
        }
        self.ibar(ctx);
        if !crate::vk_attn::mt_slot_ok(0) {
            return false;
        }

        let mut tree_masks = [0u16; 16];
        if let Some(tr) = tree {
            tree_masks[..nl].copy_from_slice(&tr.mask[..nl]);
        } else {
            for (ln, m) in tree_masks.iter_mut().enumerate().take(nl) {
                *m = ((1u32 << (ln + 1)) - 1) as u16;
            }
        }
        let agate_ptr = if d.has_attn_gate {
            self.scratch.agate.ptr_at(0)
        } else {
            std::ptr::null()
        };
        if !is_q8 {
            // SAFETY: GPU partials & local KV [pos0..pos0+nl) complete; threads write disjoint (ln, h) outputs.
            unsafe {
                crate::vk_attn::mt_verify_merge_f16_vt(
                    &tree_masks[..nl],
                    self.kcache.ptr_at(ai * nkv * self.n_ctx * hd),
                    self.n_ctx * hd,
                    self.vcache.ptr_at(self.vrow(ai, 0)),
                    self.v_stride,
                    agate_ptr,
                    self.lanes,
                    self.scratch.o.ptr_at(0, 0),
                    self.scratch.o.stride,
                    tid,
                    nth,
                );
            }
        } else {
            let rb = kv8::row_bytes(hd);
            // SAFETY: GPU partials & local Q8 KV [pos0..pos0+nl) complete; threads write disjoint (ln, h) outputs.
            unsafe {
                crate::vk_attn::mt_verify_merge_q8(
                    &tree_masks[..nl],
                    self.kcache8.ptr_at(self.k8row(ai, 0, 0)),
                    self.n_ctx * rb,
                    self.vcache8.ptr_at(self.v8row(ai, 0, 0)),
                    self.n_ctx * rb,
                    agate_ptr,
                    self.lanes,
                    self.scratch.o.ptr_at(0, 0),
                    self.scratch.o.stride,
                    tid,
                    nth,
                );
            }
        }
        true
    }

    /// Multi-slot attention (`verify_multi_slot`): each active sequence `s` reads/writes ONLY its
    /// own [`KvBacking`] at its own `pos0` (zero cross-tenant KV leakage, 0-ULP bit-exact to `B=1`).
    #[expect(clippy::needless_range_loop)]
    fn attn_core_multi_slot(
        &self,
        ctx: &mut Ctx,
        tss: &mut [ThreadState],
        l: usize,
        qheads: Range<usize>,
        qkv_row_split: bool,
        ms: &MultiSlotRun,
    ) {
        let d = &self.plan.desc;
        let nkv = d.n_head_kv;
        let hd = d.head_dim;
        let group = d.n_head / nkv;
        let ai = self.att_index[l];
        let kv_len = nkv * self.n_ctx * hd;
        let scale = d
            .transformer
            .as_ref()
            .map_or_else(|| 1.0 / (hd as f32).sqrt(), |t| t.attention_scale);
        let Mixer::Attention { k_norm, .. } = self.layer(l).mixer else {
            unreachable!()
        };
        let wkn = k_norm.map(|id| self.w(id).f32_slice());

        if !d.custom_attention()
            && cohort::supports_head(self.n_ctx, hd)
            && ms.cohorts.iter().any(|g| g.shared > 0)
            && self.attn_tiled
            && !self.kv.any8()
            && self.trace.is_none()
            && group <= 16
            && ms.seqs[..ms.n_seqs].iter().all(|seq| {
                let nl = seq.lane_end - seq.lane_start;
                seq.kv.pos0 + nl <= 32768 && !self.fused_at(seq.kv.pos0 + nl - 1, nl)
            })
        {
            #[cfg(any(test, feature = "testkit"))]
            if ctx.tid == 0 {
                self.cohort_hits.fetch_add(1, Relaxed);
            }
            return self.cohort_attention(ctx, tss, l, qheads, qkv_row_split, ms);
        }

        // When `qkv_row_split` is active and any sequence uses tiled/fused attention, pack local Q
        // columns for all packed lanes once into `tss[0].aq16_local` / `aq8_local`.
        if qkv_row_split {
            let need_tiled = (0..ms.n_seqs).any(|s| {
                let seq = &ms.seqs[s];
                let nl_s = seq.lane_end - seq.lane_start;
                let last_s = seq.kv.pos0 + nl_s - 1;
                self.fused_at(last_s, nl_s) || self.tiled_at_lanes(last_s, nl_s)
            });
            if need_tiled {
                for kvh in 0..nkv {
                    self.pack_q_local_kvh(tss, l, kvh, &qheads);
                }
            }
        }

        // Batch K-cache writes for all short-context multi-lane sequences (`nl_s > 1`) into a
        // single barrier per layer instead of one barrier per sequence (saves `(B-1) * n_layer`
        // barriers/step; each sequence writes only to its own disjoint `seq.kv.kcache`).
        let mut need_k_barrier = false;
        for s in 0..ms.n_seqs {
            let seq = &ms.seqs[s];
            let ln0 = seq.lane_start;
            let ln1 = seq.lane_end;
            let nl_s = ln1 - ln0;
            let pos0_s = seq.kv.pos0;
            let last_s = pos0_s + nl_s - 1;
            if nl_s > 1 && !(self.fused_at(last_s, nl_s) || self.tiled_at_lanes(last_s, nl_s)) {
                self.write_k_kv(&mut tss[ln0..ln1], l, pos0_s, qheads.clone(), ln0, &seq.kv);
                need_k_barrier = true;
            }
        }
        if need_k_barrier {
            self.ibar(ctx);
        }

        for s in 0..ms.n_seqs {
            let seq = &ms.seqs[s];
            let ln0 = seq.lane_start;
            let ln1 = seq.lane_end;
            let nl_s = ln1 - ln0;
            let pos0_s = seq.kv.pos0;
            let last_s = pos0_s + nl_s - 1;
            if self.fused_at(last_s, nl_s) || self.tiled_at_lanes(last_s, nl_s) {
                self.attn_core_tiled_for_kv(
                    ctx,
                    tss,
                    l,
                    pos0_s,
                    qheads.clone(),
                    qkv_row_split,
                    ln0,
                    nl_s,
                    &seq.kv,
                );
                // Ensure every thread finishes reading shared scratch (`akq`/`ap16`/`fpart`/`vpart`)
                // before the next sequence reuses it.
                if s + 1 < ms.n_seqs {
                    self.ibar(ctx);
                }
                continue;
            }
            // Short-context f16 per-head path (bit-identical to `attn_core` per-head).
            if nl_s == 1 {
                let ts = &mut tss[ln0];
                let pos = pos0_s;
                let n_kv = padded_n_kv(pos, self.n_ctx);
                // SAFETY: rope cache read-only during the run.
                let offset = usize::from(d.is_gemma() && d.window(l) > 0) * hd;
                let cache = unsafe { self.scratch.rope.at(ln0, offset..offset + hd) };
                let mut cur_kvh = usize::MAX;
                for h in qheads.clone() {
                    let kvh = h / group;
                    if kvh != cur_kvh {
                        cur_kvh = kvh;
                        // SAFETY: kraw complete (AttnQkv barrier), read-only here.
                        let kr = unsafe { self.scratch.kraw.at(ln0, kvh * hd..(kvh + 1) * hd) };
                        if let Some(wkn) = wkn {
                            ops::rms_norm_mul(kr, wkn, &mut ts.kn, d.rms_eps);
                        } else {
                            ts.kn.copy_from_slice(kr);
                        }
                        self.rope_half(&mut ts.kn, cache, &mut ts.k16);
                        if qheads.contains(&(kvh * group)) {
                            let at = ai * kv_len + (kvh * self.n_ctx + pos) * hd;
                            // SAFETY: designated writer of this row in `seq.kv`.
                            unsafe {
                                seq.kv.kcache.at(at..at + hd).copy_from_slice(&ts.k16[..hd]);
                            }
                        }
                    }
                    let kp = ts.k16.as_ptr();
                    self.attn_head_kv(
                        ts,
                        l,
                        h,
                        kvh,
                        ai,
                        kv_len,
                        pos,
                        n_kv,
                        scale,
                        ln0,
                        kp,
                        seq.kv.kcache,
                        seq.kv.vcache,
                    );
                }
            } else {
                for local_ln in 0..nl_s {
                    let gln = ln0 + local_ln;
                    let ts = &mut tss[gln];
                    let pos = pos0_s + local_ln;
                    let n_kv = padded_n_kv(pos, self.n_ctx);
                    for h in qheads.clone() {
                        let kvh = h / group;
                        let k_last = seq
                            .kv
                            .kcache
                            .ptr_at(ai * kv_len + (kvh * self.n_ctx + pos) * hd)
                            as *const u16;
                        self.attn_head_kv(
                            ts,
                            l,
                            h,
                            kvh,
                            ai,
                            kv_len,
                            pos,
                            n_kv,
                            scale,
                            gln,
                            k_last,
                            seq.kv.kcache,
                            seq.kv.vcache,
                        );
                    }
                }
            }
        }
    }

    /// Tiled / fused attention for one sub-sequence (`lanes ln0..ln0+nl`) over its isolated `kv`.
    #[allow(clippy::too_many_arguments)]
    fn attn_core_tiled_for_kv(
        &self,
        ctx: &mut Ctx,
        tss: &mut [ThreadState],
        l: usize,
        pos0: usize,
        qheads: Range<usize>,
        qkv_row_split: bool,
        ln0: usize,
        nl: usize,
        kv: &KvBacking,
    ) {
        let d = &self.plan.desc;
        let lt = self.layer(l);
        let Mixer::Attention { k_norm, .. } = lt.mixer else {
            unreachable!()
        };
        let (tid, nth) = (ctx.tid, ctx.nthreads);
        let hd = d.head_dim;
        let nkv = d.n_head_kv;
        let group = d.n_head / nkv;
        let ai = self.att_index[l];
        let kv_len = nkv * self.n_ctx * hd;
        let n_ctx = self.n_ctx;
        let scale = 1.0 / (hd as f32).sqrt();
        let wkn = k_norm.map(|id| self.w(id).f32_slice());
        let last = pos0 + nl - 1;

        for local_ln in 0..nl {
            let gln = ln0 + local_ln;
            let ts = &mut tss[gln];
            // SAFETY: rope cache read-only during the run.
            let cache = unsafe { self.scratch.rope.at(gln, 0..hd) };
            for kvh in 0..nkv {
                // SAFETY: kraw complete (AttnQkv barrier), read-only here.
                let kr = unsafe { self.scratch.kraw.at(gln, kvh * hd..(kvh + 1) * hd) };
                if let Some(wkn) = wkn {
                    ops::rms_norm_mul(kr, wkn, &mut ts.kn, d.rms_eps);
                } else {
                    ts.kn.copy_from_slice(kr);
                }
                let owner = qheads.contains(&(kvh * group));
                if self.kv.k8() {
                    self.k8_from_kv(
                        ts,
                        kvh,
                        if owner {
                            Some(self.k8row(ai, kvh, pos0 + local_ln))
                        } else {
                            None
                        },
                        kv.kcache8,
                        cache,
                    );
                } else {
                    self.rope_half(&mut ts.kn, cache, &mut ts.k16[kvh * hd..(kvh + 1) * hd]);
                    if owner {
                        let at = ai * kv_len + (kvh * n_ctx + pos0 + local_ln) * hd;
                        // SAFETY: designated writer of this row; no reader in this run.
                        unsafe {
                            kv.kcache
                                .at(at..at + hd)
                                .copy_from_slice(&ts.k16[kvh * hd..(kvh + 1) * hd]);
                        }
                    }
                }
                if self.kv.packed_v() && owner {
                    self.store_v8_kv(gln, ai, kvh, pos0 + local_ln, kv.vcache8);
                }
            }
        }
        if self.fused_at(last, nl) {
            return self.attn_core_fused_for_kv(ctx, tss, ai, pos0, qkv_row_split, ln0, nl, kv);
        }
        // [1] scores
        let rows = last + 1;
        let my = rows * nkv * tid / nth..rows * nkv * (tid + 1) / nth;
        const RB: usize = 64;
        for kvh in 0..nkv {
            let a = my.start.max(kvh * rows).min((kvh + 1) * rows) - kvh * rows;
            let b = my.end.max(kvh * rows).min((kvh + 1) * rows) - kvh * rows;
            if a >= b {
                continue;
            }
            let c0 = self.acol(kvh * group, ln0);
            let kbase = ai * kv_len + kvh * n_ctx * hd;
            let fused_k = self.kv.k8() && self.kv8_fused;
            if fused_k {
                let rb = kv8::row_bytes(hd);
                let aq8_base = if qkv_row_split {
                    tss[0].aq8_local.as_ptr()
                } else {
                    self.scratch.aq8.ptr_at(0) as *const u8
                };
                unsafe {
                    if a < b.min(pos0) {
                        ffi::oxe_dot_q8_tile(
                            hd as i32,
                            kv.kcache8.ptr_at(self.k8row(ai, kvh, a)),
                            rb as i64,
                            (b.min(pos0) - a) as i32,
                            aq8_base.add(c0 * rb),
                            rb as i64,
                            (nl * group) as i32,
                            self.scratch.akq.ptr_at(c0 * self.scratch.acs + a),
                            1,
                            self.scratch.acs as i64,
                        );
                    }
                    for p in a.max(pos0)..b {
                        let i = p - pos0;
                        kv8::score_local(
                            hd,
                            tss[ln0 + i].kq8[kvh * rb..].as_ptr(),
                            aq8_base.add((c0 + i * group) * rb),
                            (nl - i) * group,
                            self.scratch
                                .akq
                                .ptr_at((c0 + i * group) * self.scratch.acs + p),
                            self.scratch.acs,
                        );
                    }
                }
                continue;
            }
            if self.kv.k8() && a < b.min(pos0) {
                let ts0 = &mut tss[0];
                let aq16_c0 = if qkv_row_split {
                    unsafe { ts0.aq16_local.as_ptr().add(c0 * hd) }
                } else {
                    self.scratch.aq16.ptr_at(c0 * hd) as *const u16
                };
                unsafe {
                    kv8::scores_q8(
                        kv.kcache8.ptr_at(self.k8row(ai, kvh, 0)),
                        hd,
                        a,
                        b.min(pos0),
                        aq16_c0,
                        hd,
                        nl * group,
                        self.scratch.akq.ptr_at(c0 * self.scratch.acs + a),
                        self.scratch.acs,
                        &mut ts0.kv8s,
                        !d.has_qk_norm,
                    );
                }
            }
            let dot_fn = if d.has_qk_norm {
                ffi::oxe_dot_f16_tile
            } else {
                ffi::oxe_dot_f16_tile_f32
            };
            let aq16_base = if qkv_row_split {
                tss[0].aq16_local.as_ptr()
            } else {
                self.scratch.aq16.ptr_at(0) as *const u16
            };
            let mut p = if self.kv.k8() { b.min(pos0).max(a) } else { a };
            while p < b.min(pos0) {
                let pe = (p + RB).min(b.min(pos0));
                unsafe {
                    dot_fn(
                        hd as i32,
                        kv.kcache.ptr_at(kbase + p * hd),
                        hd as i64,
                        (pe - p) as i32,
                        aq16_base.add(c0 * hd),
                        hd as i64,
                        (nl * group) as i32,
                        self.scratch.akq.ptr_at(c0 * self.scratch.acs + p),
                        1,
                        self.scratch.acs as i64,
                        std::ptr::null(),
                    );
                }
                p = pe;
            }
            for p in a.max(pos0)..b {
                let i = p - pos0;
                unsafe {
                    dot_fn(
                        hd as i32,
                        tss[ln0 + i].k16[kvh * hd..].as_ptr(),
                        hd as i64,
                        1,
                        aq16_base.add((c0 + i * group) * hd),
                        hd as i64,
                        ((nl - i) * group) as i32,
                        self.scratch
                            .akq
                            .ptr_at((c0 + i * group) * self.scratch.acs + p),
                        1,
                        self.scratch.acs as i64,
                        std::ptr::null(),
                    );
                }
            }
        }
        self.ibar(ctx);
        // [2] softmax
        let n32 = (last + 1).div_ceil(32) * 32;
        let nrow = nl * d.n_head;
        let ts0 = &mut tss[0];
        for r in nrow * tid / nth..nrow * (tid + 1) / nth {
            let (local_ln, h) = (r / d.n_head, r % d.n_head);
            let pos = pos0 + local_ln;
            let c = self.acol(h, ln0 + local_ln);
            unsafe {
                ffi::oxe_attn_softmax_row_f16(
                    self.scratch.akq.ptr_at(c * self.scratch.acs),
                    pos as i32,
                    padded_n_kv(pos, n_ctx) as i32,
                    scale,
                    ts0.wp.as_mut_ptr(),
                    ts0.mask.as_mut_ptr(),
                    self.scratch.ap16.ptr_at(c * self.scratch.acs),
                    n32 as i32,
                );
            }
        }
        self.ibar(ctx);
        if tid == 0 {
            for i in 0..nl {
                self.scratch.decode_hwm_pos[ln0 + i].record_rows(pos0 + i + 1, n32);
            }
        }
        // [3] outputs
        if self.kv.v8() && self.kv8_fused {
            let ncol = nl * group;
            let nch = n32.div_ceil(kv8::PV_CHUNK);
            let all = n_ctx / kv8::PV_CHUNK;
            let cap = self.lanes * group * hd;
            let items = nkv * nch;
            for it in items * tid / nth..items * (tid + 1) / nth {
                let (kvh, ch) = (it / nch, it % nch);
                let (q0, q1) = (ch * kv8::PV_CHUNK, ((ch + 1) * kv8::PV_CHUNK).min(n32));
                let c0 = self.acol(kvh * group, ln0);
                unsafe {
                    kv8::pv_chunk(
                        self.kv8_pv,
                        kv.vcache8.ptr_at(self.v8row(ai, kvh, 0)),
                        hd,
                        q0,
                        q1,
                        self.scratch.ap16.ptr_at(c0 * self.scratch.acs),
                        self.scratch.acs,
                        ncol,
                        self.scratch.vpart.ptr_at((kvh * all + ch) * cap),
                        &mut ts0.kv8s,
                    );
                }
            }
            self.ibar(ctx);
            if tid == 0 {
                // Partial output columns restart at zero for each sequence.
                for lane in &self.scratch.decode_hwm_pos[..nl] {
                    lane.record_chunks(nch);
                }
            }
            for r in nkv * hd * tid / nth..nkv * hd * (tid + 1) / nth {
                let (kvh, dd) = (r / hd, r % hd);
                let c0 = self.acol(kvh * group, ln0);
                for col in 0..ncol {
                    let mut acc = 0f32;
                    for ch in 0..nch {
                        acc += unsafe {
                            *self
                                .scratch
                                .vpart
                                .ptr_at((kvh * all + ch) * cap + col * hd + dd)
                        };
                    }
                    let (local_ln, h) = (col / group, kvh * group + col % group);
                    unsafe {
                        *self.scratch.o.ptr_at(ln0 + local_ln, h * hd + dd) =
                            acc * *self.scratch.agate.ptr_at((c0 + col) * hd + dd);
                    }
                }
            }
            return;
        }
        let mut nf = [0i32; MAX_LANES * 16];
        for (c, v) in nf.iter_mut().enumerate().take(nl * group) {
            *v = padded_n_kv(pos0 + c / group, n_ctx) as i32;
        }
        let my = nkv * hd * tid / nth..nkv * hd * (tid + 1) / nth;
        let ncol = nl * group;
        const DB: usize = 32;
        for kvh in 0..nkv {
            let a = my.start.max(kvh * hd).min((kvh + 1) * hd) - kvh * hd;
            let b = my.end.max(kvh * hd).min((kvh + 1) * hd) - kvh * hd;
            let c0 = self.acol(kvh * group, ln0);
            if self.kv.packed_v() {
                let mut r = a;
                while r < b {
                    let re = b.min((r / kv8::QK + 1) * kv8::QK);
                    unsafe {
                        kv8::outputs_packed(
                            self.kv,
                            kv.vcache8.ptr_at(self.v8row(ai, kvh, 0)),
                            hd,
                            r,
                            re,
                            n32,
                            self.scratch.ap16.ptr_at(c0 * self.scratch.acs),
                            self.scratch.acs,
                            ncol,
                            ts0.kv8acc.as_mut_ptr(),
                            &mut ts0.kv8s,
                        );
                    }
                    for col in 0..ncol {
                        let (local_ln, g) = (col / group, col % group);
                        let h = kvh * group + g;
                        let gc = c0 + col;
                        for dd in r..re {
                            unsafe {
                                *self.scratch.o.ptr_at(ln0 + local_ln, h * hd + dd) = ts0.kv8acc
                                    [(dd - r) * ncol + col]
                                    * *self.scratch.agate.ptr_at(gc * hd + dd);
                            }
                        }
                    }
                    r = re;
                }
                continue;
            }
            let vbase = self.vrow(ai, kvh * hd);
            let pb = match self.attn_out {
                AttnOut::Pb(n) if ncol <= 64 => n,
                _ => 0,
            };
            if pb > 0 && ts0.pbst.len() < DB * ncol * 4 {
                ts0.pbst.resize(DB * ncol * 4, A16::default());
            }
            let mut r = a;
            while r < b {
                let re = (r + DB).min(b);
                if ts0.tmp.len() < DB * ncol {
                    ts0.tmp.resize(DB * ncol, 0.0);
                }
                let out = &mut ts0.tmp[..DB * ncol];
                unsafe {
                    if pb > 0 {
                        ffi::oxe_dot_f16_tile_pb(
                            n32 as i32,
                            kv.vcache.ptr_at(vbase + r * self.v_stride),
                            self.v_stride as i64,
                            (re - r) as i32,
                            self.scratch.ap16.ptr_at(c0 * self.scratch.acs),
                            self.scratch.acs as i64,
                            ncol as i32,
                            out.as_mut_ptr(),
                            ncol as i64,
                            1,
                            nf.as_ptr(),
                            pb as i32,
                            ts0.pbst.as_mut_ptr() as *mut u8,
                        );
                    } else {
                        ffi::oxe_dot_f16_tile(
                            n32 as i32,
                            kv.vcache.ptr_at(vbase + r * self.v_stride),
                            self.v_stride as i64,
                            (re - r) as i32,
                            self.scratch.ap16.ptr_at(c0 * self.scratch.acs),
                            self.scratch.acs as i64,
                            ncol as i32,
                            out.as_mut_ptr(),
                            ncol as i64,
                            1,
                            nf.as_ptr(),
                        );
                    }
                }
                for col in 0..ncol {
                    let (local_ln, g) = (col / group, col % group);
                    let h = kvh * group + g;
                    let gc = c0 + col;
                    for dd in r..re {
                        unsafe {
                            *self.scratch.o.ptr_at(ln0 + local_ln, h * hd + dd) = out
                                [(dd - r) * ncol + col]
                                * *self.scratch.agate.ptr_at(gc * hd + dd);
                        }
                    }
                }
                r = re;
            }
        }
    }

    /// Fused single-pass attention (`fattn::Fa` / `fattn::FaQ8`) for one multi-slot sequence.
    #[allow(clippy::too_many_arguments)]
    fn attn_core_fused_for_kv(
        &self,
        ctx: &mut Ctx,
        tss: &mut [ThreadState],
        ai: usize,
        pos0: usize,
        qkv_row_split: bool,
        ln0: usize,
        nl: usize,
        kv: &KvBacking,
    ) {
        let d = &self.plan.desc;
        let hd = d.head_dim;
        let nkv = d.n_head_kv;
        let group = d.n_head / nkv;
        let (tid, nth) = (ctx.tid, ctx.nthreads);
        if self.kv == KvType::KV8 {
            let mut k_local = [std::ptr::null::<u8>(); MAX_LANES];
            let mut vraw = [std::ptr::null::<f32>(); MAX_LANES];
            for i in 0..nl {
                k_local[i] = tss[ln0 + i].kq8.as_ptr();
                vraw[i] = self.scratch.vraw.ptr_at(ln0 + i, 0);
            }
            let ts0 = &mut tss[0];
            let rb = kv8::row_bytes(hd);
            let q8_base = if qkv_row_split {
                ts0.aq8_local.as_ptr()
            } else {
                self.scratch.aq8.ptr_at(0) as *const u8
            };
            let fa = fattn::FaQ8 {
                hd,
                nkv,
                group,
                nl,
                pos0,
                ch: self.attn_fused_ch,
                scale: 1.0 / (hd as f32).sqrt(),
                k: kv.kcache8.ptr_at(self.k8row(ai, 0, 0)),
                n_ctx: self.n_ctx,
                k_local,
                v: kv.vcache8.ptr_at(self.v8row(ai, 0, 0)),
                vraw,
                // SAFETY: `ln0 * group` shifts column base cleanly to `self.acol(kvh * group, ln0)`.
                q8: unsafe { q8_base.add(ln0 * group * rb) },
                gate: self.scratch.agate.ptr_at(ln0 * group * hd),
                cpk: self.lanes * group,
                part: self.scratch.fpart.ptr_at(0),
                ml: self.scratch.fml.ptr_at(0),
                out: self.scratch.o.ptr_at(ln0, 0),
                out_ls: self.scratch.o.stride,
                fast_max_mid_chunks: 0,
            };
            unsafe {
                fa.chunks_stats_tree(tid, nth, &mut ts0.fa, self.att_stats.as_ref(), None);
            }
            self.ibar(ctx);
            unsafe {
                fa.merge_tree_long_ctx(tid, nth, &mut ts0.fa, None, None);
            }
            return;
        }
        let mut k_local = [std::ptr::null::<u16>(); MAX_LANES];
        for i in 0..nl {
            k_local[i] = tss[ln0 + i].k16.as_ptr();
        }
        let ts0 = &mut tss[0];
        let q16_base = if qkv_row_split {
            ts0.aq16_local.as_ptr()
        } else {
            self.scratch.aq16.ptr_at(0) as *const u16
        };
        let fa = fattn::Fa {
            hd,
            nkv,
            group,
            nl,
            pos0,
            ch: self.attn_fused_ch,
            scale: 1.0 / (hd as f32).sqrt(),
            k: kv.kcache.ptr_at(ai * nkv * self.n_ctx * hd),
            n_ctx: self.n_ctx,
            k_local,
            vt: kv.vcache.ptr_at(self.vrow(ai, 0)),
            v_stride: self.v_stride,
            // SAFETY: `ln0 * group` shifts column base cleanly to `self.acol(kvh * group, ln0)`.
            q16: unsafe { q16_base.add(ln0 * group * hd) },
            gate: self.scratch.agate.ptr_at(ln0 * group * hd),
            cpk: self.lanes * group,
            part: self.scratch.fpart.ptr_at(0),
            ml: self.scratch.fml.ptr_at(0),
            out: self.scratch.o.ptr_at(ln0, 0),
            out_ls: self.scratch.o.stride,
            fast_max_mid_chunks: 0,
        };
        unsafe {
            fa.chunks_stats_kq_f32_tree(
                tid,
                nth,
                &mut ts0.fa,
                self.att_stats.as_ref(),
                !d.has_qk_norm,
                None,
            );
        }
        self.ibar(ctx);
        unsafe {
            fa.merge_tree(tid, nth, &mut ts0.fa, None);
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[expect(clippy::needless_range_loop)]
    fn attn_core(
        &self,
        ctx: &mut Ctx,
        tss: &mut [ThreadState],
        l: usize,
        pos0: usize,
        qheads: Range<usize>,
        qkv_row_split: bool,
        tree: Option<&fattn::TreeSpec>,
        fused_out_rows: Option<Range<usize>>,
    ) {
        if let Some(cache) = &self.tq4 {
            return self.tq4_attention(cache, ctx, tss, l, pos0, qheads, tree);
        }
        let nl = tss.len();
        if nl >= 2
            && !self.plan.desc.custom_attention()
            && fused_out_rows.is_none()
            && self.try_vk_attn_verify(ctx, tss, l, pos0, qheads.clone(), qkv_row_split, tree)
        {
            return;
        }
        // the same decision on every thread (same run); tiled and per-head are bit-identical,
        // fused (opt-in) is its own class with its own cutoffs
        let last = match tree {
            Some(tr) => pos0 + tr.max_depth(nl),
            None => pos0 + nl - 1,
        };
        if self.fused_at(last, tss.len()) || self.tiled_at_lanes(last, tss.len()) {
            #[cfg(any(test, feature = "f32-reference"))]
            if self.attn_check.is_some() && self.attn_ref.is_none() {
                self.attn_core_tiled(ctx, tss, l, pos0, qheads.clone(), qkv_row_split, tree, None);
                #[cfg(test)]
                if self.fused_degrade != 0.0 && self.attn_fused() {
                    self.degrade_fused(ctx, tss.len(), qheads.clone());
                }
                return self.attn_check_ref(ctx, tss, l, pos0, qheads);
            }
            #[cfg(test)]
            if self.fused_degrade != 0.0 && self.attn_fused() {
                self.attn_core_tiled(ctx, tss, l, pos0, qheads.clone(), qkv_row_split, tree, None);
                return self.degrade_fused(ctx, tss.len(), qheads);
            }
            return self.attn_core_tiled(
                ctx,
                tss,
                l,
                pos0,
                qheads,
                qkv_row_split,
                tree,
                fused_out_rows,
            );
        }
        let d = &self.plan.desc;
        let lt = self.layer(l);
        let Mixer::Attention { k_norm, .. } = lt.mixer else {
            unreachable!()
        };
        let hd = d.head_dim;
        let group = d.n_head / d.n_head_kv;
        let ai = self.att_index[l];
        let kv_len = d.n_head_kv * self.n_ctx * hd;
        let scale = d
            .transformer
            .as_ref()
            .map_or_else(|| 1.0 / (hd as f32).sqrt(), |t| t.attention_scale);
        let wkn = k_norm.map(|id| self.w(id).f32_slice());
        if tss.len() == 1 {
            let ts = &mut tss[0];
            let pos = pos0;
            let n_kv = padded_n_kv(pos, self.n_ctx);
            // SAFETY: rope cache read-only during the run.
            let offset = usize::from(d.is_gemma() && d.window(l) > 0) * hd;
            let cache = unsafe { self.scratch.rope.at(0, offset..offset + hd) };
            let mut cur_kvh = usize::MAX;
            for h in qheads.clone() {
                let kvh = h / group;
                if kvh != cur_kvh {
                    cur_kvh = kvh;
                    // SAFETY: kraw complete (AttnQkv barrier), read-only here.
                    let kr = unsafe { self.scratch.kraw.at(0, kvh * hd..(kvh + 1) * hd) };
                    if let Some(wkn) = wkn {
                        ops::rms_norm_mul(kr, wkn, &mut ts.kn, d.rms_eps);
                        if self.trace.is_some() && qheads.contains(&(kvh * group)) {
                            self.tr(
                                "Kcur_normed",
                                Some(l),
                                d.n_head_kv * hd,
                                kvh * hd,
                                &ts.kn.clone(),
                            );
                        }
                    } else {
                        ts.kn.copy_from_slice(kr);
                    }
                    self.rope_half(&mut ts.kn, cache, &mut ts.k16);
                    if qheads.contains(&(kvh * group)) {
                        // designated writer of this KV head's cache row at `pos`
                        let at = ai * kv_len + (kvh * self.n_ctx + pos) * hd;
                        // SAFETY: only the thread owning query head kvh*group writes this row.
                        unsafe { self.kcache.at(at..at + hd).copy_from_slice(&ts.k16[..hd]) };
                        if self.trace.is_some() {
                            self.tr("Kcur", Some(l), d.n_head_kv * hd, kvh * hd, &ts.kn.clone());
                        }
                    }
                }
                let kp = ts.k16.as_ptr();
                self.attn_head(ts, l, h, kvh, ai, kv_len, pos, n_kv, scale, 0, kp);
            }
            return;
        }
        // several lanes: the designated writers put every lane's K row into the cache, then
        // (after a barrier) each lane attends over the cache rows <= its position. The K
        // values are the same bits a one-token step computes locally.
        self.write_k(tss, l, pos0, qheads.clone());
        self.ibar(ctx);
        if let Some(tr) = tree {
            // Zero-copy batched tree attention for `<4K` contexts:
            // - Shared contiguous prefix `0..pos0` (K) and `0..p_blk` (V^T, p_blk = pos0 & !31)
            //   are read directly from live kcache/vcache ONCE across all lanes & heads of each
            //   KV head owned by this thread (zero full-prefix memcpy!).
            // - Only the tiny per-lane tail `p_blk..len_ln` (<= 64 elements = <= 2 KiB on stack)
            //   is assembled for non-linear lanes; bit-identical to sequential 1-token decode.
            let nl = tss.len();
            let last = pos0 + tr.max_depth(nl);
            let n32 = (last + 1).div_ceil(32) * 32;
            let p_blk = pos0 & !31;
            let dot_fn = if d.has_qk_norm {
                ffi::oxe_dot_f16_tile
            } else {
                ffi::oxe_dot_f16_tile_f32
            };
            const RB: usize = 64;
            const DB: usize = 16;
            const MAX_TAIL: usize = (31 + MAX_LANES).div_ceil(32) * 32;
            let max_nh = (64 / nl).max(1);
            let (head_ts, tail_ts) = tss.split_at_mut(1);
            let ts0 = &mut head_ts[0];
            let mut tail_v = [0u16; DB * MAX_TAIL];
            let mut out = [0f32; DB * 64];
            let mut h0 = qheads.start;
            while h0 < qheads.end {
                let kvh = h0 / group;
                let h1 = qheads.end.min((kvh + 1) * group).min(h0 + max_nh);
                let nh = h1 - h0;
                let ncol = nl * nh;
                if ts0.tree_q16.len() < ncol * hd {
                    ts0.tree_q16.resize(ncol * hd, 0);
                }
                if ts0.tree_kq.len() < ncol * n32 {
                    ts0.tree_kq.resize(ncol * n32, 0.0);
                }
                if ts0.tree_p16.len() < ncol * n32 {
                    ts0.tree_p16.resize(ncol * n32, 0);
                }
                if ts0.pbst.len() < DB * ncol * 4 {
                    ts0.pbst.resize(DB * ncol * 4, A16::default());
                }
                for hi in 0..nh {
                    let h = h0 + hi;
                    ops::fp32_to_fp16(
                        &ts0.q[h * hd..(h + 1) * hd],
                        &mut ts0.tree_q16[hi * hd..(hi + 1) * hd],
                    );
                }
                for (i, ts) in tail_ts.iter().enumerate() {
                    let ln = i + 1;
                    for hi in 0..nh {
                        let h = h0 + hi;
                        let col = ln * nh + hi;
                        ops::fp32_to_fp16(
                            &ts.q[h * hd..(h + 1) * hd],
                            &mut ts0.tree_q16[col * hd..(col + 1) * hd],
                        );
                    }
                }
                let kbase = ai * kv_len + kvh * self.n_ctx * hd;
                // [1a] Shared prefix K[0..pos0] directly from live kcache (zero memcpy)
                let mut p = 0usize;
                while p < pos0 {
                    let pe = (p + RB).min(pos0);
                    unsafe {
                        dot_fn(
                            hd as i32,
                            self.kcache.ptr_at(kbase + p * hd),
                            hd as i64,
                            (pe - p) as i32,
                            ts0.tree_q16.as_ptr(),
                            hd as i64,
                            ncol as i32,
                            ts0.tree_kq.as_mut_ptr().add(p),
                            1,
                            n32 as i64,
                            std::ptr::null(),
                        );
                    }
                    p = pe;
                }
                // [1b] Per-lane ancestor chain K[pos0 + anc[ln][0..=d_ln]] (<= 8 rows, zero memcpy)
                for ln in 0..nl {
                    let d_ln = tr.depth[ln] as usize;
                    let col0 = ln * nh;
                    for k in 0..=d_ln {
                        let anc_ln = tr.anc[ln][k] as usize;
                        unsafe {
                            dot_fn(
                                hd as i32,
                                self.kcache.ptr_at(kbase + (pos0 + anc_ln) * hd),
                                hd as i64,
                                1,
                                ts0.tree_q16.as_ptr().add(col0 * hd),
                                hd as i64,
                                nh as i32,
                                ts0.tree_kq.as_mut_ptr().add(col0 * n32 + pos0 + k),
                                1,
                                n32 as i64,
                                std::ptr::null(),
                            );
                        }
                    }
                }
                // [2] Exact FA-off softmax row -> f16 probabilities on [0, n32)
                for ln in 0..nl {
                    let pos_ln = pos0 + tr.depth[ln] as usize;
                    let n_kv = padded_n_kv(pos_ln, self.n_ctx);
                    for hi in 0..nh {
                        let col = ln * nh + hi;
                        let mut row_scale = scale;
                        if let Some(t) = &d.transformer {
                            let row = &mut ts0.tree_kq[col * n32..col * n32 + pos_ln + 1];
                            if t.attention_cap > 0. {
                                for v in row.iter_mut() {
                                    *v = t.attention_cap * (*v * scale / t.attention_cap).tanh();
                                }
                                row_scale = 1.;
                            }
                            let window = d.window(l);
                            if window > 0 {
                                row[..(pos_ln + 1).saturating_sub(window)].fill(f32::NEG_INFINITY);
                            }
                        }
                        let mut peaks = [-1; 3];
                        let capture = self.pld && l + 1 == d.n_layer && ln == 0 && h0 + hi == 0;
                        // SAFETY: peaks is null or a live three-element output for this call.
                        unsafe {
                            ffi::oxe_attn_softmax_row_f16_peaks(
                                ts0.tree_kq.as_ptr().add(col * n32),
                                pos_ln as i32,
                                n_kv as i32,
                                row_scale,
                                ts0.wp.as_mut_ptr(),
                                ts0.mask.as_mut_ptr(),
                                ts0.tree_p16.as_mut_ptr().add(col * n32),
                                n32 as i32,
                                if capture {
                                    peaks.as_mut_ptr()
                                } else {
                                    std::ptr::null_mut()
                                },
                            );
                        }
                        if capture {
                            *self.peaks.lock().unwrap() = Some((pos_ln, peaks));
                        }
                    }
                }
                // [3] V^T . p: shared zero-copy prefix [0..p_blk) + tiny <=64-elem L1 stack tail
                let vbase = self.vrow(ai, kvh * hd);
                let mut r = 0usize;
                while r < hd {
                    let re = (r + DB).min(hd);
                    let nr = re - r;
                    unsafe {
                        ffi::oxe_dot_f16_tile_init_acc(
                            p_blk as i32,
                            self.vcache.ptr_at(vbase + r * self.v_stride),
                            self.v_stride as i64,
                            nr as i32,
                            ts0.tree_p16.as_ptr(),
                            n32 as i64,
                            ncol as i32,
                            0,
                            ts0.pbst.as_mut_ptr() as *mut u8,
                        );
                    }
                    for ln in 0..nl {
                        let col0 = ln * nh;
                        let d_ln = tr.depth[ln] as usize;
                        let pos_ln = pos0 + d_ln;
                        let len_ln = (pos_ln + 1).div_ceil(32) * 32;
                        let tail_n = len_ln - p_blk;
                        debug_assert!(tail_n <= MAX_TAIL);
                        let n_full = padded_n_kv(pos_ln, self.n_ctx);
                        let n_full_rem = n_full - p_blk;
                        let (vptr, vstr, tail_zero_x) = if tr.linear[ln] {
                            (
                                self.vcache.ptr_at(vbase + r * self.v_stride + p_blk) as *const u16,
                                self.v_stride,
                                0i32,
                            )
                        } else {
                            let pref_rem = pos0 - p_blk;
                            for dd in 0..nr {
                                let dst = &mut tail_v[dd * tail_n..(dd + 1) * tail_n];
                                let vsrc = vbase + (r + dd) * self.v_stride;
                                unsafe {
                                    if pref_rem > 0 {
                                        dst[..pref_rem].copy_from_slice(
                                            self.vcache.at(vsrc + p_blk..vsrc + pos0),
                                        );
                                    }
                                    for k in 0..=d_ln {
                                        let anc_ln = tr.anc[ln][k] as usize;
                                        dst[pref_rem + k] =
                                            *self.vcache.ptr_at(vsrc + pos0 + anc_ln);
                                    }
                                }
                                dst[pref_rem + d_ln + 1..tail_n].fill(0);
                            }
                            (tail_v.as_ptr(), tail_n, 1i32)
                        };
                        unsafe {
                            ffi::oxe_dot_f16_tile_finish_acc(
                                tail_n as i32,
                                vptr,
                                vstr as i64,
                                nr as i32,
                                ts0.tree_p16.as_ptr().add(col0 * n32 + p_blk),
                                n32 as i64,
                                nh as i32,
                                ts0.pbst.as_mut_ptr().add(col0 * 4) as *mut u8,
                                (ncol * 4) as i32,
                                n_full_rem as i32,
                                tail_zero_x,
                                out.as_mut_ptr(),
                                nh as i64,
                                1,
                            );
                        }
                        for hi in 0..nh {
                            let h = h0 + hi;
                            let o = unsafe { self.scratch.o.at(ln, h * hd + r..h * hd + re) };
                            for dd in 0..nr {
                                o[dd] = out[dd * nh + hi];
                            }
                        }
                    }
                    r = re;
                }
                if d.has_attn_gate {
                    for hi in 0..nh {
                        let h = h0 + hi;
                        self.attention_sigmoid(self.attn_gate_slice(&ts0.qg, h), &mut ts0.gsig);
                        let o = unsafe { self.scratch.o.at(0, h * hd..(h + 1) * hd) };
                        for j in 0..hd {
                            o[j] *= ts0.gsig[j];
                        }
                    }
                    for (i, ts) in tail_ts.iter_mut().enumerate() {
                        let ln = i + 1;
                        for hi in 0..nh {
                            let h = h0 + hi;
                            self.attention_sigmoid(self.attn_gate_slice(&ts.qg, h), &mut ts.gsig);
                            let o = unsafe { self.scratch.o.at(ln, h * hd..(h + 1) * hd) };
                            for j in 0..hd {
                                o[j] *= ts.gsig[j];
                            }
                        }
                    }
                }
                h0 = h1;
            }
            return;
        }
        for (ln, ts) in tss.iter_mut().enumerate() {
            let pos = pos0 + ln;
            let n_kv = padded_n_kv(pos, self.n_ctx);
            for h in qheads.clone() {
                let kvh = h / group;
                let k_last = self
                    .kcache
                    .ptr_at(ai * kv_len + (kvh * self.n_ctx + pos) * hd)
                    as *const u16;
                self.attn_head(ts, l, h, kvh, ai, kv_len, pos, n_kv, scale, ln, k_last);
            }
        }
    }

    /// Tiled attention (archived docs/lab-notes/M3-ATTN.md): the same per-element arithmetic as [`Self::attn_head`]
    /// (every score and every output is one `ggml_vec_dot_f16`, the softmax row is
    /// `soft_max_f32` over the padded n_kv), but split over ALL threads by KV position (scores)
    /// and by V^T row (outputs), with each K / V^T row loaded once for all query heads of its
    /// KV head and all lanes. Three steps separated by two barriers inside the phase:
    /// [1] scores K^T q, [2] softmax rows -> f16 probabilities, [3] V^T p (+ sigmoid gate) -> O.
    /// Pack thread-local Q columns (`aq16_local` + optional `aq8_local`) ONLY for KV head `kvh`
    /// when `AttnQkvRowSplit` is active (zero extra barriers). Reuses already-normed/RoPE'd
    /// `tss[ln].q` for query heads owned by this thread (`qheads`), avoiding redundant norm/RoPE,
    /// and skips untouched KV heads entirely.
    fn pack_q_local_kvh(
        &self,
        tss: &mut [ThreadState],
        l: usize,
        kvh: usize,
        qheads: &Range<usize>,
    ) {
        let d = &self.plan.desc;
        let Mixer::Attention { q_norm, .. } = self.layer(l).mixer else {
            unreachable!()
        };
        let hd = d.head_dim;
        let group = d.n_head / d.n_head_kv;
        let nl = tss.len();
        let wqn = q_norm.map(|id| self.w(id).f32_slice());
        let need16 = self.lanes * d.n_head * hd;
        let rb = kv8::row_bytes(hd);
        let need8 = if self.kv.k8() {
            self.lanes * d.n_head * rb
        } else {
            0
        };
        let (head_ts, tail_ts) = tss.split_at_mut(1);
        let ts0 = &mut head_ts[0];
        if ts0.aq16_local.len() < need16 {
            ts0.aq16_local.resize(need16, 0);
        }
        if need8 > 0 && ts0.aq8_local.len() < need8 {
            ts0.aq8_local.resize(need8, 0);
        }
        let h_start = kvh * group;
        let h_end = h_start + group;
        for ln in 0..nl {
            // SAFETY: rope cache read-only; qraw complete since AttnQkv barrier.
            let cache = unsafe { self.scratch.rope.at(ln, 0..hd) };
            for h in h_start..h_end {
                let c = self.acol(h, ln);
                if qheads.contains(&h) {
                    // Already normed + RoPE'd by `attn_qkv_post` on this thread!
                    let q_ready = if ln == 0 {
                        &ts0.q[h * hd..(h + 1) * hd]
                    } else {
                        &tail_ts[ln - 1].q[h * hd..(h + 1) * hd]
                    };
                    ops::fp32_to_fp16(q_ready, &mut ts0.aq16_local[c * hd..(c + 1) * hd]);
                    if need8 > 0 {
                        kv8::quant_row(q_ready, &mut ts0.aq8_local[c * rb..(c + 1) * rb]);
                    }
                } else {
                    let qr = unsafe { self.scratch.qraw.at(ln, h * hd..(h + 1) * hd) };
                    let qbuf = &mut ts0.tmp[..hd];
                    if let Some(wqn) = wqn {
                        ops::rms_norm_mul(qr, wqn, qbuf, d.rms_eps);
                    } else {
                        qbuf.copy_from_slice(qr);
                    }
                    if need8 == 0 {
                        self.rope_half(qbuf, cache, &mut ts0.aq16_local[c * hd..(c + 1) * hd]);
                        continue;
                    }
                    apply_rope_inplace(qbuf, d.n_rot, cache, d.rope_neox);
                    ops::fp32_to_fp16(qbuf, &mut ts0.aq16_local[c * hd..(c + 1) * hd]);
                    if need8 > 0 {
                        kv8::quant_row(qbuf, &mut ts0.aq8_local[c * rb..(c + 1) * rb]);
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[expect(clippy::chunks_exact_to_as_chunks, clippy::needless_range_loop)]
    fn attn_core_tiled(
        &self,
        ctx: &mut Ctx,
        tss: &mut [ThreadState],
        l: usize,
        pos0: usize,
        qheads: Range<usize>,
        qkv_row_split: bool,
        tree: Option<&fattn::TreeSpec>,
        fused_out_rows: Option<Range<usize>>,
    ) {
        let d = &self.plan.desc;
        let lt = self.layer(l);
        let Mixer::Attention { k_norm, .. } = lt.mixer else {
            unreachable!()
        };
        let (tid, nth) = (ctx.tid, ctx.nthreads);
        let hd = d.head_dim;
        let nkv = d.n_head_kv;
        let group = d.n_head / nkv;
        let nl = tss.len();
        let ai = self.att_index[l];
        let kv_len = nkv * self.n_ctx * hd;
        let n_ctx = self.n_ctx;
        let scale = 1.0 / (hd as f32).sqrt();
        let wkn = k_norm.map(|id| self.w(id).f32_slice());
        let last = match tree {
            Some(tr) => pos0 + tr.max_depth(nl),
            None => pos0 + nl - 1,
        };
        // K rows of this run's positions: computed by every thread (identical bits, as in the
        // per-head path), kept locally for the scores and stored by the designated writer (the
        // owner of query head kvh*group). Nobody reads these cache rows during this run.
        for (ln, ts) in tss.iter_mut().enumerate() {
            // SAFETY: rope cache read-only during the run.
            let cache = unsafe { self.scratch.rope.at(ln, 0..hd) };
            for kvh in 0..nkv {
                // SAFETY: kraw complete (AttnQkv barrier), read-only here.
                let kr = unsafe { self.scratch.kraw.at(ln, kvh * hd..(kvh + 1) * hd) };
                if let Some(wkn) = wkn {
                    ops::rms_norm_mul(kr, wkn, &mut ts.kn, d.rms_eps);
                } else {
                    ts.kn.copy_from_slice(kr);
                }
                let owner = qheads.contains(&(kvh * group));
                if self.kv.k8() {
                    // int8: the local copy is what the cache row holds, f16(deq(quant(k)))
                    self.k8_from_kv(
                        ts,
                        kvh,
                        if owner {
                            Some(self.k8row(ai, kvh, pos0 + ln))
                        } else {
                            None
                        },
                        self.kcache8,
                        cache,
                    );
                } else {
                    self.rope_half(&mut ts.kn, cache, &mut ts.k16[kvh * hd..(kvh + 1) * hd]);
                    if owner {
                        let at = ai * kv_len + (kvh * n_ctx + pos0 + ln) * hd;
                        // SAFETY: designated writer of this row; no reader in this run.
                        unsafe {
                            self.kcache
                                .at(at..at + hd)
                                .copy_from_slice(&ts.k16[kvh * hd..(kvh + 1) * hd])
                        };
                    }
                }
                if self.kv.packed_v() && owner {
                    // read in step [3], after two barriers
                    self.store_v8(ln, ai, kvh, pos0 + ln);
                }
            }
        }
        #[cfg(any(test, feature = "f32-reference"))]
        if let Some(f) = self.attn_ref {
            return self.attn_core_ref(ctx, tss, f, l, pos0, qheads);
        }
        if self.fused_at(last, nl) {
            if qkv_row_split {
                if self.drafting_quest
                    || (self.fast_max_mid_chunks > 0
                        && pos0 >= fattn::sparse_start(self.fast_max_mid_chunks))
                {
                    for kvh in 0..nkv {
                        self.pack_q_local_kvh(tss, l, kvh, &qheads);
                    }
                } else {
                    let nch = ((last + 1).div_ceil(32) * 32).div_ceil(self.attn_fused_ch);
                    let items = nkv * nch;
                    let it0 = items * tid / nth;
                    let it1 = items * (tid + 1) / nth;
                    if it0 < it1 {
                        for kvh in (it0 / nch)..=((it1 - 1) / nch) {
                            self.pack_q_local_kvh(tss, l, kvh, &qheads);
                        }
                    }
                }
            }
            return self.attn_core_fused(
                ctx,
                tss,
                l,
                ai,
                pos0,
                qkv_row_split,
                tree,
                fused_out_rows,
            );
        }
        // [1] scores: rows (kvh, p) for p <= last, split evenly over the threads
        let rows = last + 1;
        let my = rows * nkv * tid / nth..rows * nkv * (tid + 1) / nth;
        const RB: usize = 64;
        for kvh in 0..nkv {
            let a = my.start.max(kvh * rows).min((kvh + 1) * rows) - kvh * rows;
            let b = my.end.max(kvh * rows).min((kvh + 1) * rows) - kvh * rows;
            if a >= b {
                continue;
            }
            if qkv_row_split {
                self.pack_q_local_kvh(tss, l, kvh, &qheads);
            }
            let c0 = self.acol(kvh * group, 0);
            let kbase = ai * kv_len + kvh * n_ctx * hd;
            let fused_k = self.kv.k8() && self.kv8_fused;
            if fused_k {
                let rb = kv8::row_bytes(hd);
                let aq8_base = if qkv_row_split {
                    tss[0].aq8_local.as_ptr()
                } else {
                    self.scratch.aq8.ptr_at(0) as *const u8
                };
                // fused int8: Q8_0 K rows x Q8_0 query columns (ggml vec_dot_q8_0_q8_0 per element)
                // SAFETY: cache rows < pos0 complete and read-only; aq8 complete (AttnQkv barrier
                // or local prologue); score columns of rows a..b are written only by this thread;
                // local rows are ours.
                unsafe {
                    if a < b.min(pos0) {
                        ffi::oxe_dot_q8_tile(
                            hd as i32,
                            self.kcache8.ptr_at(self.k8row(ai, kvh, a)),
                            rb as i64,
                            (b.min(pos0) - a) as i32,
                            aq8_base.add(c0 * rb),
                            rb as i64,
                            (nl * group) as i32,
                            self.scratch.akq.ptr_at(c0 * self.scratch.acs + a),
                            1,
                            self.scratch.acs as i64,
                        );
                    }
                    // this run's rows: the local Q8_0 copy (the bytes the cache row holds)
                    if let Some(tr) = tree {
                        for p in a.max(pos0)..b {
                            let k = p - pos0;
                            for ln in 0..nl {
                                if (tr.depth[ln] as usize) < k {
                                    continue;
                                }
                                let anc_ln = tr.anc[ln][k] as usize;
                                kv8::score_local(
                                    hd,
                                    tss[anc_ln].kq8[kvh * rb..].as_ptr(),
                                    aq8_base.add((c0 + ln * group) * rb),
                                    group,
                                    self.scratch
                                        .akq
                                        .ptr_at((c0 + ln * group) * self.scratch.acs + p),
                                    self.scratch.acs,
                                );
                            }
                        }
                    } else {
                        for p in a.max(pos0)..b {
                            let i = p - pos0;
                            kv8::score_local(
                                hd,
                                tss[i].kq8[kvh * rb..].as_ptr(),
                                aq8_base.add((c0 + i * group) * rb),
                                (nl - i) * group,
                                self.scratch
                                    .akq
                                    .ptr_at((c0 + i * group) * self.scratch.acs + p),
                                self.scratch.acs,
                            );
                        }
                    }
                }
                continue;
            }
            if self.kv.k8() && a < b.min(pos0) {
                // int8 cache rows (< pos0), first version: dequantised in chunks into this
                // thread's f16 scratch
                let ts0 = &mut tss[0];
                let aq16_c0 = if qkv_row_split {
                    unsafe { ts0.aq16_local.as_ptr().add(c0 * hd) }
                } else {
                    self.scratch.aq16.ptr_at(c0 * hd) as *const u16
                };
                // SAFETY: as below; the scratch is this thread's.
                unsafe {
                    kv8::scores_q8(
                        self.kcache8.ptr_at(self.k8row(ai, kvh, 0)),
                        hd,
                        a,
                        b.min(pos0),
                        aq16_c0,
                        hd,
                        nl * group,
                        self.scratch.akq.ptr_at(c0 * self.scratch.acs + a),
                        self.scratch.acs,
                        &mut ts0.kv8s,
                        !d.has_qk_norm,
                    );
                }
            }
            let dot_fn = if d.has_qk_norm {
                ffi::oxe_dot_f16_tile
            } else {
                ffi::oxe_dot_f16_tile_f32
            };
            let aq16_base = if qkv_row_split {
                tss[0].aq16_local.as_ptr()
            } else {
                self.scratch.aq16.ptr_at(0) as *const u16
            };
            // cache rows (< pos0): every lane attends to them
            let mut p = if self.kv.k8() { b.min(pos0).max(a) } else { a };
            while p < b.min(pos0) {
                let pe = (p + RB).min(b.min(pos0));
                // SAFETY: cache rows < pos0 complete and read-only; q16 complete (AttnQkv
                // barrier or local prologue); score columns of rows p..pe are written only by this thread.
                unsafe {
                    dot_fn(
                        hd as i32,
                        self.kcache.ptr_at(kbase + p * hd),
                        hd as i64,
                        (pe - p) as i32,
                        aq16_base.add(c0 * hd),
                        hd as i64,
                        (nl * group) as i32,
                        self.scratch.akq.ptr_at(c0 * self.scratch.acs + p),
                        1,
                        self.scratch.acs as i64,
                        std::ptr::null(),
                    );
                }
                p = pe;
            }
            // this run's rows: row pos0+i is seen by lanes i..nl (or dense ancestors in tree mode)
            if let Some(tr) = tree {
                for p in a.max(pos0)..b {
                    let k = p - pos0;
                    for ln in 0..nl {
                        if (tr.depth[ln] as usize) < k {
                            continue;
                        }
                        let anc_ln = tr.anc[ln][k] as usize;
                        // SAFETY: as above; the row is this thread's local copy.
                        unsafe {
                            dot_fn(
                                hd as i32,
                                tss[anc_ln].k16[kvh * hd..].as_ptr(),
                                hd as i64,
                                1,
                                aq16_base.add((c0 + ln * group) * hd),
                                hd as i64,
                                group as i32,
                                self.scratch
                                    .akq
                                    .ptr_at((c0 + ln * group) * self.scratch.acs + p),
                                1,
                                self.scratch.acs as i64,
                                std::ptr::null(),
                            );
                        }
                    }
                }
            } else {
                for p in a.max(pos0)..b {
                    let i = p - pos0;
                    // SAFETY: as above; the row is this thread's local copy.
                    unsafe {
                        dot_fn(
                            hd as i32,
                            tss[i].k16[kvh * hd..].as_ptr(),
                            hd as i64,
                            1,
                            aq16_base.add((c0 + i * group) * hd),
                            hd as i64,
                            ((nl - i) * group) as i32,
                            self.scratch
                                .akq
                                .ptr_at((c0 + i * group) * self.scratch.acs + p),
                            1,
                            self.scratch.acs as i64,
                            std::ptr::null(),
                        );
                    }
                }
            }
        }
        self.ibar(ctx);
        // [2] softmax rows (lane, head) -> f16 probabilities on [0, n32) (+0 beyond pos)
        let n32 = (last + 1).div_ceil(32) * 32;
        let nrow = nl * d.n_head;
        let ts0 = &mut tss[0];
        for r in nrow * tid / nth..nrow * (tid + 1) / nth {
            let (ln, h) = (r / d.n_head, r % d.n_head);
            let pos = match tree {
                Some(tr) => pos0 + tr.depth[ln] as usize,
                None => pos0 + ln,
            };
            let c = self.acol(h, ln);
            // SAFETY: scores of column c complete (barrier); probabilities of column c are
            // written only by this thread; wp / mask are this thread's scratch (>= n_ctx).
            let mut peaks = [-1; 3];
            let capture = self.pld && l + 1 == d.n_layer && ln == 0 && h == 0;
            // Merge scale/max and normalize/convert on long score rows.
            // Keep the same four-score exponent groups and ordered f64 sum.
            #[cfg(target_os = "linux")]
            if pos0 >= 16_384
                && !capture
                && self.att_stats.is_none()
                && d.arch == "minicpm5_moe"
                && sched::is_snapdragon()
            {
                // SAFETY: same completed column, worker scratch and exclusive
                // padded output as the reference path immediately below.
                unsafe {
                    ffi::oxe_m2_softmax_row_f16(
                        self.scratch.akq.ptr_at(c * self.scratch.acs),
                        pos as i32,
                        padded_n_kv(pos, n_ctx) as i32,
                        scale,
                        ts0.wp.as_mut_ptr(),
                        ts0.mask.as_mut_ptr(),
                        self.scratch.ap16.ptr_at(c * self.scratch.acs),
                        n32 as i32,
                    );
                }
                continue;
            }
            // SAFETY: peaks is null or a live three-element output for this call.
            unsafe {
                ffi::oxe_attn_softmax_row_f16_peaks(
                    self.scratch.akq.ptr_at(c * self.scratch.acs),
                    pos as i32,
                    padded_n_kv(pos, n_ctx) as i32,
                    scale,
                    ts0.wp.as_mut_ptr(),
                    ts0.mask.as_mut_ptr(),
                    self.scratch.ap16.ptr_at(c * self.scratch.acs),
                    n32 as i32,
                    if capture {
                        peaks.as_mut_ptr()
                    } else {
                        std::ptr::null_mut()
                    },
                );
            }
            if capture {
                *self.peaks.lock().unwrap() = Some((pos, peaks));
            }
            if let Some(st) = &self.att_stats {
                // SAFETY: column c's probabilities were just written by this thread.
                let pr = unsafe {
                    std::slice::from_raw_parts(
                        self.scratch.ap16.ptr_at(c * self.scratch.acs) as *const u16,
                        n32,
                    )
                };
                let (mut z, mut t) = (0u64, 0u64);
                let full = (pos + 1) / 32; // blocks entirely at positions <= pos
                for b in pr.chunks_exact(32).take(full) {
                    let m = b.iter().map(|&x| x & 0x7fff).max().unwrap_or(0);
                    z += (m == 0) as u64;
                    t += (m < 0x1400) as u64; // < 2^-10
                }
                st[0].fetch_add(full as u64, Relaxed);
                st[1].fetch_add(z, Relaxed);
                st[2].fetch_add(t, Relaxed);
            }
        }
        self.ibar(ctx);
        if tid == 0 {
            for ln in 0..nl {
                let depth = tree.map_or(ln, |tr| tr.depth[ln] as usize);
                self.scratch.decode_hwm_pos[ln].record_rows(pos0 + depth + 1, n32);
            }
        }
        // [3] outputs: V^T rows (kvh, dim) split evenly over the threads; all lanes and heads of
        //     the KV head per row; O = out * sigmoid(gate)
        if self.kv.v8() && self.kv8_fused {
            // fused int8 V: work items (KV head, 256-position chunk) split over the threads, so each
            // position's V row is read once per KV head; every item writes its partial [col][dim];
            // after a barrier each output is the f32 sum of its partials in chunk order (+0 first):
            // the same bits for any thread count, batching or replay.
            let ncol = nl * group;
            let nch = n32.div_ceil(kv8::PV_CHUNK);
            let all = n_ctx / kv8::PV_CHUNK;
            let cap = self.lanes * group * hd;
            let items = nkv * nch;
            for it in items * tid / nth..items * (tid + 1) / nth {
                let (kvh, ch) = (it / nch, it % nch);
                let (q0, q1) = (ch * kv8::PV_CHUNK, ((ch + 1) * kv8::PV_CHUNK).min(n32));
                let c0 = self.acol(kvh * group, 0);
                if let Some(tr) = tree.filter(|_| q1 > pos0) {
                    let rb = kv8::row_bytes(hd);
                    let clen = q1 - q0;
                    if ts0.tree_v8.len() < clen * rb {
                        ts0.tree_v8.resize(clen * rb, 0);
                    }
                    let n_cached = q1.min(pos0).saturating_sub(q0);
                    for ln in 0..nl {
                        let col0 = ln * group;
                        let dst = self
                            .scratch
                            .vpart
                            .ptr_at((kvh * all + ch) * cap + col0 * hd);
                        unsafe {
                            if tr.linear[ln] {
                                kv8::pv_chunk(
                                    self.kv8_pv,
                                    self.vcache8.ptr_at(self.v8row(ai, kvh, 0)),
                                    hd,
                                    q0,
                                    q1,
                                    self.scratch.ap16.ptr_at((c0 + col0) * self.scratch.acs),
                                    self.scratch.acs,
                                    group,
                                    dst,
                                    &mut ts0.kv8s,
                                );
                            } else {
                                if n_cached > 0 {
                                    let s0 = self.v8row(ai, kvh, q0);
                                    ts0.tree_v8[..n_cached * rb]
                                        .copy_from_slice(self.vcache8.at(s0..s0 + n_cached * rb));
                                }
                                let d_ln = tr.depth[ln] as usize;
                                let loc_end = q1.min(pos0 + d_ln + 1);
                                for p in q0.max(pos0)..loc_end {
                                    let k = p - pos0;
                                    let anc_ln = tr.anc[ln][k] as usize;
                                    let s = self.v8row(ai, kvh, pos0 + anc_ln);
                                    let off = (p - q0) * rb;
                                    ts0.tree_v8[off..off + rb]
                                        .copy_from_slice(self.vcache8.at(s..s + rb));
                                }
                                let z0 = loc_end.saturating_sub(q0);
                                if z0 < clen {
                                    ts0.tree_v8[z0 * rb..clen * rb].fill(0);
                                }
                                kv8::pv_chunk(
                                    self.kv8_pv,
                                    ts0.tree_v8.as_ptr(),
                                    hd,
                                    0,
                                    clen,
                                    self.scratch
                                        .ap16
                                        .ptr_at((c0 + col0) * self.scratch.acs + q0),
                                    self.scratch.acs,
                                    group,
                                    dst,
                                    &mut ts0.kv8s,
                                );
                            }
                        }
                    }
                    continue;
                }
                // SAFETY: V rows < pos0 complete since earlier runs, rows of this run quantised before
                // barrier [1], rows beyond pos finite with +0 probabilities; probabilities complete
                // (barrier); partial slot (kvh, ch) is written only by this item.
                unsafe {
                    kv8::pv_chunk(
                        self.kv8_pv,
                        self.vcache8.ptr_at(self.v8row(ai, kvh, 0)),
                        hd,
                        q0,
                        q1,
                        self.scratch.ap16.ptr_at(c0 * self.scratch.acs),
                        self.scratch.acs,
                        ncol,
                        self.scratch.vpart.ptr_at((kvh * all + ch) * cap),
                        &mut ts0.kv8s,
                    );
                }
            }
            self.ibar(ctx);
            if tid == 0 {
                // Partial output columns restart at zero for each sequence.
                for lane in &self.scratch.decode_hwm_pos[..nl] {
                    lane.record_chunks(nch);
                }
            }
            if let Some(out_rows) = fused_out_rows {
                debug_assert_eq!(nl, 1);
                let ts0 = &mut tss[0];
                for kvh in 0..nkv {
                    let c0 = self.acol(kvh * group, 0);
                    for g in 0..group {
                        let h = kvh * group + g;
                        let dst = &mut ts0.o_local[h * hd..(h + 1) * hd];
                        for dd in 0..hd {
                            let mut acc = 0f32;
                            for ch in 0..nch {
                                // SAFETY: partials complete (barrier), read-only.
                                acc += unsafe {
                                    *self
                                        .scratch
                                        .vpart
                                        .ptr_at((kvh * all + ch) * cap + g * hd + dd)
                                };
                            }
                            // SAFETY: gate complete; o_local is thread-private.
                            dst[dd] =
                                acc * unsafe { *self.scratch.agate.ptr_at((c0 + g) * hd + dd) };
                        }
                    }
                }
                self.mixer_out_1lane_from_local(ts0, l, out_rows, false);
                return;
            }
            for r in nkv * hd * tid / nth..nkv * hd * (tid + 1) / nth {
                let (kvh, dd) = (r / hd, r % hd);
                let c0 = self.acol(kvh * group, 0);
                for col in 0..ncol {
                    let mut acc = 0f32;
                    for ch in 0..nch {
                        // SAFETY: partials complete (barrier), read-only.
                        acc += unsafe {
                            *self
                                .scratch
                                .vpart
                                .ptr_at((kvh * all + ch) * cap + col * hd + dd)
                        };
                    }
                    let (ln, h) = (col / group, kvh * group + col % group);
                    // SAFETY: gate complete; O element (lane ln, head h, dim dd) owned by this thread.
                    unsafe {
                        *self.scratch.o.ptr_at(ln, h * hd + dd) =
                            acc * *self.scratch.agate.ptr_at((c0 + col) * hd + dd)
                    };
                }
            }
            return;
        }
        let mut nf = [0i32; MAX_LANES * 16];
        for (c, v) in nf.iter_mut().enumerate().take(nl * group) {
            let pos = match tree {
                Some(tr) => pos0 + tr.depth[c / group] as usize,
                None => pos0 + c / group,
            };
            *v = padded_n_kv(pos, n_ctx) as i32;
        }
        // Short F16 decode only. Repeat the same tiled PV reduction locally
        // so each worker can immediately pack O without another barrier.
        let my = if fused_out_rows.is_some() {
            0..nkv * hd
        } else {
            nkv * hd * tid / nth..nkv * hd * (tid + 1) / nth
        };
        let ncol = nl * group;
        const DB: usize = 32;
        for kvh in 0..nkv {
            let a = my.start.max(kvh * hd).min((kvh + 1) * hd) - kvh * hd;
            let b = my.end.max(kvh * hd).min((kvh + 1) * hd) - kvh * hd;
            let c0 = self.acol(kvh * group, 0);
            if self.kv.packed_v() {
                // int8 V rows: per Q8_0 block of dims (at most 32 of them), positions [0, n32)
                let rb = self.kv.packed_v_bytes(hd);
                let mut r = a;
                while r < b {
                    let re = b.min((r / kv8::QK + 1) * kv8::QK);
                    if let Some(tr) = tree {
                        // Zero-copy split at `V_POS` boundary: shared prefix [0, p_blk) read ONCE
                        // across all `ncol = nl * group` columns directly from live `vcache8`, then
                        // tiny tail [p_blk, n32) (<= V_POS + 32 rows) accumulated in exact V_POS order.
                        let p_blk = (pos0 / kv8::V_POS) * kv8::V_POS;
                        let tail_n = n32 - p_blk;
                        if ts0.tree_v8.len() < tail_n * rb {
                            ts0.tree_v8.resize(tail_n * rb, 0);
                        }
                        unsafe {
                            kv8::outputs_packed(
                                self.kv,
                                self.vcache8.ptr_at(self.v8row(ai, kvh, 0)),
                                hd,
                                r,
                                re,
                                p_blk,
                                self.scratch.ap16.ptr_at(c0 * self.scratch.acs),
                                self.scratch.acs,
                                ncol,
                                ts0.kv8acc.as_mut_ptr(),
                                &mut ts0.kv8s,
                            );
                        }
                        let pref_rem = pos0 - p_blk;
                        for ln in 0..nl {
                            let col0 = ln * group;
                            let vptr = if tr.linear[ln] {
                                self.vcache8.ptr_at(self.v8row(ai, kvh, p_blk)) as *const u8
                            } else {
                                let d_ln = tr.depth[ln] as usize;
                                unsafe {
                                    if pref_rem > 0 {
                                        let s0 = self.v8row(ai, kvh, p_blk);
                                        ts0.tree_v8[..pref_rem * rb].copy_from_slice(
                                            self.vcache8.at(s0..s0 + pref_rem * rb),
                                        );
                                    }
                                    for k in 0..=d_ln {
                                        let anc_ln = tr.anc[ln][k] as usize;
                                        let s = self.v8row(ai, kvh, pos0 + anc_ln);
                                        let off = (pref_rem + k) * rb;
                                        ts0.tree_v8[off..off + rb]
                                            .copy_from_slice(self.vcache8.at(s..s + rb));
                                    }
                                    let z0 = (pref_rem + d_ln + 1).min(tail_n);
                                    if z0 < tail_n {
                                        ts0.tree_v8[z0 * rb..tail_n * rb].fill(0);
                                    }
                                }
                                ts0.tree_v8.as_ptr()
                            };
                            unsafe {
                                kv8::outputs_packed_strided(
                                    self.kv,
                                    vptr,
                                    hd,
                                    r,
                                    re,
                                    tail_n,
                                    self.scratch
                                        .ap16
                                        .ptr_at((c0 + col0) * self.scratch.acs + p_blk),
                                    self.scratch.acs,
                                    group,
                                    ts0.kv8acc.as_mut_ptr().add(col0),
                                    ncol,
                                    &mut ts0.kv8s,
                                    false,
                                );
                            }
                        }
                        for col in 0..ncol {
                            let (ln, g) = (col / group, col % group);
                            let h = kvh * group + g;
                            let gc = c0 + col;
                            for dd in r..re {
                                unsafe {
                                    *self.scratch.o.ptr_at(ln, h * hd + dd) = ts0.kv8acc
                                        [(dd - r) * ncol + col]
                                        * *self.scratch.agate.ptr_at(gc * hd + dd)
                                };
                            }
                        }
                        r = re;
                        continue;
                    }
                    // SAFETY: V rows < pos0 complete since earlier runs, rows of this run quantised
                    // before barrier [1], rows beyond hold finite values (zero or quantised) with +0
                    // probabilities; the accumulators and scratch are this thread's.
                    unsafe {
                        kv8::outputs_packed(
                            self.kv,
                            self.vcache8.ptr_at(self.v8row(ai, kvh, 0)),
                            hd,
                            r,
                            re,
                            n32,
                            self.scratch.ap16.ptr_at(c0 * self.scratch.acs),
                            self.scratch.acs,
                            ncol,
                            ts0.kv8acc.as_mut_ptr(),
                            &mut ts0.kv8s,
                        );
                    }
                    for col in 0..ncol {
                        let (ln, g) = (col / group, col % group);
                        let h = kvh * group + g;
                        let gc = c0 + col;
                        for dd in r..re {
                            // SAFETY: as in the f16 path below.
                            unsafe {
                                *self.scratch.o.ptr_at(ln, h * hd + dd) = ts0.kv8acc
                                    [(dd - r) * ncol + col]
                                    * *self.scratch.agate.ptr_at(gc * hd + dd)
                            };
                        }
                    }
                    r = re;
                }
                continue;
            }
            let vbase = self.vrow(ai, kvh * hd);
            // DEC-PB: the position-blocked kernel (bit-identical; it takes at most 64 columns)
            let pb = match self.attn_out {
                AttnOut::Pb(n) if ncol <= 64 => n,
                _ => 0,
            };
            if pb > 0 && ts0.pbst.len() < DB * ncol * 4 {
                ts0.pbst.resize(DB * ncol * 4, A16::default());
            }
            let mut r = a;
            while r < b {
                let re = (r + DB).min(b);
                if let Some(tr) = tree {
                    // Zero-copy batched prefix [0..p_blk) + tiny <=64-elem L1 stack tail per lane
                    // (eliminates O(nl * pos0 * hd) V-cache memcpy and reads V[0..p_blk) ONCE
                    // across all `ncol = nl * group` columns; 100% bit-identical to sequential decode).
                    const TDB: usize = 16;
                    const MAX_TAIL: usize = (31 + MAX_LANES).div_ceil(32) * 32;
                    let re = (r + TDB).min(b);
                    let nr = re - r;
                    let p_blk = pos0 & !31;
                    let pb_tree = match self.attn_out {
                        AttnOut::Pb(n) => n as i32,
                        _ => 0,
                    };
                    if ts0.pbst.len() < nr * ncol * 4 {
                        ts0.pbst.resize(nr * ncol * 4, A16::default());
                    }
                    if ts0.tmp.len() < nr * group {
                        ts0.tmp.resize(nr * group, 0.0);
                    }
                    let mut tail_v = [0u16; TDB * MAX_TAIL];
                    unsafe {
                        ffi::oxe_dot_f16_tile_init_acc(
                            p_blk as i32,
                            self.vcache.ptr_at(vbase + r * self.v_stride),
                            self.v_stride as i64,
                            nr as i32,
                            self.scratch.ap16.ptr_at(c0 * self.scratch.acs),
                            self.scratch.acs as i64,
                            ncol as i32,
                            pb_tree,
                            ts0.pbst.as_mut_ptr() as *mut u8,
                        );
                    }
                    let out = &mut ts0.tmp[..nr * group];
                    let pref_rem = pos0 - p_blk;
                    for ln in 0..nl {
                        let col0 = ln * group;
                        let d_ln = tr.depth[ln] as usize;
                        let pos_ln = pos0 + d_ln;
                        let len_ln = (pos_ln + 1).div_ceil(32) * 32;
                        let tail_n = len_ln - p_blk;
                        debug_assert!(tail_n <= MAX_TAIL);
                        let n_full = padded_n_kv(pos_ln, n_ctx);
                        let n_full_rem = n_full - p_blk;
                        let (vptr, vstr, tail_zero_x) = if tr.linear[ln] {
                            (
                                self.vcache.ptr_at(vbase + r * self.v_stride + p_blk) as *const u16,
                                self.v_stride,
                                0i32,
                            )
                        } else {
                            for dd in 0..nr {
                                let dst = &mut tail_v[dd * tail_n..(dd + 1) * tail_n];
                                let vsrc = vbase + (r + dd) * self.v_stride;
                                unsafe {
                                    if pref_rem > 0 {
                                        dst[..pref_rem].copy_from_slice(
                                            self.vcache.at(vsrc + p_blk..vsrc + pos0),
                                        );
                                    }
                                    for k in 0..=d_ln {
                                        let anc_ln = tr.anc[ln][k] as usize;
                                        dst[pref_rem + k] =
                                            *self.vcache.ptr_at(vsrc + pos0 + anc_ln);
                                    }
                                }
                                dst[pref_rem + d_ln + 1..tail_n].fill(0);
                            }
                            (tail_v.as_ptr(), tail_n, 1i32)
                        };
                        unsafe {
                            ffi::oxe_dot_f16_tile_finish_acc(
                                tail_n as i32,
                                vptr,
                                vstr as i64,
                                nr as i32,
                                self.scratch
                                    .ap16
                                    .ptr_at((c0 + col0) * self.scratch.acs + p_blk),
                                self.scratch.acs as i64,
                                group as i32,
                                ts0.pbst.as_mut_ptr().add(col0 * 4) as *mut u8,
                                (ncol * 4) as i32,
                                n_full_rem as i32,
                                tail_zero_x,
                                out.as_mut_ptr(),
                                group as i64,
                                1,
                            );
                        }
                        for g in 0..group {
                            let h = kvh * group + g;
                            let gc = c0 + col0 + g;
                            for dd in r..re {
                                unsafe {
                                    *self.scratch.o.ptr_at(ln, h * hd + dd) = out
                                        [(dd - r) * group + g]
                                        * *self.scratch.agate.ptr_at(gc * hd + dd)
                                };
                            }
                        }
                    }
                    r = re;
                    continue;
                }
                if ts0.tmp.len() < DB * ncol {
                    ts0.tmp.resize(DB * ncol, 0.0);
                }
                let out = &mut ts0.tmp[..DB * ncol];
                // SAFETY: V^T rows < pos0 complete since earlier runs, rows of this run written
                // before the AttnQkv barrier, rows beyond read only for the tail rule (finite);
                // probabilities complete (barrier). pb: the scratch holds (re - r) * ncol * 4
                // 16-byte aligned vectors and is this thread's.
                unsafe {
                    if pb > 0 {
                        ffi::oxe_dot_f16_tile_pb(
                            n32 as i32,
                            self.vcache.ptr_at(vbase + r * self.v_stride),
                            self.v_stride as i64,
                            (re - r) as i32,
                            self.scratch.ap16.ptr_at(c0 * self.scratch.acs),
                            self.scratch.acs as i64,
                            ncol as i32,
                            out.as_mut_ptr(),
                            ncol as i64,
                            1,
                            nf.as_ptr(),
                            pb as i32,
                            ts0.pbst.as_mut_ptr() as *mut u8,
                        );
                    } else {
                        ffi::oxe_dot_f16_tile(
                            n32 as i32,
                            self.vcache.ptr_at(vbase + r * self.v_stride),
                            self.v_stride as i64,
                            (re - r) as i32,
                            self.scratch.ap16.ptr_at(c0 * self.scratch.acs),
                            self.scratch.acs as i64,
                            ncol as i32,
                            out.as_mut_ptr(),
                            ncol as i64,
                            1,
                            nf.as_ptr(),
                        );
                    }
                }
                for col in 0..ncol {
                    let (ln, g) = (col / group, col % group);
                    let h = kvh * group + g;
                    let gc = c0 + col;
                    if fused_out_rows.is_some() {
                        for dd in r..re {
                            let v = out[(dd - r) * ncol + col];
                            ts0.o_local[h * hd + dd] = if qkv_row_split {
                                v // gated while packing for the output projection
                            } else {
                                // SAFETY: shared gate complete before PV.
                                v * unsafe { *self.scratch.agate.ptr_at(gc * hd + dd) }
                            };
                        }
                        continue;
                    }
                    for dd in r..re {
                        // SAFETY: gate complete (AttnQkv barrier); O element (lane ln, head h,
                        // dim dd) is written only by the owner of V^T row (kvh, dd).
                        unsafe {
                            *self.scratch.o.ptr_at(ln, h * hd + dd) = out[(dd - r) * ncol + col]
                                * *self.scratch.agate.ptr_at(gc * hd + dd)
                        };
                    }
                }
                r = re;
            }
        }
        if let Some(rows) = fused_out_rows {
            self.mixer_out_1lane_from_local(ts0, l, rows, qkv_row_split);
        }
    }

    /// O-70 / P1c: fused single-pass attention ([`fattn::Fa`] for f16 KV, [`fattn::FaQ8`] for
    /// Q8_0 KV) after the tiled prologue (this run's K rows normalised, roped and kept locally per
    /// lane; the designated writers stored K and V). One barrier inside the phase (the phase's own
    /// barrier ends it).
    #[allow(clippy::too_many_arguments)]
    fn attn_core_fused(
        &self,
        ctx: &mut Ctx,
        tss: &mut [ThreadState],
        l: usize,
        ai: usize,
        pos0: usize,
        qkv_row_split: bool,
        tree: Option<&fattn::TreeSpec>,
        fused_out_rows: Option<Range<usize>>,
    ) {
        let d = &self.plan.desc;
        let hd = d.head_dim;
        let nkv = d.n_head_kv;
        let group = d.n_head / nkv;
        let nl = tss.len();
        let (tid, nth) = (ctx.tid, ctx.nthreads);
        if self.kv == KvType::KV8 {
            let mut k_local = [std::ptr::null::<u8>(); MAX_LANES];
            let mut vraw = [std::ptr::null::<f32>(); MAX_LANES];
            for (i, ts) in tss.iter().enumerate() {
                k_local[i] = ts.kq8.as_ptr();
                vraw[i] = self.scratch.vraw.ptr_at(i, 0);
            }
            let ts0 = &mut tss[0];
            let q8_ptr = if qkv_row_split {
                ts0.aq8_local.as_ptr()
            } else {
                self.scratch.aq8.ptr_at(0) as *const u8
            };
            let fa = fattn::FaQ8 {
                hd,
                nkv,
                group,
                nl,
                pos0,
                ch: self.attn_fused_ch,
                scale: 1.0 / (hd as f32).sqrt(),
                k: self.kcache8.ptr_at(self.k8row(ai, 0, 0)),
                n_ctx: self.n_ctx,
                k_local,
                v: self.vcache8.ptr_at(self.v8row(ai, 0, 0)),
                vraw,
                q8: q8_ptr,
                gate: self.scratch.agate.ptr_at(0),
                cpk: self.lanes * group,
                part: self.scratch.fpart.ptr_at(0),
                ml: self.scratch.fml.ptr_at(0),
                out: self.scratch.o.ptr_at(0, 0),
                out_ls: self.scratch.o.stride,
                fast_max_mid_chunks: self.fast_max_mid_chunks,
            };
            // SAFETY: cached K/V rows < pos0 complete and read-only; local K rows and vraw complete
            // and read-only; aq8 complete (AttnQkv barrier or local prologue); partial slots
            // disjoint per thread; after the single internal barrier every partial and agate are complete.
            let duo_layer = if self.fast_max_mid_chunks > 0 {
                self.duo_mask.as_ref().map(|m| m.layer_mask(ai))
            } else {
                None
            };
            if self.fast_max_mid_chunks > 0 && pos0 >= fattn::sparse_start(self.fast_max_mid_chunks)
            {
                let q_guard = self.quest_index.read().expect("quest_index read");
                let quest_fresh = self.quest_synced_pos.load(Acquire) >= pos0
                    && self.quest_dirty_from.load(Acquire) >= pos0;
                let quest_layer = quest_fresh
                    .then(|| q_guard.as_ref().map(|q| q.layer(ai)))
                    .flatten();
                unsafe {
                    fa.chunks_stats_tree_long_ctx(
                        tid,
                        nth,
                        &mut ts0.fa,
                        self.att_stats.as_ref(),
                        tree,
                        fa.effective_pv_mode(),
                        quest_layer,
                        duo_layer,
                    );
                }
            } else {
                unsafe {
                    fa.chunks_stats_tree(tid, nth, &mut ts0.fa, self.att_stats.as_ref(), tree);
                }
            }
            self.ibar(ctx);
            if let Some(out_rows) = fused_out_rows {
                unsafe {
                    fa.merge_all_1lane_long_ctx(&mut ts0.fa, &mut ts0.o_local, duo_layer);
                }
                self.mixer_out_1lane_from_local(ts0, l, out_rows, false);
            } else {
                unsafe {
                    fa.merge_tree_long_ctx(tid, nth, &mut ts0.fa, tree, duo_layer);
                }
            }
            return;
        }
        let mut k_local = [std::ptr::null::<u16>(); MAX_LANES];
        for (i, ts) in tss.iter().enumerate() {
            k_local[i] = ts.k16.as_ptr();
        }
        let ts0 = &mut tss[0];
        let q16_ptr = if qkv_row_split {
            ts0.aq16_local.as_ptr()
        } else {
            self.scratch.aq16.ptr_at(0) as *const u16
        };
        let fa = fattn::Fa {
            hd,
            nkv,
            group,
            nl,
            pos0,
            ch: if self.drafting_quest {
                long_ctx::DRAFT_CHUNK
            } else {
                self.attn_fused_ch
            },
            scale: 1.0 / (hd as f32).sqrt(),
            k: self.kcache.ptr_at(ai * nkv * self.n_ctx * hd),
            n_ctx: self.n_ctx,
            k_local,
            vt: self.vcache.ptr_at(self.vrow(ai, 0)),
            v_stride: self.v_stride,
            q16: q16_ptr,
            gate: self.scratch.agate.ptr_at(0),
            cpk: self.lanes * group,
            part: self.scratch.fpart.ptr_at(0),
            ml: self.scratch.fml.ptr_at(0),
            out: self.scratch.o.ptr_at(0, 0),
            out_ls: self.scratch.o.stride,
            fast_max_mid_chunks: if self.drafting_quest {
                // Fa reserves four fixed slots in its sparse merge stride.
                long_ctx::DRAFT_PAGES - 4
            } else {
                self.fast_max_mid_chunks
            },
        };
        // SAFETY: cache rows < pos0 complete and read-only; the local K rows are this thread's
        // (k16 is not written in this phase); V^T rows of this run written before the AttnQkv
        // barrier, rows beyond finite; q16 / gates complete (AttnQkv barrier); partial slots of an
        // item are written only by its thread; after the barrier each O element of (kvh, dim) rows
        // is written only by the owner of the row.
        let index = self
            .drafting_quest
            .then(|| self.quest_index.read().expect("quest_index read"));
        unsafe {
            fa.chunks_with_quest(
                tid,
                nth,
                &mut ts0.fa,
                self.att_stats.as_ref(),
                !d.has_qk_norm,
                tree,
                index.as_ref().map(|g| g.as_ref().unwrap().layer(ai)),
            );
        }
        self.ibar(ctx);
        if let Some(out_rows) = fused_out_rows {
            // SAFETY: as above; every partial complete (barrier).
            unsafe {
                let raw = qkv_row_split.then(|| {
                    std::slice::from_raw_parts(self.scratch.graw.ptr_at(0, 0), d.n_head * hd)
                });
                fa.merge_all_1lane(&mut ts0.fa, &mut ts0.o_local, raw, &mut ts0.gsig);
            }
            self.mixer_out_1lane_from_local(ts0, l, out_rows, false);
        } else {
            // SAFETY: as above; every partial complete (barrier).
            unsafe {
                fa.merge_tree(tid, nth, &mut ts0.fa, tree);
            }
        }
    }

    /// Tests: scale this thread's query heads' fused outputs by (1 + fused_degrade).
    #[cfg(test)]
    fn degrade_fused(&self, ctx: &mut Ctx, nl: usize, qheads: Range<usize>) {
        let hd = self.plan.desc.head_dim;
        self.ibar(ctx); // every fused output row written (the merge owners differ from qheads)
        for ln in 0..nl {
            for h in qheads.clone() {
                // SAFETY: O rows of our query heads; nobody else touches them until the next barrier.
                let o = unsafe { self.scratch.o.at(ln, h * hd..(h + 1) * hd) };
                for x in o.iter_mut() {
                    *x *= 1.0 + self.fused_degrade;
                }
            }
        }
        self.ibar(ctx);
    }

    /// Bench / tests ([`Engine::set_attn_check`]): this thread's query heads, the gated output
    /// the kernel wrote vs the f32-attention reference over the same roped f32 query and the
    /// stored K / V; adds the squared error and the squared reference to the check.
    #[cfg(any(test, feature = "f32-reference"))]
    fn attn_check_ref(
        &self,
        ctx: &mut Ctx,
        tss: &mut [ThreadState],
        l: usize,
        pos0: usize,
        qheads: Range<usize>,
    ) {
        let d = &self.plan.desc;
        let hd = d.head_dim;
        let group = d.n_head / d.n_head_kv;
        let ai = self.att_index[l];
        let scale = 1.0 / (hd as f32).sqrt();
        self.ibar(ctx); // every output row and this run's K / V rows complete
        let (mut e2, mut r2) = (0f64, 0f64);
        let mut out = vec![0f32; hd];
        let mut gate = vec![0f32; hd];
        for (ln, ts) in tss.iter().enumerate() {
            let pos = pos0 + ln;
            let mut kv: Option<(usize, Vec<f32>, Vec<f32>)> = None;
            for h in qheads.clone() {
                if kv.as_ref().is_none_or(|c| c.0 != h / group) {
                    let (k, v) = self.kv_head_f32(ai, h / group, pos + 1);
                    kv = Some((h / group, k, v));
                }
                let (_, k, v) = kv.as_ref().unwrap();
                crate::fused_ref::ref_attn_f64(
                    &ts.q[h * hd..(h + 1) * hd],
                    k,
                    v,
                    pos + 1,
                    hd,
                    scale,
                    &mut out,
                );
                // SAFETY: complete after the barrier; read only.
                let o = unsafe { self.scratch.o.at(ln, h * hd..(h + 1) * hd) };
                if d.has_attn_gate {
                    self.attention_sigmoid(self.attn_gate_slice(&ts.qg, h), &mut gate);
                    for j in 0..hd {
                        let r = (out[j] * gate[j]) as f64;
                        e2 += (o[j] as f64 - r).powi(2);
                        r2 += r * r;
                    }
                } else {
                    for j in 0..hd {
                        let r = out[j] as f64;
                        e2 += (o[j] as f64 - r).powi(2);
                        r2 += r * r;
                    }
                }
            }
        }
        if let Some(m) = &self.attn_check {
            let mut g = m.lock().unwrap();
            g.0 += e2;
            g.1 += r2;
        }
    }

    /// Test hook ([`Engine::set_attn_ref`]): every query head of this thread through the f32
    /// reference `f` over the stored K / V (dequantised), with the tiled path's barrier count.
    #[cfg(any(test, feature = "f32-reference"))]
    fn attn_core_ref(
        &self,
        ctx: &mut Ctx,
        tss: &mut [ThreadState],
        f: AttnRef,
        l: usize,
        pos0: usize,
        qheads: Range<usize>,
    ) {
        let d = &self.plan.desc;
        let hd = d.head_dim;
        let group = d.n_head / d.n_head_kv;
        let ai = self.att_index[l];
        let scale = 1.0 / (hd as f32).sqrt();
        self.ibar(ctx); // this run's K / V rows complete
        for (ln, ts) in tss.iter_mut().enumerate() {
            let pos = pos0 + ln;
            // the heads of one KV group share K / V: convert them once per (lane, KV head)
            let mut kv: Option<(usize, Vec<f32>, Vec<f32>)> = None;
            for h in qheads.clone() {
                if kv.as_ref().is_none_or(|c| c.0 != h / group) {
                    let (k, v) = self.kv_head_f32(ai, h / group, pos + 1);
                    kv = Some((h / group, k, v));
                }
                let (_, k, v) = kv.as_ref().unwrap();
                let mut q = ts.q[h * hd..(h + 1) * hd].to_vec();
                if self.kv.k8() && self.kv8_fused {
                    // the fused scores use the query as Q8_0: the reference sees the same values
                    let mut qq = vec![0u8; kv8::row_bytes(hd)];
                    kv8::quant_row(&q.clone(), &mut qq);
                    kv8::deq_f32(&qq, hd, &mut q);
                }
                f(&q, k, v, pos + 1, hd, scale, &mut ts.aout);
                // SAFETY: O rows of our query heads.
                let o = unsafe { self.scratch.o.at(ln, h * hd..(h + 1) * hd) };
                if d.has_attn_gate {
                    self.attention_sigmoid(self.attn_gate_slice(&ts.qg, h), &mut ts.gsig);
                    for j in 0..hd {
                        o[j] = ts.aout[j] * ts.gsig[j];
                    }
                } else {
                    o.copy_from_slice(&ts.aout[..hd]);
                }
            }
        }
        self.ibar(ctx);
        if self.kv.v8() && self.kv8_fused {
            self.ibar(ctx); // the fused V reduction's barrier (same count as the kernel path)
        }
    }

    /// One query head over `kcache`/`vcache` (positions < pos from cache, `pos` from `k_last`).
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn attn_head_kv(
        &self,
        ts: &mut ThreadState,
        l: usize,
        h: usize,
        kvh: usize,
        ai: usize,
        kv_len: usize,
        pos: usize,
        n_kv: usize,
        scale: f32,
        ln: usize,
        k_last: *const u16,
        kcache: Raw<u16>,
        vcache: Raw<u16>,
    ) {
        let d = &self.plan.desc;
        let hd = d.head_dim;
        let l_trace = self.trace.is_some();
        let kbase = ai * kv_len + kvh * self.n_ctx * hd;
        let vbase = self.vrow(ai, kvh * hd);
        // SAFETY: cache rows < pos are complete and read-only; row pos of K is k_last, row pos
        // of V^T was written by the V owners before the AttnQkv barrier; all scratch buffers
        // hold n_ctx >= n_kv entries.
        let head_fn = if d.has_qk_norm {
            ffi::oxe_attn_head_f16_peaks
        } else {
            ffi::oxe_attn_head_f16_f32_peaks
        };
        if ts.kq.len() < self.n_ctx {
            ts.kq.resize(self.n_ctx, 0.0);
            ts.mask.resize(self.n_ctx, 0.0);
            ts.wp.resize(self.n_ctx, 0.0);
            ts.p16.resize(self.n_ctx, 0);
        }
        let mut peaks = [-1; 3];
        let capture = self.pld && l + 1 == d.n_layer && ln == 0 && h == 0;
        // SAFETY: peaks is null or a live three-element output for this call.
        unsafe {
            head_fn(
                ts.q[h * hd..].as_ptr(),
                kcache.ptr_at(kbase),
                hd as i64,
                k_last,
                vcache.ptr_at(vbase),
                self.v_stride as i64,
                n_kv as i32,
                pos as i32,
                hd as i32,
                scale,
                ts.q16.as_mut_ptr(),
                ts.kq.as_mut_ptr(),
                ts.mask.as_mut_ptr(),
                ts.wp.as_mut_ptr(),
                ts.p16.as_mut_ptr(),
                ts.aout.as_mut_ptr(),
                d.window(l).min(i32::MAX as usize) as i32,
                d.transformer.as_ref().map_or(0., |t| t.attention_cap),
                if capture {
                    peaks.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
            );
        }
        if capture {
            *self.peaks.lock().unwrap() = Some((pos, peaks));
        }
        // SAFETY: O rows of our query heads.
        let o = unsafe { self.scratch.o.at(ln, h * hd..(h + 1) * hd) };
        if d.has_attn_gate {
            self.attention_sigmoid(self.attn_gate_slice(&ts.qg, h), &mut ts.gsig);
            for j in 0..hd {
                o[j] = ts.aout[j] * ts.gsig[j];
            }
        } else {
            o.copy_from_slice(&ts.aout[..hd]);
        }
        if l_trace {
            self.tr(
                "kq_soft_max",
                Some(l),
                n_kv * d.n_head,
                h * n_kv,
                &ts.kq[..n_kv],
            );
            self.tr(
                "attn_pregate",
                Some(l),
                d.n_head * hd,
                h * hd,
                &ts.aout.clone(),
            );
            self.tr(
                "gate_sigmoid",
                Some(l),
                d.n_head * hd,
                h * hd,
                &ts.gsig.clone(),
            );
            self.tr("attn_gated", Some(l), d.n_head * hd, h * hd, o);
        }
    }

    /// One query head over the cache (positions < pos from the cache, `pos` from `k_last`).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn attn_head(
        &self,
        ts: &mut ThreadState,
        l: usize,
        h: usize,
        kvh: usize,
        ai: usize,
        kv_len: usize,
        pos: usize,
        n_kv: usize,
        scale: f32,
        ln: usize,
        k_last: *const u16,
    ) {
        self.attn_head_kv(
            ts,
            l,
            h,
            kvh,
            ai,
            kv_len,
            pos,
            n_kv,
            scale,
            ln,
            k_last,
            self.kcache,
            self.vcache,
        );
    }

    // ---------------------------------------------------------------- MoE

    // Preserve the balanced 8-row schedule when workers share a block.
    // Whole blocks can publish Q8_K at the router barrier directly.
    fn shared_packed(&self, l: usize, nt: usize) -> bool {
        let d = &self.plan.desc;
        d.ff_shexp.is_multiple_of(QK_K)
            && (d.ff_shexp / QK_K).is_multiple_of(nt)
            && kernels_sys::fused::enabled()
            && self.only_q8k(self.w(self.layer(l).moe().down_shexp))
    }

    // The router barrier publishes these complete shared-expert blocks.
    fn try_shared_expert(
        &self,
        tss: &mut [ThreadState],
        wg: &WeightRef,
        wu: &WeightRef,
        rows: Range<usize>,
        lane_start: usize,
    ) -> bool {
        let row = rows.start;
        let run = match rows.len() {
            256 => kernels_sys::wave10::expert::<256>,
            512 => kernels_sys::wave10::expert::<512>,
            _ => return false,
        };
        let m = tss.len();
        if !(2..=16).contains(&m)
            || self.ws.sidecar.is_some()
            || self.exact_delta
            || self.dec_vl & VL_MV == 0
            || !self.only_q8k(wg)
            || !self.only_q8k(wu)
            || wg.layout != crate::weights::Layout::Packed(wg.qtype())
            || wu.layout != wg.layout
            || wg.k != 2048
            || wu.k != 2048
            || self.plan.desc.n_embd != 2048
            || !row.is_multiple_of(256)
            || rows.end > wg.rows.min(wu.rows)
        {
            return false;
        }
        let mut acts = [std::ptr::null(); 16];
        let mut g = [std::ptr::null_mut(); 16];
        let mut u = g;
        let mut dst = [std::ptr::null_mut(); 16];
        for (i, ts) in tss.iter_mut().enumerate() {
            acts[i] = ts.acts.get(wg.qtype(), &ts.xn);
            g[i] = ts.g[..256].as_mut_ptr();
            u[i] = ts.u[..256].as_mut_ptr();
            dst[i] = self
                .scratch
                .hsh_q
                .ptr_at(lane_start + i, ActType::Q8K.bytes(row));
        }
        // SAFETY: shared_packed and split_rows give this thread exclusive
        // ownership of complete blocks per lane. Each scratch row and
        // cached activation belongs to a distinct worker-local lane.
        let used = unsafe {
            run(
                wg.qtype(),
                wg.rows_ptr(0, row),
                wu.rows_ptr(0, row),
                &acts[..m],
                &g[..m],
                &u[..m],
                &dst[..m],
            )
        };
        if used {
            self.prof_w(wg, rows.len());
            self.prof_w(wu, rows.len());
        }
        used
    }

    fn moe_router(
        &self,
        tss: &mut [ThreadState],
        l: usize,
        tid: usize,
        nt: usize,
        rows: Range<usize>,
        sh_rows: Range<usize>,
    ) {
        let d = &self.plan.desc;
        self.post_norm(tss, l, tid);
        let lt = self.layer(l).moe();
        let wr = *self.w(lt.router);
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let (rows, projected) = if let Some(Some(panel)) =
            self.ordered_routers.get(l).filter(|_| self.trace.is_none())
        {
            // Split 160 experts by whole panels. Every worker uses the same
            // partition even if a streaming width check fails on one core.
            let edge = |i| (wr.rows / 16 * i / nt) * 16;
            let owned = edge(tid)..edge(tid + 1);
            let done = owned.is_empty()
                || (owned.len() <= 256
                    && tss.chunks(16).enumerate().all(|(tile, group)| {
                        panel.with_output(
                            owned.start,
                            owned.len(),
                            group.iter().map(|ts| ts.xn.as_slice()),
                            |lane, src| {
                                // SAFETY: this worker owns the complete panel until the router barrier.
                                unsafe { self.scratch.router.at(tile * 16 + lane, owned.clone()) }
                                    .copy_from_slice(src);
                            },
                        )
                    }));
            (owned, done)
        } else {
            (rows, false)
        };
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        let projected = false;
        // Keep SME panel ownership uniform across workers even when a
        // streaming-width check fails on just one worker.
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let panel_assigned = self.ordered_routers.get(l).is_some_and(Option::is_some);
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        let panel_assigned = false;
        // Plan rows are scalar F32 partitions. Packed kernels index complete
        // panels, including for a Q8_0 router (four experts per panel).
        let rows = if !wr.is_f32() {
            let nr = wr.qtype().nr();
            let edge = |i| (wr.rows / nr * i / nt) * nr;
            edge(tid)..edge(tid + 1)
        } else if kernels_sys::glue::ENABLED
            && !panel_assigned
            && wr.rows.is_multiple_of(4)
            && self.trace.is_none()
            && !cfg!(feature = "f32-reference")
        {
            let edge = |i| wr.rows / 4 * i / nt * 4;
            edge(tid)..edge(tid + 1)
        } else {
            rows
        };
        // Keep the packed projection in the same post-norm phase as shared gate/up.
        // Both consume this worker's xn before the single MoeRouter barrier.
        if let Some(Some(packed)) = self
            .packed_routers
            .get(l)
            .filter(|_| !projected && tss.len() == 1)
        {
            // SAFETY: the plan partitions router output into disjoint worker rows.
            let dst = unsafe { self.scratch.router.at(0, rows.clone()) };
            packed.project(rows.start, &tss[0].xn, dst);
        } else if !projected {
            // this thread owns router logits `rows`
            self.mv_xn_lanes(tss, &wr, 0, rows.clone(), |ln, _| {
                self.scratch.router.ptr_at(ln, rows.start)
            });
        }
        // shared-expert gate (redundant on every thread); un-gated (1.0) when absent
        if let Some(sg_tid) = lt.shexp_gate {
            let gs = self.w(sg_tid).f32_slice();
            for ts in tss.iter_mut() {
                let sg = ops::dot_f32(&gs[..d.n_embd], &ts.xn);
                ts.sh_gate = ops::sigmoid1(sg);
            }
        } else {
            for ts in tss.iter_mut() {
                ts.sh_gate = 1.0;
            }
        }
        // shared expert gate/up rows -> h_shared slice
        if !sh_rows.is_empty() {
            let (wg, wu) = (*self.w(lt.gate_shexp), *self.w(lt.up_shexp));
            let n = sh_rows.len();
            let packed = self.shared_packed(l, nt);
            let width = if packed { 16 } else { MAX_BATCH_ROWS };
            for (tile, group) in tss.chunks_mut(width).enumerate() {
                let lane_start = tile * width;
                if packed && self.try_shared_expert(group, &wg, &wu, sh_rows.clone(), lane_start) {
                    continue;
                }
                self.mv_xn_lanes(group, &wg, 0, sh_rows.clone(), |_, ts| ts.g.as_mut_ptr());
                self.mv_xn_lanes(group, &wu, 0, sh_rows.clone(), |_, ts| ts.u.as_mut_ptr());
                for (ln, ts) in group.iter_mut().enumerate() {
                    let lane = lane_start + ln;
                    if packed {
                        let at = ActType::Q8K;
                        // SAFETY: split_rows assigns complete disjoint blocks in this case.
                        let q = unsafe {
                            self.scratch
                                .hsh_q
                                .at(lane, at.bytes(sh_rows.start)..at.bytes(sh_rows.end))
                        };
                        assert!(kernels_sys::wave5::gate(
                            &ts.g[..n],
                            &ts.u[..n],
                            q,
                            &mut ts.moe_h
                        ));
                    } else {
                        // SAFETY: this thread owns h_shared rows `sh_rows`.
                        let hs = unsafe { self.scratch.hsh.at(lane, sh_rows.clone()) };
                        ops::swiglu(&ts.g[..n], &ts.u[..n], hs);
                    }
                }
            }
            if packed {
                return;
            }
        }
        if self.trace.is_some() {
            // SAFETY: own rows.
            self.tr("ffn_moe_logits", Some(l), d.n_expert, rows.start, unsafe {
                self.scratch.router.at(0, rows.clone())
            });
            if tid == 0 {
                self.tr(
                    "shared_expert_gate_sigmoid",
                    Some(l),
                    1,
                    0,
                    &[tss[0].sh_gate],
                );
            }
        }
    }

    /// Base top-k routing for one lane before dynamic pruning and `expert_weights_scale`.
    /// Returns the pre-pruning weight sum (`1.0` when `expert_weights_norm`).
    #[expect(
        clippy::excessive_precision,
        clippy::manual_clamp,
        reason = "preserve min/max NaN handling and the exact rounding constants"
    )]
    fn route_base(&self, ts: &mut ThreadState, l: usize, ln: usize) -> f32 {
        let d = &self.plan.desc;
        let lt = self.layer(l).moe();
        // SAFETY: router logits complete (MoeRouter barrier), read-only here.
        let lg = unsafe { self.scratch.router.at(ln, 0..d.n_expert) };
        if self.trace.is_none()
            && lt.exp_probs_b.is_none()
            && d.expert_weights_norm
            && matches!(d.expert_gating, ExpertGating::Softmax)
            && kernels_sys::fused::router(
                lg,
                &mut ts.pwp,
                &mut ts.ids[..d.n_expert_used],
                &mut ts.w,
            )
        {
            return 1.0;
        }
        let k = d.n_expert_used;
        let bias = lt.exp_probs_b.map(|tid| self.w(tid).f32_slice());
        if !(self.trace.is_none()
            && matches!(d.expert_gating, ExpertGating::Sigmoid)
            && kernels_sys::fused::sigmoid_top16(lg, bias, &mut ts.probs, &mut ts.ids[..k]))
        {
            match d.expert_gating {
                ExpertGating::Softmax => {
                    ops::soft_max(lg, &mut ts.probs, &mut ts.pwp);
                }
                ExpertGating::Sigmoid => {
                    ops::sigmoid(lg, &mut ts.probs);
                }
            }
            let sel: &[f32] = if let Some(bias) = bias {
                for (i, &b) in bias[..d.n_expert].iter().enumerate() {
                    ts.pwp[i] = ts.probs[i] + b;
                }
                &ts.pwp[..d.n_expert]
            } else {
                &ts.probs[..d.n_expert]
            };
            ops::argsort_top_k(sel, k, &mut ts.ids, &mut ts.iscr);
        }
        for j in 0..k {
            ts.w[j] = ts.probs[ts.ids[j] as usize];
        }
        if d.expert_weights_norm {
            // ggml_sum_rows -> ggml_clamp(6.103515625e-5, INF) -> ggml_div
            let s = ops::sum(&ts.w[..k]);
            let s = s.min(f32::INFINITY).max(6.103515625e-5);
            for x in &mut ts.w[..k] {
                *x /= s;
            }
            1.0
        } else {
            ops::sum(&ts.w[..k])
        }
    }

    /// Renormalize surviving weights after pruning and apply `expert_weights_scale`.
    #[inline]
    #[expect(
        clippy::excessive_precision,
        clippy::manual_clamp,
        reason = "preserve min/max NaN handling and the exact rounding constants"
    )]
    fn route_finalize(&self, ts: &mut ThreadState, orig_sum: f32, k: usize, k_eff: usize) {
        let d = &self.plan.desc;
        if k_eff < k {
            let s = ops::sum(&ts.w[..k_eff])
                .min(f32::INFINITY)
                .max(6.103515625e-5);
            if d.expert_weights_norm {
                // Normalized routers must retain unit mass after pruning.
                for x in &mut ts.w[..k_eff] {
                    *x /= s;
                }
            } else {
                let ratio = orig_sum / s;
                let scale = if k >= 16 && orig_sum > s {
                    ratio.sqrt()
                } else {
                    ratio
                };
                for x in &mut ts.w[..k_eff] {
                    *x *= scale;
                }
            }
        }
        ts.k_eff = k_eff;
        if d.expert_weights_scale != 0.0 && d.expert_weights_scale != 1.0 {
            let sc = d.expert_weights_scale;
            for x in &mut ts.w[..k_eff] {
                *x *= sc;
            }
        }
    }

    /// True if layer `l` is a protected MoE edge layer (first `moe_edge_first` or last
    /// `moe_edge_last` layers) that must stay at full `k = n_expert_used`.
    #[inline]
    fn is_moe_edge_layer(&self, l: usize) -> bool {
        let n_layer = self.plan.desc.n_layer;
        (self.moe_edge_first > 0 && l < self.moe_edge_first)
            || (self.moe_edge_last > 0 && l >= n_layer.saturating_sub(self.moe_edge_last))
    }

    /// Prune one lane's top-k experts using optional batch expert frequencies `freq`.
    /// When `freq` is `Some` (multi-lane verify batch), shared experts (`freq[e] >= 2`, 0 MB
    /// extra DRAM!) are kept unless `w < moe_prune_tau`, while singleton tail experts
    /// (`freq[e] == 1`) with `w < moe_tau_solo` or outside top-`k_mid` are pruned down to
    /// `k_floor`.
    #[expect(clippy::needless_range_loop)]
    fn route_prune_lane(&self, ts: &mut ThreadState, l: usize, freq: Option<&[u8]>) -> usize {
        let d = &self.plan.desc;
        let k = d.n_expert_used;
        if !(4..=64).contains(&k) {
            return k;
        }
        let v2_active = self.moe_k_mid > 0 || self.moe_tau_solo > 0.0;
        if v2_active && self.is_moe_edge_layer(l) {
            return k;
        }
        if !v2_active && self.moe_prune_tau <= 0.0 {
            return k;
        }
        // Sort slot indices 0..k by descending weight (stable insertion sort, k <= 64).
        let mut order = [0usize; 64];
        for j in 0..k {
            order[j] = j;
        }
        for i in 1..k {
            let cur = order[i];
            let w_cur = ts.w[cur];
            let mut p = i;
            while p > 0 && ts.w[order[p - 1]] < w_cur {
                order[p] = order[p - 1];
                p -= 1;
            }
            order[p] = cur;
        }

        let mut dropped = [false; 64];
        let mut keep = k;

        if v2_active {
            let k_floor = if self.moe_k_floor > 0 {
                self.moe_k_floor
            } else if self.moe_min_k > 0 {
                self.moe_min_k
            } else {
                6
            }
            .clamp(1, k);
            let k_mid = if self.moe_k_mid > 0 {
                self.moe_k_mid.clamp(k_floor, k)
            } else {
                k
            };
            let tau_shared = self.moe_prune_tau;
            let tau_solo = self.moe_tau_solo;
            if let Some(freq) = freq {
                // Multi-lane verify batch: preserve shared experts (0 MB extra DRAM!) unless
                // `w < tau_shared`, while aggressively pruning singleton tail experts (`freq == 1`)
                // with `w < tau_solo` or outside top-`k_mid`, down to `k_floor`.
                for rank in (0..k).rev() {
                    if keep <= k_floor {
                        break;
                    }
                    let idx = order[rank];
                    let e = ts.ids[idx] as usize;
                    let f = freq.get(e).copied().unwrap_or(1);
                    let w = ts.w[idx];
                    let drop_it = if f >= 2 {
                        tau_shared > 0.0 && w < tau_shared
                    } else {
                        (tau_solo > 0.0 && w < tau_solo) || rank >= k_mid
                    };
                    if drop_it {
                        dropped[idx] = true;
                        keep -= 1;
                    }
                }
            } else {
                // Single-lane decode on middle layer: prune down to `k_mid` (and any remaining
                // below `moe_prune_tau` down to `k_floor`).
                for rank in (0..k).rev() {
                    if keep <= k_floor {
                        break;
                    }
                    let idx = order[rank];
                    let w = ts.w[idx];
                    if keep > k_mid || (tau_shared > 0.0 && w < tau_shared) {
                        dropped[idx] = true;
                        keep -= 1;
                    }
                }
            }
        } else {
            // Legacy v0.5.10 Lever B pruning (`moe_prune_tau` + `moe_min_k`).
            let eff_min_k = if self.moe_min_k > 0 {
                self.moe_min_k
            } else if k >= 16 {
                10
            } else {
                (k * 3) / 4
            }
            .clamp(1, k);
            if eff_min_k < k {
                while keep > eff_min_k && ts.w[order[keep - 1]] < self.moe_prune_tau {
                    dropped[order[keep - 1]] = true;
                    keep -= 1;
                }
            }
        }

        if keep < k {
            let mut dst = 0usize;
            for j in 0..k {
                if !dropped[j] {
                    ts.ids[dst] = ts.ids[j];
                    ts.w[dst] = ts.w[j];
                    dst += 1;
                }
            }
            debug_assert_eq!(dst, keep);
        }
        keep
    }

    /// Routing (redundant, identical on every thread):
    /// - `Softmax`: softmax(logits), top-k, normalized weights (Qwen3.5 MoE).
    /// - `Sigmoid`: sigmoid(logits), top-k by (probs + exp_probs_b.bias), weights from unbiased
    ///   probs, normalized if `expert_weights_norm`, multiplied by `expert_weights_scale`
    ///   (MiniCPM5 MoE, matching llama.cpp `build_moe_ffn`).
    fn route(&self, ts: &mut ThreadState, l: usize, ln: usize) {
        let k = self.plan.desc.n_expert_used;
        let orig_sum = self.route_base(ts, l, ln);
        let k_eff = self.route_prune_lane(ts, l, None);
        self.route_finalize(ts, orig_sum, k, k_eff);
    }

    // Only callers that consume the returned active width may truncate.
    fn route_run(&self, tss: &mut [ThreadState], l: usize, run: &Run, tid: usize) -> usize {
        // Explicit fast replay uses the same fixed width with exact head comparisons.
        // Other copies flow through route_verify at full width.
        if run.exact_copy && (run.replay_router || self.pruned_copy()) {
            self.route_all(tss, l, false);
            return tss.len();
        }
        if self.moe_union_budget == 0
            || !self.is_fast_mode()
            || run.multi_slot.is_some()
            || run.exact_copy
        {
            self.route_verify(tss, l, run);
            return tss.len();
        }
        if !(4..26).contains(&l)
            || self.is_moe_edge_layer(l)
            || tss.len() < 2
            || run.survivals.is_none()
        {
            self.route_all(tss, l, true);
            return tss.len();
        }
        let active = self.route_budget_union(tss, l, run.survivals.unwrap());
        if tid == 0 && active < tss.len() {
            run.active_lanes.store(active, Relaxed);
            run.drop_layer.fetch_min(l, Relaxed);
        }
        active
    }

    // All workers compute the same prefix from the completed router logits.
    // The router keeps raw sigmoid probabilities in probs even when w is normalized.
    fn route_budget_union(&self, tss: &mut [ThreadState], l: usize, surv: &[f32]) -> usize {
        let mut sums = [0.; MAX_LANES];
        let mut union = BudgetUnion::default();
        for (ln, ts) in tss.iter_mut().enumerate() {
            sums[ln] = self.route_base(ts, l, ln);
            for &id in &ts.ids[..16] {
                let e = id as usize;
                union.add(ln, e, surv[ln] * ts.probs[e]);
            }
        }
        union.select(self.moe_union_budget);
        for (ln, ts) in tss.iter_mut().enumerate() {
            let Some(keep) = union.compact(
                &mut ts.ids[..16],
                &mut ts.w[..16],
                sums[ln],
                if ln == 0 {
                    0
                } else {
                    self.moe_budget_lane_floor.max(1)
                },
            ) else {
                return ln;
            };
            self.route_finalize(ts, sums[ln], 16, keep);
        }
        tss.len()
    }

    /// Batch-aware routing for all lanes `0..tss.len()` (identical on every thread).
    /// When `tss.len() >= 2` and v2 layer-adaptive pruning is active on a middle layer, counts
    /// expert frequency across lanes so shared experts (`freq[e] >= 2`, 0 MB extra DRAM!) are
    /// preserved while singleton tail experts (`freq[e] == 1`) are pruned down to `k_floor`.
    fn route_all(&self, tss: &mut [ThreadState], l: usize, exact_copy: bool) {
        if exact_copy {
            let k = self.plan.desc.n_expert_used;
            for (ln, ts) in tss.iter_mut().enumerate() {
                let sum = self.route_base(ts, l, ln);
                self.route_finalize(ts, sum, k, k);
            }
            return;
        }
        let nl = tss.len();
        // A fixed budget on a wide router must give a token the same
        // experts in solo decode and in a suffix block. Otherwise a change
        // in sibling lanes alone can invalidate a previously copied prefix.
        let fixed_width = self.fixed_router_width();
        // Only enter cross-lane frequency pruning when `moe_tau_solo > 0.0`.
        // When `moe_tau_solo == 0.0`, keep routing 100% per-token deterministic
        // so sibling draft widths never perturb token logits.
        let v2_batch =
            nl >= 2 && !fixed_width && self.moe_tau_solo > 0.0 && !self.is_moe_edge_layer(l);
        if !v2_batch {
            for (ln, ts) in tss.iter_mut().enumerate() {
                self.route(ts, l, ln);
            }
            return;
        }
        let d = &self.plan.desc;
        let k = d.n_expert_used;
        let mut orig_sums = [0.0f32; MAX_BATCH_ROWS];
        for (ln, ts) in tss.iter_mut().enumerate() {
            orig_sums[ln] = self.route_base(ts, l, ln);
        }
        let n_exp = d.n_expert;
        let mut stack_freq = [0u8; 512];
        let mut heap_freq = Vec::new();
        let freq: &mut [u8] = if n_exp <= stack_freq.len() {
            &mut stack_freq[..n_exp]
        } else {
            heap_freq.resize(n_exp, 0u8);
            &mut heap_freq
        };
        for ts in tss.iter() {
            for &id in &ts.ids[..k] {
                let e = id as usize;
                if e < n_exp {
                    freq[e] = freq[e].saturating_add(1);
                }
            }
        }
        for (ln, ts) in tss.iter_mut().enumerate() {
            let k_eff = self.route_prune_lane(ts, l, Some(freq));
            self.route_finalize(ts, orig_sums[ln], k, k_eff);
        }
    }

    /// Slot of expert `e` in lane `ts`'s active top-k (`0..ts.k_eff`), if routed there.
    #[inline]
    fn slot_of(ts: &ThreadState, e: u32) -> Option<usize> {
        ts.ids[..ts.k_eff].iter().position(|&x| x as u32 == e)
    }

    // Each worker already owns a lane-zero task list. Build its union in
    // first-use order and record the users once for gate, up and down.
    fn route_union(tss: &mut [ThreadState], experts: usize) {
        const { assert!(MAX_BATCH_ROWS <= 128) }
        let (first, rest) = tss.split_first_mut().unwrap();
        first.uni_e.clear();
        let masks = &mut first.route_lanes;
        if experts <= 512 {
            masks.resize(experts, 0);
            masks.fill(0);
        }
        for (lane, ids) in std::iter::once(&first.ids[..first.k_eff])
            .chain(rest.iter().map(|ts| &ts.ids[..ts.k_eff]))
            .enumerate()
        {
            for &id in ids {
                let e = id as u32;
                if experts <= 512 {
                    let mask = &mut masks[e as usize];
                    if *mask == 0 {
                        first.uni_e.push(e);
                    }
                    *mask |= 1u128 << lane;
                } else if !first.uni_e.contains(&e) {
                    first.uni_e.push(e);
                }
            }
        }
    }

    #[inline]
    fn expert_users(tss: &[ThreadState], e: u32, users: &mut [(usize, usize)]) -> usize {
        if tss.len() > 1 && !tss[0].route_lanes.is_empty() {
            let mut mask = tss[0].route_lanes[e as usize];
            let n = mask.count_ones() as usize;
            for user in &mut users[..n] {
                let lane = mask.trailing_zeros() as usize;
                *user = (lane, Self::slot_of(&tss[lane], e).unwrap());
                mask &= mask - 1;
            }
            return n;
        }
        let mut n = 0;
        for (lane, ts) in tss.iter().enumerate() {
            if let Some(j) = Self::slot_of(ts, e) {
                users[n] = (lane, j);
                n += 1;
            }
        }
        n
    }

    /// L1-fused expert-parallel MoE: execute one complete routed expert `e` across all lanes
    /// `users = [(ln, slot_j), ...]`: gate(ff_exp) + up(ff_exp) -> SwiGLU (L1) -> quantize (L1) ->
    /// full contiguous down(n_embd) -> slot-indexed `self.scratch.epart[ln][slot_j * stride..]`.
    fn moe_fused_one_expert(
        &self,
        tss: &mut [ThreadState],
        l: usize,
        e: usize,
        users: &[(usize, usize)],
        store: Option<&oxq2h_cpm5::Store>,
    ) {
        if let Some(expert) = store.and_then(|s| s.expert(l, e)) {
            let mut input = std::mem::take(&mut tss[0].cpm_input);
            for group in users.chunks(8) {
                input.clear();
                for &(ln, _) in group {
                    input.extend_from_slice(&tss[ln].xn[..2048]);
                }
                let work = &mut tss[0].cpm_work;
                let out = if self.cpm_panel {
                    expert.forward_panel(&input, work)
                } else {
                    expert.forward_with(&input, work)
                }
                .expect("validated native expert");
                for (&(ln, j), row) in group.iter().zip(out.as_chunks::<2048>().0) {
                    // SAFETY: one worker owns each dispatched (lane, routed slot).
                    unsafe {
                        self.scratch
                            .epart
                            .at(ln, j * expert_stride(2048)..j * expert_stride(2048) + 2048)
                            .copy_from_slice(row)
                    }
                }
            }
            tss[0].cpm_input = input;
            return;
        }
        // Common verify batches do not need eight 128-entry pointer tables.
        if self.verify_panels || self.cpm5_expert {
            for group in users.chunks(16) {
                self.expert_panel::<16>(tss, l, e, group);
            }
        } else {
            self.expert_panel::<MAX_BATCH_ROWS>(tss, l, e, users);
        }
    }

    fn expert_panel<const WIDTH: usize>(
        &self,
        tss: &mut [ThreadState],
        l: usize,
        e: usize,
        users: &[(usize, usize)],
    ) {
        let d = &self.plan.desc;
        let lt = self.layer(l).moe();
        let (wg, wu, wd) = (
            *self.w(lt.gate_exps),
            *self.w(lt.up_exps),
            *self.w(lt.down_exps),
        );
        let ff_exp = d.ff_exp;
        let ne = d.n_embd;
        let down_at = wd.qtype().act();
        let hq_bytes = down_at.bytes(ff_exp);
        let nu = users.len();

        let mut og = [std::ptr::null_mut(); WIDTH];
        let mut ou = [std::ptr::null_mut(); WIDTH];
        let mut xs = [std::ptr::null(); WIDTH];
        let mut ag = [std::ptr::null(); WIDTH];
        let mut au = [std::ptr::null(); WIDTH];
        for (i, &(ln, _)) in users.iter().enumerate() {
            let ts = &mut tss[ln];
            ag[i] = if wg.is_f32() {
                std::ptr::null()
            } else {
                ts.acts.get(wg.qtype(), &ts.xn)
            };
            au[i] = if wu.is_f32() {
                std::ptr::null()
            } else {
                ts.acts.get(wu.qtype(), &ts.xn)
            };
            xs[i] = ts.xn.as_ptr();
            og[i] = ts.g.as_mut_ptr();
            ou[i] = ts.u.as_mut_ptr();
        }
        // Only complete, native 8x8 panels can bypass mv_lanes.
        let panels = (1..=16).contains(&nu)
            && (nu == 1 || (self.dec_vl & VL_MV != 0 && !self.exact_delta))
            && ne == 2048
            && ff_exp == 512
            && self.ws.sidecar.is_none()
            && self.expert_panel_input(&wg)
            && self.expert_panel_input(&wu)
            && wg.qtype() == wu.qtype()
            && matches!(wg.qtype(), QType::Q4K | QType::Q6K)
            && wg.k == ne
            && wu.k == ne
            && wg.rows == ff_exp
            && wu.rows == ff_exp
            && wg.layout == crate::weights::Layout::Packed(wg.qtype())
            && wu.layout == wg.layout
            && ag[..nu] == au[..nu];
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let projected =
            !self.planar_active && panels && nu > 1 && kernels_sys::metal::forced() && {
                // SAFETY: panel checks establish packed 512x2048 matrices.
                // Each routed lane owns distinct gate/up scratch.
                unsafe {
                    kernels_sys::metal::expert_pair(
                        wg.qtype(),
                        wg.rows_ptr(e, 0),
                        wu.rows_ptr(e, 0),
                        &ag[..nu],
                        &og[..nu],
                        &ou[..nu],
                    )
                }
            };
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        let projected = false;
        let native = self.cpm5_expert
            && !projected
            && panels
            && self.expert_panel_input(&wd)
            && wd.k == 512
            && wd.rows == 2048
            && matches!(wd.qtype(), QType::Q4K | QType::Q6K)
            && wd.layout == crate::weights::Layout::Packed(wd.qtype());
        #[cfg(test)]
        if self.cpm5_expert {
            self.cpm5_dispatch[usize::from(native)].fetch_add(1, Relaxed);
        }
        let mut od = [std::ptr::null_mut(); WIDTH];
        for (i, &(ln, j)) in users.iter().enumerate() {
            od[i] = self.scratch.epart.ptr_at(ln, j * expert_stride(ne));
        }
        if let Some((format, gate, up, down)) = self
            .planar
            .as_ref()
            .filter(|_| self.planar_active && tss.len() <= 16)
            .and_then(|p| p.expert(l, e))
        {
            if self.cfg.profile {
                prof_add(
                    &PROF_BYTES,
                    (up.len() + down.len() + gate.map_or(0, <[u8]>::len)) as u64,
                );
            }
            assert!(native && self.is_fast_mode());
            if gate.is_none() {
                self.mv_lanes(&wg, e, 0..ff_exp, nu, &og[..nu], &xs[..nu], &ag[..nu]);
            }
            // SAFETY: fixed-size projections, native Q8_K inputs, distinct
            // worker-owned 512-float gate and up rows.
            unsafe {
                if let Some(gate) = gate {
                    kernels_sys::oxq3p::project_format(format, gate, ne, &ag[..nu], &og[..nu]);
                }
                kernels_sys::oxq3p::project_format(format, up, ne, &au[..nu], &ou[..nu]);
            }
            let mut ad = [std::ptr::null(); 16];
            for (i, &(ln, _)) in users.iter().enumerate() {
                let ts = &mut tss[ln];
                assert!(kernels_sys::wave5::gate(
                    &ts.g[..ff_exp],
                    &ts.u[..ff_exp],
                    &mut ts.moe_hq[..hq_bytes],
                    &mut ts.moe_h
                ));
                ad[i] = ts.moe_hq.as_ptr();
            }
            // SAFETY: freshly packed pairs of Q8_K blocks, separate output slots.
            unsafe {
                kernels_sys::oxq3p::project_format(format, down, ff_exp, &ad[..nu], &od[..nu]);
            }
            return;
        }
        if let Some(arena) = self.expert_arena.as_ref().filter(|_| tss.len() <= 16) {
            use crate::weights::expert_arena::PANEL;
            assert!(native && wg.qtype() == QType::Q4K);
            let slot = arena.slot(l, e);
            let mut dst = [std::ptr::null_mut(); 16];
            for p in 0..2 {
                for (i, &(ln, _)) in users.iter().enumerate() {
                    dst[i] = tss[ln].moe_hq[p * 292..(p + 1) * 292].as_mut_ptr();
                }
                // SAFETY: validated paired panels, distinct per-user tiles and Q8_K blocks.
                assert!(unsafe {
                    kernels_sys::wave10::packed::<256>(
                        QType::Q4K,
                        slot[2 * p * PANEL..].as_ptr(),
                        slot[(2 * p + 1) * PANEL..].as_ptr(),
                        &ag[..nu],
                        &og[..nu],
                        &ou[..nu],
                        &dst[..nu],
                    )
                });
            }
            let mut ad = [std::ptr::null(); 16];
            for (i, &(ln, _)) in users.iter().enumerate() {
                ad[i] = tss[ln].moe_hq.as_ptr();
            }
            // SAFETY: both blocks initialized above, complete down panel, distinct output slots.
            assert!(unsafe {
                kernels_sys::minicpm5::down(
                    wd.qtype(),
                    slot[4 * PANEL..].as_ptr(),
                    &ad[..nu],
                    &od[..nu],
                )
            });
            self.prof_w(&wg, ff_exp);
            self.prof_w(&wu, ff_exp);
            self.prof_w(&wd, ne);
            return;
        }
        if native && wg.qtype() == QType::Q4K && nu <= 2 {
            // SAFETY: complete packed matrices and distinct routed slots above.
            assert!(unsafe {
                kernels_sys::minicpm5::expert(
                    wd.qtype(),
                    wg.rows_ptr(e, 0),
                    wu.rows_ptr(e, 0),
                    wd.rows_ptr(e, 0),
                    &ag[..nu],
                    &od[..nu],
                )
            });
            self.prof_w(&wg, ff_exp);
            self.prof_w(&wu, ff_exp);
            self.prof_w(&wd, ne);
            return;
        }
        let packed = !projected && panels && self.only_q8k(&wd) && {
            let mut dst = [std::ptr::null_mut(); 16];
            for (i, &(ln, _)) in users.iter().enumerate() {
                dst[i] = tss[ln].moe_hq[..hq_bytes].as_mut_ptr();
            }
            // SAFETY: the task enumerates each lane once. Each worker owns
            // its g/u rows and two-block destinations. Panel dimensions and
            // cached Q8_K inputs are checked above.
            unsafe {
                kernels_sys::wave10::expert::<512>(
                    wg.qtype(),
                    wg.rows_ptr(e, 0),
                    wu.rows_ptr(e, 0),
                    &ag[..nu],
                    &og[..nu],
                    &ou[..nu],
                    &dst[..nu],
                )
            }
        };
        let fused = packed
            || (panels && nu == 1 && {
                let h = &mut tss[users[0].0].moe_h[..ff_exp];
                // SAFETY: same packed expert and complete cached activation
                // spans as mv_lanes below. The worker exclusively owns h.
                unsafe {
                    kernels_sys::wave9::expert(
                        wg.qtype(),
                        wg.rows_ptr(e, 0),
                        wu.rows_ptr(e, 0),
                        ag[0],
                        h.as_mut_ptr(),
                    )
                }
            });
        if fused || projected {
            self.prof_w(&wg, ff_exp);
            self.prof_w(&wu, ff_exp);
        } else {
            self.mv_lanes(&wg, e, 0..ff_exp, nu, &og[..nu], &xs[..nu], &ag[..nu]);
            self.mv_lanes(&wu, e, 0..ff_exp, nu, &ou[..nu], &xs[..nu], &au[..nu]);
        }
        let mut ad = [std::ptr::null(); WIDTH];
        let nulls = [std::ptr::null(); WIDTH];
        for (i, &(ln, _)) in users.iter().enumerate() {
            let ts = &mut tss[ln];
            if fused && !packed {
                quantize_act(down_at, &ts.moe_h[..ff_exp], &mut ts.moe_hq[..hq_bytes]);
            } else if !fused
                && !(self.only_q8k(&wd)
                    && kernels_sys::wave5::gate(
                        &ts.g[..ff_exp],
                        &ts.u[..ff_exp],
                        &mut ts.moe_hq[..hq_bytes],
                        &mut ts.moe_h,
                    ))
            {
                ops::swiglu(&ts.g[..ff_exp], &ts.u[..ff_exp], &mut ts.moe_h[..ff_exp]);
                quantize_act(down_at, &ts.moe_h[..ff_exp], &mut ts.moe_hq[..hq_bytes]);
            }
            ad[i] = ts.moe_hq.as_ptr();
        }
        // Dedicated k=512 down_np only beats wide4/wide6 at Q4_K nu == 16 on
        // Oryon; nu = 3..15 and Q6_K widths are 10-44% faster via mv_lanes.
        if native && wd.qtype() == QType::Q4K && nu == 16 {
            // SAFETY: packed down shape checked above, two Q8_K blocks per user.
            assert!(unsafe {
                kernels_sys::minicpm5::down(wd.qtype(), wd.rows_ptr(e, 0), &ad[..nu], &od[..nu])
            });
            self.prof_w(&wd, ne);
            return;
        }
        self.mv_lanes(&wd, e, 0..ne, nu, &od[..nu], &nulls[..nu], &ad[..nu]);
    }

    /// L1-fused MoE shared-expert down chunk: quantizes `self.scratch.hsh` once per thread into `sh_hq`
    /// and computes `down_shexp[rows]` into `self.scratch.epart[ln][k * stride + rows.start..]`.
    fn moe_fused_shexp_chunk(
        &self,
        tss: &mut [ThreadState],
        l: usize,
        rows: Range<usize>,
        sh_quantized: &mut bool,
        nt: usize,
    ) {
        if rows.is_empty() {
            return;
        }
        let d = &self.plan.desc;
        let lt = self.layer(l).moe();
        let wsd = *self.w(lt.down_shexp);
        let sh_at = wsd.qtype().act();
        let ff_sh = d.ff_shexp;
        let hsh_bytes = sh_at.bytes(ff_sh);
        let ne = d.n_embd;
        let k = d.n_expert_used;
        let n = tss.len();
        let packed = self.shared_packed(l, nt);
        if !packed && !*sh_quantized {
            for (ln, ts) in tss.iter_mut().enumerate() {
                // SAFETY: hsh complete since the MoeRouter barrier, read-only here.
                let hs = unsafe { self.scratch.hsh.at(ln, 0..ff_sh) };
                quantize_act(sh_at, hs, &mut ts.sh_hq[..hsh_bytes]);
            }
            *sh_quantized = true;
        }
        let mut outs = [std::ptr::null_mut(); MAX_BATCH_ROWS];
        let mut acts = [std::ptr::null(); MAX_BATCH_ROWS];
        let nulls = [std::ptr::null(); MAX_BATCH_ROWS];
        for (ln, ts) in tss.iter().enumerate() {
            outs[ln] = self
                .scratch
                .epart
                .ptr_at(ln, k * expert_stride(ne) + rows.start);
            acts[ln] = if packed {
                self.scratch.hsh_q.ptr_at(ln, 0)
            } else {
                ts.sh_hq.as_ptr()
            };
        }
        self.mv_lanes(&wsd, 0, rows, n, &outs[..n], &nulls[..n], &acts[..n]);
    }

    /// Mid-Verify Lane Dropping: at MoE layers `l >= 4`, if trailing lane `t >= 3` has
    /// `survivals[t] < 0.25` and adds `>= 4` unique experts over lanes `0..t`, shrink `active`
    /// to `t` for this MoE layer and all remaining layers `l+1..n_layer` + `Head`.
    /// Deterministic on every thread (all threads ran `route()` identically), zero extra barrier,
    /// and 100% lossless because causal/tree prefixes `0..t` never depend on dropped tail lanes.
    fn maybe_drop_lanes(&self, run: &Run, tss: &[ThreadState], l: usize, tid: usize) -> usize {
        let cur = tss.len();
        if cur <= 2 {
            return cur;
        }
        let Some(surv) = run.survivals else {
            return cur;
        };
        let priced = self.route_forest;
        let mut active = if priced {
            kernels_sys::forest::priced_width(
                &surv[..cur],
                |i| tss[i].ids[..tss[i].k_eff].iter().copied(),
                |_| true,
            )
            .max(2)
        } else {
            cur
        };
        while !priced && l >= 4 && active > 3 {
            let t = active - 1;
            if surv.get(t).copied().unwrap_or(1.0) >= 0.25 {
                break;
            }
            let kt = tss[t].k_eff;
            let mut added = 0usize;
            for j in 0..kt {
                let e = tss[t].ids[j];
                if !(0..t).any(|p| tss[p].ids[..tss[p].k_eff].contains(&e)) {
                    added += 1;
                }
            }
            if added >= 4 {
                active = t;
            } else {
                break;
            }
        }
        if active < cur && tid == 0 {
            run.active_lanes.store(active, Relaxed);
            run.drop_layer.fetch_min(l, Relaxed);
        }
        active
    }

    #[cfg(target_os = "linux")]
    fn hint_routed_expert(&self, l: usize, expert: usize) {
        let layer = self.layer(l).moe();
        for id in [layer.gate_exps, layer.up_exps, layer.down_exps] {
            self.ws
                .arena
                .hint_expert(self.w(id), expert, self.ws.info.hint_page);
        }
    }

    /// L1-fused expert-parallel MoE decode (`OXE_MOE_FUSED=1`):
    /// - 1-lane with `k % nt == 0`: static expert partitioning + static `down_shexp` row split.
    /// - 1-lane with `k > nt && k % nt != 0`: hybrid Wave-1 L1-fused (`full = k - k % nt` whole
    ///   experts, 100% balanced) + Wave-2 all-cores cooperative split over the remaining `rem`
    ///   experts' `gate+up+SwiGLU` -> 1 `ibar` -> `down_exps[full..k] + down_shexp` (99.5% balanced
    ///   across 12-core Yoga).
    /// - 1-lane with `k < nt` or multi-lane verify: O(U) bucket-by-`nu` work-stealing with hot
    ///   `nu >= 5` token-half splitting and fine-grained `down_shexp` chunks.
    ///   Writes slot-indexed partials into `self.scratch.epart`; reduced deterministically in slot order
    ///   after ONE barrier in the next phase entry (`moe_reduce_into_xin`).
    #[expect(clippy::manual_is_multiple_of)]
    fn moe_fused_run(
        &self,
        ctx: &mut Ctx,
        tss: &mut [ThreadState],
        l: usize,
        tid: usize,
        run: &Run,
        placement: Option<&cluster::Placement>,
    ) -> usize {
        let d = &self.plan.desc;
        let ne = d.n_embd;
        let nt = ctx.nthreads;
        let width = self.route_run(tss, l, run, tid);
        let tss = &mut tss[..width];
        if let Some(capture) = &self.moments {
            if tid == 0 && (1..=27).contains(&l) {
                let mut layers = capture.lock().unwrap();
                for ts in tss.iter() {
                    layers[l - 1].observe(ts, ne);
                }
            }
        }
        if tid == 0 {
            if let Some(ms) = run.multi_slot {
                ms.observe_routes(tss, l);
            }
        }
        let n = self.maybe_drop_lanes(run, tss, l, tid);
        let tss = &mut tss[..n];
        let mut sh_quantized = false;
        let store = self
            .cpm_store
            .as_ref()
            .filter(|_| self.use_cpm_store(run.multi_slot.is_some(), run.exact_copy));
        #[cfg(feature = "llm-vulkan")]
        if let Some(v) = self.vk_layer(l).filter(|_| store.is_none()) {
            if tid == 0 {
                let k = d.n_expert_used;
                let routes = tss
                    .iter()
                    .enumerate()
                    .flat_map(|(i, ts)| {
                        ts.ids[..ts.k_eff]
                            .iter()
                            .enumerate()
                            .map(move |(j, &e)| (e as usize, i * k + j))
                    })
                    .collect();
                let ok = v.routed(
                    l,
                    ne,
                    routes,
                    |s| &tss[s / k].xn[..ne],
                    |s, y| {
                        // SAFETY: worker zero owns all routed slots until the barrier.
                        unsafe {
                            self.scratch
                                .epart
                                .at(
                                    s / k,
                                    s % k * expert_stride(ne)..s % k * expert_stride(ne) + ne,
                                )
                                .copy_from_slice(y);
                        }
                    },
                );
                v.ok.store(ok, Release);
            }
            // The other workers can run the shared expert concurrently.
            if tid != 0 || nt == 1 {
                let workers = (nt - 1).max(1);
                let i = tid.saturating_sub(1);
                let split = |j| (ne / 8 * j / workers) * 8;
                self.moe_fused_shexp_chunk(tss, l, split(i)..split(i + 1), &mut sh_quantized, nt);
            }
            self.ibar(ctx);
            if v.ok.load(Acquire) {
                return n;
            }
        }
        // A cold expert can stall a static partition. Use the existing
        // shared queue on file-backed, oversubscribed targets even at T=1.
        let streaming = self.streams_experts();
        let k0 = tss[0].k_eff;
        if n == 1 && placement.is_none() && !streaming && k0 % nt == 0 {
            let j0 = k0 * tid / nt;
            let j1 = k0 * (tid + 1) / nt;
            for j in j0..j1 {
                let e = tss[0].ids[j] as usize;
                self.moe_fused_one_expert(tss, l, e, &[(0, j)], store);
            }
            let ng = ne / 8;
            let r0 = (ng * tid / nt) * 8;
            let r1 = (ng * (tid + 1) / nt) * 8;
            self.moe_fused_shexp_chunk(tss, l, r0..r1, &mut sh_quantized, nt);
            return n;
        }
        if store.is_none()
            && n == 1
            && ((!self.cpm5_expert && placement.is_none())
                || (self.cpm5_expert
                    && self.split_wave2.unwrap_or(
                        matches!(nt, 9..=12) || (nt == 7 && sched::calibrated_x_plus()),
                    )
                    && !self.planar_active
                    && self.expert_arena.is_none()
                    && self.ws.sidecar.is_none()))
            && !streaming
            && (self.cpm5_expert || k0 > nt)
            && k0 % nt != 0
        {
            // Wave 1 (no barrier): each of the `nt` threads runs `full / nt` whole L1-fused experts.
            let tid = placement.map_or(tid, |p| p.rank(tid));
            let (full, rem) = expert_waves(k0, nt);
            let per = full / nt;
            let j0 = tid * per;
            for j in j0..j0 + per {
                let e = tss[0].ids[j] as usize;
                self.moe_fused_one_expert(tss, l, e, &[(0, j)], store);
            }
            // Wave 2A: cooperate on the remainder's gate/up rows. Assign whole
            // cache lines of SwiGLU scratch when the expert width allows it.
            let lt = self.layer(l).moe();
            let (wg, wu, wd) = (
                *self.w(lt.gate_exps),
                *self.w(lt.up_exps),
                *self.w(lt.down_exps),
            );
            let ff_exp = d.ff_exp;
            let group = if ff_exp.is_multiple_of(16) { 16 } else { 8 };
            let gu_groups = rem * (ff_exp / group);
            let edge = |i| gu_groups * i / nt * group;
            let paired = self.cpm5_expert
                && ff_exp == 512
                && wg.k == 2048
                && wu.k == 2048
                && matches!(
                    wg.layout,
                    crate::weights::Layout::Packed(QType::Q4K | QType::Q6K)
                )
                && wu.layout == wg.layout
                && self.only_q8k(&wg)
                && self.only_q8k(&wu);
            let ts = &mut tss[0];
            let ag = if wg.is_f32() {
                std::ptr::null()
            } else {
                ts.acts.get(wg.qtype(), &ts.xn)
            };
            let au = if wu.is_f32() {
                std::ptr::null()
            } else {
                ts.acts.get(wu.qtype(), &ts.xn)
            };
            let xp = ts.xn.as_ptr();
            for tile in self.tiles.ranges(
                &self.tiles.gate,
                gu_groups * group,
                edge(tid)..edge(tid + 1),
                group,
            ) {
                if tile.is_empty() {
                    continue;
                }
                for ri in tile.start / ff_exp..tile.end.div_ceil(ff_exp) {
                    let offset = ri * ff_exp;
                    let r0 = tile.start.saturating_sub(offset);
                    let r1 = (tile.end - offset).min(ff_exp);
                    let nr = r1 - r0;
                    let e = ts.ids[full + ri] as usize;
                    // SAFETY: each claimed tile exclusively owns its SwiGLU rows.
                    let dst = unsafe { self.scratch.h.at(0, offset + r0..offset + r1) };
                    // SAFETY: both packed matrices start at a complete panel
                    // and share the same cached Q8_K input.
                    if paired
                        && unsafe {
                            kernels_sys::wave9::expert_slice(
                                wg.qtype(),
                                wg.rows_ptr(e, r0),
                                wu.rows_ptr(e, r0),
                                ag,
                                dst.as_mut_ptr(),
                                nr,
                            )
                        }
                    {
                        self.prof_w(&wg, nr);
                        self.prof_w(&wu, nr);
                    } else {
                        self.mv_lanes(&wg, e, r0..r1, 1, &[ts.g.as_mut_ptr()], &[xp], &[ag]);
                        self.mv_lanes(&wu, e, r0..r1, 1, &[ts.u.as_mut_ptr()], &[xp], &[au]);
                        ops::swiglu(&ts.g[..nr], &ts.u[..nr], dst);
                    }
                }
            }
            self.ibar(ctx);
            // Wave 2B: keep contiguous down panels. Each worker quantizes an
            // expert only once for all the rows it owns.
            let down_at = wd.qtype().act();
            let hq_bytes = down_at.bytes(ff_exp);
            let ne_groups = ne / 8;
            let down_groups = (rem + 1) * ne_groups;
            let d0 = down_groups * tid / nt;
            let d1 = down_groups * (tid + 1) / nt;
            for ri in 0..rem {
                let offset = ri * ne_groups;
                let a = d0.saturating_sub(offset).min(ne_groups);
                let b = d1.saturating_sub(offset).min(ne_groups);
                if a == b {
                    continue;
                }
                let r0 = a * 8;
                let r1 = b * 8;
                let e = tss[0].ids[full + ri] as usize;
                // SAFETY: the barrier published this complete read-only SwiGLU row.
                let hrow = unsafe {
                    std::slice::from_raw_parts(self.scratch.h.ptr_at(0, ri * ff_exp), ff_exp)
                };
                let ad = if wd.is_f32() {
                    std::ptr::null()
                } else {
                    quantize_act(down_at, hrow, &mut tss[0].moe_hq[..hq_bytes]);
                    tss[0].moe_hq.as_ptr()
                };
                let od = self
                    .scratch
                    .epart
                    .ptr_at(0, (full + ri) * expert_stride(ne) + r0);
                self.mv_lanes(&wd, e, r0..r1, 1, &[od], &[hrow.as_ptr()], &[ad]);
            }
            let shared = rem * ne_groups;
            let sa = d0.saturating_sub(shared);
            let sb = d1.saturating_sub(shared);
            if sa < sb {
                self.moe_fused_shexp_chunk(tss, l, sa * 8..sb * 8, &mut sh_quantized, nt);
            }
            return n;
        }
        // Build deterministic task list of active experts bucketed by lane-count `nu` descending
        // (LPT scheduling: hot nu >= 5 experts split into 2 token-halves to eliminate straggler tail).
        if n == 1 {
            let t0 = &mut tss[0];
            let k_eff = t0.k_eff;
            t0.moe_tasks.clear();
            for j in 0..k_eff {
                t0.moe_tasks.push((t0.ids[j] as u32, 0));
            }
        } else if d.n_expert <= 512 {
            Self::route_union(tss, d.n_expert);
            let t0 = &mut tss[0];
            // Single-pass O(U) bucket-by-nu (descending MAX_LANES..=1).
            // Only split hot experts into 2 token-halves when `nu > exp_vl_max` (already >
            // single-pass `mv_lanes` width: `16` for Q4_K/Q6_K/Q8_0, `8` for others) OR when
            // `n_uni < nt * 2` (few unique experts so cores would otherwise starve). Keeping
            // `nu = 5..16` (Q4_K/Q6_K) as a single wide SMMLA pass streams each ~1.8 MB expert
            // weight ONCE from LPDDR5X instead of twice!
            let lt_m = self.layer(l).moe();
            let (wg_m, wu_m, wd_m) = (
                self.w(lt_m.gate_exps),
                self.w(lt_m.up_exps),
                self.w(lt_m.down_exps),
            );
            let exp_vl_max =
                if self.dec_vl & VL_MV != 0 && !wg_m.is_f32() && !wu_m.is_f32() && !wd_m.is_f32() {
                    kernels_sys::vl_max_lanes_for(wg_m.qtype())
                        .min(kernels_sys::vl_max_lanes_for(wu_m.qtype()))
                        .min(kernels_sys::vl_max_lanes_for(wd_m.qtype()))
                } else {
                    kernels_sys::VL_MAX_LANES
                };
            // When the union can occupy the team, keep shared panels
            // together even for 1..2 waves of work.
            let split_min =
                if n > 16 || (self.verify_panels && t0.uni_e.len() >= nt && n <= exp_vl_max) {
                    MAX_BATCH_ROWS + 1
                } else if t0.uni_e.len() < nt * 2 {
                    5
                } else {
                    exp_vl_max + 1
                };
            let mut bcnt = [0usize; MAX_BATCH_ROWS + 1];
            for &e in &t0.uni_e {
                let c = t0.route_lanes[e as usize].count_ones() as usize;
                bcnt[c] += if c >= split_min && nt > 1 { 2 } else { 1 };
            }
            let mut total = 0usize;
            let mut boff = [0usize; MAX_BATCH_ROWS + 1];
            for c in (1..=n).rev() {
                boff[c] = total;
                total += bcnt[c];
            }
            t0.moe_tasks.resize(total, (0, 0));
            for &e in &t0.uni_e {
                let c = t0.route_lanes[e as usize].count_ones() as usize;
                let pos = boff[c];
                if c >= split_min && nt > 1 {
                    t0.moe_tasks[pos] = (e, 1);
                    t0.moe_tasks[pos + 1] = (e, 2);
                    boff[c] = pos + 2;
                } else {
                    t0.moe_tasks[pos] = (e, 0);
                    boff[c] = pos + 1;
                }
            }
        } else {
            let (t0, rest) = tss.split_at_mut(1);
            let t0 = &mut t0[0];
            t0.moe_tasks.clear();
            for ln in 0..n {
                let k_ln = if ln == 0 {
                    t0.k_eff
                } else {
                    rest[ln - 1].k_eff
                };
                for j in 0..k_ln {
                    let e = if ln == 0 {
                        t0.ids[j]
                    } else {
                        rest[ln - 1].ids[j]
                    } as u32;
                    if let Some(entry) = t0.moe_tasks.iter_mut().find(|x| x.0 == e) {
                        entry.1 += 1;
                    } else {
                        t0.moe_tasks.push((e, 1));
                    }
                }
            }
            t0.moe_tasks.sort_by_key(|a| std::cmp::Reverse(a.1));
            let lt_m = self.layer(l).moe();
            let (wg_m, wu_m, wd_m) = (
                self.w(lt_m.gate_exps),
                self.w(lt_m.up_exps),
                self.w(lt_m.down_exps),
            );
            let exp_vl_max =
                if self.dec_vl & VL_MV != 0 && !wg_m.is_f32() && !wu_m.is_f32() && !wd_m.is_f32() {
                    kernels_sys::vl_max_lanes_for(wg_m.qtype())
                        .min(kernels_sys::vl_max_lanes_for(wu_m.qtype()))
                        .min(kernels_sys::vl_max_lanes_for(wd_m.qtype()))
                } else {
                    kernels_sys::VL_MAX_LANES
                };
            let split_min = if n > 16 {
                MAX_BATCH_ROWS + 1
            } else if t0.moe_tasks.len() < nt * 2 {
                5
            } else {
                exp_vl_max + 1
            };
            let mut expanded = Vec::with_capacity(t0.moe_tasks.len() * 2);
            for &(e, c) in &t0.moe_tasks {
                if (c as usize) >= split_min && nt > 1 {
                    expanded.push((e, 1));
                    expanded.push((e, 2));
                } else {
                    expanded.push((e, 0));
                }
            }
            t0.moe_tasks = expanded;
        }
        // Each worker builds the same ordered list. Stripe the reads across
        // workers and skip the second half of split experts. No extra barrier.
        #[cfg(target_os = "linux")]
        if streaming && store.is_none() {
            for &(expert, half) in tss[0].moe_tasks.iter().skip(tid).step_by(nt) {
                if half != 2 {
                    self.hint_routed_expert(l, expert as usize);
                }
            }
        }
        let n_exp = tss[0].moe_tasks.len();
        let ng = ne / 8;
        let sh_chunks = (nt * 2).min(ne / 32).max(8).min(ng).max(1);
        let run_expert = |tss: &mut [ThreadState], task: usize| {
            let (e, half) = tss[0].moe_tasks[task];
            let mut users = [(0usize, 0usize); MAX_BATCH_ROWS];
            let nu = Self::expert_users(tss, e, &mut users);
            let slice = match half {
                1 => &users[..nu / 2],
                2 => &users[nu / 2..nu],
                _ => &users[..nu],
            };
            self.moe_fused_one_expert(tss, l, e as usize, slice, store);
        };
        if let Some(p) = placement {
            let tickets = cluster::Tickets::new(&tss[0].moe_tasks, p);
            let steal = self
                .cluster_steal
                .unwrap_or_else(|| n_exp != 16 || tss.iter().any(|ts| ts.k_eff != 16));
            tickets.drain(
                &self.moe_cluster_next[..p.n_l2_clusters],
                p.cid(tid),
                steal,
                |i| {
                    run_expert(tss, i);
                    if tss[0].moe_tasks[i].1 == 1 {
                        run_expert(tss, i + 1);
                    }
                },
            );
        }
        let total_tasks = n_exp + sh_chunks;
        loop {
            let task =
                self.moe_next.fetch_add(1, Relaxed) + if placement.is_some() { n_exp } else { 0 };
            if task >= total_tasks {
                break;
            }
            if task < n_exp {
                run_expert(tss, task);
            } else {
                let ci = task - n_exp;
                let r0 = (ng * ci / sh_chunks) * 8;
                let r1 = (ng * (ci + 1) / sh_chunks) * 8;
                self.moe_fused_shexp_chunk(tss, l, r0..r1, &mut sh_quantized, nt);
            }
        }
        n
    }

    /// Deterministic slot-order reduction of `self.scratch.epart` + `self.scratch.x1` directly into `ts.xin`
    /// (bit-identical to `moe_down`'s sequential reduction + `layer_entry`/`head` copy, with
    /// zero extra barrier).
    fn moe_reduce_into_xin(
        &self,
        tss: &mut [ThreadState],
        l: usize,
        tid: usize,
        lane_offset: usize,
        norm: Option<Tid>,
    ) {
        let norm = norm.filter(|_| {
            tss.len() <= 16
                && !self.plan.desc.inter_loop_norm_after(l)
                && self.moe_union_budget == 0
        });
        let d = &self.plan.desc;
        let ne = d.n_embd;
        let k = d.n_expert_used;
        let stride = expert_stride(ne);
        let has_sh_gate = self.layer(l).moe().shexp_gate.is_some();
        let tap_slot = if tid == 0 {
            self.hidden_tap.slot(l)
        } else {
            None
        };
        for (ln, ts) in tss.iter_mut().enumerate() {
            // SAFETY: epart[ln][0..(k+1)*stride] complete (MoeFused barrier); x1 read-only here.
            let ep = unsafe {
                std::slice::from_raw_parts(self.scratch.epart.ptr_at(ln, 0), (k + 1) * stride)
            };
            let x1 = unsafe { std::slice::from_raw_parts(self.scratch.x1.ptr_at(ln, 0), ne) };
            let private = ts.private_x1;
            let sg = ts.sh_gate;
            let k_eff = ts.k_eff;
            if let Some(id) = norm {
                assert!(kernels_sys::minicpm5::reduce(
                    ep,
                    stride,
                    tid == 0 && id == self.plan.out_norm,
                    (!private).then_some(x1),
                    &ts.w[..k_eff],
                    if has_sh_gate { sg } else { 1. },
                    self.w(id).f32_slice(),
                    &mut ts.acts.q8k,
                    &mut ts.xin,
                    &mut ts.xn,
                    d.rms_eps
                ));
                ts.acts.ok = [true, false];
                ts.acts.packed_norm = Some(id);
            } else {
                let w0 = ts.w[0];
                // Strip-mine in 64-float L1 tiles (256 B) so `ts.xin` is written ONCE instead of
                // `k_eff + 2` times while keeping exact sequential slot-order FP32 accumulation.
                const STRIP: usize = 64;
                let mut acc = [0.0f32; STRIP];
                let mut base = 0usize;
                while base < ne {
                    let len = STRIP.min(ne - base);
                    let e0 = &ep[base..base + len];
                    for i in 0..len {
                        acc[i] = if w0 == 0. && self.moe_union_budget > 0 {
                            0.
                        } else {
                            e0[i] * w0
                        };
                    }
                    for j in 1..k_eff {
                        let wj = ts.w[j];
                        if wj == 0. && self.moe_union_budget > 0 {
                            continue;
                        }
                        let ej = &ep[j * stride + base..j * stride + base + len];
                        for i in 0..len {
                            acc[i] += ej[i] * wj;
                        }
                    }
                    let esh = &ep[k * stride + base..k * stride + base + len];
                    let x1s = &x1[base..base + len];
                    let dst = &mut ts.xin[base..base + len];
                    if has_sh_gate {
                        for i in 0..len {
                            dst[i] = (acc[i] + esh[i] * sg) + if private { dst[i] } else { x1s[i] };
                        }
                    } else {
                        for i in 0..len {
                            dst[i] = (acc[i] + esh[i]) + if private { dst[i] } else { x1s[i] };
                        }
                    }
                    base += len;
                }
            }
            if let Some(slot) = tap_slot {
                // SAFETY: tid == 0 is the sole writer for (ln + lane_offset, slot) across the team.
                unsafe {
                    self.hidden_tap
                        .write_lane_rows(ln + lane_offset, slot, 0, &ts.xin[..ne])
                };
            }
            if d.inter_loop_norm_after(l) {
                let w = self.w(self.plan.out_norm).f32_slice();
                ops::rms_norm_mul(&ts.xin[..ne], w, &mut ts.tmp[..ne], d.rms_eps);
                ts.xin[..ne].copy_from_slice(&ts.tmp[..ne]);
            }
        }
    }

    fn moe_gate_up(
        &self,
        tss: &mut [ThreadState],
        l: usize,
        tid: usize,
        nt: usize,
        units: Range<usize>,
        run: &Run,
    ) -> usize {
        let d = &self.plan.desc;
        let lt = self.layer(l).moe();
        let width = self.route_run(tss, l, run, tid);
        let tss = &mut tss[..width];
        if tid == 0 {
            if let Some(ms) = run.multi_slot {
                ms.observe_routes(tss, l);
            }
        }
        let n = self.maybe_drop_lanes(run, tss, l, tid);
        let tss = &mut tss[..n];
        if self.trace.is_some() && tid == 0 {
            let ts = &tss[0];
            self.tr("ffn_moe_probs", Some(l), d.n_expert, 0, &ts.probs.clone());
            let ids: Vec<f32> = ts.ids.iter().map(|&i| i as f32).collect();
            self.tr("ffn_moe_topk", Some(l), d.n_expert_used, 0, &ids);
            self.tr(
                "ffn_moe_weights_norm",
                Some(l),
                d.n_expert_used,
                0,
                &ts.w.clone(),
            );
        }
        let bpe = d.ff_exp / QK_K;
        let (wg, wu) = (*self.w(lt.gate_exps), *self.w(lt.up_exps));
        let down_at = self.w(lt.down_exps).qtype().act();
        let hq_blk = down_at.bytes(QK_K);
        // units: (expert, 256-row block). One lane: the plan's slot-major units. Several
        // lanes: the union of the lanes' experts (lane-major first use), split evenly; each
        // unit runs for every lane that routed to that expert, while its rows are in cache.
        if n > 1 {
            Self::route_union(tss, d.n_expert);
            let t0 = &mut tss[0];
            t0.uni_u.clear();
            for &e in &t0.uni_e {
                for b in 0..bpe {
                    t0.uni_u.push((e, b as u32));
                }
            }
        }
        let n_units = if n == 1 {
            tss[0].k_eff * bpe
        } else {
            tss[0].uni_u.len()
        };
        // same ranges as plan::split(n_units, nt)[tid], without the allocation
        let my = if n == 1 && tss[0].k_eff == d.n_expert_used {
            units.clone()
        } else {
            n_units * tid / nt..n_units * (tid + 1) / nt
        };
        for u in my {
            let mut users = [(0usize, 0usize); MAX_BATCH_ROWS];
            let nu;
            let (e, b) = if n == 1 {
                let (j, b) = (u / bpe, u % bpe);
                users[0] = (0, j);
                nu = 1;
                (tss[0].ids[j] as u32, b)
            } else {
                let (e, b) = tss[0].uni_u[u];
                nu = Self::expert_users(tss, e, &mut users);
                (e, b as usize)
            };
            let users = &users[..nu];
            let rows = b * QK_K..(b + 1) * QK_K;
            let mut og = [std::ptr::null_mut(); MAX_BATCH_ROWS];
            let mut ou = [std::ptr::null_mut(); MAX_BATCH_ROWS];
            let mut xs = [std::ptr::null(); MAX_BATCH_ROWS];
            let mut ag = [std::ptr::null(); MAX_BATCH_ROWS];
            let mut au = [std::ptr::null(); MAX_BATCH_ROWS];
            for (i, &(ln, _)) in users.iter().enumerate() {
                let ts = &mut tss[ln];
                ag[i] = if wg.is_f32() {
                    std::ptr::null()
                } else {
                    ts.acts.get(wg.qtype(), &ts.xn)
                };
                au[i] = if wu.is_f32() {
                    std::ptr::null()
                } else {
                    ts.acts.get(wu.qtype(), &ts.xn)
                };
                xs[i] = ts.xn.as_ptr();
                og[i] = ts.g.as_mut_ptr();
                ou[i] = ts.u.as_mut_ptr();
            }
            self.mv_lanes(
                &wg,
                e as usize,
                rows.clone(),
                nu,
                &og[..nu],
                &xs[..nu],
                &ag[..nu],
            );
            self.mv_lanes(
                &wu,
                e as usize,
                rows.clone(),
                nu,
                &ou[..nu],
                &xs[..nu],
                &au[..nu],
            );
            for &(ln, j) in users {
                let ts = &mut tss[ln];
                let off = j * d.ff_exp + b * QK_K;
                // SAFETY: unit (lane, j, b) owns h[off..off+256] and its activation block.
                let hb = unsafe { self.scratch.h.at(ln, off..off + QK_K) };
                let qoff = (j * bpe + b) * hq_blk;
                // SAFETY: as above.
                let qb = unsafe { self.scratch.hq.at(ln, qoff..qoff + hq_blk) };
                if !(self.only_q8k(self.w(lt.down_exps))
                    && kernels_sys::wave5::gate(&ts.g[..QK_K], &ts.u[..QK_K], qb, &mut ts.moe_h))
                {
                    ops::swiglu(&ts.g[..QK_K], &ts.u[..QK_K], hb);
                    quantize_act(down_at, hb, qb);
                }
            }
        }
        if self.shared_packed(l, nt) {
            return n;
        }
        // quantise the shared expert's h blocks (complete since the MoeRouter barrier)
        let sh_at = self.w(lt.down_shexp).qtype().act();
        let hsh_blk = sh_at.bytes(QK_K);
        for b in 0..d.ff_shexp / QK_K {
            if nt - 1 - (b % nt) == tid {
                for ln in 0..n {
                    // SAFETY: h_shared read-only here; block b's activation is owned by this thread.
                    let hs = unsafe { self.scratch.hsh.at(ln, b * QK_K..(b + 1) * QK_K) };
                    let qb = unsafe { self.scratch.hsh_q.at(ln, b * hsh_blk..(b + 1) * hsh_blk) };
                    quantize_act(sh_at, hs, qb);
                }
            }
        }
        n
    }

    #[expect(clippy::needless_range_loop)]
    fn moe_down(&self, tss: &mut [ThreadState], l: usize, rows: Range<usize>, lane_offset: usize) {
        let d = &self.plan.desc;
        let lt = self.layer(l).moe();
        let k = d.n_expert_used;
        let nr = rows.len();
        let n = tss.len();
        if nr == 0 {
            return;
        }
        let wd = *self.w(lt.down_exps);
        let bpe = d.ff_exp / QK_K;
        let hq_blk = wd.qtype().act().bytes(QK_K);
        let nulls = [std::ptr::null(); MAX_BATCH_ROWS];
        if n == 1 {
            let ts = &mut tss[0];
            let k_eff = ts.k_eff;
            for j in 0..k_eff {
                let e = ts.ids[j] as usize;
                let act = self.scratch.hq.ptr_at(0, j * bpe * hq_blk) as *const u8;
                let out = ts.dtmp[j * d.n_embd..].as_mut_ptr();
                // SAFETY: h activations complete (MoeGateUp barrier); see mv().
                self.prof_w(&wd, rows.len());
                self.mv(&wd, e, rows.clone(), out, std::ptr::null(), act);
            }
        } else {
            for x in 0..tss[0].uni_e.len() {
                let e = tss[0].uni_e[x];
                let mut outs = [std::ptr::null_mut(); MAX_BATCH_ROWS];
                let mut acts = [std::ptr::null(); MAX_BATCH_ROWS];
                let mut nu = 0;
                for ln in 0..n {
                    if let Some(j) = Self::slot_of(&tss[ln], e) {
                        outs[nu] = tss[ln].dtmp[j * d.n_embd..].as_mut_ptr();
                        acts[nu] = self.scratch.hq.ptr_at(ln, j * bpe * hq_blk) as *const u8;
                        nu += 1;
                    }
                }
                self.mv_lanes(
                    &wd,
                    e as usize,
                    rows.clone(),
                    nu,
                    &outs[..nu],
                    &nulls[..nu],
                    &acts[..nu],
                );
            }
        }
        if d.ff_shexp != 0 {
            let wsd = *self.w(lt.down_shexp);
            let mut outs = [std::ptr::null_mut(); MAX_BATCH_ROWS];
            let mut acts = [std::ptr::null(); MAX_BATCH_ROWS];
            for (ln, ts) in tss.iter_mut().enumerate() {
                outs[ln] = ts.dtmp[k * d.n_embd..].as_mut_ptr();
                acts[ln] = self.scratch.hsh_q.ptr_at(ln, 0) as *const u8;
            }
            self.mv_lanes(
                &wsd,
                0,
                rows.clone(),
                n,
                &outs[..n],
                &nulls[..n],
                &acts[..n],
            );
        }
        for (ln, ts) in tss.iter_mut().enumerate() {
            // SAFETY: x1 read-only in this phase; this thread owns rows of x2.
            let x1 = unsafe { self.scratch.x1.at(ln, rows.clone()) };
            let x2 = unsafe { self.scratch.x2.at(ln, rows.clone()) };
            let sg = ts.sh_gate;
            let k_eff = ts.k_eff;
            for i in 0..nr {
                // ffn_moe_weighted (experts * weights) then the sequential ggml_add chain
                let mut m = if ts.w[0] == 0. && self.moe_union_budget > 0 {
                    0.
                } else {
                    ts.dtmp[i] * ts.w[0]
                };
                for j in 1..k_eff {
                    if ts.w[j] == 0. && self.moe_union_budget > 0 {
                        continue;
                    }
                    let p = ts.dtmp[j * d.n_embd + i] * ts.w[j];
                    m += p;
                }
                let s = if d.ff_shexp == 0 {
                    0.
                } else if lt.shexp_gate.is_some() {
                    ts.dtmp[k * d.n_embd + i] * sg
                } else {
                    ts.dtmp[k * d.n_embd + i]
                }; // ffn_shexp (gated or un-gated)
                let f = m + s; // ffn_out
                x2[i] = f + x1[i]; // post_moe / l_out
            }
            if let Some(slot) = self.hidden_tap.slot(l) {
                // SAFETY: this thread owns `rows` of lane `ln + lane_offset` in this phase.
                unsafe {
                    self.hidden_tap
                        .write_lane_rows(ln + lane_offset, slot, rows.start, x2)
                };
            }
            if self.trace.is_some() {
                let mut moe = vec![0f32; nr];
                let mut sh = vec![0f32; nr];
                let mut fo = vec![0f32; nr];
                for i in 0..nr {
                    let mut m = if ts.w[0] == 0. && self.moe_union_budget > 0 {
                        0.
                    } else {
                        ts.dtmp[i] * ts.w[0]
                    };
                    for j in 1..k_eff {
                        m += ts.dtmp[j * d.n_embd + i] * ts.w[j];
                    }
                    moe[i] = m;
                    sh[i] = ts.dtmp[k * d.n_embd + i];
                    fo[i] = m + sh[i] * sg;
                }
                self.tr("ffn_moe_out", Some(l), d.n_embd, rows.start, &moe);
                self.tr("ffn_shexp", Some(l), d.n_embd, rows.start, &sh);
                self.tr("ffn_out", Some(l), d.n_embd, rows.start, &fo);
                self.tr("l_out", Some(l), d.n_embd, rows.start, x2);
            }
        }
    }

    /// xn = post-attention norm of x1 for every lane (redundant on every thread).
    #[inline]
    fn post_norm(&self, tss: &mut [ThreadState], l: usize, tid: usize) {
        let d = &self.plan.desc;
        let wid = self.layer(l).post_norm;
        let private = self.cpm5_post(l, tss.len());
        for ts in tss.iter_mut() {
            ts.private_x1 = private;
        }
        if private {
            for (ln, ts) in tss.iter_mut().enumerate() {
                // SAFETY: all projection rows published at the mixer barrier.
                let projection =
                    unsafe { std::slice::from_raw_parts(self.scratch.x1.ptr_at(ln, 0), d.n_embd) };
                assert!(kernels_sys::minicpm5::residual(
                    &mut ts.xin,
                    Some(projection),
                    self.w(wid).f32_slice(),
                    &mut ts.acts.q8k,
                    &mut ts.xn,
                    d.rms_eps
                ));
                ts.acts.ok = [true, false];
            }
            return;
        }
        if self.defer_dense_add(l, tss.len()) {
            let Ffn::Dense(f) = &self.layer(l).ffn else {
                unreachable!()
            };
            self.wave5_norm(tss, wid, true, [f.gate, f.up, f.down]);
            return;
        }
        let fused = self.fast_up(l, tss.len()).is_none()
            && matches!(&self.layer(l).ffn, Ffn::Dense(f)
            if self.only_q8k(self.w(f.gate)) && self.only_q8k(self.w(f.up)));
        let done = if fused {
            self.norm_lanes(tss, wid, true)
        } else {
            0
        };
        for (ln, ts) in tss.iter_mut().enumerate().skip(done) {
            // SAFETY: x1 complete (mixer barrier); read-only until the next mixer phase.
            let x1 = unsafe { self.scratch.x1.at(ln, 0..d.n_embd) };
            if fused {
                self.norm_q8k(ts, Some(x1), wid);
            } else {
                self.norm(ts, Some(x1), wid);
            }
        }
        if tid == 0 && self.trace.is_some() {
            self.tr("attn_post_norm", Some(l), d.n_embd, 0, &tss[0].xn.clone());
        }
    }

    // ---------------------------------------------------------------- dense FFN

    /// Dense FFN, part 1: gate/up rows `rows` (whole 256-row blocks) of every lane, h =
    /// silu(gate) * up into `hsh`, then this thread's h blocks quantised for the down projection
    /// (llama.cpp: ggml_swiglu_split, then the down mul_mat's from_float). The same kernels as
    /// the MoE shared expert, without the router and the sigmoid gate.
    fn dense_gate_up(&self, tss: &mut [ThreadState], l: usize, tid: usize, rows: Range<usize>) {
        self.post_norm(tss, l, tid);
        for tile in self
            .tiles
            .ranges(&self.tiles.gate, self.plan.desc.ff_dense, rows, QK_K)
        {
            self.dense_gate_tile(tss, l, tile);
        }
    }

    #[expect(clippy::chunks_exact_to_as_chunks)]
    fn dense_gate_tile(&self, tss: &mut [ThreadState], l: usize, rows: Range<usize>) {
        if rows.is_empty() {
            return;
        }
        let Ffn::Dense(f) = &self.layer(l).ffn else {
            panic!("dense FFN phase on a MoE layer")
        };
        let (wg, wu) = (*self.w(f.gate), *self.w(f.up));
        let n = rows.len();
        let overlay = self.fast_up(l, tss.len());
        if let (None, Some(sidecar)) = (&overlay, &self.ws.sidecar) {
            let lanes = tss.len();
            if self.only_q8k(&wg)
                && self.only_q8k(&wu)
                && self.only_q8k(self.w(f.down))
                && wg.k == 2048
                && wu.k == 2048
                && wg.qtype() == wu.qtype()
                && matches!((wg.qtype(), lanes), (QType::Q6K, 1) | (QType::Q4K, 2))
            {
                let mut acts: [&[u8]; 2] = [&[], &[]];
                let mut dst: [&mut [f32]; 2] = [&mut [], &mut []];
                for (ln, ts) in tss.iter_mut().enumerate() {
                    ts.acts.get(wg.qtype(), &ts.xn);
                    acts[ln] = &ts.acts.q8k[..8 * 292];
                    // SAFETY: the phase assigns disjoint row ranges and
                    // each lane has its own intermediate and packed buffers.
                    dst[ln] = unsafe { self.scratch.hsh.at(ln, rows.clone()) };
                }
                if sidecar.gate_up(&wg, &wu, rows.clone(), &acts[..lanes], &mut dst[..lanes]) {
                    self.prof_w(&wg, n);
                    self.prof_w(&wu, n);
                    let at = ActType::Q8K;
                    for (ln, h) in dst[..lanes].iter().enumerate() {
                        // SAFETY: same ownership as h, in whole Q8_K blocks.
                        let q = unsafe {
                            self.scratch
                                .hsh_q
                                .at(ln, at.bytes(rows.start)..at.bytes(rows.end))
                        };
                        quantize_act(at, h, q);
                    }
                    return;
                }
            }
        }
        let supported =
            (1..=16).contains(&tss.len()) && rows.start.is_multiple_of(16) && n.is_multiple_of(16);
        if overlay.is_some() && !supported {
            fitq::counters::record_fallback();
        }
        if let Some(up) = overlay.filter(|_| supported) {
            self.mv_xn_lanes(tss, &wg, 0, rows.clone(), |_, ts| ts.g.as_mut_ptr());
            let mut scratch = std::mem::take(&mut tss[0].dense_fitq);
            match scratch.project(&up, rows.start, n, tss.iter().map(|ts| ts.xn.as_slice())) {
                Err(_) => {
                    fitq::counters::record_fallback();
                    self.mv_xn_lanes(tss, &wu, 0, rows.clone(), |_, ts| ts.u.as_mut_ptr());
                }
                Ok(output) => {
                    for (ts, y) in tss.iter_mut().zip(output.chunks_exact(n)) {
                        ts.u[..n].copy_from_slice(y)
                    }
                }
            }
            tss[0].dense_fitq = scratch;
        } else {
            self.mv_xn_pair(
                tss,
                &wg,
                &wu,
                rows.clone(),
                |_, ts| ts.g.as_mut_ptr(),
                |_, ts| ts.u.as_mut_ptr(),
            );
        }
        let at = self.w(f.down).qtype().act();
        let blk = at.bytes(QK_K);
        for (ln, ts) in tss.iter_mut().enumerate() {
            // SAFETY: this thread owns h rows `rows` and their activation blocks.
            let h = unsafe { self.scratch.hsh.at(ln, rows.clone()) };
            let (b0, b1) = (rows.start / QK_K, rows.end / QK_K);
            let q = unsafe { self.scratch.hsh_q.at(ln, b0 * blk..b1 * blk) };
            if !self.plan.desc.is_gemma()
                && self.only_q8k(self.w(f.down))
                && kernels_sys::wave5::gate(&ts.g[..n], &ts.u[..n], q, h)
            {
                continue;
            }
            self.plan.desc.activate(&ts.g[..n], &ts.u[..n], h);
            for (hb, qb) in h.chunks_exact(QK_K).zip(q.chunks_exact_mut(blk)) {
                quantize_act(at, hb, qb);
            }
            if ln == 0 && self.trace.is_some() {
                self.tr(
                    "ffn_swiglu",
                    Some(l),
                    self.plan.desc.ff_dense,
                    rows.start,
                    h,
                );
            }
        }
    }

    /// Dense FFN, part 2: down rows `rows` of every lane, plus the residual into x2.
    fn dense_down(
        &self,
        tss: &mut [ThreadState],
        l: usize,
        rows: Range<usize>,
        lane_offset: usize,
    ) {
        let d = &self.plan.desc;
        let nr = rows.len();
        let n = tss.len();
        if nr == 0 {
            return;
        }
        let Ffn::Dense(f) = &self.layer(l).ffn else {
            panic!("dense FFN phase on a MoE layer")
        };
        let wd = *self.w(f.down);
        let nulls = [std::ptr::null(); MAX_BATCH_ROWS];
        let mut outs = [std::ptr::null_mut(); MAX_BATCH_ROWS];
        let mut acts = [std::ptr::null(); MAX_BATCH_ROWS];
        for (ln, ts) in tss.iter_mut().enumerate() {
            outs[ln] = ts.dtmp.as_mut_ptr();
            // SAFETY: the h activations are complete (DenseGateUp barrier) and read-only here.
            acts[ln] = self.scratch.hsh_q.ptr_at(ln, 0) as *const u8;
        }
        self.mv_lanes(&wd, 0, rows.clone(), n, &outs[..n], &nulls[..n], &acts[..n]);
        for (ln, ts) in tss.iter_mut().enumerate() {
            // SAFETY: x1 read-only in this phase; this thread owns rows of x2.
            let x1 = if self.defer_dense_add(l, n) {
                &ts.xin[rows.clone()]
            } else {
                unsafe { &*self.scratch.x1.at(ln, rows.clone()) }
            };
            let x2 = unsafe { self.scratch.x2.at(ln, rows.clone()) };
            for i in 0..nr {
                x2[i] = if self
                    .plan
                    .residual_norms
                    .get(l)
                    .is_some_and(|r| r[1].is_some())
                {
                    ts.dtmp[i]
                } else {
                    ts.dtmp[i] + x1[i]
                }; // ffn_out + residual (l_out)
            }
            if let Some(slot) = self.hidden_tap.slot(l) {
                // SAFETY: this thread owns `rows` of lane `ln + lane_offset` in this phase.
                unsafe {
                    self.hidden_tap
                        .write_lane_rows(ln + lane_offset, slot, rows.start, x2)
                };
            }
            if self.trace.is_some() {
                self.tr("ffn_out", Some(l), d.n_embd, rows.start, &ts.dtmp[..nr]);
                self.tr("l_out", Some(l), d.n_embd, rows.start, x2);
            }
        }
    }

    // ---------------------------------------------------------------- head

    /// Compute exact Wave-B entry probability for splitting `active` lanes at causal prefix
    /// `0..wave_a`: sums `surv[ln]` over all lanes `ln >= wave_a` whose parent is `< wave_a`.
    #[inline]
    fn two_wave_head_entry_prob(
        active: usize,
        surv: &[f32],
        parents: Option<&[i32]>,
        wave_a: usize,
    ) -> f32 {
        surv.iter()
            .enumerate()
            .skip(wave_a)
            .take(active.saturating_sub(wave_a))
            .filter(|&(ln, _)| {
                let parent = match parents {
                    Some(p) => p[ln],
                    None => (ln - 1) as i32,
                };
                parent >= 0 && (parent as usize) < wave_a
            })
            .map(|(_, &p)| p)
            .sum()
    }

    /// **v0.5.17 Tightened Two-Wave Conditional `Head`** split selector (`T = 5..16`):
    /// 1. Scans tightened prefixes `w in 2..=min(6, active - 1)`: picks the smallest `w` whose
    ///    Wave-B entry probability is `<= 0.25`. On linear chains (`entry_prob(w) == surv[w]`),
    ///    this tightens `wave_a` to `min(6, first_low_prob_lane).max(2)` whenever `surv[lane] <= 0.25`.
    /// 2. If `surv[0..=6]` stay high (wide copy edits / medium-survival trees) and
    ///    `active > VL_MAX_LANES`, falls back to wide `wave_a = VL_MAX_LANES` (8) when
    ///    `entry_prob(8) <= 0.35`.
    /// 3. Otherwise (high survival past lane 8), returns `None` (single-wave `Head`, 1 DRAM pass).
    pub(crate) fn choose_two_wave_head_split(
        active: usize,
        surv: &[f32],
        parents: Option<&[i32]>,
    ) -> Option<usize> {
        if active < 5 || surv.len() < active {
            return None;
        }
        let tight_hi = 6usize.min(active - 1);
        for w in 2..=tight_hi {
            if Self::two_wave_head_entry_prob(active, surv, parents, w) <= 0.25 {
                return Some(w);
            }
        }
        if active > kernels_sys::VL_MAX_LANES
            && Self::two_wave_head_entry_prob(active, surv, parents, kernels_sys::VL_MAX_LANES)
                <= 0.35
        {
            return Some(kernels_sys::VL_MAX_LANES);
        }
        None
    }

    /// Two-Wave Conditional `Head` for `T = 5..16` (`verify_with_survivals`):
    /// - Tightened low-survival prefix `wave_a in 2..=min(6, active - 1)` when `entry_prob <= 0.25`.
    /// - Wide fallback `wave_a = VL_MAX_LANES` (8) for `T = 9..16` when `surv[0..=6]` stay high
    ///   and `entry_prob(8) <= 0.35`.
    /// - Single-wave `Head` when survival stays high (copy edits), reading `output.weight` once.
    ///   100% bit-exact: Wave B always runs whenever the verified path crosses into `wave_a..active`.
    #[allow(clippy::too_many_arguments)]
    fn head_dispatch(
        &self,
        ctx: &mut Ctx,
        run: &Run<'_>,
        tss: &mut [ThreadState],
        tid: usize,
        rows: Range<usize>,
        mask: u32,
        active: usize,
        xin_ready: bool,
    ) {
        if active > MAX_LANES {
            // A packed batch evaluates every row. No tree masks, candidate
            // relaxation or conditional head waves cross sequence boundaries.
            assert!(run.multi_slot.is_some() && self.head_rows.is_empty());
            let w = self.w(self.plan.output);
            let ne = self.plan.desc.n_embd;
            for (ln, ts) in tss.iter_mut().enumerate() {
                if !xin_ready {
                    // SAFETY: last layer complete, thread-local destination.
                    ts.xin
                        .copy_from_slice(unsafe { self.scratch.x2.at(ln, 0..ne) });
                }
                self.norm(ts, None, run.head_norm);
                if tid == 0 {
                    // SAFETY: only worker zero publishes hidden rows.
                    unsafe { self.scratch.hout.at(ln, 0..ne).copy_from_slice(&ts.xn) };
                }
            }
            let mut best = [(f32::NEG_INFINITY, u32::MAX); MAX_BATCH_ROWS];
            let mut second = best;
            for start in (rows.clone()).step_by(self.plan.head_chunk) {
                let end = (start + self.plan.head_chunk).min(rows.end);
                self.mv_xn_lanes(tss, w, 0, start..end, |_, ts| ts.tmp.as_mut_ptr());
                for (ln, ts) in tss.iter().enumerate() {
                    let slice = &ts.tmp[..end - start];
                    head_top2(slice, start, &mut best[ln], &mut second[ln]);
                    if self.cfg.logits {
                        // SAFETY: each worker owns a disjoint vocabulary range.
                        unsafe {
                            self.scratch
                                .logits
                                .at(ln, start..end)
                                .copy_from_slice(slice)
                        };
                    }
                }
            }
            for ln in 0..active {
                // SAFETY: disjoint per-worker slots, gathered after dispatch.
                unsafe {
                    self.scratch
                        .argmax
                        .at(ln, tid * 16..tid * 16 + 2)
                        .copy_from_slice(&[best[ln], second[ln]])
                };
            }
            return;
        }
        if mask == lanes_mask(active) && self.witness_enabled(run, active) {
            // Every worker has captured the original trunk width before
            // the barrier. Only the head may shrink it from here on.
            if cfg!(target_os = "linux")
                && run.tree.is_none()
                && active <= 16
                && self.head_rows.is_empty()
            {
                if tid == 0 {
                    self.linear_thresholds(run, &mut tss[..active], xin_ready);
                }
                self.ibar(ctx);
                self.head(
                    run,
                    tss,
                    tid,
                    rows,
                    mask,
                    run.head_norm,
                    false,
                    xin_ready,
                    HeadScan::LinearDrop,
                );
                return;
            }
            if tid == 0 {
                let live = self.witness_mask(run, &mut tss[..active], xin_ready);
                self.head_live.store(live, Release);
            }
            self.ibar(ctx);
            let live = self.head_live.load(Acquire);
            if live != mask {
                if tid == 0 {
                    run.active_lanes
                        .store((32 - live.leading_zeros()) as usize, Release);
                }
                self.head(
                    run,
                    tss,
                    tid,
                    rows,
                    live,
                    run.head_norm,
                    false,
                    xin_ready,
                    HeadScan::Masked,
                );
                return;
            }
        }
        let parents = run.tree.as_ref().map(|s| &s.parents[..active]);
        let wave_a_opt = if !run.mtp && run.lane_offset == 0 {
            run.survivals
                .and_then(|surv| Self::choose_two_wave_head_split(active, surv, parents))
        } else {
            None
        };
        let (wave_a_lanes, wave_a_mask, wave_b_mask, use_two_wave) = match wave_a_opt {
            Some(w) if w < active => {
                let wave_a_bits = lanes_mask(w);
                let wam = mask & wave_a_bits;
                let wbm = mask & !wave_a_bits;
                (w, wam, wbm, wam == wave_a_bits && wbm != 0)
            }
            _ => (active, mask, 0u32, false),
        };
        if use_two_wave {
            self.head(
                run,
                tss,
                tid,
                rows.clone(),
                wave_a_mask,
                run.head_norm,
                false,
                xin_ready,
                HeadScan::Masked,
            );
            self.ibar(ctx);
            if tid == 0 {
                let mut need_wave_b = false;
                let mut cur = 0usize;
                let relaxed = run.relaxed_head && self.relax_delta > 0.0;
                loop {
                    let (pred_id, pred_val) = if relaxed {
                        self.gather_argmax_val(cur)
                    } else {
                        (self.gather_argmax(cur), 0.0)
                    };
                    let mut next = None;
                    let mut best_relaxed = f32::NEG_INFINITY;
                    for ln in (cur + 1)..active {
                        let parent = match &run.tree {
                            Some(s) => s.parents[ln],
                            None => (ln - 1) as i32,
                        };
                        if parent == cur as i32 {
                            let tok = run.toks[ln];
                            if tok == pred_id {
                                next = Some(ln);
                                break;
                            }
                            if relaxed {
                                if let Some(val) =
                                    self.accepts_child(cur, ln, tok, pred_id, pred_val)
                                {
                                    if val > best_relaxed {
                                        best_relaxed = val;
                                        next = Some(ln);
                                    }
                                }
                            }
                        }
                    }
                    match next {
                        Some(ln) if ln < wave_a_lanes => cur = ln,
                        Some(_) => {
                            need_wave_b = true;
                            break;
                        }
                        None => break,
                    }
                }
                if !need_wave_b {
                    run.active_lanes.store(wave_a_lanes, Release);
                }
            }
            self.ibar(ctx);
            if run.active_lanes.load(Acquire) > wave_a_lanes {
                self.head(
                    run,
                    tss,
                    tid,
                    rows,
                    wave_b_mask,
                    run.head_norm,
                    false,
                    xin_ready,
                    HeadScan::Masked,
                );
            }
        } else {
            self.head(
                run,
                tss,
                tid,
                rows,
                mask,
                run.head_norm,
                run.mtp,
                xin_ready,
                HeadScan::Full,
            );
        }
    }

    /// Build per-thread stack table of child lanes whose proposed token falls inside `rows` and
    /// whose parent lane is active in `mask`. Returns `(hits, n_hits, parent_mask)`.
    #[inline]
    fn build_cand_hits(
        run: &Run<'_>,
        active: usize,
        mask: u32,
        rows: &Range<usize>,
    ) -> ([(u8, u8, usize); MAX_LANES], usize, u32) {
        let mut hits = [(0u8, 0u8, 0usize); MAX_LANES];
        let mut n_hits = 0usize;
        let mut parent_mask = 0u32;
        for child_ln in 1..active {
            let parent = match &run.tree {
                Some(s) => s.parents[child_ln],
                None => (child_ln - 1) as i32,
            };
            if parent >= 0 && (parent as usize) < active && (mask & (1u32 << parent as usize)) != 0
            {
                let tok = run.toks[child_ln] as usize;
                if tok >= rows.start && tok < rows.end {
                    hits[n_hits] = (parent as u8, child_ln as u8, tok);
                    n_hits += 1;
                    parent_mask |= 1u32 << (parent as usize);
                }
            }
        }
        (hits, n_hits, parent_mask)
    }

    /// `mtp`: an MTP draft run; with a restricted draft head (WP-D3b) the rows are that head's
    /// and the argmax maps back through its id list (no logits row: drafts need only the argmax).
    /// In masked waves, only normalize and write `hout`
    /// and `argmax` for lanes whose bit is set in `mask` (preserving the other wave's slots).
    #[allow(clippy::too_many_arguments)]
    fn head(
        &self,
        run: &Run<'_>,
        tss: &mut [ThreadState],
        tid: usize,
        rows: Range<usize>,
        mask: u32,
        norm: Tid,
        mtp: bool,
        xin_ready: bool,
        scan: HeadScan,
    ) {
        let only_mask_lanes = scan == HeadScan::Masked;
        let linear_drop = scan == HeadScan::LinearDrop;
        let d = &self.plan.desc;
        let lane_off = run.lane_offset;
        let draft = if mtp {
            self.mtp.as_ref().and_then(|m| m.w.draft.as_ref())
        } else {
            None
        };
        let w = match draft {
            Some(dh) => dh.w,
            None if mtp => *self.w(self
                .mtp
                .as_ref()
                .unwrap()
                .w
                .output
                .unwrap_or(self.plan.output)),
            None => *self.w(self.plan.output),
        };
        // Thread zero still publishes the full normalized hidden state.
        let fused = tid != 0 && self.only_q8k(&w);
        for (ln, ts) in tss.iter_mut().enumerate() {
            if only_mask_lanes && mask & (1 << ln) == 0 {
                continue;
            }
            if !xin_ready {
                // SAFETY: x2 of the last layer complete (MoeDown/DenseDown barrier).
                ts.xin
                    .copy_from_slice(unsafe { self.scratch.x2.at(ln, 0..d.n_embd) });
            }
            // The fused reducer retains the complete normalized row for worker zero.
            if ts.acts.packed_norm.take() != Some(norm) {
                if fused {
                    self.norm_q8k(ts, None, norm);
                } else {
                    self.norm(ts, None, norm);
                }
            }
            if tid == 0 {
                // SAFETY: thread 0 writes h_nextn; read only between runs.
                unsafe {
                    self.scratch
                        .hout
                        .at(ln + lane_off, 0..d.n_embd)
                        .copy_from_slice(&ts.xn)
                };
            }
        }
        if tid == 0 && self.trace.is_some() && (!only_mask_lanes || mask & 1 != 0) {
            self.tr("result_norm", None, d.n_embd, 0, &tss[0].xn.clone());
        }
        let mut best = [(f32::NEG_INFINITY, u32::MAX); MAX_LANES];
        let mut best2 = [(f32::NEG_INFINITY, u32::MAX); MAX_LANES];
        let (cand_hits, n_cand_hits, cand_parent_mask) = if !linear_drop
            && (self.relax_delta > 0.0 || self.fast_loop1_cascade || run.stop_after_layer.is_some())
            && run.relaxed_head
            && !mtp
            && draft.is_none()
            && tss.len() > 1
        {
            Self::build_cand_hits(run, tss.len(), mask, &rows)
        } else {
            ([(0, 0, 0); MAX_LANES], 0, 0)
        };
        // MiniCPM5 CPU target only. Keep draft heads, traces and every
        // full-logit request on the original exhaustive dispatch.
        #[cfg(feature = "npu-prefill")]
        let alternate = self
            .npu_prefill
            .as_ref()
            .is_some_and(|p| p.cpu_f32_selected(w.ptr, true));
        #[cfg(not(feature = "npu-prefill"))]
        let alternate = false;
        if !mtp && !self.head_rows.is_empty() {
            let g = if w.is_f32() { 1 } else { w.qtype().nr() };
            for (ln, ts) in tss.iter_mut().enumerate() {
                if mask & (1 << ln) == 0 {
                    continue;
                }
                let act = if w.is_f32() {
                    std::ptr::null()
                } else {
                    ts.acts.get(w.qtype(), &ts.xn)
                };
                for r in restricted::panels(&self.head_rows[ln + lane_off], g, rows.clone()) {
                    // SAFETY: panel ranges are disjoint subsets of this worker's head partition.
                    let dst = unsafe { self.scratch.logits.at(ln + lane_off, r.clone()) };
                    self.mv(&w, 0, r, dst.as_mut_ptr(), ts.xn.as_ptr(), act);
                }
                // No argmax consumer: the server masks and samples in vocabulary order.
                // SAFETY: same per-thread slots as the exhaustive head below.
                unsafe {
                    self.scratch
                        .argmax
                        .at(ln + lane_off, tid * 16..tid * 16 + 2)
                        .fill((f32::NEG_INFINITY, u32::MAX));
                }
            }
            return;
        }
        let plane_eligible = !linear_drop
            && !alternate
            && d.arch == "minicpm5_moe"
            && (!self.cfg.logits || self.argmax_scopes.load(Relaxed) != 0)
            && self.trace.is_none()
            && !mtp
            && draft.is_none()
            && w.layout == crate::weights::Layout::Packed(QType::Q6K)
            && w.k == 2048
            && w.rows == 130560
            && !self.ws.streams(&w, self.n_slots)
            && w.n_expert == 1
            && (1..=16).contains(&mask.count_ones())
            // Wide Q6_K won the DSpark sweep. The joint scan is opt-in.
            && (mask.is_power_of_two() || self.dec_vl & VL_HEAD == 0 || kernels_sys::plane_head_joint());
        let plane = plane_eligible
            .then(|| {
                self.planes.get_or_init(|| {
                    // SAFETY: validated packed output spans w.bytes for the lifetime of self.
                    PlaneHead(unsafe {
                        kernels_sys::open_plane_head(w.rows_ptr(0, 0), w.bytes, w.rows as i32)
                    } as usize)
                })
            })
            .filter(|head| head.0 != 0);
        let mut selected = false;
        if let Some(head) = plane.filter(|_| rows.end <= w.rows && rows.len() >= 2) {
            let mut acts = [std::ptr::null(); MAX_LANES];
            let mut dense = [0; MAX_LANES];
            let mut nl = 0;
            for (ln, ts) in tss.iter_mut().enumerate() {
                if mask & (1 << ln) != 0 {
                    dense[ln] = nl;
                    acts[nl] = ts.acts.get(QType::Q6K, &ts.xn);
                    nl += 1;
                }
            }
            let mut hits = [kernels_sys::PlaneHit::default(); 32];
            let mut watch = [kernels_sys::PlaneHit::default(); MAX_LANES];
            let mut parents = [0; MAX_LANES];
            for (j, &(par, _, tok)) in cand_hits[..n_cand_hits].iter().enumerate() {
                watch[j].id = tok as i32;
                parents[j] = dense[par as usize] as i32;
            }
            // Shared thresholds scan each lane separately. Use local top-two
            // lists for the joint assembly scan and merge them at gather.
            // SAFETY: each activation covers eight blocks. Watch and parent
            // arrays have one entry per child. Gather merges all partitions.
            selected = unsafe {
                if nl == 1 {
                    let seed = run
                        .toks
                        .get(mask.trailing_zeros() as usize)
                        .copied()
                        .unwrap_or(u32::MAX);
                    ffi::oxe_plane_top2_seeded(
                        head.0 as *const _,
                        rows.start as i32,
                        rows.end as i32,
                        acts.as_ptr(),
                        hits.as_mut_ptr(),
                        watch.as_mut_ptr(),
                        parents.as_ptr(),
                        n_cand_hits as i32,
                        seed as i32,
                    )
                } else {
                    ffi::oxe_plane_topk(
                        head.0 as *const _,
                        rows.start as i32,
                        rows.end as i32,
                        acts.as_ptr(),
                        nl as i32,
                        2,
                        hits.as_mut_ptr(),
                        watch.as_mut_ptr(),
                        parents.as_ptr(),
                        n_cand_hits as i32,
                    )
                }
            };
            if selected {
                self.prof_w(&w, rows.len());
                for ln in 0..tss.len() {
                    if mask & (1 << ln) != 0 {
                        let i = dense[ln] * 2;
                        best[ln] = (hits[i].score, hits[i].id as u32);
                        best2[ln] = (hits[i + 1].score, hits[i + 1].id as u32);
                    }
                }
                for (j, &(_, child, _)) in cand_hits[..n_cand_hits].iter().enumerate() {
                    self.cand_val[child as usize + lane_off]
                        .store(watch[j].score.to_bits(), Relaxed);
                }
            }
        }
        #[cfg(test)]
        if plane_eligible && rows.len() >= 2 {
            self.plane_partitions[usize::from(selected)].fetch_add(1, Relaxed);
        }
        // Plane partitions have fixed owners. A failed partition must fall back
        // on its own rows, so it cannot join the dynamic head queue.
        if plane.is_none()
            && self.tiles.rows != 0
            && scan == HeadScan::Full
            && !mtp
            && !alternate
            && run.stop_after_layer.is_none()
            && !self.fast_loop1_cascade
            && mask == lanes_mask(tss.len())
            && run.multi_slot.is_none()
        {
            let (tile_hits, n_tile_hits, tile_parent_mask) =
                if self.relax_delta > 0.0 && run.relaxed_head && draft.is_none() && tss.len() > 1 {
                    Self::build_cand_hits(run, tss.len(), mask, &(0..d.n_vocab))
                } else {
                    ([(0, 0, 0); MAX_LANES], 0, 0)
                };
            for tile in self.tiles.ranges(&self.tiles.head, d.n_vocab, 0..0, 8) {
                self.mv_xn_lanes(tss, &w, 0, tile.clone(), |_, ts| ts.tmp.as_mut_ptr());
                for (ln, ts) in tss.iter().enumerate() {
                    let values = &ts.tmp[..tile.len()];
                    head_top2(values, tile.start, &mut best[ln], &mut best2[ln]);
                    if tile_parent_mask & (1u32 << ln) != 0 {
                        for &(par, child_ln, tok) in &tile_hits[..n_tile_hits] {
                            if par as usize == ln && tok >= tile.start && tok < tile.end {
                                self.cand_val[child_ln as usize + lane_off]
                                    .store(values[tok - tile.start].to_bits(), Relaxed);
                            }
                        }
                    }
                    if self.cfg.logits {
                        // SAFETY: each claimed tile is exclusive across workers.
                        unsafe {
                            self.scratch
                                .logits
                                .at(ln + lane_off, tile.clone())
                                .copy_from_slice(values)
                        };
                    }
                }
            }
            selected = true;
        }
        // T=1 unchunked LM-head fast path: eliminates head_chunk=256 fragmentation (36-120x
        // redundant q8_pre hoisting + prefetch stalls per thread) and streams directly into
        // `self.scratch.logits` when enabled (zero copy, 100% bit-identical).
        if !selected && mask != 0 && mask & (mask - 1) == 0 && !rows.is_empty() {
            let ln = mask.trailing_zeros() as usize;
            let ts = &mut tss[ln];
            let act = if w.is_f32() {
                std::ptr::null()
            } else {
                ts.acts.get(w.qtype(), &ts.xn)
            };
            let b = &mut best[ln];
            let b2 = &mut best2[ln];
            if self.cfg.logits && draft.is_none() && self.trace.is_none() {
                self.prof_w(&w, rows.len());
                // SAFETY: this thread owns `logits[ln + lane_off][rows]`; rows are a valid multiple of nr.
                let out_slice = unsafe { self.scratch.logits.at(ln + lane_off, rows.clone()) };
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                let submitted = tid==0 && !mtp && !alternate && rows.len()>=4096 && kernels_sys::metal::forced()
                    // SAFETY: this worker owns the head partition above.
                    && unsafe{metal::lanes(&w,0,rows.clone(),&[act],&[out_slice.as_mut_ptr()])};
                #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
                let submitted = false;
                if !submitted {
                    self.mv(
                        &w,
                        0,
                        rows.clone(),
                        out_slice.as_mut_ptr(),
                        ts.xn.as_ptr(),
                        act,
                    );
                }
                d.cap_logits(out_slice);
                head_top2(out_slice, rows.start, b, b2);
                if cand_parent_mask & (1u32 << ln) != 0 {
                    for &(par, child_ln, tok) in &cand_hits[..n_cand_hits] {
                        if par as usize == ln {
                            self.cand_val[child_ln as usize + lane_off]
                                .store(out_slice[tok - rows.start].to_bits(), Relaxed);
                        }
                    }
                }
            } else {
                let nr = if w.is_f32() { 1 } else { w.qtype().nr() };
                let step = (ts.tmp.len() / nr * nr).max(self.plan.head_chunk);
                let mut r = rows.start;
                while r < rows.end {
                    let c = step.min(rows.end - r);
                    self.prof_w(&w, c);
                    self.mv(&w, 0, r..r + c, ts.tmp.as_mut_ptr(), ts.xn.as_ptr(), act);
                    d.cap_logits(&mut ts.tmp[..c]);
                    head_top2(&ts.tmp[..c], r, b, b2);
                    if cand_parent_mask & (1u32 << ln) != 0 {
                        for &(par, child_ln, tok) in &cand_hits[..n_cand_hits] {
                            if par as usize == ln && tok >= r && tok < r + c {
                                self.cand_val[child_ln as usize + lane_off]
                                    .store(ts.tmp[tok - r].to_bits(), Relaxed);
                            }
                        }
                    }
                    if self.cfg.logits && draft.is_none() {
                        // SAFETY: this thread owns logits rows r..r+c.
                        unsafe {
                            self.scratch
                                .logits
                                .at(ln + lane_off, r..r + c)
                                .copy_from_slice(&ts.tmp[..c])
                        };
                    }
                    if self.trace.is_some() && draft.is_none() {
                        self.tr("result_output", None, d.n_vocab, r, &ts.tmp[..c]);
                    }
                    r += c;
                }
            }
        } else if !selected {
            let n_mask = mask.count_ones() as usize;
            let vl_head = self.dec_vl & VL_HEAD != 0 && !w.is_f32();
            let vl_max = if vl_head {
                kernels_sys::vl_max_lanes_for(w.qtype()).min(MAX_LANES)
            } else {
                1
            };
            // Both the direct and chunked paths keep their existing lane
            // order. Only worker zero's first tile can use the GPU.
            let wide = |start: usize, count: usize, acts: &[*const u8], outs: &mut [*mut f32]| {
                if acts.len() < 2 {
                    return false;
                }
                // SAFETY: callers supply independent activation rows and
                // matching disjoint output slices, each count floats long.
                unsafe {
                    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                    if tid == 0
                        && start == rows.start
                        && !mtp
                        && !alternate
                        && draft.is_none()
                        && count >= 1024
                        && kernels_sys::metal::forced()
                        && metal::lanes(&w, 0, start..start + count, acts, outs)
                    {
                        return true;
                    }
                    #[cfg(feature = "hyperdrive")]
                    let prefix = if self.gpu.enabled
                        && tid == 0
                        && start == rows.start
                        && !mtp
                        && !alternate
                        && draft.is_none()
                        && self.trace.is_none()
                        && !self.ws.streams(&w, self.n_slots)
                    {
                        self.gpu.run(
                            crate::hyperdrive::Site::Head,
                            &w,
                            0,
                            start..start + count,
                            acts,
                            outs,
                        )
                    } else {
                        0
                    };
                    #[cfg(not(feature = "hyperdrive"))]
                    let prefix = 0;
                    if prefix == count {
                        return true;
                    }
                    if prefix > 0 {
                        for out in outs.iter_mut() {
                            *out = out.add(prefix);
                        }
                    }
                    let wp = w.rows_ptr(0, start + prefix);
                    let n = count - prefix;
                    match w.qtype() {
                        QType::Q4K => kernels_sys::gemv_q4k_lanes_raw(w.k, outs, wp, acts, n),
                        QType::Q6K => kernels_sys::gemv_q6k_lanes_raw(w.k, outs, wp, acts, n),
                        q => kernels_sys::gemv_lanes_raw(q, w.k, outs, wp, acts, n),
                    }
                }
            };
            // Multi-lane unchunked direct-to-`self.scratch.logits` fast path (v0.5.15 Track 4):
            // When `n_mask <= vl_max` (`16` for Q4_K/Q6_K/Q8_0, `8` for Q3_K/Q5_K) and `self.scratch.logits`
            // is allocated, run ONE single wide SMMLA call directly into `self.scratch.logits[ln][rows]` —
            // eliminating 80x-260x redundant `x_pre` hoisting + prefetch stalls + `ts.tmp` copies!
            let mut direct_done = false;
            if !linear_drop
                && vl_head
                && n_mask > 1
                && n_mask <= vl_max
                && self.cfg.logits
                && draft.is_none()
                && self.trace.is_none()
                && !rows.is_empty()
            {
                let mut go = [std::ptr::null_mut(); MAX_LANES];
                let mut ga = [std::ptr::null(); MAX_LANES];
                let mut g = 0usize;
                for (ln, ts) in tss.iter_mut().enumerate() {
                    if mask & (1 << ln) == 0 {
                        continue;
                    }
                    ga[g] = ts.acts.get(w.qtype(), &ts.xn);
                    // SAFETY: this thread owns `logits[ln + lane_off][rows]`; lanes are distinct buffers.
                    go[g] = unsafe {
                        self.scratch
                            .logits
                            .at(ln + lane_off, rows.clone())
                            .as_mut_ptr()
                    };
                    g += 1;
                }
                debug_assert_eq!(g, n_mask);
                self.prof_w(&w, rows.len());
                if wide(rows.start, rows.len(), &ga[..g], &mut go[..g]) {
                    for ln in 0..tss.len() {
                        if mask & (1 << ln) == 0 {
                            continue;
                        }
                        // SAFETY: this thread owns `logits[ln + lane_off][rows]`.
                        let out_slice =
                            unsafe { self.scratch.logits.at(ln + lane_off, rows.clone()) };
                        let b = &mut best[ln];
                        let b2 = &mut best2[ln];
                        d.cap_logits(out_slice);
                        head_top2(out_slice, rows.start, b, b2);
                        if cand_parent_mask & (1u32 << ln) != 0 {
                            for &(par, child_ln, tok) in &cand_hits[..n_cand_hits] {
                                if par as usize == ln {
                                    self.cand_val[child_ln as usize + lane_off]
                                        .store(out_slice[tok - rows.start].to_bits(), Relaxed);
                                }
                            }
                        }
                    }
                    direct_done = true;
                }
            }
            if !direct_done {
                let nr = if w.is_f32() { 1 } else { w.qtype().nr() };
                let tmp_cap = (tss[0].tmp.len() / nr * nr).max(self.plan.head_chunk);
                let head_step = if linear_drop {
                    tmp_cap.min(512)
                } else if vl_head && n_mask > vl_max {
                    ((vl_l2_chunk(&w).min(tmp_cap)) / nr * nr).max(nr)
                } else {
                    tmp_cap
                };
                let mut r = rows.start;
                while r < rows.end && mask != 0 {
                    // A stale width only computes extra lanes. Retain every
                    // strip of the first rejected lane for its exact top two.
                    let mask = if linear_drop {
                        lanes_mask(run.active_lanes.load(Relaxed))
                    } else {
                        mask
                    };
                    let c = head_step.min(rows.end - r);
                    self.prof_w(&w, c);
                    // OD-6b / v0.5.15: the chunk's rows for lane groups up to `vl_max`
                    // (`16` for Q4_K/Q6_K/Q8_0, `8` for Q3_K/Q5_K).
                    let mut done = 0u32;
                    if vl_head && mask & (mask - 1) != 0 {
                        let mut go = [std::ptr::null_mut(); MAX_LANES];
                        let mut ga = [std::ptr::null(); MAX_LANES];
                        let (mut g, mut gm) = (0usize, 0u32);
                        let last = 31 - mask.leading_zeros() as usize;
                        for (ln, ts) in tss.iter_mut().enumerate() {
                            if mask & (1 << ln) == 0 {
                                continue;
                            }
                            ga[g] = ts.acts.get(w.qtype(), &ts.xn);
                            go[g] = ts.tmp.as_mut_ptr();
                            gm |= 1 << ln;
                            g += 1;
                            if g == vl_max || ln == last {
                                if wide(r, c, &ga[..g], &mut go[..g]) {
                                    done |= gm;
                                }
                                g = 0;
                                gm = 0;
                            }
                        }
                    }
                    for (ln, ts) in tss.iter_mut().enumerate() {
                        if mask & (1 << ln) == 0 {
                            continue;
                        }
                        if done & (1 << ln) == 0 {
                            let act = ts.acts.get(w.qtype(), &ts.xn);
                            self.mv(&w, 0, r..r + c, ts.tmp.as_mut_ptr(), ts.xn.as_ptr(), act);
                        }
                        let b = &mut best[ln];
                        let b2 = &mut best2[ln];
                        // first strict maximum above -inf in row order (NaN never wins): with the
                        // thread-ordered gather this is exactly the server's sampling::argmax
                        d.cap_logits(&mut ts.tmp[..c]);
                        head_top2(&ts.tmp[..c], r, b, b2);
                        if linear_drop && mask >> (ln + 1) != 0 {
                            let draft = f32::from_bits(self.cand_val[ln + 1].load(Relaxed));
                            let beaten = if self.relax_delta > 0.0 && run.relaxed_head {
                                draft < b.0 - self.relax_delta
                            } else {
                                witness::beats_draft(*b, run.toks[ln + 1], draft)
                            };
                            if beaten {
                                run.active_lanes.fetch_min(ln + 1, Relaxed);
                            }
                        }
                        if cand_parent_mask & (1u32 << ln) != 0 {
                            for &(par, child_ln, tok) in &cand_hits[..n_cand_hits] {
                                if par as usize == ln && tok >= r && tok < r + c {
                                    self.cand_val[child_ln as usize + lane_off]
                                        .store(ts.tmp[tok - r].to_bits(), Relaxed);
                                }
                            }
                        }
                        if self.cfg.logits && draft.is_none() {
                            // SAFETY: this thread owns logits rows r..r+c.
                            unsafe {
                                self.scratch
                                    .logits
                                    .at(ln + lane_off, r..r + c)
                                    .copy_from_slice(&ts.tmp[..c])
                            };
                        }
                        if self.trace.is_some() && draft.is_none() {
                            self.tr("result_output", None, d.n_vocab, r, &ts.tmp[..c]);
                        }
                    }
                    r += c;
                }
            }
        }
        for (ln, b) in best.iter().enumerate().take(tss.len()) {
            if only_mask_lanes && mask & (1 << ln) == 0 {
                continue;
            }
            // restricted draft head: local row -> token id (ids ascending, so the first maximum
            // is still the lowest id)
            let b1 = match draft {
                Some(dh) if b.1 != u32::MAX => (b.0, dh.ids[b.1 as usize]),
                _ => *b,
            };
            let b2 = match draft {
                Some(dh) if best2[ln].1 != u32::MAX => (best2[ln].0, dh.ids[best2[ln].1 as usize]),
                _ => best2[ln],
            };
            // SAFETY: argmax slots tid*16..tid*16+2 of lane ln + lane_off are ours (0 B extra DRAM).
            unsafe {
                let slot = self
                    .scratch
                    .argmax
                    .at(ln + lane_off, tid * 16..tid * 16 + 2);
                slot[0] = b1;
                slot[1] = b2;
            }
        }
    }

    // ---------------------------------------------------------------- NPU dense speculative verify

    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn attn_qkv_npu_verify(
        &self,
        ctx: &mut Ctx,
        tss: &mut [ThreadState],
        l: usize,
        tid: usize,
        run: &Run<'_>,
        qheads: Range<usize>,
        k_rows: Range<usize>,
        v_rows: Range<usize>,
    ) -> bool {
        let Some(npu) = self.npu_prefill.as_ref() else {
            return false;
        };
        let d = &self.plan.desc;
        // Keep Nanbeige's QKV projections on the target CPU for every width.
        // The other resident linears still run on HMX in relaxed batches.
        if run.multi_slot.is_some() && d.arch == "nanbeige" && npu.batch_cpu_qkv {
            return false;
        }
        let lt = self.layer(l);
        let Mixer::Attention {
            q,
            k,
            v,
            gate,
            q_norm,
            ..
        } = lt.mixer
        else {
            return false;
        };
        let wq = *self.w(q);
        let gate_key = gate.map(|id| self.w(id).ptr);
        if let Some(g) = gate_key {
            if run.multi_slot.is_none()
                || !d.attn_gate_separate
                || !npu.verify_q_gate_resident(wq.ptr, g, d.n_head * d.head_dim)
            {
                return false;
            }
        } else if !npu.verify_resident(wq.ptr) {
            return false;
        }
        for ts in tss.iter_mut() {
            self.norm(ts, None, lt.attn_norm);
        }
        let wk = *self.w(k);
        let wv = *self.w(v);
        if tid == 0 {
            // SAFETY: tid == 0 writes verify_scratch before ibar; all threads read after ibar.
            unsafe {
                npu.verify_attn_qkv(wq.ptr, gate_key, wk.ptr, wv.ptr, tss.len(), |ln| {
                    tss[ln].xn.as_ptr()
                });
            }
        }
        self.ibar(ctx);
        if !unsafe { npu.verify_ok() } {
            return false;
        }
        let hd = d.head_dim;
        let eps = d.rms_eps;
        let q_stride = if d.has_attn_gate {
            2 * d.n_head * hd
        } else {
            d.n_head * hd
        };
        let wqn = q_norm.map(|id| self.w(id).f32_slice());
        for (ln, ts) in tss.iter_mut().enumerate() {
            // SAFETY: verify_scratch.q and rope cache are read-only until next verify call.
            let q_row = unsafe { npu.verify_q_row(ln, q_stride) };
            let cache = unsafe { self.scratch.rope.at(ln, 0..hd) };
            for h in qheads.clone() {
                if gate.is_some() || !d.has_attn_gate {
                    ts.q[h * hd..(h + 1) * hd].copy_from_slice(&q_row[h * hd..(h + 1) * hd]);
                    if gate.is_some() {
                        let base = d.n_head * hd;
                        ts.qg[h * hd..(h + 1) * hd]
                            .copy_from_slice(&q_row[base + h * hd..base + (h + 1) * hd]);
                    }
                } else {
                    let (a0, b0) = (h * 2 * hd, (h + 1) * 2 * hd);
                    ts.qg[a0..b0].copy_from_slice(&q_row[a0..b0]);
                }
                if let Some(wqn) = wqn {
                    if gate.is_some() || !d.has_attn_gate {
                        ts.tmpn[..hd].copy_from_slice(&ts.q[h * hd..(h + 1) * hd]);
                        ops::rms_norm_mul(
                            &ts.tmpn[..hd],
                            wqn,
                            &mut ts.q[h * hd..(h + 1) * hd],
                            eps,
                        );
                    } else {
                        let (a0, b0) = (h * 2 * hd, h * 2 * hd + hd);
                        ops::rms_norm_mul(
                            &ts.qg[a0..b0],
                            wqn,
                            &mut ts.q[h * hd..(h + 1) * hd],
                            eps,
                        );
                    }
                } else if gate.is_none() && d.has_attn_gate {
                    let (a0, b0) = (h * 2 * hd, h * 2 * hd + hd);
                    ts.q[h * hd..(h + 1) * hd].copy_from_slice(&ts.qg[a0..b0]);
                }
                apply_rope_inplace(&mut ts.q[h * hd..(h + 1) * hd], d.n_rot, cache, d.rope_neox);
                if self.attn_tiled || self.kv.any8() {
                    let c = self.acol(h, ln);
                    // SAFETY: column (lane ln, head h) owned by this thread.
                    unsafe {
                        ops::fp32_to_fp16(
                            &ts.q[h * hd..(h + 1) * hd],
                            self.scratch.aq16.at(c * hd..(c + 1) * hd),
                        );
                        if d.has_attn_gate {
                            self.attention_sigmoid(
                                self.attn_gate_slice(&ts.qg, h),
                                self.scratch.agate.at(c * hd..(c + 1) * hd),
                            );
                        }
                        if self.kv.k8() {
                            let rb = kv8::row_bytes(hd);
                            kv8::quant_row(
                                &ts.q[h * hd..(h + 1) * hd],
                                self.scratch.aq8.at(c * rb..(c + 1) * rb),
                            );
                        }
                    }
                }
            }
        }
        if unsafe { npu.verify_kv_done() } {
            let kvw = d.n_head_kv * hd;
            let ai = self.att_index[l];
            for ln in 0..tss.len() {
                if !k_rows.is_empty() {
                    // SAFETY: verify_scratch.k read-only; this thread owns `k_rows` of `kraw`.
                    unsafe {
                        let kr = npu.verify_k_row(ln, kvw);
                        self.scratch
                            .kraw
                            .at(ln, k_rows.clone())
                            .copy_from_slice(&kr[k_rows.clone()]);
                    }
                }
                if !v_rows.is_empty() {
                    // SAFETY: verify_scratch.v read-only; this thread owns `v_rows` of `vraw`/`vcache`.
                    unsafe {
                        let vr = npu.verify_v_row(ln, kvw);
                        if self.kv.packed_v() {
                            self.scratch
                                .vraw
                                .at(ln, v_rows.clone())
                                .copy_from_slice(&vr[v_rows.clone()]);
                        } else {
                            let (vcache, pos) = match run.multi_slot {
                                Some(ms) => {
                                    let (s, local) = ms.lane_seq[ln];
                                    let kv = ms.seqs[s as usize].kv;
                                    (kv.vcache, kv.pos0 + local as usize)
                                }
                                None => (self.vcache, run.pos0 + ln),
                            };
                            if !v_rows.is_empty() {
                                ops::half_strided(
                                    &vr[v_rows.clone()],
                                    vcache.ptr_at(self.vrow(ai, v_rows.start) + pos),
                                    self.v_stride,
                                );
                            }
                        }
                    }
                }
            }
        } else {
            self.attn_kv(tss, l, run.pos0, k_rows, v_rows, run.multi_slot);
        }
        true
    }

    #[cfg(feature = "npu-prefill")]
    fn mixer_out_npu_verify(
        &self,
        ctx: &mut Ctx,
        tss: &[ThreadState],
        l: usize,
        tid: usize,
    ) -> bool {
        let Some(npu) = self.npu_prefill.as_ref() else {
            return false;
        };
        let Mixer::Attention { out: wid, .. } = self.layer(l).mixer else {
            return false;
        };
        let w = *self.w(wid);
        if !npu.verify_resident(w.ptr) {
            return false;
        }
        if tid == 0 {
            // SAFETY: self.scratch.o complete (AttnCore barrier); tid == 0 writes self.scratch.x1 before ibar.
            unsafe {
                npu.verify_dense_out(
                    w.ptr,
                    tss.len(),
                    |ln| self.scratch.o.ptr_at(ln, 0),
                    |ln| tss[ln].xin.as_ptr(),
                    |ln| self.scratch.x1.ptr_at(ln, 0),
                );
            }
        }
        self.ibar(ctx);
        unsafe { npu.verify_ok() }
    }

    #[cfg(feature = "npu-prefill")]
    fn dense_ffn_npu_verify(
        &self,
        ctx: &mut Ctx,
        tss: &mut [ThreadState],
        l: usize,
        tid: usize,
    ) -> bool {
        let Some(npu) = self.npu_prefill.as_ref() else {
            return false;
        };
        let Ffn::Dense(f) = &self.layer(l).ffn else {
            return false;
        };
        let (wg, wu, wd) = (*self.w(f.gate), *self.w(f.up), *self.w(f.down));
        let d = &self.plan.desc;
        self.post_norm(tss, l, tid);
        if tid == 0 {
            // SAFETY: self.scratch.x1 complete; tid == 0 writes self.scratch.x2 + hidden_tap before ibar.
            let ok = unsafe {
                npu.verify_dense_ffn(
                    wg.ptr,
                    wu.ptr,
                    wd.ptr,
                    tss.len(),
                    d.n_embd,
                    d.ff_dense,
                    self.npu_verify_req,
                    |ln| tss[ln].xn.as_ptr(),
                    |ln| self.scratch.x1.ptr_at(ln, 0),
                    |ln| self.scratch.x2.ptr_at(ln, 0),
                )
            };
            if ok {
                if let Some(slot) = self.hidden_tap.slot(l) {
                    for ln in 0..tss.len() {
                        // SAFETY: tid == 0 just wrote full x2[ln][0..n_embd] before barrier.
                        unsafe {
                            let x2 = self.scratch.x2.at(ln, 0..d.n_embd);
                            self.hidden_tap.write_lane_rows(ln, slot, 0, x2);
                        }
                    }
                }
            }
        }
        self.ibar(ctx);
        unsafe { npu.verify_ok() }
    }

    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn head_npu_verify(
        &self,
        ctx: &mut Ctx,
        run: &Run<'_>,
        tss: &mut [ThreadState],
        tid: usize,
        rows: Range<usize>,
        mask: u32,
        norm: Tid,
        xin_ready: bool,
    ) -> bool {
        let Some(npu) = self.npu_prefill.as_ref() else {
            return false;
        };
        let w = *self.w(self.plan.output);
        if !npu.verify_resident(w.ptr) {
            return false;
        }
        let d = &self.plan.desc;
        for (ln, ts) in tss.iter_mut().enumerate() {
            if !xin_ready {
                // SAFETY: x2 of last layer complete (barrier).
                ts.xin
                    .copy_from_slice(unsafe { self.scratch.x2.at(ln, 0..d.n_embd) });
            }
            self.norm(ts, None, norm);
            if tid == 0 {
                // SAFETY: tid == 0 writes hout; read only between runs.
                unsafe {
                    self.scratch
                        .hout
                        .at(ln, 0..d.n_embd)
                        .copy_from_slice(&ts.xn)
                };
            }
        }
        if tid == 0 {
            // SAFETY: tid == 0 writes verify_scratch.logits before ibar; all threads read after.
            unsafe {
                npu.verify_lm_head(w.ptr, tss.len(), |ln| tss[ln].xn.as_ptr());
            }
        }
        self.ibar(ctx);
        if !unsafe { npu.verify_ok() } {
            return false;
        }
        let mut best = [(f32::NEG_INFINITY, u32::MAX); MAX_BATCH_ROWS];
        let mut best2 = [(f32::NEG_INFINITY, u32::MAX); MAX_BATCH_ROWS];
        let (cand_hits, n_cand_hits, cand_parent_mask) = if (self.relax_delta > 0.0
            || self.fast_loop1_cascade
            || run.stop_after_layer.is_some())
            && run.relaxed_head
            && run.multi_slot.is_none()
            && tss.len() > 1
        {
            Self::build_cand_hits(run, tss.len(), mask, &rows)
        } else {
            ([(0, 0, 0); MAX_LANES], 0, 0)
        };
        for ln in 0..tss.len() {
            if run.multi_slot.is_none() && mask & (1 << ln) == 0 {
                continue;
            }
            // SAFETY: verify_scratch.logits complete and read-only.
            let lg = unsafe { npu.verify_logits_row(ln, d.n_vocab) };
            let slice = &lg[rows.clone()];
            if self.cfg.logits {
                // SAFETY: this thread owns logits[ln][rows].
                unsafe {
                    self.scratch
                        .logits
                        .at(ln, rows.clone())
                        .copy_from_slice(slice)
                };
            }
            let b = &mut best[ln];
            let b2 = &mut best2[ln];
            head_top2(slice, rows.start, b, b2);
            if cand_parent_mask != 0 && cand_parent_mask & (1u32 << ln) != 0 {
                for &(par, child_ln, tok) in &cand_hits[..n_cand_hits] {
                    if par as usize == ln {
                        self.cand_val[child_ln as usize]
                            .store(slice[tok - rows.start].to_bits(), Relaxed);
                    }
                }
            }
        }
        for (ln, b) in best.iter().enumerate().take(tss.len()) {
            // SAFETY: argmax slots tid*16..tid*16+2 of lane ln are ours.
            unsafe {
                let slot = self.scratch.argmax.at(ln, tid * 16..tid * 16 + 2);
                slot[0] = *b;
                slot[1] = best2[ln];
            }
        }
        true
    }
}

/// Read `OXE_NANBEIGE_SPEC=0|1|sam|loop1` (default `sam`): enables zero-RAM lossless `SAM`
/// (and optional `loop1` Loop-1-Cached Self-Speculation) for looped `Arch::Nanbeige` models.
pub fn nanbeige_spec_env_enabled() -> bool {
    match std::env::var("OXE_NANBEIGE_SPEC") {
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false"
        ),
        Err(_) => true,
    }
}

/// Read whether Loop-1-Cached Self-Speculation is opted in via `OXE_NANBEIGE_SPEC=loop1`
/// (default `false`: SAM-only keeps 100% of plain decode speed on low-repetition prose/code while
/// accelerating edits/RAG with zero extra RAM).
pub fn nanbeige_loop1_env_enabled() -> bool {
    match std::env::var("OXE_NANBEIGE_SPEC") {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "loop1" | "all" | "both"
        ),
        Err(_) => false,
    }
}

/// Counters for [`NanbeigeSpecDriver`].
#[derive(Clone, Debug, Default)]
pub struct NanbeigeSpecStats {
    pub drafted: u64,
    pub accepted: u64,
    pub sam_steps: u64,
    pub sam_drafted: u64,
    pub sam_accepted: u64,
    pub loop1_steps: u64,
    pub loop1_drafted: u64,
    pub loop1_accepted: u64,
}

/// Zero-RAM lossless speculative decoding driver for looped transformers (`Arch::Nanbeige`):
/// - First tries O(1) `SAM` (`dflash::SuffixAutomaton`) for verbatim prompt/code/edit continuations
///   (`0.00 ms` draft, up to `max_sam_depth` tokens verified in one batched 2-loop `Engine::verify`).
/// - On SAM miss, runs **Loop-1-Cached Self-Speculation** (`Engine::draft_loop1_cached` +
///   `Engine::verify_loop2_only`), retaining Loop-1 KV and post-Loop-1 hidden states across all
///   `1 + k` lanes so verification skips all `n_blocks` Loop-1 layers!
///
/// 100% bit-exact greedy/sampled parity with plain sequential `Engine::step()` and zero extra
/// weight or KV RAM.
pub struct NanbeigeSpecDriver {
    pub depth: usize,
    pub max_sam_depth: usize,
    pub sam: crate::dflash::SuffixAutomaton,
    pub sam_enabled: bool,
    pub loop1_enabled: bool,
    x_loop1: Vec<f32>,
    sam_drafts: Vec<u32>,
    batch: Vec<u32>,
    pub stats: NanbeigeSpecStats,
}

impl NanbeigeSpecDriver {
    pub fn new(n_embd: usize, depth: usize, max_sam_depth: usize) -> Self {
        let depth = depth.clamp(1, MAX_LANES - 1);
        let max_sam_depth = max_sam_depth.clamp(1, MAX_LANES - 1);
        Self {
            depth,
            max_sam_depth,
            sam: crate::dflash::SuffixAutomaton::new(),
            sam_enabled: crate::dflash::sam_enabled_from_env(),
            loop1_enabled: nanbeige_loop1_env_enabled(),
            x_loop1: Vec::with_capacity((1 + depth) * n_embd),
            sam_drafts: Vec::with_capacity(max_sam_depth),
            batch: Vec::with_capacity(MAX_LANES),
            stats: NanbeigeSpecStats::default(),
        }
    }

    pub fn reset(&mut self) {
        self.sam.reset();
    }

    pub fn sync(&mut self, pos: usize) {
        if self.sam.len() > pos {
            self.sam.rewind(pos);
        }
    }

    pub fn observe_prefill(&mut self, pos_before: usize, tokens: &[u32]) {
        self.sync(pos_before);
        self.sam.extend_slice(tokens);
    }

    pub fn restore_sam_tokens(&mut self, toks: &[u32]) {
        self.sam.rebuild_from(toks);
    }

    pub fn sam_tokens(&self) -> Vec<u32> {
        self.sam.tokens().to_vec()
    }

    pub fn step_plain<P: Team + ?Sized>(&mut self, eng: &Engine, pool: &P, token: u32) -> u32 {
        self.sync(eng.pos());
        let g = eng.step(pool, token);
        self.sam.extend(token);
        g
    }

    /// Execute one lossless speculative step starting from `token0`.
    /// Appends `accepted + 1` tokens into `out`: `out[0..accepted]` are the accepted draft tokens
    /// (committed into `eng` along with `token0`), and `out[accepted]` is the bonus token (NOT yet
    /// fed into `eng`, matching `MtpDriver::step` / `DsparkDriver::step`).
    /// After return, `eng.logits_lane(0..=accepted)` holds the exact target logits for each output.
    pub fn step<P: Team + ?Sized>(
        &mut self,
        eng: &Engine,
        pool: &P,
        token0: u32,
        out: &mut Vec<u32>,
    ) {
        self.step_with_verify_pool(eng, pool, None, token0, out);
    }

    /// Like [`Self::step`], automatically unclamping `T >= 4` speculative verification onto
    /// `verify_pool` (e.g. `prefill_pool`) when wider than `pool`.
    pub fn step_with_verify_pool<P: Team + ?Sized>(
        &mut self,
        eng: &Engine,
        pool: &P,
        verify_pool: Option<&P>,
        token0: u32,
        out: &mut Vec<u32>,
    ) {
        out.clear();
        let pos0 = eng.pos();
        self.sync(pos0);
        let max_lanes_draft = eng.speculative_lanes().saturating_sub(1);
        if max_lanes_draft == 0 {
            let g = eng.step(pool, token0);
            self.sam.extend(token0);
            out.push(g);
            return;
        }

        // Fast path A: O(1) Suffix Automaton match (`0.00 ms` draft, up to `max_sam_depth` tokens).
        let sam_k = self.max_sam_depth.min(max_lanes_draft);
        if self.sam_enabled
            && sam_k > 0
            && self
                .sam
                .try_draft(token0, 3, 1, sam_k, &mut self.sam_drafts)
        {
            self.batch.clear();
            self.batch.push(token0);
            self.batch.extend_from_slice(&self.sam_drafts);
            let vpool = eng.select_verify_team_for(pool, verify_pool, self.batch.len());
            let verified = eng.verify(vpool, &self.batch);
            let relaxed = eng.relax_delta() > 0.0;
            let mut accepted = 0usize;
            for (i, &d) in self.sam_drafts.iter().enumerate() {
                let ok = if verified[i] == d {
                    true
                } else if relaxed {
                    let (pred_id, pred_val) = eng.gather_argmax_val(i);
                    eng.accepts_child(i, i + 1, d, pred_id, pred_val).is_some()
                } else {
                    false
                };
                if ok {
                    accepted += 1;
                } else {
                    break;
                }
            }
            eng.commit(accepted + 1);
            for &tok in &self.batch[..=accepted] {
                self.sam.extend(tok);
            }
            out.extend_from_slice(&self.sam_drafts[..accepted]);
            out.push(verified[accepted]);
            let nd = self.sam_drafts.len() as u64;
            let na = accepted as u64;
            self.stats.drafted += nd;
            self.stats.accepted += na;
            self.stats.sam_steps += 1;
            self.stats.sam_drafted += nd;
            self.stats.sam_accepted += na;
            return;
        }

        // Fast path B (opt-in via `OXE_NANBEIGE_SPEC=loop1`): Loop-1-Cached Self-Speculation
        // (`verify_loop2_only` skips all Loop-1 layers!). When disabled (default SAM-only mode),
        // fall straight through to plain `eng.step()` with 0.00 ms overhead.
        if !self.loop1_enabled {
            let g = eng.step(pool, token0);
            self.sam.extend(token0);
            out.push(g);
            return;
        }
        let k = self.depth.min(max_lanes_draft);
        let drafts = eng.draft_loop1_cached(pool, token0, k, &mut self.x_loop1);
        self.batch.clear();
        self.batch.push(token0);
        self.batch.extend_from_slice(&drafts);
        let vpool = eng.select_verify_team_for(pool, verify_pool, self.batch.len());
        let verified = eng.verify_loop2_only(
            vpool,
            &self.batch,
            &self.x_loop1,
            None,
            lanes_mask(self.batch.len()),
        );
        let relaxed = eng.relax_delta() > 0.0;
        let mut accepted = 0usize;
        for (i, &d) in drafts.iter().enumerate() {
            let ok = if verified[i] == d {
                true
            } else if relaxed {
                let (pred_id, pred_val) = eng.gather_argmax_val(i);
                eng.accepts_child(i, i + 1, d, pred_id, pred_val).is_some()
            } else {
                false
            };
            if ok {
                accepted += 1;
            } else {
                break;
            }
        }
        eng.commit(accepted + 1);
        for &tok in &self.batch[..=accepted] {
            self.sam.extend(tok);
        }
        out.extend_from_slice(&drafts[..accepted]);
        out.push(verified[accepted]);
        let nd = drafts.len() as u64;
        let na = accepted as u64;
        self.stats.drafted += nd;
        self.stats.accepted += na;
        self.stats.loop1_steps += 1;
        self.stats.loop1_drafted += nd;
        self.stats.loop1_accepted += na;
    }

    pub fn rewind(&mut self, eng: &Engine, keep: usize) {
        eng.commit(keep);
        self.sync(eng.pos());
    }
}

#[cfg(test)]
mod w4c_oryon_tests {
    use super::*;
    use crate::desc::ModelDesc;
    use crate::testkit::{GgufWriter, MINI_DENSE_FF};
    use crate::weights::{Backing, LoadOptions, Verify, WeightStore};
    use gguf::{GgmlType, Gguf};
    use sched::Pool;
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    fn same_bits(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    /// Synthetic `minicpm5_moe` model matching 12-core Yoga geometry ratios:
    /// `n_head = 32` (`32 % 12 = 8 != 0` -> `Work::AttnQkvRowSplit`), `n_head_kv = 4`, `head_dim = 64`,
    /// `n_expert = 32`, `n_expert_used = 16` (`16 > 12 && 16 % 12 = 4 != 0` -> hybrid Wave-1/Wave-2
    /// `MoeFused`), `ff_exp = 256`, `n_embd = 256`, 1 dense + 2 MoE layers.
    pub(super) fn write_minicpm5_12c_model(path: &Path) {
        write_moe_fixture(path, 256, 32, 256);
    }

    fn write_moe_fixture(path: &Path, e: u64, n_exp: u64, ff_exp: u64) {
        let mut w = GgufWriter {
            kv: vec![],
            n_kv: 0,
            tensors: vec![],
        };
        let a = "minicpm5_moe";
        let vocab = 64u64;
        let nh = if e == 2048 { 64u64 } else { 32u64 };
        let nkvh = 4u64;
        let hd = 64u64;
        let aw = nh * hd;
        let kvw = nkvh * hd;
        let k_used = 16u64;

        w.str("general.architecture", a);
        w.u32("general.alignment", 32);
        for (k, v) in [
            ("block_count", 3),
            ("leading_dense_block_count", 1),
            ("embedding_length", e as u32),
            ("feed_forward_length", MINI_DENSE_FF as u32),
            ("attention.head_count", nh as u32),
            ("attention.head_count_kv", nkvh as u32),
            ("attention.key_length", hd as u32),
            ("attention.value_length", hd as u32),
            ("rope.dimension_count", hd as u32),
            ("context_length", 4096),
            ("expert_count", n_exp as u32),
            ("expert_used_count", k_used as u32),
            ("expert_shared_count", 1),
            ("expert_feed_forward_length", ff_exp as u32),
            ("expert_gating_func", 2),
        ] {
            w.u32(&format!("{a}.{k}"), v);
        }
        w.f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-6);
        w.f32(&format!("{a}.rope.freq_base"), 5_000_000.0);
        w.bool(&format!("{a}.expert_weights_norm"), true);
        w.f32(&format!("{a}.expert_weights_scale"), 3.66);

        let (q4, q6, f32_) = (GgmlType::Q4_K, GgmlType::Q6_K, GgmlType::F32);
        w.tensor("token_embd.weight", &[e, vocab], q4, 101);
        w.tensor("output_norm.weight", &[e], f32_, 102);
        w.tensor("output.weight", &[e, vocab], q6, 103);

        for il in 0..3u64 {
            let p = |s: &str| format!("blk.{il}.{s}");
            let s = 300 * (il + 1);
            w.tensor(&p("attn_norm.weight"), &[e], f32_, s);
            w.tensor(&p("attn_q.weight"), &[e, aw], q4, s + 1);
            w.tensor(&p("attn_gate.weight"), &[e, aw], q4, s + 2);
            w.tensor(&p("attn_k.weight"), &[e, kvw], q4, s + 3);
            w.tensor(&p("attn_v.weight"), &[e, kvw], q6, s + 4);
            w.tensor(&p("attn_output.weight"), &[aw, e], q4, s + 5);
            w.tensor(&p("ffn_norm.weight"), &[e], f32_, s + 6);
            if il == 0 {
                w.tensor(&p("ffn_gate.weight"), &[e, MINI_DENSE_FF], q4, s + 7);
                w.tensor(&p("ffn_up.weight"), &[e, MINI_DENSE_FF], q4, s + 8);
                w.tensor(&p("ffn_down.weight"), &[MINI_DENSE_FF, e], q6, s + 9);
            } else {
                w.tensor(&p("ffn_gate_inp.weight"), &[e, n_exp], f32_, s + 10);
                w.tensor(&p("exp_probs_b.bias"), &[n_exp], f32_, s + 11);
                w.tensor(&p("ffn_gate_exps.weight"), &[e, ff_exp, n_exp], q4, s + 12);
                w.tensor(&p("ffn_up_exps.weight"), &[e, ff_exp, n_exp], q4, s + 13);
                w.tensor(
                    &p("ffn_down_exps.weight"),
                    &[ff_exp, e, n_exp],
                    if il == 1 && e == 2048 { q4 } else { q6 },
                    s + 14,
                );
                w.tensor(&p("ffn_gate_shexp.weight"), &[e, ff_exp], q4, s + 15);
                w.tensor(&p("ffn_up_shexp.weight"), &[e, ff_exp], q4, s + 16);
                w.tensor(&p("ffn_down_shexp.weight"), &[ff_exp, e], q6, s + 17);
            }
        }
        w.write(path);
    }

    fn build_parts(path: &Path, cache_dir: &Path, nth: usize) -> (Plan, WeightStore, Pool) {
        let g = Gguf::open(path).unwrap();
        let desc = ModelDesc::from_header(&g.header).unwrap();
        let plan = Plan::build(&g.header, &desc, nth, 128).unwrap();
        plan.check_coverage().unwrap();
        let cache = cache_dir.join("cache");
        std::fs::create_dir_all(&cache).unwrap();
        let opt = LoadOptions {
            backing: Backing::Anon,
            verify: Verify::None,
            threads: 2,
            cache_dir: None,
            progress: false,
            thp_collapse: false,
            mlock: false,
            sha_from_env: false,
            tight_mini: None,
            fault_in: None,
            cancel: None,
        };
        let ws = WeightStore::load(g, &plan, &opt).unwrap();
        let avail = std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(1);
        let cpus: Vec<usize> = (0..nth).map(|i| avail - 1 - (i % avail)).collect();
        let pool = Pool::new(&cpus, Duration::from_micros(50)).unwrap();
        (plan, ws, pool)
    }

    fn test_dir(tag: &str) -> (PathBuf, PathBuf) {
        let dir = std::env::temp_dir().join(format!("oxe-w4c-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("minicpm5_12c.gguf");
        super::w4c_oryon_tests::write_minicpm5_12c_model(&path);
        (dir, path)
    }

    fn test_cfg() -> EngineConfig {
        EngineConfig {
            n_ctx: 512,
            logits: true,
            trace: false,
            profile: false,
        }
    }

    #[test]
    fn dynamic_tile_replay_matches_static() {
        let (dir, path) = test_dir("dynamic-tiles");
        let (plan, ws, pool) = build_parts(&path, &dir, 11);
        assert!(plan.has_row_split_qkv());
        let mut engine = Engine::with_options(
            &plan,
            &ws,
            test_cfg(),
            EngineOptions {
                verify_lanes: 16,
                ..Default::default()
            },
        )
        .unwrap();
        engine.set_moe_fused(true);
        let tokens: Vec<_> = (0..16).map(|i| (i * 7 + 3) % 64).collect();
        let mut gold = None;
        for size in [0, 64, 128, 256] {
            engine.tiles.rows = size;
            engine.reset();
            engine.step(&pool, 3);
            let mut actual = engine.logits().to_vec();
            for width in [2, 7, 16] {
                engine.verify(&pool, &tokens[..width]);
                for lane in 0..width {
                    actual.extend_from_slice(engine.logits_lane(lane));
                }
            }
            assert!(actual.iter().all(|x| x.is_finite()));
            assert!(
                same_bits(&actual, gold.get_or_insert_with(|| actual.clone())),
                "size={size}"
            );
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn diet_router_packed_panels_match_single_worker() {
        let (dir, path) = test_dir("diet-router");
        let packed = dir.join("diet.gguf");
        crate::diet::pack(&path, &packed, false, true).unwrap();
        let mut gold = None;
        for nt in [1, 8, 9, 10, 11, 12] {
            let (plan, ws, pool) = build_parts(&packed, &dir, nt);
            let engine = Engine::with_options(
                &plan,
                &ws,
                test_cfg(),
                EngineOptions {
                    verify_lanes: 4,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(engine.w(engine.layer(1).moe().router).qtype(), QType::Q8_0);
            engine.step(&pool, 3);
            let mut actual = engine.logits().to_vec();
            engine.verify(&pool, &[3, 4, 5, 6]);
            for i in 0..4 {
                actual.extend_from_slice(engine.logits_lane(i));
            }
            assert!(actual.iter().all(|x| x.is_finite()));
            assert!(
                same_bits(&actual, gold.get_or_insert_with(|| actual.clone())),
                "nt={nt}"
            );
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn minicpm5_cluster_logits_match_global_queue() {
        let (dir, path) = test_dir("cluster-parity");
        let (plan, ws, pool) = build_parts(&path, &dir, 4);
        let mut engine = Engine::with_options(
            &plan,
            &ws,
            test_cfg(),
            EngineOptions {
                verify_lanes: 16,
                mtp: None,
                kv_type: None,
            },
        )
        .unwrap();
        engine.set_moe_fused(true);
        let tokens: Vec<u32> = (0..16).map(|i| (i * 7 + 3) % 64).collect();
        for width in 1..=16 {
            engine.cluster_local = false;
            engine.reset();
            engine.verify(&pool, &tokens[..width]);
            let expected: Vec<_> = (0..width).map(|i| engine.logits_lane(i).to_vec()).collect();
            engine.cluster_local = true;
            for clusters in 1..=4 {
                engine.moe_placement[0] =
                    std::sync::OnceLock::from(cluster::Placement::fixture(pool.cpus(), clusters));
                engine.cluster_steal = Some(width % 2 == 0);
                engine.reset();
                engine.verify(&pool, &tokens[..width]);
                for (i, row) in expected.iter().enumerate() {
                    assert!(
                        same_bits(engine.logits_lane(i), row),
                        "T={width} clusters={clusters} lane={i}"
                    );
                }
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn cooperative_waves() {
        for nt in 6..=12 {
            for k in [8, 16] {
                let (full, rem) = expert_waves(k, nt);
                assert_eq!(full + rem, k);
                assert_eq!(full % nt, 0);
                assert!(rem < nt);
                assert_eq!(full == 0, nt > k);
            }
        }
    }

    #[test]
    fn minicpm5_split_wave2_logits() {
        if !kernels_sys::minicpm5::expert_supported() {
            return;
        }
        let (dir, path) = test_dir("split-wave2");
        // Keep native panel dimensions and all 16 routed slots with a smaller expert bank.
        write_moe_fixture(&path, 2048, 32, 512);
        let mut expected = None;
        for nt in 6..=12 {
            let (plan, ws, pool) = build_parts(&path, &dir, nt);
            let mut engine = Engine::with_options(
                &plan,
                &ws,
                test_cfg(),
                EngineOptions {
                    verify_lanes: 1,
                    mtp: None,
                    kv_type: None,
                },
            )
            .unwrap();
            engine.set_moe_fused(true);
            engine.cluster_local = true;
            engine.moe_placement[0] =
                std::sync::OnceLock::from(cluster::Placement::fixture(pool.cpus(), 3));
            for split in [false, true] {
                engine.cpm5_expert = true;
                engine.cpm5_norm = split;
                engine.split_wave2 = Some(split);
                engine.reset();
                let before = engine.cpm5_dispatch[1].load(Relaxed);
                engine.step(&pool, 3);
                // Two MoE layers. Only wave one visits the whole-expert leaf.
                let whole = if split { 16 / nt * nt } else { 16 };
                assert_eq!(engine.cpm5_dispatch[1].load(Relaxed) - before, 2 * whole);
                let row = engine.logits();
                assert!(row.iter().all(|v| v.is_finite()));
                assert!(
                    same_bits(row, expected.get_or_insert_with(|| row.to_vec())),
                    "nt={nt} split={split}"
                );
                eprintln!("nt={nt} split={split} logits match");
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    #[ignore = "full 160-expert fixture, about 650 MiB of weights"]
    fn minicpm5_full_panel_strict() {
        assert!(kernels_sys::minicpm5::expert_supported());
        let dir = std::env::temp_dir().join(format!("oxe-full-panel-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("panels.gguf");
        write_moe_fixture(&path, 2048, 160, 512);
        let (plan, ws, pool) = build_parts(&path, &dir, 8);
        std::fs::remove_dir_all(dir).unwrap();
        let mut engine = Engine::with_options(
            &plan,
            &ws,
            test_cfg(),
            EngineOptions {
                verify_lanes: 16,
                mtp: None,
                kv_type: None,
            },
        )
        .unwrap();
        assert!(engine.cpm5_norm && engine.cpm5_expert && engine.cluster_local);
        assert!(engine.cpm5_post(1, 16));
        assert!(engine.q8_attention(engine.layer(2)));
        let tokens: Vec<u32> = (0..16).map(|i| (i * 7 + 3) % 64).collect();
        engine.cpm5_expert = false;
        engine.cluster_local = false;
        engine.cpm5_norm = false;
        let expected: Vec<_> = tokens
            .iter()
            .map(|&t| {
                engine.step(&pool, t);
                engine.logits().to_vec()
            })
            .collect();
        for (expert, norm, cluster, arena) in [
            (true, false, false, false),
            (false, true, false, false),
            (false, false, true, false),
            (true, true, true, false),
            (true, true, true, true),
        ] {
            if arena {
                let slots = crate::weights::expert_arena::ExpertArena::load(&plan, &ws).unwrap();
                for layer in [1, 2] {
                    for e in 0..160 {
                        assert_eq!(slots.slot(layer, e).as_ptr().align_offset(2 << 20), 0);
                    }
                }
                engine.expert_arena = Some(slots);
            }
            engine.cpm5_expert = expert;
            engine.cpm5_norm = norm;
            engine.cluster_local = cluster;
            for width in 1..=16 {
                engine.reset();
                let start = pool.barrier_episodes();
                let before = engine.cpm5_dispatch[1].load(Relaxed);
                engine.verify(&pool, &tokens[..width]);
                if expert {
                    assert_eq!(engine.cpm5_dispatch[0].load(Relaxed), 0, "native fallback");
                    assert!(engine.cpm5_dispatch[1].load(Relaxed) > before);
                }
                eprintln!(
                    "expert={expert} norm={norm} cluster={cluster} T={width} barriers={}",
                    pool.barrier_episodes() - start
                );
                for (i, row) in expected.iter().take(width).enumerate() {
                    assert!(same_bits(engine.logits_lane(i), row), "T={width} lane={i}");
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn file_expert_hints_preserve_plain_verify_and_replay_logits() {
        let (dir, path) = test_dir("file-hints");
        let (plan, anon, pool) = build_parts(&path, &dir, 4);
        let plain = Engine::new(&plan, &anon, test_cfg()).unwrap();
        assert!(!plain.streams_experts());
        let tokens = [3, 10, 17, 24, 31, 38, 45, 52];
        let expected: Vec<_> = tokens
            .iter()
            .map(|&t| {
                plain.step(&pool, t);
                plain.logits().to_vec()
            })
            .collect();
        let load_file = |available| {
            let g = Gguf::open(&path).unwrap();
            let tight_mini = crate::weights::TightMiniCpm5::select(
                plan.desc.arch_kind(),
                plan.desc.n_expert,
                g.file_bytes,
                || Some(available),
            );
            WeightStore::load(
                g,
                &plan,
                &LoadOptions {
                    cache_dir: Some(dir.join("cache")),
                    backing: Backing::File,
                    tight_mini,
                    sha_from_env: false,
                    ..LoadOptions::default()
                },
            )
            .unwrap()
        };
        // The same file-backed cache must retain the normal dispatch with ample RAM.
        {
            let resident = load_file(20 << 30);
            let control = Engine::new(&plan, &resident, test_cfg()).unwrap();
            assert!(!control.streams_experts());
            for (&token, row) in tokens.iter().zip(&expected) {
                control.step(&pool, token);
                assert!(same_bits(control.logits(), row));
            }
        }
        let file = load_file(1);
        let mut eng = Engine::with_options(
            &plan,
            &file,
            test_cfg(),
            EngineOptions {
                verify_lanes: 8,
                mtp: None,
                kv_type: None,
            },
        )
        .unwrap();
        eng.set_moe_fused(true);
        assert!(eng.streams_experts());
        eng.verify(&pool, &tokens);
        for (i, row) in expected.iter().enumerate() {
            assert!(same_bits(eng.logits_lane(i), row), "verify lane {i}");
        }
        eng.commit(3);
        for i in 3..tokens.len() {
            eng.step(&pool, tokens[i]);
            assert!(same_bits(eng.logits(), &expected[i]), "replay position {i}");
        }
        plain.reset();
        eng.reset();
        let prompt = tokens.repeat(4);
        plain.prefill(&pool, &prompt, 32);
        eng.prefill(&pool, &prompt, 32);
        assert!(same_bits(eng.logits(), plain.logits()), "prefill");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    #[expect(clippy::needless_range_loop)]
    fn moe_fused_hybrid_wave2_and_hot_split_12t_vs_1t_8t_bitwise() {
        let (dir, path) = test_dir("moefused12");
        let toks: Vec<u32> = (0..12).map(|i| (i * 7 + 3) % 64).collect();

        // Reference: nt = 1, MoeFused = false (unfused baseline)
        let (plan1, ws1, pool1) = build_parts(&path, &dir, 1);
        assert!(!plan1.has_row_split_qkv());
        let mut base = Engine::new(&plan1, &ws1, test_cfg()).unwrap();
        base.set_moe_fused(false);
        let mut ref_logits = Vec::new();
        for &t in &toks {
            base.step(&pool1, t);
            ref_logits.push(base.logits().to_vec());
        }

        // Restore the caller mask before sizing the next worker team.
        drop(pool1);
        // Compare nt = 1, 8, 12 with MoeFused = true (nt = 12 exercises hybrid Wave-1/Wave-2 at k=16!)
        for nth in [1usize, 8, 12] {
            let (plan, ws, pool) = build_parts(&path, &dir, nth);
            assert_eq!(plan.has_row_split_qkv(), nth == 12);
            let mut eng = Engine::new(&plan, &ws, test_cfg()).unwrap();
            eng.set_moe_fused(true);
            let b0 = pool.barrier_episodes();
            for (i, &t) in toks.iter().enumerate() {
                eng.step(&pool, t);
                assert!(
                    same_bits(eng.logits(), &ref_logits[i]),
                    "1-lane MoeFused nt={nth} step={i} differs from nt=1 unfused"
                );
            }
            let actual_barriers = (pool.barrier_episodes() - b0) / toks.len() as u64;
            assert_eq!(
                eng.barriers_per_token() as u64,
                actual_barriers,
                "barriers_per_token mismatch at nt={nth}"
            );

            // Multi-lane verify (n = 8 and n = 7): exercises O(U) bucket-by-nu + nu >= 5 split!
            // With n_expert=32 and k=16 across 8 lanes (128 routings), pigeonhole guarantees nu >= 4
            // average and multiple nu >= 5 hot experts.
            let mut v = Engine::with_options(
                &plan,
                &ws,
                test_cfg(),
                EngineOptions {
                    verify_lanes: 8,
                    mtp: None,
                    kv_type: None,
                },
            )
            .unwrap();
            v.set_moe_fused(true);
            for panels in [false, true] {
                v.verify_panels = panels;
                v.reset();
                v.verify(&pool, &toks[..8]);
                for ln in 0..8 {
                    assert!(
                        same_bits(v.logits_lane(ln), &ref_logits[ln]),
                        "8-lane verify MoeFused nt={nth} lane={ln} differs from nt=1 unfused"
                    );
                }
                v.commit(5);
                v.verify(&pool, &toks[5..12]);
                for ln in 0..7 {
                    assert!(
                        same_bits(v.logits_lane(ln), &ref_logits[5 + ln]),
                        "7-lane verify MoeFused nt={nth} lane={ln} differs from nt=1 unfused"
                    );
                }
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    #[expect(clippy::needless_range_loop)]
    fn attn_qkv_row_split_32heads_12t_vs_1t_8t_bitwise() {
        let (dir, path) = test_dir("attnqkv12");
        let toks: Vec<u32> = (0..10).map(|i| (i * 11 + 1) % 64).collect();

        // Test BOTH f16 KV (tiled + fused) and KV8 (tiled + fused fattn_q8) across nt=1, 8, 12.
        for &(kv_type, attn_fused) in &[
            (None, false),
            (None, true),
            (Some(KvType::KV8), false),
            (Some(KvType::KV8), true),
        ] {
            let (plan1, ws1, pool1) = build_parts(&path, &dir, 1);
            let mut ref_eng = Engine::with_options(
                &plan1,
                &ws1,
                test_cfg(),
                EngineOptions {
                    verify_lanes: 1,
                    mtp: None,
                    kv_type,
                },
            )
            .unwrap();
            ref_eng.set_attn_fused(attn_fused);
            ref_eng.set_attn_out_fused(false);
            if attn_fused {
                ref_eng.set_attn_fused_min_kv(0, 0);
            }
            let mut ref_logits = Vec::new();
            for &t in &toks {
                ref_eng.step(&pool1, t);
                ref_logits.push(ref_eng.logits().to_vec());
            }

            // Restore the caller mask before sizing the next worker team.
            drop(pool1);
            for nth in [8usize, 12] {
                let (plan, ws, pool) = build_parts(&path, &dir, nth);
                assert_eq!(plan.has_row_split_qkv(), nth == 12);
                let mut eng = Engine::with_options(
                    &plan,
                    &ws,
                    test_cfg(),
                    EngineOptions {
                        verify_lanes: 8,
                        mtp: None,
                        kv_type,
                    },
                )
                .unwrap();
                eng.set_attn_fused(attn_fused);
                if attn_fused {
                    eng.set_attn_fused_min_kv(0, 0);
                }
                eng.f16_local = kv_type.is_none();
                if eng.f16_local {
                    eng.attn_tiled = true;
                }
                eng.set_attn_out_fused(true);
                if eng.f16_local {
                    assert!(eng.can_fuse_attn_out(0));
                }
                for (i, &t) in toks.iter().enumerate() {
                    eng.step(&pool, t);
                    assert!(
                        same_bits(eng.logits(), &ref_logits[i]),
                        "AttnQkv row-split step kv={kv_type:?} fused={attn_fused} nt={nth} step={i} differs from nt=1"
                    );
                }
                eng.reset();
                eng.verify(&pool, &toks[..8]);
                for ln in 0..8 {
                    assert!(
                        same_bits(eng.logits_lane(ln), &ref_logits[ln]),
                        "AttnQkv row-split 8-lane verify kv={kv_type:?} fused={attn_fused} nt={nth} lane={ln} differs from nt=1"
                    );
                }
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn vl_k_tiled_q80_q4k_q6k_large_k_bitwise_exact() {
        // Verify K-tiled oxe_vl_{q80,q4k,q6k} matches ggml_gemv bit-for-bit at K > MAX_PRE_NB
        // (DSpark/DFlash2 K=8192/10240/15360 and Nanbeige ffn_down K=10752).
        let mut state = 0x5eed_cafe_1234_5678u64;
        let mut next_u32 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 16) as u32
        };

        for ty in [QType::Q8_0, QType::Q4K, QType::Q6K] {
            if !kernels_sys::gemv_lanes_has(ty) {
                continue;
            }
            let nr = ty.nr();
            let ncols = nr * 3;
            let at = ty.act();
            for &k in &[8192usize, 10240, 10752, 15360] {
                let rbw = ty.row_bytes(k);
                let bb = ty.block_bytes();
                let nb = k / ty.qk();
                let mut rows = vec![0u8; ncols * rbw];
                for r in 0..ncols {
                    for b in 0..nb {
                        let blk = &mut rows[r * rbw + b * bb..r * rbw + (b + 1) * bb];
                        for byte in blk.iter_mut() {
                            *byte = (next_u32() & 0xff) as u8;
                        }
                        // Replace f16 scale headers with finite non-NaN f16 values.
                        let d_bits: u16 = 0x3400 + ((next_u32() & 0x03ff) as u16); // ~0.25..0.5
                        match ty {
                            QType::Q8_0 => {
                                blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                            }
                            QType::Q4K => {
                                let dm_bits: u16 = 0x3000 + ((next_u32() & 0x03ff) as u16);
                                blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                                blk[2..4].copy_from_slice(&dm_bits.to_le_bytes());
                            }
                            QType::Q6K => {
                                blk[208..210].copy_from_slice(&d_bits.to_le_bytes());
                            }
                            _ => unreachable!(),
                        }
                    }
                }
                let mut packed = vec![0u8; rows.len()];
                kernels_sys::repack(ty, &rows, &mut packed, ncols, k);

                let act_rb = at.bytes(k);
                let n_lanes = kernels_sys::VL_MAX_LANES;
                let mut acts_buf = vec![0u8; n_lanes * act_rb];
                let mut refs = vec![0.0f32; n_lanes * ncols];
                let mut x = vec![0.0f32; k];
                for l in 0..n_lanes {
                    for v in &mut x {
                        let u = (next_u32() as f32) * (1.0 / (u32::MAX as f32));
                        *v = (u - 0.5) * 4.0;
                    }
                    kernels_sys::quantize_act(at, &x, &mut acts_buf[l * act_rb..(l + 1) * act_rb]);
                    kernels_sys::gemv(
                        ty,
                        k,
                        &mut refs[l * ncols..(l + 1) * ncols],
                        &packed,
                        &acts_buf[l * act_rb..(l + 1) * act_rb],
                    );
                }

                // 1) Dedicated 1-lane entry point
                let mut out1 = vec![f32::NAN; ncols];
                // SAFETY: packed holds ncols rows of k weights; acts_buf[0..act_rb] is valid.
                unsafe {
                    kernels_sys::gemv_1lane_raw(
                        ty,
                        k,
                        out1.as_mut_ptr(),
                        packed.as_ptr(),
                        acts_buf.as_ptr(),
                        ncols,
                    );
                }
                assert!(
                    same_bits(&out1, &refs[..ncols]),
                    "K-tiled gemv_1lane_raw mismatch for {ty:?} K={k}"
                );

                // 2) Verify-lane entry point for all nl = 1..=8 (covering odd/even & NP=1..4)
                for nl in 1..=n_lanes {
                    let mut out = vec![f32::NAN; nl * ncols];
                    let outs: Vec<*mut f32> =
                        (0..nl).map(|j| out[j * ncols..].as_mut_ptr()).collect();
                    let acts: Vec<*const u8> =
                        (0..nl).map(|j| acts_buf[j * act_rb..].as_ptr()).collect();
                    // SAFETY: valid buffers for all nl lanes.
                    assert!(unsafe {
                        kernels_sys::gemv_lanes_raw(ty, k, &outs, packed.as_ptr(), &acts, ncols)
                    });
                    for j in 0..nl {
                        assert!(
                            same_bits(
                                &out[j * ncols..(j + 1) * ncols],
                                &refs[j * ncols..(j + 1) * ncols]
                            ),
                            "K-tiled gemv_lanes_raw mismatch for {ty:?} K={k} nl={nl} lane={j}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn vl_l2_chunk_t9_to_t16_bitwise_exact() {
        // Verify vl_l2_chunk keeps each chunk <= 256 KiB aligned to nr and T=1..=16 two-pass
        // chunked verify-lane GEMV is 100% bit-exact against single-lane ggml_gemv.
        let mut state = 0x1357_9bdf_2468_ace0u64;
        let mut next_u32 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 16) as u32
        };

        for ty in [QType::Q8_0, QType::Q4K, QType::Q6K] {
            if !kernels_sys::gemv_lanes_has(ty) {
                continue;
            }
            let nr = ty.nr();
            let k = 4096usize;
            let rbw = ty.row_bytes(k);
            let ncols = 256usize;
            let wref = WeightRef {
                projection: None,
                ptr: 0,
                layout: crate::weights::Layout::Packed(ty),
                k,
                rows: ncols,
                n_expert: 1,
                bytes: ncols * rbw,
            };
            let ch = vl_l2_chunk(&wref);
            assert_eq!(ch % nr, 0);
            assert!(ch >= nr);
            assert!(ch * rbw <= 256 * 1024 || ch == nr);

            let bb = ty.block_bytes();
            let nb = k / ty.qk();
            let mut rows = vec![0u8; ncols * rbw];
            for r in 0..ncols {
                for b in 0..nb {
                    let blk = &mut rows[r * rbw + b * bb..r * rbw + (b + 1) * bb];
                    for byte in blk.iter_mut() {
                        *byte = (next_u32() & 0xff) as u8;
                    }
                    let d_bits: u16 = 0x3400 + ((next_u32() & 0x03ff) as u16);
                    match ty {
                        QType::Q8_0 => blk[0..2].copy_from_slice(&d_bits.to_le_bytes()),
                        QType::Q4K => {
                            let dm_bits: u16 = 0x3000 + ((next_u32() & 0x03ff) as u16);
                            blk[0..2].copy_from_slice(&d_bits.to_le_bytes());
                            blk[2..4].copy_from_slice(&dm_bits.to_le_bytes());
                        }
                        QType::Q6K => blk[208..210].copy_from_slice(&d_bits.to_le_bytes()),
                        _ => unreachable!(),
                    }
                }
            }
            let mut packed = vec![0u8; rows.len()];
            kernels_sys::repack(ty, &rows, &mut packed, ncols, k);

            let at = ty.act();
            let act_rb = at.bytes(k);
            let mut acts_buf = vec![0u8; MAX_LANES * act_rb];
            let mut refs = vec![0.0f32; MAX_LANES * ncols];
            let mut x = vec![0.0f32; k];
            for l in 0..MAX_LANES {
                for v in &mut x {
                    let u = (next_u32() as f32) * (1.0 / (u32::MAX as f32));
                    *v = (u - 0.5) * 3.0;
                }
                kernels_sys::quantize_act(at, &x, &mut acts_buf[l * act_rb..(l + 1) * act_rb]);
                kernels_sys::gemv(
                    ty,
                    k,
                    &mut refs[l * ncols..(l + 1) * ncols],
                    &packed,
                    &acts_buf[l * act_rb..(l + 1) * act_rb],
                );
            }

            // Exercise T = 9..=16 two-pass L2-chunked strip-mining.
            for n in [9usize, 12, 15, MAX_LANES] {
                let mut outs_buf = vec![f32::NAN; n * ncols];
                let mut r = 0usize;
                while r < ncols {
                    let c = ch.min(ncols - r);
                    let mut l0 = 0usize;
                    while l0 < n {
                        let g = (n - l0).min(kernels_sys::VL_MAX_LANES);
                        let go: Vec<*mut f32> = (0..g)
                            .map(|i| outs_buf[(l0 + i) * ncols + r..].as_mut_ptr())
                            .collect();
                        let ga: Vec<*const u8> = (0..g)
                            .map(|i| acts_buf[(l0 + i) * act_rb..].as_ptr())
                            .collect();
                        // SAFETY: disjoint row chunks and lane buffers.
                        assert!(unsafe {
                            kernels_sys::gemv_lanes_raw(
                                ty,
                                k,
                                &go,
                                packed[r * rbw..].as_ptr(),
                                &ga,
                                c,
                            )
                        });
                        l0 += g;
                    }
                    r += c;
                }
                for l in 0..n {
                    assert!(
                        same_bits(
                            &outs_buf[l * ncols..(l + 1) * ncols],
                            &refs[l * ncols..(l + 1) * ncols],
                        ),
                        "L2-chunked T={n} GEMV mismatch for {ty:?} lane={l}"
                    );
                }
            }
        }
    }
}

/// A stage owns its packed arena. The borrowed engine cannot outlive the mapping.
pub struct GgufWeights {
    source: std::path::PathBuf,
    plan: Plan,
    ws: WeightStore,
    cpus: Vec<usize>,
    range: crate::mlx::LayerRange,
    total: usize,
    context: usize,
    pub header_bytes: u64,
    pub layer_bytes: usize,
}

impl GgufWeights {
    fn descriptor(h: &gguf::Header) -> Result<ModelDesc, String> {
        // Bound unrolled vectors before descriptor construction, including
        // malicious counts that do not fit the checkpoint's tensor table.
        let arch = h.architecture().ok_or("missing GGUF architecture")?;
        let get = |key: &str| {
            h.get(&format!("{arch}.{key}"))
                .and_then(gguf::Value::as_u64)
        };
        let blocks = get("block_count").ok_or("missing block count")?;
        let loops = get("num_loops").unwrap_or(1);
        if !(1..=512).contains(&blocks)
            || !(1..=16).contains(&loops)
            || blocks * loops > 1024
            || !(1..=16384).contains(&get("embedding_length").unwrap_or(0))
            || !(1..=512).contains(&get("attention.head_count").unwrap_or(0))
            || !(1..=512).contains(&get("attention.head_count_kv").unwrap_or(1))
        {
            return Err("unsupported GGUF shard dimensions".into());
        }
        let d = ModelDesc::from_header(h)?;
        if d.n_recurrent() != 0
            || d.n_layer > 1024
            || d.head_dim > 512
            || d.n_expert > 1024
            || d.ff_dense > 131072
            || d.ff_exp > 131072
            || d.ff_shexp > 131072
        {
            return Err("unsupported GGUF attention or FFN layout".into());
        }
        Ok(d)
    }

    pub fn blocks(path: &std::path::Path) -> Result<usize, String> {
        let g = gguf::Gguf::open(path).map_err(|e| e.to_string())?;
        Ok(Self::descriptor(&g.header)?.n_blocks)
    }

    pub fn open(
        path: &std::path::Path,
        range: crate::mlx::LayerRange,
        context: usize,
    ) -> Result<Self, String> {
        Self::open_for_pipeline(path, range, context, false)
    }
    pub fn open_for_pipeline(
        path: &std::path::Path,
        range: crate::mlx::LayerRange,
        context: usize,
        local_helper: bool,
    ) -> Result<Self, String> {
        if !cfg!(target_arch = "aarch64") {
            return Err("GGUF CPU shards require aarch64".into());
        }
        let g = gguf::Gguf::open(path).map_err(|e| e.to_string())?;
        let header_bytes = g.header.header_bytes_read;
        let d = Self::descriptor(&g.header)?;
        let total = d.n_blocks;
        let capacity = validate_n_ctx(context, d.n_ctx_train)?;
        let mut cpus = sched::online_allowed_cpus();
        if local_helper {
            cpus.truncate(cpus.len().saturating_sub(8).clamp(1, 8));
        } else {
            cpus.reverse();
            cpus.truncate(8);
        }
        if cpus.is_empty() || !(1..=262144).contains(&d.n_vocab) {
            return Err("unsupported shard geometry or CPU set".into());
        }
        let mut plan = Plan::build(&g.header, &d, cpus.len(), capacity)?;
        let ids = range.gguf_plan(&mut plan)?;
        WeightStore::check_supported(&plan, &g.header.tensors)?;
        plan.check_coverage()?;
        let mut bytes = 0usize;
        let mut layer_bytes = 0;
        for &id in &ids {
            let t = &g.header.tensors[id];
            let size = usize::try_from(t.bytes()).map_err(|_| "tensor too large")?;
            bytes = bytes.checked_add(size).ok_or("shard size overflow")?;
            if t.name.starts_with("blk.") {
                layer_bytes += size;
            }
        }
        let mem = ctx_mem(
            &plan.desc,
            capacity,
            KvType::F16,
            plan.desc.n_attention(),
            16,
            16,
        );
        let required = bytes
            .checked_add(mem.total(cpus.len(), 0))
            .ok_or("stage size overflow")?;
        if crate::weights::mem_available_bytes()
            .is_some_and(|n| required as u64 > n.saturating_sub(1 << 30))
        {
            return Err("insufficient memory for GGUF stage".into());
        }
        let opt = crate::weights::LoadOptions {
            sha_from_env: false,
            progress: false,
            verify: crate::weights::Verify::Full,
            ..Default::default()
        };
        let ws = if range.has_embed && range.has_head {
            WeightStore::load(g, &plan, &opt)?
        } else {
            WeightStore::load_ids(
                g,
                ids,
                range.has_embed.then_some(plan.embd),
                &opt,
                &format!("-mesh-{}-{}", range.start, range.end),
            )?
        };
        Ok(Self {
            source: path.to_owned(),
            plan,
            ws,
            cpus,
            range,
            context,
            total,
            header_bytes,
            layer_bytes,
        })
    }

    pub fn stage(&self) -> Result<GgufStage<'_>, String> {
        let pool = sched::Pool::new(&self.cpus, std::time::Duration::from_micros(50))
            .map_err(|e| e.to_string())?;
        let mut engine = Engine::with_options(
            &self.plan,
            &self.ws,
            EngineConfig {
                n_ctx: self.context,
                logits: self.range.has_head,
                trace: false,
                profile: false,
            },
            EngineOptions {
                verify_lanes: 16,
                kv_type: Some(KvType::F16),
                mtp: None,
            },
        )?;
        if self.range.has_embed && self.range.has_head {
            engine.discover_cpm5_sidecars(&self.source);
        }
        Ok(GgufStage {
            owner: self,
            split: None,
            imported: 0,
            pool,
            engine,
            pass: 0,
            rows: 0,
        })
    }
}

/// Canonical little-endian, layer-major K[head,pos,dim], V[head,dim,pos].
pub struct KvSlicePayload {
    pub start_pos: usize,
    pub layers: Range<usize>,
    pub positions: usize,
    pub heads: usize,
    pub dim: usize,
    pub dtype: String,
    pub checksum: u64,
    pub bytes: Vec<u8>,
}

impl Engine<'_> {
    pub fn import_kv_range(
        &mut self,
        layers: Range<usize>,
        payload: KvSlicePayload,
    ) -> Result<(), String> {
        if payload.positions != self.pos() {
            return Err("incomplete KV range".into());
        }
        self.import_kv_chunk(layers, 0, payload)
    }

    fn import_kv_chunk(
        &mut self,
        layers: Range<usize>,
        start: usize,
        payload: KvSlicePayload,
    ) -> Result<(), String> {
        let d = &self.plan.desc;
        let n = payload.positions;
        let end = start.checked_add(n).ok_or("KV position overflow")?;
        if !cfg!(target_endian = "little")
            || self.kv_type() != KvType::F16
            || d.num_loops != 1
            || self.n_att != d.n_layer
            || layers.start >= layers.end
            || layers.end > self.n_att
            || layers != payload.layers
            || payload.dtype != "F16"
            || payload.heads != d.n_head_kv
            || payload.dim != d.head_dim
            || n == 0
            || start != payload.start_pos
            || end > self.pos()
            || end > self.n_ctx
            || kv_size(layers.len(), n, d)? != payload.bytes.len()
            || crate::weights::hash_bytes(&payload.bytes) != payload.checksum
        {
            return Err("invalid KV handoff".into());
        }
        // All fallible validation precedes writes. The exact-size slice cannot
        // short-read and the F16 layout consumes precisely kv_size bytes.
        self.read_kv_layers(start, end, layers, &mut payload.bytes.as_slice())
            .map_err(|e| e.to_string())
    }
}

fn kv_size(layers: usize, n: usize, d: &ModelDesc) -> Result<usize, String> {
    let bytes = [layers, n, d.n_head_kv, d.head_dim, 4]
        .into_iter()
        .try_fold(1usize, usize::checked_mul)
        .filter(|&b| b > 0 && b <= 1 << 30)
        .ok_or("invalid or oversized KV slice")?;
    Ok(bytes)
}

pub struct GgufStage<'a> {
    owner: &'a GgufWeights,
    split: Option<usize>,
    imported: usize,
    pool: sched::Pool,
    engine: Engine<'a>,
    pass: usize,
    rows: usize,
}

impl GgufStage<'_> {
    pub fn layers(&self) -> Range<usize> {
        self.owner.range.start..self.owner.range.end
    }
    pub fn export_kv_range(&self, valid_len: usize) -> Result<KvSlicePayload, String> {
        self.export_kv_chunk(0, valid_len)
    }
    pub fn export_kv_chunk(
        &self,
        start: usize,
        valid_len: usize,
    ) -> Result<KvSlicePayload, String> {
        let end = start.checked_add(valid_len).ok_or("KV position overflow")?;
        let r = self.owner.range;
        let d = self.desc();
        if !cfg!(target_endian = "little")
            || self.split.is_some()
            || end > self.pos()
            || d.num_loops != 1
            || self.engine.kv_type() != KvType::F16
        {
            return Err("invalid stage KV export".into());
        }
        let size = kv_size(r.end - r.start, valid_len, d)?;
        if crate::weights::mem_available_bytes().is_some_and(|n| n < size as u64 + (1 << 30)) {
            return Err("insufficient memory for KV export".into());
        }
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(size).map_err(|e| e.to_string())?;
        self.engine
            .write_kv_rows(start, end, &mut bytes)
            .map_err(|e| e.to_string())?;
        Ok(KvSlicePayload {
            start_pos: start,
            layers: r.start..r.end,
            positions: valid_len,
            heads: d.n_head_kv,
            dim: d.head_dim,
            dtype: "F16".into(),
            checksum: crate::weights::hash_bytes(&bytes),
            bytes,
        })
    }
    pub fn import_kv_range(
        &mut self,
        layers: Range<usize>,
        payload: KvSlicePayload,
    ) -> Result<(), String> {
        if payload.positions != self.pos() {
            return Err("incomplete KV range".into());
        }
        self.import_kv_chunk(layers, 0, payload)
    }
    /// Only contiguous returns can unlock local decode.
    pub fn import_kv_chunk(
        &mut self,
        layers: Range<usize>,
        start: usize,
        payload: KvSlicePayload,
    ) -> Result<(), String> {
        if start != self.imported || self.split != Some(layers.start) || layers.end != self.total()
        {
            return Err("wrong pending suffix".into());
        }
        let count = payload.positions;
        self.engine.import_kv_chunk(layers, start, payload)?;
        self.imported += count;
        if self.imported == self.pos() {
            self.split = None;
        }
        Ok(())
    }
    pub fn context_capacity(&self) -> usize {
        self.owner.context
    }

    /// Reserve a cold, full-model return. As with prefix(), the cursor
    /// advances but all decode/readout stays locked until import completes.
    pub fn begin_remote_prefill(&mut self, n: usize) -> Result<(), String> {
        if self.pos() != 0 {
            return Err("cold handoff requires empty KV".into());
        }
        self.extend_remote_prefill(n)
    }

    /// Preserve a fully committed prefix and lock decode until the
    /// contiguous suffix starting at that cursor has been imported.
    pub fn extend_remote_prefill(&mut self, n: usize) -> Result<(), String> {
        if self.pos() >= n
            || self.pass != 0
            || self.rows != 0
            || self.split.is_some()
            || self.layers() != (0..self.total())
            || self.desc().num_loops != 1
            || !(1..=self.owner.context).contains(&n)
        {
            return Err("invalid remote prefill".into());
        }
        self.imported = self.pos();
        self.split = Some(0);
        self.engine.pos.store(n, Relaxed);
        Ok(())
    }
    /// While only prefix layers are populated, decode is forbidden.
    pub fn prefix(&mut self, ids: &[u32], mid: usize) -> Result<Vec<f32>, String> {
        if !self.owner.range.has_embed
            || !self.owner.range.has_head
            || self.desc().num_loops != 1
            || !(1..self.total()).contains(&mid)
            || self.split.is_some_and(|m| m != mid)
            || (self.split.is_none() && self.pos() != 0)
            || ids.iter().any(|&id| id as usize >= self.desc().n_vocab)
        {
            return Err("invalid pipeline prefix".into());
        }
        self.split = Some(mid);
        self.run(ids, &[], false)
    }
    pub fn desc(&self) -> &ModelDesc {
        &self.owner.plan.desc
    }
    pub fn total(&self) -> usize {
        self.owner.total
    }
    pub fn weights(&self) -> &WeightStore {
        &self.owner.ws
    }
    pub fn memory(&self) -> CtxMem {
        self.engine.ctx_mem()
    }
    pub fn pos(&self) -> usize {
        self.engine.pos()
    }
    pub fn rewind(&mut self, keep: usize) -> Result<(), String> {
        if keep > 0 && self.split.is_some() {
            return Err("partial KV requires full rewind".into());
        }
        if keep == 0 {
            self.imported = 0;
            self.split = None;
        }
        if keep > self.pos() {
            return Err("forward rewind".into());
        }
        // K is overwritten before use. Clear V through the last speculative
        // position because tiled attention may read masked padding.
        self.engine.zero_v(keep, self.pos() + self.rows);
        self.engine.pos.store(keep, Relaxed);
        self.engine.pend[2].store(0, Relaxed);
        self.engine.kv_gen.fetch_add(1, Release);
        self.engine.invalidate_quest_from(keep);
        self.pass = 0;
        self.rows = 0;
        Ok(())
    }
    pub fn tokens(&mut self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        if self.split.is_some()
            || !self.owner.range.has_embed
            || self.pass != 0
            || tokens.iter().any(|&id| id as usize >= self.desc().n_vocab)
        {
            return Err("invalid GGUF token input".into());
        }
        self.run(tokens, &[], true)
    }
    pub fn hidden(&mut self, input: &[f32]) -> Result<Vec<f32>, String> {
        let ne = self.desc().n_embd;
        let n = input.len() / ne;
        if (self.owner.range.has_embed && self.pass == 0)
            || n > 16
            || n * ne != input.len()
            || !input.iter().all(|x| x.is_finite())
        {
            return Err("invalid GGUF hidden input".into());
        }
        self.run(&[0; 16][..n], input, true)
    }
    /// Strict prompt tiles with no readout before the final tile.
    pub fn prompt_tile(
        &mut self,
        ids: &[u32],
        hidden: &[f32],
        last: bool,
    ) -> Result<Vec<f32>, String> {
        let r = self.owner.range;
        if self.split.is_some()
            || !r.has_head
            || self.desc().num_loops != 1
            || (r.has_embed
                && (!hidden.is_empty() || ids.iter().any(|&id| id as usize >= self.desc().n_vocab)))
            || (!r.has_embed
                && (ids.len() > 16
                    || hidden.len() != ids.len() * self.desc().n_embd
                    || hidden.iter().any(|v| !v.is_finite())))
        {
            return Err("invalid prompt tile".into());
        }
        self.run(ids, hidden, last)
    }
    fn run(&mut self, tokens: &[u32], input: &[f32], readout: bool) -> Result<Vec<f32>, String> {
        let n = tokens.len();
        if !(1..=16).contains(&n)
            || n > self.owner.context - self.pos()
            || (self.rows != 0 && n != self.rows)
        {
            return Err("invalid GGUF batch".into());
        }
        let r = self.owner.range;
        let full = r.has_embed && r.has_head && self.split.is_none();
        let d = &self.owner.plan.desc;
        let last = full || self.pass + 1 == d.num_loops;
        let head = readout && last && r.has_head && self.split.is_none();
        let start = self.pass * d.n_blocks;
        let end = self.split.unwrap_or(start + d.n_blocks);
        let e = &mut self.engine;
        if full && head {
            e.verify(&self.pool, tokens);
        } else {
            e.verify_rows::<true, _>(&self.pool, tokens, input, Some(start..end), head);
        }
        if !readout && r.has_head && self.split.is_none() {
            e.commit(n);
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(n * if head { d.n_vocab } else { d.n_embd });
        if head {
            for i in 0..n {
                out.extend_from_slice(e.logits_lane(i));
            }
        } else if e.moe_fused && d.ff_shexp > 0 && !d.layer_is_dense(end - 1) {
            // The next QKV or Head normally performs this deferred reduction.
            // The team has joined, so only its leader needs to finish it.
            let mut leader = std::mem::take(e.threads[0].get_mut());
            e.moe_reduce_into_xin(&mut leader[..n], end - 1, 0, 0, None);
            for lane in &leader[..n] {
                out.extend_from_slice(&lane.xin);
            }
            *e.threads[0].get_mut() = leader;
        } else {
            for i in 0..n {
                // SAFETY: dispatch joined, n <= verify lanes, x2 has n_embd elements per lane.
                let row = unsafe { e.scratch.x2.at(i, 0..d.n_embd) };
                if r.has_head && d.inter_loop_norm_after(end - 1) {
                    let start = out.len();
                    out.resize(start + d.n_embd, 0.);
                    ops::rms_norm_mul(
                        row,
                        e.w(e.plan.out_norm).f32_slice(),
                        &mut out[start..],
                        d.rms_eps,
                    );
                } else {
                    out.extend_from_slice(row);
                }
            }
        }
        if last {
            e.commit(n);
            self.pass = 0;
            self.rows = 0;
        } else {
            self.pass += 1;
            self.rows = n;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod w5c_tests {
    use super::*;
    use crate::desc::{Arch, ModelDesc};
    use crate::testkit::{GgufWriter, MINI_DENSE_FF};
    use crate::weights::{Backing, LoadOptions, Verify, WeightStore};
    use gguf::{GgmlType, Gguf};
    use sched::Pool;
    use std::path::Path;
    use std::time::{Duration, Instant};

    fn same_bits(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    #[test]
    #[ignore = "Adreno with OXE_VK_ATTN=1 and OXE_VK_VERIFY=1"]
    fn live_verify_schedule() {
        let path = std::env::temp_dir().join(format!("verify-{}.gguf", std::process::id()));
        write_shape(&path, false, 8, 1, 128);
        let (plan, ws, pool) = load_test_parts(&path, 4);
        for pos in [257, 3073] {
            let mut e = Engine::with_options(
                &plan,
                &ws,
                EngineConfig {
                    n_ctx: 4096,
                    ..cfg512()
                },
                EngineOptions {
                    verify_lanes: 8,
                    mtp: None,
                    kv_type: Some(KvType::KV8),
                },
            )
            .unwrap();
            let prefix: Vec<_> = (0..pos).map(|i| (i % 64) as u32).collect();
            e.prefill_state_only(&pool, &prefix, 128);
            let snap = e.save_recurrent();
            let toks = [7, 19, 31, 45, 12, 23, 51, 60];
            let plain = toks.map(|x| e.step(&pool, x));
            e.restore_recurrent(&snap);
            crate::vk_attn::set_last_ok(false);
            assert_eq!(&e.verify(&pool, &toks)[..8], &plain);
            assert!(!crate::vk_attn::last_ok());
            e.restore_recurrent(&snap);
            e.set_fast_config(0.1, 0., 0, false);
            let mut reference = None;
            for overlap in [false, true, true, false] {
                e.overlap_verify_kv8 = overlap;
                crate::vk_attn::set_last_ok(false);
                let ids = e.verify(&pool, &toks);
                assert!(crate::vk_attn::last_ok());
                assert!((0..8).all(|ln| e.logits_lane(ln).iter().all(|v| v.is_finite())));
                let logits: Vec<_> = (0..8)
                    .flat_map(|ln| e.logits_lane(ln).iter().map(|x| x.to_bits()))
                    .collect();
                assert!(reference.get_or_insert_with(|| logits.clone()) == &logits);
                e.restore_recurrent(&snap);
                let now = std::time::Instant::now();
                for _ in 0..48 {
                    assert_eq!(e.verify(&pool, &toks), ids);
                    e.restore_recurrent(&snap);
                }
                eprintln!(
                    "pos={pos} overlap={overlap} tok/s={:.3}",
                    384. / now.elapsed().as_secs_f64()
                );
            }
        }
        std::fs::remove_file(path).unwrap();
    }

    fn write_minicpm5_6layer_model(path: &Path) {
        write_router_fixture(path, false);
    }

    fn write_router_fixture(path: &Path, packed: bool) {
        write_router_width(path, packed, 8);
    }

    #[test]
    fn minicpm5_fast_sparse_threshold_and_exact_copy() {
        let dir = std::env::temp_dir().join(format!("oxe-fast-copy-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("router.gguf");
        write_router_width(&path, false, 16);
        let (plan, ws, pool) = load_test_parts(&path, 2);
        let mut e = Engine::with_options(
            &plan,
            &ws,
            cfg512(),
            EngineOptions {
                verify_lanes: 8,
                mtp: None,
                kv_type: None,
            },
        )
        .unwrap();
        e.set_attn_fused(false);
        e.attn_tiled = true;
        e.attn_fused_ch = 512;
        // Reconfiguration must clear eligibility for the optional Metal
        // router before a strict replay or an exact-copy request.
        for (mut candidate, width) in [
            (FastModeV2Config::fast(), 10),
            (FastModeV2Config::turbo(), 8),
        ] {
            e.set_fast_config_v2(candidate);
            assert_eq!(e.mini_metal_k, width);
            assert_eq!(e.mini_verify_mode(false), (true, width));
            assert_eq!(e.mini_verify_mode(true), (false, 0));
            e.set_fast_config_v2(FastModeV2Config::strict());
            assert_eq!(e.mini_metal_k, 0);
            assert_eq!(e.mini_verify_mode(false), (false, 0));
            candidate.moe_edge_first = 4;
            e.set_fast_config_v2(candidate);
            assert_eq!(e.mini_metal_k, 0);
            candidate.moe_edge_first = 3;
            candidate.relax_delta = 0.;
            e.set_fast_config_v2(candidate);
            assert_eq!(e.mini_metal_k, 0);
        }
        let mut s_plain = String::from("kv=f16");
        append_mini_metal_state_tag(&mut s_plain, false, false);
        let mut s_pruned = String::from("kv=f16");
        append_mini_metal_state_tag(&mut s_pruned, false, true);
        assert_ne!(s_plain, s_pruned);
        assert!(s_pruned.ends_with("-prune-k10-k8-e3-2-v1"));
        let mut s_both = String::from("kv=f16");
        append_mini_metal_state_tag(&mut s_both, true, true);
        assert!(s_both.ends_with("-split256-v1-prune-k10-k8-e3-2-v1"));
        let mut cfg = FastModeV2Config::fast();
        cfg.moe_k_mid = 14;
        cfg.moe_k_floor = 14;
        cfg.allow_oxq3p = false;
        e.set_fast_config_v2(cfg);
        assert!(!e.use_cpm_store(false, true));
        e.relax_delta = 0.;
        {
            let _head = e.argmax_head_scope();
            assert!(e.replay_kind() == VerifyKind::FastReplay);
            e.set_fast_config_v2(FastModeV2Config::strict());
            assert!(e.replay_kind() == VerifyKind::Copy);
            e.set_fast_config_v2(cfg);
            assert!(e.replay_kind() == VerifyKind::Copy);
        }
        e.cpm_decode = true;
        assert!(e.use_cpm_store(false, false));
        assert!(e.use_cpm_store(false, true));
        e.relax_delta = 0.;
        assert!(!e.use_cpm_store(false, true));
        assert!(!e.pruned_copy());
        let mut turbo_exact = FastModeV2Config::turbo();
        turbo_exact.moe_k_mid = 11;
        turbo_exact.moe_k_floor = 11;
        turbo_exact.relax_delta = 0.0;
        e.set_fast_config_v2(turbo_exact);
        assert!(!e.pruned_copy());
        turbo_exact.pruned_copy_exact = true;
        e.set_fast_config_v2(turbo_exact);
        assert!(e.pruned_copy());
        let mut relaxed_cfg = FastModeV2Config::fast();
        relaxed_cfg.relax_delta = 0.55;
        e.set_fast_config_v2(relaxed_cfg);
        {
            let _head = e.argmax_head_scope();
            assert!(!e.relaxed_copy_verify_active());
            relaxed_cfg.relaxed_copy_verify = true;
            e.set_fast_config_v2(relaxed_cfg);
            assert!(e.relaxed_copy_verify_active());
            e.set_fast_config_v2(FastModeV2Config::strict());
            assert!(!e.relaxed_copy_verify_active());
            assert!(!e.pruned_copy());
        }
        e.set_fast_config_v2(cfg);
        e.cpm_decode = true;
        assert!(!e.use_cpm_store(true, true));
        assert!(!e.use_cpm_store(true, false));
        e.moe_k_floor = 12;
        assert!(!e.use_cpm_store(false, true));
        assert!(e.use_cpm_store(false, false));
        e.set_fast_config_v2(cfg);
        assert!(!e.use_cpm_store(false, true));
        assert!(!e.fused_at(2048, 1));
        assert!(!e.fused_at(2048, 8));
        assert!(e.fused_at(4096, 1));
        assert!(e.fused_at(4103, 8));
        let mut t = 7;
        let gold: Vec<_> = (0..8)
            .map(|_| {
                t = e.step(&pool, t);
                t
            })
            .collect();
        for _ in 0..2 {
            e.reset();
            assert_eq!(
                e.verify_context_copy(&pool, 7, &gold[..7], |_| false)
                    .unwrap(),
                gold
            );
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    fn write_router_width(path: &Path, packed: bool, k_used: u64) {
        write_shape(path, packed, k_used, 2, 64);
    }
    fn write_shape(path: &Path, packed: bool, k_used: u64, nkvh: u64, hd: u64) {
        let mut w = GgufWriter {
            kv: vec![],
            n_kv: 0,
            tensors: vec![],
        };
        let a = "minicpm5_moe";
        let vocab = 64u64;
        let e = 256u64;
        let nh = 8u64;
        let aw = nh * hd;
        let kvw = nkvh * hd;
        let n_exp = 128u64;
        let ff_exp = 256u64;
        let n_layer = 6u64;

        w.str("general.architecture", a);
        w.u32("general.alignment", 32);
        for (k, v) in [
            ("block_count", n_layer as u32),
            ("leading_dense_block_count", 1),
            ("embedding_length", e as u32),
            ("feed_forward_length", MINI_DENSE_FF as u32),
            ("attention.head_count", nh as u32),
            ("attention.head_count_kv", nkvh as u32),
            ("attention.key_length", hd as u32),
            ("attention.value_length", hd as u32),
            ("rope.dimension_count", hd as u32),
            ("context_length", if packed { 32768 } else { 4096 }),
            ("expert_count", n_exp as u32),
            ("expert_used_count", k_used as u32),
            ("expert_shared_count", 1),
            ("expert_feed_forward_length", ff_exp as u32),
            ("expert_gating_func", 2),
        ] {
            w.u32(&format!("{a}.{k}"), v);
        }
        w.f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-6);
        w.f32(&format!("{a}.rope.freq_base"), 5_000_000.0);
        w.bool(&format!("{a}.expert_weights_norm"), true);
        w.f32(&format!("{a}.expert_weights_scale"), 3.66);

        let (q4, q6, f32_) = (GgmlType::Q4_K, GgmlType::Q6_K, GgmlType::F32);
        // Zero-mean signed Q8_0 embeddings so distinct tokens have near-orthogonal vectors and
        // route to distinct experts at l >= 4 (unlike biased Q4_K testkit embeddings).
        {
            let blocks_per_row = (e / 32) as usize;
            let mut emb = Vec::with_capacity(vocab as usize * blocks_per_row * 34);
            let mut st = 0x1234_5678_9abc_def1u64;
            let scale_f16: u16 = 0x2c00; // f16 0.0625
            for _ in 0..(vocab as usize * blocks_per_row) {
                emb.extend_from_slice(&scale_f16.to_le_bytes());
                for _ in 0..32 {
                    st = st
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    emb.push((st >> 56) as u8);
                }
            }
            w.tensors.push((
                "token_embd.weight".into(),
                vec![e, vocab],
                GgmlType::Q8_0,
                emb,
            ));
        }
        w.tensor("output_norm.weight", &[e], f32_, 102);
        w.tensor("output.weight", &[e, vocab], q6, 103);

        for il in 0..n_layer {
            let p = |s: &str| format!("blk.{il}.{s}");
            let s = 400 * (il + 1);
            w.tensor(&p("attn_norm.weight"), &[e], f32_, s);
            w.tensor(&p("attn_q.weight"), &[e, aw], q4, s + 1);
            w.tensor(&p("attn_gate.weight"), &[e, aw], q4, s + 2);
            w.tensor(&p("attn_k.weight"), &[e, kvw], q4, s + 3);
            w.tensor(&p("attn_v.weight"), &[e, kvw], q6, s + 4);
            w.tensor(&p("attn_output.weight"), &[aw, e], q4, s + 5);
            w.tensor(&p("ffn_norm.weight"), &[e], f32_, s + 6);
            if il == 0 {
                w.tensor(&p("ffn_gate.weight"), &[e, MINI_DENSE_FF], q4, s + 7);
                w.tensor(&p("ffn_up.weight"), &[e, MINI_DENSE_FF], q4, s + 8);
                w.tensor(&p("ffn_down.weight"), &[MINI_DENSE_FF, e], q6, s + 9);
            } else {
                // Give router non-periodic pseudo-random weights and zero selection bias so
                // distinct tokens route to diverse experts (exercising lane-drop >= 4 unique experts).
                let r_elems = (e * n_exp) as usize;
                let mut r_bytes = Vec::with_capacity(r_elems * 4);
                let mut st = (s + 10).wrapping_mul(6364136223846793005).wrapping_add(1);
                for _ in 0..r_elems {
                    st = st
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let v = (((st >> 40) as f32) * (2.0 / 16_777_216.0) - 1.0) * 0.5;
                    let v = if packed {
                        f32::from_bits(v.to_bits() & 0xffff0000)
                    } else {
                        v
                    };
                    r_bytes.extend_from_slice(&v.to_le_bytes());
                }
                w.tensors
                    .push((p("ffn_gate_inp.weight"), vec![e, n_exp], f32_, r_bytes));
                w.tensors.push((
                    p("exp_probs_b.bias"),
                    vec![n_exp],
                    f32_,
                    vec![0u8; (n_exp as usize) * 4],
                ));
                w.tensor(&p("ffn_gate_exps.weight"), &[e, ff_exp, n_exp], q4, s + 12);
                w.tensor(&p("ffn_up_exps.weight"), &[e, ff_exp, n_exp], q4, s + 13);
                w.tensor(&p("ffn_down_exps.weight"), &[ff_exp, e, n_exp], q6, s + 14);
                w.tensor(&p("ffn_gate_shexp.weight"), &[e, ff_exp], q4, s + 15);
                w.tensor(&p("ffn_up_shexp.weight"), &[e, ff_exp], q4, s + 16);
                w.tensor(&p("ffn_down_shexp.weight"), &[ff_exp, e], q6, s + 17);
            }
        }
        w.write(path);
    }

    pub(super) fn write_nanbeige_mini_model(path: &Path, skip_loop_final_norm: bool) {
        write_nanbeige_gqa(path, skip_loop_final_norm, 2, 4);
    }

    fn write_nanbeige_gqa(path: &Path, skip_loop_final_norm: bool, nkvh: u64, group: u64) {
        let mut w = GgufWriter {
            kv: vec![],
            n_kv: 0,
            tensors: vec![],
        };
        let a = "nanbeige";
        let vocab = 64u64;
        let e = 256u64;
        let nh = nkvh * group;
        let hd = 64u64;
        let aw = nh * hd;
        let kvw = nkvh * hd;
        let ff = 512u64;
        let n_blocks = 2u64;

        w.str("general.architecture", a);
        w.u32("general.alignment", 32);
        for (k, v) in [
            ("block_count", n_blocks as u32),
            ("num_loops", 2),
            ("skip_loop_final_norm", u32::from(skip_loop_final_norm)),
            ("embedding_length", e as u32),
            ("feed_forward_length", ff as u32),
            ("attention.head_count", nh as u32),
            ("attention.head_count_kv", nkvh as u32),
            ("attention.key_length", hd as u32),
            ("attention.value_length", hd as u32),
            ("rope.dimension_count", hd as u32),
            ("context_length", 4096),
            ("vocab_size", vocab as u32),
        ] {
            w.u32(&format!("{a}.{k}"), v);
        }
        w.f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-5);
        w.f32(&format!("{a}.rope.freq_base"), 120_000_000.0);

        let (q6, q8, f32_) = (GgmlType::Q6_K, GgmlType::Q8_0, GgmlType::F32);
        w.tensor("token_embd.weight", &[e, vocab], q8, 201);
        w.tensor("output_norm.weight", &[e], f32_, 202);
        w.tensor("output.weight", &[e, vocab], q8, 203);

        for il in 0..n_blocks {
            let p = |s: &str| format!("blk.{il}.{s}");
            let s = 500 * (il + 1);
            w.tensor(&p("attn_norm.weight"), &[e], f32_, s);
            w.tensor(&p("attn_q.weight"), &[e, aw], q8, s + 1);
            w.tensor(&p("attn_k.weight"), &[e, kvw], q8, s + 2);
            w.tensor(&p("attn_v.weight"), &[e, kvw], q8, s + 3);
            w.tensor(&p("attn_output.weight"), &[aw, e], q6, s + 4);
            w.tensor(&p("ffn_norm.weight"), &[e], f32_, s + 5);
            w.tensor(&p("ffn_gate.weight"), &[e, ff], q6, s + 6);
            w.tensor(&p("ffn_up.weight"), &[e, ff], q6, s + 7);
            w.tensor(&p("ffn_down.weight"), &[ff, e], q6, s + 8);
        }
        w.write(path);
    }

    pub(super) fn load_test_parts(path: &Path, nth: usize) -> (Plan, WeightStore, Pool) {
        let g = Gguf::open(path).unwrap();
        let desc = ModelDesc::from_header(&g.header).unwrap();
        let plan = Plan::build(&g.header, &desc, nth, 512).unwrap();
        plan.check_coverage().unwrap();
        let opt = LoadOptions {
            backing: Backing::Anon,
            verify: Verify::None,
            threads: 2,
            cache_dir: None,
            progress: false,
            thp_collapse: false,
            mlock: false,
            sha_from_env: false,
            tight_mini: None,
            fault_in: None,
            cancel: None,
        };
        let ws = WeightStore::load(g, &plan, &opt).unwrap();
        let avail = std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(1);
        let cpus: Vec<usize> = (0..nth).map(|i| avail - 1 - (i % avail)).collect();
        let pool = Pool::new(&cpus, Duration::from_micros(50)).unwrap();
        (plan, ws, pool)
    }

    #[test]
    fn triforce_and_packed_router_match_full_kv_decode() {
        let dir = std::env::temp_dir().join(format!("oxe-triforce-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("fixture.gguf");
        write_router_fixture(&path, true);
        let g = Gguf::open(&path).unwrap();
        let desc = ModelDesc::from_header(&g.header).unwrap();
        let n_ctx = 16640;
        let plan = Plan::build(&g.header, &desc, 4, n_ctx).unwrap();
        let ws = WeightStore::load(
            g,
            &plan,
            &LoadOptions {
                cache_dir: Some(dir.join("cache")),
                progress: false,
                threads: 4,
                backing: Backing::Anon,
                ..Default::default()
            },
        )
        .unwrap();
        let pool = Pool::new(&[0, 1, 2, 3], Duration::from_micros(50)).unwrap();
        let make = || {
            Engine::with_options(
                &plan,
                &ws,
                EngineConfig { n_ctx, ..cfg512() },
                EngineOptions {
                    verify_lanes: 7,
                    mtp: None,
                    kv_type: Some(KvType::F16),
                },
            )
            .unwrap()
        };
        let mut draft = make();
        let mut plain = make();
        plain.packed_routers.clear();
        draft.packed_routers = pack_routers(&plan, &ws);
        assert_eq!(draft.packed_routers.iter().flatten().count(), 5);
        assert!(draft.triforce_greedy(&pool, 7, 6).is_none());
        // Identical finite, synthetic F16 history, without quadratic prefill.
        let pos = 16381;
        let pattern: Vec<_> = (0..4093u16)
            .flat_map(|i| ((i.wrapping_mul(37) & 0x8fff) | 0x3000).to_le_bytes())
            .collect();
        for eng in [&draft, &plain] {
            let mut data = std::io::Cursor::new(
                pattern
                    .iter()
                    .copied()
                    .cycle()
                    .take(pos * eng.kv_row_bytes())
                    .collect::<Vec<_>>(),
            );
            eng.read_kv_rows(0, pos, &mut data).unwrap();
            eng.pos.store(pos, Relaxed);
        }
        let mut token = 7;
        for depth in [4, 6, 5] {
            let winners = draft.triforce_greedy(&pool, token, depth).unwrap();
            assert!(!draft.drafting_quest);
            assert!(draft.quest_synced_pos.load(Relaxed) >= 16320);
            for (i, g) in winners.into_iter().enumerate() {
                token = plain.step(&pool, token);
                assert_eq!(token, g);
                assert!(same_bits(plain.logits(), draft.logits_lane(i)));
            }
            assert_eq!(draft.pos(), plain.pos());
            let committed = |e: &Engine| {
                let mut rows = Vec::new();
                e.write_kv_rows(pos, e.pos(), &mut rows).unwrap();
                rows
            };
            assert_eq!(committed(&draft), committed(&plain));
        }
        assert_eq!(draft.step(&pool, token), plain.step(&pool, token));
        assert!(same_bits(draft.logits(), plain.logits()));
        std::fs::remove_dir_all(dir).unwrap();
    }

    fn cfg512() -> EngineConfig {
        EngineConfig {
            n_ctx: 512,
            logits: true,
            trace: false,
            profile: false,
        }
    }

    #[test]
    fn mini_greedy_candidates_use_only_returned_scores() {
        let top = [9, 3, 1.5f32.to_bits(), (-0.0f32).to_bits()];
        assert_eq!(mini_candidate_score(top, 9), 1.5);
        assert_eq!(mini_candidate_score(top, 3).to_bits(), (-0.0f32).to_bits());
        assert_eq!(mini_candidate_score(top, 1), f32::NEG_INFINITY);
    }

    #[test]
    fn head_top2_matches_scalar_across_tiles() {
        let check = |row: &[f32]| {
            let empty = (f32::NEG_INFINITY, u32::MAX);
            let (mut best, mut second) = (empty, empty);
            for (i, &v) in row.iter().enumerate() {
                if v > best.0 {
                    second = best;
                    best = (v, i as u32);
                } else if v > second.0 {
                    second = (v, i as u32);
                }
            }
            let bits = |(v, i): (f32, u32)| (v.to_bits(), i);
            for width in [15, 16, 257, row.len()] {
                let (mut a, mut b) = (empty, empty);
                for (i, part) in row.chunks(width).enumerate() {
                    head_top2(part, i * width, &mut a, &mut b);
                }
                assert_eq!((bits(a), bits(b)), (bits(best), bits(second)));
            }
        };
        let mut row = vec![f32::NEG_INFINITY; 152_065];
        row[0] = f32::NAN;
        check(&row);
        for (i, x) in [
            (256, -0.0),
            (257, 0.0),
            (152_064, 1.0),
            (45, 1.0),
            (1024, f32::INFINITY),
            (1025, f32::INFINITY),
        ] {
            row[i] = x;
            check(&row);
        }
    }

    /// Compare stdout from separate OXE_ASM_KERNELS=off/on builds. Keep the
    /// same committed prefix while varying the verify width.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn wave4_engine_transcript() {
        let dir = std::env::temp_dir().join(format!("oxe-wave4-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for name in ["dense", "moe", "minicpm5"] {
            let path = dir.join(format!("{name}.gguf"));
            match name {
                "dense" => crate::testkit::mini_dense_model(&path),
                "moe" => crate::testkit::mini_model(&path),
                _ => crate::testkit::mini_minicpm5_model(&path),
            }
            let (plan, ws, pool) = load_test_parts(&path, 2);
            for kv in [KvType::F16, KvType::KV8] {
                let eng = Engine::with_options(
                    &plan,
                    &ws,
                    cfg512(),
                    EngineOptions {
                        verify_lanes: 16,
                        mtp: None,
                        kv_type: Some(kv),
                    },
                )
                .unwrap();
                let record = |phase: &str, n: usize, i: usize, tok: u32, row: &[f32]| {
                    assert!(row.iter().all(|x| x.is_finite()));
                    println!(
                        "wave4 {name} {kv:?} {phase} {n} {i} {tok} {:?}",
                        row.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
                    );
                };
                let prompt = [3, 5, 7, 11, 13, 17, 19, 23, 29, 2, 4, 6, 8, 10, 12, 14, 16];
                let t = eng.prefill(&pool, &prompt, 12).unwrap();
                record("prefill", prompt.len(), 0, t, eng.logits());
                let t = eng.step(&pool, t);
                record("decode", 1, 0, t, eng.logits());
                let mut inputs = prompt;
                inputs[0] = t;
                for n in 1..=16 {
                    let tokens = eng.verify(&pool, &inputs[..n]);
                    for (i, &tok) in tokens[..n].iter().enumerate() {
                        record("verify", n, i, tok, eng.logits_lane(i));
                    }
                }
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Run with --nocapture to compare every logit bit and greedy token across builds.
    #[test]
    fn wave2_engine_transcript() {
        let dir = std::env::temp_dir().join(format!("oxe-wave2-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for name in ["minicpm5", "nanbeige", "mha", "gqa3", "qwen35moe", "dense"] {
            let path = dir.join(format!("{name}.gguf"));
            match name {
                "minicpm5" => crate::testkit::mini_minicpm5_model(&path),
                "nanbeige" => write_nanbeige_mini_model(&path, false),
                "mha" => write_nanbeige_gqa(&path, false, 4, 1),
                "gqa3" => write_nanbeige_gqa(&path, false, 4, 3),
                "qwen35moe" => crate::testkit::mini_model(&path),
                _ => crate::testkit::mini_dense_model(&path),
            }
            let (plan, ws, pool) = load_test_parts(&path, 2);
            for fused in [false, true] {
                let mut eng = Engine::with_options(
                    &plan,
                    &ws,
                    cfg512(),
                    EngineOptions {
                        verify_lanes: 8,
                        mtp: None,
                        kv_type: Some(KvType::KV8),
                    },
                )
                .unwrap();
                eng.set_attn_fused(fused);
                eng.set_attn_fused_min_kv(0, 0);
                eng.attn_min_kv = 0;
                let record = |token: u32, row: &[f32]| {
                    assert!(row.iter().all(|v| v.is_finite()));
                    let best = (0..row.len())
                        .reduce(|i, j| if row[j] > row[i] { j } else { i })
                        .unwrap();
                    assert_eq!(token as usize, best);
                    println!(
                        "wave2 {name} {fused} {token} {:?}",
                        row.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                    );
                };
                let mut tok = eng
                    .prefill(&pool, &[3, 5, 7, 11, 13, 17, 19, 23, 29], 9)
                    .unwrap();
                record(tok, eng.logits());
                for _ in 0..4 {
                    tok = eng.step(&pool, tok);
                    record(tok, eng.logits());
                }
                let tokens = eng.verify(&pool, &[tok, 7, 11, 13, 17, 19, 23, 29]);
                for (lane, &token) in tokens[..8].iter().enumerate() {
                    record(token, eng.logits_lane(lane));
                }
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn horizon_binary_0ulp_walk_and_committed_kv() {
        use crate::dflash::{horizon::select_binary, CandidateTree};
        let dir = std::env::temp_dir().join(format!("oxe-horizon2-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("target.gguf");
        write_minicpm5_6layer_model(&file);
        let (plan, ws, pool) = load_test_parts(&file, 2);
        for kv_type in [None, Some(KvType::KV8)] {
            let make = || {
                let eng = Engine::with_options(
                    &plan,
                    &ws,
                    cfg512(),
                    EngineOptions {
                        verify_lanes: 16,
                        kv_type,
                        mtp: None,
                    },
                )
                .unwrap();
                for tok in [3, 11, 27, 5, 42] {
                    eng.step(&pool, tok);
                }
                eng
            };
            let state = |e: &Engine| {
                let mut bytes = Vec::new();
                e.write_state(&mut bytes).unwrap();
                bytes
            };
            let serial = make();
            let base = serial.pos();
            let mut greedy = vec![7];
            let mut states = vec![state(&serial)];
            let mut logits = Vec::new();
            for i in 0..=16 {
                greedy.push(serial.step(&pool, greedy[i]));
                logits.push(serial.logits().to_vec());
                states.push(state(&serial));
            }
            let eng = make();
            let branch = make();
            let check = |tree: crate::dflash::DsparkTreeDraft, expected: usize| {
                let spec = fattn::TreeSpec::from_parents(&tree.parents[..tree.len]).unwrap();
                for lane in 0..tree.len {
                    assert_eq!(spec.depth[lane], tree.depth[lane]);
                    let mut mask = 0u16;
                    let mut node = lane;
                    for depth in (0..=tree.depth[lane] as usize).rev() {
                        assert_eq!(spec.anc[lane][depth] as usize, node);
                        mask |= 1 << node;
                        if depth > 0 {
                            node = tree.parents[node] as usize;
                        }
                    }
                    assert_eq!(spec.mask[lane], mask);
                }
                eng.read_state(&mut states[0].as_slice(), base).unwrap();
                let g = eng.verify_tree(&pool, &tree.tokens[..tree.len], &tree.parents[..tree.len]);
                // Reuse serial prefixes. Only divergent suffixes need extra
                // steps, and one traversal per leaf covers all ancestor rows.
                for leaf in 0..tree.len {
                    if tree.parents[..tree.len].contains(&(leaf as i32)) {
                        continue;
                    }
                    let mut diverged = false;
                    for (d, &ancestor) in spec.anc[leaf][..=tree.depth[leaf] as usize]
                        .iter()
                        .enumerate()
                    {
                        let lane = ancestor as usize;
                        if !diverged && tree.tokens[lane] != greedy[d] {
                            branch
                                .read_state(&mut states[d].as_slice(), base + d)
                                .unwrap();
                            diverged = true;
                        }
                        let expected = if diverged {
                            branch.step(&pool, tree.tokens[lane]);
                            branch.logits()
                        } else {
                            &logits[d]
                        };
                        assert!(same_bits(eng.logits_lane(lane), expected), "lane={lane}");
                    }
                }
                let mut path = [0; MAX_LANES];
                let mut out = Vec::new();
                let m = tree.walk_verified(&eng, &g[..tree.len], &mut path, &mut out);
                assert_eq!(m, expected);
                assert_eq!(out, greedy[1..=m]);
                eng.commit_tree(&path[..m]);
                assert_eq!(eng.pos(), base + m);
                assert!(
                    state(&eng) == states[m],
                    "KV width={} committed={m}",
                    tree.len
                );
                assert_eq!(eng.step(&pool, greedy[m]), greedy[m + 1]);
                assert!(same_bits(eng.logits(), &logits[m]));
                assert!(state(&eng) == states[m + 1]);
            };
            // A history proposal first disagrees at each possible draft depth.
            // Full survival keeps all rows eligible for route pricing. The
            // witness can suppress descendants, never the correction itself.
            let mut fused = make();
            fused.route_forest = true;
            fused.reject_witness = true;
            let _head = fused.argmax_head_scope();
            for reject in 1..=16 {
                fused.read_state(&mut states[0].as_slice(), base).unwrap();
                let mut tokens = greedy[..16].to_vec();
                if reject < 16 {
                    tokens[reject] ^= 1;
                }
                let (got, active) = fused.verify_with_survivals(&pool, &tokens, None, &[1.; 16]);
                if cfg!(target_os = "linux") {
                    assert_eq!(active, reject);
                }
                assert_eq!(&got[..reject], &greedy[1..=reject]);
                for (i, &token) in got[..reject].iter().enumerate() {
                    assert_eq!(
                        fused.gather_argmax_val(i).1.to_bits(),
                        logits[i][token as usize].to_bits()
                    );
                }
                fused.commit(reject);
                assert!(state(&fused) == states[reject]);
            }
            for reject in 1..=15 {
                fused.read_state(&mut states[0].as_slice(), base).unwrap();
                let mut hint = greedy[1..16].to_vec();
                hint[reject - 1] ^= 1;
                let mut c = CandidateTree::root_only(greedy[0]);
                let mut sources = crate::dflash::horizon::FusionSources::neural(&c);
                sources.workspace(&mut c, &[(3, &hint)]);
                let plan = crate::dflash::horizon::AdaptiveTreeBudget::default().select(
                    &c,
                    16,
                    &sources,
                    |_, _| 1.,
                );
                assert_eq!(plan.len, 16);
                let tree = crate::spec_tree::Tree::from_graph(
                    &plan.tokens.map(|t| t as i32),
                    &plan.parents,
                )
                .unwrap();
                let (got, active) = fused.verify_with_survivals(
                    &pool,
                    tree.tokens(),
                    Some(tree.parents()),
                    &[1.; 16],
                );
                let path = tree.walk_active(active, |i, _| got[i]);
                assert_eq!(path.output(), &greedy[1..=reject]);
                for &lane in path.lanes() {
                    assert!(same_bits(fused.logits_lane(lane), &logits[lane]));
                }
                fused.commit_tree(path.lanes());
                assert!(state(&fused) == states[reject]);
                assert_eq!(fused.step(&pool, greedy[reject]), greedy[reject + 1]);
                assert!(state(&fused) == states[reject + 1]);
            }
            // Every legal chain width, including the anchor-only fallback.
            let controller = crate::dflash::horizon::AdaptiveTreeBudget::default();
            let mut c = CandidateTree::root_only(greedy[0]);
            for (i, &tok) in greedy.iter().enumerate().take(16).skip(1) {
                c.push(i - 1, tok, 0.98).unwrap();
            }
            let sources = crate::dflash::horizon::FusionSources::neural(&c);
            for width in 1..=16 {
                let t = controller.select(&c, width, &sources, |_, _| 1.);
                assert_eq!(t.len, width);
                check(t.to_dspark_tree(), width);
            }
            // Force a non-first winner for every feasible binary and
            // ternary width. Vary the shared prefix through depths 1–3.
            for arity in 2..=3 {
                for width in arity + 1..=16 {
                    let depth = 1 + (width - arity - 1) % 3;
                    let mut c = CandidateTree::root_only(greedy[0]);
                    for (i, &tok) in greedy.iter().enumerate().take(depth).skip(1) {
                        c.push(i - 1, tok, 0.99).unwrap();
                    }
                    for side in 1..arity {
                        let wrong = (greedy[depth] + side as u32) % plan.desc.n_vocab as u32;
                        c.push(depth - 1, wrong, 0.5).unwrap();
                    }
                    let committed = width - arity + 1;
                    let mut parent = depth - 1;
                    for &tok in &greedy[depth..committed] {
                        parent = c.push(parent, tok, 0.46).unwrap();
                    }
                    let sources = crate::dflash::horizon::FusionSources::neural(&c);
                    let t = controller.select(&c, width, &sources, |_, _| 1.);
                    assert_eq!((t.len, t.n_siblings), (width, arity - 1));
                    check(t.to_dspark_tree(), committed);
                }
            }
            // Exercise all three sources as winners plus a root correction.
            // The workspace and episodic paths have distinct first edges.
            for winner in 0..4 {
                let token = |source| {
                    if winner == source {
                        greedy[1]
                    } else {
                        (greedy[1] + 1 + source) % plan.desc.n_vocab as u32
                    }
                };
                let mut c = CandidateTree::root_only(greedy[0]);
                c.push(0, token(0), 0.93).unwrap();
                c.push(1, greedy[2], 0.88).unwrap();
                let mut sources = crate::dflash::horizon::FusionSources::neural(&c);
                sources.workspace(&mut c, &[(9, &[token(1), greedy[2], greedy[3]])]);
                let mut mem = crate::episodic::EpisodicDraftMemory::new_with_enabled(true);
                mem.observe_verify_linear(&[5, 42], &[greedy[0], token(0)], 0, token(2), 5, None);
                let ep = crate::episodic::merge_episodic_into_candidate_tree(
                    &mem,
                    &[5, 42],
                    None,
                    32,
                    &mut c,
                );
                assert_eq!(ep.injected, 1);
                sources.episodic(ep.touched_mask);
                let t = controller.select(&c, 16, &sources, |_, _| 1.);
                assert_eq!(t.n_siblings, 2);
                check(t.to_dspark_tree(), [3, 4, 2, 1][winner as usize]);
            }
            for fork in 1..=7 {
                // Make either child win or force a correction. Both paths
                // continue to depth seven, even when the first child loses.
                for winner in 0..3 {
                    let mut c = CandidateTree::root_only(greedy[0]);
                    for (i, &tok) in greedy.iter().enumerate().take(fork).skip(1) {
                        c.push(i - 1, tok, 0.99).unwrap();
                    }
                    for side in 0..2 {
                        let mut parent = fork - 1;
                        for (i, &tok) in greedy.iter().enumerate().take(8).skip(fork) {
                            let t = if i == fork && side != winner {
                                (tok + side + 1) % plan.desc.n_vocab as u32
                            } else {
                                tok
                            };
                            parent = c.push(parent, t, 0.50 - side as f32 * 0.02).unwrap();
                        }
                    }
                    let tree = select_binary(&c, 16).to_dspark_tree();
                    assert_eq!(tree.len, c.len);
                    assert_eq!(tree.len, 16 - fork);
                    check(tree, if winner == 2 { fork } else { 8 });
                }
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn restricted_head_forward_bits() {
        let dir = std::env::temp_dir().join(format!("oxe-legal-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for nanbeige in [false, true] {
            let path = dir.join(format!("{nanbeige}.gguf"));
            if nanbeige {
                write_nanbeige_mini_model(&path, false);
            } else {
                write_minicpm5_6layer_model(&path);
            }
            let (plan, ws, pool) = load_test_parts(&path, 4);
            let make = || {
                Engine::with_options(
                    &plan,
                    &ws,
                    cfg512(),
                    EngineOptions {
                        verify_lanes: 8,
                        mtp: None,
                        kv_type: None,
                    },
                )
                .unwrap()
            };
            let full = make();
            let mut sparse = make();
            let ids = vec![0, 1, 8, 31, plan.desc.n_vocab as u32 - 1];
            let check = |a: &[f32], b: &[f32]| {
                for &id in &ids {
                    assert_eq!(a[id as usize].to_bits(), b[id as usize].to_bits());
                }
            };
            full.prefill(&pool, &[7, 4, 5], 8);
            sparse.with_head_rows(std::slice::from_ref(&ids), |e| {
                e.prefill(&pool, &[7, 4, 5], 8)
            });
            check(full.logits(), sparse.logits());
            full.step(&pool, 9);
            sparse.with_head_rows(std::slice::from_ref(&ids), |e| e.step(&pool, 9));
            check(full.logits(), sparse.logits());
            let toks = [4, 23, 5, 17, 9];
            let parents = [-1, 0, 1, 0, 3];
            full.verify_tree(&pool, &toks, &parents);
            sparse.with_head_rows(
                &[ids.clone(), vec![], ids.clone(), vec![], ids.clone()],
                |e| e.verify_tree(&pool, &toks, &parents),
            );
            for ln in [0, 2, 4] {
                check(full.logits_lane(ln), sparse.logits_lane(ln));
            }
            for e in [&full, &sparse] {
                e.commit_tree(&[0, 3, 4]);
                e.step(&pool, 13);
            }
            assert!(same_bits(full.logits(), sparse.logits()));
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    #[expect(clippy::needless_range_loop)]
    fn minicpm5_verify_tree_commit_tree_bit_identical_f16_and_kv8() {
        let dir = std::env::temp_dir().join(format!("oxe-w5c-tree-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("mcpm5_6l.gguf");
        write_minicpm5_6layer_model(&path);

        let prefix = [3u32, 11, 27, 5, 42];
        // Branching 8-node tree:
        //        0
        //      /   \
        //     1     4
        //    / \     \
        //   2   6     5
        //   |   |
        //   3   7
        let tree_toks = [7u32, 19, 31, 45, 12, 23, 51, 60];
        let parents = [-1i32, 0, 1, 2, 0, 4, 1, 6];
        let spec = fattn::TreeSpec::from_parents(&parents).unwrap();
        let follow_tok = 9u32;

        // Test linear chain AND branching 8-node tree across:
        // - f16 per-head (min_kv = 1024), f16 tiled (min_kv = 0, fused = false), f16 fused (fused = true)
        // - KV8 tiled (fused = false) and KV8 fused fattn_q8 (fused = true)
        for &(kv_type, attn_fused, force_tiled) in &[
            (None, false, false), // f16 per-head
            (None, false, true),  // f16 tiled
            (None, true, true),   // f16 fused Fa
            (Some(KvType::K8V4), false, true),
            (Some(KvType::KV8), false, true), // KV8 tiled
            (Some(KvType::KV8), true, true),  // KV8 fused FaQ8
        ] {
            for nth in [1usize, 4] {
                let (plan, ws, pool) = load_test_parts(&path, nth);
                let make_eng = || {
                    let mut e = Engine::with_options(
                        &plan,
                        &ws,
                        cfg512(),
                        EngineOptions {
                            verify_lanes: 8,
                            mtp: None,
                            kv_type,
                        },
                    )
                    .unwrap();
                    e.set_attn_fused(attn_fused);
                    if attn_fused {
                        e.set_attn_fused_min_kv(0, 0);
                    }
                    if force_tiled {
                        e.attn_min_kv = 0;
                    } else {
                        e.attn_min_kv = 4096;
                    }
                    e
                };

                // 1) Branching 8-node tree verification after a non-empty prefix
                let tree_eng = make_eng();
                for &t in &prefix {
                    tree_eng.step(&pool, t);
                }
                let got_am = tree_eng.verify_tree(&pool, &tree_toks, &parents);

                // Compare EVERY single tree lane's logits bit-identically against sequential step()!
                for ln in 0..tree_toks.len() {
                    let ref_eng = make_eng();
                    for &t in &prefix {
                        ref_eng.step(&pool, t);
                    }
                    let d_ln = spec.depth[ln] as usize;
                    let mut ref_am = u32::MAX;
                    for k in 0..=d_ln {
                        let anc_ln = spec.anc[ln][k] as usize;
                        ref_am = ref_eng.step(&pool, tree_toks[anc_ln]);
                    }
                    assert_eq!(
                        got_am[ln], ref_am,
                        "verify_tree argmax mismatch kv={kv_type:?} fused={attn_fused} tiled={force_tiled} nt={nth} ln={ln}"
                    );
                    assert!(
                        same_bits(tree_eng.logits_lane(ln), ref_eng.logits()),
                        "verify_tree logits not bit-identical kv={kv_type:?} fused={attn_fused} tiled={force_tiled} nt={nth} ln={ln}"
                    );
                }

                // 2) commit_tree on non-linear accepted branch [0, 1, 6, 7], then step(follow_tok)!
                let accepted_path = [0usize, 1, 6, 7];
                tree_eng.commit_tree(&accepted_path);
                assert_eq!(tree_eng.pos(), prefix.len() + accepted_path.len());
                let after_tree = tree_eng.step(&pool, follow_tok);

                let ref_eng = make_eng();
                for &t in &prefix {
                    ref_eng.step(&pool, t);
                }
                for &ln in &accepted_path {
                    ref_eng.step(&pool, tree_toks[ln]);
                }
                let after_ref = ref_eng.step(&pool, follow_tok);
                assert_eq!(after_tree, after_ref);
                assert!(
                    same_bits(tree_eng.logits(), ref_eng.logits()),
                    "post-commit_tree step logits not bit-identical kv={kv_type:?} fused={attn_fused} tiled={force_tiled} nt={nth}"
                );

                // 3) Linear chain via verify_tree matches sequential step() bit-identically!
                let lin_parents = [-1i32, 0, 1, 2, 3, 4];
                let lin_toks = [1u32, 2, 3, 4, 5, 6];
                let lin_eng = make_eng();
                let lin_am = lin_eng.verify_tree(&pool, &lin_toks, &lin_parents);
                let seq_eng = make_eng();
                for (ln, &t) in lin_toks.iter().enumerate() {
                    let am = seq_eng.step(&pool, t);
                    assert_eq!(lin_am[ln], am);
                    assert!(same_bits(lin_eng.logits_lane(ln), seq_eng.logits()));
                }
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// v0.5.1: Verify zero-copy `verify_tree` matches sequential `step()` bit-for-bit on
    /// MiniCPM5 (`GQA=16`: 32 Q heads, 2 KV heads, 8 lanes = 128 cols) at BOTH:
    /// - `pos0 = 200` and `pos0 = 221` (crosses 32-pos boundary, `<4K` per-head & forced tiled)
    /// - `pos0 = 4200` (`>= ATTN_TILED_MIN_KV = 4096` tiled path, Legacy, Pb(512), and KV8)
    #[test]
    #[expect(clippy::needless_range_loop)]
    fn minicpm5_gqa16_verify_tree_zero_copy_pos200_and_pos4200_bitwise() {
        let dir = std::env::temp_dir().join(format!("oxe-v051-tree-gqa16-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("mcpm5_1l_gqa16.gguf");

        // 1-layer dense MiniCPM5 with GQA=16 (32 Q heads, 2 KV heads, hd=64) and n_ctx_train=8192
        {
            let mut w = GgufWriter {
                kv: vec![],
                n_kv: 0,
                tensors: vec![],
            };
            let a = "minicpm5_moe";
            let vocab = 64u64;
            let e = 256u64;
            let nh = 32u64;
            let nkvh = 2u64;
            let hd = 64u64;
            let aw = nh * hd;
            let kvw = nkvh * hd;
            w.str("general.architecture", a);
            w.u32("general.alignment", 32);
            for (k, v) in [
                ("block_count", 1u32),
                ("leading_dense_block_count", 1),
                ("embedding_length", e as u32),
                ("feed_forward_length", MINI_DENSE_FF as u32),
                ("attention.head_count", nh as u32),
                ("attention.head_count_kv", nkvh as u32),
                ("attention.key_length", hd as u32),
                ("attention.value_length", hd as u32),
                ("rope.dimension_count", hd as u32),
                ("context_length", 8192),
                ("expert_count", 4),
                ("expert_used_count", 2),
                ("expert_shared_count", 1),
                ("expert_feed_forward_length", 256),
                ("expert_gating_func", 2),
            ] {
                w.u32(&format!("{a}.{k}"), v);
            }
            w.f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-6);
            w.f32(&format!("{a}.rope.freq_base"), 5_000_000.0);
            w.bool(&format!("{a}.expert_weights_norm"), true);
            w.f32(&format!("{a}.expert_weights_scale"), 3.66);
            let (q4, q6, f32_) = (GgmlType::Q4_K, GgmlType::Q6_K, GgmlType::F32);
            w.tensor("token_embd.weight", &[e, vocab], q4, 101);
            w.tensor("output_norm.weight", &[e], f32_, 102);
            w.tensor("output.weight", &[e, vocab], q6, 103);
            w.tensor("blk.0.attn_norm.weight", &[e], f32_, 201);
            w.tensor("blk.0.attn_q.weight", &[e, aw], q4, 202);
            w.tensor("blk.0.attn_gate.weight", &[e, aw], q4, 203);
            w.tensor("blk.0.attn_k.weight", &[e, kvw], q4, 204);
            w.tensor("blk.0.attn_v.weight", &[e, kvw], q6, 205);
            w.tensor("blk.0.attn_output.weight", &[aw, e], q4, 206);
            w.tensor("blk.0.ffn_norm.weight", &[e], f32_, 207);
            w.tensor("blk.0.ffn_gate.weight", &[e, MINI_DENSE_FF], q4, 208);
            w.tensor("blk.0.ffn_up.weight", &[e, MINI_DENSE_FF], q4, 209);
            w.tensor("blk.0.ffn_down.weight", &[MINI_DENSE_FF, e], q6, 210);
            w.write(&path);
        }

        let tree_toks = [7u32, 19, 31, 45, 12, 23, 51, 60];
        let parents = [-1i32, 0, 1, 2, 0, 4, 1, 6];
        let spec = fattn::TreeSpec::from_parents(&parents).unwrap();

        let n_ctx = 4608usize;
        let g = Gguf::open(&path).unwrap();
        let desc = ModelDesc::from_header(&g.header).unwrap();
        assert_eq!(desc.n_head / desc.n_head_kv, 16);
        let plan = Plan::build(&g.header, &desc, 4, n_ctx).unwrap();
        let opt = LoadOptions {
            cache_dir: Some(dir.join("cache")),
            progress: false,
            threads: 4,
            backing: Backing::Anon,
            verify: Verify::Full,
            ..LoadOptions::default()
        };
        let ws = WeightStore::load(g, &plan, &opt).unwrap();
        let pool = Pool::new(&[0, 1, 2, 3], Duration::from_micros(50)).unwrap();
        let cfg = EngineConfig {
            n_ctx,
            logits: true,
            trace: false,
            profile: false,
        };

        // Test:
        // 1) pos0 = 200 (<4K per-head path, attn_min_kv = 4096)
        // 2) pos0 = 221 (<4K per-head path crossing 32-pos boundary -> tail_n = 64)
        // 3) pos0 = 221 (forced tiled path attn_min_kv = 64, f16 Legacy & Pb(256) & KV8)
        // 4) pos0 = 4200 (>=4K default ATTN_TILED_MIN_KV=4096 tiled path, f16 Legacy & Pb(512) & KV8)
        for &(pos0, kv_type, attn_min_kv, attn_out) in &[
            (200usize, None, 4096usize, AttnOut::Legacy),
            (221, None, 4096, AttnOut::Legacy),
            (221, None, 64, AttnOut::Legacy),
            (221, None, 64, AttnOut::Pb(256)),
            (221, Some(KvType::KV8), 64, AttnOut::Legacy),
            (4200, None, ATTN_TILED_MIN_KV, AttnOut::Legacy),
            (4200, None, ATTN_TILED_MIN_KV, AttnOut::Pb(512)),
            (4200, Some(KvType::KV8), ATTN_TILED_MIN_KV, AttnOut::Legacy),
        ] {
            let prefix: Vec<u32> = (0..pos0).map(|i| ((i * 17 + 3) % 64) as u32).collect();
            let make_eng = || {
                let mut e = Engine::with_options(
                    &plan,
                    &ws,
                    cfg.clone(),
                    EngineOptions {
                        verify_lanes: 8,
                        mtp: None,
                        kv_type,
                    },
                )
                .unwrap();
                e.set_attn_fused(false);
                e.attn_min_kv = attn_min_kv;
                e.set_attn_out(attn_out);
                e
            };

            let tree_eng = make_eng();
            tree_eng.prefill(&pool, &prefix, 256);
            assert_eq!(tree_eng.pos(), pos0);
            let got_am = tree_eng.verify_tree(&pool, &tree_toks, &parents);

            let ref_eng = make_eng();
            ref_eng.prefill(&pool, &prefix, 256);
            let snap = ref_eng.save_recurrent();
            for ln in 0..tree_toks.len() {
                ref_eng.restore_recurrent(&snap);
                let d_ln = spec.depth[ln] as usize;
                let mut ref_am = u32::MAX;
                for k in 0..=d_ln {
                    let anc_ln = spec.anc[ln][k] as usize;
                    ref_am = ref_eng.step(&pool, tree_toks[anc_ln]);
                }
                assert_eq!(
                    got_am[ln], ref_am,
                    "gqa16 verify_tree argmax mismatch pos0={pos0} kv={kv_type:?} min_kv={attn_min_kv} out={attn_out:?} ln={ln}"
                );
                assert!(
                    same_bits(tree_eng.logits_lane(ln), ref_eng.logits()),
                    "gqa16 verify_tree logits not bit-identical pos0={pos0} kv={kv_type:?} min_kv={attn_min_kv} out={attn_out:?} ln={ln}"
                );
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn witness_and_priced_tree_state() {
        let path = std::env::temp_dir().join(format!("oxe-forest-{}.gguf", std::process::id()));
        for moe in [false, true] {
            if moe {
                write_minicpm5_6layer_model(&path);
            } else {
                write_nanbeige_mini_model(&path, false);
            }
            let (plan, ws, pool) = load_test_parts(&path, 4);
            let engine = || {
                Engine::with_options(
                    &plan,
                    &ws,
                    cfg512(),
                    EngineOptions {
                        verify_lanes: 8,
                        mtp: None,
                        kv_type: None,
                    },
                )
                .unwrap()
            };
            let seq = engine();
            let a = seq.step(&pool, 3);
            let b = seq.step(&pool, a);
            let c = seq.step(&pool, b);
            let toks = [3, a ^ 1, a, b, b ^ 1, c];
            let parents = [-1, 0, 0, 2, 1, 3];
            // Full logits must not use witnesses.
            {
                let mut eng = engine();
                eng.reject_witness = true;
                eng.route_forest = false;
                let (got, n) = eng.verify_with_survivals(&pool, &toks, Some(&parents), &[1.; 6]);
                assert_eq!(n, 6);
                assert!(!got[..n].contains(&u32::MAX));
            }
            // Relaxed argmax verification uses one-sided witnesses: unreachable
            // branches may be pruned to u32::MAX, while every reachable lane on
            // the accepted relaxed walk matches the witness-free run identically.
            {
                let mut ref_eng = engine();
                ref_eng.reject_witness = false;
                ref_eng.route_forest = false;
                let _ref_scope = ref_eng.argmax_head_scope();
                ref_eng.set_fast_config(0.5, 0., 0, false);
                let (ref_got, ref_n) =
                    ref_eng.verify_with_survivals(&pool, &toks, Some(&parents), &[1.; 6]);
                assert_eq!(ref_n, 6);
                assert!(!ref_got[..ref_n].contains(&u32::MAX));

                let mut eng = engine();
                eng.reject_witness = true;
                eng.route_forest = false;
                let _scope = eng.argmax_head_scope();
                eng.set_fast_config(0.5, 0., 0, false);
                let (got, n) = eng.verify_with_survivals(&pool, &toks, Some(&parents), &[1.; 6]);
                assert!((1..=6).contains(&n));
                let mut cur = 0usize;
                loop {
                    assert!(cur < n);
                    assert_eq!(got[cur], ref_got[cur]);
                    let (_, ref_val) = ref_eng.gather_argmax_val(cur);
                    let (_, got_val) = eng.gather_argmax_val(cur);
                    assert_eq!(got_val.to_bits(), ref_val.to_bits());
                    let next = (cur + 1..6).find(|&child| {
                        parents[child] == cur as i32
                            && ref_eng
                                .accepts_child(cur, child, toks[child], ref_got[cur], ref_val)
                                .is_some()
                    });
                    let Some(child) = next else {
                        break;
                    };
                    assert!(eng
                        .accepts_child(cur, child, toks[child], got[cur], got_val)
                        .is_some());
                    cur = child;
                }
            }
            for priced in [false, true] {
                let fixed = engine();
                let expected = fixed.verify_tree(&pool, &toks, &parents);
                let mut eng = engine();
                eng.route_forest = priced;
                eng.reject_witness = true;
                let _scope = eng.argmax_head_scope();
                let surv = if priced {
                    [1., 1., 1., 1., 0., 0.]
                } else {
                    [1.; 6]
                };
                let (got, n) = eng.verify_with_survivals(&pool, &toks, Some(&parents), &surv);
                assert_eq!(got[1], u32::MAX);
                assert_eq!(got[4], u32::MAX);
                let tree =
                    crate::spec_tree::Tree::from_graph(&toks.map(|t| t as i32), &parents).unwrap();
                let full = tree.walk(|i, _| expected[i]);
                let selected = tree.walk_active(n, |i, _| got[i]);
                let path = selected.lanes();
                assert_eq!(
                    path,
                    &[0usize, 2, 3, 5][..if moe && priced { 3 } else { 4 }]
                );
                assert_eq!(selected.output(), &full.output()[..path.len()]);
                assert_eq!(n, path.last().unwrap() + 1);
                if moe && priced {
                    assert!(eng.last_verify_drop_layer() < 4);
                }
                for &i in path {
                    assert_eq!(got[i], expected[i]);
                    assert!(same_bits(eng.logits_lane(i), fixed.logits_lane(i)));
                }
                eng.commit_tree(path);
                fixed.commit_tree(path);
                let state = |e: &Engine| {
                    let mut bytes = Vec::new();
                    e.write_state(&mut bytes).unwrap();
                    bytes
                };
                assert!(state(&eng) == state(&fixed));
                let next = expected[*path.last().unwrap()];
                assert_eq!(eng.step(&pool, next), fixed.step(&pool, next));
                assert!(same_bits(eng.logits(), fixed.logits()));
                assert!(state(&eng) == state(&fixed));
            }
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn minicpm5_mid_verify_lane_dropping_lossless_parity() {
        let dir = std::env::temp_dir().join(format!("oxe-w5c-drop-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("mcpm5_6l_drop.gguf");
        write_minicpm5_6layer_model(&path);

        let (plan, ws, pool) = load_test_parts(&path, 4);
        let toks = [3u32, 17, 29, 44, 58, 7];
        let low_surv = [1.0f32, 0.9, 0.8, 0.1, 0.05, 0.01];
        let high_surv = [1.0f32; 6];

        for &moe_fused in &[true, false] {
            let mut ref_eng = Engine::with_options(
                &plan,
                &ws,
                cfg512(),
                EngineOptions {
                    verify_lanes: 8,
                    mtp: None,
                    kv_type: None,
                },
            )
            .unwrap();
            ref_eng.set_moe_fused(moe_fused);
            let mut ref_logits = Vec::new();
            let mut ref_am = Vec::new();
            for &t in &toks {
                ref_am.push(ref_eng.step(&pool, t));
                ref_logits.push(ref_eng.logits().to_vec());
            }

            // High survival keeps all 6 lanes
            let mut eng_hi = Engine::with_options(
                &plan,
                &ws,
                cfg512(),
                EngineOptions {
                    verify_lanes: 8,
                    mtp: None,
                    kv_type: None,
                },
            )
            .unwrap();
            eng_hi.set_moe_fused(moe_fused);
            // Simulate stale request settings and require strict to clear them.
            let strict_id = eng_hi.state_layout();
            eng_hi.turbo_decode = true;
            eng_hi.moe_union_budget = 20;
            eng_hi.cpm_decode = true;
            assert_ne!(strict_id, eng_hi.state_layout());
            assert!(eng_hi.write_state(&mut std::io::sink()).is_err());
            eng_hi.set_fast_config_v2(FastModeV2Config::strict());
            assert_eq!(eng_hi.moe_union_budget, 0);
            assert!(!eng_hi.cpm_decode);
            assert_eq!(eng_hi.state_layout(), strict_id);
            let (am_hi, active_hi) = eng_hi.verify_with_survivals(&pool, &toks, None, &high_surv);
            assert_eq!(active_hi, 6);
            for ln in 0..6 {
                assert_eq!(am_hi[ln], ref_am[ln]);
                assert!(same_bits(eng_hi.logits_lane(ln), &ref_logits[ln]));
            }

            // Low trailing survivals drop tail lanes at MoE layers l >= 4 while staying 100%
            // bit-identical for all surviving lanes 0..active!
            let mut eng_lo = Engine::with_options(
                &plan,
                &ws,
                cfg512(),
                EngineOptions {
                    verify_lanes: 8,
                    mtp: None,
                    kv_type: None,
                },
            )
            .unwrap();
            eng_lo.set_moe_fused(moe_fused);
            let (am_lo, active_lo) = eng_lo.verify_with_survivals(&pool, &toks, None, &low_surv);
            assert!(
                (3..6).contains(&active_lo),
                "expected mid-verify lane drop to shrink active from 6 into 3..6 (got {active_lo})"
            );
            for ln in 0..active_lo {
                assert_eq!(am_lo[ln], ref_am[ln]);
                assert!(
                    same_bits(eng_lo.logits_lane(ln), &ref_logits[ln]),
                    "surviving lane {ln} (active={active_lo}, moe_fused={moe_fused}) differs from step()"
                );
            }
            for &dropped in &am_lo[active_lo..MAX_LANES] {
                assert_eq!(dropped, u32::MAX);
            }
            // Committing surviving prefix and continuing step() stays 100% bit-identical!
            eng_lo.commit(active_lo);
            let next_tok = 15u32;
            let got_next = eng_lo.step(&pool, next_tok);
            let mut ref2 = Engine::with_options(
                &plan,
                &ws,
                cfg512(),
                EngineOptions {
                    verify_lanes: 8,
                    mtp: None,
                    kv_type: None,
                },
            )
            .unwrap();
            ref2.set_moe_fused(moe_fused);
            for &t in &toks[..active_lo] {
                ref2.step(&pool, t);
            }
            let ref_next = ref2.step(&pool, next_tok);
            assert_eq!(got_next, ref_next);
            assert!(same_bits(eng_lo.logits(), ref2.logits()));
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn split_loop_attn_invariant_widths() {
        for single in [1024, 1280] {
            let fused = |last, n| {
                let kv = padded_n_kv(last, 2048);
                kv >= 1024 && (n > 1 || kv >= single)
            };
            for pos in 736..1056 {
                for budget in 1..=MAX_LANES {
                    let width = fused_stable_width(pos, budget, fused);
                    assert!((1..=budget).contains(&width));
                    for n in 1..=width {
                        let last = pos + n - 1;
                        assert_eq!(fused(last, n), fused(pos, 1));
                        assert_eq!(fused(last, n), fused(last, 1));
                    }
                    if width < budget {
                        assert_ne!(fused(pos + width, width + 1), fused(pos, 1));
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn split_loop_attn_invariant_nanbeige_speculative_boundary() {
        let dir = std::env::temp_dir().join(format!("oxe-nb-boundary-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("nanbeige.gguf");
        write_nanbeige_mini_model(&path, false);
        let (plan, ws, pool) = load_test_parts(&path, 2);
        let make = || {
            let mut eng = Engine::with_options(
                &plan,
                &ws,
                EngineConfig {
                    n_ctx: 1024,
                    ..cfg512()
                },
                EngineOptions {
                    verify_lanes: 12,
                    mtp: None,
                    kv_type: Some(KvType::KV8),
                },
            )
            .unwrap();
            eng.set_kv8_fused(true);
            eng.set_attn_fused(true);
            eng.set_attn_fused_min_kv(1024, 1024);
            eng.prefill(&pool, &[2; 762], 128).unwrap();
            eng
        };
        let plain = make();
        let batch = make();
        assert!(!batch.split_loop_attn_invariant(762, 11, 12));
        for (pos, width) in [(762, 6), (767, 1), (768, 12)] {
            assert_eq!(batch.pos(), pos);
            assert_eq!(batch.speculative_lanes(), width);
            assert!(batch.split_loop_attn_invariant(pos, width - 1, width));
            for n in 1..=width {
                let fused = batch.fused_at(pos + n - 1, n);
                for lane in pos..pos + n {
                    assert_eq!(fused, plain.fused_at(lane, 1));
                    assert_eq!(fused, lane >= 768);
                }
            }
            let (_, active) =
                batch.verify_with_survivals(&pool, &[7; 12][..width], None, &[1.; 12][..width]);
            assert_eq!(active, width);
            // Simulate partial acceptance, then the final plain step before fusion.
            let keep = if pos == 762 { 5 } else { width };
            for lane in 0..keep {
                plain.step(&pool, 7);
                assert!(
                    same_bits(batch.logits_lane(lane), plain.logits()),
                    "position {}",
                    pos + lane
                );
            }
            batch.commit(keep);
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    #[expect(clippy::needless_range_loop)]
    fn nanbeige_looped_transformer_prefill_verify_tree_and_loop1_self_spec_parity() {
        let dir = std::env::temp_dir().join(format!("oxe-w5c-nb-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        for &skip_norm in &[false, true] {
            let path = dir.join(format!("nanbeige_skip_{skip_norm}.gguf"));
            write_nanbeige_mini_model(&path, skip_norm);
            let (plan, ws, pool) = load_test_parts(&path, 4);
            assert_eq!(plan.desc.arch_kind(), Arch::Nanbeige);
            assert_eq!(plan.desc.n_blocks, 2);
            assert_eq!(plan.desc.num_loops, 2);
            assert_eq!(plan.desc.n_layer, 4);
            assert_eq!(plan.desc.n_attention(), 4);
            assert_eq!(plan.desc.skip_loop_final_norm, skip_norm);
            assert!(!plan.desc.has_attn_gate);
            // Weight deduplication check: 4 logical layers share 2 physical blocks (identical Tids)!
            assert_eq!(plan.layers[0].attn_norm, plan.layers[2].attn_norm);
            assert_eq!(plan.layers[1].post_norm, plan.layers[3].post_norm);

            // Verify Nanbeige defaults: KV8 + fattn_q8 from n_kv >= 1024 when OXE_KV_TYPE unset,
            // and AttnOut::Pb + PfKernel::Pfg beyond 1024 when F16 KV is requested!
            if std::env::var_os("OXE_KV_TYPE").is_none() && std::env::var_os("OXE_ATTN").is_none() {
                let def_eng = Engine::new(&plan, &ws, cfg512()).unwrap();
                assert!(!def_eng.streams_experts());
                assert_eq!(def_eng.kv_type(), KvType::KV8);
                assert!(def_eng.attn_fused());
                assert_eq!(def_eng.attn_fused_min_kv(), (1024, 1024));
            }
            if std::env::var_os("OXE_ATTN_OUT").is_none()
                && std::env::var_os("OXE_PF_ATTN").is_none()
            {
                let f16_eng = Engine::with_options(
                    &plan,
                    &ws,
                    EngineConfig {
                        n_ctx: 4096,
                        logits: false,
                        trace: false,
                        profile: false,
                    },
                    EngineOptions {
                        verify_lanes: 1,
                        mtp: None,
                        kv_type: Some(KvType::F16),
                    },
                )
                .unwrap();
                assert_eq!(f16_eng.attn_out(), AttnOut::Pb(ATTN_OUT_PB_DEFAULT));
                assert_eq!(
                    f16_eng.pf_attn_path(),
                    pfattn::PfPath {
                        kernel: pfattn::PfKernel::Pfg,
                        cut: pfattn::PFA_MINICPM5_AUTO_MIN_KV,
                    }
                );
            }

            let prompt = [2u32, 11, 25, 39, 51, 8];
            let eng_step = Engine::with_options(
                &plan,
                &ws,
                cfg512(),
                EngineOptions {
                    verify_lanes: 8,
                    mtp: None,
                    kv_type: None,
                },
            )
            .unwrap();
            let mut step_tok = 0u32;
            for &t in &prompt {
                step_tok = eng_step.step(&pool, t);
            }
            let step_logits = eng_step.logits().to_vec();

            // 1) Prefill matches sequential 1-token step()!
            let eng_pf = Engine::with_options(
                &plan,
                &ws,
                cfg512(),
                EngineOptions {
                    verify_lanes: 8,
                    mtp: None,
                    kv_type: None,
                },
            )
            .unwrap();
            let pf_tok = eng_pf.prefill(&pool, &prompt, 1).unwrap();
            assert_eq!(pf_tok, step_tok);
            let max_diff = eng_pf
                .logits()
                .iter()
                .zip(&step_logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-3,
                "nanbeige prefill vs step max_diff={max_diff} (skip_norm={skip_norm})"
            );

            // 2) verify_tree + commit_tree matches sequential step() bit-identically!
            let tree_toks = [step_tok, 4, 15, 22, 33];
            let parents = [-1i32, 0, 1, 0, 3];
            let eng_tree = Engine::with_options(
                &plan,
                &ws,
                cfg512(),
                EngineOptions {
                    verify_lanes: 8,
                    mtp: None,
                    kv_type: None,
                },
            )
            .unwrap();
            for &t in &prompt {
                eng_tree.step(&pool, t);
            }
            let am = eng_tree.verify_tree(&pool, &tree_toks, &parents);
            // Check non-linear branch [0, 3, 4]
            let ref_br = Engine::with_options(
                &plan,
                &ws,
                cfg512(),
                EngineOptions {
                    verify_lanes: 8,
                    mtp: None,
                    kv_type: None,
                },
            )
            .unwrap();
            for &t in &prompt {
                ref_br.step(&pool, t);
            }
            for &ln in &[0usize, 3, 4] {
                let r_am = ref_br.step(&pool, tree_toks[ln]);
                assert_eq!(am[ln], r_am);
                assert!(same_bits(eng_tree.logits_lane(ln), ref_br.logits()));
            }

            // 3) Loop-1 zero-RAM self-speculative draft + 2-loop verify matches full 2-loop step()
            //    100% bit-identically over 12 generated tokens!
            let mut ref_gen = Vec::new();
            let mut tok = step_tok;
            for _ in 0..12 {
                ref_gen.push(tok);
                tok = eng_step.step(&pool, tok);
            }

            let eng_spec = Engine::with_options(
                &plan,
                &ws,
                cfg512(),
                EngineOptions {
                    verify_lanes: 8,
                    mtp: None,
                    kv_type: None,
                },
            )
            .unwrap();
            for &t in &prompt {
                eng_spec.step(&pool, t);
            }
            let mut spec_gen = Vec::new();
            let mut cur = step_tok;
            while spec_gen.len() < 12 {
                let drafts = eng_spec.draft_loop1_self_spec(&pool, cur, 3);
                let mut batch = Vec::with_capacity(1 + drafts.len());
                batch.push(cur);
                batch.extend_from_slice(&drafts);
                let verified = eng_spec.verify(&pool, &batch);
                let mut accepted = 0usize;
                for i in 0..drafts.len() {
                    if verified[i] == drafts[i] {
                        accepted += 1;
                    } else {
                        break;
                    }
                }
                let emit_n = (accepted + 1).min(12 - spec_gen.len());
                for &b in batch.iter().take(emit_n) {
                    spec_gen.push(b);
                }
                eng_spec.commit(accepted + 1);
                cur = verified[accepted];
            }
            assert_eq!(
                spec_gen, ref_gen,
                "Loop-1 self-spec greedy sequence must match full 2-loop decode bit-identically"
            );

            // 4) Loop-1-Cached Self-Speculation (`draft_loop1_cached` + `verify_loop2_only`) +
            //    O(1) `SAM` (`NanbeigeSpecDriver`) MUST match plain sequential `step()` 100%
            //    bit-identically in BOTH token sequence, per-step logits, AND final KV state!
            for &kv_ty in &[KvType::KV8, KvType::F16] {
                let eng_ref = Engine::with_options(
                    &plan,
                    &ws,
                    cfg512(),
                    EngineOptions {
                        verify_lanes: 8,
                        mtp: None,
                        kv_type: Some(kv_ty),
                    },
                )
                .unwrap();
                let eng_nb = Engine::with_options(
                    &plan,
                    &ws,
                    cfg512(),
                    EngineOptions {
                        verify_lanes: 8,
                        mtp: None,
                        kv_type: Some(kv_ty),
                    },
                )
                .unwrap();
                let mut drv = NanbeigeSpecDriver::new(plan.desc.n_embd, 3, MAX_LANES - 1);
                drv.loop1_enabled = true;
                // Seed a prompt containing a repeated 5-token pattern so SAM ALSO fires during
                // generation alongside Loop-1-cached self-speculation!
                let mut r_tok = 0u32;
                for &t in &prompt {
                    r_tok = eng_ref.step(&pool, t);
                    eng_nb.step(&pool, t);
                }
                drv.observe_prefill(0, &prompt);
                // Generate 20 tokens sequentially on reference engine, capturing exact tokens & logits
                let mut r_seq = Vec::new();
                let mut r_logits = Vec::new();
                let mut cur_r = r_tok;
                for _ in 0..20 {
                    r_seq.push(cur_r);
                    cur_r = eng_ref.step(&pool, cur_r);
                    r_logits.push(eng_ref.logits().to_vec());
                }
                // Feed the reference sequence prefix into SAM once as a synthetic repeated history
                // segment in a second check below, AND first verify pure Loop-1-cached self-spec
                // + organic SAM on the exact same prompt!
                let mut nb_seq = Vec::new();
                let mut nb_logits = Vec::new();
                let mut cur_nb = r_tok;
                let mut out_buf = Vec::new();
                while nb_seq.len() < 20 {
                    let need = 20 - nb_seq.len();
                    drv.step(&eng_nb, &pool, cur_nb, &mut out_buf);
                    let produced = out_buf.len(); // accepted + 1
                    if produced > need {
                        // Exercise lossless rewind of unused accepted drafts too!
                        drv.rewind(&eng_nb, need);
                        out_buf.truncate(need);
                    }
                    // out_buf[0..keep-1] are accepted drafts; token `cur_nb` was lane 0,
                    // out_buf[0] was lane 1, ..., and out_buf[last] is the bonus token for next step.
                    nb_seq.push(cur_nb);
                    nb_logits.push(eng_nb.logits_lane(0).to_vec());
                    for i in 0..out_buf.len() - 1 {
                        nb_seq.push(out_buf[i]);
                        nb_logits.push(eng_nb.logits_lane(i + 1).to_vec());
                    }
                    cur_nb = *out_buf.last().unwrap();
                }
                assert_eq!(
                    nb_seq, r_seq,
                    "NanbeigeSpecDriver tokens mismatch vs step() (skip_norm={skip_norm}, kv={kv_ty:?})"
                );
                for (i, (a, b)) in nb_logits.iter().zip(&r_logits).enumerate() {
                    assert!(
                        same_bits(a, b),
                        "NanbeigeSpecDriver logits bit mismatch at step {i} (skip_norm={skip_norm}, kv={kv_ty:?})"
                    );
                }
                // Verify serialized KV state is 100% BYTE-FOR-BYTE IDENTICAL to plain `step()`!
                assert_eq!(eng_nb.pos(), eng_ref.pos());
                let mut kv_ref = Vec::new();
                let mut kv_nb = Vec::new();
                eng_ref.write_state(&mut kv_ref).unwrap();
                eng_nb.write_state(&mut kv_nb).unwrap();
                assert_eq!(
                    kv_nb, kv_ref,
                    "NanbeigeSpecDriver KV state not byte-identical to sequential step() (skip_norm={skip_norm}, kv={kv_ty:?})"
                );
                assert!(
                    drv.stats.loop1_steps > 0,
                    "expected Loop-1-cached self-spec steps > 0"
                );
                // Also verify SAM hit path explicitly by seeding a prompt ending with a substring
                // already present in the prompt so SAM fires on step 0 (`sam_steps > 0`)!
                let mut sam_prompt = prompt.to_vec();
                sam_prompt.extend_from_slice(&[2, 11, 25]); // matches prefix [2, 11, 25, 39, 51, 8]
                let eng_ref2 = Engine::with_options(
                    &plan,
                    &ws,
                    cfg512(),
                    EngineOptions {
                        verify_lanes: 8,
                        mtp: None,
                        kv_type: Some(kv_ty),
                    },
                )
                .unwrap();
                let eng_sam = Engine::with_options(
                    &plan,
                    &ws,
                    cfg512(),
                    EngineOptions {
                        verify_lanes: 8,
                        mtp: None,
                        kv_type: Some(kv_ty),
                    },
                )
                .unwrap();
                let mut drv_sam = NanbeigeSpecDriver::new(plan.desc.n_embd, 3, MAX_LANES - 1);
                for &t in &sam_prompt[..sam_prompt.len() - 1] {
                    eng_ref2.step(&pool, t);
                    eng_sam.step(&pool, t);
                }
                drv_sam.observe_prefill(0, &sam_prompt[..sam_prompt.len() - 1]);
                let anchor = *sam_prompt.last().unwrap();
                drv_sam.step(&eng_sam, &pool, anchor, &mut out_buf);
                assert!(
                    drv_sam.stats.sam_steps >= 1,
                    "expected SAM hit on repeated prompt suffix"
                );
                // Replay the exact same number of committed tokens on eng_ref2 and verify bit-exact KV & logits!
                let n_comm = out_buf.len();
                let mut cur_r2 = anchor;
                for i in 0..n_comm {
                    let g = eng_ref2.step(&pool, cur_r2);
                    assert_eq!(g, out_buf[i], "SAM step token {i} mismatch");
                    assert!(same_bits(eng_sam.logits_lane(i), eng_ref2.logits()));
                    cur_r2 = g;
                }
                let mut kv_r2 = Vec::new();
                let mut kv_s2 = Vec::new();
                eng_ref2.write_state(&mut kv_r2).unwrap();
                eng_sam.write_state(&mut kv_s2).unwrap();
                assert_eq!(kv_s2, kv_r2, "SAM KV state not byte-identical");
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    #[ignore = "live real-model benchmark against /mnt/data/models/Nanbeige4.3-3B-GGUF/Nanbeige4.3-3B-Q6_K.gguf"]
    fn nanbeige_real_model_live_verify_and_self_spec() {
        let model_path = Path::new("/mnt/data/models/Nanbeige4.3-3B-GGUF/Nanbeige4.3-3B-Q6_K.gguf");
        assert!(
            model_path.exists(),
            "missing real model {}",
            model_path.display()
        );
        let nthreads = 8usize;
        let t_load = Instant::now();
        let g = Gguf::open(model_path).unwrap();
        let desc = ModelDesc::from_header(&g.header).unwrap();
        assert_eq!(desc.arch_kind(), Arch::Nanbeige);
        assert_eq!(desc.n_blocks, 22);
        assert_eq!(desc.num_loops, 2);
        assert_eq!(desc.n_layer, 44);
        assert!(!desc.skip_loop_final_norm);
        let plan = Plan::build(&g.header, &desc, nthreads, 2048).unwrap();
        plan.check_coverage().unwrap();
        let opt = LoadOptions {
            backing: Backing::File,
            verify: Verify::Sample,
            threads: nthreads,
            cache_dir: None,
            progress: false,
            thp_collapse: false,
            mlock: false,
            sha_from_env: false,
            tight_mini: None,
            fault_in: None,
            cancel: None,
        };
        let ws = WeightStore::load(g, &plan, &opt).unwrap();
        let load_s = t_load.elapsed().as_secs_f64();

        let avail = std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(1);
        let cpus: Vec<usize> = (0..nthreads).map(|i| avail - 1 - (i % avail)).collect();
        let pool = Pool::new(&cpus, Duration::from_micros(50)).unwrap();

        let cfg = EngineConfig {
            n_ctx: 2048,
            logits: true,
            trace: false,
            profile: false,
        };
        let eng = Engine::with_options(
            &plan,
            &ws,
            cfg,
            EngineOptions {
                verify_lanes: 5,
                mtp: None,
                kv_type: None,
            },
        )
        .unwrap();

        // Read SPM token table directly from GGUF for human-readable output decoding.
        let tok_strings: Vec<String> = {
            use std::io::{BufReader, Read};
            let f = std::fs::File::open(model_path).unwrap();
            let mut r = BufReader::with_capacity(1 << 20, f);
            let mut b4 = [0u8; 4];
            let mut b8 = [0u8; 8];
            r.read_exact(&mut b4).unwrap();
            r.read_exact(&mut b4).unwrap();
            r.read_exact(&mut b8).unwrap();
            r.read_exact(&mut b8).unwrap();
            let n_kv = u64::from_le_bytes(b8);
            fn read_str(r: &mut impl Read) -> String {
                let mut b8 = [0u8; 8];
                r.read_exact(&mut b8).unwrap();
                let n = u64::from_le_bytes(b8) as usize;
                let mut v = vec![0u8; n];
                r.read_exact(&mut v).unwrap();
                String::from_utf8_lossy(&v).into_owned()
            }
            fn skip_val(r: &mut impl Read, ty: u32) {
                match ty {
                    0 | 1 | 7 => {
                        let mut b = [0u8; 1];
                        r.read_exact(&mut b).unwrap();
                    }
                    2 | 3 => {
                        let mut b = [0u8; 2];
                        r.read_exact(&mut b).unwrap();
                    }
                    4..=6 => {
                        let mut b = [0u8; 4];
                        r.read_exact(&mut b).unwrap();
                    }
                    10..=12 => {
                        let mut b = [0u8; 8];
                        r.read_exact(&mut b).unwrap();
                    }
                    8 => {
                        let _ = read_str(r);
                    }
                    9 => {
                        let mut b4 = [0u8; 4];
                        let mut b8 = [0u8; 8];
                        r.read_exact(&mut b4).unwrap();
                        r.read_exact(&mut b8).unwrap();
                        let at = u32::from_le_bytes(b4);
                        let an = u64::from_le_bytes(b8);
                        for _ in 0..an {
                            skip_val(r, at);
                        }
                    }
                    _ => panic!("unknown gguf type {ty}"),
                }
            }
            let mut out = Vec::new();
            for _ in 0..n_kv {
                let k = read_str(&mut r);
                r.read_exact(&mut b4).unwrap();
                let ty = u32::from_le_bytes(b4);
                if k == "tokenizer.ggml.tokens" && ty == 9 {
                    r.read_exact(&mut b4).unwrap();
                    r.read_exact(&mut b8).unwrap();
                    let an = u64::from_le_bytes(b8) as usize;
                    out.reserve(an);
                    for _ in 0..an {
                        out.push(read_str(&mut r));
                    }
                    break;
                } else {
                    skip_val(&mut r, ty);
                }
            }
            out
        };
        let lookup = |s: &str| -> u32 {
            tok_strings
                .iter()
                .position(|t| t == s)
                .unwrap_or_else(|| panic!("token {s:?} not found")) as u32
        };
        let decode_toks = |ids: &[u32]| -> String {
            let mut s = String::new();
            for &id in ids {
                if let Some(p) = tok_strings.get(id as usize) {
                    if let Some(h) = p.strip_prefix("<0x").and_then(|x| x.strip_suffix('>')) {
                        if let Ok(b) = u8::from_str_radix(h, 16) {
                            s.push(b as char);
                            continue;
                        }
                    }
                    s.push_str(&p.replace('\u{2581}', " "));
                }
            }
            s
        };

        // Construct a clean chat prompt using exact Nanbeige4.3 tokens (no thinking for direct answer):
        // <|im_start|>user\nWrite a short Python function to compute Fibonacci numbers.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
        let nl = lookup("<0x0A>");
        let prompt: Vec<u32> = vec![
            lookup("<|im_start|>"),
            lookup("user"),
            nl,
            lookup("\u{2581}Write"),
            lookup("\u{2581}a"),
            lookup("\u{2581}short"),
            lookup("\u{2581}Python"),
            lookup("\u{2581}function"),
            lookup("\u{2581}to"),
            lookup("\u{2581}compute"),
            lookup("\u{2581}Fib"),
            lookup("onacci"),
            lookup("\u{2581}numbers"),
            lookup("."),
            lookup("<|im_end|>"),
            nl,
            lookup("<|im_start|>"),
            lookup("assistant"),
            nl,
            lookup("<think>"),
            nl,
            nl,
            lookup("</think>"),
            nl,
            nl,
        ];

        let t_pf = Instant::now();
        let first_tok = eng.prefill(&pool, &prompt, 1).unwrap();
        let pf_dt = t_pf.elapsed().as_secs_f64();
        let pf_tps = prompt.len() as f64 / pf_dt;

        let n_gen = 48usize;
        let mut plain_toks = Vec::with_capacity(n_gen);
        let t_dec = Instant::now();
        let mut cur = first_tok;
        for _ in 0..n_gen {
            plain_toks.push(cur);
            cur = eng.step(&pool, cur);
        }
        let dec_dt = t_dec.elapsed().as_secs_f64();
        let dec_tps = n_gen as f64 / dec_dt;
        let plain_text = decode_toks(&plain_toks);

        // Now run Loop-1 zero-RAM self-speculative decode (draft_k = 3) over the exact same 48 tokens!
        eng.reset();
        let first_spec = eng.prefill(&pool, &prompt, 1).unwrap();
        assert_eq!(first_spec, first_tok);
        let mut spec_toks = Vec::with_capacity(n_gen);
        let mut cur_s = first_spec;
        let mut total_drafted = 0usize;
        let mut total_accepted = 0usize;
        let mut spec_steps = 0usize;
        let t_spec = Instant::now();
        while spec_toks.len() < n_gen {
            let drafts = eng.draft_loop1_self_spec(&pool, cur_s, 3);
            let mut batch = Vec::with_capacity(1 + drafts.len());
            batch.push(cur_s);
            batch.extend_from_slice(&drafts);
            let verified = eng.verify(&pool, &batch);
            let mut acc = 0usize;
            for i in 0..drafts.len() {
                if verified[i] == drafts[i] {
                    acc += 1;
                } else {
                    break;
                }
            }
            total_drafted += drafts.len();
            total_accepted += acc;
            spec_steps += 1;
            let take_n = (acc + 1).min(n_gen - spec_toks.len());
            for &b in batch.iter().take(take_n) {
                spec_toks.push(b);
            }
            eng.commit(acc + 1);
            cur_s = verified[acc];
        }
        let spec_dt = t_spec.elapsed().as_secs_f64();
        let spec_tps = n_gen as f64 / spec_dt;

        let mem = crate::load::memory_report();
        let rss_mb = mem
            .iter()
            .find(|(k, _)| k == "VmRSS")
            .map(|(_, v)| *v as f64 / 1024.0)
            .unwrap_or(0.0);
        let hwm_mb = mem
            .iter()
            .find(|(k, _)| k == "VmHWM")
            .map(|(_, v)| *v as f64 / 1024.0)
            .unwrap_or(0.0);

        eprintln!("=== Nanbeige4.3-3B-Q6_K Live Verification ===");
        eprintln!("load: {load_s:.2}s | VmRSS: {rss_mb:.1} MiB | VmHWM: {hwm_mb:.1} MiB");
        eprintln!(
            "prefill: {} tok in {:.3}s ({pf_tps:.1} tok/s) | decode({n_gen}): {:.3}s ({dec_tps:.2} tok/s)",
            prompt.len(),
            pf_dt,
            dec_dt
        );
        eprintln!(
            "Loop-1 self-spec (k=3): {:.3}s ({spec_tps:.2} tok/s) | accepted {total_accepted}/{total_drafted} ({:.1}%) | avg {:.2} tok/step over {spec_steps} steps",
            spec_dt,
            if total_drafted > 0 { 100.0 * total_accepted as f64 / total_drafted as f64 } else { 0.0 },
            n_gen as f64 / spec_steps as f64
        );
        eprintln!("output:\n{plain_text}");
        assert_eq!(
            spec_toks, plain_toks,
            "Loop-1 self-spec must match full 2-loop greedy output 100% bit-identically!"
        );
        assert!(
            plain_text.contains("def ") || plain_text.contains("fib") || plain_text.contains("Fib"),
            "expected coherent Python Fibonacci output, got: {plain_text:?}"
        );
    }

    #[test]
    #[expect(clippy::needless_range_loop)]
    fn verify_and_verify_tree_t12_t16_bitwise_minicpm5_and_nanbeige() {
        let dir = std::env::temp_dir().join(format!("oxe-v054-t16-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mcpm_path = dir.join("mcpm5_t16.gguf");
        write_minicpm5_6layer_model(&mcpm_path);
        let nb_path = dir.join("nanbeige_t16.gguf");
        write_nanbeige_mini_model(&nb_path, false);

        let prefix = [3u32, 17, 29, 41, 55, 7, 13, 21];
        let lin12 = [2u32, 5, 9, 14, 18, 22, 27, 31, 35, 39, 44, 48];
        let lin16 = [
            4u32, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 1,
        ];
        // 12-node branching tree: 0->{1,2}, 1->{3,4}, 2->{5,6}, 3->{7,8}, 5->{9,10}, 9->{11}
        let p12 = [-1i32, 0, 0, 1, 1, 2, 2, 3, 3, 5, 5, 9];
        // 16-node branching tree: 0->{1,2}, 1->{3,4}, 2->{5,6}, 3->{7,8}, 4->{9,10}, 5->{11,12}, 6->{13}, 7->{14}, 11->{15}
        let p16 = [-1i32, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 11];
        let spec12 = fattn::TreeSpec::from_parents(&p12).unwrap();
        let spec16 = fattn::TreeSpec::from_parents(&p16).unwrap();
        assert_eq!(
            spec16.mask[15],
            (1u16 << 0) | (1u16 << 2) | (1u16 << 5) | (1u16 << 11) | (1u16 << 15)
        );
        let follow_tok = 19u32;

        for (tag, path) in [("minicpm5", &mcpm_path), ("nanbeige", &nb_path)] {
            for &(kv_type, attn_fused) in &[
                (None, false),
                (None, true),
                (Some(KvType::KV8), false),
                (Some(KvType::KV8), true),
            ] {
                for nth in [1usize, 4] {
                    let (plan, ws, pool) = load_test_parts(path, nth);
                    let make_eng = || {
                        let mut e = Engine::with_options(
                            &plan,
                            &ws,
                            cfg512(),
                            EngineOptions {
                                verify_lanes: MAX_LANES,
                                mtp: None,
                                kv_type,
                            },
                        )
                        .unwrap();
                        e.set_attn_fused(attn_fused);
                        if attn_fused {
                            e.set_attn_fused_min_kv(0, 0);
                        }
                        e.attn_min_kv = 0;
                        e
                    };

                    // 1) T=12 and T=16 linear verify + commit bit-exact vs sequential step()
                    for (w_tag, toks, commit_n) in
                        [("T12", &lin12[..], 9usize), ("T16", &lin16[..], 13usize)]
                    {
                        let eng = make_eng();
                        let ref_eng = make_eng();
                        for &t in &prefix {
                            eng.step(&pool, t);
                            ref_eng.step(&pool, t);
                        }
                        let got = eng.verify(&pool, toks);
                        for (ln, &t) in toks.iter().enumerate() {
                            let r_am = ref_eng.step(&pool, t);
                            assert_eq!(
                                got[ln], r_am,
                                "{tag} {w_tag} linear argmax mismatch kv={kv_type:?} fused={attn_fused} nth={nth} ln={ln}"
                            );
                            assert!(
                                same_bits(eng.logits_lane(ln), ref_eng.logits()),
                                "{tag} {w_tag} linear logits not bit-exact kv={kv_type:?} fused={attn_fused} nth={nth} ln={ln}"
                            );
                        }
                        eng.commit(commit_n);
                        assert_eq!(eng.pos(), prefix.len() + commit_n);
                        let follow_got = eng.step(&pool, follow_tok);
                        let ref_post = make_eng();
                        for &t in &prefix {
                            ref_post.step(&pool, t);
                        }
                        for &t in &toks[..commit_n] {
                            ref_post.step(&pool, t);
                        }
                        let follow_ref = ref_post.step(&pool, follow_tok);
                        assert_eq!(follow_got, follow_ref);
                        assert!(same_bits(eng.logits(), ref_post.logits()));
                    }

                    // 2) T=12 and T=16 branching verify_tree + commit_tree bit-exact vs sequential step()
                    for (w_tag, toks, parents, spec, accept_path) in [
                        (
                            "T12",
                            &lin12[..],
                            &p12[..],
                            &spec12,
                            &[0usize, 2, 5, 9, 11][..],
                        ),
                        (
                            "T16",
                            &lin16[..],
                            &p16[..],
                            &spec16,
                            &[0usize, 2, 5, 11, 15][..],
                        ),
                    ] {
                        let eng = make_eng();
                        for &t in &prefix {
                            eng.step(&pool, t);
                        }
                        let got = eng.verify_tree(&pool, toks, parents);
                        // Check root, mid-branch, and deep non-linear leaves (including lane 15!)
                        for ln in 0..toks.len() {
                            let ref_eng = make_eng();
                            for &t in &prefix {
                                ref_eng.step(&pool, t);
                            }
                            let d_ln = spec.depth[ln] as usize;
                            let mut r_am = u32::MAX;
                            for k in 0..=d_ln {
                                let anc = spec.anc[ln][k] as usize;
                                r_am = ref_eng.step(&pool, toks[anc]);
                            }
                            assert_eq!(
                                got[ln], r_am,
                                "{tag} {w_tag} tree argmax mismatch kv={kv_type:?} fused={attn_fused} nth={nth} ln={ln}"
                            );
                            assert!(
                                same_bits(eng.logits_lane(ln), ref_eng.logits()),
                                "{tag} {w_tag} tree logits not bit-exact kv={kv_type:?} fused={attn_fused} nth={nth} ln={ln}"
                            );
                        }
                        eng.commit_tree(accept_path);
                        assert_eq!(eng.pos(), prefix.len() + accept_path.len());
                        let follow_got = eng.step(&pool, follow_tok);
                        let ref_post = make_eng();
                        for &t in &prefix {
                            ref_post.step(&pool, t);
                        }
                        for &ln in accept_path {
                            ref_post.step(&pool, toks[ln]);
                        }
                        let follow_ref = ref_post.step(&pool, follow_tok);
                        assert_eq!(follow_got, follow_ref);
                        assert!(
                            same_bits(eng.logits(), ref_post.logits()),
                            "{tag} {w_tag} post-commit_tree logits not bit-exact kv={kv_type:?} fused={attn_fused} nth={nth}"
                        );
                    }
                }
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn nanbeige_copy_packed_winners_taps_and_partial_rewind() {
        let dir = std::env::temp_dir().join(format!("oxe-nanbeige-copy-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("copy.gguf");
        write_nanbeige_mini_model(&path, false);
        let (plan, ws, pool) = load_test_parts(&path, 4);
        let make = || {
            let mut e = Engine::with_batch_rows(
                &plan,
                &ws,
                cfg512(),
                EngineOptions {
                    verify_lanes: MAX_LANES,
                    mtp: None,
                    kv_type: Some(KvType::KV8),
                },
                0,
                64,
            )
            .unwrap();
            e.set_attn_fused(false);
            e.set_hidden_tap(&[1, 3]);
            e
        };
        let tokens: Vec<u32> = (0..65).map(|x| x * 7 % 64).collect();
        let mut batch = make();
        assert!(batch.verify_nanbeige_copy(&pool, &tokens).is_none());
        assert!(batch.verify_nanbeige_copy(&pool, &[64; 48]).is_none());
        assert_eq!(batch.pos(), 0);
        for n in [17, 24, 32, 33, 48, 64] {
            batch.reset();
            let plain = make();
            for tok in [9, 1, 11] {
                batch.step(&pool, tok);
                plain.step(&pool, tok);
            }
            let ids = batch.verify_nanbeige_copy(&pool, &tokens[..n]).unwrap();
            assert_eq!(batch.tapped_lane(n - 1).len(), 2 * plan.desc.n_embd);
            for (&tok, &id) in tokens.iter().zip(&ids[..n]) {
                assert_eq!(plain.step(&pool, tok), id);
            }
            batch.commit(n);
            let mut actual = Vec::new();
            let mut expected = Vec::new();
            batch.write_kv_rows(0, n + 3, &mut actual).unwrap();
            plain.write_kv_rows(0, n + 3, &mut expected).unwrap();
            assert!(actual == expected, "KV mismatch at width {n}");
            batch.commit(n - 1);
            batch.commit(7);
            plain.reset();
            for tok in [9, 1, 11] {
                plain.step(&pool, tok);
            }
            for &tok in &tokens[..7] {
                plain.step(&pool, tok);
            }
            assert_eq!(batch.pos(), 10);
            for tok in [11, 24, 33] {
                assert_eq!(batch.step(&pool, tok), plain.step(&pool, tok));
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    #[expect(clippy::needless_range_loop)]
    fn nanbeige_unrolled_loop_hidden_taps_prefill_step_verify_tree_parity() {
        let dir = std::env::temp_dir().join(format!("oxe-v054-nb-taps-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let prompt = [2u32, 11, 25, 39, 51, 8];
        let tree_toks = [4u32, 7, 15, 22, 33, 41, 47, 53, 59, 3, 9, 17];
        let tree_parents = [-1i32, 0, 0, 1, 1, 2, 2, 3, 5, 5, 8, 9];
        let spec = fattn::TreeSpec::from_parents(&tree_parents).unwrap();

        for &skip_norm in &[false, true] {
            let path = dir.join(format!("nb_taps_skip_{skip_norm}.gguf"));
            write_nanbeige_mini_model(&path, skip_norm);
            let (plan, ws, pool) = load_test_parts(&path, 4);
            let ne = plan.desc.n_embd;

            for taps in [&[1usize, 3usize][..], &[0usize, 1, 2, 3][..]] {
                let make_eng = || {
                    let mut e = Engine::with_options(
                        &plan,
                        &ws,
                        cfg512(),
                        EngineOptions {
                            verify_lanes: MAX_LANES,
                            mtp: None,
                            kv_type: Some(KvType::KV8),
                        },
                    )
                    .unwrap();
                    e.set_attn_fused(true);
                    e.set_attn_fused_min_kv(0, 0);
                    e.set_hidden_tap(taps);
                    e
                };

                // 2) Prefill vs sequential step() unrolled taps across all prompt tokens (both Loop 1 & Loop 2!)
                //    Use tiled KV8 on both `prefill` and `step` so softmax arithmetic matches directly.
                let mut eng_pf = make_eng();
                eng_pf.set_attn_fused(false);
                assert_eq!(eng_pf.unrolled_layer_index(0, 1), 1);
                assert_eq!(eng_pf.unrolled_layer_index(1, 1), 3);
                assert_eq!(eng_pf.hidden_tap_layers(), taps);

                let _ = eng_pf.prefill(&pool, &prompt, 1).unwrap();
                let pf_taps = eng_pf.tapped_prefill().to_vec();
                let stride = taps.len() * ne;
                assert_eq!(pf_taps.len(), prompt.len() * stride);

                let mut eng_step = make_eng();
                eng_step.set_attn_fused(false);
                for (i, &tok) in prompt.iter().enumerate() {
                    let _ = eng_step.step(&pool, tok);
                    let step_tap = eng_step.tapped_lane(0);
                    let pf_slice = &pf_taps[i * stride..(i + 1) * stride];
                    let max_abs = step_tap
                        .iter()
                        .map(|v| v.abs())
                        .fold(0.0f32, f32::max)
                        .max(1.0);
                    let max_d = step_tap
                        .iter()
                        .zip(pf_slice)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_d / max_abs < 1e-4,
                        "Nanbeige unrolled tap prefill vs step max_d={max_d} max_abs={max_abs} rel={} (skip_norm={skip_norm}, tok={i}, taps={taps:?})",
                        max_d / max_abs
                    );
                    // Verify Loop-1 tap (layer 1) != Loop-2 tap (layer 3) (distinct unrolled passes!)
                    if taps == [1, 3] {
                        let l1 = &step_tap[..ne];
                        let l3 = &step_tap[ne..2 * ne];
                        let diff_loops = l1
                            .iter()
                            .zip(l3)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            diff_loops > 1e-3,
                            "Loop-1 tap (l=1) and Loop-2 tap (l=3) must be distinct (diff={diff_loops})"
                        );
                    }
                }

                // 3) verify_tree (T=12) unrolled taps match sequential step() BIT-FOR-BIT on EVERY lane!
                let eng_tree = make_eng();
                for &tok in &prompt {
                    eng_tree.step(&pool, tok);
                }
                let _ = eng_tree.verify_tree(&pool, &tree_toks, &tree_parents);
                for ln in 0..tree_toks.len() {
                    let ref_eng = make_eng();
                    for &tok in &prompt {
                        ref_eng.step(&pool, tok);
                    }
                    let d_ln = spec.depth[ln] as usize;
                    for k in 0..=d_ln {
                        let anc = spec.anc[ln][k] as usize;
                        ref_eng.step(&pool, tree_toks[anc]);
                    }
                    assert!(
                        same_bits(eng_tree.tapped_lane(ln), ref_eng.tapped_lane(0)),
                        "Nanbeige unrolled verify_tree tap not bit-exact (skip_norm={skip_norm}, taps={taps:?}, ln={ln})"
                    );
                }
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn two_wave_conditional_head_t12_bitwise_exact() {
        let dir = std::env::temp_dir().join(format!("oxe-v057-2wave-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("nanbeige_2wave.gguf");
        write_nanbeige_mini_model(&path, false);

        let prefix = [3u32, 17, 29, 41];
        // 12-node branching tree: Wave A = 0..8, Wave B = 8..12 (node 8 is child of 3, node 9 of 5).
        let parents = [-1i32, 0, 0, 1, 1, 2, 2, 3, 3, 5, 8, 9];
        let spec = fattn::TreeSpec::from_parents(&parents).unwrap();
        let low_surv = [
            1.0f32, 0.8, 0.2, 0.6, 0.1, 0.15, 0.05, 0.3, 0.1, 0.1, 0.05, 0.05,
        ];
        let high_surv = [
            1.0f32, 0.9, 0.5, 0.8, 0.4, 0.5, 0.3, 0.7, 0.5, 0.4, 0.3, 0.2,
        ];

        for nth in [1usize, 4] {
            let (plan, ws, pool) = load_test_parts(&path, nth);
            let make_eng = || {
                Engine::with_options(
                    &plan,
                    &ws,
                    cfg512(),
                    EngineOptions {
                        verify_lanes: MAX_LANES,
                        mtp: None,
                        kv_type: None,
                    },
                )
                .unwrap()
            };

            // Compute true greedy continuation from root=7 along 0 -> 1 -> 3 -> 8 -> 10
            let ref_eng = make_eng();
            for &t in &prefix {
                ref_eng.step(&pool, t);
            }
            let g0 = ref_eng.step(&pool, 7);
            let g1 = ref_eng.step(&pool, g0);
            let g3 = ref_eng.step(&pool, g1);
            let g8 = ref_eng.step(&pool, g3);

            // Case 1: Path diverges at root (none of children 1,2 match g0) + low Wave-B entry prob
            // -> Wave B MUST be skipped (active shrinks to 8), lanes 0..8 100% bit-exact!
            let miss_toks = [
                7u32,
                (g0 + 1) % 64,
                (g0 + 2) % 64,
                5,
                6,
                9,
                10,
                11,
                12,
                13,
                14,
                15,
            ];
            let eng_skip = make_eng();
            for &t in &prefix {
                eng_skip.step(&pool, t);
            }
            let (am_skip, act_skip) =
                eng_skip.verify_with_survivals(&pool, &miss_toks, Some(&parents), &low_surv);
            assert_eq!(act_skip, kernels_sys::VL_MAX_LANES);
            for &dropped in &am_skip[act_skip..MAX_LANES] {
                assert_eq!(dropped, u32::MAX);
            }
            let eng_ref = make_eng();
            for &t in &prefix {
                eng_ref.step(&pool, t);
            }
            let ref_all = eng_ref.verify_tree(&pool, &miss_toks, &parents);
            for ln in 0..act_skip {
                assert_eq!(
                    am_skip[ln], ref_all[ln],
                    "skip wave-A argmax mismatch ln={ln}"
                );
                assert!(
                    same_bits(eng_skip.logits_lane(ln), eng_ref.logits_lane(ln)),
                    "skip wave-A logits mismatch ln={ln}"
                );
            }

            // Case 2: Path crosses into Wave B (0 -> 1 -> 3 -> 8 -> 10) with low Wave-B entry prob
            // -> Wave B MUST execute (active == 12), ALL 12 lanes 100% bit-exact!
            let hit_toks = [
                7u32,
                g0,
                (g0 + 2) % 64,
                g1,
                6,
                9,
                10,
                (g3 + 1) % 64,
                g3,
                13,
                g8,
                15,
            ];
            let eng_hit = make_eng();
            for &t in &prefix {
                eng_hit.step(&pool, t);
            }
            let (am_hit, act_hit) =
                eng_hit.verify_with_survivals(&pool, &hit_toks, Some(&parents), &low_surv);
            assert_eq!(act_hit, hit_toks.len());
            let eng_ref2 = make_eng();
            for &t in &prefix {
                eng_ref2.step(&pool, t);
            }
            let ref_hit = eng_ref2.verify_tree(&pool, &hit_toks, &parents);
            for ln in 0..hit_toks.len() {
                assert_eq!(
                    am_hit[ln], ref_hit[ln],
                    "hit two-wave argmax mismatch ln={ln}"
                );
                assert!(
                    same_bits(eng_hit.logits_lane(ln), eng_ref2.logits_lane(ln)),
                    "hit two-wave logits mismatch ln={ln}"
                );
            }

            // Case 3: High Wave-B entry prob (> 0.35) -> single-wave L2-chunked Head, all 12 lanes!
            let eng_hi = make_eng();
            for &t in &prefix {
                eng_hi.step(&pool, t);
            }
            let (am_hi, act_hi) =
                eng_hi.verify_with_survivals(&pool, &miss_toks, Some(&parents), &high_surv);
            assert_eq!(act_hi, miss_toks.len());
            for ln in 0..miss_toks.len() {
                assert_eq!(am_hi[ln], ref_all[ln]);
                assert!(same_bits(eng_hi.logits_lane(ln), eng_ref.logits_lane(ln)));
            }
            let _ = &spec;
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn two_wave_conditional_head_t6_bitwise_exact() {
        let dir = std::env::temp_dir().join(format!("oxe-v059-2wave-t6-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("nanbeige_2wave_t6.gguf");
        write_nanbeige_mini_model(&path, false);

        let prefix = [3u32, 17, 29, 41];
        // 6-node branching tree: Wave A = 0..4, Wave B = 4..6 (node 4 is child of 2, node 5 of 4).
        let parents = [-1i32, 0, 1, 0, 2, 4];
        let low_surv = [1.0f32, 0.7, 0.4, 0.2, 0.18, 0.1]; // entry_prob into Wave B = 0.18 <= 0.25
        let high_surv = [1.0f32, 0.9, 0.7, 0.3, 0.45, 0.3]; // entry_prob = 0.45 > 0.25

        for nth in [1usize, 4] {
            let (plan, ws, pool) = load_test_parts(&path, nth);
            let make_eng = || {
                Engine::with_options(
                    &plan,
                    &ws,
                    cfg512(),
                    EngineOptions {
                        verify_lanes: MAX_LANES,
                        mtp: None,
                        kv_type: None,
                    },
                )
                .unwrap()
            };

            // Compute true greedy continuation from root=7 along 0 -> 1 -> 2 -> 4 -> 5
            let ref_eng = make_eng();
            for &t in &prefix {
                ref_eng.step(&pool, t);
            }
            let g0 = ref_eng.step(&pool, 7);
            let g1 = ref_eng.step(&pool, g0);
            let g2 = ref_eng.step(&pool, g1);
            let g4 = ref_eng.step(&pool, g2);

            // Case 1: Path diverges inside Wave A + low Wave-B entry prob (<= 0.25)
            // -> Wave B MUST be skipped (active shrinks to 4), lanes 0..4 100% bit-exact!
            let miss_toks = [7u32, (g0 + 1) % 64, 5, (g0 + 2) % 64, 9, 10];
            let eng_skip = make_eng();
            for &t in &prefix {
                eng_skip.step(&pool, t);
            }
            let (am_skip, act_skip) =
                eng_skip.verify_with_survivals(&pool, &miss_toks, Some(&parents), &low_surv);
            assert_eq!(act_skip, 4);
            for &dropped in &am_skip[act_skip..MAX_LANES] {
                assert_eq!(dropped, u32::MAX);
            }
            let eng_ref = make_eng();
            for &t in &prefix {
                eng_ref.step(&pool, t);
            }
            let ref_all = eng_ref.verify_tree(&pool, &miss_toks, &parents);
            for ln in 0..act_skip {
                assert_eq!(
                    am_skip[ln], ref_all[ln],
                    "t6 skip wave-A argmax mismatch ln={ln}"
                );
                assert!(
                    same_bits(eng_skip.logits_lane(ln), eng_ref.logits_lane(ln)),
                    "t6 skip wave-A logits mismatch ln={ln}"
                );
            }

            // Case 2: Path crosses into Wave B (0 -> 1 -> 2 -> 4 -> 5) with low Wave-B entry prob
            // -> Wave B MUST execute (active == 6), ALL 6 lanes 100% bit-exact!
            let hit_toks = [7u32, g0, g1, (g0 + 2) % 64, g2, g4];
            let eng_hit = make_eng();
            for &t in &prefix {
                eng_hit.step(&pool, t);
            }
            let (am_hit, act_hit) =
                eng_hit.verify_with_survivals(&pool, &hit_toks, Some(&parents), &low_surv);
            assert_eq!(act_hit, hit_toks.len());
            let eng_ref2 = make_eng();
            for &t in &prefix {
                eng_ref2.step(&pool, t);
            }
            let ref_hit = eng_ref2.verify_tree(&pool, &hit_toks, &parents);
            for ln in 0..hit_toks.len() {
                assert_eq!(
                    am_hit[ln], ref_hit[ln],
                    "t6 hit two-wave argmax mismatch ln={ln}"
                );
                assert!(
                    same_bits(eng_hit.logits_lane(ln), eng_ref2.logits_lane(ln)),
                    "t6 hit two-wave logits mismatch ln={ln}"
                );
            }

            // Case 3: High Wave-B entry prob (> 0.25) -> single-wave Head, all 6 lanes bit-exact!
            let eng_hi = make_eng();
            for &t in &prefix {
                eng_hi.step(&pool, t);
            }
            let (am_hi, act_hi) =
                eng_hi.verify_with_survivals(&pool, &miss_toks, Some(&parents), &high_surv);
            assert_eq!(act_hi, miss_toks.len());
            for ln in 0..miss_toks.len() {
                assert_eq!(am_hi[ln], ref_all[ln]);
                assert!(same_bits(eng_hi.logits_lane(ln), eng_ref.logits_lane(ln)));
            }

            // Case 4: T = 5 linear chain (single-lane Wave B mask = 1 << 4) hit path bit-exact!
            let g3 = {
                let e = make_eng();
                for &t in &prefix {
                    e.step(&pool, t);
                }
                e.step(&pool, 7);
                e.step(&pool, g0);
                e.step(&pool, g1);
                e.step(&pool, g2)
            };
            let lin5_toks = [7u32, g0, g1, g2, g3];
            let lin5_surv = [1.0f32, 0.8, 0.5, 0.3, 0.20];
            let eng_lin5 = make_eng();
            for &t in &prefix {
                eng_lin5.step(&pool, t);
            }
            let (am_lin5, act_lin5) =
                eng_lin5.verify_with_survivals(&pool, &lin5_toks, None, &lin5_surv);
            assert_eq!(act_lin5, 5);
            let eng_lin5_ref = make_eng();
            for &t in &prefix {
                eng_lin5_ref.step(&pool, t);
            }
            let ref_lin5 = eng_lin5_ref.verify(&pool, &lin5_toks);
            for ln in 0..5 {
                assert_eq!(am_lin5[ln], ref_lin5[ln]);
                assert!(same_bits(
                    eng_lin5.logits_lane(ln),
                    eng_lin5_ref.logits_lane(ln)
                ));
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn lever_a_relaxed_acceptance_strict_lock_and_two_wave_head() {
        let dir = std::env::temp_dir().join(format!("oxe-v0510-lever-a-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("nanbeige_lever_a.gguf");
        write_nanbeige_mini_model(&path, false);

        let prefix = [3u32, 17, 29, 41];
        let parents = [-1i32, 0, 1, 0, 2, 4];
        let low_surv = [1.0f32, 0.7, 0.4, 0.2, 0.18, 0.1]; // entry_prob = 0.18 <= 0.25 -> Two-Wave Head

        for nth in [1usize, 4] {
            let (plan, ws, pool) = load_test_parts(&path, nth);
            let make_eng = |keep_logits: bool| {
                let mut cfg = cfg512();
                cfg.logits = keep_logits;
                Engine::with_options(
                    &plan,
                    &ws,
                    cfg,
                    EngineOptions {
                        verify_lanes: MAX_LANES,
                        mtp: None,
                        kv_type: None,
                    },
                )
                .unwrap()
            };

            // Compute exact baseline logits along 0 -> 1 -> 2 -> 4 -> 5
            let ref_eng = make_eng(true);
            for &t in &prefix {
                ref_eng.step(&pool, t);
            }
            let g0 = ref_eng.step(&pool, 7);
            let l0 = ref_eng.logits().to_vec();
            let g1 = ref_eng.step(&pool, g0);
            let g2 = ref_eng.step(&pool, g1);
            let l2 = ref_eng.logits().to_vec();

            // Find runner-up tokens at lane 0 and lane 2 (distinct from argmax).
            let runner_of = |logits: &[f32], best: u32| -> (u32, f32, f32) {
                let best_val = logits[best as usize];
                let mut runner = (0u32, f32::NEG_INFINITY);
                for (i, &v) in logits.iter().enumerate() {
                    if i as u32 != best && v > runner.1 {
                        runner = (i as u32, v);
                    }
                }
                (runner.0, runner.1, best_val - runner.1)
            };
            let (r0, r0_val, gap0) = runner_of(&l0, g0);
            let (r2, r2_val, gap2) = runner_of(&l2, g2);
            assert!(gap0 >= 0.0 && gap2 >= 0.0);

            // 1. Strict mode (`relax_delta == 0.0`): 100% bit-exact vs untouched baseline; cand_logit = -inf.
            let mut strict_eng = make_eng(true);
            strict_eng.set_fast_config(0.0, 0.0, 0, false);
            for &t in &prefix {
                strict_eng.step(&pool, t);
            }
            let base_eng = make_eng(true);
            for &t in &prefix {
                base_eng.step(&pool, t);
            }
            let lin_toks = [7u32, r0, g1, g2];
            let g_strict = strict_eng.verify(&pool, &lin_toks);
            let g_base = base_eng.verify(&pool, &lin_toks);
            assert_eq!(g_strict, g_base);
            for ln in 0..lin_toks.len() {
                assert!(same_bits(
                    strict_eng.logits_lane(ln),
                    base_eng.logits_lane(ln)
                ));
            }
            assert!(strict_eng.cand_logit(1).is_infinite() && strict_eng.cand_logit(1) < 0.0);
            let (p0_id, p0_val) = strict_eng.gather_argmax_val(0);
            assert_eq!(p0_id, g0);
            assert_eq!(p0_val.to_bits(), l0[g0 as usize].to_bits());
            assert!(strict_eng.accepts_child(0, 1, r0, p0_id, p0_val).is_none());
            assert_eq!(
                strict_eng.accepts_child(0, 1, g0, p0_id, p0_val),
                Some(p0_val)
            );

            // 2. Relaxed mode with `cfg.logits == false`! L1 candidate capture matches exact logit bit-for-bit.
            let mut fast_eng = make_eng(false);
            let delta_pass = (gap0 + 0.01).max(0.20);
            fast_eng.set_fast_config(delta_pass, 0.0, 0, false);
            for &t in &prefix {
                fast_eng.step(&pool, t);
            }
            let g_fast = fast_eng.verify(&pool, &[7u32, r0, (r0 + 1) % 64]);
            assert_eq!(g_fast[0], g0);
            let (fp0_id, fp0_val) = fast_eng.gather_argmax_val(0);
            assert_eq!(fp0_id, g0);
            assert_eq!(fp0_val.to_bits(), l0[g0 as usize].to_bits());
            assert_eq!(
                fast_eng.cand_logit(1).to_bits(),
                r0_val.to_bits(),
                "L1 cand_logit must match exact full logit even when cfg.logits == false (nth={nth})"
            );
            assert_eq!(
                fast_eng.accepts_child(0, 1, r0, fp0_id, fp0_val),
                Some(r0_val)
            );

            // Threshold rejection: `delta < gap0` must reject `r0` (when gap0 > 1e-5).
            if gap0 > 1e-5 {
                fast_eng.set_fast_config((gap0 * 0.5).max(1e-6), 0.0, 0, false);
                assert!(fast_eng.accepts_child(0, 1, r0, fp0_id, fp0_val).is_none());
            }

            // 3. Special-token lock (`strict_tokens`): locking `pred_id` or `child_tok` forces exact match.
            fast_eng.set_fast_config(delta_pass, 0.0, 0, false);
            fast_eng.set_strict_tokens(&[g0]);
            assert!(
                fast_eng.accepts_child(0, 1, r0, fp0_id, fp0_val).is_none(),
                "strict_tokens must reject relaxed substitution when pred_id is locked"
            );
            assert_eq!(
                fast_eng.accepts_child(0, 1, g0, fp0_id, fp0_val),
                Some(fp0_val),
                "strict_tokens must still accept exact argmax match"
            );
            fast_eng.set_strict_tokens(&[r0]);
            assert!(
                fast_eng.accepts_child(0, 1, r0, fp0_id, fp0_val).is_none(),
                "strict_tokens must reject relaxed substitution into a locked control token"
            );
            fast_eng.set_strict_tokens(&[]);
            assert_eq!(
                fast_eng.accepts_child(0, 1, r0, fp0_id, fp0_val),
                Some(r0_val)
            );

            // 4. Two-Wave Conditional Head Wave-A sync:
            // Tree: 0 -> 1(g0) -> 2(g1) -> 4(r2, in Wave B!) -> 5(11), sibling 3((g0+2)%64).
            let tree_toks = [7u32, g0, g1, (g0 + 2) % 64, r2, 11];

            // Strict mode: Wave-A sees lane 4 != g2 -> skips Wave B (active == 4).
            let eng_2w_strict = make_eng(false);
            for &t in &prefix {
                eng_2w_strict.step(&pool, t);
            }
            let (_, act_strict) =
                eng_2w_strict.verify_with_survivals(&pool, &tree_toks, Some(&parents), &low_surv);
            assert_eq!(
                act_strict, 4,
                "strict Two-Wave Head must skip Wave B on non-argmax"
            );

            // Relaxed mode (`delta >= gap2`): Wave-A accepts relaxed child lane 4 -> MUST run Wave B!
            let mut eng_2w_fast = make_eng(false);
            eng_2w_fast.set_fast_config((gap2 + 0.01).max(0.20), 0.0, 0, false);
            for &t in &prefix {
                eng_2w_fast.step(&pool, t);
            }
            let (am_2w_fast, act_fast) =
                eng_2w_fast.verify_with_survivals(&pool, &tree_toks, Some(&parents), &low_surv);
            assert_eq!(
                act_fast,
                tree_toks.len(),
                "relaxed Two-Wave Head must NOT skip Wave B when relaxed child enters Wave B (nth={nth})"
            );
            assert_eq!(eng_2w_fast.cand_logit(4).to_bits(), r2_val.to_bits());
            // Compare Wave-B argmax + cand_logit(5) against full single-wave verify_tree!
            let mut eng_2w_ref = make_eng(true);
            eng_2w_ref.set_fast_config((gap2 + 0.01).max(0.20), 0.0, 0, false);
            for &t in &prefix {
                eng_2w_ref.step(&pool, t);
            }
            let am_2w_ref = eng_2w_ref.verify_tree(&pool, &tree_toks, &parents);
            for ln in 0..tree_toks.len() {
                assert_eq!(
                    am_2w_fast[ln], am_2w_ref[ln],
                    "two-wave relaxed argmax ln={ln}"
                );
            }
            assert_eq!(
                eng_2w_fast.cand_logit(5).to_bits(),
                eng_2w_ref.logits_lane(4)[11].to_bits(),
                "Wave-B child cand_logit(5) must match lane 4's exact logit"
            );

            // Strict-token lock at node 2 (`g2`): Wave-A must lock delta=0 and skip Wave B again!
            let mut eng_2w_lock = make_eng(false);
            eng_2w_lock.set_fast_config((gap2 + 0.01).max(0.20), 0.0, 0, false);
            eng_2w_lock.set_strict_tokens(&[g2]);
            for &t in &prefix {
                eng_2w_lock.step(&pool, t);
            }
            let (_, act_lock) =
                eng_2w_lock.verify_with_survivals(&pool, &tree_toks, Some(&parents), &low_surv);
            assert_eq!(
                act_lock, 4,
                "strict_tokens lock at Wave-A node must keep Wave B skipped"
            );
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn lever_b_moe_pruning_renorm_and_bit_exact_reference_parity() {
        let dir = std::env::temp_dir().join(format!("oxe-v0510-lever-b-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("minicpm5_lever_b.gguf");
        super::w4c_oryon_tests::write_minicpm5_12c_model(&path);

        // 1. Direct unit check of `Engine::route` pruning + hard floor `min_k = 10` + renormalization.
        {
            let (plan, ws, _pool) = load_test_parts(&path, 1);
            let mut eng = Engine::with_options(
                &plan,
                &ws,
                cfg512(),
                EngineOptions {
                    verify_lanes: MAX_LANES,
                    mtp: None,
                    kv_type: None,
                },
            )
            .unwrap();
            let moe_l = plan
                .layers
                .iter()
                .position(|l| matches!(l.ffn, Ffn::Moe(_)))
                .expect("minicpm5_12c has MoE layers");
            let d = &plan.desc;
            assert_eq!(d.n_expert_used, 16);
            // Write synthetic router logits where top 10 experts are strong (+3.0) and the next
            // 6 experts are very small (-5.0) -> normalized weights for bottom 6 are << 0.035!
            // Also include 3 medium experts (-1.0) in a second check to test intermediate k_eff.
            let write_logits = |e: &Engine, vals: &[f32]| unsafe {
                e.scratch.router.at(0, 0..d.n_expert).copy_from_slice(vals);
            };
            // Case A: 8 strong (+4.0) + 24 tiny (-6.0) -> bottom 8 of top-16 are < 0.035,
            // so pruning MUST stop at hard floor `min_k = 10`!
            let mut lg_floor = vec![-6.0f32; d.n_expert];
            for v in lg_floor.iter_mut().take(8) {
                *v = 4.0;
            }
            write_logits(&eng, &lg_floor);
            // Strict first: k_eff == 16
            eng.set_fast_config(0.0, 0.0, 0, false);
            {
                let all = unsafe { &mut *eng.threads[0].get() };
                // Dropping 36% of normalized mass requires full renormalization.
                // Square-root scaling would leave only 80% of the target mass.
                assert!(d.expert_weights_norm);
                all[0].w[..10].fill(0.064);
                eng.route_finalize(&mut all[0], 1.0, 16, 10);
                let expected = if d.expert_weights_scale == 0.0 {
                    1.0
                } else {
                    d.expert_weights_scale
                };
                assert!((all[0].w[..10].iter().sum::<f32>() - expected).abs() < 1e-5);
                eng.route(&mut all[0], moe_l, 0);
                assert_eq!(all[0].k_eff, 16);
            }
            // Fast with tau=0.035, min_k=10 (and default min_k=0 -> 10 for 16-expert):
            for min_k_arg in [10usize, 0usize] {
                eng.set_fast_config(0.0, 0.035, min_k_arg, false);
                let all = unsafe { &mut *eng.threads[0].get() };
                eng.route(&mut all[0], moe_l, 0);
                assert_eq!(
                    all[0].k_eff, 10,
                    "hard floor must clamp k_eff to 10 (min_k_arg={min_k_arg})"
                );
                let sc = if d.expert_weights_scale != 0.0 && d.expert_weights_scale != 1.0 {
                    d.expert_weights_scale
                } else {
                    1.0
                };
                let sum_norm: f32 = all[0].w[..10].iter().map(|&w| w / sc).sum();
                assert!(
                    (sum_norm - 1.0).abs() < 1e-5,
                    "renormalized surviving weights must sum to 1.0, got {sum_norm}"
                );
            }

            // Case B: 13 strong (+3.0) + 19 tiny (-6.0) -> exactly 3 experts < 0.035 dropped -> k_eff == 13!
            let mut lg_mid = vec![-6.0f32; d.n_expert];
            for v in lg_mid.iter_mut().take(13) {
                *v = 3.0;
            }
            write_logits(&eng, &lg_mid);
            eng.set_fast_config(0.0, 0.035, 10, false);
            {
                let all = unsafe { &mut *eng.threads[0].get() };
                eng.route(&mut all[0], moe_l, 0);
                assert_eq!(all[0].k_eff, 13);
                let sc = if d.expert_weights_scale != 0.0 && d.expert_weights_scale != 1.0 {
                    d.expert_weights_scale
                } else {
                    1.0
                };
                let sum_norm: f32 = all[0].w[..13].iter().map(|&w| w / sc).sum();
                assert!((sum_norm - 1.0).abs() < 1e-5, "sum_norm={sum_norm}");
            }
        }

        // 2. End-to-end bit-exact parity across fused vs non-fused, T=1 vs T=4 verify,
        //    including 12-thread (`nt = 12`, unlocking 0-barrier single-wave L1 path when k_eff <= 12!).
        for nth in [1usize, 4, 12] {
            let (plan, ws, pool) = load_test_parts(&path, nth);
            let make_eng = |fused: bool, tau: f32, min_k: usize| {
                let mut e = Engine::with_options(
                    &plan,
                    &ws,
                    cfg512(),
                    EngineOptions {
                        verify_lanes: MAX_LANES,
                        mtp: None,
                        kv_type: None,
                    },
                )
                .unwrap();
                e.set_moe_fused(fused);
                e.set_fast_config(0.0, tau, min_k, false);
                e
            };

            // Use tau=0.075 (above uniform 1/16 = 0.0625) so synthetic weights actively prune down
            // toward min_k = 10 (exercising 10 <= 12 zero-barrier path on nt = 12!).
            for (tau, min_k) in [(0.0f32, 0usize), (0.035, 10), (0.075, 10)] {
                let ef = make_eng(true, tau, min_k);
                let er = make_eng(false, tau, min_k);
                for &tok in &[1u32, 5, 19, 37] {
                    let gf = ef.step(&pool, tok);
                    let gr = er.step(&pool, tok);
                    assert_eq!(gf, gr, "step argmax mismatch nth={nth} tau={tau}");
                    assert!(
                        same_bits(ef.logits(), er.logits()),
                        "fused vs non-fused MoE pruning logits mismatch nth={nth} tau={tau}"
                    );
                }

                // Multi-lane verify (T=4) must be bit-identical between fused and non-fused AND
                // match sequential T=1 steps bit-for-bit!
                let batch = [2u32, 11, 23, 47];
                let gf_v = ef.verify(&pool, &batch);
                let gr_v = er.verify(&pool, &batch);
                for ln in 0..batch.len() {
                    assert_eq!(
                        gf_v[ln], gr_v[ln],
                        "verify argmax mismatch ln={ln} nth={nth}"
                    );
                    assert!(
                        same_bits(ef.logits_lane(ln), er.logits_lane(ln)),
                        "verify fused vs non-fused mismatch ln={ln} nth={nth} tau={tau}"
                    );
                }

                let eseq = make_eng(false, tau, min_k);
                for &tok in &[1u32, 5, 19, 37] {
                    eseq.step(&pool, tok);
                }
                for (ln, &tok) in batch.iter().enumerate() {
                    let gs = eseq.step(&pool, tok);
                    assert_eq!(gs, gf_v[ln], "verify vs seq step argmax ln={ln} nth={nth}");
                    assert!(
                        same_bits(eseq.logits(), ef.logits_lane(ln)),
                        "verify vs seq step logits ln={ln} nth={nth} tau={tau}"
                    );
                }
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    #[expect(clippy::identity_op, clippy::needless_range_loop)]
    fn v0511_gap12_token_lock_tiers_and_layer_adaptive_batch_moe_pruning() {
        let dir = std::env::temp_dir().join(format!("oxe-v0511-gap12-moe-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("minicpm5_v0511.gguf");
        w4c_oryon_tests::write_minicpm5_12c_model(&path);
        let (plan, ws, pool) = load_test_parts(&path, 4);
        let mut eng = Engine::with_options(
            &plan,
            &ws,
            cfg512(),
            EngineOptions {
                verify_lanes: MAX_LANES,
                mtp: None,
                kv_type: None,
            },
        )
        .unwrap();

        // 1. Verify 0-B DRAM `argmax2` tracking (`gather_argmax_top2`) vs exact sorted logits,
        //    plus packed 2-bit `token_lock_tiers` and `delta_eff(gap12, tier)` in `accepts_child`!
        let _ = eng.verify(&pool, &[1, 7, 13]);
        let (id0, v1, v2) = eng.gather_argmax_top2(0);
        let lg0 = eng.logits_lane(0);
        let mut sorted: Vec<(f32, u32)> = lg0
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i as u32))
            .collect();
        sorted.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        assert_eq!(id0, sorted[0].1);
        assert_eq!(v1.to_bits(), sorted[0].0.to_bits());
        assert_eq!(v2.to_bits(), sorted[1].0.to_bits());

        // Pack 2-bit tiers: tok 0=OPEN(0), tok 1=SOFT(1), tok 2=TIGHT(2), tok 3=HARD(3).
        let packed = [0u8 | (1u8 << 2) | (2u8 << 4) | (3u8 << 6)];
        eng.set_token_lock_tiers(&packed);
        assert_eq!(eng.token_lock_tier(0), Engine::TOKEN_LOCK_OPEN);
        assert_eq!(eng.token_lock_tier(1), Engine::TOKEN_LOCK_SOFT);
        assert_eq!(eng.token_lock_tier(2), Engine::TOKEN_LOCK_TIGHT);
        assert_eq!(eng.token_lock_tier(3), Engine::TOKEN_LOCK_HARD);

        let mut cfg = FastModeV2Config::strict();
        cfg.relax_delta = 0.40;
        cfg.gap_lock = 2.0;
        eng.set_fast_config_v2(cfg);
        assert!((eng.delta_eff(0.0, Engine::TOKEN_LOCK_OPEN) - 0.40).abs() < 1e-6);
        assert!((eng.delta_eff(1.0, Engine::TOKEN_LOCK_OPEN) - 0.20).abs() < 1e-6);
        assert!((eng.delta_eff(1.0, Engine::TOKEN_LOCK_SOFT) - 0.10).abs() < 1e-6);
        assert!((eng.delta_eff(1.0, Engine::TOKEN_LOCK_TIGHT) - 0.07).abs() < 1e-6);
        assert_eq!(eng.delta_eff(0.0, Engine::TOKEN_LOCK_HARD), 0.0);
        assert_eq!(eng.delta_eff(2.5, Engine::TOKEN_LOCK_OPEN), 0.0);

        // Verify `accepts_child` enforces the exact same `delta_eff(gap12, tier)`!
        // Override thread 0's argmax slots to plant a controlled gap12 = 1.0 (v1=10.0, v2=9.0).
        unsafe {
            for t in 0..plan.nthreads {
                let s = eng.scratch.argmax.at(0, t * 16..t * 16 + 2);
                s[0] = (f32::NEG_INFINITY, u32::MAX);
                s[1] = (f32::NEG_INFINITY, u32::MAX);
            }
            let s0 = eng.scratch.argmax.at(0, 0..2);
            s0[0] = (10.0, 0);
            s0[1] = (9.0, 4);
        }
        // Plant cand_logit[1] = 9.85 (diff = 0.15):
        // - OPEN (delta_eff=0.20): ACCEPTED!
        // - SOFT (delta_eff=0.10): REJECTED!
        // - HARD (delta_eff=0.00): REJECTED!
        eng.cand_val[1].store(9.85f32.to_bits(), Relaxed);
        assert!(eng.accepts_child(0, 1, 0, 0, 10.0).is_some());
        assert!(eng.accepts_child(0, 1, 4, 0, 10.0).is_some()); // tok 4 is OPEN (out of packed table)
        assert!(eng.accepts_child(0, 1, 1, 0, 10.0).is_none()); // tok 1 is SOFT (0.10 < 0.15)
        assert!(eng.accepts_child(0, 1, 3, 0, 10.0).is_none()); // tok 3 is HARD (0.00)

        assert!(eng.accepts_child(0, 1, 4, 3, 10.0).is_none()); // HARD winner

        // `accepts_bonus_token` enforces identical two-sided HARD/SOFT/gap12 locks!
        assert!(eng.accepts_bonus_token(0, 0, 0, 10.0).is_some()); // exact match
        assert!(eng.accepts_bonus_token(0, 3, 0, 10.0).is_none()); // HARD candidate
        assert!(eng.accepts_bonus_token(0, 4, 3, 10.0).is_none()); // HARD winner
        assert!(eng.accepts_bonus_token(0, 4, 0, 100.0).is_none()); // gap12 >= gap_lock (or huge deficit)

        // 2. Verify Layer-Adaptive MoE Pruning + Batch-Aware Singleton Tail Pruning!
        let moe_layers: Vec<usize> = plan
            .layers
            .iter()
            .enumerate()
            .filter_map(|(i, l)| matches!(l.ffn, Ffn::Moe(_)).then_some(i))
            .collect();
        let l0 = moe_layers[0];
        let d = &plan.desc;
        assert_eq!(d.n_expert_used, 16);

        // Configure edge_first = l0 + 1 so `l0` is an edge layer -> MUST stay at full k=16!
        let mut moe_cfg = FastModeV2Config::fast();
        moe_cfg.moe_edge_first = l0 + 1;
        moe_cfg.moe_edge_last = 0;
        moe_cfg.moe_k_mid = 8;
        moe_cfg.moe_tau_solo = 0.055;
        moe_cfg.moe_k_floor = 6;
        eng.set_fast_config_v2(moe_cfg);
        let mut lg_base = vec![-6.0f32; d.n_expert];
        for v in lg_base.iter_mut().take(16) {
            *v = 2.0;
        }
        unsafe {
            eng.scratch
                .router
                .at(0, 0..d.n_expert)
                .copy_from_slice(&lg_base)
        };
        {
            let all = unsafe { &mut *eng.threads[0].get() };
            eng.route_all(&mut all[..1], l0, false);
            assert_eq!(all[0].k_eff, 16, "edge layer must stay at full k=16");
        }

        // Now mark `l0` as a middle layer (`edge_first = 0, edge_last = 0`):
        moe_cfg.moe_edge_first = 0;
        moe_cfg.moe_edge_last = 0;
        eng.set_fast_config_v2(moe_cfg);
        // Single-lane decode: must prune down to `k_mid = 8`!
        {
            let all = unsafe { &mut *eng.threads[0].get() };
            eng.route_all(&mut all[..1], l0, false);
            assert_eq!(
                all[0].k_eff, 8,
                "single-lane middle layer must prune to k_mid=8"
            );
        }

        // Multi-lane batch (`tss.len() == 2`):
        // Lane 0 routes to experts 0..10 (strong, shared with lane 1!) + 10..16 (weak singletons).
        // Lane 1 routes to experts 0..10 (shared!) + 20..26 (weak singletons).
        // Shared experts 0..10 (`freq == 2`, 0 MB extra DRAM) MUST ALL BE KEPT (> k_mid = 8!),
        // while all 6 singleton tail experts (`freq == 1`, `rank >= 8` or `w < tau_solo`) MUST BE PRUNED!
        let mut lg_ln0 = vec![-8.0f32; d.n_expert];
        let mut lg_ln1 = vec![-8.0f32; d.n_expert];
        for e in 0..10 {
            lg_ln0[e] = 2.5;
            lg_ln1[e] = 2.5;
        }
        for e in 10..16 {
            lg_ln0[e] = -1.5; // singleton tail for lane 0
        }
        for e in 20..26 {
            lg_ln1[e] = -1.5; // singleton tail for lane 1
        }
        unsafe {
            eng.scratch
                .router
                .at(0, 0..d.n_expert)
                .copy_from_slice(&lg_ln0);
            eng.scratch
                .router
                .at(1, 0..d.n_expert)
                .copy_from_slice(&lg_ln1);
        }
        {
            let all = unsafe { &mut *eng.threads[0].get() };
            eng.route_all(&mut all[..2], l0, false);
            assert_eq!(
                all[0].k_eff, 10,
                "lane 0 must keep all 10 shared experts and drop all 6 singleton tails"
            );
            assert_eq!(
                all[1].k_eff, 10,
                "lane 1 must keep all 10 shared experts and drop all 6 singleton tails"
            );
            for ln in 0..2 {
                let ids: Vec<i32> = all[ln].ids[..10].to_vec();
                for e in 0..10i32 {
                    assert!(ids.contains(&e), "shared expert {e} missing in lane {ln}");
                }
                let sc = if d.expert_weights_scale != 0.0 && d.expert_weights_scale != 1.0 {
                    d.expert_weights_scale
                } else {
                    1.0
                };
                let wsum: f32 = all[ln].w[..10].iter().map(|&w| w / sc).sum();
                assert!(
                    (wsum - 1.0).abs() < 1e-5,
                    "renormalized batch weights must sum to 1.0, got {wsum}"
                );
            }
        }
        // With a fixed budget, shared tail experts must not depend on
        // whether an unrelated lane was scheduled alongside the anchor.
        moe_cfg.moe_k_floor = 8;
        eng.set_fast_config_v2(moe_cfg);
        let mut all = std::mem::take(eng.threads[0].get_mut());
        eng.route_all(&mut all[..1], l0, false);
        let ids = all[0].ids[..8].to_vec();
        let weights = all[0].w[..8].to_vec();
        eng.route_all(&mut all[..2], l0, true);
        assert_eq!(all[0].k_eff, 16);
        assert_eq!(all[1].k_eff, 16);
        // The next neural step must recover its configured budget and weights.
        eng.route_all(&mut all[..2], l0, false);
        assert_eq!(all[0].k_eff, 8);
        assert_eq!(all[0].ids[..8], ids);
        assert_eq!(all[0].w[..8], weights);

        // Ten shared experts plus four singletons survive. The anchor
        // must agree bit for bit with the original unpruned route.
        eng.route_all(&mut all[..2], l0, true);
        let anchor = all[0].w[..16].to_vec();
        let ids = all[0].ids[..16].to_vec();
        eng.moe_union_budget = 20;
        eng.moe_budget_lane_floor = 4;
        assert_eq!(eng.route_budget_union(&mut all[..2], l0, &[1., 0.75]), 2);
        assert_eq!(all[0].ids[..16], ids);
        assert!(same_bits(&all[0].w[..16], &anchor));
        assert_eq!(all[1].k_eff, 14);
        assert!((ops::sum(&all[1].w[..14]) - ops::sum(&anchor)).abs() < 1e-5);
        // Disjoint equal-weight routes retain only 4/16 mass. Later
        // lanes cannot rescue this invalid prefix.
        // SAFETY: the pool is idle and the test owns both router rows.
        unsafe {
            for ln in 0..2 {
                let row = eng.scratch.router.at(ln, 0..32);
                row.fill(-20.);
                row[ln * 16..ln * 16 + 16].fill(8.);
            }
        }
        assert_eq!(eng.route_budget_union(&mut all[..2], l0, &[1., 1.]), 1);
        assert_eq!(all[0].k_eff, 16);
        *eng.threads[0].get_mut() = all;
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    #[expect(clippy::needless_range_loop)]
    fn v0511_nanbeige_cascaded_split_loop_verify_zero_kv_holes_and_exact_kv() {
        let dir =
            std::env::temp_dir().join(format!("oxe-v0511-nanbeige-cascade-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("nanbeige_cascade.gguf");
        write_nanbeige_mini_model(&path, false);

        for kv_ty in [KvType::F16, KvType::KV8] {
            let (plan, ws, pool) = load_test_parts(&path, 4);
            let make_eng = || {
                let mut e = Engine::with_options(
                    &plan,
                    &ws,
                    cfg512(),
                    EngineOptions {
                        verify_lanes: MAX_LANES,
                        mtp: None,
                        kv_type: Some(kv_ty),
                    },
                )
                .unwrap();
                // Tap BOTH Loop-1 layers (0, 1) AND Loop-2 layers (2, 3)!
                e.set_hidden_tap(&[0, 1, 2, 3]);
                e
            };

            // The lazy linear queue must materialize every accepted K/V
            // before exposing the position, even when all heads are skipped.
            for (count, mask) in [(16, 0), (7, 1 << 6), (1, 0)] {
                let lazy = make_eng();
                let plain = make_eng();
                let tokens = &[5u32; 16][..count];
                let mut hidden = Vec::new();
                lazy.verify_loop1_cached(&pool, tokens, None, &mut hidden);
                lazy.verify_loop2_only(&pool, tokens, &hidden, None, mask);
                lazy.commit(count);
                for &t in tokens {
                    plain.step(&pool, t);
                }
                assert_eq!(plain.pos(), lazy.pos());
                for ai in 0..plan.desc.n_attention() {
                    for head in 0..plan.desc.n_head_kv {
                        let (k, v) = lazy.kv_head_f32(ai, head, count);
                        let (kr, vr) = plain.kv_head_f32(ai, head, count);
                        assert!(same_bits(&k, &kr) && same_bits(&v, &vr));
                    }
                }
            }
            let eng_cas = make_eng();
            let eng_ref = make_eng();

            // Shared prefix so pos0 > 0.
            for &tok in &[3u32, 11, 27, 42] {
                assert_eq!(eng_cas.step(&pool, tok), eng_ref.step(&pool, tok));
            }
            assert_eq!(eng_cas.pos(), 4);

            // Branching 6-lane tree:
            //   0 (tok=5) -> 1 (tok=9) -> 3 (tok=14) -> 5 (tok=21)
            //            \-> 2 (tok=18) [DEAD BRANCH we will prune!]
            //                  1 -> 4 (tok=31)
            let tree_toks = [5u32, 9, 18, 14, 31, 21];
            let tree_pars = [-1i32, 0, 0, 1, 1, 3];
            let mut x_l1 = Vec::new();
            let l1 = eng_cas.verify_loop1_cached(&pool, &tree_toks, Some(&tree_pars), &mut x_l1);
            assert_eq!(x_l1.len(), tree_toks.len() * plan.desc.n_embd);
            // Verify Loop-1 captured top-2 and finite child candidate logits!
            for ln in 0..tree_toks.len() {
                assert!(l1[ln].1.is_finite() && l1[ln].2.is_finite());
                assert!(l1[ln].1 >= l1[ln].2);
                if ln >= 1 {
                    assert!(l1[ln].3.is_finite(), "lane {ln} cand_val_L1 must be finite");
                }
            }

            // Prune non-contiguous dead lane 2! Surviving original lanes: [0, 1, 3, 4, 5].
            let surv_orig = [0usize, 1, 3, 4, 5];
            let surv_toks = [5u32, 9, 14, 31, 21];
            let surv_pars = [-1i32, 0, 1, 1, 2]; // compacted parents for [0, 1, 3, 4, 5]
            let ne = plan.desc.n_embd;
            let mut surv_x_l1 = Vec::with_capacity(surv_orig.len() * ne);
            for &orig in &surv_orig {
                surv_x_l1.extend_from_slice(&x_l1[orig * ne..(orig + 1) * ne]);
            }
            eng_cas.compact_loop1_kv(tree_toks.len(), &surv_orig);

            // Selective `head_mask`: SKIP Loop-2 LM-head on surviving lane 1 (bit 1 = 0) AND lane 3 (bit 3 = 0),
            // running Loop-2 Head ONLY on lanes {0, 2, 4} (`head_mask = 0b10101`), while Loop-2 KV + taps
            // MUST stay 100% populated on ALL 5 surviving lanes with ZERO KV holes!
            let head_mask: u32 = (1 << 0) | (1 << 2) | (1 << 4);
            let g2 = eng_cas.verify_loop2_only(
                &pool,
                &surv_toks,
                &surv_x_l1,
                Some(&surv_pars),
                head_mask,
            );
            assert_ne!(g2[0], u32::MAX);
            assert_eq!(g2[1], u32::MAX, "lane 1 skipped Head -> u32::MAX");
            assert_ne!(g2[2], u32::MAX);
            assert_eq!(g2[3], u32::MAX, "lane 3 skipped Head -> u32::MAX");
            assert_ne!(g2[4], u32::MAX);

            // Commit path [0, 1, 2, 4] (tokens [5, 9, 14, 21]) — note lane 1 skipped Loop-2 Head
            // AND lane 4 jumped over sibling lane 3!
            let commit_path = [0usize, 1, 2, 4];
            let cas_taps: Vec<Vec<f32>> = commit_path
                .iter()
                .map(|&ln| eng_cas.tapped_lane(ln).to_vec())
                .collect();
            eng_cas.commit_tree(&commit_path);
            assert_eq!(eng_cas.pos(), 8);

            // Run reference engine sequentially along exact committed path [5, 9, 14, 21]:
            let mut ref_taps = Vec::new();
            let mut ref_g = Vec::new();
            for &tok in &[5u32, 9, 14, 21] {
                ref_g.push(eng_ref.step(&pool, tok));
                ref_taps.push(eng_ref.tapped_lane(0).to_vec());
            }
            assert_eq!(g2[0], ref_g[0]);
            assert_eq!(g2[2], ref_g[2]);
            assert_eq!(g2[4], ref_g[3]);

            // 1. Verify BOTH Loop-1 AND Loop-2 hidden taps are 0-ULP bit-exact on every committed lane!
            for r in 0..4 {
                assert!(
                    same_bits(&cas_taps[r], &ref_taps[r]),
                    "kv={kv_ty:?} committed step {r} Loop-1+Loop-2 tapped hidden states differ!"
                );
            }

            // 2. Verify FULL KV cache (`0..8`, ALL Loop-1 AND Loop-2 layers) is 0-ULP bit-exact (ZERO KV holes)!
            let n_att = plan.desc.n_attention();
            assert_eq!(n_att, 4, "2 blocks * 2 loops = 4 KV layers");
            let nkv = plan.desc.n_head_kv;
            for ai in 0..n_att {
                for kvh in 0..nkv {
                    let (kc, vc) = eng_cas.kv_head_f32(ai, kvh, 8);
                    let (kr, vr) = eng_ref.kv_head_f32(ai, kvh, 8);
                    assert!(
                        same_bits(&kc, &kr),
                        "kv={kv_ty:?} layer {ai} kvh {kvh} K cache mismatch (KV hole!)"
                    );
                    assert!(
                        same_bits(&vc, &vr),
                        "kv={kv_ty:?} layer {ai} kvh {kvh} V cache mismatch (KV hole!)"
                    );
                }
            }

            // 3. Verify subsequent decode steps after cascade commit remain 100% bit-identical to reference!
            for &tok in &[7u32, 19, 33] {
                let gc = eng_cas.step(&pool, tok);
                let gr = eng_ref.step(&pool, tok);
                assert_eq!(gc, gr, "kv={kv_ty:?} post-cascade step mismatch");
                assert!(
                    same_bits(eng_cas.logits(), eng_ref.logits()),
                    "kv={kv_ty:?} post-cascade logits mismatch"
                );
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn v0513_1d_last_verify_drop_layer_mid_vs_two_wave_head() {
        let dir =
            std::env::temp_dir().join(format!("oxe-v0513-1d-droplayer-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("mcpm5_6l_droplayer.gguf");
        write_minicpm5_6layer_model(&path);

        let (plan, ws, pool) = load_test_parts(&path, 2);
        let n_layer = plan.desc.n_layer;
        assert!(n_layer >= 6);

        let make_eng = || {
            Engine::with_options(
                &plan,
                &ws,
                cfg512(),
                EngineOptions {
                    verify_lanes: 12,
                    mtp: None,
                    kv_type: None,
                },
            )
            .unwrap()
        };

        // 1. High survival (no drop): `last_verify_drop_layer() == n_layer`.
        let toks6 = [3u32, 11, 27, 45, 52, 61];
        let hi_surv6 = [1.0f32, 0.95, 0.90, 0.85, 0.80, 0.75];
        let eng_hi = make_eng();
        let (_, act_hi) = eng_hi.verify_with_survivals(&pool, &toks6, None, &hi_surv6);
        assert_eq!(act_hi, 6);
        assert_eq!(eng_hi.last_verify_drop_layer(), n_layer);

        // 2. Low trailing survival (< 0.25) triggers Mid-Verify MoE drop at `l >= 4`:
        //    `last_verify_drop_layer()` MUST report the exact first shrink layer (`4 <= d < n_layer`)!
        let lo_surv6 = [1.0f32, 0.90, 0.70, 0.10, 0.05, 0.02];
        let eng_mid = make_eng();
        let (_, act_mid) = eng_mid.verify_with_survivals(&pool, &toks6, None, &lo_surv6);
        assert!(
            (3..6).contains(&act_mid),
            "expected mid-verify drop to shrink 6 -> 3..6, got {act_mid}"
        );
        let d_mid = eng_mid.last_verify_drop_layer();
        assert!(
            (4..n_layer).contains(&d_mid),
            "mid-verify drop must report exact layer in 4..{n_layer}, got {d_mid}"
        );

        // 3. Two-Wave Conditional `Head` skip ONLY:
        //    All survivals >= 0.26 so Mid-Verify Lane Drop (`< 0.25`) NEVER fires, while
        //    `surv[8] = 0.28 <= 0.35` arms Two-Wave `Head` for `T = 12` (Wave A = 0..8).
        //    Force root mismatch so Wave B is skipped (`active == 8`), and confirm
        //    `last_verify_drop_layer() == n_layer` (NOT misclassified as a mid-layer drop!).
        let ref_eng = make_eng();
        let g0 = ref_eng.step(&pool, 7);
        let toks12 = [7u32, (g0 + 1) % 64, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39];
        let tw_surv12 = [
            1.0f32, 0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.35, 0.28, 0.27, 0.26, 0.26,
        ];
        let eng_tw = make_eng();
        let (_, act_tw) = eng_tw.verify_with_survivals(&pool, &toks12, None, &tw_surv12);
        assert_eq!(
            act_tw,
            kernels_sys::VL_MAX_LANES,
            "Two-Wave Head should skip Wave B to active=8"
        );
        assert_eq!(
            eng_tw.last_verify_drop_layer(),
            n_layer,
            "Two-Wave Head-only skip must report drop_layer == n_layer ({n_layer})"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    #[ignore = "requires MINICPM5_GGUF and room for the file-backed weight cache"]
    fn minicpm5_live_copy_windows() {
        let path = std::path::PathBuf::from(std::env::var_os("MINICPM5_GGUF").unwrap());
        let cpus = sched::online_allowed_cpus();
        let cpus = &cpus[..cpus.len().min(7)];
        let g = Gguf::open(&path).unwrap();
        let desc = ModelDesc::from_header(&g.header).unwrap();
        assert_eq!(desc.arch, "minicpm5_moe");
        let plan = Plan::build(&g.header, &desc, cpus.len(), 512).unwrap();
        plan.check_coverage().unwrap();
        let ws = WeightStore::load(
            g,
            &plan,
            &LoadOptions {
                backing: Backing::File,
                verify: Verify::Sample,
                threads: cpus.len(),
                cache_dir: None,
                progress: false,
                thp_collapse: false,
                mlock: false,
                sha_from_env: false,
                tight_mini: None,
                fault_in: None,
                cancel: None,
            },
        )
        .unwrap();
        let pool = Pool::new(cpus, Duration::from_micros(50)).unwrap();
        let mut eng = Engine::with_options(
            &plan,
            &ws,
            cfg512(),
            EngineOptions {
                verify_lanes: MAX_LANES,
                mtp: None,
                kv_type: None,
            },
        )
        .unwrap();
        let mut tokens = vec![7];
        let mut gold = Vec::with_capacity(128);
        for i in 0..129 {
            tokens.push(eng.step(&pool, tokens[i]));
            if i < 128 {
                gold.push(eng.logits().to_vec());
            }
        }
        let last = eng.logits().to_vec();
        // Argmax-only calls leave stale logit buffers. Compare exhaustive
        // rows separately, then require every copy winner and replay state.
        eng.reset();
        for start in (0..128).step_by(MAX_LANES) {
            let got = eng.verify(&pool, &tokens[start..start + MAX_LANES]);
            for lane in 0..MAX_LANES {
                assert_eq!(got[lane], tokens[start + lane + 1]);
                assert!(same_bits(eng.logits_lane(lane), &gold[start + lane]));
            }
            eng.commit(MAX_LANES);
        }
        drop(gold);
        // Isolate verification throughput with a known perfect proposal.
        // Time the same trajectory and include the full vocabulary head.
        let mut samples: [Vec<f64>; 5] = Default::default();
        for pass in 0..4 {
            for index in 0..samples.len() {
                let j = (pass + index) % samples.len();
                eng.reset();
                let before = eng.plane_partitions[1].load(Relaxed);
                let start = std::time::Instant::now();
                match j {
                    0 | 1 => {
                        let _screen = (j == 1).then(|| eng.argmax_head_scope());
                        for i in 0..128 {
                            assert_eq!(eng.step(&pool, tokens[i]), tokens[i + 1]);
                        }
                    }
                    2 | 3 => {
                        let width = if j == 2 { 16 } else { 32 };
                        for start in (0..128).step_by(width) {
                            let g = eng.verify(&pool, &tokens[start..start + width]);
                            assert_eq!(g[..width], tokens[start + 1..start + width + 1]);
                            eng.commit(width);
                        }
                    }
                    _ => assert_eq!(
                        eng.verify_context_copy(&pool, 7, &tokens[1..128], |_| false)
                            .unwrap(),
                        tokens[1..129]
                    ),
                }
                let elapsed = start.elapsed().as_secs_f64();
                if j == 4 {
                    assert_eq!(eng.plane_partitions[0].load(Relaxed), 0);
                    assert_eq!(eng.plane_partitions[1].load(Relaxed), before);
                }
                if pass > 0 {
                    samples[j].push(elapsed);
                }
                assert_eq!(eng.step(&pool, tokens[128]), tokens[129]);
                assert!(same_bits(eng.logits(), &last));
            }
        }
        for (name, mut times) in ["serial", "serial screen", "16-row", "32-row", "128-window"]
            .into_iter()
            .zip(samples)
        {
            times.sort_by(f64::total_cmp);
            println!(
                "{name} {} threads {:.3} ms {:.3} tok/s",
                cpus.len(),
                times[1] * 1000.,
                128. / times[1]
            );
        }
        let counts = eng.plane_partitions.each_ref().map(|n| n.load(Relaxed));
        println!("plane partitions {counts:?}");
        assert!(counts[1] > 0);
        assert_eq!(counts[0], 0);
    }

    #[test]
    fn v0513_1e_verify_32_lanes_linear_copy_bit_exact_parity() {
        let dir = std::env::temp_dir().join(format!("oxe-v0513-1e-burst32-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("mcpm5_6l_burst32.gguf");
        write_minicpm5_6layer_model(&path);

        let prefix = [3u32, 17, 29, 41, 55, 7, 13, 21];
        let lin32: [u32; MAX_LANES] = std::array::from_fn(|i| ((i * 5 + 4) % 64) as u32);
        let surv32: [f32; MAX_LANES] = std::array::from_fn(|i| 0.985f32.powi(i as i32));
        let follow_tok = 19u32;

        for &(kv_type, attn_fused) in &[
            (None, false),
            (None, true),
            (Some(KvType::KV8), false),
            (Some(KvType::KV8), true),
        ] {
            for nth in [1usize, 4] {
                let (plan, ws, pool) = load_test_parts(&path, nth);
                let make_eng = || {
                    let mut e = Engine::with_options(
                        &plan,
                        &ws,
                        cfg512(),
                        EngineOptions {
                            verify_lanes: MAX_LANES,
                            mtp: None,
                            kv_type,
                        },
                    )
                    .unwrap();
                    e.set_attn_fused(attn_fused);
                    e
                };

                if nth == 1 && attn_fused {
                    let serial = make_eng();
                    let mut trajectory = vec![7];
                    for i in 0..129 {
                        trajectory.push(serial.step(&pool, trajectory[i]));
                    }
                    for keep in [32, 33, 103, 128] {
                        let engine = make_eng();
                        let mut draft = trajectory[1..128].to_vec();
                        if keep < 128 {
                            draft[keep - 1] ^= 1;
                        }
                        let got = engine
                            .verify_context_copy(&pool, 7, &draft, |_| false)
                            .unwrap();
                        assert_eq!(got, trajectory[1..=keep]);
                        assert_eq!(engine.pos(), keep);
                        assert_eq!(engine.step(&pool, trajectory[keep]), trajectory[keep + 1]);
                    }
                }
                // Ground-truth sequential T=1 step() over prefix + 32 linear tokens + follow_tok.
                let ref_eng = make_eng();
                for &t in &prefix {
                    ref_eng.step(&pool, t);
                }
                let mut ref_am = [0u32; MAX_LANES];
                let mut ref_logits = Vec::with_capacity(MAX_LANES);
                for (i, &t) in lin32.iter().enumerate() {
                    ref_am[i] = ref_eng.step(&pool, t);
                    ref_logits.push(ref_eng.logits().to_vec());
                }
                let ref_follow = ref_eng.step(&pool, follow_tok);
                let ref_follow_logits = ref_eng.logits().to_vec();

                // 32-lane LinearCopy verify_with_survivals + commit(32) + follow-up step().
                let eng = make_eng();
                for &t in &prefix {
                    eng.step(&pool, t);
                }
                let (got_am, active) = eng.verify_with_survivals(&pool, &lin32, None, &surv32);
                assert_eq!(active, MAX_LANES);
                assert_eq!(eng.last_verify_drop_layer(), plan.desc.n_layer);
                for ln in 0..MAX_LANES {
                    assert_eq!(
                        got_am[ln], ref_am[ln],
                        "32-lane argmax mismatch kv={kv_type:?} fused={attn_fused} nth={nth} ln={ln}"
                    );
                    assert!(
                        same_bits(eng.logits_lane(ln), &ref_logits[ln]),
                        "32-lane logits not bit-exact kv={kv_type:?} fused={attn_fused} nth={nth} ln={ln}"
                    );
                }
                eng.commit(MAX_LANES);
                let got_follow = eng.step(&pool, follow_tok);
                assert_eq!(
                    got_follow, ref_follow,
                    "post-commit(32) follow argmax mismatch kv={kv_type:?} fused={attn_fused} nth={nth}"
                );
                assert!(
                    same_bits(eng.logits(), &ref_follow_logits),
                    "post-commit(32) follow logits not bit-exact kv={kv_type:?} fused={attn_fused} nth={nth}"
                );
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn multi_slot_shallow_draft_grows_on_larger_verify_team() {
        let dir = std::env::temp_dir().join(format!("oxe-shallow-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("nanbeige.gguf");
        write_nanbeige_mini_model(&path, false);
        let (plan, ws, decode) = load_test_parts(&path, 2);
        let verify = Pool::new(&[0, 1, 2], Duration::ZERO).unwrap();
        for verify_lanes in [2, 3] {
            let options = || EngineOptions {
                verify_lanes,
                mtp: None,
                kv_type: Some(KvType::KV8),
            };
            let reference = Engine::with_options(&plan, &ws, cfg512(), options()).unwrap();
            let mut packed =
                Engine::with_batch_rows(&plan, &ws, cfg512(), options(), 3, MAX_BATCH_ROWS)
                    .unwrap();
            assert_eq!(packed.lanes(), verify_lanes);
            assert_eq!(packed.verify_nthreads(), 3);
            let mut slot = packed.alloc_slot_kv().unwrap();
            let mut seqs = [
                MultiSlotSeq {
                    slot: None,
                    tokens: &[3, 5],
                },
                MultiSlotSeq {
                    slot: Some(&mut slot),
                    tokens: &[7, 11],
                },
            ];
            let team = packed.select_verify_team_for(&decode, Some(&verify), 4);
            assert_eq!(team.nthreads(), 3);
            let out = packed.verify_multi_slot(team, &mut seqs);
            assert_eq!(packed.lanes(), 4);
            assert_eq!(packed.verify_lanes(), verify_lanes);
            for (i, seq) in seqs.iter().enumerate() {
                reference.reset();
                for (j, &token) in seq.tokens.iter().enumerate() {
                    let row = 2 * i + j;
                    assert_eq!(reference.step(&decode, token), out.argmax[row]);
                    assert_eq!(reference.logits().len(), packed.logits_lane(row).len());
                    assert!(reference
                        .logits()
                        .iter()
                        .zip(packed.logits_lane(row))
                        .all(|(a, b)| a.to_bits() == b.to_bits()));
                }
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn v0515_t4_verify_team_unclamp_bit_exact_moe_and_nanbeige() {
        let dir = std::env::temp_dir().join(format!("oxe-v0515-t4-vteam-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let avail = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let mk_pool = |nt: usize| {
            let cpus: Vec<usize> = (0..nt).map(|i| i % avail).collect();
            Pool::new(&cpus, Duration::from_micros(50)).unwrap()
        };

        // 1. Verify `Engine::select_verify_team` threshold (`T < 4` -> decode, `T >= 4` -> verify).
        let dec4 = mk_pool(4);
        let ver6 = mk_pool(6);
        let ver8 = mk_pool(8);
        for t in 1..4 {
            assert_eq!(
                Engine::select_verify_team(&dec4, Some(&ver8), t).nthreads(),
                4
            );
        }
        for t in [4usize, 6, 8, 16, 32] {
            assert_eq!(
                Engine::select_verify_team(&dec4, Some(&ver8), t).nthreads(),
                8
            );
            assert_eq!(Engine::select_verify_team(&dec4, None, t).nthreads(), 4);
        }

        // 2. MiniCPM5 MoE (separate attn_gate, n_head=8):
        //    `dec4` (`8 % 4 == 0`, NO row-split) vs `ver6` (`8 % 6 != 0`, WITH AttnQkvRowSplit!)
        //    AND `ver8` (8 threads) — exercises the exact Yoga 8c->12c row-split transition AND
        //    wide Q4_K 1..=16 SMMLA + Burst-24 L2-chunked 16-lane groups + unchunked multi-lane head!
        let moe_path = dir.join("mcpm5_6l_vteam.gguf");
        write_minicpm5_6layer_model(&moe_path);
        let (plan_moe, ws_moe, _) = load_test_parts(&moe_path, 4);
        let prefix = [3u32, 11, 19, 27, 35, 43];
        let chain16: [u32; 16] = std::array::from_fn(|i| ((i * 3 + 5) % 64) as u32);
        let burst24: [u32; 24] = std::array::from_fn(|i| ((i * 5 + 2) % 64) as u32);
        let tree_toks = [7u32, 12, 18, 25, 31, 40, 48, 55, 61, 9, 15, 22];
        let tree_pars = [-1i32, 0, 1, 2, 0, 4, 5, 1, 7, 2, 9, 5];
        let follow = 29u32;

        // Ground-truth sequential 1-token `step()` on 4-thread decode pool.
        let ref_moe = Engine::with_options(
            &plan_moe,
            &ws_moe,
            cfg512(),
            EngineOptions {
                verify_lanes: MAX_LANES,
                mtp: None,
                kv_type: Some(KvType::KV8),
            },
        )
        .unwrap();
        for &t in &prefix {
            ref_moe.step(&dec4, t);
        }
        let mut ref16_am = [0u32; 16];
        let mut ref16_lg = Vec::with_capacity(16);
        for (i, &t) in chain16.iter().enumerate() {
            ref16_am[i] = ref_moe.step(&dec4, t);
            ref16_lg.push(ref_moe.logits().to_vec());
        }
        let ref_follow = ref_moe.step(&dec4, follow);
        let ref_follow_lg = ref_moe.logits().to_vec();

        // Test unclamped verify on BOTH 6-thread (row-split transition!) and 8-thread verify pools.
        for ver_pool in [&ver6, &ver8] {
            let vnt = ver_pool.nthreads();
            let eng = Engine::with_options_and_verify_threads(
                &plan_moe,
                &ws_moe,
                cfg512(),
                EngineOptions {
                    verify_lanes: MAX_LANES,
                    mtp: None,
                    kv_type: Some(KvType::KV8),
                },
                vnt,
            )
            .unwrap();
            assert_eq!(eng.verify_nthreads(), vnt);
            // MoE threshold (`T < 12` -> decode_pool, `T >= 12` -> verify_pool):
            for t in [1usize, 4, 8, 11] {
                assert_eq!(
                    eng.select_verify_team_for(&dec4, Some(ver_pool), t)
                        .nthreads(),
                    4
                );
            }
            for t in [12usize, 16, 24, 32] {
                assert_eq!(
                    eng.select_verify_team_for(&dec4, Some(ver_pool), t)
                        .nthreads(),
                    vnt
                );
            }
            for &t in &prefix {
                eng.step(&dec4, t);
            }
            // T=16 wide verify on `ver_pool` must be 0-ULP bit-exact with 4c sequential `step()`!
            let got16 = eng.verify(ver_pool, &chain16);
            for ln in 0..16 {
                assert_eq!(got16[ln], ref16_am[ln], "MoE vnt={vnt} T=16 ln={ln} argmax");
                assert!(
                    same_bits(eng.logits_lane(ln), &ref16_lg[ln]),
                    "MoE vnt={vnt} T=16 ln={ln} logits not bit-exact"
                );
            }
            eng.commit(16);
            // Follow-up T=1 `step()` back on `dec4` must stay 0-ULP bit-exact (no stale argmax!).
            let got_f = eng.step(&dec4, follow);
            assert_eq!(got_f, ref_follow, "MoE vnt={vnt} post-verify T=1 argmax");
            assert!(
                same_bits(eng.logits(), &ref_follow_lg),
                "MoE vnt={vnt} post-verify T=1 logits not bit-exact"
            );

            // Also check Burst-24 (`T = 24 > 16`) & branching tree (`T = 12`) on `ver_pool` vs `dec4`.
            let eng_b_ref = Engine::with_options(
                &plan_moe,
                &ws_moe,
                cfg512(),
                EngineOptions {
                    verify_lanes: MAX_LANES,
                    mtp: None,
                    kv_type: Some(KvType::KV8),
                },
            )
            .unwrap();
            let eng_b_ver = Engine::with_options_and_verify_threads(
                &plan_moe,
                &ws_moe,
                cfg512(),
                EngineOptions {
                    verify_lanes: MAX_LANES,
                    mtp: None,
                    kv_type: Some(KvType::KV8),
                },
                vnt,
            )
            .unwrap();
            let r24 = eng_b_ref.verify(&dec4, &burst24);
            let g24 = eng_b_ver.verify(ver_pool, &burst24);
            for ln in 0..24 {
                assert_eq!(g24[ln], r24[ln], "MoE vnt={vnt} Burst-24 ln={ln} argmax");
                assert!(
                    same_bits(eng_b_ver.logits_lane(ln), eng_b_ref.logits_lane(ln)),
                    "MoE vnt={vnt} Burst-24 ln={ln} logits"
                );
            }
            eng_b_ref.commit(4);
            eng_b_ver.commit(4);
            let rt = eng_b_ref.verify_tree(&dec4, &tree_toks, &tree_pars);
            let gt = eng_b_ver.verify_tree(ver_pool, &tree_toks, &tree_pars);
            for ln in 0..tree_toks.len() {
                assert_eq!(gt[ln], rt[ln], "MoE vnt={vnt} tree ln={ln} argmax");
                assert!(
                    same_bits(eng_b_ver.logits_lane(ln), eng_b_ref.logits_lane(ln)),
                    "MoE vnt={vnt} tree ln={ln} logits"
                );
            }
        }

        // 3. Nanbeige 2-loop dense model (`verify`, `verify_loop1_cached`, `verify_loop2_only`)
        //    unclamped from 4c decode -> 8c verify with 0-ULP bit-exact parity!
        let nb_path = dir.join("nanbeige_2loop_vteam.gguf");
        write_nanbeige_mini_model(&nb_path, false);
        let (plan_nb, ws_nb, _) = load_test_parts(&nb_path, 4);
        let nb_ref = Engine::with_options(
            &plan_nb,
            &ws_nb,
            cfg512(),
            EngineOptions {
                verify_lanes: MAX_LANES,
                mtp: None,
                kv_type: Some(KvType::KV8),
            },
        )
        .unwrap();
        let nb_ver = Engine::with_options_and_verify_threads(
            &plan_nb,
            &ws_nb,
            cfg512(),
            EngineOptions {
                verify_lanes: MAX_LANES,
                mtp: None,
                kv_type: Some(KvType::KV8),
            },
            8,
        )
        .unwrap();
        for &t in &prefix {
            nb_ref.step(&dec4, t);
            nb_ver.step(&dec4, t);
        }
        let nb_r16 = nb_ref.verify(&dec4, &chain16);
        let nb_g16 = nb_ver.verify(&ver8, &chain16);
        for ln in 0..16 {
            assert_eq!(nb_g16[ln], nb_r16[ln], "Nanbeige 8c T=16 ln={ln} argmax");
            assert!(
                same_bits(nb_ver.logits_lane(ln), nb_ref.logits_lane(ln)),
                "Nanbeige 8c T=16 ln={ln} logits not bit-exact"
            );
        }
        // Loop-1 cached + Loop-2 only on 8c verify pool must also be bit-exact vs 4c!
        let mut xl1_ref = Vec::new();
        let mut xl1_ver = Vec::new();
        let l1_r = nb_ref.verify_loop1_cached(&dec4, &chain16[..10], None, &mut xl1_ref);
        let l1_v = nb_ver.verify_loop1_cached(&ver8, &chain16[..10], None, &mut xl1_ver);
        assert_eq!(xl1_ver.len(), xl1_ref.len());
        assert!(same_bits(&xl1_ver, &xl1_ref), "Nanbeige Loop-1 x2 mismatch");
        for ln in 0..10 {
            assert_eq!(l1_v[ln].0, l1_r[ln].0);
            assert_eq!(l1_v[ln].1.to_bits(), l1_r[ln].1.to_bits());
        }
        let l2_r = nb_ref.verify_loop2_only(&dec4, &chain16[..10], &xl1_ref, None, lanes_mask(10));
        let l2_v = nb_ver.verify_loop2_only(&ver8, &chain16[..10], &xl1_ver, None, lanes_mask(10));
        for ln in 0..10 {
            assert_eq!(l2_v[ln], l2_r[ln], "Nanbeige Loop-2 8c ln={ln} argmax");
            assert!(
                same_bits(nb_ver.logits_lane(ln), nb_ref.logits_lane(ln)),
                "Nanbeige Loop-2 8c ln={ln} logits"
            );
        }

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn v0517_two_wave_head_tightened_wave_a_selection_and_bit_exact() {
        // 1. Unit-check `Engine::choose_two_wave_head_split` across low-survival prose,
        //    very-low-survival floor, medium-survival, wide copy-edit decay, high-survival
        //    copy-edit, and branching trees.
        let low_prose12 = [
            1.0f32, 0.72, 0.44, 0.22, 0.12, 0.06, 0.03, 0.02, 0.01, 0.01, 0.01, 0.01,
        ];
        assert_eq!(
            Engine::choose_two_wave_head_split(12, &low_prose12, None),
            Some(3),
            "low-survival prose T=12 should tighten Wave A to first_low_prob_lane=3"
        );

        let very_low8 = [1.0f32, 0.20, 0.10, 0.05, 0.02, 0.01, 0.01, 0.01];
        assert_eq!(
            Engine::choose_two_wave_head_split(8, &very_low8, None),
            Some(2),
            "very-low-survival should respect floor wave_a >= 2"
        );

        let med12 = [
            1.0f32, 0.88, 0.78, 0.68, 0.58, 0.48, 0.24, 0.18, 0.12, 0.08, 0.05, 0.03,
        ];
        assert_eq!(
            Engine::choose_two_wave_head_split(12, &med12, None),
            Some(6),
            "medium-survival T=12 should tighten Wave A to min(6, 6) = 6"
        );

        let wide_decay12 = [
            1.0f32, 0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.35, 0.28, 0.27, 0.26, 0.26,
        ];
        assert_eq!(
            Engine::choose_two_wave_head_split(12, &wide_decay12, None),
            Some(kernels_sys::VL_MAX_LANES),
            "copy-edit staying >0.25 through lane 6 and decaying at lane 8 should keep wide wave_a=8"
        );

        let high_copy12 = [
            1.0f32, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76, 0.72, 0.68, 0.64, 0.60, 0.56,
        ];
        assert_eq!(
            Engine::choose_two_wave_head_split(12, &high_copy12, None),
            None,
            "high-survival copy edit must stay single-wave (None)"
        );

        // Branching tree: sibling 2 has surv=0.20 but lane 3 (child of 1) has surv=0.60 ->
        // entry_prob(2) = 0.80 > 0.25, so must NOT split prematurely at 2!
        let tree_pars = [-1i32, 0, 0, 1, 1, 2, 2, 3, 3, 5, 8, 9];
        let tree_surv = [
            1.0f32, 0.8, 0.2, 0.6, 0.1, 0.15, 0.05, 0.3, 0.1, 0.1, 0.05, 0.05,
        ];
        assert_eq!(
            Engine::choose_two_wave_head_split(12, &tree_surv, Some(&tree_pars)),
            Some(kernels_sys::VL_MAX_LANES),
            "branching tree with high-prob main branch past sibling must not split prematurely"
        );

        // 2. End-to-end 0-ULP bit-exact verification on synthetic model (`nth = 1, 4`):
        //    tightened Wave A = 3 on T=10 (skip on miss, full Wave B on hit, single-wave on high copy).
        let dir =
            std::env::temp_dir().join(format!("oxe-v0517-2wave-head-tight-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("nanbeige_2wave_tight.gguf");
        write_nanbeige_mini_model(&path, false);

        let prefix = [3u32, 17, 29, 41];
        let surv_tight10 = [1.0f32, 0.75, 0.45, 0.20, 0.10, 0.05, 0.03, 0.02, 0.01, 0.01];
        let surv_copy10 = [1.0f32, 0.95, 0.91, 0.87, 0.83, 0.79, 0.75, 0.71, 0.67, 0.63];

        for nth in [1usize, 4] {
            let (plan, ws, pool) = load_test_parts(&path, nth);
            let make_eng = || {
                Engine::with_options(
                    &plan,
                    &ws,
                    cfg512(),
                    EngineOptions {
                        verify_lanes: MAX_LANES,
                        mtp: None,
                        kv_type: None,
                    },
                )
                .unwrap()
            };

            let ref_eng = make_eng();
            for &t in &prefix {
                ref_eng.step(&pool, t);
            }
            let mut chain_hit = [0u32; 10];
            chain_hit[0] = 7;
            let mut cur = 7u32;
            for slot in chain_hit.iter_mut().skip(1) {
                cur = ref_eng.step(&pool, cur);
                *slot = cur;
            }
            let mut chain_miss = chain_hit;
            chain_miss[1] = (chain_hit[1] + 1) % 64;

            // Case A: Low-survival miss -> tightened Wave A skips Wave B at active=3!
            let eng_skip = make_eng();
            let eng_ref = make_eng();
            for &t in &prefix {
                eng_skip.step(&pool, t);
                eng_ref.step(&pool, t);
            }
            let (am_skip, act_skip) =
                eng_skip.verify_with_survivals(&pool, &chain_miss, None, &surv_tight10);
            let ref_miss = eng_ref.verify(&pool, &chain_miss);
            assert_eq!(act_skip, 3, "tightened Two-Wave Head must stop at wave_a=3");
            for &dropped in &am_skip[act_skip..MAX_LANES] {
                assert_eq!(dropped, u32::MAX);
            }
            for ln in 0..act_skip {
                assert_eq!(am_skip[ln], ref_miss[ln]);
                assert!(
                    same_bits(eng_skip.logits_lane(ln), eng_ref.logits_lane(ln)),
                    "tight skip logits mismatch ln={ln} nth={nth}"
                );
            }

            // Case B: Low-survival hit -> Wave A accepts into lane 3 -> Wave B runs (active=10), 0-ULP!
            let eng_hit = make_eng();
            let eng_ref2 = make_eng();
            for &t in &prefix {
                eng_hit.step(&pool, t);
                eng_ref2.step(&pool, t);
            }
            let (am_hit, act_hit) =
                eng_hit.verify_with_survivals(&pool, &chain_hit, None, &surv_tight10);
            let ref_hit = eng_ref2.verify(&pool, &chain_hit);
            assert_eq!(act_hit, 10, "Wave B must run when Wave A accepts all lanes");
            for ln in 0..10 {
                assert_eq!(am_hit[ln], ref_hit[ln]);
                assert!(
                    same_bits(eng_hit.logits_lane(ln), eng_ref2.logits_lane(ln)),
                    "tight hit logits mismatch ln={ln} nth={nth}"
                );
            }

            // Case C: High-survival copy edit miss -> stays single-wave (active=10), 0-ULP!
            let eng_copy = make_eng();
            for &t in &prefix {
                eng_copy.step(&pool, t);
            }
            let (am_copy, act_copy) =
                eng_copy.verify_with_survivals(&pool, &chain_miss, None, &surv_copy10);
            assert_eq!(
                act_copy, 10,
                "high-survival copy edit must stay single-wave"
            );
            for ln in 0..10 {
                assert_eq!(am_copy[ln], ref_miss[ln]);
                assert!(same_bits(eng_copy.logits_lane(ln), eng_ref.logits_lane(ln)));
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    #[expect(clippy::needless_range_loop)]
    fn v0517_split_loop_strict_wave_a_wave_b_kv_and_0ulp_parity() {
        let dir =
            std::env::temp_dir().join(format!("oxe-v0517-split-loop-eng-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("nanbeige_split_loop.gguf");
        write_nanbeige_mini_model(&path, false);

        let prefix = [3u32, 17, 29, 41, 53];
        // Tap both Loop-1 layer 0 (< n_blocks=2) and Loop-2 layer 2 (>= n_blocks=2)!
        let taps = [0usize, 2usize];

        for kv_type in [None, Some(KvType::KV8)] {
            for nth in [1usize, 4] {
                let (plan, ws, pool) = load_test_parts(&path, nth);
                assert_eq!(plan.desc.num_loops, 2);
                assert_eq!(plan.desc.n_blocks, 2);
                let ne = plan.desc.n_embd;
                let make_eng = || {
                    let mut e = Engine::with_options(
                        &plan,
                        &ws,
                        cfg512(),
                        EngineOptions {
                            verify_lanes: MAX_LANES,
                            mtp: None,
                            kv_type,
                        },
                    )
                    .unwrap();
                    e.set_hidden_tap(&taps);
                    e
                };

                // Compute ground-truth greedy continuation of 8 tokens from root=7.
                let ref_seq = make_eng();
                for &t in &prefix {
                    ref_seq.step(&pool, t);
                }
                let mut gt = [0u32; 8];
                let mut gt_logits: Vec<Vec<f32>> = Vec::with_capacity(8);
                gt[0] = 7;
                for i in 0..8 {
                    let g = ref_seq.step(&pool, gt[i]);
                    gt_logits.push(ref_seq.logits().to_vec());
                    if i + 1 < 8 {
                        gt[i + 1] = g;
                    }
                }
                let follow_tok = 19u32;

                // ---- Case 1: Linear chain (n=8, m=4), Wave A early exit at lane 1 ----
                let mut lin_miss = gt;
                lin_miss[2] = (gt[2] + 1) % 64; // diverges after accepting lane 1 (commit_m = 2)
                let eng1 = make_eng();
                let eng1_ref = make_eng();
                for &t in &prefix {
                    eng1.step(&pool, t);
                    eng1_ref.step(&pool, t);
                }
                let _ref1 = eng1_ref.verify(&pool, &lin_miss);
                let mut xl1 = Vec::new();
                eng1.verify_loop1_no_head(&pool, &lin_miss, None, &mut xl1);
                let g_a = eng1.verify_loop2_wave(
                    &pool,
                    &lin_miss[..4],
                    &xl1[..4 * ne],
                    None,
                    lanes_mask(4),
                    None,
                    0,
                    Some(8),
                );
                assert_eq!(g_a[0], lin_miss[1]);
                assert_ne!(g_a[1], lin_miss[2]);
                for ln in 0..2 {
                    assert!(
                        same_bits(eng1.logits_lane(ln), eng1_ref.logits_lane(ln)),
                        "Case 1 Wave-A early-exit logits mismatch ln={ln}"
                    );
                    assert!(
                        same_bits(eng1.tapped_lane(ln), eng1_ref.tapped_lane(ln)),
                        "Case 1 Wave-A early-exit tap mismatch ln={ln}"
                    );
                }
                eng1.commit(2);
                eng1_ref.commit(2);
                assert_eq!(eng1.pos(), prefix.len() + 2);
                // Follow-up step proves Loop-1 V slots `2..8` were cleanly zeroed!
                assert_eq!(
                    eng1.step(&pool, follow_tok),
                    eng1_ref.step(&pool, follow_tok)
                );
                assert!(
                    same_bits(eng1.logits(), eng1_ref.logits()),
                    "Case 1 follow-up logits mismatch after Wave-A early-exit"
                );

                // ---- Case 2: Linear chain (n=8, m=4), Wave A accepts all -> Wave B + rewind ----
                let eng2 = make_eng();
                let eng2_ref = make_eng();
                for &t in &prefix {
                    eng2.step(&pool, t);
                    eng2_ref.step(&pool, t);
                }
                let pos0 = eng2.pos();
                let ref2 = eng2_ref.verify(&pool, &gt);
                eng2.verify_loop1_no_head(&pool, &gt, None, &mut xl1);
                let g_a2 = eng2.verify_loop2_wave(
                    &pool,
                    &gt[..4],
                    &xl1[..4 * ne],
                    None,
                    lanes_mask(4),
                    None,
                    0,
                    Some(8),
                );
                for ln in 0..4 {
                    assert_eq!(g_a2[ln], ref2[ln]);
                }
                let pos_b0 = eng2.prepare_loop2_wave_b(8, 4, &[0, 1, 2, 3], &[4, 5, 6, 7]);
                assert_eq!(pos_b0, pos0 + 4);
                let g_b2 = eng2.verify_loop2_wave(
                    &pool,
                    &gt[4..8],
                    &xl1[4 * ne..8 * ne],
                    None,
                    lanes_mask(4),
                    Some(pos_b0),
                    4,
                    None,
                );
                for i in 0..4 {
                    assert_eq!(g_b2[i], ref2[4 + i]);
                }
                for ln in 0..8 {
                    assert!(
                        same_bits(eng2.logits_lane(ln), eng2_ref.logits_lane(ln)),
                        "Case 2 linear Wave A+B logits mismatch ln={ln}"
                    );
                    assert!(
                        same_bits(eng2.logits_lane(ln), &gt_logits[ln]),
                        "Case 2 linear Wave A+B vs seq step mismatch ln={ln}"
                    );
                    assert!(
                        same_bits(eng2.tapped_lane(ln), eng2_ref.tapped_lane(ln)),
                        "Case 2 linear Wave A+B tap mismatch ln={ln}"
                    );
                }
                eng2.commit(4); // commits Wave B's 4 lanes at pos_b0 = pos0 + 4 -> pos = pos0 + 8
                eng2.finalize_split_loop_pend(pos0, 8, 8);
                eng2_ref.commit(8);
                assert_eq!(eng2.pos(), pos0 + 8);
                // Rewind across Wave A / Wave B boundary (`8 -> 2`) must match single-wave rewind!
                eng2.commit(2);
                eng2_ref.commit(2);
                assert_eq!(eng2.pos(), pos0 + 2);
                assert_eq!(
                    eng2.step(&pool, follow_tok),
                    eng2_ref.step(&pool, follow_tok)
                );
                assert!(
                    same_bits(eng2.logits(), eng2_ref.logits()),
                    "Case 2 follow-up logits mismatch after cross-wave rewind"
                );

                // ---- Case 3: Branching tree (n=8, m=4), Wave B dead-sibling pruning + rewind ----
                // Path `0 -> 1 -> 3 -> 6 -> 7` accepts across Wave A (`[0, 1, 3]`) into Wave B
                // (`sub = [6, 7]`), pruning dead siblings `2, 4, 5`!
                let tree_pars = [-1i32, 0, 0, 1, 2, 3, 3, 6];
                let tree_toks = [
                    gt[0],
                    gt[1],
                    (gt[1] + 1) % 64,
                    gt[2],
                    42,
                    (gt[3] + 1) % 64,
                    gt[3],
                    gt[4],
                ];
                let eng3 = make_eng();
                let eng3_ref = make_eng();
                for &t in &prefix {
                    eng3.step(&pool, t);
                    eng3_ref.step(&pool, t);
                }
                let ref3 = eng3_ref.verify_tree(&pool, &tree_toks, &tree_pars);
                eng3.verify_loop1_no_head(&pool, &tree_toks, Some(&tree_pars), &mut xl1);
                let g_a3 = eng3.verify_loop2_wave(
                    &pool,
                    &tree_toks[..4],
                    &xl1[..4 * ne],
                    Some(&tree_pars[..4]),
                    lanes_mask(4),
                    None,
                    0,
                    Some(8),
                );
                assert_eq!(g_a3[0], gt[1]);
                assert_eq!(g_a3[1], gt[2]);
                assert_eq!(g_a3[3], gt[3]); // matches child v_root = 6 >= m = 4!
                let path_a = [0usize, 1, 3];
                let sub_orig = [6usize, 7];
                let pos_b3 = eng3.prepare_loop2_wave_b(8, 4, &path_a, &sub_orig);
                assert_eq!(pos_b3, pos0 + 3);
                let mut sub_xl1 = Vec::with_capacity(2 * ne);
                for &orig_ln in &sub_orig {
                    sub_xl1.extend_from_slice(&xl1[orig_ln * ne..(orig_ln + 1) * ne]);
                }
                let sub_toks = [tree_toks[6], tree_toks[7]];
                let g_b3 = eng3.verify_loop2_wave(
                    &pool,
                    &sub_toks,
                    &sub_xl1,
                    None, // surviving subtree [6, 7] is linear!
                    lanes_mask(2),
                    Some(pos_b3),
                    4,
                    None,
                );
                assert_eq!(g_b3[0], ref3[6]);
                assert_eq!(g_b3[1], ref3[7]);
                // Check 0-ULP logits AND taps across Wave A `[0, 1, 3]` and Wave B `[4, 5]` (orig `[6, 7]`)!
                let check_pairs = [(0usize, 0usize), (1, 1), (3, 3), (4, 6), (5, 7)];
                for &(wave_ln, orig_ln) in &check_pairs {
                    assert!(
                        same_bits(eng3.logits_lane(wave_ln), eng3_ref.logits_lane(orig_ln)),
                        "Case 3 tree logits mismatch wave_ln={wave_ln} orig_ln={orig_ln} kv={kv_type:?} nth={nth}"
                    );
                    assert!(
                        same_bits(eng3.tapped_lane(wave_ln), eng3_ref.tapped_lane(orig_ln)),
                        "Case 3 tree tap mismatch wave_ln={wave_ln} orig_ln={orig_ln} kv={kv_type:?} nth={nth}"
                    );
                }
                eng3.commit(2); // commits Wave B's 2 accepted tokens at pos_b3 = pos0 + 3 -> pos0 + 5
                eng3.finalize_split_loop_pend(pos0, 8, 5);
                eng3_ref.commit_tree(&[0, 1, 3, 6, 7]);
                assert_eq!(eng3.pos(), pos0 + 5);
                // Rewind across wave boundary (`5 -> 2`) and confirm 0-ULP follow-up step!
                eng3.commit(2);
                eng3_ref.commit(2);
                assert_eq!(eng3.pos(), pos0 + 2);
                assert_eq!(
                    eng3.step(&pool, follow_tok),
                    eng3_ref.step(&pool, follow_tok)
                );
                assert!(
                    same_bits(eng3.logits(), eng3_ref.logits()),
                    "Case 3 tree follow-up logits mismatch after cross-wave rewind kv={kv_type:?} nth={nth}"
                );
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn multi_slot_fork_four_steps_exact_state_and_logits() {
        let dir = std::env::temp_dir().join(format!("oxe-fork-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let pool = sched::Pool::new(&[0, 1], std::time::Duration::ZERO).unwrap();
        for hybrid in [false, true] {
            let path = dir.join(format!("model-{hybrid}.gguf"));
            if hybrid {
                crate::testkit::mini_model(&path);
            } else {
                crate::testkit::mini_minicpm5_model(&path);
            }
            let g = gguf::Gguf::open(&path).unwrap();
            let d = crate::desc::ModelDesc::from_header(&g.header).unwrap();
            let plan = crate::plan::Plan::build(&g.header, &d, 2, 256).unwrap();
            let ws = crate::weights::WeightStore::load(
                g,
                &plan,
                &crate::weights::LoadOptions {
                    threads: 2,
                    cache_dir: Some(dir.join("cache")),
                    ..Default::default()
                },
            )
            .unwrap();
            for kv in [
                KvType::F16,
                KvType::K8,
                KvType::V8,
                KvType::KV8,
                KvType::K8V4,
            ] {
                let make = || {
                    Engine::with_options(
                        &plan,
                        &ws,
                        EngineConfig {
                            n_ctx: 256,
                            logits: true,
                            trace: false,
                            profile: false,
                        },
                        EngineOptions {
                            verify_lanes: 8,
                            mtp: None,
                            kv_type: Some(kv),
                        },
                    )
                    .unwrap()
                };
                let state = |e: &Engine| {
                    let mut buf = Vec::new();
                    e.write_state(&mut buf).unwrap();
                    buf
                };
                let bits = |xs: &[f32]| xs.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                let mut eng = make();
                eng.cohort = cohort::Mode::On;
                let prompt: Vec<_> = (0..73).map(|i| 2 + i % 57).collect();
                eng.prefill(&pool, &prompt, 64);
                let mut slots = eng.fork_prefill(3).unwrap().0;
                let refs: Vec<_> = (0..4)
                    .map(|_| {
                        let r = make();
                        r.prefill(&pool, &prompt, 64);
                        assert_eq!(bits(r.logits()), bits(eng.logits()));
                        r
                    })
                    .collect();
                for step in 0..=4 {
                    assert!(
                        state(&eng) == state(&refs[0]),
                        "primary step={step} {kv:?} hybrid={hybrid}"
                    );
                    for (s, r) in slots.iter_mut().zip(&refs[1..]) {
                        eng.with_slot_kv(s, |e| {
                            assert!(
                                state(e) == state(r),
                                "fork step={step} {kv:?} hybrid={hybrid}"
                            )
                        });
                    }
                    if step == 4 {
                        break;
                    }
                    let toks = [[3 + step], [12 + step], [21 + step], [40 + step]];
                    let mut seqs: Vec<_> = std::iter::once(None)
                        .chain(slots.iter_mut().map(Some))
                        .zip(&toks)
                        .map(|(slot, t)| MultiSlotSeq { slot, tokens: t })
                        .collect();
                    let out = eng.verify_multi_slot(&pool, &mut seqs);
                    for (i, r) in refs.iter().enumerate() {
                        r.step(&pool, toks[i][0]);
                        assert_eq!(
                            bits(eng.logits_lane(out.lane_starts[i])),
                            bits(r.logits()),
                            "step={step} lane={i} {kv:?} hybrid={hybrid}"
                        );
                    }
                    eng.commit_multi_slot(&mut seqs, &[1; 4]);
                }
                slots[0].release_pages();
                eng.with_slot_kv(&mut slots[0], |e| {
                    e.prefill(&pool, &prompt[..5], 64);
                    let r = make();
                    r.prefill(&pool, &prompt[..5], 64);
                    assert_eq!(bits(e.logits()), bits(r.logits()));
                    assert!(state(e) == state(&r));
                });
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    #[expect(clippy::needless_range_loop)]
    fn multi_slot_b2_and_b4_bit_exact_minicpm5_f16_and_kv8() {
        let dir = std::env::temp_dir().join(format!("oxe-multislot-mc5-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("minicpm5.gguf");
        crate::testkit::mini_minicpm5_model(&path);
        let g = gguf::Gguf::open(&path).unwrap();
        let d = crate::desc::ModelDesc::from_header(&g.header).unwrap();
        let same_bits = |a: &[f32], b: &[f32]| {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
        };

        for kv_type in [KvType::F16, KvType::KV8, KvType::K8V4] {
            for nth in [1usize, 2, 4] {
                let pool =
                    sched::Pool::new(&(0..nth).collect::<Vec<_>>(), std::time::Duration::ZERO)
                        .unwrap();
                let plan = crate::plan::Plan::build(&g.header, &d, nth, 256).unwrap();
                let ws = crate::weights::WeightStore::load(
                    gguf::Gguf::open(&path).unwrap(),
                    &plan,
                    &crate::weights::LoadOptions {
                        threads: nth,
                        cache_dir: Some(dir.join(format!("cache_{kv_type:?}_{nth}"))),
                        ..Default::default()
                    },
                )
                .unwrap();
                let cfg = EngineConfig {
                    n_ctx: 256,
                    logits: true,
                    trace: false,
                    profile: false,
                };
                let make_eng = || {
                    let mut e = Engine::with_options(
                        &plan,
                        &ws,
                        cfg.clone(),
                        EngineOptions {
                            verify_lanes: 16,
                            mtp: None,
                            kv_type: Some(kv_type),
                        },
                    )
                    .unwrap();
                    e.set_hidden_tap(&[0, 1]);
                    e
                };

                if nth == 2 {
                    let mut wide = Engine::with_batch_rows(
                        &plan,
                        &ws,
                        cfg.clone(),
                        EngineOptions {
                            verify_lanes: MAX_LANES,
                            mtp: None,
                            kv_type: Some(kv_type),
                        },
                        nth,
                        MAX_BATCH_ROWS,
                    )
                    .unwrap();
                    wide.set_hidden_tap(&[0, 1]);
                    let base = Engine::with_options(
                        &plan,
                        &ws,
                        cfg.clone(),
                        EngineOptions {
                            verify_lanes: MAX_LANES,
                            mtp: None,
                            kv_type: Some(kv_type),
                        },
                    )
                    .unwrap();
                    assert_eq!(wide.max_batch_rows(), MAX_BATCH_ROWS);
                    assert_eq!(wide.lanes(), MAX_LANES);
                    assert_eq!(wide.arena_bytes(), base.arena_bytes());
                    assert!(wide.packed_growth_bytes() > 0);
                    wide.step(&pool, 1);
                    assert_eq!(wide.lanes(), MAX_LANES);
                    assert_eq!(wide.arena_bytes(), base.arena_bytes());
                    let mut slots: Vec<_> =
                        (0..32).map(|_| wide.alloc_slot_kv().unwrap()).collect();
                    let tokens: Vec<[u32; 4]> = (0..32).map(|i| [i + 1, 8, 32 - i, 12]).collect();
                    let mut seqs: Vec<_> = slots
                        .iter_mut()
                        .zip(&tokens)
                        .map(|(slot, t)| MultiSlotSeq {
                            slot: Some(slot),
                            tokens: t,
                        })
                        .collect();
                    let result = wide.verify_multi_slot(&pool, &mut seqs);
                    assert_eq!(wide.lanes(), MAX_BATCH_ROWS);
                    assert_eq!(wide.packed_growth_bytes(), 0);
                    let reference = make_eng();
                    for (i, t) in tokens.iter().enumerate() {
                        reference.reset();
                        let expected = reference.verify(&pool, t);
                        for j in 0..4 {
                            let row = 4 * i + j;
                            assert_eq!(result.argmax[row], expected[j]);
                            assert!(
                                same_bits(wide.logits_lane(row), reference.logits_lane(j)),
                                "{kv_type:?} row {row}"
                            );
                            assert!(same_bits(wide.tapped_lane(row), reference.tapped_lane(j)));
                        }
                    }
                    wide.commit_multi_slot(&mut seqs, &[2; 32]);
                    assert!(slots.iter().all(|slot| slot.pos() == 2));
                }

                // 4 prompts of mixed lengths + mixed verify widths + partial commits + follow-ups.
                let prompts: [&[u32]; 4] = [
                    &[1, 5, 9],
                    &[2, 11, 17, 23, 29, 31, 37],
                    &[3, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48],
                    &[6, 13, 19, 25, 33, 41, 49, 57, 7, 14, 21],
                ];
                let step_toks: [&[u32]; 4] = [&[10, 20, 30, 40], &[15], &[22, 33, 44], &[55, 18]];
                let keeps = [2usize, 1, 3, 1];
                let follow = [61u32, 52, 43, 34];

                // Compute isolated B=1 reference logits, argmax, and tapped features for each slot.
                let mut ref_g: Vec<Vec<u32>> = Vec::new();
                let mut ref_logits: Vec<Vec<Vec<f32>>> = Vec::new();
                let mut ref_taps: Vec<Vec<Vec<f32>>> = Vec::new();
                let mut ref_follow_g = Vec::new();
                let mut ref_follow_logits = Vec::new();
                for s in 0..4 {
                    let e = make_eng();
                    e.prefill(&pool, prompts[s], 64);
                    let g = e.verify(&pool, step_toks[s]);
                    let mut gs = Vec::new();
                    let mut ls = Vec::new();
                    let mut ts = Vec::new();
                    for ln in 0..step_toks[s].len() {
                        gs.push(g[ln]);
                        ls.push(e.logits_lane(ln).to_vec());
                        ts.push(e.tapped_lane(ln).to_vec());
                    }
                    e.commit(keeps[s]);
                    let fg = e.step(&pool, follow[s]);
                    ref_g.push(gs);
                    ref_logits.push(ls);
                    ref_taps.push(ts);
                    ref_follow_g.push(fg);
                    ref_follow_logits.push(e.logits().to_vec());
                }

                // Packed B=4 execution sharing ONE Engine & ONE thread team.
                let mut eng = make_eng();
                eng.prefill(&pool, prompts[0], 64);
                let mut s1 = eng.alloc_slot_kv().unwrap();
                let mut s2 = eng.alloc_slot_kv().unwrap();
                let mut s3 = eng.alloc_slot_kv().unwrap();
                eng.with_slot_kv(&mut s1, |e| {
                    e.prefill(&pool, prompts[1], 64);
                });
                eng.with_slot_kv(&mut s2, |e| {
                    e.prefill(&pool, prompts[2], 64);
                });
                eng.with_slot_kv(&mut s3, |e| {
                    e.prefill(&pool, prompts[3], 64);
                });

                {
                    let mut seqs = [
                        MultiSlotSeq {
                            slot: None,
                            tokens: step_toks[0],
                        },
                        MultiSlotSeq {
                            slot: Some(&mut s1),
                            tokens: step_toks[1],
                        },
                        MultiSlotSeq {
                            slot: Some(&mut s2),
                            tokens: step_toks[2],
                        },
                        MultiSlotSeq {
                            slot: Some(&mut s3),
                            tokens: step_toks[3],
                        },
                    ];
                    let out = eng.verify_multi_slot(&pool, &mut seqs);
                    for s in 0..4 {
                        let ln0 = out.lane_starts[s];
                        assert_eq!(out.lane_counts[s], step_toks[s].len());
                        for j in 0..step_toks[s].len() {
                            assert_eq!(
                                out.argmax[ln0 + j],
                                ref_g[s][j],
                                "B=4 argmax mismatch s={s} j={j} kv={kv_type:?} nth={nth}"
                            );
                            assert!(
                                same_bits(eng.logits_lane(ln0 + j), &ref_logits[s][j]),
                                "B=4 0-ULP logits mismatch s={s} j={j} kv={kv_type:?} nth={nth}"
                            );
                            assert!(
                                same_bits(eng.tapped_lane(ln0 + j), &ref_taps[s][j]),
                                "B=4 0-ULP tap mismatch s={s} j={j} kv={kv_type:?} nth={nth}"
                            );
                        }
                    }
                    eng.commit_multi_slot(&mut seqs, &keeps);
                }

                // Follow-up packed B=4 step proves rejected V rows were cleanly zeroed per slot!
                let f0 = [follow[0]];
                let f1 = [follow[1]];
                let f2 = [follow[2]];
                let f3 = [follow[3]];
                {
                    let mut seqs = [
                        MultiSlotSeq {
                            slot: None,
                            tokens: &f0,
                        },
                        MultiSlotSeq {
                            slot: Some(&mut s1),
                            tokens: &f1,
                        },
                        MultiSlotSeq {
                            slot: Some(&mut s2),
                            tokens: &f2,
                        },
                        MultiSlotSeq {
                            slot: Some(&mut s3),
                            tokens: &f3,
                        },
                    ];
                    let out = eng.verify_multi_slot(&pool, &mut seqs);
                    for s in 0..4 {
                        let ln = out.lane_starts[s];
                        assert_eq!(
                            out.argmax[ln], ref_follow_g[s],
                            "B=4 follow argmax mismatch s={s} kv={kv_type:?} nth={nth}"
                        );
                        assert!(
                            same_bits(eng.logits_lane(ln), &ref_follow_logits[s]),
                            "B=4 follow 0-ULP logits mismatch s={s} kv={kv_type:?} nth={nth}"
                        );
                    }
                    eng.commit_multi_slot(&mut seqs, &[1, 1, 1, 1]);
                }

                // Slot recycling + zero cross-tenant leakage check on B=2!
                s1.release_pages();
                eng.with_slot_kv(&mut s1, |e| {
                    e.prefill(&pool, prompts[2], 64);
                });
                eng.reset();
                eng.prefill(&pool, prompts[3], 64);
                {
                    let mut seqs = [
                        MultiSlotSeq {
                            slot: None,
                            tokens: step_toks[3],
                        },
                        MultiSlotSeq {
                            slot: Some(&mut s1),
                            tokens: step_toks[2],
                        },
                    ];
                    let out = eng.verify_multi_slot(&pool, &mut seqs);
                    for j in 0..step_toks[3].len() {
                        assert!(
                            same_bits(eng.logits_lane(out.lane_starts[0] + j), &ref_logits[3][j]),
                            "B=2 recycled primary mismatch j={j} kv={kv_type:?} nth={nth}"
                        );
                    }
                    for j in 0..step_toks[2].len() {
                        assert!(
                            same_bits(eng.logits_lane(out.lane_starts[1] + j), &ref_logits[2][j]),
                            "B=2 recycled slot1 mismatch j={j} kv={kv_type:?} nth={nth}"
                        );
                    }
                }
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    #[expect(clippy::needless_range_loop)]
    fn multi_slot_hybrid_deltanet_b2_bit_exact() {
        let dir = std::env::temp_dir().join(format!("oxe-multislot-hyb-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("hybrid.gguf");
        crate::testkit::mini_model(&path);
        let g = gguf::Gguf::open(&path).unwrap();
        let d = crate::desc::ModelDesc::from_header(&g.header).unwrap();
        let nth = 2usize;
        let pool =
            sched::Pool::new(&(0..nth).collect::<Vec<_>>(), std::time::Duration::ZERO).unwrap();
        let plan = crate::plan::Plan::build(&g.header, &d, nth, 256).unwrap();
        let ws = crate::weights::WeightStore::load(
            g,
            &plan,
            &crate::weights::LoadOptions {
                threads: nth,
                cache_dir: Some(dir.join("cache")),
                ..Default::default()
            },
        )
        .unwrap();
        let cfg = EngineConfig {
            n_ctx: 256,
            logits: true,
            trace: false,
            profile: false,
        };
        let make_eng = || {
            Engine::with_options(
                &plan,
                &ws,
                cfg.clone(),
                EngineOptions {
                    verify_lanes: 8,
                    mtp: None,
                    kv_type: Some(KvType::F16),
                },
            )
            .unwrap()
        };
        let same_bits = |a: &[f32], b: &[f32]| {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
        };

        let p0 = [1u32, 3, 5, 7, 9];
        let p1 = [2u32, 4, 6, 8, 10, 12, 14, 16, 18];
        let v0 = [11u32, 22, 33];
        let v1 = [44u32, 55];

        let e0 = make_eng();
        e0.prefill(&pool, &p0, 64);
        e0.verify(&pool, &v0);
        let l0_v: Vec<Vec<f32>> = (0..v0.len()).map(|i| e0.logits_lane(i).to_vec()).collect();
        e0.commit(2);
        e0.step(&pool, 19);
        let l0_f = e0.logits().to_vec();

        let e1 = make_eng();
        e1.prefill(&pool, &p1, 64);
        e1.verify(&pool, &v1);
        let l1_v: Vec<Vec<f32>> = (0..v1.len()).map(|i| e1.logits_lane(i).to_vec()).collect();
        e1.commit(1);
        e1.step(&pool, 29);
        let l1_f = e1.logits().to_vec();

        let mut eng = make_eng();
        eng.prefill(&pool, &p0, 64);
        let mut slot1 = eng.alloc_slot_kv().unwrap();
        eng.with_slot_kv(&mut slot1, |e| {
            e.prefill(&pool, &p1, 64);
        });
        {
            let mut seqs = [
                MultiSlotSeq {
                    slot: None,
                    tokens: &v0,
                },
                MultiSlotSeq {
                    slot: Some(&mut slot1),
                    tokens: &v1,
                },
            ];
            let out = eng.verify_multi_slot(&pool, &mut seqs);
            for i in 0..v0.len() {
                assert!(same_bits(eng.logits_lane(out.lane_starts[0] + i), &l0_v[i]));
            }
            for i in 0..v1.len() {
                assert!(same_bits(eng.logits_lane(out.lane_starts[1] + i), &l1_v[i]));
            }
            eng.commit_multi_slot(&mut seqs, &[2, 1]);
        }
        {
            let f0 = [19u32];
            let f1 = [29u32];
            let mut seqs = [
                MultiSlotSeq {
                    slot: None,
                    tokens: &f0,
                },
                MultiSlotSeq {
                    slot: Some(&mut slot1),
                    tokens: &f1,
                },
            ];
            let out = eng.verify_multi_slot(&pool, &mut seqs);
            assert!(same_bits(eng.logits_lane(out.lane_starts[0]), &l0_f));
            assert!(same_bits(eng.logits_lane(out.lane_starts[1]), &l1_f));
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}

#[test]
fn budget_union_anchor_ties_and_mass_drop() {
    let strict = FastModeV2Config::strict();
    assert_eq!(
        (strict.moe_union_budget, strict.moe_budget_lane_floor),
        (0, 0)
    );
    let mut u = BudgetUnion::default();
    for e in 0..16 {
        u.add(0, e, 0.);
    }
    for e in 16..23 {
        u.add(1, e, 1.);
    }
    u.add(2, 22, 0.);
    u.add(2, 21, 2.);
    u.select(20);
    assert_eq!(u.selected.iter().filter(|&&x| x).count(), 20);
    for e in (0..18).chain([21, 22]) {
        assert!(u.selected[e]);
    }
    let mut ids = std::array::from_fn::<_, 16, _>(|i| i as i32);
    let mut w = [1. / 16.; 16];
    let anchor = w.map(f32::to_bits);
    assert_eq!(u.compact(&mut ids, &mut w, 1., 0), Some(16));
    assert_eq!(w.map(f32::to_bits), anchor);
    let mut ids = std::array::from_fn::<_, 16, _>(|i| 16 + i as i32);
    assert_eq!(u.compact(&mut ids, &mut w, 1., 4), None);
    assert_eq!(
        u.compact(&mut [0, 1, 2, 33], &mut [0.3, 0.3, 0.3, 0.1], 1., 4),
        None
    );
    assert_eq!(
        u.compact(&mut [0, 1, 2, 3, 33], &mut [0.2; 5], 1., 4),
        Some(4)
    );
}

mod adaptive;
#[cfg(any(test, feature = "npu-device"))]
mod cpm5_vdraft;
