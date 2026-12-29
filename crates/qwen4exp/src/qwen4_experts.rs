//! Qwen4-35B-A3B routed expert streamer & bounded LFU cache (R4 + 8x4 SMMLA prefill).
//!
//! All 40 layers of Qwen4-35B-A3B have 256 routed experts (top-8 active, embd = 2048, ff = 512)
//! whose gate, up, and down matrices are IQ2_S, IQ3_XXS, or IQ3_S (all Q8_K activation, all
//! multiples of 256 x 4). This module:
//!   1. Builds (once, verified by JSON manifest) a 4 KiB-aligned R4 sidecar laying out
//!      `gate | up | down` contiguously per expert with all three matrices already R4-transformed.
//!   2. Allocates one anonymous THP arena auto-sized from `/proc/meminfo` `MemAvailable`:
//!      - When RAM allows (~16+ GiB available), all 256 experts/layer fit (100% resident, zero eviction).
//!      - When desktop RAM is tighter, per-layer aging LFU pools stream misses asynchronously via
//!        `io_uring` (`O_DIRECT`, QD64) without polluting or thrashing Linux's file page cache.
//!   3. Serves `GraphCtx::set_expert_fn`:
//!      - Decode & MTP verify (`T <= 16`): `FETCH / UP / GATE / DOWN` using `resident_first` +
//!        R4 NEON `gemv` / `i8mm` `gemm4` (bitwise identical to production `ggml_vec_dot`).
//!      - Batched prefill: double-buffered IO, resident-first on CPU when streaming and fixed
//!        groups for hybrid HMX/CPU. Per-expert work stealing uses 8x4 SMMLA
//!        tiles (`pf_expert_{iq2s,iq3,iq3s}_rows`) for gate, up, AND down.

mod admission;
mod attn;
pub use attn::AttnPrefetchStats;
mod residency;
mod vault;

use crate::cache::{EMPTY, FAILED, PENDING, READY};
use crate::ffi::{self, W};
use crate::io::{self, IoConfig, IoQueue, Req, ReqClass};
use crate::stream::{
    fg_vec_dot, fg_vec_swiglu, FgExpertCall, FG_EXP_BATCH, FG_EXP_BATCH_LAUNCH, FG_EXP_BATCH_WAIT,
    FG_EXP_CAP, FG_EXP_DOWN, FG_EXP_FETCH, FG_EXP_GATE, FG_EXP_UP,
};
use crate::uring::Arena;
use serde_json::json;
use std::cell::UnsafeCell;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::fs::File;
use std::os::fd::{AsRawFd, IntoRawFd, OwnedFd};
use std::os::raw::c_int;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

pub const LAYERS: usize = 40;
pub const EXPERTS: usize = 256;
pub const TOP_K: usize = 8;
pub const N_EMBD: usize = 2048;
pub const FF_EXP: usize = 512;
const MAX_DECODE_TOKENS: usize = 25;
const SIDECAR_VERSION: u64 = 5;
const LFU_AGE: u64 = 1000;
const WAIT_TIMEOUT: Duration = Duration::from_secs(30);

const LUT4_BLOCK_BYTES: usize = 140;

// Schedule-inverted DualPipe prefill expert phases (internal to qwen4exp, matches flash_graph.cpp):
//   8 = PREP_STEAL: Step 0 + b_xq quantize + cooperative CPU tail stealing while qkv_gate/wq runs on DSP
//   9 = HMX_COLLECT: collect & pipeline all HMX MoE waves (frees DSP before launching aout_op)
//  10 = TAIL: finish remaining CPU tail experts (and cold IO waves) overlapped with aout_op on DSP
const FG_EXP_BATCH_PREP_STEAL: c_int = 8;
const FG_EXP_BATCH_HMX_COLLECT: c_int = 9;
const FG_EXP_BATCH_TAIL: c_int = 10;
const FG_EXP_VERIFY_LAUNCH: c_int = 11;
const FG_EXP_VERIFY_WAIT: c_int = 12;

#[cfg(feature = "npu-prefill")]
fn moe_multiwave_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("OXE_MOE_MULTIWAVE").as_deref() != Ok("0"))
}

/// v0.5.19: `:turbo`-only Skip-Token MoE prefill thresholds & protected ranges.
pub const TURBO_SKIP_MIN_PROMPT: usize = 4096;
pub const TURBO_SKIP_MIN_CHUNK: usize = 512;
pub const TURBO_SKIP_SINK_TOKENS: usize = 64;
pub const TURBO_SKIP_TAIL_TOKENS: usize = 256;
pub const TURBO_SKIP_EDGE_FIRST: usize = 4;
pub const TURBO_SKIP_EDGE_LAST: usize = 3;

static TURBO_SKIP_PROMPT_LEN: AtomicUsize = AtomicUsize::new(0);
static TURBO_SKIP_CHUNK_POS0: AtomicUsize = AtomicUsize::new(0);
static TURBO_SKIP_KEEP_PCT: AtomicUsize = AtomicUsize::new(0);
static TURBO_SKIP_GEN: AtomicU64 = AtomicU64::new(0);

/// RAII guard arming `:turbo` Skip-Token MoE prefill for one batched prefill call (`prompt_len`
/// total tokens, starting at `chunk_pos0`, keeping top `keep_pct%` of middle tokens on middle
/// layers `L4..L-3`). Disarms unconditionally on drop (completion, cancel, or panic).
pub struct TurboSkipMoeGuard {
    active: bool,
}

impl TurboSkipMoeGuard {
    pub fn enter(prompt_len: usize, chunk_pos0: usize, keep_pct: usize) -> Self {
        if prompt_len >= TURBO_SKIP_MIN_PROMPT && (1..=99).contains(&keep_pct) {
            TURBO_SKIP_PROMPT_LEN.store(prompt_len, Relaxed);
            TURBO_SKIP_CHUNK_POS0.store(chunk_pos0, Relaxed);
            TURBO_SKIP_GEN.fetch_add(1, AcqRel);
            TURBO_SKIP_KEEP_PCT.store(keep_pct, Release);
            Self { active: true }
        } else {
            Self { active: false }
        }
    }
}

impl Drop for TurboSkipMoeGuard {
    fn drop(&mut self) {
        if self.active {
            TURBO_SKIP_KEEP_PCT.store(0, Release);
            TURBO_SKIP_PROMPT_LEN.store(0, Relaxed);
            TURBO_SKIP_CHUNK_POS0.store(0, Relaxed);
        }
    }
}

#[inline]
unsafe fn token_l2_energy(x: *const f32, n: usize) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0usize;
    while i + 4 <= n {
        let v0 = *x.add(i);
        let v1 = *x.add(i + 1);
        let v2 = *x.add(i + 2);
        let v3 = *x.add(i + 3);
        s0 += v0 * v0;
        s1 += v1 * v1;
        s2 += v2 * v2;
        s3 += v3 * v3;
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < n {
        let v = *x.add(i);
        sum += v * v;
        i += 1;
    }
    if sum.is_finite() {
        sum
    } else {
        f32::INFINITY
    }
}

/// Decide which tokens in `0..nt` skip routed MoE experts (`mask[t] == 1`) vs run full routed MoE
/// (`mask[t] == 0`). Always keeps attention sinks (`global_pos < 64`), tail/query tokens
/// (`global_pos + 256 >= prompt_len`), and the top `keep_pct%` of remaining middle tokens ranked
/// by `scores[t]`. Returns the number of skipped tokens.
pub fn select_turbo_skip_mask(
    nt: usize,
    global_pos0: usize,
    prompt_len: usize,
    keep_pct: usize,
    scores: &[f32],
    mask: &mut Vec<u8>,
    ranked: &mut Vec<(f32, usize)>,
) -> usize {
    mask.clear();
    mask.resize(nt, 0);
    if nt < TURBO_SKIP_MIN_CHUNK
        || prompt_len < TURBO_SKIP_MIN_PROMPT
        || keep_pct == 0
        || keep_pct >= 100
    {
        return 0;
    }
    let tail_start = prompt_len.saturating_sub(TURBO_SKIP_TAIL_TOKENS);
    ranked.clear();
    for t in 0..nt {
        let gpos = global_pos0 + t;
        if gpos < TURBO_SKIP_SINK_TOKENS || gpos >= tail_start {
            continue;
        }
        let sc = scores.get(t).copied().unwrap_or(f32::INFINITY);
        let sc = if sc.is_finite() { sc } else { f32::INFINITY };
        ranked.push((sc, t));
    }
    let n_mid = ranked.len();
    if n_mid == 0 {
        return 0;
    }
    let keep_mid = (n_mid * keep_pct).div_ceil(100).min(n_mid);
    let n_skip = n_mid - keep_mid;
    if n_skip == 0 {
        return 0;
    }
    ranked.select_nth_unstable_by(n_skip, |a, b| {
        a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
    });
    for &(_, t) in &ranked[..n_skip] {
        mask[t] = 1;
    }
    n_skip
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExpertLayout {
    Raw,
    R4(c_int),
    Repack8x8(kernels_sys::QType),
    /// Lossless 4-bit signed-LUT transcoded layout (`block_lut4`, 140 B / 256 weights):
    /// kind 0 = IQ4_XS, 1 = IQ3_S, 2 = IQ3_XXS. Eliminates scalar IQ3 grid gathers completely.
    Lut4(c_int),
}

impl ExpertLayout {
    fn for_weight(w: W) -> Self {
        if cfg!(target_arch = "aarch64") {
            match w {
                W::Iq4Xs => return Self::Lut4(0),
                W::Iq3S => return Self::Lut4(1),
                W::Iq3Xxs => return Self::Lut4(2),
                W::Q3K => return Self::Repack8x8(kernels_sys::QType::Q3K),
                W::Q4K => return Self::Repack8x8(kernels_sys::QType::Q4K),
                W::Q5K => return Self::Repack8x8(kernels_sys::QType::Q5K),
                W::Q6K => return Self::Repack8x8(kernels_sys::QType::Q6K),
                _ => {}
            }
        }
        if let Some(t) = w.r4() {
            return Self::R4(t);
        }
        Self::Raw
    }

    #[inline]
    fn row_bytes(self, w: W, k: usize) -> usize {
        match self {
            Self::Lut4(_) => (k / 256) * LUT4_BLOCK_BYTES,
            _ => w.row_bytes(k),
        }
    }

    #[cfg(feature = "npu-prefill")]
    #[inline]
    fn npu_moe_kind(self) -> Option<u32> {
        match self {
            Self::Lut4(0) => Some(oxn::MOE_KIND_LUT4_IQ4_XS),
            Self::Lut4(1) => Some(oxn::MOE_KIND_LUT4_IQ3_S),
            Self::Lut4(2) => Some(oxn::MOE_KIND_LUT4_IQ3_XXS),
            Self::Repack8x8(kernels_sys::QType::Q4K) => Some(oxn::MOE_KIND_Q4K_8X8),
            Self::Repack8x8(kernels_sys::QType::Q5K) => Some(oxn::MOE_KIND_Q5K_8X8),
            _ => None,
        }
    }

    /// True if this expert matrix layout can be packed on the fly into Wave 12 `OXN_MOE_W_W4A8`.
    #[cfg(feature = "npu-prefill")]
    #[inline]
    fn can_pack_w4a8(self, w: W) -> bool {
        match self {
            Self::Repack8x8(
                kernels_sys::QType::Q4K | kernels_sys::QType::Q5K | kernels_sys::QType::Q6K,
            ) => true,
            Self::Lut4(0..=2) => true,
            Self::Raw => matches!(w, W::Q3K | W::Q4K | W::Q5K | W::Q6K | W::Q8_0 | W::F32),
            _ => false,
        }
    }
}

#[cfg(feature = "npu-prefill")]
const W4A8_GATE_BYTES: usize =
    oxn::moe_matrix_bytes(oxn::MOE_KIND_W4A8, FF_EXP as u32, N_EMBD as u32);
#[cfg(feature = "npu-prefill")]
const W4A8_DOWN_BYTES: usize =
    oxn::moe_matrix_bytes(oxn::MOE_KIND_W4A8, N_EMBD as u32, FF_EXP as u32);
#[cfg(feature = "npu-prefill")]
const W4A8_EXP_BYTES: usize = 2 * W4A8_GATE_BYTES + W4A8_DOWN_BYTES;
#[cfg(feature = "npu-prefill")]
const W4A8_SLOT_BYTES: usize = W4A8_EXP_BYTES.div_ceil(4096) * 4096;
#[cfg(feature = "npu-prefill")]
const GROUPED_GATE: usize =
    oxn::moe_matrix_bytes(oxn::MOE_KIND_W4A8_GROUPED, FF_EXP as u32, N_EMBD as u32);
#[cfg(feature = "npu-prefill")]
const GROUPED_DOWN: usize =
    oxn::moe_matrix_bytes(oxn::MOE_KIND_W4A8_GROUPED, N_EMBD as u32, FF_EXP as u32);
#[cfg(feature = "npu-prefill")]
const GROUPED_BYTES: usize = 2 * GROUPED_GATE + GROUPED_DOWN;
#[cfg(feature = "npu-prefill")]
const MAX_W4A8_PROMOTES_PER_CALL: usize = 4;

/// Dedicated per-layer zero-copy `rpcmem` hot-expert cache for Wave 12 `OXN_MOE_W_W4A8`.
///
/// Kept separate from `LayerPool` so CPU decode, speculative verify, and CPU MoE tail stealing
/// always read untouched native sidecar weights while HMX prefill reads pre-packed `1.52 MiB`
/// `OXN_MOE_W_W4A8` slots directly with zero per-call packing or staging `memcpy`.
#[cfg(feature = "npu-prefill")]
struct W4a8LayerHotCache {
    slots: Vec<HotSlot>,
    /// `slot_idx -> expert_id` (`-1` = empty / packing in flight).
    slot_to_exp: Vec<i32>,
    /// `expert_id -> slot_idx` (`-1` = not resident in W4A8 hot tier).
    exp_to_slot: Vec<i32>,
    /// Cumulative prefill token-pair demand per expert for frequency-guided promotion.
    freq: Vec<u64>,
    /// Last-used pass tick per hot slot (LRU tie-breaker).
    last_used: Vec<u64>,
    tick: u64,
}

#[cfg(feature = "npu-prefill")]
impl W4a8LayerHotCache {
    fn empty() -> Self {
        Self {
            slots: Vec::new(),
            slot_to_exp: Vec::new(),
            exp_to_slot: vec![-1; EXPERTS],
            freq: vec![0; EXPERTS],
            last_used: Vec::new(),
            tick: 0,
        }
    }

    fn from_slice(sl: &crate::npu_prefill::MoeHotSlice) -> Self {
        let mut slots = Vec::with_capacity(sl.slots);
        for i in 0..sl.slots {
            if let Some((slab_slot, slab_off, ptr)) = sl.slot_loc(i) {
                slots.push(HotSlot {
                    slab_slot,
                    slab_off,
                    ptr,
                });
            }
        }
        let n = slots.len();
        Self {
            slots,
            slot_to_exp: vec![-1; n],
            exp_to_slot: vec![-1; EXPERTS],
            freq: vec![0; EXPERTS],
            last_used: vec![0; n],
            tick: 0,
        }
    }

    #[inline]
    fn commit_packed(&mut self, slot_idx: usize, exp: usize) {
        if slot_idx >= self.slots.len() || exp >= EXPERTS {
            return;
        }
        let prev = self.slot_to_exp[slot_idx];
        if prev >= 0 && self.exp_to_slot[prev as usize] == slot_idx as i32 {
            self.exp_to_slot[prev as usize] = -1;
        }
        self.slot_to_exp[slot_idx] = exp as i32;
        self.exp_to_slot[exp] = slot_idx as i32;
        self.last_used[slot_idx] = self.tick;
    }
}

/// Minimum OS `MemAvailable` headroom floor (2.50 GiB) kept strictly intact when carving
/// `W4a8HostBank` BEFORE `cpu_arena` sizing, keeping 32 GiB `MemorySwapMax=0` hosts OOM-immune.
#[cfg(feature = "npu-prefill")]
const W4A8_HOST_BANK_SAFETY_FLOOR_BYTES: u64 = 2560u64 << 20;
/// Default upper cap (2.50 GiB ≈ 1,680 zero-repack slots) on the on-demand `W4a8HostBank` cache
/// when `OXE_W4A8_HOST_BANK_MB` is unset (`min(2.50 GiB, avail_for_experts_after_hot / 4)`).
#[cfg(feature = "npu-prefill")]
const W4A8_HOST_BANK_DEFAULT_MAX_BYTES: u64 = 2560u64 << 20;

/// Compute the byte budget for Qwen4's pre-arena-carved, RAM-headroom-bounded `W4a8HostBank`:
/// - `OXE_W4A8_HOST_BANK_MB=0|off|false|no` or `n_w4a8_layers == 0`: disabled (`0`).
/// - `avail_for_experts_after_hot` is the RAM pool left for `cpu_arena + w4a8_host_bank` AFTER
///   reserving `max(os_floor, 2.50 GiB) + kv_budget_bytes + w4a8_hot_tier_bytes`.
/// - `min_cpu_arena_bytes` is always preserved for `cpu_arena` so `cpu_arena + w4a8_host_bank`
///   never overflows `free_for_experts`.
/// - Unset / empty / unparsable: `min(2.50 GiB, avail_for_experts_after_hot / 4, carvable, max_useful)`.
/// - Positive integer MiB `N`: `min(N MiB, carvable, max_useful)`.
#[cfg(feature = "npu-prefill")]
fn resolve_w4a8_host_bank_budget(
    env_val: Option<&str>,
    avail_for_experts_after_hot: u64,
    min_cpu_arena_bytes: u64,
    n_w4a8_layers: usize,
) -> usize {
    if n_w4a8_layers == 0 {
        return 0;
    }
    let max_useful = n_w4a8_layers
        .saturating_mul(EXPERTS)
        .saturating_mul(W4A8_EXP_BYTES);
    let carvable = avail_for_experts_after_hot
        .saturating_sub(min_cpu_arena_bytes)
        .min(usize::MAX as u64) as usize;
    if carvable < W4A8_EXP_BYTES {
        return 0;
    }
    let quarter = (avail_for_experts_after_hot / 4).min(usize::MAX as u64) as usize;
    let default_cap = (W4A8_HOST_BANK_DEFAULT_MAX_BYTES as usize)
        .min(quarter)
        .min(carvable);
    let requested = match env_val.map(str::trim) {
        None | Some("") => default_cap,
        Some(v) => {
            let low = v.to_ascii_lowercase();
            if matches!(low.as_str(), "0" | "off" | "false" | "no") {
                return 0;
            }
            match low.parse::<u64>() {
                Ok(0) => return 0,
                Ok(mb) => mb.saturating_mul(1u64 << 20).min(usize::MAX as u64) as usize,
                Err(_) => default_cap,
            }
        }
    };
    requested.min(carvable).min(max_useful)
}

// Keep at least one quarter of each layer hot. Below this floor most
// routed weights require conversion during prefill on broad expert unions.
#[cfg(feature = "npu-prefill")]
const W4A8_FLOOR: usize = EXPERTS / 4;

#[cfg(feature = "npu-prefill")]
fn enough_hot_slots(slots: usize) -> bool {
    slots >= W4A8_FLOOR
}

#[cfg(feature = "npu-prefill")]
fn admit_w4a8_layers(
    npu: &crate::npu_prefill::Qwen4NpuPrefill,
    slices: &[crate::npu_prefill::MoeHotSlice],
    stride: usize,
) -> [bool; LAYERS] {
    let layers = std::array::from_fn(|l| {
        slices
            .get(l)
            .is_some_and(|s| s.slot_bytes == stride && enough_hot_slots(s.slots))
    });
    if !layers.contains(&true) {
        npu.disable_moe_w4a8();
    }
    layers
}

#[cfg(all(feature = "npu-prefill", test))]
#[test]
fn w4a8_admission_floor() {
    assert!(!enough_hot_slots(0));
    assert!(!enough_hot_slots(63));
    assert!(enough_hot_slots(64));
    assert!(enough_hot_slots(EXPERTS));
}

/// Pre-arena budget split for `W4a8HostBank` and `cpu_arena` (`(bank_budget, quota, cache_bytes)`).
///
/// - When `any_layer_w4a8` is `false` (`OXN_W4A8_MOE=off`, default `:strict`): reserves `0 B` for
///   `W4a8HostBank` and gives `cpu_arena` the full `free_for_experts`.
/// - Duplicate W4A8 copies may use only the surplus above native CPU residency.
#[cfg(feature = "npu-prefill")]
#[allow(clippy::too_many_arguments)]
fn plan_w4a8_pre_arena_budgets(
    env_val: Option<&str>,
    any_layer_w4a8: bool,
    n_w4a8_layers: usize,
    free_for_experts: u64,
    os_floor: u64,
    w4a8_alloc_bytes: u64,
    total_sidecar_bytes: u64,
    sum_slot: usize,
) -> (usize, usize, usize) {
    let min_cpu_arena = total_sidecar_bytes;
    if !any_layer_w4a8 || n_w4a8_layers == 0 {
        let budget = free_for_experts.min(total_sidecar_bytes);
        let quota = ((budget as usize) / sum_slot).clamp(32, EXPERTS);
        return (0, quota, quota * sum_slot);
    }
    let extra_floor = W4A8_HOST_BANK_SAFETY_FLOOR_BYTES.saturating_sub(os_floor);
    let avail_after_hot = free_for_experts
        .saturating_sub(extra_floor)
        .saturating_sub(w4a8_alloc_bytes);
    let bank_budget =
        resolve_w4a8_host_bank_budget(env_val, avail_after_hot, min_cpu_arena, n_w4a8_layers);
    let cpu_pool = if bank_budget > 0 {
        avail_after_hot.saturating_sub(bank_budget as u64)
    } else {
        free_for_experts.saturating_sub(w4a8_alloc_bytes)
    };
    let budget = cpu_pool.min(total_sidecar_bytes);
    let quota = ((budget as usize) / sum_slot).clamp(32, EXPERTS);
    (bank_budget, quota, quota * sum_slot)
}

#[cfg(feature = "npu-prefill")]
enum HostBankBacking {
    /// Demand-paged 2 MiB-aligned THP anonymous mapping (0 B RSS until slots are actually packed).
    Arena(Arena),
    /// Small contiguous heap buffer (used for sub-2 MiB unit test capacities).
    Heap(Vec<u8>),
}

#[cfg(feature = "npu-prefill")]
impl HostBankBacking {
    #[inline]
    fn as_mut_ptr(&mut self) -> *mut u8 {
        match self {
            Self::Arena(a) => a.ptr,
            Self::Heap(v) => v.as_mut_ptr(),
        }
    }

    #[inline]
    fn as_ptr(&self) -> *const u8 {
        match self {
            Self::Arena(a) => a.ptr as *const u8,
            Self::Heap(v) => v.as_ptr(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Arena(a) => a.len,
            Self::Heap(v) => v.len(),
        }
    }
}

/// RAM-headroom-bounded on-demand host cache of packed Wave 12 `OXN_MOE_W_W4A8` experts across
/// all 40 Qwen4 layers (`40 * 256 = 10,240` expert keys).
///
/// Uses an O(1) flat key table (`40 KiB`), demand-paged THP backing (zero startup latency / zero
/// unused RSS), CLOCK second-chance eviction, and per-pass `pin_epoch` guards so slots scheduled
/// for read or pack in the current layer's multi-wave plan can never be evicted mid-layer.
#[cfg(feature = "npu-prefill")]
struct W4a8HostBank {
    backing: HostBankBacking,
    slot_bytes: usize,
    capacity: usize,
    n_layers: usize,
    filled: usize,
    /// `layer * EXPERTS + exp -> slot_idx` (`-1` = not cached).
    key_to_slot: Vec<i32>,
    /// `slot_idx -> key` (`-1` = empty or pack in flight).
    slot_to_key: Vec<i32>,
    /// CLOCK second-chance reference bit per slot.
    slot_ref: Vec<u8>,
    /// Epoch when each slot was last pinned by `begin_pass` / `lookup` / `reserve_for_pack`.
    slot_pin_epoch: Vec<u64>,
    pin_epoch: u64,
    clock_hand: usize,
    hits: u64,
    misses: u64,
    evictions: u64,
    commits: u64,
}

#[cfg(feature = "npu-prefill")]
// SAFETY: `W4a8HostBank` metadata is mutated solely by `ith == 0` between team barriers; worker
// threads only read/write disjoint committed or reserved `slot_bytes` ranges between barriers.
unsafe impl Send for W4a8HostBank {}
#[cfg(feature = "npu-prefill")]
unsafe impl Sync for W4a8HostBank {}

#[cfg(feature = "npu-prefill")]
impl W4a8HostBank {
    fn new(budget_bytes: usize, n_layers: usize, slot_bytes: usize) -> Option<Self> {
        if budget_bytes < slot_bytes || n_layers == 0 || slot_bytes == 0 {
            return None;
        }
        let max_keys = n_layers.checked_mul(EXPERTS)?;
        // `Arena::new` rounds up to 2 MiB huge-page granularity; clamp `capacity` so the actual
        // mapped arena never exceeds `budget_bytes` when using `Arena`.
        const HUGE: usize = 2 << 20;
        let (backing, capacity) = if budget_bytes >= HUGE {
            let aligned = budget_bytes & !(HUGE - 1);
            let cap = (aligned / slot_bytes).min(max_keys);
            if cap == 0 {
                return None;
            }
            let bytes = cap.checked_mul(slot_bytes)?;
            let arena = Arena::new(bytes, false).ok()?;
            (HostBankBacking::Arena(arena), cap)
        } else {
            let cap = (budget_bytes / slot_bytes).min(max_keys);
            if cap == 0 {
                return None;
            }
            let bytes = cap.checked_mul(slot_bytes)?;
            (HostBankBacking::Heap(vec![0u8; bytes]), cap)
        };
        Some(Self {
            backing,
            slot_bytes,
            capacity,
            n_layers,
            filled: 0,
            key_to_slot: vec![-1; max_keys],
            slot_to_key: vec![-1; capacity],
            slot_ref: vec![0; capacity],
            slot_pin_epoch: vec![0; capacity],
            pin_epoch: 0,
            clock_hand: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            commits: 0,
        })
    }

    #[inline]
    fn key(layer: usize, exp: usize) -> usize {
        layer * EXPERTS + exp
    }

    #[inline]
    fn slot_ptr_const(&self, slot_idx: usize) -> *const u8 {
        debug_assert!(slot_idx < self.capacity);
        // SAFETY: `slot_idx < capacity` and `backing.len() >= capacity * slot_bytes`.
        unsafe { self.backing.as_ptr().add(slot_idx * self.slot_bytes) }
    }

    #[inline]
    fn slot_ptr_mut(&mut self, slot_idx: usize) -> *mut u8 {
        debug_assert!(slot_idx < self.capacity);
        // SAFETY: `slot_idx < capacity` and `backing.len() >= capacity * slot_bytes`.
        unsafe { self.backing.as_mut_ptr().add(slot_idx * self.slot_bytes) }
    }

    #[inline]
    fn begin_pass(&mut self) {
        self.pin_epoch = self.pin_epoch.wrapping_add(1);
        if self.pin_epoch == 0 {
            self.slot_pin_epoch.fill(0);
            self.pin_epoch = 1;
        }
    }

    /// Look up `(layer, exp)` in O(1). On hit, pins the slot for the current layer pass and
    /// returns its read-only pointer (`slot_bytes` valid packed `OXN_MOE_W_W4A8` bytes).
    #[inline]
    fn lookup(&mut self, layer: usize, exp: usize) -> Option<*const u8> {
        if layer >= self.n_layers || exp >= EXPERTS {
            return None;
        }
        let k = Self::key(layer, exp);
        let s = self.key_to_slot[k];
        if s < 0 {
            return None;
        }
        let su = s as usize;
        self.slot_ref[su] = 1;
        self.slot_pin_epoch[su] = self.pin_epoch;
        self.hits = self.hits.saturating_add(1);
        Some(self.slot_ptr_const(su))
    }

    /// Reserve an unpinned slot for packing `(layer, exp)` on a cache miss (bumping `filled`
    /// while cold, then CLOCK-evicting unpinned victims). The slot stays uncommitted (`-1`) until
    /// [`Self::commit`] is called after all worker threads finish packing past the team barrier.
    fn reserve_for_pack(&mut self, layer: usize, exp: usize) -> Option<(usize, *mut u8)> {
        if layer >= self.n_layers || exp >= EXPERTS {
            return None;
        }
        self.misses = self.misses.saturating_add(1);
        if self.filled < self.capacity {
            let su = self.filled;
            self.filled += 1;
            self.slot_to_key[su] = -1;
            self.slot_ref[su] = 1;
            self.slot_pin_epoch[su] = self.pin_epoch;
            return Some((su, self.slot_ptr_mut(su)));
        }
        if self.capacity == 0 {
            return None;
        }
        let mut scanned = 0usize;
        let limit = self.capacity * 2;
        while scanned < limit {
            let su = self.clock_hand;
            self.clock_hand = (su + 1) % self.capacity;
            scanned += 1;
            if self.slot_pin_epoch[su] == self.pin_epoch {
                continue;
            }
            if self.slot_ref[su] != 0 {
                self.slot_ref[su] = 0;
                continue;
            }
            let old_key = self.slot_to_key[su];
            if old_key >= 0 {
                let oku = old_key as usize;
                if oku < self.key_to_slot.len() && self.key_to_slot[oku] == su as i32 {
                    self.key_to_slot[oku] = -1;
                }
                self.evictions = self.evictions.saturating_add(1);
            }
            self.slot_to_key[su] = -1;
            self.slot_ref[su] = 1;
            self.slot_pin_epoch[su] = self.pin_epoch;
            return Some((su, self.slot_ptr_mut(su)));
        }
        None
    }

    /// Publish a freshly packed `(layer, exp)` slot after the worker barrier completes.
    #[inline]
    fn commit(&mut self, slot_idx: usize, layer: usize, exp: usize) {
        if slot_idx >= self.capacity || layer >= self.n_layers || exp >= EXPERTS {
            return;
        }
        let k = Self::key(layer, exp);
        let prev_key = self.slot_to_key[slot_idx];
        if prev_key >= 0 && prev_key as usize != k {
            let pku = prev_key as usize;
            if pku < self.key_to_slot.len() && self.key_to_slot[pku] == slot_idx as i32 {
                self.key_to_slot[pku] = -1;
            }
        }
        let prev_slot = self.key_to_slot[k];
        if prev_slot >= 0 && prev_slot as usize != slot_idx {
            let psu = prev_slot as usize;
            if psu < self.slot_to_key.len() && self.slot_to_key[psu] == k as i32 {
                self.slot_to_key[psu] = -1;
            }
        }
        self.slot_to_key[slot_idx] = k as i32;
        self.key_to_slot[k] = slot_idx as i32;
        self.slot_ref[slot_idx] = 1;
        self.commits = self.commits.saturating_add(1);
    }

    #[inline]
    fn mapped_bytes(&self) -> usize {
        self.backing.len()
    }
}

/// Pack one `block_lut4_r4` (`560 B / 4 rows × 256 K`) matrix `[o, k]` directly into Wave 12
/// `OXN_MOE_W_W4A8` layout (strip-by-strip, 32 KiB stack/scratch, zero full-matrix f32 buffer).
#[cfg(feature = "npu-prefill")]
#[expect(clippy::needless_range_loop)]
fn pack_moe_w4a8_from_lut4(kind: c_int, dst: &mut [u8], src: &[u8], o: usize, k: usize) {
    const T0: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    const T1: [i8; 16] = [1, 3, 5, 7, 9, 11, 13, 15, -1, -3, -5, -7, -9, -11, -13, -15];
    const T2: [i8; 16] = [
        4, 12, 20, 28, 36, 44, 52, 62, -4, -12, -20, -28, -36, -44, -52, -62,
    ];
    let lut = match kind {
        0 => &T0,
        1 => &T1,
        _ => &T2,
    };
    let no = o / 32;
    let nb = k / 256;
    let src_strip_b = 8 * nb * 560;
    let dst_strip_b = oxn::moe_strip32_bytes(oxn::MOE_KIND_W4A8, k as u32) as usize;
    debug_assert_eq!(src.len(), no * src_strip_b);
    debug_assert_eq!(dst.len(), no * dst_strip_b);
    let mut rows4 = vec![0f32; 4 * k];
    for ot in 0..no {
        let sstrip = &src[ot * src_strip_b..(ot + 1) * src_strip_b];
        let dstrip = &mut dst[ot * dst_strip_b..(ot + 1) * dst_strip_b];
        for g in 0..8 {
            for kb in 0..nb {
                let b = &sstrip[(g * nb + kb) * 560..(g * nb + kb + 1) * 560];
                let mut df = [0f32; 4];
                for r in 0..4 {
                    df[r] = f32::from_le_bytes(b[r * 4..(r + 1) * 4].try_into().unwrap());
                }
                for ib in 0..8 {
                    for r in 0..4 {
                        let sc = df[r] * (b[16 + ib * 4 + r] as i8) as f32;
                        let hi = r >= 2;
                        let pair = r & 1;
                        let dst_row =
                            &mut rows4[r * k + kb * 256 + ib * 32..r * k + kb * 256 + ib * 32 + 32];
                        for kl in 0..32 {
                            let chunk = kl >> 3;
                            let pos = kl & 7;
                            let qbyte = b[48 + ib * 64 + chunk * 16 + pair * 8 + pos];
                            let nib = if hi { qbyte >> 4 } else { qbyte & 0x0f } as usize;
                            dst_row[kl] = sc * lut[nib] as f32;
                        }
                    }
                }
            }
            for r in 0..4 {
                oxn::wfmt::pack_moe_w4a8_strip_row(
                    dstrip,
                    g * 4 + r,
                    &rows4[r * k..(r + 1) * k],
                    k,
                );
            }
        }
    }
}

/// Pack one raw row-major matrix `[o, k]` (`Q3_K`/`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`F32`) into Wave 12
/// `OXN_MOE_W_W4A8` layout via row-wise FP32 dequantization.
#[cfg(feature = "npu-prefill")]
#[expect(clippy::chunks_exact_to_as_chunks)]
fn pack_moe_w4a8_from_raw(w: W, dst: &mut [u8], src: &[u8], o: usize, k: usize) {
    let rb = w.row_bytes(k);
    let dst_strip_b = oxn::moe_strip32_bytes(oxn::MOE_KIND_W4A8, k as u32) as usize;
    debug_assert_eq!(src.len(), o * rb);
    debug_assert_eq!(dst.len(), (o / 32) * dst_strip_b);
    let mut row_f32 = vec![0f32; k];
    for ot in 0..(o / 32) {
        let dstrip = &mut dst[ot * dst_strip_b..(ot + 1) * dst_strip_b];
        for nl in 0..32 {
            let row = ot * 32 + nl;
            let rsrc = &src[row * rb..(row + 1) * rb];
            match w {
                W::Q3K => kernels_sys::dequantize_row(kernels_sys::QType::Q3K, rsrc, &mut row_f32),
                W::Q4K => kernels_sys::dequantize_row(kernels_sys::QType::Q4K, rsrc, &mut row_f32),
                W::Q5K => kernels_sys::dequantize_row(kernels_sys::QType::Q5K, rsrc, &mut row_f32),
                W::Q6K => kernels_sys::dequantize_row(kernels_sys::QType::Q6K, rsrc, &mut row_f32),
                W::Q8_0 => {
                    kernels_sys::dequantize_row(kernels_sys::QType::Q8_0, rsrc, &mut row_f32)
                }
                W::F32 => {
                    for (d, ch) in row_f32.iter_mut().zip(rsrc.chunks_exact(4)) {
                        *d = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    }
                }
                other => panic!("unsupported raw W4A8 MoE weight type: {other:?}"),
            }
            oxn::wfmt::pack_moe_w4a8_strip_row(dstrip, nl, &row_f32, k);
        }
    }
}

/// Pack one expert matrix (`gate`, `up`, or `down`) from its native sidecar representation into
/// Wave 12 `OXN_MOE_W_W4A8` format.
///
/// # Safety
/// `src` must be readable for `src_bytes` bytes and `dst` must have length
/// `oxn::moe_matrix_bytes(MOE_KIND_W4A8, o as u32, k as u32)`.
#[cfg(feature = "npu-prefill")]
unsafe fn pack_expert_matrix_to_w4a8(
    layout: ExpertLayout,
    w: W,
    src: *const u8,
    src_bytes: usize,
    o: usize,
    k: usize,
    dst: &mut [u8],
) {
    let s = std::slice::from_raw_parts(src, src_bytes);
    match layout {
        ExpertLayout::Repack8x8(kernels_sys::QType::Q4K) => {
            oxn::wfmt::pack_moe_w4a8_from_q45k_8x8(dst, s, o, k, false);
        }
        ExpertLayout::Repack8x8(kernels_sys::QType::Q5K) => {
            oxn::wfmt::pack_moe_w4a8_from_q45k_8x8(dst, s, o, k, true);
        }
        ExpertLayout::Repack8x8(kernels_sys::QType::Q6K) => {
            oxn::wfmt::pack_moe_w4a8_from_q6k_8x8(dst, s, o, k);
        }
        ExpertLayout::Lut4(kind) => {
            pack_moe_w4a8_from_lut4(kind, dst, s, o, k);
        }
        ExpertLayout::Raw => {
            pack_moe_w4a8_from_raw(w, dst, s, o, k);
        }
        other => panic!("unsupported W4A8 MoE source layout: {other:?} ({w:?})"),
    }
}

/// Pack matrix `mat` (`0 = gate`, `1 = up`, `2 = down`) of one expert record from `src_rec` into
/// its Wave 12 `OXN_MOE_W_W4A8` slot at `dst`.
///
/// # Safety
/// `src_rec` must hold a complete native expert record (`2 * g.gate_bytes + g.down_bytes`) and
/// `dst` must be writable for `W4A8_EXP_BYTES` bytes.
#[cfg(feature = "npu-prefill")]
#[inline]
unsafe fn pack_expert_mat_to_w4a8(g: &LayerGeom, src_rec: *const u8, dst: *mut u8, mat: usize) {
    match mat {
        0 => {
            let d = std::slice::from_raw_parts_mut(dst, W4A8_GATE_BYTES);
            pack_expert_matrix_to_w4a8(
                g.gate_layout,
                g.gate_w,
                src_rec,
                g.gate_bytes,
                FF_EXP,
                N_EMBD,
                d,
            );
        }
        1 => {
            let d = std::slice::from_raw_parts_mut(dst.add(W4A8_GATE_BYTES), W4A8_GATE_BYTES);
            pack_expert_matrix_to_w4a8(
                g.gate_layout,
                g.gate_w,
                src_rec.add(g.gate_bytes),
                g.gate_bytes,
                FF_EXP,
                N_EMBD,
                d,
            );
        }
        _ => {
            let d = std::slice::from_raw_parts_mut(dst.add(2 * W4A8_GATE_BYTES), W4A8_DOWN_BYTES);
            pack_expert_matrix_to_w4a8(
                g.down_layout,
                g.down_w,
                src_rec.add(2 * g.gate_bytes),
                g.down_bytes,
                N_EMBD,
                FF_EXP,
                d,
            );
        }
    }
}

/// Resolve the HMX MoE dispatch `(gate_kind, down_kind, exp_bytes, is_w4a8)` for layer `g`.
/// When `OXN_W4A8_MOE` is off or `CAP_W4A8_MOE` is absent, returns the native `:strict` kind.
#[cfg(feature = "npu-prefill")]
#[inline]
fn resolve_layer_moe_dispatch(
    g: &LayerGeom,
    npu: &crate::npu_prefill::Qwen4NpuPrefill,
    allow_routed_w4a8: bool,
) -> Option<(u32, u32, usize, bool)> {
    if npu.moe_w4a8_active() {
        // A rejected layer must never borrow native HMX or transient W4A8 staging.
        // Its weights stay in the CPU arena, including during mixed verification.
        if npu.grouped_verify() {
            return allow_routed_w4a8.then_some((
                oxn::MOE_KIND_W4A8_GROUPED,
                oxn::MOE_KIND_W4A8_GROUPED,
                GROUPED_BYTES,
                true,
            ));
        }
        return allow_routed_w4a8.then_some((
            oxn::MOE_KIND_W4A8,
            oxn::MOE_KIND_W4A8,
            W4A8_EXP_BYTES,
            true,
        ));
    }
    let gk = g.gate_layout.npu_moe_kind()?;
    let dk = g.down_layout.npu_moe_kind()?;
    Some((gk, dk, 2 * g.gate_bytes + g.down_bytes, false))
}

#[derive(Clone, Copy, Debug)]
struct LayerGeom {
    gate_w: W,
    down_w: W,
    gate_layout: ExpertLayout,
    down_layout: ExpertLayout,
    gate_bytes: usize,
    down_bytes: usize,
    record: usize,
    slot: usize,
    base_off: u64,
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
impl LayerGeom {
    fn metal_formats(self) -> Option<(u32, u32)> {
        // Metal consumes the already transformed CPU slot. Check the
        // layout as well as the logical type before borrowing its bytes.
        let format = |w, layout, bytes| {
            if layout != ExpertLayout::for_weight(w) {
                return None;
            }
            let (id, block) = match w {
                W::Q2_0 => (42, 72),
                W::Q2K => (2, 84),
                W::Q3K => (3, 110),
                W::Q4K => (4, 144),
                W::Q5K => (5, 176),
                W::Iq4Xs => (23, 140),
                _ => return None,
            };
            (bytes == 4096 * block).then_some(id)
        };
        let gate = format(self.gate_w, self.gate_layout, self.gate_bytes)?;
        let down = format(self.down_w, self.down_layout, self.down_bytes)?;
        (down != 23).then_some((gate, down))
    }
}

const NO_NPU_SLOT: u32 = u32::MAX;
const HOT_SCORE_AGE_INTERVAL: u64 = 64;
const MAX_PROMOTES_PER_LAYER: usize = 2;
const MAX_SPEC_PREFETCH_DECODE: usize = 4;
const MAX_SPEC_PREFETCH_VERIFY: usize = 6;
const SPEC_RECENT_RING: usize = 16;

#[derive(Clone, Copy)]
struct Entry {
    ptr: *const u8,
    state: *const AtomicU8,
    /// FastRPC `(slab_slot, byte_off)` when this slot lives in the zero-copy `rpcmem` hot tier;
    /// `NO_NPU_SLOT` (`u32::MAX`) means CPU `Arena` (copied to `staging.w` when offloaded to NPU).
    #[cfg_attr(not(feature = "npu-prefill"), allow(dead_code))]
    npu_slot: u32,
    #[cfg_attr(not(feature = "npu-prefill"), allow(dead_code))]
    npu_off: u32,
}
unsafe impl Send for Entry {}
unsafe impl Sync for Entry {}

#[cfg(all(test, target_arch = "aarch64"))]
thread_local! {
    // Simulate completion immediately after the scheduler observes a pending read.
    static PENDING_ONCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl Entry {
    const EMPTY: Self = Self {
        ptr: std::ptr::null(),
        state: std::ptr::null(),
        npu_slot: NO_NPU_SLOT,
        npu_off: 0,
    };
    #[inline]
    fn is_empty(&self) -> bool {
        self.ptr.is_null()
    }
    #[inline]
    fn ready(&self) -> bool {
        #[cfg(all(test, target_arch = "aarch64"))]
        if PENDING_ONCE.replace(false) {
            return false;
        }
        // SAFETY: points into LayerPool::state which outlives every Entry.
        !self.state.is_null() && unsafe { (*self.state).load(Acquire) == READY }
    }
    #[inline]
    fn failed(&self) -> bool {
        // SAFETY: points into LayerPool::state which outlives every Entry.
        unsafe { (*self.state).load(Acquire) == FAILED }
    }
    #[cfg(any(feature = "npu-prefill", all(test, target_arch = "aarch64")))]
    #[inline]
    fn is_npu_zero_copy(&self) -> bool {
        self.npu_slot != NO_NPU_SLOT
    }
}

/// FastRPC-mapped `rpcmem` backing for slots `[0..hot_n)` of a single `LayerPool` (contiguous run).
#[cfg(test)]
#[derive(Clone, Copy, Debug)]
struct HotBacking {
    slab_slot: u32,
    slab_off: u32,
    base: *mut u8,
}
#[cfg(test)]
unsafe impl Send for HotBacking {}
#[cfg(test)]
unsafe impl Sync for HotBacking {}

/// FastRPC-mapped `rpcmem` location for a single hot-tier slot (supports multi-slab hot tiers).
#[derive(Clone, Copy, Debug)]
struct HotSlot {
    slab_slot: u32,
    slab_off: u32,
    ptr: *mut u8,
}
unsafe impl Send for HotSlot {}
unsafe impl Sync for HotSlot {}

// Worker zero owns this slot during synchronous dispatch. Layer pools
// drop before the backing arena and release their view on idle eviction.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[derive(Default)]
struct MetalExpertView(UnsafeCell<*mut c_void>);

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
impl Drop for MetalExpertView {
    fn drop(&mut self) {
        unsafe extern "C" {
            fn fg_metal_expert_release(view: *mut c_void);
        }
        let view = *self.0.get_mut();
        if !view.is_null() {
            // SAFETY: grouped dispatch and prewarm each transfer one retained
            // buffer per slot. The pool drops before its CPU arena.
            unsafe { fg_metal_expert_release(view) };
        }
    }
}

// Darwin can report the previous residency set as wired briefly after teardown.
// Only a new admission consults this timestamp. Never credit pending releases.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
static LAST_METAL_RELEASE: Mutex<Option<Instant>> = Mutex::new(None);

// Owned by layer zero until idle eviction or teardown. The expert arena
// outlives every pool. No command is submitted by the background worker.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[derive(Default)]
struct MetalResidency(*mut c_void);

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
impl Drop for MetalResidency {
    fn drop(&mut self) {
        unsafe extern "C" {
            fn fg_metal_end_residency(set: *mut c_void);
        }
        if !self.0.is_null() {
            // SAFETY: balance the single retain and residency request from prewarm.
            unsafe { fg_metal_end_residency(self.0) };
            *LAST_METAL_RELEASE.lock().unwrap() = Some(Instant::now());
        }
    }
}

struct LayerPool {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    metal_view: MetalExpertView,
    // Layer zero owns the immutable set spanning all resident layers.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    metal_set: MetalResidency,
    slot: usize,
    n: usize,
    hot_n: usize,  // [0..hot_n) = zero-copy rpcmem tier (0 when disabled)
    main_n: usize, // [0..main_n) = main LFU hotset (hot_n <= main_n); [main_n..n) = Window ring
    hot_slots: Vec<HotSlot>,
    cpu_base: *mut u8, // backing for slots [hot_n..n): slot s -> cpu_base + (s - hot_n) * slot
    map: Vec<i32>,     // expert -> slot (-1 = absent)
    owner: Vec<i32>,   // slot -> expert (-1 = empty)
    stamp: Vec<u64>,   // last protect stamp touching this slot
    state: Arc<[AtomicU8]>,
    warm_latch: Arc<AtomicBool>,
    cnt: Vec<u32>,       // LFU demand count per expert
    hot_score: Vec<u32>, // aged prefill token-demand score for zero-copy hot-tier placement
    hot_age_tick: u64,
    last: Vec<u64>, // LRU tie-breaker tick per slot
    tick: u64,
    alloc_cursor: usize, // next empty slot when n == EXPERTS && hot_n > 0
    // Monotonic full-layer residency latch when n == EXPERTS (zero eviction):
    // once every expert 0..EXPERTS reaches READY, `all_warm` flips true (written only by thread 0
    // before a barrier) so nt == 1 decode runs completely lock-free with zero internal barriers.
    warm_cursor: usize,
    all_warm: bool,
    predict: bool,
    staging_limit: usize,
    // Track partial-residency lookahead by expert, so hot-tier slot swaps
    // preserve attribution. Only the pool owner touches these counters.
    speculative: [bool; EXPERTS],
    traffic: PrefetchBytes,
    verify_stamp: Option<u64>,
    vault: Option<Box<vault::Vault>>,
}

#[derive(Default)]
struct PrefetchBytes {
    demand: u64,
    issued: u64,
    useful: u64,
    late: u64,
    wasted: u64,
}

impl LayerPool {
    // Only during construction, before publication to workers. Normal
    // prewarm still installs the Metal views and owns resident_ready.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn publish_sidecar_slots(&mut self) {
        debug_assert_eq!((self.n, self.hot_n), (EXPERTS, 0));
        for e in 0..EXPERTS {
            self.owner[e] = e as i32;
            self.map[e] = e as i32;
            self.state[e].store(READY, Release);
        }
        self.refresh_all_warm();
    }

    // A promoted in-flight read still stalls demand. Count it separately
    // from ready hits, including when the same expert is reused repeatedly.
    fn resolve_prediction(&mut self, e: usize, state: u8) {
        if std::mem::take(&mut self.speculative[e]) {
            let counter = match state {
                READY => &mut self.traffic.useful,
                PENDING => &mut self.traffic.late,
                _ => &mut self.traffic.wasted,
            };
            *counter += self.slot as u64;
        }
    }

    // Called after is_warm_complete. Coalesce adjacent expert IDs in file
    // order, excluding rpcmem, absent experts and the speculative window.
    #[cfg(target_os = "linux")]
    fn cpu_records(&self, base: u64, records: &mut Vec<(u64, usize)>) {
        let mut ids = self
            .map
            .iter()
            .enumerate()
            .filter_map(|(e, &s)| {
                (self.hot_n..self.main_n)
                    .contains(&(s as usize))
                    .then_some(e)
            })
            .peekable();
        while let Some(first) = ids.next() {
            let mut last = first;
            while ids.next_if_eq(&(last + 1)).is_some() {
                last += 1;
            }
            records.push((
                base + (first * self.slot) as u64,
                (last + 1 - first) * self.slot,
            ));
        }
    }

    #[cfg(test)]
    fn new(slot: usize, n: usize, base: *mut u8) -> Self {
        Self::new_tiered(slot, n, base, 0, None)
    }

    #[cfg(test)]
    fn new_tiered(
        slot: usize,
        n: usize,
        cpu_base: *mut u8,
        hot_n: usize,
        hot: Option<HotBacking>,
    ) -> Self {
        let hot_slots = if let Some(hb) = hot {
            (0..hot_n)
                .map(|s| {
                    let off = s * slot;
                    HotSlot {
                        slab_slot: hb.slab_slot,
                        slab_off: hb.slab_off + off as u32,
                        // SAFETY: caller guarantees `hb.base` covers `hot_n * slot` bytes.
                        ptr: unsafe { hb.base.add(off) },
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        Self::new_tiered_slots(slot, n, cpu_base, hot_slots)
    }

    fn new_tiered_slots(
        slot: usize,
        n: usize,
        cpu_base: *mut u8,
        mut hot_slots: Vec<HotSlot>,
    ) -> Self {
        let mut state = Vec::with_capacity(n);
        for _ in 0..n {
            state.push(AtomicU8::new(EMPTY));
        }
        let main_n = residency::main_slots(n);
        hot_slots.truncate(main_n);
        let hot_n = hot_slots.len();
        Self {
            slot,
            n,
            hot_n,
            main_n,
            hot_slots,
            cpu_base,
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            metal_view: MetalExpertView::default(),
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            metal_set: MetalResidency::default(),
            map: vec![-1; EXPERTS],
            owner: vec![-1; n],
            stamp: vec![0; n],
            state: state.into(),
            warm_latch: Arc::default(),
            cnt: vec![0; EXPERTS],
            hot_score: vec![0; EXPERTS],
            hot_age_tick: 0,
            last: vec![0; n],
            tick: 0,
            alloc_cursor: 0,
            warm_cursor: 0,
            all_warm: false,
            predict: true,
            staging_limit: admission::staging(n),
            speculative: [false; EXPERTS],
            traffic: PrefetchBytes::default(),
            verify_stamp: None,
            vault: None,
        }
    }

    // Pin the whole single-wave union before the first miss. A late hit
    // must not become a second read just because of router iteration order.
    fn protect_verify(&mut self, stamp: u64, ids: impl Iterator<Item = usize>) -> bool {
        // Deduplicate before changing stamps. Oversized unions must use wave pins.
        let mut seen = [0u64; EXPERTS / 64];
        let mut count = 0;
        for e in ids.filter(|&e| e < EXPERTS) {
            let bit = 1 << (e % 64);
            if seen[e / 64] & bit == 0 {
                seen[e / 64] |= bit;
                count += 1;
                if count > self.n {
                    return false;
                }
            }
        }
        self.verify_stamp = Some(stamp);
        for (word, mut bits) in seen.into_iter().enumerate() {
            while bits != 0 {
                let e = word * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let s = self.map[e];
                if s >= 0 {
                    self.stamp[s as usize] = stamp;
                }
            }
        }
        true
    }

    #[inline]
    fn slot_ptr(&self, s: usize) -> *mut u8 {
        debug_assert!(s < self.n);
        if s < self.hot_n {
            self.hot_slots[s].ptr
        } else {
            // SAFETY: `s - hot_n < n - hot_n` lies within the layer's CPU arena slice.
            unsafe { self.cpu_base.add((s - self.hot_n) * self.slot) }
        }
    }

    #[inline]
    fn slot_npu_loc(&self, s: usize) -> (u32, u32) {
        if s < self.hot_n {
            let hs = self.hot_slots[s];
            return (hs.slab_slot, hs.slab_off);
        }
        (NO_NPU_SLOT, 0)
    }

    #[inline]
    fn make_entry(&self, s: usize) -> Entry {
        let (npu_slot, npu_off) = self.slot_npu_loc(s);
        Entry {
            ptr: self.slot_ptr(s),
            state: &self.state[s] as *const AtomicU8,
            npu_slot,
            npu_off,
        }
    }

    #[inline]
    fn refresh_all_warm(&mut self) {
        if self.n != EXPERTS || self.all_warm {
            return;
        }
        while self.warm_cursor < EXPERTS {
            let s = self.map[self.warm_cursor];
            if s < 0 || self.state[s as usize].load(Acquire) != READY {
                break;
            }
            self.warm_cursor += 1;
        }
        if self.warm_cursor == EXPERTS {
            self.all_warm = true;
            self.warm_latch.store(true, Release);
        }
    }

    #[inline]
    fn window_slots(&self) -> usize {
        self.n - self.main_n
    }

    #[inline]
    fn empty_main_slots(&self) -> usize {
        self.owner[..self.main_n].iter().filter(|&&o| o < 0).count()
    }

    #[inline]
    fn empty_hot_slots(&self) -> usize {
        self.owner[..self.hot_n].iter().filter(|&&o| o < 0).count()
    }

    #[inline]
    fn is_resident(&self, e: usize) -> bool {
        let s = self.map[e];
        s >= 0 && self.state[s as usize].load(Relaxed) == READY
    }

    /// Pick an empty slot for background pre-warm or warm-hint restore without evicting any
    /// already-mapped expert. When `prefer_hot` is true (restoring LFU hot-set hints), fills the
    /// zero-copy `rpcmem` hot tier `[0..hot_n)` first; otherwise fills CPU-arena slots first and
    /// uses `[0..hot_n)` only once CPU slots are full so full-residency layers reach `all_warm`.
    fn warm_alloc_slot(&self, e: usize, prefer_hot: bool) -> Option<usize> {
        if e >= EXPERTS || self.map[e] >= 0 {
            return None;
        }
        let scan_limit = if self.n == EXPERTS {
            self.n
        } else {
            self.main_n
        };
        if self.n == EXPERTS && self.hot_n == 0 {
            return (self.owner[e] < 0 && self.state[e].load(Acquire) == EMPTY).then_some(e);
        }
        let find_empty = |lo: usize, hi: usize| -> Option<usize> {
            (lo..hi).find(|&s| self.owner[s] < 0 && self.state[s].load(Acquire) == EMPTY)
        };
        if prefer_hot && self.hot_n > 0 {
            find_empty(0, self.hot_n.min(scan_limit))
                .or_else(|| find_empty(self.hot_n.min(scan_limit), scan_limit))
        } else {
            find_empty(self.hot_n.min(scan_limit), scan_limit)
                .or_else(|| find_empty(0, self.hot_n.min(scan_limit)))
        }
    }

    /// Pre-touch anonymous CPU-arena pages (if backed by CPU arena) and enqueue a low-priority
    /// `ReqClass::Prefetch` read for expert `e` into an empty slot. Returns `true` if queued.
    #[allow(clippy::too_many_arguments)]
    fn warm_enqueue_expert(
        &mut self,
        e: usize,
        prefer_hot: bool,
        seed_lfu: bool,
        fd: i32,
        geom: &LayerGeom,
        out_reqs: &mut Vec<Req>,
    ) -> bool {
        let Some(s) = self.warm_alloc_slot(e, prefer_hot) else {
            return false;
        };
        let buf = self.slot_ptr(s);
        if s >= self.hot_n {
            // SAFETY: slot `s` is EMPTY and exclusively owned under `prewarm.lock`; touching
            // page-0 of every 4 KiB page faults the anonymous THP arena eagerly before O_DIRECT IO.
            unsafe { touch_slot_pages(buf, geom.slot) };
        }
        self.owner[s] = e as i32;
        self.map[e] = s as i32;
        self.stamp[s] = 0;
        if seed_lfu {
            self.cnt[e] = self.cnt[e].max(1);
        }
        self.state[s].store(PENDING, Release);
        if residency::ENABLED {
            residency::access(geom, e, 0, 0, 16, 0);
        }
        out_reqs.push(Req {
            class: ReqClass::Prefetch,
            fd,
            buf,
            len: geom.slot as u32,
            off: geom.base_off + (e * geom.slot) as u64,
            state: &self.state[s] as *const AtomicU8,
        });
        true
    }

    /// Return `true` when every resident target slot of this layer is `READY` (for full-residency
    /// layers, advances `warm_cursor` and flips `all_warm = true`).
    fn is_warm_complete(&mut self) -> bool {
        self.refresh_all_warm();
        if self.n == EXPERTS {
            self.all_warm
        } else {
            (0..self.main_n).all(|s| self.owner[s] >= 0 && self.state[s].load(Acquire) == READY)
        }
    }

    /// Return up to `limit` hottest experts in this layer ranked by `(cnt DESC, hot_score DESC, e ASC)`.
    fn top_lfu_experts(&self, limit: usize) -> Vec<u16> {
        let mut ranked: Vec<(u32, u32, u16)> = Vec::new();
        for e in 0..EXPERTS {
            let c = self.cnt[e];
            let hs = self.hot_score[e];
            if c > 0 || hs > 0 {
                ranked.push((c, hs, e as u16));
            }
        }
        ranked.sort_unstable_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        ranked.truncate(limit);
        ranked.into_iter().map(|(_, _, e)| e).collect()
    }

    /// Drain any in-flight `PENDING` reads and clear only CPU-arena slots `[hot_n..n)`,
    /// preserving already-resident `READY` zero-copy `rpcmem` hot slots `[0..hot_n)` intact
    /// (only the CPU arena backing `[hot_n..n)` is discarded).
    fn release_cpu_pages(&mut self) {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            self.metal_set = MetalResidency::default();
            self.metal_view = MetalExpertView::default();
        }
        for st in self.state.iter() {
            let mut spins = 0u32;
            while st.load(Acquire) == PENDING {
                spins += 1;
                if spins < 64 {
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
            }
        }
        self.vault = None;
        self.verify_stamp = None;
        self.all_warm = false;
        self.warm_latch.store(false, Release);
        self.warm_cursor = 0;
        self.alloc_cursor = 0;
        self.tick = 0;
        self.hot_age_tick = 0;
        self.stamp.fill(0);
        self.last.fill(0);

        for s in 0..self.n {
            let keep_hot =
                s < self.hot_n && self.owner[s] >= 0 && self.state[s].load(Acquire) == READY;
            if keep_hot {
                let e = self.owner[s] as usize;
                self.cnt[e] = self.cnt[e].max(1);
            } else {
                let old = self.owner[s];
                if old >= 0 {
                    let ou = old as usize;
                    if self.map[ou] == s as i32 {
                        self.resolve_prediction(ou, EMPTY);
                        self.map[ou] = -1;
                    }
                    self.cnt[ou] = 0;
                    self.hot_score[ou] = 0;
                }
                self.owner[s] = -1;
                self.state[s].store(EMPTY, Release);
            }
        }
        for e in 0..EXPERTS {
            let s = self.map[e];
            if s < 0 || (s as usize) >= self.hot_n || self.owner[s as usize] != e as i32 {
                self.map[e] = -1;
                self.cnt[e] = 0;
                self.hot_score[e] = 0;
            }
        }
    }

    /// Queue cold reads in file order without evicting residents or filling hot slabs.
    /// Partial layers may use only their existing speculative window.
    fn prefetch_cold_cpu_slots(
        &mut self,
        fd: i32,
        geom: &LayerGeom,
        limit: usize,
        out_reqs: &mut Vec<Req>,
    ) -> usize {
        if self.all_warm || limit == 0 {
            return 0;
        }
        if self.n < EXPERTS {
            // Only seed a cold window once. Leaving at least half free lets
            // demand start a second wave even if every read is still pending.
            let budget = limit.min(self.staging_limit).min(self.window_slots() / 2);
            if !self.predict
                || budget == 0
                || self.empty_main_slots() == 0
                || self.owner[self.main_n..].iter().any(|&e| e >= 0)
            {
                return 0;
            }
            let mut issued = 0;
            for e in 0..EXPERTS {
                if let Some(req) = self.plan_prediction(e, fd, geom, true) {
                    out_reqs.push(req);
                    issued += 1;
                    if issued == budget {
                        break;
                    }
                }
            }
            return issued;
        }
        let mut issued = 0usize;
        if self.hot_n == 0 {
            for e in 0..EXPERTS {
                if issued >= limit {
                    break;
                }
                if self.map[e] >= 0 || self.owner[e] >= 0 || self.state[e].load(Acquire) != EMPTY {
                    continue;
                }
                self.owner[e] = e as i32;
                self.map[e] = e as i32;
                self.stamp[e] = 0;
                self.state[e].store(PENDING, Release);
                let buf = self.slot_ptr(e);
                out_reqs.push(Req {
                    class: ReqClass::Prefetch,
                    fd,
                    buf,
                    len: geom.slot as u32,
                    off: geom.base_off + (e * geom.slot) as u64,
                    state: &self.state[e] as *const AtomicU8,
                });
                issued += 1;
            }
            return issued;
        }
        let mut slot_scan = self.hot_n;
        for e in 0..EXPERTS {
            if issued >= limit {
                break;
            }
            if self.map[e] >= 0 {
                continue;
            }
            while slot_scan < self.n
                && (self.owner[slot_scan] >= 0 || self.state[slot_scan].load(Acquire) != EMPTY)
            {
                slot_scan += 1;
            }
            if slot_scan >= self.n {
                break;
            }
            let s = slot_scan;
            slot_scan += 1;
            self.owner[s] = e as i32;
            self.map[e] = s as i32;
            self.stamp[s] = 0;
            self.state[s].store(PENDING, Release);
            let buf = self.slot_ptr(s);
            out_reqs.push(Req {
                class: ReqClass::Prefetch,
                fd,
                buf,
                len: geom.slot as u32,
                off: geom.base_off + (e * geom.slot) as u64,
                state: &self.state[s] as *const AtomicU8,
            });
            issued += 1;
        }
        issued
    }

    /// Strictly LFU-safe speculative `ReqClass::Prefetch` for Layer `l+1` during 16 GiB
    /// SSD-streaming decode/verify:
    /// - Skips any expert already mapped (`READY`, `PENDING`, or `FAILED`).
    /// - NEVER evicts a Main LFU hotset slot `[0..main_n)` and NEVER modifies `cnt[e]` or `last[s]`.
    /// - NEVER spins/blocks on a `PENDING` slot (if no free/evictable Window slot exists, returns
    ///   `false` immediately).
    /// - Sets `stamp[s] = 0` so any demand read at Layer `l+1` can immediately reclaim the slot
    ///   without stalling.
    fn try_speculative_prefetch(
        &mut self,
        e: usize,
        fd: i32,
        geom: &LayerGeom,
        out_reqs: &mut Vec<Req>,
    ) -> bool {
        if let Some(r) = self.plan_prediction(e, fd, geom, false) {
            out_reqs.push(r);
            true
        } else {
            false
        }
    }

    fn plan_prediction(
        &mut self,
        e: usize,
        fd: i32,
        geom: &LayerGeom,
        protect_demand: bool,
    ) -> Option<Req> {
        if e >= EXPERTS || self.map[e] >= 0 {
            return None;
        }
        if self.vault.as_ref().is_some_and(|v| v.contains(e)) {
            return None;
        }
        let target = if self.n == EXPERTS {
            if self.all_warm {
                return None;
            }
            self.warm_alloc_slot(e, false)
        } else if self.main_n < self.n {
            // Partial-residency W-TinyLFU mode: strictly confine speculative prefetches to the
            // Window ring `[main_n..n)` so Main hotset `[0..main_n)` is NEVER evicted or polluted.
            let mut empty = None;
            for s in self.main_n..self.n {
                if self.owner[s] < 0 && self.state[s].load(Acquire) != PENDING {
                    empty = Some(s);
                    break;
                }
            }
            empty.or_else(|| {
                // Recycle the oldest non-PENDING Window slot (preferring previously speculative
                // `stamp == 0` slots before demanded Window slots, then smallest `last[s]`).
                let mut best = None;
                let mut best_key = (u8::MAX, u64::MAX);
                for s in self.main_n..self.n {
                    if (protect_demand && self.stamp[s] != 0)
                        || self.state[s].load(Acquire) == PENDING
                    {
                        continue;
                    }
                    let key = (u8::from(self.stamp[s] != 0), self.last[s]);
                    if key < best_key {
                        best_key = key;
                        best = Some(s);
                    }
                }
                best
            })
        } else {
            // Tiny pool (< 48 slots, no Window): only fill empty slots, never evict resident ones.
            (0..self.n).find(|&s| self.owner[s] < 0 && self.state[s].load(Acquire) != PENDING)
        };
        let s = target?;
        if self.n < EXPERTS {
            let outstanding =
                self.traffic.issued - self.traffic.useful - self.traffic.late - self.traffic.wasted;
            if outstanding >= (self.staging_limit * self.slot) as u64 {
                return None;
            }
            self.speculative[e] = true;
            self.traffic.issued += self.slot as u64;
        }
        let old = self.owner[s];
        if old >= 0 {
            let ou = old as usize;
            if self.map[ou] == s as i32 {
                self.resolve_prediction(ou, EMPTY);
                self.map[ou] = -1;
            }
        }
        self.owner[s] = e as i32;
        self.map[e] = s as i32;
        self.stamp[s] = 0;
        self.state[s].store(PENDING, Release);
        let buf = self.slot_ptr(s);
        if residency::ENABLED {
            residency::access(geom, e, 0, 0, 8, 0);
        }
        Some(Req {
            class: ReqClass::Prefetch,
            fd,
            buf,
            len: geom.slot as u32,
            off: geom.base_off + (e * geom.slot) as u64,
            state: &self.state[s] as *const AtomicU8,
        })
    }

    /// Bounded warm-state promotion of super-hot prefill experts from CPU `Arena` slots
    /// `[hot_n..n)` into zero-copy `rpcmem` slots `[0..hot_n)`. Must be called only on `ith == 0`
    /// before thread barriers when no worker thread is reading this pool.
    #[expect(clippy::manual_is_multiple_of)]
    fn promote_hot_candidates(
        &mut self,
        resident_by_hotness: &[u32],
        buckets: &[Vec<(u32, u32)>],
        tmp: &mut Vec<u8>,
        max_swaps: usize,
    ) -> usize {
        if self.hot_n == 0 || max_swaps == 0 || resident_by_hotness.is_empty() {
            return 0;
        }
        self.hot_age_tick += 1;
        if self.hot_age_tick % HOT_SCORE_AGE_INTERVAL == 0 {
            for s in &mut self.hot_score {
                *s >>= 1;
            }
        }
        for &e in resident_by_hotness {
            let eu = e as usize;
            let n = buckets[eu].len() as u32;
            self.hot_score[eu] = self.hot_score[eu].saturating_add(n);
        }
        let mut in_top = [false; EXPERTS];
        let top_k = resident_by_hotness.len().min(self.hot_n);
        for &e in &resident_by_hotness[..top_k] {
            in_top[e as usize] = true;
        }

        let mut swaps = 0usize;
        for &e in &resident_by_hotness[..top_k] {
            if swaps >= max_swaps {
                break;
            }
            let eu = e as usize;
            let s_cur = self.map[eu];
            if s_cur < 0 || (s_cur as usize) < self.hot_n {
                continue;
            }
            let s_cpu = s_cur as usize;
            if self.state[s_cpu].load(Acquire) != READY {
                continue;
            }

            // Prefer an empty hot slot first (move without eviction).
            let mut empty_hot = None;
            for sh in 0..self.hot_n {
                if self.owner[sh] < 0 && self.state[sh].load(Acquire) != PENDING {
                    empty_hot = Some(sh);
                    break;
                }
            }
            if let Some(s_hot) = empty_hot {
                // SAFETY: both slots belong to this pool and no other thread touches `self` here.
                unsafe {
                    let p_hot = self.slot_ptr(s_hot);
                    std::ptr::copy_nonoverlapping(self.slot_ptr(s_cpu), p_hot, self.slot);
                    #[cfg(feature = "npu-prefill")]
                    Qwen4Experts::clean_moe_bank(p_hot, self.slot);
                }
                self.owner[s_hot] = e as i32;
                self.map[eu] = s_hot as i32;
                self.stamp[s_hot] = self.stamp[s_cpu];
                self.last[s_hot] = self.last[s_cpu];
                self.state[s_hot].store(READY, Release);
                self.owner[s_cpu] = -1;
                self.stamp[s_cpu] = 0;
                self.last[s_cpu] = 0;
                self.state[s_cpu].store(EMPTY, Release);
                if self.n == EXPERTS && s_cpu < self.alloc_cursor {
                    self.alloc_cursor = s_cpu;
                }
                swaps += 1;
                continue;
            }

            // Otherwise find the coldest READY hot slot not in this ubatch's top-hot_n.
            let mut victim_hot = None;
            let mut victim_key = (u32::MAX, u64::MAX);
            for sh in 0..self.hot_n {
                if self.state[sh].load(Acquire) != READY {
                    continue;
                }
                let old_e = self.owner[sh];
                if old_e < 0 {
                    continue;
                }
                let old_u = old_e as usize;
                if in_top[old_u] {
                    continue;
                }
                let key = (self.hot_score[old_u], self.last[sh]);
                if key < victim_key {
                    victim_key = key;
                    victim_hot = Some((sh, old_u));
                }
            }
            let Some((s_hot, vic_e)) = victim_hot else {
                continue;
            };
            // Hysteresis: promote only when candidate score strongly dominates victim.
            if self.hot_score[eu] < self.hot_score[vic_e].saturating_mul(2).max(16) {
                continue;
            }
            if tmp.len() < self.slot {
                tmp.resize(self.slot, 0);
            }
            // SAFETY: `s_hot` and `s_cpu` are distinct READY slots (`s_hot < hot_n <= s_cpu`).
            unsafe {
                let p_hot = self.slot_ptr(s_hot);
                let p_cpu = self.slot_ptr(s_cpu);
                std::ptr::copy_nonoverlapping(p_hot, tmp.as_mut_ptr(), self.slot);
                std::ptr::copy_nonoverlapping(p_cpu, p_hot, self.slot);
                #[cfg(feature = "npu-prefill")]
                Qwen4Experts::clean_moe_bank(p_hot, self.slot);
                std::ptr::copy_nonoverlapping(tmp.as_ptr(), p_cpu, self.slot);
            }
            self.owner[s_hot] = e as i32;
            self.owner[s_cpu] = vic_e as i32;
            self.map[eu] = s_hot as i32;
            self.map[vic_e] = s_cpu as i32;
            self.stamp.swap(s_hot, s_cpu);
            self.last.swap(s_hot, s_cpu);
            swaps += 1;
        }
        swaps
    }

    #[allow(clippy::too_many_arguments)]
    fn lookup(
        &mut self,
        e: usize,
        cur_stamp: u64,
        min_keep_stamp: u64,
        class: ReqClass,
        bypass: bool,
        count_lfu: bool,
        fd: i32,
        geom: &LayerGeom,
        io: &IoQueue,
    ) -> Entry {
        self.lookup_into(
            e,
            cur_stamp,
            min_keep_stamp,
            class,
            bypass,
            count_lfu,
            fd,
            geom,
            io,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[expect(clippy::manual_is_multiple_of, clippy::needless_range_loop)]
    fn lookup_into(
        &mut self,
        e: usize,
        cur_stamp: u64,
        min_keep_stamp: u64,
        class: ReqClass,
        bypass: bool,
        count_lfu: bool,
        fd: i32,
        geom: &LayerGeom,
        io: &IoQueue,
        batch_reqs: Option<&mut Vec<Req>>,
    ) -> Entry {
        let is_demand = class == ReqClass::Demand;
        if residency::ENABLED {
            let state =
                usize::try_from(self.map[e]).map_or(0, |s| match self.state[s].load(Acquire) {
                    READY => 1,
                    PENDING => 2,
                    _ => 3,
                });
            let flags = u8::from(is_demand) | (u8::from(bypass) << 1) | (u8::from(count_lfu) << 2);
            residency::access(geom, e, cur_stamp, min_keep_stamp, flags, state);
        }
        if is_demand && count_lfu && !bypass {
            self.tick += 1;
            self.cnt[e] = self.cnt[e].saturating_add(1);
            if self.tick % LFU_AGE == 0 {
                for c in &mut self.cnt {
                    *c >>= 1;
                }
            }
        } else if is_demand && bypass {
            self.tick += 1;
        }
        // Both scheduled waves contain known routed experts, even when
        // wave two uses the lower-priority Prefetch queue.
        if self.n < EXPERTS {
            self.traffic.demand += self.slot as u64;
        }
        let s_cur = self.map[e];
        if s_cur >= 0 {
            let s = s_cur as usize;
            self.stamp[s] = cur_stamp;
            if is_demand {
                self.last[s] = self.tick;
            }
            let st = self.state[s].load(Acquire);
            self.resolve_prediction(e, st);
            if st == READY {
                return self.make_entry(s);
            }
            if st == PENDING {
                if is_demand {
                    io.promote(&self.state[s] as *const AtomicU8);
                }
                return self.make_entry(s);
            }
            // FAILED or EMPTY: fall through to re-issue into same slot
            self.state[s].store(PENDING, Release);
            let buf = self.slot_ptr(s);
            let req = Req {
                class,
                fd,
                buf,
                len: geom.slot as u32,
                off: geom.base_off + (e * geom.slot) as u64,
                state: &self.state[s] as *const AtomicU8,
            };
            if let Some(reqs) = batch_reqs {
                reqs.push(req);
            } else {
                io.push(req);
            }
            return self.make_entry(s);
        }

        let verify = self.verify_stamp == Some(cur_stamp);
        let vaulted = self.vault.as_ref().is_some_and(|v| v.contains(e));
        // Fast direct-mapped slot when the entire layer fits in RAM (n == EXPERTS).
        // When `hot_n > 0`, allocate slots sequentially from 0 so the hottest cold-start experts
        // fill the zero-copy `rpcmem` tier `[0..hot_n)` first.
        let victim = if self.n == EXPERTS {
            if self.hot_n == 0 {
                e
            } else {
                while self.alloc_cursor < self.n && self.owner[self.alloc_cursor] >= 0 {
                    self.alloc_cursor += 1;
                }
                if self.alloc_cursor < self.n {
                    let v = self.alloc_cursor;
                    self.alloc_cursor += 1;
                    v
                } else {
                    self.owner
                        .iter()
                        .position(|&o| o < 0)
                        .expect("n == EXPERTS must always have a free slot for an absent expert")
                }
            }
        } else if self.main_n < self.n {
            // W-TinyLFU + Prefill-Bypass Ring:
            // 1. Always fill EMPTY Main slots first (cold start -> fills `[0..hot_n)` first).
            let mut empty_main = None;
            for s in 0..self.main_n {
                if self.owner[s] < 0 {
                    empty_main = Some(s);
                    break;
                }
            }
            if let Some(s) = empty_main {
                if bypass && self.cnt[e] == 0 {
                    self.cnt[e] = 1;
                }
                s
            } else {
                // Helper: find best evictable slot in [lo..hi), preferring CPU slots over hot
                // `rpcmem` slots on equal LFU counts.
                let hot_n = self.hot_n;
                let pick_range = |lo: usize, hi: usize, use_lfu: bool| -> Option<(usize, u32)> {
                    let mut best = None;
                    let mut best_key = (u32::MAX, u8::MAX, u64::MAX);
                    for s in lo..hi {
                        if self.owner[s] < 0 {
                            return Some((s, 0));
                        }
                        if self.stamp[s] >= min_keep_stamp {
                            continue;
                        }
                        if self.state[s].load(Acquire) == PENDING {
                            continue;
                        }
                        let old_e = self.owner[s] as usize;
                        let is_hot = u8::from(s < hot_n);
                        let key = if use_lfu {
                            (self.cnt[old_e], is_hot, self.last[s])
                        } else {
                            (0u32, is_hot, self.last[s])
                        };
                        if key < best_key {
                            best_key = key;
                            best = Some((s, self.cnt[old_e]));
                        }
                    }
                    best
                };

                if bypass || vaulted {
                    // Vault hits reuse the CPU window. For ordinary verify misses,
                    // let the frequency comparison below replace cold Main entries
                    // even on the first use, so repeated edits stay resident.
                    // Prefill bypass: stream misses through Window [main_n..n) without evicting Main hotset.
                    pick_range(self.main_n, self.n, verify)
                        .map(|(s, _)| s)
                        .or_else(|| {
                            // Wait for oldest un-protected Window slot before ever touching Main.
                            for s in self.main_n..self.n {
                                if self.stamp[s] < min_keep_stamp {
                                    while self.state[s].load(Acquire) == PENDING {
                                        std::hint::spin_loop();
                                    }
                                    return Some(s);
                                }
                            }
                            None
                        })
                        .or_else(|| pick_range(0, self.main_n, true).map(|(s, _)| s))
                        .unwrap_or_else(|| {
                            for s in 0..self.n {
                                if self.stamp[s] < min_keep_stamp {
                                    while self.state[s].load(Acquire) == PENDING {
                                        std::hint::spin_loop();
                                    }
                                    return s;
                                }
                            }
                            panic!(
                                "qwen4_experts: layer pool exhausted (n={}, min_keep_stamp={})",
                                self.n, min_keep_stamp
                            );
                        })
                } else {
                    // Decode / verify W-TinyLFU admission: admit into Main iff cnt[e] >= cnt[victim_main];
                    // otherwise place cold 1-hit wonders in Window [main_n..n) to protect hot Main residents.
                    let m_vic = pick_range(0, self.main_n, true);
                    let w_vic = pick_range(self.main_n, self.n, true);
                    match (m_vic, w_vic) {
                        (Some((ms, m_cnt)), Some((ws, _))) => {
                            if self.cnt[e] >= m_cnt {
                                ms
                            } else {
                                ws
                            }
                        }
                        (Some((ms, _)), None) => ms,
                        (None, Some((ws, _))) => ws,
                        (None, None) => {
                            let mut waited = None;
                            for s in 0..self.n {
                                if self.stamp[s] < min_keep_stamp {
                                    while self.state[s].load(Acquire) == PENDING {
                                        std::hint::spin_loop();
                                    }
                                    waited = Some(s);
                                    break;
                                }
                            }
                            waited.unwrap_or_else(|| {
                                panic!(
                                    "qwen4_experts: layer pool exhausted (n={}, min_keep_stamp={})",
                                    self.n, min_keep_stamp
                                )
                            })
                        }
                    }
                }
            }
        } else {
            // Tiny pool (< 48 slots): classic LFU + LRU across all slots
            let mut best = None;
            let mut best_key = (u32::MAX, u8::MAX, u64::MAX);
            for s in 0..self.n {
                if self.owner[s] < 0 {
                    best = Some(s);
                    break;
                }
                if self.stamp[s] >= min_keep_stamp {
                    continue;
                }
                if self.state[s].load(Acquire) == PENDING {
                    continue;
                }
                let old_e = self.owner[s] as usize;
                let key = (self.cnt[old_e], u8::from(s < self.hot_n), self.last[s]);
                if key < best_key {
                    best_key = key;
                    best = Some(s);
                }
            }
            best.unwrap_or_else(|| {
                for s in 0..self.n {
                    if self.stamp[s] < min_keep_stamp {
                        while self.state[s].load(Acquire) == PENDING {
                            std::hint::spin_loop();
                        }
                        return s;
                    }
                }
                panic!(
                    "qwen4_experts: layer pool exhausted (n={}, min_keep_stamp={})",
                    self.n, min_keep_stamp
                );
            })
        };

        let old = self.owner[victim];
        let buf = self.slot_ptr(victim);
        if old >= 0 {
            if victim >= self.hot_n && self.state[victim].load(Acquire) == READY {
                if let Some(v) = self.vault.as_mut().filter(|v| v.accepting(old as usize)) {
                    // SAFETY: the victim is a complete, unpinned CPU slot. No
                    // pending writer, and the vault owns disjoint storage.
                    v.save(old as usize, unsafe {
                        std::slice::from_raw_parts(buf, self.slot)
                    });
                }
            }
            self.resolve_prediction(old as usize, EMPTY);
            self.map[old as usize] = -1;
        }
        self.owner[victim] = e as i32;
        self.map[e] = victim as i32;
        self.stamp[victim] = cur_stamp;
        if is_demand {
            self.last[victim] = self.tick;
        }
        if let Some(v) = self.vault.as_ref().filter(|_| vaulted) {
            // SAFETY: same exclusive victim ownership as the IO submission
            // below. Publish only a complete slab, otherwise re-read it.
            if v.restore(e, unsafe { std::slice::from_raw_parts_mut(buf, self.slot) }) {
                #[cfg(feature = "npu-prefill")]
                if victim < self.hot_n {
                    // SAFETY: `buf` is an exclusively owned `hot_rpcmem` slot.
                    unsafe { Qwen4Experts::clean_moe_bank(buf, self.slot) };
                }
                self.state[victim].store(READY, Release);
                return self.make_entry(victim);
            }
        }
        self.state[victim].store(PENDING, Release);
        let req = Req {
            class,
            fd,
            buf,
            len: geom.slot as u32,
            off: geom.base_off + (e * geom.slot) as u64,
            state: &self.state[victim] as *const AtomicU8,
        };
        if let Some(reqs) = batch_reqs {
            reqs.push(req);
        } else {
            io.push(req);
        }
        self.make_entry(victim)
    }
}

/// Strictly-lossless history & cross-layer co-activation predictor for Layer `l+1` speculative
/// `ReqClass::Prefetch` during partial-residency (16 GiB) SSD-streaming decode and verify.
///
/// Combines two complementary low-overhead signals (~40 KiB total, L1/L2 resident):
/// 1. Cross-layer co-activation (`Layer l expert -> Layer l+1 expert` with hysteresis confidence):
///    predicts non-resident Layer `l+1` experts immediately from Layer `l`'s router output.
/// 2. Per-layer rolling recent-routed history (`SPEC_RECENT_RING = 16`): catches experts from
///    the previous 1-2 decode/verify steps that rotated out of Layer `l+1`'s Window ring.
///
/// Prefetch is strictly bounded by current-layer demand misses (demand-first), Window capacity,
/// and an adaptive hit-rate backoff guard so unpredictable routing wastes negligible NVMe IOPS.
struct SpecPrefetcher {
    recent: [[u16; SPEC_RECENT_RING]; LAYERS],
    recent_len: [u8; LAYERS],
    trans_target: Box<[[u16; EXPERTS]; LAYERS]>,
    trans_conf: Box<[[u8; EXPERTS]; LAYERS]>,
    prev_layer: usize,
    prev_layer_experts: [u16; TOP_K],
    prev_layer_len: u8,
    pending_layer: usize,
    pending_experts: [u16; MAX_SPEC_PREFETCH_VERIFY],
    pending_len: u8,
    issued: u64,
    hits: u64,
    win_issued: u32,
    win_hits: u32,
    backoff_countdown: u16,
}

impl SpecPrefetcher {
    fn new() -> Self {
        Self {
            recent: [[0u16; SPEC_RECENT_RING]; LAYERS],
            recent_len: [0u8; LAYERS],
            trans_target: Box::new([[0u16; EXPERTS]; LAYERS]),
            trans_conf: Box::new([[0u8; EXPERTS]; LAYERS]),
            prev_layer: usize::MAX,
            prev_layer_experts: [0u16; TOP_K],
            prev_layer_len: 0,
            pending_layer: usize::MAX,
            pending_experts: [0u16; MAX_SPEC_PREFETCH_VERIFY],
            pending_len: 0,
            issued: 0,
            hits: 0,
            win_issued: 0,
            win_hits: 0,
            backoff_countdown: 0,
        }
    }

    fn reset_pending(&mut self) {
        self.prev_layer = usize::MAX;
        self.prev_layer_len = 0;
        self.pending_layer = usize::MAX;
        self.pending_len = 0;
    }

    fn record_recent(&mut self, l: usize, routed: &[u16]) {
        if l >= LAYERS || routed.is_empty() {
            return;
        }
        let mut next = [0u16; SPEC_RECENT_RING];
        let mut len = 0usize;
        for &e in routed {
            if (e as usize) >= EXPERTS {
                continue;
            }
            if !next[..len].contains(&e) {
                next[len] = e;
                len += 1;
                if len == SPEC_RECENT_RING {
                    break;
                }
            }
        }
        let old_len = self.recent_len[l] as usize;
        for &e in &self.recent[l][..old_len] {
            if len == SPEC_RECENT_RING {
                break;
            }
            if !next[..len].contains(&e) {
                next[len] = e;
                len += 1;
            }
        }
        self.recent[l] = next;
        self.recent_len[l] = len as u8;
    }

    fn budget_for_layer(
        &mut self,
        nt_eff: usize,
        cur_misses: usize,
        next_pool: &LayerPool,
    ) -> usize {
        if next_pool.all_warm {
            return 0;
        }
        // At high partial residency (>= 180/256 experts/layer) on Snapdragon, speculative
        // P1 NVMe prefetches are mostly unused (~69% waste) and stall demand misses on the
        // single background I/O worker.
        if sched::calibrated_x_plus() && next_pool.n >= 180 && next_pool.n < EXPERTS {
            return 0;
        }
        let mut budget = if next_pool.n == EXPERTS {
            if cur_misses >= 6 {
                0
            } else if cur_misses >= 3 {
                2
            } else if nt_eff == 1 {
                MAX_SPEC_PREFETCH_DECODE
            } else {
                MAX_SPEC_PREFETCH_VERIFY
            }
        } else if next_pool.main_n < next_pool.n {
            let base = if nt_eff == 1 {
                if cur_misses >= 6 {
                    0
                } else if cur_misses >= 4 {
                    2
                } else {
                    MAX_SPEC_PREFETCH_DECODE
                }
            } else if cur_misses >= 16 {
                0
            } else if cur_misses >= 8 {
                2
            } else {
                MAX_SPEC_PREFETCH_VERIFY
            };
            let win_cap = (next_pool.window_slots() / 2).clamp(1, MAX_SPEC_PREFETCH_VERIFY);
            base.min(win_cap)
        } else {
            if cur_misses >= 4 {
                0
            } else {
                2
            }
        };
        if self.backoff_countdown > 0 {
            self.backoff_countdown -= 1;
            budget = budget.min(1);
        }
        budget
    }

    /// Observe Layer `l`'s routed experts (updating hit telemetry, cross-layer co-activation, and
    /// recent history), then enqueue up to `budget` strictly non-resident, LFU-safe
    /// `ReqClass::Prefetch` reads for Layer `l+1` into `out_reqs`.
    ///
    /// `cold_targets` lists routed experts at Layer `l` that were outside `Main` (misses or Window
    /// hits) so the transition table prioritizes predicting actual NVMe-miss candidates rather than
    /// always-resident hot Main experts.
    #[allow(clippy::too_many_arguments)]
    fn observe_and_prefetch(
        &mut self,
        l: usize,
        nt_eff: usize,
        cur_misses: usize,
        anchor: &[u16],
        routed_all: &[u16],
        cold_targets: &[u16],
        next_pool: Option<&mut LayerPool>,
        fd: i32,
        next_geom: Option<&LayerGeom>,
        out_reqs: &mut Vec<Req>,
    ) -> usize {
        // 1. Credit any speculative prefetches that were issued for Layer `l` at Layer `l-1`.
        if self.pending_layer == l && self.pending_len > 0 {
            let mut h = 0u32;
            for &pe in &self.pending_experts[..self.pending_len as usize] {
                if routed_all.contains(&pe) {
                    h += 1;
                }
            }
            self.hits += h as u64;
            self.win_hits = self.win_hits.saturating_add(h);
            self.pending_layer = usize::MAX;
            self.pending_len = 0;
            if self.win_issued >= 64 {
                if self.win_hits.saturating_mul(100) < self.win_issued.saturating_mul(12) {
                    self.backoff_countdown = 16;
                }
                self.win_issued >>= 1;
                self.win_hits >>= 1;
            }
        }

        // 2. Update cross-layer transition table `(l - 1, e_prev) -> e_cur`, prioritizing
        //    non-Main `cold_targets` so table capacity focuses on predicting real SSD misses.
        let learn_targets = if !cold_targets.is_empty() {
            cold_targets
        } else {
            anchor
        };
        if l > 0 && self.prev_layer == l - 1 && !learn_targets.is_empty() {
            let pl = l - 1;
            let plen = self.prev_layer_len as usize;
            for i in 0..plen {
                let ep = self.prev_layer_experts[i] as usize;
                if ep >= EXPERTS {
                    continue;
                }
                let cur_t = self.trans_target[pl][ep];
                let conf = self.trans_conf[pl][ep];
                if conf > 0 && routed_all.contains(&cur_t) {
                    self.trans_conf[pl][ep] = conf.saturating_add(2).min(32);
                } else if conf > 1 {
                    self.trans_conf[pl][ep] = conf - 1;
                } else {
                    self.trans_target[pl][ep] = learn_targets[i % learn_targets.len()];
                    self.trans_conf[pl][ep] = 1;
                }
            }
        }

        // 3. Update rolling recent history for Layer `l` and save anchors for Layer `l + 1`.
        self.record_recent(l, routed_all);
        self.prev_layer = l;
        let alen = anchor.len().min(TOP_K);
        self.prev_layer_experts[..alen].copy_from_slice(&anchor[..alen]);
        self.prev_layer_len = alen as u8;

        // 4. Predict & prefetch non-resident candidates for Layer `l + 1`.
        let (Some(np), Some(ng)) = (next_pool, next_geom) else {
            return 0;
        };
        let next_l = l + 1;
        if next_l >= LAYERS || !np.predict {
            return 0;
        }
        let in_backoff = self.backoff_countdown > 0;
        let budget = self
            .budget_for_layer(nt_eff, cur_misses, np)
            .min(np.staging_limit);
        if budget == 0 {
            return 0;
        }

        // Gather deduplicated non-resident candidates in priority order:
        //   P1: High-confidence cross-layer co-activations (`conf >= 2`, strongest first)
        //   P2: Topic-specific cold-expert cross-layer co-activations (`conf == 1`, sharper than
        //       ubiquitous hot experts that fire on every token)
        //   P3: Rolling recent history of Layer `l+1` (evicted Window experts from prior steps)
        //   P4: Remaining 1-hit anchor co-activations (`conf == 1`) when not in backoff
        let mut cands = [0u16; MAX_SPEC_PREFETCH_VERIFY];
        let mut n_cands = 0usize;
        let try_add = |cand: u16, cands: &mut [u16; MAX_SPEC_PREFETCH_VERIFY], n: &mut usize| {
            let cu = cand as usize;
            if *n >= budget || cu >= EXPERTS || np.map[cu] >= 0 {
                return;
            }
            if !cands[..*n].contains(&cand) {
                cands[*n] = cand;
                *n += 1;
            }
        };

        // P1: Cross-layer transitions with conf >= 2, sorted descending by confidence.
        let mut hi_trans = [(0u8, 0u16); TOP_K];
        let mut n_hi = 0usize;
        for &ea in &anchor[..alen] {
            let eu = ea as usize;
            if eu >= EXPERTS {
                continue;
            }
            let conf = self.trans_conf[l][eu];
            if conf >= 2 {
                hi_trans[n_hi] = (conf, self.trans_target[l][eu]);
                n_hi += 1;
            }
        }
        hi_trans[..n_hi].sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for &(_, target) in &hi_trans[..n_hi] {
            try_add(target, &mut cands, &mut n_cands);
        }

        // P2: 1-hit transitions keyed by topic-specific cold experts (`cold_targets`).
        // On high-residency Snapdragon hosts (quota >= 160), avoid clogging the single NVMe
        // io_uring worker with low-confidence 1-hit / recent speculative reads (>70% waste).
        let skip_low_conf_spec = sched::calibrated_x_plus() && np.n >= 160;
        let mut cold_trans_hits = 0usize;
        if !skip_low_conf_spec && !in_backoff && n_cands < budget {
            for &ec in cold_targets {
                let eu = ec as usize;
                if eu >= EXPERTS {
                    continue;
                }
                if self.trans_conf[l][eu] == 1 {
                    cold_trans_hits += 1;
                    try_add(self.trans_target[l][eu], &mut cands, &mut n_cands);
                }
            }
        }

        // P3: Recent history at Layer `l+1` — only for multi-token verify batches (where step
        // s-1's experts rotated out of Window) or when cross-layer transitions had zero signal
        // yet (cold start), so we never backfill high-confidence decode hits with stale tokens.
        if !skip_low_conf_spec
            && !in_backoff
            && n_cands < budget
            && (nt_eff >= 2 || (n_hi == 0 && cold_trans_hits == 0))
        {
            let rlen = (self.recent_len[next_l] as usize).min(TOP_K);
            for &re in &self.recent[next_l][..rlen] {
                try_add(re, &mut cands, &mut n_cands);
            }
        }

        // P4: Remaining 1-hit anchor transitions (`conf == 1`) only when no stronger signal fired.
        if !skip_low_conf_spec
            && !in_backoff
            && n_cands < budget
            && n_hi == 0
            && cold_trans_hits == 0
        {
            for &ea in &anchor[..alen] {
                let eu = ea as usize;
                if eu >= EXPERTS {
                    continue;
                }
                if self.trans_conf[l][eu] == 1 {
                    try_add(self.trans_target[l][eu], &mut cands, &mut n_cands);
                }
            }
        }

        if n_cands == 0 {
            return 0;
        }
        // Sort ascending by expert ID (sidecar file offset) for sequential NVMe prefetch order.
        cands[..n_cands].sort_unstable();

        let mut queued = 0usize;
        for &cand in &cands[..n_cands] {
            if np.try_speculative_prefetch(cand as usize, fd, ng, out_reqs) {
                self.pending_experts[queued] = cand;
                queued += 1;
            }
        }
        if queued > 0 {
            self.pending_layer = next_l;
            self.pending_len = queued as u8;
            self.issued += queued as u64;
            self.win_issued = self.win_issued.saturating_add(queued as u32);
        }
        queued
    }
}

#[derive(Default)]
#[repr(align(128))]
struct Line<T>(T);
impl<T> std::ops::Deref for Line<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

#[derive(Default)]
struct SpinBarrier {
    count: Line<AtomicU32>,
    gen: Line<AtomicU32>,
    #[cfg(target_os = "linux")]
    waiters: Line<AtomicU32>,
}
#[test]
fn expert_barrier_wrap_and_park() {
    let barrier = SpinBarrier::default();
    barrier.gen.store(u32::MAX - 1, Relaxed);
    let slots: [AtomicU32; 11] = Default::default();
    for nth in [11, 10, 11] {
        std::thread::scope(|scope| {
            for tid in 0..nth {
                let (b, slots) = (&barrier, &slots);
                scope.spawn(move || {
                    for round in 1..=128 {
                        slots[tid].store(round, Relaxed);
                        b.wait_park(nth, 0);
                        let published = slots[..nth].iter().all(|s| s.load(Relaxed) == round);
                        b.wait(nth);
                        assert!(published);
                    }
                });
            }
        });
        #[cfg(target_os = "linux")]
        assert_eq!(barrier.waiters.load(Relaxed), 0);
    }
}

impl SpinBarrier {
    #[inline]
    fn finish_arrive(&self, g: u32) {
        self.count.store(0, Relaxed);
        self.gen.store(g.wrapping_add(1), SeqCst);
        #[cfg(target_os = "linux")]
        if self.waiters.load(SeqCst) > 0 {
            // SAFETY: `self.gen.0` is a valid, aligned `u32` owned by `&self`.
            unsafe {
                libc::syscall(
                    libc::SYS_futex,
                    &self.gen.0 as *const AtomicU32,
                    libc::FUTEX_WAKE | libc::FUTEX_PRIVATE_FLAG,
                    i32::MAX,
                    std::ptr::null::<libc::timespec>(),
                    std::ptr::null::<u32>(),
                    0i32,
                );
            }
        }
    }

    #[inline]
    fn wait_park(&self, nth: usize, spin_cap: u32) {
        if nth <= 1 {
            return;
        }
        let g = self.gen.load(Acquire);
        if self.count.fetch_add(1, AcqRel) as usize + 1 == nth {
            self.finish_arrive(g);
        } else {
            let mut spins = 0u32;
            while self.gen.load(Acquire) == g {
                if spins < spin_cap {
                    spins += 1;
                    std::hint::spin_loop();
                } else {
                    #[cfg(target_os = "linux")]
                    {
                        self.waiters.fetch_add(1, SeqCst);
                        if self.gen.load(SeqCst) == g {
                            // SAFETY: `self.gen.0` is a valid, aligned `u32`; wakes on `FUTEX_WAKE_PRIVATE`.
                            unsafe {
                                libc::syscall(
                                    libc::SYS_futex,
                                    &self.gen.0 as *const AtomicU32,
                                    libc::FUTEX_WAIT | libc::FUTEX_PRIVATE_FLAG,
                                    g,
                                    std::ptr::null::<libc::timespec>(),
                                    std::ptr::null::<u32>(),
                                    0i32,
                                );
                            }
                        }
                        self.waiters.fetch_sub(1, Relaxed);
                    }
                    #[cfg(not(target_os = "linux"))]
                    {
                        if spins < spin_cap.saturating_add(2048) {
                            spins += 1;
                            std::thread::yield_now();
                        } else {
                            std::thread::sleep(std::time::Duration::from_micros(20));
                        }
                    }
                }
            }
        }
    }

    #[inline]
    fn wait(&self, nth: usize) {
        static SPINS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        let spins = *SPINS.get_or_init(|| {
            let default_spins = if sched::calibrated_x_plus() {
                65_536
            } else {
                2048
            };
            std::env::var("OXE_QWEN4_SPINS")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&v| v <= 65_536)
                .unwrap_or(default_spins)
        });
        self.wait_park(nth, spins);
    }
}

struct Shared {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    metal_done: bool,
    stamp: u64,
    // Per-token decode / verify (T <= 16)
    dec_entries: Vec<Entry>, // [T * TOP_K]
    substitutes: Vec<(usize, usize, usize)>,
    dec_order: [u8; TOP_K], // resident-first slot ordering for T == 1 work-stealing
    dec_active: usize,      // active (non-pruned) expert slot count for T == 1
    dec_all_ready: bool,    // true when all active slots of T == 1 are already READY
    dec_ids: Vec<i32>,      // [T * TOP_K]
    dec_xq: Vec<u8>,        // [T * q8k(N_EMBD)]
    // Fast load-balanced T == 1 decode scratch inside FG_EXP_BATCH
    t1_gate: Vec<f32>, // [TOP_K * FF_EXP]
    t1_up: Vec<f32>,   // [TOP_K * FF_EXP]
    t1_aq: Vec<u8>,    // [TOP_K * q8k(FF_EXP)]
    // Batched prefill / unified MoE (FG_EXP_BATCH) — all pre-allocated & reused (zero heap allocs/call)
    b_xq: Vec<u8>,                   // [T * q8k(N_EMBD)]
    b_buckets: Vec<Vec<(u32, u32)>>, // [EXPERTS] reusable buckets
    b_first_seen: Vec<u32>,
    b_resident: Vec<u32>,
    b_missing: Vec<u32>,
    b_experts: Vec<u32>,           // ordered distinct experts for this layer
    b_pairs: Vec<Vec<(u32, u32)>>, // per expert index in b_experts: Vec<(token, slot)>
    // A single expert can have both HMX and CPU rows when coalescing
    // multiple legacy strips. CPU pairs remain indexed by expert ID.
    lm_cpu: Vec<Vec<(u32, u32)>>,
    lm_cuts: Vec<usize>,
    b_work: Vec<(u16, u16, u16)>, // (local_idx, p0, p1) LPT work slices for all-resident wave 0
    b_wave_entries: [Vec<Entry>; 2], // entries for wave w at [w % 2]
    b_wave_bounds: Vec<(usize, usize)>, // (start, end) into b_experts per wave
    b_n_waves: usize,
    b_grouped: bool,
    #[cfg_attr(not(feature = "npu-prefill"), allow(dead_code))]
    b_global_hmx: usize,
    b_wave_stamp: [u64; 2],
    b_bypass: bool,
    b_w0_all_ready: bool,
    b_next_idx: AtomicUsize,
    b_next_dn: AtomicUsize,
    b_claimed: Vec<AtomicU8>, // [EXPERTS] ready-first claim bitmap for prefill waves
    b_io_reqs: Vec<Req>,      // reusable batch buffer for single-lock IoQueue::push_batch
    // Overlap handshake when FG_EXP_FETCH runs ahead of shexp + FG_EXP_BATCH (shexp_first)
    fetched_layer: usize,
    fetched_nt: usize,
    fetched_stamp: u64,
    // Single-slot scratch buffer for bounded hot-tier swap promotion (empty when hot_n == 0).
    promote_tmp: Vec<u8>,
    // Lossless history & cross-layer co-activation predictor for Layer l+1 speculative prefetch.
    spec_prefetch: SpecPrefetcher,
    // Schedule-inversion handshake: set by FG_EXP_BATCH_PREP_STEAL so FG_EXP_BATCH_LAUNCH skips Step 0 + b_xq.
    b_prep_layer: usize,
    b_prep_nt: usize,
    // v0.5.19 `:turbo` Skip-Token MoE reusable per-microbatch buffers (zero allocs after warmup).
    b_skip_mask: Vec<u8>,
    b_skip_scores: Vec<f32>,
    b_skip_ranked: Vec<(f32, usize)>,
    b_skip_active: bool,
    b_skip_zeroed: bool,
    b_skip_gen: u64,
    b_layer_pos_off: [usize; LAYERS],
    // Ordered 2-bank ping-pong HMX MoE waves over the deterministic top-pair prefix.
    #[cfg(feature = "npu-prefill")]
    moe_waves: Vec<MoeWave>,
    #[cfg(feature = "npu-prefill")]
    npu_moe_staging: Option<crate::npu_prefill::MoeStaging>,
    /// True when active HMX MoE waves use Wave 9 `OXN_MOE_F_GATHER_ROWS` (shared row-major fp16 X).
    #[cfg(feature = "npu-prefill")]
    moe_gather_rows: bool,
    /// Latched true if any token row overflows fp16 or is non-finite during `pack_moe_x_rowmajor_row`.
    #[cfg(feature = "npu-prefill")]
    moe_x_failed: AtomicBool,
    /// Per-session cold-expert tag cache for `MoeStaging.w` (reuses staged cold experts across
    /// DualPipe `uA` -> `uB` microbatches on the same layer with zero redundant `rpcmem` copies).
    #[cfg(feature = "npu-prefill")]
    moe_w_caches: Mutex<Vec<MoeWBankCache>>,
    /// Per-layer dedicated zero-copy `rpcmem` hot-expert slabs for Wave 12 `OXN_MOE_W_W4A8`
    /// (empty when `OXN_W4A8_MOE=off` or `CAP_W4A8_MOE` is absent).
    #[cfg(feature = "npu-prefill")]
    w4a8_hot: Mutex<Vec<W4a8LayerHotCache>>,
    /// RAM-headroom-bounded on-demand host cache of packed `OXN_MOE_W_W4A8` experts (`None` when
    /// `OXN_W4A8_MOE=off`, `OXE_W4A8_HOST_BANK_MB=0`, or insufficient RAM above OS floor).
    #[cfg(feature = "npu-prefill")]
    w4a8_host_bank: Mutex<Option<W4a8HostBank>>,
}

#[derive(Default)]
struct ThreadScratch {
    // Match the expert record: each lane has FF_EXP gate rows then FF_EXP up rows.
    gate_up: Vec<f32>,
    act: Vec<f32>,
    aq: Vec<u8>,
    xc: Vec<i8>,
    xd: Vec<f32>,
    pf_scratch: Vec<u32>,
    act_ptrs: Vec<*const u8>,
    gate_ptrs: Vec<*mut f32>,
    up_ptrs: Vec<*mut f32>,
    down_out_ptrs: Vec<*mut f32>,
    sp: Vec<*mut f32>,
}

impl ThreadScratch {
    fn ensure_rows(&mut self, np: usize, aq_rb: usize) {
        if self.gate_up.len() < np * 2 * FF_EXP {
            self.gate_up.resize(np * 2 * FF_EXP, 0.);
            self.act.resize(FF_EXP, 0.);
        }
        self.gate_ptrs.clear();
        self.up_ptrs.clear();
        for pair in self
            .gate_up
            .as_chunks_mut::<{ 2 * FF_EXP }>()
            .0
            .iter_mut()
            .take(np)
        {
            let gate = pair.as_mut_ptr();
            self.gate_ptrs.push(gate);
            self.up_ptrs.push(gate.wrapping_add(FF_EXP));
        }
        // A later layer may switch Q8_0 to Q8_K without adding any rows.
        if self.aq.len() < np * aq_rb {
            self.aq.resize(np * aq_rb, 0);
        }
    }
}

#[inline]
unsafe fn touch_slot_pages(buf: *mut u8, len: usize) {
    let mut off = 0usize;
    while off < len {
        std::ptr::write_volatile(buf.add(off), 0);
        off += 4096;
    }
}

/// Outcome of one preemptible `Qwen4Experts::warm_step()` micro-step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarmStepStatus {
    /// Queued `n` low-priority `io_uring` Prefetch reads (after pre-touching CPU-arena pages).
    Issued(usize),
    /// All target slots are already mapped; waiting for in-flight `io_uring` completions.
    WaitingIo,
    /// Yielded immediately because an inference call set a pause or teardown began.
    Yielded,
    /// Every layer reached full resident warmth (`pool.all_warm` or full Main LFU residency).
    Complete,
}

/// Only atomics escape the pool owner. Status readers never borrow the
/// mutable LFU maps, wait for prewarming or interrupt the graph.
#[derive(Default)]
pub struct ExpertMonitor {
    layers: Vec<LayerReadings>,
    w4a8: AtomicU64,
}

struct LayerReadings {
    slots: Arc<[AtomicU8]>,
    warm: Arc<AtomicBool>,
}

impl ExpertMonitor {
    fn new(pools: &[LayerPool]) -> Self {
        Self {
            layers: pools
                .iter()
                .map(|p| LayerReadings {
                    slots: p.state.clone(),
                    warm: p.warm_latch.clone(),
                })
                .collect(),
            ..Default::default()
        }
    }

    /// Minimum READY slots per layer and number of latched all-warm layers.
    pub fn residency(&self) -> (usize, usize, usize) {
        let mut warm = 0;
        let resident = self
            .layers
            .iter()
            .map(|layer| {
                let ready = layer
                    .slots
                    .iter()
                    .filter(|s| s.load(Acquire) == READY)
                    .count();
                warm += usize::from(ready == EXPERTS && layer.warm.load(Acquire));
                ready
            })
            .min()
            .unwrap_or(0);
        (resident, warm, self.layers.len())
    }

    /// Distinct layers with a successful routed W4A8 wave since load.
    pub fn w4a8_layers(&self) -> usize {
        self.w4a8.load(Relaxed).count_ones() as usize
    }
}

pub(crate) struct PrewarmCtl {
    monitor: Arc<ExpertMonitor>,
    #[cfg(target_os = "linux")]
    collapse: Mutex<Option<sched::thp::Worker>>,
    #[cfg(target_os = "linux")]
    streamed_x_plus: bool,
    pauses: AtomicUsize,
    stop: AtomicBool,
    in_step: AtomicBool,
    done: AtomicBool,
    // Unlike done (also set when parked after idle eviction), all slots are READY.
    resident_ready: AtomicBool,
    lock: Mutex<()>,
    wake_mu: Mutex<bool>,
    wake_cv: Condvar,
    priority: Mutex<VecDeque<(u16, u16)>>,
    layer_cursor: AtomicUsize,
}

impl PrewarmCtl {
    fn new() -> Self {
        Self {
            #[cfg(target_os = "linux")]
            collapse: Mutex::new(None),
            #[cfg(target_os = "linux")]
            streamed_x_plus: false,
            monitor: Arc::default(),
            pauses: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            in_step: AtomicBool::new(false),
            done: AtomicBool::new(false),
            resident_ready: AtomicBool::new(false),
            lock: Mutex::new(()),
            wake_mu: Mutex::new(false),
            wake_cv: Condvar::new(),
            priority: Mutex::new(VecDeque::new()),
            layer_cursor: AtomicUsize::new(0),
        }
    }

    // Raw graph verification and the server request can nest. Only the
    // outermost guard may let the background thread mutate the pools again.
    fn pause(self: &Arc<Self>) -> PrewarmPauseGuard {
        self.pauses.fetch_add(1, SeqCst);
        if self.in_step.load(SeqCst) || !self.done.load(Acquire) {
            let _g = self.lock.lock().unwrap();
        }
        PrewarmPauseGuard {
            ctl: Arc::clone(self),
        }
    }

    fn pause_for_verify(self: &Arc<Self>) -> Option<PrewarmPauseGuard> {
        // A completed worker stays parked until the engine explicitly restarts it.
        if self.done.load(Acquire) && !self.in_step.load(SeqCst) {
            return None;
        }
        Some(self.pause())
    }

    fn wake(&self) {
        let mut flag = self.wake_mu.lock().unwrap();
        *flag = true;
        self.wake_cv.notify_all();
    }
}

#[test]
fn verify_topk_nests_pause_and_waits_for_active_fill() {
    let ctl = Arc::new(PrewarmCtl::new());
    let outer = ctl.pause();
    let fill = ctl.lock.lock().unwrap();
    let worker = Arc::clone(&ctl);
    let join = std::thread::spawn(move || crate::graph::verify_topk_invalid_shape(worker));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while ctl.pauses.load(SeqCst) == 1
        && !join.is_finished()
        && std::time::Instant::now() < deadline
    {
        std::thread::yield_now();
    }
    let nested = ctl.pauses.load(SeqCst);
    drop(fill);
    join.join().unwrap();
    assert_eq!(nested, 2);
    assert_eq!(ctl.pauses.load(SeqCst), 1);
    drop(outer);
    assert_eq!(ctl.pauses.load(SeqCst), 0);
}

/// RAII guard pausing background pre-warm for the duration of an inference or mutation call.
/// Holds an `Arc<PrewarmCtl>` so callers do not keep `&Qwen4Experts` borrowed across `&mut self`.
pub struct PrewarmPauseGuard {
    ctl: Arc<PrewarmCtl>,
}

impl Drop for PrewarmPauseGuard {
    fn drop(&mut self) {
        if self.ctl.pauses.fetch_sub(1, SeqCst) != 1 {
            return;
        }
        if !self.ctl.done.load(Acquire) && !self.ctl.stop.load(Acquire) {
            self.ctl.wake();
        }
    }
}
/// Only complete top-8 rows from all four early routers are usable.
pub type VerifyRoutes = [Option<[[u8; 8]; 4]>; 16];

#[derive(Default)]
struct RouteRows {
    ids: [[[u8; 8]; 4]; 16],
    masks: [[u8; 4]; 16],
}

#[derive(Default)]
struct RouteCapture {
    rendezvous: std::sync::atomic::AtomicBool,
    totals: [AtomicU64; 5],
    enabled: std::sync::atomic::AtomicBool,
    rows: std::sync::Mutex<RouteRows>,
}

/// Disarm even if graph verification or KV commit fails.
pub struct RouteGuard<'a>(&'a RouteCapture);

impl Drop for RouteGuard<'_> {
    fn drop(&mut self) {
        self.0.enabled.store(false, Relaxed);
    }
}

impl RouteGuard<'_> {
    pub fn finish(self) -> VerifyRoutes {
        let rows = self.0.rows.lock().unwrap();
        std::array::from_fn(|i| (rows.masks[i] == [255; 4]).then_some(rows.ids[i]))
    }
}

/// Scope expert ordering to a packed strict multi-chat call. The scheduler
/// serializes calls sharing this expert arena, including early error exits.
pub struct RendezvousGuard<'a>(&'a RouteCapture);
impl Drop for RendezvousGuard<'_> {
    fn drop(&mut self) {
        self.0.rendezvous.store(false, Release);
    }
}

impl RouteCapture {
    fn rendezvous(&self, ids: &mut [u32], rows: usize, bytes: usize, single_wave: bool) {
        if !self.rendezvous.load(Acquire) {
            return;
        }
        // Preserve the resident/cold boundary for oversized streaming waves.
        if single_wave {
            ids.sort_unstable();
        }
        let reused = (rows * TOP_K).saturating_sub(ids.len());
        for (counter, value) in self
            .totals
            .iter()
            .zip([1, rows, ids.len(), reused, reused * bytes])
        {
            counter.fetch_add(value as u64, Relaxed);
        }
    }
}

impl RouteCapture {
    fn observe(&self, layer: usize, ids: impl Iterator<Item = (usize, usize, usize)>) {
        if !matches!(layer, 1 | 3 | 5 | 7) || !self.enabled.load(Relaxed) {
            return;
        }
        let mut rows = self.rows.lock().unwrap();
        for (lane, slot, id) in ids {
            if lane < 16 && slot < 8 && id < 256 {
                rows.ids[lane][layer / 2][slot] = id as u8;
                rows.masks[lane][layer / 2] |= 1 << slot;
            }
        }
    }
}

pub struct Qwen4Experts {
    attn: attn::Planner,
    stq: crate::stq::Sidecar,
    lowrank: Option<crate::lowrank_experts::Bank>,
    geom: Vec<LayerGeom>,
    pools: UnsafeCell<Vec<LayerPool>>,
    _arena: Option<Arena>,
    sidecar_fd: i32,
    io: Arc<IoQueue>,
    io_thread: Option<std::thread::JoinHandle<()>>,
    prewarm: Arc<PrewarmCtl>,
    prewarm_thread: Option<std::thread::JoinHandle<()>>,
    sh: UnsafeCell<Shared>,
    #[cfg(feature = "npu-prefill")]
    layer_w4a8: [bool; LAYERS],
    #[cfg(feature = "npu-prefill")]
    allow_routed_w4a8: AtomicBool,
    /// Fixed cacheline-stable Q8_K input activation buffer for small verify batches (`nt <= 16`),
    /// allowing all worker threads to quantize input tokens in parallel with Thread 0's bucket
    /// planning before the existing single barrier (zero extra barriers, zero aliasing with `sh`).
    dec_verify_xq: UnsafeCell<[[u8; 8 * 292]; MAX_DECODE_TOKENS]>,
    scratch: Vec<Line<UnsafeCell<ThreadScratch>>>,
    barrier: SpinBarrier,
    #[cfg(feature = "npu-prefill")]
    npu: Option<*const crate::npu_prefill::Qwen4NpuPrefill>,
    verify_active_lanes: *mut std::sync::atomic::AtomicI32,
    verify_drop_layer: *mut std::sync::atomic::AtomicI32,
    route_forest: bool,
    verify_lane_surv: *const f32,
    verify_drop_enabled: *const u8,
    routes: RouteCapture,
    verify_unique_experts_sum: AtomicU64,
    verify_unique_experts_layers: AtomicU64,
    /// Minimum resident slots across layers, for verify-cap and full-residency checks.
    pub quota_per_layer: usize,
    pub hot_slots_per_layer: usize,
    pub hot_tier_bytes: usize,
    pub total_sidecar_bytes: u64,
    pub cache_bytes: usize,
}

unsafe impl Send for Qwen4Experts {}
unsafe impl Sync for Qwen4Experts {}

impl Drop for Qwen4Experts {
    fn drop(&mut self) {
        self.stop_prewarm();
        self.io.stop();
        residency::finish();
        if let Some(h) = self.io_thread.take() {
            let _ = h.join();
        }
        if self.routes.totals[0].load(Relaxed) != 0 {
            eprintln!("qwen4-r4: {}", self.rendezvous_stats());
        }
        let stats = self.attn_prefetch_stats();
        if stats.attn_prefetch_layers != 0 {
            eprintln!("qwen4-r4: attn_prefetch_layers={} attn_prefetch_submitted={} attn_prefetch_hits={}",
                stats.attn_prefetch_layers, stats.attn_prefetch_submitted, stats.attn_prefetch_hits);
        }
        let mut total = PrefetchBytes::default();
        for p in self.pools.get_mut() {
            let t = &p.traffic;
            total.demand += t.demand;
            total.issued += t.issued;
            total.useful += t.useful;
            total.late += t.late;
            // Unclaimed predictions are discarded on shutdown.
            total.wasted +=
                t.wasted + p.speculative.iter().filter(|&&b| b).count() as u64 * p.slot as u64;
        }
        if total.demand > 0 {
            eprintln!(
                "qwen4-r4: streaming bytes demand={} speculative={} useful={} late={} wasted={}",
                total.demand, total.issued, total.useful, total.late, total.wasted
            );
        }
        // SAFETY: owned fd opened by open_direct / File::open.
        unsafe { libc::close(self.sidecar_fd) };
    }
}

fn sidecar_path_for<T>(
    model_path: &Path,
    total: u64,
    validate: impl Fn(&Path) -> Option<T>,
) -> Result<(PathBuf, Option<T>), String> {
    let stem = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("qwen4");
    let fname = format!("{stem}.experts-r4.bin");
    let local = model_path.with_file_name(&fname);
    let cache_root = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".cache"));
    let cached = cache_root.join("oxe/qwen4-r4").join(fname);
    // Reuse a validated sidecar even on a full or read-only volume.
    for path in [&local, &cached] {
        if let Some(file) = validate(path) {
            return Ok((path.clone(), Some(file)));
        }
    }
    for path in [local, cached] {
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        if std::fs::create_dir_all(dir).is_err()
            || rustix::fs::access(dir, rustix::fs::Access::WRITE_OK).is_err()
        {
            continue;
        }
        // Leave room for filesystem metadata and the manifest.
        if rustix::fs::statvfs(dir).is_ok_and(|fs| {
            fs.f_bavail
                .saturating_mul(fs.f_frsize)
                .saturating_sub(64 << 20)
                >= total
        }) {
            return Ok((path, None));
        }
    }
    Err(format!(
        "missing or outdated expert sidecar, no writable volume with space for {total} expert sidecar bytes"
    ))
}

fn manifest_path(sidecar: &Path) -> PathBuf {
    let mut p = sidecar.as_os_str().to_owned();
    p.push(".json");
    PathBuf::from(p)
}

// Retain timestamps to catch ordinary edits outside the bounded 16 KiB sample.
// A same-size substitution with a preserved timestamp must also match the digest.
fn shard_sample(file: &File, data: u64) -> std::io::Result<serde_json::Value> {
    use sha2::{Digest, Sha256};
    use std::os::unix::fs::MetadataExt;
    let metadata = file.metadata()?;
    let size = metadata.len();
    let len = size
        .checked_sub(data)
        .ok_or(std::io::ErrorKind::UnexpectedEof)?;
    let mut hash = Sha256::new();
    let mut buf = [0; 4096];
    let span = len.saturating_sub(buf.len() as u64);
    for offset in [0, data, data + span / 2, data + span] {
        let n = (size - offset).min(buf.len() as u64) as usize;
        file.read_exact_at(&mut buf[..n], offset)?;
        hash.update(offset.to_le_bytes());
        hash.update(&buf[..n]);
    }
    Ok(json!({
        "bytes": size,
        "data": data,
        "mtime": [metadata.mtime(), metadata.mtime_nsec()],
        "sample_sha256": format!("{:x}", hash.finalize()),
    }))
}

fn build_manifest(
    weights: &gguf::qwen4::Weights,
    geom: &[LayerGeom],
    total: u64,
) -> Result<serde_json::Value, String> {
    let shards = weights
        .files
        .iter()
        .map(|f| shard_sample(f.file(), f.header.data_offset))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("fingerprint expert shards: {e}"))?;
    Ok(json!({
        "version": SIDECAR_VERSION,
        "kind": "qwen4-35b R4 expert sidecar (gate|up|down all R4, 4 KiB stride)",
        "total_bytes": total,
        "shards": shards,
        "shape": [N_EMBD, FF_EXP, EXPERTS],
        "sources": weights.tensors.iter().filter(|(_, t)| t.name.ends_with("_exps.weight"))
            .map(|(i, t)| json!([i, t.name, t.offset, t.ty.0])).collect::<Vec<_>>(),
        "layers": geom.iter().enumerate().map(|(l, g)| json!({
            "layer": l,
            "gate_layout": format!("{:?}", g.gate_layout),
            "down_layout": format!("{:?}", g.down_layout),
            "gate_type": format!("{:?}", g.gate_w),
            "down_type": format!("{:?}", g.down_w),
            "gate_bytes": g.gate_bytes,
            "down_bytes": g.down_bytes,
            "record": g.record,
            "slot": g.slot,
            "base": g.base_off,
        })).collect::<Vec<_>>(),
    }))
}

// Pin the inode first. A publisher invalidates the old manifest before replacing
// data. Check the name still points at the pinned file after reading the manifest.
fn checked_sidecar(path: &Path, want: &serde_json::Value, total: u64) -> Option<OwnedFd> {
    use std::io::Read;
    use std::os::unix::fs::MetadataExt;
    let file = crate::uring::open_direct_file(path)
        .or_else(|_| File::open(path))
        .ok()?;
    let md = file.metadata().ok()?;
    if md.len() != total {
        return None;
    }
    let manifest = File::open(manifest_path(path)).ok()?;
    let got: serde_json::Value =
        serde_json::from_reader(std::io::BufReader::new(manifest.take(1 << 20))).ok()?;
    let current = std::fs::metadata(path).ok()?;
    (got == *want && (md.dev(), md.ino()) == (current.dev(), current.ino())).then(|| file.into())
}

// Let Metal borrow clean R4 pages instead of filling a second anonymous
// arena. The pinned inode is immutable for the model lifetime, like GGUF.
// Idle release drops the views and replaces the mapping with anonymous
// storage, so subsequent warmups can use the ordinary read queue.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn map_resident_sidecar(sidecar: &OwnedFd, len: usize) -> Option<Arena> {
    let file = File::from(sidecar.try_clone().ok()?);
    if len == 0 || len > isize::MAX as usize || file.metadata().ok()?.len() != len as u64 {
        return None;
    }
    // SAFETY: map only the checked file extent. Sidecar publication uses
    // rename, never in-place replacement. Private writes cannot modify the
    // file. Arena owns the mapping and outlives every pool and Metal view.
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE,
            file.as_raw_fd(),
            0,
        )
    };
    if ptr == libc::MAP_FAILED {
        return None;
    }
    Some(Arena {
        ptr: ptr.cast(),
        len,
    })
}

fn sidecar_lock(out: &Path) -> Result<File, String> {
    let mut name = out.as_os_str().to_owned();
    name.push(".lock");
    let lock = File::options()
        .write(true)
        .create(true)
        .truncate(false)
        .open(name)
        .map_err(|e| {
            format!(
                "cannot lock mismatched or missing sidecar {}: {e}",
                out.display()
            )
        })?;
    lock.lock().map_err(|e| format!("sidecar lock: {e}"))?;
    Ok(lock)
}

fn build_sidecar(
    weights: &gguf::qwen4::Weights,
    geom: &[LayerGeom],
    total: u64,
    out: &Path,
    want: &serde_json::Value,
) -> Result<OwnedFd, String> {
    use std::os::unix::fs::OpenOptionsExt;
    let t0 = Instant::now();
    let dir = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let _lock = sidecar_lock(out)?;
    if let Some(fd) = checked_sidecar(out, want, total) {
        return Ok(fd);
    }
    let wf = tempfile::Builder::new()
        .prefix(".experts-")
        .make_in(dir, |path| {
            let mut opts = File::options();
            opts.write(true).create_new(true);
            opts.custom_flags(crate::uring::DIRECT_FLAG)
                .open(path)
                .or_else(|_| opts.custom_flags(0).open(path))
        })
        .map_err(|e| format!("sidecar temp: {e}"))?;
    // SAFETY: advisory fallocate on our owned fd.
    #[cfg(target_os = "linux")]
    unsafe {
        libc::posix_fallocate(
            wf.as_raw_fd(),
            0,
            i64::try_from(total).map_err(|_| "sidecar too large")?,
        )
    };

    const CHUNK: usize = 32;
    let max_slot = geom.iter().map(|g| g.slot).max().unwrap_or(4096);
    let wbuf = Arena::new(CHUNK * max_slot, false).map_err(|e| format!("sidecar wbuf: {e}"))?;

    // Map tensor names for O(1) lookup
    let mut by_name = std::collections::HashMap::with_capacity(weights.tensors.len());
    for (si, t) in &weights.tensors {
        by_name.insert(t.name.as_str(), (*si, t));
    }

    let mut src_g = Vec::<u8>::new();
    let mut src_u = Vec::<u8>::new();
    let mut src_d = Vec::<u8>::new();
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(4);

    eprintln!(
        "qwen4-r4: building {:.2} GiB R4 expert sidecar at {}...",
        total as f64 / (1024.0 * 1024.0 * 1024.0),
        out.display()
    );

    for (l, g) in geom.iter().enumerate() {
        let gn = format!("blk.{l}.ffn_gate_exps.weight");
        let un = format!("blk.{l}.ffn_up_exps.weight");
        let dn = format!("blk.{l}.ffn_down_exps.weight");
        let (sg, tg) = by_name
            .get(gn.as_str())
            .copied()
            .ok_or_else(|| format!("missing {gn}"))?;
        let (su, tu) = by_name
            .get(un.as_str())
            .copied()
            .ok_or_else(|| format!("missing {un}"))?;
        let (sd, td) = by_name
            .get(dn.as_str())
            .copied()
            .ok_or_else(|| format!("missing {dn}"))?;
        let og_base = weights.files[sg].header.data_offset + tg.offset;
        let ou_base = weights.files[su].header.data_offset + tu.offset;
        let od_base = weights.files[sd].header.data_offset + td.offset;

        let raw_gate_bytes = g.gate_w.row_bytes(N_EMBD) * FF_EXP;
        let raw_down_bytes = g.down_w.row_bytes(FF_EXP) * N_EMBD;
        for e0 in (0..EXPERTS).step_by(CHUNK) {
            let n = CHUNK.min(EXPERTS - e0);
            src_g.resize(n * raw_gate_bytes, 0);
            src_u.resize(n * raw_gate_bytes, 0);
            src_d.resize(n * raw_down_bytes, 0);
            let fg = weights.files[sg].file();
            let fu = weights.files[su].file();
            let fd = weights.files[sd].file();
            let og = og_base + (e0 * raw_gate_bytes) as u64;
            let ou = ou_base + (e0 * raw_gate_bytes) as u64;
            let od = od_base + (e0 * raw_down_bytes) as u64;
            fg.read_exact_at(&mut src_g, og)
                .map_err(|e| format!("{gn}: {e}"))?;
            fu.read_exact_at(&mut src_u, ou)
                .map_err(|e| format!("{un}: {e}"))?;
            fd.read_exact_at(&mut src_d, od)
                .map_err(|e| format!("{dn}: {e}"))?;
            #[cfg(target_os = "linux")]
            {
                for (file, off, len) in [
                    (fg, og, src_g.len()),
                    (fu, ou, src_u.len()),
                    (fd, od, src_d.len()),
                ] {
                    gguf::advise_copied_range(file, off, len as u64);
                }
            }
            // Copy & R4-transform all `n` experts in parallel across CPU cores
            let dst_base = wbuf.ptr as usize;
            let next = AtomicUsize::new(0);
            std::thread::scope(|sc| {
                for _ in 0..n_threads.min(n) {
                    sc.spawn(|| loop {
                        let j = next.fetch_add(1, Relaxed);
                        if j >= n {
                            break;
                        }
                        // SAFETY: disjoint slots in wbuf.
                        let rec = unsafe {
                            std::slice::from_raw_parts_mut(
                                (dst_base as *mut u8).add(j * g.slot),
                                g.slot,
                            )
                        };
                        let sg_slice = &src_g[j * raw_gate_bytes..(j + 1) * raw_gate_bytes];
                        let su_slice = &src_u[j * raw_gate_bytes..(j + 1) * raw_gate_bytes];
                        let sd_slice = &src_d[j * raw_down_bytes..(j + 1) * raw_down_bytes];
                        match g.gate_layout {
                            ExpertLayout::Lut4(kind) => {
                                let rc_g = unsafe {
                                    ffi::pf_lut4_transcode_rows(
                                        kind,
                                        N_EMBD as i64,
                                        FF_EXP as i64,
                                        sg_slice.as_ptr(),
                                        rec[..g.gate_bytes].as_mut_ptr(),
                                    )
                                };
                                let rc_u = unsafe {
                                    ffi::pf_lut4_transcode_rows(
                                        kind,
                                        N_EMBD as i64,
                                        FF_EXP as i64,
                                        su_slice.as_ptr(),
                                        rec[g.gate_bytes..2 * g.gate_bytes].as_mut_ptr(),
                                    )
                                };
                                assert!(
                                    rc_g == 0 && rc_u == 0,
                                    "gate/up Lut4 transcode failed for layer {l}"
                                );
                            }
                            ExpertLayout::Repack8x8(qt) => {
                                kernels_sys::repack(
                                    qt,
                                    sg_slice,
                                    &mut rec[..g.gate_bytes],
                                    FF_EXP,
                                    N_EMBD,
                                );
                                kernels_sys::repack(
                                    qt,
                                    su_slice,
                                    &mut rec[g.gate_bytes..2 * g.gate_bytes],
                                    FF_EXP,
                                    N_EMBD,
                                );
                            }
                            ExpertLayout::R4(t) => {
                                rec[..g.gate_bytes].copy_from_slice(sg_slice);
                                rec[g.gate_bytes..2 * g.gate_bytes].copy_from_slice(su_slice);
                                for part in 0..2 {
                                    let ok = unsafe {
                                        ffi::ggml_cpu_expert_r4_slice_to_r4(
                                            t,
                                            rec[part * g.gate_bytes..].as_mut_ptr(),
                                            N_EMBD as i64,
                                            FF_EXP as i64,
                                        )
                                    };
                                    assert!(ok, "gate/up R4 transform failed for layer {l}");
                                }
                            }
                            ExpertLayout::Raw => {
                                rec[..g.gate_bytes].copy_from_slice(sg_slice);
                                rec[g.gate_bytes..2 * g.gate_bytes].copy_from_slice(su_slice);
                            }
                        }
                        match g.down_layout {
                            ExpertLayout::Lut4(kind) => {
                                let rc_d = unsafe {
                                    ffi::pf_lut4_transcode_rows(
                                        kind,
                                        FF_EXP as i64,
                                        N_EMBD as i64,
                                        sd_slice.as_ptr(),
                                        rec[2 * g.gate_bytes..g.record].as_mut_ptr(),
                                    )
                                };
                                assert_eq!(rc_d, 0, "down Lut4 transcode failed for layer {l}");
                            }
                            ExpertLayout::Repack8x8(qt) => {
                                kernels_sys::repack(
                                    qt,
                                    sd_slice,
                                    &mut rec[2 * g.gate_bytes..g.record],
                                    N_EMBD,
                                    FF_EXP,
                                );
                            }
                            ExpertLayout::R4(t) => {
                                rec[2 * g.gate_bytes..g.record].copy_from_slice(sd_slice);
                                let ok = unsafe {
                                    ffi::ggml_cpu_expert_r4_slice_to_r4(
                                        t,
                                        rec[2 * g.gate_bytes..].as_mut_ptr(),
                                        FF_EXP as i64,
                                        N_EMBD as i64,
                                    )
                                };
                                assert!(ok, "down R4 transform failed for layer {l}");
                            }
                            ExpertLayout::Raw => {
                                rec[2 * g.gate_bytes..g.record].copy_from_slice(sd_slice);
                            }
                        }
                        rec[g.record..g.slot].fill(0);
                    });
                }
            });

            // SAFETY: wbuf holds n * g.slot bytes, 4 KiB-aligned.
            let write_slice = unsafe { std::slice::from_raw_parts(wbuf.ptr, n * g.slot) };
            wf.as_file()
                .write_all_at(write_slice, g.base_off + (e0 * g.slot) as u64)
                .map_err(|e| format!("sidecar write: {e}"))?;
        }
    }

    wf.as_file()
        .sync_all()
        .map_err(|e| format!("sidecar sync: {e}"))?;
    if build_manifest(weights, geom, total)? != *want {
        return Err("expert shards changed during build".into());
    }
    let manifest = manifest_path(out);
    let mut tmp = tempfile::NamedTempFile::new_in(dir).map_err(|e| e.to_string())?;
    serde_json::to_writer(&mut tmp, want).map_err(|e| e.to_string())?;
    tmp.as_file().sync_all().map_err(|e| e.to_string())?;
    match std::fs::remove_file(&manifest) {
        Ok(()) => (),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
        Err(e) => return Err(format!("invalidate sidecar manifest: {e}")),
    }
    wf.persist(out)
        .map_err(|e| format!("sidecar rename: {e}"))?;
    tmp.persist(manifest)
        .map_err(|e| format!("sidecar manifest: {e}"))?;
    eprintln!(
        "qwen4-r4: sidecar built in {:.1} s ({:.2} GB/s)",
        t0.elapsed().as_secs_f64(),
        total as f64 / 1e9 / t0.elapsed().as_secs_f64().max(1e-3)
    );
    checked_sidecar(out, want, total).ok_or_else(|| "published sidecar failed validation".into())
}

#[cfg(all(test, target_arch = "aarch64"))]
pub(crate) unsafe fn stq_baseline(
    w: W,
    k: usize,
    weights: &[u8],
    acts: &[*const u8],
    outs: &[*mut f32],
) {
    Qwen4Experts::matvec_chunk_lanes(
        w,
        ExpertLayout::for_weight(w),
        k,
        weights.as_ptr(),
        0,
        N_EMBD * FF_EXP / k,
        acts,
        outs,
    );
}

/// Empty means a single unpinned, blocking worker. Without a configured
/// executor (e.g. OpenMP) there is no safe dedicated CPU to claim.
pub fn spare_io_cpus(allowed: &[usize], compute: &[usize]) -> Vec<usize> {
    expert_io_cpus(allowed, compute)
}

fn expert_io_cpus(allowed: &[usize], compute: &[usize]) -> Vec<usize> {
    if compute.is_empty() {
        return Vec::new();
    }
    allowed
        .iter()
        .copied()
        .filter(|c| !compute.contains(c))
        .take(io::MAX_WORKERS)
        .collect()
}

// Keep explicit tuning, but never widen the inherited affinity mask or
// place a poller on the reserved team. An unspecified CPU means one worker.
fn place_io_override(t: &mut io::IoTuning, allowed: &[usize], compute: &[usize]) {
    let usable = |c: &usize| allowed.contains(c) && !compute.contains(c);
    let workers = t.workers();
    t.cpus.retain(usable);
    if t.cpus.is_empty() {
        t.cpus = expert_io_cpus(allowed, compute);
        t.cpus.truncate(workers);
    }
    if expert_io_cpus(allowed, compute).len() <= 1 {
        t.idle_spins = 0;
        t.sqpoll = false;
    }
    if t.sqpoll && (t.sqpoll_cpus.len() < t.workers() || !t.sqpoll_cpus.iter().all(usable)) {
        t.sqpoll_cpus.clone_from(&t.cpus);
    }
}

fn place_expert_io(t: &mut io::IoTuning, spare: Vec<usize>, resident: bool) {
    // Full capacity still needs demand reads during warmup and after eviction.
    // Also park immediately when <= 1 spare core exists (typically CPU 0, shared
    // with Linux IRQs, FastRPC, and PLE I/O) so oxf-io never spins on a shared core.
    if resident || spare.len() <= 1 {
        t.idle_spins = 0;
        t.sqpoll = false;
    }
    if t.sqpoll {
        t.sqpoll_cpus.clone_from(&spare);
    }
    t.cpus = spare;
}

impl Qwen4Experts {
    /// Actual zero-copy coverage, in original trunk order. Also controls which
    /// verify graph nodes may issue a routed RPC.
    #[cfg(feature = "npu-prefill")]
    pub fn w4a8_mask(&self) -> u64 {
        self.layer_w4a8
            .iter()
            .enumerate()
            .fold(0, |mask, (l, &on)| mask | (u64::from(on) << l))
    }

    /// Set between graph executions. Dense NPU scheduling is independent of routed weights.
    #[cfg(feature = "npu-prefill")]
    pub fn set_allow_routed_w4a8(&self, allow: bool) {
        self.allow_routed_w4a8.store(allow, Release);
    }

    /// Build or open the R4 expert sidecar for `weights` and initialize the bounded LFU cache
    /// + `io_uring` `O_DIRECT` worker (CPU `Arena` only).
    pub fn open(
        weights: &gguf::qwen4::Weights,
        model_path: &Path,
        kv_budget_bytes: u64,
    ) -> Result<Box<Self>, String> {
        Self::open_for_executor(weights, model_path, kv_budget_bytes, &[], None)
    }

    /// Open with the persistent graph team's CPU reservation.
    pub fn open_for_executor(
        weights: &gguf::qwen4::Weights,
        model_path: &Path,
        kv_budget_bytes: u64,
        compute: &[usize],
        streamed_width: Option<usize>,
    ) -> Result<Box<Self>, String> {
        Self::open_inner(
            weights,
            model_path,
            kv_budget_bytes,
            compute,
            streamed_width,
            #[cfg(feature = "npu-prefill")]
            None,
        )
    }

    /// Build or open the R4 expert sidecar with an optional live `Qwen4NpuPrefill` so the hot
    /// tier of every `LayerPool` can be backed directly by FastRPC-mapped `rpcmem` slabs
    /// (zero-copy `OXN_OP_MOE_FFN`, replacing those exact bytes in the CPU `Arena` for 0 B net
    /// extra RAM). Gracefully falls back to pure CPU `Arena` when NPU is absent, the loaded DSP
    /// skeleton lacks `MOE_F_PER_EXPERT_WSLOT`, or slab allocation fails.
    #[cfg(feature = "npu-prefill")]
    pub fn open_with_npu(
        weights: &gguf::qwen4::Weights,
        model_path: &Path,
        kv_budget_bytes: u64,
        npu: Option<&crate::npu_prefill::Qwen4NpuPrefill>,
    ) -> Result<Box<Self>, String> {
        Self::open_inner(weights, model_path, kv_budget_bytes, &[], None, npu)
    }

    #[cfg(feature = "npu-prefill")]
    pub fn open_with_npu_for_executor(
        weights: &gguf::qwen4::Weights,
        model_path: &Path,
        kv_budget_bytes: u64,
        compute: &[usize],
        streamed_width: Option<usize>,
        npu: Option<&crate::npu_prefill::Qwen4NpuPrefill>,
    ) -> Result<Box<Self>, String> {
        Self::open_inner(
            weights,
            model_path,
            kv_budget_bytes,
            compute,
            streamed_width,
            npu,
        )
    }

    fn open_inner(
        weights: &gguf::qwen4::Weights,
        model_path: &Path,
        kv_budget_bytes: u64,
        compute: &[usize],
        streamed_width: Option<usize>,
        #[cfg(feature = "npu-prefill")] npu_opt: Option<&crate::npu_prefill::Qwen4NpuPrefill>,
    ) -> Result<Box<Self>, String> {
        let mut by_name = std::collections::HashMap::with_capacity(weights.tensors.len());
        for (_, t) in &weights.tensors {
            by_name.insert(t.name.as_str(), t);
        }
        let mut geom = Vec::with_capacity(LAYERS);
        let mut off = 0u64;
        for l in 0..LAYERS {
            let tg = by_name
                .get(format!("blk.{l}.ffn_gate_exps.weight").as_str())
                .copied()
                .ok_or_else(|| format!("missing blk.{l}.ffn_gate_exps.weight"))?;
            let tu = by_name
                .get(format!("blk.{l}.ffn_up_exps.weight").as_str())
                .copied()
                .ok_or_else(|| format!("missing blk.{l}.ffn_up_exps.weight"))?;
            let td = by_name
                .get(format!("blk.{l}.ffn_down_exps.weight").as_str())
                .copied()
                .ok_or_else(|| format!("missing blk.{l}.ffn_down_exps.weight"))?;
            if tg.ty != tu.ty {
                return Err(format!(
                    "layer {l}: mismatched gate/up expert quant types ({:?} vs {:?})",
                    tg.ty, tu.ty
                ));
            }
            let gate_w = W::from_ggml(tg.ty.0)
                .ok_or_else(|| format!("unsupported gate expert quant type {}", tg.ty.0))?;
            let down_w = W::from_ggml(td.ty.0)
                .ok_or_else(|| format!("unsupported down expert quant type {}", td.ty.0))?;
            if [gate_w, down_w]
                .iter()
                .any(|&w| w != W::Q2_0 && w.act() != Some(kernels_sys::ActType::Q8K))
            {
                return Err(format!(
                    "layer {l}: unsupported routed experts {gate_w:?} / {down_w:?}"
                ));
            }
            let gate_layout = ExpertLayout::for_weight(gate_w);
            let down_layout = ExpertLayout::for_weight(down_w);
            let gate_bytes = gate_layout.row_bytes(gate_w, N_EMBD) * FF_EXP;
            let down_bytes = down_layout.row_bytes(down_w, FF_EXP) * N_EMBD;
            let record = 2 * gate_bytes + down_bytes;
            let slot = gguf::qwen4::expert_slot_bytes(tg.ty, td.ty)
                .filter(|&slot| slot == record.div_ceil(4096) * 4096)
                .ok_or_else(|| format!("layer {l}: inconsistent packed expert layout"))?;
            geom.push(LayerGeom {
                gate_w,
                down_w,
                gate_layout,
                down_layout,
                gate_bytes,
                down_bytes,
                record,
                slot,
                base_off: off,
            });
            off += (slot * EXPERTS) as u64;
        }
        let total_sidecar_bytes = off;
        let want = build_manifest(weights, &geom, total_sidecar_bytes)?;
        let (path, existing) = sidecar_path_for(model_path, total_sidecar_bytes, |path| {
            checked_sidecar(path, &want, total_sidecar_bytes)
        })?;
        let sidecar = match existing {
            Some(fd) => fd,
            None => build_sidecar(weights, &geom, total_sidecar_bytes, &path, &want)?,
        };

        let stq = crate::stq::Sidecar::new(weights, model_path)?;
        let os_floor_for = |available: u64| {
            if sched::calibrated_x_plus() && available >= (14u64 << 30) {
                1536u64 << 20
            } else if available >= (16u64 << 30) {
                2304u64 << 20
            } else {
                2816u64 << 20
            }
        };
        let reserve_for = |available: u64| {
            os_floor_for(available)
                .saturating_add(kv_budget_bytes)
                .saturating_add(residency::RESERVE)
        };
        let memory = admission::Memory::read()?;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let memory = {
            // Snapshot once so concurrent teardowns cannot extend the deadline.
            let released = *LAST_METAL_RELEASE.lock().unwrap();
            let mut sample = memory;
            while released.is_some_and(|t| t.elapsed() < Duration::from_secs(1))
                && sample
                    .headroom()
                    .saturating_sub(reserve_for(sample.headroom()))
                    < total_sidecar_bytes
            {
                std::thread::sleep(Duration::from_millis(10));
                sample = admission::Memory::read()?;
            }
            sample
        };
        let avail = memory.available;
        let effective_avail = memory.headroom();
        #[cfg(feature = "npu-prefill")]
        let os_floor = os_floor_for(effective_avail);
        let reserve = reserve_for(effective_avail);
        let sum_slot: usize = geom.iter().map(|g| g.slot).sum();
        let free_for_experts = memory.experts(reserve, sum_slot as u64)?;
        // A lab ceiling can only reduce the admitted arena, never borrow reserve.
        let free_for_experts = match std::env::var("OXE_QWEN4_EXPERT_LIMIT_MIB") {
            Ok(value) => free_for_experts.min(
                value
                    .parse::<u64>()
                    .ok()
                    .and_then(|mib| mib.checked_mul(1 << 20))
                    .ok_or("invalid OXE_QWEN4_EXPERT_LIMIT_MIB")?,
            ),
            Err(_) => free_for_experts,
        };
        eprintln!("qwen4-r4: admission resident={} available={avail} cgroup_free={} reserve={reserve} expert_limit={free_for_experts}",memory.resident,memory.cgroup_free);
        let lowrank = crate::lowrank_experts::Bank::open(
            model_path,
            weights,
            free_for_experts,
            total_sidecar_bytes,
        );
        let free_for_experts =
            free_for_experts.saturating_sub(lowrank.as_ref().map_or(0, |b| b.bytes()));
        if free_for_experts < (32 * sum_slot) as u64 {
            return Err("qwen4: insufficient RAM for mandatory slots after low-rank bank".into());
        }

        // Keep only the mandatory demand-streaming slots for strict
        // requests. No registered buffers or hot slabs may pin their pages.
        let free_for_experts = if stq.stream_r4 {
            (32 * sum_slot) as u64
        } else {
            free_for_experts
        };
        #[cfg(feature = "npu-prefill")]
        let mirror = npu_opt.filter(|n| n.moe_w4a8_active());
        #[cfg(feature = "npu-prefill")]
        let npu_opt = npu_opt.filter(|_| !stq.stream_r4);
        #[cfg(feature = "npu-prefill")]
        let before = npu_opt.map_or(0, |n| n.mapped_bytes());
        #[cfg(feature = "npu-prefill")]
        let grouped = mirror.is_some_and(|n| n.grouped_verify());
        #[cfg(feature = "npu-prefill")]
        let mirror_stride = if grouped {
            GROUPED_BYTES.div_ceil(4096) * 4096
        } else {
            W4A8_SLOT_BYTES
        };
        #[cfg(feature = "npu-prefill")]
        let slices = if let Some(npu) = mirror.filter(|_| !stq.stream_r4) {
            let eligible: Vec<_> = geom
                .iter()
                .map(|g| {
                    if grouped {
                        g.gate_layout == ExpertLayout::Repack8x8(kernels_sys::QType::Q4K)
                            && matches!(
                                g.down_layout,
                                ExpertLayout::Repack8x8(
                                    kernels_sys::QType::Q4K | kernels_sys::QType::Q5K
                                )
                            )
                    } else {
                        g.gate_layout.can_pack_w4a8(g.gate_w)
                            && g.down_layout.can_pack_w4a8(g.down_w)
                    }
                })
                .collect();
            // Reserve every native slot first, including the explicit T2B lab ceiling.
            let native = (residency::benchmark_limit(EXPERTS) * sum_slot) as u64;
            let spare = free_for_experts.saturating_sub(native);
            npu.alloc_duplicate_tier(
                &eligible,
                mirror_stride,
                W4A8_FLOOR,
                EXPERTS,
                usize::try_from(spare).unwrap_or(usize::MAX),
            )
            .unwrap_or_else(|err| {
                eprintln!("qwen4-r4: W4A8 allocation failed ({err}), using native experts");
                Vec::new()
            })
        } else {
            Vec::new()
        };
        #[cfg(feature = "npu-prefill")]
        let layer_w4a8 = mirror.map_or([false; LAYERS], |npu| {
            admit_w4a8_layers(npu, &slices, mirror_stride)
        });
        #[cfg(not(feature = "npu-prefill"))]
        let layer_w4a8 = [false; LAYERS];
        let any_layer_w4a8 = layer_w4a8.iter().any(|&b| b);

        // When Wave 12 W4A8 MoE is active, allocate dedicated `1.52 MiB/expert` W4A8 `rpcmem` hot
        // slabs FIRST (keeping `LayerPool` CPU arena 100% native for CPU decode/verify/tail) and
        // deduct those bytes from `free_for_experts` before sizing `quota` so RSS stays bounded.
        // When W4A8 is off (default `:strict`), keep the exact existing unified hot-tier path.
        #[cfg(feature = "npu-prefill")]
        let w4a8_bank_env = if grouped {
            Some("off".to_string())
        } else if any_layer_w4a8 {
            std::env::var("OXE_W4A8_HOST_BANK_MB").ok()
        } else {
            None
        };
        #[cfg(feature = "npu-prefill")]
        let (hot_slices, quota, cache_bytes, main_n, w4a8_host_bank_budget) = if any_layer_w4a8 {
            // Charge slab rounding too, including partially filled buffers.
            let w4a8_alloc_bytes = npu_opt
                .map_or(0, |n| n.mapped_bytes())
                .saturating_sub(before) as u64;
            let n_w4a8_layers = layer_w4a8.iter().filter(|&&b| b).count();
            let (bank_budget, quota, _) = plan_w4a8_pre_arena_budgets(
                w4a8_bank_env.as_deref(),
                true,
                n_w4a8_layers,
                free_for_experts,
                os_floor,
                w4a8_alloc_bytes,
                total_sidecar_bytes,
                sum_slot,
            );
            let quota = residency::benchmark_limit(quota);
            (
                slices,
                quota,
                quota * sum_slot,
                residency::main_slots(quota),
                bank_budget,
            )
        } else {
            let orphaned_dma = npu_opt
                .map_or(0, |n| n.mapped_bytes())
                .saturating_sub(before) as u64;
            let budget = free_for_experts
                .saturating_sub(orphaned_dma)
                .min(total_sidecar_bytes);
            let quota =
                residency::benchmark_limit(((budget as usize) / sum_slot).clamp(32, EXPERTS));
            let cache_bytes = quota * sum_slot;
            let main_n = residency::main_slots(quota);
            // Carve out the zero-copy `rpcmem` hot tier from `npu_opt` (when active and supported by
            // the DSP skeleton), replacing those exact per-layer bytes in the CPU `Arena` (0 B net
            // extra RAM). Each CDSP session may allocate its own `hot_n[s]` independently!
            let slices: Vec<crate::npu_prefill::MoeHotSlice> = if let Some(npu) = npu_opt {
                if npu.supports_moe_ffn_slab() {
                    let layer_slots: Vec<usize> = geom.iter().map(|g| g.slot).collect();
                    match npu.alloc_moe_hot_tier(&layer_slots, main_n) {
                        Ok(s) if s.len() == LAYERS => s,
                        Ok(_) => Vec::new(),
                        Err(e) => {
                            eprintln!(
                                "qwen4-r4: hot-expert rpcmem tier skipped ({e}); using CPU arena + staging"
                            );
                            Vec::new()
                        }
                    }
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };
            (slices, quota, cache_bytes, main_n, 0usize)
        };
        #[cfg(not(feature = "npu-prefill"))]
        let (quota, cache_bytes) = {
            let budget = free_for_experts.min(total_sidecar_bytes);
            let quota =
                residency::benchmark_limit(((budget as usize) / sum_slot).clamp(32, EXPERTS));
            (quota, quota * sum_slot)
        };

        let layer_native_hot_slots: Vec<usize> = (0..LAYERS)
            .map(|l| {
                #[cfg(feature = "npu-prefill")]
                {
                    if any_layer_w4a8 {
                        0usize
                    } else {
                        hot_slices.get(l).map(|s| s.slots).unwrap_or(0).min(main_n)
                    }
                }
                #[cfg(not(feature = "npu-prefill"))]
                {
                    let _ = l;
                    0usize
                }
            })
            .collect();
        let layer_hot_slots: Vec<usize> = (0..LAYERS)
            .map(|l| {
                #[cfg(feature = "npu-prefill")]
                {
                    if layer_w4a8[l] {
                        hot_slices.get(l).map(|s| s.slots).unwrap_or(0)
                    } else {
                        layer_native_hot_slots[l]
                    }
                }
                #[cfg(not(feature = "npu-prefill"))]
                {
                    let _ = l;
                    0usize
                }
            })
            .collect();
        let total_hot_slots: usize = layer_hot_slots.iter().copied().sum();
        let min_hot_slots = layer_hot_slots.iter().copied().min().unwrap_or(0);
        let max_hot_slots = layer_hot_slots.iter().copied().max().unwrap_or(0);
        let hot_slots_per_layer = total_hot_slots / LAYERS;

        let plan = residency::plan(
            model_path,
            &geom,
            &layer_native_hot_slots,
            quota,
            cache_bytes,
        );
        let cache_bytes = plan.bytes;
        let quota = *plan.slots.iter().min().unwrap();
        let native_hot_tier_bytes: usize = geom
            .iter()
            .zip(&layer_native_hot_slots)
            .map(|(g, &h)| h * g.slot)
            .sum();
        #[cfg(feature = "npu-prefill")]
        let w4a8_hot_tier_bytes: usize = (0..LAYERS)
            .map(|l| {
                if layer_w4a8[l] {
                    layer_hot_slots[l] * mirror_stride
                } else {
                    0
                }
            })
            .sum();
        #[cfg(not(feature = "npu-prefill"))]
        let w4a8_hot_tier_bytes: usize = 0;
        let hot_tier_bytes: usize = native_hot_tier_bytes + w4a8_hot_tier_bytes;
        let arena_bytes: usize = geom
            .iter()
            .zip(&layer_native_hot_slots)
            .zip(plan.slots)
            .map(|((g, &h), n)| (n - h) * g.slot)
            .sum();
        debug_assert_eq!(native_hot_tier_bytes + arena_bytes, cache_bytes);
        // Only a full, CPU-only slot layout has the sidecar's exact offsets.
        // Keep admission and the anonymous fallback unchanged.
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let mapped = (arena_bytes as u64 == total_sidecar_bytes
            && plan.slots.iter().all(|&n| n == EXPERTS)
            && total_hot_slots == 0
            && geom.iter().all(|g| g.metal_formats().is_some())
            && metal_qwen_enabled()
            && metal_step_enabled())
        .then(|| map_resident_sidecar(&sidecar, arena_bytes))
        .flatten();
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        let mapped: Option<Arena> = None;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if metal_slru_mb() != 0 {
            if mapped.is_none() {
                return Err("Metal SLRU requires the direct R4 mapping and Metal step".into());
            }
            let largest = geom.iter().map(|g| g.slot).max().unwrap();
            if (metal_slru_mb() as usize) << 20 < largest * (512 + 8 * LAYERS) {
                return Err(
                    "Metal SLRU budget too small for staging and eight slots per layer".into(),
                );
            }
        }
        let direct = mapped.is_some();
        let arena = if direct {
            mapped
        } else if arena_bytes > 0 {
            Some(
                Arena::new(arena_bytes, false)
                    .map_err(|e| format!("qwen4 expert cache arena ({arena_bytes} B): {e}"))?,
            )
        } else {
            None
        };

        let mode = std::env::var("OXE_QWEN4_COLD_VAULT")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "auto".into());
        let vault_budget = if matches!(mode.as_str(), "auto" | "on")
            && !any_layer_w4a8
            && lowrank.is_none()
            && (MAX_DECODE_TOKENS * TOP_K..EXPERTS).contains(&quota)
            && !residency::ENABLED
            && residency::WIDTH.is_none()
        {
            vault::layer_budget(free_for_experts as usize, cache_bytes, LAYERS)
        } else {
            0
        };
        let mut pools = Vec::with_capacity(LAYERS);
        #[cfg(feature = "npu-prefill")]
        let mut w4a8_hot = if any_layer_w4a8 {
            Vec::with_capacity(LAYERS)
        } else {
            Vec::new()
        };
        let mut aoff = 0usize;
        for (l, g) in geom.iter().enumerate() {
            let hot_n = layer_native_hot_slots[l];
            let quota = plan.slots[l];
            let cpu_slots = quota - hot_n;
            let cpu_base = if cpu_slots > 0 {
                match arena {
                    // SAFETY: aoff + cpu_slots * g.slot <= arena_bytes == arena.len.
                    Some(ref a) => unsafe { a.ptr.add(aoff) },
                    None => std::ptr::null_mut(),
                }
            } else {
                std::ptr::null_mut()
            };
            #[cfg(feature = "npu-prefill")]
            let hot_slots_vec: Vec<HotSlot> = if hot_n > 0 {
                let sl = &hot_slices[l];
                let mut v = Vec::with_capacity(hot_n);
                for i in 0..hot_n {
                    if let Some((slab_slot, slab_off, ptr)) = sl.slot_loc(i) {
                        v.push(HotSlot {
                            slab_slot,
                            slab_off,
                            ptr,
                        });
                    }
                }
                v
            } else {
                Vec::new()
            };
            #[cfg(not(feature = "npu-prefill"))]
            let hot_slots_vec: Vec<HotSlot> = Vec::new();
            #[cfg(feature = "npu-prefill")]
            if any_layer_w4a8 {
                if layer_w4a8[l] {
                    if let Some(sl) = hot_slices.get(l) {
                        w4a8_hot.push(W4a8LayerHotCache::from_slice(sl));
                    } else {
                        w4a8_hot.push(W4a8LayerHotCache::empty());
                    }
                } else {
                    w4a8_hot.push(W4a8LayerHotCache::empty());
                }
            }
            pools.push(LayerPool::new_tiered_slots(
                g.slot,
                quota,
                cpu_base,
                hot_slots_vec,
            ));
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            if direct {
                pools[l].publish_sidecar_slots();
            }
            pools[l].predict = plan.predict[l] && pools[l].staging_limit > 0;
            pools[l].vault = vault::Vault::new(vault_budget, mode == "auto");
            aoff += cpu_slots * g.slot;
        }
        debug_assert_eq!(aoff, arena_bytes);

        let io = Arc::new(IoQueue::new());
        // Reserve a second I/O core only on low-residency hosts (quota < 160/256);
        // 32 GiB hosts keep the seventh quiet compute core and dedicate CPU 0 to I/O.
        let compute = match streamed_width {
            Some(n) if quota < 160 => &compute[..n.min(compute.len())],
            _ => compute,
        };
        let io_tuning = match std::env::var("OXF_IO") {
            Ok(_) => {
                let mut t = io::IoTuning::flash_from_env()
                    .map_err(|e| format!("qwen4-r4 IO tuning: {e}"))?;
                if cfg!(target_os = "linux") {
                    place_io_override(&mut t, &sched::online_allowed_cpus(), compute);
                }
                t
            }
            Err(_) => {
                let mut t = io::IoTuning {
                    rocket: true,
                    sqpoll: crate::uring::sqpoll_env_enabled(),
                    sqpoll_idle_ms: crate::uring::ROCKET_SQPOLL_IDLE_MS,
                    fixed_file: true,
                    fixed_fds: vec![sidecar.as_raw_fd()],
                    defer_taskrun: true,
                    fixed_buf: arena
                        .as_ref()
                        .filter(|_| !stq.stream_r4)
                        .map(|a| (a.ptr as usize, a.len)),
                    ..Default::default()
                };
                if cfg!(target_os = "linux") {
                    let allowed = sched::online_allowed_cpus();
                    let spare = expert_io_cpus(&allowed, compute);
                    place_expert_io(&mut t, spare, quota >= EXPERTS);
                    if t.cpus.is_empty() {
                        if let Some(&svc_cpu) = allowed.first() {
                            t.cpus.push(svc_cpu);
                        }
                    }
                } else {
                    let workers = std::thread::available_parallelism()
                        .map_or(1, |n| (n.get() / 2).clamp(1, io::MAX_WORKERS));
                    t.cpus = vec![usize::MAX; workers];
                }
                t
            }
        };
        eprintln!(
            "qwen4-r4: io_cpus={:?} workers={} idle_spins={} sqpoll={} override={}",
            io_tuning.cpus,
            io_tuning.workers(),
            io_tuning.idle_spins,
            io_tuning.sqpoll,
            std::env::var_os("OXF_IO").is_some()
        );
        let io_thread = io::spawn_tuned(
            Arc::clone(&io),
            IoConfig {
                qd: 64,
                prefetch_qd: 32,
                cpu: None,
            },
            io_tuning,
        );

        // Use online CPU count rather than `available_parallelism()`: if a caller pinned the
        // main thread to 1 CPU (e.g. `sched::Pool::new` for DFlash2), `available_parallelism()`
        // returns 1 via `sched_getaffinity`, which would cause multi-threaded ggml workers to
        // collide on `scratch[0]`.
        let online_cpus = {
            #[cfg(unix)]
            {
                let n = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) };
                if n > 0 {
                    Some(n as usize)
                } else {
                    None
                }
            }
            #[cfg(not(unix))]
            {
                None
            }
        };
        let max_threads = online_cpus
            .or_else(|| std::thread::available_parallelism().ok().map(|n| n.get()))
            .unwrap_or(8)
            .clamp(1, 64);
        let mut scratch = Vec::with_capacity(max_threads);
        for _ in 0..max_threads {
            scratch.push(Line(UnsafeCell::new(ThreadScratch::default())));
        }

        let hot_desc = if min_hot_slots == max_hot_slots {
            format!("{hot_slots_per_layer}/layer")
        } else {
            format!("{min_hot_slots}..{max_hot_slots}/layer (avg {hot_slots_per_layer}, {total_hot_slots} total)")
        };
        #[cfg(feature = "npu-prefill")]
        let w4a8_host_bank: Option<W4a8HostBank> = if any_layer_w4a8 && !grouped {
            let n_w4a8_layers = layer_w4a8.iter().filter(|&&b| b).count();
            let eff_floor = os_floor.max(W4A8_HOST_BANK_SAFETY_FLOOR_BYTES);
            let w4a8_host_bank_budget = if quota < 224 {
                0
            } else {
                w4a8_host_bank_budget
            };
            let bank = W4a8HostBank::new(w4a8_host_bank_budget, LAYERS, W4A8_EXP_BYTES);
            let bank_mapped = bank.as_ref().map(|b| b.mapped_bytes()).unwrap_or(0) as u64;
            let post_load_avail = effective_avail
                .saturating_sub(arena_bytes as u64)
                .saturating_sub(w4a8_hot_tier_bytes as u64)
                .saturating_sub(bank_mapped)
                .saturating_sub(kv_budget_bytes);
            if let Some(ref b) = bank {
                eprintln!(
                    "qwen4-r4: W4A8 host bank armed ({:.2} GiB pre-arena budget, {} slots across {} layers, post-load headroom {:.2} GiB, {:.2} GiB OS floor — demand-paged zero-repack cache)",
                    b.mapped_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                    b.capacity,
                    n_w4a8_layers,
                    post_load_avail as f64 / (1024.0 * 1024.0 * 1024.0),
                    eff_floor as f64 / (1024.0 * 1024.0 * 1024.0),
                );
            } else if w4a8_host_bank_budget == 0 {
                eprintln!(
                    "qwen4-r4: W4A8 host bank inactive (OXE_W4A8_HOST_BANK_MB={:?}, post-load headroom {:.2} GiB, {:.2} GiB OS floor); using on-the-fly 1-pass W4A8 pack",
                    w4a8_bank_env.as_deref().unwrap_or("auto"),
                    post_load_avail as f64 / (1024.0 * 1024.0 * 1024.0),
                    eff_floor as f64 / (1024.0 * 1024.0 * 1024.0),
                );
            }
            bank
        } else {
            None
        };
        #[cfg(feature = "npu-prefill")]
        let w4a8_tag = if mirror.is_some() {
            let w4a8_layers = layer_w4a8.iter().filter(|&&b| b).count();
            format!(
                ", w4a8_layers={w4a8_layers}/{LAYERS} w4a8_moe={} cpu_tail_layers={}",
                usize::from(any_layer_w4a8),
                if any_layer_w4a8 {
                    LAYERS - w4a8_layers
                } else {
                    0
                }
            )
        } else {
            String::new()
        };
        #[cfg(not(feature = "npu-prefill"))]
        let w4a8_tag = "";
        eprintln!(
            "qwen4-r4: cache {:.2} GiB ({quota}/{EXPERTS} min experts/layer, {:.0}% resident, hot_rpcmem={hot_desc} [{:.2} GiB]{w4a8_tag}, cpu_arena={:.2} GiB, MemAvailable {:.2} GiB)",
            cache_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            cache_bytes as f64 * 100.0 / total_sidecar_bytes as f64,
            hot_tier_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            arena_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            avail as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        let vault_bytes = pools.iter().filter(|p| p.vault.is_some()).count() * vault_budget;
        if vault_bytes > 0 {
            eprintln!("qwen4-r4: cold vault {mode}, budget {vault_bytes} B from quota remainder");
        }
        residency::start(&geom, &pools);
        let monitor = Arc::new(ExpertMonitor::new(&pools));
        Ok(Box::new(Self {
            attn: attn::Planner::from_env(),
            stq,
            lowrank,
            geom,
            pools: UnsafeCell::new(pools),
            _arena: arena,
            sidecar_fd: sidecar.into_raw_fd(),
            io,
            io_thread: Some(io_thread),
            prewarm: Arc::new(PrewarmCtl {
                monitor,
                #[cfg(target_os = "linux")]
                streamed_x_plus: sched::calibrated_x_plus() && quota < EXPERTS,
                ..PrewarmCtl::new()
            }),
            prewarm_thread: None,
            sh: UnsafeCell::new(Shared {
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                metal_done: false,
                stamp: 1,
                dec_entries: Vec::new(),
                substitutes: Vec::new(),
                dec_order: [0, 1, 2, 3, 4, 5, 6, 7],
                dec_active: 0,
                dec_all_ready: false,
                dec_ids: Vec::new(),
                dec_xq: Vec::new(),
                t1_gate: vec![0.0; TOP_K * FF_EXP],
                t1_up: vec![0.0; TOP_K * FF_EXP],
                t1_aq: vec![0u8; TOP_K * kernels_sys::ActType::Q8K.bytes(FF_EXP)],
                b_xq: Vec::new(),
                b_buckets: (0..EXPERTS).map(|_| Vec::new()).collect(),
                b_first_seen: Vec::with_capacity(EXPERTS),
                b_resident: Vec::with_capacity(EXPERTS),
                b_missing: Vec::with_capacity(EXPERTS),
                b_experts: Vec::with_capacity(EXPERTS),
                b_pairs: (0..EXPERTS).map(|_| Vec::new()).collect(),
                lm_cpu: Vec::new(),
                lm_cuts: Vec::new(),
                b_work: Vec::with_capacity(EXPERTS * 2),
                b_wave_entries: [Vec::with_capacity(EXPERTS), Vec::with_capacity(EXPERTS)],
                b_wave_bounds: Vec::with_capacity(64),
                b_n_waves: 0,
                b_grouped: false,
                b_global_hmx: 0,
                b_wave_stamp: [0, 0],
                b_bypass: false,
                b_w0_all_ready: false,
                b_next_idx: AtomicUsize::new(0),
                b_next_dn: AtomicUsize::new(0),
                b_claimed: (0..EXPERTS).map(|_| AtomicU8::new(0)).collect(),
                b_io_reqs: Vec::with_capacity(EXPERTS),
                fetched_layer: usize::MAX,
                fetched_nt: 0,
                fetched_stamp: 0,
                promote_tmp: Vec::new(),
                spec_prefetch: SpecPrefetcher::new(),
                b_prep_layer: usize::MAX,
                b_prep_nt: 0,
                b_skip_mask: Vec::new(),
                b_skip_scores: Vec::new(),
                b_skip_ranked: Vec::new(),
                b_skip_active: false,
                b_skip_zeroed: false,
                b_skip_gen: 0,
                b_layer_pos_off: [0; LAYERS],
                #[cfg(feature = "npu-prefill")]
                moe_waves: Vec::new(),
                #[cfg(feature = "npu-prefill")]
                npu_moe_staging: None,
                #[cfg(feature = "npu-prefill")]
                moe_gather_rows: false,
                #[cfg(feature = "npu-prefill")]
                moe_x_failed: AtomicBool::new(false),
                #[cfg(feature = "npu-prefill")]
                moe_w_caches: Mutex::new(Vec::new()),
                #[cfg(feature = "npu-prefill")]
                w4a8_hot: Mutex::new(w4a8_hot),
                #[cfg(feature = "npu-prefill")]
                w4a8_host_bank: Mutex::new(w4a8_host_bank),
            }),
            #[cfg(feature = "npu-prefill")]
            layer_w4a8,
            #[cfg(feature = "npu-prefill")]
            allow_routed_w4a8: AtomicBool::new(false),
            dec_verify_xq: UnsafeCell::new([[0u8; 8 * 292]; MAX_DECODE_TOKENS]),
            scratch,
            barrier: SpinBarrier::default(),
            #[cfg(feature = "npu-prefill")]
            npu: None,
            verify_active_lanes: std::ptr::null_mut(),
            verify_drop_layer: std::ptr::null_mut(),
            route_forest: kernels_sys::forest::enabled(),
            verify_lane_surv: std::ptr::null(),
            verify_drop_enabled: std::ptr::null(),
            routes: RouteCapture::default(),
            verify_unique_experts_sum: AtomicU64::new(0),
            verify_unique_experts_layers: AtomicU64::new(0),
            quota_per_layer: quota,
            hot_slots_per_layer,
            hot_tier_bytes,
            total_sidecar_bytes,
            cache_bytes: cache_bytes + vault_bytes,
        }))
    }

    pub fn monitor(&self) -> Arc<ExpertMonitor> {
        self.prewarm.monitor.clone()
    }

    pub fn is_fully_resident(&self) -> bool {
        self.quota_per_layer >= EXPERTS
    }

    /// True when Zipfian expert residency is high enough (`>= 180/256`, ~95%+ routed hits in RAM)
    /// that wide speculative verification and native MTP trees avoid NVMe thrash on 32 GiB hosts.
    #[inline]
    pub fn is_high_resident(&self) -> bool {
        self.quota_per_layer >= 180
    }

    /// Only the streamed Q4_K_S expert layout cleared the v73 prefill audit.
    /// In particular, the fully resident IQ2_M run differed in its logit digest.
    #[cfg(feature = "npu-prefill")]
    pub fn supports_auto_prefill_stream(&self) -> bool {
        !self.is_fully_resident()
            && self.geom.len() == LAYERS
            && self
                .geom
                .iter()
                .all(|g| matches!(g.gate_w, W::Q4K | W::Iq4Xs) && matches!(g.down_w, W::Q5K))
    }

    /// Average DRAM footprint (bytes) of one routed expert (`gate + up + down`) across layers.
    pub fn avg_expert_bytes(&self) -> usize {
        if self.geom.is_empty() {
            return 0;
        }
        let sum: usize = self
            .geom
            .iter()
            .map(|g| 2 * g.gate_bytes + g.down_bytes)
            .sum();
        sum / self.geom.len()
    }

    pub fn rendezvous(&self) -> RendezvousGuard<'_> {
        self.routes.rendezvous.store(true, Release);
        RendezvousGuard(&self.routes)
    }

    pub fn rendezvous_stats(&self) -> String {
        let [b, t, u, r, w] = self.routes.totals.each_ref().map(|a| a.load(Relaxed));
        format!("rendezvous_batches={b} rendezvous_tokens={t} rendezvous_unique_experts={u} rendezvous_expert_reuses={r} rendezvous_weight_bytes_saved={w}")
    }

    pub fn begin_routes(&self) -> RouteGuard<'_> {
        *self.routes.rows.lock().unwrap() = RouteRows::default();
        self.routes.enabled.store(true, Relaxed);
        RouteGuard(&self.routes)
    }

    /// Reset per-round unique active expert counters before a speculative verify pass.
    #[inline]
    pub fn reset_verify_expert_stats(&self) {
        self.verify_unique_experts_sum.store(0, Relaxed);
        self.verify_unique_experts_layers.store(0, Relaxed);
    }

    /// Take mean unique active experts per MoE layer observed since the last
    /// [`Self::reset_verify_expert_stats`] call (returns `None` when no MoE layer ran).
    #[inline]
    pub fn take_verify_expert_stats(&self) -> Option<f64> {
        let layers = self.verify_unique_experts_layers.swap(0, Relaxed);
        let sum = self.verify_unique_experts_sum.swap(0, Relaxed);
        if layers == 0 {
            None
        } else {
            Some(sum as f64 / layers as f64)
        }
    }

    /// Whether background expert pre-warming is enabled (`OXE_PREWARM`, default ON `1`;
    /// automatically skipped inside unit tests unless explicitly invoked).
    pub fn prewarm_enabled_from_env() -> bool {
        if cfg!(test) {
            return false;
        }
        std::env::var("OXE_PREWARM")
            .map(|v| v.trim() != "0" && !v.trim().eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    }

    /// Pause background pre-warming for the duration of an inference or cache mutation call.
    /// Zero-lock fast path (~2 ns) once pre-warm completes; `<0.1 ms` preemption while active.
    #[inline]
    pub fn pause_prewarm(&self) -> PrewarmPauseGuard {
        self.prewarm.pause()
    }

    /// Bind the background worker to verification calls that bypass the server request loop.
    pub fn bind_verify_prewarm(&self, ctx: &mut crate::graph::GraphCtx) {
        ctx.verify_prewarm = Some(Arc::clone(&self.prewarm));
    }

    /// Stop and join the background pre-warm thread (idempotent; also called on `Drop`).
    pub fn stop_prewarm(&mut self) {
        self.prewarm.stop.store(true, SeqCst);
        self.prewarm.wake();
        if let Some(h) = self.prewarm_thread.take() {
            let _ = h.join();
        }
        #[cfg(target_os = "linux")]
        drop(self.prewarm.collapse.lock().unwrap().take());
    }

    /// Spawn the low-priority preemptible background pre-warm thread for a heap-pinned
    /// `Box<Qwen4Experts>`. Yields immediately whenever `pause_prewarm()` is held by inference.
    pub fn start_background_prewarm(exp: &mut Box<Self>) {
        if exp.stq.stream_r4 || exp.prewarm_thread.is_some() || exp.prewarm.stop.load(Acquire) {
            return;
        }
        let exp_addr = (&**exp as *const Self) as usize;
        match std::thread::Builder::new()
            .name("qwen4-prewarm".into())
            .spawn(move || {
                // The inherited mask may contain only the spawning compute worker.
                #[cfg(target_os = "linux")]
                sched::pin_helper(1);
                // SAFETY: `exp` is heap-pinned in `Box<Qwen4Experts>` and `Drop`/`stop_prewarm`
                // joins this thread before freeing any field of `Qwen4Experts`.
                let this = unsafe { &*(exp_addr as *const Qwen4Experts) };
                this.background_prewarm();
            }) {
            Ok(handle) => {
                exp.prewarm_thread = Some(handle);
            }
            Err(e) => {
                eprintln!("qwen4-prewarm: thread spawn skipped ({e})");
            }
        }
    }

    /// Preemptible background pre-warm loop: lowers thread priority, yields immediately whenever
    /// paused, paces in-flight prefetch reads against `io_uring`, and advances every
    /// layer through hot-hint experts first and then remaining resident experts until `all_warm`.
    pub fn background_prewarm(&self) {
        #[cfg(target_os = "linux")]
        unsafe {
            // Best-effort nice +10 so foreground inference threads always win CPU scheduling.
            libc::setpriority(libc::PRIO_PROCESS, 0, 10);
        }
        let t0 = Instant::now();
        let mut logged_done = false;
        loop {
            if self.prewarm.stop.load(SeqCst) {
                break;
            }
            if self.prewarm.pauses.load(SeqCst) != 0 || self.prewarm.done.load(Acquire) {
                let mut flag = self.prewarm.wake_mu.lock().unwrap();
                while !self.prewarm.stop.load(SeqCst)
                    && (self.prewarm.pauses.load(SeqCst) != 0 || self.prewarm.done.load(Acquire))
                {
                    flag = if self.prewarm.done.load(Acquire) {
                        self.prewarm.wake_cv.wait(flag).unwrap()
                    } else {
                        self.prewarm
                            .wake_cv
                            .wait_timeout(flag, Duration::from_millis(50))
                            .unwrap()
                            .0
                    };
                }
                *flag = false;
                continue;
            }
            // Keep at most ~64 background prefetch reads in flight so any arriving request sees
            // near-instant NVMe preemption while idle streaming still saturates 4 io_uring workers.
            match self.warm_step_bounded(16, 64) {
                WarmStepStatus::Issued(_) => {
                    logged_done = false;
                    std::thread::yield_now();
                }
                WarmStepStatus::WaitingIo => {
                    std::thread::sleep(Duration::from_millis(2));
                }
                WarmStepStatus::Yielded => {
                    // Inference started; outer loop will park cleanly on wake_cv.
                }
                WarmStepStatus::Complete => {
                    if !logged_done {
                        // Inference may already own the pools after completion.
                        let total_l = self.geom.len();
                        let warm_l = if self.is_fully_resident() { total_l } else { 0 };
                        eprintln!(
                            "qwen4-prewarm: complete ({warm_l}/{total_l} layers all_warm, quota={}/{EXPERTS}, {:.2}s)",
                            self.quota_per_layer,
                            t0.elapsed().as_secs_f64(),
                        );
                        logged_done = true;
                    }
                }
            }
        }
    }

    /// Execute ONE preemptible pre-warm micro-step: acquires `prewarm.lock`, checks pauses and `stop`,
    /// pre-touches anonymous CPU-arena pages and queues up to `max_reqs` low-priority `io_uring`
    /// `Prefetch` reads (priority hot-hint experts first, then ascending `warm_cursor` experts),
    /// and advances `pool.warm_cursor` / `pool.all_warm`.
    pub fn warm_step(&self, max_reqs: usize) -> WarmStepStatus {
        self.warm_step_bounded(max_reqs, usize::MAX)
    }

    fn warm_step_bounded(&self, max_reqs: usize, max_inflight: usize) -> WarmStepStatus {
        let _lock = self.prewarm.lock.lock().unwrap();
        if self.stq.stream_r4
            || self.stq.active()
            || self.prewarm.pauses.load(SeqCst) != 0
            || self.prewarm.stop.load(SeqCst)
        {
            return WarmStepStatus::Yielded;
        }
        // A background step may have passed its outer check just before
        // release_cpu_arena parked the worker. Recheck under the pool lock.
        if self.prewarm.done.load(Acquire) && max_inflight != usize::MAX {
            return WarmStepStatus::Complete;
        }
        self.warm_locked(max_reqs, max_inflight)
    }

    /// A cold layer makes the resident graph fall back, while already warm
    /// layers may still dispatch grouped Metal. Finish publication before
    /// dispatch so request timing cannot select a different arithmetic path.
    /// Drive I/O ourselves even if the worker is disabled or parked after idle.
    pub fn pause_for_resident_prefill(&self) -> Result<PrewarmPauseGuard, String> {
        let pause = self.pause_prewarm();
        if self.stq.active()
            || !self.is_fully_resident()
            || self.prewarm.resident_ready.load(Acquire)
        {
            return Ok(pause);
        }
        let deadline = Instant::now() + Duration::from_secs(120);
        loop {
            if self.prewarm.stop.load(SeqCst) || Instant::now() >= deadline {
                return Err("Qwen4 resident expert prefill interrupted or timed out".into());
            }
            let status = {
                let _lock = self.prewarm.lock.lock().unwrap();
                self.warm_locked(16, 64)
            };
            match status {
                WarmStepStatus::Complete => return Ok(pause),
                WarmStepStatus::WaitingIo => std::thread::sleep(Duration::from_millis(1)),
                WarmStepStatus::Issued(_) => continue,
                WarmStepStatus::Yielded => unreachable!(),
            }
        }
    }

    // Snapshot only READY CPU slots while prewarm owns the pools. The
    // advisory worker never borrows mutable routing or residency metadata.
    #[cfg(target_os = "linux")]
    fn collapse_preloaded(&self, pools: &[LayerPool]) {
        let Some(arena) = &self._arena else { return };
        // Avoid competing with both NVMe readers for a rotating partial cache.
        if self.prewarm.streamed_x_plus
            && !std::env::var("OXE_THP_COLLAPSE").is_ok_and(|s| s.trim().eq_ignore_ascii_case("on"))
        {
            return;
        }
        let mut worker = self.prewarm.collapse.lock().unwrap();
        let bytes = pools.iter().map(|p| (p.main_n - p.hot_n) * p.slot).sum();
        if worker.is_some() || !sched::thp::enabled(bytes) {
            return;
        }

        // build_sidecar already advises each copied GGUF gate/up/down range.
        // Prewarm reads the expert-only R4 file, never dense or MTP shards.
        let fd = self.sidecar_fd;
        let mut records = Vec::new();
        let mut spans: Vec<std::ops::Range<usize>> = Vec::new();
        for (p, g) in pools.iter().zip(&self.geom) {
            if p.main_n == p.hot_n {
                continue;
            }
            let start = p.cpu_base.addr();
            let end = start + (p.main_n - p.hot_n) * p.slot;
            if start < arena.ptr.addr() || end > arena.ptr.addr() + arena.len {
                return;
            }
            if let Some(last) = spans.last_mut().filter(|r| r.end == start) {
                last.end = end;
            } else {
                spans.push(start..end);
            }
            p.cpu_records(g.base_off, &mut records);
        }
        *worker = sched::thp::Worker::start("qwen4", move |pass| {
            for (mut off, mut len) in records {
                while len > 0 && !pass.stopped() {
                    let n = len.min(64 << 20);
                    // SAFETY: validated sidecar geometry. Drop joins this
                    // worker before closing the read-only descriptor.
                    if let Ok(offset) = libc::off_t::try_from(off) {
                        unsafe {
                            libc::posix_fadvise(
                                fd,
                                offset,
                                n as libc::off_t,
                                libc::POSIX_FADV_DONTNEED,
                            )
                        };
                    }
                    off += n as u64;
                    len -= n;
                }
            }
            for span in spans {
                // SAFETY: the spans are inside the live anonymous arena.
                // Release and Drop both join before discarding pages.
                unsafe { pass.collapse(span.start as *mut u8, span.len()) };
            }
        });
    }

    // Caller holds prewarm.lock and owns the pools, either as the background
    // worker with no inference active or on the paused engine thread.
    fn warm_locked(&self, max_reqs: usize, max_inflight: usize) -> WarmStepStatus {
        struct ClearInStep<'a>(&'a AtomicBool);
        impl Drop for ClearInStep<'_> {
            fn drop(&mut self) {
                self.0.store(false, SeqCst);
            }
        }
        self.prewarm.in_step.store(true, SeqCst);
        let _clear = ClearInStep(&self.prewarm.in_step);

        // SAFETY: exclusive access per the caller contract above.
        let pools = unsafe { &mut *self.pools.get() };

        // Exact in-flight cap: never queue more than `max_inflight` PENDING slots across all layers
        // (immune to Prefetch->Demand promotions or retries).
        if max_inflight < usize::MAX {
            let mut pending = 0usize;
            'scan: for p in pools.iter() {
                for st in p.state.iter() {
                    if st.load(Acquire) == PENDING {
                        pending += 1;
                        if pending >= max_inflight {
                            break 'scan;
                        }
                    }
                }
            }
            if pending >= max_inflight {
                return WarmStepStatus::WaitingIo;
            }
        }

        let mut reqs = Vec::with_capacity(max_reqs.min(64));
        let mut issued = 0usize;

        // Phase 1: drain priority LFU hot-hint queue first so hottest Zipfian experts land in
        // zero-copy `rpcmem` `[0..hot_n)` and Main LFU before sequential cold-fill.
        if issued < max_reqs {
            let mut pq = self.prewarm.priority.lock().unwrap();
            while issued < max_reqs {
                let Some((l_u16, e_u16)) = pq.pop_front() else {
                    break;
                };
                let (l, e) = (l_u16 as usize, e_u16 as usize);
                if l >= pools.len() || e >= EXPERTS {
                    continue;
                }
                if pools[l].warm_enqueue_expert(
                    e,
                    true,
                    true,
                    self.sidecar_fd,
                    &self.geom[l],
                    &mut reqs,
                ) {
                    issued += 1;
                }
            }
        }

        // Phase 2: sequential cold-fill across layers starting from `layer_cursor` and each
        // layer's `warm_cursor`, advancing `pool.warm_cursor` / `pool.all_warm` monotonically.
        let n_layers = pools.len();
        if n_layers > 0 && issued < max_reqs {
            let start_l = self.prewarm.layer_cursor.load(Relaxed) % n_layers;
            let mut next_l = start_l;
            for step in 0..n_layers {
                if issued >= max_reqs {
                    break;
                }
                let l = (start_l + step) % n_layers;
                let pool = &mut pools[l];
                pool.refresh_all_warm();
                if pool.all_warm {
                    next_l = (l + 1) % n_layers;
                    continue;
                }
                let scan_start = if pool.n == EXPERTS {
                    pool.warm_cursor
                } else {
                    0
                };
                let mut layer_full = true;
                for e in scan_start..EXPERTS {
                    if issued >= max_reqs {
                        layer_full = false;
                        break;
                    }
                    if pool.map[e] >= 0 {
                        continue;
                    }
                    if pool.warm_enqueue_expert(
                        e,
                        false,
                        false,
                        self.sidecar_fd,
                        &self.geom[l],
                        &mut reqs,
                    ) {
                        issued += 1;
                    } else {
                        break;
                    }
                }
                next_l = if layer_full { (l + 1) % n_layers } else { l };
            }
            self.prewarm.layer_cursor.store(next_l, Relaxed);
        }

        if !reqs.is_empty() {
            if reqs.len() > 1 {
                reqs.sort_unstable_by_key(|r| r.off);
            }
            self.io.push_batch(&mut reqs);
        }

        let all_complete = pools.iter_mut().all(|p| p.is_warm_complete());
        if all_complete {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            if pools.len() == LAYERS
                && self.geom.len() == LAYERS
                && pools.iter().zip(&self.geom).all(|(p, g)| {
                    p.all_warm
                        && p.n == EXPERTS
                        && p.hot_n == 0
                        && p.slot == g.slot
                        && g.metal_formats().is_some()
                })
                && metal_slru_mb() == 0
                && pools[0].metal_set.0.is_null()
                && metal_step_enabled()
            {
                unsafe extern "C" {
                    fn fg_metal_prewarm_experts(
                        bases: *const *mut u8,
                        slots: *const usize,
                        views: *mut *mut c_void,
                    ) -> *mut c_void;
                }
                let bases: [*mut u8; LAYERS] = std::array::from_fn(|i| pools[i].cpu_base);
                let slots: [usize; LAYERS] = std::array::from_fn(|i| pools[i].slot);
                let mut views = [std::ptr::null_mut(); LAYERS];
                // SAFETY: the lock excludes all pool users. Each validated CPU
                // arena contains 256 slots and outlives its retained no-copy view.
                // The synchronous call publishes all 40 views or none.
                let set = unsafe {
                    fg_metal_prewarm_experts(bases.as_ptr(), slots.as_ptr(), views.as_mut_ptr())
                };
                if !set.is_null() {
                    for (pool, view) in pools.iter_mut().zip(views) {
                        pool.metal_view = MetalExpertView(UnsafeCell::new(view));
                    }
                    pools[0].metal_set = MetalResidency(set);
                }
            }
            #[cfg(target_os = "linux")]
            self.collapse_preloaded(pools);
            self.prewarm
                .resident_ready
                .store(self.is_fully_resident(), Release);
            self.prewarm.done.store(true, Release);
            WarmStepStatus::Complete
        } else if issued > 0 {
            WarmStepStatus::Issued(issued)
        } else {
            WarmStepStatus::WaitingIo
        }
    }

    /// Return `(layers_all_warm, total_layers)` for diagnostics and tests.
    pub fn warm_progress(&self) -> (usize, usize) {
        let _lock = self.prewarm.lock.lock().unwrap();
        // SAFETY: serialized under `prewarm.lock` when called from control/prewarm thread.
        let pools = unsafe { &*self.pools.get() };
        let warm = pools.iter().filter(|p| p.all_warm).count();
        (warm, pools.len())
    }

    fn with_paused_pools<T>(&self, read: impl FnOnce(&[LayerPool]) -> T) -> T {
        let _pause = self.pause_prewarm();
        // SAFETY: `pause_prewarm` guarantees exclusive access to `self.pools` on the engine thread.
        let pools = unsafe { &*self.pools.get() };
        read(pools)
    }

    /// Expert slots still able to fault in after the HTTP admission check.
    /// The DMA hot tier is already allocated. Only count private arena pages.
    pub fn pending_arena_bytes(&self) -> usize {
        self.with_paused_pools(|pools| {
            pools.iter().fold(0usize, |bytes, p| {
                let cold = p.state[p.hot_n..]
                    .iter()
                    .filter(|s| s.load(Acquire) != READY)
                    .count();
                bytes.saturating_add(cold.saturating_mul(p.slot))
            })
        })
    }

    /// Snapshot each layer's top LFU expert IDs (`pool.cnt[]`) in rank-major order (`(layer, expert)`)
    /// for `--flash-hotset` / `Engine::warm_hint()` persistence. Top-`hot_n` experts per layer
    /// always appear first so restoring populates zero-copy `rpcmem` slots `[0..hot_n)` first.
    pub fn warm_hint_list(&self) -> Vec<(u16, u16)> {
        self.with_paused_pools(|pools| {
            let mut per_layer: Vec<Vec<u16>> = Vec::with_capacity(pools.len());
            let mut max_rank = 0usize;
            for pool in pools.iter() {
                let limit = if pool.hot_n > 0 {
                    pool.hot_n.max(pool.main_n.min(64))
                } else {
                    pool.main_n
                };
                let top = pool.top_lfu_experts(limit);
                max_rank = max_rank.max(top.len());
                per_layer.push(top);
            }
            let mut out = Vec::new();
            for rank in 0..max_rank {
                for (l, top) in per_layer.iter().enumerate() {
                    if let Some(&e) = top.get(rank) {
                        out.push((l as u16, e));
                    }
                }
            }
            out
        })
    }

    /// Restore persisted `(layer, expert)` LFU hot-set hints: immediately queues an initial
    /// non-blocking `io_uring` `Prefetch` burst into empty hot/Main slots (seeding `cnt[e] >= 1`)
    /// and places any remainder at the head of the background pre-warm priority queue.
    pub fn apply_warm_hint_list(&self, pairs: &[(u16, u16)]) -> usize {
        if self.stq.stream_r4 || self.stq.active() {
            return 0;
        }
        let _pause = self.pause_prewarm();
        // SAFETY: `pause_prewarm` guarantees exclusive access to `self.pools` on the engine thread.
        let pools = unsafe { &mut *self.pools.get() };
        let mut seen = vec![[false; EXPERTS]; pools.len()];
        let mut reqs = Vec::with_capacity(64);
        let mut immediate = 0usize;
        let mut deferred = Vec::new();
        const IMMEDIATE_BURST: usize = 64;
        for &(l_u16, e_u16) in pairs {
            let (l, e) = (l_u16 as usize, e_u16 as usize);
            if l >= pools.len() || e >= EXPERTS || seen[l][e] {
                continue;
            }
            seen[l][e] = true;
            if immediate < IMMEDIATE_BURST {
                if pools[l].warm_enqueue_expert(
                    e,
                    true,
                    true,
                    self.sidecar_fd,
                    &self.geom[l],
                    &mut reqs,
                ) {
                    immediate += 1;
                }
            } else {
                deferred.push((l_u16, e_u16));
            }
        }
        if !reqs.is_empty() {
            if reqs.len() > 1 {
                reqs.sort_unstable_by_key(|r| r.off);
            }
            self.io.push_batch(&mut reqs);
        }
        let deferred_n = deferred.len();
        if deferred_n > 0 {
            let mut pq = self.prewarm.priority.lock().unwrap();
            for pair in deferred.into_iter().rev() {
                pq.push_front(pair);
            }
            self.prewarm.done.store(false, Release);
        }
        immediate + deferred_n
    }

    /// Attach `fg_ctx` mid-verify lane-dropping handles (`active_lanes`, `lane_surv[16]`,
    /// `lane_drop_enabled`) so `expert_cb` can shrink `active_lanes` before cold NVMe IO or
    /// expert GEMV when trailing verify lanes have low cumulative survival probability.
    ///
    /// # Safety
    /// All pointers must remain valid for the lifetime of the attached `GraphCtx` (or be cleared
    /// to null before dropping `GraphCtx`).
    pub unsafe fn set_verify_drop_handles(
        &mut self,
        active_lanes: *mut i32,
        lane_surv: *const f32,
        drop_enabled: *const u8,
    ) {
        self.verify_active_lanes = active_lanes as *mut std::sync::atomic::AtomicI32;
        self.verify_lane_surv = lane_surv;
        self.verify_drop_enabled = drop_enabled;
    }

    /// Attach `fg_ctx::drop_layer` atomic pointer so `publish_verify_lanes` directly records the
    /// earliest layer that shrank `active_lanes` during mid-verify lane dropping.
    ///
    /// # Safety
    /// Pointer must remain valid for the lifetime of the attached `GraphCtx` (or be cleared to null).
    pub unsafe fn set_verify_drop_layer_handle(&mut self, drop_layer: *mut i32) {
        self.verify_drop_layer = drop_layer as *mut std::sync::atomic::AtomicI32;
    }

    #[inline]
    unsafe fn active_verify_survival(&self, nt_eff: usize, pool: &LayerPool) -> Option<&[f32]> {
        if !(2..=MAX_DECODE_TOKENS).contains(&nt_eff)
            || pool.all_warm
            || pool.n >= EXPERTS
            || self.verify_lane_surv.is_null()
            || self.verify_drop_enabled.is_null()
            || *self.verify_drop_enabled == 0
        {
            return None;
        }
        Some(std::slice::from_raw_parts(self.verify_lane_surv, nt_eff))
    }

    #[inline]
    unsafe fn plan_shrink_verify_lanes(
        &self,
        c: &FgExpertCall,
        nt: usize,
        pool: &LayerPool,
    ) -> usize {
        if nt <= 2
            || self.verify_active_lanes.is_null()
            || self.verify_lane_surv.is_null()
            || self.verify_drop_enabled.is_null()
            || !mid_verify_drop_enabled_env()
        {
            return nt;
        }
        if *self.verify_drop_enabled == 0 {
            return nt;
        }
        let cur = (*self.verify_active_lanes)
            .load(Acquire)
            .clamp(1, nt as i32) as usize;
        if cur <= 2 {
            return cur;
        }
        let surv = std::slice::from_raw_parts(self.verify_lane_surv, cur);
        let routes = |t: usize| -> [i32; TOP_K] {
            // Same strided router output as the expert callback, within cur <= nt.
            let row = (c.ids as *const u8).add(t * c.ids_nb1) as *const i32;
            std::array::from_fn(|s| *row.add(s))
        };
        if self.route_forest {
            return kernels_sys::forest::priced_width(surv, routes, |e| {
                pool.all_warm || pool.is_resident(e)
            })
            .max(2);
        }
        decide_mid_verify_active_lanes(
            cur,
            pool.all_warm,
            surv,
            |t| routes(t).map(|e| e as usize),
            |e| pool.is_resident(e),
        )
    }

    #[inline]
    unsafe fn publish_verify_lanes(&self, layer: usize, nt_eff: usize, prev_nt: usize) {
        if nt_eff < prev_nt && !self.verify_active_lanes.is_null() {
            (*self.verify_active_lanes).store(nt_eff as i32, Release);
            if !self.verify_drop_layer.is_null() {
                (*self.verify_drop_layer).fetch_min(layer as i32, AcqRel);
            }
        }
    }

    #[inline]
    unsafe fn maybe_shrink_verify_lanes(
        &self,
        c: &FgExpertCall,
        nt: usize,
        pool: &LayerPool,
    ) -> usize {
        let nt_eff = self.plan_shrink_verify_lanes(c, nt, pool);
        self.publish_verify_lanes(c.il as usize, nt_eff, nt);
        nt_eff
    }

    /// Attach a live `Qwen4NpuPrefill` handle so batched prefill (`FG_EXP_BATCH`) can offload hot
    /// routed experts to Hexagon HMX (`OXN_OP_MOE_FFN`) in parallel with CPU cold experts.
    ///
    /// # Safety
    /// `npu` must remain valid and pinned in memory for the entire lifetime of `self`.
    #[cfg(feature = "npu-prefill")]
    pub unsafe fn set_npu(&mut self, npu: *const crate::npu_prefill::Qwen4NpuPrefill) {
        self.npu = Some(npu);
    }

    /// Convert one token row (`k` f32s, `k % 8 == 0`) to row-major IEEE fp16 (`u16`) for Wave 9
    /// `OXN_MOE_F_GATHER_ROWS`, returning `false` if any element is non-finite or overflows fp16.
    ///
    /// # Safety
    /// `src` must be readable for `k` floats and `dst` must be writable for `k` `u16` elements.
    #[cfg(feature = "npu-prefill")]
    unsafe fn pack_moe_x_rowmajor_row(src: *const f32, k: usize, dst: *mut u16) -> bool {
        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::{
                uint16x8_t, vandq_u16, vceqq_u16, vdupq_n_u16, vld1q_f32, vmaxvq_u16, vorrq_u16,
                vst1q_u16,
            };
            let exp_m = vdupq_n_u16(0x7c00);
            let mut bad = vdupq_n_u16(0);
            let mut i = 0usize;
            while i + 8 <= k {
                let a0 = vld1q_f32(src.add(i));
                let a1 = vld1q_f32(src.add(i + 4));
                let ha: uint16x8_t;
                core::arch::asm!(
                    "fcvtn  {0:v}.4h, {1:v}.4s",
                    "fcvtn2 {0:v}.8h, {2:v}.4s",
                    out(vreg) ha,
                    in(vreg) a0,
                    in(vreg) a1,
                    options(pure, nomem, nostack),
                );
                bad = vorrq_u16(bad, vceqq_u16(vandq_u16(ha, exp_m), exp_m));
                vst1q_u16(dst.add(i), ha);
                i += 8;
            }
            if vmaxvq_u16(bad) != 0 {
                return false;
            }
            if i < k {
                let sr = std::slice::from_raw_parts(src.add(i), k - i);
                let dr = std::slice::from_raw_parts_mut(dst.add(i), k - i);
                oxn::tiles::f32s_to_halfs(sr, dr);
                if dr.iter().any(|&h| (h & 0x7c00) == 0x7c00) {
                    return false;
                }
            }
            true
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let sr = std::slice::from_raw_parts(src, k);
            let dr = std::slice::from_raw_parts_mut(dst, k);
            oxn::tiles::f32s_to_halfs(sr, dr);
            !dr.iter().any(|&h| (h & 0x7c00) == 0x7c00)
        }
    }

    /// Pack one 32-row tile `rt` of `pairs` from `c.src` directly into row-major fp16 HMX tile
    /// `dst_x + rt * (N_EMBD/32) * 1024` in a single NEON pass (zero stack buffer, zero scalar scan).
    #[cfg(feature = "npu-prefill")]
    unsafe fn pack_expert_x_tile(
        src_base: *const f32,
        src_nb2: usize,
        pairs: &[(u32, u32)],
        rt: usize,
        dst_x: *mut u16,
    ) -> bool {
        const NKT: usize = N_EMBD / 32;
        let np = pairs.len();
        let m_base = rt * 32;
        let tile_rt = dst_x.add(rt * NKT * 1024);

        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::{
                uint16x8_t, uint16x8x2_t, vandq_u16, vceqq_u16, vdupq_n_u16, vld1q_f32, vmaxvq_u16,
                vorrq_u16, vst2q_u16,
            };
            let exp_m = vdupq_n_u16(0x7c00);
            let zero = vdupq_n_u16(0);
            let mut bad = zero;
            for p in 0..16 {
                let m0 = m_base + 2 * p;
                let m1 = m0 + 1;
                if m0 >= np {
                    for kt in 0..NKT {
                        let tp = tile_rt.add(kt * 1024 + p * 64);
                        for c in 0..4 {
                            vst2q_u16(tp.add(c * 16), uint16x8x2_t(zero, zero));
                        }
                    }
                    continue;
                }
                let r0 = (src_base as *const u8).add(pairs[m0].0 as usize * src_nb2) as *const f32;
                let r1 = if m1 < np {
                    (src_base as *const u8).add(pairs[m1].0 as usize * src_nb2) as *const f32
                } else {
                    std::ptr::null()
                };
                if !r1.is_null() {
                    for kt in 0..NKT {
                        let tp = tile_rt.add(kt * 1024 + p * 64);
                        let k0 = kt * 32;
                        for c in 0..4 {
                            let off = k0 + c * 8;
                            let a0 = vld1q_f32(r0.add(off));
                            let a1 = vld1q_f32(r0.add(off + 4));
                            let b0 = vld1q_f32(r1.add(off));
                            let b1 = vld1q_f32(r1.add(off + 4));
                            let ha: uint16x8_t;
                            let hb: uint16x8_t;
                            core::arch::asm!(
                                "fcvtn  {0:v}.4h, {2:v}.4s",
                                "fcvtn2 {0:v}.8h, {3:v}.4s",
                                "fcvtn  {1:v}.4h, {4:v}.4s",
                                "fcvtn2 {1:v}.8h, {5:v}.4s",
                                out(vreg) ha,
                                out(vreg) hb,
                                in(vreg) a0,
                                in(vreg) a1,
                                in(vreg) b0,
                                in(vreg) b1,
                                options(pure, nomem, nostack),
                            );
                            bad = vorrq_u16(bad, vceqq_u16(vandq_u16(ha, exp_m), exp_m));
                            bad = vorrq_u16(bad, vceqq_u16(vandq_u16(hb, exp_m), exp_m));
                            vst2q_u16(tp.add(c * 16), uint16x8x2_t(ha, hb));
                        }
                    }
                } else {
                    for kt in 0..NKT {
                        let tp = tile_rt.add(kt * 1024 + p * 64);
                        let k0 = kt * 32;
                        for c in 0..4 {
                            let off = k0 + c * 8;
                            let a0 = vld1q_f32(r0.add(off));
                            let a1 = vld1q_f32(r0.add(off + 4));
                            let ha: uint16x8_t;
                            core::arch::asm!(
                                "fcvtn  {0:v}.4h, {1:v}.4s",
                                "fcvtn2 {0:v}.8h, {2:v}.4s",
                                out(vreg) ha,
                                in(vreg) a0,
                                in(vreg) a1,
                                options(pure, nomem, nostack),
                            );
                            bad = vorrq_u16(bad, vceqq_u16(vandq_u16(ha, exp_m), exp_m));
                            vst2q_u16(tp.add(c * 16), uint16x8x2_t(ha, zero));
                        }
                    }
                }
            }
            vmaxvq_u16(bad) == 0
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut h0 = [0u16; N_EMBD];
            let mut h1 = [0u16; N_EMBD];
            for p in 0..16 {
                let m0 = m_base + 2 * p;
                let m1 = m0 + 1;
                if m0 < np {
                    let r0 = std::slice::from_raw_parts(
                        (src_base as *const u8).add(pairs[m0].0 as usize * src_nb2) as *const f32,
                        N_EMBD,
                    );
                    oxn::tiles::f32s_to_halfs(r0, &mut h0);
                    if h0.iter().any(|&h| (h & 0x7c00) == 0x7c00) {
                        return false;
                    }
                } else {
                    h0.fill(0);
                }
                if m1 < np {
                    let r1 = std::slice::from_raw_parts(
                        (src_base as *const u8).add(pairs[m1].0 as usize * src_nb2) as *const f32,
                        N_EMBD,
                    );
                    oxn::tiles::f32s_to_halfs(r1, &mut h1);
                    if h1.iter().any(|&h| (h & 0x7c00) == 0x7c00) {
                        return false;
                    }
                } else {
                    h1.fill(0);
                }
                for kt in 0..NKT {
                    let tile_p = tile_rt.add(kt * 1024 + p * 64);
                    let k0 = kt * 32;
                    for k in 0..32 {
                        *tile_p.add(2 * k) = h0[k0 + k];
                        *tile_p.add(2 * k + 1) = h1[k0 + k];
                    }
                }
            }
            true
        }
    }

    /// Pack all `r_tiles` of `pairs` into `dst_x` (used by unit tests).
    #[cfg(all(test, feature = "npu-prefill"))]
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    unsafe fn pack_expert_x_tiles(
        src_base: *const f32,
        src_nb2: usize,
        pairs: &[(u32, u32)],
        dst_x: *mut u16,
    ) -> bool {
        let r_tiles = pairs.len().div_ceil(32);
        for rt in 0..r_tiles {
            if !Self::pack_expert_x_tile(src_base, src_nb2, pairs, rt, dst_x) {
                return false;
            }
        }
        true
    }

    /// Unpack one 32-row fp16 HMX output tile `rt` directly to `c.dst[tok, slot]` in a single
    /// NEON pass (zero stack buffer, zero scalar scan).
    #[cfg(feature = "npu-prefill")]
    unsafe fn unpack_expert_y_tile(
        src_y: *const u16,
        pairs: &[(u32, u32)],
        rt: usize,
        dst_base: *mut u8,
        dst_nb1: usize,
        dst_nb2: usize,
    ) -> bool {
        const NKT: usize = N_EMBD / 32;
        let np = pairs.len();
        let m_base = rt * 32;
        let tile_rt = src_y.add(rt * NKT * 1024);

        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::{
                float32x4_t, vandq_u16, vceqq_u16, vdupq_n_u16, vld2q_u16, vmaxvq_u16, vorrq_u16,
                vst1q_f32,
            };
            let exp_m = vdupq_n_u16(0x7c00);
            let mut bad = vdupq_n_u16(0);
            for p in 0..16 {
                let m0 = m_base + 2 * p;
                if m0 >= np {
                    break;
                }
                let m1 = m0 + 1;
                let (tok0, slot0) = pairs[m0];
                let d0 =
                    dst_base.add(tok0 as usize * dst_nb2 + slot0 as usize * dst_nb1) as *mut f32;
                if m1 < np {
                    let (tok1, slot1) = pairs[m1];
                    let d1 = dst_base.add(tok1 as usize * dst_nb2 + slot1 as usize * dst_nb1)
                        as *mut f32;
                    for kt in 0..NKT {
                        let tp = tile_rt.add(kt * 1024 + p * 64);
                        let k0 = kt * 32;
                        for c in 0..4 {
                            let pair = vld2q_u16(tp.add(c * 16));
                            bad = vorrq_u16(bad, vceqq_u16(vandq_u16(pair.0, exp_m), exp_m));
                            bad = vorrq_u16(bad, vceqq_u16(vandq_u16(pair.1, exp_m), exp_m));
                            let a0: float32x4_t;
                            let a1: float32x4_t;
                            let b0: float32x4_t;
                            let b1: float32x4_t;
                            core::arch::asm!(
                                "fcvtl  {0:v}.4s, {4:v}.4h",
                                "fcvtl2 {1:v}.4s, {4:v}.8h",
                                "fcvtl  {2:v}.4s, {5:v}.4h",
                                "fcvtl2 {3:v}.4s, {5:v}.8h",
                                out(vreg) a0,
                                out(vreg) a1,
                                out(vreg) b0,
                                out(vreg) b1,
                                in(vreg) pair.0,
                                in(vreg) pair.1,
                                options(pure, nomem, nostack),
                            );
                            let off = k0 + c * 8;
                            vst1q_f32(d0.add(off), a0);
                            vst1q_f32(d0.add(off + 4), a1);
                            vst1q_f32(d1.add(off), b0);
                            vst1q_f32(d1.add(off + 4), b1);
                        }
                    }
                } else {
                    for kt in 0..NKT {
                        let tp = tile_rt.add(kt * 1024 + p * 64);
                        let k0 = kt * 32;
                        for c in 0..4 {
                            let pair = vld2q_u16(tp.add(c * 16));
                            bad = vorrq_u16(bad, vceqq_u16(vandq_u16(pair.0, exp_m), exp_m));
                            let a0: float32x4_t;
                            let a1: float32x4_t;
                            core::arch::asm!(
                                "fcvtl  {0:v}.4s, {2:v}.4h",
                                "fcvtl2 {1:v}.4s, {2:v}.8h",
                                out(vreg) a0,
                                out(vreg) a1,
                                in(vreg) pair.0,
                                options(pure, nomem, nostack),
                            );
                            let off = k0 + c * 8;
                            vst1q_f32(d0.add(off), a0);
                            vst1q_f32(d0.add(off + 4), a1);
                        }
                    }
                }
            }
            vmaxvq_u16(bad) == 0
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut h0 = [0u16; N_EMBD];
            let mut h1 = [0u16; N_EMBD];
            for p in 0..16 {
                let m0 = m_base + 2 * p;
                if m0 >= np {
                    break;
                }
                let m1 = m0 + 1;
                for kt in 0..NKT {
                    let tile_p = tile_rt.add(kt * 1024 + p * 64);
                    let k0 = kt * 32;
                    for k in 0..32 {
                        h0[k0 + k] = *tile_p.add(2 * k);
                        if m1 < np {
                            h1[k0 + k] = *tile_p.add(2 * k + 1);
                        }
                    }
                }
                if h0.iter().any(|&h| (h & 0x7c00) == 0x7c00) {
                    return false;
                }
                let (tok0, slot0) = pairs[m0];
                let d0 = std::slice::from_raw_parts_mut(
                    dst_base.add(tok0 as usize * dst_nb2 + slot0 as usize * dst_nb1) as *mut f32,
                    N_EMBD,
                );
                oxn::tiles::halfs_to_f32s(&h0, d0);
                if m1 < np {
                    if h1.iter().any(|&h| (h & 0x7c00) == 0x7c00) {
                        return false;
                    }
                    let (tok1, slot1) = pairs[m1];
                    let d1 = std::slice::from_raw_parts_mut(
                        dst_base.add(tok1 as usize * dst_nb2 + slot1 as usize * dst_nb1)
                            as *mut f32,
                        N_EMBD,
                    );
                    oxn::tiles::halfs_to_f32s(&h1, d1);
                }
            }
            true
        }
    }

    /// Unpack all `r_tiles` of `pairs` (used by unit tests).
    #[cfg(all(test, feature = "npu-prefill"))]
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    unsafe fn unpack_expert_y_tiles(
        src_y: *const u16,
        pairs: &[(u32, u32)],
        dst_base: *mut u8,
        dst_nb1: usize,
        dst_nb2: usize,
    ) -> bool {
        let r_tiles = pairs.len().div_ceil(32);
        for rt in 0..r_tiles {
            if !Self::unpack_expert_y_tile(src_y, pairs, rt, dst_base, dst_nb1, dst_nb2) {
                return false;
            }
        }
        true
    }

    /// Discard pages backing the anonymous CPU expert arena when idle,
    /// preserving any already-resident zero-copy `rpcmem` hot tier `[0..hot_n)` intact while
    /// resetting CPU-arena slots `[hot_n..n)` so the next request re-streams only cold CPU experts.
    /// Must only be called when no inference callback is active on this engine.
    pub fn release_pages(&self) {
        if let Err(e) = self.release_cpu_arena(false) {
            eprintln!("qwen4: {e}");
        }
    }

    fn release_cpu_arena(&self, for_stq: bool) -> Result<(), String> {
        let _pause = self.pause_prewarm();
        #[cfg(target_os = "linux")]
        drop(self.prewarm.collapse.lock().unwrap().take());
        self.prewarm.resident_ready.store(false, Release);
        // Keep background pre-warm parked after explicit idle memory release so pages stay freed
        // until a new request or warm-hint restore runs.
        self.prewarm.done.store(true, Release);
        // SAFETY: caller guarantees exclusive quiesced access; drain any in-flight `PENDING`
        // slot reads and reset CPU-arena slots `[hot_n..n)` before discarding CPU-arena pages so
        // `all_warm` / `READY` entries can never observe zeroed memory, while keeping `rpcmem`
        // hot-tier `[0..hot_n)` entries valid (not backed by `self._arena`).
        unsafe {
            let pools = &mut *self.pools.get();
            for pool in pools.iter_mut() {
                // Idle eviction drops the optional compressed cold tier.
                // STQ is temporary, so preserve its original strict capacity.
                let vault = if for_stq { pool.vault.take() } else { None };
                pool.release_cpu_pages();
                pool.vault = vault.and_then(|mut v| v.discard_records().then_some(v));
            }
            let shared = &mut *self.sh.get();
            self.attn.reset();
            shared.spec_prefetch.reset_pending();
            shared.fetched_layer = usize::MAX;
            shared.b_prep_layer = usize::MAX;
            // Unregister any `IORING_REGISTER_BUFFERS` pinning `self._arena` BEFORE
            // `MADV_DONTNEED` discards PTEs, so subsequent `O_DIRECT` reads never DMA into
            // orphaned pinned physical pages.
            if !self.io.unregister_fixed_buffers() {
                return Err("could not unpin strict expert arena".into());
            }
            if let Some(ref arena) = self._arena {
                // Arena::new owns a page-aligned, private anonymous mapping.
                // Darwin advice alone can leave Metal-backed pages resident. Replace
                // exactly that mapping after draining readers and dropping every view.
                // Preserve all slot addresses and the arena's sole munmap ownership.
                #[cfg(target_os = "macos")]
                if libc::mmap(
                    arena.ptr.cast(),
                    arena.len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_FIXED | libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                    -1,
                    0,
                ) != libc::MAP_FAILED
                {
                    return Ok(());
                }
                // Linux keeps the VMA and its MADV_HUGEPAGE policy across
                // MADV_DONTNEED. Only Darwin replaces the mapping above.
                if libc::madvise(arena.ptr.cast(), arena.len, libc::MADV_DONTNEED) != 0 {
                    return Err(format!(
                        "discard strict expert pages: {}",
                        std::io::Error::last_os_error()
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn callback() -> crate::graph::ExpertFn {
        expert_cb
    }

    /// Limit extra cold reads to about one window of 16 UD-Q4 experts per
    /// layer assuming uniform routing. A window wider than per_token_cap
    /// goes through BATCH, which can split oversized unions into waves.
    pub fn speculative_cap(&self) -> usize {
        if self.stq.active() && self.stq.ox_configured() {
            return MAX_DECODE_TOKENS;
        }
        if self.is_fully_resident() || residency::WIDTH.is_some() {
            return self.per_token_cap();
        }
        Self::streaming_cap(self.quota_per_layer, self.avg_expert_bytes())
    }

    /// Scale speculative verification width with Zipfian cold-tail miss pressure.
    /// High-residency 32 GiB hosts (e.g. quota >= 170/256) keep full Burst-24
    /// width while 16 GiB SSD-streaming hosts stay bounded by cold read bytes.
    fn streaming_cap(quota: usize, bytes: usize) -> usize {
        let miss = (EXPERTS - quota) as u64;
        let cold = (bytes as u64) * (TOP_K as u64) * miss * miss / ((EXPERTS * EXPERTS) as u64);
        (1 + ((48u64 << 20) / cold.max(1)) as usize).min(MAX_DECODE_TOKENS)
    }

    #[inline]
    pub fn per_token_cap(&self) -> usize {
        // Reserve room for T * TOP_K distinct experts in one layer without self-eviction.
        ((self.quota_per_layer.saturating_sub(4)) / TOP_K)
            .clamp(1, MAX_DECODE_TOKENS)
            .min(residency::WIDTH.unwrap_or(MAX_DECODE_TOKENS))
    }

    #[inline]
    fn wait_ready(&self, e: Entry, c: &FgExpertCall) {
        if e.ready() {
            return;
        }
        let t0 = Instant::now();
        let mut spins = 0u32;
        while !e.ready() {
            if e.failed() {
                panic!(
                    "qwen4_experts: sidecar read failed: {:?}",
                    self.io.take_error()
                );
            }
            spins += 1;
            if spins < 64 {
                std::hint::spin_loop();
            } else {
                // A timer sleep adds wakeup latency to every cold expert. Yield
                // to the I/O worker and recheck as soon as it releases the CPU.
                std::thread::yield_now();
                if spins.is_multiple_of(64) && t0.elapsed() > WAIT_TIMEOUT {
                    panic!("qwen4_experts: timed out waiting for expert read");
                }
            }
        }
        if residency::ENABLED {
            residency::waited(c, e, t0);
        }
    }

    // Same complete expert entry and Q8_K row contract as run_whole_expert_l1.
    #[inline]
    unsafe fn try_gate_up(g: &LayerGeom, ent: *const u8, x: *const u8, dst: *mut f32) -> bool {
        let ExpertLayout::Repack8x8(ty) = g.gate_layout else {
            return false;
        };
        const { assert!(FF_EXP == 512 && N_EMBD == 2048) };
        // SAFETY: the validated entry stores two consecutive 512 x 2048
        // matrices. The worker supplies an exclusive FF_EXP output row.
        unsafe { kernels_sys::wave9::expert(ty, ent, ent.add(g.gate_bytes), x, dst) }
    }

    // Each lane owns a 256-float scratch tile per projection. For the wide
    // path this reuses the two existing 8 × 512 buffers as 16 × 256.
    #[inline]
    unsafe fn pack_expert(
        g: &LayerGeom,
        ent: *const u8,
        acts: &[*const u8],
        gate: *mut f32,
        up: *mut f32,
        aq: *mut u8,
    ) -> bool {
        let ExpertLayout::Repack8x8(ty) = g.gate_layout else {
            return false;
        };
        // The fused SwiGLU packer always emits Q8_K.
        if g.down_w.act() != Some(kernels_sys::ActType::Q8K) {
            return false;
        }
        let m = acts.len();
        if !(1..=16).contains(&m) {
            return false;
        }
        let mut gs = [std::ptr::null_mut(); 16];
        let mut us = gs;
        let mut dst = [std::ptr::null_mut(); 16];
        for i in 0..m {
            gs[i] = gate.add(i * 256);
            us[i] = up.add(i * 256);
            dst[i] = aq.add(i * 584);
        }
        // SAFETY: complete consecutive panels, private tiles and two
        // Q8_K output blocks per lane as in run_whole_expert_l1.
        kernels_sys::wave10::expert::<512>(
            ty,
            ent,
            ent.add(g.gate_bytes),
            acts,
            &gs[..m],
            &us[..m],
            &dst[..m],
        )
    }

    #[inline]
    unsafe fn run_whole_expert_l1(
        g: &LayerGeom,
        ent_ptr: *const u8,
        xq_ptr: *const u8,
        out_ptr: *mut f32,
    ) {
        let mut gate_local = std::mem::MaybeUninit::<[f32; FF_EXP]>::uninit();
        let mut up_local = std::mem::MaybeUninit::<[f32; FF_EXP]>::uninit();
        let mut act_local = std::mem::MaybeUninit::<[f32; FF_EXP]>::uninit();
        let mut aq_local = std::mem::MaybeUninit::<[u8; 2 * 292]>::uninit();
        let gate_ptr = gate_local.as_mut_ptr() as *mut f32;
        let up_ptr = up_local.as_mut_ptr() as *mut f32;
        let act_ptr = act_local.as_mut_ptr() as *mut f32;
        let aq_ptr = aq_local.as_mut_ptr() as *mut u8;
        if !Self::pack_expert(g, ent_ptr, &[xq_ptr], gate_ptr, up_ptr, aq_ptr) {
            if !Self::try_gate_up(g, ent_ptr, xq_ptr, act_ptr) {
                Self::matvec_r4_or_dot(
                    g.gate_w,
                    g.gate_layout,
                    N_EMBD,
                    ent_ptr,
                    0,
                    FF_EXP,
                    xq_ptr,
                    gate_ptr,
                );
                Self::matvec_r4_or_dot(
                    g.gate_w,
                    g.gate_layout,
                    N_EMBD,
                    ent_ptr.add(g.gate_bytes),
                    0,
                    FF_EXP,
                    xq_ptr,
                    up_ptr,
                );
                fg_vec_swiglu(FF_EXP as c_int, act_ptr, gate_ptr, up_ptr);
            }
            kernels_sys::quantize_row_raw(g.down_w.act().unwrap(), act_ptr, aq_ptr, FF_EXP);
        }
        Self::matvec_r4_or_dot(
            g.down_w,
            g.down_layout,
            FF_EXP,
            ent_ptr.add(2 * g.gate_bytes),
            0,
            N_EMBD,
            aq_ptr,
            out_ptr,
        );
    }

    // SAFETY: caller provides complete native rows, one activation of the
    // matching format per lane and disjoint outputs of at least rows floats.
    unsafe fn q2_rows(
        w: W,
        k: usize,
        weights: *const u8,
        rows: usize,
        acts: &[*const u8],
        outs: &[*mut f32],
    ) {
        kernel_decls! {
            fn fg_q2_rows(
                ty: c_int,
                k: usize,
                weights: *const u8,
                rows: usize,
                acts: *const *const u8,
                outs: *const *mut f32,
                lanes: usize,
            );
        }
        assert_eq!(acts.len(), outs.len());
        fg_q2_rows(
            w.ggml_type(),
            k,
            weights,
            rows,
            acts.as_ptr(),
            outs.as_ptr(),
            acts.len(),
        );
    }

    /// L1-fused T == 1 decode executor for ANY `nth >= 1` when all `TOP_K` experts are resident:
    /// - Wave 1 runs `full = (TOP_K / nth) * nth` whole experts completely in L1 (0 barriers,
    ///   0 shared scratch writes). For `nth >= TOP_K` or `TOP_K % nth == 0` (`nth = 1, 2, 4, 8, 12`),
    ///   all `TOP_K` experts finish with 0 barriers.
    /// - Wave 2 (only when `rem = TOP_K - full > 0`, e.g. `nth = 6` -> `rem = 2`) splits the
    ///   remaining tail experts contiguously in 8-row groups across all `nth` threads with ONE
    ///   barrier between Gate+Up and L1-local SwiGLU+Q8_K+Down (0 atomics, 0 DRAM `t1_aq`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_t1_l1_fused<F: Fn(usize) -> *const u8>(
        &self,
        g: &LayerGeom,
        c: &FgExpertCall,
        ith: usize,
        nth: usize,
        xq_ptr: *const u8,
        active_slots: &[u8],
        ent_ptr_for_slot: F,
    ) {
        let n_active = active_slots.len();
        if n_active == 0 {
            return;
        }
        let full = if nth >= n_active {
            n_active
        } else {
            (n_active / nth) * nth
        };
        let mut idx = ith;
        while idx < full {
            let slot = active_slots[idx] as usize;
            let ent_ptr = ent_ptr_for_slot(slot);
            let out = (c.dst as *mut u8).add(slot * c.dst_nb1) as *mut f32;
            Self::run_whole_expert_l1(g, ent_ptr, xq_ptr, out);
            idx += nth;
        }
        let rem = n_active - full;
        if rem == 0 {
            return;
        }

        const ROW_GRP: usize = 8;
        const GU_GRPS: usize = FF_EXP / ROW_GRP; // 64
        const DN_GRPS: usize = N_EMBD / ROW_GRP; // 256
        let sh = &*self.sh.get();
        let t1_gate = sh.t1_gate.as_ptr() as *mut f32;
        let t1_up = sh.t1_up.as_ptr() as *mut f32;
        debug_assert!(sh.t1_gate.len() >= TOP_K * FF_EXP && sh.t1_up.len() >= TOP_K * FF_EXP);

        let gu_total = rem * GU_GRPS;
        let g0 = gu_total * ith / nth;
        let g1 = gu_total * (ith + 1) / nth;
        let mut g_cur = g0;
        while g_cur < g1 {
            let ri = g_cur / GU_GRPS;
            let slot = active_slots[full + ri] as usize;
            let g_next = g1.min((ri + 1) * GU_GRPS);
            let r0 = (g_cur - ri * GU_GRPS) * ROW_GRP;
            let nr = (g_next - g_cur) * ROW_GRP;
            let ent_ptr = ent_ptr_for_slot(slot);
            Self::matvec_r4_or_dot(
                g.gate_w,
                g.gate_layout,
                N_EMBD,
                ent_ptr,
                r0,
                nr,
                xq_ptr,
                t1_gate.add(slot * FF_EXP + r0),
            );
            Self::matvec_r4_or_dot(
                g.gate_w,
                g.gate_layout,
                N_EMBD,
                ent_ptr.add(g.gate_bytes),
                r0,
                nr,
                xq_ptr,
                t1_up.add(slot * FF_EXP + r0),
            );
            g_cur = g_next;
        }

        self.barrier.wait(nth);

        let dn_total = rem * DN_GRPS;
        let d0 = dn_total * ith / nth;
        let d1 = dn_total * (ith + 1) / nth;
        let mut act_local = std::mem::MaybeUninit::<[f32; FF_EXP]>::uninit();
        let mut aq_local = std::mem::MaybeUninit::<[u8; 2 * 292]>::uninit();
        let act_ptr = act_local.as_mut_ptr() as *mut f32;
        let aq_ptr = aq_local.as_mut_ptr() as *mut u8;
        let mut cached_slot = usize::MAX;
        let mut d_cur = d0;
        while d_cur < d1 {
            let ri = d_cur / DN_GRPS;
            let slot = active_slots[full + ri] as usize;
            let d_next = d1.min((ri + 1) * DN_GRPS);
            let r0 = (d_cur - ri * DN_GRPS) * ROW_GRP;
            let nr = (d_next - d_cur) * ROW_GRP;
            if slot != cached_slot {
                fg_vec_swiglu(
                    FF_EXP as c_int,
                    act_ptr,
                    t1_gate.add(slot * FF_EXP),
                    t1_up.add(slot * FF_EXP),
                );
                kernels_sys::quantize_row_raw(g.down_w.act().unwrap(), act_ptr, aq_ptr, FF_EXP);
                cached_slot = slot;
            }
            let ent_ptr = ent_ptr_for_slot(slot);
            let out = ((c.dst as *mut u8).add(slot * c.dst_nb1) as *mut f32).add(r0);
            Self::matvec_r4_or_dot(
                g.down_w,
                g.down_layout,
                FF_EXP,
                ent_ptr.add(2 * g.gate_bytes),
                r0,
                nr,
                aq_ptr,
                out,
            );
            d_cur = d_next;
        }
    }

    #[inline]
    #[expect(clippy::too_many_arguments)]
    unsafe fn matvec_r4_or_dot(
        w: W,
        layout: ExpertLayout,
        k: usize,
        w_ptr: *const u8,
        r0: usize,
        nrows: usize,
        act: *const u8,
        out: *mut f32,
    ) {
        let rb = layout.row_bytes(w, k);
        match layout {
            ExpertLayout::Raw if matches!(w, W::Q2K | W::Q2_0) => {
                Self::q2_rows(w, k, w_ptr.add(r0 * rb), nrows, &[act], &[out]);
            }
            ExpertLayout::Lut4(kind) => {
                let acts = [act];
                let outs = [out];
                ffi::pf_expert_lut4_vl(
                    kind,
                    k as i64,
                    w_ptr.add(r0 * rb),
                    nrows as i64,
                    acts.as_ptr(),
                    outs.as_ptr(),
                    1,
                );
            }
            ExpertLayout::Repack8x8(qt) => {
                kernels_sys::gemv_1lane_raw(qt, k, out, w_ptr.add(r0 * rb), act, nrows);
            }
            ExpertLayout::R4(ty) => {
                if w == W::Iq3S {
                    ffi::pf_expert_iq3s_vl1(k as i64, w_ptr.add(r0 * rb), nrows as i64, act, out);
                } else {
                    ffi::ggml_cpu_expert_r4_gemv(
                        ty,
                        k as i64,
                        out,
                        w_ptr.add(r0 * rb),
                        act,
                        nrows as i64,
                    );
                }
            }
            ExpertLayout::Raw => {
                if w == W::Iq4Xs {
                    let acts = [act];
                    let outs = [out];
                    ffi::pf_expert_iq4xs_vl(
                        k as i64,
                        w_ptr.add(r0 * rb),
                        nrows as i64,
                        acts.as_ptr(),
                        outs.as_ptr(),
                        1,
                    );
                    return;
                }
                let gt = w.ggml_type();
                for r in 0..nrows {
                    fg_vec_dot(
                        gt,
                        k as c_int,
                        out.add(r),
                        w_ptr.add((r0 + r) * rb) as *const c_void,
                        act as *const c_void,
                    );
                }
            }
        }
    }

    #[inline]
    #[expect(clippy::too_many_arguments)]
    unsafe fn matvec_chunk_lanes(
        w: W,
        layout: ExpertLayout,
        k: usize,
        w_ptr: *const u8,
        r0: usize,
        nrows: usize,
        acts: &[*const u8],
        outs: &[*mut f32],
    ) {
        let rb = layout.row_bytes(w, k);
        // Each lane owns a complete activation and a disjoint output slice
        // already offset to this worker's first row. Only raw weights use rb.
        // Leave IQ4_XS to the faster 2-row x 4-lane SMMLA `pf_expert_iq4xs_vl`
        // kernel below, and skip Q8_0 below T=4 where single-column dot is faster.
        if matches!(layout, ExpertLayout::Raw)
            && matches!(w, W::Q8_0)
            && (4..=8).contains(&acts.len())
            && outs.len() >= acts.len()
            && crate::stream::fg_raw_expert_cols(
                w.ggml_type(),
                k as i64,
                w_ptr.add(r0 * rb),
                rb,
                nrows,
                acts.as_ptr(),
                outs.as_ptr(),
                acts.len(),
            ) != 0
        {
            return;
        }
        match layout {
            ExpertLayout::Raw if matches!(w, W::Q2K | W::Q2_0) => {
                Self::q2_rows(w, k, w_ptr.add(r0 * rb), nrows, acts, outs);
                return;
            }
            ExpertLayout::Lut4(kind) if !acts.is_empty() => {
                let wp = w_ptr.add(r0 * rb);
                let mut i = 0usize;
                while i < acts.len() {
                    let n = (acts.len() - i).min(kernels_sys::VL_WIDE_MAX_LANES);
                    ffi::pf_expert_lut4_vl(
                        kind,
                        k as i64,
                        wp,
                        nrows as i64,
                        acts[i..i + n].as_ptr(),
                        outs[i..i + n].as_ptr(),
                        n as c_int,
                    );
                    i += n;
                }
                return;
            }
            ExpertLayout::Repack8x8(qt) if acts.len() >= 2 => {
                let wp = w_ptr.add(r0 * rb);
                let max_vl = kernels_sys::vl_max_lanes_for(qt);
                let mut i = 0usize;
                let mut ok = true;
                while i < acts.len() {
                    let rem = acts.len() - i;
                    // Avoid a trailing 1-lane pass (e.g. 17 -> 15 + 2)
                    let n = if rem <= max_vl {
                        rem
                    } else if rem == max_vl + 1 {
                        rem - 2
                    } else {
                        max_vl
                    };
                    if n >= 2 {
                        if !kernels_sys::gemv_lanes_raw(
                            qt,
                            k,
                            &outs[i..i + n],
                            wp,
                            &acts[i..i + n],
                            nrows,
                        ) {
                            ok = false;
                            break;
                        }
                    } else {
                        kernels_sys::gemv_1lane_raw(qt, k, outs[i], wp, acts[i], nrows);
                    }
                    i += n;
                }
                if ok {
                    return;
                }
            }
            ExpertLayout::R4(ty) if acts.len() >= 2 && ffi::ggml_cpu_expert_r4_has_gemm() => {
                let wp = w_ptr.add(r0 * rb);
                let mut i = 0usize;
                while i < acts.len() {
                    let rem = acts.len() - i;
                    let n = if rem <= 4 {
                        rem
                    } else if rem == 5 {
                        3
                    } else {
                        4
                    };
                    if n == 1 {
                        if w == W::Iq3S {
                            ffi::pf_expert_iq3s_vl1(k as i64, wp, nrows as i64, acts[i], outs[i]);
                        } else {
                            ffi::ggml_cpu_expert_r4_gemv(
                                ty,
                                k as i64,
                                outs[i],
                                wp,
                                acts[i],
                                nrows as i64,
                            );
                        }
                    } else if n == 2 && w == W::Iq3S {
                        ffi::pf_expert_iq3s_vl2(
                            k as i64,
                            wp,
                            nrows as i64,
                            acts[i],
                            acts[i + 1],
                            outs[i],
                            outs[i + 1],
                        );
                    } else if n == 3 && w == W::Iq3S {
                        ffi::pf_expert_iq3s_vl3(
                            k as i64,
                            wp,
                            nrows as i64,
                            acts[i],
                            acts[i + 1],
                            acts[i + 2],
                            outs[i],
                            outs[i + 1],
                            outs[i + 2],
                        );
                    } else if n == 4 {
                        let a4: [*const u8; 4] = [acts[i], acts[i + 1], acts[i + 2], acts[i + 3]];
                        let o4: [*mut f32; 4] = [outs[i], outs[i + 1], outs[i + 2], outs[i + 3]];
                        ffi::ggml_cpu_expert_r4_gemm4(
                            ty,
                            k as i64,
                            o4.as_ptr(),
                            wp,
                            a4.as_ptr(),
                            nrows as i64,
                        );
                    } else {
                        // n in 2..=3 for non-IQ3_S R4 (e.g. IQ3_XXS): tile in 512-row strips for sink
                        let mut sink_uninit = std::mem::MaybeUninit::<[f32; 512]>::uninit();
                        let sink_ptr = sink_uninit.as_mut_ptr() as *mut f32;
                        let a4: [*const u8; 4] = [
                            acts[i],
                            acts[i + 1],
                            if n > 2 { acts[i + 2] } else { acts[i] },
                            acts[i],
                        ];
                        let mut sr = 0usize;
                        while sr < nrows {
                            let nr = (nrows - sr).min(512);
                            let o4: [*mut f32; 4] = [
                                outs[i].add(sr),
                                outs[i + 1].add(sr),
                                if n > 2 { outs[i + 2].add(sr) } else { sink_ptr },
                                sink_ptr,
                            ];
                            ffi::ggml_cpu_expert_r4_gemm4(
                                ty,
                                k as i64,
                                o4.as_ptr(),
                                wp.add(sr * rb),
                                a4.as_ptr(),
                                nr as i64,
                            );
                            sr += nr;
                        }
                    }
                    i += n;
                }
                return;
            }
            ExpertLayout::Raw if w == W::Iq4Xs && !acts.is_empty() => {
                let wp = w_ptr.add(r0 * rb);
                let mut i = 0usize;
                while i < acts.len() {
                    let rem = acts.len() - i;
                    let n = if rem <= 4 {
                        rem
                    } else if rem == 5 {
                        3
                    } else {
                        4
                    };
                    ffi::pf_expert_iq4xs_vl(
                        k as i64,
                        wp,
                        nrows as i64,
                        acts[i..i + n].as_ptr(),
                        outs[i..i + n].as_ptr(),
                        n as c_int,
                    );
                    i += n;
                }
                return;
            }
            _ => {}
        }
        for i in 0..acts.len() {
            Self::matvec_r4_or_dot(w, layout, k, w_ptr, r0, nrows, acts[i], outs[i]);
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    #[expect(clippy::manual_is_multiple_of, clippy::needless_range_loop)]
    unsafe fn matmul_expert_gate_up(
        w: W,
        layout: ExpertLayout,
        k: usize,
        rows: usize,
        w_gate: *const u8,
        w_up: *const u8,
        act_ptrs: &[*const u8],
        gate_outs: &[*mut f32],
        up_outs: &[*mut f32],
        xc: &mut Vec<i8>,
        xd: &mut Vec<f32>,
        pf_scratch: &mut Vec<u32>,
        sp: &mut Vec<*mut f32>,
    ) {
        let np = act_ptrs.len();
        if np == 0 {
            return;
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if let ExpertLayout::Repack8x8(q) = layout {
            // SAFETY: this worker holds both packed matrices, Q8_K rows
            // and disjoint gate/up destinations until the synchronous return.
            if k == 2048
                && rows == 512
                && kernels_sys::metal::expert_pair(q, w_gate, w_up, act_ptrs, gate_outs, up_outs)
            {
                return;
            }
        }
        // The scheduler already removed HMX-owned experts. Only substitute
        // the gate of this claimed CPU slice. On any failed lane group the
        // normal paired path overwrites the entire gate before SwiGLU.
        #[cfg(feature = "hyperdrive")]
        if k == N_EMBD && rows == FF_EXP {
            if let ExpertLayout::Repack8x8(
                qt @ (kernels_sys::QType::Q4K | kernels_sys::QType::Q6K),
            ) = layout
            {
                if let Some(target) = crate::triple::queue() {
                    // SAFETY: live packed entry and per-worker scratch for all pairs.
                    if target.project(false, qt, rows, w_gate, act_ptrs, gate_outs) {
                        Self::matmul_expert(
                            w, layout, k, rows, w_up, act_ptrs, up_outs, xc, xd, pf_scratch, sp,
                        );
                        return;
                    }
                }
            }
        }
        // Share the packed activation pairs across both gate and up projections when using
        // multi-token tile kernels (saves redundant packs across all 40 layers).
        if let ExpertLayout::Repack8x8(qt) = layout {
            // X Plus gate/up crossover for 512 rows at K=2048. The Oryon
            // Q4_K panel retains the activation pack through 32 lanes.
            let shared_vl = match qt {
                kernels_sys::QType::Q4K => Some(32),
                kernels_sys::QType::Q5K => Some(16),
                _ => None,
            }
            .filter(|_| np >= 16 && sched::calibrated_x_plus());
            if shared_vl.is_some_and(|limit| np <= limit) {
                // SAFETY: both callers supply a single gate/up record and paired
                // destinations from ThreadScratch::ensure_rows for every lane.
                debug_assert_eq!(w_gate.wrapping_add(rows * qt.row_bytes(k)), w_up);
                debug_assert!(gate_outs
                    .iter()
                    .zip(up_outs)
                    .all(|(&g, &u)| g.wrapping_add(rows) == u));
                if kernels_sys::gemv_lanes_raw(qt, k, gate_outs, w_gate, act_ptrs, rows * 2) {
                    return;
                }
            }
            if np > shared_vl.unwrap_or_else(|| kernels_sys::vl_max_lanes_for(qt))
                && kernels_sys::mmid_tile_has(qt)
            {
                let nb = k / 256;
                let need_bytes = np.div_ceil(2) * nb * kernels_sys::PF_XBLK_BYTES;
                let need_u32 = need_bytes.div_ceil(4);
                if pf_scratch.len() < need_u32 {
                    pf_scratch.resize(need_u32, 0);
                }
                let xq = pf_scratch.as_mut_ptr() as *mut u8;
                kernels_sys::mmid_tile_pack_raw(act_ptrs, k, xq);
                let ok_g = kernels_sys::mmid_tile_raw(qt, k, gate_outs, w_gate, xq, rows);
                let ok_u = kernels_sys::mmid_tile_raw(qt, k, up_outs, w_up, xq, rows);
                if ok_g && ok_u {
                    return;
                }
            }
        } else if matches!(layout, ExpertLayout::R4(_)) && np >= 5 {
            let ng = np.div_ceil(8);
            let nb = k / 256;
            let need_xc = ng * k * 8;
            let need_xd = ng * nb * 8;
            if xc.len() < need_xc {
                xc.resize(need_xc, 0);
            }
            if xd.len() < need_xd {
                xd.resize(need_xd, 0.0);
            }
            for g in 0..ng {
                let n = (np - g * 8).min(8);
                let vy: [*const u8; 8] = std::array::from_fn(|j| {
                    if j < n {
                        act_ptrs[g * 8 + j]
                    } else {
                        std::ptr::null()
                    }
                });
                ffi::pf_expert_pack_x8(
                    k as i64,
                    n as c_int,
                    vy.as_ptr(),
                    xc[g * k * 8..].as_mut_ptr(),
                    xd[g * nb * 8..].as_mut_ptr(),
                );
            }
            const TR: usize = 64;
            let s_need = match w {
                W::Iq2S => ffi::pf_expert_iq2s_scratch(k as i64, TR as i64),
                W::Iq3Xxs => ffi::pf_expert_iq3_scratch(k as i64, TR as i64),
                W::Iq3S => ffi::pf_expert_iq3s_scratch(k as i64, TR as i64),
                _ => unreachable!(),
            }
            .div_ceil(4);
            if pf_scratch.len() < s_need {
                pf_scratch.resize(s_need, 0);
            }
            let rb = w.row_bytes(k);
            sp.reserve(ng * 8);
            for (w_ptr, outs) in [(w_gate, gate_outs), (w_up, up_outs)] {
                let mut r0 = 0usize;
                while r0 < rows {
                    let nr = (rows - r0).min(TR);
                    sp.clear();
                    for t in 0..ng * 8 {
                        if t < np {
                            sp.push(outs[t].add(r0));
                        } else {
                            sp.push(std::ptr::null_mut());
                        }
                    }
                    match w {
                        W::Iq2S => ffi::pf_expert_iq2s_rows(
                            k as i64,
                            w_ptr.add(r0 * rb),
                            nr as i64,
                            xc.as_ptr(),
                            xd.as_ptr(),
                            ng as i64,
                            sp.as_ptr(),
                            pf_scratch.as_mut_ptr() as *mut c_void,
                        ),
                        W::Iq3Xxs => ffi::pf_expert_iq3_rows(
                            k as i64,
                            w_ptr.add(r0 * rb),
                            nr as i64,
                            xc.as_ptr(),
                            xd.as_ptr(),
                            ng as i64,
                            sp.as_ptr(),
                            pf_scratch.as_mut_ptr() as *mut c_void,
                        ),
                        W::Iq3S => ffi::pf_expert_iq3s_rows(
                            k as i64,
                            w_ptr.add(r0 * rb),
                            nr as i64,
                            xc.as_ptr(),
                            xd.as_ptr(),
                            ng as i64,
                            sp.as_ptr(),
                            pf_scratch.as_mut_ptr() as *mut c_void,
                        ),
                        _ => unreachable!(),
                    }
                    r0 += nr;
                }
            }
            return;
        } else if let ExpertLayout::Lut4(kind) = layout {
            // The narrow R4 kernel shares one Q8_K interleave for up to eight blocks.
            static PAIRED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if (2..=8).contains(&np)
                && (256..=2048).contains(&k)
                && k.is_multiple_of(256)
                && rows.is_multiple_of(4)
                && *PAIRED.get_or_init(|| {
                    std::env::var("OXE_LUT4_PAIRED")
                        .map_or_else(|_| sched::calibrated_x_plus(), |v| v == "1")
                })
            {
                // SAFETY: both matrices span the same row slice. The caller supplies
                // np disjoint destinations per projection. C pads odd inputs internally.
                ffi::pf_expert_lut4_vl_gate_up(
                    kind,
                    k as i64,
                    w_gate,
                    w_up,
                    rows as i64,
                    act_ptrs.as_ptr(),
                    gate_outs.as_ptr(),
                    up_outs.as_ptr(),
                    np as c_int,
                );
                return;
            }
            if np >= 9 && rows % 4 == 0 {
                let ng = np.div_ceil(8);
                let nb = k / 256;
                let need_xc = ng * k * 8;
                let need_xd = ng * nb * 8;
                if xc.len() < need_xc {
                    xc.resize(need_xc, 0);
                }
                if xd.len() < need_xd {
                    xd.resize(need_xd, 0.0);
                }
                for g in 0..ng {
                    let n = (np - g * 8).min(8);
                    let vy: [*const u8; 8] = std::array::from_fn(|j| {
                        if j < n {
                            act_ptrs[g * 8 + j]
                        } else {
                            std::ptr::null()
                        }
                    });
                    ffi::pf_expert_pack_x8(
                        k as i64,
                        n as c_int,
                        vy.as_ptr(),
                        xc[g * k * 8..].as_mut_ptr(),
                        xd[g * nb * 8..].as_mut_ptr(),
                    );
                }
                let tr: usize = if k <= 512 { 64 } else { 16 };
                let s_need = ffi::pf_expert_lut4_scratch(k as i64, tr as i64).div_ceil(4);
                if pf_scratch.len() < s_need {
                    pf_scratch.resize(s_need, 0);
                }
                let rb = layout.row_bytes(w, k);
                sp.reserve(ng * 8);
                for (w_ptr, outs) in [(w_gate, gate_outs), (w_up, up_outs)] {
                    let mut r0 = 0usize;
                    while r0 < rows {
                        let nr = (rows - r0).min(tr);
                        sp.clear();
                        for t in 0..ng * 8 {
                            if t < np {
                                sp.push(outs[t].add(r0));
                            } else {
                                sp.push(std::ptr::null_mut());
                            }
                        }
                        ffi::pf_expert_lut4_rows(
                            kind,
                            k as i64,
                            w_ptr.add(r0 * rb),
                            nr as i64,
                            xc.as_ptr(),
                            xd.as_ptr(),
                            ng as i64,
                            sp.as_ptr(),
                            pf_scratch.as_mut_ptr() as *mut c_void,
                        );
                        r0 += nr;
                    }
                }
                return;
            }
        } else if matches!(layout, ExpertLayout::Raw)
            && w == W::Iq4Xs
            && np >= 5
            && rows.is_multiple_of(4)
        {
            let ng = np.div_ceil(8);
            let nb = k / 256;
            let need_xc = ng * k * 8;
            let need_xd = ng * nb * 8;
            if xc.len() < need_xc {
                xc.resize(need_xc, 0);
            }
            if xd.len() < need_xd {
                xd.resize(need_xd, 0.0);
            }
            for g in 0..ng {
                let n = (np - g * 8).min(8);
                let vy: [*const u8; 8] = std::array::from_fn(|j| {
                    if j < n {
                        act_ptrs[g * 8 + j]
                    } else {
                        std::ptr::null()
                    }
                });
                ffi::pf_expert_pack_x8(
                    k as i64,
                    n as c_int,
                    vy.as_ptr(),
                    xc[g * k * 8..].as_mut_ptr(),
                    xd[g * nb * 8..].as_mut_ptr(),
                );
            }
            const TR: usize = 16;
            let s_need = ffi::pf_expert_iq4xs_scratch(k as i64, TR as i64).div_ceil(4);
            if pf_scratch.len() < s_need {
                pf_scratch.resize(s_need, 0);
            }
            let rb = w.row_bytes(k);
            sp.reserve(ng * 8);
            for (w_ptr, outs) in [(w_gate, gate_outs), (w_up, up_outs)] {
                let mut r0 = 0usize;
                while r0 < rows {
                    let nr = (rows - r0).min(TR);
                    sp.clear();
                    for t in 0..ng * 8 {
                        if t < np {
                            sp.push(outs[t].add(r0));
                        } else {
                            sp.push(std::ptr::null_mut());
                        }
                    }
                    ffi::pf_expert_iq4xs_rows(
                        k as i64,
                        w_ptr.add(r0 * rb),
                        nr as i64,
                        xc.as_ptr(),
                        xd.as_ptr(),
                        ng as i64,
                        sp.as_ptr(),
                        pf_scratch.as_mut_ptr() as *mut c_void,
                    );
                    r0 += nr;
                }
            }
            return;
        }
        Self::matmul_expert(
            w, layout, k, rows, w_gate, act_ptrs, gate_outs, xc, xd, pf_scratch, sp,
        );
        Self::matmul_expert(
            w, layout, k, rows, w_up, act_ptrs, up_outs, xc, xd, pf_scratch, sp,
        );
    }

    #[inline]
    #[expect(
        clippy::manual_is_multiple_of,
        clippy::needless_range_loop,
        clippy::too_many_arguments
    )]
    unsafe fn matmul_expert(
        w: W,
        layout: ExpertLayout,
        k: usize,
        rows: usize,
        w_ptr: *const u8,
        act_ptrs: &[*const u8],
        out_ptrs: &[*mut f32],
        xc: &mut Vec<i8>,
        xd: &mut Vec<f32>,
        pf_scratch: &mut Vec<u32>,
        sp: &mut Vec<*mut f32>,
    ) {
        let np = act_ptrs.len();
        if np == 0 {
            return;
        }
        match layout {
            ExpertLayout::Raw if matches!(w, W::Q2K | W::Q2_0) => {
                Self::q2_rows(w, k, w_ptr, rows, act_ptrs, out_ptrs);
            }
            ExpertLayout::Lut4(kind) => {
                if np >= 9 && rows % 4 == 0 {
                    let ng = np.div_ceil(8);
                    let nb = k / 256;
                    let need_xc = ng * k * 8;
                    let need_xd = ng * nb * 8;
                    if xc.len() < need_xc {
                        xc.resize(need_xc, 0);
                    }
                    if xd.len() < need_xd {
                        xd.resize(need_xd, 0.0);
                    }
                    for g in 0..ng {
                        let n = (np - g * 8).min(8);
                        let vy: [*const u8; 8] = std::array::from_fn(|j| {
                            if j < n {
                                act_ptrs[g * 8 + j]
                            } else {
                                std::ptr::null()
                            }
                        });
                        ffi::pf_expert_pack_x8(
                            k as i64,
                            n as c_int,
                            vy.as_ptr(),
                            xc[g * k * 8..].as_mut_ptr(),
                            xd[g * nb * 8..].as_mut_ptr(),
                        );
                    }
                    let tr: usize = if k <= 512 { 64 } else { 16 };
                    let s_need = ffi::pf_expert_lut4_scratch(k as i64, tr as i64).div_ceil(4);
                    if pf_scratch.len() < s_need {
                        pf_scratch.resize(s_need, 0);
                    }
                    let rb = layout.row_bytes(w, k);
                    sp.reserve(ng * 8);
                    let mut r0 = 0usize;
                    while r0 < rows {
                        let nr = (rows - r0).min(tr);
                        sp.clear();
                        for t in 0..ng * 8 {
                            if t < np {
                                sp.push(out_ptrs[t].add(r0));
                            } else {
                                sp.push(std::ptr::null_mut());
                            }
                        }
                        ffi::pf_expert_lut4_rows(
                            kind,
                            k as i64,
                            w_ptr.add(r0 * rb),
                            nr as i64,
                            xc.as_ptr(),
                            xd.as_ptr(),
                            ng as i64,
                            sp.as_ptr(),
                            pf_scratch.as_mut_ptr() as *mut c_void,
                        );
                        r0 += nr;
                    }
                    return;
                }
                let mut i = 0usize;
                while i < np {
                    let n = (np - i).min(kernels_sys::VL_WIDE_MAX_LANES);
                    ffi::pf_expert_lut4_vl(
                        kind,
                        k as i64,
                        w_ptr,
                        rows as i64,
                        act_ptrs[i..i + n].as_ptr(),
                        out_ptrs[i..i + n].as_ptr(),
                        n as c_int,
                    );
                    i += n;
                }
            }
            ExpertLayout::Repack8x8(qt) => {
                if np == 1 {
                    kernels_sys::gemv_1lane_raw(qt, k, out_ptrs[0], w_ptr, act_ptrs[0], rows);
                    return;
                }
                if np <= kernels_sys::vl_max_lanes_for(qt)
                    && kernels_sys::gemv_lanes_raw(qt, k, out_ptrs, w_ptr, act_ptrs, rows)
                {
                    return;
                }
                if np >= 2 && kernels_sys::mmid_tile_has(qt) {
                    let nb = k / 256;
                    let need_bytes = np.div_ceil(2) * nb * kernels_sys::PF_XBLK_BYTES;
                    let need_u32 = need_bytes.div_ceil(4);
                    if pf_scratch.len() < need_u32 {
                        pf_scratch.resize(need_u32, 0);
                    }
                    let xq = pf_scratch.as_mut_ptr() as *mut u8;
                    kernels_sys::mmid_tile_pack_raw(act_ptrs, k, xq);
                    if kernels_sys::mmid_tile_raw(qt, k, out_ptrs, w_ptr, xq, rows) {
                        return;
                    }
                }
                for i in 0..np {
                    kernels_sys::gemv_1lane_raw(qt, k, out_ptrs[i], w_ptr, act_ptrs[i], rows);
                }
            }
            ExpertLayout::R4(ty) => {
                if np >= 5 {
                    let ng = np.div_ceil(8);
                    let nb = k / 256;
                    let need_xc = ng * k * 8;
                    let need_xd = ng * nb * 8;
                    if xc.len() < need_xc {
                        xc.resize(need_xc, 0);
                    }
                    if xd.len() < need_xd {
                        xd.resize(need_xd, 0.0);
                    }
                    for g in 0..ng {
                        let n = (np - g * 8).min(8);
                        let vy: [*const u8; 8] = std::array::from_fn(|j| {
                            if j < n {
                                act_ptrs[g * 8 + j]
                            } else {
                                std::ptr::null()
                            }
                        });
                        ffi::pf_expert_pack_x8(
                            k as i64,
                            n as c_int,
                            vy.as_ptr(),
                            xc[g * k * 8..].as_mut_ptr(),
                            xd[g * nb * 8..].as_mut_ptr(),
                        );
                    }
                    // Tile in 64-row chunks so decoded weights stay comfortably inside L1/L2
                    const TR: usize = 64;
                    let s_need = match w {
                        W::Iq2S => ffi::pf_expert_iq2s_scratch(k as i64, TR as i64),
                        W::Iq3Xxs => ffi::pf_expert_iq3_scratch(k as i64, TR as i64),
                        W::Iq3S => ffi::pf_expert_iq3s_scratch(k as i64, TR as i64),
                        _ => unreachable!(),
                    }
                    .div_ceil(4);
                    if pf_scratch.len() < s_need {
                        pf_scratch.resize(s_need, 0);
                    }
                    let rb = w.row_bytes(k);
                    sp.reserve(ng * 8);
                    let mut r0 = 0usize;
                    while r0 < rows {
                        let nr = (rows - r0).min(TR);
                        sp.clear();
                        for t in 0..ng * 8 {
                            if t < np {
                                sp.push(out_ptrs[t].add(r0));
                            } else {
                                sp.push(std::ptr::null_mut());
                            }
                        }
                        match w {
                            W::Iq2S => ffi::pf_expert_iq2s_rows(
                                k as i64,
                                w_ptr.add(r0 * rb),
                                nr as i64,
                                xc.as_ptr(),
                                xd.as_ptr(),
                                ng as i64,
                                sp.as_ptr(),
                                pf_scratch.as_mut_ptr() as *mut c_void,
                            ),
                            W::Iq3Xxs => ffi::pf_expert_iq3_rows(
                                k as i64,
                                w_ptr.add(r0 * rb),
                                nr as i64,
                                xc.as_ptr(),
                                xd.as_ptr(),
                                ng as i64,
                                sp.as_ptr(),
                                pf_scratch.as_mut_ptr() as *mut c_void,
                            ),
                            W::Iq3S => ffi::pf_expert_iq3s_rows(
                                k as i64,
                                w_ptr.add(r0 * rb),
                                nr as i64,
                                xc.as_ptr(),
                                xd.as_ptr(),
                                ng as i64,
                                sp.as_ptr(),
                                pf_scratch.as_mut_ptr() as *mut c_void,
                            ),
                            _ => unreachable!(),
                        }
                        r0 += nr;
                    }
                    return;
                }
                if (2..=4).contains(&np) && ffi::ggml_cpu_expert_r4_has_gemm() {
                    if np == 2 && w == W::Iq3S {
                        ffi::pf_expert_iq3s_vl2(
                            k as i64,
                            w_ptr,
                            rows as i64,
                            act_ptrs[0],
                            act_ptrs[1],
                            out_ptrs[0],
                            out_ptrs[1],
                        );
                    } else if np == 3 && w == W::Iq3S {
                        ffi::pf_expert_iq3s_vl3(
                            k as i64,
                            w_ptr,
                            rows as i64,
                            act_ptrs[0],
                            act_ptrs[1],
                            act_ptrs[2],
                            out_ptrs[0],
                            out_ptrs[1],
                            out_ptrs[2],
                        );
                    } else if np == 4 {
                        ffi::ggml_cpu_expert_r4_gemm4(
                            ty,
                            k as i64,
                            out_ptrs.as_ptr(),
                            w_ptr,
                            act_ptrs.as_ptr(),
                            rows as i64,
                        );
                    } else {
                        if pf_scratch.len() < rows {
                            pf_scratch.resize(rows, 0);
                        }
                        let sink = pf_scratch.as_mut_ptr() as *mut f32;
                        let a4: [*const u8; 4] = [
                            act_ptrs[0],
                            act_ptrs[1],
                            if np > 2 { act_ptrs[2] } else { act_ptrs[0] },
                            act_ptrs[0],
                        ];
                        let o4: [*mut f32; 4] = [
                            out_ptrs[0],
                            out_ptrs[1],
                            if np > 2 { out_ptrs[2] } else { sink },
                            sink,
                        ];
                        ffi::ggml_cpu_expert_r4_gemm4(
                            ty,
                            k as i64,
                            o4.as_ptr(),
                            w_ptr,
                            a4.as_ptr(),
                            rows as i64,
                        );
                    }
                    return;
                }
                for i in 0..np {
                    if w == W::Iq3S {
                        ffi::pf_expert_iq3s_vl1(
                            k as i64,
                            w_ptr,
                            rows as i64,
                            act_ptrs[i],
                            out_ptrs[i],
                        );
                    } else {
                        ffi::ggml_cpu_expert_r4_gemv(
                            ty,
                            k as i64,
                            out_ptrs[i],
                            w_ptr,
                            act_ptrs[i],
                            rows as i64,
                        );
                    }
                }
            }
            ExpertLayout::Raw => {
                if w == W::Iq4Xs && np >= 5 && rows.is_multiple_of(4) {
                    let ng = np.div_ceil(8);
                    let nb = k / 256;
                    let need_xc = ng * k * 8;
                    let need_xd = ng * nb * 8;
                    if xc.len() < need_xc {
                        xc.resize(need_xc, 0);
                    }
                    if xd.len() < need_xd {
                        xd.resize(need_xd, 0.0);
                    }
                    for g in 0..ng {
                        let n = (np - g * 8).min(8);
                        let vy: [*const u8; 8] = std::array::from_fn(|j| {
                            if j < n {
                                act_ptrs[g * 8 + j]
                            } else {
                                std::ptr::null()
                            }
                        });
                        ffi::pf_expert_pack_x8(
                            k as i64,
                            n as c_int,
                            vy.as_ptr(),
                            xc[g * k * 8..].as_mut_ptr(),
                            xd[g * nb * 8..].as_mut_ptr(),
                        );
                    }
                    const TR: usize = 16;
                    let s_need = ffi::pf_expert_iq4xs_scratch(k as i64, TR as i64).div_ceil(4);
                    if pf_scratch.len() < s_need {
                        pf_scratch.resize(s_need, 0);
                    }
                    let rb = w.row_bytes(k);
                    sp.reserve(ng * 8);
                    let mut r0 = 0usize;
                    while r0 < rows {
                        let nr = (rows - r0).min(TR);
                        sp.clear();
                        for t in 0..ng * 8 {
                            if t < np {
                                sp.push(out_ptrs[t].add(r0));
                            } else {
                                sp.push(std::ptr::null_mut());
                            }
                        }
                        ffi::pf_expert_iq4xs_rows(
                            k as i64,
                            w_ptr.add(r0 * rb),
                            nr as i64,
                            xc.as_ptr(),
                            xd.as_ptr(),
                            ng as i64,
                            sp.as_ptr(),
                            pf_scratch.as_mut_ptr() as *mut c_void,
                        );
                        r0 += nr;
                    }
                    return;
                }
                if w == W::Iq4Xs && (2..=4).contains(&np) {
                    ffi::pf_expert_iq4xs_vl(
                        k as i64,
                        w_ptr,
                        rows as i64,
                        act_ptrs.as_ptr(),
                        out_ptrs.as_ptr(),
                        np as c_int,
                    );
                    return;
                }
                for i in 0..np {
                    Self::matvec_r4_or_dot(
                        w,
                        ExpertLayout::Raw,
                        k,
                        w_ptr,
                        0,
                        rows,
                        act_ptrs[i],
                        out_ptrs[i],
                    );
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn run_cpu_moe_slice(
        c: &FgExpertCall,
        g: &LayerGeom,
        ent: Entry,
        pairs: &[(u32, u32)],
        xq_base: *const u8,
        xq_rb: usize,
        aq_rb: usize,
        ts: &mut ThreadScratch,
    ) {
        let np = pairs.len();
        if np == 0 {
            return;
        }
        ts.ensure_rows(np, aq_rb);
        ts.act_ptrs.clear();
        ts.down_out_ptrs.clear();
        for &(tok, slot) in pairs {
            ts.act_ptrs.push(xq_base.add(tok as usize * xq_rb));
            ts.down_out_ptrs.push(
                (c.dst as *mut u8).add(tok as usize * c.dst_nb2 + slot as usize * c.dst_nb1)
                    as *mut f32,
            );
        }
        Self::matmul_expert_gate_up(
            g.gate_w,
            g.gate_layout,
            N_EMBD,
            FF_EXP,
            ent.ptr,
            ent.ptr.add(g.gate_bytes),
            &ts.act_ptrs,
            &ts.gate_ptrs,
            &ts.up_ptrs,
            &mut ts.xc,
            &mut ts.xd,
            &mut ts.pf_scratch,
            &mut ts.sp,
        );
        ts.act_ptrs.clear();
        for i in 0..np {
            fg_vec_swiglu(
                FF_EXP as c_int,
                ts.act.as_mut_ptr(),
                ts.gate_ptrs[i],
                ts.up_ptrs[i],
            );
            let dst_q = ts.aq.as_mut_ptr().add(i * aq_rb);
            kernels_sys::quantize_row_raw(g.down_w.act().unwrap(), ts.act.as_ptr(), dst_q, FF_EXP);
            ts.act_ptrs.push(dst_q);
        }
        Self::matmul_expert(
            g.down_w,
            g.down_layout,
            FF_EXP,
            N_EMBD,
            ent.ptr.add(2 * g.gate_bytes),
            &ts.act_ptrs,
            &ts.down_out_ptrs,
            &mut ts.xc,
            &mut ts.xd,
            &mut ts.pf_scratch,
            &mut ts.sp,
        );
    }

    /// Cooperative CPU tail stealing over Wave 0 while `!should_stop()`.
    /// Never blocks on NVMe when `!w0_all_ready` (only steals READY unclaimed experts).
    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn steal_cpu_w0_while(
        &self,
        c: &FgExpertCall,
        g: &LayerGeom,
        xq_base: *const u8,
        xq_rb: usize,
        aq_rb: usize,
        ts: &mut ThreadScratch,
        mut should_stop: impl FnMut() -> bool,
    ) {
        let sh = &*self.sh.get();
        if sh.b_n_waves == 0 {
            return;
        }
        let (w_start, w_end) = sh.b_wave_bounds[0];
        let w_len = w_end - w_start;
        let entries = &sh.b_wave_entries[0];
        let w0_all_ready = sh.b_w0_all_ready;
        if w0_all_ready {
            let work_slices = &sh.b_work;
            let use_work_slices = !work_slices.is_empty();
            loop {
                if should_stop() {
                    break;
                }
                let (local, p_start, p_end) = if use_work_slices {
                    let idx = sh.b_next_idx.fetch_add(1, Relaxed);
                    if idx >= work_slices.len() {
                        break;
                    }
                    let (loc, p0, p1) = work_slices[idx];
                    (loc as usize, p0 as usize, p1 as usize)
                } else {
                    let idx = sh.b_next_idx.fetch_add(1, Relaxed);
                    if idx >= w_len {
                        break;
                    }
                    (idx, 0, usize::MAX)
                };
                let ent = entries[local];
                let all_pairs = sh.cpu_pairs(w_start + local);
                let pairs = if p_end == usize::MAX {
                    all_pairs
                } else {
                    &all_pairs[p_start..p_end]
                };
                for slice in sh.cpu_slices(pairs) {
                    Self::run_cpu_moe_slice(c, g, ent, slice, xq_base, xq_rb, aq_rb, ts);
                }
            }
        } else {
            let claimed = &sh.b_claimed[..w_len];
            let mut scan_hint = 0usize;
            loop {
                if should_stop() {
                    break;
                }
                let mut picked = None;
                for off in 0..w_len {
                    let idx = (scan_hint + off) % w_len;
                    if claimed[idx].load(Relaxed) == 0
                        && entries[idx].ready()
                        && claimed[idx].compare_exchange(0, 1, AcqRel, Relaxed).is_ok()
                    {
                        scan_hint = (idx + 1) % w_len;
                        picked = Some(idx);
                        break;
                    }
                }
                let Some(local) = picked else {
                    break;
                };
                let ent = entries[local];
                let pairs = sh.cpu_pairs(w_start + local);
                for slice in sh.cpu_slices(pairs) {
                    Self::run_cpu_moe_slice(c, g, ent, slice, xq_base, xq_rb, aq_rb, ts);
                }
            }
        }
    }

    // Only thread zero changes the staging plan, after retiring all RPCs
    // from the previous group and before publishing the next claimed bitmap.
    #[cfg(feature = "npu-prefill")]
    #[expect(clippy::too_many_arguments)]
    fn plan_hmx_group(
        &self,
        sh: &mut Shared,
        g: &LayerGeom,
        l: usize,
        nt: usize,
        nth: usize,
        group: usize,
        hot_prefix: Option<usize>,
    ) -> usize {
        // SAFETY: the graph owns the NPU for the entire callback.
        let npu = unsafe { &*self.npu.expect("HMX planning requires NPU staging") };
        sh.moe_waves.clear();
        if npu.grouped_verify() && hot_prefix.is_none() {
            return 0;
        }
        let Some((gk, dk, exp_bytes, is_w4a8)) = resolve_layer_moe_dispatch(
            g,
            npu,
            self.layer_w4a8[l] && self.allow_routed_w4a8.load(Acquire),
        ) else {
            return 0;
        };
        let Some(staging) = npu.moe_staging_for_layer(l) else {
            return 0;
        };
        let (start, end) = sh.b_wave_bounds[group];
        let nd_total = sh.b_experts.len();
        let verify_hot_only = hot_prefix.is_some();
        let multiwave = !verify_hot_only && moe_multiwave_enabled();
        let cache = if verify_hot_only {
            None
        } else {
            let banks = if multiwave { 2 } else { 1 };
            let stride = exp_bytes.div_ceil(128) * 128;
            let sess = staging.w.session as usize;
            let caches = sh.moe_w_caches.get_mut().unwrap();
            if caches.len() <= sess {
                caches.resize_with(sess + 1, MoeWBankCache::default);
            }
            caches[sess].prepare_with_kind(staging, stride, banks, is_w4a8);
            Some(&caches[sess])
        };
        let gather_rows = hot_prefix.is_none()
            && can_use_moe_gather_rows(
                npu.supports_moe_ffn_gather_rows(),
                nt,
                staging.x.len,
                npu.vtcm_bytes(),
                gk,
                dk,
            );
        if group == 0 && hot_prefix.is_none() && sh.lm_cuts.is_empty() {
            // Compute HMX membership once across the full sorted layer so bounded
            // 16-expert fallback groups and single-wave pools assign identical experts.
            sh.b_global_hmx = select_hmx_limit(
                &sh.b_pairs[0..nd_total],
                nd_total,
                staging,
                gather_rows,
                exp_bytes,
                nth,
                true,
                multiwave,
            );
        }
        let exact_limit = if let Some(hot) = hot_prefix {
            Some(hot.min(end - start))
        } else if sh.b_grouped || !sh.lm_cuts.is_empty() {
            Some(sh.b_global_hmx.saturating_sub(start).min(end - start))
        } else {
            None
        };
        let plan_end = if sh.b_grouped { end } else { nd_total };
        let w4a8_hot = if is_w4a8 {
            sh.w4a8_hot.get_mut().unwrap().get_mut(l)
        } else {
            None
        };
        let w4a8_host_bank = if is_w4a8 {
            sh.w4a8_host_bank.get_mut().unwrap().as_mut()
        } else {
            None
        };
        sh.moe_waves = plan_moe_waves_with_limit(
            &sh.b_pairs[start..plan_end],
            &sh.b_wave_entries[group % 2],
            staging,
            npu.supports_moe_ffn_slab(),
            gather_rows,
            exp_bytes,
            gk,
            dk,
            nth,
            // A scheduling change (BATCH vs PREP/LAUNCH) cannot change
            // the target share. Use the overlapped policy for both.
            true,
            multiwave,
            cache,
            l,
            &sh.b_experts[start..end],
            is_w4a8,
            w4a8_hot,
            w4a8_host_bank,
            exact_limit,
            verify_hot_only,
        );

        // A split expert still owns exactly one CPU claim.
        let assigned = sh
            .moe_waves
            .iter()
            .map(|w| w.pair_ranges.iter().filter(|r| r.start == 0).count())
            .sum();
        if assigned > 0 {
            sh.npu_moe_staging = Some(staging);
            sh.moe_gather_rows = gather_rows;
        }
        if !sh.lm_cuts.is_empty() {
            // Claim only HMX rows. Even a heavy expert can have CPU pairs.
            let requested = sh.b_global_hmx.saturating_sub(start).min(end - start);
            for idx in start + assigned..start + requested {
                sh.lm_cpu[sh.b_experts[idx] as usize].extend_from_slice(&sh.b_pairs[idx]);
            }
            0
        } else {
            assigned
        }
    }

    #[cfg(all(feature = "npu-prefill", target_os = "linux", target_arch = "aarch64"))]
    #[inline]
    fn sync_banks_enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var("OXE_QWEN4_SYNC_BANKS").as_deref() != Ok("0"))
    }

    #[cfg(all(feature = "npu-prefill", target_os = "linux", target_arch = "aarch64"))]
    #[inline]
    fn dcache_line_bytes() -> usize {
        static LINE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *LINE.get_or_init(|| {
            let ctr: u64;
            // SAFETY: reading `CTR_EL0` is unprivileged and side-effect free on AArch64 Linux.
            unsafe {
                std::arch::asm!(
                    "mrs {}, ctr_el0",
                    out(reg) ctr,
                    options(nomem, nostack, preserves_flags)
                );
            }
            dcache_line_stride_from_ctr(ctr)
        })
    }

    /// Clean CPU-written cached rpcmem to Point of Coherency (`dc cvac`, CPU -> DMA)
    /// without invalidating clean lines. Covers `[ptr, ptr + bytes)` using runtime
    /// `CTR_EL0.DminLine` including non-aligned head/tail bytes.
    #[cfg(feature = "npu-prefill")]
    pub(crate) unsafe fn clean_moe_bank(ptr: *mut u8, bytes: usize) {
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        {
            if Self::sync_banks_enabled() {
                let line = Self::dcache_line_bytes();
                if let Some((lead, total)) = dcache_sync_offsets(ptr.addr(), bytes, line) {
                    let base = ptr.sub(lead);
                    let mut off = 0usize;
                    while off < total {
                        std::arch::asm!("dc cvac, {}", in(reg) base.add(off), options(nostack));
                        off = match off.checked_add(line) {
                            Some(next) => next,
                            None => break,
                        };
                    }
                    std::arch::asm!("dsb sy", options(nostack));
                }
            }
        }
        #[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
        let _ = (ptr, bytes);
    }

    /// Copy `bytes` from `src` into cached rpcmem `dst` and clean to PoC (`dc cvac`)
    /// in L1D-hot 16 KiB sub-chunks without issuing a per-chunk `dsb sy`; callers
    /// execute one `dcache_dsb()` before publishing to the device.
    #[cfg(feature = "npu-prefill")]
    #[inline]
    unsafe fn copy_clean_moe_bank_nodsb(src: *const u8, dst: *mut u8, bytes: usize) {
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        {
            if Self::sync_banks_enabled() && bytes > 0 {
                const L1_CHUNK: usize = 16 << 10;
                let line = Self::dcache_line_bytes();
                let mut pos = 0usize;
                while pos < bytes {
                    let chunk = (bytes - pos).min(L1_CHUNK);
                    let d = dst.add(pos);
                    std::ptr::copy_nonoverlapping(src.add(pos), d, chunk);
                    if let Some((lead, total)) = dcache_sync_offsets(d.addr(), chunk, line) {
                        let base = d.sub(lead);
                        let mut off = 0usize;
                        while off < total {
                            std::arch::asm!("dc cvac, {}", in(reg) base.add(off), options(nostack));
                            off = match off.checked_add(line) {
                                Some(next) => next,
                                None => break,
                            };
                        }
                    }
                    pos += chunk;
                }
                return;
            }
        }
        std::ptr::copy_nonoverlapping(src, dst, bytes);
    }

    #[cfg(feature = "npu-prefill")]
    #[inline]
    unsafe fn clean_moe_bank_nodsb(ptr: *mut u8, bytes: usize) {
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        {
            if Self::sync_banks_enabled() {
                let line = Self::dcache_line_bytes();
                if let Some((lead, total)) = dcache_sync_offsets(ptr.addr(), bytes, line) {
                    let base = ptr.sub(lead);
                    let mut off = 0usize;
                    while off < total {
                        std::arch::asm!("dc cvac, {}", in(reg) base.add(off), options(nostack));
                        off = match off.checked_add(line) {
                            Some(next) => next,
                            None => break,
                        };
                    }
                }
            }
        }
        #[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
        let _ = (ptr, bytes);
    }

    #[cfg(feature = "npu-prefill")]
    #[inline]
    unsafe fn dcache_dsb() {
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        if Self::sync_banks_enabled() {
            std::arch::asm!("dsb sy", options(nostack));
        }
    }

    /// Clean+invalidate cached rpcmem (`dc civac`, DMA -> CPU) before reading device
    /// outputs. Call `dcache_dsb` before reading the invalidated range. Covers `[ptr, ptr + bytes)` using runtime `CTR_EL0.DminLine` including
    /// non-aligned head/tail bytes.
    #[cfg(feature = "npu-prefill")]
    #[inline]
    unsafe fn invalidate_moe_bank_nodsb(ptr: *const u8, bytes: usize) {
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        {
            if Self::sync_banks_enabled() {
                let line = Self::dcache_line_bytes();
                if let Some((lead, total)) = dcache_sync_offsets(ptr.addr(), bytes, line) {
                    let base = ptr.sub(lead);
                    let mut off = 0usize;
                    while off < total {
                        std::arch::asm!("dc civac, {}", in(reg) base.add(off), options(nostack));
                        off = match off.checked_add(line) {
                            Some(next) => next,
                            None => break,
                        };
                    }
                }
            }
        }
        #[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
        let _ = (ptr, bytes);
    }

    /// Invalidate the active row-pairs of one HMX output tile before unpacking.
    #[cfg(feature = "npu-prefill")]
    unsafe fn invalidate_expert_y_tile_no_dsb(src_y: *const u16, np: usize, rt: usize) {
        const NKT: usize = N_EMBD / 32;
        let p_count = np.saturating_sub(rt * 32).min(32).div_ceil(2);
        if p_count == 0 {
            return;
        }
        let tile = src_y.add(rt * NKT * 1024);
        if p_count == 16 {
            Self::invalidate_moe_bank_nodsb(tile.cast(), NKT * 2048);
        } else {
            for kt in 0..NKT {
                Self::invalidate_moe_bank_nodsb(tile.add(kt * 1024).cast(), p_count * 128);
            }
        }
    }

    #[cfg(feature = "npu-prefill")]
    unsafe fn launch_moe_wave(&self, c: &FgExpertCall, g: &LayerGeom, group: usize, idx: usize) {
        let sh = &*self.sh.get();
        let w = &sh.moe_waves[idx];
        let st = sh.npu_moe_staging.unwrap();
        let (ith, nth) = (c.ith as usize, c.nth as usize);
        if group != 0 || !sh.b_w0_all_ready {
            for wi in (ith..w.locals.len()).step_by(nth) {
                self.wait_ready(sh.b_wave_entries[group % 2][w.locals[wi]], c);
            }
            self.barrier.wait(nth);
        }
        let mut cleaned = false;
        if w.is_w4a8 {
            const W_CHUNKS: usize = 4;
            let copy_parts = w.w4a8_copies.len() * W_CHUNKS;
            let pack_parts = w.w4a8_packs.len() * 3;
            let total_parts = copy_parts + pack_parts;
            loop {
                let part = w.next_copy.fetch_add(1, Relaxed);
                if part >= total_parts {
                    break;
                }
                if part < copy_parts {
                    let (src_addr, dst_addr, _) = w.w4a8_copies[part / W_CHUNKS];
                    let ch = part % W_CHUNKS;
                    let lo = if ch == 0 {
                        0
                    } else {
                        (W4A8_EXP_BYTES * ch / W_CHUNKS) & !127
                    };
                    let hi = if ch + 1 == W_CHUNKS {
                        W4A8_EXP_BYTES
                    } else {
                        (W4A8_EXP_BYTES * (ch + 1) / W_CHUNKS) & !127
                    };
                    if hi > lo {
                        Self::copy_clean_moe_bank_nodsb(
                            (src_addr as *const u8).add(lo),
                            (dst_addr as *mut u8).add(lo),
                            hi - lo,
                        );
                        cleaned = true;
                    }
                } else {
                    let p = part - copy_parts;
                    let task = w.w4a8_packs[p / 3];
                    let mat = p % 3;
                    if w.args.gate_kind == oxn::MOE_KIND_W4A8_GROUPED {
                        // Grouped verify always packs straight to an admitted hot slot.
                        // The native record and destination are live until the RPC retires.
                        debug_assert!(task.bank_cache.is_none() && task.hot_commit.is_some());
                        let (src_off, src_len, dst_off, len, o, k, q5) = if mat == 2 {
                            (
                                2 * g.gate_bytes,
                                g.down_bytes,
                                2 * GROUPED_GATE,
                                GROUPED_DOWN,
                                N_EMBD,
                                FF_EXP,
                                g.down_w == W::Q5K,
                            )
                        } else {
                            (
                                mat * g.gate_bytes,
                                g.gate_bytes,
                                mat * GROUPED_GATE,
                                GROUPED_GATE,
                                FF_EXP,
                                N_EMBD,
                                false,
                            )
                        };
                        let src = sh.b_wave_entries[group % 2][task.local].ptr.add(src_off);
                        let dst = (task.dst_addr as *mut u8).add(dst_off);
                        oxn::wfmt::pack_moe_grouped_from_q45k_8x8(
                            std::slice::from_raw_parts_mut(dst, len),
                            std::slice::from_raw_parts(src, src_len),
                            o,
                            k,
                            q5,
                        );
                        Self::clean_moe_bank_nodsb(dst, len);
                        cleaned = true;
                        continue;
                    }
                    let (moff, mlen) = w4a8_mat_range(mat);
                    if let Some((_, bank_addr, _)) = task.bank_cache {
                        let bank_ptr = bank_addr as *mut u8;
                        pack_expert_mat_to_w4a8(
                            g,
                            sh.b_wave_entries[group % 2][task.local].ptr,
                            bank_ptr,
                            mat,
                        );
                        Self::copy_clean_moe_bank_nodsb(
                            bank_ptr.add(moff),
                            (task.dst_addr as *mut u8).add(moff),
                            mlen,
                        );
                        cleaned = true;
                    } else {
                        pack_expert_mat_to_w4a8(
                            g,
                            sh.b_wave_entries[group % 2][task.local].ptr,
                            task.dst_addr as *mut u8,
                            mat,
                        );
                        Self::clean_moe_bank_nodsb((task.dst_addr as *mut u8).add(moff), mlen);
                        cleaned = true;
                    }
                }
            }
        } else {
            let bytes = 2 * g.gate_bytes + g.down_bytes;
            const W_CHUNKS: usize = 4;
            let total_copies = w.copies.len() * W_CHUNKS;
            loop {
                let part = w.next_copy.fetch_add(1, Relaxed);
                if part >= total_copies {
                    break;
                }
                let (local, off) = w.copies[part / W_CHUNKS];
                let ch = part % W_CHUNKS;
                let lo = if ch == 0 {
                    0
                } else {
                    (bytes * ch / W_CHUNKS) & !127
                };
                let hi = if ch + 1 == W_CHUNKS {
                    bytes
                } else {
                    (bytes * (ch + 1) / W_CHUNKS) & !127
                };
                if hi > lo {
                    Self::copy_clean_moe_bank_nodsb(
                        sh.b_wave_entries[group % 2][local].ptr.add(lo),
                        st.w.ptr.add(off + lo),
                        hi - lo,
                    );
                    cleaned = true;
                }
            }
        }
        if !w.gather_rows {
            let start = sh.b_wave_bounds[group].0;
            let total_tiles = w.tiles.len();
            loop {
                let ti = w.next_tile.fetch_add(1, Relaxed);
                if ti >= total_tiles {
                    break;
                }
                let (wi, rt) = w.tiles[ti];
                let local = w.locals[wi];
                let pairs = &sh.b_pairs[start + local][w.pair_ranges[wi].clone()];
                let dst_x = st.x.ptr.add(w.x_offs[wi]).cast::<u16>();
                if !Self::pack_expert_x_tile(c.src, c.src_nb2, pairs, rt, dst_x) {
                    w.failed.store(true, Release);
                } else {
                    const TILE_BYTES: usize = 32 * N_EMBD * 2;
                    Self::clean_moe_bank_nodsb(
                        st.x.ptr.add(w.x_offs[wi] + rt * TILE_BYTES),
                        TILE_BYTES,
                    );
                    cleaned = true;
                }
            }
        }
        if ith == 0 && !w.failed.load(Acquire) {
            let d_rel = (w.args.d_off - st.d_off) as usize;
            std::ptr::copy_nonoverlapping(
                w.descs.as_ptr(),
                st.d.ptr.add(d_rel).cast(),
                w.descs.len(),
            );
            if w.gather_rows && !w.tok_idx.is_empty() {
                let idx_base = (w.descs.len() * std::mem::size_of::<oxn::MoeDesc>() + 63) & !63;
                std::ptr::copy_nonoverlapping(
                    w.tok_idx.as_ptr(),
                    st.d.ptr.add(d_rel + idx_base).cast(),
                    w.tok_idx.len(),
                );
            }
            let descriptors = std::mem::size_of_val(w.descs.as_slice());
            let bytes = if w.gather_rows && !w.tok_idx.is_empty() {
                descriptors.next_multiple_of(64) + std::mem::size_of_val(w.tok_idx.as_slice())
            } else {
                descriptors
            };
            Self::clean_moe_bank_nodsb(st.d.ptr.add(d_rel), bytes);
            cleaned = true;
        }
        if cleaned {
            Self::dcache_dsb();
        }
        self.barrier.wait(nth);
        if ith == 0 {
            // All workers have completed any weight copies. Warm mirrors
            // have no tags to commit and can skip every cache mutex here.
            let sess = st.w.session as usize;
            let w = &sh.moe_waves[idx];
            if !w.staged_tags.is_empty() {
                if let Some(cache) = sh.moe_w_caches.lock().unwrap().get_mut(sess) {
                    cache.commit_tags(&w.staged_tags);
                }
            }
            if w.is_w4a8 && !(w.w4a8_copies.is_empty() && w.w4a8_packs.is_empty()) {
                let layer_u = c.il as usize;
                if let Some(hot) = sh.w4a8_hot.lock().unwrap().get_mut(layer_u) {
                    for &(_, _, hot_commit) in &w.w4a8_copies {
                        if let Some((slot_idx, exp_id)) = hot_commit {
                            hot.commit_packed(slot_idx, exp_id as usize);
                        }
                    }
                    for task in &w.w4a8_packs {
                        if let Some((slot_idx, exp_id)) = task.hot_commit {
                            hot.commit_packed(slot_idx, exp_id as usize);
                        }
                    }
                }
                if !w.w4a8_packs.is_empty() {
                    if let Some(bank) = sh.w4a8_host_bank.lock().unwrap().as_mut() {
                        for task in &w.w4a8_packs {
                            if let Some((slot_idx, _, exp_id)) = task.bank_cache {
                                bank.commit(slot_idx, layer_u, exp_id as usize);
                            }
                        }
                    }
                }
            }
            let x_failed = sh.moe_x_failed.load(Acquire);
            if w.gather_rows && x_failed {
                w.failed.store(true, Release);
            }
            // The planner alternates disjoint X/Y/D and cold-weight banks.
            // Defer the even bank only when its partner will be staged before
            // collection. Never wait on a job skipped due to either pack error.
            let npu = &*self.npu.unwrap();
            let first = idx - idx % 2;
            let (defer, ready_only) = npu.moe_pair_policy();
            let has_pair = first + 1 < sh.moe_waves.len();
            let paired = defer && has_pair;
            if !paired || idx != first {
                let group = &sh.moe_waves[if paired { first } else { idx }..=idx];
                let failed = group.iter().any(|wave| wave.failed.load(Acquire));
                let result = if failed {
                    Ok(())
                } else {
                    npu.launch_moe_banks(
                        st.x.session as usize,
                        group[0].args,
                        group.get(1).map(|wave| wave.args),
                        (ready_only && has_pair).then_some(idx % 2),
                    )
                };
                if let Err(e) = &result {
                    eprintln!("qwen4-npu: MoE wave {idx} launch fallback: {e}");
                }
                if failed || result.is_err() {
                    for wave in group {
                        wave.failed.store(true, Release);
                    }
                    if c.kind != FG_EXP_VERIFY_LAUNCH {
                        if let Some(cache) = sh.moe_w_caches.lock().unwrap().get_mut(sess) {
                            cache.invalidate();
                        }
                    }
                }
            }
        }
        self.barrier.wait(nth);
    }

    #[cfg(feature = "npu-prefill")]
    unsafe fn collect_moe_wave(
        &self,
        c: &FgExpertCall,
        g: &LayerGeom,
        group: usize,
        idx: usize,
        ts: &mut ThreadScratch,
    ) {
        let sh = &*self.sh.get();
        let w = &sh.moe_waves[idx];
        let st = sh.npu_moe_staging.unwrap();
        let (ith, nth) = (c.ith as usize, c.nth as usize);
        if ith == 0 && !w.failed.load(Acquire) {
            let npu = &*self.npu.unwrap();
            match npu.wait_moe_ffn() {
                Ok(_) => {
                    npu.record_moe_experts(w.locals.len() as u64);
                    let staged = if w.is_w4a8 {
                        w.w4a8_packs.len() + w.w4a8_copies.len()
                    } else {
                        w.copies.len()
                    };
                    npu.record_moe_zero_copy_experts(w.locals.len().saturating_sub(staged) as u64);
                }
                Err(e) => {
                    npu.moe_wait_failures.fetch_add(1, Relaxed);
                    eprintln!("qwen4-npu: MoE wave {idx} wait fallback: {e}");
                    w.failed.store(true, Release);
                    let sess = st.w.session as usize;
                    if c.kind != FG_EXP_VERIFY_WAIT {
                        if let Some(cache) = sh.moe_w_caches.lock().unwrap().get_mut(sess) {
                            cache.invalidate();
                        }
                    }
                }
            }
        }
        // Thread 0 blocks in wait_moe_ffn() for Hexagon HMX completion; park peers
        // quickly on futex instead of burning 100% CPU in spin/yield during HMX wait.
        self.barrier.wait_park(nth, 64);
        let start = sh.b_wave_bounds[group].0;
        if !w.failed.load(Acquire) {
            let total_tiles = w.tiles.len();
            if ith < total_tiles {
                for ti in (ith..total_tiles).step_by(nth) {
                    let (wi, rt) = w.tiles[ti];
                    let local = w.locals[wi];
                    let pairs = &sh.b_pairs[start + local][w.pair_ranges[wi].clone()];
                    let y_ptr = st.y.ptr.add(w.y_offs[wi]).cast();
                    Self::invalidate_expert_y_tile_no_dsb(y_ptr, pairs.len(), rt);
                }
                Self::dcache_dsb();
                for ti in (ith..total_tiles).step_by(nth) {
                    let (wi, rt) = w.tiles[ti];
                    let local = w.locals[wi];
                    let pairs = &sh.b_pairs[start + local][w.pair_ranges[wi].clone()];
                    let y_ptr = st.y.ptr.add(w.y_offs[wi]).cast();
                    if !Self::unpack_expert_y_tile(
                        y_ptr,
                        pairs,
                        rt,
                        c.dst.cast(),
                        c.dst_nb1,
                        c.dst_nb2,
                    ) {
                        (&*self.npu.unwrap())
                            .moe_unpack_failures
                            .fetch_add(1, Relaxed);
                        w.failed.store(true, Release);
                    }
                }
            }
        }
        self.barrier.wait(nth);
        if ith == 0 && w.is_w4a8 && !w.failed.load(Acquire) {
            // The unpack barrier has retired every worker, including failures.
            self.prewarm.monitor.w4a8.fetch_or(1 << c.il, Relaxed);
        }
        if w.failed.load(Acquire) {
            if ith == 0 {
                // Unpack errors can originate on any worker. Invalidate once
                // after the barrier, before the next wave consults the tags.
                if c.kind != FG_EXP_VERIFY_WAIT {
                    if let Some(cache) = sh
                        .moe_w_caches
                        .lock()
                        .unwrap()
                        .get_mut(st.w.session as usize)
                    {
                        cache.invalidate();
                    }
                }
                // Finish the graph collectively. The engine rejects its KV
                // and logits after all outstanding device work has drained.
                (&*self.npu.unwrap()).moe_cpu_retries.fetch_add(1, Release);
                sched::forbid_fallback("Qwen4 HMX MoE wave");
                eprintln!("qwen4-npu: recomputing MoE wave {idx} on CPU");
            }
            let entries = &sh.b_wave_entries[group % 2];
            let xq_rb = g.gate_w.act().unwrap().bytes(N_EMBD);
            let aq_rb = g.down_w.act().unwrap().bytes(FF_EXP);
            let xq_base = if c.n_tokens as usize <= MAX_DECODE_TOKENS {
                (*self.dec_verify_xq.get()).as_ptr().cast()
            } else {
                sh.b_xq.as_ptr()
            };
            for wi in (ith..w.locals.len()).step_by(nth) {
                let local = w.locals[wi];
                let ent = entries[local];
                let pairs = &sh.b_pairs[start + local][w.pair_ranges[wi].clone()];
                Self::run_cpu_moe_slice(c, g, ent, pairs, xq_base, xq_rb, aq_rb, ts);
            }
        }
        self.barrier.wait(nth);
    }

    pub fn oxq2h_configured(&self) -> bool {
        self.stq.ox_configured()
    }
    pub fn stream_r4(&self) -> bool {
        self.stq.stream_r4
    }

    /// Activate before any fast graph work. A failed release must fail
    /// the request rather than silently executing the native callback.
    pub fn activate_oxq2h(&self) -> Result<(), String> {
        if !self.oxq2h_configured() {
            return Err("OXQ2H pack not configured".into());
        }
        if self.stq.active() {
            return Ok(());
        }
        if self.stq.loaded() {
            self.release_cpu_arena(true)?;
        } else {
            // Initial validation already releases R4 before faulting the pack.
            self.prepare_stq(true)?;
        }
        self.stq.enable(true);
        Ok(())
    }

    /// Validate and map on the first fast generation, before graph workers start.
    pub fn prepare_stq(&self, fast: bool) -> Result<(), String> {
        self.stq
            .prepare(fast, self.is_fully_resident(), self.scratch.len(), || {
                self.release_cpu_arena(true)
            })
    }
    pub fn set_stq_decode(&self, on: bool) {
        // Called on the quiescent engine thread after strict prefill or a
        // strict copy interval, including re-entry with an already checked bank.
        let on = on && self.stq.allowed(self.is_fully_resident());
        if on && self.stq.loaded() && !self.stq.active() {
            let _pause = self.pause_prewarm();
            if let Err(e) = self.release_cpu_arena(true) {
                eprintln!("qwen4-stq: {e}, keeping native experts");
                return;
            }
            self.stq.enable(true);
        } else {
            if self.stq.active() && !on {
                unsafe { self.attn.reset() };
            }
            self.stq.enable(on);
        }
    }
    /// None restores exact dispatch. Only the generation loop opts in.
    pub fn set_lowrank_decode(&self, turbo: Option<bool>) {
        if let Some(bank) = &self.lowrank {
            bank.set_mode(turbo);
        }
    }

    // Called by the planning thread before any demand lookup. A mapped
    // in-flight read also counts as exact, as it cannot save another read.
    unsafe fn substitute(
        &self,
        c: &FgExpertCall,
        pool: &LayerPool,
        t: usize,
        s: usize,
        e: usize,
    ) -> bool {
        let Some(bank) = &self.lowrank else {
            return false;
        };
        if c.router.is_null()
            || c.n_tokens > 16
            || e >= EXPERTS
            || pool.map[e] >= 0
            || !matches!(c.kind, FG_EXP_FETCH | FG_EXP_BATCH)
        {
            return false;
        }
        // The unified graph supplies a contiguous normalized TOP_K row per token.
        bank.allows(c.il as usize, e, *c.router.add(t * TOP_K + s))
    }

    unsafe fn run_substitutes(&self, c: &FgExpertCall) {
        let Some(bank) = &self.lowrank else { return };
        // Published at the same barrier as the exact work list. Each pair
        // owns one disjoint output slot excluded from all exact waves.
        let tasks = &(*self.sh.get()).substitutes;
        for &(t, s, e) in tasks.iter().skip(c.ith as usize).step_by(c.nth as usize) {
            let x = c.src.byte_add(t * c.src_nb2);
            let y = c.dst.byte_add(t * c.dst_nb2 + s * c.dst_nb1);
            bank.evaluate(
                c.il as usize * EXPERTS + e,
                std::slice::from_raw_parts(x, N_EMBD),
                std::slice::from_raw_parts_mut(y, N_EMBD),
            );
        }
    }

    #[expect(clippy::needless_range_loop)]
    unsafe fn run(&self, c: &FgExpertCall) {
        if c.kind == FG_EXP_CAP {
            *c.dst = self.per_token_cap() as f32;
            return;
        }
        let l = c.il as usize;
        let g = self.geom[l];
        let nt = c.n_tokens as usize;
        let ith = c.ith as usize;
        let nth = c.nth as usize;

        if residency::ENABLED && ith == 0 {
            residency::call(l, nt, c.kind);
        }
        match c.kind {
            FG_EXP_FETCH => {
                // ggml calls custom ops on every thread even with n_tasks = 1; only thread 0 runs FETCH.
                if ith != 0 {
                    return;
                }
                // Single-threaded setup for per-token decode / MTP verify (nt <= cap)
                let sh = &mut *self.sh.get();
                let pools = &mut *self.pools.get();
                let pool = &mut pools[l];
                // Shrink low-survival trailing verify lanes BEFORE submitting any io_uring reads!
                let nt_eff = if (2..=MAX_DECODE_TOKENS).contains(&nt) {
                    self.maybe_shrink_verify_lanes(c, nt, pool)
                } else {
                    nt
                };
                let surv_opt = self.active_verify_survival(nt_eff, pool);
                let mut max_surv = [1.0f32; EXPERTS];
                if let Some(surv) = surv_opt {
                    max_surv.fill(0.0);
                    for t in 0..nt_eff {
                        let s_t = if t == 0 { 1.0 } else { surv[t] };
                        let row = (c.ids as *const u8).add(t * c.ids_nb1) as *const i32;
                        for s in 0..TOP_K {
                            let e_raw = *row.add(s);
                            if e_raw < 0 {
                                continue;
                            }
                            let e = e_raw as usize;
                            if e < EXPERTS && s_t > max_surv[e] {
                                max_surv[e] = s_t;
                            }
                        }
                    }
                }
                sh.stamp += 1;
                let stamp = sh.stamp;
                if (2..=MAX_DECODE_TOKENS).contains(&nt_eff) && pool.n < EXPERTS {
                    let fits = pool.protect_verify(
                        stamp,
                        (0..nt_eff).flat_map(|t| {
                            let row = (c.ids as *const u8).add(t * c.ids_nb1) as *const i32;
                            (0..TOP_K).map(move |s| *row.add(s) as usize)
                        }),
                    );
                    // FETCH has no wave boundary. If the union cannot be pinned,
                    // leave all reads to BATCH, which bounds the two live waves.
                    if !fits {
                        sh.fetched_layer = usize::MAX;
                        return;
                    }
                }
                let pairs = nt_eff * TOP_K;
                sh.dec_entries.clear();
                sh.dec_entries.reserve(pairs);
                sh.dec_ids.clear();
                sh.dec_ids.reserve(pairs);
                sh.b_io_reqs.clear();
                for t in 0..nt_eff {
                    let row = (c.ids as *const u8).add(t * c.ids_nb1) as *const i32;
                    for s in 0..TOP_K {
                        let e = *row.add(s);
                        sh.dec_ids.push(e);
                        if e < 0 {
                            sh.dec_entries.push(Entry::EMPTY);
                            continue;
                        }
                        let eu = e as usize;
                        if self.substitute(c, pool, t, s, eu) {
                            sh.dec_entries.push(Entry::EMPTY);
                            continue;
                        }
                        let e_ephemeral = surv_opt.is_some()
                            && eu < EXPERTS
                            && spec_expert_is_ephemeral(pool.all_warm, pool.n, max_surv[eu]);
                        let ent = pool.lookup_into(
                            eu,
                            stamp,
                            stamp,
                            ReqClass::Demand,
                            e_ephemeral,
                            !e_ephemeral,
                            self.sidecar_fd,
                            &g,
                            &self.io,
                            Some(&mut sh.b_io_reqs),
                        );
                        sh.dec_entries.push(ent);
                    }
                }
                let cur_misses = sh.b_io_reqs.len();
                if cur_misses > 1 {
                    sh.b_io_reqs.sort_unstable_by_key(|r| r.off);
                }
                self.io.push_batch(&mut sh.b_io_reqs);
                // Strictly-lossless Layer l+1 speculative prefetch during partial-residency
                // decode/verify (overlaps Layer l+1 NVMe reads with Layer l FFN + Layer l+1 Attn).
                if l + 1 < pools.len() && l + 1 < self.geom.len() && !pools[l + 1].all_warm {
                    let cur_main_n = pools[l].main_n;
                    let mut anchor = [0u16; TOP_K];
                    let mut n_anchor = 0usize;
                    let mut routed = [0u16; MAX_DECODE_TOKENS * TOP_K];
                    let mut n_routed = 0usize;
                    let mut cold = [0u16; TOP_K];
                    let mut n_cold = 0usize;
                    for (idx, &e_raw) in sh.dec_ids.iter().enumerate() {
                        if e_raw < 0 || (e_raw as usize) >= EXPERTS {
                            continue;
                        }
                        let eu = e_raw as u16;
                        if idx < TOP_K && n_anchor < TOP_K && !anchor[..n_anchor].contains(&eu) {
                            anchor[n_anchor] = eu;
                            n_anchor += 1;
                        }
                        if n_routed < routed.len() && !routed[..n_routed].contains(&eu) {
                            routed[n_routed] = eu;
                            n_routed += 1;
                        }
                        let s_map = pools[l].map[eu as usize];
                        if (s_map < 0 || (s_map as usize) >= cur_main_n)
                            && n_cold < TOP_K
                            && !cold[..n_cold].contains(&eu)
                        {
                            cold[n_cold] = eu;
                            n_cold += 1;
                        }
                    }
                    let next_g = self.geom[l + 1];
                    sh.b_io_reqs.clear();
                    sh.spec_prefetch.observe_and_prefetch(
                        l,
                        nt_eff,
                        cur_misses,
                        &anchor[..n_anchor],
                        &routed[..n_routed],
                        &cold[..n_cold],
                        Some(&mut pools[l + 1]),
                        self.sidecar_fd,
                        Some(&next_g),
                        &mut sh.b_io_reqs,
                    );
                    self.io.push_batch(&mut sh.b_io_reqs);
                }
                self.routes.observe(
                    l,
                    sh.dec_ids
                        .iter()
                        .take(nt_eff * TOP_K)
                        .enumerate()
                        .map(|(i, &id)| (i / TOP_K, i % TOP_K, id as usize)),
                );
                sh.fetched_layer = l;
                sh.fetched_nt = nt_eff;
                sh.fetched_stamp = stamp;
                let xq_rb = g.gate_w.act().unwrap().bytes(N_EMBD);
                if sh.dec_xq.len() < nt_eff * xq_rb {
                    sh.dec_xq.resize(nt_eff * xq_rb, 0);
                }
                for t in 0..nt_eff {
                    let x = (c.src as *const u8).add(t * c.src_nb2) as *const f32;
                    kernels_sys::quantize_row_raw(
                        g.gate_w.act().unwrap(),
                        x,
                        sh.dec_xq[t * xq_rb..].as_mut_ptr(),
                        N_EMBD,
                    );
                }
            }
            FG_EXP_GATE | FG_EXP_UP => {
                let sh = &*self.sh.get();
                let xq_rb = g.gate_w.act().unwrap().bytes(N_EMBD);
                let part_off = if c.kind == FG_EXP_GATE {
                    0
                } else {
                    g.gate_bytes
                };
                let pairs = nt * TOP_K;
                const CHUNK_R: usize = 32;
                let n_chunks = FF_EXP / CHUNK_R;
                let total_units = pairs * n_chunks;
                let u0 = total_units * ith / nth;
                let u1 = total_units * (ith + 1) / nth;

                // Resident-first pass: compute ready experts immediately while misses land
                let mut deferred = Vec::<usize>::new();
                for u in u0..u1 {
                    let p = u / n_chunks;
                    let ent = sh.dec_entries[p];
                    if ent.is_empty() {
                        continue;
                    }
                    if ent.ready() {
                        let t = p / TOP_K;
                        let s = p % TOP_K;
                        let r0 = (u % n_chunks) * CHUNK_R;
                        let out = ((c.dst as *mut u8).add(t * c.dst_nb2 + s * c.dst_nb1)
                            as *mut f32)
                            .add(r0);
                        Self::matvec_r4_or_dot(
                            g.gate_w,
                            g.gate_layout,
                            N_EMBD,
                            ent.ptr.add(part_off),
                            r0,
                            CHUNK_R,
                            sh.dec_xq[t * xq_rb..].as_ptr(),
                            out,
                        );
                    } else {
                        deferred.push(u);
                    }
                }
                for u in deferred {
                    let p = u / n_chunks;
                    let ent = sh.dec_entries[p];
                    self.wait_ready(ent, c);
                    let t = p / TOP_K;
                    let s = p % TOP_K;
                    let r0 = (u % n_chunks) * CHUNK_R;
                    let out =
                        ((c.dst as *mut u8).add(t * c.dst_nb2 + s * c.dst_nb1) as *mut f32).add(r0);
                    Self::matvec_r4_or_dot(
                        g.gate_w,
                        g.gate_layout,
                        N_EMBD,
                        ent.ptr.add(part_off),
                        r0,
                        CHUNK_R,
                        sh.dec_xq[t * xq_rb..].as_ptr(),
                        out,
                    );
                }
            }
            FG_EXP_DOWN => {
                let sh = &*self.sh.get();
                let pairs = nt * TOP_K;
                let aq_rb = g.down_w.act().unwrap().bytes(FF_EXP);
                let mut aq_local = [0u8; 2 * 292]; // FF_EXP = 512 => 2 blocks * 292 B
                let mut cached_p = usize::MAX;
                const CHUNK_R: usize = 64;
                let n_chunks = N_EMBD / CHUNK_R;
                let total_units = pairs * n_chunks;
                let u0 = total_units * ith / nth;
                let u1 = total_units * (ith + 1) / nth;
                for u in u0..u1 {
                    let p = u / n_chunks;
                    let ent = sh.dec_entries[p];
                    if ent.is_empty() {
                        continue;
                    }
                    let t = p / TOP_K;
                    let s = p % TOP_K;
                    if p != cached_p {
                        let a_in =
                            (c.src as *const u8).add(t * c.src_nb2 + s * c.src_nb1) as *const f32;
                        kernels_sys::quantize_row_raw(
                            g.down_w.act().unwrap(),
                            a_in,
                            aq_local.as_mut_ptr(),
                            FF_EXP,
                        );
                        cached_p = p;
                    }
                    self.wait_ready(ent, c);
                    let r0 = (u % n_chunks) * CHUNK_R;
                    let out =
                        ((c.dst as *mut u8).add(t * c.dst_nb2 + s * c.dst_nb1) as *mut f32).add(r0);
                    Self::matvec_r4_or_dot(
                        g.down_w,
                        g.down_layout,
                        FF_EXP,
                        ent.ptr.add(2 * g.gate_bytes),
                        r0,
                        CHUNK_R,
                        aq_local.as_ptr(),
                        out,
                    );
                }
                debug_assert!(aq_rb <= 2 * 292);
            }
            FG_EXP_BATCH
            | FG_EXP_BATCH_LAUNCH
            | FG_EXP_VERIFY_LAUNCH
            | FG_EXP_VERIFY_WAIT
            | FG_EXP_BATCH_WAIT
            | FG_EXP_BATCH_PREP_STEAL
            | FG_EXP_BATCH_HMX_COLLECT
            | FG_EXP_BATCH_TAIL => {
                let is_prep_steal = c.kind == FG_EXP_BATCH_PREP_STEAL;
                let is_verify_launch = c.kind == FG_EXP_VERIFY_LAUNCH;
                let is_launch_only = c.kind == FG_EXP_BATCH_LAUNCH || is_verify_launch;
                let is_hmx_collect = c.kind == FG_EXP_BATCH_HMX_COLLECT;
                let is_tail_only = c.kind == FG_EXP_BATCH_TAIL;
                let is_verify_wait = c.kind == FG_EXP_VERIFY_WAIT;
                let is_wait_only =
                    c.kind == FG_EXP_BATCH_WAIT || is_verify_wait || is_hmx_collect || is_tail_only;
                let xq_rb = g.gate_w.act().unwrap().bytes(N_EMBD);
                let aq_rb = g.down_w.act().unwrap().bytes(FF_EXP);

                // Ultra-fast paths for T == 1 decode:
                // 1) L1-fused fast path when the layer is 100% resident (`all_warm`), for ANY `nth`:
                //    - Wave 1 runs `full = (TOP_K / nth) * nth` whole experts completely in L1
                //      with ZERO barriers and ZERO shared scratch writes (`nth = 1, 2, 4, 8, 12`
                //      complete the entire layer with 0 barriers!).
                //    - Wave 2 (when `nth < TOP_K` and `TOP_K % nth != 0`, e.g. `nth = 6` on 8-core
                //      IdeaCentre Mini) splits the remaining `rem` tail experts across all `nth`
                //      threads with 1 single barrier and L1-local SwiGLU+Q8_K (0 atomics, 0 DRAM t1_aq).
                // 2) Single/two-barrier L1-fused path when all `TOP_K` slots of this token are READY
                //    (cold start or SSD-streaming RAM hit) for ANY `nth`.
                // 3) Fallback 64-chunk resident-first work-stealing path when any slot misses RAM.
                if !is_prep_steal && !is_launch_only && !is_wait_only && nt == 1 {
                    let pool = &(&*self.pools.get())[l];
                    if pool.all_warm {
                        let mut active_slots = [0u8; TOP_K];
                        let mut n_active = 0usize;
                        for s in 0..TOP_K {
                            if *c.ids.add(s) >= 0 {
                                active_slots[n_active] = s as u8;
                                n_active += 1;
                            }
                        }
                        if ith >= n_active {
                            return;
                        }
                        let mut xq_local = std::mem::MaybeUninit::<[u8; 8 * 292]>::uninit();
                        let xq_ptr = xq_local.as_mut_ptr() as *mut u8;
                        debug_assert!(xq_rb <= 8 * 292);
                        kernels_sys::quantize_row_raw(
                            g.gate_w.act().unwrap(),
                            c.src,
                            xq_ptr,
                            N_EMBD,
                        );
                        self.run_t1_l1_fused(
                            &g,
                            c,
                            ith,
                            nth,
                            xq_ptr,
                            &active_slots[..n_active],
                            |slot| {
                                let e = *c.ids.add(slot) as usize;
                                let s = pool.map[e] as usize;
                                pool.slot_ptr(s)
                            },
                        );
                        return;
                    }

                    if ith == 0 {
                        let sh = &mut *self.sh.get();
                        if sh.b_xq.len() < xq_rb {
                            sh.b_xq.resize(xq_rb, 0);
                        }
                        let pools = &mut *self.pools.get();
                        let pool = &mut pools[l];
                        let pre_fetched = sh.fetched_layer == l && sh.fetched_nt == 1;
                        sh.fetched_layer = usize::MAX;
                        let stamp = if pre_fetched {
                            sh.fetched_stamp
                        } else {
                            sh.stamp += 1;
                            sh.stamp
                        };
                        sh.dec_entries.clear();
                        sh.substitutes.clear();
                        sh.b_io_reqs.clear();
                        let row = c.ids;
                        let mut n_active = 0usize;
                        let mut routed = [0u16; TOP_K];
                        let mut n_routed = 0usize;
                        for s in 0..TOP_K {
                            let e_raw = *row.add(s);
                            if e_raw < 0 {
                                sh.dec_entries.push(Entry::EMPTY);
                                continue;
                            }
                            let e = e_raw as usize;
                            if self.substitute(c, pool, 0, s, e) {
                                sh.substitutes.push((0, s, e));
                                sh.dec_entries.push(Entry::EMPTY);
                                continue;
                            }
                            n_active += 1;
                            if e < EXPERTS && n_routed < TOP_K {
                                routed[n_routed] = e as u16;
                                n_routed += 1;
                            }
                            let ent = pool.lookup_into(
                                e,
                                stamp,
                                stamp,
                                ReqClass::Demand,
                                false,
                                !pre_fetched,
                                self.sidecar_fd,
                                &g,
                                &self.io,
                                Some(&mut sh.b_io_reqs),
                            );
                            sh.dec_entries.push(ent);
                        }
                        let cur_misses = sh.b_io_reqs.len();
                        if cur_misses > 1 {
                            sh.b_io_reqs.sort_unstable_by_key(|r| r.off);
                        }
                        self.io.push_batch(&mut sh.b_io_reqs);
                        // Classify each slot once. A read can complete during this scan;
                        // checking readiness again could omit it and reuse a stale slot.
                        let mut pending = [0u8; TOP_K];
                        let (mut ready, mut deferred) = (0, 0);
                        for (s, ent) in sh.dec_entries.iter().enumerate() {
                            if ent.is_empty() {
                                continue;
                            }
                            if ent.ready() {
                                sh.dec_order[ready] = s as u8;
                                ready += 1;
                            } else {
                                pending[deferred] = s as u8;
                                deferred += 1;
                            }
                        }
                        debug_assert_eq!(ready + deferred, n_active);
                        sh.dec_order[ready..n_active].copy_from_slice(&pending[..deferred]);
                        sh.dec_active = n_active;
                        sh.dec_all_ready = deferred == 0;
                        if !pre_fetched
                            && l + 1 < pools.len()
                            && l + 1 < self.geom.len()
                            && !pools[l + 1].all_warm
                        {
                            let cur_main_n = pools[l].main_n;
                            let mut cold = [0u16; TOP_K];
                            let mut n_cold = 0usize;
                            for &eu in &routed[..n_routed] {
                                let s_map = pools[l].map[eu as usize];
                                if (s_map < 0 || (s_map as usize) >= cur_main_n)
                                    && n_cold < TOP_K
                                    && !cold[..n_cold].contains(&eu)
                                {
                                    cold[n_cold] = eu;
                                    n_cold += 1;
                                }
                            }
                            let next_g = self.geom[l + 1];
                            sh.b_io_reqs.clear();
                            sh.spec_prefetch.observe_and_prefetch(
                                l,
                                1,
                                cur_misses,
                                &routed[..n_routed],
                                &routed[..n_routed],
                                &cold[..n_cold],
                                Some(&mut pools[l + 1]),
                                self.sidecar_fd,
                                Some(&next_g),
                                &mut sh.b_io_reqs,
                            );
                            self.io.push_batch(&mut sh.b_io_reqs);
                        }
                        sh.b_next_idx.store(0, Relaxed);
                        kernels_sys::quantize_row_raw(
                            g.gate_w.act().unwrap(),
                            c.src,
                            sh.b_xq.as_mut_ptr(),
                            N_EMBD,
                        );
                    }
                    self.barrier.wait(nth);
                    // Only flip `pool.all_warm` AFTER every thread has passed the entry check
                    // above and synchronized at `self.barrier.wait(nth)`; flipping it earlier
                    // lets late-arriving workers take the zero-barrier fast path and return
                    // without entering this barrier (deadlock).
                    if ith == 0 {
                        (&mut *self.pools.get())[l].refresh_all_warm();
                    }

                    let xq_ptr = (*self.sh.get()).b_xq.as_ptr();
                    let entries_ptr = (*self.sh.get()).dec_entries.as_ptr();
                    let n_active = (*self.sh.get()).dec_active;
                    let dec_order = (*self.sh.get()).dec_order;
                    self.run_substitutes(c);

                    if (*self.sh.get()).dec_all_ready {
                        if ith >= n_active {
                            return;
                        }
                        self.run_t1_l1_fused(
                            &g,
                            c,
                            ith,
                            nth,
                            xq_ptr,
                            &dec_order[..n_active],
                            |slot| (*entries_ptr.add(slot)).ptr,
                        );
                        return;
                    }

                    let t1_gate = (*self.sh.get()).t1_gate.as_mut_ptr();
                    let t1_up = (*self.sh.get()).t1_up.as_mut_ptr();
                    let t1_aq = (*self.sh.get()).t1_aq.as_mut_ptr();

                    // Step 1: up to 64 units (`n_active` experts x 8 chunks of 64 rows) for gate + up, resident-first work-stealing
                    const GU_CHUNK: usize = 64;
                    const GU_PER_EXP: usize = FF_EXP / GU_CHUNK; // 8
                    const GU_MAX: usize = TOP_K * GU_PER_EXP; // 64
                    let gu_total = n_active * GU_PER_EXP;
                    let mut deferred = [0u16; GU_MAX];
                    let mut n_def = 0usize;
                    loop {
                        let u = (*self.sh.get()).b_next_idx.fetch_add(1, Relaxed);
                        if u >= gu_total {
                            break;
                        }
                        let s = dec_order[u / GU_PER_EXP] as usize;
                        let ent = *entries_ptr.add(s);
                        if ent.ready() {
                            let r0 = (u % GU_PER_EXP) * GU_CHUNK;
                            Self::matvec_r4_or_dot(
                                g.gate_w,
                                g.gate_layout,
                                N_EMBD,
                                ent.ptr,
                                r0,
                                GU_CHUNK,
                                xq_ptr,
                                t1_gate.add(s * FF_EXP + r0),
                            );
                            Self::matvec_r4_or_dot(
                                g.gate_w,
                                g.gate_layout,
                                N_EMBD,
                                ent.ptr.add(g.gate_bytes),
                                r0,
                                GU_CHUNK,
                                xq_ptr,
                                t1_up.add(s * FF_EXP + r0),
                            );
                        } else {
                            deferred[n_def] = u as u16;
                            n_def += 1;
                        }
                    }
                    for &du in &deferred[..n_def] {
                        let u = du as usize;
                        let s = dec_order[u / GU_PER_EXP] as usize;
                        let ent = *entries_ptr.add(s);
                        self.wait_ready(ent, c);
                        let r0 = (u % GU_PER_EXP) * GU_CHUNK;
                        Self::matvec_r4_or_dot(
                            g.gate_w,
                            g.gate_layout,
                            N_EMBD,
                            ent.ptr,
                            r0,
                            GU_CHUNK,
                            xq_ptr,
                            t1_gate.add(s * FF_EXP + r0),
                        );
                        Self::matvec_r4_or_dot(
                            g.gate_w,
                            g.gate_layout,
                            N_EMBD,
                            ent.ptr.add(g.gate_bytes),
                            r0,
                            GU_CHUNK,
                            xq_ptr,
                            t1_up.add(s * FF_EXP + r0),
                        );
                    }
                    self.barrier.wait(nth);

                    // Step 2: SwiGLU + quantize Q8_K for the `n_active` active slots (512 floats each)
                    let mut act_buf = [0f32; FF_EXP];
                    let mut idx = ith;
                    while idx < n_active {
                        let s = dec_order[idx] as usize;
                        fg_vec_swiglu(
                            FF_EXP as c_int,
                            act_buf.as_mut_ptr(),
                            t1_gate.add(s * FF_EXP),
                            t1_up.add(s * FF_EXP),
                        );
                        kernels_sys::quantize_row_raw(
                            g.down_w.act().unwrap(),
                            act_buf.as_ptr(),
                            t1_aq.add(s * aq_rb),
                            FF_EXP,
                        );
                        idx += nth;
                    }
                    self.barrier.wait(nth);

                    // Step 3: up to 64 units (`n_active` experts x 8 chunks of 256 rows) for down
                    const DN_CHUNK: usize = 256;
                    const DN_PER_EXP: usize = N_EMBD / DN_CHUNK; // 8
                    let dn_total = n_active * DN_PER_EXP;
                    let d0 = dn_total * ith / nth;
                    let d1 = dn_total * (ith + 1) / nth;
                    for u in d0..d1 {
                        let s = dec_order[u / DN_PER_EXP] as usize;
                        let r0 = (u % DN_PER_EXP) * DN_CHUNK;
                        let ent = *entries_ptr.add(s);
                        let out = ((c.dst as *mut u8).add(s * c.dst_nb1) as *mut f32).add(r0);
                        Self::matvec_r4_or_dot(
                            g.down_w,
                            g.down_layout,
                            FF_EXP,
                            ent.ptr.add(2 * g.gate_bytes),
                            r0,
                            DN_CHUNK,
                            t1_aq.add(s * aq_rb),
                            out,
                        );
                    }
                    return;
                }

                let fused_verify = |planned: bool| {
                    // Full layers have an immutable map. Planned waves instead use the
                    // exact entries pinned by lookup_into, including window slots.
                    let expert_ptr = |idx: usize| {
                        if planned {
                            (&(*self.sh.get()).b_wave_entries)[0][idx].ptr
                        } else {
                            let pool = &(&*self.pools.get())[l];
                            let e = (&(*self.sh.get()).b_experts)[idx] as usize;
                            pool.slot_ptr(pool.map[e] as usize)
                        }
                    };
                    let xq_base = (*self.dec_verify_xq.get()).as_ptr() as *const u8;
                    static DIRECT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    let direct = *DIRECT
                        .get_or_init(|| std::env::var("OXE_SINGLETON_GEMV").as_deref() == Ok("1"));
                    let nd = (*self.sh.get()).b_experts.len();
                    const GU_STRIP: usize = 64;
                    const DN_STRIP: usize = 256;
                    let mut g_buf = std::mem::MaybeUninit::<[[f32; FF_EXP]; 8]>::uninit();
                    let mut u_buf = std::mem::MaybeUninit::<[[f32; FF_EXP]; 8]>::uninit();
                    let mut g_strip_buf =
                        std::mem::MaybeUninit::<[[f32; GU_STRIP]; MAX_DECODE_TOKENS]>::uninit();
                    let mut u_strip_buf =
                        std::mem::MaybeUninit::<[[f32; GU_STRIP]; MAX_DECODE_TOKENS]>::uninit();
                    let mut act_buf =
                        std::mem::MaybeUninit::<[[f32; FF_EXP]; MAX_DECODE_TOKENS]>::uninit();
                    let mut aq_buf =
                        std::mem::MaybeUninit::<[[u8; 2 * 292]; MAX_DECODE_TOKENS]>::uninit();
                    let g_base = g_buf.as_mut_ptr() as *mut f32;
                    let u_base = u_buf.as_mut_ptr() as *mut f32;
                    let g_strip_base = g_strip_buf.as_mut_ptr() as *mut f32;
                    let u_strip_base = u_strip_buf.as_mut_ptr() as *mut f32;
                    let act_base = act_buf.as_mut_ptr() as *mut f32;
                    let aq_base = aq_buf.as_mut_ptr() as *mut u8;
                    debug_assert!(aq_rb <= 2 * 292);
                    let mut e_idx = (*self.sh.get()).b_next_idx.fetch_add(1, Relaxed);
                    while e_idx < nd {
                        let ent_ptr = expert_ptr(e_idx);
                        let pairs = &(&(*self.sh.get()).b_pairs)[e_idx];
                        let n_chunks = pairs.len().div_ceil(MAX_DECODE_TOKENS);
                        let mut next_e_idx = usize::MAX;
                        for (ci, grp) in pairs.chunks(MAX_DECODE_TOKENS).enumerate() {
                            let np = grp.len();
                            if direct && np == 1 {
                                // Same quantized token and destination slot as the grouped path.
                                // The combine still reads slots in the original router order.
                                let (tok, slot) = grp[0];
                                let out = (c.dst as *mut u8)
                                    .add(tok as usize * c.dst_nb2 + slot as usize * c.dst_nb1);
                                Self::run_whole_expert_l1(
                                    &g,
                                    ent_ptr,
                                    xq_base.add(tok as usize * xq_rb),
                                    out.cast(),
                                );
                            } else if np <= if direct { 4 } else { 8 } {
                                let mut acts = [std::ptr::null::<u8>(); 8];
                                let mut g_outs = [std::ptr::null_mut::<f32>(); 8];
                                let mut u_outs = [std::ptr::null_mut::<f32>(); 8];
                                let mut d_acts = [std::ptr::null::<u8>(); 8];
                                let mut d_outs = [std::ptr::null_mut::<f32>(); 8];
                                for (i, &(tok, slot)) in grp.iter().enumerate() {
                                    acts[i] = xq_base.add(tok as usize * xq_rb);
                                    g_outs[i] = g_base.add(i * FF_EXP);
                                    u_outs[i] = u_base.add(i * FF_EXP);
                                    d_acts[i] = aq_base.add(i * aq_rb);
                                    d_outs[i] = (c.dst as *mut u8)
                                        .add(tok as usize * c.dst_nb2 + slot as usize * c.dst_nb1)
                                        as *mut f32;
                                }
                                if Self::pack_expert(
                                    &g,
                                    ent_ptr,
                                    &acts[..np],
                                    g_base,
                                    u_base,
                                    aq_base,
                                ) {
                                    // The packed rows feed down directly.
                                } else if np == 1
                                    && Self::try_gate_up(&g, ent_ptr, acts[0], act_base)
                                {
                                    kernels_sys::quantize_row_raw(
                                        g.down_w.act().unwrap(),
                                        act_base,
                                        aq_base,
                                        FF_EXP,
                                    );
                                } else {
                                    if np == 1 {
                                        Self::matvec_r4_or_dot(
                                            g.gate_w,
                                            g.gate_layout,
                                            N_EMBD,
                                            ent_ptr,
                                            0,
                                            FF_EXP,
                                            acts[0],
                                            g_outs[0],
                                        );
                                        Self::matvec_r4_or_dot(
                                            g.gate_w,
                                            g.gate_layout,
                                            N_EMBD,
                                            ent_ptr.add(g.gate_bytes),
                                            0,
                                            FF_EXP,
                                            acts[0],
                                            u_outs[0],
                                        );
                                    } else {
                                        Self::matvec_chunk_lanes(
                                            g.gate_w,
                                            g.gate_layout,
                                            N_EMBD,
                                            ent_ptr,
                                            0,
                                            FF_EXP,
                                            &acts[..np],
                                            &g_outs[..np],
                                        );
                                        Self::matvec_chunk_lanes(
                                            g.gate_w,
                                            g.gate_layout,
                                            N_EMBD,
                                            ent_ptr.add(g.gate_bytes),
                                            0,
                                            FF_EXP,
                                            &acts[..np],
                                            &u_outs[..np],
                                        );
                                    }
                                    for i in 0..np {
                                        fg_vec_swiglu(
                                            FF_EXP as c_int,
                                            act_base,
                                            g_outs[i],
                                            u_outs[i],
                                        );
                                        kernels_sys::quantize_row_raw(
                                            g.down_w.act().unwrap(),
                                            act_base,
                                            aq_base.add(i * aq_rb),
                                            FF_EXP,
                                        );
                                    }
                                }
                                // Steal-1-ahead prefetch right before `down` on the last chunk so the
                                // next expert's first 2 KiB of gate weights streams into L1/L2 while
                                // this expert's down projection runs.
                                if ci + 1 == n_chunks {
                                    next_e_idx = (*self.sh.get()).b_next_idx.fetch_add(1, Relaxed);
                                    if next_e_idx < nd {
                                        prefetch_expert_head(expert_ptr(next_e_idx), g.gate_bytes);
                                    }
                                }
                                if np == 1 {
                                    Self::matvec_r4_or_dot(
                                        g.down_w,
                                        g.down_layout,
                                        FF_EXP,
                                        ent_ptr.add(2 * g.gate_bytes),
                                        0,
                                        N_EMBD,
                                        d_acts[0],
                                        d_outs[0],
                                    );
                                } else {
                                    Self::matvec_chunk_lanes(
                                        g.down_w,
                                        g.down_layout,
                                        FF_EXP,
                                        ent_ptr.add(2 * g.gate_bytes),
                                        0,
                                        N_EMBD,
                                        &d_acts[..np],
                                        &d_outs[..np],
                                    );
                                }
                            } else {
                                // L2-tiled pass (5+ with direct dispatch): strip-mines `gate+up` (64 rows,
                                // ~68 KiB) with fused L1-hot SwiGLU and `down` (256 rows, ~68 KiB) so
                                // all 1.57 MiB of expert weights stream from DRAM ONCE instead of twice!
                                let mut acts = [std::ptr::null::<u8>(); MAX_DECODE_TOKENS];
                                let mut g_souts = [std::ptr::null_mut::<f32>(); MAX_DECODE_TOKENS];
                                let mut u_souts = [std::ptr::null_mut::<f32>(); MAX_DECODE_TOKENS];
                                let mut d_acts = [std::ptr::null::<u8>(); MAX_DECODE_TOKENS];
                                let mut d_outs = [std::ptr::null_mut::<f32>(); MAX_DECODE_TOKENS];
                                for (i, &(tok, slot)) in grp.iter().enumerate() {
                                    acts[i] = xq_base.add(tok as usize * xq_rb);
                                    g_souts[i] = g_strip_base.add(i * GU_STRIP);
                                    u_souts[i] = u_strip_base.add(i * GU_STRIP);
                                    d_acts[i] = aq_base.add(i * aq_rb);
                                    d_outs[i] = (c.dst as *mut u8)
                                        .add(tok as usize * c.dst_nb2 + slot as usize * c.dst_nb1)
                                        as *mut f32;
                                }
                                let up_ptr = ent_ptr.add(g.gate_bytes);
                                let dn_ptr = ent_ptr.add(2 * g.gate_bytes);
                                let packed = Self::pack_expert(
                                    &g,
                                    ent_ptr,
                                    &acts[..np],
                                    g_base,
                                    u_base,
                                    aq_base,
                                );
                                let mut r0 = 0usize;
                                while !packed && r0 < FF_EXP {
                                    let nr = (FF_EXP - r0).min(GU_STRIP);
                                    Self::matvec_chunk_lanes(
                                        g.gate_w,
                                        g.gate_layout,
                                        N_EMBD,
                                        ent_ptr,
                                        r0,
                                        nr,
                                        &acts[..np.min(8)],
                                        &g_souts[..np.min(8)],
                                    );
                                    if np == 9 {
                                        Self::matvec_r4_or_dot(
                                            g.gate_w,
                                            g.gate_layout,
                                            N_EMBD,
                                            ent_ptr,
                                            r0,
                                            nr,
                                            acts[8],
                                            g_souts[8],
                                        );
                                    } else if np > 9 {
                                        Self::matvec_chunk_lanes(
                                            g.gate_w,
                                            g.gate_layout,
                                            N_EMBD,
                                            ent_ptr,
                                            r0,
                                            nr,
                                            &acts[8..np],
                                            &g_souts[8..np],
                                        );
                                    }
                                    Self::matvec_chunk_lanes(
                                        g.gate_w,
                                        g.gate_layout,
                                        N_EMBD,
                                        up_ptr,
                                        r0,
                                        nr,
                                        &acts[..np.min(8)],
                                        &u_souts[..np.min(8)],
                                    );
                                    if np == 9 {
                                        Self::matvec_r4_or_dot(
                                            g.gate_w,
                                            g.gate_layout,
                                            N_EMBD,
                                            up_ptr,
                                            r0,
                                            nr,
                                            acts[8],
                                            u_souts[8],
                                        );
                                    } else if np > 9 {
                                        Self::matvec_chunk_lanes(
                                            g.gate_w,
                                            g.gate_layout,
                                            N_EMBD,
                                            up_ptr,
                                            r0,
                                            nr,
                                            &acts[8..np],
                                            &u_souts[8..np],
                                        );
                                    }
                                    for i in 0..np {
                                        fg_vec_swiglu(
                                            nr as c_int,
                                            act_base.add(i * FF_EXP + r0),
                                            g_souts[i],
                                            u_souts[i],
                                        );
                                    }
                                    r0 += nr;
                                }
                                if !packed {
                                    for i in 0..np {
                                        kernels_sys::quantize_row_raw(
                                            g.down_w.act().unwrap(),
                                            act_base.add(i * FF_EXP),
                                            aq_base.add(i * aq_rb),
                                            FF_EXP,
                                        );
                                    }
                                }
                                if ci + 1 == n_chunks {
                                    next_e_idx = (*self.sh.get()).b_next_idx.fetch_add(1, Relaxed);
                                    if next_e_idx < nd {
                                        prefetch_expert_head(expert_ptr(next_e_idx), g.gate_bytes);
                                    }
                                }
                                let mut d_souts = [std::ptr::null_mut::<f32>(); MAX_DECODE_TOKENS];
                                let mut dr0 = 0usize;
                                while dr0 < N_EMBD {
                                    let nr = (N_EMBD - dr0).min(DN_STRIP);
                                    for i in 0..np {
                                        d_souts[i] = d_outs[i].add(dr0);
                                    }
                                    Self::matvec_chunk_lanes(
                                        g.down_w,
                                        g.down_layout,
                                        FF_EXP,
                                        dn_ptr,
                                        dr0,
                                        nr,
                                        &d_acts[..np.min(8)],
                                        &d_souts[..np.min(8)],
                                    );
                                    if np == 9 {
                                        Self::matvec_r4_or_dot(
                                            g.down_w,
                                            g.down_layout,
                                            FF_EXP,
                                            dn_ptr,
                                            dr0,
                                            nr,
                                            d_acts[8],
                                            d_souts[8],
                                        );
                                    } else if np > 9 {
                                        Self::matvec_chunk_lanes(
                                            g.down_w,
                                            g.down_layout,
                                            FF_EXP,
                                            dn_ptr,
                                            dr0,
                                            nr,
                                            &d_acts[8..np],
                                            &d_souts[8..np],
                                        );
                                    }
                                    dr0 += nr;
                                }
                            }
                        }
                        e_idx = if next_e_idx != usize::MAX {
                            next_e_idx
                        } else {
                            (*self.sh.get()).b_next_idx.fetch_add(1, Relaxed)
                        };
                    }
                };

                // Ultra-fast single-barrier L1-fused verify path for `nt in 2..=16` when the layer
                // is 100% resident (`all_warm`): skips `pool.lookup`, wave planning, `ent.ready()`,
                // DRAM `t1_aq`, and the second barrier completely. LPT ordering runs multi-token
                // experts first so 1-token experts balance the tail across all cores.
                if !is_prep_steal
                    && !is_launch_only
                    && !is_wait_only
                    && (2..=MAX_DECODE_TOKENS).contains(&nt)
                    && (&*self.pools.get())[l].all_warm
                {
                    debug_assert!(xq_rb <= 8 * 292);
                    // Parallel input Q8_K quantization overlapped with Thread 0's expert bucket
                    // planning before the existing single barrier (0 extra barriers). When
                    // `nth > nt` (e.g. 12-core Yoga with `nt <= 11`), threads `1..=nt` quantize
                    // every row so Thread 0 finishes bucket planning with zero quant delay.
                    let dec_xq_base = (*self.dec_verify_xq.get()).as_mut_ptr() as *mut u8;
                    if nth > nt {
                        if ith >= 1 && ith <= nt {
                            let t = ith - 1;
                            let x = (c.src as *const u8).add(t * c.src_nb2) as *const f32;
                            kernels_sys::quantize_row_raw(
                                g.gate_w.act().unwrap(),
                                x,
                                dec_xq_base.add(t * xq_rb),
                                N_EMBD,
                            );
                        }
                    } else if ith != 0 {
                        let mut t = ith;
                        while t < nt {
                            let x = (c.src as *const u8).add(t * c.src_nb2) as *const f32;
                            kernels_sys::quantize_row_raw(
                                g.gate_w.act().unwrap(),
                                x,
                                dec_xq_base.add(t * xq_rb),
                                N_EMBD,
                            );
                            t += nth;
                        }
                    }
                    if ith == 0 {
                        let pool_ref = &(&*self.pools.get())[l];
                        // Plan shrink BEFORE barrier without mutating `verify_active_lanes` so
                        // worker threads entering `expert_trampoline` all see the same `nt`.
                        let nt_eff = self.plan_shrink_verify_lanes(c, nt, pool_ref);
                        let sh = &mut *self.sh.get();
                        sh.b_prep_nt = nt_eff;
                        sh.fetched_layer = usize::MAX;
                        sh.b_experts.clear();
                        for t in 0..nt_eff {
                            let row = (c.ids as *const u8).add(t * c.ids_nb1) as *const i32;
                            for s in 0..TOP_K {
                                let e_raw = *row.add(s);
                                if e_raw < 0 {
                                    continue;
                                }
                                let e = e_raw as usize;
                                if sh.b_buckets[e].is_empty() {
                                    sh.b_experts.push(e as u32);
                                }
                                sh.b_buckets[e].push((t as u32, s as u32));
                            }
                        }
                        {
                            let buckets = &sh.b_buckets;
                            sh.b_experts.sort_unstable_by(|&a, &b| {
                                buckets[b as usize]
                                    .len()
                                    .cmp(&buckets[a as usize].len())
                                    .then_with(|| a.cmp(&b))
                            });
                        }
                        self.routes.rendezvous(
                            &mut sh.b_experts,
                            nt_eff,
                            2 * g.gate_bytes + g.down_bytes,
                            true,
                        );
                        self.routes.observe(
                            l,
                            sh.b_experts.iter().flat_map(|&id| {
                                sh.b_buckets[id as usize]
                                    .iter()
                                    .map(move |&(t, s)| (t as usize, s as usize, id as usize))
                            }),
                        );
                        let nd = sh.b_experts.len();
                        self.verify_unique_experts_sum.fetch_add(nd as u64, Relaxed);
                        self.verify_unique_experts_layers.fetch_add(1, Relaxed);
                        for idx in 0..nd {
                            let e = sh.b_experts[idx] as usize;
                            sh.b_pairs[idx].clear();
                            sh.b_pairs[idx].extend_from_slice(&sh.b_buckets[e]);
                            sh.b_buckets[e].clear();
                        }
                        sh.b_next_idx.store(0, Relaxed);
                        if nth <= nt {
                            let mut t = 0usize;
                            while t < nt_eff {
                                let x = (c.src as *const u8).add(t * c.src_nb2) as *const f32;
                                kernels_sys::quantize_row_raw(
                                    g.gate_w.act().unwrap(),
                                    x,
                                    dec_xq_base.add(t * xq_rb),
                                    N_EMBD,
                                );
                                t += nth;
                            }
                        }
                    }
                    self.barrier.wait(nth);
                    if ith == 0 {
                        self.publish_verify_lanes(l, (*self.sh.get()).b_prep_nt, nt);
                    }

                    fused_verify(false);
                    return;
                }

                // Fast-path handshake for schedule-inverted DualPipe: if FG_EXP_BATCH_PREP_STEAL
                // already ran Step 0 + b_xq quantize for (l, nt), FG_EXP_BATCH_LAUNCH skips straight
                // to launching HMX MoE waves 0 and 1!
                if c.kind == FG_EXP_BATCH_LAUNCH {
                    let prep_hit = {
                        let sh = &*self.sh.get();
                        sh.b_prep_layer == l && sh.b_prep_nt == nt
                    };
                    if prep_hit {
                        #[cfg(feature = "npu-prefill")]
                        {
                            let count = (*self.sh.get()).moe_waves.len();
                            if count > 0 {
                                self.launch_moe_wave(c, &g, 0, 0);
                            }
                            if count > 1 {
                                self.launch_moe_wave(c, &g, 0, 1);
                            }
                            if count == 0 {
                                self.barrier.wait(nth);
                            }
                        }
                        #[cfg(not(feature = "npu-prefill"))]
                        self.barrier.wait(nth);
                        if ith == 0 {
                            (*self.sh.get()).b_prep_layer = usize::MAX;
                            if !c.dst.is_null() {
                                *c.dst = 0.0;
                            }
                        }
                        return;
                    }
                }

                // Step 0: thread 0 sizes shared xq buffer & plans waves; barrier before parallel quantize
                if !is_wait_only {
                    if nt <= MAX_DECODE_TOKENS {
                        debug_assert!(xq_rb <= 8 * 292);
                        let dec_xq_base = (*self.dec_verify_xq.get()).as_mut_ptr() as *mut u8;
                        if nth > nt {
                            if ith >= 1 && ith <= nt {
                                let t = ith - 1;
                                let x = (c.src as *const u8).add(t * c.src_nb2) as *const f32;
                                kernels_sys::quantize_row_raw(
                                    g.gate_w.act().unwrap(),
                                    x,
                                    dec_xq_base.add(t * xq_rb),
                                    N_EMBD,
                                );
                            }
                        } else if ith != 0 {
                            let mut t = ith;
                            while t < nt {
                                let x = (c.src as *const u8).add(t * c.src_nb2) as *const f32;
                                kernels_sys::quantize_row_raw(
                                    g.gate_w.act().unwrap(),
                                    x,
                                    dec_xq_base.add(t * xq_rb),
                                    N_EMBD,
                                );
                                t += nth;
                            }
                        }
                    }
                    if ith == 0 {
                        let pools = &mut *self.pools.get();
                        let pool = &mut pools[l];
                        // Plan shrink BEFORE barrier without mutating `verify_active_lanes` so
                        // worker threads entering `expert_trampoline` all see the same `nt`.
                        let nt_eff = if !is_launch_only && (2..=MAX_DECODE_TOKENS).contains(&nt) {
                            self.plan_shrink_verify_lanes(c, nt, pool)
                        } else {
                            nt
                        };
                        let sh = &mut *self.sh.get();
                        sh.b_prep_layer = if is_prep_steal { l } else { usize::MAX };
                        sh.b_prep_nt = nt_eff;
                        if sh.b_xq.len() < nt_eff * xq_rb {
                            sh.b_xq.resize(nt_eff * xq_rb, 0);
                        }
                        // v0.5.19 `:turbo` Skip-Token MoE (`L4..L-3`, `prompt >= 4K`, `nt >= 512`):
                        // always keeps sinks (`gpos < 64`), tail (`gpos >= prompt_len - 256`), and
                        // top `keep_pct%` middle tokens ranked by FFN-input L2 energy (`c.src`).
                        // Skipped tokens still run 100% exact QKV/GDN/KV/`shexp`/residual!
                        let keep_pct = TURBO_SKIP_KEEP_PCT.load(Acquire);
                        let skip_active = if keep_pct > 0
                            && nt_eff >= TURBO_SKIP_MIN_CHUNK
                            && l >= TURBO_SKIP_EDGE_FIRST
                            && l + TURBO_SKIP_EDGE_LAST < LAYERS
                        {
                            let gen = TURBO_SKIP_GEN.load(Acquire);
                            if sh.b_skip_gen != gen {
                                sh.b_skip_gen = gen;
                                sh.b_layer_pos_off = [0; LAYERS];
                            }
                            let prompt_len = TURBO_SKIP_PROMPT_LEN.load(Relaxed);
                            let chunk_pos0 = TURBO_SKIP_CHUNK_POS0.load(Relaxed);
                            let local_off = sh.b_layer_pos_off[l];
                            sh.b_layer_pos_off[l] = local_off + nt_eff;
                            let gpos0 = chunk_pos0 + local_off;
                            if prompt_len >= TURBO_SKIP_MIN_PROMPT && !c.src.is_null() {
                                sh.b_skip_scores.clear();
                                sh.b_skip_scores.reserve(nt_eff);
                                for t in 0..nt_eff {
                                    let x = (c.src as *const u8).add(t * c.src_nb2) as *const f32;
                                    sh.b_skip_scores.push(token_l2_energy(x, N_EMBD));
                                }
                                let n_skip = select_turbo_skip_mask(
                                    nt_eff,
                                    gpos0,
                                    prompt_len,
                                    keep_pct,
                                    &sh.b_skip_scores,
                                    &mut sh.b_skip_mask,
                                    &mut sh.b_skip_ranked,
                                );
                                n_skip > 0
                            } else {
                                false
                            }
                        } else {
                            if keep_pct > 0 {
                                let gen = TURBO_SKIP_GEN.load(Acquire);
                                if sh.b_skip_gen != gen {
                                    sh.b_skip_gen = gen;
                                    sh.b_layer_pos_off = [0; LAYERS];
                                }
                                if l < LAYERS {
                                    sh.b_layer_pos_off[l] += nt_eff;
                                }
                            }
                            false
                        };
                        let dst_is_exp = !c.dst.is_null()
                            && c.dst_nb1 >= N_EMBD * std::mem::size_of::<f32>()
                            && c.dst_nb2 >= TOP_K * N_EMBD * std::mem::size_of::<f32>();
                        sh.b_skip_active = skip_active;
                        sh.b_skip_zeroed = skip_active && !is_launch_only && dst_is_exp;
                        // Group (token, slot) by expert 0..EXPERTS using reusable pre-allocated buckets
                        sh.b_first_seen.clear();
                        sh.substitutes.clear();
                        for t in 0..nt_eff {
                            if skip_active && sh.b_skip_mask[t] != 0 {
                                continue;
                            }
                            let row = (c.ids as *const u8).add(t * c.ids_nb1) as *const i32;
                            for s in 0..TOP_K {
                                let e_raw = *row.add(s);
                                if e_raw < 0 {
                                    continue;
                                }
                                let e = e_raw as usize;
                                if self.substitute(c, pool, t, s, e) {
                                    sh.substitutes.push((t, s, e));
                                    continue;
                                }
                                if sh.b_buckets[e].is_empty() {
                                    sh.b_first_seen.push(e as u32);
                                }
                                sh.b_buckets[e].push((t as u32, s as u32));
                            }
                        }
                        // Classify for IO and hot-tier promotion before choosing compute order.
                        let pre_fetched = sh.fetched_layer == l && sh.fetched_nt == nt_eff;
                        sh.fetched_layer = usize::MAX;
                        let bypass = nt > MAX_DECODE_TOKENS && !pre_fetched;
                        let count_lfu = nt <= MAX_DECODE_TOKENS && !pre_fetched;
                        sh.b_bypass = bypass;
                        sh.b_resident.clear();
                        sh.b_missing.clear();
                        for &e in &sh.b_first_seen {
                            if pool.is_resident(e as usize) {
                                sh.b_resident.push(e);
                            } else {
                                sh.b_missing.push(e);
                            }
                        }
                        // Longest Processing Time (LPT) ordering for resident experts: heavy experts
                        // with many routed tokens run first, light experts fill the tail -> minimizes
                        // multi-core straggler imbalance across all 40 layers.
                        sort_by_pairs(&mut sh.b_resident, &sh.b_buckets);
                        // Bounded warm-state hot-tier promotion: if a super-hot prefill expert is
                        // sitting in CPU Arena while a cold expert occupies a zero-copy rpcmem slot,
                        // swap up to MAX_PROMOTES_PER_LAYER experts before Wave 0 lookup.
                        if nt >= 64 && pool.hot_n > 0 {
                            pool.promote_hot_candidates(
                                &sh.b_resident,
                                &sh.b_buckets,
                                &mut sh.promote_tmp,
                                MAX_PROMOTES_PER_LAYER,
                            );
                        }
                        // HMX consumes FP16 inputs and CPU uses Q8_K. Prefer full-layer
                        // Wave-0 HMX planning whenever the pool holds either all active
                        // experts (`single_io_wave`) or the entire deterministic HMX prefix
                        // (`hmx_prefix > 0`, standard on 32 GiB hosts with 200-256 slots):
                        // this keeps 100% residency-independent HMX membership across all
                        // 32 GiB quotas AND preserves full HMX||CPU DualPipe overlap.
                        // Only tiny low-RAM pools where `hmx_prefix` cannot fit in Wave 0
                        // fall back to fixed 16-expert groups (`grouped = true`).
                        #[cfg(feature = "npu-prefill")]
                        let can_hmx = !is_verify_launch
                            && nt >= 64
                            && self.npu.is_some_and(|p| {
                                !(*p).grouped_verify()
                                    && resolve_layer_moe_dispatch(
                                        &g,
                                        &*p,
                                        self.layer_w4a8[l] && self.allow_routed_w4a8.load(Acquire),
                                    )
                                    .is_some()
                                    && (*p).moe_staging_for_layer(l).is_some()
                            });
                        #[cfg(not(feature = "npu-prefill"))]
                        let can_hmx = false;
                        const GROUP: usize = 16;
                        let single_io_wave = pool.n == EXPERTS || sh.b_first_seen.len() <= pool.n;
                        let miss_wave = (pool.window_slots() / 2).max(8).min(pool.n / 2);
                        sh.b_experts.clear();
                        #[cfg(feature = "npu-prefill")]
                        let hmx_prefix = if can_hmx && !single_io_wave && pool.window_slots() > 0 {
                            let pct = resolve_moe_pct(
                                std::env::var("OXE_NPU_MOE_PCT").ok().as_deref(),
                                true,
                                nth,
                            );
                            sh.b_experts.extend_from_slice(&sh.b_first_seen);
                            streaming_hmx_prefix(
                                &mut sh.b_experts,
                                &sh.b_buckets,
                                pct,
                                pool.n - miss_wave,
                            )
                        } else {
                            0
                        };
                        #[cfg(not(feature = "npu-prefill"))]
                        let hmx_prefix = 0;
                        let grouped = can_hmx && !single_io_wave && hmx_prefix == 0;
                        sh.b_grouped = grouped;
                        if grouped || single_io_wave {
                            // Deterministic total order independent of residency / hot-tier state:
                            // (pair_count DESC, expert_id ASC) across ALL active experts in this layer!
                            sh.b_experts.clear();
                            sh.b_experts.extend_from_slice(&sh.b_first_seen);
                            sort_by_pairs(&mut sh.b_experts, &sh.b_buckets);
                        } else if hmx_prefix > 0 {
                            // Deterministic HMX prefix [0..hmx_prefix]; ready-first CPU tail after.
                            sh.b_experts[hmx_prefix..]
                                .sort_unstable_by_key(|&e| (!pool.is_resident(e as usize), e));
                        } else {
                            sh.b_experts.clear();
                            let n_priority_fill = if bypass && pool.window_slots() > 0 {
                                pool.empty_main_slots()
                            } else if bypass && pool.hot_n > 0 {
                                pool.empty_hot_slots()
                            } else {
                                0
                            };
                            if n_priority_fill > 0 && sh.b_missing.len() > n_priority_fill {
                                let buckets = &sh.b_buckets;
                                sh.b_missing.sort_unstable_by(|&a, &b| {
                                    buckets[b as usize]
                                        .len()
                                        .cmp(&buckets[a as usize].len())
                                        .then_with(|| a.cmp(&b))
                                });
                                sh.b_missing[n_priority_fill..].sort_unstable();
                            } else {
                                sh.b_missing.sort_unstable();
                            }
                            sh.b_experts.extend_from_slice(&sh.b_resident);
                            sh.b_experts.extend_from_slice(&sh.b_missing);
                        }
                        #[cfg(feature = "npu-prefill")]
                        let verify_hot = if is_verify_launch
                            && self.layer_w4a8[l]
                            && self.allow_routed_w4a8.load(Acquire)
                            && self.npu.is_some_and(|p| {
                                let npu = &*p;
                                npu.supports_moe_ffn_slab()
                                    && npu.moe_staging_for_layer(l).is_some()
                                    && resolve_layer_moe_dispatch(&g, npu, true)
                                        .is_some_and(|(_, _, _, w4a8)| w4a8)
                            }) {
                            sh.w4a8_hot.get_mut().unwrap().get(l).map(|hot| {
                                let buckets = &sh.b_buckets;
                                let rank = |e: u32| {
                                    let e = e as usize;
                                    let resident = pool.is_resident(e);
                                    let packed = hot.exp_to_slot[e] >= 0;
                                    (!resident, !packed, std::cmp::Reverse(buckets[e].len()), e)
                                };
                                sh.b_experts.sort_unstable_by_key(|&e| rank(e));
                                // Seed the mirror from already resident CPU weights, with
                                // the same bounded first-touch work as a prefill promotion.
                                let resident = sh
                                    .b_experts
                                    .iter()
                                    .take_while(|&&e| pool.is_resident(e as usize))
                                    .count();
                                let packed = sh.b_experts[..resident]
                                    .iter()
                                    .take_while(|&&e| hot.exp_to_slot[e as usize] >= 0)
                                    .count();
                                resident
                                    .min(hot.slots.len())
                                    .min(packed + MAX_W4A8_PROMOTES_PER_CALL)
                            })
                        } else {
                            None
                        };
                        if !is_launch_only {
                            self.routes.rendezvous(
                                &mut sh.b_experts,
                                nt_eff,
                                2 * g.gate_bytes + g.down_bytes,
                                single_io_wave,
                            );
                        }
                        self.routes.observe(
                            l,
                            sh.b_experts.iter().flat_map(|&id| {
                                sh.b_buckets[id as usize]
                                    .iter()
                                    .map(move |&(t, s)| (t as usize, s as usize, id as usize))
                            }),
                        );
                        sh.lm_cuts.clear();
                        #[cfg(feature = "npu-prefill")]
                        if can_hmx
                            && c.kind == FG_EXP_BATCH
                            && (2049..=8192).contains(&nt)
                            && moe_multiwave_enabled()
                        {
                            let dual = l >= 2
                                && std::env::var("OXE_DUAL_MICROBATCH")
                                    .map_or(true, |v| v.trim() != "0");
                            let min_tokens = if dual {
                                (*self.npu.expect("can_hmx requires staging")).min_tokens
                            } else {
                                usize::MAX
                            };
                            let pct = resolve_moe_pct(
                                std::env::var("OXE_NPU_MOE_PCT").ok().as_deref(),
                                true,
                                nth,
                            );
                            split_layer_routes(
                                &mut sh.b_buckets,
                                &mut sh.lm_cpu,
                                &mut sh.lm_cuts,
                                nt,
                                min_tokens,
                                pct,
                            );
                            sort_by_pairs(&mut sh.b_experts, &sh.b_buckets);
                            sh.b_global_hmx = sh
                                .b_experts
                                .iter()
                                .take_while(|&&id| !sh.b_buckets[id as usize].is_empty())
                                .count();
                            sh.b_grouped = !single_io_wave;
                        }
                        let nd = sh.b_experts.len();
                        if nt <= MAX_DECODE_TOKENS && !is_launch_only {
                            self.verify_unique_experts_sum.fetch_add(nd as u64, Relaxed);
                            self.verify_unique_experts_layers.fetch_add(1, Relaxed);
                        }
                        for idx in 0..nd {
                            let e = sh.b_experts[idx] as usize;
                            sh.b_pairs[idx].clear();
                            sh.b_pairs[idx].extend_from_slice(&sh.b_buckets[e]);
                            sh.b_buckets[e].clear();
                        }
                        sh.b_wave_bounds.clear();
                        if nd > 0 {
                            if !sh.lm_cuts.is_empty() && !single_io_wave {
                                // Keep room for the next read window, even on
                                // partially resident hosts.
                                let step = (pool.n / 2).max(GROUP);
                                for start in (0..nd).step_by(step) {
                                    sh.b_wave_bounds.push((start, (start + step).min(nd)));
                                }
                            } else if grouped {
                                for start in (0..nd).step_by(GROUP) {
                                    sh.b_wave_bounds.push((start, (start + GROUP).min(nd)));
                                }
                            } else if single_io_wave {
                                sh.b_wave_bounds.push((0, nd));
                            } else if (bypass || hmx_prefix > 0) && pool.window_slots() > 0 {
                                // Demand the complete HMX prefix even on a cold cache.
                                // Leave room for the next prefetch while wave zero is pinned.
                                let n_res = sh.b_resident.len();
                                let w0_res = n_res.max(hmx_prefix).min(pool.n - miss_wave);
                                if w0_res > 0 {
                                    sh.b_wave_bounds.push((0, w0_res));
                                }
                                let mut pos = w0_res;
                                while pos < nd {
                                    let end = (pos + miss_wave).min(nd);
                                    sh.b_wave_bounds.push((pos, end));
                                    pos = end;
                                }
                            } else {
                                let wave_max = (pool.n / 2).max(16);
                                let mut pos = 0;
                                while pos < nd {
                                    let end = (pos + wave_max).min(nd);
                                    sh.b_wave_bounds.push((pos, end));
                                    pos = end;
                                }
                            }
                        }
                        let n_waves = sh.b_wave_bounds.len();
                        sh.b_n_waves = n_waves;
                        if !is_verify_launch && nt <= MAX_DECODE_TOKENS && n_waves == 1 {
                            let need_f = nt * TOP_K * FF_EXP;
                            if sh.t1_gate.len() < need_f {
                                sh.t1_gate.resize(need_f, 0.0);
                                sh.t1_up.resize(need_f, 0.0);
                            }
                            let need_aq = nt * TOP_K * aq_rb;
                            if sh.t1_aq.len() < need_aq {
                                sh.t1_aq.resize(need_aq, 0);
                            }
                        }

                        // Issue wave 0 (Demand) and prefetch wave 1 (Prefetch) with disjoint stamps.
                        // On partial-residency verify batches, experts touched ONLY by low-survival
                        // speculative lanes (`surv[t] < 0.70`) stream through the Window ring
                        // (`bypass = true, count_lfu = false`) so rejected drafts never pollute Main LFU.
                        let surv_opt = self.active_verify_survival(nt_eff, pool);
                        let mut w0_all_ready = n_waves > 0;
                        let mut w0_misses = 0usize;
                        if n_waves > 0 {
                            let s0 = if pre_fetched && n_waves == 1 {
                                sh.fetched_stamp
                            } else {
                                sh.stamp += 1;
                                sh.stamp
                            };
                            if (2..=MAX_DECODE_TOKENS).contains(&nt)
                                && pool.n < EXPERTS
                                && n_waves == 1
                            {
                                pool.protect_verify(s0, sh.b_experts.iter().map(|&e| e as usize));
                            }
                            sh.b_wave_stamp[0] = s0;
                            let (w0_start, w0_end) = sh.b_wave_bounds[0];
                            sh.b_wave_entries[0].clear();
                            sh.b_io_reqs.clear();
                            for idx in w0_start..w0_end {
                                let e = sh.b_experts[idx] as usize;
                                let e_ephemeral = if let Some(surv) = surv_opt {
                                    let mut max_s = 0.0f32;
                                    for &(tok, _) in &sh.b_pairs[idx] {
                                        let tu = tok as usize;
                                        let s_t = if tu == 0 { 1.0 } else { surv[tu] };
                                        if s_t > max_s {
                                            max_s = s_t;
                                        }
                                    }
                                    spec_expert_is_ephemeral(pool.all_warm, pool.n, max_s)
                                } else {
                                    false
                                };
                                let ent = pool.lookup_into(
                                    e,
                                    s0,
                                    s0,
                                    ReqClass::Demand,
                                    bypass || e_ephemeral,
                                    count_lfu && !e_ephemeral,
                                    self.sidecar_fd,
                                    &g,
                                    &self.io,
                                    Some(&mut sh.b_io_reqs),
                                );
                                if !ent.ready() {
                                    w0_all_ready = false;
                                }
                                sh.b_wave_entries[0].push(ent);
                            }
                            w0_misses = sh.b_io_reqs.len();
                            if single_io_wave && w0_misses > 1 {
                                sh.b_io_reqs.sort_unstable_by_key(|r| r.off);
                            }
                            self.io.push_batch(&mut sh.b_io_reqs);
                        }
                        sh.b_w0_all_ready = w0_all_ready;
                        // Note: `pool.refresh_all_warm()` is deferred until AFTER
                        // `self.barrier.wait(nth)` below so late-arriving workers cannot observe
                        // `all_warm == true` and diverge into the single-barrier verify fast path.
                        #[cfg(feature = "npu-prefill")]
                        let npu_moe_e = {
                            sh.moe_x_failed.store(false, Relaxed);
                            sh.npu_moe_staging = None;
                            sh.moe_gather_rows = false;
                            sh.moe_waves.clear();
                            if verify_hot.is_some_and(|n| n > 0)
                                || (can_hmx
                                    && nd > 0
                                    && (grouped || single_io_wave || hmx_prefix > 0))
                            {
                                self.plan_hmx_group(sh, &g, l, nt, nth, 0, verify_hot)
                            } else {
                                0
                            }
                        };
                        #[cfg(not(feature = "npu-prefill"))]
                        let npu_moe_e = 0;
                        // For all-resident wave 0 during prefill (nt > 16), split only extreme hot experts
                        // (np > 96) into balanced multiple-of-8 token chunks so no single core stalls at
                        // the wave barrier without doubling weight bandwidth on medium experts.
                        sh.b_work.clear();
                        if w0_all_ready && nt > MAX_DECODE_TOKENS && n_waves > 0 {
                            let (w0_start, w0_end) = sh.b_wave_bounds[0];
                            for local in npu_moe_e..(w0_end - w0_start) {
                                let np = sh.cpu_pairs(w0_start + local).len();
                                if np > 96 && sh.lm_cuts.is_empty() {
                                    let k = np.div_ceil(48);
                                    let step = ((np.div_ceil(k) + 7) & !7).max(24);
                                    let mut p0 = 0usize;
                                    while p0 < np {
                                        let p1 = (p0 + step).min(np);
                                        sh.b_work.push((local as u16, p0 as u16, p1 as u16));
                                        p0 = p1;
                                    }
                                } else if np > 0 {
                                    sh.b_work.push((local as u16, 0, np as u16));
                                }
                            }
                            sh.b_work.sort_unstable_by(|a, b| {
                                (b.2 - b.1)
                                    .cmp(&(a.2 - a.1))
                                    .then_with(|| a.0.cmp(&b.0))
                                    .then_with(|| a.1.cmp(&b.1))
                            });
                        }
                        if n_waves > 1 {
                            sh.stamp += 1;
                            let s1 = sh.stamp;
                            let keep = sh.b_wave_stamp[0];
                            sh.b_wave_stamp[1] = s1;
                            let (w1_start, w1_end) = sh.b_wave_bounds[1];
                            sh.b_wave_entries[1].clear();
                            sh.b_io_reqs.clear();
                            for idx in w1_start..w1_end {
                                let e = sh.b_experts[idx] as usize;
                                let e_ephemeral = if let Some(surv) = surv_opt {
                                    let mut max_s = 0.0f32;
                                    for &(tok, _) in &sh.b_pairs[idx] {
                                        let tu = tok as usize;
                                        let s_t = if tu == 0 { 1.0 } else { surv[tu] };
                                        if s_t > max_s {
                                            max_s = s_t;
                                        }
                                    }
                                    spec_expert_is_ephemeral(pool.all_warm, pool.n, max_s)
                                } else {
                                    false
                                };
                                let ent = pool.lookup_into(
                                    e,
                                    s1,
                                    keep,
                                    ReqClass::Prefetch,
                                    bypass || e_ephemeral,
                                    false,
                                    self.sidecar_fd,
                                    &g,
                                    &self.io,
                                    Some(&mut sh.b_io_reqs),
                                );
                                sh.b_wave_entries[1].push(ent);
                            }
                            self.io.push_batch(&mut sh.b_io_reqs);
                        }
                        // Overlap the next layer's cold reads with this layer's compute.
                        if nt >= 64 && l + 1 < pools.len() && l + 1 < self.geom.len() {
                            let next_g = self.geom[l + 1];
                            let next_pool = &mut pools[l + 1];
                            if !next_pool.all_warm {
                                let pf_lim = if nt > 2048 {
                                    EXPERTS
                                } else if w0_all_ready {
                                    128
                                } else {
                                    64
                                };
                                sh.b_io_reqs.clear();
                                next_pool.prefetch_cold_cpu_slots(
                                    self.sidecar_fd,
                                    &next_g,
                                    pf_lim,
                                    &mut sh.b_io_reqs,
                                );
                                self.io.push_batch(&mut sh.b_io_reqs);
                            }
                        } else if !pre_fetched
                            && nt <= MAX_DECODE_TOKENS
                            && n_waves == 1
                            && l + 1 < pools.len()
                            && l + 1 < self.geom.len()
                            && !pools[l + 1].all_warm
                        {
                            // Strictly-lossless Layer l+1 speculative prefetch for partial-residency
                            // verify batches (`nt in 2..=MAX_DECODE_TOKENS`).
                            let mut anchor = [0u16; TOP_K];
                            let mut n_anchor = 0usize;
                            let row0 = c.ids;
                            for s in 0..TOP_K {
                                let e_raw = *row0.add(s);
                                if e_raw >= 0 && (e_raw as usize) < EXPERTS {
                                    let eu = e_raw as u16;
                                    if !anchor[..n_anchor].contains(&eu) {
                                        anchor[n_anchor] = eu;
                                        n_anchor += 1;
                                    }
                                }
                            }
                            let cur_main_n = pools[l].main_n;
                            let mut routed = [0u16; MAX_DECODE_TOKENS * TOP_K];
                            let mut n_routed = 0usize;
                            let mut cold = [0u16; TOP_K];
                            let mut n_cold = 0usize;
                            for &e in &sh.b_experts {
                                if (e as usize) < EXPERTS && n_routed < routed.len() {
                                    let eu = e as u16;
                                    routed[n_routed] = eu;
                                    n_routed += 1;
                                    let s_map = pools[l].map[eu as usize];
                                    if (s_map < 0 || (s_map as usize) >= cur_main_n)
                                        && n_cold < TOP_K
                                        && !cold[..n_cold].contains(&eu)
                                    {
                                        cold[n_cold] = eu;
                                        n_cold += 1;
                                    }
                                }
                            }
                            let next_g = self.geom[l + 1];
                            sh.b_io_reqs.clear();
                            sh.spec_prefetch.observe_and_prefetch(
                                l,
                                nt_eff,
                                w0_misses,
                                &anchor[..n_anchor],
                                &routed[..n_routed],
                                &cold[..n_cold],
                                Some(&mut pools[l + 1]),
                                self.sidecar_fd,
                                Some(&next_g),
                                &mut sh.b_io_reqs,
                            );
                            self.io.push_batch(&mut sh.b_io_reqs);
                        }
                        // An empty LPT list can mean HMX owns every expert. Never
                        // let a ready worker recompute those slots on the CPU.
                        sh.b_next_idx
                            .store(if sh.b_work.is_empty() { npu_moe_e } else { 0 }, Relaxed);
                        sh.b_next_dn.store(0, Relaxed);
                        if !w0_all_ready {
                            let w0_len = sh.b_wave_entries[0].len();
                            for (idx, f) in sh.b_claimed[..w0_len].iter().enumerate() {
                                f.store(u8::from(idx < npu_moe_e), Relaxed);
                            }
                        }
                        // Finish Thread 0's share of small-batch quantization when `nth <= nt`
                        // (when `nth > nt`, worker threads `1..=nt` already quantized all rows).
                        if nt <= MAX_DECODE_TOKENS && nth <= nt {
                            let dec_xq_base = (*self.dec_verify_xq.get()).as_mut_ptr() as *mut u8;
                            let mut t = 0usize;
                            while t < nt_eff {
                                let x = (c.src as *const u8).add(t * c.src_nb2) as *const f32;
                                kernels_sys::quantize_row_raw(
                                    g.gate_w.act().unwrap(),
                                    x,
                                    dec_xq_base.add(t * xq_rb),
                                    N_EMBD,
                                );
                                t += nth;
                            }
                        }
                    }
                    self.barrier.wait(nth);
                    if ith == 0 {
                        (&mut *self.pools.get())[l].refresh_all_warm();
                    }
                    if ith == 0 && !is_launch_only && (2..=MAX_DECODE_TOKENS).contains(&nt) {
                        self.publish_verify_lanes(l, (*self.sh.get()).b_prep_nt, nt);
                    }

                    if c.kind == FG_EXP_BATCH {
                        self.run_substitutes(c);
                        // The planning barrier publishes a single READY snapshot and
                        // quantized inputs to all workers. Never re-poll asynchronous
                        // entries here. No further lookup can evict this single wave
                        // until the graph joins the batch callback.
                        if (2..=MAX_DECODE_TOKENS).contains(&nt)
                            && (*self.sh.get()).b_n_waves == 1
                            && (*self.sh.get()).b_w0_all_ready
                            && !(*self.sh.get()).b_skip_active
                        {
                            fused_verify(true);
                            return;
                        }
                    }
                    // Parallel activation quantization of input tokens for larger batches (nt > MAX_DECODE_TOKENS).
                    // - In `PREP_STEAL`: quantize `b_xq` (and pack `[nt, N_EMBD]` row-major fp16 into `st.x`
                    //   ONCE per microbatch when `moe_gather_rows`) then cooperatively steal CPU tail experts
                    //   while `qkv_gate`/`wq` runs on DSP (polling `is_async_done()` between slices).
                    // - In `LAUNCH` (legacy non-inverted) or `BATCH`: pack `[nt, N_EMBD]` into `st.x` if
                    //   `moe_gather_rows`, launch HMX wave 0 -> quantize `b_xq` (overlapped with wave 0!) ->
                    //   barrier -> launch HMX wave 1.
                    let xq_base = (*self.sh.get()).b_xq.as_mut_ptr();
                    if nt > MAX_DECODE_TOKENS {
                        let t0 = nt * ith / nth;
                        let t1 = nt * (ith + 1) / nth;

                        #[cfg(feature = "npu-prefill")]
                        let gather_st_x: Option<*mut u16> = {
                            let sh = &*self.sh.get();
                            if sh.moe_gather_rows {
                                sh.npu_moe_staging.map(|st| st.x.ptr.cast::<u16>())
                            } else {
                                None
                            }
                        };

                        let skip_active = (*self.sh.get()).b_skip_active;
                        let skip_zero_here = (*self.sh.get()).b_skip_zeroed;
                        let skip_mask = &(*self.sh.get()).b_skip_mask;

                        #[cfg(feature = "npu-prefill")]
                        if !is_prep_steal {
                            if let Some(st_x) = gather_st_x {
                                // Pack `[nt, N_EMBD]` row-major fp16 once across all threads before
                                // wave 0 submits (`launch_moe_wave` provides the join barrier).
                                let mut wrote_x = false;
                                for t in t0..t1 {
                                    if skip_active && skip_mask[t] != 0 {
                                        continue;
                                    }
                                    let x = (c.src as *const u8).add(t * c.src_nb2) as *const f32;
                                    let dst_row = st_x.add(t * N_EMBD);
                                    if !Self::pack_moe_x_rowmajor_row(x, N_EMBD, dst_row) {
                                        (*self.sh.get()).moe_x_failed.store(true, Release);
                                    } else {
                                        Self::clean_moe_bank_nodsb(dst_row.cast(), N_EMBD * 2);
                                        wrote_x = true;
                                    }
                                }
                                if wrote_x {
                                    Self::dcache_dsb();
                                }
                            }
                            if !(*self.sh.get()).moe_waves.is_empty() {
                                self.launch_moe_wave(c, &g, 0, 0);
                            }
                        }

                        #[cfg(feature = "npu-prefill")]
                        let mut wrote_steal_x = false;
                        for t in t0..t1 {
                            if skip_active && skip_mask[t] != 0 {
                                if skip_zero_here {
                                    for s in 0..TOP_K {
                                        let dst_ptr = (c.dst as *mut u8)
                                            .add(t * c.dst_nb2 + s * c.dst_nb1)
                                            as *mut f32;
                                        std::ptr::write_bytes(dst_ptr, 0, N_EMBD);
                                    }
                                }
                                continue;
                            }
                            let x = (c.src as *const u8).add(t * c.src_nb2) as *const f32;
                            kernels_sys::quantize_row_raw(
                                g.gate_w.act().unwrap(),
                                x,
                                xq_base.add(t * xq_rb),
                                N_EMBD,
                            );
                            #[cfg(feature = "npu-prefill")]
                            if is_prep_steal {
                                if let Some(st_x) = gather_st_x {
                                    let dst_row = st_x.add(t * N_EMBD);
                                    if !Self::pack_moe_x_rowmajor_row(x, N_EMBD, dst_row) {
                                        (*self.sh.get()).moe_x_failed.store(true, Release);
                                    } else {
                                        Self::clean_moe_bank_nodsb(dst_row.cast(), N_EMBD * 2);
                                        wrote_steal_x = true;
                                    }
                                }
                            }
                        }
                        #[cfg(feature = "npu-prefill")]
                        if wrote_steal_x {
                            Self::dcache_dsb();
                        }
                        self.barrier.wait(nth);

                        if is_prep_steal {
                            #[cfg(feature = "npu-prefill")]
                            if let Some(npu_ptr) = self.npu {
                                let npu = &*npu_ptr;
                                let ts = &mut *self.scratch[ith % self.scratch.len()].get();
                                self.steal_cpu_w0_while(c, &g, xq_base, xq_rb, aq_rb, ts, || {
                                    npu.is_async_done()
                                });
                            }
                            return;
                        }

                        #[cfg(feature = "npu-prefill")]
                        if (*self.sh.get()).moe_waves.len() > 1 {
                            self.launch_moe_wave(c, &g, 0, 1);
                        }
                    } else if is_prep_steal {
                        return;
                    }
                    #[cfg(feature = "npu-prefill")]
                    if is_verify_launch && nt <= MAX_DECODE_TOKENS {
                        // Narrow waves use tiled activations, so there is no
                        // row-major gather buffer to fill before submission.
                        let count = (*self.sh.get()).moe_waves.len();
                        debug_assert!(count <= 1);
                        if count == 1 {
                            self.launch_moe_wave(c, &g, 0, 0);
                        }
                    }
                    if is_launch_only {
                        self.barrier.wait(nth);
                        if ith == 0 && !c.dst.is_null() {
                            *c.dst = 0.0;
                        }
                        return;
                    }
                } // !is_wait_only

                let xq_base = if nt <= MAX_DECODE_TOKENS {
                    (*self.dec_verify_xq.get()).as_ptr() as *const u8
                } else {
                    (*self.sh.get()).b_xq.as_ptr()
                };
                let n_waves = (*self.sh.get()).b_n_waves;
                let nd = (*self.sh.get()).b_experts.len();
                let ts = &mut *self.scratch[ith % self.scratch.len()].get();

                // Inverted schedules must drain multi-group work before the
                // attention projection takes the DSP. TAIL must not run it twice.
                #[cfg(feature = "npu-prefill")]
                let drain_groups = (*self.sh.get()).b_grouped
                    && n_waves > 1
                    && (*self.sh.get()).npu_moe_staging.is_some();
                #[cfg(not(feature = "npu-prefill"))]
                let drain_groups = false;
                if is_tail_only && drain_groups {
                    return;
                }

                // Schedule-inverted HMX_COLLECT: retire & pipeline all HMX MoE waves (stealing CPU
                // tail slices whenever waiting for a DSP wave) so DSP is 100% free before aout_op!
                if is_hmx_collect {
                    #[cfg(feature = "npu-prefill")]
                    {
                        let count = (*self.sh.get()).moe_waves.len();
                        let npu_opt = self.npu.map(|p| &*p);
                        let steal_until_ready = |wave_idx: usize, ts: &mut ThreadScratch| {
                            if let Some(npu) = npu_opt {
                                let sh = &*self.sh.get();
                                let w = &sh.moe_waves[wave_idx];
                                if !w.failed.load(Acquire) && npu.moe_results_ready() == 0 {
                                    self.steal_cpu_w0_while(
                                        c,
                                        &g,
                                        xq_base,
                                        xq_rb,
                                        aq_rb,
                                        ts,
                                        || npu.moe_results_ready() > 0,
                                    );
                                }
                            }
                        };
                        for idx in 2..count {
                            steal_until_ready(idx - 2, ts);
                            self.collect_moe_wave(c, &g, 0, idx - 2, ts);
                            self.launch_moe_wave(c, &g, 0, idx);
                        }
                        for idx in count.saturating_sub(2)..count {
                            steal_until_ready(idx, ts);
                            self.collect_moe_wave(c, &g, 0, idx, ts);
                        }
                    }
                    if !drain_groups {
                        return;
                    }
                }

                // Non-inverted WAIT or sync BATCH: pipeline waves 2..count across the two banks;
                // the final two RPCs overlap the CPU expert tail when n_waves == 1.
                #[cfg(feature = "npu-prefill")]
                if is_verify_wait {
                    let count = (*self.sh.get()).moe_waves.len();
                    if let Some(idx) = verify_moe_collect_index(count, n_waves, false) {
                        self.collect_moe_wave(c, &g, 0, idx, ts);
                    }
                } else if !is_tail_only && !is_hmx_collect {
                    let count = (*self.sh.get()).moe_waves.len();
                    for idx in 2..count {
                        if !(*self.sh.get()).lm_cuts.is_empty() {
                            let npu = &*self.npu.unwrap();
                            self.steal_cpu_w0_while(c, &g, xq_base, xq_rb, aq_rb, ts, || {
                                npu.moe_results_ready() > 0
                            });
                        }
                        self.collect_moe_wave(c, &g, 0, idx - 2, ts);
                        self.launch_moe_wave(c, &g, 0, idx);
                    }
                    // A later IO wave can evict wave zero's entries. Finish any
                    // recovery while those weights are still pinned.
                    if n_waves != 1 {
                        for idx in count.saturating_sub(2)..count {
                            self.collect_moe_wave(c, &g, 0, idx, ts);
                        }
                    }
                }

                // Fused L1-resident chunked path for small verify batches (nt in 2..=16, single wave):
                // splits each unique expert into 2 Q8_K-block-aligned halves (256 rows each), computing
                // gate + up -> SwiGLU -> Q8_K quantize completely in L1 stack buffers without writing
                // intermediate f32 gate/up matrices to DRAM, cutting 4 barriers/layer down to 2.
                #[cfg(feature = "npu-prefill")]
                let has_hmx_wave = !(*self.sh.get()).moe_waves.is_empty();
                #[cfg(not(feature = "npu-prefill"))]
                let has_hmx_wave = false;
                if !is_tail_only
                    && !is_verify_wait
                    && nt <= MAX_DECODE_TOKENS
                    && n_waves == 1
                    && nd > 0
                    && !has_hmx_wave
                {
                    let entries = &(&(*self.sh.get()).b_wave_entries)[0];
                    let t1_aq = (*self.sh.get()).t1_aq.as_mut_ptr();

                    // Step 1: 2 chunks of 256 rows (= 1 Q8_K block) per unique expert:
                    // fused gate + up + SwiGLU + Q8_K quantize, resident-first work-stealing.
                    const GU_CHUNK: usize = 256;
                    const GU_PER_EXP: usize = FF_EXP / GU_CHUNK; // 2
                    let half_bytes = g.down_w.act().unwrap().bytes(GU_CHUNK);
                    debug_assert_eq!(aq_rb, GU_PER_EXP * half_bytes);
                    let gu_total = nd * GU_PER_EXP;
                    let mut deferred = [0u16; EXPERTS * GU_PER_EXP];
                    let mut n_def = 0usize;
                    let mut g_buf = std::mem::MaybeUninit::<[[f32; GU_CHUNK]; 8]>::uninit();
                    let mut u_buf = std::mem::MaybeUninit::<[[f32; GU_CHUNK]; 8]>::uninit();
                    let mut act_buf = std::mem::MaybeUninit::<[f32; GU_CHUNK]>::uninit();
                    let g_base = g_buf.as_mut_ptr() as *mut f32;
                    let u_base = u_buf.as_mut_ptr() as *mut f32;
                    let act_ptr = act_buf.as_mut_ptr() as *mut f32;
                    let run_gu_chunk = |ent: Entry, half_idx: usize, pairs: &[(u32, u32)]| {
                        let r0 = half_idx * GU_CHUNK;
                        for grp in pairs.chunks(8) {
                            let np = grp.len();
                            let mut acts = [std::ptr::null::<u8>(); 8];
                            let mut g_outs = [std::ptr::null_mut::<f32>(); 8];
                            let mut u_outs = [std::ptr::null_mut::<f32>(); 8];
                            for (i, &(tok, _slot)) in grp.iter().enumerate() {
                                acts[i] = xq_base.add(tok as usize * xq_rb);
                                g_outs[i] = g_base.add(i * GU_CHUNK);
                                u_outs[i] = u_base.add(i * GU_CHUNK);
                            }
                            if let (ExpertLayout::Repack8x8(ty), Some(kernels_sys::ActType::Q8K)) =
                                (g.gate_layout, g.down_w.act())
                            {
                                let mut dst = [std::ptr::null_mut(); 8];
                                for (i, &(tok, slot)) in grp.iter().enumerate() {
                                    let idx = tok as usize * TOP_K + slot as usize;
                                    dst[i] = t1_aq.add(idx * aq_rb + half_idx * half_bytes);
                                }
                                // SAFETY: each stolen half owns disjoint output blocks.
                                // Each panel begins on a 256-row boundary.
                                let gate = ent.ptr.add(half_idx * (g.gate_bytes / 2));
                                if kernels_sys::wave10::expert::<256>(
                                    ty,
                                    gate,
                                    gate.add(g.gate_bytes),
                                    &acts[..np],
                                    &g_outs[..np],
                                    &u_outs[..np],
                                    &dst[..np],
                                ) {
                                    continue;
                                }
                            }
                            Self::matvec_chunk_lanes(
                                g.gate_w,
                                g.gate_layout,
                                N_EMBD,
                                ent.ptr,
                                r0,
                                GU_CHUNK,
                                &acts[..np],
                                &g_outs[..np],
                            );
                            Self::matvec_chunk_lanes(
                                g.gate_w,
                                g.gate_layout,
                                N_EMBD,
                                ent.ptr.add(g.gate_bytes),
                                r0,
                                GU_CHUNK,
                                &acts[..np],
                                &u_outs[..np],
                            );
                            for (i, &(tok, slot)) in grp.iter().enumerate() {
                                let p_idx = tok as usize * TOP_K + slot as usize;
                                fg_vec_swiglu(GU_CHUNK as c_int, act_ptr, g_outs[i], u_outs[i]);
                                kernels_sys::quantize_row_raw(
                                    g.down_w.act().unwrap(),
                                    act_ptr,
                                    t1_aq.add(p_idx * aq_rb + half_idx * half_bytes),
                                    GU_CHUNK,
                                );
                            }
                        }
                    };
                    loop {
                        let u = (*self.sh.get()).b_next_idx.fetch_add(1, Relaxed);
                        if u >= gu_total {
                            break;
                        }
                        let e_idx = u / GU_PER_EXP;
                        let ent = entries[e_idx];
                        if ent.ready() {
                            let pairs = &(&(*self.sh.get()).b_pairs)[e_idx];
                            run_gu_chunk(ent, u % GU_PER_EXP, pairs);
                        } else {
                            deferred[n_def] = u as u16;
                            n_def += 1;
                        }
                    }
                    for &du in &deferred[..n_def] {
                        let u = du as usize;
                        let e_idx = u / GU_PER_EXP;
                        let ent = entries[e_idx];
                        self.wait_ready(ent, c);
                        let pairs = &(&(*self.sh.get()).b_pairs)[e_idx];
                        run_gu_chunk(ent, u % GU_PER_EXP, pairs);
                    }
                    self.barrier.wait(nth);

                    // Step 2: 4 chunks of 512 rows per unique expert for down (dynamic work-stealing)
                    const DN_CHUNK: usize = 512;
                    const DN_PER_EXP: usize = N_EMBD / DN_CHUNK; // 4
                    let dn_total = nd * DN_PER_EXP;
                    loop {
                        let u = (*self.sh.get()).b_next_dn.fetch_add(1, Relaxed);
                        if u >= dn_total {
                            break;
                        }
                        let e_idx = u / DN_PER_EXP;
                        let r0 = (u % DN_PER_EXP) * DN_CHUNK;
                        let ent = entries[e_idx];
                        let pairs = &(&(*self.sh.get()).b_pairs)[e_idx];
                        for grp in pairs.chunks(8) {
                            let np = grp.len();
                            let mut acts = [std::ptr::null::<u8>(); 8];
                            let mut outs = [std::ptr::null_mut::<f32>(); 8];
                            for (i, &(tok, slot)) in grp.iter().enumerate() {
                                let p_idx = tok as usize * TOP_K + slot as usize;
                                acts[i] = t1_aq.add(p_idx * aq_rb);
                                outs[i] = ((c.dst as *mut u8)
                                    .add(tok as usize * c.dst_nb2 + slot as usize * c.dst_nb1)
                                    as *mut f32)
                                    .add(r0);
                            }
                            Self::matvec_chunk_lanes(
                                g.down_w,
                                g.down_layout,
                                FF_EXP,
                                ent.ptr.add(2 * g.gate_bytes),
                                r0,
                                DN_CHUNK,
                                &acts[..np],
                                &outs[..np],
                            );
                        }
                    }
                    return;
                }

                let w0_all_ready = (*self.sh.get()).b_w0_all_ready;

                for w in 0..n_waves {
                    // Entries for this group stay pinned through collect, including
                    // failure recovery. Later groups use the same two staging banks.
                    #[cfg(feature = "npu-prefill")]
                    if w > 0 && drain_groups {
                        let count = (*self.sh.get()).moe_waves.len();
                        for i in 0..count {
                            if i >= 2 {
                                self.collect_moe_wave(c, &g, w, i - 2, ts);
                            }
                            self.launch_moe_wave(c, &g, w, i);
                        }
                        for i in count.saturating_sub(2)..count {
                            self.collect_moe_wave(c, &g, w, i, ts);
                        }
                    }
                    let (w_start, w_end) = (&(*self.sh.get()).b_wave_bounds)[w];
                    let w_len = w_end - w_start;
                    let entries = &(&(*self.sh.get()).b_wave_entries)[w % 2];
                    let lock_free_lpt = w == 0 && w0_all_ready;

                    // Lock-free LPT dynamic work-stealing when every expert in wave 0 is already
                    // READY (100% resident); falls back to ready-first CAS bitmap when streaming
                    // out-of-order NVMe completions.
                    let claimed = &(&(*self.sh.get()).b_claimed)[..w_len];
                    let work_slices = &(*self.sh.get()).b_work;
                    let use_work_slices = lock_free_lpt && !work_slices.is_empty();
                    let mut scan_hint = 0usize;
                    loop {
                        let (local, p_start, p_end) = if use_work_slices {
                            let idx = (*self.sh.get()).b_next_idx.fetch_add(1, Relaxed);
                            if idx >= work_slices.len() {
                                break;
                            }
                            let (loc, p0, p1) = work_slices[idx];
                            (loc as usize, p0 as usize, p1 as usize)
                        } else if lock_free_lpt {
                            let idx = (*self.sh.get()).b_next_idx.fetch_add(1, Relaxed);
                            if idx >= w_len {
                                break;
                            }
                            (idx, 0, usize::MAX)
                        } else {
                            let mut picked = None;
                            // Pass 1: claim any unclaimed READY expert first
                            for off in 0..w_len {
                                let idx = (scan_hint + off) % w_len;
                                if claimed[idx].load(Relaxed) == 0
                                    && entries[idx].ready()
                                    && claimed[idx].compare_exchange(0, 1, AcqRel, Relaxed).is_ok()
                                {
                                    scan_hint = (idx + 1) % w_len;
                                    picked = Some(idx);
                                    break;
                                }
                            }
                            // Pass 2: if none are READY yet, claim the first unclaimed pending expert
                            if picked.is_none() {
                                for off in 0..w_len {
                                    let idx = (scan_hint + off) % w_len;
                                    if claimed[idx].load(Relaxed) == 0
                                        && claimed[idx]
                                            .compare_exchange(0, 1, AcqRel, Relaxed)
                                            .is_ok()
                                    {
                                        scan_hint = (idx + 1) % w_len;
                                        picked = Some(idx);
                                        break;
                                    }
                                }
                            }
                            let Some(idx) = picked else {
                                break;
                            };
                            (idx, 0, usize::MAX)
                        };
                        let e_idx = w_start + local;
                        let ent = entries[local];
                        if !lock_free_lpt {
                            self.wait_ready(ent, c);
                        }

                        let all_pairs = (&*self.sh.get()).cpu_pairs(e_idx);
                        let pairs = if p_end == usize::MAX {
                            all_pairs
                        } else {
                            &all_pairs[p_start..p_end]
                        };
                        for slice in (&*self.sh.get()).cpu_slices(pairs) {
                            Self::run_cpu_moe_slice(c, &g, ent, slice, xq_base, xq_rb, aq_rb, ts);
                        }
                    }

                    // All threads done with wave `w`
                    self.barrier.wait(nth);

                    if w + 1 < n_waves {
                        if ith == 0 {
                            let sh = &mut *self.sh.get();
                            let pools = &mut *self.pools.get();
                            let pool = &mut pools[l];
                            // Promote any still-pending reads of wave `w + 1` to Demand
                            for ent in &sh.b_wave_entries[(w + 1) % 2] {
                                if !ent.ready() {
                                    self.io.promote(ent.state);
                                }
                            }
                            // Prefetch wave `w + 2` while protecting wave `w + 1`
                            if w + 2 < n_waves {
                                sh.stamp += 1;
                                let s_next = sh.stamp;
                                let keep = sh.b_wave_stamp[(w + 1) % 2];
                                let bypass = sh.b_bypass;
                                sh.b_wave_stamp[(w + 2) % 2] = s_next;
                                let (start, end) = sh.b_wave_bounds[w + 2];
                                let slot_vec = &mut sh.b_wave_entries[(w + 2) % 2];
                                slot_vec.clear();
                                for idx in start..end {
                                    let e = sh.b_experts[idx] as usize;
                                    let ent = pool.lookup(
                                        e,
                                        s_next,
                                        keep,
                                        ReqClass::Prefetch,
                                        bypass,
                                        false,
                                        self.sidecar_fd,
                                        &g,
                                        &self.io,
                                    );
                                    slot_vec.push(ent);
                                }
                            }
                            sh.b_next_idx.store(0, Relaxed);
                            let next_len = sh.b_wave_entries[(w + 1) % 2].len();
                            #[cfg(feature = "npu-prefill")]
                            let assigned = if drain_groups {
                                self.plan_hmx_group(sh, &g, l, nt, nth, w + 1, None)
                            } else {
                                0
                            };
                            #[cfg(not(feature = "npu-prefill"))]
                            let assigned = 0;
                            for (i, f) in sh.b_claimed[..next_len].iter().enumerate() {
                                f.store(u8::from(i < assigned), Relaxed);
                            }
                        }
                        self.barrier.wait(nth);
                    }
                }

                #[cfg(feature = "npu-prefill")]
                if is_verify_wait {
                    let count = (*self.sh.get()).moe_waves.len();
                    if let Some(idx) = verify_moe_collect_index(count, n_waves, true) {
                        self.collect_moe_wave(c, &g, 0, idx, ts);
                    }
                } else if !is_tail_only && n_waves == 1 {
                    let count = (*self.sh.get()).moe_waves.len();
                    for idx in count.saturating_sub(2)..count {
                        self.collect_moe_wave(c, &g, 0, idx, ts);
                    }
                }
                // Non-inverted async `FG_EXP_BATCH_WAIT`: zero skipped token slots in `c.dst`
                // (in `LAUNCH`, `c.dst` was only a 1-float ordering token so zeroing was deferred).
                if !is_tail_only {
                    let sh = &*self.sh.get();
                    let dst_is_exp = !c.dst.is_null()
                        && c.dst_nb1 >= N_EMBD * std::mem::size_of::<f32>()
                        && c.dst_nb2 >= TOP_K * N_EMBD * std::mem::size_of::<f32>();
                    if sh.b_skip_active && !sh.b_skip_zeroed && dst_is_exp {
                        let t0 = nt * ith / nth;
                        let t1 = nt * (ith + 1) / nth;
                        for t in t0..t1 {
                            if t < sh.b_skip_mask.len() && sh.b_skip_mask[t] != 0 {
                                for s in 0..TOP_K {
                                    let dst_ptr = (c.dst as *mut u8)
                                        .add(t * c.dst_nb2 + s * c.dst_nb1)
                                        as *mut f32;
                                    std::ptr::write_bytes(dst_ptr, 0, N_EMBD);
                                }
                            }
                        }
                    }
                }
            }
            other => panic!("qwen4_experts: unknown FgExpertCall kind {other}"),
        }
    }
}

/// Per-session cold-expert tag cache for `MoeStaging.w` (`w.slot`, `w.ptr`, `w.len`).
/// Tracks which `(layer, expert_id, bytes)` currently resides at each `stride`-aligned slot in
/// `st.w` so consecutive waves / DualPipe microbatches (`uA` -> `uB` on the same layer) reuse
/// already-staged cold experts in `rpcmem` with zero redundant `memcpy`.
#[cfg(feature = "npu-prefill")]
#[derive(Default, Clone)]
struct MoeWBankCache {
    key: (u32, u32, usize, usize, usize, usize, bool),
    tags: Vec<Option<(u16, u16, u32)>>,
    slots_per_bank: usize,
    w_half: usize,
    stride: usize,
    banks: usize,
}

#[cfg(feature = "npu-prefill")]
impl MoeWBankCache {
    #[cfg(test)]
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    fn prepare(&mut self, st: crate::npu_prefill::MoeStaging, stride: usize, banks: usize) {
        self.prepare_with_kind(st, stride, banks, false);
    }

    #[expect(clippy::manual_checked_ops)]
    fn prepare_with_kind(
        &mut self,
        st: crate::npu_prefill::MoeStaging,
        stride: usize,
        banks: usize,
        is_w4a8: bool,
    ) {
        let key = (
            st.w.session,
            st.w.slot,
            st.w.ptr as usize,
            st.w.len,
            stride,
            banks,
            is_w4a8,
        );
        if self.key != key {
            self.key = key;
            self.banks = banks;
            self.stride = stride;
            self.w_half = st.w.len / banks / 128 * 128;
            self.slots_per_bank = if stride > 0 { self.w_half / stride } else { 0 };
            self.tags.clear();
            self.tags.resize(self.banks * self.slots_per_bank, None);
        }
    }

    fn invalidate(&mut self) {
        self.tags.fill(None);
    }

    #[inline]
    fn commit_tags(&mut self, staged: &[(usize, (u16, u16, u32))]) {
        for &(slot_idx, tag) in staged {
            if let Some(cell) = self.tags.get_mut(slot_idx) {
                *cell = Some(tag);
            }
        }
    }
}

#[cfg(feature = "npu-prefill")]
#[inline]
fn can_use_moe_gather_rows(
    gather_supported: bool,
    nt: usize,
    x_len: usize,
    vtcm_bytes: u32,
    gk: u32,
    dk: u32,
) -> bool {
    gather_supported
        && nt > 0
        && nt < oxn::MOE_GATHER_PAD as usize
        && nt.checked_mul(N_EMBD * 2).is_some_and(|need| need <= x_len)
        && vtcm_bytes >= (4 << 20)
        && oxn::moe_ffn_vtcm_min(N_EMBD as u32, FF_EXP as u32, gk, dk, oxn::MOE_F_GATHER_ROWS)
            <= vtcm_bytes as u64
}

impl Shared {
    // The CPU kernel selects its panel and remainder arithmetic from the
    // number of rows. Preserve the original per-strip GEMM shapes.
    fn cpu_slices<'a>(&'a self, pairs: &'a [(u32, u32)]) -> impl Iterator<Item = &'a [(u32, u32)]> {
        pairs.chunk_by(|a, b| {
            self.lm_cuts
                .iter()
                .all(|&end| a.0 as usize >= end || (b.0 as usize) < end)
        })
    }

    fn cpu_pairs(&self, idx: usize) -> &[(u32, u32)] {
        if self.lm_cuts.is_empty() {
            &self.b_pairs[idx]
        } else {
            &self.lm_cpu[self.b_experts[idx] as usize]
        }
    }
}

// HMX rounds input to FP16 and the CPU quantizes to Q8_K. Preserve the
// original cutoff for each strip, then concatenate only like-routed rows.
// Token IDs are already in ascending order within each expert.
#[cfg(feature = "npu-prefill")]
fn split_layer_routes(
    buckets: &mut [Vec<(u32, u32)>],
    cpu: &mut Vec<Vec<(u32, u32)>>,
    cuts: &mut Vec<usize>,
    nt: usize,
    min_tokens: usize,
    pct: usize,
) {
    cpu.resize_with(EXPERTS, Vec::new);
    for bucket in cpu.iter_mut() {
        bucket.clear();
    }
    let mut first = [0usize; EXPERTS];
    let mut keep = vec![true; nt * TOP_K];
    let mut end = 0;
    let mut ranked = Vec::with_capacity(EXPERTS);
    while end < nt {
        let window = (nt - end).min(2048);
        let half = (window / 2) & !31;
        let a = if window >= 128 && half >= min_tokens {
            half
        } else {
            window
        };
        for n in [a, window - a] {
            if n == 0 {
                continue;
            }
            end += n;
            cuts.push(end);
            ranked.clear();
            for (e, pairs) in buckets.iter().enumerate() {
                let count = pairs[first[e]..].partition_point(|&(t, _)| (t as usize) < end);
                if count != 0 {
                    ranked.push((std::cmp::Reverse(count), e));
                }
            }
            ranked.sort_unstable();
            let target = ranked.iter().map(|(k, _)| k.0).sum::<usize>() * pct / 100;
            let mut total = 0;
            let enough = n >= 64 && ranked.get(3).is_some_and(|(k, _)| k.0 >= 4);
            for (i, &(std::cmp::Reverse(count), e)) in ranked.iter().enumerate() {
                let rows = &buckets[e][first[e]..first[e] + count];
                if enough && count >= 4 && (i < 4 || total < target) {
                    total += count;
                } else {
                    cpu[e].extend_from_slice(rows);
                    for &(t, slot) in rows {
                        keep[t as usize * TOP_K + slot as usize] = false;
                    }
                }
                first[e] += count;
            }
        }
    }
    for bucket in buckets {
        bucket.retain(|&(t, slot)| keep[t as usize * TOP_K + slot as usize]);
    }
}

fn sort_by_pairs(ids: &mut [u32], buckets: &[Vec<(u32, u32)>]) {
    ids.sort_unstable_by_key(|&id| (std::cmp::Reverse(buckets[id as usize].len()), id));
}

// Mirror the full-residency plan before the I/O split. Geometry can only
// shorten this prefix. A small pool unable to hold it plus the next wave
// retains its bounded streaming policy.
#[cfg(feature = "npu-prefill")]
fn streaming_hmx_prefix(
    ids: &mut [u32],
    buckets: &[Vec<(u32, u32)>],
    pct: usize,
    capacity: usize,
) -> usize {
    sort_by_pairs(ids, buckets);
    let target = ids
        .iter()
        .map(|&id| buckets[id as usize].len())
        .sum::<usize>()
        * pct
        / 100;
    let mut count = 0;
    let mut pairs = 0;
    for &id in ids.iter() {
        let n = buckets[id as usize].len();
        if n < 4 || (count >= 4 && pairs >= target) {
            break;
        }
        count += 1;
        pairs += n;
    }
    if (4..=capacity).contains(&count) {
        count
    } else {
        0
    }
}

/// Include both scheduling modes in persisted NPU arithmetic identities.
/// A numeric override applies to both, whereas `stable` pins each separately.
#[cfg(feature = "npu-prefill")]
pub fn moe_split_identity(setting: Option<&str>, nth: usize) -> String {
    format!(
        "{}/{}",
        resolve_moe_pct(setting, true, nth),
        resolve_moe_pct(setting, false, nth)
    )
}

#[cfg(feature = "npu-prefill")]
#[inline]
fn resolve_moe_pct(env_val: Option<&str>, overlap: bool, _nth: usize) -> usize {
    // Keep HMX membership independent of CPU team width.
    let fixed = env_val.map(str::trim) != Some("wide");
    let default_pct = match (overlap, fixed) {
        (true, true) => 86,
        (true, false) => 80,
        (false, true) => 72,
        (false, false) => 60,
    };
    env_val
        .and_then(|s| s.trim().parse::<usize>().ok())
        .map(|p| p.clamp(1, 100))
        .unwrap_or(default_pct)
}

#[cfg(feature = "npu-prefill")]
#[inline]
const fn w4a8_mat_range(mat: usize) -> (usize, usize) {
    match mat {
        0 => (0, W4A8_GATE_BYTES),
        1 => (W4A8_GATE_BYTES, W4A8_GATE_BYTES),
        _ => (2 * W4A8_GATE_BYTES, W4A8_DOWN_BYTES),
    }
}

#[cfg(feature = "npu-prefill")]
#[derive(Clone, Copy)]
struct W4a8PackTask {
    local: usize,
    dst_addr: usize,
    /// `Some((hot_slot_idx, expert_id))` commits into `W4a8LayerHotCache` after barrier.
    hot_commit: Option<(usize, u16)>,
    /// `Some((bank_slot_idx, bank_ptr_addr, expert_id))` packs into `W4a8HostBank`, mirrors each
    /// L2-hot matrix into `dst_addr`, and commits into `W4a8HostBank` after barrier.
    bank_cache: Option<(usize, usize, u16)>,
}

#[cfg(feature = "npu-prefill")]
#[expect(clippy::type_complexity)]
struct MoeWave {
    /// Wave-0 `local` index for each expert packed into this wave (`locals.len() == y_offs.len()`).
    locals: Vec<usize>,
    /// One tile-aligned slice per local. Tile indices are relative to its start.
    pair_ranges: Vec<std::ops::Range<usize>>,
    args: oxn::MoeFfnArgs,
    descs: Vec<oxn::MoeDesc>,
    /// Legacy host-gathered `st.x` byte offsets (populated when `!gather_rows`).
    x_offs: Vec<usize>,
    /// Output `st.y` byte offsets (`y_offs.len() == locals.len()` in both gather and legacy modes).
    y_offs: Vec<usize>,
    /// True when this wave uses Wave 9 `OXN_MOE_F_GATHER_ROWS` (shared row-major fp16 X + `tok_idx`).
    gather_rows: bool,
    /// Packed `u16` token indices (`32 * total_row_tiles`, padded with `MOE_GATHER_PAD = 0xffffu16`),
    /// copied to `st.d + d_rel + ((descs.len() * 16 + 63) & !63)` when `gather_rows`.
    tok_idx: Vec<u16>,
    /// `(local, byte_off_in_st_w)` cold experts that must be copied into `st.w` for this wave.
    copies: Vec<(usize, usize)>,
    /// True when this wave dispatches Wave 12 `OXN_MOE_W_W4A8` (`w4a8_packs` / `w4a8_copies` replace `copies`).
    is_w4a8: bool,
    /// `(src_bank_ptr_addr, dst_ptr_addr, hot_commit)` zero-repack `W4a8HostBank` hits copied
    /// directly into `st.w` or `W4a8LayerHotCache` via parallel 4-chunk `memcpy`.
    w4a8_copies: Vec<(usize, usize, Option<(usize, u16)>)>,
    /// Experts packed into `OXN_MOE_W_W4A8` for this wave (on `W4a8HostBank` miss or bank disabled).
    w4a8_packs: Vec<W4a8PackTask>,
    /// `(global_slot_idx_in_cache, (layer, expert_id, bytes))` tags committed after `copies` finish.
    staged_tags: Vec<(usize, (u16, u16, u32))>,
    /// `(wave_expert_idx, row_tile_idx)` where `wave_expert_idx` indexes `locals` and `y_offs`.
    tiles: Vec<(usize, usize)>,
    next_copy: AtomicUsize,
    next_tile: AtomicUsize,
    failed: std::sync::atomic::AtomicBool,
}

#[cfg(feature = "npu-prefill")]
#[expect(clippy::needless_range_loop)]
fn finalize_gather_wave(w: &mut MoeWave, pairs: &[Vec<(u32, u32)>]) -> usize {
    let desc_sz = std::mem::size_of::<oxn::MoeDesc>();
    let idx_base = (w.descs.len() * desc_sz + 63) & !63;
    w.tok_idx.clear();
    w.tok_idx.reserve(w.tiles.len() * 32);
    let mut di = 0usize;
    for (&local, range) in w.locals.iter().zip(&w.pair_ranges) {
        let ep = &pairs[local][range.clone()];
        let np = ep.len();
        let rows = np.div_ceil(32);
        for rt in (0..rows).step_by(16) {
            let n = (rows - rt).min(16);
            let off = idx_base + w.tok_idx.len() * 2;
            debug_assert_eq!(off & 63, 0);
            w.descs[di].x_off = off as u32;
            let row_beg = rt * 32;
            let row_end = (rt + n) * 32;
            for m in row_beg..row_end {
                let tok = if m < np {
                    debug_assert!((ep[m].0 as usize) < oxn::MOE_GATHER_PAD as usize);
                    ep[m].0 as u16
                } else {
                    oxn::MOE_GATHER_PAD
                };
                w.tok_idx.push(tok);
            }
            di += 1;
        }
    }
    debug_assert_eq!(di, w.descs.len());
    idx_base + w.tok_idx.len() * 2
}

/// Deterministic 2-bank ping-pong HMX MoE planner over Wave 0 (ordered `(pair_count DESC, expert_id ASC)`).
///
/// Determinism guarantees:
/// 1. `d_half = st.d.len / banks / 128 * 128` (never halves descriptor capacity when `banks == 1`).
/// 2. HMX vs CPU membership (`0..hmx_limit`) is computed strictly from `(pairs, target_pairs,
///    staging geometry)` — NEVER branching on `w0_ready_prefix`, runtime-mutated
///    `is_npu_zero_copy()` state, or `MoeWBankCache` tags. Both zero-copy hot-tier slots and
///    layer-shared `MoeStaging.w` cache hits ONLY skip redundant weight `memcpy`s into `staging.w`.
#[cfg(all(test, feature = "npu-prefill"))]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
fn plan_moe_waves(
    pairs: &[Vec<(u32, u32)>],
    ready: &[Entry],
    st: crate::npu_prefill::MoeStaging,
    slab: bool,
    bytes: usize,
    gate_kind: u32,
    down_kind: u32,
    nth: usize,
    overlap: bool,
    multiwave: bool,
) -> Vec<MoeWave> {
    plan_moe_waves_cached(
        pairs,
        ready,
        st,
        slab,
        false,
        bytes,
        gate_kind,
        down_kind,
        nth,
        overlap,
        multiwave,
        None,
        0,
        &[],
    )
}

#[cfg(all(test, feature = "npu-prefill"))]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
fn plan_moe_waves_cached(
    pairs: &[Vec<(u32, u32)>],
    ready: &[Entry],
    st: crate::npu_prefill::MoeStaging,
    slab: bool,
    gather_rows: bool,
    bytes: usize,
    gate_kind: u32,
    down_kind: u32,
    nth: usize,
    overlap: bool,
    multiwave: bool,
    cache: Option<&MoeWBankCache>,
    layer: usize,
    experts: &[u32],
) -> Vec<MoeWave> {
    plan_moe_waves_impl(
        pairs,
        ready,
        st,
        slab,
        gather_rows,
        bytes,
        gate_kind,
        down_kind,
        nth,
        overlap,
        multiwave,
        cache,
        layer,
        experts,
        false,
        None,
        None,
    )
}

#[cfg(feature = "npu-prefill")]
#[allow(clippy::too_many_arguments)]
#[expect(clippy::manual_checked_ops)]
fn select_hmx_limit(
    pairs: &[Vec<(u32, u32)>],
    limit: usize,
    st: crate::npu_prefill::MoeStaging,
    gather_rows: bool,
    bytes: usize,
    nth: usize,
    overlap: bool,
    multiwave: bool,
) -> usize {
    let pct = resolve_moe_pct(
        std::env::var("OXE_NPU_MOE_PCT").ok().as_deref(),
        overlap,
        nth,
    );
    let target = pairs.iter().map(Vec::len).sum::<usize>() * pct / 100;
    let limit = limit.min(pairs.len());
    let limit = if multiwave { limit } else { limit.min(160) };
    let banks = if multiwave { 2 } else { 1 };
    let tile_bytes = N_EMBD * 32 * 2;
    let xy_half = st.x.len.min(st.y.len) / banks / tile_bytes * tile_bytes;
    let w_half = st.w.len / banks / 128 * 128;
    let d_half = st.d.len / banks / 128 * 128;
    let desc_sz = std::mem::size_of::<oxn::MoeDesc>();
    let max_descs = (d_half / desc_sz).min(256);
    let stride = bytes.div_ceil(128) * 128;
    let slots_per_bank = if stride > 0 { w_half / stride } else { 0 };
    if limit < 4 || bytes == 0 || xy_half < tile_bytes || slots_per_bank == 0 || max_descs == 0 {
        return 0;
    }
    let d_fits = |nd: usize, n_tiles: usize| -> bool {
        if !gather_rows {
            return nd <= max_descs;
        }
        let slack = if multiwave { 0 } else { 256 };
        nd <= max_descs && ((nd * desc_sz + 63) & !63) + n_tiles * 64 + slack <= d_half
    };
    let mut hmx_limit = 0usize;
    let mut sel_pairs = 0usize;
    if multiwave {
        while hmx_limit < limit && (sel_pairs < target || hmx_limit < 4) {
            let np = pairs[hmx_limit].len();
            let rows = np.div_ceil(32).min(128).min(xy_half / tile_bytes);
            let nd = rows.div_ceil(16);
            if np < 4 || rows * tile_bytes > xy_half || bytes > w_half || !d_fits(nd, rows) {
                break;
            }
            sel_pairs += np;
            hmx_limit += 1;
        }
    } else {
        let mut tiles_sum = 0usize;
        let mut descs_sum = 0usize;
        while hmx_limit < limit && (sel_pairs < target || hmx_limit < 4) {
            let np = pairs[hmx_limit].len();
            let rows = np.div_ceil(32);
            let nd = rows.div_ceil(16);
            if np < 4
                || (tiles_sum + rows) * tile_bytes > xy_half
                || hmx_limit * stride + bytes > w_half
                || !d_fits(descs_sum + nd, tiles_sum + rows)
            {
                break;
            }
            tiles_sum += rows;
            descs_sum += nd;
            sel_pairs += np;
            hmx_limit += 1;
        }
    }
    if hmx_limit < 4 {
        0
    } else {
        hmx_limit
    }
}

#[cfg(all(test, feature = "npu-prefill"))]
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
fn plan_moe_waves_impl(
    pairs: &[Vec<(u32, u32)>],
    ready: &[Entry],
    st: crate::npu_prefill::MoeStaging,
    slab: bool,
    gather_rows: bool,
    bytes: usize,
    gate_kind: u32,
    down_kind: u32,
    nth: usize,
    overlap: bool,
    multiwave: bool,
    cache: Option<&MoeWBankCache>,
    layer: usize,
    experts: &[u32],
    is_w4a8: bool,
    w4a8_hot: Option<&mut W4a8LayerHotCache>,
    w4a8_host_bank: Option<&mut W4a8HostBank>,
) -> Vec<MoeWave> {
    plan_moe_waves_with_limit(
        pairs,
        ready,
        st,
        slab,
        gather_rows,
        bytes,
        gate_kind,
        down_kind,
        nth,
        overlap,
        multiwave,
        cache,
        layer,
        experts,
        is_w4a8,
        w4a8_hot,
        w4a8_host_bank,
        None,
        false,
    )
}

#[cfg(feature = "npu-prefill")]
#[allow(clippy::too_many_arguments)]
#[expect(clippy::manual_checked_ops)]
fn plan_moe_waves_with_limit(
    pairs: &[Vec<(u32, u32)>],
    ready: &[Entry],
    st: crate::npu_prefill::MoeStaging,
    slab: bool,
    gather_rows: bool,
    bytes: usize,
    gate_kind: u32,
    down_kind: u32,
    nth: usize,
    overlap: bool,
    multiwave: bool,
    cache: Option<&MoeWBankCache>,
    layer: usize,
    experts: &[u32],
    is_w4a8: bool,
    mut w4a8_hot: Option<&mut W4a8LayerHotCache>,
    mut w4a8_host_bank: Option<&mut W4a8HostBank>,
    exact_limit: Option<usize>,
    verify_hot_only: bool,
) -> Vec<MoeWave> {
    let multiwave = multiwave && !verify_hot_only;
    if is_w4a8 {
        if let Some(bank) = w4a8_host_bank.as_deref_mut() {
            bank.begin_pass();
        }
    }
    let mut waves = Vec::new();
    let limit = ready.len().min(pairs.len());
    let limit = if multiwave { limit } else { limit.min(160) };
    let banks = if multiwave { 2 } else { 1 };
    let tile_bytes = N_EMBD * 32 * 2;
    let xy_half = st.x.len.min(st.y.len) / banks / tile_bytes * tile_bytes;
    let w_half = st.w.len / banks / 128 * 128;
    let d_half = st.d.len / banks / 128 * 128;
    let desc_sz = std::mem::size_of::<oxn::MoeDesc>();
    let max_descs = (d_half / desc_sz).min(256);
    let stride = bytes.div_ceil(128) * 128;
    let slots_per_bank = if stride > 0 { w_half / stride } else { 0 };
    if bytes == 0 || xy_half < tile_bytes || slots_per_bank == 0 || max_descs == 0 {
        return waves;
    }

    let d_fits = |nd: usize, n_tiles: usize| -> bool {
        if !gather_rows {
            return nd <= max_descs;
        }
        let slack = if multiwave { 0 } else { 256 };
        nd <= max_descs && ((nd * desc_sz + 63) & !63) + n_tiles * 64 + slack <= d_half
    };

    // Phase 1: Determine HMX membership `0..hmx_limit` strictly from deterministic `(pairs, geometry)`,
    // completely independent of `is_npu_zero_copy()` and `MoeWBankCache` so hot-tier promotion and
    // cold-staging cache hits never alter HMX vs CPU bits!
    let hmx_limit = match exact_limit {
        Some(n) => n.min(limit),
        None => select_hmx_limit(
            pairs,
            limit,
            st,
            gather_rows,
            bytes,
            nth,
            overlap,
            multiwave,
        ),
    };
    let hmx_limit = if verify_hot_only {
        let mut tiles = 0;
        let mut descs = 0;
        pairs[..hmx_limit]
            .iter()
            .take_while(|expert_pairs| {
                let rows = expert_pairs.len().div_ceil(32);
                tiles += rows;
                descs += rows.div_ceil(16);
                tiles <= xy_half / tile_bytes && d_fits(descs, tiles)
            })
            .count()
    } else {
        hmx_limit
    };
    if hmx_limit == 0 {
        return waves;
    }

    // Phase 1.5 (Wave 12 W4A8 only): assign zero-copy hot-tier `rpcmem` slots from
    // `W4a8LayerHotCache`. Never alters `0..hmx_limit` membership; evicts only cold slots whose
    // owner is absent from `0..hmx_limit` so in-flight multi-wave HMX jobs never alias.
    let mut w4a8_hot_assign: Vec<Option<(usize, bool)>> = if is_w4a8 {
        vec![None; hmx_limit]
    } else {
        Vec::new()
    };
    if is_w4a8 && slab && experts.len() >= hmx_limit {
        if let Some(hot) = w4a8_hot.as_deref_mut() {
            if !hot.slots.is_empty() {
                hot.tick = hot.tick.wrapping_add(1);
                let mut in_hmx = [false; EXPERTS];
                for local in 0..hmx_limit {
                    let e = experts[local] as usize;
                    if e < EXPERTS {
                        in_hmx[e] = true;
                        hot.freq[e] = hot.freq[e].saturating_add(pairs[local].len() as u64);
                    }
                }
                let mut claimed = vec![false; hot.slots.len()];
                // First keep all already-resident W4A8 hot-tier experts (0 pack, 0 memcpy).
                for local in 0..hmx_limit {
                    let e = experts[local] as usize;
                    if e < EXPERTS {
                        let s = hot.exp_to_slot[e];
                        if s >= 0 && (s as usize) < hot.slots.len() {
                            let su = s as usize;
                            claimed[su] = true;
                            hot.last_used[su] = hot.tick;
                            w4a8_hot_assign[local] = Some((su, false));
                        }
                    }
                }
                // Fill empty hot slots first (zero extra work vs staging), then bounded promotion.
                let mut promotes = 0usize;
                for local in 0..hmx_limit {
                    if w4a8_hot_assign[local].is_some() {
                        continue;
                    }
                    let e = experts[local] as usize;
                    if e >= EXPERTS {
                        continue;
                    }
                    if let Some(empty_s) =
                        (0..hot.slots.len()).find(|&s| hot.slot_to_exp[s] < 0 && !claimed[s])
                    {
                        claimed[empty_s] = true;
                        w4a8_hot_assign[local] = Some((empty_s, true));
                        continue;
                    }
                    if promotes >= MAX_W4A8_PROMOTES_PER_CALL {
                        continue;
                    }
                    let cand_freq = hot.freq[e];
                    let mut victim: Option<(usize, usize, u64, u64)> = None;
                    for s in 0..hot.slots.len() {
                        if claimed[s] {
                            continue;
                        }
                        let old_e = hot.slot_to_exp[s];
                        if old_e < 0 {
                            continue;
                        }
                        let old_u = old_e as usize;
                        if old_u < EXPERTS && in_hmx[old_u] {
                            continue;
                        }
                        let old_f = if old_u < EXPERTS { hot.freq[old_u] } else { 0 };
                        let old_lu = hot.last_used[s];
                        if old_f < cand_freq
                            && victim.is_none_or(|(_, _, bf, blu)| (old_f, old_lu) < (bf, blu))
                        {
                            victim = Some((s, old_u, old_f, old_lu));
                        }
                    }
                    if let Some((vs, old_u, _, _)) = victim {
                        if old_u < EXPERTS && hot.exp_to_slot[old_u] == vs as i32 {
                            hot.exp_to_slot[old_u] = -1;
                        }
                        hot.slot_to_exp[vs] = -1;
                        claimed[vs] = true;
                        w4a8_hot_assign[local] = Some((vs, true));
                        promotes += 1;
                    }
                }
            }
        }
    }

    // Shadow tag state for `st.w` across the waves planned in this call (committed to the live
    // `MoeWBankCache` only AFTER `launch_moe_wave` finishes copying each wave's `w.copies`).
    let can_cache = cache.is_some()
        && experts.len() >= hmx_limit
        && layer <= u16::MAX as usize
        && bytes <= u32::MAX as usize;
    let mut sim_tags: Vec<Option<(u16, u16, u32)>> = if let Some(c) = cache {
        let key = (
            st.w.session,
            st.w.slot,
            st.w.ptr as usize,
            st.w.len,
            stride,
            banks,
            is_w4a8,
        );
        if can_cache && c.key == key && c.tags.len() == banks * slots_per_bank {
            c.tags.clone()
        } else {
            vec![None; banks * slots_per_bank]
        }
    } else {
        vec![None; banks * slots_per_bank]
    };

    let mut base_flags = if slab {
        oxn::MOE_F_PER_EXPERT_WSLOT
    } else {
        oxn::MOE_F_FULL
    };
    if gather_rows {
        base_flags |= oxn::MOE_F_GATHER_ROWS;
    }

    // Phase 2: Pack the exact deterministic prefix `0..hmx_limit` into 2-bank ping-pong waves
    // (or 1-bank A/B split when `!multiwave`). On each wave, harvest already-staged cold experts
    // in `bank` first (zero memcpy!) before allocating unpinned slots for misses.
    let slice_rows = if multiwave {
        (xy_half / tile_bytes).min(128)
    } else {
        xy_half / tile_bytes
    };
    let mut cursor = vec![0; hmx_limit];
    let mut remaining = hmx_limit;
    let mut bank_pinned = vec![false; slots_per_bank];
    let mut copy_wi = Vec::new();
    let mut w4a8_copy_wi = Vec::new();
    let mut pack_wi = Vec::new();

    while remaining > 0 {
        let bank = waves.len() % banks;
        let bank_base = bank * slots_per_bank;
        bank_pinned.fill(false);
        copy_wi.clear();
        w4a8_copy_wi.clear();
        pack_wi.clear();
        let mut used_bank_slots = 0usize;
        let args = oxn::MoeFfnArgs {
            x_slot: st.x.slot,
            x_off: st.x_off,
            y_slot: st.y.slot,
            y_off: st.y_off,
            w_slot: st.w.slot,
            d_slot: st.d.slot,
            d_off: st.d_off + (bank * d_half) as u32,
            k: N_EMBD as u32,
            ff: FF_EXP as u32,
            gate_kind,
            down_kind,
            flags: base_flags,
            ..Default::default()
        };
        let mut w = MoeWave {
            locals: Vec::new(),
            pair_ranges: Vec::new(),
            args,
            descs: Vec::new(),
            x_offs: Vec::new(),
            y_offs: Vec::new(),
            gather_rows,
            tok_idx: Vec::new(),
            copies: Vec::new(),
            is_w4a8,
            w4a8_copies: Vec::new(),
            w4a8_packs: Vec::new(),
            staged_tags: Vec::new(),
            tiles: Vec::new(),
            next_copy: AtomicUsize::new(0),
            next_tile: AtomicUsize::new(0),
            failed: std::sync::atomic::AtomicBool::new(false),
        };

        let push_expert = |w: &mut MoeWave,
                           local: usize,
                           slot: u32,
                           woff: u32,
                           cursor: &mut [usize],
                           remaining: &mut usize| {
            let first = cursor[local];
            let end = pairs[local].len().min(first + slice_rows * 32);
            w.pair_ranges.push(first..end);
            cursor[local] = end;
            if end == pairs[local].len() {
                *remaining -= 1;
            }
            let np = end - first;
            let rows = np.div_ceil(32);
            let wi = w.locals.len();
            let base = bank * xy_half + w.tiles.len() * tile_bytes;
            w.locals.push(local);
            w.y_offs.push(base);
            if !gather_rows {
                w.x_offs.push(base);
            }
            for rt in (0..rows).step_by(16) {
                let off = (base + rt * tile_bytes) as u32;
                let n = (rows - rt).min(16) as u32;
                w.descs.push(if slab {
                    oxn::MoeDesc::with_wslot(off, slot, woff, off, n)
                } else {
                    oxn::MoeDesc::new(off, woff, off, n)
                });
            }
            w.tiles.extend((0..rows).map(|rt| (wi, rt)));
        };

        // Pass 2a: Prioritize cold experts already staged in `bank` (0 memcpy / 0 pack, pinned in-place).
        if can_cache {
            for local in 0..hmx_limit {
                if cursor[local] == pairs[local].len() {
                    continue;
                }
                if is_w4a8 {
                    if w4a8_hot_assign[local].is_some() {
                        continue;
                    }
                } else {
                    let entry = ready[local];
                    if slab && entry.is_npu_zero_copy() {
                        continue;
                    }
                }
                if used_bank_slots >= slots_per_bank {
                    break;
                }
                let tag = (layer as u16, experts[local] as u16, bytes as u32);
                let hit_slot = (0..slots_per_bank)
                    .find(|&s| !bank_pinned[s] && sim_tags[bank_base + s] == Some(tag));
                let Some(s) = hit_slot else {
                    continue;
                };
                let rows = (pairs[local].len() - cursor[local])
                    .div_ceil(32)
                    .min(slice_rows);
                let nd = rows.div_ceil(16);
                if (w.tiles.len() + rows) * tile_bytes > xy_half
                    || !d_fits(w.descs.len() + nd, w.tiles.len() + rows)
                {
                    continue;
                }
                let off = bank * w_half + s * stride;
                bank_pinned[s] = true;
                used_bank_slots += 1;
                push_expert(
                    &mut w,
                    local,
                    st.w.slot,
                    off as u32,
                    &mut cursor,
                    &mut remaining,
                );
            }
        }

        // Pass 2b: Fill remaining capacity with zero-copy hot experts and uncached cold experts.
        for local in 0..hmx_limit {
            if cursor[local] == pairs[local].len() {
                continue;
            }
            let rows = (pairs[local].len() - cursor[local])
                .div_ceil(32)
                .min(slice_rows);
            let nd = rows.div_ceil(16);
            let entry = ready[local];
            let zc = if is_w4a8 {
                w4a8_hot_assign[local].is_some()
            } else {
                slab && entry.is_npu_zero_copy()
            };
            if (w.tiles.len() + rows) * tile_bytes > xy_half
                || !d_fits(w.descs.len() + nd, w.tiles.len() + rows)
            {
                if verify_hot_only || w.locals.is_empty() {
                    break;
                }
                continue;
            }
            // Verify can only use the hot slab. Cold staging would overwrite prefill
            // weights while their cache tags still refer to them. Keep a contiguous
            // prefix because the CPU marks the first `assigned` experts as claimed.
            if verify_hot_only && !zc {
                break;
            }
            if !zc && used_bank_slots >= slots_per_bank {
                continue;
            }
            let wi = w.locals.len();
            let (slot, woff) = if is_w4a8 {
                if let Some((hs_idx, needs_pack)) = w4a8_hot_assign[local] {
                    let hs = w4a8_hot.as_deref().unwrap().slots[hs_idx];
                    if needs_pack && cursor[local] == 0 {
                        let exp_u = experts[local] as usize;
                        let hit_ptr = w4a8_host_bank
                            .as_deref_mut()
                            .and_then(|b| b.lookup(layer, exp_u));
                        if let Some(src_ptr) = hit_ptr {
                            w.w4a8_copies.push((
                                src_ptr as usize,
                                hs.ptr as usize,
                                Some((hs_idx, experts[local] as u16)),
                            ));
                            w4a8_copy_wi.push(wi);
                        } else {
                            w.w4a8_packs.push(W4a8PackTask {
                                local,
                                dst_addr: hs.ptr as usize,
                                hot_commit: Some((hs_idx, experts[local] as u16)),
                                bank_cache: None,
                            });
                            pack_wi.push(wi);
                        }
                    }
                    (hs.slab_slot, hs.slab_off)
                } else {
                    let cur_l = layer as u16;
                    let s = (0..slots_per_bank)
                        .find(|&s| !bank_pinned[s] && sim_tags[bank_base + s].is_none())
                        .or_else(|| {
                            (0..slots_per_bank).find(|&s| {
                                !bank_pinned[s]
                                    && sim_tags[bank_base + s].is_some_and(|t| t.0 != cur_l)
                            })
                        })
                        .or_else(|| (0..slots_per_bank).find(|&s| !bank_pinned[s]))
                        .unwrap();
                    let off = bank * w_half + s * stride;
                    bank_pinned[s] = true;
                    used_bank_slots += 1;
                    // SAFETY: `off + bytes <= st.w.len` by `slots_per_bank` bound.
                    let dst_addr = unsafe { st.w.ptr.add(off) as usize };
                    let exp_u = experts[local] as usize;
                    if let Some(host_bank) = w4a8_host_bank.as_deref_mut() {
                        if let Some(src_ptr) = host_bank.lookup(layer, exp_u) {
                            w.w4a8_copies.push((src_ptr as usize, dst_addr, None));
                            w4a8_copy_wi.push(wi);
                        } else if let Some((slot_idx, bank_ptr)) =
                            host_bank.reserve_for_pack(layer, exp_u)
                        {
                            w.w4a8_packs.push(W4a8PackTask {
                                local,
                                dst_addr,
                                hot_commit: None,
                                bank_cache: Some((
                                    slot_idx,
                                    bank_ptr as usize,
                                    experts[local] as u16,
                                )),
                            });
                            pack_wi.push(wi);
                        } else {
                            w.w4a8_packs.push(W4a8PackTask {
                                local,
                                dst_addr,
                                hot_commit: None,
                                bank_cache: None,
                            });
                            pack_wi.push(wi);
                        }
                    } else {
                        w.w4a8_packs.push(W4a8PackTask {
                            local,
                            dst_addr,
                            hot_commit: None,
                            bank_cache: None,
                        });
                        pack_wi.push(wi);
                    }
                    if can_cache {
                        let tag = (cur_l, experts[local] as u16, bytes as u32);
                        sim_tags[bank_base + s] = Some(tag);
                        w.staged_tags.push((bank_base + s, tag));
                    }
                    (st.w.slot, off as u32)
                }
            } else if zc {
                (entry.npu_slot, entry.npu_off)
            } else {
                // Pick an unpinned slot in `bank`, preferring empty or other-layer slots so any
                // same-layer cold experts needed by later waves stay intact as long as possible.
                let cur_l = layer as u16;
                let s = (0..slots_per_bank)
                    .find(|&s| !bank_pinned[s] && sim_tags[bank_base + s].is_none())
                    .or_else(|| {
                        (0..slots_per_bank).find(|&s| {
                            !bank_pinned[s] && sim_tags[bank_base + s].is_some_and(|t| t.0 != cur_l)
                        })
                    })
                    .or_else(|| (0..slots_per_bank).find(|&s| !bank_pinned[s]))
                    .unwrap();
                let off = bank * w_half + s * stride;
                bank_pinned[s] = true;
                used_bank_slots += 1;
                w.copies.push((local, off));
                copy_wi.push(wi);
                if can_cache {
                    let tag = (cur_l, experts[local] as u16, bytes as u32);
                    sim_tags[bank_base + s] = Some(tag);
                    w.staged_tags.push((bank_base + s, tag));
                }
                (st.w.slot, off as u32)
            };
            push_expert(&mut w, local, slot, woff, &mut cursor, &mut remaining);
        }

        if w.locals.is_empty() {
            break;
        }
        w.args.experts = w.descs.len() as u32;
        if !multiwave {
            // Legacy single-bank mode: split into pipelined Batch A + Batch B without bank reuse.
            let n = w.locals.len();
            if !verify_hot_only && n >= 12 {
                let ea = (n / 4).clamp(4, 14);
                let da = w
                    .descs
                    .partition_point(|d| (d.y_off as usize) < w.y_offs[ea]);
                let ta = w.tiles.partition_point(|&(wi, _)| wi < ea);
                let ca = copy_wi.partition_point(|&wi| wi < ea);
                let wca = w4a8_copy_wi.partition_point(|&wi| wi < ea);
                let pa = pack_wi.partition_point(|&wi| wi < ea);
                let mut args_b = w.args;
                args_b.d_off = st.d_off + 4096;
                args_b.experts = (w.descs.len() - da) as u32;
                let mut b_tiles = w.tiles.split_off(ta);
                for (wi, _) in &mut b_tiles {
                    *wi -= ea;
                }
                let b_staged_split = if is_w4a8 {
                    w.w4a8_packs[..pa]
                        .iter()
                        .filter(|t| t.hot_commit.is_none())
                        .count()
                        + w.w4a8_copies[..wca]
                            .iter()
                            .filter(|&&(_, _, hc)| hc.is_none())
                            .count()
                } else {
                    ca
                };
                let b_staged = if w.staged_tags.len() >= b_staged_split {
                    w.staged_tags.split_off(b_staged_split)
                } else {
                    Vec::new()
                };
                let b_x_offs = if !w.x_offs.is_empty() {
                    w.x_offs.split_off(ea)
                } else {
                    Vec::new()
                };
                let mut b = MoeWave {
                    locals: w.locals.split_off(ea),
                    pair_ranges: w.pair_ranges.split_off(ea),
                    args: args_b,
                    descs: w.descs.split_off(da),
                    x_offs: b_x_offs,
                    y_offs: w.y_offs.split_off(ea),
                    gather_rows,
                    tok_idx: Vec::new(),
                    copies: w.copies.split_off(ca),
                    is_w4a8,
                    w4a8_copies: w.w4a8_copies.split_off(wca),
                    w4a8_packs: w.w4a8_packs.split_off(pa),
                    staged_tags: b_staged,
                    tiles: b_tiles,
                    next_copy: AtomicUsize::new(0),
                    next_tile: AtomicUsize::new(0),
                    failed: std::sync::atomic::AtomicBool::new(false),
                };
                w.args.experts = da as u32;
                if gather_rows {
                    let idx_off_a = finalize_gather_wave(&mut w, pairs);
                    let d_off_b_rel = (idx_off_a + 127) & !127;
                    b.args.d_off = st.d_off + d_off_b_rel as u32;
                    let idx_off_b = finalize_gather_wave(&mut b, pairs);
                    debug_assert!(
                        d_off_b_rel + idx_off_b <= d_half,
                        "gather_rows Batch B overflow: d_off_b_rel={d_off_b_rel}, idx_off_b={idx_off_b}, d_half={d_half}"
                    );
                }
                waves.push(w);
                waves.push(b);
            } else {
                if gather_rows {
                    let used = finalize_gather_wave(&mut w, pairs);
                    debug_assert!(used <= d_half);
                }
                waves.push(w);
            }
            break;
        }
        if gather_rows {
            let used = finalize_gather_wave(&mut w, pairs);
            debug_assert!(used <= d_half);
        }
        waves.push(w);
    }
    waves
}

#[cfg(feature = "npu-prefill")]
fn verify_moe_collect_index(count: usize, io_groups: usize, after_cpu: bool) -> Option<usize> {
    debug_assert!(count <= 1);
    // Keep the CPU tail overlapped for a single group. With multiple groups,
    // collect before the CPU releases the first group's expert entries.
    (count == 1 && after_cpu == (io_groups == 1)).then_some(0)
}

#[cfg(all(test, feature = "npu-prefill"))]
#[test]
fn select_hmx_limit_splits_skew_and_keeps_weight_offsets() {
    let buf = |slot, len| oxn::Buf {
        session: 0,
        slot,
        ptr: std::ptr::null_mut(),
        len,
    };
    let st = crate::npu_prefill::MoeStaging::separate(
        buf(0, 32 << 20),
        buf(1, 32 << 20),
        buf(2, 32 << 20),
        buf(3, 64 << 10),
    );
    let state = AtomicU8::new(READY);
    let ready: Vec<_> = (1..=4)
        .map(|i| Entry {
            ptr: std::ptr::null_mut(),
            state: &state,
            npu_slot: 4,
            npu_off: 128 * i,
        })
        .collect();
    for size in [4097, 8192] {
        let pairs: Vec<Vec<_>> = [size, 65, 64, 32]
            .into_iter()
            .map(|n| (0..n).map(|t| (t, 0)).collect())
            .collect();
        for gather in [false, true] {
            assert_eq!(
                select_hmx_limit(&pairs, 4, st, gather, 128, 7, true, true),
                4
            );
            let waves = plan_moe_waves_cached(
                &pairs,
                &ready,
                st,
                true,
                gather,
                128,
                oxn::MOE_KIND_Q4K_8X8,
                oxn::MOE_KIND_Q4K_8X8,
                7,
                true,
                true,
                None,
                0,
                &[0, 1, 2, 3],
            );
            let mut seen = [0; 4];
            for w in waves {
                assert!(w.tiles.len() <= 128);
                let mut desc = 0;
                let mut idx = 0;
                for (&local, range) in w.locals.iter().zip(w.pair_ranges) {
                    assert_eq!(range.start, seen[local]);
                    seen[local] = range.end;
                    let rows = range.len().div_ceil(32);
                    for d in &w.descs[desc..desc + rows.div_ceil(16)] {
                        assert_eq!(d.w_off, ready[local].npu_off);
                    }
                    desc += rows.div_ceil(16);
                    if gather {
                        for (i, t) in range.enumerate() {
                            assert_eq!(w.tok_idx[idx + i] as usize, t);
                        }
                        idx += rows * 32;
                    }
                }
            }
            assert_eq!(seen, [size as usize, 65, 64, 32]);
        }
    }
}

#[cfg(all(test, feature = "npu-prefill"))]
#[test]
fn routed_verify_caps_hot_prefix_to_one_staging_wave() {
    let buf = |slot, len| oxn::Buf {
        session: 0,
        slot,
        ptr: std::ptr::null_mut(),
        len,
    };
    let tile_bytes = N_EMBD * 32 * 2;
    let nt = MAX_DECODE_TOKENS;
    let hot_prefix = nt * TOP_K;
    let pairs: Vec<_> = (0..hot_prefix)
        .map(|i| vec![((i / TOP_K) as u32, (i % TOP_K) as u32)])
        .collect();
    let experts: Vec<_> = (0..hot_prefix as u32).collect();
    let weight_bytes = 128;
    let mut hot = W4a8LayerHotCache::empty();
    let mut ready = Vec::new();
    let state = AtomicU8::new(READY);
    for i in 0..hot_prefix {
        hot.slots.push(HotSlot {
            slab_slot: 4,
            slab_off: (i * weight_bytes) as u32,
            ptr: std::ptr::null_mut(),
        });
        hot.slot_to_exp.push(-1);
        hot.last_used.push(0);
        hot.commit_packed(i, i);
        ready.push(Entry {
            ptr: std::ptr::null_mut(),
            state: &state,
            npu_slot: NO_NPU_SLOT,
            npu_off: 0,
        });
    }
    for tiles in [48, 102] {
        let st = crate::npu_prefill::MoeStaging::separate(
            buf(0, tiles * tile_bytes),
            buf(1, weight_bytes),
            buf(2, tiles * tile_bytes),
            buf(3, 8192),
        );
        let waves = plan_moe_waves_with_limit(
            &pairs,
            &ready,
            st,
            true,
            false,
            weight_bytes,
            oxn::MOE_KIND_W4A8,
            oxn::MOE_KIND_W4A8,
            8,
            true,
            true,
            None,
            0,
            &experts,
            true,
            Some(&mut hot),
            None,
            Some(hot_prefix),
            true,
        );
        let [wave] = waves.as_slice() else {
            panic!("expected one verify wave for {tiles} staging tiles");
        };
        assert_eq!(wave.locals, (0..tiles).collect::<Vec<_>>());
        assert_eq!(wave.args.d_off, st.d_off);
        assert_eq!(wave.args.experts as usize, tiles);
        assert_eq!(wave.tiles, (0..tiles).map(|i| (i, 0)).collect::<Vec<_>>());
        assert_eq!(
            wave.x_offs,
            (0..tiles).map(|i| i * tile_bytes).collect::<Vec<_>>()
        );
        assert_eq!(wave.y_offs, wave.x_offs);
        assert!(wave.w4a8_copies.is_empty() && wave.w4a8_packs.is_empty());
        for io_groups in [1, 3] {
            assert_eq!(
                verify_moe_collect_index(waves.len(), io_groups, false),
                (io_groups > 1).then_some(0),
            );
            assert_eq!(
                verify_moe_collect_index(waves.len(), io_groups, true),
                (io_groups == 1).then_some(0),
            );
        }
    }
}

fn mid_verify_drop_enabled_env() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("OXE_MID_VERIFY_DROP")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    })
}

const SPEC_BYPASS_SURV_THRESH: f32 = 0.70;

/// Return `true` when an expert in a speculative verify batch should use LFU-safe ephemeral
/// Window-ring bypass (`bypass = true, count_lfu = false`): on partial-residency pools
/// (`!all_warm && pool_n < EXPERTS`), experts routed ONLY by unconfirmed speculative lanes
/// `t >= 1` with `max_surv < 0.70` never increment LFU counts or evict hot Zipfian Main experts.
#[inline]
pub(crate) fn spec_expert_is_ephemeral(
    all_warm: bool,
    pool_n: usize,
    max_surv_for_expert: f32,
) -> bool {
    !all_warm && pool_n < EXPERTS && max_surv_for_expert < SPEC_BYPASS_SURV_THRESH
}

/// Decide whether to shrink active verify lanes mid-verify before cold NVMe IO or expert GEMV.
///
/// - Partial residency (`!all_warm`): drop at first lane `k >= 2` adding `delta_miss >= 2` cold
///   NVMe misses with cumulative survival probability `surv[k] < 0.55`.
/// - Full residency (`all_warm`): drop at first lane `k >= 3` adding `delta_exp >= 6` new unique
///   experts with cumulative survival probability `surv[k] < 0.25`.
#[expect(clippy::needless_range_loop)]
pub(crate) fn decide_mid_verify_active_lanes(
    nt: usize,
    all_warm: bool,
    surv: &[f32],
    mut ids_for_lane: impl FnMut(usize) -> [usize; TOP_K],
    mut is_resident: impl FnMut(usize) -> bool,
) -> usize {
    if nt <= 2 || surv.len() < nt {
        return nt;
    }
    let mut seen = [0u64; EXPERTS / 64];
    for t in 0..nt {
        let ids = ids_for_lane(t);
        let mut delta_exp = 0usize;
        let mut delta_miss = 0usize;
        for &e in &ids {
            if e >= EXPERTS {
                continue;
            }
            let w = e >> 6;
            let m = 1u64 << (e & 63);
            if (seen[w] & m) == 0 {
                seen[w] |= m;
                delta_exp += 1;
                if !all_warm && !is_resident(e) {
                    delta_miss += 1;
                }
            }
        }
        let s_t = surv[t];
        let drop = if !all_warm {
            t >= 2 && delta_miss >= 2 && s_t < 0.55
        } else {
            t >= 3 && delta_exp >= 6 && s_t < 0.25
        };
        if drop {
            return t;
        }
    }
    nt
}

#[inline(always)]
unsafe fn prefetch_expert_head(ptr: *const u8, bytes: usize) {
    let lim = bytes.min(2048);
    let mut off = 0usize;
    while off < lim {
        #[cfg(target_arch = "aarch64")]
        {
            let p = ptr.add(off);
            std::arch::asm!(
                "prfm pldl1strm, [{p}]",
                p = in(reg) p,
                options(nostack, readonly, preserves_flags)
            );
        }
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::x86_64::_mm_prefetch(
                ptr.add(off) as *const i8,
                std::arch::x86_64::_MM_HINT_NTA,
            );
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            let _ = ptr;
        }
        off += 64;
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub fn metal_chain_limit() -> usize {
    unsafe extern "C" {
        fn fg_metal_chain_limit() -> u32;
    }
    // SAFETY: immutable device capability, no pointers cross the ABI.
    unsafe { fg_metal_chain_limit() as usize }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub fn metal_qwen_enabled() -> bool {
    unsafe extern "C" {
        fn fg_metal_qwen_enabled() -> bool;
    }
    // SAFETY: returns an immutable process flag, no inputs or retained pointers.
    unsafe { fg_metal_qwen_enabled() }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub fn metal_step_enabled() -> bool {
    unsafe extern "C" {
        fn fg_metal_step_enabled() -> bool;
    }
    // SAFETY: a process-wide capability query with no borrowed buffers.
    unsafe { fg_metal_step_enabled() }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn metal_slru_mb() -> u32 {
    static MB: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("OXE_METAL_SLRU_MB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    })
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub fn metal_window_enabled() -> bool {
    // All workers must take the same barriers, including after a failed dispatch.
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        metal_qwen_enabled() && std::env::var("OXE_METAL_QWEN_WINDOW").as_deref() == Ok("1")
    })
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
unsafe fn metal_grouped(engine: &Qwen4Experts, c: &FgExpertCall, publish: bool) -> bool {
    unsafe extern "C" {
        fn fg_metal_grouped(
            view: *mut *mut c_void,
            base: *mut u8,
            slot: u32,
            map: *const i32,
            x: *const f32,
            ids: *const i32,
            id_stride: usize,
            output: *mut f32,
            rows: u32,
            layer: u32,
            iq4: bool,
            publish: bool,
        ) -> bool;
    }
    let l = c.il as usize;
    let g = engine.geom[l];
    let pool = &(&*engine.pools.get())[l];
    let iq4 = match g.gate_layout {
        ExpertLayout::Lut4(0) => true,
        ExpertLayout::Repack8x8(kernels_sys::QType::Q4K) => false,
        _ => return false,
    };
    if metal_slru_mb() != 0
        || !pool.all_warm
        || pool.n != 256
        || pool.hot_n != 0
        || pool.map.len() != 256
        || pool.slot != g.slot
        || g.gate_bytes != 4096 * if iq4 { 140 } else { 144 }
        || g.down_layout != ExpertLayout::Repack8x8(kernels_sys::QType::Q5K)
        || g.down_bytes != 4096 * 176
        || g.slot != g.gate_bytes * 2 + g.down_bytes
        || c.src_nb2 != 2048 * 4
        || c.dst_nb1 != 2048 * 4
        || c.dst_nb2 != 8 * 2048 * 4
        || c.src.is_null()
        || c.dst.is_null()
        || c.ids.is_null()
    {
        return false;
    }
    // SAFETY: the enclosing batch callback owns the checked contiguous
    // activation and output rows. The pool is fully resident and frozen
    // between the two worker barriers, and the native call is synchronous.
    unsafe {
        fg_metal_grouped(
            if metal_window_enabled() || !(*pool.metal_view.0.get()).is_null() {
                pool.metal_view.0.get()
            } else {
                std::ptr::null_mut()
            },
            pool.cpu_base,
            g.slot as u32,
            pool.map.as_ptr(),
            c.src,
            c.ids,
            c.ids_nb1,
            c.dst,
            c.n_tokens as u32,
            l as u32,
            iq4,
            publish,
        )
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[repr(C)]
struct ExpertView {
    base: *mut u8,
    slot: u32,
    gate: u32,
    gate_format: u32,
    down_format: u32,
    offsets: [u32; 256],
    window_preview: u32,
    slru_mb: u32,
    buffer: *mut c_void,
    residency: *mut c_void,
}

unsafe extern "C" fn expert_cb(call: *const FgExpertCall, ud: *mut c_void) {
    let this = &*(ud as *const Qwen4Experts);
    if this.attn_callback(&*call) {
        return;
    }
    if this.stq.dispatch(&*call) {
        return;
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let c = &*call;
        // Private prefill query from the graph before its worker team
        // starts. The prewarm pause covers the full synchronous dispatch.
        if c.kind == 0x4d54 {
            // The resident Metal graph only understands exact weight views.
            // Declining its probe routes fast steps through the CPU callback.
            if this.stq.active() {
                return;
            }
            let l = c.il as usize;
            if l >= this.geom.len()
                || c.dst.is_null()
                || c.dst_nb1 != std::mem::size_of::<ExpertView>()
            {
                return;
            }
            let g = this.geom[l];
            let pool = &(&*this.pools.get())[l];
            if !pool.all_warm
                || pool.n != 256
                || pool.hot_n != 0
                || pool.map.len() != 256
                || pool.slot != g.slot
                || !g.slot.is_multiple_of(4)
                || g.slot != g.gate_bytes * 2 + g.down_bytes
                || pool.map.iter().any(|&v| !(0..256).contains(&v))
            {
                return;
            }
            let Some((gate_format, down_format)) = g.metal_formats() else {
                return;
            };
            // SAFETY: the matching graph call supplies one aligned C++
            // ExpertView. Slot and offset products are below 512 MiB.
            c.dst.cast::<ExpertView>().write(ExpertView {
                base: pool.cpu_base,
                slot: g.slot as u32,
                gate: g.gate_bytes as u32,
                gate_format,
                down_format,
                offsets: std::array::from_fn(|i| pool.map[i] as u32 * g.slot as u32),
                window_preview: u32::from(metal_window_enabled()),
                slru_mb: metal_slru_mb(),
                buffer: *pool.metal_view.0.get(),
                residency: pool.metal_set.0,
            });
            return;
        }
        if c.kind == FG_EXP_BATCH
            && ((matches!(c.n_tokens, 1..=25) && metal_window_enabled())
                || (c.n_tokens >= 128
                    && metal_qwen_enabled()
                    && c.n_tokens as usize <= metal_chain_limit()))
        {
            // Worker zero owns the frozen pool during dispatch. All workers
            // must agree on fallback before entering CPU batch barriers.
            if c.ith == 0 {
                (*this.sh.get()).metal_done = metal_grouped(this, c, true);
            }
            this.barrier.wait(c.nth as usize);
            let done = (*this.sh.get()).metal_done;
            this.barrier.wait(c.nth as usize);
            if done {
                return;
            }
        }
    }
    this.run(&*call);
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let c = &*call;
        static AUDIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if c.kind == FG_EXP_BATCH
            && matches!(c.n_tokens, 1..=25 | 128..=24576)
            && *AUDIT.get_or_init(|| std::env::var("OXE_METAL_GROUPED_AUDIT").as_deref() == Ok("1"))
        {
            // Take a read-only snapshot after all CPU columns are complete.
            // No worker may reuse the pool or output until GPU completion.
            this.barrier.wait(c.nth as usize);
            if c.ith == 0 && !metal_grouped(this, c, false) {
                eprintln!("Grouped audit unavailable layer={}", c.il);
            }
            this.barrier.wait(c.nth as usize);
        }
    }
}

pub use kernels_sys::adaptive::Governor;

unsafe extern "C" fn prune_union(
    ids: *mut i32,
    weights: *mut f32,
    lanes: c_int,
    layer: c_int,
    budget: c_int,
) -> bool {
    if !(1..=16).contains(&lanes) || !(24..=36).contains(&budget) {
        return false;
    }
    let n = lanes as usize * 8;
    // SAFETY: worker zero has joined all router writers. The two disjoint
    // contiguous views contain eight entries per active Qwen4 lane.
    let (ids, weights) = unsafe {
        (
            std::slice::from_raw_parts_mut(ids, n),
            std::slice::from_raw_parts_mut(weights, n),
        )
    };
    let mut tmp = [0usize; 128];
    for (dst, &id) in tmp.iter_mut().zip(ids.iter()) {
        *dst = id as usize;
    }
    if !kernels_sys::adaptive::prune::<256, 8>(
        &mut tmp[..n],
        weights,
        layer as usize,
        budget as usize,
        |_| false,
    ) {
        return false;
    }
    for (id, &w) in ids.iter_mut().zip(weights.iter()).skip(8) {
        if w == 0. {
            *id = -1;
        }
    }
    true
}

kernel_decls! {
    fn fg_ctx_set_union(c:*mut crate::graph::FgCtx,budget:c_int,run:unsafe extern "C" fn(*mut i32,*mut f32,c_int,c_int,c_int)->bool)->bool;
    fn fg_ctx_set_verify_relax(
        c: *mut crate::graph::FgCtx,
        delta: f32,
        strict_toks: *const u32,
        n_strict_toks: c_int,
    );
    fn fg_ctx_set_verify_relax_v2(
        c: *mut crate::graph::FgCtx,
        delta: f32,
        gap_lock: f32,
        strict_toks: *const u32,
        n_strict_toks: c_int,
    );
    fn fg_ctx_set_token_lock_tiers(
        c: *mut crate::graph::FgCtx,
        tiers: *const u8,
        n_bytes: usize,
    );
    fn fg_ctx_verify_max_val(c: *const crate::graph::FgCtx, lane: c_int) -> f32;
    fn fg_ctx_verify_second_val(c: *const crate::graph::FgCtx, lane: c_int) -> f32;
    fn fg_ctx_verify_cand_val(c: *const crate::graph::FgCtx, lane: c_int) -> f32;
    fn fg_ctx_set_moe_prune(c: *mut crate::graph::FgCtx, tau: f32, min_k: c_int);
    fn fg_ctx_set_moe_prune_v2(
        c: *mut crate::graph::FgCtx,
        tau: f32,
        tau_solo: f32,
        min_k: c_int,
        edge_first: c_int,
        edge_last: c_int,
    );
    fn fg_ctx_set_qsa_topk(c: *mut crate::graph::FgCtx, top_k: c_int);
}

impl crate::graph::GraphCtx {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub fn set_metal_strict_greedy(&mut self, enabled: bool) {
        unsafe extern "C" {
            fn fg_metal_strict_greedy(c: *mut crate::graph::FgCtx, enabled: bool);
        }
        // SAFETY: exclusive graph access, only updates the request mode bit.
        unsafe { fg_metal_strict_greedy(self.c, enabled) };
    }

    pub(crate) fn pause_verify_prewarm(&self) -> Option<PrewarmPauseGuard> {
        self.verify_prewarm.as_ref()?.pause_for_verify()
    }

    /// Configure Lever A relaxed speculative acceptance (`delta = 0.0` disables; 100% strict bit-exact)
    /// and the special-token lock list (EOG/EOS/`<|im_end|>`/`<think>`/`</think>`/`<tool_call>`/`</tool_call>`).
    pub fn set_verify_relax(&mut self, delta: f32, strict_toks: &[u32]) {
        let ptr = if strict_toks.is_empty() {
            std::ptr::null()
        } else {
            strict_toks.as_ptr()
        };
        // SAFETY: `self.c` is valid for the lifetime of `GraphCtx`.
        unsafe { fg_ctx_set_verify_relax(self.c, delta, ptr, strict_toks.len() as c_int) };
    }

    /// Configure v2 Gap12-adaptive relaxed speculative acceptance (`delta = 0.0` disables;
    /// `gap_lock = 0.0` uses legacy constant margin; `gap_lock > 0.0` locks when `gap12 >= gap_lock`).
    pub fn set_verify_relax_v2(&mut self, delta: f32, gap_lock: f32, strict_toks: &[u32]) {
        let ptr = if strict_toks.is_empty() {
            std::ptr::null()
        } else {
            strict_toks.as_ptr()
        };
        // SAFETY: `self.c` is valid for the lifetime of `GraphCtx`.
        unsafe {
            fg_ctx_set_verify_relax_v2(self.c, delta, gap_lock, ptr, strict_toks.len() as c_int)
        };
    }

    /// Install the packed 2-bit token-lock tier table (`0 = HARD_LOCK (0.0)`, `1 = TIGHT (0.35)`,
    /// `2 = NORMAL (1.0)`). Pass an empty slice to clear.
    pub fn set_token_lock_tiers(&mut self, tiers: &[u8]) {
        let ptr = if tiers.is_empty() {
            std::ptr::null()
        } else {
            tiers.as_ptr()
        };
        // SAFETY: `self.c` is valid for the lifetime of `GraphCtx`.
        unsafe { fg_ctx_set_token_lock_tiers(self.c, ptr, tiers.len()) };
    }

    /// Reduced per-lane maximum logit from the most recent greedy verify call (`-inf` if unavailable).
    pub fn verify_max_val(&self, lane: usize) -> f32 {
        // SAFETY: `self.c` is valid for the lifetime of `GraphCtx`.
        unsafe { fg_ctx_verify_max_val(self.c, lane as c_int) }
    }

    /// Reduced per-lane runner-up (second-highest) logit from the most recent greedy verify call.
    pub fn verify_second_val(&self, lane: usize) -> f32 {
        // SAFETY: `self.c` is valid for the lifetime of `GraphCtx`.
        unsafe { fg_ctx_verify_second_val(self.c, lane as c_int) }
    }

    /// L1-captured target logit of child lane `lane`'s proposed token in its parent row (`-inf` if unavailable).
    pub fn verify_cand_val(&self, lane: usize) -> f32 {
        // SAFETY: `self.c` is valid for the lifetime of `GraphCtx`.
        unsafe { fg_ctx_verify_cand_val(self.c, lane as c_int) }
    }

    /// Set the next greedy verification budget and report whether the previous round pruned.
    pub fn set_union_budget(&mut self, budget: usize) -> bool {
        // SAFETY: exclusive access between graph calls, static callback.
        unsafe { fg_ctx_set_union(self.c, budget.min(36) as c_int, prune_union) }
    }

    /// Configure Lever B dynamic MoE expert weight-threshold pruning for decode/verify (`nt <= 16` ONLY).
    /// `tau = 0.0` disables pruning (100% strict bit-exact); `min_k = 0` uses the default floor (`6`).
    pub fn set_moe_prune(&mut self, tau: f32, min_k: usize) {
        // SAFETY: `self.c` is valid for the lifetime of `GraphCtx`.
        unsafe { fg_ctx_set_moe_prune(self.c, tau, min_k as c_int) };
    }

    /// Configure layer-adaptive + batch-aware singleton tail MoE pruning (decode/verify `nt <= 16` ONLY).
    /// Edge layers `0..edge_first` and `n_layers - edge_last..` remain at full `k = 8`.
    pub fn set_moe_prune_v2(
        &mut self,
        tau: f32,
        tau_solo: f32,
        min_k: usize,
        edge_first: usize,
        edge_last: usize,
    ) {
        // SAFETY: `self.c` is valid for the lifetime of `GraphCtx`.
        unsafe {
            fg_ctx_set_moe_prune_v2(
                self.c,
                tau,
                tau_solo,
                min_k as c_int,
                edge_first as c_int,
                edge_last as c_int,
            )
        };
    }

    /// Configure fast-mode QSA top-K token cap for decode/verify (`nt <= 16` ONLY; NEVER prefill!):
    /// `0` = strict `2048`, `512` = `:fast`, `256` = `:turbo`.
    pub fn set_qsa_topk(&mut self, top_k: usize) {
        // SAFETY: `self.c` is valid for the lifetime of `GraphCtx`.
        unsafe { fg_ctx_set_qsa_topk(self.c, top_k as c_int) };
    }
}

#[cfg(test)]
mod mid_verify_tests {
    use super::*;

    #[test]
    fn mid_verify_lane_drop_policy_rules() {
        // Distinct experts per lane: lane t picks experts [t*8 .. t*8 + 8]
        let ids = |t: usize| std::array::from_fn::<usize, TOP_K, _>(|s| (t * TOP_K + s) % EXPERTS);

        // Partial residency: lane 2 adds 8 cold misses, surv[2] = 0.30 < 0.35 -> drops to 2.
        let surv_partial = [1.0f32, 0.80, 0.30, 0.15, 0.08, 0.04, 0.02, 0.01];
        assert_eq!(
            decide_mid_verify_active_lanes(8, false, &surv_partial, ids, |_| false),
            2
        );

        // Partial residency: if all experts in lane 2 are resident, lane 2 is kept; lane 3 misses.
        assert_eq!(
            decide_mid_verify_active_lanes(8, false, &surv_partial, ids, |e| e < 24),
            3
        );

        // Full residency: lane 2 has surv=0.20 but t < 3, so never drops at lane 2;
        // lane 3 adds 8 unique experts and surv[3]=0.15 < 0.25 -> drops to 3.
        let surv_full = [1.0f32, 0.70, 0.20, 0.15, 0.10, 0.05, 0.02, 0.01];
        assert_eq!(
            decide_mid_verify_active_lanes(8, true, &surv_full, ids, |_| true),
            3
        );

        // Full residency: if lane 3 shares 4 experts with earlier lanes (delta_exp = 4 < 6),
        // lane 3 is kept and lane 4 drops instead.
        let ids_shared3 = |t: usize| {
            if t == 3 {
                [0, 1, 2, 3, 24, 25, 26, 27]
            } else {
                ids(t)
            }
        };
        assert_eq!(
            decide_mid_verify_active_lanes(8, true, &surv_full, ids_shared3, |_| true),
            4
        );

        // High confidence everywhere -> never drops.
        let surv_high = [1.0f32, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65];
        assert_eq!(
            decide_mid_verify_active_lanes(8, true, &surv_high, ids, |_| true),
            8
        );
        assert_eq!(
            decide_mid_verify_active_lanes(8, false, &surv_high, ids, |_| false),
            8
        );
    }

    #[test]
    fn mid_verify_partial_residency_nvme_miss_threshold() {
        let ids = |t: usize| std::array::from_fn::<usize, TOP_K, _>(|s| (t * TOP_K + s) % EXPERTS);
        // Partial residency: lane 2 has surv=0.50 (< 0.55) and triggers exactly 2 NVMe misses
        // (experts 22 and 23 non-resident; 0..22 resident) -> drops to 2 BEFORE submitting io_uring.
        let surv = [1.0f32, 0.80, 0.50, 0.40, 0.30, 0.20, 0.10, 0.05];
        assert_eq!(
            decide_mid_verify_active_lanes(8, false, &surv, ids, |e| e < 22),
            2
        );
        // With only 1 NVMe miss on lane 2 (e < 23 resident -> only expert 23 misses), lane 2 is kept;
        // lane 3 adds 8 misses with surv=0.40 < 0.55 -> drops at lane 3.
        assert_eq!(
            decide_mid_verify_active_lanes(8, false, &surv, ids, |e| e < 23),
            3
        );
        // At exact boundary surv[2] == 0.55 (NOT < 0.55), lane 2 is kept even with 8 misses.
        let surv_boundary = [1.0f32, 0.80, 0.55, 0.54, 0.30, 0.20, 0.10, 0.05];
        assert_eq!(
            decide_mid_verify_active_lanes(8, false, &surv_boundary, ids, |_| false),
            3
        );
    }

    #[test]
    #[expect(clippy::needless_range_loop)]
    fn spec_ephemeral_bypass_protects_partial_residency_lfu() {
        // Pure predicate checks across partial vs full residency and survival threshold 0.70.
        assert!(spec_expert_is_ephemeral(false, 64, 0.69));
        assert!(!spec_expert_is_ephemeral(false, 64, 0.70));
        assert!(!spec_expert_is_ephemeral(false, 64, 1.00));
        assert!(!spec_expert_is_ephemeral(true, EXPERTS, 0.10));
        assert!(!spec_expert_is_ephemeral(false, EXPERTS, 0.10));

        // Partial-residency pool (64 slots: 48 Main + 16 Window): fill Main with hot Zipfian 0..48.
        let mut backing = vec![0u8; 64 * 64];
        let mut pool = LayerPool::new(64, 64, backing.as_mut_ptr());
        assert_eq!(pool.main_n, 48);
        assert_eq!(pool.window_slots(), 16);
        let io = IoQueue::new();
        let geom = LayerGeom {
            gate_w: W::Iq3S,
            down_w: W::Iq3S,
            gate_layout: ExpertLayout::Raw,
            down_layout: ExpertLayout::Raw,
            gate_bytes: 16,
            down_bytes: 16,
            record: 48,
            slot: 64,
            base_off: 0,
        };
        let mark_ready = |p: &LayerPool| {
            for st in p.state.iter() {
                if st.load(Acquire) == PENDING {
                    st.store(READY, Release);
                }
            }
        };
        let mut stamp = 1u64;
        for _ in 0..5 {
            for e in 0..48 {
                stamp += 1;
                pool.lookup(
                    e,
                    stamp,
                    stamp,
                    ReqClass::Demand,
                    false,
                    true,
                    -1,
                    &geom,
                    &io,
                );
            }
            mark_ready(&pool);
        }
        assert_eq!(pool.empty_main_slots(), 0);
        assert_eq!(pool.cnt[0], 5);

        // Simulate unconfirmed speculative lanes (surv = 0.45 < 0.70) missing on cold experts
        // 100..130 and hitting resident expert 0: ephemeral bypass must NEVER evict Main 0..48
        // and must NEVER increment pool.cnt[] for either missing or resident speculative touches!
        let eph = spec_expert_is_ephemeral(pool.all_warm, pool.n, 0.45);
        assert!(eph);
        for chunk in (100..130).step_by(8) {
            stamp += 1;
            pool.lookup(0, stamp, stamp, ReqClass::Demand, eph, !eph, -1, &geom, &io);
            for e in chunk..(chunk + 8).min(130) {
                pool.lookup(e, stamp, stamp, ReqClass::Demand, eph, !eph, -1, &geom, &io);
            }
            mark_ready(&pool);
        }
        for e in 0..48 {
            assert!(
                pool.is_resident(e),
                "speculative ephemeral miss evicted hot Main expert {e}"
            );
            assert_eq!(
                pool.cnt[e], 5,
                "speculative ephemeral touch polluted Main LFU count for expert {e}"
            );
        }
        for e in 100..130 {
            assert_eq!(
                pool.cnt[e], 0,
                "unconfirmed speculative miss incremented LFU count for cold expert {e}"
            );
        }

        // Confirmed anchor lane (surv = 1.0) still updates LFU normally.
        let eph_anchor = spec_expert_is_ephemeral(pool.all_warm, pool.n, 1.0);
        assert!(!eph_anchor);
        stamp += 1;
        pool.lookup(
            0,
            stamp,
            stamp,
            ReqClass::Demand,
            eph_anchor,
            !eph_anchor,
            -1,
            &geom,
            &io,
        );
        assert_eq!(pool.cnt[0], 6);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn collapse_advises_only_cpu_sidecar_records() {
        let mut pool = LayerPool::new(4096, 5, std::ptr::null_mut());
        pool.hot_n = 1;
        pool.main_n = 4;
        // Expert 0 in rpcmem, 1+2 contiguous in file, 3 absent, 4 in window.
        pool.map[..6].copy_from_slice(&[0, 3, 1, -1, 4, 2]);
        let mut records = Vec::new();
        pool.cpu_records(8192, &mut records);
        assert_eq!(records, [(12288, 8192), (28672, 4096)]);
    }

    #[test]
    fn layer_pool_warm_hint_ranking_and_prewarm_to_all_warm() {
        let slot_sz = 64usize;
        let hot_n = 4usize;
        let mut hot_slab = vec![0xAAu8; hot_n * slot_sz];
        let mut cpu_slab = vec![0xBBu8; (EXPERTS - hot_n) * slot_sz];
        let hb = HotBacking {
            slab_slot: 1,
            slab_off: 0,
            base: hot_slab.as_mut_ptr(),
        };
        let geom = LayerGeom {
            gate_w: W::Iq3S,
            down_w: W::Iq3S,
            gate_layout: ExpertLayout::Raw,
            down_layout: ExpertLayout::Raw,
            gate_bytes: 16,
            down_bytes: 16,
            record: 48,
            slot: slot_sz,
            base_off: 4096,
        };
        let mut pool =
            LayerPool::new_tiered(slot_sz, EXPERTS, cpu_slab.as_mut_ptr(), hot_n, Some(hb));

        // Seed LFU counts and verify top_lfu_experts ranks (cnt DESC, hot_score DESC, e ASC).
        pool.cnt[17] = 10;
        pool.cnt[5] = 40;
        pool.cnt[99] = 40;
        pool.hot_score[99] = 20;
        pool.hot_score[5] = 5;
        pool.cnt[200] = 25;
        assert_eq!(pool.top_lfu_experts(4), vec![99, 5, 200, 17]);
        assert_eq!(pool.top_lfu_experts(2), vec![99, 5]);

        // Reset into a fresh tiered pool and restore hot hints [99, 5, 200, 17] into [0..hot_n).
        let mut fresh =
            LayerPool::new_tiered(slot_sz, EXPERTS, cpu_slab.as_mut_ptr(), hot_n, Some(hb));
        let mut reqs = Vec::new();
        for &e in &[99usize, 5, 200, 17] {
            assert!(fresh.warm_enqueue_expert(e, true, true, -1, &geom, &mut reqs));
            assert!((fresh.map[e] as usize) < hot_n);
            assert!(fresh.cnt[e] >= 1);
        }
        assert_eq!(reqs.len(), 4);

        // Sequential cold-fill enqueues remaining 252 experts into CPU arena, pre-touching page 0.
        reqs.clear();
        for e in 0..EXPERTS {
            fresh.warm_enqueue_expert(e, false, false, -1, &geom, &mut reqs);
        }
        assert_eq!(reqs.len(), EXPERTS - 4);
        assert_eq!(
            cpu_slab[0], 0,
            "anonymous CPU slot page must be pre-touched"
        );
        assert!(!fresh.is_warm_complete());
        let monitor = ExpertMonitor::new(std::slice::from_ref(&fresh));
        assert_eq!(monitor.residency(), (0, 0, 1));
        for st in &fresh.state[..227] {
            st.store(READY, Release);
        }
        assert_eq!(monitor.residency(), (227, 0, 1));
        for st in &fresh.state[227..] {
            st.store(READY, Release);
        }
        assert!(fresh.is_warm_complete());
        assert_eq!(monitor.residency(), (256, 1, 1));
        assert!(fresh.all_warm);
        assert_eq!(fresh.warm_cursor, EXPERTS);
        fresh.release_cpu_pages();
        assert_eq!(monitor.residency(), (hot_n, 0, 1));
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn resident_sidecar_slots_are_private_and_reset_on_release() {
        use std::os::unix::fs::FileExt;
        let file = tempfile::tempfile().unwrap();
        let len = EXPERTS * 4096;
        file.set_len(len as u64).unwrap();
        file.write_all_at(&[73], (len - 4096) as u64).unwrap();
        let fd = OwnedFd::from(file.try_clone().unwrap());
        assert!(map_resident_sidecar(&fd, len - 4096).is_none());
        assert!(map_resident_sidecar(&fd, len + 4096).is_none());
        let arena = map_resident_sidecar(&fd, len).unwrap();
        let mut pool = LayerPool::new(4096, EXPERTS, arena.ptr);
        pool.publish_sidecar_slots();
        assert!(pool.is_warm_complete());
        for e in 0..EXPERTS {
            assert_eq!((pool.owner[e], pool.map[e]), (e as i32, e as i32));
        }
        // SAFETY: final slot is fully mapped and no worker has been started.
        unsafe {
            let last = pool.slot_ptr(EXPERTS - 1);
            assert_eq!(*last, 73);
            *last = 99;
        }
        let mut raw = [0];
        file.read_exact_at(&mut raw, (len - 4096) as u64).unwrap();
        assert_eq!(raw, [73]);
        pool.release_cpu_pages();
        assert!(!pool.is_warm_complete());
        assert!(pool.map.iter().all(|&slot| slot == -1));
    }

    pub(super) fn prewarm_fixture() -> Box<Qwen4Experts> {
        let slot_sz = 4096usize;
        let n_layers = 2usize;
        let total_bytes = n_layers * EXPERTS * slot_sz;
        let mut file = tempfile::tempfile().unwrap();
        let mut page = vec![0u8; slot_sz];
        for l in 0..n_layers {
            for e in 0..EXPERTS {
                page[0] = (l as u8).wrapping_mul(31).wrapping_add(e as u8);
                // Valid IQ4_XS block at the start of every synthetic record.
                page[1] = 0x20;
                page[8..136].fill(e as u8);
                std::io::Write::write_all(&mut file, &page).unwrap();
            }
        }
        let fd = unsafe { libc::dup(file.as_raw_fd()) };
        assert!(fd >= 0);
        let arena = Arena::new(total_bytes, false).unwrap();
        let mut geom = Vec::with_capacity(n_layers);
        let mut pools = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let base_off = (l * EXPERTS * slot_sz) as u64;
            geom.push(LayerGeom {
                gate_w: W::Iq3S,
                down_w: W::Iq3S,
                gate_layout: ExpertLayout::Raw,
                down_layout: ExpertLayout::Raw,
                gate_bytes: 1024,
                down_bytes: 1024,
                record: 3072,
                slot: slot_sz,
                base_off,
            });
            let cpu_base = unsafe { arena.ptr.add(l * EXPERTS * slot_sz) };
            pools.push(LayerPool::new(slot_sz, EXPERTS, cpu_base));
        }
        let io = Arc::new(IoQueue::new());
        let io_thread = io::spawn(
            Arc::clone(&io),
            IoConfig {
                qd: 32,
                prefetch_qd: 16,
                cpu: None,
            },
        );
        Box::new(Qwen4Experts {
            attn: Default::default(),
            stq: Default::default(),
            lowrank: None,
            geom,
            pools: UnsafeCell::new(pools),
            _arena: Some(arena),
            sidecar_fd: fd,
            io,
            io_thread: Some(io_thread),
            prewarm: Arc::new(PrewarmCtl::new()),
            prewarm_thread: None,
            sh: UnsafeCell::new(Shared {
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                metal_done: false,
                stamp: 1,
                dec_entries: Vec::new(),
                substitutes: Vec::new(),
                dec_order: [0, 1, 2, 3, 4, 5, 6, 7],
                dec_active: 0,
                dec_all_ready: false,
                dec_ids: Vec::new(),
                dec_xq: Vec::new(),
                t1_gate: Vec::new(),
                t1_up: Vec::new(),
                t1_aq: Vec::new(),
                b_xq: Vec::new(),
                b_buckets: (0..EXPERTS).map(|_| Vec::new()).collect(),
                b_first_seen: Vec::new(),
                b_resident: Vec::new(),
                b_missing: Vec::new(),
                b_experts: Vec::new(),
                b_pairs: (0..EXPERTS).map(|_| Vec::new()).collect(),
                lm_cpu: Vec::new(),
                lm_cuts: Vec::new(),
                b_work: Vec::new(),
                b_wave_entries: [Vec::new(), Vec::new()],
                b_wave_bounds: Vec::new(),
                b_n_waves: 0,
                b_grouped: false,
                b_global_hmx: 0,
                b_wave_stamp: [0, 0],
                b_bypass: false,
                b_w0_all_ready: false,
                b_next_idx: AtomicUsize::new(0),
                b_next_dn: AtomicUsize::new(0),
                b_claimed: (0..EXPERTS).map(|_| AtomicU8::new(0)).collect(),
                b_io_reqs: Vec::new(),
                fetched_layer: usize::MAX,
                fetched_nt: 0,
                fetched_stamp: 0,
                promote_tmp: Vec::new(),
                spec_prefetch: SpecPrefetcher::new(),
                b_prep_layer: usize::MAX,
                b_prep_nt: 0,
                b_skip_mask: Vec::new(),
                b_skip_scores: Vec::new(),
                b_skip_ranked: Vec::new(),
                b_skip_active: false,
                b_skip_zeroed: false,
                b_skip_gen: 0,
                b_layer_pos_off: [0; LAYERS],
                #[cfg(feature = "npu-prefill")]
                moe_waves: Vec::new(),
                #[cfg(feature = "npu-prefill")]
                npu_moe_staging: None,
                #[cfg(feature = "npu-prefill")]
                moe_gather_rows: false,
                #[cfg(feature = "npu-prefill")]
                moe_x_failed: AtomicBool::new(false),
                #[cfg(feature = "npu-prefill")]
                moe_w_caches: Mutex::new(Vec::new()),
                #[cfg(feature = "npu-prefill")]
                w4a8_hot: Mutex::new(Vec::new()),
                #[cfg(feature = "npu-prefill")]
                w4a8_host_bank: Mutex::new(None),
            }),
            #[cfg(feature = "npu-prefill")]
            layer_w4a8: [false; LAYERS],
            #[cfg(feature = "npu-prefill")]
            allow_routed_w4a8: AtomicBool::new(false),
            dec_verify_xq: UnsafeCell::new([[0u8; 8 * 292]; MAX_DECODE_TOKENS]),
            scratch: Vec::new(),
            barrier: SpinBarrier::default(),
            #[cfg(feature = "npu-prefill")]
            npu: None,
            verify_active_lanes: std::ptr::null_mut(),
            verify_drop_layer: std::ptr::null_mut(),
            route_forest: kernels_sys::forest::enabled(),
            verify_lane_surv: std::ptr::null(),
            verify_drop_enabled: std::ptr::null(),
            routes: RouteCapture::default(),
            verify_unique_experts_sum: AtomicU64::new(0),
            verify_unique_experts_layers: AtomicU64::new(0),
            quota_per_layer: EXPERTS,
            hot_slots_per_layer: 0,
            hot_tier_bytes: 0,
            total_sidecar_bytes: total_bytes as u64,
            cache_bytes: total_bytes,
        })
    }

    // mincore also counts unmapped clean file-cache pages. Read present PTEs
    // instead, so we measure the two mappings' contribution to process RSS.
    #[cfg(target_os = "linux")]
    fn mapped_bytes(ptr: *const u8, len: usize) -> usize {
        // SAFETY: sysconf has no pointer arguments.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        let mut entries = vec![0; len.div_ceil(page) * 8];
        File::open("/proc/self/pagemap")
            .unwrap()
            .read_exact_at(&mut entries, (ptr as usize / page * 8) as u64)
            .unwrap();
        entries
            .as_chunks::<8>()
            .0
            .iter()
            .filter(|b| u64::from_ne_bytes(**b) >> 63 != 0)
            .count()
            * page
    }

    #[test]
    fn stq_discovery_respects_resident_arena() {
        for (mode, full, override_key, expected) in [
            (None, true, "", false),
            (Some(""), true, "", false),
            (Some("auto"), true, "", false),
            (Some("auto"), false, "", true),
            (Some("auto"), true, "OXE_QWEN4_STQ_PATH", true),
            (None, true, "OXE_QWEN4_STQ_SIDECAR", true),
            (Some(" On "), true, "", true),
            (Some("on"), true, "OXE_QWEN4_STQ_PATH", true),
            (Some("off"), false, "", false),
            (Some(" OFF "), true, "OXE_QWEN4_STQ_PATH", false),
            (Some("off"), false, "OXE_QWEN4_STQ_SIDECAR", false),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let model = dir.path().join("model.gguf");
            let mut exp = prewarm_fixture();
            drop(exp.pause_for_resident_prefill().unwrap());
            assert_eq!(exp.warm_progress(), (2, 2));
            if !full {
                exp.quota_per_layer = EXPERTS - 1;
            }
            exp.stq = crate::stq::Sidecar::test_pack(&model, |key| match key {
                "OXE_QWEN4_STQ" => mode.map(Into::into),
                k if k == override_key => Some(dir.path().join("custom.oxstq").into_os_string()),
                _ => None,
            });
            exp.prepare_stq(false).unwrap();
            assert!(!exp.stq.loaded());
            assert_eq!(exp.warm_progress(), (2, 2));
            exp.prepare_stq(true).unwrap();
            assert_eq!(exp.stq.loaded(), expected, "{mode:?} {full} {override_key}");
            let warm = if expected { 0 } else { 2 };
            assert_eq!(exp.warm_progress(), (warm, 2));
            exp.set_stq_decode(true);
            assert_eq!(exp.stq.active(), expected);
            assert_eq!(exp.warm_progress(), (warm, 2));
            exp.set_stq_decode(false);
            if !full && expected {
                // A validated bank alone must not authorize re-entry.
                exp.quota_per_layer = EXPERTS;
                drop(exp.pause_for_resident_prefill().unwrap());
                exp.set_stq_decode(true);
                assert!(!exp.stq.active());
                assert_eq!(exp.warm_progress(), (2, 2));
            }
        }
    }

    #[test]
    fn titan_graph_skips_native_io_and_restores_strict_records() {
        let dir = tempfile::tempdir().unwrap();
        let mut exp = prewarm_fixture();
        let snapshot = |exp: &Qwen4Experts| {
            drop(exp.pause_for_resident_prefill().unwrap());
            // SAFETY: fixture has no concurrent warm worker. Compare each
            // strict record by expert ID regardless of its assigned slot.
            unsafe {
                (&*exp.pools.get())
                    .iter()
                    .flat_map(|pool| {
                        pool.map.iter().flat_map(|&slot| {
                            assert!(slot >= 0);
                            std::slice::from_raw_parts(pool.slot_ptr(slot as usize), pool.slot)
                        })
                    })
                    .copied()
                    .collect::<Vec<_>>()
            }
        };
        exp.io.set_trace(true);
        let strict = snapshot(&exp);
        assert!(!exp.io.take_stamps().is_empty());
        exp.stq = crate::oxq2h_store::tests::titan_fixture(&dir.path().join("mini.gguf"));
        exp.stq.stream_r4 = true;
        Qwen4Experts::start_background_prewarm(&mut exp);
        assert!(exp.prewarm_thread.is_none());
        assert_eq!(exp.apply_warm_hint_list(&[(0, 1)]), 0);
        exp.activate_oxq2h().unwrap();
        let ud = (&*exp as *const Qwen4Experts).cast_mut().cast();
        for m in (1..=8).chain([129]) {
            let ids = vec![0; m * TOP_K];
            let input: Vec<_> = (0..m * 256).map(|i| (i % 17) as f32 / 17.).collect();
            let mut out = vec![f32::NAN; m * TOP_K * 256];
            let mut call = FgExpertCall {
                kind: FG_EXP_FETCH,
                il: 0,
                ith: 0,
                nth: 1,
                n_tokens: m as i32,
                ids: ids.as_ptr(),
                ids_nb1: TOP_K * 4,
                src: input.as_ptr(),
                src_nb1: 1024,
                src_nb2: 1024,
                dst: out.as_mut_ptr(),
                dst_nb1: 1024,
                dst_nb2: TOP_K * 1024,
                router: std::ptr::null(),
            };
            // SAFETY: the mini pack has width 256 and every slot is disjoint.
            unsafe {
                expert_cb(&call, ud);
                call.kind = FG_EXP_BATCH;
                expert_cb(&call, ud);
            }
            assert!(out.iter().all(|v| v.is_finite()));
        }
        assert!(exp.io.take_stamps().is_empty());
        #[cfg(target_os = "linux")]
        {
            let arena = exp._arena.as_ref().unwrap();
            assert_eq!(mapped_bytes(arena.ptr, arena.len), 0);
        }
        exp.set_stq_decode(false);
        assert_eq!(snapshot(&exp), strict);
        assert!(!exp.io.take_stamps().is_empty());
    }

    #[test]
    fn stq_and_strict_prefill_share_one_resident_budget() {
        let mut exp = prewarm_fixture();
        // SAFETY: no background worker or graph is running. Copy every
        // record in expert order, independent of the slot allocation order.
        let snapshot = |exp: &Qwen4Experts| unsafe {
            let mut bytes = Vec::new();
            for pool in &*exp.pools.get() {
                for &slot in &pool.map {
                    if slot >= 0 {
                        assert_eq!(pool.state[slot as usize].load(Acquire), READY);
                        bytes.extend_from_slice(std::slice::from_raw_parts(
                            pool.slot_ptr(slot as usize),
                            pool.slot,
                        ));
                    }
                }
            }
            bytes
        };
        drop(exp.pause_for_resident_prefill().unwrap());
        let strict = snapshot(&exp);
        assert_eq!(strict.len(), exp.cache_bytes);
        // Portable IQ4_XS reference on hosts without the Arm graph kernels.
        let project = |records: &[u8]| {
            records
                .chunks_exact(exp.geom[0].slot)
                .map(|record| {
                    let mut row = [0f32; 256];
                    crate::stq::expand(23, &record[..136], &mut row).unwrap();
                    row.iter()
                        .enumerate()
                        .map(|(i, w)| w * (i + 1) as f32)
                        .sum::<f32>()
                        .to_bits()
                })
                .collect::<Vec<_>>()
        };
        let baseline = project(&strict);
        assert!(baseline.iter().any(|&bits| bits != 0));
        exp.prepare_stq(false).unwrap();
        exp.set_stq_decode(true); // No sidecar.
        assert_eq!(snapshot(&exp), strict);
        exp.stq = crate::stq::Sidecar::test_bank(|| exp.release_cpu_arena(true));
        assert!(snapshot(&exp).is_empty());

        #[cfg(target_os = "linux")]
        let check_rss = |fast: bool| {
            let arena = exp._arena.as_ref().unwrap();
            let map = exp.stq.test_mapping();
            let native = mapped_bytes(arena.ptr, arena.len);
            let stq = mapped_bytes(map.as_ptr(), map.len());
            eprintln!("strict={native} STQ={stq} bytes");
            // SAFETY: sysconf takes no pointers.
            let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
            let sidecar_budget = map.len().next_multiple_of(page);
            assert!(native + stq <= arena.len.max(sidecar_budget));
            if fast {
                assert_eq!(native, 0);
                assert_eq!(stq, sidecar_budget);
            } else {
                assert_eq!(native, exp.cache_bytes);
                assert_eq!(stq, 0);
            }
        };
        for _ in 0..2 {
            // A strict prompt or copy probe can refill the entire arena.
            drop(exp.pause_for_resident_prefill().unwrap());
            assert_eq!(snapshot(&exp), strict);
            #[cfg(target_os = "linux")]
            check_rss(false);
            exp.set_stq_decode(true);
            assert!(exp.stq.active());
            assert!(snapshot(&exp).is_empty());
            assert_eq!(exp.warm_step(16), WarmStepStatus::Yielded);
            assert_eq!(exp.apply_warm_hint_list(&[(0, 7)]), 0);
            drop(exp.pause_for_resident_prefill().unwrap());
            let x = vec![1f32; N_EMBD];
            let mut y = vec![123f32; TOP_K * N_EMBD];
            let ids = [0, 1, 0, 1, 0, 1, 0, 1];
            let call = FgExpertCall {
                kind: FG_EXP_BATCH,
                il: 0,
                ith: 0,
                nth: 1,
                n_tokens: 1,
                ids: ids.as_ptr(),
                ids_nb1: TOP_K * 4,
                src: x.as_ptr(),
                src_nb1: N_EMBD * 4,
                src_nb2: N_EMBD * 4,
                dst: y.as_mut_ptr(),
                dst_nb1: N_EMBD * 4,
                dst_nb2: TOP_K * N_EMBD * 4,
                router: std::ptr::null(),
            };
            // SAFETY: one token with eight valid IDs and disjoint output rows.
            assert!(unsafe { exp.stq.dispatch(&call) });
            assert!(y.iter().all(|&v| v == 0.0));
            assert!(snapshot(&exp).is_empty());
            #[cfg(target_os = "linux")]
            check_rss(true);
            exp.set_stq_decode(false);
            assert!(!exp.stq.active());
            drop(exp.pause_for_resident_prefill().unwrap());
            let restored = snapshot(&exp);
            assert_eq!(project(&restored), baseline);
            assert_eq!(restored, strict);
            #[cfg(target_os = "linux")]
            check_rss(false);
        }
    }

    #[test]
    #[expect(clippy::needless_range_loop)]
    fn qwen4_experts_warm_step_preempts_on_busy_and_completes() {
        let mut exp = prewarm_fixture();
        let n_layers = exp.geom.len();
        // 1. Preemption check: holding `pause_prewarm()` forces immediate Yielded.
        {
            let _busy = exp.pause_prewarm();
            // Returning from an inner graph call cannot release the request.
            drop(exp.prewarm.pause());
            assert_eq!(exp.warm_step(16), WarmStepStatus::Yielded);
        }

        // 2. Apply hot-set warm hint, then drive warm_step() until all layers reach all_warm.
        let queued = exp.apply_warm_hint_list(&[(0, 42), (1, 7), (0, 13)]);
        assert_eq!(queued, 3);
        // Force arrival between the first publication and full readiness.
        // Start the real worker under the request pause so it cannot win the race.
        assert!(matches!(exp.warm_step(16), WarmStepStatus::Issued(16)));
        assert_eq!(exp.warm_progress(), (0, n_layers));
        let paused = exp.pause_prewarm();
        Qwen4Experts::start_background_prewarm(&mut exp);
        assert!(exp.prewarm_thread.is_some());
        drop(paused);
        let request = exp.pause_for_resident_prefill().unwrap();
        assert_eq!(exp.warm_progress(), (n_layers, n_layers));
        assert_eq!(exp.warm_step(16), WarmStepStatus::Yielded);
        drop(request);
        // 3. Verify warm_hint_list() reports seeded hot LFU experts and loaded bytes match sidecar!
        let hints = exp.warm_hint_list();
        assert!(hints.contains(&(0, 42)));
        assert!(hints.contains(&(1, 7)));
        assert!(hints.contains(&(0, 13)));
        unsafe {
            let pools = &*exp.pools.get();
            for l in 0..n_layers {
                assert!(pools[l].all_warm);
                for e in 0..EXPERTS {
                    let s = pools[l].map[e] as usize;
                    let got = *pools[l].slot_ptr(s);
                    let want = (l as u8).wrapping_mul(31).wrapping_add(e as u8);
                    assert_eq!(got, want, "corrupt prewarm byte at layer {l} expert {e}");
                }
            }
        }

        // Idle eviction parks the worker with done=true, but a new request
        // must still reestablish residency without waiting on that worker.
        exp.release_pages();
        assert_eq!(exp.warm_progress(), (0, n_layers));
        let request = exp.pause_for_resident_prefill().unwrap();
        assert_eq!(exp.warm_progress(), (n_layers, n_layers));

        drop(request);
        drop(exp);
    }
}

#[cfg(test)]
mod placement_tests {
    use super::*;
    #[test]
    fn override_cannot_escape_affinity_or_pin_on_compute() {
        let mut t = io::IoTuning::parse("cpus=0,2,4;sqpoll=3;spins=17").unwrap();
        place_io_override(&mut t, &[2, 3, 4, 5], &[2, 3]);
        assert_eq!(t.cpus, [4]);
        assert_eq!(t.sqpoll_cpus, [4]);
        assert_eq!(t.idle_spins, 17);
        place_io_override(&mut t, &[2, 3], &[2, 3]);
        assert!(t.cpus.is_empty());
        assert!(!t.sqpoll);
        assert_eq!(t.idle_spins, 0);
    }

    #[test]
    fn disjoint_executor_and_io_obey_affinity_and_worker_cap() {
        let root = tempfile::tempdir().unwrap();
        for (allowed, width, expected_io) in [
            ((0..12).collect::<Vec<_>>(), 8, vec![8, 9, 10, 11]),
            ((0..8).collect(), 6, vec![6, 7]),
            ((0..4).collect(), 3, vec![3]),
            ((0..4).collect(), 4, vec![]),
            (vec![2, 3, 4, 5], 2, vec![4, 5]),
            (vec![2, 7, 12, 31], 3, vec![31]),
            (vec![2, 7, 12, 31], 8, vec![]),
            ((0..18).collect(), 8, vec![8, 9, 10, 11]),
            (vec![7], 1, vec![]),
        ] {
            let compute = crate::graph::executor_cpus(root.path(), &allowed, width);
            assert_eq!(compute, allowed[..width.min(allowed.len())]);
            let spare = expert_io_cpus(&allowed, &compute);
            assert_eq!(spare, expected_io);
            assert!(spare
                .iter()
                .all(|c| allowed.contains(c) && !compute.contains(c)));
            for resident in [false, true] {
                let mut t = io::IoTuning {
                    sqpoll: true,
                    ..Default::default()
                };
                place_expert_io(&mut t, spare.clone(), resident);
                assert_eq!(t.workers(), spare.len().max(1));
                assert_eq!(t.cpus, spare);
                if resident || spare.len() <= 1 {
                    assert_eq!(t.idle_spins, 0);
                    assert!(!t.sqpoll);
                } else {
                    assert_eq!(t.sqpoll_cpus, spare);
                }
            }
        }
    }

    #[test]
    fn cluster_stride_spans_all_clusters_with_disjoint_io_complement() {
        let root = tempfile::tempdir().unwrap();
        let allowed: Vec<_> = (0..12).collect();
        for id in &allowed {
            let dir = root.path().join(format!("cpu{id}/cache/index2"));
            std::fs::create_dir_all(&dir).unwrap();
            let first = id / 4 * 4;
            std::fs::write(
                dir.join("shared_cpu_list"),
                format!("{first}-{}", first + 3),
            )
            .unwrap();
        }
        // 12-core 3x4 clusters: compute spans all 3 clusters (full 36 MiB L2),
        // and spare I/O gets the exact disjoint complement.
        let compute = crate::graph::executor_cpus_with_stride(root.path(), &allowed, 8, true);
        assert_eq!(compute, [0, 4, 8, 1, 5, 9, 2, 6]);
        let spare = expert_io_cpus(&allowed, &compute);
        assert_eq!(spare, [3, 7, 10, 11]);
        assert!(spare
            .iter()
            .all(|c| allowed.contains(c) && !compute.contains(c)));

        // Disabling stride restores contiguous linear reservation.
        let linear = crate::graph::executor_cpus_with_stride(root.path(), &allowed, 8, false);
        assert_eq!(linear, [0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(expert_io_cpus(&allowed, &linear), [8, 9, 10, 11]);

        // 8-core 2x4 clusters: 6 compute across both clusters, 2 disjoint I/O.
        let root8 = tempfile::tempdir().unwrap();
        let allowed8: Vec<_> = (0..8).collect();
        for id in &allowed8 {
            let dir = root8.path().join(format!("cpu{id}/cache/index2"));
            std::fs::create_dir_all(&dir).unwrap();
            let first = id / 4 * 4;
            std::fs::write(
                dir.join("shared_cpu_list"),
                format!("{first}-{}", first + 3),
            )
            .unwrap();
        }
        let compute8 = crate::graph::executor_cpus_with_stride(root8.path(), &allowed8, 6, true);
        assert_eq!(compute8, [0, 4, 1, 5, 2, 6]);
        assert_eq!(expert_io_cpus(&allowed8, &compute8), [3, 7]);

        // Hybrid padding keeps Prime cores first and strides only the remainder.
        let hybrid = tempfile::tempdir().unwrap();
        for id in &allowed {
            let cdir = hybrid.path().join(format!("cpu{id}"));
            let dir = cdir.join("cache/index2");
            std::fs::create_dir_all(&dir).unwrap();
            let first = id / 4 * 4;
            std::fs::write(
                dir.join("shared_cpu_list"),
                format!("{first}-{}", first + 3),
            )
            .unwrap();
            let cap = if (4..8).contains(id) {
                "1024\n"
            } else {
                "512\n"
            };
            std::fs::write(cdir.join("cpu_capacity"), cap).unwrap();
        }
        let compute_h = crate::graph::executor_cpus_with_stride(hybrid.path(), &allowed, 6, true);
        assert_eq!(compute_h, [4, 5, 6, 7, 0, 8]);
        assert_eq!(expert_io_cpus(&allowed, &compute_h), [1, 2, 3, 9]);
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    #[test]
    fn sampled_shard_and_manifest_reject_same_size_replacements() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sidecar");
        let f = File::create_new(&path).unwrap();
        let size = 4u64 << 30; // sparse, only four pages are written
        f.set_len(size).unwrap();
        let modified = f.metadata().unwrap().modified().unwrap();
        let start = Instant::now();
        let old = shard_sample(&f, 8192).unwrap();
        eprintln!("4 GiB sparse shard sample took {:?}", start.elapsed());
        std::fs::write(manifest_path(&path), old.to_string()).unwrap();
        assert!(checked_sidecar(&path, &old, size).is_some());
        for offset in [0, 8192, size / 2 + 4096, size - 1] {
            f.write_all_at(&[1], offset).unwrap();
            f.set_modified(modified).unwrap();
            let new = shard_sample(&f, 8192).unwrap();
            assert_eq!(new["mtime"], old["mtime"]);
            assert!(checked_sidecar(&path, &new, size).is_none());
            f.write_all_at(&[0], offset).unwrap();
        }
    }

    #[test]
    fn concurrent_sidecar_builders_reuse_one_publication() {
        use std::os::unix::fs::MetadataExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sidecar");
        // Empty geometry exercises the real publication path without model files.
        let weights = gguf::qwen4::Weights {
            files: vec![],
            tensors: vec![],
            mtp_tensors: vec![],
            resident_bytes: 0,
            multipliers: [0; 3],
            offsets: [0; 16],
            vocab: [0; 16],
            eos: 0,
        };
        let want = build_manifest(&weights, &[], 0).unwrap();
        let barrier = std::sync::Barrier::new(2);
        let build = || {
            barrier.wait();
            let fd = build_sidecar(&weights, &[], 0, &path, &want).unwrap();
            File::from(fd).metadata().unwrap().ino()
        };
        std::thread::scope(|scope| {
            let other = scope.spawn(build);
            let ino = build();
            assert_eq!(other.join().unwrap(), ino);
        });
        assert!(checked_sidecar(&path, &want, 0).is_some());
    }

    #[test]
    fn existing_sidecars_need_no_free_disk_space() {
        let model = std::path::Path::new("model.gguf");
        let local = model.with_file_name("model.experts-r4.bin");
        assert_eq!(
            super::sidecar_path_for(model, u64::MAX, |p| (p == local).then_some(())).unwrap(),
            (local.clone(), Some(()))
        );
        let (cached, reuse) =
            super::sidecar_path_for(model, u64::MAX, |p| (p != local).then_some(())).unwrap();
        assert!(reuse.is_some());
        assert!(cached.ends_with("oxe/qwen4-r4/model.experts-r4.bin"));
    }

    use super::*;

    #[test]
    fn prefill_scratch_tracks_activation_bytes_across_layers() {
        let mut ts = ThreadScratch::default();
        for (rows, w) in [(45, W::Q2_0), (44, W::Q2K), (46, W::Q2_0), (46, W::Q3K)] {
            let stride = w.act().unwrap().bytes(FF_EXP);
            ts.ensure_rows(rows, stride);
            assert!(ts.aq.len() >= rows * stride);
            assert!(ts.gate_up.len() >= rows * 2 * FF_EXP);
        }
    }

    #[test]
    fn ssd_width_tracks_cold_bytes() {
        let cap = Qwen4Experts::streaming_cap;
        assert!(cap(86, 900 << 10) > cap(86, 1800 << 10));
        assert!(cap(170, 900 << 10) > cap(86, 900 << 10));
        assert_eq!(cap(255, 900 << 10), MAX_DECODE_TOKENS);
        assert!(cap(32, 900 << 10) > 32 / TOP_K);
    }

    fn unpack_activation(w: W, a: &[u8]) -> Vec<f32> {
        if w == W::Q2_0 {
            let mut out = vec![0.; a.len() / 34 * 32];
            kernels_sys::dequantize_row(kernels_sys::QType::Q8_0, a, &mut out);
            out
        } else {
            a.as_chunks::<292>()
                .0
                .iter()
                .flat_map(|b| {
                    let d = f32::from_le_bytes(b[..4].try_into().unwrap());
                    b[4..260].iter().map(move |&x| d * x as i8 as f32)
                })
                .collect()
        }
    }

    fn assert_fp32(w: W, x: &[f32], a: &[f32], actual: f32) {
        let (dot, norm) = x.iter().zip(a).fold((0f32, 0f32), |(s, n), (x, y)| {
            (s + x * y, n + (x * y).abs())
        });
        assert!(
            (dot - actual).abs() <= 1e-5 * norm.max(1.),
            "{w:?} expected {dot}, got {actual}, norm {norm}"
        );
    }

    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    #[test]
    fn routed_q2_0_matches_ordered_scalar_fold() {
        let mut seed = 904u32;
        let mut byte = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        // Normal binary16 scales with varied mantissas so splitting an
        // FMADD into two roundings is observable.
        let scale = |b: &[u8]| {
            let bits = u16::from_le_bytes([b[0], b[1]]);
            let magnitude = f32::from(1024 + (bits & 1023)) / 8192.0;
            if bits & 0x8000 == 0 {
                magnitude
            } else {
                -magnitude
            }
        };
        const ROWS: usize = 11;
        for k in [64, 192, 512, 640, 2048] {
            let stride = W::Q2_0.row_bytes(k);
            let mut blocks = |count, size| {
                let mut bytes: Vec<_> = (0..count * size).map(|_| byte()).collect();
                for b in bytes.chunks_exact_mut(size) {
                    b[1] = (b[1] & 0x83) | 0x30;
                }
                bytes
            };
            let raw = blocks(ROWS * (k / 64), 18);
            let acts: Vec<_> = (0..25).map(|_| blocks(k / 32, 34)).collect();
            let inputs: Vec<_> = acts.iter().map(|a| a.as_ptr()).collect();
            let mut expected = [[0f32; ROWS]; 25];
            for (lane, act) in acts.iter().enumerate() {
                for (row, weights) in raw.chunks_exact(stride).enumerate() {
                    let mut sum = 0f32;
                    for (w, a) in weights
                        .as_chunks::<18>()
                        .0
                        .iter()
                        .zip(act.as_chunks::<68>().0)
                    {
                        for (h, y) in a.as_chunks::<34>().0.iter().enumerate() {
                            let mut dot = 0i32;
                            for i in 0..32 {
                                let code = (w[2 + h * 8 + i / 4] >> (2 * (i % 4))) & 3;
                                dot += (i32::from(code) - 1) * i32::from(y[2 + i] as i8);
                            }
                            sum = (scale(w) * scale(y)).mul_add(dot as f32, sum);
                        }
                    }
                    expected[lane][row] = sum;
                }
            }
            for lanes in 1..=25 {
                let mut actual = [[f32::NAN; ROWS]; 25];
                let outs: Vec<_> = actual[..lanes].iter_mut().map(|a| a.as_mut_ptr()).collect();
                // SAFETY: complete native rows, one full Q8_0 activation
                // per lane and disjoint ROWS-element output buffers.
                unsafe {
                    Qwen4Experts::q2_rows(W::Q2_0, k, raw.as_ptr(), ROWS, &inputs[..lanes], &outs);
                }
                for lane in 0..lanes {
                    assert_eq!(
                        actual[lane].map(f32::to_bits),
                        expected[lane].map(f32::to_bits),
                        "k={k} lanes={lanes} lane={lane}"
                    );
                }
            }
        }
    }

    #[test]
    fn two_bit_rows_match_fp32_and_singletons() {
        for w in [W::Q2K, W::Q2_0] {
            for k in [512, 2048] {
                let (q, bb) = w.block();
                let mut raw: Vec<_> = (0..3 * w.row_bytes(k))
                    .map(|i| (i * 73 + i / 17 + 5) as u8)
                    .collect();
                let mut x = Vec::new();
                for block in raw.chunks_exact_mut(bb) {
                    if w == W::Q2K {
                        block[80..].copy_from_slice(&[0, 0x34, 0, 0x30]);
                        for i in 0..q {
                            let sc = block[i / 16];
                            let code = block[16 + i / 128 * 32 + i % 32] >> (2 * (i / 32 % 4)) & 3;
                            x.push(
                                0.25 * (sc & 15) as f32 * code as f32 - 0.125 * (sc >> 4) as f32,
                            );
                        }
                    } else {
                        block[..2].copy_from_slice(&[0, 0xb4]);
                        for i in 0..q {
                            x.push(-0.25 * (((block[2 + i / 4] >> (2 * (i % 4))) & 3) as f32 - 1.));
                        }
                    }
                }
                let at = w.act().unwrap();
                let mut acts = vec![vec![0; at.bytes(k)]; 25];
                let mut refs = [[0f32; 3]; 25];
                for (t, a) in acts.iter_mut().enumerate() {
                    let src: Vec<_> = (0..k)
                        .map(|i| ((i * 37 + 11 * t + i / 31) % 257) as f32 - 123.)
                        .collect();
                    kernels_sys::quantize_act(at, &src, a);
                    let y = unpack_activation(w, a);
                    // SAFETY: three complete native rows and one matching activation.
                    unsafe {
                        Qwen4Experts::matvec_r4_or_dot(
                            w,
                            ExpertLayout::Raw,
                            k,
                            raw.as_ptr(),
                            0,
                            3,
                            a.as_ptr(),
                            refs[t].as_mut_ptr(),
                        );
                    }
                    for (row, &v) in x.chunks_exact(k).zip(&refs[t]) {
                        assert_fp32(w, row, &y, v);
                    }
                }
                let inputs: Vec<_> = acts.iter().map(|a| a.as_ptr()).collect();
                for width in 1..=25 {
                    let mut actual = [[f32::NAN; 3]; 25];
                    let outs: Vec<_> = actual[..width].iter_mut().map(|v| v.as_mut_ptr()).collect();
                    // SAFETY: same full rows, disjoint three-float destinations.
                    unsafe {
                        Qwen4Experts::matvec_chunk_lanes(
                            w,
                            ExpertLayout::Raw,
                            k,
                            raw.as_ptr(),
                            0,
                            3,
                            &inputs[..width],
                            &outs,
                        );
                    }
                    for lane in 0..width {
                        assert_eq!(
                            refs[lane].map(f32::to_bits),
                            actual[lane].map(f32::to_bits),
                            "{w:?} k={k} width={width} lane={lane}"
                        );
                    }
                }
            }
        }
    }

    /// Model-free verification that `Repack8x8` (`Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`) expert paths in
    /// `Qwen4Experts` (`matvec_r4_or_dot` on row chunks and `matmul_expert` across `np = 1..=25`
    /// covering `gemv_raw`, `gemv_lanes_raw`, and `mmid_tile_raw`) are bitwise identical to
    /// `kernels_sys::gemv_raw` on every output element.
    #[test]
    fn repack8x8_expert_paths_match_gemv_bitwise() {
        let mut seed = 0x517c_c1b7_2722_0a95u64;
        let next_u64 = |s: &mut u64| {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *s
        };
        let next_f32 = |s: &mut u64| ((next_u64(s) >> 40) as f32) * (2.0 / 16_777_216.0) - 1.0;

        for (w, qt) in [
            (W::Q3K, kernels_sys::QType::Q3K),
            (W::Q4K, kernels_sys::QType::Q4K),
            (W::Q5K, kernels_sys::QType::Q5K),
            (W::Q6K, kernels_sys::QType::Q6K),
        ] {
            let layout = ExpertLayout::for_weight(w);
            assert_eq!(layout, ExpertLayout::Repack8x8(qt));

            for (k, rows, chunk) in [(512usize, 128usize, 64usize), (2048usize, 64usize, 32usize)] {
                let rb = w.row_bytes(k);
                assert_eq!(rb, qt.row_bytes(k));
                let nbytes = rows * rb;
                let mut raw = vec![0u8; nbytes];
                for b in &mut raw {
                    *b = (next_u64(&mut seed) >> 56) as u8;
                }
                // Make fp16 block scales valid finite small values (avoid NaN/Inf in random bits).
                let nb = k / 256;
                let bb = qt.block_bytes();
                for r in 0..rows {
                    for b in 0..nb {
                        let off = r * rb + b * bb;
                        let d_off = match qt {
                            kernels_sys::QType::Q3K => off + bb - 2,
                            kernels_sys::QType::Q4K | kernels_sys::QType::Q5K => off,
                            kernels_sys::QType::Q6K => off + bb - 2,
                            _ => unreachable!(),
                        };
                        // fp16 0x3400 = 0.25
                        raw[d_off] = 0x00;
                        raw[d_off + 1] = 0x34;
                        if matches!(qt, kernels_sys::QType::Q4K | kernels_sys::QType::Q5K) {
                            raw[d_off + 2] = 0x00;
                            raw[d_off + 3] = 0x30; // dmin = 0.125
                        }
                    }
                }
                let mut repacked = vec![0u8; nbytes];
                kernels_sys::repack(qt, &raw, &mut repacked, rows, k);

                let act_rb = kernels_sys::ActType::Q8K.bytes(k);
                let max_np = 25usize;
                let mut acts = vec![0u8; max_np * act_rb];
                let mut x_f32 = vec![0f32; k];
                for t in 0..max_np {
                    for v in &mut x_f32 {
                        *v = next_f32(&mut seed);
                    }
                    unsafe {
                        kernels_sys::quantize_row_raw(
                            kernels_sys::ActType::Q8K,
                            x_f32.as_ptr(),
                            acts[t * act_rb..].as_mut_ptr(),
                            k,
                        );
                    }
                }

                // Reference per-token GEMV
                let mut refs = vec![vec![0f32; rows]; max_np];
                for t in 0..max_np {
                    unsafe {
                        kernels_sys::gemv_raw(
                            qt,
                            k,
                            refs[t].as_mut_ptr(),
                            repacked.as_ptr(),
                            acts[t * act_rb..].as_ptr(),
                            rows,
                        );
                    }
                    let a = unpack_activation(w, &acts[t * act_rb..(t + 1) * act_rb]);
                    let mut x = vec![0f32; k];
                    for (row, &v) in raw.chunks_exact(rb).zip(&refs[t]) {
                        kernels_sys::dequantize_row(qt, row, &mut x);
                        assert_fp32(w, &x, &a, v);
                    }
                    assert!(refs[t].iter().all(|v| v.is_finite()));
                }

                // Check chunked matvec_r4_or_dot
                let mut chunked = vec![0f32; rows];
                for r0 in (0..rows).step_by(chunk) {
                    unsafe {
                        Qwen4Experts::matvec_r4_or_dot(
                            w,
                            layout,
                            k,
                            repacked.as_ptr(),
                            r0,
                            chunk,
                            acts.as_ptr(),
                            chunked[r0..].as_mut_ptr(),
                        );
                    }
                }
                assert_eq!(
                    chunked.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    refs[0].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "chunked matvec mismatch for {w:?} k={k} rows={rows}"
                );

                // Check matmul_expert across np = 1, 2, 3, 4 (gemv_lanes), 5, 16, 19 (mmid_tile)
                let mut xc = Vec::new();
                let mut xd = Vec::new();
                let mut pf_scratch = Vec::new();
                let mut sp = Vec::new();
                for np in 1..=max_np {
                    let mut outs = vec![vec![0f32; rows]; np];
                    let act_ptrs: Vec<*const u8> =
                        (0..np).map(|t| acts[t * act_rb..].as_ptr()).collect();
                    let mut out_ptrs: Vec<*mut f32> =
                        outs.iter_mut().map(|v| v.as_mut_ptr()).collect();
                    unsafe {
                        Qwen4Experts::matmul_expert(
                            w,
                            layout,
                            k,
                            rows,
                            repacked.as_ptr(),
                            &act_ptrs,
                            &out_ptrs,
                            &mut xc,
                            &mut xd,
                            &mut pf_scratch,
                            &mut sp,
                        );
                    }
                    let _ = &mut out_ptrs;
                    for t in 0..np {
                        assert_eq!(
                            outs[t].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            refs[t].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            "matmul_expert mismatch for {w:?} k={k} rows={rows} np={np} t={t}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn layer_pool_wtinylfu_and_prefill_bypass() {
        let mut backing = vec![0u8; 64 * 64];
        let mut pool = LayerPool::new(64, 64, backing.as_mut_ptr());
        assert_eq!(pool.window_slots(), 16);
        assert_eq!(pool.main_n, 48);
        let io = IoQueue::new();
        let geom = LayerGeom {
            gate_w: W::Q4K,
            down_w: W::Q5K,
            gate_layout: ExpertLayout::Raw,
            down_layout: ExpertLayout::Raw,
            gate_bytes: 16,
            down_bytes: 16,
            record: 48,
            slot: 64,
            base_off: 0,
        };
        let mark_all_ready = |p: &LayerPool| {
            for st in p.state.iter() {
                if st.load(Acquire) == PENDING {
                    st.store(READY, Release);
                }
            }
        };
        // Populate Main (48 slots) with hot experts 0..48 (cnt = 5 each)
        let mut stamp = 1u64;
        for _ in 0..5 {
            stamp += 1;
            for e in 0..48 {
                pool.lookup(
                    e,
                    stamp,
                    stamp,
                    ReqClass::Demand,
                    false,
                    true,
                    -1,
                    &geom,
                    &io,
                );
            }
            mark_all_ready(&pool);
        }
        assert_eq!(pool.empty_main_slots(), 0);
        // 1. Prefill bypass: touch cold experts 100..160 in 8-expert waves; NONE of 0..48 may be evicted!
        for chunk in (100..160).step_by(8) {
            stamp += 1;
            for e in chunk..(chunk + 8).min(160) {
                pool.lookup(
                    e,
                    stamp,
                    stamp,
                    ReqClass::Demand,
                    true,
                    false,
                    -1,
                    &geom,
                    &io,
                );
            }
            mark_all_ready(&pool);
        }
        for e in 0..48 {
            assert!(
                pool.is_resident(e),
                "prefill bypass must not evict hot Main expert {e}"
            );
        }
        // 2. Decode W-TinyLFU: a 1-hit wonder (e = 200, cnt = 1) must land in Window, not evict Main (cnt = 5)
        stamp += 1;
        pool.lookup(
            200,
            stamp,
            stamp,
            ReqClass::Demand,
            false,
            true,
            -1,
            &geom,
            &io,
        );
        mark_all_ready(&pool);
        for e in 0..48 {
            assert!(
                pool.is_resident(e),
                "1-hit wonder must not evict hot Main expert {e}"
            );
        }
        assert!(pool.map[200] as usize >= pool.main_n);

        // 25 overlapping router rows fit even when 25 * TOP_K does not.
        pool.protect_verify(stamp + 1, (0..25 * TOP_K).map(|i| i % 63));
        pool.lookup(
            201,
            stamp + 1,
            stamp + 1,
            ReqClass::Demand,
            false,
            true,
            -1,
            &geom,
            &io,
        );
        mark_all_ready(&pool);
        assert!((0..48).all(|e| pool.is_resident(e)));
        let pins = pool.stamp.clone();
        pool.protect_verify(stamp + 2, 0..65);
        assert_eq!(pool.stamp, pins);

        // A verify miss should displace an unused prewarmed expert before
        // recycling the window. Protect the other rows of the same wave.
        let mut storage = vec![0u8; 232 * 64];
        let mut warm = LayerPool::new(64, 232, storage.as_mut_ptr());
        for e in 0..232 {
            warm.lookup(e, 1, 1, ReqClass::Demand, false, false, -1, &geom, &io);
        }
        mark_all_ready(&warm);
        warm.protect_verify(2, 0..8);
        warm.lookup(232, 2, 2, ReqClass::Demand, false, true, -1, &geom, &io);
        mark_all_ready(&warm);
        assert!((warm.map[232] as usize) < warm.main_n);
        assert!((0..8).all(|e| warm.is_resident(e)));

        // 3. When n_res == pool.n (all 64 slots resident) and nd > pool.n, Wave 0 must leave
        // >= miss_wave evictable slots so Wave 1 prefetch can never exhaust the pool.
        let mut pool_full = LayerPool::new(64, 64, backing.as_mut_ptr());
        let mut st2 = 1u64;
        for e in 0..64 {
            pool_full.lookup(e, st2, st2, ReqClass::Demand, false, false, -1, &geom, &io);
        }
        mark_all_ready(&pool_full);
        let miss_wave = (pool_full.window_slots() / 2).max(8).min(pool_full.n / 2);
        let w0_res = 64usize.min(pool_full.n.saturating_sub(miss_wave).max(1));
        assert!(w0_res < 64 && 64 - w0_res >= miss_wave);
        st2 += 1;
        let s0 = st2;
        for e in 0..w0_res {
            pool_full.lookup(e, s0, s0, ReqClass::Demand, true, false, -1, &geom, &io);
        }
        st2 += 1;
        let s1 = st2;
        // Prefetching `miss_wave` experts with keep=s0 must succeed without exhausting the pool!
        for e in w0_res..(w0_res + miss_wave) {
            pool_full.lookup(e, s1, s0, ReqClass::Prefetch, true, false, -1, &geom, &io);
        }
    }

    #[cfg(feature = "npu-prefill")]
    #[test]
    fn pack_unpack_expert_tiles_roundtrip() {
        for &np in &[1usize, 17, 32, 37, 64] {
            let nt = np + 5;
            let mut src = vec![0.0f32; nt * N_EMBD];
            for t in 0..nt {
                for k in 0..N_EMBD {
                    // Exact fp16-representable values (multiples of 1/16)
                    let v = (((t * 13 + k * 7) % 127) as f32 - 63.0) * 0.0625;
                    src[t * N_EMBD + k] = v;
                }
            }
            let pairs: Vec<(u32, u32)> = (0..np)
                .map(|i| (((i * 3 + 1) % nt) as u32, (i % TOP_K) as u32))
                .collect();
            let r_tiles = np.div_ceil(32);
            let mut tiled = vec![0xbeefu16; r_tiles * (N_EMBD / 32) * 1024];
            let ok = unsafe {
                Qwen4Experts::pack_expert_x_tiles(
                    src.as_ptr(),
                    N_EMBD * std::mem::size_of::<f32>(),
                    &pairs,
                    tiled.as_mut_ptr(),
                )
            };
            assert!(ok, "pack failed for np={np}");

            // Check exact tile interleaving against oxn::tiles::f32s_to_halfs and zero-padding tail.
            let mut ref_h = vec![0u16; N_EMBD];
            #[expect(clippy::needless_range_loop)]
            for m in 0..(r_tiles * 32) {
                let rt = m / 32;
                let rm = m % 32;
                let p = rm / 2;
                let lane = rm % 2;
                if m < np {
                    let tok = pairs[m].0 as usize;
                    oxn::tiles::f32s_to_halfs(&src[tok * N_EMBD..(tok + 1) * N_EMBD], &mut ref_h);
                } else {
                    ref_h.fill(0);
                }
                for kt in 0..(N_EMBD / 32) {
                    let base = (rt * (N_EMBD / 32) + kt) * 1024 + p * 64;
                    for kk in 0..32 {
                        assert_eq!(
                            tiled[base + 2 * kk + lane],
                            ref_h[kt * 32 + kk],
                            "tile mismatch np={np} m={m} kt={kt} kk={kk}"
                        );
                    }
                }
            }

            // Unpack back to [nt, TOP_K, N_EMBD] and verify exact values.
            let mut dst = vec![-999.0f32; nt * TOP_K * N_EMBD];
            let dst_nb1 = N_EMBD * std::mem::size_of::<f32>();
            let dst_nb2 = TOP_K * dst_nb1;
            let uok = unsafe {
                Qwen4Experts::unpack_expert_y_tiles(
                    tiled.as_ptr(),
                    &pairs,
                    dst.as_mut_ptr() as *mut u8,
                    dst_nb1,
                    dst_nb2,
                )
            };
            assert!(uok, "unpack failed for np={np}");
            for &(tok, slot) in &pairs {
                let s_row = &src[tok as usize * N_EMBD..(tok as usize + 1) * N_EMBD];
                let d_off = (tok as usize * TOP_K + slot as usize) * N_EMBD;
                assert_eq!(&dst[d_off..d_off + N_EMBD], s_row);
            }
        }

        // Verify NaN/overflow rejection in both pack and unpack.
        let mut bad_src = vec![0.0f32; N_EMBD];
        bad_src[123] = 1e9;
        let pairs = [(0u32, 0u32)];
        let mut tiled = vec![0u16; (N_EMBD / 32) * 1024];
        assert!(unsafe {
            !Qwen4Experts::pack_expert_x_tiles(
                bad_src.as_ptr(),
                N_EMBD * std::mem::size_of::<f32>(),
                &pairs,
                tiled.as_mut_ptr(),
            )
        });
        tiled[10] = 0x7e00; // fp16 NaN
        let mut dst = vec![0.0f32; TOP_K * N_EMBD];
        assert!(unsafe {
            !Qwen4Experts::unpack_expert_y_tiles(
                tiled.as_ptr(),
                &pairs,
                dst.as_mut_ptr() as *mut u8,
                N_EMBD * 4,
                TOP_K * N_EMBD * 4,
            )
        });
    }

    #[test]
    fn layer_pool_hot_tier_allocation_promotion_and_exhaustion() {
        let slot_sz = 4096usize;
        let geom = LayerGeom {
            gate_w: W::Q4K,
            down_w: W::Q5K,
            gate_layout: ExpertLayout::Raw,
            down_layout: ExpertLayout::Raw,
            gate_bytes: 1024,
            down_bytes: 1024,
            record: 3072,
            slot: slot_sz,
            base_off: 0,
        };
        let io = IoQueue::new();
        let mark_all_ready = |p: &LayerPool| {
            for st in p.state.iter() {
                if st.load(Acquire) == PENDING {
                    st.store(READY, Release);
                }
            }
        };

        // 1. Full residency (n == EXPERTS = 256) with hot_n = 16 in rpcmem slab and 240 in CPU arena
        //    (0 B net extra RAM: 16 + 240 == 256).
        let hot_n = 16usize;
        let mut hot_slab = vec![0u8; hot_n * slot_sz];
        let mut cpu_arena = vec![0u8; (EXPERTS - hot_n) * slot_sz];
        let hb = HotBacking {
            slab_slot: 23,
            slab_off: 8192,
            base: hot_slab.as_mut_ptr(),
        };
        let mut pool =
            LayerPool::new_tiered(slot_sz, EXPERTS, cpu_arena.as_mut_ptr(), hot_n, Some(hb));
        assert_eq!(pool.hot_n, hot_n);
        assert_eq!(pool.empty_hot_slots(), hot_n);

        // Cold-start insert experts 200..216 first -> they must land in zero-copy hot slots [0..16)!
        let mut stamp = 1u64;
        for e in 200..216 {
            let ent = pool.lookup(
                e,
                stamp,
                stamp,
                ReqClass::Demand,
                true,
                false,
                -1,
                &geom,
                &io,
            );
            assert!(ent.is_npu_zero_copy());
            assert_eq!(ent.npu_slot, 23);
            assert_eq!(ent.npu_off, 8192 + ((e - 200) * slot_sz) as u32);
            // Tag each expert's payload byte to verify swap fidelity later.
            unsafe { *(ent.ptr as *mut u8) = e as u8 };
        }
        assert_eq!(pool.empty_hot_slots(), 0);
        // Fill the remaining 240 experts into CPU arena slots [16..256).
        for e in 0..EXPERTS {
            if (200..216).contains(&e) {
                continue;
            }
            let ent = pool.lookup(
                e,
                stamp,
                stamp,
                ReqClass::Demand,
                true,
                false,
                -1,
                &geom,
                &io,
            );
            assert!(!ent.is_npu_zero_copy());
            assert_eq!(ent.npu_slot, NO_NPU_SLOT);
            unsafe { *(ent.ptr as *mut u8) = e as u8 };
        }
        mark_all_ready(&pool);
        pool.refresh_all_warm();
        assert!(pool.all_warm);

        // Verify all_warm non-identity lookup returns exact byte for every expert 0..256.
        for e in 0..EXPERTS {
            let s = pool.map[e] as usize;
            let b = unsafe { *pool.slot_ptr(s) };
            assert_eq!(b, e as u8);
        }

        // 2. Bounded warm-state hot-tier promotion: experts 5 and 6 get heavy prefill demand (80 tokens),
        //    while 200..216 stay cold (0 tokens). Up to MAX_PROMOTES_PER_LAYER (2) must swap into hot tier!
        let mut buckets: Vec<Vec<(u32, u32)>> = (0..EXPERTS).map(|_| Vec::new()).collect();
        for tok in 0..80u32 {
            buckets[5].push((tok, 0));
            buckets[6].push((tok, 1));
            buckets[7].push((tok, 2));
        }
        let resident = vec![5u32, 6, 7];
        let mut tmp = Vec::new();
        let swaps =
            pool.promote_hot_candidates(&resident, &buckets, &mut tmp, MAX_PROMOTES_PER_LAYER);
        assert_eq!(swaps, 2);
        assert!((pool.map[5] as usize) < hot_n);
        assert!((pool.map[6] as usize) < hot_n);
        assert!((pool.map[7] as usize) >= hot_n); // capped at 2 swaps/call
                                                  // Verify swapped payloads and metadata stayed 100% consistent across all 256 experts!
        for e in 0..EXPERTS {
            let s = pool.map[e] as usize;
            assert_eq!(pool.owner[s], e as i32);
            assert_eq!(unsafe { *pool.slot_ptr(s) }, e as u8);
        }

        // 3. Pool exhaustion safety (n_res == pool.n = 64, hot_n = 16, window = 16):
        //    Wave 0 leaves >= miss_wave evictable slots so Wave 1 prefetch never exhausts the pool
        //    AND protects all hot_n = 16 zero-copy slots!
        let mut hot2 = vec![0u8; 16 * slot_sz];
        let mut cpu2 = vec![0u8; 48 * slot_sz];
        let mut p64 = LayerPool::new_tiered(
            slot_sz,
            64,
            cpu2.as_mut_ptr(),
            16,
            Some(HotBacking {
                slab_slot: 24,
                slab_off: 0,
                base: hot2.as_mut_ptr(),
            }),
        );
        assert_eq!(p64.hot_n, 16);
        assert_eq!(p64.main_n, 48);
        assert_eq!(p64.window_slots(), 16);
        stamp += 1;
        for e in 0..64 {
            p64.lookup(
                e,
                stamp,
                stamp,
                ReqClass::Demand,
                false,
                true,
                -1,
                &geom,
                &io,
            );
        }
        mark_all_ready(&p64);
        let miss_wave = (p64.window_slots() / 2).max(8).min(p64.n / 2);
        let w0_res = 64usize.min(p64.n.saturating_sub(miss_wave).max(1));
        stamp += 1;
        let s0 = stamp;
        for e in 0..w0_res {
            p64.lookup(e, s0, s0, ReqClass::Demand, true, false, -1, &geom, &io);
        }
        stamp += 1;
        let s1 = stamp;
        for e in 100..(100 + miss_wave) {
            p64.lookup(e, s1, s0, ReqClass::Prefetch, true, false, -1, &geom, &io);
        }
        for e in 0..16 {
            assert!(
                p64.is_resident(e),
                "hot rpcmem expert {e} must remain resident"
            );
            assert!((p64.map[e] as usize) < 16);
        }

        // 4. CPU-only fallback (hot_n == 0): direct-mapped n == EXPERTS, zero hot slots.
        let mut cpu_only = vec![0u8; EXPERTS * slot_sz];
        let mut p_cpu = LayerPool::new(slot_sz, EXPERTS, cpu_only.as_mut_ptr());
        assert_eq!(p_cpu.hot_n, 0);
        let ent = p_cpu.lookup(123, 1, 1, ReqClass::Demand, false, false, -1, &geom, &io);
        assert!(!ent.is_npu_zero_copy());
        assert_eq!(p_cpu.map[123], 123);
    }

    #[test]
    fn release_cpu_pages_preserves_hot_rpcmem_tier() {
        let io = IoQueue::new();
        let slot_sz = 64usize;
        let geom = LayerGeom {
            gate_w: W::Iq3S,
            down_w: W::Iq3S,
            gate_layout: ExpertLayout::Raw,
            down_layout: ExpertLayout::Raw,
            gate_bytes: 16,
            down_bytes: 16,
            record: 48,
            slot: slot_sz,
            base_off: 4096,
        };
        let hot_n = 16usize;
        let mut hot_slab = vec![0u8; hot_n * slot_sz];
        let mut cpu_arena = vec![0u8; (EXPERTS - hot_n) * slot_sz];
        let hb = HotBacking {
            slab_slot: 10,
            slab_off: 0,
            base: hot_slab.as_mut_ptr(),
        };
        let mut pool =
            LayerPool::new_tiered(slot_sz, EXPERTS, cpu_arena.as_mut_ptr(), hot_n, Some(hb));

        // Fill hot tier with experts 200..216, then remaining 240 experts into CPU arena.
        for e in 200..(200 + hot_n) {
            let ent = pool.lookup(e, 1, 1, ReqClass::Demand, true, false, -1, &geom, &io);
            assert!(ent.is_npu_zero_copy());
            unsafe { *(ent.ptr as *mut u8) = (e as u8).wrapping_add(7) };
        }
        for e in (0..200).chain((200 + hot_n)..EXPERTS) {
            let ent = pool.lookup(e, 1, 1, ReqClass::Demand, true, false, -1, &geom, &io);
            assert!(!ent.is_npu_zero_copy());
            unsafe { *(ent.ptr as *mut u8) = (e as u8).wrapping_add(7) };
        }
        for st in pool.state.iter() {
            if st.load(Acquire) == PENDING {
                st.store(READY, Release);
            }
        }
        pool.refresh_all_warm();
        assert!(pool.all_warm);

        // Release CPU pages and zero CPU arena (simulating MADV_DONTNEED).
        pool.release_cpu_pages();
        cpu_arena.fill(0);

        assert!(!pool.all_warm);
        assert_eq!(pool.empty_hot_slots(), 0);
        // Hot rpcmem experts 200..216 must stay READY with intact payloads!
        for e in 200..(200 + hot_n) {
            assert!(pool.is_resident(e), "hot expert {e} was evicted on idle");
            let s = pool.map[e] as usize;
            assert!(s < hot_n);
            assert_eq!(pool.owner[s], e as i32);
            assert!(pool.cnt[e] >= 1);
            assert_eq!(unsafe { *pool.slot_ptr(s) }, (e as u8).wrapping_add(7));
        }
        // CPU-arena experts must be cleared so they re-stream cleanly on next prompt.
        for e in (0..200).chain((200 + hot_n)..EXPERTS) {
            assert_eq!(pool.map[e], -1, "CPU expert {e} should be cleared");
            assert!(!pool.is_resident(e));
        }
        for s in hot_n..EXPERTS {
            assert_eq!(pool.owner[s], -1);
            assert_eq!(pool.state[s].load(Acquire), EMPTY);
        }

        // Next cold lookups: hot experts hit immediately with 0 I/O; cold experts fill [hot_n..256).
        let mut reqs = Vec::new();
        for e in 200..(200 + hot_n) {
            let ent = pool.lookup_into(
                e,
                2,
                2,
                ReqClass::Demand,
                true,
                false,
                -1,
                &geom,
                &io,
                Some(&mut reqs),
            );
            assert!(ent.ready());
            assert!(ent.is_npu_zero_copy());
        }
        assert!(reqs.is_empty(), "hot rpcmem experts must not trigger IO");

        for e in 0..32 {
            let ent = pool.lookup_into(
                e,
                2,
                2,
                ReqClass::Demand,
                true,
                false,
                -1,
                &geom,
                &io,
                Some(&mut reqs),
            );
            assert!(!ent.ready());
            assert!(!ent.is_npu_zero_copy());
            assert!((pool.map[e] as usize) >= hot_n);
        }
        assert_eq!(reqs.len(), 32);

        // CPU-only pool (hot_n == 0) must still clear all slots completely.
        let mut cpu_only = vec![0u8; EXPERTS * slot_sz];
        let mut p_cpu = LayerPool::new(slot_sz, EXPERTS, cpu_only.as_mut_ptr());
        p_cpu.lookup(42, 1, 1, ReqClass::Demand, false, true, -1, &geom, &io);
        p_cpu.state[42].store(READY, Release);
        p_cpu.release_cpu_pages();
        assert_eq!(p_cpu.map[42], -1);
        assert_eq!(p_cpu.owner[42], -1);
        assert_eq!(p_cpu.state[42].load(Acquire), EMPTY);
    }

    #[test]
    fn cold_cross_layer_prefetch_invariants() {
        let slot_sz = 4096usize;
        let geom = LayerGeom {
            gate_w: W::Iq3S,
            down_w: W::Iq3S,
            gate_layout: ExpertLayout::Raw,
            down_layout: ExpertLayout::Raw,
            gate_bytes: 1024,
            down_bytes: 1024,
            record: 3072,
            slot: slot_sz,
            base_off: 16384,
        };

        // 1. Tiered full-residency pool (n = 256, hot_n = 16):
        //    prefetch fills only CPU slots [16..256) in ascending file order, leaving [0..16) empty!
        let hot_n = 16usize;
        let mut hot_slab = vec![0u8; hot_n * slot_sz];
        let mut cpu_arena = vec![0u8; (EXPERTS - hot_n) * slot_sz];
        let mut pool = LayerPool::new_tiered(
            slot_sz,
            EXPERTS,
            cpu_arena.as_mut_ptr(),
            hot_n,
            Some(HotBacking {
                slab_slot: 1,
                slab_off: 0,
                base: hot_slab.as_mut_ptr(),
            }),
        );
        let mut reqs = Vec::new();
        let n1 = pool.prefetch_cold_cpu_slots(3, &geom, 64, &mut reqs);
        assert_eq!(n1, 64);
        assert_eq!(reqs.len(), 64);
        assert_eq!(pool.empty_hot_slots(), hot_n);
        for (i, r) in reqs.iter().enumerate() {
            assert_eq!(r.class, ReqClass::Prefetch);
            assert_eq!(r.off, geom.base_off + (i * slot_sz) as u64);
            assert!((pool.map[i] as usize) >= hot_n);
            assert_eq!(pool.state[pool.map[i] as usize].load(Acquire), PENDING);
        }

        // Second call advances without re-issuing experts 0..64, capping at remaining CPU slots.
        reqs.clear();
        let n2 = pool.prefetch_cold_cpu_slots(3, &geom, 256, &mut reqs);
        assert_eq!(n2, EXPERTS - hot_n - 64);
        assert_eq!(pool.empty_hot_slots(), hot_n);

        // 2. CPU-only full-residency pool (hot_n == 0): preserves direct mapping slot == e.
        let mut cpu_only = vec![0u8; EXPERTS * slot_sz];
        let mut p_cpu = LayerPool::new(slot_sz, EXPERTS, cpu_only.as_mut_ptr());
        reqs.clear();
        let nc = p_cpu.prefetch_cold_cpu_slots(3, &geom, 32, &mut reqs);
        assert_eq!(nc, 32);
        for e in 0..32 {
            assert_eq!(p_cpu.map[e], e as i32);
            assert_eq!(p_cpu.owner[e], e as i32);
        }

        // Partial pools seed only empty window slots. Respect the staging
        // budget, skip an existing mapping, and never recycle a ready slot.
        let mut small = vec![0u8; 64 * slot_sz];
        let mut p = LayerPool::new(slot_sz, 64, small.as_mut_ptr());
        p.owner[0] = 1;
        p.map[1] = 0;
        p.state[0].store(READY, Release);
        p.cnt[1] = 9;
        p.last[0] = 7;
        p.stamp[0] = 42;
        reqs.clear();
        let budget = p.staging_limit;
        assert!(budget > 0 && budget <= p.window_slots() / 2);
        assert_eq!(p.prefetch_cold_cpu_slots(3, &geom, 64, &mut reqs), budget);
        assert_eq!(reqs.len(), budget);
        assert_eq!(p.traffic.issued, (budget * slot_sz) as u64);
        for (i, req) in reqs.iter().enumerate() {
            let e = if i == 0 { 0 } else { i + 1 };
            let slot = p.main_n + i;
            assert_eq!(req.class, ReqClass::Prefetch);
            assert_eq!(req.off, geom.base_off + (e * slot_sz) as u64);
            assert_eq!(req.buf, p.slot_ptr(slot));
            assert_eq!(p.map[e], slot as i32);
            assert_eq!(p.owner[slot], e as i32);
            assert_eq!(p.stamp[slot], 0);
            assert_eq!(p.state[slot].load(Acquire), PENDING);
            assert!(p.speculative[e]);
        }
        assert_eq!(p.prefetch_cold_cpu_slots(3, &geom, 64, &mut reqs), 0);
        for s in p.main_n..p.main_n + budget {
            p.state[s].store(READY, Release);
        }
        assert_eq!(p.prefetch_cold_cpu_slots(3, &geom, 64, &mut reqs), 0);
        assert_eq!((p.owner[0], p.cnt[1], p.last[0], p.stamp[0]), (1, 9, 7, 42));
        assert!(p.owner[1..p.main_n].iter().all(|&e| e == -1));

        drop(p);
        for n in [32, 48, 64] {
            let mut pool = LayerPool::new(slot_sz, n, small.as_mut_ptr());
            pool.predict = false;
            assert_eq!(pool.prefetch_cold_cpu_slots(3, &geom, 1, &mut reqs), 0);
            pool.predict = true;
            assert_eq!(
                pool.prefetch_cold_cpu_slots(3, &geom, 1, &mut reqs),
                usize::from(n == 64)
            );
        }
    }

    #[cfg(feature = "npu-prefill")]
    #[test]
    fn npu_moe_mixed_zero_copy_and_legacy_fallback_dispatch() {
        let gk = oxn::MOE_KIND_LUT4_IQ4_XS;
        let dk = oxn::MOE_KIND_LUT4_IQ4_XS;
        let gate_bytes = oxn::moe_matrix_bytes(gk, FF_EXP as u32, N_EMBD as u32);
        let down_bytes = oxn::moe_matrix_bytes(dk, N_EMBD as u32, FF_EXP as u32);
        let exp_w_bytes = 2 * gate_bytes + down_bytes; // 1,720,320 B
        let slot_sz = exp_w_bytes.div_ceil(4096) * 4096;

        // Build v0.4.1 NPU (MOE_CAP_FFN | MOE_CAP_PER_EXPERT_WSLOT) with 16 MiB staging.w
        // (holds only 9 staged experts!) + 6 hot-tier zero-copy slots in a separate rpcmem slab.
        let npu = crate::npu_prefill::Qwen4NpuPrefill::open_for_moe_test(
            oxn::MOE_CAP_FFN | oxn::MOE_CAP_PER_EXPERT_WSLOT,
            16 << 20,
        );
        let staging = npu.moe_staging().unwrap();
        let base_bytes = npu.pd_reserved_bytes();
        let slices = npu
            .alloc_moe_hot_tier_with_cap(&[slot_sz], 6, base_bytes + 6 * slot_sz, 32 << 20)
            .unwrap();
        assert_eq!(slices.len(), 1);
        assert_eq!(slices[0].slots, 6);

        // 18 Wave-0 experts (0..6 zero-copy in rpcmem hot slab, 6..18 in CPU arena):
        //   16 MiB staging.w fits only 9 staged experts, while 68% of 18 experts selects 13 experts
        //   (6 zero-copy + 7 staged -> Batch A = 4 zero-copy with 0 memcpy, Batch B = 2 zero-copy + 7 staged!).
        let mut cpu_buf = vec![0u8; 12 * slot_sz];
        let ready_state = AtomicU8::new(READY);
        let mut entries = Vec::with_capacity(18);
        for i in 0..6usize {
            let ptr = unsafe { slices[0].ptr.add(i * slot_sz) };
            unsafe {
                *ptr = (10 + i) as u8;
                *ptr.add(gate_bytes) = (30 + i) as u8;
                *ptr.add(2 * gate_bytes) = (50 + i) as u8;
            }
            entries.push(Entry {
                ptr,
                state: &ready_state as *const AtomicU8,
                npu_slot: slices[0].slab_slot,
                npu_off: slices[0].slab_off + (i * slot_sz) as u32,
            });
        }
        for j in 0..12usize {
            let ptr = unsafe { cpu_buf.as_mut_ptr().add(j * slot_sz) };
            unsafe {
                *ptr = (70 + j) as u8;
                *ptr.add(gate_bytes) = (90 + j) as u8;
                *ptr.add(2 * gate_bytes) = (110 + j) as u8;
            }
            entries.push(Entry {
                ptr,
                state: &ready_state as *const AtomicU8,
                npu_slot: NO_NPU_SLOT,
                npu_off: 0,
            });
        }

        // 19 Wave-0 experts total (19th stays on CPU); top 18 have 40 tokens each so 68% selects 13
        // across 2-bank ping-pong waves regardless of zero-copy hot-tier placement!
        let mut w0_pairs: Vec<Vec<(u32, u32)>> = (0..19)
            .map(|e| (0..40u32).map(|t| (t, (e % TOP_K) as u32)).collect())
            .collect();
        w0_pairs[18].truncate(4);

        // Verify Determinism Fix 3b: HMX vs CPU membership in multi-wave mode MUST be identical
        // whether 0, 6, or all 18 experts are zero-copy (hot-tier promotion only skips memcpy!).
        let entries_no_zc: Vec<Entry> = entries
            .iter()
            .map(|e| Entry {
                npu_slot: NO_NPU_SLOT,
                npu_off: 0,
                ..*e
            })
            .collect();
        let waves_mixed = plan_moe_waves(
            &w0_pairs,
            &entries,
            staging,
            true,
            exp_w_bytes,
            gk,
            dk,
            8,
            false,
            true,
        );
        let waves_no_zc = plan_moe_waves(
            &w0_pairs,
            &entries_no_zc,
            staging,
            true,
            exp_w_bytes,
            gk,
            dk,
            8,
            false,
            true,
        );
        let total_mixed: usize = waves_mixed.iter().map(|w| w.x_offs.len()).sum();
        let total_no_zc: usize = waves_no_zc.iter().map(|w| w.x_offs.len()).sum();
        // 724 total pairs * 72% (overlap=false, nth=8) = 521 -> ceil(521/40) = 14 experts on HMX.
        assert_eq!(total_mixed, 14);
        assert_eq!(
            total_mixed, total_no_zc,
            "HMX expert membership must not depend on is_npu_zero_copy()"
        );
        assert_eq!(
            waves_mixed.iter().map(|w| w.copies.len()).sum::<usize>(),
            8,
            "6 zero-copy experts must skip staging memcpy"
        );
        assert_eq!(
            waves_no_zc.iter().map(|w| w.copies.len()).sum::<usize>(),
            14,
            "all 14 experts must stage when none are zero-copy"
        );

        let legacy =
            crate::npu_prefill::Qwen4NpuPrefill::open_for_moe_test(oxn::MOE_CAP_FFN, 8 << 20);
        for (backend, slab, multiwave) in [
            (&npu, true, true),
            (&legacy, false, true),
            (&npu, true, false),
        ] {
            let st = backend.moe_staging().unwrap();
            let waves = plan_moe_waves(
                &w0_pairs,
                &entries,
                st,
                slab,
                exp_w_bytes,
                gk,
                dk,
                8,
                false,
                multiwave,
            );
            let total_e: usize = waves.iter().map(|w| w.x_offs.len()).sum();
            let total_copies: usize = waves.iter().map(|w| w.copies.len()).sum();
            if multiwave {
                assert_eq!(total_e, 14);
                assert_eq!(total_copies, if slab { 8 } else { 14 });
            } else {
                // Single-bank deterministic mode caps membership by staging.w (9 experts in 16 MiB)
                // independent of zero-copy status, while still skipping memcpy for the 6 ZC experts.
                assert_eq!(total_e, 9);
                assert_eq!(total_copies, 3);
                assert_eq!(waves.len(), 1);
            }
            if !slab {
                assert!(waves.len() > 2);
            }
            for w in &waves {
                assert_eq!(
                    w.args.flags,
                    if slab {
                        oxn::MOE_F_PER_EXPERT_WSLOT
                    } else {
                        oxn::MOE_F_FULL
                    }
                );
                unsafe {
                    std::ptr::write_bytes(st.w.ptr, 0xee, st.w.len);
                    for &(local, off) in &w.copies {
                        if slab {
                            assert!(local >= 6, "zero-copy expert must not be staged");
                        }
                        std::ptr::copy_nonoverlapping(
                            entries[local].ptr,
                            st.w.ptr.add(off),
                            exp_w_bytes,
                        );
                    }
                    std::ptr::copy_nonoverlapping(
                        w.descs.as_ptr(),
                        st.d.ptr.add((w.args.d_off - st.d_off) as usize).cast(),
                        w.descs.len(),
                    );
                    backend.launch_moe_ffn(w.args).unwrap();
                    backend.wait_moe_ffn().unwrap();
                    for (i, &off) in w.x_offs.iter().enumerate() {
                        let src = entries[w.locals[i]].ptr;
                        let tag = (((*src as u32) * 3)
                            ^ ((*src.add(gate_bytes) as u32) * 5)
                            ^ ((*src.add(2 * gate_bytes) as u32) * 7))
                            & 0xff;
                        assert_eq!(
                            *st.y.ptr.add(off).cast::<u16>(),
                            oxn::tiles::f32_to_half(tag as f32 * 0.0625),
                            "expert {} read wrong weight buffer",
                            w.locals[i]
                        );
                    }
                }
            }
        }

        // Verify Determinism Fix 3a: when banks == 1 (multiwave = false) and st.d.len is tiny
        // (e.g., 256 bytes = 16 MoeDescs), d_half must NOT be halved to 128 bytes (8 descs)!
        let mut tiny_d_st = staging;
        tiny_d_st.d.len = 256; // fits 16 descriptors (16 B each)
        let waves_tiny_d = plan_moe_waves(
            &w0_pairs,
            &entries,
            tiny_d_st,
            true,
            exp_w_bytes,
            gk,
            dk,
            8,
            false,
            false,
        );
        assert_eq!(
            waves_tiny_d.iter().map(|w| w.x_offs.len()).sum::<usize>(),
            9,
            "banks==1 must not halve descriptor budget"
        );
    }

    #[cfg(feature = "npu-prefill")]
    #[test]
    fn npu_moe_ub2048_splits_over_16_tiles_and_async_share() {
        let gk = oxn::MOE_KIND_LUT4_IQ4_XS;
        let dk = oxn::MOE_KIND_LUT4_IQ4_XS;
        let gate_bytes = oxn::moe_matrix_bytes(gk, FF_EXP as u32, N_EMBD as u32);
        let down_bytes = oxn::moe_matrix_bytes(dk, N_EMBD as u32, FF_EXP as u32);
        let exp_w_bytes = 2 * gate_bytes + down_bytes;
        let slot_sz = exp_w_bytes.div_ceil(4096) * 4096;

        let npu = crate::npu_prefill::Qwen4NpuPrefill::open_for_moe_test(
            oxn::MOE_CAP_FFN | oxn::MOE_CAP_PER_EXPERT_WSLOT,
            32 << 20,
        );
        let staging = npu.moe_staging().unwrap();
        let ready_state = AtomicU8::new(READY);
        let mut cpu_buf = vec![0u8; 16 * slot_sz];
        let mut entries = Vec::with_capacity(16);
        for j in 0..16usize {
            let ptr = unsafe { cpu_buf.as_mut_ptr().add(j * slot_sz) };
            unsafe {
                *ptr = (1 + j) as u8;
                *ptr.add(gate_bytes) = (21 + j) as u8;
                *ptr.add(2 * gate_bytes) = (41 + j) as u8;
            }
            entries.push(Entry {
                ptr,
                state: &ready_state as *const AtomicU8,
                npu_slot: NO_NPU_SLOT,
                npu_off: 0,
            });
        }
        // Expert 0 has 610 tokens -> r_e = 20 tiles (> 16!), expert 1 has 545 tokens -> r_e = 18 tiles (> 16!),
        // followed by 14 experts with 48 tokens each (r_e = 2 tiles). Previously r_e > 16 broke on local == 0!
        let mut w0_pairs: Vec<Vec<(u32, u32)>> = Vec::with_capacity(16);
        w0_pairs.push((0..610u32).map(|t| (t, 0)).collect());
        w0_pairs.push((0..545u32).map(|t| (t, 1)).collect());
        for e in 2..16usize {
            w0_pairs.push((0..48u32).map(|t| (t, (e % TOP_K) as u32)).collect());
        }

        let sync = plan_moe_waves(
            &w0_pairs,
            &entries,
            staging,
            true,
            exp_w_bytes,
            gk,
            dk,
            8,
            false,
            true,
        );
        let waves = plan_moe_waves(
            &w0_pairs,
            &entries,
            staging,
            true,
            exp_w_bytes,
            gk,
            dk,
            8,
            true,
            true,
        );
        assert!(sync.iter().map(|w| w.x_offs.len()).sum::<usize>() >= 4);
        assert!(
            waves.iter().map(|w| w.x_offs.len()).sum::<usize>()
                >= sync.iter().map(|w| w.x_offs.len()).sum::<usize>()
        );
        let w = &waves[0];
        assert!(w.descs.len() >= w.x_offs.len() + 2);
        assert!(w
            .descs
            .iter()
            .all(|d| (1..=16).contains(&d.r_tiles_val(w.args.flags))));
        unsafe {
            for &(local, off) in &w.copies {
                std::ptr::copy_nonoverlapping(
                    entries[local].ptr,
                    staging.w.ptr.add(off),
                    exp_w_bytes,
                );
            }
            std::ptr::copy_nonoverlapping(w.descs.as_ptr(), staging.d.ptr.cast(), w.descs.len());
            npu.launch_moe_ffn(w.args).unwrap();
            npu.wait_moe_ffn().unwrap();
            let r_tile_bytes = (N_EMBD / 32) * 2048;
            #[expect(
                clippy::identity_op,
                reason = "mirror the three weighted tags in the emulator"
            )]
            let want0 = oxn::tiles::f32_to_half(
                (((1u32 * 3) ^ (21u32 * 5) ^ (41u32 * 7)) & 0xff) as f32 * 0.0625,
            );
            // Tile 0 (chunk 0) and tile 16 (chunk 1) of expert 0 must both carry expert 0's tag!
            let got_c0 = *(staging.y.ptr.add(w.x_offs[0]) as *const u16);
            let got_c1 = *(staging.y.ptr.add(w.x_offs[0] + 16 * r_tile_bytes) as *const u16);
            assert_eq!(got_c0, want0);
            assert_eq!(got_c1, want0);
        }
    }

    /// Verify T == 1 L1-fused fast paths (`all_warm` and `dec_all_ready`) match the single-expert
    /// reference bitwise across `nth = 1, 2, 3, 4, 5, 6, 7, 8, 12` with zero deadlocks on the
    /// `all_warm` transition (including `nth = 6 < TOP_K` for 8-core IdeaCentre Mini).
    #[test]
    fn t1_l1_fused_all_nth_matches_reference_bitwise() {
        let gate_w = W::Q4K;
        let down_w = W::Q5K;
        let gate_layout = ExpertLayout::for_weight(gate_w);
        let down_layout = ExpertLayout::for_weight(down_w);
        let gate_qt = kernels_sys::QType::Q4K;
        let down_qt = kernels_sys::QType::Q5K;
        let gate_bytes = FF_EXP * gate_layout.row_bytes(gate_w, N_EMBD);
        let down_bytes = N_EMBD * down_layout.row_bytes(down_w, FF_EXP);
        let record = 2 * gate_bytes + down_bytes;
        let slot_sz = record.div_ceil(4096) * 4096;

        let mut seed = 0xdead_beef_cafe_1234u64;
        let next_u64 = |s: &mut u64| {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *s
        };
        let next_f32 = |s: &mut u64| ((next_u64(s) >> 40) as f32) * (2.0 / 16_777_216.0) - 1.0;

        let make_repacked =
            |qt: kernels_sys::QType, rows: usize, k: usize, s: &mut u64| -> Vec<u8> {
                let rb = qt.row_bytes(k);
                let mut raw = vec![0u8; rows * rb];
                for b in &mut raw {
                    *b = (next_u64(s) >> 56) as u8;
                }
                let nb = k / 256;
                let bb = qt.block_bytes();
                for r in 0..rows {
                    for b in 0..nb {
                        let off = r * rb + b * bb;
                        raw[off] = 0x00;
                        raw[off + 1] = 0x34; // d = 0.25
                        raw[off + 2] = 0x00;
                        raw[off + 3] = 0x30; // dmin = 0.125
                    }
                }
                let mut packed = vec![0u8; raw.len()];
                kernels_sys::repack(qt, &raw, &mut packed, rows, k);
                packed
            };

        // Allocate backing for TOP_K distinct active experts inside a 256-slot pool.
        let active_ids: [i32; TOP_K] = [3, 19, 42, 77, 108, 155, 201, 249];
        let mut backing = vec![0u8; TOP_K * slot_sz];
        for (slot, _) in active_ids.iter().enumerate() {
            let g_p = make_repacked(gate_qt, FF_EXP, N_EMBD, &mut seed);
            let u_p = make_repacked(gate_qt, FF_EXP, N_EMBD, &mut seed);
            let d_p = make_repacked(down_qt, N_EMBD, FF_EXP, &mut seed);
            let base = slot * slot_sz;
            backing[base..base + gate_bytes].copy_from_slice(&g_p);
            backing[base + gate_bytes..base + 2 * gate_bytes].copy_from_slice(&u_p);
            backing[base + 2 * gate_bytes..base + 2 * gate_bytes + down_bytes]
                .copy_from_slice(&d_p);
        }

        let mut src = vec![0f32; N_EMBD];
        for v in &mut src {
            *v = next_f32(&mut seed) * 2.5;
        }

        // Compute exact reference via `kernels_sys::gemv_raw`.
        let mut xq_ref = vec![0u8; kernels_sys::ActType::Q8K.bytes(N_EMBD)];
        unsafe {
            kernels_sys::quantize_row_raw(
                kernels_sys::ActType::Q8K,
                src.as_ptr(),
                xq_ref.as_mut_ptr(),
                N_EMBD,
            );
        }
        let mut want = vec![0f32; TOP_K * N_EMBD];
        for s in 0..TOP_K {
            let ent = unsafe { backing.as_ptr().add(s * slot_sz) };
            let mut gate = vec![0f32; FF_EXP];
            let mut up = vec![0f32; FF_EXP];
            let mut act = vec![0f32; FF_EXP];
            let mut aq = vec![0u8; kernels_sys::ActType::Q8K.bytes(FF_EXP)];
            unsafe {
                kernels_sys::gemv_raw(
                    gate_qt,
                    N_EMBD,
                    gate.as_mut_ptr(),
                    ent,
                    xq_ref.as_ptr(),
                    FF_EXP,
                );
                kernels_sys::gemv_raw(
                    gate_qt,
                    N_EMBD,
                    up.as_mut_ptr(),
                    ent.add(gate_bytes),
                    xq_ref.as_ptr(),
                    FF_EXP,
                );
                fg_vec_swiglu(
                    FF_EXP as c_int,
                    act.as_mut_ptr(),
                    gate.as_ptr(),
                    up.as_ptr(),
                );
                kernels_sys::quantize_row_raw(
                    kernels_sys::ActType::Q8K,
                    act.as_ptr(),
                    aq.as_mut_ptr(),
                    FF_EXP,
                );
                kernels_sys::gemv_raw(
                    down_qt,
                    FF_EXP,
                    want[s * N_EMBD..].as_mut_ptr(),
                    ent.add(2 * gate_bytes),
                    aq.as_ptr(),
                    N_EMBD,
                );
            }
        }
        assert!(want.iter().all(|v| v.is_finite()));

        let geom = vec![LayerGeom {
            gate_w,
            down_w,
            gate_layout,
            down_layout,
            gate_bytes,
            down_bytes,
            record,
            slot: slot_sz,
            base_off: 0,
        }];
        let mut pool = LayerPool::new(slot_sz, TOP_K, backing.as_mut_ptr());
        for (slot, &e) in active_ids.iter().enumerate() {
            pool.map[e as usize] = slot as i32;
            pool.owner[slot] = e;
            pool.state[slot].store(READY, Release);
        }

        let exp = Qwen4Experts {
            attn: Default::default(),
            stq: Default::default(),
            lowrank: None,
            geom,
            pools: UnsafeCell::new(vec![pool]),
            _arena: None,
            sidecar_fd: -1,
            io: Arc::new(IoQueue::new()),
            io_thread: None,
            prewarm: Arc::new(PrewarmCtl::new()),
            prewarm_thread: None,
            sh: UnsafeCell::new(Shared {
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                metal_done: false,
                stamp: 1,
                dec_entries: Vec::new(),
                substitutes: Vec::new(),
                dec_order: [0, 1, 2, 3, 4, 5, 6, 7],
                dec_active: 0,
                dec_all_ready: false,
                dec_ids: Vec::new(),
                dec_xq: Vec::new(),
                t1_gate: vec![0.0; TOP_K * FF_EXP],
                t1_up: vec![0.0; TOP_K * FF_EXP],
                t1_aq: vec![0u8; TOP_K * kernels_sys::ActType::Q8K.bytes(FF_EXP)],
                b_xq: Vec::new(),
                b_buckets: Vec::new(),
                b_first_seen: Vec::new(),
                b_resident: Vec::new(),
                b_missing: Vec::new(),
                b_experts: Vec::new(),
                b_pairs: Vec::new(),
                lm_cpu: Vec::new(),
                lm_cuts: Vec::new(),
                b_work: Vec::new(),
                b_wave_entries: [Vec::new(), Vec::new()],
                b_wave_bounds: Vec::new(),
                b_n_waves: 0,
                b_grouped: false,
                b_global_hmx: 0,
                b_wave_stamp: [0, 0],
                b_bypass: false,
                b_w0_all_ready: false,
                b_next_idx: AtomicUsize::new(0),
                b_next_dn: AtomicUsize::new(0),
                b_claimed: Vec::new(),
                b_io_reqs: Vec::new(),
                fetched_layer: usize::MAX,
                fetched_nt: 0,
                fetched_stamp: 0,
                promote_tmp: Vec::new(),
                spec_prefetch: SpecPrefetcher::new(),
                b_prep_layer: usize::MAX,
                b_prep_nt: 0,
                b_skip_mask: Vec::new(),
                b_skip_scores: Vec::new(),
                b_skip_ranked: Vec::new(),
                b_skip_active: false,
                b_skip_zeroed: false,
                b_skip_gen: 0,
                b_layer_pos_off: [0; LAYERS],
                #[cfg(feature = "npu-prefill")]
                moe_waves: Vec::new(),
                #[cfg(feature = "npu-prefill")]
                npu_moe_staging: None,
                #[cfg(feature = "npu-prefill")]
                moe_gather_rows: false,
                #[cfg(feature = "npu-prefill")]
                moe_x_failed: AtomicBool::new(false),
                #[cfg(feature = "npu-prefill")]
                moe_w_caches: Mutex::new(Vec::new()),
                #[cfg(feature = "npu-prefill")]
                w4a8_hot: Mutex::new(Vec::new()),
                #[cfg(feature = "npu-prefill")]
                w4a8_host_bank: Mutex::new(None),
            }),
            #[cfg(feature = "npu-prefill")]
            layer_w4a8: [false; LAYERS],
            #[cfg(feature = "npu-prefill")]
            allow_routed_w4a8: AtomicBool::new(false),
            dec_verify_xq: UnsafeCell::new([[0u8; 8 * 292]; MAX_DECODE_TOKENS]),
            scratch: Vec::new(),
            barrier: SpinBarrier::default(),
            #[cfg(feature = "npu-prefill")]
            npu: None,
            verify_active_lanes: std::ptr::null_mut(),
            verify_drop_layer: std::ptr::null_mut(),
            route_forest: kernels_sys::forest::enabled(),
            verify_lane_surv: std::ptr::null(),
            verify_drop_enabled: std::ptr::null(),
            routes: RouteCapture::default(),
            verify_unique_experts_sum: AtomicU64::new(0),
            verify_unique_experts_layers: AtomicU64::new(0),
            quota_per_layer: TOP_K,
            hot_slots_per_layer: 0,
            hot_tier_bytes: 0,
            total_sidecar_bytes: 0,
            cache_bytes: backing.len(),
        };

        for all_warm in [false, true] {
            unsafe {
                (&mut *exp.pools.get())[0].all_warm = all_warm;
            }
            for &nth in &[1usize, 2, 3, 4, 5, 6, 7, 8, 12] {
                let mut got = vec![f32::NAN; TOP_K * N_EMBD];
                let got_addr = got.as_mut_ptr() as usize;
                let src_addr = src.as_ptr() as usize;
                let ids_addr = active_ids.as_ptr() as usize;
                let exp_ref = &exp;
                std::thread::scope(|sc| {
                    for ith in 0..nth {
                        sc.spawn(move || {
                            let call = FgExpertCall {
                                router: std::ptr::null(),
                                kind: FG_EXP_BATCH,
                                il: 0,
                                ith: ith as c_int,
                                nth: nth as c_int,
                                n_tokens: 1,
                                ids: ids_addr as *const i32,
                                ids_nb1: TOP_K * std::mem::size_of::<i32>(),
                                src: src_addr as *const f32,
                                src_nb1: N_EMBD * std::mem::size_of::<f32>(),
                                src_nb2: N_EMBD * std::mem::size_of::<f32>(),
                                dst: got_addr as *mut f32,
                                dst_nb1: N_EMBD * std::mem::size_of::<f32>(),
                                dst_nb2: TOP_K * N_EMBD * std::mem::size_of::<f32>(),
                            };
                            unsafe {
                                exp_ref.run(&call);
                            }
                        });
                    }
                });
                assert_eq!(
                    got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "t1 L1-fused mismatch for all_warm={all_warm} nth={nth}"
                );
            }
        }
    }

    #[cfg(feature = "npu-prefill")]
    #[test]
    fn npu_moe_fused_xyd_16mib_slot_disjoint_and_emulated_exec() {
        let gk = oxn::MOE_KIND_LUT4_IQ4_XS;
        let dk = oxn::MOE_KIND_LUT4_IQ4_XS;
        let gate_bytes = oxn::moe_matrix_bytes(gk, FF_EXP as u32, N_EMBD as u32);
        let down_bytes = oxn::moe_matrix_bytes(dk, N_EMBD as u32, FF_EXP as u32);
        let exp_w_bytes = 2 * gate_bytes + down_bytes;
        let slot_sz = exp_w_bytes.div_ceil(4096) * 4096;

        // Multi-session fused MoeStaging: w = 16 MiB (1 slot) + xyd = 16 MiB (1 slot) = 32 MiB.
        let npu = crate::npu_prefill::Qwen4NpuPrefill::open_for_fused_moe_test(
            oxn::MOE_CAP_FFN | oxn::MOE_CAP_PER_EXPERT_WSLOT,
            crate::npu_prefill::QWEN4_NPU_MULTI_MOE_W_BYTES,
        );
        let st = npu.moe_staging().unwrap();
        assert!(st.is_fused_xyd());
        assert_eq!(st.x.slot, st.y.slot);
        assert_eq!(st.y.slot, st.d.slot);
        assert_ne!(st.w.slot, st.x.slot);
        assert_eq!(st.x_off, 0);
        assert_eq!(st.x.len, crate::npu_prefill::QWEN4_NPU_MULTI_MOE_XY_BYTES);
        assert_eq!(st.y_off as usize, st.x.len);
        assert_eq!(st.y.len, crate::npu_prefill::QWEN4_NPU_MULTI_MOE_XY_BYTES);
        assert_eq!(st.d_off, crate::npu_prefill::QWEN4_NPU_MULTI_MOE_D_OFF);
        assert_eq!(st.d.len, crate::npu_prefill::QWEN4_NPU_MOE_D_BYTES);
        assert_eq!(st.backing_bytes(), 32 << 20);
        // Verify strict disjointness and 64 KiB / 4 KiB alignment within the 16 MiB Po2 slot.
        let x_end = st.x_off as usize + st.x.len;
        let y_start = st.y_off as usize;
        let y_end = y_start + st.y.len;
        let d_start = st.d_off as usize;
        let d_end = d_start + st.d.len;
        assert!(x_end <= y_start && y_end <= d_start && d_end <= (16 << 20));
        assert_eq!(y_start % 65536, 0);
        assert_eq!(d_start % 4096, 0);
        let tile_bytes = N_EMBD * 32 * 2;
        assert_eq!((st.x.len / 2) % tile_bytes, 0);

        // Allocate 2 layers x 12 hot slots (39.4 MiB > 32 MiB -> concrete Po2 slabs: 32 MiB + 16 MiB)
        // so Layer 1 spans BOTH slabs (7 slots in slab 0 + 5 slots in slab 1 = 12 slots across 2
        // FastRPC w_slots!), proving multi-chunk LayerPool::new_tiered_slots + MOE_F_PER_EXPERT_WSLOT
        // + fused 16 MiB x+y+d staging all work together end-to-end!
        let base_bytes = npu.pd_reserved_bytes();
        let slices = npu
            .alloc_moe_hot_tier_with_cap(&[slot_sz, slot_sz], 12, base_bytes + (48 << 20), 32 << 20)
            .unwrap();
        assert_eq!(slices.len(), 2);
        assert_eq!(slices[1].slots, 12);
        assert_eq!(
            slices[1].chunks.len(),
            2,
            "layer 1 must span 2 separate rpcmem slabs (slab 0 tail + slab 1)"
        );
        // Take 6 hot slots from Layer 1 straddling the slab boundary (slots 4..10 -> 3 from slab 0 + 3 from slab 1).
        let mut hot_slots = Vec::with_capacity(6);
        for i in 0..6usize {
            let (slab_slot, slab_off, ptr) = slices[1].slot_loc(4 + i).unwrap();
            unsafe {
                *ptr = (11 + i) as u8;
                *ptr.add(gate_bytes) = (31 + i) as u8;
                *ptr.add(2 * gate_bytes) = (51 + i) as u8;
            }
            hot_slots.push(HotSlot {
                slab_slot,
                slab_off,
                ptr,
            });
        }
        assert_ne!(
            hot_slots[0].slab_slot, hot_slots[5].slab_slot,
            "hot_slots must span two distinct FastRPC w_slots"
        );
        let mut cpu_buf = vec![0u8; 12 * slot_sz];
        let pool = LayerPool::new_tiered_slots(slot_sz, 18, cpu_buf.as_mut_ptr(), hot_slots);
        assert_eq!(pool.hot_n, 6);

        let ready_state = AtomicU8::new(READY);
        let mut entries = Vec::with_capacity(18);
        for i in 0..6usize {
            let (ns, no) = pool.slot_npu_loc(i);
            assert_ne!(ns, NO_NPU_SLOT);
            entries.push(Entry {
                ptr: pool.slot_ptr(i),
                state: &ready_state as *const AtomicU8,
                npu_slot: ns,
                npu_off: no,
            });
        }
        for j in 0..12usize {
            let ptr = pool.slot_ptr(6 + j);
            unsafe {
                *ptr = (71 + j) as u8;
                *ptr.add(gate_bytes) = (91 + j) as u8;
                *ptr.add(2 * gate_bytes) = (111 + j) as u8;
            }
            entries.push(Entry {
                ptr,
                state: &ready_state as *const AtomicU8,
                npu_slot: NO_NPU_SLOT,
                npu_off: 0,
            });
        }

        // 19 experts: top 18 have 48 tokens each (2 tiles/expert) -> exercises both multiwave
        // 2-bank ping-pong AND single-bank Batch A/B split inside the fused 16 MiB x+y+d slot!
        let mut w0_pairs: Vec<Vec<(u32, u32)>> = (0..19)
            .map(|e| (0..48u32).map(|t| (t, (e % TOP_K) as u32)).collect())
            .collect();
        w0_pairs[18].truncate(4);

        for multiwave in [true, false] {
            let waves = plan_moe_waves(
                &w0_pairs,
                &entries,
                st,
                true,
                exp_w_bytes,
                gk,
                dk,
                8,
                false,
                multiwave,
            );
            assert!(!waves.is_empty());
            for w in &waves {
                assert_eq!(w.args.x_slot, st.x.slot);
                assert_eq!(w.args.y_slot, st.y.slot);
                assert_eq!(w.args.d_slot, st.d.slot);
                assert_eq!(w.args.x_off, st.x_off);
                assert_eq!(w.args.y_off, st.y_off);
                assert!(w.args.d_off >= st.d_off);
                let d_rel = (w.args.d_off - st.d_off) as usize;
                assert!(
                    d_rel + w.descs.len() * std::mem::size_of::<oxn::MoeDesc>() <= st.d.len,
                    "descriptor slice must fit inside st.d"
                );
                unsafe {
                    std::ptr::write_bytes(st.w.ptr, 0xdd, st.w.len);
                    for &(local, off) in &w.copies {
                        assert!(local >= 6, "zero-copy expert must skip staging memcpy");
                        std::ptr::copy_nonoverlapping(
                            entries[local].ptr,
                            st.w.ptr.add(off),
                            exp_w_bytes,
                        );
                    }
                    std::ptr::copy_nonoverlapping(
                        w.descs.as_ptr(),
                        st.d.ptr.add(d_rel).cast(),
                        w.descs.len(),
                    );
                    npu.launch_moe_ffn(w.args).unwrap();
                    npu.wait_moe_ffn().unwrap();
                    for (i, &off) in w.x_offs.iter().enumerate() {
                        assert!(
                            off + 2 * tile_bytes <= st.x.len,
                            "expert x/y range must stay strictly inside its 7.5 MiB region"
                        );
                        let src = entries[w.locals[i]].ptr;
                        let tag = (((*src as u32) * 3)
                            ^ ((*src.add(gate_bytes) as u32) * 5)
                            ^ ((*src.add(2 * gate_bytes) as u32) * 7))
                            & 0xff;
                        assert_eq!(
                            *st.y.ptr.add(off).cast::<u16>(),
                            oxn::tiles::f32_to_half(tag as f32 * 0.0625),
                            "fused x+y+d mismatch on multiwave={multiwave} expert {}",
                            w.locals[i]
                        );
                    }
                }
            }
        }
    }

    #[cfg(feature = "npu-prefill")]
    #[test]
    fn auto_prefill_stream_requires_streamed_four_bit_experts() {
        let (mut g, backing, _) = q4_fixture(1, 1, 32);
        let mut engine = test_engine(g, &backing);
        // Exercise only the layout decision, without evaluating synthetic weights.
        g.down_w = W::Q5K;
        engine.geom = vec![g; LAYERS];
        engine.geom[0].gate_w = W::Iq4Xs;
        engine.quota_per_layer = EXPERTS - 1;
        assert!(engine.supports_auto_prefill_stream());
        engine.quota_per_layer = EXPERTS;
        assert!(!engine.supports_auto_prefill_stream());
        engine.quota_per_layer -= 1;
        engine.geom[0].gate_w = W::Iq2S;
        assert!(!engine.supports_auto_prefill_stream());
    }

    fn q4_fixture(n_exp: usize, nt: usize, half_scale: u8) -> (LayerGeom, Vec<u8>, Vec<f32>) {
        let gate_w = W::Q4K;
        let down_w = W::Q4K;
        let gate_qt = kernels_sys::QType::Q4K;
        let down_qt = kernels_sys::QType::Q4K;
        let gate_layout = ExpertLayout::for_weight(gate_w);
        let down_layout = ExpertLayout::for_weight(down_w);
        let gate_bytes = FF_EXP * gate_layout.row_bytes(gate_w, N_EMBD);
        let down_bytes = N_EMBD * down_layout.row_bytes(down_w, FF_EXP);
        let record = 2 * gate_bytes + down_bytes;
        let slot_sz = record.div_ceil(4096) * 4096;

        let mut seed = 0x1357_9bdf_2468_ace0u64;
        let next_u64 = |s: &mut u64| {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *s
        };
        let next_f32 = |s: &mut u64| ((next_u64(s) >> 40) as f32) * (2.0 / 16_777_216.0) - 1.0;

        let make_repacked =
            |qt: kernels_sys::QType, rows: usize, k: usize, s: &mut u64| -> Vec<u8> {
                let rb = qt.row_bytes(k);
                let mut raw = vec![0u8; rows * rb];
                for b in &mut raw {
                    *b = (next_u64(s) >> 56) as u8;
                }
                let nb = k / 256;
                let bb = qt.block_bytes();
                for r in 0..rows {
                    for b in 0..nb {
                        let off = r * rb + b * bb;
                        raw[off] = 0x00;
                        raw[off + 1] = half_scale;
                        raw[off + 2] = 0x00;
                        raw[off + 3] = half_scale - 4; // dmin = d/2
                    }
                }
                let mut packed = vec![0u8; raw.len()];
                kernels_sys::repack(qt, &raw, &mut packed, rows, k);
                packed
            };

        let mut backing = vec![0u8; n_exp * slot_sz];
        for slot in 0..n_exp {
            let g_p = make_repacked(gate_qt, FF_EXP, N_EMBD, &mut seed);
            let u_p = make_repacked(gate_qt, FF_EXP, N_EMBD, &mut seed);
            let d_p = make_repacked(down_qt, N_EMBD, FF_EXP, &mut seed);
            let base = slot * slot_sz;
            backing[base..base + gate_bytes].copy_from_slice(&g_p);
            backing[base + gate_bytes..base + 2 * gate_bytes].copy_from_slice(&u_p);
            backing[base + 2 * gate_bytes..base + 2 * gate_bytes + down_bytes]
                .copy_from_slice(&d_p);
        }

        let mut src = vec![0f32; nt * N_EMBD];
        for v in &mut src {
            *v = next_f32(&mut seed) * 2.0;
        }

        let geom = [LayerGeom {
            gate_w,
            down_w,
            gate_layout,
            down_layout,
            gate_bytes,
            down_bytes,
            record,
            slot: slot_sz,
            base_off: 0,
        }];
        (geom[0], backing, src)
    }

    fn test_engine(g: LayerGeom, backing: &[u8]) -> Box<Qwen4Experts> {
        let n_exp = backing.len() / g.slot;
        let arena = Arena::new(backing.len(), false).unwrap();
        // SAFETY: this fresh mapping has at least backing.len() writable bytes
        // and is owned by the engine until after its IO worker has joined.
        unsafe { std::ptr::copy_nonoverlapping(backing.as_ptr(), arena.ptr, backing.len()) };
        let mut pool = LayerPool::new(g.slot, n_exp, arena.ptr);
        for slot in 0..n_exp {
            pool.map[slot] = slot as i32;
            pool.owner[slot] = slot as i32;
            pool.state[slot].store(READY, Release);
        }
        Box::new(Qwen4Experts {
            attn: Default::default(),
            stq: Default::default(),
            lowrank: None,
            geom: vec![g],
            pools: UnsafeCell::new(vec![pool]),
            _arena: Some(arena),
            sidecar_fd: -1,
            io: Arc::new(IoQueue::new()),
            io_thread: None,
            prewarm: Arc::new(PrewarmCtl::new()),
            prewarm_thread: None,
            sh: UnsafeCell::new(Shared {
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                metal_done: false,
                stamp: 1,
                dec_entries: Vec::new(),
                substitutes: Vec::new(),
                dec_order: [0, 1, 2, 3, 4, 5, 6, 7],
                dec_active: 0,
                dec_all_ready: false,
                dec_ids: Vec::new(),
                dec_xq: Vec::new(),
                t1_gate: vec![0.0; TOP_K * FF_EXP],
                t1_up: vec![0.0; TOP_K * FF_EXP],
                t1_aq: vec![0; TOP_K * kernels_sys::ActType::Q8K.bytes(FF_EXP)],
                b_xq: Vec::new(),
                b_buckets: (0..EXPERTS).map(|_| Vec::new()).collect(),
                b_first_seen: Vec::new(),
                b_resident: Vec::new(),
                b_missing: Vec::new(),
                b_experts: Vec::new(),
                b_pairs: (0..EXPERTS).map(|_| Vec::new()).collect(),
                lm_cpu: Vec::new(),
                lm_cuts: Vec::new(),
                b_work: Vec::new(),
                b_wave_entries: [Vec::new(), Vec::new()],
                b_wave_bounds: Vec::new(),
                b_n_waves: 0,
                b_grouped: false,
                b_global_hmx: 0,
                b_wave_stamp: [0, 0],
                b_bypass: false,
                b_w0_all_ready: false,
                b_next_idx: AtomicUsize::new(0),
                b_next_dn: AtomicUsize::new(0),
                b_claimed: (0..EXPERTS).map(|_| AtomicU8::new(0)).collect(),
                b_io_reqs: Vec::new(),
                fetched_layer: usize::MAX,
                fetched_nt: 0,
                fetched_stamp: 0,
                promote_tmp: Vec::new(),
                spec_prefetch: SpecPrefetcher::new(),
                b_prep_layer: usize::MAX,
                b_prep_nt: 0,
                b_skip_mask: Vec::new(),
                b_skip_scores: Vec::new(),
                b_skip_ranked: Vec::new(),
                b_skip_active: false,
                b_skip_zeroed: false,
                b_skip_gen: 0,
                b_layer_pos_off: [0; LAYERS],
                #[cfg(feature = "npu-prefill")]
                moe_waves: Vec::new(),
                #[cfg(feature = "npu-prefill")]
                npu_moe_staging: None,
                #[cfg(feature = "npu-prefill")]
                moe_gather_rows: false,
                #[cfg(feature = "npu-prefill")]
                moe_x_failed: AtomicBool::new(false),
                #[cfg(feature = "npu-prefill")]
                moe_w_caches: Mutex::new(Vec::new()),
                #[cfg(feature = "npu-prefill")]
                w4a8_hot: Mutex::new(Vec::new()),
                #[cfg(feature = "npu-prefill")]
                w4a8_host_bank: Mutex::new(None),
            }),
            #[cfg(feature = "npu-prefill")]
            layer_w4a8: [false; LAYERS],
            #[cfg(feature = "npu-prefill")]
            allow_routed_w4a8: AtomicBool::new(false),
            dec_verify_xq: UnsafeCell::new([[0u8; 8 * 292]; MAX_DECODE_TOKENS]),
            scratch: (0..16)
                .map(|_| Line(UnsafeCell::new(ThreadScratch::default())))
                .collect(),
            barrier: SpinBarrier::default(),
            #[cfg(feature = "npu-prefill")]
            npu: None,
            verify_active_lanes: std::ptr::null_mut(),
            verify_drop_layer: std::ptr::null_mut(),
            route_forest: kernels_sys::forest::enabled(),
            verify_lane_surv: std::ptr::null(),
            verify_drop_enabled: std::ptr::null(),
            routes: RouteCapture::default(),
            verify_unique_experts_sum: AtomicU64::new(0),
            verify_unique_experts_layers: AtomicU64::new(0),
            quota_per_layer: n_exp,
            hot_slots_per_layer: 0,
            hot_tier_bytes: 0,
            total_sidecar_bytes: 0,
            cache_bytes: backing.len(),
        })
    }

    fn scheduled_outputs(
        exp: &Qwen4Experts,
        ids: &[i32],
        src: &[f32],
        phases: &[c_int],
    ) -> Vec<f32> {
        let nt = ids.len() / TOP_K;
        assert_eq!(src.len(), nt * N_EMBD);
        let mut out = vec![f32::NAN; ids.len() * N_EMBD];
        let addr = out.as_mut_ptr() as usize;
        let nth = 4;
        for &kind in phases {
            std::thread::scope(|scope| {
                for ith in 0..nth {
                    scope.spawn(move || {
                        let mut order = 0.0f32;
                        let call = FgExpertCall {
                            router: std::ptr::null(),
                            kind,
                            il: 0,
                            ith,
                            nth,
                            n_tokens: nt as c_int,
                            ids: ids.as_ptr(),
                            ids_nb1: TOP_K * 4,
                            src: src.as_ptr(),
                            src_nb1: N_EMBD * 4,
                            src_nb2: N_EMBD * 4,
                            dst: if kind == FG_EXP_BATCH_LAUNCH {
                                &mut order
                            } else {
                                addr as *mut f32
                            },
                            dst_nb1: N_EMBD * 4,
                            dst_nb2: TOP_K * N_EMBD * 4,
                        };
                        // Each worker claims disjoint output slots and joins before out is read.
                        unsafe { exp.run(&call) };
                    });
                }
            });
        }
        assert!(out.iter().all(|x| x.is_finite()));
        out
    }

    fn batch_outputs(exp: &Qwen4Experts, ids: &[i32], src: &[f32]) -> Vec<f32> {
        scheduled_outputs(exp, ids, src, &[FG_EXP_BATCH])
    }

    fn gsq_engine(gate_w: W, down_w: W) -> Box<Qwen4Experts> {
        use W::*;
        fn matrix(w: W, rows: usize, k: usize, seed: usize) -> Vec<u8> {
            let mut raw: Vec<_> = (0..rows * w.row_bytes(k))
                .map(|i| ((i * 31 + seed + i / 13) % 251) as u8)
                .collect();
            for b in raw.chunks_exact_mut(w.block().1) {
                let scale = match w {
                    Q3K => 108,
                    Q2K => 80,
                    _ => 0,
                };
                b[scale..scale + 2].copy_from_slice(&[0, 0x10]);
                if matches!(w, Q2K | Q4K | Q5K) {
                    b[scale + 2..scale + 4].copy_from_slice(&[0, 0x0c]);
                }
            }
            let layout = ExpertLayout::for_weight(w);
            let mut out = vec![0; rows * layout.row_bytes(w, k)];
            match layout {
                ExpertLayout::Raw => return raw,
                ExpertLayout::Repack8x8(q) => kernels_sys::repack(q, &raw, &mut out, rows, k),
                ExpertLayout::Lut4(kind) => {
                    // SAFETY: allocated the complete source and transcoded matrix above.
                    assert_eq!(
                        unsafe {
                            ffi::pf_lut4_transcode_rows(
                                kind,
                                k as i64,
                                rows as i64,
                                raw.as_ptr(),
                                out.as_mut_ptr(),
                            )
                        },
                        0
                    );
                }
                _ => unreachable!(),
            }
            out
        }
        let mut data = matrix(gate_w, FF_EXP, N_EMBD, 11);
        let gate_bytes = data.len();
        data.extend(matrix(gate_w, FF_EXP, N_EMBD, 37));
        let down = matrix(down_w, N_EMBD, FF_EXP, 83);
        let down_bytes = down.len();
        data.extend(down);
        let g = LayerGeom {
            gate_w,
            down_w,
            gate_layout: ExpertLayout::for_weight(gate_w),
            down_layout: ExpertLayout::for_weight(down_w),
            gate_bytes,
            down_bytes,
            slot: data.len(),
            record: data.len(),
            base_off: 0,
        };
        test_engine(g, &data.repeat(TOP_K))
    }

    #[test]
    fn shared_gate_up_matches_two_lane_projections_bitwise() {
        let act = kernels_sys::ActType::Q8K;
        let stride = act.bytes(N_EMBD);
        let mut packed = vec![0; 128 * stride];
        for (lane, dst) in packed.chunks_exact_mut(stride).enumerate() {
            let x: Vec<_> = (0..N_EMBD)
                .map(|i| ((i * 37 + lane * 13) % 257) as f32 / 128. - 1.)
                .collect();
            kernels_sys::quantize_act(act, &x, dst);
        }
        let acts: Vec<_> = packed.chunks_exact(stride).map(<[u8]>::as_ptr).collect();
        for w in [W::Q4K, W::Q5K] {
            let engine = gsq_engine(w, w);
            let g = engine.geom[0];
            let ExpertLayout::Repack8x8(qt) = g.gate_layout else {
                panic!()
            };
            // Both kernels require I8MM. Some AArch64 builds lack SMMLA.
            if !kernels_sys::mmid_tile_has(qt) {
                continue;
            }
            let gate = engine._arena.as_ref().unwrap().ptr.cast_const();
            let up = gate.wrapping_add(g.gate_bytes);
            let mut ts = ThreadScratch::default();
            for np in [16, 17, 24, 31, 32, 33, 48, 64, 128, 23] {
                ts.gate_up.fill(f32::NAN);
                ts.ensure_rows(np, act.bytes(FF_EXP));
                let mut reference = vec![f32::NAN; np * FF_EXP * 2];
                for (offset, weights) in [(0, gate), (FF_EXP, up)] {
                    let outs: Vec<_> = reference
                        .as_chunks_mut::<{ 2 * FF_EXP }>()
                        .0
                        .iter_mut()
                        .map(|pair| pair[offset..].as_mut_ptr())
                        .collect();
                    // SAFETY: each output spans FF_EXP rows in its own lane.
                    // Both complete matrices are in the live fixture arena.
                    assert!(unsafe {
                        kernels_sys::gemv_lanes_raw(qt, N_EMBD, &outs, weights, &acts[..np], FF_EXP)
                    });
                }
                // SAFETY: the fixture and scratch have the same contiguous
                // gate/up layout as the expert worker, with np packed Q8_K rows.
                unsafe {
                    Qwen4Experts::matmul_expert_gate_up(
                        w,
                        g.gate_layout,
                        N_EMBD,
                        FF_EXP,
                        gate,
                        up,
                        &acts[..np],
                        &ts.gate_ptrs,
                        &ts.up_ptrs,
                        &mut ts.xc,
                        &mut ts.xd,
                        &mut ts.pf_scratch,
                        &mut ts.sp,
                    );
                }
                for (i, (expected, got)) in reference.iter().zip(&ts.gate_up).enumerate() {
                    assert!(expected.is_finite());
                    assert_eq!(
                        expected.to_bits(),
                        got.to_bits(),
                        "{w:?} M={np} element {i}"
                    );
                }
                assert!(ts.gate_up[reference.len()..].iter().all(|v| v.is_nan()));
            }
        }
    }

    #[test]
    fn t1_completion_during_scheduling_matches_q3k_verify() {
        let exp = gsq_engine(W::Q3K, W::Q3K);
        let ids: Vec<_> = (0..TOP_K as i32).collect();
        let src: Vec<_> = (0..2 * N_EMBD)
            .map(|i| ((i * 97 % 251) as f32 - 128.) / 128.)
            .collect();
        let verify = batch_outputs(&exp, &ids.repeat(2), &src);
        let mut out = vec![f32::NAN; TOP_K * N_EMBD];
        // One worker makes even a broken plan with duplicate slots race-free.
        let call = FgExpertCall {
            router: std::ptr::null(),
            kind: FG_EXP_BATCH,
            il: 0,
            ith: 0,
            nth: 1,
            n_tokens: 1,
            ids: ids.as_ptr(),
            ids_nb1: TOP_K * 4,
            src: src.as_ptr(),
            src_nb1: N_EMBD * 4,
            src_nb2: N_EMBD * 4,
            dst: out.as_mut_ptr(),
            dst_nb1: N_EMBD * 4,
            dst_nb2: TOP_K * N_EMBD * 4,
        };
        // Force one pending entry on the planning thread. A completion
        // immediately afterwards must still use the shared two-stage path.
        let mut pending = vec![f32::NAN; verify.len()];
        let pairs = ids.repeat(2);
        PENDING_ONCE.set(true);
        // SAFETY: one synchronous worker owns both rows and their output.
        unsafe {
            exp.run(&FgExpertCall {
                n_tokens: 2,
                ids: pairs.as_ptr(),
                dst: pending.as_mut_ptr(),
                ..call
            });
            assert!((*exp.sh.get()).b_next_dn.load(Relaxed) > 0);
        }
        assert!(!PENDING_ONCE.get());
        assert!(pending
            .iter()
            .zip(&verify)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        PENDING_ONCE.set(true);
        // SAFETY: one synchronous worker owns the output and all rows above.
        unsafe { exp.run(&call) };
        assert!(!PENDING_ONCE.get());
        for (i, (a, b)) in out.iter().zip(&verify).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "element {i}: T=1 {a}, verify {b}");
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_expert_formats_require_matching_sidecar_layouts() {
        use W::*;
        for (gate, down, expected) in [
            (Q2_0, Q2K, (42, 2)),
            (Q2_0, Q2_0, (42, 42)),
            (Q2_0, Q4K, (42, 4)),
            (Q2K, Q3K, (2, 3)),
            (Q2K, Q2K, (2, 2)),
            (Q3K, Q3K, (3, 3)),
            (Q5K, Q2K, (5, 2)),
            (Iq4Xs, Q5K, (23, 5)),
        ] {
            let mut g = gsq_engine(gate, down).geom[0];
            assert_eq!(g.metal_formats(), Some(expected));
            g.down_bytes -= 1;
            assert_eq!(g.metal_formats(), None);
        }
        let mut g = gsq_engine(Q3K, Q2K).geom[0];
        g.gate_layout = ExpertLayout::Raw;
        assert_eq!(g.metal_formats(), None);
        // IQ3_S has the same 110-byte GGUF block size as Q3_K.
        g.gate_w = Iq3S;
        g.gate_layout = ExpertLayout::for_weight(Iq3S);
        assert_eq!(g.metal_formats(), None);
    }

    #[test]
    fn gsq_mixed_verify_matches_single_token() {
        use W::*;
        // Union of gate/up and down pairs in the three pinned GGUF headers.
        for (gate_w, down_w) in [
            (Q2K, Q2K),
            (Q2_0, Q2K),
            (Q2K, Q3K),
            (Q2_0, Q2_0),
            (Q2_0, Q4K),
            (Q3K, Q3K),
            (Q3K, Q2K),
            (Q2_0, Q3K),
            (Q3K, Q2_0),
            (Q5K, Q2K),
            (Iq4Xs, Iq4Xs),
            (Iq4Xs, Q4K),
            (Q3K, Iq4Xs),
            (Q4K, Q4K),
            (Q2K, Iq4Xs),
            (Q3K, Q4K),
            (Q4K, Iq4Xs),
        ] {
            let mut exp = gsq_engine(gate_w, down_w);
            let ids: Vec<_> = (0..TOP_K as i32).collect();
            let src: Vec<_> = (0..N_EMBD * MAX_DECODE_TOKENS)
                .map(|i| ((i * 97 % 251) as f32 - 128.) / 128.)
                .collect();
            let expected: Vec<_> = src
                .as_chunks::<N_EMBD>()
                .0
                .iter()
                .flat_map(|row| batch_outputs(&exp, &ids, row))
                .collect();
            assert!(expected.iter().any(|&v| v != 0.));
            for width in 1..=MAX_DECODE_TOKENS {
                exp.pools.get_mut()[0].all_warm = width % 2 == 1;
                let actual = batch_outputs(&exp, &ids.repeat(width), &src[..width * N_EMBD]);
                assert!(
                    actual == expected[..actual.len()],
                    "{gate_w:?}/{down_w:?} width {width}"
                );
            }
        }
    }

    #[cfg(feature = "npu-prefill")]
    #[test]
    fn empty_w4a8_admission_restores_native_hmx() {
        use crate::npu_prefill::{MoeHotSlice, Qwen4NpuPrefill, TestW4a8MoeModeGuard};
        let _guard = TestW4a8MoeModeGuard::set(oxn::wfmt::W4a8MoeMode::On);
        let npu = Qwen4NpuPrefill::open_for_moe_test(oxn::CAPS_ALL, 32 << 20);
        assert!(npu.moe_w4a8_active());
        let slices = npu
            .alloc_duplicate_tier(&[true; LAYERS], W4A8_SLOT_BYTES, W4A8_FLOOR, EXPERTS, 0)
            .unwrap();
        let layers = admit_w4a8_layers(&npu, &slices, W4A8_SLOT_BYTES);
        assert_eq!(layers, [false; LAYERS]);
        assert!(npu.supports_moe_ffn_w4a8());
        assert!(!npu.moe_w4a8_active());
        assert_eq!(npu.moe_w4a8_identity(), "strict");
        let (g, weights, src) = q4_fixture(TOP_K, 64, 0x08);
        let ids: Vec<_> = (0..64 * TOP_K).map(|i| (i % TOP_K) as i32).collect();
        let mut engine = test_engine(g, &weights);
        engine.npu = Some(&*npu);
        engine.layer_w4a8 = layers;
        for fast in [false, true] {
            engine.set_allow_routed_w4a8(fast);
            let before = npu.moe_calls();
            batch_outputs(&engine, &ids, &src);
            assert!(npu.moe_calls() > before);
            assert_eq!(npu.moe_failure_counts(), (0, 0, 0));
        }

        // A nonempty allocation can also have no usable layer. One valid
        // mirror must keep mixed mode and its CPU-only tail intact.
        for slots in [W4A8_FLOOR - 1, W4A8_FLOOR] {
            let npu = Qwen4NpuPrefill::open_for_moe_test(oxn::CAPS_ALL, 16 << 20);
            let slices = [
                MoeHotSlice {
                    slots: W4A8_FLOOR,
                    slot_bytes: 4096,
                    ..Default::default()
                },
                MoeHotSlice {
                    slots,
                    slot_bytes: W4A8_SLOT_BYTES,
                    ..Default::default()
                },
            ];
            let layers = admit_w4a8_layers(&npu, &slices, W4A8_SLOT_BYTES);
            assert!(!layers[0]);
            assert_eq!(layers[1], slots == W4A8_FLOOR);
            assert_eq!(npu.moe_w4a8_active(), layers[1]);
            assert_eq!(
                resolve_layer_moe_dispatch(&g, &npu, false).is_none(),
                layers[1]
            );
        }
    }

    #[cfg(feature = "npu-prefill")]
    #[test]
    fn w4a8_cpu_tail_is_bitwise_native_q4k() {
        use crate::npu_prefill::{Qwen4NpuPrefill, TestW4a8MoeModeGuard};
        let _guard = TestW4a8MoeModeGuard::set(oxn::wfmt::W4a8MoeMode::On);
        let npu = Qwen4NpuPrefill::open_for_moe_test(oxn::CAPS_ALL, 32 << 20);
        let (g, weights, src) = q4_fixture(TOP_K, 64, 0x08);
        let ids: Vec<_> = (0..64 * TOP_K).map(|i| (i % TOP_K) as i32).collect();
        let mut engine = test_engine(g, &weights);
        let expected = batch_outputs(&engine, &ids, &src);
        assert!(expected.iter().any(|&v| v != 0.));
        engine.npu = Some(&*npu);
        for (covered, fast) in [(1, true), (24, true), (40, false)] {
            // The one-layer fixture exercises a rejected layer, or an admitted
            // layer with the request switched back to strict.
            engine.layer_w4a8 = std::array::from_fn(|l| l >= LAYERS - covered);
            assert_eq!(engine.w4a8_mask().count_ones() as usize, covered);
            engine.set_allow_routed_w4a8(fast);
            let actual = batch_outputs(&engine, &ids, &src);
            assert!(actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
            assert_eq!(npu.moe_calls(), 0);
        }
    }

    #[cfg(feature = "npu-prefill")]
    #[test]
    fn grouped_w4a8_verify_reuses_hot_weights_and_returns_to_native() {
        use crate::npu_prefill::{Qwen4NpuPrefill, TestW4a8MoeModeGuard};
        let _guard = TestW4a8MoeModeGuard::set(oxn::wfmt::W4a8MoeMode::On);
        let npu = Qwen4NpuPrefill::open_for_moe_test(oxn::CAPS_ALL, 32 << 20);
        npu.use_grouped_verify_for_test();
        assert!(!npu.verify_hmx_enabled());
        let (g, weights, src) = q4_fixture(TOP_K, 8, 0x08);
        let ids = (0..TOP_K as i32).collect::<Vec<_>>().repeat(8);
        let mut engine = test_engine(g, &weights);
        let native = batch_outputs(&engine, &ids, &src);
        let stride = GROUPED_BYTES.div_ceil(4096) * 4096;
        let slices = npu
            .alloc_duplicate_tier(&[true], stride, 4, 4, 4 * stride)
            .unwrap();
        assert!(npu.verify_hmx_enabled());
        let hot = W4a8LayerHotCache::from_slice(&slices[0]);
        engine.sh.get_mut().w4a8_hot.get_mut().unwrap().push(hot);
        engine.npu = Some(&*npu);
        engine.layer_w4a8[0] = true;
        engine.set_allow_routed_w4a8(true);
        let verify = || {
            scheduled_outputs(
                &engine,
                &ids,
                &src,
                &[FG_EXP_VERIFY_LAUNCH, FG_EXP_VERIFY_WAIT],
            )
        };
        let cold = verify();
        assert_eq!(npu.moe_calls(), 1);
        assert_ne!(cold, native);
        assert_eq!(cold, verify());
        assert_eq!(npu.moe_calls(), 2);
        engine.set_allow_routed_w4a8(false);
        assert_eq!(native, batch_outputs(&engine, &ids, &src));
        assert_eq!(npu.moe_calls(), 2);
    }

    #[test]
    fn vault_q4_verify_outputs_match_resident() {
        let (g, mut weights, src) = q4_fixture(TOP_K, 16, 0x08);
        // Repeat valid packed groups of eight rows in one expert, so a
        // real Q4_K record fits the bounded fixture vault.
        let record = &mut weights[..g.slot];
        for (off, len, rows) in [
            (0, g.gate_bytes, FF_EXP),
            (g.gate_bytes, g.gate_bytes, FF_EXP),
            (2 * g.gate_bytes, g.down_bytes, N_EMBD),
        ] {
            let stride = 8 * len / rows;
            for pos in (stride..len).step_by(stride) {
                record.copy_within(off..off + stride, off + pos);
            }
        }
        let mut v = vault::Vault::new(1 << 20, false).unwrap();
        v.save(0, record);
        assert!(v.contains(0));
        let ids: Vec<_> = (0..16 * TOP_K).map(|i| (i % TOP_K) as i32).collect();
        let expected = batch_outputs(&test_engine(g, &weights), &ids, &src);
        weights[..g.slot].fill(0);
        let mut cold = test_engine(g, &weights);
        let pool = &mut cold.pools.get_mut()[0];
        pool.vault = Some(v);
        pool.map[0] = -1;
        pool.owner[0] = -1;
        pool.state[0].store(EMPTY, Release);
        let actual = batch_outputs(&cold, &ids, &src);
        assert!(expected.iter().any(|&v| v != 0.0));
        assert!(actual
            .iter()
            .zip(expected)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn q4_sidecar_half_resident_logits() {
        check_sidecar_logits(false, 64, 32, 101);
    }

    #[test]
    fn partial_verify_excludes_warm_writes_until_last_guard_drops() {
        let g = LayerGeom {
            gate_w: W::Iq3S,
            down_w: W::Iq3S,
            gate_layout: ExpertLayout::Raw,
            down_layout: ExpertLayout::Raw,
            gate_bytes: 16,
            down_bytes: 16,
            record: 48,
            slot: 4096,
            base_off: 0,
        };
        for quota in [128, 254] {
            let mut exp = test_engine(g, &vec![0; quota * g.slot]);
            // Leave the first Main slot free. Both warm fill and a demand
            // miss would choose it before either publishes its new owner.
            let pool = &mut exp.pools.get_mut()[0];
            pool.owner[0] = -1;
            pool.map[0] = -1;
            pool.state[0].store(EMPTY, Release);
            assert_eq!(pool.warm_alloc_slot(0, false), Some(0));
            for width in 1..=MAX_DECODE_TOKENS {
                let verify = exp.prewarm.pause_for_verify().unwrap();
                drop(exp.pause_prewarm());
                assert_eq!(exp.warm_step(1), WarmStepStatus::Yielded, "width {width}");
                let pool = &mut exp.pools.get_mut()[0];
                assert!(pool.protect_verify(width as u64, (0..width * TOP_K).map(|i| i % 100)));
                assert_eq!(pool.owner[0], -1);
                drop(verify);
            }
            assert_eq!(exp.warm_step(1), WarmStepStatus::Issued(1));
            assert_eq!(exp.pools.get_mut()[0].owner[0], 0);
        }
    }

    #[test]
    fn width_25_fetch_defers_oversized_union_to_batch() {
        check_sidecar_logits(false, 34, 32, 25);
    }

    #[cfg(feature = "npu-prefill")]
    #[test]
    fn q4_sidecar_hybrid_logits() {
        check_sidecar_logits(true, 64, 32, 101);
    }

    #[cfg(feature = "npu-prefill")]
    #[test]
    fn q4_sidecar_hybrid_single_wave_logits() {
        check_sidecar_logits(true, 128, 120, 101);
    }

    #[cfg(feature = "npu-prefill")]
    #[test]
    #[ignore = "full 256-expert sidecar and two arenas require about 1.5 GiB"]
    fn q4_sidecar_gate_quotas() {
        for slots in [235, 244] {
            check_sidecar_logits(true, EXPERTS, slots, 193);
        }
    }

    fn check_sidecar_logits(hybrid: bool, experts: usize, slots: usize, nt: usize) {
        use std::os::fd::IntoRawFd;
        #[cfg(feature = "npu-prefill")]
        let make_npu = || {
            hybrid.then(|| {
                crate::npu_prefill::Qwen4NpuPrefill::open_for_moe_test(oxn::CAPS_ALL, 16 << 20)
            })
        };
        #[cfg(feature = "npu-prefill")]
        let (npu, cold_npu) = (make_npu(), make_npu());
        // A hot expert (>96 pairs) exercises LPT slicing. The other slots force
        // three or more IO waves with a half-size pool, including real misses.
        let (g, weights, src) = q4_fixture(experts, nt, 0x08); // d = 2^-13 keeps FP16 finite
        let ids: Vec<_> = (0..nt * TOP_K)
            .map(|i| {
                if i % TOP_K == 0 {
                    0
                } else {
                    1 + (i % (experts - 1)) as i32
                }
            })
            .collect();
        let tmp = std::env::temp_dir().join(format!(
            "oxe-q4-parity-{}-{hybrid}-{slots}",
            std::process::id()
        ));
        let mut f = File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&tmp)
            .unwrap();
        let mut cold = test_engine(g, &weights[..slots * g.slot]);
        let direct = crate::uring::open_direct(&tmp);
        std::fs::remove_file(tmp).unwrap();
        std::io::Write::write_all(&mut f, &weights).unwrap();
        f.sync_data().unwrap();
        eprintln!(
            "sidecar {slots}/{experts} hybrid={hybrid} direct={}",
            direct.is_ok()
        );
        cold.sidecar_fd = direct.unwrap_or_else(|_| f.into_raw_fd());
        cold.io_thread = Some(io::spawn(
            Arc::clone(&cold.io),
            IoConfig {
                qd: 16,
                prefetch_qd: 8,
                cpu: None,
            },
        ));
        let mut warm = test_engine(g, &weights);
        warm.pools.get_mut()[0].all_warm = true;
        #[cfg(feature = "npu-prefill")]
        if let Some(npu) = npu.as_deref() {
            warm.npu = Some(npu);
            cold.npu = Some(cold_npu.as_deref().unwrap());
        }
        let reference = batch_outputs(&warm, &ids, &src);
        let streamed = if nt <= MAX_DECODE_TOKENS {
            scheduled_outputs(&cold, &ids, &src, &[FG_EXP_FETCH, FG_EXP_BATCH])
        } else {
            batch_outputs(&cold, &ids, &src)
        };
        assert!(cold.sh.get_mut().b_n_waves >= 3);
        // Fixed router weights and an eight-row Q4_K output projection.
        let logits = |rows: &[f32]| {
            let mut x = vec![0.0; N_EMBD];
            let mut xq = vec![0; kernels_sys::ActType::Q8K.bytes(N_EMBD)];
            let mut scores = [0.0; 8];
            let head = &weights[..8 * kernels_sys::QType::Q4K.row_bytes(N_EMBD)];
            let mut bits = Vec::new();
            #[expect(clippy::chunks_exact_to_as_chunks)]
            for row in rows.chunks_exact(TOP_K * N_EMBD) {
                x.fill(0.0);
                for (slot, y) in row.chunks_exact(N_EMBD).enumerate() {
                    for (v, &z) in x.iter_mut().zip(y) {
                        *v += z * ((slot + 1) as f32 / 36.0);
                    }
                }
                kernels_sys::quantize_act(kernels_sys::ActType::Q8K, &x, &mut xq);
                kernels_sys::gemv(kernels_sys::QType::Q4K, N_EMBD, &mut scores, head, &xq);
                assert!(scores.iter().all(|s| s.is_finite()));
                bits.extend(scores.map(f32::to_bits));
            }
            bits
        };
        let expected = logits(&reference);
        assert_eq!(expected.len(), nt * 8);
        assert!(expected.windows(2).any(|w| w[0] != w[1]));
        let check = |actual: &[f32]| {
            assert_eq!(actual.len(), reference.len());
            if let Some(i) = actual
                .iter()
                .zip(&reference)
                .position(|(a, b)| a.to_bits() != b.to_bits())
            {
                panic!("expert element {i}: {} vs {}", actual[i], reference[i]);
            }
            assert_eq!(logits(actual), expected);
        };
        check(&streamed);
        if hybrid {
            #[cfg(feature = "npu-prefill")]
            {
                let assigned = npu.as_ref().unwrap().moe_experts();
                assert!(assigned > 0);
                let cold_npu = cold_npu.as_ref().unwrap();
                assert_eq!(cold_npu.moe_experts(), assigned);
                check(&scheduled_outputs(
                    &cold,
                    &ids,
                    &src,
                    &[FG_EXP_BATCH_LAUNCH, FG_EXP_BATCH_WAIT],
                ));
                check(&scheduled_outputs(
                    &cold,
                    &ids,
                    &src,
                    &[
                        FG_EXP_BATCH_PREP_STEAL,
                        FG_EXP_BATCH_LAUNCH,
                        FG_EXP_BATCH_HMX_COLLECT,
                        FG_EXP_BATCH_TAIL,
                    ],
                ));
                assert_eq!(cold_npu.moe_experts(), 3 * assigned);
            }
            return;
        }
        for width in [16, 1] {
            let mut out = Vec::new();
            for (routes, x) in ids.chunks(width * TOP_K).zip(src.chunks(width * N_EMBD)) {
                out.extend(batch_outputs(&cold, routes, x));
            }
            check(&out);
        }
    }

    #[test]
    fn verify_t12_and_t16_all_warm_l1_fused_and_mid_verify_lane_drop_bitwise() {
        // 16 distinct resident experts: lanes 0..9 share experts 0..8 (giving >= 9 pairs per
        // expert so `pairs.chunks(8)` splits into 2 chunks!), lane 9 (for T=12) or lane 10
        // (for T=16) introduces 6 new unique experts [8..14] to trigger Mid-Verify Lane Drop.
        const N_EXP: usize = 16;
        let (g, backing, src) = q4_fixture(N_EXP, MAX_DECODE_TOKENS, 0x34);
        let gate_qt = kernels_sys::QType::Q4K;
        let down_qt = gate_qt;
        let gate_bytes = g.gate_bytes;
        let slot_sz = g.slot;
        let mut exp = test_engine(g, &backing);
        let active_lanes = std::sync::atomic::AtomicI32::new(MAX_DECODE_TOKENS as i32);
        let lane_surv = UnsafeCell::new([1.0f32; MAX_DECODE_TOKENS]);
        let drop_enabled = AtomicU8::new(0);

        unsafe {
            exp.set_verify_drop_handles(
                (&active_lanes as *const std::sync::atomic::AtomicI32)
                    .cast_mut()
                    .cast::<i32>(),
                (*lane_surv.get()).as_ptr(),
                (&drop_enabled as *const AtomicU8).cast::<u8>(),
            );
        }

        for (nt, drop_at) in [(12usize, 9usize), (16usize, 10usize)] {
            // Build per-token routing table:
            // - lanes 0..drop_at use experts [0..8] (rotated per token so experts 0..8 each get >= 9 pairs)
            // - lane drop_at introduces 6 new unique experts [8, 9, 10, 11, 12, 13] + [0, 1]
            // - remaining lanes use [0, 1, 2, 3, 14, 15, 6, 7]
            let mut ids = vec![0i32; nt * TOP_K];
            for t in 0..nt {
                let row = &mut ids[t * TOP_K..(t + 1) * TOP_K];
                if t < drop_at {
                    #[expect(clippy::needless_range_loop)]
                    for s in 0..TOP_K {
                        row[s] = ((s + t) % 8) as i32;
                    }
                } else if t == drop_at {
                    row.copy_from_slice(&[8, 9, 10, 11, 12, 13, 0, 1]);
                } else {
                    row.copy_from_slice(&[0, 1, 2, 3, 14, 15, 6, 7]);
                }
            }

            // Compute exact reference for every (token, slot) via `kernels_sys::gemv_raw`.
            let mut want = vec![0f32; nt * TOP_K * N_EMBD];
            let mut xq_ref = vec![0u8; kernels_sys::ActType::Q8K.bytes(N_EMBD)];
            let mut gate = vec![0f32; FF_EXP];
            let mut up = vec![0f32; FF_EXP];
            let mut act = vec![0f32; FF_EXP];
            let mut aq = vec![0u8; kernels_sys::ActType::Q8K.bytes(FF_EXP)];
            for t in 0..nt {
                unsafe {
                    kernels_sys::quantize_row_raw(
                        kernels_sys::ActType::Q8K,
                        src[t * N_EMBD..].as_ptr(),
                        xq_ref.as_mut_ptr(),
                        N_EMBD,
                    );
                }
                for s in 0..TOP_K {
                    let e = ids[t * TOP_K + s] as usize;
                    let ent = unsafe { backing.as_ptr().add(e * slot_sz) };
                    unsafe {
                        kernels_sys::gemv_raw(
                            gate_qt,
                            N_EMBD,
                            gate.as_mut_ptr(),
                            ent,
                            xq_ref.as_ptr(),
                            FF_EXP,
                        );
                        kernels_sys::gemv_raw(
                            gate_qt,
                            N_EMBD,
                            up.as_mut_ptr(),
                            ent.add(gate_bytes),
                            xq_ref.as_ptr(),
                            FF_EXP,
                        );
                        fg_vec_swiglu(
                            FF_EXP as c_int,
                            act.as_mut_ptr(),
                            gate.as_ptr(),
                            up.as_ptr(),
                        );
                        kernels_sys::quantize_row_raw(
                            kernels_sys::ActType::Q8K,
                            act.as_ptr(),
                            aq.as_mut_ptr(),
                            FF_EXP,
                        );
                        kernels_sys::gemv_raw(
                            down_qt,
                            FF_EXP,
                            want[(t * TOP_K + s) * N_EMBD..].as_mut_ptr(),
                            ent.add(2 * gate_bytes),
                            aq.as_ptr(),
                            N_EMBD,
                        );
                    }
                }
            }
            assert!(want.iter().all(|v| v.is_finite()));

            for all_warm in [true, false] {
                for (do_drop, priced) in [(false, false), (true, false), (true, true)] {
                    exp.route_forest = priced;
                    // Only full-residency `all_warm=true` triggers `delta_exp >= 6` with all experts resident;
                    // for `all_warm=false` with all experts resident, `delta_miss == 0` so no drop occurs.
                    let expect_nt = if (all_warm || priced) && do_drop {
                        drop_at
                    } else {
                        nt
                    };
                    unsafe {
                        let surv_mut = &mut *lane_surv.get();
                        for (t, slot) in surv_mut.iter_mut().enumerate() {
                            *slot = if t < drop_at { 0.90 } else { 0.15 };
                        }
                    }
                    drop_enabled.store(u8::from(do_drop), Release);

                    for &nth in &[1usize, 4, 8, 13] {
                        unsafe {
                            (&mut *exp.pools.get())[0].all_warm = all_warm;
                            let sh = &mut *exp.sh.get();
                            sh.b_wave_bounds.clear();
                            sh.b_n_waves = 0;
                            sh.b_prep_nt = 0;
                        }
                        active_lanes.store(nt as i32, Release);

                        let mut got = vec![f32::NAN; nt * TOP_K * N_EMBD];
                        let got_addr = got.as_mut_ptr() as usize;
                        let src_addr = src.as_ptr() as usize;
                        let ids_addr = ids.as_ptr() as usize;
                        let exp_ref = &*exp;
                        std::thread::scope(|sc| {
                            for ith in 0..nth {
                                sc.spawn(move || {
                                    let call = FgExpertCall {
                                        router: std::ptr::null(),
                                        kind: FG_EXP_BATCH,
                                        il: 0,
                                        ith: ith as c_int,
                                        nth: nth as c_int,
                                        n_tokens: nt as c_int,
                                        ids: ids_addr as *const i32,
                                        ids_nb1: TOP_K * std::mem::size_of::<i32>(),
                                        src: src_addr as *const f32,
                                        src_nb1: N_EMBD * std::mem::size_of::<f32>(),
                                        src_nb2: N_EMBD * std::mem::size_of::<f32>(),
                                        dst: got_addr as *mut f32,
                                        dst_nb1: N_EMBD * std::mem::size_of::<f32>(),
                                        dst_nb2: TOP_K * N_EMBD * std::mem::size_of::<f32>(),
                                    };
                                    unsafe {
                                        exp_ref.run(&call);
                                    }
                                });
                            }
                        });

                        let (got_n_waves, got_bounds_empty, got_prep_nt) = unsafe {
                            let sh = &*exp.sh.get();
                            (sh.b_n_waves, sh.b_wave_bounds.is_empty(), sh.b_prep_nt)
                        };
                        if all_warm {
                            assert_eq!(
                                got_n_waves, 0,
                                "T={nt} all_warm must take 1-barrier L1-fused fast path (not 3-barrier fallback)"
                            );
                            assert!(got_bounds_empty, "T={nt} all_warm must skip wave planning");
                        } else {
                            assert_eq!(
                                got_n_waves, 1,
                                "T={nt} partial-residency single-wave verify must run 1 wave"
                            );
                            let sh = unsafe { &*exp.sh.get() };
                            assert!(sh.b_w0_all_ready);
                            assert_eq!(
                                sh.b_next_dn.load(Relaxed),
                                0,
                                "fused verify bypasses the shared down queue"
                            );
                        }
                        assert_eq!(
                            got_prep_nt, expect_nt,
                            "T={nt} all_warm={all_warm} do_drop={do_drop} nth={nth} b_prep_nt mismatch"
                        );
                        assert_eq!(
                            active_lanes.load(Acquire) as usize,
                            expect_nt,
                            "T={nt} all_warm={all_warm} do_drop={do_drop} nth={nth} active_lanes mismatch"
                        );
                        let active_elems = expect_nt * TOP_K * N_EMBD;
                        assert_eq!(
                            got[..active_elems]
                                .iter()
                                .map(|v| v.to_bits())
                                .collect::<Vec<_>>(),
                            want[..active_elems]
                                .iter()
                                .map(|v| v.to_bits())
                                .collect::<Vec<_>>(),
                            "T={nt} all_warm={all_warm} do_drop={do_drop} nth={nth} active lanes not bit-exact"
                        );
                        assert!(
                            got[active_elems..].iter().all(|v| v.is_nan()),
                            "T={nt} dropped lanes must remain untouched"
                        );
                    }
                }
            }
        }
    }

    #[cfg(feature = "npu-prefill")]
    #[test]
    fn prefill_hmx_membership_survives_235_244_and_full_residency() {
        // 250 active experts as in layer zero of the 5504-token replay.
        // Include tied counts and hot IDs near the end of the file.
        let buckets: Vec<Vec<_>> = (0..250)
            .map(|e| (0..(4 + e % 32)).map(|t| (t, 0)).collect())
            .collect();
        let npu =
            crate::npu_prefill::Qwen4NpuPrefill::open_for_moe_test(oxn::MOE_CAP_FFN, 32 << 20);
        let st = npu.moe_staging().unwrap();
        let kind = oxn::MOE_KIND_LUT4_IQ4_XS;
        let bytes = 2 * oxn::moe_matrix_bytes(kind, FF_EXP as u32, N_EMBD as u32)
            + oxn::moe_matrix_bytes(kind, N_EMBD as u32, FF_EXP as u32);
        let state = AtomicU8::new(READY);
        // Planning reads slot metadata only.
        let entry = Entry {
            state: &state,
            ..Entry::EMPTY
        };
        // Match the overlap policy used by plan_moe_waves on this host.
        let pct = resolve_moe_pct(std::env::var("OXE_NPU_MOE_PCT").ok().as_deref(), true, 12);
        let mut reference = Vec::new();
        for (quota, rotation) in [(256, 0), (235, 37), (244, 129)] {
            let mut ids: Vec<u32> = (0..250).collect();
            ids.rotate_left(rotation);
            let prefix = if quota == 256 {
                sort_by_pairs(&mut ids, &buckets);
                ids.len()
            } else {
                streaming_hmx_prefix(&mut ids, &buckets, pct, quota - 12)
            };
            assert!(prefix > 4);
            let pairs: Vec<_> = ids.iter().map(|&id| buckets[id as usize].clone()).collect();
            // First wave on a cold cache may hold exactly the prefix.
            let ready = vec![entry; prefix];
            let waves =
                plan_moe_waves(&pairs, &ready, st, false, bytes, kind, kind, 12, true, true);
            let mut members: Vec<_> = waves
                .iter()
                .flat_map(|w| w.locals.iter().map(|&i| ids[i]))
                .collect();
            members.sort_unstable();
            if quota == 256 {
                assert!(!members.is_empty());
                reference = members;
            } else {
                assert_eq!(members.len(), prefix);
                assert_eq!(members, reference);
                assert_eq!(streaming_hmx_prefix(&mut ids, &buckets, pct, prefix - 1), 0);
            }
        }
    }

    #[cfg(feature = "npu-prefill")]
    #[test]
    fn plan_moe_waves_checks_hmx_membership_across_widths_and_residency() {
        let gk = oxn::MOE_KIND_LUT4_IQ4_XS;
        let dk = oxn::MOE_KIND_LUT4_IQ4_XS;
        let gate_bytes = oxn::moe_matrix_bytes(gk, FF_EXP as u32, N_EMBD as u32);
        let down_bytes = oxn::moe_matrix_bytes(dk, N_EMBD as u32, FF_EXP as u32);
        let exp_w_bytes = 2 * gate_bytes + down_bytes;
        let slot_sz = exp_w_bytes.div_ceil(4096) * 4096;

        let npu = crate::npu_prefill::Qwen4NpuPrefill::open_for_moe_test(
            oxn::MOE_CAP_FFN | oxn::MOE_CAP_PER_EXPERT_WSLOT,
            32 << 20,
        );
        let st = npu.moe_staging().unwrap();
        let ready_state = AtomicU8::new(READY);
        let mut buf = vec![0u8; 25 * slot_sz];
        let entries_zc: Vec<Entry> = (0..25)
            .map(|i| Entry {
                ptr: unsafe { buf.as_mut_ptr().add(i * slot_sz) },
                state: &ready_state as *const AtomicU8,
                npu_slot: if i < 12 { 1 } else { NO_NPU_SLOT },
                npu_off: (i * slot_sz) as u32,
            })
            .collect();
        let entries_no_zc: Vec<Entry> = entries_zc
            .iter()
            .map(|e| Entry {
                npu_slot: NO_NPU_SLOT,
                npu_off: 0,
                ..*e
            })
            .collect();

        // 20 experts x 20 tokens (= 400 pairs) + 5 tiny experts x 2 tokens (= 10 pairs, np < 4).
        // Total pairs = 410.
        // 86% selects the first 18 experts. The wide override of 80% selects 17.
        let mut pairs: Vec<Vec<(u32, u32)>> = (0..20)
            .map(|e| (0..20u32).map(|t| (t, (e % TOP_K) as u32)).collect())
            .collect();
        for e in 20..25 {
            pairs.push((0..2u32).map(|t| (t, (e % TOP_K) as u32)).collect());
        }

        // The compatibility default and fixed policy must have distinct
        // identities exactly when their arithmetic differs.
        assert_eq!(moe_split_identity(None, 8), "86/72");
        assert_eq!(moe_split_identity(Some("wide"), 8), "80/60");
        assert_eq!(moe_split_identity(None, 12), "86/72");
        assert_eq!(moe_split_identity(Some("75"), 12), "75/75");
        assert_eq!(resolve_moe_pct(None, true, 8), 86);
        assert_eq!(resolve_moe_pct(None, true, 12), 86);
        assert_eq!(resolve_moe_pct(None, false, 8), 72);
        assert_eq!(resolve_moe_pct(None, false, 12), 72);
        assert_eq!(resolve_moe_pct(Some("75"), true, 8), 75);
        assert_eq!(resolve_moe_pct(Some("0"), true, 8), 1);
        assert_eq!(resolve_moe_pct(Some("150"), false, 12), 100);
        assert_eq!(resolve_moe_pct(Some("bad"), true, 8), 86);

        for nth in [4, 6, 8, 9, 10, 11, 12] {
            let fixed = Some("stable");
            assert_eq!(moe_split_identity(fixed, nth), "86/72");
            let mut ids: Vec<_> = (0..25).rev().collect();
            let count =
                streaming_hmx_prefix(&mut ids, &pairs, resolve_moe_pct(fixed, true, nth), 25);
            assert_eq!(&ids[..count], &(0..18).collect::<Vec<_>>());
            let w_zc = plan_moe_waves(
                &pairs,
                &entries_zc,
                st,
                true,
                exp_w_bytes,
                gk,
                dk,
                nth,
                true,
                true,
            );
            let w_no = plan_moe_waves(
                &pairs,
                &entries_no_zc,
                st,
                true,
                exp_w_bytes,
                gk,
                dk,
                nth,
                true,
                true,
            );
            for waves in [w_zc, w_no] {
                let mut locals: Vec<_> = waves
                    .iter()
                    .flat_map(|w| w.locals.iter().copied())
                    .collect();
                locals.sort_unstable();
                let expected = 18;
                assert_eq!(locals, (0..expected).collect::<Vec<_>>(), "nth={nth}");
            }
        }
    }

    #[test]
    fn gdn_chunked_c64_and_gram_selftest() {
        extern "C" {
            fn fg_selftest_gdn_chunked(nth: c_int) -> c_int;
        }
        assert_eq!(unsafe { fg_selftest_gdn_chunked(1) }, 0);
        assert_eq!(unsafe { fg_selftest_gdn_chunked(8) }, 0);
    }

    #[test]
    fn moe_prune_cpp_selftest_and_nan_guard() {
        extern "C" {
            fn fg_selftest_moe_prune(nth: c_int) -> c_int;
        }
        assert_eq!(
            unsafe { fg_selftest_moe_prune(1) },
            0,
            "Lever B MoE prune C++ selftest failed at nth=1"
        );
        assert_eq!(
            unsafe { fg_selftest_moe_prune(8) },
            0,
            "Lever B MoE prune C++ selftest failed at nth=8"
        );
    }

    #[test]
    fn gdn_verify_slab_selftest() {
        extern "C" {
            fn fg_selftest_gdn_verify_slab(nth: c_int) -> c_int;
        }
        assert_eq!(
            unsafe { fg_selftest_gdn_verify_slab(1) },
            0,
            "GDN verify slab C++ selftest failed at nth=1"
        );
        assert_eq!(
            unsafe { fg_selftest_gdn_verify_slab(8) },
            0,
            "GDN verify slab C++ selftest failed at nth=8"
        );
    }

    #[test]
    fn qsa_fast_topk_selftest() {
        extern "C" {
            fn fg_selftest_qsa_fast_topk(nth: c_int) -> c_int;
        }
        assert_eq!(
            unsafe { fg_selftest_qsa_fast_topk(1) },
            0,
            "QSA fast top-k C++ selftest failed at nth=1"
        );
        assert_eq!(
            unsafe { fg_selftest_qsa_fast_topk(8) },
            0,
            "QSA fast top-k C++ selftest failed at nth=8"
        );
    }

    #[test]
    fn verify_relax_v2_and_skip_y_selftest() {
        crate::graph::ensure_repack_ops();
        extern "C" {
            fn fg_selftest_verify_relax(nth: c_int) -> c_int;
        }
        assert_eq!(
            unsafe { fg_selftest_verify_relax(1) },
            0,
            "Verify relax v2 / skip-Y C++ selftest failed at nth=1"
        );
        assert_eq!(
            unsafe { fg_selftest_verify_relax(8) },
            0,
            "Verify relax v2 / skip-Y C++ selftest failed at nth=8"
        );
    }

    #[test]
    fn pruned_expert_slots_skipped_cleanly_in_t1_and_verify() {
        // 1. Mid-verify lane drop helper skips pruned `EXPERTS` sentinel slots without false drops.
        let surv = [1.0f32, 0.90, 0.70, 0.20];
        let kept = decide_mid_verify_active_lanes(
            4,
            true,
            &surv,
            |t| {
                if t == 3 {
                    // Only 5 unique experts + 3 pruned sentinels -> delta_exp = 5 (< 6) -> stays active!
                    [100, 101, 102, 103, 104, EXPERTS, EXPERTS, EXPERTS]
                } else {
                    [
                        t * 8,
                        t * 8 + 1,
                        t * 8 + 2,
                        t * 8 + 3,
                        t * 8 + 4,
                        t * 8 + 5,
                        EXPERTS,
                        EXPERTS,
                    ]
                }
            },
            |_| true,
        );
        assert_eq!(
            kept, 4,
            "pruned slots must not count toward novel expert delta"
        );

        // 2. End-to-end `Qwen4Experts::run` with pruned slots (`e = -1`) in both `nt = 1`
        //    (`run_t1_l1_fused` + non-`all_warm`) and `nt = 4` verify (`all_warm` bucket shrink):
        //    active slots match exact reference bitwise and pruned slots are never touched (stay NAN).
        let gate_w = W::Q4K;
        let down_w = W::Q5K;
        let gate_layout = ExpertLayout::for_weight(gate_w);
        let down_layout = ExpertLayout::for_weight(down_w);
        let gate_qt = kernels_sys::QType::Q4K;
        let down_qt = kernels_sys::QType::Q5K;
        let gate_bytes = FF_EXP * gate_layout.row_bytes(gate_w, N_EMBD);
        let down_bytes = N_EMBD * down_layout.row_bytes(down_w, FF_EXP);
        let record = 2 * gate_bytes + down_bytes;
        let slot_sz = record.next_multiple_of(4096);

        let mut seed = 0x51a7_u64;
        let next_u64 = |s: &mut u64| {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *s
        };
        let next_f32 = |s: &mut u64| ((next_u64(s) >> 40) as f32) * (2.0 / 16_777_216.0) - 1.0;
        let make_repacked =
            |qt: kernels_sys::QType, rows: usize, k: usize, s: &mut u64| -> Vec<u8> {
                let rb = qt.row_bytes(k);
                let mut raw = vec![0u8; rows * rb];
                for b in &mut raw {
                    *b = (next_u64(s) >> 56) as u8;
                }
                let nb = k / 256;
                let bb = qt.block_bytes();
                for r in 0..rows {
                    for b in 0..nb {
                        let off = r * rb + b * bb;
                        raw[off] = 0x00;
                        raw[off + 1] = 0x34; // d = 0.25
                        raw[off + 2] = 0x00;
                        raw[off + 3] = 0x30; // dmin = 0.125
                    }
                }
                let mut packed = vec![0u8; raw.len()];
                kernels_sys::repack(qt, &raw, &mut packed, rows, k);
                packed
            };

        // Allocate backing for 6 distinct resident experts (slots 0..6); slots 6..8 are pruned (-1).
        let active_ids: [i32; 6] = [5, 22, 61, 104, 177, 233];
        let mut backing = vec![0u8; 6 * slot_sz];
        for slot in 0..6 {
            let g_p = make_repacked(gate_qt, FF_EXP, N_EMBD, &mut seed);
            let u_p = make_repacked(gate_qt, FF_EXP, N_EMBD, &mut seed);
            let d_p = make_repacked(down_qt, N_EMBD, FF_EXP, &mut seed);
            let base = slot * slot_sz;
            backing[base..base + gate_bytes].copy_from_slice(&g_p);
            backing[base + gate_bytes..base + 2 * gate_bytes].copy_from_slice(&u_p);
            backing[base + 2 * gate_bytes..base + 2 * gate_bytes + down_bytes]
                .copy_from_slice(&d_p);
        }

        let mut src = vec![0f32; 4 * N_EMBD];
        for v in &mut src {
            *v = next_f32(&mut seed) * 1.5;
        }
        let geom = vec![LayerGeom {
            gate_w,
            down_w,
            gate_layout,
            down_layout,
            gate_bytes,
            down_bytes,
            record,
            slot: slot_sz,
            base_off: 0,
        }];
        let mut pool = LayerPool::new(slot_sz, 6, backing.as_mut_ptr());
        for (slot, &e) in active_ids.iter().enumerate() {
            pool.map[e as usize] = slot as i32;
            pool.owner[slot] = e;
            pool.state[slot].store(READY, Release);
        }
        pool.all_warm = true;

        let exp = Qwen4Experts {
            attn: Default::default(),
            stq: Default::default(),
            lowrank: None,
            geom,
            pools: UnsafeCell::new(vec![pool]),
            _arena: None,
            sidecar_fd: -1,
            io: Arc::new(IoQueue::new()),
            io_thread: None,
            prewarm: Arc::new(PrewarmCtl::new()),
            prewarm_thread: None,
            sh: UnsafeCell::new(Shared {
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                metal_done: false,
                stamp: 1,
                dec_entries: Vec::new(),
                substitutes: Vec::new(),
                dec_order: [0, 1, 2, 3, 4, 5, 6, 7],
                dec_active: 0,
                dec_all_ready: false,
                dec_ids: Vec::new(),
                dec_xq: Vec::new(),
                t1_gate: vec![0.0; TOP_K * FF_EXP],
                t1_up: vec![0.0; TOP_K * FF_EXP],
                t1_aq: vec![0u8; TOP_K * kernels_sys::ActType::Q8K.bytes(FF_EXP)],
                b_xq: Vec::new(),
                b_buckets: (0..EXPERTS).map(|_| Vec::new()).collect(),
                b_first_seen: Vec::new(),
                b_resident: Vec::new(),
                b_missing: Vec::new(),
                b_experts: Vec::new(),
                b_pairs: (0..EXPERTS).map(|_| Vec::new()).collect(),
                lm_cpu: Vec::new(),
                lm_cuts: Vec::new(),
                b_work: Vec::new(),
                b_wave_entries: [Vec::new(), Vec::new()],
                b_wave_bounds: Vec::new(),
                b_n_waves: 0,
                b_grouped: false,
                b_global_hmx: 0,
                b_wave_stamp: [0, 0],
                b_bypass: false,
                b_w0_all_ready: false,
                b_next_idx: AtomicUsize::new(0),
                b_next_dn: AtomicUsize::new(0),
                b_claimed: Vec::new(),
                b_io_reqs: Vec::new(),
                fetched_layer: usize::MAX,
                fetched_nt: 0,
                fetched_stamp: 0,
                promote_tmp: Vec::new(),
                spec_prefetch: SpecPrefetcher::new(),
                b_prep_layer: usize::MAX,
                b_prep_nt: 0,
                b_skip_mask: Vec::new(),
                b_skip_scores: Vec::new(),
                b_skip_ranked: Vec::new(),
                b_skip_active: false,
                b_skip_zeroed: false,
                b_skip_gen: 0,
                b_layer_pos_off: [0; LAYERS],
                #[cfg(feature = "npu-prefill")]
                moe_waves: Vec::new(),
                #[cfg(feature = "npu-prefill")]
                npu_moe_staging: None,
                #[cfg(feature = "npu-prefill")]
                moe_gather_rows: false,
                #[cfg(feature = "npu-prefill")]
                moe_x_failed: AtomicBool::new(false),
                #[cfg(feature = "npu-prefill")]
                moe_w_caches: Mutex::new(Vec::new()),
                #[cfg(feature = "npu-prefill")]
                w4a8_hot: Mutex::new(Vec::new()),
                #[cfg(feature = "npu-prefill")]
                w4a8_host_bank: Mutex::new(None),
            }),
            #[cfg(feature = "npu-prefill")]
            layer_w4a8: [false; LAYERS],
            #[cfg(feature = "npu-prefill")]
            allow_routed_w4a8: AtomicBool::new(false),
            dec_verify_xq: UnsafeCell::new([[0u8; 8 * 292]; MAX_DECODE_TOKENS]),
            scratch: Vec::new(),
            barrier: SpinBarrier::default(),
            #[cfg(feature = "npu-prefill")]
            npu: None,
            verify_active_lanes: std::ptr::null_mut(),
            verify_drop_layer: std::ptr::null_mut(),
            route_forest: kernels_sys::forest::enabled(),
            verify_lane_surv: std::ptr::null(),
            verify_drop_enabled: std::ptr::null(),
            routes: RouteCapture::default(),
            verify_unique_experts_sum: AtomicU64::new(0),
            verify_unique_experts_layers: AtomicU64::new(0),
            quota_per_layer: 6,
            hot_slots_per_layer: 0,
            hot_tier_bytes: 0,
            total_sidecar_bytes: 0,
            cache_bytes: backing.len(),
        };

        // Test nt = 1 (`run_t1_l1_fused` at nth = 1, 4, 6, 8) with 2 pruned slots (-1):
        let ids_t1: [i32; TOP_K] = [5, 22, 61, 104, 177, 233, -1, -1];
        let mut ref_t1 = vec![f32::NAN; TOP_K * N_EMBD];
        for (all_warm, nth) in [(true, 1usize), (true, 4), (true, 6), (true, 8), (false, 4)] {
            unsafe {
                (&mut *exp.pools.get())[0].all_warm = all_warm;
            }
            let mut got = vec![f32::NAN; TOP_K * N_EMBD];
            let got_ptr = got.as_mut_ptr() as usize;
            let src_ptr = src.as_ptr() as usize;
            let ids_ptr = ids_t1.as_ptr() as usize;
            std::thread::scope(|sc| {
                for ith in 0..nth {
                    let exp_ref = &exp;
                    sc.spawn(move || {
                        let call = FgExpertCall {
                            router: std::ptr::null(),
                            il: 0,
                            kind: FG_EXP_BATCH,
                            n_tokens: 1,
                            ith: ith as c_int,
                            nth: nth as c_int,
                            src: src_ptr as *const f32,
                            src_nb1: N_EMBD * 4,
                            src_nb2: N_EMBD * 4,
                            ids: ids_ptr as *const i32,
                            ids_nb1: TOP_K * 4,
                            dst: got_ptr as *mut f32,
                            dst_nb1: N_EMBD * 4,
                            dst_nb2: TOP_K * N_EMBD * 4,
                        };
                        unsafe {
                            exp_ref.run(&call);
                        }
                    });
                }
            });
            for s in 0..6 {
                let row = &got[s * N_EMBD..(s + 1) * N_EMBD];
                assert!(
                    row.iter().all(|v| v.is_finite()),
                    "active slot {s} must be finite"
                );
            }
            for s in 6..TOP_K {
                let row = &got[s * N_EMBD..(s + 1) * N_EMBD];
                assert!(
                    row.iter().all(|v| v.is_nan()),
                    "pruned slot {s} must remain untouched"
                );
            }
            if all_warm && nth == 1 {
                ref_t1.copy_from_slice(&got);
            } else {
                for s in 0..6 {
                    assert_eq!(
                        &got[s * N_EMBD..(s + 1) * N_EMBD],
                        &ref_t1[s * N_EMBD..(s + 1) * N_EMBD],
                        "t1 pruned mismatch at all_warm={all_warm} nth={nth} slot={s}"
                    );
                }
            }
        }

        // Test nt = 4 verify (`all_warm` bucket shrink): only 6 distinct experts scheduled!
        unsafe {
            (&mut *exp.pools.get())[0].all_warm = true;
        }
        let ids_t4: [i32; 4 * TOP_K] = [
            5, 22, 61, 104, 177, 233, -1, -1, 22, 61, 104, 177, 233, 5, -1, -1, 61, 104, 177, 233,
            5, 22, -1, -1, 104, 177, 233, 5, 22, 61, -1, -1,
        ];
        let mut got_t4 = vec![f32::NAN; 4 * TOP_K * N_EMBD];
        let got_ptr = got_t4.as_mut_ptr() as usize;
        let src_ptr = src.as_ptr() as usize;
        let ids_ptr = ids_t4.as_ptr() as usize;
        let nth = 4usize;
        std::thread::scope(|sc| {
            for ith in 0..nth {
                let exp_ref = &exp;
                sc.spawn(move || {
                    let call = FgExpertCall {
                        router: std::ptr::null(),
                        il: 0,
                        kind: FG_EXP_BATCH,
                        n_tokens: 4,
                        ith: ith as c_int,
                        nth: nth as c_int,
                        src: src_ptr as *const f32,
                        src_nb1: N_EMBD * 4,
                        src_nb2: N_EMBD * 4,
                        ids: ids_ptr as *const i32,
                        ids_nb1: TOP_K * 4,
                        dst: got_ptr as *mut f32,
                        dst_nb1: N_EMBD * 4,
                        dst_nb2: TOP_K * N_EMBD * 4,
                    };
                    unsafe {
                        exp_ref.run(&call);
                    }
                });
            }
        });
        assert_eq!(
            unsafe { (*exp.sh.get()).b_experts.len() },
            6,
            "verify batch must shrink unique b_experts directly when slots are pruned"
        );
        for t in 0..4 {
            for s in 0..6 {
                let off = (t * TOP_K + s) * N_EMBD;
                assert!(
                    got_t4[off..off + N_EMBD].iter().all(|v| v.is_finite()),
                    "t={t} active slot {s} must be finite"
                );
            }
            for s in 6..TOP_K {
                let off = (t * TOP_K + s) * N_EMBD;
                assert!(
                    got_t4[off..off + N_EMBD].iter().all(|v| v.is_nan()),
                    "t={t} pruned slot {s} must remain untouched"
                );
            }
        }
    }

    #[cfg(feature = "npu-prefill")]
    #[test]
    fn plan_moe_waves_layer_shared_cold_staging_reuse_and_invalidation() {
        let gk = oxn::MOE_KIND_LUT4_IQ4_XS;
        let dk = oxn::MOE_KIND_LUT4_IQ4_XS;
        let gate_bytes = oxn::moe_matrix_bytes(gk, FF_EXP as u32, N_EMBD as u32);
        let down_bytes = oxn::moe_matrix_bytes(dk, N_EMBD as u32, FF_EXP as u32);
        let exp_w_bytes = 2 * gate_bytes + down_bytes;
        let stride = exp_w_bytes.div_ceil(128) * 128;
        let slot_sz = exp_w_bytes.div_ceil(4096) * 4096;

        // 32 MiB st.w -> 2 banks x 16 MiB -> 9 cold slots/bank = 18 cold slots across Bank 0 + Bank 1!
        let npu = crate::npu_prefill::Qwen4NpuPrefill::open_for_moe_test(
            oxn::MOE_CAP_FFN | oxn::MOE_CAP_PER_EXPERT_WSLOT,
            32 << 20,
        );
        let st = npu.moe_staging().unwrap();
        let ready_state = AtomicU8::new(READY);
        // 23 experts x 24 pairs = 552 pairs -> at 86% (target 474), ceil(474/24) = 20 experts on HMX
        // across 3 waves (Bank 0: 9, Bank 1: 9, Bank 0: 2), leaving 3 tail experts for CPU overlap!
        let n_exp = 23usize;
        let mut cpu_buf = vec![0u8; n_exp * slot_sz];
        let mut entries = Vec::with_capacity(n_exp);
        for j in 0..n_exp {
            let ptr = unsafe { cpu_buf.as_mut_ptr().add(j * slot_sz) };
            unsafe {
                *ptr = (11 + j * 3) as u8;
                *ptr.add(gate_bytes) = (37 + j * 5) as u8;
                *ptr.add(2 * gate_bytes) = (73 + j * 7) as u8;
            }
            entries.push(Entry {
                ptr,
                state: &ready_state as *const AtomicU8,
                npu_slot: NO_NPU_SLOT,
                npu_off: 0,
            });
        }
        let pairs: Vec<Vec<(u32, u32)>> = (0..n_exp)
            .map(|e| (0..24u32).map(|t| (t, (e % TOP_K) as u32)).collect())
            .collect();
        let exp_ids_a: Vec<u32> = (0..n_exp as u32).map(|i| 10 + i).collect();

        let mut cache = MoeWBankCache::default();
        cache.prepare(st, stride, 2);
        let slots_per_bank = cache.slots_per_bank;
        assert_eq!(slots_per_bank, 9);

        let run_waves = |waves: &[MoeWave],
                         ents: &[Entry],
                         cache: &mut MoeWBankCache,
                         poison_before: bool| {
            unsafe {
                if poison_before {
                    std::ptr::write_bytes(st.w.ptr, 0xaa, st.w.len);
                }
                for w in waves {
                    for &(local, off) in &w.copies {
                        std::ptr::copy_nonoverlapping(
                            ents[local].ptr,
                            st.w.ptr.add(off),
                            exp_w_bytes,
                        );
                    }
                    cache.commit_tags(&w.staged_tags);
                    std::ptr::copy_nonoverlapping(
                        w.descs.as_ptr(),
                        st.d.ptr.add((w.args.d_off - st.d_off) as usize).cast(),
                        w.descs.len(),
                    );
                    npu.launch_moe_ffn(w.args).unwrap();
                    npu.wait_moe_ffn().unwrap();
                    for (i, &off) in w.x_offs.iter().enumerate() {
                        let src = ents[w.locals[i]].ptr;
                        let tag = (((*src as u32) * 3)
                            ^ ((*src.add(gate_bytes) as u32) * 5)
                            ^ ((*src.add(2 * gate_bytes) as u32) * 7))
                            & 0xff;
                        assert_eq!(
                            *st.y.ptr.add(off).cast::<u16>(),
                            oxn::tiles::f32_to_half(tag as f32 * 0.0625),
                            "expert {} read stale/wrong weight bytes from st.w",
                            w.locals[i]
                        );
                    }
                }
            }
        };

        // 1. DualPipe uA(layer=7): 20 cold experts across 3 waves (Bank 0: 9, Bank 1: 9, Bank 0: 2).
        //    After uA(7): Bank 0 retains slots 2..9 (7 experts from Wave 0) + slots 0..2 (2 from Wave 2) = 9!
        //                 Bank 1 retains slots 0..9 (9 experts from Wave 1) = 9!
        //    Total live cached experts in st.w = 18 / 20!
        let waves_a = plan_moe_waves_cached(
            &pairs,
            &entries,
            st,
            true,
            false,
            exp_w_bytes,
            gk,
            dk,
            8,
            true,
            true,
            Some(&cache),
            7,
            &exp_ids_a,
        );
        let copies_a: usize = waves_a.iter().map(|w| w.copies.len()).sum();
        assert_eq!(copies_a, 20, "cold uA(7) must stage all 20 experts");
        run_waves(&waves_a, &entries, &mut cache, true);

        // 2. DualPipe uB(layer=7) with REORDERED expert popularity (reversed top-20 order!):
        //    Must harvest ALL 18 cached cold experts across Bank 0 + Bank 1 with ZERO redundant memcpy,
        //    copying ONLY the 2 experts evicted by Wave 2!
        let mut entries_b: Vec<Entry> = entries[..20].iter().rev().copied().collect();
        entries_b.extend_from_slice(&entries[20..]);
        let mut exp_ids_b: Vec<u32> = exp_ids_a[..20].iter().rev().copied().collect();
        exp_ids_b.extend_from_slice(&exp_ids_a[20..]);
        let waves_b = plan_moe_waves_cached(
            &pairs,
            &entries_b,
            st,
            true,
            false,
            exp_w_bytes,
            gk,
            dk,
            8,
            true,
            true,
            Some(&cache),
            7,
            &exp_ids_b,
        );
        let total_b: usize = waves_b.iter().map(|w| w.x_offs.len()).sum();
        let copies_b: usize = waves_b.iter().map(|w| w.copies.len()).sum();
        assert_eq!(total_b, 20, "HMX membership must remain identical");
        assert_eq!(
            copies_b, 2,
            "uB(7) must reuse all 18 cached cold experts across Bank 0+1 and copy only 2 misses"
        );
        // Do NOT poison st.w: verify HMX reads the exact previously staged bytes for all 18 hits!
        run_waves(&waves_b, &entries_b, &mut cache, false);

        // 3. Layer transition uA(layer=8) with the SAME expert IDs MUST NOT falsely hit layer 7 tags!
        let waves_next_layer = plan_moe_waves_cached(
            &pairs,
            &entries,
            st,
            true,
            false,
            exp_w_bytes,
            gk,
            dk,
            8,
            true,
            true,
            Some(&cache),
            8,
            &exp_ids_a,
        );
        let copies_l8: usize = waves_next_layer.iter().map(|w| w.copies.len()).sum();
        assert_eq!(
            copies_l8, 20,
            "different layer must never reuse previous layer's cold-expert tags"
        );
        run_waves(&waves_next_layer, &entries, &mut cache, false);

        // 4. Explicit invalidation (e.g. wave failure) clears all tags cleanly.
        cache.invalidate();
        let waves_after_inv = plan_moe_waves_cached(
            &pairs,
            &entries,
            st,
            true,
            false,
            exp_w_bytes,
            gk,
            dk,
            8,
            true,
            true,
            Some(&cache),
            8,
            &exp_ids_a,
        );
        assert_eq!(
            waves_after_inv
                .iter()
                .map(|w| w.copies.len())
                .sum::<usize>(),
            20,
            "invalidated cache must re-copy all 20 cold experts"
        );
    }

    #[cfg(feature = "npu-prefill")]
    #[test]
    fn moe_ffn_gather_rows_emu_parity_sentinel_and_fused_xyd_bounds() {
        let gk = oxn::MOE_KIND_Q4K_8X8;
        let dk = oxn::MOE_KIND_Q4K_8X8;
        let gate_bytes = oxn::moe_matrix_bytes(gk, FF_EXP as u32, N_EMBD as u32);
        let down_bytes = oxn::moe_matrix_bytes(dk, N_EMBD as u32, FF_EXP as u32);
        let exp_w_bytes = 2 * gate_bytes + down_bytes;
        let slot_sz = exp_w_bytes.div_ceil(4096) * 4096;

        // 1. Gate & sentinel bounds checks (`0xffffu16` MOE_GATHER_PAD rejection, x_len & VTCM caps).
        let fused_xy = crate::npu_prefill::QWEN4_NPU_MULTI_MOE_XY_BYTES;
        assert!(can_use_moe_gather_rows(
            true,
            512,
            fused_xy,
            8 << 20,
            gk,
            dk
        ));
        assert!(
            !can_use_moe_gather_rows(false, 512, fused_xy, 8 << 20, gk, dk),
            "must disable gather_rows when skeleton lacks MOE_CAP_GATHER_ROWS"
        );
        assert!(
            !can_use_moe_gather_rows(true, 0, fused_xy, 8 << 20, gk, dk),
            "nt == 0 must be rejected"
        );
        assert!(
            !can_use_moe_gather_rows(
                true,
                oxn::MOE_GATHER_PAD as usize,
                usize::MAX / 2,
                8 << 20,
                gk,
                dk
            ),
            "nt == 0xffffu16 must be rejected so valid tokens never collide with MOE_GATHER_PAD"
        );
        assert!(
            !can_use_moe_gather_rows(
                true,
                oxn::MOE_GATHER_PAD as usize + 1,
                usize::MAX / 2,
                8 << 20,
                gk,
                dk
            ),
            "nt > 0xffffu16 must be rejected"
        );
        assert!(
            can_use_moe_gather_rows(
                true,
                oxn::MOE_GATHER_PAD as usize - 1,
                usize::MAX / 2,
                8 << 20,
                gk,
                dk
            ),
            "nt == 0xfffe should pass when staging X is large enough"
        );
        let max_fused_nt = fused_xy / (N_EMBD * 2);
        assert!(can_use_moe_gather_rows(
            true,
            max_fused_nt,
            fused_xy,
            8 << 20,
            gk,
            dk
        ));
        assert!(
            !can_use_moe_gather_rows(true, max_fused_nt + 1, fused_xy, 8 << 20, gk, dk),
            "nt exceeding fused_xyd st.x.len must fall back cleanly"
        );
        assert!(
            !can_use_moe_gather_rows(true, 512, fused_xy, 2 << 20, gk, dk),
            "VTCM below 4 MiB / moe_ffn_vtcm_min must fall back cleanly"
        );

        // 2. `pack_moe_x_rowmajor_row` parity + NaN/Inf/fp16-overflow guard.
        let mut row = vec![0.0f32; N_EMBD];
        for (i, v) in row.iter_mut().enumerate() {
            *v = ((i as f32) * 0.013).sin() * 2.5;
        }
        let mut got_h = vec![0u16; N_EMBD];
        let mut ref_h = vec![0u16; N_EMBD];
        oxn::tiles::f32s_to_halfs(&row, &mut ref_h);
        assert!(unsafe {
            Qwen4Experts::pack_moe_x_rowmajor_row(row.as_ptr(), N_EMBD, got_h.as_mut_ptr())
        });
        assert_eq!(
            got_h, ref_h,
            "NEON row-major fp16 pack must match reference"
        );
        for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 100_000.0f32] {
            let mut bad_row = row.clone();
            bad_row[137] = bad_val;
            assert!(
                !unsafe {
                    Qwen4Experts::pack_moe_x_rowmajor_row(
                        bad_row.as_ptr(),
                        N_EMBD,
                        got_h.as_mut_ptr(),
                    )
                },
                "non-finite / fp16-overflow value {bad_val} must fail pack_moe_x_rowmajor_row"
            );
        }

        // 3. Build deterministic exact K-quant (`MOE_KIND_Q4K_8X8`) expert weights & token inputs
        //    with non-contiguous token indices, multi-tile experts (np=45 > 32), and partial tiles
        //    (np=13 -> 19 MOE_GATHER_PAD rows!).
        let mut seed = 0x51a7_beef_cafe_1234u64;
        let next_u64 = |s: &mut u64| {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *s
        };
        let next_f32 = |s: &mut u64| ((next_u64(s) >> 40) as f32) * (2.0 / 16_777_216.0) - 1.0;

        const NT: usize = 96;
        const N_EXP: usize = 16;
        let mut src_x = vec![0.0f32; NT * N_EMBD];
        for v in &mut src_x {
            *v = next_f32(&mut seed) * 1.25;
        }
        let make_q4k_8x8 = |rows: usize, k: usize, s: &mut u64| -> Vec<u8> {
            let qt = kernels_sys::QType::Q4K;
            let rb = qt.row_bytes(k);
            let mut raw = vec![0u8; rows * rb];
            for b in &mut raw {
                *b = (next_u64(s) >> 56) as u8;
            }
            let nb = k / 256;
            let bb = qt.block_bytes();
            for r in 0..rows {
                for b in 0..nb {
                    let off = r * rb + b * bb;
                    raw[off] = 0x00;
                    raw[off + 1] = 0x10; // d = 2^-12 (~2.44e-4) -> well-conditioned SwiGLU in fp16
                    raw[off + 2] = 0x00;
                    raw[off + 3] = 0x0c; // dmin = 2^-13 (~1.22e-4)
                }
            }
            let mut packed = vec![0u8; raw.len()];
            kernels_sys::repack(qt, &raw, &mut packed, rows, k);
            packed
        };
        let mut exp_buf = vec![0u8; N_EXP * slot_sz];
        for e in 0..N_EXP {
            let base = e * slot_sz;
            let g_p = make_q4k_8x8(FF_EXP, N_EMBD, &mut seed);
            let u_p = make_q4k_8x8(FF_EXP, N_EMBD, &mut seed);
            let d_p = make_q4k_8x8(N_EMBD, FF_EXP, &mut seed);
            assert_eq!(g_p.len(), gate_bytes);
            assert_eq!(d_p.len(), down_bytes);
            exp_buf[base..base + gate_bytes].copy_from_slice(&g_p);
            exp_buf[base + gate_bytes..base + 2 * gate_bytes].copy_from_slice(&u_p);
            exp_buf[base + 2 * gate_bytes..base + 2 * gate_bytes + down_bytes]
                .copy_from_slice(&d_p);
        }
        // Build descending pair counts (including >32 multi-tile and <32 padded tiles).
        let counts = [
            45usize, 37, 32, 29, 25, 21, 19, 17, 15, 13, 11, 9, 8, 7, 5, 4,
        ];
        let pairs: Vec<Vec<(u32, u32)>> = counts
            .iter()
            .enumerate()
            .map(|(e, &np)| {
                (0..np)
                    .map(|j| {
                        // Strided non-contiguous token indices across [0..NT)
                        let tok = ((j * 7 + e * 5) % NT) as u32;
                        (tok, (e % TOP_K) as u32)
                    })
                    .collect()
            })
            .collect();
        let exp_ids: Vec<u32> = (0..N_EXP as u32).collect();
        let ready_state = AtomicU8::new(READY);

        let mut verify_mode = |npu: &crate::npu_prefill::Qwen4NpuPrefill,
                               multiwave: bool,
                               label: &str| {
            assert!(
                npu.supports_moe_ffn_gather_rows(),
                "{label}: gather_rows cap"
            );
            assert!(npu.supports_moe_ffn_slab(), "{label}: slab cap");
            let st = npu.moe_staging().expect("moe staging");
            assert!(can_use_moe_gather_rows(
                npu.supports_moe_ffn_gather_rows(),
                NT,
                st.x.len,
                npu.vtcm_bytes(),
                gk,
                dk
            ));

            // Place first 4 experts in a real zero-copy hot-tier slab on session 0 so BOTH
            // `MOE_F_PER_EXPERT_WSLOT` AND `MOE_F_GATHER_ROWS` execute together!
            let hot_n = 4usize;
            let slices = npu
                .alloc_moe_hot_tier(&[slot_sz], hot_n)
                .expect("alloc_moe_hot_tier");
            assert!(
                !slices.is_empty() && slices[0].slots >= hot_n,
                "{label}: hot tier alloc"
            );
            let mut entries = Vec::with_capacity(N_EXP);
            for e in 0..N_EXP {
                let cpu_ptr = unsafe { exp_buf.as_mut_ptr().add(e * slot_sz) };
                if e < hot_n {
                    let (slab_slot, slab_off, dst_ptr) = slices[0].slot_loc(e).unwrap();
                    unsafe {
                        std::ptr::copy_nonoverlapping(cpu_ptr, dst_ptr, exp_w_bytes);
                    }
                    entries.push(Entry {
                        ptr: dst_ptr,
                        state: &ready_state as *const AtomicU8,
                        npu_slot: slab_slot,
                        npu_off: slab_off,
                    });
                } else {
                    entries.push(Entry {
                        ptr: cpu_ptr,
                        state: &ready_state as *const AtomicU8,
                        npu_slot: NO_NPU_SLOT,
                        npu_off: 0,
                    });
                }
            }

            let waves_host = plan_moe_waves_cached(
                &pairs,
                &entries,
                st,
                true,
                false,
                exp_w_bytes,
                gk,
                dk,
                8,
                true,
                multiwave,
                None,
                0,
                &exp_ids,
            );
            let waves_gather = plan_moe_waves_cached(
                &pairs,
                &entries,
                st,
                true,
                true,
                exp_w_bytes,
                gk,
                dk,
                8,
                true,
                multiwave,
                None,
                0,
                &exp_ids,
            );
            assert!(!waves_host.is_empty() && !waves_gather.is_empty());
            // Deterministic HMX membership parity between host-gathered and gather_rows!
            let mut loc_host: Vec<usize> = waves_host
                .iter()
                .flat_map(|w| w.locals.iter().copied())
                .collect();
            let mut loc_gather: Vec<usize> = waves_gather
                .iter()
                .flat_map(|w| w.locals.iter().copied())
                .collect();
            loc_host.sort_unstable();
            loc_gather.sort_unstable();
            assert_eq!(
                loc_host, loc_gather,
                "{label}: HMX membership must be identical between gather_rows and host-gathered"
            );

            if !multiwave && waves_gather.len() == 2 {
                let idx_base_a =
                    (waves_gather[0].descs.len() * std::mem::size_of::<oxn::MoeDesc>() + 63) & !63;
                let idx_off_a = idx_base_a + waves_gather[0].tok_idx.len() * 2;
                let want_d_off_b = st.d_off + ((idx_off_a + 127) & !127) as u32;
                assert_eq!(
                    waves_gather[1].args.d_off, want_d_off_b,
                    "{label}: !multiwave Batch B d_off must be 128B-aligned after Batch A tok_idx"
                );
            }

            // Execute host-gathered waves and capture unpacked f32 outputs per expert.
            let mut out_host = vec![0.0f32; N_EXP * 64 * N_EMBD];
            unsafe {
                for w in &waves_host {
                    assert!(!w.gather_rows);
                    assert_eq!(w.args.flags & oxn::MOE_F_GATHER_ROWS, 0);
                    for &(local, off) in &w.copies {
                        std::ptr::copy_nonoverlapping(
                            entries[local].ptr,
                            st.w.ptr.add(off),
                            exp_w_bytes,
                        );
                    }
                    for &(wi, rt) in &w.tiles {
                        let local = w.locals[wi];
                        assert!(Qwen4Experts::pack_expert_x_tile(
                            src_x.as_ptr(),
                            N_EMBD * std::mem::size_of::<f32>(),
                            &pairs[local],
                            rt,
                            st.x.ptr.add(w.x_offs[wi]).cast(),
                        ));
                    }
                    let d_rel = (w.args.d_off - st.d_off) as usize;
                    std::ptr::copy_nonoverlapping(
                        w.descs.as_ptr(),
                        st.d.ptr.add(d_rel).cast(),
                        w.descs.len(),
                    );
                    npu.launch_moe_ffn(w.args).expect("host moe launch");
                    npu.wait_moe_ffn().expect("host moe wait");
                    for &(wi, rt) in &w.tiles {
                        let local = w.locals[wi];
                        let np = pairs[local].len();
                        let dst_e = out_host.as_mut_ptr().add(local * 64 * N_EMBD);
                        let pseudo_pairs: Vec<(u32, u32)> =
                            (0..np).map(|m| (m as u32, 0u32)).collect();
                        assert!(Qwen4Experts::unpack_expert_y_tile(
                            st.y.ptr.add(w.y_offs[wi]).cast(),
                            &pseudo_pairs,
                            rt,
                            dst_e.cast(),
                            N_EMBD * std::mem::size_of::<f32>(),
                            N_EMBD * std::mem::size_of::<f32>(),
                        ));
                    }
                }
            }

            // Execute Wave 9 `OXN_MOE_F_GATHER_ROWS | MOE_F_PER_EXPERT_WSLOT` waves with ONE shared
            // row-major fp16 pack of `src_x` into `st.x`!
            let mut out_gather = vec![0.0f32; N_EXP * 64 * N_EMBD];
            unsafe {
                std::ptr::write_bytes(st.y.ptr, 0x55, st.y.len);
                for t in 0..NT {
                    assert!(Qwen4Experts::pack_moe_x_rowmajor_row(
                        src_x.as_ptr().add(t * N_EMBD),
                        N_EMBD,
                        st.x.ptr.cast::<u16>().add(t * N_EMBD),
                    ));
                }
                for w in &waves_gather {
                    assert!(w.gather_rows);
                    assert_ne!(
                        w.args.flags & oxn::MOE_F_GATHER_ROWS,
                        0,
                        "{label}: MOE_F_GATHER_ROWS flag must be set"
                    );
                    assert_ne!(
                        w.args.flags & oxn::MOE_F_PER_EXPERT_WSLOT,
                        0,
                        "{label}: MOE_F_PER_EXPERT_WSLOT must stay active alongside MOE_F_GATHER_ROWS"
                    );
                    assert!(
                        w.tok_idx.contains(&oxn::MOE_GATHER_PAD),
                        "{label}: padded partial tiles must emit MOE_GATHER_PAD (0xffffu16)"
                    );
                    for &(local, off) in &w.copies {
                        std::ptr::copy_nonoverlapping(
                            entries[local].ptr,
                            st.w.ptr.add(off),
                            exp_w_bytes,
                        );
                    }
                    let d_rel = (w.args.d_off - st.d_off) as usize;
                    std::ptr::copy_nonoverlapping(
                        w.descs.as_ptr(),
                        st.d.ptr.add(d_rel).cast(),
                        w.descs.len(),
                    );
                    let idx_base = (w.descs.len() * std::mem::size_of::<oxn::MoeDesc>() + 63) & !63;
                    assert!(
                        d_rel + idx_base + w.tok_idx.len() * 2 <= st.d.len,
                        "{label}: tok_idx must stay within st.d.len"
                    );
                    std::ptr::copy_nonoverlapping(
                        w.tok_idx.as_ptr(),
                        st.d.ptr.add(d_rel + idx_base).cast(),
                        w.tok_idx.len(),
                    );
                    npu.launch_moe_ffn(w.args).expect("gather_rows moe launch");
                    npu.wait_moe_ffn().expect("gather_rows moe wait");
                    for &(wi, rt) in &w.tiles {
                        let local = w.locals[wi];
                        let np = pairs[local].len();
                        let dst_e = out_gather.as_mut_ptr().add(local * 64 * N_EMBD);
                        let pseudo_pairs: Vec<(u32, u32)> =
                            (0..np).map(|m| (m as u32, 0u32)).collect();
                        assert!(Qwen4Experts::unpack_expert_y_tile(
                            st.y.ptr.add(w.y_offs[wi]).cast(),
                            &pseudo_pairs,
                            rt,
                            dst_e.cast(),
                            N_EMBD * std::mem::size_of::<f32>(),
                            N_EMBD * std::mem::size_of::<f32>(),
                        ));
                    }
                }
            }

            // Bitwise 0 diff vs host-gathered moe_ffn!
            assert_eq!(
                out_gather, out_host,
                "{label}: OXN_MOE_F_GATHER_ROWS must have 0 diff vs host-gathered moe_ffn"
            );
        };

        // Separate staging: multiwave=true (2-bank ping-pong) AND multiwave=false (Batch A/B split)
        let npu_sep_mw =
            crate::npu_prefill::Qwen4NpuPrefill::open_for_moe_test(oxn::CAPS_ALL, 32 << 20);
        verify_mode(&npu_sep_mw, true, "separate-multiwave");
        let npu_sep_ab =
            crate::npu_prefill::Qwen4NpuPrefill::open_for_moe_test(oxn::CAPS_ALL, 32 << 20);
        verify_mode(&npu_sep_ab, false, "separate-split-ab");

        // Compact multi-session (4-sess) fused `16 MiB` xyd staging!
        let npu_fused =
            crate::npu_prefill::Qwen4NpuPrefill::open_for_fused_moe_test(oxn::CAPS_ALL, 32 << 20);
        assert!(npu_fused.moe_staging().unwrap().is_fused_xyd());
        verify_mode(&npu_fused, true, "fused-xyd-multiwave");
    }

    #[test]
    fn verify_t25_burst24_and_exact_drop_layer_telemetry() {
        assert_eq!(MAX_DECODE_TOKENS, 25);
        assert_eq!(crate::mtp_graph::MAX_VERIFY, 25);

        let gate_w = W::Q4K;
        let down_w = W::Q4K;
        let gate_qt = kernels_sys::QType::Q4K;
        let down_qt = kernels_sys::QType::Q4K;
        let gate_layout = ExpertLayout::for_weight(gate_w);
        let down_layout = ExpertLayout::for_weight(down_w);
        let gate_bytes = FF_EXP * gate_layout.row_bytes(gate_w, N_EMBD);
        let down_bytes = N_EMBD * down_layout.row_bytes(down_w, FF_EXP);
        let record = 2 * gate_bytes + down_bytes;
        let slot_sz = record.div_ceil(4096) * 4096;

        let mut seed = 0x2425_cafe_babe_9999u64;
        let next_u64 = |s: &mut u64| {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *s
        };
        let next_f32 = |s: &mut u64| ((next_u64(s) >> 40) as f32) * (2.0 / 16_777_216.0) - 1.0;
        let make_repacked =
            |qt: kernels_sys::QType, rows: usize, k: usize, s: &mut u64| -> Vec<u8> {
                let rb = qt.row_bytes(k);
                let mut raw = vec![0u8; rows * rb];
                for b in &mut raw {
                    *b = (next_u64(s) >> 56) as u8;
                }
                let nb = k / 256;
                let bb = qt.block_bytes();
                for r in 0..rows {
                    for b in 0..nb {
                        let off = r * rb + b * bb;
                        raw[off] = 0x00;
                        raw[off + 1] = 0x34;
                        raw[off + 2] = 0x00;
                        raw[off + 3] = 0x30;
                    }
                }
                let mut packed = vec![0u8; raw.len()];
                kernels_sys::repack(qt, &raw, &mut packed, rows, k);
                packed
            };

        const N_EXP: usize = 20;
        let mut backing = vec![0u8; N_EXP * slot_sz];
        for slot in 0..N_EXP {
            let g_p = make_repacked(gate_qt, FF_EXP, N_EMBD, &mut seed);
            let u_p = make_repacked(gate_qt, FF_EXP, N_EMBD, &mut seed);
            let d_p = make_repacked(down_qt, N_EMBD, FF_EXP, &mut seed);
            let base = slot * slot_sz;
            backing[base..base + gate_bytes].copy_from_slice(&g_p);
            backing[base + gate_bytes..base + 2 * gate_bytes].copy_from_slice(&u_p);
            backing[base + 2 * gate_bytes..base + 2 * gate_bytes + down_bytes]
                .copy_from_slice(&d_p);
        }

        let mut src = vec![0f32; MAX_DECODE_TOKENS * N_EMBD];
        for v in &mut src {
            *v = next_f32(&mut seed) * 1.5;
        }
        let g = LayerGeom {
            gate_w,
            down_w,
            gate_layout,
            down_layout,
            gate_bytes,
            down_bytes,
            record,
            slot: slot_sz,
            base_off: 0,
        };
        let geom = vec![g; LAYERS];
        let mut pools = Vec::with_capacity(LAYERS);
        for _ in 0..LAYERS {
            let mut pool = LayerPool::new(slot_sz, N_EXP, backing.as_mut_ptr());
            for slot in 0..N_EXP {
                pool.map[slot] = slot as i32;
                pool.owner[slot] = slot as i32;
                pool.state[slot].store(READY, Release);
            }
            pool.all_warm = true;
            pools.push(pool);
        }

        let active_lanes = std::sync::atomic::AtomicI32::new(MAX_DECODE_TOKENS as i32);
        let drop_layer = std::sync::atomic::AtomicI32::new(LAYERS as i32);
        let lane_surv = UnsafeCell::new([1.0f32; MAX_DECODE_TOKENS]);
        let drop_enabled = AtomicU8::new(0);

        let mut exp = Box::new(Qwen4Experts {
            attn: Default::default(),
            stq: Default::default(),
            lowrank: None,
            geom,
            pools: UnsafeCell::new(pools),
            _arena: None,
            sidecar_fd: -1,
            io: Arc::new(IoQueue::new()),
            io_thread: None,
            prewarm: Arc::new(PrewarmCtl::new()),
            prewarm_thread: None,
            sh: UnsafeCell::new(Shared {
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                metal_done: false,
                stamp: 1,
                dec_entries: Vec::new(),
                substitutes: Vec::new(),
                dec_order: [0, 1, 2, 3, 4, 5, 6, 7],
                dec_active: 0,
                dec_all_ready: false,
                dec_ids: Vec::new(),
                dec_xq: Vec::new(),
                t1_gate: Vec::new(),
                t1_up: Vec::new(),
                t1_aq: Vec::new(),
                b_xq: Vec::new(),
                b_buckets: (0..EXPERTS).map(|_| Vec::new()).collect(),
                b_first_seen: Vec::new(),
                b_resident: Vec::new(),
                b_missing: Vec::new(),
                b_experts: Vec::new(),
                b_pairs: (0..EXPERTS).map(|_| Vec::new()).collect(),
                lm_cpu: Vec::new(),
                lm_cuts: Vec::new(),
                b_work: Vec::new(),
                b_wave_entries: [Vec::new(), Vec::new()],
                b_wave_bounds: Vec::new(),
                b_n_waves: 0,
                b_grouped: false,
                b_global_hmx: 0,
                b_wave_stamp: [0, 0],
                b_bypass: false,
                b_w0_all_ready: false,
                b_next_idx: AtomicUsize::new(0),
                b_next_dn: AtomicUsize::new(0),
                b_claimed: (0..EXPERTS).map(|_| AtomicU8::new(0)).collect(),
                b_io_reqs: Vec::new(),
                fetched_layer: usize::MAX,
                fetched_nt: 0,
                fetched_stamp: 0,
                promote_tmp: Vec::new(),
                spec_prefetch: SpecPrefetcher::new(),
                b_prep_layer: usize::MAX,
                b_prep_nt: 0,
                b_skip_mask: Vec::new(),
                b_skip_scores: Vec::new(),
                b_skip_ranked: Vec::new(),
                b_skip_active: false,
                b_skip_zeroed: false,
                b_skip_gen: 0,
                b_layer_pos_off: [0; LAYERS],
                #[cfg(feature = "npu-prefill")]
                moe_waves: Vec::new(),
                #[cfg(feature = "npu-prefill")]
                npu_moe_staging: None,
                #[cfg(feature = "npu-prefill")]
                moe_gather_rows: false,
                #[cfg(feature = "npu-prefill")]
                moe_x_failed: AtomicBool::new(false),
                #[cfg(feature = "npu-prefill")]
                moe_w_caches: Mutex::new(Vec::new()),
                #[cfg(feature = "npu-prefill")]
                w4a8_hot: Mutex::new(Vec::new()),
                #[cfg(feature = "npu-prefill")]
                w4a8_host_bank: Mutex::new(None),
            }),
            #[cfg(feature = "npu-prefill")]
            layer_w4a8: [false; LAYERS],
            #[cfg(feature = "npu-prefill")]
            allow_routed_w4a8: AtomicBool::new(false),
            dec_verify_xq: UnsafeCell::new([[0u8; 8 * 292]; MAX_DECODE_TOKENS]),
            scratch: (0..8)
                .map(|_| Line(UnsafeCell::new(ThreadScratch::default())))
                .collect(),
            barrier: SpinBarrier::default(),
            #[cfg(feature = "npu-prefill")]
            npu: None,
            verify_active_lanes: std::ptr::null_mut(),
            verify_drop_layer: std::ptr::null_mut(),
            route_forest: kernels_sys::forest::enabled(),
            verify_lane_surv: std::ptr::null(),
            verify_drop_enabled: std::ptr::null(),
            routes: RouteCapture::default(),
            verify_unique_experts_sum: AtomicU64::new(0),
            verify_unique_experts_layers: AtomicU64::new(0),
            quota_per_layer: N_EXP,
            hot_slots_per_layer: 0,
            hot_tier_bytes: 0,
            total_sidecar_bytes: 0,
            cache_bytes: backing.len(),
        });
        unsafe {
            exp.set_verify_drop_handles(
                (&active_lanes as *const std::sync::atomic::AtomicI32) as *mut i32,
                lane_surv.get() as *const f32,
                (&drop_enabled as *const AtomicU8) as *const u8,
            );
            exp.set_verify_drop_layer_handle(
                (&drop_layer as *const std::sync::atomic::AtomicI32) as *mut i32,
            );
        }

        // Lanes 0..17 share experts 0..8 (giving >=17 pairs/expert across 3x8+1 chunks!);
        // lane 17 introduces 6 new experts [8..14] and lane 10 introduces [14..20] on layer 15.
        let mut ids_l7 = vec![0i32; MAX_DECODE_TOKENS * TOP_K];
        for t in 0..MAX_DECODE_TOKENS {
            for s in 0..TOP_K {
                ids_l7[t * TOP_K + s] = if t == 17 && s < 6 {
                    (8 + s) as i32
                } else {
                    s as i32
                };
            }
        }
        let mut ids_l15 = vec![0i32; MAX_DECODE_TOKENS * TOP_K];
        for t in 0..MAX_DECODE_TOKENS {
            for s in 0..TOP_K {
                ids_l15[t * TOP_K + s] = if t == 10 && s < 6 {
                    (14 + s) as i32
                } else {
                    s as i32
                };
            }
        }

        let src_addr = src.as_ptr() as usize;
        let run_batch = |il: usize, nt: usize, ids: &[i32], dst: &mut [f32]| {
            let nth = 4usize;
            let dst_addr = dst.as_mut_ptr() as usize;
            let exp_addr = (&*exp as *const Qwen4Experts) as usize;
            std::thread::scope(|sc| {
                for ith in 0..nth {
                    sc.spawn(move || {
                        let call = FgExpertCall {
                            router: std::ptr::null(),
                            kind: FG_EXP_BATCH,
                            il: il as c_int,
                            ith: ith as c_int,
                            nth: nth as c_int,
                            n_tokens: nt as c_int,
                            ids: ids.as_ptr(),
                            ids_nb1: TOP_K * std::mem::size_of::<i32>(),
                            src: src_addr as *const f32,
                            src_nb1: N_EMBD * std::mem::size_of::<f32>(),
                            src_nb2: N_EMBD * std::mem::size_of::<f32>(),
                            dst: dst_addr as *mut f32,
                            dst_nb1: N_EMBD * std::mem::size_of::<f32>(),
                            dst_nb2: TOP_K * N_EMBD * std::mem::size_of::<f32>(),
                        };
                        unsafe { (*(exp_addr as *const Qwen4Experts)).run(&call) };
                    });
                }
            });
        };

        // 1. Full T = 25 Burst-24 verify without lane drop: bitwise identical to sequential T = 1
        //    and `drop_layer` remains `LAYERS` (40)!
        let mut out_t25 = vec![0f32; MAX_DECODE_TOKENS * TOP_K * N_EMBD];
        run_batch(7, MAX_DECODE_TOKENS, &ids_l7, &mut out_t25);
        assert_eq!(drop_layer.load(Acquire), LAYERS as i32);
        for t in 0..MAX_DECODE_TOKENS {
            let mut out_t1 = vec![0f32; TOP_K * N_EMBD];
            let call = FgExpertCall {
                router: std::ptr::null(),
                kind: FG_EXP_BATCH,
                il: 7,
                ith: 0,
                nth: 1,
                n_tokens: 1,
                ids: unsafe { ids_l7.as_ptr().add(t * TOP_K) },
                ids_nb1: TOP_K * std::mem::size_of::<i32>(),
                src: unsafe { src.as_ptr().add(t * N_EMBD) },
                src_nb1: N_EMBD * std::mem::size_of::<f32>(),
                src_nb2: N_EMBD * std::mem::size_of::<f32>(),
                dst: out_t1.as_mut_ptr(),
                dst_nb1: N_EMBD * std::mem::size_of::<f32>(),
                dst_nb2: TOP_K * N_EMBD * std::mem::size_of::<f32>(),
            };
            unsafe { exp.run(&call) };
            let got = &out_t25[t * TOP_K * N_EMBD..(t + 1) * TOP_K * N_EMBD];
            assert_eq!(
                got,
                &out_t1[..],
                "T=25 Burst-24 lane {t} must match T=1 bitwise"
            );
        }

        // 2. Armed mid-verify lane drop: first shrink at layer 7 -> active_lanes = 17, drop_layer = 7;
        //    subsequent shrink at layer 15 -> active_lanes = 10, drop_layer stays 7!
        unsafe {
            let s = &mut *lane_surv.get();
            s.fill(0.95);
            for v in &mut s[10..] {
                *v = 0.10;
            }
        }
        active_lanes.store(MAX_DECODE_TOKENS as i32, Release);
        drop_layer.store(LAYERS as i32, Release);
        drop_enabled.store(1, Release);
        let mut out_drop = vec![0f32; MAX_DECODE_TOKENS * TOP_K * N_EMBD];
        run_batch(7, MAX_DECODE_TOKENS, &ids_l7, &mut out_drop);
        assert_eq!(active_lanes.load(Acquire), 17);
        assert_eq!(drop_layer.load(Acquire), 7);
        assert_eq!(
            &out_drop[..17 * TOP_K * N_EMBD],
            &out_t25[..17 * TOP_K * N_EMBD],
            "surviving 17 lanes must remain bitwise exact"
        );
        run_batch(15, 17, &ids_l15, &mut out_drop);
        assert_eq!(active_lanes.load(Acquire), 10);
        assert_eq!(
            drop_layer.load(Acquire),
            7,
            "second shrink at layer 15 must preserve earliest drop_layer == 7"
        );

        // Reuse the populated partial cache and exact outputs to exercise the
        // real FETCH -> BATCH callback sequence without a disk worker.
        drop_enabled.store(0, Release);
        exp.pools.get_mut()[0].all_warm = false;
        exp.lowrank = Some(crate::lowrank_experts::tests::bank());
        let mut ids = [0i32; 4 * TOP_K];
        for row in ids.chunks_mut(TOP_K) {
            row.copy_from_slice(&[0, 1, 2, 3, 4, 5, 6, 20]);
        }
        let weights = [0.08f32; 4 * TOP_K];
        let mut dst = vec![f32::NAN; 4 * TOP_K * N_EMBD];
        let mut call = FgExpertCall {
            router: weights.as_ptr(),
            il: 0,
            kind: FG_EXP_FETCH,
            n_tokens: 1,
            ith: 0,
            nth: 1,
            src: src.as_ptr(),
            src_nb1: N_EMBD * 4,
            src_nb2: N_EMBD * 4,
            ids: ids.as_ptr(),
            ids_nb1: TOP_K * 4,
            dst: dst.as_mut_ptr(),
            dst_nb1: N_EMBD * 4,
            dst_nb2: TOP_K * N_EMBD * 4,
        };
        exp.set_lowrank_decode(Some(false));
        for nt in [4, 1] {
            dst.fill(f32::NAN);
            call.n_tokens = nt;
            call.kind = FG_EXP_FETCH;
            unsafe { exp.run(&call) };
            assert_eq!(exp.pools.get_mut()[0].map[20], -1);
            call.kind = FG_EXP_BATCH;
            unsafe { exp.run(&call) };
            assert_eq!(exp.pools.get_mut()[0].map[20], -1);
            for t in 0..nt as usize {
                let i = t * TOP_K * N_EMBD;
                let j = i + 7 * N_EMBD;
                assert_eq!(&dst[i..j], &out_t25[i..j]);
                let mut expected = vec![0.0; N_EMBD];
                exp.lowrank.as_ref().unwrap().evaluate(
                    20,
                    &src[t * N_EMBD..(t + 1) * N_EMBD],
                    &mut expected,
                );
                assert_eq!(&dst[j..j + N_EMBD], expected);
            }
        }
        // A failed certificate in turbo and a passing certificate after a
        // strict reset both have to issue exact demand requests.
        call.kind = FG_EXP_FETCH;
        for (mode, e) in [(Some(true), 21), (None, 20)] {
            exp.set_lowrank_decode(mode);
            ids[7] = e;
            call.ids = ids.as_ptr();
            unsafe { exp.run(&call) };
            assert!(exp.pools.get_mut()[0].map[e as usize] >= 0);
        }
    }

    #[test]
    fn staging_caps_outstanding_and_counts_first_use_only() {
        let mut backing = vec![0u8; 51 * 64];
        let mut pool = LayerPool::new(64, 51, backing.as_mut_ptr());
        assert_eq!(pool.staging_limit, 3);
        let geom = LayerGeom {
            gate_w: W::Iq3S,
            down_w: W::Iq3S,
            gate_layout: ExpertLayout::Raw,
            down_layout: ExpertLayout::Raw,
            gate_bytes: 16,
            down_bytes: 16,
            record: 48,
            slot: 64,
            base_off: 4096,
        };
        let mut reqs = Vec::new();
        let io = IoQueue::new();
        for e in 0..3 {
            assert!(pool.try_speculative_prefetch(e, -1, &geom, &mut reqs));
        }
        assert!(!pool.try_speculative_prefetch(3, -1, &geom, &mut reqs));
        pool.state[pool.map[0] as usize].store(READY, Release);
        for e in [0, 0, 1] {
            pool.lookup(e, 1, 1, ReqClass::Demand, false, false, -1, &geom, &io);
        }
        for st in pool.state.iter() {
            st.store(READY, Release);
        }
        pool.release_cpu_pages();
        let t = &pool.traffic;
        assert_eq!(
            (t.demand, t.issued, t.useful, t.late, t.wasted),
            (192, 192, 64, 64, 64)
        );
    }

    /// Speculative Layer `l+1` `ReqClass::Prefetch` for 16 GiB partial-residency decode/verify:
    /// verifies (a) high hit rate on correlated cross-layer & recent-history cold experts,
    /// (b) 100% LFU-safety (never evicts Main `[0..main_n)` hotset or mutates `cnt[e]`),
    /// (c) strict demand-first gating (0 prefetches when Layer `l` has heavy demand misses),
    /// (d) adaptive backoff under unpredictable random routing, and
    /// (e) zero overhead when `next_pool.all_warm == true`.
    #[test]
    fn spec_prefetch_layer_next_hit_rate_lfu_safety_and_throttling() {
        const SLOT: usize = 64;
        const POOL_N: usize = 64; // 48 Main + 16 Window (16 GiB partial residency)
        let mut backing = vec![0u8; 4 * POOL_N * SLOT];
        let mut pools: Vec<LayerPool> = (0..4)
            .map(|l| {
                LayerPool::new(SLOT, POOL_N, unsafe {
                    backing.as_mut_ptr().add(l * POOL_N * SLOT)
                })
            })
            .collect();
        let geom = LayerGeom {
            gate_w: W::Iq3S,
            down_w: W::Iq3S,
            gate_layout: ExpertLayout::Raw,
            down_layout: ExpertLayout::Raw,
            gate_bytes: 16,
            down_bytes: 16,
            record: 48,
            slot: SLOT,
            base_off: 4096,
        };
        let io = IoQueue::new();
        let mark_ready = |p: &LayerPool| {
            for st in p.state.iter() {
                if st.load(Acquire) == PENDING {
                    st.store(READY, Release);
                }
            }
        };

        // Fill Main [0..48) in all 4 layers with hot Zipfian experts 0..48 (cnt == 10).
        let mut stamp = 1u64;
        for p in &mut pools {
            assert_eq!(p.main_n, 48);
            assert_eq!(p.window_slots(), 16);
            for _ in 0..10 {
                for e in 0..48 {
                    stamp += 1;
                    p.lookup(
                        e,
                        stamp,
                        stamp,
                        ReqClass::Demand,
                        false,
                        true,
                        -1,
                        &geom,
                        &io,
                    );
                }
                mark_ready(p);
            }
        }

        // Simulate 36 decode steps across 6 repeating topic clusters (6 * 4 = 24 distinct cold
        // experts > 16 Window slots!) so earlier clusters genuinely rotate out of Window between
        // visits while remaining correlated across Layer l -> Layer l+1.
        let mut spec = SpecPrefetcher::new();
        let mut reqs = Vec::new();
        let mut prefetched_ram_hits = 0usize;
        let mut cold_lookups = 0usize;

        for step in 0..36usize {
            let cluster = step % 6;
            for l in 0..4usize {
                // 4 hot Main experts + 4 cold topic experts per layer (distinct across clusters).
                let base_cold = 60 + cluster * 24 + l * 4;
                let routed = [
                    0u16,
                    1,
                    2,
                    3,
                    base_cold as u16,
                    (base_cold + 1) as u16,
                    (base_cold + 2) as u16,
                    (base_cold + 3) as u16,
                ];
                let cold = [
                    base_cold as u16,
                    (base_cold + 1) as u16,
                    (base_cold + 2) as u16,
                    (base_cold + 3) as u16,
                ];
                stamp += 1;
                let mut cur_misses = 0usize;
                for &e in &routed {
                    let eu = e as usize;
                    let was_ready = pools[l].is_resident(eu);
                    if eu >= 60 {
                        cold_lookups += 1;
                        if was_ready {
                            prefetched_ram_hits += 1;
                        }
                    }
                    reqs.clear();
                    pools[l].lookup_into(
                        eu,
                        stamp,
                        stamp,
                        ReqClass::Demand,
                        false,
                        false, // keep cnt[] frozen to verify LFU-safety of speculative prefetch
                        -1,
                        &geom,
                        &io,
                        Some(&mut reqs),
                    );
                    cur_misses += reqs.len();
                }
                mark_ready(&pools[l]);

                // Issue Layer l+1 speculative prefetch (strictly non-resident, LFU-safe).
                reqs.clear();
                let next_pool = if l + 1 < 4 {
                    Some(&mut pools[l + 1])
                } else {
                    None
                };
                let issued = spec.observe_and_prefetch(
                    l,
                    1,
                    cur_misses.min(2),
                    &routed,
                    &routed,
                    &cold,
                    next_pool,
                    -1,
                    if l + 1 < 4 { Some(&geom) } else { None },
                    &mut reqs,
                );
                assert_eq!(issued, reqs.len());
                assert!(issued <= MAX_SPEC_PREFETCH_DECODE);
                for r in &reqs {
                    assert_eq!(r.class, ReqClass::Prefetch);
                }
                if l + 1 < 4 {
                    mark_ready(&pools[l + 1]);
                }
            }
        }

        let mut useful = 0;
        for p in &pools {
            let t = &p.traffic;
            assert!(t.demand > 0);
            useful += t.useful;
            assert_eq!(
                t.issued,
                t.useful
                    + t.late
                    + t.wasted
                    + p.speculative.iter().filter(|&&b| b).count() as u64 * SLOT as u64
            );
        }
        assert!(useful > 0);
        // 1. High hit rate on correlated cold experts.
        assert!(
            spec.issued >= 60,
            "expected >= 60 speculative prefetches, got {}",
            spec.issued
        );
        let hit_rate = spec.hits as f64 / spec.issued as f64;
        assert!(
            hit_rate >= 0.65,
            "speculative Layer l+1 prefetch hit rate too low: {:.1}% ({}/{})",
            hit_rate * 100.0,
            spec.hits,
            spec.issued
        );
        assert!(
            prefetched_ram_hits > cold_lookups / 3,
            "expected speculative prefetch to convert cold misses into RAM hits ({prefetched_ram_hits}/{cold_lookups})"
        );

        // 2. 100% LFU-safety: every Main hot expert 0..48 stays resident with cnt == 10, and
        //    no cold prefetched expert had its LFU count mutated.
        for (l, p) in pools.iter().enumerate() {
            for e in 0..48 {
                assert!(
                    p.is_resident(e) && (p.map[e] as usize) < p.main_n,
                    "layer {l}: speculative prefetch evicted Main hot expert {e}"
                );
                assert_eq!(
                    p.cnt[e], 10,
                    "layer {l}: speculative prefetch mutated Main LFU count for expert {e}"
                );
            }
            #[expect(clippy::needless_range_loop)]
            for e in 60..EXPERTS {
                assert_eq!(
                    p.cnt[e], 0,
                    "layer {l}: speculative prefetch polluted cold expert {e} LFU count"
                );
            }
        }

        // 3. Demand-first gating: heavy misses on Layer l suppress Layer l+1 prefetch completely.
        reqs.clear();
        let heavy = spec.observe_and_prefetch(
            0,
            1,
            6,
            &[60, 61, 62, 63],
            &[60, 61, 62, 63],
            &[60, 61, 62, 63],
            Some(&mut pools[1]),
            -1,
            Some(&geom),
            &mut reqs,
        );
        assert_eq!(
            heavy, 0,
            "heavy Layer l misses must suppress speculative prefetch"
        );
        assert!(reqs.is_empty());

        // 4. Adaptive backoff triggers under unpredictable routing (< 12% hit rate).
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next_rand_exp = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (60 + (rng as usize % 180)) as u16
        };
        let mut saw_backoff = false;
        let mut spec_rand = SpecPrefetcher::new();
        for _ in 0..120 {
            let r0 = [
                next_rand_exp(),
                next_rand_exp(),
                next_rand_exp(),
                next_rand_exp(),
            ];
            let r1 = [
                next_rand_exp(),
                next_rand_exp(),
                next_rand_exp(),
                next_rand_exp(),
            ];
            reqs.clear();
            let n0 = spec_rand.observe_and_prefetch(
                0,
                1,
                0,
                &r0,
                &r0,
                &r0,
                Some(&mut pools[1]),
                -1,
                Some(&geom),
                &mut reqs,
            );
            mark_ready(&pools[1]);
            if spec_rand.backoff_countdown > 0 {
                saw_backoff = true;
                assert!(
                    n0 <= 1,
                    "backoff must throttle speculative prefetch to <= 1"
                );
            }
            reqs.clear();
            spec_rand.observe_and_prefetch(1, 1, 0, &r1, &r1, &r1, None, -1, None, &mut reqs);
        }
        assert!(
            saw_backoff,
            "adaptive backoff must trigger on pure-random routing"
        );

        // 5. Zero overhead when next_pool.all_warm == true (32 GiB full residency).
        let mut full_backing = vec![0u8; EXPERTS * SLOT];
        let mut full_pool = LayerPool::new(SLOT, EXPERTS, full_backing.as_mut_ptr());
        for e in 0..EXPERTS {
            full_pool.owner[e] = e as i32;
            full_pool.map[e] = e as i32;
            full_pool.state[e].store(READY, Release);
        }
        full_pool.refresh_all_warm();
        assert!(full_pool.all_warm);
        reqs.clear();
        let warm_issued = spec.observe_and_prefetch(
            0,
            1,
            0,
            &[60, 61, 62, 63],
            &[60, 61, 62, 63],
            &[60, 61, 62, 63],
            Some(&mut full_pool),
            -1,
            Some(&geom),
            &mut reqs,
        );
        assert_eq!(warm_issued, 0);
        assert!(reqs.is_empty());
    }

    #[cfg(feature = "npu-prefill")]
    #[test]
    fn v0516_qwen4_w4a8_moe_wiring_and_parity() {
        use crate::npu_prefill::{Qwen4NpuPrefill, TestW4a8MoeModeGuard};

        let make_geom = |w: W, layout: ExpertLayout| -> LayerGeom {
            let gb = layout.row_bytes(w, N_EMBD) * FF_EXP;
            let db = layout.row_bytes(w, FF_EXP) * N_EMBD;
            let rec = 2 * gb + db;
            LayerGeom {
                gate_w: w,
                down_w: w,
                gate_layout: layout,
                down_layout: layout,
                gate_bytes: gb,
                down_bytes: db,
                record: rec,
                slot: rec.div_ceil(4096) * 4096,
                base_off: 0,
            }
        };

        let g_q4k = make_geom(W::Q4K, ExpertLayout::Repack8x8(kernels_sys::QType::Q4K));
        let g_q5k = make_geom(W::Q5K, ExpertLayout::Repack8x8(kernels_sys::QType::Q5K));
        let g_q6k = make_geom(W::Q6K, ExpertLayout::Repack8x8(kernels_sys::QType::Q6K));
        let g_lut4 = make_geom(W::Iq4Xs, ExpertLayout::Lut4(0));

        // 1. Default (`Off`) stays strictly on native Q4_K / Q5_K / LUT4_IQ4_XS (zero behavior change).
        {
            let _guard = TestW4a8MoeModeGuard::set(oxn::wfmt::W4a8MoeMode::Off);
            let npu_off = Qwen4NpuPrefill::open_for_moe_test(oxn::CAPS_ALL, 32 << 20);
            assert!(!npu_off.moe_w4a8_active());
            npu_off.use_grouped_verify_for_test();
            assert!(!npu_off.grouped_verify());
            assert!(!npu_off.verify_hmx_enabled());
            assert_eq!(
                resolve_layer_moe_dispatch(&g_q4k, &npu_off, true),
                Some((
                    oxn::MOE_KIND_Q4K_8X8,
                    oxn::MOE_KIND_Q4K_8X8,
                    g_q4k.record,
                    false
                ))
            );
            assert_eq!(
                resolve_layer_moe_dispatch(&g_q5k, &npu_off, true),
                Some((
                    oxn::MOE_KIND_Q5K_8X8,
                    oxn::MOE_KIND_Q5K_8X8,
                    g_q5k.record,
                    false
                ))
            );
            assert_eq!(
                resolve_layer_moe_dispatch(&g_lut4, &npu_off, true),
                Some((
                    oxn::MOE_KIND_LUT4_IQ4_XS,
                    oxn::MOE_KIND_LUT4_IQ4_XS,
                    g_lut4.record,
                    false
                ))
            );
            // Q6_K is not natively supported by Qwen4's legacy MoE path when W4A8 is off.
            assert_eq!(resolve_layer_moe_dispatch(&g_q6k, &npu_off, true), None);
        }

        // 2. Wave 11 skeleton backward compat (`CAP_W4A8_MOE` absent) with `OXN_W4A8_MOE=auto|1`
        //    must fall back cleanly to native Q4_K / Q5_K / LUT4.
        for mode in [oxn::wfmt::W4a8MoeMode::Auto, oxn::wfmt::W4a8MoeMode::On] {
            let _guard = TestW4a8MoeModeGuard::set(mode);
            let wave11_caps = oxn::CAPS_ALL & !oxn::CAP_W4A8_MOE;
            let npu_w11 = Qwen4NpuPrefill::open_for_moe_test(wave11_caps, 32 << 20);
            assert!(!npu_w11.supports_moe_ffn_w4a8());
            assert!(!npu_w11.moe_w4a8_active());
            assert_eq!(
                resolve_layer_moe_dispatch(&g_q4k, &npu_w11, true),
                Some((
                    oxn::MOE_KIND_Q4K_8X8,
                    oxn::MOE_KIND_Q4K_8X8,
                    g_q4k.record,
                    false
                ))
            );
        }

        // 3. `OXN_W4A8_MOE=auto` with `CAP_W4A8_MOE` activates `MOE_KIND_W4A8` (`1.52 MiB/expert`
        //    vs `1.69 MiB` Q4_K — fits MORE hot experts per FastRPC slab!).
        let _guard_auto = TestW4a8MoeModeGuard::set(oxn::wfmt::W4a8MoeMode::Auto);
        let npu_w4a8 = Qwen4NpuPrefill::open_for_moe_test(oxn::CAPS_ALL, 32 << 20);
        assert!(npu_w4a8.supports_moe_ffn_w4a8());
        assert!(npu_w4a8.moe_w4a8_active());
        assert_eq!(W4A8_EXP_BYTES, 1_597_440);
        assert_eq!(W4A8_SLOT_BYTES, 1_597_440);
        assert!(
            W4A8_SLOT_BYTES < g_q4k.slot,
            "W4A8 slot ({W4A8_SLOT_BYTES} B) must be smaller than Q4_K slot ({} B)",
            g_q4k.slot
        );
        let (q4k_hot_n, _) =
            crate::npu_prefill::plan_hot_slabs(&[g_q4k.slot; 10], 32, 256 << 20, 8, 32 << 20);
        let (w4a8_hot_n, _) =
            crate::npu_prefill::plan_hot_slabs(&[W4A8_SLOT_BYTES; 10], 32, 256 << 20, 8, 32 << 20);
        assert!(
            w4a8_hot_n > q4k_hot_n,
            "W4A8 ({w4a8_hot_n} hot/layer) must fit more hot experts per slab than Q4_K ({q4k_hot_n})"
        );
        for (name, g) in [
            ("q4k", &g_q4k),
            ("q5k", &g_q5k),
            ("q6k", &g_q6k),
            ("lut4_iq4_xs", &g_lut4),
        ] {
            assert_eq!(resolve_layer_moe_dispatch(g, &npu_w4a8, false), None);
            assert_eq!(
                resolve_layer_moe_dispatch(g, &npu_w4a8, true),
                Some((oxn::MOE_KIND_W4A8, oxn::MOE_KIND_W4A8, W4A8_EXP_BYTES, true)),
                "{name} must dispatch to OXN_MOE_W_W4A8 when OXN_W4A8_MOE=auto + CAP_W4A8_MOE"
            );
        }

        // 4. Build deterministic Q4_K_8x8, Q5_K_8x8, Q6_K_8x8, and LUT4_IQ4_XS matrices & verify
        //    W4A8 packer accuracy against exact FP32 dequantized source weights.
        let mut seed = 0x5160_4a80_cafe_babeu64;
        let next_u64 = |s: &mut u64| {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *s
        };
        let next_f32 = |s: &mut u64| ((next_u64(s) >> 40) as f32) * (2.0 / 16_777_216.0) - 1.0;

        let cosine = |a: &[f32], b: &[f32]| -> f64 {
            assert_eq!(a.len(), b.len());
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            dot / (na.sqrt() * nb.sqrt()).max(1e-30)
        };

        let make_qk_8x8_and_f32 =
            |qt: kernels_sys::QType, rows: usize, k: usize, s: &mut u64| -> (Vec<u8>, Vec<f32>) {
                let rb = qt.row_bytes(k);
                let mut raw = vec![0u8; rows * rb];
                for b in &mut raw {
                    *b = (next_u64(s) >> 56) as u8;
                }
                let nb = k / 256;
                let bb = qt.block_bytes();
                for r in 0..rows {
                    for b in 0..nb {
                        let off = r * rb + b * bb;
                        match qt {
                            kernels_sys::QType::Q4K | kernels_sys::QType::Q5K => {
                                raw[off] = 0x00;
                                raw[off + 1] = 0x10; // d = 2^-12 (~2.44e-4)
                                raw[off + 2] = 0x00;
                                raw[off + 3] = 0x0c; // dmin = 2^-13 (~1.22e-4)
                            }
                            kernels_sys::QType::Q6K => {
                                raw[off + 208] = 0x00;
                                raw[off + 209] = 0x10; // d = 2^-12
                            }
                            _ => {}
                        }
                    }
                }
                let mut f32_w = vec![0.0f32; rows * k];
                for r in 0..rows {
                    kernels_sys::dequantize_row(
                        qt,
                        &raw[r * rb..(r + 1) * rb],
                        &mut f32_w[r * k..(r + 1) * k],
                    );
                }
                let mut packed = vec![0u8; raw.len()];
                kernels_sys::repack(qt, &raw, &mut packed, rows, k);
                (packed, f32_w)
            };

        // Verify Q5_K_8x8, Q6_K_8x8, and LUT4_IQ4_XS direct packers produce high-cosine W4A8 weights.
        for (qt, layout, w) in [
            (
                kernels_sys::QType::Q5K,
                ExpertLayout::Repack8x8(kernels_sys::QType::Q5K),
                W::Q5K,
            ),
            (
                kernels_sys::QType::Q6K,
                ExpertLayout::Repack8x8(kernels_sys::QType::Q6K),
                W::Q6K,
            ),
        ] {
            let (packed, f32_ref) = make_qk_8x8_and_f32(qt, FF_EXP, N_EMBD, &mut seed);
            let mut w4a8_dst = vec![0u8; W4A8_GATE_BYTES];
            unsafe {
                pack_expert_matrix_to_w4a8(
                    layout,
                    w,
                    packed.as_ptr(),
                    packed.len(),
                    FF_EXP,
                    N_EMBD,
                    &mut w4a8_dst,
                );
            }
            let deq = oxn::wfmt::deq_moe_w4a8_matrix_f32(&w4a8_dst, FF_EXP, N_EMBD);
            let c = cosine(&deq, &f32_ref);
            assert!(c >= 0.985, "{qt:?} -> W4A8 weight cosine too low: {c:.6}");
        }
        // Synthetic block_lut4_r4 (IQ4_XS) matrix parity vs exact LUT4 dequant.
        {
            const T0: [i8; 16] = [
                -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
            ];
            let no = FF_EXP / 32;
            let nb = N_EMBD / 256;
            let strip_b = 8 * nb * 560;
            let mut lut4_src = vec![0u8; no * strip_b];
            let mut lut4_ref = vec![0.0f32; FF_EXP * N_EMBD];
            for ot in 0..no {
                for g in 0..8 {
                    for kb in 0..nb {
                        let b = &mut lut4_src[ot * strip_b + (g * nb + kb) * 560
                            ..ot * strip_b + (g * nb + kb + 1) * 560];
                        let mut df = [0.0f32; 4];
                        for r in 0..4 {
                            df[r] = 1e-4 * (1.0 + 0.25 * r as f32);
                            b[r * 4..(r + 1) * 4].copy_from_slice(&df[r].to_le_bytes());
                        }
                        for ib in 0..8 {
                            for r in 0..4 {
                                let sb = (((next_u64(&mut seed) >> 56) as i8) % 15).clamp(-15, 15);
                                b[16 + ib * 4 + r] = sb as u8;
                            }
                            for idx in 0..64 {
                                b[48 + ib * 64 + idx] = (next_u64(&mut seed) >> 56) as u8;
                            }
                            for r in 0..4 {
                                let row = ot * 32 + g * 4 + r;
                                let sc = df[r] * (b[16 + ib * 4 + r] as i8) as f32;
                                let hi = r >= 2;
                                let pair = r & 1;
                                for kl in 0..32 {
                                    let qbyte =
                                        b[48 + ib * 64 + (kl >> 3) * 16 + pair * 8 + (kl & 7)];
                                    let nib = if hi { qbyte >> 4 } else { qbyte & 0x0f } as usize;
                                    lut4_ref[row * N_EMBD + kb * 256 + ib * 32 + kl] =
                                        sc * T0[nib] as f32;
                                }
                            }
                        }
                    }
                }
            }
            let mut w4a8_dst = vec![0u8; W4A8_GATE_BYTES];
            pack_moe_w4a8_from_lut4(0, &mut w4a8_dst, &lut4_src, FF_EXP, N_EMBD);
            let deq = oxn::wfmt::deq_moe_w4a8_matrix_f32(&w4a8_dst, FF_EXP, N_EMBD);
            let c = cosine(&deq, &lut4_ref);
            assert!(
                c >= 0.985,
                "LUT4_IQ4_XS -> W4A8 weight cosine too low: {c:.6}"
            );
        }

        // 5. End-to-end `Emu::with_moe_caps(8 << 20, 1, CAPS_ALL)` execution & FP32 reference parity
        //    covering BOTH hot-expert zero-copy `rpcmem` slabs (`W4a8LayerHotCache`) AND transient
        //    staging (`st.w` + `MoeWBankCache`), multiwave + A/B split, gather_rows + host-gather,
        //    and fused `xyd` staging!
        const NT: usize = 96;
        const N_EXP: usize = 12;
        let mut src_x = vec![0.0f32; NT * N_EMBD];
        for v in &mut src_x {
            *v = next_f32(&mut seed) * 1.2;
        }
        let mut exp_buf = vec![0u8; N_EXP * g_q4k.slot];
        let mut ref_g = Vec::with_capacity(N_EXP);
        let mut ref_u = Vec::with_capacity(N_EXP);
        let mut ref_d = Vec::with_capacity(N_EXP);
        for e in 0..N_EXP {
            let base = e * g_q4k.slot;
            let (gp, gf) = make_qk_8x8_and_f32(kernels_sys::QType::Q4K, FF_EXP, N_EMBD, &mut seed);
            let (up, uf) = make_qk_8x8_and_f32(kernels_sys::QType::Q4K, FF_EXP, N_EMBD, &mut seed);
            let (dp, df) = make_qk_8x8_and_f32(kernels_sys::QType::Q4K, N_EMBD, FF_EXP, &mut seed);
            exp_buf[base..base + g_q4k.gate_bytes].copy_from_slice(&gp);
            exp_buf[base + g_q4k.gate_bytes..base + 2 * g_q4k.gate_bytes].copy_from_slice(&up);
            exp_buf[base + 2 * g_q4k.gate_bytes..base + 2 * g_q4k.gate_bytes + g_q4k.down_bytes]
                .copy_from_slice(&dp);
            ref_g.push(gf);
            ref_u.push(uf);
            ref_d.push(df);
        }

        let counts = [42usize, 35, 32, 27, 23, 19, 16, 13, 11, 9, 7, 5];
        let pairs: Vec<Vec<(u32, u32)>> = counts
            .iter()
            .enumerate()
            .map(|(e, &np)| {
                (0..np)
                    .map(|j| (((j * 5 + e * 7) % NT) as u32, (e % TOP_K) as u32))
                    .collect()
            })
            .collect();
        let exp_ids: Vec<u32> = (0..N_EXP as u32).collect();
        let ready_state = AtomicU8::new(READY);
        let entries: Vec<Entry> = (0..N_EXP)
            .map(|e| Entry {
                ptr: unsafe { exp_buf.as_ptr().add(e * g_q4k.slot) },
                state: &ready_state as *const AtomicU8,
                npu_slot: NO_NPU_SLOT,
                npu_off: 0,
            })
            .collect();

        // Compute exact FP32 reference for every routed `(expert, m)` pair.
        let mut fp32_ref = vec![0.0f32; N_EXP * 64 * N_EMBD];
        let mut mid = vec![0.0f32; FF_EXP];
        for e in 0..N_EXP {
            for (m, &(tok, _)) in pairs[e].iter().enumerate() {
                let x = &src_x[tok as usize * N_EMBD..(tok as usize + 1) * N_EMBD];
                #[expect(clippy::needless_range_loop)]
                for j in 0..FF_EXP {
                    let mut gv = 0.0f32;
                    let mut uv = 0.0f32;
                    let ro = j * N_EMBD;
                    for c in 0..N_EMBD {
                        gv += x[c] * ref_g[e][ro + c];
                        uv += x[c] * ref_u[e][ro + c];
                    }
                    mid[j] = (gv / (1.0 + (-gv).exp())) * uv;
                }
                let out_off = (e * 64 + m) * N_EMBD;
                for j in 0..N_EMBD {
                    let mut acc = 0.0f32;
                    let ro = j * FF_EXP;
                    for c in 0..FF_EXP {
                        acc += mid[c] * ref_d[e][ro + c];
                    }
                    fp32_ref[out_off + j] = acc;
                }
            }
        }

        // Helper to execute planned W4A8 waves against `npu` and unpack outputs.
        let exec_w4a8_waves = |npu: &Qwen4NpuPrefill,
                               st: crate::npu_prefill::MoeStaging,
                               waves: &[MoeWave],
                               cache: &mut MoeWBankCache,
                               mut hot: Option<&mut W4a8LayerHotCache>|
         -> Vec<f32> {
            let mut out = vec![0.0f32; N_EXP * 64 * N_EMBD];
            unsafe {
                std::ptr::write_bytes(st.y.ptr, 0x33, st.y.len);
                if waves.first().is_some_and(|w| w.gather_rows) {
                    for t in 0..NT {
                        assert!(Qwen4Experts::pack_moe_x_rowmajor_row(
                            src_x.as_ptr().add(t * N_EMBD),
                            N_EMBD,
                            st.x.ptr.cast::<u16>().add(t * N_EMBD),
                        ));
                    }
                }
                for w in waves {
                    assert!(w.is_w4a8);
                    assert_eq!(w.args.gate_kind, oxn::MOE_KIND_W4A8);
                    assert_eq!(w.args.down_kind, oxn::MOE_KIND_W4A8);
                    assert!(
                        w.copies.is_empty(),
                        "W4A8 waves must use w4a8_packs, not copies"
                    );
                    for &(src_addr, dst_addr, hot_commit) in &w.w4a8_copies {
                        std::ptr::copy_nonoverlapping(
                            src_addr as *const u8,
                            dst_addr as *mut u8,
                            W4A8_EXP_BYTES,
                        );
                        if let (Some(h), Some((slot_idx, exp_id))) =
                            (hot.as_deref_mut(), hot_commit)
                        {
                            h.commit_packed(slot_idx, exp_id as usize);
                        }
                    }
                    for task in &w.w4a8_packs {
                        for mat in 0..3 {
                            pack_expert_mat_to_w4a8(
                                &g_q4k,
                                entries[task.local].ptr,
                                task.dst_addr as *mut u8,
                                mat,
                            );
                        }
                        if let (Some(h), Some((slot_idx, exp_id))) =
                            (hot.as_deref_mut(), task.hot_commit)
                        {
                            h.commit_packed(slot_idx, exp_id as usize);
                        }
                    }
                    cache.commit_tags(&w.staged_tags);
                    if !w.gather_rows {
                        for &(wi, rt) in &w.tiles {
                            let local = w.locals[wi];
                            assert!(Qwen4Experts::pack_expert_x_tile(
                                src_x.as_ptr(),
                                N_EMBD * std::mem::size_of::<f32>(),
                                &pairs[local],
                                rt,
                                st.x.ptr.add(w.x_offs[wi]).cast(),
                            ));
                        }
                    }
                    let d_rel = (w.args.d_off - st.d_off) as usize;
                    std::ptr::copy_nonoverlapping(
                        w.descs.as_ptr(),
                        st.d.ptr.add(d_rel).cast(),
                        w.descs.len(),
                    );
                    if w.gather_rows && !w.tok_idx.is_empty() {
                        let idx_base =
                            (w.descs.len() * std::mem::size_of::<oxn::MoeDesc>() + 63) & !63;
                        std::ptr::copy_nonoverlapping(
                            w.tok_idx.as_ptr(),
                            st.d.ptr.add(d_rel + idx_base).cast(),
                            w.tok_idx.len(),
                        );
                    }
                    npu.launch_moe_ffn(w.args).expect("w4a8 moe launch");
                    npu.wait_moe_ffn().expect("w4a8 moe wait");
                    for &(wi, rt) in &w.tiles {
                        let local = w.locals[wi];
                        let np = pairs[local].len();
                        let dst_e = out.as_mut_ptr().add(local * 64 * N_EMBD);
                        let pseudo_pairs: Vec<(u32, u32)> =
                            (0..np).map(|m| (m as u32, 0u32)).collect();
                        assert!(Qwen4Experts::unpack_expert_y_tile(
                            st.y.ptr.add(w.y_offs[wi]).cast(),
                            &pseudo_pairs,
                            rt,
                            dst_e.cast(),
                            N_EMBD * std::mem::size_of::<f32>(),
                            N_EMBD * std::mem::size_of::<f32>(),
                        ));
                    }
                }
            }
            out
        };

        // 5a. Hot-expert zero-copy `rpcmem` slab path (`W4a8LayerHotCache`, 4 hot slots) +
        //     transient `st.w` staging for remaining experts!
        let st_sep = npu_w4a8.moe_staging().expect("moe staging");
        assert!(can_use_moe_gather_rows(
            npu_w4a8.supports_moe_ffn_gather_rows(),
            NT,
            st_sep.x.len,
            npu_w4a8.vtcm_bytes(),
            oxn::MOE_KIND_W4A8,
            oxn::MOE_KIND_W4A8,
        ));
        let hot_n = 4usize;
        let slices = npu_w4a8
            .alloc_moe_hot_tier(&[W4A8_SLOT_BYTES], hot_n)
            .expect("alloc W4A8 hot tier");
        assert!(!slices.is_empty() && slices[0].slots >= hot_n);
        let mut hot_cache = W4a8LayerHotCache::from_slice(&slices[0]);
        let mut bank_cache = MoeWBankCache::default();
        let stride = W4A8_EXP_BYTES.div_ceil(128) * 128;
        bank_cache.prepare_with_kind(st_sep, stride, 2, true);

        // Pass 1: populates all 4 hot `rpcmem` slots + stages remaining experts in `st.w`.
        let waves_hot_p1 = plan_moe_waves_impl(
            &pairs,
            &entries,
            st_sep,
            true,
            true,
            W4A8_EXP_BYTES,
            oxn::MOE_KIND_W4A8,
            oxn::MOE_KIND_W4A8,
            8,
            true,
            true,
            Some(&bank_cache),
            0,
            &exp_ids,
            true,
            Some(&mut hot_cache),
            None,
        );
        assert!(!waves_hot_p1.is_empty());
        let p1_hot_packs: usize = waves_hot_p1
            .iter()
            .flat_map(|w| w.w4a8_packs.iter())
            .filter(|t| t.hot_commit.is_some())
            .count();
        assert_eq!(
            p1_hot_packs, hot_n,
            "Pass 1 must pack all {hot_n} empty W4A8 hot slots"
        );
        let out_hot_p1 = exec_w4a8_waves(
            &npu_w4a8,
            st_sep,
            &waves_hot_p1,
            &mut bank_cache,
            Some(&mut hot_cache),
        );
        #[expect(clippy::needless_range_loop)]
        for e in 0..hot_n {
            assert!(
                hot_cache.exp_to_slot[e] >= 0,
                "expert {e} must be resident in W4a8LayerHotCache after Pass 1"
            );
        }

        // Verify cosine >= 0.98 vs exact FP32 reference across every offloaded expert!
        let offloaded_locals: Vec<usize> = waves_hot_p1
            .iter()
            .flat_map(|w| w.locals.iter().copied())
            .collect();
        assert!(offloaded_locals.len() >= 6);
        let mut got_flat = Vec::new();
        let mut ref_flat = Vec::new();
        for &e in &offloaded_locals {
            let np = pairs[e].len();
            let base = e * 64 * N_EMBD;
            got_flat.extend_from_slice(&out_hot_p1[base..base + np * N_EMBD]);
            ref_flat.extend_from_slice(&fp32_ref[base..base + np * N_EMBD]);
        }
        let cos_hot = cosine(&got_flat, &ref_flat);
        assert!(
            cos_hot >= 0.98,
            "W4A8 hot-slab + staging cosine vs FP32 must be >= 0.98 (got {cos_hot:.6})"
        );

        // Pass 2 (same routing): ALL 4 hot experts hit zero-copy (`0` hot packs!) AND produce
        // bitwise-identical output!
        let waves_hot_p2 = plan_moe_waves_impl(
            &pairs,
            &entries,
            st_sep,
            true,
            true,
            W4A8_EXP_BYTES,
            oxn::MOE_KIND_W4A8,
            oxn::MOE_KIND_W4A8,
            8,
            true,
            true,
            Some(&bank_cache),
            0,
            &exp_ids,
            true,
            Some(&mut hot_cache),
            None,
        );
        let p2_hot_packs: usize = waves_hot_p2
            .iter()
            .flat_map(|w| w.w4a8_packs.iter())
            .filter(|t| t.hot_commit.is_some())
            .count();
        assert_eq!(
            p2_hot_packs, 0,
            "Pass 2 must hit all {hot_n} W4A8 hot slots zero-copy with 0 repacks"
        );
        let out_hot_p2 = exec_w4a8_waves(
            &npu_w4a8,
            st_sep,
            &waves_hot_p2,
            &mut bank_cache,
            Some(&mut hot_cache),
        );
        assert_eq!(
            out_hot_p1, out_hot_p2,
            "Zero-copy hot-slab W4A8 Pass 2 must be bitwise identical to Pass 1"
        );

        // 5b. Pure transient staging (`W4a8LayerHotCache` absent, multiwave + A/B split, gather +
        //     host-gather, AND fused `16 MiB` `xyd` staging): must be BITWISE IDENTICAL to hot-slab!
        for (multiwave, gather_rows, use_fused) in [
            (true, true, false),
            (true, false, false),
            (false, true, false),
            (true, true, true),
        ] {
            let npu_tr = if use_fused {
                Qwen4NpuPrefill::open_for_fused_moe_test(oxn::CAPS_ALL, 32 << 20)
            } else {
                Qwen4NpuPrefill::open_for_moe_test(oxn::CAPS_ALL, 32 << 20)
            };
            assert!(npu_tr.moe_w4a8_active());
            let st_tr = npu_tr.moe_staging().expect("transient moe staging");
            let mut tr_cache = MoeWBankCache::default();
            tr_cache.prepare_with_kind(st_tr, stride, if multiwave { 2 } else { 1 }, true);
            let waves_tr = plan_moe_waves_impl(
                &pairs,
                &entries,
                st_tr,
                false,
                gather_rows,
                W4A8_EXP_BYTES,
                oxn::MOE_KIND_W4A8,
                oxn::MOE_KIND_W4A8,
                8,
                true,
                multiwave,
                Some(&tr_cache),
                0,
                &exp_ids,
                true,
                None,
                None,
            );
            assert!(!waves_tr.is_empty());
            let out_tr = exec_w4a8_waves(&npu_tr, st_tr, &waves_tr, &mut tr_cache, None);
            assert_eq!(
                out_tr, out_hot_p1,
                "Transient W4A8 staging (multiwave={multiwave}, gather={gather_rows}, fused={use_fused}) must be bitwise identical to hot-slab W4A8"
            );
        }
    }

    #[cfg(feature = "npu-prefill")]
    #[test]
    fn v0517_w4a8_host_bank_budget_math() {
        let gib = 1u64 << 30;
        let mib = 1usize << 20;
        let min_cpu = 2 * gib;

        // 1. When avail_after_hot <= min_cpu_arena, carvable == 0 -> always returns 0 (OOM-immune).
        assert_eq!(resolve_w4a8_host_bank_budget(None, 0, min_cpu, LAYERS), 0);
        assert_eq!(
            resolve_w4a8_host_bank_budget(None, min_cpu, min_cpu, LAYERS),
            0
        );
        assert_eq!(
            resolve_w4a8_host_bank_budget(Some("2048"), min_cpu, min_cpu, LAYERS),
            0
        );

        // 2. Default (unset) is `min(2.50 GiB, avail_after_hot / 4, carvable)`.
        assert_eq!(
            resolve_w4a8_host_bank_budget(None, 6 * gib, min_cpu, LAYERS),
            1536 * mib // 6 GiB / 4 = 1.5 GiB < 2.5 GiB
        );
        assert_eq!(
            resolve_w4a8_host_bank_budget(None, 20 * gib, min_cpu, LAYERS),
            2560 * mib // capped at 2.50 GiB
        );

        // 3. `OXE_W4A8_HOST_BANK_MB=0|off|false` explicitly disables the bank.
        for off in ["0", "off", "OFF", "false", "no"] {
            assert_eq!(
                resolve_w4a8_host_bank_budget(Some(off), 20 * gib, min_cpu, LAYERS),
                0
            );
        }

        // 4. Explicit positive MiB override respects both requested cap and carvable headroom.
        assert_eq!(
            resolve_w4a8_host_bank_budget(Some("1024"), 20 * gib, min_cpu, LAYERS),
            1024 * mib
        );
        assert_eq!(
            resolve_w4a8_host_bank_budget(Some("6144"), 20 * gib, min_cpu, LAYERS),
            6144 * mib
        );
        // Oversized request on tight pool (4 GiB avail, 2 GiB min_cpu) clamps to 2 GiB carvable!
        assert_eq!(
            resolve_w4a8_host_bank_budget(Some("8192"), 4 * gib, min_cpu, LAYERS),
            2usize << 30
        );

        // 5. Never exceeds `n_w4a8_layers * EXPERTS * W4A8_EXP_BYTES`, and 0 layers -> 0.
        assert_eq!(resolve_w4a8_host_bank_budget(None, 20 * gib, min_cpu, 0), 0);
        assert_eq!(
            resolve_w4a8_host_bank_budget(Some("4096"), 20 * gib, min_cpu, 1),
            EXPERTS * W4A8_EXP_BYTES
        );
    }

    #[cfg(feature = "npu-prefill")]
    #[test]
    fn purwa_residency_preserves_native_quota() {
        // UD-Q4_K_S sidecar geometry. Simulate 32 GiB and three 850 MiB PDs.
        let slot = 72 * (1 << 20) + (1 << 18);
        let total = (EXPERTS * slot) as u64;
        let floor = 2304 << 20;
        let reserve = floor + (1 << 30);
        for (available_mib, expected) in [(19008, 217), (19232, 220), (19512, 224), (22000, 256)] {
            let memory = admission::Memory {
                total: 32 << 30,
                available: available_mib << 20,
                resident: 3 * (850 << 20),
                cgroup_free: 26 << 30,
            };
            let free = memory.experts(reserve, slot as u64).unwrap();
            let strict = plan_w4a8_pre_arena_budgets(None, false, 0, free, floor, 0, total, slot);
            assert_eq!(strict.1, expected);
            let hot = free.saturating_sub(total).min(3 * (128 << 20));
            for bank in [None, Some("2560")] {
                let (_, quota, bytes) =
                    plan_w4a8_pre_arena_budgets(bank, true, LAYERS, free, floor, hot, total, slot);
                assert_eq!((quota, bytes), (strict.1, strict.2));
            }
        }
    }

    #[cfg(feature = "npu-prefill")]
    #[test]
    fn v0518_w4a8_host_bank_pre_arena_carving_32gib() {
        let gib = 1u64 << 30;
        let mib = 1u64 << 20;
        // Simulated 32 GiB Snapdragon X host:
        // - ~24 GiB MemAvailable before expert cache load
        // - ~19 GiB Q4_K sidecar (40 layers * 256 experts * ~1.90 MiB/expert -> sum_slot = 76 MiB)
        // - 1.0 GiB KV budget, 2.25 GiB os_floor (MemorySwapMax=0, no swap), 1.0 GiB W4A8 hot tier
        let avail_before_load = 24 * gib;
        let kv_budget = gib;
        let os_floor = 2304 * mib; // 2.25 GiB
        let free_for_experts = avail_before_load - os_floor - kv_budget; // 20.75 GiB
        let sum_slot = (76 * mib) as usize;
        let total_sidecar = (EXPERTS * sum_slot) as u64; // 19.0 GiB
        let w4a8_hot_tier = gib;

        // 1. OXN_W4A8_MOE=auto|1 (any_layer_w4a8=true): pre-arena carving activates cleanly!
        let (bank_budget, quota, cpu_arena_bytes) = plan_w4a8_pre_arena_budgets(
            None,
            true,
            LAYERS,
            free_for_experts,
            os_floor,
            w4a8_hot_tier,
            total_sidecar,
            sum_slot,
        );
        assert_eq!(bank_budget, (512 * mib) as usize);
        let bank = W4a8HostBank::new(bank_budget, LAYERS, W4A8_EXP_BYTES)
            .expect("W4a8HostBank must activate on 32 GiB host");
        assert!(
            (300..=350).contains(&bank.capacity),
            "expected ~330 zero-repack slots on 32 GiB host, got {}",
            bank.capacity
        );
        assert!(
            matches!(bank.backing, HostBankBacking::Arena(_)),
            "W4a8HostBank must stay demand-paged THP Arena"
        );
        let total_expert_mem =
            (cpu_arena_bytes as u64) + (bank.mapped_bytes() as u64) + w4a8_hot_tier;
        assert!(
            total_expert_mem <= free_for_experts,
            "cpu_arena ({cpu_arena_bytes}) + bank ({}) + hot ({w4a8_hot_tier}) must stay <= free_for_experts ({free_for_experts})",
            bank.mapped_bytes()
        );
        let remaining_os_headroom = avail_before_load - total_expert_mem - kv_budget;
        assert!(
            remaining_os_headroom >= W4A8_HOST_BANK_SAFETY_FLOOR_BYTES,
            "remaining OS headroom ({remaining_os_headroom}) must stay >= 2.50 GiB floor"
        );
        assert!(
            quota >= 200,
            "32 GiB host should keep high CPU arena residency alongside W4a8HostBank, got {quota}/{EXPERTS}"
        );

        // 2. OXN_W4A8_MOE=off (any_layer_w4a8=false): MUST reserve 0 B for W4a8HostBank!
        let (bank_off, quota_off, arena_off) = plan_w4a8_pre_arena_budgets(
            None,
            false,
            0,
            free_for_experts,
            os_floor,
            0,
            total_sidecar,
            sum_slot,
        );
        assert_eq!(bank_off, 0);
        assert_eq!(quota_off, EXPERTS);
        assert_eq!(arena_off as u64, total_sidecar);

        // 3. Explicit OXE_W4A8_HOST_BANK_MB=1024 is respected and stays inside free_for_experts.
        let (bank_1g, quota_1g, arena_1g) = plan_w4a8_pre_arena_budgets(
            Some("1024"),
            true,
            LAYERS,
            free_for_experts,
            os_floor,
            w4a8_hot_tier,
            total_sidecar,
            sum_slot,
        );
        assert_eq!(bank_1g, bank_budget);
        assert!((arena_1g as u64) + (bank_1g as u64) + w4a8_hot_tier <= free_for_experts);
        assert_eq!(quota_1g, quota);

        // 4. Explicit OXE_W4A8_HOST_BANK_MB=0 disables the bank without deducting extra_floor.
        let (bank_dis, quota_dis, arena_dis) = plan_w4a8_pre_arena_budgets(
            Some("0"),
            true,
            LAYERS,
            free_for_experts,
            os_floor,
            w4a8_hot_tier,
            total_sidecar,
            sum_slot,
        );
        assert_eq!(bank_dis, 0);
        assert!(quota_dis >= quota_1g);
        assert!((arena_dis as u64) + w4a8_hot_tier <= free_for_experts);
    }

    #[cfg(feature = "npu-prefill")]
    #[test]
    fn v0517_w4a8_host_bank_hit_miss_eviction_and_pin_safety() {
        let slot_b = 4096usize;
        // Bounded capacity = 3 slots.
        let mut bank = W4a8HostBank::new(3 * slot_b, 4, slot_b).expect("create small bank");
        assert_eq!(bank.capacity, 3);

        // Pass 1: fill 3 distinct experts across layers 0 and 1.
        bank.begin_pass();
        assert!(bank.lookup(0, 1).is_none());
        let (s0, p0) = bank.reserve_for_pack(0, 1).expect("slot 0");
        // Uncommitted slot must NOT be returned by lookup yet!
        assert!(bank.lookup(0, 1).is_none());
        unsafe { std::ptr::write_bytes(p0, 0x11, slot_b) };
        bank.commit(s0, 0, 1);

        let (s1, p1) = bank.reserve_for_pack(0, 2).expect("slot 1");
        unsafe { std::ptr::write_bytes(p1, 0x22, slot_b) };
        bank.commit(s1, 0, 2);

        let (s2, p2) = bank.reserve_for_pack(1, 7).expect("slot 2");
        unsafe { std::ptr::write_bytes(p2, 0x33, slot_b) };
        bank.commit(s2, 1, 7);

        // All 3 slots are pinned in Pass 1: a 4th miss in the SAME pass must NOT evict any pinned slot!
        assert!(
            bank.reserve_for_pack(1, 8).is_none(),
            "pin_epoch must protect all slots reserved in the current layer pass"
        );
        assert_eq!(bank.evictions, 0);

        // Pass 2: lookup (0, 1) and (1, 7) -> hits (and pins them for Pass 2), leaving (0, 2) unpinned.
        bank.begin_pass();
        let h0 = bank.lookup(0, 1).expect("hit (0, 1)");
        let h2 = bank.lookup(1, 7).expect("hit (1, 7)");
        unsafe {
            assert_eq!(*h0, 0x11);
            assert_eq!(*h2, 0x33);
        }
        assert_eq!(bank.hits, 2);

        // Now reserve (2, 5): CLOCK must evict ONLY the unpinned victim (0, 2)!
        let (sv, pv) = bank
            .reserve_for_pack(2, 5)
            .expect("evict unpinned slot (0, 2)");
        assert_eq!(sv, s1);
        assert_eq!(bank.evictions, 1);
        assert!(bank.lookup(0, 2).is_none(), "evicted key must miss");
        unsafe { std::ptr::write_bytes(pv, 0x44, slot_b) };
        bank.commit(sv, 2, 5);

        // Pass 3: (0, 1), (1, 7), and (2, 5) all hit with exact stored bytes!
        bank.begin_pass();
        unsafe {
            assert_eq!(*bank.lookup(0, 1).unwrap(), 0x11);
            assert_eq!(*bank.lookup(1, 7).unwrap(), 0x33);
            assert_eq!(*bank.lookup(2, 5).unwrap(), 0x44);
        }
    }

    #[cfg(feature = "npu-prefill")]
    #[test]
    fn v0517_w4a8_host_bank_multipass_zero_repack_parity() {
        use crate::npu_prefill::{Qwen4NpuPrefill, TestW4a8MoeModeGuard};

        let _g = TestW4a8MoeModeGuard::set(oxn::wfmt::W4a8MoeMode::Auto);
        let npu = Qwen4NpuPrefill::open_for_moe_test(oxn::CAPS_ALL, 32 << 20);
        assert!(npu.moe_w4a8_active());
        let st = npu.moe_staging().expect("moe staging");

        let gate_bytes = FF_EXP * N_EMBD * std::mem::size_of::<f32>();
        let down_bytes = N_EMBD * FF_EXP * std::mem::size_of::<f32>();
        let exp_raw_bytes = 2 * gate_bytes + down_bytes;
        let g_raw = LayerGeom {
            gate_w: W::F32,
            down_w: W::F32,
            gate_layout: ExpertLayout::Raw,
            down_layout: ExpertLayout::Raw,
            gate_bytes,
            down_bytes,
            record: exp_raw_bytes,
            slot: exp_raw_bytes.div_ceil(4096) * 4096,
            base_off: 0,
        };
        const N_EXP: usize = 6;
        const NT: usize = 64;

        let mut raw_bufs: Vec<Vec<u8>> = Vec::with_capacity(N_EXP);
        for e in 0..N_EXP {
            let mut rec = vec![0u8; exp_raw_bytes];
            let fslice = unsafe {
                std::slice::from_raw_parts_mut(rec.as_mut_ptr() as *mut f32, exp_raw_bytes / 4)
            };
            for (idx, val) in fslice.iter_mut().enumerate() {
                let s = ((idx.wrapping_mul(31) ^ e.wrapping_mul(97)) % 17) as f32 - 8.0;
                *val = 0.015 * s;
            }
            raw_bufs.push(rec);
        }
        let entries: Vec<Entry> = raw_bufs
            .iter_mut()
            .map(|b| Entry {
                ptr: b.as_mut_ptr(),
                state: std::ptr::null(),
                npu_slot: 0,
                npu_off: 0,
            })
            .collect();
        let pairs: Vec<Vec<(u32, u32)>> = (0..N_EXP)
            .map(|e| {
                let n = 16 + (N_EXP - e) * 4;
                (0..n).map(|k| (((e * 7 + k) % NT) as u32, 0u32)).collect()
            })
            .collect();
        let exp_ids: Vec<u32> = (0..N_EXP as u32).collect();
        let mut src_x = vec![0.0f32; NT * N_EMBD];
        for (i, v) in src_x.iter_mut().enumerate() {
            *v = 0.04 * (((i * 19 + 5) % 23) as f32 - 11.0);
        }

        // Bounded host bank big enough to cache all 6 experts (16 MiB > 6 * 1.52 MiB).
        let mut host_bank =
            W4a8HostBank::new(16 << 20, LAYERS, W4A8_EXP_BYTES).expect("alloc host bank");
        assert!(host_bank.capacity >= N_EXP);

        let run_waves = |waves: &[MoeWave], bank: &mut W4a8HostBank, layer: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; N_EXP * 64 * N_EMBD];
            unsafe {
                std::ptr::write_bytes(st.y.ptr, 0, st.y.len);
                if waves.first().is_some_and(|w| w.gather_rows) {
                    for t in 0..NT {
                        assert!(Qwen4Experts::pack_moe_x_rowmajor_row(
                            src_x.as_ptr().add(t * N_EMBD),
                            N_EMBD,
                            st.x.ptr.cast::<u16>().add(t * N_EMBD),
                        ));
                    }
                }
                for w in waves {
                    for &(src_addr, dst_addr, _) in &w.w4a8_copies {
                        std::ptr::copy_nonoverlapping(
                            src_addr as *const u8,
                            dst_addr as *mut u8,
                            W4A8_EXP_BYTES,
                        );
                    }
                    for task in &w.w4a8_packs {
                        if let Some((slot_idx, bank_addr, exp_id)) = task.bank_cache {
                            for mat in 0..3 {
                                pack_expert_mat_to_w4a8(
                                    &g_raw,
                                    entries[task.local].ptr,
                                    bank_addr as *mut u8,
                                    mat,
                                );
                                let (moff, mlen) = w4a8_mat_range(mat);
                                std::ptr::copy_nonoverlapping(
                                    (bank_addr as *const u8).add(moff),
                                    (task.dst_addr as *mut u8).add(moff),
                                    mlen,
                                );
                            }
                            bank.commit(slot_idx, layer, exp_id as usize);
                        } else {
                            for mat in 0..3 {
                                pack_expert_mat_to_w4a8(
                                    &g_raw,
                                    entries[task.local].ptr,
                                    task.dst_addr as *mut u8,
                                    mat,
                                );
                            }
                        }
                    }
                    let d_rel = (w.args.d_off - st.d_off) as usize;
                    std::ptr::copy_nonoverlapping(
                        w.descs.as_ptr(),
                        st.d.ptr.add(d_rel).cast(),
                        w.descs.len(),
                    );
                    if w.gather_rows && !w.tok_idx.is_empty() {
                        let idx_base =
                            (w.descs.len() * std::mem::size_of::<oxn::MoeDesc>() + 63) & !63;
                        std::ptr::copy_nonoverlapping(
                            w.tok_idx.as_ptr(),
                            st.d.ptr.add(d_rel + idx_base).cast(),
                            w.tok_idx.len(),
                        );
                    }
                    npu.launch_moe_ffn(w.args).expect("w4a8 host bank launch");
                    npu.wait_moe_ffn().expect("w4a8 host bank wait");
                    for &(wi, rt) in &w.tiles {
                        let local = w.locals[wi];
                        let np = pairs[local].len();
                        let dst_e = out.as_mut_ptr().add(local * 64 * N_EMBD);
                        let pseudo_pairs: Vec<(u32, u32)> =
                            (0..np).map(|m| (m as u32, 0u32)).collect();
                        assert!(Qwen4Experts::unpack_expert_y_tile(
                            st.y.ptr.add(w.y_offs[wi]).cast(),
                            &pseudo_pairs,
                            rt,
                            dst_e.cast(),
                            N_EMBD * std::mem::size_of::<f32>(),
                            N_EMBD * std::mem::size_of::<f32>(),
                        ));
                    }
                }
            }
            out
        };

        // Pass 1 (cold bank): packs all offloaded experts once and caches them in `host_bank`.
        let waves_p1 = plan_moe_waves_impl(
            &pairs,
            &entries,
            st,
            false,
            true,
            W4A8_EXP_BYTES,
            oxn::MOE_KIND_W4A8,
            oxn::MOE_KIND_W4A8,
            8,
            true,
            true,
            None,
            0,
            &exp_ids,
            true,
            None,
            Some(&mut host_bank),
        );
        let p1_packs: usize = waves_p1.iter().map(|w| w.w4a8_packs.len()).sum();
        let p1_copies: usize = waves_p1.iter().map(|w| w.w4a8_copies.len()).sum();
        assert!(p1_packs >= 4 && p1_copies == 0);
        let out_p1 = run_waves(&waves_p1, &mut host_bank, 0);
        assert_eq!(host_bank.commits as usize, p1_packs);

        // Pass 2 (warm bank, NO `MoeWBankCache` — simulates subsequent turn/layer staging):
        // MUST hit `W4a8HostBank` with 0 repacks and produce bitwise-identical output!
        let waves_p2 = plan_moe_waves_impl(
            &pairs,
            &entries,
            st,
            false,
            true,
            W4A8_EXP_BYTES,
            oxn::MOE_KIND_W4A8,
            oxn::MOE_KIND_W4A8,
            8,
            true,
            true,
            None,
            0,
            &exp_ids,
            true,
            None,
            Some(&mut host_bank),
        );
        let p2_packs: usize = waves_p2.iter().map(|w| w.w4a8_packs.len()).sum();
        let p2_copies: usize = waves_p2.iter().map(|w| w.w4a8_copies.len()).sum();
        assert_eq!(p2_packs, 0, "warm W4a8HostBank pass must do 0 repacks");
        assert_eq!(
            p2_copies, p1_packs,
            "warm W4a8HostBank must memcpy all cached experts"
        );
        let out_p2 = run_waves(&waves_p2, &mut host_bank, 0);
        assert_eq!(
            out_p1, out_p2,
            "zero-repack W4a8HostBank Pass 2 must be bitwise identical to Pass 1"
        );
    }

    #[test]
    fn v0519_turbo_skip_moe_mask_protects_sinks_tail_and_ranks_middle() {
        let mut mask = Vec::new();
        let mut ranked = Vec::new();
        let scores: Vec<f32> = (0..1024).map(|i| i as f32).collect();

        // 1. Short prompt (< 4096) or short chunk (< 512) -> skips 0 tokens.
        assert_eq!(
            select_turbo_skip_mask(1024, 0, 2048, 50, &scores, &mut mask, &mut ranked),
            0
        );
        assert_eq!(
            select_turbo_skip_mask(256, 0, 5500, 50, &scores[..256], &mut mask, &mut ranked),
            0
        );
        assert!(mask.iter().all(|&m| m == 0));

        // 2. Leading chunk (gpos 0..1024 of 5500, keep_pct = 50):
        //    sinks 0..64 ALWAYS kept; of 960 middle tokens (64..1024), lowest 480 skipped, highest 480 kept!
        let n_skip = select_turbo_skip_mask(1024, 0, 5500, 50, &scores, &mut mask, &mut ranked);
        assert_eq!(n_skip, 480);
        #[expect(clippy::needless_range_loop)]
        for t in 0..64 {
            assert_eq!(mask[t], 0, "sink token {t} must never be skipped");
        }
        #[expect(clippy::needless_range_loop)]
        for t in 64..544 {
            assert_eq!(mask[t], 1, "low-score middle token {t} should be skipped");
        }
        #[expect(clippy::needless_range_loop)]
        for t in 544..1024 {
            assert_eq!(mask[t], 0, "high-score middle token {t} should be kept");
        }

        // 3. Tail chunk (gpos 4476..5500 of 5500, keep_pct = 50):
        //    last 256 tokens (local 768..1024) ALWAYS kept; of 768 middle tokens, 384 skipped!
        let mut tail_scores = scores.clone();
        tail_scores[10] = f32::NAN; // non-finite must never be skipped
        let n_skip_tail =
            select_turbo_skip_mask(1024, 4476, 5500, 50, &tail_scores, &mut mask, &mut ranked);
        assert_eq!(n_skip_tail, 384);
        assert_eq!(mask[10], 0, "non-finite score token must never be skipped");
        #[expect(clippy::needless_range_loop)]
        for t in 768..1024 {
            assert_eq!(
                mask[t], 0,
                "tail token {t} (last 256) must never be skipped"
            );
        }

        // 4. RAII guard arm/disarm check.
        assert_eq!(TURBO_SKIP_KEEP_PCT.load(Acquire), 0);
        {
            let _g = TurboSkipMoeGuard::enter(5500, 0, 50);
            assert_eq!(TURBO_SKIP_KEEP_PCT.load(Acquire), 50);
            assert_eq!(TURBO_SKIP_PROMPT_LEN.load(Relaxed), 5500);
        }
        assert_eq!(TURBO_SKIP_KEEP_PCT.load(Acquire), 0);
    }
}

#[cfg(any(
    all(feature = "npu-prefill", target_os = "linux", target_arch = "aarch64"),
    test
))]
#[inline]
fn dcache_line_stride_from_ctr(ctr_el0: u64) -> usize {
    let dmin_line = ((ctr_el0 >> 16) & 0xf) as u32;
    4usize << dmin_line
}

#[cfg(any(
    all(feature = "npu-prefill", target_os = "linux", target_arch = "aarch64"),
    test
))]
#[inline]
fn dcache_sync_offsets(addr: usize, bytes: usize, line: usize) -> Option<(usize, usize)> {
    debug_assert!(line.is_power_of_two());
    if bytes == 0 {
        return None;
    }
    let lead = addr & (line - 1);
    let total = lead.checked_add(bytes)?;
    Some((lead, total))
}

#[test]
fn dcache_sync_covers_ctr_stride_and_unaligned_tails() {
    assert_eq!(dcache_line_stride_from_ctr(3 << 16), 32);
    assert_eq!(dcache_line_stride_from_ctr(4 << 16), 64);
    assert_eq!(dcache_line_stride_from_ctr(5 << 16), 128);
    assert_eq!(dcache_sync_offsets(0x1000, 0, 64), None);
    // Aligned start, non-aligned tail: 65 bytes covers 2x 64-byte lines (0, 64).
    let (lead, total) = dcache_sync_offsets(0x1000, 65, 64).unwrap();
    assert_eq!((lead, total), (0, 65));
    assert_eq!((0..total).step_by(64).collect::<Vec<_>>(), vec![0, 64]);
    // 64B-aligned descriptor on a 128B DminLine CPU with a 10-byte tail.
    let (lead, total) = dcache_sync_offsets(0x1040, 100, 128).unwrap();
    assert_eq!((lead, total), (64, 164));
    assert_eq!((0..total).step_by(128).collect::<Vec<_>>(), vec![0, 128]);
}

#[test]
fn rendezvous_scope_orders_the_pinned_union_only() {
    let capture = RouteCapture::default();
    let mut ids = [9, 1, 4];
    capture.rendezvous(&mut ids, 2, 17, true);
    assert_eq!(ids, [9, 1, 4]);
    capture.rendezvous.store(true, Release);
    let scope = RendezvousGuard(&capture);
    capture.rendezvous(&mut ids, 2, 17, false);
    assert_eq!(ids, [9, 1, 4]);
    capture.rendezvous(&mut ids, 2, 17, true);
    assert_eq!(ids, [1, 4, 9]);
    drop(scope);
    assert!(!capture.rendezvous.load(Acquire));
    let reused = 2 * (2 * TOP_K - 3) as u64;
    assert_eq!(
        capture.totals.each_ref().map(|a| a.load(Relaxed)),
        [2, 4, 6, reused, reused * 17]
    );
}
