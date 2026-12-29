//! Opt-in Hexagon HMX dense prefill offload for Qwen4-35B-A3B via `oxn::linear`.
//!
//! Only large dense 2-D trunk projections (`blk.0..39.*`, `K >= 2048`, `O >= 2048`,
//! `O * K >= 2048 * 4096`, both dimensions multiples of 32) are placed on the NPU; routed experts,
//! embeddings, and decode (`T < min_tokens`) always run on CPU. Any backend error latches permanent
//! CPU fallback for the lifetime of the context (never retries, never crashes).

use std::cell::UnsafeCell;
use std::collections::{HashMap, VecDeque};
use std::ffi::{c_char, c_int, c_void, CStr};
use std::sync::atomic::{
    AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering,
};
use std::sync::{Arc, Condvar, Mutex};

use gguf::{GgmlType, TensorInfo};
use kernels_sys::QType;
use oxn::linear::{
    MoeCompletion, MoeDispatch, NpuAct, NpuConfig, NpuCtx, NpuLinear, NpuOut, WeightRows,
};
use oxn::wfmt::WFmt;
use oxn::Backend;

/// Default minimum ubatch width for offloading dense prefill projections to the NPU.
pub const DEFAULT_MIN_TOKENS: usize = 32;

/// Minimum speculative verify burst width when `OXE_QWEN4_VERIFY_HMX=auto|on|grouped`.
pub const DEFAULT_VERIFY_MIN_TOKENS: usize = 4;

/// Opt-in Qwen4 concurrent Hexagon+Oryon `M=4..31` speculative verify split (`OXE_QWEN4_VERIFY_HMX`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyHmxMode {
    Off,
    Auto,
    On,
    Grouped,
}

pub fn verify_hmx_env_mode() -> VerifyHmxMode {
    match std::env::var("OXE_QWEN4_VERIFY_HMX")
        .unwrap_or_else(|_| "auto".into())
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "on" | "1" | "true" => VerifyHmxMode::On,
        "auto" => VerifyHmxMode::Auto,
        "grouped" => VerifyHmxMode::Grouped,
        _ => VerifyHmxMode::Off,
    }
}

#[cfg(test)]
thread_local! {
    static TEST_W4A8_MOE_MODE: std::cell::Cell<Option<oxn::wfmt::W4a8MoeMode>> =
        const { std::cell::Cell::new(None) };
    static TEST_W8A8_CFG: std::cell::Cell<Option<oxn::wfmt::W8a8Config>> =
        const { std::cell::Cell::new(None) };
}

/// RAII override for `OXN_W4A8_MOE` in unit tests so parallel tests never mutate process env.
#[cfg(test)]
pub(crate) struct TestW4a8MoeModeGuard {
    prev: Option<oxn::wfmt::W4a8MoeMode>,
}

#[cfg(test)]
impl TestW4a8MoeModeGuard {
    pub(crate) fn set(mode: oxn::wfmt::W4a8MoeMode) -> Self {
        let prev = TEST_W4A8_MOE_MODE.with(|c| c.replace(Some(mode)));
        Self { prev }
    }
}

#[cfg(test)]
impl Drop for TestW4a8MoeModeGuard {
    fn drop(&mut self) {
        TEST_W4A8_MOE_MODE.with(|c| c.set(self.prev));
    }
}

/// RAII override for `OXN_W8A8` in unit tests so parallel tests never mutate process env.
#[cfg(test)]
pub(crate) struct TestW8a8ConfigGuard {
    prev: Option<oxn::wfmt::W8a8Config>,
}

#[cfg(test)]
impl TestW8a8ConfigGuard {
    pub(crate) fn set(cfg: oxn::wfmt::W8a8Config) -> Self {
        let prev = TEST_W8A8_CFG.with(|c| c.replace(Some(cfg)));
        Self { prev }
    }
}

#[cfg(test)]
impl Drop for TestW8a8ConfigGuard {
    fn drop(&mut self) {
        TEST_W8A8_CFG.with(|c| c.set(self.prev));
    }
}

/// Resolve Wave 12 W4A8 MoE opt-in mode (`OXN_W4A8_MOE=off|auto|1`, default `off` for `:strict`).
#[inline]
pub(crate) fn w4a8_moe_prepare_mode() -> oxn::wfmt::W4a8MoeMode {
    #[cfg(test)]
    if let Some(mode) = TEST_W4A8_MOE_MODE.with(|c| c.get()) {
        return mode;
    }
    oxn::wfmt::w4a8_moe_env_mode()
}

/// Resolve Wave 11B W8A8 dense HMX opt-in config (`OXN_W8A8=off|auto|1|2pass|3pass|nofwht`,
/// default `off` so `:strict` stays 100% bit-exact lossless).
#[inline]
pub(crate) fn w8a8_prepare_config() -> oxn::wfmt::W8a8Config {
    #[cfg(test)]
    if let Some(cfg) = TEST_W8A8_CFG.with(|c| c.get()) {
        return cfg;
    }
    oxn::wfmt::w8a8_env_config()
}

/// Pick a valid Wave 11B W8A8 `k_blk` dividing both `k` and `kc` whose VTCM footprint fits
/// `vtcm_bytes`.
/// - 3-pass (`!cfg.two_pass`): pins `k_blk = cfg.k_blk.min(512)` so signed 24-bit HMX readouts
///   (`512 * 127 * 127 = 8,258,048 < 2^23`) are mathematically wrap-proof on correlated rows.
/// - 2-pass with FWHT64 (`cfg.two_pass && cfg.fwht64`): selects up to `1536` (`1024` on Qwen4's
///   `K=2048` and `K=4096` shapes), capping below `2048` to avoid v73 UDMA wait cliffs; callers
///   pair this with `NpuCtx::add_certified_w8a8*` so every selected block size and readout shift
///   is mathematically certified against worst-case `127 * sum|q_w|` overflow at pack time.
#[expect(clippy::manual_is_multiple_of)]
fn pick_w8a8_k_blk(
    k: usize,
    kc: usize,
    cfg: oxn::wfmt::W8a8Config,
    vtcm_bytes: usize,
    swiglu: bool,
) -> Option<u32> {
    if k == 0 || kc == 0 {
        return None;
    }
    let mut flags = oxn::W8A8_F_X_TILES;
    if cfg.fwht64 {
        flags |= oxn::W8A8_F_FWHT64;
    }
    if cfg.two_pass {
        flags |= oxn::W8A8_F_2PASS;
    }
    if swiglu {
        flags |= oxn::W8A8_F_SWIGLU;
    } else {
        flags |= oxn::W8A8_F_YCOL;
    }
    let cands: &[u32] = if cfg.two_pass && cfg.fwht64 {
        &[1536, 1024, 768, 512, 256]
    } else {
        &[cfg.k_blk.min(512)]
    };
    for &kb in cands {
        if kb == 0
            || kb % 64 != 0
            || kb > oxn::W8A8_MAX_K_BLK
            || k % kb as usize != 0
            || kc % kb as usize != 0
        {
            continue;
        }
        if vtcm_bytes >= oxn::w8a8_vtcm_min(kc as u32, kb, flags) {
            return Some(kb);
        }
    }
    None
}

/// Place a W8A8 dense (or interleaved `SWIGLU`) projection using Wave B pack-time `Σ|q_w|`
/// certification (`add_certified_w8a8*`) whenever `cfg.two_pass && cfg.fwht64` and the tensor
/// fits in a single slab blob; otherwise falls back cleanly to multi-blob safe `k_blk <= 512`
/// without silently dropping tensors to CPU.
#[allow(clippy::too_many_arguments)]
fn place_w8a8_linear(
    ctx: &mut NpuCtx,
    name: &str,
    rows: &dyn WeightRows,
    k_blk: u32,
    cfg: oxn::wfmt::W8a8Config,
    preferred_session: Option<usize>,
    swiglu: bool,
) -> Result<Option<NpuLinear>, String> {
    let (o, k) = rows.shape();
    if cfg.two_pass && cfg.fwht64 && o >= 32 && o.is_multiple_of(32) && k >= 64 {
        let fallback = (1..=8)
            .rev()
            .map(|i| i * 64)
            .find(|&b| k.is_multiple_of(b))
            .unwrap_or(0) as u32;
        if fallback > 0 && k_blk >= fallback && (!swiglu || o.is_multiple_of(64)) {
            let strip = oxn::wfmt::DenseWFmt::W8A8 {
                k_blk: fallback,
                fwht64: true,
                two_pass: true,
            }
            .strip_bytes(k);
            if strip <= ctx.max_blob_bytes() / (o / 32) {
                let sess = preferred_session.unwrap_or(0).min(ctx.sessions() - 1);
                return if swiglu {
                    ctx.add_certified_w8a8_swiglu(name, rows, k_blk, true, true, sess)
                } else {
                    ctx.add_certified_w8a8(name, rows, k_blk, true, true, sess)
                };
            }
        }
    }
    ctx.add_linear_w8a8_rows_on_session_aligned(
        name,
        rows,
        k_blk.min(512),
        cfg.fwht64,
        cfg.two_pass,
        preferred_session,
        if swiglu { 2 } else { 1 },
    )
}

/// Maximum per-PD DMA-heap reservation (matches `oxn_host.c` `OXN_HOST_WINDOW_MAX` = 3.5 GiB).
const MAX_PD_BYTES: usize = 7usize << 29;

/// Safe per-PD cap when carving out the zero-copy hot-expert `rpcmem` tier (3.375 GiB = 3456 MiB,
/// leaving 128 MiB safety headroom under `MAX_PD_BYTES` = 3.50 GiB; hardware PDs with tighter
/// IOVA ceilings such as Purwa 850–900 MiB/PD stop cleanly on the first refused slab).
pub const HOT_TIER_PD_CAP: usize = 3456 << 20;

/// Maximum single hot-expert `rpcmem` slab size (128 MiB, matching the proven dense slab size
/// so `fastrpc_mmap` never rejects oversized buffers on Snapdragon X Linux).
pub const MAX_HOT_SLAB_BYTES: usize = 128 << 20;

/// Weight budget inside one PD (leaves headroom for act/out buffers and slab slack).
const DEFAULT_WEIGHT_BUDGET: usize = 2560 << 20;

/// Per-session activation staging buffer size for single-session (`ns == 1`) Qwen4-35B dense prefill
/// (two buffers `a0`, `a1`). Covers every dense linear up to `T = 2048` (`hc_down`: `2048 * 8192 * 2 = 32 MiB`)
/// and `blk.40.nextn.eh_proj` up to `n = 1024` (`4096 * 4096 * 2 = 32 MiB`).
pub const QWEN4_NPU_ACT_BYTES: usize = 32 << 20;

/// Per-session output staging buffer size for single-session (`ns == 1`) Qwen4-35B dense prefill.
/// Covers every dense linear up to `T = 2048` (`qkv_gate`: `2048 * 12288 * 2 = 48 MiB`).
pub const QWEN4_NPU_OUT_BYTES: usize = 64 << 20;

/// Per-session activation staging buffer size for multi-session (`ns > 1`, e.g. Purwa 3/4-session)
/// Qwen4-35B dense prefill (`2 × 16 = 32 MiB/PD`, saving `32 MiB/PD`). Covers DualPipe microbatches
/// up to `T = 1024` (`hc_down`: `1024 * 8192 * 2 = 16 MiB`) and `eh_proj` up to `T = 2048`.
pub const QWEN4_NPU_MULTI_ACT_BYTES: usize = 16 << 20;

/// Per-session output staging buffer size for multi-session (`ns > 1`) Qwen4-35B dense prefill
/// (`32 MiB/PD`, saving `32 MiB/PD`). Covers `attn_qkv_gate` (`O = 12288`) up to `T = 1024` (`24 MiB`).
pub const QWEN4_NPU_MULTI_OUT_BYTES: usize = 32 << 20;

/// Multi-session (`ns > 1`) MoE cold-weight staging (`16 MiB/PD`, `w_half = 8 MiB` = 4 cold
/// experts/wave + unlimited zero-copy hot experts/wave).
pub const QWEN4_NPU_MULTI_MOE_W_BYTES: usize = 16 << 20;

/// Multi-session (`ns > 1`) consolidated strict Po2 `16 MiB` buffer packing MoE `x + y + d` into
/// ONE FastRPC slot (saving 2 slots/PD + `16 MiB/PD`).
pub const QWEN4_NPU_MULTI_MOE_XYD_BYTES: usize = 16 << 20;

/// Sub-range size for `x` (`0..7.5 MiB`) and `y` (`7.5..15 MiB`) inside the fused `16 MiB` MoE
/// `x+y+d` slot (`60 × 128 KiB` tiles, `30` tiles/bank = `960` padded token rows/wave, 64 KiB aligned).
pub const QWEN4_NPU_MULTI_MOE_XY_BYTES: usize = 15 << 19;

/// Byte offset of `d` descriptors inside the fused `16 MiB` MoE `x+y+d` slot (`15 MiB`, 64 KiB aligned).
pub const QWEN4_NPU_MULTI_MOE_D_OFF: u32 = 15 << 20;

/// Descriptor region capacity (`64 KiB` = `4096` `MoeDesc` entries, `2048`/bank) inside `MoeStaging`.
pub const QWEN4_NPU_MOE_D_BYTES: usize = 64 << 10;

#[cfg(test)]
const QWEN4_NPU_HC_OUT_HALF_BYTES: usize = QWEN4_NPU_ACT_BYTES / 4;

/// Per-session activation staging size (`32 MiB` for `ns <= 2`, `16 MiB` for `ns > 2`).
#[inline]
pub const fn qwen4_npu_act_bytes(n_sessions: usize) -> usize {
    if n_sessions > 2 {
        QWEN4_NPU_MULTI_ACT_BYTES
    } else {
        QWEN4_NPU_ACT_BYTES
    }
}

/// Per-session output staging size (`64 MiB` for `ns <= 2`, `32 MiB` for `ns > 2`).
#[inline]
pub const fn qwen4_npu_out_bytes(n_sessions: usize) -> usize {
    if n_sessions > 2 {
        QWEN4_NPU_MULTI_OUT_BYTES
    } else {
        QWEN4_NPU_OUT_BYTES
    }
}

/// Slab-aware `(act_bytes, out_bytes)` staging pair for a `(n_sessions, max_blob_bytes)` attempt:
/// - `ns <= 2` with `max_blob_bytes >= 64 MiB` (`(1, 128M)`, `(2, 128M)`, `(2, 64M)`, `(1, 64M)`):
///   full `(32 MiB, 64 MiB)` staging so `T = 2048` never shatters into `2 × 1024` chunks and
///   `hc_out_buf` (`8 MiB/half`) stays zero-repack up to `T = 2048`.
/// - `ns > 2` (3/4-PD Purwa) or `max_blob_bytes < 64 MiB` (`32 MiB`-capped CMA):
///   compact `(16 MiB, 32 MiB)` staging so `out` never exceeds the `32 MiB` slab ceiling.
#[inline]
pub const fn qwen4_npu_staging_bytes(n_sessions: usize, max_blob_bytes: usize) -> (usize, usize) {
    if n_sessions <= 2 && max_blob_bytes >= (64 << 20) {
        (QWEN4_NPU_ACT_BYTES, QWEN4_NPU_OUT_BYTES)
    } else {
        (QWEN4_NPU_MULTI_ACT_BYTES, QWEN4_NPU_MULTI_OUT_BYTES)
    }
}

/// Per-half size of `OXN_HC_F_OUT_ACT` cache (`8 MiB` for `ns <= 2`, `4 MiB` for `ns > 2`).
#[inline]
pub const fn qwen4_npu_hc_out_half_bytes(n_sessions: usize) -> usize {
    qwen4_npu_act_bytes(n_sessions) / 4
}

/// Default CDSP `(n_sessions, max_blob_bytes)` auto-expansion plan:
/// tries single-session `(1, 128M)` first, then 2-session `(2, 128M)` and `(2, 64M)` right after
/// (only `17–19 / 32` slots/PD after dense+staging with `13–15` free slots/PD, single HMX lease
/// switch, and full `act=32M` / `out=64M` staging so `T = 2048` never shatters into `2 × 1024`),
/// before falling back to `(1, 64M)` / `(1, 32M)` / `(2, 32M)` / `(3, 32M)` / `(4, 32M)`.
/// Every attempt enforces `oxn::MAX_SLOTS` via [`BoundedBackend`].
#[inline]
pub fn default_device_session_slab_plan(explicit_sess: Option<usize>) -> Vec<(usize, usize)> {
    match explicit_sess {
        Some(1) => vec![(1, 128 << 20), (1, 64 << 20), (1, 32 << 20)],
        Some(2) => vec![(2, 128 << 20), (2, 64 << 20), (2, 32 << 20)],
        Some(n) => vec![(n, 32 << 20)],
        None => vec![
            (1, 128 << 20),
            (2, 128 << 20),
            (2, 64 << 20),
            (1, 64 << 20),
            (1, 32 << 20),
            (2, 32 << 20),
            (3, 32 << 20),
            (4, 32 << 20),
        ],
    }
}

/// Session counts from [`default_device_session_slab_plan`] (deduplicated in order).
#[inline]
pub fn default_device_session_plan(explicit_sess: Option<usize>) -> Vec<usize> {
    let mut out = Vec::new();
    for (ns, _) in default_device_session_slab_plan(explicit_sess) {
        if !out.contains(&ns) {
            out.push(ns);
        }
    }
    out
}

/// Observed multi-session `OXN_RES_HOLD` handoff telemetry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HmxLeaseStats {
    pub active_hold_session: Option<usize>,
    pub acquires: u64,
    pub releases: u64,
    pub active_lease_depth: usize,
}

/// RAII Session-Window HMX Lease guard for multi-PD (`ns > 1`) Qwen4 NPU prefill.
///
/// While active across a prefill pass (`L0..9 -> PD0`, `L10..19 -> PD1`, `L20..29 -> PD2`,
/// `L30..39 -> PD3`), each PD holds `OXN_RES_HOLD` across all consecutive layers in its window
/// and releases ONLY when switching to the next PD. Dropping the outermost guard (on normal
/// completion, early return, error, or panic) drains any in-flight async RPCs and releases the
/// held PD back to `OXN_RES_PEROP` so VTCM+HMX is never left held across decode/idle or errors.
#[must_use = "dropping PrefillHmxLeaseGuard immediately releases the HMX session lease"]
pub struct PrefillHmxLeaseGuard<'a> {
    npu: &'a Qwen4NpuPrefill,
}

impl Drop for PrefillHmxLeaseGuard<'_> {
    fn drop(&mut self) {
        if self.npu.pd_usage.lease_depth.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.npu.end_prefill_lease();
        }
    }
}

// Qwen4 splits long prompts into 2048-token graph passes. Skip short tails and edits.
pub const PREFILL_STREAM_MIN: usize = 1024;

struct PdUsage {
    #[cfg(test)]
    invocations: AtomicUsize,
    reserved: Vec<AtomicUsize>,
    slots: Vec<AtomicUsize>,
    out_bufs: Mutex<Vec<Option<oxn::Buf>>>,
    held_session: AtomicI32,
    resmode_acquires: AtomicU64,
    resmode_releases: AtomicU64,
    lease_depth: AtomicUsize,
    stream_active: AtomicBool,
    verify_hmx_mode: AtomicU8,
    grouped_admitted: AtomicBool,
    grouped_prefill: AtomicBool,
    grouped_waves: AtomicU64,
    stream_capable: AtomicBool,
}

impl PdUsage {
    fn new(n_sessions: usize) -> Self {
        let vmode = match verify_hmx_env_mode() {
            VerifyHmxMode::Off => 0,
            VerifyHmxMode::Auto => 1,
            VerifyHmxMode::On => 2,
            VerifyHmxMode::Grouped => 3,
        };
        Self {
            #[cfg(test)]
            invocations: AtomicUsize::new(0),
            reserved: (0..n_sessions).map(|_| AtomicUsize::new(0)).collect(),
            slots: (0..n_sessions).map(|_| AtomicUsize::new(0)).collect(),
            out_bufs: Mutex::new(vec![None; n_sessions]),
            held_session: AtomicI32::new(-1),
            resmode_acquires: AtomicU64::new(0),
            resmode_releases: AtomicU64::new(0),
            lease_depth: AtomicUsize::new(0),
            stream_active: AtomicBool::new(false),
            verify_hmx_mode: AtomicU8::new(vmode),
            grouped_admitted: AtomicBool::new(false),
            grouped_prefill: AtomicBool::new(false),
            grouped_waves: AtomicU64::new(0),
            stream_capable: AtomicBool::new(false),
        }
    }

    fn reserved_bytes(&self, session: usize) -> usize {
        self.reserved
            .get(session)
            .map(|a| a.load(Ordering::Acquire))
            .unwrap_or(0)
    }

    fn used_slots(&self, session: usize) -> usize {
        self.slots
            .get(session)
            .map(|a| a.load(Ordering::Acquire))
            .unwrap_or(0)
    }

    fn out_buf(&self, session: usize) -> Option<oxn::Buf> {
        self.out_bufs
            .lock()
            .ok()
            .and_then(|v| v.get(session).copied().flatten())
    }

    fn active_hold_session(&self) -> Option<usize> {
        let s = self.held_session.load(Ordering::Acquire);
        if s >= 0 {
            Some(s as usize)
        } else {
            None
        }
    }
}

struct BoundedBackend {
    inner: Box<dyn Backend>,
    usage: Arc<PdUsage>,
}

impl BoundedBackend {
    fn alloc_inner(&mut self, s: usize, bytes: usize, commands: bool) -> Result<oxn::Buf, String> {
        let used = self
            .usage
            .reserved
            .get(s)
            .ok_or("qwen4-npu: bad allocation session")?
            .load(Ordering::Acquire);
        let used_slots = self.usage.slots[s].load(Ordering::Acquire);
        if used_slots >= oxn::MAX_SLOTS {
            return Err(format!(
                "qwen4-npu: exceeded {}-slot per-PD FastRPC table",
                oxn::MAX_SLOTS
            ));
        }
        let next = used
            .checked_add(bytes)
            .ok_or("qwen4-npu: reserved capacity overflow")?;
        if next > MAX_PD_BYTES {
            return Err("qwen4-npu: exceeded 3.5 GiB per-PD reserved-capacity bound".into());
        }
        let b = if commands {
            self.inner.alloc_commands(s, bytes)?
        } else {
            self.inner.alloc(s, bytes)?
        };
        self.usage.reserved[s].store(next, Ordering::Release);
        self.usage.slots[s].store(used_slots + 1, Ordering::Release);
        if used_slots == 2 {
            if let Ok(mut outs) = self.usage.out_bufs.lock() {
                if let Some(entry) = outs.get_mut(s) {
                    *entry = Some(b);
                }
            }
        }
        Ok(b)
    }
}

impl Backend for BoundedBackend {
    fn name(&self) -> &'static str {
        self.inner.name()
    }
    fn sessions(&self) -> usize {
        self.inner.sessions()
    }
    fn vtcm_bytes(&self) -> u32 {
        self.inner.vtcm_bytes()
    }
    fn alloc(&mut self, s: usize, bytes: usize) -> Result<oxn::Buf, String> {
        self.alloc_inner(s, bytes, false)
    }
    fn alloc_commands(&mut self, s: usize, bytes: usize) -> Result<oxn::Buf, String> {
        self.alloc_inner(s, bytes, true)
    }
    fn gemm(&mut self, s: usize, a: &oxn::GemmArgs) -> Result<oxn::GemmStats, String> {
        #[cfg(test)]
        self.usage.invocations.fetch_add(1, Ordering::Relaxed);
        self.inner.gemm(s, a)
    }
    fn moe_ffn(&mut self, s: usize, a: &oxn::MoeFfnArgs) -> Result<oxn::GemmStats, String> {
        #[cfg(test)]
        self.usage.invocations.fetch_add(1, Ordering::Relaxed);
        self.inner.moe_ffn(s, a)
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
    fn supports_moe_w4a8_grouped(&mut self) -> bool {
        self.inner.supports_moe_w4a8_grouped()
    }
    fn supports_moe_ffn_w4a8(&mut self) -> bool {
        self.inner.supports_moe_ffn_w4a8()
    }
    fn supports_moe_ffn_gather_rows(&mut self) -> bool {
        self.inner.supports_moe_ffn_gather_rows()
    }
    fn hc_chain(&mut self, s: usize, a: &oxn::HcChainArgs) -> Result<oxn::GemmStats, String> {
        #[cfg(test)]
        self.usage.invocations.fetch_add(1, Ordering::Relaxed);
        self.inner.hc_chain(s, a)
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
    fn batch(&mut self, s: usize, a: &oxn::BatchArgs) -> Result<oxn::GemmStats, String> {
        #[cfg(test)]
        self.usage.invocations.fetch_add(1, Ordering::Relaxed);
        self.inner.batch(s, a)
    }
    fn supports_vtcm_ffn(&mut self) -> bool {
        self.inner.supports_vtcm_ffn()
    }

    fn supports_full_pass(&mut self) -> bool {
        self.inner.supports_full_pass()
    }
    fn supports_batch(&mut self) -> bool {
        self.inner.supports_batch()
    }
    fn gemm_w8a8(&mut self, s: usize, a: &oxn::GemmW8a8Args) -> Result<oxn::GemmStats, String> {
        #[cfg(test)]
        self.usage.invocations.fetch_add(1, Ordering::Relaxed);
        self.inner.gemm_w8a8(s, a)
    }
    fn supports_w8a8(&mut self) -> bool {
        self.inner.supports_w8a8()
    }
    fn supports_w8a8_swiglu(&mut self) -> bool {
        self.inner.supports_w8a8_swiglu()
    }
    fn supports_hc_out_act(&mut self) -> bool {
        self.inner.supports_hc_out_act()
    }
    fn attn(&mut self, s: usize, a: &oxn::AttnParams) -> Result<oxn::GemmStats, String> {
        self.inner.attn(s, a)
    }
    fn supports_attn(&mut self) -> bool {
        self.inner.supports_attn()
    }
    fn supports_attn_v2(&mut self) -> bool {
        self.inner.supports_attn_v2()
    }
    fn prefill_stream(&mut self, active: bool) {
        self.inner.prefill_stream(active);
    }
    fn set_resmode(&mut self, s: usize, hold: bool) -> Result<(), String> {
        self.inner.set_resmode(s, hold)?;
        if hold {
            self.usage.resmode_acquires.fetch_add(1, Ordering::Relaxed);
            self.usage.held_session.store(s as i32, Ordering::Release);
        } else {
            self.usage.resmode_releases.fetch_add(1, Ordering::Relaxed);
            let _ = self.usage.held_session.compare_exchange(
                s as i32,
                -1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            );
        }
        Ok(())
    }
    fn free_last(&mut self, b: oxn::Buf) -> Result<(), String> {
        self.inner.free_last(b)?;
        let s = b.session as usize;
        if let Some(res) = self.usage.reserved.get(s) {
            let prev = res.load(Ordering::Acquire);
            res.store(prev.saturating_sub(b.len), Ordering::Release);
        }
        if let Some(slots) = self.usage.slots.get(s) {
            let prev = slots.load(Ordering::Acquire);
            slots.store(prev.saturating_sub(1), Ordering::Release);
        }
        Ok(())
    }
    fn supports_stream(&mut self) -> bool {
        self.inner.supports_stream()
    }
    fn stream_ready(&self, session: usize) -> bool {
        self.inner.stream_ready(session)
    }
    fn stream_submit_gemm(&mut self, session: usize, g: &oxn::GemmArgs) -> Result<(), String> {
        self.inner.stream_submit_gemm(session, g)
    }
    fn stream_submit_gemm_w8a8(
        &mut self,
        session: usize,
        w: &oxn::GemmW8a8Args,
    ) -> Result<(), String> {
        self.inner.stream_submit_gemm_w8a8(session, w)
    }
    fn stream_submit_hc_chain(
        &mut self,
        session: usize,
        h: &oxn::HcChainArgs,
    ) -> Result<(), String> {
        self.inner.stream_submit_hc_chain(session, h)
    }
    fn stream_submit_batch(&mut self, session: usize, b: &oxn::BatchArgs) -> Result<(), String> {
        self.inner.stream_submit_batch(session, b)
    }
    fn stream_submit_vtcm_draft_step(
        &mut self,
        session: usize,
        target_h_slot: u32,
        target_h_off: u32,
        target_h_bytes: u32,
        steps: u32,
        seed_tok: u32,
    ) -> Result<(), String> {
        self.inner.stream_submit_vtcm_draft_step(
            session,
            target_h_slot,
            target_h_off,
            target_h_bytes,
            steps,
            seed_tok,
        )
    }
    fn stream_poll_stats(&mut self, session: usize) -> Result<Option<oxn::GemmStats>, String> {
        self.inner.stream_poll_stats(session)
    }
    fn stream_wait_stats(&mut self, session: usize) -> Result<oxn::GemmStats, String> {
        self.inner.stream_wait_stats(session)
    }
    fn stream_poll_vtcm_draft_step(
        &mut self,
        session: usize,
        steps: u32,
    ) -> Result<Option<oxn::VtcmDraftStepStats>, String> {
        self.inner.stream_poll_vtcm_draft_step(session, steps)
    }
    fn stream_wait_vtcm_draft_step(
        &mut self,
        session: usize,
        steps: u32,
    ) -> Result<oxn::VtcmDraftStepStats, String> {
        self.inner.stream_wait_vtcm_draft_step(session, steps)
    }
    fn session_failed(&self) -> bool {
        self.inner.session_failed()
    }
    fn supports_multi_ffn(&mut self) -> bool {
        self.inner.supports_multi_ffn()
    }
    fn supports_gemm_w4a8(&mut self) -> bool {
        self.inner.supports_gemm_w4a8()
    }
    fn gemm_w8a8_with_aux(
        &mut self,
        session: usize,
        a: &oxn::GemmW8a8Args,
        aux_off: u32,
    ) -> Result<oxn::GemmStats, String> {
        self.inner.gemm_w8a8_with_aux(session, a, aux_off)
    }
    fn supports_gemm_swiglu(&mut self) -> bool {
        self.inner.supports_gemm_swiglu()
    }
    fn dsa(&mut self, session: usize, d: &oxn::DsaParams) -> Result<oxn::GemmStats, String> {
        self.inner.dsa(session, d)
    }
    fn supports_dsa(&mut self) -> bool {
        self.inner.supports_dsa()
    }
    fn supports_dsa_stream(&mut self) -> bool {
        self.inner.supports_dsa_stream()
    }
    fn supports_nemo_mxfp4_moe(&mut self) -> bool {
        self.inner.supports_nemo_mxfp4_moe()
    }
    fn nemo_mxfp4_moe(
        &mut self,
        session: usize,
        args: &oxn::NemoMxfp4Args,
    ) -> Result<oxn::GemmStats, String> {
        self.inner.nemo_mxfp4_moe(session, args)
    }
    fn cert_int(&mut self, x: u32, y: u32, blocks: u32) -> Result<(), String> {
        self.inner.cert_int(x, y, blocks)
    }
    fn supports_vtcm_draft(&mut self) -> bool {
        self.inner.supports_vtcm_draft()
    }
    fn supports_nemo_gdp(&mut self) -> bool {
        self.inner.supports_nemo_gdp()
    }
    fn nemo_gdp(
        &mut self,
        session: usize,
        p: &oxn::NemoGdpParams,
    ) -> Result<oxn::NemoGdpStats, String> {
        self.inner.nemo_gdp(session, p)
    }
    fn vtcm_draft_load(
        &mut self,
        session: usize,
        slot: u32,
        off: u32,
        bytes: u32,
        expected_crc: Option<u32>,
    ) -> Result<oxn::VtcmDraftLoadStats, String> {
        self.inner
            .vtcm_draft_load(session, slot, off, bytes, expected_crc)
    }
    fn vtcm_draft_reset_kv(&mut self, session: usize) -> Result<oxn::VtcmDraftKvStats, String> {
        self.inner.vtcm_draft_reset_kv(session)
    }
    fn vtcm_draft_rewind_kv(
        &mut self,
        session: usize,
        new_pos: u32,
    ) -> Result<oxn::VtcmDraftKvStats, String> {
        self.inner.vtcm_draft_rewind_kv(session, new_pos)
    }
    fn vtcm_draft_crc(&mut self, session: usize) -> Result<oxn::VtcmDraftCrcStats, String> {
        self.inner.vtcm_draft_crc(session)
    }
    fn vtcm_draft_step(
        &mut self,
        session: usize,
        target_h_slot: u32,
        target_h_off: u32,
        target_h_bytes: u32,
        steps: u32,
        seed_tok: u32,
    ) -> Result<oxn::VtcmDraftStepStats, String> {
        self.inner.vtcm_draft_step(
            session,
            target_h_slot,
            target_h_off,
            target_h_bytes,
            steps,
            seed_tok,
        )
    }
    fn supports_w8a8_xu8(&mut self) -> bool {
        self.inner.supports_w8a8_xu8()
    }
    fn supports_w8a8_relu2(&mut self) -> bool {
        self.inner.supports_w8a8_relu2()
    }
    fn supports_moe_ycol(&mut self) -> bool {
        self.inner.supports_moe_ycol()
    }
    fn nano_power(&mut self, active: bool) {
        self.inner.nano_power(active)
    }
    fn supports_vae_band(&self) -> bool {
        self.inner.supports_vae_band()
    }
    fn vae_band(&mut self, session: usize, args: [u32; 5]) -> Result<u32, String> {
        self.inner.vae_band(session, args)
    }
    fn vae_roof(&mut self, session: usize) -> Result<[u32; 4], String> {
        self.inner.vae_roof(session)
    }
    fn set_hmxclk(&mut self, session: usize, enable: bool) -> Result<u32, String> {
        self.inner.set_hmxclk(session, enable)
    }
}

#[test]
fn bounded_backend_forwards_stream_and_capabilities() {
    struct Probe;
    impl Backend for Probe {
        fn name(&self) -> &'static str {
            "probe"
        }
        fn sessions(&self) -> usize {
            2
        }
        fn vtcm_bytes(&self) -> u32 {
            0
        }
        fn alloc(&mut self, _: usize, _: usize) -> Result<oxn::Buf, String> {
            unreachable!()
        }
        fn gemm(&mut self, _: usize, _: &oxn::GemmArgs) -> Result<oxn::GemmStats, String> {
            unreachable!()
        }
        fn supports_stream(&mut self) -> bool {
            true
        }
        fn stream_ready(&self, session: usize) -> bool {
            session == 1
        }
        fn stream_poll_stats(&mut self, session: usize) -> Result<Option<oxn::GemmStats>, String> {
            Err(format!("poll {session}"))
        }
        fn stream_wait_vtcm_draft_step(
            &mut self,
            session: usize,
            steps: u32,
        ) -> Result<oxn::VtcmDraftStepStats, String> {
            Err(format!("draft {session} {steps}"))
        }
        fn session_failed(&self) -> bool {
            true
        }
        fn supports_moe_ycol(&mut self) -> bool {
            true
        }
        fn supports_multi_ffn(&mut self) -> bool {
            true
        }
        fn supports_gemm_swiglu(&mut self) -> bool {
            true
        }
        fn supports_gemm_w4a8(&mut self) -> bool {
            true
        }
        fn supports_vtcm_draft(&mut self) -> bool {
            true
        }
    }

    let mut backend = BoundedBackend {
        inner: Box::new(Probe),
        usage: Arc::new(PdUsage::new(2)),
    };
    assert!(backend.supports_stream());
    assert!(!backend.stream_ready(0));
    assert!(backend.stream_ready(1));
    assert_eq!(
        backend.stream_poll_stats(1).err().as_deref(),
        Some("poll 1")
    );
    assert_eq!(
        backend.stream_wait_vtcm_draft_step(1, 3).err().as_deref(),
        Some("draft 1 3")
    );
    assert!(backend.session_failed());
    assert!(backend.supports_moe_ycol());
    assert!(backend.supports_multi_ffn());
    assert!(backend.supports_gemm_swiglu());
    assert!(backend.supports_gemm_w4a8());
    assert!(backend.supports_vtcm_draft());
}

/// Pure slab bin-packer for the zero-copy hot-expert `rpcmem` tier.
/// Returns `(hot_slots_per_layer, slabs)` where each slab entry is
/// `(start_layer, end_layer, exact_slab_bytes)` with `exact_slab_bytes <= max_slab_bytes`,
/// total bytes `<= avail_bytes`, and `slabs.len() <= avail_slots`.
pub fn plan_hot_slabs(
    layer_slot_bytes: &[usize],
    max_slots_per_layer: usize,
    avail_bytes: usize,
    avail_slots: usize,
    max_slab_bytes: usize,
) -> (usize, Vec<(usize, usize, usize)>) {
    if layer_slot_bytes.is_empty()
        || max_slots_per_layer == 0
        || avail_slots == 0
        || max_slab_bytes == 0
    {
        return (0, Vec::new());
    }
    let sum_slot: usize = layer_slot_bytes.iter().copied().sum();
    if sum_slot == 0 || avail_bytes < sum_slot {
        return (0, Vec::new());
    }
    let upper = (avail_bytes / sum_slot).min(max_slots_per_layer);
    for cand in (1..=upper).rev() {
        let mut slabs = Vec::new();
        let mut l = 0usize;
        let mut ok = true;
        while l < layer_slot_bytes.len() {
            let first_bytes = match layer_slot_bytes[l].checked_mul(cand) {
                Some(b) if b > 0 && b <= max_slab_bytes && b % 4096 == 0 => b,
                _ => {
                    ok = false;
                    break;
                }
            };
            let start = l;
            let mut acc = first_bytes;
            l += 1;
            while l < layer_slot_bytes.len() {
                let next_b = match layer_slot_bytes[l].checked_mul(cand) {
                    Some(b) if b > 0 && b % 4096 == 0 => b,
                    _ => {
                        ok = false;
                        break;
                    }
                };
                if acc + next_b > max_slab_bytes {
                    break;
                }
                acc += next_b;
                l += 1;
            }
            if !ok {
                break;
            }
            slabs.push((start, l, acc));
            if slabs.len() > avail_slots {
                ok = false;
                break;
            }
        }
        if ok && slabs.len() <= avail_slots {
            return (cand, slabs);
        }
    }
    (0, Vec::new())
}

/// Best-Fit-Decreasing packer into an already-allocated set of concrete `rpcmem` slab buffers.
///
/// Given per-layer `slot_bytes` and concrete slab capacities `buf_lens`, finds the maximum uniform
/// `hot_n` in `1..=max_slots_per_layer` such that every layer fits contiguously
/// (`hot_n * slot_bytes`) inside one of the buffers.
///
/// Returns `(hot_n, assignments)` where each assignment is `(layer_idx, buf_idx, byte_offset)`.
pub fn pack_hot_slabs_into_bufs(
    layer_slot_bytes: &[usize],
    max_slots_per_layer: usize,
    buf_lens: &[usize],
) -> (usize, Vec<(usize, usize, usize)>) {
    if layer_slot_bytes.is_empty() || max_slots_per_layer == 0 || buf_lens.is_empty() {
        return (0, Vec::new());
    }
    let sum_slot: usize = layer_slot_bytes.iter().copied().sum();
    let total_cap: usize = buf_lens.iter().copied().sum();
    if sum_slot == 0 || total_cap < sum_slot {
        return (0, Vec::new());
    }
    let upper = (total_cap / sum_slot).min(max_slots_per_layer);
    let mut order: Vec<usize> = (0..layer_slot_bytes.len()).collect();
    order.sort_by(|&a, &b| {
        layer_slot_bytes[b]
            .cmp(&layer_slot_bytes[a])
            .then(a.cmp(&b))
    });

    for cand in (1..=upper).rev() {
        let mut used = vec![0usize; buf_lens.len()];
        let mut assigns: Vec<(usize, usize, usize)> = Vec::with_capacity(layer_slot_bytes.len());
        let mut ok = true;
        for &idx in &order {
            let need = match layer_slot_bytes[idx].checked_mul(cand) {
                Some(b) if b > 0 && b % 4096 == 0 => b,
                _ => {
                    ok = false;
                    break;
                }
            };
            let mut best_bin: Option<(usize, usize)> = None;
            for (bi, &cap) in buf_lens.iter().enumerate() {
                if used[bi] + need <= cap {
                    let slack = cap - (used[bi] + need);
                    if best_bin.is_none_or(|(_, bs)| slack < bs) {
                        best_bin = Some((bi, slack));
                    }
                }
            }
            if let Some((bi, _)) = best_bin {
                let off = used[bi];
                used[bi] += need;
                assigns.push((idx, bi, off));
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            return (cand, assigns);
        }
    }
    (0, Vec::new())
}

/// Multi-slab per-slot packer into an already-allocated set of concrete `rpcmem` slab buffers.
///
/// Unlike [`pack_hot_slabs_into_bufs`], a layer's `hot_n` slots may span across two (or more)
/// slabs as contiguous 4096B-aligned chunks because `OXN_OP_MOE_FFN` (`MOE_F_PER_EXPERT_WSLOT`)
/// carries an independent `(w_slot, w_off)` per expert descriptor. Eliminates Po2 slab-boundary
/// fragmentation (e.g. `10` layers × `1.64 MiB` in `8 × 32 + 1 × 16 = 272 MiB` yields `16`
/// slots/layer instead of `9`!).
///
/// Returns `(hot_n, per_layer_chunks)` where `per_layer_chunks[rel_l]` is a list of
/// `(buf_idx, byte_offset, slot_count)` runs summing to `hot_n`.
#[expect(clippy::type_complexity)]
pub fn pack_hot_slots_across_bufs(
    layer_slot_bytes: &[usize],
    max_slots_per_layer: usize,
    buf_lens: &[usize],
) -> (usize, Vec<Vec<(usize, usize, usize)>>) {
    if layer_slot_bytes.is_empty() || max_slots_per_layer == 0 || buf_lens.is_empty() {
        return (0, Vec::new());
    }
    if layer_slot_bytes.iter().any(|&b| b == 0 || b % 4096 != 0) {
        return (0, Vec::new());
    }
    let sum_slot: usize = layer_slot_bytes.iter().copied().sum();
    let total_cap: usize = buf_lens.iter().copied().sum();
    if sum_slot == 0 || total_cap < sum_slot {
        return (0, Vec::new());
    }
    let upper = (total_cap / sum_slot).min(max_slots_per_layer);
    let mut order: Vec<usize> = (0..layer_slot_bytes.len()).collect();
    order.sort_by(|&a, &b| {
        layer_slot_bytes[b]
            .cmp(&layer_slot_bytes[a])
            .then(a.cmp(&b))
    });

    for cand in (1..=upper).rev() {
        let mut used = vec![0usize; buf_lens.len()];
        let mut per_layer: Vec<Vec<(usize, usize, usize)>> =
            vec![Vec::new(); layer_slot_bytes.len()];
        let mut ok = true;
        for &idx in &order {
            let slot_b = layer_slot_bytes[idx];
            let mut rem = cand;
            for (bi, &cap) in buf_lens.iter().enumerate() {
                if rem == 0 {
                    break;
                }
                let free = cap.saturating_sub(used[bi]);
                let fit = free / slot_b;
                if fit == 0 {
                    continue;
                }
                let take = fit.min(rem);
                let off = used[bi];
                used[bi] += take * slot_b;
                per_layer[idx].push((bi, off, take));
                rem -= take;
            }
            if rem > 0 {
                ok = false;
                break;
            }
        }
        if ok {
            return (cand, per_layer);
        }
    }
    (0, Vec::new())
}

#[derive(Clone, Copy)]
enum RowSource {
    Quant(QType),
    Bf16,
    F16,
    F32,
}

#[inline]
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;
    let out = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = 127 - 14;
            let mut f = frac;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03ff;
            sign | (e << 23) | (f << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(out)
}

struct GgufWeightRows<'a> {
    data: &'a [u8],
    src: RowSource,
    o: usize,
    k: usize,
    row_bytes: usize,
}

impl<'a> GgufWeightRows<'a> {
    fn new(tensor: &TensorInfo, data: &'a [u8]) -> Result<Self, String> {
        let src = match tensor.ty {
            GgmlType::Q8_0 => RowSource::Quant(QType::Q8_0),
            GgmlType::Q4_K => RowSource::Quant(QType::Q4K),
            GgmlType::Q5_K => RowSource::Quant(QType::Q5K),
            GgmlType::Q6_K => RowSource::Quant(QType::Q6K),
            GgmlType::BF16 => RowSource::Bf16,
            GgmlType::F16 => RowSource::F16,
            GgmlType::F32 => RowSource::F32,
            _ => {
                return Err(format!(
                    "qwen4-npu: unsupported source quant {:?} for {}",
                    tensor.ty, tensor.name
                ))
            }
        };
        if tensor.shape.len() != 2 {
            return Err("qwen4-npu: source tensor must be 2-D".into());
        }
        let k = usize::try_from(tensor.shape[0]).map_err(|_| "qwen4-npu: K overflow")?;
        let o = usize::try_from(tensor.shape[1]).map_err(|_| "qwen4-npu: O overflow")?;
        if k == 0 || o == 0 {
            return Err("qwen4-npu: invalid weight row shape".into());
        }
        let row_bytes = match src {
            RowSource::Quant(ty) => {
                if k % ty.qk() != 0 {
                    return Err("qwen4-npu: invalid quantized row shape".into());
                }
                (k / ty.qk())
                    .checked_mul(ty.block_bytes())
                    .ok_or("qwen4-npu: row size overflow")?
            }
            RowSource::Bf16 | RowSource::F16 => {
                k.checked_mul(2).ok_or("qwen4-npu: row size overflow")?
            }
            RowSource::F32 => k.checked_mul(4).ok_or("qwen4-npu: row size overflow")?,
        };
        let bytes = row_bytes
            .checked_mul(o)
            .ok_or("qwen4-npu: tensor size overflow")?;
        if bytes != data.len() {
            return Err("qwen4-npu: source byte length mismatch".into());
        }
        Ok(Self {
            data,
            src,
            o,
            k,
            row_bytes,
        })
    }
}

impl WeightRows for GgufWeightRows<'_> {
    fn shape(&self) -> (usize, usize) {
        (self.o, self.k)
    }
    #[expect(clippy::chunks_exact_to_as_chunks)]
    fn read_row(&self, row: usize, dst: &mut [f32]) -> Result<(), String> {
        if row >= self.o || dst.len() != self.k {
            return Err("qwen4-npu: row index or output size mismatch".into());
        }
        let start = row * self.row_bytes;
        let row_slice = &self.data[start..start + self.row_bytes];
        match self.src {
            RowSource::Quant(ty) => kernels_sys::dequantize_row(ty, row_slice, dst),
            RowSource::Bf16 => {
                for (d, ch) in dst.iter_mut().zip(row_slice.chunks_exact(2)) {
                    let bits = u16::from_le_bytes([ch[0], ch[1]]);
                    *d = f32::from_bits((bits as u32) << 16);
                }
            }
            RowSource::F16 => {
                for (d, ch) in dst.iter_mut().zip(row_slice.chunks_exact(2)) {
                    let bits = u16::from_le_bytes([ch[0], ch[1]]);
                    *d = f16_bits_to_f32(bits);
                }
            }
            RowSource::F32 => {
                for (d, ch) in dst.iter_mut().zip(row_slice.chunks_exact(4)) {
                    *d = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                }
            }
        }
        Ok(())
    }
}

struct ConcatWeightRows<'a> {
    a: GgufWeightRows<'a>,
    b: GgufWeightRows<'a>,
}

impl WeightRows for ConcatWeightRows<'_> {
    fn shape(&self) -> (usize, usize) {
        (self.a.o + self.b.o, self.a.k)
    }
    fn read_row(&self, row: usize, dst: &mut [f32]) -> Result<(), String> {
        if row < self.a.o {
            self.a.read_row(row, dst)
        } else {
            self.b.read_row(row - self.a.o, dst)
        }
    }
}

struct Concat4WeightRows<'a> {
    a: GgufWeightRows<'a>,
    b: GgufWeightRows<'a>,
    c: GgufWeightRows<'a>,
    d: GgufWeightRows<'a>,
}

impl WeightRows for Concat4WeightRows<'_> {
    fn shape(&self) -> (usize, usize) {
        (self.a.o + self.b.o + self.c.o + self.d.o, self.a.k)
    }
    fn read_row(&self, row: usize, dst: &mut [f32]) -> Result<(), String> {
        let ab = self.a.o + self.b.o;
        let abc = ab + self.c.o;
        if row < self.a.o {
            self.a.read_row(row, dst)
        } else if row < ab {
            self.b.read_row(row - self.a.o, dst)
        } else if row < abc {
            self.c.read_row(row - ab, dst)
        } else {
            self.d.read_row(row - abc, dst)
        }
    }
}

/// Interleaved 32-row tile-pair weight source `[g_j, u_j]` required by Wave 11B `OXN_W8A8_F_SWIGLU`
/// (`NpuCtx::run_swiglu_and_down`) for Qwen4 shared-expert `ffn_gate_shexp + ffn_up_shexp`.
struct InterleavedSwigluWeightRows<'a> {
    gate: GgufWeightRows<'a>,
    up: GgufWeightRows<'a>,
}

impl WeightRows for InterleavedSwigluWeightRows<'_> {
    fn shape(&self) -> (usize, usize) {
        (self.gate.o + self.up.o, self.gate.k)
    }
    fn read_row(&self, row: usize, dst: &mut [f32]) -> Result<(), String> {
        let tile = row / 32;
        let col = row % 32;
        let pair_idx = tile / 2;
        if (tile & 1) == 0 {
            self.gate.read_row(pair_idx * 32 + col, dst)
        } else {
            self.up.read_row(pair_idx * 32 + col, dst)
        }
    }
}

/// Whether a 2-D dense trunk tensor should be offloaded to the NPU during prefill.
/// Selects large dense projections (`attn_qkv`, `attn_gate`, `ssm_out`, `attn_q`, `attn_output`),
/// shared-expert projections (`ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_shexp`), and HyperConnection
/// projections (`hc_attn_down/up`, `hc_ffn_down/up`) — all Q8_0 multiples of 32 (~1.88 GiB W8 total,
/// fitting inside the 2.56 GiB single-PD budget).
#[expect(clippy::manual_is_multiple_of)]
pub fn is_candidate_tensor(t: &TensorInfo) -> bool {
    if t.shape.len() != 2 || !t.name.starts_with("blk.") {
        return false;
    }
    if t.name.contains("_exps.") || t.name.contains("_inject.") {
        return false;
    }
    if !matches!(
        t.ty,
        GgmlType::Q8_0
            | GgmlType::Q4_K
            | GgmlType::Q5_K
            | GgmlType::Q6_K
            | GgmlType::BF16
            | GgmlType::F16
            | GgmlType::F32
    ) {
        return false;
    }
    let k = t.shape[0] as usize;
    let o = t.shape[1] as usize;
    if k % 32 != 0 || o % 32 != 0 {
        return false;
    }
    if t.name.ends_with(".ffn_gate_shexp.weight") || t.name.ends_with(".ffn_up_shexp.weight") {
        return k >= 2048 && o >= 512;
    }
    if t.name.ends_with(".ffn_down_shexp.weight") {
        return k >= 512 && o >= 2048;
    }
    if t.name.ends_with(".hc_attn_down.weight")
        || t.name.ends_with(".hc_attn_up.weight")
        || t.name.ends_with(".hc_ffn_down.weight")
        || t.name.ends_with(".hc_ffn_up.weight")
    {
        return k.saturating_mul(o) >= 256 * 2048;
    }
    if t.name.ends_with(".attn_k.weight")
        || t.name.ends_with(".attn_v.weight")
        || t.name.ends_with(".indexer.q_proj.weight")
        || t.name.ends_with(".indexer.k_proj.weight")
    {
        return k >= 2048 && o >= 128;
    }
    k >= 2048 && o >= 2048 && k.saturating_mul(o) >= 2048 * 4096
}

/// Whether a 2-D `blk.40` MTP head projection should be offloaded to the NPU during large
/// catch-up (`want == 0`, `n >= npu_min_tokens`) passes.
/// Selects only the 5 dense projections executed in `blk.40` catch-up (`eh_proj`, `hc_attn_down`,
/// `hc_attn_up`, `attn_k`, `attn_v` — ~14.9 MiB W8 total), leaving draft-only `n=1` projections
/// on CPU to avoid wasting DMA-heap or startup packing time.
#[expect(clippy::manual_is_multiple_of)]
pub fn is_mtp_catchup_candidate(t: &TensorInfo) -> bool {
    if t.shape.len() != 2 || !t.name.starts_with("blk.40.") {
        return false;
    }
    if !matches!(
        t.ty,
        GgmlType::Q8_0 | GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K
    ) {
        return false;
    }
    let k = t.shape[0] as usize;
    let o = t.shape[1] as usize;
    if k % 32 != 0 || o % 32 != 0 {
        return false;
    }
    matches!(
        t.name.as_str(),
        "blk.40.nextn.eh_proj.weight"
            | "blk.40.hc_attn_down.weight"
            | "blk.40.hc_attn_up.weight"
            | "blk.40.attn_k.weight"
            | "blk.40.attn_v.weight"
    )
}

fn candidate_priority(t: &TensorInfo) -> u8 {
    let k = t.shape[0] as usize;
    let o = t.shape[1] as usize;
    if k >= 2048 && o >= 2048 {
        0 // largest trunk projections + blk.40.nextn.eh_proj first
    } else if t.name.ends_with(".ffn_gate_shexp.weight") || t.name.ends_with(".ffn_up_shexp.weight")
    {
        1 // fused shared-expert gate+up (overlapped with CPU MoE)
    } else if t.name.ends_with(".hc_attn_down.weight")
        || t.name.ends_with(".hc_attn_up.weight")
        || t.name.ends_with(".hc_ffn_down.weight")
        || t.name.ends_with(".hc_ffn_up.weight")
        || t.name.ends_with(".attn_k.weight")
        || t.name.ends_with(".attn_v.weight")
        || t.name.ends_with(".indexer.q_proj.weight")
        || t.name.ends_with(".indexer.k_proj.weight")
    {
        2 // HyperConnection down/up + QSA fused attn_kv_index_qk + blk.40 catch-up K/V
    } else {
        3 // ffn_down_shexp (42.9 GFLOPs / 512 tok)
    }
}

#[derive(Default)]
#[repr(align(128))]
struct CacheLine<T>(T);

#[derive(Default)]
struct SpinBarrier {
    count: CacheLine<AtomicU64>,
    gen: CacheLine<AtomicU32>,
    waiters: CacheLine<AtomicU32>,
}

impl SpinBarrier {
    #[inline]
    fn finish_arrive(&self, generation: u32) {
        self.count.0.store(0, Ordering::Relaxed);
        // The last arrival is the only publisher. Keep SeqCst for the
        // waiter registration handshake before deciding whether to wake.
        self.gen
            .0
            .store(generation.wrapping_add(1), Ordering::SeqCst);
        #[cfg(target_os = "linux")]
        if self.waiters.0.load(Ordering::SeqCst) > 0 {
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
    fn wait(&self, nth: usize) {
        self.wait_yield(nth);
    }

    #[inline]
    fn wait_yield(&self, nth: usize) {
        if nth <= 1 {
            return;
        }
        let g = self.gen.0.load(Ordering::Acquire);
        if self.count.0.fetch_add(1, Ordering::AcqRel) as usize + 1 == nth {
            self.finish_arrive(g);
        } else {
            let mut spins = 0u32;
            while self.gen.0.load(Ordering::Acquire) == g {
                if spins < 2048 {
                    spins += 1;
                    std::hint::spin_loop();
                } else {
                    #[cfg(target_os = "linux")]
                    {
                        self.waiters.0.fetch_add(1, Ordering::SeqCst);
                        if self.gen.0.load(Ordering::SeqCst) == g {
                            // SAFETY: `self.gen.0` is a valid, aligned `u32`; wakes immediately on `FUTEX_WAKE_PRIVATE`.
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
                        self.waiters.0.fetch_sub(1, Ordering::Relaxed);
                    }
                    #[cfg(not(target_os = "linux"))]
                    {
                        if spins < 4096 {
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
}

#[derive(Default)]
struct MtSlot {
    ok: bool,
    act: Option<NpuAct>,
    out: Option<NpuOut>,
    err: Option<String>,
}

#[derive(Clone, Copy, Debug)]
pub struct MoeStaging {
    pub x: oxn::Buf,
    pub w: oxn::Buf,
    pub y: oxn::Buf,
    pub d: oxn::Buf,
    /// Base byte offset of `x` within `x.slot` (`0` for separate buffers or fused `x+y+d`).
    pub x_off: u32,
    /// Base byte offset of `y` within `y.slot` (`0` for separate buffers; `7.5 MiB` when fused).
    pub y_off: u32,
    /// Base byte offset of `d` within `d.slot` (`0` for separate buffers; `15 MiB` when fused).
    pub d_off: u32,
    /// Total backing `rpcmem` bytes across all unique FastRPC buffers owned by this staging set.
    backing_bytes: usize,
}

impl MoeStaging {
    /// Construct staging backed by four separate FastRPC buffers (`ns == 1` single-session).
    #[inline]
    pub const fn separate(x: oxn::Buf, w: oxn::Buf, y: oxn::Buf, d: oxn::Buf) -> Self {
        Self {
            backing_bytes: x.len + w.len + y.len + d.len,
            x,
            w,
            y,
            d,
            x_off: 0,
            y_off: 0,
            d_off: 0,
        }
    }

    /// Construct multi-session staging consolidating `x` (`0..7.5 MiB`), `y` (`7.5..15 MiB`), and
    /// `d` (`15 MiB..15 MiB + 64 KiB`) inside ONE strict power-of-2 `16 MiB` FastRPC buffer `xyd`,
    /// saving 2 FastRPC slots/PD + `16 MiB/PD`.
    pub fn fused_xyd(w: oxn::Buf, xyd: oxn::Buf) -> Result<Self, String> {
        let xy_len = QWEN4_NPU_MULTI_MOE_XY_BYTES;
        let d_off = QWEN4_NPU_MULTI_MOE_D_OFF as usize;
        let d_len = QWEN4_NPU_MOE_D_BYTES;
        if xyd.len < d_off + d_len
            || xy_len * 2 > d_off
            || (xy_len & 65535) != 0
            || (d_off & 4095) != 0
        {
            return Err(format!(
                "qwen4-npu: invalid fused MoE xyd buffer len={} (need >= {})",
                xyd.len,
                d_off + d_len
            ));
        }
        // SAFETY: `0..xy_len`, `xy_len..2*xy_len`, and `d_off..d_off+d_len` are disjoint,
        // 64 KiB / 4 KiB aligned sub-ranges strictly within `xyd.len`.
        let x = oxn::Buf {
            session: xyd.session,
            slot: xyd.slot,
            ptr: xyd.ptr,
            len: xy_len,
        };
        let y = oxn::Buf {
            session: xyd.session,
            slot: xyd.slot,
            ptr: unsafe { xyd.ptr.add(xy_len) },
            len: xy_len,
        };
        let d = oxn::Buf {
            session: xyd.session,
            slot: xyd.slot,
            ptr: unsafe { xyd.ptr.add(d_off) },
            len: d_len,
        };
        Ok(Self {
            x,
            w,
            y,
            d,
            x_off: 0,
            y_off: xy_len as u32,
            d_off: d_off as u32,
            backing_bytes: w.len + xyd.len,
        })
    }

    /// Total unique `rpcmem` backing bytes owned by this staging set.
    #[inline]
    pub const fn backing_bytes(&self) -> usize {
        self.backing_bytes
    }

    /// True when `x`, `y`, and `d` are packed into a single shared FastRPC buffer slot.
    #[inline]
    pub const fn is_fused_xyd(&self) -> bool {
        self.x.slot == self.y.slot && self.y.slot == self.d.slot
    }
}

/// One contiguous run of zero-copy hot-expert slots inside a single FastRPC `rpcmem` slab.
#[derive(Clone, Copy, Debug)]
pub struct MoeHotChunk {
    pub slab_slot: u32,
    pub slab_off: u32,
    pub ptr: *mut u8,
    pub count: usize,
}
unsafe impl Send for MoeHotChunk {}
unsafe impl Sync for MoeHotChunk {}

/// FastRPC-mapped `rpcmem` backing for one layer's zero-copy hot-expert tier.
/// May span 1 or more `MoeHotChunk` runs inside this layer's CDSP session so 32/16 MiB Po2 slabs
/// pack at 95–99% utilization without slab-boundary fragmentation.
#[derive(Clone, Debug, Default)]
pub struct MoeHotSlice {
    /// FastRPC buffer slot of the first chunk in this layer's session.
    pub slab_slot: u32,
    /// Byte offset of this layer's first hot slot within `slab_slot` (4096B aligned).
    pub slab_off: u32,
    /// Host-accessible CPU pointer to slot 0 of this layer's hot tier.
    pub ptr: *mut u8,
    /// Total number of hot expert slots allocated for this layer.
    pub slots: usize,
    /// Byte stride per expert slot (multiple of 4096).
    pub slot_bytes: usize,
    /// Contiguous runs backing slots `0..slots` across one or more slabs of this layer's session.
    pub chunks: Vec<MoeHotChunk>,
}
unsafe impl Send for MoeHotSlice {}
unsafe impl Sync for MoeHotSlice {}

impl MoeHotSlice {
    /// Resolve hot slot `idx` (`0..self.slots`) to `(slab_slot, slab_off, host_ptr)`.
    #[inline]
    pub fn slot_loc(&self, idx: usize) -> Option<(u32, u32, *mut u8)> {
        if idx >= self.slots {
            return None;
        }
        if self.chunks.is_empty() {
            let off = idx * self.slot_bytes;
            // SAFETY: caller-constructed legacy single-chunk slice covers `self.slots * self.slot_bytes`.
            let ptr = unsafe { self.ptr.add(off) };
            return Some((self.slab_slot, self.slab_off + off as u32, ptr));
        }
        let mut rem = idx;
        for ch in &self.chunks {
            if rem < ch.count {
                let off = rem * self.slot_bytes;
                // SAFETY: `rem < ch.count` lies within this chunk's `rpcmem` slab range.
                let ptr = unsafe { ch.ptr.add(off) };
                return Some((ch.slab_slot, ch.slab_off + off as u32, ptr));
            }
            rem -= ch.count;
        }
        None
    }
}

enum AsyncDenseJob {
    Dense(NpuLinear, NpuAct),
    Qsa(NpuLinear, NpuLinear, NpuAct),
    HcChain {
        down: NpuLinear,
        up: NpuLinear,
        act: NpuAct,
        t: usize,
        scale: f32,
        pre_gated: bool,
        out_act_dst: Option<NpuAct>,
        cross_mid_act: Option<NpuAct>,
    },
    ShexpChain {
        gate_up: NpuLinear,
        down: NpuLinear,
        act: NpuAct,
        t: usize,
        /// Intermediate `[T, down.k]` view inside `sess.out` for same-session Wave 11B
        /// `W8A8_F_SWIGLU -> down` (`run_swiglu_and_down`).
        swiglu_mid_act: Option<NpuAct>,
        /// Ping-pong activation buffer on `down.session` for cross-session 4-PD fallback.
        cross_mid_act: Option<NpuAct>,
        /// True when `gate_up` was packed as interleaved `[g_j, u_j]` tiles for `W8A8_F_SWIGLU`.
        w8a8_swiglu: bool,
    },
}

#[derive(Default)]
struct AsyncSlot {
    full_pass: bool,
    ready_only: bool,
    // True only when the queued tail is the first bank of a planned pair.
    open_pair: bool,
    // The QSA graph immediately follows KV/index wait with a Q launch.
    // Valid only for the same HC mix and until any subsequent output writer.
    pending_q: Option<(String, NpuOut)>,
    job: Option<AsyncDenseJob>,
    direct_stream: Option<(usize, NpuOut)>,
    in_flight: bool,
    result: Option<Result<NpuOut, String>>,
    moe_queue: VecDeque<MoeDispatch>,
    moe_in_flight: usize,
    moe_results: VecDeque<MoeCompletion>,
    shutdown: bool,
}

impl AsyncSlot {
    fn enqueue_moe(&mut self, job: MoeDispatch, bank: Option<usize>) {
        // Hold the same mutex as pop_front. If the worker has claimed A,
        // submit B separately. Never delay A or modify an in-flight job.
        let open = std::mem::take(&mut self.open_pair);
        if open && bank == Some(1) {
            if let Some(a) = self
                .moe_queue
                .back_mut()
                .filter(|a| a.session == job.session)
            {
                a.next_bank = Some(job.first);
                return;
            }
        }
        self.open_pair = bank == Some(0);
        self.moe_in_flight += 1;
        self.moe_queue.push_back(job);
    }
}

#[derive(Default)]
struct DirectActSlot {
    valid: AtomicBool,
    xn_key: AtomicUsize,
    session: AtomicUsize,
    buf_id: AtomicUsize,
    t: AtomicUsize,
    k: AtomicUsize,
    ptr: AtomicUsize,
    overflow: AtomicU8,
}

impl DirectActSlot {
    #[inline]
    fn matches(&self, xn_key: usize, t: usize, k: usize) -> bool {
        self.valid.load(Ordering::Acquire)
            && self.xn_key.load(Ordering::Relaxed) == xn_key
            && self.t.load(Ordering::Relaxed) == t
            && self.k.load(Ordering::Relaxed) == k
    }

    #[inline]
    fn invalidate(&self) {
        self.valid.store(false, Ordering::Release);
    }

    #[inline]
    fn invalidate_if_buf(&self, session: usize, buf_id: usize) {
        if self.valid.load(Ordering::Acquire)
            && self.session.load(Ordering::Relaxed) == session
            && self.buf_id.load(Ordering::Relaxed) == buf_id
        {
            self.valid.store(false, Ordering::Release);
        }
    }

    #[inline]
    fn invalidate_if_key(&self, xn_key: usize) {
        if self.valid.load(Ordering::Acquire) && self.xn_key.load(Ordering::Relaxed) == xn_key {
            self.valid.store(false, Ordering::Release);
        }
    }
}

#[derive(Default)]
struct HcOutActSlot {
    valid: AtomicBool,
    mixed_key: AtomicUsize,
    session: AtomicUsize,
    layer_id: AtomicI32,
    t: AtomicUsize,
    k: AtomicUsize,
}

impl HcOutActSlot {
    #[inline]
    fn invalidate(&self) {
        self.valid.store(false, Ordering::Release);
    }

    #[inline]
    fn publish(&self, mixed_key: usize, session: usize, layer_id: i32, t: usize, k: usize) {
        self.mixed_key.store(mixed_key, Ordering::Relaxed);
        self.session.store(session, Ordering::Relaxed);
        self.layer_id.store(layer_id, Ordering::Relaxed);
        self.t.store(t, Ordering::Relaxed);
        self.k.store(k, Ordering::Relaxed);
        self.valid.store(true, Ordering::Release);
    }

    #[inline]
    fn matches(&self, mixed_key: usize, session: usize, layer_id: i32, t: usize, k: usize) -> bool {
        self.valid.load(Ordering::Acquire)
            && self.mixed_key.load(Ordering::Relaxed) == mixed_key
            && self.session.load(Ordering::Relaxed) == session
            && self.layer_id.load(Ordering::Relaxed) == layer_id
            && self.t.load(Ordering::Relaxed) == t
            && self.k.load(Ordering::Relaxed) == k
    }
}

#[derive(Default)]
struct HcOutPending {
    active: AtomicBool,
    slot_idx: AtomicUsize,
    session: AtomicUsize,
    layer_id: AtomicI32,
    t: AtomicUsize,
    k: AtomicUsize,
}

fn parse_blk_layer(name: &str) -> Option<i32> {
    let rest = name.strip_prefix("blk.")?;
    let dot = rest.find('.')?;
    rest[..dot].parse::<i32>().ok()
}

/// Map transformer layer index `layer` (`0..n_layers`, plus MTP head `>= n_layers`) onto
/// contiguous CDSP session ranges so all ops of a layer and consecutive layers stay in
/// `OXN_RES_HOLD` without thrashing HMX/VTCM ownership across PDs.
///
/// When `n_layers % n_sessions != 0` (e.g. `40` layers across `3` sessions), extra layers are
/// centered away from `s0` (default session) and `s_{ns-1}` (`blk.40` MTP head), producing a
/// balanced `13 / 14 / 13` split on 3 sessions and exact `10 / 10 / 10 / 10` on 4 sessions.
pub fn contiguous_layer_session(layer: i32, n_layers: usize, n_sessions: usize) -> usize {
    if n_sessions <= 1 || layer <= 0 {
        return 0;
    }
    let l = layer as usize;
    let n = n_layers.max(1);
    if l >= n {
        return n_sessions - 1;
    }
    let base = n / n_sessions;
    if base == 0 {
        return l.min(n_sessions - 1);
    }
    let rem = n % n_sessions;
    if rem == 0 {
        return (l / base).min(n_sessions - 1);
    }
    let extra_start = (n_sessions - rem) / 2;
    let extra_end = extra_start + rem;
    let mut acc = 0usize;
    for s in 0..n_sessions {
        let count = base + usize::from(s >= extra_start && s < extra_end);
        acc += count;
        if l < acc {
            return s;
        }
    }
    n_sessions - 1
}

fn hc_out_slot_for_producer(down_name: &str) -> Option<(usize, i32)> {
    let layer = parse_blk_layer(down_name)?;
    if down_name.ends_with(".hc_attn_down.weight") {
        Some((0, layer))
    } else if down_name.ends_with(".hc_ffn_down.weight") {
        Some((1, layer))
    } else {
        None
    }
}

fn hc_out_slot_for_consumer(name: &str) -> Option<(usize, i32)> {
    let layer = parse_blk_layer(name)?;
    if name.ends_with(".attn_qkv_gate.fused")
        || name.ends_with(".attn_kv_index_qk.fused")
        || name.ends_with(".attn_q.weight")
        || name.ends_with(".attn_qkv.weight")
    {
        Some((0, layer))
    } else if name.ends_with(".ffn_gate_up_shexp.fused") {
        Some((1, layer))
    } else {
        None
    }
}

/// Wave 10B Hexagon HMX FlashAttention-2 (`D=256`, `ATTN_F_KV_Q8`) state for Qwen4 QSA layers.
#[derive(Default)]
struct QsaAttnState {
    v2_supported: bool,
    enabled: bool,
    kv_bufs: Vec<Option<oxn::Buf>>,
    calls: AtomicU64,
    kv_q8_calls: AtomicU64,
    busy: AtomicBool,
    tile_ok: AtomicBool,
}

// QSA uses the same on/off gate for all enabled policies. Keep the requested
// policy in the arithmetic identity even on devices with only QSA v2.
static NPU_ATTN_OVERRIDE: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();

pub fn set_npu_attn_override(mode: &'static str) {
    let _ = NPU_ATTN_OVERRIDE.set(mode);
}

/// Read `OXE_NPU_ATTN` env toggle (`off|0|false|no` disables Wave 10B QSA HMX; default enabled).
fn qsa_npu_attn_env_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_QSA_NPU_ATTN_ENABLED.with(|c| c.get()) {
        return v;
    }
    if let Some(mode) = NPU_ATTN_OVERRIDE.get() {
        return *mode != "off";
    }
    std::env::var("OXE_NPU_ATTN")
        .map(|v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "off" | "0" | "false" | "no"
            )
        })
        .unwrap_or(true)
}

/// Allocate per-session Wave 10B QSA `attn_kv` staging buffers (`8 -> 4 MiB` adaptive) while
/// preserving 1 FastRPC slot of headroom (`oxn::MAX_SLOTS - 1`) whenever `batch_supported` is true
/// so lazy `NpuCtx::batch_cmd_buf` allocations are never starved.
fn try_alloc_qsa_attn_kv_bufs(
    ctx: &NpuCtx,
    pd_usage: &PdUsage,
    batch_supported: bool,
) -> Vec<Option<oxn::Buf>> {
    let ns = ctx.sessions();
    let slot_limit = oxn::MAX_SLOTS.saturating_sub(usize::from(batch_supported));
    let mut bufs = vec![None; ns];
    for (s, entry) in bufs.iter_mut().enumerate() {
        if pd_usage.out_buf(s).is_some() && pd_usage.used_slots(s) < slot_limit {
            if let Ok(buf) = ctx.alloc_aux_buf_adaptive(s, 8 << 20, 4 << 20) {
                *entry = Some(buf);
            }
        }
    }
    bufs
}

#[cfg(test)]
std::thread_local! {
    static TEST_QSA_NPU_ATTN_ENABLED: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// C callback signature registered into `flash_graph.cpp` for Wave 10B `D=256` dense causal QSA.
pub type FgNpuQsaReadyFn = unsafe extern "C" fn(
    layer_il: c_int,
    n_rows: i64,
    heads: i64,
    n_kvh: i64,
    n_kv: i64,
    is_q8: c_int,
    ud: *mut c_void,
) -> c_int;

pub type FgNpuQsaFn = unsafe extern "C" fn(
    layer_il: c_int,
    n_rows: i64,
    heads: i64,
    n_kvh: i64,
    n_kv: i64,
    q_pos0: i64,
    q: *const f32,
    q_nb1: usize,
    q_nb2: usize,
    k: *const u8,
    k_nb1: usize,
    k_nb2: usize,
    v: *const u8,
    v_nb1: usize,
    v_nb2: usize,
    out: *mut f32,
    out_nb1: usize,
    out_nb2: usize,
    scale: f32,
    kv_q8: c_int,
    ith: c_int,
    nth: c_int,
    ud: *mut c_void,
) -> c_int;

#[cfg(target_arch = "aarch64")]
extern "C" {
    fn fg_set_npu_qsa_fn(
        fn_ptr: Option<FgNpuQsaFn>,
        ready_fn: Option<FgNpuQsaReadyFn>,
        expected_mm_fn: Option<crate::graph::NpuMmFn>,
    );
}

fn register_qsa_npu_hook_once() {
    #[cfg(target_arch = "aarch64")]
    {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| unsafe {
            fg_set_npu_qsa_fn(
                Some(npu_qsa_cb),
                Some(npu_qsa_ready_cb),
                Some(Qwen4NpuPrefill::callback()),
            );
        });
    }
}

pub struct Qwen4NpuPrefill {
    ctx: Arc<Mutex<NpuCtx>>,
    act_bufs: Vec<[oxn::Buf; 2]>,
    next_act_buf: Vec<CacheLine<AtomicUsize>>,
    last_dense_session: AtomicUsize,
    direct_act_enabled: bool,
    direct_act: DirectActSlot,
    direct_act_hits: AtomicU64,
    hc_out_buf: Vec<Option<oxn::Buf>>,
    hc_out_cache: [HcOutActSlot; 2],
    hc_out_pending: HcOutPending,
    hc_out_act_hits: AtomicU64,
    pd_usage: Arc<PdUsage>,
    linears: HashMap<String, NpuLinear>,
    moe: Vec<Option<MoeStaging>>,
    n_trunk_layers: usize,
    act_bytes: usize,
    out_bytes: usize,
    vtcm_bytes: u32,
    moe_slab_supported: bool,
    moe_gather_rows_supported: bool,
    moe_w4a8_supported: bool,
    moe_w4a8_active: AtomicBool,
    hc_chain_supported: bool,
    hc_pre_gated_supported: bool,
    hc_swiglu_supported: bool,
    batch_supported: bool,
    hc_out_act_supported: bool,
    w8a8_supported: bool,
    w8a8_swiglu_supported: bool,
    w8a8_active: bool,
    w8a8_cfg: oxn::wfmt::W8a8Config,
    shexp_w8a8_swiglu: bool,
    mt_bar: SpinBarrier,
    tile_next: CacheLine<AtomicUsize>,
    mt_slot: UnsafeCell<MtSlot>,
    async_slot: Arc<Mutex<AsyncSlot>>,
    async_cv: Arc<Condvar>,
    async_done: Arc<AtomicBool>,
    moe_ready: Arc<AtomicUsize>,
    async_thread: Option<std::thread::JoinHandle<()>>,
    pack_err: AtomicBool,
    unpack_err: AtomicBool,
    failed: AtomicBool,
    calls: AtomicU64,
    rows: AtomicU64,
    moe_calls: AtomicU64,
    pub(crate) moe_cpu_retries: AtomicU64,
    pub(crate) moe_wait_failures: AtomicU64,
    pub(crate) moe_unpack_failures: AtomicU64,
    moe_experts: AtomicU64,
    moe_zero_copy_experts: AtomicU64,
    qsa_attn: QsaAttnState,
    pub min_tokens: usize,
    pub fmt: WFmt,
    pub placed_bytes: usize,
}

// SAFETY: `mt_slot` is only mutated by `ith == 0` between `mt_bar` barriers, and read by all
// worker threads only after a matching `mt_bar` Acquire/Release barrier.
unsafe impl Sync for Qwen4NpuPrefill {}
unsafe impl Send for Qwen4NpuPrefill {}

impl Drop for Qwen4NpuPrefill {
    fn drop(&mut self) {
        if let Ok(mut s) = self.async_slot.lock() {
            s.shutdown = true;
            self.async_cv.notify_all();
        }
        if let Some(h) = self.async_thread.take() {
            let _ = h.join();
        }
        let _ = self.release_hmx_lease();
        // Sample only after the worker drains, outside the prefill critical path.
        if std::env::var("OXE_TRIPLE_AUDIT").as_deref() == Ok("1") {
            if let Ok(ctx) = self.ctx.lock() {
                let a = ctx.stats();
                eprintln!(
                    "qwen4-npu: profile gemm_calls={} gemm_s={} dsp_us={} pcycles={} hmx_pcycles={} deq_cycles={} moe_calls={} moe_experts={} zero_copy={}",
                    a.calls, a.gemm_s, a.dsp_us, a.pcycles, a.hmx_pcycles, a.deq_cycles,
                    self.moe_calls(), self.moe_experts(), self.moe_zero_copy_experts()
                );
            }
        }
    }
}

impl Qwen4NpuPrefill {
    /// Open an `oxn` backend (`"emu"` or `"device"`, optionally suffixed with `:fp16` or `:w8`)
    /// and pack eligible Qwen4-35B-A3B dense trunk matrices (plus `blk.40` MTP catch-up
    /// projections when present) for prefill offload.
    pub fn open(
        weights: &gguf::qwen4::Weights,
        mode: &str,
        min_tokens: usize,
    ) -> Result<Box<Self>, String> {
        Self::open_with_mtp(weights, mode, min_tokens, !weights.mtp_tensors.is_empty())
    }

    /// Like [`Self::open`], with explicit control over whether `blk.40` MTP catch-up projections
    /// (`eh_proj`, `hc_attn_down`, `hc_attn_up`, `attn_k`, `attn_v`) are packed onto the NPU.
    pub fn open_with_mtp(
        weights: &gguf::qwen4::Weights,
        mode: &str,
        min_tokens: usize,
        include_mtp: bool,
    ) -> Result<Box<Self>, String> {
        Self::open_for_cpus(weights, mode, min_tokens, include_mtp, &[])
    }

    pub fn open_for_cpus(
        weights: &gguf::qwen4::Weights,
        mode: &str,
        min_tokens: usize,
        include_mtp: bool,
        compute: &[usize],
    ) -> Result<Box<Self>, String> {
        let rpc_cpu = sched::rpc_cpu(&sched::online_allowed_cpus(), compute);
        let (backend_mode, fmt_override) = match mode.split_once(':') {
            Some((m, f)) => (m, Some(f)),
            None => (mode, None),
        };

        let mut candidates: Vec<(usize, &TensorInfo)> = weights
            .tensors
            .iter()
            .filter(|(_, t)| is_candidate_tensor(t))
            .map(|(s, t)| (*s, t))
            .collect();
        if include_mtp {
            candidates.extend(
                weights
                    .mtp_tensors
                    .iter()
                    .filter(|(_, t)| is_mtp_catchup_candidate(t))
                    .map(|(s, t)| (*s, t)),
            );
        }
        candidates.sort_by_key(|(_, t)| candidate_priority(t));
        if candidates.is_empty() {
            return Err("qwen4-npu: no eligible dense trunk tensors found".into());
        }

        let fmt = match fmt_override {
            Some("fp16") => WFmt::Fp16,
            Some("w8") | None => WFmt::W8,
            Some(other) => {
                return Err(format!(
                    "qwen4-npu: unsupported format {other:?} (expected w8 or fp16)"
                ))
            }
        };

        let pack_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 16);
        let budget_bytes = if fmt == WFmt::Fp16 {
            3072 << 20
        } else {
            DEFAULT_WEIGHT_BUDGET
        };

        match backend_mode {
            "emu" => Self::from_backend_and_weights(
                weights,
                &candidates,
                Box::new(oxn::emu::Emu::new(8 << 20, 1)),
                fmt,
                budget_bytes,
                min_tokens,
                pack_threads,
            ),
            "device" => {
                let explicit_sess = std::env::var("OXN_DEVICE_SESSIONS")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .filter(|&n| (1..=8).contains(&n));
                let plan = default_device_session_slab_plan(explicit_sess);
                Self::open_with_session_slab_plan(
                    &plan,
                    open_device_backend_sessions,
                    |nsess, slab_bytes, backend| {
                        let eff_budget = if nsess > 1 {
                            budget_bytes.max(nsess * (768 << 20))
                        } else {
                            budget_bytes
                        };
                        let build = |backend, config| {
                            let npu = Self::prepare_with_dense_config(
                                weights,
                                &candidates,
                                backend,
                                fmt,
                                eff_budget,
                                min_tokens,
                                pack_threads,
                                slab_bytes,
                                config,
                                rpc_cpu,
                            )?;
                            let has_fallback = plan.last() != Some(&(nsess, slab_bytes));
                            if has_fallback && npu.has_slot_starved_staging() {
                                return Err(format!(
                                "qwen4-npu: exceeded {}-slot per-PD FastRPC table (insufficient slots for MoE/batch staging)",
                                oxn::MAX_SLOTS
                            ));
                            }
                            Ok(npu)
                        };
                        let mut config = w8a8_prepare_config();
                        let npu = match build(backend, config) {
                            Err(e)
                                if config.mode == oxn::wfmt::W8a8Mode::Auto
                                    && Self::capacity_error(&e) =>
                            {
                                // Drop failed mappings before retrying the same PD layout.
                                // Auto quantization must not force another CDSP session.
                                eprintln!("qwen4-npu: W8A8 layout exhausted, retrying W8 on {nsess} PD(s)");
                                config.mode = oxn::wfmt::W8a8Mode::Off;
                                // Preserve the original capacity error so the outer
                                // plan advances even if reopening fails.
                                let retry = open_device_backend_sessions(nsess)
                                    .map_err(|open| format!("{e}; W8 reopen failed: {open}"))?;
                                build(retry, config)?
                            }
                            result => result?,
                        };
                        if nsess > 1 || slab_bytes != (128 << 20) {
                            eprintln!(
                                "qwen4-npu: active across {nsess} CDSP session(s) ({} MiB slabs, {:.2} GiB placed — no reboot needed)",
                                slab_bytes >> 20,
                                npu.placed_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                            );
                        }
                        Ok(npu)
                    },
                )
            }
            other => Err(format!(
                "qwen4-npu: unsupported mode {other:?} (expected emu or device)"
            )),
        }
    }

    /// True when the active session layout exhausted FastRPC slots so badly that expected MoE
    /// staging or the reserved `OXN_OP_BATCH` slot could not fit (e.g. `W8A8` stepping down from
    /// `128 -> 64 MiB` inside 1 PD and landing at `31/32` slots -> dense-only NPU).
    fn has_slot_starved_staging(&self) -> bool {
        let moe_env_on = std::env::var("OXE_NPU_MOE")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        let moe_expected = moe_env_on
            && self
                .ctx
                .lock()
                .map(|c| c.supports_moe_ffn())
                .unwrap_or(false);
        let moe_missing = moe_expected && self.moe.iter().any(Option::is_none);
        let batch_starved = self.batch_supported
            && (0..self.moe.len()).any(|s| self.pd_usage.used_slots(s) >= oxn::MAX_SLOTS);
        moe_missing || batch_starved
    }

    fn capacity_error(e: &str) -> bool {
        e.contains("fastrpc_mmap")
            || e.contains("rpcmem_alloc")
            || e.contains("weight mappings exhausted")
            || e.contains("FastRPC table")
            || e.contains("reserved-capacity bound")
    }

    /// Execute the `(n_sessions, max_blob_bytes)` auto-expansion plan
    /// (`[(1, 128M), (2, 128M), (2, 64M), (1, 64M), (1, 32M), (2, 32M), (3, 32M), (4, 32M)]` by default):
    /// - On `nsess == 1`: if opening the single device fails (no DSP), returns immediately;
    ///   if weight placement exhausts the single-PD window or `oxn::MAX_SLOTS`, advances to the
    ///   next `(nsess, slab_bytes)` entry.
    /// - On `nsess > 1`: if opening `nsess` sessions fails OR weight placement hits a capacity
    ///   error, falls back cleanly to the next plan entry.
    fn open_with_session_slab_plan<T, FOpen, FBuild>(
        plan: &[(usize, usize)],
        mut open_fn: FOpen,
        mut build_fn: FBuild,
    ) -> Result<T, String>
    where
        FOpen: FnMut(usize) -> Result<Box<dyn Backend>, String>,
        FBuild: FnMut(usize, usize, Box<dyn Backend>) -> Result<T, String>,
    {
        let mut last_err = String::new();
        for (attempt, &(nsess, slab_bytes)) in plan.iter().enumerate() {
            let backend = match open_fn(nsess) {
                Ok(b) => b,
                Err(e) => {
                    last_err = e;
                    if attempt + 1 < plan.len() && nsess > 1 {
                        let (next_ns, next_slab) = plan[attempt + 1];
                        eprintln!(
                            "qwen4-npu: failed to open {nsess} CDSP sessions ({last_err}); falling back to ({next_ns} sess, {} MiB slabs)",
                            next_slab >> 20
                        );
                        continue;
                    }
                    return Err(last_err);
                }
            };
            match build_fn(nsess, slab_bytes, backend) {
                Ok(val) => return Ok(val),
                Err(e) => {
                    let is_cap_err = Self::capacity_error(&e);
                    last_err = e;
                    if !is_cap_err || attempt + 1 >= plan.len() {
                        return Err(last_err);
                    }
                    let (next_ns, next_slab) = plan[attempt + 1];
                    eprintln!(
                        "qwen4-npu: ({nsess} sess, {} MiB slabs) exhausted ({last_err}); trying ({next_ns} sess, {} MiB slabs)",
                        slab_bytes >> 20,
                        next_slab >> 20
                    );
                }
            }
        }
        Err(last_err)
    }

    fn from_backend_and_weights(
        weights: &gguf::qwen4::Weights,
        candidates: &[(usize, &TensorInfo)],
        backend: Box<dyn Backend>,
        fmt: WFmt,
        budget_bytes: usize,
        min_tokens: usize,
        pack_threads: usize,
    ) -> Result<Box<Self>, String> {
        let max_blob_bytes = if backend.sessions() > 1 {
            32 << 20
        } else {
            128 << 20
        };
        Self::from_backend_and_weights_with_slab(
            weights,
            candidates,
            backend,
            fmt,
            budget_bytes,
            min_tokens,
            pack_threads,
            max_blob_bytes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_backend_and_weights_with_slab(
        weights: &gguf::qwen4::Weights,
        candidates: &[(usize, &TensorInfo)],
        backend: Box<dyn Backend>,
        fmt: WFmt,
        budget_bytes: usize,
        min_tokens: usize,
        pack_threads: usize,
        max_blob_bytes: usize,
    ) -> Result<Box<Self>, String> {
        Self::prepare_with_dense_config(
            weights,
            candidates,
            backend,
            fmt,
            budget_bytes,
            min_tokens,
            pack_threads,
            max_blob_bytes,
            w8a8_prepare_config(),
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_with_dense_config(
        weights: &gguf::qwen4::Weights,
        candidates: &[(usize, &TensorInfo)],
        backend: Box<dyn Backend>,
        fmt: WFmt,
        budget_bytes: usize,
        min_tokens: usize,
        pack_threads: usize,
        max_blob_bytes: usize,
        w8a8_cfg: oxn::wfmt::W8a8Config,
        rpc_cpu: Option<usize>,
    ) -> Result<Box<Self>, String> {
        let ns = backend.sessions();
        let vtcm_bytes = backend.vtcm_bytes();
        let pd_usage = Arc::new(PdUsage::new(ns));
        let bounded = Box::new(BoundedBackend {
            inner: backend,
            usage: Arc::clone(&pd_usage),
        });
        let max_blob_bytes = max_blob_bytes.min(oxn::MAX_SLOT_BYTES);
        let (act_bytes, out_bytes) = qwen4_npu_staging_bytes(ns, max_blob_bytes);
        let mut ctx = NpuCtx::new(
            bounded,
            NpuConfig {
                budget_bytes,
                kc_max: 0,
                ycol: true,
                pack_threads,
                cpu_rows_pct: 0,
                weights: fmt,
                max_blob_bytes,
                audit: false,
                act_bytes,
                out_bytes,
            },
        )?;

        use std::os::unix::fs::FileExt;
        use std::os::unix::io::AsRawFd;

        let want_hc_chain = ctx.supports_hc_chain();
        let want_hc_swiglu = ctx.supports_hc_swiglu();
        let hc_swiglu_env = std::env::var("OXE_NPU_SHEXP_CHAIN")
            .map(|v| v != "0")
            .unwrap_or(true);
        let w8a8_supported = ctx.supports_w8a8();
        let w8a8_swiglu_supported = ctx.supports_w8a8_swiglu();
        let batch_supported = ctx.supports_batch();
        let want_w8a8 =
            w8a8_supported && w8a8_cfg.mode != oxn::wfmt::W8a8Mode::Off && fmt != WFmt::Fp16;
        let want_shexp_w8a8_swiglu =
            want_w8a8 && hc_swiglu_env && w8a8_swiglu_supported && batch_supported;
        let mut shexp_w8a8_swiglu = false;
        let n_trunk_layers = weights
            .tensors
            .iter()
            .filter_map(|(_, t)| parse_blk_layer(&t.name))
            .filter(|&l| l >= 0)
            .max()
            .map(|m| m as usize + 1)
            .unwrap_or(1);
        let layer_pref = |name: &str| -> Option<usize> {
            parse_blk_layer(name).map(|l| contiguous_layer_session(l, n_trunk_layers, ns))
        };

        let mut linears = HashMap::with_capacity(candidates.len());
        let mut placed_bytes = 0usize;
        let mut raw = Vec::<u8>::new();
        let mut raw2 = Vec::<u8>::new();
        let mut raw3 = Vec::<u8>::new();
        let mut raw4 = Vec::<u8>::new();

        // Pair GDN blk.L.attn_qkv.weight + blk.L.attn_gate.weight (same attn_norm input) into
        // a single fused NPU linear ("blk.L.attn_qkv_gate.fused"), pair shared-expert
        // blk.L.ffn_gate_shexp.weight + blk.L.ffn_up_shexp.weight into
        // "blk.L.ffn_gate_up_shexp.fused" (90 MiB W8 across 40 layers, overlapped with CPU MoE),
        // and fuse QSA blk.L.{attn_k, attn_v, indexer.q_proj, indexer.k_proj}.weight into
        // "blk.L.attn_kv_index_qk.fused" ([2048 -> 1664], ~36 MiB W8 across 10 QSA layers).
        let gate_by_prefix: HashMap<&str, (usize, &TensorInfo)> = candidates
            .iter()
            .filter_map(|&(shard, t)| {
                t.name
                    .strip_suffix(".attn_gate.weight")
                    .map(|p| (p, (shard, t)))
            })
            .collect();
        let shexp_up_by_prefix: HashMap<&str, (usize, &TensorInfo)> = candidates
            .iter()
            .filter_map(|&(shard, t)| {
                t.name
                    .strip_suffix(".ffn_up_shexp.weight")
                    .map(|p| (p, (shard, t)))
            })
            .collect();
        let attn_v_by_prefix: HashMap<&str, (usize, &TensorInfo)> = candidates
            .iter()
            .filter_map(|&(shard, t)| {
                t.name
                    .strip_suffix(".attn_v.weight")
                    .map(|p| (p, (shard, t)))
            })
            .collect();
        let idx_q_by_prefix: HashMap<&str, (usize, &TensorInfo)> = candidates
            .iter()
            .filter_map(|&(shard, t)| {
                t.name
                    .strip_suffix(".indexer.q_proj.weight")
                    .map(|p| (p, (shard, t)))
            })
            .collect();
        let idx_k_by_prefix: HashMap<&str, (usize, &TensorInfo)> = candidates
            .iter()
            .filter_map(|&(shard, t)| {
                t.name
                    .strip_suffix(".indexer.k_proj.weight")
                    .map(|p| (p, (shard, t)))
            })
            .collect();
        let has_fused_kv_idx = |prefix: &str| -> bool {
            prefix != "blk.40"
                && attn_v_by_prefix.contains_key(prefix)
                && idx_q_by_prefix.contains_key(prefix)
                && idx_k_by_prefix.contains_key(prefix)
        };
        let mut consumed_pairs = std::collections::HashSet::<&str>::new();

        let read_tensor =
            |shard: usize, t: &TensorInfo, buf: &mut Vec<u8>| -> Result<usize, String> {
                let nbytes = t.bytes() as usize;
                if buf.len() < nbytes {
                    buf.resize(nbytes, 0);
                }
                let f = weights.files[shard].file();
                let file_off = weights.files[shard].header.data_offset + t.offset;
                f.read_exact_at(&mut buf[..nbytes], file_off)
                    .map_err(|e| format!("qwen4-npu: read {}: {e}", t.name))?;
                // SAFETY: advisory syscall on owned shard fd.
                unsafe {
                    libc::posix_fadvise(
                        f.as_raw_fd(),
                        file_off as i64,
                        nbytes as i64,
                        libc::POSIX_FADV_DONTNEED,
                    );
                }
                Ok(nbytes)
            };

        for &(shard, t) in candidates {
            if consumed_pairs.contains(t.name.as_str()) {
                continue;
            }
            if t.name.ends_with(".ffn_up_shexp.weight") {
                // Only placed as part of fused ffn_gate_up_shexp.
                continue;
            }
            if let Some(prefix) = t
                .name
                .strip_suffix(".attn_v.weight")
                .or_else(|| t.name.strip_suffix(".indexer.q_proj.weight"))
                .or_else(|| t.name.strip_suffix(".indexer.k_proj.weight"))
            {
                if prefix != "blk.40" {
                    // Never place trunk QSA attn_v / indexer.{q,k}_proj standalone on NPU:
                    // either they are placed as part of fused attn_kv_index_qk, or stay on CPU
                    // so they never call synchronous drain_async() inside async wq overlap.
                    continue;
                }
            }
            if let Some(prefix) = t.name.strip_suffix(".attn_k.weight") {
                if prefix != "blk.40" {
                    if has_fused_kv_idx(prefix) {
                        if let (Some(&(vs, vt)), Some(&(qs, qt)), Some(&(ks, kt))) = (
                            attn_v_by_prefix.get(prefix),
                            idx_q_by_prefix.get(prefix),
                            idx_k_by_prefix.get(prefix),
                        ) {
                            if t.shape[0] == vt.shape[0]
                                && t.shape[0] == qt.shape[0]
                                && t.shape[0] == kt.shape[0]
                            {
                                let n1 = read_tensor(shard, t, &mut raw)?;
                                let n2 = read_tensor(vs, vt, &mut raw2)?;
                                let n3 = read_tensor(qs, qt, &mut raw3)?;
                                let n4 = read_tensor(ks, kt, &mut raw4)?;
                                let k = t.shape[0] as usize;
                                let o_tot =
                                    (t.shape[1] + vt.shape[1] + qt.shape[1] + kt.shape[1]) as usize;
                                let fused_name = format!("{prefix}.attn_kv_index_qk.fused");
                                let pref = layer_pref(&fused_name);
                                let w8a8_k_blk = if want_w8a8 {
                                    pick_w8a8_k_blk(k, k, w8a8_cfg, vtcm_bytes as usize, false)
                                } else {
                                    None
                                };
                                let placed = if let Some(k_blk) = w8a8_k_blk {
                                    let rows = Concat4WeightRows {
                                        a: GgufWeightRows::new(t, &raw[..n1])?,
                                        b: GgufWeightRows::new(vt, &raw2[..n2])?,
                                        c: GgufWeightRows::new(qt, &raw3[..n3])?,
                                        d: GgufWeightRows::new(kt, &raw4[..n4])?,
                                    };
                                    place_w8a8_linear(
                                        &mut ctx,
                                        &fused_name,
                                        &rows,
                                        k_blk,
                                        w8a8_cfg,
                                        pref,
                                        false,
                                    )?
                                } else if fmt == WFmt::W8
                                    && t.ty == GgmlType::Q8_0
                                    && vt.ty == GgmlType::Q8_0
                                    && qt.ty == GgmlType::Q8_0
                                    && kt.ty == GgmlType::Q8_0
                                {
                                    let mut comb = Vec::with_capacity(n1 + n2 + n3 + n4);
                                    comb.extend_from_slice(&raw[..n1]);
                                    comb.extend_from_slice(&raw2[..n2]);
                                    comb.extend_from_slice(&raw3[..n3]);
                                    comb.extend_from_slice(&raw4[..n4]);
                                    ctx.add_linear_on_session(
                                        &fused_name,
                                        &comb,
                                        o_tot,
                                        k,
                                        None,
                                        pref,
                                    )?
                                } else {
                                    let rows = Concat4WeightRows {
                                        a: GgufWeightRows::new(t, &raw[..n1])?,
                                        b: GgufWeightRows::new(vt, &raw2[..n2])?,
                                        c: GgufWeightRows::new(qt, &raw3[..n3])?,
                                        d: GgufWeightRows::new(kt, &raw4[..n4])?,
                                    };
                                    ctx.add_linear_rows_on_session(&fused_name, &rows, pref)?
                                };
                                if let Some(lin) = placed {
                                    let strip = lin.dense_fmt().strip_bytes(lin.kc);
                                    placed_bytes += (lin.k / lin.kc) * (lin.o / 32) * strip;
                                    linears.insert(fused_name, lin);
                                    consumed_pairs.insert(vt.name.as_str());
                                    consumed_pairs.insert(qt.name.as_str());
                                    consumed_pairs.insert(kt.name.as_str());
                                }
                            }
                        }
                    }
                    // Never fall through to standalone placement for trunk QSA attn_k.
                    continue;
                }
            }
            if let Some(prefix) = t.name.strip_suffix(".ffn_gate_shexp.weight") {
                if let Some(&(u_shard, ut)) = shexp_up_by_prefix.get(prefix) {
                    if t.shape[0] == ut.shape[0] {
                        let n1 = read_tensor(shard, t, &mut raw)?;
                        let n2 = read_tensor(u_shard, ut, &mut raw2)?;
                        let k = t.shape[0] as usize;
                        let o1 = t.shape[1] as usize;
                        let o2 = ut.shape[1] as usize;
                        let fused_name = format!("{prefix}.ffn_gate_up_shexp.fused");
                        let pref = layer_pref(&fused_name);
                        let shexp_swiglu_k_blk = if want_shexp_w8a8_swiglu
                            && o1 == o2
                            && (o1 + o2).is_multiple_of(64)
                        {
                            pick_w8a8_k_blk(k, k, w8a8_cfg, vtcm_bytes as usize, true).filter(
                                |_| {
                                    pick_w8a8_k_blk(o1, o1, w8a8_cfg, vtcm_bytes as usize, false)
                                        .is_some()
                                },
                            )
                        } else {
                            None
                        };
                        let shexp_plain_w8a8_k_blk = if shexp_swiglu_k_blk.is_none()
                            && want_w8a8
                            && (!hc_swiglu_env || !want_hc_swiglu)
                        {
                            pick_w8a8_k_blk(k, k, w8a8_cfg, vtcm_bytes as usize, false)
                        } else {
                            None
                        };
                        let mut placed_interleaved = false;
                        let placed = if let Some(k_blk) = shexp_swiglu_k_blk {
                            let rows = InterleavedSwigluWeightRows {
                                gate: GgufWeightRows::new(t, &raw[..n1])?,
                                up: GgufWeightRows::new(ut, &raw2[..n2])?,
                            };
                            let res = place_w8a8_linear(
                                &mut ctx,
                                &fused_name,
                                &rows,
                                k_blk,
                                w8a8_cfg,
                                pref,
                                true,
                            )?;
                            placed_interleaved = res.is_some();
                            res
                        } else if let Some(k_blk) = shexp_plain_w8a8_k_blk {
                            let rows = ConcatWeightRows {
                                a: GgufWeightRows::new(t, &raw[..n1])?,
                                b: GgufWeightRows::new(ut, &raw2[..n2])?,
                            };
                            place_w8a8_linear(
                                &mut ctx,
                                &fused_name,
                                &rows,
                                k_blk,
                                w8a8_cfg,
                                pref,
                                false,
                            )?
                        } else if fmt == WFmt::W8
                            && t.ty == GgmlType::Q8_0
                            && ut.ty == GgmlType::Q8_0
                        {
                            let mut comb = Vec::with_capacity(n1 + n2);
                            comb.extend_from_slice(&raw[..n1]);
                            comb.extend_from_slice(&raw2[..n2]);
                            if want_hc_swiglu {
                                ctx.add_linear_w8_on_session(
                                    &fused_name,
                                    &comb,
                                    o1 + o2,
                                    k,
                                    None,
                                    pref,
                                )?
                            } else {
                                ctx.add_linear_on_session(
                                    &fused_name,
                                    &comb,
                                    o1 + o2,
                                    k,
                                    None,
                                    pref,
                                )?
                            }
                        } else {
                            let rows = ConcatWeightRows {
                                a: GgufWeightRows::new(t, &raw[..n1])?,
                                b: GgufWeightRows::new(ut, &raw2[..n2])?,
                            };
                            if want_hc_swiglu {
                                ctx.add_linear_rows_w8_on_session(&fused_name, &rows, pref)?
                            } else {
                                ctx.add_linear_rows_on_session(&fused_name, &rows, pref)?
                            }
                        };
                        if let Some(lin) = placed {
                            if placed_interleaved {
                                shexp_w8a8_swiglu = true;
                            }
                            let strip = lin.dense_fmt().strip_bytes(lin.kc);
                            placed_bytes += (lin.k / lin.kc) * (lin.o / 32) * strip;
                            linears.insert(fused_name, lin);
                            consumed_pairs.insert(ut.name.as_str());
                        }
                    }
                }
                continue;
            }
            if let Some(prefix) = t.name.strip_suffix(".attn_qkv.weight") {
                if let Some(&(g_shard, gt)) = gate_by_prefix.get(prefix) {
                    if t.shape[0] == gt.shape[0] {
                        let n1 = read_tensor(shard, t, &mut raw)?;
                        let n2 = read_tensor(g_shard, gt, &mut raw2)?;
                        let k = t.shape[0] as usize;
                        let o1 = t.shape[1] as usize;
                        let o2 = gt.shape[1] as usize;
                        let fused_name = format!("{prefix}.attn_qkv_gate.fused");
                        let pref = layer_pref(&fused_name);
                        let w8a8_k_blk = if want_w8a8 {
                            pick_w8a8_k_blk(k, k, w8a8_cfg, vtcm_bytes as usize, false)
                        } else {
                            None
                        };
                        let placed = if let Some(k_blk) = w8a8_k_blk {
                            let rows = ConcatWeightRows {
                                a: GgufWeightRows::new(t, &raw[..n1])?,
                                b: GgufWeightRows::new(gt, &raw2[..n2])?,
                            };
                            place_w8a8_linear(
                                &mut ctx,
                                &fused_name,
                                &rows,
                                k_blk,
                                w8a8_cfg,
                                pref,
                                false,
                            )?
                        } else if fmt == WFmt::W8
                            && t.ty == GgmlType::Q8_0
                            && gt.ty == GgmlType::Q8_0
                        {
                            let mut comb = Vec::with_capacity(n1 + n2);
                            comb.extend_from_slice(&raw[..n1]);
                            comb.extend_from_slice(&raw2[..n2]);
                            ctx.add_linear_on_session(&fused_name, &comb, o1 + o2, k, None, pref)?
                        } else {
                            let rows = ConcatWeightRows {
                                a: GgufWeightRows::new(t, &raw[..n1])?,
                                b: GgufWeightRows::new(gt, &raw2[..n2])?,
                            };
                            ctx.add_linear_rows_on_session(&fused_name, &rows, pref)?
                        };
                        if let Some(lin) = placed {
                            let strip = lin.dense_fmt().strip_bytes(lin.kc);
                            placed_bytes += (lin.k / lin.kc) * (lin.o / 32) * strip;
                            linears.insert(fused_name, lin);
                            consumed_pairs.insert(gt.name.as_str());
                            continue;
                        }
                    }
                }
            }
            let nbytes = read_tensor(shard, t, &mut raw)?;
            let k = t.shape[0] as usize;
            let o = t.shape[1] as usize;
            let default_pref = layer_pref(&t.name);
            let preferred_session = if let Some(prefix) = t.name.strip_suffix(".hc_attn_up.weight")
            {
                linears
                    .get(&format!("{prefix}.hc_attn_down.weight"))
                    .map(|l| l.session)
                    .or(default_pref)
            } else if let Some(prefix) = t.name.strip_suffix(".hc_ffn_up.weight") {
                linears
                    .get(&format!("{prefix}.hc_ffn_down.weight"))
                    .map(|l| l.session)
                    .or(default_pref)
            } else if let Some(prefix) = t.name.strip_suffix(".ffn_down_shexp.weight") {
                linears
                    .get(&format!("{prefix}.ffn_gate_up_shexp.fused"))
                    .map(|l| l.session)
                    .or(default_pref)
            } else {
                default_pref
            };
            let shexp_gu_is_w8a8 = t
                .name
                .strip_suffix(".ffn_down_shexp.weight")
                .and_then(|prefix| linears.get(&format!("{prefix}.ffn_gate_up_shexp.fused")))
                .is_some_and(|l| l.dense_fmt().is_w8a8());
            let keep_w8_for_hc = (want_hc_chain
                && (t.name.ends_with(".hc_attn_down.weight")
                    || t.name.ends_with(".hc_attn_up.weight")
                    || t.name.ends_with(".hc_ffn_down.weight")
                    || t.name.ends_with(".hc_ffn_up.weight")))
                || (want_hc_swiglu
                    && t.name.ends_with(".ffn_down_shexp.weight")
                    && !shexp_gu_is_w8a8);
            let w8a8_k_blk = if want_w8a8 && !keep_w8_for_hc {
                pick_w8a8_k_blk(k, k, w8a8_cfg, vtcm_bytes as usize, false)
            } else {
                None
            };
            let placed = if let Some(k_blk) = w8a8_k_blk {
                let rows = GgufWeightRows::new(t, &raw[..nbytes])?;
                place_w8a8_linear(
                    &mut ctx,
                    &t.name,
                    &rows,
                    k_blk,
                    w8a8_cfg,
                    preferred_session,
                    false,
                )?
            } else if fmt == WFmt::W8 && t.ty == GgmlType::Q8_0 {
                if keep_w8_for_hc {
                    ctx.add_linear_w8_on_session(
                        &t.name,
                        &raw[..nbytes],
                        o,
                        k,
                        None,
                        preferred_session,
                    )?
                } else {
                    ctx.add_linear_on_session(
                        &t.name,
                        &raw[..nbytes],
                        o,
                        k,
                        None,
                        preferred_session,
                    )?
                }
            } else {
                let rows = GgufWeightRows::new(t, &raw[..nbytes])?;
                if keep_w8_for_hc {
                    ctx.add_linear_rows_w8_on_session(&t.name, &rows, preferred_session)?
                } else {
                    ctx.add_linear_rows_on_session(&t.name, &rows, preferred_session)?
                }
            };
            if let Some(lin) = placed {
                let strip = lin.dense_fmt().strip_bytes(lin.kc);
                placed_bytes += (lin.k / lin.kc) * (lin.o / 32) * strip;
                linears.insert(t.name.clone(), lin);
            }
        }
        if linears.is_empty() {
            return Err("qwen4-npu: zero dense linears fit within NPU weight budget".into());
        }

        let moe_slab_supported = ctx.supports_moe_ffn_slab();
        let moe_gather_rows_supported = ctx.supports_moe_ffn_gather_rows();
        let moe_w4a8_supported = ctx.supports_moe_ffn_w4a8();
        // An explicit stream request owns the format, including on old
        // skeletons where the only safe fallback is native arithmetic.
        let stream = std::env::var("OXE_W4A8_GROUPED_PREFILL").as_deref() == Ok("1");
        let grouped = stream || pd_usage.verify_hmx_mode.load(Ordering::Relaxed) == 3;
        let moe_w4a8_active = moe_w4a8_supported
            && (stream || w4a8_moe_prepare_mode() != oxn::wfmt::W4a8MoeMode::Off)
            && (!grouped || ctx.supports_moe_w4a8_grouped());
        pd_usage
            .grouped_prefill
            .store(stream && moe_w4a8_active, Ordering::Release);
        let hc_chain_supported = ctx.supports_hc_chain();
        let hc_pre_gated_env = std::env::var("OXE_NPU_HC_PRE_GATED")
            .map(|v| v != "0")
            .unwrap_or(true);
        let hc_pre_gated_supported = hc_pre_gated_env && ctx.supports_hc_pre_gated();
        let hc_swiglu_supported = hc_swiglu_env && ctx.supports_hc_swiglu();
        let w8a8_n_linears = linears.values().filter(|l| l.dense_fmt().is_w8a8()).count();
        let w8a8_active = w8a8_n_linears > 0;
        let shexp_w8a8_swiglu = shexp_w8a8_swiglu && w8a8_active;
        let hc_out_act_env = std::env::var("OXE_NPU_HC_OUT_ACT")
            .map(|v| v != "0")
            .unwrap_or(true);
        let hc_out_act_cap = hc_out_act_env && ctx.supports_hc_out_act();
        let hc_out_half_bytes = act_bytes / 4;
        let hc_out_buf: Vec<Option<oxn::Buf>> = if hc_out_act_cap && hc_pre_gated_supported {
            (0..ctx.sessions())
                .map(|s| {
                    // Keep MoE staging and the batch slot ahead of optional HC output.
                    if pd_usage.used_slots(s) + 7 > oxn::MAX_SLOTS
                        || (ns > 2
                            && pd_usage.reserved_bytes(s) + 2 * hc_out_half_bytes + (104 << 20)
                                > 850 << 20)
                    {
                        return None;
                    }
                    ctx.alloc_aux_buf(s, 2 * hc_out_half_bytes).ok()
                })
                .collect()
        } else {
            vec![None; ctx.sessions()]
        };
        let hc_out_act_supported = hc_out_act_cap && hc_out_buf.iter().any(Option::is_some);
        let direct_act_env = std::env::var("OXE_DIRECT_NPU_ACT")
            .map(|v| v != "0")
            .unwrap_or(true);
        let direct_act_enabled = direct_act_env && hc_pre_gated_supported;
        if hc_chain_supported {
            eprintln!(
                "qwen4-npu: fused in-VTCM HC chain enabled (OXN_OP_HC_CHAIN, pre_gated={}, swiglu={}, out_act={}, batch={}, w8a8={}, w8a8_active={}, shexp_w8a8_swiglu={}, direct_act={})",
                hc_pre_gated_supported,
                hc_swiglu_supported,
                hc_out_act_supported,
                batch_supported,
                w8a8_supported,
                w8a8_active,
                shexp_w8a8_swiglu,
                direct_act_enabled
            );
        }
        if w8a8_active {
            eprintln!(
                "qwen4-npu: Wave 11B W8A8 dense HMX enabled ({w8a8_n_linears}/{} linears, two_pass={}, fwht64={}, shexp_swiglu={})",
                linears.len(),
                w8a8_cfg.two_pass,
                w8a8_cfg.fwht64,
                shexp_w8a8_swiglu
            );
        }
        // Allocate per-session MoE FFN staging so every transformer layer runs dense + HC_CHAIN +
        // MoE FFN on its OWN contiguous CDSP session with ZERO cross-session `OXN_OP_RESMODE`
        // VTCM/HMX ping-pong. Roll back any partial allocations cleanly so init never leaks IOVA.
        let moe_env_on = std::env::var("OXE_NPU_MOE")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        let moe = if moe_env_on && ctx.supports_moe_ffn() {
            Self::try_alloc_moe_staging_all(
                &ctx,
                &pd_usage,
                moe_slab_supported,
                moe_gather_rows_supported,
                moe_w4a8_active,
            )
        } else {
            vec![None; ns]
        };
        let moe_w4a8_active = moe_w4a8_active && moe.iter().any(Option::is_some);

        // Wave 10B: Allocate 1 compact `attn_kv` staging slot per session (`8 -> 4 MiB` adaptive;
        // fits up to ~7,500 / ~3,800 tokens of Qwen4 `D=256, H_kv=2` `block_q8_0` K+V!) ONLY when
        // the loaded DSP skeleton advertises `OXN_CAP_ATTN_V2` and `OXE_NPU_ATTN != off`.
        // Always reserve 1 FastRPC slot per session for lazy `NpuCtx::batch_cmd_buf` when
        // `batch_supported` is true so QSA staging can never starve `OXN_OP_BATCH`.
        let attn_v2_supported = ctx.supports_attn() && ctx.supports_attn_v2();
        let attn_env_on = qsa_npu_attn_env_enabled();
        let attn_kv_bufs: Vec<Option<oxn::Buf>> = if attn_v2_supported && attn_env_on {
            let bufs = try_alloc_qsa_attn_kv_bufs(&ctx, &pd_usage, batch_supported);
            let n_kv_sess = bufs.iter().filter(|b| b.is_some()).count();
            if n_kv_sess > 0 {
                let kv_mib: usize = bufs
                    .iter()
                    .filter_map(|b| b.as_ref().map(|x| x.len >> 20))
                    .sum();
                eprintln!(
                    "qwen4-npu: Wave 10B D=256 QSA HMX offload enabled (sessions={n_kv_sess}/{ns}, {kv_mib} MiB attn_kv)"
                );
                register_qsa_npu_hook_once();
            }
            bufs
        } else {
            vec![None; ns]
        };
        let qsa_attn = QsaAttnState {
            v2_supported: attn_v2_supported,
            enabled: attn_v2_supported && attn_env_on && attn_kv_bufs.iter().any(Option::is_some),
            kv_bufs: attn_kv_bufs,
            calls: AtomicU64::new(0),
            kv_q8_calls: AtomicU64::new(0),
            busy: AtomicBool::new(false),
            tile_ok: AtomicBool::new(false),
        };

        let act_bufs = Self::collect_act_bufs(&ctx);
        let next_act_buf = (0..act_bufs.len())
            .map(|_| CacheLine(AtomicUsize::new(0)))
            .collect();
        let stream_capable = ctx.supports_stream();
        pd_usage
            .stream_capable
            .store(stream_capable, Ordering::Release);
        let ctx = Arc::new(Mutex::new(ctx));
        let (async_slot, async_cv, async_done, moe_ready, async_thread) =
            Self::spawn_async_worker(Arc::clone(&ctx), rpc_cpu);
        Ok(Box::new(Self {
            ctx,
            act_bufs,
            next_act_buf,
            last_dense_session: AtomicUsize::new(0),
            direct_act_enabled,
            direct_act: DirectActSlot::default(),
            direct_act_hits: AtomicU64::new(0),
            hc_out_buf,
            hc_out_cache: [HcOutActSlot::default(), HcOutActSlot::default()],
            hc_out_pending: HcOutPending::default(),
            hc_out_act_hits: AtomicU64::new(0),
            pd_usage,
            linears,
            moe,
            n_trunk_layers,
            act_bytes,
            out_bytes,
            vtcm_bytes,
            moe_slab_supported,
            moe_gather_rows_supported,
            moe_w4a8_supported,
            moe_w4a8_active: moe_w4a8_active.into(),
            hc_chain_supported,
            hc_pre_gated_supported,
            hc_swiglu_supported,
            batch_supported,
            hc_out_act_supported,
            w8a8_supported,
            w8a8_swiglu_supported,
            w8a8_active,
            w8a8_cfg,
            shexp_w8a8_swiglu,
            mt_bar: SpinBarrier::default(),
            tile_next: CacheLine(AtomicUsize::new(0)),
            mt_slot: UnsafeCell::new(MtSlot::default()),
            async_slot,
            async_cv,
            async_done,
            moe_ready,
            async_thread: Some(async_thread),
            pack_err: AtomicBool::new(false),
            unpack_err: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            calls: AtomicU64::new(0),
            rows: AtomicU64::new(0),
            moe_calls: AtomicU64::new(0),
            moe_cpu_retries: AtomicU64::new(0),
            moe_wait_failures: AtomicU64::new(0),
            moe_unpack_failures: AtomicU64::new(0),
            moe_experts: AtomicU64::new(0),
            moe_zero_copy_experts: AtomicU64::new(0),
            qsa_attn,
            min_tokens: min_tokens.max(1),
            fmt,
            placed_bytes,
        }))
    }

    fn try_alloc_moe_staging_on_separate(
        ctx: &NpuCtx,
        moe_sess: usize,
        w_pref: usize,
        w_min: usize,
        xy_bytes: usize,
    ) -> Result<MoeStaging, String> {
        let mut allocated = Vec::<oxn::Buf>::with_capacity(4);
        let alloc_res = (|| -> Result<MoeStaging, String> {
            // Allocate the largest buffer (`w`) first so refusal fails fast without churn.
            let w = ctx.alloc_aux_buf_adaptive(moe_sess, w_pref, w_min)?;
            allocated.push(w);
            let x = ctx.alloc_aux_buf(moe_sess, xy_bytes)?;
            allocated.push(x);
            let y = ctx.alloc_aux_buf(moe_sess, xy_bytes)?;
            allocated.push(y);
            let d = ctx.alloc_aux_buf(moe_sess, QWEN4_NPU_MOE_D_BYTES)?;
            allocated.push(d);
            Ok(MoeStaging::separate(x, w, y, d))
        })();
        if alloc_res.is_err() {
            while let Some(buf) = allocated.pop() {
                let _ = ctx.free_aux_buf(buf);
            }
        }
        alloc_res
    }

    /// Multi-session (`ns > 1`) consolidated MoE staging: allocates ONLY 2 strict Po2 FastRPC
    /// slots (`w: 32 MiB` on `ns >= 4` for 9 cold experts/wave, else `16 MiB`, plus fused
    /// `xyd: 16 MiB` packing `x [0..7.5 MiB)`, `y [7.5..15 MiB)`, `d [15 MiB..15 MiB + 64 KiB)`).
    /// Rolls back `w` LIFO on failure.
    fn try_alloc_moe_staging_on_fused(ctx: &NpuCtx, moe_sess: usize) -> Result<MoeStaging, String> {
        let mut allocated = Vec::<oxn::Buf>::with_capacity(2);
        let alloc_res = (|| -> Result<MoeStaging, String> {
            let w_target = if ctx.sessions() >= 4 {
                32 << 20
            } else {
                QWEN4_NPU_MULTI_MOE_W_BYTES
            };
            let w = ctx
                .alloc_aux_buf(moe_sess, w_target)
                .or_else(|_| ctx.alloc_aux_buf(moe_sess, QWEN4_NPU_MULTI_MOE_W_BYTES))?;
            allocated.push(w);
            let xyd = ctx.alloc_aux_buf(moe_sess, QWEN4_NPU_MULTI_MOE_XYD_BYTES)?;
            allocated.push(xyd);
            MoeStaging::fused_xyd(w, xyd)
        })();
        if alloc_res.is_err() {
            while let Some(buf) = allocated.pop() {
                let _ = ctx.free_aux_buf(buf);
            }
        }
        alloc_res
    }

    fn try_alloc_moe_staging_all(
        ctx: &NpuCtx,
        pd_usage: &PdUsage,
        moe_slab_supported: bool,
        moe_gather_rows_supported: bool,
        moe_w4a8_active: bool,
    ) -> Vec<Option<MoeStaging>> {
        let ns = ctx.sessions();
        // Per-session MoE staging tiers:
        // - `ns == 1`: separate `w=128..32 MiB`, `x=32 MiB`, `y=32 MiB`, `d=64 KiB` (`xy_half=16 MiB`).
        // - `ns == 2`: separate `w=64..16 MiB`, `x=16 MiB`, `y=16 MiB`, `d=64 KiB` (`xy_half=8 MiB`),
        //   falling back to compact fused `xyd` if slots/IOVA are tight.
        // - `ns == 4`: separate power-of-2 `w=64..16 MiB`, `x=16 MiB`, `y=16 MiB`, `d=64 KiB`
        //   (`xy_half=8 MiB` instead of `7.5 MiB` total / `3.75 MiB` per bank so waves don't shatter
        //   into 1,000+ tiny FastRPC ioctls), falling back to compact fused `xyd` if needed.
        // - `ns == 3` / other: compact fused `16 MiB w` + `16 MiB xyd` (2 FastRPC slots).
        let mut out = Vec::with_capacity(ns);
        let mut enabled_sessions = Vec::new();
        let mut total_mib = 0usize;
        let mut any_fused = false;
        let mut last_err = String::new();
        for s in 0..ns {
            // Leave room for X/Y, descriptors, attention and a lazy batch
            // command buffer under the conservative multi-session PD limit.
            let wide = pd_usage.grouped_prefill.load(Ordering::Acquire)
                && crate::qwen4_experts::moe_multiwave_enabled()
                && pd_usage.used_slots(s) + 6 <= oxn::MAX_SLOTS
                && pd_usage.reserved_bytes(s) + (112 << 20) <= 850 << 20;
            let res = match ns {
                1 => Self::try_alloc_moe_staging_on_separate(ctx, s, 128 << 20, 32 << 20, 32 << 20),
                2 => Self::try_alloc_moe_staging_on_separate(ctx, s, 64 << 20, 16 << 20, 16 << 20)
                    .or_else(|_| Self::try_alloc_moe_staging_on_fused(ctx, s)),
                3 if wide => {
                    Self::try_alloc_moe_staging_on_separate(ctx, s, 64 << 20, 16 << 20, 16 << 20)
                        .or_else(|_| Self::try_alloc_moe_staging_on_fused(ctx, s))
                }
                4 => Self::try_alloc_moe_staging_on_separate(
                    ctx,
                    s,
                    if wide { 64 << 20 } else { 32 << 20 },
                    16 << 20,
                    16 << 20,
                )
                .or_else(|_| Self::try_alloc_moe_staging_on_fused(ctx, s)),
                _ => Self::try_alloc_moe_staging_on_fused(ctx, s),
            };
            match res {
                Ok(m) => {
                    total_mib += m.backing_bytes() >> 20;
                    any_fused |= m.is_fused_xyd();
                    enabled_sessions.push(s);
                    out.push(Some(m));
                }
                Err(e) => {
                    last_err = e;
                    out.push(None);
                }
            }
        }
        if !enabled_sessions.is_empty() {
            eprintln!(
                "qwen4-npu: fused MoE FFN offload enabled (OXN_OP_MOE_FFN, sessions={:?}/{}, {} MiB staging total, fused_xyd={}, zero_copy_slab={}, gather_rows={}, w4a8_requested={})",
                enabled_sessions,
                ns,
                total_mib,
                any_fused,
                moe_slab_supported,
                moe_gather_rows_supported,
                moe_w4a8_active
            );
        } else {
            eprintln!("qwen4-npu: MoE staging alloc skipped ({last_err}); dense-only NPU");
        }
        out
    }

    #[cfg(test)]
    fn try_alloc_moe_staging(
        ctx: &NpuCtx,
        pd_usage: &PdUsage,
        moe_slab_supported: bool,
    ) -> Option<MoeStaging> {
        Self::try_alloc_moe_staging_all(ctx, pd_usage, moe_slab_supported, false, false)
            .into_iter()
            .flatten()
            .next()
    }

    fn collect_act_bufs(ctx: &NpuCtx) -> Vec<[oxn::Buf; 2]> {
        (0..ctx.sessions())
            .map(|s| {
                let a0 = ctx
                    .act_buf_info(s, 0)
                    .expect("qwen4-npu: session missing act[0]");
                let a1 = ctx
                    .act_buf_info(s, 1)
                    .expect("qwen4-npu: session missing act[1]");
                [a0, a1]
            })
            .collect()
    }

    #[expect(clippy::type_complexity)]
    fn spawn_async_worker(
        ctx: Arc<Mutex<NpuCtx>>,
        _rpc_cpu: Option<usize>,
    ) -> (
        Arc<Mutex<AsyncSlot>>,
        Arc<Condvar>,
        Arc<AtomicBool>,
        Arc<AtomicUsize>,
        std::thread::JoinHandle<()>,
    ) {
        let slot = Arc::new(Mutex::new(AsyncSlot {
            full_pass: ctx.lock().expect("new NPU context").full_pass_enabled(),
            ready_only: std::env::var("OXN_WAVE18_READY").is_ok_and(|v| v == "1"),
            ..Default::default()
        }));
        let cv = Arc::new(Condvar::new());
        let async_done = Arc::new(AtomicBool::new(true));
        let moe_ready = Arc::new(AtomicUsize::new(0));
        let slot_bg = Arc::clone(&slot);
        let cv_bg = Arc::clone(&cv);
        let done_bg = Arc::clone(&async_done);
        let moe_bg = Arc::clone(&moe_ready);
        let handle = std::thread::Builder::new()
            .name("qwen4-npu-rpc".into())
            .spawn(move || {
                #[cfg(target_os = "linux")]
                if let Some(svc_cpu) = _rpc_cpu {
                    let _ = sched::pin_current_thread(svc_cpu);
                }
                loop {
                enum Work {
                    Dense(AsyncDenseJob),
                    Moe(MoeDispatch),
                }
                let work = {
                    let mut s = slot_bg.lock().expect("qwen4-npu: async_slot poisoned");
                    while s.job.is_none() && s.moe_queue.is_empty() && !s.shutdown {
                        s = cv_bg.wait(s).expect("qwen4-npu: async_cv poisoned");
                    }
                    if s.shutdown {
                        break;
                    }
                    if let Some(job) = s.job.take() {
                        Work::Dense(job)
                    } else {
                        Work::Moe(s.moe_queue.pop_front().expect("moe_queue non-empty"))
                    }
                };
                match work {
                    Work::Dense(job) => {
                        let mut pending_q = None;
                        let res = match ctx.lock() {
                            Ok(guard) => match job {
                                AsyncDenseJob::Dense(lin, act) => guard.run(&lin, &act),
                                AsyncDenseJob::Qsa(kv, q, act) => {
                                    guard.run_siblings(&kv, &q, &act).map(|(a, b)| {
                                        pending_q = Some((q.name, b));
                                        a
                                    })
                                }
                                AsyncDenseJob::HcChain {
                                    down,
                                    up,
                                    act,
                                    t: t_rows,
                                    scale,
                                    pre_gated,
                                    out_act_dst,
                                    cross_mid_act,
                                } => {
                                    if down.session != up.session {
                                        if let Some(ref mid_act) = cross_mid_act {
                                            Self::run_hc_chain_cross_session(
                                                &guard, &down, &up, &act, t_rows, scale, mid_act,
                                            )
                                        } else {
                                            Err("qwen4-npu: cross-session hc_chain missing mid_act"
                                                .into())
                                        }
                                    } else if let Some(dst) = out_act_dst {
                                        guard.hc_chain_to_act(
                                            &down, &up, &act, scale, pre_gated, &dst,
                                        )
                                    } else if pre_gated {
                                        guard.hc_chain_pre_gated(&down, &up, &act, scale)
                                    } else {
                                        guard.run_hc_chain(&down, &up, &act, scale)
                                    }
                                }
                                AsyncDenseJob::ShexpChain {
                                    gate_up,
                                    down,
                                    act,
                                    t: t_rows,
                                    swiglu_mid_act,
                                    cross_mid_act,
                                    w8a8_swiglu,
                                } => {
                                    if gate_up.session == down.session {
                                        if w8a8_swiglu && gate_up.dense_fmt().is_w8a8() {
                                            if let Some(ref mid_act) = swiglu_mid_act {
                                                guard.run_swiglu_and_down(
                                                    &gate_up, &down, &act, mid_act,
                                                )
                                            } else if let Some(ref mid_act) = cross_mid_act {
                                                Self::run_shexp_chain_two_step(
                                                    &guard, &gate_up, &down, &act, t_rows, mid_act,
                                                    true,
                                                )
                                            } else {
                                                Err("qwen4-npu: W8A8 shexp_chain missing mid_act"
                                                    .into())
                                            }
                                        } else {
                                            guard.shexp_chain(&gate_up, &down, &act)
                                        }
                                    } else if let Some(ref mid_act) = cross_mid_act {
                                        Self::run_shexp_chain_two_step(
                                            &guard,
                                            &gate_up,
                                            &down,
                                            &act,
                                            t_rows,
                                            mid_act,
                                            w8a8_swiglu && gate_up.dense_fmt().is_w8a8(),
                                        )
                                    } else {
                                        Err("qwen4-npu: cross-session shexp_chain missing mid_act"
                                            .into())
                                    }
                                }
                            },
                            Err(_) => Err("qwen4-npu: ctx mutex poisoned".into()),
                        };
                        let mut s = slot_bg.lock().expect("qwen4-npu: async_slot poisoned");
                        s.in_flight = false;
                        s.pending_q = pending_q;
                        s.result = Some(res);
                        done_bg.store(true, Ordering::Release);
                        cv_bg.notify_all();
                    }
                    Work::Moe(job) => {
                        let res = match ctx.lock() {
                            Ok(guard) => job.run(&guard),
                            Err(_) => Err("qwen4-npu: ctx mutex poisoned".into()),
                        };
                        let mut s = slot_bg.lock().expect("qwen4-npu: async_slot poisoned");
                        s.moe_in_flight = s.moe_in_flight.saturating_sub(1);
                        let ready = job.complete(res, &mut s.moe_results);
                        moe_bg.fetch_add(ready, Ordering::Release);
                        cv_bg.notify_all();
                    }
                }
                }
            })
            .expect("qwen4-npu: failed to spawn async rpc worker");
        (slot, cv, async_done, moe_ready, handle)
    }

    /// Lock-free `Relaxed` poll indicating whether the most recently launched async dense RPC has completed.
    #[inline]
    pub fn is_async_done(&self) -> bool {
        self.async_done.load(Ordering::Relaxed)
    }

    /// Lock-free `Relaxed` count of completed HMX MoE RPC results ready to collect without blocking.
    #[inline]
    pub fn moe_results_ready(&self) -> usize {
        self.moe_ready.load(Ordering::Relaxed)
    }

    /// Cross-session 2-step HMX fallback when `hc_down` and `hc_up` landed on adjacent CDSP
    /// sessions across a multi-PD slab boundary: `lo = SiLU(scale * X * W_down^T)` on
    /// `down.session`, then `gate = lo * W_up^T` (`[t, 4 * embd]`) on `up.session` so the
    /// caller's `unpack_hc_mix_slice` completes without tripping `npu_failed`.
    fn run_hc_chain_cross_session(
        guard: &NpuCtx,
        down: &NpuLinear,
        up: &NpuLinear,
        act: &NpuAct,
        t_rows: usize,
        scale: f32,
        mid_act: &NpuAct,
    ) -> Result<NpuOut, String> {
        let m = down.o;
        let out1 = guard.run(down, act)?;
        let mut lo = vec![0.0f32; t_rows * m];
        if !Self::unpack_ptr_slice(&out1, m, t_rows, lo.as_mut_ptr(), None) {
            return Err("qwen4-npu: nonfinite cross-session hc_down output".into());
        }
        for v in &mut lo {
            let g = scale * *v;
            *v = g / (1.0 + (-g).exp());
        }
        if !Self::pack_slice(mid_act, m, t_rows, &lo, None) {
            return Err("qwen4-npu: nonfinite cross-session hc mid activation".into());
        }
        guard.run(up, mid_act)
    }

    /// Two-step HMX fallback for `shexp_chain` across a 4-PD session boundary (or when `sess.out`
    /// cannot fit `mid_act` alongside `down`'s output): `gate_up -> host SwiGLU -> down`.
    fn run_shexp_chain_two_step(
        guard: &NpuCtx,
        gate_up: &NpuLinear,
        down: &NpuLinear,
        act: &NpuAct,
        t_rows: usize,
        mid_act: &NpuAct,
        interleaved_swiglu: bool,
    ) -> Result<NpuOut, String> {
        let m = down.k;
        let out1 = guard.run(gate_up, act)?;
        let mut gu = vec![0.0f32; t_rows * (2 * m)];
        let unpacked = if interleaved_swiglu {
            Self::unpack_ptr_slice_deinterleaved_swiglu(&out1, 2 * m, t_rows, gu.as_mut_ptr(), None)
        } else {
            Self::unpack_ptr_slice(&out1, 2 * m, t_rows, gu.as_mut_ptr(), None)
        };
        if !unpacked {
            return Err("qwen4-npu: nonfinite cross-session shexp gate_up output".into());
        }
        let mut mid = vec![0.0f32; t_rows * m];
        for r in 0..t_rows {
            let src = &gu[r * 2 * m..(r + 1) * 2 * m];
            let dst = &mut mid[r * m..(r + 1) * m];
            for i in 0..m {
                let g = src[i];
                let u = src[m + i];
                dst[i] = (g / (1.0 + (-g).exp())) * u;
            }
        }
        if !Self::pack_slice(mid_act, m, t_rows, &mid, None) {
            return Err("qwen4-npu: nonfinite cross-session shexp mid activation".into());
        }
        guard.run(down, mid_act)
    }

    fn take_or_wait_async_result(
        &self,
        missing_msg: impl FnOnce() -> String,
    ) -> (Result<NpuOut, String>, u32) {
        let direct = {
            let mut s = self
                .async_slot
                .lock()
                .expect("qwen4-npu: async_slot poisoned");
            if let Some(d) = s.direct_stream.take() {
                Some(d)
            } else if let Some(res) = s.result.take() {
                return (res, 0);
            } else {
                None
            }
        };
        if let Some((sess, out)) = direct {
            let tw = std::time::Instant::now();
            let wait_res = self
                .ctx
                .lock()
                .map_err(|_| "qwen4-npu: ctx mutex poisoned".to_string())
                .and_then(|g| g.stream_wait_and_record(sess));
            let wait_us = tw.elapsed().as_micros().min(1_000_000) as u32;
            let mut s = self
                .async_slot
                .lock()
                .expect("qwen4-npu: async_slot poisoned");
            s.in_flight = false;
            self.async_done.store(true, Ordering::Release);
            self.async_cv.notify_all();
            return (wait_res.map(|_| out), wait_us);
        }
        let mut s = self
            .async_slot
            .lock()
            .expect("qwen4-npu: async_slot poisoned");
        let wait_us = if s.result.is_some() {
            0u32
        } else {
            let tw = std::time::Instant::now();
            while s.result.is_none() {
                if !s.in_flight && s.job.is_none() {
                    return (
                        Err(missing_msg()),
                        tw.elapsed().as_micros().min(1_000_000) as u32,
                    );
                }
                s = self.async_cv.wait(s).expect("qwen4-npu: async_cv poisoned");
            }
            tw.elapsed().as_micros().min(1_000_000) as u32
        };
        (s.result.take().expect("result checked Some"), wait_us)
    }

    fn drain_async(&self) {
        let direct = {
            let mut s = self
                .async_slot
                .lock()
                .expect("qwen4-npu: async_slot poisoned");
            s.direct_stream.take()
        };
        if let Some((sess, _)) = direct {
            if let Ok(guard) = self.ctx.lock() {
                let _ = guard.stream_wait_and_record(sess);
            }
            let mut s = self
                .async_slot
                .lock()
                .expect("qwen4-npu: async_slot poisoned");
            s.in_flight = false;
            self.async_cv.notify_all();
        }
        let mut s = self
            .async_slot
            .lock()
            .expect("qwen4-npu: async_slot poisoned");
        while s.in_flight || s.job.is_some() || s.moe_in_flight > 0 || !s.moe_queue.is_empty() {
            s = self.async_cv.wait(s).expect("qwen4-npu: async_cv poisoned");
        }
        s.result = None;
        s.pending_q = None;
        s.moe_results.clear();
        self.async_done.store(true, Ordering::Release);
        self.moe_ready.store(0, Ordering::Release);
    }

    #[cfg(test)]
    pub(crate) fn use_grouped_verify_for_test(&self) {
        self.pd_usage.verify_hmx_mode.store(3, Ordering::Release);
    }

    #[cfg(test)]
    pub(crate) fn use_grouped_prefill_for_test(&self) {
        self.pd_usage.grouped_prefill.store(true, Ordering::Release);
    }

    pub fn grouped_prefill(&self) -> bool {
        self.pd_usage.grouped_prefill.load(Ordering::Acquire) && self.moe_w4a8_active()
    }

    pub(crate) fn record_grouped_wave(&self) {
        self.pd_usage.grouped_waves.fetch_add(1, Ordering::Relaxed);
    }

    pub fn grouped_waves(&self) -> u64 {
        self.pd_usage.grouped_waves.load(Ordering::Relaxed)
    }

    pub(crate) fn grouped_verify(&self) -> bool {
        // A request on an older skeleton or with mirrors disabled must
        // leave the native prefill scheduler unchanged.
        self.pd_usage.verify_hmx_mode.load(Ordering::Acquire) == 3
            && self.moe_w4a8_active()
            && !self.grouped_prefill()
    }

    /// True when `OXE_QWEN4_VERIFY_HMX` enables concurrent `M=4..31` HMX+CPU verify split.
    pub fn verify_hmx_enabled(&self) -> bool {
        match self.pd_usage.verify_hmx_mode.load(Ordering::Acquire) {
            3 => self.moe_w4a8_active() && self.pd_usage.grouped_admitted.load(Ordering::Acquire),
            2 => true,
            1 => {
                self.hc_chain_supported
                    && self.pd_usage.stream_capable.load(Ordering::Acquire)
                    && !sched::calibrated_x_plus()
            }
            _ => false,
        }
    }

    /// Minimum verify width for concurrent HMX+CPU verify (`0` when disabled).
    pub fn verify_hmx_min_tokens(&self) -> usize {
        if self.verify_hmx_enabled() {
            DEFAULT_VERIFY_MIN_TOKENS
        } else {
            0
        }
    }

    /// Enter a re-entrant multi-PD Session-Window HMX Lease scope for one prefill or verify pass.
    /// Dropping the outermost [`PrefillHmxLeaseGuard`] drains async RPCs and releases any held
    /// multi-session `OXN_RES_HOLD` lock back to `OXN_RES_PEROP` (even on early return or error).
    pub fn begin_prefill_lease(&self, tokens: usize) -> PrefillHmxLeaseGuard<'_> {
        let outer = self.pd_usage.lease_depth.fetch_add(1, Ordering::AcqRel) == 0;
        let min_stream = if self.verify_hmx_enabled() {
            self.verify_hmx_min_tokens()
        } else {
            PREFILL_STREAM_MIN
        };
        if outer && tokens >= min_stream {
            self.pd_usage.stream_active.store(true, Ordering::Release);
            self.ctx
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .prefill_stream(true);
        }
        PrefillHmxLeaseGuard { npu: self }
    }

    fn end_prefill_lease(&self) {
        self.drain_async();
        if self.pd_usage.stream_active.swap(false, Ordering::AcqRel) {
            self.ctx
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .prefill_stream(false);
        }
        let _ = self.release_hmx_lease();
    }

    /// Explicitly release any multi-session `OXN_RES_HOLD` lock back to `OXN_RES_PEROP`.
    /// No-op for single-session contexts or when no session currently holds `OXN_RES_HOLD`.
    pub fn release_hmx_lease(&self) -> Result<(), String> {
        let ctx = self
            .ctx
            .lock()
            .map_err(|_| "qwen4-npu: ctx mutex poisoned")?;
        ctx.release_resmode()
    }

    /// Latch permanent CPU fallback and immediately drain + release any held multi-session
    /// `OXN_RES_HOLD` lock so a mid-prefill NPU error never leaves VTCM+HMX pinned.
    fn latch_fail_and_release(&self) -> bool {
        let first = !self.failed.swap(true, Ordering::AcqRel);
        if first {
            self.drain_async();
            let _ = self.release_hmx_lease();
            sched::forbid_fallback("Qwen4 HMX prefill failed");
        }
        first
    }

    /// Current multi-session `OXN_RES_HOLD` lease state and acquire/release counts.
    pub fn hmx_lease_stats(&self) -> HmxLeaseStats {
        HmxLeaseStats {
            active_hold_session: self.pd_usage.active_hold_session(),
            acquires: self.pd_usage.resmode_acquires.load(Ordering::Relaxed),
            releases: self.pd_usage.resmode_releases.load(Ordering::Relaxed),
            active_lease_depth: self.pd_usage.lease_depth.load(Ordering::Acquire),
        }
    }

    pub fn moe_staging(&self) -> Option<MoeStaging> {
        if self.failed.load(Ordering::Acquire) {
            return None;
        }
        self.moe.iter().copied().flatten().next()
    }

    /// Return the session-local MoE staging buffer for transformer layer `layer`, matching its
    /// contiguous CDSP dense session so dense + MoE never bounce across sessions.
    pub fn moe_staging_for_layer(&self, layer: usize) -> Option<MoeStaging> {
        if self.failed.load(Ordering::Acquire) || self.moe.is_empty() {
            return None;
        }
        let s = contiguous_layer_session(layer as i32, self.n_trunk_layers, self.moe.len());
        self.moe.get(s).copied().flatten()
    }

    /// True when the loaded accelerator skeleton supports `MOE_F_PER_EXPERT_WSLOT` (zero-copy
    /// multi-slab hot-expert weights) and MoE staging is active.
    pub fn supports_moe_ffn_slab(&self) -> bool {
        !self.failed.load(Ordering::Acquire)
            && self.moe.iter().any(Option::is_some)
            && self.moe_slab_supported
    }

    /// True when the loaded accelerator skeleton supports Wave 9 `OXN_MOE_F_GATHER_ROWS`
    /// DSP-side row-major fp16 gather and MoE staging is active.
    pub fn supports_moe_ffn_gather_rows(&self) -> bool {
        !self.failed.load(Ordering::Acquire)
            && self.moe.iter().any(Option::is_some)
            && self.moe_gather_rows_supported
    }

    /// True when the loaded accelerator skeleton advertises Wave 12 `CAP_W4A8_MOE`
    /// (`OXN_MOE_W_W4A8`, `1 << 15`) and MoE staging is active.
    pub fn supports_moe_ffn_w4a8(&self) -> bool {
        !self.failed.load(Ordering::Acquire)
            && self.moe.iter().any(Option::is_some)
            && self.moe_w4a8_supported
    }

    /// Finalize the provisional mode before publishing the expert pools. An empty
    /// mirror tier uses native MoE staging and the native strict graph schedule.
    pub(crate) fn disable_moe_w4a8(&self) {
        self.moe_w4a8_active.store(false, Ordering::Release);
    }

    /// W4A8 requested and supported at open, then restricted to usable mirrors
    /// by expert admission. The skeleton capability itself never changes.
    pub fn moe_w4a8_active(&self) -> bool {
        !self.failed.load(Ordering::Acquire)
            && self.moe.iter().any(Option::is_some)
            && self.moe_w4a8_active.load(Ordering::Acquire)
    }

    /// Stable arithmetic identity tag for Wave 12 W4A8 MoE (`"w4a8"` when active, `"strict"`
    /// otherwise), so W4A8 checkpoints never collide with strict Q4_K/LUT4/W8 checkpoints.
    pub fn moe_w4a8_identity(&self) -> &'static str {
        if self.grouped_prefill() {
            "grouped"
        } else if self.moe_w4a8_active() {
            "w4a8"
        } else {
            "strict"
        }
    }

    /// Accelerator VTCM capacity in bytes (queried from the backend at init).
    pub fn vtcm_bytes(&self) -> u32 {
        self.vtcm_bytes
    }

    /// True when the loaded accelerator skeleton supports `OXN_OP_HC_CHAIN` (in-VTCM `hc_down -> scale*SiLU -> hc_up`).
    pub fn supports_hc_chain(&self) -> bool {
        !self.failed.load(Ordering::Acquire) && self.hc_chain_supported
    }

    /// True when the loaded accelerator skeleton supports `OXN_HC_F_PRE_GATED` (in-DSP `hc_pre_gated`
    /// reduction with 4x smaller DMA output) and `OXE_NPU_HC_PRE_GATED != 0`.
    pub fn supports_hc_pre_gated(&self) -> bool {
        !self.failed.load(Ordering::Acquire) && self.hc_pre_gated_supported
    }

    /// True when the loaded accelerator skeleton supports fused shared-expert SwiGLU chaining
    /// (either `OXN_HC_F_SWIGLU` in-VTCM W8 or Wave 11B `OXN_W8A8_F_SWIGLU` via `OXN_OP_BATCH`).
    pub fn supports_hc_swiglu(&self) -> bool {
        !self.failed.load(Ordering::Acquire) && (self.hc_swiglu_supported || self.shexp_w8a8_swiglu)
    }

    /// True when the loaded accelerator skeleton supports `OXN_OP_BATCH` multi-op command lists.
    pub fn supports_batch(&self) -> bool {
        !self.failed.load(Ordering::Acquire) && self.batch_supported
    }

    /// True when the loaded accelerator skeleton supports `OXN_HC_F_OUT_ACT` activation-layout
    /// output chaining with zero CPU repack.
    pub fn supports_hc_out_act(&self) -> bool {
        !self.failed.load(Ordering::Acquire) && self.hc_out_act_supported
    }

    /// True when the loaded accelerator skeleton supports `OXN_OP_GEMM_W8A8` 45 TOPS INT8 HMX.
    pub fn supports_w8a8(&self) -> bool {
        !self.failed.load(Ordering::Acquire) && self.w8a8_supported
    }

    /// True when the loaded accelerator skeleton supports Wave 11B `OXN_CAP_W8A8_SWIGLU`.
    pub fn supports_w8a8_swiglu(&self) -> bool {
        !self.failed.load(Ordering::Acquire) && self.w8a8_swiglu_supported
    }

    /// True when Wave 11B `W8A8` INT8 HMX dense prefill is active on one or more placed linears.
    pub fn w8a8_active(&self) -> bool {
        !self.failed.load(Ordering::Acquire) && self.w8a8_active
    }

    /// True when Qwen4 shared-expert FFN uses Wave 11B fused `OXN_W8A8_F_SWIGLU -> down`.
    pub fn shexp_w8a8_swiglu_active(&self) -> bool {
        !self.failed.load(Ordering::Acquire) && self.shexp_w8a8_swiglu
    }

    /// Stable arithmetic identity for W8A8 dense prefill. Only fused SwiGLU uses the
    /// tuned Q15 sigmoid (v2). Persisted KV keys omit the DSP binary identity, so
    /// these tags must distinguish its arithmetic from the original sigmoid.
    pub fn w8a8_identity(&self) -> &'static str {
        if !self.w8a8_active() {
            return "off";
        }
        let certified = self.linears.values().any(|l| {
            l.certified_shift().is_some()
                || matches!(
                    l.dense_fmt(),
                    oxn::wfmt::DenseWFmt::W8A8 { k_blk, .. } if k_blk > 512
                )
        });
        match (
            self.w8a8_cfg.two_pass,
            self.w8a8_cfg.fwht64,
            self.shexp_w8a8_swiglu,
            certified,
        ) {
            (false, true, false, _) => "w8a8-3p",
            (false, true, true, _) => "w8a8-3p-swiglu-v2",
            (false, false, false, _) => "w8a8-3p-nofwht",
            (false, false, true, _) => "w8a8-3p-nofwht-swiglu-v2",
            (true, true, false, true) => "w8a8-2p-cert",
            (true, true, true, true) => "w8a8-2p-cert-swiglu-v2",
            (true, true, false, false) => "w8a8-2p",
            (true, true, true, false) => "w8a8-2p-swiglu-v2",
            (true, false, false, _) => "w8a8-2p-nofwht",
            (true, false, true, _) => "w8a8-2p-nofwht-swiglu-v2",
        }
    }

    /// Count of dense / `shexp_chain` launches that consumed a pre-tiled `OXN_HC_F_OUT_ACT` buffer
    /// directly with zero `pack_slice` work and zero pack barriers.
    pub fn hc_out_act_hits(&self) -> u64 {
        self.hc_out_act_hits.load(Ordering::Relaxed)
    }

    /// True when `Direct-to-NpuAct` tile fusion is enabled (`OXN_HC_F_PRE_GATED` supported and
    /// `OXE_DIRECT_NPU_ACT != 0`).
    pub fn supports_direct_act(&self) -> bool {
        !self.failed.load(Ordering::Acquire) && self.direct_act_enabled
    }

    /// Count of `hc_chain` launches that consumed a pre-packed `Direct-to-NpuAct` buffer directly
    /// with zero `pack_slice` work and zero pack barriers.
    pub fn direct_act_hits(&self) -> u64 {
        self.direct_act_hits.load(Ordering::Relaxed)
    }

    /// Current FastRPC PD reserved bytes in session 0.
    pub fn pd_reserved_bytes(&self) -> usize {
        self.pd_usage.reserved_bytes(0)
    }

    /// Current FastRPC mapped slot count in session 0 (out of `oxn::MAX_SLOTS = 32`).
    pub fn pd_used_slots(&self) -> usize {
        self.pd_usage.used_slots(0)
    }

    /// Configured per-session activation staging capacity in bytes.
    #[inline]
    pub fn max_act_bytes(&self) -> usize {
        self.act_bytes
    }

    /// Configured per-session output staging capacity in bytes.
    #[inline]
    pub fn max_out_bytes(&self) -> usize {
        self.out_bytes
    }

    /// Maximum token rows (rounded down to a multiple of 32) that fit in a single NPU staging
    /// launch for input width `k` and output width `o`.
    #[inline]
    pub fn max_rows_for_shape(&self, k: usize, o: usize) -> usize {
        let k_bytes = k.saturating_mul(2);
        let o_bytes = o.saturating_mul(2);
        if k_bytes == 0 || o_bytes == 0 {
            return 0;
        }
        let max_t_act = (self.act_bytes / k_bytes) & !31usize;
        let max_t_out = (self.out_bytes / o_bytes) & !31usize;
        max_t_act.min(max_t_out)
    }

    /// Allocate FastRPC-mapped `rpcmem` slabs for the zero-copy hot-expert tier across all layers
    /// within `HOT_TIER_PD_CAP` (3.375 GiB) and remaining FastRPC slots. Returns `Ok(Vec::new())` if
    /// the skeleton lacks `MOE_F_PER_EXPERT_WSLOT` or no hot slots fit within the PD cap.
    pub fn alloc_moe_hot_tier(
        &self,
        layer_slot_bytes: &[usize],
        max_slots_per_layer: usize,
    ) -> Result<Vec<MoeHotSlice>, String> {
        self.alloc_moe_hot_tier_with_cap(
            layer_slot_bytes,
            max_slots_per_layer,
            HOT_TIER_PD_CAP,
            MAX_HOT_SLAB_BYTES,
        )
    }

    pub(crate) fn mapped_bytes(&self) -> usize {
        (0..self.moe.len())
            .map(|s| self.pd_usage.reserved_bytes(s))
            .sum()
    }

    /// Allocate a separate mirror, leaving every native CPU slot intact. A session
    /// may run out of mappings before RAM runs out. Keep its completed layers and
    /// carry unused RAM forward to the next session, preserving original layer IDs.
    pub(crate) fn alloc_duplicate_tier(
        &self,
        eligible: &[bool],
        slot_bytes: usize,
        floor: usize,
        limit: usize,
        spare: usize,
    ) -> Result<Vec<MoeHotSlice>, String> {
        if !self.supports_moe_ffn_slab()
            || floor == 0
            || floor > limit
            || slot_bytes == 0
            || !slot_bytes.is_multiple_of(4096)
            || spare / slot_bytes < floor
        {
            return Ok(Vec::new());
        }
        let ns = self.moe.len();
        let cap = if ns > 2 { 850 << 20 } else { HOT_TIER_PD_CAP }.min(MAX_PD_BYTES);
        let slab = if ns > 2 { 32 << 20 } else { MAX_HOT_SLAB_BYTES }.min(oxn::MAX_SLOT_BYTES);
        let mut slices = vec![
            MoeHotSlice {
                slot_bytes,
                ..Default::default()
            };
            eligible.len()
        ];
        let ctx = self
            .ctx
            .lock()
            .map_err(|_| "qwen4-npu: ctx mutex poisoned")?;
        let before = self.mapped_bytes();
        let mut remaining = eligible.iter().filter(|&&v| v).count();
        for (session, staging) in self.moe.iter().enumerate() {
            let layers: Vec<_> = eligible
                .iter()
                .enumerate()
                .filter_map(|(l, &ok)| {
                    (ok && contiguous_layer_session(l as i32, self.n_trunk_layers, ns) == session)
                        .then_some(l)
                })
                .collect();
            let available = spare.saturating_sub(self.mapped_bytes().saturating_sub(before));
            let fair = (available / slot_bytes / remaining.max(1)).clamp(floor, limit);
            remaining -= layers.len();
            if staging.is_none() || layers.is_empty() {
                continue;
            }
            let budget = available.min(cap.saturating_sub(self.pd_usage.reserved_bytes(session)));
            let mappings = (oxn::MAX_SLOTS - 1).saturating_sub(self.pd_usage.used_slots(session));
            let mut chunk = slab / slot_bytes;
            let capacity = (budget / slot_bytes).min(mappings * chunk);
            let planned = layers.len().min(capacity / floor);
            if planned == 0 {
                continue;
            }
            let target = (capacity / planned).min(fair) * planned;
            let mut buffers = Vec::new();
            let mut allocated = 0;
            while buffers.len() < mappings && allocated < target {
                let count = chunk.min(target - allocated);
                match ctx.alloc_aux_buf(session, count * slot_bytes) {
                    Ok(buf) => {
                        buffers.push((buf, count * slot_bytes));
                        allocated += count;
                    }
                    Err(_) if count > 1 => chunk = count / 2,
                    Err(_) => break,
                }
            }
            // Split only whole slots. Recompute depth after an unexpected ENOMEM.
            let admitted = planned.min(allocated / floor);
            let depth = (allocated / admitted.max(1)).min(limit);
            let mut used = 0;
            let mut bi = 0;
            for &l in &layers[..admitted] {
                let mut need = depth;
                let slice = &mut slices[l];
                while need > 0 {
                    let (buf, len) = buffers[bi];
                    let count = need.min((len - used) / slot_bytes);
                    debug_assert!(count > 0 && used < oxn::MAX_SLOT_BYTES);
                    slice.chunks.push(MoeHotChunk {
                        slab_slot: buf.slot,
                        slab_off: used as u32,
                        ptr: buf.ptr.wrapping_add(used),
                        count,
                    });
                    need -= count;
                    used += count * slot_bytes;
                    if used == len {
                        bi += 1;
                        used = 0;
                    }
                }
                let first = slice.chunks[0];
                slice.slab_slot = first.slab_slot;
                slice.slab_off = first.slab_off;
                slice.ptr = first.ptr;
                slice.slots = depth;
            }
            // Only the most recently allocated buffers may be freed. Any
            // unreleased DMA is still charged via mapped_bytes().
            for &(buf, _) in buffers[bi + usize::from(used != 0)..].iter().rev() {
                if ctx.free_aux_buf(buf).is_err() {
                    break;
                }
            }
        }
        // Grouped verify is all opt-in, including the dense part of the
        // split. Do not start a lease for a machine with no usable mirrors.
        if self.grouped_verify() {
            self.pd_usage
                .grouped_admitted
                .store(slices.iter().any(|s| s.slots >= floor), Ordering::Release);
        }
        Ok(slices)
    }

    pub fn alloc_moe_hot_tier_with_cap(
        &self,
        layer_slot_bytes: &[usize],
        max_slots_per_layer: usize,
        pd_cap: usize,
        max_slab_bytes: usize,
    ) -> Result<Vec<MoeHotSlice>, String> {
        if !self.supports_moe_ffn_slab() || layer_slot_bytes.is_empty() || max_slots_per_layer == 0
        {
            return Ok(Vec::new());
        }
        let ns = self.moe.len().max(1);
        // Every session must have MoE staging so every layer's zero-copy hot-expert slab lives on
        // the SAME session that executes its MoE FFN (never referencing another PD's slot ID!).
        if !self.moe.iter().all(Option::is_some) {
            return Ok(Vec::new());
        }
        let pd_cap = pd_cap.min(MAX_PD_BYTES);
        let eff_max_slab = if ns > 2 {
            max_slab_bytes.min(32 << 20)
        } else {
            max_slab_bytes
        }
        .min(oxn::MAX_SLOT_BYTES);
        let n_layers = layer_slot_bytes.len();
        let n_trunk = self.n_trunk_layers.max(n_layers);

        let mut sess_ranges: Vec<(usize, usize)> = Vec::with_capacity(ns);
        let mut l_cur = 0usize;
        for s in 0..ns {
            let l_start = l_cur;
            while l_cur < n_layers && contiguous_layer_session(l_cur as i32, n_trunk, ns) == s {
                l_cur += 1;
            }
            sess_ranges.push((l_start, l_cur));
        }

        // Compact fast path for small models / tight unit tests (`eff_max_slab < 16 MiB` or every
        // session's maximum useful hot-tier bytes <= 32 MiB) avoids over-allocating 16/32 MiB
        // slabs while still tolerating partial ENOMEM without discarding already-mapped slabs.
        let compact_mode = eff_max_slab < (16usize << 20)
            || sess_ranges.iter().enumerate().all(|(s, &(l0, l1))| {
                if l0 >= l1 {
                    return true;
                }
                let avail_bytes = pd_cap.saturating_sub(self.pd_usage.reserved_bytes(s));
                let sum_slot: usize = layer_slot_bytes[l0..l1].iter().copied().sum();
                sum_slot
                    .saturating_mul(max_slots_per_layer)
                    .min(avail_bytes)
                    <= (32usize << 20)
            });

        let ctx = self
            .ctx
            .lock()
            .map_err(|_| "qwen4-npu: ctx mutex poisoned")?;
        let rollback_all = |sess_bufs: &mut [Vec<oxn::Buf>]| {
            for bufs in sess_bufs.iter_mut() {
                while let Some(prev) = bufs.pop() {
                    let _ = ctx.free_aux_buf(prev);
                }
            }
        };

        let mut sess_bufs: Vec<Vec<oxn::Buf>> = vec![Vec::new(); ns];
        let mut sess_lens: Vec<Vec<usize>> = vec![Vec::new(); ns];
        let mut sess_hot_n: Vec<usize> = vec![0usize; ns];

        // Zero-leak concrete power-of-2 slab probe (`32 MiB -> 16 MiB` on multi-session Purwa,
        // `eff_max_slab -> 16 MiB` on single-session) with independent per-session `hot_n[s]`
        // (no artificial global `min_s` clamp across sessions!). Each session retains all
        // succeeded slabs up to its own hardware IOVA / slot ceiling (reserving 1 slot/PD for
        // lazy `OXN_OP_BATCH`), LIFO-trims any unused trailing slabs, and LIFO-rolls back if
        // that session cannot fit even 1 slot/layer without discarding other sessions' hot tiers.
        for (s, &(l0, l1)) in sess_ranges.iter().enumerate() {
            if l0 >= l1 {
                continue;
            }
            let sess_slots = &layer_slot_bytes[l0..l1];
            let sum_slot: usize = sess_slots.iter().copied().sum();
            let max_layer_slot = sess_slots.iter().copied().max().unwrap_or(0);
            let avail_bytes = pd_cap.saturating_sub(self.pd_usage.reserved_bytes(s));
            // Reserve 1 FastRPC slot per session for lazy `OXN_OP_BATCH` command buffer.
            let avail_slots = oxn::MAX_SLOTS
                .saturating_sub(1)
                .saturating_sub(self.pd_usage.used_slots(s));
            if sum_slot == 0 || avail_slots == 0 || avail_bytes < sum_slot {
                continue;
            }

            if compact_mode {
                let (plan_hn, slabs) = plan_hot_slabs(
                    sess_slots,
                    max_slots_per_layer,
                    avail_bytes,
                    avail_slots,
                    eff_max_slab,
                );
                if plan_hn == 0 || slabs.is_empty() {
                    continue;
                }
                for &(_, _, slab_bytes) in &slabs {
                    match ctx.alloc_aux_buf(s, slab_bytes) {
                        Ok(buf) => {
                            sess_bufs[s].push(buf);
                            sess_lens[s].push(slab_bytes);
                        }
                        Err(e) => {
                            eprintln!(
                                "qwen4-npu: hot-expert slab (s={s}, {slab_bytes} B) stopped ({e}); keeping {} allocated slabs",
                                sess_bufs[s].len()
                            );
                            break;
                        }
                    }
                }
            } else {
                let min_pow2 = max_layer_slot.max(4096).next_power_of_two();
                let min_slab = (16usize << 20).max(min_pow2).min(eff_max_slab);
                let mut cur_slab = eff_max_slab.max(min_slab);
                let mut pool_bytes = 0usize;

                while sess_bufs[s].len() < avail_slots {
                    if pool_bytes.saturating_add(cur_slab) > avail_bytes {
                        if cur_slab > min_slab {
                            cur_slab = (cur_slab / 2).max(min_slab);
                            continue;
                        }
                        break;
                    }
                    if pack_hot_slots_across_bufs(sess_slots, max_slots_per_layer, &sess_lens[s]).0
                        >= max_slots_per_layer
                    {
                        break;
                    }
                    match ctx.alloc_aux_buf(s, cur_slab) {
                        Ok(buf) => {
                            sess_bufs[s].push(buf);
                            sess_lens[s].push(cur_slab);
                            pool_bytes += cur_slab;
                        }
                        Err(e) => {
                            if cur_slab > min_slab {
                                let next_slab = (cur_slab / 2).max(min_slab);
                                eprintln!(
                                    "qwen4-npu: hot-expert rpcmem slab (s={s}, {} MiB) hit PD cap ({e}); stepping down to {} MiB (keeping {} slabs)",
                                    cur_slab >> 20,
                                    next_slab >> 20,
                                    sess_bufs[s].len()
                                );
                                cur_slab = next_slab;
                                continue;
                            }
                            eprintln!(
                                "qwen4-npu: hot-expert rpcmem pool on s={s} reached PD cap at {} slabs ({} MiB) ({e})",
                                sess_bufs[s].len(),
                                pool_bytes >> 20
                            );
                            break;
                        }
                    }
                }
            }

            let (hn, _) =
                pack_hot_slots_across_bufs(sess_slots, max_slots_per_layer, &sess_lens[s]);
            if hn == 0 {
                // LIFO-rollback ONLY this session's probed slabs so other sessions keep theirs.
                while let Some(prev) = sess_bufs[s].pop() {
                    let _ = ctx.free_aux_buf(prev);
                }
                sess_lens[s].clear();
                continue;
            }
            // LIFO-trim any trailing excess slab on this session that does not increase `hn`.
            while sess_bufs[s].len() > 1 {
                let keep = sess_lens[s].len() - 1;
                if pack_hot_slots_across_bufs(sess_slots, hn, &sess_lens[s][..keep]).0 >= hn {
                    let excess = sess_bufs[s].pop().unwrap();
                    let excess_len = sess_lens[s].pop().unwrap();
                    if ctx.free_aux_buf(excess).is_err() {
                        sess_bufs[s].push(excess);
                        sess_lens[s].push(excess_len);
                        break;
                    }
                } else {
                    break;
                }
            }
            sess_hot_n[s] = hn;
        }

        if sess_hot_n.iter().all(|&hn| hn == 0) {
            rollback_all(&mut sess_bufs);
            return Ok(Vec::new());
        }

        let mut slices = Vec::with_capacity(n_layers);
        let mut total_hot_bytes = 0usize;
        let mut total_hot_slots = 0usize;
        let mut total_slabs = 0usize;
        for (s, &(l0, l1)) in sess_ranges.iter().enumerate() {
            if l0 >= l1 {
                continue;
            }
            let sess_slots = &layer_slot_bytes[l0..l1];
            let hn = sess_hot_n[s];
            if hn == 0 {
                for &slot_bytes in sess_slots {
                    slices.push(MoeHotSlice {
                        slab_slot: 0,
                        slab_off: 0,
                        ptr: std::ptr::null_mut(),
                        slots: 0,
                        slot_bytes,
                        chunks: Vec::new(),
                    });
                }
                continue;
            }
            let (fit_n, per_layer) = pack_hot_slots_across_bufs(sess_slots, hn, &sess_lens[s]);
            if fit_n != hn || per_layer.len() != l1 - l0 {
                rollback_all(&mut sess_bufs);
                return Ok(Vec::new());
            }
            for (rel_l, raw_chunks) in per_layer.into_iter().enumerate() {
                let slot_bytes = sess_slots[rel_l];
                let mut chunks = Vec::with_capacity(raw_chunks.len());
                for (bi, off, count) in raw_chunks {
                    let buf = sess_bufs[s][bi];
                    // SAFETY: `off + count * slot_bytes <= buf.len`.
                    let ptr = unsafe { buf.ptr.add(off) };
                    chunks.push(MoeHotChunk {
                        slab_slot: buf.slot,
                        slab_off: off as u32,
                        ptr,
                        count,
                    });
                }
                let first = chunks[0];
                slices.push(MoeHotSlice {
                    slab_slot: first.slab_slot,
                    slab_off: first.slab_off,
                    ptr: first.ptr,
                    slots: hn,
                    slot_bytes,
                    chunks,
                });
                total_hot_slots += hn;
            }
            total_slabs += sess_bufs[s].len();
            total_hot_bytes += sess_lens[s].iter().copied().sum::<usize>();
        }
        let max_pd = (0..ns)
            .map(|s| self.pd_usage.reserved_bytes(s))
            .max()
            .unwrap_or(0);
        let max_slots = (0..ns)
            .map(|s| self.pd_usage.used_slots(s))
            .max()
            .unwrap_or(0);
        eprintln!(
            "qwen4-npu: zero-copy hot-expert rpcmem tier enabled (per_sess={sess_hot_n:?}, {total_hot_slots} total hot slots across {n_layers} layers = {:.2} GiB in {total_slabs} slabs across {ns} sessions, max PD {:.2}/{:.2} GiB, {max_slots}/{} slots)",
            total_hot_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            max_pd as f64 / (1024.0 * 1024.0 * 1024.0),
            MAX_PD_BYTES as f64 / (1024.0 * 1024.0 * 1024.0),
            oxn::MAX_SLOTS,
        );
        Ok(slices)
    }

    #[cfg(test)]
    pub(crate) fn full_pass_enabled(&self) -> bool {
        self.async_slot
            .lock()
            .expect("qwen4-npu: async_slot poisoned")
            .full_pass
    }

    pub(crate) fn moe_pair_policy(&self) -> (bool, bool) {
        let s = self
            .async_slot
            .lock()
            .expect("qwen4-npu: async_slot poisoned");
        (s.full_pass && !s.ready_only, s.full_pass && s.ready_only)
    }

    pub fn launch_moe_ffn_on(&self, session: usize, args: oxn::MoeFfnArgs) -> Result<(), String> {
        self.launch_moe_group(session, args, None)
    }

    pub(crate) fn launch_moe_group(
        &self,
        session: usize,
        args: oxn::MoeFfnArgs,
        second: Option<oxn::MoeFfnArgs>,
    ) -> Result<(), String> {
        self.launch_moe_banks(session, args, second, None)
    }

    pub(crate) fn launch_moe_banks(
        &self,
        session: usize,
        args: oxn::MoeFfnArgs,
        second: Option<oxn::MoeFfnArgs>,
        bank: Option<usize>,
    ) -> Result<(), String> {
        if self.failed.load(Ordering::Acquire) {
            return Err("qwen4-npu: fault latched".into());
        }
        let mut s = self
            .async_slot
            .lock()
            .expect("qwen4-npu: async_slot poisoned");
        s.enqueue_moe(
            MoeDispatch {
                session,
                first: args,
                split: None,
                next_bank: second,
                next_split: None,
            },
            bank,
        );
        self.async_cv.notify_all();
        Ok(())
    }

    pub fn launch_moe_ffn(&self, args: oxn::MoeFfnArgs) -> Result<(), String> {
        let sess = self
            .moe_staging()
            .map(|m| m.x.session as usize)
            .unwrap_or(0);
        self.launch_moe_ffn_on(sess, args)
    }

    pub fn wait_moe_ffn(&self) -> Result<oxn::GemmStats, String> {
        let MoeCompletion {
            charged,
            result: res,
        } = {
            let mut s = self
                .async_slot
                .lock()
                .expect("qwen4-npu: async_slot poisoned");
            while s.moe_results.is_empty() {
                if s.moe_in_flight == 0 && s.moe_queue.is_empty() {
                    return Err("qwen4-npu: wait_moe_ffn without pending launch".into());
                }
                s = self.async_cv.wait(s).expect("qwen4-npu: async_cv poisoned");
            }
            let res = s.moe_results.pop_front().expect("moe_results non-empty");
            self.moe_ready.fetch_sub(1, Ordering::Relaxed);
            res
        };
        match res {
            Ok(st) => {
                if charged {
                    self.moe_calls.fetch_add(1, Ordering::Relaxed);
                }
                Ok(st)
            }
            Err(e) => {
                let _ = self.latch_fail_and_release();
                Err(e)
            }
        }
    }

    pub fn moe_failure_counts(&self) -> (u64, u64, u64) {
        (
            self.moe_cpu_retries.load(Ordering::Acquire),
            self.moe_wait_failures.load(Ordering::Relaxed),
            self.moe_unpack_failures.load(Ordering::Relaxed),
        )
    }

    /// Once a device wave has been recomputed on CPU, the graph no
    /// longer represents the persisted device arithmetic identity.
    pub fn check_moe_arithmetic(&self) -> Result<(), String> {
        let retries = self.moe_cpu_retries.load(Ordering::Acquire);
        if retries == 0 {
            return Ok(());
        }
        self.latch_fail_and_release();
        Err(format!(
            "qwen4-npu: rejecting mixed arithmetic, restart engine: moe_cpu_retries={retries} moe_wait_failures={} moe_unpack_failures={}",
            self.moe_wait_failures.load(Ordering::Relaxed),
            self.moe_unpack_failures.load(Ordering::Relaxed)
        ))
    }

    pub fn record_moe_experts(&self, n: u64) {
        self.moe_experts.fetch_add(n, Ordering::Relaxed);
    }

    pub fn record_moe_zero_copy_experts(&self, n: u64) {
        self.moe_zero_copy_experts.fetch_add(n, Ordering::Relaxed);
    }

    pub fn moe_calls(&self) -> u64 {
        self.moe_calls.load(Ordering::Relaxed)
    }

    pub fn moe_experts(&self) -> u64 {
        self.moe_experts.load(Ordering::Relaxed)
    }

    pub fn moe_zero_copy_experts(&self) -> u64 {
        self.moe_zero_copy_experts.load(Ordering::Relaxed)
    }

    /// True when the loaded backend advertises Wave 10B `CAP_ATTN_V2` (`ATTN_F_KV_Q8` + `D=256`).
    pub fn supports_attn_v2(&self) -> bool {
        self.qsa_attn.v2_supported
    }

    /// True when Wave 10B `D=256` QSA HMX offload is active and healthy.
    pub fn has_qsa_attn(&self) -> bool {
        self.qsa_attn.enabled
            && !self.failed.load(Ordering::Acquire)
            && self.qsa_attn.kv_bufs.iter().any(Option::is_some)
    }

    /// True when Wave 10B `D=256` QSA HMX offload is allocated and active.
    pub fn qsa_attn_active(&self) -> bool {
        self.has_qsa_attn()
    }

    /// Stable arithmetic identity tag for QSA attention (`"qsa-v2"` when Wave 10B QSA `attn_kv`
    /// is allocated & active, `"qsa-off"` otherwise), so persisted Qwen4 states never mix
    /// `OXE_NPU_ATTN=off` / Wave 9-10A fallback with Wave 10B QSA HMX attention.
    pub fn qsa_attn_identity(&self) -> &'static str {
        if self.qsa_attn_active() {
            match NPU_ATTN_OVERRIDE.get().copied() {
                Some("hybrid") => "qsa-v2-hybrid",
                Some("only") => "qsa-v2-only",
                _ => "qsa-v2",
            }
        } else {
            "qsa-off"
        }
    }

    /// Total Wave 10B `D=256` QSA `OXN_OP_ATTN` calls executed.
    pub fn attn_calls(&self) -> u64 {
        self.qsa_attn.calls.load(Ordering::Relaxed)
    }

    /// Total Wave 10B `D=256` QSA `ATTN_F_KV_Q8` calls executed.
    pub fn attn_kv_q8_calls(&self) -> u64 {
        self.qsa_attn.kv_q8_calls.load(Ordering::Relaxed)
    }

    /// Choose the best CDSP session for QSA layer `layer_il` (matching its contiguous PD to avoid
    /// cross-session `OXN_RES_HOLD` ping-pong, falling back to any session with `attn_kv`).
    fn qsa_session_for(&self, layer_il: i32) -> Option<usize> {
        let ns = self.qsa_attn.kv_bufs.len();
        if ns == 0 {
            return None;
        }
        if layer_il >= 0 {
            let s = contiguous_layer_session(layer_il, self.n_trunk_layers, ns);
            if self.qsa_attn.kv_bufs.get(s).copied().flatten().is_some() {
                return Some(s);
            }
        }
        let last = self.last_dense_session.load(Ordering::Relaxed);
        if self.qsa_attn.kv_bufs.get(last).copied().flatten().is_some() {
            return Some(last);
        }
        self.qsa_attn.kv_bufs.iter().position(Option::is_some)
    }

    /// Check whether Wave 10B `D=256` QSA HMX can serve `(layer_il, n_rows, heads, n_kvh, n_kv, kv_q8)`.
    pub fn qsa_attn_ready(
        &self,
        layer_il: i32,
        n_rows: usize,
        heads: usize,
        n_kvh: usize,
        n_kv: usize,
        kv_q8: bool,
    ) -> bool {
        if !self.has_qsa_attn()
            || !(32..=0xffff).contains(&n_rows)
            || n_kv == 0
            || n_kv > 0xffff
            || heads == 0
            || heads > 0xff
            || n_kvh == 0
            || n_kvh > 0xff
            || !heads.is_multiple_of(n_kvh)
        {
            return false;
        }
        let Some(sess) = self.qsa_session_for(layer_il) else {
            return false;
        };
        let Some(kv_buf) = self.qsa_attn.kv_bufs.get(sess).copied().flatten() else {
            return false;
        };
        let Some(out_buf) = self.pd_usage.out_buf(sess) else {
            return false;
        };
        let Some(act_pair) = self.act_bufs.get(sess) else {
            return false;
        };
        let hd = oxn::ATTN_HEAD_DIM_256 as usize;
        let q_row_bytes = heads * hd * 2;
        if act_pair[0].len < 32 * q_row_bytes || out_buf.len < 32 * q_row_bytes {
            return false;
        }
        let k_bytes = if kv_q8 {
            let stride_b = oxn::attn_kv_q8_head_stride_bytes(n_kv as u32, hd as u32) as usize;
            match n_kvh.checked_mul(stride_b) {
                Some(b) => b,
                None => return false,
            }
        } else {
            let stride_e = match n_kv.checked_mul(hd) {
                Some(e) => e,
                None => return false,
            };
            match n_kvh.checked_mul(stride_e).and_then(|e| e.checked_mul(2)) {
                Some(b) => b,
                None => return false,
            }
        };
        let v_off = (k_bytes + 127) & !127;
        v_off.saturating_add(k_bytes) <= kv_buf.len
    }

    /// Cooperative multi-thread Wave 10B `D=256` Hexagon HMX FlashAttention-2 for dense causal
    /// Qwen4 QSA prefill (`ATTN_F_KV_Q8` for `Q8_0` KV or `F16` for `F16` KV).
    ///
    /// Returns `Ok(())` on success or `Err(...)` to fall back seamlessly to CPU QSA.
    ///
    /// # Safety
    /// Pointers `q`, `k`, `v`, `out` must be valid for the strided tensor bounds described by
    /// `flash_graph.cpp`'s `qwen4_attention`, and all `nth` threads `ith in 0..nth` must invoke
    /// this function collectively with identical shape arguments.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn eval_qsa_attn_mt(
        &self,
        layer_il: i32,
        n_rows: usize,
        heads: usize,
        n_kvh: usize,
        n_kv: usize,
        q_pos0: usize,
        q_ptr: *const f32,
        q_nb1: usize,
        q_nb2: usize,
        k_ptr: *const u8,
        k_nb1: usize,
        k_nb2: usize,
        v_ptr: *const u8,
        v_nb1: usize,
        v_nb2: usize,
        out_ptr: *mut f32,
        out_nb1: usize,
        out_nb2: usize,
        scale: f32,
        kv_q8: bool,
        ith: usize,
        nth: usize,
    ) -> Result<(), String> {
        let hd = oxn::ATTN_HEAD_DIM_256 as usize;
        if !self.qsa_attn_ready(layer_il, n_rows, heads, n_kvh, n_kv, kv_q8)
            || q_pos0 + n_rows > n_kv
            || q_ptr.is_null()
            || k_ptr.is_null()
            || v_ptr.is_null()
            || out_ptr.is_null()
        {
            return Err("qwen4-npu: qsa_attn preconditions not met".into());
        }
        let sess = self
            .qsa_session_for(layer_il)
            .ok_or("qwen4-npu: no qsa session")?;
        let kv_buf = self.qsa_attn.kv_bufs[sess].ok_or("qwen4-npu: missing attn_kv")?;
        let act_buf = self.act_bufs[sess][0];
        let out_buf = self
            .pd_usage
            .out_buf(sess)
            .ok_or("qwen4-npu: missing sess.out")?;
        let gqa = heads / n_kvh;
        let q_row_bytes = heads * hd * 2;
        let q_tile_raw = (act_buf.len / q_row_bytes)
            .min(out_buf.len / q_row_bytes)
            .min(n_rows);
        let q_tile = if q_tile_raw >= 32 {
            q_tile_raw & !31
        } else {
            q_tile_raw
        };
        if q_tile == 0 {
            return Err("qwen4-npu: qsa_attn q_tile == 0".into());
        }

        // Thread 0 verifies no async dense/shexp op is currently holding `act_bufs` or `sess.out`.
        if ith == 0 {
            let busy = self
                .async_slot
                .lock()
                .map(|mut s| {
                    s.pending_q = None;
                    s.in_flight || s.job.is_some() || s.result.is_some()
                })
                .unwrap_or(true);
            self.qsa_attn.busy.store(busy, Ordering::Release);
            self.unpack_err.store(false, Ordering::Relaxed);
        }
        self.mt_bar.wait(nth);
        if self.qsa_attn.busy.load(Ordering::Acquire) {
            return Err("qwen4-npu: async dense op in flight during qsa_attn".into());
        }

        // Stage K and V ONCE into `kv_buf` across all `nth` threads!
        let (row_bytes, kv_stride_param, kv_stride_bytes, k_bytes) = if kv_q8 {
            let rb = oxn::attn_kv_q8_row_bytes(hd as u32) as usize; // 272 B for D=256
            let stride_b = oxn::attn_kv_q8_head_stride_bytes(n_kv as u32, hd as u32) as usize;
            (rb, stride_b as u32, stride_b, n_kvh * stride_b)
        } else {
            let rb = hd * 2; // 512 B for D=256
            let stride_e = n_kv * hd;
            let stride_b = stride_e * 2;
            (rb, stride_e as u32, stride_b, n_kvh * stride_b)
        };
        let v_off = (k_bytes + 127) & !127;
        if v_off + k_bytes > kv_buf.len {
            return Err("qwen4-npu: attn_kv overflow".into());
        }
        const KV_BLK: usize = 32;
        let n_kv_blk = n_kv.div_ceil(KV_BLK);
        let total_kv_units = n_kvh * n_kv_blk;
        let mut u = ith;
        while u < total_kv_units {
            let kvh = u / n_kv_blk;
            let blk = u % n_kv_blk;
            let p0 = blk * KV_BLK;
            let p1 = (p0 + KV_BLK).min(n_kv);
            let dst_k_head = kv_buf.ptr.add(kvh * kv_stride_bytes);
            let dst_v_head = kv_buf.ptr.add(v_off + kvh * kv_stride_bytes);
            for pos in p0..p1 {
                let k_src = k_ptr.add(pos * k_nb1 + kvh * k_nb2);
                let v_src = v_ptr.add(pos * v_nb1 + kvh * v_nb2);
                std::ptr::copy_nonoverlapping(k_src, dst_k_head.add(pos * row_bytes), row_bytes);
                std::ptr::copy_nonoverlapping(v_src, dst_v_head.add(pos * row_bytes), row_bytes);
            }
            u += nth;
        }

        // Tile over query rows (for n_rows <= 2048 on 16 MiB act_buf, executes in ONE ioctl!).
        let mut q0 = 0usize;
        while q0 < n_rows {
            let nq_sub = (n_rows - q0).min(q_tile);
            // Cooperative Q FP32 -> FP16 pack into `[hkv, nq_sub, gqa, D]` in `act_buf`.
            let q_dst_base = act_buf.ptr as *mut u16;
            let mut t_rel = ith;
            while t_rel < nq_sub {
                let t = q0 + t_rel;
                for kvh in 0..n_kvh {
                    for g in 0..gqa {
                        let h = kvh * gqa + g;
                        let q_src = (q_ptr as *const u8).add(t * q_nb1 + h * q_nb2) as *const f32;
                        let q_idx = ((kvh * nq_sub + t_rel) * gqa + g) * hd;
                        oxn::tiles::f32s_to_halfs(
                            std::slice::from_raw_parts(q_src, hd),
                            std::slice::from_raw_parts_mut(q_dst_base.add(q_idx), hd),
                        );
                    }
                }
                t_rel += nth;
            }
            self.mt_bar.wait(nth);

            if ith == 0 {
                if q0 == 0 {
                    oxn::cache::dcache_clean_nodsb(kv_buf.ptr, v_off + k_bytes);
                }
                oxn::cache::dcache_clean_nodsb(act_buf.ptr, nq_sub * q_row_bytes);
                oxn::cache::dcache_dsb();
                let mut flags = oxn::AttnFlags::CAUSAL;
                if kv_q8 {
                    flags |= oxn::AttnFlags::KV_Q8;
                }
                let nkv_tile = q_pos0 + q0 + nq_sub;
                let params = oxn::AttnParams {
                    q_slot: act_buf.slot,
                    q_off: 0,
                    kv_slot: kv_buf.slot,
                    k_off: 0,
                    v_off: v_off as u32,
                    o_slot: out_buf.slot,
                    o_off: 0,
                    gate_off: oxn::ATTN_GATE_NONE,
                    nq: nq_sub as u32,
                    nkv: nkv_tile as u32,
                    hq: heads as u32,
                    hkv: n_kvh as u32,
                    q_pos0: (q_pos0 + q0) as u32,
                    kv_head_stride_elems: kv_stride_param,
                    scale_f32_bits: scale.to_bits(),
                    flags,
                    head_dim: hd as u32,
                };
                let ok = match self.ctx.lock() {
                    Ok(guard) => match guard.run_attn(sess, &params) {
                        Ok(_) => {
                            oxn::cache::dcache_clean_invalidate(out_buf.ptr, nq_sub * q_row_bytes);
                            self.qsa_attn.calls.fetch_add(1, Ordering::Relaxed);
                            if kv_q8 {
                                self.qsa_attn.kv_q8_calls.fetch_add(1, Ordering::Relaxed);
                            }
                            self.last_dense_session.store(sess, Ordering::Release);
                            true
                        }
                        Err(e) => {
                            eprintln!(
                                "qwen4-npu: Wave 10B QSA OXN_OP_ATTN failed ({e}); falling back to CPU"
                            );
                            false
                        }
                    },
                    Err(_) => false,
                };
                self.qsa_attn.tile_ok.store(ok, Ordering::Release);
            }
            self.mt_bar.wait(nth);
            if !self.qsa_attn.tile_ok.load(Ordering::Acquire) {
                return Err("qwen4-npu: qsa_attn DSP call failed".into());
            }

            // Cooperative O FP16 `[nq_sub, heads, D]` -> F32 `dst[D, heads, n_rows]`.
            let o_src_base = out_buf.ptr as *const u16;
            let mut t_rel = ith;
            while t_rel < nq_sub {
                let t = q0 + t_rel;
                for h in 0..heads {
                    let src =
                        std::slice::from_raw_parts(o_src_base.add((t_rel * heads + h) * hd), hd);
                    if src.iter().any(|&bits| (bits & 0x7c00) == 0x7c00) {
                        self.unpack_err.store(true, Ordering::Release);
                        break;
                    }
                    let o_dst = (out_ptr as *mut u8).add(h * out_nb1 + t * out_nb2) as *mut f32;
                    oxn::tiles::halfs_to_f32s(src, std::slice::from_raw_parts_mut(o_dst, hd));
                }
                t_rel += nth;
            }
            self.mt_bar.wait(nth);
            if self.unpack_err.load(Ordering::Acquire) {
                return Err("qwen4-npu: qsa_attn non-finite FP16 output".into());
            }
            q0 += nq_sub;
        }
        Ok(())
    }

    /// Construct an emulated `Qwen4NpuPrefill` with MoE staging for crate-internal unit tests.
    #[cfg(test)]
    pub(crate) fn open_for_moe_test(caps: u32, staging_w_bytes: usize) -> Box<Self> {
        let pd_usage = Arc::new(PdUsage::new(1));
        let backend: Box<dyn Backend> = Box::new(BoundedBackend {
            inner: Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, caps)),
            usage: Arc::clone(&pd_usage),
        });
        let vtcm_bytes = backend.vtcm_bytes();
        let ctx = NpuCtx::new(
            backend,
            NpuConfig {
                budget_bytes: 32 << 20,
                kc_max: 0,
                ycol: true,
                pack_threads: 1,
                cpu_rows_pct: 0,
                weights: WFmt::W8,
                max_blob_bytes: 32 << 20,
                audit: false,
                act_bytes: QWEN4_NPU_ACT_BYTES,
                out_bytes: QWEN4_NPU_OUT_BYTES,
            },
        )
        .unwrap();
        let moe_slab_supported = ctx.supports_moe_ffn_slab();
        let moe_gather_rows_supported = ctx.supports_moe_ffn_gather_rows();
        let moe_w4a8_supported = ctx.supports_moe_ffn_w4a8();
        let moe_w4a8_active =
            moe_w4a8_supported && w4a8_moe_prepare_mode() != oxn::wfmt::W4a8MoeMode::Off;
        let hc_chain_supported = ctx.supports_hc_chain();
        let hc_pre_gated_supported = ctx.supports_hc_pre_gated();
        let hc_swiglu_supported = ctx.supports_hc_swiglu();
        let batch_supported = ctx.supports_batch();
        let w8a8_supported = ctx.supports_w8a8();
        let w8a8_swiglu_supported = ctx.supports_w8a8_swiglu();
        let w8a8_cfg = w8a8_prepare_config();
        let w8a8_active = false;
        let shexp_w8a8_swiglu = false;
        let hc_out_act_supported = false;
        let moe = if ctx.supports_moe_ffn() {
            Some(MoeStaging::separate(
                ctx.alloc_aux_buf(0, 16 << 20).unwrap(),
                ctx.alloc_aux_buf(0, staging_w_bytes).unwrap(),
                ctx.alloc_aux_buf(0, 16 << 20).unwrap(),
                ctx.alloc_aux_buf(0, 64 << 10).unwrap(),
            ))
        } else {
            None
        };
        let moe_w4a8_active = moe_w4a8_active && moe.is_some();
        let act_bufs = Self::collect_act_bufs(&ctx);
        let next_act_buf = (0..act_bufs.len())
            .map(|_| CacheLine(AtomicUsize::new(0)))
            .collect();
        let hc_out_buf = vec![None; act_bufs.len()];
        let stream_capable = ctx.supports_stream();
        pd_usage
            .stream_capable
            .store(stream_capable, Ordering::Release);
        let ctx = Arc::new(Mutex::new(ctx));
        let (async_slot, async_cv, async_done, moe_ready, async_thread) =
            Self::spawn_async_worker(Arc::clone(&ctx), None);
        Box::new(Self {
            ctx,
            act_bufs,
            next_act_buf,
            last_dense_session: AtomicUsize::new(0),
            direct_act_enabled: hc_pre_gated_supported,
            direct_act: DirectActSlot::default(),
            direct_act_hits: AtomicU64::new(0),
            hc_out_buf,
            hc_out_cache: [HcOutActSlot::default(), HcOutActSlot::default()],
            hc_out_pending: HcOutPending::default(),
            hc_out_act_hits: AtomicU64::new(0),
            pd_usage,
            linears: HashMap::new(),
            moe: vec![moe],
            n_trunk_layers: 1,
            act_bytes: QWEN4_NPU_ACT_BYTES,
            out_bytes: QWEN4_NPU_OUT_BYTES,
            vtcm_bytes,
            moe_slab_supported,
            moe_gather_rows_supported,
            moe_w4a8_supported,
            moe_w4a8_active: moe_w4a8_active.into(),
            hc_chain_supported,
            hc_pre_gated_supported,
            hc_swiglu_supported,
            batch_supported,
            hc_out_act_supported,
            w8a8_supported,
            w8a8_swiglu_supported,
            w8a8_active,
            w8a8_cfg,
            shexp_w8a8_swiglu,
            mt_bar: SpinBarrier::default(),
            tile_next: CacheLine(AtomicUsize::new(0)),
            mt_slot: UnsafeCell::new(MtSlot::default()),
            async_slot,
            async_cv,
            async_done,
            moe_ready,
            async_thread: Some(async_thread),
            pack_err: AtomicBool::new(false),
            unpack_err: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            calls: AtomicU64::new(0),
            rows: AtomicU64::new(0),
            moe_calls: AtomicU64::new(0),
            moe_cpu_retries: AtomicU64::new(0),
            moe_wait_failures: AtomicU64::new(0),
            moe_unpack_failures: AtomicU64::new(0),
            moe_experts: AtomicU64::new(0),
            moe_zero_copy_experts: AtomicU64::new(0),
            qsa_attn: QsaAttnState::default(),
            min_tokens: 64,
            fmt: WFmt::W8,
            placed_bytes: 0,
        })
    }

    /// Construct an emulated `Qwen4NpuPrefill` with multi-session fused `16 MiB` `x+y+d` MoE
    /// staging for crate-internal unit tests.
    #[cfg(test)]
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    pub(crate) fn open_for_fused_moe_test(caps: u32, staging_w_bytes: usize) -> Box<Self> {
        let pd_usage = Arc::new(PdUsage::new(1));
        let backend: Box<dyn Backend> = Box::new(BoundedBackend {
            inner: Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, caps)),
            usage: Arc::clone(&pd_usage),
        });
        let vtcm_bytes = backend.vtcm_bytes();
        let ctx = NpuCtx::new(
            backend,
            NpuConfig {
                budget_bytes: 32 << 20,
                kc_max: 0,
                ycol: true,
                pack_threads: 1,
                cpu_rows_pct: 0,
                weights: WFmt::W8,
                max_blob_bytes: 32 << 20,
                audit: false,
                act_bytes: QWEN4_NPU_MULTI_ACT_BYTES,
                out_bytes: QWEN4_NPU_MULTI_OUT_BYTES,
            },
        )
        .unwrap();
        let moe_slab_supported = ctx.supports_moe_ffn_slab();
        let moe_gather_rows_supported = ctx.supports_moe_ffn_gather_rows();
        let moe_w4a8_supported = ctx.supports_moe_ffn_w4a8();
        let moe_w4a8_active =
            moe_w4a8_supported && w4a8_moe_prepare_mode() != oxn::wfmt::W4a8MoeMode::Off;
        let hc_chain_supported = ctx.supports_hc_chain();
        let hc_pre_gated_supported = ctx.supports_hc_pre_gated();
        let hc_swiglu_supported = ctx.supports_hc_swiglu();
        let batch_supported = ctx.supports_batch();
        let w8a8_supported = ctx.supports_w8a8();
        let w8a8_swiglu_supported = ctx.supports_w8a8_swiglu();
        let w8a8_cfg = w8a8_prepare_config();
        let w8a8_active = false;
        let shexp_w8a8_swiglu = false;
        let hc_out_act_supported = false;
        let moe = if ctx.supports_moe_ffn() {
            let w = ctx.alloc_aux_buf(0, staging_w_bytes).unwrap();
            let xyd = ctx.alloc_aux_buf(0, QWEN4_NPU_MULTI_MOE_XYD_BYTES).unwrap();
            Some(MoeStaging::fused_xyd(w, xyd).unwrap())
        } else {
            None
        };
        let moe_w4a8_active = moe_w4a8_active && moe.is_some();
        let act_bufs = Self::collect_act_bufs(&ctx);
        let next_act_buf = (0..act_bufs.len())
            .map(|_| CacheLine(AtomicUsize::new(0)))
            .collect();
        let hc_out_buf = vec![None; act_bufs.len()];
        let stream_capable = ctx.supports_stream();
        pd_usage
            .stream_capable
            .store(stream_capable, Ordering::Release);
        let ctx = Arc::new(Mutex::new(ctx));
        let (async_slot, async_cv, async_done, moe_ready, async_thread) =
            Self::spawn_async_worker(Arc::clone(&ctx), None);
        Box::new(Self {
            ctx,
            act_bufs,
            next_act_buf,
            last_dense_session: AtomicUsize::new(0),
            direct_act_enabled: hc_pre_gated_supported,
            direct_act: DirectActSlot::default(),
            direct_act_hits: AtomicU64::new(0),
            hc_out_buf,
            hc_out_cache: [HcOutActSlot::default(), HcOutActSlot::default()],
            hc_out_pending: HcOutPending::default(),
            hc_out_act_hits: AtomicU64::new(0),
            pd_usage,
            linears: HashMap::new(),
            moe: vec![moe],
            n_trunk_layers: 1,
            act_bytes: QWEN4_NPU_MULTI_ACT_BYTES,
            out_bytes: QWEN4_NPU_MULTI_OUT_BYTES,
            vtcm_bytes,
            moe_slab_supported,
            moe_gather_rows_supported,
            moe_w4a8_supported,
            moe_w4a8_active: moe_w4a8_active.into(),
            hc_chain_supported,
            hc_pre_gated_supported,
            hc_swiglu_supported,
            batch_supported,
            hc_out_act_supported,
            w8a8_supported,
            w8a8_swiglu_supported,
            w8a8_active,
            w8a8_cfg,
            shexp_w8a8_swiglu,
            mt_bar: SpinBarrier::default(),
            tile_next: CacheLine(AtomicUsize::new(0)),
            mt_slot: UnsafeCell::new(MtSlot::default()),
            async_slot,
            async_cv,
            async_done,
            moe_ready,
            async_thread: Some(async_thread),
            pack_err: AtomicBool::new(false),
            unpack_err: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            calls: AtomicU64::new(0),
            rows: AtomicU64::new(0),
            moe_calls: AtomicU64::new(0),
            moe_cpu_retries: AtomicU64::new(0),
            moe_wait_failures: AtomicU64::new(0),
            moe_unpack_failures: AtomicU64::new(0),
            moe_experts: AtomicU64::new(0),
            moe_zero_copy_experts: AtomicU64::new(0),
            qsa_attn: QsaAttnState::default(),
            min_tokens: 64,
            fmt: WFmt::W8,
            placed_bytes: 0,
        })
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.linears.keys().map(String::as_str)
    }

    pub fn num_linears(&self) -> usize {
        self.linears.len()
    }

    pub fn calls(&self) -> u64 {
        self.calls.load(Ordering::Relaxed)
    }

    pub fn rows(&self) -> u64 {
        self.rows.load(Ordering::Relaxed)
    }

    pub fn callback() -> crate::graph::NpuMmFn {
        npu_mm_cb
    }

    pub fn hc_mix_callback() -> crate::graph::NpuHcMixFn {
        npu_hc_mix_cb
    }

    pub fn hc_chain_mix_callback() -> crate::graph::NpuHcChainFn {
        npu_hc_chain_cb
    }

    pub fn shexp_chain_callback() -> crate::graph::NpuShexpChainFn {
        npu_shexp_chain_cb
    }

    pub fn direct_act_callback() -> crate::graph::NpuDirectActFn {
        npu_direct_act_cb
    }

    /// Prepare an `OXN_HC_F_OUT_ACT` destination view inside `self.hc_out_buf[session]` for a
    /// pre-gated `hc_attn_chain` (Half 0) or `hc_ffn_chain` (Half 1), invalidating that cache slot
    /// so no stale consumer can hit it while the producer runs.
    fn prepare_hc_out_act_dst(
        &self,
        down_name: &str,
        session: usize,
        t: usize,
        embd: usize,
    ) -> Option<(usize, i32, NpuAct)> {
        if !self.hc_out_act_supported {
            return None;
        }
        let buf = self.hc_out_buf.get(session).copied().flatten()?;
        if buf.session as usize != session {
            return None;
        }
        let (slot_idx, layer_id) = hc_out_slot_for_producer(down_name)?;
        self.hc_out_cache[slot_idx].invalidate();
        let half = buf.len / 2;
        if half == 0 {
            return None;
        }
        let buf_off = (slot_idx * half) as u32;
        let lay = oxn::tiles::ActLayout::new(t, embd, embd);
        if lay.bytes() > half {
            return None;
        }
        // SAFETY: `buf` lives for the lifetime of `self.ctx`, `[buf_off .. buf_off + half)` is
        // disjoint between slot 0 and slot 1, and previous HMX ops are drained before launch.
        let dst =
            unsafe { NpuAct::from_raw_prepacked_at(buf, buf_off, session, t, embd, embd) }.ok()?;
        Some((slot_idx, layer_id, dst))
    }

    /// Look up a pre-tiled `OXN_HC_F_OUT_ACT` activation buffer produced by the matching layer's
    /// `hc_attn_chain` (slot 0) or `hc_ffn_chain` (slot 1). Returns `Some(act)` on an exact
    /// `(layer_id, x_ptr, session, t, k, kc == k)` match so the consumer skips `pack_slice`
    /// and pack barriers completely.
    fn try_match_hc_out_act(
        &self,
        consumer_name: &str,
        x_key: usize,
        session: usize,
        t: usize,
        k: usize,
        kc: usize,
    ) -> Option<NpuAct> {
        if !self.hc_out_act_supported || kc != k {
            return None;
        }
        let buf = self.hc_out_buf.get(session).copied().flatten()?;
        if buf.session as usize != session {
            return None;
        }
        let (slot_idx, layer_id) = hc_out_slot_for_consumer(consumer_name)?;
        if !self.hc_out_cache[slot_idx].matches(x_key, session, layer_id, t, k) {
            return None;
        }
        let half = buf.len / 2;
        let lay = oxn::tiles::ActLayout::new(t, k, kc);
        if half == 0 || lay.bytes() > half {
            return None;
        }
        let buf_off = (slot_idx * half) as u32;
        // SAFETY: slot `slot_idx` was written by `hc_chain_to_act` with zeroed padding tail and
        // has not been invalidated by any subsequent producer on the same slot.
        unsafe { NpuAct::from_raw_prepacked_at(buf, buf_off, session, t, k, kc) }.ok()
    }

    /// Acquire the next ping-pong activation buffer (`act[0]` / `act[1]`) without locking `self.ctx`
    /// or waiting on an in-flight HMX op, overlapping CPU FP32->FP16 tile packing with DSP execution.
    fn acquire_ping_pong_act(
        &self,
        session: usize,
        t: usize,
        k: usize,
        kc: usize,
    ) -> Result<NpuAct, String> {
        let pair = self
            .act_bufs
            .get(session)
            .ok_or_else(|| format!("qwen4-npu: invalid session {session}"))?;
        let buf_id = self.next_act_buf[session].0.fetch_xor(1, Ordering::AcqRel) & 1;
        self.direct_act.invalidate_if_buf(session, buf_id);
        self.last_dense_session.store(session, Ordering::Release);
        // SAFETY: `pair[buf_id]` is the idle opposite buffer while any in-flight op reads `buf_id ^ 1`,
        // and the backing `rpcmem` lives as long as `self.ctx`.
        unsafe { NpuAct::from_raw_zero_pad(pair[buf_id], session, t, k, kc) }
    }

    /// Consume a matched `Direct-to-NpuAct` tile buffer for `down.session`.
    /// When the producer targeted `down.session` (every intra-layer and intra-range step), this is
    /// zero-copy; at the 2-3 session boundaries per 40-layer pass, it copies the already-packed FP16
    /// tiles directly into `down.session`'s idle ping-pong buffer (skipping F32 unpack/repack and
    /// never reading unmaterialized F32 `xn`).
    fn consume_direct_act_for_session(&self, down: &NpuLinear, t: usize) -> Result<NpuAct, String> {
        if self.direct_act.overflow.load(Ordering::Acquire) != 0 {
            return Err("qwen4-npu: nonfinite or fp16-overflow activation".into());
        }
        if down.kc != down.k {
            return Err("qwen4-npu: direct_act requires unchunked kc == k".into());
        }
        let src_sess = self.direct_act.session.load(Ordering::Acquire);
        let src_buf_id = self.direct_act.buf_id.load(Ordering::Acquire) & 1;
        let src_pair = self
            .act_bufs
            .get(src_sess)
            .ok_or_else(|| format!("qwen4-npu: invalid direct_act session {src_sess}"))?;
        self.last_dense_session
            .store(down.session, Ordering::Release);
        if src_sess == down.session {
            self.next_act_buf[down.session]
                .0
                .store(src_buf_id ^ 1, Ordering::Release);
            self.direct_act_hits.fetch_add(1, Ordering::Relaxed);
            // SAFETY: producer already packed `src_pair[src_buf_id]` with zeroed padding tail.
            unsafe {
                NpuAct::from_raw_prepacked(src_pair[src_buf_id], down.session, t, down.k, down.kc)
            }
        } else {
            let dst_pair = self
                .act_bufs
                .get(down.session)
                .ok_or_else(|| format!("qwen4-npu: invalid session {}", down.session))?;
            let dst_buf_id = self.next_act_buf[down.session]
                .0
                .fetch_xor(1, Ordering::AcqRel)
                & 1;
            let src_buf = src_pair[src_buf_id];
            let dst_buf = dst_pair[dst_buf_id];
            // SAFETY: `dst_buf` is on `down.session` (distinct from `src_sess`) and idle;
            // we fill all `act.lay.bytes()` from `src_buf` before returning.
            let act =
                unsafe { NpuAct::from_raw_prepacked(dst_buf, down.session, t, down.k, down.kc)? };
            let nbytes = act.lay.bytes();
            if nbytes > src_buf.len || nbytes > dst_buf.len {
                return Err("qwen4-npu: direct_act cross-session copy exceeds buffer".into());
            }
            // SAFETY: `src_buf` and `dst_buf` belong to different sessions (non-overlapping).
            unsafe {
                std::ptr::copy_nonoverlapping(src_buf.ptr, dst_buf.ptr, nbytes);
            }
            self.direct_act_hits.fetch_add(1, Ordering::Relaxed);
            Ok(act)
        }
    }

    /// Cooperative acquire of the free ping-pong `act[sess][next_buf]` pointer for `Direct-to-NpuAct`
    /// fused producers (`fg_hc_post_norm_inject_op` / `fg_hc_post_ffn_norm_inject_op`).
    /// Zeroes any trailing partial 32-token tile on `ith == 0` when `t % 32 != 0`, then releases
    /// `(act_ptr, overflow_ptr)` to all `nth` threads via `self.mt_bar`.
    #[expect(clippy::manual_is_multiple_of)]
    pub fn acquire_direct_act_mt(
        &self,
        xn_key: usize,
        t: usize,
        k: usize,
        ith: usize,
        nth: usize,
    ) -> Option<(*mut u16, *mut u8)> {
        if !self.direct_act_enabled
            || self.failed.load(Ordering::Acquire)
            || t == 0
            || k == 0
            || k % 32 != 0
            || self.act_bufs.is_empty()
        {
            return None;
        }
        if ith == 0 {
            let sess = self
                .last_dense_session
                .load(Ordering::Acquire)
                .min(self.act_bufs.len() - 1);
            let buf_id = self.next_act_buf[sess].0.load(Ordering::Acquire) & 1;
            let buf = self.act_bufs[sess][buf_id];
            // SAFETY: `act[sess][buf_id]` is idle (the in-flight HMX op on `sess`, if any, reads `buf_id ^ 1`).
            match unsafe { NpuAct::from_raw_zero_pad(buf, sess, t, k, k) } {
                Ok(act) => {
                    self.direct_act.xn_key.store(xn_key, Ordering::Relaxed);
                    self.direct_act.session.store(sess, Ordering::Relaxed);
                    self.direct_act.buf_id.store(buf_id, Ordering::Relaxed);
                    self.direct_act.t.store(t, Ordering::Relaxed);
                    self.direct_act.k.store(k, Ordering::Relaxed);
                    self.direct_act
                        .ptr
                        .store(act.as_mut_ptr() as usize, Ordering::Relaxed);
                    self.direct_act.overflow.store(0, Ordering::Relaxed);
                    self.direct_act.valid.store(true, Ordering::Release);
                }
                Err(_) => {
                    self.direct_act.ptr.store(0, Ordering::Relaxed);
                    self.direct_act.valid.store(false, Ordering::Release);
                }
            }
        }
        if nth > 1 {
            self.mt_bar.wait(nth);
        }
        if !self.direct_act.valid.load(Ordering::Acquire) {
            return None;
        }
        let ptr = self.direct_act.ptr.load(Ordering::Acquire);
        if ptr == 0 {
            return None;
        }
        let ov = (&self.direct_act.overflow as *const AtomicU8) as *mut u8;
        Some((ptr as *mut u16, ov))
    }

    /// Error-path recovery: unpack a `Direct-to-NpuAct` tile buffer back into row-major F32 `dst`
    /// if a direct-packed `hc_chain` fails at runtime and needs CPU fallback.
    ///
    /// # Safety
    /// All workers must join with the same live tile and destination.
    /// Worker zero requires exclusive access to t*k initialized f32 values
    /// at dst through the recovery barrier.
    pub unsafe fn unpack_direct_act_mt(
        &self,
        xn_key: usize,
        t: usize,
        k: usize,
        dst: *mut f32,
        ith: usize,
        nth: usize,
    ) -> bool {
        let Some(len) = t
            .checked_mul(k)
            .filter(|&n| n <= isize::MAX as usize / size_of::<f32>())
        else {
            return false;
        };
        if dst.is_null()
            || self.act_bufs.is_empty()
            || self.direct_act.xn_key.load(Ordering::Acquire) != xn_key
            || self.direct_act.t.load(Ordering::Relaxed) != t
            || self.direct_act.k.load(Ordering::Relaxed) != k
        {
            return false;
        }
        if ith == 0 {
            let sess = self.direct_act.session.load(Ordering::Acquire);
            let buf_id = self.direct_act.buf_id.load(Ordering::Acquire) & 1;
            if let Some(pair) = self.act_bufs.get(sess) {
                let buf = pair[buf_id];
                if let Ok(act) = unsafe { NpuAct::from_raw_prepacked(buf, sess, t, k, k) } {
                    let slice = unsafe { std::slice::from_raw_parts_mut(dst, len) };
                    unsafe { act.unpack_to_f32(t, slice) };
                }
            }
        }
        if nth > 1 {
            self.mt_bar.wait(nth);
        }
        true
    }

    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    // Keep the exact reciprocal and split ln(2) literals used by the NEON range reduction.
    #[allow(clippy::approx_constant)]
    #[allow(clippy::excessive_precision)]
    unsafe fn neon_sigmoid_f32x4(
        x: core::arch::aarch64::float32x4_t,
    ) -> core::arch::aarch64::float32x4_t {
        use core::arch::aarch64::*;
        let one = vdupq_n_f32(1.0);
        let z = vminq_f32(
            vmaxq_f32(vnegq_f32(x), vdupq_n_f32(-80.0)),
            vdupq_n_f32(80.0),
        );
        let n = vrndnq_f32(vmulq_f32(z, vdupq_n_f32(1.4426950408889634)));
        // Cody-Waite LN2_HI (0x3f317200) must stay truncated to pair with LN2_LO below.
        let r = vfmsq_f32(
            vfmsq_f32(z, n, vdupq_n_f32(0.693145751953125)),
            n,
            vdupq_n_f32(1.428606765330187e-6),
        );
        let mut p = vdupq_n_f32(1.0 / 120.0);
        p = vfmaq_f32(vdupq_n_f32(1.0 / 24.0), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.0 / 6.0), p, r);
        p = vfmaq_f32(vdupq_n_f32(0.5), p, r);
        p = vfmaq_f32(one, p, r);
        p = vfmaq_f32(one, p, r);
        let ni = vcvtq_s32_f32(n);
        let pow2n = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(ni, vdupq_n_s32(127))));
        let d = vfmaq_f32(one, p, pow2n);
        let mut inv = vrecpeq_f32(d);
        inv = vmulq_f32(inv, vrecpsq_f32(d, inv));
        inv = vmulq_f32(inv, vrecpsq_f32(d, inv));
        inv
    }

    #[inline(always)]
    #[expect(clippy::too_many_arguments)]
    unsafe fn fuse_hc4_strip(
        x0: *const f32,
        x1: *const f32,
        x2: *const f32,
        x3: *const f32,
        g0: *const f32,
        g1: *const f32,
        g2: *const f32,
        g3: *const f32,
        dst: *mut f32,
        len: usize,
    ) {
        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::*;
            let vinv = vdupq_n_f32(0.25);
            let mut i = 0usize;
            while i + 4 <= len {
                let mut acc = vmulq_f32(
                    vld1q_f32(x0.add(i)),
                    Self::neon_sigmoid_f32x4(vld1q_f32(g0.add(i))),
                );
                acc = vfmaq_f32(
                    acc,
                    vld1q_f32(x1.add(i)),
                    Self::neon_sigmoid_f32x4(vld1q_f32(g1.add(i))),
                );
                acc = vfmaq_f32(
                    acc,
                    vld1q_f32(x2.add(i)),
                    Self::neon_sigmoid_f32x4(vld1q_f32(g2.add(i))),
                );
                acc = vfmaq_f32(
                    acc,
                    vld1q_f32(x3.add(i)),
                    Self::neon_sigmoid_f32x4(vld1q_f32(g3.add(i))),
                );
                vst1q_f32(dst.add(i), vmulq_f32(acc, vinv));
                i += 4;
            }
            while i < len {
                let s0 = 1.0f32 / (1.0f32 + (-*g0.add(i)).exp());
                let s1 = 1.0f32 / (1.0f32 + (-*g1.add(i)).exp());
                let s2 = 1.0f32 / (1.0f32 + (-*g2.add(i)).exp());
                let s3 = 1.0f32 / (1.0f32 + (-*g3.add(i)).exp());
                *dst.add(i) = 0.25f32
                    * (*x0.add(i) * s0 + *x1.add(i) * s1 + *x2.add(i) * s2 + *x3.add(i) * s3);
                i += 1;
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            for i in 0..len {
                let s0 = 1.0f32 / (1.0f32 + (-*g0.add(i)).exp());
                let s1 = 1.0f32 / (1.0f32 + (-*g1.add(i)).exp());
                let s2 = 1.0f32 / (1.0f32 + (-*g2.add(i)).exp());
                let s3 = 1.0f32 / (1.0f32 + (-*g3.add(i)).exp());
                *dst.add(i) = 0.25f32
                    * (*x0.add(i) * s0 + *x1.add(i) * s1 + *x2.add(i) * s2 + *x3.add(i) * s3);
            }
        }
    }

    /// Fused L1-hot unpack of `NpuOut` (`[4 * embd, t]`) directly into
    /// `mixed[d, tok] = 0.25 * sum_{s=0..4} xn[d, s, tok] * sigmoid(gate[s * embd + d, tok])`.
    /// Unpacks 4 × 32×32 tiles (16 KiB total) inside L1 cache so the 16 MiB `gate` tensor
    /// is never materialized in DRAM. Uses dynamic atomic tile work-stealing when `next` is `Some`.
    #[expect(clippy::manual_is_multiple_of)]
    fn unpack_hc_mix_slice(
        out: &NpuOut,
        embd: usize,
        t: usize,
        xn: *const f32,
        mixed: *mut f32,
        next: Option<&AtomicUsize>,
    ) -> bool {
        if embd == 0 || embd % 32 != 0 {
            return false;
        }
        let n_full = t / 32;
        let tail_start = n_full * 32;
        let tail_n = t - tail_start;
        let total = n_full + tail_n;
        let mut g0 = [0.0f32; 32 * 32];
        let mut g1 = [0.0f32; 32 * 32];
        let mut g2 = [0.0f32; 32 * 32];
        let mut g3 = [0.0f32; 32 * 32];
        let mut r0 = [0.0f32; 32];
        let mut r1 = [0.0f32; 32];
        let mut r2 = [0.0f32; 32];
        let mut r3 = [0.0f32; 32];
        let mut seq = 0usize;
        loop {
            let idx = match next {
                Some(a) => a.fetch_add(1, Ordering::Relaxed),
                None => {
                    let i = seq;
                    seq += 1;
                    i
                }
            };
            if idx >= total {
                break;
            }
            if idx < n_full {
                let rt = idx;
                let tok_base = rt * 32;
                let mut d0 = 0usize;
                while d0 < embd {
                    // SAFETY: `out` is valid between barriers; `rt` tiles are claimed exclusively.
                    let ok = unsafe {
                        out.tile_rows_checked(rt, d0, 32, &mut g0)
                            && out.tile_rows_checked(rt, embd + d0, 32, &mut g1)
                            && out.tile_rows_checked(rt, 2 * embd + d0, 32, &mut g2)
                            && out.tile_rows_checked(rt, 3 * embd + d0, 32, &mut g3)
                    };
                    if !ok {
                        return false;
                    }
                    for r in 0..32 {
                        let tok = tok_base + r;
                        let roff = r * 32;
                        // SAFETY: disjoint token rows `tok` across threads; `xn` is `[4 * embd, t]`, `mixed` is `[embd, t]`.
                        unsafe {
                            let xb = xn.add(tok * 4 * embd + d0);
                            Self::fuse_hc4_strip(
                                xb,
                                xb.add(embd),
                                xb.add(2 * embd),
                                xb.add(3 * embd),
                                g0.as_ptr().add(roff),
                                g1.as_ptr().add(roff),
                                g2.as_ptr().add(roff),
                                g3.as_ptr().add(roff),
                                mixed.add(tok * embd + d0),
                                32,
                            );
                        }
                    }
                    d0 += 32;
                }
            } else {
                let row = tail_start + (idx - n_full);
                let mut d0 = 0usize;
                while d0 < embd {
                    // SAFETY: `out` is valid between barriers; tail rows are claimed exclusively.
                    let ok = unsafe {
                        out.row_checked(row, d0, &mut r0)
                            && out.row_checked(row, embd + d0, &mut r1)
                            && out.row_checked(row, 2 * embd + d0, &mut r2)
                            && out.row_checked(row, 3 * embd + d0, &mut r3)
                    };
                    if !ok {
                        return false;
                    }
                    // SAFETY: disjoint tail rows across threads.
                    unsafe {
                        let xb = xn.add(row * 4 * embd + d0);
                        Self::fuse_hc4_strip(
                            xb,
                            xb.add(embd),
                            xb.add(2 * embd),
                            xb.add(3 * embd),
                            r0.as_ptr(),
                            r1.as_ptr(),
                            r2.as_ptr(),
                            r3.as_ptr(),
                            mixed.add(row * embd + d0),
                            32,
                        );
                    }
                    d0 += 32;
                }
            }
        }
        true
    }

    fn pack_slice(act: &NpuAct, k: usize, t: usize, x: &[f32], next: Option<&AtomicUsize>) -> bool {
        let n_full = t / 32;
        let tail_start = n_full * 32;
        let tail_n = t - tail_start;
        let total = n_full + tail_n;
        let mut seq = 0usize;
        loop {
            let idx = match next {
                Some(a) => a.fetch_add(1, Ordering::Relaxed),
                None => {
                    let i = seq;
                    seq += 1;
                    i
                }
            };
            if idx >= total {
                break;
            }
            if idx < n_full {
                let rt = idx;
                let sl = &x[rt * 32 * k..(rt + 1) * 32 * k];
                // SAFETY: disjoint 32-token row tiles in `act`.
                if !unsafe { act.put_tile_rows_checked(rt, 0, k, sl) } {
                    return false;
                }
            } else {
                let row = tail_start + (idx - n_full);
                let sl = &x[row * k..(row + 1) * k];
                // SAFETY: padding tokens were zeroed by `ctx.act_zero_pad`; row is disjoint per thread.
                if !unsafe { act.put_checked(row, 0, sl) } {
                    return false;
                }
            }
        }
        true
    }

    fn unpack_ptr_slice(
        out: &NpuOut,
        o: usize,
        t: usize,
        y: *mut f32,
        next: Option<&AtomicUsize>,
    ) -> bool {
        let n_full = t / 32;
        let tail_start = n_full * 32;
        let tail_n = t - tail_start;
        let total = n_full + tail_n;
        let mut seq = 0usize;
        loop {
            let idx = match next {
                Some(a) => a.fetch_add(1, Ordering::Relaxed),
                None => {
                    let i = seq;
                    seq += 1;
                    i
                }
            };
            if idx >= total {
                break;
            }
            if idx < n_full {
                let rt = idx;
                // SAFETY: disjoint 32-token row ranges across threads; `out` is valid between barriers.
                let dst = unsafe { std::slice::from_raw_parts_mut(y.add(rt * 32 * o), 32 * o) };
                if !unsafe { out.tile_rows_checked(rt, 0, o, dst) } {
                    return false;
                }
            } else {
                let row = tail_start + (idx - n_full);
                // SAFETY: disjoint tail rows across threads.
                let dst = unsafe { std::slice::from_raw_parts_mut(y.add(row * o), o) };
                if !unsafe { out.row_checked(row, 0, dst) } {
                    return false;
                }
            }
        }
        true
    }

    #[inline]
    fn is_interleaved_shexp_gu(&self, name: &str) -> bool {
        self.shexp_w8a8_swiglu
            && name.ends_with(".ffn_gate_up_shexp.fused")
            && self
                .linears
                .get(name)
                .is_some_and(|l| l.dense_fmt().is_w8a8())
    }

    fn unpack_ptr_slice_deinterleaved_swiglu(
        out: &NpuOut,
        o: usize,
        t: usize,
        y: *mut f32,
        next: Option<&AtomicUsize>,
    ) -> bool {
        if !o.is_multiple_of(64) {
            return Self::unpack_ptr_slice(out, o, t, y, next);
        }
        let m = o / 2;
        let n_pairs = m / 32;
        let n_full = t / 32;
        let tail_start = n_full * 32;
        let tail_n = t - tail_start;
        let total = n_full + tail_n;
        let mut tile_tmp = Vec::<f32>::new();
        let mut row_tmp = Vec::<f32>::new();
        let mut seq = 0usize;
        loop {
            let idx = match next {
                Some(a) => a.fetch_add(1, Ordering::Relaxed),
                None => {
                    let i = seq;
                    seq += 1;
                    i
                }
            };
            if idx >= total {
                break;
            }
            if idx < n_full {
                let rt = idx;
                if tile_tmp.len() != 32 * o {
                    tile_tmp.resize(32 * o, 0.0);
                }
                if !unsafe { out.tile_rows_checked(rt, 0, o, &mut tile_tmp) } {
                    return false;
                }
                // SAFETY: disjoint 32-token row ranges across threads; `out` is valid between barriers.
                let dst = unsafe { std::slice::from_raw_parts_mut(y.add(rt * 32 * o), 32 * o) };
                for r in 0..32 {
                    let srow = &tile_tmp[r * o..(r + 1) * o];
                    let drow = &mut dst[r * o..(r + 1) * o];
                    for j in 0..n_pairs {
                        let g0 = j * 32;
                        let s0 = (2 * j) * 32;
                        drow[g0..g0 + 32].copy_from_slice(&srow[s0..s0 + 32]);
                        drow[m + g0..m + g0 + 32].copy_from_slice(&srow[s0 + 32..s0 + 64]);
                    }
                }
            } else {
                let row = tail_start + (idx - n_full);
                if row_tmp.len() != o {
                    row_tmp.resize(o, 0.0);
                }
                if !unsafe { out.row_checked(row, 0, &mut row_tmp) } {
                    return false;
                }
                // SAFETY: disjoint tail rows across threads.
                let drow = unsafe { std::slice::from_raw_parts_mut(y.add(row * o), o) };
                for j in 0..n_pairs {
                    let g0 = j * 32;
                    let s0 = (2 * j) * 32;
                    drow[g0..g0 + 32].copy_from_slice(&row_tmp[s0..s0 + 32]);
                    drow[m + g0..m + g0 + 32].copy_from_slice(&row_tmp[s0 + 32..s0 + 64]);
                }
            }
        }
        true
    }

    fn prepare_shexp_w8a8_mid_act(
        &self,
        gate_up: &NpuLinear,
        down: &NpuLinear,
        t: usize,
    ) -> Option<NpuAct> {
        if !self.shexp_w8a8_swiglu
            || !self.batch_supported
            || !self.w8a8_swiglu_supported
            || gate_up.session != down.session
            || !gate_up.dense_fmt().is_w8a8()
            || gate_up.k != gate_up.kc
            || gate_up.o != 2 * down.k
            || !gate_up.o.is_multiple_of(64)
            || down.kc == 0
            || !down.k.is_multiple_of(down.kc)
        {
            return None;
        }
        let nchunks = down.k / down.kc;
        let chunk_nt = ((2 * down.kc) / 32) as u32;
        for c in 0..nchunks {
            let ot_start = (c as u32) * chunk_nt;
            if !gate_up
                .blobs
                .iter()
                .any(|b| b.chunk == 0 && b.ot0 == ot_start && b.nt == chunk_nt)
            {
                return None;
            }
        }
        let out_buf = self.pd_usage.out_buf(down.session)?;
        let t_pad = (t + 31) & !31usize;
        let out_bytes = t_pad
            .checked_mul(down.o)?
            .checked_mul(2)?
            .checked_mul(nchunks)?;
        let mid_off = (out_bytes + 127) & !127usize;
        let mid_bytes = t_pad.checked_mul(down.k)?.checked_mul(2)?;
        if mid_off.checked_add(mid_bytes)? > out_buf.len {
            return None;
        }
        // SAFETY: `mid_off` is 128-byte aligned and `mid_off + mid_bytes <= out_buf.len`,
        // strictly past `down`'s output region inside `sess.out`.
        unsafe {
            NpuAct::from_raw_prepacked_at(out_buf, mid_off as u32, down.session, t, down.k, down.kc)
                .ok()
        }
    }

    fn eval(
        &self,
        name: &str,
        k: usize,
        o: usize,
        t: usize,
        x: &[f32],
        y: &mut [f32],
    ) -> Result<(), String> {
        if self.failed.load(Ordering::Acquire) {
            return Err("qwen4-npu: fault latched".into());
        }
        let Some(lin) = self.linears.get(name) else {
            return Err(format!("qwen4-npu: unplaced tensor {name}"));
        };
        if lin.k != k || lin.o != o || x.len() != t * k || y.len() != t * o {
            return Err(format!(
                "qwen4-npu: shape mismatch for {name} (got {k}x{o}x{t}, placed {}x{})",
                lin.k, lin.o
            ));
        }
        let t_pad = (t + 31) & !31usize;
        if t_pad.saturating_mul(k).saturating_mul(2) > self.act_bytes
            || t_pad.saturating_mul(o).saturating_mul(2) > self.out_bytes
        {
            let max_r = self.max_rows_for_shape(k, o);
            if max_r > 0 && t > max_r {
                let mut off = 0usize;
                while off < t {
                    let ch = (t - off).min(max_r);
                    self.eval(
                        name,
                        k,
                        o,
                        ch,
                        &x[off * k..(off + ch) * k],
                        &mut y[off * o..(off + ch) * o],
                    )?;
                    off += ch;
                }
                return Ok(());
            }
        }
        let act = if let Some(cached) =
            self.try_match_hc_out_act(name, x.as_ptr() as usize, lin.session, t, lin.k, lin.kc)
        {
            self.last_dense_session
                .store(lin.session, Ordering::Release);
            self.hc_out_act_hits.fetch_add(1, Ordering::Relaxed);
            cached
        } else {
            let act = self.acquire_ping_pong_act(lin.session, t, lin.k, lin.kc)?;
            if !Self::pack_slice(&act, k, t, x, None) {
                return Err("qwen4-npu: nonfinite or fp16-overflow activation".into());
            }
            act
        };
        self.drain_async();
        let ctx = self.ctx.lock().map_err(|_| "qwen4-npu: mutex poisoned")?;
        let out = ctx.run(lin, &act)?;
        let unpacked = if self.is_interleaved_shexp_gu(name) {
            Self::unpack_ptr_slice_deinterleaved_swiglu(&out, o, t, y.as_mut_ptr(), None)
        } else {
            Self::unpack_ptr_slice(&out, o, t, y.as_mut_ptr(), None)
        };
        if !unpacked {
            return Err("qwen4-npu: nonfinite output".into());
        }
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.rows.fetch_add(t as u64, Ordering::Relaxed);
        Ok(())
    }

    /// Cooperative zero-spawn multi-thread NPU eval driven by ggml's `nth` worker threads
    /// synchronized with a lock-free cache-line-padded `SpinBarrier` (eliminating 4x Mutex/Condvar
    /// futex cycles per NPU call). Workers yield during thread 0's `ctx.run` to avoid DRAM contention.
    #[expect(clippy::too_many_arguments)]
    fn eval_mt(
        &self,
        name: &str,
        k: usize,
        o: usize,
        t: usize,
        x: &[f32],
        y: *mut f32,
        ith: usize,
        nth: usize,
    ) -> Result<(), String> {
        if nth <= 1 {
            // SAFETY: single thread owns full `y` slice of length `t * o`.
            let ys = unsafe { std::slice::from_raw_parts_mut(y, t * o) };
            return self.eval(name, k, o, t, x, ys);
        }
        let t_pad = (t + 31) & !31usize;
        if t_pad.saturating_mul(k).saturating_mul(2) > self.act_bytes
            || t_pad.saturating_mul(o).saturating_mul(2) > self.out_bytes
        {
            let max_r = self.max_rows_for_shape(k, o);
            if max_r > 0 && t > max_r && x.len() == t * k {
                let mut off = 0usize;
                while off < t {
                    let ch = (t - off).min(max_r);
                    // SAFETY: `y` has `t * o` floats; chunks are disjoint and barrier-synchronized.
                    let y_ch = unsafe { y.add(off * o) };
                    self.eval_mt(name, k, o, ch, &x[off * k..(off + ch) * k], y_ch, ith, nth)?;
                    off += ch;
                }
                return Ok(());
            }
        }

        // Check for a zero-repack `OXN_HC_F_OUT_ACT` cache hit (argument-invariant across all threads).
        let cached_act = self.linears.get(name).and_then(|lin| {
            self.try_match_hc_out_act(name, x.as_ptr() as usize, lin.session, t, k, lin.kc)
        });
        let hc_cache_hit = cached_act.is_some();

        // Phase 0 -> 1: Thread 0 validates shape and acquires free ping-pong `act[next_buf]`
        // WITHOUT locking `self.ctx` or draining any in-flight HMX op.
        let mut ctx_guard = None;
        let mut lin_opt: Option<&NpuLinear> = None;
        if ith == 0 {
            self.pack_err.store(false, Ordering::Relaxed);
            self.unpack_err.store(false, Ordering::Relaxed);
            self.tile_next.0.store(0, Ordering::Relaxed);
            let setup: Result<(&NpuLinear, NpuAct), String> = (|| {
                if self.failed.load(Ordering::Acquire) {
                    return Err("qwen4-npu: fault latched".into());
                }
                let lin = self
                    .linears
                    .get(name)
                    .ok_or_else(|| format!("qwen4-npu: unplaced tensor {name}"))?;
                if lin.k != k || lin.o != o || x.len() != t * k {
                    return Err(format!(
                        "qwen4-npu: shape mismatch for {name} (got {k}x{o}x{t}, placed {}x{})",
                        lin.k, lin.o
                    ));
                }
                let act = if let Some(cached) = cached_act {
                    self.last_dense_session
                        .store(lin.session, Ordering::Release);
                    self.hc_out_act_hits.fetch_add(1, Ordering::Relaxed);
                    cached
                } else {
                    self.acquire_ping_pong_act(lin.session, t, lin.k, lin.kc)?
                };
                Ok((lin, act))
            })();
            // SAFETY: only `ith == 0` mutates `mt_slot` before the barrier.
            let st = unsafe { &mut *self.mt_slot.get() };
            match setup {
                Ok((lin, act)) => {
                    lin_opt = Some(lin);
                    st.ok = true;
                    st.act = Some(act);
                    st.out = None;
                    st.err = None;
                }
                Err(e) => {
                    st.ok = false;
                    st.act = None;
                    st.out = None;
                    st.err = Some(e);
                }
            }
        }
        self.mt_bar.wait(nth);

        // Phase 1: Parallel activation pack across all `nth` threads (skipped on `HC_F_OUT_ACT` hit).
        let (ok_pack, act_opt) = {
            // SAFETY: read-only access between barriers.
            let st = unsafe { &*self.mt_slot.get() };
            (st.ok, st.act)
        };
        if ok_pack && !hc_cache_hit {
            if let Some(act) = act_opt {
                if !Self::pack_slice(&act, k, t, x, Some(&self.tile_next.0)) {
                    self.pack_err.store(true, Ordering::Release);
                }
            }
        }
        if !hc_cache_hit {
            self.mt_bar.wait(nth);
        }

        // Phase 1 -> 2: Thread 0 drains any previous HMX op, locks `ctx`, and runs Hexagon HMX
        // while workers wait (futex-sleeping cleanly).
        if ith == 0 {
            self.tile_next.0.store(0, Ordering::Relaxed);
            let run_res: Result<Option<NpuOut>, String> = if !ok_pack {
                Ok(None)
            } else if self.pack_err.load(Ordering::Acquire) {
                Err("qwen4-npu: nonfinite or fp16-overflow activation".into())
            } else {
                self.drain_async();
                let guard = self.ctx.lock().map_err(|_| "qwen4-npu: mutex poisoned")?;
                let lin = lin_opt.expect("lin present when ok");
                let act = act_opt.expect("act present when ok");
                let out = guard.run(lin, &act).map(Some);
                ctx_guard = Some(guard);
                out
            };
            // SAFETY: only `ith == 0` mutates `mt_slot` before the barrier.
            let st = unsafe { &mut *self.mt_slot.get() };
            match run_res {
                Ok(Some(out)) => {
                    st.out = Some(out);
                }
                Ok(None) => {}
                Err(e) => {
                    st.ok = false;
                    st.out = None;
                    st.err = Some(e);
                }
            }
        }
        self.mt_bar.wait_yield(nth);

        // Phase 2: Parallel output unpack across all `nth` threads with dynamic atomic tile stealing.
        let (ok_unpack, out_opt) = {
            // SAFETY: read-only access between barriers.
            let st = unsafe { &*self.mt_slot.get() };
            (st.ok, st.out)
        };
        if ok_unpack {
            if let Some(out) = out_opt {
                let unpacked = if self.is_interleaved_shexp_gu(name) {
                    Self::unpack_ptr_slice_deinterleaved_swiglu(
                        &out,
                        o,
                        t,
                        y,
                        Some(&self.tile_next.0),
                    )
                } else {
                    Self::unpack_ptr_slice(&out, o, t, y, Some(&self.tile_next.0))
                };
                if !unpacked {
                    self.unpack_err.store(true, Ordering::Release);
                }
            }
        }
        self.mt_bar.wait(nth);

        let unpack_failed = self.unpack_err.load(Ordering::Acquire);
        if ith == 0 {
            drop(ctx_guard);
        }
        if ok_unpack && !unpack_failed {
            if ith == 0 {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.rows.fetch_add(t as u64, Ordering::Relaxed);
            }
            return Ok(());
        }
        if ith == 0 {
            if unpack_failed {
                Err("qwen4-npu: nonfinite output".into())
            } else {
                // SAFETY: only `ith == 0` reads `st.err` here; workers exited without touching `mt_slot`.
                let st = unsafe { &*self.mt_slot.get() };
                Err(st
                    .err
                    .clone()
                    .unwrap_or_else(|| "qwen4-npu: eval failed".into()))
            }
        } else {
            Err("qwen4-npu: eval failed".into())
        }
    }

    /// Cooperative async launch: all `nth` ggml threads pack `x -> NpuAct` in parallel, then thread 0
    /// hands `(lin, act)` to the persistent `qwen4-npu-rpc` worker thread and returns immediately so
    /// all `nth` CPU cores can run independent CPU graph ops in true hardware parallel with Hexagon HMX.
    #[expect(clippy::too_many_arguments)]
    fn launch_mt(
        &self,
        name: &str,
        k: usize,
        o: usize,
        t: usize,
        x: &[f32],
        ith: usize,
        nth: usize,
    ) -> Result<(), String> {
        // Zero-repack fast path: if the matching layer's `hc_attn_chain` already wrote FP16
        // `[rt][ot]` tiles into `hc_out_buf` via `OXN_HC_F_OUT_ACT`, skip `pack_slice` and all
        // pack barriers completely (`0` barriers, `0` CPU repack).
        if let Some(lin) = self.linears.get(name) {
            if let Some(cached_act) =
                self.try_match_hc_out_act(name, x.as_ptr() as usize, lin.session, t, k, lin.kc)
            {
                if ith == 0 {
                    if self.failed.load(Ordering::Acquire) {
                        return Err("qwen4-npu: fault latched".into());
                    }
                    if lin.k != k || lin.o != o || x.len() != t * k {
                        return Err(format!(
                            "qwen4-npu: shape mismatch for {name} (got {k}x{o}x{t}, placed {}x{})",
                            lin.k, lin.o
                        ));
                    }
                    self.last_dense_session
                        .store(lin.session, Ordering::Release);
                    self.hc_out_act_hits.fetch_add(1, Ordering::Relaxed);
                    // Only the exact HC cache hit above can consume this one-shot
                    // view. All other dense launches drain it before reusing sess.out.
                    if name.ends_with(".attn_q.weight") {
                        let mut s = self
                            .async_slot
                            .lock()
                            .expect("qwen4-npu: async_slot poisoned");
                        if let Some((key, out)) = s.pending_q.take() {
                            if key == name && s.result.is_none() && !s.in_flight {
                                s.result = Some(Ok(out));
                                self.async_done.store(true, Ordering::Release);
                                return Ok(());
                            }
                        }
                    }
                    self.drain_async();
                    let mut s = self
                        .async_slot
                        .lock()
                        .expect("qwen4-npu: async_slot poisoned");
                    s.result = None;
                    s.in_flight = true;
                    let sibling = name
                        .strip_suffix(".attn_kv_index_qk.fused")
                        .filter(|_| s.full_pass)
                        .and_then(|prefix| self.linears.get(&format!("{prefix}.attn_q.weight")))
                        .filter(|q| {
                            q.session == lin.session
                                && q.k == k
                                && q.kc == k
                                && q.blobs.len() + lin.blobs.len() <= oxn::FULL_PASS_MAX
                                && o.checked_add(q.o)
                                    .and_then(|cols| cols.checked_mul(cached_act.lay.t_pad))
                                    .and_then(|n| n.checked_mul(2))
                                    .is_some_and(|bytes| bytes <= self.out_bytes)
                        });
                    s.job = Some(if let Some(q) = sibling {
                        AsyncDenseJob::Qsa(lin.clone(), q.clone(), cached_act)
                    } else {
                        AsyncDenseJob::Dense(lin.clone(), cached_act)
                    });
                    self.async_done.store(false, Ordering::Release);
                    self.async_cv.notify_all();
                }
                return Ok(());
            }
        }
        if nth <= 1 {
            if self.failed.load(Ordering::Acquire) {
                return Err("qwen4-npu: fault latched".into());
            }
            let Some(lin) = self.linears.get(name) else {
                return Err(format!("qwen4-npu: unplaced tensor {name}"));
            };
            if lin.k != k || lin.o != o || x.len() != t * k {
                return Err(format!(
                    "qwen4-npu: shape mismatch for {name} (got {k}x{o}x{t}, placed {}x{})",
                    lin.k, lin.o
                ));
            }
            let act = self.acquire_ping_pong_act(lin.session, t, lin.k, lin.kc)?;
            if !Self::pack_slice(&act, k, t, x, None) {
                return Err("qwen4-npu: nonfinite or fp16-overflow activation".into());
            }
            self.drain_async();
            let mut s = self
                .async_slot
                .lock()
                .expect("qwen4-npu: async_slot poisoned");
            s.result = None;
            s.in_flight = true;
            s.job = Some(AsyncDenseJob::Dense(lin.clone(), act));
            self.async_done.store(false, Ordering::Release);
            self.async_cv.notify_all();
            return Ok(());
        }

        let mut lin_opt: Option<&NpuLinear> = None;
        if ith == 0 {
            self.pack_err.store(false, Ordering::Relaxed);
            self.tile_next.0.store(0, Ordering::Relaxed);
            let setup: Result<(&NpuLinear, NpuAct), String> = (|| {
                if self.failed.load(Ordering::Acquire) {
                    return Err("qwen4-npu: fault latched".into());
                }
                let lin = self
                    .linears
                    .get(name)
                    .ok_or_else(|| format!("qwen4-npu: unplaced tensor {name}"))?;
                if lin.k != k || lin.o != o || x.len() != t * k {
                    return Err(format!(
                        "qwen4-npu: shape mismatch for {name} (got {k}x{o}x{t}, placed {}x{})",
                        lin.k, lin.o
                    ));
                }
                let act = self.acquire_ping_pong_act(lin.session, t, lin.k, lin.kc)?;
                Ok((lin, act))
            })();
            // SAFETY: only `ith == 0` mutates `mt_slot` before the barrier.
            let st = unsafe { &mut *self.mt_slot.get() };
            match setup {
                Ok((lin, act)) => {
                    lin_opt = Some(lin);
                    st.ok = true;
                    st.act = Some(act);
                    st.err = None;
                }
                Err(e) => {
                    st.ok = false;
                    st.act = None;
                    st.err = Some(e);
                }
            }
        }
        self.mt_bar.wait(nth);

        let (ok_pack, act_opt) = {
            let st = unsafe { &*self.mt_slot.get() };
            (st.ok, st.act)
        };
        if ok_pack {
            if let Some(act) = act_opt {
                if !Self::pack_slice(&act, k, t, x, Some(&self.tile_next.0)) {
                    self.pack_err.store(true, Ordering::Release);
                }
            }
        }
        self.mt_bar.wait(nth);

        let pack_failed = self.pack_err.load(Ordering::Acquire);
        if ok_pack && !pack_failed {
            if ith == 0 {
                let lin = lin_opt.expect("lin present when ok").clone();
                let act = act_opt.expect("act present when ok");
                self.drain_async();
                let mut s = self
                    .async_slot
                    .lock()
                    .expect("qwen4-npu: async_slot poisoned");
                s.result = None;
                s.in_flight = true;
                s.job = Some(AsyncDenseJob::Dense(lin, act));
                self.async_done.store(false, Ordering::Release);
                self.async_cv.notify_all();
            }
            return Ok(());
        }
        if ith == 0 {
            if pack_failed {
                Err("qwen4-npu: nonfinite or fp16-overflow activation".into())
            } else {
                let st = unsafe { &*self.mt_slot.get() };
                Err(st
                    .err
                    .clone()
                    .unwrap_or_else(|| "qwen4-npu: launch failed".into()))
            }
        } else {
            Err("qwen4-npu: launch failed".into())
        }
    }

    /// Cooperative async wait: thread 0 awaits the in-flight Hexagon HMX result from `launch_mt`,
    /// then all `nth` ggml threads unpack `NpuOut -> y` in parallel.
    /// Returns exact pure-wait microseconds on `ith == 0` (`0` if HMX finished before CPU arrived).
    fn wait_mt(
        &self,
        name: &str,
        o: usize,
        t: usize,
        y: *mut f32,
        ith: usize,
        nth: usize,
    ) -> Result<c_int, String> {
        if nth <= 1 {
            let (run_res, wait_us) = self.take_or_wait_async_result(|| {
                format!("qwen4-npu: wait({name}, o={o}, t={t}) without pending launch")
            });
            let out = run_res?;
            let unpacked = if self.is_interleaved_shexp_gu(name) {
                Self::unpack_ptr_slice_deinterleaved_swiglu(&out, o, t, y, None)
            } else {
                Self::unpack_ptr_slice(&out, o, t, y, None)
            };
            if !unpacked {
                return Err("qwen4-npu: nonfinite output".into());
            }
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.rows.fetch_add(t as u64, Ordering::Relaxed);
            return Ok(wait_us as c_int);
        }

        let mut wait_us: u32 = 0;
        if ith == 0 {
            self.unpack_err.store(false, Ordering::Relaxed);
            self.tile_next.0.store(0, Ordering::Relaxed);
            let (run_res, w_us) = self.take_or_wait_async_result(|| {
                format!("qwen4-npu: wait({name}, o={o}, t={t}) without pending launch")
            });
            wait_us = w_us;
            // SAFETY: only `ith == 0` mutates `mt_slot` before the barrier.
            let st = unsafe { &mut *self.mt_slot.get() };
            match run_res {
                Ok(out) => {
                    st.ok = true;
                    st.out = Some(out);
                    st.err = None;
                }
                Err(e) => {
                    st.ok = false;
                    st.out = None;
                    st.err = Some(e);
                }
            }
        }
        self.mt_bar.wait_yield(nth);

        let (ok_unpack, out_opt) = {
            let st = unsafe { &*self.mt_slot.get() };
            (st.ok, st.out)
        };
        if ok_unpack {
            if let Some(out) = out_opt {
                let unpacked = if self.is_interleaved_shexp_gu(name) {
                    Self::unpack_ptr_slice_deinterleaved_swiglu(
                        &out,
                        o,
                        t,
                        y,
                        Some(&self.tile_next.0),
                    )
                } else {
                    Self::unpack_ptr_slice(&out, o, t, y, Some(&self.tile_next.0))
                };
                if !unpacked {
                    self.unpack_err.store(true, Ordering::Release);
                }
            }
        }
        self.mt_bar.wait(nth);

        let unpack_failed = self.unpack_err.load(Ordering::Acquire);
        if ok_unpack && !unpack_failed {
            if ith == 0 {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.rows.fetch_add(t as u64, Ordering::Relaxed);
            }
            return Ok(if ith == 0 { wait_us as c_int } else { 0 });
        }
        if ith == 0 {
            if unpack_failed {
                Err("qwen4-npu: nonfinite output".into())
            } else {
                let st = unsafe { &*self.mt_slot.get() };
                Err(st
                    .err
                    .clone()
                    .unwrap_or_else(|| "qwen4-npu: wait failed".into()))
            }
        } else {
            Err("qwen4-npu: wait failed".into())
        }
    }

    /// Synchronous fused `hc_up` + `hc_pre_gated` across `nth` threads without materializing `gate`.
    #[allow(clippy::too_many_arguments)]
    fn eval_hc_mix_mt(
        &self,
        name: &str,
        k: usize,
        embd: usize,
        t: usize,
        lo: &[f32],
        xn: *const f32,
        mixed: *mut f32,
        ith: usize,
        nth: usize,
    ) -> Result<(), String> {
        let o = 4 * embd;
        let t_pad = (t + 31) & !31usize;
        if t_pad.saturating_mul(k).saturating_mul(2) > self.act_bytes
            || t_pad.saturating_mul(o).saturating_mul(2) > self.out_bytes
        {
            let max_r = self.max_rows_for_shape(k, o);
            if max_r > 0 && t > max_r && lo.len() == t * k {
                let mut off = 0usize;
                while off < t {
                    let ch = (t - off).min(max_r);
                    // SAFETY: `xn` has `t * 4 * embd` and `mixed` has `t * embd` floats.
                    unsafe {
                        self.eval_hc_mix_mt(
                            name,
                            k,
                            embd,
                            ch,
                            &lo[off * k..(off + ch) * k],
                            xn.add(off * o),
                            mixed.add(off * embd),
                            ith,
                            nth,
                        )?;
                    }
                    off += ch;
                }
                return Ok(());
            }
        }
        if nth <= 1 {
            if self.failed.load(Ordering::Acquire) {
                return Err("qwen4-npu: fault latched".into());
            }
            let Some(lin) = self.linears.get(name) else {
                return Err(format!("qwen4-npu: unplaced tensor {name}"));
            };
            if lin.k != k || lin.o != o || lo.len() != t * k {
                return Err(format!(
                    "qwen4-npu: shape mismatch for {name} (got {k}x{o}x{t}, placed {}x{})",
                    lin.k, lin.o
                ));
            }
            let act = self.acquire_ping_pong_act(lin.session, t, lin.k, lin.kc)?;
            if !Self::pack_slice(&act, k, t, lo, None) {
                return Err("qwen4-npu: nonfinite or fp16-overflow activation".into());
            }
            self.drain_async();
            let ctx = self.ctx.lock().map_err(|_| "qwen4-npu: mutex poisoned")?;
            let out = ctx.run(lin, &act)?;
            if !Self::unpack_hc_mix_slice(&out, embd, t, xn, mixed, None) {
                return Err("qwen4-npu: nonfinite output".into());
            }
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.rows.fetch_add(t as u64, Ordering::Relaxed);
            return Ok(());
        }

        let mut ctx_guard = None;
        let mut lin_opt: Option<&NpuLinear> = None;
        if ith == 0 {
            self.pack_err.store(false, Ordering::Relaxed);
            self.unpack_err.store(false, Ordering::Relaxed);
            self.tile_next.0.store(0, Ordering::Relaxed);
            let setup: Result<(&NpuLinear, NpuAct), String> = (|| {
                if self.failed.load(Ordering::Acquire) {
                    return Err("qwen4-npu: fault latched".into());
                }
                let lin = self
                    .linears
                    .get(name)
                    .ok_or_else(|| format!("qwen4-npu: unplaced tensor {name}"))?;
                if lin.k != k || lin.o != o || lo.len() != t * k {
                    return Err(format!(
                        "qwen4-npu: shape mismatch for {name} (got {k}x{o}x{t}, placed {}x{})",
                        lin.k, lin.o
                    ));
                }
                let act = self.acquire_ping_pong_act(lin.session, t, lin.k, lin.kc)?;
                Ok((lin, act))
            })();
            // SAFETY: only `ith == 0` mutates `mt_slot` before the barrier.
            let st = unsafe { &mut *self.mt_slot.get() };
            match setup {
                Ok((lin, act)) => {
                    lin_opt = Some(lin);
                    st.ok = true;
                    st.act = Some(act);
                    st.out = None;
                    st.err = None;
                }
                Err(e) => {
                    st.ok = false;
                    st.act = None;
                    st.out = None;
                    st.err = Some(e);
                }
            }
        }
        self.mt_bar.wait(nth);

        let (ok_pack, act_opt) = {
            let st = unsafe { &*self.mt_slot.get() };
            (st.ok, st.act)
        };
        if ok_pack {
            if let Some(act) = act_opt {
                if !Self::pack_slice(&act, k, t, lo, Some(&self.tile_next.0)) {
                    self.pack_err.store(true, Ordering::Release);
                }
            }
        }
        self.mt_bar.wait(nth);

        if ith == 0 {
            self.tile_next.0.store(0, Ordering::Relaxed);
            let run_res: Result<Option<NpuOut>, String> = if !ok_pack {
                Ok(None)
            } else if self.pack_err.load(Ordering::Acquire) {
                Err("qwen4-npu: nonfinite or fp16-overflow activation".into())
            } else {
                self.drain_async();
                let guard = self.ctx.lock().map_err(|_| "qwen4-npu: mutex poisoned")?;
                let lin = lin_opt.expect("lin present when ok");
                let act = act_opt.expect("act present when ok");
                let out = guard.run(lin, &act).map(Some);
                ctx_guard = Some(guard);
                out
            };
            let st = unsafe { &mut *self.mt_slot.get() };
            match run_res {
                Ok(Some(out)) => {
                    st.out = Some(out);
                }
                Ok(None) => {}
                Err(e) => {
                    st.ok = false;
                    st.out = None;
                    st.err = Some(e);
                }
            }
        }
        self.mt_bar.wait_yield(nth);

        let (ok_unpack, out_opt) = {
            let st = unsafe { &*self.mt_slot.get() };
            (st.ok, st.out)
        };
        if ok_unpack {
            if let Some(out) = out_opt {
                if !Self::unpack_hc_mix_slice(&out, embd, t, xn, mixed, Some(&self.tile_next.0)) {
                    self.unpack_err.store(true, Ordering::Release);
                }
            }
        }
        self.mt_bar.wait(nth);

        let unpack_failed = self.unpack_err.load(Ordering::Acquire);
        if ith == 0 {
            drop(ctx_guard);
        }
        if ok_unpack && !unpack_failed {
            if ith == 0 {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.rows.fetch_add(t as u64, Ordering::Relaxed);
            }
            return Ok(());
        }
        if ith == 0 {
            if unpack_failed {
                Err("qwen4-npu: nonfinite output".into())
            } else {
                let st = unsafe { &*self.mt_slot.get() };
                Err(st
                    .err
                    .clone()
                    .unwrap_or_else(|| "qwen4-npu: eval_hc_mix failed".into()))
            }
        } else {
            Err("qwen4-npu: eval_hc_mix failed".into())
        }
    }

    /// Cooperative async wait + fused `hc_pre_gated` unpack: awaits the in-flight Hexagon HMX
    /// `hc_up` result and unpacks directly into `mixed` inside L1 without materializing `gate`.
    /// Returns exact pure-wait microseconds on `ith == 0`.
    fn wait_hc_mix_mt(
        &self,
        embd: usize,
        t: usize,
        xn: *const f32,
        mixed: *mut f32,
        ith: usize,
        nth: usize,
    ) -> Result<c_int, String> {
        if nth <= 1 {
            self.direct_act.invalidate_if_key(xn as usize);
            let (run_res, wait_us) = self.take_or_wait_async_result(|| {
                "qwen4-npu: wait_hc_mix without pending launch".into()
            });
            let out = run_res?;
            let ok = if out.lay.o == embd {
                Self::unpack_ptr_slice(&out, embd, t, mixed, None)
            } else {
                Self::unpack_hc_mix_slice(&out, embd, t, xn, mixed, None)
            };
            if !ok {
                self.hc_out_pending.active.store(false, Ordering::Release);
                return Err("qwen4-npu: nonfinite output".into());
            }
            if self.hc_out_pending.active.swap(false, Ordering::AcqRel) {
                let slot_idx = self.hc_out_pending.slot_idx.load(Ordering::Relaxed);
                let sess = self.hc_out_pending.session.load(Ordering::Relaxed);
                let layer_id = self.hc_out_pending.layer_id.load(Ordering::Relaxed);
                let pt = self.hc_out_pending.t.load(Ordering::Relaxed);
                let pk = self.hc_out_pending.k.load(Ordering::Relaxed);
                if slot_idx < 2 && pt == t && pk == embd {
                    self.hc_out_cache[slot_idx].publish(mixed as usize, sess, layer_id, t, embd);
                }
            }
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.rows.fetch_add(t as u64, Ordering::Relaxed);
            return Ok(wait_us as c_int);
        }

        let mut wait_us: u32 = 0;
        if ith == 0 {
            self.direct_act.invalidate_if_key(xn as usize);
            self.unpack_err.store(false, Ordering::Relaxed);
            self.tile_next.0.store(0, Ordering::Relaxed);
            let (run_res, w_us) = self.take_or_wait_async_result(|| {
                "qwen4-npu: wait_hc_mix without pending launch".into()
            });
            wait_us = w_us;
            let st = unsafe { &mut *self.mt_slot.get() };
            match run_res {
                Ok(out) => {
                    st.ok = true;
                    st.out = Some(out);
                    st.err = None;
                }
                Err(e) => {
                    st.ok = false;
                    st.out = None;
                    st.err = Some(e);
                }
            }
        }
        self.mt_bar.wait_yield(nth);

        let (ok_unpack, out_opt) = {
            let st = unsafe { &*self.mt_slot.get() };
            (st.ok, st.out)
        };
        if ok_unpack {
            if let Some(out) = out_opt {
                let ok = if out.lay.o == embd {
                    Self::unpack_ptr_slice(&out, embd, t, mixed, Some(&self.tile_next.0))
                } else {
                    Self::unpack_hc_mix_slice(&out, embd, t, xn, mixed, Some(&self.tile_next.0))
                };
                if !ok {
                    self.unpack_err.store(true, Ordering::Release);
                }
            }
        }
        self.mt_bar.wait(nth);

        let unpack_failed = self.unpack_err.load(Ordering::Acquire);
        if ok_unpack && !unpack_failed {
            if ith == 0 {
                if self.hc_out_pending.active.swap(false, Ordering::AcqRel) {
                    let slot_idx = self.hc_out_pending.slot_idx.load(Ordering::Relaxed);
                    let sess = self.hc_out_pending.session.load(Ordering::Relaxed);
                    let layer_id = self.hc_out_pending.layer_id.load(Ordering::Relaxed);
                    let pt = self.hc_out_pending.t.load(Ordering::Relaxed);
                    let pk = self.hc_out_pending.k.load(Ordering::Relaxed);
                    if slot_idx < 2 && pt == t && pk == embd {
                        self.hc_out_cache[slot_idx].publish(
                            mixed as usize,
                            sess,
                            layer_id,
                            t,
                            embd,
                        );
                    }
                }
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.rows.fetch_add(t as u64, Ordering::Relaxed);
            }
            return Ok(if ith == 0 { wait_us as c_int } else { 0 });
        }
        if ith == 0 {
            self.hc_out_pending.active.store(false, Ordering::Release);
            if unpack_failed {
                Err("qwen4-npu: nonfinite output".into())
            } else {
                let st = unsafe { &*self.mt_slot.get() };
                Err(st
                    .err
                    .clone()
                    .unwrap_or_else(|| "qwen4-npu: wait_hc_mix failed".into()))
            }
        } else {
            Err("qwen4-npu: wait_hc_mix failed".into())
        }
    }

    /// Synchronous fused in-VTCM `hc_down -> scale*SiLU -> hc_up` + L1-hot `hc_pre_gated` unpack.
    #[allow(clippy::too_many_arguments)]
    #[expect(clippy::manual_is_multiple_of)]
    fn eval_hc_chain_mix_mt(
        &self,
        down_name: &str,
        up_name: &str,
        k: usize,
        m: usize,
        embd: usize,
        t: usize,
        scale: f32,
        xn: &[f32],
        mixed: *mut f32,
        ith: usize,
        nth: usize,
    ) -> Result<(), String> {
        let o = 4 * embd;
        let use_pre_gated = self.hc_pre_gated_supported && k == o && o % 128 == 0;
        let o_out = if use_pre_gated { embd } else { o };
        let t_pad = (t + 31) & !31usize;
        if t_pad.saturating_mul(k).saturating_mul(2) > self.act_bytes
            || t_pad.saturating_mul(o_out).saturating_mul(2) > self.out_bytes
        {
            let max_r = self.max_rows_for_shape(k, o_out);
            if max_r > 0 && t > max_r && xn.len() == t * k {
                let mut off = 0usize;
                while off < t {
                    let ch = (t - off).min(max_r);
                    // SAFETY: `mixed` has `t * embd` floats; chunks are barrier-synchronized.
                    unsafe {
                        self.eval_hc_chain_mix_mt(
                            down_name,
                            up_name,
                            k,
                            m,
                            embd,
                            ch,
                            scale,
                            &xn[off * k..(off + ch) * k],
                            mixed.add(off * embd),
                            ith,
                            nth,
                        )?;
                    }
                    off += ch;
                }
                return Ok(());
            }
        }
        let xn_key = xn.as_ptr() as usize;
        let direct_hit = self.direct_act.matches(xn_key, t, k);
        if nth <= 1 {
            if self.failed.load(Ordering::Acquire) {
                return Err("qwen4-npu: fault latched".into());
            }
            let Some(down) = self.linears.get(down_name) else {
                return Err(format!("qwen4-npu: unplaced tensor {down_name}"));
            };
            let Some(up) = self.linears.get(up_name) else {
                return Err(format!("qwen4-npu: unplaced tensor {up_name}"));
            };
            if down.k != k || down.o != m || up.k != m || up.o != o || xn.len() != t * k {
                return Err(format!(
                    "qwen4-npu: hc_chain shape mismatch for {down_name}/{up_name}"
                ));
            }
            let act = if direct_hit {
                let act = self.consume_direct_act_for_session(down, t)?;
                self.direct_act.invalidate();
                act
            } else {
                let act = self.acquire_ping_pong_act(down.session, t, down.k, down.kc)?;
                if !Self::pack_slice(&act, k, t, xn, None) {
                    return Err("qwen4-npu: nonfinite or fp16-overflow activation".into());
                }
                act
            };
            self.drain_async();
            let same_sess = down.session == up.session;
            let cross_mid_act = if !same_sess {
                Some(self.acquire_ping_pong_act(up.session, t, up.k, up.kc)?)
            } else {
                None
            };
            let out_act_info = if use_pre_gated && same_sess {
                self.prepare_hc_out_act_dst(down_name, down.session, t, embd)
            } else {
                None
            };
            let ctx = self.ctx.lock().map_err(|_| "qwen4-npu: mutex poisoned")?;
            let out = if let Some(ref mid_act) = cross_mid_act {
                Self::run_hc_chain_cross_session(&ctx, down, up, &act, t, scale, mid_act)?
            } else if let Some((_, _, ref dst)) = out_act_info {
                ctx.hc_chain_to_act(down, up, &act, scale, true, dst)?
            } else if use_pre_gated {
                ctx.hc_chain_pre_gated(down, up, &act, scale)?
            } else {
                ctx.run_hc_chain(down, up, &act, scale)?
            };
            let ok = if out.lay.o == embd {
                Self::unpack_ptr_slice(&out, embd, t, mixed, None)
            } else {
                Self::unpack_hc_mix_slice(&out, embd, t, xn.as_ptr(), mixed, None)
            };
            if !ok {
                return Err("qwen4-npu: nonfinite output".into());
            }
            if let Some((slot_idx, layer_id, _)) = out_act_info {
                self.hc_out_cache[slot_idx].publish(
                    mixed as usize,
                    down.session,
                    layer_id,
                    t,
                    embd,
                );
            }
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.rows.fetch_add(t as u64, Ordering::Relaxed);
            return Ok(());
        }

        let mut ctx_guard = None;
        let mut pair_opt: Option<(&NpuLinear, &NpuLinear)> = None;
        let mut out_act_meta: Option<(usize, usize, i32)> = None;
        if ith == 0 {
            self.pack_err.store(false, Ordering::Relaxed);
            self.unpack_err.store(false, Ordering::Relaxed);
            self.tile_next.0.store(0, Ordering::Relaxed);
            let setup: Result<(&NpuLinear, &NpuLinear, NpuAct), String> = (|| {
                if self.failed.load(Ordering::Acquire) {
                    return Err("qwen4-npu: fault latched".into());
                }
                let down = self
                    .linears
                    .get(down_name)
                    .ok_or_else(|| format!("qwen4-npu: unplaced tensor {down_name}"))?;
                let up = self
                    .linears
                    .get(up_name)
                    .ok_or_else(|| format!("qwen4-npu: unplaced tensor {up_name}"))?;
                if down.k != k || down.o != m || up.k != m || up.o != o || xn.len() != t * k {
                    return Err(format!(
                        "qwen4-npu: hc_chain shape mismatch for {down_name}/{up_name}"
                    ));
                }
                let act = if direct_hit {
                    self.consume_direct_act_for_session(down, t)?
                } else {
                    self.acquire_ping_pong_act(down.session, t, down.k, down.kc)?
                };
                Ok((down, up, act))
            })();
            // SAFETY: only `ith == 0` mutates `mt_slot` before the barrier.
            let st = unsafe { &mut *self.mt_slot.get() };
            match setup {
                Ok((down, up, act)) => {
                    pair_opt = Some((down, up));
                    st.ok = true;
                    st.act = Some(act);
                    st.out = None;
                    st.err = None;
                }
                Err(e) => {
                    st.ok = false;
                    st.act = None;
                    st.out = None;
                    st.err = Some(e);
                }
            }
        }
        self.mt_bar.wait(nth);

        let (ok_pack, act_opt) = {
            let st = unsafe { &*self.mt_slot.get() };
            (st.ok, st.act)
        };
        if ok_pack && !direct_hit {
            if let Some(act) = act_opt {
                if !Self::pack_slice(&act, k, t, xn, Some(&self.tile_next.0)) {
                    self.pack_err.store(true, Ordering::Release);
                }
            }
        }
        if !direct_hit {
            self.mt_bar.wait(nth);
        }

        if ith == 0 {
            if direct_hit {
                self.direct_act.invalidate();
            }
            self.tile_next.0.store(0, Ordering::Relaxed);
            let run_res: Result<Option<NpuOut>, String> = if !ok_pack {
                Ok(None)
            } else if self.pack_err.load(Ordering::Acquire) {
                Err("qwen4-npu: nonfinite or fp16-overflow activation".into())
            } else {
                self.drain_async();
                let (down, up) = pair_opt.expect("pair present when ok");
                let act = act_opt.expect("act present when ok");
                let same_sess = down.session == up.session;
                let cross_mid_act = if !same_sess {
                    Some(self.acquire_ping_pong_act(up.session, t, up.k, up.kc)?)
                } else {
                    None
                };
                let out_act_info = if use_pre_gated && same_sess {
                    self.prepare_hc_out_act_dst(down_name, down.session, t, embd)
                } else {
                    None
                };
                out_act_meta = out_act_info.map(|(si, lid, _)| (si, down.session, lid));
                let guard = self.ctx.lock().map_err(|_| "qwen4-npu: mutex poisoned")?;
                let out = if let Some(ref mid_act) = cross_mid_act {
                    Self::run_hc_chain_cross_session(&guard, down, up, &act, t, scale, mid_act)
                        .map(Some)
                } else if let Some((_, _, ref dst)) = out_act_info {
                    guard
                        .hc_chain_to_act(down, up, &act, scale, true, dst)
                        .map(Some)
                } else if use_pre_gated {
                    guard.hc_chain_pre_gated(down, up, &act, scale).map(Some)
                } else {
                    guard.run_hc_chain(down, up, &act, scale).map(Some)
                };
                ctx_guard = Some(guard);
                out
            };
            let st = unsafe { &mut *self.mt_slot.get() };
            match run_res {
                Ok(Some(out)) => {
                    st.out = Some(out);
                }
                Ok(None) => {}
                Err(e) => {
                    st.ok = false;
                    st.out = None;
                    st.err = Some(e);
                }
            }
        }
        self.mt_bar.wait_yield(nth);

        let (ok_unpack, out_opt) = {
            let st = unsafe { &*self.mt_slot.get() };
            (st.ok, st.out)
        };
        if ok_unpack {
            if let Some(out) = out_opt {
                let ok = if out.lay.o == embd {
                    Self::unpack_ptr_slice(&out, embd, t, mixed, Some(&self.tile_next.0))
                } else {
                    Self::unpack_hc_mix_slice(
                        &out,
                        embd,
                        t,
                        xn.as_ptr(),
                        mixed,
                        Some(&self.tile_next.0),
                    )
                };
                if !ok {
                    self.unpack_err.store(true, Ordering::Release);
                }
            }
        }
        self.mt_bar.wait(nth);

        let unpack_failed = self.unpack_err.load(Ordering::Acquire);
        if ith == 0 {
            drop(ctx_guard);
        }
        if ok_unpack && !unpack_failed {
            if ith == 0 {
                if let Some((slot_idx, sess, layer_id)) = out_act_meta {
                    self.hc_out_cache[slot_idx].publish(mixed as usize, sess, layer_id, t, embd);
                }
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.rows.fetch_add(t as u64, Ordering::Relaxed);
            }
            return Ok(());
        }
        if ith == 0 {
            if unpack_failed {
                Err("qwen4-npu: nonfinite output".into())
            } else {
                let st = unsafe { &*self.mt_slot.get() };
                Err(st
                    .err
                    .clone()
                    .unwrap_or_else(|| "qwen4-npu: eval_hc_chain_mix failed".into()))
            }
        } else {
            Err("qwen4-npu: eval_hc_chain_mix failed".into())
        }
    }

    /// Cooperative async launch for `OXN_OP_HC_CHAIN`: if `Direct-to-NpuAct` already packed
    /// `xn` into `act[buf_id]`, skips `pack_slice` completely (`0` barriers, `0 ms` pack);
    /// otherwise packs `xn` across `nth` threads into the free ping-pong buffer BEFORE draining
    /// any in-flight HMX op. Caller completes via `wait_hc_mix_mt`.
    #[allow(clippy::too_many_arguments)]
    #[expect(clippy::manual_is_multiple_of)]
    fn launch_hc_chain_mt(
        &self,
        down_name: &str,
        up_name: &str,
        k: usize,
        m: usize,
        o: usize,
        t: usize,
        scale: f32,
        xn: &[f32],
        ith: usize,
        nth: usize,
    ) -> Result<(), String> {
        let pre_gated = self.hc_pre_gated_supported && k == o && o % 128 == 0;
        let xn_key = xn.as_ptr() as usize;
        if self.direct_act.matches(xn_key, t, k) {
            if self.direct_act.overflow.load(Ordering::Acquire) != 0 {
                return Err("qwen4-npu: nonfinite or fp16-overflow activation".into());
            }
            if ith == 0 {
                if self.failed.load(Ordering::Acquire) {
                    return Err("qwen4-npu: fault latched".into());
                }
                let down = self
                    .linears
                    .get(down_name)
                    .ok_or_else(|| format!("qwen4-npu: unplaced tensor {down_name}"))?;
                let up = self
                    .linears
                    .get(up_name)
                    .ok_or_else(|| format!("qwen4-npu: unplaced tensor {up_name}"))?;
                if down.k != k || down.o != m || up.k != m || up.o != o {
                    return Err(format!(
                        "qwen4-npu: hc_chain shape mismatch for {down_name}/{up_name}"
                    ));
                }
                let act = self.consume_direct_act_for_session(down, t)?;
                let same_sess = down.session == up.session;
                let cross_mid_act = if !same_sess {
                    Some(self.acquire_ping_pong_act(up.session, t, up.k, up.kc)?)
                } else {
                    None
                };
                self.drain_async();
                let out_act_dst = if pre_gated && same_sess {
                    if let Some((slot_idx, layer_id, dst)) =
                        self.prepare_hc_out_act_dst(down_name, down.session, t, o / 4)
                    {
                        self.hc_out_pending
                            .slot_idx
                            .store(slot_idx, Ordering::Relaxed);
                        self.hc_out_pending
                            .session
                            .store(down.session, Ordering::Relaxed);
                        self.hc_out_pending
                            .layer_id
                            .store(layer_id, Ordering::Relaxed);
                        self.hc_out_pending.t.store(t, Ordering::Relaxed);
                        self.hc_out_pending.k.store(o / 4, Ordering::Relaxed);
                        self.hc_out_pending.active.store(true, Ordering::Release);
                        Some(dst)
                    } else {
                        self.hc_out_pending.active.store(false, Ordering::Release);
                        None
                    }
                } else {
                    self.hc_out_pending.active.store(false, Ordering::Release);
                    None
                };
                let mut s = self
                    .async_slot
                    .lock()
                    .expect("qwen4-npu: async_slot poisoned");
                s.result = None;
                s.in_flight = true;
                s.job = Some(AsyncDenseJob::HcChain {
                    down: down.clone(),
                    up: up.clone(),
                    act,
                    t,
                    scale,
                    pre_gated,
                    out_act_dst,
                    cross_mid_act,
                });
                self.async_done.store(false, Ordering::Release);
                self.async_cv.notify_all();
            }
            return Ok(());
        }

        if nth <= 1 {
            if self.failed.load(Ordering::Acquire) {
                return Err("qwen4-npu: fault latched".into());
            }
            let Some(down) = self.linears.get(down_name) else {
                return Err(format!("qwen4-npu: unplaced tensor {down_name}"));
            };
            let Some(up) = self.linears.get(up_name) else {
                return Err(format!("qwen4-npu: unplaced tensor {up_name}"));
            };
            if down.k != k || down.o != m || up.k != m || up.o != o || xn.len() != t * k {
                return Err(format!(
                    "qwen4-npu: hc_chain shape mismatch for {down_name}/{up_name}"
                ));
            }
            let act = self.acquire_ping_pong_act(down.session, t, down.k, down.kc)?;
            if !Self::pack_slice(&act, k, t, xn, None) {
                return Err("qwen4-npu: nonfinite or fp16-overflow activation".into());
            }
            let same_sess = down.session == up.session;
            let cross_mid_act = if !same_sess {
                Some(self.acquire_ping_pong_act(up.session, t, up.k, up.kc)?)
            } else {
                None
            };
            self.drain_async();
            let out_act_dst = if pre_gated && same_sess {
                if let Some((slot_idx, layer_id, dst)) =
                    self.prepare_hc_out_act_dst(down_name, down.session, t, o / 4)
                {
                    self.hc_out_pending
                        .slot_idx
                        .store(slot_idx, Ordering::Relaxed);
                    self.hc_out_pending
                        .session
                        .store(down.session, Ordering::Relaxed);
                    self.hc_out_pending
                        .layer_id
                        .store(layer_id, Ordering::Relaxed);
                    self.hc_out_pending.t.store(t, Ordering::Relaxed);
                    self.hc_out_pending.k.store(o / 4, Ordering::Relaxed);
                    self.hc_out_pending.active.store(true, Ordering::Release);
                    Some(dst)
                } else {
                    self.hc_out_pending.active.store(false, Ordering::Release);
                    None
                }
            } else {
                self.hc_out_pending.active.store(false, Ordering::Release);
                None
            };
            let mut s = self
                .async_slot
                .lock()
                .expect("qwen4-npu: async_slot poisoned");
            s.result = None;
            s.in_flight = true;
            s.job = Some(AsyncDenseJob::HcChain {
                down: down.clone(),
                up: up.clone(),
                act,
                t,
                scale,
                pre_gated,
                out_act_dst,
                cross_mid_act,
            });
            self.async_done.store(false, Ordering::Release);
            self.async_cv.notify_all();
            return Ok(());
        }

        let mut pair_opt: Option<(&NpuLinear, &NpuLinear)> = None;
        if ith == 0 {
            self.pack_err.store(false, Ordering::Relaxed);
            self.tile_next.0.store(0, Ordering::Relaxed);
            let setup: Result<(&NpuLinear, &NpuLinear, NpuAct), String> = (|| {
                if self.failed.load(Ordering::Acquire) {
                    return Err("qwen4-npu: fault latched".into());
                }
                let down = self
                    .linears
                    .get(down_name)
                    .ok_or_else(|| format!("qwen4-npu: unplaced tensor {down_name}"))?;
                let up = self
                    .linears
                    .get(up_name)
                    .ok_or_else(|| format!("qwen4-npu: unplaced tensor {up_name}"))?;
                if down.k != k || down.o != m || up.k != m || up.o != o || xn.len() != t * k {
                    return Err(format!(
                        "qwen4-npu: hc_chain shape mismatch for {down_name}/{up_name}"
                    ));
                }
                let act = self.acquire_ping_pong_act(down.session, t, down.k, down.kc)?;
                Ok((down, up, act))
            })();
            // SAFETY: only `ith == 0` mutates `mt_slot` before the barrier.
            let st = unsafe { &mut *self.mt_slot.get() };
            match setup {
                Ok((down, up, act)) => {
                    pair_opt = Some((down, up));
                    st.ok = true;
                    st.act = Some(act);
                    st.err = None;
                }
                Err(e) => {
                    st.ok = false;
                    st.act = None;
                    st.err = Some(e);
                }
            }
        }
        self.mt_bar.wait(nth);

        let (ok_pack, act_opt) = {
            let st = unsafe { &*self.mt_slot.get() };
            (st.ok, st.act)
        };
        if ok_pack {
            if let Some(act) = act_opt {
                if !Self::pack_slice(&act, k, t, xn, Some(&self.tile_next.0)) {
                    self.pack_err.store(true, Ordering::Release);
                }
            }
        }
        self.mt_bar.wait(nth);

        let pack_failed = self.pack_err.load(Ordering::Acquire);
        if ok_pack && !pack_failed {
            if ith == 0 {
                let (down, up) = pair_opt.expect("pair present when ok");
                let act = act_opt.expect("act present when ok");
                let same_sess = down.session == up.session;
                let cross_mid_act = if !same_sess {
                    Some(self.acquire_ping_pong_act(up.session, t, up.k, up.kc)?)
                } else {
                    None
                };
                self.drain_async();
                let out_act_dst = if pre_gated && same_sess {
                    if let Some((slot_idx, layer_id, dst)) =
                        self.prepare_hc_out_act_dst(down_name, down.session, t, o / 4)
                    {
                        self.hc_out_pending
                            .slot_idx
                            .store(slot_idx, Ordering::Relaxed);
                        self.hc_out_pending
                            .session
                            .store(down.session, Ordering::Relaxed);
                        self.hc_out_pending
                            .layer_id
                            .store(layer_id, Ordering::Relaxed);
                        self.hc_out_pending.t.store(t, Ordering::Relaxed);
                        self.hc_out_pending.k.store(o / 4, Ordering::Relaxed);
                        self.hc_out_pending.active.store(true, Ordering::Release);
                        Some(dst)
                    } else {
                        self.hc_out_pending.active.store(false, Ordering::Release);
                        None
                    }
                } else {
                    self.hc_out_pending.active.store(false, Ordering::Release);
                    None
                };
                if t < self.min_tokens
                    && self.verify_hmx_enabled()
                    && same_sess
                    && out_act_dst.is_none()
                {
                    if let Ok(Some(direct)) = self
                        .ctx
                        .lock()
                        .map_err(|_| "qwen4-npu: ctx mutex poisoned".to_string())
                        .and_then(|g| {
                            g.try_stream_submit_hc_chain(down, up, &act, scale, pre_gated)
                        })
                    {
                        let mut s = self
                            .async_slot
                            .lock()
                            .expect("qwen4-npu: async_slot poisoned");
                        s.result = None;
                        s.job = None;
                        s.direct_stream = Some(direct);
                        s.in_flight = true;
                        self.async_done.store(false, Ordering::Release);
                        return Ok(());
                    }
                }
                let mut s = self
                    .async_slot
                    .lock()
                    .expect("qwen4-npu: async_slot poisoned");
                s.result = None;
                s.in_flight = true;
                s.job = Some(AsyncDenseJob::HcChain {
                    down: down.clone(),
                    up: up.clone(),
                    act,
                    t,
                    scale,
                    pre_gated,
                    out_act_dst,
                    cross_mid_act,
                });
                self.async_done.store(false, Ordering::Release);
                self.async_cv.notify_all();
            }
            return Ok(());
        }
        if ith == 0 {
            if pack_failed {
                Err("qwen4-npu: nonfinite or fp16-overflow activation".into())
            } else {
                let st = unsafe { &*self.mt_slot.get() };
                Err(st
                    .err
                    .clone()
                    .unwrap_or_else(|| "qwen4-npu: launch_hc_chain failed".into()))
            }
        } else {
            Err("qwen4-npu: launch_hc_chain failed".into())
        }
    }

    /// Cooperative async launch for fused in-VTCM shared-expert SwiGLU chain (`OXN_HC_F_SWIGLU`):
    /// packs `x` across `nth` threads and submits `(gate_up, down, act)` to the background RPC
    /// thread so all CPU cores can run in parallel with Hexagon HMX; caller completes via
    /// [`Self::wait_shexp_chain_mt`].
    #[allow(clippy::too_many_arguments)]
    pub fn launch_shexp_chain_mt(
        &self,
        gate_up_name: &str,
        down_name: &str,
        k: usize,
        m: usize,
        o: usize,
        t: usize,
        x: &[f32],
        ith: usize,
        nth: usize,
    ) -> Result<(), String> {
        if !self.supports_hc_swiglu() {
            return Err("qwen4-npu: OXN_HC_F_SWIGLU unsupported by skeleton".into());
        }
        // Zero-repack fast path: if the matching layer's `hc_ffn_chain` already wrote FP16
        // `[rt][ot]` tiles into `hc_out_buf` Half 1 via `OXN_HC_F_OUT_ACT`, skip `pack_slice`
        // and all pack barriers completely!
        if let (Some(gate_up), Some(down)) =
            (self.linears.get(gate_up_name), self.linears.get(down_name))
        {
            if let Some(cached_act) = self.try_match_hc_out_act(
                gate_up_name,
                x.as_ptr() as usize,
                gate_up.session,
                t,
                k,
                gate_up.kc,
            ) {
                if ith == 0 {
                    if self.failed.load(Ordering::Acquire) {
                        return Err("qwen4-npu: fault latched".into());
                    }
                    if gate_up.k != k
                        || gate_up.o != 2 * m
                        || down.k != m
                        || down.o != o
                        || x.len() != t * k
                    {
                        return Err(format!(
                            "qwen4-npu: shexp_chain shape mismatch for {gate_up_name}/{down_name}"
                        ));
                    }
                    let w8a8_swiglu = self.shexp_w8a8_swiglu && gate_up.dense_fmt().is_w8a8();
                    let swiglu_mid_act = if w8a8_swiglu {
                        self.prepare_shexp_w8a8_mid_act(gate_up, down, t)
                    } else {
                        None
                    };
                    let cross_mid_act = if gate_up.session != down.session
                        || (w8a8_swiglu && swiglu_mid_act.is_none())
                    {
                        Some(self.acquire_ping_pong_act(down.session, t, down.k, down.kc)?)
                    } else {
                        self.last_dense_session
                            .store(down.session, Ordering::Release);
                        None
                    };
                    self.hc_out_act_hits.fetch_add(1, Ordering::Relaxed);
                    self.drain_async();
                    let mut s = self
                        .async_slot
                        .lock()
                        .expect("qwen4-npu: async_slot poisoned");
                    s.result = None;
                    s.in_flight = true;
                    s.job = Some(AsyncDenseJob::ShexpChain {
                        gate_up: gate_up.clone(),
                        down: down.clone(),
                        act: cached_act,
                        t,
                        swiglu_mid_act,
                        cross_mid_act,
                        w8a8_swiglu,
                    });
                    self.async_done.store(false, Ordering::Release);
                    self.async_cv.notify_all();
                }
                return Ok(());
            }
        }
        if nth <= 1 {
            if self.failed.load(Ordering::Acquire) {
                return Err("qwen4-npu: fault latched".into());
            }
            let Some(gate_up) = self.linears.get(gate_up_name) else {
                return Err(format!("qwen4-npu: unplaced tensor {gate_up_name}"));
            };
            let Some(down) = self.linears.get(down_name) else {
                return Err(format!("qwen4-npu: unplaced tensor {down_name}"));
            };
            if gate_up.k != k
                || gate_up.o != 2 * m
                || down.k != m
                || down.o != o
                || x.len() != t * k
            {
                return Err(format!(
                    "qwen4-npu: shexp_chain shape mismatch for {gate_up_name}/{down_name}"
                ));
            }
            let act = self.acquire_ping_pong_act(gate_up.session, t, gate_up.k, gate_up.kc)?;
            if !Self::pack_slice(&act, k, t, x, None) {
                return Err("qwen4-npu: nonfinite or fp16-overflow activation".into());
            }
            let w8a8_swiglu = self.shexp_w8a8_swiglu && gate_up.dense_fmt().is_w8a8();
            let swiglu_mid_act = if w8a8_swiglu {
                self.prepare_shexp_w8a8_mid_act(gate_up, down, t)
            } else {
                None
            };
            let cross_mid_act =
                if gate_up.session != down.session || (w8a8_swiglu && swiglu_mid_act.is_none()) {
                    Some(self.acquire_ping_pong_act(down.session, t, down.k, down.kc)?)
                } else {
                    None
                };
            self.drain_async();
            let mut s = self
                .async_slot
                .lock()
                .expect("qwen4-npu: async_slot poisoned");
            s.result = None;
            s.in_flight = true;
            s.job = Some(AsyncDenseJob::ShexpChain {
                gate_up: gate_up.clone(),
                down: down.clone(),
                act,
                t,
                swiglu_mid_act,
                cross_mid_act,
                w8a8_swiglu,
            });
            self.async_done.store(false, Ordering::Release);
            self.async_cv.notify_all();
            return Ok(());
        }

        let mut pair_opt: Option<(&NpuLinear, &NpuLinear)> = None;
        if ith == 0 {
            self.pack_err.store(false, Ordering::Relaxed);
            self.tile_next.0.store(0, Ordering::Relaxed);
            let setup: Result<(&NpuLinear, &NpuLinear, NpuAct), String> = (|| {
                if self.failed.load(Ordering::Acquire) {
                    return Err("qwen4-npu: fault latched".into());
                }
                let gate_up = self
                    .linears
                    .get(gate_up_name)
                    .ok_or_else(|| format!("qwen4-npu: unplaced tensor {gate_up_name}"))?;
                let down = self
                    .linears
                    .get(down_name)
                    .ok_or_else(|| format!("qwen4-npu: unplaced tensor {down_name}"))?;
                if gate_up.k != k
                    || gate_up.o != 2 * m
                    || down.k != m
                    || down.o != o
                    || x.len() != t * k
                {
                    return Err(format!(
                        "qwen4-npu: shexp_chain shape mismatch for {gate_up_name}/{down_name}"
                    ));
                }
                let act = self.acquire_ping_pong_act(gate_up.session, t, gate_up.k, gate_up.kc)?;
                Ok((gate_up, down, act))
            })();
            // SAFETY: only `ith == 0` mutates `mt_slot` before the barrier.
            let st = unsafe { &mut *self.mt_slot.get() };
            match setup {
                Ok((gate_up, down, act)) => {
                    pair_opt = Some((gate_up, down));
                    st.ok = true;
                    st.act = Some(act);
                    st.err = None;
                }
                Err(e) => {
                    st.ok = false;
                    st.act = None;
                    st.err = Some(e);
                }
            }
        }
        self.mt_bar.wait(nth);

        let (ok_pack, act_opt) = {
            let st = unsafe { &*self.mt_slot.get() };
            (st.ok, st.act)
        };
        if ok_pack {
            if let Some(act) = act_opt {
                if !Self::pack_slice(&act, k, t, x, Some(&self.tile_next.0)) {
                    self.pack_err.store(true, Ordering::Release);
                }
            }
        }
        self.mt_bar.wait(nth);

        let pack_failed = self.pack_err.load(Ordering::Acquire);
        if ok_pack && !pack_failed {
            if ith == 0 {
                let (gate_up, down) = pair_opt.expect("pair present when ok");
                let act = act_opt.expect("act present when ok");
                let w8a8_swiglu = self.shexp_w8a8_swiglu && gate_up.dense_fmt().is_w8a8();
                let swiglu_mid_act = if w8a8_swiglu {
                    self.prepare_shexp_w8a8_mid_act(gate_up, down, t)
                } else {
                    None
                };
                let cross_mid_act = if gate_up.session != down.session
                    || (w8a8_swiglu && swiglu_mid_act.is_none())
                {
                    Some(self.acquire_ping_pong_act(down.session, t, down.k, down.kc)?)
                } else {
                    None
                };
                self.drain_async();
                let mut s = self
                    .async_slot
                    .lock()
                    .expect("qwen4-npu: async_slot poisoned");
                s.result = None;
                s.in_flight = true;
                s.job = Some(AsyncDenseJob::ShexpChain {
                    gate_up: gate_up.clone(),
                    down: down.clone(),
                    act,
                    t,
                    swiglu_mid_act,
                    cross_mid_act,
                    w8a8_swiglu,
                });
                self.async_done.store(false, Ordering::Release);
                self.async_cv.notify_all();
            }
            return Ok(());
        }
        if ith == 0 {
            if pack_failed {
                Err("qwen4-npu: nonfinite or fp16-overflow activation".into())
            } else {
                let st = unsafe { &*self.mt_slot.get() };
                Err(st
                    .err
                    .clone()
                    .unwrap_or_else(|| "qwen4-npu: launch_shexp_chain failed".into()))
            }
        } else {
            Err("qwen4-npu: launch_shexp_chain failed".into())
        }
    }

    /// Cooperative async wait for [`Self::launch_shexp_chain_mt`]: awaits the in-flight Hexagon HMX
    /// `OXN_HC_F_SWIGLU` result and unpacks `[t, o]` into `y` across `nth` threads.
    /// Returns pure-wait microseconds on `ith == 0`.
    pub fn wait_shexp_chain_mt(
        &self,
        o: usize,
        t: usize,
        y: *mut f32,
        ith: usize,
        nth: usize,
    ) -> Result<c_int, String> {
        self.wait_mt("shexp_chain", o, t, y, ith, nth)
    }

    /// Single-ioctl `OXN_OP_BATCH` pipeline: `hc_chain (OXN_HC_F_PRE_GATED | OXN_HC_F_OUT_ACT)` ->
    /// `consumer` (e.g. `blk.L.attn_qkv_gate.fused`), chaining the intermediate `[T, embd]` FP16
    /// activation tiles inside CDSP memory with zero CPU unpack/repack between ops.
    /// Optionally unpacks `mixed_out` (`[T, embd]`) if requested by CPU ops (`ssm_beta`/`ssm_alpha`).
    #[allow(clippy::too_many_arguments)]
    pub fn eval_hc_chain_and_linear_batch(
        &self,
        down_name: &str,
        up_name: &str,
        consumer_name: &str,
        k: usize,
        m: usize,
        embd: usize,
        consumer_o: usize,
        t: usize,
        scale: f32,
        xn: &[f32],
        mixed_out: Option<&mut [f32]>,
        y_out: &mut [f32],
    ) -> Result<(), String> {
        if self.failed.load(Ordering::Acquire) {
            return Err("qwen4-npu: fault latched".into());
        }
        if !self.batch_supported || !self.hc_pre_gated_supported || !self.hc_out_act_supported {
            return Err("qwen4-npu: batched HC_F_OUT_ACT -> linear unsupported".into());
        }
        let down = self
            .linears
            .get(down_name)
            .ok_or_else(|| format!("qwen4-npu: unplaced tensor {down_name}"))?;
        let up = self
            .linears
            .get(up_name)
            .ok_or_else(|| format!("qwen4-npu: unplaced tensor {up_name}"))?;
        let consumer = self
            .linears
            .get(consumer_name)
            .ok_or_else(|| format!("qwen4-npu: unplaced tensor {consumer_name}"))?;
        let o = 4 * embd;
        if down.k != k
            || down.o != m
            || up.k != m
            || up.o != o
            || consumer.k != embd
            || consumer.o != consumer_o
            || xn.len() != t * k
            || y_out.len() != t * consumer_o
        {
            return Err(format!(
                "qwen4-npu: batched hc_chain->linear shape mismatch ({down_name}/{up_name}/{consumer_name})"
            ));
        }
        if let Some(ref m_out) = mixed_out {
            if m_out.len() != t * embd {
                return Err("qwen4-npu: mixed_out length mismatch".into());
            }
        }
        let act = self.acquire_ping_pong_act(down.session, t, down.k, down.kc)?;
        if !Self::pack_slice(&act, k, t, xn, None) {
            return Err("qwen4-npu: nonfinite or fp16-overflow activation".into());
        }
        let Some((slot_idx, layer_id, mid_act)) =
            self.prepare_hc_out_act_dst(down_name, down.session, t, embd)
        else {
            return Err("qwen4-npu: failed to prepare HC_F_OUT_ACT staging buffer".into());
        };
        self.drain_async();
        let ctx = self.ctx.lock().map_err(|_| "qwen4-npu: mutex poisoned")?;
        let (mid_out, y_npu) =
            ctx.run_hc_chain_and_linear(down, up, &act, scale, true, consumer, &mid_act)?;
        if let Some(m_out) = mixed_out {
            if !Self::unpack_ptr_slice(&mid_out, embd, t, m_out.as_mut_ptr(), None) {
                return Err("qwen4-npu: nonfinite mixed output".into());
            }
            self.hc_out_cache[slot_idx].publish(
                m_out.as_ptr() as usize,
                down.session,
                layer_id,
                t,
                embd,
            );
        }
        if !Self::unpack_ptr_slice(&y_npu, consumer_o, t, y_out.as_mut_ptr(), None) {
            return Err("qwen4-npu: nonfinite consumer output".into());
        }
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.rows.fetch_add(t as u64, Ordering::Relaxed);
        Ok(())
    }

    /// Single-ioctl `OXN_OP_BATCH` pipeline: `hc_chain (OXN_HC_F_PRE_GATED | OXN_HC_F_OUT_ACT)` ->
    /// two same-input consumers `c1` + `c2` (e.g. QSA `blk.L.attn_kv_index_qk.fused` + `blk.L.attn_q.weight`),
    /// executing all three ops in ONE FastRPC ioctl with zero CPU repack.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_hc_chain_and_two_linears_batch(
        &self,
        down_name: &str,
        up_name: &str,
        c1_name: &str,
        c2_name: &str,
        k: usize,
        m: usize,
        embd: usize,
        o1: usize,
        o2: usize,
        t: usize,
        scale: f32,
        xn: &[f32],
        mixed_out: Option<&mut [f32]>,
        y1_out: &mut [f32],
        y2_out: &mut [f32],
    ) -> Result<(), String> {
        if self.failed.load(Ordering::Acquire) {
            return Err("qwen4-npu: fault latched".into());
        }
        if !self.batch_supported || !self.hc_pre_gated_supported || !self.hc_out_act_supported {
            return Err("qwen4-npu: batched HC_F_OUT_ACT -> 2 linears unsupported".into());
        }
        let down = self
            .linears
            .get(down_name)
            .ok_or_else(|| format!("qwen4-npu: unplaced tensor {down_name}"))?;
        let up = self
            .linears
            .get(up_name)
            .ok_or_else(|| format!("qwen4-npu: unplaced tensor {up_name}"))?;
        let c1 = self
            .linears
            .get(c1_name)
            .ok_or_else(|| format!("qwen4-npu: unplaced tensor {c1_name}"))?;
        let c2 = self
            .linears
            .get(c2_name)
            .ok_or_else(|| format!("qwen4-npu: unplaced tensor {c2_name}"))?;
        let o = 4 * embd;
        if down.k != k
            || down.o != m
            || up.k != m
            || up.o != o
            || c1.k != embd
            || c1.o != o1
            || c2.k != embd
            || c2.o != o2
            || xn.len() != t * k
            || y1_out.len() != t * o1
            || y2_out.len() != t * o2
        {
            return Err(format!(
                "qwen4-npu: batched hc_chain->2 linears shape mismatch ({down_name}/{up_name}/{c1_name}/{c2_name})"
            ));
        }
        if let Some(ref m_out) = mixed_out {
            if m_out.len() != t * embd {
                return Err("qwen4-npu: mixed_out length mismatch".into());
            }
        }
        let act = self.acquire_ping_pong_act(down.session, t, down.k, down.kc)?;
        if !Self::pack_slice(&act, k, t, xn, None) {
            return Err("qwen4-npu: nonfinite or fp16-overflow activation".into());
        }
        let Some((slot_idx, layer_id, mid_act)) =
            self.prepare_hc_out_act_dst(down_name, down.session, t, embd)
        else {
            return Err("qwen4-npu: failed to prepare HC_F_OUT_ACT staging buffer".into());
        };
        self.drain_async();
        let ctx = self.ctx.lock().map_err(|_| "qwen4-npu: mutex poisoned")?;
        let (mid_out, y1_npu, y2_npu) =
            ctx.run_hc_chain_and_two_linears(down, up, &act, scale, true, c1, c2, &mid_act)?;
        if let Some(m_out) = mixed_out {
            if !Self::unpack_ptr_slice(&mid_out, embd, t, m_out.as_mut_ptr(), None) {
                return Err("qwen4-npu: nonfinite mixed output".into());
            }
            self.hc_out_cache[slot_idx].publish(
                m_out.as_ptr() as usize,
                down.session,
                layer_id,
                t,
                embd,
            );
        }
        if !Self::unpack_ptr_slice(&y1_npu, o1, t, y1_out.as_mut_ptr(), None)
            || !Self::unpack_ptr_slice(&y2_npu, o2, t, y2_out.as_mut_ptr(), None)
        {
            return Err("qwen4-npu: nonfinite consumer output".into());
        }
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.rows.fetch_add(t as u64, Ordering::Relaxed);
        Ok(())
    }

    /// Single-ioctl `OXN_OP_BATCH` pipeline: `hc_ffn_chain (OXN_HC_F_PRE_GATED | OXN_HC_F_OUT_ACT)` ->
    /// `shexp_chain (OXN_HC_F_SWIGLU)`, chaining `ffn_in [T, embd]` inside CDSP memory with zero
    /// CPU unpack/repack between `hc_ffn_chain` and `shexp_chain`.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_hc_chain_and_shexp_batch(
        &self,
        hc_down_name: &str,
        hc_up_name: &str,
        shexp_gu_name: &str,
        shexp_down_name: &str,
        k: usize,
        m_hc: usize,
        embd: usize,
        m_se: usize,
        o_se: usize,
        t: usize,
        scale: f32,
        xn: &[f32],
        mixed_out: Option<&mut [f32]>,
        y_out: &mut [f32],
    ) -> Result<(), String> {
        if self.failed.load(Ordering::Acquire) {
            return Err("qwen4-npu: fault latched".into());
        }
        if !self.batch_supported
            || !self.hc_pre_gated_supported
            || !self.supports_hc_swiglu()
            || !self.hc_out_act_supported
        {
            return Err("qwen4-npu: batched HC_F_OUT_ACT -> shexp_chain unsupported".into());
        }
        let hc_down = self
            .linears
            .get(hc_down_name)
            .ok_or_else(|| format!("qwen4-npu: unplaced tensor {hc_down_name}"))?;
        let hc_up = self
            .linears
            .get(hc_up_name)
            .ok_or_else(|| format!("qwen4-npu: unplaced tensor {hc_up_name}"))?;
        let shexp_gu = self
            .linears
            .get(shexp_gu_name)
            .ok_or_else(|| format!("qwen4-npu: unplaced tensor {shexp_gu_name}"))?;
        let shexp_down = self
            .linears
            .get(shexp_down_name)
            .ok_or_else(|| format!("qwen4-npu: unplaced tensor {shexp_down_name}"))?;
        let o = 4 * embd;
        if hc_down.k != k
            || hc_down.o != m_hc
            || hc_up.k != m_hc
            || hc_up.o != o
            || shexp_gu.k != embd
            || shexp_gu.o != 2 * m_se
            || shexp_down.k != m_se
            || shexp_down.o != o_se
            || xn.len() != t * k
            || y_out.len() != t * o_se
        {
            return Err(format!(
                "qwen4-npu: batched hc_chain->shexp shape mismatch ({hc_down_name}/{hc_up_name}/{shexp_gu_name}/{shexp_down_name})"
            ));
        }
        if let Some(ref m_out) = mixed_out {
            if m_out.len() != t * embd {
                return Err("qwen4-npu: mixed_out length mismatch".into());
            }
        }
        let act = self.acquire_ping_pong_act(hc_down.session, t, hc_down.k, hc_down.kc)?;
        if !Self::pack_slice(&act, k, t, xn, None) {
            return Err("qwen4-npu: nonfinite or fp16-overflow activation".into());
        }
        let Some((slot_idx, layer_id, mid_act)) =
            self.prepare_hc_out_act_dst(hc_down_name, hc_down.session, t, embd)
        else {
            return Err("qwen4-npu: failed to prepare HC_F_OUT_ACT staging buffer".into());
        };
        self.drain_async();
        let ctx = self.ctx.lock().map_err(|_| "qwen4-npu: mutex poisoned")?;
        let (mid_out, y_npu) = if shexp_gu.dense_fmt().is_w8a8() || shexp_down.dense_fmt().is_w8a8()
        {
            if let Some(sw_mid) = self.prepare_shexp_w8a8_mid_act(shexp_gu, shexp_down, t) {
                if ctx.full_pass_enabled() && hc_down.session == shexp_gu.session {
                    ctx.run_hc_swiglu_down(
                        hc_down, hc_up, &act, scale, &mid_act, shexp_gu, shexp_down, &sw_mid,
                    )?
                } else {
                    let mixed = ctx.hc_chain_to_act(hc_down, hc_up, &act, scale, true, &mid_act)?;
                    (
                        mixed,
                        ctx.run_swiglu_and_down(shexp_gu, shexp_down, &mid_act, &sw_mid)?,
                    )
                }
            } else {
                let mid_out = ctx.hc_chain_to_act(hc_down, hc_up, &act, scale, true, &mid_act)?;
                let cross_mid =
                    self.acquire_ping_pong_act(shexp_down.session, t, shexp_down.k, shexp_down.kc)?;
                let y_npu = Self::run_shexp_chain_two_step(
                    &ctx,
                    shexp_gu,
                    shexp_down,
                    &mid_act,
                    t,
                    &cross_mid,
                    self.shexp_w8a8_swiglu && shexp_gu.dense_fmt().is_w8a8(),
                )?;
                (mid_out, y_npu)
            }
        } else {
            ctx.run_hc_chain_and_shexp(
                hc_down, hc_up, &act, scale, true, shexp_gu, shexp_down, &mid_act,
            )?
        };
        if let Some(m_out) = mixed_out {
            if !Self::unpack_ptr_slice(&mid_out, embd, t, m_out.as_mut_ptr(), None) {
                return Err("qwen4-npu: nonfinite mixed output".into());
            }
            self.hc_out_cache[slot_idx].publish(
                m_out.as_ptr() as usize,
                hc_down.session,
                layer_id,
                t,
                embd,
            );
        }
        if !Self::unpack_ptr_slice(&y_npu, o_se, t, y_out.as_mut_ptr(), None) {
            return Err("qwen4-npu: nonfinite shexp output".into());
        }
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.rows.fetch_add(t as u64, Ordering::Relaxed);
        Ok(())
    }
}

#[cfg(feature = "npu-device")]
fn open_device_backend_sessions(n_sessions: usize) -> Result<Box<dyn Backend>, String> {
    Ok(Box::new(oxn::device::Device::open(n_sessions)?))
}

#[cfg(not(feature = "npu-device"))]
fn open_device_backend_sessions(_n_sessions: usize) -> Result<Box<dyn Backend>, String> {
    Err(
        "qwen4-npu: device mode requires building with --features flash-npu-device and FASTRPC_INC"
            .into(),
    )
}

unsafe extern "C" fn npu_mm_cb(
    w_name: *const c_char,
    k: i64,
    o: i64,
    t: i64,
    x: *const f32,
    y: *mut f32,
    ith: c_int,
    nth: c_int,
    ud: *mut c_void,
) -> c_int {
    if w_name.is_null()
        || (x.is_null() && y.is_null())
        || ud.is_null()
        || k <= 0
        || o <= 0
        || t <= 0
        || ith < 0
        || nth <= 0
        || ith >= nth
    {
        return -1;
    }
    let npu = &*(ud as *const Qwen4NpuPrefill);
    let Ok(name) = CStr::from_ptr(w_name).to_str() else {
        if ith == 0 {
            let _ = npu.latch_fail_and_release();
            sched::forbid_fallback("Qwen4 HMX dense invalid tensor name");
        }
        return -1;
    };
    let (ku, ou, tu) = (k as usize, o as usize, t as usize);
    let res: Result<c_int, String> = if y.is_null() {
        let xs = std::slice::from_raw_parts(x, tu * ku);
        npu.launch_mt(name, ku, ou, tu, xs, ith as usize, nth as usize)
            .map(|()| 0)
    } else if x.is_null() {
        npu.wait_mt(name, ou, tu, y, ith as usize, nth as usize)
    } else {
        let xs = std::slice::from_raw_parts(x, tu * ku);
        npu.eval_mt(name, ku, ou, tu, xs, y, ith as usize, nth as usize)
            .map(|()| 0)
    };
    match res {
        Ok(rc) => rc,
        Err(e) => {
            if ith == 0 {
                if npu.latch_fail_and_release() {
                    eprintln!("qwen4-npu: disabled after error ({e}); falling back to CPU");
                }
                sched::forbid_fallback("Qwen4 HMX dense failed");
            }
            -1
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn npu_hc_mix_cb(
    w_name: *const c_char,
    k: i64,
    embd: i64,
    hc: i64,
    t: i64,
    lo: *const f32,
    xn: *const f32,
    mixed: *mut f32,
    ith: c_int,
    nth: c_int,
    ud: *mut c_void,
) -> c_int {
    if w_name.is_null()
        || (lo.is_null() && mixed.is_null())
        || ud.is_null()
        || k <= 0
        || embd <= 0
        || hc != 4
        || t <= 0
        || ith < 0
        || nth <= 0
        || ith >= nth
    {
        return -1;
    }
    let npu = &*(ud as *const Qwen4NpuPrefill);
    let Ok(name) = CStr::from_ptr(w_name).to_str() else {
        if ith == 0 {
            let _ = npu.latch_fail_and_release();
            sched::forbid_fallback("Qwen4 HMX hc_mix invalid tensor name");
        }
        return -1;
    };
    let (ku, eu, tu) = (k as usize, embd as usize, t as usize);
    let res: Result<c_int, String> = if mixed.is_null() {
        let ls = std::slice::from_raw_parts(lo, tu * ku);
        npu.launch_mt(name, ku, 4 * eu, tu, ls, ith as usize, nth as usize)
            .map(|()| 0)
    } else if lo.is_null() {
        if xn.is_null() {
            if ith == 0 {
                sched::forbid_fallback("Qwen4 HMX hc_mix missing xn");
            }
            return -1;
        }
        npu.wait_hc_mix_mt(eu, tu, xn, mixed, ith as usize, nth as usize)
    } else {
        if xn.is_null() {
            if ith == 0 {
                sched::forbid_fallback("Qwen4 HMX hc_mix missing xn");
            }
            return -1;
        }
        let ls = std::slice::from_raw_parts(lo, tu * ku);
        npu.eval_hc_mix_mt(name, ku, eu, tu, ls, xn, mixed, ith as usize, nth as usize)
            .map(|()| 0)
    };
    match res {
        Ok(rc) => rc,
        Err(e) => {
            if ith == 0 {
                if npu.latch_fail_and_release() {
                    eprintln!("qwen4-npu: hc_mix disabled after error ({e}); falling back to CPU");
                }
                sched::forbid_fallback("Qwen4 HMX hc_mix failed");
            }
            -1
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn npu_hc_chain_cb(
    phase: c_int,
    w_down_name: *const c_char,
    w_up_name: *const c_char,
    k: i64,
    m: i64,
    embd: i64,
    hc: i64,
    t: i64,
    xn: *const f32,
    mixed: *mut f32,
    ith: c_int,
    nth: c_int,
    ud: *mut c_void,
) -> c_int {
    if ud.is_null()
        || k <= 0
        || m <= 0
        || embd <= 0
        || hc != 4
        || t <= 0
        || xn.is_null()
        || ith < 0
        || nth <= 0
        || ith >= nth
    {
        return -1;
    }
    let npu = &*(ud as *const Qwen4NpuPrefill);
    let (ku, mu, eu, tu) = (k as usize, m as usize, embd as usize, t as usize);
    let scale = 1.0f32 / (hc as f32);
    let res: Result<c_int, String> = match phase {
        crate::graph::FG_HC_CHAIN_WAIT => {
            if mixed.is_null() {
                if ith == 0 {
                    sched::forbid_fallback("Qwen4 HMX hc_chain missing mixed output");
                }
                return -1;
            }
            npu.wait_hc_mix_mt(eu, tu, xn, mixed, ith as usize, nth as usize)
        }
        crate::graph::FG_HC_CHAIN_LAUNCH => {
            if w_down_name.is_null() || w_up_name.is_null() {
                if ith == 0 {
                    sched::forbid_fallback("Qwen4 HMX hc_chain missing tensor name");
                }
                return -1;
            }
            let (Ok(dname), Ok(uname)) = (
                CStr::from_ptr(w_down_name).to_str(),
                CStr::from_ptr(w_up_name).to_str(),
            ) else {
                if ith == 0 {
                    let _ = npu.latch_fail_and_release();
                    sched::forbid_fallback("Qwen4 HMX hc_chain invalid tensor name");
                }
                return -1;
            };
            let xs = std::slice::from_raw_parts(xn, tu * ku);
            npu.launch_hc_chain_mt(
                dname,
                uname,
                ku,
                mu,
                4 * eu,
                tu,
                scale,
                xs,
                ith as usize,
                nth as usize,
            )
            .map(|()| 0)
        }
        crate::graph::FG_HC_CHAIN_SYNC => {
            if w_down_name.is_null() || w_up_name.is_null() || mixed.is_null() {
                if ith == 0 {
                    sched::forbid_fallback("Qwen4 HMX hc_chain missing sync argument");
                }
                return -1;
            }
            let (Ok(dname), Ok(uname)) = (
                CStr::from_ptr(w_down_name).to_str(),
                CStr::from_ptr(w_up_name).to_str(),
            ) else {
                if ith == 0 {
                    let _ = npu.latch_fail_and_release();
                    sched::forbid_fallback("Qwen4 HMX hc_chain invalid tensor name");
                }
                return -1;
            };
            let xs = std::slice::from_raw_parts(xn, tu * ku);
            npu.eval_hc_chain_mix_mt(
                dname,
                uname,
                ku,
                mu,
                eu,
                tu,
                scale,
                xs,
                mixed,
                ith as usize,
                nth as usize,
            )
            .map(|()| 0)
        }
        _ => {
            if ith == 0 {
                sched::forbid_fallback("Qwen4 HMX hc_chain unknown phase");
            }
            return -1;
        }
    };
    match res {
        Ok(rc) => rc,
        Err(e) => {
            if ith == 0 {
                if npu.latch_fail_and_release() {
                    eprintln!(
                        "qwen4-npu: hc_chain disabled after error ({e}); falling back to CPU"
                    );
                }
                sched::forbid_fallback("Qwen4 HMX hc_chain failed");
            }
            -1
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn npu_shexp_chain_cb(
    phase: c_int,
    w_gu_name: *const c_char,
    w_down_name: *const c_char,
    k: i64,
    m: i64,
    o: i64,
    t: i64,
    x: *const f32,
    y: *mut f32,
    ith: c_int,
    nth: c_int,
    ud: *mut c_void,
) -> c_int {
    if ud.is_null() || k <= 0 || m <= 0 || o <= 0 || t <= 0 || ith < 0 || nth <= 0 || ith >= nth {
        return -1;
    }
    let npu = &*(ud as *const Qwen4NpuPrefill);
    let (ku, mu, ou, tu) = (k as usize, m as usize, o as usize, t as usize);
    let res: Result<c_int, String> = match phase {
        crate::graph::FG_SHEXP_CHAIN_LAUNCH => {
            if w_gu_name.is_null() || w_down_name.is_null() || x.is_null() {
                if ith == 0 {
                    sched::forbid_fallback("Qwen4 HMX shexp_chain missing launch argument");
                }
                return -1;
            }
            let (Ok(guname), Ok(dname)) = (
                CStr::from_ptr(w_gu_name).to_str(),
                CStr::from_ptr(w_down_name).to_str(),
            ) else {
                if ith == 0 {
                    let _ = npu.latch_fail_and_release();
                    sched::forbid_fallback("Qwen4 HMX shexp_chain invalid tensor name");
                }
                return -1;
            };
            let xs = std::slice::from_raw_parts(x, tu * ku);
            npu.launch_shexp_chain_mt(
                guname,
                dname,
                ku,
                mu,
                ou,
                tu,
                xs,
                ith as usize,
                nth as usize,
            )
            .map(|()| 0)
        }
        crate::graph::FG_SHEXP_CHAIN_WAIT => {
            if y.is_null() {
                if ith == 0 {
                    sched::forbid_fallback("Qwen4 HMX shexp_chain missing output");
                }
                return -1;
            }
            npu.wait_shexp_chain_mt(ou, tu, y, ith as usize, nth as usize)
        }
        _ => {
            if ith == 0 {
                sched::forbid_fallback("Qwen4 HMX shexp_chain unknown phase");
            }
            return -1;
        }
    };
    match res {
        Ok(rc) => rc,
        Err(e) => {
            if ith == 0 {
                if npu.latch_fail_and_release() {
                    eprintln!(
                        "qwen4-npu: shexp_chain disabled after error ({e}); falling back to CPU"
                    );
                }
                sched::forbid_fallback("Qwen4 HMX shexp_chain failed");
            }
            -1
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn npu_direct_act_cb(
    phase: c_int,
    xn_key: usize,
    t: i64,
    k: i64,
    act_ptr_out: *mut *mut u16,
    overflow_out: *mut *mut u8,
    unpack_dst: *mut f32,
    ith: c_int,
    nth: c_int,
    ud: *mut c_void,
) -> c_int {
    if ud.is_null() || t <= 0 || k <= 0 || ith < 0 || nth <= 0 || ith >= nth {
        return -1;
    }
    let npu = &*(ud as *const Qwen4NpuPrefill);
    match phase {
        crate::graph::FG_DIRECT_ACT_ACQUIRE => {
            if act_ptr_out.is_null() || overflow_out.is_null() {
                return -1;
            }
            match npu.acquire_direct_act_mt(
                xn_key,
                t as usize,
                k as usize,
                ith as usize,
                nth as usize,
            ) {
                Some((ptr, ov)) => {
                    *act_ptr_out = ptr;
                    *overflow_out = ov;
                    0
                }
                None => -1,
            }
        }
        crate::graph::FG_DIRECT_ACT_UNPACK => {
            // SAFETY: the graph owns the matching recovery tensor. Only
            // worker zero writes it while the rest wait at the barrier.
            if npu.unpack_direct_act_mt(
                xn_key,
                t as usize,
                k as usize,
                unpack_dst,
                ith as usize,
                nth as usize,
            ) {
                0
            } else {
                -1
            }
        }
        _ => -1,
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
unsafe extern "C" fn npu_qsa_ready_cb(
    layer_il: c_int,
    n_rows: i64,
    heads: i64,
    n_kvh: i64,
    n_kv: i64,
    is_q8: c_int,
    ud: *mut c_void,
) -> c_int {
    if ud.is_null() || n_rows <= 0 || heads <= 0 || n_kvh <= 0 || n_kv <= 0 {
        return 0;
    }
    let npu = &*(ud as *const Qwen4NpuPrefill);
    if npu.qsa_attn_ready(
        layer_il,
        n_rows as usize,
        heads as usize,
        n_kvh as usize,
        n_kv as usize,
        is_q8 != 0,
    ) {
        1
    } else {
        0
    }
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
unsafe extern "C" fn npu_qsa_cb(
    layer_il: c_int,
    n_rows: i64,
    heads: i64,
    n_kvh: i64,
    n_kv: i64,
    q_pos0: i64,
    q: *const f32,
    q_nb1: usize,
    q_nb2: usize,
    k: *const u8,
    k_nb1: usize,
    k_nb2: usize,
    v: *const u8,
    v_nb1: usize,
    v_nb2: usize,
    out: *mut f32,
    out_nb1: usize,
    out_nb2: usize,
    scale: f32,
    kv_q8: c_int,
    ith: c_int,
    nth: c_int,
    ud: *mut c_void,
) -> c_int {
    if ud.is_null()
        || n_rows <= 0
        || heads <= 0
        || n_kvh <= 0
        || n_kv <= 0
        || q_pos0 < 0
        || ith < 0
        || nth <= 0
        || ith >= nth
    {
        return -1;
    }
    let npu = &*(ud as *const Qwen4NpuPrefill);
    match npu.eval_qsa_attn_mt(
        layer_il,
        n_rows as usize,
        heads as usize,
        n_kvh as usize,
        n_kv as usize,
        q_pos0 as usize,
        q,
        q_nb1,
        q_nb2,
        k,
        k_nb1,
        k_nb2,
        v,
        v_nb1,
        v_nb2,
        out,
        out_nb1,
        out_nb2,
        scale,
        kv_q8 != 0,
        ith as usize,
        nth as usize,
    ) {
        Ok(()) => 0,
        Err(_) => -1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_q8_0_matrix(o: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 11) as f64 / (1u64 << 53) as f64) as f32 * 2.0 - 1.0
        };
        let nb = k / 32;
        let mut raw = vec![0u8; o * nb * 34];
        let mut f32_w = vec![0.0f32; o * k];
        for r in 0..o {
            for b in 0..nb {
                let scale = 0.01 + (b % 5) as f32 * 0.002;
                let sh = oxn::tiles::f32_to_half(scale);
                let d_f32 = oxn::tiles::half_to_f32(sh);
                let off = (r * nb + b) * 34;
                raw[off..off + 2].copy_from_slice(&sh.to_le_bytes());
                for j in 0..32 {
                    let q = (rnd() * 60.0).round().clamp(-127.0, 127.0) as i8;
                    raw[off + 2 + j] = q as u8;
                    f32_w[r * k + b * 32 + j] = q as f32 * d_f32;
                }
            }
        }
        (raw, f32_w)
    }

    #[test]
    fn qwen4_npu_prefill_emu_matches_f32_and_fault_latches() {
        let (k, o, t) = (256usize, 128usize, 67usize);
        let (raw, f32_w) = make_q8_0_matrix(o, k);
        let pd_usage = Arc::new(PdUsage::new(1));
        let backend: Box<dyn Backend> = Box::new(BoundedBackend {
            inner: Box::new(oxn::emu::Emu::new(8 << 20, 1)),
            usage: Arc::clone(&pd_usage),
        });
        let mut ctx = NpuCtx::new(
            backend,
            NpuConfig {
                budget_bytes: 64 << 20,
                kc_max: 0,
                ycol: true,
                pack_threads: 2,
                cpu_rows_pct: 0,
                weights: WFmt::W8,
                max_blob_bytes: 32 << 20,
                audit: false,
                act_bytes: QWEN4_NPU_ACT_BYTES,
                out_bytes: QWEN4_NPU_OUT_BYTES,
            },
        )
        .unwrap();
        let lin = ctx
            .add_linear("blk.0.attn_qkv.weight", &raw, o, k, None)
            .unwrap()
            .unwrap();
        let mut linears = HashMap::new();
        linears.insert("blk.0.attn_qkv.weight".to_string(), lin);
        let act_bufs = Qwen4NpuPrefill::collect_act_bufs(&ctx);
        let ctx = Arc::new(Mutex::new(ctx));
        let (async_slot, async_cv, async_done, moe_ready, async_thread) =
            Qwen4NpuPrefill::spawn_async_worker(Arc::clone(&ctx), None);
        let npu = Qwen4NpuPrefill {
            ctx,
            act_bufs,
            next_act_buf: vec![CacheLine(AtomicUsize::new(0))],
            last_dense_session: AtomicUsize::new(0),
            direct_act_enabled: false,
            direct_act: DirectActSlot::default(),
            direct_act_hits: AtomicU64::new(0),
            hc_out_buf: vec![None],
            hc_out_cache: [HcOutActSlot::default(), HcOutActSlot::default()],
            hc_out_pending: HcOutPending::default(),
            hc_out_act_hits: AtomicU64::new(0),
            pd_usage,
            linears,
            mt_bar: SpinBarrier::default(),
            tile_next: CacheLine(AtomicUsize::new(0)),
            mt_slot: UnsafeCell::new(MtSlot::default()),
            async_slot,
            async_cv,
            async_done,
            moe_ready,
            async_thread: Some(async_thread),
            pack_err: AtomicBool::new(false),
            unpack_err: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            calls: AtomicU64::new(0),
            rows: AtomicU64::new(0),
            min_tokens: 64,
            fmt: WFmt::W8,
            placed_bytes: o * k,
            moe: vec![None],
            n_trunk_layers: 1,
            act_bytes: QWEN4_NPU_ACT_BYTES,
            out_bytes: QWEN4_NPU_OUT_BYTES,
            vtcm_bytes: 8 << 20,
            moe_slab_supported: false,
            moe_gather_rows_supported: false,
            moe_w4a8_supported: false,
            moe_w4a8_active: false.into(),
            hc_chain_supported: false,
            hc_pre_gated_supported: false,
            hc_swiglu_supported: false,
            batch_supported: false,
            hc_out_act_supported: false,
            w8a8_supported: false,
            w8a8_swiglu_supported: false,
            w8a8_active: false,
            w8a8_cfg: oxn::wfmt::W8a8Config::default(),
            shexp_w8a8_swiglu: false,
            moe_calls: AtomicU64::new(0),
            moe_cpu_retries: AtomicU64::new(0),
            moe_wait_failures: AtomicU64::new(0),
            moe_unpack_failures: AtomicU64::new(0),
            moe_experts: AtomicU64::new(0),
            moe_zero_copy_experts: AtomicU64::new(0),
            qsa_attn: QsaAttnState::default(),
        };

        let mut x = vec![0.0f32; t * k];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i * 17) % 97) as f32 * 0.01 - 0.48;
        }
        let mut y = vec![0.0f32; t * o];
        npu.eval("blk.0.attn_qkv.weight", k, o, t, &x, &mut y)
            .unwrap();

        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        for row in 0..t {
            for col in 0..o {
                let mut ref_v = 0.0f64;
                for j in 0..k {
                    ref_v += x[row * k + j] as f64 * f32_w[col * k + j] as f64;
                }
                let diff = y[row * o + col] as f64 - ref_v;
                sq_err += diff * diff;
                sq_ref += ref_v * ref_v;
            }
        }
        let rel_rmse = (sq_err / sq_ref).sqrt();
        assert!(rel_rmse < 2e-3, "W8 Emu rel_rmse too high: {rel_rmse:.3e}");
        assert_eq!(npu.calls(), 1);
        assert_eq!(npu.rows(), t as u64);

        // Multi-threaded cooperative pack/unpack with 8 threads must match single-threaded bit-for-bit.
        let mut y_mt = vec![0.0f32; t * o];
        let y_mt_addr = y_mt.as_mut_ptr() as usize;
        let cname = std::ffi::CString::new("blk.0.attn_qkv.weight").unwrap();
        let nth = 8usize;
        for _rep in 0..2 {
            std::thread::scope(|s| {
                for ith in 0..nth {
                    let npu_ref = &npu;
                    let x_ref = &x;
                    let cname_ref = &cname;
                    s.spawn(move || {
                        let rc = unsafe {
                            npu_mm_cb(
                                cname_ref.as_ptr(),
                                k as i64,
                                o as i64,
                                t as i64,
                                x_ref.as_ptr(),
                                y_mt_addr as *mut f32,
                                ith as c_int,
                                nth as c_int,
                                (npu_ref as *const Qwen4NpuPrefill).cast_mut().cast(),
                            )
                        };
                        assert!(rc >= 0, "async wait failed with rc={rc}");
                    });
                }
            });
            assert_eq!(y_mt, y);
        }
        assert_eq!(npu.calls(), 3);

        // Async launch + wait (nth=1 and nth=8) must match synchronous eval bit-for-bit.
        for n_thr in [1usize, nth] {
            let mut y_async = vec![0.0f32; t * o];
            let y_async_addr = y_async.as_mut_ptr() as usize;
            std::thread::scope(|s| {
                for ith in 0..n_thr {
                    let npu_ref = &npu;
                    let x_ref = &x;
                    let cname_ref = &cname;
                    s.spawn(move || {
                        let rc = unsafe {
                            npu_mm_cb(
                                cname_ref.as_ptr(),
                                k as i64,
                                o as i64,
                                t as i64,
                                x_ref.as_ptr(),
                                std::ptr::null_mut(),
                                ith as c_int,
                                n_thr as c_int,
                                (npu_ref as *const Qwen4NpuPrefill).cast_mut().cast(),
                            )
                        };
                        assert!(rc >= 0, "async wait failed with rc={rc}");
                    });
                }
            });
            std::thread::scope(|s| {
                for ith in 0..n_thr {
                    let npu_ref = &npu;
                    let cname_ref = &cname;
                    s.spawn(move || {
                        let rc = unsafe {
                            npu_mm_cb(
                                cname_ref.as_ptr(),
                                k as i64,
                                o as i64,
                                t as i64,
                                std::ptr::null(),
                                y_async_addr as *mut f32,
                                ith as c_int,
                                n_thr as c_int,
                                (npu_ref as *const Qwen4NpuPrefill).cast_mut().cast(),
                            )
                        };
                        assert!(rc >= 0, "async wait failed with rc={rc}");
                    });
                }
            });
            assert_eq!(y_async, y);
        }
        assert_eq!(npu.calls(), 5);

        // Nonfinite input must fail cleanly across all threads and latch fallback via callback.
        x[0] = f32::NAN;
        std::thread::scope(|s| {
            for ith in 0..nth {
                let npu_ref = &npu;
                let x_ref = &x;
                let cname_ref = &cname;
                s.spawn(move || {
                    let rc = unsafe {
                        npu_mm_cb(
                            cname_ref.as_ptr(),
                            k as i64,
                            o as i64,
                            t as i64,
                            x_ref.as_ptr(),
                            y_mt_addr as *mut f32,
                            ith as c_int,
                            nth as c_int,
                            (npu_ref as *const Qwen4NpuPrefill).cast_mut().cast(),
                        )
                    };
                    assert_ne!(rc, 0);
                });
            }
        });
        assert!(npu.failed.load(Ordering::Acquire));
        assert_eq!(npu.moe_failure_counts(), (0, 0, 0));
        npu.moe_unpack_failures.fetch_add(2, Ordering::Relaxed);
        npu.moe_wait_failures.fetch_add(1, Ordering::Relaxed);
        npu.moe_cpu_retries.fetch_add(2, Ordering::Release);
        assert_eq!(npu.moe_failure_counts(), (2, 1, 2));
        for _ in 0..2 {
            assert!(npu
                .check_moe_arithmetic()
                .unwrap_err()
                .contains("moe_cpu_retries=2"));
        }
    }

    #[test]
    fn plan_hot_slabs_respects_pd_cap_and_slot_budget() {
        // Real Qwen4-35B-A3B Lut4 geometry: 40 layers * 1,720,320 B (1.640625 MiB) = 65.625 MiB/slot.
        let lut4_layers = vec![1_720_320usize; 40];
        // Dense W8 (15 slabs = 1920 MiB) + act/out (256 MiB) + MoE staging (176 MiB) = 2352 MiB, 22 slots used.
        let used_bytes = (256 + 1920 + 176) << 20;
        let avail_bytes = HOT_TIER_PD_CAP - used_bytes; // 1104 MiB under 3456 MiB cap
        let avail_slots = oxn::MAX_SLOTS - 22; // 10 slots
        let (hot_n, slabs) = plan_hot_slabs(
            &lut4_layers,
            256,
            avail_bytes,
            avail_slots,
            MAX_HOT_SLAB_BYTES,
        );
        assert_eq!(hot_n, 16);
        assert!(slabs.len() <= avail_slots);
        let total: usize = slabs.iter().map(|&(_, _, b)| b).sum();
        assert_eq!(total, hot_n * 40 * 1_720_320);
        assert!(used_bytes + total <= HOT_TIER_PD_CAP);
        assert!(22 + slabs.len() <= oxn::MAX_SLOTS);
        // Verify contiguous full-layer coverage 0..40 and exact 4 KiB alignment
        let mut cursor = 0usize;
        for &(l0, l1, b) in &slabs {
            assert_eq!(l0, cursor);
            assert!(l1 > l0);
            assert!(b <= MAX_HOT_SLAB_BYTES);
            assert_eq!(b % 4096, 0);
            assert_eq!(b, (l1 - l0) * hot_n * 1_720_320);
            cursor = l1;
        }
        assert_eq!(cursor, 40);

        // With trimmed 128 MiB act/out staging (32+32+64 MiB), +128 MiB PD headroom grows
        // the zero-copy hot-expert tier by +2 slots/layer (16 -> 18, +80 hot experts across 40 layers).
        let used_bytes_trimmed = (128 + 1920 + 176) << 20;
        let avail_bytes_trimmed = HOT_TIER_PD_CAP - used_bytes_trimmed; // 1232 MiB
        let (hot_trimmed, slabs_trimmed) = plan_hot_slabs(
            &lut4_layers,
            256,
            avail_bytes_trimmed,
            avail_slots,
            MAX_HOT_SLAB_BYTES,
        );
        assert_eq!(hot_trimmed, 18);
        let total_trimmed: usize = slabs_trimmed.iter().map(|&(_, _, b)| b).sum();
        assert_eq!(total_trimmed, hot_trimmed * 40 * 1_720_320);
        assert!(used_bytes_trimmed + total_trimmed <= HOT_TIER_PD_CAP);
        assert!(22 + slabs_trimmed.len() <= oxn::MAX_SLOTS);

        // Tight slot budget (only 2 slots left) forces smaller hot_n that fits in <= 2 slabs.
        let (hot_tight, slabs_tight) =
            plan_hot_slabs(&lut4_layers, 256, avail_bytes, 2, MAX_HOT_SLAB_BYTES);
        assert!(hot_tight > 0 && hot_tight < hot_n);
        assert!(slabs_tight.len() <= 2);

        // Zero available bytes or zero slots returns (0, []).
        assert_eq!(
            plan_hot_slabs(&lut4_layers, 256, 0, 10, MAX_HOT_SLAB_BYTES).0,
            0
        );
        assert_eq!(
            plan_hot_slabs(&lut4_layers, 256, avail_bytes, 0, MAX_HOT_SLAB_BYTES).0,
            0
        );
    }

    #[test]
    fn alloc_moe_hot_tier_capabilities_and_legacy_fallback() {
        let make_npu = |caps: u32| -> Qwen4NpuPrefill {
            let pd_usage = Arc::new(PdUsage::new(1));
            let backend: Box<dyn Backend> = Box::new(BoundedBackend {
                inner: Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, caps)),
                usage: Arc::clone(&pd_usage),
            });
            let ctx = NpuCtx::new(
                backend,
                NpuConfig {
                    budget_bytes: 32 << 20,
                    kc_max: 0,
                    ycol: true,
                    pack_threads: 1,
                    cpu_rows_pct: 0,
                    weights: WFmt::W8,
                    max_blob_bytes: 32 << 20,
                    audit: false,
                    act_bytes: QWEN4_NPU_ACT_BYTES,
                    out_bytes: QWEN4_NPU_OUT_BYTES,
                },
            )
            .unwrap();
            let moe_slab_supported = ctx.supports_moe_ffn_slab();
            let moe_gather_rows_supported = ctx.supports_moe_ffn_gather_rows();
            let moe_w4a8_supported = ctx.supports_moe_ffn_w4a8();
            let moe_w4a8_active =
                moe_w4a8_supported && w4a8_moe_prepare_mode() != oxn::wfmt::W4a8MoeMode::Off;
            let hc_chain_supported = ctx.supports_hc_chain();
            let hc_pre_gated_supported = ctx.supports_hc_pre_gated();
            let hc_swiglu_supported = ctx.supports_hc_swiglu();
            let moe = if ctx.supports_moe_ffn() {
                Some(MoeStaging::separate(
                    ctx.alloc_aux_buf(0, 4 << 20).unwrap(),
                    ctx.alloc_aux_buf(0, 8 << 20).unwrap(),
                    ctx.alloc_aux_buf(0, 4 << 20).unwrap(),
                    ctx.alloc_aux_buf(0, 64 << 10).unwrap(),
                ))
            } else {
                None
            };
            let act_bufs = Qwen4NpuPrefill::collect_act_bufs(&ctx);
            let stream_capable = ctx.supports_stream();
            pd_usage
                .stream_capable
                .store(stream_capable, Ordering::Release);
            let ctx = Arc::new(Mutex::new(ctx));
            let (async_slot, async_cv, async_done, moe_ready, async_thread) =
                Qwen4NpuPrefill::spawn_async_worker(Arc::clone(&ctx), None);
            Qwen4NpuPrefill {
                ctx,
                act_bufs,
                next_act_buf: vec![CacheLine(AtomicUsize::new(0))],
                last_dense_session: AtomicUsize::new(0),
                direct_act_enabled: hc_pre_gated_supported,
                direct_act: DirectActSlot::default(),
                direct_act_hits: AtomicU64::new(0),
                hc_out_buf: vec![None],
                hc_out_cache: [HcOutActSlot::default(), HcOutActSlot::default()],
                hc_out_pending: HcOutPending::default(),
                hc_out_act_hits: AtomicU64::new(0),
                pd_usage,
                linears: HashMap::new(),
                moe: vec![moe],
                n_trunk_layers: 1,
                act_bytes: QWEN4_NPU_ACT_BYTES,
                out_bytes: QWEN4_NPU_OUT_BYTES,
                vtcm_bytes: 8 << 20,
                moe_slab_supported,
                moe_gather_rows_supported,
                moe_w4a8_supported,
                moe_w4a8_active: (moe_w4a8_active && moe.is_some()).into(),
                hc_chain_supported,
                hc_pre_gated_supported,
                hc_swiglu_supported,
                batch_supported: false,
                hc_out_act_supported: false,
                w8a8_supported: false,
                w8a8_swiglu_supported: false,
                w8a8_active: false,
                w8a8_cfg: oxn::wfmt::W8a8Config::default(),
                shexp_w8a8_swiglu: false,
                mt_bar: SpinBarrier::default(),
                tile_next: CacheLine(AtomicUsize::new(0)),
                mt_slot: UnsafeCell::new(MtSlot::default()),
                async_slot,
                async_cv,
                async_done,
                moe_ready,
                async_thread: Some(async_thread),
                pack_err: AtomicBool::new(false),
                unpack_err: AtomicBool::new(false),
                failed: AtomicBool::new(false),
                calls: AtomicU64::new(0),
                rows: AtomicU64::new(0),
                moe_calls: AtomicU64::new(0),
                moe_cpu_retries: AtomicU64::new(0),
                moe_wait_failures: AtomicU64::new(0),
                moe_unpack_failures: AtomicU64::new(0),
                moe_experts: AtomicU64::new(0),
                moe_zero_copy_experts: AtomicU64::new(0),
                qsa_attn: QsaAttnState::default(),
                min_tokens: 64,
                fmt: WFmt::W8,
                placed_bytes: 0,
            }
        };

        // 1. Legacy v0.4.0 skeleton (MOE_CAP_FFN only): gracefully returns empty hot tier.
        let legacy = make_npu(oxn::MOE_CAP_FFN);
        assert!(legacy.moe_staging().is_some());
        assert!(!legacy.supports_moe_ffn_slab());
        let slots_before = legacy.pd_used_slots();
        let res_before = legacy.pd_reserved_bytes();
        let slices = legacy.alloc_moe_hot_tier(&[64 << 10; 4], 8).unwrap();
        assert!(slices.is_empty());
        assert_eq!(legacy.pd_used_slots(), slots_before);
        assert_eq!(legacy.pd_reserved_bytes(), res_before);

        // 2. v0.4.1 skeleton (MOE_CAP_FFN | MOE_CAP_PER_EXPERT_WSLOT): allocates packed slabs.
        let v041 = make_npu(oxn::MOE_CAP_FFN | oxn::MOE_CAP_PER_EXPERT_WSLOT);
        assert!(v041.supports_moe_ffn_slab());
        let base_bytes = v041.pd_reserved_bytes();
        let base_slots = v041.pd_used_slots();
        // 4 layers * 64 KiB * 4 slots = 1 MiB total; cap slab at 512 KiB -> 2 slabs of 512 KiB.
        let slices = v041
            .alloc_moe_hot_tier_with_cap(&[64 << 10; 4], 4, base_bytes + (1 << 20), 512 << 10)
            .unwrap();
        assert_eq!(slices.len(), 4);
        for s in &slices {
            assert_eq!(s.slots, 4);
            assert_eq!(s.slot_bytes, 64 << 10);
            assert_eq!(s.slab_off % 4096, 0);
        }
        assert_eq!(slices[0].slab_slot, slices[1].slab_slot);
        assert_eq!(slices[1].slab_off, (4 * 64) << 10);
        assert_ne!(slices[1].slab_slot, slices[2].slab_slot);
        assert_eq!(slices[2].slab_slot, slices[3].slab_slot);
        assert_eq!(v041.pd_used_slots(), base_slots + 2);
        assert_eq!(v041.pd_reserved_bytes(), base_bytes + (1 << 20));
    }

    #[test]
    fn mtp_catchup_candidate_filter_selects_only_catchup_dense_projections() {
        let mk = |name: &str, shape: &[u64], ty: GgmlType| TensorInfo {
            name: name.to_string(),
            shape: shape.to_vec(),
            ty,
            offset: 0,
        };
        assert!(is_mtp_catchup_candidate(&mk(
            "blk.40.nextn.eh_proj.weight",
            &[4096, 2048],
            GgmlType::Q5_K
        )));
        assert!(is_mtp_catchup_candidate(&mk(
            "blk.40.hc_attn_down.weight",
            &[8192, 256],
            GgmlType::Q4_K
        )));
        assert!(is_mtp_catchup_candidate(&mk(
            "blk.40.hc_attn_up.weight",
            &[256, 8192],
            GgmlType::Q5_K
        )));
        assert!(is_mtp_catchup_candidate(&mk(
            "blk.40.attn_k.weight",
            &[2048, 512],
            GgmlType::Q5_K
        )));
        assert!(is_mtp_catchup_candidate(&mk(
            "blk.40.attn_v.weight",
            &[2048, 512],
            GgmlType::Q4_K
        )));
        // Draft-only / tiny / unsupported quant tensors must be excluded.
        assert!(!is_mtp_catchup_candidate(&mk(
            "blk.40.hc_attn_inject.weight",
            &[8192, 4],
            GgmlType::Q5_K
        )));
        assert!(!is_mtp_catchup_candidate(&mk(
            "blk.40.attn_q.weight",
            &[2048, 8192],
            GgmlType::Q5_K
        )));
        assert!(!is_mtp_catchup_candidate(&mk(
            "blk.40.attn_output.weight",
            &[4096, 2048],
            GgmlType::Q5_K
        )));
        assert!(!is_mtp_catchup_candidate(&mk(
            "blk.40.hc_ffn_down.weight",
            &[8192, 256],
            GgmlType::Q5_K
        )));
        assert!(!is_mtp_catchup_candidate(&mk(
            "blk.40.ffn_gate_exps.weight",
            &[2048, 512, 256],
            GgmlType::Q5_K
        )));
        assert!(!is_mtp_catchup_candidate(&mk(
            "blk.40.indexer.k_proj.weight",
            &[2048, 128],
            GgmlType(30)
        )));
    }

    #[test]
    fn qwen4_npu_hc_mix_matches_f32_gate_reference() {
        // Non-multiple-of-32 T exercises both 32-token L1 tile strips and tail rows.
        let (k, embd, hc, t) = (256usize, 128usize, 4usize, 67usize);
        let o = hc * embd;
        let (raw, _f32_w) = make_q8_0_matrix(o, k);
        let backend: Box<dyn Backend> = Box::new(oxn::emu::Emu::new(8 << 20, 1));
        let mut ctx = NpuCtx::new(
            backend,
            NpuConfig {
                budget_bytes: 64 << 20,
                kc_max: 0,
                ycol: true,
                pack_threads: 2,
                cpu_rows_pct: 0,
                weights: WFmt::W8,
                max_blob_bytes: 32 << 20,
                audit: false,
                act_bytes: QWEN4_NPU_ACT_BYTES,
                out_bytes: QWEN4_NPU_OUT_BYTES,
            },
        )
        .unwrap();
        let lin = ctx
            .add_linear("blk.0.hc_attn_up.weight", &raw, o, k, None)
            .unwrap()
            .unwrap();
        let mut linears = HashMap::new();
        linears.insert("blk.0.hc_attn_up.weight".to_string(), lin);
        let act_bufs = Qwen4NpuPrefill::collect_act_bufs(&ctx);
        let ctx = Arc::new(Mutex::new(ctx));
        let (async_slot, async_cv, async_done, moe_ready, async_thread) =
            Qwen4NpuPrefill::spawn_async_worker(Arc::clone(&ctx), None);
        let npu = Qwen4NpuPrefill {
            ctx,
            act_bufs,
            next_act_buf: vec![CacheLine(AtomicUsize::new(0))],
            last_dense_session: AtomicUsize::new(0),
            direct_act_enabled: false,
            direct_act: DirectActSlot::default(),
            direct_act_hits: AtomicU64::new(0),
            hc_out_buf: vec![None],
            hc_out_cache: [HcOutActSlot::default(), HcOutActSlot::default()],
            hc_out_pending: HcOutPending::default(),
            hc_out_act_hits: AtomicU64::new(0),
            pd_usage: Arc::new(PdUsage::new(1)),
            linears,
            mt_bar: SpinBarrier::default(),
            tile_next: CacheLine(AtomicUsize::new(0)),
            mt_slot: UnsafeCell::new(MtSlot::default()),
            async_slot,
            async_cv,
            async_done,
            moe_ready,
            async_thread: Some(async_thread),
            pack_err: AtomicBool::new(false),
            unpack_err: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            calls: AtomicU64::new(0),
            rows: AtomicU64::new(0),
            min_tokens: 32,
            fmt: WFmt::W8,
            placed_bytes: o * k,
            moe: vec![None],
            n_trunk_layers: 1,
            act_bytes: QWEN4_NPU_ACT_BYTES,
            out_bytes: QWEN4_NPU_OUT_BYTES,
            vtcm_bytes: 8 << 20,
            moe_slab_supported: false,
            moe_gather_rows_supported: false,
            moe_w4a8_supported: false,
            moe_w4a8_active: false.into(),
            hc_chain_supported: false,
            hc_pre_gated_supported: false,
            hc_swiglu_supported: false,
            batch_supported: false,
            hc_out_act_supported: false,
            w8a8_supported: false,
            w8a8_swiglu_supported: false,
            w8a8_active: false,
            w8a8_cfg: oxn::wfmt::W8a8Config::default(),
            shexp_w8a8_swiglu: false,
            moe_calls: AtomicU64::new(0),
            moe_cpu_retries: AtomicU64::new(0),
            moe_wait_failures: AtomicU64::new(0),
            moe_unpack_failures: AtomicU64::new(0),
            moe_experts: AtomicU64::new(0),
            moe_zero_copy_experts: AtomicU64::new(0),
            qsa_attn: QsaAttnState::default(),
        };

        let mut lo = vec![0.0f32; t * k];
        for (i, v) in lo.iter_mut().enumerate() {
            *v = ((i * 29) % 113) as f32 * 0.015 - 0.85;
        }
        let mut xn = vec![0.0f32; t * o];
        for (i, v) in xn.iter_mut().enumerate() {
            *v = ((i * 19) % 89) as f32 * 0.02 - 0.88;
        }

        // Reference: materialize full F32 `gate` via npu.eval, then exact f64 hc_pre_gated.
        let mut gate_ref = vec![0.0f32; t * o];
        npu.eval("blk.0.hc_attn_up.weight", k, o, t, &lo, &mut gate_ref)
            .unwrap();
        let mut mixed_ref = vec![0.0f32; t * embd];
        for tok in 0..t {
            for d in 0..embd {
                let mut acc = 0.0f64;
                for s in 0..hc {
                    let xv = xn[(tok * hc + s) * embd + d] as f64;
                    let gv = gate_ref[tok * o + s * embd + d] as f64;
                    acc += xv / (1.0 + (-gv).exp());
                }
                mixed_ref[tok * embd + d] = (0.25 * acc) as f32;
            }
        }

        let cname = std::ffi::CString::new("blk.0.hc_attn_up.weight").unwrap();
        let mut first_fused = Vec::new();
        for &nth in &[1usize, 8usize] {
            // 1. Synchronous fused eval_hc_mix_mt
            let mut mixed_sync = vec![0.0f32; t * embd];
            let m_addr = mixed_sync.as_mut_ptr() as usize;
            std::thread::scope(|sc| {
                for ith in 0..nth {
                    let npu_ref = &npu;
                    let lo_ref = &lo;
                    let xn_ref = &xn;
                    let cname_ref = &cname;
                    sc.spawn(move || {
                        let rc = unsafe {
                            npu_hc_mix_cb(
                                cname_ref.as_ptr(),
                                k as i64,
                                embd as i64,
                                hc as i64,
                                t as i64,
                                lo_ref.as_ptr(),
                                xn_ref.as_ptr(),
                                m_addr as *mut f32,
                                ith as c_int,
                                nth as c_int,
                                (npu_ref as *const Qwen4NpuPrefill).cast_mut().cast(),
                            )
                        };
                        assert_eq!(rc, 0, "sync hc_mix failed rc={rc}");
                    });
                }
            });
            let max_d = mixed_sync
                .iter()
                .zip(mixed_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_d < 1e-5,
                "sync hc_mix max_d={max_d:.3e} exceeds 1e-5 (nth={nth})"
            );
            if first_fused.is_empty() {
                first_fused = mixed_sync.clone();
            } else {
                assert_eq!(
                    mixed_sync, first_fused,
                    "nth={nth} sync must match nth=1 bit-for-bit"
                );
            }

            // 2. Async launch + wait_hc_mix_mt
            let mut mixed_async = vec![0.0f32; t * embd];
            let ma_addr = mixed_async.as_mut_ptr() as usize;
            std::thread::scope(|sc| {
                for ith in 0..nth {
                    let npu_ref = &npu;
                    let lo_ref = &lo;
                    let cname_ref = &cname;
                    sc.spawn(move || {
                        let rc = unsafe {
                            npu_hc_mix_cb(
                                cname_ref.as_ptr(),
                                k as i64,
                                embd as i64,
                                hc as i64,
                                t as i64,
                                lo_ref.as_ptr(),
                                std::ptr::null(),
                                std::ptr::null_mut(),
                                ith as c_int,
                                nth as c_int,
                                (npu_ref as *const Qwen4NpuPrefill).cast_mut().cast(),
                            )
                        };
                        assert_eq!(rc, 0, "async launch hc_mix failed rc={rc}");
                    });
                }
            });
            std::thread::scope(|sc| {
                for ith in 0..nth {
                    let npu_ref = &npu;
                    let xn_ref = &xn;
                    let cname_ref = &cname;
                    sc.spawn(move || {
                        let rc = unsafe {
                            npu_hc_mix_cb(
                                cname_ref.as_ptr(),
                                k as i64,
                                embd as i64,
                                hc as i64,
                                t as i64,
                                std::ptr::null(),
                                xn_ref.as_ptr(),
                                ma_addr as *mut f32,
                                ith as c_int,
                                nth as c_int,
                                (npu_ref as *const Qwen4NpuPrefill).cast_mut().cast(),
                            )
                        };
                        assert!(rc >= 0, "async wait hc_mix failed rc={rc}");
                    });
                }
            });
            assert_eq!(
                mixed_async, first_fused,
                "nth={nth} async hc_mix must match sync bit-for-bit"
            );
        }

        // Nonfinite activation must fail cleanly and latch fallback.
        lo[0] = f32::NAN;
        let mut mixed_bad = vec![0.0f32; t * embd];
        let mb_addr = mixed_bad.as_mut_ptr() as usize;
        std::thread::scope(|sc| {
            for ith in 0..4usize {
                let npu_ref = &npu;
                let lo_ref = &lo;
                let xn_ref = &xn;
                let cname_ref = &cname;
                sc.spawn(move || {
                    let rc = unsafe {
                        npu_hc_mix_cb(
                            cname_ref.as_ptr(),
                            k as i64,
                            embd as i64,
                            hc as i64,
                            t as i64,
                            lo_ref.as_ptr(),
                            xn_ref.as_ptr(),
                            mb_addr as *mut f32,
                            ith as c_int,
                            4,
                            (npu_ref as *const Qwen4NpuPrefill).cast_mut().cast(),
                        )
                    };
                    assert_ne!(rc, 0);
                });
            }
        });
        assert!(npu.failed.load(Ordering::Acquire));
    }

    #[test]
    fn qwen4_npu_hc_chain_mix_matches_reference() {
        let (embd, hc, m, t) = (128usize, 4usize, 64usize, 67usize);
        let k = hc * embd;
        let o = k;
        let (raw_dn, _) = make_q8_0_matrix(m, k);
        let (raw_up, _) = make_q8_0_matrix(o, m);

        let build = |caps: u32| {
            let backend: Box<dyn Backend> =
                Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, caps));
            let mut ctx = NpuCtx::new(
                backend,
                NpuConfig {
                    budget_bytes: 64 << 20,
                    kc_max: 0,
                    ycol: true,
                    pack_threads: 2,
                    cpu_rows_pct: 0,
                    weights: WFmt::W8,
                    max_blob_bytes: 32 << 20,
                    act_bytes: 0,
                    out_bytes: 0,
                    audit: false,
                },
            )
            .unwrap();
            let hc_chain_supported = ctx.supports_hc_chain();
            let hc_pre_gated_supported = ctx.supports_hc_pre_gated();
            let hc_swiglu_supported = ctx.supports_hc_swiglu();
            let l_dn = ctx
                .add_linear("blk.0.hc_attn_down.weight", &raw_dn, m, k, None)
                .unwrap()
                .unwrap();
            let l_up = ctx
                .add_linear("blk.0.hc_attn_up.weight", &raw_up, o, m, None)
                .unwrap()
                .unwrap();
            let mut linears = HashMap::new();
            linears.insert("blk.0.hc_attn_down.weight".to_string(), l_dn);
            linears.insert("blk.0.hc_attn_up.weight".to_string(), l_up);
            let act_bufs = Qwen4NpuPrefill::collect_act_bufs(&ctx);
            let ctx = Arc::new(Mutex::new(ctx));
            let (async_slot, async_cv, async_done, moe_ready, async_thread) =
                Qwen4NpuPrefill::spawn_async_worker(Arc::clone(&ctx), None);
            Qwen4NpuPrefill {
                ctx,
                act_bufs,
                next_act_buf: vec![CacheLine(AtomicUsize::new(0))],
                last_dense_session: AtomicUsize::new(0),
                direct_act_enabled: hc_pre_gated_supported,
                direct_act: DirectActSlot::default(),
                direct_act_hits: AtomicU64::new(0),
                hc_out_buf: vec![None],
                hc_out_cache: [HcOutActSlot::default(), HcOutActSlot::default()],
                hc_out_pending: HcOutPending::default(),
                hc_out_act_hits: AtomicU64::new(0),
                pd_usage: Arc::new(PdUsage::new(1)),
                linears,
                mt_bar: SpinBarrier::default(),
                tile_next: CacheLine(AtomicUsize::new(0)),
                mt_slot: UnsafeCell::new(MtSlot::default()),
                async_slot,
                async_cv,
                async_done,
                moe_ready,
                async_thread: Some(async_thread),
                pack_err: AtomicBool::new(false),
                unpack_err: AtomicBool::new(false),
                failed: AtomicBool::new(false),
                calls: AtomicU64::new(0),
                rows: AtomicU64::new(0),
                min_tokens: 32,
                fmt: WFmt::W8,
                placed_bytes: m * k + o * m,
                moe: vec![None],
                n_trunk_layers: 1,
                act_bytes: QWEN4_NPU_ACT_BYTES,
                out_bytes: QWEN4_NPU_OUT_BYTES,
                vtcm_bytes: 8 << 20,
                moe_slab_supported: false,
                moe_gather_rows_supported: false,
                moe_w4a8_supported: false,
                moe_w4a8_active: false.into(),
                hc_chain_supported,
                hc_pre_gated_supported,
                hc_swiglu_supported,
                batch_supported: false,
                hc_out_act_supported: false,
                w8a8_supported: false,
                w8a8_swiglu_supported: false,
                w8a8_active: false,
                w8a8_cfg: oxn::wfmt::W8a8Config::default(),
                shexp_w8a8_swiglu: false,
                moe_calls: AtomicU64::new(0),
                moe_cpu_retries: AtomicU64::new(0),
                moe_wait_failures: AtomicU64::new(0),
                moe_unpack_failures: AtomicU64::new(0),
                moe_experts: AtomicU64::new(0),
                moe_zero_copy_experts: AtomicU64::new(0),
                qsa_attn: QsaAttnState::default(),
            }
        };

        // Legacy skel without HC_CAP_CHAIN must report supports_hc_chain() == false.
        let legacy = build(oxn::MOE_CAP_FFN | oxn::MOE_CAP_PER_EXPERT_WSLOT);
        assert!(!legacy.supports_hc_chain());

        // v0.4.1 skel with HC_CAP_CHAIN reports true and matches 2-op + f64 reference.
        let npu = build(oxn::MOE_CAP_FFN | oxn::MOE_CAP_PER_EXPERT_WSLOT | oxn::HC_CAP_CHAIN);
        assert!(npu.supports_hc_chain());

        let mut xn = vec![0.0f32; t * k];
        for (i, v) in xn.iter_mut().enumerate() {
            *v = ((i * 23) % 97) as f32 * 0.018 - 0.85;
        }

        // Reference: 2-op path (eval hc_down -> scale(0.25)*SiLU -> eval hc_up -> exact f64 hc_pre_gated)
        let mut lo_raw = vec![0.0f32; t * m];
        npu.eval("blk.0.hc_attn_down.weight", k, m, t, &xn, &mut lo_raw)
            .unwrap();
        let lo: Vec<f32> = lo_raw
            .iter()
            .map(|&v| {
                let g = 0.25f32 * v;
                g / (1.0f32 + (-g).exp())
            })
            .collect();
        let mut gate_ref = vec![0.0f32; t * o];
        npu.eval("blk.0.hc_attn_up.weight", m, o, t, &lo, &mut gate_ref)
            .unwrap();
        let mut mixed_ref = vec![0.0f32; t * embd];
        for tok in 0..t {
            for d in 0..embd {
                let mut acc = 0.0f64;
                for s in 0..hc {
                    let xv = xn[(tok * hc + s) * embd + d] as f64;
                    let gv = gate_ref[tok * o + s * embd + d] as f64;
                    acc += xv / (1.0 + (-gv).exp());
                }
                mixed_ref[tok * embd + d] = (0.25 * acc) as f32;
            }
        }

        let cd = std::ffi::CString::new("blk.0.hc_attn_down.weight").unwrap();
        let cu = std::ffi::CString::new("blk.0.hc_attn_up.weight").unwrap();
        let mut first_fused = Vec::new();
        for &nth in &[1usize, 8usize] {
            // 1. Sync phase
            let mut mixed_sync = vec![0.0f32; t * embd];
            let m_addr = mixed_sync.as_mut_ptr() as usize;
            std::thread::scope(|sc| {
                for ith in 0..nth {
                    let npu_ref = &npu;
                    let xn_ref = &xn;
                    let cd_ref = &cd;
                    let cu_ref = &cu;
                    sc.spawn(move || {
                        let rc = unsafe {
                            npu_hc_chain_cb(
                                crate::graph::FG_HC_CHAIN_SYNC,
                                cd_ref.as_ptr(),
                                cu_ref.as_ptr(),
                                k as i64,
                                m as i64,
                                embd as i64,
                                hc as i64,
                                t as i64,
                                xn_ref.as_ptr(),
                                m_addr as *mut f32,
                                ith as c_int,
                                nth as c_int,
                                (npu_ref as *const Qwen4NpuPrefill).cast_mut().cast(),
                            )
                        };
                        assert_eq!(rc, 0, "sync hc_chain failed rc={rc}");
                    });
                }
            });
            let max_d = mixed_sync
                .iter()
                .zip(mixed_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_d < 1e-5,
                "sync hc_chain max_d={max_d:.3e} exceeds 1e-5 (nth={nth})"
            );
            if first_fused.is_empty() {
                first_fused = mixed_sync.clone();
            } else {
                assert_eq!(
                    mixed_sync, first_fused,
                    "nth={nth} sync must match nth=1 bit-for-bit"
                );
            }

            // 2. Async launch + wait
            let mut mixed_async = vec![0.0f32; t * embd];
            let ma_addr = mixed_async.as_mut_ptr() as usize;
            std::thread::scope(|sc| {
                for ith in 0..nth {
                    let npu_ref = &npu;
                    let xn_ref = &xn;
                    let cd_ref = &cd;
                    let cu_ref = &cu;
                    sc.spawn(move || {
                        let rc = unsafe {
                            npu_hc_chain_cb(
                                crate::graph::FG_HC_CHAIN_LAUNCH,
                                cd_ref.as_ptr(),
                                cu_ref.as_ptr(),
                                k as i64,
                                m as i64,
                                embd as i64,
                                hc as i64,
                                t as i64,
                                xn_ref.as_ptr(),
                                std::ptr::null_mut(),
                                ith as c_int,
                                nth as c_int,
                                (npu_ref as *const Qwen4NpuPrefill).cast_mut().cast(),
                            )
                        };
                        assert_eq!(rc, 0, "async launch hc_chain failed rc={rc}");
                    });
                }
            });
            std::thread::scope(|sc| {
                for ith in 0..nth {
                    let npu_ref = &npu;
                    let xn_ref = &xn;
                    let cd_ref = &cd;
                    let cu_ref = &cu;
                    sc.spawn(move || {
                        let rc = unsafe {
                            npu_hc_chain_cb(
                                crate::graph::FG_HC_CHAIN_WAIT,
                                cd_ref.as_ptr(),
                                cu_ref.as_ptr(),
                                k as i64,
                                m as i64,
                                embd as i64,
                                hc as i64,
                                t as i64,
                                xn_ref.as_ptr(),
                                ma_addr as *mut f32,
                                ith as c_int,
                                nth as c_int,
                                (npu_ref as *const Qwen4NpuPrefill).cast_mut().cast(),
                            )
                        };
                        assert!(rc >= 0, "async wait hc_chain failed rc={rc}");
                    });
                }
            });
            assert_eq!(
                mixed_async, first_fused,
                "nth={nth} async hc_chain must match sync bit-for-bit"
            );
        }

        // Nonfinite activation must fail cleanly and latch fallback.
        xn[0] = f32::NAN;
        let mut mixed_bad = vec![0.0f32; t * embd];
        let mb_addr = mixed_bad.as_mut_ptr() as usize;
        std::thread::scope(|sc| {
            for ith in 0..4usize {
                let npu_ref = &npu;
                let xn_ref = &xn;
                let cd_ref = &cd;
                let cu_ref = &cu;
                sc.spawn(move || {
                    let rc = unsafe {
                        npu_hc_chain_cb(
                            crate::graph::FG_HC_CHAIN_SYNC,
                            cd_ref.as_ptr(),
                            cu_ref.as_ptr(),
                            k as i64,
                            m as i64,
                            embd as i64,
                            hc as i64,
                            t as i64,
                            xn_ref.as_ptr(),
                            mb_addr as *mut f32,
                            ith as c_int,
                            4,
                            (npu_ref as *const Qwen4NpuPrefill).cast_mut().cast(),
                        )
                    };
                    assert_ne!(rc, 0);
                });
            }
        });
        assert!(npu.failed.load(Ordering::Acquire));
    }

    #[test]
    fn spin_barrier_futex_and_kv_idx_candidates() {
        // 1. Multi-threaded futex wait_yield stress (no lost wakeups / deadlocks across 64 rounds x 8 threads).
        let bar = SpinBarrier::default();
        let sum = AtomicUsize::new(0);
        let nth = 8usize;
        std::thread::scope(|sc| {
            for ith in 0..nth {
                let bar_ref = &bar;
                let sum_ref = &sum;
                sc.spawn(move || {
                    for r in 0..64usize {
                        if ith == 0 && (r % 4) == 0 {
                            // Force worker threads past spin budget into futex sleep.
                            std::thread::sleep(std::time::Duration::from_micros(40));
                        }
                        sum_ref.fetch_add(1, Ordering::Relaxed);
                        bar_ref.wait_yield(nth);
                        assert_eq!(sum_ref.load(Ordering::Acquire), (r + 1) * nth);
                        bar_ref.wait(nth);
                    }
                });
            }
        });
        assert_eq!(sum.load(Ordering::Relaxed), 64 * nth);

        // 2. Fused QSA attn_kv_index_qk candidate detection (enabled for layers 0..39, standalone for blk.40).
        let mk = |name: &str, shape: &[u64]| TensorInfo {
            name: name.to_string(),
            shape: shape.to_vec(),
            ty: GgmlType::Q8_0,
            offset: 0,
        };
        assert!(is_candidate_tensor(&mk(
            "blk.3.attn_k.weight",
            &[2048, 512]
        )));
        assert!(is_candidate_tensor(&mk(
            "blk.3.attn_v.weight",
            &[2048, 512]
        )));
        assert!(is_candidate_tensor(&mk(
            "blk.3.indexer.q_proj.weight",
            &[2048, 512]
        )));
        assert!(is_candidate_tensor(&mk(
            "blk.3.indexer.k_proj.weight",
            &[2048, 128]
        )));
        assert_eq!(
            candidate_priority(&mk("blk.3.attn_k.weight", &[2048, 512])),
            2
        );
        assert_eq!(
            candidate_priority(&mk("blk.3.indexer.k_proj.weight", &[2048, 128])),
            2
        );
        assert!(!is_mtp_catchup_candidate(&mk(
            "blk.40.indexer.q_proj.weight",
            &[2048, 512]
        )));
    }

    #[test]
    fn hc_pre_gated_and_shexp_swiglu_chain_parity() {
        let embd = 64usize;
        let hc = 4usize;
        let k_hc = hc * embd; // 256
        let m_hc = 64usize;
        let o_hc = k_hc; // 256
        let t = 45usize; // non-multiple-of-32 tail

        let k_se = 256usize;
        let m_se = 64usize;
        let o_se = 256usize;

        let (raw_dn, _) = make_q8_0_matrix(m_hc, k_hc);
        let (raw_up, _) = make_q8_0_matrix(o_hc, m_hc);
        let (raw_gu, _) = make_q8_0_matrix(2 * m_se, k_se);
        let (raw_sd, _) = make_q8_0_matrix(o_se, m_se);

        let build = |caps: u32| {
            let mut ctx = NpuCtx::new(
                Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, caps)),
                NpuConfig {
                    budget_bytes: 32 << 20,
                    kc_max: 0,
                    ycol: true,
                    pack_threads: 1,
                    cpu_rows_pct: 0,
                    weights: WFmt::W8,
                    max_blob_bytes: 32 << 20,
                    act_bytes: 0,
                    out_bytes: 0,
                    audit: false,
                },
            )
            .unwrap();
            let hc_chain_supported = ctx.supports_hc_chain();
            let hc_pre_gated_supported = ctx.supports_hc_pre_gated();
            let hc_swiglu_supported = ctx.supports_hc_swiglu();
            let mut linears = HashMap::new();
            linears.insert(
                "blk.0.hc_attn_down.weight".to_string(),
                ctx.add_linear("blk.0.hc_attn_down.weight", &raw_dn, m_hc, k_hc, None)
                    .unwrap()
                    .unwrap(),
            );
            linears.insert(
                "blk.0.hc_attn_up.weight".to_string(),
                ctx.add_linear("blk.0.hc_attn_up.weight", &raw_up, o_hc, m_hc, None)
                    .unwrap()
                    .unwrap(),
            );
            linears.insert(
                "blk.0.ffn_gate_up_shexp.fused".to_string(),
                ctx.add_linear(
                    "blk.0.ffn_gate_up_shexp.fused",
                    &raw_gu,
                    2 * m_se,
                    k_se,
                    None,
                )
                .unwrap()
                .unwrap(),
            );
            linears.insert(
                "blk.0.ffn_down_shexp.weight".to_string(),
                ctx.add_linear("blk.0.ffn_down_shexp.weight", &raw_sd, o_se, m_se, None)
                    .unwrap()
                    .unwrap(),
            );
            let act_bufs = Qwen4NpuPrefill::collect_act_bufs(&ctx);
            let ctx = Arc::new(Mutex::new(ctx));
            let (async_slot, async_cv, async_done, moe_ready, async_thread) =
                Qwen4NpuPrefill::spawn_async_worker(Arc::clone(&ctx), None);
            Qwen4NpuPrefill {
                ctx,
                act_bufs,
                next_act_buf: vec![CacheLine(AtomicUsize::new(0))],
                last_dense_session: AtomicUsize::new(0),
                direct_act_enabled: hc_pre_gated_supported,
                direct_act: DirectActSlot::default(),
                direct_act_hits: AtomicU64::new(0),
                hc_out_buf: vec![None],
                hc_out_cache: [HcOutActSlot::default(), HcOutActSlot::default()],
                hc_out_pending: HcOutPending::default(),
                hc_out_act_hits: AtomicU64::new(0),
                pd_usage: Arc::new(PdUsage::new(1)),
                linears,
                mt_bar: SpinBarrier::default(),
                tile_next: CacheLine(AtomicUsize::new(0)),
                mt_slot: UnsafeCell::new(MtSlot::default()),
                async_slot,
                async_cv,
                async_done,
                moe_ready,
                async_thread: Some(async_thread),
                pack_err: AtomicBool::new(false),
                unpack_err: AtomicBool::new(false),
                failed: AtomicBool::new(false),
                calls: AtomicU64::new(0),
                rows: AtomicU64::new(0),
                min_tokens: 32,
                fmt: WFmt::W8,
                placed_bytes: 0,
                moe: vec![None],
                n_trunk_layers: 1,
                act_bytes: QWEN4_NPU_ACT_BYTES,
                out_bytes: QWEN4_NPU_OUT_BYTES,
                vtcm_bytes: 8 << 20,
                moe_slab_supported: false,
                moe_gather_rows_supported: false,
                moe_w4a8_supported: false,
                moe_w4a8_active: false.into(),
                hc_chain_supported,
                hc_pre_gated_supported,
                hc_swiglu_supported,
                batch_supported: false,
                hc_out_act_supported: false,
                w8a8_supported: false,
                w8a8_swiglu_supported: false,
                w8a8_active: false,
                w8a8_cfg: oxn::wfmt::W8a8Config::default(),
                shexp_w8a8_swiglu: false,
                moe_calls: AtomicU64::new(0),
                moe_cpu_retries: AtomicU64::new(0),
                moe_wait_failures: AtomicU64::new(0),
                moe_unpack_failures: AtomicU64::new(0),
                moe_experts: AtomicU64::new(0),
                moe_zero_copy_experts: AtomicU64::new(0),
                qsa_attn: QsaAttnState::default(),
            }
        };

        // Legacy v0.4.2 caps (0x0f) lack PRE_GATED and SWIGLU.
        let legacy = build(0x0fu32);
        assert!(legacy.supports_hc_chain());
        assert!(!legacy.supports_hc_pre_gated());
        assert!(!legacy.supports_hc_swiglu());

        // Wave 4A caps (0x3f) advertise both.
        let npu = build(0x3fu32);
        assert!(npu.supports_hc_pre_gated());
        assert!(npu.supports_hc_swiglu());

        let mut xn = vec![0.0f32; t * k_hc];
        for (i, v) in xn.iter_mut().enumerate() {
            *v = ((i * 23) % 97) as f32 * 0.018 - 0.85;
        }

        // 1. Reference via legacy HC_CHAIN (pre_gated=false) vs Wave 4A HC_F_PRE_GATED
        let cd = std::ffi::CString::new("blk.0.hc_attn_down.weight").unwrap();
        let cu = std::ffi::CString::new("blk.0.hc_attn_up.weight").unwrap();
        let mut mixed_legacy = vec![0.0f32; t * embd];
        let rc = unsafe {
            npu_hc_chain_cb(
                crate::graph::FG_HC_CHAIN_SYNC,
                cd.as_ptr(),
                cu.as_ptr(),
                k_hc as i64,
                m_hc as i64,
                embd as i64,
                hc as i64,
                t as i64,
                xn.as_ptr(),
                mixed_legacy.as_mut_ptr(),
                0,
                1,
                (&legacy as *const Qwen4NpuPrefill).cast_mut().cast(),
            )
        };
        assert_eq!(rc, 0);

        for &nth in &[1usize, 8usize] {
            let mut mixed_sync = vec![0.0f32; t * embd];
            let ms_addr = mixed_sync.as_mut_ptr() as usize;
            std::thread::scope(|sc| {
                for ith in 0..nth {
                    let npu_ref = &npu;
                    let xn_ref = &xn;
                    let cd_ref = &cd;
                    let cu_ref = &cu;
                    sc.spawn(move || {
                        let r = unsafe {
                            npu_hc_chain_cb(
                                crate::graph::FG_HC_CHAIN_SYNC,
                                cd_ref.as_ptr(),
                                cu_ref.as_ptr(),
                                k_hc as i64,
                                m_hc as i64,
                                embd as i64,
                                hc as i64,
                                t as i64,
                                xn_ref.as_ptr(),
                                ms_addr as *mut f32,
                                ith as c_int,
                                nth as c_int,
                                (npu_ref as *const Qwen4NpuPrefill).cast_mut().cast(),
                            )
                        };
                        assert_eq!(r, 0);
                    });
                }
            });
            let mut mixed_async = vec![0.0f32; t * embd];
            let ma_addr = mixed_async.as_mut_ptr() as usize;
            std::thread::scope(|sc| {
                for ith in 0..nth {
                    let npu_ref = &npu;
                    let xn_ref = &xn;
                    let cd_ref = &cd;
                    let cu_ref = &cu;
                    sc.spawn(move || {
                        let r = unsafe {
                            npu_hc_chain_cb(
                                crate::graph::FG_HC_CHAIN_LAUNCH,
                                cd_ref.as_ptr(),
                                cu_ref.as_ptr(),
                                k_hc as i64,
                                m_hc as i64,
                                embd as i64,
                                hc as i64,
                                t as i64,
                                xn_ref.as_ptr(),
                                std::ptr::null_mut(),
                                ith as c_int,
                                nth as c_int,
                                (npu_ref as *const Qwen4NpuPrefill).cast_mut().cast(),
                            )
                        };
                        assert_eq!(r, 0);
                    });
                }
            });
            std::thread::scope(|sc| {
                for ith in 0..nth {
                    let npu_ref = &npu;
                    let xn_ref = &xn;
                    let cd_ref = &cd;
                    let cu_ref = &cu;
                    sc.spawn(move || {
                        let r = unsafe {
                            npu_hc_chain_cb(
                                crate::graph::FG_HC_CHAIN_WAIT,
                                cd_ref.as_ptr(),
                                cu_ref.as_ptr(),
                                k_hc as i64,
                                m_hc as i64,
                                embd as i64,
                                hc as i64,
                                t as i64,
                                xn_ref.as_ptr(),
                                ma_addr as *mut f32,
                                ith as c_int,
                                nth as c_int,
                                (npu_ref as *const Qwen4NpuPrefill).cast_mut().cast(),
                            )
                        };
                        assert!(r >= 0);
                    });
                }
            });
            assert_eq!(mixed_async, mixed_sync);
            let max_d = mixed_sync
                .iter()
                .zip(mixed_legacy.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_d < 5e-4,
                "PRE_GATED max_d={max_d:.3e} vs legacy (nth={nth})"
            );
        }

        // 2. Shared-expert SwiGLU chain parity (launch_shexp_chain_mt + wait_shexp_chain_mt)
        let mut gu_ref = vec![0.0f32; t * 2 * m_se];
        npu.eval(
            "blk.0.ffn_gate_up_shexp.fused",
            k_se,
            2 * m_se,
            t,
            &xn,
            &mut gu_ref,
        )
        .unwrap();
        let mut sw_act = vec![0.0f32; t * m_se];
        for tok in 0..t {
            for j in 0..m_se {
                let g = gu_ref[tok * (2 * m_se) + j];
                let u = gu_ref[tok * (2 * m_se) + m_se + j];
                sw_act[tok * m_se + j] = (g / (1.0f32 + (-g).exp())) * u;
            }
        }
        let mut se_ref = vec![0.0f32; t * o_se];
        npu.eval(
            "blk.0.ffn_down_shexp.weight",
            m_se,
            o_se,
            t,
            &sw_act,
            &mut se_ref,
        )
        .unwrap();

        for &nth in &[1usize, 8usize] {
            let mut se_got = vec![0.0f32; t * o_se];
            let sg_addr = se_got.as_mut_ptr() as usize;
            std::thread::scope(|sc| {
                for ith in 0..nth {
                    let npu_ref = &npu;
                    let xn_ref = &xn;
                    sc.spawn(move || {
                        npu_ref
                            .launch_shexp_chain_mt(
                                "blk.0.ffn_gate_up_shexp.fused",
                                "blk.0.ffn_down_shexp.weight",
                                k_se,
                                m_se,
                                o_se,
                                t,
                                xn_ref,
                                ith,
                                nth,
                            )
                            .unwrap();
                    });
                }
            });
            std::thread::scope(|sc| {
                for ith in 0..nth {
                    let npu_ref = &npu;
                    sc.spawn(move || {
                        let w = npu_ref
                            .wait_shexp_chain_mt(o_se, t, sg_addr as *mut f32, ith, nth)
                            .unwrap();
                        assert!(w >= 0);
                    });
                }
            });
            let max_d = se_got
                .iter()
                .zip(se_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_d < 1e-5,
                "shexp_chain max_d={max_d:.3e} vs 2-GEMM + SwiGLU (nth={nth})"
            );
        }

        // 3. Wave 5A FFI `npu_shexp_chain_cb` + `act[0]/act[1]` ping-pong + `Direct-to-NpuAct`
        //    bit-identical parity & NaN/Inf overflow guard at nth=1 and nth=8!
        let c_gu = std::ffi::CString::new("blk.0.ffn_gate_up_shexp.fused").unwrap();
        let c_sd = std::ffi::CString::new("blk.0.ffn_down_shexp.weight").unwrap();
        let c_hd = std::ffi::CString::new("blk.0.hc_attn_down.weight").unwrap();
        let c_hu = std::ffi::CString::new("blk.0.hc_attn_up.weight").unwrap();
        for &nth in &[1usize, 8usize] {
            // 3a. npu_shexp_chain_cb launch + wait parity
            let mut se_cb = vec![0.0f32; t * o_se];
            let se_addr = se_cb.as_mut_ptr() as usize;
            std::thread::scope(|sc| {
                for ith in 0..nth {
                    let npu_ref = &npu;
                    let xn_ref = &xn;
                    let gu_ref = &c_gu;
                    let sd_ref = &c_sd;
                    sc.spawn(move || {
                        let rc = unsafe {
                            npu_shexp_chain_cb(
                                crate::graph::FG_SHEXP_CHAIN_LAUNCH,
                                gu_ref.as_ptr(),
                                sd_ref.as_ptr(),
                                k_se as i64,
                                m_se as i64,
                                o_se as i64,
                                t as i64,
                                xn_ref.as_ptr(),
                                std::ptr::null_mut(),
                                ith as c_int,
                                nth as c_int,
                                (npu_ref as *const Qwen4NpuPrefill).cast_mut().cast(),
                            )
                        };
                        assert_eq!(rc, 0);
                    });
                }
            });
            std::thread::scope(|sc| {
                for ith in 0..nth {
                    let npu_ref = &npu;
                    let gu_ref = &c_gu;
                    let sd_ref = &c_sd;
                    sc.spawn(move || {
                        let rc = unsafe {
                            npu_shexp_chain_cb(
                                crate::graph::FG_SHEXP_CHAIN_WAIT,
                                gu_ref.as_ptr(),
                                sd_ref.as_ptr(),
                                k_se as i64,
                                m_se as i64,
                                o_se as i64,
                                t as i64,
                                std::ptr::null(),
                                se_addr as *mut f32,
                                ith as c_int,
                                nth as c_int,
                                (npu_ref as *const Qwen4NpuPrefill).cast_mut().cast(),
                            )
                        };
                        assert!(rc >= 0);
                    });
                }
            });
            let max_d = se_cb
                .iter()
                .zip(se_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_d < 1e-5,
                "npu_shexp_chain_cb max_d={max_d:.3e} (nth={nth})"
            );

            // 3b. Direct-to-NpuAct parity vs standard pack_slice path (exact bitwise equality!)
            let mut mixed_std = vec![0.0f32; t * embd];
            let mstd_addr = mixed_std.as_mut_ptr() as usize;
            std::thread::scope(|sc| {
                for ith in 0..nth {
                    let npu_ref = &npu;
                    let xn_ref = &xn;
                    let cd_ref = &c_hd;
                    let cu_ref = &c_hu;
                    sc.spawn(move || {
                        let rc = unsafe {
                            npu_hc_chain_cb(
                                crate::graph::FG_HC_CHAIN_LAUNCH,
                                cd_ref.as_ptr(),
                                cu_ref.as_ptr(),
                                k_hc as i64,
                                m_hc as i64,
                                embd as i64,
                                hc as i64,
                                t as i64,
                                xn_ref.as_ptr(),
                                std::ptr::null_mut(),
                                ith as c_int,
                                nth as c_int,
                                (npu_ref as *const Qwen4NpuPrefill).cast_mut().cast(),
                            )
                        };
                        assert_eq!(rc, 0);
                    });
                }
            });
            std::thread::scope(|sc| {
                for ith in 0..nth {
                    let npu_ref = &npu;
                    let xn_ref = &xn;
                    let cd_ref = &c_hd;
                    let cu_ref = &c_hu;
                    sc.spawn(move || {
                        let rc = unsafe {
                            npu_hc_chain_cb(
                                crate::graph::FG_HC_CHAIN_WAIT,
                                cd_ref.as_ptr(),
                                cu_ref.as_ptr(),
                                k_hc as i64,
                                m_hc as i64,
                                embd as i64,
                                hc as i64,
                                t as i64,
                                xn_ref.as_ptr(),
                                mstd_addr as *mut f32,
                                ith as c_int,
                                nth as c_int,
                                (npu_ref as *const Qwen4NpuPrefill).cast_mut().cast(),
                            )
                        };
                        assert!(rc >= 0);
                    });
                }
            });

            // Now acquire direct act[next_buf] via npu_direct_act_cb, pack directly into act_ptr,
            // pass a POISONED xn_dummy buffer (to prove launch_hc_chain_mt NEVER reads xn_dummy!),
            // and verify BITWISE equality with mixed_std + direct_act_hits incremented!
            let hits_before = npu.direct_act_hits();
            let xn_poison = vec![f32::NAN; t * k_hc];
            let xn_key = xn_poison.as_ptr() as usize;
            let lay = oxn::tiles::ActLayout::new(t, k_hc, k_hc);
            std::thread::scope(|sc| {
                for ith in 0..nth {
                    let npu_ref = &npu;
                    let xn_ref = &xn;
                    sc.spawn(move || {
                        let mut act_ptr: *mut u16 = std::ptr::null_mut();
                        let mut ov_ptr: *mut u8 = std::ptr::null_mut();
                        let rc = unsafe {
                            npu_direct_act_cb(
                                crate::graph::FG_DIRECT_ACT_ACQUIRE,
                                xn_key,
                                t as i64,
                                k_hc as i64,
                                &mut act_ptr,
                                &mut ov_ptr,
                                std::ptr::null_mut(),
                                ith as c_int,
                                nth as c_int,
                                (npu_ref as *const Qwen4NpuPrefill).cast_mut().cast(),
                            )
                        };
                        assert_eq!(rc, 0);
                        assert!(!act_ptr.is_null() && !ov_ptr.is_null());
                        // Write disjoint rows from `xn` directly into `act_ptr`.
                        let r0 = t * ith / nth;
                        let r1 = t * (ith + 1) / nth;
                        for r in r0..r1 {
                            unsafe {
                                assert!(oxn::tiles::write_act_row_checked(
                                    act_ptr,
                                    &lay,
                                    r,
                                    0,
                                    &xn_ref[r * k_hc..(r + 1) * k_hc]
                                ));
                            }
                        }
                    });
                }
            });

            let mut mixed_direct = vec![0.0f32; t * embd];
            let mdir_addr = mixed_direct.as_mut_ptr() as usize;
            std::thread::scope(|sc| {
                for ith in 0..nth {
                    let npu_ref = &npu;
                    let xp_ref = &xn_poison;
                    let cd_ref = &c_hd;
                    let cu_ref = &c_hu;
                    sc.spawn(move || {
                        let rc = unsafe {
                            npu_hc_chain_cb(
                                crate::graph::FG_HC_CHAIN_LAUNCH,
                                cd_ref.as_ptr(),
                                cu_ref.as_ptr(),
                                k_hc as i64,
                                m_hc as i64,
                                embd as i64,
                                hc as i64,
                                t as i64,
                                xp_ref.as_ptr(),
                                std::ptr::null_mut(),
                                ith as c_int,
                                nth as c_int,
                                (npu_ref as *const Qwen4NpuPrefill).cast_mut().cast(),
                            )
                        };
                        assert_eq!(rc, 0);
                    });
                }
            });
            std::thread::scope(|sc| {
                for ith in 0..nth {
                    let npu_ref = &npu;
                    let xp_ref = &xn_poison;
                    let cd_ref = &c_hd;
                    let cu_ref = &c_hu;
                    sc.spawn(move || {
                        let rc = unsafe {
                            npu_hc_chain_cb(
                                crate::graph::FG_HC_CHAIN_WAIT,
                                cd_ref.as_ptr(),
                                cu_ref.as_ptr(),
                                k_hc as i64,
                                m_hc as i64,
                                embd as i64,
                                hc as i64,
                                t as i64,
                                xp_ref.as_ptr(),
                                mdir_addr as *mut f32,
                                ith as c_int,
                                nth as c_int,
                                (npu_ref as *const Qwen4NpuPrefill).cast_mut().cast(),
                            )
                        };
                        assert!(rc >= 0);
                    });
                }
            });
            assert_eq!(npu.direct_act_hits(), hits_before + 1);
            assert_eq!(
                mixed_direct, mixed_std,
                "Direct-to-NpuAct must be bitwise identical to pack_slice (nth={nth})"
            );
        }

        // 3c. Direct-to-NpuAct overflow guard must reject and latch failed cleanly.
        let xn_ov = vec![0.0f32; t * k_hc];
        let mut act_ptr: *mut u16 = std::ptr::null_mut();
        let mut ov_ptr: *mut u8 = std::ptr::null_mut();
        assert_eq!(
            unsafe {
                npu_direct_act_cb(
                    crate::graph::FG_DIRECT_ACT_ACQUIRE,
                    xn_ov.as_ptr() as usize,
                    t as i64,
                    k_hc as i64,
                    &mut act_ptr,
                    &mut ov_ptr,
                    std::ptr::null_mut(),
                    0,
                    1,
                    (&npu as *const Qwen4NpuPrefill).cast_mut().cast(),
                )
            },
            0
        );
        unsafe { *ov_ptr = 1 };
        let rc_ov = unsafe {
            npu_hc_chain_cb(
                crate::graph::FG_HC_CHAIN_LAUNCH,
                c_hd.as_ptr(),
                c_hu.as_ptr(),
                k_hc as i64,
                m_hc as i64,
                embd as i64,
                hc as i64,
                t as i64,
                xn_ov.as_ptr(),
                std::ptr::null_mut(),
                0,
                1,
                (&npu as *const Qwen4NpuPrefill).cast_mut().cast(),
            )
        };
        assert_ne!(rc_ov, 0, "Direct-to-NpuAct overflow guard must fail launch");
        assert!(npu.failed.load(Ordering::Acquire));
    }

    #[test]
    fn bounded_backend_forwards_all_wave5_capabilities_and_methods() {
        // 1. Zero-cap backend: every capability bit reports false.
        let mut be_zero = BoundedBackend {
            inner: Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, 0)),
            usage: Arc::new(PdUsage::new(1)),
        };
        assert!(!be_zero.supports_moe_ffn());
        assert!(!be_zero.supports_moe_ffn_slab());
        assert!(!be_zero.supports_moe_ffn_q6k());
        assert!(!be_zero.supports_hc_chain());
        assert!(!be_zero.supports_hc_pre_gated());
        assert!(!be_zero.supports_hc_swiglu());
        assert!(!be_zero.supports_gemm_native_quant());
        assert!(!be_zero.supports_batch());
        assert!(!be_zero.supports_full_pass());
        assert!(!be_zero.supports_w8a8());
        assert!(!be_zero.supports_hc_out_act());

        // 2. Full Wave 5 CAPS_ALL backend: every single capability bit AND method forwards cleanly.
        let mut be_all = BoundedBackend {
            inner: Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL)),
            usage: Arc::new(PdUsage::new(1)),
        };
        assert!(be_all.supports_moe_ffn());
        assert!(be_all.supports_moe_ffn_slab());
        assert!(be_all.supports_moe_ffn_q6k());
        assert!(be_all.supports_hc_chain());
        assert!(be_all.supports_hc_pre_gated());
        assert!(be_all.supports_hc_swiglu());
        assert!(be_all.supports_gemm_native_quant());
        assert!(be_all.supports_batch());
        assert!(be_all.supports_full_pass());
        assert!(be_all.supports_w8a8());
        assert!(be_all.supports_hc_out_act());

        // 3. Exercise `gemm_w8a8` and `batch` end-to-end through `NpuCtx<BoundedBackend>`.
        let mut ctx = NpuCtx::new(
            Box::new(be_all),
            NpuConfig {
                budget_bytes: 64 << 20,
                kc_max: 0,
                ycol: true,
                pack_threads: 2,
                cpu_rows_pct: 0,
                weights: WFmt::W8,
                max_blob_bytes: 32 << 20,
                audit: false,
                act_bytes: 1 << 20,
                out_bytes: 1 << 20,
            },
        )
        .unwrap();
        assert!(ctx.supports_moe_ffn_q6k());
        assert!(ctx.supports_gemm_native_quant());
        assert!(ctx.supports_batch());
        assert!(ctx.supports_w8a8());
        assert!(ctx.supports_hc_out_act());

        struct ConstRows {
            o: usize,
            k: usize,
        }
        impl WeightRows for ConstRows {
            fn shape(&self) -> (usize, usize) {
                (self.o, self.k)
            }
            fn read_row(&self, row: usize, dst: &mut [f32]) -> Result<(), String> {
                for (i, v) in dst.iter_mut().enumerate() {
                    *v = (((row + i) % 13) as f32 - 6.0) * 0.01;
                }
                Ok(())
            }
        }
        let lin_w8a8 = ctx
            .add_linear_w8a8_rows("w8a8_fwd", &ConstRows { o: 64, k: 256 }, 128, true, false)
            .unwrap()
            .unwrap();
        let act = ctx.act(0, 0, 32, 256, 256).unwrap();
        for r in 0..32 {
            let row = vec![0.1f32; 256];
            unsafe { act.put(r, 0, &row) };
        }
        let out_w8a8 = ctx.run(&lin_w8a8, &act).unwrap();
        let mut got = vec![0.0f32; 64];
        unsafe { out_w8a8.row(0, 0, &mut got) };
        assert!(got.iter().all(|v| v.is_finite()));

        // Direct `run_batch_cmds` through `BoundedBackend::batch`.
        let cmd = oxn::BatchCmd::gemm_w8a8(&oxn::GemmW8a8Args {
            x_slot: act.slot,
            x_off: act.buf_off,
            w_slot: lin_w8a8.blobs[0].slot,
            w_off: lin_w8a8.blobs[0].off,
            y_slot: ctx.out_buf_info(0).unwrap().slot,
            y_off: 0,
            t: 32,
            k: 256,
            o: 64,
            k_blk: 128,
            flags: oxn::W8A8_F_YCOL | oxn::W8A8_F_X_TILES | oxn::W8A8_F_FWHT64,
            shift_plus_1: 0,
            vtcm_cap: 0,
        });
        let st = ctx.run_batch_cmds(0, &[cmd]).unwrap();
        assert_eq!(st.r, 1);
    }

    #[test]
    fn wave18_ready_banks_never_hold_the_first_launch() {
        let job = |session, d_off| MoeDispatch {
            session,
            first: oxn::MoeFfnArgs {
                d_off,
                ..Default::default()
            },
            split: None,
            next_bank: None,
            next_split: None,
        };
        for (claimed, session) in [(false, 0), (true, 0), (false, 1)] {
            let mut s = AsyncSlot::default();
            s.enqueue_moe(job(0, 0), Some(0));
            assert_eq!(s.moe_queue.len(), 1);
            if claimed {
                assert!(s.moe_queue.pop_front().unwrap().next_bank.is_none());
            }
            s.enqueue_moe(job(session, 128), Some(1));
            let merged = !claimed && session == 0;
            assert_eq!(s.moe_in_flight, if merged { 1 } else { 2 });
            let tail = s.moe_queue.pop_back().unwrap();
            assert_eq!(tail.next_bank.is_some(), merged);
            assert_eq!(tail.next_bank.unwrap_or(tail.first).d_off, 128);
            assert!(!s.open_pair);
        }
    }

    #[test]
    fn wave17_qwen4_resident_w4a8_banks() {
        let npu = Qwen4NpuPrefill::open_for_moe_test(oxn::CAPS_ALL, 65536);
        let st = npu.moe_staging().unwrap();
        let bytes = oxn::moe_matrix_bytes(oxn::MOE_KIND_W4A8, 64, 64);
        assert!(6 * bytes <= st.w.len && st.x.len >= 4096 && st.d.len >= 256 && st.y.len >= 8192);
        // SAFETY: separate test slots with the extents checked above. No
        // worker reads these buffers until both banks have been initialized.
        let [a, b] = unsafe {
            for (n, mat) in std::slice::from_raw_parts_mut(st.w.ptr, 6 * bytes)
                .chunks_exact_mut(bytes)
                .enumerate()
            {
                let w: Vec<_> = (0..4096)
                    .map(|i| ((i * 17 + n * 9) % 31) as f32 / 128. - 0.12)
                    .collect();
                oxn::wfmt::pack_moe_w4a8_from_f32(mat, &w, 64, 64);
            }
            for (i, v) in std::slice::from_raw_parts_mut(st.x.ptr.cast::<u16>(), 2048)
                .iter_mut()
                .enumerate()
            {
                *v = oxn::tiles::f32_to_half((i % 23) as f32 / 32. - 0.25);
            }
            [0u32, 1].map(|i| {
                let d_off = i * 128;
                st.d.ptr.add(d_off as usize).cast::<oxn::MoeDesc>().write(
                    oxn::MoeDesc::with_wslot(
                        0,
                        st.w.slot,
                        i * u32::try_from(3 * bytes).unwrap(),
                        4096 * i,
                        1,
                    ),
                );
                oxn::MoeFfnArgs {
                    x_slot: st.x.slot,
                    y_slot: st.y.slot,
                    d_slot: st.d.slot,
                    d_off,
                    k: 64,
                    ff: 64,
                    experts: 1,
                    gate_kind: oxn::MOE_KIND_W4A8,
                    down_kind: oxn::MOE_KIND_W4A8,
                    flags: oxn::MOE_F_PER_EXPERT_WSLOT,
                    ..Default::default()
                }
            })
        };
        for args in [a, b] {
            npu.launch_moe_ffn(args).unwrap();
            npu.wait_moe_ffn().unwrap();
        }
        // SAFETY: both completions have been consumed and Y is idle.
        let reference = unsafe {
            let y = std::slice::from_raw_parts_mut(st.y.ptr, 8192);
            let copy = y.to_vec();
            y.fill(0xa5);
            copy
        };
        assert_ne!(&reference[..4096], &reference[4096..]);
        assert_eq!(npu.pd_usage.invocations.swap(0, Ordering::Relaxed), 2);
        if npu.full_pass_enabled() {
            npu.launch_moe_group(0, a, Some(b)).unwrap();
        } else {
            npu.launch_moe_ffn(a).unwrap();
            npu.launch_moe_ffn(b).unwrap();
        }
        npu.wait_moe_ffn().unwrap();
        npu.wait_moe_ffn().unwrap();
        assert_eq!(npu.moe_results_ready(), 0);
        let calls = if npu.full_pass_enabled() { 1 } else { 2 };
        assert_eq!(npu.pd_usage.invocations.swap(0, Ordering::Relaxed), calls);
        assert_eq!(npu.moe_calls(), 2 + calls as u64);
        // SAFETY: Y still belongs to this context and the worker is idle.
        assert_eq!(
            unsafe { std::slice::from_raw_parts(st.y.ptr, 8192) },
            reference
        );
        if npu.full_pass_enabled() {
            let bad = oxn::MoeFfnArgs { experts: 0, ..b };
            npu.launch_moe_group(0, a, Some(bad)).unwrap();
            assert!(npu.wait_moe_ffn().is_err());
            assert!(npu.wait_moe_ffn().is_err());
            assert_eq!(npu.moe_results_ready(), 0);
            assert_eq!(npu.pd_usage.invocations.load(Ordering::Relaxed), 1);
        }
    }

    #[test]
    fn wave17_qwen4_layer() {
        struct Rows(usize, usize);
        impl oxn::linear::WeightRows for Rows {
            fn shape(&self) -> (usize, usize) {
                (self.0, 64)
            }
            fn read_row(&self, r: usize, d: &mut [f32]) -> Result<(), String> {
                for (i, x) in d.iter_mut().enumerate() {
                    *x = ((i * 3 + r * 7 + self.1) % 23) as f32 / 128. - 0.0859375;
                }
                Ok(())
            }
        }
        let mut npu = Qwen4NpuPrefill::open_for_moe_test(oxn::CAPS_ALL, 65536);
        npu.shexp_w8a8_swiglu = true;
        npu.hc_out_act_supported = true;
        let ha = "blk.0.hc_attn_down.weight";
        let hf = "blk.0.hc_ffn_down.weight";
        let up = "blk.0.hc_attn_up.weight";
        let kvi = "blk.0.attn_kv_index_qk.fused";
        let q = "blk.0.attn_q.weight";
        let gu = "blk.0.ffn_gate_up_shexp.fused";
        let down = "blk.0.ffn_down_shexp.weight";
        let xn: Vec<_> = (0..32 * 256).map(|i| (i % 53) as f32 / 64. - 0.4).collect();
        let mut expected = vec![vec![0f32; 32 * 64]; 5];
        {
            let mut ctx = npu.ctx.lock().unwrap();
            npu.hc_out_buf[0] = Some(ctx.alloc_aux_buf(0, 8192).unwrap());
            for (name, o, k) in [(ha, 32, 256), (hf, 32, 256), (up, 256, 32)] {
                let raw = make_q8_0_matrix(o, k).0;
                npu.linears.insert(
                    name.into(),
                    ctx.add_linear_w8_on_session(name, &raw, o, k, None, None)
                        .unwrap()
                        .unwrap(),
                );
            }
            for (seed, name) in [kvi, q, gu, down].into_iter().enumerate() {
                let rows = Rows(if name == gu { 128 } else { 64 }, seed);
                npu.linears.insert(
                    name.into(),
                    ctx.add_linear_w8a8_rows(name, &rows, 64, true, false)
                        .unwrap()
                        .unwrap(),
                );
            }
            let act = ctx.act(0, 0, 32, 256, 256).unwrap();
            assert!(Qwen4NpuPrefill::pack_slice(&act, 256, 32, &xn, None));
            let lin = &npu.linears;
            let unpack = |out: NpuOut, dst: &mut Vec<f32>| {
                assert!(Qwen4NpuPrefill::unpack_ptr_slice(
                    &out,
                    64,
                    32,
                    dst.as_mut_ptr(),
                    None
                ));
            };
            let mix = ctx.act(0, 1, 32, 64, 64).unwrap();
            unpack(
                ctx.hc_chain_to_act(&lin[ha], &lin[up], &act, 0.25, true, &mix)
                    .unwrap(),
                &mut expected[0],
            );
            unpack(ctx.run(&lin[kvi], &mix).unwrap(), &mut expected[1]);
            unpack(ctx.run(&lin[q], &mix).unwrap(), &mut expected[2]);
            unpack(
                ctx.hc_chain_to_act(&lin[hf], &lin[up], &act, 0.125, true, &mix)
                    .unwrap(),
                &mut expected[3],
            );
            let h = ctx.act(0, 0, 32, 64, 64).unwrap();
            let b = lin[gu].blobs[0];
            ctx.run_w8a8(
                0,
                &oxn::GemmW8a8Args {
                    x_slot: mix.slot,
                    w_slot: b.slot,
                    w_off: b.off,
                    y_slot: h.slot,
                    t: 32,
                    k: 64,
                    o: 128,
                    k_blk: 64,
                    flags: oxn::W8A8_F_X_TILES | oxn::W8A8_F_FWHT64 | oxn::W8A8_F_SWIGLU,
                    ..Default::default()
                },
            )
            .unwrap();
            unpack(ctx.run(&lin[down], &h).unwrap(), &mut expected[4]);
            ctx.reset_step_stats();
        }
        let standalone = npu.pd_usage.invocations.swap(0, Ordering::Relaxed);
        let [mut a, mut b, mut c, mut d, mut e] = std::array::from_fn(|_| vec![0f32; 32 * 64]);
        npu.eval_hc_chain_and_two_linears_batch(
            ha,
            up,
            kvi,
            q,
            256,
            32,
            64,
            64,
            64,
            32,
            0.25,
            &xn,
            Some(&mut a),
            &mut b,
            &mut c,
        )
        .unwrap();
        npu.eval_hc_chain_and_shexp_batch(
            hf,
            up,
            gu,
            down,
            256,
            32,
            64,
            64,
            64,
            32,
            0.125,
            &xn,
            Some(&mut d),
            &mut e,
        )
        .unwrap();
        let calls = npu.pd_usage.invocations.load(Ordering::Relaxed);
        assert_eq!(standalone, 6);
        assert_eq!(calls, if npu.full_pass_enabled() { 2 } else { 3 });
        if npu.full_pass_enabled() {
            assert!(standalone >= calls * 3);
        }
        for (got, want) in [a, b, c, d, e].iter().zip(&expected) {
            assert!(want.iter().any(|&v| v != 0.0));
            assert!(got
                .iter()
                .zip(want)
                .all(|(x, y)| x.to_bits() == y.to_bits()));
        }
        // Replay the actual graph launch/wait order on the published HC mix.
        let mut attn = vec![0.; 32 * 64];
        npu.eval_hc_chain_and_two_linears_batch(
            ha,
            up,
            kvi,
            q,
            256,
            32,
            64,
            64,
            64,
            32,
            0.25,
            &xn,
            Some(&mut attn),
            &mut vec![0.; 32 * 64],
            &mut vec![0.; 32 * 64],
        )
        .unwrap();
        npu.pd_usage.invocations.store(0, Ordering::Relaxed);
        for (name, want) in [(kvi, &expected[1]), (q, &expected[2]), (q, &expected[2])] {
            let mut got = vec![0f32; 32 * 64];
            npu.launch_mt(name, 64, 64, 32, &attn, 0, 1).unwrap();
            npu.wait_mt(name, 64, 32, got.as_mut_ptr(), 0, 1).unwrap();
            assert!(got
                .iter()
                .zip(want)
                .all(|(x, y)| x.to_bits() == y.to_bits()));
        }
        // The second Q must be recomputed. The pending sibling is one-shot.
        assert_eq!(
            npu.pd_usage.invocations.load(Ordering::Relaxed),
            if npu.full_pass_enabled() { 2 } else { 3 }
        );
        eprintln!("Qwen4 standalone={standalone} calls={calls} values=10240 mismatches=0");
    }

    #[test]
    fn qwen4_wave5_hc_out_act_cache_and_batch_pipelines_match_unfused_exact() {
        let (embd, hc, m_hc, m_se, t) = (64usize, 4usize, 32usize, 32usize, 45usize);
        let k_hc = hc * embd; // 256
        let o_qkv = 128usize;
        let o_kvi = 96usize;
        let o_wq = 128usize;

        let (raw_ha_dn, _) = make_q8_0_matrix(m_hc, k_hc);
        let (raw_ha_up, _) = make_q8_0_matrix(k_hc, m_hc);
        let (raw_hf_dn, _) = make_q8_0_matrix(m_hc, k_hc);
        let (raw_hf_up, _) = make_q8_0_matrix(k_hc, m_hc);
        let (raw_qkv, _) = make_q8_0_matrix(o_qkv, embd);
        let (raw_kvi, _) = make_q8_0_matrix(o_kvi, embd);
        let (raw_wq, _) = make_q8_0_matrix(o_wq, embd);
        let (raw_se_gu, _) = make_q8_0_matrix(2 * m_se, embd);
        let (raw_se_dn, _) = make_q8_0_matrix(embd, m_se);

        let build = |caps: u32, enable_hc_out_act: bool| -> Qwen4NpuPrefill {
            let pd_usage = Arc::new(PdUsage::new(1));
            let backend: Box<dyn Backend> = Box::new(BoundedBackend {
                inner: Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, caps)),
                usage: Arc::clone(&pd_usage),
            });
            let mut ctx = NpuCtx::new(
                backend,
                NpuConfig {
                    budget_bytes: 64 << 20,
                    kc_max: 0,
                    ycol: true,
                    pack_threads: 2,
                    cpu_rows_pct: 0,
                    weights: WFmt::W8,
                    max_blob_bytes: 32 << 20,
                    audit: false,
                    act_bytes: QWEN4_NPU_ACT_BYTES,
                    out_bytes: QWEN4_NPU_OUT_BYTES,
                },
            )
            .unwrap();
            let mut linears = HashMap::new();
            for (name, raw, o, k) in [
                ("blk.0.hc_attn_down.weight", &raw_ha_dn, m_hc, k_hc),
                ("blk.0.hc_attn_up.weight", &raw_ha_up, k_hc, m_hc),
                ("blk.0.hc_ffn_down.weight", &raw_hf_dn, m_hc, k_hc),
                ("blk.0.hc_ffn_up.weight", &raw_hf_up, k_hc, m_hc),
                ("blk.0.attn_qkv_gate.fused", &raw_qkv, o_qkv, embd),
                ("blk.0.attn_kv_index_qk.fused", &raw_kvi, o_kvi, embd),
                ("blk.0.attn_q.weight", &raw_wq, o_wq, embd),
                ("blk.0.ffn_gate_up_shexp.fused", &raw_se_gu, 2 * m_se, embd),
                ("blk.0.ffn_down_shexp.weight", &raw_se_dn, embd, m_se),
            ] {
                linears.insert(
                    name.to_string(),
                    ctx.add_linear_w8_on_session(name, raw, o, k, None, None)
                        .unwrap()
                        .unwrap(),
                );
            }
            let hc_chain_supported = ctx.supports_hc_chain();
            let hc_pre_gated_supported = ctx.supports_hc_pre_gated();
            let hc_swiglu_supported = ctx.supports_hc_swiglu();
            let batch_supported = ctx.supports_batch();
            let w8a8_supported = ctx.supports_w8a8();
            let w8a8_swiglu_supported = ctx.supports_w8a8_swiglu();
            let w8a8_active = false;
            let w8a8_cfg = oxn::wfmt::W8a8Config::default();
            let shexp_w8a8_swiglu = false;
            let hc_out_buf = if enable_hc_out_act && ctx.supports_hc_out_act() {
                vec![Some(
                    ctx.alloc_aux_buf(0, 2 * QWEN4_NPU_HC_OUT_HALF_BYTES)
                        .unwrap(),
                )]
            } else {
                vec![None]
            };
            let hc_out_act_supported = hc_out_buf.iter().any(Option::is_some);
            let act_bufs = Qwen4NpuPrefill::collect_act_bufs(&ctx);
            let stream_capable = ctx.supports_stream();
            pd_usage
                .stream_capable
                .store(stream_capable, Ordering::Release);
            let ctx = Arc::new(Mutex::new(ctx));
            let (async_slot, async_cv, async_done, moe_ready, async_thread) =
                Qwen4NpuPrefill::spawn_async_worker(Arc::clone(&ctx), None);
            Qwen4NpuPrefill {
                ctx,
                act_bufs,
                next_act_buf: vec![CacheLine(AtomicUsize::new(0))],
                last_dense_session: AtomicUsize::new(0),
                direct_act_enabled: hc_pre_gated_supported,
                direct_act: DirectActSlot::default(),
                direct_act_hits: AtomicU64::new(0),
                hc_out_buf,
                hc_out_cache: [HcOutActSlot::default(), HcOutActSlot::default()],
                hc_out_pending: HcOutPending::default(),
                hc_out_act_hits: AtomicU64::new(0),
                pd_usage,
                linears,
                moe: vec![None],
                n_trunk_layers: 1,
                act_bytes: QWEN4_NPU_ACT_BYTES,
                out_bytes: QWEN4_NPU_OUT_BYTES,
                vtcm_bytes: 8 << 20,
                moe_slab_supported: false,
                moe_gather_rows_supported: false,
                moe_w4a8_supported: false,
                moe_w4a8_active: false.into(),
                hc_chain_supported,
                hc_pre_gated_supported,
                hc_swiglu_supported,
                batch_supported,
                hc_out_act_supported,
                w8a8_supported,
                w8a8_swiglu_supported,
                w8a8_active,
                w8a8_cfg,
                shexp_w8a8_swiglu,
                mt_bar: SpinBarrier::default(),
                tile_next: CacheLine(AtomicUsize::new(0)),
                mt_slot: UnsafeCell::new(MtSlot::default()),
                async_slot,
                async_cv,
                async_done,
                moe_ready,
                async_thread: Some(async_thread),
                pack_err: AtomicBool::new(false),
                unpack_err: AtomicBool::new(false),
                failed: AtomicBool::new(false),
                calls: AtomicU64::new(0),
                rows: AtomicU64::new(0),
                moe_calls: AtomicU64::new(0),
                moe_cpu_retries: AtomicU64::new(0),
                moe_wait_failures: AtomicU64::new(0),
                moe_unpack_failures: AtomicU64::new(0),
                moe_experts: AtomicU64::new(0),
                moe_zero_copy_experts: AtomicU64::new(0),
                qsa_attn: QsaAttnState::default(),
                min_tokens: 32,
                fmt: WFmt::W8,
                placed_bytes: 0,
            }
        };

        let ref_npu = build(oxn::CAPS_ALL, false);
        let w5_npu = build(oxn::CAPS_ALL, true);
        assert!(w5_npu.supports_batch());
        assert!(w5_npu.supports_hc_out_act());
        assert!(w5_npu.supports_w8a8());

        let xn_attn: Vec<f32> = (0..t * k_hc)
            .map(|i| ((i * 23) % 97) as f32 * 0.015 - 0.72)
            .collect();
        let xn_ffn: Vec<f32> = (0..t * k_hc)
            .map(|i| ((i * 31) % 89) as f32 * 0.015 - 0.65)
            .collect();

        // Unfused reference (no HC_F_OUT_ACT caching, separate pack/unpack per op).
        let mut attn_in_ref = vec![0.0f32; t * embd];
        let mut ffn_in_ref = vec![0.0f32; t * embd];
        let mut qkv_ref = vec![0.0f32; t * o_qkv];
        let mut kvi_ref = vec![0.0f32; t * o_kvi];
        let mut wq_ref = vec![0.0f32; t * o_wq];
        let mut se_ref = vec![0.0f32; t * embd];

        ref_npu
            .eval_hc_chain_mix_mt(
                "blk.0.hc_attn_down.weight",
                "blk.0.hc_attn_up.weight",
                k_hc,
                m_hc,
                embd,
                t,
                0.25,
                &xn_attn,
                attn_in_ref.as_mut_ptr(),
                0,
                1,
            )
            .unwrap();
        ref_npu
            .eval_hc_chain_mix_mt(
                "blk.0.hc_ffn_down.weight",
                "blk.0.hc_ffn_up.weight",
                k_hc,
                m_hc,
                embd,
                t,
                0.25,
                &xn_ffn,
                ffn_in_ref.as_mut_ptr(),
                0,
                1,
            )
            .unwrap();
        ref_npu
            .eval(
                "blk.0.attn_qkv_gate.fused",
                embd,
                o_qkv,
                t,
                &attn_in_ref,
                &mut qkv_ref,
            )
            .unwrap();
        ref_npu
            .eval(
                "blk.0.attn_kv_index_qk.fused",
                embd,
                o_kvi,
                t,
                &attn_in_ref,
                &mut kvi_ref,
            )
            .unwrap();
        ref_npu
            .eval(
                "blk.0.attn_q.weight",
                embd,
                o_wq,
                t,
                &attn_in_ref,
                &mut wq_ref,
            )
            .unwrap();
        ref_npu
            .launch_shexp_chain_mt(
                "blk.0.ffn_gate_up_shexp.fused",
                "blk.0.ffn_down_shexp.weight",
                embd,
                m_se,
                embd,
                t,
                &ffn_in_ref,
                0,
                1,
            )
            .unwrap();
        ref_npu
            .wait_shexp_chain_mt(embd, t, se_ref.as_mut_ptr(), 0, 1)
            .unwrap();

        // A. Live DualPipe callback sequence (hc_ffn -> hc_attn -> kvi -> wq -> qkv -> shexp)
        //    with 1 and 4 cooperative threads: verifies zero-repack HC_F_OUT_ACT cache hits and exact parity!
        for nth in [1usize, 4] {
            let mut ffn_in = vec![0.0f32; t * embd];
            let mut attn_in = vec![0.0f32; t * embd];
            let mut kvi_got = vec![0.0f32; t * o_kvi];
            let mut wq_got = vec![0.0f32; t * o_wq];
            let mut qkv_got = vec![0.0f32; t * o_qkv];
            let mut se_got = vec![0.0f32; t * embd];
            let hits0 = w5_npu.hc_out_act_hits();

            let ffn_addr = ffn_in.as_mut_ptr() as usize;
            let attn_addr = attn_in.as_mut_ptr() as usize;
            let kvi_addr = kvi_got.as_mut_ptr() as usize;
            let wq_addr = wq_got.as_mut_ptr() as usize;
            let qkv_addr = qkv_got.as_mut_ptr() as usize;
            let se_addr = se_got.as_mut_ptr() as usize;

            std::thread::scope(|sc| {
                for ith in 0..nth {
                    let npu_ref = &w5_npu;
                    let xf = &xn_ffn;
                    let xa = &xn_attn;
                    sc.spawn(move || {
                        // 1. hc_ffn_chain (writes Half 1)
                        npu_ref
                            .launch_hc_chain_mt(
                                "blk.0.hc_ffn_down.weight",
                                "blk.0.hc_ffn_up.weight",
                                k_hc,
                                m_hc,
                                k_hc,
                                t,
                                0.25,
                                xf,
                                ith,
                                nth,
                            )
                            .unwrap();
                        npu_ref
                            .wait_hc_mix_mt(embd, t, xf.as_ptr(), ffn_addr as *mut f32, ith, nth)
                            .unwrap();

                        // 2. hc_attn_chain (writes Half 0, preserving Half 1!)
                        npu_ref
                            .launch_hc_chain_mt(
                                "blk.0.hc_attn_down.weight",
                                "blk.0.hc_attn_up.weight",
                                k_hc,
                                m_hc,
                                k_hc,
                                t,
                                0.25,
                                xa,
                                ith,
                                nth,
                            )
                            .unwrap();
                        npu_ref
                            .wait_hc_mix_mt(embd, t, xa.as_ptr(), attn_addr as *mut f32, ith, nth)
                            .unwrap();
                    });
                }
            });
            assert_eq!(ffn_in, ffn_in_ref);
            assert_eq!(attn_in, attn_in_ref);

            // 3. Consumers reuse Half 0 (kvi, wq, qkv) and Half 1 (shexp) with ZERO pack!
            std::thread::scope(|sc| {
                for ith in 0..nth {
                    let npu_ref = &w5_npu;
                    let ai = &attn_in;
                    let fi = &ffn_in;
                    sc.spawn(move || {
                        npu_ref
                            .launch_mt("blk.0.attn_kv_index_qk.fused", embd, o_kvi, t, ai, ith, nth)
                            .unwrap();
                        npu_ref
                            .wait_mt(
                                "blk.0.attn_kv_index_qk.fused",
                                o_kvi,
                                t,
                                kvi_addr as *mut f32,
                                ith,
                                nth,
                            )
                            .unwrap();

                        npu_ref
                            .launch_mt("blk.0.attn_q.weight", embd, o_wq, t, ai, ith, nth)
                            .unwrap();
                        npu_ref
                            .wait_mt(
                                "blk.0.attn_q.weight",
                                o_wq,
                                t,
                                wq_addr as *mut f32,
                                ith,
                                nth,
                            )
                            .unwrap();

                        npu_ref
                            .eval_mt(
                                "blk.0.attn_qkv_gate.fused",
                                embd,
                                o_qkv,
                                t,
                                ai,
                                qkv_addr as *mut f32,
                                ith,
                                nth,
                            )
                            .unwrap();

                        npu_ref
                            .launch_shexp_chain_mt(
                                "blk.0.ffn_gate_up_shexp.fused",
                                "blk.0.ffn_down_shexp.weight",
                                embd,
                                m_se,
                                embd,
                                t,
                                fi,
                                ith,
                                nth,
                            )
                            .unwrap();
                        npu_ref
                            .wait_shexp_chain_mt(embd, t, se_addr as *mut f32, ith, nth)
                            .unwrap();
                    });
                }
            });
            assert_eq!(
                w5_npu.hc_out_act_hits(),
                hits0 + 4,
                "expected 4 zero-repack HC_F_OUT_ACT hits (kvi, wq, qkv, shexp) for nth={nth}"
            );
            assert_eq!(kvi_got, kvi_ref, "kvi mismatch (nth={nth})");
            assert_eq!(wq_got, wq_ref, "wq mismatch (nth={nth})");
            assert_eq!(qkv_got, qkv_ref, "qkv mismatch (nth={nth})");
            assert_eq!(se_got, se_ref, "shexp mismatch (nth={nth})");
        }

        // B. Single-ioctl `OXN_OP_BATCH` multi-op pipelines:
        //    1) hc_attn_chain -> attn_qkv_gate.fused
        let mut mid_b = vec![0.0f32; t * embd];
        let mut qkv_b = vec![0.0f32; t * o_qkv];
        w5_npu
            .eval_hc_chain_and_linear_batch(
                "blk.0.hc_attn_down.weight",
                "blk.0.hc_attn_up.weight",
                "blk.0.attn_qkv_gate.fused",
                k_hc,
                m_hc,
                embd,
                o_qkv,
                t,
                0.25,
                &xn_attn,
                Some(&mut mid_b),
                &mut qkv_b,
            )
            .unwrap();
        assert_eq!(mid_b, attn_in_ref);
        assert_eq!(qkv_b, qkv_ref);

        //    2) hc_attn_chain -> attn_kv_index_qk.fused + attn_q.weight
        let mut kvi_b = vec![0.0f32; t * o_kvi];
        let mut wq_b = vec![0.0f32; t * o_wq];
        w5_npu
            .eval_hc_chain_and_two_linears_batch(
                "blk.0.hc_attn_down.weight",
                "blk.0.hc_attn_up.weight",
                "blk.0.attn_kv_index_qk.fused",
                "blk.0.attn_q.weight",
                k_hc,
                m_hc,
                embd,
                o_kvi,
                o_wq,
                t,
                0.25,
                &xn_attn,
                Some(&mut mid_b),
                &mut kvi_b,
                &mut wq_b,
            )
            .unwrap();
        assert_eq!(mid_b, attn_in_ref);
        assert_eq!(kvi_b, kvi_ref);
        assert_eq!(wq_b, wq_ref);

        //    3) hc_ffn_chain -> shexp_chain
        let mut se_b = vec![0.0f32; t * embd];
        w5_npu
            .eval_hc_chain_and_shexp_batch(
                "blk.0.hc_ffn_down.weight",
                "blk.0.hc_ffn_up.weight",
                "blk.0.ffn_gate_up_shexp.fused",
                "blk.0.ffn_down_shexp.weight",
                k_hc,
                m_hc,
                embd,
                m_se,
                embd,
                t,
                0.25,
                &xn_ffn,
                Some(&mut mid_b),
                &mut se_b,
            )
            .unwrap();
        assert_eq!(mid_b, ffn_in_ref);
        assert_eq!(se_b, se_ref);
    }

    #[test]
    fn contiguous_layer_session_partitions_layers_cleanly() {
        // Single session: every layer maps to 0.
        for l in 0..=40 {
            assert_eq!(contiguous_layer_session(l, 40, 1), 0);
        }
        // 3 sessions across 40 trunk layers (+ blk.40 MTP head): balanced 13 / 14 / 13 split.
        for l in 0..=12 {
            assert_eq!(contiguous_layer_session(l, 40, 3), 0, "l={l}");
        }
        for l in 13..=26 {
            assert_eq!(contiguous_layer_session(l, 40, 3), 1, "l={l}");
        }
        for l in 27..=40 {
            assert_eq!(contiguous_layer_session(l, 40, 3), 2, "l={l}");
        }
        // 4 sessions across 40 trunk layers (+ blk.40 MTP head): exact 10 / 10 / 10 / 10 split.
        for l in 0..=9 {
            assert_eq!(contiguous_layer_session(l, 40, 4), 0, "l={l}");
        }
        for l in 10..=19 {
            assert_eq!(contiguous_layer_session(l, 40, 4), 1, "l={l}");
        }
        for l in 20..=29 {
            assert_eq!(contiguous_layer_session(l, 40, 4), 2, "l={l}");
        }
        for l in 30..=40 {
            assert_eq!(contiguous_layer_session(l, 40, 4), 3, "l={l}");
        }
    }

    #[test]
    fn multi_session_out_act_direct_act_and_moe_rollback_match_unfused_exact() {
        let (t, embd, m_hc, o_qkv) = (45usize, 64usize, 32usize, 96usize);
        let k_hc = 4 * embd;
        let (raw_dn, _) = make_q8_0_matrix(m_hc, k_hc);
        let (raw_up, _) = make_q8_0_matrix(k_hc, m_hc);
        let (raw_qkv, _) = make_q8_0_matrix(o_qkv, embd);

        let ns = 3usize;
        let pd_usage = Arc::new(PdUsage::new(ns));
        let backend: Box<dyn Backend> = Box::new(BoundedBackend {
            inner: Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, ns, oxn::CAPS_ALL)),
            usage: Arc::clone(&pd_usage),
        });
        let act_bytes = qwen4_npu_act_bytes(ns);
        let out_bytes = qwen4_npu_out_bytes(ns);
        assert_eq!(act_bytes, QWEN4_NPU_MULTI_ACT_BYTES);
        assert_eq!(out_bytes, QWEN4_NPU_MULTI_OUT_BYTES);
        let mut ctx = NpuCtx::new(
            backend,
            NpuConfig {
                budget_bytes: ns * (64 << 20),
                kc_max: 0,
                ycol: true,
                pack_threads: 1,
                cpu_rows_pct: 0,
                weights: WFmt::W8,
                max_blob_bytes: 32 << 20,
                audit: false,
                act_bytes,
                out_bytes,
            },
        )
        .unwrap();

        // Place layer 0 on s0, layer 14 on s1, layer 27 on s2 (contiguous ranges!).
        let mut linears = HashMap::new();
        for &(layer, want_s) in &[(0i32, 0usize), (14, 1), (27, 2)] {
            assert_eq!(contiguous_layer_session(layer, 40, ns), want_s);
            let dn_name = format!("blk.{layer}.hc_attn_down.weight");
            let up_name = format!("blk.{layer}.hc_attn_up.weight");
            let qkv_name = format!("blk.{layer}.attn_qkv_gate.fused");
            let l_dn = ctx
                .add_linear_w8_on_session(&dn_name, &raw_dn, m_hc, k_hc, None, Some(want_s))
                .unwrap()
                .unwrap();
            let l_up = ctx
                .add_linear_w8_on_session(&up_name, &raw_up, k_hc, m_hc, None, Some(want_s))
                .unwrap()
                .unwrap();
            let l_qkv = ctx
                .add_linear_w8_on_session(&qkv_name, &raw_qkv, o_qkv, embd, None, Some(want_s))
                .unwrap()
                .unwrap();
            assert_eq!(
                (l_dn.session, l_up.session, l_qkv.session),
                (want_s, want_s, want_s)
            );
            linears.insert(dn_name, l_dn);
            linears.insert(up_name, l_up);
            linears.insert(qkv_name, l_qkv);
        }

        // Allocate per-session 8 MiB hc_out_buf (4 MiB halves) + fused 32 MiB MoE staging (2 slots)!
        let hc_half = qwen4_npu_hc_out_half_bytes(ns);
        assert_eq!(hc_half, 4 << 20);
        let hc_out_buf: Vec<Option<oxn::Buf>> = (0..ns)
            .map(|s| ctx.alloc_aux_buf(s, 2 * hc_half).ok())
            .collect();
        assert!(hc_out_buf.iter().all(Option::is_some));
        let slots_before_moe = pd_usage.used_slots(0);
        let moe = Qwen4NpuPrefill::try_alloc_moe_staging_all(&ctx, &pd_usage, true, true, false);
        assert!(
            moe.iter().all(Option::is_some),
            "all 3 sessions should allocate MoE staging"
        );
        let moe_st = moe[0].expect("multi-session MoE staging should succeed");
        assert!(
            moe_st.is_fused_xyd(),
            "ns>1 must fuse x+y+d into one 16 MiB slot"
        );
        assert_eq!(moe_st.w.len, 16 << 20);
        assert_eq!(moe_st.x.len, QWEN4_NPU_MULTI_MOE_XY_BYTES);
        assert_eq!(moe_st.y.len, QWEN4_NPU_MULTI_MOE_XY_BYTES);
        assert_eq!(moe_st.d.len, QWEN4_NPU_MOE_D_BYTES);
        assert_eq!(moe_st.x_off, 0);
        assert_eq!(moe_st.y_off, QWEN4_NPU_MULTI_MOE_XY_BYTES as u32);
        assert_eq!(moe_st.d_off, QWEN4_NPU_MULTI_MOE_D_OFF);
        assert_eq!(moe_st.backing_bytes(), 32 << 20);
        assert_eq!(
            pd_usage.used_slots(0) - slots_before_moe,
            2,
            "fused multi-session MoE staging must use exactly 2 FastRPC slots (w + xyd)"
        );

        let act_bufs = Qwen4NpuPrefill::collect_act_bufs(&ctx);
        let next_act_buf = (0..ns).map(|_| CacheLine(AtomicUsize::new(0))).collect();
        let stream_capable = ctx.supports_stream();
        pd_usage
            .stream_capable
            .store(stream_capable, Ordering::Release);
        let ctx = Arc::new(Mutex::new(ctx));
        let (async_slot, async_cv, async_done, moe_ready, async_thread) =
            Qwen4NpuPrefill::spawn_async_worker(Arc::clone(&ctx), None);
        let npu = Qwen4NpuPrefill {
            ctx,
            act_bufs,
            next_act_buf,
            last_dense_session: AtomicUsize::new(0),
            direct_act_enabled: true,
            direct_act: DirectActSlot::default(),
            direct_act_hits: AtomicU64::new(0),
            hc_out_buf,
            hc_out_cache: [HcOutActSlot::default(), HcOutActSlot::default()],
            hc_out_pending: HcOutPending::default(),
            hc_out_act_hits: AtomicU64::new(0),
            pd_usage,
            linears,
            moe,
            n_trunk_layers: 40,
            act_bytes,
            out_bytes,
            vtcm_bytes: 8 << 20,
            moe_slab_supported: true,
            moe_gather_rows_supported: true,
            moe_w4a8_supported: false,
            moe_w4a8_active: false.into(),
            hc_chain_supported: true,
            hc_pre_gated_supported: true,
            hc_swiglu_supported: true,
            batch_supported: true,
            hc_out_act_supported: true,
            w8a8_supported: true,
            w8a8_swiglu_supported: true,
            w8a8_active: false,
            w8a8_cfg: oxn::wfmt::W8a8Config::default(),
            shexp_w8a8_swiglu: false,
            mt_bar: SpinBarrier::default(),
            tile_next: CacheLine(AtomicUsize::new(0)),
            mt_slot: UnsafeCell::new(MtSlot::default()),
            async_slot,
            async_cv,
            async_done,
            moe_ready,
            async_thread: Some(async_thread),
            pack_err: AtomicBool::new(false),
            unpack_err: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            calls: AtomicU64::new(0),
            rows: AtomicU64::new(0),
            moe_calls: AtomicU64::new(0),
            moe_cpu_retries: AtomicU64::new(0),
            moe_wait_failures: AtomicU64::new(0),
            moe_unpack_failures: AtomicU64::new(0),
            moe_experts: AtomicU64::new(0),
            moe_zero_copy_experts: AtomicU64::new(0),
            qsa_attn: QsaAttnState::default(),
            min_tokens: 32,
            fmt: WFmt::W8,
            placed_bytes: 0,
        };

        let mut xn = vec![0.0f32; t * k_hc];
        for (i, v) in xn.iter_mut().enumerate() {
            *v = ((i * 23) % 89) as f32 * 0.01 - 0.44;
        }
        // Compute reference output on layer 0 (s0) without direct_act.
        let mut mixed_ref = vec![0.0f32; t * embd];
        let mut qkv_ref = vec![0.0f32; t * o_qkv];
        npu.eval_hc_chain_mix_mt(
            "blk.0.hc_attn_down.weight",
            "blk.0.hc_attn_up.weight",
            k_hc,
            m_hc,
            embd,
            t,
            0.25,
            &xn,
            mixed_ref.as_mut_ptr(),
            0,
            1,
        )
        .unwrap();
        let hits0 = npu.hc_out_act_hits();
        npu.eval(
            "blk.0.attn_qkv_gate.fused",
            embd,
            o_qkv,
            t,
            &mixed_ref,
            &mut qkv_ref,
        )
        .unwrap();
        assert_eq!(npu.hc_out_act_hits(), hits0 + 1, "s0 hc_out_act hit");

        // Now exercise cross-session boundary direct_act (producer targets s0, consumer is layer 14
        // on s1, then producer targets s1, consumer is layer 27 on s2) with POISONED F32 `xn_fake`
        // to prove direct_act NEVER reads unmaterialized F32 `xn` across session boundaries!
        let xn_poison = vec![f32::NAN; t * k_hc];
        for layer in [14i32, 27i32] {
            let (act_ptr, ov_ptr) = npu
                .acquire_direct_act_mt(xn_poison.as_ptr() as usize, t, k_hc, 0, 1)
                .expect("direct_act acquire");
            let lay = oxn::tiles::ActLayout::new(t, k_hc, k_hc);
            for row in 0..t {
                unsafe {
                    oxn::tiles::write_act_row(
                        act_ptr,
                        &lay,
                        row,
                        0,
                        &xn[row * k_hc..(row + 1) * k_hc],
                    );
                }
            }
            unsafe { *ov_ptr = 0 };

            let dn = format!("blk.{layer}.hc_attn_down.weight");
            let up = format!("blk.{layer}.hc_attn_up.weight");
            let qkv = format!("blk.{layer}.attn_qkv_gate.fused");
            let mut mixed_got = vec![0.0f32; t * embd];
            let mut qkv_got = vec![0.0f32; t * o_qkv];
            let dh_before = npu.direct_act_hits();
            let oh_before = npu.hc_out_act_hits();
            npu.launch_hc_chain_mt(&dn, &up, k_hc, m_hc, k_hc, t, 0.25, &xn_poison, 0, 1)
                .unwrap();
            npu.wait_hc_mix_mt(embd, t, xn_poison.as_ptr(), mixed_got.as_mut_ptr(), 0, 1)
                .unwrap();
            npu.eval(&qkv, embd, o_qkv, t, &mixed_got, &mut qkv_got)
                .unwrap();
            assert_eq!(
                npu.direct_act_hits(),
                dh_before + 1,
                "layer {layer} direct_act hit"
            );
            assert_eq!(
                npu.hc_out_act_hits(),
                oh_before + 1,
                "layer {layer} hc_out_act hit"
            );
            assert_eq!(
                mixed_got, mixed_ref,
                "layer {layer} mixed must match bit-exact"
            );
            assert_eq!(qkv_got, qkv_ref, "layer {layer} qkv must match bit-exact");
        }

        // Verify partial MoeStaging rollback leaves ZERO leaked bytes or slots when a session is
        // too tight to hold both `w` (16 MiB) and fused `xyd` (16 MiB).
        struct CapFailBackend {
            inner: oxn::emu::Emu,
            cap_bytes: usize,
            used: Vec<usize>,
        }
        impl Backend for CapFailBackend {
            fn name(&self) -> &'static str {
                "cap-fail"
            }
            fn sessions(&self) -> usize {
                self.inner.sessions()
            }
            fn vtcm_bytes(&self) -> u32 {
                self.inner.vtcm_bytes()
            }
            fn alloc(&mut self, s: usize, bytes: usize) -> Result<oxn::Buf, String> {
                if self.used[s] + bytes > self.cap_bytes {
                    return Err("simulated fastrpc_mmap ENOMEM".into());
                }
                let b = self.inner.alloc(s, bytes)?;
                self.used[s] += bytes;
                Ok(b)
            }
            fn gemm(&mut self, s: usize, a: &oxn::GemmArgs) -> Result<oxn::GemmStats, String> {
                self.inner.gemm(s, a)
            }
            fn supports_moe_ffn(&mut self) -> bool {
                true
            }
            fn free_last(&mut self, b: oxn::Buf) -> Result<(), String> {
                self.inner.free_last(b)?;
                self.used[b.session as usize] -= b.len;
                Ok(())
            }
        }
        let pd2 = Arc::new(PdUsage::new(2));
        // Staging = 2*1 MiB act + 1 MiB out = 3 MiB/session; allow 24 MiB so `w` (16 MiB) fits,
        // fused `xyd` (16 MiB) fails, and `w` MUST be rolled back cleanly!
        let cap_be = Box::new(BoundedBackend {
            inner: Box::new(CapFailBackend {
                inner: oxn::emu::Emu::with_moe_caps(8 << 20, 2, oxn::CAPS_ALL),
                cap_bytes: 24 << 20,
                used: vec![0; 2],
            }),
            usage: Arc::clone(&pd2),
        });
        let ctx2 = NpuCtx::new(
            cap_be,
            NpuConfig {
                budget_bytes: 64 << 20,
                kc_max: 0,
                ycol: true,
                pack_threads: 1,
                cpu_rows_pct: 0,
                weights: WFmt::W8,
                max_blob_bytes: 32 << 20,
                audit: false,
                act_bytes: 1 << 20,
                out_bytes: 1 << 20,
            },
        )
        .unwrap();
        let before_bytes: Vec<usize> = (0..2).map(|s| pd2.reserved_bytes(s)).collect();
        let before_slots: Vec<usize> = (0..2).map(|s| pd2.used_slots(s)).collect();
        let moe2 = Qwen4NpuPrefill::try_alloc_moe_staging(&ctx2, &pd2, true);
        assert!(moe2.is_none());
        for s in 0..2 {
            assert_eq!(
                pd2.reserved_bytes(s),
                before_bytes[s],
                "no IOVA leak on s{s}"
            );
            assert_eq!(pd2.used_slots(s), before_slots[s], "no slot leak on s{s}");
        }
    }

    struct SimCapMultiSessBackend {
        inner: oxn::emu::Emu,
        cap_bytes: usize,
        used: Arc<Mutex<Vec<usize>>>,
    }
    impl Backend for SimCapMultiSessBackend {
        fn name(&self) -> &'static str {
            "sim-cap-multi-sess"
        }
        fn sessions(&self) -> usize {
            self.inner.sessions()
        }
        fn vtcm_bytes(&self) -> u32 {
            self.inner.vtcm_bytes()
        }
        fn alloc(&mut self, s: usize, bytes: usize) -> Result<oxn::Buf, String> {
            let mut u = self.used.lock().unwrap();
            if u[s] + bytes > self.cap_bytes {
                return Err(format!(
                    "simulated fastrpc_mmap ENOMEM on s={s} (used={} MiB + {} MiB > {} MiB)",
                    u[s] >> 20,
                    bytes >> 20,
                    self.cap_bytes >> 20
                ));
            }
            let b = self.inner.alloc(s, bytes)?;
            u[s] += bytes;
            Ok(b)
        }
        fn gemm(&mut self, s: usize, a: &oxn::GemmArgs) -> Result<oxn::GemmStats, String> {
            self.inner.gemm(s, a)
        }
        fn supports_moe_ffn(&mut self) -> bool {
            true
        }
        fn supports_moe_ffn_slab(&mut self) -> bool {
            true
        }
        fn free_last(&mut self, b: oxn::Buf) -> Result<(), String> {
            self.inner.free_last(b)?;
            let mut u = self.used.lock().unwrap();
            u[b.session as usize] -= b.len;
            Ok(())
        }
    }

    fn make_sim_multi_sess_npu(
        pre_used_mib: &[usize],
        pre_slots: &[usize],
        cap_mib: usize,
    ) -> (Qwen4NpuPrefill, Arc<Mutex<Vec<usize>>>) {
        let ns = pre_used_mib.len();
        assert_eq!(pre_slots.len(), ns);
        let pd_usage = Arc::new(PdUsage::new(ns));
        // Pre-seed simulated hardware IOVA usage and slot count (representing dense trunk weights
        // + diet 104 MiB staging already mapped) without allocating ~2.2 GiB of host RAM in tests.
        let used = Arc::new(Mutex::new(
            pre_used_mib.iter().map(|&m| m << 20).collect::<Vec<_>>(),
        ));
        let backend: Box<dyn Backend> = Box::new(BoundedBackend {
            inner: Box::new(SimCapMultiSessBackend {
                inner: oxn::emu::Emu::with_moe_caps(8 << 20, ns, oxn::CAPS_ALL),
                cap_bytes: cap_mib << 20,
                used: Arc::clone(&used),
            }),
            usage: Arc::clone(&pd_usage),
        });
        let ctx = NpuCtx::new(
            backend,
            NpuConfig {
                budget_bytes: 64 << 20,
                kc_max: 0,
                ycol: true,
                pack_threads: 1,
                cpu_rows_pct: 0,
                weights: WFmt::W8,
                max_blob_bytes: 32 << 20,
                audit: false,
                act_bytes: 1 << 20,
                out_bytes: 1 << 20,
            },
        )
        .unwrap();
        let moe: Vec<Option<MoeStaging>> = (0..ns)
            .map(|s| {
                Some(MoeStaging::separate(
                    ctx.alloc_aux_buf(s, 1 << 20).unwrap(),
                    ctx.alloc_aux_buf(s, 2 << 20).unwrap(),
                    ctx.alloc_aux_buf(s, 1 << 20).unwrap(),
                    ctx.alloc_aux_buf(s, 64 << 10).unwrap(),
                ))
            })
            .collect();
        // Adjust logical `pd_usage.slots` to match simulated dense+diet slot baseline (e.g. 21/32
        // on 4-sess, 24–26/32 on 3-sess) so `avail_slots = MAX_SLOTS - 1 - used_slots` is exact!
        for (s, &target_slots) in pre_slots.iter().enumerate() {
            let cur = pd_usage.used_slots(s);
            if target_slots > cur {
                pd_usage.slots[s].store(target_slots, Ordering::Release);
            }
        }
        let act_bufs = Qwen4NpuPrefill::collect_act_bufs(&ctx);
        let ctx = Arc::new(Mutex::new(ctx));
        let (async_slot, async_cv, async_done, moe_ready, async_thread) =
            Qwen4NpuPrefill::spawn_async_worker(Arc::clone(&ctx), None);
        let npu = Qwen4NpuPrefill {
            ctx,
            act_bufs,
            next_act_buf: (0..ns).map(|_| CacheLine(AtomicUsize::new(0))).collect(),
            last_dense_session: AtomicUsize::new(0),
            direct_act_enabled: false,
            direct_act: DirectActSlot::default(),
            direct_act_hits: AtomicU64::new(0),
            hc_out_buf: vec![None; ns],
            hc_out_cache: [HcOutActSlot::default(), HcOutActSlot::default()],
            hc_out_pending: HcOutPending::default(),
            hc_out_act_hits: AtomicU64::new(0),
            pd_usage,
            linears: HashMap::new(),
            moe,
            n_trunk_layers: 40,
            act_bytes: qwen4_npu_act_bytes(ns),
            out_bytes: qwen4_npu_out_bytes(ns),
            vtcm_bytes: 8 << 20,
            moe_slab_supported: true,
            moe_gather_rows_supported: true,
            moe_w4a8_supported: false,
            moe_w4a8_active: false.into(),
            hc_chain_supported: true,
            hc_pre_gated_supported: true,
            hc_swiglu_supported: true,
            batch_supported: true,
            hc_out_act_supported: true,
            w8a8_supported: true,
            w8a8_swiglu_supported: true,
            w8a8_active: false,
            w8a8_cfg: oxn::wfmt::W8a8Config::default(),
            shexp_w8a8_swiglu: false,
            mt_bar: SpinBarrier::default(),
            tile_next: CacheLine(AtomicUsize::new(0)),
            mt_slot: UnsafeCell::new(MtSlot::default()),
            async_slot,
            async_cv,
            async_done,
            moe_ready,
            async_thread: Some(async_thread),
            pack_err: AtomicBool::new(false),
            unpack_err: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            calls: AtomicU64::new(0),
            rows: AtomicU64::new(0),
            moe_calls: AtomicU64::new(0),
            moe_cpu_retries: AtomicU64::new(0),
            moe_wait_failures: AtomicU64::new(0),
            moe_unpack_failures: AtomicU64::new(0),
            moe_experts: AtomicU64::new(0),
            moe_zero_copy_experts: AtomicU64::new(0),
            qsa_attn: QsaAttnState::default(),
            min_tokens: 64,
            fmt: WFmt::W8,
            placed_bytes: 0,
        };
        (npu, used)
    }

    fn assert_hot_slices_disjoint(slices: &[MoeHotSlice], n_layers: usize, ns: usize) {
        let mut ranges: HashMap<(usize, u32), Vec<(usize, usize)>> = HashMap::new();
        for (l, sl) in slices.iter().enumerate() {
            if sl.slots == 0 {
                assert!(sl.chunks.is_empty());
                assert!(sl.ptr.is_null());
                continue;
            }
            let s = contiguous_layer_session(l as i32, n_layers, ns);
            let sum_count: usize = sl.chunks.iter().map(|c| c.count).sum();
            assert_eq!(
                sum_count, sl.slots,
                "layer {l} chunk counts must sum to slots"
            );
            for ch in &sl.chunks {
                assert!(ch.count > 0);
                assert_eq!(ch.slab_off % 4096, 0);
                assert!(!ch.ptr.is_null());
                let start = ch.slab_off as usize;
                let end = start + ch.count * sl.slot_bytes;
                let entry = ranges.entry((s, ch.slab_slot)).or_default();
                for &(prev_s, prev_e) in entry.iter() {
                    assert!(
                        end <= prev_s || start >= prev_e,
                        "overlapping hot chunk on s={s} slot={}: [{start}..{end}) vs [{prev_s}..{prev_e})",
                        ch.slab_slot
                    );
                }
                entry.push((start, end));
            }
            // Verify slot_loc resolves every slot cleanly.
            for idx in 0..sl.slots {
                let (slot, off, ptr) = sl.slot_loc(idx).expect("slot_loc must resolve");
                assert_eq!(off % 4096, 0);
                assert!(!ptr.is_null());
                let _ = slot;
            }
            assert!(sl.slot_loc(sl.slots).is_none());
        }
    }

    #[test]
    fn w4a8_whole_layers_survive_budget_and_session_limits() {
        const STRIDE: usize = 4096;
        const LAYER: usize = 64 * STRIDE;
        // Small slots exercise exactly the real allocator and FastRPC bookkeeping.
        for (bytes, count) in [(40 * LAYER, 40), (24 * LAYER, 24), (LAYER - 1, 0), (0, 0)] {
            let (npu, _) = make_sim_multi_sess_npu(&[0, 0, 0], &[16; 3], 850);
            let before = npu.mapped_bytes();
            let slices = npu
                .alloc_duplicate_tier(&[true; 40], STRIDE, 64, 256, bytes)
                .unwrap();
            assert_eq!(npu.mapped_bytes() - before, count * LAYER);
            for l in 0..40 {
                let slots = slices.get(l).map_or(0, |s| s.slots);
                assert_eq!(slots, if l < count { 64 } else { 0 });
                if slots != 0 {
                    let s = &slices[l];
                    assert!(s.slot_loc(63).is_some());
                    assert!(s.slot_loc(64).is_none());
                }
            }
        }
        let (npu, _) = make_sim_multi_sess_npu(&[0; 3], &[16, oxn::MAX_SLOTS - 1, 16], 850);
        let mut eligible = [true; 40];
        eligible[1] = false;
        let slices = npu
            .alloc_duplicate_tier(&eligible, STRIDE, 64, 256, 40 * LAYER)
            .unwrap();
        for (l, s) in slices.iter().enumerate() {
            assert_eq!(s.slots >= 64, l != 1 && !(13..27).contains(&l));
        }
        assert_eq!(npu.pd_usage.used_slots(1), oxn::MAX_SLOTS - 1);
    }

    #[test]
    fn w4a8_mapping_failure_keeps_whole_layers_and_rolls_back_fragments() {
        const STRIDE: usize = 4096;
        const LAYER: usize = 64 * STRIDE;
        for (room, layers) in [(3 * LAYER, 3), (LAYER - STRIDE, 0)] {
            let (npu, used) = make_sim_multi_sess_npu(&[0], &[16], 64);
            // Only the backend sees this IOVA pressure. The first map will fail.
            used.lock().unwrap()[0] = (64 << 20) - room;
            let before = npu.mapped_bytes();
            let slices = npu
                .alloc_duplicate_tier(&[true; 6], STRIDE, 64, 64, 6 * LAYER)
                .unwrap();
            for (l, slice) in slices.iter().enumerate() {
                assert_eq!(slice.slots, if l < layers { 64 } else { 0 });
            }
            assert_eq!(npu.mapped_bytes() - before, layers * LAYER);
            assert_eq!(used.lock().unwrap()[0], (64 << 20) - room + layers * LAYER);
        }
    }

    #[test]
    fn purwa_duplicate_slabs_obey_remaining_cpu_budget() {
        let (npu, _) = make_sim_multi_sess_npu(&[673, 705, 689], &[24, 25, 25], 850);
        let before = npu.mapped_bytes();
        let slots = [true; 40];
        let _ = npu.alloc_duplicate_tier(&slots, 1720320, 8, 64, 0).unwrap();
        assert_eq!(before, npu.mapped_bytes());
        let _ = npu
            .alloc_duplicate_tier(&slots, 1720320, 8, 64, 96 << 20)
            .unwrap();
        let added = npu.mapped_bytes() - before;
        assert!(added > 0 && added <= 96 << 20);
        for session in 0..3 {
            assert!(npu.pd_usage.reserved_bytes(session) <= 850 << 20);
            assert!(npu.pd_usage.used_slots(session) < oxn::MAX_SLOTS);
        }
    }

    #[test]
    #[expect(clippy::int_plus_one, clippy::needless_range_loop)]
    fn qwen4_3sess_hot_tier_850mib_cap_zero_leak_po2_slabs() {
        // Real Qwen4-35B-A3B 40-layer LUT4_IQ4_XS geometry (1,720,320 B = 1.64 MiB/expert).
        let iq4_slot = oxn::moe_matrix_bytes(oxn::MOE_KIND_LUT4_IQ4_XS, 512, 2048) * 2
            + oxn::moe_matrix_bytes(oxn::MOE_KIND_LUT4_IQ4_XS, 2048, 512);
        assert_eq!(iq4_slot, 1_720_320);
        let layer_slots = vec![iq4_slot; 40];

        // Case 1: Realistic Purwa 3-sess (13/14/13 split) with 104 MiB diet staging (6 slots) +
        // dense W8 (~576/608/592 MiB -> 680/712/696 MiB non-hot, 24/25/25 slots) under 850 MiB/PD:
        // Note `make_sim_multi_sess_npu` adds 7 MiB test aux staging on top of `pre_used_mib`.
        let (npu, cap_used) = make_sim_multi_sess_npu(&[673, 705, 689], &[24, 25, 25], 850);
        let base_pd: Vec<usize> = (0..3).map(|s| npu.pd_usage.reserved_bytes(s)).collect();
        let base_slots: Vec<usize> = (0..3).map(|s| npu.pd_usage.used_slots(s)).collect();
        let base_cap: Vec<usize> = cap_used.lock().unwrap().clone();

        let slices = npu.alloc_moe_hot_tier(&layer_slots, 64).unwrap();
        assert_eq!(slices.len(), 40, "all 40 layers must be returned");
        let hn_s0 = slices[0].slots; // layers 0..=12 (13L)
        let hn_s1 = slices[13].slots; // layers 13..=26 (14L)
        let hn_s2 = slices[27].slots; // layers 27..=39 (13L)
        assert!(
            hn_s0 >= 5 && hn_s1 >= 5 && hn_s2 >= 5,
            "expected >=5 hot slots/layer on 3-sess 850 MiB/PD, got per-sess=[{hn_s0}, {hn_s1}, {hn_s2}]"
        );
        assert!(
            hn_s0 > hn_s1,
            "per-session hot_n[s] must not clamp s0 ({hn_s0}) down to tighter s1 ({hn_s1})"
        );
        for l in 0..=12 {
            assert_eq!(slices[l].slots, hn_s0);
        }
        for l in 13..=26 {
            assert_eq!(slices[l].slots, hn_s1);
        }
        for l in 27..=39 {
            assert_eq!(slices[l].slots, hn_s2);
        }
        let end_cap = cap_used.lock().unwrap().clone();
        for s in 0..3 {
            let delta_pd = npu.pd_usage.reserved_bytes(s) - base_pd[s];
            let delta_cap = end_cap[s] - base_cap[s];
            assert_eq!(delta_pd, delta_cap, "IOVA leak on s={s}");
            assert!(end_cap[s] <= 850 << 20, "s={s} exceeded 850 MiB cap");
            assert!(
                npu.pd_usage.used_slots(s) <= oxn::MAX_SLOTS - 1,
                "s={s} violated reserved OXN_OP_BATCH slot ({}/{})",
                npu.pd_usage.used_slots(s),
                oxn::MAX_SLOTS
            );
            assert!(npu.pd_usage.used_slots(s) > base_slots[s]);
        }
        assert_hot_slices_disjoint(&slices, 40, 3);

        // Case 2: Per-session isolation — if s2 cannot fit even 1 slot/layer under 850 MiB/PD,
        // s0 and s1 KEEP their hot slots while s2 cleanly gets 0 slots with ZERO leaked bytes/slots!
        let (npu_partial, cap_partial) =
            make_sim_multi_sess_npu(&[673, 705, 836], &[24, 25, 25], 850);
        let p_pd: Vec<usize> = (0..3)
            .map(|s| npu_partial.pd_usage.reserved_bytes(s))
            .collect();
        let p_slots: Vec<usize> = (0..3).map(|s| npu_partial.pd_usage.used_slots(s)).collect();
        let p_cap: Vec<usize> = cap_partial.lock().unwrap().clone();
        let partial_slices = npu_partial.alloc_moe_hot_tier(&layer_slots, 64).unwrap();
        assert_eq!(partial_slices.len(), 40);
        assert!(partial_slices[0].slots >= 5);
        assert!(partial_slices[13].slots >= 5);
        for l in 27..=39 {
            assert_eq!(
                partial_slices[l].slots, 0,
                "tight s2 layer {l} must get 0 hot slots"
            );
        }
        let p_cap_end = cap_partial.lock().unwrap().clone();
        assert_eq!(
            npu_partial.pd_usage.reserved_bytes(2),
            p_pd[2],
            "s2 rollback must not leak bytes"
        );
        assert_eq!(
            npu_partial.pd_usage.used_slots(2),
            p_slots[2],
            "s2 rollback must not leak slots"
        );
        assert_eq!(
            p_cap_end[2], p_cap[2],
            "s2 rollback must not leak backend IOVA"
        );
        assert_hot_slices_disjoint(&partial_slices, 40, 3);

        // Case 3: If NO session can fit even 1 slot/layer, ALL slabs roll back cleanly -> empty vec.
        let (npu_tight, cap_tight) = make_sim_multi_sess_npu(&[836, 836, 836], &[25, 25, 25], 850);
        let tight_pd: Vec<usize> = (0..3)
            .map(|s| npu_tight.pd_usage.reserved_bytes(s))
            .collect();
        let tight_slots: Vec<usize> = (0..3).map(|s| npu_tight.pd_usage.used_slots(s)).collect();
        let tight_cap: Vec<usize> = cap_tight.lock().unwrap().clone();
        let empty = npu_tight.alloc_moe_hot_tier(&layer_slots, 64).unwrap();
        assert!(empty.is_empty());
        let tight_cap_end = cap_tight.lock().unwrap().clone();
        for s in 0..3 {
            assert_eq!(
                npu_tight.pd_usage.reserved_bytes(s),
                tight_pd[s],
                "rollback leaked bytes on s={s}"
            );
            assert_eq!(
                npu_tight.pd_usage.used_slots(s),
                tight_slots[s],
                "rollback leaked slots on s={s}"
            );
            assert_eq!(
                tight_cap_end[s], tight_cap[s],
                "rollback leaked backend IOVA on s={s}"
            );
        }
    }

    #[test]
    #[expect(clippy::int_plus_one)]
    fn qwen4_4sess_hot_tier_850mib_cap_achieves_15_to_19_slots_per_layer() {
        // Real Qwen4-35B-A3B 40-layer LUT4_IQ4_XS geometry (1,720,320 B = 1.64 MiB/expert).
        let iq4_slot = oxn::moe_matrix_bytes(oxn::MOE_KIND_LUT4_IQ4_XS, 512, 2048) * 2
            + oxn::moe_matrix_bytes(oxn::MOE_KIND_LUT4_IQ4_XS, 2048, 512);
        let layer_slots = vec![iq4_slot; 40];

        // Purwa 4-sess (10/10/10/10 split): ~448–480 MiB dense W8 (14–15 slabs) + 104 MiB diet
        // staging (6 slots) = 552–584 MiB non-hot and 20–21 slots/PD before hot slabs!
        // `make_sim_multi_sess_npu` adds 7 MiB test aux staging, so seed [545, 557, 557, 577]
        // -> exact [552, 564, 564, 584] MiB non-hot under 850 MiB/PD hardware ceiling.
        let (npu, cap_used) =
            make_sim_multi_sess_npu(&[545, 557, 557, 577], &[20, 21, 21, 21], 850);
        let base_pd: Vec<usize> = (0..4).map(|s| npu.pd_usage.reserved_bytes(s)).collect();
        let base_cap: Vec<usize> = cap_used.lock().unwrap().clone();

        let slices = npu.alloc_moe_hot_tier(&layer_slots, 256).unwrap();
        assert_eq!(slices.len(), 40);
        let per_sess = [
            slices[0].slots,
            slices[10].slots,
            slices[20].slots,
            slices[30].slots,
        ];
        for (s, &hn) in per_sess.iter().enumerate() {
            assert!(
                hn >= 14,
                "4-sess 850 MiB/PD s={s} expected >=14 hot slots/layer, got {hn} (all={per_sess:?})"
            );
        }
        // s0 (552 MiB used -> 298 MiB free) must get strictly more slots than s3 (584 MiB -> 266 MiB).
        assert!(
            per_sess[0] > per_sess[3],
            "per-session hot_n[s] must give s0 ({}) more slots than s3 ({})",
            per_sess[0],
            per_sess[3]
        );
        let total_slots: usize = slices.iter().map(|sl| sl.slots).sum();
        assert!(
            total_slots >= 600,
            "expected >=600 total zero-copy hot experts on 4-sess Purwa, got {total_slots} ({per_sess:?})"
        );
        let end_cap = cap_used.lock().unwrap().clone();
        for s in 0..4 {
            let delta_pd = npu.pd_usage.reserved_bytes(s) - base_pd[s];
            let delta_cap = end_cap[s] - base_cap[s];
            assert_eq!(delta_pd, delta_cap, "IOVA leak on s={s}");
            assert!(end_cap[s] <= 850 << 20, "s={s} exceeded 850 MiB cap");
            assert!(
                npu.pd_usage.used_slots(s) <= oxn::MAX_SLOTS - 1,
                "s={s} must keep 1 reserved slot for OXN_OP_BATCH (used={}/{})",
                npu.pd_usage.used_slots(s),
                oxn::MAX_SLOTS
            );
        }
        assert_hot_slices_disjoint(&slices, 40, 4);

        // Also check 900 MiB/PD ceiling (Purwa best-case): achieves up to 19–20 slots/layer!
        let (npu_900, _) = make_sim_multi_sess_npu(&[545, 557, 557, 577], &[20, 21, 21, 21], 900);
        let slices_900 = npu_900.alloc_moe_hot_tier(&layer_slots, 256).unwrap();
        let per_sess_900 = [
            slices_900[0].slots,
            slices_900[10].slots,
            slices_900[20].slots,
            slices_900[30].slots,
        ];
        assert!(
            per_sess_900.iter().all(|&hn| hn >= 17),
            "4-sess 900 MiB/PD expected >=17 slots/layer, got {per_sess_900:?}"
        );
        assert_hot_slices_disjoint(&slices_900, 40, 4);
    }

    #[test]
    fn device_session_plan_tries_three_before_four_and_handles_open_errors() {
        assert_eq!(
            default_device_session_slab_plan(None),
            vec![
                (1, 128 << 20),
                (2, 128 << 20),
                (2, 64 << 20),
                (1, 64 << 20),
                (1, 32 << 20),
                (2, 32 << 20),
                (3, 32 << 20),
                (4, 32 << 20),
            ]
        );
        assert_eq!(
            default_device_session_slab_plan(Some(1)),
            vec![(1, 128 << 20), (1, 64 << 20), (1, 32 << 20)]
        );
        assert_eq!(
            default_device_session_slab_plan(Some(2)),
            vec![(2, 128 << 20), (2, 64 << 20), (2, 32 << 20)]
        );
        assert_eq!(
            default_device_session_slab_plan(Some(3)),
            vec![(3, 32 << 20)]
        );
        assert_eq!(
            default_device_session_slab_plan(Some(4)),
            vec![(4, 32 << 20)]
        );
        assert_eq!(default_device_session_plan(None), vec![1, 2, 3, 4]);
        assert_eq!(default_device_session_plan(Some(3)), vec![3]);
        assert_eq!(default_device_session_plan(Some(4)), vec![4]);

        // Case 1: 128 MiB slabs fail fastrpc_mmap -> skips (1, 128M) & (2, 128M), lands on (2, 64M)!
        let mut tried = Vec::new();
        let res_64 = Qwen4NpuPrefill::open_with_session_slab_plan(
            &default_device_session_slab_plan(None),
            |ns| Ok(Box::new(oxn::emu::Emu::new(8 << 20, ns))),
            |ns, slab, _be| {
                tried.push((ns, slab));
                if slab > (64 << 20) {
                    Err("fastrpc_mmap ENOMEM on 128 MiB slab".into())
                } else {
                    Ok((ns, slab))
                }
            },
        );
        assert_eq!(res_64.unwrap(), (2, 64 << 20));
        assert_eq!(tried, vec![(1, 128 << 20), (2, 128 << 20), (2, 64 << 20)]);

        // Case 2: 128M & 64M hit mmap cap, (1, 32M) hits FastRPC MAX_SLOTS -> expands to (2, 32M)!
        let mut tried2 = Vec::new();
        let res_2 = Qwen4NpuPrefill::open_with_session_slab_plan(
            &default_device_session_slab_plan(None),
            |ns| Ok(Box::new(oxn::emu::Emu::new(8 << 20, ns))),
            |ns, slab, _be| {
                tried2.push((ns, slab));
                if slab >= (64 << 20) {
                    Err("fastrpc_mmap ENOMEM on >=64 MiB slab".into())
                } else if ns == 1 {
                    Err("qwen4-npu: exceeded 32-slot per-PD FastRPC table".into())
                } else {
                    Ok((ns, slab))
                }
            },
        );
        assert_eq!(res_2.unwrap(), (2, 32 << 20));
        assert_eq!(
            tried2,
            vec![
                (1, 128 << 20),
                (2, 128 << 20),
                (2, 64 << 20),
                (1, 64 << 20),
                (1, 32 << 20),
                (2, 32 << 20),
            ]
        );

        // Case 3: ns=1..2 hit cap, stop at three PDs without opening a fourth.
        let mut opened3 = Vec::new();
        let res3 = Qwen4NpuPrefill::open_with_session_slab_plan(
            &default_device_session_slab_plan(None),
            |ns| {
                opened3.push(ns);
                if ns == 4 {
                    Err("device only supports 3 CDSP sessions".into())
                } else {
                    Ok(Box::new(oxn::emu::Emu::new(8 << 20, ns)))
                }
            },
            |ns, _slab, _be| {
                if ns <= 2 {
                    Err("fastrpc_mmap ENOMEM".into())
                } else {
                    Ok(ns)
                }
            },
        );
        assert_eq!(res3.unwrap(), 3);
        assert_eq!(opened3, vec![1, 2, 2, 1, 1, 2, 3]);

        // Case 4: opening ns=1 fails (no DSP) -> fails immediately without probing further entries.
        let mut opened4 = Vec::new();
        let res4: Result<usize, String> = Qwen4NpuPrefill::open_with_session_slab_plan(
            &default_device_session_slab_plan(None),
            |ns| {
                opened4.push(ns);
                Err("no /dev/fastrpc-cdsp".into())
            },
            |ns, _slab, _| Ok(ns),
        );
        assert!(res4.is_err());
        assert_eq!(opened4, vec![1]);
    }

    #[test]
    fn moe_staging_upgrades_ns2_and_ns4_to_po2_16mib_xy() {
        for &(ns, want_w_mib) in &[(2usize, 64usize), (4usize, 32usize)] {
            let pd_usage = Arc::new(PdUsage::new(ns));
            let backend: Box<dyn Backend> = Box::new(BoundedBackend {
                inner: Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, ns, oxn::CAPS_ALL)),
                usage: Arc::clone(&pd_usage),
            });
            let ctx = NpuCtx::new(
                backend,
                NpuConfig {
                    budget_bytes: ns * (64 << 20),
                    kc_max: 0,
                    ycol: true,
                    pack_threads: 1,
                    cpu_rows_pct: 0,
                    weights: WFmt::W8,
                    max_blob_bytes: 32 << 20,
                    audit: false,
                    act_bytes: qwen4_npu_act_bytes(ns),
                    out_bytes: qwen4_npu_out_bytes(ns),
                },
            )
            .unwrap();
            let moe =
                Qwen4NpuPrefill::try_alloc_moe_staging_all(&ctx, &pd_usage, true, true, false);
            assert_eq!(moe.len(), ns);
            for (s, st_opt) in moe.iter().enumerate() {
                let st = st_opt.expect("MoE staging should allocate");
                assert!(
                    !st.is_fused_xyd(),
                    "ns={ns} s={s} should use separate Po2 x=16M, y=16M staging"
                );
                assert_eq!(st.w.len, want_w_mib << 20, "ns={ns} s={s} w.len");
                assert_eq!(st.x.len, 16 << 20, "ns={ns} s={s} x.len");
                assert_eq!(st.y.len, 16 << 20, "ns={ns} s={s} y.len");
                assert_eq!(st.d.len, QWEN4_NPU_MOE_D_BYTES, "ns={ns} s={s} d.len");
                // Double-buffered xy_half = 16 MiB / 2 = 8 MiB!
                assert_eq!(st.x.len.min(st.y.len) / 2, 8 << 20);
            }
        }
    }

    #[test]
    fn multi_session_diet_auto_chunks_oversized_t_without_cpu_fallback() {
        // Use small staging (act=32 KiB, out=32 KiB) so K=256, O=128 has max_rows=64:
        // calling eval / eval_mt with T=150 (> max_rows, non-multiple of 32!) MUST cleanly chunk
        // into 64 + 64 + 22 rows, matching full-staging single-pass output bit-exact with zero
        // panics and zero CPU fallback!
        let (k, o, t) = (256usize, 128usize, 150usize);
        let (raw, _) = make_q8_0_matrix(o, k);
        let build = |act_b: usize, out_b: usize| -> Qwen4NpuPrefill {
            let pd_usage = Arc::new(PdUsage::new(1));
            let backend: Box<dyn Backend> = Box::new(BoundedBackend {
                inner: Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL)),
                usage: Arc::clone(&pd_usage),
            });
            let mut ctx = NpuCtx::new(
                backend,
                NpuConfig {
                    budget_bytes: 32 << 20,
                    kc_max: 0,
                    ycol: true,
                    pack_threads: 1,
                    cpu_rows_pct: 0,
                    weights: WFmt::W8,
                    max_blob_bytes: 32 << 20,
                    audit: false,
                    act_bytes: act_b,
                    out_bytes: out_b,
                },
            )
            .unwrap();
            let lin = ctx
                .add_linear("blk.0.attn_q.weight", &raw, o, k, None)
                .unwrap()
                .unwrap();
            let mut linears = HashMap::new();
            linears.insert("blk.0.attn_q.weight".to_string(), lin);
            let act_bufs = Qwen4NpuPrefill::collect_act_bufs(&ctx);
            let stream_capable = ctx.supports_stream();
            pd_usage
                .stream_capable
                .store(stream_capable, Ordering::Release);
            let ctx = Arc::new(Mutex::new(ctx));
            let (async_slot, async_cv, async_done, moe_ready, async_thread) =
                Qwen4NpuPrefill::spawn_async_worker(Arc::clone(&ctx), None);
            Qwen4NpuPrefill {
                ctx,
                act_bufs,
                next_act_buf: vec![CacheLine(AtomicUsize::new(0))],
                last_dense_session: AtomicUsize::new(0),
                direct_act_enabled: false,
                direct_act: DirectActSlot::default(),
                direct_act_hits: AtomicU64::new(0),
                hc_out_buf: vec![None],
                hc_out_cache: [HcOutActSlot::default(), HcOutActSlot::default()],
                hc_out_pending: HcOutPending::default(),
                hc_out_act_hits: AtomicU64::new(0),
                pd_usage,
                linears,
                moe: vec![None],
                n_trunk_layers: 1,
                act_bytes: act_b,
                out_bytes: out_b,
                vtcm_bytes: 8 << 20,
                moe_slab_supported: false,
                moe_gather_rows_supported: false,
                moe_w4a8_supported: false,
                moe_w4a8_active: false.into(),
                hc_chain_supported: true,
                hc_pre_gated_supported: true,
                hc_swiglu_supported: true,
                batch_supported: true,
                hc_out_act_supported: false,
                w8a8_supported: true,
                w8a8_swiglu_supported: true,
                w8a8_active: false,
                w8a8_cfg: oxn::wfmt::W8a8Config::default(),
                shexp_w8a8_swiglu: false,
                mt_bar: SpinBarrier::default(),
                tile_next: CacheLine(AtomicUsize::new(0)),
                mt_slot: UnsafeCell::new(MtSlot::default()),
                async_slot,
                async_cv,
                async_done,
                moe_ready,
                async_thread: Some(async_thread),
                pack_err: AtomicBool::new(false),
                unpack_err: AtomicBool::new(false),
                failed: AtomicBool::new(false),
                calls: AtomicU64::new(0),
                rows: AtomicU64::new(0),
                moe_calls: AtomicU64::new(0),
                moe_cpu_retries: AtomicU64::new(0),
                moe_wait_failures: AtomicU64::new(0),
                moe_unpack_failures: AtomicU64::new(0),
                moe_experts: AtomicU64::new(0),
                moe_zero_copy_experts: AtomicU64::new(0),
                qsa_attn: QsaAttnState::default(),
                min_tokens: 32,
                fmt: WFmt::W8,
                placed_bytes: 0,
            }
        };

        let full = build(1 << 20, 1 << 20);
        let diet = build(32 << 10, 32 << 10);
        assert_eq!(diet.max_rows_for_shape(k, o), 64);

        let mut x = vec![0.0f32; t * k];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i * 37) % 101) as f32 * 0.01 - 0.5;
        }
        let mut y_ref = vec![0.0f32; t * o];
        let mut y_chunk = vec![0.0f32; t * o];
        full.eval("blk.0.attn_q.weight", k, o, t, &x, &mut y_ref)
            .unwrap();
        diet.eval("blk.0.attn_q.weight", k, o, t, &x, &mut y_chunk)
            .unwrap();
        assert_eq!(
            y_chunk, y_ref,
            "chunked eval must match single-pass bit-exact"
        );
        assert_eq!(
            diet.calls(),
            3,
            "150 rows at max_rows=64 must execute 3 chunks"
        );
        assert!(!diet.failed.load(Ordering::Acquire));

        // Verify multi-thread eval_mt chunking across 2 threads too!
        let diet_mt = Arc::new(diet);
        let mut y_mt = vec![0.0f32; t * o];
        let y_ptr = y_mt.as_mut_ptr() as usize;
        std::thread::scope(|sc| {
            for ith in 0..2 {
                let d = Arc::clone(&diet_mt);
                let xr = &x;
                sc.spawn(move || {
                    d.eval_mt(
                        "blk.0.attn_q.weight",
                        k,
                        o,
                        t,
                        xr,
                        y_ptr as *mut f32,
                        ith,
                        2,
                    )
                    .unwrap();
                });
            }
        });
        assert_eq!(
            y_mt, y_ref,
            "chunked eval_mt must match single-pass bit-exact"
        );
        assert!(!diet_mt.failed.load(Ordering::Acquire));

        // Gate geometry. Compare the same W8 projection with both actual
        // staging widths, including a partial last pass and signed zeros.
        let rows = 5504;
        let x: Vec<_> = (0..rows * k)
            .map(|i| ((i * 37) % 101) as f32 * 0.01 - 0.5)
            .collect();
        let project = |width: usize| {
            let engine = build(width * k * 2, width * o * 2);
            assert_eq!(engine.max_rows_for_shape(k, o), width);
            let mut out = vec![f32::NAN; rows * o];
            engine
                .eval("blk.0.attn_q.weight", k, o, rows, &x, &mut out)
                .unwrap();
            assert_eq!(engine.calls(), rows.div_ceil(width) as u64);
            assert!(out.iter().all(|y| y.is_finite()));
            out
        };
        let a = project(2048);
        let b = project(4096);
        for (i, (a, b)) in a.iter().zip(b).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "W8 element {i}");
        }
    }

    #[test]
    fn four_pd_session_window_hmx_lease_handoff_and_error_release() {
        struct TraceFailBackend {
            streams: Arc<Mutex<Vec<bool>>>,
            inner: oxn::emu::Emu,
            events: Arc<Mutex<Vec<(usize, bool)>>>,
            fail_on_gemm_call: Arc<AtomicUsize>,
            gemm_calls: Arc<AtomicUsize>,
        }

        impl Backend for TraceFailBackend {
            fn prefill_stream(&mut self, active: bool) {
                self.streams.lock().unwrap().push(active);
            }
            fn name(&self) -> &'static str {
                self.inner.name()
            }
            fn sessions(&self) -> usize {
                self.inner.sessions()
            }
            fn vtcm_bytes(&self) -> u32 {
                self.inner.vtcm_bytes()
            }
            fn alloc(&mut self, s: usize, bytes: usize) -> Result<oxn::Buf, String> {
                self.inner.alloc(s, bytes)
            }
            fn gemm(&mut self, s: usize, a: &oxn::GemmArgs) -> Result<oxn::GemmStats, String> {
                let n = self.gemm_calls.fetch_add(1, Ordering::AcqRel) + 1;
                let fail_at = self.fail_on_gemm_call.load(Ordering::Acquire);
                if fail_at > 0 && n == fail_at {
                    return Err(format!("injected mid-prefill DSP fault on s={s} call={n}"));
                }
                self.inner.gemm(s, a)
            }
            fn moe_ffn(&mut self, s: usize, a: &oxn::MoeFfnArgs) -> Result<oxn::GemmStats, String> {
                self.inner.moe_ffn(s, a)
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
            fn supports_moe_ffn_w4a8(&mut self) -> bool {
                self.inner.supports_moe_ffn_w4a8()
            }
            fn supports_moe_ffn_gather_rows(&mut self) -> bool {
                self.inner.supports_moe_ffn_gather_rows()
            }
            fn hc_chain(
                &mut self,
                s: usize,
                a: &oxn::HcChainArgs,
            ) -> Result<oxn::GemmStats, String> {
                self.inner.hc_chain(s, a)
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
            fn batch(&mut self, s: usize, a: &oxn::BatchArgs) -> Result<oxn::GemmStats, String> {
                self.inner.batch(s, a)
            }
            fn supports_batch(&mut self) -> bool {
                self.inner.supports_batch()
            }
            fn gemm_w8a8(
                &mut self,
                s: usize,
                a: &oxn::GemmW8a8Args,
            ) -> Result<oxn::GemmStats, String> {
                self.inner.gemm_w8a8(s, a)
            }
            fn supports_w8a8(&mut self) -> bool {
                self.inner.supports_w8a8()
            }
            fn supports_hc_out_act(&mut self) -> bool {
                self.inner.supports_hc_out_act()
            }
            fn set_resmode(&mut self, s: usize, hold: bool) -> Result<(), String> {
                self.inner.set_resmode(s, hold)?;
                self.events.lock().unwrap().push((s, hold));
                Ok(())
            }
            fn free_last(&mut self, b: oxn::Buf) -> Result<(), String> {
                self.inner.free_last(b)
            }
        }

        let ns = 4usize;
        let n_layers = 40usize;
        let (k, o, t) = (64usize, 64usize, 32usize);
        let build_4pd = || {
            let streams = Arc::new(Mutex::new(Vec::new()));
            let events = Arc::new(Mutex::new(Vec::<(usize, bool)>::new()));
            let fail_at = Arc::new(AtomicUsize::new(0));
            let gemm_calls = Arc::new(AtomicUsize::new(0));
            let pd_usage = Arc::new(PdUsage::new(ns));
            let backend: Box<dyn Backend> = Box::new(BoundedBackend {
                inner: Box::new(TraceFailBackend {
                    streams: Arc::clone(&streams),
                    inner: oxn::emu::Emu::with_moe_caps(8 << 20, ns, oxn::CAPS_ALL),
                    events: Arc::clone(&events),
                    fail_on_gemm_call: Arc::clone(&fail_at),
                    gemm_calls: Arc::clone(&gemm_calls),
                }),
                usage: Arc::clone(&pd_usage),
            });
            let mut ctx = NpuCtx::new(
                backend,
                NpuConfig {
                    budget_bytes: ns * (64 << 20),
                    kc_max: 0,
                    ycol: true,
                    pack_threads: 1,
                    cpu_rows_pct: 0,
                    weights: WFmt::W8,
                    max_blob_bytes: 32 << 20,
                    audit: false,
                    act_bytes: 1 << 20,
                    out_bytes: 1 << 20,
                },
            )
            .unwrap();
            let (q8, _) = make_q8_0_matrix(o, k);
            let mut linears = HashMap::new();
            for l in 0..n_layers {
                let s = contiguous_layer_session(l as i32, n_layers, ns);
                for suffix in ["attn_q.weight", "attn_out.weight"] {
                    let name = format!("blk.{l}.{suffix}");
                    let lin = ctx
                        .add_linear_w8_on_session(&name, &q8, o, k, None, Some(s))
                        .unwrap()
                        .unwrap();
                    assert_eq!(lin.session, s);
                    linears.insert(name, lin);
                }
            }
            let act_bufs = Qwen4NpuPrefill::collect_act_bufs(&ctx);
            let next_act_buf = (0..ns).map(|_| CacheLine(AtomicUsize::new(0))).collect();
            let stream_capable = ctx.supports_stream();
            pd_usage
                .stream_capable
                .store(stream_capable, Ordering::Release);
            let ctx = Arc::new(Mutex::new(ctx));
            let (async_slot, async_cv, async_done, moe_ready, async_thread) =
                Qwen4NpuPrefill::spawn_async_worker(Arc::clone(&ctx), None);
            let npu = Qwen4NpuPrefill {
                ctx,
                act_bufs,
                next_act_buf,
                last_dense_session: AtomicUsize::new(0),
                direct_act_enabled: false,
                direct_act: DirectActSlot::default(),
                direct_act_hits: AtomicU64::new(0),
                hc_out_buf: vec![None; ns],
                hc_out_cache: [HcOutActSlot::default(), HcOutActSlot::default()],
                hc_out_pending: HcOutPending::default(),
                hc_out_act_hits: AtomicU64::new(0),
                pd_usage,
                linears,
                moe: vec![None; ns],
                n_trunk_layers: n_layers,
                act_bytes: 1 << 20,
                out_bytes: 1 << 20,
                vtcm_bytes: 8 << 20,
                moe_slab_supported: true,
                moe_gather_rows_supported: true,
                moe_w4a8_supported: false,
                moe_w4a8_active: false.into(),
                hc_chain_supported: true,
                hc_pre_gated_supported: true,
                hc_swiglu_supported: true,
                batch_supported: true,
                hc_out_act_supported: false,
                w8a8_supported: false,
                w8a8_swiglu_supported: false,
                w8a8_active: false,
                w8a8_cfg: oxn::wfmt::W8a8Config::default(),
                shexp_w8a8_swiglu: false,
                mt_bar: SpinBarrier::default(),
                tile_next: CacheLine(AtomicUsize::new(0)),
                mt_slot: UnsafeCell::new(MtSlot::default()),
                async_slot,
                async_cv,
                async_done,
                moe_ready,
                async_thread: Some(async_thread),
                pack_err: AtomicBool::new(false),
                unpack_err: AtomicBool::new(false),
                failed: AtomicBool::new(false),
                calls: AtomicU64::new(0),
                rows: AtomicU64::new(0),
                moe_calls: AtomicU64::new(0),
                moe_cpu_retries: AtomicU64::new(0),
                moe_wait_failures: AtomicU64::new(0),
                moe_unpack_failures: AtomicU64::new(0),
                moe_experts: AtomicU64::new(0),
                moe_zero_copy_experts: AtomicU64::new(0),
                qsa_attn: QsaAttnState::default(),
                min_tokens: 32,
                fmt: WFmt::W8,
                placed_bytes: 0,
            };
            (npu, events, fail_at, streams)
        };

        let x = vec![0.125f32; t * k];
        let mut y = vec![0.0f32; t * o];

        // 1. Full 40-layer pass (80 dense ops across 4 PDs, 10 layers/PD):
        //    only 4 HOLD acquires + 4 PEROP releases (zero per-op thrashing!).
        let (npu, events, _, streams) = build_4pd();
        for tokens in [0, 1, PREFILL_STREAM_MIN - 1] {
            drop(npu.begin_prefill_lease(tokens));
        }
        assert!(streams.lock().unwrap().is_empty());
        assert!(events.lock().unwrap().is_empty());
        {
            let _outer = npu.begin_prefill_lease(PREFILL_STREAM_MIN);
            assert_eq!(npu.hmx_lease_stats().active_lease_depth, 1);
            for l in 0..n_layers {
                let inner = (l == 5).then(|| npu.begin_prefill_lease(PREFILL_STREAM_MIN));
                npu.eval(&format!("blk.{l}.attn_q.weight"), k, o, t, &x, &mut y)
                    .unwrap();
                npu.eval(&format!("blk.{l}.attn_out.weight"), k, o, t, &x, &mut y)
                    .unwrap();
                drop(inner); // nested guard drop must NOT prematurely release HOLD!
                assert_eq!(
                    npu.hmx_lease_stats().active_hold_session,
                    Some(contiguous_layer_session(l as i32, n_layers, ns))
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
                    (3, true),
                ],
                "80 ops across 40 contiguous layers on 4 PDs must switch HOLD only 3 times"
            );
        }
        // Outermost PrefillHmxLeaseGuard dropped -> PD3 released cleanly back to PEROP!
        assert_eq!(
            *events.lock().unwrap(),
            vec![
                (0, true),
                (0, false),
                (1, true),
                (1, false),
                (2, true),
                (2, false),
                (3, true),
                (3, false),
            ]
        );
        assert_eq!(*streams.lock().unwrap(), [true, false]);
        let st = npu.hmx_lease_stats();
        assert_eq!(st.active_hold_session, None);
        assert_eq!(st.acquires, 4);
        assert_eq!(st.releases, 4);
        assert_eq!(st.active_lease_depth, 0);

        // 2. Early exit (e.g. `?` error on layer 15 mid-PD1) MUST release PD1 via RAII guard!
        events.lock().unwrap().clear();
        let early: Result<(), &'static str> = (|| {
            let _lease = npu.begin_prefill_lease(PREFILL_STREAM_MIN);
            for l in 0..=15 {
                npu.eval(&format!("blk.{l}.attn_q.weight"), k, o, t, &x, &mut y)
                    .unwrap();
                if l == 15 {
                    return Err("simulated early exit mid-PD1");
                }
            }
            Ok(())
        })();
        assert!(early.is_err());
        assert_eq!(*streams.lock().unwrap(), [true, false, true, false]);
        assert_eq!(
            *events.lock().unwrap(),
            vec![(0, true), (0, false), (1, true), (1, false)],
            "RAII guard drop on early return must release PD1 back to PEROP"
        );
        assert_eq!(npu.hmx_lease_stats().active_hold_session, None);

        // 3. Mid-layer DSP error on PD1 via C callback MUST latch fail AND immediately release PD1!
        let (npu_err, events_err, fail_at, streams_err) = build_4pd();
        fail_at.store(12, Ordering::Release); // 10 ops on PD0 + 2nd op on PD1
        {
            let _lease = npu_err.begin_prefill_lease(PREFILL_STREAM_MIN);
            let ud = (&npu_err as *const Qwen4NpuPrefill) as *mut c_void;
            let mut saw_err = false;
            for l in 0..20 {
                let cname = std::ffi::CString::new(format!("blk.{l}.attn_q.weight")).unwrap();
                let rc = unsafe {
                    npu_mm_cb(
                        cname.as_ptr(),
                        k as i64,
                        o as i64,
                        t as i64,
                        x.as_ptr(),
                        y.as_mut_ptr(),
                        0,
                        1,
                        ud,
                    )
                };
                if rc != 0 {
                    saw_err = true;
                    // Even BEFORE `_lease` drops, `latch_fail_and_release` released PD1!
                    assert_eq!(
                        npu_err.hmx_lease_stats().active_hold_session,
                        None,
                        "mid-prefill DSP fault must immediately release VTCM+HMX HOLD"
                    );
                    break;
                }
            }
            assert!(saw_err, "expected injected DSP fault on PD1");
        }
        assert_eq!(
            *events_err.lock().unwrap(),
            vec![(0, true), (0, false), (1, true), (1, false)],
            "fault release + guard drop must release PD1 exactly once without double-release"
        );
        assert_eq!(npu_err.hmx_lease_stats().active_hold_session, None);
        assert_eq!(*streams_err.lock().unwrap(), [true, false]);
    }

    #[test]
    #[expect(clippy::needless_range_loop)]
    fn v0515_wave10b_qwen4_qsa_d256_kv_q8_and_f16_parity() {
        // Construct a 2-session emulated Qwen4NpuPrefill with Wave 10B `CAP_ATTN | CAP_ATTN_V2`
        // and verify `D=256, H=16, H_kv=2, GQA=8` multi-threaded (`nth=4`) causal QSA for both:
        //   1. `ATTN_F_KV_Q8` (interleaved Q8_0 KV layout matching `flash_graph.cpp` permute!),
        //   2. `F16` KV layout,
        //   3. `q_pos0 = 0` AND `q_pos0 = 96` (non-zero prefix) AND multi-tile `n_rows > q_tile`,
        // verifying `cos >= 0.99999` vs exact FP32 CPU QSA reference!
        let ns = 2usize;
        let pd_usage = Arc::new(PdUsage::new(ns));
        let backend: Box<dyn Backend> = Box::new(BoundedBackend {
            inner: Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, ns, oxn::CAPS_ALL)),
            usage: Arc::clone(&pd_usage),
        });
        let ctx = NpuCtx::new(
            backend,
            NpuConfig {
                budget_bytes: 32 << 20,
                kc_max: 0,
                ycol: true,
                pack_threads: 1,
                cpu_rows_pct: 0,
                weights: WFmt::W8,
                max_blob_bytes: 32 << 20,
                audit: false,
                // Compact 512 KiB act/out so `n_rows = 96` exercises multi-tile (`q_tile = 64`)!
                act_bytes: 512 << 10,
                out_bytes: 512 << 10,
            },
        )
        .unwrap();
        assert!(ctx.supports_attn() && ctx.supports_attn_v2());
        let kv_bufs: Vec<Option<oxn::Buf>> = (0..ns)
            .map(|s| ctx.alloc_aux_buf(s, 4 << 20).ok())
            .collect();
        let act_bufs = Qwen4NpuPrefill::collect_act_bufs(&ctx);
        let next_act_buf = (0..ns).map(|_| CacheLine(AtomicUsize::new(0))).collect();
        let stream_capable = ctx.supports_stream();
        pd_usage
            .stream_capable
            .store(stream_capable, Ordering::Release);
        let ctx = Arc::new(Mutex::new(ctx));
        let (async_slot, async_cv, async_done, moe_ready, async_thread) =
            Qwen4NpuPrefill::spawn_async_worker(Arc::clone(&ctx), None);
        let npu = Qwen4NpuPrefill {
            ctx,
            act_bufs,
            next_act_buf,
            last_dense_session: AtomicUsize::new(0),
            direct_act_enabled: false,
            direct_act: DirectActSlot::default(),
            direct_act_hits: AtomicU64::new(0),
            hc_out_buf: vec![None; ns],
            hc_out_cache: [HcOutActSlot::default(), HcOutActSlot::default()],
            hc_out_pending: HcOutPending::default(),
            hc_out_act_hits: AtomicU64::new(0),
            pd_usage,
            linears: HashMap::new(),
            moe: vec![None; ns],
            n_trunk_layers: 40,
            act_bytes: 512 << 10,
            out_bytes: 512 << 10,
            vtcm_bytes: 8 << 20,
            moe_slab_supported: true,
            moe_gather_rows_supported: true,
            moe_w4a8_supported: false,
            moe_w4a8_active: false.into(),
            hc_chain_supported: true,
            hc_pre_gated_supported: true,
            hc_swiglu_supported: true,
            batch_supported: true,
            hc_out_act_supported: false,
            w8a8_supported: false,
            w8a8_swiglu_supported: false,
            w8a8_active: false,
            w8a8_cfg: oxn::wfmt::W8a8Config::default(),
            shexp_w8a8_swiglu: false,
            mt_bar: SpinBarrier::default(),
            tile_next: CacheLine(AtomicUsize::new(0)),
            mt_slot: UnsafeCell::new(MtSlot::default()),
            async_slot,
            async_cv,
            async_done,
            moe_ready,
            async_thread: Some(async_thread),
            pack_err: AtomicBool::new(false),
            unpack_err: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            calls: AtomicU64::new(0),
            rows: AtomicU64::new(0),
            moe_calls: AtomicU64::new(0),
            moe_cpu_retries: AtomicU64::new(0),
            moe_wait_failures: AtomicU64::new(0),
            moe_unpack_failures: AtomicU64::new(0),
            moe_experts: AtomicU64::new(0),
            moe_zero_copy_experts: AtomicU64::new(0),
            qsa_attn: QsaAttnState {
                v2_supported: true,
                enabled: true,
                kv_bufs,
                calls: AtomicU64::new(0),
                kv_q8_calls: AtomicU64::new(0),
                busy: AtomicBool::new(false),
                tile_ok: AtomicBool::new(false),
            },
            min_tokens: 32,
            fmt: WFmt::W8,
            placed_bytes: 0,
        };
        assert!(npu.supports_attn_v2());
        assert!(npu.has_qsa_attn());

        let (hd, heads, n_kvh) = (256usize, 16usize, 2usize);
        let gqa = heads / n_kvh;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut seed = 0x517c_c1b7_2722_0a95u64;
        let mut rnd = || -> f32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (((seed >> 11) as f64 / (1u64 << 53) as f64) as f32 * 2.0 - 1.0) * 0.5
        };

        let cos_sim = |a: &[f32], b: &[f32]| -> f64 {
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += x as f64 * y as f64;
                na += x as f64 * x as f64;
                nb += y as f64 * y as f64;
            }
            dot / (na.sqrt() * nb.sqrt())
        };

        // Quantize one f32 row of length 256 into ggml `block_q8_0` (272 bytes) + return exact deq f32.
        let quant_q8_0_row = |src: &[f32]| -> (Vec<u8>, Vec<f32>) {
            let mut raw = vec![0u8; 272];
            let mut deq = vec![0.0f32; 256];
            for bi in 0..8 {
                let mut amax = 0.0f32;
                for j in 0..32 {
                    amax = amax.max(src[bi * 32 + j].abs());
                }
                let d = amax / 127.0;
                let dh = oxn::tiles::f32_to_half(d);
                let df = oxn::tiles::half_to_f32(dh);
                raw[bi * 34..bi * 34 + 2].copy_from_slice(&dh.to_le_bytes());
                let inv = if df != 0.0 { 1.0 / df } else { 0.0 };
                for j in 0..32 {
                    let q = (src[bi * 32 + j] * inv).round().clamp(-127.0, 127.0) as i8;
                    raw[bi * 34 + 2 + j] = q as u8;
                    deq[bi * 32 + j] = q as f32 * df;
                }
            }
            (raw, deq)
        };

        for &(layer_il, n_rows, q_pos0, kv_q8) in &[
            (3i32, 96usize, 0usize, true),    // PD0, multi-tile (64+32), Q8_0 KV
            (23i32, 64usize, 96usize, true),  // PD1, non-zero prefix p0=96, Q8_0 KV
            (11i32, 64usize, 32usize, false), // PD0, non-zero prefix p0=32, F16 KV
        ] {
            let n_kv = q_pos0 + n_rows;
            // Exact `flash_graph.cpp` permuted Q layout: `[D, n_rows, heads]` -> nb1 = D*4, nb2 = n_rows*D*4
            let q_nb1 = hd * 4;
            let q_nb2 = n_rows * q_nb1;
            let q: Vec<f32> = (0..heads * n_rows * hd).map(|_| rnd()).collect();

            // Exact `flash_graph.cpp` permuted K/V layout: interleaved heads per position (`nb1 = 2*rb, nb2 = rb`)
            let rb = if kv_q8 { 272usize } else { hd * 2 };
            let kv_nb1 = n_kvh * rb;
            let kv_nb2 = rb;
            let mut k_raw = vec![0u8; n_kv * kv_nb1];
            let mut v_raw = vec![0u8; n_kv * kv_nb1];
            let mut k_ref = vec![0.0f32; n_kvh * n_kv * hd];
            let mut v_ref = vec![0.0f32; n_kvh * n_kv * hd];
            for pos in 0..n_kv {
                for kvh in 0..n_kvh {
                    let kf: Vec<f32> = (0..hd).map(|_| rnd()).collect();
                    let vf: Vec<f32> = (0..hd).map(|_| rnd()).collect();
                    let off = pos * kv_nb1 + kvh * kv_nb2;
                    if kv_q8 {
                        let (kr, kd) = quant_q8_0_row(&kf);
                        let (vr, vd) = quant_q8_0_row(&vf);
                        k_raw[off..off + rb].copy_from_slice(&kr);
                        v_raw[off..off + rb].copy_from_slice(&vr);
                        k_ref[(kvh * n_kv + pos) * hd..(kvh * n_kv + pos + 1) * hd]
                            .copy_from_slice(&kd);
                        v_ref[(kvh * n_kv + pos) * hd..(kvh * n_kv + pos + 1) * hd]
                            .copy_from_slice(&vd);
                    } else {
                        let mut kh = vec![0u16; hd];
                        let mut vh = vec![0u16; hd];
                        oxn::tiles::f32s_to_halfs(&kf, &mut kh);
                        oxn::tiles::f32s_to_halfs(&vf, &mut vh);
                        for d in 0..hd {
                            k_raw[off + d * 2..off + d * 2 + 2]
                                .copy_from_slice(&kh[d].to_le_bytes());
                            v_raw[off + d * 2..off + d * 2 + 2]
                                .copy_from_slice(&vh[d].to_le_bytes());
                            k_ref[(kvh * n_kv + pos) * hd + d] = oxn::tiles::half_to_f32(kh[d]);
                            v_ref[(kvh * n_kv + pos) * hd + d] = oxn::tiles::half_to_f32(vh[d]);
                        }
                    }
                }
            }

            // Exact `flash_graph.cpp` dst layout: `[D, heads, n_rows]` -> out_nb1 = D*4, out_nb2 = heads*D*4
            let out_nb1 = hd * 4;
            let out_nb2 = heads * out_nb1;
            let mut out = vec![0.0f32; n_rows * heads * hd];
            let out_addr = out.as_mut_ptr() as usize;
            let q_addr = q.as_ptr() as usize;
            let k_addr = k_raw.as_ptr() as usize;
            let v_addr = v_raw.as_ptr() as usize;

            let nth = 4usize;
            std::thread::scope(|sc| {
                for ith in 0..nth {
                    let npu_ref = &npu;
                    sc.spawn(move || {
                        let rc = unsafe {
                            npu_qsa_cb(
                                layer_il,
                                n_rows as i64,
                                heads as i64,
                                n_kvh as i64,
                                n_kv as i64,
                                q_pos0 as i64,
                                q_addr as *const f32,
                                q_nb1,
                                q_nb2,
                                k_addr as *const u8,
                                kv_nb1,
                                kv_nb2,
                                v_addr as *const u8,
                                kv_nb1,
                                kv_nb2,
                                out_addr as *mut f32,
                                out_nb1,
                                out_nb2,
                                scale,
                                i32::from(kv_q8),
                                ith as c_int,
                                nth as c_int,
                                (npu_ref as *const Qwen4NpuPrefill) as *mut c_void,
                            )
                        };
                        assert_eq!(rc, 0, "npu_qsa_cb failed on ith={ith}");
                    });
                }
            });

            // Exact FP32 CPU reference
            let mut ref_out = vec![0.0f32; n_rows * heads * hd];
            for t in 0..n_rows {
                let valid = q_pos0 + t + 1;
                for h in 0..heads {
                    let kvh = h / gqa;
                    let q_off = (h * n_rows + t) * hd;
                    let mut scores = vec![0.0f32; valid];
                    let mut m = f32::NEG_INFINITY;
                    for j in 0..valid {
                        let k_off = (kvh * n_kv + j) * hd;
                        let mut dot = 0.0f32;
                        for d in 0..hd {
                            dot += q[q_off + d] * k_ref[k_off + d];
                        }
                        let s = dot * scale;
                        scores[j] = s;
                        m = m.max(s);
                    }
                    let mut acc = vec![0.0f32; hd];
                    let mut sum = 0.0f32;
                    for (j, &s) in scores.iter().enumerate() {
                        let p = (s - m).exp();
                        sum += p;
                        let v_off = (kvh * n_kv + j) * hd;
                        for d in 0..hd {
                            acc[d] += p * v_ref[v_off + d];
                        }
                    }
                    let inv = 1.0 / sum;
                    let o_off = (t * heads + h) * hd;
                    for d in 0..hd {
                        ref_out[o_off + d] = acc[d] * inv;
                    }
                }
            }
            let c = cos_sim(&ref_out, &out);
            assert!(
                c >= 0.99999,
                "Qwen4 D=256 QSA (il={layer_il}, n={n_rows}, p0={q_pos0}, q8={kv_q8}) cos={c:.7} < 0.99999"
            );
        }
        // Call 1 (96 rows, q_tile=64 -> 2 tiles, Q8) + Call 2 (64 rows -> 1 tile, Q8) + Call 3 (64 rows -> 1 tile, F16)
        assert_eq!(npu.attn_calls(), 4);
        assert_eq!(npu.attn_kv_q8_calls(), 3);
    }

    #[test]
    fn v0515_wave10b_qwen4_qsa_gating_wave10a_and_busy_fallback() {
        // 1. Wave 10A skeleton (`!CAP_ATTN_V2`) must report `supports_attn_v2() == false` & `has_qsa_attn() == false`.
        let npu_10a =
            Qwen4NpuPrefill::open_for_moe_test(oxn::CAPS_ALL & !oxn::CAP_ATTN_V2, 8 << 20);
        assert!(!npu_10a.supports_attn_v2());
        assert!(!npu_10a.has_qsa_attn());
        assert!(!npu_10a.qsa_attn_ready(3, 128, 16, 2, 128, true));

        // 2. Ready check enforces `n_rows >= 32` (decode / MTP verify stays on CPU) and KV capacity bounds.
        let pd_usage = Arc::new(PdUsage::new(1));
        let backend: Box<dyn Backend> = Box::new(BoundedBackend {
            inner: Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL)),
            usage: Arc::clone(&pd_usage),
        });
        let ctx = NpuCtx::new(
            backend,
            NpuConfig {
                budget_bytes: 32 << 20,
                kc_max: 0,
                ycol: true,
                pack_threads: 1,
                cpu_rows_pct: 0,
                weights: WFmt::W8,
                max_blob_bytes: 32 << 20,
                audit: false,
                act_bytes: 1 << 20,
                out_bytes: 1 << 20,
            },
        )
        .unwrap();
        let kv_buf = ctx.alloc_aux_buf(0, 1 << 20).unwrap(); // 1 MiB -> fits ~960 Q8_0 tokens, ~512 F16 tokens
        let act_bufs = Qwen4NpuPrefill::collect_act_bufs(&ctx);
        let ctx = Arc::new(Mutex::new(ctx));
        let (async_slot, async_cv, async_done, moe_ready, async_thread) =
            Qwen4NpuPrefill::spawn_async_worker(Arc::clone(&ctx), None);
        let npu = Qwen4NpuPrefill {
            ctx,
            act_bufs,
            next_act_buf: vec![CacheLine(AtomicUsize::new(0))],
            last_dense_session: AtomicUsize::new(0),
            direct_act_enabled: false,
            direct_act: DirectActSlot::default(),
            direct_act_hits: AtomicU64::new(0),
            hc_out_buf: vec![None],
            hc_out_cache: [HcOutActSlot::default(), HcOutActSlot::default()],
            hc_out_pending: HcOutPending::default(),
            hc_out_act_hits: AtomicU64::new(0),
            pd_usage,
            linears: HashMap::new(),
            moe: vec![None],
            n_trunk_layers: 40,
            act_bytes: 1 << 20,
            out_bytes: 1 << 20,
            vtcm_bytes: 8 << 20,
            moe_slab_supported: true,
            moe_gather_rows_supported: true,
            moe_w4a8_supported: false,
            moe_w4a8_active: false.into(),
            hc_chain_supported: true,
            hc_pre_gated_supported: true,
            hc_swiglu_supported: true,
            batch_supported: true,
            hc_out_act_supported: false,
            w8a8_supported: false,
            w8a8_swiglu_supported: false,
            w8a8_active: false,
            w8a8_cfg: oxn::wfmt::W8a8Config::default(),
            shexp_w8a8_swiglu: false,
            mt_bar: SpinBarrier::default(),
            tile_next: CacheLine(AtomicUsize::new(0)),
            mt_slot: UnsafeCell::new(MtSlot::default()),
            async_slot: Arc::clone(&async_slot),
            async_cv,
            async_done,
            moe_ready,
            async_thread: Some(async_thread),
            pack_err: AtomicBool::new(false),
            unpack_err: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            calls: AtomicU64::new(0),
            rows: AtomicU64::new(0),
            moe_calls: AtomicU64::new(0),
            moe_cpu_retries: AtomicU64::new(0),
            moe_wait_failures: AtomicU64::new(0),
            moe_unpack_failures: AtomicU64::new(0),
            moe_experts: AtomicU64::new(0),
            moe_zero_copy_experts: AtomicU64::new(0),
            qsa_attn: QsaAttnState {
                v2_supported: true,
                enabled: true,
                kv_bufs: vec![Some(kv_buf)],
                calls: AtomicU64::new(0),
                kv_q8_calls: AtomicU64::new(0),
                busy: AtomicBool::new(false),
                tile_ok: AtomicBool::new(false),
            },
            min_tokens: 32,
            fmt: WFmt::W8,
            placed_bytes: 0,
        };
        // Decode / MTP verify (`n_rows < 32`) rejected cleanly:
        assert!(!npu.qsa_attn_ready(3, 16, 16, 2, 128, true));
        // Prefill (`n_rows >= 32`) accepted when fitting in 1 MiB `attn_kv`:
        assert!(npu.qsa_attn_ready(3, 64, 16, 2, 768, true));
        // F16 KV at 768 tokens exceeds 1 MiB (`2 * 2 * 768 * 512 = 1.5 MiB`), while Q8_0 fits!
        assert!(!npu.qsa_attn_ready(3, 64, 16, 2, 768, false));

        // 3. When an async dense/shexp op is in flight, `npu_qsa_cb` MUST cleanly return `-1`!
        async_slot.lock().unwrap().in_flight = true;
        let q = vec![0.1f32; 32 * 16 * 256];
        let k = vec![0u8; 32 * 2 * 272];
        let v = vec![0u8; 32 * 2 * 272];
        let mut out = vec![0.0f32; 32 * 16 * 256];
        let rc_busy = unsafe {
            npu_qsa_cb(
                3,
                32,
                16,
                2,
                32,
                0,
                q.as_ptr(),
                256 * 4,
                32 * 256 * 4,
                k.as_ptr(),
                2 * 272,
                272,
                v.as_ptr(),
                2 * 272,
                272,
                out.as_mut_ptr(),
                256 * 4,
                16 * 256 * 4,
                1.0 / 16.0,
                1,
                0,
                1,
                (&npu as *const Qwen4NpuPrefill) as *mut c_void,
            )
        };
        assert_eq!(
            rc_busy, -1,
            "must fall back cleanly when async dense op is in flight"
        );
        async_slot.lock().unwrap().in_flight = false;
        assert_eq!(npu.attn_calls(), 0);
        assert!(npu.qsa_attn_active());
        assert_eq!(npu.qsa_attn_identity(), "qsa-v2");
        assert!(!npu_10a.qsa_attn_active());
        assert_eq!(npu_10a.qsa_attn_identity(), "qsa-off");
    }

    #[test]
    fn v0515_wave10b_qwen4_qsa_attn_kv_preserves_batch_slot_headroom() {
        let mk_ctx = || -> (NpuCtx, Arc<PdUsage>) {
            let pd_usage = Arc::new(PdUsage::new(1));
            let backend: Box<dyn Backend> = Box::new(BoundedBackend {
                inner: Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL)),
                usage: Arc::clone(&pd_usage),
            });
            let ctx = NpuCtx::new(
                backend,
                NpuConfig {
                    budget_bytes: 64 << 20,
                    kc_max: 0,
                    ycol: true,
                    pack_threads: 1,
                    cpu_rows_pct: 0,
                    weights: WFmt::W8,
                    max_blob_bytes: 32 << 20,
                    audit: false,
                    act_bytes: 1 << 20,
                    out_bytes: 1 << 20,
                },
            )
            .unwrap();
            (ctx, pd_usage)
        };

        // Case 1: Session already at `MAX_SLOTS - 1` with `batch_supported == true`:
        // QSA `attn_kv` MUST skip cleanly so the final FastRPC slot stays reserved for
        // lazy `NpuCtx::batch_cmd_buf`.
        {
            let (ctx, pd_usage) = mk_ctx();
            while pd_usage.used_slots(0) < oxn::MAX_SLOTS - 1 {
                ctx.alloc_aux_buf(0, 4096).unwrap();
            }
            assert_eq!(pd_usage.used_slots(0), oxn::MAX_SLOTS - 1);
            let bufs = try_alloc_qsa_attn_kv_bufs(&ctx, &pd_usage, true);
            assert!(
                bufs[0].is_none(),
                "QSA attn_kv must skip when used_slots == MAX_SLOTS - 1 and batch is supported"
            );
            assert_eq!(pd_usage.used_slots(0), oxn::MAX_SLOTS - 1);
            // Lazy `OXN_OP_BATCH` command buffer must still succeed in the preserved final slot!
            ctx.alloc_batch_cmd_buf(0)
                .expect("batch_cmd_buf must succeed in preserved final FastRPC slot");
            assert_eq!(pd_usage.used_slots(0), oxn::MAX_SLOTS);
        }

        // Case 2: Session at `MAX_SLOTS - 2` with `batch_supported == true`:
        // QSA `attn_kv` allocates cleanly AND still leaves the final slot for `batch_cmd_buf`.
        {
            let (ctx, pd_usage) = mk_ctx();
            while pd_usage.used_slots(0) < oxn::MAX_SLOTS - 2 {
                ctx.alloc_aux_buf(0, 4096).unwrap();
            }
            assert_eq!(pd_usage.used_slots(0), oxn::MAX_SLOTS - 2);
            let bufs = try_alloc_qsa_attn_kv_bufs(&ctx, &pd_usage, true);
            assert!(
                bufs[0].is_some(),
                "QSA attn_kv must allocate when used_slots == MAX_SLOTS - 2"
            );
            assert_eq!(pd_usage.used_slots(0), oxn::MAX_SLOTS - 1);
            ctx.alloc_batch_cmd_buf(0)
                .expect("batch_cmd_buf must still fit after QSA attn_kv allocation");
            assert_eq!(pd_usage.used_slots(0), oxn::MAX_SLOTS);
        }

        // Case 3: When `batch_supported == false`, no batch slot reservation is required so
        // `used_slots == MAX_SLOTS - 1` can allocate `attn_kv` into the final slot.
        {
            let (ctx, pd_usage) = mk_ctx();
            while pd_usage.used_slots(0) < oxn::MAX_SLOTS - 1 {
                ctx.alloc_aux_buf(0, 4096).unwrap();
            }
            let bufs = try_alloc_qsa_attn_kv_bufs(&ctx, &pd_usage, false);
            assert!(
                bufs[0].is_some(),
                "QSA attn_kv may use the last slot when batch_supported is false"
            );
            assert_eq!(pd_usage.used_slots(0), oxn::MAX_SLOTS);
        }
    }

    #[test]
    fn v0515_cross_session_shexp_chain_fallback_matches_fused() {
        let pd_usage = Arc::new(PdUsage::new(2));
        let backend: Box<dyn Backend> = Box::new(BoundedBackend {
            inner: Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 2, oxn::CAPS_ALL)),
            usage: Arc::clone(&pd_usage),
        });
        let mut ctx = NpuCtx::new(
            backend,
            NpuConfig {
                budget_bytes: 64 << 20,
                kc_max: 0,
                ycol: true,
                pack_threads: 1,
                cpu_rows_pct: 0,
                weights: WFmt::W8,
                max_blob_bytes: 32 << 20,
                audit: false,
                act_bytes: 1 << 20,
                out_bytes: 1 << 20,
            },
        )
        .unwrap();

        let (k, m, o, t) = (64usize, 32usize, 64usize, 32usize);
        let mk_q8 = |rows: usize, cols: usize, seed: usize| -> (Vec<u8>, Vec<f32>) {
            // Exact power-of-two IEEE-754 binary16 scales: 1/128, 1/64, 1/32, 1/16.
            const SCALES: [(u16, f32); 4] = [
                (0x2000, 1.0 / 128.0),
                (0x2400, 1.0 / 64.0),
                (0x2800, 1.0 / 32.0),
                (0x2C00, 1.0 / 16.0),
            ];
            let mut raw = Vec::with_capacity(rows * (cols / 32) * 34);
            let mut f32_w = vec![0.0f32; rows * cols];
            for r in 0..rows {
                for b in 0..(cols / 32) {
                    let (d_f16, d) = SCALES[(r + b + seed) % SCALES.len()];
                    raw.extend_from_slice(&d_f16.to_le_bytes());
                    for i in 0..32 {
                        let q = (((r * 13 + b * 7 + i * 3 + seed) % 15) as i8) - 7;
                        raw.push(q as u8);
                        f32_w[r * cols + b * 32 + i] = d * (q as f32);
                    }
                }
            }
            (raw, f32_w)
        };

        let (gu_raw, gu_f32) = mk_q8(2 * m, k, 1);
        let (dn_raw, dn_f32) = mk_q8(o, m, 2);

        // Place `gate_up` on session 0 and `down` on session 1 (simulates 4-PD slab boundary spill).
        let gu_lin = ctx
            .add_linear_w8_on_session(
                "blk.9.ffn_gate_up_shexp.fused",
                &gu_raw,
                2 * m,
                k,
                None,
                Some(0),
            )
            .unwrap()
            .unwrap();
        let dn_lin = ctx
            .add_linear_w8_on_session("blk.9.ffn_down_shexp.weight", &dn_raw, o, m, None, Some(1))
            .unwrap()
            .unwrap();
        assert_eq!(gu_lin.session, 0);
        assert_eq!(dn_lin.session, 1);

        let mut linears = HashMap::new();
        linears.insert("blk.9.ffn_gate_up_shexp.fused".to_string(), gu_lin);
        linears.insert("blk.9.ffn_down_shexp.weight".to_string(), dn_lin);

        let act_bufs = Qwen4NpuPrefill::collect_act_bufs(&ctx);
        let ctx = Arc::new(Mutex::new(ctx));
        let (async_slot, async_cv, async_done, moe_ready, async_thread) =
            Qwen4NpuPrefill::spawn_async_worker(Arc::clone(&ctx), None);
        let npu = Qwen4NpuPrefill {
            ctx,
            act_bufs,
            next_act_buf: vec![
                CacheLine(AtomicUsize::new(0)),
                CacheLine(AtomicUsize::new(0)),
            ],
            last_dense_session: AtomicUsize::new(0),
            direct_act_enabled: false,
            direct_act: DirectActSlot::default(),
            direct_act_hits: AtomicU64::new(0),
            hc_out_buf: vec![None, None],
            hc_out_cache: [HcOutActSlot::default(), HcOutActSlot::default()],
            hc_out_pending: HcOutPending::default(),
            hc_out_act_hits: AtomicU64::new(0),
            pd_usage,
            linears,
            moe: vec![None, None],
            n_trunk_layers: 40,
            act_bytes: 1 << 20,
            out_bytes: 1 << 20,
            vtcm_bytes: 8 << 20,
            moe_slab_supported: true,
            moe_gather_rows_supported: true,
            moe_w4a8_supported: false,
            moe_w4a8_active: false.into(),
            hc_chain_supported: true,
            hc_pre_gated_supported: true,
            hc_swiglu_supported: true,
            batch_supported: true,
            hc_out_act_supported: false,
            w8a8_supported: false,
            w8a8_swiglu_supported: false,
            w8a8_active: false,
            w8a8_cfg: oxn::wfmt::W8a8Config::default(),
            shexp_w8a8_swiglu: false,
            mt_bar: SpinBarrier::default(),
            tile_next: CacheLine(AtomicUsize::new(0)),
            mt_slot: UnsafeCell::new(MtSlot::default()),
            async_slot: Arc::clone(&async_slot),
            async_cv,
            async_done,
            moe_ready,
            async_thread: Some(async_thread),
            pack_err: AtomicBool::new(false),
            unpack_err: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            calls: AtomicU64::new(0),
            rows: AtomicU64::new(0),
            moe_calls: AtomicU64::new(0),
            moe_cpu_retries: AtomicU64::new(0),
            moe_wait_failures: AtomicU64::new(0),
            moe_unpack_failures: AtomicU64::new(0),
            moe_experts: AtomicU64::new(0),
            moe_zero_copy_experts: AtomicU64::new(0),
            qsa_attn: QsaAttnState {
                v2_supported: false,
                enabled: false,
                kv_bufs: vec![None, None],
                calls: AtomicU64::new(0),
                kv_q8_calls: AtomicU64::new(0),
                busy: AtomicBool::new(false),
                tile_ok: AtomicBool::new(false),
            },
            min_tokens: 32,
            fmt: WFmt::W8,
            placed_bytes: 0,
        };

        let mut x = vec![0.0f32; t * k];
        for r in 0..t {
            for c in 0..k {
                x[r * k + c] = 0.05 * ((((r * 17 + c * 11) % 19) as f32) - 9.0);
            }
        }
        let mut y = vec![0.0f32; t * o];
        npu.launch_shexp_chain_mt(
            "blk.9.ffn_gate_up_shexp.fused",
            "blk.9.ffn_down_shexp.weight",
            k,
            m,
            o,
            t,
            &x,
            0,
            1,
        )
        .expect("cross-session shexp_chain launch must succeed");
        npu.wait_shexp_chain_mt(o, t, y.as_mut_ptr(), 0, 1)
            .expect("cross-session shexp_chain wait must succeed");
        assert!(!npu.failed.load(Ordering::Acquire));
        assert_eq!(npu.last_dense_session.load(Ordering::Acquire), 1);

        // Reference: Y = (SiLU(X * W_gate^T) * (X * W_up^T)) * W_down^T
        let mut max_abs = 0.0f32;
        for r in 0..t {
            let mut mid = vec![0.0f32; m];
            for j in 0..m {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for c in 0..k {
                    g += x[r * k + c] * gu_f32[j * k + c];
                    u += x[r * k + c] * gu_f32[(m + j) * k + c];
                }
                mid[j] = (g / (1.0 + (-g).exp())) * u;
            }
            for j in 0..o {
                let mut acc = 0.0f32;
                for c in 0..m {
                    acc += mid[c] * dn_f32[j * m + c];
                }
                max_abs = max_abs.max((y[r * o + j] - acc).abs());
            }
        }
        assert!(
            max_abs < 0.05,
            "cross-session shexp_chain max_abs={max_abs} exceeded FP16 tolerance"
        );
    }

    #[test]
    fn v0516_qwen4_w4a8_moe_caps_and_gating() {
        // 1. Default (`Off`) stays strictly off even when `CAP_W4A8_MOE` is advertised.
        {
            let _g = TestW4a8MoeModeGuard::set(oxn::wfmt::W4a8MoeMode::Off);
            let npu = Qwen4NpuPrefill::open_for_moe_test(oxn::CAPS_ALL, 16 << 20);
            assert!(npu.supports_moe_ffn_w4a8());
            assert!(
                !npu.moe_w4a8_active(),
                "OXN_W4A8_MOE=off must keep W4A8 MoE disabled"
            );
            assert_eq!(npu.moe_w4a8_identity(), "strict");
        }

        // 2. `Auto` and `On` activate W4A8 MoE when `CAP_W4A8_MOE` is present.
        for mode in [oxn::wfmt::W4a8MoeMode::Auto, oxn::wfmt::W4a8MoeMode::On] {
            let _g = TestW4a8MoeModeGuard::set(mode);
            let npu = Qwen4NpuPrefill::open_for_moe_test(oxn::CAPS_ALL, 16 << 20);
            assert!(npu.supports_moe_ffn_w4a8());
            assert!(
                npu.moe_w4a8_active(),
                "OXN_W4A8_MOE={mode:?} with CAP_W4A8_MOE must activate W4A8 MoE"
            );
            assert_eq!(npu.moe_w4a8_identity(), "w4a8");

            // Wave 11 skeleton (lacking CAP_W4A8_MOE) must fall back cleanly to strict.
            let wave11_caps = oxn::CAPS_ALL & !oxn::CAP_W4A8_MOE;
            let legacy = Qwen4NpuPrefill::open_for_moe_test(wave11_caps, 16 << 20);
            assert!(!legacy.supports_moe_ffn_w4a8());
            assert!(
                !legacy.moe_w4a8_active(),
                "Wave 11 skeleton without CAP_W4A8_MOE must stay on strict MoE"
            );
            assert_eq!(legacy.moe_w4a8_identity(), "strict");
        }
    }

    #[test]
    fn v0517_qwen4_w8a8_env_and_k_blk_selection() {
        // 1. Default (`None` / `off` / `0`) stays strictly `Off` so `:strict` is bit-exact.
        assert_eq!(
            oxn::wfmt::parse_w8a8_env(None).mode,
            oxn::wfmt::W8a8Mode::Off
        );
        assert_eq!(
            oxn::wfmt::parse_w8a8_env(Some("off")).mode,
            oxn::wfmt::W8a8Mode::Off
        );
        assert_eq!(
            oxn::wfmt::parse_w8a8_env(Some("0")).mode,
            oxn::wfmt::W8a8Mode::Off
        );
        let auto = oxn::wfmt::parse_w8a8_env(Some("auto"));
        assert_eq!(auto.mode, oxn::wfmt::W8a8Mode::Auto);
        assert!(auto.fwht64 && !auto.two_pass && auto.k_blk == 512);
        let on_2p = oxn::wfmt::parse_w8a8_env(Some("2pass"));
        assert_eq!(on_2p.mode, oxn::wfmt::W8a8Mode::On);
        assert!(on_2p.fwht64 && on_2p.two_pass);
        let nofwht = oxn::wfmt::parse_w8a8_env(Some("nofwht"));
        assert_eq!(nofwht.mode, oxn::wfmt::W8a8Mode::On);
        assert!(!nofwht.fwht64 && !nofwht.two_pass);

        // 2. Thread-local guard overrides `w8a8_prepare_config()` cleanly.
        {
            let _g = TestW8a8ConfigGuard::set(on_2p);
            assert_eq!(w8a8_prepare_config(), on_2p);
        }

        // 3. `pick_w8a8_k_blk` keeps every Qwen4 dense trunk shape at wrap-proof `k_blk = 512`
        //    (`512 * 127 * 127 = 8,258,048 < 2^23` for 3-pass signed 24-bit HMX readouts):
        //    `attn_qkv_gate`/`attn_q`/`attn_kv_index_qk`/`shexp_gate_up` (K=2048),
        //    `ssm_out`/`attn_output`/`eh_proj` (K=4096), `ffn_down_shexp` (K=512).
        assert_eq!(pick_w8a8_k_blk(2048, 2048, auto, 8 << 20, false), Some(512));
        assert_eq!(pick_w8a8_k_blk(2048, 2048, auto, 8 << 20, true), Some(512));
        assert_eq!(pick_w8a8_k_blk(4096, 4096, auto, 8 << 20, false), Some(512));
        assert_eq!(pick_w8a8_k_blk(512, 512, auto, 8 << 20, false), Some(512));
        // `nofwht` stays on `cfg.k_blk = 512`.
        assert_eq!(
            pick_w8a8_k_blk(2048, 2048, nofwht, 8 << 20, true),
            Some(512)
        );
        // Tight 1 MiB VTCM must still select wrap-proof `k_blk = 512` cleanly.
        assert_eq!(pick_w8a8_k_blk(2048, 2048, auto, 1 << 20, true), Some(512));
        // Unaligned K=300 cannot use W8A8.
        assert_eq!(pick_w8a8_k_blk(300, 300, auto, 8 << 20, false), None);

        // 4. In explicit opt-in `OXN_W8A8=2pass` (FWHT64), `pick_w8a8_k_blk` unlocks `k_blk = 1024`
        //    on Qwen4's K=2048 and K=4096 dense & SwiGLU shapes (capped at 1536, never 2048).
        assert_eq!(
            pick_w8a8_k_blk(2048, 2048, on_2p, 8 << 20, false),
            Some(1024)
        );
        assert_eq!(
            pick_w8a8_k_blk(2048, 2048, on_2p, 8 << 20, true),
            Some(1024)
        );
        assert_eq!(
            pick_w8a8_k_blk(4096, 4096, on_2p, 8 << 20, false),
            Some(1024)
        );
        assert_eq!(pick_w8a8_k_blk(512, 512, on_2p, 8 << 20, false), Some(512));
        assert_eq!(
            pick_w8a8_k_blk(6144, 6144, on_2p, 8 << 20, false),
            Some(1536)
        );
        // 1 MiB VTCM fits k_blk = 1024; 512 KiB steps down cleanly from 1024 to 512.
        assert_eq!(
            pick_w8a8_k_blk(2048, 2048, on_2p, 1 << 20, true),
            Some(1024)
        );
        assert_eq!(
            pick_w8a8_k_blk(2048, 2048, on_2p, 512 << 10, true),
            Some(512)
        );
    }

    #[test]
    fn hyperdrive_d4_qwen4_2pass_certifies_k1024_and_isolates_identity() {
        struct NormalRows {
            o: usize,
            k: usize,
            data: Vec<f32>,
        }
        impl WeightRows for NormalRows {
            fn shape(&self) -> (usize, usize) {
                (self.o, self.k)
            }
            fn read_row(&self, i: usize, dst: &mut [f32]) -> Result<(), String> {
                dst.copy_from_slice(&self.data[i * self.k..(i + 1) * self.k]);
                Ok(())
            }
        }
        let mut s = 0xd4a1_5e1f_2048_1024u64;
        let mut norm = || {
            let mut sum = 0.0f32;
            for _ in 0..6 {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                let u = ((s.wrapping_mul(0x2545_f491_4f6c_dd1d)) >> 40) as f32 / 16_777_216.0;
                sum += u;
            }
            (sum - 3.0) * 0.04
        };
        let on_2p = oxn::wfmt::parse_w8a8_env(Some("2pass"));
        let mut ctx = NpuCtx::new(
            Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL)),
            NpuConfig {
                budget_bytes: 1 << 30,
                kc_max: 0,
                ycol: true,
                pack_threads: 1,
                cpu_rows_pct: 0,
                weights: WFmt::W8,
                max_blob_bytes: 64 << 20,
                audit: false,
                act_bytes: 8 << 20,
                out_bytes: 8 << 20,
            },
        )
        .unwrap();
        let dense_rows = NormalRows {
            o: 64,
            k: 2048,
            data: (0..64 * 2048).map(|_| norm()).collect(),
        };
        let dense_lin = place_w8a8_linear(
            &mut ctx,
            "blk.0.attn_q.weight",
            &dense_rows,
            1024,
            on_2p,
            Some(0),
            false,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            dense_lin.dense_fmt(),
            oxn::wfmt::DenseWFmt::W8A8 {
                k_blk: 1024,
                fwht64: true,
                two_pass: true
            }
        );
        assert!(dense_lin.certified_shift().is_some());

        let swiglu_lin = place_w8a8_linear(
            &mut ctx,
            "blk.0.ffn_gate_up_shexp.fused",
            &dense_rows,
            1024,
            on_2p,
            Some(0),
            true,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            swiglu_lin.dense_fmt(),
            oxn::wfmt::DenseWFmt::W8A8 {
                k_blk: 1024,
                fwht64: true,
                two_pass: true
            }
        );
        assert!(swiglu_lin.certified_shift().is_some());

        // Verify `w8a8_identity()` isolates certified 2-pass caches from legacy `"w8a8-2p"`.
        let mut linears = HashMap::new();
        linears.insert("blk.0.attn_q.weight".to_string(), dense_lin);
        linears.insert("blk.0.ffn_gate_up_shexp.fused".to_string(), swiglu_lin);
        let act_bufs = Qwen4NpuPrefill::collect_act_bufs(&ctx);
        let ctx = Arc::new(Mutex::new(ctx));
        let (async_slot, async_cv, async_done, moe_ready, async_thread) =
            Qwen4NpuPrefill::spawn_async_worker(Arc::clone(&ctx), None);
        let mut npu = Qwen4NpuPrefill {
            ctx,
            act_bufs,
            next_act_buf: vec![CacheLine(AtomicUsize::new(0))],
            last_dense_session: AtomicUsize::new(0),
            direct_act_enabled: false,
            direct_act: DirectActSlot::default(),
            direct_act_hits: AtomicU64::new(0),
            hc_out_buf: vec![None],
            hc_out_cache: [HcOutActSlot::default(), HcOutActSlot::default()],
            hc_out_pending: HcOutPending::default(),
            hc_out_act_hits: AtomicU64::new(0),
            pd_usage: Arc::new(PdUsage::new(1)),
            linears,
            moe: vec![None],
            n_trunk_layers: 40,
            act_bytes: 8 << 20,
            out_bytes: 8 << 20,
            vtcm_bytes: 8 << 20,
            moe_slab_supported: false,
            moe_gather_rows_supported: false,
            moe_w4a8_supported: false,
            moe_w4a8_active: false.into(),
            hc_chain_supported: false,
            hc_pre_gated_supported: false,
            hc_swiglu_supported: false,
            batch_supported: true,
            hc_out_act_supported: false,
            w8a8_supported: true,
            w8a8_swiglu_supported: true,
            w8a8_active: true,
            w8a8_cfg: on_2p,
            shexp_w8a8_swiglu: true,
            mt_bar: SpinBarrier::default(),
            tile_next: CacheLine(AtomicUsize::new(0)),
            mt_slot: UnsafeCell::new(MtSlot::default()),
            async_slot,
            async_cv,
            async_done,
            moe_ready,
            async_thread: Some(async_thread),
            pack_err: AtomicBool::new(false),
            unpack_err: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            calls: AtomicU64::new(0),
            rows: AtomicU64::new(0),
            moe_calls: AtomicU64::new(0),
            moe_cpu_retries: AtomicU64::new(0),
            moe_wait_failures: AtomicU64::new(0),
            moe_unpack_failures: AtomicU64::new(0),
            moe_experts: AtomicU64::new(0),
            moe_zero_copy_experts: AtomicU64::new(0),
            qsa_attn: QsaAttnState::default(),
            min_tokens: 32,
            fmt: WFmt::W8,
            placed_bytes: 0,
        };
        assert_eq!(npu.w8a8_identity(), "w8a8-2p-cert-swiglu-v2");
        npu.shexp_w8a8_swiglu = false;
        assert_eq!(npu.w8a8_identity(), "w8a8-2p-cert");
    }

    #[test]
    fn v0517_qwen4_w8a8_dense_shexp_swiglu_and_cross_session_parity() {
        let cos = |a: &[f32], b: &[f32]| -> f64 {
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += x as f64 * y as f64;
                na += x as f64 * x as f64;
                nb += y as f64 * y as f64;
            }
            dot / (na.sqrt() * nb.sqrt()).max(1e-12)
        };

        // Deterministic Q8_0 row-major tensor generator (dimensions multiples of 64/512 for W8A8).
        let mk_q8 = |rows: usize, cols: usize, seed: usize| -> (Vec<u8>, Vec<f32>) {
            const SCALES: [(u16, f32); 4] = [
                (0x2000, 1.0 / 128.0),
                (0x2400, 1.0 / 64.0),
                (0x2800, 1.0 / 32.0),
                (0x2C00, 1.0 / 16.0),
            ];
            let mut raw = Vec::with_capacity(rows * (cols / 32) * 34);
            let mut f32_w = vec![0.0f32; rows * cols];
            for r in 0..rows {
                for b in 0..(cols / 32) {
                    let (d_f16, d) = SCALES[(r * 3 + b * 5 + seed) % SCALES.len()];
                    raw.extend_from_slice(&d_f16.to_le_bytes());
                    for i in 0..32 {
                        let q = (((r * 17 + b * 11 + i * 7 + seed * 13) % 15) as i8) - 7;
                        raw.push(q as u8);
                        f32_w[r * cols + b * 32 + i] = d * (q as f32);
                    }
                }
            }
            (raw, f32_w)
        };

        let (k, m, o, t) = (512usize, 512usize, 512usize, 32usize);
        let (g_raw, g_f32) = mk_q8(m, k, 1);
        let (u_raw, u_f32) = mk_q8(m, k, 2);
        let (d_raw, d_f32) = mk_q8(o, m, 3);

        let ti_g = TensorInfo {
            name: "blk.0.ffn_gate_shexp.weight".into(),
            shape: vec![k as u64, m as u64],
            ty: GgmlType::Q8_0,
            offset: 0,
        };
        let ti_u = TensorInfo {
            name: "blk.0.ffn_up_shexp.weight".into(),
            shape: vec![k as u64, m as u64],
            ty: GgmlType::Q8_0,
            offset: 0,
        };
        let ti_d = TensorInfo {
            name: "blk.0.ffn_down_shexp.weight".into(),
            shape: vec![m as u64, o as u64],
            ty: GgmlType::Q8_0,
            offset: 0,
        };

        let mut x = vec![0.0f32; t * k];
        for r in 0..t {
            for c in 0..k {
                x[r * k + c] = 0.04 * ((((r * 13 + c * 7) % 21) as f32) - 10.0);
            }
        }
        // Exact FP32 reference for gate||up and full SwiGLU -> down.
        let mut gu_ref = vec![0.0f32; t * (2 * m)];
        let mut mid_ref = vec![0.0f32; t * m];
        for r in 0..t {
            for j in 0..m {
                let mut sg = 0.0f32;
                let mut su = 0.0f32;
                for c in 0..k {
                    sg += x[r * k + c] * g_f32[j * k + c];
                    su += x[r * k + c] * u_f32[j * k + c];
                }
                gu_ref[r * 2 * m + j] = sg;
                gu_ref[r * 2 * m + m + j] = su;
                mid_ref[r * m + j] = (sg / (1.0 + (-sg).exp())) * su;
            }
        }
        let mut dn_ref = vec![0.0f32; t * o];
        for r in 0..t {
            for j in 0..o {
                let mut acc = 0.0f32;
                for c in 0..m {
                    acc += mid_ref[r * m + c] * d_f32[j * m + c];
                }
                dn_ref[r * o + j] = acc;
            }
        }

        // Build both same-session (session 0 + 0: fused `W8A8_F_SWIGLU -> down` single batch!)
        // and cross-session (session 0 + 1: 4-PD boundary fallback!) W8A8 instances.
        for (cross_sess, two_pass) in [(false, false), (true, false), (false, true)] {
            let ns = if cross_sess { 2 } else { 1 };
            let pd_usage = Arc::new(PdUsage::new(ns));
            let backend: Box<dyn Backend> = Box::new(BoundedBackend {
                inner: Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, ns, oxn::CAPS_ALL)),
                usage: Arc::clone(&pd_usage),
            });
            let mut ctx = NpuCtx::new(
                backend,
                NpuConfig {
                    budget_bytes: 64 << 20,
                    kc_max: 0,
                    ycol: true,
                    pack_threads: 1,
                    cpu_rows_pct: 0,
                    weights: WFmt::W8,
                    max_blob_bytes: 32 << 20,
                    audit: false,
                    act_bytes: 4 << 20,
                    out_bytes: 8 << 20,
                },
            )
            .unwrap();
            let gu_rows = InterleavedSwigluWeightRows {
                gate: GgufWeightRows::new(&ti_g, &g_raw).unwrap(),
                up: GgufWeightRows::new(&ti_u, &u_raw).unwrap(),
            };
            let dn_rows = GgufWeightRows::new(&ti_d, &d_raw).unwrap();
            let gu_lin = ctx
                .add_linear_w8a8_rows_on_session_aligned(
                    "blk.0.ffn_gate_up_shexp.fused",
                    &gu_rows,
                    512,
                    true,
                    two_pass,
                    Some(0),
                    2,
                )
                .unwrap()
                .unwrap();
            let dn_sess = if cross_sess { 1 } else { 0 };
            let dn_lin = ctx
                .add_linear_w8a8_rows_on_session(
                    "blk.0.ffn_down_shexp.weight",
                    &dn_rows,
                    512,
                    true,
                    two_pass,
                    Some(dn_sess),
                )
                .unwrap()
                .unwrap();
            assert!(gu_lin.dense_fmt().is_w8a8());
            assert!(dn_lin.dense_fmt().is_w8a8());
            assert_eq!(gu_lin.session, 0);
            assert_eq!(dn_lin.session, dn_sess);

            let mut linears = HashMap::new();
            linears.insert("blk.0.ffn_gate_up_shexp.fused".to_string(), gu_lin);
            linears.insert("blk.0.ffn_down_shexp.weight".to_string(), dn_lin);
            let act_bufs = Qwen4NpuPrefill::collect_act_bufs(&ctx);
            let stream_capable = ctx.supports_stream();
            pd_usage
                .stream_capable
                .store(stream_capable, Ordering::Release);
            let ctx = Arc::new(Mutex::new(ctx));
            let (async_slot, async_cv, async_done, moe_ready, async_thread) =
                Qwen4NpuPrefill::spawn_async_worker(Arc::clone(&ctx), None);
            let w8a8_cfg = oxn::wfmt::W8a8Config {
                mode: oxn::wfmt::W8a8Mode::Auto,
                k_blk: 512,
                fwht64: true,
                two_pass,
            };
            let mut npu = Qwen4NpuPrefill {
                ctx,
                act_bufs,
                next_act_buf: (0..ns).map(|_| CacheLine(AtomicUsize::new(0))).collect(),
                last_dense_session: AtomicUsize::new(0),
                direct_act_enabled: false,
                direct_act: DirectActSlot::default(),
                direct_act_hits: AtomicU64::new(0),
                hc_out_buf: vec![None; ns],
                hc_out_cache: [HcOutActSlot::default(), HcOutActSlot::default()],
                hc_out_pending: HcOutPending::default(),
                hc_out_act_hits: AtomicU64::new(0),
                pd_usage,
                linears,
                moe: vec![None; ns],
                n_trunk_layers: 40,
                act_bytes: 4 << 20,
                out_bytes: 8 << 20,
                vtcm_bytes: 8 << 20,
                moe_slab_supported: true,
                moe_gather_rows_supported: true,
                moe_w4a8_supported: false,
                moe_w4a8_active: false.into(),
                hc_chain_supported: true,
                hc_pre_gated_supported: true,
                hc_swiglu_supported: true,
                batch_supported: true,
                hc_out_act_supported: false,
                w8a8_supported: true,
                w8a8_swiglu_supported: true,
                w8a8_active: true,
                w8a8_cfg,
                shexp_w8a8_swiglu: true,
                mt_bar: SpinBarrier::default(),
                tile_next: CacheLine(AtomicUsize::new(0)),
                mt_slot: UnsafeCell::new(MtSlot::default()),
                async_slot,
                async_cv,
                async_done,
                moe_ready,
                async_thread: Some(async_thread),
                pack_err: AtomicBool::new(false),
                unpack_err: AtomicBool::new(false),
                failed: AtomicBool::new(false),
                calls: AtomicU64::new(0),
                rows: AtomicU64::new(0),
                moe_calls: AtomicU64::new(0),
                moe_cpu_retries: AtomicU64::new(0),
                moe_wait_failures: AtomicU64::new(0),
                moe_unpack_failures: AtomicU64::new(0),
                moe_experts: AtomicU64::new(0),
                moe_zero_copy_experts: AtomicU64::new(0),
                qsa_attn: QsaAttnState::default(),
                min_tokens: 32,
                fmt: WFmt::W8,
                placed_bytes: 0,
            };

            assert!(npu.w8a8_active());
            assert!(npu.shexp_w8a8_swiglu_active());
            assert_eq!(
                npu.w8a8_identity(),
                if two_pass {
                    "w8a8-2p-swiglu-v2"
                } else {
                    "w8a8-3p-swiglu-v2"
                }
            );

            // 1. Fused `shexp_chain` (`run_swiglu_and_down` on same session, 2-step on cross session).
            let mut y = vec![0.0f32; t * o];
            npu.launch_shexp_chain_mt(
                "blk.0.ffn_gate_up_shexp.fused",
                "blk.0.ffn_down_shexp.weight",
                k,
                m,
                o,
                t,
                &x,
                0,
                1,
            )
            .expect("W8A8 shexp_chain launch must succeed");
            npu.wait_shexp_chain_mt(o, t, y.as_mut_ptr(), 0, 1)
                .expect("W8A8 shexp_chain wait must succeed");
            let c_dn = cos(&y, &dn_ref);
            assert!(
                c_dn > 0.99,
                "W8A8 shexp_chain (cross={cross_sess}, 2p={two_pass}) cos={c_dn:.6} <= 0.99"
            );

            // 2. Standalone `eval` of interleaved `ffn_gate_up_shexp.fused` must transparently
            //    de-interleave `[g_j, u_j]` back into `[gate; up]` for non-DualPipe drain callers.
            let mut gu_got = vec![0.0f32; t * (2 * m)];
            npu.eval(
                "blk.0.ffn_gate_up_shexp.fused",
                k,
                2 * m,
                t,
                &x,
                &mut gu_got,
            )
            .expect("standalone W8A8 gate_up eval must succeed");
            let c_gu = cos(&gu_got, &gu_ref);
            assert!(
                c_gu > 0.99,
                "W8A8 de-interleaved gate_up (cross={cross_sess}, 2p={two_pass}) cos={c_gu:.6} <= 0.99"
            );

            // Both FWHT settings share the tuned sigmoid. Dense-only keys stay unchanged.
            let base = if two_pass { "w8a8-2p" } else { "w8a8-3p" };
            npu.w8a8_cfg.fwht64 = false;
            assert_eq!(npu.w8a8_identity(), format!("{base}-nofwht-swiglu-v2"));
            npu.shexp_w8a8_swiglu = false;
            assert_eq!(npu.w8a8_identity(), format!("{base}-nofwht"));
            npu.w8a8_cfg.fwht64 = true;
            assert_eq!(npu.w8a8_identity(), base);
        }
    }

    #[test]
    fn v0517_qwen4_w8a8_gguf_placement_respects_default_off_and_hc_w8() {
        // Build a minimal valid GGUF v3 file with Qwen4 trunk dense tensors (Q8_0, shapes that
        // satisfy `is_candidate_tensor`) to exercise `from_backend_and_weights_with_slab` end-to-end.
        let dir =
            std::env::temp_dir().join(format!("oxe-v0517-qwen4-w8a8-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let gguf_path = dir.join("mini_qwen4_w8a8.gguf");

        let specs: &[(&str, u64, u64)] = &[
            ("blk.0.attn_qkv.weight", 2048, 4096),
            ("blk.0.attn_gate.weight", 2048, 4096),
            ("blk.0.ssm_out.weight", 4096, 2048),
            ("blk.0.ffn_gate_shexp.weight", 2048, 512),
            ("blk.0.ffn_up_shexp.weight", 2048, 512),
            ("blk.0.ffn_down_shexp.weight", 512, 2048),
            ("blk.0.hc_attn_down.weight", 2048, 256),
            ("blk.0.hc_attn_up.weight", 256, 2048),
            ("blk.1.attn_q.weight", 2048, 4096),
            ("blk.1.attn_output.weight", 4096, 2048),
            ("blk.1.attn_k.weight", 2048, 256),
            ("blk.1.attn_v.weight", 2048, 256),
            ("blk.1.indexer.q_proj.weight", 2048, 256),
            ("blk.1.indexer.k_proj.weight", 2048, 128),
        ];
        // Write GGUF v3 header + tensor infos + aligned zero-filled Q8_0 data.
        let mut hdr = Vec::<u8>::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes()); // version 3
        hdr.extend_from_slice(&(specs.len() as u64).to_le_bytes()); // n_tensors
        hdr.extend_from_slice(&0u64.to_le_bytes()); // n_kv = 0
        let mut rel_off = 0u64;
        let mut tensor_lens = Vec::with_capacity(specs.len());
        for &(name, k, o) in specs {
            hdr.extend_from_slice(&(name.len() as u64).to_le_bytes());
            hdr.extend_from_slice(name.as_bytes());
            hdr.extend_from_slice(&2u32.to_le_bytes()); // ndims = 2
            hdr.extend_from_slice(&k.to_le_bytes());
            hdr.extend_from_slice(&o.to_le_bytes());
            hdr.extend_from_slice(&8u32.to_le_bytes()); // GGML_TYPE_Q8_0 = 8
            hdr.extend_from_slice(&rel_off.to_le_bytes());
            let nbytes = (k / 32) * 34 * o;
            let padded = nbytes.div_ceil(32) * 32;
            tensor_lens.push((nbytes, padded));
            rel_off += padded;
        }
        let data_off = hdr.len().div_ceil(32) * 32;
        hdr.resize(data_off, 0);
        {
            use std::io::Write;
            let mut f = std::fs::File::create(&gguf_path).expect("create temp gguf");
            f.write_all(&hdr).unwrap();
            let total_data: u64 = tensor_lens.iter().map(|&(_, p)| p).sum();
            f.set_len(data_off as u64 + total_data).unwrap();
        }
        let gfile = gguf::Gguf::open(&gguf_path).expect("open temp gguf");
        let tensors: Vec<(usize, TensorInfo)> = gfile
            .header
            .tensors
            .iter()
            .cloned()
            .map(|t| (0usize, t))
            .collect();
        let weights = gguf::qwen4::Weights {
            files: vec![gfile],
            tensors,
            mtp_tensors: Vec::new(),
            resident_bytes: 0,
            multipliers: [0; 3],
            offsets: [0; 16],
            vocab: [0; 16],
            eos: 0,
        };
        let mut candidates: Vec<(usize, &TensorInfo)> = weights
            .tensors
            .iter()
            .filter(|(_, t)| is_candidate_tensor(t))
            .map(|(s, t)| (*s, t))
            .collect();
        candidates.sort_by_key(|(_, t)| candidate_priority(t));

        // 1. `OXN_W8A8=off` (default `:strict`): zero W8A8 linears, identity == "off".
        {
            let _g = TestW8a8ConfigGuard::set(oxn::wfmt::W8a8Config::default());
            let npu = Qwen4NpuPrefill::from_backend_and_weights_with_slab(
                &weights,
                &candidates,
                Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 2, oxn::CAPS_ALL)),
                WFmt::W8,
                256 << 20,
                32,
                1,
                32 << 20,
            )
            .expect("strict placement");
            assert!(!npu.w8a8_active());
            assert!(!npu.shexp_w8a8_swiglu_active());
            assert_eq!(npu.w8a8_identity(), "off");
            for (name, lin) in &npu.linears {
                assert_eq!(
                    lin.dense_fmt(),
                    oxn::wfmt::DenseWFmt::W8,
                    "strict mode must keep {name} on W8"
                );
            }
        }

        // 2. `OXN_W8A8=auto` with `CAPS_ALL` across 2 sessions:
        //    dense linears + shexp (`W8A8_F_SWIGLU`) -> W8A8; HC chain weights stay W8!
        {
            let _g = TestW8a8ConfigGuard::set(oxn::wfmt::W8a8Config::safe_auto());
            let npu = Qwen4NpuPrefill::from_backend_and_weights_with_slab(
                &weights,
                &candidates,
                Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 2, oxn::CAPS_ALL)),
                WFmt::W8,
                256 << 20,
                32,
                1,
                32 << 20,
            )
            .expect("W8A8 placement");
            assert!(npu.w8a8_active());
            assert!(npu.shexp_w8a8_swiglu_active());
            assert_eq!(npu.w8a8_identity(), "w8a8-3p-swiglu-v2");
            for name in [
                "blk.0.attn_qkv_gate.fused",
                "blk.0.ssm_out.weight",
                "blk.0.ffn_gate_up_shexp.fused",
                "blk.0.ffn_down_shexp.weight",
                "blk.1.attn_q.weight",
                "blk.1.attn_output.weight",
                "blk.1.attn_kv_index_qk.fused",
            ] {
                let lin = npu
                    .linears
                    .get(name)
                    .unwrap_or_else(|| panic!("missing placed linear {name}"));
                assert!(
                    lin.dense_fmt().is_w8a8(),
                    "{name} must use W8A8 under OXN_W8A8=auto (got {:?})",
                    lin.dense_fmt()
                );
            }
            for hc_name in ["blk.0.hc_attn_down.weight", "blk.0.hc_attn_up.weight"] {
                let lin = npu.linears.get(hc_name).unwrap();
                assert_eq!(
                    lin.dense_fmt(),
                    oxn::wfmt::DenseWFmt::W8,
                    "{hc_name} must remain W8 for OXN_OP_HC_CHAIN"
                );
            }
            // Same owning session for shexp pair!
            assert_eq!(
                npu.linears["blk.0.ffn_gate_up_shexp.fused"].session,
                npu.linears["blk.0.ffn_down_shexp.weight"].session
            );
        }

        // 3. `OXN_W8A8=auto` on skeleton lacking `CAP_W8A8_SWIGLU`: dense linears still run W8A8,
        //    shexp stays W8 for `OXN_HC_F_SWIGLU`, identity == `"w8a8-3p"`.
        {
            let _g = TestW8a8ConfigGuard::set(oxn::wfmt::W8a8Config::safe_auto());
            let caps = oxn::CAPS_ALL & !oxn::CAP_W8A8_SWIGLU;
            let npu = Qwen4NpuPrefill::from_backend_and_weights_with_slab(
                &weights,
                &candidates,
                Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, caps)),
                WFmt::W8,
                256 << 20,
                32,
                1,
                32 << 20,
            )
            .expect("W8A8 without swiglu cap placement");
            assert!(npu.w8a8_active());
            assert!(!npu.shexp_w8a8_swiglu_active());
            assert_eq!(npu.w8a8_identity(), "w8a8-3p");
            assert!(npu.linears["blk.0.attn_qkv_gate.fused"]
                .dense_fmt()
                .is_w8a8());
            assert!(npu.linears["blk.0.ssm_out.weight"].dense_fmt().is_w8a8());
            assert_eq!(
                npu.linears["blk.0.ffn_gate_up_shexp.fused"].dense_fmt(),
                oxn::wfmt::DenseWFmt::W8
            );
            assert_eq!(
                npu.linears["blk.0.ffn_down_shexp.weight"].dense_fmt(),
                oxn::wfmt::DenseWFmt::W8
            );
        }

        let _ = std::fs::remove_file(&gguf_path);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    #[expect(clippy::assertions_on_constants)]
    fn v0518_device_session_slab_plan_2pd_128m_64m_and_full_staging() {
        let plan = default_device_session_slab_plan(None);
        let pos_1_128 = plan
            .iter()
            .position(|&p| p == (1, 128 << 20))
            .expect("(1, 128M) missing");
        let pos_2_128 = plan
            .iter()
            .position(|&p| p == (2, 128 << 20))
            .expect("(2, 128M) missing");
        let pos_2_64 = plan
            .iter()
            .position(|&p| p == (2, 64 << 20))
            .expect("(2, 64M) missing");
        let pos_1_64 = plan
            .iter()
            .position(|&p| p == (1, 64 << 20))
            .expect("(1, 64M) missing");
        let pos_4_32 = plan
            .iter()
            .position(|&p| p == (4, 32 << 20))
            .expect("(4, 32M) missing");
        assert_eq!(pos_1_128, 0);
        assert_eq!(pos_2_128, 1);
        assert_eq!(pos_2_64, 2);
        assert!(pos_2_64 < pos_1_64 && pos_2_64 < pos_4_32);

        // 2-PD with >=64 MiB slabs gets full 32M/64M staging so T=2048 never chunks into 2x1024.
        assert_eq!(
            qwen4_npu_staging_bytes(1, 128 << 20),
            (QWEN4_NPU_ACT_BYTES, QWEN4_NPU_OUT_BYTES)
        );
        assert_eq!(
            qwen4_npu_staging_bytes(2, 128 << 20),
            (QWEN4_NPU_ACT_BYTES, QWEN4_NPU_OUT_BYTES)
        );
        assert_eq!(
            qwen4_npu_staging_bytes(2, 64 << 20),
            (QWEN4_NPU_ACT_BYTES, QWEN4_NPU_OUT_BYTES)
        );
        // 32 MiB-capped slabs and 3/4-PD Purwa keep compact 16M/32M staging.
        assert_eq!(
            qwen4_npu_staging_bytes(2, 32 << 20),
            (QWEN4_NPU_MULTI_ACT_BYTES, QWEN4_NPU_MULTI_OUT_BYTES)
        );
        assert_eq!(
            qwen4_npu_staging_bytes(4, 32 << 20),
            (QWEN4_NPU_MULTI_ACT_BYTES, QWEN4_NPU_MULTI_OUT_BYTES)
        );
        // HOT_TIER_PD_CAP raised to 3456 MiB, strictly below MAX_PD_BYTES (3584 MiB).
        assert_eq!(HOT_TIER_PD_CAP, 3456 << 20);
        assert!(HOT_TIER_PD_CAP < MAX_PD_BYTES);
    }

    #[test]
    fn v0518_qwen4_w8a8_fits_1pd_128m_and_2pd_64m_within_max_slots() {
        // Exact 40-layer + blk.40 MTP Qwen4-35B-A3B dense weight geometry (same order as
        // `candidate_priority` in `Qwen4NpuPrefill::open_with_mtp`).
        let mut specs: Vec<(i32, usize, usize, u8, bool)> = Vec::new();
        for i in 0..40i32 {
            // (layer, k, o, prio, keep_w8_for_hc)
            specs.push((i, 8192, 256, 2, true)); // hc_attn_down
            specs.push((i, 256, 8192, 2, true)); // hc_attn_up
            specs.push((i, 8192, 256, 2, true)); // hc_ffn_down
            specs.push((i, 256, 8192, 2, true)); // hc_ffn_up
            specs.push((i, 2048, 1024, 1, false)); // ffn_gate_up_shexp.fused
            specs.push((i, 512, 2048, 3, false)); // ffn_down_shexp
            if i % 4 == 3 {
                specs.push((i, 2048, 8192, 0, false)); // attn_q
                specs.push((i, 2048, 1664, 2, false)); // attn_kv_index_qk.fused
                specs.push((i, 4096, 2048, 0, false)); // attn_output
            } else {
                specs.push((i, 2048, 12288, 0, false)); // attn_qkv_gate.fused
                specs.push((i, 4096, 2048, 0, false)); // ssm_out
            }
            if i == 1 {
                specs.push((i, 2048, 8192, 0, false)); // ple_key
            }
        }
        // blk.40 MTP catch-up projections
        specs.push((40, 4096, 2048, 0, false)); // eh_proj
        specs.push((40, 8192, 256, 2, true)); // hc_attn_down
        specs.push((40, 256, 8192, 2, true)); // hc_attn_up
        specs.push((40, 2048, 512, 2, false)); // attn_k
        specs.push((40, 2048, 512, 2, false)); // attn_v
        specs.sort_by_key(|s| s.3);

        let sim = |ns: usize, slab_bytes: usize, w8a8: bool| -> (usize, Vec<usize>) {
            let mut slabs: Vec<Vec<usize>> = vec![Vec::new(); ns];
            let mut total_bytes = 0usize;
            for &(layer, k, o, _, keep_w8) in &specs {
                let s = contiguous_layer_session(layer, 40, ns);
                let fmt = if w8a8 && !keep_w8 && k % 512 == 0 {
                    oxn::wfmt::DenseWFmt::W8A8 {
                        k_blk: 512,
                        fwht64: true,
                        two_pass: false,
                    }
                } else {
                    oxn::wfmt::DenseWFmt::W8
                };
                let bytes = (o / 32) * fmt.strip_bytes(k);
                total_bytes += bytes;
                if let Some(u) = slabs[s]
                    .iter_mut()
                    .find(|u| ((**u + 127) & !127) + bytes <= slab_bytes)
                {
                    *u = ((*u + 127) & !127) + bytes;
                } else {
                    slabs[s].push(bytes);
                }
            }
            // Add the 3 NpuCtx staging slots (a0, a1, out) per session.
            let used_slots: Vec<usize> = slabs.iter().map(|v| v.len() + 3).collect();
            (total_bytes, used_slots)
        };

        let (w8_bytes, w8_1pd) = sim(1, 128 << 20, false);
        let (w8a8_bytes, w8a8_1pd) = sim(1, 128 << 20, true);
        assert!(
            w8a8_bytes < w8_bytes,
            "W8A8 dense weights ({w8a8_bytes} B) must be smaller than W8 ({w8_bytes} B)"
        );
        // 1-PD (1, 128M): W8A8 uses 17 slots (14 weight + 3 staging) and <=24/32 with all aux
        // staging (+7: hc_out + 4 MoE + attn_kv + batch_cmd), strictly <= W8 (19 / 26 slots)!
        assert!(
            w8a8_1pd[0] <= w8_1pd[0] && w8a8_1pd[0] + 7 <= oxn::MAX_SLOTS,
            "W8A8 1-PD (1, 128M) must fit cleanly with full staging: w8a8={w8a8_1pd:?}, w8={w8_1pd:?}"
        );
        assert!(
            oxn::MAX_SLOTS - (w8a8_1pd[0] + 7) >= 8,
            "W8A8 1-PD (1, 128M) should leave >=8 free slots for hot experts, got {}",
            oxn::MAX_SLOTS - (w8a8_1pd[0] + 7)
        );

        // 2-PD (2, 64M): BOTH W8A8 (17/32) and W8 (19/32) leave 13..15 free slots/PD before aux
        // staging (6..8 free slots/PD AFTER hc_out + 4 MoE + attn_kv + batch_cmd)!
        let (_, w8a8_2pd_64) = sim(2, 64 << 20, true);
        let (_, w8_2pd_64) = sim(2, 64 << 20, false);
        for (label, slots) in [("W8A8", &w8a8_2pd_64), ("W8", &w8_2pd_64)] {
            for (s, &used) in slots.iter().enumerate() {
                assert!(
                    used <= 19 && used + 7 <= oxn::MAX_SLOTS,
                    "{label} (2, 64M) PD{s} used {used} dense+act/out slots (expected <=19, +7 <= 32)"
                );
                assert!(
                    oxn::MAX_SLOTS - (used + 7) >= 6,
                    "{label} (2, 64M) PD{s} must leave >=6 free hot-tier slots after full staging"
                );
            }
        }

        // Verify why the old (1, 64M) order was a silent trap for W8A8: 28 weight + 3 staging = 31/32
        // slots leaves ZERO room for MoE staging (+4), whereas (2, 64M) sits ahead of it now!
        let (_, w8a8_1pd_64) = sim(1, 64 << 20, true);
        assert!(
            w8a8_1pd_64[0] + 4 > oxn::MAX_SLOTS,
            "W8A8 (1, 64M) uses {} slots (starving 4-slot MoE staging)",
            w8a8_1pd_64[0]
        );

        // Verify 2-PD hot-tier allocation uses >32 MiB slabs and benefits from HOT_TIER_PD_CAP=3456M.
        let w4a8_slot = 1_597_440usize;
        let layer_slots = vec![w4a8_slot; 40];
        let (npu_2pd, _) = make_sim_multi_sess_npu(&[1137, 1137], &[23, 23], 3456);
        let hot_2pd = npu_2pd.alloc_moe_hot_tier(&layer_slots, 256).unwrap();
        assert_eq!(hot_2pd.len(), 40);
        // 8 free slots * 128 MiB = 1024 MiB/PD -> >=32 W4A8 hot slots/layer (vs <=8 if capped at 32M)!
        assert!(
            hot_2pd[0].slots >= 30 && hot_2pd[20].slots >= 30,
            "2-PD hot tier should use 128/64 MiB slabs for >=30 slots/layer, got [{}, {}]",
            hot_2pd[0].slots,
            hot_2pd[20].slots
        );
    }
}
