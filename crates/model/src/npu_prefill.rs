//! Opt-in Hexagon HMX dense + MoE prefill offload for `minicpm5_moe` / `qwen35moe` / `qwen35`.
//!
//! - Stage 1: W8 dense weights (~842–933 MiB in 7–8 × 128 MiB slabs), compact 64 MiB dense staging
//!   (2×16 MiB act + 32 MiB out), prepare-time dense linear fusion (`attn_q+gate`, `ffn_gate+up`),
//!   dedicated `npu-rpc` worker thread (`Arc<NpuCtx>` lock-free activation packing), cooperative
//!   multi-thread NEON pack/unpack with L1-hot fused residual add, and concurrent CPU+HMX dense split.
//! - Stage 2: Native `OXN_OP_MOE_FFN` (`Q4_K` / `Q5_K` / `Q6_K`), `MoeStaging` (224 MiB, 4 slots),
//!   Best-Fit-Decreasing zero-copy `rpcmem` hot-expert tier within `HOT_TIER_PD_CAP = 3456 MiB` and
//!   `<= 32` FastRPC slots, shared-expert fusion into slot 0, and 2-batch pipelined MoE execution.
//! - Stage 3: Ping-pong double-buffered activation (`act[0]`/`act[1]`) and `MoeStaging` halves
//!   supporting DualPipe two-microbatch (`uA + uB`) CPU↔HMX overlap in `engine/prefill.rs`.
//! - Faults latch permanently to CPU fallback for the lifetime of the context; decode never uses
//!   this module.
use crate::{
    npu_rows::GgufRows,
    plan::{Ffn, Mixer, Plan, Tid},
    weights::{Layout, WeightRef, WeightStore},
};
use kernels_sys::QType;
use oxn::{
    linear::{
        MoeCompletion, MoeDispatch, NpuAct, NpuConfig, NpuCtx, NpuLinear, NpuOut, NpuStats,
        WeightRows,
    },
    wfmt::WFmt,
    Backend,
};
use std::cell::UnsafeCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

#[derive(Clone, Copy)]
enum Placement {
    Even(usize),
    MiniThree([usize; 2]),
}

impl Placement {
    fn session(self, layer: usize, sessions: usize) -> usize {
        match self {
            Self::Even(blocks) => contiguous_session_for_block(layer % blocks, blocks, sessions),
            Self::MiniThree(cuts) => {
                assert_eq!(sessions, 3);
                cuts.partition_point(|&end| end <= layer % 28)
            }
        }
    }
}

/// Maximum per-PD DMA-heap reservation (matches `oxn_host.c` `OXN_HOST_WINDOW_MAX` = 3.5 GiB).
pub const MAX_PD_BYTES: usize = 7usize << 29;

/// Safe per-PD cap when carving out the zero-copy hot-expert `rpcmem` tier (3.375 GiB = 3456 MiB,
/// leaving 128 MiB safety headroom under `MAX_PD_BYTES` = 3.50 GiB).
pub const HOT_TIER_PD_CAP: usize = 3456 << 20;

/// Default single-PD hot-expert `rpcmem` slab size (128 MiB).
pub const MAX_HOT_SLAB_BYTES: usize = 128 << 20;

/// Default compact per-session activation staging buffer size (two buffers `act[0]`, `act[1]`).
/// Strict power-of-2 `16 MiB` avoids Linux `iommu_dma_alloc_iova` rounding waste (`24 -> 32 MiB`)
/// while fitting `K <= 4096` up to `T = 2048` in a single chunk (larger `K` auto-tiles cleanly).
pub const DEFAULT_ACT_BYTES: usize = 16 << 20;

/// Default per-session output staging buffer size (`64 MiB` for large dense models; automatically
/// compacted to strict power-of-2 `32 MiB` for MoE models with `n_embd <= 4096` and multi-session
/// PDs to stay comfortably under Purwa's `~850 MiB/PD` IOVA ceiling).
pub const DEFAULT_OUT_BYTES: usize = 64 << 20;

/// Maximum hot-tier expert promotions per layer per prefill pass (pure in-RAM `memcpy`).
const MAX_HOT_SWAPS_PER_CALL: usize = 4;

/// Minimum speculative verify batch length (`T`) to dispatch pure-dense (`n_expert == 0`)
/// projections onto Hexagon HMX (`T* = 5` crossover on Nanbeige4.3-3B `Q6_K`: `309 ms` CPU vs
/// `98 ms` HMX at `T = 16`, `3.15x` verify speedup).
pub const NPU_DENSE_VERIFY_MIN_T: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecurrentMode {
    Hmx,
    Native,
    F32Prefill,
    F32Both,
}
impl RecurrentMode {
    pub fn name(self) -> &'static str {
        match self {
            Self::Hmx => "hmx",
            Self::Native => "native",
            Self::F32Prefill => "f32-prefill",
            Self::F32Both => "f32-both",
        }
    }
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "hmx" => Ok(Self::Hmx),
            "native" => Ok(Self::Native),
            "f32-prefill" => Ok(Self::F32Prefill),
            "f32-both" => Ok(Self::F32Both),
            _ => Err("npu recurrent mode hmx|native|f32-prefill|f32-both".into()),
        }
    }
}

/// Execution policy for Wave 10 Hexagon v73 HMX FlashAttention-2 (`OXN_OP_ATTN = 19`),
/// controlled via `OXE_NPU_ATTN=auto|hybrid|only|off` (default `auto`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NpuAttnMode {
    /// Empirically fastest lossless mode per architecture/chunk size (auto-selected).
    Auto,
    /// 3-way `HMX || Adreno || CPU` DualPipe: Adreno runs a free prefix while HMX executes FFN,
    /// and Hexagon `OXN_OP_ATTN` sweeps the remaining tail.
    Hybrid,
    /// 100% Hexagon HMX attention via single-ioctl `Attn(OUT_HMX_TILES) -> out_proj` chain.
    Only,
    /// Disable Wave 10 HMX attention (fall back to Wave 4 Adreno `vk_attn` / CPU).
    Off,
}

static NPU_ATTN_OVERRIDE: std::sync::OnceLock<NpuAttnMode> = std::sync::OnceLock::new();

pub fn set_npu_attn_override(mode: NpuAttnMode) {
    let _ = NPU_ATTN_OVERRIDE.set(mode);
}

pub fn npu_attn_override() -> Option<NpuAttnMode> {
    NPU_ATTN_OVERRIDE.get().copied()
}

impl NpuAttnMode {
    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Hybrid => "hybrid",
            Self::Only => "only",
            Self::Off => "off",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "hybrid" => Self::Hybrid,
            "only" | "hmx" | "npu" => Self::Only,
            "off" | "0" | "false" | "no" => Self::Off,
            _ => Self::Auto,
        }
    }

    pub fn from_env() -> Self {
        #[cfg(test)]
        if let Some(m) = TEST_NPU_ATTN_MODE.with(|c| c.get()) {
            return m;
        }
        if let Some(mode) = npu_attn_override() {
            return mode;
        }
        std::env::var("OXE_NPU_ATTN")
            .map(|v| Self::parse(&v))
            .unwrap_or(Self::Auto)
    }
}

/// Zero-copy staging view into existing `act[act_buf_id]` (`Q` + optional `Gate`) and compact
/// per-session `attn_kv` (`K`, `V`) buffers for Wave 10 `OXN_OP_ATTN = 19`.
///
/// When `kv_q8` is `false` (FP16 K/V), `k_ptr`/`v_ptr` hold `[hkv, kv_stride_tok, hd]` FP16 and
/// `kv_stride_elems` is the per-head stride in FP16 elements.
/// When `kv_q8` is `true` (Wave 10B `ATTN_F_KV_Q8`), `k_ptr`/`v_ptr` hold raw ggml `block_q8_0`
/// rows (`oxn::attn_kv_q8_row_bytes(hd)` bytes/row) and `kv_stride_elems` is the per-head stride
/// in **bytes** (multiple of 128).
#[derive(Clone, Copy, Debug)]
pub(crate) struct NpuAttnStaging {
    pub session: usize,
    pub q_slot: u32,
    pub q_ptr: *mut u16,
    pub q_off: u32,
    pub gate_ptr: *mut u16,
    pub gate_off: u32,
    pub kv_slot: u32,
    pub k_ptr: *mut u16,
    pub k_off: u32,
    pub v_ptr: *mut u16,
    pub v_off: u32,
    pub kv_stride_tok: usize,
    pub kv_stride_elems: u32,
    pub kv_q8: bool,
    pub nq: usize,
    pub hq: usize,
    pub hkv: usize,
    pub hd: usize,
}
unsafe impl Send for NpuAttnStaging {}
unsafe impl Sync for NpuAttnStaging {}

/// The DSP packs nkv into the upper half of the command word.
pub(crate) const ATTN_MAX_KV: usize = u16::MAX as usize;

#[derive(Debug, PartialEq)]
struct AttnKvLayout {
    stride: usize,
    v_off: usize,
    bytes: usize,
}

impl AttnKvLayout {
    // FP16 strides are elements, Q8_0 strides are 128-byte aligned byte counts.
    // Use the same checked layout for admission and both staging views.
    fn new(tokens: usize, heads: usize, hd: usize, q8: bool) -> Option<Self> {
        if !(1..=ATTN_MAX_KV).contains(&tokens)
            || !(1..=255).contains(&heads)
            || !oxn::attn_head_dim_supported(u32::try_from(hd).ok()?)
        {
            return None;
        }
        let (stride, elem) = if q8 {
            (
                oxn::attn_kv_q8_head_stride_bytes(tokens as u32, hd as u32) as usize,
                1,
            )
        } else {
            (tokens.checked_mul(hd)?, 2)
        };
        let k = heads.checked_mul(stride)?.checked_mul(elem)?;
        let v_off = k.checked_add(127)? & !127;
        Some(Self {
            stride,
            v_off,
            bytes: v_off.checked_add(k)?,
        })
    }
}

/// Bound optional growth before allocating expert slabs. On small IOVA windows
/// leave room for both MoE mappings. The backend still enforces the live DMA
/// budget and can halve this request if the actual window is fragmented.
fn moe_attn_budget(want: usize, reserved: usize, slots: usize, purwa: bool) -> Option<usize> {
    const MIB: usize = 1 << 20;
    if slots > oxn::MAX_SLOTS - 1 - 3 {
        return None;
    }
    let ceiling = if purwa { 850 * MIB } else { MAX_PD_BYTES };
    let available = ceiling.saturating_sub(reserved).saturating_sub(96 * MIB);
    let bytes = want.min(64 * MIB).min(available) & !4095;
    (bytes >= 4 * MIB).then_some(bytes)
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// CPU KV capacity that must remain available through decode.
    pub kv_reserve: usize,
    /// Set by the engine from its actual cache, never inferred from the request mode.
    pub attn_kv_q8: bool,
    pub min_rows: usize,
    pub max_rows: usize,
    pub weight_budget: usize,
    pub pack_threads: usize,
    /// Diagnostic only: sampled original-f32 rows, never changes outputs.
    pub audit_original: bool,
    pub recurrent: RecurrentMode,
    pub recurrent_mask: u64,
    pub overlap_shared: bool,
    /// Dense weight format on Hexagon (`WFmt::W8` default, or `WFmt::Fp16`).
    pub weights: WFmt,
    /// Per-session activation staging bytes (0 = `DEFAULT_ACT_BYTES` = 16 MiB).
    pub act_bytes: usize,
    /// Per-session output staging bytes (0 = `DEFAULT_OUT_BYTES` = 64 MiB, or 32 MiB for MoE/multi-session).
    pub out_bytes: usize,
    /// Opt-in Hexagon HMX dense speculative verify (`T >= NPU_DENSE_VERIFY_MIN_T`, default `false`
    /// unless `OXE_NPU_VERIFY=1` so default Plain <-> Speculative stays 100% bit-exact SHA-256).
    pub dense_verify: bool,
}
/// Default W8 weight budget for looped `Arch::Nanbeige` (3,400 MiB) so all 22 unique blocks fit.
pub const NANBEIGE_DEFAULT_WEIGHT_BUDGET: usize = 3400 << 20;

/// Maximum configurable weight budget (`3,400 MiB`, leaving headroom under `MAX_PD_BYTES = 3,584 MiB`).
pub const MAX_WEIGHT_BUDGET: usize = 3400 << 20;

/// Default maximum rows per NPU prefill pass (supports `ubatch = 4096` -> `uA = 2048, uB = 2048`).
pub const MAX_PREFILL_ROWS: usize = 4096;

impl Default for Config {
    fn default() -> Self {
        Self {
            kv_reserve: 0,
            attn_kv_q8: false,
            min_rows: 32,
            max_rows: MAX_PREFILL_ROWS,
            weight_budget: 3 << 30,
            pack_threads: 4,
            audit_original: false,
            recurrent: RecurrentMode::Native,
            recurrent_mask: u64::MAX,
            overlap_shared: false,
            weights: WFmt::W8,
            act_bytes: DEFAULT_ACT_BYTES,
            out_bytes: DEFAULT_OUT_BYTES,
            dense_verify: std::env::var("OXE_NPU_VERIFY")
                .map(|v| {
                    matches!(
                        v.trim().to_ascii_lowercase().as_str(),
                        "1" | "true" | "on" | "yes"
                    )
                })
                .unwrap_or(false),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Stats {
    /// Private W8A8 gate/up and down batches submitted across all sessions.
    pub vtcm_ffn_submissions: usize,
    pub prepared: usize,
    pub skipped: usize,
    pub calls: u64,
    pub rows: u64,
    pub host_scratch_bytes: usize,
    /// Total reserved across all PDs, including staging and expert slabs.
    pub reserved_dma_bytes: usize,
    /// Actual backend session count after device admission and fallback.
    pub pd_sessions: usize,
    pub occupied_weight_bytes: usize,
    pub first_error: Option<String>,
    pub accelerator: Option<NpuStats>,
    pub original_audit: Vec<Audit>,
    pub recurrent_mode: String,
    pub recurrent_mask: u64,
    pub cpu_f32_matrices: usize,
    /// Logical GEMM operations (2 per MAC), successful accelerator calls only.
    pub gemm_flops: u64,
    /// Non-overlapping host wall phases, under the projection mutex. Includes failed attempts.
    pub input_s: f64,
    pub device_run_s: f64,
    pub output_s: f64,
    pub commit_s: f64,
    pub projection_s: f64,
    /// Waiting for the single backend's projection mutex; thread-seconds, may overlap.
    pub lock_wait_s: f64,
    pub overlap_shared: bool,
    pub shared_chain_units: u64,
    pub shared_chain_s: f64,
    pub expert_units_started_during_shared: u64,
    /// Dense weight format (`"w8"` or `"fp16"`).
    pub weights_fmt: String,
    /// Number of FastRPC buffer slots used in session 0 (out of `oxn::MAX_SLOTS = 32`).
    pub pd_used_slots: usize,
    /// Routed MoE (`OXN_OP_MOE_FFN`) stats.
    pub moe_enabled: bool,
    pub moe_slab_supported: bool,
    pub moe_q6k_supported: bool,
    /// Minimum resident slot count across routed layers, including the shared expert.
    pub moe_hot_slots_per_layer: usize,
    pub moe_hot_slabs: usize,
    pub host_bank_bytes: usize,
    pub moe_hot_bytes: usize,
    pub moe_calls: u64,
    pub moe_experts: u64,
    /// HMX waves retried on the CPU after dispatch, completion or unpack failed.
    pub moe_cpu_retries: u64,
    pub moe_zero_copy_experts: u64,
    /// Number of dense linears placed in native 4/5/6-bit quantized format (`Q4_K`/`Q5_K`/`Q6_K`).
    pub native_quant_linears: usize,
    /// Number of multi-op `OXN_OP_BATCH` calls executed.
    pub batch_calls: u64,
    /// Number of speculative-verify dense HMX calls executed (`T >= NPU_DENSE_VERIFY_MIN_T`).
    pub verify_calls: u64,
    /// Number of Wave 10 Hexagon HMX FlashAttention-2 (`OXN_OP_ATTN = 19`) calls executed.
    pub attn_calls: u64,
    /// Number of Wave 10B `ATTN_F_KV_Q8` zero-dequant calls executed (subset of `attn_calls`).
    pub attn_kv_q8_calls: u64,
    /// Effective Wave 10 HMX attention execution profile for persisted-state identity (`"off"` or
    /// `"<mode>[-v2q8]-g<gpu>-ug<ua_gpu>-c<cpu>"`).
    pub attn_identity: String,
    /// Number of MoE layers effectively quantized to Wave 12 coarse-scale `W4A8` on NPU
    /// (encoded into persisted-state identity so `OXN_W4A8_MOE=1` never collides with `:strict`).
    pub moe_w4a8_layers: usize,
}

#[derive(Clone, Debug, Default)]
pub struct Audit {
    pub tensor: String,
    pub k: usize,
    pub o: usize,
    pub samples: u64,
    pub squared_error: f64,
    pub squared_reference: f64,
    pub max_error: f64,
    pub max_input: f32,
    pub max_output: f32,
    pub max_reference: f64,
}
struct AuditRows {
    rows: Vec<(usize, Vec<f32>)>,
    stat: Audit,
}
impl AuditRows {
    fn prepare(name: &str, source: &dyn WeightRows) -> Result<Self, String> {
        let (o, k) = source.shape();
        let count = o.min(16);
        let mut rows = Vec::new();
        for i in 0..count {
            let id = if count == 1 {
                0
            } else {
                i * (o - 1) / (count - 1)
            };
            let mut row = vec![0.; k];
            source.read_row(id, &mut row)?;
            rows.push((id, row));
        }
        Ok(Self {
            rows,
            stat: Audit {
                tensor: name.into(),
                k,
                o,
                ..Default::default()
            },
        })
    }
    unsafe fn observe(&mut self, n: usize, x: *const f32, y: &[f32]) {
        for t in [0, n / 2, n - 1].into_iter().collect::<BTreeSet<_>>() {
            let input = std::slice::from_raw_parts(x.add(t * self.stat.k), self.stat.k);
            self.stat.max_input = self
                .stat
                .max_input
                .max(input.iter().map(|v| v.abs()).fold(0., f32::max));
            for (c, w) in &self.rows {
                let reference: f64 = input
                    .iter()
                    .zip(w)
                    .map(|(&a, &b)| a as f64 * b as f64)
                    .sum();
                let output = y[t * self.stat.o + *c];
                let diff = output as f64 - reference;
                self.stat.samples += 1;
                self.stat.squared_error += diff * diff;
                self.stat.squared_reference += reference * reference;
                self.stat.max_error = self.stat.max_error.max(diff.abs());
                self.stat.max_output = self.stat.max_output.max(output.abs());
                self.stat.max_reference = self.stat.max_reference.max(reference.abs());
            }
        }
    }
}

struct ConcatWeightRows<'a> {
    a: GgufRows<'a>,
    b: GgufRows<'a>,
}

impl WeightRows for ConcatWeightRows<'_> {
    fn shape(&self) -> (usize, usize) {
        let (oa, k) = self.a.shape();
        let (ob, _) = self.b.shape();
        (oa + ob, k)
    }
    fn read_row(&self, row: usize, dst: &mut [f32]) -> Result<(), String> {
        let (oa, _) = self.a.shape();
        if row < oa {
            self.a.read_row(row, dst)
        } else {
            self.b.read_row(row - oa, dst)
        }
    }
}

/// Interleaved 32-row tile-pair weight source `[g_j, u_j]` required by `OXN_GF_SWIGLU` (W9-3).
struct InterleavedSwigluRows<'a> {
    gate: GgufRows<'a>,
    up: GgufRows<'a>,
}

impl WeightRows for InterleavedSwigluRows<'_> {
    fn shape(&self) -> (usize, usize) {
        let (og, k) = self.gate.shape();
        let (ou, _) = self.up.shape();
        (og + ou, k)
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

/// Fused two-output dense linear (`attn_q + attn_gate`, or `ffn_gate + ffn_up`).
#[derive(Clone, Debug)]
pub(crate) struct FusedLinear {
    pub lin: NpuLinear,
    pub o_a: usize,
    pub o_b: usize,
    /// True when output tiles are interleaved `[g_j, u_j]` for `OXN_GF_SWIGLU` (`run_swiglu_and_down`).
    pub swiglu_interleaved: bool,
    /// Companion `ffn_down` CPU weight pointer when `swiglu_interleaved` is true.
    pub down_ptr: Option<usize>,
}

/// Observed multi-session `OXN_RES_HOLD` handoff telemetry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HmxLeaseStats {
    pub active_hold_session: Option<usize>,
    pub acquires: u64,
    pub releases: u64,
    pub active_lease_depth: usize,
}

/// RAII Session-Window HMX Lease guard for multi-PD (`ns > 1`) NPU prefill.
///
/// While active across a prefill pass (e.g. `L0..13 -> PD0`, `L14..27 -> PD1`), each PD holds
/// `OXN_RES_HOLD` across all consecutive layers in its window and releases ONLY when switching to
/// the next PD. Dropping the outermost guard drains any in-flight async RPCs and releases the held
/// PD back to `OXN_RES_PEROP` so VTCM+HMX is never left pinned across decode/idle or errors.
#[must_use = "dropping PrefillHmxLeaseGuard immediately releases the HMX session lease"]
pub(crate) struct PrefillHmxLeaseGuard<'a> {
    npu: &'a Prefill,
}

impl Drop for PrefillHmxLeaseGuard<'_> {
    fn drop(&mut self) {
        if self.npu.pd_usage.lease_depth.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.npu.end_prefill_lease();
        }
    }
}

// Keep the single-PD policy for measured mid-sized passes. Multi-PD passes
// can also use the ring for the full 4K chunk.
fn auto_prefill_stream(arch: &str, tokens: usize, sessions: usize, w4a8: bool) -> bool {
    let max_rows = if sessions > 1 { MAX_PREFILL_ROWS } else { 3072 };
    let min_rows = if w4a8 { 256 } else { 2048 };
    arch == "minicpm5_moe" && (min_rows..=max_rows).contains(&tokens)
}

struct PdUsage {
    #[cfg(test)]
    invocations: AtomicUsize,
    #[cfg(test)]
    full_submissions: AtomicUsize,
    vtcm_ffn_submissions: AtomicUsize,
    reserved: Vec<AtomicUsize>,
    slots: Vec<AtomicUsize>,
    /// Per-session `NpuCtx` output staging buffer (`slot == 2` allocated by `NpuCtx::new`),
    /// captured transparently during `BoundedBackend::alloc` so `OXN_OP_BATCH` writes directly
    /// into `NpuCtx`'s existing output buffer with zero extra FastRPC slots or DMA bytes.
    out_bufs: Mutex<Vec<Option<oxn::Buf>>>,
    held_session: AtomicI32,
    resmode_acquires: AtomicU64,
    resmode_releases: AtomicU64,
    lease_depth: AtomicUsize,
    stream_active: AtomicBool,
    stream_capable: AtomicBool,
    #[cfg(feature = "npu-device")]
    dma_host_reserve: AtomicUsize,
}

impl PdUsage {
    fn new(n_sessions: usize) -> Self {
        Self {
            #[cfg(test)]
            invocations: AtomicUsize::new(0),
            #[cfg(test)]
            full_submissions: AtomicUsize::new(0),
            vtcm_ffn_submissions: AtomicUsize::new(0),
            reserved: (0..n_sessions).map(|_| AtomicUsize::new(0)).collect(),
            slots: (0..n_sessions).map(|_| AtomicUsize::new(0)).collect(),
            out_bufs: Mutex::new(vec![None; n_sessions]),
            held_session: AtomicI32::new(-1),
            resmode_acquires: AtomicU64::new(0),
            resmode_releases: AtomicU64::new(0),
            lease_depth: AtomicUsize::new(0),
            stream_active: AtomicBool::new(false),
            stream_capable: AtomicBool::new(false),
            #[cfg(feature = "npu-device")]
            dma_host_reserve: AtomicUsize::new(multipd::HOST_RESERVE),
        }
    }

    fn reserved_bytes(&self, session: usize) -> usize {
        self.reserved
            .get(session)
            .map(|a| a.load(Ordering::Acquire))
            .unwrap_or(0)
    }

    fn mirror_remaining(&self, initial_dma: usize, initial_spare: usize, live: usize) -> usize {
        let mapped = self.total_reserved_bytes().saturating_sub(initial_dma);
        initial_spare.saturating_sub(mapped).min(live)
    }

    fn total_reserved_bytes(&self) -> usize {
        self.reserved.iter().fold(0usize, |total, bytes| {
            total.saturating_add(bytes.load(Ordering::Acquire))
        })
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

    #[cfg(test)]
    fn active_hold_session(&self) -> Option<usize> {
        let s = self.held_session.load(Ordering::Acquire);
        if s >= 0 {
            Some(s as usize)
        } else {
            None
        }
    }
}

/// Bound reserved capacity and FastRPC slot count before forwarding an allocation to the device.
struct BoundedBackend {
    inner: Box<dyn Backend>,
    usage: Arc<PdUsage>,
    #[cfg(feature = "npu-device")]
    guarded_dma: bool,
}

impl BoundedBackend {
    fn alloc_inner(&mut self, s: usize, bytes: usize, commands: bool) -> Result<oxn::Buf, String> {
        let used = self
            .usage
            .reserved
            .get(s)
            .ok_or("npu prefill: bad allocation session")?
            .load(Ordering::Acquire);
        let used_slots = self.usage.slots[s].load(Ordering::Acquire);
        if used_slots >= oxn::MAX_SLOTS {
            return Err(format!(
                "npu prefill: exceeded {}-slot per-PD FastRPC table",
                oxn::MAX_SLOTS
            ));
        }
        let next = used
            .checked_add(bytes)
            .ok_or("npu prefill: reserved capacity overflow")?;
        if next > MAX_PD_BYTES {
            return Err("npu prefill: local reserved-capacity limit3.5GiB/PD".into());
        }
        #[cfg(feature = "npu-device")]
        if self.guarded_dma
            && bytes
                > multipd::live_dma_budget_with_reserve(
                    self.usage.dma_host_reserve.load(Ordering::Acquire),
                )
                .unwrap_or_default()
        {
            return Err("npu prefill: rpcmem_alloc exceeds available host or CMA budget".into());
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
    fn supports_moe_ffn_w4a8(&mut self) -> bool {
        self.inner.supports_moe_ffn_w4a8()
    }
    fn hc_chain(&mut self, s: usize, a: &oxn::HcChainArgs) -> Result<oxn::GemmStats, String> {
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
        #[cfg(test)]
        if a.flags == oxn::BATCH_F_FULL_PASS {
            self.usage.full_submissions.fetch_add(1, Ordering::Relaxed);
        }
        if matches!(a.flags, oxn::BATCH_F_VTCM_FFN | oxn::BATCH_F_MULTI_FFN) {
            self.usage
                .vtcm_ffn_submissions
                .fetch_add(1, Ordering::Relaxed);
        }
        self.inner.batch(s, a)
    }
    fn supports_multi_ffn(&mut self) -> bool {
        self.inner.supports_multi_ffn()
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
    fn supports_gemm_swiglu(&mut self) -> bool {
        self.inner.supports_gemm_swiglu()
    }
    fn supports_moe_ffn_gather_rows(&mut self) -> bool {
        self.inner.supports_moe_ffn_gather_rows()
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
    fn supports_stream(&mut self) -> bool {
        self.inner.supports_stream()
    }
    fn session_failed(&self) -> bool {
        self.inner.session_failed()
    }
    fn set_resmode(&mut self, s: usize, hold: bool) -> Result<(), String> {
        self.inner.set_resmode(s, hold)?;
        if hold {
            self.usage.held_session.store(s as i32, Ordering::Release);
            self.usage.resmode_acquires.fetch_add(1, Ordering::Relaxed);
        } else {
            let _ = self.usage.held_session.compare_exchange(
                s as i32,
                -1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            );
            self.usage.resmode_releases.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }
    fn free_last(&mut self, buf: oxn::Buf) -> Result<(), String> {
        self.inner.free_last(buf)?;
        let s = buf.session as usize;
        if let Some(res) = self.usage.reserved.get(s) {
            let cur = res.load(Ordering::Acquire);
            res.store(cur.saturating_sub(buf.len), Ordering::Release);
        }
        if let Some(sl) = self.usage.slots.get(s) {
            let cur = sl.load(Ordering::Acquire);
            sl.store(cur.saturating_sub(1), Ordering::Release);
        }
        Ok(())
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
        #[cfg(feature = "npu-device")]
        guarded_dma: false,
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

/// Threshold above which pure-dense multi-session device setup skips low session counts (`1.9 GiB`).
pub const DENSE_MULTI_SESSION_THRESHOLD_BYTES: usize = (19usize << 30) / 10;

/// Target dense weight bytes per CDSP session when probing initial session count (`700 MiB`).
pub const DENSE_PER_SESSION_TARGET_BYTES: usize = 700usize << 20;

/// Estimate deduplicated dense weight bytes on Hexagon for `plan` and `g` under `weights`.
/// Deduplicates shared physical block tensors (e.g. 2-loop `Arch::Nanbeige` counts 22 unique blocks).
#[expect(clippy::manual_is_multiple_of)]
pub fn estimate_dense_weight_bytes(plan: &Plan, g: &gguf::Gguf, weights: WFmt) -> usize {
    let mut tids: BTreeSet<Tid> = BTreeSet::new();
    for l in &plan.layers {
        match l.mixer {
            Mixer::Recurrent { qkv, z, out, .. } => {
                tids.extend([qkv, z, out]);
            }
            Mixer::Attention {
                q, k, v, gate, out, ..
            } => {
                tids.insert(q);
                tids.insert(out);
                if let Some(g_id) = gate {
                    tids.insert(g_id);
                } else if !plan.desc.has_moe_ffn() {
                    tids.insert(k);
                    tids.insert(v);
                }
            }
        }
        if let Ffn::Dense(f) = &l.ffn {
            tids.extend([f.gate, f.up, f.down]);
        }
    }
    let mut total = 0usize;
    for id in tids {
        let Some(t) = g.header.tensors.get(id) else {
            continue;
        };
        if t.shape.len() != 2 {
            continue;
        }
        let k = t.shape[0] as usize;
        let o = t.shape[1] as usize;
        if o == 0 || k == 0 || o % 32 != 0 || k % 32 != 0 {
            continue;
        }
        let bytes = match weights {
            WFmt::Fp16 => (o / 32).saturating_mul(oxn::wfmt::DenseWFmt::Fp16.strip_bytes(k)),
            WFmt::W8 => {
                let native_fmt = match crate::desc::qtype(t.ty) {
                    Some(QType::Q4K) => Some(oxn::wfmt::DenseWFmt::Q4K),
                    Some(QType::Q5K) => Some(oxn::wfmt::DenseWFmt::Q5K),
                    Some(QType::Q6K) => Some(oxn::wfmt::DenseWFmt::Q6K),
                    _ => None,
                };
                if let Some(nf) = native_fmt.filter(|_| k % 256 == 0) {
                    (o / 32).saturating_mul(nf.strip_bytes(k))
                } else {
                    (o / 32).saturating_mul(oxn::wfmt::DenseWFmt::W8.strip_bytes(k))
                }
            }
        };
        total = total.saturating_add(bytes);
    }
    total
}

/// Estimate total Wave 12 `MOE_KIND_W4A8` routed + shared expert bytes across all MoE layers.
/// Returns `0` for pure-dense models or shapes incompatible with `MOE_KIND_W4A8`.
#[expect(clippy::manual_is_multiple_of)]
pub fn estimate_moe_w4a8_weight_bytes(plan: &Plan) -> usize {
    let d = &plan.desc;
    if !d.has_moe_ffn()
        || d.n_expert == 0
        || d.n_embd == 0
        || d.n_embd % 64 != 0
        || d.n_embd > 4096
        || d.ff_exp == 0
        || d.ff_exp % 64 != 0
        || d.ff_exp > 4096
    {
        return 0;
    }
    let gate_b = oxn::moe_matrix_bytes(oxn::MOE_KIND_W4A8, d.ff_exp as u32, d.n_embd as u32);
    let down_b = oxn::moe_matrix_bytes(oxn::MOE_KIND_W4A8, d.n_embd as u32, d.ff_exp as u32);
    let slot_b = (2usize.saturating_mul(gate_b).saturating_add(down_b)).div_ceil(4096) * 4096;
    let n_moe_layers = plan
        .layers
        .iter()
        .filter(|l| matches!(l.ffn, Ffn::Moe(_)))
        .count();
    n_moe_layers
        .saturating_mul(d.n_expert.saturating_add(1))
        .saturating_mul(slot_b)
}

/// Short-context sizing for the initial session probe. The allocator charges
/// the realized attention buffer to each PD before admitting hot slabs.
/// Estimated non-hot staging and slab alignment for MoE models (`320 MiB`:
/// `2×32 MiB` act + `32 MiB` out + `16 MiB` attn_kv + `64 MiB` MoeStaging xyd + `16 MiB` w +
/// `128 MiB` slab-alignment headroom).
const MOE_PER_PD_STAGING_OVERHEAD_BYTES: usize = 320usize << 20;

/// Default MiniCPM5-scale W4A8 MoE hot-tier byte footprint (`27 × 161 × 1,597,440 B ≈ 6.47 GiB`)
/// used by [`initial_device_session_count`] when the caller does not pass an explicit W4A8 total.
const DEFAULT_MOE_W4A8_EST_BYTES: usize = 27 * 161 * 1_597_440;

/// Compute the minimum CDSP session count `ns in 1..=max_ns` for device probe:
/// - Pure-dense models above `1.9 GiB`: `ceil(est_dense_bytes / 700 MiB)` (e.g. `4` for
///   Nanbeige4.3-3B `Q6_K` `2.46 GiB`).
/// - MoE models with `OXN_W4A8_MOE=auto|1` (NEVER Strict `W4a8MoeMode::Off`, which stays at `1`):
///   estimates the initial probe from packed weights, staging, and host headroom.
///   The device loader redoes admission against live DMA and cgroup budgets.
pub fn initial_device_session_count_with_w4a8(
    has_moe: bool,
    est_dense_bytes: usize,
    total_w4a8_bytes: usize,
    w4a8_mode: oxn::wfmt::W4a8MoeMode,
    mem_avail_bytes: Option<usize>,
    max_ns: usize,
) -> usize {
    let cap_ns = max_ns.max(1);
    if !has_moe && est_dense_bytes > DENSE_MULTI_SESSION_THRESHOLD_BYTES {
        return est_dense_bytes
            .div_ceil(DENSE_PER_SESSION_TARGET_BYTES)
            .clamp(1, cap_ns);
    }
    if !has_moe
        || w4a8_mode == oxn::wfmt::W4a8MoeMode::Off
        || est_dense_bytes > (1536usize << 20)
        || total_w4a8_bytes == 0
    {
        return 1;
    }
    let target_bytes = total_w4a8_bytes.saturating_mul(95).div_ceil(100);
    let mut want_ns = 3usize;
    for cand in 1..=3usize {
        let per_pd_overhead = est_dense_bytes
            .div_ceil(cand)
            .saturating_add(MOE_PER_PD_STAGING_OVERHEAD_BYTES);
        let per_pd_hot = HOT_TIER_PD_CAP.saturating_sub(per_pd_overhead);
        if per_pd_hot.saturating_mul(cand) >= target_bytes {
            want_ns = cand;
            break;
        }
    }
    let budget = mem_avail_bytes.unwrap_or_default().saturating_sub(4 << 30);
    let cap_ns = if w4a8_mode == oxn::wfmt::W4a8MoeMode::On
        && multipd::calibrated_x_plus()
        && mem_avail_bytes.is_none_or(|bytes| bytes < (9usize << 30))
    {
        cap_ns.min(2)
    } else {
        cap_ns
    };
    (2..=want_ns.min(cap_ns))
        .rev()
        .find(|&sessions| {
            let per_pd = est_dense_bytes
                .div_ceil(sessions)
                .saturating_add(MOE_PER_PD_STAGING_OVERHEAD_BYTES);
            let packed = total_w4a8_bytes.min(
                HOT_TIER_PD_CAP
                    .saturating_sub(per_pd)
                    .saturating_mul(sessions),
            );
            budget >= packed.saturating_add(per_pd.saturating_mul(sessions))
        })
        .unwrap_or(1)
}

/// Ordered `(n_sessions, max_blob_bytes)` CDSP fallback ladder for `model` multi-PD opens.
///
/// Includes `(3, 128 MiB)` / `(3, 64 MiB)` and `(2, 128 MiB)` / `(2, 64 MiB)` so W4A8 MoE
/// auto-selects the minimum `ns in 1..=3` needed for `>= 95%` (`161/161`) zero-copy `rpcmem`
/// residency and falls back smoothly `3 -> 2 -> 1` if a multi-PD open fails, without ever
/// changing Strict (`OXN_W4A8_MOE=off`, which stays on `1` PD).
pub fn default_device_session_slab_plan(
    has_moe: bool,
    est_dense_bytes: usize,
    est_w4a8_moe_bytes: usize,
    w4a8_mode: oxn::wfmt::W4a8MoeMode,
    mem_avail_bytes: Option<usize>,
) -> Vec<(usize, usize)> {
    let want_w4a8_ns = initial_device_session_count_with_w4a8(
        has_moe,
        est_dense_bytes,
        est_w4a8_moe_bytes,
        w4a8_mode,
        mem_avail_bytes,
        3,
    );
    if has_moe && w4a8_mode != oxn::wfmt::W4a8MoeMode::Off && want_w4a8_ns >= 3 {
        vec![
            (3, 128 << 20),
            (3, 64 << 20),
            (2, 128 << 20),
            (2, 64 << 20),
            (1, 128 << 20),
            (1, 64 << 20),
            (4, 64 << 20),
        ]
    } else if has_moe && w4a8_mode != oxn::wfmt::W4a8MoeMode::Off && want_w4a8_ns == 2 {
        vec![
            (2, 128 << 20),
            (2, 64 << 20),
            (1, 128 << 20),
            (1, 64 << 20),
            (3, 64 << 20),
            (4, 64 << 20),
        ]
    } else if !has_moe && est_dense_bytes > DENSE_MULTI_SESSION_THRESHOLD_BYTES {
        vec![
            (2, 128 << 20),
            (2, 64 << 20),
            (3, 64 << 20),
            (4, 64 << 20),
            (5, 64 << 20),
        ]
    } else {
        vec![
            (1, 128 << 20),
            (1, 64 << 20),
            (2, 128 << 20),
            (2, 64 << 20),
            (3, 64 << 20),
            (4, 64 << 20),
            (5, 64 << 20),
        ]
    }
}

/// Ordered deduplicated CDSP session-count probe list derived from
/// [`default_device_session_slab_plan`] using live `MemAvailable` and `OXN_W4A8_MOE`, preserving
/// descending fallbacks (`3 -> 2 -> 1`) whenever multi-session opens fail.
pub fn default_device_session_probe(has_moe: bool, est_dense_bytes: usize) -> Vec<usize> {
    device_session_probe(has_moe, est_dense_bytes, DEFAULT_MOE_W4A8_EST_BYTES)
}

pub fn device_session_probe(
    has_moe: bool,
    est_dense_bytes: usize,
    est_w4a8_bytes: usize,
) -> Vec<usize> {
    let slab_plan = default_device_session_slab_plan(
        has_moe,
        est_dense_bytes,
        est_w4a8_bytes,
        w4a8_moe_prepare_mode(),
        read_mem_available_bytes(),
    );
    let mut probe = Vec::with_capacity(6);
    for &(ns, _) in &slab_plan {
        if !probe.contains(&ns) {
            probe.push(ns);
        }
    }
    for ns in [1usize, 2, 3, 4, 5] {
        if !probe.contains(&ns) {
            probe.push(ns);
        }
    }
    probe
}

/// Starting CDSP session count for device probe (`ns >= 1`).
/// - Pure-dense models above `1.9 GiB`: starts at `ceil(est_bytes / 700 MiB)` (e.g. `4` for
///   Nanbeige4.3-3B `Q6_K` `2.46 GiB` -> `[6, 5, 6, 5]` blocks/PD <= 800 MiB/PD, zero spills).
/// - W4A8 MoE models estimate a starting layout from packed bytes and staging.
///   Native expert weights start the probe at one session.
#[inline]
pub fn initial_device_session_count(has_moe: bool, est_dense_bytes: usize, max_ns: usize) -> usize {
    initial_device_session_count_with_w4a8(
        has_moe,
        est_dense_bytes,
        DEFAULT_MOE_W4A8_EST_BYTES,
        w4a8_moe_prepare_mode(),
        read_mem_available_bytes(),
        max_ns,
    )
}

/// FastRPC staging buffers for `OXN_OP_MOE_FFN`.
///
/// Coalesces `x`, `y`, and `d` (`64 KiB` tail) into a single power-of-2 FastRPC buffer (`xyd`)
/// alongside `w`, using only 2 FastRPC slots while keeping `x` at offset `0` (exact half-buffer
/// size for DualPipe `gather_rows`) and `y`/`d` at disjoint 4 KiB-aligned offsets.
#[derive(Clone, Copy, Debug)]
pub struct MoeStaging {
    pub x: oxn::Buf,
    pub w: oxn::Buf,
    pub y: oxn::Buf,
    pub d: oxn::Buf,
    pub x_off: usize,
    pub y_off: usize,
    pub d_off: usize,
}

/// Slice view of `MoeStaging` (either full staging for single-batch, or half 0 / half 1 for
/// ping-pong DualPipe overlap so `uB` packs while HMX runs `uA`, and `uA` unpacks while HMX runs `uB`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct MoeStagingView {
    pub x_slot: u32,
    pub x_base: usize,
    pub x_len: usize,
    pub x_ptr: *mut u8,
    pub w_slot: u32,
    pub w_base: usize,
    pub w_len: usize,
    pub w_ptr: *mut u8,
    pub y_slot: u32,
    pub y_base: usize,
    pub y_len: usize,
    pub y_ptr: *mut u8,
    pub d_slot: u32,
    pub d_base: usize,
    pub d_len: usize,
    pub d_ptr: *mut u8,
}
unsafe impl Send for MoeStagingView {}
unsafe impl Sync for MoeStagingView {}

impl MoeStaging {
    /// Construct coalesced staging packing `x` (`0 .. xyd.len/2 - 64 KiB`),
    /// `y` (`xyd.len/2 - 64 KiB .. xyd.len - 64 KiB`, exact `xyd.len/2` so `64 MiB xyd` yields
    /// `y_half = 16 MiB = 128` R-tiles/wave!), and `d` (`xyd.len - 64 KiB .. xyd.len`) into one
    /// power-of-2 FastRPC buffer `xyd` plus `w` (2 FastRPC slots total instead of 4).
    pub(crate) fn coalesced_xyd(w: oxn::Buf, xyd: oxn::Buf) -> Result<Self, String> {
        let d_len = 64usize << 10;
        if xyd.len < (256 << 10) || (xyd.len & 16383) != 0 {
            return Err(format!(
                "npu prefill: invalid coalesced MoeStaging xyd buffer len={}",
                xyd.len
            ));
        }
        let (x_len, y_off, y_len, d_off) = if xyd.len >= (64 << 20) {
            // For `>= 64 MiB` `xyd`, give `y` the exact `xyd.len / 2` (`16 MiB` half = 128 exact
            // R-tiles/wave at `k = 2048`) while `x` still has `xyd.len / 2 - 64 KiB` (2x headroom
            // for `2048`-token `gather_rows` FP16 X).
            let yl = xyd.len / 2;
            let xl = yl - d_len;
            (xl, xl, yl, xl + yl)
        } else {
            let xl = xyd.len / 2;
            let doff = xyd.len - d_len;
            (xl, xl, doff - xl, doff)
        };
        // SAFETY: `[0..x_len)`, `[y_off..y_off+y_len)`, and `[d_off..d_off+d_len)` are disjoint,
        // 4096B-aligned (and 128B-aligned) sub-ranges strictly within `xyd`.
        let x = oxn::Buf {
            session: xyd.session,
            slot: xyd.slot,
            ptr: xyd.ptr,
            len: x_len,
        };
        let y = oxn::Buf {
            session: xyd.session,
            slot: xyd.slot,
            ptr: unsafe { xyd.ptr.add(y_off) },
            len: y_len,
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
            y_off,
            d_off,
        })
    }

    fn use_resident_banks(&mut self) {
        // Only coalesced_xyd creates this contiguous allocation. The 16 MiB
        // gather buffer covers two sets of 2048 rows of width 2048 in FP16.
        if self.w.len < 16 << 20
            || self.x.len + self.y.len != self.d_off
            || self.x.slot != self.y.slot
            || self.x.slot != self.d.slot
            || self.x_off != 0
            || self.y_off != self.x.len
            || self.w.slot == self.x.slot
        {
            return;
        }
        self.y = oxn::Buf {
            len: self.d_off,
            ..self.x
        };
        self.y_off = 0;
        self.x = self.w;
        self.w.len = 0;
    }

    pub(crate) fn full_view(self) -> MoeStagingView {
        MoeStagingView {
            x_slot: self.x.slot,
            x_base: self.x_off,
            x_len: self.x.len,
            x_ptr: self.x.ptr,
            w_slot: self.w.slot,
            w_base: 0,
            w_len: self.w.len,
            w_ptr: self.w.ptr,
            y_slot: self.y.slot,
            y_base: self.y_off,
            y_len: self.y.len,
            y_ptr: self.y.ptr,
            d_slot: self.d.slot,
            d_base: self.d_off,
            d_len: self.d.len,
            d_ptr: self.d.ptr,
        }
    }

    pub(crate) fn half_view(self, half: usize) -> MoeStagingView {
        debug_assert!(half < 2);
        let hx = (self.x.len / 2) & !4095;
        let hw = (self.w.len / 2) & !4095;
        let hy = (self.y.len / 2) & !4095;
        let hd = (self.d.len / 2) & !4095;
        let (dx, dw, dy, dd) = if half == 0 {
            (0, 0, 0, 0)
        } else {
            (hx, hw, hy, hd)
        };
        // SAFETY: offsets are in bounds of each owned staging sub-range.
        unsafe {
            MoeStagingView {
                x_slot: self.x.slot,
                x_base: self.x_off + dx,
                x_len: hx,
                x_ptr: self.x.ptr.add(dx),
                w_slot: self.w.slot,
                w_base: dw,
                w_len: hw,
                w_ptr: self.w.ptr.add(dw),
                y_slot: self.y.slot,
                y_base: self.y_off + dy,
                y_len: hy,
                y_ptr: self.y.ptr.add(dy),
                d_slot: self.d.slot,
                d_base: self.d_off + dd,
                d_len: hd,
                d_ptr: self.d.ptr.add(dd),
            }
        }
    }
}

/// Contiguous slice of a FastRPC-mapped `rpcmem` slab backing one layer's zero-copy hot-expert tier.
#[derive(Clone, Copy, Debug)]
pub struct MoeHotSlice {
    /// FastRPC buffer slot in session 0.
    pub slab_slot: u32,
    /// Byte offset of this layer's first hot slot within `slab_slot` (4096B aligned).
    pub slab_off: u32,
    /// Host-accessible CPU pointer to slot 0 of this layer's hot tier.
    pub ptr: *mut u8,
    /// Number of hot expert slots allocated for this layer.
    pub slots: usize,
    /// Byte stride per expert slot (multiple of 4096).
    pub slot_bytes: usize,
}
unsafe impl Send for MoeHotSlice {}
unsafe impl Sync for MoeHotSlice {}

/// Best-Fit-Decreasing slab bin-packer for mixed-quant zero-copy hot-expert `rpcmem` tiers.
///
/// Given `(layer_idx, slot_bytes)` for each eligible MoE layer, finds the maximum uniform
/// `hot_slots_per_layer` in `1..=max_slots_per_layer` such that all layers pack into at most
/// `avail_slots` slabs of at most `max_slab_bytes` bytes each and total bytes `<= avail_bytes`.
///
/// Returns `(hot_slots_per_layer, slabs)` where each slab is `(slab_bytes, Vec<entry_index>)`.
pub fn plan_hot_slabs_bfd(
    layer_slot_bytes: &[usize],
    max_slots_per_layer: usize,
    avail_bytes: usize,
    avail_slots: usize,
    max_slab_bytes: usize,
) -> (usize, Vec<(usize, Vec<usize>)>) {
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
    let mut order: Vec<usize> = (0..layer_slot_bytes.len()).collect();
    // Sort largest slot_bytes first (tie-break by layer index ascending for deterministic packing).
    order.sort_by(|&a, &b| {
        layer_slot_bytes[b]
            .cmp(&layer_slot_bytes[a])
            .then(a.cmp(&b))
    });

    for cand in (1..=upper).rev() {
        let mut bins: Vec<(usize, Vec<usize>)> = Vec::new();
        let mut ok = true;
        let mut total_bytes = 0usize;
        for &idx in &order {
            let need = match layer_slot_bytes[idx].checked_mul(cand) {
                Some(b) if b > 0 && b <= max_slab_bytes && b % 4096 == 0 => b,
                _ => {
                    ok = false;
                    break;
                }
            };
            // Best-fit: choose the existing bin with the smallest remaining slack that fits `need`.
            let mut best_bin: Option<(usize, usize)> = None;
            for (bi, (used, _)) in bins.iter().enumerate() {
                if used + need <= max_slab_bytes {
                    let slack = max_slab_bytes - (used + need);
                    if best_bin.is_none_or(|(_, bs)| slack < bs) {
                        best_bin = Some((bi, slack));
                    }
                }
            }
            if let Some((bi, _)) = best_bin {
                bins[bi].0 += need;
                bins[bi].1.push(idx);
            } else {
                if bins.len() >= avail_slots {
                    ok = false;
                    break;
                }
                bins.push((need, vec![idx]));
            }
            total_bytes += need;
            if total_bytes > avail_bytes {
                ok = false;
                break;
            }
        }
        if ok && bins.len() <= avail_slots && total_bytes <= avail_bytes {
            return (cand, bins);
        }
    }
    (0, Vec::new())
}

/// Best-Fit-Decreasing packer into an already-allocated set of `rpcmem` slab buffers.
///
/// Given per-layer `slot_bytes` and concrete slab capacities `buf_lens`, finds the maximum uniform
/// `hot_n` in `1..=max_slots_per_layer` such that every eligible layer fits contiguously
/// (`hot_n * slot_bytes`) inside one of the buffers.
///
/// Returns `(hot_n, assignments)` where each assignment is `(layer_entry_idx, buf_idx, byte_offset)`.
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

/// Reserve a layer-shared window without overlapping any persistent slice.
/// Return the remaining prefix of each slab and the (slab, offset) of each
/// transient expert. Keep the shared expert resident in every layer.
fn layer_window_plan(
    pool: &[usize],
    layers: &[usize],
    experts: usize,
    compact: bool,
) -> (Vec<usize>, Vec<(usize, usize)>) {
    let mut hot = pool.to_vec();
    let mut window = Vec::new();
    let Some(&stride) = layers.iter().max().filter(|&&b| b != 0) else {
        return (hot, window);
    };
    let Some(first) =
        (1..pool.len()).find(|&k| pack_hot_slabs_multi_slice(layers, 1, &pool[..k]).0 != 0)
    else {
        return (hot, window);
    };
    let available: usize = pool[first..].iter().map(|b| b / stride).sum();
    if available < 8 {
        return (hot, window);
    }
    let mut count = available.min(experts).min(128);
    let uniform = compact && layers.len() > 1 && layers.iter().all(|&b| b == stride);
    if uniform {
        // L layers sharing W temporary slots need L*(E+1-W)+W slots
        // including their shared experts. Any larger W wastes persistent
        // capacity and packs more cold experts on every pass.
        let total: usize = pool.iter().map(|b| b / stride).sum();
        let missing = layers
            .len()
            .saturating_mul(experts.saturating_add(1))
            .saturating_sub(total);
        count = count.min(missing.div_ceil(layers.len() - 1));
    }
    for (i, bytes) in hot.iter_mut().enumerate().skip(first) {
        if window.len() == count {
            break;
        }
        let cap = *bytes / stride;
        let take = cap.min(count - window.len());
        if take == 0 {
            continue;
        }
        // On uniform MiniCPM5 W4A8 slabs take the tail, so the other
        // slots in a 512 MiB mapping stay hot. Other formats retain the
        // original whole-slab partition and descriptor offsets.
        *bytes = if uniform { (cap - take) * stride } else { 0 };
        window.extend((0..take).map(|slot| (i, *bytes + slot * stride)));
    }
    (hot, window)
}

/// Preserve successful mappings on allocation failure. Both budget and slot
/// count already exclude staging and command headroom. Keep small pools compact.
fn allocate_hot_pool<B>(
    sessions: usize,
    compact: bool,
    layers: &[usize],
    experts: usize,
    slots: usize,
    budget: usize,
    mut alloc: impl FnMut(usize) -> Result<B, String>,
) -> Vec<B> {
    let largest = layers.iter().copied().max().unwrap_or_default();
    if largest == 0 || largest > oxn::MAX_SLOT_BYTES {
        return Vec::new();
    }
    let min = largest.next_power_of_two().max(16 << 20);
    let need = layers
        .iter()
        .fold(0usize, |n, b| n.saturating_add(b.saturating_mul(experts)));
    let mut buffers = Vec::new();
    let mut lengths = Vec::new();
    let mut left = budget;
    let mut remaining = need;
    // Start with the smallest system-heap mapping that can cover the
    // target within the remaining slot table. Allow one partial expert
    // per slab. A failed mapping costs neither slots nor budget.
    let target = need.min(budget);
    let cap = if compact || (sessions >= 4 && multipd::calibrated_x_plus()) {
        target
            .div_ceil(slots.max(1))
            .saturating_add(largest)
            .max(MAX_HOT_SLAB_BYTES)
            .max(min)
    } else if sessions > 1 {
        // Use full contiguous 512 MiB slabs across multi-PD (3-PD and 4-PD) to avoid
        // fragmenting W4A8 layers across 54 small slabs; automatically steps down on failure.
        oxn::MAX_SLOT_BYTES
    } else {
        MAX_HOT_SLAB_BYTES.max(min)
    };
    let sizes: &[usize] = if sessions >= 4 || compact {
        &[512, 384, 256, 192, 160, 128, 64, 32, 16]
    } else {
        &[512, 384, 256, 128, 64, 32, 16]
    };
    // Uniform MiniCPM5 experts can span mappings without any alignment
    // gaps. Trim every mapping to whole experts and the last to exact need.
    // Mixed layers still use the conservative best-fit estimate below.
    let uniform = sessions > 1
        && largest.is_multiple_of(4096)
        && layers.iter().all(|&bytes| bytes == largest);
    let mut failed = usize::MAX;
    let start = sizes.iter().rposition(|&mib| mib << 20 >= cap).unwrap_or(0);
    for &mib in &sizes[start..] {
        let size = mib << 20;
        if size < min || size > oxn::MAX_SLOT_BYTES {
            continue;
        }
        while buffers.len() < slots {
            let size = if uniform {
                size.min(left).min(remaining) / largest * largest
            } else {
                size
            };
            if size == 0 || size > left || size >= failed {
                break;
            }
            if pack_hot_slabs_multi_slice(layers, experts, &lengths).0 == experts {
                return buffers;
            }
            // Leave at most one expert's rounding slack per mapping.
            if !uniform
                && size > min
                && size / 2 >= remaining.saturating_add(largest)
                && (!buffers.is_empty() || size > MAX_HOT_SLAB_BYTES)
            {
                break;
            }
            match alloc(size) {
                Ok(buf) => {
                    buffers.push(buf);
                    lengths.push(size);
                    left -= size;
                    remaining = remaining.saturating_sub(size / largest * largest);
                }
                Err(error) => {
                    failed = size;
                    eprintln!(
                        "oxe: hot slab {size} bytes failed ({error}), keeping {} mappings",
                        buffers.len()
                    );
                    break;
                }
            }
        }
    }
    buffers
}

/// Multi-slice packer into an already-allocated set of `rpcmem` slab buffers.
///
/// Unlike [`pack_hot_slabs_into_bufs`] (which forces every layer's hot slots to sit contiguously
/// inside a single slab, capping `128 MiB` slabs at `floor(128 MiB / slot_bytes)` = 84 slots for
/// MiniCPM5 W4A8), this allows each layer's `hot_n` slots to span 1 or more contiguous
/// [`MoeHotSlice`] segments across `buf_lens` with 4096-byte aligned offsets.
///
/// Returns `(hot_n, per_layer_segments)` where `per_layer_segments[ei]` holds `(buf_idx, byte_off,
/// slot_count)` segments whose `slot_count` values sum to `hot_n`.
#[expect(clippy::type_complexity)]
pub fn pack_hot_slabs_multi_slice(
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
        let mut assigns: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); layer_slot_bytes.len()];
        let mut ok = true;
        for &idx in &order {
            let sb = layer_slot_bytes[idx];
            let mut rem = cand;
            while rem > 0 {
                let need = match sb.checked_mul(rem) {
                    Some(b) if b > 0 => b,
                    _ => {
                        ok = false;
                        break;
                    }
                };
                // 1. Prefer Best-Fit single buffer that fits all remaining `rem` slots contiguously.
                let mut best_full: Option<(usize, usize)> = None;
                for (bi, &cap) in buf_lens.iter().enumerate() {
                    let free = cap.saturating_sub(used[bi]);
                    if free >= need {
                        let slack = free - need;
                        if best_full.is_none_or(|(_, bs)| slack < bs) {
                            best_full = Some((bi, slack));
                        }
                    }
                }
                if let Some((bi, _)) = best_full {
                    let off = used[bi];
                    used[bi] += need;
                    assigns[idx].push((bi, off, rem));
                    break;
                }
                // 2. Otherwise take the largest available whole-slot chunk across buffers
                //    (tie-break smallest leftover slack after taking whole slots).
                let mut best_part: Option<(usize, usize, usize)> = None;
                for (bi, &cap) in buf_lens.iter().enumerate() {
                    let free = cap.saturating_sub(used[bi]);
                    let avail_here = free / sb;
                    if avail_here > 0 {
                        let rem_after = free - avail_here * sb;
                        let better = match best_part {
                            None => true,
                            Some((_, best_slots, best_rem)) => {
                                avail_here > best_slots
                                    || (avail_here == best_slots && rem_after < best_rem)
                            }
                        };
                        if better {
                            best_part = Some((bi, avail_here, rem_after));
                        }
                    }
                }
                if let Some((bi, take, _)) = best_part {
                    let off = used[bi];
                    used[bi] += take * sb;
                    assigns[idx].push((bi, off, take));
                    rem -= take;
                } else {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
        }
        if ok {
            return (cand, assigns);
        }
    }
    (0, Vec::new())
}

/// Contiguous-range session assignment for physical block `blk` across `ns` CDSP sessions.
///
/// Maps contiguous block ranges `[0..B0), [B0..B1), ...` to sessions `0, 1, ..., ns - 1`
/// (instead of round-robin `blk % ns`), minimizing inter-session `OXN_OP_RESMODE` `HOLD`
/// handoffs to at most `ns - 1` per pass while keeping per-PD weight footprints balanced.
#[inline]
pub(crate) fn contiguous_session_for_block(blk: usize, n_phys_blocks: usize, ns: usize) -> usize {
    if ns <= 1 {
        0
    } else {
        ((blk * ns) / n_phys_blocks.max(1)).min(ns - 1)
    }
}

/// Per-MoE-layer metadata for `OXN_OP_MOE_FFN`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MoeLayerMeta {
    ycol: bool,
    pub gate_kind: u32,
    pub down_kind: u32,
    pub exp_w_bytes: usize,
    /// True when `shexp` is fused into slot 0 of this layer's hot `rpcmem` slice.
    pub shexp_in_slot0: bool,
}

/// Dynamic hot-expert cache state for one MoE layer (mutated only by `tid == 0` when this layer
/// has no in-flight `OXN_OP_MOE_FFN` call).
pub(crate) struct LayerHotCache {
    /// Backing FastRPC `rpcmem` slice(s) (1 slice for contiguous tiers, 2+ slices when a layer's
    /// hot tier spans multiple `128 MiB` slabs, e.g. `161/161` MiniCPM5 W4A8 slots).
    #[allow(dead_code)]
    pub slices: Vec<MoeHotSlice>,
    /// Precomputed `slot_index -> (slab_slot, slab_off, host_ptr)` table for O(1) lookup,
    /// promotion, and parallel init across multi-slice tiers.
    pub slot_addrs: Vec<(u32, u32, *mut u8)>,
    /// Byte stride per expert slot (multiple of 4096).
    pub slot_bytes: usize,
    pub shexp_in_slot0: bool,
    pub is_w4a8: bool,
    pub first_routed_slot: usize,
    /// `slot -> expert_id` (`-2` = pinned shexp, `-1` = empty, `>= 0` = routed expert).
    pub slot_to_exp: Vec<i32>,
    /// `expert_id -> slot` (`-1` = not in hot tier).
    pub exp_to_slot: Vec<i32>,
    /// Cumulative hit counts per routed expert across prefill passes.
    pub freq: Vec<u64>,
    /// Count of W4A8 routed expert loads served via zero-repack `memcpy` from `W4a8HostBank`.
    pub w4a8_bank_hits: u64,
    /// Count of W4A8 routed expert loads that had to fall back to on-the-fly packing.
    pub w4a8_repacks: u64,
}
// SAFETY: `slot_addrs` host pointers reference immutable FastRPC `rpcmem` slab mappings owned by
// `NpuCtx` for the lifetime of `Prefill`, mutated only when no HMX job reads this layer.
unsafe impl Send for LayerHotCache {}
unsafe impl Sync for LayerHotCache {}

impl LayerHotCache {
    fn build_slot_addrs(slices: &[MoeHotSlice]) -> (Vec<(u32, u32, *mut u8)>, usize) {
        let slot_bytes = slices.first().map_or(0, |s| s.slot_bytes);
        let total_slots: usize = slices.iter().map(|s| s.slots).sum();
        let mut slot_addrs = Vec::with_capacity(total_slots);
        for sl in slices {
            debug_assert_eq!(sl.slot_bytes, slot_bytes);
            for i in 0..sl.slots {
                let off = sl.slab_off as usize + i * sl.slot_bytes;
                let ptr = if sl.ptr.is_null() {
                    std::ptr::null_mut()
                } else {
                    // SAFETY: `i < sl.slots` stays strictly inside this `MoeHotSlice`.
                    unsafe { sl.ptr.add(i * sl.slot_bytes) }
                };
                slot_addrs.push((sl.slab_slot, off as u32, ptr));
            }
        }
        (slot_addrs, slot_bytes)
    }

    #[inline]
    pub(crate) fn total_slots(&self) -> usize {
        self.slot_addrs.len()
    }

    #[allow(clippy::too_many_arguments)]
    #[expect(clippy::explicit_counter_loop, clippy::needless_range_loop)]
    fn new(
        slices: Vec<MoeHotSlice>,
        n_expert: usize,
        shexp_in_slot0: bool,
        is_w4a8: bool,
        wge: WeightRef,
        wue: WeightRef,
        wde: WeightRef,
        shexp: Option<(WeightRef, WeightRef, WeightRef)>,
        w4a8_host: Option<&W4a8HostBank>,
    ) -> Self {
        let (slot_addrs, slot_bytes) = Self::build_slot_addrs(&slices);
        let total_slots = slot_addrs.len();
        let first_routed_slot = if shexp_in_slot0 { 1 } else { 0 };
        let mut slot_to_exp = vec![-1i32; total_slots];
        let mut exp_to_slot = vec![-1i32; n_expert];
        let mut w4a8_bank_hits = 0u64;
        let mut w4a8_repacks = 0u64;
        if shexp_in_slot0 && total_slots > 0 {
            if let Some((wgs, wus, wds)) = shexp {
                // SAFETY: slot 0 fits `2 * gate_bytes + down_bytes <= slot_bytes`.
                unsafe {
                    stage_expert_weights(wgs, wus, wds, 0, slot_addrs[0].2, is_w4a8);
                }
                slot_to_exp[0] = -2;
            }
        }
        let w4a8_layer = if is_w4a8 {
            w4a8_host.and_then(|b| b.layer_by_wge(wge.ptr))
        } else {
            None
        };
        // Pre-populate routed slots with initial experts 0.. so even pass 0 hits zero-copy.
        let n_fill = n_expert.min(total_slots.saturating_sub(first_routed_slot));
        let use_parallel_pack = is_w4a8 && w4a8_layer.is_none() && n_fill >= 8;
        if use_parallel_pack {
            let n_threads = std::thread::available_parallelism()
                .map(|v| v.get())
                .unwrap_or(4)
                .clamp(1, 12)
                .min(n_fill);
            let next_idx = AtomicUsize::new(0);
            let dst_ptrs: Vec<usize> = slot_addrs.iter().map(|&(_, _, p)| p as usize).collect();
            std::thread::scope(|sc| {
                for _ in 0..n_threads {
                    let next_ref = &next_idx;
                    let ptrs_ref = &dst_ptrs;
                    sc.spawn(move || loop {
                        let e = next_ref.fetch_add(1, Ordering::Relaxed);
                        if e >= n_fill {
                            break;
                        }
                        let s = first_routed_slot + e;
                        // SAFETY: disjoint slots `s` across `slices` with `slot_bytes` capacity.
                        unsafe {
                            let dst = ptrs_ref[s] as *mut u8;
                            stage_expert_weights(wge, wue, wde, e, dst, true);
                        }
                    });
                }
            });
            for e in 0..n_fill {
                let s = first_routed_slot + e;
                slot_to_exp[s] = e as i32;
                exp_to_slot[e] = s as i32;
            }
            w4a8_repacks += n_fill as u64;
        } else {
            let mut s = first_routed_slot;
            for e in 0..n_fill {
                // SAFETY: slot `s` is within `slot_addrs` with `slot_bytes` capacity.
                unsafe {
                    let dst = slot_addrs[s].2;
                    if let Some((bank, stride, _)) =
                        w4a8_layer.filter(|&(_, stride, ne)| e < ne && stride <= slot_bytes)
                    {
                        std::ptr::copy_nonoverlapping(bank.as_ptr().add(e * stride), dst, stride);
                        w4a8_bank_hits += 1;
                    } else {
                        stage_expert_weights(wge, wue, wde, e, dst, is_w4a8);
                        if is_w4a8 {
                            w4a8_repacks += 1;
                        }
                    }
                }
                slot_to_exp[s] = e as i32;
                exp_to_slot[e] = s as i32;
                s += 1;
            }
        }
        Self {
            slices,
            slot_addrs,
            slot_bytes,
            shexp_in_slot0,
            is_w4a8,
            first_routed_slot,
            slot_to_exp,
            exp_to_slot,
            freq: vec![0u64; n_expert],
            w4a8_bank_hits,
            w4a8_repacks,
        }
    }

    /// Observe routed expert counts for this pass and promote up to `MAX_HOT_SWAPS_PER_CALL`
    /// hotter non-resident experts into the coldest resident slots (pure in-RAM `memcpy`,
    /// using `w4a8_host` directly for `MOE_KIND_W4A8` so `tid == 0` never scalar-repacks!).
    /// Must only be called when no HMX `OXN_OP_MOE_FFN` call is reading this layer's hot slices.
    pub(crate) fn update_and_promote(
        &mut self,
        active_ex: &[(u32, u32)],
        wge: WeightRef,
        wue: WeightRef,
        wde: WeightRef,
        w4a8_host: Option<&W4a8HostBank>,
    ) {
        let total_slots = self.total_slots();
        let routed_slots = total_slots.saturating_sub(self.first_routed_slot);
        if routed_slots == 0 || active_ex.is_empty() {
            return;
        }
        for &(cnt, e) in active_ex {
            let ei = e as usize;
            if ei < self.freq.len() {
                self.freq[ei] = self.freq[ei].saturating_add(cnt as u64);
            }
        }
        // If all experts already fit in hot slots, nothing ever needs eviction.
        // Likewise, on multi-PD resident W4A8 (>= 95% resident with `W4a8HostBank` skipped),
        // avoid single-threaded scalar repacking on `tid == 0`.
        if routed_slots >= self.exp_to_slot.len()
            || (self.is_w4a8
                && w4a8_host.is_none()
                && routed_slots.saturating_mul(100) >= self.exp_to_slot.len().saturating_mul(95))
        {
            return;
        }
        let w4a8_layer = if self.is_w4a8 {
            w4a8_host.and_then(|b| b.layer_by_wge(wge.ptr))
        } else {
            None
        };
        // Find top non-resident candidates from this batch (sorted by current count & freq).
        let mut swaps = 0usize;
        for &(cnt, e) in active_ex {
            if swaps >= MAX_HOT_SWAPS_PER_CALL || cnt < 2 {
                break;
            }
            let ei = e as usize;
            if self.exp_to_slot[ei] >= 0 {
                continue;
            }
            let cand_score = self.freq[ei];
            // Pick the coldest resident routed slot whose score is strictly below `cand_score`.
            let mut victim_slot: Option<(usize, u64)> = None;
            for s in self.first_routed_slot..total_slots {
                let old_e = self.slot_to_exp[s];
                if old_e < 0 {
                    victim_slot = Some((s, 0));
                    break;
                }
                let sc = self.freq[old_e as usize];
                if sc < cand_score && victim_slot.is_none_or(|(_, bs)| sc < bs) {
                    victim_slot = Some((s, sc));
                }
            }
            let Some((vs, _)) = victim_slot else {
                break;
            };
            let old_e = self.slot_to_exp[vs];
            if old_e >= 0 {
                self.exp_to_slot[old_e as usize] = -1;
            }
            // SAFETY: slot `vs` is within `self.slot_addrs`, and no HMX job reads this layer right now.
            unsafe {
                let dst = self.slot_addrs[vs].2;
                if let Some((bank, stride, _)) =
                    w4a8_layer.filter(|&(_, stride, ne)| ei < ne && stride <= self.slot_bytes)
                {
                    std::ptr::copy_nonoverlapping(bank.as_ptr().add(ei * stride), dst, stride);
                    self.w4a8_bank_hits += 1;
                } else {
                    stage_expert_weights(wge, wue, wde, ei, dst, self.is_w4a8);
                    if self.is_w4a8 {
                        self.w4a8_repacks += 1;
                    }
                }
            }
            self.slot_to_exp[vs] = ei as i32;
            self.exp_to_slot[ei] = vs as i32;
            swaps += 1;
        }
    }

    #[inline]
    pub(crate) fn routed_wslot(&self, e: usize) -> Option<(u32, u32)> {
        let s = *self.exp_to_slot.get(e)?;
        if s >= 0 {
            self.slot_addrs
                .get(s as usize)
                .map(|&(slot, off, _)| (slot, off))
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn shexp_wslot(&self) -> Option<(u32, u32)> {
        if self.shexp_in_slot0 {
            self.slot_addrs.first().map(|&(slot, off, _)| (slot, off))
        } else {
            None
        }
    }
}

/// Copy one expert's `(gate | up | down)` repacked bytes directly from `WeightStore` into `dst`.
///
/// # Safety
/// `dst` must be writable for `2 * wge.expert_bytes() + wde.expert_bytes()` bytes.
#[inline]
pub(crate) unsafe fn copy_expert_weights(
    wge: WeightRef,
    wue: WeightRef,
    wde: WeightRef,
    e: usize,
    dst: *mut u8,
) {
    let gb = wge.expert_bytes();
    let db = wde.expert_bytes();
    debug_assert_eq!(gb, wue.expert_bytes());
    kernels_sys::glue::stage(wge.rows_ptr(e, 0), dst, gb);
    kernels_sys::glue::stage(wue.rows_ptr(e, 0), dst.add(gb), gb);
    kernels_sys::glue::stage(wde.rows_ptr(e, 0), dst.add(2 * gb), db);
}

/// Pack one matrix of expert `e` from `WeightRef` into Wave 12 `OXN_MOE_W_W4A8` format.
///
/// # Safety
/// `dst` must have length `oxn::moe_matrix_bytes(MOE_KIND_W4A8, w.rows, w.k)` and `w` must be valid.
unsafe fn pack_weight_to_w4a8(w: WeightRef, e: usize, dst: &mut [u8]) {
    let base = (w.ptr + e * w.expert_bytes()) as *const u8;
    let src = std::slice::from_raw_parts(base, w.expert_bytes());
    match w.layout {
        Layout::Packed(QType::Q4K) => {
            oxn::wfmt::pack_moe_w4a8_from_q45k_8x8(dst, src, w.rows, w.k, false);
        }
        Layout::Packed(QType::Q5K) => {
            oxn::wfmt::pack_moe_w4a8_from_q45k_8x8(dst, src, w.rows, w.k, true);
        }
        Layout::Packed(QType::Q6K) => {
            oxn::wfmt::pack_moe_w4a8_from_q6k_8x8(dst, src, w.rows, w.k);
        }
        Layout::F32 => {
            let f32s = std::slice::from_raw_parts(base as *const f32, w.rows * w.k);
            oxn::wfmt::pack_moe_w4a8_from_f32(dst, f32s, w.rows, w.k);
        }
        other => panic!("unsupported W4A8 MoE source layout: {other:?}"),
    }
}

/// Stage one expert's `(gate | up | down)` weights into `dst`: direct `memcpy` for native
/// Wave 11A `Q4_K`/`Q5_K`/`Q6_K`, or Wave 12 coarse-scale `W4A8` packing when `is_w4a8` is true.
///
/// # Safety
/// `dst` must be writable for the layer's `meta.exp_w_bytes` bytes.
#[inline]
pub(crate) unsafe fn stage_expert_weights(
    wge: WeightRef,
    wue: WeightRef,
    wde: WeightRef,
    e: usize,
    dst: *mut u8,
    is_w4a8: bool,
) {
    if !is_w4a8 {
        copy_expert_weights(wge, wue, wde, e, dst);
        return;
    }
    let gb = oxn::moe_matrix_bytes(oxn::MOE_KIND_W4A8, wge.rows as u32, wge.k as u32);
    let db = oxn::moe_matrix_bytes(oxn::MOE_KIND_W4A8, wde.rows as u32, wde.k as u32);
    let g_dst = std::slice::from_raw_parts_mut(dst, gb);
    let u_dst = std::slice::from_raw_parts_mut(dst.add(gb), gb);
    let d_dst = std::slice::from_raw_parts_mut(dst.add(2 * gb), db);
    pack_weight_to_w4a8(wge, e, g_dst);
    pack_weight_to_w4a8(wue, e, u_dst);
    pack_weight_to_w4a8(wde, e, d_dst);
}

/// Pre-packed host RAM bank of Wave 12 `OXN_MOE_W_W4A8` expert blobs (`0 B` when `OXN_W4A8_MOE=off`).
/// Eliminates per-prefill CPU `Q4_K -> W4A8` re-packing so transient/window expert staging becomes a
/// pure `0.02 ms` `memcpy` and unlocks the full `2.75x` Wave 12 W4A8 HMX speedup end-to-end.
struct W4a8LayerHost {
    wge_base_ptr: usize,
    offset: usize,
    exp_w_bytes: usize,
    n_expert: usize,
}

pub(crate) struct W4a8HostBank {
    buf: Vec<u8>,
    layers: Vec<W4a8LayerHost>,
}

#[cfg(target_os = "macos")]
fn read_mem_available_bytes() -> Option<usize> {
    sched::available_memory().ok()?.try_into().ok()
}
#[cfg(target_os = "linux")]
fn read_mem_available_bytes() -> Option<usize> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: usize = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb.saturating_mul(1024));
        }
    }
    None
}

impl W4a8HostBank {
    /// Pre-pack all `MOE_KIND_W4A8` layers across CPU cores once at startup when `MemAvailable`
    /// has at least `4 GiB` headroom above the bank size (OOM-immune under `MemorySwapMax=0`).
    fn build(
        plan: &Plan,
        ws: &WeightStore,
        moe_layers: &[Option<MoeLayerMeta>],
        mirror_budget: usize,
    ) -> Option<Self> {
        let n_expert = plan.desc.n_expert;
        if n_expert == 0 {
            return None;
        }
        let mut jobs: Vec<(usize, WeightRef, WeightRef, WeightRef, usize, usize)> = Vec::new();
        let mut total_bytes = 0usize;
        for (il, meta_opt) in moe_layers.iter().enumerate() {
            let Some(meta) = meta_opt else { continue };
            if meta.gate_kind != oxn::MOE_KIND_W4A8 {
                continue;
            }
            let Ffn::Moe(m) = &plan.layers[il].ffn else {
                continue;
            };
            let wge = *ws.get(m.gate_exps);
            let wue = *ws.get(m.up_exps);
            let wde = *ws.get(m.down_exps);
            let layer_bytes = n_expert.checked_mul(meta.exp_w_bytes)?;
            jobs.push((il, wge, wue, wde, total_bytes, meta.exp_w_bytes));
            total_bytes = total_bytes.checked_add(layer_bytes)?;
        }
        if jobs.is_empty() || total_bytes == 0 {
            return None;
        }
        if total_bytes > mirror_budget {
            eprintln!(
                "oxe: W4A8 host bank skipped ({} MiB exceeds {} MiB spare after CPU+KV reserve)",
                total_bytes >> 20,
                mirror_budget >> 20
            );
            return None;
        }
        const SAFETY_FLOOR_BYTES: usize = 4usize << 30;
        let available = read_mem_available_bytes();
        #[cfg(test)]
        let available = TEST_W4A8_BANK_AVAILABLE.get().or(available);
        if let Some(avail) = available {
            if avail < total_bytes.saturating_add(SAFETY_FLOOR_BYTES) {
                eprintln!(
                    "oxe: W4A8 host bank skipped (need {:.2} GiB + 4.00 GiB floor, MemAvailable {:.2} GiB); using fast 1-pass on-the-fly pack",
                    total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    avail as f64 / (1024.0 * 1024.0 * 1024.0),
                );
                return None;
            }
        }
        let t0 = Instant::now();
        let mut buf = vec![0u8; total_bytes];
        let base_addr = buf.as_mut_ptr() as usize;
        let total_experts = jobs.len() * n_expert;
        let next = AtomicUsize::new(0);
        let n_workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 12);
        std::thread::scope(|sc| {
            for _ in 0..n_workers {
                let next_ref = &next;
                let jobs_ref = &jobs;
                sc.spawn(move || loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= total_experts {
                        break;
                    }
                    let ji = idx / n_expert;
                    let e = idx % n_expert;
                    let &(_, wge, wue, wde, layer_off, exp_b) = &jobs_ref[ji];
                    // SAFETY: each `(ji, e)` maps to a unique disjoint `[layer_off + e*exp_b .. +exp_b]` range in `buf`.
                    unsafe {
                        let dst = (base_addr as *mut u8).add(layer_off + e * exp_b);
                        stage_expert_weights(wge, wue, wde, e, dst, true);
                    }
                });
            }
        });
        let layers: Vec<W4a8LayerHost> = jobs
            .iter()
            .map(|&(_, wge, _, _, offset, exp_w_bytes)| W4a8LayerHost {
                wge_base_ptr: wge.ptr,
                offset,
                exp_w_bytes,
                n_expert,
            })
            .collect();
        eprintln!(
            "oxe: W4A8 host bank pre-packed ({:.2} GiB across {} layers x {} experts in {:.0} ms on {}T — zero-pack prefill active)",
            total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            layers.len(),
            n_expert,
            t0.elapsed().as_secs_f64() * 1000.0,
            n_workers,
        );
        Some(Self { buf, layers })
    }

    #[inline]
    fn layer_by_wge(&self, wge_base_ptr: usize) -> Option<(&[u8], usize, usize)> {
        self.layers
            .iter()
            .find(|l| l.wge_base_ptr == wge_base_ptr)
            .map(|l| {
                let end = l.offset + l.n_expert * l.exp_w_bytes;
                (&self.buf[l.offset..end], l.exp_w_bytes, l.n_expert)
            })
    }

    #[cfg(test)]
    fn build_from_layer(
        wge: WeightRef,
        wue: WeightRef,
        wde: WeightRef,
        n_expert: usize,
        exp_w_bytes: usize,
    ) -> Self {
        let mut buf = vec![0u8; n_expert * exp_w_bytes];
        for e in 0..n_expert {
            // SAFETY: each expert occupies a unique `exp_w_bytes` slice in `buf`.
            unsafe {
                stage_expert_weights(
                    wge,
                    wue,
                    wde,
                    e,
                    buf.as_mut_ptr().add(e * exp_w_bytes),
                    true,
                );
            }
        }
        Self {
            buf,
            layers: vec![W4a8LayerHost {
                wge_base_ptr: wge.ptr,
                offset: 0,
                exp_w_bytes,
                n_expert,
            }],
        }
    }
}

/// True if `w` can be packed on the fly into Wave 12 `OXN_MOE_W_W4A8` with valid byte size.
#[expect(clippy::manual_is_multiple_of)]
fn moe_w4a8_src_ok(w: WeightRef) -> bool {
    if w.rows == 0 || w.rows % 32 != 0 || w.k == 0 || w.k % 64 != 0 {
        return false;
    }
    match w.layout {
        Layout::Packed(QType::Q4K) => {
            w.k % 256 == 0
                && w.expert_bytes()
                    == oxn::moe_matrix_bytes(oxn::MOE_KIND_Q4K_8X8, w.rows as u32, w.k as u32)
        }
        Layout::Packed(QType::Q5K) => {
            w.k % 256 == 0
                && w.expert_bytes()
                    == oxn::moe_matrix_bytes(oxn::MOE_KIND_Q5K_8X8, w.rows as u32, w.k as u32)
        }
        Layout::Packed(QType::Q6K) => {
            w.k % 256 == 0
                && w.expert_bytes()
                    == oxn::moe_matrix_bytes(oxn::MOE_KIND_Q6K_8X8, w.rows as u32, w.k as u32)
        }
        Layout::F32 => w.expert_bytes() == w.rows * w.k * std::mem::size_of::<f32>(),
        _ => false,
    }
}

/// Map a repacked `Layout` to its `OXN_OP_MOE_FFN` kind constant, if supported by the backend.
fn moe_kind_of(layout: Layout, supports_q6k: bool) -> Option<u32> {
    match layout {
        Layout::Packed(QType::Q4K) => Some(oxn::MOE_KIND_Q4K_8X8),
        Layout::Packed(QType::Q5K) => Some(oxn::MOE_KIND_Q5K_8X8),
        Layout::Packed(QType::Q6K) if supports_q6k => Some(oxn::MOE_KIND_Q6K_8X8),
        _ => None,
    }
}

/// One expert weight copy into a layer-shared `LayerWindowBank` slot (performed ONCE per layer
/// and shared across `uA` and `uB` microbatches).
#[derive(Clone, Copy, Debug)]
pub(crate) struct WindowStageItem {
    pub expert: u32,
    pub dst_ptr: *mut u8,
}
// SAFETY: `dst_ptr` points into an owned FastRPC `rpcmem` slab; disjoint across items in a wave.
unsafe impl Send for WindowStageItem {}
unsafe impl Sync for WindowStageItem {}

/// Single-copy layer-shared expert staging bank backed by Po2 `rpcmem` slabs.
///
/// Holds up to `slots.len()` routed experts (up to a full layer, e.g. 160 experts on MiniCPM5)
/// so cold experts staged during `uA` are reused ZERO-COPY by `uB` on the same layer `l`,
/// cutting cold-copy DRAM traffic nearly in half and eliminating 16 MiB half-bank wave truncation.
pub(crate) struct LayerWindowBank {
    /// Pre-sliced `(slab_slot, slab_off, host_ptr)` entries of stride `slot_bytes`.
    slots: Vec<(u32, u32, *mut u8)>,
    slot_bytes: usize,
    active_layer: Option<usize>,
    /// `exp_to_slot[e] >= 0` means expert `e` of `active_layer` is staged at `slots[s]`.
    exp_to_slot: Vec<i32>,
    next_free: usize,
}
// SAFETY: mutated solely on `tid == 0` during planning between team barriers; pointers remain
// valid for the lifetime of `Prefill`'s `NpuCtx`.
unsafe impl Send for LayerWindowBank {}
unsafe impl Sync for LayerWindowBank {}

impl LayerWindowBank {
    pub(crate) fn new(slots: Vec<(u32, u32, *mut u8)>, slot_bytes: usize, n_expert: usize) -> Self {
        Self {
            slots,
            slot_bytes,
            active_layer: None,
            exp_to_slot: vec![-1i32; n_expert],
            next_free: 0,
        }
    }

    #[inline]
    pub(crate) fn capacity(&self) -> usize {
        self.slots.len()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn staged_count(&self) -> usize {
        self.next_free
    }

    /// Switch this bank to layer `l`. If already active for `l` (e.g. `uB` following `uA`),
    /// preserves all previously staged experts for zero-copy reuse.
    #[inline]
    pub(crate) fn prepare_layer(&mut self, l: usize) {
        if self.active_layer != Some(l) {
            self.active_layer = Some(l);
            self.exp_to_slot.fill(-1);
            self.next_free = 0;
        }
    }

    /// Invalidate all staged entries (called on pack/RPC fault so partial copies are never reused).
    #[inline]
    pub(crate) fn invalidate(&mut self) {
        self.active_layer = None;
        self.exp_to_slot.fill(-1);
        self.next_free = 0;
    }

    #[inline]
    pub(crate) fn lookup(&self, e: usize) -> Option<(u32, u32)> {
        let s = *self.exp_to_slot.get(e)?;
        if s >= 0 {
            let (slot, off, _) = self.slots[s as usize];
            Some((slot, off))
        } else {
            None
        }
    }

    /// Allocate a fresh slot for expert `e` if room remains and `exp_w_bytes <= self.slot_bytes`.
    #[inline]
    pub(crate) fn alloc(&mut self, e: usize, exp_w_bytes: usize) -> Option<(u32, u32, *mut u8)> {
        if exp_w_bytes > self.slot_bytes || e >= self.exp_to_slot.len() {
            return None;
        }
        if self.exp_to_slot[e] >= 0 || self.next_free >= self.slots.len() {
            return None;
        }
        let s = self.next_free;
        self.next_free += 1;
        self.exp_to_slot[e] = s as i32;
        Some(self.slots[s])
    }
}

/// 1-bank (Purwa 850 MiB PD0) or 2-bank (`[L, L+1]` double-buffered when PD0 budget permits)
/// layer-shared expert staging cache.
pub(crate) struct LayerWindowCache {
    banks: Vec<LayerWindowBank>,
}

impl LayerWindowCache {
    pub(crate) fn new(banks: Vec<LayerWindowBank>) -> Self {
        Self { banks }
    }

    #[inline]
    #[cfg(test)]
    pub(crate) fn num_banks(&self) -> usize {
        self.banks.len()
    }

    #[inline]
    #[cfg(test)]
    pub(crate) fn slots_per_bank(&self) -> usize {
        self.banks.first().map_or(0, |b| b.capacity())
    }

    #[inline]
    pub(crate) fn bank_for_layer(&mut self, l: usize) -> &mut LayerWindowBank {
        let n = self.banks.len();
        &mut self.banks[l % n]
    }
}

/// Plan for a 2-batch pipelined `OXN_OP_MOE_FFN` pass (Batch A immediate, Batch B staged behind A).
#[derive(Clone, Debug, Default)]
pub(crate) struct MoeBatchPlan {
    /// True if expert entry 0 is the fused shared expert (`shexp` in slot 0).
    pub has_shexp: bool,
    /// HMX-assigned routed expert IDs (length = `n_routed_hmx`).
    pub routed_experts: Vec<u32>,
    /// Per-entry `(is_shexp, expert_id, np, r_tiles, x_off_rel)` for all HMX entries (`0..total_entries`).
    pub entries: Vec<(bool, u32, usize, usize, u32)>,
    /// Flat list of `(entry_idx, rt)` tiles for parallel NEON pack/unpack.
    pub tiles: Vec<(u16, u16)>,
    /// Non-zero-copy experts needing transient weight staging in `view.w_ptr`: `(routed_expert_id, w_off_rel)`.
    pub stage_list: Vec<(u32, u32)>,
    /// Cold experts copied ONCE into `LayerWindowBank` for this layer (reused zero-copy by `uB`).
    pub window_stage_list: Vec<WindowStageItem>,
    /// FastRPC descriptors for Batch A + Batch B.
    pub descs: Vec<oxn::MoeDesc>,
    /// Number of entries in Batch A (includes shexp if present).
    pub ea: usize,
    /// Number of descriptors in Batch A.
    pub da: usize,
    /// Number of tiles in Batch A (`tiles[..ta]`).
    pub ta: usize,
    /// Number of transient staged weight copies in Batch A (`stage_list[..stage_a]`).
    pub stage_a: usize,
    /// Number of layer-window staged weight copies in Batch A (`window_stage_list[..window_stage_a]`).
    pub window_stage_a: usize,
    /// Zero-copy experts counted for stats (persistent hot tier + layer-window hits).
    pub zc_experts: u64,
    /// Experts that hit the layer-shared window with zero memcpy (subset of `zc_experts`).
    pub window_hits: u64,
    /// True when this wave uses W9-1 `OXN_MOE_F_GATHER_ROWS` (shared row-major fp16 X + `tok_idx`).
    pub gather_rows: bool,
    /// Byte offset from `view.d_base` to Batch B's descriptor table (`4096` for host-gathered,
    /// or 128B-aligned past Batch A's descriptors + `tok_idx` for `gather_rows`).
    pub d_off_b_rel: u32,
    /// Per-descriptor `(entry_idx, row_start_in_entry)` for populating `u16 tok_idx[R_e * 32]`.
    pub desc_meta: Vec<(u16, u32)>,
    pub args_a: oxn::MoeFfnArgs,
    pub args_b: Option<oxn::MoeFfnArgs>,
}

/// Multi-wave HMX MoE plan reusing 1 or 2 staging banks (`24 MiB` X/Y + `64 MiB` W each) so
/// large microbatches (`n_a >= 512`) run 85–95% of routed pairs on HMX instead of truncating at
/// a single bank's expert/tile capacity.
#[derive(Clone, Debug, Default)]
pub(crate) struct MoeMultiWavePlan {
    /// Non-empty HMX waves in execution order (`waves[w]` targets `views[w % views.len()]`).
    pub waves: Vec<MoeBatchPlan>,
    /// True if Wave 0 runs the fused shared expert (`shexp` in slot 0).
    pub has_shexp: bool,
    /// Cold routed experts NOT selected by ANY wave (run on CPU).
    pub cpu_experts: Vec<(u32, u32)>,
}

/// Build a 1..=`max_waves` pipelined `OXN_OP_MOE_FFN` plan across `views` (1 or 2 staging banks).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_moe_waves(
    n: usize,
    k: usize,
    ff: usize,
    active_ex: &[(u32, u32)],
    meta: MoeLayerMeta,
    views: &[MoeStagingView],
    hot: Option<&LayerHotCache>,
    slab_supported: bool,
    nth: usize,
    ctx_pos: usize,
    dual_overlap: bool,
    max_waves: usize,
) -> Option<MoeMultiWavePlan> {
    plan_moe_waves_with_window(
        n,
        k,
        ff,
        active_ex,
        meta,
        views,
        hot,
        None,
        slab_supported,
        None,
        nth,
        ctx_pos,
        dual_overlap,
        max_waves,
    )
}

/// Target share of routed pairs. Staging and wave limits may leave more work on CPU.
#[inline]
fn resolve_npu_moe_pct(env_val: Option<&str>, gate_kind: u32) -> usize {
    let default_pct = match gate_kind {
        oxn::MOE_KIND_W4A8 => 100,
        oxn::MOE_KIND_Q4K_8X8 | oxn::MOE_KIND_Q6K_8X8 => 92,
        _ => 70,
    };
    env_val
        .and_then(|s| s.trim().parse::<usize>().ok())
        .map(|p| p.clamp(1, 100))
        .unwrap_or(default_pct)
}

/// Build a 1..=`max_waves` pipelined `OXN_OP_MOE_FFN` plan across `views` (1 or 2 staging banks),
/// using an optional single-copy layer-shared [`LayerWindowBank`] so cold experts copied in `uA`
/// hit zero-copy in `uB` on the same layer, and optional W9-1 `gather_x = Some((x_slot, x_base))`
/// for DSP-side `OXN_MOE_F_GATHER_ROWS`.
#[allow(clippy::too_many_arguments)]
#[expect(clippy::manual_is_multiple_of)]
pub(crate) fn plan_moe_waves_with_window(
    n: usize,
    k: usize,
    ff: usize,
    active_ex: &[(u32, u32)],
    meta: MoeLayerMeta,
    views: &[MoeStagingView],
    hot: Option<&LayerHotCache>,
    mut window: Option<&mut LayerWindowBank>,
    slab_supported: bool,
    gather_x: Option<(u32, usize)>,
    _nth: usize,
    _ctx_pos: usize,
    dual_overlap: bool,
    max_waves: usize,
) -> Option<MoeMultiWavePlan> {
    if active_ex.is_empty()
        || views.is_empty()
        || max_waves == 0
        || meta.exp_w_bytes == 0
        || k == 0
        || k % 256 != 0
    {
        return None;
    }

    let env_pct = std::env::var("OXE_NPU_MOE_PCT").ok();
    let pct = resolve_npu_moe_pct(env_pct.as_deref(), meta.gate_kind);
    #[cfg(test)]
    let pct = TEST_NPU_MOE_PCT.with(|c| match c.get() {
        Some(Some(v)) => v.clamp(1, 100),
        Some(None) => resolve_npu_moe_pct(None, meta.gate_kind),
        None => pct,
    });

    let total_pairs: usize = active_ex.iter().map(|&(c, _)| c as usize).sum();
    let target_pairs = total_pairs * pct / 100;
    let min_np = match meta.gate_kind {
        oxn::MOE_KIND_W4A8 => 1,
        oxn::MOE_KIND_Q4K_8X8 | oxn::MOE_KIND_Q6K_8X8 => 2,
        _ if active_ex.len() <= 16 => 1,
        _ => 4,
    };

    let mut waves: Vec<MoeBatchPlan> = Vec::with_capacity(max_waves);
    let mut selected_all = HashSet::<u32>::new();
    let mut remaining: Vec<(u32, u32)> = active_ex.to_vec();
    let mut p_total = 0usize;
    let mut has_shexp = false;

    for w in 0..max_waves {
        if w > 0 && (p_total >= target_pairs || remaining.is_empty()) {
            break;
        }
        let view = views[w % views.len()];
        let pair_budget = target_pairs.saturating_sub(p_total);
        let Some((wave, wave_pairs)) = plan_moe_single_wave(
            n,
            k,
            ff,
            &remaining,
            meta,
            view,
            hot,
            window.as_deref_mut(),
            slab_supported,
            gather_x,
            pair_budget,
            min_np,
            w == 0,
            w == 0 || (dual_overlap && w == 0),
        ) else {
            break;
        };
        if w > 0 && wave.routed_experts.is_empty() {
            break;
        }
        if wave.has_shexp {
            has_shexp = true;
        }
        for &e in &wave.routed_experts {
            selected_all.insert(e);
        }
        p_total += wave_pairs;
        waves.push(wave);
        remaining.retain(|&(_, e)| !selected_all.contains(&e));
    }

    if waves.is_empty() {
        return None;
    }

    let cpu_experts: Vec<(u32, u32)> = active_ex
        .iter()
        .copied()
        .filter(|&(_, e)| !selected_all.contains(&e))
        .collect();

    Some(MoeMultiWavePlan {
        waves,
        has_shexp,
        cpu_experts,
    })
}

// Dense mappings compete with expert slabs for the same per-session slots.
fn dense_blob_limit(sessions: usize, moe: bool) -> usize {
    if sessions == 1 || (sessions <= 4 && moe) {
        128 << 20
    } else {
        64 << 20
    }
}

const MAX_R_PER_DESC: usize = 16;

/// Build one wave of `OXN_OP_MOE_FFN` inside a single `MoeStagingView` bank.
#[allow(clippy::too_many_arguments)]
fn plan_moe_single_wave(
    n: usize,
    k: usize,
    ff: usize,
    active_ex: &[(u32, u32)],
    meta: MoeLayerMeta,
    view: MoeStagingView,
    hot: Option<&LayerHotCache>,
    mut window: Option<&mut LayerWindowBank>,
    slab_supported: bool,
    gather_x: Option<(u32, usize)>,
    target_pairs: usize,
    min_np: usize,
    include_shexp: bool,
    allow_split_ab: bool,
) -> Option<(MoeBatchPlan, usize)> {
    const MAX_DESCS: usize = 256;

    let gather_rows = gather_x.is_some();
    let r_tile_bytes = (k / 32) * 2048;
    let max_r_tiles = if gather_rows {
        view.y_len / r_tile_bytes
    } else {
        view.x_len.min(view.y_len) / r_tile_bytes
    };
    let w_stride = (meta.exp_w_bytes + 127) & !127;
    if max_r_tiles == 0 {
        return None;
    }
    let d_fits = |n_descs: usize, r_tot: usize| -> bool {
        if !gather_rows {
            return true;
        }
        // Conservative bound covering both unified and A/B-split descriptor + tok_idx layout:
        // <= 256B alignment slack across Batch A and Batch B headers + descs * 16 + r_tot * 64.
        n_descs * std::mem::size_of::<oxn::MoeDesc>() + 256 + r_tot * 64 <= view.d_len
    };

    let mut plan = MoeBatchPlan::default();
    // Stage wire descriptors directly while routing. Only gather offsets and
    // legacy single-slot addressing depend on the final split.
    let capacity = active_ex.len().saturating_add(1).min(MAX_DESCS);
    plan.descs.reserve(capacity);
    plan.desc_meta.reserve(capacity);
    let mut r_sum = 0usize;
    let mut y_off = 0usize;
    let mut stage_w_off = 0usize;
    let mut any_zc = false;

    // Entry 0: fused shared expert from hot tier slot 0 (Wave 0 only)!
    if include_shexp && meta.shexp_in_slot0 && slab_supported {
        if let Some((w_slot, w_off)) = hot.and_then(|h| h.shexp_wslot()) {
            let r_e = n.div_ceil(32);
            let n_chunks = r_e.div_ceil(MAX_R_PER_DESC);
            if r_e > 0
                && r_sum + r_e <= max_r_tiles
                && plan.descs.len() + n_chunks <= MAX_DESCS
                && d_fits(plan.descs.len() + n_chunks, r_sum + r_e)
            {
                any_zc = true;
                plan.has_shexp = true;
                plan.zc_experts += 1;
                let entry_idx = plan.entries.len() as u16;
                plan.entries.push((true, 0, n, r_e, y_off as u32));
                let mut rem_r = r_e;
                let mut cur_y = y_off;
                let mut row_start = 0u32;
                while rem_r > 0 {
                    let chunk_r = rem_r.min(MAX_R_PER_DESC);
                    plan.descs.push(oxn::MoeDesc::with_wslot(
                        cur_y as u32,
                        w_slot,
                        w_off,
                        cur_y as u32,
                        chunk_r as u32,
                    ));
                    plan.desc_meta.push((entry_idx, row_start));
                    cur_y += chunk_r * r_tile_bytes;
                    row_start += (chunk_r * 32) as u32;
                    rem_r -= chunk_r;
                }
                for rt in 0..r_e {
                    plan.tiles.push((entry_idx, rt as u16));
                }
                y_off = cur_y;
                r_sum += r_e;
            }
        }
    }

    // Routed experts: hottest first!
    let mut p_sum = 0usize;
    for &(cnt, e) in active_ex {
        let np = cnt as usize;
        if np < min_np {
            break;
        }
        if p_sum >= target_pairs && !plan.routed_experts.is_empty() {
            break;
        }
        if r_sum >= max_r_tiles || plan.descs.len() >= MAX_DESCS {
            break;
        }
        let r_e = np.div_ceil(32);
        let n_chunks = r_e.div_ceil(MAX_R_PER_DESC);
        if r_sum + r_e > max_r_tiles
            || plan.descs.len() + n_chunks > MAX_DESCS
            || !d_fits(plan.descs.len() + n_chunks, r_sum + r_e)
        {
            continue;
        }
        let (w_slot, w_off) = if slab_supported {
            if let Some((hs, ho)) = hot.and_then(|h| h.routed_wslot(e as usize)) {
                any_zc = true;
                plan.zc_experts += 1;
                (hs, ho)
            } else if let Some((ws, wo)) = window.as_deref().and_then(|w| w.lookup(e as usize)) {
                // Zero-copy hit in layer-shared staging window (already copied by `uA`)!
                any_zc = true;
                plan.zc_experts += 1;
                plan.window_hits += 1;
                (ws, wo)
            } else if let Some((ws, wo, dst_ptr)) = window
                .as_deref_mut()
                .and_then(|w| w.alloc(e as usize, meta.exp_w_bytes))
            {
                // Single-copy stage into layer-shared staging window (reused zero-copy by `uB`)!
                any_zc = true;
                plan.window_stage_list
                    .push(WindowStageItem { expert: e, dst_ptr });
                (ws, wo)
            } else {
                if stage_w_off + meta.exp_w_bytes > view.w_len {
                    continue;
                }
                let off_rel = stage_w_off as u32;
                plan.stage_list.push((e, off_rel));
                stage_w_off += w_stride;
                (view.w_slot, (view.w_base + off_rel as usize) as u32)
            }
        } else {
            if stage_w_off + meta.exp_w_bytes > view.w_len {
                break;
            }
            let off_rel = stage_w_off as u32;
            plan.stage_list.push((e, off_rel));
            stage_w_off += w_stride;
            (view.w_slot, (view.w_base + off_rel as usize) as u32)
        };

        let entry_idx = plan.entries.len() as u16;
        plan.entries.push((false, e, np, r_e, y_off as u32));
        plan.routed_experts.push(e);
        let mut rem_r = r_e;
        let mut cur_y = y_off;
        let mut row_start = 0u32;
        while rem_r > 0 {
            let chunk_r = rem_r.min(MAX_R_PER_DESC);
            plan.descs.push(oxn::MoeDesc::with_wslot(
                cur_y as u32,
                w_slot,
                w_off,
                cur_y as u32,
                chunk_r as u32,
            ));
            plan.desc_meta.push((entry_idx, row_start));
            cur_y += chunk_r * r_tile_bytes;
            row_start += (chunk_r * 32) as u32;
            rem_r -= chunk_r;
        }
        for rt in 0..r_e {
            plan.tiles.push((entry_idx, rt as u16));
        }
        y_off = cur_y;
        r_sum += r_e;
        p_sum += np;
    }

    if plan.entries.is_empty() {
        return None;
    }

    let mut flags = if slab_supported && any_zc {
        oxn::MOE_F_PER_EXPERT_WSLOT
    } else {
        oxn::MOE_F_FULL
    };
    if gather_rows {
        flags |= oxn::MOE_F_GATHER_ROWS;
    }

    if k == 2048 && ff == 512 && meta.ycol {
        flags |= oxn::MOE_F_YCOL;
    }

    // Split into pipelined Batch A (4..=12 hottest + shexp, launch immediately!) and Batch B
    // when `allow_split_ab` is true AND this wave actually performs cold/window weight copies
    // (100% resident waves keep a single unified RPC with zero extra FastRPC ioctl!).
    let n_entries = plan.entries.len();
    let has_cold_copies = !plan.stage_list.is_empty() || !plan.window_stage_list.is_empty();
    let ea = if allow_split_ab && n_entries >= 10 && has_cold_copies {
        (n_entries / 4).clamp(4, 12)
    } else {
        n_entries
    };
    let da = if ea == n_entries {
        plan.descs.len()
    } else {
        plan.desc_meta
            .partition_point(|&(entry, _)| (entry as usize) < ea)
    };
    let db = plan.descs.len() - da;

    let use_wslot = (flags & oxn::MOE_F_PER_EXPERT_WSLOT) != 0;
    let desc_sz = std::mem::size_of::<oxn::MoeDesc>();
    let mut idx_off_a = (da * desc_sz + 63) & !63;
    let mut idx_off_b = (db * desc_sz + 63) & !63;
    if gather_rows || !use_wslot {
        for (i, desc) in plan.descs.iter_mut().enumerate() {
            let tiles = desc.r_tiles_val(oxn::MOE_F_PER_EXPERT_WSLOT);
            if gather_rows {
                let next = if i < da {
                    &mut idx_off_a
                } else {
                    &mut idx_off_b
                };
                desc.x_off = *next as u32;
                *next += tiles as usize * 64;
            }
            if !use_wslot {
                desc.w_off -= view.w_base as u32;
                desc.r_tiles = tiles;
            }
        }
    }
    let d_off_b_rel = if gather_rows {
        ((idx_off_a + 127) & !127) as u32
    } else {
        4096
    };
    debug_assert!(
        !gather_rows || db == 0 || (d_off_b_rel as usize) + idx_off_b <= view.d_len,
        "gather_rows d_buf overflow: d_off_b_rel={d_off_b_rel}, idx_off_b={idx_off_b}, d_len={}",
        view.d_len
    );

    let ta: usize = if db == 0 {
        plan.tiles.len()
    } else {
        plan.descs[..da]
            .iter()
            .map(|d| d.r_tiles_val(flags) as usize)
            .sum()
    };
    let (stage_a, window_stage_a) = if db == 0 {
        (plan.stage_list.len(), plan.window_stage_list.len())
    } else {
        // Partition `stage_list` and `window_stage_list` by Batch A entries `[0..ea)`.
        let a_set: HashSet<u32> = plan.entries[..ea]
            .iter()
            .filter(|&&(is_sh, ..)| !is_sh)
            .map(|&(_, e, ..)| e)
            .collect();
        let mut stage_a_vec = Vec::new();
        let mut stage_b_vec = Vec::new();
        for item in plan.stage_list.drain(..) {
            if a_set.contains(&item.0) {
                stage_a_vec.push(item);
            } else {
                stage_b_vec.push(item);
            }
        }
        let n_sa = stage_a_vec.len();
        plan.stage_list = stage_a_vec;
        plan.stage_list.extend(stage_b_vec);

        let mut win_a_vec = Vec::new();
        let mut win_b_vec = Vec::new();
        for item in plan.window_stage_list.drain(..) {
            if a_set.contains(&item.expert) {
                win_a_vec.push(item);
            } else {
                win_b_vec.push(item);
            }
        }
        let n_wa = win_a_vec.len();
        plan.window_stage_list = win_a_vec;
        plan.window_stage_list.extend(win_b_vec);
        (n_sa, n_wa)
    };

    let (args_x_slot, args_x_off) = match gather_x {
        Some((xs, xb)) => (xs, xb as u32),
        None => (view.x_slot, view.x_base as u32),
    };
    plan.ea = ea;
    plan.da = da;
    plan.ta = ta;
    plan.stage_a = stage_a;
    plan.window_stage_a = window_stage_a;
    plan.gather_rows = gather_rows;
    plan.d_off_b_rel = d_off_b_rel;
    plan.args_a = oxn::MoeFfnArgs {
        x_slot: args_x_slot,
        x_off: args_x_off,
        w_slot: view.w_slot,
        w_off: view.w_base as u32,
        y_slot: view.y_slot,
        y_off: view.y_base as u32,
        d_slot: view.d_slot,
        d_off: view.d_base as u32,
        k: k as u32,
        ff: ff as u32,
        experts: da as u32,
        gate_kind: meta.gate_kind,
        down_kind: meta.down_kind,
        flags,
    };
    plan.args_b = if db > 0 {
        Some(oxn::MoeFfnArgs {
            x_slot: args_x_slot,
            x_off: args_x_off,
            w_slot: view.w_slot,
            w_off: view.w_base as u32,
            y_slot: view.y_slot,
            y_off: view.y_base as u32,
            d_slot: view.d_slot,
            d_off: (view.d_base + d_off_b_rel as usize) as u32,
            k: k as u32,
            ff: ff as u32,
            experts: db as u32,
            gate_kind: meta.gate_kind,
            down_kind: meta.down_kind,
            flags,
        })
    } else {
        None
    };

    Some((plan, p_sum))
}

/// Convert one token row (`k` f32s, `k % 8 == 0`) to row-major IEEE fp16 (`u16`) for W9-1
/// `OXN_MOE_F_GATHER_ROWS`, returning `false` if any element is non-finite or overflows fp16.
///
/// # Safety
/// `src` must be readable for `k` floats and `dst` must be writable for `k` `u16` elements.
pub(crate) unsafe fn pack_moe_x_rowmajor_row(src: *const f32, k: usize, dst: *mut u16) -> bool {
    if kernels_sys::glue::ENABLED && k > 0 && k.is_multiple_of(16) {
        return kernels_sys::glue::oxe_half_row(src, dst, k) != 0;
    }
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

/// Pack one 32-row fp16 HMX input tile `rt` for `OXN_OP_MOE_FFN` directly from f32 `xn` rows.
///
/// # Safety
/// `src_base` must be readable for `tok_of(m) * k .. (tok_of(m) + 1) * k` for all `m < np`.
/// `dst_x` must be writable for `(rt + 1) * (k / 32) * 1024` u16 elements.
pub(crate) unsafe fn pack_moe_x_tile(
    src_base: *const f32,
    k: usize,
    np: usize,
    rt: usize,
    tok_of: impl Fn(usize) -> usize,
    dst_x: *mut u16,
) -> bool {
    let nkt = k / 32;
    let m_base = rt * 32;
    let tile_rt = dst_x.add(rt * nkt * 1024);

    if kernels_sys::glue::ENABLED && nkt > 0 {
        let row = |m| {
            if m < np {
                src_base.add(tok_of(m) * k)
            } else {
                std::ptr::null()
            }
        };
        for p in 0..16 {
            let m = m_base + 2 * p;
            if kernels_sys::glue::oxe_half_pair(row(m), row(m + 1), tile_rt.add(p * 64), nkt) == 0 {
                return false;
            }
        }
        oxn::cache::dcache_clean(tile_rt.cast::<u8>(), nkt * 2048);
        return true;
    }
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
                for kt in 0..nkt {
                    let tp = tile_rt.add(kt * 1024 + p * 64);
                    for c in 0..4 {
                        vst2q_u16(tp.add(c * 16), uint16x8x2_t(zero, zero));
                    }
                }
                continue;
            }
            let r0 = src_base.add(tok_of(m0) * k);
            let r1 = if m1 < np {
                src_base.add(tok_of(m1) * k)
            } else {
                std::ptr::null()
            };
            if !r1.is_null() {
                for kt in 0..nkt {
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
                for kt in 0..nkt {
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
        let ok = vmaxvq_u16(bad) == 0;
        if ok {
            oxn::cache::dcache_clean(tile_rt.cast::<u8>(), nkt * 2048);
        }
        ok
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for local in 0..32 {
            let m = m_base + local;
            let src = (m < np).then(|| src_base.add(tok_of(m) * k));
            for kt in 0..nkt {
                let pair = tile_rt.add(kt * 1024 + local / 2 * 64 + local % 2);
                for c in 0..32 {
                    let h = src.map_or(0, |r| oxn::tiles::f32_to_half(*r.add(kt * 32 + c)));
                    if h & 0x7c00 == 0x7c00 {
                        return false;
                    }
                    *pair.add(c * 2) = h;
                }
            }
        }
        oxn::cache::dcache_clean(tile_rt.cast::<u8>(), nkt * 2048);
        true
    }
}

/// Unpack one 32-row fp16 HMX output tile `rt` from `OXN_OP_MOE_FFN` directly to destination f32 rows.
///
/// # Safety
/// `src_y` must be readable for `(rt + 1) * (k / 32) * 1024` u16 elements.
/// `dst_of(m)` must return a valid writable `*mut f32` of length `k` for each `m < np`.
#[cfg(test)]
pub(crate) unsafe fn unpack_moe_y_tile(
    src_y: *const u16,
    k: usize,
    np: usize,
    rt: usize,
    dst_of: impl Fn(usize) -> *mut f32,
) -> bool {
    let nkt = k / 32;
    let m_base = rt * 32;
    let tile_rt = src_y.add(rt * nkt * 1024);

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
            let d0 = dst_of(m0);
            if m1 < np {
                let d1 = dst_of(m1);
                for kt in 0..nkt {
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
                for kt in 0..nkt {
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
        let mut h0 = vec![0u16; k];
        let mut h1 = vec![0u16; k];
        for p in 0..16 {
            let m0 = m_base + 2 * p;
            if m0 >= np {
                break;
            }
            let m1 = m0 + 1;
            for kt in 0..nkt {
                let tile_p = tile_rt.add(kt * 1024 + p * 64);
                let k0 = kt * 32;
                for kk in 0..32 {
                    h0[k0 + kk] = *tile_p.add(2 * kk);
                    if m1 < np {
                        h1[k0 + kk] = *tile_p.add(2 * kk + 1);
                    }
                }
            }
            if h0.iter().any(|&h| (h & 0x7c00) == 0x7c00) {
                return false;
            }
            oxn::tiles::halfs_to_f32s(&h0, std::slice::from_raw_parts_mut(dst_of(m0), k));
            if m1 < np {
                if h1.iter().any(|&h| (h & 0x7c00) == 0x7c00) {
                    return false;
                }
                oxn::tiles::halfs_to_f32s(&h1, std::slice::from_raw_parts_mut(dst_of(m1), k));
            }
        }
        true
    }
}

/// Check whether a contiguous fp16 (`u16`) slice of `OXN_OP_MOE_FFN` output contains zero
/// NaN/Inf bit patterns (`(h & 0x7c00) != 0x7c00`). Used before mutating an already-initialized
/// fused residual buffer on waves `w >= 1` so CPU fallback remains 100% uncorrupted on fault.
///
/// # Safety
/// `src` must be readable for `len` `u16` elements.
pub(crate) unsafe fn check_moe_y_u16_finite(src: *const u16, len: usize) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{vdupq_n_u16, vld1q_u16, vmaxq_u16, vmaxvq_u16, vshlq_n_u16};
        // Discard the sign bit. Inf and all NaNs sort above every finite
        // magnitude. Independent reductions avoid a serial OR dependency.
        let mut peaks = [vdupq_n_u16(0); 4];
        let mut i = 0usize;
        while i + 32 <= len {
            for (j, peak) in peaks.iter_mut().enumerate() {
                *peak = vmaxq_u16(*peak, vshlq_n_u16::<1>(vld1q_u16(src.add(i + 8 * j))));
            }
            i += 32;
        }
        let mut peak = vmaxq_u16(vmaxq_u16(peaks[0], peaks[1]), vmaxq_u16(peaks[2], peaks[3]));
        while i + 8 <= len {
            peak = vmaxq_u16(peak, vshlq_n_u16::<1>(vld1q_u16(src.add(i))));
            i += 8;
        }
        if vmaxvq_u16(peak) >= 0xf800 {
            return false;
        }
        while i < len {
            if (*src.add(i) & 0x7c00) == 0x7c00 {
                return false;
            }
            i += 1;
        }
        true
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let s = std::slice::from_raw_parts(src, len);
        !s.iter().any(|&h| (h & 0x7c00) == 0x7c00)
    }
}

/// Unpack a single row `m` from an `OXN_OP_MOE_FFN` fp16 tiled output buffer `src_y` and either
/// initialize (`init == true`: `dst[c] = f32(y[m, c]) * weight`) or accumulate (`init == false`:
/// `dst[c] = dst[c] + f32(y[m, c]) * weight`, separate mul+add with NO FMA contraction so it is
/// 100% bit-exact with `unpack_moe_y_tile` + `m += dn[c] * w[j]`).
/// Returns `false` if any fp16 element in row `m` is NaN or Inf.
///
/// # Safety
/// - `src_y` must be readable for `((m / 32) + 1) * (k / 32) * 1024` `u16` elements (`k % 32 == 0`).
/// - For YCOL, `ycol_rows` is the total number of row tiles for this expert, all readable.
/// - `dst` must be writable (and readable when `!init`) for `k` `f32` elements.
pub(crate) unsafe fn unpack_moe_y_row_weighted(
    src_y: *const u16,
    k: usize,
    m: usize,
    ycol_rows: usize,
    weight: f32,
    init: bool,
    dst: *mut f32,
) -> bool {
    let nkt = k / 32;
    let rt = m >> 5;
    let rm = m & 31;
    let p = rm >> 1;
    let odd = rm & 1;
    let (base, stride) = if ycol_rows == 0 {
        (rt * nkt, 1)
    } else {
        let start = rt / MAX_R_PER_DESC * MAX_R_PER_DESC;
        (
            start * nkt + rt - start,
            (ycol_rows - start).min(MAX_R_PER_DESC),
        )
    };
    let tile_rt = src_y.add(base * 1024);

    if kernels_sys::glue::ENABLED && nkt > 0 {
        return kernels_sys::glue::oxe_weighted(
            tile_rt.add(p * 64),
            dst,
            nkt,
            odd,
            init as usize,
            stride * 2048,
            weight,
        ) != 0;
    }
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{
            float32x4_t, vaddq_f32, vandq_u16, vceqq_u16, vdupq_n_f32, vdupq_n_u16, vld1q_f32,
            vld2q_u16, vmaxvq_u16, vmulq_f32, vorrq_u16, vst1q_f32,
        };
        let exp_m = vdupq_n_u16(0x7c00);
        let mut bad = vdupq_n_u16(0);
        let wv = vdupq_n_f32(weight);
        let unit_w = weight.to_bits() == 1.0f32.to_bits();
        for kt in 0..nkt {
            let tp = tile_rt.add(kt * stride * 1024 + p * 64);
            let k0 = kt * 32;
            for c in 0..4 {
                let pair = vld2q_u16(tp.add(c * 16));
                let hv = if odd == 0 { pair.0 } else { pair.1 };
                bad = vorrq_u16(bad, vceqq_u16(vandq_u16(hv, exp_m), exp_m));
                let mut a0: float32x4_t;
                let mut a1: float32x4_t;
                core::arch::asm!(
                    "fcvtl  {0:v}.4s, {2:v}.4h",
                    "fcvtl2 {1:v}.4s, {2:v}.8h",
                    out(vreg) a0,
                    out(vreg) a1,
                    in(vreg) hv,
                    options(pure, nomem, nostack),
                );
                if !unit_w {
                    a0 = vmulq_f32(a0, wv);
                    a1 = vmulq_f32(a1, wv);
                }
                let off = k0 + c * 8;
                if init {
                    vst1q_f32(dst.add(off), a0);
                    vst1q_f32(dst.add(off + 4), a1);
                } else {
                    let cur0 = vld1q_f32(dst.add(off));
                    let cur1 = vld1q_f32(dst.add(off + 4));
                    vst1q_f32(dst.add(off), vaddq_f32(cur0, a0));
                    vst1q_f32(dst.add(off + 4), vaddq_f32(cur1, a1));
                }
            }
        }
        vmaxvq_u16(bad) == 0
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for kt in 0..nkt {
            let pair = tile_rt.add(kt * stride * 1024 + p * 64 + odd);
            for c in 0..32 {
                let h = *pair.add(2 * c);
                if h & 0x7c00 == 0x7c00 {
                    return false;
                }
                let value = oxn::tiles::half_to_f32(h) * weight;
                let out = dst.add(kt * 32 + c);
                *out = if init { value } else { *out + value };
            }
        }
        true
    }
}

/// Staging buffers for executing Q6_K dense FFNs (`K <= 4096`, `FF = E * FF_slice` with
/// `FF_slice <= 4096`) via `OXN_OP_MOE_FFN` (`MOE_KIND_Q6K_8X8` + `MOE_F_PER_EXPERT_WSLOT`).
#[derive(Clone, Copy)]
pub(crate) struct DenseQ6kStaging {
    pub x: oxn::Buf,
    pub y: oxn::Buf,
    pub d: oxn::Buf,
    pub max_r_tiles: usize,
}

/// Zero-copy `rpcmem` slab placement for one unique physical Q6_K dense FFN block split into
/// `e_slices` disjoint `FF_slice` experts (`[gate_s | up_s | down_s]` per slice).
#[derive(Clone)]
pub(crate) struct DenseQ6kLayer {
    /// CDSP session owning this block's weight slabs and `DenseQ6kStaging`.
    pub session: usize,
    pub ff_slice: usize,
    pub e_slices: usize,
    /// Per-slice `(w_slot, w_off)` inside the zero-copy `rpcmem` slabs on `session`.
    pub slices: Vec<(u32, u32)>,
}

/// Compute `(e_slices, ff_slice)` for running a Q6_K dense FFN (`K`, `FF`) through
/// `OXN_OP_MOE_FFN` (`MOE_KIND_Q6K_8X8`): finds the smallest `e_slices` in `1..=8` with
/// `FF = e_slices * ff_slice`, `ff_slice % 256 == 0`, `ff_slice <= 4096`.
/// For Nanbeige4.3-3B (`K = 3072, FF = 10752`), returns `Some((3, 3584))`.
#[expect(clippy::manual_is_multiple_of)]
pub(crate) fn dense_q6k_slice_plan(k: usize, ff: usize) -> Option<(usize, usize)> {
    if k == 0 || k % 256 != 0 || k > 4096 || ff == 0 || ff % 256 != 0 {
        return None;
    }
    for e in 1..=8usize {
        if ff % e == 0 {
            let ff_slice = ff / e;
            if ff_slice > 0 && ff_slice % 256 == 0 && ff_slice <= 4096 {
                return Some((e, ff_slice));
            }
        }
    }
    None
}

/// Copy slice `s` (`0..e_slices`) of a CPU `Layout::Packed(QType::Q6K)` dense FFN
/// (`wg [FF, K]`, `wu [FF, K]`, `wd [K, FF]`) into `[gate_s | up_s | down_s]` at `dst`.
///
/// # Safety
/// `dst` must be writable for `2 * gate_mat_bytes + down_mat_bytes` bytes.
#[expect(clippy::too_many_arguments)]
unsafe fn copy_dense_q6k_slice(
    dst: *mut u8,
    wg: WeightRef,
    wu: WeightRef,
    wd: WeightRef,
    k: usize,
    ff: usize,
    ff_slice: usize,
    s: usize,
) {
    const Q6K_BLK_8X8_BYTES: usize = 1680;
    let gate_mat_bytes = oxn::moe_matrix_bytes(oxn::MOE_KIND_Q6K_8X8, ff_slice as u32, k as u32);
    let nb_full = ff / 256;
    let nb_slice = ff_slice / 256;
    let slice_row_bytes = nb_slice * Q6K_BLK_8X8_BYTES;
    let full_row_bytes = nb_full * Q6K_BLK_8X8_BYTES;
    // `wg` and `wu` are row-sliced into `e_slices` contiguous blocks of `ff_slice` rows.
    std::ptr::copy_nonoverlapping(
        (wg.ptr as *const u8).add(s * gate_mat_bytes),
        dst,
        gate_mat_bytes,
    );
    std::ptr::copy_nonoverlapping(
        (wu.ptr as *const u8).add(s * gate_mat_bytes),
        dst.add(gate_mat_bytes),
        gate_mat_bytes,
    );
    // `wd` is column-sliced across `K / 8` 8-row groups (taking `nb_slice` superblocks per group).
    let wd_dst = dst.add(2 * gate_mat_bytes);
    let wd_src = wd.ptr as *const u8;
    let n_groups = k / 8;
    for g in 0..n_groups {
        std::ptr::copy_nonoverlapping(
            wd_src.add(g * full_row_bytes + s * slice_row_bytes),
            wd_dst.add(g * slice_row_bytes),
            slice_row_bytes,
        );
    }
    oxn::cache::dcache_clean(dst, 2 * gate_mat_bytes + n_groups * slice_row_bytes);
}

/// Unpack one 32-row fp16 HMX tile `rt` summed across `e_slices` `OXN_OP_MOE_FFN` outputs plus
/// residual `add_base`, storing directly to `dst_base` with finiteness checking.
///
/// # Safety
/// - `src_y_base` must be readable for `e_slices * y_slice_u16` u16 elements.
/// - `add_base` and `dst_base` must be valid for `np * k` f32 elements and must not alias.
#[expect(clippy::too_many_arguments)]
pub(crate) unsafe fn unpack_moe_y_tile_sum_add(
    src_y_base: *const u16,
    y_slice_u16: usize,
    e_slices: usize,
    k: usize,
    np: usize,
    rt: usize,
    add_base: *const f32,
    dst_base: *mut f32,
) -> bool {
    let nkt = k / 32;
    let m_base = rt * 32;
    let tile_off = rt * nkt * 1024;
    let tile_bytes = nkt * 2048;
    for s in 0..e_slices {
        oxn::cache::dcache_clean_invalidate_nodsb(
            src_y_base.add(s * y_slice_u16 + tile_off).cast::<u8>(),
            tile_bytes,
        );
    }
    oxn::cache::dcache_dsb();

    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{
            float32x4_t, vaddq_f32, vandq_u16, vceqq_u16, vdupq_n_u16, vld1q_f32, vld2q_u16,
            vmaxvq_u16, vorrq_u16, vst1q_f32,
        };
        let exp_m = vdupq_n_u16(0x7c00);
        let mut bad = vdupq_n_u16(0);
        for p in 0..16 {
            let m0 = m_base + 2 * p;
            if m0 >= np {
                break;
            }
            let m1 = m0 + 1;
            let a0_ptr = add_base.add(m0 * k);
            let d0_ptr = dst_base.add(m0 * k);
            if m1 < np {
                let a1_ptr = add_base.add(m1 * k);
                let d1_ptr = dst_base.add(m1 * k);
                for kt in 0..nkt {
                    let k0 = kt * 32;
                    let tp_off = tile_off + kt * 1024 + p * 64;
                    for c in 0..4 {
                        let off = k0 + c * 8;
                        let mut acc00 = vld1q_f32(a0_ptr.add(off));
                        let mut acc01 = vld1q_f32(a0_ptr.add(off + 4));
                        let mut acc10 = vld1q_f32(a1_ptr.add(off));
                        let mut acc11 = vld1q_f32(a1_ptr.add(off + 4));
                        for s in 0..e_slices {
                            let tp = src_y_base.add(s * y_slice_u16 + tp_off + c * 16);
                            let pair = vld2q_u16(tp);
                            bad = vorrq_u16(bad, vceqq_u16(vandq_u16(pair.0, exp_m), exp_m));
                            bad = vorrq_u16(bad, vceqq_u16(vandq_u16(pair.1, exp_m), exp_m));
                            let f00: float32x4_t;
                            let f01: float32x4_t;
                            let f10: float32x4_t;
                            let f11: float32x4_t;
                            core::arch::asm!(
                                "fcvtl  {0:v}.4s, {4:v}.4h",
                                "fcvtl2 {1:v}.4s, {4:v}.8h",
                                "fcvtl  {2:v}.4s, {5:v}.4h",
                                "fcvtl2 {3:v}.4s, {5:v}.8h",
                                out(vreg) f00,
                                out(vreg) f01,
                                out(vreg) f10,
                                out(vreg) f11,
                                in(vreg) pair.0,
                                in(vreg) pair.1,
                                options(pure, nomem, nostack),
                            );
                            acc00 = vaddq_f32(acc00, f00);
                            acc01 = vaddq_f32(acc01, f01);
                            acc10 = vaddq_f32(acc10, f10);
                            acc11 = vaddq_f32(acc11, f11);
                        }
                        vst1q_f32(d0_ptr.add(off), acc00);
                        vst1q_f32(d0_ptr.add(off + 4), acc01);
                        vst1q_f32(d1_ptr.add(off), acc10);
                        vst1q_f32(d1_ptr.add(off + 4), acc11);
                    }
                }
            } else {
                for kt in 0..nkt {
                    let k0 = kt * 32;
                    let tp_off = tile_off + kt * 1024 + p * 64;
                    for c in 0..4 {
                        let off = k0 + c * 8;
                        let mut acc00 = vld1q_f32(a0_ptr.add(off));
                        let mut acc01 = vld1q_f32(a0_ptr.add(off + 4));
                        for s in 0..e_slices {
                            let tp = src_y_base.add(s * y_slice_u16 + tp_off + c * 16);
                            let pair = vld2q_u16(tp);
                            bad = vorrq_u16(bad, vceqq_u16(vandq_u16(pair.0, exp_m), exp_m));
                            let f00: float32x4_t;
                            let f01: float32x4_t;
                            core::arch::asm!(
                                "fcvtl  {0:v}.4s, {2:v}.4h",
                                "fcvtl2 {1:v}.4s, {2:v}.8h",
                                out(vreg) f00,
                                out(vreg) f01,
                                in(vreg) pair.0,
                                options(pure, nomem, nostack),
                            );
                            acc00 = vaddq_f32(acc00, f00);
                            acc01 = vaddq_f32(acc01, f01);
                        }
                        vst1q_f32(d0_ptr.add(off), acc00);
                        vst1q_f32(d0_ptr.add(off + 4), acc01);
                    }
                }
            }
        }
        vmaxvq_u16(bad) == 0
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut h0 = vec![0u16; k];
        let mut h1 = vec![0u16; k];
        let mut f0 = vec![0f32; k];
        let mut f1 = vec![0f32; k];
        for p in 0..16 {
            let m0 = m_base + 2 * p;
            if m0 >= np {
                break;
            }
            let m1 = m0 + 1;
            let d0 = std::slice::from_raw_parts_mut(dst_base.add(m0 * k), k);
            let a0 = std::slice::from_raw_parts(add_base.add(m0 * k), k);
            d0.copy_from_slice(a0);
            if m1 < np {
                let d1 = std::slice::from_raw_parts_mut(dst_base.add(m1 * k), k);
                let a1 = std::slice::from_raw_parts(add_base.add(m1 * k), k);
                d1.copy_from_slice(a1);
            }
            for s in 0..e_slices {
                let tile_rt = src_y_base.add(s * y_slice_u16 + tile_off);
                for kt in 0..nkt {
                    let tile_p = tile_rt.add(kt * 1024 + p * 64);
                    let k0 = kt * 32;
                    for kk in 0..32 {
                        h0[k0 + kk] = *tile_p.add(2 * kk);
                        if m1 < np {
                            h1[k0 + kk] = *tile_p.add(2 * kk + 1);
                        }
                    }
                }
                if h0.iter().any(|&h| (h & 0x7c00) == 0x7c00) {
                    return false;
                }
                oxn::tiles::halfs_to_f32s(&h0, &mut f0);
                for i in 0..k {
                    d0[i] += f0[i];
                }
                if m1 < np {
                    if h1.iter().any(|&h| (h & 0x7c00) == 0x7c00) {
                        return false;
                    }
                    oxn::tiles::halfs_to_f32s(&h1, &mut f1);
                    let d1 = std::slice::from_raw_parts_mut(dst_base.add(m1 * k), k);
                    for i in 0..k {
                        d1[i] += f1[i];
                    }
                }
            }
        }
        true
    }
}

/// Fused NEON `dst[i] = src[i] + add[i]` over `len` floats.
#[inline]
unsafe fn add_f32_slice(src: *const f32, add: *const f32, dst: *mut f32, len: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{vaddq_f32, vld1q_f32, vst1q_f32};
        let mut i = 0usize;
        while i + 4 <= len {
            let a = vld1q_f32(src.add(i));
            let b = vld1q_f32(add.add(i));
            vst1q_f32(dst.add(i), vaddq_f32(a, b));
            i += 4;
        }
        while i < len {
            *dst.add(i) = *src.add(i) + *add.add(i);
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for i in 0..len {
            *dst.add(i) = *src.add(i) + *add.add(i);
        }
    }
}

/// Largest multiple of 32 dividing `k` and `<= kc_max` (mirrors `oxn::linear::NpuCtx::kc_for`).
#[expect(clippy::manual_is_multiple_of)]
fn kc_for_limit(k: usize, kc_max: usize) -> usize {
    if kc_max == 0 {
        return k;
    }
    let mut kc = (kc_max.min(k) / 32) * 32;
    while kc > 32 && k % kc != 0 {
        kc -= 32;
    }
    kc
}

/// Choose load-time `NpuConfig::kc_max` for dense `OXN_OP_GEMM` linears.
///
/// When a non-W8A8 model has large-K dense projections (`K > 4096`, e.g. Nanbeige4.3-3B
/// `ffn_down` `K = 10752 = 3 * 3584` and `attn_output` `K = 6144 = 2 * 3072`), leaving
/// `kc_max = 0` collapses VTCM `R` to 3 and re-streams weights 6x–11x per prefill chunk.
/// Choosing `kc_max = 4096` splits only `K > 4096` into 2–4 clean 256-aligned K-chunks
/// (`3584` for `10752`, `3072` for `6144`) so `oxn_gemm.c` runs at `C = 4, R = 16, n_rb = 1`
/// (1x weight stream) inside a single `OXN_OP_BATCH` ioctl, while leaving all `K <= 4096`
/// linears unsplit (`kc == K`). Returns `0` when `w8a8_active` (W8A8 already K-tiles
/// internally in FP32 by `k_blk = 512`) or when no dense linear has `K > 4096`.
#[expect(clippy::manual_is_multiple_of)]
fn pick_dense_kc_max(plan: &Plan, ws: &WeightStore, w8a8_active: bool) -> usize {
    if w8a8_active {
        return 0;
    }
    const KC_LIMIT: usize = 4096;
    const MAX_CHUNKS: usize = 4;

    let mut dense_shapes: Vec<(usize, bool)> = Vec::new();
    let mut push_tid = |id: Tid| {
        let w = ws.get(id);
        if w.n_expert == 1 && !w.is_f32() && w.k > 0 {
            dense_shapes.push((w.k, native_dense_fmt(w.layout).is_some()));
        }
    };
    for l in &plan.layers {
        match l.mixer {
            Mixer::Recurrent { qkv, z, out, .. } => {
                push_tid(qkv);
                push_tid(z);
                push_tid(out);
            }
            Mixer::Attention {
                q, k, v, gate, out, ..
            } => {
                push_tid(q);
                push_tid(k);
                push_tid(v);
                if let Some(g_id) = gate {
                    push_tid(g_id);
                }
                push_tid(out);
            }
        }
        match &l.ffn {
            Ffn::Moe(m) => {
                if plan.desc.ff_shexp == 0 {
                    continue;
                }
                push_tid(m.gate_shexp);
                push_tid(m.up_shexp);
                push_tid(m.down_shexp);
            }
            Ffn::Dense(f) => {
                push_tid(f.gate);
                push_tid(f.up);
                push_tid(f.down);
            }
        }
    }

    if !dense_shapes.iter().any(|&(k, _)| k > KC_LIMIT) {
        return 0;
    }
    let ok = dense_shapes.iter().all(|&(k, is_native)| {
        let kc = kc_for_limit(k, KC_LIMIT);
        kc > 0
            && k % kc == 0
            && (k / kc) <= MAX_CHUNKS
            && (!is_native || k % 256 != 0 || kc % 256 == 0)
    });
    if ok {
        KC_LIMIT
    } else {
        0
    }
}

/// Map a repacked CPU `Layout` to a native dense quantized `DenseWFmt` (`Q4_K`/`Q5_K`/`Q6_K`)
/// for Wave 5 `OXN_OP_GEMM` (`CAP_GEMM_NATIVE_QUANT`).
#[inline]
fn native_dense_fmt(layout: Layout) -> Option<oxn::wfmt::DenseWFmt> {
    match layout {
        Layout::Packed(QType::Q4K) => Some(oxn::wfmt::DenseWFmt::Q4K),
        Layout::Packed(QType::Q5K) => Some(oxn::wfmt::DenseWFmt::Q5K),
        Layout::Packed(QType::Q6K) => Some(oxn::wfmt::DenseWFmt::Q6K),
        _ => None,
    }
}

/// Mirror `oxn::linear::pick_c_dense` so `OXN_OP_BATCH` GEMM commands choose the same VTCM-optimal
/// column tile width `C in {4, 2, 1}` as `NpuCtx::run`.
fn pick_c_dense_batch(
    vtcm: usize,
    t_pad: usize,
    kc: usize,
    o: usize,
    fmt: oxn::wfmt::DenseWFmt,
) -> u32 {
    let pick_pass = |q_pipe: bool| -> u32 {
        let (nrt, nkt, not) = (t_pad / 32, kc / 32, o / 32);
        let tk = nkt * 2048;
        let budget = vtcm.saturating_sub(4096);
        if nrt == 0 || budget == 0 {
            return 0;
        }
        let mut best = (usize::MAX, 0u32);
        for c in [4usize, 2, 1] {
            let c = c.min(not.max(1));
            let fixed = match fmt {
                oxn::wfmt::DenseWFmt::Fp16 => 2 * c * tk,
                oxn::wfmt::DenseWFmt::W8A8 { .. } => return 0,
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
                best = (passes, c as u32);
            }
        }
        best.1
    };
    let c = pick_pass(true);
    if c != 0 || fmt == oxn::wfmt::DenseWFmt::Fp16 || fmt.is_w8a8() {
        c
    } else {
        pick_pass(false)
    }
}

/// Output produced by either a single `ctx.run` or a multi-op `OXN_OP_BATCH` invocation.
#[derive(Clone)]
enum BatchOut {
    Single(NpuOut),
    Batched {
        /// Base pointer to the session's shared `out` staging buffer.
        base: *const u8,
        /// Per-linear `(byte_offset_in_out, OutLayout)` in submission order.
        entries: Vec<(usize, oxn::tiles::OutLayout)>,
    },
    /// Standalone Wave 10 `OXN_OP_ATTN` row-major FP16 `[nq, hq * D]` output in `sess.out`.
    AttnF16 {
        ptr: *const u16,
        nq: usize,
        att_w: usize,
    },
}
unsafe impl Send for BatchOut {}
unsafe impl Sync for BatchOut {}

impl BatchOut {
    // SAFETY: caller retains exclusive use of the completed session's output
    // until all live rows have been read. Never expose padded rows.
    unsafe fn read_verify(&self, idx: usize, width: usize, dst: &mut [f32], tiles: bool) -> bool {
        if matches!(self, Self::AttnF16 { .. }) || width == 0 || !dst.len().is_multiple_of(width) {
            return false;
        }
        let mut start = 0;
        if tiles {
            let mut full = dst.chunks_exact_mut(32 * width);
            for (rt, block) in full.by_ref().enumerate() {
                let ok = match self {
                    Self::Single(no) => no.tile_rows_checked(rt, 0, width, block),
                    _ => {
                        let (ptr, lay) = self.entry_ptr_lay(idx).unwrap();
                        oxn::tiles::read_out_tile_rows_checked(ptr, &lay, rt, 0, width, block)
                    }
                };
                if !ok {
                    return false;
                }
                start += 32;
            }
        }
        for (i, row) in dst[start * width..].chunks_exact_mut(width).enumerate() {
            let ok = match self {
                Self::Single(no) => no.row_checked(start + i, 0, row),
                _ => {
                    let (ptr, lay) = self.entry_ptr_lay(idx).unwrap();
                    oxn::tiles::read_out_row_checked(ptr, &lay, start + i, 0, row)
                }
            };
            if !ok {
                return false;
            }
        }
        true
    }

    #[inline]
    fn entry_ptr_lay(&self, idx: usize) -> Option<(*const u16, oxn::tiles::OutLayout)> {
        match self {
            BatchOut::Single(_) | BatchOut::AttnF16 { .. } => {
                let _ = idx;
                None
            }
            BatchOut::Batched { base, entries } => entries
                .get(idx)
                .map(|&(off, lay)| (unsafe { base.add(off) as *const u16 }, lay)),
        }
    }
}

/// Execute 1..=N same-session dense linears sharing activation `x` in a SINGLE `OXN_OP_BATCH`
/// FastRPC ioctl + DSP resource lock, writing their `GF_YCOL` outputs contiguously into `out_buf`.
fn execute_batch_gemms<'a>(
    ctx: &NpuCtx,
    vtcm_bytes: usize,
    out_buf: oxn::Buf,
    cmd_buf: oxn::Buf,
    lins: impl ExactSizeIterator<Item = &'a NpuLinear>,
    x: &NpuAct,
) -> Result<BatchOut, String> {
    if lins.len() == 0 {
        return Err("npu batch: empty linear list".into());
    }
    let session = x.session;
    let col_bytes = (x.lay.t_pad / 32) * oxn::tiles::TILE_BYTES;
    let mut cmds: Vec<oxn::BatchCmd> = Vec::new();
    let mut entries: Vec<(usize, oxn::tiles::OutLayout)> = Vec::with_capacity(lins.len());
    let mut y_cur = 0usize;

    for lin in lins {
        if lin.session != session {
            return Err(format!(
                "npu batch: linear '{}' session {} != act session {}",
                lin.name, lin.session, session
            ));
        }
        if lin.k != x.lay.k || lin.kc != x.lay.kc {
            return Err(format!(
                "npu batch: linear '{}' shape k={} kc={} != act k={} kc={}",
                lin.name, lin.k, lin.kc, x.lay.k, x.lay.kc
            ));
        }
        let nchunks = lin.k / lin.kc;
        let lay = oxn::tiles::OutLayout {
            t_pad: x.lay.t_pad,
            o: lin.o,
            nchunks,
            ycol: true,
        };
        let y_off = y_cur.div_ceil(128) * 128;
        let y_end = y_off
            .checked_add(lay.bytes())
            .ok_or("npu batch: output offset overflow")?;
        if y_end > out_buf.len {
            return Err(format!(
                "npu batch: combined output {} B exceeds {} B buffer",
                y_end, out_buf.len
            ));
        }
        match lin.dense_fmt() {
            oxn::wfmt::DenseWFmt::W8A8 {
                k_blk,
                fwht64,
                two_pass,
            } => {
                let mut flags = oxn::W8A8_F_YCOL | oxn::W8A8_F_X_TILES;
                if fwht64 {
                    flags |= oxn::W8A8_F_FWHT64;
                }
                if two_pass {
                    flags |= oxn::W8A8_F_2PASS;
                }
                for b in &lin.blobs {
                    let c = b.chunk as usize;
                    cmds.push(oxn::BatchCmd::gemm_w8a8(&oxn::GemmW8a8Args {
                        x_slot: x.slot,
                        x_off: x.buf_off + (c * x.lay.chunk_bytes()) as u32,
                        w_slot: b.slot,
                        w_off: b.off,
                        y_slot: out_buf.slot,
                        y_off: (y_off + c * lay.chunk_bytes() + b.ot0 as usize * col_bytes) as u32,
                        t: x.lay.t_pad as u32,
                        k: lin.kc as u32,
                        o: 32 * b.nt,
                        k_blk,
                        flags,
                        shift_plus_1: 0,
                        vtcm_cap: 0,
                    }));
                }
            }
            fmt => {
                let flags = fmt.gemm_flag() | oxn::GF_YCOL;
                for b in &lin.blobs {
                    let c = b.chunk as usize;
                    cmds.push(oxn::BatchCmd::gemm(&oxn::GemmArgs {
                        x_slot: x.slot,
                        x_off: x.buf_off + (c * x.lay.chunk_bytes()) as u32,
                        w_slot: b.slot,
                        w_off: b.off,
                        y_slot: out_buf.slot,
                        y_off: (y_off + c * lay.chunk_bytes() + b.ot0 as usize * col_bytes) as u32,
                        t: x.lay.t_pad as u32,
                        k: lin.kc as u32,
                        o: 32 * b.nt,
                        flags,
                        r: 0,
                        c: pick_c_dense_batch(
                            vtcm_bytes,
                            x.lay.t_pad,
                            lin.kc,
                            32 * b.nt as usize,
                            fmt,
                        ),
                    }));
                }
            }
        }
        entries.push((y_off, lay));
        y_cur = y_end;
    }

    if cmds.len() > ctx.batch_limit() || std::mem::size_of_val(cmds.as_slice()) > cmd_buf.len {
        return Err("npu batch: command list exceeds mapped capacity".into());
    }
    // Publish the list under the same session lock as FFN and routed waves.
    ctx.run_batch_cmds(session, &cmds)?;
    Ok(BatchOut::Batched {
        base: out_buf.ptr as *const u8,
        entries,
    })
}

/// Reusable host scratch for synchronous pure-dense Hexagon HMX speculative verify (`T = 6..16`).
#[derive(Default)]
struct VerifyScratch {
    ok: bool,
    kv_done: bool,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    x: Vec<f32>,
    ffn_g: Vec<f32>,
    ffn_h: Vec<f32>,
    logits: Vec<f32>,
}

#[derive(Default)]
struct PackSlot {
    ok: bool,
    lins: Vec<NpuLinear>,
    act: Option<NpuAct>,
    /// Optional intermediate `[T, down.k]` activation view in `sess.out` for W9-3 `run_swiglu_and_down`.
    mid_act: Option<NpuAct>,
    n: usize,
    o_a: usize,
    o_b: usize,
    swiglu_interleaved: bool,
}

#[derive(Clone, Copy, Default)]
struct InFlightMeta {
    n: usize,
    o: usize,
    o_a: usize,
    o_b: usize,
    flops: u64,
    was_batch: bool,
    swiglu_interleaved: bool,
}

#[derive(Default)]
struct UnpackSlot {
    ok: bool,
    out: Option<BatchOut>,
    n: usize,
    o: usize,
    o_a: usize,
    o_b: usize,
    flops: u64,
    was_batch: bool,
    swiglu_interleaved: bool,
}

enum DenseJob {
    Gemms(Vec<NpuLinear>, NpuAct),
    SwigluDown {
        gate_up: NpuLinear,
        down: NpuLinear,
        act: NpuAct,
        mid_act: NpuAct,
    },
    /// Wave 10 standalone `OXN_OP_ATTN = 19` returning row-major FP16 `[nq, hq * D]` in `sess.out`.
    Attn {
        session: usize,
        params: oxn::AttnParams,
        out_ptr: *const u16,
        nq: usize,
        att_w: usize,
    },
    /// Wave 10 single-ioctl `OXN_OP_BATCH`: `Attn(OUT_HMX_TILES) -> out_proj` with zero DRAM writeback!
    AttnOutProj {
        params: oxn::AttnParams,
        out_proj: NpuLinear,
        mid_act: NpuAct,
    },
}
unsafe impl Send for DenseJob {}

#[derive(Default)]
struct AsyncSlot {
    dense_job: Option<DenseJob>,
    dense_in_flight: bool,
    dense_result: Option<Result<BatchOut, String>>,
    moe_queue: VecDeque<MoeDispatch>,
    moe_in_flight: usize,
    moe_results: VecDeque<MoeCompletion>,
    shutdown: bool,
}

/// Check that `(gate_up, down)` satisfy every `NpuCtx::run_swiglu_and_down` shape/session/blob rule.
fn swiglu_down_blobs_ok(gate_up: &NpuLinear, down: &NpuLinear, limit: usize) -> bool {
    if gate_up.session != down.session
        || gate_up.k != gate_up.kc
        || gate_up.o != 2 * down.k
        || gate_up.o == 0
        || !gate_up.o.is_multiple_of(64)
        || down.kc == 0
        || !down.k.is_multiple_of(down.kc)
    {
        return false;
    }
    let nchunks = down.k / down.kc;
    if nchunks + down.blobs.len() > limit {
        return false;
    }
    let chunk_nt = ((2 * down.kc) / 32) as u32;
    let is_w8a8 = gate_up.dense_fmt().is_w8a8();
    for c in 0..nchunks {
        let ot_start = (c as u32) * chunk_nt;
        let ot_end = ot_start + chunk_nt;
        let ok = if is_w8a8 {
            // W8A8 records are K-block-outer (`[K/k_blk][b.nt]`), so each down K-chunk must match
            // an exact W8A8 blob boundary.
            gate_up
                .blobs
                .iter()
                .any(|b| b.chunk == 0 && b.ot0 == ot_start && b.nt == chunk_nt)
        } else {
            gate_up
                .blobs
                .iter()
                .any(|b| b.chunk == 0 && b.ot0 <= ot_start && b.ot0 + b.nt >= ot_end)
        };
        if !ok {
            return false;
        }
    }
    true
}

fn w8a8_weights_fmt(cfg: oxn::wfmt::W8a8Config, fused_swiglu: bool) -> String {
    let pass = if cfg.two_pass { "2p" } else { "3p" };
    let rot = if cfg.fwht64 { "" } else { "-nofwht" };
    // Separate persisted KV from the previous Q15 sigmoid approximation.
    let sw = if fused_swiglu { "-swiglu-v2" } else { "" };
    format!("w8a8-{pass}{rot}{sw}")
}

/// Pick the largest valid Wave 11B W8A8 `k_blk` dividing both `k` and `kc` whose VTCM footprint
/// fits `vtcm_bytes`.
/// - 3-pass (`!cfg.two_pass`): caps `k_blk <= 512` (`512 * 127 * 127 = 8,258,048 < 2^23`) so
///   signed 24-bit HMX readouts are mathematically wrap-proof on correlated rows.
/// - 2-pass with FWHT64 caps automatic selection at 1536, the largest verified fast
///   block on v73 (8 MiB VTCM). 2048 hit an 8.2x UDMA wait cliff. At 1792 a raw
///   64-row FP16 slab takes 224 KiB vs 192 KiB at 1536 (two buffers). Both fit,
///   but 1792 has no verified UDMA timing.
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
    } else if !cfg.two_pass {
        &[cfg.k_blk.min(oxn::hmx_cert::SIGNED_K_MAX)]
    } else {
        &[cfg.k_blk.min(1536)]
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

/// Minimum VTCM bytes required by `OXN_GF_SWIGLU` (mirrors `oxn_gemm_vtcm_min_flags` in `oxn_check.h`).
#[inline]
const fn swiglu_gemm_vtcm_min(k: usize) -> usize {
    let nkt = k / 32;
    4096 + 2048 * nkt + 2 * 2 * 2048 * nkt + 2 * 2 * 2048
}

struct Inner {
    output: Vec<f32>,
    audit: HashMap<usize, AuditRows>,
    stats: Stats,
}

pub(crate) struct Prefill {
    /// Stage both descriptor tables before ringing the doorbell on full-pass sessions.
    pub(crate) resident_moe: bool,
    pub(crate) unsplit_moe: bool,
    early_stream: bool,
    pub(crate) copy_verify: bool,
    pub(crate) fully_resident_w4a8_moe: bool,
    /// Schedule selection is immutable across workers. Native strict keeps
    /// its original split because changing attention changes greedy IDs.
    pub(crate) minicpm5_w4a8: bool,
    pub(crate) triple_moe: bool,
    cfg: Config,
    ctx: Arc<NpuCtx>,
    pd_usage: Arc<PdUsage>,
    vtcm_bytes: usize,
    /// Per-session 4 KiB command-list buffer for `OXN_OP_BATCH` (`None` if unsupported/skipped).
    cmd_bufs: Arc<Vec<Option<oxn::Buf>>>,
    /// True when the loaded backend advertises Wave 10 `OXN_CAP_ATTN` (`OXN_OP_ATTN = 19`).
    attn_supported: bool,
    /// True when the loaded backend advertises Wave 10B `OXN_CAP_ATTN_V2` (`ATTN_F_KV_Q8`, `D=256`, `Bk=256`).
    attn_v2_supported: bool,
    /// Captured `OXE_NPU_ATTN` policy at prepare time (consistent across all worker threads, zero env lookups in hot loop).
    attn_mode: NpuAttnMode,
    /// Captured `OXE_NPU_ATTN_HYBRID_GPU_PERMILLE` override at prepare time.
    attn_hybrid_gpu_permille: Option<usize>,
    /// Captured `OXE_NPU_ATTN_HYBRID_UA_GPU_PERMILLE` override at prepare time.
    attn_hybrid_ua_gpu_permille: Option<usize>,
    /// Captured `OXE_NPU_ATTN_HYBRID_CPU_PERMILLE` override at prepare time (3-way dense FFN CPU middle slice).
    attn_hybrid_cpu_permille: Option<usize>,
    /// Per-session compact shared `attn_kv` staging slot for `K` and `V` (`[hkv, kv_stride_tok, D]`).
    /// `Q` (+ optional `Gate`) reuses `act[0]`/`act[1]`, and `O` reuses `sess.out`, keeping the
    /// FastRPC slot overhead to at most 1 slot per session!
    attn_kv_bufs: Vec<Option<oxn::Buf>>,
    /// Count of Wave 10 `OXN_OP_ATTN` calls executed (standalone or chained with `out_proj`).
    attn_calls: AtomicU64,
    /// Count of Wave 10B `ATTN_F_KV_Q8` zero-dequant calls executed.
    attn_kv_q8_calls: AtomicU64,
    // Keys are the immutable CPU WeightRef bases, not pointers into original GGUF.
    linears: HashMap<usize, NpuLinear>,
    // Keys are `(w_a.ptr, w_b.ptr)` for fused dense pairs (`attn_q+gate`, `ffn_gate+up`).
    fused_linears: HashMap<(usize, usize), FusedLinear>,
    /// Weight pointer of placed `lm_head` (`plan.output`), excluded from per-layer DualPipe
    /// staging checks (`lm_head` never runs inside `pf_layer_dual`).
    lm_head_ptr: Option<usize>,
    cpu_f32: Option<crate::cpu_recurrent::Rows>,
    /// Per-session coalesced `MoeStaging` (`len == ns`; `moe[s]` serves MoE layers assigned to
    /// CDSP session `s` via `placement` so dense + attention + MoE never bounce across PDs!).
    moe: Vec<Option<MoeStaging>>,
    /// The same physical block placement used when allocating the slabs.
    placement: Placement,
    moe_slab_supported: bool,
    /// True when backend supports W9-1 `OXN_MOE_F_GATHER_ROWS` DSP-side row gather.
    moe_gather_rows_supported: bool,
    /// True when backend supports W9-3 `OXN_GF_SWIGLU` + `OXN_OP_BATCH` (`run_swiglu_and_down`).
    swiglu_supported: bool,
    /// Per-layer MoE metadata (`None` for dense layers or unsupported quant layers).
    moe_layers: Vec<Option<MoeLayerMeta>>,
    /// Pre-packed host RAM bank for Wave 12 `W4A8` MoE (`None` when `OXN_W4A8_MOE=off`, or
    /// skipped on multi-PD when `>= 95%` of W4A8 experts reside permanently zero-copy in `rpcmem`).
    w4a8_host_bank: Option<W4a8HostBank>,
    /// Per-layer dynamic hot-expert cache (`None` if hot tier not allocated for that layer).
    hot_caches: Vec<Option<UnsafeCell<LayerHotCache>>>,
    /// Per-session single-copy layer-shared expert staging cache (`1 × <=128` slots per session
    /// when a session cannot fit 100% of its experts in hot slabs; `None` when 100% resident).
    layer_windows: Vec<Option<UnsafeCell<LayerWindowCache>>>,
    /// Per-session staging + zero-copy Q6_K dense FFN slabs (`OXN_OP_MOE_FFN`, e.g. Nanbeige4.3-3B).
    dense_q6k_staging: Vec<Option<DenseQ6kStaging>>,
    dense_q6k_layers: HashMap<(usize, usize, usize), DenseQ6kLayer>,
    dense_q6k_err: AtomicBool,
    w8a8_active: bool,
    /// Reusable host scratch for synchronous pure-dense speculative verify (`tid == 0` writes
    /// before barrier; all threads read after barrier).
    verify_scratch: UnsafeCell<VerifyScratch>,
    verify_tiles: bool,
    pub(crate) batch_cpu_qkv: bool,
    /// Cooperative dense pack slots for `act[0]` and `act[1]` (written only by `tid == 0` before barrier).
    pack_slots: [UnsafeCell<PackSlot>; 2],
    pack_errs: [AtomicBool; 2],
    /// Cache-line padded dynamic tile-stealing counters for `pack_active_slice` (`act[0]` / `act[1]`).
    pack_tile_ctr: [sched::Padded<AtomicUsize>; 2],
    /// Cooperative dense unpack slot (written only by `tid == 0` before barrier).
    unpack_slot: UnsafeCell<UnpackSlot>,
    unpack_err: AtomicBool,
    /// Cache-line padded dynamic tile-stealing counter for `unpack_active_single` / `unpack_active_fused`.
    unpack_tile_ctr: sched::Padded<AtomicUsize>,
    /// In-flight dense job metadata for `wait_dense_begin_unpack`.
    in_flight_meta: UnsafeCell<InFlightMeta>,
    /// Dedicated background `npu-rpc` thread state.
    async_slot: Arc<Mutex<AsyncSlot>>,
    async_cv: Arc<Condvar>,
    async_thread: Option<std::thread::JoinHandle<()>>,
    /// Sticky fault latch (mirrors `inner.stats.first_error.is_some()` for lock-free checks).
    failed: AtomicBool,
    calls: AtomicU64,
    rows: AtomicU64,
    gemm_flops: AtomicU64,
    moe_calls: AtomicU64,
    moe_experts: AtomicU64,
    moe_cpu_retries: AtomicU64,
    moe_zero_copy_experts: AtomicU64,
    batch_calls: AtomicU64,
    verify_calls: AtomicU64,
    shared_active: AtomicBool,
    experts_during_shared: AtomicU64,
    inner: Mutex<Inner>,
}

// SAFETY: `pack_slots`, `unpack_slot`, `in_flight_meta`, and `hot_caches` are mutated solely by
// `tid == 0` between team barriers (`ctx.barrier()`), and read by all workers only after a matching
// barrier. All cross-thread atomics and `async_slot` use explicit synchronization.
unsafe impl Send for Prefill {}
unsafe impl Sync for Prefill {}

impl Drop for Prefill {
    fn drop(&mut self) {
        {
            let mut s = self.async_slot.lock().unwrap_or_else(|e| e.into_inner());
            s.shutdown = true;
            self.async_cv.notify_all();
        }
        if let Some(h) = self.async_thread.take() {
            let _ = h.join();
        }
        self.stop_prefill_stream();
        let _ = self.ctx.release_resmode();
    }
}

pub(crate) struct SharedOverlap<'a> {
    p: &'a Prefill,
    start: Instant,
}
impl Drop for SharedOverlap<'_> {
    fn drop(&mut self) {
        self.p.shared_active.store(false, Ordering::Release);
        let mut g = self.p.inner.lock().unwrap_or_else(|e| e.into_inner());
        g.stats.shared_chain_units += 1;
        g.stats.shared_chain_s += self.start.elapsed().as_secs_f64();
    }
}

/// Read `OXE_NPU_MOE` env kill-switch (`"0"` disables MoE offload on NPU; default enabled).
fn npu_moe_env_enabled() -> bool {
    std::env::var("OXE_NPU_MOE")
        .map(|v| v.trim() != "0")
        .unwrap_or(true)
}

/// The native loader may open up to four sessions even without W4A8 or triple
/// scheduling. Use the same eligibility rule before mapping CPU weights.
pub fn native_multi_pd_eligible(desc: &crate::desc::ModelDesc) -> bool {
    desc.arch == "minicpm5_moe"
        && desc.n_expert == 160
        && desc.n_embd == 2048
        && desc.ff_exp == 512
        && desc.n_layer == 28
        && npu_moe_env_enabled()
}

#[cfg(test)]
std::thread_local! {
    static TEST_W8A8_CFG: std::cell::Cell<Option<oxn::wfmt::W8a8Config>> =
        const { std::cell::Cell::new(None) };
    pub(crate) static TEST_W4A8_MOE_MODE: std::cell::Cell<Option<oxn::wfmt::W4a8MoeMode>> =
        const { std::cell::Cell::new(None) };
    static TEST_W4A8_BANK_AVAILABLE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    pub(crate) static TEST_NPU_MOE_PCT: std::cell::Cell<Option<Option<usize>>> =
        const { std::cell::Cell::new(None) };
    static TEST_DENSE_Q6K_MOE: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
    static TEST_NPU_ATTN_MODE: std::cell::Cell<Option<NpuAttnMode>> =
        const { std::cell::Cell::new(None) };
    static TEST_NPU_ATTN_HYBRID_CPU_PERMILLE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    static TEST_NPU_ATTN_HYBRID_GPU_PERMILLE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
    static TEST_NPU_ATTN_HYBRID_UA_GPU_PERMILLE: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) struct TestNpuAttnGuard {
    prev_mode: Option<NpuAttnMode>,
    prev_gpu_p: Option<usize>,
    prev_ua_gpu_p: Option<usize>,
}

#[cfg(test)]
impl TestNpuAttnGuard {
    pub(crate) fn new(
        mode: NpuAttnMode,
        gpu_permille: Option<usize>,
        ua_gpu_permille: Option<usize>,
    ) -> Self {
        let prev_mode = TEST_NPU_ATTN_MODE.with(|c| c.replace(Some(mode)));
        let prev_gpu_p = TEST_NPU_ATTN_HYBRID_GPU_PERMILLE.with(|c| c.replace(gpu_permille));
        let prev_ua_gpu_p =
            TEST_NPU_ATTN_HYBRID_UA_GPU_PERMILLE.with(|c| c.replace(ua_gpu_permille));
        Self {
            prev_mode,
            prev_gpu_p,
            prev_ua_gpu_p,
        }
    }
}

#[cfg(test)]
impl Drop for TestNpuAttnGuard {
    fn drop(&mut self) {
        TEST_NPU_ATTN_MODE.with(|c| c.set(self.prev_mode));
        TEST_NPU_ATTN_HYBRID_GPU_PERMILLE.with(|c| c.set(self.prev_gpu_p));
        TEST_NPU_ATTN_HYBRID_UA_GPU_PERMILLE.with(|c| c.set(self.prev_ua_gpu_p));
    }
}

pub(crate) fn npu_attn_hybrid_gpu_permille_env() -> Option<usize> {
    #[cfg(test)]
    if let Some(v) = TEST_NPU_ATTN_HYBRID_GPU_PERMILLE.with(|c| c.get()) {
        return Some(v.min(1000));
    }
    std::env::var("OXE_NPU_ATTN_HYBRID_GPU_PERMILLE")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|v| v.min(1000))
}

pub(crate) fn npu_attn_hybrid_ua_gpu_permille_env() -> Option<usize> {
    #[cfg(test)]
    if let Some(v) = TEST_NPU_ATTN_HYBRID_UA_GPU_PERMILLE.with(|c| c.get()) {
        return Some(v.min(1000));
    }
    std::env::var("OXE_NPU_ATTN_HYBRID_UA_GPU_PERMILLE")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|v| v.min(1000))
}

pub(crate) fn npu_attn_hybrid_cpu_permille_env() -> Option<usize> {
    #[cfg(test)]
    if let Some(v) = TEST_NPU_ATTN_HYBRID_CPU_PERMILLE.with(|c| c.get()) {
        return Some(v);
    }
    std::env::var("OXE_NPU_ATTN_HYBRID_CPU_PERMILLE")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|v| v.min(1000))
}

/// Read opt-in `OXE_NPU_DENSE_Q6K_MOE` env switch (`"1"`/`"true"`/`"on"` enables; default off
/// when native Q6_K `OXN_OP_GEMM` is available).
fn dense_q6k_moe_env_enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_DENSE_Q6K_MOE.with(|c| c.get()) {
        return v;
    }
    std::env::var("OXE_NPU_DENSE_Q6K_MOE")
        .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on"))
        .unwrap_or(false)
}

fn w8a8_prepare_config() -> oxn::wfmt::W8a8Config {
    #[cfg(test)]
    if let Some(cfg) = TEST_W8A8_CFG.with(|c| c.get()) {
        return cfg;
    }
    oxn::wfmt::w8a8_env_config()
}

fn w4a8_moe_prepare_mode() -> oxn::wfmt::W4a8MoeMode {
    #[cfg(test)]
    if let Some(mode) = TEST_W4A8_MOE_MODE.with(|c| c.get()) {
        return mode;
    }
    oxn::wfmt::w4a8_moe_env_mode()
}

/// Compute how many tokens `[0..t_npu)` of an `n`-token dense projection go to Hexagon HMX
/// while CPU threads concurrently process `[t_npu..n)`.
pub(crate) fn dense_split_n(n: usize, nth: usize, dual: bool, w8a8: bool) -> usize {
    if n < 32 {
        return 0;
    }
    if dual || nth <= 1 || n <= 32 {
        return n;
    }
    let pct = std::env::var("OXE_NPU_DENSE_PCT")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .map(|p| p.min(100))
        .unwrap_or(if w8a8 { 90 } else { 75 });
    if pct == 0 {
        return 0;
    }
    if pct >= 100 {
        return n;
    }
    ((n * pct / 100) & !31).max(32).min(n)
}

/// A failed second pack still owes the first FIFO completion. Keep
/// drain count separate from permission to consume the output.
#[derive(Clone, Copy, Default)]
pub(crate) struct WaveLaunch {
    pub(crate) pending: usize,
    pub(crate) complete: bool,
}

impl WaveLaunch {
    pub(crate) fn new(pending: usize, expected: usize) -> Self {
        Self {
            pending,
            complete: pending == expected,
        }
    }
}

impl Prefill {
    fn spawn_async_worker(
        ctx: Arc<NpuCtx>,
        pd_usage: Arc<PdUsage>,
        cmd_bufs: Arc<Vec<Option<oxn::Buf>>>,
        vtcm_bytes: usize,
        _rpc_cpu: Option<usize>,
    ) -> (
        Arc<Mutex<AsyncSlot>>,
        Arc<Condvar>,
        std::thread::JoinHandle<()>,
    ) {
        let slot = Arc::new(Mutex::new(AsyncSlot::default()));
        let cv = Arc::new(Condvar::new());
        let slot_bg = Arc::clone(&slot);
        let cv_bg = Arc::clone(&cv);
        let handle = std::thread::Builder::new()
            .name("oxe-npu-rpc".into())
            .spawn(move || {
                #[cfg(target_os = "linux")]
                if let Some(svc_cpu) = _rpc_cpu {
                    let _ = sched::pin_current_thread(svc_cpu);
                }
                loop {
                    enum Work {
                        Dense(DenseJob),
                        Moe(MoeDispatch),
                    }
                    let work = {
                        let mut s = slot_bg.lock().unwrap_or_else(|e| e.into_inner());
                        while s.dense_job.is_none() && s.moe_queue.is_empty() && !s.shutdown {
                            s = cv_bg.wait(s).unwrap_or_else(|e| e.into_inner());
                        }
                        if s.shutdown {
                            break;
                        }
                        if let Some(job) = s.dense_job.take() {
                            Work::Dense(job)
                        } else {
                            Work::Moe(s.moe_queue.pop_front().expect("moe_queue non-empty"))
                        }
                    };
                    match work {
                        Work::Dense(job) => {
                            let res = match job {
                                DenseJob::Gemms(lins, act) => {
                                    let use_batch = (lins.len() > 1
                                        || (lins.len() == 1 && lins[0].blobs.len() > 1))
                                        && cmd_bufs.get(act.session).copied().flatten().is_some()
                                        && pd_usage.out_buf(act.session).is_some();
                                    if use_batch {
                                        let out_buf = pd_usage.out_buf(act.session).unwrap();
                                        let cmd_buf = cmd_bufs[act.session].unwrap();
                                        execute_batch_gemms(
                                            &ctx,
                                            vtcm_bytes,
                                            out_buf,
                                            cmd_buf,
                                            lins.iter(),
                                            &act,
                                        )
                                    } else if let Some(lin) = lins.first() {
                                        ctx.run(lin, &act).map(BatchOut::Single)
                                    } else {
                                        Err("npu prefill: empty dense job".into())
                                    }
                                }
                                DenseJob::SwigluDown {
                                    gate_up,
                                    down,
                                    act,
                                    mid_act,
                                } => ctx
                                    .run_swiglu_and_down(&gate_up, &down, &act, &mid_act)
                                    .map(BatchOut::Single),
                                DenseJob::Attn {
                                    session,
                                    params,
                                    out_ptr,
                                    nq,
                                    att_w,
                                } => ctx.run_attn(session, &params).map(|_| {
                                    // SAFETY: `out_ptr` is `sess.out` for `nq * att_w` FP16 elements written by DSP.
                                    unsafe {
                                        oxn::cache::dcache_clean_invalidate(
                                            out_ptr.cast::<u8>(),
                                            nq * att_w * 2,
                                        );
                                    }
                                    BatchOut::AttnF16 {
                                        ptr: out_ptr,
                                        nq,
                                        att_w,
                                    }
                                }),
                                DenseJob::AttnOutProj {
                                    params,
                                    out_proj,
                                    mid_act,
                                } => ctx
                                    .run_attn_and_linear(&params, &out_proj, &mid_act)
                                    .map(BatchOut::Single),
                            };
                            let mut s = slot_bg.lock().unwrap_or_else(|e| e.into_inner());
                            s.dense_in_flight = false;
                            s.dense_result = Some(res);
                            cv_bg.notify_all();
                        }
                        Work::Moe(job) => {
                            let res = job.run(&ctx);
                            let mut s = slot_bg.lock().unwrap_or_else(|e| e.into_inner());
                            s.moe_in_flight = s.moe_in_flight.saturating_sub(1);
                            job.complete(res, &mut s.moe_results);
                            cv_bg.notify_all();
                        }
                    }
                }
            })
            .expect("npu prefill: failed to spawn oxe-npu-rpc worker");
        (slot, cv, handle)
    }

    fn drain_async(&self) {
        let mut s = self.async_slot.lock().unwrap_or_else(|e| e.into_inner());
        while s.dense_in_flight
            || s.dense_job.is_some()
            || s.moe_in_flight > 0
            || !s.moe_queue.is_empty()
        {
            s = self.async_cv.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        s.dense_result = None;
        s.moe_results.clear();
    }

    fn latch_error(&self, err: String) {
        if !self.failed.swap(true, Ordering::AcqRel) {
            sched::forbid_fallback("HMX projection failure");
            eprintln!("oxe: npu-prefill disabled: {err}; overwrite projection on CPU");
            let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if g.stats.first_error.is_none() {
                g.stats.first_error = Some(err);
            }
        }
    }

    /// Enter a re-entrant multi-PD Session-Window HMX Lease scope for one prefill pass.
    /// Dropping the outermost [`PrefillHmxLeaseGuard`] drains async RPCs and releases any held
    /// multi-session `OXN_RES_HOLD` lock back to `OXN_RES_PEROP` (even on early return or error).
    pub(crate) fn begin_prefill_lease(
        &self,
        arch: &str,
        tokens: usize,
    ) -> PrefillHmxLeaseGuard<'_> {
        let outer = self.pd_usage.lease_depth.fetch_add(1, Ordering::AcqRel) == 0;
        if outer
            && self.pd_usage.stream_capable.load(Ordering::Acquire)
            && auto_prefill_stream(
                arch,
                tokens,
                self.ctx.sessions(),
                self.minicpm5_w4a8 || self.early_stream,
            )
        {
            self.start_stream();
        }
        PrefillHmxLeaseGuard { npu: self }
    }

    pub(crate) fn begin_verify_lease(&self) -> PrefillHmxLeaseGuard<'_> {
        let outer = self.pd_usage.lease_depth.fetch_add(1, Ordering::AcqRel) == 0;
        if outer && self.pd_usage.stream_capable.load(Ordering::Acquire) {
            self.start_stream();
        }
        PrefillHmxLeaseGuard { npu: self }
    }

    fn start_stream(&self) {
        self.pd_usage.stream_active.store(true, Ordering::Release);
        self.ctx.prefill_stream(true);
    }

    fn end_prefill_lease(&self) {
        self.drain_async();
        self.stop_prefill_stream();
        let _ = self.ctx.release_resmode();
    }

    fn stop_prefill_stream(&self) {
        if self.pd_usage.stream_active.swap(false, Ordering::AcqRel) {
            self.ctx.prefill_stream(false);
        }
    }

    /// Current multi-session `OXN_RES_HOLD` lease state and acquire/release counts.
    #[cfg(test)]
    pub(crate) fn hmx_lease_stats(&self) -> HmxLeaseStats {
        HmxLeaseStats {
            active_hold_session: self.pd_usage.active_hold_session(),
            acquires: self.pd_usage.resmode_acquires.load(Ordering::Relaxed),
            releases: self.pd_usage.resmode_releases.load(Ordering::Relaxed),
            active_lease_depth: self.pd_usage.lease_depth.load(Ordering::Acquire),
        }
    }

    #[inline]
    pub(crate) fn verify_enabled(&self) -> bool {
        self.cfg.dense_verify && !self.is_failed()
    }

    /// True when all layer dense linears (`attn_q`, `attn_out`, and either `dense_q6k` or
    /// `fused(gate, up) + down`) are resident on NPU for per-request fast dense verify.
    pub(crate) fn verify_ready(&self, plan: &Plan, ws: &WeightStore) -> bool {
        if self.is_failed() || (self.linears.is_empty() && self.dense_q6k_layers.is_empty()) {
            return false;
        }
        for l in &plan.layers {
            match l.mixer {
                Mixer::Attention { q, out, gate, .. } => {
                    if gate.is_some()
                        || !self.linears.contains_key(&ws.get(q).ptr)
                        || !self.linears.contains_key(&ws.get(out).ptr)
                    {
                        return false;
                    }
                }
                Mixer::Recurrent { .. } => return false,
            }
            match &l.ffn {
                Ffn::Dense(f) => {
                    let (gp, up, dp) = (ws.get(f.gate).ptr, ws.get(f.up).ptr, ws.get(f.down).ptr);
                    let has_q6k = self.dense_q6k_layers.contains_key(&(gp, up, dp));
                    let has_fused = self.fused_linears.contains_key(&(gp, up))
                        && self.linears.contains_key(&dp);
                    if !has_q6k && !has_fused {
                        return false;
                    }
                }
                Ffn::Moe(_) => return false,
            }
        }
        true
    }

    #[inline]
    pub(crate) fn verify_enabled_for(&self, req: bool, plan: &Plan, ws: &WeightStore) -> bool {
        self.verify_enabled() || (req && self.verify_ready(plan, ws))
    }

    #[inline]
    pub(crate) fn is_failed(&self) -> bool {
        self.failed.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn w8a8_active(&self) -> bool {
        self.w8a8_active
    }

    /// True when pure-dense DualPipe (`uA`/`uB` async `vk_attn` || HMX) can run every placed dense
    /// linear of a layer in a single unsplit staging chunk without falling back to CPU or `dense_q6k`.
    pub(crate) fn dense_dual_fits(&self, n_a: usize, n_b: usize) -> bool {
        if self.is_failed()
            || !self.dense_q6k_layers.is_empty()
            || self.linears.is_empty()
            || self.fused_linears.is_empty()
            || n_a < self.cfg.min_rows
            || n_b < self.cfg.min_rows
            || n_a + n_b > self.cfg.max_rows
        {
            return false;
        }
        let mut has_layer_linear = false;
        for (&ptr, lin) in &self.linears {
            if self.lm_head_ptr == Some(ptr) {
                continue;
            }
            has_layer_linear = true;
            if !self.fits_staging(lin, n_a) || !self.fits_staging(lin, n_b) {
                return false;
            }
        }
        has_layer_linear
            && self.fused_linears.values().all(|fl| {
                if fl.swiglu_interleaved {
                    if let Some(lin_d) = fl.down_ptr.and_then(|dp| self.linears.get(&dp)) {
                        if self.swiglu_supported
                            && swiglu_down_blobs_ok(&fl.lin, lin_d, self.ctx.batch_limit())
                            && self.pd_usage.out_buf(fl.lin.session).is_some()
                        {
                            return self.fits_swiglu_down_staging(&fl.lin, lin_d, n_a)
                                && self.fits_swiglu_down_staging(&fl.lin, lin_d, n_b);
                        }
                    }
                }
                self.fits_staging(&fl.lin, n_a) && self.fits_staging(&fl.lin, n_b)
            })
    }

    #[inline]
    pub(crate) fn min_rows(&self) -> usize {
        self.cfg.min_rows
    }

    #[inline]
    pub(crate) fn max_rows(&self) -> usize {
        self.cfg.max_rows
    }

    pub(crate) fn shared_overlap(&self, keys: [usize; 3], n: usize) -> bool {
        self.cfg.overlap_shared && keys.into_iter().all(|k| self.selected(k, n))
    }
    pub(crate) fn begin_shared_overlap(&self) -> SharedOverlap<'_> {
        assert!(
            !self.shared_active.swap(true, Ordering::AcqRel),
            "one shared branch per prefill phase"
        );
        SharedOverlap {
            p: self,
            start: Instant::now(),
        }
    }
    pub(crate) fn note_expert_unit(&self) {
        if self.shared_active.load(Ordering::Acquire) {
            self.experts_during_shared.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn prepare(
        plan: &Plan,
        ws: &WeightStore,
        g: &gguf::Gguf,
        model_sha: &str,
        backend: Box<dyn Backend>,
        cfg: Config,
        pack_cpus: &[usize],
    ) -> Result<Self, String> {
        #[cfg(feature = "npu-device")]
        if backend.name() == "device" && native_multi_pd_eligible(&plan.desc) {
            return Self::prepare_minicpm5_device(plan, ws, g, model_sha, backend, cfg, pack_cpus);
        }
        Self::prepare_on_backend(plan, ws, g, model_sha, backend, cfg, pack_cpus)
    }

    #[cfg(feature = "npu-device")]
    #[allow(clippy::too_many_arguments)]
    fn prepare_minicpm5_device(
        plan: &Plan,
        ws: &WeightStore,
        g: &gguf::Gguf,
        model_sha: &str,
        mut backend: Box<dyn Backend>,
        cfg: Config,
        pack_cpus: &[usize],
    ) -> Result<Self, String> {
        if !backend.supports_moe_ffn_slab() {
            return Self::prepare_on_backend(plan, ws, g, model_sha, backend, cfg, pack_cpus);
        }
        // Four sessions eliminated the W4A8 host bank, but slowed native
        // 1K serial prefill. Keep the native layout available for experiments.
        let w4a8 = w4a8_moe_prepare_mode() != oxn::wfmt::W4a8MoeMode::Off;
        let w4a8_supported = w4a8 && backend.supports_moe_ffn_w4a8();
        let full_hot_override = match std::env::var("OXE_NPU_FULL_HOT").as_deref().map(str::trim) {
            Ok("1") => Some(true),
            Ok("0") => Some(false),
            Err(std::env::VarError::NotPresent) => None,
            _ => return Err("OXE_NPU_FULL_HOT must be 0 or 1".into()),
        };
        let full_hot = full_hot_override.unwrap_or(w4a8 && !multipd::calibrated_x_plus());
        let working = cfg.kv_reserve;
        let free =
            multipd::available_after_weights(multipd::weight_margins(ws)).unwrap_or_default();
        let snap_mini = plan.desc.arch == "minicpm5_moe" && multipd::calibrated_x_plus();
        let elite_mini = plan.desc.arch == "minicpm5_moe" && sched::x1_elite();
        let spare = if (snap_mini || elite_mini) && w4a8_supported {
            multipd::surplus_decode(free, working).unwrap_or_default()
        } else {
            multipd::surplus(free, working).unwrap_or_default()
        };
        eprintln!(
            "oxe: prefill admission free={} MiB CPU+KV={} MiB DMA budget={} MiB",
            free >> 20,
            working >> 20,
            spare >> 20
        );
        let budget = if snap_mini && std::path::Path::new("/dev/dma_heap/system").exists() {
            Some(spare)
        } else {
            multipd::live_dma_budget().map(|bytes| bytes.min(spare))
        };
        let mirror_bytes = w4a8_supported.then(|| {
            estimate_moe_w4a8_weight_bytes(plan).saturating_add(estimate_dense_weight_bytes(
                plan,
                g,
                cfg.weights,
            ))
        });
        let attempts = if snap_mini {
            multipd::snap_mini_attempts(budget, w4a8, full_hot_override, mirror_bytes, plan.n_kv)
        } else if elite_mini && !w4a8 {
            multipd::elite_native_attempts(
                budget,
                full_hot_override,
                plan.n_kv,
                std::env::var("OXE_NPU_TRIPLE_MOE").as_deref() == Ok("1"),
            )
        } else if w4a8 && full_hot {
            multipd::session_attempts_with_pd_cap(budget, 4, mirror_bytes, multipd::W4A8_PD_CAP)
        } else {
            multipd::session_attempts(budget, if full_hot { 4 } else { 3 }, mirror_bytes)
        };
        multipd::prepare(
            attempts,
            backend,
            |backend| backend.sessions(),
            |sessions| {
                oxn::device::Device::open(sessions).map(|dev| Box::new(dev) as Box<dyn Backend>)
            },
            |backend| Self::prepare_on_backend(plan, ws, g, model_sha, backend, cfg, pack_cpus),
        )
    }

    #[expect(
        clippy::manual_is_multiple_of,
        clippy::needless_range_loop,
        clippy::type_complexity
    )]
    fn prepare_on_backend(
        plan: &Plan,
        ws: &WeightStore,
        g: &gguf::Gguf,
        model_sha: &str,
        mut backend: Box<dyn Backend>,
        cfg: Config,
        pack_cpus: &[usize],
    ) -> Result<Self, String> {
        if plan.desc.is_gemma() {
            return Err(
                "NPU fused FFN requires SwiGLU without post-projection normalization".into(),
            );
        }
        let mut cfg = cfg;
        if plan.desc.transformer.is_some() {
            cfg.dense_verify = false;
        }
        // Bump default 3 GiB weight budget to 3,400 MiB for looped `Arch::Nanbeige` so all 22
        // unique blocks fit in W8 within `MAX_PD_BYTES = 3,584 MiB`.
        if plan.desc.arch == "nanbeige" && cfg.weight_budget == (3 << 30) {
            cfg.weight_budget = NANBEIGE_DEFAULT_WEIGHT_BUDGET;
        }
        if cfg.min_rows < 4
            || cfg.max_rows < cfg.min_rows
            || cfg.max_rows > MAX_PREFILL_ROWS
            || cfg.weight_budget > MAX_WEIGHT_BUDGET
            || cfg.weight_budget == 0
            || cfg.pack_threads > 12
        {
            return Err("npu prefill: invalid bounded configuration".into());
        }
        if model_sha.len() != 64
            || !model_sha.bytes().all(|x| x.is_ascii_hexdigit())
            || model_sha != ws.info.model_sha256
        {
            return Err("npu prefill: source/CPU model identity mismatch".into());
        }
        if plan.layers.len() > 64 {
            return Err("recurrent ablation supports <=64 layers".into());
        }
        let cpu_f32 = if matches!(
            cfg.recurrent,
            RecurrentMode::F32Prefill | RecurrentMode::F32Both
        ) {
            Some(crate::cpu_recurrent::Rows::new(
                g,
                plan,
                ws,
                cfg.recurrent_mask,
            )?)
        } else {
            None
        };
        let cpu_f32_matrices = cpu_f32.as_ref().map_or(0, |r| r.count());
        let ns = backend.sessions();
        let vtcm_bytes = backend.vtcm_bytes() as usize;
        if ns == 0 || ns > 8 {
            return Err("npu prefill: backend session count must be 1..=8".into());
        }
        #[cfg(all(target_os = "linux", feature = "npu-device"))]
        let long_mini = backend.name() == "device"
            && native_multi_pd_eligible(&plan.desc)
            && plan.n_kv > 16_384;
        #[cfg(all(target_os = "linux", feature = "npu-device"))]
        if !long_mini
            && multipd::calibrated_x_plus()
            && ws.info.backing.starts_with("file")
            && matches!(plan.desc.arch.as_str(), "minicpm5_moe" | "nanbeige")
            && multipd::available()
                .is_some_and(|avail| avail >= ws.arena.len().saturating_add(4 << 30))
        {
            // Parallel read-only clean page-cache prefault on high-RAM Snapdragon hosts
            // (0 B anonymous RAM, 100% kernel-reclaimable clean page cache) so cold request #1
            // prefill and token_embd lookups do not stall on lazy NVMe major page faults.
            let base = ws.arena.base() as usize;
            let len = ws.arena.len();
            let w4a8_active = plan.desc.arch == "minicpm5_moe"
                && w4a8_moe_prepare_mode() != oxn::wfmt::W4a8MoeMode::Off;
            let ranges: Vec<(usize, usize)> = if w4a8_active && len > (1usize << 30) {
                // W4A8 packs all experts directly into rpcmem; touch only the head + tail
                // dense/embedding/output regions (~1 GiB total).
                vec![(0, 512usize << 20), (len - (512usize << 20), len)]
            } else {
                vec![(0, len)]
            };
            let n_workers = pack_cpus.len().clamp(1, 4);
            std::thread::scope(|s| {
                for &(r_start, r_end) in &ranges {
                    let span = r_end.saturating_sub(r_start);
                    if span == 0 {
                        continue;
                    }
                    let chunk = span.div_ceil(n_workers);
                    for wi in 0..n_workers {
                        let lo = r_start + wi * chunk;
                        let hi = (lo + chunk).min(r_end);
                        if lo >= hi {
                            continue;
                        }
                        s.spawn(move || {
                            // SAFETY: `[base + lo .. base + hi)` lies strictly inside the live
                            // read-only `ws.arena` mapping for the duration of this scope.
                            unsafe {
                                let ptr = (base + lo) as *const u8;
                                let mut off = 0usize;
                                let bytes = hi - lo;
                                let mut acc = 0u8;
                                while off < bytes {
                                    acc = acc.wrapping_add(std::ptr::read_volatile(ptr.add(off)));
                                    off += 4096;
                                }
                                std::hint::black_box(acc);
                            }
                        });
                    }
                }
            });
        }
        let moe_ycol_cap =
            ns == 3 && plan.desc.arch == "minicpm5_moe" && backend.supports_moe_ycol();
        let pd_usage = Arc::new(PdUsage::new(ns));
        #[cfg(feature = "npu-device")]
        let guarded_dma = backend.name() == "device" && plan.desc.arch == "minicpm5_moe";
        let mut backend = Box::new(BoundedBackend {
            inner: backend,
            usage: Arc::clone(&pd_usage),
            #[cfg(feature = "npu-device")]
            guarded_dma,
        });
        let act_bytes = if cfg.act_bytes == 0 || cfg.act_bytes == DEFAULT_ACT_BYTES {
            if plan.desc.has_moe_ffn() && plan.desc.n_embd <= 4096 {
                // v0.5.18: lift `act_bytes` to 32 MiB for MoE models with `n_embd >= 2048`
                // (e.g. MiniCPM5) when PD headroom permits so `biased * 16384 <= 32 MiB` allows
                // `uA = 2048` (`ubatch = 4096`) and `uA = 1152` (`ubatch = 2048`)! Scale down
                // cleanly to 16 MiB if PD budget is tight or on compact test models.
                let est_dense = estimate_dense_weight_bytes(plan, g, cfg.weights);
                let per_pd_dense = est_dense.div_ceil(ns);
                if plan.desc.n_embd >= 2048
                    && cfg.weight_budget >= (512 << 20)
                    && per_pd_dense.saturating_add(160 << 20) <= MAX_PD_BYTES
                {
                    32usize << 20
                } else {
                    DEFAULT_ACT_BYTES
                }
            } else {
                // Strict power-of-2 32 MiB matches what Linux `iommu_dma_alloc_iova` already
                // allocated for 24 MiB while letting Nanbeige `ffn_down` (`K = 10752`) fit
                // `T_npu = 1536` in a single unsplit chunk!
                32usize << 20
            }
        } else {
            cfg.act_bytes
        };
        let out_bytes = if cfg.out_bytes == 0 || cfg.out_bytes == DEFAULT_OUT_BYTES {
            // Compact output staging to strict power-of-2 32 MiB for MoE models with
            // `n_embd <= 4096` (saves 96 MiB IOVA on MiniCPM5 for zero-copy hot-expert slabs),
            // while keeping 64 MiB for wide dense models (e.g. Nanbeige fused gate+up O=21504).
            if plan.desc.has_moe_ffn() && plan.desc.n_embd <= 4096 {
                32usize << 20
            } else {
                DEFAULT_OUT_BYTES
            }
        } else {
            cfg.out_bytes
        };
        cfg.act_bytes = act_bytes;
        cfg.out_bytes = out_bytes;
        // Wave 5/7 DSP capabilities: query W8A8 upfront so `kc_max` only K-tiles non-W8A8
        // large-K dense linears (e.g. Nanbeige `ffn_down` `K=10752 -> 3*3584` and `attn_output`
        // `K=6144 -> 2*3072`) while W8A8 continues using its native internal `k_blk=512` tiling.
        // v0.5.18: Keep MoE dense `attn_q+gate`/`attn_output` (e.g. MiniCPM5) on compact native
        // `Q4_K` when `OXN_W8A8=auto` is 3-pass so W8A8 never bloats dense weights `480 -> 750 MiB`
        // and steals ~162 hot-expert slots on 1-PD (or 2-PD)!
        let w8a8_cfg = w8a8_prepare_config();
        let w8a8_skip_moe_auto = plan.desc.has_moe_ffn()
            && w8a8_cfg.mode == oxn::wfmt::W8a8Mode::Auto
            && !w8a8_cfg.two_pass;
        let w8a8_active = cfg.weights == WFmt::W8
            && w8a8_cfg.mode != oxn::wfmt::W8a8Mode::Off
            && !w8a8_skip_moe_auto
            && backend.supports_w8a8();
        let kc_max = pick_dense_kc_max(plan, ws, w8a8_active);
        let max_blob = dense_blob_limit(ns, plan.desc.has_moe_ffn());
        let mut ctx = NpuCtx::new(
            backend,
            NpuConfig {
                budget_bytes: cfg.weight_budget,
                kc_max,
                ycol: true,
                pack_threads: cfg.pack_threads,
                cpu_rows_pct: 0,
                weights: cfg.weights,
                max_blob_bytes: max_blob,
                audit: false,
                act_bytes,
                out_bytes,
            },
        )?
        .with_pack_cpus(pack_cpus);

        let native_quant_ok =
            cfg.weights == WFmt::W8 && !w8a8_active && ctx.supports_gemm_native_quant();
        pd_usage.stream_capable.store(
            plan.desc.arch == "minicpm5_moe" && ctx.supports_stream(),
            Ordering::Release,
        );
        let batch_supported = ctx.supports_batch();
        let swiglu_supported = batch_supported
            && if w8a8_active {
                ctx.supports_w8a8_swiglu()
            } else {
                ctx.supports_gemm_swiglu()
            };
        let attn_supported = !plan.desc.custom_attention() && ctx.supports_attn();
        let attn_v2_supported = attn_supported && ctx.supports_attn_v2();
        let attn_mode = NpuAttnMode::from_env();
        let attn_hybrid_gpu_permille = npu_attn_hybrid_gpu_permille_env();
        let attn_hybrid_ua_gpu_permille = npu_attn_hybrid_ua_gpu_permille_env();
        let attn_hybrid_cpu_permille = npu_attn_hybrid_cpu_permille_env();

        // Query MoE hardware capabilities upfront so we know which layers fuse `shexp` into slot 0
        // (or run Q6_K dense FFNs natively via `OXN_OP_MOE_FFN`).
        // v0.5.18: Lifted to multi-PD (`ns >= 1`) with per-session `MoeStaging` + per-session
        // `LayerHotCache` so 2-PD fits ~95-100% of MiniCPM5 W4A8 experts zero-copy in `rpcmem`!
        let moe_hw_cap = npu_moe_env_enabled() && ctx.supports_moe_ffn();
        let moe_hw_ok = moe_hw_cap;
        let moe_want = npu_moe_env_enabled() && plan.desc.has_moe_ffn();
        let moe_supported = moe_want && moe_hw_ok;
        let moe_slab_supported = moe_supported && ctx.supports_moe_ffn_slab();
        let moe_q6k_supported = moe_supported && ctx.supports_moe_ffn_q6k();
        let moe_w4a8_supported = moe_supported && ctx.supports_moe_ffn_w4a8();
        let moe_w4a8_mode = w4a8_moe_prepare_mode();
        let moe_w4a8_active = moe_w4a8_supported && moe_w4a8_mode != oxn::wfmt::W4a8MoeMode::Off;
        #[cfg(feature = "npu-device")]
        if guarded_dma && multipd::calibrated_x_plus() && moe_w4a8_active {
            pd_usage
                .dma_host_reserve
                .store(multipd::DECODE_PRESSURE_RESERVE, Ordering::Release);
        }
        let moe_gather_rows_supported = moe_supported && ctx.supports_moe_ffn_gather_rows();
        // Native Q6_K dense FFN via `OXN_OP_MOE_FFN` (`MOE_KIND_Q6K_8X8`) is capped at `R_cap=8`
        // (`6x` weight re-streaming on long prompts) and disables Dense DualPipe, so when Wave 5
        // native Q6_K `OXN_OP_GEMM` (`kc_max=4096` K-tiling + DualPipe) is available we keep
        // `dense_q6k_plan` behind opt-in `OXE_NPU_DENSE_Q6K_MOE=1` (and retain it as automatic
        // fallback when `!native_quant_ok` on single-session).
        let dense_q6k_plan = if !plan.desc.has_moe_ffn()
            && !w8a8_active
            && moe_hw_ok
            && ns == 1
            && ctx.supports_moe_ffn_slab()
            && ctx.supports_moe_ffn_q6k()
            && (!native_quant_ok || dense_q6k_moe_env_enabled())
        {
            dense_q6k_slice_plan(plan.desc.n_embd, plan.desc.ff_dense)
        } else {
            None
        };
        let moe_dims_native_ok = plan.desc.n_embd > 0
            && plan.desc.n_embd % 256 == 0
            && plan.desc.n_embd <= 4096
            && plan.desc.ff_exp > 0
            && plan.desc.ff_exp % 256 == 0
            && plan.desc.ff_exp <= 4096;
        let moe_dims_w4a8_ok = plan.desc.n_embd > 0
            && plan.desc.n_embd % 64 == 0
            && plan.desc.n_embd <= 4096
            && plan.desc.ff_exp > 0
            && plan.desc.ff_exp % 64 == 0
            && plan.desc.ff_exp <= 4096;

        let mut moe_layers: Vec<Option<MoeLayerMeta>> = vec![None; plan.layers.len()];
        if moe_supported && (moe_dims_native_ok || (moe_w4a8_active && moe_dims_w4a8_ok)) {
            for (il, lt) in plan.layers.iter().enumerate() {
                let Ffn::Moe(m) = &lt.ffn else { continue };
                let wge = *ws.get(m.gate_exps);
                let wue = *ws.get(m.up_exps);
                let wde = *ws.get(m.down_exps);
                if wge.layout != wue.layout {
                    continue;
                }
                if moe_w4a8_active
                    && moe_dims_w4a8_ok
                    && moe_w4a8_src_ok(wge)
                    && moe_w4a8_src_ok(wue)
                    && moe_w4a8_src_ok(wde)
                {
                    let gate_bytes = oxn::moe_matrix_bytes(
                        oxn::MOE_KIND_W4A8,
                        plan.desc.ff_exp as u32,
                        plan.desc.n_embd as u32,
                    );
                    let down_bytes = oxn::moe_matrix_bytes(
                        oxn::MOE_KIND_W4A8,
                        plan.desc.n_embd as u32,
                        plan.desc.ff_exp as u32,
                    );
                    let exp_w_bytes = 2 * gate_bytes + down_bytes;
                    let wgs = *ws.get(m.gate_shexp);
                    let wus = *ws.get(m.up_shexp);
                    let wds = *ws.get(m.down_shexp);
                    let shexp_in_slot0 = moe_slab_supported
                        && m.shexp_gate.is_none()
                        && plan.desc.ff_shexp == plan.desc.ff_exp
                        && moe_w4a8_src_ok(wgs)
                        && moe_w4a8_src_ok(wus)
                        && moe_w4a8_src_ok(wds);
                    moe_layers[il] = Some(MoeLayerMeta {
                        ycol: false,
                        gate_kind: oxn::MOE_KIND_W4A8,
                        down_kind: oxn::MOE_KIND_W4A8,
                        exp_w_bytes,
                        shexp_in_slot0,
                    });
                    continue;
                }
                if !moe_dims_native_ok {
                    continue;
                }
                let Some(gate_kind) = moe_kind_of(wge.layout, moe_q6k_supported) else {
                    continue;
                };
                let Some(down_kind) = moe_kind_of(wde.layout, moe_q6k_supported) else {
                    continue;
                };
                let gate_bytes = wge.expert_bytes();
                let down_bytes = wde.expert_bytes();
                let exp_w_bytes = 2 * gate_bytes + down_bytes;
                if gate_bytes
                    != oxn::moe_matrix_bytes(
                        gate_kind,
                        plan.desc.ff_exp as u32,
                        plan.desc.n_embd as u32,
                    )
                    || down_bytes
                        != oxn::moe_matrix_bytes(
                            down_kind,
                            plan.desc.n_embd as u32,
                            plan.desc.ff_exp as u32,
                        )
                {
                    continue;
                }
                let wgs = *ws.get(m.gate_shexp);
                let wus = *ws.get(m.up_shexp);
                let wds = *ws.get(m.down_shexp);
                let shexp_in_slot0 = moe_slab_supported
                    && m.shexp_gate.is_none()
                    && plan.desc.ff_shexp == plan.desc.ff_exp
                    && wgs.layout == wge.layout
                    && wus.layout == wue.layout
                    && wds.layout == wde.layout
                    && wgs.expert_bytes() == gate_bytes
                    && wus.expert_bytes() == gate_bytes
                    && wds.expert_bytes() == down_bytes;
                moe_layers[il] = Some(MoeLayerMeta {
                    ycol: false,
                    gate_kind,
                    down_kind,
                    exp_w_bytes,
                    shexp_in_slot0,
                });
            }
        }

        let n_phys_blocks = plan.desc.n_blocks.max(1);
        let mini_three = ns == 3
            && n_phys_blocks == 28
            && native_multi_pd_eligible(&plan.desc)
            && moe_slab_supported
            && moe_layers.len() == 28
            && moe_layers[0].is_none()
            && moe_layers[1..].iter().all(Option::is_some);
        let calibrated = mini_three && multipd::calibrated_x_plus();
        let x_elite = sched::x1_elite();
        // The automatic X Elite profile was qualified on the three-PD fallback.
        let elite_w4a8_ycol = ns == 3
            && n_phys_blocks == 28
            && native_multi_pd_eligible(&plan.desc)
            && moe_slab_supported
            && moe_layers.len() == 28
            && moe_layers[0].is_none()
            && moe_layers[1..]
                .iter()
                .all(|m| m.is_some_and(|m| m.gate_kind == oxn::MOE_KIND_W4A8))
            && x_elite;
        let ycol = multipd::use_ycol(
            std::env::var("OXE_NPU_MOE_YCOL").ok().as_deref(),
            (calibrated || elite_w4a8_ycol) && moe_ycol_cap,
            &moe_layers,
        );
        for meta in moe_layers.iter_mut().flatten() {
            meta.ycol = ycol;
        }
        let placement = if mini_three
            && moe_layers[1..]
                .iter()
                .all(|m| m.is_some_and(|m| m.gate_kind == oxn::MOE_KIND_W4A8))
        {
            Placement::MiniThree([8, 18])
        } else {
            Placement::Even(n_phys_blocks)
        };
        let sess_for_blk = |blk| placement.session(blk, ns);
        // Value is `(blk, optional_down_tid)`: `Some(down_tid)` marks a dense FFN `(gate, up)` pair
        // eligible for W9-3 interleaved `[g_j, u_j]` packing (`OXN_GF_SWIGLU` -> `run_swiglu_and_down`).
        let mut fused_pairs: BTreeMap<(Tid, Tid), (usize, Option<Tid>)> = BTreeMap::new();
        let mut single_ids: BTreeMap<Tid, usize> = BTreeMap::new();
        let mut dense_q6k_candidates: BTreeMap<(Tid, Tid, Tid), usize> = BTreeMap::new();
        for (index, l) in plan.layers.iter().enumerate() {
            let blk = index % n_phys_blocks;
            match l.mixer {
                Mixer::Recurrent { qkv, z, out, .. }
                    if cfg.recurrent == RecurrentMode::Hmx
                        || cfg.recurrent_mask & (1u64 << index) == 0 =>
                {
                    for id in [qkv, z, out] {
                        single_ids.entry(id).or_insert(blk);
                    }
                }
                Mixer::Recurrent { .. } => {}
                Mixer::Attention {
                    q, k, v, gate, out, ..
                } => {
                    if let Some(g_id) = gate {
                        // Fuse attn_q + attn_gate (2048 -> 8192); run tiny attn_k/attn_v on CPU
                        // concurrently with HMX attn_q+gate (saves 31.5 MiB PD + 28 RPCs).
                        fused_pairs.entry((q, g_id)).or_insert((blk, None));
                        single_ids.entry(out).or_insert(blk);
                    } else {
                        single_ids.entry(q).or_insert(blk);
                        single_ids.entry(out).or_insert(blk);
                        // On pure-dense models (e.g. Nanbeige4.3-3B) with Wave 5 native quant or
                        // W8A8 (`OXN_W8A8=auto`), place `attn_k`/`attn_v` alongside `attn_q` on the
                        // same session so `OXN_OP_BATCH` batches Q+K+V cleanly in both prefill and
                        // verify whenever per-session FastRPC slot pressure permits (`<= 8` blocks/PD).
                        if !plan.desc.has_moe_ffn()
                            && (native_quant_ok || w8a8_active)
                            && (dense_q6k_plan.is_none()
                                || cfg.dense_verify
                                || n_phys_blocks.div_ceil(ns) <= 8)
                        {
                            single_ids.entry(k).or_insert(blk);
                            single_ids.entry(v).or_insert(blk);
                        }
                    }
                }
            }
            match &l.ffn {
                Ffn::Moe(m) => {
                    // Skip dense placement of shexp when fused into MoE slot 0 (saves ~86 MiB + 81 RPCs).
                    let fused_sh = moe_layers[index].is_some_and(|ml| ml.shexp_in_slot0);
                    if plan.desc.ff_shexp > 0 && !fused_sh {
                        for id in [m.gate_shexp, m.up_shexp, m.down_shexp] {
                            single_ids.entry(id).or_insert(blk);
                        }
                    }
                }
                Ffn::Dense(f) => {
                    let wg = *ws.get(f.gate);
                    let wu = *ws.get(f.up);
                    let wd = *ws.get(f.down);
                    let q6k_ok = dense_q6k_plan.is_some()
                        && wg.layout == Layout::Packed(QType::Q6K)
                        && wu.layout == Layout::Packed(QType::Q6K)
                        && wd.layout == Layout::Packed(QType::Q6K)
                        && wg.k == plan.desc.n_embd
                        && wg.rows == plan.desc.ff_dense
                        && wu.k == plan.desc.n_embd
                        && wu.rows == plan.desc.ff_dense
                        && wd.k == plan.desc.ff_dense
                        && wd.rows == plan.desc.n_embd;
                    if q6k_ok {
                        dense_q6k_candidates
                            .entry((f.gate, f.up, f.down))
                            .or_insert(blk);
                    } else {
                        // Fuse blk.L.ffn_gate + blk.L.ffn_up (interleaved [g_j, u_j] when W9-3
                        // `OXN_GF_SWIGLU` qualifies, else concatenated [gate, up]).
                        fused_pairs
                            .entry((f.gate, f.up))
                            .or_insert((blk, Some(f.down)));
                        single_ids.entry(f.down).or_insert(blk);
                    }
                }
            }
        }

        let mut linears = HashMap::new();
        let mut fused_linears = HashMap::new();
        let mut audit = HashMap::new();
        let mut skipped = 0usize;
        let mut native_quant_linears = 0usize;

        #[derive(Default)]
        struct BlockDenseGroup {
            attn_pairs: Vec<(Tid, Tid)>,
            other_singles: Vec<Tid>,
            ffn_pairs: Vec<(Tid, Tid, Tid)>,
        }
        struct FusedPlan {
            id_a: Tid,
            id_b: Tid,
            native_pair: Option<oxn::wfmt::DenseWFmt>,
            use_swiglu_interleave: bool,
            part_align_nt: usize,
            down_ptr: Option<usize>,
            fmt: oxn::wfmt::DenseWFmt,
        }
        struct SinglePlan {
            id: Tid,
            native_fmt: Option<oxn::wfmt::DenseWFmt>,
            fmt: oxn::wfmt::DenseWFmt,
        }

        let mut place_dense = |ctx: &mut NpuCtx,
                               pairs: BTreeMap<(Tid, Tid), (usize, Option<Tid>)>,
                               mut singles: BTreeMap<Tid, usize>|
         -> Result<(), String> {
            // Group all dense linears by physical block index `blk` so every block's attention
            // and FFN (`gate+up` + `down`) are placed atomically together on the same session!
            let mut groups: BTreeMap<usize, BlockDenseGroup> = BTreeMap::new();
            for ((id_a, id_b), (blk, down_tid)) in pairs {
                if let Some(d_id) = down_tid {
                    if singles.remove(&d_id).is_some() {
                        groups
                            .entry(blk)
                            .or_default()
                            .ffn_pairs
                            .push((id_a, id_b, d_id));
                        continue;
                    }
                }
                groups.entry(blk).or_default().attn_pairs.push((id_a, id_b));
            }
            for (id, blk) in singles {
                groups.entry(blk).or_default().other_singles.push(id);
            }

            let build_fused_plan = |id_a: Tid,
                                    id_b: Tid,
                                    down_tid: Option<Tid>|
             -> Result<Option<FusedPlan>, String> {
                let ta = g
                    .header
                    .tensors
                    .get(id_a)
                    .ok_or("npu prefill: tensor index outside source")?;
                let tb = g
                    .header
                    .tensors
                    .get(id_b)
                    .ok_or("npu prefill: tensor index outside source")?;
                let wa = ws.get(id_a);
                let wb = ws.get(id_b);
                if ta.shape.len() != 2
                    || tb.shape.len() != 2
                    || wa.n_expert != 1
                    || wb.n_expert != 1
                    || wa.is_f32()
                    || wb.is_f32()
                    || wa.k != wb.k
                {
                    return Ok(None);
                }
                if ta.shape[0] != wa.k as u64
                    || ta.shape[1] != wa.rows as u64
                    || tb.shape[0] != wb.k as u64
                    || tb.shape[1] != wb.rows as u64
                {
                    return Err("npu prefill: source shape mismatch".into());
                }
                let native_pair = if native_quant_ok {
                    match (native_dense_fmt(wa.layout), native_dense_fmt(wb.layout)) {
                        (Some(fa), Some(fb))
                            if fa == fb
                                && wa.rows % 32 == 0
                                && wb.rows % 32 == 0
                                && wa.k % 256 == 0
                                && wa.expert_bytes() == (wa.rows / 32) * fa.strip_bytes(wa.k)
                                && wb.expert_bytes() == (wb.rows / 32) * fb.strip_bytes(wb.k) =>
                        {
                            Some(fa)
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                // W9-3 / Wave 11B: Interleave `[g_j, u_j]` 32-row tile pairs at load time (zero
                // duplicate weight copies!) whenever `OXN_GF_SWIGLU` (or Wave 11B `OXN_W8A8_F_SWIGLU`)
                // + `run_swiglu_and_down` statically qualify, aligning multi-slab splits to `chunk_nt`
                // so even `W8`/`Q8_0`/`W8A8` blocks satisfy `swiglu_down_blobs_ok`.
                let gu_kc = kc_for_limit(wa.k, kc_max);
                let gu_w8a8_swiglu_k_blk = if w8a8_active && swiglu_supported && down_tid.is_some()
                {
                    pick_w8a8_k_blk(wa.k, gu_kc, w8a8_cfg, vtcm_bytes, true)
                } else {
                    None
                };
                let gu_w8a8_plain_k_blk = if w8a8_active {
                    pick_w8a8_k_blk(wa.k, gu_kc, w8a8_cfg, vtcm_bytes, false)
                } else {
                    None
                };
                let (use_swiglu_interleave, part_align_nt, down_ptr) = if swiglu_supported {
                    if let Some(d_id) = down_tid {
                        let wd = ws.get(d_id);
                        let gu_fmt = if let Some(nf) = native_pair {
                            Some(nf)
                        } else if let Some(k_blk) = gu_w8a8_swiglu_k_blk {
                            Some(oxn::wfmt::DenseWFmt::W8A8 {
                                k_blk,
                                fwht64: w8a8_cfg.fwht64,
                                two_pass: w8a8_cfg.two_pass,
                            })
                        } else if !w8a8_active {
                            Some(oxn::wfmt::DenseWFmt::from(cfg.weights))
                        } else {
                            None
                        };
                        if let Some(gu_fmt) = gu_fmt {
                            let dn_kc = kc_for_limit(wd.k, kc_max);
                            let vtcm_ok = if gu_fmt.is_w8a8() {
                                // Already validated by `pick_w8a8_k_blk(..., true)`.
                                true
                            } else {
                                vtcm_bytes >= swiglu_gemm_vtcm_min(wa.k)
                            };
                            let shape_ok = wd.n_expert == 1
                                && !wd.is_f32()
                                && wa.rows == wb.rows
                                && wa.rows == wd.k
                                && wa.rows > 0
                                && wa.rows.is_multiple_of(32)
                                && wa.k > 0
                                && wa.k.is_multiple_of(32)
                                && wd.rows > 0
                                && wd.rows.is_multiple_of(32)
                                && gu_kc == wa.k
                                && dn_kc > 0
                                && wd.k.is_multiple_of(dn_kc)
                                && vtcm_ok;
                            if shape_ok {
                                let gu_strip = gu_fmt.strip_bytes(wa.k);
                                let gu_ntile_o = (wa.rows + wb.rows) / 32;
                                let gu_nt_max = max_blob
                                    .checked_div(gu_strip)
                                    .map_or(0, |v| v.min(gu_ntile_o));
                                let dn_nchunks = wd.k / dn_kc;
                                let chunk_nt = (2 * dn_kc) / 32;
                                let gu_nt_step = if gu_nt_max < gu_ntile_o
                                    && chunk_nt > 0
                                    && gu_nt_max >= chunk_nt
                                {
                                    (gu_nt_max / chunk_nt) * chunk_nt
                                } else {
                                    gu_nt_max
                                };
                                let blobs_aligned = if gu_fmt.is_w8a8() {
                                    // `NpuCtx::run_swiglu_and_down` requires exact W8A8 blob
                                    // boundaries (`b.ot0 == c * chunk_nt && b.nt == chunk_nt`).
                                    gu_nt_step == chunk_nt
                                } else {
                                    gu_nt_step > 0
                                        && (0..dn_nchunks).all(|c| {
                                            let ot0 = c * chunk_nt;
                                            let ot1 = ot0 + chunk_nt - 1;
                                            ot0 / gu_nt_step == ot1 / gu_nt_step
                                        })
                                };
                                if blobs_aligned {
                                    (true, chunk_nt.max(1), Some(wd.ptr))
                                } else {
                                    (false, 1, None)
                                }
                            } else {
                                (false, 1, None)
                            }
                        } else {
                            (false, 1, None)
                        }
                    } else {
                        (false, 1, None)
                    }
                } else {
                    (false, 1, None)
                };
                let fmt = if let Some(nf) = native_pair {
                    nf
                } else if use_swiglu_interleave {
                    if let Some(k_blk) = gu_w8a8_swiglu_k_blk {
                        oxn::wfmt::DenseWFmt::W8A8 {
                            k_blk,
                            fwht64: w8a8_cfg.fwht64,
                            two_pass: w8a8_cfg.two_pass,
                        }
                    } else {
                        oxn::wfmt::DenseWFmt::from(cfg.weights)
                    }
                } else if let Some(k_blk) = gu_w8a8_plain_k_blk {
                    oxn::wfmt::DenseWFmt::W8A8 {
                        k_blk,
                        fwht64: w8a8_cfg.fwht64,
                        two_pass: w8a8_cfg.two_pass,
                    }
                } else {
                    oxn::wfmt::DenseWFmt::from(cfg.weights)
                };
                Ok(Some(FusedPlan {
                    id_a,
                    id_b,
                    native_pair,
                    use_swiglu_interleave,
                    part_align_nt,
                    down_ptr,
                    fmt,
                }))
            };

            let build_single_plan = |id: Tid| -> Result<Option<SinglePlan>, String> {
                let t = g
                    .header
                    .tensors
                    .get(id)
                    .ok_or("npu prefill: tensor index outside source")?;
                let w = ws.get(id);
                if t.shape.len() != 2 || w.n_expert != 1 || w.is_f32() {
                    return Ok(None);
                }
                if t.shape[0] != w.k as u64 || t.shape[1] != w.rows as u64 {
                    return Err("npu prefill: source shape mismatch".into());
                }
                let native_fmt = if native_quant_ok {
                    native_dense_fmt(w.layout).filter(|&f| {
                        w.rows % 32 == 0
                            && w.k % 256 == 0
                            && w.expert_bytes() == (w.rows / 32) * f.strip_bytes(w.k)
                    })
                } else {
                    None
                };
                let fmt = if let Some(nf) = native_fmt {
                    nf
                } else if let Some(k_blk) = if w8a8_active {
                    pick_w8a8_k_blk(w.k, kc_for_limit(w.k, kc_max), w8a8_cfg, vtcm_bytes, false)
                } else {
                    None
                } {
                    oxn::wfmt::DenseWFmt::W8A8 {
                        k_blk,
                        fwht64: w8a8_cfg.fwht64,
                        two_pass: w8a8_cfg.two_pass,
                    }
                } else {
                    oxn::wfmt::DenseWFmt::from(cfg.weights)
                };
                Ok(Some(SinglePlan {
                    id,
                    native_fmt,
                    fmt,
                }))
            };

            let mut place_fused_one = |ctx: &mut NpuCtx,
                                       fp: &FusedPlan,
                                       pref: Option<usize>,
                                       force_no_swiglu: bool,
                                       skipped: &mut usize,
                                       native_quant_linears: &mut usize|
             -> Result<(), String> {
                let ta = &g.header.tensors[fp.id_a];
                let tb = &g.header.tensors[fp.id_b];
                let wa = ws.get(fp.id_a);
                let wb = ws.get(fp.id_b);
                let fused_name = format!("{}+{}.fused", ta.name, tb.name);
                let use_swiglu = fp.use_swiglu_interleave && !force_no_swiglu;
                let part_align_nt = if use_swiglu { fp.part_align_nt } else { 1 };
                let down_ptr = if use_swiglu { fp.down_ptr } else { None };
                let placed = if let Some(nfmt) = fp.native_pair {
                    let a_bytes = wa.expert_bytes();
                    let b_bytes = wb.expert_bytes();
                    let mut packed = vec![0u8; a_bytes + b_bytes];
                    // SAFETY: repacked WeightStore slices are immutable and exact length.
                    unsafe {
                        if use_swiglu {
                            let strip_bytes = nfmt.strip_bytes(wa.k);
                            let n_tiles = wa.rows / 32;
                            let src_a = wa.ptr as *const u8;
                            let src_b = wb.ptr as *const u8;
                            let dst = packed.as_mut_ptr();
                            for j in 0..n_tiles {
                                std::ptr::copy_nonoverlapping(
                                    src_a.add(j * strip_bytes),
                                    dst.add((2 * j) * strip_bytes),
                                    strip_bytes,
                                );
                                std::ptr::copy_nonoverlapping(
                                    src_b.add(j * strip_bytes),
                                    dst.add((2 * j + 1) * strip_bytes),
                                    strip_bytes,
                                );
                            }
                        } else {
                            std::ptr::copy_nonoverlapping(
                                wa.ptr as *const u8,
                                packed.as_mut_ptr(),
                                a_bytes,
                            );
                            std::ptr::copy_nonoverlapping(
                                wb.ptr as *const u8,
                                packed.as_mut_ptr().add(a_bytes),
                                b_bytes,
                            );
                        }
                    }
                    let res = ctx.add_linear_native_quant_on_session_aligned(
                        &fused_name,
                        &packed,
                        wa.rows + wb.rows,
                        wa.k,
                        nfmt,
                        pref,
                        part_align_nt,
                    )?;
                    if res.is_some() {
                        *native_quant_linears += 1;
                    }
                    res
                } else if use_swiglu {
                    let rows = InterleavedSwigluRows {
                        gate: GgufRows::new(ta, g.tensor_data(ta))?,
                        up: GgufRows::new(tb, g.tensor_data(tb))?,
                    };
                    if let oxn::wfmt::DenseWFmt::W8A8 {
                        k_blk,
                        fwht64,
                        two_pass,
                    } = fp.fmt
                    {
                        ctx.add_linear_w8a8_rows_on_session_aligned(
                            &fused_name,
                            &rows,
                            k_blk,
                            fwht64,
                            two_pass,
                            pref,
                            part_align_nt,
                        )?
                    } else {
                        ctx.add_linear_rows_w8_on_session_aligned(
                            &fused_name,
                            &rows,
                            pref,
                            part_align_nt,
                        )?
                    }
                } else {
                    let rows = ConcatWeightRows {
                        a: GgufRows::new(ta, g.tensor_data(ta))?,
                        b: GgufRows::new(tb, g.tensor_data(tb))?,
                    };
                    if let oxn::wfmt::DenseWFmt::W8A8 {
                        k_blk,
                        fwht64,
                        two_pass,
                    } = fp.fmt
                    {
                        ctx.add_linear_w8a8_rows_on_session(
                            &fused_name,
                            &rows,
                            k_blk,
                            fwht64,
                            two_pass,
                            pref,
                        )?
                    } else {
                        ctx.add_linear_rows_on_session(&fused_name, &rows, pref)?
                    }
                };
                match placed {
                    Some(lin) => {
                        if fused_linears
                            .insert(
                                (wa.ptr, wb.ptr),
                                FusedLinear {
                                    lin,
                                    o_a: wa.rows,
                                    o_b: wb.rows,
                                    swiglu_interleaved: use_swiglu,
                                    down_ptr,
                                },
                            )
                            .is_some()
                        {
                            return Err("npu prefill: aliased fused CPU tensors".into());
                        }
                    }
                    None => {
                        *skipped += 2;
                    }
                }
                g.release_range(ta, 0, ta.bytes() as usize);
                g.drop_cache(ta);
                g.release_range(tb, 0, tb.bytes() as usize);
                g.drop_cache(tb);
                Ok(())
            };

            let mut place_single_one = |ctx: &mut NpuCtx,
                                        sp: &SinglePlan,
                                        pref: Option<usize>,
                                        skipped: &mut usize,
                                        native_quant_linears: &mut usize|
             -> Result<(), String> {
                let t = &g.header.tensors[sp.id];
                let w = ws.get(sp.id);
                let placed = if let Some(nfmt) = sp.native_fmt {
                    // SAFETY: repacked WeightStore slice is immutable and exact length.
                    let packed =
                        unsafe { std::slice::from_raw_parts(w.ptr as *const u8, w.expert_bytes()) };
                    let res = ctx.add_linear_native_quant_on_session(
                        &t.name, packed, w.rows, w.k, nfmt, pref,
                    )?;
                    if res.is_some() {
                        *native_quant_linears += 1;
                    }
                    res
                } else {
                    let rows = GgufRows::new(t, g.tensor_data(t))?;
                    if let oxn::wfmt::DenseWFmt::W8A8 {
                        k_blk,
                        fwht64,
                        two_pass,
                    } = sp.fmt
                    {
                        ctx.add_linear_w8a8_rows_on_session(
                            &t.name, &rows, k_blk, fwht64, two_pass, pref,
                        )?
                    } else {
                        ctx.add_linear_rows_on_session(&t.name, &rows, pref)?
                    }
                };
                match placed {
                    Some(l) => {
                        if cfg.audit_original {
                            let rows = GgufRows::new(t, g.tensor_data(t))?;
                            audit.insert(w.ptr, AuditRows::prepare(&t.name, &rows)?);
                        }
                        if linears.insert(w.ptr, l).is_some() {
                            return Err("npu prefill: aliased CPU tensors".into());
                        }
                    }
                    None => *skipped += 1,
                }
                g.release_range(t, 0, t.bytes() as usize);
                g.drop_cache(t);
                Ok(())
            };

            for (blk, group) in groups {
                let mut attn_plans: Vec<FusedPlan> = Vec::with_capacity(group.attn_pairs.len());
                let mut single_tids: Vec<Tid> = group.other_singles;
                let mut ffn_plans: Vec<(FusedPlan, Option<SinglePlan>)> =
                    Vec::with_capacity(group.ffn_pairs.len());

                for (id_a, id_b) in group.attn_pairs {
                    match build_fused_plan(id_a, id_b, None)? {
                        Some(fp) => attn_plans.push(fp),
                        None => {
                            single_tids.push(id_a);
                            single_tids.push(id_b);
                        }
                    }
                }
                for (g_id, u_id, d_id) in group.ffn_pairs {
                    match build_fused_plan(g_id, u_id, Some(d_id))? {
                        Some(fp) => {
                            let dn = build_single_plan(d_id)?;
                            if dn.is_none() {
                                skipped += 1;
                            }
                            ffn_plans.push((fp, dn));
                        }
                        None => {
                            single_tids.push(g_id);
                            single_tids.push(u_id);
                            single_tids.push(d_id);
                        }
                    }
                }
                let mut single_plans: Vec<SinglePlan> = Vec::with_capacity(single_tids.len());
                for id in single_tids {
                    match build_single_plan(id)? {
                        Some(sp) => single_plans.push(sp),
                        None => skipped += 1,
                    }
                }

                let pref = if ns > 1 {
                    Some(sess_for_blk(blk))
                } else {
                    None
                };

                let push_fused_blobs = |ctx: &NpuCtx, fp: &FusedPlan, out: &mut Vec<usize>| {
                    let wa = ws.get(fp.id_a);
                    let wb = ws.get(fp.id_b);
                    if let Some(lens) =
                        ctx.linear_blob_lens(wa.rows + wb.rows, wa.k, fp.fmt, fp.part_align_nt)
                    {
                        out.extend(lens);
                    }
                };
                let push_single_blobs = |ctx: &NpuCtx, sp: &SinglePlan, out: &mut Vec<usize>| {
                    let w = ws.get(sp.id);
                    if let Some(lens) = ctx.linear_blob_lens(w.rows, w.k, sp.fmt, 1) {
                        out.extend(lens);
                    }
                };

                if ns > 1 {
                    // First try to reserve ONE session for the entire physical block (attention +
                    // FFN) so `batch_qkv`, `OXN_GF_SWIGLU`, and zero mid-layer `HOLD` handoffs
                    // are structurally guaranteed together.
                    let mut block_blobs = Vec::new();
                    for fp in &attn_plans {
                        push_fused_blobs(ctx, fp, &mut block_blobs);
                    }
                    for sp in &single_plans {
                        push_single_blobs(ctx, sp, &mut block_blobs);
                    }
                    for (fp, dn_opt) in &ffn_plans {
                        push_fused_blobs(ctx, fp, &mut block_blobs);
                        if let Some(dn) = dn_opt {
                            push_single_blobs(ctx, dn, &mut block_blobs);
                        }
                    }

                    if !block_blobs.is_empty() {
                        if let Ok(Some(blk_sess)) =
                            ctx.reserve_session_for_blobs(pref, &block_blobs)
                        {
                            for fp in &attn_plans {
                                place_fused_one(
                                    ctx,
                                    fp,
                                    Some(blk_sess),
                                    false,
                                    &mut skipped,
                                    &mut native_quant_linears,
                                )?;
                            }
                            for sp in &single_plans {
                                place_single_one(
                                    ctx,
                                    sp,
                                    Some(blk_sess),
                                    &mut skipped,
                                    &mut native_quant_linears,
                                )?;
                            }
                            for (fp, dn_opt) in &ffn_plans {
                                place_fused_one(
                                    ctx,
                                    fp,
                                    Some(blk_sess),
                                    false,
                                    &mut skipped,
                                    &mut native_quant_linears,
                                )?;
                                if let Some(dn) = dn_opt {
                                    place_single_one(
                                        ctx,
                                        dn,
                                        Some(blk_sess),
                                        &mut skipped,
                                        &mut native_quant_linears,
                                    )?;
                                }
                            }
                            continue;
                        }
                    }

                    // Fallback if the whole block couldn't fit on any single session: place
                    // attention/other linears first, then atomically reserve each `(gate+up, down)`
                    // pair on a single session so `gate_up.session == down.session` still holds!
                    for fp in &attn_plans {
                        place_fused_one(
                            ctx,
                            fp,
                            pref,
                            false,
                            &mut skipped,
                            &mut native_quant_linears,
                        )?;
                    }
                    for sp in &single_plans {
                        place_single_one(ctx, sp, pref, &mut skipped, &mut native_quant_linears)?;
                    }
                    for (fp, dn_opt) in &ffn_plans {
                        if let Some(dn) = dn_opt {
                            let mut ffn_blobs = Vec::new();
                            push_fused_blobs(ctx, fp, &mut ffn_blobs);
                            push_single_blobs(ctx, dn, &mut ffn_blobs);
                            if !ffn_blobs.is_empty() {
                                match ctx.reserve_session_for_blobs(pref, &ffn_blobs)? {
                                    Some(ffn_sess) => {
                                        place_fused_one(
                                            ctx,
                                            fp,
                                            Some(ffn_sess),
                                            false,
                                            &mut skipped,
                                            &mut native_quant_linears,
                                        )?;
                                        place_single_one(
                                            ctx,
                                            dn,
                                            Some(ffn_sess),
                                            &mut skipped,
                                            &mut native_quant_linears,
                                        )?;
                                    }
                                    None => {
                                        // Budget cap prevents co-locating `(gate+up, down)` on any
                                        // single session; disable SwiGLU interleave cleanly.
                                        place_fused_one(
                                            ctx,
                                            fp,
                                            pref,
                                            true,
                                            &mut skipped,
                                            &mut native_quant_linears,
                                        )?;
                                        place_single_one(
                                            ctx,
                                            dn,
                                            pref,
                                            &mut skipped,
                                            &mut native_quant_linears,
                                        )?;
                                    }
                                }
                            } else {
                                place_fused_one(
                                    ctx,
                                    fp,
                                    pref,
                                    true,
                                    &mut skipped,
                                    &mut native_quant_linears,
                                )?;
                                place_single_one(
                                    ctx,
                                    dn,
                                    pref,
                                    &mut skipped,
                                    &mut native_quant_linears,
                                )?;
                            }
                        } else {
                            place_fused_one(
                                ctx,
                                fp,
                                pref,
                                true,
                                &mut skipped,
                                &mut native_quant_linears,
                            )?;
                        }
                    }
                } else {
                    for fp in &attn_plans {
                        place_fused_one(
                            ctx,
                            fp,
                            None,
                            false,
                            &mut skipped,
                            &mut native_quant_linears,
                        )?;
                    }
                    for sp in &single_plans {
                        place_single_one(ctx, sp, None, &mut skipped, &mut native_quant_linears)?;
                    }
                    for (fp, dn_opt) in &ffn_plans {
                        place_fused_one(
                            ctx,
                            fp,
                            None,
                            false,
                            &mut skipped,
                            &mut native_quant_linears,
                        )?;
                        if let Some(dn) = dn_opt {
                            place_single_one(
                                ctx,
                                dn,
                                None,
                                &mut skipped,
                                &mut native_quant_linears,
                            )?;
                        }
                    }
                }
            }
            Ok(())
        };

        // Place attention and non-Q6K dense linears first.
        place_dense(&mut ctx, fused_pairs, single_ids)?;

        // Zero-copy native Q6_K dense FFN placement via `OXN_OP_MOE_FFN` (`MOE_KIND_Q6K_8X8`):
        // splits `FF = e_slices * ff_slice` (e.g. Nanbeige4.3-3B `10752 = 3 * 3584`) into `E`
        // slices packed in power-of-2-capped `rpcmem` slabs (`<= 64 MiB`, falling back to
        // `<= 32 MiB`) partitioned across contiguous session ranges `sess_for_blk(blk)` with
        // per-session power-of-2 `DenseQ6kStaging` (zero host SwiGLU traffic across `ns >= 1`).
        let mut dense_q6k_staging: Vec<Option<DenseQ6kStaging>> = vec![None; ns];
        let mut dense_q6k_layers: HashMap<(usize, usize, usize), DenseQ6kLayer> = HashMap::new();
        if let (Some((e_slices, ff_slice)), false) =
            (dense_q6k_plan, dense_q6k_candidates.is_empty())
        {
            let k = plan.desc.n_embd;
            let ff = plan.desc.ff_dense;
            let gate_mat_bytes =
                oxn::moe_matrix_bytes(oxn::MOE_KIND_Q6K_8X8, ff_slice as u32, k as u32);
            let down_mat_bytes =
                oxn::moe_matrix_bytes(oxn::MOE_KIND_Q6K_8X8, k as u32, ff_slice as u32);
            let slice_bytes = (2 * gate_mat_bytes + down_mat_bytes).div_ceil(4096) * 4096;
            let tile_row_bytes = (k / 32) * 2048;
            let mut max_r_tiles = 16usize;
            while max_r_tiles > 8 && (e_slices * max_r_tiles * tile_row_bytes) > (16usize << 20) {
                max_r_tiles /= 2;
            }
            // Strict power-of-2 staging sizes avoid Linux `iommu_dma_alloc_iova` rounding waste.
            let x_bytes = (max_r_tiles * tile_row_bytes).max(4096).next_power_of_two();
            let y_bytes = (e_slices * max_r_tiles * tile_row_bytes)
                .max(4096)
                .next_power_of_two();
            let d_bytes = 64usize << 10;

            let mut per_sess: Vec<Vec<((Tid, Tid, Tid), usize)>> = vec![Vec::new(); ns];
            for (&ids, &blk) in &dense_q6k_candidates {
                per_sess[sess_for_blk(blk)].push((ids, blk));
            }

            let mut fb_pairs = BTreeMap::new();
            let mut fb_singles = BTreeMap::new();
            let mut total_slabs = 0usize;
            let mut active_sessions = 0usize;

            for (s_idx, items) in per_sess.into_iter().enumerate() {
                if items.is_empty() {
                    continue;
                }
                let sess_slices = items.len() * e_slices;
                let reserved = pd_usage.reserved_bytes(s_idx);
                let used_slots = pd_usage.used_slots(s_idx);
                // Reserve 1 FastRPC slot per session for lazy `OXN_OP_BATCH` command buffer.
                let avail_slots = oxn::MAX_SLOTS.saturating_sub(1).saturating_sub(used_slots);
                let avail_bytes = MAX_PD_BYTES.saturating_sub(reserved);
                let min_slab_cap = slice_bytes.next_power_of_two();
                let slab_cap_64 = (64usize << 20).max(min_slab_cap);
                let slabs_at_64 = sess_slices.div_ceil((slab_cap_64 / slice_bytes).max(1));
                let slab_cap = if ns > 1 || (3 + slabs_at_64 <= avail_slots) {
                    slab_cap_64
                } else {
                    MAX_HOT_SLAB_BYTES.max(min_slab_cap)
                };
                let min_slabs = sess_slices.div_ceil((slab_cap / slice_bytes).max(1));
                let total_need = x_bytes + y_bytes + d_bytes + sess_slices * slice_bytes;
                let fits_pd = total_need <= avail_bytes && (3 + min_slabs) <= avail_slots;
                if fits_pd {
                    let stage_res =
                        (|| -> Result<(DenseQ6kStaging, Vec<(oxn::Buf, usize)>), String> {
                            let x = ctx.alloc_aux_buf(s_idx, x_bytes)?;
                            let y = ctx.alloc_aux_buf(s_idx, y_bytes)?;
                            let d = ctx.alloc_aux_buf(s_idx, d_bytes)?;
                            let mut slabs: Vec<(oxn::Buf, usize)> = Vec::new();
                            let mut cur_cap = slab_cap;
                            let mut rem = sess_slices;
                            while rem > 0 {
                                let per_slab = (cur_cap / slice_bytes).max(1);
                                let cnt = rem.min(per_slab);
                                let sz = cnt * slice_bytes;
                                match ctx.alloc_aux_buf(s_idx, sz) {
                                    Ok(buf) => {
                                        slabs.push((buf, cnt));
                                        rem -= cnt;
                                    }
                                    Err(e) => {
                                        let next_cap =
                                            (cur_cap / 2).max(32usize << 20).max(min_slab_cap);
                                        let next_per_slab = (next_cap / slice_bytes).max(1);
                                        let rem_slots = oxn::MAX_SLOTS
                                            .saturating_sub(pd_usage.used_slots(s_idx));
                                        let need_slots = rem.div_ceil(next_per_slab);
                                        if cnt > 1 && next_per_slab < cnt && need_slots <= rem_slots
                                        {
                                            cur_cap = next_cap;
                                            continue;
                                        }
                                        return Err(e);
                                    }
                                }
                            }
                            Ok((
                                DenseQ6kStaging {
                                    x,
                                    y,
                                    d,
                                    max_r_tiles,
                                },
                                slabs,
                            ))
                        })();
                    match stage_res {
                        Ok((stg, slabs)) => {
                            total_slabs += slabs.len();
                            active_sessions += 1;
                            let mut slab_idx = 0usize;
                            let mut slice_in_slab = 0usize;
                            for &((g_id, u_id, d_id), _) in &items {
                                let wg = *ws.get(g_id);
                                let wu = *ws.get(u_id);
                                let wd = *ws.get(d_id);
                                let mut slices = Vec::with_capacity(e_slices);
                                for s in 0..e_slices {
                                    while slice_in_slab >= slabs[slab_idx].1 {
                                        slab_idx += 1;
                                        slice_in_slab = 0;
                                    }
                                    let slab = slabs[slab_idx].0;
                                    let off = slice_in_slab * slice_bytes;
                                    // SAFETY: `off + slice_bytes <= slab.len`.
                                    unsafe {
                                        copy_dense_q6k_slice(
                                            slab.ptr.add(off),
                                            wg,
                                            wu,
                                            wd,
                                            k,
                                            ff,
                                            ff_slice,
                                            s,
                                        );
                                    }
                                    slices.push((slab.slot, off as u32));
                                    slice_in_slab += 1;
                                }
                                dense_q6k_layers.insert(
                                    (wg.ptr, wu.ptr, wd.ptr),
                                    DenseQ6kLayer {
                                        session: s_idx,
                                        ff_slice,
                                        e_slices,
                                        slices,
                                    },
                                );
                            }
                            dense_q6k_staging[s_idx] = Some(stg);
                            continue;
                        }
                        Err(e) => {
                            // Propagate FastRPC capacity exhaustion so callers (e.g. oxe-server)
                            // cleanly tear down and expand to more CDSP sessions instead of falling
                            // back to larger W8 weights on an already-full PD.
                            let is_cap_err = e.contains("fastrpc_mmap")
                                || e.contains("rpcmem_alloc")
                                || e.contains("FastRPC table");
                            if is_cap_err {
                                return Err(e);
                            }
                            eprintln!(
                                "oxe: npu-prefill Q6_K dense FFN session {s_idx} skipped ({e}); falling back to W8 dense FFN"
                            );
                        }
                    }
                }
                sched::forbid_fallback("Q6_K dense FFN to W8");
                for ((g_id, u_id, d_id), blk) in items {
                    fb_pairs.entry((g_id, u_id)).or_insert((blk, Some(d_id)));
                    fb_singles.entry(d_id).or_insert(blk);
                }
            }
            if !dense_q6k_layers.is_empty() {
                let max_pd_bytes = (0..ns)
                    .map(|s| pd_usage.reserved_bytes(s))
                    .max()
                    .unwrap_or(0);
                let max_pd_slots = (0..ns).map(|s| pd_usage.used_slots(s)).max().unwrap_or(0);
                eprintln!(
                    "oxe: npu-prefill native Q6_K dense FFN via OXN_OP_MOE_FFN ({} blocks x {} slices of FF={}, {} slabs across {}/{} sessions, max PD {:.2}/{:.2} MiB, {}/{} slots)",
                    dense_q6k_layers.len(),
                    e_slices,
                    ff_slice,
                    total_slabs,
                    active_sessions,
                    ns,
                    max_pd_bytes as f64 / (1024.0 * 1024.0),
                    MAX_PD_BYTES as f64 / (1024.0 * 1024.0),
                    max_pd_slots,
                    oxn::MAX_SLOTS,
                );
            }
            if !fb_pairs.is_empty() || !fb_singles.is_empty() {
                place_dense(&mut ctx, fb_pairs, fb_singles)?;
            }
        }
        if linears.is_empty() && fused_linears.is_empty() && dense_q6k_layers.is_empty() {
            return Err("npu prefill: no eligible linears".into());
        }

        // Allocate one command mapping per session (16 KiB Wave 16, 4 KiB legacy)
        // BEFORE optional MoE / hot-expert slabs so batching is never starved by hot-tier growth,
        // sharing the exact same FastRPC slot with `NpuCtx::run` / `run_swiglu_and_down`.
        // Refusal never poisons the session (falls back cleanly to per-blob `ctx.run`).
        let mut cmd_bufs: Vec<Option<oxn::Buf>> = vec![None; ns];
        if batch_supported {
            for (s_idx, entry) in cmd_bufs.iter_mut().enumerate() {
                if pd_usage.out_buf(s_idx).is_some() {
                    if let Ok(buf) = ctx.alloc_batch_cmd_buf(s_idx) {
                        *entry = Some(buf);
                    }
                }
            }
        }
        let cmd_bufs = Arc::new(cmd_bufs);

        // Wave 10: Allocate at most 1 compact shared `attn_kv` staging slot per session ONLY when
        // the loaded DSP skeleton advertises `CAP_ATTN` and supports the model’s head dimension for
        // attention layers (`Q`/`Gate` reuse `act[0]`/`act[1]`, `O` reuses `sess.out`).
        // Refusal never poisons the session (cleanly falls back to Adreno `vk_attn` / CPU).
        let mut attn_kv_bufs: Vec<Option<oxn::Buf>> = vec![None; ns];
        let has_attn_hd = (plan.desc.head_dim == oxn::ATTN_HEAD_DIM_SUPPORTED as usize
            || (attn_v2_supported && oxn::attn_head_dim_supported(plan.desc.head_dim as u32)))
            && plan
                .desc
                .layers
                .contains(&crate::desc::LayerKind::Attention);
        if attn_supported && attn_mode != NpuAttnMode::Off && has_attn_hd {
            let moe = plan.desc.has_moe_ffn() && plan.desc.n_embd >= 1024;
            let purwa = moe && multipd::calibrated_x_plus();
            let layout = AttnKvLayout::new(
                plan.n_kv.min(ATTN_MAX_KV),
                plan.desc.n_head_kv,
                plan.desc.head_dim,
                cfg.attn_kv_q8 && attn_v2_supported,
            );
            for (s_idx, entry) in attn_kv_bufs.iter_mut().enumerate() {
                let slots = pd_usage.used_slots(s_idx);
                if pd_usage.out_buf(s_idx).is_none() || slots >= oxn::MAX_SLOTS - 1 {
                    continue;
                }
                let (kv_pref, kv_min) = if plan.desc.n_embd < 1024 {
                    (4usize << 20, 1usize << 20)
                } else if moe {
                    let want = layout
                        .as_ref()
                        .map_or(0, |kv| kv.bytes.div_ceil(4096) * 4096);
                    let Some(bytes) = moe_attn_budget(
                        want.max(4 << 20),
                        pd_usage.reserved_bytes(s_idx),
                        slots,
                        purwa,
                    ) else {
                        continue;
                    };
                    (bytes, 4usize << 20)
                } else {
                    (32usize << 20, 8usize << 20)
                };
                if let Ok(buf) = ctx.alloc_aux_buf_adaptive(s_idx, kv_pref, kv_min) {
                    *entry = Some(buf);
                }
            }
        }

        // Stage 2: Allocate per-session coalesced `MoeStaging` (`xyd` + `w` = 2 FastRPC slots)
        // and per-session zero-copy `rpcmem` hot-expert tiers so multi-PD (`ns >= 2`) keeps every
        // layer's dense + attention + MoE + hot-expert slabs on its own contiguous CDSP session!
        // Refusal of optional MoE or hot-tier buffers NEVER poisons the dense NPU session.
        let mut moe: Vec<Option<MoeStaging>> = vec![None; ns];
        if moe_supported {
            for s in 0..ns {
                let sess_has_moe = moe_layers
                    .iter()
                    .enumerate()
                    .any(|(il, meta)| meta.is_some() && sess_for_blk(il % n_phys_blocks) == s);
                if !sess_has_moe {
                    continue;
                }
                // Strict power-of-2 sizes eliminate Linux `iommu_dma_alloc_iova` rounding waste and
                // pack `x`, `y`, and `d` (`64 KiB` tail) into ONE FastRPC buffer `xyd` alongside `w`.
                // v0.5.18: lift `xyd_pref` to `64 MiB` (`y_half = 16 MiB = 128` R-tiles/wave) when
                // PD headroom permits, scaling down cleanly via `alloc_aux_buf_adaptive` if tight!
                let (xyd_pref, xyd_min, w_pref, w_min) = if plan.desc.n_embd < 2048 {
                    (8usize << 20, 8usize << 20, 16usize << 20, 8usize << 20)
                } else if plan.desc.n_embd <= 4096 {
                    let pd_headroom_ok =
                        pd_usage.reserved_bytes(s).saturating_add(96usize << 20) <= HOT_TIER_PD_CAP;
                    let xyd_p = if pd_headroom_ok {
                        64usize << 20
                    } else {
                        32usize << 20
                    };
                    let w_p = if ns >= 2 {
                        16usize << 20
                    } else {
                        32usize << 20
                    };
                    (xyd_p, 16usize << 20, w_p, 16usize << 20)
                } else {
                    (64usize << 20, 32usize << 20, 64usize << 20, 32usize << 20)
                };
                let alloc_res = (|| -> Result<MoeStaging, String> {
                    let xyd = ctx.alloc_aux_buf_adaptive(s, xyd_pref, xyd_min)?;
                    let w = match ctx.alloc_aux_buf_adaptive(s, w_pref, w_min) {
                        Ok(buf) => buf,
                        Err(e) => {
                            let _ = ctx.free_aux_buf(xyd);
                            return Err(e);
                        }
                    };
                    MoeStaging::coalesced_xyd(w, xyd)
                })();
                match alloc_res {
                    Ok(m) => moe[s] = Some(m),
                    Err(e) => {
                        eprintln!(
                            "oxe: npu-prefill MoE staging skipped on session {s} ({e}); dense-only on session {s}"
                        );
                    }
                }
            }
        }
        let any_moe_staging = moe.iter().any(Option::is_some);
        #[cfg(feature = "npu-device")]
        if guarded_dma
            && ns > 1
            && moe_layers.iter().enumerate().any(|(layer, meta)| {
                meta.is_some() && moe[sess_for_blk(layer % n_phys_blocks)].is_none()
            })
        {
            return Err("npu prefill: rpcmem_alloc could not stage MoE on every PD".into());
        }

        let mut hot_caches: Vec<Option<UnsafeCell<LayerHotCache>>> =
            (0..plan.layers.len()).map(|_| None).collect();
        let mut layer_windows: Vec<Option<UnsafeCell<LayerWindowCache>>> =
            (0..ns).map(|_| None).collect();
        let mut moe_hot_slabs = 0usize;
        let mut moe_hot_bytes = 0usize;
        let mut moe_window_slots = 0usize;
        let mut moe_window_banks = 0usize;

        #[cfg(feature = "npu-device")]
        let margins = multipd::weight_margins(ws);
        #[cfg(feature = "npu-device")]
        let snap_mini_w4a8 = plan.desc.arch == "minicpm5_moe"
            && (multipd::calibrated_x_plus() || x_elite)
            && moe_w4a8_active;
        #[cfg(feature = "npu-device")]
        let mirror_budget = |target| {
            if guarded_dma {
                multipd::available_after_weights(margins)
                    .and_then(|free| {
                        if snap_mini_w4a8 {
                            Some(multipd::w4a8_mirror_budget(free, cfg.kv_reserve, target))
                        } else {
                            multipd::surplus(free, cfg.kv_reserve)
                        }
                    })
                    .unwrap_or_default()
            } else {
                usize::MAX
            }
        };
        #[cfg(not(feature = "npu-device"))]
        let mirror_budget = |_| usize::MAX;
        // Assess coverage once, before charging any hot slabs. Later
        // allocations still check the live limits through remaining().
        let target = if moe_w4a8_active && plan.n_kv > 16_384 {
            estimate_moe_w4a8_weight_bytes(plan)
                .saturating_mul(95)
                .div_ceil(100)
        } else {
            0
        };
        let initial_spare = mirror_budget(target);
        let initial_dma = pd_usage.total_reserved_bytes();
        // The cgroup charge can lag FastRPC. Count actual mappings even if
        // packing stopped early, without charging any unused PD allowance.
        let remaining = || pd_usage.mirror_remaining(initial_dma, initial_spare, mirror_budget(0));
        let allocate_mirror = |session, bytes| {
            if bytes > remaining() {
                return Err(String::from(
                    "CPU and KV headroom changed during hot-tier admission",
                ));
            }
            ctx.alloc_aux_buf(session, bytes)
        };
        let mut allocated_slices: Vec<(usize, Vec<MoeHotSlice>)> = Vec::new();
        if any_moe_staging && moe_slab_supported {
            let max_slots = plan.desc.n_expert + 1;
            let n_exp = plan.desc.n_expert;
            let mut demand = vec![0usize; ns];
            for (l, meta) in moe_layers.iter().enumerate() {
                if let Some(meta) = meta {
                    let bytes = meta.exp_w_bytes.div_ceil(4096) * 4096;
                    let session = sess_for_blk(l % n_phys_blocks);
                    demand[session] =
                        demand[session].saturating_add(bytes.saturating_mul(max_slots));
                }
            }
            for s in 0..ns {
                if moe[s].is_none() {
                    continue;
                }
                let eligible: Vec<(usize, usize)> = moe_layers
                    .iter()
                    .enumerate()
                    .filter_map(|(il, meta)| {
                        if sess_for_blk(il % n_phys_blocks) != s {
                            return None;
                        }
                        meta.map(|m| (il, m.exp_w_bytes.div_ceil(4096) * 4096))
                    })
                    .collect();
                if eligible.is_empty() {
                    continue;
                }
                let slot_bytes_vec: Vec<usize> = eligible.iter().map(|&(_, b)| b).collect();
                let sum_slot: usize = slot_bytes_vec.iter().copied().sum();
                let max_layer_slot = slot_bytes_vec.iter().copied().max().unwrap_or(0);
                let reserved = pd_usage.reserved_bytes(s);
                let used_slots = pd_usage.used_slots(s);
                let limit = if calibrated && s == 0 {
                    multipd::FIRST_PD_CAP
                } else {
                    HOT_TIER_PD_CAP
                };
                let cap = limit.saturating_sub(reserved);
                let free = remaining();
                let needed = demand[s..]
                    .iter()
                    .copied()
                    .fold(0usize, usize::saturating_add);
                let share = if moe_w4a8_active && free >= needed {
                    // Preserve enough for every later PD, including the
                    // larger partitions on the calibrated three-PD layout.
                    free - (needed - demand[s])
                } else {
                    free / (ns - s)
                };
                let avail_bytes = cap.min(share);
                if avail_bytes < cap {
                    eprintln!("oxe: pressure limiting PD {s} hot tier to {} MiB after CPU, KV and host reserve",avail_bytes >> 20);
                }
                // Leave one slot available even when a command buffer is already mapped.
                let avail_slots = oxn::MAX_SLOTS.saturating_sub(1).saturating_sub(used_slots);
                let total_need_bytes = sum_slot.saturating_mul(max_slots);
                let max_useful_bytes = total_need_bytes.min(avail_bytes);

                if sum_slot == 0 || avail_slots == 0 || avail_bytes < sum_slot {
                    continue;
                }
                if max_useful_bytes <= (32usize << 20) {
                    // Compact fast path for small models / unit tests: pack tightly into <= 32 MiB
                    // power-of-2-capped slabs without over-allocating a 16/32 MiB pool.
                    let (hot_n, slabs) = plan_hot_slabs_bfd(
                        &slot_bytes_vec,
                        max_slots,
                        avail_bytes,
                        avail_slots,
                        (32usize << 20).min(oxn::MAX_SLOT_BYTES),
                    );
                    if hot_n > 0 && !slabs.is_empty() {
                        let mut pool_bufs: Vec<oxn::Buf> = Vec::with_capacity(slabs.len());
                        let mut pool_lens: Vec<usize> = Vec::with_capacity(slabs.len());
                        for (slab_bytes, _) in &slabs {
                            match allocate_mirror(s, *slab_bytes) {
                                Ok(buf) => {
                                    pool_bufs.push(buf);
                                    pool_lens.push(*slab_bytes);
                                }
                                Err(e) => {
                                    eprintln!(
                                        "oxe: npu-prefill hot-expert slab ({slab_bytes} B, sess {s}) stopped ({e}); keeping {} allocated slabs",
                                        pool_bufs.len()
                                    );
                                    break;
                                }
                            }
                        }
                        let (fit_n, per_layer_segs) =
                            pack_hot_slabs_multi_slice(&slot_bytes_vec, max_slots, &pool_lens);
                        if fit_n > 0 {
                            moe_hot_slabs += pool_bufs.len();
                            moe_hot_bytes += pool_lens.iter().copied().sum::<usize>();
                            for (ei, segs) in per_layer_segs.into_iter().enumerate() {
                                let (il, sb) = eligible[ei];
                                let mut slices = Vec::with_capacity(segs.len());
                                for (bi, off, count) in segs {
                                    let buf = pool_bufs[bi];
                                    // SAFETY: `off + count * sb <= buf.len`.
                                    let ptr = unsafe { buf.ptr.add(off) };
                                    slices.push(MoeHotSlice {
                                        slab_slot: buf.slot,
                                        slab_off: off as u32,
                                        ptr,
                                        slots: count,
                                        slot_bytes: sb,
                                    });
                                }
                                allocated_slices.push((il, slices));
                            }
                        }
                    }
                } else {
                    let pool_bufs = allocate_hot_pool(
                        ns,
                        calibrated && s == 0,
                        &slot_bytes_vec,
                        max_slots,
                        avail_slots,
                        avail_bytes,
                        |bytes| allocate_mirror(s, bytes),
                    );
                    let pool_lens: Vec<_> = pool_bufs.iter().map(|b| b.len).collect();
                    let pool_bytes: usize = pool_lens.iter().sum();
                    if !pool_bufs.is_empty() {
                        let full_hot_n =
                            pack_hot_slabs_multi_slice(&slot_bytes_vec, max_slots, &pool_lens).0;
                        let near_full_resident =
                            full_hot_n.saturating_mul(100) >= max_slots.saturating_mul(95);
                        let (hot_lens, window) = if full_hot_n < max_slots
                            && !(ns >= 4 && plan.desc.arch == "minicpm5_moe" && full_hot_n >= 140)
                            && !near_full_resident
                        {
                            layer_window_plan(
                                &pool_lens,
                                &slot_bytes_vec,
                                n_exp,
                                moe_w4a8_active
                                    && native_multi_pd_eligible(&plan.desc)
                                    && multipd::calibrated_x_plus(),
                            )
                        } else {
                            (pool_lens, Vec::new())
                        };
                        if !window.is_empty() {
                            let mut slots = Vec::with_capacity(window.len());
                            for (i, off) in window {
                                let b = pool_bufs[i];
                                debug_assert!(off >= hot_lens[i] && off + max_layer_slot <= b.len);
                                // SAFETY: each planned offset addresses a distinct complete
                                // slot past the hot prefix and inside this live mapping.
                                slots.push((b.slot, off as u32, unsafe { b.ptr.add(off) }));
                            }
                            let bank = LayerWindowBank::new(slots, max_layer_slot, n_exp);
                            moe_window_banks += 1;
                            moe_window_slots = moe_window_slots.max(bank.capacity());
                            layer_windows[s] =
                                Some(UnsafeCell::new(LayerWindowCache::new(vec![bank])));
                        }
                        let (fit_n, per_layer_segs) =
                            pack_hot_slabs_multi_slice(&slot_bytes_vec, max_slots, &hot_lens);
                        if fit_n > 0 {
                            moe_hot_slabs += hot_lens.iter().filter(|&&b| b > 0).count();
                            moe_hot_bytes += pool_bytes;
                            for (ei, segs) in per_layer_segs.into_iter().enumerate() {
                                let (il, sb) = eligible[ei];
                                let mut slices = Vec::with_capacity(segs.len());
                                for (bi, off, count) in segs {
                                    let buf = pool_bufs[bi];
                                    // SAFETY: `off + count * sb <= buf.len`.
                                    let ptr = unsafe { buf.ptr.add(off) };
                                    slices.push(MoeHotSlice {
                                        slab_slot: buf.slot,
                                        slab_off: off as u32,
                                        ptr,
                                        slots: count,
                                        slot_bytes: sb,
                                    });
                                }
                                allocated_slices.push((il, slices));
                            }
                        } else {
                            // Even if total allocated pool < 1 full slot across every layer,
                            // greedily assign slot 0 (`shexp`) to as many layers as fit so zero
                            // allocated slabs are ever leaked.
                            let mut used = vec![0usize; hot_lens.len()];
                            let mut any_greedy = false;
                            for &(il, sb) in &eligible {
                                if let Some((bi, _)) = hot_lens
                                    .iter()
                                    .enumerate()
                                    .find(|&(bi, &cap)| used[bi] + sb <= cap)
                                {
                                    let off = used[bi];
                                    used[bi] += sb;
                                    let buf = pool_bufs[bi];
                                    // SAFETY: `off + sb <= buf.len`.
                                    let ptr = unsafe { buf.ptr.add(off) };
                                    allocated_slices.push((
                                        il,
                                        vec![MoeHotSlice {
                                            slab_slot: buf.slot,
                                            slab_off: off as u32,
                                            ptr,
                                            slots: 1,
                                            slot_bytes: sb,
                                        }],
                                    ));
                                    any_greedy = true;
                                }
                            }
                            if any_greedy {
                                moe_hot_slabs += hot_lens.iter().filter(|&&b| b > 0).count();
                                moe_hot_bytes += pool_bytes;
                            }
                        }
                    }
                }
            }
        }
        if ctx.session_failed() {
            return Err("npu prefill: FastRPC table setup left the session unusable".into());
        }

        // Wave 12B / v0.5.18: Build `W4a8HostBank` (parallelized across CPU cores) BEFORE
        // populating `LayerHotCache::new` — EXCEPT on multi-PD (`ns >= 2`) when `>= 95%` of
        // W4A8 experts fit directly in multi-PD `rpcmem`, where skipping the redundant 6.43 GiB
        // host bank cuts `VmHWM` from ~17 GiB to ~11 GiB and `LayerHotCache::new` packs directly
        // into `rpcmem` in parallel!
        let moe_w4a8_layers = if any_moe_staging {
            moe_layers
                .iter()
                .enumerate()
                .filter(|&(il, l)| {
                    moe[sess_for_blk(il % n_phys_blocks)].is_some()
                        && l.as_ref()
                            .is_some_and(|x| x.gate_kind == oxn::MOE_KIND_W4A8)
                })
                .count()
        } else {
            0
        };
        let total_w4a8_needed_slots = moe_w4a8_layers.saturating_mul(plan.desc.n_expert + 1);
        let resident_w4a8_slots: usize = allocated_slices
            .iter()
            .filter(|(il, _)| moe_layers[*il].is_some_and(|x| x.gate_kind == oxn::MOE_KIND_W4A8))
            .map(|(_, slices)| {
                slices
                    .iter()
                    .map(|sl| sl.slots)
                    .sum::<usize>()
                    .min(plan.desc.n_expert + 1)
            })
            .sum();
        let skip_w4a8_host_bank = ns >= 2
            && total_w4a8_needed_slots > 0
            && resident_w4a8_slots.saturating_mul(100)
                >= total_w4a8_needed_slots.saturating_mul(95);
        let w4a8_host_bank = if moe_w4a8_layers > 0 && !skip_w4a8_host_bank {
            // DMA heap pages may not appear immediately in memory.current.
            let spare = remaining();
            W4a8HostBank::build(plan, ws, &moe_layers, spare)
        } else {
            None
        };
        if skip_w4a8_host_bank {
            let pct = (resident_w4a8_slots as f64 * 100.0) / (total_w4a8_needed_slots as f64);
            eprintln!(
                "oxe: W4A8 hot tier {resident_w4a8_slots}/{total_w4a8_needed_slots} ({pct:.0}% resident, W4a8HostBank skipped — packing directly into rpcmem in parallel)"
            );
        }

        for (il, slices) in allocated_slices {
            let m = plan.layers[il].moe();
            let meta = moe_layers[il].expect("eligible MoE layer");
            let wge = *ws.get(m.gate_exps);
            let wue = *ws.get(m.up_exps);
            let wde = *ws.get(m.down_exps);
            let shexp = if meta.shexp_in_slot0 {
                Some((
                    *ws.get(m.gate_shexp),
                    *ws.get(m.up_shexp),
                    *ws.get(m.down_shexp),
                ))
            } else {
                None
            };
            hot_caches[il] = Some(UnsafeCell::new(LayerHotCache::new(
                slices,
                plan.desc.n_expert,
                meta.shexp_in_slot0,
                meta.gate_kind == oxn::MOE_KIND_W4A8,
                wge,
                wue,
                wde,
                shexp,
                w4a8_host_bank.as_ref(),
            )));
        }

        let moe_hot_slots_per_layer = plan
            .layers
            .iter()
            .zip(&mut hot_caches)
            .filter(|(layer, _)| matches!(layer.ffn, Ffn::Moe(_)))
            .map(|(_, cache)| {
                cache
                    .as_mut()
                    .map_or(0, |cell| cell.get_mut().total_slots())
            })
            .min()
            .unwrap_or(0);

        let resident_moe_env = std::env::var("OXE_NPU_RESIDENT_MOE").ok();
        let resident_moe = resident_moe_env.as_deref() == Some("1");
        let elite_resident_banks =
            !multipd::calibrated_x_plus() && resident_moe_env.as_deref() != Some("0") && x_elite;
        // Fully resident experts need no weight copies. Put the gathered
        // inputs in the old W mapping and give both output banks the entire
        // former X+Y region (`y_half = 32 MiB - 32 KiB = 255` R-tiles/wave,
        // halving wave count from 10 to 5 on 2048-token microbatches).
        // Keep the descriptor tail and slot budget intact.
        let mini_multi_resident = ns >= 3
            && n_phys_blocks == 28
            && native_multi_pd_eligible(&plan.desc)
            && moe_slab_supported
            && moe_layers.len() == 28
            && moe_layers[0].is_none()
            && moe_layers[1..].iter().all(Option::is_some);
        if ((mini_multi_resident && elite_resident_banks)
            || (mini_three && moe_w4a8_layers == 27 && resident_moe))
            && moe_hot_slots_per_layer > plan.desc.n_expert
            && moe_gather_rows_supported
        {
            for staging in moe.iter_mut().flatten() {
                staging.use_resident_banks();
            }
        }

        // If any layer wanted `shexp_in_slot0` but did NOT get a hot slice (e.g. staging/hot-tier
        // skipped), clear `shexp_in_slot0` so `pf_moe` runs `shexp` cleanly on CPU!
        for il in 0..plan.layers.len() {
            if let Some(meta) = &mut moe_layers[il] {
                if meta.shexp_in_slot0 && hot_caches[il].is_none() {
                    meta.shexp_in_slot0 = false;
                }
            }
        }

        // Optional pure-dense `lm_head` (`plan.output`) placement on the final block's session
        // (`ns - 1`) when Wave 5 native quant freed enough headroom (so `T=6..16` speculative
        // verify runs `lm_head` on HMX without a cross-session `HOLD` handoff!).
        let mut lm_head_ptr: Option<usize> = None;
        if !plan.desc.has_moe_ffn() && native_quant_ok {
            let out_w = ws.get(plan.output);
            if let Some(t) = g.header.tensors.get(plan.output) {
                if t.shape.len() == 2
                    && out_w.n_expert == 1
                    && !out_w.is_f32()
                    && !linears.contains_key(&out_w.ptr)
                    && t.shape[0] == out_w.k as u64
                    && t.shape[1] == out_w.rows as u64
                {
                    if let Some(nfmt) = native_dense_fmt(out_w.layout).filter(|&f| {
                        out_w.rows % 32 == 0
                            && out_w.k % 256 == 0
                            && out_w.expert_bytes() == (out_w.rows / 32) * f.strip_bytes(out_w.k)
                    }) {
                        let out_sess = ns - 1;
                        let need_bytes = out_w.expert_bytes();
                        let slab_unit = if ns > 1 { 64 << 20 } else { 128 << 20 };
                        let need_slabs = need_bytes.div_ceil(slab_unit);
                        let reserved = pd_usage.reserved_bytes(out_sess);
                        let used_slots = pd_usage.used_slots(out_sess);
                        let slot_cap = if swiglu_supported && cmd_bufs[out_sess].is_none() {
                            oxn::MAX_SLOTS.saturating_sub(1)
                        } else {
                            oxn::MAX_SLOTS
                        };
                        if reserved.saturating_add(need_bytes) <= MAX_PD_BYTES
                            && used_slots.saturating_add(need_slabs) <= slot_cap
                        {
                            // SAFETY: immutable WeightStore slice of exact packed length.
                            let packed = unsafe {
                                std::slice::from_raw_parts(out_w.ptr as *const u8, need_bytes)
                            };
                            if let Ok(Some(lin)) = ctx.add_linear_native_quant_on_session(
                                &t.name,
                                packed,
                                out_w.rows,
                                out_w.k,
                                nfmt,
                                Some(out_sess),
                            ) {
                                native_quant_linears += 1;
                                linears.insert(out_w.ptr, lin);
                                lm_head_ptr = Some(out_w.ptr);
                            }
                        }
                    }
                }
            }
        }

        let s = ctx.stats();
        let reserved_pd = pd_usage.reserved_bytes(0);
        let used_slots = pd_usage.used_slots(0);
        let mut swiglu_ffns = 0usize;
        let mut swiglu_split = 0usize;
        for fl in fused_linears.values() {
            if fl.swiglu_interleaved {
                let ok = fl
                    .down_ptr
                    .and_then(|dp| linears.get(&dp))
                    .is_some_and(|lin_d| swiglu_down_blobs_ok(&fl.lin, lin_d, ctx.batch_limit()));
                if ok {
                    swiglu_ffns += 1;
                } else {
                    swiglu_split += 1;
                }
            }
        }
        if swiglu_split > 0 {
            eprintln!(
                "oxe: npu-prefill WARNING: {swiglu_split} swiglu_interleaved FFN(s) missed co-located down ({swiglu_ffns} active); falling back to unfused FFN on split blocks"
            );
        }
        let attn_kv_sessions = attn_kv_bufs.iter().filter(|b| b.is_some()).count();
        let attn_kv_mib: usize = attn_kv_bufs
            .iter()
            .filter_map(|b| b.as_ref().map(|x| x.len >> 20))
            .sum();
        if any_moe_staging
            || native_quant_linears > 0
            || w8a8_active
            || swiglu_ffns > 0
            || attn_kv_sessions > 0
        {
            if moe_want {
                eprintln!("oxe: MoE W4A8 mode={moe_w4a8_mode:?} supported={moe_w4a8_supported} dimensions={moe_dims_w4a8_ok} selected={moe_w4a8_layers}");
                for session in 0..ns {
                    eprintln!(
                        "oxe: PD{session} mapped={} MiB slots={}/{}",
                        pd_usage.reserved_bytes(session) >> 20,
                        pd_usage.used_slots(session),
                        oxn::MAX_SLOTS
                    );
                }
            }
            let moe_sess_cnt = moe.iter().filter(|m| m.is_some()).count();
            eprintln!(
                "oxe: npu-prefill ready ({:?}, {} dense + {} fused linears, native_quant={}, w8a8={}, batch={}, swiglu={}, gather={}, attn={}/{} ({} MiB kv, mode={}, v2={}), MoE sess={}/{} Q4K/Q6K={} W4A8={}, host_bank={}, hot={} slots/layer in {} slabs, window={}x{} slots, PD0 {:.2}/{:.2} MiB, {}/{} slots)",
                cfg.weights,
                linears.len(),
                fused_linears.len(),
                native_quant_linears,
                w8a8_active,
                cmd_bufs.iter().any(|b| b.is_some()),
                swiglu_ffns,
                moe_gather_rows_supported,
                attn_kv_sessions,
                ns,
                attn_kv_mib,
                attn_mode.name(),
                attn_v2_supported,
                moe_sess_cnt,
                ns,
                moe_q6k_supported,
                moe_w4a8_layers,
                w4a8_host_bank.is_some(),
                moe_hot_slots_per_layer,
                moe_hot_slabs,
                moe_window_banks,
                moe_window_slots,
                reserved_pd as f64 / (1024.0 * 1024.0),
                MAX_PD_BYTES as f64 / (1024.0 * 1024.0),
                used_slots,
                oxn::MAX_SLOTS,
            );
        }

        #[cfg(all(target_os = "linux", feature = "npu-device"))]
        if long_mini {
            // W4A8 owns prefill only. Warm the CPU experts after the last
            // allocation so packing the mirror cannot evict them again.
            let budget = multipd::available()
                .unwrap_or_default()
                .saturating_sub(cfg.kv_reserve);
            if let Some(report) = ws.warm_file_cache(budget)? {
                eprintln!("oxe: warmed {} bytes of mapped weights", report.bytes);
            }
        }

        let dense_q6k_count = dense_q6k_layers.len();
        let any_dense_q6k = dense_q6k_staging.iter().any(|s| s.is_some());
        let attn_active = attn_supported
            && attn_mode != NpuAttnMode::Off
            && attn_kv_bufs.iter().any(|b| b.is_some());
        let mut attn_identity = if !attn_active {
            "off".to_string()
        } else {
            format!(
                "{}{}-g{}-ug{}-c{}",
                attn_mode.name(),
                if attn_v2_supported { "-v2q8" } else { "" },
                attn_hybrid_gpu_permille
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "auto".into()),
                attn_hybrid_ua_gpu_permille
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "auto".into()),
                attn_hybrid_cpu_permille
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "auto".into()),
            )
        };
        // An allocation retry can change which layers fall back to CPU at long
        // prefixes. Key on realized bytes in session order, including refusals.
        if attn_active && plan.desc.has_moe_ffn() {
            if attn_mode == NpuAttnMode::Auto
                && multipd::calibrated_x_plus()
                && plan.desc.arch == "minicpm5_moe"
            {
                attn_identity.push_str("-plus");
            }
            for buf in &attn_kv_bufs {
                attn_identity.push_str(&format!("-kv{}", buf.map_or(0, |b| b.len)));
            }
        }
        // Different schedules and partial hot tiers can change the CPU/HMX
        // split. Keep persisted prefixes distinct even when mode is "auto".
        let unsplit_moe = native_multi_pd_eligible(&plan.desc)
            && std::env::var("OXE_NPU_MOE_UNSPLIT").as_deref() == Ok("1");
        let attn_identity = if native_multi_pd_eligible(&plan.desc) {
            let dual = std::env::var("OXE_DUAL_MICROBATCH")
                .map(|v| if v.trim() == "0" { "off" } else { "on" })
                .unwrap_or("on");
            let dual = if unsplit_moe && dual == "on" {
                "attn-only"
            } else {
                dual
            };
            let mut identity =
                format!("{attn_identity}-pd{ns}-hot{moe_hot_slots_per_layer}-dual{dual}");
            // A partial W4A8 tier can pack different cold windows even
            // at the same minimum number of hot slots across layers.
            if moe_w4a8_active && layer_windows.iter().any(Option::is_some) {
                for window in &mut layer_windows {
                    let slots = window
                        .as_mut()
                        .map_or(0, |w| w.get_mut().bank_for_layer(0).capacity());
                    identity.push_str(&format!("-w{slots}"));
                }
            }
            // A wider output bank groups routed contributions differently.
            // Include the realized per-session geometry after allocation.
            if moe.iter().flatten().any(|bank| bank.w.len == 0) {
                for bank in &moe {
                    let bytes = bank.as_ref().map_or(0, |b| b.y.len);
                    identity.push_str(&format!("-y{bytes}"));
                }
            }
            identity
        } else {
            attn_identity
        };
        let ctx = Arc::new(ctx);
        let (async_slot, async_cv, async_thread) = Self::spawn_async_worker(
            Arc::clone(&ctx),
            Arc::clone(&pd_usage),
            Arc::clone(&cmd_bufs),
            vtcm_bytes,
            sched::rpc_cpu(&sched::online_allowed_cpus(), pack_cpus),
        );
        let host_bank_bytes = w4a8_host_bank.as_ref().map_or(0, |b| b.buf.len());
        let fully_resident_w4a8_moe = moe_w4a8_layers > 0
            && moe_hot_slots_per_layer > plan.desc.n_expert
            && moe_layers
                .iter()
                .flatten()
                .all(|m| m.gate_kind == oxn::MOE_KIND_W4A8);
        Ok(Self {
            cfg,
            ctx,
            pd_usage,
            vtcm_bytes,
            cmd_bufs,
            triple_moe: ns >= 3
                && plan.desc.arch == "minicpm5_moe"
                && std::env::var("OXE_NPU_TRIPLE_MOE").as_deref() == Ok("1"),
            minicpm5_w4a8: native_multi_pd_eligible(&plan.desc) && moe_w4a8_layers == 27,
            unsplit_moe,
            early_stream: std::env::var("OXE_NPU_EARLY_STREAM").as_deref() == Ok("1"),
            copy_verify: std::env::var("OXE_NPU_MOE_VERIFY").as_deref() == Ok("1"),
            fully_resident_w4a8_moe,
            resident_moe,
            attn_supported,
            attn_v2_supported,
            attn_mode,
            attn_hybrid_gpu_permille,
            attn_hybrid_ua_gpu_permille,
            attn_hybrid_cpu_permille,
            attn_kv_bufs,
            attn_calls: AtomicU64::new(0),
            attn_kv_q8_calls: AtomicU64::new(0),
            linears,
            fused_linears,
            lm_head_ptr,
            cpu_f32,
            moe,
            placement,
            moe_slab_supported,
            moe_gather_rows_supported,
            swiglu_supported,
            moe_layers,
            w4a8_host_bank,
            hot_caches,
            layer_windows,
            dense_q6k_staging,
            dense_q6k_layers,
            dense_q6k_err: AtomicBool::new(false),
            w8a8_active,
            verify_scratch: UnsafeCell::new(VerifyScratch::default()),
            batch_cpu_qkv: std::env::var("OXE_BATCH_CPU_QKV").as_deref() == Ok("1"),
            verify_tiles: std::env::var("OXE_NPU_VERIFY_TILES").as_deref() == Ok("1"),
            pack_slots: [
                UnsafeCell::new(PackSlot::default()),
                UnsafeCell::new(PackSlot::default()),
            ],
            pack_errs: [AtomicBool::new(false), AtomicBool::new(false)],
            pack_tile_ctr: [
                sched::Padded(AtomicUsize::new(0)),
                sched::Padded(AtomicUsize::new(0)),
            ],
            unpack_slot: UnsafeCell::new(UnpackSlot::default()),
            unpack_err: AtomicBool::new(false),
            unpack_tile_ctr: sched::Padded(AtomicUsize::new(0)),
            in_flight_meta: UnsafeCell::new(InFlightMeta::default()),
            async_slot,
            async_cv,
            async_thread: Some(async_thread),
            failed: AtomicBool::new(false),
            calls: AtomicU64::new(0),
            rows: AtomicU64::new(0),
            gemm_flops: AtomicU64::new(0),
            moe_calls: AtomicU64::new(0),
            moe_experts: AtomicU64::new(0),
            moe_cpu_retries: AtomicU64::new(0),
            moe_zero_copy_experts: AtomicU64::new(0),
            batch_calls: AtomicU64::new(0),
            verify_calls: AtomicU64::new(0),
            shared_active: AtomicBool::new(false),
            experts_during_shared: AtomicU64::new(0),
            inner: Mutex::new(Inner {
                output: Vec::new(),
                audit,
                stats: Stats {
                    host_bank_bytes,
                    overlap_shared: cfg.overlap_shared,
                    recurrent_mode: cfg.recurrent.name().into(),
                    recurrent_mask: cfg.recurrent_mask,
                    cpu_f32_matrices,
                    prepared: s.linears + dense_q6k_count * 3,
                    skipped,
                    pd_sessions: ns,
                    occupied_weight_bytes: s.weights_bytes,
                    weights_fmt: if w8a8_active {
                        w8a8_weights_fmt(w8a8_cfg, swiglu_supported && swiglu_ffns > 0)
                    } else {
                        match cfg.weights {
                            WFmt::W8 => "w8".into(),
                            WFmt::Fp16 => "fp16".into(),
                        }
                    },
                    pd_used_slots: used_slots,
                    moe_enabled: any_moe_staging || any_dense_q6k,
                    moe_slab_supported: (any_moe_staging && moe_slab_supported) || any_dense_q6k,
                    moe_q6k_supported: (any_moe_staging && moe_q6k_supported) || any_dense_q6k,
                    moe_hot_slots_per_layer,
                    moe_hot_slabs,
                    moe_hot_bytes,
                    native_quant_linears,
                    attn_identity,
                    moe_w4a8_layers,
                    ..Default::default()
                },
            }),
        })
    }

    /// Return a reference to the pre-packed Wave 12 `W4A8` host RAM bank, if active.
    #[inline]
    pub(crate) fn w4a8_host_bank(&self) -> Option<&W4a8HostBank> {
        self.w4a8_host_bank.as_ref()
    }

    /// Return `(layer_buf, exp_w_bytes, n_expert)` if `wge` has a pre-packed Wave 12 `W4A8` host bank.
    #[inline]
    pub(crate) fn w4a8_host_layer_by_wge(&self, wge: WeightRef) -> Option<(&[u8], usize, usize)> {
        self.w4a8_host_bank
            .as_ref()
            .and_then(|b| b.layer_by_wge(wge.ptr))
    }

    #[inline]
    fn staging_limits(&self) -> (usize, usize) {
        let act_bytes = if self.cfg.act_bytes == 0 {
            DEFAULT_ACT_BYTES
        } else {
            self.cfg.act_bytes
        };
        let out_bytes = if self.cfg.out_bytes == 0 {
            DEFAULT_OUT_BYTES
        } else {
            self.cfg.out_bytes
        };
        (act_bytes, out_bytes)
    }

    #[inline]
    fn fits_staging(&self, lin: &NpuLinear, n: usize) -> bool {
        let (act_bytes, out_bytes) = self.staging_limits();
        let n_pad = (n + 31) & !31;
        let nchunks = lin.k.checked_div(lin.kc).unwrap_or(1).max(1);
        n_pad.saturating_mul(lin.k).saturating_mul(2) <= act_bytes
            && n_pad
                .saturating_mul(lin.o)
                .saturating_mul(2)
                .saturating_mul(nchunks)
                <= out_bytes
    }

    #[inline]
    fn fits_swiglu_down_staging(&self, gate_up: &NpuLinear, down: &NpuLinear, n: usize) -> bool {
        let (act_bytes, out_bytes) = self.staging_limits();
        let n_pad = (n + 31) & !31;
        let nchunks = down.k.checked_div(down.kc).unwrap_or(1).max(1);
        let x_bytes = n_pad.saturating_mul(gate_up.k).saturating_mul(2);
        let out_lay_bytes = n_pad
            .saturating_mul(down.o)
            .saturating_mul(2)
            .saturating_mul(nchunks);
        let mid_bytes = n_pad.saturating_mul(down.k).saturating_mul(2);
        x_bytes <= act_bytes && out_lay_bytes.saturating_add(mid_bytes) <= out_bytes
    }

    #[inline]
    fn max_fit_n_swiglu_down(&self, gate_up: &NpuLinear, down: &NpuLinear) -> usize {
        if gate_up.k == 0 || down.k == 0 || down.o == 0 {
            return 0;
        }
        let (act_bytes, out_bytes) = self.staging_limits();
        let nchunks = down.k.checked_div(down.kc).unwrap_or(1).max(1);
        let by_act = act_bytes / (gate_up.k * 2);
        let by_out = out_bytes / ((down.o * nchunks + down.k) * 2);
        (by_act.min(by_out) & !31).min(self.cfg.max_rows)
    }

    /// True if W9-3 chained `OXN_GF_SWIGLU -> down` (`run_swiglu_and_down`) statically fits `n`
    /// rows in a single chunk (reads only immutable state after `prepare`, so all threads agree).
    pub(crate) fn swiglu_down_fits_static(
        &self,
        g_key: usize,
        u_key: usize,
        d_key: usize,
        n: usize,
    ) -> bool {
        if !self.swiglu_supported || n < self.cfg.min_rows || n > self.cfg.max_rows {
            return false;
        }
        let (Some(fl), Some(lin_d)) = (
            self.fused_linears.get(&(g_key, u_key)),
            self.linears.get(&d_key),
        ) else {
            return false;
        };
        fl.swiglu_interleaved
            && swiglu_down_blobs_ok(&fl.lin, lin_d, self.ctx.batch_limit())
            && self.pd_usage.out_buf(fl.lin.session).is_some()
            && self.fits_swiglu_down_staging(&fl.lin, lin_d, n)
    }

    /// Largest tile-aligned cooperative chunk size `<= min(t_npu, max_fit_n_swiglu_down)` for
    /// W9-3 chained `OXN_GF_SWIGLU -> down`, or `0` if unavailable.
    pub(crate) fn swiglu_down_chunk_n(
        &self,
        g_key: usize,
        u_key: usize,
        d_key: usize,
        t_npu: usize,
    ) -> usize {
        if self.is_failed()
            || !self.swiglu_supported
            || t_npu < self.cfg.min_rows
            || t_npu > self.cfg.max_rows
        {
            return 0;
        }
        let (Some(fl), Some(lin_d)) = (
            self.fused_linears.get(&(g_key, u_key)),
            self.linears.get(&d_key),
        ) else {
            return 0;
        };
        if !fl.swiglu_interleaved
            || !swiglu_down_blobs_ok(&fl.lin, lin_d, self.ctx.batch_limit())
            || self.pd_usage.out_buf(fl.lin.session).is_none()
        {
            return 0;
        }
        let cap = self.max_fit_n_swiglu_down(&fl.lin, lin_d);
        if cap < self.cfg.min_rows {
            return 0;
        }
        t_npu.min(cap)
    }

    /// Maximum tile-aligned chunk height (`multiple of 32`, `<= max_rows`) that fits per-session
    /// activation and output staging buffers for `lin`.
    #[inline]
    fn max_fit_n(&self, lin: &NpuLinear) -> usize {
        if lin.k == 0 || lin.o == 0 {
            return 0;
        }
        let (act_bytes, out_bytes) = self.staging_limits();
        let nchunks = lin.k.checked_div(lin.kc).unwrap_or(1).max(1);
        let by_act = act_bytes / (lin.k * 2);
        let by_out = out_bytes / (lin.o * 2 * nchunks);
        (by_act.min(by_out) & !31).min(self.cfg.max_rows)
    }

    /// Largest tile-aligned cooperative chunk size `<= min(t_npu, max_fit_n(lin))` for single
    /// linear `key`, or `0` if `key` is unavailable or cannot fit even `min_rows`.
    pub(crate) fn dense_chunk_n(&self, key: usize, t_npu: usize) -> usize {
        if t_npu < self.cfg.min_rows || t_npu > self.cfg.max_rows {
            return 0;
        }
        let Some(lin) = self.linears.get(&key) else {
            return 0;
        };
        let cap = self.max_fit_n(lin);
        if cap < self.cfg.min_rows {
            return 0;
        }
        t_npu.min(cap)
    }

    /// Largest tile-aligned cooperative chunk size `<= min(t_npu, max_fit_n(lin))` for fused pair
    /// `(key_a, key_b)`, or `0` if unavailable or cannot fit even `min_rows`.
    pub(crate) fn fused_chunk_n(&self, key_a: usize, key_b: usize, t_npu: usize) -> usize {
        if t_npu < self.cfg.min_rows || t_npu > self.cfg.max_rows {
            return 0;
        }
        let Some(fl) = self.fused_linears.get(&(key_a, key_b)) else {
            return 0;
        };
        let cap = self.max_fit_n(&fl.lin);
        if cap < self.cfg.min_rows {
            return 0;
        }
        t_npu.min(cap)
    }

    pub(crate) fn selected(&self, key: usize, n: usize) -> bool {
        n >= self.cfg.min_rows
            && n <= self.cfg.max_rows
            && self
                .linears
                .get(&key)
                .is_some_and(|l| self.max_fit_n(l) >= self.cfg.min_rows)
    }

    #[inline]
    pub(crate) fn dense_q6k_layer(
        &self,
        wg_ptr: usize,
        wu_ptr: usize,
        wd_ptr: usize,
    ) -> Option<&DenseQ6kLayer> {
        if self.is_failed() {
            return None;
        }
        let l = self.dense_q6k_layers.get(&(wg_ptr, wu_ptr, wd_ptr))?;
        if self
            .dense_q6k_staging
            .get(l.session)
            .copied()
            .flatten()
            .is_some()
        {
            Some(l)
        } else {
            None
        }
    }

    #[inline]
    pub(crate) fn dense_q6k_staging_for(&self, session: usize) -> Option<DenseQ6kStaging> {
        if self.is_failed() {
            return None;
        }
        self.dense_q6k_staging.get(session).copied().flatten()
    }

    pub(crate) fn record_dense_q6k_chunk(&self, n: usize, k: usize, ff: usize, e_slices: usize) {
        self.rows.fetch_add(n as u64, Ordering::Relaxed);
        // Gate + Up + Down = 3 * 2 * n * k * ff FLOPs.
        self.gemm_flops
            .fetch_add(6 * n as u64 * k as u64 * ff as u64, Ordering::Relaxed);
        self.record_moe_experts(e_slices as u64, e_slices as u64);
    }

    #[inline]
    pub(crate) fn dense_q6k_reset_err(&self) {
        self.dense_q6k_err.store(false, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn dense_q6k_mark_err(&self) {
        self.dense_q6k_err.store(true, Ordering::Release);
    }

    #[inline]
    pub(crate) fn dense_q6k_has_err(&self) -> bool {
        self.dense_q6k_err.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn latch_fault(&self, err: String) {
        self.latch_error(err);
    }

    pub(crate) fn resident_copy_ready(&self, rows: usize) -> bool {
        self.copy_verify
            && self.fully_resident_w4a8_moe
            && rows <= self.max_rows()
            && !self.is_failed()
    }

    #[inline]
    pub(crate) fn moe_enabled(&self) -> bool {
        !self.is_failed() && self.moe.iter().any(Option::is_some)
    }

    #[inline]
    pub(crate) fn moe_w4a8_active(&self) -> bool {
        self.moe_enabled()
            && self.moe_layers.iter().any(|l| {
                l.as_ref()
                    .is_some_and(|x| x.gate_kind == oxn::MOE_KIND_W4A8)
            })
    }

    #[inline]
    pub(crate) fn moe_session_for_layer(&self, l: usize) -> usize {
        let ns = self.moe.len().max(1);
        self.placement.session(l, ns)
    }

    #[inline]
    pub(crate) fn moe_staging_for_layer(&self, l: usize) -> Option<MoeStaging> {
        if self.is_failed() || self.moe.is_empty() {
            return None;
        }
        let s = self.moe_session_for_layer(l);
        self.moe.get(s).copied().flatten()
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn moe_staging(&self) -> Option<MoeStaging> {
        if self.is_failed() {
            return None;
        }
        self.moe.iter().copied().flatten().next()
    }

    #[inline]
    pub(crate) fn moe_layer_meta(&self, l: usize) -> Option<MoeLayerMeta> {
        if self.is_failed() || self.moe_staging_for_layer(l).is_none() {
            return None;
        }
        self.moe_layers.get(l).copied().flatten()
    }

    #[inline]
    pub(crate) fn moe_slab_supported(&self) -> bool {
        !self.is_failed() && self.moe.iter().any(Option::is_some) && self.moe_slab_supported
    }

    /// Return `Some((x_slot, x_base))` if W9-1 `OXN_MOE_F_GATHER_ROWS` is supported and safe for
    /// `n_sub` tokens of width `k` in shared row-major fp16 staging `[x_base .. x_base + x_len)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_gather_x_for(
        &self,
        n_sub: usize,
        k: usize,
        ff: usize,
        meta: MoeLayerMeta,
        x_slot: u32,
        x_base: usize,
        x_len: usize,
    ) -> Option<(u32, usize)> {
        if self.is_failed() || !self.moe_gather_rows_supported || !self.moe_enabled() {
            return None;
        }
        // Never allow a valid token index to collide with `MOE_GATHER_PAD` (`0xffffu16`).
        if n_sub == 0 || n_sub >= oxn::MOE_GATHER_PAD as usize {
            return None;
        }
        if (x_base & 127) != 0 {
            return None;
        }
        let need_x_bytes = n_sub.checked_mul(k)?.checked_mul(2)?;
        if need_x_bytes > x_len {
            return None;
        }
        let vtcm_min = oxn::moe_ffn_vtcm_min(
            k as u32,
            ff as u32,
            meta.gate_kind,
            meta.down_kind,
            oxn::MOE_F_GATHER_ROWS,
        );
        if self.vtcm_bytes < (4 << 20) || (self.vtcm_bytes as u64) < vtcm_min {
            return None;
        }
        Some((x_slot, x_base))
    }

    /// Borrow mutable hot-cache state for layer `l`.
    ///
    /// # Safety
    /// Caller must be `tid == 0` with no concurrent reader or in-flight HMX job for layer `l`.
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn hot_cache_mut(&self, l: usize) -> Option<&mut LayerHotCache> {
        self.hot_caches
            .get(l)
            .and_then(|o| o.as_ref())
            .map(|c| &mut *c.get())
    }

    /// Borrow read-only hot-cache state for layer `l`.
    ///
    /// # Safety
    /// No concurrent mutable borrow of layer `l`'s hot cache may be active.
    pub(crate) unsafe fn hot_cache_ref(&self, l: usize) -> Option<&LayerHotCache> {
        self.hot_caches
            .get(l)
            .and_then(|o| o.as_ref())
            .map(|c| &*c.get())
    }

    /// Borrow mutable single-copy layer-shared staging bank for layer `l`.
    ///
    /// # Safety
    /// Caller must be `tid == 0` between team barriers while no HMX MoE job for a *different*
    /// layer is reading this bank.
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn layer_window_mut(&self, l: usize) -> Option<&mut LayerWindowBank> {
        let s = self.moe_session_for_layer(l);
        self.layer_windows
            .get(s)
            .and_then(|o| o.as_ref())
            .map(|c| (*c.get()).bank_for_layer(l))
    }

    /// Cumulative DSP execution microseconds reported by the backend (used by `OXE_PF_TRACE`).
    #[inline]
    pub(crate) fn dsp_us_total(&self) -> u64 {
        self.ctx.stats().dsp_us
    }

    pub(crate) fn moe_pass_enabled(&self, session: usize) -> bool {
        self.ctx.full_pass_enabled() && self.cmd_bufs.get(session).is_some_and(Option::is_some)
    }

    /// The caller has already launched the preceding wave in this
    /// session. Holding the queue lock excludes dequeue during the merge.
    pub(crate) fn launch_next_bank(&self, session: usize, args: oxn::MoeFfnArgs) -> usize {
        if self.is_failed() {
            return 0;
        }
        let mut s = self.async_slot.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(previous) = s.moe_queue.back_mut() {
            if previous.try_append_bank(session, args) {
                return 1;
            }
        }
        drop(s);
        usize::from(self.launch_moe_ffn_on(session, args).is_ok())
    }

    /// Submit two fully staged banks as one physical job. MoeDispatch::complete
    /// posts one result per bank even on a DSP error. No job means no drains.
    pub(crate) fn launch_bank_pair(
        &self,
        session: usize,
        first: &MoeBatchPlan,
        second: &MoeBatchPlan,
    ) -> WaveLaunch {
        debug_assert!(self.moe_pass_enabled(session));
        let job = MoeDispatch {
            session,
            first: first.args_a,
            split: first.args_b,
            next_bank: Some(second.args_a),
            next_split: second.args_b,
        };
        WaveLaunch::new(usize::from(self.enqueue_moe(job).is_ok()), 1)
    }

    /// Number of FIFO completions to consume for an already staged wave.
    pub(crate) fn launch_staged_wave(&self, session: usize, wave: &MoeBatchPlan) -> WaveLaunch {
        if self.moe_pass_enabled(session) {
            let job = MoeDispatch {
                session,
                first: wave.args_a,
                split: wave.args_b,
                next_bank: None,
                next_split: None,
            };
            return WaveLaunch::new(usize::from(self.enqueue_moe(job).is_ok()), 1);
        }
        if self.launch_moe_ffn_on(session, wave.args_a).is_err() {
            return WaveLaunch::default();
        }
        let pending = 1 + usize::from(
            wave.args_b
                .is_some_and(|b| self.launch_moe_ffn_on(session, b).is_ok()),
        );
        WaveLaunch::new(pending, 1 + usize::from(wave.args_b.is_some()))
    }

    pub(crate) fn launch_moe_ffn_on(
        &self,
        session: usize,
        args: oxn::MoeFfnArgs,
    ) -> Result<(), String> {
        self.enqueue_moe(MoeDispatch {
            session,
            first: args,
            split: None,
            next_bank: None,
            next_split: None,
        })
    }

    fn enqueue_moe(&self, job: MoeDispatch) -> Result<(), String> {
        if self.is_failed() {
            return Err("npu prefill: fault latched".into());
        }
        let mut s = self.async_slot.lock().unwrap_or_else(|e| e.into_inner());
        s.moe_in_flight += 1;
        s.moe_queue.push_back(job);
        self.async_cv.notify_all();
        Ok(())
    }

    pub(crate) fn wait_moe_ffn(&self) -> Result<oxn::GemmStats, String> {
        let mut s = self.async_slot.lock().unwrap_or_else(|e| e.into_inner());
        while s.moe_results.is_empty() {
            if s.moe_in_flight == 0 && s.moe_queue.is_empty() {
                return Err("npu prefill: wait_moe_ffn without pending launch".into());
            }
            s = self.async_cv.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        let MoeCompletion {
            charged,
            result: res,
        } = s.moe_results.pop_front().expect("moe_results non-empty");
        drop(s);
        match res {
            Ok(st) => {
                if charged {
                    self.moe_calls.fetch_add(1, Ordering::Relaxed);
                }
                Ok(st)
            }
            Err(e) => {
                self.latch_error(e.clone());
                Err(e)
            }
        }
    }

    pub(crate) fn record_moe_cpu_retry(&self) {
        self.moe_cpu_retries.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_moe_experts(&self, n: u64, zc: u64) {
        self.moe_experts.fetch_add(n, Ordering::Relaxed);
        self.moe_zero_copy_experts.fetch_add(zc, Ordering::Relaxed);
    }

    // ------------------------------------------------------------ cooperative async dense API

    /// Largest tile-aligned cooperative chunk size `<= min(t_npu, max_fit_n)` for a 3-output
    /// `OXN_OP_BATCH` (`[attn_q, attn_k, attn_v]`) sharing one input activation on the same session.
    /// Returns `0` if `OXN_OP_BATCH` or any of the 3 linears is unavailable.
    pub(crate) fn batch_qkv_chunk_n(
        &self,
        q_key: usize,
        k_key: usize,
        v_key: usize,
        t_npu: usize,
    ) -> usize {
        if self.is_failed() || t_npu < self.cfg.min_rows || t_npu > self.cfg.max_rows {
            return 0;
        }
        let (Some(lq), Some(lk), Some(lv)) = (
            self.linears.get(&q_key),
            self.linears.get(&k_key),
            self.linears.get(&v_key),
        ) else {
            return 0;
        };
        if lq.session != lk.session
            || lq.session != lv.session
            || lq.k != lk.k
            || lq.k != lv.k
            || lq.kc != lk.kc
            || lq.kc != lv.kc
        {
            return 0;
        }
        if self.cmd_bufs.get(lq.session).copied().flatten().is_none()
            || self.pd_usage.out_buf(lq.session).is_none()
        {
            return 0;
        }
        let n_cmds = lq.blobs.len() + lk.blobs.len() + lv.blobs.len();
        if n_cmds == 0 || n_cmds > self.ctx.batch_limit() {
            return 0;
        }
        let (act_bytes, out_bytes) = self.staging_limits();
        let o_tot = lq.o + lk.o + lv.o;
        if lq.k == 0 || o_tot == 0 {
            return 0;
        }
        let nchunks = lq.k.checked_div(lq.kc).unwrap_or(1).max(1);
        let by_act = act_bytes / (lq.k * 2);
        // Reserve 512 bytes alignment slack between Q/K/V output regions.
        let by_out = out_bytes.saturating_sub(512) / (o_tot * 2 * nchunks);
        let cap = (by_act.min(by_out) & !31).min(self.cfg.max_rows);
        if cap < self.cfg.min_rows {
            return 0;
        }
        t_npu.min(cap)
    }

    /// Thread-0 setup before barrier: prepare `act[act_buf_id]` for single dense linear `key`.
    /// Lock-free against an in-flight HMX run on the other activation buffer `1 - act_buf_id`!
    ///
    /// # Safety
    /// Called only on `tid == 0` while `act[act_buf_id]` is not read by an in-flight HMX job.
    pub(crate) unsafe fn dense_begin_pack(&self, key: usize, act_buf_id: usize, n: usize) -> bool {
        debug_assert!(act_buf_id < 2);
        self.pack_errs[act_buf_id].store(false, Ordering::Relaxed);
        self.pack_tile_ctr[act_buf_id].0.store(0, Ordering::Relaxed);
        let slot = &mut *self.pack_slots[act_buf_id].get();
        slot.lins.clear();
        slot.mid_act = None;
        slot.swiglu_interleaved = false;
        if self.is_failed() || n == 0 || n > self.cfg.max_rows {
            slot.ok = false;
            slot.act = None;
            return false;
        }
        let Some(lin) = self.linears.get(&key) else {
            slot.ok = false;
            slot.act = None;
            return false;
        };
        if !self.fits_staging(lin, n) {
            slot.ok = false;
            slot.act = None;
            return false;
        }
        match self
            .ctx
            .act_zero_pad(lin.session, act_buf_id, n, lin.k, lin.kc)
        {
            Ok(act) => {
                slot.ok = true;
                slot.lins.push(lin.clone());
                slot.act = Some(act);
                slot.n = n;
                slot.o_a = lin.o;
                slot.o_b = 0;
                true
            }
            Err(e) => {
                self.latch_error(e);
                slot.ok = false;
                slot.act = None;
                false
            }
        }
    }

    /// Thread-0 setup before barrier: prepare `act[act_buf_id]` for fused pair `(key_a, key_b)`.
    ///
    /// # Safety
    /// Called only on `tid == 0` while `act[act_buf_id]` is not read by an in-flight HMX job.
    pub(crate) unsafe fn fused_begin_pack(
        &self,
        key_a: usize,
        key_b: usize,
        act_buf_id: usize,
        n: usize,
    ) -> bool {
        debug_assert!(act_buf_id < 2);
        self.pack_errs[act_buf_id].store(false, Ordering::Relaxed);
        self.pack_tile_ctr[act_buf_id].0.store(0, Ordering::Relaxed);
        let slot = &mut *self.pack_slots[act_buf_id].get();
        slot.lins.clear();
        slot.mid_act = None;
        slot.swiglu_interleaved = false;
        if self.is_failed() || n == 0 || n > self.cfg.max_rows {
            slot.ok = false;
            slot.act = None;
            return false;
        }
        let Some(fl) = self.fused_linears.get(&(key_a, key_b)) else {
            slot.ok = false;
            slot.act = None;
            return false;
        };
        if !self.fits_staging(&fl.lin, n) {
            slot.ok = false;
            slot.act = None;
            return false;
        }
        match self
            .ctx
            .act_zero_pad(fl.lin.session, act_buf_id, n, fl.lin.k, fl.lin.kc)
        {
            Ok(act) => {
                slot.ok = true;
                slot.lins.push(fl.lin.clone());
                slot.act = Some(act);
                slot.n = n;
                slot.o_a = fl.o_a;
                slot.o_b = fl.o_b;
                slot.swiglu_interleaved = fl.swiglu_interleaved;
                true
            }
            Err(e) => {
                self.latch_error(e);
                slot.ok = false;
                slot.act = None;
                false
            }
        }
    }

    /// Thread-0 setup before barrier: prepare `act[act_buf_id]` and `mid_act` (inside `sess.out`
    /// past the down output region, keeping `act[1 - act_buf_id]` 100% free for DualPipe!) for
    /// W9-3 chained `OXN_GF_SWIGLU -> down` (`run_swiglu_and_down`).
    ///
    /// # Safety
    /// Called only on `tid == 0` while `act[act_buf_id]` is not read by an in-flight HMX job.
    pub(crate) unsafe fn swiglu_down_begin_pack(
        &self,
        g_key: usize,
        u_key: usize,
        d_key: usize,
        act_buf_id: usize,
        n: usize,
    ) -> bool {
        debug_assert!(act_buf_id < 2);
        self.pack_errs[act_buf_id].store(false, Ordering::Relaxed);
        self.pack_tile_ctr[act_buf_id].0.store(0, Ordering::Relaxed);
        let slot = &mut *self.pack_slots[act_buf_id].get();
        slot.lins.clear();
        slot.mid_act = None;
        slot.swiglu_interleaved = false;
        if self.is_failed() || !self.swiglu_supported || n == 0 || n > self.cfg.max_rows {
            slot.ok = false;
            slot.act = None;
            return false;
        }
        let (Some(fl), Some(lin_d)) = (
            self.fused_linears.get(&(g_key, u_key)),
            self.linears.get(&d_key),
        ) else {
            slot.ok = false;
            slot.act = None;
            return false;
        };
        if !fl.swiglu_interleaved
            || !swiglu_down_blobs_ok(&fl.lin, lin_d, self.ctx.batch_limit())
            || !self.fits_swiglu_down_staging(&fl.lin, lin_d, n)
        {
            slot.ok = false;
            slot.act = None;
            return false;
        }
        let Some(out_buf) = self.pd_usage.out_buf(fl.lin.session) else {
            slot.ok = false;
            slot.act = None;
            return false;
        };
        let n_pad = (n + 31) & !31;
        let nchunks = lin_d.k / lin_d.kc;
        let mid_off = (n_pad * lin_d.o * 2 * nchunks + 127) & !127;
        let mid_act = match NpuAct::from_raw_prepacked_at(
            out_buf,
            mid_off as u32,
            fl.lin.session,
            n,
            lin_d.k,
            lin_d.kc,
        ) {
            Ok(m) => m,
            Err(e) => {
                self.latch_error(e);
                slot.ok = false;
                slot.act = None;
                return false;
            }
        };
        match self
            .ctx
            .act_zero_pad(fl.lin.session, act_buf_id, n, fl.lin.k, fl.lin.kc)
        {
            Ok(act) => {
                slot.ok = true;
                slot.lins.push(fl.lin.clone());
                slot.lins.push(lin_d.clone());
                slot.act = Some(act);
                slot.mid_act = Some(mid_act);
                slot.n = n;
                slot.o_a = lin_d.o;
                slot.o_b = 0;
                true
            }
            Err(e) => {
                self.latch_error(e);
                slot.ok = false;
                slot.act = None;
                false
            }
        }
    }

    /// Thread-0 setup before barrier: prepare `act[act_buf_id]` for a 3-output `OXN_OP_BATCH`
    /// (`[q, k, v]` sharing one input activation on the same session).
    ///
    /// # Safety
    /// Called only on `tid == 0` while `act[act_buf_id]` is not read by an in-flight HMX job.
    pub(crate) unsafe fn batch_qkv_begin_pack(
        &self,
        q_key: usize,
        k_key: usize,
        v_key: usize,
        act_buf_id: usize,
        n: usize,
    ) -> bool {
        debug_assert!(act_buf_id < 2);
        self.pack_errs[act_buf_id].store(false, Ordering::Relaxed);
        self.pack_tile_ctr[act_buf_id].0.store(0, Ordering::Relaxed);
        let slot = &mut *self.pack_slots[act_buf_id].get();
        slot.lins.clear();
        slot.mid_act = None;
        slot.swiglu_interleaved = false;
        if self.is_failed() || n == 0 || n > self.cfg.max_rows {
            slot.ok = false;
            slot.act = None;
            return false;
        }
        let (Some(lq), Some(lk), Some(lv)) = (
            self.linears.get(&q_key),
            self.linears.get(&k_key),
            self.linears.get(&v_key),
        ) else {
            slot.ok = false;
            slot.act = None;
            return false;
        };
        if lq.session != lk.session
            || lq.session != lv.session
            || lq.k != lk.k
            || lq.k != lv.k
            || lq.kc != lk.kc
            || lq.kc != lv.kc
            || self.cmd_bufs.get(lq.session).copied().flatten().is_none()
            || self.pd_usage.out_buf(lq.session).is_none()
        {
            slot.ok = false;
            slot.act = None;
            return false;
        }
        let (act_bytes, out_bytes) = self.staging_limits();
        let n_pad = (n + 31) & !31;
        let nchunks = lq.k.checked_div(lq.kc).unwrap_or(1).max(1);
        if n_pad.saturating_mul(lq.k).saturating_mul(2) > act_bytes
            || n_pad
                .saturating_mul(lq.o + lk.o + lv.o)
                .saturating_mul(2)
                .saturating_mul(nchunks)
                .saturating_add(512)
                > out_bytes
        {
            slot.ok = false;
            slot.act = None;
            return false;
        }
        match self
            .ctx
            .act_zero_pad(lq.session, act_buf_id, n, lq.k, lq.kc)
        {
            Ok(act) => {
                slot.ok = true;
                slot.lins.push(lq.clone());
                slot.lins.push(lk.clone());
                slot.lins.push(lv.clone());
                slot.act = Some(act);
                slot.n = n;
                slot.o_a = lq.o;
                slot.o_b = lk.o;
                true
            }
            Err(e) => {
                self.latch_error(e);
                slot.ok = false;
                slot.act = None;
                false
            }
        }
    }

    /// All threads cooperatively pack their share of `x` (`n * k` floats) into `act[act_buf_id]`.
    ///
    /// # Safety
    /// Called by all threads `0..nth` between the begin-pack barrier and submit barrier; `x` has
    /// `slot.n * k` valid readable floats.
    pub(crate) unsafe fn pack_active_slice(
        &self,
        act_buf_id: usize,
        x: *const f32,
        _tid: usize,
        _nth: usize,
    ) {
        let slot = &*self.pack_slots[act_buf_id].get();
        if !slot.ok {
            return;
        }
        let Some(act) = slot.act else { return };
        let k = act.lay.k;
        let t = slot.n;
        let xs = std::slice::from_raw_parts(x, t * k);
        let n_full = t / 32;
        let tail_start = n_full * 32;
        let tail_n = t - tail_start;
        let total_units = n_full + tail_n;
        let ctr = &self.pack_tile_ctr[act_buf_id].0;
        loop {
            let u = ctr.fetch_add(1, Ordering::Relaxed);
            if u >= total_units {
                break;
            }
            if u < n_full {
                let rt = u;
                let sl = &xs[rt * 32 * k..(rt + 1) * 32 * k];
                if !act.put_tile_rows_checked(rt, 0, k, sl) {
                    self.pack_errs[act_buf_id].store(true, Ordering::Release);
                    return;
                }
            } else {
                let row = tail_start + (u - n_full);
                let sl = &xs[row * k..(row + 1) * k];
                if !act.put_checked(row, 0, sl) {
                    self.pack_errs[act_buf_id].store(true, Ordering::Release);
                    return;
                }
            }
        }
    }

    /// Thread-0 after pack barrier: submit `act[act_buf_id]` to the background `npu-rpc` thread.
    /// Returns immediately so CPU threads can overlap with Hexagon HMX!
    ///
    /// # Safety
    /// Called only on `tid == 0` after the pack barrier and after any previous dense job's output
    /// has finished unpacking (single output buffer `out`).
    pub(crate) unsafe fn submit_active_dense(&self, act_buf_id: usize) -> bool {
        let slot = &mut *self.pack_slots[act_buf_id].get();
        if !slot.ok || self.is_failed() {
            return false;
        }
        if self.pack_errs[act_buf_id].load(Ordering::Acquire) {
            self.latch_error("npu prefill: nonfinite/fp16-range input".into());
            slot.ok = false;
            return false;
        }
        let Some(act) = slot.act.take() else {
            return false;
        };
        if slot.lins.is_empty() {
            return false;
        }
        let mut lins = std::mem::take(&mut slot.lins);
        let (job, meta) = if let Some(mid_act) = slot.mid_act.take() {
            if lins.len() != 2 {
                return false;
            }
            let down = lins.pop().unwrap();
            let gate_up = lins.pop().unwrap();
            let flops = 6u64 * slot.n as u64 * gate_up.k as u64 * down.k as u64;
            let meta = InFlightMeta {
                n: slot.n,
                o: down.o,
                o_a: down.o,
                o_b: 0,
                flops,
                was_batch: true,
                swiglu_interleaved: false,
            };
            (
                DenseJob::SwigluDown {
                    gate_up,
                    down,
                    act,
                    mid_act,
                },
                meta,
            )
        } else {
            let k = lins[0].k;
            let o_tot: usize = lins.iter().map(|l| l.o).sum();
            let was_batch = (lins.len() > 1 || (lins.len() == 1 && lins[0].blobs.len() > 1))
                && self.cmd_bufs.get(act.session).copied().flatten().is_some()
                && self.pd_usage.out_buf(act.session).is_some();
            let meta = InFlightMeta {
                n: slot.n,
                o: o_tot,
                o_a: slot.o_a,
                o_b: slot.o_b,
                flops: 2u64 * slot.n as u64 * k as u64 * o_tot as u64,
                was_batch,
                swiglu_interleaved: slot.swiglu_interleaved,
            };
            (DenseJob::Gemms(lins, act), meta)
        };
        *self.in_flight_meta.get() = meta;
        let mut s = self.async_slot.lock().unwrap_or_else(|e| e.into_inner());
        debug_assert!(!s.dense_in_flight && s.dense_job.is_none());
        s.dense_result = None;
        s.dense_in_flight = true;
        s.dense_job = Some(job);
        self.async_cv.notify_all();
        true
    }

    /// Thread-0 before unpack barrier when `submit_active_dense` returned `false`: clear the
    /// unpack slot so a prior chunk's `ok == true` cannot masquerade as the current chunk.
    ///
    /// # Safety
    /// Called only on `tid == 0` before the unpack barrier.
    pub(crate) unsafe fn clear_unpack_slot(&self) {
        let us = &mut *self.unpack_slot.get();
        us.ok = false;
        us.out = None;
    }

    /// Thread-0 before unpack barrier: await the in-flight dense job from `npu-rpc`.
    ///
    /// # Safety
    /// Called only on `tid == 0` after `submit_active_dense` returned `true`.
    pub(crate) unsafe fn wait_dense_begin_unpack(&self) -> bool {
        self.unpack_err.store(false, Ordering::Relaxed);
        self.unpack_tile_ctr.0.store(0, Ordering::Relaxed);
        let run_res = {
            let mut s = self.async_slot.lock().unwrap_or_else(|e| e.into_inner());
            while s.dense_result.is_none() {
                if !s.dense_in_flight && s.dense_job.is_none() {
                    break;
                }
                s = self.async_cv.wait(s).unwrap_or_else(|e| e.into_inner());
            }
            s.dense_result
                .take()
                .unwrap_or_else(|| Err("npu prefill: wait without pending dense launch".into()))
        };
        let meta = *self.in_flight_meta.get();
        let us = &mut *self.unpack_slot.get();
        match run_res {
            Ok(out) => {
                us.ok = true;
                us.out = Some(out);
                us.n = meta.n;
                us.o = meta.o;
                us.o_a = meta.o_a;
                us.o_b = meta.o_b;
                us.flops = meta.flops;
                us.was_batch = meta.was_batch;
                us.swiglu_interleaved = meta.swiglu_interleaved;
                true
            }
            Err(e) => {
                self.latch_error(e);
                us.ok = false;
                us.out = None;
                false
            }
        }
    }

    /// All threads cooperatively unpack a single dense linear's `BatchOut` into `out` (stride `os`),
    /// with L1-hot fused NEON residual add when `add` is non-null.
    ///
    /// # Safety
    /// Called by all threads `0..nth` after `wait_dense_begin_unpack` + barrier. `out` must not
    /// alias `add` (so a non-finite fault never corrupts `add` before CPU fallback).
    pub(crate) unsafe fn unpack_active_single(
        &self,
        out: *mut f32,
        os: usize,
        add: *const f32,
        _tid: usize,
        _nth: usize,
    ) {
        let us = &*self.unpack_slot.get();
        if !us.ok {
            return;
        }
        let Some(ref bout) = us.out else { return };
        let (t, o) = (us.n, us.o);
        let n_full = t / 32;
        let tail_start = n_full * 32;
        let tail_n = t - tail_start;
        let total_units = n_full + tail_n;
        let ctr = &self.unpack_tile_ctr.0;

        let read_tile = |rt: usize, c0: usize, nc: usize, dst: &mut [f32]| -> bool {
            match bout {
                BatchOut::Single(no) => no.tile_rows_checked(rt, c0, nc, dst),
                BatchOut::Batched { .. } => {
                    let Some((ptr, lay)) = bout.entry_ptr_lay(0) else {
                        return false;
                    };
                    oxn::tiles::read_out_tile_rows_checked(ptr, &lay, rt, c0, nc, dst)
                }
                BatchOut::AttnF16 { .. } => false,
            }
        };
        let read_row = |row: usize, c0: usize, dst: &mut [f32]| -> bool {
            match bout {
                BatchOut::Single(no) => no.row_checked(row, c0, dst),
                BatchOut::Batched { .. } => {
                    let Some((ptr, lay)) = bout.entry_ptr_lay(0) else {
                        return false;
                    };
                    oxn::tiles::read_out_row_checked(ptr, &lay, row, c0, dst)
                }
                BatchOut::AttnF16 { .. } => false,
            }
        };

        if add.is_null() && os == o {
            loop {
                let u = ctr.fetch_add(1, Ordering::Relaxed);
                if u >= total_units {
                    break;
                }
                if u < n_full {
                    let rt = u;
                    let dst = std::slice::from_raw_parts_mut(out.add(rt * 32 * o), 32 * o);
                    if !read_tile(rt, 0, o, dst) {
                        self.unpack_err.store(true, Ordering::Release);
                        return;
                    }
                } else {
                    let row = tail_start + (u - n_full);
                    let dst = std::slice::from_raw_parts_mut(out.add(row * o), o);
                    if !read_row(row, 0, dst) {
                        self.unpack_err.store(true, Ordering::Release);
                        return;
                    }
                }
            }
        } else {
            // L1-hot 256-column strip unpack (32 * 256 * 4 = 32 KiB) + NEON fused residual add!
            const STRIP_C: usize = 256;
            let mut buf = [0.0f32; 32 * STRIP_C];
            let mut rbuf = [0.0f32; STRIP_C];
            loop {
                let u = ctr.fetch_add(1, Ordering::Relaxed);
                if u >= total_units {
                    break;
                }
                if u < n_full {
                    let rt = u;
                    let mut c0 = 0usize;
                    while c0 < o {
                        let nc = STRIP_C.min(o - c0);
                        if !read_tile(rt, c0, nc, &mut buf[..32 * nc]) {
                            self.unpack_err.store(true, Ordering::Release);
                            return;
                        }
                        for r in 0..32 {
                            let row = rt * 32 + r;
                            let src = buf.as_ptr().add(r * nc);
                            let dst = out.add(row * os + c0);
                            if add.is_null() {
                                std::ptr::copy_nonoverlapping(src, dst, nc);
                            } else {
                                add_f32_slice(src, add.add(row * os + c0), dst, nc);
                            }
                        }
                        c0 += nc;
                    }
                } else {
                    let row = tail_start + (u - n_full);
                    let mut c0 = 0usize;
                    while c0 < o {
                        let nc = STRIP_C.min(o - c0);
                        if !read_row(row, c0, &mut rbuf[..nc]) {
                            self.unpack_err.store(true, Ordering::Release);
                            return;
                        }
                        let dst = out.add(row * os + c0);
                        if add.is_null() {
                            std::ptr::copy_nonoverlapping(rbuf.as_ptr(), dst, nc);
                        } else {
                            add_f32_slice(rbuf.as_ptr(), add.add(row * os + c0), dst, nc);
                        }
                        c0 += nc;
                    }
                }
            }
        }
    }

    /// All threads cooperatively unpack a fused two-output linear's `BatchOut` directly into
    /// `out_a` (`[0..o_a)`) and `out_b` (`[o_a..o_a+o_b)`) with zero extra copy!
    ///
    /// # Safety
    /// Called by all threads `0..nth` after `wait_dense_begin_unpack` + barrier.
    pub(crate) unsafe fn unpack_active_fused(
        &self,
        out_a: *mut f32,
        out_b: *mut f32,
        _tid: usize,
        _nth: usize,
    ) {
        let us = &*self.unpack_slot.get();
        if !us.ok {
            return;
        }
        let Some(ref bout) = us.out else { return };
        let (t, oa, ob) = (us.n, us.o_a, us.o_b);
        let n_full = t / 32;
        let tail_start = n_full * 32;
        let tail_n = t - tail_start;
        let total_units = n_full + tail_n;
        let ctr = &self.unpack_tile_ctr.0;
        let read_tile = |rt: usize, c0: usize, nc: usize, dst: &mut [f32]| -> bool {
            match bout {
                BatchOut::Single(no) => no.tile_rows_checked(rt, c0, nc, dst),
                BatchOut::Batched { .. } => {
                    let Some((ptr, lay)) = bout.entry_ptr_lay(0) else {
                        return false;
                    };
                    oxn::tiles::read_out_tile_rows_checked(ptr, &lay, rt, c0, nc, dst)
                }
                BatchOut::AttnF16 { .. } => false,
            }
        };
        let read_row = |row: usize, c0: usize, dst: &mut [f32]| -> bool {
            match bout {
                BatchOut::Single(no) => no.row_checked(row, c0, dst),
                BatchOut::Batched { .. } => {
                    let Some((ptr, lay)) = bout.entry_ptr_lay(0) else {
                        return false;
                    };
                    oxn::tiles::read_out_row_checked(ptr, &lay, row, c0, dst)
                }
                BatchOut::AttnF16 { .. } => false,
            }
        };
        if us.swiglu_interleaved {
            let mut tile_buf = [0.0f32; 32 * 32];
            let mut row_buf = [0.0f32; 32];
            let n_pairs = oa / 32;
            debug_assert_eq!(oa, ob);
            loop {
                let u = ctr.fetch_add(1, Ordering::Relaxed);
                if u >= total_units {
                    break;
                }
                if u < n_full {
                    let rt = u;
                    for j in 0..n_pairs {
                        if !read_tile(rt, (2 * j) * 32, 32, &mut tile_buf) {
                            self.unpack_err.store(true, Ordering::Release);
                            return;
                        }
                        for r in 0..32 {
                            std::ptr::copy_nonoverlapping(
                                tile_buf.as_ptr().add(r * 32),
                                out_a.add((rt * 32 + r) * oa + j * 32),
                                32,
                            );
                        }
                        if !read_tile(rt, (2 * j + 1) * 32, 32, &mut tile_buf) {
                            self.unpack_err.store(true, Ordering::Release);
                            return;
                        }
                        for r in 0..32 {
                            std::ptr::copy_nonoverlapping(
                                tile_buf.as_ptr().add(r * 32),
                                out_b.add((rt * 32 + r) * ob + j * 32),
                                32,
                            );
                        }
                    }
                } else {
                    let row = tail_start + (u - n_full);
                    for j in 0..n_pairs {
                        if !read_row(row, (2 * j) * 32, &mut row_buf) {
                            self.unpack_err.store(true, Ordering::Release);
                            return;
                        }
                        std::ptr::copy_nonoverlapping(
                            row_buf.as_ptr(),
                            out_a.add(row * oa + j * 32),
                            32,
                        );
                        if !read_row(row, (2 * j + 1) * 32, &mut row_buf) {
                            self.unpack_err.store(true, Ordering::Release);
                            return;
                        }
                        std::ptr::copy_nonoverlapping(
                            row_buf.as_ptr(),
                            out_b.add(row * ob + j * 32),
                            32,
                        );
                    }
                }
            }
            return;
        }
        loop {
            let u = ctr.fetch_add(1, Ordering::Relaxed);
            if u >= total_units {
                break;
            }
            if u < n_full {
                let rt = u;
                let da = std::slice::from_raw_parts_mut(out_a.add(rt * 32 * oa), 32 * oa);
                let db = std::slice::from_raw_parts_mut(out_b.add(rt * 32 * ob), 32 * ob);
                if !read_tile(rt, 0, oa, da) || !read_tile(rt, oa, ob, db) {
                    self.unpack_err.store(true, Ordering::Release);
                    return;
                }
            } else {
                let row = tail_start + (u - n_full);
                let da = std::slice::from_raw_parts_mut(out_a.add(row * oa), oa);
                let db = std::slice::from_raw_parts_mut(out_b.add(row * ob), ob);
                if !read_row(row, 0, da) || !read_row(row, oa, db) {
                    self.unpack_err.store(true, Ordering::Release);
                    return;
                }
            }
        }
    }

    /// All threads cooperatively unpack a 3-output `OXN_OP_BATCH` (`[Q, K, V]`) into
    /// `(out_q, out_k, out_v)`.
    ///
    /// # Safety
    /// Called by all threads `0..nth` after `wait_dense_begin_unpack` + barrier on a 3-output
    /// batch job started with `batch_qkv_begin_pack`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn unpack_active_batch3(
        &self,
        out_q: *mut f32,
        q_stride: usize,
        out_k: *mut f32,
        k_stride: usize,
        out_v: *mut f32,
        v_stride: usize,
        _tid: usize,
        _nth: usize,
    ) {
        let us = &*self.unpack_slot.get();
        if !us.ok {
            return;
        }
        let Some(ref bout) = us.out else { return };
        let (Some((pq, lq)), Some((pk, lk)), Some((pv, lv))) = (
            bout.entry_ptr_lay(0),
            bout.entry_ptr_lay(1),
            bout.entry_ptr_lay(2),
        ) else {
            self.unpack_err.store(true, Ordering::Release);
            return;
        };
        let t = us.n;
        let n_full = t / 32;
        let tail_start = n_full * 32;
        let tail_n = t - tail_start;
        let total_units = n_full + tail_n;
        let ctr = &self.unpack_tile_ctr.0;
        let mut q_tile = if q_stride != lq.o {
            vec![0.0f32; 32 * lq.o]
        } else {
            Vec::new()
        };
        loop {
            let u = ctr.fetch_add(1, Ordering::Relaxed);
            if u >= total_units {
                break;
            }
            if u < n_full {
                let rt = u;
                if q_stride == lq.o {
                    let dq = std::slice::from_raw_parts_mut(out_q.add(rt * 32 * lq.o), 32 * lq.o);
                    if !oxn::tiles::read_out_tile_rows_checked(pq, &lq, rt, 0, lq.o, dq) {
                        self.unpack_err.store(true, Ordering::Release);
                        return;
                    }
                } else {
                    if !oxn::tiles::read_out_tile_rows_checked(pq, &lq, rt, 0, lq.o, &mut q_tile) {
                        self.unpack_err.store(true, Ordering::Release);
                        return;
                    }
                    for r in 0..32 {
                        std::ptr::copy_nonoverlapping(
                            q_tile.as_ptr().add(r * lq.o),
                            out_q.add((rt * 32 + r) * q_stride),
                            lq.o,
                        );
                    }
                }
                let dk = std::slice::from_raw_parts_mut(out_k.add(rt * 32 * k_stride), 32 * lk.o);
                let dv = std::slice::from_raw_parts_mut(out_v.add(rt * 32 * v_stride), 32 * lv.o);
                debug_assert_eq!(k_stride, lk.o);
                debug_assert_eq!(v_stride, lv.o);
                if !oxn::tiles::read_out_tile_rows_checked(pk, &lk, rt, 0, lk.o, dk)
                    || !oxn::tiles::read_out_tile_rows_checked(pv, &lv, rt, 0, lv.o, dv)
                {
                    self.unpack_err.store(true, Ordering::Release);
                    return;
                }
            } else {
                let row = tail_start + (u - n_full);
                let dq = std::slice::from_raw_parts_mut(out_q.add(row * q_stride), lq.o);
                let dk = std::slice::from_raw_parts_mut(out_k.add(row * k_stride), lk.o);
                let dv = std::slice::from_raw_parts_mut(out_v.add(row * v_stride), lv.o);
                if !oxn::tiles::read_out_row_checked(pq, &lq, row, 0, dq)
                    || !oxn::tiles::read_out_row_checked(pk, &lk, row, 0, dk)
                    || !oxn::tiles::read_out_row_checked(pv, &lv, row, 0, dv)
                {
                    self.unpack_err.store(true, Ordering::Release);
                    return;
                }
            }
        }
    }

    /// Finalize dense unpack after the unpack barrier (returns `true` if succeeded, `false` if CPU
    /// fallback must overwrite the projection).
    pub(crate) unsafe fn finish_unpack_dense(&self, tid: usize) -> bool {
        let us = &*self.unpack_slot.get();
        if !us.ok {
            return false;
        }
        if self.unpack_err.load(Ordering::Acquire) {
            if tid == 0 {
                self.latch_error("npu prefill: nonfinite output".into());
            }
            return false;
        }
        if tid == 0 {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.rows.fetch_add(us.n as u64, Ordering::Relaxed);
            self.gemm_flops.fetch_add(us.flops, Ordering::Relaxed);
            if us.was_batch {
                self.batch_calls.fetch_add(1, Ordering::Relaxed);
            }
        }
        true
    }

    // ------------------------------------------------------------ Wave 10 Hexagon HMX FlashAttention-2 API

    /// True when the loaded backend advertises `CAP_ATTN` (`OXN_OP_ATTN = 19`) and at least one
    /// session has a mapped `attn_kv` staging buffer.
    #[inline]
    pub(crate) fn has_attn(&self) -> bool {
        self.attn_supported && self.attn_kv_bufs.iter().any(|b| b.is_some())
    }

    /// True when the loaded backend advertises Wave 10B `CAP_ATTN_V2` (`ATTN_F_KV_Q8` + `D=256`).
    #[inline]
    pub(crate) fn supports_attn_v2(&self) -> bool {
        self.attn_v2_supported
    }

    /// True when `head_dim` is supported by the loaded `OXN_OP_ATTN` skeleton.
    #[inline]
    pub(crate) fn attn_head_dim_ok(&self, hd: usize) -> bool {
        hd == oxn::ATTN_HEAD_DIM_SUPPORTED as usize
            || (self.attn_v2_supported && oxn::attn_head_dim_supported(hd as u32))
    }

    /// Current `OXE_NPU_ATTN` execution mode (`auto|hybrid|only|off`).
    #[inline]
    pub(crate) fn attn_mode(&self) -> NpuAttnMode {
        self.attn_mode
    }

    /// Optional `OXE_NPU_ATTN_HYBRID_GPU_PERMILLE` override captured at prepare time.
    #[inline]
    pub(crate) fn attn_hybrid_gpu_permille(&self) -> Option<usize> {
        self.attn_hybrid_gpu_permille
    }

    /// Optional `OXE_NPU_ATTN_HYBRID_UA_GPU_PERMILLE` override captured at prepare time.
    #[inline]
    pub(crate) fn attn_hybrid_ua_gpu_permille(&self) -> Option<usize> {
        self.attn_hybrid_ua_gpu_permille
    }

    /// Optional `OXE_NPU_ATTN_HYBRID_CPU_PERMILLE` override captured at prepare time.
    #[inline]
    pub(crate) fn attn_hybrid_cpu_permille(&self) -> Option<usize> {
        self.attn_hybrid_cpu_permille
    }

    /// True when Wave 10 HMX FlashAttention-2 is supported, healthy, and not disabled by env.
    #[inline]
    pub(crate) fn attn_enabled(&self) -> bool {
        self.has_attn() && !self.is_failed() && self.attn_mode() != NpuAttnMode::Off
    }

    /// Preserve the normal grouping unless a pass crosses the wire limit
    /// and at least one PD can serve the prefix before that boundary.
    pub(crate) fn attn_prefix_len(
        &self,
        start: usize,
        count: usize,
        heads: usize,
        hd: usize,
        q8: bool,
    ) -> usize {
        let prefix = ATTN_MAX_KV.saturating_sub(start);
        if prefix == 0 || prefix >= count || !self.attn_enabled() {
            return count;
        }
        let fits = AttnKvLayout::new(ATTN_MAX_KV, heads, hd, q8).is_some_and(|kv| {
            self.attn_kv_bufs
                .iter()
                .flatten()
                .any(|buf| buf.len >= kv.bytes)
        });
        if fits {
            prefix
        } else {
            count
        }
    }

    /// Per-session activation staging buffer size in bytes (`act[0]` / `act[1]`).
    #[inline]
    pub(crate) fn act_bytes(&self) -> usize {
        self.ctx.act_bytes()
    }

    /// Per-session output staging buffer size in bytes (`out`).
    #[inline]
    pub(crate) fn out_bytes(&self) -> usize {
        self.ctx.out_bytes()
    }

    /// Total Wave 10 `OXN_OP_ATTN` invocations completed (standalone + chained `Attn -> out_proj`).
    #[inline]
    pub(crate) fn attn_calls(&self) -> u64 {
        self.attn_calls.load(Ordering::Relaxed)
    }

    /// Total Wave 10B `ATTN_F_KV_Q8` zero-dequant calls completed.
    #[inline]
    pub(crate) fn attn_kv_q8_calls(&self) -> u64 {
        self.attn_kv_q8_calls.load(Ordering::Relaxed)
    }

    /// Compute zero-copy staging pointers/offsets into `act[act_buf_id]` (`Q` + optional `Gate`)
    /// and `attn_kv[session]` (`K`, `V`) for a Wave 10 `OXN_OP_ATTN` call.
    /// When `kv_q8` is `true` (requires `supports_attn_v2()`), `attn_kv` stores raw `block_q8_0`
    /// rows (`136 B/row` for `D=128`, `272 B/row` for `D=256`) and `kv_stride_elems` carries the
    /// 128B-aligned per-head stride in **bytes**.
    /// Returns `None` if dims/bounds exceed the session's mapped staging buffers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attn_staging_for(
        &self,
        out_key: usize,
        act_buf_id: usize,
        nq: usize,
        kv_stride_tok: usize,
        hq: usize,
        hkv: usize,
        hd: usize,
        gated: bool,
        kv_q8: bool,
    ) -> Option<NpuAttnStaging> {
        if !self.attn_enabled()
            || act_buf_id >= 2
            || !self.attn_head_dim_ok(hd)
            || (kv_q8 && !self.attn_v2_supported)
            || nq == 0
            || nq > 0xffff
            || hq == 0
            || hq > 0xff
            || hkv == 0
            || hkv > 0xff
            || !hq.is_multiple_of(hkv)
        {
            return None;
        }
        let session = self.linears.get(&out_key).map(|l| l.session).unwrap_or(0);
        let act_buf = self.ctx.act_buf_info(session, act_buf_id).ok()?;
        let kv_buf = self.attn_kv_bufs.get(session).copied().flatten()?;
        let out_buf = self.pd_usage.out_buf(session)?;
        let q_bytes = nq.checked_mul(hq)?.checked_mul(hd)?.checked_mul(2)?;
        if q_bytes > out_buf.len {
            return None;
        }
        let gate_off = if gated {
            (q_bytes.checked_add(127)?) & !127
        } else {
            oxn::ATTN_GATE_NONE as usize
        };
        let q_total = if gated {
            gate_off.checked_add(q_bytes)?
        } else {
            q_bytes
        };
        if q_total > act_buf.len {
            return None;
        }
        let AttnKvLayout {
            stride: kv_stride_elems,
            v_off,
            bytes: kv_total,
        } = AttnKvLayout::new(kv_stride_tok, hkv, hd, kv_q8)?;
        if kv_total > kv_buf.len {
            return None;
        }
        // SAFETY: `gate_off + q_bytes <= act_buf.len` and `v_off + k_bytes <= kv_buf.len`.
        let gate_ptr = if gated {
            unsafe { act_buf.ptr.add(gate_off) as *mut u16 }
        } else {
            std::ptr::null_mut()
        };
        let v_ptr = unsafe { kv_buf.ptr.add(v_off) as *mut u16 };
        Some(NpuAttnStaging {
            session,
            q_slot: act_buf.slot,
            q_ptr: act_buf.ptr as *mut u16,
            q_off: 0,
            gate_ptr,
            gate_off: gate_off as u32,
            kv_slot: kv_buf.slot,
            k_ptr: kv_buf.ptr as *mut u16,
            k_off: 0,
            v_ptr,
            v_off: v_off as u32,
            kv_stride_tok,
            kv_stride_elems: kv_stride_elems as u32,
            kv_q8,
            nq,
            hq,
            hkv,
            hd,
        })
    }

    /// Compute a KV-only staging view into `attn_kv[session]` (no `Q`/`Gate` allocation) so
    /// `uA att_prep` can still populate `K/V[0..p0+n_a)` zero-copy for `uB`'s HMX tail even when
    /// `uA` itself runs 100% on Adreno GPU (`q_gpu_a == n_a`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attn_kv_only_staging_for(
        &self,
        out_key: usize,
        kv_stride_tok: usize,
        hq: usize,
        hkv: usize,
        hd: usize,
        kv_q8: bool,
    ) -> Option<NpuAttnStaging> {
        if !self.attn_enabled()
            || !self.attn_head_dim_ok(hd)
            || (kv_q8 && !self.attn_v2_supported)
            || hq == 0
            || hq > 0xff
            || hkv == 0
            || hkv > 0xff
            || !hq.is_multiple_of(hkv)
        {
            return None;
        }
        let session = self.linears.get(&out_key).map(|l| l.session).unwrap_or(0);
        let kv_buf = self.attn_kv_bufs.get(session).copied().flatten()?;
        let AttnKvLayout {
            stride: kv_stride_elems,
            v_off,
            bytes: kv_total,
        } = AttnKvLayout::new(kv_stride_tok, hkv, hd, kv_q8)?;
        if kv_total > kv_buf.len {
            return None;
        }
        // SAFETY: `v_off + k_bytes <= kv_buf.len`.
        let v_ptr = unsafe { kv_buf.ptr.add(v_off) as *mut u16 };
        Some(NpuAttnStaging {
            session,
            q_slot: 0,
            q_ptr: std::ptr::null_mut(),
            q_off: 0,
            gate_ptr: std::ptr::null_mut(),
            gate_off: oxn::ATTN_GATE_NONE,
            kv_slot: kv_buf.slot,
            k_ptr: kv_buf.ptr as *mut u16,
            k_off: 0,
            v_ptr,
            v_off: v_off as u32,
            kv_stride_tok,
            kv_stride_elems: kv_stride_elems as u32,
            kv_q8,
            nq: 0,
            hq,
            hkv,
            hd,
        })
    }

    /// Maximum query rows `nq` that fit in `act[act_buf_id]` (`Q` + optional `Gate`) and `sess.out`
    /// for a single `OXN_OP_ATTN` tile (rounded down to a multiple of 32 when `>= 32`).
    pub(crate) fn attn_max_nq(
        &self,
        out_key: usize,
        act_buf_id: usize,
        hq: usize,
        hd: usize,
        gated: bool,
    ) -> usize {
        if !self.attn_enabled() || act_buf_id >= 2 || !self.attn_head_dim_ok(hd) || hq == 0 {
            return 0;
        }
        let session = self.linears.get(&out_key).map(|l| l.session).unwrap_or(0);
        let Ok(act_buf) = self.ctx.act_buf_info(session, act_buf_id) else {
            return 0;
        };
        let Some(out_buf) = self.pd_usage.out_buf(session) else {
            return 0;
        };
        let row_bytes = hq.saturating_mul(hd).saturating_mul(2);
        if row_bytes == 0 {
            return 0;
        }
        let max_by_out = out_buf.len / row_bytes;
        let max_by_act = if gated {
            act_buf.len.saturating_sub(128) / row_bytes.saturating_mul(2)
        } else {
            act_buf.len / row_bytes
        };
        let raw = max_by_out
            .min(max_by_act)
            .min(self.cfg.max_rows)
            .min(0xffff);
        if raw >= 32 {
            raw & !31
        } else {
            raw
        }
    }

    /// True when `BatchOp::Attn(OUT_HMX_TILES) -> BatchOp::Gemm(out_proj)` fits in a single
    /// `OXN_OP_BATCH` ioctl with `mid_act` placed inside `sess.out` past `out_proj`'s output.
    pub(crate) fn attn_out_proj_fits(
        &self,
        out_key: usize,
        nq: usize,
        hq: usize,
        hd: usize,
    ) -> bool {
        if !self.attn_enabled()
            || !self.attn_head_dim_ok(hd)
            || nq == 0
            || nq > 0xffff
            || nq > self.cfg.max_rows
        {
            return false;
        }
        let Some(lin) = self.linears.get(&out_key) else {
            return false;
        };
        let session = lin.session;
        if self.cmd_bufs.get(session).copied().flatten().is_none() {
            return false;
        }
        let Some(out_buf) = self.pd_usage.out_buf(session) else {
            return false;
        };
        if lin.k != lin.kc || lin.k != hq.saturating_mul(hd) {
            return false;
        }
        if 1 + lin.blobs.len() > self.ctx.batch_limit() {
            return false;
        }
        let t_pad = (nq + 31) & !31;
        let y_bytes = t_pad * lin.o * 2;
        let mid_off = (y_bytes + 127) & !127;
        let o_bytes = t_pad * lin.k * 2;
        mid_off.saturating_add(o_bytes) <= out_buf.len
    }

    /// Thread-0 async launch of standalone `OXN_OP_ATTN = 19` returning FP16 `[nq, hq, D]` in `sess.out`.
    /// Call `wait_dense_begin_unpack()` + `unpack_active_attn_f16()` + `finish_unpack_dense()`.
    ///
    /// # Safety
    /// Called only on `tid == 0` after all threads have finished staging `Q/(Gate)/K/V` into `staging`
    /// and while no other dense job is in flight on `oxe-npu-rpc`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn submit_attn(
        &self,
        staging: NpuAttnStaging,
        nkv: usize,
        q_pos0: usize,
        scale: f32,
        causal: bool,
        gated: bool,
    ) -> bool {
        if !self.attn_enabled()
            || nkv == 0
            || nkv > staging.kv_stride_tok
            || nkv > 0xffff
            || q_pos0 > 0xffff
        {
            return false;
        }
        let Some(out_buf) = self.pd_usage.out_buf(staging.session) else {
            return false;
        };
        let att_w = staging.hq * staging.hd;
        let o_bytes = staging.nq * att_w * 2;
        if o_bytes > out_buf.len {
            return false;
        }
        let mut flags = oxn::AttnFlags::NONE;
        if causal {
            flags |= oxn::AttnFlags::CAUSAL;
        }
        if gated {
            if staging.gate_ptr.is_null() {
                return false;
            }
            flags |= oxn::AttnFlags::GATED;
        }
        if staging.kv_q8 {
            if !self.attn_v2_supported {
                return false;
            }
            flags |= oxn::AttnFlags::KV_Q8;
        }
        let kv_bytes = staging.hkv
            * if staging.kv_q8 {
                staging.kv_stride_elems as usize
            } else {
                staging.kv_stride_elems as usize * 2
            };
        oxn::cache::dcache_clean_nodsb(staging.q_ptr.cast::<u8>(), o_bytes);
        if gated {
            oxn::cache::dcache_clean_nodsb(staging.gate_ptr.cast::<u8>(), o_bytes);
        }
        oxn::cache::dcache_clean_nodsb(staging.k_ptr.cast::<u8>(), kv_bytes);
        oxn::cache::dcache_clean_nodsb(staging.v_ptr.cast::<u8>(), kv_bytes);
        oxn::cache::dcache_dsb();
        let params = oxn::AttnParams {
            q_slot: staging.q_slot,
            q_off: staging.q_off,
            kv_slot: staging.kv_slot,
            k_off: staging.k_off,
            v_off: staging.v_off,
            o_slot: out_buf.slot,
            o_off: 0,
            gate_off: if gated {
                staging.gate_off
            } else {
                oxn::ATTN_GATE_NONE
            },
            nq: staging.nq as u32,
            nkv: nkv as u32,
            hq: staging.hq as u32,
            hkv: staging.hkv as u32,
            q_pos0: q_pos0 as u32,
            kv_head_stride_elems: staging.kv_stride_elems,
            scale_f32_bits: scale.to_bits(),
            flags,
            head_dim: staging.hd as u32,
        };
        *self.in_flight_meta.get() = InFlightMeta {
            n: staging.nq,
            o: att_w,
            o_a: att_w,
            o_b: 0,
            flops: 0,
            was_batch: false,
            swiglu_interleaved: false,
        };
        self.attn_calls.fetch_add(1, Ordering::Relaxed);
        if staging.kv_q8 {
            self.attn_kv_q8_calls.fetch_add(1, Ordering::Relaxed);
        }
        let mut s = self.async_slot.lock().unwrap_or_else(|e| e.into_inner());
        debug_assert!(!s.dense_in_flight && s.dense_job.is_none());
        s.dense_result = None;
        s.dense_in_flight = true;
        s.dense_job = Some(DenseJob::Attn {
            session: staging.session,
            params,
            out_ptr: out_buf.ptr as *const u16,
            nq: staging.nq,
            att_w,
        });
        self.async_cv.notify_all();
        true
    }

    /// Thread-0 async launch of single-ioctl `OXN_OP_BATCH`:
    /// `BatchOp::Attn(ATTN_F_OUT_HMX_TILES) -> BatchOp::Gemm(out_proj)` with zero DRAM writeback
    /// and zero host `pack_active_slice`!
    /// Call `wait_dense_begin_unpack()` + `unpack_active_single(dst, de, residual, tid, nth)` + `finish_unpack_dense()`.
    ///
    /// # Safety
    /// Called only on `tid == 0` after all threads have finished staging `Q/(Gate)/K/V` into `staging`
    /// and while no other dense job is in flight on `oxe-npu-rpc`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn submit_attn_and_out_proj(
        &self,
        out_key: usize,
        staging: NpuAttnStaging,
        nkv: usize,
        q_pos0: usize,
        scale: f32,
        causal: bool,
        gated: bool,
    ) -> bool {
        if !self.attn_out_proj_fits(out_key, staging.nq, staging.hq, staging.hd)
            || nkv == 0
            || nkv > staging.kv_stride_tok
            || nkv > 0xffff
            || q_pos0 > 0xffff
        {
            return false;
        }
        let Some(lin) = self.linears.get(&out_key) else {
            return false;
        };
        if lin.session != staging.session {
            return false;
        }
        let Some(out_buf) = self.pd_usage.out_buf(lin.session) else {
            return false;
        };
        let t_pad = (staging.nq + 31) & !31;
        let y_bytes = t_pad * lin.o * 2;
        let mid_off = (y_bytes + 127) & !127;
        let mid_act = match NpuAct::from_raw_prepacked_at(
            out_buf,
            mid_off as u32,
            lin.session,
            staging.nq,
            lin.k,
            lin.kc,
        ) {
            Ok(m) => m,
            Err(e) => {
                self.latch_error(e);
                return false;
            }
        };
        let mut flags = oxn::AttnFlags::OUT_HMX_TILES;
        if causal {
            flags |= oxn::AttnFlags::CAUSAL;
        }
        if gated {
            if staging.gate_ptr.is_null() {
                return false;
            }
            flags |= oxn::AttnFlags::GATED;
        }
        if staging.kv_q8 {
            if !self.attn_v2_supported {
                return false;
            }
            flags |= oxn::AttnFlags::KV_Q8;
        }
        let q_bytes = staging.nq * staging.hq * staging.hd * 2;
        let kv_bytes = staging.hkv
            * if staging.kv_q8 {
                staging.kv_stride_elems as usize
            } else {
                staging.kv_stride_elems as usize * 2
            };
        oxn::cache::dcache_clean_nodsb(staging.q_ptr.cast::<u8>(), q_bytes);
        if gated {
            oxn::cache::dcache_clean_nodsb(staging.gate_ptr.cast::<u8>(), q_bytes);
        }
        oxn::cache::dcache_clean_nodsb(staging.k_ptr.cast::<u8>(), kv_bytes);
        oxn::cache::dcache_clean_nodsb(staging.v_ptr.cast::<u8>(), kv_bytes);
        oxn::cache::dcache_dsb();
        let params = oxn::AttnParams {
            q_slot: staging.q_slot,
            q_off: staging.q_off,
            kv_slot: staging.kv_slot,
            k_off: staging.k_off,
            v_off: staging.v_off,
            o_slot: mid_act.slot,
            o_off: mid_act.buf_off,
            gate_off: if gated {
                staging.gate_off
            } else {
                oxn::ATTN_GATE_NONE
            },
            nq: staging.nq as u32,
            nkv: nkv as u32,
            hq: staging.hq as u32,
            hkv: staging.hkv as u32,
            q_pos0: q_pos0 as u32,
            kv_head_stride_elems: staging.kv_stride_elems,
            scale_f32_bits: scale.to_bits(),
            flags,
            head_dim: staging.hd as u32,
        };
        *self.in_flight_meta.get() = InFlightMeta {
            n: staging.nq,
            o: lin.o,
            o_a: lin.o,
            o_b: 0,
            flops: 2u64 * staging.nq as u64 * lin.k as u64 * lin.o as u64,
            was_batch: true,
            swiglu_interleaved: false,
        };
        self.attn_calls.fetch_add(1, Ordering::Relaxed);
        if staging.kv_q8 {
            self.attn_kv_q8_calls.fetch_add(1, Ordering::Relaxed);
        }
        let mut s = self.async_slot.lock().unwrap_or_else(|e| e.into_inner());
        debug_assert!(!s.dense_in_flight && s.dense_job.is_none());
        s.dense_result = None;
        s.dense_in_flight = true;
        s.dense_job = Some(DenseJob::AttnOutProj {
            params,
            out_proj: lin.clone(),
            mid_act,
        });
        self.async_cv.notify_all();
        true
    }

    /// All threads cooperatively unpack standalone `DenseJob::Attn` row-major FP16 `[nq, hq * D]`
    /// output into row-major FP32 `out` (`[nq, att_w]`), flagging any non-finite half value.
    ///
    /// # Safety
    /// Called by all threads `0..nth` after `wait_dense_begin_unpack` + barrier.
    pub(crate) unsafe fn unpack_active_attn_f16(&self, out: *mut f32, _tid: usize, _nth: usize) {
        let us = &*self.unpack_slot.get();
        if !us.ok {
            return;
        }
        let Some(BatchOut::AttnF16 { ptr, nq, att_w }) = us.out else {
            self.unpack_err.store(true, Ordering::Release);
            return;
        };
        const ROW_CHUNK: usize = 8;
        let total_chunks = nq.div_ceil(ROW_CHUNK);
        let ctr = &self.unpack_tile_ctr.0;
        loop {
            let c = ctr.fetch_add(1, Ordering::Relaxed);
            if c >= total_chunks {
                break;
            }
            let r0 = c * ROW_CHUNK;
            let r1 = (r0 + ROW_CHUNK).min(nq);
            let n_elems = (r1 - r0) * att_w;
            let src = std::slice::from_raw_parts(ptr.add(r0 * att_w), n_elems);
            let dst = std::slice::from_raw_parts_mut(out.add(r0 * att_w), n_elems);
            if src.iter().any(|&h| (h & 0x7c00) == 0x7c00) {
                self.unpack_err.store(true, Ordering::Release);
                return;
            }
            oxn::tiles::halfs_to_f32s(src, dst);
        }
    }

    // ------------------------------------------------------------ T=6..16 pure-dense speculative verify API

    /// All workers must reach the same barrier even if worker zero
    /// encounters a device failure while a peer is still entering the phase.
    /// Placement is immutable. Only worker zero checks failure inside verify_*.
    pub(crate) fn verify_resident(&self, key: usize) -> bool {
        self.linears.contains_key(&key)
    }

    /// Separate Q and attention gate are stored as [Q | gate] in each row.
    pub(crate) fn verify_q_gate_resident(&self, q: usize, gate: usize, width: usize) -> bool {
        self.fused_linears.get(&(q, gate)).is_some_and(|f| {
            !f.swiglu_interleaved && f.o_a == width && f.o_b == width && f.lin.o == 2 * width
        })
    }

    /// Read whether the last `verify_*` call on `tid == 0` succeeded (safe on all threads after barrier).
    #[inline]
    pub(crate) unsafe fn verify_ok(&self) -> bool {
        (*self.verify_scratch.get()).ok
    }

    /// Read whether `verify_attn_qkv` also computed `K` and `V` via `OXN_OP_BATCH` (safe after barrier).
    #[inline]
    pub(crate) unsafe fn verify_kv_done(&self) -> bool {
        (*self.verify_scratch.get()).kv_done
    }

    /// Read `Q` row for lane `ln` produced by `verify_attn_qkv` (safe on all threads after barrier).
    #[inline]
    pub(crate) unsafe fn verify_q_row(&self, ln: usize, q_stride: usize) -> &[f32] {
        let sc = &*self.verify_scratch.get();
        &sc.q[ln * q_stride..(ln + 1) * q_stride]
    }

    /// Read `K` row for lane `ln` produced by `verify_attn_qkv` when `verify_kv_done()`.
    #[inline]
    pub(crate) unsafe fn verify_k_row(&self, ln: usize, kvw: usize) -> &[f32] {
        let sc = &*self.verify_scratch.get();
        &sc.k[ln * kvw..(ln + 1) * kvw]
    }

    /// Read `V` row for lane `ln` produced by `verify_attn_qkv` when `verify_kv_done()`.
    #[inline]
    pub(crate) unsafe fn verify_v_row(&self, ln: usize, kvw: usize) -> &[f32] {
        let sc = &*self.verify_scratch.get();
        &sc.v[ln * kvw..(ln + 1) * kvw]
    }

    /// Read `logits` slice for lane `ln` produced by `verify_lm_head` (safe on all threads after barrier).
    #[inline]
    pub(crate) unsafe fn verify_logits_row(&self, ln: usize, vocab: usize) -> &[f32] {
        let sc = &*self.verify_scratch.get();
        &sc.logits[ln * vocab..(ln + 1) * vocab]
    }

    // SAFETY: worker zero owns the activation buffer before submission.
    // Every lane pointer spans k floats until the pack finishes.
    unsafe fn pack_verify(
        &self,
        act: &NpuAct,
        n: usize,
        k: usize,
        row: impl Fn(usize) -> *const f32,
    ) -> bool {
        let start = 0;
        #[cfg(target_arch = "aarch64")]
        let start = if self.verify_tiles {
            for rt in 0..n / 32 {
                let rows = std::array::from_fn(|i| std::slice::from_raw_parts(row(rt * 32 + i), k));
                if !act.put_scattered_checked(rt, &rows) {
                    return false;
                }
            }
            n / 32 * 32
        } else {
            start
        };
        for ln in start..n {
            if !act.put_checked(ln, 0, std::slice::from_raw_parts(row(ln), k)) {
                return false;
            }
        }
        true
    }

    /// Run a single dense linear synchronously for up to the configured row limit (using `OXN_OP_BATCH`
    /// automatically when the linear has multiple blobs and `cmd_buf` is available).
    unsafe fn run_verify_single(
        &self,
        lin: &NpuLinear,
        n: usize,
        x_row: impl Fn(usize) -> *const f32,
        dst: &mut [f32],
    ) -> Result<bool, String> {
        if !self.fits_staging(lin, n) {
            return Err("npu verify: linear exceeds staging buffer".into());
        }
        let act = self.ctx.act_zero_pad(lin.session, 0, n, lin.k, lin.kc)?;
        if !self.pack_verify(&act, n, lin.k, x_row) {
            return Err("npu verify: nonfinite/fp16-range input".into());
        }
        let use_batch = lin.blobs.len() > 1
            && self.cmd_bufs.get(lin.session).copied().flatten().is_some()
            && self.pd_usage.out_buf(lin.session).is_some();
        let bout = if use_batch {
            let out_buf = self.pd_usage.out_buf(lin.session).unwrap();
            let cmd_buf = self.cmd_bufs[lin.session].unwrap();
            execute_batch_gemms(
                &self.ctx,
                self.vtcm_bytes,
                out_buf,
                cmd_buf,
                std::iter::once(lin),
                &act,
            )?
        } else {
            BatchOut::Single(self.ctx.run(lin, &act)?)
        };
        if !bout.read_verify(0, lin.o, dst, self.verify_tiles) {
            return Err("npu verify: nonfinite output".into());
        }
        Ok(use_batch)
    }

    /// Synchronous `tid == 0` pure-dense speculative verify `AttnQkv` (`T = 6..16`):
    /// packs `xn[0..n]` ONCE and runs `[Q, K, V]` in ONE `OXN_OP_BATCH` ioctl when `K, V` are
    /// co-located with `Q`, or `Q`-only (leaving `K, V` for CPU) otherwise.
    ///
    /// # Safety
    /// Called ONLY on `tid == 0` before a team barrier.
    pub(crate) unsafe fn verify_attn_qkv(
        &self,
        q_key: usize,
        gate_key: Option<usize>,
        k_key: usize,
        v_key: usize,
        n: usize,
        x_row: impl Fn(usize) -> *const f32,
    ) -> bool {
        let sc = &mut *self.verify_scratch.get();
        sc.ok = false;
        sc.kv_done = false;
        if self.is_failed() || n < NPU_DENSE_VERIFY_MIN_T || n > self.cfg.max_rows {
            return false;
        }
        let query = match gate_key {
            Some(g) => self.fused_linears.get(&(q_key, g)).map(|f| &f.lin),
            None => self.linears.get(&q_key),
        };
        let Some(lq) = query else {
            return false;
        };
        self.drain_async();

        // Check if [Q, K, V] can execute together in ONE `OXN_OP_BATCH`!
        let batch_kv = match (self.linears.get(&k_key), self.linears.get(&v_key)) {
            (Some(lk), Some(lv))
                if lq.session == lk.session
                    && lq.session == lv.session
                    && lq.k == lk.k
                    && lq.k == lv.k
                    && lq.kc == lk.kc
                    && lq.kc == lv.kc
                    && lq.blobs.len() + lk.blobs.len() + lv.blobs.len()
                        <= self.ctx.batch_limit()
                    && self.cmd_bufs.get(lq.session).copied().flatten().is_some()
                    && self.pd_usage.out_buf(lq.session).is_some() =>
            {
                Some((lk, lv))
            }
            _ => None,
        };

        let res: Result<(usize, bool), String> = if let Some((lk, lv)) = batch_kv {
            (|| {
                let act = self.ctx.act_zero_pad(lq.session, 0, n, lq.k, lq.kc)?;
                if !self.pack_verify(&act, n, lq.k, x_row) {
                    return Err("npu verify qkv: nonfinite/fp16-range input".into());
                }
                let out_buf = self.pd_usage.out_buf(lq.session).unwrap();
                let cmd_buf = self.cmd_bufs[lq.session].unwrap();
                let lins = [lq, lk, lv];
                let bout = execute_batch_gemms(
                    &self.ctx,
                    self.vtcm_bytes,
                    out_buf,
                    cmd_buf,
                    lins.into_iter(),
                    &act,
                )?;
                sc.q.resize(n * lq.o, 0.0);
                sc.k.resize(n * lk.o, 0.0);
                sc.v.resize(n * lv.o, 0.0);
                for (idx, width, dst) in [
                    (0, lq.o, &mut sc.q),
                    (1, lk.o, &mut sc.k),
                    (2, lv.o, &mut sc.v),
                ] {
                    if !bout.read_verify(idx, width, dst, self.verify_tiles) {
                        return Err(format!(
                            "npu verify qkv: nonfinite output in {} at {n} rows",
                            lins[idx].name
                        ));
                    }
                }
                sc.kv_done = true;
                Ok((lq.o + lk.o + lv.o, true))
            })()
        } else {
            sc.q.resize(n * lq.o, 0.0);
            self.run_verify_single(lq, n, x_row, &mut sc.q)
                .map(|batched| (lq.o, batched))
        };

        match res {
            Ok((o_tot, batched)) => {
                sc.ok = true;
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.rows.fetch_add(n as u64, Ordering::Relaxed);
                self.gemm_flops
                    .fetch_add(2 * n as u64 * lq.k as u64 * o_tot as u64, Ordering::Relaxed);
                if batched {
                    self.batch_calls.fetch_add(1, Ordering::Relaxed);
                }
                self.verify_calls.fetch_add(1, Ordering::Relaxed);
                true
            }
            Err(e) => {
                self.latch_error(e);
                false
            }
        }
    }

    /// Synchronous `tid == 0` pure-dense speculative verify `AttnOut`:
    /// computes `dst[ln] = W_out * o[ln] + res[ln]` for `ln in 0..n` atomically (only commits
    /// after verifying all outputs are finite).
    ///
    /// # Safety
    /// Called ONLY on `tid == 0` before a team barrier.
    pub(crate) unsafe fn verify_dense_out(
        &self,
        out_key: usize,
        n: usize,
        o_row: impl Fn(usize) -> *const f32,
        res_row: impl Fn(usize) -> *const f32,
        dst_row: impl Fn(usize) -> *mut f32,
    ) -> bool {
        let sc = &mut *self.verify_scratch.get();
        sc.ok = false;
        if self.is_failed() || n < NPU_DENSE_VERIFY_MIN_T || n > self.cfg.max_rows {
            return false;
        }
        let Some(lin) = self.linears.get(&out_key) else {
            return false;
        };
        self.drain_async();
        sc.x.resize(n * lin.o, 0.0);
        match self.run_verify_single(lin, n, o_row, &mut sc.x) {
            Ok(batched) => {
                for ln in 0..n {
                    add_f32_slice(
                        sc.x.as_ptr().add(ln * lin.o),
                        res_row(ln),
                        dst_row(ln),
                        lin.o,
                    );
                }
                sc.ok = true;
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.rows.fetch_add(n as u64, Ordering::Relaxed);
                self.gemm_flops.fetch_add(
                    2 * n as u64 * lin.k as u64 * lin.o as u64,
                    Ordering::Relaxed,
                );
                if batched {
                    self.batch_calls.fetch_add(1, Ordering::Relaxed);
                }
                self.verify_calls.fetch_add(1, Ordering::Relaxed);
                true
            }
            Err(e) => {
                self.latch_error(e);
                false
            }
        }
    }

    /// Synchronous `tid == 0` pure-dense speculative verify FFN (`DenseQ6kLayer` via single
    /// `OXN_OP_MOE_FFN`, OR dense `fused(gate, up) -> SwiGLU -> down` via HMX), committing
    /// `x2[ln] = ffn(xn[ln]) + x1[ln]` atomically after checking finiteness.
    ///
    /// # Safety
    /// Called ONLY on `tid == 0` before a team barrier.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn verify_dense_ffn(
        &self,
        g_key: usize,
        u_key: usize,
        d_key: usize,
        n: usize,
        k: usize,
        ff: usize,
        fast_swiglu: bool,
        xn_row: impl Fn(usize) -> *const f32,
        x1_row: impl Fn(usize) -> *const f32,
        x2_row: impl Fn(usize) -> *mut f32,
    ) -> bool {
        let sc = &mut *self.verify_scratch.get();
        sc.ok = false;
        if self.is_failed() || n < NPU_DENSE_VERIFY_MIN_T || n > self.cfg.max_rows {
            return false;
        }
        self.drain_async();

        // Fast path A: native Q6_K dense FFN via single `OXN_OP_MOE_FFN` (in-VTCM SwiGLU!)
        if let Some((q6l, stg)) = self
            .dense_q6k_layers
            .get(&(g_key, u_key, d_key))
            .and_then(|l| {
                self.dense_q6k_staging
                    .get(l.session)
                    .copied()
                    .flatten()
                    .map(|s| (l, s))
            })
        {
            let r_tiles = n.div_ceil(32);
            if r_tiles <= stg.max_r_tiles {
                let res = (|| -> Result<(), String> {
                    sc.x.resize(n * k, 0.0);
                    for ln in 0..n {
                        std::ptr::copy_nonoverlapping(xn_row(ln), sc.x.as_mut_ptr().add(ln * k), k);
                    }
                    for rt in 0..r_tiles {
                        if !pack_moe_x_tile(sc.x.as_ptr(), k, n, rt, |m| m, stg.x.ptr as *mut u16) {
                            return Err("npu verify q6k ffn: nonfinite/fp16-range input".into());
                        }
                    }
                    let y_slice_bytes = r_tiles * (k / 32) * 2048;
                    let descs = stg.d.ptr as *mut oxn::MoeDesc;
                    for (s, &(w_slot, w_off)) in q6l.slices.iter().enumerate() {
                        std::ptr::write_unaligned(
                            descs.add(s),
                            oxn::MoeDesc::with_wslot(
                                0,
                                w_slot,
                                w_off,
                                (s * y_slice_bytes) as u32,
                                r_tiles as u32,
                            ),
                        );
                    }
                    oxn::cache::dcache_clean(
                        stg.d.ptr,
                        q6l.slices.len() * std::mem::size_of::<oxn::MoeDesc>(),
                    );
                    self.ctx.run_moe_ffn(
                        q6l.session,
                        &oxn::MoeFfnArgs {
                            x_slot: stg.x.slot,
                            x_off: 0,
                            w_slot: stg.x.slot,
                            w_off: 0,
                            y_slot: stg.y.slot,
                            y_off: 0,
                            d_slot: stg.d.slot,
                            d_off: 0,
                            k: k as u32,
                            ff: q6l.ff_slice as u32,
                            experts: q6l.e_slices as u32,
                            gate_kind: oxn::MOE_KIND_Q6K_8X8,
                            down_kind: oxn::MOE_KIND_Q6K_8X8,
                            flags: oxn::MOE_F_PER_EXPERT_WSLOT,
                        },
                    )?;
                    // Copy x1 into contiguous `ffn_g` (size `n * k`) so unpack_moe_y_tile_sum_add
                    // writes summed output+residual into `sc.x` without touching `x2` until verified!
                    sc.ffn_g.resize(n * k, 0.0);
                    for ln in 0..n {
                        std::ptr::copy_nonoverlapping(
                            x1_row(ln),
                            sc.ffn_g.as_mut_ptr().add(ln * k),
                            k,
                        );
                    }
                    let y_slice_u16 = y_slice_bytes / 2;
                    for rt in 0..r_tiles {
                        if !unpack_moe_y_tile_sum_add(
                            stg.y.ptr as *const u16,
                            y_slice_u16,
                            q6l.e_slices,
                            k,
                            n,
                            rt,
                            sc.ffn_g.as_ptr(),
                            sc.x.as_mut_ptr(),
                        ) {
                            return Err("npu verify q6k ffn: nonfinite output".into());
                        }
                    }
                    for ln in 0..n {
                        std::ptr::copy_nonoverlapping(sc.x.as_ptr().add(ln * k), x2_row(ln), k);
                    }
                    Ok(())
                })();
                match res {
                    Ok(()) => {
                        sc.ok = true;
                        self.moe_calls.fetch_add(1, Ordering::Relaxed);
                        self.record_dense_q6k_chunk(n, k, ff, q6l.e_slices);
                        self.verify_calls.fetch_add(1, Ordering::Relaxed);
                        return true;
                    }
                    Err(e) => {
                        self.latch_error(e);
                        return false;
                    }
                }
            }
        }

        // Fast path B: fused `(gate, up)` + `down` dense HMX linears
        let (Some(fl_gu), Some(lin_d)) = (
            self.fused_linears.get(&(g_key, u_key)),
            self.linears.get(&d_key),
        ) else {
            return false;
        };
        if fl_gu.o_a != ff || fl_gu.o_b != ff || lin_d.k != ff || lin_d.o != k {
            return false;
        }
        // Fast path B1 (v0.5.15 Track 4 `:fast`/`:turbo`): W9-3 chained `OXN_GF_SWIGLU -> down`
        // in ONE single `OXN_OP_BATCH` ioctl, eliminating 44 extra FastRPC round-trips and 44 CPU
        // SwiGLU unpack/repack passes per Nanbeige verify step! Strict `OXE_NPU_VERIFY=1`
        // (`fast_swiglu == false`) stays on Fast path B2 (`f32::exp` CPU SwiGLU) for exactness.
        if fast_swiglu
            && self.swiglu_supported
            && fl_gu.swiglu_interleaved
            && swiglu_down_blobs_ok(&fl_gu.lin, lin_d, self.ctx.batch_limit())
            && self.fits_swiglu_down_staging(&fl_gu.lin, lin_d, n)
        {
            if let Some(out_buf) = self.pd_usage.out_buf(fl_gu.lin.session) {
                let res = (|| -> Result<(), String> {
                    let n_pad = (n + 31) & !31;
                    let nchunks = lin_d.k / lin_d.kc;
                    let mid_off = (n_pad * lin_d.o * 2 * nchunks + 127) & !127;
                    let mid_act = NpuAct::from_raw_prepacked_at(
                        out_buf,
                        mid_off as u32,
                        fl_gu.lin.session,
                        n,
                        lin_d.k,
                        lin_d.kc,
                    )?;
                    let act = self.ctx.act_zero_pad(
                        fl_gu.lin.session,
                        0,
                        n,
                        fl_gu.lin.k,
                        fl_gu.lin.kc,
                    )?;
                    if !self.pack_verify(&act, n, fl_gu.lin.k, xn_row) {
                        return Err("npu verify swiglu ffn: nonfinite/fp16-range input".into());
                    }
                    let no = self
                        .ctx
                        .run_swiglu_and_down(&fl_gu.lin, lin_d, &act, &mid_act)?;
                    sc.x.resize(n * k, 0.0);
                    if !BatchOut::Single(no).read_verify(0, k, &mut sc.x, self.verify_tiles) {
                        return Err("npu verify swiglu ffn: nonfinite output".into());
                    }
                    for ln in 0..n {
                        add_f32_slice(sc.x.as_ptr().add(ln * k), x1_row(ln), x2_row(ln), k);
                    }
                    Ok(())
                })();
                match res {
                    Ok(()) => {
                        sc.ok = true;
                        self.calls.fetch_add(1, Ordering::Relaxed);
                        self.rows.fetch_add((2 * n) as u64, Ordering::Relaxed);
                        self.gemm_flops
                            .fetch_add(6 * n as u64 * k as u64 * ff as u64, Ordering::Relaxed);
                        self.batch_calls.fetch_add(1, Ordering::Relaxed);
                        self.verify_calls.fetch_add(2, Ordering::Relaxed);
                        return true;
                    }
                    Err(e) => {
                        self.latch_error(e);
                        return false;
                    }
                }
            }
        }

        // Fast path B2: unfused `gate_up -> CPU f32 SwiGLU -> down` (unpacking interleaved
        // `[g_j, u_j]` tiles transparently below) so strict `OXE_NPU_VERIFY=1` matches CPU `f32::exp`.
        let res = (|| -> Result<u64, String> {
            let mut bcalls = 0u64;
            sc.ffn_g.resize(n * (2 * ff), 0.0);
            if self.run_verify_single(&fl_gu.lin, n, xn_row, &mut sc.ffn_g)? {
                bcalls += 1;
            }
            sc.ffn_h.resize(n * ff, 0.0);
            if fl_gu.swiglu_interleaved {
                let n_pairs = ff / 32;
                for ln in 0..n {
                    let row = &sc.ffn_g[ln * 2 * ff..(ln + 1) * 2 * ff];
                    let dst = &mut sc.ffn_h[ln * ff..(ln + 1) * ff];
                    for j in 0..n_pairs {
                        let g_sl = &row[(2 * j) * 32..(2 * j + 1) * 32];
                        let u_sl = &row[(2 * j + 1) * 32..(2 * j + 2) * 32];
                        kernels_sys::ops::swiglu(g_sl, u_sl, &mut dst[j * 32..(j + 1) * 32]);
                    }
                }
            } else {
                for ln in 0..n {
                    let row = &sc.ffn_g[ln * 2 * ff..(ln + 1) * 2 * ff];
                    kernels_sys::ops::swiglu(
                        &row[..ff],
                        &row[ff..2 * ff],
                        &mut sc.ffn_h[ln * ff..(ln + 1) * ff],
                    );
                }
            }
            sc.x.resize(n * k, 0.0);
            if self.run_verify_single(lin_d, n, |ln| sc.ffn_h.as_ptr().add(ln * ff), &mut sc.x)? {
                bcalls += 1;
            }
            for ln in 0..n {
                add_f32_slice(sc.x.as_ptr().add(ln * k), x1_row(ln), x2_row(ln), k);
            }
            Ok(bcalls)
        })();
        match res {
            Ok(bcalls) => {
                sc.ok = true;
                self.calls.fetch_add(2, Ordering::Relaxed);
                self.rows.fetch_add((2 * n) as u64, Ordering::Relaxed);
                self.gemm_flops
                    .fetch_add(6 * n as u64 * k as u64 * ff as u64, Ordering::Relaxed);
                if bcalls > 0 {
                    self.batch_calls.fetch_add(bcalls, Ordering::Relaxed);
                }
                self.verify_calls.fetch_add(2, Ordering::Relaxed);
                true
            }
            Err(e) => {
                self.latch_error(e);
                false
            }
        }
    }

    /// Synchronous `tid == 0` pure-dense speculative verify `lm_head` (`T = 6..16`):
    /// computes `verify_scratch.logits[0..n * vocab]` on HMX when `plan.output` was placed in PD0.
    ///
    /// # Safety
    /// Called ONLY on `tid == 0` before a team barrier.
    pub(crate) unsafe fn verify_lm_head(
        &self,
        out_key: usize,
        n: usize,
        xn_row: impl Fn(usize) -> *const f32,
    ) -> bool {
        let sc = &mut *self.verify_scratch.get();
        sc.ok = false;
        if self.is_failed() || n < NPU_DENSE_VERIFY_MIN_T || n > self.cfg.max_rows {
            return false;
        }
        let Some(lin) = self.linears.get(&out_key) else {
            return false;
        };
        if !self.fits_staging(lin, n) {
            return false;
        }
        self.drain_async();
        sc.logits.resize(n * lin.o, 0.0);
        match self.run_verify_single(lin, n, xn_row, &mut sc.logits) {
            Ok(batched) => {
                sc.ok = true;
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.rows.fetch_add(n as u64, Ordering::Relaxed);
                self.gemm_flops.fetch_add(
                    2 * n as u64 * lin.k as u64 * lin.o as u64,
                    Ordering::Relaxed,
                );
                if batched {
                    self.batch_calls.fetch_add(1, Ordering::Relaxed);
                }
                self.verify_calls.fetch_add(1, Ordering::Relaxed);
                true
            }
            Err(e) => {
                self.latch_error(e);
                false
            }
        }
    }

    // ------------------------------------------------------------ legacy sync + cpu_f32 paths

    pub(crate) fn cpu_f32_selected(&self, key: usize, decode: bool) -> bool {
        (!decode || self.cfg.recurrent == RecurrentMode::F32Both)
            && self.cpu_f32.as_ref().is_some_and(|r| r.contains(key))
    }
    /// Same exclusive output ownership as the CPU dense unit / decode matvec.
    #[expect(clippy::too_many_arguments)]
    pub(crate) unsafe fn cpu_f32(
        &self,
        key: usize,
        decode: bool,
        n: usize,
        c0: usize,
        c1: usize,
        x: *const f32,
        out: *mut f32,
        os: usize,
        add: *const f32,
    ) -> bool {
        self.cpu_f32_selected(key, decode)
            && self
                .cpu_f32
                .as_ref()
                .unwrap()
                .project(key, n, c0, c1, x, out, os, add)
    }

    /// Single-thread synchronous projection transaction (used by `pf_shared_overlap`, `qwen35moe`
    /// dense units, and unit tests). Checks finiteness before committing any row (important when
    /// residual `add` aliases `out`).
    ///
    /// # Safety
    /// Caller owns all `n` output rows at stride `os` and keeps `n * K` input values and optional
    /// `n` output-width residual rows immutable until return.
    pub(crate) unsafe fn run(
        &self,
        key: usize,
        n: usize,
        x: *const f32,
        out: *mut f32,
        os: usize,
        add: *const f32,
    ) -> bool {
        let Some(lin) = self.linears.get(&key) else {
            return false;
        };
        let wait_start = Instant::now();
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.stats.lock_wait_s += wait_start.elapsed().as_secs_f64();
        let projection_start = Instant::now();
        let mut phase = [0f64; 4];
        if self.is_failed() || inner.stats.first_error.is_some() {
            return false;
        }
        self.drain_async();
        let result = (|| -> Result<(), String> {
            let Inner { output, audit, .. } = &mut *inner;
            let chunk_n = self.dense_chunk_n(key, n);
            if chunk_n == 0 || os < lin.o {
                return Err("npu prefill: projection bounds".into());
            }
            let input = std::slice::from_raw_parts(x, n * lin.k);
            output.resize(
                n.checked_mul(lin.o)
                    .ok_or("npu prefill: output size overflow")?,
                0.0,
            );
            let mut row0 = 0usize;
            while row0 < n {
                let cn = chunk_n.min(n - row0);
                let t = Instant::now();
                let act = self.ctx.act_zero_pad(lin.session, 0, cn, lin.k, lin.kc)?;
                let cin = &input[row0 * lin.k..(row0 + cn) * lin.k];
                for rt in 0..cn / 32 {
                    if !act.put_tile_rows_checked(
                        rt,
                        0,
                        lin.k,
                        &cin[rt * 32 * lin.k..(rt + 1) * 32 * lin.k],
                    ) {
                        return Err("npu prefill: nonfinite/fp16-range input".into());
                    }
                }
                for row in cn / 32 * 32..cn {
                    if !act.put_checked(row, 0, &cin[row * lin.k..(row + 1) * lin.k]) {
                        return Err("npu prefill: nonfinite/fp16-range input".into());
                    }
                }
                phase[0] += t.elapsed().as_secs_f64();
                let t = Instant::now();
                let y = self.ctx.run(lin, &act)?;
                phase[1] += t.elapsed().as_secs_f64();
                let t = Instant::now();
                let cout = &mut output[row0 * lin.o..(row0 + cn) * lin.o];
                for rt in 0..cn / 32 {
                    if !y.tile_rows_checked(
                        rt,
                        0,
                        lin.o,
                        &mut cout[rt * 32 * lin.o..(rt + 1) * 32 * lin.o],
                    ) {
                        return Err("npu prefill: nonfinite output".into());
                    }
                }
                for row in cn / 32 * 32..cn {
                    if !y.row_checked(row, 0, &mut cout[row * lin.o..(row + 1) * lin.o]) {
                        return Err("npu prefill: nonfinite output".into());
                    }
                }
                phase[2] += t.elapsed().as_secs_f64();
                row0 += cn;
            }
            if let Some(a) = audit.get_mut(&key) {
                a.observe(n, x, output);
            }
            let t = Instant::now();
            for row in 0..n {
                if add.is_null() {
                    std::ptr::copy_nonoverlapping(
                        output.as_ptr().add(row * lin.o),
                        out.add(row * os),
                        lin.o,
                    );
                } else {
                    add_f32_slice(
                        output.as_ptr().add(row * lin.o),
                        add.add(row * os),
                        out.add(row * os),
                        lin.o,
                    );
                }
            }
            phase[3] = t.elapsed().as_secs_f64();
            Ok(())
        })();
        inner.stats.input_s += phase[0];
        inner.stats.device_run_s += phase[1];
        inner.stats.output_s += phase[2];
        inner.stats.commit_s += phase[3];
        inner.stats.projection_s += projection_start.elapsed().as_secs_f64();
        inner.stats.host_scratch_bytes = inner.output.capacity() * std::mem::size_of::<f32>();
        match result {
            Ok(()) => {
                self.gemm_flops.fetch_add(
                    2 * n as u64 * lin.k as u64 * lin.o as u64,
                    Ordering::Relaxed,
                );
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.rows.fetch_add(n as u64, Ordering::Relaxed);
                true
            }
            Err(e) => {
                sched::forbid_fallback("HMX projection failure");
                eprintln!("oxe: npu-prefill disabled: {e}; overwrite projection on CPU");
                inner.stats.first_error = Some(e);
                self.failed.store(true, Ordering::Release);
                false
            }
        }
    }

    pub(crate) fn stats(&self) -> Stats {
        let g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut s = g.stats.clone();
        s.vtcm_ffn_submissions = self.pd_usage.vtcm_ffn_submissions.load(Ordering::Relaxed);
        s.calls += self.calls.load(Ordering::Relaxed);
        s.rows += self.rows.load(Ordering::Relaxed);
        s.gemm_flops += self.gemm_flops.load(Ordering::Relaxed);
        s.moe_calls = self.moe_calls.load(Ordering::Relaxed);
        s.moe_experts = self.moe_experts.load(Ordering::Relaxed);
        s.moe_cpu_retries = self.moe_cpu_retries.load(Ordering::Relaxed);
        s.moe_zero_copy_experts = self.moe_zero_copy_experts.load(Ordering::Relaxed);
        s.batch_calls = self.batch_calls.load(Ordering::Relaxed);
        s.verify_calls = self.verify_calls.load(Ordering::Relaxed);
        s.attn_calls = self.attn_calls();
        s.attn_kv_q8_calls = self.attn_kv_q8_calls();
        s.reserved_dma_bytes = self.pd_usage.total_reserved_bytes();
        s.pd_used_slots = self.pd_usage.used_slots(0);
        s.expert_units_started_during_shared = self.experts_during_shared.load(Ordering::Relaxed);
        s.accelerator = Some(self.ctx.stats());
        s.original_audit = g.audit.values().map(|a| a.stat.clone()).collect();
        s.original_audit.sort_by(|a, b| a.tensor.cmp(&b.tensor));
        s.host_scratch_bytes += g
            .audit
            .values()
            .flat_map(|a| a.rows.iter())
            .map(|(_, row)| row.capacity() * 4)
            .sum::<usize>();
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxn::{linear::WeightRows, Buf, GemmArgs, GemmStats};
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    };

    #[test]
    fn partial_w4a8_window_keeps_slab_prefixes_disjoint() {
        let slot = 1_597_440;
        let layers = [slot; 10];
        let pool = [336, 336, 336, 262].map(|count| count * slot);
        let (old, legacy) = layer_window_plan(&pool, &layers, 160, false);
        assert_eq!(legacy.len(), 128);
        assert_eq!(old[1], 0);
        let (hot, window) = layer_window_plan(&pool, &layers, 160, true);
        assert_eq!(window.len(), 38);
        assert_eq!(hot[1], 298 * slot);
        assert_eq!(pack_hot_slabs_multi_slice(&layers, 161, &hot).0, 123);
        assert_eq!(
            hot.iter().sum::<usize>() + window.len() * slot,
            pool.iter().sum::<usize>()
        );
        for (i, off) in window {
            assert!(off >= hot[i] && off + slot <= pool[i]);
        }
        for count in [2, 7, 10] {
            for capacity in 1..=161 {
                let pool = vec![capacity * slot; count];
                let (hot, window) = layer_window_plan(&pool, &layers[..count], 160, true);
                let mut seen = std::collections::HashSet::new();
                for (i, off) in window {
                    assert!(seen.insert((i, off)));
                    assert!(off >= hot[i] && off + slot <= pool[i]);
                }
                assert!(pack_hot_slabs_multi_slice(&layers[..count], 161, &hot).0 >= 1);
            }
        }
    }

    #[test]
    fn long_moe_attn_wire_layout_and_budget() {
        const MIB: usize = 1 << 20;
        for n in [1, 4096, 16384, 18000, 21000, 65535] {
            let fp = AttnKvLayout::new(n, 2, 128, false).unwrap();
            assert_eq!(fp.stride, n * 128);
            assert_eq!(fp.bytes, n * 1024);
            let q = AttnKvLayout::new(n, 2, 128, true).unwrap();
            assert_eq!(q.stride, (n * 136).next_multiple_of(128));
            assert_eq!(q.bytes, 4 * q.stride);
            assert_eq!(q.v_off, 2 * q.stride);
        }
        for q8 in [false, true] {
            for n in [0, 65536, usize::MAX] {
                assert!(AttnKvLayout::new(n, 2, 128, q8).is_none());
            }
            assert!(AttnKvLayout::new(1, 256, 128, q8).is_none());
            assert!(AttnKvLayout::new(1, 2, usize::MAX, q8).is_none());
        }
        let want = 64 * MIB;
        assert_eq!(moe_attn_budget(want, 700 * MIB, 8, true), Some(54 * MIB));
        assert_eq!(moe_attn_budget(want, 700 * MIB, 8, false), Some(want));
        assert_eq!(moe_attn_budget(want, 752 * MIB, 8, true), None);
        assert_eq!(moe_attn_budget(want, MAX_PD_BYTES, 8, false), None);
        assert_eq!(moe_attn_budget(want, 0, oxn::MAX_SLOTS - 3, false), None);
        assert_eq!(
            moe_attn_budget(want, 0, oxn::MAX_SLOTS - 4, false),
            Some(want)
        );
    }

    #[test]
    fn long_moe_attn_preserves_the_last_causal_row() {
        let mut npu = make_minimal_prefill_for_dual_test(32 << 20, 64 << 20);
        npu.attn_supported = true;
        npu.attn_mode = NpuAttnMode::Auto;
        npu.attn_kv_bufs = vec![Some(Buf {
            session: 0,
            slot: 9,
            ptr: std::ptr::null_mut(),
            len: 64 << 20,
        })];
        for (pos, count, prefix) in [
            (0, 65535, 65535),
            (0, 65536, 65535),
            (63488, 2048, 2047),
            (65535, 1, 1),
            (65536, 32, 32),
        ] {
            assert_eq!(npu.attn_prefix_len(pos, count, 2, 128, false), prefix);
        }
        npu.attn_kv_bufs[0].as_mut().unwrap().len = 34 << 20;
        assert_eq!(npu.attn_prefix_len(63488, 2048, 2, 128, false), 2048);
        assert_eq!(npu.attn_prefix_len(63488, 2048, 2, 128, true), 2047);
        npu.attn_mode = NpuAttnMode::Off;
        assert_eq!(npu.attn_prefix_len(63488, 2048, 2, 128, true), 2048);
    }

    #[test]
    fn verify_tiles_match_rows_with_split_k_and_partial_tail() {
        let lay = oxn::tiles::OutLayout {
            t_pad: 96,
            o: 64,
            nchunks: 2,
            ycol: true,
        };
        let mut data: Vec<u16> = (0..lay.bytes() / 2).map(|i| (i % 0x4000) as u16).collect();
        let output = BatchOut::Batched {
            base: data.as_ptr().cast(),
            entries: vec![(0, lay)],
        };
        for n in [31, 32, 33, 63, 64, 65] {
            let mut rows = vec![0.; n * lay.o];
            let mut tiles = rows.clone();
            // SAFETY: the backing vector spans the complete layout and stays live.
            unsafe {
                assert!(output.read_verify(0, lay.o, &mut rows, false));
                assert!(output.read_verify(0, lay.o, &mut tiles, true));
            }
            assert!(rows
                .iter()
                .zip(tiles)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
        // First value of the third row tile in the final K chunk.
        data[lay.chunk_bytes() / 2 + 2 * 1024] = 0x7c00;
        let output = BatchOut::Batched {
            base: data.as_ptr().cast(),
            entries: vec![(0, lay)],
        };
        let mut dst = vec![0.; 96 * lay.o];
        // SAFETY: same complete layout. Padding must never poison a live row.
        unsafe {
            assert!(output.read_verify(0, lay.o, &mut dst[..64 * lay.o], true));
            assert!(!output.read_verify(0, lay.o, &mut dst[..65 * lay.o], true));
            assert!(!output.read_verify(0, lay.o, &mut dst, true));
        }
    }

    struct Rows;
    impl WeightRows for Rows {
        fn shape(&self) -> (usize, usize) {
            (32, 32)
        }
        fn read_row(&self, r: usize, d: &mut [f32]) -> Result<(), String> {
            for (c, x) in d.iter_mut().enumerate() {
                *x = ((r + c) % 7) as f32 * 0.125 - 0.375;
            }
            Ok(())
        }
    }
    #[test]
    fn original_audit_compares_raw_float_weights_and_detects_wrong_outputs() {
        let mut a = AuditRows::prepare("fixture", &Rows).unwrap();
        let x = vec![0.5f32; 2 * 32];
        let mut y = vec![0f32; 2 * 32];
        for t in 0..2 {
            for c in 0..32 {
                y[t * 32 + c] = (0..32)
                    .map(|k| 0.5 * (((c + k) % 7) as f32 * 0.125 - 0.375))
                    .sum();
            }
        }
        let before = y.clone();
        unsafe {
            a.observe(2, x.as_ptr(), &y);
        }
        assert_eq!(a.stat.samples, 32);
        assert_eq!(a.stat.squared_error, 0.);
        assert_eq!(y, before);
        y[0] += 1.;
        unsafe {
            a.observe(2, x.as_ptr(), &y);
        }
        assert_eq!(a.stat.max_error, 1.);
        assert_eq!(a.stat.squared_error, 1.);
    }
    struct NoCalls;
    impl Backend for NoCalls {
        fn name(&self) -> &'static str {
            "no-calls"
        }
        fn sessions(&self) -> usize {
            1
        }
        fn vtcm_bytes(&self) -> u32 {
            8 << 20
        }
        fn alloc(&mut self, _: usize, _: usize) -> Result<Buf, String> {
            panic!("local admission must not call backend")
        }
        fn gemm(&mut self, _: usize, _: &GemmArgs) -> Result<GemmStats, String> {
            unreachable!()
        }
    }
    #[test]
    fn reserved_capacity_is_refused_before_backend_or_mapping() {
        let usage = Arc::new(PdUsage::new(1));
        usage.reserved[0].store(7usize << 29, Ordering::Release);
        let mut b = BoundedBackend {
            inner: Box::new(NoCalls),
            usage: Arc::clone(&usage),
            #[cfg(feature = "npu-device")]
            guarded_dma: false,
        };
        assert!(b.alloc(0, 4096).unwrap_err().contains("reserved-capacity"));
        assert!(b.alloc(0, usize::MAX).unwrap_err().contains("overflow"));
        assert!(b.alloc(1, 4096).unwrap_err().contains("session"));
        assert_eq!(usage.reserved_bytes(0), 7usize << 29);
        // Also verify FastRPC 32-slot cap refusal.
        usage.reserved[0].store(0, Ordering::Release);
        usage.slots[0].store(oxn::MAX_SLOTS, Ordering::Release);
        assert!(b.alloc(0, 4096).unwrap_err().contains("slot"));
    }

    #[test]
    fn bfd_hot_tier_packs_minicpm5_mixed_q4k_q6k_layers_into_35_slots_14_slabs() {
        // Real MiniCPM5-15B-A2.5B geometry: 27 MoE layers, K=2048, FF=512.
        // Q4_K gate/up + Q4_K down: 1,769,472 B (1.6875 MiB)
        // Q4_K gate/up + Q6_K down: 2,039,808 B (1.9453125 MiB)
        let q4_slot = 2 * oxn::moe_matrix_bytes(oxn::MOE_KIND_Q4K_8X8, 512, 2048)
            + oxn::moe_matrix_bytes(oxn::MOE_KIND_Q4K_8X8, 2048, 512);
        let q6_slot = 2 * oxn::moe_matrix_bytes(oxn::MOE_KIND_Q4K_8X8, 512, 2048)
            + oxn::moe_matrix_bytes(oxn::MOE_KIND_Q6K_8X8, 2048, 512);
        assert_eq!(q4_slot, 1_769_472);
        assert_eq!(q6_slot, 2_039_808);
        assert_eq!(q4_slot % 4096, 0);
        assert_eq!(q6_slot % 4096, 0);

        // 13 Q6_K layers + 14 Q4_K layers (worst-case consecutive Q6_K layers that sequential
        // packing would fail to pair, while BFD pairs Q6_K + Q4_K cleanly into 127.15 MiB <= 128 MiB!).
        let mut layers = vec![q6_slot; 13];
        layers.extend(vec![q4_slot; 14]);
        assert_eq!(layers.len(), 27);

        // Dense W8 (7 * 128 MiB = 896 MiB, 7 slots) + Dense staging (64 MiB, 3 slots) +
        // MoeStaging (224 MiB + 64 KiB, 4 slots) = 1184.0625 MiB, 14 slots.
        let used_bytes = (896 + 64 + 224) * (1 << 20) + (64 << 10);
        let used_slots = 14usize;
        let avail_bytes = HOT_TIER_PD_CAP - used_bytes;
        let avail_slots = oxn::MAX_SLOTS - used_slots;

        let (hot_n, slabs) =
            plan_hot_slabs_bfd(&layers, 129, avail_bytes, avail_slots, MAX_HOT_SLAB_BYTES);
        assert_eq!(
            hot_n, 35,
            "expected 35 hot slots/layer (1 shared + 34 routed)"
        );
        assert_eq!(slabs.len(), 14, "expected 14 BFD slabs for 27 mixed layers");
        let hot_bytes: usize = slabs.iter().map(|(b, _)| *b).sum();
        assert!(used_bytes + hot_bytes <= HOT_TIER_PD_CAP);
        assert!(used_slots + slabs.len() <= oxn::MAX_SLOTS);
        for &(sb, _) in &slabs {
            assert!(sb <= MAX_HOT_SLAB_BYTES);
            assert_eq!(sb % 4096, 0);
        }
    }

    struct FaultBackend {
        emu: oxn::emu::Emu,
        fail: Arc<AtomicBool>,
        calls: Arc<AtomicUsize>,
    }
    impl Backend for FaultBackend {
        fn name(&self) -> &'static str {
            "fault-emulator"
        }
        fn sessions(&self) -> usize {
            1
        }
        fn vtcm_bytes(&self) -> u32 {
            8 << 20
        }
        fn alloc(&mut self, s: usize, n: usize) -> Result<Buf, String> {
            self.emu.alloc(s, n)
        }
        fn gemm(&mut self, s: usize, a: &GemmArgs) -> Result<GemmStats, String> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let result = self.emu.gemm(s, a)?;
            if self.fail.load(Ordering::Relaxed) {
                Err("injected post-write backend failure".into())
            } else {
                Ok(result)
            }
        }
    }
    #[test]
    fn projection_commits_atomically_then_latches_without_changing_schedule() {
        let fail = Arc::new(AtomicBool::new(false));
        let calls = Arc::new(AtomicUsize::new(0));
        let pd_usage = Arc::new(PdUsage::new(1));
        let backend = BoundedBackend {
            inner: Box::new(FaultBackend {
                emu: oxn::emu::Emu::new(8 << 20, 1),
                fail: fail.clone(),
                calls: calls.clone(),
            }),
            usage: Arc::clone(&pd_usage),
            #[cfg(feature = "npu-device")]
            guarded_dma: false,
        };
        let mut ctx = NpuCtx::new(
            Box::new(backend),
            NpuConfig {
                budget_bytes: 128 << 20,
                kc_max: 0,
                ycol: true,
                pack_threads: 1,
                cpu_rows_pct: 0,
                weights: WFmt::Fp16,
                max_blob_bytes: 0,
                audit: false,
                act_bytes: DEFAULT_ACT_BYTES,
                out_bytes: DEFAULT_OUT_BYTES,
            },
        )
        .unwrap();
        let linear = ctx.add_linear_rows("fixture", &Rows).unwrap().unwrap();
        let st = ctx.stats();
        let ctx = Arc::new(ctx);
        let cmd_bufs = Arc::new(vec![None]);
        let (async_slot, async_cv, async_thread) = Prefill::spawn_async_worker(
            Arc::clone(&ctx),
            Arc::clone(&pd_usage),
            Arc::clone(&cmd_bufs),
            8 << 20,
            None,
        );
        let p = Prefill {
            cfg: Config::default(),
            ctx,
            pd_usage,
            vtcm_bytes: 8 << 20,
            cmd_bufs,
            resident_moe: false,
            unsplit_moe: false,
            early_stream: false,
            copy_verify: false,
            fully_resident_w4a8_moe: false,
            minicpm5_w4a8: false,
            triple_moe: false,
            attn_supported: false,
            attn_v2_supported: false,
            attn_mode: NpuAttnMode::Off,
            attn_hybrid_gpu_permille: None,
            attn_hybrid_ua_gpu_permille: None,
            attn_hybrid_cpu_permille: None,
            attn_kv_bufs: Vec::new(),
            attn_calls: AtomicU64::new(0),
            attn_kv_q8_calls: AtomicU64::new(0),
            linears: HashMap::from([(1, linear)]),
            fused_linears: HashMap::new(),
            lm_head_ptr: None,
            cpu_f32: None,
            moe: Vec::new(),
            placement: Placement::Even(1),
            moe_slab_supported: false,
            moe_gather_rows_supported: false,
            swiglu_supported: false,
            moe_layers: Vec::new(),
            w4a8_host_bank: None,
            hot_caches: Vec::new(),
            layer_windows: Vec::new(),
            dense_q6k_staging: Vec::new(),
            dense_q6k_layers: HashMap::new(),
            dense_q6k_err: AtomicBool::new(false),
            w8a8_active: false,
            verify_scratch: UnsafeCell::new(VerifyScratch::default()),
            batch_cpu_qkv: std::env::var("OXE_BATCH_CPU_QKV").as_deref() == Ok("1"),
            verify_tiles: std::env::var("OXE_NPU_VERIFY_TILES").as_deref() == Ok("1"),
            pack_slots: [
                UnsafeCell::new(PackSlot::default()),
                UnsafeCell::new(PackSlot::default()),
            ],
            pack_errs: [AtomicBool::new(false), AtomicBool::new(false)],
            pack_tile_ctr: [
                sched::Padded(AtomicUsize::new(0)),
                sched::Padded(AtomicUsize::new(0)),
            ],
            unpack_slot: UnsafeCell::new(UnpackSlot::default()),
            unpack_err: AtomicBool::new(false),
            unpack_tile_ctr: sched::Padded(AtomicUsize::new(0)),
            in_flight_meta: UnsafeCell::new(InFlightMeta::default()),
            async_slot,
            async_cv,
            async_thread: Some(async_thread),
            failed: AtomicBool::new(false),
            calls: AtomicU64::new(0),
            rows: AtomicU64::new(0),
            gemm_flops: AtomicU64::new(0),
            moe_calls: AtomicU64::new(0),
            moe_experts: AtomicU64::new(0),
            moe_cpu_retries: AtomicU64::new(0),
            moe_zero_copy_experts: AtomicU64::new(0),
            batch_calls: AtomicU64::new(0),
            verify_calls: AtomicU64::new(0),
            shared_active: AtomicBool::new(false),
            experts_during_shared: AtomicU64::new(0),
            inner: Mutex::new(Inner {
                output: Vec::new(),
                audit: HashMap::new(),
                stats: Stats {
                    prepared: 1,
                    reserved_dma_bytes: st.allocated_bytes,
                    ..Default::default()
                },
            }),
        };
        assert!(!p.selected(1, 1));
        assert!(p.selected(1, 32));
        assert!(p.selected(1, MAX_PREFILL_ROWS));
        assert!(!p.selected(1, MAX_PREFILL_ROWS + 1));
        let x = vec![1.0; 33 * 32];
        let mut output = vec![9.0; 33 * 40];
        let out = output.as_mut_ptr();
        // SAFETY: live whole projection, same destination/residual deliberately.
        assert!(unsafe { p.run(1, 33, x.as_ptr(), out, 40, out) });
        for t in 0..33 {
            for c in 0..32 {
                let mut w = vec![0.0; 32];
                Rows.read_row(c, &mut w).unwrap();
                assert_eq!(output[t * 40 + c], w.iter().sum::<f32>() + 9.0);
            }
            assert_eq!(&output[t * 40 + 32..(t + 1) * 40], &[9.0; 8]);
        }
        let expected = output[0] - 9.0;
        std::thread::scope(|scope| {
            let handles = (0..2)
                .map(|_| {
                    scope.spawn(|| {
                        let mut out = vec![0.0; 32 * 40];
                        assert!(unsafe {
                            p.run(1, 32, x.as_ptr(), out.as_mut_ptr(), 40, std::ptr::null())
                        });
                        assert_eq!(out[0], expected);
                    })
                })
                .collect::<Vec<_>>();
            for h in handles {
                h.join().unwrap();
            }
        });
        output.fill(-123.0);
        fail.store(true, Ordering::Relaxed);
        assert!(!unsafe { p.run(1, 32, x.as_ptr(), out, 40, std::ptr::null()) });
        assert!(output.iter().all(|&v| v == -123.0));
        let before = calls.load(Ordering::Relaxed);
        assert!(!unsafe { p.run(1, 32, x.as_ptr(), out, 40, std::ptr::null()) });
        assert_eq!(
            calls.load(Ordering::Relaxed),
            before,
            "no retry after backend error"
        );
        assert!(
            p.selected(1, 32),
            "all workers must keep the same whole-projection unit after fault"
        );
        let st = p.stats();
        assert!(st.first_error.is_some());
        assert_eq!(st.calls, 3);
        assert_eq!(
            st.gemm_flops,
            (33 + 2 * 32) * 2 * 32 * 32,
            "failed or latched calls must not count as useful GEMM work"
        );
        assert_eq!(Config::default().recurrent, RecurrentMode::Native);
        assert!(
            st.reserved_dma_bytes > 0,
            "failed mapping ownership must not be reported as zero"
        );
    }

    #[test]
    #[expect(clippy::needless_range_loop)]
    fn plan_moe_waves_minicpm5_n1024_multi_wave_exceeds_85_pct() {
        // Real MiniCPM5-15B-A2.5B geometry at DualPipe `n_a = 512` (ub = 1024):
        // K = 2048, FF = 512 (Q4_K gate/up + Q6_K down ~= 2.04 MiB per expert), 160 active experts,
        // 512 * 8 = 4096 total pairs with Zipf-like skew, 2 x (24 MiB X/Y, 64 MiB W) banks.
        let k = 2048usize;
        let ff = 512usize;
        let n_a = 512usize;
        let exp_w_bytes = 2 * oxn::moe_matrix_bytes(oxn::MOE_KIND_Q4K_8X8, ff as u32, k as u32)
            + oxn::moe_matrix_bytes(oxn::MOE_KIND_Q6K_8X8, k as u32, ff as u32);
        let meta = MoeLayerMeta {
            ycol: false,
            gate_kind: oxn::MOE_KIND_Q4K_8X8,
            down_kind: oxn::MOE_KIND_Q6K_8X8,
            exp_w_bytes,
            shexp_in_slot0: false,
        };
        let mut active_ex: Vec<(u32, u32)> = (0..160u32)
            .map(|i| {
                let c = if i < 20 {
                    64 - i
                } else if i < 60 {
                    36 - (i - 20) / 2
                } else if i < 120 {
                    18 - (i - 60) / 6
                } else {
                    8
                };
                (c, i)
            })
            .collect();
        active_ex.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        let total_pairs: usize = active_ex.iter().map(|&(c, _)| c as usize).sum();

        let make_view = |base_off: usize| MoeStagingView {
            x_slot: 1,
            x_base: base_off,
            x_len: 24 << 20,
            x_ptr: std::ptr::null_mut(),
            w_slot: 2,
            w_base: base_off,
            w_len: 64 << 20,
            w_ptr: std::ptr::null_mut(),
            y_slot: 3,
            y_base: base_off,
            y_len: 24 << 20,
            y_ptr: std::ptr::null_mut(),
            d_slot: 4,
            d_base: base_off,
            d_len: 32 << 10,
            d_ptr: std::ptr::null_mut(),
        };
        let banks = [make_view(0), make_view(1 << 20)];
        // Real MiniCPM5 hot tier: 35 slots/layer (slot 0 = shexp, slots 1..35 = 34 routed experts)
        let mut exp_to_slot = vec![-1i32; 160];
        let mut slot_to_exp = vec![-1i32; 35];
        for s in 1..35usize {
            let e = s - 1;
            slot_to_exp[s] = e as i32;
            exp_to_slot[e] = s as i32;
        }
        let slice = MoeHotSlice {
            slab_slot: 5,
            slab_off: 0,
            ptr: std::ptr::null_mut(),
            slots: 35,
            slot_bytes: exp_w_bytes.div_ceil(4096) * 4096,
        };
        let (slot_addrs, slot_bytes) = LayerHotCache::build_slot_addrs(&[slice]);
        let hot = LayerHotCache {
            slices: vec![slice],
            slot_addrs,
            slot_bytes,
            shexp_in_slot0: true,
            is_w4a8: false,
            first_routed_slot: 1,
            slot_to_exp,
            exp_to_slot,
            freq: vec![0u64; 160],
            w4a8_bank_hits: 0,
            w4a8_repacks: 0,
        };
        let meta = MoeLayerMeta {
            shexp_in_slot0: true,
            ..meta
        };

        // Force a single large bank to exercise the wire limit. A 4K shared expert
        // consumes eight 512-row descriptors, but only one logical entry.
        let mut large = make_view(0);
        large.w_len = 512 << 20;
        large.x_len = 64 << 20;
        large.y_len = 64 << 20;
        let w4 = MoeLayerMeta {
            ycol: false,
            gate_kind: oxn::MOE_KIND_W4A8,
            down_kind: oxn::MOE_KIND_W4A8,
            exp_w_bytes: 3 * oxn::moe_matrix_bytes(oxn::MOE_KIND_W4A8, ff as u32, k as u32),
            shexp_in_slot0: true,
        };
        let tiny: Vec<_> = (0..160).map(|e| (if e < 150 { 2 } else { 1 }, e)).collect();
        TEST_NPU_MOE_PCT.with(|c| c.set(Some(None)));
        for n in [512, 4096] {
            let full = plan_moe_waves(
                n,
                k,
                ff,
                &tiny,
                w4,
                &[large],
                Some(&hot),
                true,
                12,
                4096,
                true,
                1,
            )
            .unwrap();
            assert!(full.cpu_experts.is_empty());
            let wave = &full.waves[0];
            assert_eq!(wave.entries.len(), 161);
            assert_eq!(wave.descs.len(), 160 + n / 512);
            assert_eq!(wave.routed_experts, (0..160).collect::<Vec<_>>());
        }
        let strict = plan_moe_waves(
            4096,
            k,
            ff,
            &tiny,
            meta,
            &[large],
            Some(&hot),
            true,
            12,
            4096,
            true,
            1,
        )
        .unwrap();
        assert_eq!(strict.cpu_experts, tiny[143..]);
        TEST_NPU_MOE_PCT.with(|c| c.set(None));

        // Single wave (old behavior) truncates at bank capacity!
        let one_wave = plan_moe_waves(
            n_a,
            k,
            ff,
            &active_ex,
            meta,
            &banks[..1],
            Some(&hot),
            true,
            12,
            2048,
            true,
            1,
        )
        .expect("1-wave plan");
        assert_eq!(one_wave.waves.len(), 1);
        let one_pairs: usize = one_wave.waves[0]
            .routed_experts
            .iter()
            .map(|&e| active_ex.iter().find(|&&(_, id)| id == e).unwrap().0 as usize)
            .sum();

        // 2-bank multi-wave plan (up to 3 waves) lifts HMX coverage past 85% with ZERO duplicates!
        let mw = plan_moe_waves(
            n_a,
            k,
            ff,
            &active_ex,
            meta,
            &banks,
            Some(&hot),
            true,
            12,
            2048,
            true,
            3,
        )
        .expect("multi-wave plan");
        assert!(
            mw.waves.len() >= 2,
            "expected >=2 waves at n_a=512, got {}",
            mw.waves.len()
        );
        let mut seen = HashSet::new();
        let mut mw_pairs = 0usize;
        for w in &mw.waves {
            for &e in &w.routed_experts {
                assert!(seen.insert(e), "duplicate expert {e} across waves");
                mw_pairs += active_ex.iter().find(|&&(_, id)| id == e).unwrap().0 as usize;
            }
        }
        let cpu_pairs: usize = mw.cpu_experts.iter().map(|&(c, _)| c as usize).sum();
        assert_eq!(mw_pairs + cpu_pairs, total_pairs);
        assert!(
            mw_pairs > one_pairs,
            "multi-wave pairs ({mw_pairs}) must exceed single-wave ({one_pairs})"
        );
        let pct = mw_pairs as f64 * 100.0 / total_pairs as f64;
        assert!(
            pct >= 68.0,
            "multi-wave HMX pair share {pct:.1}% < 68.0% (capacity-limited, 1-wave was {:.1}%)",
            one_pairs as f64 * 100.0 / total_pairs as f64
        );
    }

    #[test]
    fn nanbeige_npu_prepare_dedup_and_cooperative_attention_parity() {
        use crate::desc::ModelDesc;
        use crate::engine::{Engine, EngineConfig};
        use crate::testkit::GgufWriter;
        use crate::weights::{Backing, LoadOptions, Verify};
        use gguf::GgmlType;

        let dir =
            std::env::temp_dir().join(format!("oxe-nanbeige-npu-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("nanbeige_2loop.gguf");

        let mut w = GgufWriter {
            kv: vec![],
            n_kv: 0,
            tensors: vec![],
        };
        let a = "nanbeige";
        let (vocab, e, nh, nkvh, hd, ff, n_blocks) =
            (64u64, 256u64, 8u64, 2u64, 64u64, 512u64, 2u64);
        let (aw, kvw) = (nh * hd, nkvh * hd);
        w.str("general.architecture", a);
        w.u32("general.alignment", 32);
        for (k, v) in [
            ("block_count", n_blocks as u32),
            ("num_loops", 2),
            ("skip_loop_final_norm", 0),
            ("embedding_length", e as u32),
            ("feed_forward_length", ff as u32),
            ("attention.head_count", nh as u32),
            ("attention.head_count_kv", nkvh as u32),
            ("attention.key_length", hd as u32),
            ("attention.value_length", hd as u32),
            ("rope.dimension_count", hd as u32),
            ("context_length", 512),
            ("vocab_size", vocab as u32),
        ] {
            w.u32(&format!("{a}.{k}"), v);
        }
        w.f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-5);
        w.f32(&format!("{a}.rope.freq_base"), 120_000_000.0);
        w.tensor("token_embd.weight", &[e, vocab], GgmlType::Q4_K, 201);
        w.tensor("output_norm.weight", &[e], GgmlType::F32, 202);
        w.tensor("output.weight", &[e, vocab], GgmlType::Q6_K, 203);
        for il in 0..n_blocks {
            let p = |s: &str| format!("blk.{il}.{s}");
            let s = 500 * (il + 1);
            w.tensor(&p("attn_norm.weight"), &[e], GgmlType::F32, s);
            w.tensor(&p("attn_q.weight"), &[e, aw], GgmlType::Q4_K, s + 1);
            w.tensor(&p("attn_k.weight"), &[e, kvw], GgmlType::Q4_K, s + 2);
            w.tensor(&p("attn_v.weight"), &[e, kvw], GgmlType::Q4_K, s + 3);
            w.tensor(&p("attn_output.weight"), &[aw, e], GgmlType::Q4_K, s + 4);
            w.tensor(&p("ffn_norm.weight"), &[e], GgmlType::F32, s + 5);
            w.tensor(&p("ffn_gate.weight"), &[e, ff], GgmlType::Q4_K, s + 6);
            w.tensor(&p("ffn_up.weight"), &[e, ff], GgmlType::Q4_K, s + 7);
            w.tensor(&p("ffn_down.weight"), &[ff, e], GgmlType::Q4_K, s + 8);
        }
        w.write(&path);

        let g = gguf::Gguf::open(&path).unwrap();
        let desc = ModelDesc::from_header(&g.header).unwrap();
        assert_eq!(desc.arch, "nanbeige");
        assert_eq!(desc.n_layer, 4);
        let plan = Plan::build(&g.header, &desc, 2, 512).unwrap();
        let opt = LoadOptions {
            backing: Backing::Anon,
            verify: Verify::None,
            threads: 2,
            cache_dir: None,
            progress: false,
            thp_collapse: false,
            mlock: false,
            sha_from_env: false,
            fault_in: None,
            ..LoadOptions::default()
        };
        let ws = WeightStore::load(gguf::Gguf::open(&path).unwrap(), &plan, &opt).unwrap();
        let pool = sched::Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let ecfg = EngineConfig {
            n_ctx: 512,
            logits: true,
            trace: false,
            profile: false,
        };
        let toks: Vec<u32> = (0..64).map(|i| ((i * 13 + 3) % 64) as u32).collect();

        let cpu = Engine::new(&plan, &ws, ecfg.clone()).unwrap();
        let cpu_tok = cpu.prefill(&pool, &toks, 64).unwrap();
        let cpu_logits = cpu.logits().to_vec();

        // Prepare NPU on 2-loop Nanbeige: MUST deduplicate fused_pairs (no aliased error) and
        // bump default 3 GiB weight budget to 3,400 MiB!
        for &wfmt in &[WFmt::Fp16, WFmt::W8] {
            let mut npu_eng = Engine::new(&plan, &ws, ecfg.clone()).unwrap();
            let be: Box<dyn oxn::Backend> = Box::new(oxn::emu::Emu::new(8 << 20, 1));
            npu_eng
                .enable_npu_prefill(
                    &g,
                    &ws.info.model_sha256,
                    be,
                    Config {
                        pack_threads: 2,
                        weights: wfmt,
                        ..Default::default()
                    },
                    pool.cpus(),
                )
                .unwrap();
            let npu_tok = npu_eng.prefill(&pool, &toks, 64).unwrap();
            let npu_logits = npu_eng.logits().to_vec();
            let st = npu_eng.npu_prefill_stats().unwrap();
            assert!(
                st.first_error.is_none(),
                "unexpected Nanbeige NPU error ({wfmt:?}): {:?}",
                st.first_error
            );
            assert_eq!(st.prepared, 8);
            assert_eq!(
                st.calls, 14,
                "expected 14 cooperative HMX calls across 4 looped layers, got {}",
                st.calls
            );
            let dot: f64 = npu_logits
                .iter()
                .zip(&cpu_logits)
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum();
            let na: f64 = npu_logits
                .iter()
                .map(|&a| (a as f64).powi(2))
                .sum::<f64>()
                .sqrt();
            let nb: f64 = cpu_logits
                .iter()
                .map(|&b| (b as f64).powi(2))
                .sum::<f64>()
                .sqrt();
            let cos = dot / (na * nb);
            eprintln!(
                "[nanbeige npu {wfmt:?}] calls={} na={na:.6} nb={nb:.6} cos={cos:.6} npu_tok={npu_tok} cpu_tok={cpu_tok}",
                st.calls
            );
            assert_eq!(
                npu_tok, cpu_tok,
                "Nanbeige NPU ({wfmt:?}) top-1 mismatch vs CPU"
            );
            assert!(
                cos > 0.999,
                "Nanbeige NPU ({wfmt:?}) cosine {cos:.6} <= 0.999"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn minicpm5_npu_dualpipe_kv8_and_n1024_multiwave_parity() {
        use crate::engine::{Engine, EngineConfig, EngineOptions, KvType};
        use crate::testkit::mini_minicpm5_mixed_model;
        use crate::weights::{Backing, LoadOptions, Verify};

        let dir =
            std::env::temp_dir().join(format!("oxe-minicpm5-kv8-mw-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("minicpm5_kv8_mw.gguf");
        mini_minicpm5_mixed_model(&path);

        let opt = LoadOptions {
            backing: Backing::Anon,
            verify: Verify::None,
            threads: 2,
            cache_dir: None,
            progress: false,
            thp_collapse: false,
            mlock: false,
            sha_from_env: false,
            fault_in: None,
            ..LoadOptions::default()
        };
        let loaded = crate::load::open(&path, 2, 1280, &opt).unwrap();
        let (plan, ws) = (&loaded.plan, &loaded.ws);
        let pool = sched::Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let ecfg = EngineConfig {
            n_ctx: 1280,
            logits: true,
            trace: false,
            profile: false,
        };
        let cos_sim = |a: &[f32], b: &[f32]| -> f64 {
            let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
            let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum::<f64>().sqrt();
            dot / (na * nb)
        };

        // 1. KV8 DualPipe parity (`n = 256`, `KvType::KV8`)!
        let toks256: Vec<u32> = (0..256).map(|i| ((i * 19 + 5) % 64) as u32).collect();
        let kv8_opts = EngineOptions {
            kv_type: Some(KvType::KV8),
            ..Default::default()
        };
        let cpu_kv8 = Engine::with_options(plan, ws, ecfg.clone(), kv8_opts).unwrap();
        let mut cpu_kv8_hid = Vec::new();
        let cpu_kv8_tok = cpu_kv8
            .prefill_ext(&pool, &toks256, 256, Some(&mut cpu_kv8_hid))
            .unwrap();
        let cpu_kv8_logits = cpu_kv8.logits().to_vec();

        let mut dual_kv8 = Engine::with_options(plan, ws, ecfg.clone(), kv8_opts).unwrap();
        dual_kv8.set_dual_microbatch(Some(true));
        let be: Box<dyn oxn::Backend> = Box::new(oxn::emu::Emu::with_moe_caps(
            8 << 20,
            1,
            oxn::MOE_CAP_FFN | oxn::MOE_CAP_PER_EXPERT_WSLOT | oxn::MOE_CAP_Q6K_8X8,
        ));
        dual_kv8
            .enable_npu_prefill(
                &gguf::Gguf::open(&path).unwrap(),
                &ws.info.model_sha256,
                be,
                Config {
                    pack_threads: 2,
                    ..Default::default()
                },
                pool.cpus(),
            )
            .unwrap();
        let mut dual_kv8_hid = Vec::new();
        let dual_kv8_tok = dual_kv8
            .prefill_ext(&pool, &toks256, 256, Some(&mut dual_kv8_hid))
            .unwrap();
        let st_kv8 = dual_kv8.npu_prefill_stats().unwrap();
        assert!(st_kv8.first_error.is_none());
        assert!(
            st_kv8.calls >= 12 && st_kv8.moe_calls >= 4,
            "KV8 DualPipe did not activate: calls={} moe_calls={}",
            st_kv8.calls,
            st_kv8.moe_calls
        );
        let c_kv8 = cos_sim(dual_kv8.logits(), &cpu_kv8_logits);
        assert_eq!(dual_kv8_tok, cpu_kv8_tok, "KV8 DualPipe top-1 mismatch");
        assert!(
            c_kv8 > 0.997,
            "KV8 DualPipe vs CPU cosine {c_kv8:.6} <= 0.997"
        );
        let h_kv8 = cos_sim(&dual_kv8_hid, &cpu_kv8_hid);
        assert!(
            h_kv8 > 0.997,
            "KV8 DualPipe hidden cosine {h_kv8:.6} <= 0.997"
        );
        // Also verify KV8 DualPipe vs sequential NPU KV8 (`ubatch=128`, same W8 weights): > 0.9999!
        let mut seq_kv8 = Engine::with_options(
            plan,
            ws,
            ecfg.clone(),
            EngineOptions {
                kv_type: Some(KvType::KV8),
                ..Default::default()
            },
        )
        .unwrap();
        let be_seq: Box<dyn oxn::Backend> = Box::new(oxn::emu::Emu::with_moe_caps(
            8 << 20,
            1,
            oxn::MOE_CAP_FFN | oxn::MOE_CAP_PER_EXPERT_WSLOT | oxn::MOE_CAP_Q6K_8X8,
        ));
        seq_kv8
            .enable_npu_prefill(
                &gguf::Gguf::open(&path).unwrap(),
                &ws.info.model_sha256,
                be_seq,
                Config {
                    pack_threads: 2,
                    ..Default::default()
                },
                pool.cpus(),
            )
            .unwrap();
        let seq_kv8_tok = seq_kv8.prefill(&pool, &toks256, 128).unwrap();
        let c_seq_kv8 = cos_sim(dual_kv8.logits(), seq_kv8.logits());
        assert_eq!(
            dual_kv8_tok, seq_kv8_tok,
            "KV8 DualPipe vs seq NPU top-1 mismatch"
        );
        // Note: `seq_kv8` runs tokens [96..128) on CPU Q4K/Q6K (75% HMX split), whereas DualPipe
        // runs 100% of tokens on HMX W8, so cosine matches W8 vs Q4K/Q6K precision (> 0.998).
        assert!(
            c_seq_kv8 > 0.998,
            "KV8 DualPipe vs seq NPU cosine {c_seq_kv8:.6} <= 0.998"
        );

        // 2. `n = 1024` (`pf_group = 4` default -> `uA = 512, uB = 512`, multi-wave DualPipe + dynamic tile stealing)!
        let toks1024: Vec<u32> = (0..1024).map(|i| ((i * 29 + 7) % 64) as u32).collect();
        let cpu_1024 = Engine::new(plan, ws, ecfg.clone()).unwrap();
        let cpu_1024_tok = cpu_1024.prefill(&pool, &toks1024, 256).unwrap();
        let cpu_1024_logits = cpu_1024.logits().to_vec();

        let mut dual_1024 = Engine::new(plan, ws, ecfg).unwrap();
        let be2: Box<dyn oxn::Backend> = Box::new(oxn::emu::Emu::with_moe_caps(
            8 << 20,
            1,
            oxn::MOE_CAP_FFN | oxn::MOE_CAP_PER_EXPERT_WSLOT | oxn::MOE_CAP_Q6K_8X8,
        ));
        dual_1024
            .enable_npu_prefill(
                &gguf::Gguf::open(&path).unwrap(),
                &ws.info.model_sha256,
                be2,
                Config {
                    pack_threads: 2,
                    ..Default::default()
                },
                pool.cpus(),
            )
            .unwrap();
        let dual_1024_tok = dual_1024.prefill(&pool, &toks1024, 256).unwrap();
        let st_1024 = dual_1024.npu_prefill_stats().unwrap();
        assert!(st_1024.first_error.is_none());
        let c_1024 = cos_sim(dual_1024.logits(), &cpu_1024_logits);
        assert_eq!(
            dual_1024_tok, cpu_1024_tok,
            "n=1024 DualPipe top-1 mismatch"
        );
        assert!(
            c_1024 > 0.999,
            "n=1024 DualPipe cosine {c_1024:.6} <= 0.999"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nanbeige_npu_chunk_tiling_multisession_and_q6k_moe_ffn_parity() {
        use crate::desc::ModelDesc;
        use crate::engine::{Engine, EngineConfig};
        use crate::testkit::GgufWriter;
        use crate::weights::{Backing, LoadOptions, Verify};
        use gguf::GgmlType;

        // Verify Nanbeige4.3-3B slice plan and single-session DMA/slot fit math:
        // K = 3072, FF = 10752 = 3 * 3584 (`MOE_KIND_Q6K_8X8`), 21 Q6_K dense FFN blocks.
        assert_eq!(dense_q6k_slice_plan(3072, 10752), Some((3, 3584)));
        let gate_b = oxn::moe_matrix_bytes(oxn::MOE_KIND_Q6K_8X8, 3584, 3072);
        let down_b = oxn::moe_matrix_bytes(oxn::MOE_KIND_Q6K_8X8, 3072, 3584);
        let slice_b = (2 * gate_b + down_b).div_ceil(4096) * 4096;
        let slices_per_slab = MAX_HOT_SLAB_BYTES / slice_b;
        assert_eq!(slices_per_slab, 4);
        let q6k_slabs = (21 * 3usize).div_ceil(slices_per_slab);
        assert_eq!(q6k_slabs, 16);
        let q6k_dma = 21 * 3 * slice_b + (3 + 9) * (1 << 20) + (64 << 10);
        // 3 dense staging + 8 dense W8 slabs (attn + blk.1 FFN) + 3 Q6K staging + 16 Q6K slabs = 30 <= 32!
        assert!(3 + 8 + 3 + q6k_slabs <= oxn::MAX_SLOTS);
        assert!(
            (2 * DEFAULT_ACT_BYTES + DEFAULT_OUT_BYTES) + (8 * (128 << 20)) + q6k_dma
                <= MAX_PD_BYTES
        );

        let dir =
            std::env::temp_dir().join(format!("oxe-nanbeige-q6k-tile-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("nanbeige_q6k_2loop.gguf");

        // 2-loop Nanbeige with Q6_K dense FFNs (`K = 256, FF = 768 = 3 * 256` on blk.0, Q8_0 down
        // on blk.1 to mirror real Nanbeige4.3-3B's 21 Q6_K + 1 Q8_0 down mix!).
        let mut w = GgufWriter {
            kv: vec![],
            n_kv: 0,
            tensors: vec![],
        };
        let a = "nanbeige";
        let (vocab, e, nh, nkvh, hd, ff, n_blocks) =
            (64u64, 256u64, 12u64, 2u64, 128u64, 768u64, 2u64);
        let (aw, kvw) = (nh * hd, nkvh * hd);
        w.str("general.architecture", a);
        w.u32("general.alignment", 32);
        for (k, v) in [
            ("block_count", n_blocks as u32),
            ("num_loops", 2),
            ("skip_loop_final_norm", 0),
            ("embedding_length", e as u32),
            ("feed_forward_length", ff as u32),
            ("attention.head_count", nh as u32),
            ("attention.head_count_kv", nkvh as u32),
            ("attention.key_length", hd as u32),
            ("attention.value_length", hd as u32),
            ("rope.dimension_count", hd as u32),
            ("context_length", 512),
            ("vocab_size", vocab as u32),
        ] {
            w.u32(&format!("{a}.{k}"), v);
        }
        w.f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-5);
        w.f32(&format!("{a}.rope.freq_base"), 120_000_000.0);
        w.tensor("token_embd.weight", &[e, vocab], GgmlType::Q8_0, 201);
        w.tensor("output_norm.weight", &[e], GgmlType::F32, 202);
        w.tensor("output.weight", &[e, vocab], GgmlType::Q6_K, 203);
        for il in 0..n_blocks {
            let p = |s: &str| format!("blk.{il}.{s}");
            let s = 700 * (il + 1);
            w.tensor(&p("attn_norm.weight"), &[e], GgmlType::F32, s);
            w.tensor(&p("attn_q.weight"), &[e, aw], GgmlType::Q6_K, s + 1);
            w.tensor(&p("attn_k.weight"), &[e, kvw], GgmlType::Q6_K, s + 2);
            w.tensor(&p("attn_v.weight"), &[e, kvw], GgmlType::Q6_K, s + 3);
            w.tensor(&p("attn_output.weight"), &[aw, e], GgmlType::Q6_K, s + 4);
            w.tensor(&p("ffn_norm.weight"), &[e], GgmlType::F32, s + 5);
            w.tensor(&p("ffn_gate.weight"), &[e, ff], GgmlType::Q6_K, s + 6);
            w.tensor(&p("ffn_up.weight"), &[e, ff], GgmlType::Q6_K, s + 7);
            let dn_ty = if il == 0 {
                GgmlType::Q6_K
            } else {
                GgmlType::Q8_0
            };
            w.tensor(&p("ffn_down.weight"), &[ff, e], dn_ty, s + 8);
        }
        // Real Q6_K weights have small super-block scales (~5e-4); scale down synthetic Q6_K
        // super-block `d` from `0.0078` to `0.0005` (f16 0x1018) so 4 looped SwiGLU layers stay
        // comfortably in FP16 range (just like real Nanbeige4.3-3B-Q6_K.gguf).
        let small_d = [0x18u8, 0x10]; // f16 ~0.0005
        for (_, _, ty, data) in &mut w.tensors {
            if *ty == GgmlType::Q6_K {
                for blk in data.chunks_mut(210) {
                    blk[208..210].copy_from_slice(&small_d);
                }
            }
        }
        w.write(&path);

        let g = gguf::Gguf::open(&path).unwrap();
        let desc = ModelDesc::from_header(&g.header).unwrap();
        let plan = Plan::build(&g.header, &desc, 2, 512).unwrap();
        let opt = LoadOptions {
            backing: Backing::Anon,
            verify: Verify::None,
            threads: 2,
            cache_dir: None,
            progress: false,
            thp_collapse: false,
            mlock: false,
            sha_from_env: false,
            fault_in: None,
            ..LoadOptions::default()
        };
        let ws = WeightStore::load(gguf::Gguf::open(&path).unwrap(), &plan, &opt).unwrap();
        let pool = sched::Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let ecfg = EngineConfig {
            n_ctx: 512,
            logits: true,
            trace: false,
            profile: false,
        };
        let toks: Vec<u32> = (0..128).map(|i| ((i * 19 + 5) % 64) as u32).collect();
        let cos_sim = |a: &[f32], b: &[f32]| -> f64 {
            let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
            let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            dot / (na * nb)
        };

        let cpu = Engine::new(&plan, &ws, ecfg.clone()).unwrap();
        let mut cpu_hid = Vec::new();
        let cpu_tok = cpu
            .prefill_ext(&pool, &toks, 128, Some(&mut cpu_hid))
            .unwrap();
        let cpu_logits = cpu.logits().to_vec();

        // 1. Tight staging buffers (`act_bytes = 64 KiB`, `out_bytes = 128 KiB`) on 2-session W8:
        //    forces multi-chunk cooperative auto-tiling on attn_output, ffn_gate+up, and ffn_down
        //    (e.g. `ffn_gate+up` O=1536 -> max_fit_n=32, so `t_npu=96` splits into 3 chunks of 32!)
        //    AND verifies 2-session `blk % 2` layer-local placement!
        let mut eng_chunked = Engine::new(&plan, &ws, ecfg.clone()).unwrap();
        let be_2s: Box<dyn oxn::Backend> = Box::new(oxn::emu::Emu::new(8 << 20, 2));
        eng_chunked
            .enable_npu_prefill(
                &g,
                &ws.info.model_sha256,
                be_2s,
                Config {
                    pack_threads: 2,
                    weights: WFmt::W8,
                    act_bytes: 128 << 10,
                    out_bytes: 128 << 10,
                    ..Default::default()
                },
                pool.cpus(),
            )
            .unwrap();
        let ch_tok = eng_chunked.prefill(&pool, &toks, 128).unwrap();
        let ch_st = eng_chunked.npu_prefill_stats().unwrap();
        assert!(ch_st.first_error.is_none(), "{:?}", ch_st.first_error);
        // Must have executed multiple chunks across attn_q, attn_out, ffn_gate+up, ffn_down
        // (far more than 16 unchunked calls, proving zero silent CPU fallback!).
        assert!(
            ch_st.calls >= 24,
            "expected multi-chunk HMX calls >= 24, got {}",
            ch_st.calls
        );
        let ch_cos = cos_sim(eng_chunked.logits(), &cpu_logits);
        eprintln!(
            "[nanbeige chunked 2-sess W8] calls={} rows={} cos={ch_cos:.6} tok={ch_tok} cpu={cpu_tok}",
            ch_st.calls, ch_st.rows
        );
        assert_eq!(ch_tok, cpu_tok);
        assert!(ch_cos >= 0.999, "chunked W8 cos {ch_cos:.6} < 0.999");

        // 2. Single-session native Q6_K dense FFN via `OXN_OP_MOE_FFN` (`MOE_KIND_Q6K_8X8`):
        //    blk.0 (all Q6_K) runs through `OXN_OP_MOE_FFN`, while blk.1 (Q8_0 down) runs on W8.
        let mut eng_q6k = Engine::new(&plan, &ws, ecfg).unwrap();
        let be_q6k: Box<dyn oxn::Backend> = Box::new(oxn::emu::Emu::with_moe_caps(
            8 << 20,
            1,
            oxn::MOE_CAP_FFN | oxn::MOE_CAP_PER_EXPERT_WSLOT | oxn::MOE_CAP_Q6K_8X8,
        ));
        eng_q6k
            .enable_npu_prefill(
                &g,
                &ws.info.model_sha256,
                be_q6k,
                Config {
                    pack_threads: 2,
                    weights: WFmt::W8,
                    ..Default::default()
                },
                pool.cpus(),
            )
            .unwrap();
        let q6_tok = eng_q6k.prefill(&pool, &toks, 128).unwrap();
        let q6_st = eng_q6k.npu_prefill_stats().unwrap();
        assert!(q6_st.first_error.is_none(), "{:?}", q6_st.first_error);
        assert!(
            q6_st.moe_enabled,
            "Q6_K dense FFN should enable moe_enabled"
        );
        // blk.0 runs twice (Loop 1 + Loop 2) via OXN_OP_MOE_FFN -> at least 2 moe_calls!
        assert!(
            q6_st.moe_calls >= 2,
            "expected >= 2 Q6_K dense FFN OXN_OP_MOE_FFN calls, got {}",
            q6_st.moe_calls
        );
        let q6_cos = cos_sim(eng_q6k.logits(), &cpu_logits);
        eprintln!(
            "[nanbeige native Q6_K OXN_OP_MOE_FFN] dense_calls={} moe_calls={} moe_experts={} cos={q6_cos:.6} tok={q6_tok} cpu={cpu_tok}",
            q6_st.calls, q6_st.moe_calls, q6_st.moe_experts
        );
        assert_eq!(q6_tok, cpu_tok);
        assert!(
            q6_cos >= 0.9995,
            "native Q6_K dense FFN end-to-end cos {q6_cos:.6} < 0.9995"
        );

        // 3. Explicit E = 3 multi-slice (`FF = 768 = 3 * 256`) Q6_K dense FFN parity check
        //    exercising `copy_dense_q6k_slice` (column-slicing `W_down` across 3 slices) +
        //    `OXN_OP_MOE_FFN` (`MOE_KIND_Q6K_8X8`, `E = 3`) + `unpack_moe_y_tile_sum_add`
        //    directly against CPU `Q6_K` dense FFN (`cos_sim >= 0.9999`)!
        {
            let Ffn::Dense(f0) = &plan.layers[0].ffn else {
                unreachable!()
            };
            let wg = *ws.get(f0.gate);
            let wu = *ws.get(f0.up);
            let wd = *ws.get(f0.down);
            let k = e as usize;
            let ff_full = ff as usize;
            let e_slices = 3usize;
            let ff_slice = ff_full / e_slices; // 256
            let t_rows = 45usize; // non-multiple of 32 to test tail rows too
            let r_tiles = t_rows.div_ceil(32); // 2
            let mut x_in = vec![0.0f32; t_rows * k];
            let mut res_in = vec![0.0f32; t_rows * k];
            for (i, v) in x_in.iter_mut().enumerate() {
                *v = ((i * 37 % 101) as f32 - 50.0) * 0.02;
            }
            for (i, v) in res_in.iter_mut().enumerate() {
                *v = ((i * 19 % 89) as f32 - 44.0) * 0.015;
            }
            // CPU Q6_K dense FFN reference using `kernels_sys::ops::mv` + `ops::swiglu` + residual
            let mut cpu_out = vec![0.0f32; t_rows * k];
            let act_ty = wg.qtype().act();
            let mut aq = vec![0u8; act_ty.bytes(k)];
            let mut hq = vec![0u8; wd.qtype().act().bytes(ff_full)];
            let mut g_buf = vec![0.0f32; ff_full];
            let mut u_buf = vec![0.0f32; ff_full];
            let mut h_buf = vec![0.0f32; ff_full];
            let mut d_buf = vec![0.0f32; k];
            let wg_bytes =
                unsafe { std::slice::from_raw_parts(wg.ptr as *const u8, wg.expert_bytes()) };
            let wu_bytes =
                unsafe { std::slice::from_raw_parts(wu.ptr as *const u8, wu.expert_bytes()) };
            let wd_bytes =
                unsafe { std::slice::from_raw_parts(wd.ptr as *const u8, wd.expert_bytes()) };
            for r in 0..t_rows {
                kernels_sys::quantize_act(act_ty, &x_in[r * k..(r + 1) * k], &mut aq);
                kernels_sys::gemv(QType::Q6K, k, &mut g_buf, wg_bytes, &aq);
                kernels_sys::gemv(QType::Q6K, k, &mut u_buf, wu_bytes, &aq);
                kernels_sys::ops::swiglu(&g_buf, &u_buf, &mut h_buf);
                kernels_sys::quantize_act(wd.qtype().act(), &h_buf, &mut hq);
                kernels_sys::gemv(QType::Q6K, ff_full, &mut d_buf, wd_bytes, &hq);
                for c in 0..k {
                    cpu_out[r * k + c] = d_buf[c] + res_in[r * k + c];
                }
            }
            // Emu OXN_OP_MOE_FFN (`E = 3`, `FF_slice = 256`)
            let mut emu = oxn::emu::Emu::with_moe_caps(
                8 << 20,
                1,
                oxn::MOE_CAP_FFN | oxn::MOE_CAP_PER_EXPERT_WSLOT | oxn::MOE_CAP_Q6K_8X8,
            );
            let gate_b = oxn::moe_matrix_bytes(oxn::MOE_KIND_Q6K_8X8, ff_slice as u32, k as u32);
            let down_b = oxn::moe_matrix_bytes(oxn::MOE_KIND_Q6K_8X8, k as u32, ff_slice as u32);
            let slice_b = (2 * gate_b + down_b).div_ceil(4096) * 4096;
            let nkt = k / 32;
            let y_slice_bytes = r_tiles * nkt * 2048;
            let bx = emu.alloc(0, y_slice_bytes.div_ceil(4096) * 4096).unwrap();
            let by = emu
                .alloc(0, (e_slices * y_slice_bytes).div_ceil(4096) * 4096)
                .unwrap();
            let bd = emu.alloc(0, 64 << 10).unwrap();
            let bw = emu.alloc(0, e_slices * slice_b).unwrap();
            unsafe {
                for rt in 0..r_tiles {
                    assert!(pack_moe_x_tile(
                        x_in.as_ptr(),
                        k,
                        t_rows,
                        rt,
                        |m| m,
                        bx.ptr as *mut u16,
                    ));
                }
                let descs = bd.ptr as *mut oxn::MoeDesc;
                for s in 0..e_slices {
                    copy_dense_q6k_slice(
                        bw.ptr.add(s * slice_b),
                        wg,
                        wu,
                        wd,
                        k,
                        ff_full,
                        ff_slice,
                        s,
                    );
                    std::ptr::write_unaligned(
                        descs.add(s),
                        oxn::MoeDesc::with_wslot(
                            0,
                            bw.slot,
                            (s * slice_b) as u32,
                            (s * y_slice_bytes) as u32,
                            r_tiles as u32,
                        ),
                    );
                }
            }
            emu.moe_ffn(
                0,
                &oxn::MoeFfnArgs {
                    x_slot: bx.slot,
                    x_off: 0,
                    w_slot: bx.slot,
                    w_off: 0,
                    y_slot: by.slot,
                    y_off: 0,
                    d_slot: bd.slot,
                    d_off: 0,
                    k: k as u32,
                    ff: ff_slice as u32,
                    experts: e_slices as u32,
                    gate_kind: oxn::MOE_KIND_Q6K_8X8,
                    down_kind: oxn::MOE_KIND_Q6K_8X8,
                    flags: oxn::MOE_F_PER_EXPERT_WSLOT,
                },
            )
            .unwrap();
            let mut npu_out = vec![0.0f32; t_rows * k];
            unsafe {
                for rt in 0..r_tiles {
                    assert!(unpack_moe_y_tile_sum_add(
                        by.ptr as *const u16,
                        y_slice_bytes / 2,
                        e_slices,
                        k,
                        t_rows,
                        rt,
                        res_in.as_ptr(),
                        npu_out.as_mut_ptr(),
                    ));
                }
            }
            let cos3 = cos_sim(&npu_out, &cpu_out);
            eprintln!("[nanbeige E=3 Q6_K dense FFN slice parity] cos={cos3:.7}");
            assert!(
                cos3 >= 0.9999,
                "E=3 Q6_K dense FFN slice parity cos {cos3:.7} < 0.9999"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bounded_backend_forwards_all_wave5_capabilities_and_ops() {
        let caps_be = oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL);
        let usage = Arc::new(PdUsage::new(1));
        let mut bb_on = BoundedBackend {
            inner: Box::new(caps_be),
            usage: Arc::clone(&usage),
            #[cfg(feature = "npu-device")]
            guarded_dma: false,
        };
        assert!(bb_on.supports_moe_ffn());
        assert!(bb_on.supports_moe_ffn_slab());
        assert!(bb_on.supports_moe_ffn_q6k());
        assert!(bb_on.supports_hc_chain());
        assert!(bb_on.supports_hc_pre_gated());
        assert!(bb_on.supports_hc_swiglu());
        assert!(bb_on.supports_gemm_native_quant());
        assert!(bb_on.supports_batch());
        assert!(bb_on.supports_full_pass());
        assert!(bb_on.supports_vtcm_ffn());
        assert!(bb_on.supports_multi_ffn());
        assert!(bb_on.supports_w8a8());
        assert!(bb_on.supports_hc_out_act());

        // Verify `batch()` forwards cleanly instead of hitting the default "unsupported" stub.
        let bx = bb_on.alloc(0, 64 << 10).unwrap();
        let bw = bb_on.alloc(0, 64 << 10).unwrap();
        let by = bb_on.alloc(0, 64 << 10).unwrap();
        let bc = bb_on.alloc(0, 4096).unwrap();
        // Also verify `PdUsage` captured the `slot == 2` output buffer transparently.
        assert_eq!(by.slot, 2);
        assert_eq!(usage.out_buf(0).map(|b| b.slot), Some(2));
        let cmd = oxn::BatchCmd::gemm(&oxn::GemmArgs {
            x_slot: bx.slot,
            x_off: 0,
            w_slot: bw.slot,
            w_off: 0,
            y_slot: by.slot,
            y_off: 0,
            t: 32,
            k: 64,
            o: 32,
            flags: oxn::GF_YCOL,
            r: 0,
            c: 0,
        });
        unsafe {
            std::ptr::write_unaligned(bc.ptr as *mut oxn::BatchCmd, cmd);
        }
        bb_on
            .batch(
                0,
                &oxn::BatchArgs {
                    cmd_slot: bc.slot,
                    cmd_off: 0,
                    count: 1,
                    flags: 0,
                },
            )
            .expect("BoundedBackend::batch must forward to inner backend");
        // Verify `gemm_w8a8()` forwards cleanly (Emu returns its own error or Ok, never the
        // default trait stub "w8a8 gemm unsupported on this backend").
        let w8a8_res = bb_on.gemm_w8a8(
            0,
            &oxn::GemmW8a8Args {
                x_slot: bx.slot,
                x_off: 0,
                w_slot: bw.slot,
                w_off: 0,
                y_slot: by.slot,
                y_off: 0,
                t: 32,
                k: 64,
                o: 32,
                k_blk: 64,
                flags: oxn::W8A8_F_YCOL | oxn::W8A8_F_X_TILES,
                shift_plus_1: 0,
                vtcm_cap: 0,
            },
        );
        if let Err(ref e) = w8a8_res {
            assert!(
                !e.contains("unsupported"),
                "BoundedBackend::gemm_w8a8 hit default unsupported stub: {e}"
            );
        }

        // And with a legacy backend (`caps == 0`), all capability queries return `false`.
        let mut legacy = BoundedBackend {
            inner: Box::new(oxn::emu::Emu::new(8 << 20, 1)),
            usage: Arc::new(PdUsage::new(1)),
            #[cfg(feature = "npu-device")]
            guarded_dma: false,
        };
        assert!(!legacy.supports_moe_ffn());
        assert!(!legacy.supports_hc_pre_gated());
        assert!(!legacy.supports_hc_swiglu());
        assert!(!legacy.supports_gemm_native_quant());
        assert!(!legacy.supports_batch());
        assert!(!legacy.supports_full_pass());
        assert!(!legacy.supports_w8a8());
        assert!(!legacy.supports_hc_out_act());
    }

    #[test]
    fn wave5_native_quant_dense_and_oxn_op_batch_parity_and_pd_savings() {
        use crate::desc::ModelDesc;
        use crate::engine::{Engine, EngineConfig};
        use crate::testkit::GgufWriter;
        use crate::weights::{Backing, LoadOptions, Verify};
        use gguf::GgmlType;

        // Verify analytical native-quant PD weight compression vs W8:
        // - Q4_K (MiniCPM5): 4.5 bpw vs 8.0 bpw (~46% reduction: 881 -> 476 MiB)
        // - Q6_K (Nanbeige): 6.56 bpw vs 8.0 bpw (~18% reduction: -183 MiB on 22L attn)
        let q4_bytes = oxn::moe_matrix_bytes(oxn::MOE_KIND_Q4K_8X8, 4096, 4096);
        let q6_bytes = oxn::moe_matrix_bytes(oxn::MOE_KIND_Q6K_8X8, 3072, 3072);
        let w8_4k = 4096 * 4096usize;
        let w8_3k = 3072 * 3072usize;
        assert!(
            q4_bytes * 100 < w8_4k * 60,
            "Q4_K native bytes {q4_bytes} should be <60% of W8 {w8_4k}"
        );
        assert!(
            q6_bytes * 100 < w8_3k * 85,
            "Q6_K native bytes {q6_bytes} should be <85% of W8 {w8_3k}"
        );

        let dir = std::env::temp_dir().join(format!("oxe-wave5-nq-batch-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("nanbeige_wave5.gguf");

        let mut w = GgufWriter {
            kv: vec![],
            n_kv: 0,
            tensors: vec![],
        };
        let a = "nanbeige";
        let (vocab, e, nh, nkvh, hd, ff, n_blocks) =
            (64u64, 256u64, 12u64, 2u64, 128u64, 768u64, 2u64);
        let (aw, kvw) = (nh * hd, nkvh * hd);
        w.str("general.architecture", a);
        w.u32("general.alignment", 32);
        for (k, v) in [
            ("block_count", n_blocks as u32),
            ("num_loops", 2),
            ("skip_loop_final_norm", 0),
            ("embedding_length", e as u32),
            ("feed_forward_length", ff as u32),
            ("attention.head_count", nh as u32),
            ("attention.head_count_kv", nkvh as u32),
            ("attention.key_length", hd as u32),
            ("attention.value_length", hd as u32),
            ("rope.dimension_count", hd as u32),
            ("context_length", 512),
            ("vocab_size", vocab as u32),
        ] {
            w.u32(&format!("{a}.{k}"), v);
        }
        w.f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-5);
        w.f32(&format!("{a}.rope.freq_base"), 120_000_000.0);
        w.tensor("token_embd.weight", &[e, vocab], GgmlType::Q8_0, 301);
        w.tensor("output_norm.weight", &[e], GgmlType::F32, 302);
        w.tensor("output.weight", &[e, vocab], GgmlType::Q6_K, 303);
        for il in 0..n_blocks {
            let p = |s: &str| format!("blk.{il}.{s}");
            let s = 900 * (il + 1);
            w.tensor(&p("attn_norm.weight"), &[e], GgmlType::F32, s);
            // Mix Q4_K (blk.0 attn) and Q6_K (blk.1 attn) to exercise both native quant formats!
            let att_ty = if il == 0 {
                GgmlType::Q4_K
            } else {
                GgmlType::Q6_K
            };
            w.tensor(&p("attn_q.weight"), &[e, aw], att_ty, s + 1);
            w.tensor(&p("attn_k.weight"), &[e, kvw], att_ty, s + 2);
            w.tensor(&p("attn_v.weight"), &[e, kvw], att_ty, s + 3);
            w.tensor(&p("attn_output.weight"), &[aw, e], att_ty, s + 4);
            w.tensor(&p("ffn_norm.weight"), &[e], GgmlType::F32, s + 5);
            w.tensor(&p("ffn_gate.weight"), &[e, ff], GgmlType::Q6_K, s + 6);
            w.tensor(&p("ffn_up.weight"), &[e, ff], GgmlType::Q6_K, s + 7);
            let dn_ty = if il == 0 {
                GgmlType::Q6_K
            } else {
                GgmlType::Q8_0
            };
            w.tensor(&p("ffn_down.weight"), &[ff, e], dn_ty, s + 8);
        }
        let small_d = [0x18u8, 0x10]; // f16 ~0.0005
        for (_, _, ty, data) in &mut w.tensors {
            if *ty == GgmlType::Q6_K {
                for blk in data.chunks_mut(210) {
                    blk[208..210].copy_from_slice(&small_d);
                }
            } else if *ty == GgmlType::Q4_K {
                for blk in data.chunks_mut(144) {
                    blk[0..2].copy_from_slice(&small_d);
                    blk[2..4].copy_from_slice(&small_d);
                }
            }
        }
        w.write(&path);

        let g = gguf::Gguf::open(&path).unwrap();
        let desc = ModelDesc::from_header(&g.header).unwrap();
        let plan = Plan::build(&g.header, &desc, 2, 512).unwrap();
        let opt = LoadOptions {
            backing: Backing::Anon,
            verify: Verify::None,
            threads: 2,
            cache_dir: None,
            progress: false,
            thp_collapse: false,
            mlock: false,
            sha_from_env: false,
            fault_in: None,
            ..LoadOptions::default()
        };
        let ws = WeightStore::load(gguf::Gguf::open(&path).unwrap(), &plan, &opt).unwrap();
        let pool = sched::Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let ecfg = EngineConfig {
            n_ctx: 512,
            logits: true,
            trace: false,
            profile: false,
        };
        let toks: Vec<u32> = (0..128).map(|i| ((i * 23 + 7) % 64) as u32).collect();
        let cos_sim = |a: &[f32], b: &[f32]| -> f64 {
            let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
            let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            dot / (na * nb)
        };

        let cpu = Engine::new(&plan, &ws, ecfg.clone()).unwrap();
        let mut cpu_hid = Vec::new();
        let cpu_tok = cpu
            .prefill_ext(&pool, &toks, 128, Some(&mut cpu_hid))
            .unwrap();
        let cpu_logits = cpu.logits().to_vec();

        // Wave 5 native Q4_K/Q6_K dense GEMM + OXN_OP_BATCH Q+K+V
        let mut eng_w5 = Engine::new(&plan, &ws, ecfg).unwrap();
        let be_w5: Box<dyn oxn::Backend> =
            Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL));
        eng_w5
            .enable_npu_prefill(
                &g,
                &ws.info.model_sha256,
                be_w5,
                Config {
                    pack_threads: 2,
                    weights: WFmt::W8,
                    ..Default::default()
                },
                pool.cpus(),
            )
            .unwrap();
        let w5_tok = eng_w5.prefill(&pool, &toks, 128).unwrap();
        let st = eng_w5.npu_prefill_stats().unwrap();
        assert!(st.first_error.is_none(), "{:?}", st.first_error);
        // blk.0 (Q,K,V,O = 4 Q4_K) + blk.1 (Q,K,V,O,gate+up = 5 Q6_K) + lm_head (1 Q6_K) = 10 native quant linears!
        assert!(
            st.native_quant_linears >= 9,
            "expected >= 9 native quant dense linears, got {}",
            st.native_quant_linears
        );
        // 4 looped attention layers batched Q+K+V in ONE OXN_OP_BATCH each -> >= 4 batch calls!
        assert!(
            st.batch_calls >= 4,
            "expected >= 4 OXN_OP_BATCH Q+K+V calls, got {}",
            st.batch_calls
        );
        let w5_cos = cos_sim(eng_w5.logits(), &cpu_logits);
        eprintln!(
            "[wave5 native Q4_K/Q6_K + OXN_OP_BATCH] nq_linears={} batch_calls={} calls={} moe_calls={} cos={w5_cos:.6} tok={w5_tok} cpu={cpu_tok}",
            st.native_quant_linears, st.batch_calls, st.calls, st.moe_calls
        );
        assert_eq!(w5_tok, cpu_tok);
        assert!(
            w5_cos >= 0.9995,
            "wave5 native quant + batch prefill cos {w5_cos:.6} < 0.9995"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nanbeige_npu_dense_speculative_verify_tree_and_chain_parity() {
        use crate::desc::ModelDesc;
        use crate::engine::{Engine, EngineConfig, EngineOptions};
        use crate::testkit::GgufWriter;
        use crate::weights::{Backing, LoadOptions, Verify};
        use gguf::GgmlType;

        let dir = std::env::temp_dir().join(format!("oxe-nanbeige-verify-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("nanbeige_verify_2loop.gguf");

        let mut w = GgufWriter {
            kv: vec![],
            n_kv: 0,
            tensors: vec![],
        };
        let a = "nanbeige";
        let (vocab, e, nh, nkvh, hd, ff, n_blocks) =
            (64u64, 256u64, 12u64, 2u64, 128u64, 768u64, 2u64);
        let (aw, kvw) = (nh * hd, nkvh * hd);
        w.str("general.architecture", a);
        w.u32("general.alignment", 32);
        for (k, v) in [
            ("block_count", n_blocks as u32),
            ("num_loops", 2),
            ("skip_loop_final_norm", 0),
            ("embedding_length", e as u32),
            ("feed_forward_length", ff as u32),
            ("attention.head_count", nh as u32),
            ("attention.head_count_kv", nkvh as u32),
            ("attention.key_length", hd as u32),
            ("attention.value_length", hd as u32),
            ("rope.dimension_count", hd as u32),
            ("context_length", 512),
            ("vocab_size", vocab as u32),
        ] {
            w.u32(&format!("{a}.{k}"), v);
        }
        w.f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-5);
        w.f32(&format!("{a}.rope.freq_base"), 120_000_000.0);
        w.tensor("token_embd.weight", &[e, vocab], GgmlType::Q8_0, 401);
        w.tensor("output_norm.weight", &[e], GgmlType::F32, 402);
        w.tensor("output.weight", &[e, vocab], GgmlType::Q6_K, 403);
        for il in 0..n_blocks {
            let p = |s: &str| format!("blk.{il}.{s}");
            let s = 1100 * (il + 1);
            w.tensor(&p("attn_norm.weight"), &[e], GgmlType::F32, s);
            w.tensor(&p("attn_q.weight"), &[e, aw], GgmlType::Q6_K, s + 1);
            w.tensor(&p("attn_k.weight"), &[e, kvw], GgmlType::Q6_K, s + 2);
            w.tensor(&p("attn_v.weight"), &[e, kvw], GgmlType::Q6_K, s + 3);
            w.tensor(&p("attn_output.weight"), &[aw, e], GgmlType::Q6_K, s + 4);
            w.tensor(&p("ffn_norm.weight"), &[e], GgmlType::F32, s + 5);
            w.tensor(&p("ffn_gate.weight"), &[e, ff], GgmlType::Q6_K, s + 6);
            w.tensor(&p("ffn_up.weight"), &[e, ff], GgmlType::Q6_K, s + 7);
            let dn_ty = if il == 0 {
                GgmlType::Q6_K
            } else {
                GgmlType::Q8_0
            };
            w.tensor(&p("ffn_down.weight"), &[ff, e], dn_ty, s + 8);
        }
        let small_d = [0x18u8, 0x10]; // f16 ~0.0005
        for (_, _, ty, data) in &mut w.tensors {
            if *ty == GgmlType::Q6_K {
                for blk in data.chunks_mut(210) {
                    blk[208..210].copy_from_slice(&small_d);
                }
            }
        }
        w.write(&path);

        let g = gguf::Gguf::open(&path).unwrap();
        let desc = ModelDesc::from_header(&g.header).unwrap();
        let plan = Plan::build(&g.header, &desc, 2, 512).unwrap();
        let opt = LoadOptions {
            backing: Backing::Anon,
            verify: Verify::None,
            threads: 2,
            cache_dir: None,
            progress: false,
            thp_collapse: false,
            mlock: false,
            sha_from_env: false,
            fault_in: None,
            ..LoadOptions::default()
        };
        let ws = WeightStore::load(gguf::Gguf::open(&path).unwrap(), &plan, &opt).unwrap();
        let pool = sched::Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let ecfg = EngineConfig {
            n_ctx: 512,
            logits: true,
            trace: false,
            profile: false,
        };
        let eopt = EngineOptions {
            verify_lanes: 12,
            ..EngineOptions::default()
        };
        let cos_sim = |a: &[f32], b: &[f32]| -> f64 {
            let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
            let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            dot / (na * nb)
        };

        let cpu = Engine::with_options(&plan, &ws, ecfg.clone(), eopt).unwrap();
        let mut npu = Engine::with_options(&plan, &ws, ecfg, eopt).unwrap();
        let be: Box<dyn oxn::Backend> =
            Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL));
        npu.enable_npu_prefill(
            &g,
            &ws.info.model_sha256,
            be,
            Config {
                pack_threads: 2,
                weights: WFmt::W8,
                dense_verify: true,
                ..Default::default()
            },
            pool.cpus(),
        )
        .unwrap();

        // Prefill identical prefix on both engines
        let prefix: Vec<u32> = (0..48).map(|i| ((i * 17 + 3) % 64) as u32).collect();
        let _ = cpu.prefill(&pool, &prefix, 48).unwrap();
        let _ = npu.prefill(&pool, &prefix, 48).unwrap();

        // 1. T = 4 < NPU_DENSE_VERIFY_MIN_T (6) must stay on CPU (`verify_calls == 0`)
        let small_toks = [1u32, 2, 3, 4];
        let small_parents = [-1i32, 0, 1, 0];
        let cpu_s = cpu.verify_tree(&pool, &small_toks, &small_parents);
        let npu_s = npu.verify_tree(&pool, &small_toks, &small_parents);
        let st_small = npu.npu_prefill_stats().unwrap();
        assert_eq!(
            st_small.verify_calls, 0,
            "T=4 < NPU_DENSE_VERIFY_MIN_T must not dispatch to NPU verify"
        );
        for ln in 0..4 {
            assert_eq!(npu_s[ln], cpu_s[ln]);
        }

        // 2. Linear chain verify at T = 8 (>= NPU_DENSE_VERIFY_MIN_T)
        let chain_toks = [5u32, 11, 17, 23, 29, 31, 37, 41];
        let cpu_c = cpu.verify(&pool, &chain_toks);
        let batch_before = npu.npu_prefill_stats().unwrap().batch_calls;
        let npu_c = npu.verify(&pool, &chain_toks);
        let st_chain = npu.npu_prefill_stats().unwrap();
        assert!(st_chain.first_error.is_none(), "{:?}", st_chain.first_error);
        assert!(
            st_chain.verify_calls >= 12,
            "expected >= 12 HMX verify calls across 4 looped layers + head, got {}",
            st_chain.verify_calls
        );
        assert!(
            st_chain.batch_calls >= batch_before + 4,
            "expected >= 4 OXN_OP_BATCH Q+K+V calls in verify, got {} -> {}",
            batch_before,
            st_chain.batch_calls
        );
        for ln in 0..chain_toks.len() {
            let c = cos_sim(npu.logits_lane(ln), cpu.logits_lane(ln));
            assert!(
                c >= 0.9995,
                "chain verify lane {ln} cos {c:.6} < 0.9995 (npu_tok={} cpu_tok={})",
                npu_c[ln],
                cpu_c[ln]
            );
            assert_eq!(
                npu_c[ln], cpu_c[ln],
                "chain verify lane {ln} argmax mismatch"
            );
        }

        // 3. Branching tree verify at T = 12 (non-linear multi-branch tree)
        let tree_toks = [7u32, 13, 19, 25, 31, 37, 43, 49, 55, 61, 3, 9];
        let tree_parents = [-1i32, 0, 1, 2, 0, 4, 5, 1, 7, 4, 9, 2];
        let vc_before = st_chain.verify_calls;
        let cpu_t = cpu.verify_tree(&pool, &tree_toks, &tree_parents);
        let npu_t = npu.verify_tree(&pool, &tree_toks, &tree_parents);
        let st_tree = npu.npu_prefill_stats().unwrap();
        assert!(st_tree.first_error.is_none(), "{:?}", st_tree.first_error);
        assert!(
            st_tree.verify_calls > vc_before,
            "tree verify T=12 should dispatch to NPU verify"
        );
        let mut min_tree_cos = 1.0f64;
        for ln in 0..tree_toks.len() {
            let c = cos_sim(npu.logits_lane(ln), cpu.logits_lane(ln));
            min_tree_cos = min_tree_cos.min(c);
            assert!(
                c >= 0.9995,
                "tree verify lane {ln} cos {c:.6} < 0.9995 (npu_tok={} cpu_tok={})",
                npu_t[ln],
                cpu_t[ln]
            );
            assert_eq!(
                npu_t[ln], cpu_t[ln],
                "tree verify lane {ln} argmax mismatch"
            );
        }

        // 4. Commit a non-linear branch [0, 4, 5] and verify follow-up 1-token step parity!
        cpu.commit_tree(&[0, 4, 5]);
        npu.commit_tree(&[0, 4, 5]);
        let next_tok = cpu_t[5];
        let cpu_next = cpu.step(&pool, next_tok);
        let npu_next = npu.step(&pool, next_tok);
        let next_cos = cos_sim(npu.logits(), cpu.logits());
        eprintln!(
            "[nanbeige HMX T=8..12 verify] verify_calls={} batch_calls={} min_tree_cos={min_tree_cos:.6} post_commit_cos={next_cos:.6} next={npu_next}/{cpu_next}",
            st_tree.verify_calls, st_tree.batch_calls
        );
        assert_eq!(npu_next, cpu_next);
        assert!(
            next_cos >= 0.9995,
            "post-commit_tree step cos {next_cos:.6} < 0.9995"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn contiguous_session_assignment_and_multisession_dense_q6k_4sess_parity() {
        use crate::desc::ModelDesc;
        use crate::engine::{Engine, EngineConfig, EngineOptions};
        use crate::testkit::GgufWriter;
        use crate::weights::{Backing, LoadOptions, Verify};
        use gguf::GgmlType;

        // 1. Verify contiguous-range session mapping on 22 physical Nanbeige blocks across ns=1..=5.
        for ns in 1..=5usize {
            let seq: Vec<usize> = (0..22)
                .map(|blk| contiguous_session_for_block(blk, 22, ns))
                .collect();
            for w in seq.windows(2) {
                assert!(
                    w[0] <= w[1],
                    "ns={ns}: session assignment must be monotonically non-decreasing: {seq:?}"
                );
            }
            let handoffs = seq.windows(2).filter(|w| w[0] != w[1]).count();
            assert_eq!(
                handoffs,
                ns - 1,
                "ns={ns}: expected exactly {} contiguous handoffs, got {handoffs} ({seq:?})",
                ns - 1
            );
            assert_eq!(*seq.first().unwrap(), 0);
            assert_eq!(*seq.last().unwrap(), ns - 1);
        }
        let counts_4: Vec<usize> = (0..4)
            .map(|s| {
                (0..22)
                    .filter(|&blk| contiguous_session_for_block(blk, 22, 4) == s)
                    .count()
            })
            .collect();
        assert_eq!(counts_4, vec![6, 5, 6, 5]);

        // 2. End-to-end 4-session multi-session `dense_q6k` (`OXN_OP_MOE_FFN`) prefill + verify test.
        struct RecordingBackend {
            emu: oxn::emu::Emu,
            moe_calls: Arc<[AtomicUsize; 4]>,
            dense_calls: Arc<[AtomicUsize; 4]>,
            max_alloc: Arc<[AtomicUsize; 4]>,
        }
        impl Backend for RecordingBackend {
            fn name(&self) -> &'static str {
                "recording-4sess-emu"
            }
            fn sessions(&self) -> usize {
                self.emu.sessions()
            }
            fn vtcm_bytes(&self) -> u32 {
                self.emu.vtcm_bytes()
            }
            fn alloc(&mut self, s: usize, bytes: usize) -> Result<Buf, String> {
                let b = self.emu.alloc(s, bytes)?;
                self.max_alloc[s].fetch_max(bytes, Ordering::Relaxed);
                Ok(b)
            }
            fn gemm(&mut self, s: usize, a: &GemmArgs) -> Result<GemmStats, String> {
                self.dense_calls[s].fetch_add(1, Ordering::Relaxed);
                self.emu.gemm(s, a)
            }
            fn moe_ffn(&mut self, s: usize, a: &oxn::MoeFfnArgs) -> Result<GemmStats, String> {
                self.moe_calls[s].fetch_add(1, Ordering::Relaxed);
                self.emu.moe_ffn(s, a)
            }
            fn supports_moe_ffn(&mut self) -> bool {
                self.emu.supports_moe_ffn()
            }
            fn supports_moe_ffn_slab(&mut self) -> bool {
                self.emu.supports_moe_ffn_slab()
            }
            fn supports_moe_ffn_q6k(&mut self) -> bool {
                self.emu.supports_moe_ffn_q6k()
            }
            fn supports_gemm_native_quant(&mut self) -> bool {
                self.emu.supports_gemm_native_quant()
            }
            fn batch(&mut self, s: usize, a: &oxn::BatchArgs) -> Result<GemmStats, String> {
                self.dense_calls[s].fetch_add(1, Ordering::Relaxed);
                self.emu.batch(s, a)
            }
            fn supports_batch(&mut self) -> bool {
                self.emu.supports_batch()
            }
        }

        let dir =
            std::env::temp_dir().join(format!("oxe-nanbeige-4sess-q6k-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("nanbeige_4blk_2loop.gguf");

        let mut w = GgufWriter {
            kv: vec![],
            n_kv: 0,
            tensors: vec![],
        };
        let a = "nanbeige";
        let (vocab, e, nh, nkvh, hd, ff, n_blocks) =
            (64u64, 256u64, 8u64, 2u64, 64u64, 768u64, 4u64);
        let (aw, kvw) = (nh * hd, nkvh * hd);
        w.str("general.architecture", a);
        w.u32("general.alignment", 32);
        for (k, v) in [
            ("block_count", n_blocks as u32),
            ("num_loops", 2),
            ("skip_loop_final_norm", 0),
            ("embedding_length", e as u32),
            ("feed_forward_length", ff as u32),
            ("attention.head_count", nh as u32),
            ("attention.head_count_kv", nkvh as u32),
            ("attention.key_length", hd as u32),
            ("attention.value_length", hd as u32),
            ("rope.dimension_count", hd as u32),
            ("context_length", 512),
            ("vocab_size", vocab as u32),
        ] {
            w.u32(&format!("{a}.{k}"), v);
        }
        w.f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-5);
        w.f32(&format!("{a}.rope.freq_base"), 120_000_000.0);
        w.tensor("token_embd.weight", &[e, vocab], GgmlType::Q8_0, 501);
        w.tensor("output_norm.weight", &[e], GgmlType::F32, 502);
        w.tensor("output.weight", &[e, vocab], GgmlType::Q6_K, 503);
        for il in 0..n_blocks {
            let p = |s: &str| format!("blk.{il}.{s}");
            let s = 1300 * (il + 1);
            w.tensor(&p("attn_norm.weight"), &[e], GgmlType::F32, s);
            w.tensor(&p("attn_q.weight"), &[e, aw], GgmlType::Q6_K, s + 1);
            w.tensor(&p("attn_k.weight"), &[e, kvw], GgmlType::Q6_K, s + 2);
            w.tensor(&p("attn_v.weight"), &[e, kvw], GgmlType::Q6_K, s + 3);
            w.tensor(&p("attn_output.weight"), &[aw, e], GgmlType::Q6_K, s + 4);
            w.tensor(&p("ffn_norm.weight"), &[e], GgmlType::F32, s + 5);
            w.tensor(&p("ffn_gate.weight"), &[e, ff], GgmlType::Q6_K, s + 6);
            w.tensor(&p("ffn_up.weight"), &[e, ff], GgmlType::Q6_K, s + 7);
            w.tensor(&p("ffn_down.weight"), &[ff, e], GgmlType::Q6_K, s + 8);
        }
        let small_d = [0x18u8, 0x10]; // f16 ~0.0005
        for (_, _, ty, data) in &mut w.tensors {
            if *ty == GgmlType::Q6_K {
                for blk in data.chunks_mut(210) {
                    blk[208..210].copy_from_slice(&small_d);
                }
            }
        }
        w.write(&path);

        let g = gguf::Gguf::open(&path).unwrap();
        let desc = ModelDesc::from_header(&g.header).unwrap();
        let plan = Plan::build(&g.header, &desc, 2, 512).unwrap();
        let opt = LoadOptions {
            backing: Backing::Anon,
            verify: Verify::None,
            threads: 2,
            cache_dir: None,
            progress: false,
            thp_collapse: false,
            mlock: false,
            sha_from_env: false,
            fault_in: None,
            ..LoadOptions::default()
        };
        let ws = WeightStore::load(gguf::Gguf::open(&path).unwrap(), &plan, &opt).unwrap();
        let pool = sched::Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let ecfg = EngineConfig {
            n_ctx: 512,
            logits: true,
            trace: false,
            profile: false,
        };
        let eopt = EngineOptions {
            verify_lanes: 8,
            ..EngineOptions::default()
        };
        let cos_sim = |a: &[f32], b: &[f32]| -> f64 {
            let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
            let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            dot / (na * nb)
        };

        let toks: Vec<u32> = (0..128).map(|i| ((i * 19 + 5) % 64) as u32).collect();
        let cpu = Engine::with_options(&plan, &ws, ecfg.clone(), eopt).unwrap();
        let mut cpu_hid = Vec::new();
        let cpu_tok = cpu
            .prefill_ext(&pool, &toks, 128, Some(&mut cpu_hid))
            .unwrap();
        let cpu_logits = cpu.logits().to_vec();

        let moe_calls = Arc::new([
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicUsize::new(0),
        ]);
        let dense_calls = Arc::new([
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicUsize::new(0),
        ]);
        let max_alloc = Arc::new([
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicUsize::new(0),
            AtomicUsize::new(0),
        ]);
        let be: Box<dyn Backend> = Box::new(RecordingBackend {
            emu: oxn::emu::Emu::with_moe_caps(8 << 20, 4, oxn::CAPS_ALL),
            moe_calls: Arc::clone(&moe_calls),
            dense_calls: Arc::clone(&dense_calls),
            max_alloc: Arc::clone(&max_alloc),
        });
        let mut eng = Engine::with_options(&plan, &ws, ecfg.clone(), eopt).unwrap();
        eng.enable_npu_prefill(
            &g,
            &ws.info.model_sha256,
            be,
            Config {
                pack_threads: 2,
                weights: WFmt::W8,
                dense_verify: true,
                ..Default::default()
            },
            pool.cpus(),
        )
        .unwrap();

        let mut npu_hid = Vec::new();
        let npu_tok = eng
            .prefill_ext(&pool, &toks, 128, Some(&mut npu_hid))
            .unwrap();
        let st = eng.npu_prefill_stats().unwrap();
        assert!(st.first_error.is_none(), "{:?}", st.first_error);
        assert!(
            !st.moe_enabled,
            "multi-session dense models stay on native Q6_K OXN_OP_GEMM (3 sessions vs 5)"
        );
        assert!(
            st.calls >= 8,
            "expected >= 8 dense NPU calls across 4 blocks x 2 loops, got {}",
            st.calls
        );
        for s in 0..4 {
            assert!(
                dense_calls[s].load(Ordering::Relaxed) >= 4,
                "session {s} expected >= 4 contiguous dense calls (2 loops), got {}",
                dense_calls[s].load(Ordering::Relaxed)
            );
            assert!(
                max_alloc[s].load(Ordering::Relaxed) <= (64 << 20),
                "session {s} exceeded 64 MiB single-buffer cap: {}",
                max_alloc[s].load(Ordering::Relaxed)
            );
        }
        let cos = cos_sim(eng.logits(), &cpu_logits);
        let hid_cos = cos_sim(&npu_hid, &cpu_hid);
        eprintln!(
            "[nanbeige 4-sess dense_q6k prefill] per_sess_moe={:?} cos={cos:.6} hid_cos={hid_cos:.6} tok={npu_tok}/{cpu_tok}",
            moe_calls.iter().map(|c| c.load(Ordering::Relaxed)).collect::<Vec<_>>()
        );
        assert_eq!(
            npu_tok, cpu_tok,
            "4-session dense_q6k prefill top-1 mismatch"
        );
        assert!(
            cos >= 0.9995,
            "4-session dense_q6k prefill cos {cos:.6} < 0.9995"
        );
        assert!(
            hid_cos >= 0.9995,
            "4-session dense_q6k prefill hidden cos {hid_cos:.6} < 0.9995"
        );

        // Compare 4-session native Q6_K against opt-in 1-session `dense_q6k` on the exact same model:
        // must be strictly lossless (`cos >= 0.999999`, bit-identical logits & top-1)!
        let mut eng_1s = Engine::with_options(&plan, &ws, ecfg.clone(), eopt).unwrap();
        let be_1s: Box<dyn Backend> =
            Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL));
        TEST_DENSE_Q6K_MOE.with(|c| c.set(Some(true)));
        let res_1s = eng_1s.enable_npu_prefill(
            &g,
            &ws.info.model_sha256,
            be_1s,
            Config {
                pack_threads: 2,
                weights: WFmt::W8,
                dense_verify: true,
                ..Default::default()
            },
            pool.cpus(),
        );
        TEST_DENSE_Q6K_MOE.with(|c| c.set(None));
        res_1s.unwrap();
        let mut hid_1s = Vec::new();
        let tok_1s = eng_1s
            .prefill_ext(&pool, &toks, 128, Some(&mut hid_1s))
            .unwrap();
        let cos_4_vs_1 = cos_sim(eng.logits(), eng_1s.logits());
        let hid_4_vs_1 = cos_sim(&npu_hid, &hid_1s);
        eprintln!(
            "[nanbeige 4-sess vs 1-sess dense_q6k] cos={cos_4_vs_1:.7} hid_cos={hid_4_vs_1:.7} tok={npu_tok}/{tok_1s}"
        );
        assert_eq!(npu_tok, tok_1s, "4-sess vs 1-sess top-1 mismatch");
        assert!(
            cos_4_vs_1 >= 0.999999,
            "4-sess vs 1-sess logits cos {cos_4_vs_1:.7} < 0.999999"
        );
        assert!(
            hid_4_vs_1 >= 0.999999,
            "4-sess vs 1-sess hidden cos {hid_4_vs_1:.7} < 0.999999"
        );

        // Also verify `verify` executes contiguous native Q6_K dense GEMM across all 4 sessions!
        let verify_toks = [3u32, 9, 15, 21, 27, 33, 39, 45];
        let dense_before: Vec<usize> = dense_calls
            .iter()
            .map(|c| c.load(Ordering::Relaxed))
            .collect();
        let cpu_v = cpu.verify(&pool, &verify_toks);
        let npu_v = eng.verify(&pool, &verify_toks);
        let npu_1s_v = eng_1s.verify(&pool, &verify_toks);
        for s in 0..4 {
            assert!(
                dense_calls[s].load(Ordering::Relaxed) >= dense_before[s] + 4,
                "verify did not dispatch contiguous dense GEMMs on session {s}"
            );
        }
        for ln in 0..verify_toks.len() {
            let c = cos_sim(eng.logits_lane(ln), cpu.logits_lane(ln));
            let c1 = cos_sim(eng.logits_lane(ln), eng_1s.logits_lane(ln));
            assert_eq!(
                npu_v[ln], cpu_v[ln],
                "4-sess verify lane {ln} argmax mismatch vs CPU"
            );
            assert_eq!(
                npu_v[ln], npu_1s_v[ln],
                "4-sess verify lane {ln} argmax mismatch vs 1-sess"
            );
            assert!(c >= 0.9995, "4-sess verify lane {ln} cos {c:.6} < 0.9995");
            assert!(
                c1 >= 0.999999,
                "4-sess vs 1-sess verify lane {ln} cos {c1:.7} < 0.999999"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn minicpm5_power_of_two_staging_and_zero_leak_hot_slab_under_iova_cap() {
        use crate::engine::{Engine, EngineConfig};
        use crate::testkit::mini_minicpm5_mixed_model;
        use crate::weights::{Backing, LoadOptions, Verify};

        // 1. Verify exact MiniCPM5 27-layer mixed Q4_K/Q6_K packing inside Purwa-sized power-of-2
        //    slab pools (`6 x 32 MiB + 1 x 16 MiB = 208 MiB` -> `hot_n = 3`, `7 x 32 MiB = 224 MiB` -> `hot_n = 4`).
        let q4_slot = 2 * oxn::moe_matrix_bytes(oxn::MOE_KIND_Q4K_8X8, 512, 2048)
            + oxn::moe_matrix_bytes(oxn::MOE_KIND_Q4K_8X8, 2048, 512);
        let q6_slot = 2 * oxn::moe_matrix_bytes(oxn::MOE_KIND_Q4K_8X8, 512, 2048)
            + oxn::moe_matrix_bytes(oxn::MOE_KIND_Q6K_8X8, 2048, 512);
        let mut layers = vec![q6_slot; 13];
        layers.extend(vec![q4_slot; 14]);

        let pool_208 = [
            32 << 20,
            32 << 20,
            32 << 20,
            32 << 20,
            32 << 20,
            32 << 20,
            16 << 20,
        ];
        let (hot_208, assigns_208) = pack_hot_slabs_into_bufs(&layers, 129, &pool_208);
        assert_eq!(
            hot_208, 3,
            "208 MiB Purwa slab pool must fit shexp + 2 hot experts/layer"
        );
        assert_eq!(assigns_208.len(), 27);
        for &(ei, bi, off) in &assigns_208 {
            assert_eq!(off % 4096, 0);
            assert!(off + hot_208 * layers[ei] <= pool_208[bi]);
        }

        let pool_224 = [32 << 20; 7];
        let (hot_224, assigns_224) = pack_hot_slabs_into_bufs(&layers, 129, &pool_224);
        assert_eq!(
            hot_224, 4,
            "224 MiB Purwa slab pool must fit shexp + 3 hot experts/layer"
        );
        assert_eq!(assigns_224.len(), 27);

        // 2. Simulate Linux `iommu_dma_alloc_iova` power-of-2 IOVA accounting + ceiling on MiniCPM5:
        //    verify strict power-of-2 staging buffers, zero leaked slabs, and exact CPU parity!
        struct IovaCappedBackend {
            emu: oxn::emu::Emu,
            iova_cap: usize,
            iova_used: Arc<AtomicUsize>,
            alloc_sizes: Arc<Mutex<Vec<usize>>>,
        }
        impl Backend for IovaCappedBackend {
            fn name(&self) -> &'static str {
                "iova-capped-emu"
            }
            fn sessions(&self) -> usize {
                self.emu.sessions()
            }
            fn vtcm_bytes(&self) -> u32 {
                self.emu.vtcm_bytes()
            }
            fn alloc(&mut self, s: usize, bytes: usize) -> Result<Buf, String> {
                let iova = bytes.max(4096).next_power_of_two();
                let cur = self.iova_used.load(Ordering::Relaxed);
                if cur + iova > self.iova_cap {
                    return Err(format!(
                        "fastrpc_mmap failed: ENOMEM (iova {} + {} > cap {})",
                        cur, iova, self.iova_cap
                    ));
                }
                let buf = self.emu.alloc(s, bytes)?;
                self.iova_used.store(cur + iova, Ordering::Relaxed);
                self.alloc_sizes.lock().unwrap().push(bytes);
                Ok(buf)
            }
            fn gemm(&mut self, s: usize, a: &GemmArgs) -> Result<GemmStats, String> {
                self.emu.gemm(s, a)
            }
            fn moe_ffn(&mut self, s: usize, a: &oxn::MoeFfnArgs) -> Result<GemmStats, String> {
                self.emu.moe_ffn(s, a)
            }
            fn supports_moe_ffn(&mut self) -> bool {
                self.emu.supports_moe_ffn()
            }
            fn supports_moe_ffn_slab(&mut self) -> bool {
                self.emu.supports_moe_ffn_slab()
            }
            fn supports_moe_ffn_q6k(&mut self) -> bool {
                self.emu.supports_moe_ffn_q6k()
            }
            fn supports_gemm_native_quant(&mut self) -> bool {
                self.emu.supports_gemm_native_quant()
            }
            fn batch(&mut self, s: usize, a: &oxn::BatchArgs) -> Result<GemmStats, String> {
                self.emu.batch(s, a)
            }
            fn supports_batch(&mut self) -> bool {
                self.emu.supports_batch()
            }
        }

        let dir =
            std::env::temp_dir().join(format!("oxe-minicpm5-iova-cap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("minicpm5_iova_cap.gguf");
        mini_minicpm5_mixed_model(&path);

        let opt = LoadOptions {
            backing: Backing::Anon,
            verify: Verify::None,
            threads: 2,
            cache_dir: None,
            progress: false,
            thp_collapse: false,
            mlock: false,
            sha_from_env: false,
            fault_in: None,
            ..LoadOptions::default()
        };
        let loaded = crate::load::open(&path, 2, 512, &opt).unwrap();
        let (plan, ws) = (&loaded.plan, &loaded.ws);
        let pool = sched::Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let ecfg = EngineConfig {
            n_ctx: 512,
            logits: true,
            trace: false,
            profile: false,
        };
        let toks: Vec<u32> = (0..64).map(|i| ((i * 13 + 7) % 64) as u32).collect();
        let cpu = Engine::new(plan, ws, ecfg.clone()).unwrap();
        let cpu_tok = cpu.prefill(&pool, &toks, 64).unwrap();
        let cpu_logits = cpu.logits().to_vec();

        let iova_used = Arc::new(AtomicUsize::new(0));
        let alloc_sizes = Arc::new(Mutex::new(Vec::new()));
        // 256 MiB IOVA cap fits dense staging (16+16+32=64 MiB), dense weight slab (128 MiB),
        // cmd_buf (4 KiB), MoeStaging (4+16+4+0.0625=24 MiB), AND hot-expert slab cleanly!
        let be: Box<dyn Backend> = Box::new(IovaCappedBackend {
            emu: oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL),
            iova_cap: 256 << 20,
            iova_used: Arc::clone(&iova_used),
            alloc_sizes: Arc::clone(&alloc_sizes),
        });
        let mut eng = Engine::new(plan, ws, ecfg).unwrap();
        eng.enable_npu_prefill(
            &gguf::Gguf::open(&path).unwrap(),
            &ws.info.model_sha256,
            be,
            Config {
                pack_threads: 2,
                ..Default::default()
            },
            pool.cpus(),
        )
        .unwrap();

        let sizes = alloc_sizes.lock().unwrap().clone();
        // First 3 allocations are NpuCtx act[0], act[1], out -> MUST be strict power-of-2 (16, 16, 32 MiB)!
        assert_eq!(
            sizes[0],
            16 << 20,
            "act[0] must be strict 16 MiB power of 2"
        );
        assert_eq!(
            sizes[1],
            16 << 20,
            "act[1] must be strict 16 MiB power of 2"
        );
        assert_eq!(
            sizes[2],
            32 << 20,
            "MiniCPM5 out must be strict 32 MiB power of 2"
        );
        for &sz in &sizes[..3] {
            assert!(
                sz.is_power_of_two(),
                "staging alloc {sz} must be power of 2"
            );
        }

        let npu_tok = eng.prefill(&pool, &toks, 64).unwrap();
        let st = eng.npu_prefill_stats().unwrap();
        assert!(st.first_error.is_none(), "{:?}", st.first_error);
        assert!(st.moe_enabled && st.moe_slab_supported);
        assert!(st.moe_hot_slots_per_layer >= 1);
        assert!(st.moe_zero_copy_experts > 0);
        let dot: f64 = eng
            .logits()
            .iter()
            .zip(&cpu_logits)
            .map(|(&a, &b)| a as f64 * b as f64)
            .sum();
        let na: f64 = eng
            .logits()
            .iter()
            .map(|&a| (a as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        let nb: f64 = cpu_logits
            .iter()
            .map(|&b| (b as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        let cos = dot / (na * nb);
        assert_eq!(npu_tok, cpu_tok, "MiniCPM5 IOVA-capped top-1 mismatch");
        assert!(cos >= 0.999, "MiniCPM5 IOVA-capped cos {cos:.6} < 0.999");

        // 3. Verify zero-leak hot-slab pool when `alloc_aux_buf` hits Purwa's IOVA cap mid-pool
        //    (must step down `32 -> 16 MiB` and KEEP all already-allocated slabs instead of leaking!).
        {
            let mut emu = oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL);
            let iova_cap = 208usize << 20; // fits 6 x 32 MiB + 1 x 16 MiB = 208 MiB exact
            let mut iova_used = 0usize;
            let mut pool_lens = Vec::new();
            let mut cur_slab = 32usize << 20;
            let min_slab = 16usize << 20;
            let mut failed_32 = false;
            loop {
                let iova = cur_slab.next_power_of_two();
                if iova_used + iova <= iova_cap {
                    let _ = emu.alloc(0, cur_slab).unwrap();
                    iova_used += iova;
                    pool_lens.push(cur_slab);
                } else if cur_slab > min_slab {
                    failed_32 = true;
                    cur_slab = (cur_slab / 2).max(min_slab);
                } else {
                    break;
                }
            }
            assert!(
                failed_32,
                "must have hit 32 MiB cap and stepped down to 16 MiB"
            );
            assert_eq!(
                pool_lens,
                vec![
                    32 << 20,
                    32 << 20,
                    32 << 20,
                    32 << 20,
                    32 << 20,
                    32 << 20,
                    16 << 20
                ]
            );
            let (hot_n, assigns) = pack_hot_slabs_into_bufs(&layers, 129, &pool_lens);
            assert_eq!(
                hot_n, 3,
                "zero-leak 208 MiB pool must retain all 7 slabs and pack hot_n=3"
            );
            assert_eq!(assigns.len(), 27);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[expect(clippy::needless_range_loop)]
    fn plan_moe_waves_minicpm5_n2048_16mib_halfbank_exceeds_75_pct() {
        // Real MiniCPM5-15B-A2.5B geometry at `n = 2048` with strict Po2 `16 MiB` X/Y staging
        // (`8 MiB` half-bank = 64 tiles) and `32 MiB` W staging (`16 MiB` half-bank = 7 cold
        // experts), with `shexp_in_slot0 = true` occupying all 64 tiles of Wave 0!
        let k = 2048usize;
        let ff = 512usize;
        let n = 2048usize;
        let exp_w_bytes = 2 * oxn::moe_matrix_bytes(oxn::MOE_KIND_Q4K_8X8, ff as u32, k as u32)
            + oxn::moe_matrix_bytes(oxn::MOE_KIND_Q6K_8X8, k as u32, ff as u32);
        let meta = MoeLayerMeta {
            ycol: false,
            gate_kind: oxn::MOE_KIND_Q4K_8X8,
            down_kind: oxn::MOE_KIND_Q6K_8X8,
            exp_w_bytes,
            shexp_in_slot0: true,
        };
        // 160 active experts, ~16,384 total pairs (`2048 * 8`), realistic Zipf distribution.
        let mut active_ex: Vec<(u32, u32)> = (0..160u32)
            .map(|i| {
                let c = if i < 20 {
                    260 - i * 4
                } else if i < 60 {
                    150 - (i - 20) * 2
                } else if i < 120 {
                    70 - (i - 60) / 2
                } else {
                    32
                };
                (c, i)
            })
            .collect();
        active_ex.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        let total_pairs: usize = active_ex.iter().map(|&(c, _)| c as usize).sum();

        let make_half = |base: usize| MoeStagingView {
            x_slot: 1,
            x_base: base,
            x_len: 8 << 20, // 16 MiB / 2 -> 64 tiles at K = 2048
            x_ptr: std::ptr::null_mut(),
            w_slot: 2,
            w_base: base,
            w_len: 16 << 20, // 32 MiB / 2 -> 7 cold experts
            w_ptr: std::ptr::null_mut(),
            y_slot: 3,
            y_base: base,
            y_len: 8 << 20,
            y_ptr: std::ptr::null_mut(),
            d_slot: 4,
            d_base: base,
            d_len: 32 << 10,
            d_ptr: std::ptr::null_mut(),
        };
        let banks = [make_half(0), make_half(8 << 20)];

        // Real Purwa MiniCPM5 hot tier: 28 slots/layer (slot 0 = shexp, slots 1..28 = 27 routed).
        let mut exp_to_slot = vec![-1i32; 160];
        let mut slot_to_exp = vec![-1i32; 28];
        for s in 1..28usize {
            let e = s - 1;
            slot_to_exp[s] = e as i32;
            exp_to_slot[e] = s as i32;
        }
        let slice = MoeHotSlice {
            slab_slot: 5,
            slab_off: 0,
            ptr: std::ptr::null_mut(),
            slots: 28,
            slot_bytes: exp_w_bytes.div_ceil(4096) * 4096,
        };
        let (slot_addrs, slot_bytes) = LayerHotCache::build_slot_addrs(&[slice]);
        let hot = LayerHotCache {
            slices: vec![slice],
            slot_addrs,
            slot_bytes,
            shexp_in_slot0: true,
            is_w4a8: false,
            first_routed_slot: 1,
            slot_to_exp,
            exp_to_slot,
            freq: vec![0u64; 160],
            w4a8_bank_hits: 0,
            w4a8_repacks: 0,
        };

        // Old cap `max_waves = 3`: Wave 0 is 100% shexp (64/64 tiles), leaving only Waves 1..2.
        let capped3 = plan_moe_waves(
            n,
            k,
            ff,
            &active_ex,
            meta,
            &banks,
            Some(&hot),
            true,
            8,
            2048,
            false,
            3,
        )
        .expect("3-wave plan");
        assert!(capped3.has_shexp);
        assert!(
            capped3.waves[0].routed_experts.is_empty(),
            "shexp at n=2048 occupies all 64 tiles of Wave 0"
        );
        let pairs3: usize = capped3
            .waves
            .iter()
            .flat_map(|w| w.routed_experts.iter())
            .map(|&e| active_ex.iter().find(|&&(_, id)| id == e).unwrap().0 as usize)
            .sum();

        // Uncapped `max_waves = 16`: offloads > 75% of routed pairs even with 16 MiB staging!
        let uncapped = plan_moe_waves(
            n,
            k,
            ff,
            &active_ex,
            meta,
            &banks,
            Some(&hot),
            true,
            8,
            2048,
            false,
            16,
        )
        .expect("16-wave plan");
        assert!(uncapped.has_shexp);
        assert!(
            uncapped.waves.len() > 3 && uncapped.waves.len() <= 16,
            "expected 4..=16 waves at n=2048, got {}",
            uncapped.waves.len()
        );
        let mut seen = HashSet::new();
        let mut pairs16 = 0usize;
        for w in &uncapped.waves {
            for &e in &w.routed_experts {
                assert!(seen.insert(e), "duplicate expert {e} across waves");
                pairs16 += active_ex.iter().find(|&&(_, id)| id == e).unwrap().0 as usize;
            }
        }
        let cpu_pairs: usize = uncapped.cpu_experts.iter().map(|&(c, _)| c as usize).sum();
        assert_eq!(pairs16 + cpu_pairs, total_pairs);
        let pct3 = pairs3 as f64 * 100.0 / total_pairs as f64;
        let pct16 = pairs16 as f64 * 100.0 / total_pairs as f64;
        assert!(
            pct16 >= 68.0 && pct16 > pct3 + 20.0,
            "16-wave offload {pct16:.1}% must meet capacity floor and beat 3-wave {pct3:.1}%"
        );

        // Also verify `continue`-based tile bin-packing: when a 5-tile expert cannot fit in 3
        // remaining tiles of a wave, a smaller 2-tile expert later in `active_ex` IS packed!
        let tight_view = MoeStagingView {
            x_len: 8 * (k / 32) * 2048, // exactly 8 tiles
            y_len: 8 * (k / 32) * 2048,
            w_len: 32 << 20,
            ..make_half(0)
        };
        let pack_ex = vec![(160u32, 0u32), (128, 1), (64, 2), (32, 3)]; // 5, 4, 2, 1 tiles
        let pack_meta = MoeLayerMeta {
            shexp_in_slot0: false,
            ..meta
        };
        let packed = plan_moe_waves(
            256,
            k,
            ff,
            &pack_ex,
            pack_meta,
            &[tight_view],
            None,
            true,
            8,
            512,
            true,
            1,
        )
        .expect("packed single wave");
        assert_eq!(
            packed.waves[0].routed_experts,
            vec![0, 2, 3],
            "5-tile + 2-tile + 1-tile must bin-pack all 8 tiles (skipping 4-tile expert 1 via continue)"
        );
    }

    #[test]
    fn nanbeige_w8a8_4sess_places_all_linears_and_dense_dualpipe_parity() {
        use crate::engine::{Engine, EngineConfig};
        use crate::testkit::GgufWriter;
        use crate::weights::{Backing, LoadOptions, Verify};
        use gguf::GgmlType;

        // 1. Verify `dense_split_n`: 75% default across widths, 90% when `w8a8` is active.
        assert_eq!(dense_split_n(2048, 8, false, false), 1536);
        assert_eq!(dense_split_n(2048, 11, false, false), 1536);
        assert_eq!(dense_split_n(1024, 8, false, true), 896);
        assert_eq!(dense_split_n(256, 8, false, true), 224);

        let dir = std::env::temp_dir().join(format!(
            "oxe-nanbeige-w8a8-dual-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("nanbeige_w8a8_4blk_2loop.gguf");

        // 2-loop Nanbeige with `K = 512` (`K % 512 == 0` -> W8A8-eligible on every linear!),
        // `FF = 1024`, `nh = 8, nkv = 2, hd = 64` (`att_w = 512, kvw = 128`), 4 physical blocks
        // across 4 sessions (6 unique linears/block = 24/24 total, mirroring 132/132 for 22 blocks!).
        let mut w = GgufWriter {
            kv: vec![],
            n_kv: 0,
            tensors: vec![],
        };
        let a = "nanbeige";
        let (vocab, e, nh, nkvh, hd, ff, n_blocks) =
            (64u64, 512u64, 8u64, 2u64, 64u64, 1024u64, 4u64);
        let (aw, kvw) = (nh * hd, nkvh * hd);
        w.str("general.architecture", a);
        w.u32("general.alignment", 32);
        for (k, v) in [
            ("block_count", n_blocks as u32),
            ("num_loops", 2),
            ("skip_loop_final_norm", 0),
            ("embedding_length", e as u32),
            ("feed_forward_length", ff as u32),
            ("attention.head_count", nh as u32),
            ("attention.head_count_kv", nkvh as u32),
            ("attention.key_length", hd as u32),
            ("attention.value_length", hd as u32),
            ("rope.dimension_count", hd as u32),
            ("context_length", 512),
        ] {
            w.u32(&format!("{a}.{k}"), v);
        }
        w.f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-6);
        w.f32(&format!("{a}.rope.freq_base"), 10000.0);
        w.u32(&format!("{a}.vocab_size"), vocab as u32);
        w.tensor("token_embd.weight", &[e, vocab], GgmlType::Q8_0, 201);
        w.tensor("output_norm.weight", &[e], GgmlType::F32, 202);
        w.tensor("output.weight", &[e, vocab], GgmlType::Q6_K, 203);
        for blk in 0..n_blocks {
            let p = |s: &str| format!("blk.{blk}.{s}");
            let s = 900 * (blk + 1);
            w.tensor(&p("attn_norm.weight"), &[e], GgmlType::F32, s);
            w.tensor(&p("ffn_norm.weight"), &[e], GgmlType::F32, s + 5);
            // Mix Q8_0 on blk.0 and Q6_K on blk.1..3 just like real Nanbeige4.3-3B!
            let ty = if blk == 0 {
                GgmlType::Q8_0
            } else {
                GgmlType::Q6_K
            };
            w.tensor(&p("attn_q.weight"), &[e, aw], ty, s + 1);
            w.tensor(&p("attn_k.weight"), &[e, kvw], ty, s + 2);
            w.tensor(&p("attn_v.weight"), &[e, kvw], ty, s + 3);
            w.tensor(&p("attn_output.weight"), &[aw, e], ty, s + 4);
            w.tensor(&p("ffn_gate.weight"), &[e, ff], ty, s + 6);
            w.tensor(&p("ffn_up.weight"), &[e, ff], ty, s + 7);
            w.tensor(&p("ffn_down.weight"), &[ff, e], ty, s + 8);
        }
        // Keep synthetic Q6_K/Q8_0 weights in realistic small-magnitude range for 8 looped layers.
        let small_d_q6 = [0x18u8, 0x10]; // f16 ~0.0005
        let small_d_q8 = [0x00u8, 0x14]; // f16 ~0.001
        for (name, _, ty, data) in &mut w.tensors {
            if name == "token_embd.weight" {
                continue;
            }
            if *ty == GgmlType::Q6_K {
                for blk in data.chunks_mut(210) {
                    blk[208..210].copy_from_slice(&small_d_q6);
                }
            } else if *ty == GgmlType::Q8_0 {
                for blk in data.chunks_mut(34) {
                    blk[0..2].copy_from_slice(&small_d_q8);
                }
            }
        }
        w.write(&path);

        let opt = LoadOptions {
            backing: Backing::Anon,
            verify: Verify::None,
            threads: 2,
            cache_dir: None,
            progress: false,
            thp_collapse: false,
            mlock: false,
            sha_from_env: false,
            fault_in: None,
            ..LoadOptions::default()
        };
        let loaded = crate::load::open(&path, 2, 512, &opt).unwrap();
        let (plan, ws) = (&loaded.plan, &loaded.ws);
        let pool = sched::Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let ecfg = EngineConfig {
            n_ctx: 512,
            logits: true,
            trace: false,
            profile: false,
        };
        let toks: Vec<u32> = (0..256).map(|i| ((i * 17 + 3) % 64) as u32).collect();
        let cpu = Engine::new(plan, ws, ecfg.clone()).unwrap();
        let cpu_tok = cpu.prefill(&pool, &toks, 256).unwrap();
        let cpu_logits = cpu.logits().to_vec();

        // Thread-local W8A8 auto override (zero global env mutation -> safe under parallel tests!).
        let auto_w8a8 = oxn::wfmt::W8a8Config {
            mode: oxn::wfmt::W8a8Mode::Auto,
            k_blk: 512,
            fwht64: true,
            two_pass: true,
        };
        let make_4sess_w8a8 = |dual: bool| -> Engine<'_> {
            let mut eng = Engine::new(plan, ws, ecfg.clone()).unwrap();
            eng.set_dual_microbatch(Some(dual));
            let be: Box<dyn oxn::Backend> =
                Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 4, oxn::CAPS_ALL));
            TEST_W8A8_CFG.with(|c| c.set(Some(auto_w8a8)));
            let res = eng.enable_npu_prefill(
                &gguf::Gguf::open(&path).unwrap(),
                &ws.info.model_sha256,
                be,
                Config {
                    pack_threads: 2,
                    ..Default::default()
                },
                pool.cpus(),
            );
            TEST_W8A8_CFG.with(|c| c.set(None));
            res.unwrap();
            eng
        };

        let single = make_4sess_w8a8(false);
        let dual = make_4sess_w8a8(true);

        // Verify ALL 24/24 unique linears (6 per physical block: q, k, v, out, gate+up, down)
        // placed cleanly across 4 sessions with ZERO skipped linears and strict Po2 32 MiB act_bytes!
        let st_pre = dual.npu_prefill_stats().unwrap();
        assert_eq!(
            st_pre.prepared,
            n_blocks as usize * 6,
            "OXN_W8A8=auto must place ALL 6*n_blocks linears (including attn_k/attn_v!), got {}/{}",
            st_pre.prepared,
            n_blocks as usize * 6
        );
        assert_eq!(
            st_pre.skipped, 0,
            "OXN_W8A8=auto must have ZERO CPU fallback"
        );

        let single_tok = single.prefill(&pool, &toks, 256).unwrap();
        let dual_tok = dual.prefill(&pool, &toks, 256).unwrap();
        let st_s = single.npu_prefill_stats().unwrap();
        let st_d = dual.npu_prefill_stats().unwrap();
        assert!(st_s.first_error.is_none());
        assert!(st_d.first_error.is_none());
        assert!(
            st_d.batch_calls >= 16,
            "Nanbeige Dense DualPipe must use OXN_OP_BATCH for uA/uB QKV (got batch_calls={})",
            st_d.batch_calls
        );

        let cos_sim = |a: &[f32], b: &[f32]| -> f64 {
            let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
            let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum::<f64>().sqrt();
            dot / (na * nb)
        };
        let cos_dual_vs_single = cos_sim(dual.logits(), single.logits());
        let cos_dual_vs_cpu = cos_sim(dual.logits(), &cpu_logits);
        assert_eq!(
            dual_tok, single_tok,
            "Nanbeige Dense DualPipe top-1 mismatch vs single-batch"
        );
        assert_eq!(
            dual_tok, cpu_tok,
            "Nanbeige Dense DualPipe top-1 mismatch vs CPU"
        );
        // Note: `single` runs [224..256) on CPU Q6_K/Q8_0 (90% W8A8 split), whereas `dual` runs
        // 100% of tokens [0..256) on HMX W8A8; verify strict parity vs full-100% single-batch too!
        assert!(
            cos_dual_vs_cpu > 0.99,
            "Nanbeige W8A8 DualPipe vs CPU cosine {cos_dual_vs_cpu:.6} <= 0.99"
        );
        assert!(
            cos_dual_vs_single > 0.999,
            "Nanbeige W8A8 DualPipe vs 90%-split single cosine {cos_dual_vs_single:.6} <= 0.999"
        );

        // Compare Dense DualPipe (100% HMX) vs single-batch at `nth = 1` (100% HMX): cos >= 0.99999!
        let pool1 = sched::Pool::new(&[0], std::time::Duration::from_micros(50)).unwrap();
        let single_100 = make_4sess_w8a8(false);
        let single_100_tok = single_100.prefill(&pool1, &toks, 256).unwrap();
        let cos_exact = cos_sim(dual.logits(), single_100.logits());
        assert_eq!(
            dual_tok, single_100_tok,
            "Nanbeige Dense DualPipe vs 100%-HMX single top-1 mismatch"
        );
        assert!(
            cos_exact >= 0.99999,
            "Nanbeige Dense DualPipe vs 100%-HMX single cosine {cos_exact:.7} < 0.99999"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nanbeige_large_k_q6k_kc_tiling_3sess_and_4sess_parity() {
        use crate::engine::{Engine, EngineConfig};
        use crate::testkit::GgufWriter;
        use crate::weights::{Backing, LoadOptions, Verify};
        use gguf::GgmlType;

        // 1. Verify `kc_for_limit` math on real large-K dense shapes.
        assert_eq!(kc_for_limit(10752, 4096), 3584);
        assert_eq!(10752 / 3584, 3);
        assert_eq!(3584 % 256, 0);
        assert_eq!(kc_for_limit(6144, 4096), 3072);
        assert_eq!(kc_for_limit(3072, 4096), 3072);
        assert_eq!(kc_for_limit(4096, 4096), 4096);
        assert_eq!(kc_for_limit(8192, 4096), 4096);
        assert_eq!(kc_for_limit(11008, 4096), 2752); // 2752 % 256 != 0 -> rejected by pick_dense_kc_max for native quant
        assert_ne!(2752 % 256, 0);

        // 2. Build a 4-block 2-loop Nanbeige model with exact `FF = 10752` (`3 * 3584`) Q6_K weights.
        let dir = std::env::temp_dir().join(format!(
            "oxe-nanbeige-largek-q6k-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("nanbeige_ff10752_4blk.gguf");

        let mut w = GgufWriter {
            kv: vec![],
            n_kv: 0,
            tensors: vec![],
        };
        let a = "nanbeige";
        let (vocab, e, nh, nkvh, hd, ff, n_blocks) =
            (64u64, 256u64, 4u64, 2u64, 64u64, 10752u64, 4u64);
        let (aw, kvw) = (nh * hd, nkvh * hd);
        w.str("general.architecture", a);
        w.u32("general.alignment", 32);
        for (k, v) in [
            ("block_count", n_blocks as u32),
            ("num_loops", 2),
            ("skip_loop_final_norm", 0),
            ("embedding_length", e as u32),
            ("feed_forward_length", ff as u32),
            ("attention.head_count", nh as u32),
            ("attention.head_count_kv", nkvh as u32),
            ("attention.key_length", hd as u32),
            ("attention.value_length", hd as u32),
            ("rope.dimension_count", hd as u32),
            ("context_length", 256),
            ("vocab_size", vocab as u32),
        ] {
            w.u32(&format!("{a}.{k}"), v);
        }
        w.f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-5);
        w.f32(&format!("{a}.rope.freq_base"), 10000.0);
        w.tensor("token_embd.weight", &[e, vocab], GgmlType::Q8_0, 701);
        w.tensor("output_norm.weight", &[e], GgmlType::F32, 702);
        w.tensor("output.weight", &[e, vocab], GgmlType::Q6_K, 703);
        for blk in 0..n_blocks {
            let p = |s: &str| format!("blk.{blk}.{s}");
            let s = 1700 * (blk + 1);
            w.tensor(&p("attn_norm.weight"), &[e], GgmlType::F32, s);
            w.tensor(&p("ffn_norm.weight"), &[e], GgmlType::F32, s + 5);
            w.tensor(&p("attn_q.weight"), &[e, aw], GgmlType::Q6_K, s + 1);
            w.tensor(&p("attn_k.weight"), &[e, kvw], GgmlType::Q6_K, s + 2);
            w.tensor(&p("attn_v.weight"), &[e, kvw], GgmlType::Q6_K, s + 3);
            w.tensor(&p("attn_output.weight"), &[aw, e], GgmlType::Q6_K, s + 4);
            w.tensor(&p("ffn_gate.weight"), &[e, ff], GgmlType::Q6_K, s + 6);
            w.tensor(&p("ffn_up.weight"), &[e, ff], GgmlType::Q6_K, s + 7);
            w.tensor(&p("ffn_down.weight"), &[ff, e], GgmlType::Q6_K, s + 8);
        }
        let small_d_q6 = [0x18u8, 0x10]; // f16 ~0.0005 (normal fp16 range across 8 looped layers)
        for (name, _, ty, data) in &mut w.tensors {
            if name == "token_embd.weight" {
                continue;
            }
            if *ty == GgmlType::Q6_K {
                for blk in data.chunks_mut(210) {
                    blk[208..210].copy_from_slice(&small_d_q6);
                }
            }
        }
        w.write(&path);

        let opt = LoadOptions {
            backing: Backing::Anon,
            verify: Verify::None,
            threads: 2,
            cache_dir: None,
            progress: false,
            thp_collapse: false,
            mlock: false,
            sha_from_env: false,
            fault_in: None,
            ..LoadOptions::default()
        };
        let loaded = crate::load::open(&path, 2, 256, &opt).unwrap();
        let (plan, ws) = (&loaded.plan, &loaded.ws);
        assert_eq!(pick_dense_kc_max(plan, ws, false), 4096);
        assert_eq!(pick_dense_kc_max(plan, ws, true), 0);

        let pool = sched::Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let ecfg = EngineConfig {
            n_ctx: 256,
            logits: true,
            trace: false,
            profile: false,
        };
        let toks: Vec<u32> = (0..64).map(|i| ((i * 11 + 5) % 64) as u32).collect();
        let cpu = Engine::new(plan, ws, ecfg.clone()).unwrap();
        let cpu_tok = cpu.prefill(&pool, &toks, 64).unwrap();
        let cpu_logits = cpu.logits().to_vec();

        let off_w8a8 = oxn::wfmt::W8a8Config {
            mode: oxn::wfmt::W8a8Mode::Off,
            k_blk: 512,
            fwht64: true,
            two_pass: false,
        };

        let run_ns = |ns: usize, opt_in_dense_q6k_moe: bool| -> (u32, Vec<f32>, Stats) {
            let mut eng = Engine::new(plan, ws, ecfg.clone()).unwrap();
            let be: Box<dyn oxn::Backend> =
                Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, ns, oxn::CAPS_ALL));
            TEST_W8A8_CFG.with(|c| c.set(Some(off_w8a8)));
            TEST_DENSE_Q6K_MOE.with(|c| c.set(Some(opt_in_dense_q6k_moe)));
            let res = eng.enable_npu_prefill(
                &gguf::Gguf::open(&path).unwrap(),
                &ws.info.model_sha256,
                be,
                Config {
                    pack_threads: 2,
                    weights: WFmt::W8,
                    dense_verify: false,
                    ..Default::default()
                },
                pool.cpus(),
            );
            TEST_DENSE_Q6K_MOE.with(|c| c.set(None));
            TEST_W8A8_CFG.with(|c| c.set(None));
            res.unwrap();
            let tok = eng.prefill(&pool, &toks, 64).unwrap();
            let st = eng.npu_prefill_stats().unwrap();
            (tok, eng.logits().to_vec(), st)
        };

        let (tok1_moe, logits1_moe, st1_moe) = run_ns(1, true);
        let (tok1, logits1, st1) = run_ns(1, false);
        let (tok3, logits3, st3) = run_ns(3, false);
        let (tok4, logits4, st4) = run_ns(4, false);
        assert!(
            st1_moe.first_error.is_none(),
            "ns=1 opt-in dense_q6k: {:?}",
            st1_moe.first_error
        );
        assert!(
            st1_moe.moe_enabled,
            "ns=1: opt-in OXE_NPU_DENSE_Q6K_MOE=1 must use dense_q6k_plan (OXN_OP_MOE_FFN)"
        );

        for (ns, st) in [(1usize, &st1), (3usize, &st3), (4usize, &st4)] {
            assert!(st.first_error.is_none(), "ns={ns}: {:?}", st.first_error);
            assert!(
                !st.moe_enabled,
                "ns={ns}: default Nanbeige must stay on native Q6_K OXN_OP_GEMM (kc_max=4096 + DualPipe)"
            );
            assert_eq!(
                st.prepared,
                n_blocks as usize * 6 + 1,
                "ns={ns}: expected all 24 block linears + lm_head (25) placed, got {}",
                st.prepared
            );
            assert_eq!(st.skipped, 0, "ns={ns}: expected 0 skipped linears");
            let acc = st.accelerator.expect("accelerator stats");
            assert_eq!(acc.kc_max, 4096, "ns={ns}: expected kc_max=4096");
            // 4 blocks * (q, k, v, out, gate+up = 1 blob each, down = 3 K-chunks = 3 blobs) + 1 lm_head = 33 blobs!
            assert_eq!(
                acc.blobs,
                n_blocks as usize * 8 + 1,
                "ns={ns}: ffn_down K=10752 must split into 3 x 3584 blobs (total {} blobs), got {}",
                n_blocks as usize * 8 + 1,
                acc.blobs
            );
            assert!(
                st.batch_calls >= 8,
                "ns={ns}: expected batched multi-chunk ffn_down & QKV calls, got {}",
                st.batch_calls
            );
        }

        let cos_sim = |a: &[f32], b: &[f32]| -> f64 {
            let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
            let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum::<f64>().sqrt();
            dot / (na * nb)
        };
        let cos1 = cos_sim(&logits1, &cpu_logits);
        let cos1_moe = cos_sim(&logits1_moe, &cpu_logits);
        let cos3 = cos_sim(&logits3, &cpu_logits);
        let cos4 = cos_sim(&logits4, &cpu_logits);
        let cos31_moe = cos_sim(&logits3, &logits1_moe);
        let cos31 = cos_sim(&logits3, &logits1);
        let cos34 = cos_sim(&logits3, &logits4);
        eprintln!(
            "[nanbeige FF=10752 kc=3584] cos1={cos1:.7} cos1_moe={cos1_moe:.7} cos3={cos3:.7} cos4={cos4:.7} cos31={cos31:.7} cos31_moe={cos31_moe:.7} cos34={cos34:.7} tok={tok1}/{tok1_moe}/{tok3}/{tok4}/{cpu_tok}"
        );
        assert_eq!(
            tok1, cpu_tok,
            "1-sess default large-K Q6_K top-1 mismatch vs CPU"
        );
        assert_eq!(
            tok1_moe, cpu_tok,
            "1-sess opt-in dense_q6k top-1 mismatch vs CPU"
        );
        assert_eq!(tok3, cpu_tok, "3-sess large-K Q6_K top-1 mismatch vs CPU");
        assert_eq!(tok4, cpu_tok, "4-sess large-K Q6_K top-1 mismatch vs CPU");
        assert!(
            cos1 >= 0.999,
            "1-sess default large-K Q6_K cos {cos1:.6} < 0.999"
        );
        assert!(cos3 >= 0.999, "3-sess large-K Q6_K cos {cos3:.6} < 0.999");
        assert!(cos4 >= 0.999, "4-sess large-K Q6_K cos {cos4:.6} < 0.999");
        assert!(
            cos31 >= 0.999999,
            "3-sess vs 1-sess default kc=3584 cos {cos31:.7} < 0.999999"
        );
        assert!(
            cos31_moe >= 0.999999,
            "3-sess kc=3584 vs 1-sess opt-in dense_q6k cos {cos31_moe:.7} < 0.999999"
        );
        assert!(
            cos34 >= 0.999999,
            "3-sess vs 4-sess large-K Q6_K cos {cos34:.7} < 0.999999"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nanbeige_ns1_default_kc4096_and_dense_dual_fits_excludes_lm_head() {
        use crate::engine::{Engine, EngineConfig};
        use crate::testkit::GgufWriter;
        use crate::weights::{Backing, LoadOptions, Verify};
        use gguf::GgmlType;

        let dir = std::env::temp_dir().join(format!(
            "oxe-nanbeige-ns1-dual-lmhead-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("nanbeige_lmhead.gguf");

        // Wide `lm_head` (`vocab = 4096`) + `ff = 768` so `lm_head` (`O=4096`) exceeds a 256 KiB
        // output staging cap at `n_a = 64` (512 KiB > 256 KiB), while every layer linear
        // (max fused `gate+up` `O = 1536` -> 192 KiB <= 256 KiB) fits cleanly!
        let (vocab, e, nh, nkvh, hd, ff, n_blocks) =
            (4096u64, 256u64, 8u64, 2u64, 64u64, 768u64, 2u64);
        let (aw, kvw) = (nh * hd, nkvh * hd);
        let a = "nanbeige";
        let mut w = GgufWriter {
            kv: vec![],
            n_kv: 0,
            tensors: vec![],
        };
        w.str("general.architecture", a);
        w.u32("general.alignment", 32);
        for (k, v) in [
            ("block_count", n_blocks as u32),
            ("num_loops", 2),
            ("skip_loop_final_norm", 0),
            ("embedding_length", e as u32),
            ("feed_forward_length", ff as u32),
            ("attention.head_count", nh as u32),
            ("attention.head_count_kv", nkvh as u32),
            ("attention.key_length", hd as u32),
            ("attention.value_length", hd as u32),
            ("rope.dimension_count", hd as u32),
            ("context_length", 512),
            ("vocab_size", vocab as u32),
        ] {
            w.u32(&format!("{a}.{k}"), v);
        }
        w.f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-5);
        w.f32(&format!("{a}.rope.freq_base"), 120_000_000.0);
        w.tensor("token_embd.weight", &[e, vocab], GgmlType::Q8_0, 701);
        w.tensor("output_norm.weight", &[e], GgmlType::F32, 702);
        w.tensor("output.weight", &[e, vocab], GgmlType::Q6_K, 703);
        for il in 0..n_blocks {
            let p = |s: &str| format!("blk.{il}.{s}");
            let s = 2100 * (il + 1);
            w.tensor(&p("attn_norm.weight"), &[e], GgmlType::F32, s);
            w.tensor(&p("attn_q.weight"), &[e, aw], GgmlType::Q6_K, s + 1);
            w.tensor(&p("attn_k.weight"), &[e, kvw], GgmlType::Q6_K, s + 2);
            w.tensor(&p("attn_v.weight"), &[e, kvw], GgmlType::Q6_K, s + 3);
            w.tensor(&p("attn_output.weight"), &[aw, e], GgmlType::Q6_K, s + 4);
            w.tensor(&p("ffn_norm.weight"), &[e], GgmlType::F32, s + 5);
            w.tensor(&p("ffn_gate.weight"), &[e, ff], GgmlType::Q6_K, s + 6);
            w.tensor(&p("ffn_up.weight"), &[e, ff], GgmlType::Q6_K, s + 7);
            w.tensor(&p("ffn_down.weight"), &[ff, e], GgmlType::Q6_K, s + 8);
        }
        let small_d = [0x18u8, 0x10];
        for (_, _, ty, data) in &mut w.tensors {
            if *ty == GgmlType::Q6_K {
                for blk in data.chunks_mut(210) {
                    blk[208..210].copy_from_slice(&small_d);
                }
            }
        }
        w.write(&path);

        let opt = LoadOptions {
            backing: Backing::Anon,
            verify: Verify::None,
            threads: 2,
            cache_dir: None,
            progress: false,
            thp_collapse: false,
            mlock: false,
            sha_from_env: false,
            fault_in: None,
            ..LoadOptions::default()
        };
        let loaded = crate::load::open(&path, 2, 512, &opt).unwrap();
        let (plan, ws) = (&loaded.plan, &loaded.ws);
        let pool = sched::Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();

        let off_w8a8 = oxn::wfmt::W8a8Config {
            mode: oxn::wfmt::W8a8Mode::Off,
            k_blk: 512,
            fwht64: true,
            two_pass: false,
        };
        TEST_W8A8_CFG.with(|c| c.set(Some(off_w8a8)));
        TEST_DENSE_Q6K_MOE.with(|c| c.set(Some(false)));
        let pref = Prefill::prepare(
            plan,
            ws,
            &gguf::Gguf::open(&path).unwrap(),
            &ws.info.model_sha256,
            Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL)),
            Config {
                pack_threads: 2,
                weights: WFmt::W8,
                act_bytes: 256 << 10,
                out_bytes: 256 << 10,
                ..Default::default()
            },
            pool.cpus(),
        );
        TEST_DENSE_Q6K_MOE.with(|c| c.set(None));
        TEST_W8A8_CFG.with(|c| c.set(None));
        let pref = pref.unwrap();
        let st = pref.stats();
        assert!(
            !st.moe_enabled,
            "ns=1 default Nanbeige must use native Q6_K OXN_OP_GEMM, not dense_q6k_plan"
        );
        // `ff = 768 <= 4096` needs no K-tiling (`kc_max == 0`); large `ff = 10752` on `ns=1` is
        // verified to pick `kc_max == 4096` in `nanbeige_large_k_q6k_kc_tiling_3sess_and_4sess_parity`.
        assert_eq!(st.accelerator.unwrap().kc_max, 0);
        let lm_ptr = ws.get(plan.output).ptr;
        assert!(
            pref.verify_resident(lm_ptr),
            "lm_head must be placed on ns=1"
        );
        assert_eq!(pref.lm_head_ptr, Some(lm_ptr));
        // `lm_head` itself does NOT fit `out_bytes = 256 KiB` at `n_a = 64` (`64*4096*2 = 512 KiB`),
        // yet `dense_dual_fits(64, 64)` MUST return true because `lm_head` never runs in `pf_layer_dual`!
        assert!(
            !pref.fits_staging(&pref.linears[&lm_ptr], 64),
            "sanity: lm_head must exceed 256 KiB out_bytes at n_a=64"
        );
        assert!(
            pref.dense_dual_fits(64, 64),
            "dense_dual_fits must exclude lm_head and return true"
        );
        // Causal-balanced `compute_dual_na` checks:
        // With `out_bytes = 256 KiB`, `n = 2048` (`n_a = 1280`) does not fit so it falls back to 1024;
        // verify with normal default staging (`32/64 MiB`) that `n=2048, p0=0` selects `1280`!
        assert_eq!(
            Engine::compute_dual_na_for_test("nanbeige", 2048, 0, true, Some(&pref)),
            1024
        );

        TEST_W8A8_CFG.with(|c| c.set(Some(off_w8a8)));
        TEST_DENSE_Q6K_MOE.with(|c| c.set(Some(false)));
        let pref_full = Prefill::prepare(
            plan,
            ws,
            &gguf::Gguf::open(&path).unwrap(),
            &ws.info.model_sha256,
            Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL)),
            Config {
                pack_threads: 2,
                weights: WFmt::W8,
                ..Default::default()
            },
            pool.cpus(),
        );
        TEST_DENSE_Q6K_MOE.with(|c| c.set(None));
        TEST_W8A8_CFG.with(|c| c.set(None));
        let pref_full = pref_full.unwrap();
        assert!(pref_full.dense_dual_fits(1280, 768));
        assert_eq!(
            Engine::compute_dual_na_for_test("nanbeige", 2048, 0, true, Some(&pref_full)),
            1280
        );
        assert_eq!(
            Engine::compute_dual_na_for_test("nanbeige", 2048, 512, true, Some(&pref_full)),
            1024
        );
        assert_eq!(
            Engine::compute_dual_na_for_test("nanbeige", 1536, 0, true, Some(&pref_full)),
            960
        );
        assert_eq!(
            Engine::compute_dual_na_for_test("nanbeige", 1024, 0, true, Some(&pref_full)),
            512
        );
        assert_eq!(
            Engine::compute_dual_na_for_test("minicpm5_moe", 2048, 0, true, Some(&pref_full)),
            1152
        );
        assert_eq!(
            Engine::compute_dual_na_for_test("minicpm5_moe", 2048, 256, true, Some(&pref_full)),
            1024
        );
        assert_eq!(
            Engine::compute_dual_na_for_test("minicpm5_moe", 1536, 0, true, Some(&pref_full)),
            832
        );
        assert_eq!(
            Engine::compute_dual_na_for_test("minicpm5_moe", 1536, 0, false, Some(&pref_full)),
            864
        );

        // End-to-end `pf_layer_dual` `uB-Attn || uA-FFN` reorder parity on Nanbeige (`Ffn::Dense`)!
        // Compare `vk_dual` reordered DualPipe vs non-`vk_dual` DualPipe (MUST be bit-exact!) AND
        // vs single-batch 100%-HMX NPU AND CPU across both `p0 == 0` and `p0 > 0`!
        let ecfg = EngineConfig {
            n_ctx: 512,
            logits: true,
            trace: false,
            profile: false,
        };
        let toks_a: Vec<u32> = (0..256).map(|i| ((i * 31 + 7) % 4096) as u32).collect();
        let toks_b: Vec<u32> = (0..256).map(|i| ((i * 53 + 11) % 4096) as u32).collect();
        let make_eng = |dual: bool| -> Engine<'_> {
            let mut eng = Engine::new(plan, ws, ecfg.clone()).unwrap();
            eng.set_dual_microbatch(Some(dual));
            TEST_W8A8_CFG.with(|c| c.set(Some(off_w8a8)));
            TEST_DENSE_Q6K_MOE.with(|c| c.set(Some(false)));
            let res = eng.enable_npu_prefill(
                &gguf::Gguf::open(&path).unwrap(),
                &ws.info.model_sha256,
                Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL)),
                Config {
                    pack_threads: 2,
                    weights: WFmt::W8,
                    ..Default::default()
                },
                pool.cpus(),
            );
            TEST_DENSE_Q6K_MOE.with(|c| c.set(None));
            TEST_W8A8_CFG.with(|c| c.set(None));
            res.unwrap();
            eng
        };

        let cpu = Engine::new(plan, ws, ecfg.clone()).unwrap();
        let cpu_tok1 = cpu.prefill(&pool, &toks_a, 256).unwrap();
        let cpu_tok2 = cpu.prefill(&pool, &toks_b, 256).unwrap();

        let pool1 = sched::Pool::new(&[0], std::time::Duration::from_micros(50)).unwrap();
        let single_100 = make_eng(false);
        let mut s_hid1 = Vec::new();
        let s_tok1 = single_100
            .prefill_ext(&pool1, &toks_a, 256, Some(&mut s_hid1))
            .unwrap();
        let s_tok2 = single_100.prefill(&pool1, &toks_b, 256).unwrap();

        let dual_non_vk = make_eng(true);
        let mut d_hid1 = Vec::new();
        let d_tok1 = dual_non_vk
            .prefill_ext(&pool, &toks_a, 256, Some(&mut d_hid1))
            .unwrap();
        let d_tok2 = dual_non_vk.prefill(&pool, &toks_b, 256).unwrap();

        let dual_vk = make_eng(true);
        let _vk_guard = dual_vk.test_force_vk_dual();
        let mut vk_hid1 = Vec::new();
        let vk_tok1 = dual_vk
            .prefill_ext(&pool, &toks_a, 256, Some(&mut vk_hid1))
            .unwrap();
        let vk_tok2 = dual_vk.prefill(&pool, &toks_b, 256).unwrap();
        drop(_vk_guard);

        assert_eq!(vk_tok1, d_tok1, "Nanbeige vk_dual reorder tok1 mismatch");
        assert_eq!(vk_tok2, d_tok2, "Nanbeige vk_dual reorder tok2 mismatch");
        assert_eq!(vk_tok1, s_tok1, "Nanbeige vk_dual vs single tok1 mismatch");
        assert_eq!(vk_tok1, cpu_tok1, "Nanbeige vk_dual vs CPU tok1 mismatch");
        assert_eq!(vk_tok2, s_tok2, "Nanbeige vk_dual vs single tok2 mismatch");
        assert_eq!(vk_tok2, cpu_tok2, "Nanbeige vk_dual vs CPU tok2 mismatch");
        assert_eq!(
            vk_hid1, d_hid1,
            "Nanbeige vk_dual reordered hidden must be bit-identical to non-vk DualPipe"
        );
        assert_eq!(
            dual_vk.logits(),
            dual_non_vk.logits(),
            "Nanbeige vk_dual reordered logits must be bit-identical to non-vk DualPipe"
        );
        let cos_vs_single = {
            let (a, b) = (dual_vk.logits(), single_100.logits());
            let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
            let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum::<f64>().sqrt();
            dot / (na * nb)
        };
        assert!(
            cos_vs_single >= 0.999999,
            "Nanbeige vk_dual vs 100%-HMX single cos {cos_vs_single:.7} < 0.999999"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn moe_wave24_allow_split_ab_and_minicpm5_vk_dual_reorder_parity() {
        use crate::engine::{Engine, EngineConfig};
        use crate::testkit::mini_minicpm5_mixed_model;
        use crate::weights::{Backing, LoadOptions, Verify};

        // 1. Verify `plan_moe_waves`:
        //    - `dual_overlap = true` sets `args_b = None` on ALL waves (including Wave 0).
        //    - `dual_overlap = false` splits Wave 0 (`args_b.is_some()` when `n_entries >= 10`)
        //      and keeps `args_b = None` on Waves `1..`.
        //    - `max_waves = 24` eliminates Q6_K-down 16-wave truncation (7 cold experts/wave).
        let (k, ff) = (2560usize, 1024usize);
        let exp_w_bytes = 2 * oxn::moe_matrix_bytes(oxn::MOE_KIND_Q4K_8X8, ff as u32, k as u32)
            + oxn::moe_matrix_bytes(oxn::MOE_KIND_Q6K_8X8, k as u32, ff as u32);
        let meta = MoeLayerMeta {
            ycol: false,
            gate_kind: oxn::MOE_KIND_Q4K_8X8,
            down_kind: oxn::MOE_KIND_Q6K_8X8,
            exp_w_bytes,
            shexp_in_slot0: false,
        };
        let make_half = |idx: usize| MoeStagingView {
            x_slot: 1,
            x_base: idx * (16 << 20),
            x_len: 16 << 20,
            x_ptr: std::ptr::null_mut(),
            y_slot: 2,
            y_base: idx * (16 << 20),
            y_len: 16 << 20,
            y_ptr: std::ptr::null_mut(),
            w_slot: 3,
            w_base: idx * (36 << 20),
            w_len: 36 << 20, // 7 cold Q6_K-down experts (~5.1 MiB each) per half-bank!
            w_ptr: std::ptr::null_mut(),
            d_slot: 4,
            d_base: idx * 8192,
            d_len: 32 << 10,
            d_ptr: std::ptr::null_mut(),
        };
        let banks = [make_half(0), make_half(1)];
        let active_ex: Vec<(u32, u32)> = (0..160u32).map(|e| (32, e)).collect();

        // DualPipe with 10 vs 24 waves (all cold -> 7 experts/wave; 92% of 160 rounds up to 148 experts):
        let plan10 = plan_moe_waves(
            1152, k, ff, &active_ex, meta, &banks, None, true, 8, 2048, true, 10,
        )
        .expect("10-wave plan");
        let plan24 = plan_moe_waves(
            1152, k, ff, &active_ex, meta, &banks, None, true, 8, 2048, true, 24,
        )
        .expect("24-wave plan");
        assert!(
            plan24.waves.len() > 10 && plan24.waves.len() <= 24,
            "24-wave scheduler must exceed 10 waves on 160 cold Q6_K-down experts (got {})",
            plan24.waves.len()
        );
        let n_routed_10: usize = plan10.waves.iter().map(|w| w.routed_experts.len()).sum();
        let n_routed_24: usize = plan24.waves.iter().map(|w| w.routed_experts.len()).sum();
        assert!(
            n_routed_24 > n_routed_10 + 20,
            "24-wave routed experts ({n_routed_24}) must beat 10-wave ({n_routed_10}) by >20"
        );
        // Every wave in `dual_overlap = true` MUST have `args_b.is_none()`!
        for (wi, w) in plan24.waves.iter().enumerate() {
            assert!(
                w.args_b.is_none(),
                "dual_overlap wave {wi} must NOT split into 2 RPCs (args_b must be None)"
            );
        }

        // Single-batch (`dual_overlap = false`) with >= 10 entries in Wave 0 (large w_len):
        let big_bank = MoeStagingView {
            w_len: 128 << 20,
            ..make_half(0)
        };
        let single_plan = plan_moe_waves(
            512,
            k,
            ff,
            &active_ex,
            meta,
            &[big_bank, make_half(1)],
            None,
            true,
            8,
            2048,
            false,
            24,
        )
        .expect("single-batch plan");
        assert!(
            single_plan.waves[0].entries.len() >= 10 && single_plan.waves[0].args_b.is_some(),
            "single-batch Wave 0 with >=10 entries should keep Batch A/B split"
        );
        for (wi, w) in single_plan.waves.iter().enumerate().skip(1) {
            assert!(
                w.args_b.is_none(),
                "single-batch Wave {wi} (w > 0) must NOT split into 2 RPCs"
            );
        }

        // 2. End-to-end MiniCPM5 (`Ffn::Moe`) `pf_layer_dual` `uB-Attn || uA-FFN` reorder +
        //    interleaved CPU cold experts parity test!
        let dir = std::env::temp_dir().join(format!(
            "oxe-minicpm5-vk-dual-reorder-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("minicpm5_vk_dual.gguf");
        mini_minicpm5_mixed_model(&path);

        let opt = LoadOptions {
            backing: Backing::Anon,
            verify: Verify::None,
            threads: 2,
            cache_dir: None,
            progress: false,
            thp_collapse: false,
            mlock: false,
            sha_from_env: false,
            fault_in: None,
            ..LoadOptions::default()
        };
        let loaded = crate::load::open(&path, 2, 1024, &opt).unwrap();
        let (plan, ws) = (&loaded.plan, &loaded.ws);
        let pool = sched::Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let ecfg = EngineConfig {
            n_ctx: 1024,
            logits: true,
            trace: false,
            profile: false,
        };
        let toks: Vec<u32> = (0..512).map(|i| ((i * 23 + 7) % 64) as u32).collect();

        let cpu = Engine::new(plan, ws, ecfg.clone()).unwrap();
        let cpu_tok = cpu.prefill(&pool, &toks, 512).unwrap();
        let cpu_logits = cpu.logits().to_vec();

        let make_moe_eng = |dual: bool| -> Engine<'_> {
            let mut eng = Engine::new(plan, ws, ecfg.clone()).unwrap();
            eng.set_dual_microbatch(Some(dual));
            let be: Box<dyn oxn::Backend> = Box::new(oxn::emu::Emu::with_moe_caps(
                8 << 20,
                1,
                oxn::MOE_CAP_FFN | oxn::MOE_CAP_PER_EXPERT_WSLOT | oxn::MOE_CAP_Q6K_8X8,
            ));
            eng.enable_npu_prefill(
                &gguf::Gguf::open(&path).unwrap(),
                &ws.info.model_sha256,
                be,
                Config {
                    pack_threads: 2,
                    ..Default::default()
                },
                pool.cpus(),
            )
            .unwrap();
            eng
        };

        let single_npu = make_moe_eng(false);
        let single_tok = single_npu.prefill(&pool, &toks, 512).unwrap();

        let dual_non_vk = make_moe_eng(true);
        let mut d_hid = Vec::new();
        let d_tok = dual_non_vk
            .prefill_ext(&pool, &toks, 512, Some(&mut d_hid))
            .unwrap();

        let dual_vk = make_moe_eng(true);
        let _vk_guard = dual_vk.test_force_vk_dual();
        let mut vk_hid = Vec::new();
        let vk_tok = dual_vk
            .prefill_ext(&pool, &toks, 512, Some(&mut vk_hid))
            .unwrap();
        drop(_vk_guard);

        let st_vk = dual_vk.npu_prefill_stats().unwrap();
        assert!(st_vk.first_error.is_none(), "{:?}", st_vk.first_error);
        assert!(st_vk.moe_calls >= 4, "expected HMX MoE calls >= 4");
        assert_eq!(vk_tok, d_tok, "MiniCPM5 vk_dual reorder tok mismatch");
        assert_eq!(
            vk_tok, single_tok,
            "MiniCPM5 vk_dual vs single NPU tok mismatch"
        );
        assert_eq!(vk_tok, cpu_tok, "MiniCPM5 vk_dual vs CPU tok mismatch");
        assert_eq!(
            vk_hid, d_hid,
            "MiniCPM5 vk_dual reordered hidden must be bit-identical to non-vk DualPipe"
        );
        assert_eq!(
            dual_vk.logits(),
            dual_non_vk.logits(),
            "MiniCPM5 vk_dual reordered logits must be bit-identical to non-vk DualPipe"
        );
        let cos_cpu = {
            let (a, b) = (dual_vk.logits(), &cpu_logits[..]);
            let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
            let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum::<f64>().sqrt();
            dot / (na * nb)
        };
        assert!(
            cos_cpu > 0.997,
            "MiniCPM5 vk_dual vs CPU cosine {cos_cpu:.6} <= 0.997"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[expect(clippy::needless_range_loop)]
    fn lever_c_per_request_npu_verify_toggle_and_strict_cpu_parity() {
        use crate::desc::ModelDesc;
        use crate::engine::{Engine, EngineConfig, EngineOptions};
        use crate::testkit::GgufWriter;
        use crate::weights::{Backing, LoadOptions, Verify};
        use gguf::GgmlType;

        let dir = std::env::temp_dir().join(format!("oxe-v0510-lever-c-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("nanbeige_lever_c.gguf");

        let mut w = GgufWriter {
            kv: vec![],
            n_kv: 0,
            tensors: vec![],
        };
        let a = "nanbeige";
        let (vocab, e, nh, nkvh, hd, ff, n_blocks) =
            (64u64, 256u64, 12u64, 2u64, 128u64, 768u64, 2u64);
        let (aw, kvw) = (nh * hd, nkvh * hd);
        w.str("general.architecture", a);
        w.u32("general.alignment", 32);
        for (k, v) in [
            ("block_count", n_blocks as u32),
            ("num_loops", 2),
            ("skip_loop_final_norm", 0),
            ("embedding_length", e as u32),
            ("feed_forward_length", ff as u32),
            ("attention.head_count", nh as u32),
            ("attention.head_count_kv", nkvh as u32),
            ("attention.key_length", hd as u32),
            ("attention.value_length", hd as u32),
            ("rope.dimension_count", hd as u32),
            ("context_length", 512),
            ("vocab_size", vocab as u32),
        ] {
            w.u32(&format!("{a}.{k}"), v);
        }
        w.f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-5);
        w.f32(&format!("{a}.rope.freq_base"), 120_000_000.0);
        w.tensor("token_embd.weight", &[e, vocab], GgmlType::Q8_0, 401);
        w.tensor("output_norm.weight", &[e], GgmlType::F32, 402);
        w.tensor("output.weight", &[e, vocab], GgmlType::Q6_K, 403);
        for il in 0..n_blocks {
            let p = |s: &str| format!("blk.{il}.{s}");
            let s = 1100 * (il + 1);
            w.tensor(&p("attn_norm.weight"), &[e], GgmlType::F32, s);
            w.tensor(&p("attn_q.weight"), &[e, aw], GgmlType::Q6_K, s + 1);
            w.tensor(&p("attn_k.weight"), &[e, kvw], GgmlType::Q6_K, s + 2);
            w.tensor(&p("attn_v.weight"), &[e, kvw], GgmlType::Q6_K, s + 3);
            w.tensor(&p("attn_output.weight"), &[aw, e], GgmlType::Q6_K, s + 4);
            w.tensor(&p("ffn_norm.weight"), &[e], GgmlType::F32, s + 5);
            w.tensor(&p("ffn_gate.weight"), &[e, ff], GgmlType::Q6_K, s + 6);
            w.tensor(&p("ffn_up.weight"), &[e, ff], GgmlType::Q6_K, s + 7);
            let dn_ty = if il == 0 {
                GgmlType::Q6_K
            } else {
                GgmlType::Q8_0
            };
            w.tensor(&p("ffn_down.weight"), &[ff, e], dn_ty, s + 8);
        }
        let small_d = [0x18u8, 0x10];
        for (_, _, ty, data) in &mut w.tensors {
            if *ty == GgmlType::Q6_K {
                for blk in data.chunks_mut(210) {
                    blk[208..210].copy_from_slice(&small_d);
                }
            }
        }
        w.write(&path);

        let g = gguf::Gguf::open(&path).unwrap();
        let desc = ModelDesc::from_header(&g.header).unwrap();
        let plan = Plan::build(&g.header, &desc, 2, 512).unwrap();
        let opt = LoadOptions {
            backing: Backing::Anon,
            verify: Verify::None,
            threads: 2,
            cache_dir: None,
            progress: false,
            thp_collapse: false,
            mlock: false,
            sha_from_env: false,
            fault_in: None,
            ..LoadOptions::default()
        };
        let ws = WeightStore::load(gguf::Gguf::open(&path).unwrap(), &plan, &opt).unwrap();
        let pool = sched::Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let ecfg = EngineConfig {
            n_ctx: 512,
            logits: true,
            trace: false,
            profile: false,
        };
        let eopt = EngineOptions {
            verify_lanes: 12,
            ..EngineOptions::default()
        };
        let cos_sim = |a: &[f32], b: &[f32]| -> f64 {
            let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
            let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            dot / (na * nb)
        };

        let cpu = Engine::with_options(&plan, &ws, ecfg.clone(), eopt).unwrap();
        let mut npu = Engine::with_batch_rows(&plan, &ws, ecfg, eopt, 2, 64).unwrap();
        let be: Box<dyn oxn::Backend> =
            Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL));
        // NOTE: `dense_verify: false` (strict default)!
        npu.enable_npu_prefill(
            &g,
            &ws.info.model_sha256,
            be,
            Config {
                pack_threads: 2,
                weights: WFmt::W8,
                dense_verify: false,
                ..Default::default()
            },
            pool.cpus(),
        )
        .unwrap();

        // Seed identical CPU KV prefix (using CPU steps so both engines start bit-identical!)
        let prefix: Vec<u32> = (0..12).map(|i| ((i * 7 + 3) % 64) as u32).collect();
        for &tok in &prefix {
            cpu.step(&pool, tok);
            npu.step(&pool, tok);
        }

        // 1. Strict default (`npu_verify_req == false`): T=8 verify MUST stay 100% CPU bit-exact!
        let chain_toks = [5u32, 11, 17, 23, 29, 31, 37, 41];
        let cpu_s = cpu.verify(&pool, &chain_toks);
        let npu_s = npu.verify(&pool, &chain_toks);
        assert_eq!(
            npu.npu_prefill_stats().unwrap().verify_calls,
            0,
            "strict default must NOT invoke HMX verify"
        );
        for ln in 0..chain_toks.len() {
            assert_eq!(npu_s[ln], cpu_s[ln]);
            assert_eq!(
                npu.logits_lane(ln)
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                cpu.logits_lane(ln)
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                "strict verify must be bit-identical to CPU ln={ln}"
            );
        }

        // 2. Toggle fast mode ON (`relax_delta = 0.20, npu_verify = true`):
        //    T=8 verify lazily allocates `verify_scratch`, runs on emulated HMX, AND captures
        //    Lever A `cand_logit` inside `head_npu_verify`!
        npu.set_fast_config(0.20, 0.0, 0, true);
        let npu_fast = npu.verify(&pool, &chain_toks);
        let st_fast = npu.npu_prefill_stats().unwrap();
        assert!(st_fast.first_error.is_none(), "{:?}", st_fast.first_error);
        assert!(
            st_fast.verify_calls >= 12,
            "per-request npu_verify=true must dispatch to HMX (>=12 calls), got {}",
            st_fast.verify_calls
        );
        for ln in 0..chain_toks.len() {
            let cos = cos_sim(npu.logits_lane(ln), cpu.logits_lane(ln));
            assert!(cos > 0.995, "HMX verify cosine {cos:.6} too low at ln={ln}");
        }
        for child_ln in 1..chain_toks.len() {
            let expected = npu.logits_lane(child_ln - 1)[chain_toks[child_ln] as usize];
            assert_eq!(
                npu.cand_logit(child_ln).to_bits(),
                expected.to_bits(),
                "head_npu_verify must capture exact L1 cand_logit for child_ln={child_ln}"
            );
        }
        let _ = npu_fast;

        // 3. Toggle back to strict (`set_fast_config(0.0, 0.0, 0, false)`):
        //    MUST revert cleanly back to 100% bit-exact CPU with zero additional HMX verify calls!
        let calls_before_revert = npu.npu_prefill_stats().unwrap().verify_calls;
        npu.set_fast_config(0.0, 0.0, 0, false);
        let npu_rev = npu.verify(&pool, &chain_toks);
        assert_eq!(
            npu.npu_prefill_stats().unwrap().verify_calls,
            calls_before_revert,
            "reverted strict verify must not invoke HMX"
        );
        for ln in 0..chain_toks.len() {
            assert_eq!(npu_rev[ln], cpu_s[ln]);
            assert_eq!(
                npu.logits_lane(ln)
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                cpu.logits_lane(ln)
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                "reverted strict verify must be 100% bit-identical to CPU ln={ln}"
            );
        }

        // Packed HMX must honor strict mode, the full-tile threshold and
        // independent KV arenas even for rows above the tree-mask width.
        npu.batch_npu = true;
        let mut slots: Vec<_> = (0..8).map(|_| npu.alloc_slot_kv().unwrap()).collect();
        let mut seqs: Vec<_> = slots
            .iter_mut()
            .map(|s| crate::engine::MultiSlotSeq {
                slot: Some(s),
                tokens: &chain_toks,
            })
            .collect();
        let strict = npu.verify_multi_slot(&pool, &mut seqs);
        assert_eq!(
            npu.npu_prefill_stats().unwrap().verify_calls,
            calls_before_revert
        );
        npu.set_fast_config(0.2, 0., 0, true);
        npu.verify_multi_slot(&pool, &mut seqs[..3]);
        assert_eq!(
            npu.npu_prefill_stats().unwrap().verify_calls,
            calls_before_revert
        );
        npu.verify_multi_slot(&pool, &mut seqs);
        let calls = npu.npu_prefill_stats().unwrap().verify_calls;
        assert!(calls > calls_before_revert);
        for i in 8..64 {
            assert_eq!(npu.logits_lane(i), npu.logits_lane(i % 8));
        }
        npu.set_fast_config(0., 0., 0, false);
        let reverted = npu.verify_multi_slot(&pool, &mut seqs);
        assert_eq!(npu.npu_prefill_stats().unwrap().verify_calls, calls);
        assert_eq!(strict.argmax, reverted.argmax);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn w9_1_default_hmx_and_layer_window_single_copy_reuse() {
        // Real MiniCPM5-15B-A2.5B geometry (K=2048, FF=512, Q4_K gate/up + Q6_K down, 160 experts)
        // verifying Wave 9 (W9-1):
        //  1. Native HMX defaults to 92% of routed pairs.
        //  2. `LayerWindowCache` copies cold experts ONCE in `uA` (`window_stage_list`), then
        //     `uB` hits 100% of `uA`'s experts ZERO-COPY (`window_hits`), while collapsing wave
        //     count from ~20+ waves down to <=6 waves!
        let k = 2048usize;
        let ff = 512usize;
        let exp_w_bytes = 2 * oxn::moe_matrix_bytes(oxn::MOE_KIND_Q4K_8X8, ff as u32, k as u32)
            + oxn::moe_matrix_bytes(oxn::MOE_KIND_Q6K_8X8, k as u32, ff as u32);
        let slot_bytes = exp_w_bytes.div_ceil(4096) * 4096;
        let meta = MoeLayerMeta {
            ycol: false,
            gate_kind: oxn::MOE_KIND_Q4K_8X8,
            down_kind: oxn::MOE_KIND_Q6K_8X8,
            exp_w_bytes,
            shexp_in_slot0: false,
        };
        let make_half = |base: usize| MoeStagingView {
            x_slot: 1,
            x_base: base,
            x_len: 8 << 20, // 64 tiles at K = 2048
            x_ptr: std::ptr::null_mut(),
            w_slot: 2,
            w_base: base,
            w_len: 16 << 20, // 7 cold experts if uncached
            w_ptr: std::ptr::null_mut(),
            y_slot: 3,
            y_base: base,
            y_len: 8 << 20,
            y_ptr: std::ptr::null_mut(),
            d_slot: 4,
            d_base: base,
            d_len: 32 << 10,
            d_ptr: std::ptr::null_mut(),
        };
        let banks = [make_half(0), make_half(8 << 20)];

        // uA touches experts 0..150 (>=4 pairs) + experts 150..155 (2 pairs -> CPU tail)
        let mut active_a: Vec<(u32, u32)> = (0..150u32)
            .map(|e| (32 - (e / 8), e))
            .chain((150..155u32).map(|e| (2, e)))
            .collect();
        active_a.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));

        // uB touches experts 0..150 (overlap with uA!) + experts 155..160 (5 brand-new cold experts)
        let mut active_b: Vec<(u32, u32)> = (0..150u32)
            .map(|e| (28 - (e / 10), e))
            .chain((155..160u32).map(|e| (12, e)))
            .collect();
        active_b.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));

        let slots: Vec<(u32, u32, *mut u8)> = (0..160usize)
            .map(|s| (10u32, (s * slot_bytes) as u32, std::ptr::null_mut()))
            .collect();
        let mut win_cache =
            LayerWindowCache::new(vec![LayerWindowBank::new(slots, slot_bytes, 160)]);
        assert_eq!(win_cache.num_banks(), 1);
        assert_eq!(win_cache.slots_per_bank(), 160);
        let wb = win_cache.bank_for_layer(3);
        assert_eq!(wb.slot_bytes(), slot_bytes);
        wb.prepare_layer(3);

        TEST_NPU_MOE_PCT.with(|c| c.set(Some(None)));
        let plan_a = plan_moe_waves_with_window(
            512,
            k,
            ff,
            &active_a,
            meta,
            &banks,
            None,
            Some(wb),
            true,
            None,
            8,
            1024,
            true,
            24,
        )
        .expect("uA plan");
        let a_routed: usize = plan_a.waves.iter().map(|w| w.routed_experts.len()).sum();
        let a_win_staged: usize = plan_a.waves.iter().map(|w| w.window_stage_list.len()).sum();
        let a_transient: usize = plan_a.waves.iter().map(|w| w.stage_list.len()).sum();
        let pairs = |ex: &[(u32, u32)]| ex.iter().map(|p| p.0).sum::<u32>();
        let target = pairs(&active_a) * 92 / 100;
        assert!(pairs(&active_a[..a_routed]) >= target);
        assert!(pairs(&active_a[..a_routed - 1]) < target);
        assert_eq!(plan_a.cpu_experts, active_a[a_routed..]);
        assert_eq!(
            a_win_staged, a_routed,
            "uA stages all HMX cold experts once into layer window"
        );
        assert_eq!(
            a_transient, 0,
            "zero transient w_ptr staging needed when window fits"
        );
        assert!(
            plan_a.waves.len() <= 6,
            "layer window eliminates 7-expert half-bank wave cap (got {} waves)",
            plan_a.waves.len()
        );
        assert_eq!(wb.staged_count(), a_routed);

        // 2. uB plan on SAME layer 3: every overlapping expert HITS zero-copy in layer window!
        wb.prepare_layer(3);
        let plan_b = plan_moe_waves_with_window(
            512,
            k,
            ff,
            &active_b,
            meta,
            &banks,
            None,
            Some(wb),
            true,
            None,
            8,
            1024,
            true,
            24,
        )
        .expect("uB plan");
        TEST_NPU_MOE_PCT.with(|c| c.set(None));
        let b_routed: usize = plan_b.waves.iter().map(|w| w.routed_experts.len()).sum();
        let b_win_hits: u64 = plan_b.waves.iter().map(|w| w.window_hits).sum();
        let b_win_staged: usize = plan_b.waves.iter().map(|w| w.window_stage_list.len()).sum();
        let b_transient: usize = plan_b.waves.iter().map(|w| w.stage_list.len()).sum();
        assert!(
            b_win_hits >= (a_routed as u64).min(b_routed as u64) - 5,
            "uB must reuse uA's window-staged experts ZERO-COPY (hits={b_win_hits}, a_routed={a_routed}, b_routed={b_routed})"
        );
        assert_eq!(
            b_win_hits as usize + b_win_staged,
            b_routed,
            "every uB HMX expert is either a zero-copy hit or newly staged into the window"
        );
        assert_eq!(b_transient, 0);
        assert_eq!(wb.staged_count(), a_routed + b_win_staged);

        // 3. Switching to layer 4 resets the bank cleanly, and invalidate() clears state.
        wb.prepare_layer(4);
        assert_eq!(wb.staged_count(), 0);
        assert!(wb.lookup(0).is_none());
        wb.invalidate();
        assert_eq!(wb.staged_count(), 0);
    }

    #[test]
    fn w9_2_minicpm5_n512_default_dualpipe_and_cross_layer_halfstep_parity() {
        use crate::engine::{Engine, EngineConfig, EngineOptions, KvType};
        use crate::testkit::mini_minicpm5_mixed_model;
        use crate::weights::{Backing, LoadOptions, Verify};

        let dir = std::env::temp_dir().join(format!("oxe-w9-2-cross-dual-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("minicpm5_w9_2.gguf");
        mini_minicpm5_mixed_model(&path);

        let g = gguf::Gguf::open(&path).unwrap();
        let desc = crate::desc::ModelDesc::from_header(&g.header).unwrap();
        let plan = Box::leak(Box::new(
            crate::plan::Plan::build(&g.header, &desc, 2, 1024).unwrap(),
        ));
        let ws = Box::leak(Box::new(
            crate::weights::WeightStore::load(
                g,
                plan,
                &LoadOptions {
                    backing: Backing::Anon,
                    verify: Verify::None,
                    threads: 2,
                    ..Default::default()
                },
            )
            .unwrap(),
        ));
        let g = gguf::Gguf::open(&path).unwrap();
        let pool = sched::Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let ecfg = EngineConfig {
            n_ctx: 1024,
            logits: true,
            trace: false,
            profile: false,
        };
        let eopt = EngineOptions {
            verify_lanes: 1,
            mtp: None,
            kv_type: Some(KvType::KV8),
        };
        // n = 512 exercises the lowered Wave 9 MiniCPM5 DualPipe gate (`n >= 512`) WITHOUT
        // forcing `dual_microbatch = Some(true)`!
        let toks: Vec<u32> = (0..512).map(|i| ((i * 37 + 13) % 64) as u32).collect();

        // Wave 9 0-ULP bit-identity compares CPU attention in DualPipe vs Cross-Layer DualPipe;
        // pin Wave 10 HMX attention off so both arms execute the same CPU attention path.
        let _attn_off = TestNpuAttnGuard::new(NpuAttnMode::Off, None, None);
        let mk_npu = |dual_override: Option<bool>| -> Engine<'_> {
            let mut eng = Engine::with_options(plan, ws, ecfg.clone(), eopt).unwrap();
            eng.set_dual_microbatch(dual_override);
            eng.enable_npu_prefill(
                &g,
                &ws.info.model_sha256,
                Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL)),
                Config {
                    pack_threads: 2,
                    weights: WFmt::W8,
                    ..Default::default()
                },
                pool.cpus(),
            )
            .unwrap();
            eng
        };

        let single = mk_npu(Some(false));
        let mut s_hid = Vec::new();
        let s_tok = single
            .prefill_ext(&pool, &toks, 512, Some(&mut s_hid))
            .unwrap();

        let dual_non_vk = mk_npu(Some(true));
        let mut ref_hid = Vec::new();
        let ref_tok = dual_non_vk
            .prefill_ext(&pool, &toks, 512, Some(&mut ref_hid))
            .unwrap();

        // Default (`None`) at n = 512 MUST activate DualPipe, and `test_force_vk_dual()`
        // exercises our Cross-Layer DualPipe Half-Step (`uB FFN(L) || uA Attn(L+1)`).
        let cross_dual = mk_npu(None);
        let _vk_guard = cross_dual.test_force_vk_dual();
        let mut d_hid = Vec::new();
        let d_tok = cross_dual
            .prefill_ext(&pool, &toks, 512, Some(&mut d_hid))
            .unwrap();
        drop(_vk_guard);

        let st_d = cross_dual.npu_prefill_stats().unwrap();
        assert!(st_d.first_error.is_none(), "{:?}", st_d.first_error);
        assert_eq!(
            d_tok, ref_tok,
            "MiniCPM5 n=512 cross-layer DualPipe argmax mismatch vs non-vk DualPipe"
        );
        assert_eq!(
            d_tok, s_tok,
            "MiniCPM5 n=512 cross-layer DualPipe argmax mismatch vs single-batch"
        );
        assert_eq!(
            cross_dual
                .logits()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            dual_non_vk
                .logits()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            "MiniCPM5 n=512 cross-layer DualPipe logits must be 0-ULP bit-identical to non-vk DualPipe"
        );
        assert_eq!(
            d_hid.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            ref_hid.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "MiniCPM5 n=512 cross-layer DualPipe hidden states must be 0-ULP bit-identical to non-vk DualPipe"
        );
        let cos_vs_single = {
            let (a, b) = (cross_dual.logits(), single.logits());
            let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
            let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            dot / (na * nb).max(1e-12)
        };
        assert!(
            cos_vs_single >= 0.999,
            "MiniCPM5 n=512 cross-layer DualPipe vs single-batch cos {cos_vs_single:.6} < 0.999"
        );

        // Also verify append chunk (`p0 = 512, n = 512`) stays 0-ULP bit-identical!
        let toks2: Vec<u32> = (0..512).map(|i| ((i * 53 + 7) % 64) as u32).collect();
        let ref_tok2 = dual_non_vk.prefill(&pool, &toks2, 512).unwrap();
        let _vk_guard2 = cross_dual.test_force_vk_dual();
        let d_tok2 = cross_dual.prefill(&pool, &toks2, 512).unwrap();
        drop(_vk_guard2);
        assert_eq!(
            d_tok2, ref_tok2,
            "MiniCPM5 p0=512 cross-layer DualPipe argmax mismatch"
        );
        assert_eq!(
            cross_dual
                .logits()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            dual_non_vk
                .logits()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            "MiniCPM5 p0=512 cross-layer DualPipe logits must be 0-ULP bit-identical to non-vk DualPipe"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn w9_3_chained_dense_swiglu_vs_unfused_parity_dualpipe_and_verify() {
        use crate::engine::{Engine, EngineConfig, EngineOptions};
        use crate::testkit::GgufWriter;
        use crate::weights::{Backing, LoadOptions, Verify};
        use gguf::GgmlType;

        // 2-block 2-loop Nanbeige Q6_K model with real K-chunked `FF = 10752` (`3 * 3584`)
        // so `OXN_GF_SWIGLU` -> K-chunked `down` runs in a single `OXN_OP_BATCH` ioctl!
        let dir = std::env::temp_dir().join(format!("oxe-w9-3-swiglu-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("nanbeige_w9_3.gguf");

        let mut w = GgufWriter {
            kv: vec![],
            n_kv: 0,
            tensors: vec![],
        };
        let a = "nanbeige";
        let (vocab, e, nh, nkvh, hd, ff, n_blocks) =
            (64u64, 256u64, 4u64, 2u64, 64u64, 10752u64, 2u64);
        let (aw, kvw) = (nh * hd, nkvh * hd);
        w.str("general.architecture", a);
        w.u32("general.alignment", 32);
        for (k, v) in [
            ("block_count", n_blocks as u32),
            ("num_loops", 2),
            ("skip_loop_final_norm", 0),
            ("embedding_length", e as u32),
            ("feed_forward_length", ff as u32),
            ("attention.head_count", nh as u32),
            ("attention.head_count_kv", nkvh as u32),
            ("attention.key_length", hd as u32),
            ("attention.value_length", hd as u32),
            ("rope.dimension_count", hd as u32),
            ("context_length", 256),
            ("vocab_size", vocab as u32),
        ] {
            w.u32(&format!("{a}.{k}"), v);
        }
        w.f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-5);
        w.f32(&format!("{a}.rope.freq_base"), 10000.0);
        w.tensor("token_embd.weight", &[e, vocab], GgmlType::Q8_0, 801);
        w.tensor("output_norm.weight", &[e], GgmlType::F32, 802);
        w.tensor("output.weight", &[e, vocab], GgmlType::Q6_K, 803);
        for blk in 0..n_blocks {
            let p = |s: &str| format!("blk.{blk}.{s}");
            let s = 2300 * (blk + 1);
            w.tensor(&p("attn_norm.weight"), &[e], GgmlType::F32, s);
            w.tensor(&p("ffn_norm.weight"), &[e], GgmlType::F32, s + 5);
            w.tensor(&p("attn_q.weight"), &[e, aw], GgmlType::Q6_K, s + 1);
            w.tensor(&p("attn_k.weight"), &[e, kvw], GgmlType::Q6_K, s + 2);
            w.tensor(&p("attn_v.weight"), &[e, kvw], GgmlType::Q6_K, s + 3);
            w.tensor(&p("attn_output.weight"), &[aw, e], GgmlType::Q6_K, s + 4);
            w.tensor(&p("ffn_gate.weight"), &[e, ff], GgmlType::Q6_K, s + 6);
            w.tensor(&p("ffn_up.weight"), &[e, ff], GgmlType::Q6_K, s + 7);
            w.tensor(&p("ffn_down.weight"), &[ff, e], GgmlType::Q6_K, s + 8);
        }
        let small_d_q6 = [0x18u8, 0x10];
        for (name, _, ty, data) in &mut w.tensors {
            if name == "token_embd.weight" {
                continue;
            }
            if *ty == GgmlType::Q6_K {
                for blk in data.chunks_mut(210) {
                    blk[208..210].copy_from_slice(&small_d_q6);
                }
            }
        }
        w.write(&path);

        let g = gguf::Gguf::open(&path).unwrap();
        let desc = crate::desc::ModelDesc::from_header(&g.header).unwrap();
        let plan = Box::leak(Box::new(
            crate::plan::Plan::build(&g.header, &desc, 2, 256).unwrap(),
        ));
        let ws = Box::leak(Box::new(
            crate::weights::WeightStore::load(
                g,
                plan,
                &LoadOptions {
                    backing: Backing::Anon,
                    verify: Verify::None,
                    threads: 2,
                    ..Default::default()
                },
            )
            .unwrap(),
        ));
        let g = gguf::Gguf::open(&path).unwrap();
        let pool = sched::Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let ecfg = EngineConfig {
            n_ctx: 256,
            logits: true,
            trace: false,
            profile: false,
        };
        let eopt = EngineOptions {
            verify_lanes: 8,
            mtp: None,
            kv_type: None,
        };

        let mk_eng = |caps: u32, dual: Option<bool>| -> Engine<'_> {
            let mut eng = Engine::with_options(plan, ws, ecfg.clone(), eopt).unwrap();
            eng.set_dual_microbatch(dual);
            eng.enable_npu_prefill(
                &g,
                &ws.info.model_sha256,
                Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, caps)),
                Config {
                    pack_threads: 2,
                    weights: WFmt::W8,
                    dense_verify: true,
                    ..Default::default()
                },
                pool.cpus(),
            )
            .unwrap();
            eng
        };

        let caps_unfused = oxn::CAPS_ALL & !oxn::CAP_GEMM_SWIGLU;

        // 1. Single-batch with non-multiple-of-32 token count (n = 45):
        //    verifies zero duplicate weight memory AND exact parity + call reduction!
        let toks45: Vec<u32> = (0..45).map(|i| ((i * 29 + 7) % 64) as u32).collect();
        let eng_fused_s = mk_eng(oxn::CAPS_ALL, Some(false));
        let eng_unfused_s = mk_eng(caps_unfused, Some(false));
        let mut hid_fused_s = Vec::new();
        let mut hid_unfused_s = Vec::new();
        let tok_fused_s = eng_fused_s
            .prefill_ext(&pool, &toks45, 45, Some(&mut hid_fused_s))
            .unwrap();
        let tok_unfused_s = eng_unfused_s
            .prefill_ext(&pool, &toks45, 45, Some(&mut hid_unfused_s))
            .unwrap();
        let st_fs = eng_fused_s.npu_prefill_stats().unwrap();
        let st_us = eng_unfused_s.npu_prefill_stats().unwrap();
        assert!(st_fs.first_error.is_none(), "{:?}", st_fs.first_error);
        assert!(st_us.first_error.is_none(), "{:?}", st_us.first_error);
        assert_eq!(
            st_fs.occupied_weight_bytes, st_us.occupied_weight_bytes,
            "interleaved SwiGLU weights must have ZERO extra weight footprint"
        );
        assert!(
            st_fs.calls < st_us.calls,
            "fused run_swiglu_and_down must issue fewer calls ({}) than unfused ({})",
            st_fs.calls,
            st_us.calls
        );
        assert_eq!(tok_fused_s, tok_unfused_s);
        let cos_s = {
            let (a, b) = (eng_fused_s.logits(), eng_unfused_s.logits());
            let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
            let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            dot / (na * nb).max(1e-12)
        };
        assert!(
            cos_s >= 0.999999,
            "single-batch W9-3 SwiGLU vs unfused cosine {cos_s:.9} < 0.999999"
        );

        // 2. DualPipe (both non-vk DualPipe and vk_dual Cross-Layer DualPipe) at n = 96:
        let toks96: Vec<u32> = (0..96).map(|i| ((i * 17 + 3) % 64) as u32).collect();
        let eng_fused_d = mk_eng(oxn::CAPS_ALL, Some(true));
        let eng_fused_vk = mk_eng(oxn::CAPS_ALL, Some(true));
        let eng_unfused_d = mk_eng(caps_unfused, Some(true));

        let tok_fd = eng_fused_d.prefill(&pool, &toks96, 96).unwrap();
        let _vk_g = eng_fused_vk.test_force_vk_dual();
        let tok_fvk = eng_fused_vk.prefill(&pool, &toks96, 96).unwrap();
        drop(_vk_g);
        let tok_ud = eng_unfused_d.prefill(&pool, &toks96, 96).unwrap();

        let st_fd = eng_fused_d.npu_prefill_stats().unwrap();
        let st_fvk = eng_fused_vk.npu_prefill_stats().unwrap();
        let st_ud = eng_unfused_d.npu_prefill_stats().unwrap();
        assert!(st_fd.first_error.is_none(), "{:?}", st_fd.first_error);
        assert!(st_fvk.first_error.is_none(), "{:?}", st_fvk.first_error);
        assert!(st_fd.calls < st_ud.calls && st_fvk.calls < st_ud.calls);
        assert_eq!(tok_fd, tok_ud);
        assert_eq!(tok_fvk, tok_ud);
        assert_eq!(
            eng_fused_d
                .logits()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            eng_fused_vk
                .logits()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            "vk_dual and non-vk DualPipe W9-3 SwiGLU logits must be 0-ULP bit-identical"
        );
        let cos_d = {
            let (a, b) = (eng_fused_d.logits(), eng_unfused_d.logits());
            let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
            let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            dot / (na * nb).max(1e-12)
        };
        assert!(
            cos_d >= 0.999999,
            "DualPipe W9-3 SwiGLU vs unfused cosine {cos_d:.9} < 0.999999"
        );

        // 3. Speculative verify (`T = 8`, unpacking interleaved `[g_j, u_j]` tiles transparently
        //    through exact CPU `f32::exp` SwiGLU so strict decode stays 100% bit-exact vs plain!):
        let draft: Vec<u32> = (0..8).map(|i| ((i * 11 + 5) % 64) as u32).collect();
        let vf = eng_fused_d.verify(&pool, &draft);
        let vu = eng_unfused_d.verify(&pool, &draft);
        assert_eq!(vf, vu, "W9-3 verify_dense_ffn argmax must match unfused");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn w9_1_moe_gather_rows_vs_host_gather_parity_and_sentinel_safety() {
        use crate::engine::{Engine, EngineConfig, EngineOptions, KvType};
        use crate::testkit::mini_minicpm5_mixed_model;
        use crate::weights::{Backing, LoadOptions, Verify};

        // 1. Unit-test `plan_moe_waves_with_window` with `gather_x = Some(...)` (both A/B split
        //    and unified waves): verify `MOE_F_GATHER_ROWS | MOE_F_PER_EXPERT_WSLOT`, 64B-aligned
        //    `tok_idx` offsets in `d_buf`, and 128B-aligned disjoint Batch B `d_off`.
        let k = 2048usize;
        let ff = 512usize;
        let exp_w_bytes = 2 * oxn::moe_matrix_bytes(oxn::MOE_KIND_Q4K_8X8, ff as u32, k as u32)
            + oxn::moe_matrix_bytes(oxn::MOE_KIND_Q6K_8X8, k as u32, ff as u32);
        let slot_bytes = exp_w_bytes.div_ceil(4096) * 4096;
        let meta = MoeLayerMeta {
            ycol: false,
            gate_kind: oxn::MOE_KIND_Q4K_8X8,
            down_kind: oxn::MOE_KIND_Q6K_8X8,
            exp_w_bytes,
            shexp_in_slot0: false,
        };
        let view = MoeStagingView {
            x_slot: 1,
            x_base: 0,
            x_len: 16 << 20,
            x_ptr: std::ptr::null_mut(),
            w_slot: 2,
            w_base: 0,
            w_len: 32 << 20,
            w_ptr: std::ptr::null_mut(),
            y_slot: 3,
            y_base: 0,
            y_len: 16 << 20,
            y_ptr: std::ptr::null_mut(),
            d_slot: 4,
            d_base: 0,
            d_len: 64 << 10,
            d_ptr: std::ptr::null_mut(),
        };
        let active: Vec<(u32, u32)> = (0..20u32).map(|e| (35 - e, e)).collect();
        let slots: Vec<(u32, u32, *mut u8)> = (0..20usize)
            .map(|s| (10u32, (s * slot_bytes) as u32, std::ptr::null_mut()))
            .collect();
        let mut wb = LayerWindowBank::new(slots, slot_bytes, 20);
        wb.prepare_layer(1);
        let plan_g = plan_moe_waves_with_window(
            77, // non-multiple of 32
            k,
            ff,
            &active,
            meta,
            &[view],
            None,
            Some(&mut wb),
            true,
            Some((view.x_slot, view.x_base)),
            8,
            128,
            false, // allow A/B split on Wave 0!
            1,
        )
        .expect("gather plan");
        let w0 = &plan_g.waves[0];
        assert!(w0.gather_rows);
        assert_ne!(w0.args_a.flags & oxn::MOE_F_GATHER_ROWS, 0);
        assert_ne!(
            w0.args_a.flags & oxn::MOE_F_PER_EXPERT_WSLOT,
            0,
            "MOE_F_PER_EXPERT_WSLOT must remain active alongside MOE_F_GATHER_ROWS"
        );
        let args_b = w0.args_b.expect("A/B split expected for 20 experts");
        assert_eq!(args_b.flags, w0.args_a.flags);
        assert_eq!(args_b.d_off & 127, 0, "Batch B d_off must be 128B aligned");
        let desc_bytes_a = w0.da * std::mem::size_of::<oxn::MoeDesc>();
        let mut max_end_a = desc_bytes_a;
        for d in &w0.descs[..w0.da] {
            assert_eq!(d.x_off & 63, 0, "tok_idx offset must be 64B aligned");
            assert!(d.x_off as usize >= desc_bytes_a);
            let r_c = d.r_tiles_val(w0.args_a.flags) as usize;
            max_end_a = max_end_a.max(d.x_off as usize + r_c * 64);
        }
        assert!(
            args_b.d_off as usize >= max_end_a,
            "Batch B d_off ({}) must not overlap Batch A tok_idx end ({})",
            args_b.d_off,
            max_end_a
        );
        let desc_bytes_b = (w0.descs.len() - w0.da) * std::mem::size_of::<oxn::MoeDesc>();
        for d in &w0.descs[w0.da..] {
            assert_eq!(d.x_off & 63, 0);
            assert!(d.x_off as usize >= desc_bytes_b);
            let r_c = d.r_tiles_val(args_b.flags) as usize;
            assert!(args_b.d_off as usize + d.x_off as usize + r_c * 64 <= view.d_len);
        }

        // 2. End-to-end Emu parity: MiniCPM5 mixed Q4K/Q6K comparing `MOE_CAP_GATHER_ROWS` ON vs OFF
        //    on non-multiple-of-32 single-batch (`n = 45`) AND DualPipe (`n = 512`), plus explicit
        //    `0xffffu16` (`MOE_GATHER_PAD`) sentinel bounds checks on `Prefill::moe_gather_x_for`.
        let dir = std::env::temp_dir().join(format!("oxe-w9-1-gather-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("minicpm5_w9_1.gguf");
        mini_minicpm5_mixed_model(&path);

        let g = gguf::Gguf::open(&path).unwrap();
        let desc = crate::desc::ModelDesc::from_header(&g.header).unwrap();
        let plan = Box::leak(Box::new(
            crate::plan::Plan::build(&g.header, &desc, 2, 1024).unwrap(),
        ));
        let ws = Box::leak(Box::new(
            crate::weights::WeightStore::load(
                g,
                plan,
                &LoadOptions {
                    backing: Backing::Anon,
                    verify: Verify::None,
                    threads: 2,
                    ..Default::default()
                },
            )
            .unwrap(),
        ));
        let g = gguf::Gguf::open(&path).unwrap();
        let pool = sched::Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let ecfg = EngineConfig {
            n_ctx: 1024,
            logits: true,
            trace: false,
            profile: false,
        };
        let eopt = EngineOptions {
            verify_lanes: 1,
            mtp: None,
            kv_type: Some(KvType::KV8),
        };

        // Direct sentinel & bounds checks on `Prefill::moe_gather_x_for`:
        let prep_check = Prefill::prepare(
            plan,
            ws,
            &g,
            &ws.info.model_sha256,
            Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL)),
            Config {
                pack_threads: 2,
                weights: WFmt::W8,
                ..Default::default()
            },
            pool.cpus(),
        )
        .unwrap();
        let m_meta = prep_check.moe_layer_meta(1).expect("MoE layer 1");
        let huge_x = 1usize << 30;
        assert!(prep_check
            .moe_gather_x_for(0, desc.n_embd, desc.ff_exp, m_meta, 1, 0, huge_x)
            .is_none());
        assert!(
            prep_check
                .moe_gather_x_for(
                    oxn::MOE_GATHER_PAD as usize,
                    desc.n_embd,
                    desc.ff_exp,
                    m_meta,
                    1,
                    0,
                    huge_x,
                )
                .is_none(),
            "T == 0xffff must be rejected so valid rows never collide with MOE_GATHER_PAD"
        );
        assert!(prep_check
            .moe_gather_x_for(
                oxn::MOE_GATHER_PAD as usize + 1,
                desc.n_embd,
                desc.ff_exp,
                m_meta,
                1,
                0,
                huge_x,
            )
            .is_none());
        assert!(
            prep_check
                .moe_gather_x_for(
                    oxn::MOE_GATHER_PAD as usize - 1,
                    desc.n_embd,
                    desc.ff_exp,
                    m_meta,
                    1,
                    0,
                    huge_x,
                )
                .is_some(),
            "T == 0xfffe must be accepted when shared X fits"
        );
        assert!(
            prep_check
                .moe_gather_x_for(
                    45,
                    desc.n_embd,
                    desc.ff_exp,
                    m_meta,
                    1,
                    0,
                    44 * desc.n_embd * 2
                )
                .is_none(),
            "must fall back when shared X buffer is smaller than T * K * 2"
        );
        drop(prep_check);

        let mk_eng = |caps: u32, dual: Option<bool>| -> Engine<'_> {
            let mut eng = Engine::with_options(plan, ws, ecfg.clone(), eopt).unwrap();
            eng.set_dual_microbatch(dual);
            eng.enable_npu_prefill(
                &g,
                &ws.info.model_sha256,
                Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, caps)),
                Config {
                    pack_threads: 2,
                    weights: WFmt::W8,
                    ..Default::default()
                },
                pool.cpus(),
            )
            .unwrap();
            eng
        };
        let caps_no_gather = oxn::CAPS_ALL & !oxn::MOE_CAP_GATHER_ROWS;

        // 2a. Non-multiple-of-32 single-batch (`n = 45`, testing padded rows + 0xffff sentinel!)
        let toks45: Vec<u32> = (0..45).map(|i| ((i * 31 + 11) % 64) as u32).collect();
        let eng_g_s = mk_eng(oxn::CAPS_ALL, Some(false));
        let eng_h_s = mk_eng(caps_no_gather, Some(false));
        let mut hid_g_s = Vec::new();
        let mut hid_h_s = Vec::new();
        let tok_g_s = eng_g_s
            .prefill_ext(&pool, &toks45, 45, Some(&mut hid_g_s))
            .unwrap();
        let tok_h_s = eng_h_s
            .prefill_ext(&pool, &toks45, 45, Some(&mut hid_h_s))
            .unwrap();
        assert!(eng_g_s.npu_prefill_stats().unwrap().first_error.is_none());
        assert!(eng_h_s.npu_prefill_stats().unwrap().first_error.is_none());
        assert_eq!(tok_g_s, tok_h_s);
        assert_eq!(
            eng_g_s
                .logits()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            eng_h_s
                .logits()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            "W9-1 gather-rows single-batch (n=45 padded) must be 0-ULP bit-identical to host-gather"
        );
        assert_eq!(
            hid_g_s.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            hid_h_s.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "W9-1 gather-rows hidden states (n=45) must be 0-ULP bit-identical to host-gather"
        );

        // 2b. Multi-wave DualPipe (`n = 512`, non-vk DualPipe + vk_dual Cross-Layer DualPipe + LayerWindowCache!)
        let _attn_off = TestNpuAttnGuard::new(NpuAttnMode::Off, None, None);
        let toks512: Vec<u32> = (0..512).map(|i| ((i * 41 + 9) % 64) as u32).collect();
        let eng_g_d = mk_eng(oxn::CAPS_ALL, Some(true));
        let eng_g_vk = mk_eng(oxn::CAPS_ALL, None);
        let eng_h_d = mk_eng(caps_no_gather, Some(true));
        let tok_g_d = eng_g_d.prefill(&pool, &toks512, 512).unwrap();
        let _vk_g = eng_g_vk.test_force_vk_dual();
        let tok_g_vk = eng_g_vk.prefill(&pool, &toks512, 512).unwrap();
        drop(_vk_g);
        let tok_h_d = eng_h_d.prefill(&pool, &toks512, 512).unwrap();
        assert!(eng_g_d.npu_prefill_stats().unwrap().first_error.is_none());
        assert!(eng_g_vk.npu_prefill_stats().unwrap().first_error.is_none());
        assert_eq!(tok_g_d, tok_h_d);
        assert_eq!(tok_g_vk, tok_h_d);
        assert_eq!(
            eng_g_d
                .logits()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            eng_h_d
                .logits()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            "W9-1 gather-rows DualPipe (n=512) must be 0-ULP bit-identical to host-gather"
        );
        assert_eq!(
            eng_g_vk
                .logits()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            eng_h_d
                .logits()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>(),
            "W9-1 gather-rows Cross-Layer DualPipe (n=512) must be 0-ULP bit-identical to host-gather"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[expect(clippy::chunks_exact_to_as_chunks, clippy::needless_range_loop)]
    fn v0513_t1c_nanbeige_atomic_block_placement_3sess_and_4sess_zero_swiglu_splits() {
        use crate::engine::{Engine, EngineConfig};
        use crate::testkit::GgufWriter;
        use crate::weights::{Backing, LoadOptions, Verify};
        use gguf::GgmlType;

        // 1. Verify initial CDSP session count heuristic (`oxe_engine.rs` multi-session probe):
        //    - Nanbeige4.3-3B Q6_K (~2,463.4 MiB > 1.9 GiB, pure-dense) -> starts at ns = 4.
        //    - Nanbeige4.3-3B W8 (~3,190.7 MiB > 1.9 GiB, pure-dense) -> starts at ns = 5.
        //    - Small dense model (~1,500 MiB <= 1.9 GiB) -> starts at ns = 1.
        //    - MoE model (~2,500 MiB, has_moe = true) -> starts at ns = 1.
        assert_eq!(initial_device_session_count(false, 2_583_060_480, 5), 4);
        assert_eq!(initial_device_session_count(false, 3_345_678_336, 5), 5);
        assert_eq!(initial_device_session_count(false, 1_500usize << 20, 5), 1);
        assert_eq!(initial_device_session_count(true, 2_583_060_480, 5), 1);

        // 2. Build a 10-block 2-loop Nanbeige Q6_K model (20 logical layers, exact FF = 10752 ->
        //    3 K-chunks of 3584, ~7.0 MiB/block).
        let dir = std::env::temp_dir().join(format!(
            "oxe-v0513-t1c-nanbeige-atomic-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("nanbeige_10blk_q6k.gguf");

        let mut w = GgufWriter {
            kv: vec![],
            n_kv: 0,
            tensors: vec![],
        };
        let a = "nanbeige";
        let (vocab, e, nh, nkvh, hd, ff, n_blocks) =
            (64u64, 256u64, 4u64, 2u64, 64u64, 10752u64, 10u64);
        let (aw, kvw) = (nh * hd, nkvh * hd);
        w.str("general.architecture", a);
        w.u32("general.alignment", 32);
        for (k, v) in [
            ("block_count", n_blocks as u32),
            ("num_loops", 2),
            ("skip_loop_final_norm", 0),
            ("embedding_length", e as u32),
            ("feed_forward_length", ff as u32),
            ("attention.head_count", nh as u32),
            ("attention.head_count_kv", nkvh as u32),
            ("attention.key_length", hd as u32),
            ("attention.value_length", hd as u32),
            ("rope.dimension_count", hd as u32),
            ("context_length", 256),
            ("vocab_size", vocab as u32),
        ] {
            w.u32(&format!("{a}.{k}"), v);
        }
        w.f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-5);
        w.f32(&format!("{a}.rope.freq_base"), 10000.0);
        w.tensor("token_embd.weight", &[e, vocab], GgmlType::Q8_0, 901);
        w.tensor("output_norm.weight", &[e], GgmlType::F32, 902);
        w.tensor("output.weight", &[e, vocab], GgmlType::Q6_K, 903);
        for blk in 0..n_blocks {
            let p = |s: &str| format!("blk.{blk}.{s}");
            let s = 2300 * (blk + 1);
            w.tensor(&p("attn_norm.weight"), &[e], GgmlType::F32, s);
            w.tensor(&p("ffn_norm.weight"), &[e], GgmlType::F32, s + 5);
            w.tensor(&p("attn_q.weight"), &[e, aw], GgmlType::Q6_K, s + 1);
            w.tensor(&p("attn_k.weight"), &[e, kvw], GgmlType::Q6_K, s + 2);
            w.tensor(&p("attn_v.weight"), &[e, kvw], GgmlType::Q6_K, s + 3);
            w.tensor(&p("attn_output.weight"), &[aw, e], GgmlType::Q6_K, s + 4);
            w.tensor(&p("ffn_gate.weight"), &[e, ff], GgmlType::Q6_K, s + 6);
            w.tensor(&p("ffn_up.weight"), &[e, ff], GgmlType::Q6_K, s + 7);
            w.tensor(&p("ffn_down.weight"), &[ff, e], GgmlType::Q6_K, s + 8);
        }
        let small_d_q6 = [0x18u8, 0x10];
        for (name, _, ty, data) in &mut w.tensors {
            if name == "token_embd.weight" {
                continue;
            }
            if *ty == GgmlType::Q6_K {
                for b in data.chunks_exact_mut(210) {
                    b[208..210].copy_from_slice(&small_d_q6);
                }
            }
        }
        w.write(&path);

        let opt = LoadOptions {
            cache_dir: Some(dir.clone()),
            backing: Backing::Anon,
            verify: Verify::None,
            threads: 2,
            ..Default::default()
        };
        let loaded = crate::load::open(&path, 2, 256, &opt).unwrap();
        let (plan, ws) = (&loaded.plan, &loaded.ws);
        let g = gguf::Gguf::open(&path).unwrap();

        // Deduplicated estimator must count 10 unique physical blocks (not 20 looped layers).
        let est_q6k = estimate_dense_weight_bytes(plan, &g, WFmt::W8);
        let blk_q6k = {
            let strip_e = oxn::wfmt::DenseWFmt::Q6K.strip_bytes(e as usize);
            let strip_ff = oxn::wfmt::DenseWFmt::Q6K.strip_bytes(ff as usize);
            ((aw + kvw + kvw + e + 2 * ff) as usize / 32) * strip_e + (e as usize / 32) * strip_ff
        };
        assert_eq!(est_q6k, (n_blocks as usize) * blk_q6k);

        // Per-session IOVA-capped emulator simulating Purwa's PD ceiling where Session 0 overflows
        // mid-range under `ns = 3` (only 16 MiB weight room on S0 -> fits 2 blocks, forces blk 2 & 3
        // to spill!), while S1 and S2 have 48 MiB weight room.
        struct PerSessCapBackend {
            emu: oxn::emu::Emu,
            caps: Vec<usize>,
            used: Vec<usize>,
        }
        impl Backend for PerSessCapBackend {
            fn name(&self) -> &'static str {
                "per-sess-cap-emu"
            }
            fn sessions(&self) -> usize {
                self.emu.sessions()
            }
            fn vtcm_bytes(&self) -> u32 {
                self.emu.vtcm_bytes()
            }
            fn alloc(&mut self, s: usize, n: usize) -> Result<oxn::Buf, String> {
                let iova = n.max(4096).next_power_of_two();
                if self.used[s].saturating_add(iova) > self.caps[s] {
                    return Err(format!(
                        "fastrpc_mmap session {s} cap exceeded ({} + {} > {})",
                        self.used[s], iova, self.caps[s]
                    ));
                }
                let buf = self.emu.alloc(s, n)?;
                self.used[s] += iova;
                Ok(buf)
            }
            fn free_last(&mut self, buf: oxn::Buf) -> Result<(), String> {
                let iova = buf.len.max(4096).next_power_of_two();
                self.emu.free_last(buf)?;
                self.used[buf.session as usize] =
                    self.used[buf.session as usize].saturating_sub(iova);
                Ok(())
            }
            fn gemm(&mut self, s: usize, a: &oxn::GemmArgs) -> Result<oxn::GemmStats, String> {
                self.emu.gemm(s, a)
            }
            fn supports_gemm_native_quant(&mut self) -> bool {
                self.emu.supports_gemm_native_quant()
            }
            fn batch(&mut self, s: usize, a: &oxn::BatchArgs) -> Result<oxn::GemmStats, String> {
                self.emu.batch(s, a)
            }
            fn supports_batch(&mut self) -> bool {
                self.emu.supports_batch()
            }
            fn supports_gemm_swiglu(&mut self) -> bool {
                self.emu.supports_gemm_swiglu()
            }
            fn set_resmode(&mut self, s: usize, hold: bool) -> Result<(), String> {
                self.emu.set_resmode(s, hold)
            }
        }

        let check_all_blocks_atomic = |prefill: &Prefill, label: &str| {
            let mut active_swiglu = 0usize;
            for blk in 0..(n_blocks as usize) {
                let l = &plan.layers[blk];
                let Mixer::Attention { q, k, v, out, .. } = l.mixer else {
                    panic!("expected attention");
                };
                let Ffn::Dense(f) = &l.ffn else {
                    panic!("expected dense FFN");
                };
                let lq = prefill.linears.get(&ws.get(q).ptr).expect("attn_q placed");
                let lk = prefill.linears.get(&ws.get(k).ptr).expect("attn_k placed");
                let lv = prefill.linears.get(&ws.get(v).ptr).expect("attn_v placed");
                let lo = prefill
                    .linears
                    .get(&ws.get(out).ptr)
                    .expect("attn_out placed");
                let fl_gu = prefill
                    .fused_linears
                    .get(&(ws.get(f.gate).ptr, ws.get(f.up).ptr))
                    .expect("ffn_gate+up placed");
                let l_dn = prefill
                    .linears
                    .get(&ws.get(f.down).ptr)
                    .expect("ffn_down placed");

                assert_eq!(
                    fl_gu.lin.session, l_dn.session,
                    "{label}: blk {blk} gate+up (sess {}) != down (sess {})!",
                    fl_gu.lin.session, l_dn.session
                );
                assert!(
                    fl_gu.swiglu_interleaved
                        && swiglu_down_blobs_ok(&fl_gu.lin, l_dn, prefill.ctx.batch_limit()),
                    "{label}: blk {blk} must qualify for OXN_GF_SWIGLU"
                );
                assert_eq!(
                    lq.session, lk.session,
                    "{label}: blk {blk} attn_q/k session mismatch"
                );
                assert_eq!(
                    lq.session, lv.session,
                    "{label}: blk {blk} attn_q/v session mismatch"
                );
                assert_eq!(
                    lq.session, lo.session,
                    "{label}: blk {blk} attn_q/out session mismatch"
                );
                assert_eq!(
                    lq.session, fl_gu.lin.session,
                    "{label}: blk {blk} mid-layer attention/FFN session split"
                );
                active_swiglu += 1;
            }
            assert_eq!(
                active_swiglu, n_blocks as usize,
                "{label}: expected 100% ({n_blocks}/{n_blocks}) OXN_GF_SWIGLU blocks"
            );
        };

        // 3a. `ns = 3` with Session 0 tightly capped (`12 MiB` staging + `16 MiB` weight slab =
        //     `28 MiB`, plus 4 KiB cmd_buf -> `30 MiB` cap): S0 holds blk 0..2 and MUST spill
        //     blk 2 & blk 3 ATOMICALLY (zero cross-session gate+up vs down splits!).
        let be3 = PerSessCapBackend {
            emu: oxn::emu::Emu::with_moe_caps(8 << 20, 3, oxn::CAPS_ALL),
            caps: vec![30 << 20, 64 << 20, 64 << 20],
            used: vec![0; 3],
        };
        let prep3 = Prefill::prepare(
            plan,
            ws,
            &g,
            &ws.info.model_sha256,
            Box::new(be3),
            Config {
                pack_threads: 2,
                act_bytes: 4 << 20,
                out_bytes: 4 << 20,
                ..Default::default()
            },
            &[0, 1],
        )
        .unwrap();
        check_all_blocks_atomic(&prep3, "ns=3 S0-spilled");
        // Confirm S0 actually spilled blk 2/3 onto S1 instead of fitting all 4!
        let Ffn::Dense(f0) = &plan.layers[0].ffn else {
            unreachable!()
        };
        let Ffn::Dense(f3) = &plan.layers[3].ffn else {
            unreachable!()
        };
        assert_eq!(
            prep3.linears[&ws.get(f0.down).ptr].session,
            0,
            "blk 0 must reside on S0"
        );
        assert_ne!(
            prep3.linears[&ws.get(f3.down).ptr].session,
            0,
            "blk 3 must have spilled off capped S0 atomically"
        );
        drop(prep3);

        // 3b. `ns = 4` balanced (`[3, 2, 3, 2]` blocks/session -> <= 21 MiB weights/sess, zero spills)
        //     plus full Engine prefill parity against CPU reference!
        let be4_check = PerSessCapBackend {
            emu: oxn::emu::Emu::with_moe_caps(8 << 20, 4, oxn::CAPS_ALL),
            caps: vec![48 << 20; 4],
            used: vec![0; 4],
        };
        let prep4 = Prefill::prepare(
            plan,
            ws,
            &g,
            &ws.info.model_sha256,
            Box::new(be4_check),
            Config {
                pack_threads: 2,
                act_bytes: 4 << 20,
                out_bytes: 4 << 20,
                ..Default::default()
            },
            &[0, 1],
        )
        .unwrap();
        check_all_blocks_atomic(&prep4, "ns=4 balanced");
        for blk in 0..(n_blocks as usize) {
            let Ffn::Dense(f) = &plan.layers[blk].ffn else {
                unreachable!()
            };
            let want = contiguous_session_for_block(blk, n_blocks as usize, 4);
            assert_eq!(
                prep4.linears[&ws.get(f.down).ptr].session, want,
                "ns=4 blk {blk} should land on its exact contiguous session {want} with zero spills"
            );
        }
        drop(prep4);

        let pool = sched::Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let ecfg = EngineConfig {
            n_ctx: 256,
            logits: true,
            trace: false,
            profile: false,
        };
        let toks: Vec<u32> = (0..64).map(|i| ((i * 19 + 5) % 64) as u32).collect();
        let cpu = Engine::new(plan, ws, ecfg.clone()).unwrap();
        let cpu_tok = cpu.prefill(&pool, &toks, 64).unwrap();
        let cpu_logits = cpu.logits().to_vec();

        let be4_run = PerSessCapBackend {
            emu: oxn::emu::Emu::with_moe_caps(8 << 20, 4, oxn::CAPS_ALL),
            caps: vec![48 << 20; 4],
            used: vec![0; 4],
        };
        let mut eng = Engine::new(plan, ws, ecfg).unwrap();
        eng.enable_npu_prefill(
            &g,
            &ws.info.model_sha256,
            Box::new(be4_run),
            Config {
                pack_threads: 2,
                act_bytes: 4 << 20,
                out_bytes: 4 << 20,
                ..Default::default()
            },
            pool.cpus(),
        )
        .unwrap();
        let npu_tok = eng.prefill(&pool, &toks, 64).unwrap();
        let st = eng.npu_prefill_stats().unwrap();
        assert!(st.first_error.is_none(), "{:?}", st.first_error);
        assert_eq!(npu_tok, cpu_tok, "ns=4 atomic Nanbeige top-1 mismatch");
        let dot: f64 = eng
            .logits()
            .iter()
            .zip(&cpu_logits)
            .map(|(&a, &b)| a as f64 * b as f64)
            .sum();
        let na: f64 = eng
            .logits()
            .iter()
            .map(|&a| (a as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        let nb: f64 = cpu_logits
            .iter()
            .map(|&b| (b as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        let cos = dot / (na * nb);
        assert!(cos >= 0.995, "ns=4 atomic Nanbeige cos {cos:.6} < 0.995");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hot_pool_uses_a_compact_final_slab() {
        // Two layers need just over 40 MiB. Once the first 32 MiB fits,
        // the remaining experts fit in 16 MiB without a second 32 MiB try.
        let mut attempts = Vec::new();
        let slabs = allocate_hot_pool(1, false, &[128 << 10; 2], 161, 3, 256 << 20, |bytes| {
            let mib = bytes >> 20;
            attempts.push(mib);
            if mib > 32 {
                return Err("simulated allocation limit".into());
            }
            Ok(mib)
        });
        assert_eq!(attempts, [128, 64, 32, 16]);
        assert_eq!(slabs, [32, 16]);
    }

    #[test]
    fn v0513_t1c_minicpm5_slot32_reclaim_128mib_stepdown_and_coalesced_moe_staging_parity() {
        use crate::engine::{Engine, EngineConfig};
        use crate::testkit::{mini_minicpm5_mixed_model, GgufWriter};
        use crate::weights::{Backing, LoadOptions, Verify};
        use gguf::GgmlType;

        // 1. Unit-verify `MoeStaging::coalesced_xyd` geometry for MiniCPM5 (`32 MiB` xyd + `32 MiB` w):
        //    - Uses 2 FastRPC slots total (`x.slot == y.slot == d.slot`, separate from `w.slot`).
        //    - `x` sits at offset `0` with exact `16 MiB` (`8 MiB` per half-bank -> fits `n_a=2048, K=2048`!).
        //    - `y` (`16 MiB - 64 KiB`) and `d` (`64 KiB` tail) are 4096B/128B-aligned and strictly disjoint
        //      across BOTH `full_view()` AND `half_view(0)`/`half_view(1)`.
        {
            let mut fake_xyd = vec![0u8; 32 << 20];
            let mut fake_w = vec![0u8; 32 << 20];
            let xyd_buf = oxn::Buf {
                session: 0,
                slot: 7,
                ptr: fake_xyd.as_mut_ptr(),
                len: fake_xyd.len(),
            };
            let w_buf = oxn::Buf {
                session: 0,
                slot: 8,
                ptr: fake_w.as_mut_ptr(),
                len: fake_w.len(),
            };
            let stg = MoeStaging::coalesced_xyd(w_buf, xyd_buf).unwrap();
            assert_eq!(stg.x.slot, 7);
            assert_eq!(stg.y.slot, 7);
            assert_eq!(stg.d.slot, 7);
            assert_eq!(stg.w.slot, 8);
            assert_eq!(stg.x_off, 0);
            assert_eq!(stg.x.len, 16 << 20);
            assert_eq!(stg.y_off, 16 << 20);
            assert_eq!(stg.y.len, (16 << 20) - (64 << 10));
            assert_eq!(stg.d_off, (32 << 20) - (64 << 10));
            assert_eq!(stg.d.len, 64 << 10);

            let fv = stg.full_view();
            assert_eq!(fv.x_base, 0);
            assert_eq!(fv.x_base + fv.x_len, fv.y_base);
            assert_eq!(fv.y_base + fv.y_len, fv.d_base);
            assert_eq!(fv.d_base + fv.d_len, 32 << 20);

            let h0 = stg.half_view(0);
            let h1 = stg.half_view(1);
            assert_eq!(h0.x_len, 8 << 20);
            assert_eq!(h1.x_len, 8 << 20);
            let ranges = [
                (h0.x_base, h0.x_base + h0.x_len),
                (h1.x_base, h1.x_base + h1.x_len),
                (h0.y_base, h0.y_base + h0.y_len),
                (h1.y_base, h1.y_base + h1.y_len),
                (h0.d_base, h0.d_base + h0.d_len),
                (h1.d_base, h1.d_base + h1.d_len),
            ];
            for (i, &(lo_i, hi_i)) in ranges.iter().enumerate() {
                assert!(lo_i < hi_i && hi_i <= (32 << 20));
                assert_eq!(lo_i % 4096, 0, "range {i} start not 4096B aligned");
                assert_eq!((hi_i - lo_i) % 4096, 0, "range {i} len not 4096B aligned");
                for (j, &(lo_j, hi_j)) in ranges.iter().enumerate() {
                    if i != j {
                        assert!(
                            hi_i <= lo_j || hi_j <= lo_i,
                            "half_view ranges {i} ({lo_i}..{hi_i}) and {j} ({lo_j}..{hi_j}) overlap!"
                        );
                    }
                }
            }
            let mut resident = stg;
            resident.use_resident_banks();
            let [a, b] = [resident.half_view(0), resident.half_view(1)];
            assert_eq!((a.x_slot, a.y_slot, a.d_slot), (8, 7, 7));
            assert_eq!((a.w_len, b.w_len), (0, 0));
            assert_eq!(a.x_base + a.x_len, b.x_base);
            assert_eq!(b.x_base + b.x_len, w_buf.len);
            assert_eq!(a.y_base + a.y_len, b.y_base);
            assert_eq!(b.y_base + b.y_len, a.d_base);
            assert_eq!(a.d_base + a.d_len, b.d_base);
            assert_eq!(b.d_base + b.d_len, xyd_buf.len);
        }

        // 2. End-to-end coalesced `MoeStaging` (`x_slot == y_slot == d_slot`) parity through
        //    `oxn::emu::Emu` for BOTH single-batch (`full_view`) AND DualPipe (`half_view(0..2)`).
        let dir = std::env::temp_dir().join(format!(
            "oxe-v0513-t1c-minicpm5-coalesced-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("mini_minicpm5.gguf");
        mini_minicpm5_mixed_model(&path);

        let opt = LoadOptions {
            cache_dir: Some(dir.clone()),
            backing: Backing::Anon,
            verify: Verify::None,
            threads: 2,
            ..Default::default()
        };
        let loaded = crate::load::open(&path, 2, 512, &opt).unwrap();
        let (plan, ws) = (&loaded.plan, &loaded.ws);
        let g = gguf::Gguf::open(&path).unwrap();

        let prep = Prefill::prepare(
            plan,
            ws,
            &g,
            &ws.info.model_sha256,
            Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL)),
            Config {
                pack_threads: 2,
                ..Default::default()
            },
            &[0, 1],
        )
        .unwrap();
        let stg = prep.moe_staging().expect("coalesced MoeStaging allocated");
        assert_eq!(
            stg.x.slot, stg.y.slot,
            "coalesced MoeStaging must share x and y slot"
        );
        assert_eq!(
            stg.x.slot, stg.d.slot,
            "coalesced MoeStaging must share x and d slot"
        );
        assert_ne!(stg.x.slot, stg.w.slot, "w must live in its own slot");
        assert_eq!(stg.x_off, 0);
        assert!(stg.y_off >= stg.x.len);
        assert!(stg.d_off >= stg.y_off + stg.y.len);
        drop(prep);

        let pool = sched::Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let ecfg = EngineConfig {
            n_ctx: 512,
            logits: true,
            trace: false,
            profile: false,
        };
        let toks64: Vec<u32> = (0..64).map(|i| ((i * 17 + 3) % 64) as u32).collect();
        let cpu = Engine::new(plan, ws, ecfg.clone()).unwrap();
        let cpu_tok = cpu.prefill(&pool, &toks64, 64).unwrap();
        let cpu_logits = cpu.logits().to_vec();

        let mut eng = Engine::new(plan, ws, ecfg).unwrap();
        eng.enable_npu_prefill(
            &g,
            &ws.info.model_sha256,
            Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL)),
            Config {
                pack_threads: 2,
                ..Default::default()
            },
            pool.cpus(),
        )
        .unwrap();
        let npu_tok = eng.prefill(&pool, &toks64, 64).unwrap();
        let st = eng.npu_prefill_stats().unwrap();
        assert!(st.first_error.is_none(), "{:?}", st.first_error);
        assert!(st.moe_enabled && st.moe_calls > 0);
        assert_eq!(npu_tok, cpu_tok, "coalesced MoeStaging top-1 mismatch");
        let dot: f64 = eng
            .logits()
            .iter()
            .zip(&cpu_logits)
            .map(|(&a, &b)| a as f64 * b as f64)
            .sum();
        let na: f64 = eng
            .logits()
            .iter()
            .map(|&a| (a as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        let nb: f64 = cpu_logits
            .iter()
            .map(|&b| (b as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        let cos = dot / (na * nb);
        assert!(
            cos >= 0.999,
            "coalesced MoeStaging Emu parity cos {cos:.6} < 0.999"
        );

        // 3. Three layers leave more than 16 MiB after the first 32 MiB
        // slab, so the allocator must retry 32 MiB before stepping down.
        let path_pool = dir.join("minicpm5_160exp_pool.gguf");
        {
            let mut w = GgufWriter {
                kv: vec![],
                n_kv: 0,
                tensors: vec![],
            };
            let a = "minicpm5_moe";
            let layers = 3u32;
            let (vocab, e, nh, nkvh, hd, ff, n_exp, k_used) =
                (64u64, 256u64, 4u64, 2u64, 128u64, 256u64, 160u64, 2u64);
            let (aw, kvw) = (nh * hd, nkvh * hd);
            w.str("general.architecture", a);
            w.u32("general.alignment", 32);
            for (k, v) in [
                ("block_count", layers),
                ("leading_dense_block_count", 0u32),
                ("embedding_length", e as u32),
                ("feed_forward_length", ff as u32),
                ("attention.head_count", nh as u32),
                ("attention.head_count_kv", nkvh as u32),
                ("attention.key_length", hd as u32),
                ("attention.value_length", hd as u32),
                ("rope.dimension_count", hd as u32),
                ("context_length", 256),
                ("expert_count", n_exp as u32),
                ("expert_used_count", k_used as u32),
                ("expert_shared_count", 1u32),
                ("expert_feed_forward_length", ff as u32),
                ("expert_gating_func", 2u32),
            ] {
                w.u32(&format!("{a}.{k}"), v);
            }
            w.f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-6);
            w.f32(&format!("{a}.rope.freq_base"), 5_000_000.0);
            w.bool(&format!("{a}.expert_weights_norm"), true);
            w.f32(&format!("{a}.expert_weights_scale"), 3.66);
            w.tensor("token_embd.weight", &[e, vocab], GgmlType::Q4_K, 1);
            w.tensor("output_norm.weight", &[e], GgmlType::F32, 2);
            w.tensor("output.weight", &[e, vocab], GgmlType::Q6_K, 3);
            for il in 0..u64::from(layers) {
                let p = |s: &str| format!("blk.{il}.{s}");
                let s = 500 * (il + 1);
                w.tensor(&p("attn_norm.weight"), &[e], GgmlType::F32, s);
                w.tensor(&p("attn_q.weight"), &[e, aw], GgmlType::Q4_K, s + 1);
                w.tensor(&p("attn_gate.weight"), &[e, aw], GgmlType::Q4_K, s + 2);
                w.tensor(&p("attn_k.weight"), &[e, kvw], GgmlType::Q4_K, s + 3);
                w.tensor(&p("attn_v.weight"), &[e, kvw], GgmlType::Q6_K, s + 4);
                w.tensor(&p("attn_output.weight"), &[aw, e], GgmlType::Q4_K, s + 5);
                w.tensor(&p("ffn_norm.weight"), &[e], GgmlType::F32, s + 6);
                w.tensor(&p("ffn_gate_inp.weight"), &[e, n_exp], GgmlType::F32, s + 7);
                w.tensor(&p("exp_probs_b.bias"), &[n_exp], GgmlType::F32, s + 8);
                w.tensor(
                    &p("ffn_gate_exps.weight"),
                    &[e, ff, n_exp],
                    GgmlType::Q4_K,
                    s + 9,
                );
                w.tensor(
                    &p("ffn_up_exps.weight"),
                    &[e, ff, n_exp],
                    GgmlType::Q4_K,
                    s + 10,
                );
                w.tensor(
                    &p("ffn_down_exps.weight"),
                    &[ff, e, n_exp],
                    GgmlType::Q4_K,
                    s + 11,
                );
                w.tensor(
                    &p("ffn_gate_shexp.weight"),
                    &[e, ff],
                    GgmlType::Q4_K,
                    s + 12,
                );
                w.tensor(&p("ffn_up_shexp.weight"), &[e, ff], GgmlType::Q4_K, s + 13);
                w.tensor(
                    &p("ffn_down_shexp.weight"),
                    &[ff, e],
                    GgmlType::Q4_K,
                    s + 14,
                );
            }
            w.write(&path_pool);
        }
        let loaded_pool = crate::load::open(&path_pool, 2, 256, &opt).unwrap();
        let g_pool = gguf::Gguf::open(&path_pool).unwrap();

        // Real `oxn::emu::Emu` wrapper enforcing `MAX_SLOTS = 32` and simulating CMA/IOVA limits
        // for `128 MiB` and `64 MiB` hot-tier slabs to exercise the full `128 -> 64 -> 32 -> 16 MiB`
        // step-down AND Slot #32 reclaim with 100% real `Emu` buffers.
        struct StepDownSlot32Backend {
            emu: oxn::emu::Emu,
            slots_used: usize,
            attempts: Arc<Mutex<Vec<(usize, bool)>>>,
            allow_128: usize,
            allow_64: usize,
            allow_32: usize,
        }
        impl Backend for StepDownSlot32Backend {
            fn name(&self) -> &'static str {
                "stepdown-slot32-emu"
            }
            fn sessions(&self) -> usize {
                1
            }
            fn vtcm_bytes(&self) -> u32 {
                8 << 20
            }
            fn alloc(&mut self, s: usize, n: usize) -> Result<oxn::Buf, String> {
                if self.slots_used >= oxn::MAX_SLOTS {
                    self.attempts.lock().unwrap().push((n, false));
                    return Err("FastRPC table full (32/32)".into());
                }
                // After initial dense+staging+cmd_buf+MoeStaging (7 slots), hot-tier requests
                // start at `128 MiB` (`MAX_HOT_SLAB_BYTES`).
                if self.slots_used >= 7 && n >= (16 << 20) {
                    let ok = match n {
                        x if x == (128 << 20) => {
                            if self.allow_128 > 0 {
                                self.allow_128 -= 1;
                                true
                            } else {
                                false
                            }
                        }
                        x if x == (64 << 20) => {
                            if self.allow_64 > 0 {
                                self.allow_64 -= 1;
                                true
                            } else {
                                false
                            }
                        }
                        x if x == (32 << 20) => {
                            if self.allow_32 > 0 {
                                self.allow_32 -= 1;
                                true
                            } else {
                                false
                            }
                        }
                        _ => true,
                    };
                    self.attempts.lock().unwrap().push((n, ok));
                    if !ok {
                        return Err(format!(
                            "fastrpc_mmap simulated CMA limit for {} MiB",
                            n >> 20
                        ));
                    }
                }
                let buf = self.emu.alloc(s, n)?;
                self.slots_used += 1;
                Ok(buf)
            }
            fn free_last(&mut self, buf: oxn::Buf) -> Result<(), String> {
                self.emu.free_last(buf)?;
                self.slots_used = self.slots_used.saturating_sub(1);
                Ok(())
            }
            fn gemm(&mut self, s: usize, a: &oxn::GemmArgs) -> Result<oxn::GemmStats, String> {
                self.emu.gemm(s, a)
            }
            fn batch(&mut self, s: usize, a: &oxn::BatchArgs) -> Result<oxn::GemmStats, String> {
                self.emu.batch(s, a)
            }
            fn moe_ffn(&mut self, s: usize, a: &oxn::MoeFfnArgs) -> Result<oxn::GemmStats, String> {
                self.emu.moe_ffn(s, a)
            }
            fn supports_moe_ffn(&mut self) -> bool {
                true
            }
            fn supports_moe_ffn_slab(&mut self) -> bool {
                true
            }
            fn supports_moe_ffn_q6k(&mut self) -> bool {
                true
            }
            fn supports_batch(&mut self) -> bool {
                true
            }
            fn supports_gemm_native_quant(&mut self) -> bool {
                true
            }
            fn supports_gemm_swiglu(&mut self) -> bool {
                true
            }
            fn supports_moe_ffn_gather_rows(&mut self) -> bool {
                true
            }
        }

        let attempts = Arc::new(Mutex::new(Vec::new()));
        let be_step = StepDownSlot32Backend {
            emu: oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL),
            slots_used: 0,
            attempts: Arc::clone(&attempts),
            allow_128: 0,
            allow_64: 0,
            allow_32: 1,
        };
        let prep_step = Prefill::prepare(
            &loaded_pool.plan,
            &loaded_pool.ws,
            &g_pool,
            &loaded_pool.ws.info.model_sha256,
            Box::new(be_step),
            Config {
                pack_threads: 2,
                ..Default::default()
            },
            &[0, 1],
        )
        .unwrap();
        let att = attempts.lock().unwrap().clone();
        assert_eq!(
            att[0],
            (128 << 20, false),
            "hot-tier slab pool must start at 128 MiB (MAX_HOT_SLAB_BYTES), got {att:?}"
        );
        assert_eq!(
            att[1],
            (64 << 20, false),
            "hot-tier slab pool must step down 128 -> 64 MiB, got {att:?}"
        );
        assert_eq!(
            att[2],
            (32 << 20, true),
            "hot-tier slab pool must step down 64 -> 32 MiB and succeed, got {att:?}"
        );
        assert_eq!(
            att[3],
            (32 << 20, false),
            "hot-tier slab pool must retry 32 MiB before stepping down to 16 MiB, got {att:?}"
        );
        assert_eq!(
            att[4],
            (16 << 20, true),
            "hot-tier slab pool must step down 32 -> 16 MiB and succeed, got {att:?}"
        );
        // Hot slabs must preserve headroom before the test fills the table.
        assert!(prep_step.pd_usage.used_slots(0) < oxn::MAX_SLOTS);
        // Verify `cmd_bufs[0]` is populated AND shared with `NpuCtx::alloc_batch_cmd_buf(0)`,
        // so filling all 32/32 FastRPC slots still succeeds and never needs a 33rd slot!
        let cmd_slot = prep_step.cmd_bufs[0]
            .expect("cmd_bufs[0] must be allocated")
            .slot;
        while prep_step.pd_usage.used_slots(0) < oxn::MAX_SLOTS {
            prep_step.ctx.alloc_aux_buf(0, 4096).unwrap();
        }
        assert_eq!(
            prep_step.pd_usage.used_slots(0),
            oxn::MAX_SLOTS,
            "all 32/32 FastRPC slots must be usable (slot #32 reclaimed)"
        );
        assert_eq!(
            prep_step.ctx.alloc_batch_cmd_buf(0).unwrap().slot,
            cmd_slot,
            "NpuCtx::batch_cmd[0] must reuse cmd_bufs[0] even at 32/32 slots"
        );
        drop(prep_step);

        let _ = std::fs::remove_dir_all(&dir);
    }

    fn attention_delta(label: &str, a: &[f32], b: &[f32]) {
        assert!(a.iter().chain(b).all(|v| v.is_finite()));
        let log_z = |v: &[f32]| {
            let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
        };
        let (za, zb) = (log_z(a), log_z(b));
        let mut max_abs = 0f64;
        let mut kl = 0.;
        for (&x, &y) in a.iter().zip(b) {
            let (x, y) = (x as f64, y as f64);
            max_abs = max_abs.max((x - y).abs());
            kl += (x - za).exp() * ((x - za) - (y - zb));
        }
        assert!(a.iter().any(|&x| x != 0.) && b.iter().any(|&x| x != 0.));
        let cos = cosine_sim(a, b);
        eprintln!("{label} max_abs={max_abs:.9} cosine={cos:.10} KL={kl:.10}");
        assert!(max_abs < 0.1 && cos >= 0.9999 && (-1e-12..1e-3).contains(&kl));
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            let (xf, yf) = (x as f64, y as f64);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        if na == 0.0 || nb == 0.0 {
            1.0
        } else {
            dot / (na.sqrt() * nb.sqrt())
        }
    }

    #[test]
    fn v0514_t2_npu_attn_minicpm5_gqa16_gated_only_and_hybrid_parity() {
        use crate::engine::{Engine, EngineConfig, EngineOptions};
        use crate::testkit::GgufWriter;
        use crate::weights::{Backing, LoadOptions, Verify};
        use gguf::GgmlType;

        // 2-layer MiniCPM5 MoE model with REAL `head_dim = 128`, `GQA = 16` (`nh = 16, nkv = 1`),
        // separate `attn_gate.weight` (`ATTN_F_GATED`), and F16 KV cache!
        let dir =
            std::env::temp_dir().join(format!("oxe-v0514-t2-minicpm5-attn-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("minicpm5_gqa16.gguf");

        let mut w = GgufWriter {
            kv: vec![],
            n_kv: 0,
            tensors: vec![],
        };
        let a = "minicpm5_moe";
        let (vocab, e, nh, nkvh, hd, ffe, ne, ku, nl) =
            (64u64, 512u64, 16u64, 1u64, 128u64, 256u64, 4u64, 2u64, 2u64);
        let (aw, kvw) = (nh * hd, nkvh * hd);
        w.str("general.architecture", a);
        w.u32("general.alignment", 32);
        for (k, v) in [
            ("block_count", nl as u32),
            ("embedding_length", e as u32),
            ("attention.head_count", nh as u32),
            ("attention.head_count_kv", nkvh as u32),
            ("attention.key_length", hd as u32),
            ("attention.value_length", hd as u32),
            ("rope.dimension_count", hd as u32),
            ("expert_count", ne as u32),
            ("expert_used_count", ku as u32),
            ("expert_shared_count", 1u32),
            ("expert_feed_forward_length", ffe as u32),
            ("expert_shared_feed_forward_length", ffe as u32),
            ("expert_gating_func", 2u32),
            ("context_length", 512),
            ("vocab_size", vocab as u32),
        ] {
            w.u32(&format!("{a}.{k}"), v);
        }
        w.f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-5);
        w.f32(&format!("{a}.rope.freq_base"), 10000.0);
        w.tensor("token_embd.weight", &[e, vocab], GgmlType::Q8_0, 101);
        w.tensor("output_norm.weight", &[e], GgmlType::F32, 102);
        w.tensor("output.weight", &[e, vocab], GgmlType::Q8_0, 103);
        for l in 0..nl {
            let p = |s: &str| format!("blk.{l}.{s}");
            let s = 3100 * (l + 1);
            w.tensor(&p("attn_norm.weight"), &[e], GgmlType::F32, s);
            w.tensor(&p("ffn_norm.weight"), &[e], GgmlType::F32, s + 1);
            w.tensor(&p("attn_q.weight"), &[e, aw], GgmlType::Q4_K, s + 2);
            w.tensor(&p("attn_gate.weight"), &[e, aw], GgmlType::Q4_K, s + 3);
            w.tensor(&p("attn_k.weight"), &[e, kvw], GgmlType::Q4_K, s + 4);
            w.tensor(&p("attn_v.weight"), &[e, kvw], GgmlType::Q4_K, s + 5);
            w.tensor(&p("attn_output.weight"), &[aw, e], GgmlType::Q4_K, s + 6);
            w.tensor(&p("ffn_gate_inp.weight"), &[e, ne], GgmlType::F32, s + 7);
            w.tensor(&p("exp_probs_b.bias"), &[ne], GgmlType::F32, s + 14);
            w.tensor(
                &p("ffn_gate_exps.weight"),
                &[e, ffe, ne],
                GgmlType::Q4_K,
                s + 8,
            );
            w.tensor(
                &p("ffn_up_exps.weight"),
                &[e, ffe, ne],
                GgmlType::Q4_K,
                s + 9,
            );
            w.tensor(
                &p("ffn_down_exps.weight"),
                &[ffe, e, ne],
                GgmlType::Q4_K,
                s + 10,
            );
            w.tensor(
                &p("ffn_gate_shexp.weight"),
                &[e, ffe],
                GgmlType::Q4_K,
                s + 11,
            );
            w.tensor(&p("ffn_up_shexp.weight"), &[e, ffe], GgmlType::Q4_K, s + 12);
            w.tensor(
                &p("ffn_down_shexp.weight"),
                &[ffe, e],
                GgmlType::Q4_K,
                s + 13,
            );
        }
        // Keep Q4_K block scales moderate so activations stay well within FP16 range.
        let small_d_q4 = [0x18u8, 0x10];
        for (name, _, ty, data) in &mut w.tensors {
            if name == "token_embd.weight" {
                continue;
            }
            if *ty == GgmlType::Q4_K {
                for blk in data.chunks_mut(144) {
                    blk[0..2].copy_from_slice(&small_d_q4);
                    blk[2..4].copy_from_slice(&small_d_q4);
                }
            }
        }
        w.write(&path);

        let g = gguf::Gguf::open(&path).unwrap();
        let desc = crate::desc::ModelDesc::from_header(&g.header).unwrap();
        let plan = Box::leak(Box::new(
            crate::plan::Plan::build(&g.header, &desc, 2, 512).unwrap(),
        ));
        let ws = Box::leak(Box::new(
            crate::weights::WeightStore::load(
                g,
                plan,
                &LoadOptions {
                    backing: Backing::Anon,
                    verify: Verify::None,
                    threads: 2,
                    ..Default::default()
                },
            )
            .unwrap(),
        ));
        let g = gguf::Gguf::open(&path).unwrap();
        let pool = sched::Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let ecfg = EngineConfig {
            n_ctx: 512,
            logits: true,
            trace: false,
            profile: false,
        };
        let eopt = EngineOptions {
            verify_lanes: 8,
            mtp: None,
            kv_type: Some(crate::engine::KvType::F16),
        };

        let mk_eng = |caps: u32| -> Engine<'_> {
            let mut eng = Engine::with_options(plan, ws, ecfg.clone(), eopt).unwrap();
            eng.set_dual_microbatch(Some(true));
            eng.enable_npu_prefill(
                &g,
                &ws.info.model_sha256,
                Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, caps)),
                Config {
                    pack_threads: 2,
                    weights: WFmt::W8,
                    ..Default::default()
                },
                pool.cpus(),
            )
            .unwrap();
            eng
        };

        // 256-token chunk (DualPipe `uA=128, uB=128`) followed by 64-token tail chunk (`p0=256`,
        // exercising single-batch `p0 > 0` F16 prefix K copy + NEON V^T -> V transpose!).
        let toks_c1: Vec<u32> = (0..256).map(|i| ((i * 17 + 5) % 64) as u32).collect();
        let toks_c2: Vec<u32> = (0..64).map(|i| ((i * 23 + 11) % 64) as u32).collect();

        // 1. Baseline: Wave 9 skeleton (`!CAP_ATTN`, clean fallback, zero `attn_calls`).
        let eng_w9 = mk_eng(oxn::CAPS_ALL & !oxn::CAP_ATTN);
        let tok_w9_c1 = eng_w9.prefill(&pool, &toks_c1, 256).unwrap();
        let log_w9_c1 = eng_w9.logits().to_vec();
        let tok_w9_c2 = eng_w9.prefill(&pool, &toks_c2, 64).unwrap();
        let log_w9_c2 = eng_w9.logits().to_vec();
        let st_w9 = eng_w9.npu_prefill_stats().unwrap();
        assert!(st_w9.first_error.is_none(), "{:?}", st_w9.first_error);
        assert_eq!(
            st_w9.attn_calls, 0,
            "Wave 9 skeleton must not call OXN_OP_ATTN"
        );

        // 2. Wave 10 Mode 1 (`Only`: 100% HMX `Attn(OUT_HMX_TILES) -> out_proj`).
        {
            let _guard = TestNpuAttnGuard::new(NpuAttnMode::Only, None, None);
            let eng_only = mk_eng(oxn::CAPS_ALL);
            let tok_only_c1 = eng_only.prefill(&pool, &toks_c1, 256).unwrap();
            let log_only_c1 = eng_only.logits().to_vec();
            let tok_only_c2 = eng_only.prefill(&pool, &toks_c2, 64).unwrap();
            let log_only_c2 = eng_only.logits().to_vec();
            let st_only = eng_only.npu_prefill_stats().unwrap();
            assert!(st_only.first_error.is_none(), "{:?}", st_only.first_error);
            // 2 layers * 2 microbatches (chunk 1) + 2 layers * 1 single-batch (chunk 2) = 6 calls!
            assert_eq!(
                st_only.attn_calls, 6,
                "expected 6 OXN_OP_ATTN calls in Only mode, got {}",
                st_only.attn_calls
            );
            attention_delta("only chunk 1", &log_w9_c1, &log_only_c1);
            attention_delta("only chunk 2", &log_w9_c2, &log_only_c2);
            assert_eq!(
                tok_only_c1, tok_w9_c1,
                "MiniCPM5 Only chunk1 argmax mismatch"
            );
            assert_eq!(
                tok_only_c2, tok_w9_c2,
                "MiniCPM5 Only chunk2 argmax mismatch"
            );
        }

        // 3. Wave 10 Mode 2 (`Hybrid`: 3-way split `uA` & `uB` via `test_force_vk_dual`).
        {
            let _guard = TestNpuAttnGuard::new(NpuAttnMode::Hybrid, Some(500), Some(500));
            let eng_hyb = mk_eng(oxn::CAPS_ALL);
            let _vk_guard = eng_hyb.test_force_vk_dual();
            let tok_hyb_c1 = eng_hyb.prefill(&pool, &toks_c1, 256).unwrap();
            let log_hyb_c1 = eng_hyb.logits().to_vec();
            let tok_hyb_c2 = eng_hyb.prefill(&pool, &toks_c2, 64).unwrap();
            let log_hyb_c2 = eng_hyb.logits().to_vec();
            let st_hyb = eng_hyb.npu_prefill_stats().unwrap();
            assert!(st_hyb.first_error.is_none(), "{:?}", st_hyb.first_error);
            assert_eq!(
                st_hyb.attn_calls, 6,
                "expected 6 OXN_OP_ATTN calls in Hybrid mode (2L*(uA+uB) + 2L tail), got {}",
                st_hyb.attn_calls
            );
            attention_delta("hyb chunk 1", &log_w9_c1, &log_hyb_c1);
            attention_delta("hyb chunk 2", &log_w9_c2, &log_hyb_c2);
            assert_eq!(
                tok_hyb_c1, tok_w9_c1,
                "MiniCPM5 Hybrid chunk1 argmax mismatch"
            );
            assert_eq!(
                tok_hyb_c2, tok_w9_c2,
                "MiniCPM5 Hybrid chunk2 argmax mismatch"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn v0514_t2_npu_attn_nanbeige_gqa6_kv8_only_and_hybrid_parity() {
        use crate::engine::{Engine, EngineConfig, EngineOptions};
        use crate::testkit::GgufWriter;
        use crate::weights::{Backing, LoadOptions, Verify};
        use gguf::GgmlType;

        // 2-block 2-loop (4 layers) Nanbeige Q6_K model with REAL `head_dim = 128`,
        // `GQA = 6` (`nh = 12, nkv = 2`), `KV8` cache, and `ns = 2` multi-session placement!
        let dir =
            std::env::temp_dir().join(format!("oxe-v0514-t2-nanbeige-attn-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("nanbeige_gqa6_kv8.gguf");

        let mut w = GgufWriter {
            kv: vec![],
            n_kv: 0,
            tensors: vec![],
        };
        let a = "nanbeige";
        let (vocab, e, nh, nkvh, hd, ff, n_blocks) =
            (64u64, 512u64, 12u64, 2u64, 128u64, 512u64, 2u64);
        let (aw, kvw) = (nh * hd, nkvh * hd);
        w.str("general.architecture", a);
        w.u32("general.alignment", 32);
        for (k, v) in [
            ("block_count", n_blocks as u32),
            ("num_loops", 2),
            ("skip_loop_final_norm", 0),
            ("embedding_length", e as u32),
            ("feed_forward_length", ff as u32),
            ("attention.head_count", nh as u32),
            ("attention.head_count_kv", nkvh as u32),
            ("attention.key_length", hd as u32),
            ("attention.value_length", hd as u32),
            ("rope.dimension_count", hd as u32),
            ("context_length", 512),
            ("vocab_size", vocab as u32),
        ] {
            w.u32(&format!("{a}.{k}"), v);
        }
        w.f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-5);
        w.f32(&format!("{a}.rope.freq_base"), 10000.0);
        w.tensor("token_embd.weight", &[e, vocab], GgmlType::Q8_0, 201);
        w.tensor("output_norm.weight", &[e], GgmlType::F32, 202);
        w.tensor("output.weight", &[e, vocab], GgmlType::Q6_K, 203);
        for blk in 0..n_blocks {
            let p = |s: &str| format!("blk.{blk}.{s}");
            let s = 4100 * (blk + 1);
            w.tensor(&p("attn_norm.weight"), &[e], GgmlType::F32, s);
            w.tensor(&p("ffn_norm.weight"), &[e], GgmlType::F32, s + 5);
            w.tensor(&p("attn_q.weight"), &[e, aw], GgmlType::Q6_K, s + 1);
            w.tensor(&p("attn_k.weight"), &[e, kvw], GgmlType::Q6_K, s + 2);
            w.tensor(&p("attn_v.weight"), &[e, kvw], GgmlType::Q6_K, s + 3);
            w.tensor(&p("attn_output.weight"), &[aw, e], GgmlType::Q6_K, s + 4);
            w.tensor(&p("ffn_gate.weight"), &[e, ff], GgmlType::Q6_K, s + 6);
            w.tensor(&p("ffn_up.weight"), &[e, ff], GgmlType::Q6_K, s + 7);
            w.tensor(&p("ffn_down.weight"), &[ff, e], GgmlType::Q6_K, s + 8);
        }
        let small_d_q6 = [0x18u8, 0x10];
        for (name, _, ty, data) in &mut w.tensors {
            if name == "token_embd.weight" {
                continue;
            }
            if *ty == GgmlType::Q6_K {
                for blk in data.chunks_mut(210) {
                    blk[208..210].copy_from_slice(&small_d_q6);
                }
            }
        }
        w.write(&path);

        let g = gguf::Gguf::open(&path).unwrap();
        let desc = crate::desc::ModelDesc::from_header(&g.header).unwrap();
        let plan = Box::leak(Box::new(
            crate::plan::Plan::build(&g.header, &desc, 2, 512).unwrap(),
        ));
        let ws = Box::leak(Box::new(
            crate::weights::WeightStore::load(
                g,
                plan,
                &LoadOptions {
                    backing: Backing::Anon,
                    verify: Verify::None,
                    threads: 2,
                    ..Default::default()
                },
            )
            .unwrap(),
        ));
        let g = gguf::Gguf::open(&path).unwrap();
        let pool = sched::Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let ecfg = EngineConfig {
            n_ctx: 512,
            logits: true,
            trace: false,
            profile: false,
        };
        let eopt = EngineOptions {
            verify_lanes: 8,
            mtp: None,
            kv_type: Some(crate::engine::KvType::KV8),
        };

        let mk_eng = |caps: u32| -> Engine<'_> {
            let mut eng = Engine::with_options(plan, ws, ecfg.clone(), eopt).unwrap();
            eng.set_dual_microbatch(Some(true));
            eng.enable_npu_prefill(
                &g,
                &ws.info.model_sha256,
                Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 2, caps)),
                Config {
                    pack_threads: 2,
                    weights: WFmt::W8,
                    ..Default::default()
                },
                pool.cpus(),
            )
            .unwrap();
            eng
        };

        let toks_c1: Vec<u32> = (0..256).map(|i| ((i * 19 + 3) % 64) as u32).collect();
        let toks_c2: Vec<u32> = (0..64).map(|i| ((i * 29 + 7) % 64) as u32).collect();

        // 1. Baseline: `OXE_NPU_ATTN=off`
        let (tok_off_c1, log_off_c1, tok_off_c2, log_off_c2) = {
            let _guard = TestNpuAttnGuard::new(NpuAttnMode::Off, None, None);
            let eng_off = mk_eng(oxn::CAPS_ALL);
            let t1 = eng_off.prefill(&pool, &toks_c1, 256).unwrap();
            let l1 = eng_off.logits().to_vec();
            let t2 = eng_off.prefill(&pool, &toks_c2, 64).unwrap();
            let l2 = eng_off.logits().to_vec();
            let st = eng_off.npu_prefill_stats().unwrap();
            assert!(st.first_error.is_none(), "{:?}", st.first_error);
            assert_eq!(st.attn_calls, 0);
            (t1, l1, t2, l2)
        };

        // 2. Wave 10 Mode 1 (`Only`): 4 layers * 2 microbatches + 4 layers * 1 tail = 12 calls!
        {
            let _guard = TestNpuAttnGuard::new(NpuAttnMode::Only, None, None);
            let eng_only = mk_eng(oxn::CAPS_ALL);
            let t1 = eng_only.prefill(&pool, &toks_c1, 256).unwrap();
            let l1 = eng_only.logits().to_vec();
            let t2 = eng_only.prefill(&pool, &toks_c2, 64).unwrap();
            let l2 = eng_only.logits().to_vec();
            let st = eng_only.npu_prefill_stats().unwrap();
            assert!(st.first_error.is_none(), "{:?}", st.first_error);
            assert_eq!(st.attn_calls, 12);
            let cos1 = cosine_sim(&log_off_c1, &l1);
            let cos2 = cosine_sim(&log_off_c2, &l2);
            // Note: `OXN_OP_ATTN` writes freshly computed FP16 K/V for `[p0..p0+n)` (strictly higher
            // fidelity than Q8_0 KV8!), so vs KV8 baseline cosine reflects Q8_0 noise (~0.9998+).
            // Also verify `>= 0.9999` vs exact F16 KV reference below!
            assert!(cos1 >= 0.9995, "Nanbeige Only chunk1 vs KV8 cos={cos1:.6}");
            assert!(
                cos2 >= 0.9995,
                "Nanbeige Only chunk2 (p0=256 KV8) cos={cos2:.6}"
            );
            assert_eq!(t1, tok_off_c1, "Nanbeige Only chunk1 argmax mismatch");
            assert_eq!(t2, tok_off_c2, "Nanbeige Only chunk2 argmax mismatch");
        }

        // 2b. Verify `>= 0.9999` cosine vs exact F16 KV reference on chunk 1 (`p0=0`)!
        {
            let eopt_f16 = EngineOptions {
                verify_lanes: 8,
                mtp: None,
                kv_type: Some(crate::engine::KvType::F16),
            };
            let _g_off = TestNpuAttnGuard::new(NpuAttnMode::Off, None, None);
            let mut eng_f16 = Engine::with_options(plan, ws, ecfg.clone(), eopt_f16).unwrap();
            eng_f16.set_dual_microbatch(Some(true));
            eng_f16
                .enable_npu_prefill(
                    &g,
                    &ws.info.model_sha256,
                    Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 2, oxn::CAPS_ALL)),
                    Config {
                        pack_threads: 2,
                        weights: WFmt::W8,
                        ..Default::default()
                    },
                    pool.cpus(),
                )
                .unwrap();
            let t_f16 = eng_f16.prefill(&pool, &toks_c1, 256).unwrap();
            let l_f16 = eng_f16.logits().to_vec();
            drop(_g_off);
            let _g_only = TestNpuAttnGuard::new(NpuAttnMode::Only, None, None);
            let eng_only_kv8 = mk_eng(oxn::CAPS_ALL);
            let t_only = eng_only_kv8.prefill(&pool, &toks_c1, 256).unwrap();
            let l_only = eng_only_kv8.logits().to_vec();
            let cos_f16 = cosine_sim(&l_f16, &l_only);
            assert!(
                cos_f16 >= 0.9999,
                "Nanbeige Only (KV8) vs exact F16 KV ref cos={cos_f16:.6}"
            );
            assert_eq!(t_only, t_f16, "Nanbeige Only vs F16 ref argmax mismatch");
        }

        // 3. Wave 10 Mode 2 (`Hybrid`): `uA` 100% GPU (`ua_permille=1000`, testing KV-only staging!)
        //    + `uB` 45% GPU / 55% HMX (`ub_permille=450`) -> 4 layers * 1 (`uB`) + 4 layers * 1 tail = 8 calls!
        {
            let _guard = TestNpuAttnGuard::new(NpuAttnMode::Hybrid, Some(450), Some(1000));
            let eng_hyb = mk_eng(oxn::CAPS_ALL);
            let _vk_guard = eng_hyb.test_force_vk_dual();
            let t1 = eng_hyb.prefill(&pool, &toks_c1, 256).unwrap();
            let l1 = eng_hyb.logits().to_vec();
            let t2 = eng_hyb.prefill(&pool, &toks_c2, 64).unwrap();
            let l2 = eng_hyb.logits().to_vec();
            let st = eng_hyb.npu_prefill_stats().unwrap();
            assert!(st.first_error.is_none(), "{:?}", st.first_error);
            assert_eq!(
                st.attn_calls, 8,
                "expected 8 OXN_OP_ATTN calls (4L uB-only + 4L tail), got {}",
                st.attn_calls
            );
            let cos1 = cosine_sim(&log_off_c1, &l1);
            let cos2 = cosine_sim(&log_off_c2, &l2);
            assert!(
                cos1 >= 0.9995,
                "Nanbeige Hybrid chunk1 vs KV8 cos={cos1:.6}"
            );
            assert!(
                cos2 >= 0.9995,
                "Nanbeige Hybrid chunk2 (p0=256 KV8) cos={cos2:.6}"
            );
            assert_eq!(t1, tok_off_c1, "Nanbeige Hybrid chunk1 argmax mismatch");
            assert_eq!(t2, tok_off_c2, "Nanbeige Hybrid chunk2 argmax mismatch");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn v0514_t2_npu_attn_mode_parsing_and_wave9_compat() {
        assert_eq!(NpuAttnMode::parse("auto"), NpuAttnMode::Auto);
        assert_eq!(NpuAttnMode::parse("AUTO"), NpuAttnMode::Auto);
        assert_eq!(NpuAttnMode::parse("hybrid"), NpuAttnMode::Hybrid);
        assert_eq!(NpuAttnMode::parse("only"), NpuAttnMode::Only);
        assert_eq!(NpuAttnMode::parse("off"), NpuAttnMode::Off);
        assert_eq!(NpuAttnMode::parse("0"), NpuAttnMode::Off);
        assert_eq!(NpuAttnMode::parse("false"), NpuAttnMode::Off);
        assert_eq!(NpuAttnMode::parse("unknown"), NpuAttnMode::Auto);
    }

    #[test]
    fn v0515_wave10b_kv_q8_vs_wave10a_fallback_and_identity() {
        use crate::engine::{Engine, EngineConfig, EngineOptions};
        use crate::testkit::GgufWriter;
        use crate::weights::{Backing, LoadOptions, Verify};
        use gguf::GgmlType;

        // 2-block 2-loop (4 layers) Nanbeige Q6_K (`head_dim = 128`, `GQA = 6`, `KV8`, `ns = 2`)
        // AND 2-layer MiniCPM5 MoE (`head_dim = 128`, `GQA = 16`, GATED, `KV8` + `F16`).
        let dir =
            std::env::temp_dir().join(format!("oxe-v0515-wave10b-kvq8-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // ---- Model A: Nanbeige KV8 ----
        let nb_path = dir.join("nanbeige_w10b.gguf");
        {
            let mut w = GgufWriter {
                kv: vec![],
                n_kv: 0,
                tensors: vec![],
            };
            let a = "nanbeige";
            let (vocab, e, nh, nkvh, hd, ff, n_blocks) =
                (64u64, 512u64, 12u64, 2u64, 128u64, 512u64, 2u64);
            let (aw, kvw) = (nh * hd, nkvh * hd);
            w.str("general.architecture", a);
            w.u32("general.alignment", 32);
            for (k, v) in [
                ("block_count", n_blocks as u32),
                ("num_loops", 2),
                ("skip_loop_final_norm", 0),
                ("embedding_length", e as u32),
                ("feed_forward_length", ff as u32),
                ("attention.head_count", nh as u32),
                ("attention.head_count_kv", nkvh as u32),
                ("attention.key_length", hd as u32),
                ("attention.value_length", hd as u32),
                ("rope.dimension_count", hd as u32),
                ("context_length", 512),
                ("vocab_size", vocab as u32),
            ] {
                w.u32(&format!("{a}.{k}"), v);
            }
            w.f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-5);
            w.f32(&format!("{a}.rope.freq_base"), 10000.0);
            w.tensor("token_embd.weight", &[e, vocab], GgmlType::Q8_0, 501);
            w.tensor("output_norm.weight", &[e], GgmlType::F32, 502);
            w.tensor("output.weight", &[e, vocab], GgmlType::Q6_K, 503);
            for blk in 0..n_blocks {
                let p = |s: &str| format!("blk.{blk}.{s}");
                let s = 5100 * (blk + 1);
                w.tensor(&p("attn_norm.weight"), &[e], GgmlType::F32, s);
                w.tensor(&p("ffn_norm.weight"), &[e], GgmlType::F32, s + 5);
                w.tensor(&p("attn_q.weight"), &[e, aw], GgmlType::Q6_K, s + 1);
                w.tensor(&p("attn_k.weight"), &[e, kvw], GgmlType::Q6_K, s + 2);
                w.tensor(&p("attn_v.weight"), &[e, kvw], GgmlType::Q6_K, s + 3);
                w.tensor(&p("attn_output.weight"), &[aw, e], GgmlType::Q6_K, s + 4);
                w.tensor(&p("ffn_gate.weight"), &[e, ff], GgmlType::Q6_K, s + 6);
                w.tensor(&p("ffn_up.weight"), &[e, ff], GgmlType::Q6_K, s + 7);
                w.tensor(&p("ffn_down.weight"), &[ff, e], GgmlType::Q6_K, s + 8);
            }
            let small_d_q6 = [0x18u8, 0x10];
            for (name, _, ty, data) in &mut w.tensors {
                if name != "token_embd.weight" && *ty == GgmlType::Q6_K {
                    for blk in data.chunks_mut(210) {
                        blk[208..210].copy_from_slice(&small_d_q6);
                    }
                }
            }
            w.write(&nb_path);
        }

        let g = gguf::Gguf::open(&nb_path).unwrap();
        let desc = crate::desc::ModelDesc::from_header(&g.header).unwrap();
        let plan = Box::leak(Box::new(
            crate::plan::Plan::build(&g.header, &desc, 2, 512).unwrap(),
        ));
        let ws = Box::leak(Box::new(
            crate::weights::WeightStore::load(
                g,
                plan,
                &LoadOptions {
                    backing: Backing::Anon,
                    verify: Verify::None,
                    threads: 2,
                    ..Default::default()
                },
            )
            .unwrap(),
        ));
        let g = gguf::Gguf::open(&nb_path).unwrap();
        let pool = sched::Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let ecfg = EngineConfig {
            n_ctx: 512,
            logits: true,
            trace: false,
            profile: false,
        };
        let eopt_kv8 = EngineOptions {
            verify_lanes: 8,
            mtp: None,
            kv_type: Some(crate::engine::KvType::KV8),
        };
        let mk_nb = |caps: u32| -> Engine<'_> {
            let mut eng = Engine::with_options(plan, ws, ecfg.clone(), eopt_kv8).unwrap();
            eng.set_dual_microbatch(Some(true));
            eng.enable_npu_prefill(
                &g,
                &ws.info.model_sha256,
                Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 2, caps)),
                Config {
                    pack_threads: 2,
                    weights: WFmt::W8,
                    ..Default::default()
                },
                pool.cpus(),
            )
            .unwrap();
            eng
        };

        let toks_c1: Vec<u32> = (0..256).map(|i| ((i * 19 + 3) % 64) as u32).collect();
        let toks_c2: Vec<u32> = (0..64).map(|i| ((i * 29 + 7) % 64) as u32).collect();

        // Baseline: CPU KV8 (`OXE_NPU_ATTN=off`)
        let (tok_ref1, log_ref1, tok_ref2, log_ref2) = {
            let _g = TestNpuAttnGuard::new(NpuAttnMode::Off, None, None);
            let eng = mk_nb(oxn::CAPS_ALL);
            let t1 = eng.prefill(&pool, &toks_c1, 256).unwrap();
            let l1 = eng.logits().to_vec();
            let t2 = eng.prefill(&pool, &toks_c2, 64).unwrap();
            let l2 = eng.logits().to_vec();
            let st = eng.npu_prefill_stats().unwrap();
            assert_eq!(st.attn_identity, "off");
            assert_eq!(st.attn_calls, 0);
            assert_eq!(st.attn_kv_q8_calls, 0);
            (t1, l1, t2, l2)
        };

        // 1. Wave 10B (`CAP_ATTN_V2` set) Only mode: 100% zero-dequant `ATTN_F_KV_Q8`!
        let (w10b_l1, w10b_l2) = {
            let _g = TestNpuAttnGuard::new(NpuAttnMode::Only, None, None);
            let eng = mk_nb(oxn::CAPS_ALL);
            let t1 = eng.prefill(&pool, &toks_c1, 256).unwrap();
            let l1 = eng.logits().to_vec();
            let t2 = eng.prefill(&pool, &toks_c2, 64).unwrap();
            let l2 = eng.logits().to_vec();
            let st = eng.npu_prefill_stats().unwrap();
            assert!(st.first_error.is_none(), "{:?}", st.first_error);
            assert_eq!(st.attn_calls, 12);
            assert_eq!(
                st.attn_kv_q8_calls, 12,
                "Wave 10B KV8 must dispatch 100% of calls via ATTN_F_KV_Q8"
            );
            assert!(
                st.attn_identity.contains("-v2q8-"),
                "Wave 10B attn_identity must include -v2q8-, got {}",
                st.attn_identity
            );
            let cos1 = cosine_sim(&log_ref1, &l1);
            let cos2 = cosine_sim(&log_ref2, &l2);
            assert!(
                cos1 >= 0.9998,
                "Wave 10B Nanbeige KV_Q8 Only chunk1 vs CPU-KV8 cos={cos1:.7} < 0.9998"
            );
            assert!(
                cos2 >= 0.9998,
                "Wave 10B Nanbeige KV_Q8 Only chunk2 (p0=256) vs CPU-KV8 cos={cos2:.7} < 0.9998"
            );
            assert_eq!(t1, tok_ref1);
            assert_eq!(t2, tok_ref2);
            (l1, l2)
        };

        // 2. Wave 10B (`CAP_ATTN_V2` set) Hybrid mode: 100% `ATTN_F_KV_Q8`!
        {
            let _g = TestNpuAttnGuard::new(NpuAttnMode::Hybrid, Some(450), Some(1000));
            let eng = mk_nb(oxn::CAPS_ALL);
            let _vk = eng.test_force_vk_dual();
            let t1 = eng.prefill(&pool, &toks_c1, 256).unwrap();
            let l1 = eng.logits().to_vec();
            let t2 = eng.prefill(&pool, &toks_c2, 64).unwrap();
            let l2 = eng.logits().to_vec();
            let st = eng.npu_prefill_stats().unwrap();
            assert!(st.first_error.is_none(), "{:?}", st.first_error);
            assert_eq!(st.attn_calls, 8);
            assert_eq!(st.attn_kv_q8_calls, 8);
            let cos1 = cosine_sim(&log_ref1, &l1);
            let cos2 = cosine_sim(&log_ref2, &l2);
            assert!(
                cos1 >= 0.9998,
                "Wave 10B Nanbeige KV_Q8 Hybrid chunk1 vs CPU-KV8 cos={cos1:.7} < 0.9998"
            );
            assert!(
                cos2 >= 0.9998,
                "Wave 10B Nanbeige KV_Q8 Hybrid chunk2 vs CPU-KV8 cos={cos2:.7} < 0.9998"
            );
            assert_eq!(t1, tok_ref1);
            assert_eq!(t2, tok_ref2);
        }

        // 3. Wave 10A fallback (`CAP_ATTN` set, `!CAP_ATTN_V2`): falls back cleanly to FP16 staging!
        {
            let _g = TestNpuAttnGuard::new(NpuAttnMode::Only, None, None);
            let eng = mk_nb(oxn::CAPS_ALL & !oxn::CAP_ATTN_V2);
            let t1 = eng.prefill(&pool, &toks_c1, 256).unwrap();
            let l1 = eng.logits().to_vec();
            let t2 = eng.prefill(&pool, &toks_c2, 64).unwrap();
            let l2 = eng.logits().to_vec();
            let st = eng.npu_prefill_stats().unwrap();
            assert!(st.first_error.is_none(), "{:?}", st.first_error);
            assert_eq!(st.attn_calls, 12);
            assert_eq!(
                st.attn_kv_q8_calls, 0,
                "Wave 10A skeleton (!CAP_ATTN_V2) must NEVER send ATTN_F_KV_Q8"
            );
            assert!(
                !st.attn_identity.contains("-v2q8-"),
                "Wave 10A attn_identity must stay distinct from Wave 10B, got {}",
                st.attn_identity
            );
            assert!(cosine_sim(&log_ref1, &l1) >= 0.9995);
            assert!(cosine_sim(&log_ref2, &l2) >= 0.9995);
            // Cross-check Wave 10B KV_Q8 directly vs Wave 10A FP16-deq:
            assert!(cosine_sim(&w10b_l1, &l1) >= 0.9998);
            assert!(cosine_sim(&w10b_l2, &l2) >= 0.9998);
            assert_eq!(t1, tok_ref1);
            assert_eq!(t2, tok_ref2);
        }

        // 4. Capacity proof: `ATTN_F_KV_Q8` fits ~1.88x more KV tokens than FP16 in the same `attn_kv`!
        {
            let _g = TestNpuAttnGuard::new(NpuAttnMode::Only, None, None);
            let npu_v2 = Prefill::prepare(
                plan,
                ws,
                &g,
                &ws.info.model_sha256,
                Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 2, oxn::CAPS_ALL)),
                Config {
                    pack_threads: 2,
                    weights: WFmt::W8,
                    ..Default::default()
                },
                pool.cpus(),
            )
            .unwrap();
            let wout_ptr = match plan.layers[0].mixer {
                crate::plan::Mixer::Attention { out, .. } => ws.get(out).ptr,
                _ => unreachable!(),
            };
            // `attn_kv` for n_embd=512 is 4 MiB -> FP16 fits 4096 tok (2*2*4096*128*2 = 4 MiB),
            // while Q8_0 fits 7680 tok (2*2*align128(7680*136) = 3.98 MiB)!
            assert!(
                npu_v2
                    .attn_kv_only_staging_for(wout_ptr, 6144, 12, 2, 128, false)
                    .is_none(),
                "6144 tokens of FP16 KV must exceed 4 MiB attn_kv"
            );
            assert!(
                npu_v2
                    .attn_kv_only_staging_for(wout_ptr, 6144, 12, 2, 128, true)
                    .is_some(),
                "6144 tokens of Q8_0 KV must fit cleanly in the same 4 MiB attn_kv!"
            );
            // Wave 10A skeleton must refuse `kv_q8 = true`!
            let npu_10a = Prefill::prepare(
                plan,
                ws,
                &g,
                &ws.info.model_sha256,
                Box::new(oxn::emu::Emu::with_moe_caps(
                    8 << 20,
                    2,
                    oxn::CAPS_ALL & !oxn::CAP_ATTN_V2,
                )),
                Config {
                    pack_threads: 2,
                    weights: WFmt::W8,
                    ..Default::default()
                },
                pool.cpus(),
            )
            .unwrap();
            assert!(
                npu_10a
                    .attn_kv_only_staging_for(wout_ptr, 256, 12, 2, 128, true)
                    .is_none(),
                "Wave 10A skeleton must reject kv_q8=true staging"
            );
        }

        // ---- Model B: MiniCPM5 GATED + KV8 vs F16 ----
        let mc_path = dir.join("minicpm5_w10b.gguf");
        {
            let mut w = GgufWriter {
                kv: vec![],
                n_kv: 0,
                tensors: vec![],
            };
            let a = "minicpm5_moe";
            let (vocab, e, nh, nkvh, hd, ffe, ne, ku, nl) =
                (64u64, 512u64, 16u64, 1u64, 128u64, 256u64, 4u64, 2u64, 2u64);
            let (aw, kvw) = (nh * hd, nkvh * hd);
            w.str("general.architecture", a);
            w.u32("general.alignment", 32);
            for (k, v) in [
                ("block_count", nl as u32),
                ("embedding_length", e as u32),
                ("attention.head_count", nh as u32),
                ("attention.head_count_kv", nkvh as u32),
                ("attention.key_length", hd as u32),
                ("attention.value_length", hd as u32),
                ("rope.dimension_count", hd as u32),
                ("expert_count", ne as u32),
                ("expert_used_count", ku as u32),
                ("expert_shared_count", 1u32),
                ("expert_feed_forward_length", ffe as u32),
                ("expert_shared_feed_forward_length", ffe as u32),
                ("expert_gating_func", 2u32),
                ("context_length", 512),
                ("vocab_size", vocab as u32),
            ] {
                w.u32(&format!("{a}.{k}"), v);
            }
            w.f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-5);
            w.f32(&format!("{a}.rope.freq_base"), 10000.0);
            w.tensor("token_embd.weight", &[e, vocab], GgmlType::Q8_0, 601);
            w.tensor("output_norm.weight", &[e], GgmlType::F32, 602);
            w.tensor("output.weight", &[e, vocab], GgmlType::Q8_0, 603);
            for l in 0..nl {
                let p = |s: &str| format!("blk.{l}.{s}");
                let s = 6100 * (l + 1);
                w.tensor(&p("attn_norm.weight"), &[e], GgmlType::F32, s);
                w.tensor(&p("ffn_norm.weight"), &[e], GgmlType::F32, s + 1);
                w.tensor(&p("attn_q.weight"), &[e, aw], GgmlType::Q4_K, s + 2);
                w.tensor(&p("attn_gate.weight"), &[e, aw], GgmlType::Q4_K, s + 3);
                w.tensor(&p("attn_k.weight"), &[e, kvw], GgmlType::Q4_K, s + 4);
                w.tensor(&p("attn_v.weight"), &[e, kvw], GgmlType::Q4_K, s + 5);
                w.tensor(&p("attn_output.weight"), &[aw, e], GgmlType::Q4_K, s + 6);
                w.tensor(&p("ffn_gate_inp.weight"), &[e, ne], GgmlType::F32, s + 7);
                w.tensor(&p("exp_probs_b.bias"), &[ne], GgmlType::F32, s + 14);
                w.tensor(
                    &p("ffn_gate_exps.weight"),
                    &[e, ffe, ne],
                    GgmlType::Q4_K,
                    s + 8,
                );
                w.tensor(
                    &p("ffn_up_exps.weight"),
                    &[e, ffe, ne],
                    GgmlType::Q4_K,
                    s + 9,
                );
                w.tensor(
                    &p("ffn_down_exps.weight"),
                    &[ffe, e, ne],
                    GgmlType::Q4_K,
                    s + 10,
                );
                w.tensor(
                    &p("ffn_gate_shexp.weight"),
                    &[e, ffe],
                    GgmlType::Q4_K,
                    s + 11,
                );
                w.tensor(&p("ffn_up_shexp.weight"), &[e, ffe], GgmlType::Q4_K, s + 12);
                w.tensor(
                    &p("ffn_down_shexp.weight"),
                    &[ffe, e],
                    GgmlType::Q4_K,
                    s + 13,
                );
            }
            let small_d_q4 = [0x18u8, 0x10];
            for (name, _, ty, data) in &mut w.tensors {
                if name != "token_embd.weight" && *ty == GgmlType::Q4_K {
                    for blk in data.chunks_mut(144) {
                        blk[0..2].copy_from_slice(&small_d_q4);
                        blk[2..4].copy_from_slice(&small_d_q4);
                    }
                }
            }
            w.write(&mc_path);
        }
        let g2 = gguf::Gguf::open(&mc_path).unwrap();
        let desc2 = crate::desc::ModelDesc::from_header(&g2.header).unwrap();
        let plan2 = Box::leak(Box::new(
            crate::plan::Plan::build(&g2.header, &desc2, 2, 512).unwrap(),
        ));
        let ws2 = Box::leak(Box::new(
            crate::weights::WeightStore::load(
                g2,
                plan2,
                &LoadOptions {
                    backing: Backing::Anon,
                    verify: Verify::None,
                    threads: 2,
                    ..Default::default()
                },
            )
            .unwrap(),
        ));
        let g2 = gguf::Gguf::open(&mc_path).unwrap();
        let mk_mc = |kv_ty: crate::engine::KvType, caps: u32| -> Engine<'_> {
            let mut eng = Engine::with_options(
                plan2,
                ws2,
                ecfg.clone(),
                EngineOptions {
                    verify_lanes: 8,
                    mtp: None,
                    kv_type: Some(kv_ty),
                },
            )
            .unwrap();
            eng.set_dual_microbatch(Some(true));
            eng.enable_npu_prefill(
                &g2,
                &ws2.info.model_sha256,
                Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, caps)),
                Config {
                    pack_threads: 2,
                    weights: WFmt::W8,
                    ..Default::default()
                },
                pool.cpus(),
            )
            .unwrap();
            eng
        };

        // MiniCPM5 GATED + KV8 CPU reference
        let (mc_ref1, mc_l1, mc_ref2, mc_l2) = {
            let _g = TestNpuAttnGuard::new(NpuAttnMode::Off, None, None);
            let eng = mk_mc(crate::engine::KvType::KV8, oxn::CAPS_ALL);
            let t1 = eng.prefill(&pool, &toks_c1, 256).unwrap();
            let l1 = eng.logits().to_vec();
            let t2 = eng.prefill(&pool, &toks_c2, 64).unwrap();
            let l2 = eng.logits().to_vec();
            (t1, l1, t2, l2)
        };
        // MiniCPM5 GATED + KV8 Wave 10B Only & Hybrid
        for (mode, gpu_p) in [(NpuAttnMode::Only, None), (NpuAttnMode::Hybrid, Some(500))] {
            let _g = TestNpuAttnGuard::new(mode, gpu_p, gpu_p);
            let eng = mk_mc(crate::engine::KvType::KV8, oxn::CAPS_ALL);
            let _vk = if mode == NpuAttnMode::Hybrid {
                Some(eng.test_force_vk_dual())
            } else {
                None
            };
            let t1 = eng.prefill(&pool, &toks_c1, 256).unwrap();
            let l1 = eng.logits().to_vec();
            let t2 = eng.prefill(&pool, &toks_c2, 64).unwrap();
            let l2 = eng.logits().to_vec();
            let st = eng.npu_prefill_stats().unwrap();
            assert!(st.first_error.is_none(), "{:?}", st.first_error);
            assert_eq!(st.attn_calls, 6);
            assert_eq!(st.attn_kv_q8_calls, 6);
            let c1 = cosine_sim(&mc_l1, &l1);
            let c2 = cosine_sim(&mc_l2, &l2);
            assert!(
                c1 >= 0.9998,
                "Wave 10B MiniCPM5 GATED+KV_Q8 {mode:?} chunk1 cos={c1:.7}"
            );
            assert!(
                c2 >= 0.9998,
                "Wave 10B MiniCPM5 GATED+KV_Q8 {mode:?} chunk2 cos={c2:.7}"
            );
            assert_eq!(t1, mc_ref1);
            assert_eq!(t2, mc_ref2);
        }
        // MiniCPM5 GATED + F16 on Wave 10B must stay FP16 (`attn_kv_q8_calls == 0`)!
        {
            let _g = TestNpuAttnGuard::new(NpuAttnMode::Only, None, None);
            let eng = mk_mc(crate::engine::KvType::F16, oxn::CAPS_ALL);
            let _ = eng.prefill(&pool, &toks_c1, 256).unwrap();
            let st = eng.npu_prefill_stats().unwrap();
            assert_eq!(st.attn_calls, 4);
            assert_eq!(st.attn_kv_q8_calls, 0);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn w8a8_two_pass_k_blk_stays_within_v73_measured_range() {
        let cfg = oxn::wfmt::parse_w8a8_env(Some("2pass"));
        for (k, expected) in [
            (2048, 1024),
            (3072, 1536),
            (4096, 1024),
            (6144, 1536),
            (8192, 1024),
            (10752, 1536),
        ] {
            for swiglu in [false, true] {
                assert_eq!(
                    pick_w8a8_k_blk(k, k, cfg, 8 << 20, swiglu),
                    Some(expected),
                    "K={k}, swiglu={swiglu}"
                );
            }
        }
        // Chunk divisibility and the VTCM budget can each force a smaller block.
        assert_eq!(pick_w8a8_k_blk(3072, 768, cfg, 8 << 20, false), Some(768));
        assert_eq!(pick_w8a8_k_blk(6144, 6144, cfg, 1 << 20, true), Some(1024));
    }

    #[test]
    fn w8a8_weights_fmt_versions_only_fused_swiglu() {
        let mut cfg = oxn::wfmt::W8a8Config::safe_auto();
        for (two_pass, fwht64, base) in [
            (false, true, "w8a8-3p"),
            (false, false, "w8a8-3p-nofwht"),
            (true, true, "w8a8-2p"),
            (true, false, "w8a8-2p-nofwht"),
        ] {
            cfg.two_pass = two_pass;
            cfg.fwht64 = fwht64;
            assert_eq!(w8a8_weights_fmt(cfg, false), base);
            assert_eq!(w8a8_weights_fmt(cfg, true), format!("{base}-swiglu-v2"));
        }
    }

    #[test]
    fn v0515_wave11b_w8a8_swiglu_down_dualpipe_parity() {
        use crate::engine::{Engine, EngineConfig};
        use crate::testkit::GgufWriter;
        use crate::weights::{Backing, LoadOptions, Verify};
        use gguf::GgmlType;

        // 1. Verify Wave 11B `k_blk` selection:
        //    - 3-pass (`safe_auto`: `two_pass = false`) caps `k_blk = 512` for mathematical 24-bit
        //      HMX wrap-safety (`512 * 127 * 127 < 2^23`) even when FWHT-64 is enabled!
        let safe_auto = oxn::wfmt::W8a8Config::safe_auto();
        assert_eq!(
            pick_w8a8_k_blk(3072, 3072, safe_auto, 8 << 20, true),
            Some(512)
        );
        assert_eq!(
            pick_w8a8_k_blk(10752, 10752, safe_auto, 8 << 20, false),
            Some(512)
        );
        assert_eq!(
            pick_w8a8_k_blk(2048, 2048, safe_auto, 8 << 20, true),
            Some(512)
        );
        let nofwht = oxn::wfmt::W8a8Config {
            fwht64: false,
            two_pass: true,
            ..safe_auto
        };
        assert_eq!(
            pick_w8a8_k_blk(2048, 2048, nofwht, 8 << 20, true),
            Some(512)
        );

        let dir =
            std::env::temp_dir().join(format!("oxe-v0515-w11b-w8a8-swiglu-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("nanbeige_w11b_w8a8_swiglu.gguf");

        let mut w = GgufWriter {
            kv: vec![],
            n_kv: 0,
            tensors: vec![],
        };
        let a = "nanbeige";
        let (vocab, e, nh, nkvh, hd, ff, n_blocks) =
            (64u64, 512u64, 8u64, 2u64, 64u64, 1024u64, 2u64);
        let (aw, kvw) = (nh * hd, nkvh * hd);
        w.str("general.architecture", a);
        w.u32("general.alignment", 32);
        for (k, v) in [
            ("block_count", n_blocks as u32),
            ("num_loops", 2),
            ("skip_loop_final_norm", 0),
            ("embedding_length", e as u32),
            ("feed_forward_length", ff as u32),
            ("attention.head_count", nh as u32),
            ("attention.head_count_kv", nkvh as u32),
            ("attention.key_length", hd as u32),
            ("attention.value_length", hd as u32),
            ("rope.dimension_count", hd as u32),
            ("context_length", 256),
        ] {
            w.u32(&format!("{a}.{k}"), v);
        }
        w.f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-6);
        w.f32(&format!("{a}.rope.freq_base"), 10000.0);
        w.u32(&format!("{a}.vocab_size"), vocab as u32);
        w.tensor("token_embd.weight", &[e, vocab], GgmlType::Q8_0, 701);
        w.tensor("output_norm.weight", &[e], GgmlType::F32, 702);
        w.tensor("output.weight", &[e, vocab], GgmlType::Q6_K, 703);
        for blk in 0..n_blocks {
            let p = |s: &str| format!("blk.{blk}.{s}");
            let s = 3100 * (blk + 1);
            w.tensor(&p("attn_norm.weight"), &[e], GgmlType::F32, s);
            w.tensor(&p("ffn_norm.weight"), &[e], GgmlType::F32, s + 5);
            let ty = if blk == 0 {
                GgmlType::Q8_0
            } else {
                GgmlType::Q6_K
            };
            w.tensor(&p("attn_q.weight"), &[e, aw], ty, s + 1);
            w.tensor(&p("attn_k.weight"), &[e, kvw], ty, s + 2);
            w.tensor(&p("attn_v.weight"), &[e, kvw], ty, s + 3);
            w.tensor(&p("attn_output.weight"), &[aw, e], ty, s + 4);
            w.tensor(&p("ffn_gate.weight"), &[e, ff], ty, s + 6);
            w.tensor(&p("ffn_up.weight"), &[e, ff], ty, s + 7);
            w.tensor(&p("ffn_down.weight"), &[ff, e], ty, s + 8);
        }
        let small_d_q6 = [0x18u8, 0x10];
        let small_d_q8 = [0x00u8, 0x14];
        for (name, _, ty, data) in &mut w.tensors {
            if name == "token_embd.weight" {
                continue;
            }
            if *ty == GgmlType::Q6_K {
                for blk in data.chunks_mut(210) {
                    blk[208..210].copy_from_slice(&small_d_q6);
                }
            } else if *ty == GgmlType::Q8_0 {
                for blk in data.chunks_mut(34) {
                    blk[0..2].copy_from_slice(&small_d_q8);
                }
            }
        }
        w.write(&path);

        let opt = LoadOptions {
            backing: Backing::Anon,
            verify: Verify::None,
            threads: 2,
            ..LoadOptions::default()
        };
        let loaded = crate::load::open(&path, 2, 256, &opt).unwrap();
        let (plan, ws) = (&loaded.plan, &loaded.ws);
        let pool = sched::Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let ecfg = EngineConfig {
            n_ctx: 256,
            logits: true,
            trace: false,
            profile: false,
        };
        let toks: Vec<u32> = (0..96).map(|i| ((i * 23 + 5) % 64) as u32).collect();
        let cpu = Engine::new(plan, ws, ecfg.clone()).unwrap();
        let cpu_tok = cpu.prefill(&pool, &toks, 96).unwrap();
        let cpu_logits = cpu.logits().to_vec();

        let _attn_g = TestNpuAttnGuard::new(NpuAttnMode::Off, None, None);
        let mk_eng = |caps: u32, w8a8_cfg: oxn::wfmt::W8a8Config, dual: bool| -> Engine<'_> {
            let mut eng = Engine::new(plan, ws, ecfg.clone()).unwrap();
            eng.set_dual_microbatch(Some(dual));
            let be: Box<dyn oxn::Backend> =
                Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, caps));
            TEST_W8A8_CFG.with(|c| c.set(Some(w8a8_cfg)));
            let res = eng.enable_npu_prefill(
                &gguf::Gguf::open(&path).unwrap(),
                &ws.info.model_sha256,
                be,
                Config {
                    pack_threads: 2,
                    ..Default::default()
                },
                pool.cpus(),
            );
            TEST_W8A8_CFG.with(|c| c.set(None));
            res.unwrap();
            eng
        };

        let cos_sim = |a: &[f32], b: &[f32]| -> f64 {
            let dot: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
            let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum::<f64>().sqrt();
            dot / (na * nb).max(1e-12)
        };

        // 2. Wave 11B `OXN_W8A8=auto` + `CAP_W8A8_SWIGLU` (Single-batch AND DualPipe):
        let eng_w11b_single = mk_eng(oxn::CAPS_ALL, safe_auto, false);
        let eng_w11b_dual = mk_eng(oxn::CAPS_ALL, safe_auto, true);
        // 3. Fallback without `CAP_W8A8_SWIGLU` (unfused W8A8 GateUp -> CPU SwiGLU -> W8A8 Down):
        let eng_w10b_dual = mk_eng(oxn::CAPS_ALL & !oxn::CAP_W8A8_SWIGLU, safe_auto, true);
        // 4. Plain W8 (`OXN_W8A8=off`) for identity separation check:
        let eng_w8 = mk_eng(
            oxn::CAPS_ALL,
            oxn::wfmt::W8a8Config {
                mode: oxn::wfmt::W8a8Mode::Off,
                ..safe_auto
            },
            true,
        );

        let st_w11b_pre = eng_w11b_dual.npu_prefill_stats().unwrap();
        let st_w10b_pre = eng_w10b_dual.npu_prefill_stats().unwrap();
        let st_w8_pre = eng_w8.npu_prefill_stats().unwrap();
        assert_eq!(st_w11b_pre.weights_fmt, "w8a8-3p-swiglu-v2");
        assert_eq!(st_w10b_pre.weights_fmt, "w8a8-3p");
        assert_eq!(st_w8_pre.weights_fmt, "w8");

        let tok_s = eng_w11b_single.prefill(&pool, &toks, 96).unwrap();
        let tok_d = eng_w11b_dual.prefill(&pool, &toks, 96).unwrap();
        let tok_fb = eng_w10b_dual.prefill(&pool, &toks, 96).unwrap();

        // With OXN_WAVE18_FFN=1 this compares the async private edge to
        // the same W8A8 arithmetic with a mapped FP16 intermediate.
        let mapped = mk_eng(oxn::CAPS_ALL & !oxn::CAP_VTCM_FFN, safe_auto, true);
        assert_eq!(mapped.prefill(&pool, &toks, 96).unwrap(), tok_d);
        assert!(mapped
            .logits()
            .iter()
            .map(|x| x.to_bits())
            .eq(eng_w11b_dual.logits().iter().map(|x| x.to_bits())));

        let st_s = eng_w11b_single.npu_prefill_stats().unwrap();
        let st_d = eng_w11b_dual.npu_prefill_stats().unwrap();
        let st_fb = eng_w10b_dual.npu_prefill_stats().unwrap();
        assert_eq!(mapped.npu_prefill_stats().unwrap().vtcm_ffn_submissions, 0);
        assert_eq!(
            st_d.vtcm_ffn_submissions > 0,
            std::env::var("OXN_WAVE18_FFN").as_deref() == Ok("1")
        );
        assert!(st_s.first_error.is_none(), "{:?}", st_s.first_error);
        assert!(st_d.first_error.is_none(), "{:?}", st_d.first_error);
        assert!(st_fb.first_error.is_none(), "{:?}", st_fb.first_error);
        // Chained single-ioctl `GateUp(W8A8+SwiGLU) -> Down(W8A8)` issues strictly fewer HMX calls
        // than unfused `GateUp(W8A8) -> CPU SwiGLU -> Down(W8A8)` fallback!
        assert!(
            st_d.calls < st_fb.calls,
            "Wave 11B W8A8+SwiGLU must issue fewer calls ({}) than unfused fallback ({})",
            st_d.calls,
            st_fb.calls
        );

        let cos_s = cos_sim(eng_w11b_single.logits(), &cpu_logits);
        let cos_d = cos_sim(eng_w11b_dual.logits(), &cpu_logits);
        let cos_fb = cos_sim(eng_w10b_dual.logits(), &cpu_logits);
        assert_eq!(tok_s, cpu_tok, "W8A8+SwiGLU single top-1 mismatch vs CPU");
        assert_eq!(tok_d, cpu_tok, "W8A8+SwiGLU DualPipe top-1 mismatch vs CPU");
        assert_eq!(
            tok_fb, cpu_tok,
            "W8A8 fallback DualPipe top-1 mismatch vs CPU"
        );
        assert!(
            cos_s >= 0.999,
            "Wave 11B W8A8+SwiGLU single vs CPU cos={cos_s:.6} < 0.999"
        );
        assert!(
            cos_d >= 0.999,
            "Wave 11B W8A8+SwiGLU DualPipe vs CPU cos={cos_d:.6} < 0.999"
        );
        assert!(
            cos_fb >= 0.999,
            "Wave 11B W8A8 fallback DualPipe vs CPU cos={cos_fb:.6} < 0.999"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn v0516_wave12_w4a8_moe_prefill_wiring() {
        use crate::engine::{Engine, EngineConfig, EngineOptions, KvType};
        use crate::testkit::mini_minicpm5_mixed_model;
        use crate::weights::{Backing, LoadOptions, Verify};

        // 1. Env parser checks (`OXN_W4A8_MOE` defaults to Off so `:strict` stays 100% lossless).
        assert_eq!(
            oxn::wfmt::parse_w4a8_moe_env(None),
            oxn::wfmt::W4a8MoeMode::Off
        );
        assert_eq!(
            oxn::wfmt::parse_w4a8_moe_env(Some("0")),
            oxn::wfmt::W4a8MoeMode::Off
        );
        assert_eq!(
            oxn::wfmt::parse_w4a8_moe_env(Some("off")),
            oxn::wfmt::W4a8MoeMode::Off
        );
        assert_eq!(
            oxn::wfmt::parse_w4a8_moe_env(Some("auto")),
            oxn::wfmt::W4a8MoeMode::Auto
        );
        assert_eq!(
            oxn::wfmt::parse_w4a8_moe_env(Some("1")),
            oxn::wfmt::W4a8MoeMode::On
        );
        assert_eq!(
            oxn::wfmt::parse_w4a8_moe_env(Some("true")),
            oxn::wfmt::W4a8MoeMode::On
        );

        let dir =
            std::env::temp_dir().join(format!("oxe-v0516-w12-w4a8-moe-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("minicpm5_w12.gguf");
        mini_minicpm5_mixed_model(&path);

        let g = gguf::Gguf::open(&path).unwrap();
        let desc = crate::desc::ModelDesc::from_header(&g.header).unwrap();
        let plan = Box::leak(Box::new(
            crate::plan::Plan::build(&g.header, &desc, 2, 1024).unwrap(),
        ));
        let ws = Box::leak(Box::new(
            crate::weights::WeightStore::load(
                g,
                plan,
                &LoadOptions {
                    backing: Backing::Anon,
                    verify: Verify::None,
                    threads: 2,
                    ..Default::default()
                },
            )
            .unwrap(),
        ));
        let g = gguf::Gguf::open(&path).unwrap();
        let pool = sched::Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let ecfg = EngineConfig {
            n_ctx: 1024,
            logits: true,
            trace: false,
            profile: false,
        };
        let eopt = EngineOptions {
            verify_lanes: 1,
            mtp: None,
            kv_type: Some(KvType::KV8),
        };

        let mk_prep = |caps: u32, mode: oxn::wfmt::W4a8MoeMode| -> Prefill {
            TEST_W4A8_MOE_MODE.with(|c| c.set(Some(mode)));
            let res = Prefill::prepare(
                plan,
                ws,
                &g,
                &ws.info.model_sha256,
                Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, caps)),
                Config {
                    pack_threads: 2,
                    weights: WFmt::W8,
                    ..Default::default()
                },
                pool.cpus(),
            );
            TEST_W4A8_MOE_MODE.with(|c| c.set(None));
            res.expect("Prefill::prepare")
        };

        // 2. Default Off -> lossless Wave 11A Q4K/Q6K; On + CAPS_ALL -> W4A8; On without CAP_W4A8_MOE -> fallback.
        let prep_off = mk_prep(oxn::CAPS_ALL, oxn::wfmt::W4a8MoeMode::Off);
        let prep_on = mk_prep(oxn::CAPS_ALL, oxn::wfmt::W4a8MoeMode::On);
        let prep_nocap = mk_prep(
            oxn::CAPS_ALL & !oxn::CAP_W4A8_MOE,
            oxn::wfmt::W4a8MoeMode::On,
        );

        let meta_off = prep_off.moe_layer_meta(1).expect("MoE layer 1 (Off)");
        let meta_on = prep_on.moe_layer_meta(1).expect("MoE layer 1 (On)");
        let meta_nocap = prep_nocap.moe_layer_meta(1).expect("MoE layer 1 (NoCap)");
        assert_ne!(meta_off.gate_kind, oxn::MOE_KIND_W4A8);
        assert_eq!(meta_on.gate_kind, oxn::MOE_KIND_W4A8);
        assert_eq!(meta_on.down_kind, oxn::MOE_KIND_W4A8);
        assert!(
            meta_on.exp_w_bytes < meta_off.exp_w_bytes,
            "W4A8 expert bytes ({}) must be smaller than native Q4K/Q6K ({})",
            meta_on.exp_w_bytes,
            meta_off.exp_w_bytes
        );
        assert_eq!(meta_nocap.gate_kind, meta_off.gate_kind);
        assert_eq!(meta_nocap.down_kind, meta_off.down_kind);

        // 3. End-to-end prefill parity: CPU vs W4A8 MoE (`n = 45` single-batch with hot + cold experts).
        let cos_sim = |a: &[f32], b: &[f32]| -> f64 {
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            dot / (na.sqrt() * nb.sqrt()).max(1e-30)
        };
        let toks: Vec<u32> = (0..45u32)
            .map(|i| (i * 7 + 3) % (desc.n_vocab as u32))
            .collect();
        let eng_cpu = Engine::with_options(plan, ws, ecfg.clone(), eopt).unwrap();
        let _ = eng_cpu.prefill(&pool, &toks, 45).unwrap();
        let cpu_logits = eng_cpu.logits().to_vec();

        let mut eng_w4 = Engine::with_options(plan, ws, ecfg, eopt).unwrap();
        TEST_W4A8_MOE_MODE.with(|c| c.set(Some(oxn::wfmt::W4a8MoeMode::On)));
        eng_w4
            .enable_npu_prefill(
                &g,
                &ws.info.model_sha256,
                Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL)),
                Config {
                    pack_threads: 2,
                    weights: WFmt::W8,
                    ..Default::default()
                },
                pool.cpus(),
            )
            .unwrap();
        TEST_W4A8_MOE_MODE.with(|c| c.set(None));
        let _ = eng_w4.prefill(&pool, &toks, 45).unwrap();
        let st_w4 = eng_w4.npu_prefill_stats().unwrap();
        assert!(st_w4.first_error.is_none(), "{:?}", st_w4.first_error);
        assert!(st_w4.moe_experts > 0, "expected W4A8 MoE experts to run");

        let cos = cos_sim(eng_w4.logits(), &cpu_logits);
        assert!(
            cos >= 0.96,
            "Wave 12 W4A8 MoE end-to-end prefill vs CPU cos={cos:.6} < 0.96"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn v0517_layer_hot_cache_w4a8_host_bank_zero_repack() {
        use crate::testkit::mini_minicpm5_mixed_model;
        use crate::weights::{Backing, LoadOptions, Verify};

        // 1. Direct unit test: LayerHotCache::new + update_and_promote memcpy fast path (0 repacks).
        let n_expert = 12usize;
        let k = 64usize;
        let ff = 64usize;
        let gb = oxn::moe_matrix_bytes(oxn::MOE_KIND_W4A8, ff as u32, k as u32);
        let db = oxn::moe_matrix_bytes(oxn::MOE_KIND_W4A8, k as u32, ff as u32);
        let exp_w_bytes = 2 * gb + db;
        let slot_bytes = exp_w_bytes.div_ceil(4096) * 4096;

        let mut gate_f32 = vec![0.0f32; n_expert * ff * k];
        let mut up_f32 = vec![0.0f32; n_expert * ff * k];
        let mut down_f32 = vec![0.0f32; n_expert * k * ff];
        for e in 0..n_expert {
            for i in 0..ff * k {
                let s = ((e * 131 + i * 17) % 97) as f32 - 48.0;
                gate_f32[e * ff * k + i] = s * 0.01;
                up_f32[e * ff * k + i] = -s * 0.008;
                down_f32[e * k * ff + i] = (s + 3.0) * 0.009;
            }
        }
        let mk_wref = |buf: &[f32], rows: usize, cols: usize| WeightRef {
            projection: None,
            ptr: buf.as_ptr() as usize,
            layout: Layout::F32,
            k: cols,
            rows,
            n_expert,
            bytes: std::mem::size_of_val(buf),
        };
        let wge = mk_wref(&gate_f32, ff, k);
        let wue = mk_wref(&up_f32, ff, k);
        let wde = mk_wref(&down_f32, k, ff);

        let bank = W4a8HostBank::build_from_layer(wge, wue, wde, n_expert, exp_w_bytes);
        let (bank_slice, bank_stride, bank_ne) = bank
            .layer_by_wge(wge.ptr)
            .expect("W4a8HostBank layer present");
        assert_eq!(bank_stride, exp_w_bytes);
        assert_eq!(bank_ne, n_expert);

        let hot_slots = 4usize;
        let mut hot_mem = vec![0u8; hot_slots * slot_bytes];
        let slice = MoeHotSlice {
            slab_slot: 3,
            slab_off: 0,
            ptr: hot_mem.as_mut_ptr(),
            slots: hot_slots,
            slot_bytes,
        };
        let mut hc = LayerHotCache::new(
            vec![slice],
            n_expert,
            false,
            true,
            wge,
            wue,
            wde,
            None,
            Some(&bank),
        );
        assert_eq!(hc.w4a8_bank_hits, hot_slots as u64);
        assert_eq!(
            hc.w4a8_repacks, 0,
            "LayerHotCache::new must not repack when W4a8HostBank exists"
        );
        for e in 0..hot_slots {
            let slot_buf = &hot_mem[e * slot_bytes..e * slot_bytes + exp_w_bytes];
            let exp_buf = &bank_slice[e * exp_w_bytes..(e + 1) * exp_w_bytes];
            assert_eq!(slot_buf, exp_buf, "initial hot slot {e} bytes mismatch");
        }

        // Promote 3 hotter non-resident experts (`9, 7, 5`) and verify 0 scalar repacks + exact bytes.
        hc.update_and_promote(&[(12, 9), (9, 7), (6, 5)], wge, wue, wde, Some(&bank));
        assert_eq!(hc.w4a8_bank_hits, (hot_slots + 3) as u64);
        assert_eq!(
            hc.w4a8_repacks, 0,
            "update_and_promote must memcpy from W4a8HostBank with 0 repacks"
        );
        for e in [9usize, 7, 5] {
            let (_, off) = hc
                .routed_wslot(e)
                .expect("promoted expert must be resident");
            let off = off as usize;
            let slot_buf = &hot_mem[off..off + exp_w_bytes];
            let exp_buf = &bank_slice[e * exp_w_bytes..(e + 1) * exp_w_bytes];
            assert_eq!(slot_buf, exp_buf, "promoted expert {e} bytes mismatch");
        }

        // Without W4a8HostBank, fallback packs identically.
        let mut fb_mem = vec![0u8; hot_slots * slot_bytes];
        let fb_slice = MoeHotSlice {
            slab_slot: 4,
            slab_off: 0,
            ptr: fb_mem.as_mut_ptr(),
            slots: hot_slots,
            slot_bytes,
        };
        let hc_fb = LayerHotCache::new(
            vec![fb_slice],
            n_expert,
            false,
            true,
            wge,
            wue,
            wde,
            None,
            None,
        );
        assert_eq!(hc_fb.w4a8_bank_hits, 0);
        assert_eq!(hc_fb.w4a8_repacks, hot_slots as u64);
        for e in 0..hot_slots {
            assert_eq!(
                &fb_mem[e * slot_bytes..e * slot_bytes + exp_w_bytes],
                &bank_slice[e * exp_w_bytes..(e + 1) * exp_w_bytes],
                "fallback packed slot {e} must match host bank bit-for-bit"
            );
        }

        // 2. End-to-end Prefill::prepare ordering check: W4a8HostBank built BEFORE LayerHotCache::new.
        let dir =
            std::env::temp_dir().join(format!("oxe-v0517-hot-bank-order-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("minicpm5_v0517.gguf");
        mini_minicpm5_mixed_model(&path);

        let g = gguf::Gguf::open(&path).unwrap();
        let desc = crate::desc::ModelDesc::from_header(&g.header).unwrap();
        let plan = Box::leak(Box::new(
            crate::plan::Plan::build(&g.header, &desc, 2, 1024).unwrap(),
        ));
        let ws = Box::leak(Box::new(
            crate::weights::WeightStore::load(
                g,
                plan,
                &LoadOptions {
                    backing: Backing::Anon,
                    verify: Verify::None,
                    threads: 2,
                    ..Default::default()
                },
            )
            .unwrap(),
        ));
        let g = gguf::Gguf::open(&path).unwrap();
        let pool = sched::Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();

        // Exercise both sides of the 4 GiB reserve independently of host load.
        let prepare = |available| {
            TEST_W4A8_MOE_MODE.set(Some(oxn::wfmt::W4a8MoeMode::On));
            TEST_W4A8_BANK_AVAILABLE.set(Some(available));
            let result = Prefill::prepare(
                plan,
                ws,
                &g,
                &ws.info.model_sha256,
                Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL)),
                Config {
                    pack_threads: 2,
                    weights: WFmt::W8,
                    ..Default::default()
                },
                pool.cpus(),
            );
            TEST_W4A8_BANK_AVAILABLE.set(None);
            TEST_W4A8_MOE_MODE.set(None);
            result.expect("Prefill::prepare W4A8")
        };
        assert!(prepare(4usize << 30).w4a8_host_bank().is_none());
        let prep = prepare(5usize << 30);

        assert!(
            prep.w4a8_host_bank().is_some(),
            "W4a8HostBank must be built during Prefill::prepare"
        );
        let mut checked_layers = 0usize;
        for l in 0..plan.layers.len() {
            // SAFETY: single-threaded test with no in-flight HMX calls.
            if let Some(hc) = unsafe { prep.hot_cache_ref(l) } {
                if hc.is_w4a8 {
                    checked_layers += 1;
                    assert!(
                        hc.w4a8_bank_hits > 0,
                        "layer {l} hot cache should populate from W4a8HostBank"
                    );
                    assert_eq!(
                        hc.w4a8_repacks, 0,
                        "layer {l} hot cache must have 0 W4A8 repacks at startup"
                    );
                }
            }
        }
        assert!(
            checked_layers > 0,
            "expected at least one W4A8 MoE hot-cache layer"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn moe_160_expert_batches_match_individual_emu_calls() {
        use crate::weights::{Backing, LoadOptions, Verify};
        let path = std::env::temp_dir().join(format!("moe-160-{}.gguf", std::process::id()));
        crate::testkit::mini_minicpm5_mixed_model(&path);
        let g = gguf::Gguf::open(&path).unwrap();
        let desc = crate::desc::ModelDesc::from_header(&g.header).unwrap();
        let plan = Plan::build(&g.header, &desc, 2, 1024).unwrap();
        let ws = WeightStore::load(
            g,
            &plan,
            &LoadOptions {
                backing: Backing::Anon,
                verify: Verify::None,
                threads: 2,
                ..Default::default()
            },
        )
        .unwrap();
        std::fs::remove_file(path).unwrap();
        let lt = plan.layers[2].moe();
        let (gate, up, down) = (
            *ws.get(lt.gate_exps),
            *ws.get(lt.up_exps),
            *ws.get(lt.down_exps),
        );
        // Cycle eight real weight triples across 160 independently addressed tiles.
        let active: Vec<_> = (0..160).map(|e| (if e < 150 { 2 } else { 1 }, e)).collect();
        // Random block scales in the synthetic GGUF can overflow half outputs
        // for unit-scale activations. Keep these inputs in the finite range.
        let x: Vec<_> = (0..320 * 256)
            .map(|i| ((i % 37) as f32 - 18.0) / 1024.0)
            .collect();
        for (gk, dk, count) in [
            (oxn::MOE_KIND_W4A8, oxn::MOE_KIND_W4A8, 160),
            (oxn::MOE_KIND_Q4K_8X8, oxn::MOE_KIND_Q6K_8X8, 143),
        ] {
            let mut emu = oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL);
            let view = MoeStaging {
                x: emu.alloc(0, 4 << 20).unwrap(),
                w: emu.alloc(0, 32 << 20).unwrap(),
                y: emu.alloc(0, 4 << 20).unwrap(),
                d: emu.alloc(0, 8192).unwrap(),
                x_off: 0,
                y_off: 0,
                d_off: 0,
            }
            .full_view();
            let meta = MoeLayerMeta {
                ycol: false,
                gate_kind: gk,
                down_kind: dk,
                shexp_in_slot0: false,
                exp_w_bytes: 2 * oxn::moe_matrix_bytes(gk, 256, 256)
                    + oxn::moe_matrix_bytes(dk, 256, 256),
            };
            TEST_NPU_MOE_PCT.with(|c| c.set(Some(None)));
            let schedule = plan_moe_waves(
                512,
                256,
                256,
                &active,
                meta,
                &[view],
                None,
                false,
                4,
                512,
                false,
                1,
            )
            .unwrap();
            TEST_NPU_MOE_PCT.with(|c| c.set(None));
            assert_eq!(schedule.cpu_experts, active[count..]);
            let wave = &schedule.waves[0];
            assert_eq!(wave.descs.len(), count);
            // SAFETY: each row tile spans 16 KiB. All mapped buffers live until
            // the synchronous emulator calls and comparisons have completed.
            let len = count * 32 * 256;
            assert!(2 * len <= view.x_len && 2 * len <= view.y_len);
            for (i, d) in wave.descs.iter().enumerate() {
                assert_eq!(d.x_off as usize, i * 16384);
                assert_eq!(d.y_off, d.x_off);
                assert!(d.w_off as usize + meta.exp_w_bytes <= view.w_len);
                unsafe {
                    stage_expert_weights(
                        gate,
                        up,
                        down,
                        i % 8,
                        view.w_ptr.add(d.w_off as usize),
                        gk == oxn::MOE_KIND_W4A8,
                    );
                    assert!(pack_moe_x_tile(
                        x.as_ptr(),
                        256,
                        active[i].0 as usize,
                        0,
                        |r| 2 * i + r,
                        view.x_ptr.add(i * 16384).cast()
                    ));
                }
            }
            let run = |emu: &mut oxn::emu::Emu, args: oxn::MoeFfnArgs, ds: &[oxn::MoeDesc]| {
                let off = args.d_off as usize;
                assert!(off + std::mem::size_of_val(ds) <= view.d_len);
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        ds.as_ptr(),
                        view.d_ptr.add(off).cast(),
                        ds.len(),
                    );
                }
                emu.moe_ffn(0, &args).unwrap();
            };
            run(&mut emu, wave.args_a, &wave.descs[..wave.da]);
            run(&mut emu, wave.args_b.unwrap(), &wave.descs[wave.da..]);
            let expected =
                unsafe { std::slice::from_raw_parts(view.y_ptr.cast::<u16>(), len).to_vec() };
            assert!(expected.iter().any(|v| v & 0x7fff != 0));
            assert!(
                expected.iter().all(|v| v & 0x7c00 != 0x7c00),
                "nonfinite kind={gk} layouts={:?} {:?} first={:?}",
                gate.layout,
                down.layout,
                expected.iter().position(|v| v & 0x7c00 == 0x7c00)
            );
            unsafe {
                view.y_ptr.write_bytes(0xff, 2 * len);
            }
            for d in &wave.descs {
                run(
                    &mut emu,
                    oxn::MoeFfnArgs {
                        experts: 1,
                        ..wave.args_a
                    },
                    std::slice::from_ref(d),
                );
            }
            assert_eq!(expected, unsafe {
                std::slice::from_raw_parts(view.y_ptr.cast::<u16>(), len)
            });
        }
    }

    #[test]
    fn npu_moe_pct_defaults_and_env_override() {
        for (kind, default) in [
            (oxn::MOE_KIND_W4A8, 100),
            (oxn::MOE_KIND_Q4K_8X8, 92),
            (oxn::MOE_KIND_Q6K_8X8, 92),
            (oxn::MOE_KIND_Q5K_8X8, 70),
        ] {
            assert_eq!(resolve_npu_moe_pct(None, kind), default);
            assert_eq!(resolve_npu_moe_pct(Some("bad"), kind), default);
            assert_eq!(resolve_npu_moe_pct(Some(" 60 "), kind), 60);
            assert_eq!(resolve_npu_moe_pct(Some("0"), kind), 1);
            assert_eq!(resolve_npu_moe_pct(Some("200"), kind), 100);
        }
        let k = 2048usize;
        let ff = 512usize;
        let n = 1024usize;
        // 64 experts sorted descending: 48 experts >= 8 tokens (total 1920 pairs) + 16 tiny
        // experts with 2..7 tokens (total 72 pairs) -> 1992 total pairs.
        let mut active_ex: Vec<(u32, u32)> = Vec::with_capacity(64);
        for e in 0..48u32 {
            let cnt = 64 - (e / 2) * 2; // 64 down to 18 tokens
            active_ex.push((cnt, e));
        }
        for e in 48..64u32 {
            let cnt = 7 - ((e - 48) % 6); // 7 down to 2 tokens (< 8!)
            active_ex.push((cnt, e));
        }
        active_ex.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let total_pairs: usize = active_ex.iter().map(|&(c, _)| c as usize).sum();

        let q4k_exp_w = 2 * oxn::moe_matrix_bytes(oxn::MOE_KIND_Q4K_8X8, ff as u32, k as u32)
            + oxn::moe_matrix_bytes(oxn::MOE_KIND_Q4K_8X8, k as u32, ff as u32);
        let w4_exp_w = 2 * oxn::moe_matrix_bytes(oxn::MOE_KIND_W4A8, ff as u32, k as u32)
            + oxn::moe_matrix_bytes(oxn::MOE_KIND_W4A8, k as u32, ff as u32);

        let meta_q4k = MoeLayerMeta {
            ycol: false,
            gate_kind: oxn::MOE_KIND_Q4K_8X8,
            down_kind: oxn::MOE_KIND_Q4K_8X8,
            exp_w_bytes: q4k_exp_w,
            shexp_in_slot0: false,
        };
        let meta_w4 = MoeLayerMeta {
            ycol: false,
            gate_kind: oxn::MOE_KIND_W4A8,
            down_kind: oxn::MOE_KIND_W4A8,
            exp_w_bytes: w4_exp_w,
            shexp_in_slot0: false,
        };
        let views = [
            MoeStagingView {
                x_slot: 1,
                x_base: 0,
                x_len: 16 << 20,
                x_ptr: std::ptr::null_mut(),
                y_slot: 2,
                y_base: 0,
                y_len: 16 << 20,
                y_ptr: std::ptr::null_mut(),
                w_slot: 3,
                w_base: 0,
                w_len: 32 << 20,
                w_ptr: std::ptr::null_mut(),
                d_slot: 4,
                d_base: 0,
                d_len: 1 << 20,
                d_ptr: std::ptr::null_mut(),
            },
            MoeStagingView {
                x_slot: 1,
                x_base: 16 << 20,
                x_len: 16 << 20,
                x_ptr: std::ptr::null_mut(),
                y_slot: 2,
                y_base: 16 << 20,
                y_len: 16 << 20,
                y_ptr: std::ptr::null_mut(),
                w_slot: 3,
                w_base: 32 << 20,
                w_len: 32 << 20,
                w_ptr: std::ptr::null_mut(),
                d_slot: 4,
                d_base: 1 << 20,
                d_len: 1 << 20,
                d_ptr: std::ptr::null_mut(),
            },
        ];

        let hmx_pairs = |p: &MoeMultiWavePlan| -> usize {
            let cpu_p: usize = p.cpu_experts.iter().map(|&(c, _)| c as usize).sum();
            total_pairs - cpu_p
        };

        TEST_NPU_MOE_PCT.with(|c| c.set(Some(None)));
        let plan_q4k = plan_moe_waves_with_window(
            n, k, ff, &active_ex, meta_q4k, &views, None, None, true, None, 8, n, true, 16,
        )
        .expect("Q4_K wave plan");
        let plan_w4 = plan_moe_waves_with_window(
            n, k, ff, &active_ex, meta_w4, &views, None, None, true, None, 8, n, true, 16,
        )
        .expect("W4A8 wave plan");
        // Explicit override (50%): W4A8 respects it.
        TEST_NPU_MOE_PCT.with(|c| c.set(Some(Some(50))));
        let plan_w4_50 = plan_moe_waves_with_window(
            n, k, ff, &active_ex, meta_w4, &views, None, None, true, None, 8, n, true, 16,
        )
        .expect("W4A8 50% override wave plan");
        TEST_NPU_MOE_PCT.with(|c| c.set(Some(Some(100))));
        let plan_w4_100 = plan_moe_waves_with_window(
            n, k, ff, &active_ex, meta_w4, &views, None, None, true, None, 8, n, true, 16,
        )
        .expect("W4A8 100% override wave plan");
        TEST_NPU_MOE_PCT.with(|c| c.set(None));

        let q4k_pct = 100.0 * hmx_pairs(&plan_q4k) as f64 / total_pairs as f64;
        let w4_pct = 100.0 * hmx_pairs(&plan_w4) as f64 / total_pairs as f64;
        let w4_50_pct = 100.0 * hmx_pairs(&plan_w4_50) as f64 / total_pairs as f64;

        assert!(
            (91.9..=94.0).contains(&q4k_pct),
            "Q4_K default pct should be ~92%, got {q4k_pct:.1}%"
        );
        assert_eq!(w4_pct, 100.0);
        assert!(
            (49.0..=55.0).contains(&w4_50_pct),
            "W4A8 explicit 50% override should be respected, got {w4_50_pct:.1}%"
        );
        assert!(plan_w4_100.cpu_experts.is_empty());
    }

    #[test]
    #[expect(clippy::assertions_on_constants)]
    fn v0518_max_prefill_rows_4096_ua_2048_and_coalesced_xyd_128_tiles() {
        use crate::engine::Engine;

        assert_eq!(MAX_PREFILL_ROWS, 4096);
        assert_eq!(HOT_TIER_PD_CAP, 3456 << 20);
        assert!(HOT_TIER_PD_CAP < MAX_PD_BYTES);

        // 1. Coalesced `MoeStaging` with `xyd = 64 MiB` yields `y_half = 16 MiB = 128` R-tiles/wave
        //    for `k = 2048` (`r_tile_bytes = 128 KiB`), halving wave shatter vs 32 MiB `xyd`!
        let mut backing_xyd = vec![0u8; 64 << 20];
        let mut backing_w = vec![0u8; 32 << 20];
        let xyd_buf = oxn::Buf {
            session: 0,
            slot: 10,
            ptr: backing_xyd.as_mut_ptr(),
            len: backing_xyd.len(),
        };
        let w_buf = oxn::Buf {
            session: 0,
            slot: 11,
            ptr: backing_w.as_mut_ptr(),
            len: backing_w.len(),
        };
        let stg = MoeStaging::coalesced_xyd(w_buf, xyd_buf).expect("coalesced 64 MiB xyd");
        let h0 = stg.half_view(0);
        let h1 = stg.half_view(1);
        let r_tile_bytes = (2048 / 32) * 2048; // 128 KiB
        assert_eq!(h0.y_len, 16 << 20, "y_half must be exact 16 MiB");
        assert_eq!(h1.y_len, 16 << 20, "y_half(1) must be exact 16 MiB");
        assert_eq!(h0.y_len / r_tile_bytes, 128, "must fit 128 R-tiles/wave");
        assert!(
            h0.x_len >= 2048 * 2048 * 2,
            "x_half ({}) must fit 2048-token gather_rows FP16 X (8 MiB)",
            h0.x_len
        );

        // 2. With `MAX_PREFILL_ROWS = 4096` and `act_bytes = 32 MiB`, `compute_dual_na` allows
        //    `uA = 2048, uB = 2048` at `n = 4096` and `uA = 1152, uB = 896` at `n = 2048`!
        let mut dummy_pref = make_minimal_prefill_for_dual_test(32 << 20, 64 << 20);
        dummy_pref.attn_supported = true;
        dummy_pref.attn_mode = NpuAttnMode::Auto;
        dummy_pref.attn_kv_bufs = vec![Some(oxn::Buf {
            session: 0,
            slot: 9,
            ptr: std::ptr::null_mut(),
            len: 16 << 20,
        })];
        assert!(dummy_pref.attn_enabled());
        assert_eq!(
            Engine::compute_dual_na_for_test("minicpm5_moe", 2048, 0, true, Some(&dummy_pref)),
            1152
        );
        assert_eq!(
            Engine::compute_dual_na_for_test("minicpm5_moe", 4096, 0, true, Some(&dummy_pref)),
            2048
        );
        assert_eq!(
            Engine::compute_dual_na_for_test("minicpm5_moe", 4096, 2048, true, Some(&dummy_pref)),
            2048
        );
    }

    #[test]
    fn auto_stream_only_for_measured_prefill_sizes() {
        for sessions in [1, 3, 4] {
            assert!(!auto_prefill_stream("minicpm5_moe", 1024, sessions, false));
            assert!(auto_prefill_stream("minicpm5_moe", 2048, sessions, false));
            assert!(auto_prefill_stream("minicpm5_moe", 256, sessions, true));
        }
        for tokens in [1, 16, 255, 3073, 4061] {
            assert!(!auto_prefill_stream("minicpm5_moe", tokens, 1, true));
        }
        for tokens in [256, 983, 1024, 1066, 2047, 2048, 2129, 3072] {
            assert!(auto_prefill_stream("minicpm5_moe", tokens, 1, true));
        }
        assert!(!auto_prefill_stream("nanbeige", 2414, 3, true));
        assert!(!auto_prefill_stream("other", 2048, 3, true));
        assert!(auto_prefill_stream("minicpm5_moe", 4096, 3, true));
        assert!(!auto_prefill_stream("minicpm5_moe", 4097, 3, true));
    }

    fn make_minimal_prefill_for_dual_test(act_bytes: usize, out_bytes: usize) -> Prefill {
        let be = oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL);
        let pd_usage = Arc::new(PdUsage::new(1));
        let bbe = Box::new(BoundedBackend {
            inner: Box::new(be),
            usage: Arc::clone(&pd_usage),
            #[cfg(feature = "npu-device")]
            guarded_dma: false,
        });
        let ctx = Arc::new(
            NpuCtx::new(
                bbe,
                NpuConfig {
                    budget_bytes: 256 << 20,
                    kc_max: 0,
                    ycol: true,
                    pack_threads: 1,
                    cpu_rows_pct: 0,
                    weights: WFmt::W8,
                    max_blob_bytes: 64 << 20,
                    audit: false,
                    act_bytes,
                    out_bytes,
                },
            )
            .unwrap(),
        );
        with_test_worker(ctx, pd_usage, None)
    }

    pub(super) fn with_test_worker(
        ctx: Arc<NpuCtx>,
        pd_usage: Arc<PdUsage>,
        store: Option<Buf>,
    ) -> Prefill {
        let act_bytes = ctx.act_bytes();
        let out_bytes = ctx.out_bytes();
        let cmd_bufs = Arc::new(vec![store]);
        let (async_slot, async_cv, async_thread) = Prefill::spawn_async_worker(
            Arc::clone(&ctx),
            Arc::clone(&pd_usage),
            Arc::clone(&cmd_bufs),
            8 << 20,
            None,
        );
        Prefill {
            cfg: Config {
                act_bytes,
                out_bytes,
                ..Default::default()
            },
            ctx,
            pd_usage,
            vtcm_bytes: 8 << 20,
            cmd_bufs,
            resident_moe: false,
            unsplit_moe: false,
            early_stream: false,
            copy_verify: false,
            fully_resident_w4a8_moe: false,
            minicpm5_w4a8: false,
            triple_moe: false,
            attn_supported: false,
            attn_v2_supported: false,
            attn_mode: NpuAttnMode::Off,
            attn_hybrid_gpu_permille: None,
            attn_hybrid_ua_gpu_permille: None,
            attn_hybrid_cpu_permille: None,
            attn_kv_bufs: Vec::new(),
            attn_calls: AtomicU64::new(0),
            attn_kv_q8_calls: AtomicU64::new(0),
            linears: HashMap::new(),
            fused_linears: HashMap::new(),
            lm_head_ptr: None,
            cpu_f32: None,
            moe: Vec::new(),
            placement: Placement::Even(1),
            moe_slab_supported: false,
            moe_gather_rows_supported: false,
            swiglu_supported: false,
            moe_layers: Vec::new(),
            w4a8_host_bank: None,
            hot_caches: Vec::new(),
            layer_windows: Vec::new(),
            dense_q6k_staging: Vec::new(),
            dense_q6k_layers: HashMap::new(),
            dense_q6k_err: AtomicBool::new(false),
            w8a8_active: false,
            verify_scratch: UnsafeCell::new(VerifyScratch::default()),
            batch_cpu_qkv: std::env::var("OXE_BATCH_CPU_QKV").as_deref() == Ok("1"),
            verify_tiles: std::env::var("OXE_NPU_VERIFY_TILES").as_deref() == Ok("1"),
            pack_slots: [
                UnsafeCell::new(PackSlot::default()),
                UnsafeCell::new(PackSlot::default()),
            ],
            pack_errs: [AtomicBool::new(false), AtomicBool::new(false)],
            pack_tile_ctr: [
                sched::Padded(AtomicUsize::new(0)),
                sched::Padded(AtomicUsize::new(0)),
            ],
            unpack_slot: UnsafeCell::new(UnpackSlot::default()),
            unpack_err: AtomicBool::new(false),
            unpack_tile_ctr: sched::Padded(AtomicUsize::new(0)),
            in_flight_meta: UnsafeCell::new(InFlightMeta::default()),
            async_slot,
            async_cv,
            async_thread: Some(async_thread),
            failed: AtomicBool::new(false),
            calls: AtomicU64::new(0),
            rows: AtomicU64::new(0),
            gemm_flops: AtomicU64::new(0),
            moe_calls: AtomicU64::new(0),
            moe_experts: AtomicU64::new(0),
            moe_cpu_retries: AtomicU64::new(0),
            moe_zero_copy_experts: AtomicU64::new(0),
            batch_calls: AtomicU64::new(0),
            verify_calls: AtomicU64::new(0),
            shared_active: AtomicBool::new(false),
            experts_during_shared: AtomicU64::new(0),
            inner: Mutex::new(Inner {
                output: Vec::new(),
                audit: HashMap::new(),
                stats: Stats::default(),
            }),
        }
    }

    #[test]
    fn finite_prescan_detects_both_signs_and_tails() {
        let mut data = [0xfbffu16; 71];
        // SAFETY: the scan always reads exactly this array.
        unsafe {
            assert!(check_moe_y_u16_finite(data.as_ptr(), data.len()));
            for i in 0..data.len() {
                for bad in [0x7c00, 0xfc00, 0x7c01, 0xffff] {
                    data[i] = bad;
                    assert!(!check_moe_y_u16_finite(data.as_ptr(), data.len()));
                }
                data[i] = 0x7bff;
            }
        }
    }

    #[test]
    fn ycol_weighted_unpack_handles_short_final_descriptor() {
        let k = 128;
        let rows = MAX_R_PER_DESC + 3;
        let row: Vec<u16> = (0..rows * k * 32)
            .map(|i| ((i * 71) % 0x7400) as u16)
            .collect();
        let mut col = vec![0; row.len()];
        for start in (0..rows).step_by(MAX_R_PER_DESC) {
            let count = (rows - start).min(MAX_R_PER_DESC);
            for r in 0..count {
                for c in 0..k / 32 {
                    let i = ((start + r) * (k / 32) + c) * 1024;
                    let j = (start * (k / 32) + c * count + r) * 1024;
                    col[j..j + 1024].copy_from_slice(&row[i..i + 1024]);
                }
            }
        }
        for m in 0..rows * 32 {
            let mut a = vec![1.; k];
            let mut b = a.clone();
            // SAFETY: both layouts cover all rows and each accumulator spans k floats.
            unsafe {
                assert!(unpack_moe_y_row_weighted(
                    row.as_ptr(),
                    k,
                    m,
                    0,
                    0.37,
                    false,
                    a.as_mut_ptr()
                ));
                assert!(unpack_moe_y_row_weighted(
                    col.as_ptr(),
                    k,
                    m,
                    rows,
                    0.37,
                    false,
                    b.as_mut_ptr()
                ));
            }
            assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));
        }
    }

    #[test]
    fn glue_layout_bits() {
        let k = 2048;
        let x: Vec<_> = (0..31 * k)
            .map(|i| ((i * 131 % 1009) as f32 - 504.) / 101.)
            .collect();
        let mut y = vec![0xffff; 32 * k];
        let mut row = vec![0xffff; k];
        let mut acc = vec![0.; k];
        // SAFETY: all 31 input rows are present and output covers a complete padded tile.
        unsafe {
            assert!(pack_moe_x_tile(
                x.as_ptr(),
                k,
                31,
                0,
                |i| 30 - i,
                y.as_mut_ptr()
            ));
            for i in 0..32 {
                if i < 31 {
                    assert!(pack_moe_x_rowmajor_row(
                        x.as_ptr().add((30 - i) * k),
                        k,
                        row.as_mut_ptr()
                    ));
                } else {
                    row.fill(0);
                }
                let w = 0.371257;
                acc.fill(-0.63);
                assert!(unpack_moe_y_row_weighted(
                    y.as_ptr(),
                    k,
                    i,
                    0,
                    w,
                    false,
                    acc.as_mut_ptr()
                ));
                for c in 0..k {
                    let h = if i < 31 {
                        oxn::tiles::f32_to_half(x[(30 - i) * k + c])
                    } else {
                        0
                    };
                    assert_eq!(row[c], h);
                    assert_eq!(y[c / 32 * 1024 + i / 2 * 64 + 2 * (c % 32) + i % 2], h);
                    assert_eq!(
                        acc[c].to_bits(),
                        (-0.63 + oxn::tiles::half_to_f32(h) * w).to_bits()
                    );
                }
            }
            assert!(!pack_moe_x_rowmajor_row(
                [1e9; 16].as_ptr(),
                16,
                row.as_mut_ptr()
            ));
        }
    }

    #[test]
    fn v0518_fused_moe_unpack_bit_exact_vs_two_pass_and_fault_safe() {
        // Verify 100% 0-ULP bit-exact parity of `unpack_moe_y_row_weighted` (fused 1-pass exact
        // `j = 0..ku` order + `shexp` + `x1`) vs legacy 2-pass `unpack_moe_y_tile` -> `dn`/`sdn`
        // -> `pf_moe_sum_residual_range` across both gated and ungated `shexp` and mixed HMX+CPU!
        let (n, de, ku, ne) = (37usize, 256usize, 4usize, 8usize);
        let nkt = de / 32;

        // Deterministic routing + weights + residual x1 + CPU fallback dn + shexp.
        let mut ids = vec![0usize; n * ku];
        let mut w = vec![0.0f32; n * ku];
        let mut sg = vec![0.0f32; n];
        let mut x1 = vec![0.0f32; n * de];
        for t in 0..n {
            sg[t] = 0.25 + 0.03 * ((t * 7) % 19) as f32;
            for j in 0..ku {
                ids[t * ku + j] = (t * 3 + j * 2 + 1) % ne;
                w[t * ku + j] = 0.1 + 0.07 * ((t + j * 5) % 11) as f32;
            }
            for c in 0..de {
                let s = ((t * 31 + c * 17) % 97) as f32 * 0.013 - 0.6;
                x1[t * de + c] = s;
            }
        }
        // Build expert row lists `off` / `order` / `order_pos`.
        let mut off = vec![0usize; ne + 1];
        for &e in &ids {
            off[e + 1] += 1;
        }
        for e in 0..ne {
            off[e + 1] += off[e];
        }
        let mut fill = off[..ne].to_vec();
        let mut order = vec![0usize; n * ku];
        let mut order_pos = vec![0usize; n * ku];
        for (si, &e) in ids.iter().enumerate() {
            let p = fill[e];
            order[p] = si;
            order_pos[si] = p - off[e];
            fill[e] = p + 1;
        }

        // Pack synthetic HMX FP16 tiled outputs for experts `0..6` (HMX) + `shexp`, leaving
        // experts `6..8` as CPU-computed `dn` rows.
        let pack_hmx_y = |np: usize, seed: usize| -> Vec<u16> {
            let r_e = np.div_ceil(32);
            let mut y = vec![0u16; r_e * nkt * 1024];
            for m in 0..np {
                let rt = m >> 5;
                let p = (m & 31) >> 1;
                let odd = m & 1;
                for kt in 0..nkt {
                    for kk in 0..32 {
                        let c = kt * 32 + kk;
                        let val = (((seed * 131 + m * 29 + c * 7) % 251) as f32 - 125.0) * 0.017;
                        let h = oxn::tiles::f32_to_half(val);
                        y[rt * nkt * 1024 + kt * 1024 + p * 64 + 2 * kk + odd] = h;
                    }
                }
            }
            y
        };
        let mut exp_y: Vec<Option<Vec<u16>>> = vec![None; ne];
        for e in 0..6 {
            let np = off[e + 1] - off[e];
            if np > 0 {
                exp_y[e] = Some(pack_hmx_y(np, e + 10));
            }
        }
        let shexp_y = pack_hmx_y(n, 999);

        // Pre-fill CPU experts `6..8` into `dn_ref` & `dn_fused`.
        let mut dn_ref = vec![0.0f32; n * ku * de];
        for t in 0..n {
            for j in 0..ku {
                if ids[t * ku + j] >= 6 {
                    for c in 0..de {
                        dn_ref[(t * ku + j) * de + c] =
                            (((t * 19 + j * 41 + c * 3) % 83) as f32 - 41.0) * 0.021;
                    }
                }
            }
        }
        let dn_fused = dn_ref.clone();

        // Reference 2-pass: `unpack_moe_y_tile` into `dn_ref` + `sdn_ref`, then `sum_residual`.
        let mut sdn_ref = vec![0.0f32; n * de];
        let dn_ref_ptr = dn_ref.as_mut_ptr();
        let sdn_ref_ptr = sdn_ref.as_mut_ptr();
        for e in 0..6 {
            if let Some(y) = &exp_y[e] {
                let list = &order[off[e]..off[e + 1]];
                let np = list.len();
                for rt in 0..np.div_ceil(32) {
                    let ok = unsafe {
                        unpack_moe_y_tile(y.as_ptr(), de, np, rt, |m| dn_ref_ptr.add(list[m] * de))
                    };
                    assert!(ok);
                }
            }
        }
        for rt in 0..n.div_ceil(32) {
            let ok = unsafe {
                unpack_moe_y_tile(shexp_y.as_ptr(), de, n, rt, |m| sdn_ref_ptr.add(m * de))
            };
            assert!(ok);
        }

        for has_shexp_gate in [false, true] {
            let mut x_ref = vec![0.0f32; n * de];
            for t in 0..n {
                for c in 0..de {
                    let mut m = dn_ref[(t * ku) * de + c] * w[t * ku];
                    for j in 1..ku {
                        m += dn_ref[(t * ku + j) * de + c] * w[t * ku + j];
                    }
                    let s = if has_shexp_gate {
                        sdn_ref[t * de + c] * sg[t]
                    } else {
                        sdn_ref[t * de + c]
                    };
                    x_ref[t * de + c] = m + s + x1[t * de + c];
                }
            }

            // Fused 1-pass (zero writes to `dn_fused` / `sdn`!):
            let mut x_fused = vec![0.0f32; n * de];
            let mut acc = vec![0.0f32; de];
            for t in 0..n {
                for j in 0..ku {
                    let e = ids[t * ku + j];
                    let wj = w[t * ku + j];
                    if let Some(y) = &exp_y[e] {
                        let m = order_pos[t * ku + j];
                        let ok = unsafe {
                            unpack_moe_y_row_weighted(
                                y.as_ptr(),
                                de,
                                m,
                                0,
                                wj,
                                j == 0,
                                acc.as_mut_ptr(),
                            )
                        };
                        assert!(ok);
                    } else {
                        let row = &dn_fused[(t * ku + j) * de..(t * ku + j + 1) * de];
                        if j == 0 {
                            for c in 0..de {
                                acc[c] = row[c] * wj;
                            }
                        } else {
                            for c in 0..de {
                                acc[c] += row[c] * wj;
                            }
                        }
                    }
                }
                let sw = if has_shexp_gate { sg[t] } else { 1.0f32 };
                let ok = unsafe {
                    unpack_moe_y_row_weighted(
                        shexp_y.as_ptr(),
                        de,
                        t,
                        0,
                        sw,
                        false,
                        acc.as_mut_ptr(),
                    )
                };
                assert!(ok);
                for c in 0..de {
                    x_fused[t * de + c] = acc[c] + x1[t * de + c];
                }
            }

            for i in 0..(n * de) {
                assert_eq!(
                    x_fused[i].to_bits(),
                    x_ref[i].to_bits(),
                    "fused unpack mismatch at idx={i} (gated={has_shexp_gate}): fused={} ref={}",
                    x_fused[i],
                    x_ref[i]
                );
            }
        }

        // Fault detection check: `check_moe_y_u16_finite` and `unpack_moe_y_row_weighted` catch NaN/Inf.
        // Note: in HMX Y layout `[p][2*kk + odd]`, index 17 belongs to odd row `m = 1` and index 16 to even row `m = 0`.
        assert!(unsafe { check_moe_y_u16_finite(shexp_y.as_ptr(), shexp_y.len()) });
        let mut bad_y = shexp_y.clone();
        bad_y[17] = 0x7e00; // FP16 NaN in row m = 1
        assert!(!unsafe { check_moe_y_u16_finite(bad_y.as_ptr(), bad_y.len()) });
        let mut tmp_acc = vec![0.0f32; de];
        assert!(unsafe {
            unpack_moe_y_row_weighted(bad_y.as_ptr(), de, 0, 0, 1.0, true, tmp_acc.as_mut_ptr())
        });
        assert!(!unsafe {
            unpack_moe_y_row_weighted(bad_y.as_ptr(), de, 1, 0, 1.0, true, tmp_acc.as_mut_ptr())
        });
        bad_y[16] = 0x7c00; // FP16 +Inf in row m = 0
        assert!(!unsafe {
            unpack_moe_y_row_weighted(bad_y.as_ptr(), de, 0, 0, 1.0, true, tmp_acc.as_mut_ptr())
        });
    }

    #[test]
    fn v0518_multi_pd_ns2_w4a8_resident_hot_tier_lease_and_host_bank_skip() {
        use crate::engine::{Engine, EngineConfig};
        use crate::testkit::mini_minicpm5_mixed_model;
        use crate::weights::{Backing, LoadOptions, Verify};

        // 1. Verify `(2, 128M)` and `(2, 64M)` slab fallback plans exist and never regress Strict!
        let plan_strict = default_device_session_slab_plan(
            true,
            480 << 20,
            6500 << 20,
            oxn::wfmt::W4a8MoeMode::Off,
            Some(24 << 30),
        );
        assert_eq!(plan_strict[0], (1, 128 << 20));
        assert!(plan_strict.contains(&(2, 128 << 20)));
        assert!(plan_strict.contains(&(2, 64 << 20)));

        let plan_w4a8_3pd = default_device_session_slab_plan(
            true,
            480 << 20,
            6400 << 20,
            oxn::wfmt::W4a8MoeMode::Auto,
            Some(24 << 30),
        );
        assert_eq!(
            plan_w4a8_3pd[0],
            (3, 128 << 20),
            "W4A8 auto with MiniCPM5-sized 6.4 GiB experts + >=12 GiB headroom must prefer (3, 128M) first"
        );
        assert_eq!(
            plan_w4a8_3pd[1],
            (3, 64 << 20),
            "W4A8 3-PD must step down to (3, 64M) before falling back to 2-PD"
        );
        assert_eq!(
            plan_w4a8_3pd[2],
            (2, 128 << 20),
            "W4A8 3-PD must fall back cleanly through (2, 128M)"
        );

        let plan_w4a8_2pd = default_device_session_slab_plan(
            true,
            480 << 20,
            5000 << 20,
            oxn::wfmt::W4a8MoeMode::Auto,
            Some(24 << 30),
        );
        assert_eq!(
            plan_w4a8_2pd[0],
            (2, 128 << 20),
            "W4A8 auto with 5.0 GiB experts fitting in 2 PDs must prefer (2, 128M) first"
        );
        assert_eq!(
            plan_w4a8_2pd[1],
            (2, 64 << 20),
            "W4A8 2-PD must step down to (2, 64M) before falling back"
        );

        let plan_dense = default_device_session_slab_plan(
            false,
            2500 << 20,
            0,
            oxn::wfmt::W4a8MoeMode::Off,
            Some(16 << 30),
        );
        assert_eq!(plan_dense[0], (2, 128 << 20));
        assert_eq!(plan_dense[1], (2, 64 << 20));

        // 2. End-to-end 2-PD (`ns = 2`) W4A8 MoE prepare + DualPipe prefill + RAII lease test!
        let dir = std::env::temp_dir().join(format!(
            "oxe-v0518-multi-pd-ns2-w4a8-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("minicpm5_2pd_w4a8.gguf");
        mini_minicpm5_mixed_model(&path);
        let opt = LoadOptions {
            cache_dir: Some(dir.clone()),
            backing: Backing::Anon,
            verify: Verify::None,
            threads: 2,
            ..Default::default()
        };
        let loaded = crate::load::open(&path, 2, 512, &opt).unwrap();
        let (plan, ws) = (&loaded.plan, &loaded.ws);
        let g = gguf::Gguf::open(&path).unwrap();
        let pool = sched::Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();

        // Direct `Prefill::prepare` on `ns = 2` with `W4a8MoeMode::Auto`:
        TEST_W4A8_MOE_MODE.with(|c| c.set(Some(oxn::wfmt::W4a8MoeMode::Auto)));
        let prep2 = Prefill::prepare(
            plan,
            ws,
            &g,
            &ws.info.model_sha256,
            Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 2, oxn::CAPS_ALL)),
            Config {
                pack_threads: 2,
                ..Default::default()
            },
            pool.cpus(),
        );
        TEST_W4A8_MOE_MODE.with(|c| c.set(None));
        let prep2 = prep2.expect("2-PD W4A8 Prefill::prepare must succeed");
        assert!(prep2.moe_enabled(), "moe_hw_ok must allow ns == 2");
        assert!(
            prep2.moe_w4a8_active(),
            "W4A8 MoE must be active on ns == 2"
        );
        // Verify all MoE layers got per-session staging + hot caches on their assigned session,
        // AND `W4a8HostBank` was skipped because >=95% of experts fit directly in 2-PD rpcmem!
        let mut sessions_seen = HashSet::new();
        for (il, l) in plan.layers.iter().enumerate() {
            if matches!(l.ffn, Ffn::Moe(_)) {
                let s = prep2.moe_session_for_layer(il);
                sessions_seen.insert(s);
                let stg = prep2
                    .moe_staging_for_layer(il)
                    .expect("per-session MoeStaging must exist for MoE layer");
                assert_eq!(stg.x.session as usize, s);
                assert!(
                    unsafe { prep2.hot_cache_ref(il) }.is_some(),
                    "layer {il} must have per-session LayerHotCache"
                );
            }
        }
        assert!(
            !sessions_seen.is_empty(),
            "expected at least one MoE session"
        );
        assert!(
            prep2.w4a8_host_bank().is_none(),
            "redundant W4a8HostBank must be skipped when >=95% of W4A8 experts reside in 2-PD rpcmem"
        );
        drop(prep2);

        // End-to-end Engine DualPipe prefill on 2-PD (`ns = 2`) W4A8 vs CPU reference!
        let ecfg = EngineConfig {
            n_ctx: 512,
            logits: true,
            trace: false,
            profile: false,
        };
        let toks: Vec<u32> = (0..256).map(|i| ((i * 19 + 5) % 64) as u32).collect();
        let cpu = Engine::new(plan, ws, ecfg.clone()).unwrap();
        let mut cpu_hid = Vec::new();
        let cpu_tok = cpu
            .prefill_ext(&pool, &toks, 256, Some(&mut cpu_hid))
            .unwrap();
        let cpu_logits = cpu.logits().to_vec();

        let mut eng2 = Engine::new(plan, ws, ecfg.clone()).unwrap();
        eng2.set_dual_microbatch(Some(true));
        TEST_W4A8_MOE_MODE.with(|c| c.set(Some(oxn::wfmt::W4a8MoeMode::Auto)));
        let res = eng2.enable_npu_prefill(
            &g,
            &ws.info.model_sha256,
            Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 2, oxn::CAPS_ALL)),
            Config {
                pack_threads: 2,
                ..Default::default()
            },
            pool.cpus(),
        );
        TEST_W4A8_MOE_MODE.with(|c| c.set(None));
        res.expect("2-PD W4A8 enable_npu_prefill");
        let mut hid2 = Vec::new();
        let tok2 = eng2
            .prefill_ext(&pool, &toks, 256, Some(&mut hid2))
            .unwrap();
        let st2 = eng2.npu_prefill_stats().unwrap();
        assert!(st2.first_error.is_none(), "{:?}", st2.first_error);
        assert!(
            st2.moe_calls >= 4,
            "expected >=4 DualPipe 2-PD MoE calls (2 MoE layers x uA/uB across PD0+PD1), got {}",
            st2.moe_calls
        );
        assert!(st2.moe_zero_copy_experts > 0);
        let cos2 = cosine_sim(eng2.logits(), &cpu_logits);
        assert_eq!(
            tok2, cpu_tok,
            "2-PD W4A8 DualPipe top-1 mismatch (cos={cos2:.6})"
        );
        assert!(cos2 >= 0.96, "2-PD W4A8 DualPipe cosine {cos2:.6} < 0.96");

        // Compare 2-PD W4A8 DualPipe vs 1-PD W4A8 DualPipe: must match >0.9999 cosine & exact top-1!
        let mut eng1 = Engine::new(plan, ws, ecfg).unwrap();
        eng1.set_dual_microbatch(Some(true));
        TEST_W4A8_MOE_MODE.with(|c| c.set(Some(oxn::wfmt::W4a8MoeMode::Auto)));
        let res1 = eng1.enable_npu_prefill(
            &g,
            &ws.info.model_sha256,
            Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL)),
            Config {
                pack_threads: 2,
                ..Default::default()
            },
            pool.cpus(),
        );
        TEST_W4A8_MOE_MODE.with(|c| c.set(None));
        res1.expect("1-PD W4A8 enable_npu_prefill");
        let mut hid1 = Vec::new();
        let tok1 = eng1
            .prefill_ext(&pool, &toks, 256, Some(&mut hid1))
            .unwrap();
        assert_eq!(tok2, tok1, "2-PD vs 1-PD W4A8 top-1 mismatch");
        let cos_2_vs_1 = cosine_sim(eng2.logits(), eng1.logits());
        assert!(
            cos_2_vs_1 > 0.99999,
            "2-PD vs 1-PD W4A8 DualPipe logits cosine {cos_2_vs_1:.6} <= 0.99999"
        );

        // Verify RAII `PrefillHmxLeaseGuard` released `OXN_RES_HOLD` cleanly after prefill!
        let lease = eng2.npu_prefill_ref_for_test().unwrap().hmx_lease_stats();
        assert_eq!(
            lease.active_hold_session, None,
            "OXN_RES_HOLD must be released after prefill completes"
        );
        assert_eq!(lease.active_lease_depth, 0);
        assert!(
            lease.acquires >= 2 && lease.acquires == lease.releases,
            "expected balanced multi-PD OXN_RES_HOLD acquires/releases, got {lease:?}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn v0518_w8a8_3pass_k_blk_512_wrap_safety_and_moe_dense_native_q4k() {
        use crate::testkit::mini_minicpm5_mixed_model;
        use crate::weights::{Backing, LoadOptions, Verify};

        // 1. 3-pass `W8A8` MUST cap `k_blk <= 512` (even if `cfg.k_blk == 1024` and `fwht64 == true`)
        //    so `k_blk * 127 * 127 = 8,258,048 < 2^23` stays mathematically wrap-proof!
        let oversized_3pass = oxn::wfmt::W8a8Config {
            mode: oxn::wfmt::W8a8Mode::Auto,
            k_blk: 1024,
            fwht64: true,
            two_pass: false,
        };
        assert_eq!(
            pick_w8a8_k_blk(2048, 2048, oversized_3pass, 8 << 20, false),
            Some(512)
        );
        assert_eq!(
            pick_w8a8_k_blk(8192, 8192, oversized_3pass, 8 << 20, true),
            Some(512)
        );

        // 2. MiniCPM5 MoE with `OXN_W8A8=auto` (3-pass) on 1-PD MUST keep dense `attn_q+gate` and
        //    `attn_output` on native `Q4_K` (never bloating dense weights into W8A8!).
        let dir = std::env::temp_dir().join(format!(
            "oxe-v0518-moe-w8a8-auto-native-q4k-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("minicpm5_w8a8_auto.gguf");
        mini_minicpm5_mixed_model(&path);
        let opt = LoadOptions {
            cache_dir: Some(dir.clone()),
            backing: Backing::Anon,
            verify: Verify::None,
            threads: 2,
            ..Default::default()
        };
        let loaded = crate::load::open(&path, 2, 512, &opt).unwrap();
        let (plan, ws) = (&loaded.plan, &loaded.ws);
        let g = gguf::Gguf::open(&path).unwrap();

        TEST_W8A8_CFG.with(|c| c.set(Some(oxn::wfmt::W8a8Config::safe_auto())));
        let prep = Prefill::prepare(
            plan,
            ws,
            &g,
            &ws.info.model_sha256,
            Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL)),
            Config {
                pack_threads: 2,
                ..Default::default()
            },
            &[0, 1],
        );
        TEST_W8A8_CFG.with(|c| c.set(None));
        let prep = prep.expect("MiniCPM5 1-PD prepare with OXN_W8A8=auto");
        assert!(
            !prep.w8a8_active(),
            "MiniCPM5 1-PD OXN_W8A8=auto (3-pass) must keep dense linears off W8A8"
        );
        let st = prep.stats();
        assert!(
            st.native_quant_linears > 0,
            "MiniCPM5 dense linears must stay on native Q4_K (got native_quant_linears=0)"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn v0518_nanbeige_attn_v2_2k_threshold_when_w8a8_active() {
        use crate::engine::{Engine, EngineConfig};
        use crate::testkit::GgufWriter;
        use crate::weights::{Backing, LoadOptions, Verify};
        use gguf::GgmlType;

        let dir = std::env::temp_dir().join(format!(
            "oxe-v0518-nanbeige-attn-v2-2k-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("nanbeige_v2_2k.gguf");

        let mut w = GgufWriter {
            kv: vec![],
            n_kv: 0,
            tensors: vec![],
        };
        let a = "nanbeige";
        let (vocab, e, nh, nkvh, hd, ff, n_blocks) =
            (64u64, 512u64, 12u64, 2u64, 128u64, 1024u64, 1u64);
        let (aw, kvw) = (nh * hd, nkvh * hd);
        w.str("general.architecture", a);
        w.u32("general.alignment", 32);
        for (k, v) in [
            ("block_count", n_blocks as u32),
            ("num_loops", 1),
            ("skip_loop_final_norm", 0),
            ("context_length", 8192),
            ("embedding_length", e as u32),
            ("feed_forward_length", ff as u32),
            ("attention.head_count", nh as u32),
            ("attention.head_count_kv", nkvh as u32),
            ("attention.key_length", hd as u32),
            ("attention.value_length", hd as u32),
            ("rope.dimension_count", hd as u32),
        ] {
            w.u32(&format!("{a}.{k}"), v);
        }
        w.f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-6);
        w.f32(&format!("{a}.rope.freq_base"), 10000.0);
        w.tensor("token_embd.weight", &[e, vocab], GgmlType::F32, 1);
        w.tensor("output_norm.weight", &[e], GgmlType::F32, 2);
        w.tensor("output.weight", &[e, vocab], GgmlType::F32, 3);
        w.tensor("blk.0.attn_norm.weight", &[e], GgmlType::F32, 4);
        w.tensor("blk.0.ffn_norm.weight", &[e], GgmlType::F32, 5);
        w.tensor("blk.0.attn_q.weight", &[e, aw], GgmlType::Q6_K, 6);
        w.tensor("blk.0.attn_k.weight", &[e, kvw], GgmlType::Q6_K, 7);
        w.tensor("blk.0.attn_v.weight", &[e, kvw], GgmlType::Q6_K, 8);
        w.tensor("blk.0.attn_output.weight", &[aw, e], GgmlType::Q6_K, 9);
        w.tensor("blk.0.ffn_gate.weight", &[e, ff], GgmlType::Q6_K, 10);
        w.tensor("blk.0.ffn_up.weight", &[e, ff], GgmlType::Q6_K, 11);
        w.tensor("blk.0.ffn_down.weight", &[ff, e], GgmlType::Q6_K, 12);
        w.write(&path);

        let opt = LoadOptions {
            cache_dir: Some(dir.clone()),
            backing: Backing::Anon,
            verify: Verify::None,
            threads: 2,
            ..Default::default()
        };
        let loaded = crate::load::open(&path, 2, 8192, &opt).unwrap();
        let (plan, ws) = (&loaded.plan, &loaded.ws);
        let g = gguf::Gguf::open(&path).unwrap();
        let eng = Engine::new(
            plan,
            ws,
            EngineConfig {
                n_ctx: 8192,
                logits: true,
                trace: false,
                profile: false,
            },
        )
        .unwrap();

        let _attn_guard = TestNpuAttnGuard::new(NpuAttnMode::Auto, None, None);

        // 1. With `w8a8_active == true` + `CAP_ATTN_V2`: activates NPU hybrid attention at 2K!
        TEST_W8A8_CFG.with(|c| c.set(Some(oxn::wfmt::W8a8Config::safe_auto())));
        let prep_w8a8 = Prefill::prepare(
            plan,
            ws,
            &g,
            &ws.info.model_sha256,
            Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL)),
            Config {
                pack_threads: 2,
                ..Default::default()
            },
            &[0, 1],
        );
        TEST_W8A8_CFG.with(|c| c.set(None));
        let prep_w8a8 = prep_w8a8.unwrap();
        assert!(prep_w8a8.w8a8_active());
        assert!(
            eng.dual_attn_plan_uses_npu_for_test(&prep_w8a8, 0, 2048, 1280, 0, 12, true),
            "Nanbeige W8A8 + CAP_ATTN_V2 must activate NPU attention at p0+n = 2048"
        );
        assert!(
            !eng.dual_attn_plan_uses_npu_for_test(&prep_w8a8, 0, 1024, 512, 0, 12, true),
            "Nanbeige W8A8 + CAP_ATTN_V2 must stay Legacy below 2048"
        );

        // 2. With `w8a8_active == false` + `CAP_ATTN_V2`: stays Legacy at 2K, activates at 4K!
        let off_w8a8 = oxn::wfmt::W8a8Config {
            mode: oxn::wfmt::W8a8Mode::Off,
            ..oxn::wfmt::W8a8Config::safe_auto()
        };
        TEST_W8A8_CFG.with(|c| c.set(Some(off_w8a8)));
        let prep_q6k = Prefill::prepare(
            plan,
            ws,
            &g,
            &ws.info.model_sha256,
            Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL)),
            Config {
                pack_threads: 2,
                ..Default::default()
            },
            &[0, 1],
        );
        TEST_W8A8_CFG.with(|c| c.set(None));
        let prep_q6k = prep_q6k.unwrap();
        assert!(!prep_q6k.w8a8_active());
        assert!(
            !eng.dual_attn_plan_uses_npu_for_test(&prep_q6k, 0, 2048, 1280, 0, 12, true),
            "Nanbeige non-W8A8 + CAP_ATTN_V2 must keep Legacy at p0+n = 2048"
        );
        assert!(
            eng.dual_attn_plan_uses_npu_for_test(&prep_q6k, 0, 4096, 2048, 0, 12, true),
            "Nanbeige non-W8A8 + CAP_ATTN_V2 must activate NPU attention at p0+n = 4096"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn v0518_multi_slice_hot_cache_and_3pd_w4a8_100pct_resident() {
        use crate::engine::{Engine, EngineConfig};
        use crate::testkit::mini_minicpm5_mixed_model;
        use crate::weights::{Backing, LoadOptions, Verify};

        // 1. Verify exact MiniCPM5 W4A8 slot geometry (`n_embd = 2048`, `ff_exp = 512`):
        //    161 slots/layer (shexp + 160 routed) x 1,597,440 B breaks past the old 84-slot
        //    single-128-MiB-slab ceiling via `pack_hot_slabs_multi_slice`!
        let gate_b = oxn::moe_matrix_bytes(oxn::MOE_KIND_W4A8, 512, 2048);
        let down_b = oxn::moe_matrix_bytes(oxn::MOE_KIND_W4A8, 2048, 512);
        let exp_b = 2 * gate_b + down_b;
        let slot_b = exp_b.div_ceil(4096) * 4096;
        assert_eq!(
            slot_b, 1_597_440,
            "MiniCPM5 W4A8 aligned expert slot size must be 1,597,440 B"
        );
        assert_eq!(MAX_HOT_SLAB_BYTES / slot_b, 84);

        // Single layer across two 128 MiB slabs: old contiguous packer caps at 84, multi-slice hits 161!
        let two_128m = [MAX_HOT_SLAB_BYTES; 2];
        let (old_single, _) = pack_hot_slabs_into_bufs(&[slot_b], 161, &two_128m);
        assert_eq!(
            old_single, 84,
            "single-slice packer is hard-capped at 84 slots inside 128 MiB"
        );
        let (ms_single, ms_segs) = pack_hot_slabs_multi_slice(&[slot_b], 161, &two_128m);
        assert_eq!(
            ms_single, 161,
            "multi-slice packer must pack all 161/161 slots across two 128 MiB slabs"
        );
        assert_eq!(ms_segs.len(), 1);
        assert_eq!(ms_segs[0], vec![(0, 0, 84), (1, 0, 77)]);

        // Full 3-PD MiniCPM5 per-session geometry: 27 MoE layers split 9/9/9 across 3 PDs;
        // 17 x 128 MiB + 1 x 64 MiB = 18 slabs (2,240 MiB <= 3,079 MiB avail, 27/32 FastRPC slots)
        // must fit 161/161 (100.0%!) slots for every single layer with zero overlap & 4 KiB align.
        let layers_per_pd = vec![slot_b; 9];
        let mut pd_slabs = vec![MAX_HOT_SLAB_BYTES; 17];
        pd_slabs.push(64usize << 20);
        let (old_9, _) = pack_hot_slabs_into_bufs(&layers_per_pd, 161, &pd_slabs);
        assert_eq!(old_9, 84);
        let (ms_9, segs_9) = pack_hot_slabs_multi_slice(&layers_per_pd, 161, &pd_slabs);
        assert_eq!(
            ms_9, 161,
            "3-PD MiniCPM5 session (9 MoE layers, 18 slabs = 2,240 MiB) must fit 161/161 slots"
        );
        assert_eq!(segs_9.len(), 9);
        // Verify zero overlap, exact slot count per layer, and 4 KiB alignment across all slabs.
        let mut occupied: Vec<Vec<(usize, usize)>> = vec![Vec::new(); pd_slabs.len()];
        for (ei, segs) in segs_9.iter().enumerate() {
            let total_slots: usize = segs.iter().map(|&(_, _, cnt)| cnt).sum();
            assert_eq!(total_slots, 161, "layer {ei} must sum to 161 slots");
            for &(bi, off, cnt) in segs {
                assert_eq!(off % 4096, 0);
                assert!(cnt > 0);
                let end = off + cnt * slot_b;
                assert!(end <= pd_slabs[bi]);
                for &(a, b) in &occupied[bi] {
                    assert!(
                        end <= a || off >= b,
                        "slab {bi} overlap: [{off}..{end}) vs [{a}..{b})"
                    );
                }
                occupied[bi].push((off, end));
            }
        }

        // Verify `contiguous_session_for_block` splits 28 blocks (layer 0 dense + 27 MoE) into 9/9/9.
        let mut moe_per_pd = [0usize; 3];
        for il in 1..28 {
            moe_per_pd[contiguous_session_for_block(il, 28, 3)] += 1;
        }
        assert_eq!(moe_per_pd, [9, 9, 9]);

        // 2. Verify `LayerHotCache` multi-slice parallel W4A8 init + O(1) lookup + promotion across
        //    2 separate backing slabs (slab 10 holds 5 slots, slab 11 holds 5 slots -> 10 total).
        let (k, ff, n_expert) = (256usize, 64usize, 12usize);
        let m_gb = oxn::moe_matrix_bytes(oxn::MOE_KIND_W4A8, ff as u32, k as u32);
        let m_db = oxn::moe_matrix_bytes(oxn::MOE_KIND_W4A8, k as u32, ff as u32);
        let m_exp_b = 2 * m_gb + m_db;
        let m_slot_b = m_exp_b.div_ceil(4096) * 4096;
        let mut gate_f32 = vec![0f32; n_expert * ff * k];
        let mut up_f32 = vec![0f32; n_expert * ff * k];
        let mut down_f32 = vec![0f32; n_expert * k * ff];
        for e in 0..n_expert {
            let s = (e as f32 + 1.0) * 0.03;
            for i in 0..ff * k {
                gate_f32[e * ff * k + i] = ((i % 29) as f32 - 14.0) * s;
                up_f32[e * ff * k + i] = ((i % 23) as f32 - 11.0) * s * 0.8;
                down_f32[e * k * ff + i] = ((i % 19) as f32 - 9.0) * s * 0.6;
            }
        }
        let mk_wref = |v: &[f32], rows: usize, kk: usize, ne: usize| WeightRef {
            projection: None,
            ptr: v.as_ptr() as usize,
            bytes: std::mem::size_of_val(v),
            rows,
            k: kk,
            n_expert: ne,
            layout: Layout::F32,
        };
        let wge = mk_wref(&gate_f32, ff, k, n_expert);
        let wue = mk_wref(&up_f32, ff, k, n_expert);
        let wde = mk_wref(&down_f32, k, ff, n_expert);
        let wgs = mk_wref(&gate_f32[..ff * k], ff, k, 1);
        let wus = mk_wref(&up_f32[..ff * k], ff, k, 1);
        let wds = mk_wref(&down_f32[..k * ff], k, ff, 1);
        let ref_bank = W4a8HostBank::build_from_layer(wge, wue, wde, n_expert, m_exp_b);
        let (ref_bytes, _, _) = ref_bank.layer_by_wge(wge.ptr).unwrap();

        let mut slab_a = vec![0u8; 6 * m_slot_b];
        let mut slab_b = vec![0u8; 6 * m_slot_b];
        let slice_a = MoeHotSlice {
            slab_slot: 10,
            slab_off: m_slot_b as u32, // non-zero offset inside slab A
            ptr: unsafe { slab_a.as_mut_ptr().add(m_slot_b) },
            slots: 5,
            slot_bytes: m_slot_b,
        };
        let slice_b = MoeHotSlice {
            slab_slot: 11,
            slab_off: 0,
            ptr: slab_b.as_mut_ptr(),
            slots: 5,
            slot_bytes: m_slot_b,
        };
        let mut hc = LayerHotCache::new(
            vec![slice_a, slice_b],
            n_expert,
            true,
            true,
            wge,
            wue,
            wde,
            Some((wgs, wus, wds)),
            None, // parallel direct-to-rpcmem W4A8 packing!
        );
        assert_eq!(hc.total_slots(), 10);
        assert_eq!(hc.shexp_wslot(), Some((10, m_slot_b as u32)));
        // Experts 0..4 live in slab 10 (slots 1..5), experts 4..9 live in slab 11 (slots 0..5).
        for e in 0..9usize {
            let (sl, off) = hc.routed_wslot(e).expect("expert must be resident");
            let s = e + 1; // slot 0 is shexp
            if s < 5 {
                assert_eq!(sl, 10);
                assert_eq!(off as usize, (1 + s) * m_slot_b);
                assert_eq!(
                    &slab_a[off as usize..off as usize + m_exp_b],
                    &ref_bytes[e * m_exp_b..(e + 1) * m_exp_b],
                    "slab A expert {e} W4A8 bytes mismatch"
                );
            } else {
                assert_eq!(sl, 11);
                assert_eq!(off as usize, (s - 5) * m_slot_b);
                assert_eq!(
                    &slab_b[off as usize..off as usize + m_exp_b],
                    &ref_bytes[e * m_exp_b..(e + 1) * m_exp_b],
                    "slab B expert {e} W4A8 bytes mismatch"
                );
            }
        }
        assert!(hc.routed_wslot(9).is_none());
        // Promote non-resident expert 11 across the multi-slice cache and verify exact bytes!
        hc.update_and_promote(&[(20, 11)], wge, wue, wde, Some(&ref_bank));
        let (p_sl, p_off) = hc.routed_wslot(11).expect("expert 11 must be promoted");
        let p_buf = if p_sl == 10 { &slab_a } else { &slab_b };
        assert_eq!(
            &p_buf[p_off as usize..p_off as usize + m_exp_b],
            &ref_bytes[11 * m_exp_b..12 * m_exp_b]
        );

        // 3. Verify `initial_device_session_count_with_w4a8` and `initial_device_session_count`:
        //    - MiniCPM5-sized W4A8 (27 * 160 * 1.523 MiB = 6.43 GiB, or 27 * 161 = 6.47 GiB) -> ns = 3!
        //    - Strict (`W4a8MoeMode::Off`) -> ALWAYS ns = 1!
        //    - Host admission charges the estimated packed and staging bytes.
        let minicpm5_w4a8_160 = 27usize * 160 * slot_b;
        let minicpm5_w4a8_161 = 27usize * 161 * slot_b;
        assert_eq!(
            initial_device_session_count_with_w4a8(
                true,
                480 << 20,
                minicpm5_w4a8_160,
                oxn::wfmt::W4a8MoeMode::Auto,
                Some(24 << 30),
                5,
            ),
            3,
            "MiniCPM5 6.43 GiB W4A8 auto with 24 GiB free must select ns = 3"
        );
        assert_eq!(
            initial_device_session_count_with_w4a8(
                true,
                480 << 20,
                minicpm5_w4a8_161,
                oxn::wfmt::W4a8MoeMode::On,
                Some(12 << 30),
                5,
            ),
            3,
            "MiniCPM5 6.47 GiB W4A8 on with 12 GiB free must select ns = 3"
        );
        assert_eq!(
            initial_device_session_count_with_w4a8(
                true,
                480 << 20,
                minicpm5_w4a8_161,
                oxn::wfmt::W4a8MoeMode::Auto,
                Some(11 << 30),
                5,
            ),
            2,
            "11 GiB covers two capped windows after the host reserve"
        );
        assert_eq!(
            initial_device_session_count_with_w4a8(
                true,
                480 << 20,
                minicpm5_w4a8_161,
                oxn::wfmt::W4a8MoeMode::Auto,
                Some(8 << 30),
                5,
            ),
            1,
            "8 GiB MemAvailable must fall back cleanly to ns = 1"
        );
        assert_eq!(
            initial_device_session_count_with_w4a8(
                true,
                480 << 20,
                minicpm5_w4a8_161,
                oxn::wfmt::W4a8MoeMode::Off,
                Some(24 << 30),
                5,
            ),
            1,
            "Strict (W4A8=off) must stay on ns = 1"
        );
        assert_eq!(
            initial_device_session_count_with_w4a8(
                true,
                480 << 20,
                5000 << 20,
                oxn::wfmt::W4a8MoeMode::Auto,
                Some(24 << 30),
                5,
            ),
            2,
            "5.0 GiB W4A8 MoE fits in 2 PDs -> ns = 2"
        );
        // Check `initial_device_session_count` directly via `TEST_W4A8_MOE_MODE`:
        TEST_W4A8_MOE_MODE.with(|c| c.set(Some(oxn::wfmt::W4a8MoeMode::Off)));
        assert_eq!(initial_device_session_count(true, 480 << 20, 5), 1);
        TEST_W4A8_MOE_MODE.with(|c| c.set(Some(oxn::wfmt::W4a8MoeMode::Auto)));
        let auto_ns = initial_device_session_count(true, 480 << 20, 5);
        TEST_W4A8_MOE_MODE.with(|c| c.set(None));
        if read_mem_available_bytes().is_some_and(|m| m >= (12usize << 30)) {
            assert_eq!(auto_ns, 3);
        }

        // 4. End-to-end 3-PD (`ns = 3`) W4A8 prepare + DualPipe prefill verifies 100% resident
        //    hot tier, `W4a8HostBank` skipped, and exact parity against 1-PD W4A8!
        let dir = std::env::temp_dir().join(format!(
            "oxe-v0518-3pd-w4a8-multislice-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("minicpm5_3pd_w4a8.gguf");
        mini_minicpm5_mixed_model(&path);
        let opt = LoadOptions {
            cache_dir: Some(dir.clone()),
            backing: Backing::Anon,
            verify: Verify::None,
            threads: 2,
            ..Default::default()
        };
        let loaded = crate::load::open(&path, 2, 512, &opt).unwrap();
        let (plan, ws) = (&loaded.plan, &loaded.ws);
        let g = gguf::Gguf::open(&path).unwrap();
        let pool = sched::Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();

        TEST_W4A8_MOE_MODE.with(|c| c.set(Some(oxn::wfmt::W4a8MoeMode::Auto)));
        let prep3 = Prefill::prepare(
            plan,
            ws,
            &g,
            &ws.info.model_sha256,
            Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 3, oxn::CAPS_ALL)),
            Config {
                pack_threads: 2,
                ..Default::default()
            },
            pool.cpus(),
        );
        TEST_W4A8_MOE_MODE.with(|c| c.set(None));
        let prep3 = prep3.expect("3-PD W4A8 Prefill::prepare must succeed");
        assert!(prep3.moe_w4a8_active());
        assert!(
            prep3.w4a8_host_bank().is_none(),
            "3-PD W4A8 100% resident must skip W4a8HostBank"
        );
        for (il, l) in plan.layers.iter().enumerate() {
            if matches!(l.ffn, Ffn::Moe(_)) {
                let hc_ref = unsafe { prep3.hot_cache_ref(il) }.expect("hot cache");
                assert_eq!(
                    hc_ref.total_slots(),
                    plan.desc.n_expert + 1,
                    "layer {il} must be 100% resident"
                );
            }
        }
        drop(prep3);

        let ecfg = EngineConfig {
            n_ctx: 512,
            logits: true,
            trace: false,
            profile: false,
        };
        let toks: Vec<u32> = (0..128).map(|i| ((i * 17 + 3) % 64) as u32).collect();
        let mut eng3 = Engine::new(plan, ws, ecfg.clone()).unwrap();
        eng3.set_dual_microbatch(Some(true));
        TEST_W4A8_MOE_MODE.with(|c| c.set(Some(oxn::wfmt::W4a8MoeMode::Auto)));
        let r3 = eng3.enable_npu_prefill(
            &g,
            &ws.info.model_sha256,
            Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 3, oxn::CAPS_ALL)),
            Config {
                pack_threads: 2,
                ..Default::default()
            },
            pool.cpus(),
        );
        TEST_W4A8_MOE_MODE.with(|c| c.set(None));
        r3.expect("3-PD W4A8 enable_npu_prefill");
        let tok3 = eng3.prefill(&pool, &toks, 128).unwrap();

        let mut eng1 = Engine::new(plan, ws, ecfg).unwrap();
        eng1.set_dual_microbatch(Some(true));
        TEST_W4A8_MOE_MODE.with(|c| c.set(Some(oxn::wfmt::W4a8MoeMode::Auto)));
        let r1 = eng1.enable_npu_prefill(
            &g,
            &ws.info.model_sha256,
            Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL)),
            Config {
                pack_threads: 2,
                ..Default::default()
            },
            pool.cpus(),
        );
        TEST_W4A8_MOE_MODE.with(|c| c.set(None));
        r1.expect("1-PD W4A8 enable_npu_prefill");
        let tok1 = eng1.prefill(&pool, &toks, 128).unwrap();

        assert_eq!(tok3, tok1, "3-PD vs 1-PD W4A8 top-1 mismatch");
        let cos = cosine_sim(eng3.logits(), eng1.logits());
        assert!(
            cos > 0.99999,
            "3-PD vs 1-PD W4A8 cosine {cos:.6} <= 0.99999"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod wave17;

mod multipd;

#[cfg(feature = "npu-device")]
pub fn host_headroom() -> Option<usize> {
    multipd::available()
}

#[cfg(feature = "npu-device")]
pub fn decode_under_pressure(
    weights: &WeightStore,
    kv: usize,
    snap_mini: bool,
    w4a8: bool,
) -> bool {
    let calibrated_mini = snap_mini && (multipd::calibrated_x_plus() || sched::x1_elite());
    let fits = |margins| {
        multipd::available_after_weights(margins)
            .is_some_and(|free| multipd::decode_fits(free, kv, calibrated_mini, w4a8))
    };
    // Reading smaps walks every PTE of the mapped weight cache on every
    // prompt, even a one-token edit. If both the host and every cgroup can
    // cover a completely cold mapping, its precise RSS cannot change the
    // decision. Under tighter limits keep the live mapping check.
    let bytes = weights.arena.len();
    if weights.info.backing == "file" {
        if fits((bytes, bytes)) {
            return false;
        }
        // Resident pages can only reduce the cgroup charge. If even a
        // fully resident file cannot fit, skip the smaps walk here too.
        if !fits((bytes, 0)) {
            return true;
        }
    }
    !fits(multipd::weight_margins(weights))
}
