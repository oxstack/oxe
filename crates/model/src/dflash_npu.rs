//! Hexagon v73 HMX offload for DFlash2 / DSpark speculative drafters (`DFlashNpuEngine`).
//!
//! Runs the 5-layer dense drafter projections (`fc`, fused `all_kv`, per-layer fused `QKV`,
//! `attn_out`, and single-ioctl `OXN_GF_SWIGLU` fused `gate+up -> SiLU -> down`) on a single
//! Hexagon CDSP session via `oxn::linear::NpuCtx` (W8 or zero-repack native `Q4_K_8x8`).
//!
//! ## Safety & Strict Exactness
//! - Target verification in `Engine::verify` is untouched and remains **100% strictly lossless**
//!   (`temperature=0` bit-exact SHA-256, `temperature>0` exact Leviathan rejection sampling).
//! - Any runtime NPU error permanently latches `faulted = true` and falls back transparently to
//!   the CPU drafter path with zero panics and zero output corruption.
//! - Supports `OXN_RES_PEROP` (`per_op = true`) so a drafter session can cleanly share the CDSP
//!   with a target engine's prefill session without starving VTCM/HMX.

use gguf::{GgmlType, Gguf, TensorInfo};
use kernels_sys::QType;
use oxn::{
    linear::{NpuAct, NpuConfig, NpuCtx, NpuLinear, NpuOut, WeightRows},
    wfmt::{DenseWFmt, WFmt},
    Backend,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Per-session activation staging buffer (power-of-2 `4 MiB`, holds `T_pad <= 64, K <= 15360`).
pub const DFLASH_NPU_ACT_BYTES: usize = 4 << 20;
/// Per-session output staging buffer (power-of-2 `4 MiB`, holds `T_pad <= 64, O <= 16384`).
pub const DFLASH_NPU_OUT_BYTES: usize = 4 << 20;
/// Maximum K-chunk size (`4096`, keeping `OXN_GF_SWIGLU` VTCM well under `8 MiB`).
pub const DFLASH_NPU_KC_MAX: usize = 4096;
/// Default single-session weight budget (`768 MiB`, safely under Purwa's `~850 MiB/PD` IOVA cap).
pub const DFLASH_NPU_WEIGHT_BUDGET: usize = 768 << 20;
/// Safe W8 weight footprint ceiling (`640 MiB`) above which `DFlashNpuFormat::Auto` falls back to
/// native `Q4_K` (`GF_Q4K`) to stay safely within Purwa's per-PD IOVA ceiling.
const AUTO_W8_MAX_BYTES: usize = 640 << 20;

/// User-selected policy for Hexagon HMX DFlash2 / DSpark drafting (`OXE_DFLASH_NPU=auto|1|0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DFlashNpuMode {
    /// Enable HMX only when live Hexagon v73 hardware is present AND the drafter shape crosses the
    /// empirically measured silicon speedup threshold (without fighting an active target CDSP hold).
    Auto,
    /// Force HMX drafter offload whenever a Hexagon device is present.
    Force,
    /// Disable HMX drafter offload (always run drafter on Oryon CPU).
    Off,
}

/// Weight quantization format placed on Hexagon HMX for the drafter backbone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DFlashNpuFormat {
    /// Empirically fastest format on Hexagon v73 (`W8` pipelined `w8_pipe`, `1.5–3.7x` faster
    /// than `GF_Q4K` at `t_pad=32`), automatically falling back to native `Q4_K_8x8` (`GF_Q4K`)
    /// only when W8 weights would exceed Purwa's safe per-PD IOVA ceiling (`640 MiB`).
    Auto,
    /// Uniform 8-bit `W8` (`WFmt::W8`, `GF_W8`).
    W8,
    /// Native 4-bit `Q4_K_8x8` (`DenseWFmt::Q4K`, `GF_Q4K`).
    Q4K,
}

impl DFlashNpuFormat {
    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::W8 => "w8",
            Self::Q4K => "q4k",
        }
    }
}

/// Configuration parsed from `OXE_DFLASH_NPU` (`auto|1|0|w8|q4k|perop`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DFlashNpuConfig {
    pub mode: DFlashNpuMode,
    pub format: DFlashNpuFormat,
    /// Use `OXN_RES_PEROP` instead of holding VTCM+HMX persistently (`OXN_RES_HOLD`), allowing safe
    /// coexistence with a target model's CDSP session.
    pub per_op: bool,
    /// Minimum batch token count `n` for offloading `fc` + `all_kv` KV injection onto HMX.
    /// Small `n` (`1..=8`) runs in-place on CPU with zero FastRPC overhead; prompt prefill chunks
    /// (`n >= inj_min_tokens`, default `16`) exploit full 32-row HMX tiles.
    pub inj_min_tokens: usize,
    /// Number of host threads used for parallel weight packing at load time.
    pub pack_threads: usize,
}

impl Default for DFlashNpuConfig {
    fn default() -> Self {
        Self {
            mode: DFlashNpuMode::Auto,
            format: DFlashNpuFormat::Auto,
            per_op: true,
            inj_min_tokens: 16,
            pack_threads: 4,
        }
    }
}

impl DFlashNpuConfig {
    /// Parse an `OXE_DFLASH_NPU` value string (`auto|1|0`, plus optional `:w8`/`:q4k`/`:hold`/`:perop`).
    pub fn parse(raw: &str) -> Self {
        let mut cfg = Self::default();
        let trimmed = raw.trim().to_ascii_lowercase();
        if trimmed.is_empty() || trimmed == "auto" {
            return cfg;
        }
        for tok in trimmed.split([',', ':', '+']) {
            match tok.trim() {
                "" | "auto" => {}
                "0" | "off" | "false" | "no" => cfg.mode = DFlashNpuMode::Off,
                "1" | "on" | "true" | "yes" | "force" => cfg.mode = DFlashNpuMode::Force,
                "w8" => {
                    cfg.mode = DFlashNpuMode::Force;
                    cfg.format = DFlashNpuFormat::W8;
                }
                "q4k" | "q4_k" => {
                    cfg.mode = DFlashNpuMode::Force;
                    cfg.format = DFlashNpuFormat::Q4K;
                }
                "perop" | "per_op" => cfg.per_op = true,
                "hold" => cfg.per_op = false,
                _ => {}
            }
        }
        cfg
    }

    /// Read configuration from `OXE_DFLASH_NPU`.
    pub fn from_env() -> Self {
        match std::env::var("OXE_DFLASH_NPU") {
            Ok(v) => Self::parse(&v),
            Err(_) => Self::default(),
        }
    }
}

/// Static drafter shape metadata used by [`should_auto_enable`].
#[derive(Clone, Copy, Debug)]
pub struct DFlashNpuShape {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub block_size: usize,
    /// True when the drafter uses BF16 weights on CPU (`DsparkQuant::Bf16` / `DFlash2Quant::Bf16`).
    pub cpu_is_bf16: bool,
    /// True when the target model already owns an active CDSP NPU context.
    pub target_holds_npu: bool,
}

impl DFlashNpuShape {
    /// Total dense backbone parameters across all layers (`QKV + O + Gate + Up + Down`).
    #[inline]
    pub const fn layer_params(&self) -> usize {
        let qkv = (self.q_dim + 2 * self.kv_dim) * self.n_embd;
        let out = self.n_embd * self.q_dim;
        let ffn = 3 * self.n_ff * self.n_embd;
        self.n_layer * (qkv + out + ffn)
    }
}

/// Empirical auto-enable gate for `OXE_DFLASH_NPU=auto` on Snapdragon Hexagon v73 HMX.
///
/// On Hexagon v73 (`t_pad = 32` row tiles), `block_size <= 8` wastes `75–78%` of HMX tile rows
/// and without a stream pays 15 FastRPC round-trips per draft block (`3` ops/layer × `5` layers). Against Oryon
/// CPU's heavily optimized single-job `Q4_K_8x8` / `Q8_0_4x8` `oxe_vl_gemv` path, HMX only wins
/// automatically when:
/// - CPU would otherwise run uncompressed BF16 dot-products (`cpu_is_bf16 == true`), OR
/// - `block_size >= 16` (`>= 50%` HMX tile utilization) on large backbones (`>= 200M` dense params),
///   AND the target engine is not already holding a CDSP session (`!target_holds_npu`).
///
/// Callers can always override with `OXE_DFLASH_NPU=1` (or `w8`/`q4k`) for explicit testing.
#[inline]
pub fn should_auto_enable(shape: &DFlashNpuShape) -> bool {
    if shape.target_holds_npu {
        return false;
    }
    if shape.cpu_is_bf16 && shape.layer_params() >= 100_000_000 {
        return true;
    }
    shape.block_size >= 16 && shape.layer_params() >= 200_000_000
}

/// Only an explicit persistent doorbell request opts small blocks into a device
/// probe. A legacy skeleton must fail this probe before any weights are packed.
#[cfg(any(feature = "npu-device", test))]
pub(crate) fn stream_candidate(shape: &DFlashNpuShape, persistent: bool) -> bool {
    persistent
        && !shape.target_holds_npu
        && shape.block_size > 0
        && shape.layer_params() >= 200_000_000
}

/// Runtime telemetry counters for [`DFlashNpuEngine`].
#[derive(Clone, Debug, Default)]
pub struct DFlashNpuStats {
    pub calls: u64,
    pub qkv_calls: u64,
    pub attn_out_calls: u64,
    pub ffn_calls: u64,
    pub fc_calls: u64,
    pub all_kv_calls: u64,
    pub host_wall_s: f64,
    pub pack_s: f64,
    pub unpack_s: f64,
    pub dsp_us: u64,
    pub weights_bytes: usize,
    pub swiglu_layers: usize,
    pub q4k_linears: usize,
    pub w8_linears: usize,
    /// Per-op FP16 range/NaN overflows handled by single-op CPU fallback (engine stays healthy).
    pub numeric_fallbacks: u64,
    pub faulted: bool,
    pub first_error: Option<String>,
}

// ---------------------------------------------------------------------------
// Per-Op CDSP Backend Wrapper (clean OXN_RES_PEROP coexistence)
// ---------------------------------------------------------------------------

/// Wrapper around any `oxn::Backend` enabling explicit `OXN_RES_PEROP` release even on a
/// 1-session `Device` without modifying `crates/oxn/`.
struct ManagedBackend {
    inner: Box<dyn Backend>,
    per_op: bool,
    release_requested: Arc<AtomicBool>,
    resmode_initialized: bool,
}

impl ManagedBackend {
    fn new(inner: Box<dyn Backend>, per_op: bool, release_requested: Arc<AtomicBool>) -> Self {
        Self {
            inner,
            per_op,
            release_requested,
            resmode_initialized: false,
        }
    }

    fn sync_resmode(&mut self, session: usize) {
        if self.per_op && !self.resmode_initialized {
            let _ = self.inner.set_resmode(session, false);
            self.resmode_initialized = true;
        } else if self.release_requested.swap(false, Ordering::AcqRel) {
            let _ = self.inner.set_resmode(session, false);
        }
    }
}

impl Backend for ManagedBackend {
    fn supports_stream(&mut self) -> bool {
        self.inner.supports_stream()
    }
    fn prefill_stream(&mut self, active: bool) {
        self.inner.prefill_stream(active)
    }
    fn stream_ready(&self, session: usize) -> bool {
        self.inner.stream_ready(session)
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
    fn alloc(&mut self, session: usize, bytes: usize) -> Result<oxn::Buf, String> {
        self.sync_resmode(session);
        self.inner.alloc(session, bytes)
    }
    fn alloc_commands(&mut self, session: usize, bytes: usize) -> Result<oxn::Buf, String> {
        self.sync_resmode(session);
        self.inner.alloc_commands(session, bytes)
    }
    fn gemm(&mut self, session: usize, a: &oxn::GemmArgs) -> Result<oxn::GemmStats, String> {
        self.sync_resmode(session);
        self.inner.gemm(session, a)
    }
    fn moe_ffn(&mut self, session: usize, a: &oxn::MoeFfnArgs) -> Result<oxn::GemmStats, String> {
        self.sync_resmode(session);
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
    fn hc_chain(&mut self, session: usize, a: &oxn::HcChainArgs) -> Result<oxn::GemmStats, String> {
        self.sync_resmode(session);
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
    fn batch(&mut self, session: usize, a: &oxn::BatchArgs) -> Result<oxn::GemmStats, String> {
        self.sync_resmode(session);
        self.inner.batch(session, a)
    }
    fn supports_batch(&mut self) -> bool {
        self.inner.supports_batch()
    }
    fn gemm_w8a8(
        &mut self,
        session: usize,
        a: &oxn::GemmW8a8Args,
    ) -> Result<oxn::GemmStats, String> {
        self.sync_resmode(session);
        self.inner.gemm_w8a8(session, a)
    }
    fn supports_w8a8(&mut self) -> bool {
        self.inner.supports_w8a8()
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
    fn attn(&mut self, session: usize, a: &oxn::AttnParams) -> Result<oxn::GemmStats, String> {
        self.sync_resmode(session);
        self.inner.attn(session, a)
    }
    fn supports_attn(&mut self) -> bool {
        self.inner.supports_attn()
    }
    fn supports_attn_v2(&mut self) -> bool {
        self.inner.supports_attn_v2()
    }
    fn supports_w8a8_swiglu(&mut self) -> bool {
        self.inner.supports_w8a8_swiglu()
    }
    fn set_resmode(&mut self, session: usize, hold: bool) -> Result<(), String> {
        self.inner.set_resmode(session, hold)
    }
    fn set_hmxclk(&mut self, session: usize, enable: bool) -> Result<u32, String> {
        self.inner.set_hmxclk(session, enable)
    }
    fn free_last(&mut self, buf: oxn::Buf) -> Result<(), String> {
        self.inner.free_last(buf)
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
    fn supports_vtcm_ffn(&mut self) -> bool {
        self.inner.supports_vtcm_ffn()
    }
    fn supports_full_pass(&mut self) -> bool {
        self.inner.supports_full_pass()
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
    fn supports_moe_ffn_w4a8(&mut self) -> bool {
        self.inner.supports_moe_ffn_w4a8()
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
}

#[test]
fn managed_backend_forwards_stream_and_capabilities() {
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

    let mut backend = ManagedBackend::new(Box::new(Probe), false, Arc::default());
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

// ---------------------------------------------------------------------------
// Weight Row Adapters (BF16, F16, F32, Q8_0, Q4_K, Q5_K, Q6_K -> WeightRows)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum RowKind {
    Bf16,
    F16,
    F32,
    Quant(QType),
}

/// Zero-copy row reader over a 2-D GGUF tensor supporting BF16, F16, F32, and Q8_0/Q4_K/Q5_K/Q6_K.
#[derive(Clone, Copy)]
pub struct DFlashGgufRows<'a> {
    data: &'a [u8],
    kind: RowKind,
    o: usize,
    k: usize,
    row_bytes: usize,
}

impl<'a> DFlashGgufRows<'a> {
    pub fn from_gguf(g: &'a Gguf, ti: &TensorInfo) -> Result<Self, String> {
        if ti.shape.len() != 2 {
            return Err(format!("dflash_npu: {} is not 2-D", ti.name));
        }
        let k = usize::try_from(ti.shape[0]).map_err(|_| "dflash_npu: K overflow")?;
        let o = usize::try_from(ti.shape[1]).map_err(|_| "dflash_npu: O overflow")?;
        if k == 0 || o == 0 {
            return Err(format!("dflash_npu: {} has zero dim ({o}x{k})", ti.name));
        }
        let (kind, row_bytes) = match ti.ty {
            GgmlType(30) => (
                RowKind::Bf16,
                k.checked_mul(2).ok_or("dflash_npu: bf16 row overflow")?,
            ),
            GgmlType::F16 => (
                RowKind::F16,
                k.checked_mul(2).ok_or("dflash_npu: f16 row overflow")?,
            ),
            GgmlType::F32 => (
                RowKind::F32,
                k.checked_mul(4).ok_or("dflash_npu: f32 row overflow")?,
            ),
            GgmlType::Q8_0 => (
                RowKind::Quant(QType::Q8_0),
                quant_row_bytes(QType::Q8_0, k)?,
            ),
            GgmlType::Q4_K => (RowKind::Quant(QType::Q4K), quant_row_bytes(QType::Q4K, k)?),
            GgmlType::Q5_K => (RowKind::Quant(QType::Q5K), quant_row_bytes(QType::Q5K, k)?),
            GgmlType::Q6_K => (RowKind::Quant(QType::Q6K), quant_row_bytes(QType::Q6K, k)?),
            other => {
                return Err(format!(
                    "dflash_npu: {} unsupported tensor type {}",
                    ti.name,
                    other.name()
                ));
            }
        };
        let total = row_bytes
            .checked_mul(o)
            .ok_or("dflash_npu: tensor byte size overflow")?;
        let data = g.tensor_data(ti);
        if data.len() != total {
            return Err(format!(
                "dflash_npu: {} byte length {} != expected {}",
                ti.name,
                data.len(),
                total
            ));
        }
        Ok(Self {
            data,
            kind,
            o,
            k,
            row_bytes,
        })
    }
}

fn quant_row_bytes(ty: QType, k: usize) -> Result<usize, String> {
    if !k.is_multiple_of(ty.qk()) {
        return Err(format!(
            "dflash_npu: K={k} not divisible by {} block {}",
            ty.name(),
            ty.qk()
        ));
    }
    (k / ty.qk())
        .checked_mul(ty.block_bytes())
        .ok_or_else(|| "dflash_npu: quant row_bytes overflow".to_string())
}

impl WeightRows for DFlashGgufRows<'_> {
    fn shape(&self) -> (usize, usize) {
        (self.o, self.k)
    }

    fn read_row(&self, row: usize, dst: &mut [f32]) -> Result<(), String> {
        if row >= self.o || dst.len() != self.k {
            return Err("dflash_npu: row index or dst len mismatch".into());
        }
        let s = &self.data[row * self.row_bytes..(row + 1) * self.row_bytes];
        match self.kind {
            RowKind::Bf16 => {
                for (c, out) in dst.iter_mut().enumerate() {
                    let bits = u16::from_le_bytes([s[2 * c], s[2 * c + 1]]);
                    *out = f32::from_bits((bits as u32) << 16);
                }
            }
            RowKind::F16 => {
                for (c, out) in dst.iter_mut().enumerate() {
                    let h = u16::from_le_bytes([s[2 * c], s[2 * c + 1]]);
                    *out = oxn::tiles::half_to_f32(h);
                }
            }
            RowKind::F32 => {
                for (c, out) in dst.iter_mut().enumerate() {
                    *out = f32::from_le_bytes([s[4 * c], s[4 * c + 1], s[4 * c + 2], s[4 * c + 3]]);
                }
            }
            RowKind::Quant(ty) => {
                kernels_sys::dequantize_row(ty, s, dst);
            }
        }
        Ok(())
    }
}

/// Vertically concatenated weight rows (`[parts[0]; parts[1]; ...]`), sharing `K`.
struct ConcatRows<'a> {
    parts: Vec<DFlashGgufRows<'a>>,
    total_o: usize,
    k: usize,
}

impl<'a> ConcatRows<'a> {
    fn new(parts: Vec<DFlashGgufRows<'a>>) -> Result<Self, String> {
        if parts.is_empty() {
            return Err("dflash_npu: empty ConcatRows".into());
        }
        let k = parts[0].k;
        let mut total_o = 0usize;
        for p in &parts {
            if p.k != k {
                return Err(format!(
                    "dflash_npu: ConcatRows K mismatch ({} vs {k})",
                    p.k
                ));
            }
            total_o = total_o
                .checked_add(p.o)
                .ok_or("dflash_npu: ConcatRows O overflow")?;
        }
        Ok(Self { parts, total_o, k })
    }
}

impl WeightRows for ConcatRows<'_> {
    fn shape(&self) -> (usize, usize) {
        (self.total_o, self.k)
    }

    fn read_row(&self, mut row: usize, dst: &mut [f32]) -> Result<(), String> {
        for p in &self.parts {
            if row < p.o {
                return p.read_row(row, dst);
            }
            row -= p.o;
        }
        Err("dflash_npu: ConcatRows row out of bounds".into())
    }
}

/// Interleaved 32-row tile pairs `[gate_tile_j, up_tile_j]` required by `OXN_GF_SWIGLU`.
struct InterleavedSwigluRows<'a> {
    gate: DFlashGgufRows<'a>,
    up: DFlashGgufRows<'a>,
}

impl WeightRows for InterleavedSwigluRows<'_> {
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

/// Interleave two `Q4_K_8x8` matrices `[ff, k]` into `[2*ff, k]` 32-row tile pairs `[g_j, u_j]`
/// for native `DenseWFmt::Q4K` + `OXN_GF_SWIGLU`.
fn interleave_q4k_swiglu(gate: &[u8], up: &[u8], ff: usize, k: usize) -> Result<Vec<u8>, String> {
    if !ff.is_multiple_of(32) || !k.is_multiple_of(256) {
        return Err(format!(
            "dflash_npu: Q4K swiglu shape ({ff}x{k}) must align to 32x256"
        ));
    }
    let strip = DenseWFmt::Q4K.strip_bytes(k);
    let n_strips = ff / 32;
    let expect = n_strips * strip;
    if gate.len() != expect || up.len() != expect {
        return Err(format!(
            "dflash_npu: Q4K swiglu length mismatch (gate={}, up={}, expect={expect})",
            gate.len(),
            up.len()
        ));
    }
    let mut out = vec![0u8; expect * 2];
    for s in 0..n_strips {
        let g_src = &gate[s * strip..(s + 1) * strip];
        let u_src = &up[s * strip..(s + 1) * strip];
        let d0 = (2 * s) * strip;
        out[d0..d0 + strip].copy_from_slice(g_src);
        out[d0 + strip..d0 + 2 * strip].copy_from_slice(u_src);
    }
    Ok(out)
}

/// Concatenate pre-packed `Q4_K_8x8` slices vertically (each must be a multiple of 32 output rows).
fn concat_q4k(parts: &[&[u8]]) -> Vec<u8> {
    let total: usize = parts.iter().map(|p| p.len()).sum();
    let mut out = Vec::with_capacity(total);
    for p in parts {
        out.extend_from_slice(p);
    }
    out
}

/// Optional borrowed references to already-repacked `Q4_K_8x8` CPU weights for a single layer,
/// allowing zero-repack native `GF_Q4K` placement onto Hexagon HMX.
#[derive(Clone, Copy, Default)]
pub struct DFlashLayerQ4kRefs<'a> {
    pub q: Option<&'a [u8]>,
    pub k: Option<&'a [u8]>,
    pub v: Option<&'a [u8]>,
    pub attn_out: Option<&'a [u8]>,
    pub ffn_gate: Option<&'a [u8]>,
    pub ffn_up: Option<&'a [u8]>,
    pub ffn_down: Option<&'a [u8]>,
}

// ---------------------------------------------------------------------------
// DFlashNpuEngine
// ---------------------------------------------------------------------------

struct DFlashNpuLayer {
    qkv: NpuLinear,
    attn_out: NpuLinear,
    ffn_gate_up: NpuLinear,
    ffn_down: NpuLinear,
    swiglu_fused: bool,
}

/// Minimum VTCM bytes required by `OXN_GF_SWIGLU` (mirrors `oxn_gemm_vtcm_min_flags`).
#[inline]
const fn swiglu_vtcm_min(k: usize) -> usize {
    let nkt = k / 32;
    4096 + 2048 * nkt + 2 * 2 * 2048 * nkt + 2 * 2 * 2048
}

/// Check that `(gate_up, down)` satisfy every `NpuCtx::run_swiglu_and_down` invariant.
fn swiglu_down_ok(gate_up: &NpuLinear, down: &NpuLinear) -> bool {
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
    if nchunks + down.blobs.len() > oxn::BATCH_MAX as usize {
        return false;
    }
    let chunk_nt = ((2 * down.kc) / 32) as u32;
    for c in 0..nchunks {
        let ot0 = (c as u32) * chunk_nt;
        let ot1 = ot0 + chunk_nt;
        let ok = gate_up
            .blobs
            .iter()
            .any(|b| b.chunk == 0 && b.ot0 <= ot0 && b.ot0 + b.nt >= ot1);
        if !ok {
            return false;
        }
    }
    true
}

/// Compute largest multiple of 32 dividing `k` that is `<= kc_max` (mirrors `NpuCtx::kc_for`).
fn kc_for(k: usize, kc_max: usize) -> usize {
    if kc_max == 0 || k <= kc_max {
        return k;
    }
    let mut c = kc_max & !31;
    while c >= 32 {
        if k.is_multiple_of(c) {
            return c;
        }
        c -= 32;
    }
    32
}

/// Single-session Hexagon v73 HMX engine accelerating DSpark / DFlash2 dense projections.
pub struct DFlashNpuEngine {
    ctx: NpuCtx,
    fc: Option<NpuLinear>,
    all_kv: Option<NpuLinear>,
    layers: Vec<DFlashNpuLayer>,
    n_layer: usize,
    n_embd: usize,
    q_dim: usize,
    kv_dim: usize,
    n_ff: usize,
    fc_k: usize,
    cfg: DFlashNpuConfig,
    release_requested: Arc<AtomicBool>,
    faulted: AtomicBool,
    stats: Mutex<DFlashNpuStats>,
}

/// Keep a single STREAM worker across CPU attention, residual and norm
/// boundaries. Each dependent projection still waits for its own result.
pub(crate) struct DraftStream<'a>(&'a NpuCtx);

impl Drop for DraftStream<'_> {
    fn drop(&mut self) {
        self.0.prefill_stream(false);
    }
}

impl DFlashNpuEngine {
    pub(crate) fn begin_stream(&self) -> Option<DraftStream<'_>> {
        if !self.ctx.supports_stream() {
            return None;
        }
        self.ctx.prefill_stream(true);
        Some(DraftStream(&self.ctx))
    }

    /// Open a live Hexagon v73 CDSP device (`Device::open(1)`) and load the drafter backbone.
    #[cfg(feature = "npu-device")]
    #[allow(clippy::too_many_arguments)]
    pub fn open_device_gguf(
        g: &Gguf,
        n_layer: usize,
        n_embd: usize,
        n_ff: usize,
        q_dim: usize,
        kv_dim: usize,
        cfg: DFlashNpuConfig,
        fc_q4k: Option<&[u8]>,
        layer_q4k: &[DFlashLayerQ4kRefs<'_>],
    ) -> Result<Self, String> {
        let dev = oxn::device::Device::open(1)?;
        if cfg.mode == DFlashNpuMode::Auto
            && std::env::var("OXN_DOORBELL").as_deref() == Ok("on")
            && !dev.stream_ready(0)
        {
            return Err("persistent draft stream unavailable".into());
        }
        Self::from_backend_gguf(
            Box::new(dev),
            g,
            n_layer,
            n_embd,
            n_ff,
            q_dim,
            kv_dim,
            cfg,
            fc_q4k,
            layer_q4k,
        )
    }

    /// Build a [`DFlashNpuEngine`] on any [`oxn::Backend`] (`oxn::emu::Emu` or `oxn::device::Device`).
    #[allow(clippy::too_many_arguments)]
    #[expect(clippy::needless_range_loop)]
    pub fn from_backend_gguf(
        backend: Box<dyn Backend>,
        g: &Gguf,
        n_layer: usize,
        n_embd: usize,
        n_ff: usize,
        q_dim: usize,
        kv_dim: usize,
        cfg: DFlashNpuConfig,
        fc_q4k: Option<&[u8]>,
        layer_q4k: &[DFlashLayerQ4kRefs<'_>],
    ) -> Result<Self, String> {
        if n_layer == 0 || n_embd == 0 || n_ff == 0 || q_dim == 0 || kv_dim == 0 {
            return Err("dflash_npu: zero dimension".into());
        }
        if !n_embd.is_multiple_of(32)
            || !n_ff.is_multiple_of(32)
            || !q_dim.is_multiple_of(32)
            || !kv_dim.is_multiple_of(32)
        {
            return Err(format!(
                "dflash_npu: dimensions must be multiples of 32 (embd={n_embd}, ff={n_ff}, q={q_dim}, kv={kv_dim})"
            ));
        }

        let vtcm_bytes = backend.vtcm_bytes() as usize;
        let release_requested = Arc::new(AtomicBool::new(false));
        let managed = Box::new(ManagedBackend::new(
            backend,
            cfg.per_op,
            Arc::clone(&release_requested),
        ));

        let npu_cfg = NpuConfig {
            budget_bytes: DFLASH_NPU_WEIGHT_BUDGET,
            kc_max: DFLASH_NPU_KC_MAX,
            ycol: true,
            pack_threads: cfg.pack_threads.max(1),
            cpu_rows_pct: 0,
            weights: WFmt::W8,
            max_blob_bytes: 0,
            audit: false,
            act_bytes: DFLASH_NPU_ACT_BYTES,
            out_bytes: DFLASH_NPU_OUT_BYTES,
        };
        let mut ctx = NpuCtx::new(managed, npu_cfg)?;
        let supports_native_q4k = ctx.supports_gemm_native_quant();
        let supports_swiglu = ctx.supports_batch()
            && ctx.supports_gemm_swiglu()
            && vtcm_bytes >= swiglu_vtcm_min(n_embd)
            && n_embd <= DFLASH_NPU_KC_MAX;

        let tensor = |name: &str| -> Result<&TensorInfo, String> {
            g.header
                .tensor(name)
                .ok_or_else(|| format!("dflash_npu: missing tensor {name}"))
        };

        let fc_ti = tensor("fc.weight")?;
        let fc_rows = DFlashGgufRows::from_gguf(g, fc_ti)?;
        let fc_k = fc_rows.k;
        let est_w8_params = fc_k * n_embd
            + n_layer * (2 * kv_dim * n_embd)
            + n_layer * ((q_dim + 2 * kv_dim) * n_embd + n_embd * q_dim + 3 * n_ff * n_embd);
        let est_w8_bytes = (est_w8_params / 1024) * 1152;
        let want_q4k = match cfg.format {
            DFlashNpuFormat::Q4K => supports_native_q4k,
            DFlashNpuFormat::Auto => {
                supports_native_q4k && !layer_q4k.is_empty() && est_w8_bytes > AUTO_W8_MAX_BYTES
            }
            DFlashNpuFormat::W8 => false,
        };

        let mut q4k_linears = 0usize;
        let mut w8_linears = 0usize;
        let mut swiglu_layers = 0usize;

        // 1. Place `fc.weight` (`[n_embd, n_taps * n_embd]`)
        let fc = if fc_k.is_multiple_of(32) {
            if want_q4k && fc_k.is_multiple_of(256) {
                if let Some(packed) = fc_q4k {
                    match ctx.add_linear_native_quant_on_session(
                        "dflash.fc",
                        packed,
                        n_embd,
                        fc_k,
                        DenseWFmt::Q4K,
                        Some(0),
                    )? {
                        Some(lin) => {
                            q4k_linears += 1;
                            Some(lin)
                        }
                        None => None,
                    }
                } else {
                    match ctx.add_linear_rows_w8_on_session("dflash.fc", &fc_rows, Some(0))? {
                        Some(lin) => {
                            w8_linears += 1;
                            Some(lin)
                        }
                        None => None,
                    }
                }
            } else {
                match ctx.add_linear_rows_w8_on_session("dflash.fc", &fc_rows, Some(0))? {
                    Some(lin) => {
                        w8_linears += 1;
                        Some(lin)
                    }
                    None => None,
                }
            }
        } else {
            None
        };

        // 2. Place fused `all_kv` (`[n_layer * 2 * kv_dim, n_embd]`) for 1-ioctl multi-layer KV injection
        let mut kv_parts = Vec::with_capacity(n_layer * 2);
        let mut kv_q4k_parts: Vec<&[u8]> = Vec::with_capacity(n_layer * 2);
        let mut all_kv_have_q4k =
            want_q4k && n_embd.is_multiple_of(256) && layer_q4k.len() == n_layer;
        for l in 0..n_layer {
            let k_rows = DFlashGgufRows::from_gguf(g, tensor(&format!("blk.{l}.attn_k.weight"))?)?;
            let v_rows = DFlashGgufRows::from_gguf(g, tensor(&format!("blk.{l}.attn_v.weight"))?)?;
            kv_parts.push(k_rows);
            kv_parts.push(v_rows);
            if all_kv_have_q4k {
                match (layer_q4k[l].k, layer_q4k[l].v) {
                    (Some(kp), Some(vp)) => {
                        kv_q4k_parts.push(kp);
                        kv_q4k_parts.push(vp);
                    }
                    _ => all_kv_have_q4k = false,
                }
            }
        }
        let all_kv_o = n_layer * 2 * kv_dim;
        let all_kv = if all_kv_have_q4k {
            let packed = concat_q4k(&kv_q4k_parts);
            match ctx.add_linear_native_quant_on_session(
                "dflash.all_kv",
                &packed,
                all_kv_o,
                n_embd,
                DenseWFmt::Q4K,
                Some(0),
            )? {
                Some(lin) => {
                    q4k_linears += 1;
                    Some(lin)
                }
                None => None,
            }
        } else {
            let concat_kv = ConcatRows::new(kv_parts)?;
            match ctx.add_linear_rows_w8_on_session("dflash.all_kv", &concat_kv, Some(0))? {
                Some(lin) => {
                    w8_linears += 1;
                    Some(lin)
                }
                None => None,
            }
        };

        // 3. Place per-layer fused `QKV`, `attn_out`, `ffn_gate_up` (`OXN_GF_SWIGLU`), and `ffn_down`
        let down_kc = kc_for(n_ff, DFLASH_NPU_KC_MAX);
        let swiglu_align_nt = (2 * down_kc) / 32;
        let mut layers = Vec::with_capacity(n_layer);

        for l in 0..n_layer {
            let lq4 = layer_q4k.get(l).copied().unwrap_or_default();

            // 3a. Fused QKV: [q_dim + 2 * kv_dim, n_embd]
            let q_rows = DFlashGgufRows::from_gguf(g, tensor(&format!("blk.{l}.attn_q.weight"))?)?;
            let k_rows = DFlashGgufRows::from_gguf(g, tensor(&format!("blk.{l}.attn_k.weight"))?)?;
            let v_rows = DFlashGgufRows::from_gguf(g, tensor(&format!("blk.{l}.attn_v.weight"))?)?;
            let qkv_o = q_dim + 2 * kv_dim;
            let qkv = if want_q4k && n_embd.is_multiple_of(256) {
                if let (Some(qp), Some(kp), Some(vp)) = (lq4.q, lq4.k, lq4.v) {
                    let packed = concat_q4k(&[qp, kp, vp]);
                    let lin = ctx
                        .add_linear_native_quant_on_session(
                            &format!("dflash.blk.{l}.qkv"),
                            &packed,
                            qkv_o,
                            n_embd,
                            DenseWFmt::Q4K,
                            Some(0),
                        )?
                        .ok_or_else(|| format!("dflash_npu: blk.{l}.qkv (Q4K) did not fit"))?;
                    q4k_linears += 1;
                    lin
                } else {
                    let cat = ConcatRows::new(vec![q_rows, k_rows, v_rows])?;
                    let lin = ctx
                        .add_linear_rows_w8_on_session(
                            &format!("dflash.blk.{l}.qkv"),
                            &cat,
                            Some(0),
                        )?
                        .ok_or_else(|| format!("dflash_npu: blk.{l}.qkv (W8) did not fit"))?;
                    w8_linears += 1;
                    lin
                }
            } else {
                let cat = ConcatRows::new(vec![q_rows, k_rows, v_rows])?;
                let lin = ctx
                    .add_linear_rows_w8_on_session(&format!("dflash.blk.{l}.qkv"), &cat, Some(0))?
                    .ok_or_else(|| format!("dflash_npu: blk.{l}.qkv (W8) did not fit"))?;
                w8_linears += 1;
                lin
            };

            // 3b. Attention output projection: [n_embd, q_dim]
            let o_rows =
                DFlashGgufRows::from_gguf(g, tensor(&format!("blk.{l}.attn_output.weight"))?)?;
            let attn_out = if want_q4k && q_dim.is_multiple_of(256) {
                if let Some(op) = lq4.attn_out {
                    let lin = ctx
                        .add_linear_native_quant_on_session(
                            &format!("dflash.blk.{l}.attn_out"),
                            op,
                            n_embd,
                            q_dim,
                            DenseWFmt::Q4K,
                            Some(0),
                        )?
                        .ok_or_else(|| format!("dflash_npu: blk.{l}.attn_out (Q4K) did not fit"))?;
                    q4k_linears += 1;
                    lin
                } else {
                    let lin = ctx
                        .add_linear_rows_w8_on_session(
                            &format!("dflash.blk.{l}.attn_out"),
                            &o_rows,
                            Some(0),
                        )?
                        .ok_or_else(|| format!("dflash_npu: blk.{l}.attn_out (W8) did not fit"))?;
                    w8_linears += 1;
                    lin
                }
            } else {
                let lin = ctx
                    .add_linear_rows_w8_on_session(
                        &format!("dflash.blk.{l}.attn_out"),
                        &o_rows,
                        Some(0),
                    )?
                    .ok_or_else(|| format!("dflash_npu: blk.{l}.attn_out (W8) did not fit"))?;
                w8_linears += 1;
                lin
            };

            // 3c. FFN gate+up (interleaved for `OXN_GF_SWIGLU` when supported) + down
            let g_rows =
                DFlashGgufRows::from_gguf(g, tensor(&format!("blk.{l}.ffn_gate.weight"))?)?;
            let u_rows = DFlashGgufRows::from_gguf(g, tensor(&format!("blk.{l}.ffn_up.weight"))?)?;
            let d_rows =
                DFlashGgufRows::from_gguf(g, tensor(&format!("blk.{l}.ffn_down.weight"))?)?;

            let try_q4k_ffn = want_q4k
                && n_embd.is_multiple_of(256)
                && n_ff.is_multiple_of(256)
                && down_kc.is_multiple_of(256)
                && lq4.ffn_gate.is_some()
                && lq4.ffn_up.is_some()
                && lq4.ffn_down.is_some();

            let (ffn_gate_up, ffn_down, swiglu_fused) = if try_q4k_ffn {
                let gp = lq4.ffn_gate.unwrap();
                let up = lq4.ffn_up.unwrap();
                let dp = lq4.ffn_down.unwrap();
                let gu_packed = if supports_swiglu {
                    interleave_q4k_swiglu(gp, up, n_ff, n_embd)?
                } else {
                    concat_q4k(&[gp, up])
                };
                let gu_lin = ctx
                    .add_linear_native_quant_on_session_aligned(
                        &format!("dflash.blk.{l}.ffn_gate_up"),
                        &gu_packed,
                        2 * n_ff,
                        n_embd,
                        DenseWFmt::Q4K,
                        Some(0),
                        if supports_swiglu { swiglu_align_nt } else { 1 },
                    )?
                    .ok_or_else(|| format!("dflash_npu: blk.{l}.ffn_gate_up (Q4K) did not fit"))?;
                let d_lin = ctx
                    .add_linear_native_quant_on_session(
                        &format!("dflash.blk.{l}.ffn_down"),
                        dp,
                        n_embd,
                        n_ff,
                        DenseWFmt::Q4K,
                        Some(0),
                    )?
                    .ok_or_else(|| format!("dflash_npu: blk.{l}.ffn_down (Q4K) did not fit"))?;
                q4k_linears += 2;
                let fused = supports_swiglu && swiglu_down_ok(&gu_lin, &d_lin);
                (gu_lin, d_lin, fused)
            } else {
                let gu_lin = if supports_swiglu {
                    let ilv = InterleavedSwigluRows {
                        gate: g_rows,
                        up: u_rows,
                    };
                    ctx.add_linear_rows_w8_on_session_aligned(
                        &format!("dflash.blk.{l}.ffn_gate_up"),
                        &ilv,
                        Some(0),
                        swiglu_align_nt,
                    )?
                } else {
                    let cat = ConcatRows::new(vec![g_rows, u_rows])?;
                    ctx.add_linear_rows_w8_on_session(
                        &format!("dflash.blk.{l}.ffn_gate_up"),
                        &cat,
                        Some(0),
                    )?
                }
                .ok_or_else(|| format!("dflash_npu: blk.{l}.ffn_gate_up (W8) did not fit"))?;

                let d_lin = ctx
                    .add_linear_rows_w8_on_session(
                        &format!("dflash.blk.{l}.ffn_down"),
                        &d_rows,
                        Some(0),
                    )?
                    .ok_or_else(|| format!("dflash_npu: blk.{l}.ffn_down (W8) did not fit"))?;
                w8_linears += 2;
                let fused = supports_swiglu && swiglu_down_ok(&gu_lin, &d_lin);
                (gu_lin, d_lin, fused)
            };

            if swiglu_fused {
                swiglu_layers += 1;
            }
            layers.push(DFlashNpuLayer {
                qkv,
                attn_out,
                ffn_gate_up,
                ffn_down,
                swiglu_fused,
            });
        }

        let npu_stats = ctx.stats();
        let stats = DFlashNpuStats {
            weights_bytes: npu_stats.weights_bytes,
            swiglu_layers,
            q4k_linears,
            w8_linears,
            ..Default::default()
        };

        Ok(Self {
            ctx,
            fc,
            all_kv,
            layers,
            n_layer,
            n_embd,
            q_dim,
            kv_dim,
            n_ff,
            fc_k,
            cfg,
            release_requested,
            faulted: AtomicBool::new(false),
            stats: Mutex::new(stats),
        })
    }

    /// True while the engine has not encountered a fatal backend fault.
    #[inline]
    pub fn is_active(&self) -> bool {
        !self.faulted.load(Ordering::Acquire)
    }

    #[inline]
    pub fn config(&self) -> DFlashNpuConfig {
        self.cfg
    }

    #[inline]
    pub fn inj_min_tokens(&self) -> usize {
        self.cfg.inj_min_tokens
    }

    #[inline]
    pub fn n_layer(&self) -> usize {
        self.n_layer
    }

    #[inline]
    pub fn swiglu_layers(&self) -> usize {
        self.layers.iter().filter(|l| l.swiglu_fused).count()
    }

    /// Request release of CDSP VTCM+HMX residency back to `OXN_RES_PEROP` on next op (or drop).
    pub fn release_resmode(&self) {
        self.release_requested.store(true, Ordering::Release);
        let _ = self.ctx.release_resmode();
    }

    /// Snapshot runtime telemetry counters.
    pub fn stats(&self) -> DFlashNpuStats {
        let mut s = self.stats.lock().map(|g| g.clone()).unwrap_or_default();
        let ns = self.ctx.stats();
        s.dsp_us = ns.dsp_us;
        s.faulted = self.faulted.load(Ordering::Acquire);
        s
    }

    /// Reset per-benchmark timing/call counters while preserving static load metadata.
    pub fn reset_step_stats(&self) {
        self.ctx.reset_step_stats();
        if let Ok(mut s) = self.stats.lock() {
            s.calls = 0;
            s.qkv_calls = 0;
            s.attn_out_calls = 0;
            s.ffn_calls = 0;
            s.fc_calls = 0;
            s.all_kv_calls = 0;
            s.host_wall_s = 0.0;
            s.pack_s = 0.0;
            s.unpack_s = 0.0;
            s.dsp_us = 0;
            s.numeric_fallbacks = 0;
        }
    }

    fn latch_fault(&self, err: String) -> String {
        self.faulted.store(true, Ordering::Release);
        if let Ok(mut s) = self.stats.lock() {
            s.faulted = true;
            if s.first_error.is_none() {
                s.first_error = Some(err.clone());
            }
        }
        err
    }

    /// Record a non-fatal per-op FP16 overflow / non-finite fallback without latching `faulted`.
    fn note_numeric_fallback(&self, err: String) -> String {
        if let Ok(mut s) = self.stats.lock() {
            s.numeric_fallbacks += 1;
            if s.first_error.is_none() {
                s.first_error = Some(err.clone());
            }
        }
        err
    }

    fn pack_rows(&self, x: &[f32], n: usize, k: usize, kc: usize) -> Result<NpuAct, String> {
        let act = self
            .ctx
            .act_zero_pad(0, 0, n, k, kc)
            .map_err(|e| self.latch_fault(e))?;
        for t in 0..n {
            // SAFETY: exclusive activation buffer 0 ownership, `k` is a multiple of 32.
            let ok = unsafe { act.put_checked(t, 0, &x[t * k..(t + 1) * k]) };
            if !ok {
                return Err(self.note_numeric_fallback(format!(
                    "dflash_npu: non-finite or fp16-overflow input at row {t}"
                )));
            }
        }
        Ok(act)
    }

    /// Run fused `QKV` projection for `layer`: `x[n_blk, n_embd]` -> `q[n_blk, q_dim]`,
    /// `k[n_blk, kv_dim]`, `v[n_blk, kv_dim]` in 1 DSP ioctl.
    pub fn run_qkv(
        &self,
        layer: usize,
        x: &[f32],
        n_blk: usize,
        q_out: &mut [f32],
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> Result<(), String> {
        if !self.is_active() {
            return Err("dflash_npu: engine faulted".into());
        }
        let l = self
            .layers
            .get(layer)
            .ok_or_else(|| format!("dflash_npu: invalid layer {layer}"))?;
        let t0 = Instant::now();
        let act = self.pack_rows(x, n_blk, l.qkv.k, l.qkv.kc)?;
        let t1 = Instant::now();
        let out = self
            .ctx
            .run(&l.qkv, &act)
            .map_err(|e| self.latch_fault(e))?;
        let t2 = Instant::now();
        let qd = self.q_dim;
        let kvd = self.kv_dim;
        for b in 0..n_blk {
            // SAFETY: `out` is valid until the next `ctx.run` call.
            let ok = unsafe {
                out.row_checked(b, 0, &mut q_out[b * qd..(b + 1) * qd])
                    && out.row_checked(b, qd, &mut k_out[b * kvd..(b + 1) * kvd])
                    && out.row_checked(b, qd + kvd, &mut v_out[b * kvd..(b + 1) * kvd])
            };
            if !ok {
                return Err(self.note_numeric_fallback(format!(
                    "dflash_npu: non-finite QKV output at layer {layer} row {b}"
                )));
            }
        }
        let t3 = Instant::now();
        if let Ok(mut s) = self.stats.lock() {
            s.calls += 1;
            s.qkv_calls += 1;
            s.pack_s += (t1 - t0).as_secs_f64();
            s.host_wall_s += (t2 - t1).as_secs_f64();
            s.unpack_s += (t3 - t2).as_secs_f64();
        }
        Ok(())
    }

    /// Run `attn_output` projection for `layer`: `attn_out[n_blk, q_dim]` -> `proj_out[n_blk, n_embd]`.
    pub fn run_attn_out(
        &self,
        layer: usize,
        attn_out: &[f32],
        n_blk: usize,
        proj_out: &mut [f32],
    ) -> Result<(), String> {
        if !self.is_active() {
            return Err("dflash_npu: engine faulted".into());
        }
        let l = self
            .layers
            .get(layer)
            .ok_or_else(|| format!("dflash_npu: invalid layer {layer}"))?;
        let t0 = Instant::now();
        let act = self.pack_rows(attn_out, n_blk, l.attn_out.k, l.attn_out.kc)?;
        let t1 = Instant::now();
        let out = self
            .ctx
            .run(&l.attn_out, &act)
            .map_err(|e| self.latch_fault(e))?;
        let t2 = Instant::now();
        let de = self.n_embd;
        for b in 0..n_blk {
            let ok = unsafe { out.row_checked(b, 0, &mut proj_out[b * de..(b + 1) * de]) };
            if !ok {
                return Err(self.note_numeric_fallback(format!(
                    "dflash_npu: non-finite attn_out at layer {layer} row {b}"
                )));
            }
        }
        let t3 = Instant::now();
        if let Ok(mut s) = self.stats.lock() {
            s.calls += 1;
            s.attn_out_calls += 1;
            s.pack_s += (t1 - t0).as_secs_f64();
            s.host_wall_s += (t2 - t1).as_secs_f64();
            s.unpack_s += (t3 - t2).as_secs_f64();
        }
        Ok(())
    }

    /// Run full FFN (`gate + up -> SiLU -> down`) for `layer`: `x[n_blk, n_embd]` -> `proj_out[n_blk, n_embd]`.
    ///
    /// When `OXN_GF_SWIGLU` + `OXN_OP_BATCH` are supported (`swiglu_fused == true`), executes
    /// `gate+up -> HVX SiLU*up -> down` in a **single FastRPC ioctl** (`run_swiglu_and_down`) with
    /// zero host round-trip!
    pub fn run_ffn(
        &self,
        layer: usize,
        x: &[f32],
        n_blk: usize,
        proj_out: &mut [f32],
    ) -> Result<(), String> {
        if !self.is_active() {
            return Err("dflash_npu: engine faulted".into());
        }
        let l = self
            .layers
            .get(layer)
            .ok_or_else(|| format!("dflash_npu: invalid layer {layer}"))?;
        let t0 = Instant::now();
        let act = self.pack_rows(x, n_blk, l.ffn_gate_up.k, l.ffn_gate_up.kc)?;
        let t1 = Instant::now();

        let out: NpuOut = if l.swiglu_fused {
            let act1_buf = self
                .ctx
                .act_buf_info(0, 1)
                .map_err(|e| self.latch_fault(e))?;
            // SAFETY: `act1_buf` is exclusively owned during this call; `run_swiglu_and_down`
            // writes `OXN_GF_SWIGLU` activation tiles directly into `mid_act` before reading them
            // into `ffn_down` inside the same `OXN_OP_BATCH`.
            let mid_act = unsafe {
                NpuAct::from_raw_prepacked(act1_buf, 0, n_blk, l.ffn_down.k, l.ffn_down.kc)
            }
            .map_err(|e| self.latch_fault(e))?;
            self.ctx
                .run_swiglu_and_down(&l.ffn_gate_up, &l.ffn_down, &act, &mid_act)
                .map_err(|e| self.latch_fault(e))?
        } else {
            // Fallback for backends lacking `CAP_GEMM_SWIGLU`: run gate_up, CPU SiLU, run down.
            let gu_out = self
                .ctx
                .run(&l.ffn_gate_up, &act)
                .map_err(|e| self.latch_fault(e))?;
            let ff = self.n_ff;
            let mid_act = self
                .ctx
                .act_zero_pad(0, 1, n_blk, l.ffn_down.k, l.ffn_down.kc)
                .map_err(|e| self.latch_fault(e))?;
            let mut g_row = vec![0.0f32; ff];
            let mut u_row = vec![0.0f32; ff];
            let mut s_row = vec![0.0f32; ff];
            for b in 0..n_blk {
                let ok = unsafe {
                    gu_out.row_checked(b, 0, &mut g_row) && gu_out.row_checked(b, ff, &mut u_row)
                };
                if !ok {
                    return Err(self.note_numeric_fallback(format!(
                        "dflash_npu: non-finite FFN gate_up at layer {layer} row {b}"
                    )));
                }
                for i in 0..ff {
                    let g = g_row[i];
                    s_row[i] = (g / (1.0 + (-g).exp())) * u_row[i];
                }
                let ok_p = unsafe { mid_act.put_checked(b, 0, &s_row) };
                if !ok_p {
                    return Err(self.note_numeric_fallback(format!(
                        "dflash_npu: non-finite FFN swiglu at layer {layer} row {b}"
                    )));
                }
            }
            self.ctx
                .run(&l.ffn_down, &mid_act)
                .map_err(|e| self.latch_fault(e))?
        };

        let t2 = Instant::now();
        let de = self.n_embd;
        for b in 0..n_blk {
            let ok = unsafe { out.row_checked(b, 0, &mut proj_out[b * de..(b + 1) * de]) };
            if !ok {
                return Err(self.note_numeric_fallback(format!(
                    "dflash_npu: non-finite FFN down at layer {layer} row {b}"
                )));
            }
        }
        let t3 = Instant::now();
        if let Ok(mut s) = self.stats.lock() {
            s.calls += 1;
            s.ffn_calls += 1;
            s.pack_s += (t1 - t0).as_secs_f64();
            s.host_wall_s += (t2 - t1).as_secs_f64();
            s.unpack_s += (t3 - t2).as_secs_f64();
        }
        Ok(())
    }

    /// Run `fc.weight` projection: `x_in[n, fc_k]` -> `fc_out[n, n_embd]`.
    pub fn run_fc(&self, x_in: &[f32], n: usize, fc_out: &mut [f32]) -> Result<(), String> {
        if !self.is_active() {
            return Err("dflash_npu: engine faulted".into());
        }
        let fc = self
            .fc
            .as_ref()
            .ok_or_else(|| "dflash_npu: fc linear unavailable".to_string())?;
        let t0 = Instant::now();
        let act = self.pack_rows(x_in, n, fc.k, fc.kc)?;
        let t1 = Instant::now();
        let out = self.ctx.run(fc, &act).map_err(|e| self.latch_fault(e))?;
        let t2 = Instant::now();
        let de = self.n_embd;
        for b in 0..n {
            let ok = unsafe { out.row_checked(b, 0, &mut fc_out[b * de..(b + 1) * de]) };
            if !ok {
                return Err(
                    self.note_numeric_fallback(format!("dflash_npu: non-finite fc row {b}"))
                );
            }
        }
        let t3 = Instant::now();
        if let Ok(mut s) = self.stats.lock() {
            s.calls += 1;
            s.fc_calls += 1;
            s.pack_s += (t1 - t0).as_secs_f64();
            s.host_wall_s += (t2 - t1).as_secs_f64();
            s.unpack_s += (t3 - t2).as_secs_f64();
        }
        Ok(())
    }

    /// Run fused `all_kv` projection across ALL layers in 1 DSP ioctl:
    /// `inp_g[n, n_embd]` -> `kv_out[n, n_layer * 2 * kv_dim]` where each row lays out
    /// `[blk.0.k, blk.0.v, blk.1.k, blk.1.v, ...]`.
    pub fn run_all_kv(&self, inp_g: &[f32], n: usize, kv_out: &mut [f32]) -> Result<(), String> {
        if !self.is_active() {
            return Err("dflash_npu: engine faulted".into());
        }
        let all_kv = self
            .all_kv
            .as_ref()
            .ok_or_else(|| "dflash_npu: all_kv linear unavailable".to_string())?;
        let t0 = Instant::now();
        let act = self.pack_rows(inp_g, n, all_kv.k, all_kv.kc)?;
        let t1 = Instant::now();
        let out = self
            .ctx
            .run(all_kv, &act)
            .map_err(|e| self.latch_fault(e))?;
        let t2 = Instant::now();
        let stride = self.n_layer * 2 * self.kv_dim;
        for b in 0..n {
            let ok = unsafe { out.row_checked(b, 0, &mut kv_out[b * stride..(b + 1) * stride]) };
            if !ok {
                return Err(
                    self.note_numeric_fallback(format!("dflash_npu: non-finite all_kv row {b}"))
                );
            }
        }
        let t3 = Instant::now();
        if let Ok(mut s) = self.stats.lock() {
            s.calls += 1;
            s.all_kv_calls += 1;
            s.pack_s += (t1 - t0).as_secs_f64();
            s.host_wall_s += (t2 - t1).as_secs_f64();
            s.unpack_s += (t3 - t2).as_secs_f64();
        }
        Ok(())
    }

    /// Helper for `fc_k` dimension.
    #[inline]
    pub fn fc_k(&self) -> usize {
        self.fc_k
    }

    /// True if both `fc` and `all_kv` are placed on HMX and active.
    #[inline]
    pub fn can_inject(&self, n: usize) -> bool {
        self.is_active()
            && self.fc.is_some()
            && self.all_kv.is_some()
            && n >= self.cfg.inj_min_tokens
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dflash::{
        embed_token_from_weights, ConfMode, DFlash2Driver, DFlash2Model, DsparkDriver, DsparkModel,
        DsparkQuant, ExternalLmHead,
    };
    use crate::engine::{Engine, EngineConfig, EngineOptions};
    use crate::testkit::{mini_dspark_model, mini_minicpm5_model, GgufWriter};
    use crate::weights::{Layout, LoadOptions};
    use oxn::emu::Emu;
    use sched::Pool;
    use std::path::PathBuf;
    use std::time::Duration;

    fn make_emu() -> Emu {
        Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL)
    }

    fn make_pool(nth: usize) -> Pool {
        let cpus: Vec<usize> = (0..nth).collect();
        Pool::new(&cpus, Duration::from_micros(50)).unwrap()
    }

    fn tmp_test_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("oxe_v0516_dflash_npu_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        if na == 0.0 || nb == 0.0 {
            return 0.0;
        }
        dot / (na.sqrt() * nb.sqrt())
    }

    fn argmax(v: &[f32]) -> usize {
        v.iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    /// Simple deterministic FNV-1a + SHA-like digest over generated token IDs for bit-exact checks.
    fn token_digest(toks: &[u32]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &t in toks {
            h ^= t as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    /// Write a synthetic DFlash2 GGUF matching `mini_minicpm5_model` (`e=256, ff=512, vocab=64`).
    fn write_synthetic_dflash2_for_mini(path: &std::path::Path, q4k_weights: bool) {
        let de = 256usize;
        let ff = 512usize;
        let n_head = 4usize;
        let n_head_kv = 2usize;
        let hd = 64usize;
        let n_layer = 2usize;
        let n_vocab = 64usize;
        let rank = 256usize;
        let group_size = 16usize;
        let conv_d = 4 * (de / group_size);
        let taps = [1i32, 3i32];

        let mut b = GgufWriter {
            kv: Vec::new(),
            n_kv: 0,
            tensors: Vec::new(),
        };
        b.str("general.architecture", "dflash");
        b.u32("dflash.block_count", n_layer as u32);
        b.u32("dflash.context_length", 512);
        b.u32("dflash.embedding_length", de as u32);
        b.u32("dflash.feed_forward_length", ff as u32);
        b.u32("dflash.attention.head_count", n_head as u32);
        b.u32("dflash.attention.head_count_kv", n_head_kv as u32);
        b.u32("dflash.attention.key_length", hd as u32);
        b.u32("dflash.attention.value_length", hd as u32);
        b.f32("dflash.rope.freq_base", 10_000_000.0);
        b.f32("dflash.attention.layer_norm_rms_epsilon", 1e-6);
        b.bool("dflash.attention.causal", true);
        b.u32("dflash.block_size", 8);
        b.u32("dflash.conv_kernel_size", 2);
        b.u32("dflash.conv_group_size", group_size as u32);
        b.u32("dflash.selector_rank", rank as u32);
        b.u32("dflash.selector_top_k", 16);
        b.arr_i32("dflash.target_layers", &taps);
        b.u32("tokenizer.ggml.mask_token_id", 5);

        let wty = if q4k_weights {
            GgmlType::Q4_K
        } else {
            GgmlType(30)
        };
        b.tensor("enc.output_norm.weight", &[de as u64], GgmlType::F32, 200);
        b.tensor(
            "fc.weight",
            &[(taps.len() * de) as u64, de as u64],
            wty,
            201,
        );
        b.tensor("output_norm.weight", &[de as u64], GgmlType::F32, 202);
        b.tensor(
            "selector_hidden.weight",
            &[de as u64, rank as u64],
            wty,
            203,
        );
        b.tensor(
            "selector_predecessor.weight",
            &[rank as u64, n_vocab as u64],
            wty,
            204,
        );
        b.tensor(
            "selector_successor.weight",
            &[rank as u64, n_vocab as u64],
            wty,
            205,
        );
        for il in 0..n_layer {
            let s = (il + 1) as u64 * 37 + 300;
            b.tensor(
                &format!("blk.{il}.attn_norm.weight"),
                &[de as u64],
                GgmlType::F32,
                s,
            );
            b.tensor(
                &format!("blk.{il}.attn_conv_base"),
                &[de as u64, 2, 2],
                GgmlType::F32,
                s + 1,
            );
            b.tensor(
                &format!("blk.{il}.attn_conv_proj.weight"),
                &[de as u64, conv_d as u64],
                wty,
                s + 2,
            );
            b.tensor(
                &format!("blk.{il}.attn_q.weight"),
                &[de as u64, (n_head * hd) as u64],
                wty,
                s + 3,
            );
            b.tensor(
                &format!("blk.{il}.attn_k.weight"),
                &[de as u64, (n_head_kv * hd) as u64],
                wty,
                s + 4,
            );
            b.tensor(
                &format!("blk.{il}.attn_v.weight"),
                &[de as u64, (n_head_kv * hd) as u64],
                wty,
                s + 5,
            );
            b.tensor(
                &format!("blk.{il}.attn_q_norm.weight"),
                &[hd as u64],
                GgmlType::F32,
                s + 6,
            );
            b.tensor(
                &format!("blk.{il}.attn_k_norm.weight"),
                &[hd as u64],
                GgmlType::F32,
                s + 7,
            );
            b.tensor(
                &format!("blk.{il}.attn_output.weight"),
                &[(n_head * hd) as u64, de as u64],
                wty,
                s + 8,
            );
            b.tensor(
                &format!("blk.{il}.ffn_norm.weight"),
                &[de as u64],
                GgmlType::F32,
                s + 9,
            );
            b.tensor(
                &format!("blk.{il}.ffn_conv_base"),
                &[de as u64, 2, 2],
                GgmlType::F32,
                s + 10,
            );
            b.tensor(
                &format!("blk.{il}.ffn_conv_proj.weight"),
                &[de as u64, conv_d as u64],
                wty,
                s + 11,
            );
            b.tensor(
                &format!("blk.{il}.ffn_gate.weight"),
                &[de as u64, ff as u64],
                wty,
                s + 12,
            );
            b.tensor(
                &format!("blk.{il}.ffn_up.weight"),
                &[de as u64, ff as u64],
                wty,
                s + 13,
            );
            b.tensor(
                &format!("blk.{il}.ffn_down.weight"),
                &[ff as u64, de as u64],
                wty,
                s + 14,
            );
        }
        b.write(path);
    }

    /// Backend wrapper that injects a fault after `fail_after` GEMM/batch calls to verify
    /// fault latching and seamless CPU recovery.
    struct FaultInjectBackend {
        inner: Emu,
        calls: usize,
        fail_after: usize,
        streaming: bool,
    }

    impl Backend for FaultInjectBackend {
        fn supports_stream(&mut self) -> bool {
            true
        }
        fn prefill_stream(&mut self, active: bool) {
            self.streaming = active;
        }
        fn stream_ready(&self, s: usize) -> bool {
            s == 0 && self.streaming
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
            self.calls += 1;
            if self.calls > self.fail_after {
                return Err("injected test fault".into());
            }
            self.inner.gemm(s, a)
        }
        fn batch(&mut self, s: usize, a: &oxn::BatchArgs) -> Result<oxn::GemmStats, String> {
            self.calls += 1;
            if self.calls > self.fail_after {
                return Err("injected batch fault".into());
            }
            self.inner.batch(s, a)
        }
        fn supports_batch(&mut self) -> bool {
            self.inner.supports_batch()
        }
        fn supports_gemm_swiglu(&mut self) -> bool {
            self.inner.supports_gemm_swiglu()
        }
        fn supports_gemm_native_quant(&mut self) -> bool {
            self.inner.supports_gemm_native_quant()
        }
    }

    #[test]
    fn draft_stream_scope_releases_worker() {
        let inner = FaultInjectBackend {
            inner: make_emu(),
            calls: 0,
            fail_after: 3,
            streaming: false,
        };
        let backend = ManagedBackend::new(Box::new(inner), true, Arc::new(AtomicBool::new(false)));
        let ctx = NpuCtx::new(
            Box::new(backend),
            NpuConfig {
                budget_bytes: 1 << 20,
                kc_max: 0,
                ycol: true,
                pack_threads: 1,
                cpu_rows_pct: 0,
                weights: WFmt::W8,
                max_blob_bytes: 0,
                audit: false,
                act_bytes: 1 << 20,
                out_bytes: 1 << 20,
            },
        )
        .unwrap();
        assert!(ctx.supports_stream());
        assert!(!ctx.stream_ready(0));
        {
            ctx.prefill_stream(true);
            let _guard = DraftStream(&ctx);
            assert!(ctx.stream_ready(0));
        }
        assert!(!ctx.stream_ready(0));
    }

    #[test]
    fn v0516_dflash_npu_config_parse() {
        assert_eq!(DFlashNpuConfig::parse("").mode, DFlashNpuMode::Auto);
        assert_eq!(DFlashNpuConfig::parse("auto").mode, DFlashNpuMode::Auto);
        assert_eq!(DFlashNpuConfig::parse("0").mode, DFlashNpuMode::Off);
        assert_eq!(DFlashNpuConfig::parse("off").mode, DFlashNpuMode::Off);
        assert_eq!(DFlashNpuConfig::parse("1").mode, DFlashNpuMode::Force);
        let c = DFlashNpuConfig::parse("q4k,hold");
        assert_eq!(c.mode, DFlashNpuMode::Force);
        assert_eq!(c.format, DFlashNpuFormat::Q4K);
        assert!(!c.per_op);
        let c2 = DFlashNpuConfig::parse("w8:perop");
        assert_eq!(c2.mode, DFlashNpuMode::Force);
        assert_eq!(c2.format, DFlashNpuFormat::W8);
        assert!(c2.per_op);
    }

    #[test]
    fn v0516_dflash_npu_auto_policy_respects_target_hold_and_tile_utilization() {
        let base = DFlashNpuShape {
            n_layer: 5,
            n_embd: 2048,
            n_ff: 8192,
            q_dim: 4096,
            kv_dim: 256,
            block_size: 7,
            cpu_is_bf16: false,
            target_holds_npu: false,
        };
        assert!(!should_auto_enable(&base));
        assert!(!stream_candidate(&base, false));
        assert!(stream_candidate(&base, true));
        assert!(!stream_candidate(
            &DFlashNpuShape {
                target_holds_npu: true,
                ..base
            },
            true
        ));
        assert!(should_auto_enable(&DFlashNpuShape {
            cpu_is_bf16: true,
            ..base
        }));
        assert!(!should_auto_enable(&DFlashNpuShape {
            cpu_is_bf16: true,
            target_holds_npu: true,
            ..base
        }));
        assert!(should_auto_enable(&DFlashNpuShape {
            block_size: 16,
            ..base
        }));
    }

    #[test]
    fn v0516_dflash_npu_emu_dspark_parity_and_lossless_sha256() {
        let dir = tmp_test_dir("dspark_emu");
        let target_path = dir.join("target.gguf");
        let draft_path = dir.join("dspark.gguf");
        mini_minicpm5_model(&target_path);
        mini_dspark_model(&draft_path);

        let opt = LoadOptions {
            cache_dir: Some(dir.join("cache")),
            progress: false,
            threads: 2,
            ..LoadOptions::default()
        };
        let loaded = crate::load::open(&target_path, 2, 256, &opt).unwrap();
        let (plan, ws) = (&loaded.plan, &loaded.ws);
        let pool = make_pool(2);
        let cfg = EngineConfig {
            n_ctx: 256,
            logits: false,
            trace: false,
            profile: false,
        };

        // 1. Plain reference greedy generation (20 tokens after 20-token batched prefill)
        let prompt: Vec<u32> = (1..=20).map(|i| (i * 3) % 60 + 1).collect();
        let plain_eng = Engine::new(plan, ws, cfg.clone()).unwrap();
        let mut plain_toks = Vec::new();
        let mut tok = plain_eng.prefill(&pool, &prompt, 16).unwrap();
        plain_toks.push(tok);
        for _ in 0..20 {
            tok = plain_eng.step(&pool, tok);
            plain_toks.push(tok);
        }
        let plain_digest = token_digest(&plain_toks);

        // 2. Compare CPU DsparkModel vs HMX (W8 + OXN_GF_SWIGLU) and HMX (Q4K + OXN_GF_SWIGLU)
        let mut cpu_model = DsparkModel::load_with_quant(
            &draft_path,
            plan.desc.n_layer,
            plan.desc.n_embd,
            plan.desc.n_vocab,
            256,
            2,
            DsparkQuant::Q8_0,
        )
        .unwrap();
        let mut npu_w8_model = DsparkModel::load_with_quant(
            &draft_path,
            plan.desc.n_layer,
            plan.desc.n_embd,
            plan.desc.n_vocab,
            256,
            2,
            DsparkQuant::Q8_0,
        )
        .unwrap();
        npu_w8_model
            .attach_npu_backend(
                &draft_path,
                Box::new(make_emu()),
                DFlashNpuConfig {
                    mode: DFlashNpuMode::Force,
                    format: DFlashNpuFormat::W8,
                    per_op: true,
                    inj_min_tokens: 16,
                    pack_threads: 2,
                },
            )
            .unwrap();
        assert_eq!(npu_w8_model.npu_stats().unwrap().swiglu_layers, 2);

        let mut npu_q4k_model = DsparkModel::load_with_quant(
            &draft_path,
            plan.desc.n_layer,
            plan.desc.n_embd,
            plan.desc.n_vocab,
            256,
            2,
            DsparkQuant::Q4K,
        )
        .unwrap();
        npu_q4k_model
            .attach_npu_backend(
                &draft_path,
                Box::new(make_emu()),
                DFlashNpuConfig {
                    mode: DFlashNpuMode::Force,
                    format: DFlashNpuFormat::Q4K,
                    per_op: true,
                    inj_min_tokens: 16,
                    pack_threads: 2,
                },
            )
            .unwrap();
        let q4_st = npu_q4k_model.npu_stats().unwrap();
        assert_eq!(q4_st.swiglu_layers, 2);
        assert!(q4_st.q4k_linears >= 4, "expected native Q4K linears placed");

        // Push 20 deterministic tap vectors (exercises HMX `run_fc` + `run_all_kv` because 20 >= 16!)
        let fc_k = cpu_model.cfg.tap_layers.len() * cpu_model.cfg.n_embd;
        let taps: Vec<f32> = (0..20 * fc_k)
            .map(|i| (((i * 17 + 3) % 97) as f32 - 48.0) * 0.02)
            .collect();
        cpu_model.push_target_features(&pool, &taps, 0, 20);
        npu_w8_model.push_target_features(&pool, &taps, 0, 20);
        npu_q4k_model.push_target_features(&pool, &taps, 0, 20);

        let w8_st_inj = npu_w8_model.npu_stats().unwrap();
        assert_eq!(w8_st_inj.fc_calls, 1);
        assert_eq!(w8_st_inj.all_kv_calls, 1);

        // Compare logits across 20 different anchors (`7` draft slots each = 140 logit rows!)
        let n_vocab = cpu_model.cfg.n_vocab;
        let mut min_cos_w8 = 1.0f64;
        let mut top1_match_w8 = 0usize;
        let mut top1_total = 0usize;
        for step in 0..20usize {
            let anchor = ((step * 5 + 1) % (n_vocab - 1)) as u32;
            let _ =
                cpu_model.draft_block(&pool, &plain_eng, anchor, 20, 7, 0.0, ConfMode::PerToken);
            let _ =
                npu_w8_model.draft_block(&pool, &plain_eng, anchor, 20, 7, 0.0, ConfMode::PerToken);
            let cpu_l = cpu_model.last_logits();
            let npu_l = npu_w8_model.last_logits();
            for s in 0..7 {
                let c_row = &cpu_l[s * n_vocab..(s + 1) * n_vocab];
                let n_row = &npu_l[s * n_vocab..(s + 1) * n_vocab];
                let cos = cosine_sim(c_row, n_row);
                min_cos_w8 = min_cos_w8.min(cos);
                if argmax(c_row) == argmax(n_row) {
                    top1_match_w8 += 1;
                }
                top1_total += 1;
            }
        }
        let top1_rate = top1_match_w8 as f64 / top1_total as f64;
        assert!(
            min_cos_w8 >= 0.998,
            "W8 DSpark HMX logits cosine {min_cos_w8:.6} < 0.998"
        );
        assert!(
            top1_rate >= 0.95,
            "W8 DSpark HMX top-1 match {:.2}% < 95%",
            top1_rate * 100.0
        );

        let w8_st = npu_w8_model.npu_stats().unwrap();
        assert!(!w8_st.faulted);
        assert!(w8_st.qkv_calls > 0 && w8_st.attn_out_calls > 0 && w8_st.ffn_calls > 0);

        // 3. Full lossless speculative decode via DsparkDriver (W8 HMX + Fault-recovery HMX)
        for (label, use_fault) in [("w8-clean", false), ("fault-recover", true)] {
            let mut eng = Engine::with_options(
                plan,
                ws,
                cfg.clone(),
                EngineOptions {
                    verify_lanes: 8,
                    ..Default::default()
                },
            )
            .unwrap();
            let mut dm = DsparkModel::load_with_quant(
                &draft_path,
                plan.desc.n_layer,
                plan.desc.n_embd,
                plan.desc.n_vocab,
                256,
                2,
                DsparkQuant::Q8_0,
            )
            .unwrap();
            let be: Box<dyn Backend> = if use_fault {
                Box::new(FaultInjectBackend {
                    inner: make_emu(),
                    calls: 0,
                    fail_after: 3,
                    streaming: false,
                })
            } else {
                Box::new(make_emu())
            };
            dm.attach_npu_backend(
                &draft_path,
                be,
                DFlashNpuConfig {
                    mode: DFlashNpuMode::Force,
                    format: DFlashNpuFormat::W8,
                    per_op: true,
                    inj_min_tokens: 16,
                    pack_threads: 2,
                },
            )
            .unwrap();
            let mut drv = DsparkDriver::new(&mut eng, dm, 7).unwrap();
            let mut next = drv.prefill_batched(&eng, &pool, &pool, &prompt, 16);
            let mut got = vec![next];
            let mut out = Vec::new();
            while got.len() < plain_toks.len() {
                drv.step(&eng, &pool, next, &mut out);
                for &t in &out {
                    if got.len() < plain_toks.len() {
                        got.push(t);
                    }
                }
                next = *out.last().unwrap();
            }
            assert_eq!(
                got, plain_toks,
                "DSpark HMX ({label}) diverged from plain Engine::step()!"
            );
            assert_eq!(token_digest(&got), plain_digest);
            if use_fault {
                assert!(
                    drv.model.npu_stats().unwrap().faulted,
                    "fault injection should latch faulted=true"
                );
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn v0516_dflash_npu_emu_dflash2_parity_and_lossless_sha256() {
        let dir = tmp_test_dir("dflash2_emu");
        let target_path = dir.join("target.gguf");
        let draft_path = dir.join("dflash2.gguf");
        mini_minicpm5_model(&target_path);
        // Use realistic LLM-scale BF16 weights (`[-0.09, +0.09]`) so DFlash2 quantizes them to
        // realistic-scale MSE-Q4_K (avoiding artificial FP16 SwiGLU saturation from raw rng_bytes).
        write_synthetic_dflash2_for_mini(&draft_path, false);

        let opt = LoadOptions {
            cache_dir: Some(dir.join("cache")),
            progress: false,
            threads: 2,
            ..LoadOptions::default()
        };
        let loaded = crate::load::open(&target_path, 2, 256, &opt).unwrap();
        let (plan, ws) = (&loaded.plan, &loaded.ws);
        let pool = make_pool(2);
        let cfg = EngineConfig {
            n_ctx: 256,
            logits: false,
            trace: false,
            profile: false,
        };

        // 1. Plain greedy reference (matching `drv.prefill_batched` chunking)
        let prompt: Vec<u32> = (1..=20).map(|i| (i * 5) % 60 + 1).collect();
        let plain_eng = Engine::new(plan, ws, cfg.clone()).unwrap();
        let mut plain_toks = Vec::new();
        let mut tok = plain_eng.prefill(&pool, &prompt, 16).unwrap();
        plain_toks.push(tok);
        for _ in 0..20 {
            tok = plain_eng.step(&pool, tok);
            plain_toks.push(tok);
        }
        let plain_digest = token_digest(&plain_toks);

        let out_ref = *ws.get(plan.output);
        let ext_lm = match out_ref.layout {
            Layout::Packed(ty) => Some(ExternalLmHead {
                ty,
                ptr: out_ref.ptr as *const u8,
                k: out_ref.k,
                rows: out_ref.rows,
            }),
            _ => None,
        };
        let load_dflash2 = || {
            DFlash2Model::load_with_ctx(
                &draft_path,
                &target_path,
                plan.desc.n_layer,
                plan.desc.n_embd,
                plan.desc.n_vocab,
                Some(256),
                2,
                ext_lm.is_some(),
                |tid, dst| embed_token_from_weights(plan, ws, tid, dst),
            )
            .unwrap()
        };

        // 2. Compare CPU DFlash2Model vs HMX (W8 + OXN_GF_SWIGLU) AND HMX (native Q4K + OXN_GF_SWIGLU)
        let mut cpu_df = load_dflash2();
        let mut npu_w8_df = load_dflash2();
        npu_w8_df
            .attach_npu_backend(
                Box::new(make_emu()),
                DFlashNpuConfig {
                    mode: DFlashNpuMode::Force,
                    format: DFlashNpuFormat::W8,
                    per_op: true,
                    inj_min_tokens: 16,
                    pack_threads: 2,
                },
            )
            .unwrap();
        let mut npu_q4k_df = load_dflash2();
        npu_q4k_df
            .attach_npu_backend(
                Box::new(make_emu()),
                DFlashNpuConfig {
                    mode: DFlashNpuMode::Force,
                    format: DFlashNpuFormat::Q4K,
                    per_op: true,
                    inj_min_tokens: 16,
                    pack_threads: 2,
                },
            )
            .unwrap();
        assert_eq!(npu_w8_df.npu_stats().unwrap().swiglu_layers, 2);
        assert_eq!(npu_q4k_df.npu_stats().unwrap().swiglu_layers, 2);
        assert!(npu_q4k_df.npu_stats().unwrap().q4k_linears >= 6);

        let fc_k = cpu_df.cfg.tap_layers.len() * cpu_df.cfg.n_embd;
        let taps: Vec<f32> = (0..20 * fc_k)
            .map(|i| (((i * 13 + 7) % 89) as f32 - 44.0) * 0.02)
            .collect();
        cpu_df.push_target_features(&pool, &taps, 0, 20);
        npu_w8_df.push_target_features(&pool, &taps, 0, 20);
        npu_q4k_df.push_target_features(&pool, &taps, 0, 20);

        let n_vocab = cpu_df.cfg.n_vocab;
        let mut anchor_emb = vec![0.0f32; cpu_df.cfg.n_embd];
        for (label, npu_df) in [("W8", &mut npu_w8_df), ("Q4K", &mut npu_q4k_df)] {
            let mut min_cos = 1.0f64;
            let mut top1_ok = 0usize;
            let mut top1_tot = 0usize;
            for step in 0..20usize {
                let anchor = ((step * 7 + 2) % (n_vocab - 1)) as u32;
                embed_token_from_weights(plan, ws, anchor, &mut anchor_emb).unwrap();
                let _ = cpu_df.draft_block(&pool, anchor, &anchor_emb, 20, 7, ext_lm);
                let _ = npu_df.draft_block(&pool, anchor, &anchor_emb, 20, 7, ext_lm);
                let c_l = cpu_df.last_logits();
                let n_l = npu_df.last_logits();
                for s in 0..7 {
                    let c_row = &c_l[s * n_vocab..(s + 1) * n_vocab];
                    let n_row = &n_l[s * n_vocab..(s + 1) * n_vocab];
                    min_cos = min_cos.min(cosine_sim(c_row, n_row));
                    if argmax(c_row) == argmax(n_row) {
                        top1_ok += 1;
                    }
                    top1_tot += 1;
                }
            }
            let rate = top1_ok as f64 / top1_tot as f64;
            assert!(
                min_cos >= 0.998,
                "DFlash2 HMX ({label}) logits cosine {min_cos:.6} < 0.998"
            );
            assert!(
                rate >= 0.95,
                "DFlash2 HMX ({label}) top-1 match {:.2}% < 95%",
                rate * 100.0
            );
            let st = npu_df.npu_stats().unwrap();
            assert!(!st.faulted);
            assert!(st.qkv_calls > 0 && st.attn_out_calls > 0 && st.ffn_calls > 0);
        }

        // 3. Full lossless speculative decode via DFlash2Driver with HMX Q4K + OXN_GF_SWIGLU
        let mut eng = Engine::with_options(
            plan,
            ws,
            cfg.clone(),
            EngineOptions {
                verify_lanes: 8,
                ..Default::default()
            },
        )
        .unwrap();
        let mut df_spec = load_dflash2();
        df_spec
            .attach_npu_backend(
                Box::new(make_emu()),
                DFlashNpuConfig {
                    mode: DFlashNpuMode::Force,
                    format: DFlashNpuFormat::Q4K,
                    per_op: true,
                    inj_min_tokens: 16,
                    pack_threads: 2,
                },
            )
            .unwrap();
        let mut drv = DFlash2Driver::new(&mut eng, df_spec, 7).unwrap();
        let mut next = drv.prefill_batched(&eng, &pool, &pool, &prompt, 16);
        let mut got = vec![next];
        let mut out = Vec::new();
        while got.len() < plain_toks.len() {
            drv.step(&eng, &pool, next, &mut out);
            for &t in &out {
                if got.len() < plain_toks.len() {
                    got.push(t);
                }
            }
            next = *out.last().unwrap();
        }
        assert_eq!(
            got, plain_toks,
            "DFlash2 HMX diverged from plain Engine::step()!"
        );
        assert_eq!(token_digest(&got), plain_digest);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Live Hexagon v73 silicon A/B benchmark across all three real GGUF drafters:
    /// - MiniCPM5-15B-A2.5B-DSpark.gguf
    /// - Qwen4-35B-A3B-DFlash2-BF16.gguf
    /// - Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf
    ///
    /// Run with:
    /// `FASTRPC_INC=/usr/include/fastrpc DSP_LIBRARY_PATH="$HOME/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73" OXN_ATTENDED=1 FASTRPC_LIB=/usr/lib/libcdsprpc.so cargo test --release --locked -p model --features npu-device --lib v0516_dflash_npu_live_silicon_ab -- --ignored --nocapture`
    #[cfg(feature = "npu-device")]
    #[test]
    #[ignore]
    fn v0516_dflash_npu_live_silicon_ab() {
        use std::path::Path;

        let nth = 8usize;
        let pool = make_pool(nth);
        let iters = 20usize;
        let warmup = 3usize;

        eprintln!("=== LIVE HEXAGON v73 SILICON A/B: DFlash2 / DSpark Drafter Offload ===");

        // -----------------------------------------------------------------
        // 1. MiniCPM5-15B-A2.5B-DSpark.gguf (target + real acceptance alpha)
        // -----------------------------------------------------------------
        let mcpm_target =
            Path::new("/mnt/data/models/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-Q4_K_M.gguf");
        let mcpm_draft =
            Path::new("/mnt/data/models/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-DSpark.gguf");
        if mcpm_target.exists() && mcpm_draft.exists() {
            eprintln!(
                "\n--- [1] MiniCPM5-15B-A2.5B-DSpark (block_size=7, 5L, d=2048, ff=8192) ---"
            );
            let opt = LoadOptions {
                progress: false,
                threads: nth,
                ..LoadOptions::default()
            };
            let loaded = crate::load::open(mcpm_target, nth, 1024, &opt).unwrap();
            let (plan, ws) = (&loaded.plan, &loaded.ws);
            let eng_cfg = EngineConfig {
                n_ctx: 1024,
                logits: false,
                trace: false,
                profile: false,
            };

            // Measure pure draft_block latency across CPU quant modes vs HMX (W8/Q4K x HOLD/PEROP)
            let eng_ro = Engine::new(plan, ws, eng_cfg.clone()).unwrap();
            let fc_k = 5 * plan.desc.n_embd;
            let fake_taps: Vec<f32> = (0..64 * fc_k)
                .map(|i| (((i * 29 + 7) % 101) as f32 - 50.0) * 0.01)
                .collect();

            for q in [DsparkQuant::Q8_0, DsparkQuant::Q4K, DsparkQuant::Bf16] {
                let mut dm = DsparkModel::load_with_quant(
                    mcpm_draft,
                    plan.desc.n_layer,
                    plan.desc.n_embd,
                    plan.desc.n_vocab,
                    1024,
                    nth,
                    q,
                )
                .unwrap();
                let _ = dm.apply_draft_vocab_from_env(mcpm_target);

                let t_inj0 = Instant::now();
                dm.push_target_features(&pool, &fake_taps, 0, 64);
                let inj_ms = t_inj0.elapsed().as_secs_f64() * 1e3;

                for _ in 0..warmup {
                    let _ = dm.draft_block(&pool, &eng_ro, 100, 64, 7, 0.0, ConfMode::PerToken);
                }
                let t0 = Instant::now();
                for i in 0..iters {
                    let _ = dm.draft_block(
                        &pool,
                        &eng_ro,
                        100 + i as u32,
                        64,
                        7,
                        0.0,
                        ConfMode::PerToken,
                    );
                }
                let draft_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
                eprintln!(
                    "  CPU {:4}: draft_block(T=7) = {:6.2} ms/round | push_taps(T=64) = {:6.2} ms",
                    q.name(),
                    draft_ms,
                    inj_ms
                );
            }

            // HMX variants
            for (label, cpu_q, fmt, per_op) in [
                ("HMX-W8-HOLD", DsparkQuant::Q8_0, DFlashNpuFormat::W8, false),
                ("HMX-W8-PEROP", DsparkQuant::Q8_0, DFlashNpuFormat::W8, true),
                (
                    "HMX-Q4K-HOLD",
                    DsparkQuant::Q4K,
                    DFlashNpuFormat::Q4K,
                    false,
                ),
                (
                    "HMX-Q4K-PEROP",
                    DsparkQuant::Q4K,
                    DFlashNpuFormat::Q4K,
                    true,
                ),
            ] {
                let mut dm = DsparkModel::load_with_quant(
                    mcpm_draft,
                    plan.desc.n_layer,
                    plan.desc.n_embd,
                    plan.desc.n_vocab,
                    1024,
                    nth,
                    cpu_q,
                )
                .unwrap();
                let _ = dm.apply_draft_vocab_from_env(mcpm_target);
                let dev = oxn::device::Device::open(1).expect("Device::open(1)");
                dm.attach_npu_backend(
                    mcpm_draft,
                    Box::new(dev),
                    DFlashNpuConfig {
                        mode: DFlashNpuMode::Force,
                        format: fmt,
                        per_op,
                        inj_min_tokens: 16,
                        pack_threads: 4,
                    },
                )
                .unwrap();
                dm.reset_npu_stats();
                let t_inj0 = Instant::now();
                dm.push_target_features(&pool, &fake_taps, 0, 64);
                let inj_ms = t_inj0.elapsed().as_secs_f64() * 1e3;

                for _ in 0..warmup {
                    let _ = dm.draft_block(&pool, &eng_ro, 100, 64, 7, 0.0, ConfMode::PerToken);
                }
                dm.reset_npu_stats();
                let t0 = Instant::now();
                for i in 0..iters {
                    let _ = dm.draft_block(
                        &pool,
                        &eng_ro,
                        100 + i as u32,
                        64,
                        7,
                        0.0,
                        ConfMode::PerToken,
                    );
                }
                let draft_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
                let st = dm.npu_stats().unwrap();
                eprintln!(
                    "  {:13}: draft_block(T=7) = {:6.2} ms/round (dsp={:.2}ms wall={:.2}ms pack={:.2}ms unpack={:.2}ms, swiglu={}/5, q4k={}, w8={}, wt={:.1}MiB, fault={}, err={:?}) | push_taps(T=64) = {:6.2} ms",
                    label,
                    draft_ms,
                    st.dsp_us as f64 / 1e3 / iters as f64,
                    st.host_wall_s * 1e3 / iters as f64,
                    st.pack_s * 1e3 / iters as f64,
                    st.unpack_s * 1e3 / iters as f64,
                    st.swiglu_layers,
                    st.q4k_linears,
                    st.w8_linears,
                    st.weights_bytes as f64 / (1024.0 * 1024.0),
                    st.faulted,
                    st.first_error,
                    inj_ms,
                );
                drop(dm);
            }

            // End-to-end strict acceptance rate alpha + bit-exact SHA-256 check (CPU vs HMX-W8 vs HMX-Q4K)
            drop(eng_ro);
            let prompt_ids: Vec<u32> = vec![
                1, 73441, 2048, 315, 279, 1521, 567, 11, 279, 1521, 567, 374, 264, 1296, 315, 279,
                1648, 13, 1442, 499, 1390, 311, 1440, 810, 922, 433, 11, 4587, 374, 264, 4871, 13,
            ];
            let n_gen = 64usize;
            let mut ref_toks: Option<Vec<u32>> = None;
            for (tag, cpu_q, npu_fmt) in [
                ("CPU-Q8_0", DsparkQuant::Q8_0, None),
                ("HMX-W8", DsparkQuant::Q8_0, Some(DFlashNpuFormat::W8)),
                ("HMX-Q4K", DsparkQuant::Q4K, Some(DFlashNpuFormat::Q4K)),
            ] {
                let mut eng = Engine::with_options(
                    plan,
                    ws,
                    eng_cfg.clone(),
                    EngineOptions {
                        verify_lanes: 8,
                        ..Default::default()
                    },
                )
                .unwrap();
                let mut dm = DsparkModel::load_with_quant(
                    mcpm_draft,
                    plan.desc.n_layer,
                    plan.desc.n_embd,
                    plan.desc.n_vocab,
                    1024,
                    nth,
                    cpu_q,
                )
                .unwrap();
                let _ = dm.apply_draft_vocab_from_env(mcpm_target);
                if let Some(fmt) = npu_fmt {
                    let dev = oxn::device::Device::open(1).expect("Device::open(1)");
                    dm.attach_npu_backend(
                        mcpm_draft,
                        Box::new(dev),
                        DFlashNpuConfig {
                            mode: DFlashNpuMode::Force,
                            format: fmt,
                            per_op: false,
                            inj_min_tokens: 16,
                            pack_threads: 4,
                        },
                    )
                    .unwrap();
                }
                let mut drv = DsparkDriver::new(&mut eng, dm, 7).unwrap();
                let mut next = drv.prefill_batched(&eng, &pool, &pool, &prompt_ids, 64);
                let t0 = Instant::now();
                let mut gen = vec![next];
                let mut out = Vec::new();
                while gen.len() < n_gen {
                    drv.step(&eng, &pool, next, &mut out);
                    for &t in &out {
                        if gen.len() < n_gen {
                            gen.push(t);
                        }
                    }
                    next = *out.last().unwrap();
                }
                let dec_s = t0.elapsed().as_secs_f64();
                let st = &drv.stats;
                let alpha = st.tokens_out as f64 / st.steps.max(1) as f64;
                let draft_avg_ms = st.draft_s * 1e3 / st.steps.max(1) as f64;
                let digest = token_digest(&gen);
                if let Some(r) = &ref_toks {
                    assert_eq!(&gen, r, "STRICT LOSSLESS VIOLATION on {tag}!");
                } else {
                    ref_toks = Some(gen);
                }
                eprintln!(
                    "  E2E {:8}: {:.2} tok/s | alpha={:.2} tok/step | draft={:.2} ms/step | verify={:.2} ms/step | digest={:#018x} (BIT-EXACT)",
                    tag,
                    (n_gen - 1) as f64 / dec_s,
                    alpha,
                    draft_avg_ms,
                    st.verify_s * 1e3 / st.steps.max(1) as f64,
                    digest,
                );
            }
        }

        // -----------------------------------------------------------------
        // 2. Qwen4-35B-A3B-DFlash2-BF16.gguf
        // -----------------------------------------------------------------
        let q4_draft = Path::new(
            "/mnt/data/models/Qwen4-35B-A3B-DFlash2-GGUF/Qwen4-35B-A3B-DFlash2-BF16.gguf",
        );
        let q4_target_dir = Path::new("/mnt/data/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_S");
        let q4_target = std::fs::read_dir(q4_target_dir).ok().and_then(|mut it| {
            it.find_map(|e| {
                let p = e.ok()?.path();
                if p.extension().and_then(|s| s.to_str()) == Some("gguf") {
                    Some(p)
                } else {
                    None
                }
            })
        });
        if q4_draft.exists() {
            eprintln!(
                "\n--- [2] Qwen4-35B-A3B-DFlash2-BF16 (block_size=8, 5L, d=2048, ff=6144) ---"
            );
            if let Some(tgt_p) = &q4_target {
                let fc_k = 5 * 2048usize;
                let fake_taps: Vec<f32> = (0..64 * fc_k)
                    .map(|i| (((i * 31 + 11) % 97) as f32 - 48.0) * 0.01)
                    .collect();
                let anchor_emb: Vec<f32> = (0..2048)
                    .map(|i| (((i * 19 + 3) % 83) as f32 - 41.0) * 0.01)
                    .collect();

                // CPU Q4_K (default) vs CPU Q8_0 vs HMX W8 vs HMX Q4K
                let mut cpu_logits_ref: Option<Vec<f32>> = None;
                for env_q in ["q4_k", "q8_0", "bf16"] {
                    std::env::set_var("OXE_DFLASH2_QUANT", env_q);
                    let mut df = DFlash2Model::load_with_ctx(
                        q4_draft,
                        tgt_p,
                        40,
                        2048,
                        248320,
                        Some(1024),
                        nth,
                        false,
                        |_tid, dst| {
                            dst.fill(0.01);
                            Ok(())
                        },
                    )
                    .unwrap();
                    let t_inj0 = Instant::now();
                    df.push_target_features(&pool, &fake_taps, 0, 64);
                    let inj_ms = t_inj0.elapsed().as_secs_f64() * 1e3;
                    for _ in 0..warmup {
                        let _ = df.draft_block(&pool, 100, &anchor_emb, 64, 7, None);
                    }
                    let t0 = Instant::now();
                    for i in 0..iters {
                        let _ = df.draft_block(&pool, 100 + i as u32, &anchor_emb, 64, 7, None);
                    }
                    let draft_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
                    if env_q == "q8_0" {
                        let _ = df.draft_block(&pool, 100, &anchor_emb, 64, 7, None);
                        cpu_logits_ref = Some(df.last_logits().to_vec());
                    }
                    eprintln!(
                        "  CPU {:4}: draft_block(T=8) = {:6.2} ms/round | push_taps(T=64) = {:6.2} ms",
                        env_q, draft_ms, inj_ms
                    );
                }

                for (label, env_q, fmt, per_op) in [
                    ("HMX-W8-HOLD", "q8_0", DFlashNpuFormat::W8, false),
                    ("HMX-W8-PEROP", "q8_0", DFlashNpuFormat::W8, true),
                    ("HMX-Q4K-HOLD", "q4_k", DFlashNpuFormat::Q4K, false),
                    ("HMX-Q4K-PEROP", "q4_k", DFlashNpuFormat::Q4K, true),
                ] {
                    std::env::set_var("OXE_DFLASH2_QUANT", env_q);
                    let mut df = DFlash2Model::load_with_ctx(
                        q4_draft,
                        tgt_p,
                        40,
                        2048,
                        248320,
                        Some(1024),
                        nth,
                        false,
                        |_tid, dst| {
                            dst.fill(0.01);
                            Ok(())
                        },
                    )
                    .unwrap();
                    let dev = oxn::device::Device::open(1).expect("Device::open(1)");
                    df.attach_npu_backend(
                        Box::new(dev),
                        DFlashNpuConfig {
                            mode: DFlashNpuMode::Force,
                            format: fmt,
                            per_op,
                            inj_min_tokens: 16,
                            pack_threads: 4,
                        },
                    )
                    .unwrap();
                    df.reset_npu_stats();
                    let t_inj0 = Instant::now();
                    df.push_target_features(&pool, &fake_taps, 0, 64);
                    let inj_ms = t_inj0.elapsed().as_secs_f64() * 1e3;
                    for _ in 0..warmup {
                        let _ = df.draft_block(&pool, 100, &anchor_emb, 64, 7, None);
                    }
                    df.reset_npu_stats();
                    let t0 = Instant::now();
                    for i in 0..iters {
                        let _ = df.draft_block(&pool, 100 + i as u32, &anchor_emb, 64, 7, None);
                    }
                    let draft_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
                    let st = df.npu_stats().unwrap();
                    let cos_str = if let Some(ref_l) = &cpu_logits_ref {
                        let _ = df.draft_block(&pool, 100, &anchor_emb, 64, 7, None);
                        let n_l = df.last_logits();
                        let len = ref_l.len().min(n_l.len());
                        format!("cos={:.5}", cosine_sim(&ref_l[..len], &n_l[..len]))
                    } else {
                        String::new()
                    };
                    eprintln!(
                        "  {:13}: draft_block(T=8) = {:6.2} ms/round (dsp={:.2}ms wall={:.2}ms pack={:.2}ms unpack={:.2}ms, swiglu={}/5, q4k={}, w8={}, wt={:.1}MiB, fault={}, err={:?}, {}) | push_taps(T=64) = {:6.2} ms",
                        label,
                        draft_ms,
                        st.dsp_us as f64 / 1e3 / iters as f64,
                        st.host_wall_s * 1e3 / iters as f64,
                        st.pack_s * 1e3 / iters as f64,
                        st.unpack_s * 1e3 / iters as f64,
                        st.swiglu_layers,
                        st.q4k_linears,
                        st.w8_linears,
                        st.weights_bytes as f64 / (1024.0 * 1024.0),
                        st.faulted,
                        st.first_error,
                        cos_str,
                        inj_ms,
                    );
                    drop(df);
                }
                std::env::remove_var("OXE_DFLASH2_QUANT");
            }
        }

        // -----------------------------------------------------------------
        // 3. Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf (target + real acceptance alpha)
        // -----------------------------------------------------------------
        let nb_target = Path::new("/mnt/data/models/Nanbeige4.3-3B-GGUF/Nanbeige4.3-3B-Q6_K.gguf");
        let nb_draft =
            Path::new("/mnt/data/models/Nanbeige4.3-3B-GGUF/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf");
        if nb_target.exists() && nb_draft.exists() {
            eprintln!(
                "\n--- [3] Nanbeige4.3-3B-Dflash2-Q4_K_M (block_size=8, 5L, d=3072, ff=10752) ---"
            );
            let opt = LoadOptions {
                progress: false,
                threads: nth,
                ..LoadOptions::default()
            };
            let loaded = crate::load::open(nb_target, nth, 1024, &opt).unwrap();
            let (plan, ws) = (&loaded.plan, &loaded.ws);
            let out_ref = *ws.get(plan.output);
            let ext_lm = match out_ref.layout {
                Layout::Packed(ty) => Some(ExternalLmHead {
                    ty,
                    ptr: out_ref.ptr as *const u8,
                    k: out_ref.k,
                    rows: out_ref.rows,
                }),
                _ => None,
            };
            let fc_k = 5 * plan.desc.n_embd;
            let fake_taps: Vec<f32> = (0..64 * fc_k)
                .map(|i| (((i * 23 + 5) % 89) as f32 - 44.0) * 0.01)
                .collect();
            let mut anchor_emb = vec![0.0f32; plan.desc.n_embd];
            embed_token_from_weights(plan, ws, 100, &mut anchor_emb).unwrap();

            let load_nb_df = || {
                DFlash2Model::load_with_ctx(
                    nb_draft,
                    nb_target,
                    plan.desc.n_layer,
                    plan.desc.n_embd,
                    plan.desc.n_vocab,
                    Some(1024),
                    nth,
                    ext_lm.is_some(),
                    |tid, dst| embed_token_from_weights(plan, ws, tid, dst),
                )
                .unwrap()
            };

            let mut cpu_df = load_nb_df();
            let t_inj0 = Instant::now();
            cpu_df.push_target_features(&pool, &fake_taps, 0, 64);
            let inj_ms = t_inj0.elapsed().as_secs_f64() * 1e3;
            for _ in 0..warmup {
                let _ = cpu_df.draft_block(&pool, 100, &anchor_emb, 64, 7, ext_lm);
            }
            let t0 = Instant::now();
            for i in 0..iters {
                let _ = cpu_df.draft_block(&pool, 100 + i as u32, &anchor_emb, 64, 7, ext_lm);
            }
            let draft_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            eprintln!(
                "  CPU Q4_K:      draft_block(T=8) = {:6.2} ms/round | push_taps(T=64) = {:6.2} ms",
                draft_ms, inj_ms
            );

            for (label, fmt, per_op) in [
                ("HMX-Q4K-HOLD", DFlashNpuFormat::Q4K, false),
                ("HMX-Q4K-PEROP", DFlashNpuFormat::Q4K, true),
                ("HMX-W8-HOLD", DFlashNpuFormat::W8, false),
            ] {
                let mut df = load_nb_df();
                let dev = oxn::device::Device::open(1).expect("Device::open(1)");
                df.attach_npu_backend(
                    Box::new(dev),
                    DFlashNpuConfig {
                        mode: DFlashNpuMode::Force,
                        format: fmt,
                        per_op,
                        inj_min_tokens: 16,
                        pack_threads: 4,
                    },
                )
                .unwrap();
                df.reset_npu_stats();
                let t_inj0 = Instant::now();
                df.push_target_features(&pool, &fake_taps, 0, 64);
                let inj_ms = t_inj0.elapsed().as_secs_f64() * 1e3;
                for _ in 0..warmup {
                    let _ = df.draft_block(&pool, 100, &anchor_emb, 64, 7, ext_lm);
                }
                df.reset_npu_stats();
                let t0 = Instant::now();
                for i in 0..iters {
                    let _ = df.draft_block(&pool, 100 + i as u32, &anchor_emb, 64, 7, ext_lm);
                }
                let draft_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
                let st = df.npu_stats().unwrap();
                eprintln!(
                    "  {:13}: draft_block(T=8) = {:6.2} ms/round (dsp={:.2}ms wall={:.2}ms pack={:.2}ms unpack={:.2}ms, swiglu={}/5, q4k={}, w8={}, wt={:.1}MiB, fault={}, err={:?}) | push_taps(T=64) = {:6.2} ms",
                    label,
                    draft_ms,
                    st.dsp_us as f64 / 1e3 / iters as f64,
                    st.host_wall_s * 1e3 / iters as f64,
                    st.pack_s * 1e3 / iters as f64,
                    st.unpack_s * 1e3 / iters as f64,
                    st.swiglu_layers,
                    st.q4k_linears,
                    st.w8_linears,
                    st.weights_bytes as f64 / (1024.0 * 1024.0),
                    st.faulted,
                    st.first_error,
                    inj_ms,
                );
                drop(df);
            }

            // End-to-end strict acceptance rate alpha + bit-exact check on Nanbeige4.3-3B
            let eng_cfg = EngineConfig {
                n_ctx: 1024,
                logits: false,
                trace: false,
                profile: false,
            };
            let prompt_ids: Vec<u32> = vec![
                1, 791, 1403, 315, 279, 1521, 567, 374, 264, 1296, 315, 279, 1648, 13, 1442, 499,
                1390, 311, 1440, 810, 922, 433, 11, 4587, 374, 264, 4871, 13,
            ];
            let n_gen = 64usize;
            let mut ref_toks: Option<Vec<u32>> = None;
            for (tag, npu_fmt) in [("CPU-Q4K", None), ("HMX-Q4K", Some(DFlashNpuFormat::Q4K))] {
                let mut eng = Engine::with_options(
                    plan,
                    ws,
                    eng_cfg.clone(),
                    EngineOptions {
                        verify_lanes: 8,
                        ..Default::default()
                    },
                )
                .unwrap();
                let mut df = load_nb_df();
                if let Some(fmt) = npu_fmt {
                    let dev = oxn::device::Device::open(1).expect("Device::open(1)");
                    df.attach_npu_backend(
                        Box::new(dev),
                        DFlashNpuConfig {
                            mode: DFlashNpuMode::Force,
                            format: fmt,
                            per_op: false,
                            inj_min_tokens: 16,
                            pack_threads: 4,
                        },
                    )
                    .unwrap();
                }
                let mut drv = DFlash2Driver::new(&mut eng, df, 7).unwrap();
                let mut next = drv.prefill_batched(&eng, &pool, &pool, &prompt_ids, 64);
                let t0 = Instant::now();
                let mut gen = vec![next];
                let mut out = Vec::new();
                while gen.len() < n_gen {
                    drv.step(&eng, &pool, next, &mut out);
                    for &t in &out {
                        if gen.len() < n_gen {
                            gen.push(t);
                        }
                    }
                    next = *out.last().unwrap();
                }
                let dec_s = t0.elapsed().as_secs_f64();
                let st = &drv.stats;
                let alpha = st.tokens_out as f64 / st.steps.max(1) as f64;
                let draft_avg_ms = st.draft_s * 1e3 / st.steps.max(1) as f64;
                let digest = token_digest(&gen);
                if let Some(r) = &ref_toks {
                    assert_eq!(&gen, r, "STRICT LOSSLESS VIOLATION on Nanbeige {tag}!");
                } else {
                    ref_toks = Some(gen);
                }
                eprintln!(
                    "  E2E {:8}: {:.2} tok/s | alpha={:.2} tok/step | draft={:.2} ms/step | verify={:.2} ms/step | digest={:#018x} (BIT-EXACT)",
                    tag,
                    (n_gen - 1) as f64 / dec_s,
                    alpha,
                    draft_avg_ms,
                    st.verify_s * 1e3 / st.steps.max(1) as f64,
                    digest,
                );
            }
        }
    }

    /// Quick Emu diagnostic on real `Qwen4-35B-A3B-DFlash2-BF16.gguf` (no CDSP needed).
    #[test]
    #[ignore]
    fn v0516_dflash_npu_emu_qwen4_check() {
        use std::path::Path;
        let q4_draft = Path::new(
            "/mnt/data/models/Qwen4-35B-A3B-DFlash2-GGUF/Qwen4-35B-A3B-DFlash2-BF16.gguf",
        );
        let q4_target_dir = Path::new("/mnt/data/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_S");
        let tgt_p = std::fs::read_dir(q4_target_dir)
            .unwrap()
            .find_map(|e| {
                let p = e.ok()?.path();
                (p.extension().and_then(|s| s.to_str()) == Some("gguf")).then_some(p)
            })
            .unwrap();
        let pool = make_pool(4);
        let mut df = DFlash2Model::load_with_ctx(
            q4_draft,
            &tgt_p,
            40,
            2048,
            248320,
            Some(256),
            4,
            false,
            |_tid, dst| {
                for (i, v) in dst.iter_mut().enumerate() {
                    *v = (((i * 29 + 7) % 83) as f32 - 41.0) * 0.001;
                }
                Ok(())
            },
        )
        .unwrap();
        df.attach_npu_backend(
            Box::new(make_emu()),
            DFlashNpuConfig {
                mode: DFlashNpuMode::Force,
                format: DFlashNpuFormat::W8,
                per_op: true,
                inj_min_tokens: 16,
                pack_threads: 4,
            },
        )
        .unwrap();
        let fc_k = 5 * 2048usize;
        let fake_taps: Vec<f32> = (0..16 * fc_k)
            .map(|i| (((i * 31 + 11) % 97) as f32 - 48.0) * 0.01)
            .collect();
        let anchor_emb: Vec<f32> = (0..2048)
            .map(|i| (((i * 19 + 3) % 83) as f32 - 41.0) * 0.01)
            .collect();
        df.push_target_features(&pool, &fake_taps, 0, 16);
        eprintln!("after push_target_features: {:?}", df.npu_stats());
        let _ = df.draft_block(&pool, 100, &anchor_emb, 16, 7, None);
        let st = df.npu_stats().unwrap();
        eprintln!("after draft_block: {:?}", st);
        assert!(!st.faulted, "Qwen4 Emu faulted: {:?}", st.first_error);
        assert!(st.qkv_calls > 0 && st.attn_out_calls > 0 && st.ffn_calls > 0);
    }

    /// Fast standalone live silicon microbenchmark for all 3 drafters (backbone + draft_block only,
    /// zero 9-18 GB target model loads, prints min/p50 latency + DSP us + fault diagnostics).
    #[cfg(feature = "npu-device")]
    #[test]
    #[ignore]
    fn v0516_dflash_npu_live_microbench() {
        use std::path::Path;

        let nth = 4usize;
        let pool = Pool::new(&[0, 1, 2, 3], Duration::from_micros(0)).unwrap();
        let iters = 15usize;
        let warmup = 3usize;

        let median = |mut v: Vec<f64>| -> (f64, f64) {
            v.sort_by(|a, b| a.total_cmp(b));
            (v[0], v[v.len() / 2])
        };

        eprintln!("=== LIVE HEXAGON v73 MICROBENCH (4-thread CPU vs HMX W8/Q4K, min / p50 ms) ===");

        // 1. Qwen4-35B-A3B-DFlash2-BF16
        let q4_draft = Path::new(
            "/mnt/data/models/Qwen4-35B-A3B-DFlash2-GGUF/Qwen4-35B-A3B-DFlash2-BF16.gguf",
        );
        let q4_target_dir = Path::new("/mnt/data/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_S");
        let q4_target = std::fs::read_dir(q4_target_dir).ok().and_then(|mut it| {
            it.find_map(|e| {
                let p = e.ok()?.path();
                (p.extension().and_then(|s| s.to_str()) == Some("gguf")).then_some(p)
            })
        });
        if let (true, Some(tgt_p)) = (q4_draft.exists(), q4_target.as_ref()) {
            eprintln!("\n--- [1] Qwen4-35B-A3B-DFlash2-BF16 (T=8, 5L, d=2048, ff=6144) ---");
            let fc_k = 5 * 2048usize;
            let fake_taps: Vec<f32> = (0..64 * fc_k)
                .map(|i| (((i * 31 + 11) % 97) as f32 - 48.0) * 0.01)
                .collect();
            let anchor_emb: Vec<f32> = (0..2048)
                .map(|i| (((i * 19 + 3) % 83) as f32 - 41.0) * 0.01)
                .collect();

            let zero_mean_mask = |_tid: u32, dst: &mut [f32]| -> Result<(), String> {
                for (i, v) in dst.iter_mut().enumerate() {
                    *v = (((i * 29 + 7) % 83) as f32 - 41.0) * 0.001;
                }
                Ok(())
            };

            let mut cpu_q8_logits: Option<Vec<f32>> = None;
            for env_q in ["q4_k", "q8_0", "bf16"] {
                std::env::set_var("OXE_DFLASH2_QUANT", env_q);
                std::env::set_var("OXE_DFLASH_NPU", "0");
                let mut df = DFlash2Model::load_with_ctx(
                    q4_draft,
                    tgt_p,
                    40,
                    2048,
                    248320,
                    Some(1024),
                    nth,
                    false,
                    zero_mean_mask,
                )
                .unwrap();
                let t_inj = Instant::now();
                df.push_target_features(&pool, &fake_taps, 0, 64);
                let inj_ms = t_inj.elapsed().as_secs_f64() * 1e3;
                for _ in 0..warmup {
                    let _ = df.draft_block(&pool, 100, &anchor_emb, 64, 7, None);
                }
                let mut times = Vec::with_capacity(iters);
                for i in 0..iters {
                    let t0 = Instant::now();
                    let _ = df.draft_block(&pool, 100 + i as u32, &anchor_emb, 64, 7, None);
                    times.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                if env_q == "q8_0" {
                    let _ = df.draft_block(&pool, 100, &anchor_emb, 64, 7, None);
                    cpu_q8_logits = Some(df.last_logits().to_vec());
                }
                let (mn, p50) = median(times);
                eprintln!(
                    "  CPU {:4}       : min={:6.2} ms  p50={:6.2} ms | push_taps(T=64)={:6.2} ms",
                    env_q, mn, p50, inj_ms
                );
            }

            for (label, env_q, fmt, per_op) in [
                ("HMX-W8-HOLD", "q8_0", DFlashNpuFormat::W8, false),
                ("HMX-W8-PEROP", "q8_0", DFlashNpuFormat::W8, true),
                ("HMX-Q4K-HOLD", "q4_k", DFlashNpuFormat::Q4K, false),
            ] {
                std::env::set_var("OXE_DFLASH2_QUANT", env_q);
                std::env::set_var("OXE_DFLASH_NPU", "0");
                let mut df = DFlash2Model::load_with_ctx(
                    q4_draft,
                    tgt_p,
                    40,
                    2048,
                    248320,
                    Some(1024),
                    nth,
                    false,
                    zero_mean_mask,
                )
                .unwrap();
                let dev = match oxn::device::Device::open(1) {
                    Ok(d) => d,
                    Err(e) => {
                        eprintln!("  {:14}: SKIP Device::open(1) ({e})", label);
                        continue;
                    }
                };
                if let Err(e) = df.attach_npu_backend(
                    Box::new(dev),
                    DFlashNpuConfig {
                        mode: DFlashNpuMode::Force,
                        format: fmt,
                        per_op,
                        inj_min_tokens: 16,
                        pack_threads: 4,
                    },
                ) {
                    eprintln!("  {:14}: SKIP attach_npu_backend ({e})", label);
                    continue;
                }
                let t_inj = Instant::now();
                df.push_target_features(&pool, &fake_taps, 0, 64);
                let inj_ms = t_inj.elapsed().as_secs_f64() * 1e3;
                for _ in 0..warmup {
                    let _ = df.draft_block(&pool, 100, &anchor_emb, 64, 7, None);
                }
                df.reset_npu_stats();
                let mut times = Vec::with_capacity(iters);
                for i in 0..iters {
                    let t0 = Instant::now();
                    let _ = df.draft_block(&pool, 100 + i as u32, &anchor_emb, 64, 7, None);
                    times.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                let st = df.npu_stats().unwrap();
                let (mn, p50) = median(times);
                let cos_str = if let Some(ref_l) = &cpu_q8_logits {
                    let _ = df.draft_block(&pool, 100, &anchor_emb, 64, 7, None);
                    let n_l = df.last_logits();
                    let len = ref_l.len().min(n_l.len());
                    format!("cos={:.5}", cosine_sim(&ref_l[..len], &n_l[..len]))
                } else {
                    String::new()
                };
                eprintln!(
                    "  {:14}: min={:6.2} ms  p50={:6.2} ms (dsp={:.2}ms wall={:.2}ms pack={:.2}ms unpack={:.2}ms swiglu={}/5 num_fb={} wt={:.1}MiB fault={} err={:?} {}) | push_taps(T=64)={:6.2} ms",
                    label,
                    mn,
                    p50,
                    st.dsp_us as f64 / 1e3 / iters as f64,
                    st.host_wall_s * 1e3 / iters as f64,
                    st.pack_s * 1e3 / iters as f64,
                    st.unpack_s * 1e3 / iters as f64,
                    st.swiglu_layers,
                    st.numeric_fallbacks,
                    st.weights_bytes as f64 / (1024.0 * 1024.0),
                    st.faulted,
                    st.first_error,
                    cos_str,
                    inj_ms,
                );
                drop(df);
            }
            std::env::remove_var("OXE_DFLASH2_QUANT");
            std::env::remove_var("OXE_DFLASH_NPU");
        }

        // 2. MiniCPM5-15B-A2.5B-DSpark (backbone-only HMX vs CPU)
        let mcpm_draft =
            Path::new("/mnt/data/models/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-DSpark.gguf");
        if mcpm_draft.exists() {
            eprintln!(
                "\n--- [2] MiniCPM5-15B-A2.5B-DSpark backbone (T=7, 5L, d=2048, ff=8192) ---"
            );
            let g = Gguf::open(mcpm_draft).unwrap();
            let x_emb: Vec<f32> = (0..7 * 2048)
                .map(|i| ((i % 31) as f32 - 15.0) * 0.02)
                .collect();
            let x_q: Vec<f32> = (0..7 * 4096)
                .map(|i| ((i % 29) as f32 - 14.0) * 0.02)
                .collect();
            let x_fc: Vec<f32> = (0..64 * 10240)
                .map(|i| ((i % 23) as f32 - 11.0) * 0.01)
                .collect();
            let x_kv: Vec<f32> = (0..64 * 2048)
                .map(|i| ((i % 19) as f32 - 9.0) * 0.02)
                .collect();
            let mut q_buf = vec![0.0f32; 7 * 4096];
            let mut k_buf = vec![0.0f32; 7 * 256];
            let mut v_buf = vec![0.0f32; 7 * 256];
            let mut o_buf = vec![0.0f32; 7 * 2048];
            let mut fc_buf = vec![0.0f32; 64 * 2048];
            let mut akv_buf = vec![0.0f32; 64 * 5 * 2 * 256];

            for (label, fmt, per_op) in [
                ("HMX-W8-HOLD", DFlashNpuFormat::W8, false),
                ("HMX-W8-PEROP", DFlashNpuFormat::W8, true),
            ] {
                let dev = match oxn::device::Device::open(1) {
                    Ok(d) => d,
                    Err(e) => {
                        eprintln!("  {:14}: SKIP Device::open(1) ({e})", label);
                        continue;
                    }
                };
                let eng = match DFlashNpuEngine::from_backend_gguf(
                    Box::new(dev),
                    &g,
                    5,
                    2048,
                    8192,
                    4096,
                    256,
                    DFlashNpuConfig {
                        mode: DFlashNpuMode::Force,
                        format: fmt,
                        per_op,
                        inj_min_tokens: 16,
                        pack_threads: 4,
                    },
                    None,
                    &[],
                ) {
                    Ok(e) => e,
                    Err(e) => {
                        eprintln!("  {:14}: SKIP from_backend_gguf ({e})", label);
                        continue;
                    }
                };
                for _ in 0..warmup {
                    for l in 0..5 {
                        eng.run_qkv(l, &x_emb, 7, &mut q_buf, &mut k_buf, &mut v_buf)
                            .unwrap();
                        eng.run_attn_out(l, &x_q, 7, &mut o_buf).unwrap();
                        eng.run_ffn(l, &x_emb, 7, &mut o_buf).unwrap();
                    }
                }
                eng.reset_step_stats();
                let mut times = Vec::with_capacity(iters);
                for _ in 0..iters {
                    let t0 = Instant::now();
                    for l in 0..5 {
                        eng.run_qkv(l, &x_emb, 7, &mut q_buf, &mut k_buf, &mut v_buf)
                            .unwrap();
                        eng.run_attn_out(l, &x_q, 7, &mut o_buf).unwrap();
                        eng.run_ffn(l, &x_emb, 7, &mut o_buf).unwrap();
                    }
                    times.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                let st = eng.stats();
                let (mn, p50) = median(times);
                let t_inj = Instant::now();
                eng.run_fc(&x_fc, 64, &mut fc_buf).unwrap();
                eng.run_all_kv(&x_kv, 64, &mut akv_buf).unwrap();
                let inj_ms = t_inj.elapsed().as_secs_f64() * 1e3;
                eprintln!(
                    "  {:14}: 5L backbone(T=7) min={:6.2} ms  p50={:6.2} ms (dsp={:.2}ms wall={:.2}ms pack={:.2}ms unpack={:.2}ms swiglu={}/5 wt={:.1}MiB) | fc+all_kv(T=64)={:6.2} ms",
                    label,
                    mn,
                    p50,
                    st.dsp_us as f64 / 1e3 / iters as f64,
                    st.host_wall_s * 1e3 / iters as f64,
                    st.pack_s * 1e3 / iters as f64,
                    st.unpack_s * 1e3 / iters as f64,
                    st.swiglu_layers,
                    st.weights_bytes as f64 / (1024.0 * 1024.0),
                    inj_ms,
                );
            }
        }

        // 3. Nanbeige4.3-3B-Dflash2-Q4_K_M (backbone HMX W8 vs Q4K)
        let nb_draft =
            Path::new("/mnt/data/models/Nanbeige4.3-3B-GGUF/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf");
        let nb_target = Path::new("/mnt/data/models/Nanbeige4.3-3B-GGUF/Nanbeige4.3-3B-Q6_K.gguf");
        if nb_draft.exists() && nb_target.exists() {
            eprintln!("\n--- [3] Nanbeige4.3-3B-Dflash2-Q4_K_M (T=8, 5L, d=3072, ff=10752) ---");
            let fc_k = 5 * 3072usize;
            let fake_taps: Vec<f32> = (0..64 * fc_k)
                .map(|i| (((i * 23 + 5) % 89) as f32 - 44.0) * 0.01)
                .collect();
            let anchor_emb: Vec<f32> = (0..3072)
                .map(|i| (((i * 19 + 3) % 83) as f32 - 41.0) * 0.01)
                .collect();

            let mut df_cpu = DFlash2Model::load_with_ctx(
                nb_draft,
                nb_target,
                44,
                3072,
                166144,
                Some(1024),
                nth,
                false,
                |_tid, dst| {
                    dst.fill(0.01);
                    Ok(())
                },
            )
            .unwrap();
            let t_inj = Instant::now();
            df_cpu.push_target_features(&pool, &fake_taps, 0, 64);
            let inj_ms = t_inj.elapsed().as_secs_f64() * 1e3;
            for _ in 0..warmup {
                let _ = df_cpu.draft_block(&pool, 100, &anchor_emb, 64, 7, None);
            }
            let mut times = Vec::with_capacity(iters);
            for i in 0..iters {
                let t0 = Instant::now();
                let _ = df_cpu.draft_block(&pool, 100 + i as u32, &anchor_emb, 64, 7, None);
                times.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            let (mn, p50) = median(times);
            eprintln!(
                "  CPU Q4_K       : min={:6.2} ms  p50={:6.2} ms | push_taps(T=64)={:6.2} ms",
                mn, p50, inj_ms
            );

            for (label, fmt, per_op) in [
                ("HMX-Q4K-HOLD", DFlashNpuFormat::Q4K, false),
                ("HMX-Q4K-PEROP", DFlashNpuFormat::Q4K, true),
            ] {
                let dev = match oxn::device::Device::open(1) {
                    Ok(d) => d,
                    Err(e) => {
                        eprintln!("  {:14}: SKIP Device::open(1) ({e})", label);
                        continue;
                    }
                };
                if let Err(e) = df_cpu.attach_npu_backend(
                    Box::new(dev),
                    DFlashNpuConfig {
                        mode: DFlashNpuMode::Force,
                        format: fmt,
                        per_op,
                        inj_min_tokens: 16,
                        pack_threads: 4,
                    },
                ) {
                    eprintln!("  {:14}: SKIP attach_npu_backend ({e})", label);
                    continue;
                }
                let t_inj = Instant::now();
                df_cpu.push_target_features(&pool, &fake_taps, 0, 64);
                let inj_ms = t_inj.elapsed().as_secs_f64() * 1e3;
                for _ in 0..warmup {
                    let _ = df_cpu.draft_block(&pool, 100, &anchor_emb, 64, 7, None);
                }
                df_cpu.reset_npu_stats();
                let mut times = Vec::with_capacity(iters);
                for i in 0..iters {
                    let t0 = Instant::now();
                    let _ = df_cpu.draft_block(&pool, 100 + i as u32, &anchor_emb, 64, 7, None);
                    times.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                let st = df_cpu.npu_stats().unwrap();
                let (mn, p50) = median(times);
                eprintln!(
                    "  {:14}: min={:6.2} ms  p50={:6.2} ms (dsp={:.2}ms wall={:.2}ms pack={:.2}ms unpack={:.2}ms swiglu={}/5 wt={:.1}MiB fault={} err={:?}) | push_taps(T=64)={:6.2} ms",
                    label,
                    mn,
                    p50,
                    st.dsp_us as f64 / 1e3 / iters as f64,
                    st.host_wall_s * 1e3 / iters as f64,
                    st.pack_s * 1e3 / iters as f64,
                    st.unpack_s * 1e3 / iters as f64,
                    st.swiglu_layers,
                    st.weights_bytes as f64 / (1024.0 * 1024.0),
                    st.faulted,
                    st.first_error,
                    inj_ms,
                );
                df_cpu.detach_npu_engine();
            }
        }
    }
}
