//! Zero-dependency Adreno Vulkan 1.2 Dense Causal GQA FlashAttention-2 engine for MiniCPM5 and
//! Nanbeige4.3-3B (`D=128`, `GQA = 6` (`H=48, H_kv=8`) or any positive multiple of `8` such as
//! `GQA=8` and MiniCPM5-15B-A2.5B's `H=32, H_kv=2, GQA=16`; supporting both `F16` KV and `Q8_0`
//! KV caches).
//!
//! Dynamically loads `libvulkan.so.1` via `dlopen` (zero compile-time Vulkan SDK or `glslc`
//! dependency) and uses unified zero-copy coherent cached memory (`DEVICE_LOCAL | HOST_VISIBLE |
//! HOST_COHERENT | HOST_CACHED`). By default `QK^T`, online softmax, and `PV` accumulations execute in
//! exact FP32 so architectures without QK-norm (such as MiniCPM5-15B-A2.5B) never overflow FP16
//! and match CPU `pfg_kq_f32` to `cos_sim >= 0.99999`, `max_abs < 2e-4`.
//!
//! Opt-in OXE_VK_ATTN_F16=1 uses mixed precision products for F16 GQA16 prefill.
//! Controlled via `OXE_VK_ATTN=1|auto|0` (auto-falls back to CPU `pfg_kq_f32` if Vulkan is
//! unavailable or `n_kv < 1024`) and `OXE_VK_ZEROCOPY=1|0` (default ON: enables zero-copy
//! `VK_EXT_external_memory_host` import whenever the Vulkan ICD advertises the extension and
//! caller buffers satisfy alignment/stride requirements, with automatic fallback to unified
//! coherent cached staging buffers).

/// Minimum KV length for `OXE_VK_ATTN=auto` prefill.
pub const VK_ATTN_AUTO_MIN_KV: usize = 1024;
/// Minimum prefix KV length for `OXE_VK_ATTN=auto` speculative verify (`T = 8..16`)
/// when staging fallback is used.
pub const VK_ATTN_VERIFY_MIN_KV: usize = 4096;
/// Minimum prefix KV length for `OXE_VK_ATTN=auto` speculative verify (`T = 8..16`)
/// when zero-copy `VK_EXT_external_memory_host` KV import is active.
pub const VK_ATTN_VERIFY_MIN_KV_ZEROCOPY: usize = 2048;
/// Minimum speculative verify batch length (`T`) for `OXE_VK_ATTN=auto`.
pub const VK_ATTN_VERIFY_MIN_T: usize = 8;
/// Minimum speculative verify batch length (`T`) for Wave 3 `VK_ATTN_Q8_DP4A` (`KV8`) auto verify.
pub const VK_ATTN_VERIFY_Q8_MIN_T: usize = 4;
/// Minimum prefix KV length for Wave 3 `VK_ATTN_Q8_DP4A` (`KV8`) auto verify (`pos >= 2048`).
pub const VK_ATTN_VERIFY_Q8_MIN_KV: usize = 2048;
/// Supported head dimension (`D = 128`).
pub const VK_ATTN_HD: usize = 128;
/// Supported GQA group tile size (`H / H_kv` may be `6` for Nanbeige4.3-3B or any positive
/// multiple of `8`, e.g. `8` or `16`).
pub const VK_ATTN_GQA: usize = 8;

/// True if `group = H / H_kv` is supported by `vk_attn` (`GQA = 6` or positive multiples of `8`).
#[inline]
#[expect(clippy::manual_is_multiple_of)]
pub const fn is_supported_group(group: usize) -> bool {
    group == 6 || (group >= VK_ATTN_GQA && group % VK_ATTN_GQA == 0)
}

static VK_LAST_OK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[inline]
pub fn set_last_ok(ok: bool) {
    VK_LAST_OK.store(ok, std::sync::atomic::Ordering::Release);
}

#[inline]
pub fn last_ok() -> bool {
    VK_LAST_OK.load(std::sync::atomic::Ordering::Acquire)
}

/// Runtime mode parsed from `OXE_VK_ATTN=1|auto|0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VkAttnMode {
    Off,
    Auto,
    On,
}

impl VkAttnMode {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "1" | "on" | "true" => Self::On,
            "0" | "off" | "false" => Self::Off,
            _ => Self::Auto,
        }
    }

    pub fn from_env() -> Self {
        match std::env::var("OXE_VK_ATTN") {
            Ok(v) => Self::parse(&v),
            // Borealis FP16 prefill changed greedy summaries on M2. Keep
            // explicit Vulkan experiments available, default to CPU.
            Err(_) if sched::is_apple_silicon() => Self::Off,
            // Auto-default when unset: enables Adreno FlashAttention-2 for prefill
            // (`n_kv >= 1024`) and long-context speculative verify (`T = 8..16`, `n_kv >= 4096`)
            // when a Vulkan compute device is present, with graceful CPU fallback; opt out via
            // `OXE_VK_ATTN=0`.
            Err(_) => Self::Auto,
        }
    }

    #[inline]
    pub fn should_try(self, n_kv: usize, hd: usize, group: usize, allow_auto: bool) -> bool {
        if hd != VK_ATTN_HD || !is_supported_group(group) {
            return false;
        }
        match self {
            Self::Off => false,
            Self::On => true,
            Self::Auto => allow_auto && n_kv >= VK_ATTN_AUTO_MIN_KV,
        }
    }

    /// Effective minimum prefix KV length for `OXE_VK_ATTN=auto` speculative verify:
    /// `2048` when zero-copy `VK_EXT_external_memory_host` KV import is active, `4096` on staging.
    #[inline]
    pub const fn verify_min_kv(zerocopy_kv_active: bool) -> usize {
        if zerocopy_kv_active {
            VK_ATTN_VERIFY_MIN_KV_ZEROCOPY
        } else {
            VK_ATTN_VERIFY_MIN_KV
        }
    }

    /// True if `vk_attn` should handle `T = 1..=16` speculative tree/chain verify at prefix length
    /// `pos0` (auto-enabled at `T >= 8 && pos0 >= 4096` on staging, or `pos0 >= 2048` when
    /// `zerocopy_kv_active` is true).
    #[inline]
    pub fn should_try_verify_with_zc(
        self,
        t: usize,
        pos0: usize,
        hd: usize,
        group: usize,
        allow_auto: bool,
        zerocopy_kv_active: bool,
    ) -> bool {
        if t == 0 || t > 16 || pos0 == 0 || hd != VK_ATTN_HD || !is_supported_group(group) {
            return false;
        }
        match self {
            Self::Off => false,
            Self::On => true,
            Self::Auto => {
                allow_auto
                    && t >= VK_ATTN_VERIFY_MIN_T
                    && pos0 >= Self::verify_min_kv(zerocopy_kv_active)
            }
        }
    }

    /// True if `vk_attn` should handle `T = 1..=16` speculative tree/chain verify at prefix length
    /// `pos0` (auto-enabled at `T >= 8 && pos0 >= 4096` when `allow_auto` is true).
    #[inline]
    pub fn should_try_verify(
        self,
        t: usize,
        pos0: usize,
        hd: usize,
        group: usize,
        allow_auto: bool,
    ) -> bool {
        self.should_try_verify_with_zc(t, pos0, hd, group, allow_auto, false)
    }
    /// Effective Vulkan attention mode for multi-token speculative verification (`T = 2..=16`).
    ///
    /// - Plain 1-token decode (`T = 1`) always runs CPU attention, so `:strict` default
    ///   (`!is_fast_mode`) keeps multi-token verify on CPU for 100% bit-exact Plain <-> Strict
    ///   greedy parity across all context lengths unless explicitly overridden via
    ///   `OXE_VK_VERIFY=1` (symmetric with `OXE_NPU_VERIFY=1`).
    /// - In `:fast`/`:turbo` (`is_fast_mode == true`), `OXE_VK_ATTN=1` (commonly set in
    ///   `models.toml` for Vulkan prefill) stays on calibrated `Auto` long-context thresholds so
    ///   short-context verify never incurs Vulkan launch overhead unless `OXE_VK_VERIFY=1` is set.
    #[inline]
    pub const fn effective_for_verify(self, is_fast_mode: bool, verify_forced: bool) -> Self {
        match self {
            Self::Off => Self::Off,
            Self::Auto | Self::On => {
                if verify_forced {
                    Self::On
                } else if is_fast_mode {
                    Self::Auto
                } else {
                    Self::Off
                }
            }
        }
    }
}

/// Parse `OXE_VK_VERIFY=1|true|on|yes` (default OFF so `:strict` Plain <-> Speculative verify
/// stays 100% bit-exact SHA-256 on CPU even when `OXE_VK_ATTN=1` is enabled for prefill).
#[inline]
pub fn parse_verify_flag(s: &str) -> bool {
    matches!(
        s.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "on" | "yes"
    )
}

/// Whether `OXE_VK_VERIFY` is explicitly enabled in the environment (default OFF).
pub fn verify_enabled_from_env() -> bool {
    std::env::var("OXE_VK_VERIFY")
        .map(|v| parse_verify_flag(&v))
        .unwrap_or(false)
}
#[inline]
pub fn parse_zerocopy_flag(s: &str) -> bool {
    !matches!(
        s.trim().to_ascii_lowercase().as_str(),
        "0" | "off" | "false"
    )
}

/// Whether `OXE_VK_ZEROCOPY` is enabled in the environment (default ON when unset).
pub fn zerocopy_enabled_from_env() -> bool {
    match std::env::var("OXE_VK_ZEROCOPY") {
        Ok(v) => parse_zerocopy_flag(&v),
        Err(_) => true,
    }
}

/// Optional fused `attn_gate * sigmoid` epilogue input descriptor.
#[derive(Clone, Copy, Debug)]
pub struct VkGateInput {
    pub ptr: *const f32,
    /// Stride in `f32` elements between consecutive tokens (MiniCPM5 separate gate: `H * 128`;
    /// interleaved `[Q, gate]` layout: `2 * H * 128`).
    pub tok_stride: usize,
    /// Stride in `f32` elements between consecutive query heads within a token (`128` or `256`).
    pub head_stride: usize,
}

impl VkGateInput {
    /// Contiguous `[T, H, 128]` gate buffer (MiniCPM5 `attn_gate_separate`).
    #[inline]
    pub const fn contiguous(ptr: *const f32, h: usize) -> Self {
        Self {
            ptr,
            tok_stride: h * VK_ATTN_HD,
            head_stride: VK_ATTN_HD,
        }
    }

    /// Strided `[T, H, 2 * 128]` interleaved `[Q, gate]` buffer (pointer already offset to `+128`).
    #[inline]
    pub const fn interleaved(ptr: *const f32, h: usize) -> Self {
        Self {
            ptr,
            tok_stride: 2 * h * VK_ATTN_HD,
            head_stride: 2 * VK_ATTN_HD,
        }
    }
}

/// Optional host buffer pointers for zero-copy `VK_EXT_external_memory_host` import and
/// persistent append-only split-Q8 KV tracking in cooperative `mt_*` prefill paths. Any null
/// pointer or unaligned/incompatible stride cleanly falls back to unified coherent staging.
#[derive(Clone, Copy, Debug)]
pub struct VkMtZeroCopyHints {
    pub q_f32: *const f32,
    pub k_f16: *const u16,
    pub k_head_stride: usize,
    pub vt_f16: *const u16,
    pub v_stride: usize,
    pub gate: Option<VkGateInput>,
    pub out_f32: *mut f32,
    /// Optional layer `kcache8` base pointer for persistent append-only split-Q8 KV device staging.
    pub k8_base: *const u8,
    /// Optional layer `vcache8` base pointer for persistent append-only split-Q8 KV device staging.
    pub v8_base: *const u8,
    /// Engine KV generation counter (bumped on reset/read_state/compaction to invalidate stale Q8 KV).
    pub kv_gen: u64,
}

/// Compute the append-only Q8 KV staging start offset `stage_begin` in `[0..=pos0]` given a
/// persistent layer's cached generation (`cached_gen`), requested generation (`req_gen`),
/// previously staged valid prefix (`valid_pos`), and current prefill start position (`pos0`).
#[inline]
#[cfg(any(test, target_os = "linux"))]
pub(crate) const fn persist_q8_stage_begin(
    cached_gen: u64,
    req_gen: u64,
    valid_pos: usize,
    pos0: usize,
) -> usize {
    if cached_gen != req_gen {
        0
    } else if valid_pos < pos0 {
        valid_pos
    } else {
        pos0
    }
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) enum VerifyKv {
    F16(*const u16, usize, *const u16, usize),
    // Full layer, equal K/V head strides measured in rows, then head dimension.
    Packed(*const u8, *const u8, usize, usize),
}

#[cfg(target_os = "linux")]
mod imp {
    use super::{
        zerocopy_enabled_from_env, VkGateInput, VkMtZeroCopyHints, VK_ATTN_GQA, VK_ATTN_HD,
    };
    use std::cell::UnsafeCell;
    use std::collections::HashMap;
    use std::ffi::{c_char, c_void, CStr, CString};
    use std::ptr::{null, null_mut};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Mutex, OnceLock};

    const Q8_0_NBLK: usize = VK_ATTN_HD / 32; // 4
    const Q8_0_BLK_BYTES: usize = 34;
    const Q8_0_ROW_BYTES: usize = Q8_0_NBLK * Q8_0_BLK_BYTES; // 136

    const VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO: u32 = 1000072000;
    const VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT: u32 = 1000178000;
    const VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT: u32 = 1000178001;
    const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT: u32 = 1000178002;
    const VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT: u32 = 0x0000_0080;
    const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: u32 = 0x0000_0004;
    const VK_MEMORY_PROPERTY_HOST_CACHED_BIT: u32 = 0x0000_0008;
    const VK_EXT_EXTERNAL_MEMORY_HOST_NAME: &str = "VK_EXT_external_memory_host";

    // GLSL sources compiled with `glslc --target-env=vulkan1.2 -O` (and `vulkan1.3` for DP4A)
    // and validated with `spirv-val`:
    //   1. `VK_ATTN_F16_SPV`: Wave 2 128-thread GQA=8 tile (M=64, BQ=8, R=8 rows/warp, BC=64,
    //      BV=32, 16 KiB LDS -> 2 WG/SP, 0 spills), bank-conflict-free swizzled K_sh, bounds-safe
    //      K/V^T loads for arbitrary zero-copy strides, exact FP32 Q/QK/P/PV with in-register
    //      `subgroupShuffleXor` softmax, coalesced `V^T` LDS transpose, and optional fused
    //      `attn_gate * sigmoid` epilogue (pad1 bit 31).
    //      Bindings: 0=Q(vec4), 1=K(f16vec4), 2=V^T(f16vec4), 3=Out(vec4), 4=Gate(vec4).
    //   1b. `VK_ATTN_F16_GQA6_SPV`: Wave 4 native GQA=6 256-thread tile (M=96, BQ=16, R=6
    //      rows/warp, BC=128, BV=32, 28 KiB LDS -> 1 WG/SP = 4 waves/SP, 0 spills, 0 padded heads),
    //      halves WGs and K/V DRAM reads vs Wave 2, paired 128-bit `ldl.u32` K/V LDS loads,
    //      transposed `P_sh[8][96]` (0 `sad.s32`), explicit `fma()`, exact FP32 Q/QK/P/PV +
    //      fused `attn_gate * sigmoid` epilogue (pad1 bit 31).
    //   1c. `VK_ATTN_F16_GQA16_SPV`: Wave 4 native single-pass GQA=16 256-thread tile (M=96,
    //      BQ=6 tokens x 16 heads, gqa_groups=1, R=6 rows/warp, BC=128, BV=32, 28 KiB LDS ->
    //      1 WG/SP = 4 waves/SP, 0 spills), eliminates the 2x GQA=8 split K/V pass, paired 128-bit
    //      `ldl.u32` K/V LDS loads, 4-key V preload burst, transposed `P_sh[8][96]`, explicit
    //      `fma()`, exact FP32 Q/QK/P/PV + fused `attn_gate * sigmoid` epilogue (pad1 bit 31).
    //   2. `VK_ATTN_Q8_DP4A_SPV`: 256-thread (M=64, BQ=8, BC=64, BV=16), 2-pass Q14 persistent Q in
    //      LDS + swizzled native Adreno `dp4acc.mixed.low` (`dotPacked4x8AccSatEXT(u8, i8, acc)`)
    //      QK^T + `subgroupShuffleXor` softmax + exact-mantissa V_sh FP32 PV + optional fused
    //      `attn_gate * sigmoid` epilogue (pad1 bit 0).
    //      Bindings: 0=Q(vec4), 1=K_q(uvec4), 2=K_s(f16), 3=V_q(uvec2), 4=V_s(f16), 5=Out(vec4), 6=Gate(vec4).
    //   3. `VK_ATTN_Q8_FB_SPV`: clean non-DP4A fallback (128-thread FP32) with fused `attn_gate`.
    #[rustfmt::skip]
    const VK_ATTN_F16_SPV: &[u32] = &[
        0x07230203, 0x00010500, 0x000d000b, 0x00000ce3, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
        0x00000009, 0x00020011, 0x0000003d, 0x00020011, 0x00000041, 0x00020011, 0x00001151, 0x0006000b,
        0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
        0x000f000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000b, 0x00000011, 0x00000021,
        0x000000f8, 0x000000fe, 0x000001c1, 0x000006a2, 0x000006f8, 0x00000b1a, 0x00000b3e, 0x00060010,
        0x00000004, 0x00000011, 0x00000080, 0x00000001, 0x00000001, 0x00040047, 0x0000000b, 0x0000000b,
        0x0000001b, 0x00040047, 0x00000011, 0x0000000b, 0x0000001a, 0x00030047, 0x0000001f, 0x00000002,
        0x00050048, 0x0000001f, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x0000001f, 0x00000001,
        0x00000023, 0x00000004, 0x00050048, 0x0000001f, 0x00000002, 0x00000023, 0x00000008, 0x00050048,
        0x0000001f, 0x00000003, 0x00000023, 0x0000000c, 0x00050048, 0x0000001f, 0x00000004, 0x00000023,
        0x00000010, 0x00050048, 0x0000001f, 0x00000005, 0x00000023, 0x00000014, 0x00050048, 0x0000001f,
        0x00000006, 0x00000023, 0x00000018, 0x00050048, 0x0000001f, 0x00000007, 0x00000023, 0x0000001c,
        0x00040047, 0x000000fb, 0x00000006, 0x00000008, 0x00030047, 0x000000fc, 0x00000002, 0x00040048,
        0x000000fc, 0x00000000, 0x00000018, 0x00050048, 0x000000fc, 0x00000000, 0x00000023, 0x00000000,
        0x00030047, 0x000000fe, 0x00000018, 0x00040047, 0x000000fe, 0x00000021, 0x00000001, 0x00040047,
        0x000000fe, 0x00000022, 0x00000000, 0x00040047, 0x000001be, 0x00000006, 0x00000010, 0x00030047,
        0x000001bf, 0x00000002, 0x00040048, 0x000001bf, 0x00000000, 0x00000018, 0x00050048, 0x000001bf,
        0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x000001c1, 0x00000018, 0x00040047, 0x000001c1,
        0x00000021, 0x00000000, 0x00040047, 0x000001c1, 0x00000022, 0x00000000, 0x00040047, 0x000006f5,
        0x00000006, 0x00000008, 0x00030047, 0x000006f6, 0x00000002, 0x00040048, 0x000006f6, 0x00000000,
        0x00000018, 0x00050048, 0x000006f6, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x000006f8,
        0x00000018, 0x00040047, 0x000006f8, 0x00000021, 0x00000002, 0x00040047, 0x000006f8, 0x00000022,
        0x00000000, 0x00040047, 0x00000b17, 0x00000006, 0x00000010, 0x00030047, 0x00000b18, 0x00000002,
        0x00040048, 0x00000b18, 0x00000000, 0x00000018, 0x00050048, 0x00000b18, 0x00000000, 0x00000023,
        0x00000000, 0x00030047, 0x00000b1a, 0x00000018, 0x00040047, 0x00000b1a, 0x00000021, 0x00000004,
        0x00040047, 0x00000b1a, 0x00000022, 0x00000000, 0x00040047, 0x00000b3b, 0x00000006, 0x00000010,
        0x00030047, 0x00000b3c, 0x00000002, 0x00040048, 0x00000b3c, 0x00000000, 0x00000019, 0x00050048,
        0x00000b3c, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x00000b3e, 0x00000019, 0x00040047,
        0x00000b3e, 0x00000021, 0x00000003, 0x00040047, 0x00000b3e, 0x00000022, 0x00000000, 0x00040047,
        0x00000b4b, 0x0000000b, 0x00000019, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002,
        0x00040015, 0x00000006, 0x00000020, 0x00000000, 0x00040017, 0x00000009, 0x00000006, 0x00000003,
        0x00040020, 0x0000000a, 0x00000001, 0x00000009, 0x0004003b, 0x0000000a, 0x0000000b, 0x00000001,
        0x0004002b, 0x00000006, 0x0000000c, 0x00000000, 0x00040020, 0x0000000d, 0x00000001, 0x00000006,
        0x0004003b, 0x0000000a, 0x00000011, 0x00000001, 0x0004002b, 0x00000006, 0x00000015, 0x00000001,
        0x0004002b, 0x00000006, 0x0000001a, 0x00000008, 0x00030016, 0x0000001e, 0x00000020, 0x000a001e,
        0x0000001f, 0x00000006, 0x00000006, 0x00000006, 0x00000006, 0x0000001e, 0x00000006, 0x00000006,
        0x00000006, 0x00040020, 0x00000020, 0x00000009, 0x0000001f, 0x0004003b, 0x00000020, 0x00000021,
        0x00000009, 0x00040015, 0x00000022, 0x00000020, 0x00000001, 0x0004002b, 0x00000022, 0x00000023,
        0x00000007, 0x00040020, 0x00000024, 0x00000009, 0x00000006, 0x0004002b, 0x00000022, 0x0000002c,
        0x00000006, 0x0004002b, 0x00000006, 0x0000002f, 0x7fffffff, 0x00020014, 0x00000031, 0x0004002b,
        0x00000006, 0x00000036, 0x80000000, 0x0004002b, 0x00000006, 0x0000003b, 0x00000004, 0x0004002b,
        0x00000006, 0x0000003f, 0x0000000f, 0x0004002b, 0x00000022, 0x0000004e, 0x00000000, 0x0004002b,
        0x00000022, 0x00000053, 0x00000003, 0x0004002b, 0x00000022, 0x00000058, 0x00000002, 0x0004002b,
        0x00000022, 0x0000007c, 0x00000001, 0x0004002b, 0x00000006, 0x00000084, 0x00000020, 0x0004001c,
        0x00000090, 0x0000001e, 0x0000001a, 0x00040020, 0x00000091, 0x00000007, 0x00000090, 0x0004002b,
        0x0000001e, 0x00000094, 0xff7fc99e, 0x00040020, 0x00000095, 0x00000007, 0x0000001e, 0x0004002b,
        0x0000001e, 0x00000099, 0x00000000, 0x00040017, 0x0000009b, 0x0000001e, 0x00000004, 0x0004001c,
        0x0000009c, 0x0000009b, 0x0000001a, 0x00040020, 0x0000009d, 0x00000007, 0x0000009c, 0x0007002c,
        0x0000009b, 0x000000a0, 0x00000099, 0x00000099, 0x00000099, 0x00000099, 0x00040020, 0x000000a1,
        0x00000007, 0x0000009b, 0x0004002b, 0x00000006, 0x000000ae, 0x00000080, 0x0004002b, 0x00000022,
        0x000000b1, 0x00000005, 0x0004002b, 0x00000006, 0x000000d0, 0x00000002, 0x0004002b, 0x00000006,
        0x000000da, 0x00000010, 0x0004002b, 0x00000006, 0x000000e0, 0x00000003, 0x0004002b, 0x00000006,
        0x000000e8, 0x00000040, 0x00030016, 0x000000f3, 0x00000010, 0x00040017, 0x000000f4, 0x000000f3,
        0x00000004, 0x0004002b, 0x00000006, 0x000000f5, 0x00000400, 0x0004001c, 0x000000f6, 0x000000f4,
        0x000000f5, 0x00040020, 0x000000f7, 0x00000004, 0x000000f6, 0x0004003b, 0x000000f7, 0x000000f8,
        0x00000004, 0x0003001d, 0x000000fb, 0x000000f4, 0x0003001e, 0x000000fc, 0x000000fb, 0x00040020,
        0x000000fd, 0x0000000c, 0x000000fc, 0x0004003b, 0x000000fd, 0x000000fe, 0x0000000c, 0x00040020,
        0x00000105, 0x0000000c, 0x000000f4, 0x00040020, 0x00000108, 0x00000004, 0x000000f4, 0x0004002b,
        0x00000006, 0x00000132, 0x00000018, 0x0004002b, 0x00000006, 0x00000137, 0x00000006, 0x0004002b,
        0x00000006, 0x00000158, 0x00000028, 0x0004002b, 0x00000006, 0x0000015d, 0x0000000a, 0x0004002b,
        0x00000006, 0x0000016c, 0x00000030, 0x0004002b, 0x00000006, 0x00000171, 0x0000000c, 0x0004002b,
        0x00000006, 0x00000180, 0x00000038, 0x0004002b, 0x00000006, 0x00000185, 0x0000000e, 0x0004002b,
        0x00000006, 0x00000190, 0x00000108, 0x0003001d, 0x000001be, 0x0000009b, 0x0003001e, 0x000001bf,
        0x000001be, 0x00040020, 0x000001c0, 0x0000000c, 0x000001bf, 0x0004003b, 0x000001c0, 0x000001c1,
        0x0000000c, 0x00040020, 0x000001c6, 0x0000000c, 0x0000009b, 0x0004002b, 0x00000006, 0x0000022d,
        0x00000060, 0x0004002b, 0x00000006, 0x00000274, 0x000000a0, 0x0004002b, 0x00000006, 0x00000298,
        0x000000c0, 0x0004002b, 0x00000006, 0x000002bc, 0x000000e0, 0x00040017, 0x000002e7, 0x00000031,
        0x00000004, 0x0007002c, 0x0000009b, 0x00000308, 0x00000094, 0x00000094, 0x00000094, 0x00000094,
        0x0004002b, 0x00000022, 0x0000030a, 0x00000004, 0x00040020, 0x0000030b, 0x00000009, 0x0000001e,
        0x0004002b, 0x0000001e, 0x00000335, 0xf149f2ca, 0x0004001c, 0x000006a0, 0x0000009c, 0x000000e8,
        0x00040020, 0x000006a1, 0x00000004, 0x000006a0, 0x0004003b, 0x000006a1, 0x000006a2, 0x00000004,
        0x00040020, 0x000006a7, 0x00000004, 0x0000009b, 0x0004002b, 0x00000006, 0x000006be, 0x00000005,
        0x0004002b, 0x00000006, 0x000006c9, 0x00000007, 0x0003001d, 0x000006f5, 0x000000f4, 0x0003001e,
        0x000006f6, 0x000006f5, 0x00040020, 0x000006f7, 0x0000000c, 0x000006f6, 0x0004003b, 0x000006f7,
        0x000006f8, 0x0000000c, 0x00030029, 0x00000031, 0x0000071e, 0x0004002b, 0x000000f3, 0x0000072f,
        0x00000000, 0x0007002c, 0x000000f4, 0x00000730, 0x0000072f, 0x0000072f, 0x0000072f, 0x0000072f,
        0x0004002b, 0x0000001e, 0x00000af4, 0x3f800000, 0x0003001d, 0x00000b17, 0x0000009b, 0x0003001e,
        0x00000b18, 0x00000b17, 0x00040020, 0x00000b19, 0x0000000c, 0x00000b18, 0x0004003b, 0x00000b19,
        0x00000b1a, 0x0000000c, 0x0004002b, 0x0000001e, 0x00000b20, 0xc2b00000, 0x0007002c, 0x0000009b,
        0x00000b21, 0x00000b20, 0x00000b20, 0x00000b20, 0x00000b20, 0x0004002b, 0x0000001e, 0x00000b22,
        0x42b00000, 0x0007002c, 0x0000009b, 0x00000b23, 0x00000b22, 0x00000b22, 0x00000b22, 0x00000b22,
        0x0007002c, 0x0000009b, 0x00000b2c, 0x00000af4, 0x00000af4, 0x00000af4, 0x00000af4, 0x0003001d,
        0x00000b3b, 0x0000009b, 0x0003001e, 0x00000b3c, 0x00000b3b, 0x00040020, 0x00000b3d, 0x0000000c,
        0x00000b3c, 0x0004003b, 0x00000b3d, 0x00000b3e, 0x0000000c, 0x0006002c, 0x00000009, 0x00000b4b,
        0x000000ae, 0x00000015, 0x00000015, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003,
        0x000200f8, 0x00000005, 0x0004003b, 0x00000091, 0x00000092, 0x00000007, 0x0004003b, 0x00000091,
        0x00000097, 0x00000007, 0x0004003b, 0x0000009d, 0x0000009e, 0x00000007, 0x0004003b, 0x0000009d,
        0x000000a3, 0x00000007, 0x00050041, 0x0000000d, 0x0000000e, 0x0000000b, 0x0000000c, 0x0004003d,
        0x00000006, 0x0000000f, 0x0000000e, 0x00050041, 0x0000000d, 0x00000012, 0x00000011, 0x0000000c,
        0x0004003d, 0x00000006, 0x00000013, 0x00000012, 0x00050041, 0x0000000d, 0x00000016, 0x00000011,
        0x00000015, 0x0004003d, 0x00000006, 0x00000017, 0x00000016, 0x00050084, 0x00000006, 0x0000001b,
        0x00000013, 0x0000001a, 0x00050041, 0x00000024, 0x00000025, 0x00000021, 0x00000023, 0x0004003d,
        0x00000006, 0x00000026, 0x00000025, 0x00050086, 0x00000006, 0x00000027, 0x00000017, 0x00000026,
        0x00050084, 0x00000006, 0x0000002a, 0x00000017, 0x0000001a, 0x00050041, 0x00000024, 0x0000002d,
        0x00000021, 0x0000002c, 0x0004003d, 0x00000006, 0x0000002e, 0x0000002d, 0x000500c7, 0x00000006,
        0x00000030, 0x0000002e, 0x0000002f, 0x000500c7, 0x00000006, 0x00000037, 0x0000002e, 0x00000036,
        0x000500ab, 0x00000031, 0x00000038, 0x00000037, 0x0000000c, 0x000500c2, 0x00000006, 0x0000003c,
        0x0000000f, 0x0000003b, 0x000500c7, 0x00000006, 0x00000040, 0x0000000f, 0x0000003f, 0x00050080,
        0x00000006, 0x0000004b, 0x0000001b, 0x0000003c, 0x00050041, 0x00000024, 0x0000004f, 0x00000021,
        0x0000004e, 0x0004003d, 0x00000006, 0x00000050, 0x0000004f, 0x000500b0, 0x00000031, 0x00000051,
        0x0000004b, 0x00000050, 0x00050041, 0x00000024, 0x00000054, 0x00000021, 0x00000053, 0x0004003d,
        0x00000006, 0x00000055, 0x00000054, 0x00050080, 0x00000006, 0x00000057, 0x00000055, 0x0000004b,
        0x00050041, 0x00000024, 0x00000059, 0x00000021, 0x00000058, 0x0004003d, 0x00000006, 0x0000005a,
        0x00000059, 0x00050082, 0x00000006, 0x0000005b, 0x0000005a, 0x00000015, 0x0007000c, 0x00000006,
        0x0000005c, 0x00000001, 0x00000026, 0x00000057, 0x0000005b, 0x00050080, 0x00000006, 0x0000005f,
        0x0000001b, 0x0000001a, 0x0007000c, 0x00000006, 0x00000062, 0x00000001, 0x00000026, 0x0000005f,
        0x00000050, 0x000500ac, 0x00000031, 0x00000066, 0x00000062, 0x0000001b, 0x000300f7, 0x00000069,
        0x00000000, 0x000400fa, 0x00000066, 0x00000068, 0x00000071, 0x000200f8, 0x00000068, 0x00050080,
        0x00000006, 0x0000006d, 0x00000055, 0x00000062, 0x0007000c, 0x00000006, 0x00000070, 0x00000001,
        0x00000026, 0x0000006d, 0x0000005a, 0x000200f9, 0x00000069, 0x000200f8, 0x00000071, 0x000200f9,
        0x00000069, 0x000200f8, 0x00000069, 0x000700f5, 0x00000006, 0x00000c4c, 0x00000070, 0x00000068,
        0x0000000c, 0x00000071, 0x00050084, 0x00000006, 0x00000075, 0x0000003c, 0x0000001a, 0x000300f7,
        0x0000007a, 0x00000000, 0x000400fa, 0x00000051, 0x00000079, 0x00000086, 0x000200f8, 0x00000079,
        0x00050041, 0x00000024, 0x0000007d, 0x00000021, 0x0000007c, 0x0004003d, 0x00000006, 0x0000007e,
        0x0000007d, 0x00050084, 0x00000006, 0x0000007f, 0x0000004b, 0x0000007e, 0x00050080, 0x00000006,
        0x00000081, 0x0000007f, 0x0000002a, 0x00050084, 0x00000006, 0x00000085, 0x00000081, 0x00000084,
        0x000200f9, 0x0000007a, 0x000200f8, 0x00000086, 0x000200f9, 0x0000007a, 0x000200f8, 0x0000007a,
        0x000700f5, 0x00000006, 0x00000c4d, 0x00000085, 0x00000079, 0x0000000c, 0x00000086, 0x000200f9,
        0x00000089, 0x000200f8, 0x00000089, 0x000700f5, 0x00000006, 0x00000c4e, 0x0000000c, 0x0000007a,
        0x000000a7, 0x0000008a, 0x000500b0, 0x00000031, 0x0000008f, 0x00000c4e, 0x0000001a, 0x000400f6,
        0x0000008b, 0x0000008a, 0x00000000, 0x000400fa, 0x0000008f, 0x0000008a, 0x0000008b, 0x000200f8,
        0x0000008a, 0x00050041, 0x00000095, 0x00000096, 0x00000092, 0x00000c4e, 0x0003003e, 0x00000096,
        0x00000094, 0x00050041, 0x00000095, 0x0000009a, 0x00000097, 0x00000c4e, 0x0003003e, 0x0000009a,
        0x00000099, 0x00050041, 0x000000a1, 0x000000a2, 0x0000009e, 0x00000c4e, 0x0003003e, 0x000000a2,
        0x000000a0, 0x00050041, 0x000000a1, 0x000000a5, 0x000000a3, 0x00000c4e, 0x0003003e, 0x000000a5,
        0x000000a0, 0x00050080, 0x00000006, 0x000000a7, 0x00000c4e, 0x0000007c, 0x000200f9, 0x00000089,
        0x000200f8, 0x0000008b, 0x00050084, 0x00000006, 0x000000ab, 0x00000027, 0x00000030, 0x00050084,
        0x00000006, 0x000000af, 0x00000027, 0x000000ae, 0x00050041, 0x00000024, 0x000000b2, 0x00000021,
        0x000000b1, 0x0004003d, 0x00000006, 0x000000b3, 0x000000b2, 0x000200f9, 0x000000b9, 0x000200f8,
        0x000000b9, 0x000700f5, 0x00000006, 0x00000c4f, 0x0000000c, 0x0000008b, 0x00000ada, 0x000000bc,
        0x000500b0, 0x00000031, 0x000000c0, 0x00000c4f, 0x00000c4c, 0x000400f6, 0x000000bb, 0x000000bc,
        0x00000000, 0x000400fa, 0x000000c0, 0x000000ba, 0x000000bb, 0x000200f8, 0x000000ba, 0x000200f9,
        0x000000ca, 0x000200f8, 0x000000ca, 0x000700f5, 0x0000009b, 0x00000ca1, 0x000000a0, 0x000000ba,
        0x00000cd2, 0x000000cd, 0x000700f5, 0x0000009b, 0x00000c94, 0x000000a0, 0x000000ba, 0x00000cd1,
        0x000000cd, 0x000700f5, 0x0000009b, 0x00000c88, 0x000000a0, 0x000000ba, 0x00000cd0, 0x000000cd,
        0x000700f5, 0x0000009b, 0x00000c7d, 0x000000a0, 0x000000ba, 0x00000ccf, 0x000000cd, 0x000700f5,
        0x0000009b, 0x00000c73, 0x000000a0, 0x000000ba, 0x00000cce, 0x000000cd, 0x000700f5, 0x0000009b,
        0x00000c6a, 0x000000a0, 0x000000ba, 0x00000ccd, 0x000000cd, 0x000700f5, 0x0000009b, 0x00000c62,
        0x000000a0, 0x000000ba, 0x00000ccc, 0x000000cd, 0x000700f5, 0x0000009b, 0x00000c5b, 0x000000a0,
        0x000000ba, 0x00000ccb, 0x000000cd, 0x000700f5, 0x00000006, 0x00000c56, 0x0000000c, 0x000000ba,
        0x000002e1, 0x000000cd, 0x000500b0, 0x00000031, 0x000000d1, 0x00000c56, 0x000000d0, 0x000400f6,
        0x000000cc, 0x000000cd, 0x00000002, 0x000400fa, 0x000000d1, 0x000000cb, 0x000000cc, 0x000200f8,
        0x000000cb, 0x00050084, 0x00000006, 0x000000db, 0x00000c56, 0x000000da, 0x00050080, 0x00000006,
        0x000000dd, 0x000000db, 0x00000040, 0x000500c7, 0x00000006, 0x000000e1, 0x0000003c, 0x000000e0,
        0x00050084, 0x00000006, 0x000000e2, 0x000000e1, 0x000000da, 0x000500c2, 0x00000006, 0x000000e4,
        0x0000003c, 0x000000d0, 0x00050080, 0x00000006, 0x000000e5, 0x000000e2, 0x000000e4, 0x00050084,
        0x00000006, 0x000000e9, 0x00000040, 0x000000e8, 0x00050080, 0x00000006, 0x000000eb, 0x000000e9,
        0x000000e5, 0x00050080, 0x00000006, 0x000000ef, 0x00000c4f, 0x0000003c, 0x0007000c, 0x00000006,
        0x000000f2, 0x00000001, 0x00000026, 0x000000ef, 0x0000005b, 0x00050080, 0x00000006, 0x00000101,
        0x000000ab, 0x000000f2, 0x00050084, 0x00000006, 0x00000102, 0x00000101, 0x00000084, 0x00050080,
        0x00000006, 0x00000104, 0x00000102, 0x000000dd, 0x00060041, 0x00000105, 0x00000106, 0x000000fe,
        0x0000004e, 0x00000104, 0x0004003d, 0x000000f4, 0x00000107, 0x00000106, 0x00050041, 0x00000108,
        0x00000109, 0x000000f8, 0x000000eb, 0x0003003e, 0x00000109, 0x00000107, 0x00050080, 0x00000006,
        0x0000010e, 0x000000ef, 0x0000001a, 0x0007000c, 0x00000006, 0x00000110, 0x00000001, 0x00000026,
        0x0000010e, 0x0000005b, 0x00050080, 0x00000006, 0x00000112, 0x000000eb, 0x000000d0, 0x00050080,
        0x00000006, 0x00000115, 0x000000ab, 0x00000110, 0x00050084, 0x00000006, 0x00000116, 0x00000115,
        0x00000084, 0x00050080, 0x00000006, 0x00000118, 0x00000116, 0x000000dd, 0x00060041, 0x00000105,
        0x00000119, 0x000000fe, 0x0000004e, 0x00000118, 0x0004003d, 0x000000f4, 0x0000011a, 0x00000119,
        0x00050041, 0x00000108, 0x0000011b, 0x000000f8, 0x00000112, 0x0003003e, 0x0000011b, 0x0000011a,
        0x00050080, 0x00000006, 0x00000120, 0x000000ef, 0x000000da, 0x0007000c, 0x00000006, 0x00000122,
        0x00000001, 0x00000026, 0x00000120, 0x0000005b, 0x00050080, 0x00000006, 0x00000124, 0x000000eb,
        0x0000003b, 0x00050080, 0x00000006, 0x00000127, 0x000000ab, 0x00000122, 0x00050084, 0x00000006,
        0x00000128, 0x00000127, 0x00000084, 0x00050080, 0x00000006, 0x0000012a, 0x00000128, 0x000000dd,
        0x00060041, 0x00000105, 0x0000012b, 0x000000fe, 0x0000004e, 0x0000012a, 0x0004003d, 0x000000f4,
        0x0000012c, 0x0000012b, 0x00050041, 0x00000108, 0x0000012d, 0x000000f8, 0x00000124, 0x0003003e,
        0x0000012d, 0x0000012c, 0x00050080, 0x00000006, 0x00000133, 0x000000ef, 0x00000132, 0x0007000c,
        0x00000006, 0x00000135, 0x00000001, 0x00000026, 0x00000133, 0x0000005b, 0x00050080, 0x00000006,
        0x00000138, 0x000000eb, 0x00000137, 0x00050080, 0x00000006, 0x0000013b, 0x000000ab, 0x00000135,
        0x00050084, 0x00000006, 0x0000013c, 0x0000013b, 0x00000084, 0x00050080, 0x00000006, 0x0000013e,
        0x0000013c, 0x000000dd, 0x00060041, 0x00000105, 0x0000013f, 0x000000fe, 0x0000004e, 0x0000013e,
        0x0004003d, 0x000000f4, 0x00000140, 0x0000013f, 0x00050041, 0x00000108, 0x00000141, 0x000000f8,
        0x00000138, 0x0003003e, 0x00000141, 0x00000140, 0x00050080, 0x00000006, 0x00000146, 0x000000ef,
        0x00000084, 0x0007000c, 0x00000006, 0x00000148, 0x00000001, 0x00000026, 0x00000146, 0x0000005b,
        0x00050080, 0x00000006, 0x0000014a, 0x000000eb, 0x0000001a, 0x00050080, 0x00000006, 0x0000014d,
        0x000000ab, 0x00000148, 0x00050084, 0x00000006, 0x0000014e, 0x0000014d, 0x00000084, 0x00050080,
        0x00000006, 0x00000150, 0x0000014e, 0x000000dd, 0x00060041, 0x00000105, 0x00000151, 0x000000fe,
        0x0000004e, 0x00000150, 0x0004003d, 0x000000f4, 0x00000152, 0x00000151, 0x00050041, 0x00000108,
        0x00000153, 0x000000f8, 0x0000014a, 0x0003003e, 0x00000153, 0x00000152, 0x00050080, 0x00000006,
        0x00000159, 0x000000ef, 0x00000158, 0x0007000c, 0x00000006, 0x0000015b, 0x00000001, 0x00000026,
        0x00000159, 0x0000005b, 0x00050080, 0x00000006, 0x0000015e, 0x000000eb, 0x0000015d, 0x00050080,
        0x00000006, 0x00000161, 0x000000ab, 0x0000015b, 0x00050084, 0x00000006, 0x00000162, 0x00000161,
        0x00000084, 0x00050080, 0x00000006, 0x00000164, 0x00000162, 0x000000dd, 0x00060041, 0x00000105,
        0x00000165, 0x000000fe, 0x0000004e, 0x00000164, 0x0004003d, 0x000000f4, 0x00000166, 0x00000165,
        0x00050041, 0x00000108, 0x00000167, 0x000000f8, 0x0000015e, 0x0003003e, 0x00000167, 0x00000166,
        0x00050080, 0x00000006, 0x0000016d, 0x000000ef, 0x0000016c, 0x0007000c, 0x00000006, 0x0000016f,
        0x00000001, 0x00000026, 0x0000016d, 0x0000005b, 0x00050080, 0x00000006, 0x00000172, 0x000000eb,
        0x00000171, 0x00050080, 0x00000006, 0x00000175, 0x000000ab, 0x0000016f, 0x00050084, 0x00000006,
        0x00000176, 0x00000175, 0x00000084, 0x00050080, 0x00000006, 0x00000178, 0x00000176, 0x000000dd,
        0x00060041, 0x00000105, 0x00000179, 0x000000fe, 0x0000004e, 0x00000178, 0x0004003d, 0x000000f4,
        0x0000017a, 0x00000179, 0x00050041, 0x00000108, 0x0000017b, 0x000000f8, 0x00000172, 0x0003003e,
        0x0000017b, 0x0000017a, 0x00050080, 0x00000006, 0x00000181, 0x000000ef, 0x00000180, 0x0007000c,
        0x00000006, 0x00000183, 0x00000001, 0x00000026, 0x00000181, 0x0000005b, 0x00050080, 0x00000006,
        0x00000186, 0x000000eb, 0x00000185, 0x00050080, 0x00000006, 0x00000189, 0x000000ab, 0x00000183,
        0x00050084, 0x00000006, 0x0000018a, 0x00000189, 0x00000084, 0x00050080, 0x00000006, 0x0000018c,
        0x0000018a, 0x000000dd, 0x00060041, 0x00000105, 0x0000018d, 0x000000fe, 0x0000004e, 0x0000018c,
        0x0004003d, 0x000000f4, 0x0000018e, 0x0000018d, 0x00050041, 0x00000108, 0x0000018f, 0x000000f8,
        0x00000186, 0x0003003e, 0x0000018f, 0x0000018e, 0x000400e0, 0x000000d0, 0x000000d0, 0x00000190,
        0x000200f9, 0x00000192, 0x000200f8, 0x00000192, 0x000700f5, 0x0000009b, 0x00000cd2, 0x00000ca1,
        0x000000cb, 0x00000ce2, 0x00000193, 0x000700f5, 0x0000009b, 0x00000cd1, 0x00000c94, 0x000000cb,
        0x00000ce1, 0x00000193, 0x000700f5, 0x0000009b, 0x00000cd0, 0x00000c88, 0x000000cb, 0x00000ce0,
        0x00000193, 0x000700f5, 0x0000009b, 0x00000ccf, 0x00000c7d, 0x000000cb, 0x00000cdf, 0x00000193,
        0x000700f5, 0x0000009b, 0x00000cce, 0x00000c73, 0x000000cb, 0x00000cde, 0x00000193, 0x000700f5,
        0x0000009b, 0x00000ccd, 0x00000c6a, 0x000000cb, 0x00000cdd, 0x00000193, 0x000700f5, 0x0000009b,
        0x00000ccc, 0x00000c62, 0x000000cb, 0x00000cdc, 0x00000193, 0x000700f5, 0x0000009b, 0x00000ccb,
        0x00000c5b, 0x000000cb, 0x00000cdb, 0x00000193, 0x000700f5, 0x00000006, 0x00000cc9, 0x0000000c,
        0x000000cb, 0x000002df, 0x00000193, 0x000500b0, 0x00000031, 0x00000198, 0x00000cc9, 0x000000da,
        0x000400f6, 0x00000194, 0x00000193, 0x00000002, 0x000400fa, 0x00000198, 0x00000193, 0x00000194,
        0x000200f8, 0x00000193, 0x00050080, 0x00000006, 0x0000019d, 0x000000db, 0x00000cc9, 0x00050084,
        0x00000006, 0x000001a2, 0x00000cc9, 0x000000e8, 0x00050080, 0x00000006, 0x000001a4, 0x000001a2,
        0x00000040, 0x00050041, 0x00000108, 0x000001a8, 0x000000f8, 0x000001a4, 0x0004003d, 0x000000f4,
        0x000001a9, 0x000001a8, 0x00040073, 0x0000009b, 0x000001aa, 0x000001a9, 0x00050080, 0x00000006,
        0x000001ad, 0x000001a4, 0x000000da, 0x00050041, 0x00000108, 0x000001ae, 0x000000f8, 0x000001ad,
        0x0004003d, 0x000000f4, 0x000001af, 0x000001ae, 0x00040073, 0x0000009b, 0x000001b0, 0x000001af,
        0x00050080, 0x00000006, 0x000001b3, 0x000001a4, 0x00000084, 0x00050041, 0x00000108, 0x000001b4,
        0x000000f8, 0x000001b3, 0x0004003d, 0x000000f4, 0x000001b5, 0x000001b4, 0x00040073, 0x0000009b,
        0x000001b6, 0x000001b5, 0x00050080, 0x00000006, 0x000001b9, 0x000001a4, 0x0000016c, 0x00050041,
        0x00000108, 0x000001ba, 0x000000f8, 0x000001b9, 0x0004003d, 0x000000f4, 0x000001bb, 0x000001ba,
        0x00040073, 0x0000009b, 0x000001bc, 0x000001bb, 0x00050080, 0x00000006, 0x000001c5, 0x00000c4d,
        0x0000019d, 0x00060041, 0x000001c6, 0x000001c7, 0x000001c1, 0x0000004e, 0x000001c5, 0x0004003d,
        0x0000009b, 0x000001c8, 0x000001c7, 0x00050094, 0x0000001e, 0x000001cb, 0x000001c8, 0x000001aa,
        0x00050051, 0x0000001e, 0x000001cd, 0x00000ccb, 0x00000000, 0x00050081, 0x0000001e, 0x000001ce,
        0x000001cd, 0x000001cb, 0x00050094, 0x0000001e, 0x000001d2, 0x000001c8, 0x000001b0, 0x00050051,
        0x0000001e, 0x000001d4, 0x00000ccb, 0x00000001, 0x00050081, 0x0000001e, 0x000001d5, 0x000001d4,
        0x000001d2, 0x00050094, 0x0000001e, 0x000001d9, 0x000001c8, 0x000001b6, 0x00050051, 0x0000001e,
        0x000001db, 0x00000ccb, 0x00000002, 0x00050081, 0x0000001e, 0x000001dc, 0x000001db, 0x000001d9,
        0x00050094, 0x0000001e, 0x000001e0, 0x000001c8, 0x000001bc, 0x00050051, 0x0000001e, 0x000001e2,
        0x00000ccb, 0x00000003, 0x00050081, 0x0000001e, 0x000001e3, 0x000001e2, 0x000001e0, 0x00070050,
        0x0000009b, 0x00000cdb, 0x000001ce, 0x000001d5, 0x000001dc, 0x000001e3, 0x00050080, 0x00000006,
        0x000001e7, 0x00000c4d, 0x00000084, 0x00050080, 0x00000006, 0x000001e9, 0x000001e7, 0x0000019d,
        0x00060041, 0x000001c6, 0x000001ea, 0x000001c1, 0x0000004e, 0x000001e9, 0x0004003d, 0x0000009b,
        0x000001eb, 0x000001ea, 0x00050094, 0x0000001e, 0x000001ee, 0x000001eb, 0x000001aa, 0x00050051,
        0x0000001e, 0x000001f0, 0x00000ccc, 0x00000000, 0x00050081, 0x0000001e, 0x000001f1, 0x000001f0,
        0x000001ee, 0x00050094, 0x0000001e, 0x000001f5, 0x000001eb, 0x000001b0, 0x00050051, 0x0000001e,
        0x000001f7, 0x00000ccc, 0x00000001, 0x00050081, 0x0000001e, 0x000001f8, 0x000001f7, 0x000001f5,
        0x00050094, 0x0000001e, 0x000001fc, 0x000001eb, 0x000001b6, 0x00050051, 0x0000001e, 0x000001fe,
        0x00000ccc, 0x00000002, 0x00050081, 0x0000001e, 0x000001ff, 0x000001fe, 0x000001fc, 0x00050094,
        0x0000001e, 0x00000203, 0x000001eb, 0x000001bc, 0x00050051, 0x0000001e, 0x00000205, 0x00000ccc,
        0x00000003, 0x00050081, 0x0000001e, 0x00000206, 0x00000205, 0x00000203, 0x00070050, 0x0000009b,
        0x00000cdc, 0x000001f1, 0x000001f8, 0x000001ff, 0x00000206, 0x00050080, 0x00000006, 0x0000020a,
        0x00000c4d, 0x000000e8, 0x00050080, 0x00000006, 0x0000020c, 0x0000020a, 0x0000019d, 0x00060041,
        0x000001c6, 0x0000020d, 0x000001c1, 0x0000004e, 0x0000020c, 0x0004003d, 0x0000009b, 0x0000020e,
        0x0000020d, 0x00050094, 0x0000001e, 0x00000211, 0x0000020e, 0x000001aa, 0x00050051, 0x0000001e,
        0x00000213, 0x00000ccd, 0x00000000, 0x00050081, 0x0000001e, 0x00000214, 0x00000213, 0x00000211,
        0x00050094, 0x0000001e, 0x00000218, 0x0000020e, 0x000001b0, 0x00050051, 0x0000001e, 0x0000021a,
        0x00000ccd, 0x00000001, 0x00050081, 0x0000001e, 0x0000021b, 0x0000021a, 0x00000218, 0x00050094,
        0x0000001e, 0x0000021f, 0x0000020e, 0x000001b6, 0x00050051, 0x0000001e, 0x00000221, 0x00000ccd,
        0x00000002, 0x00050081, 0x0000001e, 0x00000222, 0x00000221, 0x0000021f, 0x00050094, 0x0000001e,
        0x00000226, 0x0000020e, 0x000001bc, 0x00050051, 0x0000001e, 0x00000228, 0x00000ccd, 0x00000003,
        0x00050081, 0x0000001e, 0x00000229, 0x00000228, 0x00000226, 0x00070050, 0x0000009b, 0x00000cdd,
        0x00000214, 0x0000021b, 0x00000222, 0x00000229, 0x00050080, 0x00000006, 0x0000022e, 0x00000c4d,
        0x0000022d, 0x00050080, 0x00000006, 0x00000230, 0x0000022e, 0x0000019d, 0x00060041, 0x000001c6,
        0x00000231, 0x000001c1, 0x0000004e, 0x00000230, 0x0004003d, 0x0000009b, 0x00000232, 0x00000231,
        0x00050094, 0x0000001e, 0x00000235, 0x00000232, 0x000001aa, 0x00050051, 0x0000001e, 0x00000237,
        0x00000cce, 0x00000000, 0x00050081, 0x0000001e, 0x00000238, 0x00000237, 0x00000235, 0x00050094,
        0x0000001e, 0x0000023c, 0x00000232, 0x000001b0, 0x00050051, 0x0000001e, 0x0000023e, 0x00000cce,
        0x00000001, 0x00050081, 0x0000001e, 0x0000023f, 0x0000023e, 0x0000023c, 0x00050094, 0x0000001e,
        0x00000243, 0x00000232, 0x000001b6, 0x00050051, 0x0000001e, 0x00000245, 0x00000cce, 0x00000002,
        0x00050081, 0x0000001e, 0x00000246, 0x00000245, 0x00000243, 0x00050094, 0x0000001e, 0x0000024a,
        0x00000232, 0x000001bc, 0x00050051, 0x0000001e, 0x0000024c, 0x00000cce, 0x00000003, 0x00050081,
        0x0000001e, 0x0000024d, 0x0000024c, 0x0000024a, 0x00070050, 0x0000009b, 0x00000cde, 0x00000238,
        0x0000023f, 0x00000246, 0x0000024d, 0x00050080, 0x00000006, 0x00000251, 0x00000c4d, 0x000000ae,
        0x00050080, 0x00000006, 0x00000253, 0x00000251, 0x0000019d, 0x00060041, 0x000001c6, 0x00000254,
        0x000001c1, 0x0000004e, 0x00000253, 0x0004003d, 0x0000009b, 0x00000255, 0x00000254, 0x00050094,
        0x0000001e, 0x00000258, 0x00000255, 0x000001aa, 0x00050051, 0x0000001e, 0x0000025a, 0x00000ccf,
        0x00000000, 0x00050081, 0x0000001e, 0x0000025b, 0x0000025a, 0x00000258, 0x00050094, 0x0000001e,
        0x0000025f, 0x00000255, 0x000001b0, 0x00050051, 0x0000001e, 0x00000261, 0x00000ccf, 0x00000001,
        0x00050081, 0x0000001e, 0x00000262, 0x00000261, 0x0000025f, 0x00050094, 0x0000001e, 0x00000266,
        0x00000255, 0x000001b6, 0x00050051, 0x0000001e, 0x00000268, 0x00000ccf, 0x00000002, 0x00050081,
        0x0000001e, 0x00000269, 0x00000268, 0x00000266, 0x00050094, 0x0000001e, 0x0000026d, 0x00000255,
        0x000001bc, 0x00050051, 0x0000001e, 0x0000026f, 0x00000ccf, 0x00000003, 0x00050081, 0x0000001e,
        0x00000270, 0x0000026f, 0x0000026d, 0x00070050, 0x0000009b, 0x00000cdf, 0x0000025b, 0x00000262,
        0x00000269, 0x00000270, 0x00050080, 0x00000006, 0x00000275, 0x00000c4d, 0x00000274, 0x00050080,
        0x00000006, 0x00000277, 0x00000275, 0x0000019d, 0x00060041, 0x000001c6, 0x00000278, 0x000001c1,
        0x0000004e, 0x00000277, 0x0004003d, 0x0000009b, 0x00000279, 0x00000278, 0x00050094, 0x0000001e,
        0x0000027c, 0x00000279, 0x000001aa, 0x00050051, 0x0000001e, 0x0000027e, 0x00000cd0, 0x00000000,
        0x00050081, 0x0000001e, 0x0000027f, 0x0000027e, 0x0000027c, 0x00050094, 0x0000001e, 0x00000283,
        0x00000279, 0x000001b0, 0x00050051, 0x0000001e, 0x00000285, 0x00000cd0, 0x00000001, 0x00050081,
        0x0000001e, 0x00000286, 0x00000285, 0x00000283, 0x00050094, 0x0000001e, 0x0000028a, 0x00000279,
        0x000001b6, 0x00050051, 0x0000001e, 0x0000028c, 0x00000cd0, 0x00000002, 0x00050081, 0x0000001e,
        0x0000028d, 0x0000028c, 0x0000028a, 0x00050094, 0x0000001e, 0x00000291, 0x00000279, 0x000001bc,
        0x00050051, 0x0000001e, 0x00000293, 0x00000cd0, 0x00000003, 0x00050081, 0x0000001e, 0x00000294,
        0x00000293, 0x00000291, 0x00070050, 0x0000009b, 0x00000ce0, 0x0000027f, 0x00000286, 0x0000028d,
        0x00000294, 0x00050080, 0x00000006, 0x00000299, 0x00000c4d, 0x00000298, 0x00050080, 0x00000006,
        0x0000029b, 0x00000299, 0x0000019d, 0x00060041, 0x000001c6, 0x0000029c, 0x000001c1, 0x0000004e,
        0x0000029b, 0x0004003d, 0x0000009b, 0x0000029d, 0x0000029c, 0x00050094, 0x0000001e, 0x000002a0,
        0x0000029d, 0x000001aa, 0x00050051, 0x0000001e, 0x000002a2, 0x00000cd1, 0x00000000, 0x00050081,
        0x0000001e, 0x000002a3, 0x000002a2, 0x000002a0, 0x00050094, 0x0000001e, 0x000002a7, 0x0000029d,
        0x000001b0, 0x00050051, 0x0000001e, 0x000002a9, 0x00000cd1, 0x00000001, 0x00050081, 0x0000001e,
        0x000002aa, 0x000002a9, 0x000002a7, 0x00050094, 0x0000001e, 0x000002ae, 0x0000029d, 0x000001b6,
        0x00050051, 0x0000001e, 0x000002b0, 0x00000cd1, 0x00000002, 0x00050081, 0x0000001e, 0x000002b1,
        0x000002b0, 0x000002ae, 0x00050094, 0x0000001e, 0x000002b5, 0x0000029d, 0x000001bc, 0x00050051,
        0x0000001e, 0x000002b7, 0x00000cd1, 0x00000003, 0x00050081, 0x0000001e, 0x000002b8, 0x000002b7,
        0x000002b5, 0x00070050, 0x0000009b, 0x00000ce1, 0x000002a3, 0x000002aa, 0x000002b1, 0x000002b8,
        0x00050080, 0x00000006, 0x000002bd, 0x00000c4d, 0x000002bc, 0x00050080, 0x00000006, 0x000002bf,
        0x000002bd, 0x0000019d, 0x00060041, 0x000001c6, 0x000002c0, 0x000001c1, 0x0000004e, 0x000002bf,
        0x0004003d, 0x0000009b, 0x000002c1, 0x000002c0, 0x00050094, 0x0000001e, 0x000002c4, 0x000002c1,
        0x000001aa, 0x00050051, 0x0000001e, 0x000002c6, 0x00000cd2, 0x00000000, 0x00050081, 0x0000001e,
        0x000002c7, 0x000002c6, 0x000002c4, 0x00050094, 0x0000001e, 0x000002cb, 0x000002c1, 0x000001b0,
        0x00050051, 0x0000001e, 0x000002cd, 0x00000cd2, 0x00000001, 0x00050081, 0x0000001e, 0x000002ce,
        0x000002cd, 0x000002cb, 0x00050094, 0x0000001e, 0x000002d2, 0x000002c1, 0x000001b6, 0x00050051,
        0x0000001e, 0x000002d4, 0x00000cd2, 0x00000002, 0x00050081, 0x0000001e, 0x000002d5, 0x000002d4,
        0x000002d2, 0x00050094, 0x0000001e, 0x000002d9, 0x000002c1, 0x000001bc, 0x00050051, 0x0000001e,
        0x000002db, 0x00000cd2, 0x00000003, 0x00050081, 0x0000001e, 0x000002dc, 0x000002db, 0x000002d9,
        0x00070050, 0x0000009b, 0x00000ce2, 0x000002c7, 0x000002ce, 0x000002d5, 0x000002dc, 0x00050080,
        0x00000006, 0x000002df, 0x00000cc9, 0x0000007c, 0x000200f9, 0x00000192, 0x000200f8, 0x00000194,
        0x000400e0, 0x000000d0, 0x000000d0, 0x00000190, 0x000200f9, 0x000000cd, 0x000200f8, 0x000000cd,
        0x00050080, 0x00000006, 0x000002e1, 0x00000c56, 0x0000007c, 0x000200f9, 0x000000ca, 0x000200f8,
        0x000000cc, 0x00050084, 0x00000006, 0x000002e5, 0x00000040, 0x0000003b, 0x00050080, 0x00000006,
        0x000002e6, 0x00000c4f, 0x000002e5, 0x000500b2, 0x00000031, 0x000002ed, 0x000002e6, 0x0000005c,
        0x000500a7, 0x00000031, 0x000002ee, 0x00000051, 0x000002ed, 0x000300f7, 0x000002f1, 0x00000000,
        0x000400fa, 0x00000051, 0x000002f0, 0x000002f1, 0x000200f8, 0x000002f0, 0x00050080, 0x00000006,
        0x000002f3, 0x000002e6, 0x00000015, 0x000500b2, 0x00000031, 0x000002f5, 0x000002f3, 0x0000005c,
        0x000200f9, 0x000002f1, 0x000200f8, 0x000002f1, 0x000700f5, 0x00000031, 0x000002f6, 0x00000051,
        0x000000cc, 0x000002f5, 0x000002f0, 0x000300f7, 0x000002f9, 0x00000000, 0x000400fa, 0x00000051,
        0x000002f8, 0x000002f9, 0x000200f8, 0x000002f8, 0x00050080, 0x00000006, 0x000002fb, 0x000002e6,
        0x000000d0, 0x000500b2, 0x00000031, 0x000002fd, 0x000002fb, 0x0000005c, 0x000200f9, 0x000002f9,
        0x000200f8, 0x000002f9, 0x000700f5, 0x00000031, 0x000002fe, 0x00000051, 0x000002f1, 0x000002fd,
        0x000002f8, 0x000300f7, 0x00000301, 0x00000000, 0x000400fa, 0x00000051, 0x00000300, 0x00000301,
        0x000200f8, 0x00000300, 0x00050080, 0x00000006, 0x00000303, 0x000002e6, 0x000000e0, 0x000500b2,
        0x00000031, 0x00000305, 0x00000303, 0x0000005c, 0x000200f9, 0x00000301, 0x000200f8, 0x00000301,
        0x000700f5, 0x00000031, 0x00000306, 0x00000051, 0x000002f9, 0x00000305, 0x00000300, 0x00070050,
        0x000002e7, 0x00000307, 0x000002ee, 0x000002f6, 0x000002fe, 0x00000306, 0x00050041, 0x0000030b,
        0x0000030c, 0x00000021, 0x0000030a, 0x0004003d, 0x0000001e, 0x0000030d, 0x0000030c, 0x0005008e,
        0x0000009b, 0x0000030e, 0x00000c5b, 0x0000030d, 0x000600a9, 0x0000009b, 0x00000310, 0x00000307,
        0x0000030e, 0x00000308, 0x00050051, 0x0000001e, 0x00000313, 0x00000310, 0x00000000, 0x00050051,
        0x0000001e, 0x00000315, 0x00000310, 0x00000001, 0x0007000c, 0x0000001e, 0x00000316, 0x00000001,
        0x00000028, 0x00000313, 0x00000315, 0x00050051, 0x0000001e, 0x00000318, 0x00000310, 0x00000002,
        0x00050051, 0x0000001e, 0x0000031a, 0x00000310, 0x00000003, 0x0007000c, 0x0000001e, 0x0000031b,
        0x00000001, 0x00000028, 0x00000318, 0x0000031a, 0x0007000c, 0x0000001e, 0x0000031c, 0x00000001,
        0x00000028, 0x00000316, 0x0000031b, 0x0006015a, 0x0000001e, 0x0000031f, 0x000000e0, 0x0000031c,
        0x00000015, 0x0007000c, 0x0000001e, 0x00000320, 0x00000001, 0x00000028, 0x0000031c, 0x0000031f,
        0x0006015a, 0x0000001e, 0x00000323, 0x000000e0, 0x00000320, 0x000000d0, 0x0007000c, 0x0000001e,
        0x00000324, 0x00000001, 0x00000028, 0x00000320, 0x00000323, 0x0006015a, 0x0000001e, 0x00000327,
        0x000000e0, 0x00000324, 0x0000003b, 0x0007000c, 0x0000001e, 0x00000328, 0x00000001, 0x00000028,
        0x00000324, 0x00000327, 0x0006015a, 0x0000001e, 0x0000032b, 0x000000e0, 0x00000328, 0x0000001a,
        0x0007000c, 0x0000001e, 0x0000032c, 0x00000001, 0x00000028, 0x00000328, 0x0000032b, 0x00050041,
        0x00000095, 0x0000032e, 0x00000092, 0x0000004e, 0x0004003d, 0x0000001e, 0x0000032f, 0x0000032e,
        0x0007000c, 0x0000001e, 0x00000331, 0x00000001, 0x00000028, 0x0000032f, 0x0000032c, 0x0004003d,
        0x0000001e, 0x00000334, 0x0000032e, 0x000500ba, 0x00000031, 0x00000336, 0x00000334, 0x00000335,
        0x000500ba, 0x00000031, 0x00000338, 0x00000331, 0x00000335, 0x000500a7, 0x00000031, 0x00000339,
        0x00000336, 0x00000338, 0x000300f7, 0x0000033c, 0x00000000, 0x000400fa, 0x00000339, 0x0000033b,
        0x00000342, 0x000200f8, 0x0000033b, 0x0004003d, 0x0000001e, 0x0000033e, 0x0000032e, 0x00050083,
        0x0000001e, 0x00000340, 0x0000033e, 0x00000331, 0x0006000c, 0x0000001e, 0x00000341, 0x00000001,
        0x0000001b, 0x00000340, 0x000200f9, 0x0000033c, 0x000200f8, 0x00000342, 0x000200f9, 0x0000033c,
        0x000200f8, 0x0000033c, 0x000700f5, 0x0000001e, 0x00000c5c, 0x00000341, 0x0000033b, 0x00000099,
        0x00000342, 0x00070050, 0x0000009b, 0x00000347, 0x00000331, 0x00000331, 0x00000331, 0x00000331,
        0x00050083, 0x0000009b, 0x00000348, 0x00000310, 0x00000347, 0x0006000c, 0x0000009b, 0x00000349,
        0x00000001, 0x0000001b, 0x00000348, 0x000600a9, 0x0000009b, 0x0000034b, 0x00000307, 0x00000349,
        0x000000a0, 0x00050051, 0x0000001e, 0x0000034e, 0x0000034b, 0x00000000, 0x00050051, 0x0000001e,
        0x00000350, 0x0000034b, 0x00000001, 0x00050081, 0x0000001e, 0x00000351, 0x0000034e, 0x00000350,
        0x00050051, 0x0000001e, 0x00000353, 0x0000034b, 0x00000002, 0x00050051, 0x0000001e, 0x00000355,
        0x0000034b, 0x00000003, 0x00050081, 0x0000001e, 0x00000356, 0x00000353, 0x00000355, 0x00050081,
        0x0000001e, 0x00000357, 0x00000351, 0x00000356, 0x0006015a, 0x0000001e, 0x00000359, 0x000000e0,
        0x00000357, 0x00000015, 0x00050081, 0x0000001e, 0x0000035b, 0x00000357, 0x00000359, 0x0006015a,
        0x0000001e, 0x0000035d, 0x000000e0, 0x0000035b, 0x000000d0, 0x00050081, 0x0000001e, 0x0000035f,
        0x0000035b, 0x0000035d, 0x0006015a, 0x0000001e, 0x00000361, 0x000000e0, 0x0000035f, 0x0000003b,
        0x00050081, 0x0000001e, 0x00000363, 0x0000035f, 0x00000361, 0x0006015a, 0x0000001e, 0x00000365,
        0x000000e0, 0x00000363, 0x0000001a, 0x00050081, 0x0000001e, 0x00000367, 0x00000363, 0x00000365,
        0x00050041, 0x00000095, 0x00000368, 0x00000097, 0x0000004e, 0x0004003d, 0x0000001e, 0x00000369,
        0x00000368, 0x00050085, 0x0000001e, 0x0000036b, 0x00000369, 0x00000c5c, 0x00050081, 0x0000001e,
        0x0000036d, 0x0000036b, 0x00000367, 0x0003003e, 0x00000368, 0x0000036d, 0x0003003e, 0x0000032e,
        0x00000331, 0x00050041, 0x000000a1, 0x00000372, 0x0000009e, 0x0000004e, 0x0004003d, 0x0000009b,
        0x00000373, 0x00000372, 0x0005008e, 0x0000009b, 0x00000374, 0x00000373, 0x00000c5c, 0x0003003e,
        0x00000372, 0x00000374, 0x00050041, 0x000000a1, 0x00000377, 0x000000a3, 0x0000004e, 0x0004003d,
        0x0000009b, 0x00000378, 0x00000377, 0x0005008e, 0x0000009b, 0x00000379, 0x00000378, 0x00000c5c,
        0x0003003e, 0x00000377, 0x00000379, 0x0005008e, 0x0000009b, 0x0000037e, 0x00000c62, 0x0000030d,
        0x000600a9, 0x0000009b, 0x00000380, 0x00000307, 0x0000037e, 0x00000308, 0x00050051, 0x0000001e,
        0x00000383, 0x00000380, 0x00000000, 0x00050051, 0x0000001e, 0x00000385, 0x00000380, 0x00000001,
        0x0007000c, 0x0000001e, 0x00000386, 0x00000001, 0x00000028, 0x00000383, 0x00000385, 0x00050051,
        0x0000001e, 0x00000388, 0x00000380, 0x00000002, 0x00050051, 0x0000001e, 0x0000038a, 0x00000380,
        0x00000003, 0x0007000c, 0x0000001e, 0x0000038b, 0x00000001, 0x00000028, 0x00000388, 0x0000038a,
        0x0007000c, 0x0000001e, 0x0000038c, 0x00000001, 0x00000028, 0x00000386, 0x0000038b, 0x0006015a,
        0x0000001e, 0x0000038f, 0x000000e0, 0x0000038c, 0x00000015, 0x0007000c, 0x0000001e, 0x00000390,
        0x00000001, 0x00000028, 0x0000038c, 0x0000038f, 0x0006015a, 0x0000001e, 0x00000393, 0x000000e0,
        0x00000390, 0x000000d0, 0x0007000c, 0x0000001e, 0x00000394, 0x00000001, 0x00000028, 0x00000390,
        0x00000393, 0x0006015a, 0x0000001e, 0x00000397, 0x000000e0, 0x00000394, 0x0000003b, 0x0007000c,
        0x0000001e, 0x00000398, 0x00000001, 0x00000028, 0x00000394, 0x00000397, 0x0006015a, 0x0000001e,
        0x0000039b, 0x000000e0, 0x00000398, 0x0000001a, 0x0007000c, 0x0000001e, 0x0000039c, 0x00000001,
        0x00000028, 0x00000398, 0x0000039b, 0x00050041, 0x00000095, 0x0000039e, 0x00000092, 0x0000007c,
        0x0004003d, 0x0000001e, 0x0000039f, 0x0000039e, 0x0007000c, 0x0000001e, 0x000003a1, 0x00000001,
        0x00000028, 0x0000039f, 0x0000039c, 0x0004003d, 0x0000001e, 0x000003a4, 0x0000039e, 0x000500ba,
        0x00000031, 0x000003a5, 0x000003a4, 0x00000335, 0x000500ba, 0x00000031, 0x000003a7, 0x000003a1,
        0x00000335, 0x000500a7, 0x00000031, 0x000003a8, 0x000003a5, 0x000003a7, 0x000300f7, 0x000003ab,
        0x00000000, 0x000400fa, 0x000003a8, 0x000003aa, 0x000003b1, 0x000200f8, 0x000003aa, 0x0004003d,
        0x0000001e, 0x000003ad, 0x0000039e, 0x00050083, 0x0000001e, 0x000003af, 0x000003ad, 0x000003a1,
        0x0006000c, 0x0000001e, 0x000003b0, 0x00000001, 0x0000001b, 0x000003af, 0x000200f9, 0x000003ab,
        0x000200f8, 0x000003b1, 0x000200f9, 0x000003ab, 0x000200f8, 0x000003ab, 0x000700f5, 0x0000001e,
        0x00000c63, 0x000003b0, 0x000003aa, 0x00000099, 0x000003b1, 0x00070050, 0x0000009b, 0x000003b6,
        0x000003a1, 0x000003a1, 0x000003a1, 0x000003a1, 0x00050083, 0x0000009b, 0x000003b7, 0x00000380,
        0x000003b6, 0x0006000c, 0x0000009b, 0x000003b8, 0x00000001, 0x0000001b, 0x000003b7, 0x000600a9,
        0x0000009b, 0x000003ba, 0x00000307, 0x000003b8, 0x000000a0, 0x00050051, 0x0000001e, 0x000003bd,
        0x000003ba, 0x00000000, 0x00050051, 0x0000001e, 0x000003bf, 0x000003ba, 0x00000001, 0x00050081,
        0x0000001e, 0x000003c0, 0x000003bd, 0x000003bf, 0x00050051, 0x0000001e, 0x000003c2, 0x000003ba,
        0x00000002, 0x00050051, 0x0000001e, 0x000003c4, 0x000003ba, 0x00000003, 0x00050081, 0x0000001e,
        0x000003c5, 0x000003c2, 0x000003c4, 0x00050081, 0x0000001e, 0x000003c6, 0x000003c0, 0x000003c5,
        0x0006015a, 0x0000001e, 0x000003c8, 0x000000e0, 0x000003c6, 0x00000015, 0x00050081, 0x0000001e,
        0x000003ca, 0x000003c6, 0x000003c8, 0x0006015a, 0x0000001e, 0x000003cc, 0x000000e0, 0x000003ca,
        0x000000d0, 0x00050081, 0x0000001e, 0x000003ce, 0x000003ca, 0x000003cc, 0x0006015a, 0x0000001e,
        0x000003d0, 0x000000e0, 0x000003ce, 0x0000003b, 0x00050081, 0x0000001e, 0x000003d2, 0x000003ce,
        0x000003d0, 0x0006015a, 0x0000001e, 0x000003d4, 0x000000e0, 0x000003d2, 0x0000001a, 0x00050081,
        0x0000001e, 0x000003d6, 0x000003d2, 0x000003d4, 0x00050041, 0x00000095, 0x000003d7, 0x00000097,
        0x0000007c, 0x0004003d, 0x0000001e, 0x000003d8, 0x000003d7, 0x00050085, 0x0000001e, 0x000003da,
        0x000003d8, 0x00000c63, 0x00050081, 0x0000001e, 0x000003dc, 0x000003da, 0x000003d6, 0x0003003e,
        0x000003d7, 0x000003dc, 0x0003003e, 0x0000039e, 0x000003a1, 0x00050041, 0x000000a1, 0x000003e1,
        0x0000009e, 0x0000007c, 0x0004003d, 0x0000009b, 0x000003e2, 0x000003e1, 0x0005008e, 0x0000009b,
        0x000003e3, 0x000003e2, 0x00000c63, 0x0003003e, 0x000003e1, 0x000003e3, 0x00050041, 0x000000a1,
        0x000003e6, 0x000000a3, 0x0000007c, 0x0004003d, 0x0000009b, 0x000003e7, 0x000003e6, 0x0005008e,
        0x0000009b, 0x000003e8, 0x000003e7, 0x00000c63, 0x0003003e, 0x000003e6, 0x000003e8, 0x0005008e,
        0x0000009b, 0x000003ed, 0x00000c6a, 0x0000030d, 0x000600a9, 0x0000009b, 0x000003ef, 0x00000307,
        0x000003ed, 0x00000308, 0x00050051, 0x0000001e, 0x000003f2, 0x000003ef, 0x00000000, 0x00050051,
        0x0000001e, 0x000003f4, 0x000003ef, 0x00000001, 0x0007000c, 0x0000001e, 0x000003f5, 0x00000001,
        0x00000028, 0x000003f2, 0x000003f4, 0x00050051, 0x0000001e, 0x000003f7, 0x000003ef, 0x00000002,
        0x00050051, 0x0000001e, 0x000003f9, 0x000003ef, 0x00000003, 0x0007000c, 0x0000001e, 0x000003fa,
        0x00000001, 0x00000028, 0x000003f7, 0x000003f9, 0x0007000c, 0x0000001e, 0x000003fb, 0x00000001,
        0x00000028, 0x000003f5, 0x000003fa, 0x0006015a, 0x0000001e, 0x000003fe, 0x000000e0, 0x000003fb,
        0x00000015, 0x0007000c, 0x0000001e, 0x000003ff, 0x00000001, 0x00000028, 0x000003fb, 0x000003fe,
        0x0006015a, 0x0000001e, 0x00000402, 0x000000e0, 0x000003ff, 0x000000d0, 0x0007000c, 0x0000001e,
        0x00000403, 0x00000001, 0x00000028, 0x000003ff, 0x00000402, 0x0006015a, 0x0000001e, 0x00000406,
        0x000000e0, 0x00000403, 0x0000003b, 0x0007000c, 0x0000001e, 0x00000407, 0x00000001, 0x00000028,
        0x00000403, 0x00000406, 0x0006015a, 0x0000001e, 0x0000040a, 0x000000e0, 0x00000407, 0x0000001a,
        0x0007000c, 0x0000001e, 0x0000040b, 0x00000001, 0x00000028, 0x00000407, 0x0000040a, 0x00050041,
        0x00000095, 0x0000040d, 0x00000092, 0x00000058, 0x0004003d, 0x0000001e, 0x0000040e, 0x0000040d,
        0x0007000c, 0x0000001e, 0x00000410, 0x00000001, 0x00000028, 0x0000040e, 0x0000040b, 0x0004003d,
        0x0000001e, 0x00000413, 0x0000040d, 0x000500ba, 0x00000031, 0x00000414, 0x00000413, 0x00000335,
        0x000500ba, 0x00000031, 0x00000416, 0x00000410, 0x00000335, 0x000500a7, 0x00000031, 0x00000417,
        0x00000414, 0x00000416, 0x000300f7, 0x0000041a, 0x00000000, 0x000400fa, 0x00000417, 0x00000419,
        0x00000420, 0x000200f8, 0x00000419, 0x0004003d, 0x0000001e, 0x0000041c, 0x0000040d, 0x00050083,
        0x0000001e, 0x0000041e, 0x0000041c, 0x00000410, 0x0006000c, 0x0000001e, 0x0000041f, 0x00000001,
        0x0000001b, 0x0000041e, 0x000200f9, 0x0000041a, 0x000200f8, 0x00000420, 0x000200f9, 0x0000041a,
        0x000200f8, 0x0000041a, 0x000700f5, 0x0000001e, 0x00000c6b, 0x0000041f, 0x00000419, 0x00000099,
        0x00000420, 0x00070050, 0x0000009b, 0x00000425, 0x00000410, 0x00000410, 0x00000410, 0x00000410,
        0x00050083, 0x0000009b, 0x00000426, 0x000003ef, 0x00000425, 0x0006000c, 0x0000009b, 0x00000427,
        0x00000001, 0x0000001b, 0x00000426, 0x000600a9, 0x0000009b, 0x00000429, 0x00000307, 0x00000427,
        0x000000a0, 0x00050051, 0x0000001e, 0x0000042c, 0x00000429, 0x00000000, 0x00050051, 0x0000001e,
        0x0000042e, 0x00000429, 0x00000001, 0x00050081, 0x0000001e, 0x0000042f, 0x0000042c, 0x0000042e,
        0x00050051, 0x0000001e, 0x00000431, 0x00000429, 0x00000002, 0x00050051, 0x0000001e, 0x00000433,
        0x00000429, 0x00000003, 0x00050081, 0x0000001e, 0x00000434, 0x00000431, 0x00000433, 0x00050081,
        0x0000001e, 0x00000435, 0x0000042f, 0x00000434, 0x0006015a, 0x0000001e, 0x00000437, 0x000000e0,
        0x00000435, 0x00000015, 0x00050081, 0x0000001e, 0x00000439, 0x00000435, 0x00000437, 0x0006015a,
        0x0000001e, 0x0000043b, 0x000000e0, 0x00000439, 0x000000d0, 0x00050081, 0x0000001e, 0x0000043d,
        0x00000439, 0x0000043b, 0x0006015a, 0x0000001e, 0x0000043f, 0x000000e0, 0x0000043d, 0x0000003b,
        0x00050081, 0x0000001e, 0x00000441, 0x0000043d, 0x0000043f, 0x0006015a, 0x0000001e, 0x00000443,
        0x000000e0, 0x00000441, 0x0000001a, 0x00050081, 0x0000001e, 0x00000445, 0x00000441, 0x00000443,
        0x00050041, 0x00000095, 0x00000446, 0x00000097, 0x00000058, 0x0004003d, 0x0000001e, 0x00000447,
        0x00000446, 0x00050085, 0x0000001e, 0x00000449, 0x00000447, 0x00000c6b, 0x00050081, 0x0000001e,
        0x0000044b, 0x00000449, 0x00000445, 0x0003003e, 0x00000446, 0x0000044b, 0x0003003e, 0x0000040d,
        0x00000410, 0x00050041, 0x000000a1, 0x00000450, 0x0000009e, 0x00000058, 0x0004003d, 0x0000009b,
        0x00000451, 0x00000450, 0x0005008e, 0x0000009b, 0x00000452, 0x00000451, 0x00000c6b, 0x0003003e,
        0x00000450, 0x00000452, 0x00050041, 0x000000a1, 0x00000455, 0x000000a3, 0x00000058, 0x0004003d,
        0x0000009b, 0x00000456, 0x00000455, 0x0005008e, 0x0000009b, 0x00000457, 0x00000456, 0x00000c6b,
        0x0003003e, 0x00000455, 0x00000457, 0x0005008e, 0x0000009b, 0x0000045c, 0x00000c73, 0x0000030d,
        0x000600a9, 0x0000009b, 0x0000045e, 0x00000307, 0x0000045c, 0x00000308, 0x00050051, 0x0000001e,
        0x00000461, 0x0000045e, 0x00000000, 0x00050051, 0x0000001e, 0x00000463, 0x0000045e, 0x00000001,
        0x0007000c, 0x0000001e, 0x00000464, 0x00000001, 0x00000028, 0x00000461, 0x00000463, 0x00050051,
        0x0000001e, 0x00000466, 0x0000045e, 0x00000002, 0x00050051, 0x0000001e, 0x00000468, 0x0000045e,
        0x00000003, 0x0007000c, 0x0000001e, 0x00000469, 0x00000001, 0x00000028, 0x00000466, 0x00000468,
        0x0007000c, 0x0000001e, 0x0000046a, 0x00000001, 0x00000028, 0x00000464, 0x00000469, 0x0006015a,
        0x0000001e, 0x0000046d, 0x000000e0, 0x0000046a, 0x00000015, 0x0007000c, 0x0000001e, 0x0000046e,
        0x00000001, 0x00000028, 0x0000046a, 0x0000046d, 0x0006015a, 0x0000001e, 0x00000471, 0x000000e0,
        0x0000046e, 0x000000d0, 0x0007000c, 0x0000001e, 0x00000472, 0x00000001, 0x00000028, 0x0000046e,
        0x00000471, 0x0006015a, 0x0000001e, 0x00000475, 0x000000e0, 0x00000472, 0x0000003b, 0x0007000c,
        0x0000001e, 0x00000476, 0x00000001, 0x00000028, 0x00000472, 0x00000475, 0x0006015a, 0x0000001e,
        0x00000479, 0x000000e0, 0x00000476, 0x0000001a, 0x0007000c, 0x0000001e, 0x0000047a, 0x00000001,
        0x00000028, 0x00000476, 0x00000479, 0x00050041, 0x00000095, 0x0000047c, 0x00000092, 0x00000053,
        0x0004003d, 0x0000001e, 0x0000047d, 0x0000047c, 0x0007000c, 0x0000001e, 0x0000047f, 0x00000001,
        0x00000028, 0x0000047d, 0x0000047a, 0x0004003d, 0x0000001e, 0x00000482, 0x0000047c, 0x000500ba,
        0x00000031, 0x00000483, 0x00000482, 0x00000335, 0x000500ba, 0x00000031, 0x00000485, 0x0000047f,
        0x00000335, 0x000500a7, 0x00000031, 0x00000486, 0x00000483, 0x00000485, 0x000300f7, 0x00000489,
        0x00000000, 0x000400fa, 0x00000486, 0x00000488, 0x0000048f, 0x000200f8, 0x00000488, 0x0004003d,
        0x0000001e, 0x0000048b, 0x0000047c, 0x00050083, 0x0000001e, 0x0000048d, 0x0000048b, 0x0000047f,
        0x0006000c, 0x0000001e, 0x0000048e, 0x00000001, 0x0000001b, 0x0000048d, 0x000200f9, 0x00000489,
        0x000200f8, 0x0000048f, 0x000200f9, 0x00000489, 0x000200f8, 0x00000489, 0x000700f5, 0x0000001e,
        0x00000c74, 0x0000048e, 0x00000488, 0x00000099, 0x0000048f, 0x00070050, 0x0000009b, 0x00000494,
        0x0000047f, 0x0000047f, 0x0000047f, 0x0000047f, 0x00050083, 0x0000009b, 0x00000495, 0x0000045e,
        0x00000494, 0x0006000c, 0x0000009b, 0x00000496, 0x00000001, 0x0000001b, 0x00000495, 0x000600a9,
        0x0000009b, 0x00000498, 0x00000307, 0x00000496, 0x000000a0, 0x00050051, 0x0000001e, 0x0000049b,
        0x00000498, 0x00000000, 0x00050051, 0x0000001e, 0x0000049d, 0x00000498, 0x00000001, 0x00050081,
        0x0000001e, 0x0000049e, 0x0000049b, 0x0000049d, 0x00050051, 0x0000001e, 0x000004a0, 0x00000498,
        0x00000002, 0x00050051, 0x0000001e, 0x000004a2, 0x00000498, 0x00000003, 0x00050081, 0x0000001e,
        0x000004a3, 0x000004a0, 0x000004a2, 0x00050081, 0x0000001e, 0x000004a4, 0x0000049e, 0x000004a3,
        0x0006015a, 0x0000001e, 0x000004a6, 0x000000e0, 0x000004a4, 0x00000015, 0x00050081, 0x0000001e,
        0x000004a8, 0x000004a4, 0x000004a6, 0x0006015a, 0x0000001e, 0x000004aa, 0x000000e0, 0x000004a8,
        0x000000d0, 0x00050081, 0x0000001e, 0x000004ac, 0x000004a8, 0x000004aa, 0x0006015a, 0x0000001e,
        0x000004ae, 0x000000e0, 0x000004ac, 0x0000003b, 0x00050081, 0x0000001e, 0x000004b0, 0x000004ac,
        0x000004ae, 0x0006015a, 0x0000001e, 0x000004b2, 0x000000e0, 0x000004b0, 0x0000001a, 0x00050081,
        0x0000001e, 0x000004b4, 0x000004b0, 0x000004b2, 0x00050041, 0x00000095, 0x000004b5, 0x00000097,
        0x00000053, 0x0004003d, 0x0000001e, 0x000004b6, 0x000004b5, 0x00050085, 0x0000001e, 0x000004b8,
        0x000004b6, 0x00000c74, 0x00050081, 0x0000001e, 0x000004ba, 0x000004b8, 0x000004b4, 0x0003003e,
        0x000004b5, 0x000004ba, 0x0003003e, 0x0000047c, 0x0000047f, 0x00050041, 0x000000a1, 0x000004bf,
        0x0000009e, 0x00000053, 0x0004003d, 0x0000009b, 0x000004c0, 0x000004bf, 0x0005008e, 0x0000009b,
        0x000004c1, 0x000004c0, 0x00000c74, 0x0003003e, 0x000004bf, 0x000004c1, 0x00050041, 0x000000a1,
        0x000004c4, 0x000000a3, 0x00000053, 0x0004003d, 0x0000009b, 0x000004c5, 0x000004c4, 0x0005008e,
        0x0000009b, 0x000004c6, 0x000004c5, 0x00000c74, 0x0003003e, 0x000004c4, 0x000004c6, 0x0005008e,
        0x0000009b, 0x000004cb, 0x00000c7d, 0x0000030d, 0x000600a9, 0x0000009b, 0x000004cd, 0x00000307,
        0x000004cb, 0x00000308, 0x00050051, 0x0000001e, 0x000004d0, 0x000004cd, 0x00000000, 0x00050051,
        0x0000001e, 0x000004d2, 0x000004cd, 0x00000001, 0x0007000c, 0x0000001e, 0x000004d3, 0x00000001,
        0x00000028, 0x000004d0, 0x000004d2, 0x00050051, 0x0000001e, 0x000004d5, 0x000004cd, 0x00000002,
        0x00050051, 0x0000001e, 0x000004d7, 0x000004cd, 0x00000003, 0x0007000c, 0x0000001e, 0x000004d8,
        0x00000001, 0x00000028, 0x000004d5, 0x000004d7, 0x0007000c, 0x0000001e, 0x000004d9, 0x00000001,
        0x00000028, 0x000004d3, 0x000004d8, 0x0006015a, 0x0000001e, 0x000004dc, 0x000000e0, 0x000004d9,
        0x00000015, 0x0007000c, 0x0000001e, 0x000004dd, 0x00000001, 0x00000028, 0x000004d9, 0x000004dc,
        0x0006015a, 0x0000001e, 0x000004e0, 0x000000e0, 0x000004dd, 0x000000d0, 0x0007000c, 0x0000001e,
        0x000004e1, 0x00000001, 0x00000028, 0x000004dd, 0x000004e0, 0x0006015a, 0x0000001e, 0x000004e4,
        0x000000e0, 0x000004e1, 0x0000003b, 0x0007000c, 0x0000001e, 0x000004e5, 0x00000001, 0x00000028,
        0x000004e1, 0x000004e4, 0x0006015a, 0x0000001e, 0x000004e8, 0x000000e0, 0x000004e5, 0x0000001a,
        0x0007000c, 0x0000001e, 0x000004e9, 0x00000001, 0x00000028, 0x000004e5, 0x000004e8, 0x00050041,
        0x00000095, 0x000004eb, 0x00000092, 0x0000030a, 0x0004003d, 0x0000001e, 0x000004ec, 0x000004eb,
        0x0007000c, 0x0000001e, 0x000004ee, 0x00000001, 0x00000028, 0x000004ec, 0x000004e9, 0x0004003d,
        0x0000001e, 0x000004f1, 0x000004eb, 0x000500ba, 0x00000031, 0x000004f2, 0x000004f1, 0x00000335,
        0x000500ba, 0x00000031, 0x000004f4, 0x000004ee, 0x00000335, 0x000500a7, 0x00000031, 0x000004f5,
        0x000004f2, 0x000004f4, 0x000300f7, 0x000004f8, 0x00000000, 0x000400fa, 0x000004f5, 0x000004f7,
        0x000004fe, 0x000200f8, 0x000004f7, 0x0004003d, 0x0000001e, 0x000004fa, 0x000004eb, 0x00050083,
        0x0000001e, 0x000004fc, 0x000004fa, 0x000004ee, 0x0006000c, 0x0000001e, 0x000004fd, 0x00000001,
        0x0000001b, 0x000004fc, 0x000200f9, 0x000004f8, 0x000200f8, 0x000004fe, 0x000200f9, 0x000004f8,
        0x000200f8, 0x000004f8, 0x000700f5, 0x0000001e, 0x00000c7e, 0x000004fd, 0x000004f7, 0x00000099,
        0x000004fe, 0x00070050, 0x0000009b, 0x00000503, 0x000004ee, 0x000004ee, 0x000004ee, 0x000004ee,
        0x00050083, 0x0000009b, 0x00000504, 0x000004cd, 0x00000503, 0x0006000c, 0x0000009b, 0x00000505,
        0x00000001, 0x0000001b, 0x00000504, 0x000600a9, 0x0000009b, 0x00000507, 0x00000307, 0x00000505,
        0x000000a0, 0x00050051, 0x0000001e, 0x0000050a, 0x00000507, 0x00000000, 0x00050051, 0x0000001e,
        0x0000050c, 0x00000507, 0x00000001, 0x00050081, 0x0000001e, 0x0000050d, 0x0000050a, 0x0000050c,
        0x00050051, 0x0000001e, 0x0000050f, 0x00000507, 0x00000002, 0x00050051, 0x0000001e, 0x00000511,
        0x00000507, 0x00000003, 0x00050081, 0x0000001e, 0x00000512, 0x0000050f, 0x00000511, 0x00050081,
        0x0000001e, 0x00000513, 0x0000050d, 0x00000512, 0x0006015a, 0x0000001e, 0x00000515, 0x000000e0,
        0x00000513, 0x00000015, 0x00050081, 0x0000001e, 0x00000517, 0x00000513, 0x00000515, 0x0006015a,
        0x0000001e, 0x00000519, 0x000000e0, 0x00000517, 0x000000d0, 0x00050081, 0x0000001e, 0x0000051b,
        0x00000517, 0x00000519, 0x0006015a, 0x0000001e, 0x0000051d, 0x000000e0, 0x0000051b, 0x0000003b,
        0x00050081, 0x0000001e, 0x0000051f, 0x0000051b, 0x0000051d, 0x0006015a, 0x0000001e, 0x00000521,
        0x000000e0, 0x0000051f, 0x0000001a, 0x00050081, 0x0000001e, 0x00000523, 0x0000051f, 0x00000521,
        0x00050041, 0x00000095, 0x00000524, 0x00000097, 0x0000030a, 0x0004003d, 0x0000001e, 0x00000525,
        0x00000524, 0x00050085, 0x0000001e, 0x00000527, 0x00000525, 0x00000c7e, 0x00050081, 0x0000001e,
        0x00000529, 0x00000527, 0x00000523, 0x0003003e, 0x00000524, 0x00000529, 0x0003003e, 0x000004eb,
        0x000004ee, 0x00050041, 0x000000a1, 0x0000052e, 0x0000009e, 0x0000030a, 0x0004003d, 0x0000009b,
        0x0000052f, 0x0000052e, 0x0005008e, 0x0000009b, 0x00000530, 0x0000052f, 0x00000c7e, 0x0003003e,
        0x0000052e, 0x00000530, 0x00050041, 0x000000a1, 0x00000533, 0x000000a3, 0x0000030a, 0x0004003d,
        0x0000009b, 0x00000534, 0x00000533, 0x0005008e, 0x0000009b, 0x00000535, 0x00000534, 0x00000c7e,
        0x0003003e, 0x00000533, 0x00000535, 0x0005008e, 0x0000009b, 0x0000053a, 0x00000c88, 0x0000030d,
        0x000600a9, 0x0000009b, 0x0000053c, 0x00000307, 0x0000053a, 0x00000308, 0x00050051, 0x0000001e,
        0x0000053f, 0x0000053c, 0x00000000, 0x00050051, 0x0000001e, 0x00000541, 0x0000053c, 0x00000001,
        0x0007000c, 0x0000001e, 0x00000542, 0x00000001, 0x00000028, 0x0000053f, 0x00000541, 0x00050051,
        0x0000001e, 0x00000544, 0x0000053c, 0x00000002, 0x00050051, 0x0000001e, 0x00000546, 0x0000053c,
        0x00000003, 0x0007000c, 0x0000001e, 0x00000547, 0x00000001, 0x00000028, 0x00000544, 0x00000546,
        0x0007000c, 0x0000001e, 0x00000548, 0x00000001, 0x00000028, 0x00000542, 0x00000547, 0x0006015a,
        0x0000001e, 0x0000054b, 0x000000e0, 0x00000548, 0x00000015, 0x0007000c, 0x0000001e, 0x0000054c,
        0x00000001, 0x00000028, 0x00000548, 0x0000054b, 0x0006015a, 0x0000001e, 0x0000054f, 0x000000e0,
        0x0000054c, 0x000000d0, 0x0007000c, 0x0000001e, 0x00000550, 0x00000001, 0x00000028, 0x0000054c,
        0x0000054f, 0x0006015a, 0x0000001e, 0x00000553, 0x000000e0, 0x00000550, 0x0000003b, 0x0007000c,
        0x0000001e, 0x00000554, 0x00000001, 0x00000028, 0x00000550, 0x00000553, 0x0006015a, 0x0000001e,
        0x00000557, 0x000000e0, 0x00000554, 0x0000001a, 0x0007000c, 0x0000001e, 0x00000558, 0x00000001,
        0x00000028, 0x00000554, 0x00000557, 0x00050041, 0x00000095, 0x0000055a, 0x00000092, 0x000000b1,
        0x0004003d, 0x0000001e, 0x0000055b, 0x0000055a, 0x0007000c, 0x0000001e, 0x0000055d, 0x00000001,
        0x00000028, 0x0000055b, 0x00000558, 0x0004003d, 0x0000001e, 0x00000560, 0x0000055a, 0x000500ba,
        0x00000031, 0x00000561, 0x00000560, 0x00000335, 0x000500ba, 0x00000031, 0x00000563, 0x0000055d,
        0x00000335, 0x000500a7, 0x00000031, 0x00000564, 0x00000561, 0x00000563, 0x000300f7, 0x00000567,
        0x00000000, 0x000400fa, 0x00000564, 0x00000566, 0x0000056d, 0x000200f8, 0x00000566, 0x0004003d,
        0x0000001e, 0x00000569, 0x0000055a, 0x00050083, 0x0000001e, 0x0000056b, 0x00000569, 0x0000055d,
        0x0006000c, 0x0000001e, 0x0000056c, 0x00000001, 0x0000001b, 0x0000056b, 0x000200f9, 0x00000567,
        0x000200f8, 0x0000056d, 0x000200f9, 0x00000567, 0x000200f8, 0x00000567, 0x000700f5, 0x0000001e,
        0x00000c89, 0x0000056c, 0x00000566, 0x00000099, 0x0000056d, 0x00070050, 0x0000009b, 0x00000572,
        0x0000055d, 0x0000055d, 0x0000055d, 0x0000055d, 0x00050083, 0x0000009b, 0x00000573, 0x0000053c,
        0x00000572, 0x0006000c, 0x0000009b, 0x00000574, 0x00000001, 0x0000001b, 0x00000573, 0x000600a9,
        0x0000009b, 0x00000576, 0x00000307, 0x00000574, 0x000000a0, 0x00050051, 0x0000001e, 0x00000579,
        0x00000576, 0x00000000, 0x00050051, 0x0000001e, 0x0000057b, 0x00000576, 0x00000001, 0x00050081,
        0x0000001e, 0x0000057c, 0x00000579, 0x0000057b, 0x00050051, 0x0000001e, 0x0000057e, 0x00000576,
        0x00000002, 0x00050051, 0x0000001e, 0x00000580, 0x00000576, 0x00000003, 0x00050081, 0x0000001e,
        0x00000581, 0x0000057e, 0x00000580, 0x00050081, 0x0000001e, 0x00000582, 0x0000057c, 0x00000581,
        0x0006015a, 0x0000001e, 0x00000584, 0x000000e0, 0x00000582, 0x00000015, 0x00050081, 0x0000001e,
        0x00000586, 0x00000582, 0x00000584, 0x0006015a, 0x0000001e, 0x00000588, 0x000000e0, 0x00000586,
        0x000000d0, 0x00050081, 0x0000001e, 0x0000058a, 0x00000586, 0x00000588, 0x0006015a, 0x0000001e,
        0x0000058c, 0x000000e0, 0x0000058a, 0x0000003b, 0x00050081, 0x0000001e, 0x0000058e, 0x0000058a,
        0x0000058c, 0x0006015a, 0x0000001e, 0x00000590, 0x000000e0, 0x0000058e, 0x0000001a, 0x00050081,
        0x0000001e, 0x00000592, 0x0000058e, 0x00000590, 0x00050041, 0x00000095, 0x00000593, 0x00000097,
        0x000000b1, 0x0004003d, 0x0000001e, 0x00000594, 0x00000593, 0x00050085, 0x0000001e, 0x00000596,
        0x00000594, 0x00000c89, 0x00050081, 0x0000001e, 0x00000598, 0x00000596, 0x00000592, 0x0003003e,
        0x00000593, 0x00000598, 0x0003003e, 0x0000055a, 0x0000055d, 0x00050041, 0x000000a1, 0x0000059d,
        0x0000009e, 0x000000b1, 0x0004003d, 0x0000009b, 0x0000059e, 0x0000059d, 0x0005008e, 0x0000009b,
        0x0000059f, 0x0000059e, 0x00000c89, 0x0003003e, 0x0000059d, 0x0000059f, 0x00050041, 0x000000a1,
        0x000005a2, 0x000000a3, 0x000000b1, 0x0004003d, 0x0000009b, 0x000005a3, 0x000005a2, 0x0005008e,
        0x0000009b, 0x000005a4, 0x000005a3, 0x00000c89, 0x0003003e, 0x000005a2, 0x000005a4, 0x0005008e,
        0x0000009b, 0x000005a9, 0x00000c94, 0x0000030d, 0x000600a9, 0x0000009b, 0x000005ab, 0x00000307,
        0x000005a9, 0x00000308, 0x00050051, 0x0000001e, 0x000005ae, 0x000005ab, 0x00000000, 0x00050051,
        0x0000001e, 0x000005b0, 0x000005ab, 0x00000001, 0x0007000c, 0x0000001e, 0x000005b1, 0x00000001,
        0x00000028, 0x000005ae, 0x000005b0, 0x00050051, 0x0000001e, 0x000005b3, 0x000005ab, 0x00000002,
        0x00050051, 0x0000001e, 0x000005b5, 0x000005ab, 0x00000003, 0x0007000c, 0x0000001e, 0x000005b6,
        0x00000001, 0x00000028, 0x000005b3, 0x000005b5, 0x0007000c, 0x0000001e, 0x000005b7, 0x00000001,
        0x00000028, 0x000005b1, 0x000005b6, 0x0006015a, 0x0000001e, 0x000005ba, 0x000000e0, 0x000005b7,
        0x00000015, 0x0007000c, 0x0000001e, 0x000005bb, 0x00000001, 0x00000028, 0x000005b7, 0x000005ba,
        0x0006015a, 0x0000001e, 0x000005be, 0x000000e0, 0x000005bb, 0x000000d0, 0x0007000c, 0x0000001e,
        0x000005bf, 0x00000001, 0x00000028, 0x000005bb, 0x000005be, 0x0006015a, 0x0000001e, 0x000005c2,
        0x000000e0, 0x000005bf, 0x0000003b, 0x0007000c, 0x0000001e, 0x000005c3, 0x00000001, 0x00000028,
        0x000005bf, 0x000005c2, 0x0006015a, 0x0000001e, 0x000005c6, 0x000000e0, 0x000005c3, 0x0000001a,
        0x0007000c, 0x0000001e, 0x000005c7, 0x00000001, 0x00000028, 0x000005c3, 0x000005c6, 0x00050041,
        0x00000095, 0x000005c9, 0x00000092, 0x0000002c, 0x0004003d, 0x0000001e, 0x000005ca, 0x000005c9,
        0x0007000c, 0x0000001e, 0x000005cc, 0x00000001, 0x00000028, 0x000005ca, 0x000005c7, 0x0004003d,
        0x0000001e, 0x000005cf, 0x000005c9, 0x000500ba, 0x00000031, 0x000005d0, 0x000005cf, 0x00000335,
        0x000500ba, 0x00000031, 0x000005d2, 0x000005cc, 0x00000335, 0x000500a7, 0x00000031, 0x000005d3,
        0x000005d0, 0x000005d2, 0x000300f7, 0x000005d6, 0x00000000, 0x000400fa, 0x000005d3, 0x000005d5,
        0x000005dc, 0x000200f8, 0x000005d5, 0x0004003d, 0x0000001e, 0x000005d8, 0x000005c9, 0x00050083,
        0x0000001e, 0x000005da, 0x000005d8, 0x000005cc, 0x0006000c, 0x0000001e, 0x000005db, 0x00000001,
        0x0000001b, 0x000005da, 0x000200f9, 0x000005d6, 0x000200f8, 0x000005dc, 0x000200f9, 0x000005d6,
        0x000200f8, 0x000005d6, 0x000700f5, 0x0000001e, 0x00000c95, 0x000005db, 0x000005d5, 0x00000099,
        0x000005dc, 0x00070050, 0x0000009b, 0x000005e1, 0x000005cc, 0x000005cc, 0x000005cc, 0x000005cc,
        0x00050083, 0x0000009b, 0x000005e2, 0x000005ab, 0x000005e1, 0x0006000c, 0x0000009b, 0x000005e3,
        0x00000001, 0x0000001b, 0x000005e2, 0x000600a9, 0x0000009b, 0x000005e5, 0x00000307, 0x000005e3,
        0x000000a0, 0x00050051, 0x0000001e, 0x000005e8, 0x000005e5, 0x00000000, 0x00050051, 0x0000001e,
        0x000005ea, 0x000005e5, 0x00000001, 0x00050081, 0x0000001e, 0x000005eb, 0x000005e8, 0x000005ea,
        0x00050051, 0x0000001e, 0x000005ed, 0x000005e5, 0x00000002, 0x00050051, 0x0000001e, 0x000005ef,
        0x000005e5, 0x00000003, 0x00050081, 0x0000001e, 0x000005f0, 0x000005ed, 0x000005ef, 0x00050081,
        0x0000001e, 0x000005f1, 0x000005eb, 0x000005f0, 0x0006015a, 0x0000001e, 0x000005f3, 0x000000e0,
        0x000005f1, 0x00000015, 0x00050081, 0x0000001e, 0x000005f5, 0x000005f1, 0x000005f3, 0x0006015a,
        0x0000001e, 0x000005f7, 0x000000e0, 0x000005f5, 0x000000d0, 0x00050081, 0x0000001e, 0x000005f9,
        0x000005f5, 0x000005f7, 0x0006015a, 0x0000001e, 0x000005fb, 0x000000e0, 0x000005f9, 0x0000003b,
        0x00050081, 0x0000001e, 0x000005fd, 0x000005f9, 0x000005fb, 0x0006015a, 0x0000001e, 0x000005ff,
        0x000000e0, 0x000005fd, 0x0000001a, 0x00050081, 0x0000001e, 0x00000601, 0x000005fd, 0x000005ff,
        0x00050041, 0x00000095, 0x00000602, 0x00000097, 0x0000002c, 0x0004003d, 0x0000001e, 0x00000603,
        0x00000602, 0x00050085, 0x0000001e, 0x00000605, 0x00000603, 0x00000c95, 0x00050081, 0x0000001e,
        0x00000607, 0x00000605, 0x00000601, 0x0003003e, 0x00000602, 0x00000607, 0x0003003e, 0x000005c9,
        0x000005cc, 0x00050041, 0x000000a1, 0x0000060c, 0x0000009e, 0x0000002c, 0x0004003d, 0x0000009b,
        0x0000060d, 0x0000060c, 0x0005008e, 0x0000009b, 0x0000060e, 0x0000060d, 0x00000c95, 0x0003003e,
        0x0000060c, 0x0000060e, 0x00050041, 0x000000a1, 0x00000611, 0x000000a3, 0x0000002c, 0x0004003d,
        0x0000009b, 0x00000612, 0x00000611, 0x0005008e, 0x0000009b, 0x00000613, 0x00000612, 0x00000c95,
        0x0003003e, 0x00000611, 0x00000613, 0x0005008e, 0x0000009b, 0x00000618, 0x00000ca1, 0x0000030d,
        0x000600a9, 0x0000009b, 0x0000061a, 0x00000307, 0x00000618, 0x00000308, 0x00050051, 0x0000001e,
        0x0000061d, 0x0000061a, 0x00000000, 0x00050051, 0x0000001e, 0x0000061f, 0x0000061a, 0x00000001,
        0x0007000c, 0x0000001e, 0x00000620, 0x00000001, 0x00000028, 0x0000061d, 0x0000061f, 0x00050051,
        0x0000001e, 0x00000622, 0x0000061a, 0x00000002, 0x00050051, 0x0000001e, 0x00000624, 0x0000061a,
        0x00000003, 0x0007000c, 0x0000001e, 0x00000625, 0x00000001, 0x00000028, 0x00000622, 0x00000624,
        0x0007000c, 0x0000001e, 0x00000626, 0x00000001, 0x00000028, 0x00000620, 0x00000625, 0x0006015a,
        0x0000001e, 0x00000629, 0x000000e0, 0x00000626, 0x00000015, 0x0007000c, 0x0000001e, 0x0000062a,
        0x00000001, 0x00000028, 0x00000626, 0x00000629, 0x0006015a, 0x0000001e, 0x0000062d, 0x000000e0,
        0x0000062a, 0x000000d0, 0x0007000c, 0x0000001e, 0x0000062e, 0x00000001, 0x00000028, 0x0000062a,
        0x0000062d, 0x0006015a, 0x0000001e, 0x00000631, 0x000000e0, 0x0000062e, 0x0000003b, 0x0007000c,
        0x0000001e, 0x00000632, 0x00000001, 0x00000028, 0x0000062e, 0x00000631, 0x0006015a, 0x0000001e,
        0x00000635, 0x000000e0, 0x00000632, 0x0000001a, 0x0007000c, 0x0000001e, 0x00000636, 0x00000001,
        0x00000028, 0x00000632, 0x00000635, 0x00050041, 0x00000095, 0x00000638, 0x00000092, 0x00000023,
        0x0004003d, 0x0000001e, 0x00000639, 0x00000638, 0x0007000c, 0x0000001e, 0x0000063b, 0x00000001,
        0x00000028, 0x00000639, 0x00000636, 0x0004003d, 0x0000001e, 0x0000063e, 0x00000638, 0x000500ba,
        0x00000031, 0x0000063f, 0x0000063e, 0x00000335, 0x000500ba, 0x00000031, 0x00000641, 0x0000063b,
        0x00000335, 0x000500a7, 0x00000031, 0x00000642, 0x0000063f, 0x00000641, 0x000300f7, 0x00000645,
        0x00000000, 0x000400fa, 0x00000642, 0x00000644, 0x0000064b, 0x000200f8, 0x00000644, 0x0004003d,
        0x0000001e, 0x00000647, 0x00000638, 0x00050083, 0x0000001e, 0x00000649, 0x00000647, 0x0000063b,
        0x0006000c, 0x0000001e, 0x0000064a, 0x00000001, 0x0000001b, 0x00000649, 0x000200f9, 0x00000645,
        0x000200f8, 0x0000064b, 0x000200f9, 0x00000645, 0x000200f8, 0x00000645, 0x000700f5, 0x0000001e,
        0x00000ca2, 0x0000064a, 0x00000644, 0x00000099, 0x0000064b, 0x00070050, 0x0000009b, 0x00000650,
        0x0000063b, 0x0000063b, 0x0000063b, 0x0000063b, 0x00050083, 0x0000009b, 0x00000651, 0x0000061a,
        0x00000650, 0x0006000c, 0x0000009b, 0x00000652, 0x00000001, 0x0000001b, 0x00000651, 0x000600a9,
        0x0000009b, 0x00000654, 0x00000307, 0x00000652, 0x000000a0, 0x00050051, 0x0000001e, 0x00000657,
        0x00000654, 0x00000000, 0x00050051, 0x0000001e, 0x00000659, 0x00000654, 0x00000001, 0x00050081,
        0x0000001e, 0x0000065a, 0x00000657, 0x00000659, 0x00050051, 0x0000001e, 0x0000065c, 0x00000654,
        0x00000002, 0x00050051, 0x0000001e, 0x0000065e, 0x00000654, 0x00000003, 0x00050081, 0x0000001e,
        0x0000065f, 0x0000065c, 0x0000065e, 0x00050081, 0x0000001e, 0x00000660, 0x0000065a, 0x0000065f,
        0x0006015a, 0x0000001e, 0x00000662, 0x000000e0, 0x00000660, 0x00000015, 0x00050081, 0x0000001e,
        0x00000664, 0x00000660, 0x00000662, 0x0006015a, 0x0000001e, 0x00000666, 0x000000e0, 0x00000664,
        0x000000d0, 0x00050081, 0x0000001e, 0x00000668, 0x00000664, 0x00000666, 0x0006015a, 0x0000001e,
        0x0000066a, 0x000000e0, 0x00000668, 0x0000003b, 0x00050081, 0x0000001e, 0x0000066c, 0x00000668,
        0x0000066a, 0x0006015a, 0x0000001e, 0x0000066e, 0x000000e0, 0x0000066c, 0x0000001a, 0x00050081,
        0x0000001e, 0x00000670, 0x0000066c, 0x0000066e, 0x00050041, 0x00000095, 0x00000671, 0x00000097,
        0x00000023, 0x0004003d, 0x0000001e, 0x00000672, 0x00000671, 0x00050085, 0x0000001e, 0x00000674,
        0x00000672, 0x00000ca2, 0x00050081, 0x0000001e, 0x00000676, 0x00000674, 0x00000670, 0x0003003e,
        0x00000671, 0x00000676, 0x0003003e, 0x00000638, 0x0000063b, 0x00050041, 0x000000a1, 0x0000067b,
        0x0000009e, 0x00000023, 0x0004003d, 0x0000009b, 0x0000067c, 0x0000067b, 0x0005008e, 0x0000009b,
        0x0000067d, 0x0000067c, 0x00000ca2, 0x0003003e, 0x0000067b, 0x0000067d, 0x00050041, 0x000000a1,
        0x00000680, 0x000000a3, 0x00000023, 0x0004003d, 0x0000009b, 0x00000681, 0x00000680, 0x0005008e,
        0x0000009b, 0x00000682, 0x00000681, 0x00000ca2, 0x0003003e, 0x00000680, 0x00000682, 0x000200f9,
        0x00000685, 0x000200f8, 0x00000685, 0x000700f5, 0x00000006, 0x00000ca4, 0x0000000c, 0x00000645,
        0x00000ad8, 0x00000688, 0x000500b0, 0x00000031, 0x0000068b, 0x00000ca4, 0x000000d0, 0x000400f6,
        0x00000687, 0x00000688, 0x00000002, 0x000400fa, 0x0000068b, 0x00000686, 0x00000687, 0x000200f8,
        0x00000686, 0x00050084, 0x00000006, 0x0000068f, 0x00000ca4, 0x00000084, 0x00050080, 0x00000006,
        0x00000690, 0x00000c4f, 0x0000068f, 0x000500ae, 0x00000031, 0x00000693, 0x00000690, 0x00000c4c,
        0x000300f7, 0x00000695, 0x00000000, 0x000400fa, 0x00000693, 0x00000694, 0x00000695, 0x000200f8,
        0x00000694, 0x000200f9, 0x00000687, 0x000200f8, 0x00000695, 0x00050084, 0x00000006, 0x0000069a,
        0x00000ca4, 0x0000001a, 0x00050082, 0x00000006, 0x0000069b, 0x00000040, 0x0000069a, 0x000500b0,
        0x00000031, 0x0000069d, 0x0000069b, 0x0000001a, 0x000300f7, 0x0000069f, 0x00000000, 0x000400fa,
        0x0000069d, 0x0000069e, 0x0000069f, 0x000200f8, 0x0000069e, 0x00060041, 0x000006a7, 0x000006a8,
        0x000006a2, 0x00000075, 0x0000069b, 0x0003003e, 0x000006a8, 0x0000034b, 0x00050080, 0x00000006,
        0x000006aa, 0x00000075, 0x00000015, 0x00060041, 0x000006a7, 0x000006ad, 0x000006a2, 0x000006aa,
        0x0000069b, 0x0003003e, 0x000006ad, 0x000003ba, 0x00050080, 0x00000006, 0x000006af, 0x00000075,
        0x000000d0, 0x00060041, 0x000006a7, 0x000006b2, 0x000006a2, 0x000006af, 0x0000069b, 0x0003003e,
        0x000006b2, 0x00000429, 0x00050080, 0x00000006, 0x000006b4, 0x00000075, 0x000000e0, 0x00060041,
        0x000006a7, 0x000006b7, 0x000006a2, 0x000006b4, 0x0000069b, 0x0003003e, 0x000006b7, 0x00000498,
        0x00050080, 0x00000006, 0x000006b9, 0x00000075, 0x0000003b, 0x00060041, 0x000006a7, 0x000006bc,
        0x000006a2, 0x000006b9, 0x0000069b, 0x0003003e, 0x000006bc, 0x00000507, 0x00050080, 0x00000006,
        0x000006bf, 0x00000075, 0x000006be, 0x00060041, 0x000006a7, 0x000006c2, 0x000006a2, 0x000006bf,
        0x0000069b, 0x0003003e, 0x000006c2, 0x00000576, 0x00050080, 0x00000006, 0x000006c4, 0x00000075,
        0x00000137, 0x00060041, 0x000006a7, 0x000006c7, 0x000006a2, 0x000006c4, 0x0000069b, 0x0003003e,
        0x000006c7, 0x000005e5, 0x00050080, 0x00000006, 0x000006ca, 0x00000075, 0x000006c9, 0x00060041,
        0x000006a7, 0x000006cd, 0x000006a2, 0x000006ca, 0x0000069b, 0x0003003e, 0x000006cd, 0x00000654,
        0x000200f9, 0x0000069f, 0x000200f8, 0x0000069f, 0x00050086, 0x00000006, 0x000006d3, 0x0000000f,
        0x0000001a, 0x00050089, 0x00000006, 0x000006d6, 0x0000000f, 0x0000001a, 0x000500c2, 0x00000006,
        0x000006d9, 0x00000690, 0x00000058, 0x00050080, 0x00000006, 0x000006db, 0x000006d9, 0x000006d6,
        0x00050084, 0x00000006, 0x000006df, 0x000006d3, 0x0000003b, 0x00050080, 0x00000006, 0x000006e0,
        0x000000af, 0x000006df, 0x00050084, 0x00000006, 0x000006e4, 0x000006d6, 0x0000003b, 0x00050080,
        0x00000006, 0x000006e5, 0x00000690, 0x000006e4, 0x00050080, 0x00000006, 0x000006e7, 0x000006e5,
        0x000000e0, 0x000500b0, 0x00000031, 0x000006ea, 0x000006e7, 0x0000005a, 0x000300f7, 0x000006ec,
        0x00000000, 0x000400fa, 0x000006ea, 0x000006eb, 0x00000710, 0x000200f8, 0x000006eb, 0x00050084,
        0x00000006, 0x000006f0, 0x000006e0, 0x000000b3, 0x00050080, 0x00000006, 0x000006f2, 0x000006f0,
        0x000006db, 0x00060041, 0x00000105, 0x000006fa, 0x000006f8, 0x0000004e, 0x000006f2, 0x0004003d,
        0x000000f4, 0x000006fb, 0x000006fa, 0x00050080, 0x00000006, 0x000006ff, 0x000006f2, 0x000000b3,
        0x00060041, 0x00000105, 0x00000700, 0x000006f8, 0x0000004e, 0x000006ff, 0x0004003d, 0x000000f4,
        0x00000701, 0x00000700, 0x00050084, 0x00000006, 0x00000705, 0x000000d0, 0x000000b3, 0x00050080,
        0x00000006, 0x00000706, 0x000006f2, 0x00000705, 0x00060041, 0x00000105, 0x00000707, 0x000006f8,
        0x0000004e, 0x00000706, 0x0004003d, 0x000000f4, 0x00000708, 0x00000707, 0x00050084, 0x00000006,
        0x0000070c, 0x000000e0, 0x000000b3, 0x00050080, 0x00000006, 0x0000070d, 0x000006f2, 0x0000070c,
        0x00060041, 0x00000105, 0x0000070e, 0x000006f8, 0x0000004e, 0x0000070d, 0x0004003d, 0x000000f4,
        0x0000070f, 0x0000070e, 0x000200f9, 0x000006ec, 0x000200f8, 0x00000710, 0x000500b0, 0x00000031,
        0x00000714, 0x000006e5, 0x0000005a, 0x000300f7, 0x00000716, 0x00000000, 0x000400fa, 0x00000714,
        0x00000715, 0x0000074d, 0x000200f8, 0x00000715, 0x00050084, 0x00000006, 0x0000071a, 0x000006e0,
        0x000000b3, 0x00050080, 0x00000006, 0x0000071c, 0x0000071a, 0x000006db, 0x00050080, 0x00000006,
        0x00000720, 0x000006e5, 0x00000015, 0x000500b0, 0x00000031, 0x00000723, 0x00000720, 0x0000005a,
        0x00050080, 0x00000006, 0x00000725, 0x000006e5, 0x000000d0, 0x000500b0, 0x00000031, 0x00000728,
        0x00000725, 0x0000005a, 0x00070050, 0x000002e7, 0x0000072e, 0x0000071e, 0x00000723, 0x00000728,
        0x000006ea, 0x00060041, 0x00000105, 0x00000732, 0x000006f8, 0x0000004e, 0x0000071c, 0x0004003d,
        0x000000f4, 0x00000733, 0x00000732, 0x000600a9, 0x000000f4, 0x00000735, 0x0000072e, 0x00000733,
        0x00000730, 0x00050080, 0x00000006, 0x00000738, 0x0000071c, 0x000000b3, 0x00060041, 0x00000105,
        0x00000739, 0x000006f8, 0x0000004e, 0x00000738, 0x0004003d, 0x000000f4, 0x0000073a, 0x00000739,
        0x000600a9, 0x000000f4, 0x0000073c, 0x0000072e, 0x0000073a, 0x00000730, 0x00050084, 0x00000006,
        0x0000073f, 0x000000d0, 0x000000b3, 0x00050080, 0x00000006, 0x00000740, 0x0000071c, 0x0000073f,
        0x00060041, 0x00000105, 0x00000741, 0x000006f8, 0x0000004e, 0x00000740, 0x0004003d, 0x000000f4,
        0x00000742, 0x00000741, 0x000600a9, 0x000000f4, 0x00000744, 0x0000072e, 0x00000742, 0x00000730,
        0x00050084, 0x00000006, 0x00000747, 0x000000e0, 0x000000b3, 0x00050080, 0x00000006, 0x00000748,
        0x0000071c, 0x00000747, 0x00060041, 0x00000105, 0x00000749, 0x000006f8, 0x0000004e, 0x00000748,
        0x0004003d, 0x000000f4, 0x0000074a, 0x00000749, 0x000600a9, 0x000000f4, 0x0000074c, 0x0000072e,
        0x0000074a, 0x00000730, 0x000200f9, 0x00000716, 0x000200f8, 0x0000074d, 0x000200f9, 0x00000716,
        0x000200f8, 0x00000716, 0x000700f5, 0x000000f4, 0x00000cb8, 0x0000074c, 0x00000715, 0x00000730,
        0x0000074d, 0x000700f5, 0x000000f4, 0x00000cb6, 0x00000744, 0x00000715, 0x00000730, 0x0000074d,
        0x000700f5, 0x000000f4, 0x00000cb4, 0x0000073c, 0x00000715, 0x00000730, 0x0000074d, 0x000700f5,
        0x000000f4, 0x00000cb2, 0x00000735, 0x00000715, 0x00000730, 0x0000074d, 0x000200f9, 0x000006ec,
        0x000200f8, 0x000006ec, 0x000700f5, 0x000000f4, 0x00000cb7, 0x0000070f, 0x000006eb, 0x00000cb8,
        0x00000716, 0x000700f5, 0x000000f4, 0x00000cb5, 0x00000708, 0x000006eb, 0x00000cb6, 0x00000716,
        0x000700f5, 0x000000f4, 0x00000cb3, 0x00000701, 0x000006eb, 0x00000cb4, 0x00000716, 0x000700f5,
        0x000000f4, 0x00000cb1, 0x000006fb, 0x000006eb, 0x00000cb2, 0x00000716, 0x00050084, 0x00000006,
        0x00000751, 0x000006d6, 0x000000ae, 0x00050080, 0x00000006, 0x00000753, 0x00000751, 0x000006d3,
        0x00050051, 0x000000f3, 0x00000756, 0x00000cb1, 0x00000000, 0x00050051, 0x000000f3, 0x00000758,
        0x00000cb3, 0x00000000, 0x00050051, 0x000000f3, 0x0000075a, 0x00000cb5, 0x00000000, 0x00050051,
        0x000000f3, 0x0000075c, 0x00000cb7, 0x00000000, 0x00070050, 0x000000f4, 0x0000075d, 0x00000756,
        0x00000758, 0x0000075a, 0x0000075c, 0x00050041, 0x00000108, 0x0000075e, 0x000000f8, 0x00000753,
        0x0003003e, 0x0000075e, 0x0000075d, 0x00050080, 0x00000006, 0x00000761, 0x000006e4, 0x00000015,
        0x00050084, 0x00000006, 0x00000762, 0x00000761, 0x00000084, 0x00050080, 0x00000006, 0x00000764,
        0x00000762, 0x000006d3, 0x00050051, 0x000000f3, 0x00000766, 0x00000cb1, 0x00000001, 0x00050051,
        0x000000f3, 0x00000768, 0x00000cb3, 0x00000001, 0x00050051, 0x000000f3, 0x0000076a, 0x00000cb5,
        0x00000001, 0x00050051, 0x000000f3, 0x0000076c, 0x00000cb7, 0x00000001, 0x00070050, 0x000000f4,
        0x0000076d, 0x00000766, 0x00000768, 0x0000076a, 0x0000076c, 0x00050041, 0x00000108, 0x0000076e,
        0x000000f8, 0x00000764, 0x0003003e, 0x0000076e, 0x0000076d, 0x00050080, 0x00000006, 0x00000771,
        0x000006e4, 0x000000d0, 0x00050084, 0x00000006, 0x00000772, 0x00000771, 0x00000084, 0x00050080,
        0x00000006, 0x00000774, 0x00000772, 0x000006d3, 0x00050051, 0x000000f3, 0x00000776, 0x00000cb1,
        0x00000002, 0x00050051, 0x000000f3, 0x00000778, 0x00000cb3, 0x00000002, 0x00050051, 0x000000f3,
        0x0000077a, 0x00000cb5, 0x00000002, 0x00050051, 0x000000f3, 0x0000077c, 0x00000cb7, 0x00000002,
        0x00070050, 0x000000f4, 0x0000077d, 0x00000776, 0x00000778, 0x0000077a, 0x0000077c, 0x00050041,
        0x00000108, 0x0000077e, 0x000000f8, 0x00000774, 0x0003003e, 0x0000077e, 0x0000077d, 0x00050080,
        0x00000006, 0x00000781, 0x000006e4, 0x000000e0, 0x00050084, 0x00000006, 0x00000782, 0x00000781,
        0x00000084, 0x00050080, 0x00000006, 0x00000784, 0x00000782, 0x000006d3, 0x00050051, 0x000000f3,
        0x00000786, 0x00000cb1, 0x00000003, 0x00050051, 0x000000f3, 0x00000788, 0x00000cb3, 0x00000003,
        0x00050051, 0x000000f3, 0x0000078a, 0x00000cb5, 0x00000003, 0x00050051, 0x000000f3, 0x0000078c,
        0x00000cb7, 0x00000003, 0x00070050, 0x000000f4, 0x0000078d, 0x00000786, 0x00000788, 0x0000078a,
        0x0000078c, 0x00050041, 0x00000108, 0x0000078e, 0x000000f8, 0x00000784, 0x0003003e, 0x0000078e,
        0x0000078d, 0x00050080, 0x00000006, 0x00000791, 0x0000000f, 0x000000ae, 0x00050086, 0x00000006,
        0x00000794, 0x00000791, 0x0000001a, 0x00050089, 0x00000006, 0x00000797, 0x00000791, 0x0000001a,
        0x00050080, 0x00000006, 0x0000079c, 0x000006d9, 0x00000797, 0x00050084, 0x00000006, 0x000007a0,
        0x00000794, 0x0000003b, 0x00050080, 0x00000006, 0x000007a1, 0x000000af, 0x000007a0, 0x00050084,
        0x00000006, 0x000007a5, 0x00000797, 0x0000003b, 0x00050080, 0x00000006, 0x000007a6, 0x00000690,
        0x000007a5, 0x00050080, 0x00000006, 0x000007a8, 0x000007a6, 0x000000e0, 0x000500b0, 0x00000031,
        0x000007ab, 0x000007a8, 0x0000005a, 0x000300f7, 0x000007ad, 0x00000000, 0x000400fa, 0x000007ab,
        0x000007ac, 0x000007cc, 0x000200f8, 0x000007ac, 0x00050084, 0x00000006, 0x000007b1, 0x000007a1,
        0x000000b3, 0x00050080, 0x00000006, 0x000007b3, 0x000007b1, 0x0000079c, 0x00060041, 0x00000105,
        0x000007b6, 0x000006f8, 0x0000004e, 0x000007b3, 0x0004003d, 0x000000f4, 0x000007b7, 0x000007b6,
        0x00050080, 0x00000006, 0x000007bb, 0x000007b3, 0x000000b3, 0x00060041, 0x00000105, 0x000007bc,
        0x000006f8, 0x0000004e, 0x000007bb, 0x0004003d, 0x000000f4, 0x000007bd, 0x000007bc, 0x00050084,
        0x00000006, 0x000007c1, 0x000000d0, 0x000000b3, 0x00050080, 0x00000006, 0x000007c2, 0x000007b3,
        0x000007c1, 0x00060041, 0x00000105, 0x000007c3, 0x000006f8, 0x0000004e, 0x000007c2, 0x0004003d,
        0x000000f4, 0x000007c4, 0x000007c3, 0x00050084, 0x00000006, 0x000007c8, 0x000000e0, 0x000000b3,
        0x00050080, 0x00000006, 0x000007c9, 0x000007b3, 0x000007c8, 0x00060041, 0x00000105, 0x000007ca,
        0x000006f8, 0x0000004e, 0x000007c9, 0x0004003d, 0x000000f4, 0x000007cb, 0x000007ca, 0x000200f9,
        0x000007ad, 0x000200f8, 0x000007cc, 0x000500b0, 0x00000031, 0x000007d0, 0x000007a6, 0x0000005a,
        0x000300f7, 0x000007d2, 0x00000000, 0x000400fa, 0x000007d0, 0x000007d1, 0x00000806, 0x000200f8,
        0x000007d1, 0x00050084, 0x00000006, 0x000007d6, 0x000007a1, 0x000000b3, 0x00050080, 0x00000006,
        0x000007d8, 0x000007d6, 0x0000079c, 0x00050080, 0x00000006, 0x000007db, 0x000007a6, 0x00000015,
        0x000500b0, 0x00000031, 0x000007de, 0x000007db, 0x0000005a, 0x00050080, 0x00000006, 0x000007e0,
        0x000007a6, 0x000000d0, 0x000500b0, 0x00000031, 0x000007e3, 0x000007e0, 0x0000005a, 0x00070050,
        0x000002e7, 0x000007e9, 0x0000071e, 0x000007de, 0x000007e3, 0x000007ab, 0x00060041, 0x00000105,
        0x000007eb, 0x000006f8, 0x0000004e, 0x000007d8, 0x0004003d, 0x000000f4, 0x000007ec, 0x000007eb,
        0x000600a9, 0x000000f4, 0x000007ee, 0x000007e9, 0x000007ec, 0x00000730, 0x00050080, 0x00000006,
        0x000007f1, 0x000007d8, 0x000000b3, 0x00060041, 0x00000105, 0x000007f2, 0x000006f8, 0x0000004e,
        0x000007f1, 0x0004003d, 0x000000f4, 0x000007f3, 0x000007f2, 0x000600a9, 0x000000f4, 0x000007f5,
        0x000007e9, 0x000007f3, 0x00000730, 0x00050084, 0x00000006, 0x000007f8, 0x000000d0, 0x000000b3,
        0x00050080, 0x00000006, 0x000007f9, 0x000007d8, 0x000007f8, 0x00060041, 0x00000105, 0x000007fa,
        0x000006f8, 0x0000004e, 0x000007f9, 0x0004003d, 0x000000f4, 0x000007fb, 0x000007fa, 0x000600a9,
        0x000000f4, 0x000007fd, 0x000007e9, 0x000007fb, 0x00000730, 0x00050084, 0x00000006, 0x00000800,
        0x000000e0, 0x000000b3, 0x00050080, 0x00000006, 0x00000801, 0x000007d8, 0x00000800, 0x00060041,
        0x00000105, 0x00000802, 0x000006f8, 0x0000004e, 0x00000801, 0x0004003d, 0x000000f4, 0x00000803,
        0x00000802, 0x000600a9, 0x000000f4, 0x00000805, 0x000007e9, 0x00000803, 0x00000730, 0x000200f9,
        0x000007d2, 0x000200f8, 0x00000806, 0x000200f9, 0x000007d2, 0x000200f8, 0x000007d2, 0x000700f5,
        0x000000f4, 0x00000cc0, 0x00000805, 0x000007d1, 0x00000730, 0x00000806, 0x000700f5, 0x000000f4,
        0x00000cbe, 0x000007fd, 0x000007d1, 0x00000730, 0x00000806, 0x000700f5, 0x000000f4, 0x00000cbc,
        0x000007f5, 0x000007d1, 0x00000730, 0x00000806, 0x000700f5, 0x000000f4, 0x00000cba, 0x000007ee,
        0x000007d1, 0x00000730, 0x00000806, 0x000200f9, 0x000007ad, 0x000200f8, 0x000007ad, 0x000700f5,
        0x000000f4, 0x00000cbf, 0x000007cb, 0x000007ac, 0x00000cc0, 0x000007d2, 0x000700f5, 0x000000f4,
        0x00000cbd, 0x000007c4, 0x000007ac, 0x00000cbe, 0x000007d2, 0x000700f5, 0x000000f4, 0x00000cbb,
        0x000007bd, 0x000007ac, 0x00000cbc, 0x000007d2, 0x000700f5, 0x000000f4, 0x00000cb9, 0x000007b7,
        0x000007ac, 0x00000cba, 0x000007d2, 0x00050084, 0x00000006, 0x0000080a, 0x00000797, 0x000000ae,
        0x00050080, 0x00000006, 0x0000080c, 0x0000080a, 0x00000794, 0x00050051, 0x000000f3, 0x0000080e,
        0x00000cb9, 0x00000000, 0x00050051, 0x000000f3, 0x00000810, 0x00000cbb, 0x00000000, 0x00050051,
        0x000000f3, 0x00000812, 0x00000cbd, 0x00000000, 0x00050051, 0x000000f3, 0x00000814, 0x00000cbf,
        0x00000000, 0x00070050, 0x000000f4, 0x00000815, 0x0000080e, 0x00000810, 0x00000812, 0x00000814,
        0x00050041, 0x00000108, 0x00000816, 0x000000f8, 0x0000080c, 0x0003003e, 0x00000816, 0x00000815,
        0x00050080, 0x00000006, 0x00000819, 0x000007a5, 0x00000015, 0x00050084, 0x00000006, 0x0000081a,
        0x00000819, 0x00000084, 0x00050080, 0x00000006, 0x0000081c, 0x0000081a, 0x00000794, 0x00050051,
        0x000000f3, 0x0000081e, 0x00000cb9, 0x00000001, 0x00050051, 0x000000f3, 0x00000820, 0x00000cbb,
        0x00000001, 0x00050051, 0x000000f3, 0x00000822, 0x00000cbd, 0x00000001, 0x00050051, 0x000000f3,
        0x00000824, 0x00000cbf, 0x00000001, 0x00070050, 0x000000f4, 0x00000825, 0x0000081e, 0x00000820,
        0x00000822, 0x00000824, 0x00050041, 0x00000108, 0x00000826, 0x000000f8, 0x0000081c, 0x0003003e,
        0x00000826, 0x00000825, 0x00050080, 0x00000006, 0x00000829, 0x000007a5, 0x000000d0, 0x00050084,
        0x00000006, 0x0000082a, 0x00000829, 0x00000084, 0x00050080, 0x00000006, 0x0000082c, 0x0000082a,
        0x00000794, 0x00050051, 0x000000f3, 0x0000082e, 0x00000cb9, 0x00000002, 0x00050051, 0x000000f3,
        0x00000830, 0x00000cbb, 0x00000002, 0x00050051, 0x000000f3, 0x00000832, 0x00000cbd, 0x00000002,
        0x00050051, 0x000000f3, 0x00000834, 0x00000cbf, 0x00000002, 0x00070050, 0x000000f4, 0x00000835,
        0x0000082e, 0x00000830, 0x00000832, 0x00000834, 0x00050041, 0x00000108, 0x00000836, 0x000000f8,
        0x0000082c, 0x0003003e, 0x00000836, 0x00000835, 0x00050080, 0x00000006, 0x00000839, 0x000007a5,
        0x000000e0, 0x00050084, 0x00000006, 0x0000083a, 0x00000839, 0x00000084, 0x00050080, 0x00000006,
        0x0000083c, 0x0000083a, 0x00000794, 0x00050051, 0x000000f3, 0x0000083e, 0x00000cb9, 0x00000003,
        0x00050051, 0x000000f3, 0x00000840, 0x00000cbb, 0x00000003, 0x00050051, 0x000000f3, 0x00000842,
        0x00000cbd, 0x00000003, 0x00050051, 0x000000f3, 0x00000844, 0x00000cbf, 0x00000003, 0x00070050,
        0x000000f4, 0x00000845, 0x0000083e, 0x00000840, 0x00000842, 0x00000844, 0x00050041, 0x00000108,
        0x00000846, 0x000000f8, 0x0000083c, 0x0003003e, 0x00000846, 0x00000845, 0x000400e0, 0x000000d0,
        0x000000d0, 0x00000190, 0x00050084, 0x00000006, 0x00000849, 0x00000040, 0x000000d0, 0x00050080,
        0x00000006, 0x0000084c, 0x00000849, 0x00000015, 0x000200f9, 0x0000084e, 0x000200f8, 0x0000084e,
        0x000700f5, 0x00000006, 0x00000cc1, 0x0000000c, 0x000007ad, 0x00000ad6, 0x0000084f, 0x000500b0,
        0x00000031, 0x00000854, 0x00000cc1, 0x0000001a, 0x000400f6, 0x00000850, 0x0000084f, 0x00000002,
        0x000400fa, 0x00000854, 0x0000084f, 0x00000850, 0x000200f8, 0x0000084f, 0x00060041, 0x000006a7,
        0x00000859, 0x000006a2, 0x00000075, 0x00000cc1, 0x0004003d, 0x0000009b, 0x0000085a, 0x00000859,
        0x00050080, 0x00000006, 0x0000085d, 0x00000075, 0x00000015, 0x00060041, 0x000006a7, 0x0000085f,
        0x000006a2, 0x0000085d, 0x00000cc1, 0x0004003d, 0x0000009b, 0x00000860, 0x0000085f, 0x00050080,
        0x00000006, 0x00000863, 0x00000075, 0x000000d0, 0x00060041, 0x000006a7, 0x00000865, 0x000006a2,
        0x00000863, 0x00000cc1, 0x0004003d, 0x0000009b, 0x00000866, 0x00000865, 0x00050080, 0x00000006,
        0x00000869, 0x00000075, 0x000000e0, 0x00060041, 0x000006a7, 0x0000086b, 0x000006a2, 0x00000869,
        0x00000cc1, 0x0004003d, 0x0000009b, 0x0000086c, 0x0000086b, 0x00050080, 0x00000006, 0x0000086f,
        0x00000075, 0x0000003b, 0x00060041, 0x000006a7, 0x00000871, 0x000006a2, 0x0000086f, 0x00000cc1,
        0x0004003d, 0x0000009b, 0x00000872, 0x00000871, 0x00050080, 0x00000006, 0x00000875, 0x00000075,
        0x000006be, 0x00060041, 0x000006a7, 0x00000877, 0x000006a2, 0x00000875, 0x00000cc1, 0x0004003d,
        0x0000009b, 0x00000878, 0x00000877, 0x00050080, 0x00000006, 0x0000087b, 0x00000075, 0x00000137,
        0x00060041, 0x000006a7, 0x0000087d, 0x000006a2, 0x0000087b, 0x00000cc1, 0x0004003d, 0x0000009b,
        0x0000087e, 0x0000087d, 0x00050080, 0x00000006, 0x00000881, 0x00000075, 0x000006c9, 0x00060041,
        0x000006a7, 0x00000883, 0x000006a2, 0x00000881, 0x00000cc1, 0x0004003d, 0x0000009b, 0x00000884,
        0x00000883, 0x00050084, 0x00000006, 0x00000887, 0x00000cc1, 0x0000003b, 0x00050084, 0x00000006,
        0x00000889, 0x00000cc1, 0x000000ae, 0x00050080, 0x00000006, 0x0000088b, 0x00000889, 0x00000849,
        0x00050041, 0x00000108, 0x0000088c, 0x000000f8, 0x0000088b, 0x0004003d, 0x000000f4, 0x0000088d,
        0x0000088c, 0x00040073, 0x0000009b, 0x0000088e, 0x0000088d, 0x00050080, 0x00000006, 0x00000895,
        0x00000889, 0x0000084c, 0x00050041, 0x00000108, 0x00000896, 0x000000f8, 0x00000895, 0x0004003d,
        0x000000f4, 0x00000897, 0x00000896, 0x00040073, 0x0000009b, 0x00000898, 0x00000897, 0x00050051,
        0x0000001e, 0x0000089b, 0x0000085a, 0x00000000, 0x0005008e, 0x0000009b, 0x0000089c, 0x0000088e,
        0x0000089b, 0x0004003d, 0x0000009b, 0x0000089e, 0x00000372, 0x00050081, 0x0000009b, 0x0000089f,
        0x0000089e, 0x0000089c, 0x0003003e, 0x00000372, 0x0000089f, 0x0005008e, 0x0000009b, 0x000008a4,
        0x00000898, 0x0000089b, 0x0004003d, 0x0000009b, 0x000008a6, 0x00000377, 0x00050081, 0x0000009b,
        0x000008a7, 0x000008a6, 0x000008a4, 0x0003003e, 0x00000377, 0x000008a7, 0x00050051, 0x0000001e,
        0x000008ab, 0x00000860, 0x00000000, 0x0005008e, 0x0000009b, 0x000008ac, 0x0000088e, 0x000008ab,
        0x0004003d, 0x0000009b, 0x000008ae, 0x000003e1, 0x00050081, 0x0000009b, 0x000008af, 0x000008ae,
        0x000008ac, 0x0003003e, 0x000003e1, 0x000008af, 0x0005008e, 0x0000009b, 0x000008b4, 0x00000898,
        0x000008ab, 0x0004003d, 0x0000009b, 0x000008b6, 0x000003e6, 0x00050081, 0x0000009b, 0x000008b7,
        0x000008b6, 0x000008b4, 0x0003003e, 0x000003e6, 0x000008b7, 0x00050051, 0x0000001e, 0x000008bb,
        0x00000866, 0x00000000, 0x0005008e, 0x0000009b, 0x000008bc, 0x0000088e, 0x000008bb, 0x0004003d,
        0x0000009b, 0x000008be, 0x00000450, 0x00050081, 0x0000009b, 0x000008bf, 0x000008be, 0x000008bc,
        0x0003003e, 0x00000450, 0x000008bf, 0x0005008e, 0x0000009b, 0x000008c4, 0x00000898, 0x000008bb,
        0x0004003d, 0x0000009b, 0x000008c6, 0x00000455, 0x00050081, 0x0000009b, 0x000008c7, 0x000008c6,
        0x000008c4, 0x0003003e, 0x00000455, 0x000008c7, 0x00050051, 0x0000001e, 0x000008cb, 0x0000086c,
        0x00000000, 0x0005008e, 0x0000009b, 0x000008cc, 0x0000088e, 0x000008cb, 0x0004003d, 0x0000009b,
        0x000008ce, 0x000004bf, 0x00050081, 0x0000009b, 0x000008cf, 0x000008ce, 0x000008cc, 0x0003003e,
        0x000004bf, 0x000008cf, 0x0005008e, 0x0000009b, 0x000008d4, 0x00000898, 0x000008cb, 0x0004003d,
        0x0000009b, 0x000008d6, 0x000004c4, 0x00050081, 0x0000009b, 0x000008d7, 0x000008d6, 0x000008d4,
        0x0003003e, 0x000004c4, 0x000008d7, 0x00050051, 0x0000001e, 0x000008db, 0x00000872, 0x00000000,
        0x0005008e, 0x0000009b, 0x000008dc, 0x0000088e, 0x000008db, 0x0004003d, 0x0000009b, 0x000008de,
        0x0000052e, 0x00050081, 0x0000009b, 0x000008df, 0x000008de, 0x000008dc, 0x0003003e, 0x0000052e,
        0x000008df, 0x0005008e, 0x0000009b, 0x000008e4, 0x00000898, 0x000008db, 0x0004003d, 0x0000009b,
        0x000008e6, 0x00000533, 0x00050081, 0x0000009b, 0x000008e7, 0x000008e6, 0x000008e4, 0x0003003e,
        0x00000533, 0x000008e7, 0x00050051, 0x0000001e, 0x000008eb, 0x00000878, 0x00000000, 0x0005008e,
        0x0000009b, 0x000008ec, 0x0000088e, 0x000008eb, 0x0004003d, 0x0000009b, 0x000008ee, 0x0000059d,
        0x00050081, 0x0000009b, 0x000008ef, 0x000008ee, 0x000008ec, 0x0003003e, 0x0000059d, 0x000008ef,
        0x0005008e, 0x0000009b, 0x000008f4, 0x00000898, 0x000008eb, 0x0004003d, 0x0000009b, 0x000008f6,
        0x000005a2, 0x00050081, 0x0000009b, 0x000008f7, 0x000008f6, 0x000008f4, 0x0003003e, 0x000005a2,
        0x000008f7, 0x00050051, 0x0000001e, 0x000008fb, 0x0000087e, 0x00000000, 0x0005008e, 0x0000009b,
        0x000008fc, 0x0000088e, 0x000008fb, 0x0004003d, 0x0000009b, 0x000008fe, 0x0000060c, 0x00050081,
        0x0000009b, 0x000008ff, 0x000008fe, 0x000008fc, 0x0003003e, 0x0000060c, 0x000008ff, 0x0005008e,
        0x0000009b, 0x00000904, 0x00000898, 0x000008fb, 0x0004003d, 0x0000009b, 0x00000906, 0x00000611,
        0x00050081, 0x0000009b, 0x00000907, 0x00000906, 0x00000904, 0x0003003e, 0x00000611, 0x00000907,
        0x00050051, 0x0000001e, 0x0000090b, 0x00000884, 0x00000000, 0x0005008e, 0x0000009b, 0x0000090c,
        0x0000088e, 0x0000090b, 0x0004003d, 0x0000009b, 0x0000090e, 0x0000067b, 0x00050081, 0x0000009b,
        0x0000090f, 0x0000090e, 0x0000090c, 0x0003003e, 0x0000067b, 0x0000090f, 0x0005008e, 0x0000009b,
        0x00000914, 0x00000898, 0x0000090b, 0x0004003d, 0x0000009b, 0x00000916, 0x00000680, 0x00050081,
        0x0000009b, 0x00000917, 0x00000916, 0x00000914, 0x0003003e, 0x00000680, 0x00000917, 0x00050080,
        0x00000006, 0x0000091c, 0x00000887, 0x00000015, 0x00050084, 0x00000006, 0x0000091d, 0x0000091c,
        0x00000084, 0x00050080, 0x00000006, 0x0000091f, 0x0000091d, 0x00000849, 0x00050041, 0x00000108,
        0x00000920, 0x000000f8, 0x0000091f, 0x0004003d, 0x000000f4, 0x00000921, 0x00000920, 0x00040073,
        0x0000009b, 0x00000922, 0x00000921, 0x00050080, 0x00000006, 0x00000929, 0x0000091d, 0x0000084c,
        0x00050041, 0x00000108, 0x0000092a, 0x000000f8, 0x00000929, 0x0004003d, 0x000000f4, 0x0000092b,
        0x0000092a, 0x00040073, 0x0000009b, 0x0000092c, 0x0000092b, 0x00050051, 0x0000001e, 0x0000092f,
        0x0000085a, 0x00000001, 0x0005008e, 0x0000009b, 0x00000930, 0x00000922, 0x0000092f, 0x0004003d,
        0x0000009b, 0x00000932, 0x00000372, 0x00050081, 0x0000009b, 0x00000933, 0x00000932, 0x00000930,
        0x0003003e, 0x00000372, 0x00000933, 0x0005008e, 0x0000009b, 0x00000938, 0x0000092c, 0x0000092f,
        0x0004003d, 0x0000009b, 0x0000093a, 0x00000377, 0x00050081, 0x0000009b, 0x0000093b, 0x0000093a,
        0x00000938, 0x0003003e, 0x00000377, 0x0000093b, 0x00050051, 0x0000001e, 0x0000093f, 0x00000860,
        0x00000001, 0x0005008e, 0x0000009b, 0x00000940, 0x00000922, 0x0000093f, 0x0004003d, 0x0000009b,
        0x00000942, 0x000003e1, 0x00050081, 0x0000009b, 0x00000943, 0x00000942, 0x00000940, 0x0003003e,
        0x000003e1, 0x00000943, 0x0005008e, 0x0000009b, 0x00000948, 0x0000092c, 0x0000093f, 0x0004003d,
        0x0000009b, 0x0000094a, 0x000003e6, 0x00050081, 0x0000009b, 0x0000094b, 0x0000094a, 0x00000948,
        0x0003003e, 0x000003e6, 0x0000094b, 0x00050051, 0x0000001e, 0x0000094f, 0x00000866, 0x00000001,
        0x0005008e, 0x0000009b, 0x00000950, 0x00000922, 0x0000094f, 0x0004003d, 0x0000009b, 0x00000952,
        0x00000450, 0x00050081, 0x0000009b, 0x00000953, 0x00000952, 0x00000950, 0x0003003e, 0x00000450,
        0x00000953, 0x0005008e, 0x0000009b, 0x00000958, 0x0000092c, 0x0000094f, 0x0004003d, 0x0000009b,
        0x0000095a, 0x00000455, 0x00050081, 0x0000009b, 0x0000095b, 0x0000095a, 0x00000958, 0x0003003e,
        0x00000455, 0x0000095b, 0x00050051, 0x0000001e, 0x0000095f, 0x0000086c, 0x00000001, 0x0005008e,
        0x0000009b, 0x00000960, 0x00000922, 0x0000095f, 0x0004003d, 0x0000009b, 0x00000962, 0x000004bf,
        0x00050081, 0x0000009b, 0x00000963, 0x00000962, 0x00000960, 0x0003003e, 0x000004bf, 0x00000963,
        0x0005008e, 0x0000009b, 0x00000968, 0x0000092c, 0x0000095f, 0x0004003d, 0x0000009b, 0x0000096a,
        0x000004c4, 0x00050081, 0x0000009b, 0x0000096b, 0x0000096a, 0x00000968, 0x0003003e, 0x000004c4,
        0x0000096b, 0x00050051, 0x0000001e, 0x0000096f, 0x00000872, 0x00000001, 0x0005008e, 0x0000009b,
        0x00000970, 0x00000922, 0x0000096f, 0x0004003d, 0x0000009b, 0x00000972, 0x0000052e, 0x00050081,
        0x0000009b, 0x00000973, 0x00000972, 0x00000970, 0x0003003e, 0x0000052e, 0x00000973, 0x0005008e,
        0x0000009b, 0x00000978, 0x0000092c, 0x0000096f, 0x0004003d, 0x0000009b, 0x0000097a, 0x00000533,
        0x00050081, 0x0000009b, 0x0000097b, 0x0000097a, 0x00000978, 0x0003003e, 0x00000533, 0x0000097b,
        0x00050051, 0x0000001e, 0x0000097f, 0x00000878, 0x00000001, 0x0005008e, 0x0000009b, 0x00000980,
        0x00000922, 0x0000097f, 0x0004003d, 0x0000009b, 0x00000982, 0x0000059d, 0x00050081, 0x0000009b,
        0x00000983, 0x00000982, 0x00000980, 0x0003003e, 0x0000059d, 0x00000983, 0x0005008e, 0x0000009b,
        0x00000988, 0x0000092c, 0x0000097f, 0x0004003d, 0x0000009b, 0x0000098a, 0x000005a2, 0x00050081,
        0x0000009b, 0x0000098b, 0x0000098a, 0x00000988, 0x0003003e, 0x000005a2, 0x0000098b, 0x00050051,
        0x0000001e, 0x0000098f, 0x0000087e, 0x00000001, 0x0005008e, 0x0000009b, 0x00000990, 0x00000922,
        0x0000098f, 0x0004003d, 0x0000009b, 0x00000992, 0x0000060c, 0x00050081, 0x0000009b, 0x00000993,
        0x00000992, 0x00000990, 0x0003003e, 0x0000060c, 0x00000993, 0x0005008e, 0x0000009b, 0x00000998,
        0x0000092c, 0x0000098f, 0x0004003d, 0x0000009b, 0x0000099a, 0x00000611, 0x00050081, 0x0000009b,
        0x0000099b, 0x0000099a, 0x00000998, 0x0003003e, 0x00000611, 0x0000099b, 0x00050051, 0x0000001e,
        0x0000099f, 0x00000884, 0x00000001, 0x0005008e, 0x0000009b, 0x000009a0, 0x00000922, 0x0000099f,
        0x0004003d, 0x0000009b, 0x000009a2, 0x0000067b, 0x00050081, 0x0000009b, 0x000009a3, 0x000009a2,
        0x000009a0, 0x0003003e, 0x0000067b, 0x000009a3, 0x0005008e, 0x0000009b, 0x000009a8, 0x0000092c,
        0x0000099f, 0x0004003d, 0x0000009b, 0x000009aa, 0x00000680, 0x00050081, 0x0000009b, 0x000009ab,
        0x000009aa, 0x000009a8, 0x0003003e, 0x00000680, 0x000009ab, 0x00050080, 0x00000006, 0x000009b0,
        0x00000887, 0x000000d0, 0x00050084, 0x00000006, 0x000009b1, 0x000009b0, 0x00000084, 0x00050080,
        0x00000006, 0x000009b3, 0x000009b1, 0x00000849, 0x00050041, 0x00000108, 0x000009b4, 0x000000f8,
        0x000009b3, 0x0004003d, 0x000000f4, 0x000009b5, 0x000009b4, 0x00040073, 0x0000009b, 0x000009b6,
        0x000009b5, 0x00050080, 0x00000006, 0x000009bd, 0x000009b1, 0x0000084c, 0x00050041, 0x00000108,
        0x000009be, 0x000000f8, 0x000009bd, 0x0004003d, 0x000000f4, 0x000009bf, 0x000009be, 0x00040073,
        0x0000009b, 0x000009c0, 0x000009bf, 0x00050051, 0x0000001e, 0x000009c3, 0x0000085a, 0x00000002,
        0x0005008e, 0x0000009b, 0x000009c4, 0x000009b6, 0x000009c3, 0x0004003d, 0x0000009b, 0x000009c6,
        0x00000372, 0x00050081, 0x0000009b, 0x000009c7, 0x000009c6, 0x000009c4, 0x0003003e, 0x00000372,
        0x000009c7, 0x0005008e, 0x0000009b, 0x000009cc, 0x000009c0, 0x000009c3, 0x0004003d, 0x0000009b,
        0x000009ce, 0x00000377, 0x00050081, 0x0000009b, 0x000009cf, 0x000009ce, 0x000009cc, 0x0003003e,
        0x00000377, 0x000009cf, 0x00050051, 0x0000001e, 0x000009d3, 0x00000860, 0x00000002, 0x0005008e,
        0x0000009b, 0x000009d4, 0x000009b6, 0x000009d3, 0x0004003d, 0x0000009b, 0x000009d6, 0x000003e1,
        0x00050081, 0x0000009b, 0x000009d7, 0x000009d6, 0x000009d4, 0x0003003e, 0x000003e1, 0x000009d7,
        0x0005008e, 0x0000009b, 0x000009dc, 0x000009c0, 0x000009d3, 0x0004003d, 0x0000009b, 0x000009de,
        0x000003e6, 0x00050081, 0x0000009b, 0x000009df, 0x000009de, 0x000009dc, 0x0003003e, 0x000003e6,
        0x000009df, 0x00050051, 0x0000001e, 0x000009e3, 0x00000866, 0x00000002, 0x0005008e, 0x0000009b,
        0x000009e4, 0x000009b6, 0x000009e3, 0x0004003d, 0x0000009b, 0x000009e6, 0x00000450, 0x00050081,
        0x0000009b, 0x000009e7, 0x000009e6, 0x000009e4, 0x0003003e, 0x00000450, 0x000009e7, 0x0005008e,
        0x0000009b, 0x000009ec, 0x000009c0, 0x000009e3, 0x0004003d, 0x0000009b, 0x000009ee, 0x00000455,
        0x00050081, 0x0000009b, 0x000009ef, 0x000009ee, 0x000009ec, 0x0003003e, 0x00000455, 0x000009ef,
        0x00050051, 0x0000001e, 0x000009f3, 0x0000086c, 0x00000002, 0x0005008e, 0x0000009b, 0x000009f4,
        0x000009b6, 0x000009f3, 0x0004003d, 0x0000009b, 0x000009f6, 0x000004bf, 0x00050081, 0x0000009b,
        0x000009f7, 0x000009f6, 0x000009f4, 0x0003003e, 0x000004bf, 0x000009f7, 0x0005008e, 0x0000009b,
        0x000009fc, 0x000009c0, 0x000009f3, 0x0004003d, 0x0000009b, 0x000009fe, 0x000004c4, 0x00050081,
        0x0000009b, 0x000009ff, 0x000009fe, 0x000009fc, 0x0003003e, 0x000004c4, 0x000009ff, 0x00050051,
        0x0000001e, 0x00000a03, 0x00000872, 0x00000002, 0x0005008e, 0x0000009b, 0x00000a04, 0x000009b6,
        0x00000a03, 0x0004003d, 0x0000009b, 0x00000a06, 0x0000052e, 0x00050081, 0x0000009b, 0x00000a07,
        0x00000a06, 0x00000a04, 0x0003003e, 0x0000052e, 0x00000a07, 0x0005008e, 0x0000009b, 0x00000a0c,
        0x000009c0, 0x00000a03, 0x0004003d, 0x0000009b, 0x00000a0e, 0x00000533, 0x00050081, 0x0000009b,
        0x00000a0f, 0x00000a0e, 0x00000a0c, 0x0003003e, 0x00000533, 0x00000a0f, 0x00050051, 0x0000001e,
        0x00000a13, 0x00000878, 0x00000002, 0x0005008e, 0x0000009b, 0x00000a14, 0x000009b6, 0x00000a13,
        0x0004003d, 0x0000009b, 0x00000a16, 0x0000059d, 0x00050081, 0x0000009b, 0x00000a17, 0x00000a16,
        0x00000a14, 0x0003003e, 0x0000059d, 0x00000a17, 0x0005008e, 0x0000009b, 0x00000a1c, 0x000009c0,
        0x00000a13, 0x0004003d, 0x0000009b, 0x00000a1e, 0x000005a2, 0x00050081, 0x0000009b, 0x00000a1f,
        0x00000a1e, 0x00000a1c, 0x0003003e, 0x000005a2, 0x00000a1f, 0x00050051, 0x0000001e, 0x00000a23,
        0x0000087e, 0x00000002, 0x0005008e, 0x0000009b, 0x00000a24, 0x000009b6, 0x00000a23, 0x0004003d,
        0x0000009b, 0x00000a26, 0x0000060c, 0x00050081, 0x0000009b, 0x00000a27, 0x00000a26, 0x00000a24,
        0x0003003e, 0x0000060c, 0x00000a27, 0x0005008e, 0x0000009b, 0x00000a2c, 0x000009c0, 0x00000a23,
        0x0004003d, 0x0000009b, 0x00000a2e, 0x00000611, 0x00050081, 0x0000009b, 0x00000a2f, 0x00000a2e,
        0x00000a2c, 0x0003003e, 0x00000611, 0x00000a2f, 0x00050051, 0x0000001e, 0x00000a33, 0x00000884,
        0x00000002, 0x0005008e, 0x0000009b, 0x00000a34, 0x000009b6, 0x00000a33, 0x0004003d, 0x0000009b,
        0x00000a36, 0x0000067b, 0x00050081, 0x0000009b, 0x00000a37, 0x00000a36, 0x00000a34, 0x0003003e,
        0x0000067b, 0x00000a37, 0x0005008e, 0x0000009b, 0x00000a3c, 0x000009c0, 0x00000a33, 0x0004003d,
        0x0000009b, 0x00000a3e, 0x00000680, 0x00050081, 0x0000009b, 0x00000a3f, 0x00000a3e, 0x00000a3c,
        0x0003003e, 0x00000680, 0x00000a3f, 0x00050080, 0x00000006, 0x00000a44, 0x00000887, 0x000000e0,
        0x00050084, 0x00000006, 0x00000a45, 0x00000a44, 0x00000084, 0x00050080, 0x00000006, 0x00000a47,
        0x00000a45, 0x00000849, 0x00050041, 0x00000108, 0x00000a48, 0x000000f8, 0x00000a47, 0x0004003d,
        0x000000f4, 0x00000a49, 0x00000a48, 0x00040073, 0x0000009b, 0x00000a4a, 0x00000a49, 0x00050080,
        0x00000006, 0x00000a51, 0x00000a45, 0x0000084c, 0x00050041, 0x00000108, 0x00000a52, 0x000000f8,
        0x00000a51, 0x0004003d, 0x000000f4, 0x00000a53, 0x00000a52, 0x00040073, 0x0000009b, 0x00000a54,
        0x00000a53, 0x00050051, 0x0000001e, 0x00000a57, 0x0000085a, 0x00000003, 0x0005008e, 0x0000009b,
        0x00000a58, 0x00000a4a, 0x00000a57, 0x0004003d, 0x0000009b, 0x00000a5a, 0x00000372, 0x00050081,
        0x0000009b, 0x00000a5b, 0x00000a5a, 0x00000a58, 0x0003003e, 0x00000372, 0x00000a5b, 0x0005008e,
        0x0000009b, 0x00000a60, 0x00000a54, 0x00000a57, 0x0004003d, 0x0000009b, 0x00000a62, 0x00000377,
        0x00050081, 0x0000009b, 0x00000a63, 0x00000a62, 0x00000a60, 0x0003003e, 0x00000377, 0x00000a63,
        0x00050051, 0x0000001e, 0x00000a67, 0x00000860, 0x00000003, 0x0005008e, 0x0000009b, 0x00000a68,
        0x00000a4a, 0x00000a67, 0x0004003d, 0x0000009b, 0x00000a6a, 0x000003e1, 0x00050081, 0x0000009b,
        0x00000a6b, 0x00000a6a, 0x00000a68, 0x0003003e, 0x000003e1, 0x00000a6b, 0x0005008e, 0x0000009b,
        0x00000a70, 0x00000a54, 0x00000a67, 0x0004003d, 0x0000009b, 0x00000a72, 0x000003e6, 0x00050081,
        0x0000009b, 0x00000a73, 0x00000a72, 0x00000a70, 0x0003003e, 0x000003e6, 0x00000a73, 0x00050051,
        0x0000001e, 0x00000a77, 0x00000866, 0x00000003, 0x0005008e, 0x0000009b, 0x00000a78, 0x00000a4a,
        0x00000a77, 0x0004003d, 0x0000009b, 0x00000a7a, 0x00000450, 0x00050081, 0x0000009b, 0x00000a7b,
        0x00000a7a, 0x00000a78, 0x0003003e, 0x00000450, 0x00000a7b, 0x0005008e, 0x0000009b, 0x00000a80,
        0x00000a54, 0x00000a77, 0x0004003d, 0x0000009b, 0x00000a82, 0x00000455, 0x00050081, 0x0000009b,
        0x00000a83, 0x00000a82, 0x00000a80, 0x0003003e, 0x00000455, 0x00000a83, 0x00050051, 0x0000001e,
        0x00000a87, 0x0000086c, 0x00000003, 0x0005008e, 0x0000009b, 0x00000a88, 0x00000a4a, 0x00000a87,
        0x0004003d, 0x0000009b, 0x00000a8a, 0x000004bf, 0x00050081, 0x0000009b, 0x00000a8b, 0x00000a8a,
        0x00000a88, 0x0003003e, 0x000004bf, 0x00000a8b, 0x0005008e, 0x0000009b, 0x00000a90, 0x00000a54,
        0x00000a87, 0x0004003d, 0x0000009b, 0x00000a92, 0x000004c4, 0x00050081, 0x0000009b, 0x00000a93,
        0x00000a92, 0x00000a90, 0x0003003e, 0x000004c4, 0x00000a93, 0x00050051, 0x0000001e, 0x00000a97,
        0x00000872, 0x00000003, 0x0005008e, 0x0000009b, 0x00000a98, 0x00000a4a, 0x00000a97, 0x0004003d,
        0x0000009b, 0x00000a9a, 0x0000052e, 0x00050081, 0x0000009b, 0x00000a9b, 0x00000a9a, 0x00000a98,
        0x0003003e, 0x0000052e, 0x00000a9b, 0x0005008e, 0x0000009b, 0x00000aa0, 0x00000a54, 0x00000a97,
        0x0004003d, 0x0000009b, 0x00000aa2, 0x00000533, 0x00050081, 0x0000009b, 0x00000aa3, 0x00000aa2,
        0x00000aa0, 0x0003003e, 0x00000533, 0x00000aa3, 0x00050051, 0x0000001e, 0x00000aa7, 0x00000878,
        0x00000003, 0x0005008e, 0x0000009b, 0x00000aa8, 0x00000a4a, 0x00000aa7, 0x0004003d, 0x0000009b,
        0x00000aaa, 0x0000059d, 0x00050081, 0x0000009b, 0x00000aab, 0x00000aaa, 0x00000aa8, 0x0003003e,
        0x0000059d, 0x00000aab, 0x0005008e, 0x0000009b, 0x00000ab0, 0x00000a54, 0x00000aa7, 0x0004003d,
        0x0000009b, 0x00000ab2, 0x000005a2, 0x00050081, 0x0000009b, 0x00000ab3, 0x00000ab2, 0x00000ab0,
        0x0003003e, 0x000005a2, 0x00000ab3, 0x00050051, 0x0000001e, 0x00000ab7, 0x0000087e, 0x00000003,
        0x0005008e, 0x0000009b, 0x00000ab8, 0x00000a4a, 0x00000ab7, 0x0004003d, 0x0000009b, 0x00000aba,
        0x0000060c, 0x00050081, 0x0000009b, 0x00000abb, 0x00000aba, 0x00000ab8, 0x0003003e, 0x0000060c,
        0x00000abb, 0x0005008e, 0x0000009b, 0x00000ac0, 0x00000a54, 0x00000ab7, 0x0004003d, 0x0000009b,
        0x00000ac2, 0x00000611, 0x00050081, 0x0000009b, 0x00000ac3, 0x00000ac2, 0x00000ac0, 0x0003003e,
        0x00000611, 0x00000ac3, 0x00050051, 0x0000001e, 0x00000ac7, 0x00000884, 0x00000003, 0x0005008e,
        0x0000009b, 0x00000ac8, 0x00000a4a, 0x00000ac7, 0x0004003d, 0x0000009b, 0x00000aca, 0x0000067b,
        0x00050081, 0x0000009b, 0x00000acb, 0x00000aca, 0x00000ac8, 0x0003003e, 0x0000067b, 0x00000acb,
        0x0005008e, 0x0000009b, 0x00000ad0, 0x00000a54, 0x00000ac7, 0x0004003d, 0x0000009b, 0x00000ad2,
        0x00000680, 0x00050081, 0x0000009b, 0x00000ad3, 0x00000ad2, 0x00000ad0, 0x0003003e, 0x00000680,
        0x00000ad3, 0x00050080, 0x00000006, 0x00000ad6, 0x00000cc1, 0x0000007c, 0x000200f9, 0x0000084e,
        0x000200f8, 0x00000850, 0x000400e0, 0x000000d0, 0x000000d0, 0x00000190, 0x000200f9, 0x00000688,
        0x000200f8, 0x00000688, 0x00050080, 0x00000006, 0x00000ad8, 0x00000ca4, 0x0000007c, 0x000200f9,
        0x00000685, 0x000200f8, 0x00000687, 0x000200f9, 0x000000bc, 0x000200f8, 0x000000bc, 0x00050080,
        0x00000006, 0x00000ada, 0x00000c4f, 0x000000e8, 0x000200f9, 0x000000b9, 0x000200f8, 0x000000bb,
        0x000300f7, 0x00000add, 0x00000000, 0x000400fa, 0x00000051, 0x00000adc, 0x00000add, 0x000200f8,
        0x00000adc, 0x00050084, 0x00000006, 0x00000ae0, 0x00000040, 0x000000d0, 0x00050080, 0x00000006,
        0x00000ae3, 0x00000ae0, 0x00000015, 0x000200f9, 0x00000ae5, 0x000200f8, 0x00000ae5, 0x000700f5,
        0x00000006, 0x00000c50, 0x0000000c, 0x00000adc, 0x00000b4a, 0x00000ae8, 0x000500b0, 0x00000031,
        0x00000aeb, 0x00000c50, 0x0000001a, 0x000400f6, 0x00000ae7, 0x00000ae8, 0x00000000, 0x000400fa,
        0x00000aeb, 0x00000ae6, 0x00000ae7, 0x000200f8, 0x00000ae6, 0x00050041, 0x00000095, 0x00000aee,
        0x00000097, 0x00000c50, 0x0004003d, 0x0000001e, 0x00000aef, 0x00000aee, 0x000500ba, 0x00000031,
        0x00000af0, 0x00000aef, 0x00000099, 0x000300f7, 0x00000af3, 0x00000000, 0x000400fa, 0x00000af0,
        0x00000af2, 0x00000af9, 0x000200f8, 0x00000af2, 0x0004003d, 0x0000001e, 0x00000af7, 0x00000aee,
        0x00050088, 0x0000001e, 0x00000af8, 0x00000af4, 0x00000af7, 0x000200f9, 0x00000af3, 0x000200f8,
        0x00000af9, 0x000200f9, 0x00000af3, 0x000200f8, 0x00000af3, 0x000700f5, 0x0000001e, 0x00000c51,
        0x00000af8, 0x00000af2, 0x00000099, 0x00000af9, 0x00050041, 0x00000024, 0x00000afd, 0x00000021,
        0x0000007c, 0x0004003d, 0x00000006, 0x00000afe, 0x00000afd, 0x00050084, 0x00000006, 0x00000aff,
        0x0000004b, 0x00000afe, 0x00050080, 0x00000006, 0x00000b01, 0x00000aff, 0x0000002a, 0x00050080,
        0x00000006, 0x00000b05, 0x00000b01, 0x00000c50, 0x00050084, 0x00000006, 0x00000b06, 0x00000b05,
        0x00000084, 0x00050041, 0x000000a1, 0x00000b09, 0x0000009e, 0x00000c50, 0x0004003d, 0x0000009b,
        0x00000b0a, 0x00000b09, 0x0005008e, 0x0000009b, 0x00000b0c, 0x00000b0a, 0x00000c51, 0x00050041,
        0x000000a1, 0x00000b0f, 0x000000a3, 0x00000c50, 0x0004003d, 0x0000009b, 0x00000b10, 0x00000b0f,
        0x0005008e, 0x0000009b, 0x00000b12, 0x00000b10, 0x00000c51, 0x000300f7, 0x00000b15, 0x00000000,
        0x000400fa, 0x00000038, 0x00000b14, 0x00000b15, 0x000200f8, 0x00000b14, 0x00050080, 0x00000006,
        0x00000b1d, 0x00000b06, 0x00000ae0, 0x00060041, 0x000001c6, 0x00000b1e, 0x00000b1a, 0x0000004e,
        0x00000b1d, 0x0004003d, 0x0000009b, 0x00000b1f, 0x00000b1e, 0x0008000c, 0x0000009b, 0x00000b24,
        0x00000001, 0x0000002b, 0x00000b1f, 0x00000b21, 0x00000b23, 0x00050080, 0x00000006, 0x00000b28,
        0x00000b06, 0x00000ae3, 0x00060041, 0x000001c6, 0x00000b29, 0x00000b1a, 0x0000004e, 0x00000b28,
        0x0004003d, 0x0000009b, 0x00000b2a, 0x00000b29, 0x0008000c, 0x0000009b, 0x00000b2b, 0x00000001,
        0x0000002b, 0x00000b2a, 0x00000b21, 0x00000b23, 0x0004007f, 0x0000009b, 0x00000b2e, 0x00000b24,
        0x0006000c, 0x0000009b, 0x00000b2f, 0x00000001, 0x0000001b, 0x00000b2e, 0x00050081, 0x0000009b,
        0x00000b30, 0x00000b2c, 0x00000b2f, 0x00050088, 0x0000009b, 0x00000b31, 0x00000b2c, 0x00000b30,
        0x00050085, 0x0000009b, 0x00000b33, 0x00000b0c, 0x00000b31, 0x0004007f, 0x0000009b, 0x00000b35,
        0x00000b2b, 0x0006000c, 0x0000009b, 0x00000b36, 0x00000001, 0x0000001b, 0x00000b35, 0x00050081,
        0x0000009b, 0x00000b37, 0x00000b2c, 0x00000b36, 0x00050088, 0x0000009b, 0x00000b38, 0x00000b2c,
        0x00000b37, 0x00050085, 0x0000009b, 0x00000b3a, 0x00000b12, 0x00000b38, 0x000200f9, 0x00000b15,
        0x000200f8, 0x00000b15, 0x000700f5, 0x0000009b, 0x00000c54, 0x00000b12, 0x00000af3, 0x00000b3a,
        0x00000b14, 0x000700f5, 0x0000009b, 0x00000c53, 0x00000b0c, 0x00000af3, 0x00000b33, 0x00000b14,
        0x00050080, 0x00000006, 0x00000b41, 0x00000b06, 0x00000ae0, 0x00060041, 0x000001c6, 0x00000b43,
        0x00000b3e, 0x0000004e, 0x00000b41, 0x0003003e, 0x00000b43, 0x00000c53, 0x00050080, 0x00000006,
        0x00000b46, 0x00000b06, 0x00000ae3, 0x00060041, 0x000001c6, 0x00000b48, 0x00000b3e, 0x0000004e,
        0x00000b46, 0x0003003e, 0x00000b48, 0x00000c54, 0x000200f9, 0x00000ae8, 0x000200f8, 0x00000ae8,
        0x00050080, 0x00000006, 0x00000b4a, 0x00000c50, 0x0000007c, 0x000200f9, 0x00000ae5, 0x000200f8,
        0x00000ae7, 0x000200f9, 0x00000add, 0x000200f8, 0x00000add, 0x000100fd, 0x00010038,
    ];
    #[rustfmt::skip]
    const VK_ATTN_F16_GQA6_SPV: &[u32] = &[
        0x07230203, 0x00010500, 0x000d000b, 0x00000eca, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
        0x00000009, 0x00020011, 0x0000003d, 0x00020011, 0x00000041, 0x00020011, 0x00001151, 0x0006000b,
        0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
        0x000f000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x00000034, 0x00000039, 0x00000047,
        0x0000012e, 0x0000013d, 0x0000015c, 0x0000049f, 0x000004da, 0x0000078a, 0x000007ae, 0x00060010,
        0x00000004, 0x00000011, 0x00000100, 0x00000001, 0x00000001, 0x00040047, 0x00000034, 0x0000000b,
        0x0000001b, 0x00040047, 0x00000039, 0x0000000b, 0x0000001a, 0x00030047, 0x00000045, 0x00000002,
        0x00050048, 0x00000045, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x00000045, 0x00000001,
        0x00000023, 0x00000004, 0x00050048, 0x00000045, 0x00000002, 0x00000023, 0x00000008, 0x00050048,
        0x00000045, 0x00000003, 0x00000023, 0x0000000c, 0x00050048, 0x00000045, 0x00000004, 0x00000023,
        0x00000010, 0x00050048, 0x00000045, 0x00000005, 0x00000023, 0x00000014, 0x00050048, 0x00000045,
        0x00000006, 0x00000023, 0x00000018, 0x00050048, 0x00000045, 0x00000007, 0x00000023, 0x0000001c,
        0x00040047, 0x0000013a, 0x00000006, 0x00000008, 0x00030047, 0x0000013b, 0x00000002, 0x00040048,
        0x0000013b, 0x00000000, 0x00000018, 0x00050048, 0x0000013b, 0x00000000, 0x00000023, 0x00000000,
        0x00030047, 0x0000013d, 0x00000018, 0x00040047, 0x0000013d, 0x00000021, 0x00000001, 0x00040047,
        0x0000013d, 0x00000022, 0x00000000, 0x00040047, 0x00000159, 0x00000006, 0x00000010, 0x00030047,
        0x0000015a, 0x00000002, 0x00040048, 0x0000015a, 0x00000000, 0x00000018, 0x00050048, 0x0000015a,
        0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x0000015c, 0x00000018, 0x00040047, 0x0000015c,
        0x00000021, 0x00000000, 0x00040047, 0x0000015c, 0x00000022, 0x00000000, 0x00040047, 0x000004d7,
        0x00000006, 0x00000008, 0x00030047, 0x000004d8, 0x00000002, 0x00040048, 0x000004d8, 0x00000000,
        0x00000018, 0x00050048, 0x000004d8, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x000004da,
        0x00000018, 0x00040047, 0x000004da, 0x00000021, 0x00000002, 0x00040047, 0x000004da, 0x00000022,
        0x00000000, 0x00040047, 0x00000787, 0x00000006, 0x00000010, 0x00030047, 0x00000788, 0x00000002,
        0x00040048, 0x00000788, 0x00000000, 0x00000018, 0x00050048, 0x00000788, 0x00000000, 0x00000023,
        0x00000000, 0x00030047, 0x0000078a, 0x00000018, 0x00040047, 0x0000078a, 0x00000021, 0x00000004,
        0x00040047, 0x0000078a, 0x00000022, 0x00000000, 0x00040047, 0x000007ab, 0x00000006, 0x00000010,
        0x00030047, 0x000007ac, 0x00000002, 0x00040048, 0x000007ac, 0x00000000, 0x00000019, 0x00050048,
        0x000007ac, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x000007ae, 0x00000019, 0x00040047,
        0x000007ae, 0x00000021, 0x00000003, 0x00040047, 0x000007ae, 0x00000022, 0x00000000, 0x00040047,
        0x000007bc, 0x0000000b, 0x00000019, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002,
        0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040020,
        0x00000008, 0x00000007, 0x00000007, 0x00040020, 0x00000009, 0x00000007, 0x00000006, 0x00040015,
        0x00000010, 0x00000020, 0x00000000, 0x0004002b, 0x00000010, 0x00000011, 0x00000000, 0x0004002b,
        0x00000010, 0x00000018, 0x00000001, 0x0004002b, 0x00000010, 0x0000001f, 0x00000002, 0x0004002b,
        0x00000010, 0x00000026, 0x00000003, 0x00040017, 0x00000032, 0x00000010, 0x00000003, 0x00040020,
        0x00000033, 0x00000001, 0x00000032, 0x0004003b, 0x00000033, 0x00000034, 0x00000001, 0x00040020,
        0x00000035, 0x00000001, 0x00000010, 0x0004003b, 0x00000033, 0x00000039, 0x00000001, 0x0004002b,
        0x00000010, 0x00000041, 0x00000010, 0x000a001e, 0x00000045, 0x00000010, 0x00000010, 0x00000010,
        0x00000010, 0x00000006, 0x00000010, 0x00000010, 0x00000010, 0x00040020, 0x00000046, 0x00000009,
        0x00000045, 0x0004003b, 0x00000046, 0x00000047, 0x00000009, 0x00040015, 0x00000048, 0x00000020,
        0x00000001, 0x0004002b, 0x00000048, 0x00000049, 0x00000007, 0x00040020, 0x0000004a, 0x00000009,
        0x00000010, 0x0004002b, 0x00000010, 0x00000050, 0x00000006, 0x0004002b, 0x00000048, 0x00000053,
        0x00000006, 0x0004002b, 0x00000010, 0x00000056, 0x7fffffff, 0x00020014, 0x00000058, 0x0004002b,
        0x00000010, 0x0000005d, 0x80000000, 0x0004002b, 0x00000048, 0x00000061, 0x00000005, 0x0004002b,
        0x00000048, 0x00000065, 0x00000002, 0x0004002b, 0x00000048, 0x0000006b, 0x00000004, 0x0004002b,
        0x00000010, 0x0000006f, 0x0000000f, 0x0004002b, 0x00000048, 0x00000077, 0x00000000, 0x0004002b,
        0x00000048, 0x0000007c, 0x00000003, 0x0004002b, 0x00000048, 0x000000a2, 0x00000001, 0x0004002b,
        0x00000010, 0x000000a8, 0x00000020, 0x0004001c, 0x000000b4, 0x00000006, 0x00000050, 0x00040020,
        0x000000b5, 0x00000007, 0x000000b4, 0x0004002b, 0x00000006, 0x000000b8, 0xff7fc99e, 0x0004002b,
        0x00000006, 0x000000bc, 0x00000000, 0x0004001c, 0x000000be, 0x00000007, 0x00000050, 0x00040020,
        0x000000bf, 0x00000007, 0x000000be, 0x0007002c, 0x00000007, 0x000000c2, 0x000000bc, 0x000000bc,
        0x000000bc, 0x000000bc, 0x0004002b, 0x00000010, 0x000000cf, 0x00000080, 0x0004002b, 0x00000010,
        0x000000d9, 0x00000007, 0x0004002b, 0x00000010, 0x00000116, 0x00000008, 0x00030016, 0x00000129,
        0x00000010, 0x00040017, 0x0000012a, 0x00000129, 0x00000004, 0x0004002b, 0x00000010, 0x0000012b,
        0x00000800, 0x0004001c, 0x0000012c, 0x0000012a, 0x0000012b, 0x00040020, 0x0000012d, 0x00000004,
        0x0000012c, 0x0004003b, 0x0000012d, 0x0000012e, 0x00000004, 0x0003001d, 0x0000013a, 0x0000012a,
        0x0003001e, 0x0000013b, 0x0000013a, 0x00040020, 0x0000013c, 0x0000000c, 0x0000013b, 0x0004003b,
        0x0000013c, 0x0000013d, 0x0000000c, 0x00040020, 0x00000144, 0x0000000c, 0x0000012a, 0x00040020,
        0x00000147, 0x00000004, 0x0000012a, 0x0004002b, 0x00000010, 0x0000014b, 0x00000108, 0x0003001d,
        0x00000159, 0x00000007, 0x0003001e, 0x0000015a, 0x00000159, 0x00040020, 0x0000015b, 0x0000000c,
        0x0000015a, 0x0004003b, 0x0000015b, 0x0000015c, 0x0000000c, 0x00040020, 0x00000160, 0x0000000c,
        0x00000007, 0x0004002b, 0x00000010, 0x0000016c, 0x00000040, 0x0004002b, 0x00000010, 0x00000174,
        0x00000060, 0x0004002b, 0x00000010, 0x00000183, 0x000000a0, 0x0004002b, 0x00000010, 0x000001a2,
        0x00000021, 0x0004002b, 0x00000010, 0x00000287, 0x00000041, 0x0004002b, 0x00000010, 0x00000294,
        0x00000061, 0x00040017, 0x0000037a, 0x00000058, 0x00000004, 0x0004002b, 0x00000010, 0x000003a0,
        0x00000004, 0x0004002b, 0x00000010, 0x000003a9, 0x00000005, 0x0007002c, 0x00000007, 0x000003c8,
        0x000000b8, 0x000000b8, 0x000000b8, 0x000000b8, 0x00040020, 0x000003cc, 0x00000009, 0x00000006,
        0x0004002b, 0x00000006, 0x0000040d, 0xf149f2ca, 0x0004001c, 0x0000049c, 0x00000007, 0x00000174,
        0x0004001c, 0x0000049d, 0x0000049c, 0x00000116, 0x00040020, 0x0000049e, 0x00000004, 0x0000049d,
        0x0004003b, 0x0000049e, 0x0000049f, 0x00000004, 0x00040020, 0x000004a7, 0x00000004, 0x00000007,
        0x0004002b, 0x00000129, 0x000004c5, 0x00000000, 0x0007002c, 0x0000012a, 0x000004c6, 0x000004c5,
        0x000004c5, 0x000004c5, 0x000004c5, 0x0003001d, 0x000004d7, 0x0000012a, 0x0003001e, 0x000004d8,
        0x000004d7, 0x00040020, 0x000004d9, 0x0000000c, 0x000004d8, 0x0004003b, 0x000004d9, 0x000004da,
        0x0000000c, 0x00030029, 0x00000058, 0x000004fd, 0x0003002a, 0x00000058, 0x00000508, 0x0004002b,
        0x00000006, 0x00000766, 0x3f800000, 0x0003001d, 0x00000787, 0x00000007, 0x0003001e, 0x00000788,
        0x00000787, 0x00040020, 0x00000789, 0x0000000c, 0x00000788, 0x0004003b, 0x00000789, 0x0000078a,
        0x0000000c, 0x0004002b, 0x00000006, 0x00000790, 0xc2b00000, 0x0007002c, 0x00000007, 0x00000791,
        0x00000790, 0x00000790, 0x00000790, 0x00000790, 0x0004002b, 0x00000006, 0x00000792, 0x42b00000,
        0x0007002c, 0x00000007, 0x00000793, 0x00000792, 0x00000792, 0x00000792, 0x00000792, 0x0007002c,
        0x00000007, 0x0000079c, 0x00000766, 0x00000766, 0x00000766, 0x00000766, 0x0003001d, 0x000007ab,
        0x00000007, 0x0003001e, 0x000007ac, 0x000007ab, 0x00040020, 0x000007ad, 0x0000000c, 0x000007ac,
        0x0004003b, 0x000007ad, 0x000007ae, 0x0000000c, 0x0004002b, 0x00000010, 0x000007bb, 0x00000100,
        0x0006002c, 0x00000032, 0x000007bc, 0x000007bb, 0x00000018, 0x00000018, 0x00050036, 0x00000002,
        0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x000000b5, 0x000000b6,
        0x00000007, 0x0004003b, 0x000000b5, 0x000000ba, 0x00000007, 0x0004003b, 0x000000bf, 0x000000c0,
        0x00000007, 0x0004003b, 0x000000bf, 0x000000c4, 0x00000007, 0x0004003b, 0x000000bf, 0x000000f5,
        0x00000007, 0x0004003b, 0x000000bf, 0x000000f8, 0x00000007, 0x0004003b, 0x000000bf, 0x0000046d,
        0x00000007, 0x0004003b, 0x000000bf, 0x00000471, 0x00000007, 0x00050041, 0x00000035, 0x00000036,
        0x00000034, 0x00000011, 0x0004003d, 0x00000010, 0x00000037, 0x00000036, 0x00050041, 0x00000035,
        0x0000003a, 0x00000039, 0x00000011, 0x0004003d, 0x00000010, 0x0000003b, 0x0000003a, 0x00050041,
        0x00000035, 0x0000003d, 0x00000039, 0x00000018, 0x0004003d, 0x00000010, 0x0000003e, 0x0000003d,
        0x00050084, 0x00000010, 0x00000042, 0x0000003b, 0x00000041, 0x00050041, 0x0000004a, 0x0000004b,
        0x00000047, 0x00000049, 0x0004003d, 0x00000010, 0x0000004c, 0x0000004b, 0x00050086, 0x00000010,
        0x0000004d, 0x0000003e, 0x0000004c, 0x00050084, 0x00000010, 0x00000051, 0x0000003e, 0x00000050,
        0x00050041, 0x0000004a, 0x00000054, 0x00000047, 0x00000053, 0x0004003d, 0x00000010, 0x00000055,
        0x00000054, 0x000500c7, 0x00000010, 0x00000057, 0x00000055, 0x00000056, 0x000500c7, 0x00000010,
        0x0000005e, 0x00000055, 0x0000005d, 0x000500ab, 0x00000058, 0x0000005f, 0x0000005e, 0x00000011,
        0x00050041, 0x0000004a, 0x00000062, 0x00000047, 0x00000061, 0x0004003d, 0x00000010, 0x00000063,
        0x00000062, 0x00050041, 0x0000004a, 0x00000066, 0x00000047, 0x00000065, 0x0004003d, 0x00000010,
        0x00000067, 0x00000066, 0x00050082, 0x00000010, 0x00000068, 0x00000067, 0x00000018, 0x000500c2,
        0x00000010, 0x0000006c, 0x00000037, 0x0000006b, 0x000500c7, 0x00000010, 0x00000070, 0x00000037,
        0x0000006f, 0x00050080, 0x00000010, 0x00000074, 0x00000042, 0x0000006c, 0x00050041, 0x0000004a,
        0x00000078, 0x00000047, 0x00000077, 0x0004003d, 0x00000010, 0x00000079, 0x00000078, 0x000500b0,
        0x00000058, 0x0000007a, 0x00000074, 0x00000079, 0x00050041, 0x0000004a, 0x0000007d, 0x00000047,
        0x0000007c, 0x0004003d, 0x00000010, 0x0000007e, 0x0000007d, 0x00050080, 0x00000010, 0x00000080,
        0x0000007e, 0x00000074, 0x0007000c, 0x00000010, 0x00000082, 0x00000001, 0x00000026, 0x00000080,
        0x00000068, 0x00050080, 0x00000010, 0x00000085, 0x00000042, 0x00000041, 0x0007000c, 0x00000010,
        0x00000088, 0x00000001, 0x00000026, 0x00000085, 0x00000079, 0x000500ac, 0x00000058, 0x0000008c,
        0x00000088, 0x00000042, 0x000300f7, 0x0000008f, 0x00000000, 0x000400fa, 0x0000008c, 0x0000008e,
        0x00000097, 0x000200f8, 0x0000008e, 0x00050080, 0x00000010, 0x00000093, 0x0000007e, 0x00000088,
        0x0007000c, 0x00000010, 0x00000096, 0x00000001, 0x00000026, 0x00000093, 0x00000067, 0x000200f9,
        0x0000008f, 0x000200f8, 0x00000097, 0x000200f9, 0x0000008f, 0x000200f8, 0x0000008f, 0x000700f5,
        0x00000010, 0x00000e9d, 0x00000096, 0x0000008e, 0x00000011, 0x00000097, 0x00050084, 0x00000010,
        0x0000009b, 0x0000006c, 0x00000050, 0x000300f7, 0x000000a0, 0x00000000, 0x000400fa, 0x0000007a,
        0x0000009f, 0x000000aa, 0x000200f8, 0x0000009f, 0x00050041, 0x0000004a, 0x000000a3, 0x00000047,
        0x000000a2, 0x0004003d, 0x00000010, 0x000000a4, 0x000000a3, 0x00050084, 0x00000010, 0x000000a5,
        0x00000074, 0x000000a4, 0x00050080, 0x00000010, 0x000000a7, 0x000000a5, 0x00000051, 0x00050084,
        0x00000010, 0x000000a9, 0x000000a7, 0x000000a8, 0x000200f9, 0x000000a0, 0x000200f8, 0x000000aa,
        0x000200f9, 0x000000a0, 0x000200f8, 0x000000a0, 0x000700f5, 0x00000010, 0x00000e9e, 0x000000a9,
        0x0000009f, 0x00000011, 0x000000aa, 0x000200f9, 0x000000ad, 0x000200f8, 0x000000ad, 0x000700f5,
        0x00000010, 0x00000e9f, 0x00000011, 0x000000a0, 0x000000c8, 0x000000ae, 0x000500b0, 0x00000058,
        0x000000b3, 0x00000e9f, 0x00000050, 0x000400f6, 0x000000af, 0x000000ae, 0x00000000, 0x000400fa,
        0x000000b3, 0x000000ae, 0x000000af, 0x000200f8, 0x000000ae, 0x00050041, 0x00000009, 0x000000b9,
        0x000000b6, 0x00000e9f, 0x0003003e, 0x000000b9, 0x000000b8, 0x00050041, 0x00000009, 0x000000bd,
        0x000000ba, 0x00000e9f, 0x0003003e, 0x000000bd, 0x000000bc, 0x00050041, 0x00000008, 0x000000c3,
        0x000000c0, 0x00000e9f, 0x0003003e, 0x000000c3, 0x000000c2, 0x00050041, 0x00000008, 0x000000c6,
        0x000000c4, 0x00000e9f, 0x0003003e, 0x000000c6, 0x000000c2, 0x00050080, 0x00000010, 0x000000c8,
        0x00000e9f, 0x000000a2, 0x000200f9, 0x000000ad, 0x000200f8, 0x000000af, 0x00050084, 0x00000010,
        0x000000cc, 0x0000004d, 0x00000057, 0x00050084, 0x00000010, 0x000000d0, 0x0000004d, 0x000000cf,
        0x000500c7, 0x00000010, 0x000000da, 0x00000037, 0x000000d9, 0x000500c2, 0x00000010, 0x000000dd,
        0x00000037, 0x0000007c, 0x00050084, 0x00000010, 0x000000e0, 0x00000070, 0x0000001f, 0x00050080,
        0x00000010, 0x000000e3, 0x000000e0, 0x00000018, 0x000200f9, 0x000000e5, 0x000200f8, 0x000000e5,
        0x000700f5, 0x00000010, 0x00000ea0, 0x00000011, 0x000000af, 0x00000752, 0x000000e8, 0x000500b0,
        0x00000058, 0x000000ec, 0x00000ea0, 0x00000e9d, 0x000400f6, 0x000000e7, 0x000000e8, 0x00000002,
        0x000400fa, 0x000000ec, 0x000000e6, 0x000000e7, 0x000200f8, 0x000000e6, 0x000200f9, 0x000000ee,
        0x000200f8, 0x000000ee, 0x000700f5, 0x00000010, 0x00000ea7, 0x00000011, 0x000000e6, 0x000000fc,
        0x000000ef, 0x000500b0, 0x00000058, 0x000000f4, 0x00000ea7, 0x00000050, 0x000400f6, 0x000000f0,
        0x000000ef, 0x00000000, 0x000400fa, 0x000000f4, 0x000000ef, 0x000000f0, 0x000200f8, 0x000000ef,
        0x00050041, 0x00000008, 0x000000f7, 0x000000f5, 0x00000ea7, 0x0003003e, 0x000000f7, 0x000000c2,
        0x00050041, 0x00000008, 0x000000fa, 0x000000f8, 0x00000ea7, 0x0003003e, 0x000000fa, 0x000000c2,
        0x00050080, 0x00000010, 0x000000fc, 0x00000ea7, 0x000000a2, 0x000200f9, 0x000000ee, 0x000200f8,
        0x000000f0, 0x000200f9, 0x000000fe, 0x000200f8, 0x000000fe, 0x000700f5, 0x00000010, 0x00000ea8,
        0x00000011, 0x000000f0, 0x00000374, 0x00000101, 0x000500b0, 0x00000058, 0x00000104, 0x00000ea8,
        0x0000001f, 0x000400f6, 0x00000100, 0x00000101, 0x00000002, 0x000400fa, 0x00000104, 0x000000ff,
        0x00000100, 0x000200f8, 0x000000ff, 0x00050084, 0x00000010, 0x00000107, 0x00000ea8, 0x00000041,
        0x00050080, 0x00000010, 0x0000010b, 0x00000107, 0x00000070, 0x00050084, 0x00000010, 0x0000010e,
        0x00000070, 0x000000cf, 0x000200f9, 0x00000110, 0x000200f8, 0x00000110, 0x000700f5, 0x00000010,
        0x00000ec8, 0x00000011, 0x000000ff, 0x0000014a, 0x00000111, 0x000500b0, 0x00000058, 0x00000117,
        0x00000ec8, 0x00000116, 0x000400f6, 0x00000112, 0x00000111, 0x00000000, 0x000400fa, 0x00000117,
        0x00000111, 0x00000112, 0x000200f8, 0x00000111, 0x00050084, 0x00000010, 0x0000011a, 0x00000ec8,
        0x00000041, 0x00050080, 0x00000010, 0x0000011c, 0x0000011a, 0x0000006c, 0x00050080, 0x00000010,
        0x00000120, 0x00000ea0, 0x0000011c, 0x0007000c, 0x00000010, 0x00000122, 0x00000001, 0x00000026,
        0x00000120, 0x00000068, 0x000500c2, 0x00000010, 0x00000125, 0x0000011c, 0x0000007c, 0x000500c7,
        0x00000010, 0x00000128, 0x0000011c, 0x000000d9, 0x000500c2, 0x00000010, 0x00000131, 0x00000128,
        0x000000a2, 0x00050084, 0x00000010, 0x00000132, 0x00000131, 0x000000a8, 0x00050080, 0x00000010,
        0x00000133, 0x0000010e, 0x00000132, 0x00050084, 0x00000010, 0x00000135, 0x00000125, 0x0000001f,
        0x00050080, 0x00000010, 0x00000136, 0x00000133, 0x00000135, 0x000500c7, 0x00000010, 0x00000138,
        0x0000011c, 0x00000018, 0x00050080, 0x00000010, 0x00000139, 0x00000136, 0x00000138, 0x00050080,
        0x00000010, 0x00000140, 0x000000cc, 0x00000122, 0x00050084, 0x00000010, 0x00000141, 0x00000140,
        0x000000a8, 0x00050080, 0x00000010, 0x00000143, 0x00000141, 0x0000010b, 0x00060041, 0x00000144,
        0x00000145, 0x0000013d, 0x00000077, 0x00000143, 0x0004003d, 0x0000012a, 0x00000146, 0x00000145,
        0x00050041, 0x00000147, 0x00000148, 0x0000012e, 0x00000139, 0x0003003e, 0x00000148, 0x00000146,
        0x00050080, 0x00000010, 0x0000014a, 0x00000ec8, 0x000000a2, 0x000200f9, 0x00000110, 0x000200f8,
        0x00000112, 0x000400e0, 0x0000001f, 0x0000001f, 0x0000014b, 0x000200f9, 0x0000014d, 0x000200f8,
        0x0000014d, 0x000700f5, 0x00000010, 0x00000ec9, 0x00000011, 0x00000112, 0x00000372, 0x0000014e,
        0x000500b0, 0x00000058, 0x00000153, 0x00000ec9, 0x00000041, 0x000400f6, 0x0000014f, 0x0000014e,
        0x00000002, 0x000400fa, 0x00000153, 0x0000014e, 0x0000014f, 0x000200f8, 0x0000014e, 0x00050080,
        0x00000010, 0x00000157, 0x00000107, 0x00000ec9, 0x00050080, 0x00000010, 0x0000015f, 0x00000e9e,
        0x00000157, 0x00060041, 0x00000160, 0x00000161, 0x0000015c, 0x00000077, 0x0000015f, 0x0004003d,
        0x00000007, 0x00000162, 0x00000161, 0x00050080, 0x00000010, 0x00000165, 0x00000e9e, 0x000000a8,
        0x00050080, 0x00000010, 0x00000167, 0x00000165, 0x00000157, 0x00060041, 0x00000160, 0x00000168,
        0x0000015c, 0x00000077, 0x00000167, 0x0004003d, 0x00000007, 0x00000169, 0x00000168, 0x00050080,
        0x00000010, 0x0000016d, 0x00000e9e, 0x0000016c, 0x00050080, 0x00000010, 0x0000016f, 0x0000016d,
        0x00000157, 0x00060041, 0x00000160, 0x00000170, 0x0000015c, 0x00000077, 0x0000016f, 0x0004003d,
        0x00000007, 0x00000171, 0x00000170, 0x00050080, 0x00000010, 0x00000175, 0x00000e9e, 0x00000174,
        0x00050080, 0x00000010, 0x00000177, 0x00000175, 0x00000157, 0x00060041, 0x00000160, 0x00000178,
        0x0000015c, 0x00000077, 0x00000177, 0x0004003d, 0x00000007, 0x00000179, 0x00000178, 0x00050080,
        0x00000010, 0x0000017c, 0x00000e9e, 0x000000cf, 0x00050080, 0x00000010, 0x0000017e, 0x0000017c,
        0x00000157, 0x00060041, 0x00000160, 0x0000017f, 0x0000015c, 0x00000077, 0x0000017e, 0x0004003d,
        0x00000007, 0x00000180, 0x0000017f, 0x00050080, 0x00000010, 0x00000184, 0x00000e9e, 0x00000183,
        0x00050080, 0x00000010, 0x00000186, 0x00000184, 0x00000157, 0x00060041, 0x00000160, 0x00000187,
        0x0000015c, 0x00000077, 0x00000186, 0x0004003d, 0x00000007, 0x00000188, 0x00000187, 0x00050084,
        0x00000010, 0x0000018b, 0x00000ec9, 0x000000cf, 0x00050080, 0x00000010, 0x0000018e, 0x0000018b,
        0x000000e0, 0x00050041, 0x00000147, 0x00000191, 0x0000012e, 0x0000018e, 0x0004003d, 0x0000012a,
        0x00000192, 0x00000191, 0x00040073, 0x00000007, 0x00000193, 0x00000192, 0x00050080, 0x00000010,
        0x00000196, 0x0000018e, 0x00000018, 0x00050041, 0x00000147, 0x00000197, 0x0000012e, 0x00000196,
        0x0004003d, 0x0000012a, 0x00000198, 0x00000197, 0x00040073, 0x00000007, 0x00000199, 0x00000198,
        0x00050080, 0x00000010, 0x0000019c, 0x0000018e, 0x000000a8, 0x00050041, 0x00000147, 0x0000019d,
        0x0000012e, 0x0000019c, 0x0004003d, 0x0000012a, 0x0000019e, 0x0000019d, 0x00040073, 0x00000007,
        0x0000019f, 0x0000019e, 0x00050080, 0x00000010, 0x000001a3, 0x0000018e, 0x000001a2, 0x00050041,
        0x00000147, 0x000001a4, 0x0000012e, 0x000001a3, 0x0004003d, 0x0000012a, 0x000001a5, 0x000001a4,
        0x00040073, 0x00000007, 0x000001a6, 0x000001a5, 0x00060041, 0x00000009, 0x000001ac, 0x000000f5,
        0x00000077, 0x00000011, 0x0004003d, 0x00000006, 0x000001ad, 0x000001ac, 0x00050051, 0x00000006,
        0x000007c0, 0x00000162, 0x00000000, 0x00050051, 0x00000006, 0x000007c2, 0x00000193, 0x00000000,
        0x0008000c, 0x00000006, 0x000007c4, 0x00000001, 0x00000032, 0x000007c0, 0x000007c2, 0x000001ad,
        0x00050051, 0x00000006, 0x000007c6, 0x00000162, 0x00000001, 0x00050051, 0x00000006, 0x000007c8,
        0x00000193, 0x00000001, 0x0008000c, 0x00000006, 0x000007ca, 0x00000001, 0x00000032, 0x000007c6,
        0x000007c8, 0x000007c4, 0x00050051, 0x00000006, 0x000007cc, 0x00000162, 0x00000002, 0x00050051,
        0x00000006, 0x000007ce, 0x00000193, 0x00000002, 0x0008000c, 0x00000006, 0x000007d0, 0x00000001,
        0x00000032, 0x000007cc, 0x000007ce, 0x000007ca, 0x00050051, 0x00000006, 0x000007d2, 0x00000162,
        0x00000003, 0x00050051, 0x00000006, 0x000007d4, 0x00000193, 0x00000003, 0x0008000c, 0x00000006,
        0x000007d6, 0x00000001, 0x00000032, 0x000007d2, 0x000007d4, 0x000007d0, 0x0003003e, 0x000001ac,
        0x000007d6, 0x00060041, 0x00000009, 0x000001b5, 0x000000f5, 0x00000077, 0x00000018, 0x0004003d,
        0x00000006, 0x000001b6, 0x000001b5, 0x00050051, 0x00000006, 0x000007dd, 0x00000199, 0x00000000,
        0x0008000c, 0x00000006, 0x000007df, 0x00000001, 0x00000032, 0x000007c0, 0x000007dd, 0x000001b6,
        0x00050051, 0x00000006, 0x000007e3, 0x00000199, 0x00000001, 0x0008000c, 0x00000006, 0x000007e5,
        0x00000001, 0x00000032, 0x000007c6, 0x000007e3, 0x000007df, 0x00050051, 0x00000006, 0x000007e9,
        0x00000199, 0x00000002, 0x0008000c, 0x00000006, 0x000007eb, 0x00000001, 0x00000032, 0x000007cc,
        0x000007e9, 0x000007e5, 0x00050051, 0x00000006, 0x000007ef, 0x00000199, 0x00000003, 0x0008000c,
        0x00000006, 0x000007f1, 0x00000001, 0x00000032, 0x000007d2, 0x000007ef, 0x000007eb, 0x0003003e,
        0x000001b5, 0x000007f1, 0x00060041, 0x00000009, 0x000001be, 0x000000f5, 0x00000077, 0x0000001f,
        0x0004003d, 0x00000006, 0x000001bf, 0x000001be, 0x00050051, 0x00000006, 0x000007f8, 0x0000019f,
        0x00000000, 0x0008000c, 0x00000006, 0x000007fa, 0x00000001, 0x00000032, 0x000007c0, 0x000007f8,
        0x000001bf, 0x00050051, 0x00000006, 0x000007fe, 0x0000019f, 0x00000001, 0x0008000c, 0x00000006,
        0x00000800, 0x00000001, 0x00000032, 0x000007c6, 0x000007fe, 0x000007fa, 0x00050051, 0x00000006,
        0x00000804, 0x0000019f, 0x00000002, 0x0008000c, 0x00000006, 0x00000806, 0x00000001, 0x00000032,
        0x000007cc, 0x00000804, 0x00000800, 0x00050051, 0x00000006, 0x0000080a, 0x0000019f, 0x00000003,
        0x0008000c, 0x00000006, 0x0000080c, 0x00000001, 0x00000032, 0x000007d2, 0x0000080a, 0x00000806,
        0x0003003e, 0x000001be, 0x0000080c, 0x00060041, 0x00000009, 0x000001c7, 0x000000f5, 0x00000077,
        0x00000026, 0x0004003d, 0x00000006, 0x000001c8, 0x000001c7, 0x00050051, 0x00000006, 0x00000813,
        0x000001a6, 0x00000000, 0x0008000c, 0x00000006, 0x00000815, 0x00000001, 0x00000032, 0x000007c0,
        0x00000813, 0x000001c8, 0x00050051, 0x00000006, 0x00000819, 0x000001a6, 0x00000001, 0x0008000c,
        0x00000006, 0x0000081b, 0x00000001, 0x00000032, 0x000007c6, 0x00000819, 0x00000815, 0x00050051,
        0x00000006, 0x0000081f, 0x000001a6, 0x00000002, 0x0008000c, 0x00000006, 0x00000821, 0x00000001,
        0x00000032, 0x000007cc, 0x0000081f, 0x0000081b, 0x00050051, 0x00000006, 0x00000825, 0x000001a6,
        0x00000003, 0x0008000c, 0x00000006, 0x00000827, 0x00000001, 0x00000032, 0x000007d2, 0x00000825,
        0x00000821, 0x0003003e, 0x000001c7, 0x00000827, 0x00060041, 0x00000009, 0x000001d0, 0x000000f5,
        0x000000a2, 0x00000011, 0x0004003d, 0x00000006, 0x000001d1, 0x000001d0, 0x00050051, 0x00000006,
        0x0000082c, 0x00000169, 0x00000000, 0x0008000c, 0x00000006, 0x00000830, 0x00000001, 0x00000032,
        0x0000082c, 0x000007c2, 0x000001d1, 0x00050051, 0x00000006, 0x00000832, 0x00000169, 0x00000001,
        0x0008000c, 0x00000006, 0x00000836, 0x00000001, 0x00000032, 0x00000832, 0x000007c8, 0x00000830,
        0x00050051, 0x00000006, 0x00000838, 0x00000169, 0x00000002, 0x0008000c, 0x00000006, 0x0000083c,
        0x00000001, 0x00000032, 0x00000838, 0x000007ce, 0x00000836, 0x00050051, 0x00000006, 0x0000083e,
        0x00000169, 0x00000003, 0x0008000c, 0x00000006, 0x00000842, 0x00000001, 0x00000032, 0x0000083e,
        0x000007d4, 0x0000083c, 0x0003003e, 0x000001d0, 0x00000842, 0x00060041, 0x00000009, 0x000001d9,
        0x000000f5, 0x000000a2, 0x00000018, 0x0004003d, 0x00000006, 0x000001da, 0x000001d9, 0x0008000c,
        0x00000006, 0x0000084b, 0x00000001, 0x00000032, 0x0000082c, 0x000007dd, 0x000001da, 0x0008000c,
        0x00000006, 0x00000851, 0x00000001, 0x00000032, 0x00000832, 0x000007e3, 0x0000084b, 0x0008000c,
        0x00000006, 0x00000857, 0x00000001, 0x00000032, 0x00000838, 0x000007e9, 0x00000851, 0x0008000c,
        0x00000006, 0x0000085d, 0x00000001, 0x00000032, 0x0000083e, 0x000007ef, 0x00000857, 0x0003003e,
        0x000001d9, 0x0000085d, 0x00060041, 0x00000009, 0x000001e2, 0x000000f5, 0x000000a2, 0x0000001f,
        0x0004003d, 0x00000006, 0x000001e3, 0x000001e2, 0x0008000c, 0x00000006, 0x00000866, 0x00000001,
        0x00000032, 0x0000082c, 0x000007f8, 0x000001e3, 0x0008000c, 0x00000006, 0x0000086c, 0x00000001,
        0x00000032, 0x00000832, 0x000007fe, 0x00000866, 0x0008000c, 0x00000006, 0x00000872, 0x00000001,
        0x00000032, 0x00000838, 0x00000804, 0x0000086c, 0x0008000c, 0x00000006, 0x00000878, 0x00000001,
        0x00000032, 0x0000083e, 0x0000080a, 0x00000872, 0x0003003e, 0x000001e2, 0x00000878, 0x00060041,
        0x00000009, 0x000001eb, 0x000000f5, 0x000000a2, 0x00000026, 0x0004003d, 0x00000006, 0x000001ec,
        0x000001eb, 0x0008000c, 0x00000006, 0x00000881, 0x00000001, 0x00000032, 0x0000082c, 0x00000813,
        0x000001ec, 0x0008000c, 0x00000006, 0x00000887, 0x00000001, 0x00000032, 0x00000832, 0x00000819,
        0x00000881, 0x0008000c, 0x00000006, 0x0000088d, 0x00000001, 0x00000032, 0x00000838, 0x0000081f,
        0x00000887, 0x0008000c, 0x00000006, 0x00000893, 0x00000001, 0x00000032, 0x0000083e, 0x00000825,
        0x0000088d, 0x0003003e, 0x000001eb, 0x00000893, 0x00060041, 0x00000009, 0x000001f4, 0x000000f5,
        0x00000065, 0x00000011, 0x0004003d, 0x00000006, 0x000001f5, 0x000001f4, 0x00050051, 0x00000006,
        0x00000898, 0x00000171, 0x00000000, 0x0008000c, 0x00000006, 0x0000089c, 0x00000001, 0x00000032,
        0x00000898, 0x000007c2, 0x000001f5, 0x00050051, 0x00000006, 0x0000089e, 0x00000171, 0x00000001,
        0x0008000c, 0x00000006, 0x000008a2, 0x00000001, 0x00000032, 0x0000089e, 0x000007c8, 0x0000089c,
        0x00050051, 0x00000006, 0x000008a4, 0x00000171, 0x00000002, 0x0008000c, 0x00000006, 0x000008a8,
        0x00000001, 0x00000032, 0x000008a4, 0x000007ce, 0x000008a2, 0x00050051, 0x00000006, 0x000008aa,
        0x00000171, 0x00000003, 0x0008000c, 0x00000006, 0x000008ae, 0x00000001, 0x00000032, 0x000008aa,
        0x000007d4, 0x000008a8, 0x0003003e, 0x000001f4, 0x000008ae, 0x00060041, 0x00000009, 0x000001fd,
        0x000000f5, 0x00000065, 0x00000018, 0x0004003d, 0x00000006, 0x000001fe, 0x000001fd, 0x0008000c,
        0x00000006, 0x000008b7, 0x00000001, 0x00000032, 0x00000898, 0x000007dd, 0x000001fe, 0x0008000c,
        0x00000006, 0x000008bd, 0x00000001, 0x00000032, 0x0000089e, 0x000007e3, 0x000008b7, 0x0008000c,
        0x00000006, 0x000008c3, 0x00000001, 0x00000032, 0x000008a4, 0x000007e9, 0x000008bd, 0x0008000c,
        0x00000006, 0x000008c9, 0x00000001, 0x00000032, 0x000008aa, 0x000007ef, 0x000008c3, 0x0003003e,
        0x000001fd, 0x000008c9, 0x00060041, 0x00000009, 0x00000206, 0x000000f5, 0x00000065, 0x0000001f,
        0x0004003d, 0x00000006, 0x00000207, 0x00000206, 0x0008000c, 0x00000006, 0x000008d2, 0x00000001,
        0x00000032, 0x00000898, 0x000007f8, 0x00000207, 0x0008000c, 0x00000006, 0x000008d8, 0x00000001,
        0x00000032, 0x0000089e, 0x000007fe, 0x000008d2, 0x0008000c, 0x00000006, 0x000008de, 0x00000001,
        0x00000032, 0x000008a4, 0x00000804, 0x000008d8, 0x0008000c, 0x00000006, 0x000008e4, 0x00000001,
        0x00000032, 0x000008aa, 0x0000080a, 0x000008de, 0x0003003e, 0x00000206, 0x000008e4, 0x00060041,
        0x00000009, 0x0000020f, 0x000000f5, 0x00000065, 0x00000026, 0x0004003d, 0x00000006, 0x00000210,
        0x0000020f, 0x0008000c, 0x00000006, 0x000008ed, 0x00000001, 0x00000032, 0x00000898, 0x00000813,
        0x00000210, 0x0008000c, 0x00000006, 0x000008f3, 0x00000001, 0x00000032, 0x0000089e, 0x00000819,
        0x000008ed, 0x0008000c, 0x00000006, 0x000008f9, 0x00000001, 0x00000032, 0x000008a4, 0x0000081f,
        0x000008f3, 0x0008000c, 0x00000006, 0x000008ff, 0x00000001, 0x00000032, 0x000008aa, 0x00000825,
        0x000008f9, 0x0003003e, 0x0000020f, 0x000008ff, 0x00060041, 0x00000009, 0x00000218, 0x000000f5,
        0x0000007c, 0x00000011, 0x0004003d, 0x00000006, 0x00000219, 0x00000218, 0x00050051, 0x00000006,
        0x00000904, 0x00000179, 0x00000000, 0x0008000c, 0x00000006, 0x00000908, 0x00000001, 0x00000032,
        0x00000904, 0x000007c2, 0x00000219, 0x00050051, 0x00000006, 0x0000090a, 0x00000179, 0x00000001,
        0x0008000c, 0x00000006, 0x0000090e, 0x00000001, 0x00000032, 0x0000090a, 0x000007c8, 0x00000908,
        0x00050051, 0x00000006, 0x00000910, 0x00000179, 0x00000002, 0x0008000c, 0x00000006, 0x00000914,
        0x00000001, 0x00000032, 0x00000910, 0x000007ce, 0x0000090e, 0x00050051, 0x00000006, 0x00000916,
        0x00000179, 0x00000003, 0x0008000c, 0x00000006, 0x0000091a, 0x00000001, 0x00000032, 0x00000916,
        0x000007d4, 0x00000914, 0x0003003e, 0x00000218, 0x0000091a, 0x00060041, 0x00000009, 0x00000221,
        0x000000f5, 0x0000007c, 0x00000018, 0x0004003d, 0x00000006, 0x00000222, 0x00000221, 0x0008000c,
        0x00000006, 0x00000923, 0x00000001, 0x00000032, 0x00000904, 0x000007dd, 0x00000222, 0x0008000c,
        0x00000006, 0x00000929, 0x00000001, 0x00000032, 0x0000090a, 0x000007e3, 0x00000923, 0x0008000c,
        0x00000006, 0x0000092f, 0x00000001, 0x00000032, 0x00000910, 0x000007e9, 0x00000929, 0x0008000c,
        0x00000006, 0x00000935, 0x00000001, 0x00000032, 0x00000916, 0x000007ef, 0x0000092f, 0x0003003e,
        0x00000221, 0x00000935, 0x00060041, 0x00000009, 0x0000022a, 0x000000f5, 0x0000007c, 0x0000001f,
        0x0004003d, 0x00000006, 0x0000022b, 0x0000022a, 0x0008000c, 0x00000006, 0x0000093e, 0x00000001,
        0x00000032, 0x00000904, 0x000007f8, 0x0000022b, 0x0008000c, 0x00000006, 0x00000944, 0x00000001,
        0x00000032, 0x0000090a, 0x000007fe, 0x0000093e, 0x0008000c, 0x00000006, 0x0000094a, 0x00000001,
        0x00000032, 0x00000910, 0x00000804, 0x00000944, 0x0008000c, 0x00000006, 0x00000950, 0x00000001,
        0x00000032, 0x00000916, 0x0000080a, 0x0000094a, 0x0003003e, 0x0000022a, 0x00000950, 0x00060041,
        0x00000009, 0x00000233, 0x000000f5, 0x0000007c, 0x00000026, 0x0004003d, 0x00000006, 0x00000234,
        0x00000233, 0x0008000c, 0x00000006, 0x00000959, 0x00000001, 0x00000032, 0x00000904, 0x00000813,
        0x00000234, 0x0008000c, 0x00000006, 0x0000095f, 0x00000001, 0x00000032, 0x0000090a, 0x00000819,
        0x00000959, 0x0008000c, 0x00000006, 0x00000965, 0x00000001, 0x00000032, 0x00000910, 0x0000081f,
        0x0000095f, 0x0008000c, 0x00000006, 0x0000096b, 0x00000001, 0x00000032, 0x00000916, 0x00000825,
        0x00000965, 0x0003003e, 0x00000233, 0x0000096b, 0x00060041, 0x00000009, 0x0000023c, 0x000000f5,
        0x0000006b, 0x00000011, 0x0004003d, 0x00000006, 0x0000023d, 0x0000023c, 0x00050051, 0x00000006,
        0x00000970, 0x00000180, 0x00000000, 0x0008000c, 0x00000006, 0x00000974, 0x00000001, 0x00000032,
        0x00000970, 0x000007c2, 0x0000023d, 0x00050051, 0x00000006, 0x00000976, 0x00000180, 0x00000001,
        0x0008000c, 0x00000006, 0x0000097a, 0x00000001, 0x00000032, 0x00000976, 0x000007c8, 0x00000974,
        0x00050051, 0x00000006, 0x0000097c, 0x00000180, 0x00000002, 0x0008000c, 0x00000006, 0x00000980,
        0x00000001, 0x00000032, 0x0000097c, 0x000007ce, 0x0000097a, 0x00050051, 0x00000006, 0x00000982,
        0x00000180, 0x00000003, 0x0008000c, 0x00000006, 0x00000986, 0x00000001, 0x00000032, 0x00000982,
        0x000007d4, 0x00000980, 0x0003003e, 0x0000023c, 0x00000986, 0x00060041, 0x00000009, 0x00000245,
        0x000000f5, 0x0000006b, 0x00000018, 0x0004003d, 0x00000006, 0x00000246, 0x00000245, 0x0008000c,
        0x00000006, 0x0000098f, 0x00000001, 0x00000032, 0x00000970, 0x000007dd, 0x00000246, 0x0008000c,
        0x00000006, 0x00000995, 0x00000001, 0x00000032, 0x00000976, 0x000007e3, 0x0000098f, 0x0008000c,
        0x00000006, 0x0000099b, 0x00000001, 0x00000032, 0x0000097c, 0x000007e9, 0x00000995, 0x0008000c,
        0x00000006, 0x000009a1, 0x00000001, 0x00000032, 0x00000982, 0x000007ef, 0x0000099b, 0x0003003e,
        0x00000245, 0x000009a1, 0x00060041, 0x00000009, 0x0000024e, 0x000000f5, 0x0000006b, 0x0000001f,
        0x0004003d, 0x00000006, 0x0000024f, 0x0000024e, 0x0008000c, 0x00000006, 0x000009aa, 0x00000001,
        0x00000032, 0x00000970, 0x000007f8, 0x0000024f, 0x0008000c, 0x00000006, 0x000009b0, 0x00000001,
        0x00000032, 0x00000976, 0x000007fe, 0x000009aa, 0x0008000c, 0x00000006, 0x000009b6, 0x00000001,
        0x00000032, 0x0000097c, 0x00000804, 0x000009b0, 0x0008000c, 0x00000006, 0x000009bc, 0x00000001,
        0x00000032, 0x00000982, 0x0000080a, 0x000009b6, 0x0003003e, 0x0000024e, 0x000009bc, 0x00060041,
        0x00000009, 0x00000257, 0x000000f5, 0x0000006b, 0x00000026, 0x0004003d, 0x00000006, 0x00000258,
        0x00000257, 0x0008000c, 0x00000006, 0x000009c5, 0x00000001, 0x00000032, 0x00000970, 0x00000813,
        0x00000258, 0x0008000c, 0x00000006, 0x000009cb, 0x00000001, 0x00000032, 0x00000976, 0x00000819,
        0x000009c5, 0x0008000c, 0x00000006, 0x000009d1, 0x00000001, 0x00000032, 0x0000097c, 0x0000081f,
        0x000009cb, 0x0008000c, 0x00000006, 0x000009d7, 0x00000001, 0x00000032, 0x00000982, 0x00000825,
        0x000009d1, 0x0003003e, 0x00000257, 0x000009d7, 0x00060041, 0x00000009, 0x00000260, 0x000000f5,
        0x00000061, 0x00000011, 0x0004003d, 0x00000006, 0x00000261, 0x00000260, 0x00050051, 0x00000006,
        0x000009dc, 0x00000188, 0x00000000, 0x0008000c, 0x00000006, 0x000009e0, 0x00000001, 0x00000032,
        0x000009dc, 0x000007c2, 0x00000261, 0x00050051, 0x00000006, 0x000009e2, 0x00000188, 0x00000001,
        0x0008000c, 0x00000006, 0x000009e6, 0x00000001, 0x00000032, 0x000009e2, 0x000007c8, 0x000009e0,
        0x00050051, 0x00000006, 0x000009e8, 0x00000188, 0x00000002, 0x0008000c, 0x00000006, 0x000009ec,
        0x00000001, 0x00000032, 0x000009e8, 0x000007ce, 0x000009e6, 0x00050051, 0x00000006, 0x000009ee,
        0x00000188, 0x00000003, 0x0008000c, 0x00000006, 0x000009f2, 0x00000001, 0x00000032, 0x000009ee,
        0x000007d4, 0x000009ec, 0x0003003e, 0x00000260, 0x000009f2, 0x00060041, 0x00000009, 0x00000269,
        0x000000f5, 0x00000061, 0x00000018, 0x0004003d, 0x00000006, 0x0000026a, 0x00000269, 0x0008000c,
        0x00000006, 0x000009fb, 0x00000001, 0x00000032, 0x000009dc, 0x000007dd, 0x0000026a, 0x0008000c,
        0x00000006, 0x00000a01, 0x00000001, 0x00000032, 0x000009e2, 0x000007e3, 0x000009fb, 0x0008000c,
        0x00000006, 0x00000a07, 0x00000001, 0x00000032, 0x000009e8, 0x000007e9, 0x00000a01, 0x0008000c,
        0x00000006, 0x00000a0d, 0x00000001, 0x00000032, 0x000009ee, 0x000007ef, 0x00000a07, 0x0003003e,
        0x00000269, 0x00000a0d, 0x00060041, 0x00000009, 0x00000272, 0x000000f5, 0x00000061, 0x0000001f,
        0x0004003d, 0x00000006, 0x00000273, 0x00000272, 0x0008000c, 0x00000006, 0x00000a16, 0x00000001,
        0x00000032, 0x000009dc, 0x000007f8, 0x00000273, 0x0008000c, 0x00000006, 0x00000a1c, 0x00000001,
        0x00000032, 0x000009e2, 0x000007fe, 0x00000a16, 0x0008000c, 0x00000006, 0x00000a22, 0x00000001,
        0x00000032, 0x000009e8, 0x00000804, 0x00000a1c, 0x0008000c, 0x00000006, 0x00000a28, 0x00000001,
        0x00000032, 0x000009ee, 0x0000080a, 0x00000a22, 0x0003003e, 0x00000272, 0x00000a28, 0x00060041,
        0x00000009, 0x0000027b, 0x000000f5, 0x00000061, 0x00000026, 0x0004003d, 0x00000006, 0x0000027c,
        0x0000027b, 0x0008000c, 0x00000006, 0x00000a31, 0x00000001, 0x00000032, 0x000009dc, 0x00000813,
        0x0000027c, 0x0008000c, 0x00000006, 0x00000a37, 0x00000001, 0x00000032, 0x000009e2, 0x00000819,
        0x00000a31, 0x0008000c, 0x00000006, 0x00000a3d, 0x00000001, 0x00000032, 0x000009e8, 0x0000081f,
        0x00000a37, 0x0008000c, 0x00000006, 0x00000a43, 0x00000001, 0x00000032, 0x000009ee, 0x00000825,
        0x00000a3d, 0x0003003e, 0x0000027b, 0x00000a43, 0x00050080, 0x00000010, 0x00000281, 0x0000018e,
        0x0000016c, 0x00050041, 0x00000147, 0x00000282, 0x0000012e, 0x00000281, 0x0004003d, 0x0000012a,
        0x00000283, 0x00000282, 0x00040073, 0x00000007, 0x00000284, 0x00000283, 0x00050080, 0x00000010,
        0x00000288, 0x0000018e, 0x00000287, 0x00050041, 0x00000147, 0x00000289, 0x0000012e, 0x00000288,
        0x0004003d, 0x0000012a, 0x0000028a, 0x00000289, 0x00040073, 0x00000007, 0x0000028b, 0x0000028a,
        0x00050080, 0x00000010, 0x0000028e, 0x0000018e, 0x00000174, 0x00050041, 0x00000147, 0x0000028f,
        0x0000012e, 0x0000028e, 0x0004003d, 0x0000012a, 0x00000290, 0x0000028f, 0x00040073, 0x00000007,
        0x00000291, 0x00000290, 0x00050080, 0x00000010, 0x00000295, 0x0000018e, 0x00000294, 0x00050041,
        0x00000147, 0x00000296, 0x0000012e, 0x00000295, 0x0004003d, 0x0000012a, 0x00000297, 0x00000296,
        0x00040073, 0x00000007, 0x00000298, 0x00000297, 0x00060041, 0x00000009, 0x0000029e, 0x000000f8,
        0x00000077, 0x00000011, 0x0004003d, 0x00000006, 0x0000029f, 0x0000029e, 0x00050051, 0x00000006,
        0x00000a4a, 0x00000284, 0x00000000, 0x0008000c, 0x00000006, 0x00000a4c, 0x00000001, 0x00000032,
        0x000007c0, 0x00000a4a, 0x0000029f, 0x00050051, 0x00000006, 0x00000a50, 0x00000284, 0x00000001,
        0x0008000c, 0x00000006, 0x00000a52, 0x00000001, 0x00000032, 0x000007c6, 0x00000a50, 0x00000a4c,
        0x00050051, 0x00000006, 0x00000a56, 0x00000284, 0x00000002, 0x0008000c, 0x00000006, 0x00000a58,
        0x00000001, 0x00000032, 0x000007cc, 0x00000a56, 0x00000a52, 0x00050051, 0x00000006, 0x00000a5c,
        0x00000284, 0x00000003, 0x0008000c, 0x00000006, 0x00000a5e, 0x00000001, 0x00000032, 0x000007d2,
        0x00000a5c, 0x00000a58, 0x0003003e, 0x0000029e, 0x00000a5e, 0x00060041, 0x00000009, 0x000002a7,
        0x000000f8, 0x00000077, 0x00000018, 0x0004003d, 0x00000006, 0x000002a8, 0x000002a7, 0x00050051,
        0x00000006, 0x00000a65, 0x0000028b, 0x00000000, 0x0008000c, 0x00000006, 0x00000a67, 0x00000001,
        0x00000032, 0x000007c0, 0x00000a65, 0x000002a8, 0x00050051, 0x00000006, 0x00000a6b, 0x0000028b,
        0x00000001, 0x0008000c, 0x00000006, 0x00000a6d, 0x00000001, 0x00000032, 0x000007c6, 0x00000a6b,
        0x00000a67, 0x00050051, 0x00000006, 0x00000a71, 0x0000028b, 0x00000002, 0x0008000c, 0x00000006,
        0x00000a73, 0x00000001, 0x00000032, 0x000007cc, 0x00000a71, 0x00000a6d, 0x00050051, 0x00000006,
        0x00000a77, 0x0000028b, 0x00000003, 0x0008000c, 0x00000006, 0x00000a79, 0x00000001, 0x00000032,
        0x000007d2, 0x00000a77, 0x00000a73, 0x0003003e, 0x000002a7, 0x00000a79, 0x00060041, 0x00000009,
        0x000002b0, 0x000000f8, 0x00000077, 0x0000001f, 0x0004003d, 0x00000006, 0x000002b1, 0x000002b0,
        0x00050051, 0x00000006, 0x00000a80, 0x00000291, 0x00000000, 0x0008000c, 0x00000006, 0x00000a82,
        0x00000001, 0x00000032, 0x000007c0, 0x00000a80, 0x000002b1, 0x00050051, 0x00000006, 0x00000a86,
        0x00000291, 0x00000001, 0x0008000c, 0x00000006, 0x00000a88, 0x00000001, 0x00000032, 0x000007c6,
        0x00000a86, 0x00000a82, 0x00050051, 0x00000006, 0x00000a8c, 0x00000291, 0x00000002, 0x0008000c,
        0x00000006, 0x00000a8e, 0x00000001, 0x00000032, 0x000007cc, 0x00000a8c, 0x00000a88, 0x00050051,
        0x00000006, 0x00000a92, 0x00000291, 0x00000003, 0x0008000c, 0x00000006, 0x00000a94, 0x00000001,
        0x00000032, 0x000007d2, 0x00000a92, 0x00000a8e, 0x0003003e, 0x000002b0, 0x00000a94, 0x00060041,
        0x00000009, 0x000002b9, 0x000000f8, 0x00000077, 0x00000026, 0x0004003d, 0x00000006, 0x000002ba,
        0x000002b9, 0x00050051, 0x00000006, 0x00000a9b, 0x00000298, 0x00000000, 0x0008000c, 0x00000006,
        0x00000a9d, 0x00000001, 0x00000032, 0x000007c0, 0x00000a9b, 0x000002ba, 0x00050051, 0x00000006,
        0x00000aa1, 0x00000298, 0x00000001, 0x0008000c, 0x00000006, 0x00000aa3, 0x00000001, 0x00000032,
        0x000007c6, 0x00000aa1, 0x00000a9d, 0x00050051, 0x00000006, 0x00000aa7, 0x00000298, 0x00000002,
        0x0008000c, 0x00000006, 0x00000aa9, 0x00000001, 0x00000032, 0x000007cc, 0x00000aa7, 0x00000aa3,
        0x00050051, 0x00000006, 0x00000aad, 0x00000298, 0x00000003, 0x0008000c, 0x00000006, 0x00000aaf,
        0x00000001, 0x00000032, 0x000007d2, 0x00000aad, 0x00000aa9, 0x0003003e, 0x000002b9, 0x00000aaf,
        0x00060041, 0x00000009, 0x000002c2, 0x000000f8, 0x000000a2, 0x00000011, 0x0004003d, 0x00000006,
        0x000002c3, 0x000002c2, 0x0008000c, 0x00000006, 0x00000ab8, 0x00000001, 0x00000032, 0x0000082c,
        0x00000a4a, 0x000002c3, 0x0008000c, 0x00000006, 0x00000abe, 0x00000001, 0x00000032, 0x00000832,
        0x00000a50, 0x00000ab8, 0x0008000c, 0x00000006, 0x00000ac4, 0x00000001, 0x00000032, 0x00000838,
        0x00000a56, 0x00000abe, 0x0008000c, 0x00000006, 0x00000aca, 0x00000001, 0x00000032, 0x0000083e,
        0x00000a5c, 0x00000ac4, 0x0003003e, 0x000002c2, 0x00000aca, 0x00060041, 0x00000009, 0x000002cb,
        0x000000f8, 0x000000a2, 0x00000018, 0x0004003d, 0x00000006, 0x000002cc, 0x000002cb, 0x0008000c,
        0x00000006, 0x00000ad3, 0x00000001, 0x00000032, 0x0000082c, 0x00000a65, 0x000002cc, 0x0008000c,
        0x00000006, 0x00000ad9, 0x00000001, 0x00000032, 0x00000832, 0x00000a6b, 0x00000ad3, 0x0008000c,
        0x00000006, 0x00000adf, 0x00000001, 0x00000032, 0x00000838, 0x00000a71, 0x00000ad9, 0x0008000c,
        0x00000006, 0x00000ae5, 0x00000001, 0x00000032, 0x0000083e, 0x00000a77, 0x00000adf, 0x0003003e,
        0x000002cb, 0x00000ae5, 0x00060041, 0x00000009, 0x000002d4, 0x000000f8, 0x000000a2, 0x0000001f,
        0x0004003d, 0x00000006, 0x000002d5, 0x000002d4, 0x0008000c, 0x00000006, 0x00000aee, 0x00000001,
        0x00000032, 0x0000082c, 0x00000a80, 0x000002d5, 0x0008000c, 0x00000006, 0x00000af4, 0x00000001,
        0x00000032, 0x00000832, 0x00000a86, 0x00000aee, 0x0008000c, 0x00000006, 0x00000afa, 0x00000001,
        0x00000032, 0x00000838, 0x00000a8c, 0x00000af4, 0x0008000c, 0x00000006, 0x00000b00, 0x00000001,
        0x00000032, 0x0000083e, 0x00000a92, 0x00000afa, 0x0003003e, 0x000002d4, 0x00000b00, 0x00060041,
        0x00000009, 0x000002dd, 0x000000f8, 0x000000a2, 0x00000026, 0x0004003d, 0x00000006, 0x000002de,
        0x000002dd, 0x0008000c, 0x00000006, 0x00000b09, 0x00000001, 0x00000032, 0x0000082c, 0x00000a9b,
        0x000002de, 0x0008000c, 0x00000006, 0x00000b0f, 0x00000001, 0x00000032, 0x00000832, 0x00000aa1,
        0x00000b09, 0x0008000c, 0x00000006, 0x00000b15, 0x00000001, 0x00000032, 0x00000838, 0x00000aa7,
        0x00000b0f, 0x0008000c, 0x00000006, 0x00000b1b, 0x00000001, 0x00000032, 0x0000083e, 0x00000aad,
        0x00000b15, 0x0003003e, 0x000002dd, 0x00000b1b, 0x00060041, 0x00000009, 0x000002e6, 0x000000f8,
        0x00000065, 0x00000011, 0x0004003d, 0x00000006, 0x000002e7, 0x000002e6, 0x0008000c, 0x00000006,
        0x00000b24, 0x00000001, 0x00000032, 0x00000898, 0x00000a4a, 0x000002e7, 0x0008000c, 0x00000006,
        0x00000b2a, 0x00000001, 0x00000032, 0x0000089e, 0x00000a50, 0x00000b24, 0x0008000c, 0x00000006,
        0x00000b30, 0x00000001, 0x00000032, 0x000008a4, 0x00000a56, 0x00000b2a, 0x0008000c, 0x00000006,
        0x00000b36, 0x00000001, 0x00000032, 0x000008aa, 0x00000a5c, 0x00000b30, 0x0003003e, 0x000002e6,
        0x00000b36, 0x00060041, 0x00000009, 0x000002ef, 0x000000f8, 0x00000065, 0x00000018, 0x0004003d,
        0x00000006, 0x000002f0, 0x000002ef, 0x0008000c, 0x00000006, 0x00000b3f, 0x00000001, 0x00000032,
        0x00000898, 0x00000a65, 0x000002f0, 0x0008000c, 0x00000006, 0x00000b45, 0x00000001, 0x00000032,
        0x0000089e, 0x00000a6b, 0x00000b3f, 0x0008000c, 0x00000006, 0x00000b4b, 0x00000001, 0x00000032,
        0x000008a4, 0x00000a71, 0x00000b45, 0x0008000c, 0x00000006, 0x00000b51, 0x00000001, 0x00000032,
        0x000008aa, 0x00000a77, 0x00000b4b, 0x0003003e, 0x000002ef, 0x00000b51, 0x00060041, 0x00000009,
        0x000002f8, 0x000000f8, 0x00000065, 0x0000001f, 0x0004003d, 0x00000006, 0x000002f9, 0x000002f8,
        0x0008000c, 0x00000006, 0x00000b5a, 0x00000001, 0x00000032, 0x00000898, 0x00000a80, 0x000002f9,
        0x0008000c, 0x00000006, 0x00000b60, 0x00000001, 0x00000032, 0x0000089e, 0x00000a86, 0x00000b5a,
        0x0008000c, 0x00000006, 0x00000b66, 0x00000001, 0x00000032, 0x000008a4, 0x00000a8c, 0x00000b60,
        0x0008000c, 0x00000006, 0x00000b6c, 0x00000001, 0x00000032, 0x000008aa, 0x00000a92, 0x00000b66,
        0x0003003e, 0x000002f8, 0x00000b6c, 0x00060041, 0x00000009, 0x00000301, 0x000000f8, 0x00000065,
        0x00000026, 0x0004003d, 0x00000006, 0x00000302, 0x00000301, 0x0008000c, 0x00000006, 0x00000b75,
        0x00000001, 0x00000032, 0x00000898, 0x00000a9b, 0x00000302, 0x0008000c, 0x00000006, 0x00000b7b,
        0x00000001, 0x00000032, 0x0000089e, 0x00000aa1, 0x00000b75, 0x0008000c, 0x00000006, 0x00000b81,
        0x00000001, 0x00000032, 0x000008a4, 0x00000aa7, 0x00000b7b, 0x0008000c, 0x00000006, 0x00000b87,
        0x00000001, 0x00000032, 0x000008aa, 0x00000aad, 0x00000b81, 0x0003003e, 0x00000301, 0x00000b87,
        0x00060041, 0x00000009, 0x0000030a, 0x000000f8, 0x0000007c, 0x00000011, 0x0004003d, 0x00000006,
        0x0000030b, 0x0000030a, 0x0008000c, 0x00000006, 0x00000b90, 0x00000001, 0x00000032, 0x00000904,
        0x00000a4a, 0x0000030b, 0x0008000c, 0x00000006, 0x00000b96, 0x00000001, 0x00000032, 0x0000090a,
        0x00000a50, 0x00000b90, 0x0008000c, 0x00000006, 0x00000b9c, 0x00000001, 0x00000032, 0x00000910,
        0x00000a56, 0x00000b96, 0x0008000c, 0x00000006, 0x00000ba2, 0x00000001, 0x00000032, 0x00000916,
        0x00000a5c, 0x00000b9c, 0x0003003e, 0x0000030a, 0x00000ba2, 0x00060041, 0x00000009, 0x00000313,
        0x000000f8, 0x0000007c, 0x00000018, 0x0004003d, 0x00000006, 0x00000314, 0x00000313, 0x0008000c,
        0x00000006, 0x00000bab, 0x00000001, 0x00000032, 0x00000904, 0x00000a65, 0x00000314, 0x0008000c,
        0x00000006, 0x00000bb1, 0x00000001, 0x00000032, 0x0000090a, 0x00000a6b, 0x00000bab, 0x0008000c,
        0x00000006, 0x00000bb7, 0x00000001, 0x00000032, 0x00000910, 0x00000a71, 0x00000bb1, 0x0008000c,
        0x00000006, 0x00000bbd, 0x00000001, 0x00000032, 0x00000916, 0x00000a77, 0x00000bb7, 0x0003003e,
        0x00000313, 0x00000bbd, 0x00060041, 0x00000009, 0x0000031c, 0x000000f8, 0x0000007c, 0x0000001f,
        0x0004003d, 0x00000006, 0x0000031d, 0x0000031c, 0x0008000c, 0x00000006, 0x00000bc6, 0x00000001,
        0x00000032, 0x00000904, 0x00000a80, 0x0000031d, 0x0008000c, 0x00000006, 0x00000bcc, 0x00000001,
        0x00000032, 0x0000090a, 0x00000a86, 0x00000bc6, 0x0008000c, 0x00000006, 0x00000bd2, 0x00000001,
        0x00000032, 0x00000910, 0x00000a8c, 0x00000bcc, 0x0008000c, 0x00000006, 0x00000bd8, 0x00000001,
        0x00000032, 0x00000916, 0x00000a92, 0x00000bd2, 0x0003003e, 0x0000031c, 0x00000bd8, 0x00060041,
        0x00000009, 0x00000325, 0x000000f8, 0x0000007c, 0x00000026, 0x0004003d, 0x00000006, 0x00000326,
        0x00000325, 0x0008000c, 0x00000006, 0x00000be1, 0x00000001, 0x00000032, 0x00000904, 0x00000a9b,
        0x00000326, 0x0008000c, 0x00000006, 0x00000be7, 0x00000001, 0x00000032, 0x0000090a, 0x00000aa1,
        0x00000be1, 0x0008000c, 0x00000006, 0x00000bed, 0x00000001, 0x00000032, 0x00000910, 0x00000aa7,
        0x00000be7, 0x0008000c, 0x00000006, 0x00000bf3, 0x00000001, 0x00000032, 0x00000916, 0x00000aad,
        0x00000bed, 0x0003003e, 0x00000325, 0x00000bf3, 0x00060041, 0x00000009, 0x0000032e, 0x000000f8,
        0x0000006b, 0x00000011, 0x0004003d, 0x00000006, 0x0000032f, 0x0000032e, 0x0008000c, 0x00000006,
        0x00000bfc, 0x00000001, 0x00000032, 0x00000970, 0x00000a4a, 0x0000032f, 0x0008000c, 0x00000006,
        0x00000c02, 0x00000001, 0x00000032, 0x00000976, 0x00000a50, 0x00000bfc, 0x0008000c, 0x00000006,
        0x00000c08, 0x00000001, 0x00000032, 0x0000097c, 0x00000a56, 0x00000c02, 0x0008000c, 0x00000006,
        0x00000c0e, 0x00000001, 0x00000032, 0x00000982, 0x00000a5c, 0x00000c08, 0x0003003e, 0x0000032e,
        0x00000c0e, 0x00060041, 0x00000009, 0x00000337, 0x000000f8, 0x0000006b, 0x00000018, 0x0004003d,
        0x00000006, 0x00000338, 0x00000337, 0x0008000c, 0x00000006, 0x00000c17, 0x00000001, 0x00000032,
        0x00000970, 0x00000a65, 0x00000338, 0x0008000c, 0x00000006, 0x00000c1d, 0x00000001, 0x00000032,
        0x00000976, 0x00000a6b, 0x00000c17, 0x0008000c, 0x00000006, 0x00000c23, 0x00000001, 0x00000032,
        0x0000097c, 0x00000a71, 0x00000c1d, 0x0008000c, 0x00000006, 0x00000c29, 0x00000001, 0x00000032,
        0x00000982, 0x00000a77, 0x00000c23, 0x0003003e, 0x00000337, 0x00000c29, 0x00060041, 0x00000009,
        0x00000340, 0x000000f8, 0x0000006b, 0x0000001f, 0x0004003d, 0x00000006, 0x00000341, 0x00000340,
        0x0008000c, 0x00000006, 0x00000c32, 0x00000001, 0x00000032, 0x00000970, 0x00000a80, 0x00000341,
        0x0008000c, 0x00000006, 0x00000c38, 0x00000001, 0x00000032, 0x00000976, 0x00000a86, 0x00000c32,
        0x0008000c, 0x00000006, 0x00000c3e, 0x00000001, 0x00000032, 0x0000097c, 0x00000a8c, 0x00000c38,
        0x0008000c, 0x00000006, 0x00000c44, 0x00000001, 0x00000032, 0x00000982, 0x00000a92, 0x00000c3e,
        0x0003003e, 0x00000340, 0x00000c44, 0x00060041, 0x00000009, 0x00000349, 0x000000f8, 0x0000006b,
        0x00000026, 0x0004003d, 0x00000006, 0x0000034a, 0x00000349, 0x0008000c, 0x00000006, 0x00000c4d,
        0x00000001, 0x00000032, 0x00000970, 0x00000a9b, 0x0000034a, 0x0008000c, 0x00000006, 0x00000c53,
        0x00000001, 0x00000032, 0x00000976, 0x00000aa1, 0x00000c4d, 0x0008000c, 0x00000006, 0x00000c59,
        0x00000001, 0x00000032, 0x0000097c, 0x00000aa7, 0x00000c53, 0x0008000c, 0x00000006, 0x00000c5f,
        0x00000001, 0x00000032, 0x00000982, 0x00000aad, 0x00000c59, 0x0003003e, 0x00000349, 0x00000c5f,
        0x00060041, 0x00000009, 0x00000352, 0x000000f8, 0x00000061, 0x00000011, 0x0004003d, 0x00000006,
        0x00000353, 0x00000352, 0x0008000c, 0x00000006, 0x00000c68, 0x00000001, 0x00000032, 0x000009dc,
        0x00000a4a, 0x00000353, 0x0008000c, 0x00000006, 0x00000c6e, 0x00000001, 0x00000032, 0x000009e2,
        0x00000a50, 0x00000c68, 0x0008000c, 0x00000006, 0x00000c74, 0x00000001, 0x00000032, 0x000009e8,
        0x00000a56, 0x00000c6e, 0x0008000c, 0x00000006, 0x00000c7a, 0x00000001, 0x00000032, 0x000009ee,
        0x00000a5c, 0x00000c74, 0x0003003e, 0x00000352, 0x00000c7a, 0x00060041, 0x00000009, 0x0000035b,
        0x000000f8, 0x00000061, 0x00000018, 0x0004003d, 0x00000006, 0x0000035c, 0x0000035b, 0x0008000c,
        0x00000006, 0x00000c83, 0x00000001, 0x00000032, 0x000009dc, 0x00000a65, 0x0000035c, 0x0008000c,
        0x00000006, 0x00000c89, 0x00000001, 0x00000032, 0x000009e2, 0x00000a6b, 0x00000c83, 0x0008000c,
        0x00000006, 0x00000c8f, 0x00000001, 0x00000032, 0x000009e8, 0x00000a71, 0x00000c89, 0x0008000c,
        0x00000006, 0x00000c95, 0x00000001, 0x00000032, 0x000009ee, 0x00000a77, 0x00000c8f, 0x0003003e,
        0x0000035b, 0x00000c95, 0x00060041, 0x00000009, 0x00000364, 0x000000f8, 0x00000061, 0x0000001f,
        0x0004003d, 0x00000006, 0x00000365, 0x00000364, 0x0008000c, 0x00000006, 0x00000c9e, 0x00000001,
        0x00000032, 0x000009dc, 0x00000a80, 0x00000365, 0x0008000c, 0x00000006, 0x00000ca4, 0x00000001,
        0x00000032, 0x000009e2, 0x00000a86, 0x00000c9e, 0x0008000c, 0x00000006, 0x00000caa, 0x00000001,
        0x00000032, 0x000009e8, 0x00000a8c, 0x00000ca4, 0x0008000c, 0x00000006, 0x00000cb0, 0x00000001,
        0x00000032, 0x000009ee, 0x00000a92, 0x00000caa, 0x0003003e, 0x00000364, 0x00000cb0, 0x00060041,
        0x00000009, 0x0000036d, 0x000000f8, 0x00000061, 0x00000026, 0x0004003d, 0x00000006, 0x0000036e,
        0x0000036d, 0x0008000c, 0x00000006, 0x00000cb9, 0x00000001, 0x00000032, 0x000009dc, 0x00000a9b,
        0x0000036e, 0x0008000c, 0x00000006, 0x00000cbf, 0x00000001, 0x00000032, 0x000009e2, 0x00000aa1,
        0x00000cb9, 0x0008000c, 0x00000006, 0x00000cc5, 0x00000001, 0x00000032, 0x000009e8, 0x00000aa7,
        0x00000cbf, 0x0008000c, 0x00000006, 0x00000ccb, 0x00000001, 0x00000032, 0x000009ee, 0x00000aad,
        0x00000cc5, 0x0003003e, 0x0000036d, 0x00000ccb, 0x00050080, 0x00000010, 0x00000372, 0x00000ec9,
        0x000000a2, 0x000200f9, 0x0000014d, 0x000200f8, 0x0000014f, 0x000400e0, 0x0000001f, 0x0000001f,
        0x0000014b, 0x000200f9, 0x00000101, 0x000200f8, 0x00000101, 0x00050080, 0x00000010, 0x00000374,
        0x00000ea8, 0x000000a2, 0x000200f9, 0x000000fe, 0x000200f8, 0x00000100, 0x00050084, 0x00000010,
        0x00000378, 0x00000070, 0x00000116, 0x00050080, 0x00000010, 0x00000379, 0x00000ea0, 0x00000378,
        0x000500b2, 0x00000058, 0x00000380, 0x00000379, 0x00000082, 0x000500a7, 0x00000058, 0x00000381,
        0x0000007a, 0x00000380, 0x000300f7, 0x00000384, 0x00000000, 0x000400fa, 0x0000007a, 0x00000383,
        0x00000384, 0x000200f8, 0x00000383, 0x00050080, 0x00000010, 0x00000386, 0x00000379, 0x00000018,
        0x000500b2, 0x00000058, 0x00000388, 0x00000386, 0x00000082, 0x000200f9, 0x00000384, 0x000200f8,
        0x00000384, 0x000700f5, 0x00000058, 0x00000389, 0x0000007a, 0x00000100, 0x00000388, 0x00000383,
        0x000300f7, 0x0000038c, 0x00000000, 0x000400fa, 0x0000007a, 0x0000038b, 0x0000038c, 0x000200f8,
        0x0000038b, 0x00050080, 0x00000010, 0x0000038e, 0x00000379, 0x0000001f, 0x000500b2, 0x00000058,
        0x00000390, 0x0000038e, 0x00000082, 0x000200f9, 0x0000038c, 0x000200f8, 0x0000038c, 0x000700f5,
        0x00000058, 0x00000391, 0x0000007a, 0x00000384, 0x00000390, 0x0000038b, 0x000300f7, 0x00000394,
        0x00000000, 0x000400fa, 0x0000007a, 0x00000393, 0x00000394, 0x000200f8, 0x00000393, 0x00050080,
        0x00000010, 0x00000396, 0x00000379, 0x00000026, 0x000500b2, 0x00000058, 0x00000398, 0x00000396,
        0x00000082, 0x000200f9, 0x00000394, 0x000200f8, 0x00000394, 0x000700f5, 0x00000058, 0x00000399,
        0x0000007a, 0x0000038c, 0x00000398, 0x00000393, 0x00070050, 0x0000037a, 0x0000039a, 0x00000381,
        0x00000389, 0x00000391, 0x00000399, 0x000300f7, 0x0000039e, 0x00000000, 0x000400fa, 0x0000007a,
        0x0000039d, 0x0000039e, 0x000200f8, 0x0000039d, 0x00050080, 0x00000010, 0x000003a1, 0x00000379,
        0x000003a0, 0x000500b2, 0x00000058, 0x000003a3, 0x000003a1, 0x00000082, 0x000200f9, 0x0000039e,
        0x000200f8, 0x0000039e, 0x000700f5, 0x00000058, 0x000003a4, 0x0000007a, 0x00000394, 0x000003a3,
        0x0000039d, 0x000300f7, 0x000003a7, 0x00000000, 0x000400fa, 0x0000007a, 0x000003a6, 0x000003a7,
        0x000200f8, 0x000003a6, 0x00050080, 0x00000010, 0x000003aa, 0x00000379, 0x000003a9, 0x000500b2,
        0x00000058, 0x000003ac, 0x000003aa, 0x00000082, 0x000200f9, 0x000003a7, 0x000200f8, 0x000003a7,
        0x000700f5, 0x00000058, 0x000003ad, 0x0000007a, 0x0000039e, 0x000003ac, 0x000003a6, 0x000300f7,
        0x000003b0, 0x00000000, 0x000400fa, 0x0000007a, 0x000003af, 0x000003b0, 0x000200f8, 0x000003af,
        0x00050080, 0x00000010, 0x000003b2, 0x00000379, 0x00000050, 0x000500b2, 0x00000058, 0x000003b4,
        0x000003b2, 0x00000082, 0x000200f9, 0x000003b0, 0x000200f8, 0x000003b0, 0x000700f5, 0x00000058,
        0x000003b5, 0x0000007a, 0x000003a7, 0x000003b4, 0x000003af, 0x000300f7, 0x000003b8, 0x00000000,
        0x000400fa, 0x0000007a, 0x000003b7, 0x000003b8, 0x000200f8, 0x000003b7, 0x00050080, 0x00000010,
        0x000003ba, 0x00000379, 0x000000d9, 0x000500b2, 0x00000058, 0x000003bc, 0x000003ba, 0x00000082,
        0x000200f9, 0x000003b8, 0x000200f8, 0x000003b8, 0x000700f5, 0x00000058, 0x000003bd, 0x0000007a,
        0x000003b0, 0x000003bc, 0x000003b7, 0x00070050, 0x0000037a, 0x000003be, 0x000003a4, 0x000003ad,
        0x000003b5, 0x000003bd, 0x000200f9, 0x000003c0, 0x000200f8, 0x000003c0, 0x000700f5, 0x00000010,
        0x00000eab, 0x00000011, 0x000003b8, 0x00000476, 0x000003c3, 0x000500b0, 0x00000058, 0x000003c6,
        0x00000eab, 0x00000050, 0x000400f6, 0x000003c2, 0x000003c3, 0x00000000, 0x000400fa, 0x000003c6,
        0x000003c1, 0x000003c2, 0x000200f8, 0x000003c1, 0x00050041, 0x00000008, 0x000003ca, 0x000000f5,
        0x00000eab, 0x0004003d, 0x00000007, 0x000003cb, 0x000003ca, 0x00050041, 0x000003cc, 0x000003cd,
        0x00000047, 0x0000006b, 0x0004003d, 0x00000006, 0x000003ce, 0x000003cd, 0x0005008e, 0x00000007,
        0x000003cf, 0x000003cb, 0x000003ce, 0x000600a9, 0x00000007, 0x000003d1, 0x0000039a, 0x000003cf,
        0x000003c8, 0x00050041, 0x00000008, 0x000003d4, 0x000000f8, 0x00000eab, 0x0004003d, 0x00000007,
        0x000003d5, 0x000003d4, 0x0005008e, 0x00000007, 0x000003d8, 0x000003d5, 0x000003ce, 0x000600a9,
        0x00000007, 0x000003da, 0x000003be, 0x000003d8, 0x000003c8, 0x00050051, 0x00000006, 0x000003dd,
        0x000003d1, 0x00000000, 0x00050051, 0x00000006, 0x000003df, 0x000003d1, 0x00000001, 0x0007000c,
        0x00000006, 0x000003e0, 0x00000001, 0x00000028, 0x000003dd, 0x000003df, 0x00050051, 0x00000006,
        0x000003e2, 0x000003d1, 0x00000002, 0x00050051, 0x00000006, 0x000003e4, 0x000003d1, 0x00000003,
        0x0007000c, 0x00000006, 0x000003e5, 0x00000001, 0x00000028, 0x000003e2, 0x000003e4, 0x0007000c,
        0x00000006, 0x000003e6, 0x00000001, 0x00000028, 0x000003e0, 0x000003e5, 0x00050051, 0x00000006,
        0x000003e8, 0x000003da, 0x00000000, 0x00050051, 0x00000006, 0x000003ea, 0x000003da, 0x00000001,
        0x0007000c, 0x00000006, 0x000003eb, 0x00000001, 0x00000028, 0x000003e8, 0x000003ea, 0x00050051,
        0x00000006, 0x000003ed, 0x000003da, 0x00000002, 0x00050051, 0x00000006, 0x000003ef, 0x000003da,
        0x00000003, 0x0007000c, 0x00000006, 0x000003f0, 0x00000001, 0x00000028, 0x000003ed, 0x000003ef,
        0x0007000c, 0x00000006, 0x000003f1, 0x00000001, 0x00000028, 0x000003eb, 0x000003f0, 0x0007000c,
        0x00000006, 0x000003f2, 0x00000001, 0x00000028, 0x000003e6, 0x000003f1, 0x0006015a, 0x00000006,
        0x000003f5, 0x00000026, 0x000003f2, 0x00000018, 0x0007000c, 0x00000006, 0x000003f6, 0x00000001,
        0x00000028, 0x000003f2, 0x000003f5, 0x0006015a, 0x00000006, 0x000003f9, 0x00000026, 0x000003f6,
        0x0000001f, 0x0007000c, 0x00000006, 0x000003fa, 0x00000001, 0x00000028, 0x000003f6, 0x000003f9,
        0x0006015a, 0x00000006, 0x000003fd, 0x00000026, 0x000003fa, 0x000003a0, 0x0007000c, 0x00000006,
        0x000003fe, 0x00000001, 0x00000028, 0x000003fa, 0x000003fd, 0x0006015a, 0x00000006, 0x00000401,
        0x00000026, 0x000003fe, 0x00000116, 0x0007000c, 0x00000006, 0x00000402, 0x00000001, 0x00000028,
        0x000003fe, 0x00000401, 0x00050041, 0x00000009, 0x00000405, 0x000000b6, 0x00000eab, 0x0004003d,
        0x00000006, 0x00000406, 0x00000405, 0x0007000c, 0x00000006, 0x00000408, 0x00000001, 0x00000028,
        0x00000406, 0x00000402, 0x0004003d, 0x00000006, 0x0000040c, 0x00000405, 0x000500ba, 0x00000058,
        0x0000040e, 0x0000040c, 0x0000040d, 0x000500ba, 0x00000058, 0x00000410, 0x00000408, 0x0000040d,
        0x000500a7, 0x00000058, 0x00000411, 0x0000040e, 0x00000410, 0x000300f7, 0x00000414, 0x00000000,
        0x000400fa, 0x00000411, 0x00000413, 0x0000041b, 0x000200f8, 0x00000413, 0x0004003d, 0x00000006,
        0x00000417, 0x00000405, 0x00050083, 0x00000006, 0x00000419, 0x00000417, 0x00000408, 0x0006000c,
        0x00000006, 0x0000041a, 0x00000001, 0x0000001b, 0x00000419, 0x000200f9, 0x00000414, 0x000200f8,
        0x0000041b, 0x000200f9, 0x00000414, 0x000200f8, 0x00000414, 0x000700f5, 0x00000006, 0x00000ec6,
        0x0000041a, 0x00000413, 0x000000bc, 0x0000041b, 0x00070050, 0x00000007, 0x00000420, 0x00000408,
        0x00000408, 0x00000408, 0x00000408, 0x00050083, 0x00000007, 0x00000421, 0x000003d1, 0x00000420,
        0x0006000c, 0x00000007, 0x00000422, 0x00000001, 0x0000001b, 0x00000421, 0x000600a9, 0x00000007,
        0x00000424, 0x0000039a, 0x00000422, 0x000000c2, 0x00050083, 0x00000007, 0x00000429, 0x000003da,
        0x00000420, 0x0006000c, 0x00000007, 0x0000042a, 0x00000001, 0x0000001b, 0x00000429, 0x000600a9,
        0x00000007, 0x0000042c, 0x000003be, 0x0000042a, 0x000000c2, 0x00050051, 0x00000006, 0x0000042f,
        0x00000424, 0x00000000, 0x00050051, 0x00000006, 0x00000431, 0x00000424, 0x00000001, 0x00050081,
        0x00000006, 0x00000432, 0x0000042f, 0x00000431, 0x00050051, 0x00000006, 0x00000434, 0x00000424,
        0x00000002, 0x00050051, 0x00000006, 0x00000436, 0x00000424, 0x00000003, 0x00050081, 0x00000006,
        0x00000437, 0x00000434, 0x00000436, 0x00050081, 0x00000006, 0x00000438, 0x00000432, 0x00000437,
        0x00050051, 0x00000006, 0x0000043a, 0x0000042c, 0x00000000, 0x00050051, 0x00000006, 0x0000043c,
        0x0000042c, 0x00000001, 0x00050081, 0x00000006, 0x0000043d, 0x0000043a, 0x0000043c, 0x00050051,
        0x00000006, 0x0000043f, 0x0000042c, 0x00000002, 0x00050051, 0x00000006, 0x00000441, 0x0000042c,
        0x00000003, 0x00050081, 0x00000006, 0x00000442, 0x0000043f, 0x00000441, 0x00050081, 0x00000006,
        0x00000443, 0x0000043d, 0x00000442, 0x00050081, 0x00000006, 0x00000444, 0x00000438, 0x00000443,
        0x0006015a, 0x00000006, 0x00000446, 0x00000026, 0x00000444, 0x00000018, 0x00050081, 0x00000006,
        0x00000448, 0x00000444, 0x00000446, 0x0006015a, 0x00000006, 0x0000044a, 0x00000026, 0x00000448,
        0x0000001f, 0x00050081, 0x00000006, 0x0000044c, 0x00000448, 0x0000044a, 0x0006015a, 0x00000006,
        0x0000044e, 0x00000026, 0x0000044c, 0x000003a0, 0x00050081, 0x00000006, 0x00000450, 0x0000044c,
        0x0000044e, 0x0006015a, 0x00000006, 0x00000452, 0x00000026, 0x00000450, 0x00000116, 0x00050081,
        0x00000006, 0x00000454, 0x00000450, 0x00000452, 0x0003003e, 0x00000405, 0x00000408, 0x00050041,
        0x00000009, 0x0000045a, 0x000000ba, 0x00000eab, 0x0004003d, 0x00000006, 0x0000045b, 0x0000045a,
        0x00050085, 0x00000006, 0x0000045d, 0x0000045b, 0x00000ec6, 0x00050081, 0x00000006, 0x0000045f,
        0x0000045d, 0x00000454, 0x0003003e, 0x0000045a, 0x0000045f, 0x00050041, 0x00000008, 0x00000463,
        0x000000c0, 0x00000eab, 0x0004003d, 0x00000007, 0x00000464, 0x00000463, 0x0005008e, 0x00000007,
        0x00000465, 0x00000464, 0x00000ec6, 0x0003003e, 0x00000463, 0x00000465, 0x00050041, 0x00000008,
        0x00000469, 0x000000c4, 0x00000eab, 0x0004003d, 0x00000007, 0x0000046a, 0x00000469, 0x0005008e,
        0x00000007, 0x0000046b, 0x0000046a, 0x00000ec6, 0x0003003e, 0x00000469, 0x0000046b, 0x00050041,
        0x00000008, 0x00000470, 0x0000046d, 0x00000eab, 0x0003003e, 0x00000470, 0x00000424, 0x00050041,
        0x00000008, 0x00000474, 0x00000471, 0x00000eab, 0x0003003e, 0x00000474, 0x0000042c, 0x000200f9,
        0x000003c3, 0x000200f8, 0x000003c3, 0x00050080, 0x00000010, 0x00000476, 0x00000eab, 0x000000a2,
        0x000200f9, 0x000003c0, 0x000200f8, 0x000003c2, 0x000200f9, 0x00000478, 0x000200f8, 0x00000478,
        0x000700f5, 0x00000010, 0x00000eac, 0x00000011, 0x000003c2, 0x00000750, 0x0000047b, 0x000500b0,
        0x00000058, 0x0000047e, 0x00000eac, 0x000003a0, 0x000400f6, 0x0000047a, 0x0000047b, 0x00000002,
        0x000400fa, 0x0000047e, 0x00000479, 0x0000047a, 0x000200f8, 0x00000479, 0x00050084, 0x00000010,
        0x00000482, 0x00000eac, 0x000000a8, 0x00050080, 0x00000010, 0x00000483, 0x00000ea0, 0x00000482,
        0x000500ae, 0x00000058, 0x00000486, 0x00000483, 0x00000e9d, 0x000300f7, 0x00000488, 0x00000000,
        0x000400fa, 0x00000486, 0x00000487, 0x00000488, 0x000200f8, 0x00000487, 0x000200f9, 0x0000047a,
        0x000200f8, 0x00000488, 0x000500c2, 0x00000010, 0x0000048b, 0x00000070, 0x00000065, 0x000500aa,
        0x00000058, 0x0000048d, 0x0000048b, 0x00000eac, 0x000300f7, 0x0000048f, 0x00000000, 0x000400fa,
        0x0000048d, 0x0000048e, 0x0000048f, 0x000200f8, 0x0000048e, 0x000500c7, 0x00000010, 0x00000492,
        0x00000037, 0x00000026, 0x00050084, 0x00000010, 0x00000493, 0x00000492, 0x0000001f, 0x000200f9,
        0x00000495, 0x000200f8, 0x00000495, 0x000700f5, 0x00000010, 0x00000eb6, 0x00000011, 0x0000048e,
        0x000004b3, 0x00000496, 0x000500b0, 0x00000058, 0x0000049b, 0x00000eb6, 0x00000050, 0x000400f6,
        0x00000497, 0x00000496, 0x00000000, 0x000400fa, 0x0000049b, 0x00000496, 0x00000497, 0x000200f8,
        0x00000496, 0x00050080, 0x00000010, 0x000004a3, 0x0000009b, 0x00000eb6, 0x00050041, 0x00000008,
        0x000004a5, 0x0000046d, 0x00000eb6, 0x0004003d, 0x00000007, 0x000004a6, 0x000004a5, 0x00060041,
        0x000004a7, 0x000004a8, 0x0000049f, 0x00000493, 0x000004a3, 0x0003003e, 0x000004a8, 0x000004a6,
        0x00050080, 0x00000010, 0x000004aa, 0x00000493, 0x00000018, 0x00050041, 0x00000008, 0x000004af,
        0x00000471, 0x00000eb6, 0x0004003d, 0x00000007, 0x000004b0, 0x000004af, 0x00060041, 0x000004a7,
        0x000004b1, 0x0000049f, 0x000004aa, 0x000004a3, 0x0003003e, 0x000004b1, 0x000004b0, 0x00050080,
        0x00000010, 0x000004b3, 0x00000eb6, 0x000000a2, 0x000200f9, 0x00000495, 0x000200f8, 0x00000497,
        0x000200f9, 0x0000048f, 0x000200f8, 0x0000048f, 0x000500c2, 0x00000010, 0x000004b6, 0x00000483,
        0x00000065, 0x00050080, 0x00000010, 0x000004b8, 0x000004b6, 0x000000da, 0x00050084, 0x00000010,
        0x000004bc, 0x000000da, 0x000003a0, 0x00050080, 0x00000010, 0x000004bd, 0x00000483, 0x000004bc,
        0x00050084, 0x00000010, 0x000004c1, 0x000000dd, 0x000003a0, 0x00050080, 0x00000010, 0x000004c2,
        0x000000d0, 0x000004c1, 0x00050080, 0x00000010, 0x000004cb, 0x000004bd, 0x00000026, 0x000500b0,
        0x00000058, 0x000004ce, 0x000004cb, 0x00000067, 0x000300f7, 0x000004d0, 0x00000000, 0x000400fa,
        0x000004ce, 0x000004cf, 0x000004ef, 0x000200f8, 0x000004cf, 0x00050084, 0x00000010, 0x000004d4,
        0x000004c2, 0x00000063, 0x00050080, 0x00000010, 0x000004d6, 0x000004d4, 0x000004b8, 0x00060041,
        0x00000144, 0x000004dc, 0x000004da, 0x00000077, 0x000004d6, 0x0004003d, 0x0000012a, 0x000004dd,
        0x000004dc, 0x00050080, 0x00000010, 0x000004e0, 0x000004d6, 0x00000063, 0x00060041, 0x00000144,
        0x000004e1, 0x000004da, 0x00000077, 0x000004e0, 0x0004003d, 0x0000012a, 0x000004e2, 0x000004e1,
        0x00050084, 0x00000010, 0x000004e5, 0x0000001f, 0x00000063, 0x00050080, 0x00000010, 0x000004e6,
        0x000004d6, 0x000004e5, 0x00060041, 0x00000144, 0x000004e7, 0x000004da, 0x00000077, 0x000004e6,
        0x0004003d, 0x0000012a, 0x000004e8, 0x000004e7, 0x00050084, 0x00000010, 0x000004eb, 0x00000026,
        0x00000063, 0x00050080, 0x00000010, 0x000004ec, 0x000004d6, 0x000004eb, 0x00060041, 0x00000144,
        0x000004ed, 0x000004da, 0x00000077, 0x000004ec, 0x0004003d, 0x0000012a, 0x000004ee, 0x000004ed,
        0x000200f9, 0x000004d0, 0x000200f8, 0x000004ef, 0x000500b0, 0x00000058, 0x000004f3, 0x000004bd,
        0x00000067, 0x000300f7, 0x000004f5, 0x00000000, 0x000400fa, 0x000004f3, 0x000004f4, 0x000004f5,
        0x000200f8, 0x000004f4, 0x00050084, 0x00000010, 0x000004f9, 0x000004c2, 0x00000063, 0x00050080,
        0x00000010, 0x000004fb, 0x000004f9, 0x000004b8, 0x00050080, 0x00000010, 0x000004ff, 0x000004bd,
        0x00000018, 0x000500b0, 0x00000058, 0x00000502, 0x000004ff, 0x00000067, 0x00050080, 0x00000010,
        0x00000504, 0x000004bd, 0x0000001f, 0x000500b0, 0x00000058, 0x00000507, 0x00000504, 0x00000067,
        0x00070050, 0x0000037a, 0x00000509, 0x000004fd, 0x00000502, 0x00000507, 0x00000508, 0x00060041,
        0x00000144, 0x0000050b, 0x000004da, 0x00000077, 0x000004fb, 0x0004003d, 0x0000012a, 0x0000050c,
        0x0000050b, 0x000600a9, 0x0000012a, 0x0000050e, 0x00000509, 0x0000050c, 0x000004c6, 0x00050080,
        0x00000010, 0x00000511, 0x000004fb, 0x00000063, 0x00060041, 0x00000144, 0x00000512, 0x000004da,
        0x00000077, 0x00000511, 0x0004003d, 0x0000012a, 0x00000513, 0x00000512, 0x000600a9, 0x0000012a,
        0x00000515, 0x00000509, 0x00000513, 0x000004c6, 0x00050084, 0x00000010, 0x00000518, 0x0000001f,
        0x00000063, 0x00050080, 0x00000010, 0x00000519, 0x000004fb, 0x00000518, 0x00060041, 0x00000144,
        0x0000051a, 0x000004da, 0x00000077, 0x00000519, 0x0004003d, 0x0000012a, 0x0000051b, 0x0000051a,
        0x000600a9, 0x0000012a, 0x0000051d, 0x00000509, 0x0000051b, 0x000004c6, 0x00050084, 0x00000010,
        0x00000520, 0x00000026, 0x00000063, 0x00050080, 0x00000010, 0x00000521, 0x000004fb, 0x00000520,
        0x00060041, 0x00000144, 0x00000522, 0x000004da, 0x00000077, 0x00000521, 0x0004003d, 0x0000012a,
        0x00000523, 0x00000522, 0x000600a9, 0x0000012a, 0x00000525, 0x00000509, 0x00000523, 0x000004c6,
        0x000200f9, 0x000004f5, 0x000200f8, 0x000004f5, 0x000700f5, 0x0000012a, 0x00000ebe, 0x000004c6,
        0x000004ef, 0x00000525, 0x000004f4, 0x000700f5, 0x0000012a, 0x00000ebc, 0x000004c6, 0x000004ef,
        0x0000051d, 0x000004f4, 0x000700f5, 0x0000012a, 0x00000eba, 0x000004c6, 0x000004ef, 0x00000515,
        0x000004f4, 0x000700f5, 0x0000012a, 0x00000eb8, 0x000004c6, 0x000004ef, 0x0000050e, 0x000004f4,
        0x000200f9, 0x000004d0, 0x000200f8, 0x000004d0, 0x000700f5, 0x0000012a, 0x00000ebd, 0x000004ee,
        0x000004cf, 0x00000ebe, 0x000004f5, 0x000700f5, 0x0000012a, 0x00000ebb, 0x000004e8, 0x000004cf,
        0x00000ebc, 0x000004f5, 0x000700f5, 0x0000012a, 0x00000eb9, 0x000004e2, 0x000004cf, 0x00000eba,
        0x000004f5, 0x000700f5, 0x0000012a, 0x00000eb7, 0x000004dd, 0x000004cf, 0x00000eb8, 0x000004f5,
        0x00050084, 0x00000010, 0x00000528, 0x000000da, 0x000000cf, 0x00050080, 0x00000010, 0x0000052b,
        0x00000528, 0x000000dd, 0x00050051, 0x00000129, 0x0000052e, 0x00000eb7, 0x00000000, 0x00050051,
        0x00000129, 0x00000530, 0x00000eb9, 0x00000000, 0x00050051, 0x00000129, 0x00000532, 0x00000ebb,
        0x00000000, 0x00050051, 0x00000129, 0x00000534, 0x00000ebd, 0x00000000, 0x00070050, 0x0000012a,
        0x00000535, 0x0000052e, 0x00000530, 0x00000532, 0x00000534, 0x00050041, 0x00000147, 0x00000536,
        0x0000012e, 0x0000052b, 0x0003003e, 0x00000536, 0x00000535, 0x00050080, 0x00000010, 0x00000538,
        0x00000528, 0x000000a8, 0x00050080, 0x00000010, 0x0000053a, 0x00000538, 0x000000dd, 0x00050051,
        0x00000129, 0x0000053c, 0x00000eb7, 0x00000001, 0x00050051, 0x00000129, 0x0000053e, 0x00000eb9,
        0x00000001, 0x00050051, 0x00000129, 0x00000540, 0x00000ebb, 0x00000001, 0x00050051, 0x00000129,
        0x00000542, 0x00000ebd, 0x00000001, 0x00070050, 0x0000012a, 0x00000543, 0x0000053c, 0x0000053e,
        0x00000540, 0x00000542, 0x00050041, 0x00000147, 0x00000544, 0x0000012e, 0x0000053a, 0x0003003e,
        0x00000544, 0x00000543, 0x00050080, 0x00000010, 0x00000546, 0x00000528, 0x0000016c, 0x00050080,
        0x00000010, 0x00000548, 0x00000546, 0x000000dd, 0x00050051, 0x00000129, 0x0000054a, 0x00000eb7,
        0x00000002, 0x00050051, 0x00000129, 0x0000054c, 0x00000eb9, 0x00000002, 0x00050051, 0x00000129,
        0x0000054e, 0x00000ebb, 0x00000002, 0x00050051, 0x00000129, 0x00000550, 0x00000ebd, 0x00000002,
        0x00070050, 0x0000012a, 0x00000551, 0x0000054a, 0x0000054c, 0x0000054e, 0x00000550, 0x00050041,
        0x00000147, 0x00000552, 0x0000012e, 0x00000548, 0x0003003e, 0x00000552, 0x00000551, 0x00050080,
        0x00000010, 0x00000554, 0x00000528, 0x00000174, 0x00050080, 0x00000010, 0x00000556, 0x00000554,
        0x000000dd, 0x00050051, 0x00000129, 0x00000558, 0x00000eb7, 0x00000003, 0x00050051, 0x00000129,
        0x0000055a, 0x00000eb9, 0x00000003, 0x00050051, 0x00000129, 0x0000055c, 0x00000ebb, 0x00000003,
        0x00050051, 0x00000129, 0x0000055e, 0x00000ebd, 0x00000003, 0x00070050, 0x0000012a, 0x0000055f,
        0x00000558, 0x0000055a, 0x0000055c, 0x0000055e, 0x00050041, 0x00000147, 0x00000560, 0x0000012e,
        0x00000556, 0x0003003e, 0x00000560, 0x0000055f, 0x000400e0, 0x0000001f, 0x0000001f, 0x0000014b,
        0x000200f9, 0x00000562, 0x000200f8, 0x00000562, 0x000700f5, 0x00000010, 0x00000ebf, 0x00000011,
        0x000004d0, 0x0000074e, 0x00000563, 0x000500b0, 0x00000058, 0x00000568, 0x00000ebf, 0x00000116,
        0x000400f6, 0x00000564, 0x00000563, 0x00000002, 0x000400fa, 0x00000568, 0x00000563, 0x00000564,
        0x000200f8, 0x00000563, 0x00060041, 0x000004a7, 0x0000056c, 0x0000049f, 0x00000ebf, 0x0000009b,
        0x0004003d, 0x00000007, 0x0000056d, 0x0000056c, 0x00050080, 0x00000010, 0x00000571, 0x0000009b,
        0x00000018, 0x00060041, 0x000004a7, 0x00000572, 0x0000049f, 0x00000ebf, 0x00000571, 0x0004003d,
        0x00000007, 0x00000573, 0x00000572, 0x00050080, 0x00000010, 0x00000577, 0x0000009b, 0x0000001f,
        0x00060041, 0x000004a7, 0x00000578, 0x0000049f, 0x00000ebf, 0x00000577, 0x0004003d, 0x00000007,
        0x00000579, 0x00000578, 0x00050080, 0x00000010, 0x0000057d, 0x0000009b, 0x00000026, 0x00060041,
        0x000004a7, 0x0000057e, 0x0000049f, 0x00000ebf, 0x0000057d, 0x0004003d, 0x00000007, 0x0000057f,
        0x0000057e, 0x00050080, 0x00000010, 0x00000583, 0x0000009b, 0x000003a0, 0x00060041, 0x000004a7,
        0x00000584, 0x0000049f, 0x00000ebf, 0x00000583, 0x0004003d, 0x00000007, 0x00000585, 0x00000584,
        0x00050080, 0x00000010, 0x00000589, 0x0000009b, 0x000003a9, 0x00060041, 0x000004a7, 0x0000058a,
        0x0000049f, 0x00000ebf, 0x00000589, 0x0004003d, 0x00000007, 0x0000058b, 0x0000058a, 0x00050084,
        0x00000010, 0x0000058e, 0x00000ebf, 0x000000cf, 0x00050080, 0x00000010, 0x00000592, 0x0000058e,
        0x000000e0, 0x00050041, 0x00000147, 0x00000593, 0x0000012e, 0x00000592, 0x0004003d, 0x0000012a,
        0x00000594, 0x00000593, 0x00040073, 0x00000007, 0x00000595, 0x00000594, 0x00050080, 0x00000010,
        0x00000599, 0x0000058e, 0x000000e3, 0x00050041, 0x00000147, 0x0000059a, 0x0000012e, 0x00000599,
        0x0004003d, 0x0000012a, 0x0000059b, 0x0000059a, 0x00040073, 0x00000007, 0x0000059c, 0x0000059b,
        0x00050051, 0x00000006, 0x0000059f, 0x0000056d, 0x00000000, 0x00070050, 0x00000007, 0x000005a0,
        0x0000059f, 0x0000059f, 0x0000059f, 0x0000059f, 0x00050041, 0x00000008, 0x000005a1, 0x000000c0,
        0x00000077, 0x0004003d, 0x00000007, 0x000005a2, 0x000005a1, 0x0008000c, 0x00000007, 0x000005a3,
        0x00000001, 0x00000032, 0x00000595, 0x000005a0, 0x000005a2, 0x0003003e, 0x000005a1, 0x000005a3,
        0x00050041, 0x00000008, 0x000005a9, 0x000000c4, 0x00000077, 0x0004003d, 0x00000007, 0x000005aa,
        0x000005a9, 0x0008000c, 0x00000007, 0x000005ab, 0x00000001, 0x00000032, 0x0000059c, 0x000005a0,
        0x000005aa, 0x0003003e, 0x000005a9, 0x000005ab, 0x00050051, 0x00000006, 0x000005af, 0x00000573,
        0x00000000, 0x00070050, 0x00000007, 0x000005b0, 0x000005af, 0x000005af, 0x000005af, 0x000005af,
        0x00050041, 0x00000008, 0x000005b1, 0x000000c0, 0x000000a2, 0x0004003d, 0x00000007, 0x000005b2,
        0x000005b1, 0x0008000c, 0x00000007, 0x000005b3, 0x00000001, 0x00000032, 0x00000595, 0x000005b0,
        0x000005b2, 0x0003003e, 0x000005b1, 0x000005b3, 0x00050041, 0x00000008, 0x000005b9, 0x000000c4,
        0x000000a2, 0x0004003d, 0x00000007, 0x000005ba, 0x000005b9, 0x0008000c, 0x00000007, 0x000005bb,
        0x00000001, 0x00000032, 0x0000059c, 0x000005b0, 0x000005ba, 0x0003003e, 0x000005b9, 0x000005bb,
        0x00050051, 0x00000006, 0x000005bf, 0x00000579, 0x00000000, 0x00070050, 0x00000007, 0x000005c0,
        0x000005bf, 0x000005bf, 0x000005bf, 0x000005bf, 0x00050041, 0x00000008, 0x000005c1, 0x000000c0,
        0x00000065, 0x0004003d, 0x00000007, 0x000005c2, 0x000005c1, 0x0008000c, 0x00000007, 0x000005c3,
        0x00000001, 0x00000032, 0x00000595, 0x000005c0, 0x000005c2, 0x0003003e, 0x000005c1, 0x000005c3,
        0x00050041, 0x00000008, 0x000005c9, 0x000000c4, 0x00000065, 0x0004003d, 0x00000007, 0x000005ca,
        0x000005c9, 0x0008000c, 0x00000007, 0x000005cb, 0x00000001, 0x00000032, 0x0000059c, 0x000005c0,
        0x000005ca, 0x0003003e, 0x000005c9, 0x000005cb, 0x00050051, 0x00000006, 0x000005cf, 0x0000057f,
        0x00000000, 0x00070050, 0x00000007, 0x000005d0, 0x000005cf, 0x000005cf, 0x000005cf, 0x000005cf,
        0x00050041, 0x00000008, 0x000005d1, 0x000000c0, 0x0000007c, 0x0004003d, 0x00000007, 0x000005d2,
        0x000005d1, 0x0008000c, 0x00000007, 0x000005d3, 0x00000001, 0x00000032, 0x00000595, 0x000005d0,
        0x000005d2, 0x0003003e, 0x000005d1, 0x000005d3, 0x00050041, 0x00000008, 0x000005d9, 0x000000c4,
        0x0000007c, 0x0004003d, 0x00000007, 0x000005da, 0x000005d9, 0x0008000c, 0x00000007, 0x000005db,
        0x00000001, 0x00000032, 0x0000059c, 0x000005d0, 0x000005da, 0x0003003e, 0x000005d9, 0x000005db,
        0x00050051, 0x00000006, 0x000005df, 0x00000585, 0x00000000, 0x00070050, 0x00000007, 0x000005e0,
        0x000005df, 0x000005df, 0x000005df, 0x000005df, 0x00050041, 0x00000008, 0x000005e1, 0x000000c0,
        0x0000006b, 0x0004003d, 0x00000007, 0x000005e2, 0x000005e1, 0x0008000c, 0x00000007, 0x000005e3,
        0x00000001, 0x00000032, 0x00000595, 0x000005e0, 0x000005e2, 0x0003003e, 0x000005e1, 0x000005e3,
        0x00050041, 0x00000008, 0x000005e9, 0x000000c4, 0x0000006b, 0x0004003d, 0x00000007, 0x000005ea,
        0x000005e9, 0x0008000c, 0x00000007, 0x000005eb, 0x00000001, 0x00000032, 0x0000059c, 0x000005e0,
        0x000005ea, 0x0003003e, 0x000005e9, 0x000005eb, 0x00050051, 0x00000006, 0x000005ef, 0x0000058b,
        0x00000000, 0x00070050, 0x00000007, 0x000005f0, 0x000005ef, 0x000005ef, 0x000005ef, 0x000005ef,
        0x00050041, 0x00000008, 0x000005f1, 0x000000c0, 0x00000061, 0x0004003d, 0x00000007, 0x000005f2,
        0x000005f1, 0x0008000c, 0x00000007, 0x000005f3, 0x00000001, 0x00000032, 0x00000595, 0x000005f0,
        0x000005f2, 0x0003003e, 0x000005f1, 0x000005f3, 0x00050041, 0x00000008, 0x000005f9, 0x000000c4,
        0x00000061, 0x0004003d, 0x00000007, 0x000005fa, 0x000005f9, 0x0008000c, 0x00000007, 0x000005fb,
        0x00000001, 0x00000032, 0x0000059c, 0x000005f0, 0x000005fa, 0x0003003e, 0x000005f9, 0x000005fb,
        0x00050080, 0x00000010, 0x000005ff, 0x0000058e, 0x000000a8, 0x00050080, 0x00000010, 0x00000601,
        0x000005ff, 0x000000e0, 0x00050041, 0x00000147, 0x00000602, 0x0000012e, 0x00000601, 0x0004003d,
        0x0000012a, 0x00000603, 0x00000602, 0x00040073, 0x00000007, 0x00000604, 0x00000603, 0x00050080,
        0x00000010, 0x00000609, 0x000001a2, 0x00000592, 0x00050041, 0x00000147, 0x0000060a, 0x0000012e,
        0x00000609, 0x0004003d, 0x0000012a, 0x0000060b, 0x0000060a, 0x00040073, 0x00000007, 0x0000060c,
        0x0000060b, 0x00050051, 0x00000006, 0x0000060f, 0x0000056d, 0x00000001, 0x00070050, 0x00000007,
        0x00000610, 0x0000060f, 0x0000060f, 0x0000060f, 0x0000060f, 0x0004003d, 0x00000007, 0x00000612,
        0x000005a1, 0x0008000c, 0x00000007, 0x00000613, 0x00000001, 0x00000032, 0x00000604, 0x00000610,
        0x00000612, 0x0003003e, 0x000005a1, 0x00000613, 0x0004003d, 0x00000007, 0x0000061a, 0x000005a9,
        0x0008000c, 0x00000007, 0x0000061b, 0x00000001, 0x00000032, 0x0000060c, 0x00000610, 0x0000061a,
        0x0003003e, 0x000005a9, 0x0000061b, 0x00050051, 0x00000006, 0x0000061f, 0x00000573, 0x00000001,
        0x00070050, 0x00000007, 0x00000620, 0x0000061f, 0x0000061f, 0x0000061f, 0x0000061f, 0x0004003d,
        0x00000007, 0x00000622, 0x000005b1, 0x0008000c, 0x00000007, 0x00000623, 0x00000001, 0x00000032,
        0x00000604, 0x00000620, 0x00000622, 0x0003003e, 0x000005b1, 0x00000623, 0x0004003d, 0x00000007,
        0x0000062a, 0x000005b9, 0x0008000c, 0x00000007, 0x0000062b, 0x00000001, 0x00000032, 0x0000060c,
        0x00000620, 0x0000062a, 0x0003003e, 0x000005b9, 0x0000062b, 0x00050051, 0x00000006, 0x0000062f,
        0x00000579, 0x00000001, 0x00070050, 0x00000007, 0x00000630, 0x0000062f, 0x0000062f, 0x0000062f,
        0x0000062f, 0x0004003d, 0x00000007, 0x00000632, 0x000005c1, 0x0008000c, 0x00000007, 0x00000633,
        0x00000001, 0x00000032, 0x00000604, 0x00000630, 0x00000632, 0x0003003e, 0x000005c1, 0x00000633,
        0x0004003d, 0x00000007, 0x0000063a, 0x000005c9, 0x0008000c, 0x00000007, 0x0000063b, 0x00000001,
        0x00000032, 0x0000060c, 0x00000630, 0x0000063a, 0x0003003e, 0x000005c9, 0x0000063b, 0x00050051,
        0x00000006, 0x0000063f, 0x0000057f, 0x00000001, 0x00070050, 0x00000007, 0x00000640, 0x0000063f,
        0x0000063f, 0x0000063f, 0x0000063f, 0x0004003d, 0x00000007, 0x00000642, 0x000005d1, 0x0008000c,
        0x00000007, 0x00000643, 0x00000001, 0x00000032, 0x00000604, 0x00000640, 0x00000642, 0x0003003e,
        0x000005d1, 0x00000643, 0x0004003d, 0x00000007, 0x0000064a, 0x000005d9, 0x0008000c, 0x00000007,
        0x0000064b, 0x00000001, 0x00000032, 0x0000060c, 0x00000640, 0x0000064a, 0x0003003e, 0x000005d9,
        0x0000064b, 0x00050051, 0x00000006, 0x0000064f, 0x00000585, 0x00000001, 0x00070050, 0x00000007,
        0x00000650, 0x0000064f, 0x0000064f, 0x0000064f, 0x0000064f, 0x0004003d, 0x00000007, 0x00000652,
        0x000005e1, 0x0008000c, 0x00000007, 0x00000653, 0x00000001, 0x00000032, 0x00000604, 0x00000650,
        0x00000652, 0x0003003e, 0x000005e1, 0x00000653, 0x0004003d, 0x00000007, 0x0000065a, 0x000005e9,
        0x0008000c, 0x00000007, 0x0000065b, 0x00000001, 0x00000032, 0x0000060c, 0x00000650, 0x0000065a,
        0x0003003e, 0x000005e9, 0x0000065b, 0x00050051, 0x00000006, 0x0000065f, 0x0000058b, 0x00000001,
        0x00070050, 0x00000007, 0x00000660, 0x0000065f, 0x0000065f, 0x0000065f, 0x0000065f, 0x0004003d,
        0x00000007, 0x00000662, 0x000005f1, 0x0008000c, 0x00000007, 0x00000663, 0x00000001, 0x00000032,
        0x00000604, 0x00000660, 0x00000662, 0x0003003e, 0x000005f1, 0x00000663, 0x0004003d, 0x00000007,
        0x0000066a, 0x000005f9, 0x0008000c, 0x00000007, 0x0000066b, 0x00000001, 0x00000032, 0x0000060c,
        0x00000660, 0x0000066a, 0x0003003e, 0x000005f9, 0x0000066b, 0x00050080, 0x00000010, 0x0000066f,
        0x0000058e, 0x0000016c, 0x00050080, 0x00000010, 0x00000671, 0x0000066f, 0x000000e0, 0x00050041,
        0x00000147, 0x00000672, 0x0000012e, 0x00000671, 0x0004003d, 0x0000012a, 0x00000673, 0x00000672,
        0x00040073, 0x00000007, 0x00000674, 0x00000673, 0x00050080, 0x00000010, 0x00000679, 0x00000287,
        0x00000592, 0x00050041, 0x00000147, 0x0000067a, 0x0000012e, 0x00000679, 0x0004003d, 0x0000012a,
        0x0000067b, 0x0000067a, 0x00040073, 0x00000007, 0x0000067c, 0x0000067b, 0x00050051, 0x00000006,
        0x0000067f, 0x0000056d, 0x00000002, 0x00070050, 0x00000007, 0x00000680, 0x0000067f, 0x0000067f,
        0x0000067f, 0x0000067f, 0x0004003d, 0x00000007, 0x00000682, 0x000005a1, 0x0008000c, 0x00000007,
        0x00000683, 0x00000001, 0x00000032, 0x00000674, 0x00000680, 0x00000682, 0x0003003e, 0x000005a1,
        0x00000683, 0x0004003d, 0x00000007, 0x0000068a, 0x000005a9, 0x0008000c, 0x00000007, 0x0000068b,
        0x00000001, 0x00000032, 0x0000067c, 0x00000680, 0x0000068a, 0x0003003e, 0x000005a9, 0x0000068b,
        0x00050051, 0x00000006, 0x0000068f, 0x00000573, 0x00000002, 0x00070050, 0x00000007, 0x00000690,
        0x0000068f, 0x0000068f, 0x0000068f, 0x0000068f, 0x0004003d, 0x00000007, 0x00000692, 0x000005b1,
        0x0008000c, 0x00000007, 0x00000693, 0x00000001, 0x00000032, 0x00000674, 0x00000690, 0x00000692,
        0x0003003e, 0x000005b1, 0x00000693, 0x0004003d, 0x00000007, 0x0000069a, 0x000005b9, 0x0008000c,
        0x00000007, 0x0000069b, 0x00000001, 0x00000032, 0x0000067c, 0x00000690, 0x0000069a, 0x0003003e,
        0x000005b9, 0x0000069b, 0x00050051, 0x00000006, 0x0000069f, 0x00000579, 0x00000002, 0x00070050,
        0x00000007, 0x000006a0, 0x0000069f, 0x0000069f, 0x0000069f, 0x0000069f, 0x0004003d, 0x00000007,
        0x000006a2, 0x000005c1, 0x0008000c, 0x00000007, 0x000006a3, 0x00000001, 0x00000032, 0x00000674,
        0x000006a0, 0x000006a2, 0x0003003e, 0x000005c1, 0x000006a3, 0x0004003d, 0x00000007, 0x000006aa,
        0x000005c9, 0x0008000c, 0x00000007, 0x000006ab, 0x00000001, 0x00000032, 0x0000067c, 0x000006a0,
        0x000006aa, 0x0003003e, 0x000005c9, 0x000006ab, 0x00050051, 0x00000006, 0x000006af, 0x0000057f,
        0x00000002, 0x00070050, 0x00000007, 0x000006b0, 0x000006af, 0x000006af, 0x000006af, 0x000006af,
        0x0004003d, 0x00000007, 0x000006b2, 0x000005d1, 0x0008000c, 0x00000007, 0x000006b3, 0x00000001,
        0x00000032, 0x00000674, 0x000006b0, 0x000006b2, 0x0003003e, 0x000005d1, 0x000006b3, 0x0004003d,
        0x00000007, 0x000006ba, 0x000005d9, 0x0008000c, 0x00000007, 0x000006bb, 0x00000001, 0x00000032,
        0x0000067c, 0x000006b0, 0x000006ba, 0x0003003e, 0x000005d9, 0x000006bb, 0x00050051, 0x00000006,
        0x000006bf, 0x00000585, 0x00000002, 0x00070050, 0x00000007, 0x000006c0, 0x000006bf, 0x000006bf,
        0x000006bf, 0x000006bf, 0x0004003d, 0x00000007, 0x000006c2, 0x000005e1, 0x0008000c, 0x00000007,
        0x000006c3, 0x00000001, 0x00000032, 0x00000674, 0x000006c0, 0x000006c2, 0x0003003e, 0x000005e1,
        0x000006c3, 0x0004003d, 0x00000007, 0x000006ca, 0x000005e9, 0x0008000c, 0x00000007, 0x000006cb,
        0x00000001, 0x00000032, 0x0000067c, 0x000006c0, 0x000006ca, 0x0003003e, 0x000005e9, 0x000006cb,
        0x00050051, 0x00000006, 0x000006cf, 0x0000058b, 0x00000002, 0x00070050, 0x00000007, 0x000006d0,
        0x000006cf, 0x000006cf, 0x000006cf, 0x000006cf, 0x0004003d, 0x00000007, 0x000006d2, 0x000005f1,
        0x0008000c, 0x00000007, 0x000006d3, 0x00000001, 0x00000032, 0x00000674, 0x000006d0, 0x000006d2,
        0x0003003e, 0x000005f1, 0x000006d3, 0x0004003d, 0x00000007, 0x000006da, 0x000005f9, 0x0008000c,
        0x00000007, 0x000006db, 0x00000001, 0x00000032, 0x0000067c, 0x000006d0, 0x000006da, 0x0003003e,
        0x000005f9, 0x000006db, 0x00050080, 0x00000010, 0x000006df, 0x0000058e, 0x00000174, 0x00050080,
        0x00000010, 0x000006e1, 0x000006df, 0x000000e0, 0x00050041, 0x00000147, 0x000006e2, 0x0000012e,
        0x000006e1, 0x0004003d, 0x0000012a, 0x000006e3, 0x000006e2, 0x00040073, 0x00000007, 0x000006e4,
        0x000006e3, 0x00050080, 0x00000010, 0x000006e9, 0x00000294, 0x00000592, 0x00050041, 0x00000147,
        0x000006ea, 0x0000012e, 0x000006e9, 0x0004003d, 0x0000012a, 0x000006eb, 0x000006ea, 0x00040073,
        0x00000007, 0x000006ec, 0x000006eb, 0x00050051, 0x00000006, 0x000006ef, 0x0000056d, 0x00000003,
        0x00070050, 0x00000007, 0x000006f0, 0x000006ef, 0x000006ef, 0x000006ef, 0x000006ef, 0x0004003d,
        0x00000007, 0x000006f2, 0x000005a1, 0x0008000c, 0x00000007, 0x000006f3, 0x00000001, 0x00000032,
        0x000006e4, 0x000006f0, 0x000006f2, 0x0003003e, 0x000005a1, 0x000006f3, 0x0004003d, 0x00000007,
        0x000006fa, 0x000005a9, 0x0008000c, 0x00000007, 0x000006fb, 0x00000001, 0x00000032, 0x000006ec,
        0x000006f0, 0x000006fa, 0x0003003e, 0x000005a9, 0x000006fb, 0x00050051, 0x00000006, 0x000006ff,
        0x00000573, 0x00000003, 0x00070050, 0x00000007, 0x00000700, 0x000006ff, 0x000006ff, 0x000006ff,
        0x000006ff, 0x0004003d, 0x00000007, 0x00000702, 0x000005b1, 0x0008000c, 0x00000007, 0x00000703,
        0x00000001, 0x00000032, 0x000006e4, 0x00000700, 0x00000702, 0x0003003e, 0x000005b1, 0x00000703,
        0x0004003d, 0x00000007, 0x0000070a, 0x000005b9, 0x0008000c, 0x00000007, 0x0000070b, 0x00000001,
        0x00000032, 0x000006ec, 0x00000700, 0x0000070a, 0x0003003e, 0x000005b9, 0x0000070b, 0x00050051,
        0x00000006, 0x0000070f, 0x00000579, 0x00000003, 0x00070050, 0x00000007, 0x00000710, 0x0000070f,
        0x0000070f, 0x0000070f, 0x0000070f, 0x0004003d, 0x00000007, 0x00000712, 0x000005c1, 0x0008000c,
        0x00000007, 0x00000713, 0x00000001, 0x00000032, 0x000006e4, 0x00000710, 0x00000712, 0x0003003e,
        0x000005c1, 0x00000713, 0x0004003d, 0x00000007, 0x0000071a, 0x000005c9, 0x0008000c, 0x00000007,
        0x0000071b, 0x00000001, 0x00000032, 0x000006ec, 0x00000710, 0x0000071a, 0x0003003e, 0x000005c9,
        0x0000071b, 0x00050051, 0x00000006, 0x0000071f, 0x0000057f, 0x00000003, 0x00070050, 0x00000007,
        0x00000720, 0x0000071f, 0x0000071f, 0x0000071f, 0x0000071f, 0x0004003d, 0x00000007, 0x00000722,
        0x000005d1, 0x0008000c, 0x00000007, 0x00000723, 0x00000001, 0x00000032, 0x000006e4, 0x00000720,
        0x00000722, 0x0003003e, 0x000005d1, 0x00000723, 0x0004003d, 0x00000007, 0x0000072a, 0x000005d9,
        0x0008000c, 0x00000007, 0x0000072b, 0x00000001, 0x00000032, 0x000006ec, 0x00000720, 0x0000072a,
        0x0003003e, 0x000005d9, 0x0000072b, 0x00050051, 0x00000006, 0x0000072f, 0x00000585, 0x00000003,
        0x00070050, 0x00000007, 0x00000730, 0x0000072f, 0x0000072f, 0x0000072f, 0x0000072f, 0x0004003d,
        0x00000007, 0x00000732, 0x000005e1, 0x0008000c, 0x00000007, 0x00000733, 0x00000001, 0x00000032,
        0x000006e4, 0x00000730, 0x00000732, 0x0003003e, 0x000005e1, 0x00000733, 0x0004003d, 0x00000007,
        0x0000073a, 0x000005e9, 0x0008000c, 0x00000007, 0x0000073b, 0x00000001, 0x00000032, 0x000006ec,
        0x00000730, 0x0000073a, 0x0003003e, 0x000005e9, 0x0000073b, 0x00050051, 0x00000006, 0x0000073f,
        0x0000058b, 0x00000003, 0x00070050, 0x00000007, 0x00000740, 0x0000073f, 0x0000073f, 0x0000073f,
        0x0000073f, 0x0004003d, 0x00000007, 0x00000742, 0x000005f1, 0x0008000c, 0x00000007, 0x00000743,
        0x00000001, 0x00000032, 0x000006e4, 0x00000740, 0x00000742, 0x0003003e, 0x000005f1, 0x00000743,
        0x0004003d, 0x00000007, 0x0000074a, 0x000005f9, 0x0008000c, 0x00000007, 0x0000074b, 0x00000001,
        0x00000032, 0x000006ec, 0x00000740, 0x0000074a, 0x0003003e, 0x000005f9, 0x0000074b, 0x00050080,
        0x00000010, 0x0000074e, 0x00000ebf, 0x000000a2, 0x000200f9, 0x00000562, 0x000200f8, 0x00000564,
        0x000400e0, 0x0000001f, 0x0000001f, 0x0000014b, 0x000200f9, 0x0000047b, 0x000200f8, 0x0000047b,
        0x00050080, 0x00000010, 0x00000750, 0x00000eac, 0x000000a2, 0x000200f9, 0x00000478, 0x000200f8,
        0x0000047a, 0x000200f9, 0x000000e8, 0x000200f8, 0x000000e8, 0x00050080, 0x00000010, 0x00000752,
        0x00000ea0, 0x000000cf, 0x000200f9, 0x000000e5, 0x000200f8, 0x000000e7, 0x000300f7, 0x00000755,
        0x00000000, 0x000400fa, 0x0000007a, 0x00000754, 0x00000755, 0x000200f8, 0x00000754, 0x000200f9,
        0x00000757, 0x000200f8, 0x00000757, 0x000700f5, 0x00000010, 0x00000ea1, 0x00000011, 0x00000754,
        0x000007ba, 0x0000075a, 0x000500b0, 0x00000058, 0x0000075d, 0x00000ea1, 0x00000050, 0x000400f6,
        0x00000759, 0x0000075a, 0x00000000, 0x000400fa, 0x0000075d, 0x00000758, 0x00000759, 0x000200f8,
        0x00000758, 0x00050041, 0x00000009, 0x00000760, 0x000000ba, 0x00000ea1, 0x0004003d, 0x00000006,
        0x00000761, 0x00000760, 0x000500ba, 0x00000058, 0x00000762, 0x00000761, 0x000000bc, 0x000300f7,
        0x00000765, 0x00000000, 0x000400fa, 0x00000762, 0x00000764, 0x0000076b, 0x000200f8, 0x00000764,
        0x0004003d, 0x00000006, 0x00000769, 0x00000760, 0x00050088, 0x00000006, 0x0000076a, 0x00000766,
        0x00000769, 0x000200f9, 0x00000765, 0x000200f8, 0x0000076b, 0x000200f9, 0x00000765, 0x000200f8,
        0x00000765, 0x000700f5, 0x00000006, 0x00000ea2, 0x0000076a, 0x00000764, 0x000000bc, 0x0000076b,
        0x00050041, 0x0000004a, 0x0000076f, 0x00000047, 0x000000a2, 0x0004003d, 0x00000010, 0x00000770,
        0x0000076f, 0x00050084, 0x00000010, 0x00000771, 0x00000074, 0x00000770, 0x00050080, 0x00000010,
        0x00000773, 0x00000771, 0x00000051, 0x00050080, 0x00000010, 0x00000775, 0x00000773, 0x00000ea1,
        0x00050084, 0x00000010, 0x00000776, 0x00000775, 0x000000a8, 0x00050041, 0x00000008, 0x00000779,
        0x000000c0, 0x00000ea1, 0x0004003d, 0x00000007, 0x0000077a, 0x00000779, 0x0005008e, 0x00000007,
        0x0000077c, 0x0000077a, 0x00000ea2, 0x00050041, 0x00000008, 0x0000077f, 0x000000c4, 0x00000ea1,
        0x0004003d, 0x00000007, 0x00000780, 0x0000077f, 0x0005008e, 0x00000007, 0x00000782, 0x00000780,
        0x00000ea2, 0x000300f7, 0x00000785, 0x00000000, 0x000400fa, 0x0000005f, 0x00000784, 0x00000785,
        0x000200f8, 0x00000784, 0x00050080, 0x00000010, 0x0000078d, 0x00000776, 0x000000e0, 0x00060041,
        0x00000160, 0x0000078e, 0x0000078a, 0x00000077, 0x0000078d, 0x0004003d, 0x00000007, 0x0000078f,
        0x0000078e, 0x0008000c, 0x00000007, 0x00000794, 0x00000001, 0x0000002b, 0x0000078f, 0x00000791,
        0x00000793, 0x00050080, 0x00000010, 0x00000798, 0x00000776, 0x000000e3, 0x00060041, 0x00000160,
        0x00000799, 0x0000078a, 0x00000077, 0x00000798, 0x0004003d, 0x00000007, 0x0000079a, 0x00000799,
        0x0008000c, 0x00000007, 0x0000079b, 0x00000001, 0x0000002b, 0x0000079a, 0x00000791, 0x00000793,
        0x0004007f, 0x00000007, 0x0000079e, 0x00000794, 0x0006000c, 0x00000007, 0x0000079f, 0x00000001,
        0x0000001b, 0x0000079e, 0x00050081, 0x00000007, 0x000007a0, 0x0000079c, 0x0000079f, 0x00050088,
        0x00000007, 0x000007a1, 0x0000079c, 0x000007a0, 0x00050085, 0x00000007, 0x000007a3, 0x0000077c,
        0x000007a1, 0x0004007f, 0x00000007, 0x000007a5, 0x0000079b, 0x0006000c, 0x00000007, 0x000007a6,
        0x00000001, 0x0000001b, 0x000007a5, 0x00050081, 0x00000007, 0x000007a7, 0x0000079c, 0x000007a6,
        0x00050088, 0x00000007, 0x000007a8, 0x0000079c, 0x000007a7, 0x00050085, 0x00000007, 0x000007aa,
        0x00000782, 0x000007a8, 0x000200f9, 0x00000785, 0x000200f8, 0x00000785, 0x000700f5, 0x00000007,
        0x00000ea5, 0x00000782, 0x00000765, 0x000007aa, 0x00000784, 0x000700f5, 0x00000007, 0x00000ea4,
        0x0000077c, 0x00000765, 0x000007a3, 0x00000784, 0x00050080, 0x00000010, 0x000007b1, 0x00000776,
        0x000000e0, 0x00060041, 0x00000160, 0x000007b3, 0x000007ae, 0x00000077, 0x000007b1, 0x0003003e,
        0x000007b3, 0x00000ea4, 0x00050080, 0x00000010, 0x000007b6, 0x00000776, 0x000000e3, 0x00060041,
        0x00000160, 0x000007b8, 0x000007ae, 0x00000077, 0x000007b6, 0x0003003e, 0x000007b8, 0x00000ea5,
        0x000200f9, 0x0000075a, 0x000200f8, 0x0000075a, 0x00050080, 0x00000010, 0x000007ba, 0x00000ea1,
        0x000000a2, 0x000200f9, 0x00000757, 0x000200f8, 0x00000759, 0x000200f9, 0x00000755, 0x000200f8,
        0x00000755, 0x000100fd, 0x00010038,
    ];
    #[rustfmt::skip]
    const VK_ATTN_F16_GQA16_SPV: &[u32] = &[
        0x07230203, 0x00010600, 0x000d000b, 0x00000f6e, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
        0x00000009, 0x00020011, 0x0000003d, 0x00020011, 0x00000041, 0x00020011, 0x00001151, 0x0006000b,
        0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
        0x000f000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x00000034, 0x00000039, 0x00000047,
        0x0000013d, 0x0000014c, 0x0000016b, 0x00000521, 0x0000055c, 0x00000822, 0x00000846, 0x00060010,
        0x00000004, 0x00000011, 0x00000100, 0x00000001, 0x00000001, 0x00040047, 0x00000034, 0x0000000b,
        0x0000001b, 0x00040047, 0x00000039, 0x0000000b, 0x0000001a, 0x00030047, 0x00000045, 0x00000002,
        0x00050048, 0x00000045, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x00000045, 0x00000001,
        0x00000023, 0x00000004, 0x00050048, 0x00000045, 0x00000002, 0x00000023, 0x00000008, 0x00050048,
        0x00000045, 0x00000003, 0x00000023, 0x0000000c, 0x00050048, 0x00000045, 0x00000004, 0x00000023,
        0x00000010, 0x00050048, 0x00000045, 0x00000005, 0x00000023, 0x00000014, 0x00050048, 0x00000045,
        0x00000006, 0x00000023, 0x00000018, 0x00050048, 0x00000045, 0x00000007, 0x00000023, 0x0000001c,
        0x00040047, 0x00000149, 0x00000006, 0x00000008, 0x00030047, 0x0000014a, 0x00000002, 0x00040048,
        0x0000014a, 0x00000000, 0x00000018, 0x00050048, 0x0000014a, 0x00000000, 0x00000023, 0x00000000,
        0x00030047, 0x0000014c, 0x00000018, 0x00040047, 0x0000014c, 0x00000021, 0x00000001, 0x00040047,
        0x0000014c, 0x00000022, 0x00000000, 0x00040047, 0x00000168, 0x00000006, 0x00000010, 0x00030047,
        0x00000169, 0x00000002, 0x00040048, 0x00000169, 0x00000000, 0x00000018, 0x00050048, 0x00000169,
        0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x0000016b, 0x00000018, 0x00040047, 0x0000016b,
        0x00000021, 0x00000000, 0x00040047, 0x0000016b, 0x00000022, 0x00000000, 0x00040047, 0x00000559,
        0x00000006, 0x00000008, 0x00030047, 0x0000055a, 0x00000002, 0x00040048, 0x0000055a, 0x00000000,
        0x00000018, 0x00050048, 0x0000055a, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x0000055c,
        0x00000018, 0x00040047, 0x0000055c, 0x00000021, 0x00000002, 0x00040047, 0x0000055c, 0x00000022,
        0x00000000, 0x00040047, 0x0000081f, 0x00000006, 0x00000010, 0x00030047, 0x00000820, 0x00000002,
        0x00040048, 0x00000820, 0x00000000, 0x00000018, 0x00050048, 0x00000820, 0x00000000, 0x00000023,
        0x00000000, 0x00030047, 0x00000822, 0x00000018, 0x00040047, 0x00000822, 0x00000021, 0x00000004,
        0x00040047, 0x00000822, 0x00000022, 0x00000000, 0x00040047, 0x00000843, 0x00000006, 0x00000010,
        0x00030047, 0x00000844, 0x00000002, 0x00040048, 0x00000844, 0x00000000, 0x00000019, 0x00050048,
        0x00000844, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x00000846, 0x00000019, 0x00040047,
        0x00000846, 0x00000021, 0x00000003, 0x00040047, 0x00000846, 0x00000022, 0x00000000, 0x00020013,
        0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017,
        0x00000007, 0x00000006, 0x00000004, 0x00040020, 0x00000008, 0x00000007, 0x00000007, 0x00040020,
        0x00000009, 0x00000007, 0x00000006, 0x00040015, 0x00000010, 0x00000020, 0x00000000, 0x0004002b,
        0x00000010, 0x00000011, 0x00000000, 0x0004002b, 0x00000010, 0x00000018, 0x00000001, 0x0004002b,
        0x00000010, 0x0000001f, 0x00000002, 0x0004002b, 0x00000010, 0x00000026, 0x00000003, 0x00040020,
        0x00000030, 0x00000007, 0x00000010, 0x00040017, 0x00000032, 0x00000010, 0x00000003, 0x00040020,
        0x00000033, 0x00000001, 0x00000032, 0x0004003b, 0x00000033, 0x00000034, 0x00000001, 0x00040020,
        0x00000035, 0x00000001, 0x00000010, 0x0004003b, 0x00000033, 0x00000039, 0x00000001, 0x0004002b,
        0x00000010, 0x00000041, 0x00000006, 0x000a001e, 0x00000045, 0x00000010, 0x00000010, 0x00000010,
        0x00000010, 0x00000006, 0x00000010, 0x00000010, 0x00000010, 0x00040020, 0x00000046, 0x00000009,
        0x00000045, 0x0004003b, 0x00000046, 0x00000047, 0x00000009, 0x00040015, 0x00000048, 0x00000020,
        0x00000001, 0x0004002b, 0x00000048, 0x00000049, 0x00000007, 0x00040020, 0x0000004a, 0x00000009,
        0x00000010, 0x0004002b, 0x00000010, 0x00000050, 0x00000010, 0x0004002b, 0x00000048, 0x00000053,
        0x00000006, 0x0004002b, 0x00000010, 0x00000056, 0x7fffffff, 0x00020014, 0x00000058, 0x0004002b,
        0x00000010, 0x0000005d, 0x80000000, 0x0004002b, 0x00000048, 0x00000061, 0x00000005, 0x0004002b,
        0x00000048, 0x00000065, 0x00000002, 0x0004002b, 0x00000048, 0x0000006b, 0x00000004, 0x0004002b,
        0x00000010, 0x0000006f, 0x0000000f, 0x0004002b, 0x00000048, 0x00000077, 0x00000000, 0x0004002b,
        0x00000048, 0x00000082, 0x00000003, 0x0004001c, 0x000000a0, 0x00000010, 0x00000041, 0x00040020,
        0x000000a1, 0x00000007, 0x000000a0, 0x0004002b, 0x00000048, 0x000000ac, 0x00000001, 0x0004002b,
        0x00000010, 0x000000b4, 0x00000020, 0x0004001c, 0x000000c3, 0x00000006, 0x00000041, 0x00040020,
        0x000000c4, 0x00000007, 0x000000c3, 0x0004002b, 0x00000006, 0x000000c7, 0xff7fc99e, 0x0004002b,
        0x00000006, 0x000000cb, 0x00000000, 0x0004001c, 0x000000cd, 0x00000007, 0x00000041, 0x00040020,
        0x000000ce, 0x00000007, 0x000000cd, 0x0007002c, 0x00000007, 0x000000d1, 0x000000cb, 0x000000cb,
        0x000000cb, 0x000000cb, 0x0004002b, 0x00000010, 0x000000de, 0x00000080, 0x0004002b, 0x00000010,
        0x000000e8, 0x00000007, 0x0004002b, 0x00000010, 0x00000125, 0x00000008, 0x00030016, 0x00000138,
        0x00000010, 0x00040017, 0x00000139, 0x00000138, 0x00000004, 0x0004002b, 0x00000010, 0x0000013a,
        0x00000800, 0x0004001c, 0x0000013b, 0x00000139, 0x0000013a, 0x00040020, 0x0000013c, 0x00000004,
        0x0000013b, 0x0004003b, 0x0000013c, 0x0000013d, 0x00000004, 0x0003001d, 0x00000149, 0x00000139,
        0x0003001e, 0x0000014a, 0x00000149, 0x00040020, 0x0000014b, 0x0000000c, 0x0000014a, 0x0004003b,
        0x0000014b, 0x0000014c, 0x0000000c, 0x00040020, 0x00000153, 0x0000000c, 0x00000139, 0x00040020,
        0x00000156, 0x00000004, 0x00000139, 0x0004002b, 0x00000010, 0x0000015a, 0x00000108, 0x0003001d,
        0x00000168, 0x00000007, 0x0003001e, 0x00000169, 0x00000168, 0x00040020, 0x0000016a, 0x0000000c,
        0x00000169, 0x0004003b, 0x0000016a, 0x0000016b, 0x0000000c, 0x00040020, 0x00000170, 0x0000000c,
        0x00000007, 0x0004002b, 0x00000010, 0x000001af, 0x00000021, 0x0004002b, 0x00000010, 0x0000028e,
        0x00000040, 0x0004002b, 0x00000010, 0x00000295, 0x00000041, 0x0004002b, 0x00000010, 0x0000029c,
        0x00000060, 0x0004002b, 0x00000010, 0x000002a3, 0x00000061, 0x00040017, 0x0000039e, 0x00000058,
        0x00000004, 0x0004002b, 0x00000010, 0x000003c4, 0x00000004, 0x0004002b, 0x00000010, 0x000003cd,
        0x00000005, 0x0007002c, 0x00000007, 0x0000044a, 0x000000c7, 0x000000c7, 0x000000c7, 0x000000c7,
        0x00040020, 0x0000044e, 0x00000009, 0x00000006, 0x0004002b, 0x00000006, 0x0000048f, 0xf149f2ca,
        0x0004001c, 0x0000051e, 0x00000007, 0x0000029c, 0x0004001c, 0x0000051f, 0x0000051e, 0x00000125,
        0x00040020, 0x00000520, 0x00000004, 0x0000051f, 0x0004003b, 0x00000520, 0x00000521, 0x00000004,
        0x00040020, 0x00000529, 0x00000004, 0x00000007, 0x0004002b, 0x00000138, 0x00000547, 0x00000000,
        0x0007002c, 0x00000139, 0x00000548, 0x00000547, 0x00000547, 0x00000547, 0x00000547, 0x0003001d,
        0x00000559, 0x00000139, 0x0003001e, 0x0000055a, 0x00000559, 0x00040020, 0x0000055b, 0x0000000c,
        0x0000055a, 0x0004003b, 0x0000055b, 0x0000055c, 0x0000000c, 0x00030029, 0x00000058, 0x0000057f,
        0x0003002a, 0x00000058, 0x0000058a, 0x0004002b, 0x00000006, 0x00000804, 0x3f800000, 0x0003001d,
        0x0000081f, 0x00000007, 0x0003001e, 0x00000820, 0x0000081f, 0x00040020, 0x00000821, 0x0000000c,
        0x00000820, 0x0004003b, 0x00000821, 0x00000822, 0x0000000c, 0x0004002b, 0x00000006, 0x00000828,
        0xc2b00000, 0x0007002c, 0x00000007, 0x00000829, 0x00000828, 0x00000828, 0x00000828, 0x00000828,
        0x0004002b, 0x00000006, 0x0000082a, 0x42b00000, 0x0007002c, 0x00000007, 0x0000082b, 0x0000082a,
        0x0000082a, 0x0000082a, 0x0000082a, 0x0007002c, 0x00000007, 0x00000834, 0x00000804, 0x00000804,
        0x00000804, 0x00000804, 0x0003001d, 0x00000843, 0x00000007, 0x0003001e, 0x00000844, 0x00000843,
        0x00040020, 0x00000845, 0x0000000c, 0x00000844, 0x0004003b, 0x00000845, 0x00000846, 0x0000000c,
        0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003b,
        0x000000a1, 0x000000a2, 0x00000007, 0x0004003b, 0x000000c4, 0x000000c5, 0x00000007, 0x0004003b,
        0x000000c4, 0x000000c9, 0x00000007, 0x0004003b, 0x000000ce, 0x000000cf, 0x00000007, 0x0004003b,
        0x000000ce, 0x000000d3, 0x00000007, 0x0004003b, 0x000000ce, 0x00000104, 0x00000007, 0x0004003b,
        0x000000ce, 0x00000107, 0x00000007, 0x0004003b, 0x000000ce, 0x000004ef, 0x00000007, 0x0004003b,
        0x000000ce, 0x000004f3, 0x00000007, 0x00050041, 0x00000035, 0x00000036, 0x00000034, 0x00000011,
        0x0004003d, 0x00000010, 0x00000037, 0x00000036, 0x00050041, 0x00000035, 0x0000003a, 0x00000039,
        0x00000011, 0x0004003d, 0x00000010, 0x0000003b, 0x0000003a, 0x00050041, 0x00000035, 0x0000003d,
        0x00000039, 0x00000018, 0x0004003d, 0x00000010, 0x0000003e, 0x0000003d, 0x00050084, 0x00000010,
        0x00000042, 0x0000003b, 0x00000041, 0x00050041, 0x0000004a, 0x0000004b, 0x00000047, 0x00000049,
        0x0004003d, 0x00000010, 0x0000004c, 0x0000004b, 0x00050086, 0x00000010, 0x0000004d, 0x0000003e,
        0x0000004c, 0x00050084, 0x00000010, 0x00000051, 0x0000003e, 0x00000050, 0x00050041, 0x0000004a,
        0x00000054, 0x00000047, 0x00000053, 0x0004003d, 0x00000010, 0x00000055, 0x00000054, 0x000500c7,
        0x00000010, 0x00000057, 0x00000055, 0x00000056, 0x000500c7, 0x00000010, 0x0000005e, 0x00000055,
        0x0000005d, 0x000500ab, 0x00000058, 0x0000005f, 0x0000005e, 0x00000011, 0x00050041, 0x0000004a,
        0x00000062, 0x00000047, 0x00000061, 0x0004003d, 0x00000010, 0x00000063, 0x00000062, 0x00050041,
        0x0000004a, 0x00000066, 0x00000047, 0x00000065, 0x0004003d, 0x00000010, 0x00000067, 0x00000066,
        0x00050082, 0x00000010, 0x00000068, 0x00000067, 0x00000018, 0x000500c2, 0x00000010, 0x0000006c,
        0x00000037, 0x0000006b, 0x000500c7, 0x00000010, 0x00000070, 0x00000037, 0x0000006f, 0x00050084,
        0x00000010, 0x00000073, 0x0000006c, 0x00000041, 0x00050080, 0x00000010, 0x00000076, 0x00000042,
        0x00000041, 0x00050041, 0x0000004a, 0x00000078, 0x00000047, 0x00000077, 0x0004003d, 0x00000010,
        0x00000079, 0x00000078, 0x0007000c, 0x00000010, 0x0000007a, 0x00000001, 0x00000026, 0x00000076,
        0x00000079, 0x000500ac, 0x00000058, 0x0000007e, 0x0000007a, 0x00000042, 0x000300f7, 0x00000081,
        0x00000000, 0x000400fa, 0x0000007e, 0x00000080, 0x0000008a, 0x000200f8, 0x00000080, 0x00050041,
        0x0000004a, 0x00000083, 0x00000047, 0x00000082, 0x0004003d, 0x00000010, 0x00000084, 0x00000083,
        0x00050080, 0x00000010, 0x00000086, 0x00000084, 0x0000007a, 0x0007000c, 0x00000010, 0x00000089,
        0x00000001, 0x00000026, 0x00000086, 0x00000067, 0x000200f9, 0x00000081, 0x000200f8, 0x0000008a,
        0x000200f9, 0x00000081, 0x000200f8, 0x00000081, 0x000700f5, 0x00000010, 0x00000f35, 0x00000089,
        0x00000080, 0x00000011, 0x0000008a, 0x000200f9, 0x0000008d, 0x000200f8, 0x0000008d, 0x000700f5,
        0x00000010, 0x00000f36, 0x00000011, 0x00000081, 0x000000ba, 0x00000090, 0x000500b0, 0x00000058,
        0x00000093, 0x00000f36, 0x00000041, 0x000400f6, 0x0000008f, 0x00000090, 0x00000000, 0x000400fa,
        0x00000093, 0x0000008e, 0x0000008f, 0x000200f8, 0x0000008e, 0x00050080, 0x00000010, 0x00000097,
        0x00000073, 0x00000f36, 0x000500c2, 0x00000010, 0x0000009b, 0x00000097, 0x0000006b, 0x00050080,
        0x00000010, 0x0000009c, 0x00000042, 0x0000009b, 0x000500c7, 0x00000010, 0x0000009f, 0x00000097,
        0x0000006f, 0x000500b0, 0x00000058, 0x000000a7, 0x0000009c, 0x00000079, 0x000300f7, 0x000000aa,
        0x00000000, 0x000400fa, 0x000000a7, 0x000000a9, 0x000000b6, 0x000200f8, 0x000000a9, 0x00050041,
        0x0000004a, 0x000000ad, 0x00000047, 0x000000ac, 0x0004003d, 0x00000010, 0x000000ae, 0x000000ad,
        0x00050084, 0x00000010, 0x000000af, 0x0000009c, 0x000000ae, 0x00050080, 0x00000010, 0x000000b1,
        0x000000af, 0x00000051, 0x00050080, 0x00000010, 0x000000b3, 0x000000b1, 0x0000009f, 0x00050084,
        0x00000010, 0x000000b5, 0x000000b3, 0x000000b4, 0x000200f9, 0x000000aa, 0x000200f8, 0x000000b6,
        0x000200f9, 0x000000aa, 0x000200f8, 0x000000aa, 0x000700f5, 0x00000010, 0x00000f6d, 0x000000b5,
        0x000000a9, 0x00000011, 0x000000b6, 0x00050041, 0x00000030, 0x000000b8, 0x000000a2, 0x00000f36,
        0x0003003e, 0x000000b8, 0x00000f6d, 0x000200f9, 0x00000090, 0x000200f8, 0x00000090, 0x00050080,
        0x00000010, 0x000000ba, 0x00000f36, 0x000000ac, 0x000200f9, 0x0000008d, 0x000200f8, 0x0000008f,
        0x000200f9, 0x000000bc, 0x000200f8, 0x000000bc, 0x000700f5, 0x00000010, 0x00000f37, 0x00000011,
        0x0000008f, 0x000000d7, 0x000000bd, 0x000500b0, 0x00000058, 0x000000c2, 0x00000f37, 0x00000041,
        0x000400f6, 0x000000be, 0x000000bd, 0x00000000, 0x000400fa, 0x000000c2, 0x000000bd, 0x000000be,
        0x000200f8, 0x000000bd, 0x00050041, 0x00000009, 0x000000c8, 0x000000c5, 0x00000f37, 0x0003003e,
        0x000000c8, 0x000000c7, 0x00050041, 0x00000009, 0x000000cc, 0x000000c9, 0x00000f37, 0x0003003e,
        0x000000cc, 0x000000cb, 0x00050041, 0x00000008, 0x000000d2, 0x000000cf, 0x00000f37, 0x0003003e,
        0x000000d2, 0x000000d1, 0x00050041, 0x00000008, 0x000000d5, 0x000000d3, 0x00000f37, 0x0003003e,
        0x000000d5, 0x000000d1, 0x00050080, 0x00000010, 0x000000d7, 0x00000f37, 0x000000ac, 0x000200f9,
        0x000000bc, 0x000200f8, 0x000000be, 0x00050084, 0x00000010, 0x000000db, 0x0000004d, 0x00000057,
        0x00050084, 0x00000010, 0x000000df, 0x0000004d, 0x000000de, 0x000500c7, 0x00000010, 0x000000e9,
        0x00000037, 0x000000e8, 0x000500c2, 0x00000010, 0x000000ec, 0x00000037, 0x00000082, 0x00050084,
        0x00000010, 0x000000ef, 0x00000070, 0x0000001f, 0x00050080, 0x00000010, 0x000000f2, 0x000000ef,
        0x00000018, 0x000200f9, 0x000000f4, 0x000200f8, 0x000000f4, 0x000700f5, 0x00000010, 0x00000f38,
        0x00000011, 0x000000be, 0x000007e4, 0x000000f7, 0x000500b0, 0x00000058, 0x000000fb, 0x00000f38,
        0x00000f35, 0x000400f6, 0x000000f6, 0x000000f7, 0x00000002, 0x000400fa, 0x000000fb, 0x000000f5,
        0x000000f6, 0x000200f8, 0x000000f5, 0x000200f9, 0x000000fd, 0x000200f8, 0x000000fd, 0x000700f5,
        0x00000010, 0x00000f40, 0x00000011, 0x000000f5, 0x0000010b, 0x000000fe, 0x000500b0, 0x00000058,
        0x00000103, 0x00000f40, 0x00000041, 0x000400f6, 0x000000ff, 0x000000fe, 0x00000000, 0x000400fa,
        0x00000103, 0x000000fe, 0x000000ff, 0x000200f8, 0x000000fe, 0x00050041, 0x00000008, 0x00000106,
        0x00000104, 0x00000f40, 0x0003003e, 0x00000106, 0x000000d1, 0x00050041, 0x00000008, 0x00000109,
        0x00000107, 0x00000f40, 0x0003003e, 0x00000109, 0x000000d1, 0x00050080, 0x00000010, 0x0000010b,
        0x00000f40, 0x000000ac, 0x000200f9, 0x000000fd, 0x000200f8, 0x000000ff, 0x000200f9, 0x0000010d,
        0x000200f8, 0x0000010d, 0x000700f5, 0x00000010, 0x00000f41, 0x00000011, 0x000000ff, 0x00000383,
        0x00000110, 0x000500b0, 0x00000058, 0x00000113, 0x00000f41, 0x0000001f, 0x000400f6, 0x0000010f,
        0x00000110, 0x00000002, 0x000400fa, 0x00000113, 0x0000010e, 0x0000010f, 0x000200f8, 0x0000010e,
        0x00050084, 0x00000010, 0x00000116, 0x00000f41, 0x00000050, 0x00050080, 0x00000010, 0x0000011a,
        0x00000116, 0x00000070, 0x00050084, 0x00000010, 0x0000011d, 0x00000070, 0x000000de, 0x000200f9,
        0x0000011f, 0x000200f8, 0x0000011f, 0x000700f5, 0x00000010, 0x00000f68, 0x00000011, 0x0000010e,
        0x00000159, 0x00000120, 0x000500b0, 0x00000058, 0x00000126, 0x00000f68, 0x00000125, 0x000400f6,
        0x00000121, 0x00000120, 0x00000000, 0x000400fa, 0x00000126, 0x00000120, 0x00000121, 0x000200f8,
        0x00000120, 0x00050084, 0x00000010, 0x00000129, 0x00000f68, 0x00000050, 0x00050080, 0x00000010,
        0x0000012b, 0x00000129, 0x0000006c, 0x00050080, 0x00000010, 0x0000012f, 0x00000f38, 0x0000012b,
        0x0007000c, 0x00000010, 0x00000131, 0x00000001, 0x00000026, 0x0000012f, 0x00000068, 0x000500c2,
        0x00000010, 0x00000134, 0x0000012b, 0x00000082, 0x000500c7, 0x00000010, 0x00000137, 0x0000012b,
        0x000000e8, 0x000500c2, 0x00000010, 0x00000140, 0x00000137, 0x000000ac, 0x00050084, 0x00000010,
        0x00000141, 0x00000140, 0x000000b4, 0x00050080, 0x00000010, 0x00000142, 0x0000011d, 0x00000141,
        0x00050084, 0x00000010, 0x00000144, 0x00000134, 0x0000001f, 0x00050080, 0x00000010, 0x00000145,
        0x00000142, 0x00000144, 0x000500c7, 0x00000010, 0x00000147, 0x0000012b, 0x00000018, 0x00050080,
        0x00000010, 0x00000148, 0x00000145, 0x00000147, 0x00050080, 0x00000010, 0x0000014f, 0x000000db,
        0x00000131, 0x00050084, 0x00000010, 0x00000150, 0x0000014f, 0x000000b4, 0x00050080, 0x00000010,
        0x00000152, 0x00000150, 0x0000011a, 0x00060041, 0x00000153, 0x00000154, 0x0000014c, 0x00000077,
        0x00000152, 0x0004003d, 0x00000139, 0x00000155, 0x00000154, 0x00050041, 0x00000156, 0x00000157,
        0x0000013d, 0x00000148, 0x0003003e, 0x00000157, 0x00000155, 0x00050080, 0x00000010, 0x00000159,
        0x00000f68, 0x000000ac, 0x000200f9, 0x0000011f, 0x000200f8, 0x00000121, 0x000400e0, 0x0000001f,
        0x0000001f, 0x0000015a, 0x000200f9, 0x0000015c, 0x000200f8, 0x0000015c, 0x000700f5, 0x00000010,
        0x00000f69, 0x00000011, 0x00000121, 0x00000381, 0x0000015d, 0x000500b0, 0x00000058, 0x00000162,
        0x00000f69, 0x00000050, 0x000400f6, 0x0000015e, 0x0000015d, 0x00000002, 0x000400fa, 0x00000162,
        0x0000015d, 0x0000015e, 0x000200f8, 0x0000015d, 0x00050080, 0x00000010, 0x00000166, 0x00000116,
        0x00000f69, 0x00050041, 0x00000030, 0x0000016c, 0x000000a2, 0x00000077, 0x0004003d, 0x00000010,
        0x0000016d, 0x0000016c, 0x00050080, 0x00000010, 0x0000016f, 0x0000016d, 0x00000166, 0x00060041,
        0x00000170, 0x00000171, 0x0000016b, 0x00000077, 0x0000016f, 0x0004003d, 0x00000007, 0x00000172,
        0x00000171, 0x00050041, 0x00000030, 0x00000174, 0x000000a2, 0x000000ac, 0x0004003d, 0x00000010,
        0x00000175, 0x00000174, 0x00050080, 0x00000010, 0x00000177, 0x00000175, 0x00000166, 0x00060041,
        0x00000170, 0x00000178, 0x0000016b, 0x00000077, 0x00000177, 0x0004003d, 0x00000007, 0x00000179,
        0x00000178, 0x00050041, 0x00000030, 0x0000017b, 0x000000a2, 0x00000065, 0x0004003d, 0x00000010,
        0x0000017c, 0x0000017b, 0x00050080, 0x00000010, 0x0000017e, 0x0000017c, 0x00000166, 0x00060041,
        0x00000170, 0x0000017f, 0x0000016b, 0x00000077, 0x0000017e, 0x0004003d, 0x00000007, 0x00000180,
        0x0000017f, 0x00050041, 0x00000030, 0x00000182, 0x000000a2, 0x00000082, 0x0004003d, 0x00000010,
        0x00000183, 0x00000182, 0x00050080, 0x00000010, 0x00000185, 0x00000183, 0x00000166, 0x00060041,
        0x00000170, 0x00000186, 0x0000016b, 0x00000077, 0x00000185, 0x0004003d, 0x00000007, 0x00000187,
        0x00000186, 0x00050041, 0x00000030, 0x00000189, 0x000000a2, 0x0000006b, 0x0004003d, 0x00000010,
        0x0000018a, 0x00000189, 0x00050080, 0x00000010, 0x0000018c, 0x0000018a, 0x00000166, 0x00060041,
        0x00000170, 0x0000018d, 0x0000016b, 0x00000077, 0x0000018c, 0x0004003d, 0x00000007, 0x0000018e,
        0x0000018d, 0x00050041, 0x00000030, 0x00000190, 0x000000a2, 0x00000061, 0x0004003d, 0x00000010,
        0x00000191, 0x00000190, 0x00050080, 0x00000010, 0x00000193, 0x00000191, 0x00000166, 0x00060041,
        0x00000170, 0x00000194, 0x0000016b, 0x00000077, 0x00000193, 0x0004003d, 0x00000007, 0x00000195,
        0x00000194, 0x00050084, 0x00000010, 0x00000198, 0x00000f69, 0x000000de, 0x00050080, 0x00000010,
        0x0000019b, 0x00000198, 0x000000ef, 0x00050041, 0x00000156, 0x0000019e, 0x0000013d, 0x0000019b,
        0x0004003d, 0x00000139, 0x0000019f, 0x0000019e, 0x00040073, 0x00000007, 0x000001a0, 0x0000019f,
        0x00050080, 0x00000010, 0x000001a3, 0x0000019b, 0x00000018, 0x00050041, 0x00000156, 0x000001a4,
        0x0000013d, 0x000001a3, 0x0004003d, 0x00000139, 0x000001a5, 0x000001a4, 0x00040073, 0x00000007,
        0x000001a6, 0x000001a5, 0x00050080, 0x00000010, 0x000001a9, 0x0000019b, 0x000000b4, 0x00050041,
        0x00000156, 0x000001aa, 0x0000013d, 0x000001a9, 0x0004003d, 0x00000139, 0x000001ab, 0x000001aa,
        0x00040073, 0x00000007, 0x000001ac, 0x000001ab, 0x00050080, 0x00000010, 0x000001b0, 0x0000019b,
        0x000001af, 0x00050041, 0x00000156, 0x000001b1, 0x0000013d, 0x000001b0, 0x0004003d, 0x00000139,
        0x000001b2, 0x000001b1, 0x00040073, 0x00000007, 0x000001b3, 0x000001b2, 0x00060041, 0x00000009,
        0x000001b9, 0x00000104, 0x00000077, 0x00000011, 0x0004003d, 0x00000006, 0x000001ba, 0x000001b9,
        0x00050051, 0x00000006, 0x00000858, 0x00000172, 0x00000000, 0x00050051, 0x00000006, 0x0000085a,
        0x000001a0, 0x00000000, 0x0008000c, 0x00000006, 0x0000085c, 0x00000001, 0x00000032, 0x00000858,
        0x0000085a, 0x000001ba, 0x00050051, 0x00000006, 0x0000085e, 0x00000172, 0x00000001, 0x00050051,
        0x00000006, 0x00000860, 0x000001a0, 0x00000001, 0x0008000c, 0x00000006, 0x00000862, 0x00000001,
        0x00000032, 0x0000085e, 0x00000860, 0x0000085c, 0x00050051, 0x00000006, 0x00000864, 0x00000172,
        0x00000002, 0x00050051, 0x00000006, 0x00000866, 0x000001a0, 0x00000002, 0x0008000c, 0x00000006,
        0x00000868, 0x00000001, 0x00000032, 0x00000864, 0x00000866, 0x00000862, 0x00050051, 0x00000006,
        0x0000086a, 0x00000172, 0x00000003, 0x00050051, 0x00000006, 0x0000086c, 0x000001a0, 0x00000003,
        0x0008000c, 0x00000006, 0x0000086e, 0x00000001, 0x00000032, 0x0000086a, 0x0000086c, 0x00000868,
        0x0003003e, 0x000001b9, 0x0000086e, 0x00060041, 0x00000009, 0x000001c2, 0x00000104, 0x00000077,
        0x00000018, 0x0004003d, 0x00000006, 0x000001c3, 0x000001c2, 0x00050051, 0x00000006, 0x00000875,
        0x000001a6, 0x00000000, 0x0008000c, 0x00000006, 0x00000877, 0x00000001, 0x00000032, 0x00000858,
        0x00000875, 0x000001c3, 0x00050051, 0x00000006, 0x0000087b, 0x000001a6, 0x00000001, 0x0008000c,
        0x00000006, 0x0000087d, 0x00000001, 0x00000032, 0x0000085e, 0x0000087b, 0x00000877, 0x00050051,
        0x00000006, 0x00000881, 0x000001a6, 0x00000002, 0x0008000c, 0x00000006, 0x00000883, 0x00000001,
        0x00000032, 0x00000864, 0x00000881, 0x0000087d, 0x00050051, 0x00000006, 0x00000887, 0x000001a6,
        0x00000003, 0x0008000c, 0x00000006, 0x00000889, 0x00000001, 0x00000032, 0x0000086a, 0x00000887,
        0x00000883, 0x0003003e, 0x000001c2, 0x00000889, 0x00060041, 0x00000009, 0x000001cb, 0x00000104,
        0x00000077, 0x0000001f, 0x0004003d, 0x00000006, 0x000001cc, 0x000001cb, 0x00050051, 0x00000006,
        0x00000890, 0x000001ac, 0x00000000, 0x0008000c, 0x00000006, 0x00000892, 0x00000001, 0x00000032,
        0x00000858, 0x00000890, 0x000001cc, 0x00050051, 0x00000006, 0x00000896, 0x000001ac, 0x00000001,
        0x0008000c, 0x00000006, 0x00000898, 0x00000001, 0x00000032, 0x0000085e, 0x00000896, 0x00000892,
        0x00050051, 0x00000006, 0x0000089c, 0x000001ac, 0x00000002, 0x0008000c, 0x00000006, 0x0000089e,
        0x00000001, 0x00000032, 0x00000864, 0x0000089c, 0x00000898, 0x00050051, 0x00000006, 0x000008a2,
        0x000001ac, 0x00000003, 0x0008000c, 0x00000006, 0x000008a4, 0x00000001, 0x00000032, 0x0000086a,
        0x000008a2, 0x0000089e, 0x0003003e, 0x000001cb, 0x000008a4, 0x00060041, 0x00000009, 0x000001d4,
        0x00000104, 0x00000077, 0x00000026, 0x0004003d, 0x00000006, 0x000001d5, 0x000001d4, 0x00050051,
        0x00000006, 0x000008ab, 0x000001b3, 0x00000000, 0x0008000c, 0x00000006, 0x000008ad, 0x00000001,
        0x00000032, 0x00000858, 0x000008ab, 0x000001d5, 0x00050051, 0x00000006, 0x000008b1, 0x000001b3,
        0x00000001, 0x0008000c, 0x00000006, 0x000008b3, 0x00000001, 0x00000032, 0x0000085e, 0x000008b1,
        0x000008ad, 0x00050051, 0x00000006, 0x000008b7, 0x000001b3, 0x00000002, 0x0008000c, 0x00000006,
        0x000008b9, 0x00000001, 0x00000032, 0x00000864, 0x000008b7, 0x000008b3, 0x00050051, 0x00000006,
        0x000008bd, 0x000001b3, 0x00000003, 0x0008000c, 0x00000006, 0x000008bf, 0x00000001, 0x00000032,
        0x0000086a, 0x000008bd, 0x000008b9, 0x0003003e, 0x000001d4, 0x000008bf, 0x00060041, 0x00000009,
        0x000001dd, 0x00000104, 0x000000ac, 0x00000011, 0x0004003d, 0x00000006, 0x000001de, 0x000001dd,
        0x00050051, 0x00000006, 0x000008c4, 0x00000179, 0x00000000, 0x0008000c, 0x00000006, 0x000008c8,
        0x00000001, 0x00000032, 0x000008c4, 0x0000085a, 0x000001de, 0x00050051, 0x00000006, 0x000008ca,
        0x00000179, 0x00000001, 0x0008000c, 0x00000006, 0x000008ce, 0x00000001, 0x00000032, 0x000008ca,
        0x00000860, 0x000008c8, 0x00050051, 0x00000006, 0x000008d0, 0x00000179, 0x00000002, 0x0008000c,
        0x00000006, 0x000008d4, 0x00000001, 0x00000032, 0x000008d0, 0x00000866, 0x000008ce, 0x00050051,
        0x00000006, 0x000008d6, 0x00000179, 0x00000003, 0x0008000c, 0x00000006, 0x000008da, 0x00000001,
        0x00000032, 0x000008d6, 0x0000086c, 0x000008d4, 0x0003003e, 0x000001dd, 0x000008da, 0x00060041,
        0x00000009, 0x000001e6, 0x00000104, 0x000000ac, 0x00000018, 0x0004003d, 0x00000006, 0x000001e7,
        0x000001e6, 0x0008000c, 0x00000006, 0x000008e3, 0x00000001, 0x00000032, 0x000008c4, 0x00000875,
        0x000001e7, 0x0008000c, 0x00000006, 0x000008e9, 0x00000001, 0x00000032, 0x000008ca, 0x0000087b,
        0x000008e3, 0x0008000c, 0x00000006, 0x000008ef, 0x00000001, 0x00000032, 0x000008d0, 0x00000881,
        0x000008e9, 0x0008000c, 0x00000006, 0x000008f5, 0x00000001, 0x00000032, 0x000008d6, 0x00000887,
        0x000008ef, 0x0003003e, 0x000001e6, 0x000008f5, 0x00060041, 0x00000009, 0x000001ef, 0x00000104,
        0x000000ac, 0x0000001f, 0x0004003d, 0x00000006, 0x000001f0, 0x000001ef, 0x0008000c, 0x00000006,
        0x000008fe, 0x00000001, 0x00000032, 0x000008c4, 0x00000890, 0x000001f0, 0x0008000c, 0x00000006,
        0x00000904, 0x00000001, 0x00000032, 0x000008ca, 0x00000896, 0x000008fe, 0x0008000c, 0x00000006,
        0x0000090a, 0x00000001, 0x00000032, 0x000008d0, 0x0000089c, 0x00000904, 0x0008000c, 0x00000006,
        0x00000910, 0x00000001, 0x00000032, 0x000008d6, 0x000008a2, 0x0000090a, 0x0003003e, 0x000001ef,
        0x00000910, 0x00060041, 0x00000009, 0x000001f8, 0x00000104, 0x000000ac, 0x00000026, 0x0004003d,
        0x00000006, 0x000001f9, 0x000001f8, 0x0008000c, 0x00000006, 0x00000919, 0x00000001, 0x00000032,
        0x000008c4, 0x000008ab, 0x000001f9, 0x0008000c, 0x00000006, 0x0000091f, 0x00000001, 0x00000032,
        0x000008ca, 0x000008b1, 0x00000919, 0x0008000c, 0x00000006, 0x00000925, 0x00000001, 0x00000032,
        0x000008d0, 0x000008b7, 0x0000091f, 0x0008000c, 0x00000006, 0x0000092b, 0x00000001, 0x00000032,
        0x000008d6, 0x000008bd, 0x00000925, 0x0003003e, 0x000001f8, 0x0000092b, 0x00060041, 0x00000009,
        0x00000201, 0x00000104, 0x00000065, 0x00000011, 0x0004003d, 0x00000006, 0x00000202, 0x00000201,
        0x00050051, 0x00000006, 0x00000930, 0x00000180, 0x00000000, 0x0008000c, 0x00000006, 0x00000934,
        0x00000001, 0x00000032, 0x00000930, 0x0000085a, 0x00000202, 0x00050051, 0x00000006, 0x00000936,
        0x00000180, 0x00000001, 0x0008000c, 0x00000006, 0x0000093a, 0x00000001, 0x00000032, 0x00000936,
        0x00000860, 0x00000934, 0x00050051, 0x00000006, 0x0000093c, 0x00000180, 0x00000002, 0x0008000c,
        0x00000006, 0x00000940, 0x00000001, 0x00000032, 0x0000093c, 0x00000866, 0x0000093a, 0x00050051,
        0x00000006, 0x00000942, 0x00000180, 0x00000003, 0x0008000c, 0x00000006, 0x00000946, 0x00000001,
        0x00000032, 0x00000942, 0x0000086c, 0x00000940, 0x0003003e, 0x00000201, 0x00000946, 0x00060041,
        0x00000009, 0x0000020a, 0x00000104, 0x00000065, 0x00000018, 0x0004003d, 0x00000006, 0x0000020b,
        0x0000020a, 0x0008000c, 0x00000006, 0x0000094f, 0x00000001, 0x00000032, 0x00000930, 0x00000875,
        0x0000020b, 0x0008000c, 0x00000006, 0x00000955, 0x00000001, 0x00000032, 0x00000936, 0x0000087b,
        0x0000094f, 0x0008000c, 0x00000006, 0x0000095b, 0x00000001, 0x00000032, 0x0000093c, 0x00000881,
        0x00000955, 0x0008000c, 0x00000006, 0x00000961, 0x00000001, 0x00000032, 0x00000942, 0x00000887,
        0x0000095b, 0x0003003e, 0x0000020a, 0x00000961, 0x00060041, 0x00000009, 0x00000213, 0x00000104,
        0x00000065, 0x0000001f, 0x0004003d, 0x00000006, 0x00000214, 0x00000213, 0x0008000c, 0x00000006,
        0x0000096a, 0x00000001, 0x00000032, 0x00000930, 0x00000890, 0x00000214, 0x0008000c, 0x00000006,
        0x00000970, 0x00000001, 0x00000032, 0x00000936, 0x00000896, 0x0000096a, 0x0008000c, 0x00000006,
        0x00000976, 0x00000001, 0x00000032, 0x0000093c, 0x0000089c, 0x00000970, 0x0008000c, 0x00000006,
        0x0000097c, 0x00000001, 0x00000032, 0x00000942, 0x000008a2, 0x00000976, 0x0003003e, 0x00000213,
        0x0000097c, 0x00060041, 0x00000009, 0x0000021c, 0x00000104, 0x00000065, 0x00000026, 0x0004003d,
        0x00000006, 0x0000021d, 0x0000021c, 0x0008000c, 0x00000006, 0x00000985, 0x00000001, 0x00000032,
        0x00000930, 0x000008ab, 0x0000021d, 0x0008000c, 0x00000006, 0x0000098b, 0x00000001, 0x00000032,
        0x00000936, 0x000008b1, 0x00000985, 0x0008000c, 0x00000006, 0x00000991, 0x00000001, 0x00000032,
        0x0000093c, 0x000008b7, 0x0000098b, 0x0008000c, 0x00000006, 0x00000997, 0x00000001, 0x00000032,
        0x00000942, 0x000008bd, 0x00000991, 0x0003003e, 0x0000021c, 0x00000997, 0x00060041, 0x00000009,
        0x00000225, 0x00000104, 0x00000082, 0x00000011, 0x0004003d, 0x00000006, 0x00000226, 0x00000225,
        0x00050051, 0x00000006, 0x0000099c, 0x00000187, 0x00000000, 0x0008000c, 0x00000006, 0x000009a0,
        0x00000001, 0x00000032, 0x0000099c, 0x0000085a, 0x00000226, 0x00050051, 0x00000006, 0x000009a2,
        0x00000187, 0x00000001, 0x0008000c, 0x00000006, 0x000009a6, 0x00000001, 0x00000032, 0x000009a2,
        0x00000860, 0x000009a0, 0x00050051, 0x00000006, 0x000009a8, 0x00000187, 0x00000002, 0x0008000c,
        0x00000006, 0x000009ac, 0x00000001, 0x00000032, 0x000009a8, 0x00000866, 0x000009a6, 0x00050051,
        0x00000006, 0x000009ae, 0x00000187, 0x00000003, 0x0008000c, 0x00000006, 0x000009b2, 0x00000001,
        0x00000032, 0x000009ae, 0x0000086c, 0x000009ac, 0x0003003e, 0x00000225, 0x000009b2, 0x00060041,
        0x00000009, 0x0000022e, 0x00000104, 0x00000082, 0x00000018, 0x0004003d, 0x00000006, 0x0000022f,
        0x0000022e, 0x0008000c, 0x00000006, 0x000009bb, 0x00000001, 0x00000032, 0x0000099c, 0x00000875,
        0x0000022f, 0x0008000c, 0x00000006, 0x000009c1, 0x00000001, 0x00000032, 0x000009a2, 0x0000087b,
        0x000009bb, 0x0008000c, 0x00000006, 0x000009c7, 0x00000001, 0x00000032, 0x000009a8, 0x00000881,
        0x000009c1, 0x0008000c, 0x00000006, 0x000009cd, 0x00000001, 0x00000032, 0x000009ae, 0x00000887,
        0x000009c7, 0x0003003e, 0x0000022e, 0x000009cd, 0x00060041, 0x00000009, 0x00000237, 0x00000104,
        0x00000082, 0x0000001f, 0x0004003d, 0x00000006, 0x00000238, 0x00000237, 0x0008000c, 0x00000006,
        0x000009d6, 0x00000001, 0x00000032, 0x0000099c, 0x00000890, 0x00000238, 0x0008000c, 0x00000006,
        0x000009dc, 0x00000001, 0x00000032, 0x000009a2, 0x00000896, 0x000009d6, 0x0008000c, 0x00000006,
        0x000009e2, 0x00000001, 0x00000032, 0x000009a8, 0x0000089c, 0x000009dc, 0x0008000c, 0x00000006,
        0x000009e8, 0x00000001, 0x00000032, 0x000009ae, 0x000008a2, 0x000009e2, 0x0003003e, 0x00000237,
        0x000009e8, 0x00060041, 0x00000009, 0x00000240, 0x00000104, 0x00000082, 0x00000026, 0x0004003d,
        0x00000006, 0x00000241, 0x00000240, 0x0008000c, 0x00000006, 0x000009f1, 0x00000001, 0x00000032,
        0x0000099c, 0x000008ab, 0x00000241, 0x0008000c, 0x00000006, 0x000009f7, 0x00000001, 0x00000032,
        0x000009a2, 0x000008b1, 0x000009f1, 0x0008000c, 0x00000006, 0x000009fd, 0x00000001, 0x00000032,
        0x000009a8, 0x000008b7, 0x000009f7, 0x0008000c, 0x00000006, 0x00000a03, 0x00000001, 0x00000032,
        0x000009ae, 0x000008bd, 0x000009fd, 0x0003003e, 0x00000240, 0x00000a03, 0x00060041, 0x00000009,
        0x00000249, 0x00000104, 0x0000006b, 0x00000011, 0x0004003d, 0x00000006, 0x0000024a, 0x00000249,
        0x00050051, 0x00000006, 0x00000a08, 0x0000018e, 0x00000000, 0x0008000c, 0x00000006, 0x00000a0c,
        0x00000001, 0x00000032, 0x00000a08, 0x0000085a, 0x0000024a, 0x00050051, 0x00000006, 0x00000a0e,
        0x0000018e, 0x00000001, 0x0008000c, 0x00000006, 0x00000a12, 0x00000001, 0x00000032, 0x00000a0e,
        0x00000860, 0x00000a0c, 0x00050051, 0x00000006, 0x00000a14, 0x0000018e, 0x00000002, 0x0008000c,
        0x00000006, 0x00000a18, 0x00000001, 0x00000032, 0x00000a14, 0x00000866, 0x00000a12, 0x00050051,
        0x00000006, 0x00000a1a, 0x0000018e, 0x00000003, 0x0008000c, 0x00000006, 0x00000a1e, 0x00000001,
        0x00000032, 0x00000a1a, 0x0000086c, 0x00000a18, 0x0003003e, 0x00000249, 0x00000a1e, 0x00060041,
        0x00000009, 0x00000252, 0x00000104, 0x0000006b, 0x00000018, 0x0004003d, 0x00000006, 0x00000253,
        0x00000252, 0x0008000c, 0x00000006, 0x00000a27, 0x00000001, 0x00000032, 0x00000a08, 0x00000875,
        0x00000253, 0x0008000c, 0x00000006, 0x00000a2d, 0x00000001, 0x00000032, 0x00000a0e, 0x0000087b,
        0x00000a27, 0x0008000c, 0x00000006, 0x00000a33, 0x00000001, 0x00000032, 0x00000a14, 0x00000881,
        0x00000a2d, 0x0008000c, 0x00000006, 0x00000a39, 0x00000001, 0x00000032, 0x00000a1a, 0x00000887,
        0x00000a33, 0x0003003e, 0x00000252, 0x00000a39, 0x00060041, 0x00000009, 0x0000025b, 0x00000104,
        0x0000006b, 0x0000001f, 0x0004003d, 0x00000006, 0x0000025c, 0x0000025b, 0x0008000c, 0x00000006,
        0x00000a42, 0x00000001, 0x00000032, 0x00000a08, 0x00000890, 0x0000025c, 0x0008000c, 0x00000006,
        0x00000a48, 0x00000001, 0x00000032, 0x00000a0e, 0x00000896, 0x00000a42, 0x0008000c, 0x00000006,
        0x00000a4e, 0x00000001, 0x00000032, 0x00000a14, 0x0000089c, 0x00000a48, 0x0008000c, 0x00000006,
        0x00000a54, 0x00000001, 0x00000032, 0x00000a1a, 0x000008a2, 0x00000a4e, 0x0003003e, 0x0000025b,
        0x00000a54, 0x00060041, 0x00000009, 0x00000264, 0x00000104, 0x0000006b, 0x00000026, 0x0004003d,
        0x00000006, 0x00000265, 0x00000264, 0x0008000c, 0x00000006, 0x00000a5d, 0x00000001, 0x00000032,
        0x00000a08, 0x000008ab, 0x00000265, 0x0008000c, 0x00000006, 0x00000a63, 0x00000001, 0x00000032,
        0x00000a0e, 0x000008b1, 0x00000a5d, 0x0008000c, 0x00000006, 0x00000a69, 0x00000001, 0x00000032,
        0x00000a14, 0x000008b7, 0x00000a63, 0x0008000c, 0x00000006, 0x00000a6f, 0x00000001, 0x00000032,
        0x00000a1a, 0x000008bd, 0x00000a69, 0x0003003e, 0x00000264, 0x00000a6f, 0x00060041, 0x00000009,
        0x0000026d, 0x00000104, 0x00000061, 0x00000011, 0x0004003d, 0x00000006, 0x0000026e, 0x0000026d,
        0x00050051, 0x00000006, 0x00000a74, 0x00000195, 0x00000000, 0x0008000c, 0x00000006, 0x00000a78,
        0x00000001, 0x00000032, 0x00000a74, 0x0000085a, 0x0000026e, 0x00050051, 0x00000006, 0x00000a7a,
        0x00000195, 0x00000001, 0x0008000c, 0x00000006, 0x00000a7e, 0x00000001, 0x00000032, 0x00000a7a,
        0x00000860, 0x00000a78, 0x00050051, 0x00000006, 0x00000a80, 0x00000195, 0x00000002, 0x0008000c,
        0x00000006, 0x00000a84, 0x00000001, 0x00000032, 0x00000a80, 0x00000866, 0x00000a7e, 0x00050051,
        0x00000006, 0x00000a86, 0x00000195, 0x00000003, 0x0008000c, 0x00000006, 0x00000a8a, 0x00000001,
        0x00000032, 0x00000a86, 0x0000086c, 0x00000a84, 0x0003003e, 0x0000026d, 0x00000a8a, 0x00060041,
        0x00000009, 0x00000276, 0x00000104, 0x00000061, 0x00000018, 0x0004003d, 0x00000006, 0x00000277,
        0x00000276, 0x0008000c, 0x00000006, 0x00000a93, 0x00000001, 0x00000032, 0x00000a74, 0x00000875,
        0x00000277, 0x0008000c, 0x00000006, 0x00000a99, 0x00000001, 0x00000032, 0x00000a7a, 0x0000087b,
        0x00000a93, 0x0008000c, 0x00000006, 0x00000a9f, 0x00000001, 0x00000032, 0x00000a80, 0x00000881,
        0x00000a99, 0x0008000c, 0x00000006, 0x00000aa5, 0x00000001, 0x00000032, 0x00000a86, 0x00000887,
        0x00000a9f, 0x0003003e, 0x00000276, 0x00000aa5, 0x00060041, 0x00000009, 0x0000027f, 0x00000104,
        0x00000061, 0x0000001f, 0x0004003d, 0x00000006, 0x00000280, 0x0000027f, 0x0008000c, 0x00000006,
        0x00000aae, 0x00000001, 0x00000032, 0x00000a74, 0x00000890, 0x00000280, 0x0008000c, 0x00000006,
        0x00000ab4, 0x00000001, 0x00000032, 0x00000a7a, 0x00000896, 0x00000aae, 0x0008000c, 0x00000006,
        0x00000aba, 0x00000001, 0x00000032, 0x00000a80, 0x0000089c, 0x00000ab4, 0x0008000c, 0x00000006,
        0x00000ac0, 0x00000001, 0x00000032, 0x00000a86, 0x000008a2, 0x00000aba, 0x0003003e, 0x0000027f,
        0x00000ac0, 0x00060041, 0x00000009, 0x00000288, 0x00000104, 0x00000061, 0x00000026, 0x0004003d,
        0x00000006, 0x00000289, 0x00000288, 0x0008000c, 0x00000006, 0x00000ac9, 0x00000001, 0x00000032,
        0x00000a74, 0x000008ab, 0x00000289, 0x0008000c, 0x00000006, 0x00000acf, 0x00000001, 0x00000032,
        0x00000a7a, 0x000008b1, 0x00000ac9, 0x0008000c, 0x00000006, 0x00000ad5, 0x00000001, 0x00000032,
        0x00000a80, 0x000008b7, 0x00000acf, 0x0008000c, 0x00000006, 0x00000adb, 0x00000001, 0x00000032,
        0x00000a86, 0x000008bd, 0x00000ad5, 0x0003003e, 0x00000288, 0x00000adb, 0x00050080, 0x00000010,
        0x0000028f, 0x0000019b, 0x0000028e, 0x00050041, 0x00000156, 0x00000290, 0x0000013d, 0x0000028f,
        0x0004003d, 0x00000139, 0x00000291, 0x00000290, 0x00040073, 0x00000007, 0x00000292, 0x00000291,
        0x00050080, 0x00000010, 0x00000296, 0x0000019b, 0x00000295, 0x00050041, 0x00000156, 0x00000297,
        0x0000013d, 0x00000296, 0x0004003d, 0x00000139, 0x00000298, 0x00000297, 0x00040073, 0x00000007,
        0x00000299, 0x00000298, 0x00050080, 0x00000010, 0x0000029d, 0x0000019b, 0x0000029c, 0x00050041,
        0x00000156, 0x0000029e, 0x0000013d, 0x0000029d, 0x0004003d, 0x00000139, 0x0000029f, 0x0000029e,
        0x00040073, 0x00000007, 0x000002a0, 0x0000029f, 0x00050080, 0x00000010, 0x000002a4, 0x0000019b,
        0x000002a3, 0x00050041, 0x00000156, 0x000002a5, 0x0000013d, 0x000002a4, 0x0004003d, 0x00000139,
        0x000002a6, 0x000002a5, 0x00040073, 0x00000007, 0x000002a7, 0x000002a6, 0x00060041, 0x00000009,
        0x000002ad, 0x00000107, 0x00000077, 0x00000011, 0x0004003d, 0x00000006, 0x000002ae, 0x000002ad,
        0x00050051, 0x00000006, 0x00000ae2, 0x00000292, 0x00000000, 0x0008000c, 0x00000006, 0x00000ae4,
        0x00000001, 0x00000032, 0x00000858, 0x00000ae2, 0x000002ae, 0x00050051, 0x00000006, 0x00000ae8,
        0x00000292, 0x00000001, 0x0008000c, 0x00000006, 0x00000aea, 0x00000001, 0x00000032, 0x0000085e,
        0x00000ae8, 0x00000ae4, 0x00050051, 0x00000006, 0x00000aee, 0x00000292, 0x00000002, 0x0008000c,
        0x00000006, 0x00000af0, 0x00000001, 0x00000032, 0x00000864, 0x00000aee, 0x00000aea, 0x00050051,
        0x00000006, 0x00000af4, 0x00000292, 0x00000003, 0x0008000c, 0x00000006, 0x00000af6, 0x00000001,
        0x00000032, 0x0000086a, 0x00000af4, 0x00000af0, 0x0003003e, 0x000002ad, 0x00000af6, 0x00060041,
        0x00000009, 0x000002b6, 0x00000107, 0x00000077, 0x00000018, 0x0004003d, 0x00000006, 0x000002b7,
        0x000002b6, 0x00050051, 0x00000006, 0x00000afd, 0x00000299, 0x00000000, 0x0008000c, 0x00000006,
        0x00000aff, 0x00000001, 0x00000032, 0x00000858, 0x00000afd, 0x000002b7, 0x00050051, 0x00000006,
        0x00000b03, 0x00000299, 0x00000001, 0x0008000c, 0x00000006, 0x00000b05, 0x00000001, 0x00000032,
        0x0000085e, 0x00000b03, 0x00000aff, 0x00050051, 0x00000006, 0x00000b09, 0x00000299, 0x00000002,
        0x0008000c, 0x00000006, 0x00000b0b, 0x00000001, 0x00000032, 0x00000864, 0x00000b09, 0x00000b05,
        0x00050051, 0x00000006, 0x00000b0f, 0x00000299, 0x00000003, 0x0008000c, 0x00000006, 0x00000b11,
        0x00000001, 0x00000032, 0x0000086a, 0x00000b0f, 0x00000b0b, 0x0003003e, 0x000002b6, 0x00000b11,
        0x00060041, 0x00000009, 0x000002bf, 0x00000107, 0x00000077, 0x0000001f, 0x0004003d, 0x00000006,
        0x000002c0, 0x000002bf, 0x00050051, 0x00000006, 0x00000b18, 0x000002a0, 0x00000000, 0x0008000c,
        0x00000006, 0x00000b1a, 0x00000001, 0x00000032, 0x00000858, 0x00000b18, 0x000002c0, 0x00050051,
        0x00000006, 0x00000b1e, 0x000002a0, 0x00000001, 0x0008000c, 0x00000006, 0x00000b20, 0x00000001,
        0x00000032, 0x0000085e, 0x00000b1e, 0x00000b1a, 0x00050051, 0x00000006, 0x00000b24, 0x000002a0,
        0x00000002, 0x0008000c, 0x00000006, 0x00000b26, 0x00000001, 0x00000032, 0x00000864, 0x00000b24,
        0x00000b20, 0x00050051, 0x00000006, 0x00000b2a, 0x000002a0, 0x00000003, 0x0008000c, 0x00000006,
        0x00000b2c, 0x00000001, 0x00000032, 0x0000086a, 0x00000b2a, 0x00000b26, 0x0003003e, 0x000002bf,
        0x00000b2c, 0x00060041, 0x00000009, 0x000002c8, 0x00000107, 0x00000077, 0x00000026, 0x0004003d,
        0x00000006, 0x000002c9, 0x000002c8, 0x00050051, 0x00000006, 0x00000b33, 0x000002a7, 0x00000000,
        0x0008000c, 0x00000006, 0x00000b35, 0x00000001, 0x00000032, 0x00000858, 0x00000b33, 0x000002c9,
        0x00050051, 0x00000006, 0x00000b39, 0x000002a7, 0x00000001, 0x0008000c, 0x00000006, 0x00000b3b,
        0x00000001, 0x00000032, 0x0000085e, 0x00000b39, 0x00000b35, 0x00050051, 0x00000006, 0x00000b3f,
        0x000002a7, 0x00000002, 0x0008000c, 0x00000006, 0x00000b41, 0x00000001, 0x00000032, 0x00000864,
        0x00000b3f, 0x00000b3b, 0x00050051, 0x00000006, 0x00000b45, 0x000002a7, 0x00000003, 0x0008000c,
        0x00000006, 0x00000b47, 0x00000001, 0x00000032, 0x0000086a, 0x00000b45, 0x00000b41, 0x0003003e,
        0x000002c8, 0x00000b47, 0x00060041, 0x00000009, 0x000002d1, 0x00000107, 0x000000ac, 0x00000011,
        0x0004003d, 0x00000006, 0x000002d2, 0x000002d1, 0x0008000c, 0x00000006, 0x00000b50, 0x00000001,
        0x00000032, 0x000008c4, 0x00000ae2, 0x000002d2, 0x0008000c, 0x00000006, 0x00000b56, 0x00000001,
        0x00000032, 0x000008ca, 0x00000ae8, 0x00000b50, 0x0008000c, 0x00000006, 0x00000b5c, 0x00000001,
        0x00000032, 0x000008d0, 0x00000aee, 0x00000b56, 0x0008000c, 0x00000006, 0x00000b62, 0x00000001,
        0x00000032, 0x000008d6, 0x00000af4, 0x00000b5c, 0x0003003e, 0x000002d1, 0x00000b62, 0x00060041,
        0x00000009, 0x000002da, 0x00000107, 0x000000ac, 0x00000018, 0x0004003d, 0x00000006, 0x000002db,
        0x000002da, 0x0008000c, 0x00000006, 0x00000b6b, 0x00000001, 0x00000032, 0x000008c4, 0x00000afd,
        0x000002db, 0x0008000c, 0x00000006, 0x00000b71, 0x00000001, 0x00000032, 0x000008ca, 0x00000b03,
        0x00000b6b, 0x0008000c, 0x00000006, 0x00000b77, 0x00000001, 0x00000032, 0x000008d0, 0x00000b09,
        0x00000b71, 0x0008000c, 0x00000006, 0x00000b7d, 0x00000001, 0x00000032, 0x000008d6, 0x00000b0f,
        0x00000b77, 0x0003003e, 0x000002da, 0x00000b7d, 0x00060041, 0x00000009, 0x000002e3, 0x00000107,
        0x000000ac, 0x0000001f, 0x0004003d, 0x00000006, 0x000002e4, 0x000002e3, 0x0008000c, 0x00000006,
        0x00000b86, 0x00000001, 0x00000032, 0x000008c4, 0x00000b18, 0x000002e4, 0x0008000c, 0x00000006,
        0x00000b8c, 0x00000001, 0x00000032, 0x000008ca, 0x00000b1e, 0x00000b86, 0x0008000c, 0x00000006,
        0x00000b92, 0x00000001, 0x00000032, 0x000008d0, 0x00000b24, 0x00000b8c, 0x0008000c, 0x00000006,
        0x00000b98, 0x00000001, 0x00000032, 0x000008d6, 0x00000b2a, 0x00000b92, 0x0003003e, 0x000002e3,
        0x00000b98, 0x00060041, 0x00000009, 0x000002ec, 0x00000107, 0x000000ac, 0x00000026, 0x0004003d,
        0x00000006, 0x000002ed, 0x000002ec, 0x0008000c, 0x00000006, 0x00000ba1, 0x00000001, 0x00000032,
        0x000008c4, 0x00000b33, 0x000002ed, 0x0008000c, 0x00000006, 0x00000ba7, 0x00000001, 0x00000032,
        0x000008ca, 0x00000b39, 0x00000ba1, 0x0008000c, 0x00000006, 0x00000bad, 0x00000001, 0x00000032,
        0x000008d0, 0x00000b3f, 0x00000ba7, 0x0008000c, 0x00000006, 0x00000bb3, 0x00000001, 0x00000032,
        0x000008d6, 0x00000b45, 0x00000bad, 0x0003003e, 0x000002ec, 0x00000bb3, 0x00060041, 0x00000009,
        0x000002f5, 0x00000107, 0x00000065, 0x00000011, 0x0004003d, 0x00000006, 0x000002f6, 0x000002f5,
        0x0008000c, 0x00000006, 0x00000bbc, 0x00000001, 0x00000032, 0x00000930, 0x00000ae2, 0x000002f6,
        0x0008000c, 0x00000006, 0x00000bc2, 0x00000001, 0x00000032, 0x00000936, 0x00000ae8, 0x00000bbc,
        0x0008000c, 0x00000006, 0x00000bc8, 0x00000001, 0x00000032, 0x0000093c, 0x00000aee, 0x00000bc2,
        0x0008000c, 0x00000006, 0x00000bce, 0x00000001, 0x00000032, 0x00000942, 0x00000af4, 0x00000bc8,
        0x0003003e, 0x000002f5, 0x00000bce, 0x00060041, 0x00000009, 0x000002fe, 0x00000107, 0x00000065,
        0x00000018, 0x0004003d, 0x00000006, 0x000002ff, 0x000002fe, 0x0008000c, 0x00000006, 0x00000bd7,
        0x00000001, 0x00000032, 0x00000930, 0x00000afd, 0x000002ff, 0x0008000c, 0x00000006, 0x00000bdd,
        0x00000001, 0x00000032, 0x00000936, 0x00000b03, 0x00000bd7, 0x0008000c, 0x00000006, 0x00000be3,
        0x00000001, 0x00000032, 0x0000093c, 0x00000b09, 0x00000bdd, 0x0008000c, 0x00000006, 0x00000be9,
        0x00000001, 0x00000032, 0x00000942, 0x00000b0f, 0x00000be3, 0x0003003e, 0x000002fe, 0x00000be9,
        0x00060041, 0x00000009, 0x00000307, 0x00000107, 0x00000065, 0x0000001f, 0x0004003d, 0x00000006,
        0x00000308, 0x00000307, 0x0008000c, 0x00000006, 0x00000bf2, 0x00000001, 0x00000032, 0x00000930,
        0x00000b18, 0x00000308, 0x0008000c, 0x00000006, 0x00000bf8, 0x00000001, 0x00000032, 0x00000936,
        0x00000b1e, 0x00000bf2, 0x0008000c, 0x00000006, 0x00000bfe, 0x00000001, 0x00000032, 0x0000093c,
        0x00000b24, 0x00000bf8, 0x0008000c, 0x00000006, 0x00000c04, 0x00000001, 0x00000032, 0x00000942,
        0x00000b2a, 0x00000bfe, 0x0003003e, 0x00000307, 0x00000c04, 0x00060041, 0x00000009, 0x00000310,
        0x00000107, 0x00000065, 0x00000026, 0x0004003d, 0x00000006, 0x00000311, 0x00000310, 0x0008000c,
        0x00000006, 0x00000c0d, 0x00000001, 0x00000032, 0x00000930, 0x00000b33, 0x00000311, 0x0008000c,
        0x00000006, 0x00000c13, 0x00000001, 0x00000032, 0x00000936, 0x00000b39, 0x00000c0d, 0x0008000c,
        0x00000006, 0x00000c19, 0x00000001, 0x00000032, 0x0000093c, 0x00000b3f, 0x00000c13, 0x0008000c,
        0x00000006, 0x00000c1f, 0x00000001, 0x00000032, 0x00000942, 0x00000b45, 0x00000c19, 0x0003003e,
        0x00000310, 0x00000c1f, 0x00060041, 0x00000009, 0x00000319, 0x00000107, 0x00000082, 0x00000011,
        0x0004003d, 0x00000006, 0x0000031a, 0x00000319, 0x0008000c, 0x00000006, 0x00000c28, 0x00000001,
        0x00000032, 0x0000099c, 0x00000ae2, 0x0000031a, 0x0008000c, 0x00000006, 0x00000c2e, 0x00000001,
        0x00000032, 0x000009a2, 0x00000ae8, 0x00000c28, 0x0008000c, 0x00000006, 0x00000c34, 0x00000001,
        0x00000032, 0x000009a8, 0x00000aee, 0x00000c2e, 0x0008000c, 0x00000006, 0x00000c3a, 0x00000001,
        0x00000032, 0x000009ae, 0x00000af4, 0x00000c34, 0x0003003e, 0x00000319, 0x00000c3a, 0x00060041,
        0x00000009, 0x00000322, 0x00000107, 0x00000082, 0x00000018, 0x0004003d, 0x00000006, 0x00000323,
        0x00000322, 0x0008000c, 0x00000006, 0x00000c43, 0x00000001, 0x00000032, 0x0000099c, 0x00000afd,
        0x00000323, 0x0008000c, 0x00000006, 0x00000c49, 0x00000001, 0x00000032, 0x000009a2, 0x00000b03,
        0x00000c43, 0x0008000c, 0x00000006, 0x00000c4f, 0x00000001, 0x00000032, 0x000009a8, 0x00000b09,
        0x00000c49, 0x0008000c, 0x00000006, 0x00000c55, 0x00000001, 0x00000032, 0x000009ae, 0x00000b0f,
        0x00000c4f, 0x0003003e, 0x00000322, 0x00000c55, 0x00060041, 0x00000009, 0x0000032b, 0x00000107,
        0x00000082, 0x0000001f, 0x0004003d, 0x00000006, 0x0000032c, 0x0000032b, 0x0008000c, 0x00000006,
        0x00000c5e, 0x00000001, 0x00000032, 0x0000099c, 0x00000b18, 0x0000032c, 0x0008000c, 0x00000006,
        0x00000c64, 0x00000001, 0x00000032, 0x000009a2, 0x00000b1e, 0x00000c5e, 0x0008000c, 0x00000006,
        0x00000c6a, 0x00000001, 0x00000032, 0x000009a8, 0x00000b24, 0x00000c64, 0x0008000c, 0x00000006,
        0x00000c70, 0x00000001, 0x00000032, 0x000009ae, 0x00000b2a, 0x00000c6a, 0x0003003e, 0x0000032b,
        0x00000c70, 0x00060041, 0x00000009, 0x00000334, 0x00000107, 0x00000082, 0x00000026, 0x0004003d,
        0x00000006, 0x00000335, 0x00000334, 0x0008000c, 0x00000006, 0x00000c79, 0x00000001, 0x00000032,
        0x0000099c, 0x00000b33, 0x00000335, 0x0008000c, 0x00000006, 0x00000c7f, 0x00000001, 0x00000032,
        0x000009a2, 0x00000b39, 0x00000c79, 0x0008000c, 0x00000006, 0x00000c85, 0x00000001, 0x00000032,
        0x000009a8, 0x00000b3f, 0x00000c7f, 0x0008000c, 0x00000006, 0x00000c8b, 0x00000001, 0x00000032,
        0x000009ae, 0x00000b45, 0x00000c85, 0x0003003e, 0x00000334, 0x00000c8b, 0x00060041, 0x00000009,
        0x0000033d, 0x00000107, 0x0000006b, 0x00000011, 0x0004003d, 0x00000006, 0x0000033e, 0x0000033d,
        0x0008000c, 0x00000006, 0x00000c94, 0x00000001, 0x00000032, 0x00000a08, 0x00000ae2, 0x0000033e,
        0x0008000c, 0x00000006, 0x00000c9a, 0x00000001, 0x00000032, 0x00000a0e, 0x00000ae8, 0x00000c94,
        0x0008000c, 0x00000006, 0x00000ca0, 0x00000001, 0x00000032, 0x00000a14, 0x00000aee, 0x00000c9a,
        0x0008000c, 0x00000006, 0x00000ca6, 0x00000001, 0x00000032, 0x00000a1a, 0x00000af4, 0x00000ca0,
        0x0003003e, 0x0000033d, 0x00000ca6, 0x00060041, 0x00000009, 0x00000346, 0x00000107, 0x0000006b,
        0x00000018, 0x0004003d, 0x00000006, 0x00000347, 0x00000346, 0x0008000c, 0x00000006, 0x00000caf,
        0x00000001, 0x00000032, 0x00000a08, 0x00000afd, 0x00000347, 0x0008000c, 0x00000006, 0x00000cb5,
        0x00000001, 0x00000032, 0x00000a0e, 0x00000b03, 0x00000caf, 0x0008000c, 0x00000006, 0x00000cbb,
        0x00000001, 0x00000032, 0x00000a14, 0x00000b09, 0x00000cb5, 0x0008000c, 0x00000006, 0x00000cc1,
        0x00000001, 0x00000032, 0x00000a1a, 0x00000b0f, 0x00000cbb, 0x0003003e, 0x00000346, 0x00000cc1,
        0x00060041, 0x00000009, 0x0000034f, 0x00000107, 0x0000006b, 0x0000001f, 0x0004003d, 0x00000006,
        0x00000350, 0x0000034f, 0x0008000c, 0x00000006, 0x00000cca, 0x00000001, 0x00000032, 0x00000a08,
        0x00000b18, 0x00000350, 0x0008000c, 0x00000006, 0x00000cd0, 0x00000001, 0x00000032, 0x00000a0e,
        0x00000b1e, 0x00000cca, 0x0008000c, 0x00000006, 0x00000cd6, 0x00000001, 0x00000032, 0x00000a14,
        0x00000b24, 0x00000cd0, 0x0008000c, 0x00000006, 0x00000cdc, 0x00000001, 0x00000032, 0x00000a1a,
        0x00000b2a, 0x00000cd6, 0x0003003e, 0x0000034f, 0x00000cdc, 0x00060041, 0x00000009, 0x00000358,
        0x00000107, 0x0000006b, 0x00000026, 0x0004003d, 0x00000006, 0x00000359, 0x00000358, 0x0008000c,
        0x00000006, 0x00000ce5, 0x00000001, 0x00000032, 0x00000a08, 0x00000b33, 0x00000359, 0x0008000c,
        0x00000006, 0x00000ceb, 0x00000001, 0x00000032, 0x00000a0e, 0x00000b39, 0x00000ce5, 0x0008000c,
        0x00000006, 0x00000cf1, 0x00000001, 0x00000032, 0x00000a14, 0x00000b3f, 0x00000ceb, 0x0008000c,
        0x00000006, 0x00000cf7, 0x00000001, 0x00000032, 0x00000a1a, 0x00000b45, 0x00000cf1, 0x0003003e,
        0x00000358, 0x00000cf7, 0x00060041, 0x00000009, 0x00000361, 0x00000107, 0x00000061, 0x00000011,
        0x0004003d, 0x00000006, 0x00000362, 0x00000361, 0x0008000c, 0x00000006, 0x00000d00, 0x00000001,
        0x00000032, 0x00000a74, 0x00000ae2, 0x00000362, 0x0008000c, 0x00000006, 0x00000d06, 0x00000001,
        0x00000032, 0x00000a7a, 0x00000ae8, 0x00000d00, 0x0008000c, 0x00000006, 0x00000d0c, 0x00000001,
        0x00000032, 0x00000a80, 0x00000aee, 0x00000d06, 0x0008000c, 0x00000006, 0x00000d12, 0x00000001,
        0x00000032, 0x00000a86, 0x00000af4, 0x00000d0c, 0x0003003e, 0x00000361, 0x00000d12, 0x00060041,
        0x00000009, 0x0000036a, 0x00000107, 0x00000061, 0x00000018, 0x0004003d, 0x00000006, 0x0000036b,
        0x0000036a, 0x0008000c, 0x00000006, 0x00000d1b, 0x00000001, 0x00000032, 0x00000a74, 0x00000afd,
        0x0000036b, 0x0008000c, 0x00000006, 0x00000d21, 0x00000001, 0x00000032, 0x00000a7a, 0x00000b03,
        0x00000d1b, 0x0008000c, 0x00000006, 0x00000d27, 0x00000001, 0x00000032, 0x00000a80, 0x00000b09,
        0x00000d21, 0x0008000c, 0x00000006, 0x00000d2d, 0x00000001, 0x00000032, 0x00000a86, 0x00000b0f,
        0x00000d27, 0x0003003e, 0x0000036a, 0x00000d2d, 0x00060041, 0x00000009, 0x00000373, 0x00000107,
        0x00000061, 0x0000001f, 0x0004003d, 0x00000006, 0x00000374, 0x00000373, 0x0008000c, 0x00000006,
        0x00000d36, 0x00000001, 0x00000032, 0x00000a74, 0x00000b18, 0x00000374, 0x0008000c, 0x00000006,
        0x00000d3c, 0x00000001, 0x00000032, 0x00000a7a, 0x00000b1e, 0x00000d36, 0x0008000c, 0x00000006,
        0x00000d42, 0x00000001, 0x00000032, 0x00000a80, 0x00000b24, 0x00000d3c, 0x0008000c, 0x00000006,
        0x00000d48, 0x00000001, 0x00000032, 0x00000a86, 0x00000b2a, 0x00000d42, 0x0003003e, 0x00000373,
        0x00000d48, 0x00060041, 0x00000009, 0x0000037c, 0x00000107, 0x00000061, 0x00000026, 0x0004003d,
        0x00000006, 0x0000037d, 0x0000037c, 0x0008000c, 0x00000006, 0x00000d51, 0x00000001, 0x00000032,
        0x00000a74, 0x00000b33, 0x0000037d, 0x0008000c, 0x00000006, 0x00000d57, 0x00000001, 0x00000032,
        0x00000a7a, 0x00000b39, 0x00000d51, 0x0008000c, 0x00000006, 0x00000d5d, 0x00000001, 0x00000032,
        0x00000a80, 0x00000b3f, 0x00000d57, 0x0008000c, 0x00000006, 0x00000d63, 0x00000001, 0x00000032,
        0x00000a86, 0x00000b45, 0x00000d5d, 0x0003003e, 0x0000037c, 0x00000d63, 0x00050080, 0x00000010,
        0x00000381, 0x00000f69, 0x000000ac, 0x000200f9, 0x0000015c, 0x000200f8, 0x0000015e, 0x000400e0,
        0x0000001f, 0x0000001f, 0x0000015a, 0x000200f9, 0x00000110, 0x000200f8, 0x00000110, 0x00050080,
        0x00000010, 0x00000383, 0x00000f41, 0x000000ac, 0x000200f9, 0x0000010d, 0x000200f8, 0x0000010f,
        0x00050084, 0x00000010, 0x00000387, 0x00000070, 0x00000125, 0x00050080, 0x00000010, 0x00000388,
        0x00000f38, 0x00000387, 0x000500c7, 0x00000010, 0x0000038b, 0x00000073, 0x0000006f, 0x00050082,
        0x00000010, 0x0000038c, 0x00000050, 0x0000038b, 0x000500c2, 0x00000010, 0x00000390, 0x00000073,
        0x0000006b, 0x00050080, 0x00000010, 0x00000391, 0x00000042, 0x00000390, 0x000500b0, 0x00000058,
        0x00000396, 0x00000391, 0x00000079, 0x00050041, 0x0000004a, 0x00000398, 0x00000047, 0x00000082,
        0x0004003d, 0x00000010, 0x00000399, 0x00000398, 0x00050080, 0x00000010, 0x0000039b, 0x00000399,
        0x00000391, 0x0007000c, 0x00000010, 0x0000039d, 0x00000001, 0x00000026, 0x0000039b, 0x00000068,
        0x000500b2, 0x00000058, 0x000003a4, 0x00000388, 0x0000039d, 0x000500a7, 0x00000058, 0x000003a5,
        0x00000396, 0x000003a4, 0x000300f7, 0x000003a8, 0x00000000, 0x000400fa, 0x00000396, 0x000003a7,
        0x000003a8, 0x000200f8, 0x000003a7, 0x00050080, 0x00000010, 0x000003aa, 0x00000388, 0x00000018,
        0x000500b2, 0x00000058, 0x000003ac, 0x000003aa, 0x0000039d, 0x000200f9, 0x000003a8, 0x000200f8,
        0x000003a8, 0x000700f5, 0x00000058, 0x000003ad, 0x00000396, 0x0000010f, 0x000003ac, 0x000003a7,
        0x000300f7, 0x000003b0, 0x00000000, 0x000400fa, 0x00000396, 0x000003af, 0x000003b0, 0x000200f8,
        0x000003af, 0x00050080, 0x00000010, 0x000003b2, 0x00000388, 0x0000001f, 0x000500b2, 0x00000058,
        0x000003b4, 0x000003b2, 0x0000039d, 0x000200f9, 0x000003b0, 0x000200f8, 0x000003b0, 0x000700f5,
        0x00000058, 0x000003b5, 0x00000396, 0x000003a8, 0x000003b4, 0x000003af, 0x000300f7, 0x000003b8,
        0x00000000, 0x000400fa, 0x00000396, 0x000003b7, 0x000003b8, 0x000200f8, 0x000003b7, 0x00050080,
        0x00000010, 0x000003ba, 0x00000388, 0x00000026, 0x000500b2, 0x00000058, 0x000003bc, 0x000003ba,
        0x0000039d, 0x000200f9, 0x000003b8, 0x000200f8, 0x000003b8, 0x000700f5, 0x00000058, 0x000003bd,
        0x00000396, 0x000003b0, 0x000003bc, 0x000003b7, 0x00070050, 0x0000039e, 0x000003be, 0x000003a5,
        0x000003ad, 0x000003b5, 0x000003bd, 0x000300f7, 0x000003c2, 0x00000000, 0x000400fa, 0x00000396,
        0x000003c1, 0x000003c2, 0x000200f8, 0x000003c1, 0x00050080, 0x00000010, 0x000003c5, 0x00000388,
        0x000003c4, 0x000500b2, 0x00000058, 0x000003c7, 0x000003c5, 0x0000039d, 0x000200f9, 0x000003c2,
        0x000200f8, 0x000003c2, 0x000700f5, 0x00000058, 0x000003c8, 0x00000396, 0x000003b8, 0x000003c7,
        0x000003c1, 0x000300f7, 0x000003cb, 0x00000000, 0x000400fa, 0x00000396, 0x000003ca, 0x000003cb,
        0x000200f8, 0x000003ca, 0x00050080, 0x00000010, 0x000003ce, 0x00000388, 0x000003cd, 0x000500b2,
        0x00000058, 0x000003d0, 0x000003ce, 0x0000039d, 0x000200f9, 0x000003cb, 0x000200f8, 0x000003cb,
        0x000700f5, 0x00000058, 0x000003d1, 0x00000396, 0x000003c2, 0x000003d0, 0x000003ca, 0x000300f7,
        0x000003d4, 0x00000000, 0x000400fa, 0x00000396, 0x000003d3, 0x000003d4, 0x000200f8, 0x000003d3,
        0x00050080, 0x00000010, 0x000003d6, 0x00000388, 0x00000041, 0x000500b2, 0x00000058, 0x000003d8,
        0x000003d6, 0x0000039d, 0x000200f9, 0x000003d4, 0x000200f8, 0x000003d4, 0x000700f5, 0x00000058,
        0x000003d9, 0x00000396, 0x000003cb, 0x000003d8, 0x000003d3, 0x000300f7, 0x000003dc, 0x00000000,
        0x000400fa, 0x00000396, 0x000003db, 0x000003dc, 0x000200f8, 0x000003db, 0x00050080, 0x00000010,
        0x000003de, 0x00000388, 0x000000e8, 0x000500b2, 0x00000058, 0x000003e0, 0x000003de, 0x0000039d,
        0x000200f9, 0x000003dc, 0x000200f8, 0x000003dc, 0x000700f5, 0x00000058, 0x000003e1, 0x00000396,
        0x000003d4, 0x000003e0, 0x000003db, 0x00070050, 0x0000039e, 0x000003e2, 0x000003c8, 0x000003d1,
        0x000003d9, 0x000003e1, 0x00050080, 0x00000010, 0x000003e5, 0x00000391, 0x00000018, 0x000500b0,
        0x00000058, 0x000003ea, 0x000003e5, 0x00000079, 0x00050080, 0x00000010, 0x000003ef, 0x00000399,
        0x000003e5, 0x0007000c, 0x00000010, 0x000003f1, 0x00000001, 0x00000026, 0x000003ef, 0x00000068,
        0x000500b2, 0x00000058, 0x000003f6, 0x00000388, 0x000003f1, 0x000500a7, 0x00000058, 0x000003f7,
        0x000003ea, 0x000003f6, 0x000300f7, 0x000003fa, 0x00000000, 0x000400fa, 0x000003ea, 0x000003f9,
        0x000003fa, 0x000200f8, 0x000003f9, 0x00050080, 0x00000010, 0x000003fc, 0x00000388, 0x00000018,
        0x000500b2, 0x00000058, 0x000003fe, 0x000003fc, 0x000003f1, 0x000200f9, 0x000003fa, 0x000200f8,
        0x000003fa, 0x000700f5, 0x00000058, 0x000003ff, 0x000003ea, 0x000003dc, 0x000003fe, 0x000003f9,
        0x000300f7, 0x00000402, 0x00000000, 0x000400fa, 0x000003ea, 0x00000401, 0x00000402, 0x000200f8,
        0x00000401, 0x00050080, 0x00000010, 0x00000404, 0x00000388, 0x0000001f, 0x000500b2, 0x00000058,
        0x00000406, 0x00000404, 0x000003f1, 0x000200f9, 0x00000402, 0x000200f8, 0x00000402, 0x000700f5,
        0x00000058, 0x00000407, 0x000003ea, 0x000003fa, 0x00000406, 0x00000401, 0x000300f7, 0x0000040a,
        0x00000000, 0x000400fa, 0x000003ea, 0x00000409, 0x0000040a, 0x000200f8, 0x00000409, 0x00050080,
        0x00000010, 0x0000040c, 0x00000388, 0x00000026, 0x000500b2, 0x00000058, 0x0000040e, 0x0000040c,
        0x000003f1, 0x000200f9, 0x0000040a, 0x000200f8, 0x0000040a, 0x000700f5, 0x00000058, 0x0000040f,
        0x000003ea, 0x00000402, 0x0000040e, 0x00000409, 0x00070050, 0x0000039e, 0x00000410, 0x000003f7,
        0x000003ff, 0x00000407, 0x0000040f, 0x000300f7, 0x00000414, 0x00000000, 0x000400fa, 0x000003ea,
        0x00000413, 0x00000414, 0x000200f8, 0x00000413, 0x00050080, 0x00000010, 0x00000416, 0x00000388,
        0x000003c4, 0x000500b2, 0x00000058, 0x00000418, 0x00000416, 0x000003f1, 0x000200f9, 0x00000414,
        0x000200f8, 0x00000414, 0x000700f5, 0x00000058, 0x00000419, 0x000003ea, 0x0000040a, 0x00000418,
        0x00000413, 0x000300f7, 0x0000041c, 0x00000000, 0x000400fa, 0x000003ea, 0x0000041b, 0x0000041c,
        0x000200f8, 0x0000041b, 0x00050080, 0x00000010, 0x0000041e, 0x00000388, 0x000003cd, 0x000500b2,
        0x00000058, 0x00000420, 0x0000041e, 0x000003f1, 0x000200f9, 0x0000041c, 0x000200f8, 0x0000041c,
        0x000700f5, 0x00000058, 0x00000421, 0x000003ea, 0x00000414, 0x00000420, 0x0000041b, 0x000300f7,
        0x00000424, 0x00000000, 0x000400fa, 0x000003ea, 0x00000423, 0x00000424, 0x000200f8, 0x00000423,
        0x00050080, 0x00000010, 0x00000426, 0x00000388, 0x00000041, 0x000500b2, 0x00000058, 0x00000428,
        0x00000426, 0x000003f1, 0x000200f9, 0x00000424, 0x000200f8, 0x00000424, 0x000700f5, 0x00000058,
        0x00000429, 0x000003ea, 0x0000041c, 0x00000428, 0x00000423, 0x000300f7, 0x0000042c, 0x00000000,
        0x000400fa, 0x000003ea, 0x0000042b, 0x0000042c, 0x000200f8, 0x0000042b, 0x00050080, 0x00000010,
        0x0000042e, 0x00000388, 0x000000e8, 0x000500b2, 0x00000058, 0x00000430, 0x0000042e, 0x000003f1,
        0x000200f9, 0x0000042c, 0x000200f8, 0x0000042c, 0x000700f5, 0x00000058, 0x00000431, 0x000003ea,
        0x00000424, 0x00000430, 0x0000042b, 0x00070050, 0x0000039e, 0x00000432, 0x00000419, 0x00000421,
        0x00000429, 0x00000431, 0x000200f9, 0x00000434, 0x000200f8, 0x00000434, 0x000700f5, 0x00000010,
        0x00000f44, 0x00000011, 0x0000042c, 0x000004f8, 0x00000437, 0x000500b0, 0x00000058, 0x0000043a,
        0x00000f44, 0x00000041, 0x000400f6, 0x00000436, 0x00000437, 0x00000000, 0x000400fa, 0x0000043a,
        0x00000435, 0x00000436, 0x000200f8, 0x00000435, 0x000500b0, 0x00000058, 0x0000043e, 0x00000f44,
        0x0000038c, 0x000600a9, 0x0000039e, 0x00000441, 0x0000043e, 0x000003be, 0x00000410, 0x000600a9,
        0x0000039e, 0x00000448, 0x0000043e, 0x000003e2, 0x00000432, 0x00050041, 0x00000008, 0x0000044c,
        0x00000104, 0x00000f44, 0x0004003d, 0x00000007, 0x0000044d, 0x0000044c, 0x00050041, 0x0000044e,
        0x0000044f, 0x00000047, 0x0000006b, 0x0004003d, 0x00000006, 0x00000450, 0x0000044f, 0x0005008e,
        0x00000007, 0x00000451, 0x0000044d, 0x00000450, 0x000600a9, 0x00000007, 0x00000453, 0x00000441,
        0x00000451, 0x0000044a, 0x00050041, 0x00000008, 0x00000456, 0x00000107, 0x00000f44, 0x0004003d,
        0x00000007, 0x00000457, 0x00000456, 0x0005008e, 0x00000007, 0x0000045a, 0x00000457, 0x00000450,
        0x000600a9, 0x00000007, 0x0000045c, 0x00000448, 0x0000045a, 0x0000044a, 0x00050051, 0x00000006,
        0x0000045f, 0x00000453, 0x00000000, 0x00050051, 0x00000006, 0x00000461, 0x00000453, 0x00000001,
        0x0007000c, 0x00000006, 0x00000462, 0x00000001, 0x00000028, 0x0000045f, 0x00000461, 0x00050051,
        0x00000006, 0x00000464, 0x00000453, 0x00000002, 0x00050051, 0x00000006, 0x00000466, 0x00000453,
        0x00000003, 0x0007000c, 0x00000006, 0x00000467, 0x00000001, 0x00000028, 0x00000464, 0x00000466,
        0x0007000c, 0x00000006, 0x00000468, 0x00000001, 0x00000028, 0x00000462, 0x00000467, 0x00050051,
        0x00000006, 0x0000046a, 0x0000045c, 0x00000000, 0x00050051, 0x00000006, 0x0000046c, 0x0000045c,
        0x00000001, 0x0007000c, 0x00000006, 0x0000046d, 0x00000001, 0x00000028, 0x0000046a, 0x0000046c,
        0x00050051, 0x00000006, 0x0000046f, 0x0000045c, 0x00000002, 0x00050051, 0x00000006, 0x00000471,
        0x0000045c, 0x00000003, 0x0007000c, 0x00000006, 0x00000472, 0x00000001, 0x00000028, 0x0000046f,
        0x00000471, 0x0007000c, 0x00000006, 0x00000473, 0x00000001, 0x00000028, 0x0000046d, 0x00000472,
        0x0007000c, 0x00000006, 0x00000474, 0x00000001, 0x00000028, 0x00000468, 0x00000473, 0x0006015a,
        0x00000006, 0x00000477, 0x00000026, 0x00000474, 0x00000018, 0x0007000c, 0x00000006, 0x00000478,
        0x00000001, 0x00000028, 0x00000474, 0x00000477, 0x0006015a, 0x00000006, 0x0000047b, 0x00000026,
        0x00000478, 0x0000001f, 0x0007000c, 0x00000006, 0x0000047c, 0x00000001, 0x00000028, 0x00000478,
        0x0000047b, 0x0006015a, 0x00000006, 0x0000047f, 0x00000026, 0x0000047c, 0x000003c4, 0x0007000c,
        0x00000006, 0x00000480, 0x00000001, 0x00000028, 0x0000047c, 0x0000047f, 0x0006015a, 0x00000006,
        0x00000483, 0x00000026, 0x00000480, 0x00000125, 0x0007000c, 0x00000006, 0x00000484, 0x00000001,
        0x00000028, 0x00000480, 0x00000483, 0x00050041, 0x00000009, 0x00000487, 0x000000c5, 0x00000f44,
        0x0004003d, 0x00000006, 0x00000488, 0x00000487, 0x0007000c, 0x00000006, 0x0000048a, 0x00000001,
        0x00000028, 0x00000488, 0x00000484, 0x0004003d, 0x00000006, 0x0000048e, 0x00000487, 0x000500ba,
        0x00000058, 0x00000490, 0x0000048e, 0x0000048f, 0x000500ba, 0x00000058, 0x00000492, 0x0000048a,
        0x0000048f, 0x000500a7, 0x00000058, 0x00000493, 0x00000490, 0x00000492, 0x000300f7, 0x00000496,
        0x00000000, 0x000400fa, 0x00000493, 0x00000495, 0x0000049d, 0x000200f8, 0x00000495, 0x0004003d,
        0x00000006, 0x00000499, 0x00000487, 0x00050083, 0x00000006, 0x0000049b, 0x00000499, 0x0000048a,
        0x0006000c, 0x00000006, 0x0000049c, 0x00000001, 0x0000001b, 0x0000049b, 0x000200f9, 0x00000496,
        0x000200f8, 0x0000049d, 0x000200f9, 0x00000496, 0x000200f8, 0x00000496, 0x000700f5, 0x00000006,
        0x00000f66, 0x0000049c, 0x00000495, 0x000000cb, 0x0000049d, 0x00070050, 0x00000007, 0x000004a2,
        0x0000048a, 0x0000048a, 0x0000048a, 0x0000048a, 0x00050083, 0x00000007, 0x000004a3, 0x00000453,
        0x000004a2, 0x0006000c, 0x00000007, 0x000004a4, 0x00000001, 0x0000001b, 0x000004a3, 0x000600a9,
        0x00000007, 0x000004a6, 0x00000441, 0x000004a4, 0x000000d1, 0x00050083, 0x00000007, 0x000004ab,
        0x0000045c, 0x000004a2, 0x0006000c, 0x00000007, 0x000004ac, 0x00000001, 0x0000001b, 0x000004ab,
        0x000600a9, 0x00000007, 0x000004ae, 0x00000448, 0x000004ac, 0x000000d1, 0x00050051, 0x00000006,
        0x000004b1, 0x000004a6, 0x00000000, 0x00050051, 0x00000006, 0x000004b3, 0x000004a6, 0x00000001,
        0x00050081, 0x00000006, 0x000004b4, 0x000004b1, 0x000004b3, 0x00050051, 0x00000006, 0x000004b6,
        0x000004a6, 0x00000002, 0x00050051, 0x00000006, 0x000004b8, 0x000004a6, 0x00000003, 0x00050081,
        0x00000006, 0x000004b9, 0x000004b6, 0x000004b8, 0x00050081, 0x00000006, 0x000004ba, 0x000004b4,
        0x000004b9, 0x00050051, 0x00000006, 0x000004bc, 0x000004ae, 0x00000000, 0x00050051, 0x00000006,
        0x000004be, 0x000004ae, 0x00000001, 0x00050081, 0x00000006, 0x000004bf, 0x000004bc, 0x000004be,
        0x00050051, 0x00000006, 0x000004c1, 0x000004ae, 0x00000002, 0x00050051, 0x00000006, 0x000004c3,
        0x000004ae, 0x00000003, 0x00050081, 0x00000006, 0x000004c4, 0x000004c1, 0x000004c3, 0x00050081,
        0x00000006, 0x000004c5, 0x000004bf, 0x000004c4, 0x00050081, 0x00000006, 0x000004c6, 0x000004ba,
        0x000004c5, 0x0006015a, 0x00000006, 0x000004c8, 0x00000026, 0x000004c6, 0x00000018, 0x00050081,
        0x00000006, 0x000004ca, 0x000004c6, 0x000004c8, 0x0006015a, 0x00000006, 0x000004cc, 0x00000026,
        0x000004ca, 0x0000001f, 0x00050081, 0x00000006, 0x000004ce, 0x000004ca, 0x000004cc, 0x0006015a,
        0x00000006, 0x000004d0, 0x00000026, 0x000004ce, 0x000003c4, 0x00050081, 0x00000006, 0x000004d2,
        0x000004ce, 0x000004d0, 0x0006015a, 0x00000006, 0x000004d4, 0x00000026, 0x000004d2, 0x00000125,
        0x00050081, 0x00000006, 0x000004d6, 0x000004d2, 0x000004d4, 0x0003003e, 0x00000487, 0x0000048a,
        0x00050041, 0x00000009, 0x000004dc, 0x000000c9, 0x00000f44, 0x0004003d, 0x00000006, 0x000004dd,
        0x000004dc, 0x00050085, 0x00000006, 0x000004df, 0x000004dd, 0x00000f66, 0x00050081, 0x00000006,
        0x000004e1, 0x000004df, 0x000004d6, 0x0003003e, 0x000004dc, 0x000004e1, 0x00050041, 0x00000008,
        0x000004e5, 0x000000cf, 0x00000f44, 0x0004003d, 0x00000007, 0x000004e6, 0x000004e5, 0x0005008e,
        0x00000007, 0x000004e7, 0x000004e6, 0x00000f66, 0x0003003e, 0x000004e5, 0x000004e7, 0x00050041,
        0x00000008, 0x000004eb, 0x000000d3, 0x00000f44, 0x0004003d, 0x00000007, 0x000004ec, 0x000004eb,
        0x0005008e, 0x00000007, 0x000004ed, 0x000004ec, 0x00000f66, 0x0003003e, 0x000004eb, 0x000004ed,
        0x00050041, 0x00000008, 0x000004f2, 0x000004ef, 0x00000f44, 0x0003003e, 0x000004f2, 0x000004a6,
        0x00050041, 0x00000008, 0x000004f6, 0x000004f3, 0x00000f44, 0x0003003e, 0x000004f6, 0x000004ae,
        0x000200f9, 0x00000437, 0x000200f8, 0x00000437, 0x00050080, 0x00000010, 0x000004f8, 0x00000f44,
        0x000000ac, 0x000200f9, 0x00000434, 0x000200f8, 0x00000436, 0x000200f9, 0x000004fa, 0x000200f8,
        0x000004fa, 0x000700f5, 0x00000010, 0x00000f45, 0x00000011, 0x00000436, 0x000007e2, 0x000004fd,
        0x000500b0, 0x00000058, 0x00000500, 0x00000f45, 0x000003c4, 0x000400f6, 0x000004fc, 0x000004fd,
        0x00000002, 0x000400fa, 0x00000500, 0x000004fb, 0x000004fc, 0x000200f8, 0x000004fb, 0x00050084,
        0x00000010, 0x00000504, 0x00000f45, 0x000000b4, 0x00050080, 0x00000010, 0x00000505, 0x00000f38,
        0x00000504, 0x000500ae, 0x00000058, 0x00000508, 0x00000505, 0x00000f35, 0x000300f7, 0x0000050a,
        0x00000000, 0x000400fa, 0x00000508, 0x00000509, 0x0000050a, 0x000200f8, 0x00000509, 0x000200f9,
        0x000004fc, 0x000200f8, 0x0000050a, 0x000500c2, 0x00000010, 0x0000050d, 0x00000070, 0x00000065,
        0x000500aa, 0x00000058, 0x0000050f, 0x0000050d, 0x00000f45, 0x000300f7, 0x00000511, 0x00000000,
        0x000400fa, 0x0000050f, 0x00000510, 0x00000511, 0x000200f8, 0x00000510, 0x000500c7, 0x00000010,
        0x00000514, 0x00000037, 0x00000026, 0x00050084, 0x00000010, 0x00000515, 0x00000514, 0x0000001f,
        0x000200f9, 0x00000517, 0x000200f8, 0x00000517, 0x000700f5, 0x00000010, 0x00000f56, 0x00000011,
        0x00000510, 0x00000535, 0x00000518, 0x000500b0, 0x00000058, 0x0000051d, 0x00000f56, 0x00000041,
        0x000400f6, 0x00000519, 0x00000518, 0x00000000, 0x000400fa, 0x0000051d, 0x00000518, 0x00000519,
        0x000200f8, 0x00000518, 0x00050080, 0x00000010, 0x00000525, 0x00000073, 0x00000f56, 0x00050041,
        0x00000008, 0x00000527, 0x000004ef, 0x00000f56, 0x0004003d, 0x00000007, 0x00000528, 0x00000527,
        0x00060041, 0x00000529, 0x0000052a, 0x00000521, 0x00000515, 0x00000525, 0x0003003e, 0x0000052a,
        0x00000528, 0x00050080, 0x00000010, 0x0000052c, 0x00000515, 0x00000018, 0x00050041, 0x00000008,
        0x00000531, 0x000004f3, 0x00000f56, 0x0004003d, 0x00000007, 0x00000532, 0x00000531, 0x00060041,
        0x00000529, 0x00000533, 0x00000521, 0x0000052c, 0x00000525, 0x0003003e, 0x00000533, 0x00000532,
        0x00050080, 0x00000010, 0x00000535, 0x00000f56, 0x000000ac, 0x000200f9, 0x00000517, 0x000200f8,
        0x00000519, 0x000200f9, 0x00000511, 0x000200f8, 0x00000511, 0x000500c2, 0x00000010, 0x00000538,
        0x00000505, 0x00000065, 0x00050080, 0x00000010, 0x0000053a, 0x00000538, 0x000000e9, 0x00050084,
        0x00000010, 0x0000053e, 0x000000e9, 0x000003c4, 0x00050080, 0x00000010, 0x0000053f, 0x00000505,
        0x0000053e, 0x00050084, 0x00000010, 0x00000543, 0x000000ec, 0x000003c4, 0x00050080, 0x00000010,
        0x00000544, 0x000000df, 0x00000543, 0x00050080, 0x00000010, 0x0000054d, 0x0000053f, 0x00000026,
        0x000500b0, 0x00000058, 0x00000550, 0x0000054d, 0x00000067, 0x000300f7, 0x00000552, 0x00000000,
        0x000400fa, 0x00000550, 0x00000551, 0x00000571, 0x000200f8, 0x00000551, 0x00050084, 0x00000010,
        0x00000556, 0x00000544, 0x00000063, 0x00050080, 0x00000010, 0x00000558, 0x00000556, 0x0000053a,
        0x00060041, 0x00000153, 0x0000055e, 0x0000055c, 0x00000077, 0x00000558, 0x0004003d, 0x00000139,
        0x0000055f, 0x0000055e, 0x00050080, 0x00000010, 0x00000562, 0x00000558, 0x00000063, 0x00060041,
        0x00000153, 0x00000563, 0x0000055c, 0x00000077, 0x00000562, 0x0004003d, 0x00000139, 0x00000564,
        0x00000563, 0x00050084, 0x00000010, 0x00000567, 0x0000001f, 0x00000063, 0x00050080, 0x00000010,
        0x00000568, 0x00000558, 0x00000567, 0x00060041, 0x00000153, 0x00000569, 0x0000055c, 0x00000077,
        0x00000568, 0x0004003d, 0x00000139, 0x0000056a, 0x00000569, 0x00050084, 0x00000010, 0x0000056d,
        0x00000026, 0x00000063, 0x00050080, 0x00000010, 0x0000056e, 0x00000558, 0x0000056d, 0x00060041,
        0x00000153, 0x0000056f, 0x0000055c, 0x00000077, 0x0000056e, 0x0004003d, 0x00000139, 0x00000570,
        0x0000056f, 0x000200f9, 0x00000552, 0x000200f8, 0x00000571, 0x000500b0, 0x00000058, 0x00000575,
        0x0000053f, 0x00000067, 0x000300f7, 0x00000577, 0x00000000, 0x000400fa, 0x00000575, 0x00000576,
        0x00000577, 0x000200f8, 0x00000576, 0x00050084, 0x00000010, 0x0000057b, 0x00000544, 0x00000063,
        0x00050080, 0x00000010, 0x0000057d, 0x0000057b, 0x0000053a, 0x00050080, 0x00000010, 0x00000581,
        0x0000053f, 0x00000018, 0x000500b0, 0x00000058, 0x00000584, 0x00000581, 0x00000067, 0x00050080,
        0x00000010, 0x00000586, 0x0000053f, 0x0000001f, 0x000500b0, 0x00000058, 0x00000589, 0x00000586,
        0x00000067, 0x00070050, 0x0000039e, 0x0000058b, 0x0000057f, 0x00000584, 0x00000589, 0x0000058a,
        0x00060041, 0x00000153, 0x0000058d, 0x0000055c, 0x00000077, 0x0000057d, 0x0004003d, 0x00000139,
        0x0000058e, 0x0000058d, 0x000600a9, 0x00000139, 0x00000590, 0x0000058b, 0x0000058e, 0x00000548,
        0x00050080, 0x00000010, 0x00000593, 0x0000057d, 0x00000063, 0x00060041, 0x00000153, 0x00000594,
        0x0000055c, 0x00000077, 0x00000593, 0x0004003d, 0x00000139, 0x00000595, 0x00000594, 0x000600a9,
        0x00000139, 0x00000597, 0x0000058b, 0x00000595, 0x00000548, 0x00050084, 0x00000010, 0x0000059a,
        0x0000001f, 0x00000063, 0x00050080, 0x00000010, 0x0000059b, 0x0000057d, 0x0000059a, 0x00060041,
        0x00000153, 0x0000059c, 0x0000055c, 0x00000077, 0x0000059b, 0x0004003d, 0x00000139, 0x0000059d,
        0x0000059c, 0x000600a9, 0x00000139, 0x0000059f, 0x0000058b, 0x0000059d, 0x00000548, 0x00050084,
        0x00000010, 0x000005a2, 0x00000026, 0x00000063, 0x00050080, 0x00000010, 0x000005a3, 0x0000057d,
        0x000005a2, 0x00060041, 0x00000153, 0x000005a4, 0x0000055c, 0x00000077, 0x000005a3, 0x0004003d,
        0x00000139, 0x000005a5, 0x000005a4, 0x000600a9, 0x00000139, 0x000005a7, 0x0000058b, 0x000005a5,
        0x00000548, 0x000200f9, 0x00000577, 0x000200f8, 0x00000577, 0x000700f5, 0x00000139, 0x00000f5e,
        0x00000548, 0x00000571, 0x000005a7, 0x00000576, 0x000700f5, 0x00000139, 0x00000f5c, 0x00000548,
        0x00000571, 0x0000059f, 0x00000576, 0x000700f5, 0x00000139, 0x00000f5a, 0x00000548, 0x00000571,
        0x00000597, 0x00000576, 0x000700f5, 0x00000139, 0x00000f58, 0x00000548, 0x00000571, 0x00000590,
        0x00000576, 0x000200f9, 0x00000552, 0x000200f8, 0x00000552, 0x000700f5, 0x00000139, 0x00000f5d,
        0x00000570, 0x00000551, 0x00000f5e, 0x00000577, 0x000700f5, 0x00000139, 0x00000f5b, 0x0000056a,
        0x00000551, 0x00000f5c, 0x00000577, 0x000700f5, 0x00000139, 0x00000f59, 0x00000564, 0x00000551,
        0x00000f5a, 0x00000577, 0x000700f5, 0x00000139, 0x00000f57, 0x0000055f, 0x00000551, 0x00000f58,
        0x00000577, 0x00050084, 0x00000010, 0x000005aa, 0x000000e9, 0x000000de, 0x00050080, 0x00000010,
        0x000005ad, 0x000005aa, 0x000000ec, 0x00050051, 0x00000138, 0x000005b0, 0x00000f57, 0x00000000,
        0x00050051, 0x00000138, 0x000005b2, 0x00000f59, 0x00000000, 0x00050051, 0x00000138, 0x000005b4,
        0x00000f5b, 0x00000000, 0x00050051, 0x00000138, 0x000005b6, 0x00000f5d, 0x00000000, 0x00070050,
        0x00000139, 0x000005b7, 0x000005b0, 0x000005b2, 0x000005b4, 0x000005b6, 0x00050041, 0x00000156,
        0x000005b8, 0x0000013d, 0x000005ad, 0x0003003e, 0x000005b8, 0x000005b7, 0x00050080, 0x00000010,
        0x000005ba, 0x000005aa, 0x000000b4, 0x00050080, 0x00000010, 0x000005bc, 0x000005ba, 0x000000ec,
        0x00050051, 0x00000138, 0x000005be, 0x00000f57, 0x00000001, 0x00050051, 0x00000138, 0x000005c0,
        0x00000f59, 0x00000001, 0x00050051, 0x00000138, 0x000005c2, 0x00000f5b, 0x00000001, 0x00050051,
        0x00000138, 0x000005c4, 0x00000f5d, 0x00000001, 0x00070050, 0x00000139, 0x000005c5, 0x000005be,
        0x000005c0, 0x000005c2, 0x000005c4, 0x00050041, 0x00000156, 0x000005c6, 0x0000013d, 0x000005bc,
        0x0003003e, 0x000005c6, 0x000005c5, 0x00050080, 0x00000010, 0x000005c8, 0x000005aa, 0x0000028e,
        0x00050080, 0x00000010, 0x000005ca, 0x000005c8, 0x000000ec, 0x00050051, 0x00000138, 0x000005cc,
        0x00000f57, 0x00000002, 0x00050051, 0x00000138, 0x000005ce, 0x00000f59, 0x00000002, 0x00050051,
        0x00000138, 0x000005d0, 0x00000f5b, 0x00000002, 0x00050051, 0x00000138, 0x000005d2, 0x00000f5d,
        0x00000002, 0x00070050, 0x00000139, 0x000005d3, 0x000005cc, 0x000005ce, 0x000005d0, 0x000005d2,
        0x00050041, 0x00000156, 0x000005d4, 0x0000013d, 0x000005ca, 0x0003003e, 0x000005d4, 0x000005d3,
        0x00050080, 0x00000010, 0x000005d6, 0x000005aa, 0x0000029c, 0x00050080, 0x00000010, 0x000005d8,
        0x000005d6, 0x000000ec, 0x00050051, 0x00000138, 0x000005da, 0x00000f57, 0x00000003, 0x00050051,
        0x00000138, 0x000005dc, 0x00000f59, 0x00000003, 0x00050051, 0x00000138, 0x000005de, 0x00000f5b,
        0x00000003, 0x00050051, 0x00000138, 0x000005e0, 0x00000f5d, 0x00000003, 0x00070050, 0x00000139,
        0x000005e1, 0x000005da, 0x000005dc, 0x000005de, 0x000005e0, 0x00050041, 0x00000156, 0x000005e2,
        0x0000013d, 0x000005d8, 0x0003003e, 0x000005e2, 0x000005e1, 0x000400e0, 0x0000001f, 0x0000001f,
        0x0000015a, 0x000200f9, 0x000005e4, 0x000200f8, 0x000005e4, 0x000700f5, 0x00000010, 0x00000f5f,
        0x00000011, 0x00000552, 0x000007e0, 0x000005e5, 0x000500b0, 0x00000058, 0x000005ea, 0x00000f5f,
        0x00000125, 0x000400f6, 0x000005e6, 0x000005e5, 0x00000002, 0x000400fa, 0x000005ea, 0x000005e5,
        0x000005e6, 0x000200f8, 0x000005e5, 0x00060041, 0x00000529, 0x000005ee, 0x00000521, 0x00000f5f,
        0x00000073, 0x0004003d, 0x00000007, 0x000005ef, 0x000005ee, 0x00050080, 0x00000010, 0x000005f3,
        0x00000073, 0x00000018, 0x00060041, 0x00000529, 0x000005f4, 0x00000521, 0x00000f5f, 0x000005f3,
        0x0004003d, 0x00000007, 0x000005f5, 0x000005f4, 0x00050080, 0x00000010, 0x000005f9, 0x00000073,
        0x0000001f, 0x00060041, 0x00000529, 0x000005fa, 0x00000521, 0x00000f5f, 0x000005f9, 0x0004003d,
        0x00000007, 0x000005fb, 0x000005fa, 0x00050080, 0x00000010, 0x000005ff, 0x00000073, 0x00000026,
        0x00060041, 0x00000529, 0x00000600, 0x00000521, 0x00000f5f, 0x000005ff, 0x0004003d, 0x00000007,
        0x00000601, 0x00000600, 0x00050080, 0x00000010, 0x00000605, 0x00000073, 0x000003c4, 0x00060041,
        0x00000529, 0x00000606, 0x00000521, 0x00000f5f, 0x00000605, 0x0004003d, 0x00000007, 0x00000607,
        0x00000606, 0x00050080, 0x00000010, 0x0000060b, 0x00000073, 0x000003cd, 0x00060041, 0x00000529,
        0x0000060c, 0x00000521, 0x00000f5f, 0x0000060b, 0x0004003d, 0x00000007, 0x0000060d, 0x0000060c,
        0x00050084, 0x00000010, 0x00000610, 0x00000f5f, 0x000000de, 0x00050080, 0x00000010, 0x00000614,
        0x00000610, 0x000000ef, 0x00050041, 0x00000156, 0x00000615, 0x0000013d, 0x00000614, 0x0004003d,
        0x00000139, 0x00000616, 0x00000615, 0x00050080, 0x00000010, 0x0000061a, 0x00000610, 0x000000f2,
        0x00050041, 0x00000156, 0x0000061b, 0x0000013d, 0x0000061a, 0x0004003d, 0x00000139, 0x0000061c,
        0x0000061b, 0x00050080, 0x00000010, 0x0000061f, 0x00000610, 0x000000b4, 0x00050080, 0x00000010,
        0x00000621, 0x0000061f, 0x000000ef, 0x00050041, 0x00000156, 0x00000622, 0x0000013d, 0x00000621,
        0x0004003d, 0x00000139, 0x00000623, 0x00000622, 0x00050080, 0x00000010, 0x00000628, 0x000001af,
        0x00000614, 0x00050041, 0x00000156, 0x00000629, 0x0000013d, 0x00000628, 0x0004003d, 0x00000139,
        0x0000062a, 0x00000629, 0x00050080, 0x00000010, 0x0000062d, 0x00000610, 0x0000028e, 0x00050080,
        0x00000010, 0x0000062f, 0x0000062d, 0x000000ef, 0x00050041, 0x00000156, 0x00000630, 0x0000013d,
        0x0000062f, 0x0004003d, 0x00000139, 0x00000631, 0x00000630, 0x00050080, 0x00000010, 0x00000636,
        0x00000295, 0x00000614, 0x00050041, 0x00000156, 0x00000637, 0x0000013d, 0x00000636, 0x0004003d,
        0x00000139, 0x00000638, 0x00000637, 0x00050080, 0x00000010, 0x0000063b, 0x00000610, 0x0000029c,
        0x00050080, 0x00000010, 0x0000063d, 0x0000063b, 0x000000ef, 0x00050041, 0x00000156, 0x0000063e,
        0x0000013d, 0x0000063d, 0x0004003d, 0x00000139, 0x0000063f, 0x0000063e, 0x00050080, 0x00000010,
        0x00000644, 0x000002a3, 0x00000614, 0x00050041, 0x00000156, 0x00000645, 0x0000013d, 0x00000644,
        0x0004003d, 0x00000139, 0x00000646, 0x00000645, 0x00040073, 0x00000007, 0x00000649, 0x00000616,
        0x00040073, 0x00000007, 0x0000064c, 0x0000061c, 0x00050051, 0x00000006, 0x0000064f, 0x000005ef,
        0x00000000, 0x00070050, 0x00000007, 0x00000650, 0x0000064f, 0x0000064f, 0x0000064f, 0x0000064f,
        0x00050041, 0x00000008, 0x00000651, 0x000000cf, 0x00000077, 0x0004003d, 0x00000007, 0x00000652,
        0x00000651, 0x0008000c, 0x00000007, 0x00000653, 0x00000001, 0x00000032, 0x00000649, 0x00000650,
        0x00000652, 0x0003003e, 0x00000651, 0x00000653, 0x00050041, 0x00000008, 0x00000659, 0x000000d3,
        0x00000077, 0x0004003d, 0x00000007, 0x0000065a, 0x00000659, 0x0008000c, 0x00000007, 0x0000065b,
        0x00000001, 0x00000032, 0x0000064c, 0x00000650, 0x0000065a, 0x0003003e, 0x00000659, 0x0000065b,
        0x00050051, 0x00000006, 0x0000065f, 0x000005f5, 0x00000000, 0x00070050, 0x00000007, 0x00000660,
        0x0000065f, 0x0000065f, 0x0000065f, 0x0000065f, 0x00050041, 0x00000008, 0x00000661, 0x000000cf,
        0x000000ac, 0x0004003d, 0x00000007, 0x00000662, 0x00000661, 0x0008000c, 0x00000007, 0x00000663,
        0x00000001, 0x00000032, 0x00000649, 0x00000660, 0x00000662, 0x0003003e, 0x00000661, 0x00000663,
        0x00050041, 0x00000008, 0x00000669, 0x000000d3, 0x000000ac, 0x0004003d, 0x00000007, 0x0000066a,
        0x00000669, 0x0008000c, 0x00000007, 0x0000066b, 0x00000001, 0x00000032, 0x0000064c, 0x00000660,
        0x0000066a, 0x0003003e, 0x00000669, 0x0000066b, 0x00050051, 0x00000006, 0x0000066f, 0x000005fb,
        0x00000000, 0x00070050, 0x00000007, 0x00000670, 0x0000066f, 0x0000066f, 0x0000066f, 0x0000066f,
        0x00050041, 0x00000008, 0x00000671, 0x000000cf, 0x00000065, 0x0004003d, 0x00000007, 0x00000672,
        0x00000671, 0x0008000c, 0x00000007, 0x00000673, 0x00000001, 0x00000032, 0x00000649, 0x00000670,
        0x00000672, 0x0003003e, 0x00000671, 0x00000673, 0x00050041, 0x00000008, 0x00000679, 0x000000d3,
        0x00000065, 0x0004003d, 0x00000007, 0x0000067a, 0x00000679, 0x0008000c, 0x00000007, 0x0000067b,
        0x00000001, 0x00000032, 0x0000064c, 0x00000670, 0x0000067a, 0x0003003e, 0x00000679, 0x0000067b,
        0x00050051, 0x00000006, 0x0000067f, 0x00000601, 0x00000000, 0x00070050, 0x00000007, 0x00000680,
        0x0000067f, 0x0000067f, 0x0000067f, 0x0000067f, 0x00050041, 0x00000008, 0x00000681, 0x000000cf,
        0x00000082, 0x0004003d, 0x00000007, 0x00000682, 0x00000681, 0x0008000c, 0x00000007, 0x00000683,
        0x00000001, 0x00000032, 0x00000649, 0x00000680, 0x00000682, 0x0003003e, 0x00000681, 0x00000683,
        0x00050041, 0x00000008, 0x00000689, 0x000000d3, 0x00000082, 0x0004003d, 0x00000007, 0x0000068a,
        0x00000689, 0x0008000c, 0x00000007, 0x0000068b, 0x00000001, 0x00000032, 0x0000064c, 0x00000680,
        0x0000068a, 0x0003003e, 0x00000689, 0x0000068b, 0x00050051, 0x00000006, 0x0000068f, 0x00000607,
        0x00000000, 0x00070050, 0x00000007, 0x00000690, 0x0000068f, 0x0000068f, 0x0000068f, 0x0000068f,
        0x00050041, 0x00000008, 0x00000691, 0x000000cf, 0x0000006b, 0x0004003d, 0x00000007, 0x00000692,
        0x00000691, 0x0008000c, 0x00000007, 0x00000693, 0x00000001, 0x00000032, 0x00000649, 0x00000690,
        0x00000692, 0x0003003e, 0x00000691, 0x00000693, 0x00050041, 0x00000008, 0x00000699, 0x000000d3,
        0x0000006b, 0x0004003d, 0x00000007, 0x0000069a, 0x00000699, 0x0008000c, 0x00000007, 0x0000069b,
        0x00000001, 0x00000032, 0x0000064c, 0x00000690, 0x0000069a, 0x0003003e, 0x00000699, 0x0000069b,
        0x00050051, 0x00000006, 0x0000069f, 0x0000060d, 0x00000000, 0x00070050, 0x00000007, 0x000006a0,
        0x0000069f, 0x0000069f, 0x0000069f, 0x0000069f, 0x00050041, 0x00000008, 0x000006a1, 0x000000cf,
        0x00000061, 0x0004003d, 0x00000007, 0x000006a2, 0x000006a1, 0x0008000c, 0x00000007, 0x000006a3,
        0x00000001, 0x00000032, 0x00000649, 0x000006a0, 0x000006a2, 0x0003003e, 0x000006a1, 0x000006a3,
        0x00050041, 0x00000008, 0x000006a9, 0x000000d3, 0x00000061, 0x0004003d, 0x00000007, 0x000006aa,
        0x000006a9, 0x0008000c, 0x00000007, 0x000006ab, 0x00000001, 0x00000032, 0x0000064c, 0x000006a0,
        0x000006aa, 0x0003003e, 0x000006a9, 0x000006ab, 0x00040073, 0x00000007, 0x000006af, 0x00000623,
        0x00040073, 0x00000007, 0x000006b2, 0x0000062a, 0x00050051, 0x00000006, 0x000006b5, 0x000005ef,
        0x00000001, 0x00070050, 0x00000007, 0x000006b6, 0x000006b5, 0x000006b5, 0x000006b5, 0x000006b5,
        0x0004003d, 0x00000007, 0x000006b8, 0x00000651, 0x0008000c, 0x00000007, 0x000006b9, 0x00000001,
        0x00000032, 0x000006af, 0x000006b6, 0x000006b8, 0x0003003e, 0x00000651, 0x000006b9, 0x0004003d,
        0x00000007, 0x000006c0, 0x00000659, 0x0008000c, 0x00000007, 0x000006c1, 0x00000001, 0x00000032,
        0x000006b2, 0x000006b6, 0x000006c0, 0x0003003e, 0x00000659, 0x000006c1, 0x00050051, 0x00000006,
        0x000006c5, 0x000005f5, 0x00000001, 0x00070050, 0x00000007, 0x000006c6, 0x000006c5, 0x000006c5,
        0x000006c5, 0x000006c5, 0x0004003d, 0x00000007, 0x000006c8, 0x00000661, 0x0008000c, 0x00000007,
        0x000006c9, 0x00000001, 0x00000032, 0x000006af, 0x000006c6, 0x000006c8, 0x0003003e, 0x00000661,
        0x000006c9, 0x0004003d, 0x00000007, 0x000006d0, 0x00000669, 0x0008000c, 0x00000007, 0x000006d1,
        0x00000001, 0x00000032, 0x000006b2, 0x000006c6, 0x000006d0, 0x0003003e, 0x00000669, 0x000006d1,
        0x00050051, 0x00000006, 0x000006d5, 0x000005fb, 0x00000001, 0x00070050, 0x00000007, 0x000006d6,
        0x000006d5, 0x000006d5, 0x000006d5, 0x000006d5, 0x0004003d, 0x00000007, 0x000006d8, 0x00000671,
        0x0008000c, 0x00000007, 0x000006d9, 0x00000001, 0x00000032, 0x000006af, 0x000006d6, 0x000006d8,
        0x0003003e, 0x00000671, 0x000006d9, 0x0004003d, 0x00000007, 0x000006e0, 0x00000679, 0x0008000c,
        0x00000007, 0x000006e1, 0x00000001, 0x00000032, 0x000006b2, 0x000006d6, 0x000006e0, 0x0003003e,
        0x00000679, 0x000006e1, 0x00050051, 0x00000006, 0x000006e5, 0x00000601, 0x00000001, 0x00070050,
        0x00000007, 0x000006e6, 0x000006e5, 0x000006e5, 0x000006e5, 0x000006e5, 0x0004003d, 0x00000007,
        0x000006e8, 0x00000681, 0x0008000c, 0x00000007, 0x000006e9, 0x00000001, 0x00000032, 0x000006af,
        0x000006e6, 0x000006e8, 0x0003003e, 0x00000681, 0x000006e9, 0x0004003d, 0x00000007, 0x000006f0,
        0x00000689, 0x0008000c, 0x00000007, 0x000006f1, 0x00000001, 0x00000032, 0x000006b2, 0x000006e6,
        0x000006f0, 0x0003003e, 0x00000689, 0x000006f1, 0x00050051, 0x00000006, 0x000006f5, 0x00000607,
        0x00000001, 0x00070050, 0x00000007, 0x000006f6, 0x000006f5, 0x000006f5, 0x000006f5, 0x000006f5,
        0x0004003d, 0x00000007, 0x000006f8, 0x00000691, 0x0008000c, 0x00000007, 0x000006f9, 0x00000001,
        0x00000032, 0x000006af, 0x000006f6, 0x000006f8, 0x0003003e, 0x00000691, 0x000006f9, 0x0004003d,
        0x00000007, 0x00000700, 0x00000699, 0x0008000c, 0x00000007, 0x00000701, 0x00000001, 0x00000032,
        0x000006b2, 0x000006f6, 0x00000700, 0x0003003e, 0x00000699, 0x00000701, 0x00050051, 0x00000006,
        0x00000705, 0x0000060d, 0x00000001, 0x00070050, 0x00000007, 0x00000706, 0x00000705, 0x00000705,
        0x00000705, 0x00000705, 0x0004003d, 0x00000007, 0x00000708, 0x000006a1, 0x0008000c, 0x00000007,
        0x00000709, 0x00000001, 0x00000032, 0x000006af, 0x00000706, 0x00000708, 0x0003003e, 0x000006a1,
        0x00000709, 0x0004003d, 0x00000007, 0x00000710, 0x000006a9, 0x0008000c, 0x00000007, 0x00000711,
        0x00000001, 0x00000032, 0x000006b2, 0x00000706, 0x00000710, 0x0003003e, 0x000006a9, 0x00000711,
        0x00040073, 0x00000007, 0x00000715, 0x00000631, 0x00040073, 0x00000007, 0x00000718, 0x00000638,
        0x00050051, 0x00000006, 0x0000071b, 0x000005ef, 0x00000002, 0x00070050, 0x00000007, 0x0000071c,
        0x0000071b, 0x0000071b, 0x0000071b, 0x0000071b, 0x0004003d, 0x00000007, 0x0000071e, 0x00000651,
        0x0008000c, 0x00000007, 0x0000071f, 0x00000001, 0x00000032, 0x00000715, 0x0000071c, 0x0000071e,
        0x0003003e, 0x00000651, 0x0000071f, 0x0004003d, 0x00000007, 0x00000726, 0x00000659, 0x0008000c,
        0x00000007, 0x00000727, 0x00000001, 0x00000032, 0x00000718, 0x0000071c, 0x00000726, 0x0003003e,
        0x00000659, 0x00000727, 0x00050051, 0x00000006, 0x0000072b, 0x000005f5, 0x00000002, 0x00070050,
        0x00000007, 0x0000072c, 0x0000072b, 0x0000072b, 0x0000072b, 0x0000072b, 0x0004003d, 0x00000007,
        0x0000072e, 0x00000661, 0x0008000c, 0x00000007, 0x0000072f, 0x00000001, 0x00000032, 0x00000715,
        0x0000072c, 0x0000072e, 0x0003003e, 0x00000661, 0x0000072f, 0x0004003d, 0x00000007, 0x00000736,
        0x00000669, 0x0008000c, 0x00000007, 0x00000737, 0x00000001, 0x00000032, 0x00000718, 0x0000072c,
        0x00000736, 0x0003003e, 0x00000669, 0x00000737, 0x00050051, 0x00000006, 0x0000073b, 0x000005fb,
        0x00000002, 0x00070050, 0x00000007, 0x0000073c, 0x0000073b, 0x0000073b, 0x0000073b, 0x0000073b,
        0x0004003d, 0x00000007, 0x0000073e, 0x00000671, 0x0008000c, 0x00000007, 0x0000073f, 0x00000001,
        0x00000032, 0x00000715, 0x0000073c, 0x0000073e, 0x0003003e, 0x00000671, 0x0000073f, 0x0004003d,
        0x00000007, 0x00000746, 0x00000679, 0x0008000c, 0x00000007, 0x00000747, 0x00000001, 0x00000032,
        0x00000718, 0x0000073c, 0x00000746, 0x0003003e, 0x00000679, 0x00000747, 0x00050051, 0x00000006,
        0x0000074b, 0x00000601, 0x00000002, 0x00070050, 0x00000007, 0x0000074c, 0x0000074b, 0x0000074b,
        0x0000074b, 0x0000074b, 0x0004003d, 0x00000007, 0x0000074e, 0x00000681, 0x0008000c, 0x00000007,
        0x0000074f, 0x00000001, 0x00000032, 0x00000715, 0x0000074c, 0x0000074e, 0x0003003e, 0x00000681,
        0x0000074f, 0x0004003d, 0x00000007, 0x00000756, 0x00000689, 0x0008000c, 0x00000007, 0x00000757,
        0x00000001, 0x00000032, 0x00000718, 0x0000074c, 0x00000756, 0x0003003e, 0x00000689, 0x00000757,
        0x00050051, 0x00000006, 0x0000075b, 0x00000607, 0x00000002, 0x00070050, 0x00000007, 0x0000075c,
        0x0000075b, 0x0000075b, 0x0000075b, 0x0000075b, 0x0004003d, 0x00000007, 0x0000075e, 0x00000691,
        0x0008000c, 0x00000007, 0x0000075f, 0x00000001, 0x00000032, 0x00000715, 0x0000075c, 0x0000075e,
        0x0003003e, 0x00000691, 0x0000075f, 0x0004003d, 0x00000007, 0x00000766, 0x00000699, 0x0008000c,
        0x00000007, 0x00000767, 0x00000001, 0x00000032, 0x00000718, 0x0000075c, 0x00000766, 0x0003003e,
        0x00000699, 0x00000767, 0x00050051, 0x00000006, 0x0000076b, 0x0000060d, 0x00000002, 0x00070050,
        0x00000007, 0x0000076c, 0x0000076b, 0x0000076b, 0x0000076b, 0x0000076b, 0x0004003d, 0x00000007,
        0x0000076e, 0x000006a1, 0x0008000c, 0x00000007, 0x0000076f, 0x00000001, 0x00000032, 0x00000715,
        0x0000076c, 0x0000076e, 0x0003003e, 0x000006a1, 0x0000076f, 0x0004003d, 0x00000007, 0x00000776,
        0x000006a9, 0x0008000c, 0x00000007, 0x00000777, 0x00000001, 0x00000032, 0x00000718, 0x0000076c,
        0x00000776, 0x0003003e, 0x000006a9, 0x00000777, 0x00040073, 0x00000007, 0x0000077b, 0x0000063f,
        0x00040073, 0x00000007, 0x0000077e, 0x00000646, 0x00050051, 0x00000006, 0x00000781, 0x000005ef,
        0x00000003, 0x00070050, 0x00000007, 0x00000782, 0x00000781, 0x00000781, 0x00000781, 0x00000781,
        0x0004003d, 0x00000007, 0x00000784, 0x00000651, 0x0008000c, 0x00000007, 0x00000785, 0x00000001,
        0x00000032, 0x0000077b, 0x00000782, 0x00000784, 0x0003003e, 0x00000651, 0x00000785, 0x0004003d,
        0x00000007, 0x0000078c, 0x00000659, 0x0008000c, 0x00000007, 0x0000078d, 0x00000001, 0x00000032,
        0x0000077e, 0x00000782, 0x0000078c, 0x0003003e, 0x00000659, 0x0000078d, 0x00050051, 0x00000006,
        0x00000791, 0x000005f5, 0x00000003, 0x00070050, 0x00000007, 0x00000792, 0x00000791, 0x00000791,
        0x00000791, 0x00000791, 0x0004003d, 0x00000007, 0x00000794, 0x00000661, 0x0008000c, 0x00000007,
        0x00000795, 0x00000001, 0x00000032, 0x0000077b, 0x00000792, 0x00000794, 0x0003003e, 0x00000661,
        0x00000795, 0x0004003d, 0x00000007, 0x0000079c, 0x00000669, 0x0008000c, 0x00000007, 0x0000079d,
        0x00000001, 0x00000032, 0x0000077e, 0x00000792, 0x0000079c, 0x0003003e, 0x00000669, 0x0000079d,
        0x00050051, 0x00000006, 0x000007a1, 0x000005fb, 0x00000003, 0x00070050, 0x00000007, 0x000007a2,
        0x000007a1, 0x000007a1, 0x000007a1, 0x000007a1, 0x0004003d, 0x00000007, 0x000007a4, 0x00000671,
        0x0008000c, 0x00000007, 0x000007a5, 0x00000001, 0x00000032, 0x0000077b, 0x000007a2, 0x000007a4,
        0x0003003e, 0x00000671, 0x000007a5, 0x0004003d, 0x00000007, 0x000007ac, 0x00000679, 0x0008000c,
        0x00000007, 0x000007ad, 0x00000001, 0x00000032, 0x0000077e, 0x000007a2, 0x000007ac, 0x0003003e,
        0x00000679, 0x000007ad, 0x00050051, 0x00000006, 0x000007b1, 0x00000601, 0x00000003, 0x00070050,
        0x00000007, 0x000007b2, 0x000007b1, 0x000007b1, 0x000007b1, 0x000007b1, 0x0004003d, 0x00000007,
        0x000007b4, 0x00000681, 0x0008000c, 0x00000007, 0x000007b5, 0x00000001, 0x00000032, 0x0000077b,
        0x000007b2, 0x000007b4, 0x0003003e, 0x00000681, 0x000007b5, 0x0004003d, 0x00000007, 0x000007bc,
        0x00000689, 0x0008000c, 0x00000007, 0x000007bd, 0x00000001, 0x00000032, 0x0000077e, 0x000007b2,
        0x000007bc, 0x0003003e, 0x00000689, 0x000007bd, 0x00050051, 0x00000006, 0x000007c1, 0x00000607,
        0x00000003, 0x00070050, 0x00000007, 0x000007c2, 0x000007c1, 0x000007c1, 0x000007c1, 0x000007c1,
        0x0004003d, 0x00000007, 0x000007c4, 0x00000691, 0x0008000c, 0x00000007, 0x000007c5, 0x00000001,
        0x00000032, 0x0000077b, 0x000007c2, 0x000007c4, 0x0003003e, 0x00000691, 0x000007c5, 0x0004003d,
        0x00000007, 0x000007cc, 0x00000699, 0x0008000c, 0x00000007, 0x000007cd, 0x00000001, 0x00000032,
        0x0000077e, 0x000007c2, 0x000007cc, 0x0003003e, 0x00000699, 0x000007cd, 0x00050051, 0x00000006,
        0x000007d1, 0x0000060d, 0x00000003, 0x00070050, 0x00000007, 0x000007d2, 0x000007d1, 0x000007d1,
        0x000007d1, 0x000007d1, 0x0004003d, 0x00000007, 0x000007d4, 0x000006a1, 0x0008000c, 0x00000007,
        0x000007d5, 0x00000001, 0x00000032, 0x0000077b, 0x000007d2, 0x000007d4, 0x0003003e, 0x000006a1,
        0x000007d5, 0x0004003d, 0x00000007, 0x000007dc, 0x000006a9, 0x0008000c, 0x00000007, 0x000007dd,
        0x00000001, 0x00000032, 0x0000077e, 0x000007d2, 0x000007dc, 0x0003003e, 0x000006a9, 0x000007dd,
        0x00050080, 0x00000010, 0x000007e0, 0x00000f5f, 0x000000ac, 0x000200f9, 0x000005e4, 0x000200f8,
        0x000005e6, 0x000400e0, 0x0000001f, 0x0000001f, 0x0000015a, 0x000200f9, 0x000004fd, 0x000200f8,
        0x000004fd, 0x00050080, 0x00000010, 0x000007e2, 0x00000f45, 0x000000ac, 0x000200f9, 0x000004fa,
        0x000200f8, 0x000004fc, 0x000200f9, 0x000000f7, 0x000200f8, 0x000000f7, 0x00050080, 0x00000010,
        0x000007e4, 0x00000f38, 0x000000de, 0x000200f9, 0x000000f4, 0x000200f8, 0x000000f6, 0x000200f9,
        0x000007e6, 0x000200f8, 0x000007e6, 0x000700f5, 0x00000010, 0x00000f39, 0x00000011, 0x000000f6,
        0x00000852, 0x000007e9, 0x000500b0, 0x00000058, 0x000007ec, 0x00000f39, 0x00000041, 0x000400f6,
        0x000007e8, 0x000007e9, 0x00000000, 0x000400fa, 0x000007ec, 0x000007e7, 0x000007e8, 0x000200f8,
        0x000007e7, 0x00050080, 0x00000010, 0x000007f0, 0x00000073, 0x00000f39, 0x000500c2, 0x00000010,
        0x000007f4, 0x000007f0, 0x0000006b, 0x00050080, 0x00000010, 0x000007f5, 0x00000042, 0x000007f4,
        0x000500b0, 0x00000058, 0x000007f9, 0x000007f5, 0x00000079, 0x000300f7, 0x000007fb, 0x00000000,
        0x000400fa, 0x000007f9, 0x000007fa, 0x000007fb, 0x000200f8, 0x000007fa, 0x00050041, 0x00000009,
        0x000007fe, 0x000000c9, 0x00000f39, 0x0004003d, 0x00000006, 0x000007ff, 0x000007fe, 0x000500ba,
        0x00000058, 0x00000800, 0x000007ff, 0x000000cb, 0x000300f7, 0x00000803, 0x00000000, 0x000400fa,
        0x00000800, 0x00000802, 0x00000809, 0x000200f8, 0x00000802, 0x0004003d, 0x00000006, 0x00000807,
        0x000007fe, 0x00050088, 0x00000006, 0x00000808, 0x00000804, 0x00000807, 0x000200f9, 0x00000803,
        0x000200f8, 0x00000809, 0x000200f9, 0x00000803, 0x000200f8, 0x00000803, 0x000700f5, 0x00000006,
        0x00000f3a, 0x00000808, 0x00000802, 0x000000cb, 0x00000809, 0x00050041, 0x00000030, 0x0000080d,
        0x000000a2, 0x00000f39, 0x0004003d, 0x00000010, 0x0000080e, 0x0000080d, 0x00050041, 0x00000008,
        0x00000811, 0x000000cf, 0x00000f39, 0x0004003d, 0x00000007, 0x00000812, 0x00000811, 0x0005008e,
        0x00000007, 0x00000814, 0x00000812, 0x00000f3a, 0x00050041, 0x00000008, 0x00000817, 0x000000d3,
        0x00000f39, 0x0004003d, 0x00000007, 0x00000818, 0x00000817, 0x0005008e, 0x00000007, 0x0000081a,
        0x00000818, 0x00000f3a, 0x000300f7, 0x0000081d, 0x00000000, 0x000400fa, 0x0000005f, 0x0000081c,
        0x0000081d, 0x000200f8, 0x0000081c, 0x00050080, 0x00000010, 0x00000825, 0x0000080e, 0x000000ef,
        0x00060041, 0x00000170, 0x00000826, 0x00000822, 0x00000077, 0x00000825, 0x0004003d, 0x00000007,
        0x00000827, 0x00000826, 0x0008000c, 0x00000007, 0x0000082c, 0x00000001, 0x0000002b, 0x00000827,
        0x00000829, 0x0000082b, 0x00050080, 0x00000010, 0x00000830, 0x0000080e, 0x000000f2, 0x00060041,
        0x00000170, 0x00000831, 0x00000822, 0x00000077, 0x00000830, 0x0004003d, 0x00000007, 0x00000832,
        0x00000831, 0x0008000c, 0x00000007, 0x00000833, 0x00000001, 0x0000002b, 0x00000832, 0x00000829,
        0x0000082b, 0x0004007f, 0x00000007, 0x00000836, 0x0000082c, 0x0006000c, 0x00000007, 0x00000837,
        0x00000001, 0x0000001b, 0x00000836, 0x00050081, 0x00000007, 0x00000838, 0x00000834, 0x00000837,
        0x00050088, 0x00000007, 0x00000839, 0x00000834, 0x00000838, 0x00050085, 0x00000007, 0x0000083b,
        0x00000814, 0x00000839, 0x0004007f, 0x00000007, 0x0000083d, 0x00000833, 0x0006000c, 0x00000007,
        0x0000083e, 0x00000001, 0x0000001b, 0x0000083d, 0x00050081, 0x00000007, 0x0000083f, 0x00000834,
        0x0000083e, 0x00050088, 0x00000007, 0x00000840, 0x00000834, 0x0000083f, 0x00050085, 0x00000007,
        0x00000842, 0x0000081a, 0x00000840, 0x000200f9, 0x0000081d, 0x000200f8, 0x0000081d, 0x000700f5,
        0x00000007, 0x00000f3d, 0x0000081a, 0x00000803, 0x00000842, 0x0000081c, 0x000700f5, 0x00000007,
        0x00000f3c, 0x00000814, 0x00000803, 0x0000083b, 0x0000081c, 0x00050080, 0x00000010, 0x00000849,
        0x0000080e, 0x000000ef, 0x00060041, 0x00000170, 0x0000084b, 0x00000846, 0x00000077, 0x00000849,
        0x0003003e, 0x0000084b, 0x00000f3c, 0x00050080, 0x00000010, 0x0000084e, 0x0000080e, 0x000000f2,
        0x00060041, 0x00000170, 0x00000850, 0x00000846, 0x00000077, 0x0000084e, 0x0003003e, 0x00000850,
        0x00000f3d, 0x000200f9, 0x000007fb, 0x000200f8, 0x000007fb, 0x000200f9, 0x000007e9, 0x000200f8,
        0x000007e9, 0x00050080, 0x00000010, 0x00000852, 0x00000f39, 0x000000ac, 0x000200f9, 0x000007e6,
        0x000200f8, 0x000007e8, 0x000100fd, 0x00010038,
    ];
    #[rustfmt::skip]
    const VK_ATTN_Q8_Q14_QUANT_SPV: &[u32] = &[
        0x07230203, 0x00010600, 0x000d000b, 0x000002a6, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
        0x0000003d, 0x00020011, 0x00000041, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
        0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x000a000f, 0x00000005, 0x00000004, 0x6e69616d,
        0x00000000, 0x00000031, 0x00000036, 0x00000049, 0x0000006b, 0x0000018c, 0x00060010, 0x00000004,
        0x00000011, 0x00000080, 0x00000001, 0x00000001, 0x00040047, 0x00000031, 0x0000000b, 0x0000001c,
        0x00040047, 0x00000036, 0x0000000b, 0x0000001a, 0x00030047, 0x00000047, 0x00000002, 0x00050048,
        0x00000047, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x00000047, 0x00000001, 0x00000023,
        0x00000004, 0x00050048, 0x00000047, 0x00000002, 0x00000023, 0x00000008, 0x00050048, 0x00000047,
        0x00000003, 0x00000023, 0x0000000c, 0x00050048, 0x00000047, 0x00000004, 0x00000023, 0x00000010,
        0x00050048, 0x00000047, 0x00000005, 0x00000023, 0x00000014, 0x00050048, 0x00000047, 0x00000006,
        0x00000023, 0x00000018, 0x00050048, 0x00000047, 0x00000007, 0x00000023, 0x0000001c, 0x00040047,
        0x00000068, 0x00000006, 0x00000010, 0x00030047, 0x00000069, 0x00000002, 0x00040048, 0x00000069,
        0x00000000, 0x00000018, 0x00050048, 0x00000069, 0x00000000, 0x00000023, 0x00000000, 0x00030047,
        0x0000006b, 0x00000018, 0x00040047, 0x0000006b, 0x00000021, 0x00000000, 0x00040047, 0x0000006b,
        0x00000022, 0x00000000, 0x00040047, 0x00000189, 0x00000006, 0x00000010, 0x00030047, 0x0000018a,
        0x00000002, 0x00040048, 0x0000018a, 0x00000000, 0x00000019, 0x00050048, 0x0000018a, 0x00000000,
        0x00000023, 0x00000000, 0x00030047, 0x0000018c, 0x00000019, 0x00040047, 0x0000018c, 0x00000021,
        0x00000001, 0x00040047, 0x0000018c, 0x00000022, 0x00000000, 0x00020013, 0x00000002, 0x00030021,
        0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000001, 0x00040017, 0x00000007,
        0x00000006, 0x00000004, 0x00040015, 0x00000009, 0x00000020, 0x00000000, 0x00040017, 0x0000000e,
        0x00000009, 0x00000004, 0x0004002b, 0x00000009, 0x00000013, 0x000000ff, 0x0007002c, 0x0000000e,
        0x00000014, 0x00000013, 0x00000013, 0x00000013, 0x00000013, 0x0004002b, 0x00000009, 0x00000016,
        0x00000000, 0x0004002b, 0x00000009, 0x0000001a, 0x00000001, 0x0004002b, 0x00000009, 0x0000001d,
        0x00000008, 0x0004002b, 0x00000009, 0x00000020, 0x00000002, 0x0004002b, 0x00000009, 0x00000023,
        0x00000010, 0x0004002b, 0x00000009, 0x00000026, 0x00000003, 0x0004002b, 0x00000009, 0x00000029,
        0x00000018, 0x00040017, 0x0000002f, 0x00000009, 0x00000003, 0x00040020, 0x00000030, 0x00000001,
        0x0000002f, 0x0004003b, 0x00000030, 0x00000031, 0x00000001, 0x00040020, 0x00000032, 0x00000001,
        0x00000009, 0x0004003b, 0x00000030, 0x00000036, 0x00000001, 0x00030016, 0x00000046, 0x00000020,
        0x000a001e, 0x00000047, 0x00000009, 0x00000009, 0x00000009, 0x00000009, 0x00000046, 0x00000009,
        0x00000009, 0x00000009, 0x00040020, 0x00000048, 0x00000009, 0x00000047, 0x0004003b, 0x00000048,
        0x00000049, 0x00000009, 0x0004002b, 0x00000006, 0x0000004a, 0x00000000, 0x00040020, 0x0000004b,
        0x00000009, 0x00000009, 0x00020014, 0x0000004e, 0x0004002b, 0x00000006, 0x00000055, 0x00000001,
        0x0004002b, 0x00000009, 0x0000005b, 0x00000004, 0x00040017, 0x00000065, 0x00000046, 0x00000004,
        0x0003001d, 0x00000068, 0x00000065, 0x0003001e, 0x00000069, 0x00000068, 0x00040020, 0x0000006a,
        0x0000000c, 0x00000069, 0x0004003b, 0x0000006a, 0x0000006b, 0x0000000c, 0x00040020, 0x0000006e,
        0x0000000c, 0x00000065, 0x0004002b, 0x00000046, 0x0000009f, 0x00000000, 0x0004002b, 0x00000046,
        0x000000a4, 0x42fe0000, 0x0004002b, 0x00000046, 0x000000b3, 0xc2fe0000, 0x0007002c, 0x00000065,
        0x000000b4, 0x000000b3, 0x000000b3, 0x000000b3, 0x000000b3, 0x0007002c, 0x00000065, 0x000000b5,
        0x000000a4, 0x000000a4, 0x000000a4, 0x000000a4, 0x0004002b, 0x00000046, 0x000000bb, 0x437e0000,
        0x0004002b, 0x00000009, 0x00000187, 0x00000005, 0x0003001d, 0x00000189, 0x0000000e, 0x0003001e,
        0x0000018a, 0x00000189, 0x00040020, 0x0000018b, 0x0000000c, 0x0000018a, 0x0004003b, 0x0000018b,
        0x0000018c, 0x0000000c, 0x00040020, 0x00000195, 0x0000000c, 0x0000000e, 0x0004002b, 0x00000046,
        0x000001a8, 0x3c010204, 0x0004002b, 0x00000006, 0x000001aa, 0x00000004, 0x00040020, 0x000001ab,
        0x00000009, 0x00000046, 0x0004002b, 0x00000006, 0x000001b0, 0xffffff80, 0x00050036, 0x00000002,
        0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x000300f7, 0x000001bb, 0x00000000,
        0x000300fb, 0x00000016, 0x000001bc, 0x000200f8, 0x000001bc, 0x00050041, 0x00000032, 0x00000033,
        0x00000031, 0x00000016, 0x0004003d, 0x00000009, 0x00000034, 0x00000033, 0x00050041, 0x00000032,
        0x00000037, 0x00000036, 0x0000001a, 0x0004003d, 0x00000009, 0x00000038, 0x00000037, 0x000500c2,
        0x00000009, 0x0000003b, 0x00000034, 0x0000001a, 0x000500c7, 0x00000009, 0x0000003e, 0x00000034,
        0x0000001a, 0x000500c2, 0x00000009, 0x00000041, 0x0000003b, 0x00000020, 0x000500c7, 0x00000009,
        0x00000044, 0x0000003b, 0x00000026, 0x00050041, 0x0000004b, 0x0000004c, 0x00000049, 0x0000004a,
        0x0004003d, 0x00000009, 0x0000004d, 0x0000004c, 0x000500ae, 0x0000004e, 0x0000004f, 0x00000041,
        0x0000004d, 0x000300f7, 0x00000051, 0x00000000, 0x000400fa, 0x0000004f, 0x00000050, 0x00000051,
        0x000200f8, 0x00000050, 0x000200f9, 0x000001bb, 0x000200f8, 0x00000051, 0x00050041, 0x0000004b,
        0x00000056, 0x00000049, 0x00000055, 0x0004003d, 0x00000009, 0x00000057, 0x00000056, 0x00050084,
        0x00000009, 0x00000058, 0x00000041, 0x00000057, 0x00050080, 0x00000009, 0x0000005a, 0x00000058,
        0x00000038, 0x00050084, 0x00000009, 0x0000005c, 0x0000005a, 0x0000005b, 0x00050080, 0x00000009,
        0x0000005e, 0x0000005c, 0x00000044, 0x00050084, 0x00000009, 0x00000061, 0x0000005e, 0x0000001d,
        0x00050084, 0x00000009, 0x00000063, 0x0000003e, 0x0000005b, 0x00050080, 0x00000009, 0x00000064,
        0x00000061, 0x00000063, 0x00060041, 0x0000006e, 0x0000006f, 0x0000006b, 0x0000004a, 0x00000064,
        0x0004003d, 0x00000065, 0x00000070, 0x0000006f, 0x00050080, 0x00000009, 0x00000073, 0x00000064,
        0x0000001a, 0x00060041, 0x0000006e, 0x00000074, 0x0000006b, 0x0000004a, 0x00000073, 0x0004003d,
        0x00000065, 0x00000075, 0x00000074, 0x00050080, 0x00000009, 0x00000078, 0x00000064, 0x00000020,
        0x00060041, 0x0000006e, 0x00000079, 0x0000006b, 0x0000004a, 0x00000078, 0x0004003d, 0x00000065,
        0x0000007a, 0x00000079, 0x00050080, 0x00000009, 0x0000007d, 0x00000064, 0x00000026, 0x00060041,
        0x0000006e, 0x0000007e, 0x0000006b, 0x0000004a, 0x0000007d, 0x0004003d, 0x00000065, 0x0000007f,
        0x0000007e, 0x0006000c, 0x00000065, 0x00000082, 0x00000001, 0x00000004, 0x00000070, 0x0006000c,
        0x00000065, 0x00000084, 0x00000001, 0x00000004, 0x00000075, 0x0007000c, 0x00000065, 0x00000085,
        0x00000001, 0x00000028, 0x00000082, 0x00000084, 0x0006000c, 0x00000065, 0x00000087, 0x00000001,
        0x00000004, 0x0000007a, 0x0006000c, 0x00000065, 0x00000089, 0x00000001, 0x00000004, 0x0000007f,
        0x0007000c, 0x00000065, 0x0000008a, 0x00000001, 0x00000028, 0x00000087, 0x00000089, 0x0007000c,
        0x00000065, 0x0000008b, 0x00000001, 0x00000028, 0x00000085, 0x0000008a, 0x00050051, 0x00000046,
        0x0000008f, 0x0000008b, 0x00000000, 0x00050051, 0x00000046, 0x00000091, 0x0000008b, 0x00000001,
        0x0007000c, 0x00000046, 0x00000092, 0x00000001, 0x00000028, 0x0000008f, 0x00000091, 0x00050051,
        0x00000046, 0x00000094, 0x0000008b, 0x00000002, 0x00050051, 0x00000046, 0x00000096, 0x0000008b,
        0x00000003, 0x0007000c, 0x00000046, 0x00000097, 0x00000001, 0x00000028, 0x00000094, 0x00000096,
        0x0007000c, 0x00000046, 0x00000098, 0x00000001, 0x00000028, 0x00000092, 0x00000097, 0x0006015a,
        0x00000046, 0x0000009b, 0x00000026, 0x00000098, 0x0000001a, 0x0007000c, 0x00000046, 0x0000009c,
        0x00000001, 0x00000028, 0x00000098, 0x0000009b, 0x000500ba, 0x0000004e, 0x000000a0, 0x0000009c,
        0x0000009f, 0x000300f7, 0x000000a3, 0x00000000, 0x000400fa, 0x000000a0, 0x000000a2, 0x000000a7,
        0x000200f8, 0x000000a2, 0x00050088, 0x00000046, 0x000000a6, 0x000000a4, 0x0000009c, 0x000200f9,
        0x000000a3, 0x000200f8, 0x000000a7, 0x000200f9, 0x000000a3, 0x000200f8, 0x000000a3, 0x000700f5,
        0x00000046, 0x000002a5, 0x000000a6, 0x000000a2, 0x0000009f, 0x000000a7, 0x0005008e, 0x00000065,
        0x000000af, 0x00000070, 0x000002a5, 0x0006000c, 0x00000065, 0x000000b2, 0x00000001, 0x00000001,
        0x000000af, 0x0008000c, 0x00000065, 0x000000b6, 0x00000001, 0x0000002b, 0x000000b2, 0x000000b4,
        0x000000b5, 0x00050083, 0x00000065, 0x000000ba, 0x000000af, 0x000000b6, 0x0005008e, 0x00000065,
        0x000000bc, 0x000000ba, 0x000000bb, 0x0006000c, 0x00000065, 0x000000bd, 0x00000001, 0x00000001,
        0x000000bc, 0x0008000c, 0x00000065, 0x000000be, 0x00000001, 0x0000002b, 0x000000bd, 0x000000b4,
        0x000000b5, 0x0004006e, 0x00000007, 0x000000c1, 0x000000b6, 0x0004006e, 0x00000007, 0x000000c4,
        0x000000be, 0x00050051, 0x00000006, 0x000000c6, 0x000000c1, 0x00000000, 0x00050051, 0x00000006,
        0x000000c8, 0x000000c1, 0x00000001, 0x00050080, 0x00000006, 0x000000c9, 0x000000c6, 0x000000c8,
        0x00050051, 0x00000006, 0x000000cb, 0x000000c1, 0x00000002, 0x00050080, 0x00000006, 0x000000cc,
        0x000000c9, 0x000000cb, 0x00050051, 0x00000006, 0x000000ce, 0x000000c1, 0x00000003, 0x00050080,
        0x00000006, 0x000000cf, 0x000000cc, 0x000000ce, 0x00050051, 0x00000006, 0x000000d3, 0x000000c4,
        0x00000000, 0x00050051, 0x00000006, 0x000000d5, 0x000000c4, 0x00000001, 0x00050080, 0x00000006,
        0x000000d6, 0x000000d3, 0x000000d5, 0x00050051, 0x00000006, 0x000000d8, 0x000000c4, 0x00000002,
        0x00050080, 0x00000006, 0x000000d9, 0x000000d6, 0x000000d8, 0x00050051, 0x00000006, 0x000000db,
        0x000000c4, 0x00000003, 0x00050080, 0x00000006, 0x000000dc, 0x000000d9, 0x000000db, 0x0004007c,
        0x0000000e, 0x000001c5, 0x000000c1, 0x000500c7, 0x0000000e, 0x000001c6, 0x000001c5, 0x00000014,
        0x00050051, 0x00000009, 0x000001c8, 0x000001c6, 0x00000000, 0x00050051, 0x00000009, 0x000001ca,
        0x000001c6, 0x00000001, 0x000500c4, 0x00000009, 0x000001cb, 0x000001ca, 0x0000001d, 0x000500c5,
        0x00000009, 0x000001cc, 0x000001c8, 0x000001cb, 0x00050051, 0x00000009, 0x000001ce, 0x000001c6,
        0x00000002, 0x000500c4, 0x00000009, 0x000001cf, 0x000001ce, 0x00000023, 0x000500c5, 0x00000009,
        0x000001d0, 0x000001cc, 0x000001cf, 0x00050051, 0x00000009, 0x000001d2, 0x000001c6, 0x00000003,
        0x000500c4, 0x00000009, 0x000001d3, 0x000001d2, 0x00000029, 0x000500c5, 0x00000009, 0x000001d4,
        0x000001d0, 0x000001d3, 0x0004007c, 0x0000000e, 0x000001d9, 0x000000c4, 0x000500c7, 0x0000000e,
        0x000001da, 0x000001d9, 0x00000014, 0x00050051, 0x00000009, 0x000001dc, 0x000001da, 0x00000000,
        0x00050051, 0x00000009, 0x000001de, 0x000001da, 0x00000001, 0x000500c4, 0x00000009, 0x000001df,
        0x000001de, 0x0000001d, 0x000500c5, 0x00000009, 0x000001e0, 0x000001dc, 0x000001df, 0x00050051,
        0x00000009, 0x000001e2, 0x000001da, 0x00000002, 0x000500c4, 0x00000009, 0x000001e3, 0x000001e2,
        0x00000023, 0x000500c5, 0x00000009, 0x000001e4, 0x000001e0, 0x000001e3, 0x00050051, 0x00000009,
        0x000001e6, 0x000001da, 0x00000003, 0x000500c4, 0x00000009, 0x000001e7, 0x000001e6, 0x00000029,
        0x000500c5, 0x00000009, 0x000001e8, 0x000001e4, 0x000001e7, 0x0005008e, 0x00000065, 0x000000e9,
        0x00000075, 0x000002a5, 0x0006000c, 0x00000065, 0x000000eb, 0x00000001, 0x00000001, 0x000000e9,
        0x0008000c, 0x00000065, 0x000000ec, 0x00000001, 0x0000002b, 0x000000eb, 0x000000b4, 0x000000b5,
        0x00050083, 0x00000065, 0x000000ef, 0x000000e9, 0x000000ec, 0x0005008e, 0x00000065, 0x000000f0,
        0x000000ef, 0x000000bb, 0x0006000c, 0x00000065, 0x000000f1, 0x00000001, 0x00000001, 0x000000f0,
        0x0008000c, 0x00000065, 0x000000f2, 0x00000001, 0x0000002b, 0x000000f1, 0x000000b4, 0x000000b5,
        0x0004006e, 0x00000007, 0x000000f4, 0x000000ec, 0x0004006e, 0x00000007, 0x000000f6, 0x000000f2,
        0x00050051, 0x00000006, 0x000000f8, 0x000000f4, 0x00000000, 0x00050051, 0x00000006, 0x000000fa,
        0x000000f4, 0x00000001, 0x00050080, 0x00000006, 0x000000fb, 0x000000f8, 0x000000fa, 0x00050051,
        0x00000006, 0x000000fd, 0x000000f4, 0x00000002, 0x00050080, 0x00000006, 0x000000fe, 0x000000fb,
        0x000000fd, 0x00050051, 0x00000006, 0x00000100, 0x000000f4, 0x00000003, 0x00050080, 0x00000006,
        0x00000101, 0x000000fe, 0x00000100, 0x00050080, 0x00000006, 0x00000103, 0x000000cf, 0x00000101,
        0x00050051, 0x00000006, 0x00000105, 0x000000f6, 0x00000000, 0x00050051, 0x00000006, 0x00000107,
        0x000000f6, 0x00000001, 0x00050080, 0x00000006, 0x00000108, 0x00000105, 0x00000107, 0x00050051,
        0x00000006, 0x0000010a, 0x000000f6, 0x00000002, 0x00050080, 0x00000006, 0x0000010b, 0x00000108,
        0x0000010a, 0x00050051, 0x00000006, 0x0000010d, 0x000000f6, 0x00000003, 0x00050080, 0x00000006,
        0x0000010e, 0x0000010b, 0x0000010d, 0x00050080, 0x00000006, 0x00000110, 0x000000dc, 0x0000010e,
        0x0004007c, 0x0000000e, 0x000001ed, 0x000000f4, 0x000500c7, 0x0000000e, 0x000001ee, 0x000001ed,
        0x00000014, 0x00050051, 0x00000009, 0x000001f0, 0x000001ee, 0x00000000, 0x00050051, 0x00000009,
        0x000001f2, 0x000001ee, 0x00000001, 0x000500c4, 0x00000009, 0x000001f3, 0x000001f2, 0x0000001d,
        0x000500c5, 0x00000009, 0x000001f4, 0x000001f0, 0x000001f3, 0x00050051, 0x00000009, 0x000001f6,
        0x000001ee, 0x00000002, 0x000500c4, 0x00000009, 0x000001f7, 0x000001f6, 0x00000023, 0x000500c5,
        0x00000009, 0x000001f8, 0x000001f4, 0x000001f7, 0x00050051, 0x00000009, 0x000001fa, 0x000001ee,
        0x00000003, 0x000500c4, 0x00000009, 0x000001fb, 0x000001fa, 0x00000029, 0x000500c5, 0x00000009,
        0x000001fc, 0x000001f8, 0x000001fb, 0x0004007c, 0x0000000e, 0x00000201, 0x000000f6, 0x000500c7,
        0x0000000e, 0x00000202, 0x00000201, 0x00000014, 0x00050051, 0x00000009, 0x00000204, 0x00000202,
        0x00000000, 0x00050051, 0x00000009, 0x00000206, 0x00000202, 0x00000001, 0x000500c4, 0x00000009,
        0x00000207, 0x00000206, 0x0000001d, 0x000500c5, 0x00000009, 0x00000208, 0x00000204, 0x00000207,
        0x00050051, 0x00000009, 0x0000020a, 0x00000202, 0x00000002, 0x000500c4, 0x00000009, 0x0000020b,
        0x0000020a, 0x00000023, 0x000500c5, 0x00000009, 0x0000020c, 0x00000208, 0x0000020b, 0x00050051,
        0x00000009, 0x0000020e, 0x00000202, 0x00000003, 0x000500c4, 0x00000009, 0x0000020f, 0x0000020e,
        0x00000029, 0x000500c5, 0x00000009, 0x00000210, 0x0000020c, 0x0000020f, 0x0005008e, 0x00000065,
        0x0000011b, 0x0000007a, 0x000002a5, 0x0006000c, 0x00000065, 0x0000011d, 0x00000001, 0x00000001,
        0x0000011b, 0x0008000c, 0x00000065, 0x0000011e, 0x00000001, 0x0000002b, 0x0000011d, 0x000000b4,
        0x000000b5, 0x00050083, 0x00000065, 0x00000121, 0x0000011b, 0x0000011e, 0x0005008e, 0x00000065,
        0x00000122, 0x00000121, 0x000000bb, 0x0006000c, 0x00000065, 0x00000123, 0x00000001, 0x00000001,
        0x00000122, 0x0008000c, 0x00000065, 0x00000124, 0x00000001, 0x0000002b, 0x00000123, 0x000000b4,
        0x000000b5, 0x0004006e, 0x00000007, 0x00000126, 0x0000011e, 0x0004006e, 0x00000007, 0x00000128,
        0x00000124, 0x00050051, 0x00000006, 0x0000012a, 0x00000126, 0x00000000, 0x00050051, 0x00000006,
        0x0000012c, 0x00000126, 0x00000001, 0x00050080, 0x00000006, 0x0000012d, 0x0000012a, 0x0000012c,
        0x00050051, 0x00000006, 0x0000012f, 0x00000126, 0x00000002, 0x00050080, 0x00000006, 0x00000130,
        0x0000012d, 0x0000012f, 0x00050051, 0x00000006, 0x00000132, 0x00000126, 0x00000003, 0x00050080,
        0x00000006, 0x00000133, 0x00000130, 0x00000132, 0x00050080, 0x00000006, 0x00000135, 0x00000103,
        0x00000133, 0x00050051, 0x00000006, 0x00000137, 0x00000128, 0x00000000, 0x00050051, 0x00000006,
        0x00000139, 0x00000128, 0x00000001, 0x00050080, 0x00000006, 0x0000013a, 0x00000137, 0x00000139,
        0x00050051, 0x00000006, 0x0000013c, 0x00000128, 0x00000002, 0x00050080, 0x00000006, 0x0000013d,
        0x0000013a, 0x0000013c, 0x00050051, 0x00000006, 0x0000013f, 0x00000128, 0x00000003, 0x00050080,
        0x00000006, 0x00000140, 0x0000013d, 0x0000013f, 0x00050080, 0x00000006, 0x00000142, 0x00000110,
        0x00000140, 0x0004007c, 0x0000000e, 0x00000215, 0x00000126, 0x000500c7, 0x0000000e, 0x00000216,
        0x00000215, 0x00000014, 0x00050051, 0x00000009, 0x00000218, 0x00000216, 0x00000000, 0x00050051,
        0x00000009, 0x0000021a, 0x00000216, 0x00000001, 0x000500c4, 0x00000009, 0x0000021b, 0x0000021a,
        0x0000001d, 0x000500c5, 0x00000009, 0x0000021c, 0x00000218, 0x0000021b, 0x00050051, 0x00000009,
        0x0000021e, 0x00000216, 0x00000002, 0x000500c4, 0x00000009, 0x0000021f, 0x0000021e, 0x00000023,
        0x000500c5, 0x00000009, 0x00000220, 0x0000021c, 0x0000021f, 0x00050051, 0x00000009, 0x00000222,
        0x00000216, 0x00000003, 0x000500c4, 0x00000009, 0x00000223, 0x00000222, 0x00000029, 0x000500c5,
        0x00000009, 0x00000224, 0x00000220, 0x00000223, 0x0004007c, 0x0000000e, 0x00000229, 0x00000128,
        0x000500c7, 0x0000000e, 0x0000022a, 0x00000229, 0x00000014, 0x00050051, 0x00000009, 0x0000022c,
        0x0000022a, 0x00000000, 0x00050051, 0x00000009, 0x0000022e, 0x0000022a, 0x00000001, 0x000500c4,
        0x00000009, 0x0000022f, 0x0000022e, 0x0000001d, 0x000500c5, 0x00000009, 0x00000230, 0x0000022c,
        0x0000022f, 0x00050051, 0x00000009, 0x00000232, 0x0000022a, 0x00000002, 0x000500c4, 0x00000009,
        0x00000233, 0x00000232, 0x00000023, 0x000500c5, 0x00000009, 0x00000234, 0x00000230, 0x00000233,
        0x00050051, 0x00000009, 0x00000236, 0x0000022a, 0x00000003, 0x000500c4, 0x00000009, 0x00000237,
        0x00000236, 0x00000029, 0x000500c5, 0x00000009, 0x00000238, 0x00000234, 0x00000237, 0x0005008e,
        0x00000065, 0x0000014d, 0x0000007f, 0x000002a5, 0x0006000c, 0x00000065, 0x0000014f, 0x00000001,
        0x00000001, 0x0000014d, 0x0008000c, 0x00000065, 0x00000150, 0x00000001, 0x0000002b, 0x0000014f,
        0x000000b4, 0x000000b5, 0x00050083, 0x00000065, 0x00000153, 0x0000014d, 0x00000150, 0x0005008e,
        0x00000065, 0x00000154, 0x00000153, 0x000000bb, 0x0006000c, 0x00000065, 0x00000155, 0x00000001,
        0x00000001, 0x00000154, 0x0008000c, 0x00000065, 0x00000156, 0x00000001, 0x0000002b, 0x00000155,
        0x000000b4, 0x000000b5, 0x0004006e, 0x00000007, 0x00000158, 0x00000150, 0x0004006e, 0x00000007,
        0x0000015a, 0x00000156, 0x00050051, 0x00000006, 0x0000015c, 0x00000158, 0x00000000, 0x00050051,
        0x00000006, 0x0000015e, 0x00000158, 0x00000001, 0x00050080, 0x00000006, 0x0000015f, 0x0000015c,
        0x0000015e, 0x00050051, 0x00000006, 0x00000161, 0x00000158, 0x00000002, 0x00050080, 0x00000006,
        0x00000162, 0x0000015f, 0x00000161, 0x00050051, 0x00000006, 0x00000164, 0x00000158, 0x00000003,
        0x00050080, 0x00000006, 0x00000165, 0x00000162, 0x00000164, 0x00050080, 0x00000006, 0x00000167,
        0x00000135, 0x00000165, 0x00050051, 0x00000006, 0x00000169, 0x0000015a, 0x00000000, 0x00050051,
        0x00000006, 0x0000016b, 0x0000015a, 0x00000001, 0x00050080, 0x00000006, 0x0000016c, 0x00000169,
        0x0000016b, 0x00050051, 0x00000006, 0x0000016e, 0x0000015a, 0x00000002, 0x00050080, 0x00000006,
        0x0000016f, 0x0000016c, 0x0000016e, 0x00050051, 0x00000006, 0x00000171, 0x0000015a, 0x00000003,
        0x00050080, 0x00000006, 0x00000172, 0x0000016f, 0x00000171, 0x00050080, 0x00000006, 0x00000174,
        0x00000142, 0x00000172, 0x0004007c, 0x0000000e, 0x0000023d, 0x00000158, 0x000500c7, 0x0000000e,
        0x0000023e, 0x0000023d, 0x00000014, 0x00050051, 0x00000009, 0x00000240, 0x0000023e, 0x00000000,
        0x00050051, 0x00000009, 0x00000242, 0x0000023e, 0x00000001, 0x000500c4, 0x00000009, 0x00000243,
        0x00000242, 0x0000001d, 0x000500c5, 0x00000009, 0x00000244, 0x00000240, 0x00000243, 0x00050051,
        0x00000009, 0x00000246, 0x0000023e, 0x00000002, 0x000500c4, 0x00000009, 0x00000247, 0x00000246,
        0x00000023, 0x000500c5, 0x00000009, 0x00000248, 0x00000244, 0x00000247, 0x00050051, 0x00000009,
        0x0000024a, 0x0000023e, 0x00000003, 0x000500c4, 0x00000009, 0x0000024b, 0x0000024a, 0x00000029,
        0x000500c5, 0x00000009, 0x0000024c, 0x00000248, 0x0000024b, 0x0004007c, 0x0000000e, 0x00000251,
        0x0000015a, 0x000500c7, 0x0000000e, 0x00000252, 0x00000251, 0x00000014, 0x00050051, 0x00000009,
        0x00000254, 0x00000252, 0x00000000, 0x00050051, 0x00000009, 0x00000256, 0x00000252, 0x00000001,
        0x000500c4, 0x00000009, 0x00000257, 0x00000256, 0x0000001d, 0x000500c5, 0x00000009, 0x00000258,
        0x00000254, 0x00000257, 0x00050051, 0x00000009, 0x0000025a, 0x00000252, 0x00000002, 0x000500c4,
        0x00000009, 0x0000025b, 0x0000025a, 0x00000023, 0x000500c5, 0x00000009, 0x0000025c, 0x00000258,
        0x0000025b, 0x00050051, 0x00000009, 0x0000025e, 0x00000252, 0x00000003, 0x000500c4, 0x00000009,
        0x0000025f, 0x0000025e, 0x00000029, 0x000500c5, 0x00000009, 0x00000260, 0x0000025c, 0x0000025f,
        0x0006015a, 0x00000006, 0x0000017e, 0x00000026, 0x00000167, 0x0000001a, 0x00050080, 0x00000006,
        0x00000180, 0x00000167, 0x0000017e, 0x0006015a, 0x00000006, 0x00000182, 0x00000026, 0x00000174,
        0x0000001a, 0x00050080, 0x00000006, 0x00000184, 0x00000174, 0x00000182, 0x00050084, 0x00000009,
        0x00000188, 0x0000005e, 0x00000187, 0x00050080, 0x00000009, 0x0000018f, 0x00000188, 0x0000003e,
        0x00070050, 0x0000000e, 0x00000194, 0x000001d4, 0x000001fc, 0x00000224, 0x0000024c, 0x00060041,
        0x00000195, 0x00000196, 0x0000018c, 0x0000004a, 0x0000018f, 0x0003003e, 0x00000196, 0x00000194,
        0x00050080, 0x00000009, 0x00000198, 0x00000188, 0x00000020, 0x00050080, 0x00000009, 0x0000019a,
        0x00000198, 0x0000003e, 0x00070050, 0x0000000e, 0x0000019f, 0x000001e8, 0x00000210, 0x00000238,
        0x00000260, 0x00060041, 0x00000195, 0x000001a0, 0x0000018c, 0x0000004a, 0x0000019a, 0x0003003e,
        0x000001a0, 0x0000019f, 0x000500aa, 0x0000004e, 0x000001a2, 0x0000003e, 0x00000016, 0x000300f7,
        0x000001a4, 0x00000000, 0x000400fa, 0x000001a2, 0x000001a3, 0x000001a4, 0x000200f8, 0x000001a3,
        0x00050080, 0x00000009, 0x000001a6, 0x00000188, 0x0000005b, 0x00050085, 0x00000046, 0x000001a9,
        0x0000009c, 0x000001a8, 0x00050041, 0x000001ab, 0x000001ac, 0x00000049, 0x000001aa, 0x0004003d,
        0x00000046, 0x000001ad, 0x000001ac, 0x00050085, 0x00000046, 0x000001ae, 0x000001a9, 0x000001ad,
        0x0004007c, 0x00000009, 0x000001af, 0x000001ae, 0x00050084, 0x00000006, 0x000001b2, 0x000001b0,
        0x00000180, 0x0004007c, 0x00000009, 0x000001b3, 0x000001b2, 0x00050084, 0x00000006, 0x000001b5,
        0x000001b0, 0x00000184, 0x0004007c, 0x00000009, 0x000001b6, 0x000001b5, 0x00070050, 0x0000000e,
        0x000001b7, 0x000001af, 0x000001b3, 0x000001b6, 0x00000016, 0x00060041, 0x00000195, 0x000001b8,
        0x0000018c, 0x0000004a, 0x000001a6, 0x0003003e, 0x000001b8, 0x000001b7, 0x000200f9, 0x000001a4,
        0x000200f8, 0x000001a4, 0x000200f9, 0x000001bb, 0x000200f8, 0x000001bb, 0x000100fd, 0x00010038,
    ];
    #[rustfmt::skip]
    const VK_ATTN_Q8_DP4A_SPV: &[u32] = &[
        0x07230203, 0x00010600, 0x000d000b, 0x000008a7, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
        0x00000009, 0x00020011, 0x0000003d, 0x00020011, 0x00000041, 0x00020011, 0x00001151, 0x00020011,
        0x00001782, 0x00020011, 0x00001783, 0x0008000a, 0x5f565053, 0x5f52484b, 0x65746e69, 0x5f726567,
        0x5f746f64, 0x646f7270, 0x00746375, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
        0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0012000f, 0x00000005, 0x00000004, 0x6e69616d,
        0x00000000, 0x00000029, 0x0000002f, 0x0000003d, 0x000000eb, 0x000000f0, 0x0000010f, 0x00000119,
        0x000001c3, 0x000004d7, 0x00000501, 0x00000516, 0x00000736, 0x00000757, 0x00060010, 0x00000004,
        0x00000011, 0x00000080, 0x00000001, 0x00000001, 0x00040047, 0x00000029, 0x0000000b, 0x0000001b,
        0x00040047, 0x0000002f, 0x0000000b, 0x0000001a, 0x00030047, 0x0000003b, 0x00000002, 0x00050048,
        0x0000003b, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x0000003b, 0x00000001, 0x00000023,
        0x00000004, 0x00050048, 0x0000003b, 0x00000002, 0x00000023, 0x00000008, 0x00050048, 0x0000003b,
        0x00000003, 0x00000023, 0x0000000c, 0x00050048, 0x0000003b, 0x00000004, 0x00000023, 0x00000010,
        0x00050048, 0x0000003b, 0x00000005, 0x00000023, 0x00000014, 0x00050048, 0x0000003b, 0x00000006,
        0x00000023, 0x00000018, 0x00050048, 0x0000003b, 0x00000007, 0x00000023, 0x0000001c, 0x00040047,
        0x000000ed, 0x00000006, 0x00000002, 0x00030047, 0x000000ee, 0x00000002, 0x00040048, 0x000000ee,
        0x00000000, 0x00000018, 0x00050048, 0x000000ee, 0x00000000, 0x00000023, 0x00000000, 0x00030047,
        0x000000f0, 0x00000018, 0x00040047, 0x000000f0, 0x00000021, 0x00000002, 0x00040047, 0x000000f0,
        0x00000022, 0x00000000, 0x00040047, 0x00000116, 0x00000006, 0x00000010, 0x00030047, 0x00000117,
        0x00000002, 0x00040048, 0x00000117, 0x00000000, 0x00000018, 0x00050048, 0x00000117, 0x00000000,
        0x00000023, 0x00000000, 0x00030047, 0x00000119, 0x00000018, 0x00040047, 0x00000119, 0x00000021,
        0x00000001, 0x00040047, 0x00000119, 0x00000022, 0x00000000, 0x00040047, 0x000001c0, 0x00000006,
        0x00000010, 0x00030047, 0x000001c1, 0x00000002, 0x00040048, 0x000001c1, 0x00000000, 0x00000018,
        0x00050048, 0x000001c1, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x000001c3, 0x00000018,
        0x00040047, 0x000001c3, 0x00000021, 0x00000000, 0x00040047, 0x000001c3, 0x00000022, 0x00000000,
        0x00040047, 0x000004d4, 0x00000006, 0x00000002, 0x00030047, 0x000004d5, 0x00000002, 0x00040048,
        0x000004d5, 0x00000000, 0x00000018, 0x00050048, 0x000004d5, 0x00000000, 0x00000023, 0x00000000,
        0x00030047, 0x000004d7, 0x00000018, 0x00040047, 0x000004d7, 0x00000021, 0x00000004, 0x00040047,
        0x000004d7, 0x00000022, 0x00000000, 0x00040047, 0x000004fe, 0x00000006, 0x00000010, 0x00030047,
        0x000004ff, 0x00000002, 0x00040048, 0x000004ff, 0x00000000, 0x00000018, 0x00050048, 0x000004ff,
        0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x00000501, 0x00000018, 0x00040047, 0x00000501,
        0x00000021, 0x00000003, 0x00040047, 0x00000501, 0x00000022, 0x00000000, 0x00040047, 0x00000733,
        0x00000006, 0x00000010, 0x00030047, 0x00000734, 0x00000002, 0x00040048, 0x00000734, 0x00000000,
        0x00000018, 0x00050048, 0x00000734, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x00000736,
        0x00000018, 0x00040047, 0x00000736, 0x00000021, 0x00000006, 0x00040047, 0x00000736, 0x00000022,
        0x00000000, 0x00040047, 0x00000754, 0x00000006, 0x00000010, 0x00030047, 0x00000755, 0x00000002,
        0x00040048, 0x00000755, 0x00000000, 0x00000019, 0x00050048, 0x00000755, 0x00000000, 0x00000023,
        0x00000000, 0x00030047, 0x00000757, 0x00000019, 0x00040047, 0x00000757, 0x00000021, 0x00000005,
        0x00040047, 0x00000757, 0x00000022, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003,
        0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000, 0x00030016, 0x00000008, 0x00000010,
        0x00040017, 0x00000009, 0x00000008, 0x00000004, 0x00040015, 0x0000000e, 0x00000020, 0x00000001,
        0x0004002b, 0x0000000e, 0x00000014, 0x00000000, 0x0004002b, 0x0000000e, 0x00000015, 0x00000008,
        0x0004002b, 0x0000000e, 0x0000001c, 0x00000010, 0x0004002b, 0x0000000e, 0x00000020, 0x00000018,
        0x00040017, 0x00000027, 0x00000006, 0x00000003, 0x00040020, 0x00000028, 0x00000001, 0x00000027,
        0x0004003b, 0x00000028, 0x00000029, 0x00000001, 0x0004002b, 0x00000006, 0x0000002a, 0x00000000,
        0x00040020, 0x0000002b, 0x00000001, 0x00000006, 0x0004003b, 0x00000028, 0x0000002f, 0x00000001,
        0x0004002b, 0x00000006, 0x00000032, 0x00000006, 0x0004002b, 0x00000006, 0x00000035, 0x00000001,
        0x00030016, 0x0000003a, 0x00000020, 0x000a001e, 0x0000003b, 0x00000006, 0x00000006, 0x00000006,
        0x00000006, 0x0000003a, 0x00000006, 0x00000006, 0x00000006, 0x00040020, 0x0000003c, 0x00000009,
        0x0000003b, 0x0004003b, 0x0000003c, 0x0000003d, 0x00000009, 0x0004002b, 0x0000000e, 0x0000003e,
        0x00000007, 0x00040020, 0x0000003f, 0x00000009, 0x00000006, 0x0004002b, 0x00000006, 0x00000045,
        0x00000008, 0x00020014, 0x00000047, 0x0004002b, 0x0000000e, 0x0000004a, 0x00000006, 0x0004002b,
        0x00000006, 0x00000051, 0x00000004, 0x0004002b, 0x00000006, 0x00000055, 0x0000000f, 0x0004002b,
        0x0000000e, 0x0000005f, 0x00000002, 0x0004002b, 0x0000000e, 0x0000006b, 0x00000003, 0x0004002b,
        0x0000000e, 0x0000007b, 0x00000005, 0x0004001c, 0x00000087, 0x0000003a, 0x00000032, 0x00040020,
        0x00000088, 0x00000007, 0x00000087, 0x0004002b, 0x0000003a, 0x0000008b, 0xff7fc99e, 0x00040020,
        0x0000008c, 0x00000007, 0x0000003a, 0x0004002b, 0x0000003a, 0x00000090, 0x00000000, 0x00040017,
        0x00000092, 0x0000003a, 0x00000004, 0x0004001c, 0x00000093, 0x00000092, 0x00000032, 0x00040020,
        0x00000094, 0x00000007, 0x00000093, 0x0007002c, 0x00000092, 0x00000097, 0x00000090, 0x00000090,
        0x00000090, 0x00000090, 0x00040020, 0x00000098, 0x00000007, 0x00000092, 0x0004002b, 0x0000000e,
        0x0000009e, 0x00000001, 0x0004002b, 0x00000006, 0x000000a8, 0x00000003, 0x0004002b, 0x00000006,
        0x000000aa, 0x00000010, 0x0004002b, 0x00000006, 0x000000ad, 0x00000002, 0x0004002b, 0x00000006,
        0x000000b2, 0x0000003f, 0x0004002b, 0x00000006, 0x000000b9, 0x00000007, 0x0004002b, 0x00000006,
        0x000000e8, 0x00000080, 0x0004001c, 0x000000e9, 0x00000008, 0x000000e8, 0x00040020, 0x000000ea,
        0x00000004, 0x000000e9, 0x0004003b, 0x000000ea, 0x000000eb, 0x00000004, 0x0003001d, 0x000000ed,
        0x00000008, 0x0003001e, 0x000000ee, 0x000000ed, 0x00040020, 0x000000ef, 0x0000000c, 0x000000ee,
        0x0004003b, 0x000000ef, 0x000000f0, 0x0000000c, 0x00040020, 0x000000fd, 0x0000000c, 0x00000008,
        0x00040020, 0x00000100, 0x00000004, 0x00000008, 0x00040017, 0x0000010b, 0x00000006, 0x00000004,
        0x0004002b, 0x00000006, 0x0000010c, 0x00000180, 0x0004001c, 0x0000010d, 0x0000010b, 0x0000010c,
        0x00040020, 0x0000010e, 0x00000004, 0x0000010d, 0x0004003b, 0x0000010e, 0x0000010f, 0x00000004,
        0x0004002b, 0x00000006, 0x00000111, 0x00000040, 0x0003001d, 0x00000116, 0x0000010b, 0x0003001e,
        0x00000117, 0x00000116, 0x00040020, 0x00000118, 0x0000000c, 0x00000117, 0x0004003b, 0x00000118,
        0x00000119, 0x0000000c, 0x00040020, 0x00000121, 0x0000000c, 0x0000010b, 0x0004002b, 0x00000006,
        0x00000124, 0x80808080, 0x0007002c, 0x0000010b, 0x00000125, 0x00000124, 0x00000124, 0x00000124,
        0x00000124, 0x00040020, 0x00000127, 0x00000004, 0x0000010b, 0x0004002b, 0x00000006, 0x00000139,
        0x00000108, 0x0004002b, 0x00000006, 0x0000017c, 0x00000050, 0x0004002b, 0x00000006, 0x00000184,
        0x00000020, 0x0004002b, 0x00000006, 0x0000018c, 0x00000060, 0x0004002b, 0x00000006, 0x00000194,
        0x00000030, 0x0004002b, 0x00000006, 0x0000019c, 0x00000070, 0x0004002b, 0x00000006, 0x000001b9,
        0x00000014, 0x0004002b, 0x00000006, 0x000001bc, 0x00000005, 0x0003001d, 0x000001c0, 0x0000010b,
        0x0003001e, 0x000001c1, 0x000001c0, 0x00040020, 0x000001c2, 0x0000000c, 0x000001c1, 0x0004003b,
        0x000001c2, 0x000001c3, 0x0000000c, 0x0004002b, 0x0000003a, 0x000003cb, 0x3b810204, 0x00040017,
        0x000003f8, 0x00000047, 0x00000004, 0x0007002c, 0x00000092, 0x0000041d, 0x0000008b, 0x0000008b,
        0x0000008b, 0x0000008b, 0x0004002b, 0x0000003a, 0x00000449, 0xf149f2ca, 0x0003001d, 0x000004d4,
        0x00000008, 0x0003001e, 0x000004d5, 0x000004d4, 0x00040020, 0x000004d6, 0x0000000c, 0x000004d5,
        0x0004003b, 0x000004d6, 0x000004d7, 0x0000000c, 0x0003001d, 0x000004fe, 0x0000010b, 0x0003001e,
        0x000004ff, 0x000004fe, 0x00040020, 0x00000500, 0x0000000c, 0x000004ff, 0x0004003b, 0x00000500,
        0x00000501, 0x0000000c, 0x0007002c, 0x0000010b, 0x0000050b, 0x0000002a, 0x0000002a, 0x0000002a,
        0x0000002a, 0x0004002b, 0x00000006, 0x00000513, 0x00000400, 0x0004001c, 0x00000514, 0x00000009,
        0x00000513, 0x00040020, 0x00000515, 0x00000004, 0x00000514, 0x0004003b, 0x00000515, 0x00000516,
        0x00000004, 0x00040020, 0x0000051d, 0x00000004, 0x00000009, 0x0004002b, 0x0000000e, 0x00000697,
        0x00000004, 0x0004002b, 0x0000003a, 0x00000714, 0x3f800000, 0x0007002c, 0x00000092, 0x00000732,
        0x00000714, 0x00000714, 0x00000714, 0x00000714, 0x0003001d, 0x00000733, 0x00000092, 0x0003001e,
        0x00000734, 0x00000733, 0x00040020, 0x00000735, 0x0000000c, 0x00000734, 0x0004003b, 0x00000735,
        0x00000736, 0x0000000c, 0x00040020, 0x0000073a, 0x0000000c, 0x00000092, 0x0004002b, 0x0000003a,
        0x0000073d, 0xc2b00000, 0x0007002c, 0x00000092, 0x0000073e, 0x0000073d, 0x0000073d, 0x0000073d,
        0x0000073d, 0x0004002b, 0x0000003a, 0x0000073f, 0x42b00000, 0x0007002c, 0x00000092, 0x00000740,
        0x0000073f, 0x0000073f, 0x0000073f, 0x0000073f, 0x0003001d, 0x00000754, 0x00000092, 0x0003001e,
        0x00000755, 0x00000754, 0x00040020, 0x00000756, 0x0000000c, 0x00000755, 0x0004003b, 0x00000756,
        0x00000757, 0x0000000c, 0x0004002b, 0x00000006, 0x000008a2, 0x00000021, 0x0004002b, 0x00000006,
        0x000008a4, 0x00000041, 0x0004002b, 0x00000006, 0x000008a6, 0x00000061, 0x00050036, 0x00000002,
        0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x00000088, 0x00000089,
        0x00000007, 0x0004003b, 0x00000088, 0x0000008e, 0x00000007, 0x0004003b, 0x00000094, 0x00000095,
        0x00000007, 0x0004003b, 0x00000094, 0x0000009a, 0x00000007, 0x0004003b, 0x00000094, 0x000000db,
        0x00000007, 0x0004003b, 0x00000094, 0x00000493, 0x00000007, 0x00050041, 0x0000002b, 0x0000002c,
        0x00000029, 0x0000002a, 0x0004003d, 0x00000006, 0x0000002d, 0x0000002c, 0x00050041, 0x0000002b,
        0x00000030, 0x0000002f, 0x0000002a, 0x0004003d, 0x00000006, 0x00000031, 0x00000030, 0x00050084,
        0x00000006, 0x00000033, 0x00000031, 0x00000032, 0x00050041, 0x0000002b, 0x00000036, 0x0000002f,
        0x00000035, 0x0004003d, 0x00000006, 0x00000037, 0x00000036, 0x00050041, 0x0000003f, 0x00000040,
        0x0000003d, 0x0000003e, 0x0004003d, 0x00000006, 0x00000041, 0x00000040, 0x00050086, 0x00000006,
        0x00000042, 0x00000037, 0x00000041, 0x00050084, 0x00000006, 0x00000046, 0x00000037, 0x00000045,
        0x00050041, 0x0000003f, 0x0000004b, 0x0000003d, 0x0000004a, 0x0004003d, 0x00000006, 0x0000004c,
        0x0000004b, 0x000500c7, 0x00000006, 0x0000004d, 0x0000004c, 0x00000035, 0x000500ab, 0x00000047,
        0x0000004e, 0x0000004d, 0x0000002a, 0x000500c2, 0x00000006, 0x00000052, 0x0000002d, 0x00000051,
        0x000500c7, 0x00000006, 0x00000056, 0x0000002d, 0x00000055, 0x00050080, 0x00000006, 0x0000005a,
        0x00000046, 0x00000052, 0x00050084, 0x00000006, 0x0000005d, 0x00000052, 0x00000032, 0x00050041,
        0x0000003f, 0x00000060, 0x0000003d, 0x0000005f, 0x0004003d, 0x00000006, 0x00000061, 0x00000060,
        0x00050082, 0x00000006, 0x00000062, 0x00000061, 0x00000035, 0x00050041, 0x0000003f, 0x00000065,
        0x0000003d, 0x00000014, 0x0004003d, 0x00000006, 0x00000066, 0x00000065, 0x000500b0, 0x00000047,
        0x00000067, 0x00000033, 0x00000066, 0x000300f7, 0x0000006a, 0x00000000, 0x000400fa, 0x00000067,
        0x00000069, 0x00000077, 0x000200f8, 0x00000069, 0x00050041, 0x0000003f, 0x0000006c, 0x0000003d,
        0x0000006b, 0x0004003d, 0x00000006, 0x0000006d, 0x0000006c, 0x00050080, 0x00000006, 0x0000006f,
        0x00000033, 0x00000032, 0x0007000c, 0x00000006, 0x00000072, 0x00000001, 0x00000026, 0x0000006f,
        0x00000066, 0x00050080, 0x00000006, 0x00000073, 0x0000006d, 0x00000072, 0x0007000c, 0x00000006,
        0x00000076, 0x00000001, 0x00000026, 0x00000073, 0x00000061, 0x000200f9, 0x0000006a, 0x000200f8,
        0x00000077, 0x000200f9, 0x0000006a, 0x000200f8, 0x0000006a, 0x000700f5, 0x00000006, 0x0000086d,
        0x00000076, 0x00000069, 0x0000002a, 0x00000077, 0x00050041, 0x0000003f, 0x0000007c, 0x0000003d,
        0x0000007b, 0x0004003d, 0x00000006, 0x0000007d, 0x0000007c, 0x00050084, 0x00000006, 0x0000007e,
        0x00000042, 0x0000007d, 0x000200f9, 0x00000080, 0x000200f8, 0x00000080, 0x000700f5, 0x00000006,
        0x0000086e, 0x0000002a, 0x0000006a, 0x0000009f, 0x00000081, 0x000500b0, 0x00000047, 0x00000086,
        0x0000086e, 0x00000032, 0x000400f6, 0x00000082, 0x00000081, 0x00000000, 0x000400fa, 0x00000086,
        0x00000081, 0x00000082, 0x000200f8, 0x00000081, 0x00050041, 0x0000008c, 0x0000008d, 0x00000089,
        0x0000086e, 0x0003003e, 0x0000008d, 0x0000008b, 0x00050041, 0x0000008c, 0x00000091, 0x0000008e,
        0x0000086e, 0x0003003e, 0x00000091, 0x00000090, 0x00050041, 0x00000098, 0x00000099, 0x00000095,
        0x0000086e, 0x0003003e, 0x00000099, 0x00000097, 0x00050041, 0x00000098, 0x0000009c, 0x0000009a,
        0x0000086e, 0x0003003e, 0x0000009c, 0x00000097, 0x00050080, 0x00000006, 0x0000009f, 0x0000086e,
        0x0000009e, 0x000200f9, 0x00000080, 0x000200f8, 0x00000082, 0x000500c7, 0x00000006, 0x000000a2,
        0x0000002d, 0x00000035, 0x000500c2, 0x00000006, 0x000000a5, 0x0000002d, 0x00000035, 0x000500c7,
        0x00000006, 0x000000a9, 0x000000a5, 0x000000a8, 0x00050084, 0x00000006, 0x000000ab, 0x000000a9,
        0x000000aa, 0x000500c2, 0x00000006, 0x000000ae, 0x000000a5, 0x000000ad, 0x00050080, 0x00000006,
        0x000000af, 0x000000ab, 0x000000ae, 0x000500c7, 0x00000006, 0x000000b3, 0x0000002d, 0x000000b2,
        0x000500c2, 0x00000006, 0x000000b6, 0x0000002d, 0x00000032, 0x000500c7, 0x00000006, 0x000000ba,
        0x0000002d, 0x000000b9, 0x000500c2, 0x00000006, 0x000000bd, 0x0000002d, 0x000000a8, 0x000500c2,
        0x00000006, 0x000000c0, 0x00000056, 0x000000ad, 0x00050084, 0x00000006, 0x000000c3, 0x00000056,
        0x000000ad, 0x00050080, 0x00000006, 0x000000c6, 0x000000c3, 0x00000035, 0x00050084, 0x00000006,
        0x000000c9, 0x00000056, 0x00000051, 0x000200f9, 0x000000cb, 0x000200f8, 0x000000cb, 0x000700f5,
        0x00000006, 0x0000086f, 0x0000002a, 0x00000082, 0x000006f9, 0x000000ce, 0x000500b0, 0x00000047,
        0x000000d2, 0x0000086f, 0x0000086d, 0x000400f6, 0x000000cd, 0x000000ce, 0x00000002, 0x000400fa,
        0x000000d2, 0x000000cc, 0x000000cd, 0x000200f8, 0x000000cc, 0x000200f9, 0x000000d4, 0x000200f8,
        0x000000d4, 0x000700f5, 0x00000006, 0x00000877, 0x0000002a, 0x000000cc, 0x000000df, 0x000000d5,
        0x000500b0, 0x00000047, 0x000000da, 0x00000877, 0x00000032, 0x000400f6, 0x000000d6, 0x000000d5,
        0x00000000, 0x000400fa, 0x000000da, 0x000000d5, 0x000000d6, 0x000200f8, 0x000000d5, 0x00050041,
        0x00000098, 0x000000dd, 0x000000db, 0x00000877, 0x0003003e, 0x000000dd, 0x00000097, 0x00050080,
        0x00000006, 0x000000df, 0x00000877, 0x0000009e, 0x000200f9, 0x000000d4, 0x000200f8, 0x000000d6,
        0x000200f9, 0x000000e1, 0x000200f8, 0x000000e1, 0x000700f5, 0x00000006, 0x00000878, 0x0000002a,
        0x000000d6, 0x000003db, 0x000000e4, 0x000500b0, 0x00000047, 0x000000e7, 0x00000878, 0x00000051,
        0x000400f6, 0x000000e3, 0x000000e4, 0x00000002, 0x000400fa, 0x000000e7, 0x000000e2, 0x000000e3,
        0x000200f8, 0x000000e2, 0x00050080, 0x00000006, 0x000000f4, 0x0000086f, 0x000000b3, 0x0007000c,
        0x00000006, 0x000000f6, 0x00000001, 0x00000026, 0x000000f4, 0x00000062, 0x00050080, 0x00000006,
        0x000000f7, 0x0000007e, 0x000000f6, 0x00050084, 0x00000006, 0x000000f8, 0x000000f7, 0x00000051,
        0x00050080, 0x00000006, 0x000000fb, 0x00000878, 0x000000b6, 0x00050080, 0x00000006, 0x000000fc,
        0x000000f8, 0x000000fb, 0x00060041, 0x000000fd, 0x000000fe, 0x000000f0, 0x00000014, 0x000000fc,
        0x0004003d, 0x00000008, 0x000000ff, 0x000000fe, 0x00050041, 0x00000100, 0x00000101, 0x000000eb,
        0x0000002d, 0x0003003e, 0x00000101, 0x000000ff, 0x00050080, 0x00000006, 0x00000106, 0x0000086f,
        0x000000a5, 0x0007000c, 0x00000006, 0x00000108, 0x00000001, 0x00000026, 0x00000106, 0x00000062,
        0x00050080, 0x00000006, 0x00000109, 0x0000007e, 0x00000108, 0x00050084, 0x00000006, 0x0000010a,
        0x00000109, 0x00000045, 0x00050084, 0x00000006, 0x00000112, 0x000000a2, 0x00000111, 0x00050080,
        0x00000006, 0x00000115, 0x00000112, 0x000000af, 0x00050084, 0x00000006, 0x0000011d, 0x00000878,
        0x000000ad, 0x00050080, 0x00000006, 0x0000011e, 0x0000010a, 0x0000011d, 0x00050080, 0x00000006,
        0x00000120, 0x0000011e, 0x000000a2, 0x00060041, 0x00000121, 0x00000122, 0x00000119, 0x00000014,
        0x00000120, 0x0004003d, 0x0000010b, 0x00000123, 0x00000122, 0x000500c6, 0x0000010b, 0x00000126,
        0x00000123, 0x00000125, 0x00050041, 0x00000127, 0x00000128, 0x0000010f, 0x00000115, 0x0003003e,
        0x00000128, 0x00000126, 0x00050080, 0x00000006, 0x0000012b, 0x000000e8, 0x00000112, 0x00050080,
        0x00000006, 0x0000012d, 0x0000012b, 0x000000af, 0x00050080, 0x00000006, 0x00000130, 0x00000878,
        0x00000035, 0x00050084, 0x00000006, 0x00000131, 0x00000130, 0x000000ad, 0x00050080, 0x00000006,
        0x00000132, 0x0000010a, 0x00000131, 0x00050080, 0x00000006, 0x00000134, 0x00000132, 0x000000a2,
        0x00060041, 0x00000121, 0x00000135, 0x00000119, 0x00000014, 0x00000134, 0x0004003d, 0x0000010b,
        0x00000136, 0x00000135, 0x000500c6, 0x0000010b, 0x00000137, 0x00000136, 0x00000125, 0x00050041,
        0x00000127, 0x00000138, 0x0000010f, 0x0000012d, 0x0003003e, 0x00000138, 0x00000137, 0x000400e0,
        0x000000ad, 0x000000ad, 0x00000139, 0x000200f9, 0x0000013b, 0x000200f8, 0x0000013b, 0x000700f5,
        0x00000006, 0x0000088f, 0x0000002a, 0x000000e2, 0x000003d9, 0x0000013e, 0x000500b0, 0x00000047,
        0x00000141, 0x0000088f, 0x000000ad, 0x000400f6, 0x0000013d, 0x0000013e, 0x00000002, 0x000400fa,
        0x00000141, 0x0000013c, 0x0000013d, 0x000200f8, 0x0000013c, 0x00050080, 0x00000006, 0x00000145,
        0x00000878, 0x0000088f, 0x00050084, 0x00000006, 0x00000148, 0x0000088f, 0x00000111, 0x00050080,
        0x00000006, 0x0000014a, 0x00000148, 0x000000c9, 0x00050084, 0x00000006, 0x0000014d, 0x0000088f,
        0x000000e8, 0x00050041, 0x00000100, 0x00000151, 0x000000eb, 0x0000014a, 0x0004003d, 0x00000008,
        0x00000152, 0x00000151, 0x00040073, 0x0000003a, 0x00000153, 0x00000152, 0x00050080, 0x00000006,
        0x00000155, 0x0000014a, 0x00000035, 0x00050041, 0x00000100, 0x00000156, 0x000000eb, 0x00000155,
        0x0004003d, 0x00000008, 0x00000157, 0x00000156, 0x00040073, 0x0000003a, 0x00000158, 0x00000157,
        0x00050080, 0x00000006, 0x0000015a, 0x0000014a, 0x000000ad, 0x00050041, 0x00000100, 0x0000015b,
        0x000000eb, 0x0000015a, 0x0004003d, 0x00000008, 0x0000015c, 0x0000015b, 0x00040073, 0x0000003a,
        0x0000015d, 0x0000015c, 0x00050080, 0x00000006, 0x0000015f, 0x0000014a, 0x000000a8, 0x00050041,
        0x00000100, 0x00000160, 0x000000eb, 0x0000015f, 0x0004003d, 0x00000008, 0x00000161, 0x00000160,
        0x00040073, 0x0000003a, 0x00000162, 0x00000161, 0x00070050, 0x00000092, 0x00000163, 0x00000153,
        0x00000158, 0x0000015d, 0x00000162, 0x00050080, 0x00000006, 0x00000169, 0x0000014d, 0x00000056,
        0x00050041, 0x00000127, 0x0000016a, 0x0000010f, 0x00000169, 0x0004003d, 0x0000010b, 0x0000016b,
        0x0000016a, 0x00050080, 0x00000006, 0x0000016e, 0x0000014d, 0x00000111, 0x00050080, 0x00000006,
        0x00000170, 0x0000016e, 0x00000056, 0x00050041, 0x00000127, 0x00000171, 0x0000010f, 0x00000170,
        0x0004003d, 0x0000010b, 0x00000172, 0x00000171, 0x00050080, 0x00000006, 0x00000175, 0x0000014d,
        0x000000aa, 0x00050080, 0x00000006, 0x00000177, 0x00000175, 0x00000056, 0x00050041, 0x00000127,
        0x00000178, 0x0000010f, 0x00000177, 0x0004003d, 0x0000010b, 0x00000179, 0x00000178, 0x00050080,
        0x00000006, 0x0000017d, 0x0000014d, 0x0000017c, 0x00050080, 0x00000006, 0x0000017f, 0x0000017d,
        0x00000056, 0x00050041, 0x00000127, 0x00000180, 0x0000010f, 0x0000017f, 0x0004003d, 0x0000010b,
        0x00000181, 0x00000180, 0x00050080, 0x00000006, 0x00000185, 0x0000014d, 0x00000184, 0x00050080,
        0x00000006, 0x00000187, 0x00000185, 0x00000056, 0x00050041, 0x00000127, 0x00000188, 0x0000010f,
        0x00000187, 0x0004003d, 0x0000010b, 0x00000189, 0x00000188, 0x00050080, 0x00000006, 0x0000018d,
        0x0000014d, 0x0000018c, 0x00050080, 0x00000006, 0x0000018f, 0x0000018d, 0x00000056, 0x00050041,
        0x00000127, 0x00000190, 0x0000010f, 0x0000018f, 0x0004003d, 0x0000010b, 0x00000191, 0x00000190,
        0x00050080, 0x00000006, 0x00000195, 0x0000014d, 0x00000194, 0x00050080, 0x00000006, 0x00000197,
        0x00000195, 0x00000056, 0x00050041, 0x00000127, 0x00000198, 0x0000010f, 0x00000197, 0x0004003d,
        0x0000010b, 0x00000199, 0x00000198, 0x00050080, 0x00000006, 0x0000019d, 0x0000014d, 0x0000019c,
        0x00050080, 0x00000006, 0x0000019f, 0x0000019d, 0x00000056, 0x00050041, 0x00000127, 0x000001a0,
        0x0000010f, 0x0000019f, 0x0004003d, 0x0000010b, 0x000001a1, 0x000001a0, 0x000200f9, 0x000001a3,
        0x000200f8, 0x000001a3, 0x000700f5, 0x00000006, 0x00000891, 0x0000002a, 0x0000013c, 0x000003d7,
        0x000001a4, 0x000500b0, 0x00000047, 0x000001a9, 0x00000891, 0x00000032, 0x000400f6, 0x000001a5,
        0x000001a4, 0x00000000, 0x000400fa, 0x000001a9, 0x000001a4, 0x000001a5, 0x000200f8, 0x000001a4,
        0x00050080, 0x00000006, 0x000001ad, 0x00000033, 0x00000891, 0x00050082, 0x00000006, 0x000001b0,
        0x00000066, 0x00000035, 0x0007000c, 0x00000006, 0x000001b1, 0x00000001, 0x00000026, 0x000001ad,
        0x000001b0, 0x00050041, 0x0000003f, 0x000001b4, 0x0000003d, 0x0000009e, 0x0004003d, 0x00000006,
        0x000001b5, 0x000001b4, 0x00050084, 0x00000006, 0x000001b6, 0x000001b1, 0x000001b5, 0x00050080,
        0x00000006, 0x000001b8, 0x000001b6, 0x0000005a, 0x00050084, 0x00000006, 0x000001ba, 0x000001b8,
        0x000001b9, 0x00050084, 0x00000006, 0x000001bd, 0x00000145, 0x000001bc, 0x00050080, 0x00000006,
        0x000001be, 0x000001ba, 0x000001bd, 0x00060041, 0x00000121, 0x000001c6, 0x000001c3, 0x00000014,
        0x000001be, 0x0004003d, 0x0000010b, 0x000001c7, 0x000001c6, 0x00050080, 0x00000006, 0x000001ca,
        0x000001be, 0x00000035, 0x00060041, 0x00000121, 0x000001cb, 0x000001c3, 0x00000014, 0x000001ca,
        0x0004003d, 0x0000010b, 0x000001cc, 0x000001cb, 0x00050080, 0x00000006, 0x000001cf, 0x000001be,
        0x000000ad, 0x00060041, 0x00000121, 0x000001d0, 0x000001c3, 0x00000014, 0x000001cf, 0x0004003d,
        0x0000010b, 0x000001d1, 0x000001d0, 0x00050080, 0x00000006, 0x000001d4, 0x000001be, 0x000000a8,
        0x00060041, 0x00000121, 0x000001d5, 0x000001c3, 0x00000014, 0x000001d4, 0x0004003d, 0x0000010b,
        0x000001d6, 0x000001d5, 0x00050080, 0x00000006, 0x000001d9, 0x000001be, 0x00000051, 0x00060041,
        0x00000121, 0x000001da, 0x000001c3, 0x00000014, 0x000001d9, 0x0004003d, 0x0000010b, 0x000001db,
        0x000001da, 0x00050051, 0x00000006, 0x000001de, 0x000001db, 0x00000000, 0x0004007c, 0x0000003a,
        0x000001df, 0x000001de, 0x00050051, 0x00000006, 0x000001e2, 0x000001db, 0x00000001, 0x0004007c,
        0x0000000e, 0x000001e3, 0x000001e2, 0x00050051, 0x00000006, 0x000001e6, 0x000001db, 0x00000002,
        0x0004007c, 0x0000000e, 0x000001e7, 0x000001e6, 0x00050051, 0x00000006, 0x000001f1, 0x000001c7,
        0x00000000, 0x0004007c, 0x0000000e, 0x000001f2, 0x000001f1, 0x00050051, 0x00000006, 0x000001f4,
        0x0000016b, 0x00000000, 0x00071167, 0x0000000e, 0x000001f6, 0x000001f2, 0x000001f4, 0x000001e3,
        0x00000000, 0x00050051, 0x00000006, 0x000001f8, 0x000001c7, 0x00000001, 0x0004007c, 0x0000000e,
        0x000001f9, 0x000001f8, 0x00050051, 0x00000006, 0x000001fb, 0x0000016b, 0x00000001, 0x00071167,
        0x0000000e, 0x000001fd, 0x000001f9, 0x000001fb, 0x000001f6, 0x00000000, 0x00050051, 0x00000006,
        0x000001ff, 0x000001c7, 0x00000002, 0x0004007c, 0x0000000e, 0x00000200, 0x000001ff, 0x00050051,
        0x00000006, 0x00000202, 0x0000016b, 0x00000002, 0x00071167, 0x0000000e, 0x00000204, 0x00000200,
        0x00000202, 0x000001fd, 0x00000000, 0x00050051, 0x00000006, 0x00000206, 0x000001c7, 0x00000003,
        0x0004007c, 0x0000000e, 0x00000207, 0x00000206, 0x00050051, 0x00000006, 0x00000209, 0x0000016b,
        0x00000003, 0x00071167, 0x0000000e, 0x0000020b, 0x00000207, 0x00000209, 0x00000204, 0x00000000,
        0x00050051, 0x00000006, 0x0000020d, 0x000001cc, 0x00000000, 0x0004007c, 0x0000000e, 0x0000020e,
        0x0000020d, 0x00050051, 0x00000006, 0x00000210, 0x00000172, 0x00000000, 0x00071167, 0x0000000e,
        0x00000212, 0x0000020e, 0x00000210, 0x0000020b, 0x00000000, 0x00050051, 0x00000006, 0x00000214,
        0x000001cc, 0x00000001, 0x0004007c, 0x0000000e, 0x00000215, 0x00000214, 0x00050051, 0x00000006,
        0x00000217, 0x00000172, 0x00000001, 0x00071167, 0x0000000e, 0x00000219, 0x00000215, 0x00000217,
        0x00000212, 0x00000000, 0x00050051, 0x00000006, 0x0000021b, 0x000001cc, 0x00000002, 0x0004007c,
        0x0000000e, 0x0000021c, 0x0000021b, 0x00050051, 0x00000006, 0x0000021e, 0x00000172, 0x00000002,
        0x00071167, 0x0000000e, 0x00000220, 0x0000021c, 0x0000021e, 0x00000219, 0x00000000, 0x00050051,
        0x00000006, 0x00000222, 0x000001cc, 0x00000003, 0x0004007c, 0x0000000e, 0x00000223, 0x00000222,
        0x00050051, 0x00000006, 0x00000225, 0x00000172, 0x00000003, 0x00071167, 0x0000000e, 0x00000227,
        0x00000223, 0x00000225, 0x00000220, 0x00000000, 0x00050051, 0x00000006, 0x0000022c, 0x00000179,
        0x00000000, 0x00071167, 0x0000000e, 0x0000022e, 0x000001f2, 0x0000022c, 0x000001e3, 0x00000000,
        0x00050051, 0x00000006, 0x00000233, 0x00000179, 0x00000001, 0x00071167, 0x0000000e, 0x00000235,
        0x000001f9, 0x00000233, 0x0000022e, 0x00000000, 0x00050051, 0x00000006, 0x0000023a, 0x00000179,
        0x00000002, 0x00071167, 0x0000000e, 0x0000023c, 0x00000200, 0x0000023a, 0x00000235, 0x00000000,
        0x00050051, 0x00000006, 0x00000241, 0x00000179, 0x00000003, 0x00071167, 0x0000000e, 0x00000243,
        0x00000207, 0x00000241, 0x0000023c, 0x00000000, 0x00050051, 0x00000006, 0x00000248, 0x00000181,
        0x00000000, 0x00071167, 0x0000000e, 0x0000024a, 0x0000020e, 0x00000248, 0x00000243, 0x00000000,
        0x00050051, 0x00000006, 0x0000024f, 0x00000181, 0x00000001, 0x00071167, 0x0000000e, 0x00000251,
        0x00000215, 0x0000024f, 0x0000024a, 0x00000000, 0x00050051, 0x00000006, 0x00000256, 0x00000181,
        0x00000002, 0x00071167, 0x0000000e, 0x00000258, 0x0000021c, 0x00000256, 0x00000251, 0x00000000,
        0x00050051, 0x00000006, 0x0000025d, 0x00000181, 0x00000003, 0x00071167, 0x0000000e, 0x0000025f,
        0x00000223, 0x0000025d, 0x00000258, 0x00000000, 0x00050051, 0x00000006, 0x00000264, 0x00000189,
        0x00000000, 0x00071167, 0x0000000e, 0x00000266, 0x000001f2, 0x00000264, 0x000001e3, 0x00000000,
        0x00050051, 0x00000006, 0x0000026b, 0x00000189, 0x00000001, 0x00071167, 0x0000000e, 0x0000026d,
        0x000001f9, 0x0000026b, 0x00000266, 0x00000000, 0x00050051, 0x00000006, 0x00000272, 0x00000189,
        0x00000002, 0x00071167, 0x0000000e, 0x00000274, 0x00000200, 0x00000272, 0x0000026d, 0x00000000,
        0x00050051, 0x00000006, 0x00000279, 0x00000189, 0x00000003, 0x00071167, 0x0000000e, 0x0000027b,
        0x00000207, 0x00000279, 0x00000274, 0x00000000, 0x00050051, 0x00000006, 0x00000280, 0x00000191,
        0x00000000, 0x00071167, 0x0000000e, 0x00000282, 0x0000020e, 0x00000280, 0x0000027b, 0x00000000,
        0x00050051, 0x00000006, 0x00000287, 0x00000191, 0x00000001, 0x00071167, 0x0000000e, 0x00000289,
        0x00000215, 0x00000287, 0x00000282, 0x00000000, 0x00050051, 0x00000006, 0x0000028e, 0x00000191,
        0x00000002, 0x00071167, 0x0000000e, 0x00000290, 0x0000021c, 0x0000028e, 0x00000289, 0x00000000,
        0x00050051, 0x00000006, 0x00000295, 0x00000191, 0x00000003, 0x00071167, 0x0000000e, 0x00000297,
        0x00000223, 0x00000295, 0x00000290, 0x00000000, 0x00050051, 0x00000006, 0x0000029c, 0x00000199,
        0x00000000, 0x00071167, 0x0000000e, 0x0000029e, 0x000001f2, 0x0000029c, 0x000001e3, 0x00000000,
        0x00050051, 0x00000006, 0x000002a3, 0x00000199, 0x00000001, 0x00071167, 0x0000000e, 0x000002a5,
        0x000001f9, 0x000002a3, 0x0000029e, 0x00000000, 0x00050051, 0x00000006, 0x000002aa, 0x00000199,
        0x00000002, 0x00071167, 0x0000000e, 0x000002ac, 0x00000200, 0x000002aa, 0x000002a5, 0x00000000,
        0x00050051, 0x00000006, 0x000002b1, 0x00000199, 0x00000003, 0x00071167, 0x0000000e, 0x000002b3,
        0x00000207, 0x000002b1, 0x000002ac, 0x00000000, 0x00050051, 0x00000006, 0x000002b8, 0x000001a1,
        0x00000000, 0x00071167, 0x0000000e, 0x000002ba, 0x0000020e, 0x000002b8, 0x000002b3, 0x00000000,
        0x00050051, 0x00000006, 0x000002bf, 0x000001a1, 0x00000001, 0x00071167, 0x0000000e, 0x000002c1,
        0x00000215, 0x000002bf, 0x000002ba, 0x00000000, 0x00050051, 0x00000006, 0x000002c6, 0x000001a1,
        0x00000002, 0x00071167, 0x0000000e, 0x000002c8, 0x0000021c, 0x000002c6, 0x000002c1, 0x00000000,
        0x00050051, 0x00000006, 0x000002cd, 0x000001a1, 0x00000003, 0x00071167, 0x0000000e, 0x000002cf,
        0x00000223, 0x000002cd, 0x000002c8, 0x00000000, 0x00050051, 0x00000006, 0x000002d9, 0x000001d1,
        0x00000000, 0x0004007c, 0x0000000e, 0x000002da, 0x000002d9, 0x00071167, 0x0000000e, 0x000002de,
        0x000002da, 0x000001f4, 0x000001e7, 0x00000000, 0x00050051, 0x00000006, 0x000002e0, 0x000001d1,
        0x00000001, 0x0004007c, 0x0000000e, 0x000002e1, 0x000002e0, 0x00071167, 0x0000000e, 0x000002e5,
        0x000002e1, 0x000001fb, 0x000002de, 0x00000000, 0x00050051, 0x00000006, 0x000002e7, 0x000001d1,
        0x00000002, 0x0004007c, 0x0000000e, 0x000002e8, 0x000002e7, 0x00071167, 0x0000000e, 0x000002ec,
        0x000002e8, 0x00000202, 0x000002e5, 0x00000000, 0x00050051, 0x00000006, 0x000002ee, 0x000001d1,
        0x00000003, 0x0004007c, 0x0000000e, 0x000002ef, 0x000002ee, 0x00071167, 0x0000000e, 0x000002f3,
        0x000002ef, 0x00000209, 0x000002ec, 0x00000000, 0x00050051, 0x00000006, 0x000002f5, 0x000001d6,
        0x00000000, 0x0004007c, 0x0000000e, 0x000002f6, 0x000002f5, 0x00071167, 0x0000000e, 0x000002fa,
        0x000002f6, 0x00000210, 0x000002f3, 0x00000000, 0x00050051, 0x00000006, 0x000002fc, 0x000001d6,
        0x00000001, 0x0004007c, 0x0000000e, 0x000002fd, 0x000002fc, 0x00071167, 0x0000000e, 0x00000301,
        0x000002fd, 0x00000217, 0x000002fa, 0x00000000, 0x00050051, 0x00000006, 0x00000303, 0x000001d6,
        0x00000002, 0x0004007c, 0x0000000e, 0x00000304, 0x00000303, 0x00071167, 0x0000000e, 0x00000308,
        0x00000304, 0x0000021e, 0x00000301, 0x00000000, 0x00050051, 0x00000006, 0x0000030a, 0x000001d6,
        0x00000003, 0x0004007c, 0x0000000e, 0x0000030b, 0x0000030a, 0x00071167, 0x0000000e, 0x0000030f,
        0x0000030b, 0x00000225, 0x00000308, 0x00000000, 0x00071167, 0x0000000e, 0x00000316, 0x000002da,
        0x0000022c, 0x000001e7, 0x00000000, 0x00071167, 0x0000000e, 0x0000031d, 0x000002e1, 0x00000233,
        0x00000316, 0x00000000, 0x00071167, 0x0000000e, 0x00000324, 0x000002e8, 0x0000023a, 0x0000031d,
        0x00000000, 0x00071167, 0x0000000e, 0x0000032b, 0x000002ef, 0x00000241, 0x00000324, 0x00000000,
        0x00071167, 0x0000000e, 0x00000332, 0x000002f6, 0x00000248, 0x0000032b, 0x00000000, 0x00071167,
        0x0000000e, 0x00000339, 0x000002fd, 0x0000024f, 0x00000332, 0x00000000, 0x00071167, 0x0000000e,
        0x00000340, 0x00000304, 0x00000256, 0x00000339, 0x00000000, 0x00071167, 0x0000000e, 0x00000347,
        0x0000030b, 0x0000025d, 0x00000340, 0x00000000, 0x00071167, 0x0000000e, 0x0000034e, 0x000002da,
        0x00000264, 0x000001e7, 0x00000000, 0x00071167, 0x0000000e, 0x00000355, 0x000002e1, 0x0000026b,
        0x0000034e, 0x00000000, 0x00071167, 0x0000000e, 0x0000035c, 0x000002e8, 0x00000272, 0x00000355,
        0x00000000, 0x00071167, 0x0000000e, 0x00000363, 0x000002ef, 0x00000279, 0x0000035c, 0x00000000,
        0x00071167, 0x0000000e, 0x0000036a, 0x000002f6, 0x00000280, 0x00000363, 0x00000000, 0x00071167,
        0x0000000e, 0x00000371, 0x000002fd, 0x00000287, 0x0000036a, 0x00000000, 0x00071167, 0x0000000e,
        0x00000378, 0x00000304, 0x0000028e, 0x00000371, 0x00000000, 0x00071167, 0x0000000e, 0x0000037f,
        0x0000030b, 0x00000295, 0x00000378, 0x00000000, 0x00071167, 0x0000000e, 0x00000386, 0x000002da,
        0x0000029c, 0x000001e7, 0x00000000, 0x00071167, 0x0000000e, 0x0000038d, 0x000002e1, 0x000002a3,
        0x00000386, 0x00000000, 0x00071167, 0x0000000e, 0x00000394, 0x000002e8, 0x000002aa, 0x0000038d,
        0x00000000, 0x00071167, 0x0000000e, 0x0000039b, 0x000002ef, 0x000002b1, 0x00000394, 0x00000000,
        0x00071167, 0x0000000e, 0x000003a2, 0x000002f6, 0x000002b8, 0x0000039b, 0x00000000, 0x00071167,
        0x0000000e, 0x000003a9, 0x000002fd, 0x000002bf, 0x000003a2, 0x00000000, 0x00071167, 0x0000000e,
        0x000003b0, 0x00000304, 0x000002c6, 0x000003a9, 0x00000000, 0x00071167, 0x0000000e, 0x000003b7,
        0x0000030b, 0x000002cd, 0x000003b0, 0x00000000, 0x0004006f, 0x0000003a, 0x000003ba, 0x00000227,
        0x0004006f, 0x0000003a, 0x000003bc, 0x0000025f, 0x0004006f, 0x0000003a, 0x000003be, 0x00000297,
        0x0004006f, 0x0000003a, 0x000003c0, 0x000002cf, 0x00070050, 0x00000092, 0x000003c1, 0x000003ba,
        0x000003bc, 0x000003be, 0x000003c0, 0x0004006f, 0x0000003a, 0x000003c3, 0x0000030f, 0x0004006f,
        0x0000003a, 0x000003c5, 0x00000347, 0x0004006f, 0x0000003a, 0x000003c7, 0x0000037f, 0x0004006f,
        0x0000003a, 0x000003c9, 0x000003b7, 0x00070050, 0x00000092, 0x000003ca, 0x000003c3, 0x000003c5,
        0x000003c7, 0x000003c9, 0x0005008e, 0x00000092, 0x000003cc, 0x000003ca, 0x000003cb, 0x00050081,
        0x00000092, 0x000003cd, 0x000003c1, 0x000003cc, 0x0005008e, 0x00000092, 0x000003d0, 0x00000163,
        0x000001df, 0x00050085, 0x00000092, 0x000003d1, 0x000003cd, 0x000003d0, 0x00050041, 0x00000098,
        0x000003d2, 0x000000db, 0x00000891, 0x0004003d, 0x00000092, 0x000003d3, 0x000003d2, 0x00050081,
        0x00000092, 0x000003d4, 0x000003d3, 0x000003d1, 0x0003003e, 0x000003d2, 0x000003d4, 0x00050080,
        0x00000006, 0x000003d7, 0x00000891, 0x0000009e, 0x000200f9, 0x000001a3, 0x000200f8, 0x000001a5,
        0x000200f9, 0x0000013e, 0x000200f8, 0x0000013e, 0x00050080, 0x00000006, 0x000003d9, 0x0000088f,
        0x0000009e, 0x000200f9, 0x0000013b, 0x000200f8, 0x0000013d, 0x000400e0, 0x000000ad, 0x000000ad,
        0x00000139, 0x000200f9, 0x000000e4, 0x000200f8, 0x000000e4, 0x00050080, 0x00000006, 0x000003db,
        0x00000878, 0x000000ad, 0x000200f9, 0x000000e1, 0x000200f8, 0x000000e3, 0x00050080, 0x00000006,
        0x000003df, 0x0000086f, 0x000000c9, 0x000200f9, 0x000003e1, 0x000200f8, 0x000003e1, 0x000700f5,
        0x00000006, 0x0000087b, 0x0000002a, 0x000000e3, 0x00000498, 0x000003e4, 0x000500b0, 0x00000047,
        0x000003e7, 0x0000087b, 0x00000032, 0x000400f6, 0x000003e3, 0x000003e4, 0x00000000, 0x000400fa,
        0x000003e7, 0x000003e2, 0x000003e3, 0x000200f8, 0x000003e2, 0x00050080, 0x00000006, 0x000003eb,
        0x00000033, 0x0000087b, 0x000500b0, 0x00000047, 0x000003f0, 0x000003eb, 0x00000066, 0x00050041,
        0x0000003f, 0x000003f2, 0x0000003d, 0x0000006b, 0x0004003d, 0x00000006, 0x000003f3, 0x000003f2,
        0x00050080, 0x00000006, 0x000003f5, 0x000003f3, 0x000003eb, 0x0007000c, 0x00000006, 0x000003f7,
        0x00000001, 0x00000026, 0x000003f5, 0x00000062, 0x000300f7, 0x000003fd, 0x00000000, 0x000400fa,
        0x000003f0, 0x000003fc, 0x000003fd, 0x000200f8, 0x000003fc, 0x000500b2, 0x00000047, 0x00000401,
        0x000003df, 0x000003f7, 0x000200f9, 0x000003fd, 0x000200f8, 0x000003fd, 0x000700f5, 0x00000047,
        0x00000402, 0x000003f0, 0x000003e2, 0x00000401, 0x000003fc, 0x000300f7, 0x00000405, 0x00000000,
        0x000400fa, 0x000003f0, 0x00000404, 0x00000405, 0x000200f8, 0x00000404, 0x00050080, 0x00000006,
        0x00000407, 0x000003df, 0x00000035, 0x000500b2, 0x00000047, 0x00000409, 0x00000407, 0x000003f7,
        0x000200f9, 0x00000405, 0x000200f8, 0x00000405, 0x000700f5, 0x00000047, 0x0000040a, 0x000003f0,
        0x000003fd, 0x00000409, 0x00000404, 0x000300f7, 0x0000040d, 0x00000000, 0x000400fa, 0x000003f0,
        0x0000040c, 0x0000040d, 0x000200f8, 0x0000040c, 0x00050080, 0x00000006, 0x0000040f, 0x000003df,
        0x000000ad, 0x000500b2, 0x00000047, 0x00000411, 0x0000040f, 0x000003f7, 0x000200f9, 0x0000040d,
        0x000200f8, 0x0000040d, 0x000700f5, 0x00000047, 0x00000412, 0x000003f0, 0x00000405, 0x00000411,
        0x0000040c, 0x000300f7, 0x00000415, 0x00000000, 0x000400fa, 0x000003f0, 0x00000414, 0x00000415,
        0x000200f8, 0x00000414, 0x00050080, 0x00000006, 0x00000417, 0x000003df, 0x000000a8, 0x000500b2,
        0x00000047, 0x00000419, 0x00000417, 0x000003f7, 0x000200f9, 0x00000415, 0x000200f8, 0x00000415,
        0x000700f5, 0x00000047, 0x0000041a, 0x000003f0, 0x0000040d, 0x00000419, 0x00000414, 0x00070050,
        0x000003f8, 0x0000041b, 0x00000402, 0x0000040a, 0x00000412, 0x0000041a, 0x00050041, 0x00000098,
        0x0000041f, 0x000000db, 0x0000087b, 0x0004003d, 0x00000092, 0x00000420, 0x0000041f, 0x000600a9,
        0x00000092, 0x00000422, 0x0000041b, 0x00000420, 0x0000041d, 0x00050051, 0x0000003a, 0x00000425,
        0x00000422, 0x00000000, 0x00050051, 0x0000003a, 0x00000427, 0x00000422, 0x00000001, 0x0007000c,
        0x0000003a, 0x00000428, 0x00000001, 0x00000028, 0x00000425, 0x00000427, 0x00050051, 0x0000003a,
        0x0000042a, 0x00000422, 0x00000002, 0x00050051, 0x0000003a, 0x0000042c, 0x00000422, 0x00000003,
        0x0007000c, 0x0000003a, 0x0000042d, 0x00000001, 0x00000028, 0x0000042a, 0x0000042c, 0x0007000c,
        0x0000003a, 0x0000042e, 0x00000001, 0x00000028, 0x00000428, 0x0000042d, 0x0006015a, 0x0000003a,
        0x00000431, 0x000000a8, 0x0000042e, 0x00000035, 0x0007000c, 0x0000003a, 0x00000432, 0x00000001,
        0x00000028, 0x0000042e, 0x00000431, 0x0006015a, 0x0000003a, 0x00000435, 0x000000a8, 0x00000432,
        0x000000ad, 0x0007000c, 0x0000003a, 0x00000436, 0x00000001, 0x00000028, 0x00000432, 0x00000435,
        0x0006015a, 0x0000003a, 0x00000439, 0x000000a8, 0x00000436, 0x00000051, 0x0007000c, 0x0000003a,
        0x0000043a, 0x00000001, 0x00000028, 0x00000436, 0x00000439, 0x0006015a, 0x0000003a, 0x0000043d,
        0x000000a8, 0x0000043a, 0x00000045, 0x0007000c, 0x0000003a, 0x0000043e, 0x00000001, 0x00000028,
        0x0000043a, 0x0000043d, 0x00050041, 0x0000008c, 0x00000441, 0x00000089, 0x0000087b, 0x0004003d,
        0x0000003a, 0x00000442, 0x00000441, 0x0007000c, 0x0000003a, 0x00000446, 0x00000001, 0x00000028,
        0x00000442, 0x0000043e, 0x000500ba, 0x00000047, 0x0000044a, 0x00000442, 0x00000449, 0x000500ba,
        0x00000047, 0x0000044c, 0x00000446, 0x00000449, 0x000500a7, 0x00000047, 0x0000044d, 0x0000044a,
        0x0000044c, 0x000300f7, 0x00000450, 0x00000000, 0x000400fa, 0x0000044d, 0x0000044f, 0x00000455,
        0x000200f8, 0x0000044f, 0x00050083, 0x0000003a, 0x00000453, 0x00000442, 0x00000446, 0x0006000c,
        0x0000003a, 0x00000454, 0x00000001, 0x0000001b, 0x00000453, 0x000200f9, 0x00000450, 0x000200f8,
        0x00000455, 0x000200f9, 0x00000450, 0x000200f8, 0x00000450, 0x000700f5, 0x0000003a, 0x0000088d,
        0x00000454, 0x0000044f, 0x00000090, 0x00000455, 0x00070050, 0x00000092, 0x0000045a, 0x00000446,
        0x00000446, 0x00000446, 0x00000446, 0x00050083, 0x00000092, 0x0000045b, 0x00000422, 0x0000045a,
        0x0006000c, 0x00000092, 0x0000045c, 0x00000001, 0x0000001b, 0x0000045b, 0x000600a9, 0x00000092,
        0x0000045e, 0x0000041b, 0x0000045c, 0x00000097, 0x00050051, 0x0000003a, 0x00000461, 0x0000045e,
        0x00000000, 0x00050051, 0x0000003a, 0x00000463, 0x0000045e, 0x00000001, 0x00050081, 0x0000003a,
        0x00000464, 0x00000461, 0x00000463, 0x00050051, 0x0000003a, 0x00000466, 0x0000045e, 0x00000002,
        0x00050081, 0x0000003a, 0x00000467, 0x00000464, 0x00000466, 0x00050051, 0x0000003a, 0x00000469,
        0x0000045e, 0x00000003, 0x00050081, 0x0000003a, 0x0000046a, 0x00000467, 0x00000469, 0x0006015a,
        0x0000003a, 0x0000046c, 0x000000a8, 0x0000046a, 0x00000035, 0x00050081, 0x0000003a, 0x0000046e,
        0x0000046a, 0x0000046c, 0x0006015a, 0x0000003a, 0x00000470, 0x000000a8, 0x0000046e, 0x000000ad,
        0x00050081, 0x0000003a, 0x00000472, 0x0000046e, 0x00000470, 0x0006015a, 0x0000003a, 0x00000474,
        0x000000a8, 0x00000472, 0x00000051, 0x00050081, 0x0000003a, 0x00000476, 0x00000472, 0x00000474,
        0x0006015a, 0x0000003a, 0x00000478, 0x000000a8, 0x00000476, 0x00000045, 0x00050081, 0x0000003a,
        0x0000047a, 0x00000476, 0x00000478, 0x0003003e, 0x00000441, 0x00000446, 0x00050041, 0x0000008c,
        0x00000480, 0x0000008e, 0x0000087b, 0x0004003d, 0x0000003a, 0x00000481, 0x00000480, 0x00050085,
        0x0000003a, 0x00000483, 0x00000481, 0x0000088d, 0x00050081, 0x0000003a, 0x00000485, 0x00000483,
        0x0000047a, 0x0003003e, 0x00000480, 0x00000485, 0x00050041, 0x00000098, 0x00000489, 0x00000095,
        0x0000087b, 0x0004003d, 0x00000092, 0x0000048a, 0x00000489, 0x0005008e, 0x00000092, 0x0000048b,
        0x0000048a, 0x0000088d, 0x0003003e, 0x00000489, 0x0000048b, 0x00050041, 0x00000098, 0x0000048f,
        0x0000009a, 0x0000087b, 0x0004003d, 0x00000092, 0x00000490, 0x0000048f, 0x0005008e, 0x00000092,
        0x00000491, 0x00000490, 0x0000088d, 0x0003003e, 0x0000048f, 0x00000491, 0x00050041, 0x00000098,
        0x00000496, 0x00000493, 0x0000087b, 0x0003003e, 0x00000496, 0x0000045e, 0x000200f9, 0x000003e4,
        0x000200f8, 0x000003e4, 0x00050080, 0x00000006, 0x00000498, 0x0000087b, 0x0000009e, 0x000200f9,
        0x000003e1, 0x000200f8, 0x000003e3, 0x000200f9, 0x0000049a, 0x000200f8, 0x0000049a, 0x000700f5,
        0x00000006, 0x0000087c, 0x0000002a, 0x000003e3, 0x000006f7, 0x0000049d, 0x000500b0, 0x00000047,
        0x000004a0, 0x0000087c, 0x000000ad, 0x000400f6, 0x0000049c, 0x0000049d, 0x00000002, 0x000400fa,
        0x000004a0, 0x0000049b, 0x0000049c, 0x000200f8, 0x0000049b, 0x00050084, 0x00000006, 0x000004a4,
        0x0000087c, 0x00000184, 0x00050080, 0x00000006, 0x000004a5, 0x0000086f, 0x000004a4, 0x000500ae,
        0x00000047, 0x000004a8, 0x000004a5, 0x0000086d, 0x000300f7, 0x000004aa, 0x00000000, 0x000400fa,
        0x000004a8, 0x000004a9, 0x000004aa, 0x000200f8, 0x000004a9, 0x000200f9, 0x0000049c, 0x000200f8,
        0x000004aa, 0x000500c2, 0x00000006, 0x000004ad, 0x00000056, 0x000000a8, 0x000500aa, 0x00000047,
        0x000004af, 0x000004ad, 0x0000087c, 0x000300f7, 0x000004b1, 0x00000000, 0x000400fa, 0x000004af,
        0x000004b0, 0x000004b1, 0x000200f8, 0x000004b0, 0x000200f9, 0x000004b6, 0x000200f8, 0x000004b6,
        0x000700f5, 0x00000006, 0x0000087f, 0x0000002a, 0x000004b0, 0x000004c9, 0x000004b7, 0x000500b0,
        0x00000047, 0x000004bc, 0x0000087f, 0x00000032, 0x000400f6, 0x000004b8, 0x000004b7, 0x00000000,
        0x000400fa, 0x000004bc, 0x000004b7, 0x000004b8, 0x000200f8, 0x000004b7, 0x00050080, 0x00000006,
        0x000004bf, 0x0000005d, 0x0000087f, 0x00050084, 0x00000006, 0x000004c0, 0x000004bf, 0x00000045,
        0x00050080, 0x00000006, 0x000004c2, 0x000004c0, 0x000000ba, 0x00050041, 0x00000098, 0x000004c4,
        0x00000493, 0x0000087f, 0x0004003d, 0x00000092, 0x000004c5, 0x000004c4, 0x0004007c, 0x0000010b,
        0x000004c6, 0x000004c5, 0x00050041, 0x00000127, 0x000004c7, 0x0000010f, 0x000004c2, 0x0003003e,
        0x000004c7, 0x000004c6, 0x00050080, 0x00000006, 0x000004c9, 0x0000087f, 0x0000009e, 0x000200f9,
        0x000004b6, 0x000200f8, 0x000004b8, 0x000200f9, 0x000004b1, 0x000200f8, 0x000004b1, 0x000500c2,
        0x00000006, 0x000004cc, 0x0000002d, 0x000000ad, 0x000500c7, 0x00000006, 0x000004cf, 0x0000002d,
        0x000000a8, 0x00050084, 0x00000006, 0x000004d1, 0x000004cf, 0x00000184, 0x00050080, 0x00000006,
        0x000004d3, 0x000004d1, 0x000004cc, 0x00050080, 0x00000006, 0x000004db, 0x000004a5, 0x000004cc,
        0x0007000c, 0x00000006, 0x000004dd, 0x00000001, 0x00000026, 0x000004db, 0x00000062, 0x00050080,
        0x00000006, 0x000004de, 0x0000007e, 0x000004dd, 0x00050084, 0x00000006, 0x000004df, 0x000004de,
        0x00000051, 0x00050080, 0x00000006, 0x000004e1, 0x000004df, 0x000004cf, 0x00060041, 0x000000fd,
        0x000004e2, 0x000004d7, 0x00000014, 0x000004e1, 0x0004003d, 0x00000008, 0x000004e3, 0x000004e2,
        0x00050041, 0x00000100, 0x000004e4, 0x000000eb, 0x000004d3, 0x0003003e, 0x000004e4, 0x000004e3,
        0x000200f9, 0x000004e6, 0x000200f8, 0x000004e6, 0x000700f5, 0x00000006, 0x00000880, 0x0000002a,
        0x000004b1, 0x00000535, 0x000004e9, 0x000500b0, 0x00000047, 0x000004ec, 0x00000880, 0x000000ad,
        0x000400f6, 0x000004e8, 0x000004e9, 0x00000000, 0x000400fa, 0x000004ec, 0x000004e7, 0x000004e8,
        0x000200f8, 0x000004e7, 0x00050084, 0x00000006, 0x000004f0, 0x00000880, 0x000000aa, 0x00050080,
        0x00000006, 0x000004f1, 0x000000bd, 0x000004f0, 0x00050080, 0x00000006, 0x000004f5, 0x000004a5,
        0x000004f1, 0x000500b0, 0x00000047, 0x000004fa, 0x000004f5, 0x00000061, 0x000300f7, 0x000004fd,
        0x00000000, 0x000400fa, 0x000004fa, 0x000004fc, 0x0000050a, 0x000200f8, 0x000004fc, 0x00050080,
        0x00000006, 0x00000504, 0x0000007e, 0x000004f5, 0x00050084, 0x00000006, 0x00000505, 0x00000504,
        0x00000045, 0x00050080, 0x00000006, 0x00000507, 0x00000505, 0x000000ba, 0x00060041, 0x00000121,
        0x00000508, 0x00000501, 0x00000014, 0x00000507, 0x0004003d, 0x0000010b, 0x00000509, 0x00000508,
        0x000200f9, 0x000004fd, 0x000200f8, 0x0000050a, 0x000200f9, 0x000004fd, 0x000200f8, 0x000004fd,
        0x000700f5, 0x0000010b, 0x00000886, 0x00000509, 0x000004fc, 0x0000050b, 0x0000050a, 0x00050084,
        0x00000006, 0x0000050f, 0x000004f1, 0x00000184, 0x00050084, 0x00000006, 0x00000511, 0x000000ba,
        0x00000051, 0x00050080, 0x00000006, 0x00000512, 0x0000050f, 0x00000511, 0x00050051, 0x00000006,
        0x0000051b, 0x00000886, 0x00000000, 0x0004007c, 0x0000000e, 0x0000076a, 0x0000051b, 0x000600ca,
        0x0000000e, 0x0000076c, 0x0000076a, 0x00000014, 0x00000015, 0x0004006f, 0x00000008, 0x0000076d,
        0x0000076c, 0x000600ca, 0x0000000e, 0x0000076f, 0x0000076a, 0x00000015, 0x00000015, 0x0004006f,
        0x00000008, 0x00000770, 0x0000076f, 0x000600ca, 0x0000000e, 0x00000772, 0x0000076a, 0x0000001c,
        0x00000015, 0x0004006f, 0x00000008, 0x00000773, 0x00000772, 0x000600ca, 0x0000000e, 0x00000775,
        0x0000076a, 0x00000020, 0x00000015, 0x0004006f, 0x00000008, 0x00000776, 0x00000775, 0x00070050,
        0x00000009, 0x00000777, 0x0000076d, 0x00000770, 0x00000773, 0x00000776, 0x00050041, 0x0000051d,
        0x0000051e, 0x00000516, 0x00000512, 0x0003003e, 0x0000051e, 0x00000777, 0x00050080, 0x00000006,
        0x00000520, 0x00000512, 0x00000035, 0x00050051, 0x00000006, 0x00000523, 0x00000886, 0x00000001,
        0x0004007c, 0x0000000e, 0x0000077c, 0x00000523, 0x000600ca, 0x0000000e, 0x0000077e, 0x0000077c,
        0x00000014, 0x00000015, 0x0004006f, 0x00000008, 0x0000077f, 0x0000077e, 0x000600ca, 0x0000000e,
        0x00000781, 0x0000077c, 0x00000015, 0x00000015, 0x0004006f, 0x00000008, 0x00000782, 0x00000781,
        0x000600ca, 0x0000000e, 0x00000784, 0x0000077c, 0x0000001c, 0x00000015, 0x0004006f, 0x00000008,
        0x00000785, 0x00000784, 0x000600ca, 0x0000000e, 0x00000787, 0x0000077c, 0x00000020, 0x00000015,
        0x0004006f, 0x00000008, 0x00000788, 0x00000787, 0x00070050, 0x00000009, 0x00000789, 0x0000077f,
        0x00000782, 0x00000785, 0x00000788, 0x00050041, 0x0000051d, 0x00000525, 0x00000516, 0x00000520,
        0x0003003e, 0x00000525, 0x00000789, 0x00050080, 0x00000006, 0x00000527, 0x00000512, 0x000000ad,
        0x00050051, 0x00000006, 0x0000052a, 0x00000886, 0x00000002, 0x0004007c, 0x0000000e, 0x0000078e,
        0x0000052a, 0x000600ca, 0x0000000e, 0x00000790, 0x0000078e, 0x00000014, 0x00000015, 0x0004006f,
        0x00000008, 0x00000791, 0x00000790, 0x000600ca, 0x0000000e, 0x00000793, 0x0000078e, 0x00000015,
        0x00000015, 0x0004006f, 0x00000008, 0x00000794, 0x00000793, 0x000600ca, 0x0000000e, 0x00000796,
        0x0000078e, 0x0000001c, 0x00000015, 0x0004006f, 0x00000008, 0x00000797, 0x00000796, 0x000600ca,
        0x0000000e, 0x00000799, 0x0000078e, 0x00000020, 0x00000015, 0x0004006f, 0x00000008, 0x0000079a,
        0x00000799, 0x00070050, 0x00000009, 0x0000079b, 0x00000791, 0x00000794, 0x00000797, 0x0000079a,
        0x00050041, 0x0000051d, 0x0000052c, 0x00000516, 0x00000527, 0x0003003e, 0x0000052c, 0x0000079b,
        0x00050080, 0x00000006, 0x0000052e, 0x00000512, 0x000000a8, 0x00050051, 0x00000006, 0x00000531,
        0x00000886, 0x00000003, 0x0004007c, 0x0000000e, 0x000007a0, 0x00000531, 0x000600ca, 0x0000000e,
        0x000007a2, 0x000007a0, 0x00000014, 0x00000015, 0x0004006f, 0x00000008, 0x000007a3, 0x000007a2,
        0x000600ca, 0x0000000e, 0x000007a5, 0x000007a0, 0x00000015, 0x00000015, 0x0004006f, 0x00000008,
        0x000007a6, 0x000007a5, 0x000600ca, 0x0000000e, 0x000007a8, 0x000007a0, 0x0000001c, 0x00000015,
        0x0004006f, 0x00000008, 0x000007a9, 0x000007a8, 0x000600ca, 0x0000000e, 0x000007ab, 0x000007a0,
        0x00000020, 0x00000015, 0x0004006f, 0x00000008, 0x000007ac, 0x000007ab, 0x00070050, 0x00000009,
        0x000007ad, 0x000007a3, 0x000007a6, 0x000007a9, 0x000007ac, 0x00050041, 0x0000051d, 0x00000533,
        0x00000516, 0x0000052e, 0x0003003e, 0x00000533, 0x000007ad, 0x000200f9, 0x000004e9, 0x000200f8,
        0x000004e9, 0x00050080, 0x00000006, 0x00000535, 0x00000880, 0x0000009e, 0x000200f9, 0x000004e6,
        0x000200f8, 0x000004e8, 0x000400e0, 0x000000ad, 0x000000ad, 0x00000139, 0x000200f9, 0x00000537,
        0x000200f8, 0x00000537, 0x000700f5, 0x00000006, 0x00000881, 0x0000002a, 0x000004e8, 0x000006f5,
        0x00000538, 0x000500b0, 0x00000047, 0x0000053d, 0x00000881, 0x00000045, 0x000400f6, 0x00000539,
        0x00000538, 0x00000002, 0x000400fa, 0x0000053d, 0x00000538, 0x00000539, 0x000200f8, 0x00000538,
        0x00050084, 0x00000006, 0x00000540, 0x000000c0, 0x00000184, 0x00050084, 0x00000006, 0x00000542,
        0x00000881, 0x00000051, 0x00050080, 0x00000006, 0x00000543, 0x00000540, 0x00000542, 0x00050041,
        0x00000100, 0x00000547, 0x000000eb, 0x00000543, 0x0004003d, 0x00000008, 0x00000548, 0x00000547,
        0x00040073, 0x0000003a, 0x00000549, 0x00000548, 0x00050080, 0x00000006, 0x0000054b, 0x00000543,
        0x00000035, 0x00050041, 0x00000100, 0x0000054c, 0x000000eb, 0x0000054b, 0x0004003d, 0x00000008,
        0x0000054d, 0x0000054c, 0x00040073, 0x0000003a, 0x0000054e, 0x0000054d, 0x00050080, 0x00000006,
        0x00000550, 0x00000543, 0x000000ad, 0x00050041, 0x00000100, 0x00000551, 0x000000eb, 0x00000550,
        0x0004003d, 0x00000008, 0x00000552, 0x00000551, 0x00040073, 0x0000003a, 0x00000553, 0x00000552,
        0x00050080, 0x00000006, 0x00000555, 0x00000543, 0x000000a8, 0x00050041, 0x00000100, 0x00000556,
        0x000000eb, 0x00000555, 0x0004003d, 0x00000008, 0x00000557, 0x00000556, 0x00040073, 0x0000003a,
        0x00000558, 0x00000557, 0x00070050, 0x00000092, 0x00000559, 0x00000549, 0x0000054e, 0x00000553,
        0x00000558, 0x00050084, 0x00000006, 0x0000055d, 0x00000052, 0x00000194, 0x00050080, 0x00000006,
        0x0000055f, 0x0000055d, 0x00000881, 0x00050041, 0x00000127, 0x00000560, 0x0000010f, 0x0000055f,
        0x0004003d, 0x0000010b, 0x00000561, 0x00000560, 0x0004007c, 0x00000092, 0x00000562, 0x00000561,
        0x00050085, 0x00000092, 0x00000564, 0x00000562, 0x00000559, 0x00050080, 0x00000006, 0x00000567,
        0x0000005d, 0x00000035, 0x00050084, 0x00000006, 0x00000568, 0x00000567, 0x00000045, 0x00050080,
        0x00000006, 0x0000056a, 0x00000568, 0x00000881, 0x00050041, 0x00000127, 0x0000056b, 0x0000010f,
        0x0000056a, 0x0004003d, 0x0000010b, 0x0000056c, 0x0000056b, 0x0004007c, 0x00000092, 0x0000056d,
        0x0000056c, 0x00050085, 0x00000092, 0x0000056f, 0x0000056d, 0x00000559, 0x00050080, 0x00000006,
        0x00000572, 0x0000005d, 0x000000ad, 0x00050084, 0x00000006, 0x00000573, 0x00000572, 0x00000045,
        0x00050080, 0x00000006, 0x00000575, 0x00000573, 0x00000881, 0x00050041, 0x00000127, 0x00000576,
        0x0000010f, 0x00000575, 0x0004003d, 0x0000010b, 0x00000577, 0x00000576, 0x0004007c, 0x00000092,
        0x00000578, 0x00000577, 0x00050085, 0x00000092, 0x0000057a, 0x00000578, 0x00000559, 0x00050080,
        0x00000006, 0x0000057d, 0x0000005d, 0x000000a8, 0x00050084, 0x00000006, 0x0000057e, 0x0000057d,
        0x00000045, 0x00050080, 0x00000006, 0x00000580, 0x0000057e, 0x00000881, 0x00050041, 0x00000127,
        0x00000581, 0x0000010f, 0x00000580, 0x0004003d, 0x0000010b, 0x00000582, 0x00000581, 0x0004007c,
        0x00000092, 0x00000583, 0x00000582, 0x00050085, 0x00000092, 0x00000585, 0x00000583, 0x00000559,
        0x00050080, 0x00000006, 0x00000588, 0x0000005d, 0x00000051, 0x00050084, 0x00000006, 0x00000589,
        0x00000588, 0x00000045, 0x00050080, 0x00000006, 0x0000058b, 0x00000589, 0x00000881, 0x00050041,
        0x00000127, 0x0000058c, 0x0000010f, 0x0000058b, 0x0004003d, 0x0000010b, 0x0000058d, 0x0000058c,
        0x0004007c, 0x00000092, 0x0000058e, 0x0000058d, 0x00050085, 0x00000092, 0x00000590, 0x0000058e,
        0x00000559, 0x00050080, 0x00000006, 0x00000593, 0x0000005d, 0x000001bc, 0x00050084, 0x00000006,
        0x00000594, 0x00000593, 0x00000045, 0x00050080, 0x00000006, 0x00000596, 0x00000594, 0x00000881,
        0x00050041, 0x00000127, 0x00000597, 0x0000010f, 0x00000596, 0x0004003d, 0x0000010b, 0x00000598,
        0x00000597, 0x0004007c, 0x00000092, 0x00000599, 0x00000598, 0x00050085, 0x00000092, 0x0000059b,
        0x00000599, 0x00000559, 0x00050084, 0x00000006, 0x0000059e, 0x00000881, 0x000000e8, 0x00050080,
        0x00000006, 0x000005a3, 0x0000059e, 0x000000c3, 0x00050041, 0x0000051d, 0x000005a4, 0x00000516,
        0x000005a3, 0x0004003d, 0x00000009, 0x000005a5, 0x000005a4, 0x00040073, 0x00000092, 0x000005a6,
        0x000005a5, 0x00050080, 0x00000006, 0x000005ab, 0x0000059e, 0x000000c6, 0x00050041, 0x0000051d,
        0x000005ac, 0x00000516, 0x000005ab, 0x0004003d, 0x00000009, 0x000005ad, 0x000005ac, 0x00040073,
        0x00000092, 0x000005ae, 0x000005ad, 0x00050080, 0x00000006, 0x000005b1, 0x0000059e, 0x00000184,
        0x00050080, 0x00000006, 0x000005b3, 0x000005b1, 0x000000c3, 0x00050041, 0x0000051d, 0x000005b4,
        0x00000516, 0x000005b3, 0x0004003d, 0x00000009, 0x000005b5, 0x000005b4, 0x00040073, 0x00000092,
        0x000005b6, 0x000005b5, 0x00050080, 0x00000006, 0x000005bb, 0x000008a2, 0x000005a3, 0x00050041,
        0x0000051d, 0x000005bc, 0x00000516, 0x000005bb, 0x0004003d, 0x00000009, 0x000005bd, 0x000005bc,
        0x00040073, 0x00000092, 0x000005be, 0x000005bd, 0x00050080, 0x00000006, 0x000005c1, 0x0000059e,
        0x00000111, 0x00050080, 0x00000006, 0x000005c3, 0x000005c1, 0x000000c3, 0x00050041, 0x0000051d,
        0x000005c4, 0x00000516, 0x000005c3, 0x0004003d, 0x00000009, 0x000005c5, 0x000005c4, 0x00040073,
        0x00000092, 0x000005c6, 0x000005c5, 0x00050080, 0x00000006, 0x000005cb, 0x000008a4, 0x000005a3,
        0x00050041, 0x0000051d, 0x000005cc, 0x00000516, 0x000005cb, 0x0004003d, 0x00000009, 0x000005cd,
        0x000005cc, 0x00040073, 0x00000092, 0x000005ce, 0x000005cd, 0x00050080, 0x00000006, 0x000005d1,
        0x0000059e, 0x0000018c, 0x00050080, 0x00000006, 0x000005d3, 0x000005d1, 0x000000c3, 0x00050041,
        0x0000051d, 0x000005d4, 0x00000516, 0x000005d3, 0x0004003d, 0x00000009, 0x000005d5, 0x000005d4,
        0x00040073, 0x00000092, 0x000005d6, 0x000005d5, 0x00050080, 0x00000006, 0x000005db, 0x000008a6,
        0x000005a3, 0x00050041, 0x0000051d, 0x000005dc, 0x00000516, 0x000005db, 0x0004003d, 0x00000009,
        0x000005dd, 0x000005dc, 0x00040073, 0x00000092, 0x000005de, 0x000005dd, 0x00050051, 0x0000003a,
        0x000005e1, 0x00000564, 0x00000000, 0x0005008e, 0x00000092, 0x000005e2, 0x000005a6, 0x000005e1,
        0x00050051, 0x0000003a, 0x000005e5, 0x00000564, 0x00000001, 0x0005008e, 0x00000092, 0x000005e6,
        0x000005b6, 0x000005e5, 0x00050081, 0x00000092, 0x000005e7, 0x000005e2, 0x000005e6, 0x00050051,
        0x0000003a, 0x000005ea, 0x00000564, 0x00000002, 0x0005008e, 0x00000092, 0x000005eb, 0x000005c6,
        0x000005ea, 0x00050081, 0x00000092, 0x000005ec, 0x000005e7, 0x000005eb, 0x00050051, 0x0000003a,
        0x000005ef, 0x00000564, 0x00000003, 0x0005008e, 0x00000092, 0x000005f0, 0x000005d6, 0x000005ef,
        0x00050081, 0x00000092, 0x000005f1, 0x000005ec, 0x000005f0, 0x00050041, 0x00000098, 0x000005f2,
        0x00000095, 0x00000014, 0x0004003d, 0x00000092, 0x000005f3, 0x000005f2, 0x00050081, 0x00000092,
        0x000005f4, 0x000005f3, 0x000005f1, 0x0003003e, 0x000005f2, 0x000005f4, 0x0005008e, 0x00000092,
        0x000005f9, 0x000005ae, 0x000005e1, 0x0005008e, 0x00000092, 0x000005fd, 0x000005be, 0x000005e5,
        0x00050081, 0x00000092, 0x000005fe, 0x000005f9, 0x000005fd, 0x0005008e, 0x00000092, 0x00000602,
        0x000005ce, 0x000005ea, 0x00050081, 0x00000092, 0x00000603, 0x000005fe, 0x00000602, 0x0005008e,
        0x00000092, 0x00000607, 0x000005de, 0x000005ef, 0x00050081, 0x00000092, 0x00000608, 0x00000603,
        0x00000607, 0x00050041, 0x00000098, 0x00000609, 0x0000009a, 0x00000014, 0x0004003d, 0x00000092,
        0x0000060a, 0x00000609, 0x00050081, 0x00000092, 0x0000060b, 0x0000060a, 0x00000608, 0x0003003e,
        0x00000609, 0x0000060b, 0x00050051, 0x0000003a, 0x0000060f, 0x0000056f, 0x00000000, 0x0005008e,
        0x00000092, 0x00000610, 0x000005a6, 0x0000060f, 0x00050051, 0x0000003a, 0x00000613, 0x0000056f,
        0x00000001, 0x0005008e, 0x00000092, 0x00000614, 0x000005b6, 0x00000613, 0x00050081, 0x00000092,
        0x00000615, 0x00000610, 0x00000614, 0x00050051, 0x0000003a, 0x00000618, 0x0000056f, 0x00000002,
        0x0005008e, 0x00000092, 0x00000619, 0x000005c6, 0x00000618, 0x00050081, 0x00000092, 0x0000061a,
        0x00000615, 0x00000619, 0x00050051, 0x0000003a, 0x0000061d, 0x0000056f, 0x00000003, 0x0005008e,
        0x00000092, 0x0000061e, 0x000005d6, 0x0000061d, 0x00050081, 0x00000092, 0x0000061f, 0x0000061a,
        0x0000061e, 0x00050041, 0x00000098, 0x00000620, 0x00000095, 0x0000009e, 0x0004003d, 0x00000092,
        0x00000621, 0x00000620, 0x00050081, 0x00000092, 0x00000622, 0x00000621, 0x0000061f, 0x0003003e,
        0x00000620, 0x00000622, 0x0005008e, 0x00000092, 0x00000627, 0x000005ae, 0x0000060f, 0x0005008e,
        0x00000092, 0x0000062b, 0x000005be, 0x00000613, 0x00050081, 0x00000092, 0x0000062c, 0x00000627,
        0x0000062b, 0x0005008e, 0x00000092, 0x00000630, 0x000005ce, 0x00000618, 0x00050081, 0x00000092,
        0x00000631, 0x0000062c, 0x00000630, 0x0005008e, 0x00000092, 0x00000635, 0x000005de, 0x0000061d,
        0x00050081, 0x00000092, 0x00000636, 0x00000631, 0x00000635, 0x00050041, 0x00000098, 0x00000637,
        0x0000009a, 0x0000009e, 0x0004003d, 0x00000092, 0x00000638, 0x00000637, 0x00050081, 0x00000092,
        0x00000639, 0x00000638, 0x00000636, 0x0003003e, 0x00000637, 0x00000639, 0x00050051, 0x0000003a,
        0x0000063d, 0x0000057a, 0x00000000, 0x0005008e, 0x00000092, 0x0000063e, 0x000005a6, 0x0000063d,
        0x00050051, 0x0000003a, 0x00000641, 0x0000057a, 0x00000001, 0x0005008e, 0x00000092, 0x00000642,
        0x000005b6, 0x00000641, 0x00050081, 0x00000092, 0x00000643, 0x0000063e, 0x00000642, 0x00050051,
        0x0000003a, 0x00000646, 0x0000057a, 0x00000002, 0x0005008e, 0x00000092, 0x00000647, 0x000005c6,
        0x00000646, 0x00050081, 0x00000092, 0x00000648, 0x00000643, 0x00000647, 0x00050051, 0x0000003a,
        0x0000064b, 0x0000057a, 0x00000003, 0x0005008e, 0x00000092, 0x0000064c, 0x000005d6, 0x0000064b,
        0x00050081, 0x00000092, 0x0000064d, 0x00000648, 0x0000064c, 0x00050041, 0x00000098, 0x0000064e,
        0x00000095, 0x0000005f, 0x0004003d, 0x00000092, 0x0000064f, 0x0000064e, 0x00050081, 0x00000092,
        0x00000650, 0x0000064f, 0x0000064d, 0x0003003e, 0x0000064e, 0x00000650, 0x0005008e, 0x00000092,
        0x00000655, 0x000005ae, 0x0000063d, 0x0005008e, 0x00000092, 0x00000659, 0x000005be, 0x00000641,
        0x00050081, 0x00000092, 0x0000065a, 0x00000655, 0x00000659, 0x0005008e, 0x00000092, 0x0000065e,
        0x000005ce, 0x00000646, 0x00050081, 0x00000092, 0x0000065f, 0x0000065a, 0x0000065e, 0x0005008e,
        0x00000092, 0x00000663, 0x000005de, 0x0000064b, 0x00050081, 0x00000092, 0x00000664, 0x0000065f,
        0x00000663, 0x00050041, 0x00000098, 0x00000665, 0x0000009a, 0x0000005f, 0x0004003d, 0x00000092,
        0x00000666, 0x00000665, 0x00050081, 0x00000092, 0x00000667, 0x00000666, 0x00000664, 0x0003003e,
        0x00000665, 0x00000667, 0x00050051, 0x0000003a, 0x0000066b, 0x00000585, 0x00000000, 0x0005008e,
        0x00000092, 0x0000066c, 0x000005a6, 0x0000066b, 0x00050051, 0x0000003a, 0x0000066f, 0x00000585,
        0x00000001, 0x0005008e, 0x00000092, 0x00000670, 0x000005b6, 0x0000066f, 0x00050081, 0x00000092,
        0x00000671, 0x0000066c, 0x00000670, 0x00050051, 0x0000003a, 0x00000674, 0x00000585, 0x00000002,
        0x0005008e, 0x00000092, 0x00000675, 0x000005c6, 0x00000674, 0x00050081, 0x00000092, 0x00000676,
        0x00000671, 0x00000675, 0x00050051, 0x0000003a, 0x00000679, 0x00000585, 0x00000003, 0x0005008e,
        0x00000092, 0x0000067a, 0x000005d6, 0x00000679, 0x00050081, 0x00000092, 0x0000067b, 0x00000676,
        0x0000067a, 0x00050041, 0x00000098, 0x0000067c, 0x00000095, 0x0000006b, 0x0004003d, 0x00000092,
        0x0000067d, 0x0000067c, 0x00050081, 0x00000092, 0x0000067e, 0x0000067d, 0x0000067b, 0x0003003e,
        0x0000067c, 0x0000067e, 0x0005008e, 0x00000092, 0x00000683, 0x000005ae, 0x0000066b, 0x0005008e,
        0x00000092, 0x00000687, 0x000005be, 0x0000066f, 0x00050081, 0x00000092, 0x00000688, 0x00000683,
        0x00000687, 0x0005008e, 0x00000092, 0x0000068c, 0x000005ce, 0x00000674, 0x00050081, 0x00000092,
        0x0000068d, 0x00000688, 0x0000068c, 0x0005008e, 0x00000092, 0x00000691, 0x000005de, 0x00000679,
        0x00050081, 0x00000092, 0x00000692, 0x0000068d, 0x00000691, 0x00050041, 0x00000098, 0x00000693,
        0x0000009a, 0x0000006b, 0x0004003d, 0x00000092, 0x00000694, 0x00000693, 0x00050081, 0x00000092,
        0x00000695, 0x00000694, 0x00000692, 0x0003003e, 0x00000693, 0x00000695, 0x00050051, 0x0000003a,
        0x0000069a, 0x00000590, 0x00000000, 0x0005008e, 0x00000092, 0x0000069b, 0x000005a6, 0x0000069a,
        0x00050051, 0x0000003a, 0x0000069e, 0x00000590, 0x00000001, 0x0005008e, 0x00000092, 0x0000069f,
        0x000005b6, 0x0000069e, 0x00050081, 0x00000092, 0x000006a0, 0x0000069b, 0x0000069f, 0x00050051,
        0x0000003a, 0x000006a3, 0x00000590, 0x00000002, 0x0005008e, 0x00000092, 0x000006a4, 0x000005c6,
        0x000006a3, 0x00050081, 0x00000092, 0x000006a5, 0x000006a0, 0x000006a4, 0x00050051, 0x0000003a,
        0x000006a8, 0x00000590, 0x00000003, 0x0005008e, 0x00000092, 0x000006a9, 0x000005d6, 0x000006a8,
        0x00050081, 0x00000092, 0x000006aa, 0x000006a5, 0x000006a9, 0x00050041, 0x00000098, 0x000006ab,
        0x00000095, 0x00000697, 0x0004003d, 0x00000092, 0x000006ac, 0x000006ab, 0x00050081, 0x00000092,
        0x000006ad, 0x000006ac, 0x000006aa, 0x0003003e, 0x000006ab, 0x000006ad, 0x0005008e, 0x00000092,
        0x000006b2, 0x000005ae, 0x0000069a, 0x0005008e, 0x00000092, 0x000006b6, 0x000005be, 0x0000069e,
        0x00050081, 0x00000092, 0x000006b7, 0x000006b2, 0x000006b6, 0x0005008e, 0x00000092, 0x000006bb,
        0x000005ce, 0x000006a3, 0x00050081, 0x00000092, 0x000006bc, 0x000006b7, 0x000006bb, 0x0005008e,
        0x00000092, 0x000006c0, 0x000005de, 0x000006a8, 0x00050081, 0x00000092, 0x000006c1, 0x000006bc,
        0x000006c0, 0x00050041, 0x00000098, 0x000006c2, 0x0000009a, 0x00000697, 0x0004003d, 0x00000092,
        0x000006c3, 0x000006c2, 0x00050081, 0x00000092, 0x000006c4, 0x000006c3, 0x000006c1, 0x0003003e,
        0x000006c2, 0x000006c4, 0x00050051, 0x0000003a, 0x000006c8, 0x0000059b, 0x00000000, 0x0005008e,
        0x00000092, 0x000006c9, 0x000005a6, 0x000006c8, 0x00050051, 0x0000003a, 0x000006cc, 0x0000059b,
        0x00000001, 0x0005008e, 0x00000092, 0x000006cd, 0x000005b6, 0x000006cc, 0x00050081, 0x00000092,
        0x000006ce, 0x000006c9, 0x000006cd, 0x00050051, 0x0000003a, 0x000006d1, 0x0000059b, 0x00000002,
        0x0005008e, 0x00000092, 0x000006d2, 0x000005c6, 0x000006d1, 0x00050081, 0x00000092, 0x000006d3,
        0x000006ce, 0x000006d2, 0x00050051, 0x0000003a, 0x000006d6, 0x0000059b, 0x00000003, 0x0005008e,
        0x00000092, 0x000006d7, 0x000005d6, 0x000006d6, 0x00050081, 0x00000092, 0x000006d8, 0x000006d3,
        0x000006d7, 0x00050041, 0x00000098, 0x000006d9, 0x00000095, 0x0000007b, 0x0004003d, 0x00000092,
        0x000006da, 0x000006d9, 0x00050081, 0x00000092, 0x000006db, 0x000006da, 0x000006d8, 0x0003003e,
        0x000006d9, 0x000006db, 0x0005008e, 0x00000092, 0x000006e0, 0x000005ae, 0x000006c8, 0x0005008e,
        0x00000092, 0x000006e4, 0x000005be, 0x000006cc, 0x00050081, 0x00000092, 0x000006e5, 0x000006e0,
        0x000006e4, 0x0005008e, 0x00000092, 0x000006e9, 0x000005ce, 0x000006d1, 0x00050081, 0x00000092,
        0x000006ea, 0x000006e5, 0x000006e9, 0x0005008e, 0x00000092, 0x000006ee, 0x000005de, 0x000006d6,
        0x00050081, 0x00000092, 0x000006ef, 0x000006ea, 0x000006ee, 0x00050041, 0x00000098, 0x000006f0,
        0x0000009a, 0x0000007b, 0x0004003d, 0x00000092, 0x000006f1, 0x000006f0, 0x00050081, 0x00000092,
        0x000006f2, 0x000006f1, 0x000006ef, 0x0003003e, 0x000006f0, 0x000006f2, 0x00050080, 0x00000006,
        0x000006f5, 0x00000881, 0x0000009e, 0x000200f9, 0x00000537, 0x000200f8, 0x00000539, 0x000400e0,
        0x000000ad, 0x000000ad, 0x00000139, 0x000200f9, 0x0000049d, 0x000200f8, 0x0000049d, 0x00050080,
        0x00000006, 0x000006f7, 0x0000087c, 0x0000009e, 0x000200f9, 0x0000049a, 0x000200f8, 0x0000049c,
        0x000200f9, 0x000000ce, 0x000200f8, 0x000000ce, 0x00050080, 0x00000006, 0x000006f9, 0x0000086f,
        0x00000111, 0x000200f9, 0x000000cb, 0x000200f8, 0x000000cd, 0x000200f9, 0x000006fb, 0x000200f8,
        0x000006fb, 0x000700f5, 0x00000006, 0x00000870, 0x0000002a, 0x000000cd, 0x00000763, 0x000006fe,
        0x000500b0, 0x00000047, 0x00000701, 0x00000870, 0x00000032, 0x000400f6, 0x000006fd, 0x000006fe,
        0x00000000, 0x000400fa, 0x00000701, 0x000006fc, 0x000006fd, 0x000200f8, 0x000006fc, 0x00050080,
        0x00000006, 0x00000705, 0x00000033, 0x00000870, 0x000500b0, 0x00000047, 0x00000709, 0x00000705,
        0x00000066, 0x000300f7, 0x0000070b, 0x00000000, 0x000400fa, 0x00000709, 0x0000070a, 0x0000070b,
        0x000200f8, 0x0000070a, 0x00050041, 0x0000008c, 0x0000070e, 0x0000008e, 0x00000870, 0x0004003d,
        0x0000003a, 0x0000070f, 0x0000070e, 0x000500ba, 0x00000047, 0x00000710, 0x0000070f, 0x00000090,
        0x000300f7, 0x00000713, 0x00000000, 0x000400fa, 0x00000710, 0x00000712, 0x00000719, 0x000200f8,
        0x00000712, 0x0004003d, 0x0000003a, 0x00000717, 0x0000070e, 0x00050088, 0x0000003a, 0x00000718,
        0x00000714, 0x00000717, 0x000200f9, 0x00000713, 0x000200f8, 0x00000719, 0x000200f9, 0x00000713,
        0x000200f8, 0x00000713, 0x000700f5, 0x0000003a, 0x00000871, 0x00000718, 0x00000712, 0x00000090,
        0x00000719, 0x00050041, 0x0000003f, 0x0000071d, 0x0000003d, 0x0000009e, 0x0004003d, 0x00000006,
        0x0000071e, 0x0000071d, 0x00050084, 0x00000006, 0x0000071f, 0x00000705, 0x0000071e, 0x00050080,
        0x00000006, 0x00000721, 0x0000071f, 0x0000005a, 0x00050084, 0x00000006, 0x00000722, 0x00000721,
        0x00000184, 0x00050041, 0x00000098, 0x00000725, 0x00000095, 0x00000870, 0x0004003d, 0x00000092,
        0x00000726, 0x00000725, 0x0005008e, 0x00000092, 0x00000728, 0x00000726, 0x00000871, 0x00050041,
        0x00000098, 0x0000072b, 0x0000009a, 0x00000870, 0x0004003d, 0x00000092, 0x0000072c, 0x0000072b,
        0x0005008e, 0x00000092, 0x0000072e, 0x0000072c, 0x00000871, 0x000300f7, 0x00000731, 0x00000000,
        0x000400fa, 0x0000004e, 0x00000730, 0x00000731, 0x000200f8, 0x00000730, 0x00050080, 0x00000006,
        0x00000739, 0x00000722, 0x000000c3, 0x00060041, 0x0000073a, 0x0000073b, 0x00000736, 0x00000014,
        0x00000739, 0x0004003d, 0x00000092, 0x0000073c, 0x0000073b, 0x0008000c, 0x00000092, 0x00000741,
        0x00000001, 0x0000002b, 0x0000073c, 0x0000073e, 0x00000740, 0x0004007f, 0x00000092, 0x00000742,
        0x00000741, 0x0006000c, 0x00000092, 0x00000743, 0x00000001, 0x0000001b, 0x00000742, 0x00050081,
        0x00000092, 0x00000744, 0x00000732, 0x00000743, 0x00050088, 0x00000092, 0x00000745, 0x00000732,
        0x00000744, 0x00050085, 0x00000092, 0x00000747, 0x00000728, 0x00000745, 0x00050080, 0x00000006,
        0x0000074a, 0x00000722, 0x000000c6, 0x00060041, 0x0000073a, 0x0000074b, 0x00000736, 0x00000014,
        0x0000074a, 0x0004003d, 0x00000092, 0x0000074c, 0x0000074b, 0x0008000c, 0x00000092, 0x0000074d,
        0x00000001, 0x0000002b, 0x0000074c, 0x0000073e, 0x00000740, 0x0004007f, 0x00000092, 0x0000074e,
        0x0000074d, 0x0006000c, 0x00000092, 0x0000074f, 0x00000001, 0x0000001b, 0x0000074e, 0x00050081,
        0x00000092, 0x00000750, 0x00000732, 0x0000074f, 0x00050088, 0x00000092, 0x00000751, 0x00000732,
        0x00000750, 0x00050085, 0x00000092, 0x00000753, 0x0000072e, 0x00000751, 0x000200f9, 0x00000731,
        0x000200f8, 0x00000731, 0x000700f5, 0x00000092, 0x00000874, 0x0000072e, 0x00000713, 0x00000753,
        0x00000730, 0x000700f5, 0x00000092, 0x00000873, 0x00000728, 0x00000713, 0x00000747, 0x00000730,
        0x00050080, 0x00000006, 0x0000075a, 0x00000722, 0x000000c3, 0x00060041, 0x0000073a, 0x0000075c,
        0x00000757, 0x00000014, 0x0000075a, 0x0003003e, 0x0000075c, 0x00000873, 0x00050080, 0x00000006,
        0x0000075f, 0x00000722, 0x000000c6, 0x00060041, 0x0000073a, 0x00000761, 0x00000757, 0x00000014,
        0x0000075f, 0x0003003e, 0x00000761, 0x00000874, 0x000200f9, 0x0000070b, 0x000200f8, 0x0000070b,
        0x000200f9, 0x000006fe, 0x000200f8, 0x000006fe, 0x00050080, 0x00000006, 0x00000763, 0x00000870,
        0x0000009e, 0x000200f9, 0x000006fb, 0x000200f8, 0x000006fd, 0x000100fd, 0x00010038,
    ];
    #[rustfmt::skip]
    const VK_ATTN_Q8_DP4A_GQA6_SPV: &[u32] = &[
        0x07230203, 0x00010600, 0x000d000b, 0x0000089d, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
        0x00000009, 0x00020011, 0x0000003d, 0x00020011, 0x00000041, 0x00020011, 0x00001151, 0x00020011,
        0x00001782, 0x00020011, 0x00001783, 0x0008000a, 0x5f565053, 0x5f52484b, 0x65746e69, 0x5f726567,
        0x5f746f64, 0x646f7270, 0x00746375, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e,
        0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0012000f, 0x00000005, 0x00000004, 0x6e69616d,
        0x00000000, 0x00000029, 0x0000002f, 0x0000003d, 0x00000106, 0x0000010b, 0x0000012a, 0x00000134,
        0x000001d2, 0x000004d6, 0x00000500, 0x00000515, 0x00000730, 0x00000751, 0x00060010, 0x00000004,
        0x00000011, 0x00000080, 0x00000001, 0x00000001, 0x00040047, 0x00000029, 0x0000000b, 0x0000001b,
        0x00040047, 0x0000002f, 0x0000000b, 0x0000001a, 0x00030047, 0x0000003b, 0x00000002, 0x00050048,
        0x0000003b, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x0000003b, 0x00000001, 0x00000023,
        0x00000004, 0x00050048, 0x0000003b, 0x00000002, 0x00000023, 0x00000008, 0x00050048, 0x0000003b,
        0x00000003, 0x00000023, 0x0000000c, 0x00050048, 0x0000003b, 0x00000004, 0x00000023, 0x00000010,
        0x00050048, 0x0000003b, 0x00000005, 0x00000023, 0x00000014, 0x00050048, 0x0000003b, 0x00000006,
        0x00000023, 0x00000018, 0x00050048, 0x0000003b, 0x00000007, 0x00000023, 0x0000001c, 0x00040047,
        0x00000108, 0x00000006, 0x00000002, 0x00030047, 0x00000109, 0x00000002, 0x00040048, 0x00000109,
        0x00000000, 0x00000018, 0x00050048, 0x00000109, 0x00000000, 0x00000023, 0x00000000, 0x00030047,
        0x0000010b, 0x00000018, 0x00040047, 0x0000010b, 0x00000021, 0x00000002, 0x00040047, 0x0000010b,
        0x00000022, 0x00000000, 0x00040047, 0x00000131, 0x00000006, 0x00000010, 0x00030047, 0x00000132,
        0x00000002, 0x00040048, 0x00000132, 0x00000000, 0x00000018, 0x00050048, 0x00000132, 0x00000000,
        0x00000023, 0x00000000, 0x00030047, 0x00000134, 0x00000018, 0x00040047, 0x00000134, 0x00000021,
        0x00000001, 0x00040047, 0x00000134, 0x00000022, 0x00000000, 0x00040047, 0x000001cf, 0x00000006,
        0x00000010, 0x00030047, 0x000001d0, 0x00000002, 0x00040048, 0x000001d0, 0x00000000, 0x00000018,
        0x00050048, 0x000001d0, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x000001d2, 0x00000018,
        0x00040047, 0x000001d2, 0x00000021, 0x00000000, 0x00040047, 0x000001d2, 0x00000022, 0x00000000,
        0x00040047, 0x000004d3, 0x00000006, 0x00000002, 0x00030047, 0x000004d4, 0x00000002, 0x00040048,
        0x000004d4, 0x00000000, 0x00000018, 0x00050048, 0x000004d4, 0x00000000, 0x00000023, 0x00000000,
        0x00030047, 0x000004d6, 0x00000018, 0x00040047, 0x000004d6, 0x00000021, 0x00000004, 0x00040047,
        0x000004d6, 0x00000022, 0x00000000, 0x00040047, 0x000004fd, 0x00000006, 0x00000010, 0x00030047,
        0x000004fe, 0x00000002, 0x00040048, 0x000004fe, 0x00000000, 0x00000018, 0x00050048, 0x000004fe,
        0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x00000500, 0x00000018, 0x00040047, 0x00000500,
        0x00000021, 0x00000003, 0x00040047, 0x00000500, 0x00000022, 0x00000000, 0x00040047, 0x0000072d,
        0x00000006, 0x00000010, 0x00030047, 0x0000072e, 0x00000002, 0x00040048, 0x0000072e, 0x00000000,
        0x00000018, 0x00050048, 0x0000072e, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x00000730,
        0x00000018, 0x00040047, 0x00000730, 0x00000021, 0x00000006, 0x00040047, 0x00000730, 0x00000022,
        0x00000000, 0x00040047, 0x0000074e, 0x00000006, 0x00000010, 0x00030047, 0x0000074f, 0x00000002,
        0x00040048, 0x0000074f, 0x00000000, 0x00000019, 0x00050048, 0x0000074f, 0x00000000, 0x00000023,
        0x00000000, 0x00030047, 0x00000751, 0x00000019, 0x00040047, 0x00000751, 0x00000021, 0x00000005,
        0x00040047, 0x00000751, 0x00000022, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003,
        0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000, 0x00030016, 0x00000008, 0x00000010,
        0x00040017, 0x00000009, 0x00000008, 0x00000004, 0x00040015, 0x0000000e, 0x00000020, 0x00000001,
        0x0004002b, 0x0000000e, 0x00000014, 0x00000000, 0x0004002b, 0x0000000e, 0x00000015, 0x00000008,
        0x0004002b, 0x0000000e, 0x0000001c, 0x00000010, 0x0004002b, 0x0000000e, 0x00000020, 0x00000018,
        0x00040017, 0x00000027, 0x00000006, 0x00000003, 0x00040020, 0x00000028, 0x00000001, 0x00000027,
        0x0004003b, 0x00000028, 0x00000029, 0x00000001, 0x0004002b, 0x00000006, 0x0000002a, 0x00000000,
        0x00040020, 0x0000002b, 0x00000001, 0x00000006, 0x0004003b, 0x00000028, 0x0000002f, 0x00000001,
        0x0004002b, 0x00000006, 0x00000032, 0x00000008, 0x0004002b, 0x00000006, 0x00000035, 0x00000001,
        0x00030016, 0x0000003a, 0x00000020, 0x000a001e, 0x0000003b, 0x00000006, 0x00000006, 0x00000006,
        0x00000006, 0x0000003a, 0x00000006, 0x00000006, 0x00000006, 0x00040020, 0x0000003c, 0x00000009,
        0x0000003b, 0x0004003b, 0x0000003c, 0x0000003d, 0x00000009, 0x0004002b, 0x0000000e, 0x0000003e,
        0x00000007, 0x00040020, 0x0000003f, 0x00000009, 0x00000006, 0x0004002b, 0x00000006, 0x00000045,
        0x00000006, 0x00020014, 0x00000047, 0x0004002b, 0x0000000e, 0x0000004a, 0x00000006, 0x0004002b,
        0x00000006, 0x00000051, 0x00000004, 0x0004002b, 0x00000006, 0x00000055, 0x0000000f, 0x0004002b,
        0x0000000e, 0x00000064, 0x00000002, 0x0004002b, 0x0000000e, 0x00000069, 0x00000003, 0x0004002b,
        0x0000000e, 0x00000087, 0x00000005, 0x0004001c, 0x00000093, 0x0000003a, 0x00000045, 0x00040020,
        0x00000094, 0x00000007, 0x00000093, 0x0004002b, 0x0000003a, 0x00000097, 0xff7fc99e, 0x00040020,
        0x00000098, 0x00000007, 0x0000003a, 0x0004002b, 0x0000003a, 0x0000009c, 0x00000000, 0x00040017,
        0x0000009e, 0x0000003a, 0x00000004, 0x0004001c, 0x0000009f, 0x0000009e, 0x00000045, 0x00040020,
        0x000000a0, 0x00000007, 0x0000009f, 0x0007002c, 0x0000009e, 0x000000a3, 0x0000009c, 0x0000009c,
        0x0000009c, 0x0000009c, 0x00040020, 0x000000a4, 0x00000007, 0x0000009e, 0x0004002b, 0x0000000e,
        0x000000aa, 0x00000001, 0x0004002b, 0x00000006, 0x000000b7, 0x00000014, 0x0004002b, 0x00000006,
        0x000000c3, 0x00000003, 0x0004002b, 0x00000006, 0x000000c5, 0x00000010, 0x0004002b, 0x00000006,
        0x000000c8, 0x00000002, 0x0004002b, 0x00000006, 0x000000cd, 0x0000003f, 0x0004002b, 0x00000006,
        0x000000d4, 0x00000007, 0x0004002b, 0x00000006, 0x00000103, 0x00000080, 0x0004001c, 0x00000104,
        0x00000008, 0x00000103, 0x00040020, 0x00000105, 0x00000004, 0x00000104, 0x0004003b, 0x00000105,
        0x00000106, 0x00000004, 0x0003001d, 0x00000108, 0x00000008, 0x0003001e, 0x00000109, 0x00000108,
        0x00040020, 0x0000010a, 0x0000000c, 0x00000109, 0x0004003b, 0x0000010a, 0x0000010b, 0x0000000c,
        0x00040020, 0x00000118, 0x0000000c, 0x00000008, 0x00040020, 0x0000011b, 0x00000004, 0x00000008,
        0x00040017, 0x00000126, 0x00000006, 0x00000004, 0x0004002b, 0x00000006, 0x00000127, 0x00000180,
        0x0004001c, 0x00000128, 0x00000126, 0x00000127, 0x00040020, 0x00000129, 0x00000004, 0x00000128,
        0x0004003b, 0x00000129, 0x0000012a, 0x00000004, 0x0004002b, 0x00000006, 0x0000012c, 0x00000040,
        0x0003001d, 0x00000131, 0x00000126, 0x0003001e, 0x00000132, 0x00000131, 0x00040020, 0x00000133,
        0x0000000c, 0x00000132, 0x0004003b, 0x00000133, 0x00000134, 0x0000000c, 0x00040020, 0x0000013c,
        0x0000000c, 0x00000126, 0x0004002b, 0x00000006, 0x0000013f, 0x80808080, 0x0007002c, 0x00000126,
        0x00000140, 0x0000013f, 0x0000013f, 0x0000013f, 0x0000013f, 0x00040020, 0x00000142, 0x00000004,
        0x00000126, 0x0004002b, 0x00000006, 0x00000154, 0x00000108, 0x0004002b, 0x00000006, 0x00000197,
        0x00000050, 0x0004002b, 0x00000006, 0x0000019f, 0x00000020, 0x0004002b, 0x00000006, 0x000001a7,
        0x00000060, 0x0004002b, 0x00000006, 0x000001af, 0x00000030, 0x0004002b, 0x00000006, 0x000001b7,
        0x00000070, 0x0004002b, 0x00000006, 0x000001cb, 0x00000005, 0x0003001d, 0x000001cf, 0x00000126,
        0x0003001e, 0x000001d0, 0x000001cf, 0x00040020, 0x000001d1, 0x0000000c, 0x000001d0, 0x0004003b,
        0x000001d1, 0x000001d2, 0x0000000c, 0x0004002b, 0x0000003a, 0x000003da, 0x3b810204, 0x00040017,
        0x000003ef, 0x00000047, 0x00000004, 0x0007002c, 0x0000009e, 0x0000041c, 0x00000097, 0x00000097,
        0x00000097, 0x00000097, 0x0004002b, 0x0000003a, 0x00000448, 0xf149f2ca, 0x0003001d, 0x000004d3,
        0x00000008, 0x0003001e, 0x000004d4, 0x000004d3, 0x00040020, 0x000004d5, 0x0000000c, 0x000004d4,
        0x0004003b, 0x000004d5, 0x000004d6, 0x0000000c, 0x0003001d, 0x000004fd, 0x00000126, 0x0003001e,
        0x000004fe, 0x000004fd, 0x00040020, 0x000004ff, 0x0000000c, 0x000004fe, 0x0004003b, 0x000004ff,
        0x00000500, 0x0000000c, 0x0007002c, 0x00000126, 0x0000050a, 0x0000002a, 0x0000002a, 0x0000002a,
        0x0000002a, 0x0004002b, 0x00000006, 0x00000512, 0x00000400, 0x0004001c, 0x00000513, 0x00000009,
        0x00000512, 0x00040020, 0x00000514, 0x00000004, 0x00000513, 0x0004003b, 0x00000514, 0x00000515,
        0x00000004, 0x00040020, 0x0000051c, 0x00000004, 0x00000009, 0x0004002b, 0x0000000e, 0x00000696,
        0x00000004, 0x0004002b, 0x0000003a, 0x0000070c, 0x3f800000, 0x0007002c, 0x0000009e, 0x0000072c,
        0x0000070c, 0x0000070c, 0x0000070c, 0x0000070c, 0x0003001d, 0x0000072d, 0x0000009e, 0x0003001e,
        0x0000072e, 0x0000072d, 0x00040020, 0x0000072f, 0x0000000c, 0x0000072e, 0x0004003b, 0x0000072f,
        0x00000730, 0x0000000c, 0x00040020, 0x00000734, 0x0000000c, 0x0000009e, 0x0004002b, 0x0000003a,
        0x00000737, 0xc2b00000, 0x0007002c, 0x0000009e, 0x00000738, 0x00000737, 0x00000737, 0x00000737,
        0x00000737, 0x0004002b, 0x0000003a, 0x00000739, 0x42b00000, 0x0007002c, 0x0000009e, 0x0000073a,
        0x00000739, 0x00000739, 0x00000739, 0x00000739, 0x0003001d, 0x0000074e, 0x0000009e, 0x0003001e,
        0x0000074f, 0x0000074e, 0x00040020, 0x00000750, 0x0000000c, 0x0000074f, 0x0004003b, 0x00000750,
        0x00000751, 0x0000000c, 0x0004002b, 0x00000006, 0x00000898, 0x00000021, 0x0004002b, 0x00000006,
        0x0000089a, 0x00000041, 0x0004002b, 0x00000006, 0x0000089c, 0x00000061, 0x00050036, 0x00000002,
        0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x00000094, 0x00000095,
        0x00000007, 0x0004003b, 0x00000094, 0x0000009a, 0x00000007, 0x0004003b, 0x000000a0, 0x000000a1,
        0x00000007, 0x0004003b, 0x000000a0, 0x000000a6, 0x00000007, 0x0004003b, 0x000000a0, 0x000000f6,
        0x00000007, 0x0004003b, 0x000000a0, 0x00000492, 0x00000007, 0x00050041, 0x0000002b, 0x0000002c,
        0x00000029, 0x0000002a, 0x0004003d, 0x00000006, 0x0000002d, 0x0000002c, 0x00050041, 0x0000002b,
        0x00000030, 0x0000002f, 0x0000002a, 0x0004003d, 0x00000006, 0x00000031, 0x00000030, 0x00050084,
        0x00000006, 0x00000033, 0x00000031, 0x00000032, 0x00050041, 0x0000002b, 0x00000036, 0x0000002f,
        0x00000035, 0x0004003d, 0x00000006, 0x00000037, 0x00000036, 0x00050041, 0x0000003f, 0x00000040,
        0x0000003d, 0x0000003e, 0x0004003d, 0x00000006, 0x00000041, 0x00000040, 0x00050086, 0x00000006,
        0x00000042, 0x00000037, 0x00000041, 0x00050084, 0x00000006, 0x00000046, 0x00000037, 0x00000045,
        0x00050041, 0x0000003f, 0x0000004b, 0x0000003d, 0x0000004a, 0x0004003d, 0x00000006, 0x0000004c,
        0x0000004b, 0x000500c7, 0x00000006, 0x0000004d, 0x0000004c, 0x00000035, 0x000500ab, 0x00000047,
        0x0000004e, 0x0000004d, 0x0000002a, 0x000500c2, 0x00000006, 0x00000052, 0x0000002d, 0x00000051,
        0x000500c7, 0x00000006, 0x00000056, 0x0000002d, 0x00000055, 0x00050080, 0x00000006, 0x0000005a,
        0x00000033, 0x00000052, 0x00050084, 0x00000006, 0x0000005d, 0x00000052, 0x00000045, 0x00050041,
        0x0000003f, 0x00000060, 0x0000003d, 0x00000014, 0x0004003d, 0x00000006, 0x00000061, 0x00000060,
        0x000500b0, 0x00000047, 0x00000062, 0x0000005a, 0x00000061, 0x00050041, 0x0000003f, 0x00000065,
        0x0000003d, 0x00000064, 0x0004003d, 0x00000006, 0x00000066, 0x00000065, 0x00050082, 0x00000006,
        0x00000067, 0x00000066, 0x00000035, 0x00050041, 0x0000003f, 0x0000006a, 0x0000003d, 0x00000069,
        0x0004003d, 0x00000006, 0x0000006b, 0x0000006a, 0x00050080, 0x00000006, 0x0000006d, 0x0000006b,
        0x0000005a, 0x0007000c, 0x00000006, 0x0000006f, 0x00000001, 0x00000026, 0x0000006d, 0x00000067,
        0x000500b0, 0x00000047, 0x00000074, 0x00000033, 0x00000061, 0x000300f7, 0x00000077, 0x00000000,
        0x000400fa, 0x00000074, 0x00000076, 0x00000083, 0x000200f8, 0x00000076, 0x00050080, 0x00000006,
        0x0000007b, 0x00000033, 0x00000032, 0x0007000c, 0x00000006, 0x0000007e, 0x00000001, 0x00000026,
        0x0000007b, 0x00000061, 0x00050080, 0x00000006, 0x0000007f, 0x0000006b, 0x0000007e, 0x0007000c,
        0x00000006, 0x00000082, 0x00000001, 0x00000026, 0x0000007f, 0x00000066, 0x000200f9, 0x00000077,
        0x000200f8, 0x00000083, 0x000200f9, 0x00000077, 0x000200f8, 0x00000077, 0x000700f5, 0x00000006,
        0x00000867, 0x00000082, 0x00000076, 0x0000002a, 0x00000083, 0x00050041, 0x0000003f, 0x00000088,
        0x0000003d, 0x00000087, 0x0004003d, 0x00000006, 0x00000089, 0x00000088, 0x00050084, 0x00000006,
        0x0000008a, 0x00000042, 0x00000089, 0x000200f9, 0x0000008c, 0x000200f8, 0x0000008c, 0x000700f5,
        0x00000006, 0x00000868, 0x0000002a, 0x00000077, 0x000000ab, 0x0000008d, 0x000500b0, 0x00000047,
        0x00000092, 0x00000868, 0x00000045, 0x000400f6, 0x0000008e, 0x0000008d, 0x00000000, 0x000400fa,
        0x00000092, 0x0000008d, 0x0000008e, 0x000200f8, 0x0000008d, 0x00050041, 0x00000098, 0x00000099,
        0x00000095, 0x00000868, 0x0003003e, 0x00000099, 0x00000097, 0x00050041, 0x00000098, 0x0000009d,
        0x0000009a, 0x00000868, 0x0003003e, 0x0000009d, 0x0000009c, 0x00050041, 0x000000a4, 0x000000a5,
        0x000000a1, 0x00000868, 0x0003003e, 0x000000a5, 0x000000a3, 0x00050041, 0x000000a4, 0x000000a8,
        0x000000a6, 0x00000868, 0x0003003e, 0x000000a8, 0x000000a3, 0x00050080, 0x00000006, 0x000000ab,
        0x00000868, 0x000000aa, 0x000200f9, 0x0000008c, 0x000200f8, 0x0000008e, 0x000300f7, 0x000000b0,
        0x00000000, 0x000400fa, 0x00000062, 0x000000af, 0x000000b9, 0x000200f8, 0x000000af, 0x00050041,
        0x0000003f, 0x000000b2, 0x0000003d, 0x000000aa, 0x0004003d, 0x00000006, 0x000000b3, 0x000000b2,
        0x00050084, 0x00000006, 0x000000b4, 0x0000005a, 0x000000b3, 0x00050080, 0x00000006, 0x000000b6,
        0x000000b4, 0x00000046, 0x00050084, 0x00000006, 0x000000b8, 0x000000b6, 0x000000b7, 0x000200f9,
        0x000000b0, 0x000200f8, 0x000000b9, 0x000200f9, 0x000000b0, 0x000200f8, 0x000000b0, 0x000700f5,
        0x00000006, 0x00000869, 0x000000b8, 0x000000af, 0x0000002a, 0x000000b9, 0x000500c7, 0x00000006,
        0x000000bd, 0x0000002d, 0x00000035, 0x000500c2, 0x00000006, 0x000000c0, 0x0000002d, 0x00000035,
        0x000500c7, 0x00000006, 0x000000c4, 0x000000c0, 0x000000c3, 0x00050084, 0x00000006, 0x000000c6,
        0x000000c4, 0x000000c5, 0x000500c2, 0x00000006, 0x000000c9, 0x000000c0, 0x000000c8, 0x00050080,
        0x00000006, 0x000000ca, 0x000000c6, 0x000000c9, 0x000500c7, 0x00000006, 0x000000ce, 0x0000002d,
        0x000000cd, 0x000500c2, 0x00000006, 0x000000d1, 0x0000002d, 0x00000045, 0x000500c7, 0x00000006,
        0x000000d5, 0x0000002d, 0x000000d4, 0x000500c2, 0x00000006, 0x000000d8, 0x0000002d, 0x000000c3,
        0x000500c2, 0x00000006, 0x000000db, 0x00000056, 0x000000c8, 0x00050084, 0x00000006, 0x000000de,
        0x00000056, 0x000000c8, 0x00050080, 0x00000006, 0x000000e1, 0x000000de, 0x00000035, 0x00050084,
        0x00000006, 0x000000e4, 0x00000056, 0x00000051, 0x000200f9, 0x000000e6, 0x000200f8, 0x000000e6,
        0x000700f5, 0x00000006, 0x0000086a, 0x0000002a, 0x000000b0, 0x000006f8, 0x000000e9, 0x000500b0,
        0x00000047, 0x000000ed, 0x0000086a, 0x00000867, 0x000400f6, 0x000000e8, 0x000000e9, 0x00000002,
        0x000400fa, 0x000000ed, 0x000000e7, 0x000000e8, 0x000200f8, 0x000000e7, 0x000200f9, 0x000000ef,
        0x000200f8, 0x000000ef, 0x000700f5, 0x00000006, 0x00000871, 0x0000002a, 0x000000e7, 0x000000fa,
        0x000000f0, 0x000500b0, 0x00000047, 0x000000f5, 0x00000871, 0x00000045, 0x000400f6, 0x000000f1,
        0x000000f0, 0x00000000, 0x000400fa, 0x000000f5, 0x000000f0, 0x000000f1, 0x000200f8, 0x000000f0,
        0x00050041, 0x000000a4, 0x000000f8, 0x000000f6, 0x00000871, 0x0003003e, 0x000000f8, 0x000000a3,
        0x00050080, 0x00000006, 0x000000fa, 0x00000871, 0x000000aa, 0x000200f9, 0x000000ef, 0x000200f8,
        0x000000f1, 0x000200f9, 0x000000fc, 0x000200f8, 0x000000fc, 0x000700f5, 0x00000006, 0x00000872,
        0x0000002a, 0x000000f1, 0x000003ea, 0x000000ff, 0x000500b0, 0x00000047, 0x00000102, 0x00000872,
        0x00000051, 0x000400f6, 0x000000fe, 0x000000ff, 0x00000002, 0x000400fa, 0x00000102, 0x000000fd,
        0x000000fe, 0x000200f8, 0x000000fd, 0x00050080, 0x00000006, 0x0000010f, 0x0000086a, 0x000000ce,
        0x0007000c, 0x00000006, 0x00000111, 0x00000001, 0x00000026, 0x0000010f, 0x00000067, 0x00050080,
        0x00000006, 0x00000112, 0x0000008a, 0x00000111, 0x00050084, 0x00000006, 0x00000113, 0x00000112,
        0x00000051, 0x00050080, 0x00000006, 0x00000116, 0x00000872, 0x000000d1, 0x00050080, 0x00000006,
        0x00000117, 0x00000113, 0x00000116, 0x00060041, 0x00000118, 0x00000119, 0x0000010b, 0x00000014,
        0x00000117, 0x0004003d, 0x00000008, 0x0000011a, 0x00000119, 0x00050041, 0x0000011b, 0x0000011c,
        0x00000106, 0x0000002d, 0x0003003e, 0x0000011c, 0x0000011a, 0x00050080, 0x00000006, 0x00000121,
        0x0000086a, 0x000000c0, 0x0007000c, 0x00000006, 0x00000123, 0x00000001, 0x00000026, 0x00000121,
        0x00000067, 0x00050080, 0x00000006, 0x00000124, 0x0000008a, 0x00000123, 0x00050084, 0x00000006,
        0x00000125, 0x00000124, 0x00000032, 0x00050084, 0x00000006, 0x0000012d, 0x000000bd, 0x0000012c,
        0x00050080, 0x00000006, 0x00000130, 0x0000012d, 0x000000ca, 0x00050084, 0x00000006, 0x00000138,
        0x00000872, 0x000000c8, 0x00050080, 0x00000006, 0x00000139, 0x00000125, 0x00000138, 0x00050080,
        0x00000006, 0x0000013b, 0x00000139, 0x000000bd, 0x00060041, 0x0000013c, 0x0000013d, 0x00000134,
        0x00000014, 0x0000013b, 0x0004003d, 0x00000126, 0x0000013e, 0x0000013d, 0x000500c6, 0x00000126,
        0x00000141, 0x0000013e, 0x00000140, 0x00050041, 0x00000142, 0x00000143, 0x0000012a, 0x00000130,
        0x0003003e, 0x00000143, 0x00000141, 0x00050080, 0x00000006, 0x00000146, 0x00000103, 0x0000012d,
        0x00050080, 0x00000006, 0x00000148, 0x00000146, 0x000000ca, 0x00050080, 0x00000006, 0x0000014b,
        0x00000872, 0x00000035, 0x00050084, 0x00000006, 0x0000014c, 0x0000014b, 0x000000c8, 0x00050080,
        0x00000006, 0x0000014d, 0x00000125, 0x0000014c, 0x00050080, 0x00000006, 0x0000014f, 0x0000014d,
        0x000000bd, 0x00060041, 0x0000013c, 0x00000150, 0x00000134, 0x00000014, 0x0000014f, 0x0004003d,
        0x00000126, 0x00000151, 0x00000150, 0x000500c6, 0x00000126, 0x00000152, 0x00000151, 0x00000140,
        0x00050041, 0x00000142, 0x00000153, 0x0000012a, 0x00000148, 0x0003003e, 0x00000153, 0x00000152,
        0x000400e0, 0x000000c8, 0x000000c8, 0x00000154, 0x000200f9, 0x00000156, 0x000200f8, 0x00000156,
        0x000700f5, 0x00000006, 0x00000889, 0x0000002a, 0x000000fd, 0x000003e8, 0x00000159, 0x000500b0,
        0x00000047, 0x0000015c, 0x00000889, 0x000000c8, 0x000400f6, 0x00000158, 0x00000159, 0x00000002,
        0x000400fa, 0x0000015c, 0x00000157, 0x00000158, 0x000200f8, 0x00000157, 0x00050080, 0x00000006,
        0x00000160, 0x00000872, 0x00000889, 0x00050084, 0x00000006, 0x00000163, 0x00000889, 0x0000012c,
        0x00050080, 0x00000006, 0x00000165, 0x00000163, 0x000000e4, 0x00050084, 0x00000006, 0x00000168,
        0x00000889, 0x00000103, 0x00050041, 0x0000011b, 0x0000016c, 0x00000106, 0x00000165, 0x0004003d,
        0x00000008, 0x0000016d, 0x0000016c, 0x00040073, 0x0000003a, 0x0000016e, 0x0000016d, 0x00050080,
        0x00000006, 0x00000170, 0x00000165, 0x00000035, 0x00050041, 0x0000011b, 0x00000171, 0x00000106,
        0x00000170, 0x0004003d, 0x00000008, 0x00000172, 0x00000171, 0x00040073, 0x0000003a, 0x00000173,
        0x00000172, 0x00050080, 0x00000006, 0x00000175, 0x00000165, 0x000000c8, 0x00050041, 0x0000011b,
        0x00000176, 0x00000106, 0x00000175, 0x0004003d, 0x00000008, 0x00000177, 0x00000176, 0x00040073,
        0x0000003a, 0x00000178, 0x00000177, 0x00050080, 0x00000006, 0x0000017a, 0x00000165, 0x000000c3,
        0x00050041, 0x0000011b, 0x0000017b, 0x00000106, 0x0000017a, 0x0004003d, 0x00000008, 0x0000017c,
        0x0000017b, 0x00040073, 0x0000003a, 0x0000017d, 0x0000017c, 0x00070050, 0x0000009e, 0x0000017e,
        0x0000016e, 0x00000173, 0x00000178, 0x0000017d, 0x00050080, 0x00000006, 0x00000184, 0x00000168,
        0x00000056, 0x00050041, 0x00000142, 0x00000185, 0x0000012a, 0x00000184, 0x0004003d, 0x00000126,
        0x00000186, 0x00000185, 0x00050080, 0x00000006, 0x00000189, 0x00000168, 0x0000012c, 0x00050080,
        0x00000006, 0x0000018b, 0x00000189, 0x00000056, 0x00050041, 0x00000142, 0x0000018c, 0x0000012a,
        0x0000018b, 0x0004003d, 0x00000126, 0x0000018d, 0x0000018c, 0x00050080, 0x00000006, 0x00000190,
        0x00000168, 0x000000c5, 0x00050080, 0x00000006, 0x00000192, 0x00000190, 0x00000056, 0x00050041,
        0x00000142, 0x00000193, 0x0000012a, 0x00000192, 0x0004003d, 0x00000126, 0x00000194, 0x00000193,
        0x00050080, 0x00000006, 0x00000198, 0x00000168, 0x00000197, 0x00050080, 0x00000006, 0x0000019a,
        0x00000198, 0x00000056, 0x00050041, 0x00000142, 0x0000019b, 0x0000012a, 0x0000019a, 0x0004003d,
        0x00000126, 0x0000019c, 0x0000019b, 0x00050080, 0x00000006, 0x000001a0, 0x00000168, 0x0000019f,
        0x00050080, 0x00000006, 0x000001a2, 0x000001a0, 0x00000056, 0x00050041, 0x00000142, 0x000001a3,
        0x0000012a, 0x000001a2, 0x0004003d, 0x00000126, 0x000001a4, 0x000001a3, 0x00050080, 0x00000006,
        0x000001a8, 0x00000168, 0x000001a7, 0x00050080, 0x00000006, 0x000001aa, 0x000001a8, 0x00000056,
        0x00050041, 0x00000142, 0x000001ab, 0x0000012a, 0x000001aa, 0x0004003d, 0x00000126, 0x000001ac,
        0x000001ab, 0x00050080, 0x00000006, 0x000001b0, 0x00000168, 0x000001af, 0x00050080, 0x00000006,
        0x000001b2, 0x000001b0, 0x00000056, 0x00050041, 0x00000142, 0x000001b3, 0x0000012a, 0x000001b2,
        0x0004003d, 0x00000126, 0x000001b4, 0x000001b3, 0x00050080, 0x00000006, 0x000001b8, 0x00000168,
        0x000001b7, 0x00050080, 0x00000006, 0x000001ba, 0x000001b8, 0x00000056, 0x00050041, 0x00000142,
        0x000001bb, 0x0000012a, 0x000001ba, 0x0004003d, 0x00000126, 0x000001bc, 0x000001bb, 0x000200f9,
        0x000001be, 0x000200f8, 0x000001be, 0x000700f5, 0x00000006, 0x0000088b, 0x0000002a, 0x00000157,
        0x000003e6, 0x000001bf, 0x000500b0, 0x00000047, 0x000001c4, 0x0000088b, 0x00000045, 0x000400f6,
        0x000001c0, 0x000001bf, 0x00000000, 0x000400fa, 0x000001c4, 0x000001bf, 0x000001c0, 0x000200f8,
        0x000001bf, 0x00050084, 0x00000006, 0x000001c8, 0x0000088b, 0x000000b7, 0x00050080, 0x00000006,
        0x000001c9, 0x00000869, 0x000001c8, 0x00050084, 0x00000006, 0x000001cc, 0x00000160, 0x000001cb,
        0x00050080, 0x00000006, 0x000001cd, 0x000001c9, 0x000001cc, 0x00060041, 0x0000013c, 0x000001d5,
        0x000001d2, 0x00000014, 0x000001cd, 0x0004003d, 0x00000126, 0x000001d6, 0x000001d5, 0x00050080,
        0x00000006, 0x000001d9, 0x000001cd, 0x00000035, 0x00060041, 0x0000013c, 0x000001da, 0x000001d2,
        0x00000014, 0x000001d9, 0x0004003d, 0x00000126, 0x000001db, 0x000001da, 0x00050080, 0x00000006,
        0x000001de, 0x000001cd, 0x000000c8, 0x00060041, 0x0000013c, 0x000001df, 0x000001d2, 0x00000014,
        0x000001de, 0x0004003d, 0x00000126, 0x000001e0, 0x000001df, 0x00050080, 0x00000006, 0x000001e3,
        0x000001cd, 0x000000c3, 0x00060041, 0x0000013c, 0x000001e4, 0x000001d2, 0x00000014, 0x000001e3,
        0x0004003d, 0x00000126, 0x000001e5, 0x000001e4, 0x00050080, 0x00000006, 0x000001e8, 0x000001cd,
        0x00000051, 0x00060041, 0x0000013c, 0x000001e9, 0x000001d2, 0x00000014, 0x000001e8, 0x0004003d,
        0x00000126, 0x000001ea, 0x000001e9, 0x00050051, 0x00000006, 0x000001ed, 0x000001ea, 0x00000000,
        0x0004007c, 0x0000003a, 0x000001ee, 0x000001ed, 0x00050051, 0x00000006, 0x000001f1, 0x000001ea,
        0x00000001, 0x0004007c, 0x0000000e, 0x000001f2, 0x000001f1, 0x00050051, 0x00000006, 0x000001f5,
        0x000001ea, 0x00000002, 0x0004007c, 0x0000000e, 0x000001f6, 0x000001f5, 0x00050051, 0x00000006,
        0x00000200, 0x000001d6, 0x00000000, 0x0004007c, 0x0000000e, 0x00000201, 0x00000200, 0x00050051,
        0x00000006, 0x00000203, 0x00000186, 0x00000000, 0x00071167, 0x0000000e, 0x00000205, 0x00000201,
        0x00000203, 0x000001f2, 0x00000000, 0x00050051, 0x00000006, 0x00000207, 0x000001d6, 0x00000001,
        0x0004007c, 0x0000000e, 0x00000208, 0x00000207, 0x00050051, 0x00000006, 0x0000020a, 0x00000186,
        0x00000001, 0x00071167, 0x0000000e, 0x0000020c, 0x00000208, 0x0000020a, 0x00000205, 0x00000000,
        0x00050051, 0x00000006, 0x0000020e, 0x000001d6, 0x00000002, 0x0004007c, 0x0000000e, 0x0000020f,
        0x0000020e, 0x00050051, 0x00000006, 0x00000211, 0x00000186, 0x00000002, 0x00071167, 0x0000000e,
        0x00000213, 0x0000020f, 0x00000211, 0x0000020c, 0x00000000, 0x00050051, 0x00000006, 0x00000215,
        0x000001d6, 0x00000003, 0x0004007c, 0x0000000e, 0x00000216, 0x00000215, 0x00050051, 0x00000006,
        0x00000218, 0x00000186, 0x00000003, 0x00071167, 0x0000000e, 0x0000021a, 0x00000216, 0x00000218,
        0x00000213, 0x00000000, 0x00050051, 0x00000006, 0x0000021c, 0x000001db, 0x00000000, 0x0004007c,
        0x0000000e, 0x0000021d, 0x0000021c, 0x00050051, 0x00000006, 0x0000021f, 0x0000018d, 0x00000000,
        0x00071167, 0x0000000e, 0x00000221, 0x0000021d, 0x0000021f, 0x0000021a, 0x00000000, 0x00050051,
        0x00000006, 0x00000223, 0x000001db, 0x00000001, 0x0004007c, 0x0000000e, 0x00000224, 0x00000223,
        0x00050051, 0x00000006, 0x00000226, 0x0000018d, 0x00000001, 0x00071167, 0x0000000e, 0x00000228,
        0x00000224, 0x00000226, 0x00000221, 0x00000000, 0x00050051, 0x00000006, 0x0000022a, 0x000001db,
        0x00000002, 0x0004007c, 0x0000000e, 0x0000022b, 0x0000022a, 0x00050051, 0x00000006, 0x0000022d,
        0x0000018d, 0x00000002, 0x00071167, 0x0000000e, 0x0000022f, 0x0000022b, 0x0000022d, 0x00000228,
        0x00000000, 0x00050051, 0x00000006, 0x00000231, 0x000001db, 0x00000003, 0x0004007c, 0x0000000e,
        0x00000232, 0x00000231, 0x00050051, 0x00000006, 0x00000234, 0x0000018d, 0x00000003, 0x00071167,
        0x0000000e, 0x00000236, 0x00000232, 0x00000234, 0x0000022f, 0x00000000, 0x00050051, 0x00000006,
        0x0000023b, 0x00000194, 0x00000000, 0x00071167, 0x0000000e, 0x0000023d, 0x00000201, 0x0000023b,
        0x000001f2, 0x00000000, 0x00050051, 0x00000006, 0x00000242, 0x00000194, 0x00000001, 0x00071167,
        0x0000000e, 0x00000244, 0x00000208, 0x00000242, 0x0000023d, 0x00000000, 0x00050051, 0x00000006,
        0x00000249, 0x00000194, 0x00000002, 0x00071167, 0x0000000e, 0x0000024b, 0x0000020f, 0x00000249,
        0x00000244, 0x00000000, 0x00050051, 0x00000006, 0x00000250, 0x00000194, 0x00000003, 0x00071167,
        0x0000000e, 0x00000252, 0x00000216, 0x00000250, 0x0000024b, 0x00000000, 0x00050051, 0x00000006,
        0x00000257, 0x0000019c, 0x00000000, 0x00071167, 0x0000000e, 0x00000259, 0x0000021d, 0x00000257,
        0x00000252, 0x00000000, 0x00050051, 0x00000006, 0x0000025e, 0x0000019c, 0x00000001, 0x00071167,
        0x0000000e, 0x00000260, 0x00000224, 0x0000025e, 0x00000259, 0x00000000, 0x00050051, 0x00000006,
        0x00000265, 0x0000019c, 0x00000002, 0x00071167, 0x0000000e, 0x00000267, 0x0000022b, 0x00000265,
        0x00000260, 0x00000000, 0x00050051, 0x00000006, 0x0000026c, 0x0000019c, 0x00000003, 0x00071167,
        0x0000000e, 0x0000026e, 0x00000232, 0x0000026c, 0x00000267, 0x00000000, 0x00050051, 0x00000006,
        0x00000273, 0x000001a4, 0x00000000, 0x00071167, 0x0000000e, 0x00000275, 0x00000201, 0x00000273,
        0x000001f2, 0x00000000, 0x00050051, 0x00000006, 0x0000027a, 0x000001a4, 0x00000001, 0x00071167,
        0x0000000e, 0x0000027c, 0x00000208, 0x0000027a, 0x00000275, 0x00000000, 0x00050051, 0x00000006,
        0x00000281, 0x000001a4, 0x00000002, 0x00071167, 0x0000000e, 0x00000283, 0x0000020f, 0x00000281,
        0x0000027c, 0x00000000, 0x00050051, 0x00000006, 0x00000288, 0x000001a4, 0x00000003, 0x00071167,
        0x0000000e, 0x0000028a, 0x00000216, 0x00000288, 0x00000283, 0x00000000, 0x00050051, 0x00000006,
        0x0000028f, 0x000001ac, 0x00000000, 0x00071167, 0x0000000e, 0x00000291, 0x0000021d, 0x0000028f,
        0x0000028a, 0x00000000, 0x00050051, 0x00000006, 0x00000296, 0x000001ac, 0x00000001, 0x00071167,
        0x0000000e, 0x00000298, 0x00000224, 0x00000296, 0x00000291, 0x00000000, 0x00050051, 0x00000006,
        0x0000029d, 0x000001ac, 0x00000002, 0x00071167, 0x0000000e, 0x0000029f, 0x0000022b, 0x0000029d,
        0x00000298, 0x00000000, 0x00050051, 0x00000006, 0x000002a4, 0x000001ac, 0x00000003, 0x00071167,
        0x0000000e, 0x000002a6, 0x00000232, 0x000002a4, 0x0000029f, 0x00000000, 0x00050051, 0x00000006,
        0x000002ab, 0x000001b4, 0x00000000, 0x00071167, 0x0000000e, 0x000002ad, 0x00000201, 0x000002ab,
        0x000001f2, 0x00000000, 0x00050051, 0x00000006, 0x000002b2, 0x000001b4, 0x00000001, 0x00071167,
        0x0000000e, 0x000002b4, 0x00000208, 0x000002b2, 0x000002ad, 0x00000000, 0x00050051, 0x00000006,
        0x000002b9, 0x000001b4, 0x00000002, 0x00071167, 0x0000000e, 0x000002bb, 0x0000020f, 0x000002b9,
        0x000002b4, 0x00000000, 0x00050051, 0x00000006, 0x000002c0, 0x000001b4, 0x00000003, 0x00071167,
        0x0000000e, 0x000002c2, 0x00000216, 0x000002c0, 0x000002bb, 0x00000000, 0x00050051, 0x00000006,
        0x000002c7, 0x000001bc, 0x00000000, 0x00071167, 0x0000000e, 0x000002c9, 0x0000021d, 0x000002c7,
        0x000002c2, 0x00000000, 0x00050051, 0x00000006, 0x000002ce, 0x000001bc, 0x00000001, 0x00071167,
        0x0000000e, 0x000002d0, 0x00000224, 0x000002ce, 0x000002c9, 0x00000000, 0x00050051, 0x00000006,
        0x000002d5, 0x000001bc, 0x00000002, 0x00071167, 0x0000000e, 0x000002d7, 0x0000022b, 0x000002d5,
        0x000002d0, 0x00000000, 0x00050051, 0x00000006, 0x000002dc, 0x000001bc, 0x00000003, 0x00071167,
        0x0000000e, 0x000002de, 0x00000232, 0x000002dc, 0x000002d7, 0x00000000, 0x00050051, 0x00000006,
        0x000002e8, 0x000001e0, 0x00000000, 0x0004007c, 0x0000000e, 0x000002e9, 0x000002e8, 0x00071167,
        0x0000000e, 0x000002ed, 0x000002e9, 0x00000203, 0x000001f6, 0x00000000, 0x00050051, 0x00000006,
        0x000002ef, 0x000001e0, 0x00000001, 0x0004007c, 0x0000000e, 0x000002f0, 0x000002ef, 0x00071167,
        0x0000000e, 0x000002f4, 0x000002f0, 0x0000020a, 0x000002ed, 0x00000000, 0x00050051, 0x00000006,
        0x000002f6, 0x000001e0, 0x00000002, 0x0004007c, 0x0000000e, 0x000002f7, 0x000002f6, 0x00071167,
        0x0000000e, 0x000002fb, 0x000002f7, 0x00000211, 0x000002f4, 0x00000000, 0x00050051, 0x00000006,
        0x000002fd, 0x000001e0, 0x00000003, 0x0004007c, 0x0000000e, 0x000002fe, 0x000002fd, 0x00071167,
        0x0000000e, 0x00000302, 0x000002fe, 0x00000218, 0x000002fb, 0x00000000, 0x00050051, 0x00000006,
        0x00000304, 0x000001e5, 0x00000000, 0x0004007c, 0x0000000e, 0x00000305, 0x00000304, 0x00071167,
        0x0000000e, 0x00000309, 0x00000305, 0x0000021f, 0x00000302, 0x00000000, 0x00050051, 0x00000006,
        0x0000030b, 0x000001e5, 0x00000001, 0x0004007c, 0x0000000e, 0x0000030c, 0x0000030b, 0x00071167,
        0x0000000e, 0x00000310, 0x0000030c, 0x00000226, 0x00000309, 0x00000000, 0x00050051, 0x00000006,
        0x00000312, 0x000001e5, 0x00000002, 0x0004007c, 0x0000000e, 0x00000313, 0x00000312, 0x00071167,
        0x0000000e, 0x00000317, 0x00000313, 0x0000022d, 0x00000310, 0x00000000, 0x00050051, 0x00000006,
        0x00000319, 0x000001e5, 0x00000003, 0x0004007c, 0x0000000e, 0x0000031a, 0x00000319, 0x00071167,
        0x0000000e, 0x0000031e, 0x0000031a, 0x00000234, 0x00000317, 0x00000000, 0x00071167, 0x0000000e,
        0x00000325, 0x000002e9, 0x0000023b, 0x000001f6, 0x00000000, 0x00071167, 0x0000000e, 0x0000032c,
        0x000002f0, 0x00000242, 0x00000325, 0x00000000, 0x00071167, 0x0000000e, 0x00000333, 0x000002f7,
        0x00000249, 0x0000032c, 0x00000000, 0x00071167, 0x0000000e, 0x0000033a, 0x000002fe, 0x00000250,
        0x00000333, 0x00000000, 0x00071167, 0x0000000e, 0x00000341, 0x00000305, 0x00000257, 0x0000033a,
        0x00000000, 0x00071167, 0x0000000e, 0x00000348, 0x0000030c, 0x0000025e, 0x00000341, 0x00000000,
        0x00071167, 0x0000000e, 0x0000034f, 0x00000313, 0x00000265, 0x00000348, 0x00000000, 0x00071167,
        0x0000000e, 0x00000356, 0x0000031a, 0x0000026c, 0x0000034f, 0x00000000, 0x00071167, 0x0000000e,
        0x0000035d, 0x000002e9, 0x00000273, 0x000001f6, 0x00000000, 0x00071167, 0x0000000e, 0x00000364,
        0x000002f0, 0x0000027a, 0x0000035d, 0x00000000, 0x00071167, 0x0000000e, 0x0000036b, 0x000002f7,
        0x00000281, 0x00000364, 0x00000000, 0x00071167, 0x0000000e, 0x00000372, 0x000002fe, 0x00000288,
        0x0000036b, 0x00000000, 0x00071167, 0x0000000e, 0x00000379, 0x00000305, 0x0000028f, 0x00000372,
        0x00000000, 0x00071167, 0x0000000e, 0x00000380, 0x0000030c, 0x00000296, 0x00000379, 0x00000000,
        0x00071167, 0x0000000e, 0x00000387, 0x00000313, 0x0000029d, 0x00000380, 0x00000000, 0x00071167,
        0x0000000e, 0x0000038e, 0x0000031a, 0x000002a4, 0x00000387, 0x00000000, 0x00071167, 0x0000000e,
        0x00000395, 0x000002e9, 0x000002ab, 0x000001f6, 0x00000000, 0x00071167, 0x0000000e, 0x0000039c,
        0x000002f0, 0x000002b2, 0x00000395, 0x00000000, 0x00071167, 0x0000000e, 0x000003a3, 0x000002f7,
        0x000002b9, 0x0000039c, 0x00000000, 0x00071167, 0x0000000e, 0x000003aa, 0x000002fe, 0x000002c0,
        0x000003a3, 0x00000000, 0x00071167, 0x0000000e, 0x000003b1, 0x00000305, 0x000002c7, 0x000003aa,
        0x00000000, 0x00071167, 0x0000000e, 0x000003b8, 0x0000030c, 0x000002ce, 0x000003b1, 0x00000000,
        0x00071167, 0x0000000e, 0x000003bf, 0x00000313, 0x000002d5, 0x000003b8, 0x00000000, 0x00071167,
        0x0000000e, 0x000003c6, 0x0000031a, 0x000002dc, 0x000003bf, 0x00000000, 0x0004006f, 0x0000003a,
        0x000003c9, 0x00000236, 0x0004006f, 0x0000003a, 0x000003cb, 0x0000026e, 0x0004006f, 0x0000003a,
        0x000003cd, 0x000002a6, 0x0004006f, 0x0000003a, 0x000003cf, 0x000002de, 0x00070050, 0x0000009e,
        0x000003d0, 0x000003c9, 0x000003cb, 0x000003cd, 0x000003cf, 0x0004006f, 0x0000003a, 0x000003d2,
        0x0000031e, 0x0004006f, 0x0000003a, 0x000003d4, 0x00000356, 0x0004006f, 0x0000003a, 0x000003d6,
        0x0000038e, 0x0004006f, 0x0000003a, 0x000003d8, 0x000003c6, 0x00070050, 0x0000009e, 0x000003d9,
        0x000003d2, 0x000003d4, 0x000003d6, 0x000003d8, 0x0005008e, 0x0000009e, 0x000003db, 0x000003d9,
        0x000003da, 0x00050081, 0x0000009e, 0x000003dc, 0x000003d0, 0x000003db, 0x0005008e, 0x0000009e,
        0x000003df, 0x0000017e, 0x000001ee, 0x00050085, 0x0000009e, 0x000003e0, 0x000003dc, 0x000003df,
        0x00050041, 0x000000a4, 0x000003e1, 0x000000f6, 0x0000088b, 0x0004003d, 0x0000009e, 0x000003e2,
        0x000003e1, 0x00050081, 0x0000009e, 0x000003e3, 0x000003e2, 0x000003e0, 0x0003003e, 0x000003e1,
        0x000003e3, 0x00050080, 0x00000006, 0x000003e6, 0x0000088b, 0x000000aa, 0x000200f9, 0x000001be,
        0x000200f8, 0x000001c0, 0x000200f9, 0x00000159, 0x000200f8, 0x00000159, 0x00050080, 0x00000006,
        0x000003e8, 0x00000889, 0x000000aa, 0x000200f9, 0x00000156, 0x000200f8, 0x00000158, 0x000400e0,
        0x000000c8, 0x000000c8, 0x00000154, 0x000200f9, 0x000000ff, 0x000200f8, 0x000000ff, 0x00050080,
        0x00000006, 0x000003ea, 0x00000872, 0x000000c8, 0x000200f9, 0x000000fc, 0x000200f8, 0x000000fe,
        0x00050080, 0x00000006, 0x000003ee, 0x0000086a, 0x000000e4, 0x000300f7, 0x000003f4, 0x00000000,
        0x000400fa, 0x00000062, 0x000003f3, 0x000003f4, 0x000200f8, 0x000003f3, 0x000500b2, 0x00000047,
        0x000003f8, 0x000003ee, 0x0000006f, 0x000200f9, 0x000003f4, 0x000200f8, 0x000003f4, 0x000700f5,
        0x00000047, 0x000003f9, 0x00000062, 0x000000fe, 0x000003f8, 0x000003f3, 0x000300f7, 0x000003fc,
        0x00000000, 0x000400fa, 0x00000062, 0x000003fb, 0x000003fc, 0x000200f8, 0x000003fb, 0x00050080,
        0x00000006, 0x000003fe, 0x000003ee, 0x00000035, 0x000500b2, 0x00000047, 0x00000400, 0x000003fe,
        0x0000006f, 0x000200f9, 0x000003fc, 0x000200f8, 0x000003fc, 0x000700f5, 0x00000047, 0x00000401,
        0x00000062, 0x000003f4, 0x00000400, 0x000003fb, 0x000300f7, 0x00000404, 0x00000000, 0x000400fa,
        0x00000062, 0x00000403, 0x00000404, 0x000200f8, 0x00000403, 0x00050080, 0x00000006, 0x00000406,
        0x000003ee, 0x000000c8, 0x000500b2, 0x00000047, 0x00000408, 0x00000406, 0x0000006f, 0x000200f9,
        0x00000404, 0x000200f8, 0x00000404, 0x000700f5, 0x00000047, 0x00000409, 0x00000062, 0x000003fc,
        0x00000408, 0x00000403, 0x000300f7, 0x0000040c, 0x00000000, 0x000400fa, 0x00000062, 0x0000040b,
        0x0000040c, 0x000200f8, 0x0000040b, 0x00050080, 0x00000006, 0x0000040e, 0x000003ee, 0x000000c3,
        0x000500b2, 0x00000047, 0x00000410, 0x0000040e, 0x0000006f, 0x000200f9, 0x0000040c, 0x000200f8,
        0x0000040c, 0x000700f5, 0x00000047, 0x00000411, 0x00000062, 0x00000404, 0x00000410, 0x0000040b,
        0x00070050, 0x000003ef, 0x00000412, 0x000003f9, 0x00000401, 0x00000409, 0x00000411, 0x000200f9,
        0x00000414, 0x000200f8, 0x00000414, 0x000700f5, 0x00000006, 0x00000875, 0x0000002a, 0x0000040c,
        0x00000497, 0x00000417, 0x000500b0, 0x00000047, 0x0000041a, 0x00000875, 0x00000045, 0x000400f6,
        0x00000416, 0x00000417, 0x00000000, 0x000400fa, 0x0000041a, 0x00000415, 0x00000416, 0x000200f8,
        0x00000415, 0x00050041, 0x000000a4, 0x0000041e, 0x000000f6, 0x00000875, 0x0004003d, 0x0000009e,
        0x0000041f, 0x0000041e, 0x000600a9, 0x0000009e, 0x00000421, 0x00000412, 0x0000041f, 0x0000041c,
        0x00050051, 0x0000003a, 0x00000424, 0x00000421, 0x00000000, 0x00050051, 0x0000003a, 0x00000426,
        0x00000421, 0x00000001, 0x0007000c, 0x0000003a, 0x00000427, 0x00000001, 0x00000028, 0x00000424,
        0x00000426, 0x00050051, 0x0000003a, 0x00000429, 0x00000421, 0x00000002, 0x00050051, 0x0000003a,
        0x0000042b, 0x00000421, 0x00000003, 0x0007000c, 0x0000003a, 0x0000042c, 0x00000001, 0x00000028,
        0x00000429, 0x0000042b, 0x0007000c, 0x0000003a, 0x0000042d, 0x00000001, 0x00000028, 0x00000427,
        0x0000042c, 0x0006015a, 0x0000003a, 0x00000430, 0x000000c3, 0x0000042d, 0x00000035, 0x0007000c,
        0x0000003a, 0x00000431, 0x00000001, 0x00000028, 0x0000042d, 0x00000430, 0x0006015a, 0x0000003a,
        0x00000434, 0x000000c3, 0x00000431, 0x000000c8, 0x0007000c, 0x0000003a, 0x00000435, 0x00000001,
        0x00000028, 0x00000431, 0x00000434, 0x0006015a, 0x0000003a, 0x00000438, 0x000000c3, 0x00000435,
        0x00000051, 0x0007000c, 0x0000003a, 0x00000439, 0x00000001, 0x00000028, 0x00000435, 0x00000438,
        0x0006015a, 0x0000003a, 0x0000043c, 0x000000c3, 0x00000439, 0x00000032, 0x0007000c, 0x0000003a,
        0x0000043d, 0x00000001, 0x00000028, 0x00000439, 0x0000043c, 0x00050041, 0x00000098, 0x00000440,
        0x00000095, 0x00000875, 0x0004003d, 0x0000003a, 0x00000441, 0x00000440, 0x0007000c, 0x0000003a,
        0x00000445, 0x00000001, 0x00000028, 0x00000441, 0x0000043d, 0x000500ba, 0x00000047, 0x00000449,
        0x00000441, 0x00000448, 0x000500ba, 0x00000047, 0x0000044b, 0x00000445, 0x00000448, 0x000500a7,
        0x00000047, 0x0000044c, 0x00000449, 0x0000044b, 0x000300f7, 0x0000044f, 0x00000000, 0x000400fa,
        0x0000044c, 0x0000044e, 0x00000454, 0x000200f8, 0x0000044e, 0x00050083, 0x0000003a, 0x00000452,
        0x00000441, 0x00000445, 0x0006000c, 0x0000003a, 0x00000453, 0x00000001, 0x0000001b, 0x00000452,
        0x000200f9, 0x0000044f, 0x000200f8, 0x00000454, 0x000200f9, 0x0000044f, 0x000200f8, 0x0000044f,
        0x000700f5, 0x0000003a, 0x00000887, 0x00000453, 0x0000044e, 0x0000009c, 0x00000454, 0x00070050,
        0x0000009e, 0x00000459, 0x00000445, 0x00000445, 0x00000445, 0x00000445, 0x00050083, 0x0000009e,
        0x0000045a, 0x00000421, 0x00000459, 0x0006000c, 0x0000009e, 0x0000045b, 0x00000001, 0x0000001b,
        0x0000045a, 0x000600a9, 0x0000009e, 0x0000045d, 0x00000412, 0x0000045b, 0x000000a3, 0x00050051,
        0x0000003a, 0x00000460, 0x0000045d, 0x00000000, 0x00050051, 0x0000003a, 0x00000462, 0x0000045d,
        0x00000001, 0x00050081, 0x0000003a, 0x00000463, 0x00000460, 0x00000462, 0x00050051, 0x0000003a,
        0x00000465, 0x0000045d, 0x00000002, 0x00050081, 0x0000003a, 0x00000466, 0x00000463, 0x00000465,
        0x00050051, 0x0000003a, 0x00000468, 0x0000045d, 0x00000003, 0x00050081, 0x0000003a, 0x00000469,
        0x00000466, 0x00000468, 0x0006015a, 0x0000003a, 0x0000046b, 0x000000c3, 0x00000469, 0x00000035,
        0x00050081, 0x0000003a, 0x0000046d, 0x00000469, 0x0000046b, 0x0006015a, 0x0000003a, 0x0000046f,
        0x000000c3, 0x0000046d, 0x000000c8, 0x00050081, 0x0000003a, 0x00000471, 0x0000046d, 0x0000046f,
        0x0006015a, 0x0000003a, 0x00000473, 0x000000c3, 0x00000471, 0x00000051, 0x00050081, 0x0000003a,
        0x00000475, 0x00000471, 0x00000473, 0x0006015a, 0x0000003a, 0x00000477, 0x000000c3, 0x00000475,
        0x00000032, 0x00050081, 0x0000003a, 0x00000479, 0x00000475, 0x00000477, 0x0003003e, 0x00000440,
        0x00000445, 0x00050041, 0x00000098, 0x0000047f, 0x0000009a, 0x00000875, 0x0004003d, 0x0000003a,
        0x00000480, 0x0000047f, 0x00050085, 0x0000003a, 0x00000482, 0x00000480, 0x00000887, 0x00050081,
        0x0000003a, 0x00000484, 0x00000482, 0x00000479, 0x0003003e, 0x0000047f, 0x00000484, 0x00050041,
        0x000000a4, 0x00000488, 0x000000a1, 0x00000875, 0x0004003d, 0x0000009e, 0x00000489, 0x00000488,
        0x0005008e, 0x0000009e, 0x0000048a, 0x00000489, 0x00000887, 0x0003003e, 0x00000488, 0x0000048a,
        0x00050041, 0x000000a4, 0x0000048e, 0x000000a6, 0x00000875, 0x0004003d, 0x0000009e, 0x0000048f,
        0x0000048e, 0x0005008e, 0x0000009e, 0x00000490, 0x0000048f, 0x00000887, 0x0003003e, 0x0000048e,
        0x00000490, 0x00050041, 0x000000a4, 0x00000495, 0x00000492, 0x00000875, 0x0003003e, 0x00000495,
        0x0000045d, 0x000200f9, 0x00000417, 0x000200f8, 0x00000417, 0x00050080, 0x00000006, 0x00000497,
        0x00000875, 0x000000aa, 0x000200f9, 0x00000414, 0x000200f8, 0x00000416, 0x000200f9, 0x00000499,
        0x000200f8, 0x00000499, 0x000700f5, 0x00000006, 0x00000876, 0x0000002a, 0x00000416, 0x000006f6,
        0x0000049c, 0x000500b0, 0x00000047, 0x0000049f, 0x00000876, 0x000000c8, 0x000400f6, 0x0000049b,
        0x0000049c, 0x00000002, 0x000400fa, 0x0000049f, 0x0000049a, 0x0000049b, 0x000200f8, 0x0000049a,
        0x00050084, 0x00000006, 0x000004a3, 0x00000876, 0x0000019f, 0x00050080, 0x00000006, 0x000004a4,
        0x0000086a, 0x000004a3, 0x000500ae, 0x00000047, 0x000004a7, 0x000004a4, 0x00000867, 0x000300f7,
        0x000004a9, 0x00000000, 0x000400fa, 0x000004a7, 0x000004a8, 0x000004a9, 0x000200f8, 0x000004a8,
        0x000200f9, 0x0000049b, 0x000200f8, 0x000004a9, 0x000500c2, 0x00000006, 0x000004ac, 0x00000056,
        0x000000c3, 0x000500aa, 0x00000047, 0x000004ae, 0x000004ac, 0x00000876, 0x000300f7, 0x000004b0,
        0x00000000, 0x000400fa, 0x000004ae, 0x000004af, 0x000004b0, 0x000200f8, 0x000004af, 0x000200f9,
        0x000004b5, 0x000200f8, 0x000004b5, 0x000700f5, 0x00000006, 0x0000087d, 0x0000002a, 0x000004af,
        0x000004c8, 0x000004b6, 0x000500b0, 0x00000047, 0x000004bb, 0x0000087d, 0x00000045, 0x000400f6,
        0x000004b7, 0x000004b6, 0x00000000, 0x000400fa, 0x000004bb, 0x000004b6, 0x000004b7, 0x000200f8,
        0x000004b6, 0x00050080, 0x00000006, 0x000004be, 0x0000005d, 0x0000087d, 0x00050084, 0x00000006,
        0x000004bf, 0x000004be, 0x00000032, 0x00050080, 0x00000006, 0x000004c1, 0x000004bf, 0x000000d5,
        0x00050041, 0x000000a4, 0x000004c3, 0x00000492, 0x0000087d, 0x0004003d, 0x0000009e, 0x000004c4,
        0x000004c3, 0x0004007c, 0x00000126, 0x000004c5, 0x000004c4, 0x00050041, 0x00000142, 0x000004c6,
        0x0000012a, 0x000004c1, 0x0003003e, 0x000004c6, 0x000004c5, 0x00050080, 0x00000006, 0x000004c8,
        0x0000087d, 0x000000aa, 0x000200f9, 0x000004b5, 0x000200f8, 0x000004b7, 0x000200f9, 0x000004b0,
        0x000200f8, 0x000004b0, 0x000500c2, 0x00000006, 0x000004cb, 0x0000002d, 0x000000c8, 0x000500c7,
        0x00000006, 0x000004ce, 0x0000002d, 0x000000c3, 0x00050084, 0x00000006, 0x000004d0, 0x000004ce,
        0x0000019f, 0x00050080, 0x00000006, 0x000004d2, 0x000004d0, 0x000004cb, 0x00050080, 0x00000006,
        0x000004da, 0x000004a4, 0x000004cb, 0x0007000c, 0x00000006, 0x000004dc, 0x00000001, 0x00000026,
        0x000004da, 0x00000067, 0x00050080, 0x00000006, 0x000004dd, 0x0000008a, 0x000004dc, 0x00050084,
        0x00000006, 0x000004de, 0x000004dd, 0x00000051, 0x00050080, 0x00000006, 0x000004e0, 0x000004de,
        0x000004ce, 0x00060041, 0x00000118, 0x000004e1, 0x000004d6, 0x00000014, 0x000004e0, 0x0004003d,
        0x00000008, 0x000004e2, 0x000004e1, 0x00050041, 0x0000011b, 0x000004e3, 0x00000106, 0x000004d2,
        0x0003003e, 0x000004e3, 0x000004e2, 0x000200f9, 0x000004e5, 0x000200f8, 0x000004e5, 0x000700f5,
        0x00000006, 0x0000087e, 0x0000002a, 0x000004b0, 0x00000534, 0x000004e8, 0x000500b0, 0x00000047,
        0x000004eb, 0x0000087e, 0x000000c8, 0x000400f6, 0x000004e7, 0x000004e8, 0x00000000, 0x000400fa,
        0x000004eb, 0x000004e6, 0x000004e7, 0x000200f8, 0x000004e6, 0x00050084, 0x00000006, 0x000004ef,
        0x0000087e, 0x000000c5, 0x00050080, 0x00000006, 0x000004f0, 0x000000d8, 0x000004ef, 0x00050080,
        0x00000006, 0x000004f4, 0x000004a4, 0x000004f0, 0x000500b0, 0x00000047, 0x000004f9, 0x000004f4,
        0x00000066, 0x000300f7, 0x000004fc, 0x00000000, 0x000400fa, 0x000004f9, 0x000004fb, 0x00000509,
        0x000200f8, 0x000004fb, 0x00050080, 0x00000006, 0x00000503, 0x0000008a, 0x000004f4, 0x00050084,
        0x00000006, 0x00000504, 0x00000503, 0x00000032, 0x00050080, 0x00000006, 0x00000506, 0x00000504,
        0x000000d5, 0x00060041, 0x0000013c, 0x00000507, 0x00000500, 0x00000014, 0x00000506, 0x0004003d,
        0x00000126, 0x00000508, 0x00000507, 0x000200f9, 0x000004fc, 0x000200f8, 0x00000509, 0x000200f9,
        0x000004fc, 0x000200f8, 0x000004fc, 0x000700f5, 0x00000126, 0x00000884, 0x00000508, 0x000004fb,
        0x0000050a, 0x00000509, 0x00050084, 0x00000006, 0x0000050e, 0x000004f0, 0x0000019f, 0x00050084,
        0x00000006, 0x00000510, 0x000000d5, 0x00000051, 0x00050080, 0x00000006, 0x00000511, 0x0000050e,
        0x00000510, 0x00050051, 0x00000006, 0x0000051a, 0x00000884, 0x00000000, 0x0004007c, 0x0000000e,
        0x00000764, 0x0000051a, 0x000600ca, 0x0000000e, 0x00000766, 0x00000764, 0x00000014, 0x00000015,
        0x0004006f, 0x00000008, 0x00000767, 0x00000766, 0x000600ca, 0x0000000e, 0x00000769, 0x00000764,
        0x00000015, 0x00000015, 0x0004006f, 0x00000008, 0x0000076a, 0x00000769, 0x000600ca, 0x0000000e,
        0x0000076c, 0x00000764, 0x0000001c, 0x00000015, 0x0004006f, 0x00000008, 0x0000076d, 0x0000076c,
        0x000600ca, 0x0000000e, 0x0000076f, 0x00000764, 0x00000020, 0x00000015, 0x0004006f, 0x00000008,
        0x00000770, 0x0000076f, 0x00070050, 0x00000009, 0x00000771, 0x00000767, 0x0000076a, 0x0000076d,
        0x00000770, 0x00050041, 0x0000051c, 0x0000051d, 0x00000515, 0x00000511, 0x0003003e, 0x0000051d,
        0x00000771, 0x00050080, 0x00000006, 0x0000051f, 0x00000511, 0x00000035, 0x00050051, 0x00000006,
        0x00000522, 0x00000884, 0x00000001, 0x0004007c, 0x0000000e, 0x00000776, 0x00000522, 0x000600ca,
        0x0000000e, 0x00000778, 0x00000776, 0x00000014, 0x00000015, 0x0004006f, 0x00000008, 0x00000779,
        0x00000778, 0x000600ca, 0x0000000e, 0x0000077b, 0x00000776, 0x00000015, 0x00000015, 0x0004006f,
        0x00000008, 0x0000077c, 0x0000077b, 0x000600ca, 0x0000000e, 0x0000077e, 0x00000776, 0x0000001c,
        0x00000015, 0x0004006f, 0x00000008, 0x0000077f, 0x0000077e, 0x000600ca, 0x0000000e, 0x00000781,
        0x00000776, 0x00000020, 0x00000015, 0x0004006f, 0x00000008, 0x00000782, 0x00000781, 0x00070050,
        0x00000009, 0x00000783, 0x00000779, 0x0000077c, 0x0000077f, 0x00000782, 0x00050041, 0x0000051c,
        0x00000524, 0x00000515, 0x0000051f, 0x0003003e, 0x00000524, 0x00000783, 0x00050080, 0x00000006,
        0x00000526, 0x00000511, 0x000000c8, 0x00050051, 0x00000006, 0x00000529, 0x00000884, 0x00000002,
        0x0004007c, 0x0000000e, 0x00000788, 0x00000529, 0x000600ca, 0x0000000e, 0x0000078a, 0x00000788,
        0x00000014, 0x00000015, 0x0004006f, 0x00000008, 0x0000078b, 0x0000078a, 0x000600ca, 0x0000000e,
        0x0000078d, 0x00000788, 0x00000015, 0x00000015, 0x0004006f, 0x00000008, 0x0000078e, 0x0000078d,
        0x000600ca, 0x0000000e, 0x00000790, 0x00000788, 0x0000001c, 0x00000015, 0x0004006f, 0x00000008,
        0x00000791, 0x00000790, 0x000600ca, 0x0000000e, 0x00000793, 0x00000788, 0x00000020, 0x00000015,
        0x0004006f, 0x00000008, 0x00000794, 0x00000793, 0x00070050, 0x00000009, 0x00000795, 0x0000078b,
        0x0000078e, 0x00000791, 0x00000794, 0x00050041, 0x0000051c, 0x0000052b, 0x00000515, 0x00000526,
        0x0003003e, 0x0000052b, 0x00000795, 0x00050080, 0x00000006, 0x0000052d, 0x00000511, 0x000000c3,
        0x00050051, 0x00000006, 0x00000530, 0x00000884, 0x00000003, 0x0004007c, 0x0000000e, 0x0000079a,
        0x00000530, 0x000600ca, 0x0000000e, 0x0000079c, 0x0000079a, 0x00000014, 0x00000015, 0x0004006f,
        0x00000008, 0x0000079d, 0x0000079c, 0x000600ca, 0x0000000e, 0x0000079f, 0x0000079a, 0x00000015,
        0x00000015, 0x0004006f, 0x00000008, 0x000007a0, 0x0000079f, 0x000600ca, 0x0000000e, 0x000007a2,
        0x0000079a, 0x0000001c, 0x00000015, 0x0004006f, 0x00000008, 0x000007a3, 0x000007a2, 0x000600ca,
        0x0000000e, 0x000007a5, 0x0000079a, 0x00000020, 0x00000015, 0x0004006f, 0x00000008, 0x000007a6,
        0x000007a5, 0x00070050, 0x00000009, 0x000007a7, 0x0000079d, 0x000007a0, 0x000007a3, 0x000007a6,
        0x00050041, 0x0000051c, 0x00000532, 0x00000515, 0x0000052d, 0x0003003e, 0x00000532, 0x000007a7,
        0x000200f9, 0x000004e8, 0x000200f8, 0x000004e8, 0x00050080, 0x00000006, 0x00000534, 0x0000087e,
        0x000000aa, 0x000200f9, 0x000004e5, 0x000200f8, 0x000004e7, 0x000400e0, 0x000000c8, 0x000000c8,
        0x00000154, 0x000200f9, 0x00000536, 0x000200f8, 0x00000536, 0x000700f5, 0x00000006, 0x0000087f,
        0x0000002a, 0x000004e7, 0x000006f4, 0x00000537, 0x000500b0, 0x00000047, 0x0000053c, 0x0000087f,
        0x00000032, 0x000400f6, 0x00000538, 0x00000537, 0x00000002, 0x000400fa, 0x0000053c, 0x00000537,
        0x00000538, 0x000200f8, 0x00000537, 0x00050084, 0x00000006, 0x0000053f, 0x000000db, 0x0000019f,
        0x00050084, 0x00000006, 0x00000541, 0x0000087f, 0x00000051, 0x00050080, 0x00000006, 0x00000542,
        0x0000053f, 0x00000541, 0x00050041, 0x0000011b, 0x00000546, 0x00000106, 0x00000542, 0x0004003d,
        0x00000008, 0x00000547, 0x00000546, 0x00040073, 0x0000003a, 0x00000548, 0x00000547, 0x00050080,
        0x00000006, 0x0000054a, 0x00000542, 0x00000035, 0x00050041, 0x0000011b, 0x0000054b, 0x00000106,
        0x0000054a, 0x0004003d, 0x00000008, 0x0000054c, 0x0000054b, 0x00040073, 0x0000003a, 0x0000054d,
        0x0000054c, 0x00050080, 0x00000006, 0x0000054f, 0x00000542, 0x000000c8, 0x00050041, 0x0000011b,
        0x00000550, 0x00000106, 0x0000054f, 0x0004003d, 0x00000008, 0x00000551, 0x00000550, 0x00040073,
        0x0000003a, 0x00000552, 0x00000551, 0x00050080, 0x00000006, 0x00000554, 0x00000542, 0x000000c3,
        0x00050041, 0x0000011b, 0x00000555, 0x00000106, 0x00000554, 0x0004003d, 0x00000008, 0x00000556,
        0x00000555, 0x00040073, 0x0000003a, 0x00000557, 0x00000556, 0x00070050, 0x0000009e, 0x00000558,
        0x00000548, 0x0000054d, 0x00000552, 0x00000557, 0x00050084, 0x00000006, 0x0000055c, 0x00000052,
        0x000001af, 0x00050080, 0x00000006, 0x0000055e, 0x0000055c, 0x0000087f, 0x00050041, 0x00000142,
        0x0000055f, 0x0000012a, 0x0000055e, 0x0004003d, 0x00000126, 0x00000560, 0x0000055f, 0x0004007c,
        0x0000009e, 0x00000561, 0x00000560, 0x00050085, 0x0000009e, 0x00000563, 0x00000561, 0x00000558,
        0x00050080, 0x00000006, 0x00000566, 0x0000005d, 0x00000035, 0x00050084, 0x00000006, 0x00000567,
        0x00000566, 0x00000032, 0x00050080, 0x00000006, 0x00000569, 0x00000567, 0x0000087f, 0x00050041,
        0x00000142, 0x0000056a, 0x0000012a, 0x00000569, 0x0004003d, 0x00000126, 0x0000056b, 0x0000056a,
        0x0004007c, 0x0000009e, 0x0000056c, 0x0000056b, 0x00050085, 0x0000009e, 0x0000056e, 0x0000056c,
        0x00000558, 0x00050080, 0x00000006, 0x00000571, 0x0000005d, 0x000000c8, 0x00050084, 0x00000006,
        0x00000572, 0x00000571, 0x00000032, 0x00050080, 0x00000006, 0x00000574, 0x00000572, 0x0000087f,
        0x00050041, 0x00000142, 0x00000575, 0x0000012a, 0x00000574, 0x0004003d, 0x00000126, 0x00000576,
        0x00000575, 0x0004007c, 0x0000009e, 0x00000577, 0x00000576, 0x00050085, 0x0000009e, 0x00000579,
        0x00000577, 0x00000558, 0x00050080, 0x00000006, 0x0000057c, 0x0000005d, 0x000000c3, 0x00050084,
        0x00000006, 0x0000057d, 0x0000057c, 0x00000032, 0x00050080, 0x00000006, 0x0000057f, 0x0000057d,
        0x0000087f, 0x00050041, 0x00000142, 0x00000580, 0x0000012a, 0x0000057f, 0x0004003d, 0x00000126,
        0x00000581, 0x00000580, 0x0004007c, 0x0000009e, 0x00000582, 0x00000581, 0x00050085, 0x0000009e,
        0x00000584, 0x00000582, 0x00000558, 0x00050080, 0x00000006, 0x00000587, 0x0000005d, 0x00000051,
        0x00050084, 0x00000006, 0x00000588, 0x00000587, 0x00000032, 0x00050080, 0x00000006, 0x0000058a,
        0x00000588, 0x0000087f, 0x00050041, 0x00000142, 0x0000058b, 0x0000012a, 0x0000058a, 0x0004003d,
        0x00000126, 0x0000058c, 0x0000058b, 0x0004007c, 0x0000009e, 0x0000058d, 0x0000058c, 0x00050085,
        0x0000009e, 0x0000058f, 0x0000058d, 0x00000558, 0x00050080, 0x00000006, 0x00000592, 0x0000005d,
        0x000001cb, 0x00050084, 0x00000006, 0x00000593, 0x00000592, 0x00000032, 0x00050080, 0x00000006,
        0x00000595, 0x00000593, 0x0000087f, 0x00050041, 0x00000142, 0x00000596, 0x0000012a, 0x00000595,
        0x0004003d, 0x00000126, 0x00000597, 0x00000596, 0x0004007c, 0x0000009e, 0x00000598, 0x00000597,
        0x00050085, 0x0000009e, 0x0000059a, 0x00000598, 0x00000558, 0x00050084, 0x00000006, 0x0000059d,
        0x0000087f, 0x00000103, 0x00050080, 0x00000006, 0x000005a2, 0x0000059d, 0x000000de, 0x00050041,
        0x0000051c, 0x000005a3, 0x00000515, 0x000005a2, 0x0004003d, 0x00000009, 0x000005a4, 0x000005a3,
        0x00040073, 0x0000009e, 0x000005a5, 0x000005a4, 0x00050080, 0x00000006, 0x000005aa, 0x0000059d,
        0x000000e1, 0x00050041, 0x0000051c, 0x000005ab, 0x00000515, 0x000005aa, 0x0004003d, 0x00000009,
        0x000005ac, 0x000005ab, 0x00040073, 0x0000009e, 0x000005ad, 0x000005ac, 0x00050080, 0x00000006,
        0x000005b0, 0x0000059d, 0x0000019f, 0x00050080, 0x00000006, 0x000005b2, 0x000005b0, 0x000000de,
        0x00050041, 0x0000051c, 0x000005b3, 0x00000515, 0x000005b2, 0x0004003d, 0x00000009, 0x000005b4,
        0x000005b3, 0x00040073, 0x0000009e, 0x000005b5, 0x000005b4, 0x00050080, 0x00000006, 0x000005ba,
        0x00000898, 0x000005a2, 0x00050041, 0x0000051c, 0x000005bb, 0x00000515, 0x000005ba, 0x0004003d,
        0x00000009, 0x000005bc, 0x000005bb, 0x00040073, 0x0000009e, 0x000005bd, 0x000005bc, 0x00050080,
        0x00000006, 0x000005c0, 0x0000059d, 0x0000012c, 0x00050080, 0x00000006, 0x000005c2, 0x000005c0,
        0x000000de, 0x00050041, 0x0000051c, 0x000005c3, 0x00000515, 0x000005c2, 0x0004003d, 0x00000009,
        0x000005c4, 0x000005c3, 0x00040073, 0x0000009e, 0x000005c5, 0x000005c4, 0x00050080, 0x00000006,
        0x000005ca, 0x0000089a, 0x000005a2, 0x00050041, 0x0000051c, 0x000005cb, 0x00000515, 0x000005ca,
        0x0004003d, 0x00000009, 0x000005cc, 0x000005cb, 0x00040073, 0x0000009e, 0x000005cd, 0x000005cc,
        0x00050080, 0x00000006, 0x000005d0, 0x0000059d, 0x000001a7, 0x00050080, 0x00000006, 0x000005d2,
        0x000005d0, 0x000000de, 0x00050041, 0x0000051c, 0x000005d3, 0x00000515, 0x000005d2, 0x0004003d,
        0x00000009, 0x000005d4, 0x000005d3, 0x00040073, 0x0000009e, 0x000005d5, 0x000005d4, 0x00050080,
        0x00000006, 0x000005da, 0x0000089c, 0x000005a2, 0x00050041, 0x0000051c, 0x000005db, 0x00000515,
        0x000005da, 0x0004003d, 0x00000009, 0x000005dc, 0x000005db, 0x00040073, 0x0000009e, 0x000005dd,
        0x000005dc, 0x00050051, 0x0000003a, 0x000005e0, 0x00000563, 0x00000000, 0x0005008e, 0x0000009e,
        0x000005e1, 0x000005a5, 0x000005e0, 0x00050051, 0x0000003a, 0x000005e4, 0x00000563, 0x00000001,
        0x0005008e, 0x0000009e, 0x000005e5, 0x000005b5, 0x000005e4, 0x00050081, 0x0000009e, 0x000005e6,
        0x000005e1, 0x000005e5, 0x00050051, 0x0000003a, 0x000005e9, 0x00000563, 0x00000002, 0x0005008e,
        0x0000009e, 0x000005ea, 0x000005c5, 0x000005e9, 0x00050081, 0x0000009e, 0x000005eb, 0x000005e6,
        0x000005ea, 0x00050051, 0x0000003a, 0x000005ee, 0x00000563, 0x00000003, 0x0005008e, 0x0000009e,
        0x000005ef, 0x000005d5, 0x000005ee, 0x00050081, 0x0000009e, 0x000005f0, 0x000005eb, 0x000005ef,
        0x00050041, 0x000000a4, 0x000005f1, 0x000000a1, 0x00000014, 0x0004003d, 0x0000009e, 0x000005f2,
        0x000005f1, 0x00050081, 0x0000009e, 0x000005f3, 0x000005f2, 0x000005f0, 0x0003003e, 0x000005f1,
        0x000005f3, 0x0005008e, 0x0000009e, 0x000005f8, 0x000005ad, 0x000005e0, 0x0005008e, 0x0000009e,
        0x000005fc, 0x000005bd, 0x000005e4, 0x00050081, 0x0000009e, 0x000005fd, 0x000005f8, 0x000005fc,
        0x0005008e, 0x0000009e, 0x00000601, 0x000005cd, 0x000005e9, 0x00050081, 0x0000009e, 0x00000602,
        0x000005fd, 0x00000601, 0x0005008e, 0x0000009e, 0x00000606, 0x000005dd, 0x000005ee, 0x00050081,
        0x0000009e, 0x00000607, 0x00000602, 0x00000606, 0x00050041, 0x000000a4, 0x00000608, 0x000000a6,
        0x00000014, 0x0004003d, 0x0000009e, 0x00000609, 0x00000608, 0x00050081, 0x0000009e, 0x0000060a,
        0x00000609, 0x00000607, 0x0003003e, 0x00000608, 0x0000060a, 0x00050051, 0x0000003a, 0x0000060e,
        0x0000056e, 0x00000000, 0x0005008e, 0x0000009e, 0x0000060f, 0x000005a5, 0x0000060e, 0x00050051,
        0x0000003a, 0x00000612, 0x0000056e, 0x00000001, 0x0005008e, 0x0000009e, 0x00000613, 0x000005b5,
        0x00000612, 0x00050081, 0x0000009e, 0x00000614, 0x0000060f, 0x00000613, 0x00050051, 0x0000003a,
        0x00000617, 0x0000056e, 0x00000002, 0x0005008e, 0x0000009e, 0x00000618, 0x000005c5, 0x00000617,
        0x00050081, 0x0000009e, 0x00000619, 0x00000614, 0x00000618, 0x00050051, 0x0000003a, 0x0000061c,
        0x0000056e, 0x00000003, 0x0005008e, 0x0000009e, 0x0000061d, 0x000005d5, 0x0000061c, 0x00050081,
        0x0000009e, 0x0000061e, 0x00000619, 0x0000061d, 0x00050041, 0x000000a4, 0x0000061f, 0x000000a1,
        0x000000aa, 0x0004003d, 0x0000009e, 0x00000620, 0x0000061f, 0x00050081, 0x0000009e, 0x00000621,
        0x00000620, 0x0000061e, 0x0003003e, 0x0000061f, 0x00000621, 0x0005008e, 0x0000009e, 0x00000626,
        0x000005ad, 0x0000060e, 0x0005008e, 0x0000009e, 0x0000062a, 0x000005bd, 0x00000612, 0x00050081,
        0x0000009e, 0x0000062b, 0x00000626, 0x0000062a, 0x0005008e, 0x0000009e, 0x0000062f, 0x000005cd,
        0x00000617, 0x00050081, 0x0000009e, 0x00000630, 0x0000062b, 0x0000062f, 0x0005008e, 0x0000009e,
        0x00000634, 0x000005dd, 0x0000061c, 0x00050081, 0x0000009e, 0x00000635, 0x00000630, 0x00000634,
        0x00050041, 0x000000a4, 0x00000636, 0x000000a6, 0x000000aa, 0x0004003d, 0x0000009e, 0x00000637,
        0x00000636, 0x00050081, 0x0000009e, 0x00000638, 0x00000637, 0x00000635, 0x0003003e, 0x00000636,
        0x00000638, 0x00050051, 0x0000003a, 0x0000063c, 0x00000579, 0x00000000, 0x0005008e, 0x0000009e,
        0x0000063d, 0x000005a5, 0x0000063c, 0x00050051, 0x0000003a, 0x00000640, 0x00000579, 0x00000001,
        0x0005008e, 0x0000009e, 0x00000641, 0x000005b5, 0x00000640, 0x00050081, 0x0000009e, 0x00000642,
        0x0000063d, 0x00000641, 0x00050051, 0x0000003a, 0x00000645, 0x00000579, 0x00000002, 0x0005008e,
        0x0000009e, 0x00000646, 0x000005c5, 0x00000645, 0x00050081, 0x0000009e, 0x00000647, 0x00000642,
        0x00000646, 0x00050051, 0x0000003a, 0x0000064a, 0x00000579, 0x00000003, 0x0005008e, 0x0000009e,
        0x0000064b, 0x000005d5, 0x0000064a, 0x00050081, 0x0000009e, 0x0000064c, 0x00000647, 0x0000064b,
        0x00050041, 0x000000a4, 0x0000064d, 0x000000a1, 0x00000064, 0x0004003d, 0x0000009e, 0x0000064e,
        0x0000064d, 0x00050081, 0x0000009e, 0x0000064f, 0x0000064e, 0x0000064c, 0x0003003e, 0x0000064d,
        0x0000064f, 0x0005008e, 0x0000009e, 0x00000654, 0x000005ad, 0x0000063c, 0x0005008e, 0x0000009e,
        0x00000658, 0x000005bd, 0x00000640, 0x00050081, 0x0000009e, 0x00000659, 0x00000654, 0x00000658,
        0x0005008e, 0x0000009e, 0x0000065d, 0x000005cd, 0x00000645, 0x00050081, 0x0000009e, 0x0000065e,
        0x00000659, 0x0000065d, 0x0005008e, 0x0000009e, 0x00000662, 0x000005dd, 0x0000064a, 0x00050081,
        0x0000009e, 0x00000663, 0x0000065e, 0x00000662, 0x00050041, 0x000000a4, 0x00000664, 0x000000a6,
        0x00000064, 0x0004003d, 0x0000009e, 0x00000665, 0x00000664, 0x00050081, 0x0000009e, 0x00000666,
        0x00000665, 0x00000663, 0x0003003e, 0x00000664, 0x00000666, 0x00050051, 0x0000003a, 0x0000066a,
        0x00000584, 0x00000000, 0x0005008e, 0x0000009e, 0x0000066b, 0x000005a5, 0x0000066a, 0x00050051,
        0x0000003a, 0x0000066e, 0x00000584, 0x00000001, 0x0005008e, 0x0000009e, 0x0000066f, 0x000005b5,
        0x0000066e, 0x00050081, 0x0000009e, 0x00000670, 0x0000066b, 0x0000066f, 0x00050051, 0x0000003a,
        0x00000673, 0x00000584, 0x00000002, 0x0005008e, 0x0000009e, 0x00000674, 0x000005c5, 0x00000673,
        0x00050081, 0x0000009e, 0x00000675, 0x00000670, 0x00000674, 0x00050051, 0x0000003a, 0x00000678,
        0x00000584, 0x00000003, 0x0005008e, 0x0000009e, 0x00000679, 0x000005d5, 0x00000678, 0x00050081,
        0x0000009e, 0x0000067a, 0x00000675, 0x00000679, 0x00050041, 0x000000a4, 0x0000067b, 0x000000a1,
        0x00000069, 0x0004003d, 0x0000009e, 0x0000067c, 0x0000067b, 0x00050081, 0x0000009e, 0x0000067d,
        0x0000067c, 0x0000067a, 0x0003003e, 0x0000067b, 0x0000067d, 0x0005008e, 0x0000009e, 0x00000682,
        0x000005ad, 0x0000066a, 0x0005008e, 0x0000009e, 0x00000686, 0x000005bd, 0x0000066e, 0x00050081,
        0x0000009e, 0x00000687, 0x00000682, 0x00000686, 0x0005008e, 0x0000009e, 0x0000068b, 0x000005cd,
        0x00000673, 0x00050081, 0x0000009e, 0x0000068c, 0x00000687, 0x0000068b, 0x0005008e, 0x0000009e,
        0x00000690, 0x000005dd, 0x00000678, 0x00050081, 0x0000009e, 0x00000691, 0x0000068c, 0x00000690,
        0x00050041, 0x000000a4, 0x00000692, 0x000000a6, 0x00000069, 0x0004003d, 0x0000009e, 0x00000693,
        0x00000692, 0x00050081, 0x0000009e, 0x00000694, 0x00000693, 0x00000691, 0x0003003e, 0x00000692,
        0x00000694, 0x00050051, 0x0000003a, 0x00000699, 0x0000058f, 0x00000000, 0x0005008e, 0x0000009e,
        0x0000069a, 0x000005a5, 0x00000699, 0x00050051, 0x0000003a, 0x0000069d, 0x0000058f, 0x00000001,
        0x0005008e, 0x0000009e, 0x0000069e, 0x000005b5, 0x0000069d, 0x00050081, 0x0000009e, 0x0000069f,
        0x0000069a, 0x0000069e, 0x00050051, 0x0000003a, 0x000006a2, 0x0000058f, 0x00000002, 0x0005008e,
        0x0000009e, 0x000006a3, 0x000005c5, 0x000006a2, 0x00050081, 0x0000009e, 0x000006a4, 0x0000069f,
        0x000006a3, 0x00050051, 0x0000003a, 0x000006a7, 0x0000058f, 0x00000003, 0x0005008e, 0x0000009e,
        0x000006a8, 0x000005d5, 0x000006a7, 0x00050081, 0x0000009e, 0x000006a9, 0x000006a4, 0x000006a8,
        0x00050041, 0x000000a4, 0x000006aa, 0x000000a1, 0x00000696, 0x0004003d, 0x0000009e, 0x000006ab,
        0x000006aa, 0x00050081, 0x0000009e, 0x000006ac, 0x000006ab, 0x000006a9, 0x0003003e, 0x000006aa,
        0x000006ac, 0x0005008e, 0x0000009e, 0x000006b1, 0x000005ad, 0x00000699, 0x0005008e, 0x0000009e,
        0x000006b5, 0x000005bd, 0x0000069d, 0x00050081, 0x0000009e, 0x000006b6, 0x000006b1, 0x000006b5,
        0x0005008e, 0x0000009e, 0x000006ba, 0x000005cd, 0x000006a2, 0x00050081, 0x0000009e, 0x000006bb,
        0x000006b6, 0x000006ba, 0x0005008e, 0x0000009e, 0x000006bf, 0x000005dd, 0x000006a7, 0x00050081,
        0x0000009e, 0x000006c0, 0x000006bb, 0x000006bf, 0x00050041, 0x000000a4, 0x000006c1, 0x000000a6,
        0x00000696, 0x0004003d, 0x0000009e, 0x000006c2, 0x000006c1, 0x00050081, 0x0000009e, 0x000006c3,
        0x000006c2, 0x000006c0, 0x0003003e, 0x000006c1, 0x000006c3, 0x00050051, 0x0000003a, 0x000006c7,
        0x0000059a, 0x00000000, 0x0005008e, 0x0000009e, 0x000006c8, 0x000005a5, 0x000006c7, 0x00050051,
        0x0000003a, 0x000006cb, 0x0000059a, 0x00000001, 0x0005008e, 0x0000009e, 0x000006cc, 0x000005b5,
        0x000006cb, 0x00050081, 0x0000009e, 0x000006cd, 0x000006c8, 0x000006cc, 0x00050051, 0x0000003a,
        0x000006d0, 0x0000059a, 0x00000002, 0x0005008e, 0x0000009e, 0x000006d1, 0x000005c5, 0x000006d0,
        0x00050081, 0x0000009e, 0x000006d2, 0x000006cd, 0x000006d1, 0x00050051, 0x0000003a, 0x000006d5,
        0x0000059a, 0x00000003, 0x0005008e, 0x0000009e, 0x000006d6, 0x000005d5, 0x000006d5, 0x00050081,
        0x0000009e, 0x000006d7, 0x000006d2, 0x000006d6, 0x00050041, 0x000000a4, 0x000006d8, 0x000000a1,
        0x00000087, 0x0004003d, 0x0000009e, 0x000006d9, 0x000006d8, 0x00050081, 0x0000009e, 0x000006da,
        0x000006d9, 0x000006d7, 0x0003003e, 0x000006d8, 0x000006da, 0x0005008e, 0x0000009e, 0x000006df,
        0x000005ad, 0x000006c7, 0x0005008e, 0x0000009e, 0x000006e3, 0x000005bd, 0x000006cb, 0x00050081,
        0x0000009e, 0x000006e4, 0x000006df, 0x000006e3, 0x0005008e, 0x0000009e, 0x000006e8, 0x000005cd,
        0x000006d0, 0x00050081, 0x0000009e, 0x000006e9, 0x000006e4, 0x000006e8, 0x0005008e, 0x0000009e,
        0x000006ed, 0x000005dd, 0x000006d5, 0x00050081, 0x0000009e, 0x000006ee, 0x000006e9, 0x000006ed,
        0x00050041, 0x000000a4, 0x000006ef, 0x000000a6, 0x00000087, 0x0004003d, 0x0000009e, 0x000006f0,
        0x000006ef, 0x00050081, 0x0000009e, 0x000006f1, 0x000006f0, 0x000006ee, 0x0003003e, 0x000006ef,
        0x000006f1, 0x00050080, 0x00000006, 0x000006f4, 0x0000087f, 0x000000aa, 0x000200f9, 0x00000536,
        0x000200f8, 0x00000538, 0x000400e0, 0x000000c8, 0x000000c8, 0x00000154, 0x000200f9, 0x0000049c,
        0x000200f8, 0x0000049c, 0x00050080, 0x00000006, 0x000006f6, 0x00000876, 0x000000aa, 0x000200f9,
        0x00000499, 0x000200f8, 0x0000049b, 0x000200f9, 0x000000e9, 0x000200f8, 0x000000e9, 0x00050080,
        0x00000006, 0x000006f8, 0x0000086a, 0x0000012c, 0x000200f9, 0x000000e6, 0x000200f8, 0x000000e8,
        0x000300f7, 0x000006fb, 0x00000000, 0x000400fa, 0x00000062, 0x000006fa, 0x000006fb, 0x000200f8,
        0x000006fa, 0x000200f9, 0x000006fd, 0x000200f8, 0x000006fd, 0x000700f5, 0x00000006, 0x0000086b,
        0x0000002a, 0x000006fa, 0x0000075d, 0x00000700, 0x000500b0, 0x00000047, 0x00000703, 0x0000086b,
        0x00000045, 0x000400f6, 0x000006ff, 0x00000700, 0x00000000, 0x000400fa, 0x00000703, 0x000006fe,
        0x000006ff, 0x000200f8, 0x000006fe, 0x00050041, 0x00000098, 0x00000706, 0x0000009a, 0x0000086b,
        0x0004003d, 0x0000003a, 0x00000707, 0x00000706, 0x000500ba, 0x00000047, 0x00000708, 0x00000707,
        0x0000009c, 0x000300f7, 0x0000070b, 0x00000000, 0x000400fa, 0x00000708, 0x0000070a, 0x00000711,
        0x000200f8, 0x0000070a, 0x0004003d, 0x0000003a, 0x0000070f, 0x00000706, 0x00050088, 0x0000003a,
        0x00000710, 0x0000070c, 0x0000070f, 0x000200f9, 0x0000070b, 0x000200f8, 0x00000711, 0x000200f9,
        0x0000070b, 0x000200f8, 0x0000070b, 0x000700f5, 0x0000003a, 0x0000086c, 0x00000710, 0x0000070a,
        0x0000009c, 0x00000711, 0x00050041, 0x0000003f, 0x00000715, 0x0000003d, 0x000000aa, 0x0004003d,
        0x00000006, 0x00000716, 0x00000715, 0x00050084, 0x00000006, 0x00000717, 0x0000005a, 0x00000716,
        0x00050080, 0x00000006, 0x00000719, 0x00000717, 0x00000046, 0x00050080, 0x00000006, 0x0000071b,
        0x00000719, 0x0000086b, 0x00050084, 0x00000006, 0x0000071c, 0x0000071b, 0x0000019f, 0x00050041,
        0x000000a4, 0x0000071f, 0x000000a1, 0x0000086b, 0x0004003d, 0x0000009e, 0x00000720, 0x0000071f,
        0x0005008e, 0x0000009e, 0x00000722, 0x00000720, 0x0000086c, 0x00050041, 0x000000a4, 0x00000725,
        0x000000a6, 0x0000086b, 0x0004003d, 0x0000009e, 0x00000726, 0x00000725, 0x0005008e, 0x0000009e,
        0x00000728, 0x00000726, 0x0000086c, 0x000300f7, 0x0000072b, 0x00000000, 0x000400fa, 0x0000004e,
        0x0000072a, 0x0000072b, 0x000200f8, 0x0000072a, 0x00050080, 0x00000006, 0x00000733, 0x0000071c,
        0x000000de, 0x00060041, 0x00000734, 0x00000735, 0x00000730, 0x00000014, 0x00000733, 0x0004003d,
        0x0000009e, 0x00000736, 0x00000735, 0x0008000c, 0x0000009e, 0x0000073b, 0x00000001, 0x0000002b,
        0x00000736, 0x00000738, 0x0000073a, 0x0004007f, 0x0000009e, 0x0000073c, 0x0000073b, 0x0006000c,
        0x0000009e, 0x0000073d, 0x00000001, 0x0000001b, 0x0000073c, 0x00050081, 0x0000009e, 0x0000073e,
        0x0000072c, 0x0000073d, 0x00050088, 0x0000009e, 0x0000073f, 0x0000072c, 0x0000073e, 0x00050085,
        0x0000009e, 0x00000741, 0x00000722, 0x0000073f, 0x00050080, 0x00000006, 0x00000744, 0x0000071c,
        0x000000e1, 0x00060041, 0x00000734, 0x00000745, 0x00000730, 0x00000014, 0x00000744, 0x0004003d,
        0x0000009e, 0x00000746, 0x00000745, 0x0008000c, 0x0000009e, 0x00000747, 0x00000001, 0x0000002b,
        0x00000746, 0x00000738, 0x0000073a, 0x0004007f, 0x0000009e, 0x00000748, 0x00000747, 0x0006000c,
        0x0000009e, 0x00000749, 0x00000001, 0x0000001b, 0x00000748, 0x00050081, 0x0000009e, 0x0000074a,
        0x0000072c, 0x00000749, 0x00050088, 0x0000009e, 0x0000074b, 0x0000072c, 0x0000074a, 0x00050085,
        0x0000009e, 0x0000074d, 0x00000728, 0x0000074b, 0x000200f9, 0x0000072b, 0x000200f8, 0x0000072b,
        0x000700f5, 0x0000009e, 0x0000086f, 0x00000728, 0x0000070b, 0x0000074d, 0x0000072a, 0x000700f5,
        0x0000009e, 0x0000086e, 0x00000722, 0x0000070b, 0x00000741, 0x0000072a, 0x00050080, 0x00000006,
        0x00000754, 0x0000071c, 0x000000de, 0x00060041, 0x00000734, 0x00000756, 0x00000751, 0x00000014,
        0x00000754, 0x0003003e, 0x00000756, 0x0000086e, 0x00050080, 0x00000006, 0x00000759, 0x0000071c,
        0x000000e1, 0x00060041, 0x00000734, 0x0000075b, 0x00000751, 0x00000014, 0x00000759, 0x0003003e,
        0x0000075b, 0x0000086f, 0x000200f9, 0x00000700, 0x000200f8, 0x00000700, 0x00050080, 0x00000006,
        0x0000075d, 0x0000086b, 0x000000aa, 0x000200f9, 0x000006fd, 0x000200f8, 0x000006ff, 0x000200f9,
        0x000006fb, 0x000200f8, 0x000006fb, 0x000100fd, 0x00010038,
    ];

    #[rustfmt::skip]
    const VK_ATTN_Q8_FB_SPV: &[u32] = &[
        0x07230203, 0x00010500, 0x000d000b, 0x0000044c, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
        0x0000003d, 0x00020011, 0x00000041, 0x00020011, 0x00001151, 0x0006000b, 0x00000001, 0x4c534c47,
        0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0011000f, 0x00000005,
        0x00000004, 0x6e69616d, 0x00000000, 0x0000000b, 0x00000011, 0x00000021, 0x000000f5, 0x00000106,
        0x00000122, 0x00000164, 0x00000251, 0x00000274, 0x00000284, 0x0000037a, 0x000003a1, 0x00060010,
        0x00000004, 0x00000011, 0x00000080, 0x00000001, 0x00000001, 0x00040047, 0x0000000b, 0x0000000b,
        0x0000001b, 0x00040047, 0x00000011, 0x0000000b, 0x0000001a, 0x00030047, 0x0000001f, 0x00000002,
        0x00050048, 0x0000001f, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x0000001f, 0x00000001,
        0x00000023, 0x00000004, 0x00050048, 0x0000001f, 0x00000002, 0x00000023, 0x00000008, 0x00050048,
        0x0000001f, 0x00000003, 0x00000023, 0x0000000c, 0x00050048, 0x0000001f, 0x00000004, 0x00000023,
        0x00000010, 0x00050048, 0x0000001f, 0x00000005, 0x00000023, 0x00000014, 0x00050048, 0x0000001f,
        0x00000006, 0x00000023, 0x00000018, 0x00050048, 0x0000001f, 0x00000007, 0x00000023, 0x0000001c,
        0x00040047, 0x000000f2, 0x00000006, 0x00000002, 0x00030047, 0x000000f3, 0x00000002, 0x00040048,
        0x000000f3, 0x00000000, 0x00000018, 0x00050048, 0x000000f3, 0x00000000, 0x00000023, 0x00000000,
        0x00030047, 0x000000f5, 0x00000018, 0x00040047, 0x000000f5, 0x00000021, 0x00000002, 0x00040047,
        0x000000f5, 0x00000022, 0x00000000, 0x00040047, 0x00000103, 0x00000006, 0x00000010, 0x00030047,
        0x00000104, 0x00000002, 0x00040048, 0x00000104, 0x00000000, 0x00000018, 0x00050048, 0x00000104,
        0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x00000106, 0x00000018, 0x00040047, 0x00000106,
        0x00000021, 0x00000001, 0x00040047, 0x00000106, 0x00000022, 0x00000000, 0x00040047, 0x00000161,
        0x00000006, 0x00000010, 0x00030047, 0x00000162, 0x00000002, 0x00040048, 0x00000162, 0x00000000,
        0x00000018, 0x00050048, 0x00000162, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x00000164,
        0x00000018, 0x00040047, 0x00000164, 0x00000021, 0x00000000, 0x00040047, 0x00000164, 0x00000022,
        0x00000000, 0x00040047, 0x00000271, 0x00000006, 0x00000002, 0x00030047, 0x00000272, 0x00000002,
        0x00040048, 0x00000272, 0x00000000, 0x00000018, 0x00050048, 0x00000272, 0x00000000, 0x00000023,
        0x00000000, 0x00030047, 0x00000274, 0x00000018, 0x00040047, 0x00000274, 0x00000021, 0x00000004,
        0x00040047, 0x00000274, 0x00000022, 0x00000000, 0x00040047, 0x00000281, 0x00000006, 0x00000008,
        0x00030047, 0x00000282, 0x00000002, 0x00040048, 0x00000282, 0x00000000, 0x00000018, 0x00050048,
        0x00000282, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x00000284, 0x00000018, 0x00040047,
        0x00000284, 0x00000021, 0x00000003, 0x00040047, 0x00000284, 0x00000022, 0x00000000, 0x00040047,
        0x00000377, 0x00000006, 0x00000010, 0x00030047, 0x00000378, 0x00000002, 0x00040048, 0x00000378,
        0x00000000, 0x00000018, 0x00050048, 0x00000378, 0x00000000, 0x00000023, 0x00000000, 0x00030047,
        0x0000037a, 0x00000018, 0x00040047, 0x0000037a, 0x00000021, 0x00000006, 0x00040047, 0x0000037a,
        0x00000022, 0x00000000, 0x00040047, 0x0000039e, 0x00000006, 0x00000010, 0x00030047, 0x0000039f,
        0x00000002, 0x00040048, 0x0000039f, 0x00000000, 0x00000019, 0x00050048, 0x0000039f, 0x00000000,
        0x00000023, 0x00000000, 0x00030047, 0x000003a1, 0x00000019, 0x00040047, 0x000003a1, 0x00000021,
        0x00000005, 0x00040047, 0x000003a1, 0x00000022, 0x00000000, 0x00040047, 0x000003af, 0x0000000b,
        0x00000019, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006,
        0x00000020, 0x00000000, 0x00040020, 0x00000007, 0x00000007, 0x00000006, 0x00040017, 0x00000009,
        0x00000006, 0x00000003, 0x00040020, 0x0000000a, 0x00000001, 0x00000009, 0x0004003b, 0x0000000a,
        0x0000000b, 0x00000001, 0x0004002b, 0x00000006, 0x0000000c, 0x00000000, 0x00040020, 0x0000000d,
        0x00000001, 0x00000006, 0x0004003b, 0x0000000a, 0x00000011, 0x00000001, 0x0004002b, 0x00000006,
        0x00000015, 0x00000001, 0x0004002b, 0x00000006, 0x0000001a, 0x00000004, 0x00030016, 0x0000001e,
        0x00000020, 0x000a001e, 0x0000001f, 0x00000006, 0x00000006, 0x00000006, 0x00000006, 0x0000001e,
        0x00000006, 0x00000006, 0x00000006, 0x00040020, 0x00000020, 0x00000009, 0x0000001f, 0x0004003b,
        0x00000020, 0x00000021, 0x00000009, 0x00040015, 0x00000022, 0x00000020, 0x00000001, 0x0004002b,
        0x00000022, 0x00000023, 0x00000007, 0x00040020, 0x00000024, 0x00000009, 0x00000006, 0x0004002b,
        0x00000006, 0x0000002a, 0x00000008, 0x00020014, 0x0000002c, 0x0004002b, 0x00000022, 0x0000002f,
        0x00000006, 0x0004002b, 0x00000006, 0x00000039, 0x0000000f, 0x0004002b, 0x00000022, 0x0000004d,
        0x00000000, 0x0004002b, 0x00000022, 0x00000052, 0x00000003, 0x0004002b, 0x00000022, 0x00000057,
        0x00000002, 0x0004002b, 0x00000022, 0x00000078, 0x00000001, 0x0004002b, 0x00000006, 0x0000007f,
        0x00000020, 0x0004002b, 0x00000006, 0x0000009d, 0x00000002, 0x0004002b, 0x00000006, 0x000000ad,
        0x00000003, 0x00040017, 0x000000b2, 0x0000001e, 0x00000004, 0x00040020, 0x000000b3, 0x00000007,
        0x000000b2, 0x0004002b, 0x0000001e, 0x000000b5, 0xff7fc99e, 0x0007002c, 0x000000b2, 0x000000b6,
        0x000000b5, 0x000000b5, 0x000000b5, 0x000000b5, 0x0004002b, 0x0000001e, 0x000000b8, 0x00000000,
        0x0007002c, 0x000000b2, 0x000000b9, 0x000000b8, 0x000000b8, 0x000000b8, 0x000000b8, 0x0004001c,
        0x000000c2, 0x000000b2, 0x0000001a, 0x00040020, 0x000000c3, 0x00000007, 0x000000c2, 0x0004002b,
        0x00000022, 0x000000ce, 0x00000005, 0x0004002b, 0x00000006, 0x000000e0, 0x00000007, 0x00040020,
        0x000000ef, 0x00000007, 0x0000001e, 0x00030016, 0x000000f1, 0x00000010, 0x0003001d, 0x000000f2,
        0x000000f1, 0x0003001e, 0x000000f3, 0x000000f2, 0x00040020, 0x000000f4, 0x0000000c, 0x000000f3,
        0x0004003b, 0x000000f4, 0x000000f5, 0x0000000c, 0x00040020, 0x000000fc, 0x0000000c, 0x000000f1,
        0x00040017, 0x00000100, 0x00000006, 0x00000004, 0x00040020, 0x00000101, 0x00000007, 0x00000100,
        0x0003001d, 0x00000103, 0x00000100, 0x0003001e, 0x00000104, 0x00000103, 0x00040020, 0x00000105,
        0x0000000c, 0x00000104, 0x0004003b, 0x00000105, 0x00000106, 0x0000000c, 0x00040020, 0x0000010d,
        0x0000000c, 0x00000100, 0x0004001c, 0x0000011e, 0x000000b2, 0x0000007f, 0x0004002b, 0x00000006,
        0x0000011f, 0x00000010, 0x0004001c, 0x00000120, 0x0000011e, 0x0000011f, 0x00040020, 0x00000121,
        0x00000004, 0x00000120, 0x0004003b, 0x00000121, 0x00000122, 0x00000004, 0x0004002b, 0x00000022,
        0x00000129, 0x00000008, 0x0004002b, 0x00000022, 0x00000130, 0x00000010, 0x0004002b, 0x00000022,
        0x00000134, 0x00000018, 0x00040020, 0x0000013a, 0x00000004, 0x000000b2, 0x0004002b, 0x00000006,
        0x0000014f, 0x00000108, 0x0003001d, 0x00000161, 0x000000b2, 0x0003001e, 0x00000162, 0x00000161,
        0x00040020, 0x00000163, 0x0000000c, 0x00000162, 0x0004003b, 0x00000163, 0x00000164, 0x0000000c,
        0x00040020, 0x00000168, 0x0000000c, 0x000000b2, 0x0004002b, 0x00000022, 0x000001a3, 0x00000004,
        0x00040020, 0x000001a4, 0x00000009, 0x0000001e, 0x0004002b, 0x0000001e, 0x000001c3, 0xf149f2ca,
        0x0004001c, 0x0000024e, 0x0000001e, 0x0000011f, 0x0004001c, 0x0000024f, 0x0000024e, 0x0000007f,
        0x00040020, 0x00000250, 0x00000004, 0x0000024f, 0x0004003b, 0x00000250, 0x00000251, 0x00000004,
        0x00040020, 0x00000259, 0x00000004, 0x0000001e, 0x0003001d, 0x00000271, 0x000000f1, 0x0003001e,
        0x00000272, 0x00000271, 0x00040020, 0x00000273, 0x0000000c, 0x00000272, 0x0004003b, 0x00000273,
        0x00000274, 0x0000000c, 0x00040017, 0x0000027e, 0x00000006, 0x00000002, 0x0003001d, 0x00000281,
        0x0000027e, 0x0003001e, 0x00000282, 0x00000281, 0x00040020, 0x00000283, 0x0000000c, 0x00000282,
        0x0004003b, 0x00000283, 0x00000284, 0x0000000c, 0x00040020, 0x0000028d, 0x0000000c, 0x0000027e,
        0x0004001c, 0x0000029b, 0x00000006, 0x0000001a, 0x00040020, 0x0000029c, 0x00000007, 0x0000029b,
        0x0004002b, 0x0000001e, 0x00000329, 0x3f800000, 0x0003001d, 0x00000377, 0x000000b2, 0x0003001e,
        0x00000378, 0x00000377, 0x00040020, 0x00000379, 0x0000000c, 0x00000378, 0x0004003b, 0x00000379,
        0x0000037a, 0x0000000c, 0x0004002b, 0x0000001e, 0x00000380, 0xc2b00000, 0x0007002c, 0x000000b2,
        0x00000381, 0x00000380, 0x00000380, 0x00000380, 0x00000380, 0x0004002b, 0x0000001e, 0x00000382,
        0x42b00000, 0x0007002c, 0x000000b2, 0x00000383, 0x00000382, 0x00000382, 0x00000382, 0x00000382,
        0x0003001d, 0x0000039e, 0x000000b2, 0x0003001e, 0x0000039f, 0x0000039e, 0x00040020, 0x000003a0,
        0x0000000c, 0x0000039f, 0x0004003b, 0x000003a0, 0x000003a1, 0x0000000c, 0x0004002b, 0x00000006,
        0x000003ae, 0x00000080, 0x0006002c, 0x00000009, 0x000003af, 0x000003ae, 0x00000015, 0x00000015,
        0x0007002c, 0x000000b2, 0x0000044a, 0x00000329, 0x00000329, 0x00000329, 0x00000329, 0x00050036,
        0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x000000c3,
        0x000000c4, 0x00000007, 0x0004003b, 0x000000c3, 0x000000c7, 0x00000007, 0x0004003b, 0x00000101,
        0x00000102, 0x00000007, 0x0004003b, 0x000000b3, 0x000001c0, 0x00000007, 0x0004003b, 0x000000b3,
        0x00000213, 0x00000007, 0x0004003b, 0x0000029c, 0x0000029d, 0x00000007, 0x0004003b, 0x000000b3,
        0x00000322, 0x00000007, 0x00050041, 0x0000000d, 0x0000000e, 0x0000000b, 0x0000000c, 0x0004003d,
        0x00000006, 0x0000000f, 0x0000000e, 0x00050041, 0x0000000d, 0x00000012, 0x00000011, 0x0000000c,
        0x0004003d, 0x00000006, 0x00000013, 0x00000012, 0x00050041, 0x0000000d, 0x00000016, 0x00000011,
        0x00000015, 0x0004003d, 0x00000006, 0x00000017, 0x00000016, 0x00050084, 0x00000006, 0x0000001b,
        0x00000013, 0x0000001a, 0x00050041, 0x00000024, 0x00000025, 0x00000021, 0x00000023, 0x0004003d,
        0x00000006, 0x00000026, 0x00000025, 0x00050086, 0x00000006, 0x00000027, 0x00000017, 0x00000026,
        0x00050084, 0x00000006, 0x0000002b, 0x00000017, 0x0000002a, 0x00050041, 0x00000024, 0x00000030,
        0x00000021, 0x0000002f, 0x0004003d, 0x00000006, 0x00000031, 0x00000030, 0x000500c7, 0x00000006,
        0x00000032, 0x00000031, 0x00000015, 0x000500ab, 0x0000002c, 0x00000033, 0x00000032, 0x0000000c,
        0x000500c2, 0x00000006, 0x00000036, 0x0000000f, 0x0000001a, 0x000500c7, 0x00000006, 0x0000003a,
        0x0000000f, 0x00000039, 0x000500c2, 0x00000006, 0x0000003d, 0x00000036, 0x00000015, 0x00050084,
        0x00000006, 0x00000040, 0x00000036, 0x0000001a, 0x000500c7, 0x00000006, 0x00000044, 0x00000036,
        0x00000015, 0x00050084, 0x00000006, 0x00000045, 0x00000044, 0x0000001a, 0x00050080, 0x00000006,
        0x00000046, 0x0000002b, 0x00000045, 0x00050080, 0x00000006, 0x0000004a, 0x0000001b, 0x0000003d,
        0x00050041, 0x00000024, 0x0000004e, 0x00000021, 0x0000004d, 0x0004003d, 0x00000006, 0x0000004f,
        0x0000004e, 0x000500b0, 0x0000002c, 0x00000050, 0x0000004a, 0x0000004f, 0x00050041, 0x00000024,
        0x00000053, 0x00000021, 0x00000052, 0x0004003d, 0x00000006, 0x00000054, 0x00000053, 0x00050080,
        0x00000006, 0x00000056, 0x00000054, 0x0000004a, 0x00050041, 0x00000024, 0x00000058, 0x00000021,
        0x00000057, 0x0004003d, 0x00000006, 0x00000059, 0x00000058, 0x00050082, 0x00000006, 0x0000005a,
        0x00000059, 0x00000015, 0x0007000c, 0x00000006, 0x0000005b, 0x00000001, 0x00000026, 0x00000056,
        0x0000005a, 0x00050080, 0x00000006, 0x0000005e, 0x0000001b, 0x0000001a, 0x0007000c, 0x00000006,
        0x00000061, 0x00000001, 0x00000026, 0x0000005e, 0x0000004f, 0x000500ac, 0x0000002c, 0x00000065,
        0x00000061, 0x0000001b, 0x000300f7, 0x00000068, 0x00000000, 0x000400fa, 0x00000065, 0x00000067,
        0x00000070, 0x000200f8, 0x00000067, 0x00050080, 0x00000006, 0x0000006c, 0x00000054, 0x00000061,
        0x0007000c, 0x00000006, 0x0000006f, 0x00000001, 0x00000026, 0x0000006c, 0x00000059, 0x000200f9,
        0x00000068, 0x000200f8, 0x00000070, 0x000200f9, 0x00000068, 0x000200f8, 0x00000068, 0x000700f5,
        0x00000006, 0x000003d8, 0x0000006f, 0x00000067, 0x0000000c, 0x00000070, 0x000300f7, 0x00000076,
        0x00000000, 0x000400fa, 0x00000050, 0x00000075, 0x00000081, 0x000200f8, 0x00000075, 0x00050041,
        0x00000024, 0x00000079, 0x00000021, 0x00000078, 0x0004003d, 0x00000006, 0x0000007a, 0x00000079,
        0x00050084, 0x00000006, 0x0000007b, 0x0000004a, 0x0000007a, 0x00050080, 0x00000006, 0x0000007d,
        0x0000007b, 0x00000046, 0x00050084, 0x00000006, 0x00000080, 0x0000007d, 0x0000007f, 0x000200f9,
        0x00000076, 0x000200f8, 0x00000081, 0x000200f9, 0x00000076, 0x000200f8, 0x00000076, 0x000700f5,
        0x00000006, 0x000003d9, 0x00000080, 0x00000075, 0x0000000c, 0x00000081, 0x000300f7, 0x00000087,
        0x00000000, 0x000400fa, 0x00000050, 0x00000086, 0x00000090, 0x000200f8, 0x00000086, 0x00050041,
        0x00000024, 0x00000089, 0x00000021, 0x00000078, 0x0004003d, 0x00000006, 0x0000008a, 0x00000089,
        0x00050084, 0x00000006, 0x0000008b, 0x0000004a, 0x0000008a, 0x00050080, 0x00000006, 0x0000008d,
        0x0000008b, 0x00000046, 0x00050080, 0x00000006, 0x0000008e, 0x0000008d, 0x00000015, 0x00050084,
        0x00000006, 0x0000008f, 0x0000008e, 0x0000007f, 0x000200f9, 0x00000087, 0x000200f8, 0x00000090,
        0x000200f9, 0x00000087, 0x000200f8, 0x00000087, 0x000700f5, 0x00000006, 0x000003da, 0x0000008f,
        0x00000086, 0x0000000c, 0x00000090, 0x000300f7, 0x00000096, 0x00000000, 0x000400fa, 0x00000050,
        0x00000095, 0x000000a0, 0x000200f8, 0x00000095, 0x00050041, 0x00000024, 0x00000098, 0x00000021,
        0x00000078, 0x0004003d, 0x00000006, 0x00000099, 0x00000098, 0x00050084, 0x00000006, 0x0000009a,
        0x0000004a, 0x00000099, 0x00050080, 0x00000006, 0x0000009c, 0x0000009a, 0x00000046, 0x00050080,
        0x00000006, 0x0000009e, 0x0000009c, 0x0000009d, 0x00050084, 0x00000006, 0x0000009f, 0x0000009e,
        0x0000007f, 0x000200f9, 0x00000096, 0x000200f8, 0x000000a0, 0x000200f9, 0x00000096, 0x000200f8,
        0x00000096, 0x000700f5, 0x00000006, 0x000003db, 0x0000009f, 0x00000095, 0x0000000c, 0x000000a0,
        0x000300f7, 0x000000a6, 0x00000000, 0x000400fa, 0x00000050, 0x000000a5, 0x000000b0, 0x000200f8,
        0x000000a5, 0x00050041, 0x00000024, 0x000000a8, 0x00000021, 0x00000078, 0x0004003d, 0x00000006,
        0x000000a9, 0x000000a8, 0x00050084, 0x00000006, 0x000000aa, 0x0000004a, 0x000000a9, 0x00050080,
        0x00000006, 0x000000ac, 0x000000aa, 0x00000046, 0x00050080, 0x00000006, 0x000000ae, 0x000000ac,
        0x000000ad, 0x00050084, 0x00000006, 0x000000af, 0x000000ae, 0x0000007f, 0x000200f9, 0x000000a6,
        0x000200f8, 0x000000b0, 0x000200f9, 0x000000a6, 0x000200f8, 0x000000a6, 0x000700f5, 0x00000006,
        0x000003dc, 0x000000af, 0x000000a5, 0x0000000c, 0x000000b0, 0x000200f9, 0x000000bb, 0x000200f8,
        0x000000bb, 0x000700f5, 0x00000006, 0x000003dd, 0x0000000c, 0x000000a6, 0x000000cb, 0x000000bc,
        0x000500b0, 0x0000002c, 0x000000c1, 0x000003dd, 0x0000001a, 0x000400f6, 0x000000bd, 0x000000bc,
        0x00000000, 0x000400fa, 0x000000c1, 0x000000bc, 0x000000bd, 0x000200f8, 0x000000bc, 0x00050041,
        0x000000b3, 0x000000c6, 0x000000c4, 0x000003dd, 0x0003003e, 0x000000c6, 0x000000b9, 0x00050041,
        0x000000b3, 0x000000c9, 0x000000c7, 0x000003dd, 0x0003003e, 0x000000c9, 0x000000b9, 0x00050080,
        0x00000006, 0x000000cb, 0x000003dd, 0x00000078, 0x000200f9, 0x000000bb, 0x000200f8, 0x000000bd,
        0x00050041, 0x00000024, 0x000000cf, 0x00000021, 0x000000ce, 0x0004003d, 0x00000006, 0x000000d0,
        0x000000cf, 0x00050084, 0x00000006, 0x000000d1, 0x00000027, 0x000000d0, 0x000200f9, 0x000000d3,
        0x000200f8, 0x000000d3, 0x000700f5, 0x000000b2, 0x000003fd, 0x000000b6, 0x000000bd, 0x000001bf,
        0x000000d6, 0x000700f5, 0x000000b2, 0x000003df, 0x000000b9, 0x000000bd, 0x00000235, 0x000000d6,
        0x000700f5, 0x00000006, 0x000003de, 0x0000000c, 0x000000bd, 0x00000318, 0x000000d6, 0x000500b0,
        0x0000002c, 0x000000da, 0x000003de, 0x000003d8, 0x000400f6, 0x000000d5, 0x000000d6, 0x00000000,
        0x000400fa, 0x000000da, 0x000000d4, 0x000000d5, 0x000200f8, 0x000000d4, 0x000500c2, 0x00000006,
        0x000000dd, 0x0000000f, 0x000000ad, 0x000500c7, 0x00000006, 0x000000e1, 0x0000000f, 0x000000e0,
        0x00050080, 0x00000006, 0x000000e5, 0x000003de, 0x000000dd, 0x000500c2, 0x00000006, 0x000000e8,
        0x000000e1, 0x00000015, 0x000500b0, 0x0000002c, 0x000000ec, 0x000000e5, 0x00000059, 0x000300f7,
        0x000000ee, 0x00000000, 0x000400fa, 0x000000ec, 0x000000ed, 0x0000013e, 0x000200f8, 0x000000ed,
        0x00050080, 0x00000006, 0x000000f8, 0x000000d1, 0x000000e5, 0x00050084, 0x00000006, 0x000000f9,
        0x000000f8, 0x0000001a, 0x00050080, 0x00000006, 0x000000fb, 0x000000f9, 0x000000e8, 0x00060041,
        0x000000fc, 0x000000fd, 0x000000f5, 0x0000004d, 0x000000fb, 0x0004003d, 0x000000f1, 0x000000fe,
        0x000000fd, 0x00040073, 0x0000001e, 0x000000ff, 0x000000fe, 0x00050084, 0x00000006, 0x0000010a,
        0x000000f8, 0x0000002a, 0x00050080, 0x00000006, 0x0000010c, 0x0000010a, 0x000000e1, 0x00060041,
        0x0000010d, 0x0000010e, 0x00000106, 0x0000004d, 0x0000010c, 0x0004003d, 0x00000100, 0x0000010f,
        0x0000010e, 0x0003003e, 0x00000102, 0x0000010f, 0x000200f9, 0x00000111, 0x000200f8, 0x00000111,
        0x000700f5, 0x00000006, 0x000003ed, 0x0000000c, 0x000000ed, 0x0000013d, 0x00000112, 0x000500b0,
        0x0000002c, 0x00000117, 0x000003ed, 0x0000001a, 0x000400f6, 0x00000113, 0x00000112, 0x00000000,
        0x000400fa, 0x00000117, 0x00000112, 0x00000113, 0x000200f8, 0x00000112, 0x00050041, 0x00000007,
        0x0000011b, 0x00000102, 0x000003ed, 0x0004003d, 0x00000006, 0x0000011c, 0x0000011b, 0x0004007c,
        0x00000022, 0x0000011d, 0x0000011c, 0x00050084, 0x00000006, 0x00000125, 0x000000e1, 0x0000001a,
        0x00050080, 0x00000006, 0x00000127, 0x00000125, 0x000003ed, 0x000600ca, 0x00000022, 0x0000012a,
        0x0000011d, 0x0000004d, 0x00000129, 0x0004006f, 0x0000001e, 0x0000012b, 0x0000012a, 0x000600ca,
        0x00000022, 0x0000012d, 0x0000011d, 0x00000129, 0x00000129, 0x0004006f, 0x0000001e, 0x0000012e,
        0x0000012d, 0x000600ca, 0x00000022, 0x00000131, 0x0000011d, 0x00000130, 0x00000129, 0x0004006f,
        0x0000001e, 0x00000132, 0x00000131, 0x000600ca, 0x00000022, 0x00000135, 0x0000011d, 0x00000134,
        0x00000129, 0x0004006f, 0x0000001e, 0x00000136, 0x00000135, 0x00070050, 0x000000b2, 0x00000137,
        0x0000012b, 0x0000012e, 0x00000132, 0x00000136, 0x0005008e, 0x000000b2, 0x00000139, 0x00000137,
        0x000000ff, 0x00060041, 0x0000013a, 0x0000013b, 0x00000122, 0x000000dd, 0x00000127, 0x0003003e,
        0x0000013b, 0x00000139, 0x00050080, 0x00000006, 0x0000013d, 0x000003ed, 0x00000078, 0x000200f9,
        0x00000111, 0x000200f8, 0x00000113, 0x000200f9, 0x000000ee, 0x000200f8, 0x0000013e, 0x000200f9,
        0x00000140, 0x000200f8, 0x00000140, 0x000700f5, 0x00000006, 0x000003ec, 0x0000000c, 0x0000013e,
        0x0000014e, 0x00000141, 0x000500b0, 0x0000002c, 0x00000146, 0x000003ec, 0x0000001a, 0x000400f6,
        0x00000142, 0x00000141, 0x00000000, 0x000400fa, 0x00000146, 0x00000141, 0x00000142, 0x000200f8,
        0x00000141, 0x00050084, 0x00000006, 0x00000149, 0x000000e1, 0x0000001a, 0x00050080, 0x00000006,
        0x0000014b, 0x00000149, 0x000003ec, 0x00060041, 0x0000013a, 0x0000014c, 0x00000122, 0x000000dd,
        0x0000014b, 0x0003003e, 0x0000014c, 0x000000b9, 0x00050080, 0x00000006, 0x0000014e, 0x000003ec,
        0x00000078, 0x000200f9, 0x00000140, 0x000200f8, 0x00000142, 0x000200f9, 0x000000ee, 0x000200f8,
        0x000000ee, 0x000400e0, 0x0000009d, 0x0000009d, 0x0000014f, 0x000300f7, 0x00000153, 0x00000000,
        0x000400fa, 0x00000050, 0x00000152, 0x00000153, 0x000200f8, 0x00000152, 0x000200f9, 0x00000155,
        0x000200f8, 0x00000155, 0x000700f5, 0x000000b2, 0x000003f6, 0x000000b9, 0x00000152, 0x0000044b,
        0x00000156, 0x000700f5, 0x00000006, 0x000003ee, 0x0000000c, 0x00000152, 0x00000193, 0x00000156,
        0x000500b0, 0x0000002c, 0x0000015b, 0x000003ee, 0x0000007f, 0x000400f6, 0x00000157, 0x00000156,
        0x00000000, 0x000400fa, 0x0000015b, 0x00000156, 0x00000157, 0x000200f8, 0x00000156, 0x00060041,
        0x0000013a, 0x0000015f, 0x00000122, 0x0000003a, 0x000003ee, 0x0004003d, 0x000000b2, 0x00000160,
        0x0000015f, 0x00050080, 0x00000006, 0x00000167, 0x000003d9, 0x000003ee, 0x00060041, 0x00000168,
        0x00000169, 0x00000164, 0x0000004d, 0x00000167, 0x0004003d, 0x000000b2, 0x0000016a, 0x00000169,
        0x00050094, 0x0000001e, 0x0000016c, 0x0000016a, 0x00000160, 0x00050051, 0x0000001e, 0x0000016e,
        0x000003f6, 0x00000000, 0x00050081, 0x0000001e, 0x0000016f, 0x0000016e, 0x0000016c, 0x00050080,
        0x00000006, 0x00000173, 0x000003da, 0x000003ee, 0x00060041, 0x00000168, 0x00000174, 0x00000164,
        0x0000004d, 0x00000173, 0x0004003d, 0x000000b2, 0x00000175, 0x00000174, 0x00050094, 0x0000001e,
        0x00000177, 0x00000175, 0x00000160, 0x00050051, 0x0000001e, 0x00000179, 0x000003f6, 0x00000001,
        0x00050081, 0x0000001e, 0x0000017a, 0x00000179, 0x00000177, 0x00050080, 0x00000006, 0x0000017e,
        0x000003db, 0x000003ee, 0x00060041, 0x00000168, 0x0000017f, 0x00000164, 0x0000004d, 0x0000017e,
        0x0004003d, 0x000000b2, 0x00000180, 0x0000017f, 0x00050094, 0x0000001e, 0x00000182, 0x00000180,
        0x00000160, 0x00050051, 0x0000001e, 0x00000184, 0x000003f6, 0x00000002, 0x00050081, 0x0000001e,
        0x00000185, 0x00000184, 0x00000182, 0x00050080, 0x00000006, 0x00000189, 0x000003dc, 0x000003ee,
        0x00060041, 0x00000168, 0x0000018a, 0x00000164, 0x0000004d, 0x00000189, 0x0004003d, 0x000000b2,
        0x0000018b, 0x0000018a, 0x00050094, 0x0000001e, 0x0000018d, 0x0000018b, 0x00000160, 0x00050051,
        0x0000001e, 0x0000018f, 0x000003f6, 0x00000003, 0x00050081, 0x0000001e, 0x00000190, 0x0000018f,
        0x0000018d, 0x00070050, 0x000000b2, 0x0000044b, 0x0000016f, 0x0000017a, 0x00000185, 0x00000190,
        0x00050080, 0x00000006, 0x00000193, 0x000003ee, 0x00000078, 0x000200f9, 0x00000155, 0x000200f8,
        0x00000157, 0x000200f9, 0x00000153, 0x000200f8, 0x00000153, 0x000700f5, 0x000000b2, 0x000003f5,
        0x000000b9, 0x000000ee, 0x000003f6, 0x00000157, 0x000300f7, 0x00000197, 0x00000000, 0x000400fa,
        0x00000050, 0x00000196, 0x00000197, 0x000200f8, 0x00000196, 0x00050080, 0x00000006, 0x0000019a,
        0x000003de, 0x0000003a, 0x000500b2, 0x0000002c, 0x0000019c, 0x0000019a, 0x0000005b, 0x000200f9,
        0x00000197, 0x000200f8, 0x00000197, 0x000700f5, 0x0000002c, 0x0000019d, 0x00000050, 0x00000153,
        0x0000019c, 0x00000196, 0x000300f7, 0x000001a1, 0x00000000, 0x000400fa, 0x0000019d, 0x000001a0,
        0x000001a8, 0x000200f8, 0x000001a0, 0x00050041, 0x000001a4, 0x000001a5, 0x00000021, 0x000001a3,
        0x0004003d, 0x0000001e, 0x000001a6, 0x000001a5, 0x0005008e, 0x000000b2, 0x000001a7, 0x000003f5,
        0x000001a6, 0x000200f9, 0x000001a1, 0x000200f8, 0x000001a8, 0x000200f9, 0x000001a1, 0x000200f8,
        0x000001a1, 0x000700f5, 0x000000b2, 0x000003f7, 0x000001a7, 0x000001a0, 0x000000b6, 0x000001a8,
        0x0006015a, 0x000000b2, 0x000001ae, 0x000000ad, 0x000003f7, 0x00000015, 0x0007000c, 0x000000b2,
        0x000001af, 0x00000001, 0x00000028, 0x000003f7, 0x000001ae, 0x0006015a, 0x000000b2, 0x000001b2,
        0x000000ad, 0x000001af, 0x0000009d, 0x0007000c, 0x000000b2, 0x000001b3, 0x00000001, 0x00000028,
        0x000001af, 0x000001b2, 0x0006015a, 0x000000b2, 0x000001b6, 0x000000ad, 0x000001b3, 0x0000001a,
        0x0007000c, 0x000000b2, 0x000001b7, 0x00000001, 0x00000028, 0x000001b3, 0x000001b6, 0x0006015a,
        0x000000b2, 0x000001ba, 0x000000ad, 0x000001b7, 0x0000002a, 0x0007000c, 0x000000b2, 0x000001bb,
        0x00000001, 0x00000028, 0x000001b7, 0x000001ba, 0x0007000c, 0x000000b2, 0x000001bf, 0x00000001,
        0x00000028, 0x000003fd, 0x000001bb, 0x00050051, 0x0000001e, 0x000001c2, 0x000003fd, 0x00000000,
        0x000500ba, 0x0000002c, 0x000001c4, 0x000001c2, 0x000001c3, 0x000300f7, 0x000001c6, 0x00000000,
        0x000400fa, 0x000001c4, 0x000001c5, 0x000001c6, 0x000200f8, 0x000001c5, 0x00050051, 0x0000001e,
        0x000001c8, 0x000001bf, 0x00000000, 0x000500ba, 0x0000002c, 0x000001c9, 0x000001c8, 0x000001c3,
        0x000200f9, 0x000001c6, 0x000200f8, 0x000001c6, 0x000700f5, 0x0000002c, 0x000001ca, 0x000001c4,
        0x000001a1, 0x000001c9, 0x000001c5, 0x000300f7, 0x000001cd, 0x00000000, 0x000400fa, 0x000001ca,
        0x000001cc, 0x000001d4, 0x000200f8, 0x000001cc, 0x00050051, 0x0000001e, 0x000001d1, 0x000001bf,
        0x00000000, 0x00050083, 0x0000001e, 0x000001d2, 0x000001c2, 0x000001d1, 0x0006000c, 0x0000001e,
        0x000001d3, 0x00000001, 0x0000001b, 0x000001d2, 0x000200f9, 0x000001cd, 0x000200f8, 0x000001d4,
        0x000200f9, 0x000001cd, 0x000200f8, 0x000001cd, 0x000700f5, 0x0000001e, 0x00000402, 0x000001d3,
        0x000001cc, 0x000000b8, 0x000001d4, 0x00050051, 0x0000001e, 0x000001d7, 0x000003fd, 0x00000001,
        0x000500ba, 0x0000002c, 0x000001d8, 0x000001d7, 0x000001c3, 0x000300f7, 0x000001da, 0x00000000,
        0x000400fa, 0x000001d8, 0x000001d9, 0x000001da, 0x000200f8, 0x000001d9, 0x00050051, 0x0000001e,
        0x000001dc, 0x000001bf, 0x00000001, 0x000500ba, 0x0000002c, 0x000001dd, 0x000001dc, 0x000001c3,
        0x000200f9, 0x000001da, 0x000200f8, 0x000001da, 0x000700f5, 0x0000002c, 0x000001de, 0x000001d8,
        0x000001cd, 0x000001dd, 0x000001d9, 0x000300f7, 0x000001e1, 0x00000000, 0x000400fa, 0x000001de,
        0x000001e0, 0x000001e8, 0x000200f8, 0x000001e0, 0x00050051, 0x0000001e, 0x000001e5, 0x000001bf,
        0x00000001, 0x00050083, 0x0000001e, 0x000001e6, 0x000001d7, 0x000001e5, 0x0006000c, 0x0000001e,
        0x000001e7, 0x00000001, 0x0000001b, 0x000001e6, 0x000200f9, 0x000001e1, 0x000200f8, 0x000001e8,
        0x000200f9, 0x000001e1, 0x000200f8, 0x000001e1, 0x000700f5, 0x0000001e, 0x00000405, 0x000001e7,
        0x000001e0, 0x000000b8, 0x000001e8, 0x00050051, 0x0000001e, 0x000001eb, 0x000003fd, 0x00000002,
        0x000500ba, 0x0000002c, 0x000001ec, 0x000001eb, 0x000001c3, 0x000300f7, 0x000001ee, 0x00000000,
        0x000400fa, 0x000001ec, 0x000001ed, 0x000001ee, 0x000200f8, 0x000001ed, 0x00050051, 0x0000001e,
        0x000001f0, 0x000001bf, 0x00000002, 0x000500ba, 0x0000002c, 0x000001f1, 0x000001f0, 0x000001c3,
        0x000200f9, 0x000001ee, 0x000200f8, 0x000001ee, 0x000700f5, 0x0000002c, 0x000001f2, 0x000001ec,
        0x000001e1, 0x000001f1, 0x000001ed, 0x000300f7, 0x000001f5, 0x00000000, 0x000400fa, 0x000001f2,
        0x000001f4, 0x000001fc, 0x000200f8, 0x000001f4, 0x00050051, 0x0000001e, 0x000001f9, 0x000001bf,
        0x00000002, 0x00050083, 0x0000001e, 0x000001fa, 0x000001eb, 0x000001f9, 0x0006000c, 0x0000001e,
        0x000001fb, 0x00000001, 0x0000001b, 0x000001fa, 0x000200f9, 0x000001f5, 0x000200f8, 0x000001fc,
        0x000200f9, 0x000001f5, 0x000200f8, 0x000001f5, 0x000700f5, 0x0000001e, 0x00000408, 0x000001fb,
        0x000001f4, 0x000000b8, 0x000001fc, 0x00050051, 0x0000001e, 0x000001ff, 0x000003fd, 0x00000003,
        0x000500ba, 0x0000002c, 0x00000200, 0x000001ff, 0x000001c3, 0x000300f7, 0x00000202, 0x00000000,
        0x000400fa, 0x00000200, 0x00000201, 0x00000202, 0x000200f8, 0x00000201, 0x00050051, 0x0000001e,
        0x00000204, 0x000001bf, 0x00000003, 0x000500ba, 0x0000002c, 0x00000205, 0x00000204, 0x000001c3,
        0x000200f9, 0x00000202, 0x000200f8, 0x00000202, 0x000700f5, 0x0000002c, 0x00000206, 0x00000200,
        0x000001f5, 0x00000205, 0x00000201, 0x000300f7, 0x00000209, 0x00000000, 0x000400fa, 0x00000206,
        0x00000208, 0x00000210, 0x000200f8, 0x00000208, 0x00050051, 0x0000001e, 0x0000020d, 0x000001bf,
        0x00000003, 0x00050083, 0x0000001e, 0x0000020e, 0x000001ff, 0x0000020d, 0x0006000c, 0x0000001e,
        0x0000020f, 0x00000001, 0x0000001b, 0x0000020e, 0x000200f9, 0x00000209, 0x000200f8, 0x00000210,
        0x000200f9, 0x00000209, 0x000200f8, 0x00000209, 0x000700f5, 0x0000001e, 0x0000040b, 0x0000020f,
        0x00000208, 0x000000b8, 0x00000210, 0x00070050, 0x000000b2, 0x00000212, 0x00000402, 0x00000405,
        0x00000408, 0x0000040b, 0x0003003e, 0x000001c0, 0x00000212, 0x000300f7, 0x00000217, 0x00000000,
        0x000400fa, 0x0000019d, 0x00000216, 0x0000021c, 0x000200f8, 0x00000216, 0x00050083, 0x000000b2,
        0x0000021a, 0x000003f7, 0x000001bf, 0x0006000c, 0x000000b2, 0x0000021b, 0x00000001, 0x0000001b,
        0x0000021a, 0x000200f9, 0x00000217, 0x000200f8, 0x0000021c, 0x000200f9, 0x00000217, 0x000200f8,
        0x00000217, 0x000700f5, 0x000000b2, 0x00000414, 0x0000021b, 0x00000216, 0x000000b9, 0x0000021c,
        0x0003003e, 0x00000213, 0x00000414, 0x0006015a, 0x000000b2, 0x00000221, 0x000000ad, 0x00000414,
        0x00000015, 0x00050081, 0x000000b2, 0x00000223, 0x00000414, 0x00000221, 0x0006015a, 0x000000b2,
        0x00000225, 0x000000ad, 0x00000223, 0x0000009d, 0x00050081, 0x000000b2, 0x00000227, 0x00000223,
        0x00000225, 0x0006015a, 0x000000b2, 0x00000229, 0x000000ad, 0x00000227, 0x0000001a, 0x00050081,
        0x000000b2, 0x0000022b, 0x00000227, 0x00000229, 0x0006015a, 0x000000b2, 0x0000022d, 0x000000ad,
        0x0000022b, 0x0000002a, 0x00050081, 0x000000b2, 0x0000022f, 0x0000022b, 0x0000022d, 0x00050085,
        0x000000b2, 0x00000233, 0x000003df, 0x00000212, 0x00050081, 0x000000b2, 0x00000235, 0x00000233,
        0x0000022f, 0x000200f9, 0x00000237, 0x000200f8, 0x00000237, 0x000700f5, 0x00000006, 0x00000425,
        0x0000000c, 0x00000217, 0x0000025c, 0x00000238, 0x000500b0, 0x0000002c, 0x0000023d, 0x00000425,
        0x0000001a, 0x000400f6, 0x00000239, 0x00000238, 0x00000000, 0x000400fa, 0x0000023d, 0x00000238,
        0x00000239, 0x000200f8, 0x00000238, 0x00050041, 0x000000ef, 0x00000240, 0x000001c0, 0x00000425,
        0x0004003d, 0x0000001e, 0x00000241, 0x00000240, 0x00050041, 0x000000b3, 0x00000242, 0x000000c4,
        0x00000425, 0x0004003d, 0x000000b2, 0x00000243, 0x00000242, 0x0005008e, 0x000000b2, 0x00000244,
        0x00000243, 0x00000241, 0x0003003e, 0x00000242, 0x00000244, 0x0004003d, 0x0000001e, 0x00000249,
        0x00000240, 0x00050041, 0x000000b3, 0x0000024a, 0x000000c7, 0x00000425, 0x0004003d, 0x000000b2,
        0x0000024b, 0x0000024a, 0x0005008e, 0x000000b2, 0x0000024c, 0x0000024b, 0x00000249, 0x0003003e,
        0x0000024a, 0x0000024c, 0x00050080, 0x00000006, 0x00000254, 0x00000040, 0x00000425, 0x00050041,
        0x000000ef, 0x00000257, 0x00000213, 0x00000425, 0x0004003d, 0x0000001e, 0x00000258, 0x00000257,
        0x00060041, 0x00000259, 0x0000025a, 0x00000251, 0x00000254, 0x0000003a, 0x0003003e, 0x0000025a,
        0x00000258, 0x00050080, 0x00000006, 0x0000025c, 0x00000425, 0x00000078, 0x000200f9, 0x00000237,
        0x000200f8, 0x00000239, 0x000400e0, 0x0000009d, 0x0000009d, 0x0000014f, 0x000300f7, 0x0000026f,
        0x00000000, 0x000400fa, 0x000000ec, 0x0000026e, 0x000002cb, 0x000200f8, 0x0000026e, 0x00050080,
        0x00000006, 0x00000277, 0x000000d1, 0x000000e5, 0x00050084, 0x00000006, 0x00000278, 0x00000277,
        0x0000001a, 0x00050080, 0x00000006, 0x0000027a, 0x00000278, 0x000000e8, 0x00060041, 0x000000fc,
        0x0000027b, 0x00000274, 0x0000004d, 0x0000027a, 0x0004003d, 0x000000f1, 0x0000027c, 0x0000027b,
        0x00040073, 0x0000001e, 0x0000027d, 0x0000027c, 0x00050084, 0x00000006, 0x00000288, 0x00000277,
        0x0000011f, 0x00050084, 0x00000006, 0x0000028a, 0x000000e1, 0x0000009d, 0x00050080, 0x00000006,
        0x0000028b, 0x00000288, 0x0000028a, 0x00060041, 0x0000028d, 0x0000028e, 0x00000284, 0x0000004d,
        0x0000028b, 0x0004003d, 0x0000027e, 0x0000028f, 0x0000028e, 0x00050080, 0x00000006, 0x00000298,
        0x0000028b, 0x00000015, 0x00060041, 0x0000028d, 0x00000299, 0x00000284, 0x0000004d, 0x00000298,
        0x0004003d, 0x0000027e, 0x0000029a, 0x00000299, 0x00050051, 0x00000006, 0x0000029f, 0x0000028f,
        0x00000000, 0x00050051, 0x00000006, 0x000002a1, 0x0000028f, 0x00000001, 0x00050051, 0x00000006,
        0x000002a3, 0x0000029a, 0x00000000, 0x00050051, 0x00000006, 0x000002a5, 0x0000029a, 0x00000001,
        0x00070050, 0x0000029b, 0x000002a6, 0x0000029f, 0x000002a1, 0x000002a3, 0x000002a5, 0x0003003e,
        0x0000029d, 0x000002a6, 0x000200f9, 0x000002a8, 0x000200f8, 0x000002a8, 0x000700f5, 0x00000006,
        0x00000433, 0x0000000c, 0x0000026e, 0x000002ca, 0x000002a9, 0x000500b0, 0x0000002c, 0x000002ae,
        0x00000433, 0x0000001a, 0x000400f6, 0x000002aa, 0x000002a9, 0x00000000, 0x000400fa, 0x000002ae,
        0x000002a9, 0x000002aa, 0x000200f8, 0x000002a9, 0x00050041, 0x00000007, 0x000002b1, 0x0000029d,
        0x00000433, 0x0004003d, 0x00000006, 0x000002b2, 0x000002b1, 0x0004007c, 0x00000022, 0x000002b3,
        0x000002b2, 0x00050084, 0x00000006, 0x000002b6, 0x000000e1, 0x0000001a, 0x00050080, 0x00000006,
        0x000002b8, 0x000002b6, 0x00000433, 0x000600ca, 0x00000022, 0x000002ba, 0x000002b3, 0x0000004d,
        0x00000129, 0x0004006f, 0x0000001e, 0x000002bb, 0x000002ba, 0x000600ca, 0x00000022, 0x000002bd,
        0x000002b3, 0x00000129, 0x00000129, 0x0004006f, 0x0000001e, 0x000002be, 0x000002bd, 0x000600ca,
        0x00000022, 0x000002c0, 0x000002b3, 0x00000130, 0x00000129, 0x0004006f, 0x0000001e, 0x000002c1,
        0x000002c0, 0x000600ca, 0x00000022, 0x000002c3, 0x000002b3, 0x00000134, 0x00000129, 0x0004006f,
        0x0000001e, 0x000002c4, 0x000002c3, 0x00070050, 0x000000b2, 0x000002c5, 0x000002bb, 0x000002be,
        0x000002c1, 0x000002c4, 0x0005008e, 0x000000b2, 0x000002c7, 0x000002c5, 0x0000027d, 0x00060041,
        0x0000013a, 0x000002c8, 0x00000122, 0x000000dd, 0x000002b8, 0x0003003e, 0x000002c8, 0x000002c7,
        0x00050080, 0x00000006, 0x000002ca, 0x00000433, 0x00000078, 0x000200f9, 0x000002a8, 0x000200f8,
        0x000002aa, 0x000200f9, 0x0000026f, 0x000200f8, 0x000002cb, 0x000200f9, 0x000002cd, 0x000200f8,
        0x000002cd, 0x000700f5, 0x00000006, 0x00000432, 0x0000000c, 0x000002cb, 0x000002db, 0x000002ce,
        0x000500b0, 0x0000002c, 0x000002d3, 0x00000432, 0x0000001a, 0x000400f6, 0x000002cf, 0x000002ce,
        0x00000000, 0x000400fa, 0x000002d3, 0x000002ce, 0x000002cf, 0x000200f8, 0x000002ce, 0x00050084,
        0x00000006, 0x000002d6, 0x000000e1, 0x0000001a, 0x00050080, 0x00000006, 0x000002d8, 0x000002d6,
        0x00000432, 0x00060041, 0x0000013a, 0x000002d9, 0x00000122, 0x000000dd, 0x000002d8, 0x0003003e,
        0x000002d9, 0x000000b9, 0x00050080, 0x00000006, 0x000002db, 0x00000432, 0x00000078, 0x000200f9,
        0x000002cd, 0x000200f8, 0x000002cf, 0x000200f9, 0x0000026f, 0x000200f8, 0x0000026f, 0x000400e0,
        0x0000009d, 0x0000009d, 0x0000014f, 0x00050084, 0x00000006, 0x000002de, 0x0000003a, 0x0000009d,
        0x00050080, 0x00000006, 0x000002e1, 0x000002de, 0x00000015, 0x000200f9, 0x000002e3, 0x000200f8,
        0x000002e3, 0x000700f5, 0x00000006, 0x00000434, 0x0000000c, 0x0000026f, 0x00000316, 0x000002e6,
        0x000500b0, 0x0000002c, 0x000002e9, 0x00000434, 0x0000011f, 0x000400f6, 0x000002e5, 0x000002e6,
        0x00000000, 0x000400fa, 0x000002e9, 0x000002e4, 0x000002e5, 0x000200f8, 0x000002e4, 0x00060041,
        0x0000013a, 0x000002ed, 0x00000122, 0x00000434, 0x000002de, 0x0004003d, 0x000000b2, 0x000002ee,
        0x000002ed, 0x00060041, 0x0000013a, 0x000002f2, 0x00000122, 0x00000434, 0x000002e1, 0x0004003d,
        0x000000b2, 0x000002f3, 0x000002f2, 0x000200f9, 0x000002f5, 0x000200f8, 0x000002f5, 0x000700f5,
        0x00000006, 0x00000439, 0x0000000c, 0x000002e4, 0x00000314, 0x000002f6, 0x000500b0, 0x0000002c,
        0x000002fb, 0x00000439, 0x0000001a, 0x000400f6, 0x000002f7, 0x000002f6, 0x00000000, 0x000400fa,
        0x000002fb, 0x000002f6, 0x000002f7, 0x000200f8, 0x000002f6, 0x00050080, 0x00000006, 0x000002ff,
        0x00000040, 0x00000439, 0x00060041, 0x00000259, 0x00000301, 0x00000251, 0x000002ff, 0x00000434,
        0x0004003d, 0x0000001e, 0x00000302, 0x00000301, 0x0005008e, 0x000000b2, 0x00000306, 0x000002ee,
        0x00000302, 0x00050041, 0x000000b3, 0x00000307, 0x000000c4, 0x00000439, 0x0004003d, 0x000000b2,
        0x00000308, 0x00000307, 0x00050081, 0x000000b2, 0x00000309, 0x00000308, 0x00000306, 0x0003003e,
        0x00000307, 0x00000309, 0x0005008e, 0x000000b2, 0x0000030e, 0x000002f3, 0x00000302, 0x00050041,
        0x000000b3, 0x0000030f, 0x000000c7, 0x00000439, 0x0004003d, 0x000000b2, 0x00000310, 0x0000030f,
        0x00050081, 0x000000b2, 0x00000311, 0x00000310, 0x0000030e, 0x0003003e, 0x0000030f, 0x00000311,
        0x00050080, 0x00000006, 0x00000314, 0x00000439, 0x00000078, 0x000200f9, 0x000002f5, 0x000200f8,
        0x000002f7, 0x000200f9, 0x000002e6, 0x000200f8, 0x000002e6, 0x00050080, 0x00000006, 0x00000316,
        0x00000434, 0x00000078, 0x000200f9, 0x000002e3, 0x000200f8, 0x000002e5, 0x000400e0, 0x0000009d,
        0x0000009d, 0x0000014f, 0x000200f9, 0x000000d6, 0x000200f8, 0x000000d6, 0x00050080, 0x00000006,
        0x00000318, 0x000003de, 0x0000011f, 0x000200f9, 0x000000d3, 0x000200f8, 0x000000d5, 0x000300f7,
        0x0000031b, 0x00000000, 0x000400fa, 0x00000050, 0x0000031a, 0x0000031b, 0x000200f8, 0x0000031a,
        0x00050084, 0x00000006, 0x0000031e, 0x0000003a, 0x0000009d, 0x00050080, 0x00000006, 0x00000321,
        0x0000031e, 0x00000015, 0x00050051, 0x0000001e, 0x00000324, 0x000003df, 0x00000000, 0x000500ba,
        0x0000002c, 0x00000325, 0x00000324, 0x000000b8, 0x000300f7, 0x00000328, 0x00000000, 0x000400fa,
        0x00000325, 0x00000327, 0x0000032d, 0x000200f8, 0x00000327, 0x00050088, 0x0000001e, 0x0000032c,
        0x00000329, 0x00000324, 0x000200f9, 0x00000328, 0x000200f8, 0x0000032d, 0x000200f9, 0x00000328,
        0x000200f8, 0x00000328, 0x000700f5, 0x0000001e, 0x000003e1, 0x0000032c, 0x00000327, 0x000000b8,
        0x0000032d, 0x00050051, 0x0000001e, 0x00000330, 0x000003df, 0x00000001, 0x000500ba, 0x0000002c,
        0x00000331, 0x00000330, 0x000000b8, 0x000300f7, 0x00000334, 0x00000000, 0x000400fa, 0x00000331,
        0x00000333, 0x00000338, 0x000200f8, 0x00000333, 0x00050088, 0x0000001e, 0x00000337, 0x00000329,
        0x00000330, 0x000200f9, 0x00000334, 0x000200f8, 0x00000338, 0x000200f9, 0x00000334, 0x000200f8,
        0x00000334, 0x000700f5, 0x0000001e, 0x000003e3, 0x00000337, 0x00000333, 0x000000b8, 0x00000338,
        0x00050051, 0x0000001e, 0x0000033b, 0x000003df, 0x00000002, 0x000500ba, 0x0000002c, 0x0000033c,
        0x0000033b, 0x000000b8, 0x000300f7, 0x0000033f, 0x00000000, 0x000400fa, 0x0000033c, 0x0000033e,
        0x00000343, 0x000200f8, 0x0000033e, 0x00050088, 0x0000001e, 0x00000342, 0x00000329, 0x0000033b,
        0x000200f9, 0x0000033f, 0x000200f8, 0x00000343, 0x000200f9, 0x0000033f, 0x000200f8, 0x0000033f,
        0x000700f5, 0x0000001e, 0x000003e5, 0x00000342, 0x0000033e, 0x000000b8, 0x00000343, 0x00050051,
        0x0000001e, 0x00000346, 0x000003df, 0x00000003, 0x000500ba, 0x0000002c, 0x00000347, 0x00000346,
        0x000000b8, 0x000300f7, 0x0000034a, 0x00000000, 0x000400fa, 0x00000347, 0x00000349, 0x0000034e,
        0x000200f8, 0x00000349, 0x00050088, 0x0000001e, 0x0000034d, 0x00000329, 0x00000346, 0x000200f9,
        0x0000034a, 0x000200f8, 0x0000034e, 0x000200f9, 0x0000034a, 0x000200f8, 0x0000034a, 0x000700f5,
        0x0000001e, 0x000003e7, 0x0000034d, 0x00000349, 0x000000b8, 0x0000034e, 0x00070050, 0x000000b2,
        0x00000350, 0x000003e1, 0x000003e3, 0x000003e5, 0x000003e7, 0x0003003e, 0x00000322, 0x00000350,
        0x000200f9, 0x00000352, 0x000200f8, 0x00000352, 0x000700f5, 0x00000006, 0x000003e8, 0x0000000c,
        0x0000034a, 0x000003ad, 0x00000355, 0x000500b0, 0x0000002c, 0x00000358, 0x000003e8, 0x0000001a,
        0x000400f6, 0x00000354, 0x00000355, 0x00000000, 0x000400fa, 0x00000358, 0x00000353, 0x00000354,
        0x000200f8, 0x00000353, 0x00050041, 0x00000024, 0x0000035b, 0x00000021, 0x00000078, 0x0004003d,
        0x00000006, 0x0000035c, 0x0000035b, 0x00050084, 0x00000006, 0x0000035d, 0x0000004a, 0x0000035c,
        0x00050080, 0x00000006, 0x0000035f, 0x0000035d, 0x00000046, 0x00050080, 0x00000006, 0x00000361,
        0x0000035f, 0x000003e8, 0x00050084, 0x00000006, 0x00000362, 0x00000361, 0x0000007f, 0x00050041,
        0x000000b3, 0x00000365, 0x000000c4, 0x000003e8, 0x0004003d, 0x000000b2, 0x00000366, 0x00000365,
        0x00050041, 0x000000ef, 0x00000368, 0x00000322, 0x000003e8, 0x0004003d, 0x0000001e, 0x00000369,
        0x00000368, 0x0005008e, 0x000000b2, 0x0000036a, 0x00000366, 0x00000369, 0x00050041, 0x000000b3,
        0x0000036d, 0x000000c7, 0x000003e8, 0x0004003d, 0x000000b2, 0x0000036e, 0x0000036d, 0x0004003d,
        0x0000001e, 0x00000371, 0x00000368, 0x0005008e, 0x000000b2, 0x00000372, 0x0000036e, 0x00000371,
        0x000300f7, 0x00000375, 0x00000000, 0x000400fa, 0x00000033, 0x00000374, 0x00000375, 0x000200f8,
        0x00000374, 0x00050080, 0x00000006, 0x0000037d, 0x00000362, 0x0000031e, 0x00060041, 0x00000168,
        0x0000037e, 0x0000037a, 0x0000004d, 0x0000037d, 0x0004003d, 0x000000b2, 0x0000037f, 0x0000037e,
        0x0008000c, 0x000000b2, 0x00000384, 0x00000001, 0x0000002b, 0x0000037f, 0x00000381, 0x00000383,
        0x00050080, 0x00000006, 0x00000388, 0x00000362, 0x00000321, 0x00060041, 0x00000168, 0x00000389,
        0x0000037a, 0x0000004d, 0x00000388, 0x0004003d, 0x000000b2, 0x0000038a, 0x00000389, 0x0008000c,
        0x000000b2, 0x0000038b, 0x00000001, 0x0000002b, 0x0000038a, 0x00000381, 0x00000383, 0x0004007f,
        0x000000b2, 0x0000038d, 0x00000384, 0x0006000c, 0x000000b2, 0x0000038e, 0x00000001, 0x0000001b,
        0x0000038d, 0x00050081, 0x000000b2, 0x00000390, 0x0000044a, 0x0000038e, 0x00050088, 0x000000b2,
        0x00000392, 0x0000044a, 0x00000390, 0x00050085, 0x000000b2, 0x00000394, 0x0000036a, 0x00000392,
        0x0004007f, 0x000000b2, 0x00000396, 0x0000038b, 0x0006000c, 0x000000b2, 0x00000397, 0x00000001,
        0x0000001b, 0x00000396, 0x00050081, 0x000000b2, 0x00000399, 0x0000044a, 0x00000397, 0x00050088,
        0x000000b2, 0x0000039b, 0x0000044a, 0x00000399, 0x00050085, 0x000000b2, 0x0000039d, 0x00000372,
        0x0000039b, 0x000200f9, 0x00000375, 0x000200f8, 0x00000375, 0x000700f5, 0x000000b2, 0x000003ea,
        0x00000372, 0x00000353, 0x0000039d, 0x00000374, 0x000700f5, 0x000000b2, 0x000003e9, 0x0000036a,
        0x00000353, 0x00000394, 0x00000374, 0x00050080, 0x00000006, 0x000003a4, 0x00000362, 0x0000031e,
        0x00060041, 0x00000168, 0x000003a6, 0x000003a1, 0x0000004d, 0x000003a4, 0x0003003e, 0x000003a6,
        0x000003e9, 0x00050080, 0x00000006, 0x000003a9, 0x00000362, 0x00000321, 0x00060041, 0x00000168,
        0x000003ab, 0x000003a1, 0x0000004d, 0x000003a9, 0x0003003e, 0x000003ab, 0x000003ea, 0x000200f9,
        0x00000355, 0x000200f8, 0x00000355, 0x00050080, 0x00000006, 0x000003ad, 0x000003e8, 0x00000078,
        0x000200f9, 0x00000352, 0x000200f8, 0x00000354, 0x000200f9, 0x0000031b, 0x000200f8, 0x0000031b,
        0x000100fd, 0x00010038,
    ];

    //   4. `VK_ATTN_VERIFY_F16_SPV`: Split-KV Flash-Decoding verify shader (128-thread 32x4,
    //      exact FP32 QK^T/online-softmax/PV over prefix [0..pos0) for T=1..=16, any GQA group,
    //      compiled with `glslc --target-env=vulkan1.2 -O` and validated with `spirv-val`).
    //      Bindings (reuses `dsl_f16`): 0=Q(vec4), 1=K(f16vec4), 2=V^T(f16vec4), 3=Part(vec4), 4=ML(vec2).
    #[rustfmt::skip]
    const VK_ATTN_VERIFY_F16_SPV: &[u32] = &[
        0x07230203, 0x00010500, 0x00070000, 0x00000181, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
        0x00000009, 0x00020011, 0x0000003d, 0x00020011, 0x00000041, 0x00020011, 0x00001151, 0x0006000b,
        0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
        0x0011000f, 0x00000005, 0x00000002, 0x6e69616d, 0x00000000, 0x00000003, 0x00000004, 0x00000005,
        0x00000006, 0x00000007, 0x00000008, 0x00000009, 0x0000000a, 0x0000000b, 0x0000000c, 0x0000000d,
        0x0000000e, 0x00060010, 0x00000002, 0x00000011, 0x00000080, 0x00000001, 0x00000001, 0x00030047,
        0x00000003, 0x00000000, 0x00040047, 0x00000003, 0x0000000b, 0x00000024, 0x00040047, 0x00000005,
        0x0000000b, 0x0000001a, 0x00040047, 0x00000006, 0x0000000b, 0x0000001b, 0x00030047, 0x0000000f,
        0x00000002, 0x00050048, 0x0000000f, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x0000000f,
        0x00000001, 0x00000023, 0x00000004, 0x00050048, 0x0000000f, 0x00000002, 0x00000023, 0x00000008,
        0x00050048, 0x0000000f, 0x00000003, 0x00000023, 0x0000000c, 0x00050048, 0x0000000f, 0x00000004,
        0x00000023, 0x00000010, 0x00050048, 0x0000000f, 0x00000005, 0x00000023, 0x00000014, 0x00050048,
        0x0000000f, 0x00000006, 0x00000023, 0x00000018, 0x00050048, 0x0000000f, 0x00000007, 0x00000023,
        0x0000001c, 0x00040047, 0x00000010, 0x00000006, 0x00000010, 0x00030047, 0x00000011, 0x00000002,
        0x00040048, 0x00000011, 0x00000000, 0x00000018, 0x00050048, 0x00000011, 0x00000000, 0x00000023,
        0x00000000, 0x00030047, 0x00000008, 0x00000018, 0x00040047, 0x00000008, 0x00000021, 0x00000000,
        0x00040047, 0x00000008, 0x00000022, 0x00000000, 0x00040047, 0x00000012, 0x00000006, 0x00000008,
        0x00030047, 0x00000013, 0x00000002, 0x00040048, 0x00000013, 0x00000000, 0x00000018, 0x00050048,
        0x00000013, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x0000000a, 0x00000018, 0x00040047,
        0x0000000a, 0x00000021, 0x00000001, 0x00040047, 0x0000000a, 0x00000022, 0x00000000, 0x00040047,
        0x00000014, 0x00000006, 0x00000008, 0x00030047, 0x00000015, 0x00000002, 0x00040048, 0x00000015,
        0x00000000, 0x00000018, 0x00050048, 0x00000015, 0x00000000, 0x00000023, 0x00000000, 0x00030047,
        0x0000000b, 0x00000018, 0x00040047, 0x0000000b, 0x00000021, 0x00000002, 0x00040047, 0x0000000b,
        0x00000022, 0x00000000, 0x00040047, 0x00000016, 0x00000006, 0x00000010, 0x00030047, 0x00000017,
        0x00000002, 0x00040048, 0x00000017, 0x00000000, 0x00000019, 0x00050048, 0x00000017, 0x00000000,
        0x00000023, 0x00000000, 0x00030047, 0x0000000d, 0x00000019, 0x00040047, 0x0000000d, 0x00000021,
        0x00000003, 0x00040047, 0x0000000d, 0x00000022, 0x00000000, 0x00040047, 0x00000018, 0x00000006,
        0x00000008, 0x00030047, 0x00000019, 0x00000002, 0x00040048, 0x00000019, 0x00000000, 0x00000019,
        0x00050048, 0x00000019, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x0000000e, 0x00000019,
        0x00040047, 0x0000000e, 0x00000021, 0x00000004, 0x00040047, 0x0000000e, 0x00000022, 0x00000000,
        0x00040047, 0x0000001a, 0x0000000b, 0x00000019, 0x00030047, 0x0000001b, 0x00000000, 0x00020013,
        0x0000001c, 0x00030021, 0x0000001d, 0x0000001c, 0x00030016, 0x0000001e, 0x00000020, 0x00040020,
        0x0000001f, 0x00000007, 0x0000001e, 0x00040015, 0x00000020, 0x00000020, 0x00000000, 0x00040020,
        0x00000021, 0x00000007, 0x00000020, 0x00040020, 0x00000022, 0x00000001, 0x00000020, 0x0004003b,
        0x00000022, 0x00000003, 0x00000001, 0x0004002b, 0x00000020, 0x00000023, 0x00000020, 0x00020014,
        0x00000024, 0x0004002b, 0x00000020, 0x00000025, 0x00000010, 0x0004002b, 0x00000020, 0x00000026,
        0x00000003, 0x0004002b, 0x00000020, 0x00000027, 0x00000008, 0x0004002b, 0x00000020, 0x00000028,
        0x00000004, 0x0004002b, 0x00000020, 0x00000029, 0x00000002, 0x0004002b, 0x00000020, 0x0000002a,
        0x00000001, 0x0004001c, 0x0000002b, 0x0000001e, 0x00000023, 0x0004001c, 0x0000002c, 0x0000002b,
        0x00000028, 0x00040020, 0x0000002d, 0x00000004, 0x0000002c, 0x0004003b, 0x0000002d, 0x00000004,
        0x00000004, 0x00040020, 0x0000002e, 0x00000004, 0x0000001e, 0x0004002b, 0x00000020, 0x0000002f,
        0x00000108, 0x00040015, 0x00000030, 0x00000020, 0x00000001, 0x0004002b, 0x00000030, 0x00000031,
        0x00000000, 0x0004002b, 0x00000030, 0x00000032, 0x00000001, 0x00040017, 0x00000033, 0x00000020,
        0x00000003, 0x00040020, 0x00000034, 0x00000001, 0x00000033, 0x0004003b, 0x00000034, 0x00000005,
        0x00000001, 0x0004002b, 0x00000020, 0x00000035, 0x00000000, 0x0004003b, 0x00000034, 0x00000006,
        0x00000001, 0x0004002b, 0x00000020, 0x00000036, 0x0000001f, 0x0004002b, 0x00000020, 0x00000037,
        0x00000005, 0x000a001e, 0x0000000f, 0x00000020, 0x00000020, 0x00000020, 0x00000020, 0x0000001e,
        0x00000020, 0x00000020, 0x00000020, 0x00040020, 0x00000038, 0x00000009, 0x0000000f, 0x0004003b,
        0x00000038, 0x00000007, 0x00000009, 0x00040020, 0x00000039, 0x00000009, 0x00000020, 0x0004002b,
        0x00000030, 0x0000003a, 0x00000006, 0x0004002b, 0x00000030, 0x0000003b, 0x00000007, 0x0004002b,
        0x00000030, 0x0000003c, 0x00000003, 0x0004002b, 0x00000030, 0x0000003d, 0x00000002, 0x0004001c,
        0x0000003e, 0x00000024, 0x00000028, 0x00040020, 0x0000003f, 0x00000007, 0x0000003e, 0x00040020,
        0x00000040, 0x00000007, 0x00000024, 0x00040017, 0x00000041, 0x0000001e, 0x00000004, 0x0004001c,
        0x00000042, 0x00000041, 0x00000028, 0x00040020, 0x00000043, 0x00000007, 0x00000042, 0x0004002b,
        0x0000001e, 0x00000044, 0x00000000, 0x0007002c, 0x00000041, 0x00000045, 0x00000044, 0x00000044,
        0x00000044, 0x00000044, 0x00040020, 0x00000046, 0x00000007, 0x00000041, 0x0004001c, 0x00000047,
        0x0000001e, 0x00000028, 0x00040020, 0x00000048, 0x00000007, 0x00000047, 0x0004002b, 0x0000001e,
        0x00000049, 0xff7fffff, 0x0004001c, 0x0000004a, 0x00000020, 0x00000028, 0x00040020, 0x0000004b,
        0x00000007, 0x0000004a, 0x0003001d, 0x00000010, 0x00000041, 0x0003001e, 0x00000011, 0x00000010,
        0x00040020, 0x0000004c, 0x0000000c, 0x00000011, 0x0004003b, 0x0000004c, 0x00000008, 0x0000000c,
        0x00040020, 0x0000004d, 0x0000000c, 0x00000041, 0x0004002b, 0x00000030, 0x0000004e, 0x00000005,
        0x0004002b, 0x00000020, 0x0000004f, 0x00000080, 0x00030016, 0x00000050, 0x00000010, 0x00040017,
        0x00000051, 0x00000050, 0x00000004, 0x0004001c, 0x00000052, 0x00000051, 0x00000023, 0x0004001c,
        0x00000053, 0x00000052, 0x00000025, 0x00040020, 0x00000054, 0x00000004, 0x00000053, 0x0004003b,
        0x00000054, 0x00000009, 0x00000004, 0x0003001d, 0x00000012, 0x00000051, 0x0003001e, 0x00000013,
        0x00000012, 0x00040020, 0x00000055, 0x0000000c, 0x00000013, 0x0004003b, 0x00000055, 0x0000000a,
        0x0000000c, 0x00040020, 0x00000056, 0x0000000c, 0x00000051, 0x0004002b, 0x00000050, 0x00000057,
        0x00000000, 0x0007002c, 0x00000051, 0x00000058, 0x00000057, 0x00000057, 0x00000057, 0x00000057,
        0x00040020, 0x00000059, 0x00000004, 0x00000051, 0x0003001d, 0x00000014, 0x00000051, 0x0003001e,
        0x00000015, 0x00000014, 0x00040020, 0x0000005a, 0x0000000c, 0x00000015, 0x0004003b, 0x0000005a,
        0x0000000b, 0x0000000c, 0x0004002b, 0x00000020, 0x0000005b, 0x00000084, 0x0004001c, 0x0000005c,
        0x00000050, 0x0000005b, 0x0004001c, 0x0000005d, 0x0000005c, 0x00000025, 0x00040020, 0x0000005e,
        0x00000004, 0x0000005d, 0x0004003b, 0x0000005e, 0x0000000c, 0x00000004, 0x00040020, 0x0000005f,
        0x00000004, 0x00000050, 0x0004002b, 0x00000030, 0x00000060, 0x00000004, 0x00040020, 0x00000061,
        0x00000009, 0x0000001e, 0x0003001d, 0x00000016, 0x00000041, 0x0003001e, 0x00000017, 0x00000016,
        0x00040020, 0x00000062, 0x0000000c, 0x00000017, 0x0004003b, 0x00000062, 0x0000000d, 0x0000000c,
        0x00040017, 0x00000063, 0x0000001e, 0x00000002, 0x0003001d, 0x00000018, 0x00000063, 0x0003001e,
        0x00000019, 0x00000018, 0x00040020, 0x00000064, 0x0000000c, 0x00000019, 0x0004003b, 0x00000064,
        0x0000000e, 0x0000000c, 0x00040020, 0x00000065, 0x0000000c, 0x00000063, 0x0006002c, 0x00000033,
        0x0000001a, 0x0000004f, 0x0000002a, 0x0000002a, 0x00050036, 0x0000001c, 0x00000002, 0x00000000,
        0x0000001d, 0x000200f8, 0x00000066, 0x0004003b, 0x0000003f, 0x00000067, 0x00000007, 0x0004003b,
        0x00000043, 0x00000068, 0x00000007, 0x0004003b, 0x00000048, 0x00000069, 0x00000007, 0x0004003b,
        0x00000048, 0x0000006a, 0x00000007, 0x0004003b, 0x0000004b, 0x0000006b, 0x00000007, 0x0004003b,
        0x0000004b, 0x0000006c, 0x00000007, 0x0004003b, 0x00000043, 0x0000006d, 0x00000007, 0x00050041,
        0x00000022, 0x0000006e, 0x00000005, 0x00000035, 0x0004003d, 0x00000020, 0x0000006f, 0x0000006e,
        0x00050041, 0x00000022, 0x00000070, 0x00000005, 0x0000002a, 0x0004003d, 0x00000020, 0x00000071,
        0x00000070, 0x00050041, 0x00000022, 0x00000072, 0x00000005, 0x00000029, 0x0004003d, 0x00000020,
        0x00000073, 0x00000072, 0x00050084, 0x00000020, 0x00000074, 0x00000073, 0x00000025, 0x00050041,
        0x00000022, 0x00000075, 0x00000006, 0x00000035, 0x0004003d, 0x00000020, 0x00000076, 0x00000075,
        0x000500c7, 0x00000020, 0x00000077, 0x00000076, 0x00000036, 0x000500c2, 0x00000020, 0x00000078,
        0x00000076, 0x00000037, 0x00050041, 0x00000039, 0x00000079, 0x00000007, 0x00000031, 0x0004003d,
        0x00000020, 0x0000007a, 0x00000079, 0x00050041, 0x00000039, 0x0000007b, 0x00000007, 0x0000003a,
        0x0004003d, 0x00000020, 0x0000007c, 0x0000007b, 0x00050084, 0x00000020, 0x0000007d, 0x0000007a,
        0x0000007c, 0x00050041, 0x00000039, 0x0000007e, 0x00000007, 0x0000003c, 0x0004003d, 0x00000020,
        0x0000007f, 0x0000007e, 0x00050084, 0x00000020, 0x00000080, 0x0000006f, 0x0000007f, 0x00050080,
        0x00000020, 0x00000081, 0x00000080, 0x0000007f, 0x00050041, 0x00000039, 0x00000082, 0x00000007,
        0x0000003d, 0x0004003d, 0x00000020, 0x00000083, 0x00000082, 0x0007000c, 0x00000020, 0x00000084,
        0x00000001, 0x00000026, 0x00000081, 0x00000083, 0x000200f9, 0x00000085, 0x000200f8, 0x00000085,
        0x000700f5, 0x00000020, 0x00000086, 0x00000035, 0x00000066, 0x00000087, 0x00000088, 0x000500b0,
        0x00000024, 0x00000089, 0x00000086, 0x00000028, 0x000400f6, 0x0000008a, 0x00000088, 0x00000000,
        0x000400fa, 0x00000089, 0x0000008b, 0x0000008a, 0x000200f8, 0x0000008b, 0x00050080, 0x00000020,
        0x0000008c, 0x00000074, 0x00000078, 0x00050084, 0x00000020, 0x0000008d, 0x00000086, 0x00000028,
        0x00050080, 0x00000020, 0x0000008e, 0x0000008c, 0x0000008d, 0x000500b0, 0x00000024, 0x0000008f,
        0x0000008e, 0x0000007d, 0x00050041, 0x00000040, 0x00000090, 0x00000067, 0x00000086, 0x0003003e,
        0x00000090, 0x0000008f, 0x00050041, 0x00000046, 0x00000091, 0x00000068, 0x00000086, 0x0003003e,
        0x00000091, 0x00000045, 0x00050041, 0x0000001f, 0x00000092, 0x00000069, 0x00000086, 0x0003003e,
        0x00000092, 0x00000049, 0x00050041, 0x0000001f, 0x00000093, 0x0000006a, 0x00000086, 0x0003003e,
        0x00000093, 0x00000044, 0x0004003d, 0x00000024, 0x00000094, 0x00000090, 0x000300f7, 0x00000095,
        0x00000000, 0x000400fa, 0x00000094, 0x00000096, 0x00000097, 0x000200f8, 0x00000096, 0x00050086,
        0x00000020, 0x00000098, 0x0000008e, 0x0000007c, 0x00050084, 0x00000020, 0x00000099, 0x00000098,
        0x0000007c, 0x00050082, 0x00000020, 0x0000009a, 0x0000008e, 0x00000099, 0x00050084, 0x00000020,
        0x0000009b, 0x00000071, 0x0000007c, 0x00050080, 0x00000020, 0x0000009c, 0x0000009b, 0x0000009a,
        0x00050041, 0x00000021, 0x0000009d, 0x0000006b, 0x00000086, 0x0003003e, 0x0000009d, 0x00000098,
        0x00050041, 0x00000021, 0x0000009e, 0x0000006c, 0x00000086, 0x0003003e, 0x0000009e, 0x0000009c,
        0x00050041, 0x00000039, 0x0000009f, 0x00000007, 0x00000032, 0x0004003d, 0x00000020, 0x000000a0,
        0x0000009f, 0x00050084, 0x00000020, 0x000000a1, 0x00000098, 0x000000a0, 0x00050080, 0x00000020,
        0x000000a2, 0x000000a1, 0x0000009c, 0x00050084, 0x00000020, 0x000000a3, 0x000000a2, 0x00000023,
        0x00050080, 0x00000020, 0x000000a4, 0x000000a3, 0x00000077, 0x00060041, 0x0000004d, 0x000000a5,
        0x00000008, 0x00000031, 0x000000a4, 0x0004003d, 0x00000041, 0x000000a6, 0x000000a5, 0x00050041,
        0x00000046, 0x000000a7, 0x0000006d, 0x00000086, 0x0003003e, 0x000000a7, 0x000000a6, 0x000200f9,
        0x00000095, 0x000200f8, 0x00000097, 0x00050041, 0x00000021, 0x000000a8, 0x0000006b, 0x00000086,
        0x0003003e, 0x000000a8, 0x00000035, 0x00050041, 0x00000021, 0x000000a9, 0x0000006c, 0x00000086,
        0x0003003e, 0x000000a9, 0x00000035, 0x00050041, 0x00000046, 0x000000aa, 0x0000006d, 0x00000086,
        0x0003003e, 0x000000aa, 0x00000045, 0x000200f9, 0x00000095, 0x000200f8, 0x00000095, 0x000200f9,
        0x00000088, 0x000200f8, 0x00000088, 0x00050080, 0x00000020, 0x00000087, 0x00000086, 0x00000032,
        0x000200f9, 0x00000085, 0x000200f8, 0x0000008a, 0x00050041, 0x00000039, 0x000000ab, 0x00000007,
        0x0000004e, 0x0004003d, 0x00000020, 0x000000ac, 0x000000ab, 0x00050041, 0x00000039, 0x000000ad,
        0x00000007, 0x0000003b, 0x0004003d, 0x00000020, 0x000000ae, 0x000000ad, 0x00050084, 0x00000020,
        0x000000af, 0x00000071, 0x000000ac, 0x00050084, 0x00000020, 0x000000b0, 0x00000071, 0x0000004f,
        0x00050080, 0x00000020, 0x000000b1, 0x000000b0, 0x00000076, 0x00050084, 0x00000020, 0x000000b2,
        0x000000b1, 0x000000ae, 0x000200f9, 0x000000b3, 0x000200f8, 0x000000b3, 0x000700f5, 0x00000020,
        0x000000b4, 0x00000080, 0x0000008a, 0x000000b5, 0x000000b6, 0x000500b0, 0x00000024, 0x000000b7,
        0x000000b4, 0x00000084, 0x000400f6, 0x000000b8, 0x000000b6, 0x00000000, 0x000400fa, 0x000000b7,
        0x000000b9, 0x000000b8, 0x000200f8, 0x000000b9, 0x000200f9, 0x000000ba, 0x000200f8, 0x000000ba,
        0x000700f5, 0x00000020, 0x000000bb, 0x00000035, 0x000000b9, 0x000000bc, 0x000000bd, 0x000500b0,
        0x00000024, 0x000000be, 0x000000bb, 0x00000028, 0x000400f6, 0x000000bf, 0x000000bd, 0x00000000,
        0x000400fa, 0x000000be, 0x000000c0, 0x000000bf, 0x000200f8, 0x000000c0, 0x00050084, 0x00000020,
        0x000000c1, 0x000000bb, 0x00000028, 0x00050080, 0x00000020, 0x000000c2, 0x00000078, 0x000000c1,
        0x00050080, 0x00000020, 0x000000c3, 0x000000b4, 0x000000c2, 0x000500b0, 0x00000024, 0x000000c4,
        0x000000c3, 0x00000084, 0x000300f7, 0x000000c5, 0x00000000, 0x000400fa, 0x000000c4, 0x000000c6,
        0x000000c7, 0x000200f8, 0x000000c6, 0x00050080, 0x00000020, 0x000000c8, 0x000000af, 0x000000c3,
        0x00050084, 0x00000020, 0x000000c9, 0x000000c8, 0x00000023, 0x00050080, 0x00000020, 0x000000ca,
        0x000000c9, 0x00000077, 0x00060041, 0x00000056, 0x000000cb, 0x0000000a, 0x00000031, 0x000000ca,
        0x0004003d, 0x00000051, 0x000000cc, 0x000000cb, 0x000200f9, 0x000000c5, 0x000200f8, 0x000000c7,
        0x000200f9, 0x000000c5, 0x000200f8, 0x000000c5, 0x000700f5, 0x00000051, 0x000000cd, 0x000000cc,
        0x000000c6, 0x00000058, 0x000000c7, 0x00060041, 0x00000059, 0x000000ce, 0x00000009, 0x000000c2,
        0x00000077, 0x0003003e, 0x000000ce, 0x000000cd, 0x000200f9, 0x000000bd, 0x000200f8, 0x000000bd,
        0x00050080, 0x00000020, 0x000000bc, 0x000000bb, 0x00000032, 0x000200f9, 0x000000ba, 0x000200f8,
        0x000000bf, 0x000500c2, 0x00000020, 0x000000cf, 0x000000b4, 0x00000029, 0x000200f9, 0x000000d0,
        0x000200f8, 0x000000d0, 0x000700f5, 0x00000020, 0x000000d1, 0x00000035, 0x000000bf, 0x000000d2,
        0x000000d3, 0x000500b0, 0x00000024, 0x000000d4, 0x000000d1, 0x00000028, 0x000400f6, 0x000000d5,
        0x000000d3, 0x00000000, 0x000400fa, 0x000000d4, 0x000000d6, 0x000000d5, 0x000200f8, 0x000000d6,
        0x00050084, 0x00000020, 0x000000d7, 0x000000d1, 0x00000028, 0x00050080, 0x00000020, 0x000000d8,
        0x000000b4, 0x000000d7, 0x000500b0, 0x00000024, 0x000000d9, 0x000000d8, 0x00000084, 0x000300f7,
        0x000000da, 0x00000000, 0x000400fa, 0x000000d9, 0x000000db, 0x000000dc, 0x000200f8, 0x000000db,
        0x00050080, 0x00000020, 0x000000dd, 0x000000b2, 0x000000cf, 0x00050080, 0x00000020, 0x000000de,
        0x000000dd, 0x000000d1, 0x00060041, 0x00000056, 0x000000df, 0x0000000b, 0x00000031, 0x000000de,
        0x0004003d, 0x00000051, 0x000000e0, 0x000000df, 0x000200f9, 0x000000da, 0x000200f8, 0x000000dc,
        0x000200f9, 0x000000da, 0x000200f8, 0x000000da, 0x000700f5, 0x00000051, 0x000000e1, 0x000000e0,
        0x000000db, 0x00000058, 0x000000dc, 0x00050051, 0x00000050, 0x000000e2, 0x000000e1, 0x00000000,
        0x00060041, 0x0000005f, 0x000000e3, 0x0000000c, 0x000000d7, 0x00000076, 0x0003003e, 0x000000e3,
        0x000000e2, 0x00050080, 0x00000020, 0x000000e4, 0x000000d7, 0x0000002a, 0x00050051, 0x00000050,
        0x000000e5, 0x000000e1, 0x00000001, 0x00060041, 0x0000005f, 0x000000e6, 0x0000000c, 0x000000e4,
        0x00000076, 0x0003003e, 0x000000e6, 0x000000e5, 0x00050080, 0x00000020, 0x000000e7, 0x000000d7,
        0x00000029, 0x00050051, 0x00000050, 0x000000e8, 0x000000e1, 0x00000002, 0x00060041, 0x0000005f,
        0x000000e9, 0x0000000c, 0x000000e7, 0x00000076, 0x0003003e, 0x000000e9, 0x000000e8, 0x00050080,
        0x00000020, 0x000000ea, 0x000000d7, 0x00000026, 0x00050051, 0x00000050, 0x000000eb, 0x000000e1,
        0x00000003, 0x00060041, 0x0000005f, 0x000000ec, 0x0000000c, 0x000000ea, 0x00000076, 0x0003003e,
        0x000000ec, 0x000000eb, 0x000200f9, 0x000000d3, 0x000200f8, 0x000000d3, 0x00050080, 0x00000020,
        0x000000d2, 0x000000d1, 0x00000032, 0x000200f9, 0x000000d0, 0x000200f8, 0x000000d5, 0x000400e0,
        0x00000029, 0x00000029, 0x0000002f, 0x00050082, 0x00000020, 0x000000ed, 0x00000084, 0x000000b4,
        0x0007000c, 0x00000020, 0x000000ee, 0x00000001, 0x00000026, 0x00000025, 0x000000ed, 0x00050084,
        0x00000020, 0x000000ef, 0x00000077, 0x00000028, 0x000200f9, 0x000000f0, 0x000200f8, 0x000000f0,
        0x000700f5, 0x00000020, 0x000000f1, 0x00000035, 0x000000d5, 0x000000f2, 0x000000f3, 0x000500b0,
        0x00000024, 0x000000f4, 0x000000f1, 0x000000ee, 0x000400f6, 0x000000f5, 0x000000f3, 0x00000000,
        0x000400fa, 0x000000f4, 0x000000f6, 0x000000f5, 0x000200f8, 0x000000f6, 0x00060041, 0x00000059,
        0x000000f7, 0x00000009, 0x000000f1, 0x00000077, 0x0004003d, 0x00000051, 0x000000f8, 0x000000f7,
        0x00040073, 0x00000041, 0x000000f9, 0x000000f8, 0x00060041, 0x0000005f, 0x000000fa, 0x0000000c,
        0x000000f1, 0x000000ef, 0x0004003d, 0x00000050, 0x000000fb, 0x000000fa, 0x00040073, 0x0000001e,
        0x000000fc, 0x000000fb, 0x00050080, 0x00000020, 0x000000fd, 0x000000ef, 0x0000002a, 0x00060041,
        0x0000005f, 0x000000fe, 0x0000000c, 0x000000f1, 0x000000fd, 0x0004003d, 0x00000050, 0x000000ff,
        0x000000fe, 0x00040073, 0x0000001e, 0x00000100, 0x000000ff, 0x00050080, 0x00000020, 0x00000101,
        0x000000ef, 0x00000029, 0x00060041, 0x0000005f, 0x00000102, 0x0000000c, 0x000000f1, 0x00000101,
        0x0004003d, 0x00000050, 0x00000103, 0x00000102, 0x00040073, 0x0000001e, 0x00000104, 0x00000103,
        0x00050080, 0x00000020, 0x00000105, 0x000000ef, 0x00000026, 0x00060041, 0x0000005f, 0x00000106,
        0x0000000c, 0x000000f1, 0x00000105, 0x0004003d, 0x00000050, 0x00000107, 0x00000106, 0x00040073,
        0x0000001e, 0x00000108, 0x00000107, 0x00070050, 0x00000041, 0x00000109, 0x000000fc, 0x00000100,
        0x00000104, 0x00000108, 0x000200f9, 0x0000010a, 0x000200f8, 0x0000010a, 0x000700f5, 0x00000020,
        0x0000010b, 0x00000035, 0x000000f6, 0x0000010c, 0x0000010d, 0x000500b0, 0x00000024, 0x0000010e,
        0x0000010b, 0x00000028, 0x000400f6, 0x0000010f, 0x0000010d, 0x00000000, 0x000400fa, 0x0000010e,
        0x00000110, 0x0000010f, 0x000200f8, 0x00000110, 0x00050041, 0x00000046, 0x00000111, 0x0000006d,
        0x0000010b, 0x0004003d, 0x00000041, 0x00000112, 0x00000111, 0x00050094, 0x0000001e, 0x00000113,
        0x00000112, 0x000000f9, 0x000300f7, 0x00000114, 0x00000000, 0x000300fb, 0x00000035, 0x00000115,
        0x000200f8, 0x00000115, 0x0004003d, 0x00000020, 0x0000001b, 0x00000003, 0x000500ae, 0x00000024,
        0x00000116, 0x0000001b, 0x00000023, 0x000300f7, 0x00000117, 0x00000000, 0x000400fa, 0x00000116,
        0x00000118, 0x00000117, 0x000200f8, 0x00000118, 0x0006015a, 0x0000001e, 0x00000119, 0x00000026,
        0x00000113, 0x00000025, 0x00050081, 0x0000001e, 0x0000011a, 0x00000113, 0x00000119, 0x0006015a,
        0x0000001e, 0x0000011b, 0x00000026, 0x0000011a, 0x00000027, 0x00050081, 0x0000001e, 0x0000011c,
        0x0000011a, 0x0000011b, 0x0006015a, 0x0000001e, 0x0000011d, 0x00000026, 0x0000011c, 0x00000028,
        0x00050081, 0x0000001e, 0x0000011e, 0x0000011c, 0x0000011d, 0x0006015a, 0x0000001e, 0x0000011f,
        0x00000026, 0x0000011e, 0x00000029, 0x00050081, 0x0000001e, 0x00000120, 0x0000011e, 0x0000011f,
        0x0006015a, 0x0000001e, 0x00000121, 0x00000026, 0x00000120, 0x0000002a, 0x00050081, 0x0000001e,
        0x00000122, 0x00000120, 0x00000121, 0x000200f9, 0x00000114, 0x000200f8, 0x00000117, 0x00060041,
        0x0000002e, 0x00000123, 0x00000004, 0x00000078, 0x00000077, 0x0003003e, 0x00000123, 0x00000113,
        0x000400e0, 0x00000029, 0x00000029, 0x0000002f, 0x000500b0, 0x00000024, 0x00000124, 0x00000077,
        0x00000025, 0x000300f7, 0x00000125, 0x00000000, 0x000400fa, 0x00000124, 0x00000126, 0x00000125,
        0x000200f8, 0x00000126, 0x00050080, 0x00000020, 0x00000127, 0x00000077, 0x00000025, 0x00060041,
        0x0000002e, 0x00000128, 0x00000004, 0x00000078, 0x00000127, 0x0004003d, 0x0000001e, 0x00000129,
        0x00000128, 0x0004003d, 0x0000001e, 0x0000012a, 0x00000123, 0x00050081, 0x0000001e, 0x0000012b,
        0x0000012a, 0x00000129, 0x0003003e, 0x00000123, 0x0000012b, 0x000200f9, 0x00000125, 0x000200f8,
        0x00000125, 0x000400e0, 0x00000029, 0x00000029, 0x0000002f, 0x000500b0, 0x00000024, 0x0000012c,
        0x00000077, 0x00000027, 0x000300f7, 0x0000012d, 0x00000000, 0x000400fa, 0x0000012c, 0x0000012e,
        0x0000012d, 0x000200f8, 0x0000012e, 0x00050080, 0x00000020, 0x0000012f, 0x00000077, 0x00000027,
        0x00060041, 0x0000002e, 0x00000130, 0x00000004, 0x00000078, 0x0000012f, 0x0004003d, 0x0000001e,
        0x00000131, 0x00000130, 0x0004003d, 0x0000001e, 0x00000132, 0x00000123, 0x00050081, 0x0000001e,
        0x00000133, 0x00000132, 0x00000131, 0x0003003e, 0x00000123, 0x00000133, 0x000200f9, 0x0000012d,
        0x000200f8, 0x0000012d, 0x000400e0, 0x00000029, 0x00000029, 0x0000002f, 0x000500b0, 0x00000024,
        0x00000134, 0x00000077, 0x00000028, 0x000300f7, 0x00000135, 0x00000000, 0x000400fa, 0x00000134,
        0x00000136, 0x00000135, 0x000200f8, 0x00000136, 0x00050080, 0x00000020, 0x00000137, 0x00000077,
        0x00000028, 0x00060041, 0x0000002e, 0x00000138, 0x00000004, 0x00000078, 0x00000137, 0x0004003d,
        0x0000001e, 0x00000139, 0x00000138, 0x0004003d, 0x0000001e, 0x0000013a, 0x00000123, 0x00050081,
        0x0000001e, 0x0000013b, 0x0000013a, 0x00000139, 0x0003003e, 0x00000123, 0x0000013b, 0x000200f9,
        0x00000135, 0x000200f8, 0x00000135, 0x000400e0, 0x00000029, 0x00000029, 0x0000002f, 0x000500b0,
        0x00000024, 0x0000013c, 0x00000077, 0x00000029, 0x000300f7, 0x0000013d, 0x00000000, 0x000400fa,
        0x0000013c, 0x0000013e, 0x0000013d, 0x000200f8, 0x0000013e, 0x00050080, 0x00000020, 0x0000013f,
        0x00000077, 0x00000029, 0x00060041, 0x0000002e, 0x00000140, 0x00000004, 0x00000078, 0x0000013f,
        0x0004003d, 0x0000001e, 0x00000141, 0x00000140, 0x0004003d, 0x0000001e, 0x00000142, 0x00000123,
        0x00050081, 0x0000001e, 0x00000143, 0x00000142, 0x00000141, 0x0003003e, 0x00000123, 0x00000143,
        0x000200f9, 0x0000013d, 0x000200f8, 0x0000013d, 0x000400e0, 0x00000029, 0x00000029, 0x0000002f,
        0x00060041, 0x0000002e, 0x00000144, 0x00000004, 0x00000078, 0x00000031, 0x0004003d, 0x0000001e,
        0x00000145, 0x00000144, 0x00060041, 0x0000002e, 0x00000146, 0x00000004, 0x00000078, 0x00000032,
        0x0004003d, 0x0000001e, 0x00000147, 0x00000146, 0x00050081, 0x0000001e, 0x00000148, 0x00000145,
        0x00000147, 0x000400e0, 0x00000029, 0x00000029, 0x0000002f, 0x000200f9, 0x00000114, 0x000200f8,
        0x00000114, 0x000700f5, 0x0000001e, 0x00000149, 0x00000122, 0x00000118, 0x00000148, 0x0000013d,
        0x00050041, 0x00000061, 0x0000014a, 0x00000007, 0x00000060, 0x0004003d, 0x0000001e, 0x0000014b,
        0x0000014a, 0x00050085, 0x0000001e, 0x0000014c, 0x00000149, 0x0000014b, 0x00050041, 0x0000001f,
        0x0000014d, 0x00000069, 0x0000010b, 0x0004003d, 0x0000001e, 0x0000014e, 0x0000014d, 0x0007000c,
        0x0000001e, 0x0000014f, 0x00000001, 0x00000028, 0x0000014e, 0x0000014c, 0x0004003d, 0x0000001e,
        0x00000150, 0x0000014d, 0x00050083, 0x0000001e, 0x00000151, 0x00000150, 0x0000014f, 0x0006000c,
        0x0000001e, 0x00000152, 0x00000001, 0x0000001b, 0x00000151, 0x00050083, 0x0000001e, 0x00000153,
        0x0000014c, 0x0000014f, 0x0006000c, 0x0000001e, 0x00000154, 0x00000001, 0x0000001b, 0x00000153,
        0x00050041, 0x00000046, 0x00000155, 0x00000068, 0x0000010b, 0x0004003d, 0x00000041, 0x00000156,
        0x00000155, 0x0005008e, 0x00000041, 0x00000157, 0x00000156, 0x00000152, 0x0005008e, 0x00000041,
        0x00000158, 0x00000109, 0x00000154, 0x00050081, 0x00000041, 0x00000159, 0x00000157, 0x00000158,
        0x0003003e, 0x00000155, 0x00000159, 0x00050041, 0x0000001f, 0x0000015a, 0x0000006a, 0x0000010b,
        0x0004003d, 0x0000001e, 0x0000015b, 0x0000015a, 0x00050085, 0x0000001e, 0x0000015c, 0x0000015b,
        0x00000152, 0x00050081, 0x0000001e, 0x0000015d, 0x0000015c, 0x00000154, 0x0003003e, 0x0000015a,
        0x0000015d, 0x0003003e, 0x0000014d, 0x0000014f, 0x000200f9, 0x0000010d, 0x000200f8, 0x0000010d,
        0x00050080, 0x00000020, 0x0000010c, 0x0000010b, 0x00000032, 0x000200f9, 0x0000010a, 0x000200f8,
        0x0000010f, 0x000200f9, 0x000000f3, 0x000200f8, 0x000000f3, 0x00050080, 0x00000020, 0x000000f2,
        0x000000f1, 0x00000032, 0x000200f9, 0x000000f0, 0x000200f8, 0x000000f5, 0x000400e0, 0x00000029,
        0x00000029, 0x0000002f, 0x000200f9, 0x000000b6, 0x000200f8, 0x000000b6, 0x00050080, 0x00000020,
        0x000000b5, 0x000000b4, 0x00000025, 0x000200f9, 0x000000b3, 0x000200f8, 0x000000b8, 0x000200f9,
        0x0000015e, 0x000200f8, 0x0000015e, 0x000700f5, 0x00000020, 0x0000015f, 0x00000035, 0x000000b8,
        0x00000160, 0x00000161, 0x000500b0, 0x00000024, 0x00000162, 0x0000015f, 0x00000028, 0x000400f6,
        0x00000163, 0x00000161, 0x00000000, 0x000400fa, 0x00000162, 0x00000164, 0x00000163, 0x000200f8,
        0x00000164, 0x00050041, 0x00000040, 0x00000165, 0x00000067, 0x0000015f, 0x0004003d, 0x00000024,
        0x00000166, 0x00000165, 0x000300f7, 0x00000167, 0x00000000, 0x000400fa, 0x00000166, 0x00000168,
        0x00000167, 0x000200f8, 0x00000168, 0x00050084, 0x00000020, 0x00000169, 0x0000006f, 0x0000007a,
        0x00050041, 0x00000021, 0x0000016a, 0x0000006b, 0x0000015f, 0x0004003d, 0x00000020, 0x0000016b,
        0x0000016a, 0x00050080, 0x00000020, 0x0000016c, 0x00000169, 0x0000016b, 0x00050041, 0x00000039,
        0x0000016d, 0x00000007, 0x00000032, 0x0004003d, 0x00000020, 0x0000016e, 0x0000016d, 0x00050084,
        0x00000020, 0x0000016f, 0x0000016c, 0x0000016e, 0x00050041, 0x00000021, 0x00000170, 0x0000006c,
        0x0000015f, 0x0004003d, 0x00000020, 0x00000171, 0x00000170, 0x00050080, 0x00000020, 0x00000172,
        0x0000016f, 0x00000171, 0x00050084, 0x00000020, 0x00000173, 0x00000172, 0x00000023, 0x00050080,
        0x00000020, 0x00000174, 0x00000173, 0x00000077, 0x00050041, 0x00000046, 0x00000175, 0x00000068,
        0x0000015f, 0x0004003d, 0x00000041, 0x00000176, 0x00000175, 0x00060041, 0x0000004d, 0x00000177,
        0x0000000d, 0x00000031, 0x00000174, 0x0003003e, 0x00000177, 0x00000176, 0x000500aa, 0x00000024,
        0x00000178, 0x00000077, 0x00000035, 0x000300f7, 0x00000179, 0x00000000, 0x000400fa, 0x00000178,
        0x0000017a, 0x00000179, 0x000200f8, 0x0000017a, 0x00050041, 0x0000001f, 0x0000017b, 0x00000069,
        0x0000015f, 0x0004003d, 0x0000001e, 0x0000017c, 0x0000017b, 0x00050041, 0x0000001f, 0x0000017d,
        0x0000006a, 0x0000015f, 0x0004003d, 0x0000001e, 0x0000017e, 0x0000017d, 0x00050050, 0x00000063,
        0x0000017f, 0x0000017c, 0x0000017e, 0x00060041, 0x00000065, 0x00000180, 0x0000000e, 0x00000031,
        0x00000172, 0x0003003e, 0x00000180, 0x0000017f, 0x000200f9, 0x00000179, 0x000200f8, 0x00000179,
        0x000200f9, 0x00000167, 0x000200f8, 0x00000167, 0x000200f9, 0x00000161, 0x000200f8, 0x00000161,
        0x00050080, 0x00000020, 0x00000160, 0x0000015f, 0x00000032, 0x000200f9, 0x0000015e, 0x000200f8,
        0x00000163, 0x000100fd, 0x00010038,
    ];

    //   5. `VK_ATTN_VERIFY_Q8_SPV`: Split-KV Flash-Decoding verify shader for Q8_0 KV
    //      (exact FP32 dequant + QK^T + online-softmax + PV over prefix [0..pos0)).
    //      Bindings (reuses `dsl_q8`): 0=Q(vec4), 1=K_q(uint), 2=K_s(f16), 3=V_q(uint), 4=V_s(f16), 5=Part(vec4), 6=ML(vec2).
    #[rustfmt::skip]
    const VK_ATTN_VERIFY_Q8_SPV: &[u32] = &[
        0x07230203, 0x00010500, 0x000d000b, 0x000002fe, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
        0x0000003d, 0x00020011, 0x00000041, 0x00020011, 0x00001151, 0x0006000b, 0x00000001, 0x4c534c47,
        0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0013000f, 0x00000005,
        0x00000004, 0x6e69616d, 0x00000000, 0x00000017, 0x0000003d, 0x000000a9, 0x000000b5, 0x000000c3,
        0x0000012a, 0x00000173, 0x00000180, 0x0000018b, 0x00000191, 0x0000019f, 0x000001a5, 0x0000023a,
        0x0000024b, 0x00060010, 0x00000004, 0x00000011, 0x00000080, 0x00000001, 0x00000001, 0x00030047,
        0x00000017, 0x00000000, 0x00040047, 0x00000017, 0x0000000b, 0x00000024, 0x00040047, 0x000000a9,
        0x0000000b, 0x0000001a, 0x00040047, 0x000000b5, 0x0000000b, 0x0000001b, 0x00030047, 0x000000c1,
        0x00000002, 0x00050048, 0x000000c1, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x000000c1,
        0x00000001, 0x00000023, 0x00000004, 0x00050048, 0x000000c1, 0x00000002, 0x00000023, 0x00000008,
        0x00050048, 0x000000c1, 0x00000003, 0x00000023, 0x0000000c, 0x00050048, 0x000000c1, 0x00000004,
        0x00000023, 0x00000010, 0x00050048, 0x000000c1, 0x00000005, 0x00000023, 0x00000014, 0x00050048,
        0x000000c1, 0x00000006, 0x00000023, 0x00000018, 0x00050048, 0x000000c1, 0x00000007, 0x00000023,
        0x0000001c, 0x00040047, 0x00000127, 0x00000006, 0x00000010, 0x00030047, 0x00000128, 0x00000002,
        0x00040048, 0x00000128, 0x00000000, 0x00000018, 0x00050048, 0x00000128, 0x00000000, 0x00000023,
        0x00000000, 0x00030047, 0x0000012a, 0x00000018, 0x00040047, 0x0000012a, 0x00000021, 0x00000000,
        0x00040047, 0x0000012a, 0x00000022, 0x00000000, 0x00040047, 0x00000170, 0x00000006, 0x00000002,
        0x00030047, 0x00000171, 0x00000002, 0x00040048, 0x00000171, 0x00000000, 0x00000018, 0x00050048,
        0x00000171, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x00000173, 0x00000018, 0x00040047,
        0x00000173, 0x00000021, 0x00000002, 0x00040047, 0x00000173, 0x00000022, 0x00000000, 0x00040047,
        0x0000017d, 0x00000006, 0x00000002, 0x00030047, 0x0000017e, 0x00000002, 0x00040048, 0x0000017e,
        0x00000000, 0x00000018, 0x00050048, 0x0000017e, 0x00000000, 0x00000023, 0x00000000, 0x00030047,
        0x00000180, 0x00000018, 0x00040047, 0x00000180, 0x00000021, 0x00000004, 0x00040047, 0x00000180,
        0x00000022, 0x00000000, 0x00040047, 0x0000018e, 0x00000006, 0x00000004, 0x00030047, 0x0000018f,
        0x00000002, 0x00040048, 0x0000018f, 0x00000000, 0x00000018, 0x00050048, 0x0000018f, 0x00000000,
        0x00000023, 0x00000000, 0x00030047, 0x00000191, 0x00000018, 0x00040047, 0x00000191, 0x00000021,
        0x00000001, 0x00040047, 0x00000191, 0x00000022, 0x00000000, 0x00040047, 0x000001a2, 0x00000006,
        0x00000004, 0x00030047, 0x000001a3, 0x00000002, 0x00040048, 0x000001a3, 0x00000000, 0x00000018,
        0x00050048, 0x000001a3, 0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x000001a5, 0x00000018,
        0x00040047, 0x000001a5, 0x00000021, 0x00000003, 0x00040047, 0x000001a5, 0x00000022, 0x00000000,
        0x00040047, 0x00000237, 0x00000006, 0x00000010, 0x00030047, 0x00000238, 0x00000002, 0x00040048,
        0x00000238, 0x00000000, 0x00000019, 0x00050048, 0x00000238, 0x00000000, 0x00000023, 0x00000000,
        0x00030047, 0x0000023a, 0x00000019, 0x00040047, 0x0000023a, 0x00000021, 0x00000005, 0x00040047,
        0x0000023a, 0x00000022, 0x00000000, 0x00040047, 0x00000248, 0x00000006, 0x00000008, 0x00030047,
        0x00000249, 0x00000002, 0x00040048, 0x00000249, 0x00000000, 0x00000019, 0x00050048, 0x00000249,
        0x00000000, 0x00000023, 0x00000000, 0x00030047, 0x0000024b, 0x00000019, 0x00040047, 0x0000024b,
        0x00000021, 0x00000006, 0x00040047, 0x0000024b, 0x00000022, 0x00000000, 0x00040047, 0x00000259,
        0x0000000b, 0x00000019, 0x00030047, 0x0000028f, 0x00000000, 0x00020013, 0x00000002, 0x00030021,
        0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040020, 0x00000007, 0x00000007,
        0x00000006, 0x00040015, 0x00000008, 0x00000020, 0x00000000, 0x00040020, 0x00000009, 0x00000007,
        0x00000008, 0x00040017, 0x00000010, 0x00000006, 0x00000004, 0x00040020, 0x00000016, 0x00000001,
        0x00000008, 0x0004003b, 0x00000016, 0x00000017, 0x00000001, 0x0004002b, 0x00000008, 0x00000019,
        0x00000020, 0x00020014, 0x0000001a, 0x0004002b, 0x00000008, 0x0000001f, 0x00000010, 0x0004002b,
        0x00000008, 0x00000020, 0x00000003, 0x0004002b, 0x00000008, 0x00000025, 0x00000008, 0x0004002b,
        0x00000008, 0x0000002a, 0x00000004, 0x0004002b, 0x00000008, 0x0000002f, 0x00000002, 0x0004002b,
        0x00000008, 0x00000034, 0x00000001, 0x0004001c, 0x0000003a, 0x00000006, 0x00000019, 0x0004001c,
        0x0000003b, 0x0000003a, 0x0000002a, 0x00040020, 0x0000003c, 0x00000004, 0x0000003b, 0x0004003b,
        0x0000003c, 0x0000003d, 0x00000004, 0x00040020, 0x00000041, 0x00000004, 0x00000006, 0x0004002b,
        0x00000008, 0x00000043, 0x00000108, 0x00040015, 0x00000082, 0x00000020, 0x00000001, 0x0004002b,
        0x00000082, 0x00000083, 0x00000000, 0x0004002b, 0x00000082, 0x00000087, 0x00000001, 0x0004002b,
        0x00000082, 0x00000093, 0x00000008, 0x0004002b, 0x00000082, 0x0000009a, 0x00000010, 0x0004002b,
        0x00000082, 0x0000009e, 0x00000018, 0x00040017, 0x000000a7, 0x00000008, 0x00000003, 0x00040020,
        0x000000a8, 0x00000001, 0x000000a7, 0x0004003b, 0x000000a8, 0x000000a9, 0x00000001, 0x0004002b,
        0x00000008, 0x000000aa, 0x00000000, 0x0004003b, 0x000000a8, 0x000000b5, 0x00000001, 0x0004002b,
        0x00000008, 0x000000ba, 0x0000001f, 0x0004002b, 0x00000008, 0x000000be, 0x00000005, 0x000a001e,
        0x000000c1, 0x00000008, 0x00000008, 0x00000008, 0x00000008, 0x00000006, 0x00000008, 0x00000008,
        0x00000008, 0x00040020, 0x000000c2, 0x00000009, 0x000000c1, 0x0004003b, 0x000000c2, 0x000000c3,
        0x00000009, 0x00040020, 0x000000c4, 0x00000009, 0x00000008, 0x0004002b, 0x00000082, 0x000000c7,
        0x00000006, 0x0004002b, 0x00000082, 0x000000cd, 0x00000003, 0x0004002b, 0x00000082, 0x000000d6,
        0x00000002, 0x0004001c, 0x000000e9, 0x0000001a, 0x0000002a, 0x00040020, 0x000000ea, 0x00000007,
        0x000000e9, 0x00040020, 0x000000f0, 0x00000007, 0x0000001a, 0x0004001c, 0x000000f2, 0x00000010,
        0x0000002a, 0x00040020, 0x000000f3, 0x00000007, 0x000000f2, 0x0004002b, 0x00000006, 0x000000f6,
        0x00000000, 0x0007002c, 0x00000010, 0x000000f7, 0x000000f6, 0x000000f6, 0x000000f6, 0x000000f6,
        0x00040020, 0x000000f8, 0x00000007, 0x00000010, 0x0004001c, 0x000000fa, 0x00000006, 0x0000002a,
        0x00040020, 0x000000fb, 0x00000007, 0x000000fa, 0x0004002b, 0x00000006, 0x000000fe, 0xff7fffff,
        0x0004001c, 0x0000011b, 0x00000008, 0x0000002a, 0x00040020, 0x0000011c, 0x00000007, 0x0000011b,
        0x0003001d, 0x00000127, 0x00000010, 0x0003001e, 0x00000128, 0x00000127, 0x00040020, 0x00000129,
        0x0000000c, 0x00000128, 0x0004003b, 0x00000129, 0x0000012a, 0x0000000c, 0x00040020, 0x00000134,
        0x0000000c, 0x00000010, 0x0004002b, 0x00000082, 0x00000143, 0x00000005, 0x00030016, 0x0000016f,
        0x00000010, 0x0003001d, 0x00000170, 0x0000016f, 0x0003001e, 0x00000171, 0x00000170, 0x00040020,
        0x00000172, 0x0000000c, 0x00000171, 0x0004003b, 0x00000172, 0x00000173, 0x0000000c, 0x00040020,
        0x00000178, 0x0000000c, 0x0000016f, 0x0003001d, 0x0000017d, 0x0000016f, 0x0003001e, 0x0000017e,
        0x0000017d, 0x00040020, 0x0000017f, 0x0000000c, 0x0000017e, 0x0004003b, 0x0000017f, 0x00000180,
        0x0000000c, 0x0004001c, 0x00000188, 0x00000010, 0x00000019, 0x0004001c, 0x00000189, 0x00000188,
        0x0000001f, 0x00040020, 0x0000018a, 0x00000004, 0x00000189, 0x0004003b, 0x0000018a, 0x0000018b,
        0x00000004, 0x0003001d, 0x0000018e, 0x00000008, 0x0003001e, 0x0000018f, 0x0000018e, 0x00040020,
        0x00000190, 0x0000000c, 0x0000018f, 0x0004003b, 0x00000190, 0x00000191, 0x0000000c, 0x00040020,
        0x00000197, 0x0000000c, 0x00000008, 0x00040020, 0x0000019d, 0x00000004, 0x00000010, 0x0004003b,
        0x0000018a, 0x0000019f, 0x00000004, 0x0003001d, 0x000001a2, 0x00000008, 0x0003001e, 0x000001a3,
        0x000001a2, 0x00040020, 0x000001a4, 0x0000000c, 0x000001a3, 0x0004003b, 0x000001a4, 0x000001a5,
        0x0000000c, 0x0004002b, 0x00000082, 0x000001e6, 0x00000004, 0x00040020, 0x000001e7, 0x00000009,
        0x00000006, 0x0003001d, 0x00000237, 0x00000010, 0x0003001e, 0x00000238, 0x00000237, 0x00040020,
        0x00000239, 0x0000000c, 0x00000238, 0x0004003b, 0x00000239, 0x0000023a, 0x0000000c, 0x00040017,
        0x00000247, 0x00000006, 0x00000002, 0x0003001d, 0x00000248, 0x00000247, 0x0003001e, 0x00000249,
        0x00000248, 0x00040020, 0x0000024a, 0x0000000c, 0x00000249, 0x0004003b, 0x0000024a, 0x0000024b,
        0x0000000c, 0x00040020, 0x00000254, 0x0000000c, 0x00000247, 0x0004002b, 0x00000008, 0x00000258,
        0x00000080, 0x0006002c, 0x000000a7, 0x00000259, 0x00000258, 0x00000034, 0x00000034, 0x00050036,
        0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003b, 0x000000ea,
        0x000000eb, 0x00000007, 0x0004003b, 0x000000f3, 0x000000f4, 0x00000007, 0x0004003b, 0x000000fb,
        0x000000fc, 0x00000007, 0x0004003b, 0x000000fb, 0x00000100, 0x00000007, 0x0004003b, 0x0000011c,
        0x0000011d, 0x00000007, 0x0004003b, 0x0000011c, 0x00000121, 0x00000007, 0x0004003b, 0x000000f3,
        0x00000125, 0x00000007, 0x00050041, 0x00000016, 0x000000ab, 0x000000a9, 0x000000aa, 0x0004003d,
        0x00000008, 0x000000ac, 0x000000ab, 0x00050041, 0x00000016, 0x000000ae, 0x000000a9, 0x00000034,
        0x0004003d, 0x00000008, 0x000000af, 0x000000ae, 0x00050041, 0x00000016, 0x000000b1, 0x000000a9,
        0x0000002f, 0x0004003d, 0x00000008, 0x000000b2, 0x000000b1, 0x00050084, 0x00000008, 0x000000b3,
        0x000000b2, 0x0000001f, 0x00050041, 0x00000016, 0x000000b6, 0x000000b5, 0x000000aa, 0x0004003d,
        0x00000008, 0x000000b7, 0x000000b6, 0x000500c7, 0x00000008, 0x000000bb, 0x000000b7, 0x000000ba,
        0x000500c2, 0x00000008, 0x000000bf, 0x000000b7, 0x000000be, 0x00050041, 0x000000c4, 0x000000c5,
        0x000000c3, 0x00000083, 0x0004003d, 0x00000008, 0x000000c6, 0x000000c5, 0x00050041, 0x000000c4,
        0x000000c8, 0x000000c3, 0x000000c7, 0x0004003d, 0x00000008, 0x000000c9, 0x000000c8, 0x00050084,
        0x00000008, 0x000000ca, 0x000000c6, 0x000000c9, 0x00050041, 0x000000c4, 0x000000ce, 0x000000c3,
        0x000000cd, 0x0004003d, 0x00000008, 0x000000cf, 0x000000ce, 0x00050084, 0x00000008, 0x000000d0,
        0x000000ac, 0x000000cf, 0x00050080, 0x00000008, 0x000000d5, 0x000000d0, 0x000000cf, 0x00050041,
        0x000000c4, 0x000000d7, 0x000000c3, 0x000000d6, 0x0004003d, 0x00000008, 0x000000d8, 0x000000d7,
        0x0007000c, 0x00000008, 0x000000d9, 0x00000001, 0x00000026, 0x000000d5, 0x000000d8, 0x000200f9,
        0x000000db, 0x000200f8, 0x000000db, 0x000700f5, 0x00000008, 0x000002f2, 0x000000aa, 0x00000005,
        0x00000140, 0x000000de, 0x000500b0, 0x0000001a, 0x000000e1, 0x000002f2, 0x0000002a, 0x000400f6,
        0x000000dd, 0x000000de, 0x00000000, 0x000400fa, 0x000000e1, 0x000000dc, 0x000000dd, 0x000200f8,
        0x000000dc, 0x00050080, 0x00000008, 0x000000e5, 0x000000b3, 0x000000bf, 0x00050084, 0x00000008,
        0x000000e7, 0x000002f2, 0x0000002a, 0x00050080, 0x00000008, 0x000000e8, 0x000000e5, 0x000000e7,
        0x000500b0, 0x0000001a, 0x000000ef, 0x000000e8, 0x000000ca, 0x00050041, 0x000000f0, 0x000000f1,
        0x000000eb, 0x000002f2, 0x0003003e, 0x000000f1, 0x000000ef, 0x00050041, 0x000000f8, 0x000000f9,
        0x000000f4, 0x000002f2, 0x0003003e, 0x000000f9, 0x000000f7, 0x00050041, 0x00000007, 0x000000ff,
        0x000000fc, 0x000002f2, 0x0003003e, 0x000000ff, 0x000000fe, 0x00050041, 0x00000007, 0x00000102,
        0x00000100, 0x000002f2, 0x0003003e, 0x00000102, 0x000000f6, 0x0004003d, 0x0000001a, 0x00000105,
        0x000000f1, 0x000300f7, 0x00000107, 0x00000000, 0x000400fa, 0x00000105, 0x00000106, 0x00000138,
        0x000200f8, 0x00000106, 0x00050086, 0x00000008, 0x0000010c, 0x000000e8, 0x000000c9, 0x00050084,
        0x00000008, 0x00000112, 0x0000010c, 0x000000c9, 0x00050082, 0x00000008, 0x00000113, 0x000000e8,
        0x00000112, 0x00050084, 0x00000008, 0x00000118, 0x000000af, 0x000000c9, 0x00050080, 0x00000008,
        0x0000011a, 0x00000118, 0x00000113, 0x00050041, 0x00000009, 0x00000120, 0x0000011d, 0x000002f2,
        0x0003003e, 0x00000120, 0x0000010c, 0x00050041, 0x00000009, 0x00000124, 0x00000121, 0x000002f2,
        0x0003003e, 0x00000124, 0x0000011a, 0x00050041, 0x000000c4, 0x0000012c, 0x000000c3, 0x00000087,
        0x0004003d, 0x00000008, 0x0000012d, 0x0000012c, 0x00050084, 0x00000008, 0x0000012e, 0x0000010c,
        0x0000012d, 0x00050080, 0x00000008, 0x00000130, 0x0000012e, 0x0000011a, 0x00050084, 0x00000008,
        0x00000131, 0x00000130, 0x00000019, 0x00050080, 0x00000008, 0x00000133, 0x00000131, 0x000000bb,
        0x00060041, 0x00000134, 0x00000135, 0x0000012a, 0x00000083, 0x00000133, 0x0004003d, 0x00000010,
        0x00000136, 0x00000135, 0x00050041, 0x000000f8, 0x00000137, 0x00000125, 0x000002f2, 0x0003003e,
        0x00000137, 0x00000136, 0x000200f9, 0x00000107, 0x000200f8, 0x00000138, 0x00050041, 0x00000009,
        0x0000013a, 0x0000011d, 0x000002f2, 0x0003003e, 0x0000013a, 0x000000aa, 0x00050041, 0x00000009,
        0x0000013c, 0x00000121, 0x000002f2, 0x0003003e, 0x0000013c, 0x000000aa, 0x00050041, 0x000000f8,
        0x0000013e, 0x00000125, 0x000002f2, 0x0003003e, 0x0000013e, 0x000000f7, 0x000200f9, 0x00000107,
        0x000200f8, 0x00000107, 0x000200f9, 0x000000de, 0x000200f8, 0x000000de, 0x00050080, 0x00000008,
        0x00000140, 0x000002f2, 0x00000087, 0x000200f9, 0x000000db, 0x000200f8, 0x000000dd, 0x00050041,
        0x000000c4, 0x00000144, 0x000000c3, 0x00000143, 0x0004003d, 0x00000008, 0x00000145, 0x00000144,
        0x00050084, 0x00000008, 0x00000146, 0x000000af, 0x00000145, 0x000500c2, 0x00000008, 0x00000149,
        0x000000bb, 0x00000020, 0x000200f9, 0x0000014c, 0x000200f8, 0x0000014c, 0x000700f5, 0x00000008,
        0x000002f3, 0x000000d0, 0x000000dd, 0x00000219, 0x0000014f, 0x000500b0, 0x0000001a, 0x00000153,
        0x000002f3, 0x000000d9, 0x000400f6, 0x0000014e, 0x0000014f, 0x00000000, 0x000400fa, 0x00000153,
        0x0000014d, 0x0000014e, 0x000200f8, 0x0000014d, 0x000200f9, 0x00000155, 0x000200f8, 0x00000155,
        0x000700f5, 0x00000008, 0x000002f7, 0x000000aa, 0x0000014d, 0x000001b9, 0x00000158, 0x000500b0,
        0x0000001a, 0x0000015b, 0x000002f7, 0x0000002a, 0x000400f6, 0x00000157, 0x00000158, 0x00000000,
        0x000400fa, 0x0000015b, 0x00000156, 0x00000157, 0x000200f8, 0x00000156, 0x00050084, 0x00000008,
        0x0000015f, 0x000002f7, 0x0000002a, 0x00050080, 0x00000008, 0x00000160, 0x000000bf, 0x0000015f,
        0x00050080, 0x00000008, 0x00000164, 0x000002f3, 0x00000160, 0x000500b0, 0x0000001a, 0x00000167,
        0x00000164, 0x000000d9, 0x000300f7, 0x00000169, 0x00000000, 0x000400fa, 0x00000167, 0x00000168,
        0x000001b1, 0x000200f8, 0x00000168, 0x00050080, 0x00000008, 0x0000016d, 0x00000146, 0x00000164,
        0x00050084, 0x00000008, 0x00000175, 0x0000016d, 0x0000002a, 0x00050080, 0x00000008, 0x00000177,
        0x00000175, 0x00000149, 0x00060041, 0x00000178, 0x00000179, 0x00000173, 0x00000083, 0x00000177,
        0x0004003d, 0x0000016f, 0x0000017a, 0x00000179, 0x00040073, 0x00000006, 0x0000017b, 0x0000017a,
        0x00060041, 0x00000178, 0x00000185, 0x00000180, 0x00000083, 0x00000177, 0x0004003d, 0x0000016f,
        0x00000186, 0x00000185, 0x00040073, 0x00000006, 0x00000187, 0x00000186, 0x00050084, 0x00000008,
        0x00000193, 0x0000016d, 0x00000019, 0x00050080, 0x00000008, 0x00000195, 0x00000193, 0x000000bb,
        0x00060041, 0x00000197, 0x00000198, 0x00000191, 0x00000083, 0x00000195, 0x0004003d, 0x00000008,
        0x00000199, 0x00000198, 0x0004007c, 0x00000082, 0x00000265, 0x00000199, 0x000600ca, 0x00000082,
        0x00000267, 0x00000265, 0x00000083, 0x00000093, 0x0004006f, 0x00000006, 0x00000268, 0x00000267,
        0x000600ca, 0x00000082, 0x0000026a, 0x00000265, 0x00000093, 0x00000093, 0x0004006f, 0x00000006,
        0x0000026b, 0x0000026a, 0x000600ca, 0x00000082, 0x0000026d, 0x00000265, 0x0000009a, 0x00000093,
        0x0004006f, 0x00000006, 0x0000026e, 0x0000026d, 0x000600ca, 0x00000082, 0x00000270, 0x00000265,
        0x0000009e, 0x00000093, 0x0004006f, 0x00000006, 0x00000271, 0x00000270, 0x00070050, 0x00000010,
        0x00000272, 0x00000268, 0x0000026b, 0x0000026e, 0x00000271, 0x0005008e, 0x00000010, 0x00000274,
        0x00000272, 0x0000017b, 0x00060041, 0x0000019d, 0x0000019e, 0x0000018b, 0x00000160, 0x000000bb,
        0x0003003e, 0x0000019e, 0x00000274, 0x00060041, 0x00000197, 0x000001ab, 0x000001a5, 0x00000083,
        0x00000195, 0x0004003d, 0x00000008, 0x000001ac, 0x000001ab, 0x0004007c, 0x00000082, 0x00000279,
        0x000001ac, 0x000600ca, 0x00000082, 0x0000027b, 0x00000279, 0x00000083, 0x00000093, 0x0004006f,
        0x00000006, 0x0000027c, 0x0000027b, 0x000600ca, 0x00000082, 0x0000027e, 0x00000279, 0x00000093,
        0x00000093, 0x0004006f, 0x00000006, 0x0000027f, 0x0000027e, 0x000600ca, 0x00000082, 0x00000281,
        0x00000279, 0x0000009a, 0x00000093, 0x0004006f, 0x00000006, 0x00000282, 0x00000281, 0x000600ca,
        0x00000082, 0x00000284, 0x00000279, 0x0000009e, 0x00000093, 0x0004006f, 0x00000006, 0x00000285,
        0x00000284, 0x00070050, 0x00000010, 0x00000286, 0x0000027c, 0x0000027f, 0x00000282, 0x00000285,
        0x0005008e, 0x00000010, 0x00000288, 0x00000286, 0x00000187, 0x00060041, 0x0000019d, 0x000001b0,
        0x0000019f, 0x00000160, 0x000000bb, 0x0003003e, 0x000001b0, 0x00000288, 0x000200f9, 0x00000169,
        0x000200f8, 0x000001b1, 0x00060041, 0x0000019d, 0x000001b4, 0x0000018b, 0x00000160, 0x000000bb,
        0x0003003e, 0x000001b4, 0x000000f7, 0x00060041, 0x0000019d, 0x000001b7, 0x0000019f, 0x00000160,
        0x000000bb, 0x0003003e, 0x000001b7, 0x000000f7, 0x000200f9, 0x00000169, 0x000200f8, 0x00000169,
        0x000200f9, 0x00000158, 0x000200f8, 0x00000158, 0x00050080, 0x00000008, 0x000001b9, 0x000002f7,
        0x00000087, 0x000200f9, 0x00000155, 0x000200f8, 0x00000157, 0x000400e0, 0x0000002f, 0x0000002f,
        0x00000043, 0x00050082, 0x00000008, 0x000001bd, 0x000000d9, 0x000002f3, 0x0007000c, 0x00000008,
        0x000001be, 0x00000001, 0x00000026, 0x0000001f, 0x000001bd, 0x000200f9, 0x000001c0, 0x000200f8,
        0x000001c0, 0x000700f5, 0x00000008, 0x000002f9, 0x000000aa, 0x00000157, 0x00000217, 0x000001c3,
        0x000500b0, 0x0000001a, 0x000001c7, 0x000002f9, 0x000001be, 0x000400f6, 0x000001c2, 0x000001c3,
        0x00000000, 0x000400fa, 0x000001c7, 0x000001c1, 0x000001c2, 0x000200f8, 0x000001c1, 0x00060041,
        0x0000019d, 0x000001cb, 0x0000018b, 0x000002f9, 0x000000bb, 0x0004003d, 0x00000010, 0x000001cc,
        0x000001cb, 0x00060041, 0x0000019d, 0x000001d0, 0x0000019f, 0x000002f9, 0x000000bb, 0x0004003d,
        0x00000010, 0x000001d1, 0x000001d0, 0x000200f9, 0x000001d3, 0x000200f8, 0x000001d3, 0x000700f5,
        0x00000008, 0x000002fb, 0x000000aa, 0x000001c1, 0x00000215, 0x000001d6, 0x000500b0, 0x0000001a,
        0x000001d9, 0x000002fb, 0x0000002a, 0x000400f6, 0x000001d5, 0x000001d6, 0x00000000, 0x000400fa,
        0x000001d9, 0x000001d4, 0x000001d5, 0x000200f8, 0x000001d4, 0x00050041, 0x000000f8, 0x000001dc,
        0x00000125, 0x000002fb, 0x0004003d, 0x00000010, 0x000001dd, 0x000001dc, 0x00050094, 0x00000006,
        0x000001df, 0x000001dd, 0x000001cc, 0x000300f7, 0x000002f0, 0x00000000, 0x000300fb, 0x000000aa,
        0x0000028e, 0x000200f8, 0x0000028e, 0x0004003d, 0x00000008, 0x0000028f, 0x00000017, 0x000500ae,
        0x0000001a, 0x00000290, 0x0000028f, 0x00000019, 0x000300f7, 0x000002a7, 0x00000000, 0x000400fa,
        0x00000290, 0x00000291, 0x000002a7, 0x000200f8, 0x00000291, 0x0006015a, 0x00000006, 0x00000293,
        0x00000020, 0x000001df, 0x0000001f, 0x00050081, 0x00000006, 0x00000295, 0x000001df, 0x00000293,
        0x0006015a, 0x00000006, 0x00000297, 0x00000020, 0x00000295, 0x00000025, 0x00050081, 0x00000006,
        0x00000299, 0x00000295, 0x00000297, 0x0006015a, 0x00000006, 0x0000029b, 0x00000020, 0x00000299,
        0x0000002a, 0x00050081, 0x00000006, 0x0000029d, 0x00000299, 0x0000029b, 0x0006015a, 0x00000006,
        0x0000029f, 0x00000020, 0x0000029d, 0x0000002f, 0x00050081, 0x00000006, 0x000002a1, 0x0000029d,
        0x0000029f, 0x0006015a, 0x00000006, 0x000002a3, 0x00000020, 0x000002a1, 0x00000034, 0x00050081,
        0x00000006, 0x000002a5, 0x000002a1, 0x000002a3, 0x000200f9, 0x000002f0, 0x000200f8, 0x000002a7,
        0x00060041, 0x00000041, 0x000002ab, 0x0000003d, 0x000000bf, 0x000000bb, 0x0003003e, 0x000002ab,
        0x000001df, 0x000400e0, 0x0000002f, 0x0000002f, 0x00000043, 0x000500b0, 0x0000001a, 0x000002ad,
        0x000000bb, 0x0000001f, 0x000300f7, 0x000002ba, 0x00000000, 0x000400fa, 0x000002ad, 0x000002ae,
        0x000002ba, 0x000200f8, 0x000002ae, 0x00050080, 0x00000008, 0x000002b3, 0x000000bb, 0x0000001f,
        0x00060041, 0x00000041, 0x000002b4, 0x0000003d, 0x000000bf, 0x000002b3, 0x0004003d, 0x00000006,
        0x000002b5, 0x000002b4, 0x0004003d, 0x00000006, 0x000002b7, 0x000002ab, 0x00050081, 0x00000006,
        0x000002b8, 0x000002b7, 0x000002b5, 0x0003003e, 0x000002ab, 0x000002b8, 0x000200f9, 0x000002ba,
        0x000200f8, 0x000002ba, 0x000400e0, 0x0000002f, 0x0000002f, 0x00000043, 0x000500b0, 0x0000001a,
        0x000002bc, 0x000000bb, 0x00000025, 0x000300f7, 0x000002c9, 0x00000000, 0x000400fa, 0x000002bc,
        0x000002bd, 0x000002c9, 0x000200f8, 0x000002bd, 0x00050080, 0x00000008, 0x000002c2, 0x000000bb,
        0x00000025, 0x00060041, 0x00000041, 0x000002c3, 0x0000003d, 0x000000bf, 0x000002c2, 0x0004003d,
        0x00000006, 0x000002c4, 0x000002c3, 0x0004003d, 0x00000006, 0x000002c6, 0x000002ab, 0x00050081,
        0x00000006, 0x000002c7, 0x000002c6, 0x000002c4, 0x0003003e, 0x000002ab, 0x000002c7, 0x000200f9,
        0x000002c9, 0x000200f8, 0x000002c9, 0x000400e0, 0x0000002f, 0x0000002f, 0x00000043, 0x000500b0,
        0x0000001a, 0x000002cb, 0x000000bb, 0x0000002a, 0x000300f7, 0x000002d8, 0x00000000, 0x000400fa,
        0x000002cb, 0x000002cc, 0x000002d8, 0x000200f8, 0x000002cc, 0x00050080, 0x00000008, 0x000002d1,
        0x000000bb, 0x0000002a, 0x00060041, 0x00000041, 0x000002d2, 0x0000003d, 0x000000bf, 0x000002d1,
        0x0004003d, 0x00000006, 0x000002d3, 0x000002d2, 0x0004003d, 0x00000006, 0x000002d5, 0x000002ab,
        0x00050081, 0x00000006, 0x000002d6, 0x000002d5, 0x000002d3, 0x0003003e, 0x000002ab, 0x000002d6,
        0x000200f9, 0x000002d8, 0x000200f8, 0x000002d8, 0x000400e0, 0x0000002f, 0x0000002f, 0x00000043,
        0x000500b0, 0x0000001a, 0x000002da, 0x000000bb, 0x0000002f, 0x000300f7, 0x000002e7, 0x00000000,
        0x000400fa, 0x000002da, 0x000002db, 0x000002e7, 0x000200f8, 0x000002db, 0x00050080, 0x00000008,
        0x000002e0, 0x000000bb, 0x0000002f, 0x00060041, 0x00000041, 0x000002e1, 0x0000003d, 0x000000bf,
        0x000002e0, 0x0004003d, 0x00000006, 0x000002e2, 0x000002e1, 0x0004003d, 0x00000006, 0x000002e4,
        0x000002ab, 0x00050081, 0x00000006, 0x000002e5, 0x000002e4, 0x000002e2, 0x0003003e, 0x000002ab,
        0x000002e5, 0x000200f9, 0x000002e7, 0x000200f8, 0x000002e7, 0x000400e0, 0x0000002f, 0x0000002f,
        0x00000043, 0x00060041, 0x00000041, 0x000002e9, 0x0000003d, 0x000000bf, 0x00000083, 0x0004003d,
        0x00000006, 0x000002ea, 0x000002e9, 0x00060041, 0x00000041, 0x000002ec, 0x0000003d, 0x000000bf,
        0x00000087, 0x0004003d, 0x00000006, 0x000002ed, 0x000002ec, 0x00050081, 0x00000006, 0x000002ee,
        0x000002ea, 0x000002ed, 0x000400e0, 0x0000002f, 0x0000002f, 0x00000043, 0x000200f9, 0x000002f0,
        0x000200f8, 0x000002f0, 0x000700f5, 0x00000006, 0x000002fd, 0x000002a5, 0x00000291, 0x000002ee,
        0x000002e7, 0x00050041, 0x000001e7, 0x000001e8, 0x000000c3, 0x000001e6, 0x0004003d, 0x00000006,
        0x000001e9, 0x000001e8, 0x00050085, 0x00000006, 0x000001ea, 0x000002fd, 0x000001e9, 0x00050041,
        0x00000007, 0x000001ed, 0x000000fc, 0x000002fb, 0x0004003d, 0x00000006, 0x000001ee, 0x000001ed,
        0x0007000c, 0x00000006, 0x000001f0, 0x00000001, 0x00000028, 0x000001ee, 0x000001ea, 0x0004003d,
        0x00000006, 0x000001f4, 0x000001ed, 0x00050083, 0x00000006, 0x000001f6, 0x000001f4, 0x000001f0,
        0x0006000c, 0x00000006, 0x000001f7, 0x00000001, 0x0000001b, 0x000001f6, 0x00050083, 0x00000006,
        0x000001fb, 0x000001ea, 0x000001f0, 0x0006000c, 0x00000006, 0x000001fc, 0x00000001, 0x0000001b,
        0x000001fb, 0x00050041, 0x000000f8, 0x000001ff, 0x000000f4, 0x000002fb, 0x0004003d, 0x00000010,
        0x00000200, 0x000001ff, 0x0005008e, 0x00000010, 0x00000202, 0x00000200, 0x000001f7, 0x0005008e,
        0x00000010, 0x00000205, 0x000001d1, 0x000001fc, 0x00050081, 0x00000010, 0x00000206, 0x00000202,
        0x00000205, 0x0003003e, 0x000001ff, 0x00000206, 0x00050041, 0x00000007, 0x0000020a, 0x00000100,
        0x000002fb, 0x0004003d, 0x00000006, 0x0000020b, 0x0000020a, 0x00050085, 0x00000006, 0x0000020d,
        0x0000020b, 0x000001f7, 0x00050081, 0x00000006, 0x0000020f, 0x0000020d, 0x000001fc, 0x0003003e,
        0x0000020a, 0x0000020f, 0x0003003e, 0x000001ed, 0x000001f0, 0x000200f9, 0x000001d6, 0x000200f8,
        0x000001d6, 0x00050080, 0x00000008, 0x00000215, 0x000002fb, 0x00000087, 0x000200f9, 0x000001d3,
        0x000200f8, 0x000001d5, 0x000200f9, 0x000001c3, 0x000200f8, 0x000001c3, 0x00050080, 0x00000008,
        0x00000217, 0x000002f9, 0x00000087, 0x000200f9, 0x000001c0, 0x000200f8, 0x000001c2, 0x000400e0,
        0x0000002f, 0x0000002f, 0x00000043, 0x000200f9, 0x0000014f, 0x000200f8, 0x0000014f, 0x00050080,
        0x00000008, 0x00000219, 0x000002f3, 0x0000001f, 0x000200f9, 0x0000014c, 0x000200f8, 0x0000014e,
        0x000200f9, 0x0000021b, 0x000200f8, 0x0000021b, 0x000700f5, 0x00000008, 0x000002f4, 0x000000aa,
        0x0000014e, 0x00000257, 0x0000021e, 0x000500b0, 0x0000001a, 0x00000221, 0x000002f4, 0x0000002a,
        0x000400f6, 0x0000021d, 0x0000021e, 0x00000000, 0x000400fa, 0x00000221, 0x0000021c, 0x0000021d,
        0x000200f8, 0x0000021c, 0x00050041, 0x000000f0, 0x00000223, 0x000000eb, 0x000002f4, 0x0004003d,
        0x0000001a, 0x00000224, 0x00000223, 0x000300f7, 0x00000226, 0x00000000, 0x000400fa, 0x00000224,
        0x00000225, 0x00000226, 0x000200f8, 0x00000225, 0x00050084, 0x00000008, 0x0000022b, 0x000000ac,
        0x000000c6, 0x00050041, 0x00000009, 0x0000022d, 0x0000011d, 0x000002f4, 0x0004003d, 0x00000008,
        0x0000022e, 0x0000022d, 0x00050080, 0x00000008, 0x0000022f, 0x0000022b, 0x0000022e, 0x00050041,
        0x000000c4, 0x00000230, 0x000000c3, 0x00000087, 0x0004003d, 0x00000008, 0x00000231, 0x00000230,
        0x00050084, 0x00000008, 0x00000232, 0x0000022f, 0x00000231, 0x00050041, 0x00000009, 0x00000234,
        0x00000121, 0x000002f4, 0x0004003d, 0x00000008, 0x00000235, 0x00000234, 0x00050080, 0x00000008,
        0x00000236, 0x00000232, 0x00000235, 0x00050084, 0x00000008, 0x0000023c, 0x00000236, 0x00000019,
        0x00050080, 0x00000008, 0x0000023e, 0x0000023c, 0x000000bb, 0x00050041, 0x000000f8, 0x00000240,
        0x000000f4, 0x000002f4, 0x0004003d, 0x00000010, 0x00000241, 0x00000240, 0x00060041, 0x00000134,
        0x00000242, 0x0000023a, 0x00000083, 0x0000023e, 0x0003003e, 0x00000242, 0x00000241, 0x000500aa,
        0x0000001a, 0x00000244, 0x000000bb, 0x000000aa, 0x000300f7, 0x00000246, 0x00000000, 0x000400fa,
        0x00000244, 0x00000245, 0x00000246, 0x000200f8, 0x00000245, 0x00050041, 0x00000007, 0x0000024e,
        0x000000fc, 0x000002f4, 0x0004003d, 0x00000006, 0x0000024f, 0x0000024e, 0x00050041, 0x00000007,
        0x00000251, 0x00000100, 0x000002f4, 0x0004003d, 0x00000006, 0x00000252, 0x00000251, 0x00050050,
        0x00000247, 0x00000253, 0x0000024f, 0x00000252, 0x00060041, 0x00000254, 0x00000255, 0x0000024b,
        0x00000083, 0x00000236, 0x0003003e, 0x00000255, 0x00000253, 0x000200f9, 0x00000246, 0x000200f8,
        0x00000246, 0x000200f9, 0x00000226, 0x000200f8, 0x00000226, 0x000200f9, 0x0000021e, 0x000200f8,
        0x0000021e, 0x00050080, 0x00000008, 0x00000257, 0x000002f4, 0x00000087, 0x000200f9, 0x0000021b,
        0x000200f8, 0x0000021d, 0x000100fd, 0x00010038,
    ];

    type VkFlags = u32;
    type VkBool32 = u32;
    type VkDeviceSize = u64;
    type VkInstance = *mut c_void;
    type VkPhysicalDevice = *mut c_void;
    type VkDevice = *mut c_void;
    type VkQueue = *mut c_void;
    type VkCommandPool = u64;
    type VkCommandBuffer = *mut c_void;
    type VkDeviceMemory = u64;
    type VkBuffer = u64;
    type VkShaderModule = u64;
    type VkDescriptorSetLayout = u64;
    type VkPipelineLayout = u64;
    type VkPipeline = u64;
    type VkDescriptorPool = u64;
    type VkDescriptorSet = u64;
    type VkFence = u64;

    #[repr(C)]
    struct VkApplicationInfo {
        s_type: u32,
        p_next: *const c_void,
        p_app_name: *const c_char,
        app_ver: u32,
        p_eng_name: *const c_char,
        eng_ver: u32,
        api_ver: u32,
    }
    #[repr(C)]
    struct VkInstanceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        p_app_info: *const VkApplicationInfo,
        layer_cnt: u32,
        pp_layers: *const *const c_char,
        ext_cnt: u32,
        pp_exts: *const *const c_char,
    }
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct VkQueueFamilyProperties {
        queue_flags: VkFlags,
        queue_count: u32,
        timestamp_valid_bits: u32,
        min_img_gran: [u32; 3],
    }
    #[repr(C)]
    struct VkDeviceQueueCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        queue_family_index: u32,
        queue_count: u32,
        p_queue_priorities: *const f32,
    }
    #[repr(C)]
    struct VkDeviceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        queue_create_info_count: u32,
        p_queue_create_infos: *const VkDeviceQueueCreateInfo,
        layer_cnt: u32,
        pp_layers: *const *const c_char,
        ext_cnt: u32,
        pp_exts: *const *const c_char,
        p_enabled_features: *const c_void,
    }
    #[repr(C)]
    struct VkPhysicalDeviceShaderIntegerDotProductFeatures {
        s_type: u32,
        p_next: *mut c_void,
        shader_integer_dot_product: VkBool32,
    }
    #[repr(C)]
    struct VkPhysicalDeviceFeatures2 {
        s_type: u32,
        p_next: *mut c_void,
        raw: [u32; 55],
    }
    #[repr(C)]
    struct VkPhysicalDeviceShaderIntegerDotProductProperties {
        s_type: u32,
        p_next: *mut c_void,
        flags: [VkBool32; 32],
    }
    #[repr(C)]
    struct VkPhysicalDeviceProperties2 {
        s_type: u32,
        p_next: *mut c_void,
        raw: [u8; 1024],
    }
    #[repr(C)]
    struct VkPhysicalDeviceSubgroupProperties {
        s_type: u32,
        p_next: *mut c_void,
        size: u32,
        stages: u32,
        operations: u32,
        quad_all_stages: VkBool32,
    }
    #[repr(C)]
    struct VkPhysicalDeviceFloat16Int8Features {
        s_type: u32,
        p_next: *const c_void,
        shader_float16: VkBool32,
        shader_int8: VkBool32,
    }
    #[repr(C)]
    struct VkPhysicalDevice16BitStorageFeatures {
        s_type: u32,
        p_next: *const c_void,
        storage_buffer_16bit: VkBool32,
        uniform_and_storage_16bit: VkBool32,
        storage_push_constant_16: VkBool32,
        storage_input_output_16: VkBool32,
    }
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct VkMemoryType {
        property_flags: VkFlags,
        heap_index: u32,
    }
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct VkMemoryHeap {
        size: VkDeviceSize,
        flags: VkFlags,
    }
    #[repr(C)]
    struct VkPhysicalDeviceMemoryProperties {
        memory_type_count: u32,
        memory_types: [VkMemoryType; 32],
        memory_heap_count: u32,
        memory_heaps: [VkMemoryHeap; 16],
    }
    #[repr(C)]
    struct VkBufferCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        size: VkDeviceSize,
        usage: VkFlags,
        sharing_mode: u32,
        queue_family_index_count: u32,
        p_queue_family_indices: *const u32,
    }
    #[repr(C)]
    #[derive(Default)]
    struct VkMemoryRequirements {
        size: VkDeviceSize,
        alignment: VkDeviceSize,
        memory_type_bits: u32,
    }
    #[repr(C)]
    struct VkMemoryAllocateInfo {
        s_type: u32,
        p_next: *const c_void,
        allocation_size: VkDeviceSize,
        memory_type_index: u32,
    }
    #[repr(C)]
    struct VkShaderModuleCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        code_size: usize,
        p_code: *const u32,
    }
    #[repr(C)]
    struct VkDescriptorSetLayoutBinding {
        binding: u32,
        descriptor_type: u32,
        descriptor_count: u32,
        stage_flags: VkFlags,
        p_immutable_samplers: *const c_void,
    }
    #[repr(C)]
    struct VkDescriptorSetLayoutCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        binding_count: u32,
        p_bindings: *const VkDescriptorSetLayoutBinding,
    }
    #[repr(C)]
    struct VkPushConstantRange {
        stage_flags: VkFlags,
        offset: u32,
        size: u32,
    }
    #[repr(C)]
    struct VkPipelineLayoutCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        set_layout_count: u32,
        p_set_layouts: *const VkDescriptorSetLayout,
        push_constant_range_count: u32,
        p_push_constant_ranges: *const VkPushConstantRange,
    }
    #[repr(C)]
    struct VkPipelineShaderStageCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        stage: VkFlags,
        module: VkShaderModule,
        p_name: *const c_char,
        p_spec: *const c_void,
    }
    #[repr(C)]
    struct VkComputePipelineCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        stage: VkPipelineShaderStageCreateInfo,
        layout: VkPipelineLayout,
        base_pipeline_handle: VkPipeline,
        base_pipeline_index: i32,
    }
    #[repr(C)]
    struct VkDescriptorPoolSize {
        ty: u32,
        descriptor_count: u32,
    }
    #[repr(C)]
    struct VkDescriptorPoolCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        max_sets: u32,
        pool_size_count: u32,
        p_pool_sizes: *const VkDescriptorPoolSize,
    }
    #[repr(C)]
    struct VkDescriptorSetAllocateInfo {
        s_type: u32,
        p_next: *const c_void,
        descriptor_pool: VkDescriptorPool,
        descriptor_set_count: u32,
        p_set_layouts: *const VkDescriptorSetLayout,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkDescriptorBufferInfo {
        buffer: VkBuffer,
        offset: VkDeviceSize,
        range: VkDeviceSize,
    }
    #[repr(C)]
    struct VkWriteDescriptorSet {
        s_type: u32,
        p_next: *const c_void,
        dst_set: VkDescriptorSet,
        dst_binding: u32,
        dst_array_element: u32,
        descriptor_count: u32,
        descriptor_type: u32,
        p_image_info: *const c_void,
        p_buffer_info: *const VkDescriptorBufferInfo,
        p_texel_buffer_view: *const c_void,
    }
    #[repr(C)]
    struct VkCommandPoolCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        queue_family_index: u32,
    }
    #[repr(C)]
    struct VkCommandBufferAllocateInfo {
        s_type: u32,
        p_next: *const c_void,
        command_pool: VkCommandPool,
        level: u32,
        command_buffer_count: u32,
    }
    #[repr(C)]
    struct VkCommandBufferBeginInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
        p_inheritance: *const c_void,
    }
    #[repr(C)]
    struct VkMemoryBarrier {
        s_type: u32,
        p_next: *const c_void,
        src_access_mask: VkFlags,
        dst_access_mask: VkFlags,
    }
    #[repr(C)]
    struct VkSubmitInfo {
        s_type: u32,
        p_next: *const c_void,
        wait_sem_cnt: u32,
        p_wait_sems: *const c_void,
        p_wait_dst_stage: *const VkFlags,
        cmd_buf_cnt: u32,
        p_cmd_bufs: *const VkCommandBuffer,
        sig_sem_cnt: u32,
        p_sig_sems: *const c_void,
    }
    #[repr(C)]
    struct VkFenceCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        flags: VkFlags,
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkExtensionProperties {
        extension_name: [c_char; 256],
        spec_version: u32,
    }
    #[repr(C)]
    struct VkPhysicalDeviceExternalMemoryHostPropertiesEXT {
        s_type: u32,
        p_next: *mut c_void,
        min_imported_host_pointer_alignment: VkDeviceSize,
    }
    #[repr(C)]
    struct VkExternalMemoryBufferCreateInfo {
        s_type: u32,
        p_next: *const c_void,
        handle_types: VkFlags,
    }
    #[repr(C)]
    struct VkImportMemoryHostPointerInfoEXT {
        s_type: u32,
        p_next: *const c_void,
        handle_type: VkFlags,
        p_host_pointer: *mut c_void,
    }
    #[repr(C)]
    struct VkMemoryHostPointerPropertiesEXT {
        s_type: u32,
        p_next: *mut c_void,
        memory_type_bits: u32,
    }

    type PfnVkGetMemoryHostPointerPropertiesEXT = unsafe extern "C" fn(
        VkDevice,
        VkFlags,
        *const c_void,
        *mut VkMemoryHostPointerPropertiesEXT,
    ) -> i32;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct PushConstants {
        t: u32,
        h: u32,
        n_kv: u32,
        pos0: u32,
        scale: f32,
        pad0: u32,
        pad1: u32,
        pad2: u32,
    }

    #[allow(non_snake_case)]
    struct VkFns {
        lib: *mut c_void,
        vkCreateInstance: unsafe extern "C" fn(
            *const VkInstanceCreateInfo,
            *const c_void,
            *mut VkInstance,
        ) -> i32,
        vkDestroyInstance: unsafe extern "C" fn(VkInstance, *const c_void),
        vkEnumeratePhysicalDevices:
            unsafe extern "C" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> i32,
        vkGetPhysicalDeviceQueueFamilyProperties:
            unsafe extern "C" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties),
        vkGetPhysicalDeviceMemoryProperties:
            unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties),
        vkGetPhysicalDeviceFeatures2:
            Option<unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceFeatures2)>,
        vkGetPhysicalDeviceProperties2:
            Option<unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties2)>,
        vkEnumerateDeviceExtensionProperties: Option<
            unsafe extern "C" fn(
                VkPhysicalDevice,
                *const c_char,
                *mut u32,
                *mut VkExtensionProperties,
            ) -> i32,
        >,
        vkGetDeviceProcAddr: Option<unsafe extern "C" fn(VkDevice, *const c_char) -> *mut c_void>,
        vkCreateDevice: unsafe extern "C" fn(
            VkPhysicalDevice,
            *const VkDeviceCreateInfo,
            *const c_void,
            *mut VkDevice,
        ) -> i32,
        vkDestroyDevice: unsafe extern "C" fn(VkDevice, *const c_void),
        vkGetDeviceQueue: unsafe extern "C" fn(VkDevice, u32, u32, *mut VkQueue),
        vkCreateBuffer: unsafe extern "C" fn(
            VkDevice,
            *const VkBufferCreateInfo,
            *const c_void,
            *mut VkBuffer,
        ) -> i32,
        vkDestroyBuffer: unsafe extern "C" fn(VkDevice, VkBuffer, *const c_void),
        vkGetBufferMemoryRequirements:
            unsafe extern "C" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements),
        vkAllocateMemory: unsafe extern "C" fn(
            VkDevice,
            *const VkMemoryAllocateInfo,
            *const c_void,
            *mut VkDeviceMemory,
        ) -> i32,
        vkFreeMemory: unsafe extern "C" fn(VkDevice, VkDeviceMemory, *const c_void),
        vkBindBufferMemory:
            unsafe extern "C" fn(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> i32,
        vkMapMemory: unsafe extern "C" fn(
            VkDevice,
            VkDeviceMemory,
            VkDeviceSize,
            VkDeviceSize,
            VkFlags,
            *mut *mut c_void,
        ) -> i32,
        vkCreateShaderModule: unsafe extern "C" fn(
            VkDevice,
            *const VkShaderModuleCreateInfo,
            *const c_void,
            *mut VkShaderModule,
        ) -> i32,
        vkDestroyShaderModule: unsafe extern "C" fn(VkDevice, VkShaderModule, *const c_void),
        vkCreateDescriptorSetLayout: unsafe extern "C" fn(
            VkDevice,
            *const VkDescriptorSetLayoutCreateInfo,
            *const c_void,
            *mut VkDescriptorSetLayout,
        ) -> i32,
        vkDestroyDescriptorSetLayout:
            unsafe extern "C" fn(VkDevice, VkDescriptorSetLayout, *const c_void),
        vkCreatePipelineLayout: unsafe extern "C" fn(
            VkDevice,
            *const VkPipelineLayoutCreateInfo,
            *const c_void,
            *mut VkPipelineLayout,
        ) -> i32,
        vkDestroyPipelineLayout: unsafe extern "C" fn(VkDevice, VkPipelineLayout, *const c_void),
        vkCreateComputePipelines: unsafe extern "C" fn(
            VkDevice,
            u64,
            u32,
            *const VkComputePipelineCreateInfo,
            *const c_void,
            *mut VkPipeline,
        ) -> i32,
        vkDestroyPipeline: unsafe extern "C" fn(VkDevice, VkPipeline, *const c_void),
        vkCreateDescriptorPool: unsafe extern "C" fn(
            VkDevice,
            *const VkDescriptorPoolCreateInfo,
            *const c_void,
            *mut VkDescriptorPool,
        ) -> i32,
        vkDestroyDescriptorPool: unsafe extern "C" fn(VkDevice, VkDescriptorPool, *const c_void),
        vkAllocateDescriptorSets: unsafe extern "C" fn(
            VkDevice,
            *const VkDescriptorSetAllocateInfo,
            *mut VkDescriptorSet,
        ) -> i32,
        vkUpdateDescriptorSets:
            unsafe extern "C" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void),
        vkCreateCommandPool: unsafe extern "C" fn(
            VkDevice,
            *const VkCommandPoolCreateInfo,
            *const c_void,
            *mut VkCommandPool,
        ) -> i32,
        vkDestroyCommandPool: unsafe extern "C" fn(VkDevice, VkCommandPool, *const c_void),
        vkAllocateCommandBuffers: unsafe extern "C" fn(
            VkDevice,
            *const VkCommandBufferAllocateInfo,
            *mut VkCommandBuffer,
        ) -> i32,
        vkBeginCommandBuffer:
            unsafe extern "C" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> i32,
        vkEndCommandBuffer: unsafe extern "C" fn(VkCommandBuffer) -> i32,
        vkCmdBindPipeline: unsafe extern "C" fn(VkCommandBuffer, u32, VkPipeline),
        vkCmdBindDescriptorSets: unsafe extern "C" fn(
            VkCommandBuffer,
            u32,
            VkPipelineLayout,
            u32,
            u32,
            *const VkDescriptorSet,
            u32,
            *const u32,
        ),
        vkCmdPushConstants: unsafe extern "C" fn(
            VkCommandBuffer,
            VkPipelineLayout,
            VkFlags,
            u32,
            u32,
            *const c_void,
        ),
        vkCmdDispatch: unsafe extern "C" fn(VkCommandBuffer, u32, u32, u32),
        vkCmdPipelineBarrier: unsafe extern "C" fn(
            VkCommandBuffer,
            VkFlags,
            VkFlags,
            VkFlags,
            u32,
            *const VkMemoryBarrier,
            u32,
            *const c_void,
            u32,
            *const c_void,
        ),
        vkQueueSubmit: unsafe extern "C" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> i32,
        vkCreateFence: unsafe extern "C" fn(
            VkDevice,
            *const VkFenceCreateInfo,
            *const c_void,
            *mut VkFence,
        ) -> i32,
        vkDestroyFence: unsafe extern "C" fn(VkDevice, VkFence, *const c_void),
        vkWaitForFences: unsafe extern "C" fn(VkDevice, u32, *const VkFence, VkBool32, u64) -> i32,
        vkResetFences: unsafe extern "C" fn(VkDevice, u32, *const VkFence) -> i32,
    }

    impl VkFns {
        #[expect(clippy::missing_transmute_annotations)]
        unsafe fn load() -> Result<Self, String> {
            let soname = CString::new("libvulkan.so.1").unwrap();
            let lib = libc::dlopen(soname.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
            if lib.is_null() {
                return Err("vk-attn: libvulkan.so.1 not available".into());
            }
            macro_rules! sym {
                ($name:ident) => {{
                    let cs = CString::new(stringify!($name)).unwrap();
                    let p = libc::dlsym(lib, cs.as_ptr());
                    if p.is_null() {
                        libc::dlclose(lib);
                        return Err(format!("vk-attn: missing symbol {}", stringify!($name)));
                    }
                    std::mem::transmute(p)
                }};
            }
            Ok(Self {
                lib,
                vkCreateInstance: sym!(vkCreateInstance),
                vkDestroyInstance: sym!(vkDestroyInstance),
                vkEnumeratePhysicalDevices: sym!(vkEnumeratePhysicalDevices),
                vkGetPhysicalDeviceQueueFamilyProperties: sym!(
                    vkGetPhysicalDeviceQueueFamilyProperties
                ),
                vkGetPhysicalDeviceMemoryProperties: sym!(vkGetPhysicalDeviceMemoryProperties),
                vkGetPhysicalDeviceFeatures2: {
                    let cs = CString::new("vkGetPhysicalDeviceFeatures2").unwrap();
                    let p = libc::dlsym(lib, cs.as_ptr());
                    if p.is_null() {
                        None
                    } else {
                        Some(std::mem::transmute(p))
                    }
                },
                vkGetPhysicalDeviceProperties2: {
                    let cs = CString::new("vkGetPhysicalDeviceProperties2").unwrap();
                    let p = libc::dlsym(lib, cs.as_ptr());
                    if p.is_null() {
                        None
                    } else {
                        Some(std::mem::transmute(p))
                    }
                },
                vkEnumerateDeviceExtensionProperties: {
                    let cs = CString::new("vkEnumerateDeviceExtensionProperties").unwrap();
                    let p = libc::dlsym(lib, cs.as_ptr());
                    if p.is_null() {
                        None
                    } else {
                        Some(std::mem::transmute(p))
                    }
                },
                vkGetDeviceProcAddr: {
                    let cs = CString::new("vkGetDeviceProcAddr").unwrap();
                    let p = libc::dlsym(lib, cs.as_ptr());
                    if p.is_null() {
                        None
                    } else {
                        Some(std::mem::transmute(p))
                    }
                },
                vkCreateDevice: sym!(vkCreateDevice),
                vkDestroyDevice: sym!(vkDestroyDevice),
                vkGetDeviceQueue: sym!(vkGetDeviceQueue),
                vkCreateBuffer: sym!(vkCreateBuffer),
                vkDestroyBuffer: sym!(vkDestroyBuffer),
                vkGetBufferMemoryRequirements: sym!(vkGetBufferMemoryRequirements),
                vkAllocateMemory: sym!(vkAllocateMemory),
                vkFreeMemory: sym!(vkFreeMemory),
                vkBindBufferMemory: sym!(vkBindBufferMemory),
                vkMapMemory: sym!(vkMapMemory),
                vkCreateShaderModule: sym!(vkCreateShaderModule),
                vkDestroyShaderModule: sym!(vkDestroyShaderModule),
                vkCreateDescriptorSetLayout: sym!(vkCreateDescriptorSetLayout),
                vkDestroyDescriptorSetLayout: sym!(vkDestroyDescriptorSetLayout),
                vkCreatePipelineLayout: sym!(vkCreatePipelineLayout),
                vkDestroyPipelineLayout: sym!(vkDestroyPipelineLayout),
                vkCreateComputePipelines: sym!(vkCreateComputePipelines),
                vkDestroyPipeline: sym!(vkDestroyPipeline),
                vkCreateDescriptorPool: sym!(vkCreateDescriptorPool),
                vkDestroyDescriptorPool: sym!(vkDestroyDescriptorPool),
                vkAllocateDescriptorSets: sym!(vkAllocateDescriptorSets),
                vkUpdateDescriptorSets: sym!(vkUpdateDescriptorSets),
                vkCreateCommandPool: sym!(vkCreateCommandPool),
                vkDestroyCommandPool: sym!(vkDestroyCommandPool),
                vkAllocateCommandBuffers: sym!(vkAllocateCommandBuffers),
                vkBeginCommandBuffer: sym!(vkBeginCommandBuffer),
                vkEndCommandBuffer: sym!(vkEndCommandBuffer),
                vkCmdBindPipeline: sym!(vkCmdBindPipeline),
                vkCmdBindDescriptorSets: sym!(vkCmdBindDescriptorSets),
                vkCmdPushConstants: sym!(vkCmdPushConstants),
                vkCmdDispatch: sym!(vkCmdDispatch),
                vkCmdPipelineBarrier: sym!(vkCmdPipelineBarrier),
                vkQueueSubmit: sym!(vkQueueSubmit),
                vkCreateFence: sym!(vkCreateFence),
                vkDestroyFence: sym!(vkDestroyFence),
                vkWaitForFences: sym!(vkWaitForFences),
                vkResetFences: sym!(vkResetFences),
            })
        }
    }

    struct VkBuf {
        buf: VkBuffer,
        mem: VkDeviceMemory,
        ptr: *mut c_void,
        size: VkDeviceSize,
    }

    impl VkBuf {
        unsafe fn new(
            f: &VkFns,
            dev: VkDevice,
            mem_idx: u32,
            size: VkDeviceSize,
        ) -> Result<Self, String> {
            let alloc_sz = size.max(4096);
            let bci = VkBufferCreateInfo {
                s_type: 12,
                p_next: null(),
                flags: 0,
                size: alloc_sz,
                usage: 0x80,
                sharing_mode: 0,
                queue_family_index_count: 0,
                p_queue_family_indices: null(),
            };
            let mut buf: VkBuffer = 0;
            if (f.vkCreateBuffer)(dev, &bci, null(), &mut buf) != 0 {
                return Err("vk-attn: vkCreateBuffer failed".into());
            }
            let mut mr = VkMemoryRequirements::default();
            (f.vkGetBufferMemoryRequirements)(dev, buf, &mut mr);
            let mai = VkMemoryAllocateInfo {
                s_type: 5,
                p_next: null(),
                allocation_size: mr.size,
                memory_type_index: mem_idx,
            };
            let mut mem: VkDeviceMemory = 0;
            if (f.vkAllocateMemory)(dev, &mai, null(), &mut mem) != 0 {
                (f.vkDestroyBuffer)(dev, buf, null());
                return Err(format!(
                    "vk-attn: vkAllocateMemory ({} MiB) failed",
                    mr.size >> 20
                ));
            }
            if (f.vkBindBufferMemory)(dev, buf, mem, 0) != 0 {
                (f.vkFreeMemory)(dev, mem, null());
                (f.vkDestroyBuffer)(dev, buf, null());
                return Err("vk-attn: vkBindBufferMemory failed".into());
            }
            let mut ptr: *mut c_void = null_mut();
            if (f.vkMapMemory)(dev, mem, 0, alloc_sz, 0, &mut ptr) != 0 || ptr.is_null() {
                (f.vkFreeMemory)(dev, mem, null());
                (f.vkDestroyBuffer)(dev, buf, null());
                return Err("vk-attn: vkMapMemory failed".into());
            }
            Ok(Self {
                buf,
                mem,
                ptr,
                size: alloc_sz,
            })
        }

        unsafe fn destroy(&self, f: &VkFns, dev: VkDevice) {
            (f.vkFreeMemory)(dev, self.mem, null());
            (f.vkDestroyBuffer)(dev, self.buf, null());
        }
    }

    #[derive(Clone, Copy)]
    struct ExtMemHost {
        min_align: usize,
        get_host_ptr_props: PfnVkGetMemoryHostPointerPropertiesEXT,
        mem_type_count: u32,
        mem_type_flags: [VkFlags; 32],
    }

    /// True when `[ptr, ptr + byte_len)` can be imported safely via `VK_EXT_external_memory_host`
    /// without touching a single byte outside the caller's slice.
    #[inline]
    pub(crate) const fn host_import_eligible(
        ptr: usize,
        byte_len: usize,
        min_align: usize,
    ) -> bool {
        ptr != 0
            && byte_len > 0
            && min_align > 0
            && min_align.is_power_of_two()
            && (ptr & (min_align - 1)) == 0
            && (byte_len & (min_align - 1)) == 0
    }

    struct VkHostBuf {
        buf: VkBuffer,
        mem: VkDeviceMemory,
        size: VkDeviceSize,
    }

    impl VkHostBuf {
        unsafe fn try_import(
            f: &VkFns,
            dev: VkDevice,
            ext: &ExtMemHost,
            ptr: *const c_void,
            byte_len: usize,
        ) -> Option<Self> {
            if !host_import_eligible(ptr as usize, byte_len, ext.min_align) {
                return None;
            }
            let mut hp = VkMemoryHostPointerPropertiesEXT {
                s_type: VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT,
                p_next: null_mut(),
                memory_type_bits: 0,
            };
            if (ext.get_host_ptr_props)(
                dev,
                VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                ptr,
                &mut hp,
            ) != 0
                || hp.memory_type_bits == 0
            {
                return None;
            }

            let embci = VkExternalMemoryBufferCreateInfo {
                s_type: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
                p_next: null(),
                handle_types: VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
            };
            let bci = VkBufferCreateInfo {
                s_type: 12,
                p_next: (&embci as *const VkExternalMemoryBufferCreateInfo).cast(),
                flags: 0,
                size: byte_len as VkDeviceSize,
                usage: 0x80,
                sharing_mode: 0,
                queue_family_index_count: 0,
                p_queue_family_indices: null(),
            };
            let mut buf: VkBuffer = 0;
            if (f.vkCreateBuffer)(dev, &bci, null(), &mut buf) != 0 {
                return None;
            }
            let mut mr = VkMemoryRequirements::default();
            (f.vkGetBufferMemoryRequirements)(dev, buf, &mut mr);
            if mr.size > byte_len as VkDeviceSize || mr.alignment > ext.min_align as VkDeviceSize {
                (f.vkDestroyBuffer)(dev, buf, null());
                return None;
            }
            let valid_bits = mr.memory_type_bits & hp.memory_type_bits;
            let n_types = ext.mem_type_count.min(32) as usize;
            let want_cached =
                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
            let mem_idx = (0..n_types)
                .find(|&i| {
                    (valid_bits & (1u32 << i)) != 0
                        && (ext.mem_type_flags[i] & want_cached) == want_cached
                })
                .or_else(|| {
                    (0..n_types).find(|&i| {
                        (valid_bits & (1u32 << i)) != 0
                            && (ext.mem_type_flags[i] & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                                == VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
                    })
                });
            let Some(mem_idx) = mem_idx else {
                (f.vkDestroyBuffer)(dev, buf, null());
                return None;
            };
            let import_info = VkImportMemoryHostPointerInfoEXT {
                s_type: VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
                p_next: null(),
                handle_type: VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                p_host_pointer: ptr as *mut c_void,
            };
            let mai = VkMemoryAllocateInfo {
                s_type: 5,
                p_next: (&import_info as *const VkImportMemoryHostPointerInfoEXT).cast(),
                allocation_size: byte_len as VkDeviceSize,
                memory_type_index: mem_idx as u32,
            };
            let mut mem: VkDeviceMemory = 0;
            if (f.vkAllocateMemory)(dev, &mai, null(), &mut mem) != 0 {
                (f.vkDestroyBuffer)(dev, buf, null());
                return None;
            }
            if (f.vkBindBufferMemory)(dev, buf, mem, 0) != 0 {
                (f.vkFreeMemory)(dev, mem, null());
                (f.vkDestroyBuffer)(dev, buf, null());
                return None;
            }
            Some(Self {
                buf,
                mem,
                size: byte_len as VkDeviceSize,
            })
        }

        unsafe fn destroy(&self, f: &VkFns, dev: VkDevice) {
            (f.vkFreeMemory)(dev, self.mem, null());
            (f.vkDestroyBuffer)(dev, self.buf, null());
        }
    }

    #[inline]
    unsafe fn split_q8_0_row_128(src: *const u8, dst_q: *mut u8, dst_s: *mut u16) {
        // Unrolled 4-block Q8_0 row split (D=128): gather 4 FP16 scales into one contiguous
        // 8-byte write and issue 4 x 32-byte copies (NEON ldp/stp on aarch64).
        let scales = [
            u16::from_le(std::ptr::read_unaligned(src as *const u16)),
            u16::from_le(std::ptr::read_unaligned(
                src.add(Q8_0_BLK_BYTES) as *const u16
            )),
            u16::from_le(std::ptr::read_unaligned(
                src.add(2 * Q8_0_BLK_BYTES) as *const u16
            )),
            u16::from_le(std::ptr::read_unaligned(
                src.add(3 * Q8_0_BLK_BYTES) as *const u16
            )),
        ];
        std::ptr::copy_nonoverlapping(scales.as_ptr(), dst_s, Q8_0_NBLK);
        std::ptr::copy_nonoverlapping(src.add(2), dst_q, 32);
        std::ptr::copy_nonoverlapping(src.add(Q8_0_BLK_BYTES + 2), dst_q.add(32), 32);
        std::ptr::copy_nonoverlapping(src.add(2 * Q8_0_BLK_BYTES + 2), dst_q.add(64), 32);
        std::ptr::copy_nonoverlapping(src.add(3 * Q8_0_BLK_BYTES + 2), dst_q.add(96), 32);
    }

    /// Pending asynchronous Adreno GQA FlashAttention-2 submission returned by
    /// [`VkGqaAttn::submit_gqa_f16_vt`] or [`VkGqaAttn::submit_gqa_q8`].
    pub struct VkAttnPending {
        slot: usize,
        t: usize,
        h: usize,
        h_kv: usize,
        group: usize,
        group_pad: usize,
        out_imported: bool,
        zc_bufs: Vec<VkHostBuf>,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum GqaTileKind {
        Gqa8,
        Gqa6,
        Gqa16,
    }

    struct VkAttnSlot {
        buf_q: VkBuf,
        buf_q14: VkBuf, // Wave 3 pre-quantized 2-pass Q14 [T * H_pad * 4 * 5 uvec4]
        buf_gate: VkBuf,
        buf_k: VkBuf,  // F16 K [H_kv, n_kv, 128] or Q8_0 K_q [H_kv, n_kv, 128]
        buf_ks: VkBuf, // Q8_0 K_s [H_kv, n_kv, 4] f16
        buf_v: VkBuf,  // F16 V [H_kv, n_kv, 128] or Q8_0 V_q [H_kv, n_kv, 128]
        buf_vs: VkBuf, // Q8_0 V_s [H_kv, n_kv, 4] f16
        buf_out: VkBuf,
        dset_f16: VkDescriptorSet,
        dset_f16_zc: VkDescriptorSet,
        dset_q8: VkDescriptorSet, // binding 0 = buf_q (verify_q8 & !use_q8_dp4a fallback)
        dset_q8_dp4a: VkDescriptorSet, // binding 0 = buf_q14 (Wave 3 Q8 DP4A)
        dset_q8_zc: VkDescriptorSet,
        dset_f16_shared: VkDescriptorSet,
        dset_q8_shared: VkDescriptorSet,
        dset_q14: VkDescriptorSet,
        dset_q14_zc: VkDescriptorSet,
        cb: VkCommandBuffer,
        fence: VkFence,
        in_flight: bool,
        last_kv_stride: usize,
        mt_pc: PushConstants,
        mt_is_q8: bool,
        mt_tile: GqaTileKind,
        mt_kvh_start: usize,
        mt_kvh_count: usize,
        mt_kvh_cap: usize,
        mt_shared_kvh_staged: usize,
        mt_shared_kv: bool,
        mt_use_zc_dset: bool,
        mt_zc_q: bool,
        mt_zc_k: bool,
        mt_zc_v: bool,
        mt_zc_out: bool,
        mt_zc_gate: bool,
        mt_zc_bufs: Vec<VkHostBuf>,
        mt_persist_q8_key: Option<usize>,
        mt_persist_kv_begin: usize,
        mt_persist_kv_end: usize,
        mt_n_grp: u32,
        mt_grid_y: u32,
        mt_grid_z: u32,
        verify_n_splits: usize,
        verify_t: usize,
        verify_h: usize,
        verify_h_kv: usize,
        verify_pos0: usize,
        verify_scale: f32,
        verify_is_q8: bool,
    }

    impl VkAttnSlot {
        #[allow(clippy::too_many_arguments)]
        unsafe fn new(
            f: &VkFns,
            dev: VkDevice,
            mem_idx: u32,
            dset_f16: VkDescriptorSet,
            dset_f16_zc: VkDescriptorSet,
            dset_q8: VkDescriptorSet,
            dset_q8_dp4a: VkDescriptorSet,
            dset_q8_zc: VkDescriptorSet,
            dset_f16_shared: VkDescriptorSet,
            dset_q8_shared: VkDescriptorSet,
            dset_q14: VkDescriptorSet,
            dset_q14_zc: VkDescriptorSet,
            cb: VkCommandBuffer,
            fence: VkFence,
            slot_idx: usize,
        ) -> Result<Self, String> {
            // Slot 0 starts sized for MiniCPM5 (T=1024, H=16, H_kv=2, n_kv=8192);
            // Slot 1 starts compact (grows on demand for DualPipe uB or independent 2-slot calls).
            let init_t = if slot_idx == 0 { 1024 } else { 512 };
            let init_kv = if slot_idx == 0 { 8192 } else { 1024 };
            let buf_q = VkBuf::new(
                f,
                dev,
                mem_idx,
                (init_t * 16 * VK_ATTN_HD * 4) as VkDeviceSize,
            )?;
            let buf_q14 = VkBuf::new(f, dev, mem_idx, 4096)?;
            let buf_gate = VkBuf::new(
                f,
                dev,
                mem_idx,
                (init_t * 16 * VK_ATTN_HD * 4) as VkDeviceSize,
            )?;
            let buf_k = VkBuf::new(
                f,
                dev,
                mem_idx,
                (2 * init_kv * VK_ATTN_HD * 2) as VkDeviceSize,
            )?;
            let buf_ks = VkBuf::new(
                f,
                dev,
                mem_idx,
                (2 * init_kv * Q8_0_NBLK * 2) as VkDeviceSize,
            )?;
            let buf_v = VkBuf::new(
                f,
                dev,
                mem_idx,
                (2 * init_kv * VK_ATTN_HD * 2) as VkDeviceSize,
            )?;
            let buf_vs = VkBuf::new(
                f,
                dev,
                mem_idx,
                (2 * init_kv * Q8_0_NBLK * 2) as VkDeviceSize,
            )?;
            let buf_out = VkBuf::new(
                f,
                dev,
                mem_idx,
                (init_t * 16 * VK_ATTN_HD * 4) as VkDeviceSize,
            )?;
            Ok(Self {
                buf_q,
                buf_q14,
                buf_gate,
                buf_k,
                buf_ks,
                buf_v,
                buf_vs,
                buf_out,
                dset_f16,
                dset_f16_zc,
                dset_q8,
                dset_q8_dp4a,
                dset_q8_zc,
                dset_f16_shared,
                dset_q8_shared,
                dset_q14,
                dset_q14_zc,
                cb,
                fence,
                in_flight: false,
                last_kv_stride: 0,
                mt_pc: PushConstants {
                    t: 0,
                    h: 0,
                    n_kv: 0,
                    pos0: 0,
                    scale: 0.0,
                    pad0: 0,
                    pad1: 0,
                    pad2: 1,
                },
                mt_is_q8: false,
                mt_tile: GqaTileKind::Gqa8,
                mt_kvh_start: 0,
                mt_kvh_count: 0,
                mt_kvh_cap: 0,
                mt_shared_kvh_staged: 0,
                mt_shared_kv: false,
                mt_use_zc_dset: false,
                mt_zc_q: false,
                mt_zc_k: false,
                mt_zc_v: false,
                mt_zc_out: false,
                mt_zc_gate: false,
                mt_zc_bufs: Vec::new(),
                mt_persist_q8_key: None,
                mt_persist_kv_begin: 0,
                mt_persist_kv_end: 0,
                mt_n_grp: 0,
                mt_grid_y: 0,
                mt_grid_z: 1,
                verify_n_splits: 0,
                verify_t: 0,
                verify_h: 0,
                verify_h_kv: 0,
                verify_pos0: 0,
                verify_scale: 0.0,
                verify_is_q8: false,
            })
        }

        unsafe fn destroy_bufs(&self, f: &VkFns, dev: VkDevice) {
            self.buf_out.destroy(f, dev);
            self.buf_vs.destroy(f, dev);
            self.buf_v.destroy(f, dev);
            self.buf_ks.destroy(f, dev);
            self.buf_k.destroy(f, dev);
            self.buf_gate.destroy(f, dev);
            self.buf_q14.destroy(f, dev);
            self.buf_q.destroy(f, dev);
        }
    }

    /// Persistent per-layer append-only split-Q8 KV device staging (`K_q`/`K_s`/`V_q`/`V_s`).
    /// Eliminates O(ctx) per-layer re-splitting across multi-chunk prefills and multi-turn chats.
    struct PersistQ8Layer {
        buf_k: VkBuf,
        buf_ks: VkBuf,
        buf_v: VkBuf,
        buf_vs: VkBuf,
        h_kv: usize,
        kv_stride: usize,
        valid_pos: usize,
        v8_base_addr: usize,
        kv_gen: u64,
        alloc_bytes: usize,
    }

    impl PersistQ8Layer {
        unsafe fn destroy(&self, f: &VkFns, dev: VkDevice) {
            self.buf_vs.destroy(f, dev);
            self.buf_v.destroy(f, dev);
            self.buf_ks.destroy(f, dev);
            self.buf_k.destroy(f, dev);
        }
    }

    /// Adreno Vulkan 1.2/1.3 Dense Causal GQA FlashAttention-2 engine (`D=128`, F16 & Q8_0 KV,
    /// 2-slot async ping-pong, fused `attn_gate * sigmoid` epilogue).
    pub struct VkGqaAttn {
        f: VkFns,
        inst: VkInstance,
        dev: VkDevice,
        queue: VkQueue,
        mem_idx: u32,
        slots: [VkAttnSlot; 2],
        shader_f16: VkShaderModule,
        dsl_f16: VkDescriptorSetLayout,
        pl_f16: VkPipelineLayout,
        pipe_f16: VkPipeline,
        shader_f16_gqa6: VkShaderModule,
        pipe_f16_gqa6: VkPipeline,
        shader_f16_gqa16: VkShaderModule,
        pipe_f16_gqa16: VkPipeline,
        mixed_gqa16: bool,
        shader_verify_f16: VkShaderModule,
        pipe_verify_f16: VkPipeline,
        shader_q14_quant: VkShaderModule,
        dsl_q14: VkDescriptorSetLayout,
        pl_q14: VkPipelineLayout,
        pipe_q14_quant: VkPipeline,
        shader_q8: VkShaderModule,
        dsl_q8: VkDescriptorSetLayout,
        pl_q8: VkPipelineLayout,
        pipe_q8: VkPipeline,
        shader_q8_gqa6: VkShaderModule,
        pipe_q8_gqa6: VkPipeline,
        shader_verify_q8: VkShaderModule,
        pipe_verify_q8: VkPipeline,
        packed_verify: Option<(VkShaderModule, VkPipeline)>,
        dpool: VkDescriptorPool,
        cpool: VkCommandPool,
        use_q8_dp4a: bool,
        #[cfg(test)]
        vendor_id: Option<u32>,
        ext_mem_host: Option<ExtMemHost>,
        zerocopy_enabled: bool,
        kv_host_cache: HashMap<(usize, usize), VkHostBuf>,
        /// Cached zero-copy host imports for persistent `Pf` scratch buffers (`qf`, `o`, `gate`)
        /// reused across all layers of a prefill pass (evicted cleanly on `Pf`/`Engine` drop).
        scratch_host_cache: HashMap<(usize, usize), VkHostBuf>,
        /// Persistent append-only split-Q8 KV staging buffers keyed by `kcache8` layer base ptr.
        persist_q8_layers: HashMap<usize, PersistQ8Layer>,
        persist_q8_bytes: usize,
    }

    const MAX_KV_HOST_CACHE: usize = 256;
    const MAX_SCRATCH_HOST_CACHE: usize = 64;
    /// Strict RAM ceiling for persistent split-Q8 KV staging under `MemorySwapMax=0`.
    const MAX_PERSIST_Q8_KV_BYTES: usize = 512 << 20;

    /// Returns true if a host-import cache of length `current` lacks room for `needed` additional
    /// entries without exceeding `cap` and must therefore be evicted *before* acquiring any handles
    /// for the upcoming dispatch.
    #[inline]
    pub(crate) const fn host_import_needs_eviction(
        current: usize,
        needed: usize,
        cap: usize,
    ) -> bool {
        current.saturating_add(needed) > cap
    }

    // SAFETY: External callers hold `&mut VkGqaAttn` (or synchronize via the global `Mutex`).
    unsafe impl Send for VkGqaAttn {}

    const VK_TIMEOUT: i32 = 2;
    const VK_ERROR_DEVICE_LOST: i32 = -4;

    unsafe fn wait_for_dispatch(f: &VkFns, dev: VkDevice, fence: VkFence) -> i32 {
        let rc = (f.vkWaitForFences)(dev, 1, &fence, 1, 10_000_000_000);
        if rc == VK_TIMEOUT {
            eprintln!(
                "vk-attn: dispatch fence timed out, waiting for GPU before releasing resources"
            );
            (f.vkWaitForFences)(dev, 1, &fence, 1, u64::MAX)
        } else {
            rc
        }
    }

    impl Drop for VkGqaAttn {
        fn drop(&mut self) {
            unsafe {
                for s in &mut self.slots {
                    if s.in_flight {
                        let rc = wait_for_dispatch(&self.f, self.dev, s.fence);
                        if !matches!(rc, 0 | VK_ERROR_DEVICE_LOST) {
                            eprintln!(
                                "vk-attn: retaining resources after failed fence wait ({rc})"
                            );
                            return;
                        }
                        s.in_flight = false;
                    }
                }
                for s in &mut self.slots {
                    for hb in s.mt_zc_bufs.drain(..) {
                        hb.destroy(&self.f, self.dev);
                    }
                    (self.f.vkDestroyFence)(self.dev, s.fence, null());
                }
                for (_, hb) in self.kv_host_cache.drain() {
                    hb.destroy(&self.f, self.dev);
                }
                for (_, hb) in self.scratch_host_cache.drain() {
                    hb.destroy(&self.f, self.dev);
                }
                for (_, pl) in self.persist_q8_layers.drain() {
                    pl.destroy(&self.f, self.dev);
                }
                self.persist_q8_bytes = 0;
                (self.f.vkDestroyCommandPool)(self.dev, self.cpool, null());
                (self.f.vkDestroyDescriptorPool)(self.dev, self.dpool, null());
                if let Some((shader, pipe)) = self.packed_verify {
                    (self.f.vkDestroyPipeline)(self.dev, pipe, null());
                    (self.f.vkDestroyShaderModule)(self.dev, shader, null());
                }
                (self.f.vkDestroyPipeline)(self.dev, self.pipe_verify_q8, null());
                (self.f.vkDestroyShaderModule)(self.dev, self.shader_verify_q8, null());
                if self.pipe_q8_gqa6 != 0 {
                    (self.f.vkDestroyPipeline)(self.dev, self.pipe_q8_gqa6, null());
                }
                if self.shader_q8_gqa6 != 0 {
                    (self.f.vkDestroyShaderModule)(self.dev, self.shader_q8_gqa6, null());
                }
                (self.f.vkDestroyPipeline)(self.dev, self.pipe_q8, null());
                (self.f.vkDestroyPipelineLayout)(self.dev, self.pl_q8, null());
                (self.f.vkDestroyDescriptorSetLayout)(self.dev, self.dsl_q8, null());
                (self.f.vkDestroyShaderModule)(self.dev, self.shader_q8, null());
                (self.f.vkDestroyPipeline)(self.dev, self.pipe_q14_quant, null());
                (self.f.vkDestroyPipelineLayout)(self.dev, self.pl_q14, null());
                (self.f.vkDestroyDescriptorSetLayout)(self.dev, self.dsl_q14, null());
                (self.f.vkDestroyShaderModule)(self.dev, self.shader_q14_quant, null());
                (self.f.vkDestroyPipeline)(self.dev, self.pipe_verify_f16, null());
                (self.f.vkDestroyShaderModule)(self.dev, self.shader_verify_f16, null());
                (self.f.vkDestroyPipeline)(self.dev, self.pipe_f16_gqa16, null());
                (self.f.vkDestroyShaderModule)(self.dev, self.shader_f16_gqa16, null());
                (self.f.vkDestroyPipeline)(self.dev, self.pipe_f16_gqa6, null());
                (self.f.vkDestroyShaderModule)(self.dev, self.shader_f16_gqa6, null());
                (self.f.vkDestroyPipeline)(self.dev, self.pipe_f16, null());
                (self.f.vkDestroyPipelineLayout)(self.dev, self.pl_f16, null());
                (self.f.vkDestroyDescriptorSetLayout)(self.dev, self.dsl_f16, null());
                (self.f.vkDestroyShaderModule)(self.dev, self.shader_f16, null());
                for s in &self.slots {
                    s.destroy_bufs(&self.f, self.dev);
                }
                (self.f.vkDestroyDevice)(self.dev, null());
                (self.f.vkDestroyInstance)(self.inst, null());
                libc::dlclose(self.f.lib);
            }
        }
    }

    impl VkGqaAttn {
        pub fn open() -> Result<Box<Self>, String> {
            let mixed = std::env::var("OXE_VK_ATTN_F16").as_deref() == Ok("1");
            match unsafe { Self::init_device(mixed, false) } {
                Ok(eng) => Ok(Box::new(eng)),
                Err(err) if mixed => {
                    eprintln!("{err}, retrying vk-attn with FP32 reductions and products");
                    // A fresh device must independently pass the same one-key check.
                    unsafe { Self::init_device(false, false) }.map(Box::new)
                }
                Err(err) => Err(err),
            }
        }

        unsafe fn make_pipeline(
            f: &VkFns,
            dev: VkDevice,
            spv: &[u32],
            n_bindings: u32,
        ) -> Result<
            (
                VkShaderModule,
                VkDescriptorSetLayout,
                VkPipelineLayout,
                VkPipeline,
            ),
            String,
        > {
            let smci = VkShaderModuleCreateInfo {
                s_type: 16,
                p_next: null(),
                flags: 0,
                code_size: std::mem::size_of_val(spv),
                p_code: spv.as_ptr(),
            };
            let mut shader: VkShaderModule = 0;
            if (f.vkCreateShaderModule)(dev, &smci, null(), &mut shader) != 0 {
                return Err("vk-attn: vkCreateShaderModule failed".into());
            }
            let bindings: Vec<VkDescriptorSetLayoutBinding> = (0..n_bindings)
                .map(|i| VkDescriptorSetLayoutBinding {
                    binding: i,
                    descriptor_type: 7,
                    descriptor_count: 1,
                    stage_flags: 0x20,
                    p_immutable_samplers: null(),
                })
                .collect();
            let dslci = VkDescriptorSetLayoutCreateInfo {
                s_type: 32,
                p_next: null(),
                flags: 0,
                binding_count: n_bindings,
                p_bindings: bindings.as_ptr(),
            };
            let mut dsl: VkDescriptorSetLayout = 0;
            if (f.vkCreateDescriptorSetLayout)(dev, &dslci, null(), &mut dsl) != 0 {
                return Err("vk-attn: vkCreateDescriptorSetLayout failed".into());
            }
            let pcr = VkPushConstantRange {
                stage_flags: 0x20,
                offset: 0,
                size: std::mem::size_of::<PushConstants>() as u32,
            };
            let plci = VkPipelineLayoutCreateInfo {
                s_type: 30,
                p_next: null(),
                flags: 0,
                set_layout_count: 1,
                p_set_layouts: &dsl,
                push_constant_range_count: 1,
                p_push_constant_ranges: &pcr,
            };
            let mut pl: VkPipelineLayout = 0;
            if (f.vkCreatePipelineLayout)(dev, &plci, null(), &mut pl) != 0 {
                return Err("vk-attn: vkCreatePipelineLayout failed".into());
            }
            let entry = CString::new("main").unwrap();
            let cpci = VkComputePipelineCreateInfo {
                s_type: 29,
                p_next: null(),
                flags: 0,
                stage: VkPipelineShaderStageCreateInfo {
                    s_type: 18,
                    p_next: null(),
                    flags: 0,
                    stage: 0x20,
                    module: shader,
                    p_name: entry.as_ptr(),
                    p_spec: null(),
                },
                layout: pl,
                base_pipeline_handle: 0,
                base_pipeline_index: -1,
            };
            let mut pipe: VkPipeline = 0;
            if (f.vkCreateComputePipelines)(dev, 0, 1, &cpci, null(), &mut pipe) != 0 {
                return Err("vk-attn: vkCreateComputePipelines failed".into());
            }
            Ok((shader, dsl, pl, pipe))
        }

        unsafe fn make_pipeline_with_layout(
            f: &VkFns,
            dev: VkDevice,
            spv: &[u32],
            pl: VkPipelineLayout,
        ) -> Result<(VkShaderModule, VkPipeline), String> {
            let smci = VkShaderModuleCreateInfo {
                s_type: 16,
                p_next: null(),
                flags: 0,
                code_size: std::mem::size_of_val(spv),
                p_code: spv.as_ptr(),
            };
            let mut shader: VkShaderModule = 0;
            if (f.vkCreateShaderModule)(dev, &smci, null(), &mut shader) != 0 {
                return Err("vk-attn: vkCreateShaderModule (verify) failed".into());
            }
            let entry = CString::new("main").unwrap();
            let cpci = VkComputePipelineCreateInfo {
                s_type: 29,
                p_next: null(),
                flags: 0,
                stage: VkPipelineShaderStageCreateInfo {
                    s_type: 18,
                    p_next: null(),
                    flags: 0,
                    stage: 0x20,
                    module: shader,
                    p_name: entry.as_ptr(),
                    p_spec: null(),
                },
                layout: pl,
                base_pipeline_handle: 0,
                base_pipeline_index: -1,
            };
            let mut pipe: VkPipeline = 0;
            if (f.vkCreateComputePipelines)(dev, 0, 1, &cpci, null(), &mut pipe) != 0 {
                (f.vkDestroyShaderModule)(dev, shader, null());
                return Err("vk-attn: vkCreateComputePipelines (verify) failed".into());
            }
            Ok((shader, pipe))
        }

        #[expect(clippy::missing_transmute_annotations, clippy::needless_range_loop)]
        unsafe fn init_device(mixed: bool, storage_only: bool) -> Result<Self, String> {
            let f = VkFns::load()?;
            let app_name = CString::new("oxe-vk-attn").unwrap();
            let mut app = VkApplicationInfo {
                s_type: 0,
                p_next: null(),
                p_app_name: app_name.as_ptr(),
                app_ver: 1,
                p_eng_name: app_name.as_ptr(),
                eng_ver: 1,
                api_ver: (1u32 << 22) | (3u32 << 12),
            };
            let mut inst: VkInstance = null_mut();
            let mut vk13 = true;
            let ici = VkInstanceCreateInfo {
                s_type: 1,
                p_next: null(),
                flags: 0,
                p_app_info: &app,
                layer_cnt: 0,
                pp_layers: null(),
                ext_cnt: 0,
                pp_exts: null(),
            };
            if (f.vkCreateInstance)(&ici, null(), &mut inst) != 0 || inst.is_null() {
                vk13 = false;
                app.api_ver = (1u32 << 22) | (2u32 << 12);
                let ici12 = VkInstanceCreateInfo {
                    s_type: 1,
                    p_next: null(),
                    flags: 0,
                    p_app_info: &app,
                    layer_cnt: 0,
                    pp_layers: null(),
                    ext_cnt: 0,
                    pp_exts: null(),
                };
                if (f.vkCreateInstance)(&ici12, null(), &mut inst) != 0 || inst.is_null() {
                    libc::dlclose(f.lib);
                    return Err("vk-attn: vkCreateInstance failed".into());
                }
            }
            let mut ndev = 1u32;
            let mut pdev: VkPhysicalDevice = null_mut();
            let rc_enum = (f.vkEnumeratePhysicalDevices)(inst, &mut ndev, &mut pdev);
            if (rc_enum != 0 && rc_enum != 5) || ndev == 0 || pdev.is_null() {
                (f.vkDestroyInstance)(inst, null());
                libc::dlclose(f.lib);
                return Err("vk-attn: no Vulkan physical device".into());
            }
            // Each logical reduction spans 16 lanes. A shuffle across a subgroup
            // boundary is undefined, even when the ICD accepts the pipeline.
            let mut subgroup = VkPhysicalDeviceSubgroupProperties {
                s_type: 1000094000,
                p_next: null_mut(),
                size: 0,
                stages: 0,
                operations: 0,
                quad_all_stages: 0,
            };
            if let Some(query) = f.vkGetPhysicalDeviceProperties2 {
                let mut props = VkPhysicalDeviceProperties2 {
                    s_type: 1000059001,
                    p_next: std::ptr::addr_of_mut!(subgroup).cast(),
                    raw: [0; 1024],
                };
                query(pdev, &mut props);
            }
            if subgroup.size < 16 || subgroup.stages & 0x20 == 0 || subgroup.operations & 0x10 == 0
            {
                (f.vkDestroyInstance)(inst, null());
                libc::dlclose(f.lib);
                return Err(format!(
                    "vk-attn: need compute shuffles across 16 lanes (subgroup {})",
                    subgroup.size
                ));
            }
            let mut nqf = 8u32;
            let mut qfp = [VkQueueFamilyProperties::default(); 8];
            (f.vkGetPhysicalDeviceQueueFamilyProperties)(pdev, &mut nqf, qfp.as_mut_ptr());
            let qfi = (0..nqf.min(8) as usize)
                .find(|&i| (qfp[i].queue_flags & 2) != 0)
                .ok_or_else(|| {
                    (f.vkDestroyInstance)(inst, null());
                    libc::dlclose(f.lib);
                    "vk-attn: no compute queue family".to_string()
                })? as u32;

            let mut mp = VkPhysicalDeviceMemoryProperties {
                memory_type_count: 0,
                memory_types: [VkMemoryType::default(); 32],
                memory_heap_count: 0,
                memory_heaps: [VkMemoryHeap::default(); 16],
            };
            (f.vkGetPhysicalDeviceMemoryProperties)(pdev, &mut mp);
            let mem_idx = (0..mp.memory_type_count.min(32) as usize)
                .find(|&i| (mp.memory_types[i].property_flags & 0xf) == 0xf)
                .or_else(|| {
                    (0..mp.memory_type_count.min(32) as usize)
                        .find(|&i| (mp.memory_types[i].property_flags & 0x7) == 0x7)
                })
                .or_else(|| {
                    (0..mp.memory_type_count.min(32) as usize)
                        .find(|&i| (mp.memory_types[i].property_flags & 0x6) == 0x6)
                })
                .ok_or_else(|| {
                    (f.vkDestroyInstance)(inst, null());
                    libc::dlclose(f.lib);
                    "vk-attn: no host-visible coherent memory type".to_string()
                })? as u32;

            let prio = 1.0f32;
            let dqci = VkDeviceQueueCreateInfo {
                s_type: 2,
                p_next: null(),
                flags: 0,
                queue_family_index: qfi,
                queue_count: 1,
                p_queue_priorities: &prio,
            };
            // Query hardware native mixed 4x8 DP4A (`dp4acc.mixed.low`) support (Vulkan 1.3 core).
            let mut use_q8_dp4a = false;
            #[cfg(test)]
            let mut vendor_id = None;
            if vk13 {
                if let (Some(get_f2), Some(get_p2)) = (
                    f.vkGetPhysicalDeviceFeatures2,
                    f.vkGetPhysicalDeviceProperties2,
                ) {
                    let mut idp_f = VkPhysicalDeviceShaderIntegerDotProductFeatures {
                        s_type: 1000280000,
                        p_next: null_mut(),
                        shader_integer_dot_product: 0,
                    };
                    let mut f2 = VkPhysicalDeviceFeatures2 {
                        s_type: 1000059000,
                        p_next: (&mut idp_f
                            as *mut VkPhysicalDeviceShaderIntegerDotProductFeatures)
                            .cast(),
                        raw: [0u32; 55],
                    };
                    get_f2(pdev, &mut f2);

                    let mut idp_p = VkPhysicalDeviceShaderIntegerDotProductProperties {
                        s_type: 1000280001,
                        p_next: null_mut(),
                        flags: [0u32; 32],
                    };
                    let mut p2 = VkPhysicalDeviceProperties2 {
                        s_type: 1000059001,
                        p_next: (&mut idp_p
                            as *mut VkPhysicalDeviceShaderIntegerDotProductProperties)
                            .cast(),
                        raw: [0u8; 1024],
                    };
                    get_p2(pdev, &mut p2);
                    #[cfg(test)]
                    {
                        // VkPhysicalDeviceProperties begins with apiVersion, driverVersion, vendorID.
                        vendor_id = Some(u32::from_ne_bytes(p2.raw[8..12].try_into().unwrap()));
                    }
                    // flags[5] = integerDotProduct4x8BitPackedMixedSignednessAccelerated
                    // flags[20] = integerDotProductAccumulatingSaturating4x8BitPackedMixedSignednessAccelerated
                    if idp_f.shader_integer_dot_product != 0
                        && (idp_p.flags[5] != 0 || idp_p.flags[20] != 0)
                    {
                        use_q8_dp4a = true;
                    }
                }
            }

            // VK_KHR_shader_float16_int8 is core in Vulkan 1.2. The original
            // FP32 kernels also use half variables in Workgroup storage.
            let mut half = VkPhysicalDeviceFloat16Int8Features {
                s_type: 1000082000,
                p_next: null(),
                shader_float16: 0,
                shader_int8: 0,
            };
            if let Some(query) = f.vkGetPhysicalDeviceFeatures2 {
                let mut features = VkPhysicalDeviceFeatures2 {
                    s_type: 1000059000,
                    p_next: std::ptr::addr_of_mut!(half).cast(),
                    raw: [0; 55],
                };
                query(pdev, &mut features);
            }
            let has_half = half.shader_float16 != 0 && !storage_only;
            use_q8_dp4a &= has_half;
            let idp_enable = VkPhysicalDeviceShaderIntegerDotProductFeatures {
                s_type: 1000280000,
                p_next: null_mut(),
                shader_integer_dot_product: 1,
            };
            let f16i8 = VkPhysicalDeviceFloat16Int8Features {
                s_type: 1000082000,
                p_next: if use_q8_dp4a {
                    (&idp_enable as *const VkPhysicalDeviceShaderIntegerDotProductFeatures).cast()
                } else {
                    null()
                },
                shader_float16: u32::from(has_half),
                shader_int8: 0,
            };
            let f16s = VkPhysicalDevice16BitStorageFeatures {
                s_type: 1000083000,
                p_next: (&f16i8 as *const VkPhysicalDeviceFloat16Int8Features).cast(),
                storage_buffer_16bit: 1,
                uniform_and_storage_16bit: 0,
                storage_push_constant_16: 0,
                storage_input_output_16: 0,
            };
            // Probe `VK_EXT_external_memory_host` support when `OXE_VK_ZEROCOPY` is enabled.
            // Mesa Turnip 26.3.1 does not expose this extension (falls back cleanly to coherent
            // cached staging buffers); ICDs that advertise it get zero-copy host pointer import.
            let zerocopy_enabled = zerocopy_enabled_from_env();
            let mut host_mem_min_align: usize = 0;
            if zerocopy_enabled {
                if let (Some(enum_ext), Some(get_p2), Some(_)) = (
                    f.vkEnumerateDeviceExtensionProperties,
                    f.vkGetPhysicalDeviceProperties2,
                    f.vkGetDeviceProcAddr,
                ) {
                    let mut n_ext = 0u32;
                    if enum_ext(pdev, null(), &mut n_ext, null_mut()) == 0 && n_ext > 0 {
                        let mut exts = vec![
                            VkExtensionProperties {
                                extension_name: [0; 256],
                                spec_version: 0,
                            };
                            n_ext as usize
                        ];
                        if enum_ext(pdev, null(), &mut n_ext, exts.as_mut_ptr()) == 0 {
                            let has_ext = exts[..n_ext as usize].iter().any(|e| {
                                CStr::from_ptr(e.extension_name.as_ptr())
                                    .to_str()
                                    .map(|s| s == VK_EXT_EXTERNAL_MEMORY_HOST_NAME)
                                    .unwrap_or(false)
                            });
                            if has_ext {
                                let mut emhp = VkPhysicalDeviceExternalMemoryHostPropertiesEXT {
                                    s_type:
                                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT,
                                    p_next: null_mut(),
                                    min_imported_host_pointer_alignment: 0,
                                };
                                let mut p2 = VkPhysicalDeviceProperties2 {
                                    s_type: 1000059001,
                                    p_next: (&mut emhp
                                        as *mut VkPhysicalDeviceExternalMemoryHostPropertiesEXT)
                                        .cast(),
                                    raw: [0u8; 1024],
                                };
                                get_p2(pdev, &mut p2);
                                let align = emhp.min_imported_host_pointer_alignment as usize;
                                if align > 0 && align.is_power_of_two() {
                                    host_mem_min_align = align;
                                }
                            }
                        }
                    }
                }
            }
            let ext_host_cstr = CString::new(VK_EXT_EXTERNAL_MEMORY_HOST_NAME).unwrap();
            let ext_ptrs = [ext_host_cstr.as_ptr()];
            let mut ext_host_active = host_mem_min_align > 0;
            let dci = VkDeviceCreateInfo {
                s_type: 3,
                p_next: (&f16s as *const VkPhysicalDevice16BitStorageFeatures).cast(),
                flags: 0,
                queue_create_info_count: 1,
                p_queue_create_infos: &dqci,
                layer_cnt: 0,
                pp_layers: null(),
                ext_cnt: if ext_host_active { 1 } else { 0 },
                pp_exts: if ext_host_active {
                    ext_ptrs.as_ptr()
                } else {
                    null()
                },
                p_enabled_features: null(),
            };
            let mut dev: VkDevice = null_mut();
            if (f.vkCreateDevice)(pdev, &dci, null(), &mut dev) != 0 || dev.is_null() {
                if ext_host_active {
                    ext_host_active = false;
                    let dci_fb = VkDeviceCreateInfo {
                        ext_cnt: 0,
                        pp_exts: null(),
                        ..dci
                    };
                    if (f.vkCreateDevice)(pdev, &dci_fb, null(), &mut dev) != 0 || dev.is_null() {
                        (f.vkDestroyInstance)(inst, null());
                        libc::dlclose(f.lib);
                        return Err("vk-attn: vkCreateDevice failed".into());
                    }
                } else {
                    (f.vkDestroyInstance)(inst, null());
                    libc::dlclose(f.lib);
                    return Err("vk-attn: vkCreateDevice failed".into());
                }
            }
            let ext_mem_host = if ext_host_active {
                f.vkGetDeviceProcAddr.and_then(|get_pa| {
                    let sym_name = CString::new("vkGetMemoryHostPointerPropertiesEXT").unwrap();
                    let p = get_pa(dev, sym_name.as_ptr());
                    if p.is_null() {
                        None
                    } else {
                        let mut mem_type_flags = [0u32; 32];
                        for (dst, mt) in mem_type_flags.iter_mut().zip(mp.memory_types.iter()) {
                            *dst = mt.property_flags;
                        }
                        Some(ExtMemHost {
                            min_align: host_mem_min_align,
                            get_host_ptr_props: std::mem::transmute(p),
                            mem_type_count: mp.memory_type_count,
                            mem_type_flags,
                        })
                    }
                })
            } else {
                None
            };
            let mut queue: VkQueue = null_mut();
            (f.vkGetDeviceQueue)(dev, qfi, 0, &mut queue);

            // Decode the checked-in little-endian modules into aligned words.
            fn words(bytes: &[u8]) -> Vec<u32> {
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(u32::from_le_bytes)
                    .collect()
            }
            let (shader_f16, dsl_f16, pl_f16, pipe_f16) = if has_half {
                Self::make_pipeline(&f, dev, VK_ATTN_F16_SPV, 5)?
            } else {
                Self::make_pipeline(&f, dev, &words(include_bytes!("../shaders/gqa8.spv")), 5)?
            };
            let make = |spv: &[u32]| Self::make_pipeline_with_layout(&f, dev, spv, pl_f16);
            let (shader_f16_gqa6, pipe_f16_gqa6) = if has_half {
                make(VK_ATTN_F16_GQA6_SPV)?
            } else {
                make(&words(include_bytes!("../shaders/gqa6.spv")))?
            };
            let mixed_pipe = if has_half && mixed {
                make(&words(include_bytes!("../shaders/gqa16_half.spv"))).ok()
            } else {
                None
            };
            let (shader_f16_gqa16, pipe_f16_gqa16) = if let Some(pair) = mixed_pipe {
                pair
            } else if has_half {
                make(VK_ATTN_F16_GQA16_SPV)?
            } else {
                make(&words(include_bytes!("../shaders/gqa16.spv")))?
            };
            let (shader_verify_f16, pipe_verify_f16) = if has_half {
                make(VK_ATTN_VERIFY_F16_SPV)?
            } else {
                (0, 0)
            };
            let (shader_q14_quant, dsl_q14, pl_q14, pipe_q14_quant) =
                Self::make_pipeline(&f, dev, VK_ATTN_Q8_Q14_QUANT_SPV, 2)?;
            let q8_spv = if use_q8_dp4a {
                VK_ATTN_Q8_DP4A_SPV
            } else {
                VK_ATTN_Q8_FB_SPV
            };
            let (shader_q8, dsl_q8, pl_q8, pipe_q8) = Self::make_pipeline(&f, dev, q8_spv, 7)?;
            let (shader_q8_gqa6, pipe_q8_gqa6) = if use_q8_dp4a {
                Self::make_pipeline_with_layout(&f, dev, VK_ATTN_Q8_DP4A_GQA6_SPV, pl_q8)?
            } else {
                (0, 0)
            };
            let (shader_verify_q8, pipe_verify_q8) =
                Self::make_pipeline_with_layout(&f, dev, VK_ATTN_VERIFY_Q8_SPV, pl_q8)?;

            // 2 slots x 9 sets = 18 sets (f16, f16_zc, q8, q8_dp4a, q8_zc, f16_shared, q8_shared, q14, q14_zc)
            // Descriptors: 6 * 5 (f16) + 8 * 7 (q8) + 4 * 2 (q14) = 94
            let dps = VkDescriptorPoolSize {
                ty: 7,
                descriptor_count: 94,
            };
            let dpci = VkDescriptorPoolCreateInfo {
                s_type: 33,
                p_next: null(),
                flags: 0,
                max_sets: 18,
                pool_size_count: 1,
                p_pool_sizes: &dps,
            };
            let mut dpool: VkDescriptorPool = 0;
            if (f.vkCreateDescriptorPool)(dev, &dpci, null(), &mut dpool) != 0 {
                return Err("vk-attn: vkCreateDescriptorPool failed".into());
            }
            let dsls = [
                dsl_f16, dsl_f16, dsl_q8, dsl_q8, dsl_q8, dsl_f16, dsl_q8, dsl_q14,
                dsl_q14, // slot 0
                dsl_f16, dsl_f16, dsl_q8, dsl_q8, dsl_q8, dsl_f16, dsl_q8, dsl_q14,
                dsl_q14, // slot 1
            ];
            let dsai = VkDescriptorSetAllocateInfo {
                s_type: 34,
                p_next: null(),
                descriptor_pool: dpool,
                descriptor_set_count: 18,
                p_set_layouts: dsls.as_ptr(),
            };
            let mut dsets = [0u64; 18];
            if (f.vkAllocateDescriptorSets)(dev, &dsai, dsets.as_mut_ptr()) != 0 {
                return Err("vk-attn: vkAllocateDescriptorSets failed".into());
            }

            let cpci = VkCommandPoolCreateInfo {
                s_type: 39,
                p_next: null(),
                flags: 2,
                queue_family_index: qfi,
            };
            let mut cpool: VkCommandPool = 0;
            if (f.vkCreateCommandPool)(dev, &cpci, null(), &mut cpool) != 0 {
                return Err("vk-attn: vkCreateCommandPool failed".into());
            }
            let cbai = VkCommandBufferAllocateInfo {
                s_type: 40,
                p_next: null(),
                command_pool: cpool,
                level: 0,
                command_buffer_count: 2,
            };
            let mut cbs: [VkCommandBuffer; 2] = [null_mut(), null_mut()];
            if (f.vkAllocateCommandBuffers)(dev, &cbai, cbs.as_mut_ptr()) != 0 {
                return Err("vk-attn: vkAllocateCommandBuffers failed".into());
            }
            let fci = VkFenceCreateInfo {
                s_type: 8,
                p_next: null(),
                flags: 0,
            };
            let mut fences = [0u64; 2];
            for fi in 0..2 {
                if (f.vkCreateFence)(dev, &fci, null(), &mut fences[fi]) != 0 {
                    return Err("vk-attn: vkCreateFence failed".into());
                }
            }

            let slot0 = VkAttnSlot::new(
                &f, dev, mem_idx, dsets[0], dsets[1], dsets[2], dsets[3], dsets[4], dsets[5],
                dsets[6], dsets[7], dsets[8], cbs[0], fences[0], 0,
            )?;
            let slot1 = VkAttnSlot::new(
                &f, dev, mem_idx, dsets[9], dsets[10], dsets[11], dsets[12], dsets[13], dsets[14],
                dsets[15], dsets[16], dsets[17], cbs[1], fences[1], 1,
            )?;

            let mut eng = Self {
                packed_verify: if ext_mem_host.is_some() || cfg!(test) {
                    Self::make_pipeline_with_layout(&f, dev, include!("vk_verify_kv8.in"), pl_q8)
                        .ok()
                } else {
                    None
                },
                f,
                inst,
                dev,
                queue,
                mem_idx,
                slots: [slot0, slot1],
                shader_f16,
                dsl_f16,
                pl_f16,
                pipe_f16,
                shader_f16_gqa6,
                pipe_f16_gqa6,
                shader_f16_gqa16,
                pipe_f16_gqa16,
                mixed_gqa16: mixed_pipe.is_some(),
                shader_verify_f16,
                pipe_verify_f16,
                shader_q14_quant,
                dsl_q14,
                pl_q14,
                pipe_q14_quant,
                shader_q8,
                dsl_q8,
                pl_q8,
                pipe_q8,
                shader_q8_gqa6,
                pipe_q8_gqa6,
                shader_verify_q8,
                pipe_verify_q8,

                dpool,
                cpool,
                use_q8_dp4a,
                #[cfg(test)]
                vendor_id,
                ext_mem_host,
                zerocopy_enabled,
                kv_host_cache: HashMap::new(),
                scratch_host_cache: HashMap::new(),
                persist_q8_layers: HashMap::new(),
                persist_q8_bytes: 0,
            };
            eng.update_slot_descriptors(0);
            eng.update_slot_descriptors(1);
            eng.update_shared_descriptors();
            // A device may accept the pipelines yet return corrupt attention.
            // With one visible key every head must return V exactly. Exercise
            // both KV heads and all channels before accepting the backend.
            let q = vec![0.25f32; 32 * VK_ATTN_HD];
            let k = [0x3800u16; 2 * VK_ATTN_HD];
            let v: Vec<_> = (0..2 * VK_ATTN_HD).map(|i| 0x3800 + i as u16).collect();
            let mut out = vec![f32::NAN; q.len()];
            eng.run_gqa_f16_vt(
                1,
                32,
                2,
                1,
                0,
                1.0,
                q.as_ptr(),
                k.as_ptr(),
                VK_ATTN_HD,
                v.as_ptr(),
                1,
                out.as_mut_ptr(),
            )?;
            if let Some((i, x, expected)) = out.iter().enumerate().find_map(|(i, &x)| {
                let d = i / (16 * VK_ATTN_HD) * VK_ATTN_HD + i % VK_ATTN_HD;
                let expected = oxn::tiles::half_to_f32(v[d]);
                (x != expected).then_some((i, x, expected))
            }) {
                let pipeline = if eng.mixed_gqa16 {
                    "mixed"
                } else if has_half {
                    "FP32"
                } else {
                    "storage-only"
                };
                return Err(format!(
                    "vk-attn: failed one-key GQA16 device check ({pipeline}) out[{i}]={x:?} expected={expected:?}"
                ));
            }
            Ok(eng)
        }

        /// True if the live Vulkan ICD enabled `VK_EXT_external_memory_host`.
        #[inline]
        pub fn has_external_memory_host(&self) -> bool {
            self.ext_mem_host.is_some()
        }

        /// True if `OXE_VK_ZEROCOPY` is enabled for this engine instance.
        #[inline]
        pub fn zerocopy_enabled(&self) -> bool {
            self.zerocopy_enabled
        }

        #[cfg(test)]
        pub(crate) fn set_zerocopy_enabled(&mut self, on: bool) {
            self.zerocopy_enabled = on;
        }

        unsafe fn update_f16_dset(
            &self,
            dst_set: VkDescriptorSet,
            bis: &[VkDescriptorBufferInfo; 5],
        ) {
            let wds_f16: [VkWriteDescriptorSet; 5] =
                std::array::from_fn(|i| VkWriteDescriptorSet {
                    s_type: 35,
                    p_next: null(),
                    dst_set,
                    dst_binding: i as u32,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: 7,
                    p_image_info: null(),
                    p_buffer_info: &bis[i],
                    p_texel_buffer_view: null(),
                });
            (self.f.vkUpdateDescriptorSets)(self.dev, 5, wds_f16.as_ptr(), 0, null());
        }

        unsafe fn update_q8_dset(
            &self,
            dst_set: VkDescriptorSet,
            bis: &[VkDescriptorBufferInfo; 7],
        ) {
            let wds_q8: [VkWriteDescriptorSet; 7] = std::array::from_fn(|i| VkWriteDescriptorSet {
                s_type: 35,
                p_next: null(),
                dst_set,
                dst_binding: i as u32,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: 7,
                p_image_info: null(),
                p_buffer_info: &bis[i],
                p_texel_buffer_view: null(),
            });
            (self.f.vkUpdateDescriptorSets)(self.dev, 7, wds_q8.as_ptr(), 0, null());
        }

        unsafe fn update_q14_dset(
            &self,
            dst_set: VkDescriptorSet,
            bis: &[VkDescriptorBufferInfo; 2],
        ) {
            let wds_q14: [VkWriteDescriptorSet; 2] =
                std::array::from_fn(|i| VkWriteDescriptorSet {
                    s_type: 35,
                    p_next: null(),
                    dst_set,
                    dst_binding: i as u32,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: 7,
                    p_image_info: null(),
                    p_buffer_info: &bis[i],
                    p_texel_buffer_view: null(),
                });
            (self.f.vkUpdateDescriptorSets)(self.dev, 2, wds_q14.as_ptr(), 0, null());
        }

        #[inline]
        fn buf_info(b: &VkBuf) -> VkDescriptorBufferInfo {
            VkDescriptorBufferInfo {
                buffer: b.buf,
                offset: 0,
                range: b.size,
            }
        }

        unsafe fn update_slot_descriptors(&self, slot: usize) {
            let s = &self.slots[slot];
            let bis_f16 = [
                Self::buf_info(&s.buf_q),
                Self::buf_info(&s.buf_k),
                Self::buf_info(&s.buf_v),
                Self::buf_info(&s.buf_out),
                Self::buf_info(&s.buf_gate),
            ];
            self.update_f16_dset(s.dset_f16, &bis_f16);

            let bis_q8 = [
                Self::buf_info(&s.buf_q),
                Self::buf_info(&s.buf_k),
                Self::buf_info(&s.buf_ks),
                Self::buf_info(&s.buf_v),
                Self::buf_info(&s.buf_vs),
                Self::buf_info(&s.buf_out),
                Self::buf_info(&s.buf_gate),
            ];
            self.update_q8_dset(s.dset_q8, &bis_q8);

            let bis_q8_dp4a = [
                Self::buf_info(&s.buf_q14),
                Self::buf_info(&s.buf_k),
                Self::buf_info(&s.buf_ks),
                Self::buf_info(&s.buf_v),
                Self::buf_info(&s.buf_vs),
                Self::buf_info(&s.buf_out),
                Self::buf_info(&s.buf_gate),
            ];
            self.update_q8_dset(s.dset_q8_dp4a, &bis_q8_dp4a);

            let bis_q14 = [Self::buf_info(&s.buf_q), Self::buf_info(&s.buf_q14)];
            self.update_q14_dset(s.dset_q14, &bis_q14);
        }

        /// Update `slot 1`'s shared-KV descriptor sets so `slot 1` reads `slot 0`'s KV bank
        /// while using `slot 1`'s own `buf_q`/`buf_q14`, `buf_gate`, and `buf_out` (for race-free
        /// DualPipe `uA` -> `uB` incremental KV overlap).
        unsafe fn update_shared_descriptors(&self) {
            let s0 = &self.slots[0];
            let s1 = &self.slots[1];
            let bis_f16 = [
                Self::buf_info(&s1.buf_q),
                Self::buf_info(&s0.buf_k),
                Self::buf_info(&s0.buf_v),
                Self::buf_info(&s1.buf_out),
                Self::buf_info(&s1.buf_gate),
            ];
            self.update_f16_dset(s1.dset_f16_shared, &bis_f16);

            let q_shared_buf = if self.use_q8_dp4a {
                &s1.buf_q14
            } else {
                &s1.buf_q
            };
            let bis_q8 = [
                Self::buf_info(q_shared_buf),
                Self::buf_info(&s0.buf_k),
                Self::buf_info(&s0.buf_ks),
                Self::buf_info(&s0.buf_v),
                Self::buf_info(&s0.buf_vs),
                Self::buf_info(&s1.buf_out),
                Self::buf_info(&s1.buf_gate),
            ];
            self.update_q8_dset(s1.dset_q8_shared, &bis_q8);
        }

        #[allow(clippy::too_many_arguments)]
        unsafe fn ensure_slot_capacity(
            &mut self,
            slot: usize,
            t: usize,
            h_pad: usize,
            h_kv: usize,
            n_kv_stride: usize,
            need_kv: bool,
            need_q14: bool,
        ) -> Result<(), String> {
            if self.slots[slot].in_flight {
                self.wait_slot(slot)?;
            }
            if slot == 0 && need_kv && self.slots[1].in_flight && self.slots[1].mt_shared_kv {
                self.wait_slot(1)?;
            }
            let n_kv_pad = (n_kv_stride + 63) & !63;
            let q_need = (t * h_pad * VK_ATTN_HD * 4) as VkDeviceSize;
            let q14_need = (t * h_pad * Q8_0_NBLK * 5 * 16) as VkDeviceSize;
            let kv_need = (h_kv * n_kv_pad * VK_ATTN_HD * 2) as VkDeviceSize;
            let ks_need = (h_kv * n_kv_pad * Q8_0_NBLK * 2) as VkDeviceSize;
            let mut changed = false;
            macro_rules! grow {
                ($field:ident, $need:expr) => {
                    if self.slots[slot].$field.size < $need {
                        let new_sz = ($need * 3 / 2).max(4096);
                        let nb = VkBuf::new(&self.f, self.dev, self.mem_idx, new_sz)?;
                        self.slots[slot].$field.destroy(&self.f, self.dev);
                        self.slots[slot].$field = nb;
                        changed = true;
                    }
                };
            }
            grow!(buf_q, q_need);
            if need_q14 {
                grow!(buf_q14, q14_need);
            }
            grow!(buf_out, q_need);
            grow!(buf_gate, q_need);
            if need_kv {
                grow!(buf_k, kv_need);
                grow!(buf_v, kv_need);
                grow!(buf_ks, ks_need);
                grow!(buf_vs, ks_need);
            }
            if changed {
                self.update_slot_descriptors(slot);
                self.update_shared_descriptors();
            }
            Ok(())
        }

        /// Non-blocking compute dispatch on `slot` (0 or 1). Caller must later call `wait_slot(slot)`
        /// before reading `slots[slot].buf_out` or reusing `slot`.
        #[expect(clippy::too_many_arguments)]
        unsafe fn submit_slot(
            &mut self,
            slot: usize,
            pipe: VkPipeline,
            pl: VkPipelineLayout,
            dset: VkDescriptorSet,
            pc: &PushConstants,
            n_grp: u32,
            grid_y: u32,
        ) -> Result<(), String> {
            self.submit_slot_3d(slot, pipe, pl, dset, pc, n_grp, grid_y, 1)
        }

        #[allow(clippy::too_many_arguments)]
        unsafe fn submit_slot_3d(
            &mut self,
            slot: usize,
            pipe: VkPipeline,
            pl: VkPipelineLayout,
            dset: VkDescriptorSet,
            pc: &PushConstants,
            grid_x: u32,
            grid_y: u32,
            grid_z: u32,
        ) -> Result<(), String> {
            if self.slots[slot].in_flight {
                self.wait_slot(slot)?;
            }
            let cb = self.slots[slot].cb;
            let fence = self.slots[slot].fence;
            let bi = VkCommandBufferBeginInfo {
                s_type: 42,
                p_next: null(),
                flags: 1,
                p_inheritance: null(),
            };
            if (self.f.vkResetFences)(self.dev, 1, &fence) != 0 {
                return Err("vk-attn: vkResetFences failed".into());
            }
            if (self.f.vkBeginCommandBuffer)(cb, &bi) != 0 {
                return Err("vk-attn: vkBeginCommandBuffer failed".into());
            }
            (self.f.vkCmdBindPipeline)(cb, 1, pipe);
            (self.f.vkCmdBindDescriptorSets)(cb, 1, pl, 0, 1, &dset, 0, null());
            (self.f.vkCmdPushConstants)(
                cb,
                pl,
                0x20,
                0,
                std::mem::size_of::<PushConstants>() as u32,
                (pc as *const PushConstants).cast(),
            );
            (self.f.vkCmdDispatch)(cb, grid_x, grid_y, grid_z);
            if (self.f.vkEndCommandBuffer)(cb) != 0 {
                return Err("vk-attn: vkEndCommandBuffer failed".into());
            }
            let si = VkSubmitInfo {
                s_type: 4,
                p_next: null(),
                wait_sem_cnt: 0,
                p_wait_sems: null(),
                p_wait_dst_stage: null(),
                cmd_buf_cnt: 1,
                p_cmd_bufs: &cb,
                sig_sem_cnt: 0,
                p_sig_sems: null(),
            };
            if (self.f.vkQueueSubmit)(self.queue, 1, &si, fence) != 0 {
                return Err("vk-attn: vkQueueSubmit failed".into());
            }
            self.slots[slot].in_flight = true;
            Ok(())
        }

        /// Non-blocking 2-pass Wave 3 Q8 DP4A compute dispatch on `slot`: records
        /// `VK_ATTN_Q8_Q14_QUANT_SPV` -> `vkCmdPipelineBarrier(SHADER_WRITE -> SHADER_READ)` ->
        /// `pipe` (`pipe_q8_gqa6` or `pipe_q8`) in a single command buffer and queue submit.
        #[allow(clippy::too_many_arguments)]
        unsafe fn submit_slot_q8_2pass(
            &mut self,
            slot: usize,
            dset_q14: VkDescriptorSet,
            attn_pipe: VkPipeline,
            dset_attn: VkDescriptorSet,
            pc: &PushConstants,
            n_grp: u32,
            grid_y: u32,
        ) -> Result<(), String> {
            if self.slots[slot].in_flight {
                self.wait_slot(slot)?;
            }
            let cb = self.slots[slot].cb;
            let fence = self.slots[slot].fence;
            let bi = VkCommandBufferBeginInfo {
                s_type: 42,
                p_next: null(),
                flags: 1,
                p_inheritance: null(),
            };
            if (self.f.vkResetFences)(self.dev, 1, &fence) != 0 {
                return Err("vk-attn: vkResetFences failed".into());
            }
            if (self.f.vkBeginCommandBuffer)(cb, &bi) != 0 {
                return Err("vk-attn: vkBeginCommandBuffer failed".into());
            }
            let q_gx = pc.t.div_ceil(16);
            (self.f.vkCmdBindPipeline)(cb, 1, self.pipe_q14_quant);
            (self.f.vkCmdBindDescriptorSets)(cb, 1, self.pl_q14, 0, 1, &dset_q14, 0, null());
            (self.f.vkCmdPushConstants)(
                cb,
                self.pl_q14,
                0x20,
                0,
                std::mem::size_of::<PushConstants>() as u32,
                (pc as *const PushConstants).cast(),
            );
            (self.f.vkCmdDispatch)(cb, q_gx, pc.h, 1);

            let mb = VkMemoryBarrier {
                s_type: 46,
                p_next: null(),
                src_access_mask: 0x40, // VK_ACCESS_SHADER_WRITE_BIT
                dst_access_mask: 0x20, // VK_ACCESS_SHADER_READ_BIT
            };
            (self.f.vkCmdPipelineBarrier)(
                cb,
                0x800, // VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                0x800, // VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                0,
                1,
                &mb,
                0,
                null(),
                0,
                null(),
            );

            (self.f.vkCmdBindPipeline)(cb, 1, attn_pipe);
            (self.f.vkCmdBindDescriptorSets)(cb, 1, self.pl_q8, 0, 1, &dset_attn, 0, null());
            (self.f.vkCmdPushConstants)(
                cb,
                self.pl_q8,
                0x20,
                0,
                std::mem::size_of::<PushConstants>() as u32,
                (pc as *const PushConstants).cast(),
            );
            (self.f.vkCmdDispatch)(cb, n_grp, grid_y, 1);
            if (self.f.vkEndCommandBuffer)(cb) != 0 {
                return Err("vk-attn: vkEndCommandBuffer failed".into());
            }
            let si = VkSubmitInfo {
                s_type: 4,
                p_next: null(),
                wait_sem_cnt: 0,
                p_wait_sems: null(),
                p_wait_dst_stage: null(),
                cmd_buf_cnt: 1,
                p_cmd_bufs: &cb,
                sig_sem_cnt: 0,
                p_sig_sems: null(),
            };
            if (self.f.vkQueueSubmit)(self.queue, 1, &si, fence) != 0 {
                return Err("vk-attn: vkQueueSubmit failed".into());
            }
            self.slots[slot].in_flight = true;
            Ok(())
        }

        /// Wait for an in-flight dispatch on `slot` (0 or 1) to complete and release any transient
        /// per-slot zero-copy host imports (`qf`/`o`/`gate`). Cached KV cache imports remain valid.
        unsafe fn wait_slot(&mut self, slot: usize) -> Result<(), String> {
            if !self.slots[slot].in_flight {
                return Ok(());
            }
            let fence = self.slots[slot].fence;
            let rc = wait_for_dispatch(&self.f, self.dev, fence);
            if !matches!(rc, 0 | VK_ERROR_DEVICE_LOST) {
                return Err(format!("vk-attn: vkWaitForFences failed ({rc})"));
            }
            self.slots[slot].in_flight = false;
            self.destroy_slot_zc_bufs(slot);
            if rc != 0 {
                return Err(format!("vk-attn: vkWaitForFences failed ({rc})"));
            }
            Ok(())
        }

        #[inline]
        unsafe fn destroy_slot_zc_bufs(&mut self, slot: usize) {
            for hb in self.slots[slot].mt_zc_bufs.drain(..) {
                hb.destroy(&self.f, self.dev);
            }
        }

        /// Destroy all cached zero-copy `kcache`/`vcache`/`qf`/`o`/`gate` imports and persistent
        /// split-Q8 KV entries whose host pointer falls within `[start_addr, end_addr)`.
        ///
        /// # Safety
        /// Complete all submissions using the affected host mappings before eviction.
        pub unsafe fn evict_host_range(&mut self, start_addr: usize, end_addr: usize) {
            if start_addr >= end_addr {
                return;
            }
            let overlaps = |addr: usize, len: usize| -> bool {
                let end = addr.saturating_add(len);
                addr < end_addr && end > start_addr
            };
            let hit_kv = self.kv_host_cache.keys().any(|&(a, l)| overlaps(a, l));
            let hit_sc = self.scratch_host_cache.keys().any(|&(a, l)| overlaps(a, l));
            let hit_q8 = self.persist_q8_layers.iter().any(|(&k8, pl)| {
                (k8 >= start_addr && k8 < end_addr)
                    || (pl.v8_base_addr >= start_addr && pl.v8_base_addr < end_addr)
            });
            if !hit_kv && !hit_sc && !hit_q8 {
                return;
            }
            let _ = self.wait_slot(0);
            let _ = self.wait_slot(1);
            if hit_kv {
                let keys: Vec<(usize, usize)> = self
                    .kv_host_cache
                    .keys()
                    .copied()
                    .filter(|&(a, l)| overlaps(a, l))
                    .collect();
                for k in keys {
                    if let Some(hb) = self.kv_host_cache.remove(&k) {
                        hb.destroy(&self.f, self.dev);
                    }
                }
            }
            if hit_sc {
                let keys: Vec<(usize, usize)> = self
                    .scratch_host_cache
                    .keys()
                    .copied()
                    .filter(|&(a, l)| overlaps(a, l))
                    .collect();
                for k in keys {
                    if let Some(hb) = self.scratch_host_cache.remove(&k) {
                        hb.destroy(&self.f, self.dev);
                    }
                }
            }
            if hit_q8 {
                let keys: Vec<usize> = self
                    .persist_q8_layers
                    .iter()
                    .filter(|(&k8, pl)| {
                        (k8 >= start_addr && k8 < end_addr)
                            || (pl.v8_base_addr >= start_addr && pl.v8_base_addr < end_addr)
                    })
                    .map(|(&k8, _)| k8)
                    .collect();
                for k in keys {
                    if let Some(pl) = self.persist_q8_layers.remove(&k) {
                        self.persist_q8_bytes =
                            self.persist_q8_bytes.saturating_sub(pl.alloc_bytes);
                        pl.destroy(&self.f, self.dev);
                    }
                }
                for s in &mut self.slots {
                    if s.mt_persist_q8_key
                        .is_some_and(|k| !self.persist_q8_layers.contains_key(&k))
                    {
                        s.mt_persist_q8_key = None;
                    }
                }
            }
        }

        /// Evict `scratch_host_cache` and/or `kv_host_cache` *before* a dispatch acquires any
        /// zero-copy buffer handles so importing a second or third buffer for the same dispatch
        /// (e.g. `Out`/`Gate` after `Q`, or `V` after `K`) can never drain and destroy a handle
        /// already captured for this dispatch.
        unsafe fn ensure_host_import_cache_headroom(
            &mut self,
            scratch_needed: usize,
            kv_needed: usize,
        ) {
            if !self.zerocopy_enabled || self.ext_mem_host.is_none() {
                return;
            }
            let evict_scratch = scratch_needed > 0
                && host_import_needs_eviction(
                    self.scratch_host_cache.len(),
                    scratch_needed,
                    MAX_SCRATCH_HOST_CACHE,
                );
            let evict_kv = kv_needed > 0
                && host_import_needs_eviction(
                    self.kv_host_cache.len(),
                    kv_needed,
                    MAX_KV_HOST_CACHE,
                );
            if !evict_scratch && !evict_kv {
                return;
            }
            let _ = self.wait_slot(0);
            let _ = self.wait_slot(1);
            if evict_scratch {
                for (_, hb) in self.scratch_host_cache.drain() {
                    hb.destroy(&self.f, self.dev);
                }
            }
            if evict_kv {
                for (_, hb) in self.kv_host_cache.drain() {
                    hb.destroy(&self.f, self.dev);
                }
            }
        }

        /// Look up or import a persistent `Pf` scratch buffer (`qf`/`o`/`gate`) via
        /// `VK_EXT_external_memory_host`, reusing its `VkBuffer`/`VkDeviceMemory` across all
        /// layers of a prefill pass instead of re-importing on every layer.
        ///
        /// Callers MUST invoke [`Self::ensure_host_import_cache_headroom`] before acquiring any
        /// handles for a dispatch; this helper never drains mid-dispatch so previously acquired
        /// `VkBuffer` handles remain valid.
        unsafe fn get_or_import_scratch_host_buf(
            &mut self,
            ptr: *const c_void,
            byte_len: usize,
        ) -> Option<(VkBuffer, VkDeviceSize)> {
            if !self.zerocopy_enabled {
                return None;
            }
            let ext = self.ext_mem_host?;
            if !host_import_eligible(ptr as usize, byte_len, ext.min_align) {
                return None;
            }
            let key = (ptr as usize, byte_len);
            if let Some(hb) = self.scratch_host_cache.get(&key) {
                return Some((hb.buf, hb.size));
            }
            if self.scratch_host_cache.len() >= MAX_SCRATCH_HOST_CACHE {
                return None;
            }
            let hb = VkHostBuf::try_import(&self.f, self.dev, &ext, ptr, byte_len)?;
            let out = (hb.buf, hb.size);
            self.scratch_host_cache.insert(key, hb);
            Some(out)
        }

        /// Prepare or grow a persistent append-only split-Q8 KV device buffer for `(k8_addr, v8_addr)`.
        /// Returns `Some((k8_addr, effective_kv_begin, kv_stride))` if persistent Q8 staging is active,
        /// or `None` if budget/allocation falls back cleanly to transient per-slot staging.
        #[allow(clippy::too_many_arguments)]
        unsafe fn prepare_persist_q8_layer(
            &mut self,
            slot: usize,
            k8_addr: usize,
            v8_addr: usize,
            kv_gen: u64,
            h_kv: usize,
            pos0: usize,
            n_kv: usize,
            n_kv_stride_req: usize,
        ) -> Result<Option<(usize, usize, usize)>, String> {
            let other = 1 - slot;
            let need_stride = {
                let base = n_kv_stride_req.max(n_kv);
                if self.use_q8_dp4a {
                    (base + 63) & !63
                } else {
                    base
                }
            };
            let need_realloc = match self.persist_q8_layers.get(&k8_addr) {
                Some(pl) => {
                    pl.h_kv != h_kv || pl.v8_base_addr != v8_addr || pl.kv_stride < need_stride
                }
                None => true,
            };
            if need_realloc {
                // Ensure the other slot isn't reading this layer's buffers before reallocating.
                if self.slots[other].in_flight
                    && self.slots[other].mt_persist_q8_key == Some(k8_addr)
                {
                    self.wait_slot(other)?;
                }
                let old_bytes = self
                    .persist_q8_layers
                    .get(&k8_addr)
                    .map_or(0, |pl| pl.alloc_bytes);
                let new_stride = ((need_stride.max(1024) * 3 / 2) + 63) & !63;
                let kq_bytes = h_kv * new_stride * VK_ATTN_HD;
                let ks_bytes = h_kv * new_stride * Q8_0_NBLK * 2;
                let new_bytes = 2 * (kq_bytes + ks_bytes);
                let projected = self
                    .persist_q8_bytes
                    .saturating_sub(old_bytes)
                    .saturating_add(new_bytes);
                if projected > MAX_PERSIST_Q8_KV_BYTES {
                    // Stay strictly within RAM budget under `MemorySwapMax=0`; fall back to slot.
                    return Ok(None);
                }
                if let Some(old) = self.persist_q8_layers.remove(&k8_addr) {
                    self.persist_q8_bytes = self.persist_q8_bytes.saturating_sub(old.alloc_bytes);
                    old.destroy(&self.f, self.dev);
                }
                let Ok(buf_k) =
                    VkBuf::new(&self.f, self.dev, self.mem_idx, kq_bytes as VkDeviceSize)
                else {
                    return Ok(None);
                };
                let Ok(buf_ks) =
                    VkBuf::new(&self.f, self.dev, self.mem_idx, ks_bytes as VkDeviceSize)
                else {
                    buf_k.destroy(&self.f, self.dev);
                    return Ok(None);
                };
                let Ok(buf_v) =
                    VkBuf::new(&self.f, self.dev, self.mem_idx, kq_bytes as VkDeviceSize)
                else {
                    buf_ks.destroy(&self.f, self.dev);
                    buf_k.destroy(&self.f, self.dev);
                    return Ok(None);
                };
                let Ok(buf_vs) =
                    VkBuf::new(&self.f, self.dev, self.mem_idx, ks_bytes as VkDeviceSize)
                else {
                    buf_v.destroy(&self.f, self.dev);
                    buf_ks.destroy(&self.f, self.dev);
                    buf_k.destroy(&self.f, self.dev);
                    return Ok(None);
                };
                self.persist_q8_layers.insert(
                    k8_addr,
                    PersistQ8Layer {
                        buf_k,
                        buf_ks,
                        buf_v,
                        buf_vs,
                        h_kv,
                        kv_stride: new_stride,
                        valid_pos: 0,
                        v8_base_addr: v8_addr,
                        kv_gen,
                        alloc_bytes: new_bytes,
                    },
                );
                self.persist_q8_bytes = self.persist_q8_bytes.saturating_add(new_bytes);
            }

            let (kv_begin, kv_stride) = {
                let pl = self.persist_q8_layers.get_mut(&k8_addr).unwrap();
                let begin = super::persist_q8_stage_begin(pl.kv_gen, kv_gen, pl.valid_pos, pos0);
                if pl.kv_gen != kv_gen {
                    pl.kv_gen = kv_gen;
                    pl.valid_pos = 0;
                }
                (begin, pl.kv_stride)
            };

            // If the other slot is currently reading this SAME layer on Adreno, concurrent append
            // is strictly disjoint ONLY when `kv_begin >= other_n_kv` and `kv_begin % 64 == 0`
            // (zero overlap on 64-row KV tiles); otherwise wait the other slot first.
            if self.slots[other].in_flight && self.slots[other].mt_persist_q8_key == Some(k8_addr) {
                let other_end = self.slots[other].mt_pc.n_kv as usize;
                if kv_begin < other_end || kv_begin % 64 != 0 {
                    self.wait_slot(other)?;
                }
            }

            Ok(Some((k8_addr, kv_begin, kv_stride)))
        }

        /// Destroy all cached zero-copy `kcache`/`vcache` `VkHostBuf` imports (waiting for any
        /// in-flight slots first).
        ///
        /// # Safety
        /// Complete all submissions using the affected host mappings before eviction.
        #[allow(dead_code)]
        pub unsafe fn clear_kv_host_cache(&mut self) {
            let _ = self.wait_slot(0);
            let _ = self.wait_slot(1);
            for (_, hb) in self.kv_host_cache.drain() {
                hb.destroy(&self.f, self.dev);
            }
        }

        /// Look up or import a persistent host KV cache slice `(ptr, byte_len)` via
        /// `VK_EXT_external_memory_host`, reusing its `VkBuffer`/`VkDeviceMemory` across layers
        /// and decode/verify steps so `vkAllocateMemory`/`vkBindBufferMemory` are never paid per
        /// layer or per step.
        unsafe fn get_or_import_kv_host_buf(
            &mut self,
            ptr: *const c_void,
            byte_len: usize,
        ) -> Option<(VkBuffer, VkDeviceSize)> {
            if !self.zerocopy_enabled {
                return None;
            }
            let ext = self.ext_mem_host?;
            if !host_import_eligible(ptr as usize, byte_len, ext.min_align) {
                return None;
            }
            let key = (ptr as usize, byte_len);
            if let Some(hb) = self.kv_host_cache.get(&key) {
                return Some((hb.buf, hb.size));
            }
            if self.kv_host_cache.len() >= MAX_KV_HOST_CACHE {
                return None;
            }
            let hb = VkHostBuf::try_import(&self.f, self.dev, &ext, ptr, byte_len)?;
            let out = (hb.buf, hb.size);
            self.kv_host_cache.insert(key, hb);
            Some(out)
        }

        /// Native GQA tiling layout:
        /// - `group == 6` uses `VK_ATTN_F16_GQA6_SPV` (F16) or `VK_ATTN_Q8_DP4A_GQA6_SPV` (Q8 DP4A)
        /// - `group == 16` (F16) uses single-pass `VK_ATTN_F16_GQA16_SPV` (`gqa_groups = 1`)
        /// - Other multiples of `8` (and Q8 GQA=8/16 or non-DP4A fallback) use `tile_gqa = 8`.
        #[inline]
        const fn group_layout(
            group: usize,
            is_q8: bool,
            use_q8_dp4a: bool,
        ) -> (usize, usize, u32, GqaTileKind) {
            if group == 6 && (!is_q8 || use_q8_dp4a) {
                (6, 6, 1, GqaTileKind::Gqa6)
            } else if group == 16 && !is_q8 {
                (16, 16, 1, GqaTileKind::Gqa16)
            } else {
                let tiles = group.div_ceil(VK_ATTN_GQA);
                (
                    VK_ATTN_GQA,
                    tiles * VK_ATTN_GQA,
                    tiles as u32,
                    GqaTileKind::Gqa8,
                )
            }
        }

        /// Query-token tile height (`BQ`) for each shader variant.
        #[inline]
        const fn token_tile_bq(is_q8: bool, use_q8_dp4a: bool, tile: GqaTileKind) -> usize {
            if !is_q8 {
                match tile {
                    GqaTileKind::Gqa16 => 6,
                    GqaTileKind::Gqa6 => 16,
                    GqaTileKind::Gqa8 => 8,
                }
            } else if use_q8_dp4a {
                match tile {
                    GqaTileKind::Gqa6 => 8,
                    GqaTileKind::Gqa8 | GqaTileKind::Gqa16 => 6,
                }
            } else {
                4
            }
        }

        /// Required byte length to zero-copy import an F16 `K` buffer `[H_kv, k_stride_kv, 128]`.
        #[inline]
        pub(crate) fn f16_k_import_bytes(
            h_kv: usize,
            k_head_stride: usize,
            n_kv: usize,
        ) -> Option<usize> {
            if h_kv == 0 || n_kv == 0 || !k_head_stride.is_multiple_of(VK_ATTN_HD) {
                return None;
            }
            if k_head_stride < n_kv * VK_ATTN_HD {
                return None;
            }
            h_kv.checked_mul(k_head_stride)?.checked_mul(2)
        }

        /// Required byte length to zero-copy import an F16 `V^T` buffer `[H_kv * 128, v_stride]`.
        #[inline]
        pub(crate) fn f16_v_import_bytes(
            h_kv: usize,
            v_stride: usize,
            n_kv: usize,
        ) -> Option<usize> {
            if h_kv == 0 || n_kv == 0 || !v_stride.is_multiple_of(4) || v_stride < n_kv {
                return None;
            }
            h_kv.checked_mul(VK_ATTN_HD)?
                .checked_mul(v_stride)?
                .checked_mul(2)
        }

        #[cfg(test)]
        unsafe fn dispatch_and_wait(
            &mut self,
            pipe: VkPipeline,
            pl: VkPipelineLayout,
            dset: VkDescriptorSet,
            pc: &PushConstants,
            n_grp: u32,
            grid_y: u32,
        ) -> Result<(), String> {
            self.submit_slot(0, pipe, pl, dset, pc, n_grp, grid_y)?;
            self.wait_slot(0)
        }

        #[inline]
        fn split_range(total: usize, ith: usize, nth: usize) -> (usize, usize) {
            let n = nth.max(1);
            let a = total * ith / n;
            let b = total * (ith + 1) / n;
            (a, b)
        }

        #[allow(clippy::too_many_arguments)]
        unsafe fn stage_q_range(
            q_f32: *const f32,
            q_dst: *mut f32,
            t: usize,
            h: usize,
            h_kv: usize,
            group: usize,
            group_pad: usize,
            ith: usize,
            nth: usize,
        ) {
            Self::stage_q_head_range(
                q_f32, q_dst, t, h, h_kv, 0, h_kv, group, group_pad, ith, nth,
            );
        }

        #[allow(clippy::too_many_arguments)]
        unsafe fn stage_q_head_range(
            q_f32: *const f32,
            q_dst: *mut f32,
            t: usize,
            h: usize,
            h_kv: usize,
            kvh_start: usize,
            kvh_count: usize,
            group: usize,
            group_pad: usize,
            ith: usize,
            nth: usize,
        ) {
            let (t0, t1) = Self::split_range(t, ith, nth);
            if t0 >= t1 {
                return;
            }
            let h_sub = kvh_count * group;
            let h_sub_pad = kvh_count * group_pad;
            if kvh_start == 0 && kvh_count == h_kv && group_pad == group {
                let off = t0 * h * VK_ATTN_HD;
                std::ptr::copy_nonoverlapping(
                    q_f32.add(off),
                    q_dst.add(off),
                    (t1 - t0) * h * VK_ATTN_HD,
                );
            } else if group_pad == group {
                let src_h0 = kvh_start * group;
                let row_elems = h_sub * VK_ATTN_HD;
                for ti in t0..t1 {
                    std::ptr::copy_nonoverlapping(
                        q_f32.add((ti * h + src_h0) * VK_ATTN_HD),
                        q_dst.add(ti * row_elems),
                        row_elems,
                    );
                }
            } else {
                let pad_heads = group_pad - group;
                for ti in t0..t1 {
                    for gl in 0..kvh_count {
                        let g = kvh_start + gl;
                        let src_g = q_f32.add((ti * h + g * group) * VK_ATTN_HD);
                        let dst_g = q_dst.add((ti * h_sub_pad + gl * group_pad) * VK_ATTN_HD);
                        std::ptr::copy_nonoverlapping(src_g, dst_g, group * VK_ATTN_HD);
                        std::ptr::write_bytes(
                            dst_g.add(group * VK_ATTN_HD),
                            0,
                            pad_heads * VK_ATTN_HD,
                        );
                    }
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        unsafe fn stage_gate_range(
            gate: VkGateInput,
            gate_dst: *mut f32,
            t: usize,
            h: usize,
            h_kv: usize,
            group: usize,
            group_pad: usize,
            ith: usize,
            nth: usize,
        ) {
            Self::stage_gate_head_range(
                gate, gate_dst, t, h, h_kv, 0, h_kv, group, group_pad, ith, nth,
            );
        }

        #[allow(clippy::too_many_arguments)]
        unsafe fn stage_gate_head_range(
            gate: VkGateInput,
            gate_dst: *mut f32,
            t: usize,
            h: usize,
            h_kv: usize,
            kvh_start: usize,
            kvh_count: usize,
            group: usize,
            group_pad: usize,
            ith: usize,
            nth: usize,
        ) {
            let (t0, t1) = Self::split_range(t, ith, nth);
            if t0 >= t1 {
                return;
            }
            let h_sub = kvh_count * group;
            let h_sub_pad = kvh_count * group_pad;
            if kvh_start == 0
                && kvh_count == h_kv
                && group_pad == group
                && gate.head_stride == VK_ATTN_HD
                && gate.tok_stride == h * VK_ATTN_HD
            {
                let off = t0 * h * VK_ATTN_HD;
                std::ptr::copy_nonoverlapping(
                    gate.ptr.add(off),
                    gate_dst.add(off),
                    (t1 - t0) * h * VK_ATTN_HD,
                );
            } else if group_pad == group && gate.head_stride == VK_ATTN_HD {
                let src_h0 = kvh_start * group * VK_ATTN_HD;
                let row_elems = h_sub * VK_ATTN_HD;
                for ti in t0..t1 {
                    let row_src = gate.ptr.add(ti * gate.tok_stride + src_h0);
                    std::ptr::copy_nonoverlapping(row_src, gate_dst.add(ti * row_elems), row_elems);
                }
            } else {
                let pad_heads = group_pad - group;
                for ti in t0..t1 {
                    let row_src = gate.ptr.add(ti * gate.tok_stride);
                    for gl in 0..kvh_count {
                        let g = kvh_start + gl;
                        let dst_g = gate_dst.add((ti * h_sub_pad + gl * group_pad) * VK_ATTN_HD);
                        if gate.head_stride == VK_ATTN_HD {
                            std::ptr::copy_nonoverlapping(
                                row_src.add(g * group * VK_ATTN_HD),
                                dst_g,
                                group * VK_ATTN_HD,
                            );
                        } else {
                            for gh in 0..group {
                                let hi = g * group + gh;
                                std::ptr::copy_nonoverlapping(
                                    row_src.add(hi * gate.head_stride),
                                    dst_g.add(gh * VK_ATTN_HD),
                                    VK_ATTN_HD,
                                );
                            }
                        }
                        if pad_heads > 0 {
                            std::ptr::write_bytes(
                                dst_g.add(group * VK_ATTN_HD),
                                0,
                                pad_heads * VK_ATTN_HD,
                            );
                        }
                    }
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        unsafe fn stage_k_f16_range(
            k_base: *const u16,
            k_head_stride: usize,
            k_dst: *mut u16,
            h_kv: usize,
            kv_begin: usize,
            n_kv: usize,
            n_kv_stride: usize,
            n_kv_pad: usize,
            ith: usize,
            nth: usize,
        ) {
            let count = n_kv.saturating_sub(kv_begin);
            let (c0, c1) = Self::split_range(count, ith, nth);
            let p0 = kv_begin + c0;
            let p1 = kv_begin + c1;
            let tail = n_kv_pad.saturating_sub(n_kv);
            for g in 0..h_kv {
                let kg_dst = k_dst.add(g * n_kv_stride * VK_ATTN_HD);
                if p0 < p1 {
                    std::ptr::copy_nonoverlapping(
                        k_base.add(g * k_head_stride + p0 * VK_ATTN_HD),
                        kg_dst.add(p0 * VK_ATTN_HD),
                        (p1 - p0) * VK_ATTN_HD,
                    );
                }
                if tail > 0 && ith == 0 {
                    std::ptr::write_bytes(kg_dst.add(n_kv * VK_ATTN_HD), 0, tail * VK_ATTN_HD);
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        unsafe fn stage_v_f16_range(
            vt_base: *const u16,
            v_stride: usize,
            v_dst: *mut u16,
            h_kv: usize,
            kv_begin: usize,
            n_kv: usize,
            n_kv_stride: usize,
            n_kv_pad: usize,
            ith: usize,
            nth: usize,
        ) {
            let total_rows = h_kv * VK_ATTN_HD;
            let (r0, r1) = Self::split_range(total_rows, ith, nth);
            let count = n_kv.saturating_sub(kv_begin);
            let tail = n_kv_pad.saturating_sub(n_kv);
            for row in r0..r1 {
                let g = row / VK_ATTN_HD;
                let d = row % VK_ATTN_HD;
                let vrow_src = vt_base.add(row * v_stride + kv_begin);
                let vrow_dst = v_dst.add((g * VK_ATTN_HD + d) * n_kv_stride);
                if count > 0 {
                    std::ptr::copy_nonoverlapping(vrow_src, vrow_dst.add(kv_begin), count);
                }
                if tail > 0 {
                    std::ptr::write_bytes(vrow_dst.add(n_kv), 0, tail);
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        unsafe fn stage_kv_q8_range(
            k8_base: *const u8,
            k8_head_stride: usize,
            v8_base: *const u8,
            v8_head_stride: usize,
            kq_dst: *mut u8,
            ks_dst: *mut u16,
            vq_dst: *mut u8,
            vs_dst: *mut u16,
            h_kv: usize,
            kv_begin: usize,
            n_kv: usize,
            kv_stride: usize,
            kv_pad: usize,
            ith: usize,
            nth: usize,
        ) {
            let count = n_kv.saturating_sub(kv_begin);
            let (c0, c1) = Self::split_range(count, ith, nth);
            let p0 = kv_begin + c0;
            let p1 = kv_begin + c1;
            let tail = kv_pad.saturating_sub(n_kv);
            // Separate K and V split passes (3 sequential streams per loop instead of 6) for
            // cleaner L1/prefetcher locality on Oryon.
            for g in 0..h_kv {
                let kg_src = k8_base.add(g * k8_head_stride);
                let g_off = g * kv_stride;
                for p in p0..p1 {
                    let row = g_off + p;
                    split_q8_0_row_128(
                        kg_src.add(p * Q8_0_ROW_BYTES),
                        kq_dst.add(row * VK_ATTN_HD),
                        ks_dst.add(row * Q8_0_NBLK),
                    );
                }
                if tail > 0 && ith == 0 {
                    let row_tail = g_off + n_kv;
                    std::ptr::write_bytes(kq_dst.add(row_tail * VK_ATTN_HD), 0, tail * VK_ATTN_HD);
                    std::ptr::write_bytes(ks_dst.add(row_tail * Q8_0_NBLK), 0, tail * Q8_0_NBLK);
                }
            }
            for g in 0..h_kv {
                let vg_src = v8_base.add(g * v8_head_stride);
                let g_off = g * kv_stride;
                for p in p0..p1 {
                    let row = g_off + p;
                    split_q8_0_row_128(
                        vg_src.add(p * Q8_0_ROW_BYTES),
                        vq_dst.add(row * VK_ATTN_HD),
                        vs_dst.add(row * Q8_0_NBLK),
                    );
                }
                if tail > 0 && ith == 0 {
                    let row_tail = g_off + n_kv;
                    std::ptr::write_bytes(vq_dst.add(row_tail * VK_ATTN_HD), 0, tail * VK_ATTN_HD);
                    std::ptr::write_bytes(vs_dst.add(row_tail * Q8_0_NBLK), 0, tail * Q8_0_NBLK);
                }
            }
        }

        #[allow(clippy::too_many_arguments)]
        unsafe fn copy_out_range(
            out_src: *const f32,
            out_dst: *mut f32,
            t: usize,
            h: usize,
            h_kv: usize,
            group: usize,
            group_pad: usize,
            ith: usize,
            nth: usize,
        ) {
            Self::copy_out_head_range(
                out_src, out_dst, t, h, h_kv, 0, h_kv, group, group_pad, ith, nth,
            );
        }

        #[allow(clippy::too_many_arguments)]
        unsafe fn copy_out_head_range(
            out_src: *const f32,
            out_dst: *mut f32,
            t: usize,
            h: usize,
            h_kv: usize,
            kvh_start: usize,
            kvh_count: usize,
            group: usize,
            group_pad: usize,
            ith: usize,
            nth: usize,
        ) {
            let (t0, t1) = Self::split_range(t, ith, nth);
            if t0 >= t1 {
                return;
            }
            let h_sub = kvh_count * group;
            let h_sub_pad = kvh_count * group_pad;
            if kvh_start == 0 && kvh_count == h_kv && group_pad == group {
                let off = t0 * h * VK_ATTN_HD;
                std::ptr::copy_nonoverlapping(
                    out_src.add(off),
                    out_dst.add(off),
                    (t1 - t0) * h * VK_ATTN_HD,
                );
            } else if group_pad == group {
                let dst_h0 = kvh_start * group;
                let row_elems = h_sub * VK_ATTN_HD;
                for ti in t0..t1 {
                    std::ptr::copy_nonoverlapping(
                        out_src.add(ti * row_elems),
                        out_dst.add((ti * h + dst_h0) * VK_ATTN_HD),
                        row_elems,
                    );
                }
            } else {
                for ti in t0..t1 {
                    for gl in 0..kvh_count {
                        let g = kvh_start + gl;
                        let src_g = out_src.add((ti * h_sub_pad + gl * group_pad) * VK_ATTN_HD);
                        let dst_g = out_dst.add((ti * h + g * group) * VK_ATTN_HD);
                        std::ptr::copy_nonoverlapping(src_g, dst_g, group * VK_ATTN_HD);
                    }
                }
            }
        }

        /// Non-blocking 2-slot ping-pong submission for F16 `K` / transposed F16 `V^T`, with
        /// optional fused `attn_gate * sigmoid` epilogue.
        ///
        /// Pass `slot = 0` or `slot = 1`; call [`Self::wait`] with the returned handle and `out`.
        ///
        /// # Safety
        /// Use an idle slot. Keep all input buffers readable for the specified shapes
        /// and strides, with imported memory mapped and unchanged until the matching wait.
        #[allow(clippy::too_many_arguments)]
        #[expect(clippy::manual_is_multiple_of)]
        pub unsafe fn submit_gqa_f16_vt(
            &mut self,
            slot: usize,
            t: usize,
            h: usize,
            h_kv: usize,
            n_kv: usize,
            pos0: usize,
            scale: f32,
            q_f32: *const f32,
            k_base: *const u16,
            k_head_stride: usize,
            vt_base: *const u16,
            v_stride: usize,
            gate: Option<VkGateInput>,
            out_hint: Option<*mut f32>,
        ) -> Result<VkAttnPending, String> {
            if slot >= 2 || h_kv == 0 || h == 0 || h % h_kv != 0 || t == 0 || n_kv == 0 {
                return Err("vk-attn: unsupported shape".into());
            }
            let group = h / h_kv;
            if !super::is_supported_group(group) {
                return Err("vk-attn: unsupported shape".into());
            }
            let (tile_gqa, group_pad, gqa_groups, tile_kind) =
                Self::group_layout(group, false, self.use_q8_dp4a);
            let h_pad = h_kv * group_pad;
            let grid_y = (h_pad / tile_gqa) as u32;
            let n_kv_pad = (n_kv + 63) & !63;
            self.ensure_slot_capacity(slot, t, h_pad, h_kv, n_kv_pad, true, false)?;
            let tail = n_kv_pad - n_kv;
            let q_bytes = t * h * VK_ATTN_HD * 4;
            let k_contig = tail == 0 && (h_kv == 1 || k_head_stride == n_kv_pad * VK_ATTN_HD);
            let v_contig = tail == 0 && v_stride == n_kv_pad;
            let gate_contig = gate.is_some_and(|g| {
                group_pad == group && g.head_stride == VK_ATTN_HD && g.tok_stride == h * VK_ATTN_HD
            });

            let (zc_q, zc_k, zc_v, zc_out, zc_gate) = if self.zerocopy_enabled {
                if let Some(ext) = self.ext_mem_host.as_ref() {
                    let zq = if group_pad == group {
                        VkHostBuf::try_import(&self.f, self.dev, ext, q_f32.cast(), q_bytes)
                    } else {
                        None
                    };
                    let zk = Self::f16_k_import_bytes(h_kv, k_head_stride, n_kv).and_then(|kb| {
                        VkHostBuf::try_import(&self.f, self.dev, ext, k_base.cast(), kb)
                    });
                    let zv = Self::f16_v_import_bytes(h_kv, v_stride, n_kv).and_then(|vb| {
                        VkHostBuf::try_import(&self.f, self.dev, ext, vt_base.cast(), vb)
                    });
                    let zo = match out_hint {
                        Some(op) if group_pad == group => {
                            VkHostBuf::try_import(&self.f, self.dev, ext, op.cast(), q_bytes)
                        }
                        _ => None,
                    };
                    let zg = match gate {
                        Some(gi) if gate_contig => {
                            VkHostBuf::try_import(&self.f, self.dev, ext, gi.ptr.cast(), q_bytes)
                        }
                        _ => None,
                    };
                    (zq, zk, zv, zo, zg)
                } else {
                    (None, None, None, None, None)
                }
            } else {
                (None, None, None, None, None)
            };

            let s = &self.slots[slot];
            if zc_q.is_none() {
                Self::stage_q_range(
                    q_f32,
                    s.buf_q.ptr as *mut f32,
                    t,
                    h,
                    h_kv,
                    group,
                    group_pad,
                    0,
                    1,
                );
            }
            if let Some(gi) = gate {
                if zc_gate.is_none() {
                    Self::stage_gate_range(
                        gi,
                        s.buf_gate.ptr as *mut f32,
                        t,
                        h,
                        h_kv,
                        group,
                        group_pad,
                        0,
                        1,
                    );
                }
            }
            if zc_k.is_none() {
                if k_contig {
                    std::ptr::copy_nonoverlapping(
                        k_base,
                        s.buf_k.ptr as *mut u16,
                        h_kv * n_kv_pad * VK_ATTN_HD,
                    );
                } else {
                    Self::stage_k_f16_range(
                        k_base,
                        k_head_stride,
                        s.buf_k.ptr as *mut u16,
                        h_kv,
                        0,
                        n_kv,
                        n_kv_pad,
                        n_kv_pad,
                        0,
                        1,
                    );
                }
            }
            if zc_v.is_none() {
                if v_contig {
                    std::ptr::copy_nonoverlapping(
                        vt_base,
                        s.buf_v.ptr as *mut u16,
                        h_kv * VK_ATTN_HD * n_kv_pad,
                    );
                } else {
                    Self::stage_v_f16_range(
                        vt_base,
                        v_stride,
                        s.buf_v.ptr as *mut u16,
                        h_kv,
                        0,
                        n_kv,
                        n_kv_pad,
                        n_kv_pad,
                        0,
                        1,
                    );
                }
            }

            let dset = if zc_q.is_some()
                || zc_k.is_some()
                || zc_v.is_some()
                || zc_out.is_some()
                || zc_gate.is_some()
            {
                let bi = |zc: &Option<VkHostBuf>, fallback: &VkBuf| -> VkDescriptorBufferInfo {
                    if let Some(hb) = zc {
                        VkDescriptorBufferInfo {
                            buffer: hb.buf,
                            offset: 0,
                            range: hb.size,
                        }
                    } else {
                        Self::buf_info(fallback)
                    }
                };
                let bis = [
                    bi(&zc_q, &s.buf_q),
                    bi(&zc_k, &s.buf_k),
                    bi(&zc_v, &s.buf_v),
                    bi(&zc_out, &s.buf_out),
                    bi(&zc_gate, &s.buf_gate),
                ];
                self.update_f16_dset(s.dset_f16_zc, &bis);
                s.dset_f16_zc
            } else {
                s.dset_f16
            };

            let out_imported = zc_out.is_some();
            let k_imported = zc_k.is_some();
            let v_imported = zc_v.is_some();
            let mut zc_bufs = Vec::new();
            if let Some(hb) = zc_out {
                zc_bufs.push(hb);
            }
            if let Some(hb) = zc_gate {
                zc_bufs.push(hb);
            }
            if let Some(hb) = zc_v {
                zc_bufs.push(hb);
            }
            if let Some(hb) = zc_k {
                zc_bufs.push(hb);
            }
            if let Some(hb) = zc_q {
                zc_bufs.push(hb);
            }

            let bq = Self::token_tile_bq(false, self.use_q8_dp4a, tile_kind);
            let n_grp = t.div_ceil(bq) as u32;
            let has_gate_bit = if gate.is_some() { 0x8000_0000u32 } else { 0u32 };
            let k_stride_kv = if k_imported {
                k_head_stride / VK_ATTN_HD
            } else {
                n_kv_pad
            };
            let v_stride_eff = if v_imported { v_stride } else { n_kv_pad };
            let pc = PushConstants {
                t: t as u32,
                h: h_pad as u32,
                n_kv: n_kv as u32,
                pos0: pos0 as u32,
                scale,
                pad0: (v_stride_eff / 4) as u32, // v_stride_v4
                pad1: (k_stride_kv as u32) | has_gate_bit, // k_stride_kv | has_gate
                pad2: gqa_groups,                // g_kv = gl_WorkGroupID.y / pad2
            };
            let pipe = match tile_kind {
                GqaTileKind::Gqa16 => self.pipe_f16_gqa16,
                GqaTileKind::Gqa6 => self.pipe_f16_gqa6,
                GqaTileKind::Gqa8 => self.pipe_f16,
            };
            self.slots[slot].mt_shared_kv = false;
            self.slots[slot].last_kv_stride = n_kv_pad;
            if let Err(e) = self.submit_slot(slot, pipe, self.pl_f16, dset, &pc, n_grp, grid_y) {
                for hb in zc_bufs {
                    hb.destroy(&self.f, self.dev);
                }
                return Err(e);
            }
            Ok(VkAttnPending {
                slot,
                t,
                h,
                h_kv,
                group,
                group_pad,
                out_imported,
                zc_bufs,
            })
        }

        /// Non-blocking 2-slot ping-pong submission for Q8_0 `K` and Q8_0 `V`, with optional
        /// fused `attn_gate * sigmoid` epilogue.
        ///
        /// # Safety
        /// Use an idle slot. Keep all input buffers readable for the specified shapes
        /// and strides, with imported memory mapped and unchanged until the matching wait.
        #[allow(clippy::too_many_arguments)]
        #[expect(clippy::manual_is_multiple_of)]
        pub unsafe fn submit_gqa_q8(
            &mut self,
            slot: usize,
            t: usize,
            h: usize,
            h_kv: usize,
            n_kv: usize,
            pos0: usize,
            scale: f32,
            q_f32: *const f32,
            k8_base: *const u8,
            k8_head_stride: usize,
            v8_base: *const u8,
            v8_head_stride: usize,
            gate: Option<VkGateInput>,
            out_hint: Option<*mut f32>,
        ) -> Result<VkAttnPending, String> {
            if slot >= 2 || h_kv == 0 || h == 0 || h % h_kv != 0 || t == 0 || n_kv == 0 {
                return Err("vk-attn: unsupported shape".into());
            }
            let group = h / h_kv;
            if !super::is_supported_group(group) {
                return Err("vk-attn: unsupported shape".into());
            }
            let (tile_gqa, group_pad, gqa_groups, tile_kind) =
                Self::group_layout(group, true, self.use_q8_dp4a);
            let h_pad = h_kv * group_pad;
            let grid_y = (h_pad / tile_gqa) as u32;
            let kv_stride = if self.use_q8_dp4a {
                (n_kv + 63) & !63
            } else {
                n_kv
            };
            self.ensure_slot_capacity(slot, t, h_pad, h_kv, kv_stride, true, self.use_q8_dp4a)?;
            let q_bytes = t * h * VK_ATTN_HD * 4;
            let gate_contig = gate.is_some_and(|g| {
                group_pad == group && g.head_stride == VK_ATTN_HD && g.tok_stride == h * VK_ATTN_HD
            });
            let (zc_q, zc_out, zc_gate) = if self.zerocopy_enabled && group_pad == group {
                if let Some(ext) = self.ext_mem_host.as_ref() {
                    let zq = VkHostBuf::try_import(&self.f, self.dev, ext, q_f32.cast(), q_bytes);
                    let zo = match out_hint {
                        Some(op) => {
                            VkHostBuf::try_import(&self.f, self.dev, ext, op.cast(), q_bytes)
                        }
                        None => None,
                    };
                    let zg = match gate {
                        Some(gi) if gate_contig => {
                            VkHostBuf::try_import(&self.f, self.dev, ext, gi.ptr.cast(), q_bytes)
                        }
                        _ => None,
                    };
                    (zq, zo, zg)
                } else {
                    (None, None, None)
                }
            } else {
                (None, None, None)
            };

            let s = &self.slots[slot];
            if zc_q.is_none() {
                Self::stage_q_range(
                    q_f32,
                    s.buf_q.ptr as *mut f32,
                    t,
                    h,
                    h_kv,
                    group,
                    group_pad,
                    0,
                    1,
                );
            }
            if let Some(gi) = gate {
                if zc_gate.is_none() {
                    Self::stage_gate_range(
                        gi,
                        s.buf_gate.ptr as *mut f32,
                        t,
                        h,
                        h_kv,
                        group,
                        group_pad,
                        0,
                        1,
                    );
                }
            }
            Self::stage_kv_q8_range(
                k8_base,
                k8_head_stride,
                v8_base,
                v8_head_stride,
                s.buf_k.ptr as *mut u8,
                s.buf_ks.ptr as *mut u16,
                s.buf_v.ptr as *mut u8,
                s.buf_vs.ptr as *mut u16,
                h_kv,
                0,
                n_kv,
                kv_stride,
                kv_stride,
                0,
                1,
            );

            let bi = |zc: &Option<VkHostBuf>, fallback: &VkBuf| -> VkDescriptorBufferInfo {
                if let Some(hb) = zc {
                    VkDescriptorBufferInfo {
                        buffer: hb.buf,
                        offset: 0,
                        range: hb.size,
                    }
                } else {
                    Self::buf_info(fallback)
                }
            };
            let dset_q14 = if self.use_q8_dp4a {
                if zc_q.is_some() {
                    let bis_q14 = [bi(&zc_q, &s.buf_q), Self::buf_info(&s.buf_q14)];
                    self.update_q14_dset(s.dset_q14_zc, &bis_q14);
                    s.dset_q14_zc
                } else {
                    s.dset_q14
                }
            } else {
                0
            };
            let dset = if self.use_q8_dp4a {
                if zc_out.is_some() || zc_gate.is_some() {
                    let bis = [
                        Self::buf_info(&s.buf_q14),
                        Self::buf_info(&s.buf_k),
                        Self::buf_info(&s.buf_ks),
                        Self::buf_info(&s.buf_v),
                        Self::buf_info(&s.buf_vs),
                        bi(&zc_out, &s.buf_out),
                        bi(&zc_gate, &s.buf_gate),
                    ];
                    self.update_q8_dset(s.dset_q8_zc, &bis);
                    s.dset_q8_zc
                } else {
                    s.dset_q8_dp4a
                }
            } else if zc_q.is_some() || zc_out.is_some() || zc_gate.is_some() {
                let bis = [
                    bi(&zc_q, &s.buf_q),
                    Self::buf_info(&s.buf_k),
                    Self::buf_info(&s.buf_ks),
                    Self::buf_info(&s.buf_v),
                    Self::buf_info(&s.buf_vs),
                    bi(&zc_out, &s.buf_out),
                    bi(&zc_gate, &s.buf_gate),
                ];
                self.update_q8_dset(s.dset_q8_zc, &bis);
                s.dset_q8_zc
            } else {
                s.dset_q8
            };

            let out_imported = zc_out.is_some();
            let mut zc_bufs = Vec::new();
            if let Some(hb) = zc_out {
                zc_bufs.push(hb);
            }
            if let Some(hb) = zc_gate {
                zc_bufs.push(hb);
            }
            if let Some(hb) = zc_q {
                zc_bufs.push(hb);
            }

            let bq = Self::token_tile_bq(true, self.use_q8_dp4a, tile_kind);
            let n_grp = t.div_ceil(bq) as u32;
            let pc = PushConstants {
                t: t as u32,
                h: h_pad as u32,
                n_kv: n_kv as u32,
                pos0: pos0 as u32,
                scale,
                pad0: kv_stride as u32,
                pad1: u32::from(gate.is_some()),
                pad2: gqa_groups,
            };
            self.slots[slot].mt_shared_kv = false;
            self.slots[slot].last_kv_stride = kv_stride;
            let submit_res = if self.use_q8_dp4a {
                let pipe = match tile_kind {
                    GqaTileKind::Gqa6 => self.pipe_q8_gqa6,
                    GqaTileKind::Gqa8 | GqaTileKind::Gqa16 => self.pipe_q8,
                };
                self.submit_slot_q8_2pass(slot, dset_q14, pipe, dset, &pc, n_grp, grid_y)
            } else {
                self.submit_slot(slot, self.pipe_q8, self.pl_q8, dset, &pc, n_grp, grid_y)
            };
            if let Err(e) = submit_res {
                for hb in zc_bufs {
                    hb.destroy(&self.f, self.dev);
                }
                return Err(e);
            }
            Ok(VkAttnPending {
                slot,
                t,
                h,
                h_kv,
                group,
                group_pad,
                out_imported,
                zc_bufs,
            })
        }

        /// Wait for a pending async submission and copy results into `out` (unless zero-copy
        /// imported directly into `out`).
        ///
        /// # Safety
        /// Use the pending handle from this engine exactly once. Provide exclusive,
        /// writable output storage for the entire submitted tensor.
        pub unsafe fn wait(&mut self, pending: VkAttnPending, out: *mut f32) -> Result<(), String> {
            let res = self.wait_slot(pending.slot);
            for hb in pending.zc_bufs {
                hb.destroy(&self.f, self.dev);
            }
            res?;
            if !pending.out_imported {
                Self::copy_out_range(
                    self.slots[pending.slot].buf_out.ptr as *const f32,
                    out,
                    pending.t,
                    pending.h,
                    pending.h_kv,
                    pending.group,
                    pending.group_pad,
                    0,
                    1,
                );
            }
            Ok(())
        }

        /// Run dense causal GQA FlashAttention-2 with F16 `K [H_kv, n_ctx_k, 128]` and transposed
        /// F16 `V^T [H_kv * 128, v_stride]` (directly matching `Engine`'s KV cache layout!).
        /// Writes FP32 pre-gate output `[T, H, 128]` into `out`.
        ///
        /// # Safety
        /// Ensure input pointers cover all rows and strides, keep imported memory live
        /// through completion and provide exclusive storage for the full output tensor.
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn run_gqa_f16_vt(
            &mut self,
            t: usize,
            h: usize,
            h_kv: usize,
            n_kv: usize,
            pos0: usize,
            scale: f32,
            q_f32: *const f32,
            k_base: *const u16,
            k_head_stride: usize,
            vt_base: *const u16,
            v_stride: usize,
            out: *mut f32,
        ) -> Result<(), String> {
            self.run_gqa_f16_vt_gated(
                t,
                h,
                h_kv,
                n_kv,
                pos0,
                scale,
                q_f32,
                k_base,
                k_head_stride,
                vt_base,
                v_stride,
                None,
                out,
            )
        }

        /// Same as [`Self::run_gqa_f16_vt`], with optional fused `attn_gate * sigmoid` epilogue.
        ///
        /// # Safety
        /// Ensure input pointers cover all rows and strides, keep imported memory live
        /// through completion and provide exclusive storage for the full output tensor.
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn run_gqa_f16_vt_gated(
            &mut self,
            t: usize,
            h: usize,
            h_kv: usize,
            n_kv: usize,
            pos0: usize,
            scale: f32,
            q_f32: *const f32,
            k_base: *const u16,
            k_head_stride: usize,
            vt_base: *const u16,
            v_stride: usize,
            gate: Option<VkGateInput>,
            out: *mut f32,
        ) -> Result<(), String> {
            let p = self.submit_gqa_f16_vt(
                0,
                t,
                h,
                h_kv,
                n_kv,
                pos0,
                scale,
                q_f32,
                k_base,
                k_head_stride,
                vt_base,
                v_stride,
                gate,
                Some(out),
            )?;
            self.wait(p, out)
        }

        /// Run dense causal GQA FlashAttention-2 with Q8_0 `K` and Q8_0 `V`
        /// (`[H_kv, n_ctx, 136]` per KV head). Writes FP32 pre-gate output `[T, H, 128]` into `out`.
        ///
        /// # Safety
        /// Ensure input pointers cover all rows and strides, keep imported memory live
        /// through completion and provide exclusive storage for the full output tensor.
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn run_gqa_q8(
            &mut self,
            t: usize,
            h: usize,
            h_kv: usize,
            n_kv: usize,
            pos0: usize,
            scale: f32,
            q_f32: *const f32,
            k8_base: *const u8,
            k8_head_stride: usize,
            v8_base: *const u8,
            v8_head_stride: usize,
            out: *mut f32,
        ) -> Result<(), String> {
            self.run_gqa_q8_gated(
                t,
                h,
                h_kv,
                n_kv,
                pos0,
                scale,
                q_f32,
                k8_base,
                k8_head_stride,
                v8_base,
                v8_head_stride,
                None,
                out,
            )
        }

        /// Same as [`Self::run_gqa_q8`], with optional fused `attn_gate * sigmoid` epilogue.
        ///
        /// # Safety
        /// Ensure input pointers cover all rows and strides, keep imported memory live
        /// through completion and provide exclusive storage for the full output tensor.
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn run_gqa_q8_gated(
            &mut self,
            t: usize,
            h: usize,
            h_kv: usize,
            n_kv: usize,
            pos0: usize,
            scale: f32,
            q_f32: *const f32,
            k8_base: *const u8,
            k8_head_stride: usize,
            v8_base: *const u8,
            v8_head_stride: usize,
            gate: Option<VkGateInput>,
            out: *mut f32,
        ) -> Result<(), String> {
            let p = self.submit_gqa_q8(
                0,
                t,
                h,
                h_kv,
                n_kv,
                pos0,
                scale,
                q_f32,
                k8_base,
                k8_head_stride,
                v8_base,
                v8_head_stride,
                gate,
                Some(out),
            )?;
            self.wait(p, out)
        }

        /// Cooperative multi-threaded prepare on `slot` (0 or 1), called ONLY by `ith == 0`
        /// before a barrier. Sets up buffer capacities, optional zero-copy
        /// `VK_EXT_external_memory_host` bindings (with cached `kcache`/`vcache` handle reuse),
        /// and push constants so all `nth` threads can stage any non-imported buffers in parallel
        /// before `mt_submit_slot`.
        ///
        /// When `slot == 1 && share_kv_from_slot0`, `slot 1` shares `slot 0`'s KV buffers (sized
        /// to `n_kv_stride`) for any KV buffer not zero-copy imported, so DualPipe `uB` only needs
        /// to stage `[kv_begin..n_kv)`.
        #[allow(clippy::too_many_arguments)]
        pub(crate) unsafe fn mt_prepare(
            &mut self,
            slot: usize,
            is_q8: bool,
            t: usize,
            h: usize,
            h_kv: usize,
            n_kv: usize,
            n_kv_stride_req: usize,
            pos0: usize,
            scale: f32,
            has_gate: bool,
            share_kv_from_slot0: bool,
            zc_hints: Option<VkMtZeroCopyHints>,
        ) -> Result<(), String> {
            self.mt_prepare_head_range(
                slot,
                is_q8,
                t,
                h,
                h_kv,
                0,
                h_kv,
                n_kv,
                n_kv_stride_req,
                pos0,
                scale,
                has_gate,
                share_kv_from_slot0,
                zc_hints,
            )
        }

        /// Cooperative multi-threaded prepare on `slot` (0 or 1) for a contiguous KV-head subset
        /// `kvh_start .. kvh_start + kvh_count` (within `0..h_kv`), enabling concurrent GPU + CPU
        /// split execution across KV heads (e.g. 5 KV heads on Adreno || 3 KV heads on Oryon).
        #[allow(clippy::too_many_arguments)]
        #[expect(clippy::manual_is_multiple_of)]
        pub(crate) unsafe fn mt_prepare_head_range(
            &mut self,
            slot: usize,
            is_q8: bool,
            t: usize,
            h: usize,
            h_kv: usize,
            kvh_start: usize,
            kvh_count: usize,
            n_kv: usize,
            n_kv_stride_req: usize,
            pos0: usize,
            scale: f32,
            has_gate: bool,
            share_kv_from_slot0: bool,
            zc_hints: Option<VkMtZeroCopyHints>,
        ) -> Result<(), String> {
            if slot >= 2
                || h_kv == 0
                || h == 0
                || h % h_kv != 0
                || t == 0
                || n_kv == 0
                || kvh_count == 0
                || kvh_start
                    .checked_add(kvh_count)
                    .is_none_or(|end| end > h_kv)
            {
                return Err("vk-attn: unsupported shape".into());
            }
            let group = h / h_kv;
            if !super::is_supported_group(group) {
                return Err("vk-attn: unsupported shape".into());
            }
            let (tile_gqa, group_pad, gqa_groups, tile_kind) =
                Self::group_layout(group, is_q8, self.use_q8_dp4a);
            let h_sub_pad = kvh_count * group_pad;
            let grid_y = (h_sub_pad / tile_gqa) as u32;
            let is_full_range = kvh_start == 0 && kvh_count == h_kv;

            if self.slots[slot].in_flight {
                self.wait_slot(slot)?;
            }
            self.destroy_slot_zc_bufs(slot);

            // Attempt zero-copy host pointer imports (cached for kcache/vcache AND persistent `Pf`
            // scratch `qf`/`o`/`gate` so zero `vkAllocateMemory`/`vkFreeMemory` ioctls run per layer).
            let mut zc_q_info: Option<(VkBuffer, VkDeviceSize)> = None;
            let mut zc_k_info: Option<(VkBuffer, VkDeviceSize)> = None;
            let mut zc_v_info: Option<(VkBuffer, VkDeviceSize)> = None;
            let mut zc_out_info: Option<(VkBuffer, VkDeviceSize)> = None;
            let mut zc_gate_info: Option<(VkBuffer, VkDeviceSize)> = None;
            let mut zc_k_stride_kv: usize = 0;
            let mut zc_v_stride: usize = 0;
            let transient_bufs: Vec<VkHostBuf> = Vec::new();

            if self.zerocopy_enabled {
                if let (Some(_ext), Some(hints)) = (self.ext_mem_host, zc_hints) {
                    let scratch_needed = if is_full_range && group_pad == group {
                        usize::from(!hints.q_f32.is_null())
                            + usize::from(!hints.out_f32.is_null())
                            + usize::from(has_gate && hints.gate.is_some())
                    } else {
                        0
                    };
                    let kv_needed = if !is_q8 {
                        usize::from(!hints.k_f16.is_null()) + usize::from(!hints.vt_f16.is_null())
                    } else {
                        0
                    };
                    self.ensure_host_import_cache_headroom(scratch_needed, kv_needed);
                    let q_bytes = t * h * VK_ATTN_HD * 4;
                    if is_full_range && group_pad == group {
                        if !hints.q_f32.is_null() {
                            zc_q_info =
                                self.get_or_import_scratch_host_buf(hints.q_f32.cast(), q_bytes);
                        }
                        if !hints.out_f32.is_null() {
                            zc_out_info =
                                self.get_or_import_scratch_host_buf(hints.out_f32.cast(), q_bytes);
                        }
                        if has_gate {
                            if let Some(gi) = hints.gate {
                                if !gi.ptr.is_null()
                                    && gi.head_stride == VK_ATTN_HD
                                    && gi.tok_stride == h * VK_ATTN_HD
                                {
                                    zc_gate_info =
                                        self.get_or_import_scratch_host_buf(gi.ptr.cast(), q_bytes);
                                }
                            }
                        }
                    }
                    if !is_q8 {
                        if !hints.k_f16.is_null() {
                            if let Some(kb) =
                                Self::f16_k_import_bytes(kvh_count, hints.k_head_stride, n_kv)
                            {
                                let k_ptr = hints.k_f16.add(kvh_start * hints.k_head_stride);
                                if let Some(info) = self.get_or_import_kv_host_buf(k_ptr.cast(), kb)
                                {
                                    zc_k_info = Some(info);
                                    zc_k_stride_kv = hints.k_head_stride / VK_ATTN_HD;
                                }
                            }
                        }
                        if !hints.vt_f16.is_null() {
                            if let Some(vb) =
                                Self::f16_v_import_bytes(kvh_count, hints.v_stride, n_kv)
                            {
                                let vt_ptr =
                                    hints.vt_f16.add(kvh_start * VK_ATTN_HD * hints.v_stride);
                                if let Some(info) =
                                    self.get_or_import_kv_host_buf(vt_ptr.cast(), vb)
                                {
                                    zc_v_info = Some(info);
                                    zc_v_stride = hints.v_stride;
                                }
                            }
                        }
                    }
                }
            }

            // Persistent append-only split-Q8 KV staging (full-head dispatches: FullGpu & TokenSplit).
            let persist_q8 = if is_q8 && is_full_range {
                if let Some(hints) = zc_hints {
                    if !hints.k8_base.is_null() && !hints.v8_base.is_null() {
                        self.prepare_persist_q8_layer(
                            slot,
                            hints.k8_base as usize,
                            hints.v8_base as usize,
                            hints.kv_gen,
                            h_kv,
                            pos0,
                            n_kv,
                            n_kv_stride_req,
                        )?
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            let persist_q8_key = persist_q8.map(|(k, _, _)| k);
            let persist_kv_begin = persist_q8.map_or(0, |(_, b, _)| b);

            let both_kv_zc = zc_k_info.is_some() && zc_v_info.is_some();
            let use_shared =
                slot == 1 && share_kv_from_slot0 && !both_kv_zc && persist_q8_key.is_none();
            let mut shared_kvh_staged = 0usize;
            let n_kv_stride = if let Some((_, _, p_stride)) = persist_q8 {
                p_stride
            } else if use_shared {
                if self.slots[0].mt_kvh_start != kvh_start || self.slots[0].mt_kvh_cap < kvh_count {
                    for hb in transient_bufs {
                        hb.destroy(&self.f, self.dev);
                    }
                    return Err("vk-attn: slot0 shared KV head range mismatch".into());
                }
                shared_kvh_staged = self.slots[0].mt_kvh_count.min(kvh_count);
                let s0_stride = self.slots[0].last_kv_stride;
                let need = if !is_q8 || self.use_q8_dp4a {
                    (n_kv + 63) & !63
                } else {
                    n_kv
                };
                if s0_stride < need {
                    for hb in transient_bufs {
                        hb.destroy(&self.f, self.dev);
                    }
                    return Err("vk-attn: slot0 shared KV stride too small".into());
                }
                s0_stride
            } else {
                let base = n_kv_stride_req.max(n_kv);
                if !is_q8 || self.use_q8_dp4a {
                    (base + 63) & !63
                } else {
                    base
                }
            };

            let need_kv_staging = !use_shared && !both_kv_zc && persist_q8_key.is_none();
            // When slot 0 starts at head 0 (including hybrid GPU+CPU uA splits), size slot 0's KV
            // staging bank to full `h_kv` so slot 1 (`uB`) can share the GPU-staged `0..gpu_kvh_a`
            // heads and only stage `gpu_kvh_a..h_kv` + `[p0+n_a..p0+n)`.
            let kv_alloc_heads = if slot == 0 && kvh_start == 0 {
                h_kv
            } else {
                kvh_count
            };
            let need_q14 = is_q8 && self.use_q8_dp4a;
            if let Err(e) = self.ensure_slot_capacity(
                slot,
                t,
                h_sub_pad,
                kv_alloc_heads,
                n_kv_stride,
                need_kv_staging,
                need_q14,
            ) {
                for hb in transient_bufs {
                    hb.destroy(&self.f, self.dev);
                }
                return Err(e);
            }

            let any_zc = zc_q_info.is_some()
                || zc_k_info.is_some()
                || zc_v_info.is_some()
                || zc_out_info.is_some()
                || zc_gate_info.is_some()
                || persist_q8_key.is_some();
            if any_zc {
                let s = &self.slots[slot];
                let kv_slot = if use_shared { &self.slots[0] } else { s };
                let (pk_buf, pks_buf, pv_buf, pvs_buf) = if let Some(pk) = persist_q8_key {
                    let pl = &self.persist_q8_layers[&pk];
                    (&pl.buf_k, &pl.buf_ks, &pl.buf_v, &pl.buf_vs)
                } else {
                    (
                        &kv_slot.buf_k,
                        &kv_slot.buf_ks,
                        &kv_slot.buf_v,
                        &kv_slot.buf_vs,
                    )
                };
                let bi = |zc: Option<(VkBuffer, VkDeviceSize)>,
                          fallback: &VkBuf|
                 -> VkDescriptorBufferInfo {
                    if let Some((buffer, range)) = zc {
                        VkDescriptorBufferInfo {
                            buffer,
                            offset: 0,
                            range,
                        }
                    } else {
                        Self::buf_info(fallback)
                    }
                };
                if !is_q8 {
                    let bis = [
                        bi(zc_q_info, &s.buf_q),
                        bi(zc_k_info, &kv_slot.buf_k),
                        bi(zc_v_info, &kv_slot.buf_v),
                        bi(zc_out_info, &s.buf_out),
                        bi(zc_gate_info, &s.buf_gate),
                    ];
                    self.update_f16_dset(s.dset_f16_zc, &bis);
                } else if self.use_q8_dp4a {
                    if zc_q_info.is_some() {
                        let bis_q14 = [bi(zc_q_info, &s.buf_q), Self::buf_info(&s.buf_q14)];
                        self.update_q14_dset(s.dset_q14_zc, &bis_q14);
                    }
                    if zc_out_info.is_some() || zc_gate_info.is_some() || persist_q8_key.is_some() {
                        let bis = [
                            Self::buf_info(&s.buf_q14),
                            Self::buf_info(pk_buf),
                            Self::buf_info(pks_buf),
                            Self::buf_info(pv_buf),
                            Self::buf_info(pvs_buf),
                            bi(zc_out_info, &s.buf_out),
                            bi(zc_gate_info, &s.buf_gate),
                        ];
                        self.update_q8_dset(s.dset_q8_zc, &bis);
                    }
                } else {
                    let bis = [
                        bi(zc_q_info, &s.buf_q),
                        Self::buf_info(pk_buf),
                        Self::buf_info(pks_buf),
                        Self::buf_info(pv_buf),
                        Self::buf_info(pvs_buf),
                        bi(zc_out_info, &s.buf_out),
                        bi(zc_gate_info, &s.buf_gate),
                    ];
                    self.update_q8_dset(s.dset_q8_zc, &bis);
                }
            }

            let bq = Self::token_tile_bq(is_q8, self.use_q8_dp4a, tile_kind);
            let n_grp = t.div_ceil(bq) as u32;
            let pc = if !is_q8 {
                let has_gate_bit = if has_gate { 0x8000_0000u32 } else { 0u32 };
                let k_stride_eff = if zc_k_info.is_some() {
                    zc_k_stride_kv
                } else {
                    n_kv_stride
                };
                let v_stride_eff = if zc_v_info.is_some() {
                    zc_v_stride
                } else {
                    n_kv_stride
                };
                PushConstants {
                    t: t as u32,
                    h: h_sub_pad as u32,
                    n_kv: n_kv as u32,
                    pos0: pos0 as u32,
                    scale,
                    pad0: (v_stride_eff / 4) as u32,
                    pad1: (k_stride_eff as u32) | has_gate_bit,
                    pad2: gqa_groups,
                }
            } else {
                PushConstants {
                    t: t as u32,
                    h: h_sub_pad as u32,
                    n_kv: n_kv as u32,
                    pos0: pos0 as u32,
                    scale,
                    pad0: n_kv_stride as u32,
                    pad1: u32::from(has_gate),
                    pad2: gqa_groups,
                }
            };
            let s = &mut self.slots[slot];
            s.mt_pc = pc;
            s.mt_is_q8 = is_q8;
            s.mt_tile = tile_kind;
            s.mt_kvh_start = kvh_start;
            s.mt_kvh_count = kvh_count;
            s.mt_kvh_cap = kv_alloc_heads;
            s.mt_shared_kvh_staged = shared_kvh_staged;
            s.mt_shared_kv = use_shared;
            s.mt_use_zc_dset = any_zc;
            s.mt_zc_q = zc_q_info.is_some();
            s.mt_zc_k = zc_k_info.is_some();
            s.mt_zc_v = zc_v_info.is_some();
            s.mt_zc_out = zc_out_info.is_some();
            s.mt_zc_gate = zc_gate_info.is_some();
            s.mt_zc_bufs = transient_bufs;
            s.mt_persist_q8_key = persist_q8_key;
            s.mt_persist_kv_begin = persist_kv_begin;
            s.mt_persist_kv_end = n_kv;
            s.mt_n_grp = n_grp;
            s.mt_grid_y = grid_y;
            s.last_kv_stride = n_kv_stride;
            Ok(())
        }

        /// Cooperative multi-threaded staging for F16 `K` / `V^T`, `Q`, and optional `gate`.
        /// Skips any buffer already zero-copy imported by `mt_prepare`.
        /// Safe to call concurrently from all `0..nth` threads after `mt_prepare` + barrier.
        #[allow(clippy::too_many_arguments)]
        pub(crate) unsafe fn mt_stage_f16_vt(
            &self,
            slot: usize,
            t: usize,
            h: usize,
            h_kv: usize,
            kv_begin: usize,
            n_kv: usize,
            q_f32: *const f32,
            k_base: *const u16,
            k_head_stride: usize,
            vt_base: *const u16,
            v_stride: usize,
            gate: Option<VkGateInput>,
            ith: usize,
            nth: usize,
        ) {
            self.mt_stage_f16_vt_heads(
                slot,
                t,
                h,
                h_kv,
                0,
                h_kv,
                kv_begin,
                n_kv,
                q_f32,
                k_base,
                k_head_stride,
                vt_base,
                v_stride,
                gate,
                ith,
                nth,
            );
        }

        /// Cooperative multi-threaded staging for F16 `K` / `V^T`, `Q`, and optional `gate` over
        /// KV-head subset `kvh_start .. kvh_start + kvh_count`.
        #[allow(clippy::too_many_arguments)]
        pub(crate) unsafe fn mt_stage_f16_vt_heads(
            &self,
            slot: usize,
            t: usize,
            h: usize,
            h_kv: usize,
            kvh_start: usize,
            kvh_count: usize,
            kv_begin: usize,
            n_kv: usize,
            q_f32: *const f32,
            k_base: *const u16,
            k_head_stride: usize,
            vt_base: *const u16,
            v_stride: usize,
            gate: Option<VkGateInput>,
            ith: usize,
            nth: usize,
        ) {
            let group = h / h_kv;
            let (_, group_pad, _, _) = Self::group_layout(group, false, self.use_q8_dp4a);
            let s = &self.slots[slot];
            let kv_slot = if s.mt_shared_kv { &self.slots[0] } else { s };
            let n_kv_stride = s.last_kv_stride;
            let n_kv_pad = (n_kv + 63) & !63;
            if !s.mt_zc_q {
                Self::stage_q_head_range(
                    q_f32,
                    s.buf_q.ptr as *mut f32,
                    t,
                    h,
                    h_kv,
                    kvh_start,
                    kvh_count,
                    group,
                    group_pad,
                    ith,
                    nth,
                );
            }
            if let Some(gi) = gate {
                if !s.mt_zc_gate {
                    Self::stage_gate_head_range(
                        gi,
                        s.buf_gate.ptr as *mut f32,
                        t,
                        h,
                        h_kv,
                        kvh_start,
                        kvh_count,
                        group,
                        group_pad,
                        ith,
                        nth,
                    );
                }
            }
            let split_shared = s.mt_shared_kv && kv_begin > 0 && s.mt_shared_kvh_staged < kvh_count;
            if !s.mt_zc_k {
                if split_shared {
                    let sh = s.mt_shared_kvh_staged;
                    if sh > 0 {
                        Self::stage_k_f16_range(
                            k_base.add(kvh_start * k_head_stride),
                            k_head_stride,
                            kv_slot.buf_k.ptr as *mut u16,
                            sh,
                            kv_begin,
                            n_kv,
                            n_kv_stride,
                            n_kv_pad,
                            ith,
                            nth,
                        );
                    }
                    Self::stage_k_f16_range(
                        k_base.add((kvh_start + sh) * k_head_stride),
                        k_head_stride,
                        (kv_slot.buf_k.ptr as *mut u16).add(sh * n_kv_stride * VK_ATTN_HD),
                        kvh_count - sh,
                        0,
                        n_kv,
                        n_kv_stride,
                        n_kv_pad,
                        ith,
                        nth,
                    );
                } else {
                    Self::stage_k_f16_range(
                        k_base.add(kvh_start * k_head_stride),
                        k_head_stride,
                        kv_slot.buf_k.ptr as *mut u16,
                        kvh_count,
                        kv_begin,
                        n_kv,
                        n_kv_stride,
                        n_kv_pad,
                        ith,
                        nth,
                    );
                }
            }
            if !s.mt_zc_v {
                if split_shared {
                    let sh = s.mt_shared_kvh_staged;
                    if sh > 0 {
                        Self::stage_v_f16_range(
                            vt_base.add(kvh_start * VK_ATTN_HD * v_stride),
                            v_stride,
                            kv_slot.buf_v.ptr as *mut u16,
                            sh,
                            kv_begin,
                            n_kv,
                            n_kv_stride,
                            n_kv_pad,
                            ith,
                            nth,
                        );
                    }
                    Self::stage_v_f16_range(
                        vt_base.add((kvh_start + sh) * VK_ATTN_HD * v_stride),
                        v_stride,
                        (kv_slot.buf_v.ptr as *mut u16).add(sh * VK_ATTN_HD * n_kv_stride),
                        kvh_count - sh,
                        0,
                        n_kv,
                        n_kv_stride,
                        n_kv_pad,
                        ith,
                        nth,
                    );
                } else {
                    Self::stage_v_f16_range(
                        vt_base.add(kvh_start * VK_ATTN_HD * v_stride),
                        v_stride,
                        kv_slot.buf_v.ptr as *mut u16,
                        kvh_count,
                        kv_begin,
                        n_kv,
                        n_kv_stride,
                        n_kv_pad,
                        ith,
                        nth,
                    );
                }
            }
        }

        /// Cooperative multi-threaded staging for Q8_0 `K` / `V`, `Q`, and optional `gate`.
        /// Safe to call concurrently from all `0..nth` threads after `mt_prepare` + barrier.
        #[allow(clippy::too_many_arguments)]
        pub(crate) unsafe fn mt_stage_q8(
            &self,
            slot: usize,
            t: usize,
            h: usize,
            h_kv: usize,
            kv_begin: usize,
            n_kv: usize,
            q_f32: *const f32,
            k8_base: *const u8,
            k8_head_stride: usize,
            v8_base: *const u8,
            v8_head_stride: usize,
            gate: Option<VkGateInput>,
            ith: usize,
            nth: usize,
        ) {
            self.mt_stage_q8_heads(
                slot,
                t,
                h,
                h_kv,
                0,
                h_kv,
                kv_begin,
                n_kv,
                q_f32,
                k8_base,
                k8_head_stride,
                v8_base,
                v8_head_stride,
                gate,
                ith,
                nth,
            );
        }

        /// Cooperative multi-threaded staging for Q8_0 `K` / `V`, `Q`, and optional `gate` over
        /// KV-head subset `kvh_start .. kvh_start + kvh_count`.
        #[allow(clippy::too_many_arguments)]
        pub(crate) unsafe fn mt_stage_q8_heads(
            &self,
            slot: usize,
            t: usize,
            h: usize,
            h_kv: usize,
            kvh_start: usize,
            kvh_count: usize,
            kv_begin: usize,
            n_kv: usize,
            q_f32: *const f32,
            k8_base: *const u8,
            k8_head_stride: usize,
            v8_base: *const u8,
            v8_head_stride: usize,
            gate: Option<VkGateInput>,
            ith: usize,
            nth: usize,
        ) {
            let group = h / h_kv;
            let (_, group_pad, _, _) = Self::group_layout(group, true, self.use_q8_dp4a);
            let s = &self.slots[slot];
            let kv_slot = if s.mt_shared_kv { &self.slots[0] } else { s };
            let kv_stride = s.last_kv_stride;
            let kv_pad = if self.use_q8_dp4a {
                (n_kv + 63) & !63
            } else {
                n_kv
            };
            if !s.mt_zc_q {
                Self::stage_q_head_range(
                    q_f32,
                    s.buf_q.ptr as *mut f32,
                    t,
                    h,
                    h_kv,
                    kvh_start,
                    kvh_count,
                    group,
                    group_pad,
                    ith,
                    nth,
                );
            }
            if let Some(gi) = gate {
                if !s.mt_zc_gate {
                    Self::stage_gate_head_range(
                        gi,
                        s.buf_gate.ptr as *mut f32,
                        t,
                        h,
                        h_kv,
                        kvh_start,
                        kvh_count,
                        group,
                        group_pad,
                        ith,
                        nth,
                    );
                }
            }
            if let Some(pk) = s.mt_persist_q8_key {
                let pl = &self.persist_q8_layers[&pk];
                Self::stage_kv_q8_range(
                    k8_base.add(kvh_start * k8_head_stride),
                    k8_head_stride,
                    v8_base.add(kvh_start * v8_head_stride),
                    v8_head_stride,
                    pl.buf_k.ptr as *mut u8,
                    pl.buf_ks.ptr as *mut u16,
                    pl.buf_v.ptr as *mut u8,
                    pl.buf_vs.ptr as *mut u16,
                    kvh_count,
                    s.mt_persist_kv_begin,
                    n_kv,
                    kv_stride,
                    kv_pad,
                    ith,
                    nth,
                );
                return;
            }
            let split_shared = s.mt_shared_kv && kv_begin > 0 && s.mt_shared_kvh_staged < kvh_count;
            if split_shared {
                let sh = s.mt_shared_kvh_staged;
                if sh > 0 {
                    Self::stage_kv_q8_range(
                        k8_base.add(kvh_start * k8_head_stride),
                        k8_head_stride,
                        v8_base.add(kvh_start * v8_head_stride),
                        v8_head_stride,
                        kv_slot.buf_k.ptr as *mut u8,
                        kv_slot.buf_ks.ptr as *mut u16,
                        kv_slot.buf_v.ptr as *mut u8,
                        kv_slot.buf_vs.ptr as *mut u16,
                        sh,
                        kv_begin,
                        n_kv,
                        kv_stride,
                        kv_pad,
                        ith,
                        nth,
                    );
                }
                Self::stage_kv_q8_range(
                    k8_base.add((kvh_start + sh) * k8_head_stride),
                    k8_head_stride,
                    v8_base.add((kvh_start + sh) * v8_head_stride),
                    v8_head_stride,
                    (kv_slot.buf_k.ptr as *mut u8).add(sh * kv_stride * VK_ATTN_HD),
                    (kv_slot.buf_ks.ptr as *mut u16).add(sh * kv_stride * Q8_0_NBLK),
                    (kv_slot.buf_v.ptr as *mut u8).add(sh * kv_stride * VK_ATTN_HD),
                    (kv_slot.buf_vs.ptr as *mut u16).add(sh * kv_stride * Q8_0_NBLK),
                    kvh_count - sh,
                    0,
                    n_kv,
                    kv_stride,
                    kv_pad,
                    ith,
                    nth,
                );
            } else {
                Self::stage_kv_q8_range(
                    k8_base.add(kvh_start * k8_head_stride),
                    k8_head_stride,
                    v8_base.add(kvh_start * v8_head_stride),
                    v8_head_stride,
                    kv_slot.buf_k.ptr as *mut u8,
                    kv_slot.buf_ks.ptr as *mut u16,
                    kv_slot.buf_v.ptr as *mut u8,
                    kv_slot.buf_vs.ptr as *mut u16,
                    kvh_count,
                    kv_begin,
                    n_kv,
                    kv_stride,
                    kv_pad,
                    ith,
                    nth,
                );
            }
        }

        /// Non-blocking submit for a prepared + staged slot, called ONLY by `ith == 0` after
        /// the staging barrier.
        pub(crate) unsafe fn mt_submit_slot(&mut self, slot: usize) -> Result<(), String> {
            let s = &self.slots[slot];
            let pc = s.mt_pc;
            let n_grp = s.mt_n_grp;
            let grid_y = s.mt_grid_y;
            if !s.mt_is_q8 {
                let ds = if s.mt_use_zc_dset {
                    s.dset_f16_zc
                } else if s.mt_shared_kv {
                    s.dset_f16_shared
                } else {
                    s.dset_f16
                };
                let p = match s.mt_tile {
                    GqaTileKind::Gqa16 => self.pipe_f16_gqa16,
                    GqaTileKind::Gqa6 => self.pipe_f16_gqa6,
                    GqaTileKind::Gqa8 => self.pipe_f16,
                };
                self.submit_slot(slot, p, self.pl_f16, ds, &pc, n_grp, grid_y)
            } else if self.use_q8_dp4a {
                let dset_q14 = if s.mt_zc_q { s.dset_q14_zc } else { s.dset_q14 };
                let dset_attn = if s.mt_zc_out || s.mt_zc_gate || s.mt_persist_q8_key.is_some() {
                    s.dset_q8_zc
                } else if s.mt_shared_kv {
                    s.dset_q8_shared
                } else {
                    s.dset_q8_dp4a
                };
                let pipe = match s.mt_tile {
                    GqaTileKind::Gqa6 => self.pipe_q8_gqa6,
                    GqaTileKind::Gqa8 | GqaTileKind::Gqa16 => self.pipe_q8,
                };
                let persist_upd = s.mt_persist_q8_key.map(|k| (k, s.mt_persist_kv_end));
                let res =
                    self.submit_slot_q8_2pass(slot, dset_q14, pipe, dset_attn, &pc, n_grp, grid_y);
                if let Some((pk, end)) = persist_upd {
                    if let Some(pl) = self.persist_q8_layers.get_mut(&pk) {
                        if res.is_ok() {
                            pl.valid_pos = end;
                        } else {
                            pl.valid_pos = 0;
                        }
                    }
                }
                res
            } else {
                let ds = if s.mt_use_zc_dset {
                    s.dset_q8_zc
                } else if s.mt_shared_kv {
                    s.dset_q8_shared
                } else {
                    s.dset_q8
                };
                let persist_upd = s.mt_persist_q8_key.map(|k| (k, s.mt_persist_kv_end));
                let res = self.submit_slot(slot, self.pipe_q8, self.pl_q8, ds, &pc, n_grp, grid_y);
                if let Some((pk, end)) = persist_upd {
                    if let Some(pl) = self.persist_q8_layers.get_mut(&pk) {
                        if res.is_ok() {
                            pl.valid_pos = end;
                        } else {
                            pl.valid_pos = 0;
                        }
                    }
                }
                res
            }
        }

        /// Cooperative multi-threaded output copy from `slots[slot].buf_out` into `out_dst`.
        /// Skips copying when `out_dst` was zero-copy imported directly into `slot`.
        /// Safe to call concurrently from all `0..nth` threads after `wait_slot` + barrier.
        #[allow(clippy::too_many_arguments)]
        pub(crate) unsafe fn mt_copy_out_slot(
            &self,
            slot: usize,
            t: usize,
            h: usize,
            h_kv: usize,
            out_dst: *mut f32,
            ith: usize,
            nth: usize,
        ) {
            self.mt_copy_out_heads(slot, t, h, h_kv, 0, h_kv, out_dst, ith, nth);
        }

        /// Cooperative multi-threaded output copy from `slots[slot].buf_out` into `out_dst` for
        /// KV-head subset `kvh_start .. kvh_start + kvh_count` (leaving other heads untouched).
        #[allow(clippy::too_many_arguments)]
        pub(crate) unsafe fn mt_copy_out_heads(
            &self,
            slot: usize,
            t: usize,
            h: usize,
            h_kv: usize,
            kvh_start: usize,
            kvh_count: usize,
            out_dst: *mut f32,
            ith: usize,
            nth: usize,
        ) {
            let s = &self.slots[slot];
            if s.mt_zc_out {
                return;
            }
            let group = h / h_kv;
            let (_, group_pad, _, _) = Self::group_layout(group, s.mt_is_q8, self.use_q8_dp4a);
            Self::copy_out_head_range(
                s.buf_out.ptr as *const f32,
                out_dst,
                t,
                h,
                h_kv,
                kvh_start,
                kvh_count,
                group,
                group_pad,
                ith,
                nth,
            );
        }

        // ------------------------------------------------ Split-KV Speculative Verify (`T=1..=16`)

        #[inline]
        fn verify_n_splits(pos0: usize, h_kv: usize) -> usize {
            let max_s = (pos0 / 128).clamp(1, 32);
            let want = if h_kv <= 2 { 32 } else { 16 };
            want.min(max_s).max(1)
        }

        #[inline]
        fn h2f_scalar(h: u16) -> f32 {
            let s = ((h as u32) & 0x8000) << 16;
            let e = ((h >> 10) & 0x1f) as u32;
            let m = (h & 0x3ff) as u32;
            if e == 0 {
                if m == 0 {
                    return f32::from_bits(s);
                }
                let v = (m as f32) * (1.0 / 16_777_216.0);
                return if s != 0 { -v } else { v };
            }
            if e == 31 {
                return f32::from_bits(s | 0x7f80_0000 | (m << 13));
            }
            f32::from_bits(s | ((e + 112) << 23) | (m << 13))
        }

        #[inline]
        unsafe fn deq_q8_row_128(src: *const u8, dst: &mut [f32; VK_ATTN_HD]) {
            for bi in 0..Q8_0_NBLK {
                let bp = src.add(bi * Q8_0_BLK_BYTES);
                let d = Self::h2f_scalar(u16::from_le_bytes([*bp, *bp.add(1)]));
                let q = bp.add(2);
                for j in 0..32 {
                    dst[bi * 32 + j] = (*q.add(j) as i8) as f32 * d;
                }
            }
        }

        unsafe fn ensure_verify_capacity(
            &mut self,
            t: usize,
            h: usize,
            h_kv: usize,
            n_splits: usize,
            kv_stride: usize,
            need_kv: bool,
        ) -> Result<(), String> {
            if self.slots[0].in_flight {
                self.wait_slot(0)?;
            }
            if self.slots[1].in_flight && self.slots[1].mt_shared_kv {
                self.wait_slot(1)?;
            }
            let kv_pad = (kv_stride + 63) & !63;
            let q_need = (t * h * VK_ATTN_HD * 4) as VkDeviceSize;
            let part_need = (n_splits * t * h * VK_ATTN_HD * 4) as VkDeviceSize;
            let ml_need = (n_splits * t * h * 2 * 4) as VkDeviceSize;
            let kv_need = (h_kv * kv_pad * VK_ATTN_HD * 2) as VkDeviceSize;
            let ks_need = (h_kv * kv_pad * Q8_0_NBLK * 2) as VkDeviceSize;
            let mut changed = false;
            macro_rules! grow0 {
                ($field:ident, $need:expr) => {
                    if self.slots[0].$field.size < $need {
                        let new_sz = ($need * 3 / 2).max(4096);
                        let nb = VkBuf::new(&self.f, self.dev, self.mem_idx, new_sz)?;
                        self.slots[0].$field.destroy(&self.f, self.dev);
                        self.slots[0].$field = nb;
                        changed = true;
                    }
                };
            }
            grow0!(buf_q, q_need);
            grow0!(buf_out, part_need);
            grow0!(buf_gate, ml_need);
            if need_kv {
                grow0!(buf_k, kv_need);
                grow0!(buf_v, kv_need);
                grow0!(buf_ks, ks_need);
                grow0!(buf_vs, ks_need);
            }
            if changed {
                self.update_slot_descriptors(0);
                self.update_shared_descriptors();
            }
            Ok(())
        }

        // Both views alias the same read-only allocation. Bind as uint for
        // payloads and f16 for scales, preserving the existing pipeline layout.
        unsafe fn bind_packed_verify(&self, k: VkDescriptorBufferInfo, v: VkDescriptorBufferInfo) {
            let s = &self.slots[0];
            self.update_q8_dset(
                s.dset_q8_zc,
                &[
                    Self::buf_info(&s.buf_q),
                    k,
                    k,
                    v,
                    v,
                    Self::buf_info(&s.buf_out),
                    Self::buf_info(&s.buf_gate),
                ],
            );
        }

        /// Prepare slot 0 for Split-KV speculative verify over prefix `[0..pos0)`.
        /// Called ONLY by `ith == 0` before a barrier.
        ///
        /// Packed hints must cover both full layers until host range eviction.
        /// When `!is_q8` and `kv_hints` provides page-aligned `(k_base, k_head_stride, vt_base,
        /// v_stride)` on an ICD exposing `VK_EXT_external_memory_host`, reuses cached `VkHostBuf`
        /// handles for `kcache`/`vcache` to eliminate per-step KV staging copies.
        #[allow(clippy::too_many_arguments)]
        #[expect(clippy::manual_is_multiple_of)]
        pub(crate) unsafe fn mt_verify_prepare(
            &mut self,
            is_q8: bool,
            t: usize,
            h: usize,
            h_kv: usize,
            pos0: usize,
            scale: f32,
            kv_hints: Option<super::VerifyKv>,
        ) -> Result<(), String> {
            if matches!(kv_hints, Some(super::VerifyKv::Packed(_, _, _, hd)) if hd != super::VK_ATTN_HD)
            {
                return Err("vk-attn verify: packed KV requires head dimension 128".into());
            }
            if !is_q8 && self.pipe_verify_f16 == 0 {
                return Err("vk-attn verify: shaderFloat16 unavailable".into());
            }
            if t == 0 || t > 16 || h_kv == 0 || h == 0 || h % h_kv != 0 || pos0 == 0 {
                return Err("vk-attn verify: unsupported shape".into());
            }
            let group = h / h_kv;
            if !super::is_supported_group(group) {
                return Err("vk-attn verify: unsupported GQA group".into());
            }
            if self.slots[0].in_flight {
                self.wait_slot(0)?;
            }
            self.destroy_slot_zc_bufs(0);

            let mut zc_k_info: Option<(VkBuffer, VkDeviceSize)> = None;
            let mut zc_v_info: Option<(VkBuffer, VkDeviceSize)> = None;
            let mut zc_k_stride_kv: usize = 0;
            let mut zc_v_stride: usize = 0;
            if !is_q8 && self.zerocopy_enabled && self.ext_mem_host.is_some() {
                if let Some(super::VerifyKv::F16(k_base, k_head_stride, vt_base, v_stride)) =
                    kv_hints
                {
                    let kv_needed =
                        usize::from(!k_base.is_null()) + usize::from(!vt_base.is_null());
                    self.ensure_host_import_cache_headroom(0, kv_needed);
                    if !k_base.is_null() {
                        if let Some(kb) = Self::f16_k_import_bytes(h_kv, k_head_stride, pos0) {
                            if let Some(info) = self.get_or_import_kv_host_buf(k_base.cast(), kb) {
                                zc_k_info = Some(info);
                                zc_k_stride_kv = k_head_stride / VK_ATTN_HD;
                            }
                        }
                    }
                    if !vt_base.is_null() {
                        if let Some(vb) = Self::f16_v_import_bytes(h_kv, v_stride, pos0) {
                            if let Some(info) = self.get_or_import_kv_host_buf(vt_base.cast(), vb) {
                                zc_v_info = Some(info);
                                zc_v_stride = v_stride;
                            }
                        }
                    }
                }
            }

            let n_splits = Self::verify_n_splits(pos0, h_kv);
            let split_len = pos0.div_ceil(n_splits).div_ceil(16) * 16;
            let kv_stride = (pos0 + 63) & !63;
            // KV8 has one shared stride. Fall back as a pair for partial imports.
            let packed = if is_q8
                && self.packed_verify.is_some()
                && self.zerocopy_enabled
                && self.ext_mem_host.is_some()
            {
                kv_hints.and_then(|hint| {
                    let super::VerifyKv::Packed(k, v, rows, _) = hint else {
                        return None;
                    };
                    let bytes = rows.checked_mul(h_kv)?.checked_mul(Q8_0_ROW_BYTES)?;
                    // Vulkan guarantees at least 128 MiB per storage descriptor.
                    if rows < pos0 || bytes > 128 << 20 {
                        return None;
                    }
                    self.ensure_host_import_cache_headroom(0, 2);
                    let key = (k as usize, bytes);
                    let cached = self.kv_host_cache.contains_key(&key);
                    let (buffer, range) = self.get_or_import_kv_host_buf(k.cast(), bytes)?;
                    let ki = VkDescriptorBufferInfo {
                        buffer,
                        range,
                        offset: 0,
                    };
                    let Some((buffer, range)) = self.get_or_import_kv_host_buf(v.cast(), bytes)
                    else {
                        // An older mapping may still be in use by another slot.
                        if !cached {
                            if let Some(hb) = self.kv_host_cache.remove(&key) {
                                hb.destroy(&self.f, self.dev);
                            }
                        }
                        return None;
                    };
                    Some((
                        ki,
                        VkDescriptorBufferInfo {
                            buffer,
                            range,
                            offset: 0,
                        },
                        rows,
                    ))
                })
            } else {
                None
            };
            let need_kv_staging = packed.is_none() && (zc_k_info.is_none() || zc_v_info.is_none());
            self.ensure_verify_capacity(t, h, h_kv, n_splits, kv_stride, need_kv_staging)?;

            let any_zc = !is_q8 && (zc_k_info.is_some() || zc_v_info.is_some());
            if any_zc {
                let s = &self.slots[0];
                let bi = |zc: Option<(VkBuffer, VkDeviceSize)>,
                          fallback: &VkBuf|
                 -> VkDescriptorBufferInfo {
                    if let Some((buffer, range)) = zc {
                        VkDescriptorBufferInfo {
                            buffer,
                            offset: 0,
                            range,
                        }
                    } else {
                        Self::buf_info(fallback)
                    }
                };
                let bis = [
                    Self::buf_info(&s.buf_q),
                    bi(zc_k_info, &s.buf_k),
                    bi(zc_v_info, &s.buf_v),
                    Self::buf_info(&s.buf_out),
                    Self::buf_info(&s.buf_gate),
                ];
                self.update_f16_dset(s.dset_f16_zc, &bis);
            }

            let kv_stride = if let Some((k, v, rows)) = packed {
                self.bind_packed_verify(k, v);
                rows
            } else {
                kv_stride
            };
            let total_gcols = t * group;
            let grid_z = total_gcols.div_ceil(16) as u32;
            let pc = if !is_q8 {
                let k_stride_eff = if zc_k_info.is_some() {
                    zc_k_stride_kv
                } else {
                    kv_stride
                };
                let v_stride_eff = if zc_v_info.is_some() {
                    zc_v_stride
                } else {
                    kv_stride
                };
                PushConstants {
                    t: t as u32,
                    h: h as u32,
                    n_kv: pos0 as u32,
                    pos0: split_len as u32,
                    scale,
                    pad0: k_stride_eff as u32,
                    pad1: group as u32,
                    pad2: (v_stride_eff / 4) as u32,
                }
            } else {
                PushConstants {
                    t: t as u32,
                    h: h as u32,
                    n_kv: pos0 as u32,
                    pos0: split_len as u32,
                    scale,
                    pad0: kv_stride as u32,
                    pad1: group as u32,
                    pad2: n_splits as u32,
                }
            };
            let s = &mut self.slots[0];
            s.mt_pc = pc;
            s.mt_is_q8 = is_q8;
            s.mt_tile = GqaTileKind::Gqa8;
            s.mt_shared_kv = false;
            s.mt_use_zc_dset = any_zc || packed.is_some();
            s.mt_zc_q = false;
            s.mt_zc_k = zc_k_info.is_some() || packed.is_some();
            s.mt_zc_v = zc_v_info.is_some() || packed.is_some();
            s.mt_zc_out = false;
            s.mt_zc_gate = false;
            s.mt_n_grp = n_splits as u32;
            s.mt_grid_y = h_kv as u32;
            s.mt_grid_z = grid_z;
            s.last_kv_stride = kv_stride;
            s.verify_n_splits = n_splits;
            s.verify_t = t;
            s.verify_h = h;
            s.verify_h_kv = h_kv;
            s.verify_pos0 = pos0;
            s.verify_scale = scale;
            s.verify_is_q8 = is_q8;
            Ok(())
        }

        /// Copy one `(ln, h)` exact FP32 query vector (`128` floats) into slot 0's `buf_q`.
        /// Safe to call concurrently from different threads owning disjoint `h` ranges.
        #[inline]
        pub(crate) unsafe fn mt_verify_stage_q_head(
            &self,
            ln: usize,
            hi: usize,
            q_head_f32: *const f32,
        ) {
            let s = &self.slots[0];
            let h = s.verify_h;
            let dst = (s.buf_q.ptr as *mut f32).add((ln * h + hi) * VK_ATTN_HD);
            std::ptr::copy_nonoverlapping(q_head_f32, dst, VK_ATTN_HD);
        }

        /// Cooperative MT staging of F16 prefix `K[0..pos0)` and `V^T[0..pos0)` into slot 0.
        /// Skips copying any KV buffer already zero-copy imported by `mt_verify_prepare`.
        #[allow(clippy::too_many_arguments)]
        pub(crate) unsafe fn mt_verify_stage_kv_f16_vt(
            &self,
            k_base: *const u16,
            k_head_stride: usize,
            vt_base: *const u16,
            v_stride: usize,
            ith: usize,
            nth: usize,
        ) {
            let s = &self.slots[0];
            let h_kv = s.verify_h_kv;
            let pos0 = s.verify_pos0;
            let kv_stride = s.last_kv_stride;
            if !s.mt_zc_k {
                Self::stage_k_f16_range(
                    k_base,
                    k_head_stride,
                    s.buf_k.ptr as *mut u16,
                    h_kv,
                    0,
                    pos0,
                    kv_stride,
                    kv_stride,
                    ith,
                    nth,
                );
            }
            if !s.mt_zc_v {
                Self::stage_v_f16_range(
                    vt_base,
                    v_stride,
                    s.buf_v.ptr as *mut u16,
                    h_kv,
                    0,
                    pos0,
                    kv_stride,
                    kv_stride,
                    ith,
                    nth,
                );
            }
        }

        /// Cooperative MT staging of Q8_0 prefix `K[0..pos0)` and `V[0..pos0)` into slot 0.
        #[allow(clippy::too_many_arguments)]
        pub(crate) unsafe fn mt_verify_stage_kv_q8(
            &self,
            k8_base: *const u8,
            k8_head_stride: usize,
            v8_base: *const u8,
            v8_head_stride: usize,
            ith: usize,
            nth: usize,
        ) {
            let s = &self.slots[0];
            if s.mt_use_zc_dset {
                return;
            }
            let h_kv = s.verify_h_kv;
            let pos0 = s.verify_pos0;
            let kv_stride = s.last_kv_stride;
            Self::stage_kv_q8_range(
                k8_base,
                k8_head_stride,
                v8_base,
                v8_head_stride,
                s.buf_k.ptr as *mut u8,
                s.buf_ks.ptr as *mut u16,
                s.buf_v.ptr as *mut u8,
                s.buf_vs.ptr as *mut u16,
                h_kv,
                0,
                pos0,
                kv_stride,
                kv_stride,
                ith,
                nth,
            );
        }

        /// Submit Split-KV verify kernel on slot 0 (called ONLY by `ith == 0` after staging barrier).
        pub(crate) unsafe fn mt_verify_submit(&mut self) -> Result<(), String> {
            let s = &self.slots[0];
            let pc = s.mt_pc;
            let gx = s.mt_n_grp;
            let gy = s.mt_grid_y;
            let gz = s.mt_grid_z;
            let (pipe, pl, dset) = if !s.verify_is_q8 {
                let ds = if s.mt_use_zc_dset {
                    s.dset_f16_zc
                } else {
                    s.dset_f16
                };
                (self.pipe_verify_f16, self.pl_f16, ds)
            } else if s.mt_use_zc_dset {
                (
                    self.packed_verify
                        .ok_or("missing packed verify pipeline")?
                        .1,
                    self.pl_q8,
                    s.dset_q8_zc,
                )
            } else {
                (self.pipe_verify_q8, self.pl_q8, s.dset_q8)
            };
            self.submit_slot_3d(0, pipe, pl, dset, &pc, gx, gy, gz)
        }

        #[inline]
        unsafe fn dot_f32_f16_128(q: *const f32, k16: *const u16) -> f32 {
            #[cfg(target_arch = "aarch64")]
            {
                use core::arch::aarch64::{
                    float32x4_t, vaddq_f32, vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32,
                    vld1q_u16,
                };
                let mut s0 = vdupq_n_f32(0.0);
                let mut s1 = vdupq_n_f32(0.0);
                let mut d = 0usize;
                while d < VK_ATTN_HD {
                    let h8 = vld1q_u16(k16.add(d));
                    let k0: float32x4_t;
                    let k1: float32x4_t;
                    core::arch::asm!(
                        "fcvtl  {0:v}.4s, {2:v}.4h",
                        "fcvtl2 {1:v}.4s, {2:v}.8h",
                        out(vreg) k0,
                        out(vreg) k1,
                        in(vreg) h8,
                        options(pure, nomem, nostack),
                    );
                    s0 = vfmaq_f32(s0, vld1q_f32(q.add(d)), k0);
                    s1 = vfmaq_f32(s1, vld1q_f32(q.add(d + 4)), k1);
                    d += 8;
                }
                vaddvq_f32(vaddq_f32(s0, s1))
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let mut dot = 0.0f32;
                for d in 0..VK_ATTN_HD {
                    dot += *q.add(d) * Self::h2f_scalar(*k16.add(d));
                }
                dot
            }
        }

        #[inline]
        unsafe fn axpy_f32_128(acc: *mut f32, w: f32, src: *const f32) {
            #[cfg(target_arch = "aarch64")]
            {
                use core::arch::aarch64::{vdupq_n_f32, vfmaq_f32, vld1q_f32, vst1q_f32};
                let vw = vdupq_n_f32(w);
                let mut d = 0usize;
                while d < VK_ATTN_HD {
                    let a0 = vld1q_f32(acc.add(d));
                    let a1 = vld1q_f32(acc.add(d + 4));
                    let x0 = vld1q_f32(src.add(d));
                    let x1 = vld1q_f32(src.add(d + 4));
                    vst1q_f32(acc.add(d), vfmaq_f32(a0, x0, vw));
                    vst1q_f32(acc.add(d + 4), vfmaq_f32(a1, x1, vw));
                    d += 8;
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                for d in 0..VK_ATTN_HD {
                    *acc.add(d) += w * *src.add(d);
                }
            }
        }

        #[inline]
        unsafe fn axpy_f16_strided_128(
            acc: *mut f32,
            w: f32,
            v_gbase: *const u16,
            v_stride: usize,
        ) {
            #[cfg(target_arch = "aarch64")]
            {
                use core::arch::aarch64::{
                    float32x4_t, vdupq_n_f32, vfmaq_f32, vld1q_f32, vld1q_u16, vst1q_f32,
                };
                let vw = vdupq_n_f32(w);
                let mut d = 0usize;
                while d < VK_ATTN_HD {
                    let tmp = [
                        *v_gbase.add(d * v_stride),
                        *v_gbase.add((d + 1) * v_stride),
                        *v_gbase.add((d + 2) * v_stride),
                        *v_gbase.add((d + 3) * v_stride),
                        *v_gbase.add((d + 4) * v_stride),
                        *v_gbase.add((d + 5) * v_stride),
                        *v_gbase.add((d + 6) * v_stride),
                        *v_gbase.add((d + 7) * v_stride),
                    ];
                    let h8 = vld1q_u16(tmp.as_ptr());
                    let v0: float32x4_t;
                    let v1: float32x4_t;
                    core::arch::asm!(
                        "fcvtl  {0:v}.4s, {2:v}.4h",
                        "fcvtl2 {1:v}.4s, {2:v}.8h",
                        out(vreg) v0,
                        out(vreg) v1,
                        in(vreg) h8,
                        options(pure, nomem, nostack),
                    );
                    let a0 = vld1q_f32(acc.add(d));
                    let a1 = vld1q_f32(acc.add(d + 4));
                    vst1q_f32(acc.add(d), vfmaq_f32(a0, v0, vw));
                    vst1q_f32(acc.add(d + 4), vfmaq_f32(a1, v1, vw));
                    d += 8;
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                for d in 0..VK_ATTN_HD {
                    let vv = Self::h2f_scalar(*v_gbase.add(d * v_stride));
                    *acc.add(d) += w * vv;
                }
            }
        }

        #[inline]
        unsafe fn scale_store_128(acc: *const f32, inv_l: f32, gp: *const f32, dst: *mut f32) {
            #[cfg(target_arch = "aarch64")]
            {
                use core::arch::aarch64::{vdupq_n_f32, vld1q_f32, vmulq_f32, vst1q_f32};
                let vi = vdupq_n_f32(inv_l);
                let mut d = 0usize;
                if gp.is_null() {
                    while d < VK_ATTN_HD {
                        vst1q_f32(dst.add(d), vmulq_f32(vld1q_f32(acc.add(d)), vi));
                        vst1q_f32(dst.add(d + 4), vmulq_f32(vld1q_f32(acc.add(d + 4)), vi));
                        d += 8;
                    }
                } else {
                    while d < VK_ATTN_HD {
                        let o0 =
                            vmulq_f32(vmulq_f32(vld1q_f32(acc.add(d)), vi), vld1q_f32(gp.add(d)));
                        let o1 = vmulq_f32(
                            vmulq_f32(vld1q_f32(acc.add(d + 4)), vi),
                            vld1q_f32(gp.add(d + 4)),
                        );
                        vst1q_f32(dst.add(d), o0);
                        vst1q_f32(dst.add(d + 4), o1);
                        d += 8;
                    }
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                if gp.is_null() {
                    for d in 0..VK_ATTN_HD {
                        *dst.add(d) = *acc.add(d) * inv_l;
                    }
                } else {
                    for d in 0..VK_ATTN_HD {
                        *dst.add(d) = *acc.add(d) * inv_l * *gp.add(d);
                    }
                }
            }
        }

        /// Cooperative exact FP32 split-KV merge + exact tree/causal local suffix `[pos0..pos0+T)`
        /// + optional pre-sigmoided `agate` epilogue into `out_base` (lane stride `out_lane_stride`).
        ///
        /// `agate_col_fn`: when `agate_base` is non-null, column of `(hi, ln)` in `agate_base` is
        /// `((hi / group) * agate_lanes + ln) * group + (hi % group)` (matches `Engine::acol`).
        #[allow(clippy::too_many_arguments)]
        #[expect(clippy::needless_range_loop)]
        pub(crate) unsafe fn mt_verify_merge_f16_vt(
            &self,
            tree_masks: &[u16],
            k_base: *const u16,
            k_head_stride: usize,
            vt_base: *const u16,
            v_stride: usize,
            agate_base: *const f32,
            agate_lanes: usize,
            out_base: *mut f32,
            out_lane_stride: usize,
            ith: usize,
            nth: usize,
        ) {
            let s = &self.slots[0];
            let t = s.verify_t;
            let h = s.verify_h;
            let h_kv = s.verify_h_kv;
            let group = h / h_kv;
            let pos0 = s.verify_pos0;
            let scale = s.verify_scale;
            let n_splits = s.verify_n_splits;
            let q_ptr = s.buf_q.ptr as *const f32;
            let part_ptr = s.buf_out.ptr as *const f32;
            let ml_ptr = s.buf_gate.ptr as *const f32;

            let total_items = t * h;
            let (i0, i1) = Self::split_range(total_items, ith, nth);
            let mut s_loc = [0.0f32; 16];
            let mut acc = [0.0f32; VK_ATTN_HD];

            for item in i0..i1 {
                let ln = item / h;
                let hi = item % h;
                let g = hi / group;
                let qp = q_ptr.add((ln * h + hi) * VK_ATTN_HD);
                let mask = tree_masks[ln];

                let mut m_max = f32::NEG_INFINITY;
                for sp in 0..n_splits {
                    let idx = (sp * t + ln) * h + hi;
                    let m_s = *ml_ptr.add(idx * 2);
                    let l_s = *ml_ptr.add(idx * 2 + 1);
                    if l_s > 0.0 && m_s > m_max {
                        m_max = m_s;
                    }
                }
                for j in 0..t {
                    if (mask & (1u16 << j)) == 0 {
                        continue;
                    }
                    let kp = k_base.add(g * k_head_stride + (pos0 + j) * VK_ATTN_HD);
                    let sc = Self::dot_f32_f16_128(qp, kp) * scale;
                    s_loc[j] = sc;
                    if sc > m_max {
                        m_max = sc;
                    }
                }

                acc.fill(0.0);
                let mut l_tot = 0.0f32;
                for sp in 0..n_splits {
                    let idx = (sp * t + ln) * h + hi;
                    let m_s = *ml_ptr.add(idx * 2);
                    let l_s = *ml_ptr.add(idx * 2 + 1);
                    if l_s <= 0.0 {
                        continue;
                    }
                    let w = (m_s - m_max).exp();
                    l_tot += l_s * w;
                    let pp = part_ptr.add(idx * VK_ATTN_HD);
                    Self::axpy_f32_128(acc.as_mut_ptr(), w, pp);
                }
                for j in 0..t {
                    if (mask & (1u16 << j)) == 0 {
                        continue;
                    }
                    let w = (s_loc[j] - m_max).exp();
                    l_tot += w;
                    let v_gbase = vt_base.add(g * VK_ATTN_HD * v_stride + pos0 + j);
                    Self::axpy_f16_strided_128(acc.as_mut_ptr(), w, v_gbase, v_stride);
                }
                let inv_l = if l_tot > 0.0 { 1.0 / l_tot } else { 0.0 };
                let dst = out_base.add(ln * out_lane_stride + hi * VK_ATTN_HD);
                let gp = if agate_base.is_null() {
                    null()
                } else {
                    let col = ((hi / group) * agate_lanes + ln) * group + (hi % group);
                    agate_base.add(col * VK_ATTN_HD)
                };
                Self::scale_store_128(acc.as_ptr(), inv_l, gp, dst);
            }
        }

        /// Cooperative exact FP32 split-KV merge + exact tree/causal local suffix for Q8_0 KV.
        #[allow(clippy::too_many_arguments)]
        #[expect(clippy::needless_range_loop)]
        pub(crate) unsafe fn mt_verify_merge_q8(
            &self,
            tree_masks: &[u16],
            k8_base: *const u8,
            k8_head_stride: usize,
            v8_base: *const u8,
            v8_head_stride: usize,
            agate_base: *const f32,
            agate_lanes: usize,
            out_base: *mut f32,
            out_lane_stride: usize,
            ith: usize,
            nth: usize,
        ) {
            let s = &self.slots[0];
            let t = s.verify_t;
            let h = s.verify_h;
            let h_kv = s.verify_h_kv;
            let group = h / h_kv;
            let pos0 = s.verify_pos0;
            let scale = s.verify_scale;
            let n_splits = s.verify_n_splits;
            let q_ptr = s.buf_q.ptr as *const f32;
            let part_ptr = s.buf_out.ptr as *const f32;
            let ml_ptr = s.buf_gate.ptr as *const f32;

            let total_items = t * h;
            let (i0, i1) = Self::split_range(total_items, ith, nth);
            let mut kv_loc = [0.0f32; VK_ATTN_HD];
            let mut s_loc = [0.0f32; 16];
            let mut acc = [0.0f32; VK_ATTN_HD];

            for item in i0..i1 {
                let ln = item / h;
                let hi = item % h;
                let g = hi / group;
                let q =
                    std::slice::from_raw_parts(q_ptr.add((ln * h + hi) * VK_ATTN_HD), VK_ATTN_HD);
                let mask = tree_masks[ln];

                let mut m_max = f32::NEG_INFINITY;
                for sp in 0..n_splits {
                    let idx = (sp * t + ln) * h + hi;
                    let m_s = *ml_ptr.add(idx * 2);
                    let l_s = *ml_ptr.add(idx * 2 + 1);
                    if l_s > 0.0 && m_s > m_max {
                        m_max = m_s;
                    }
                }
                for j in 0..t {
                    if (mask & (1u16 << j)) == 0 {
                        continue;
                    }
                    Self::deq_q8_row_128(
                        k8_base.add(g * k8_head_stride + (pos0 + j) * Q8_0_ROW_BYTES),
                        &mut kv_loc,
                    );
                    let mut dot = 0.0f32;
                    for d in 0..VK_ATTN_HD {
                        dot += q[d] * kv_loc[d];
                    }
                    let sc = dot * scale;
                    s_loc[j] = sc;
                    if sc > m_max {
                        m_max = sc;
                    }
                }

                acc.fill(0.0);
                let mut l_tot = 0.0f32;
                for sp in 0..n_splits {
                    let idx = (sp * t + ln) * h + hi;
                    let m_s = *ml_ptr.add(idx * 2);
                    let l_s = *ml_ptr.add(idx * 2 + 1);
                    if l_s <= 0.0 {
                        continue;
                    }
                    let w = (m_s - m_max).exp();
                    l_tot += l_s * w;
                    let pp = part_ptr.add(idx * VK_ATTN_HD);
                    for d in 0..VK_ATTN_HD {
                        acc[d] += w * *pp.add(d);
                    }
                }
                for j in 0..t {
                    if (mask & (1u16 << j)) == 0 {
                        continue;
                    }
                    let w = (s_loc[j] - m_max).exp();
                    l_tot += w;
                    Self::deq_q8_row_128(
                        v8_base.add(g * v8_head_stride + (pos0 + j) * Q8_0_ROW_BYTES),
                        &mut kv_loc,
                    );
                    for d in 0..VK_ATTN_HD {
                        acc[d] += w * kv_loc[d];
                    }
                }
                let inv_l = if l_tot > 0.0 { 1.0 / l_tot } else { 0.0 };
                let dst = out_base.add(ln * out_lane_stride + hi * VK_ATTN_HD);
                if agate_base.is_null() {
                    for d in 0..VK_ATTN_HD {
                        *dst.add(d) = acc[d] * inv_l;
                    }
                } else {
                    let col = ((hi / group) * agate_lanes + ln) * group + (hi % group);
                    let gp = agate_base.add(col * VK_ATTN_HD);
                    for d in 0..VK_ATTN_HD {
                        *dst.add(d) = acc[d] * inv_l * *gp.add(d);
                    }
                }
            }
        }

        /// Standalone synchronous Split-KV speculative tree/chain verify for F16 `K` + `V^T`.
        ///
        /// # Safety
        /// Ensure input pointers cover all rows and strides, keep imported memory live
        /// through completion and provide exclusive storage for the full output tensor.
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn run_verify_f16_vt(
            &mut self,
            t: usize,
            h: usize,
            h_kv: usize,
            pos0: usize,
            scale: f32,
            tree_masks: &[u16],
            q_f32: *const f32,
            k_base: *const u16,
            k_head_stride: usize,
            vt_base: *const u16,
            v_stride: usize,
            out: *mut f32,
        ) -> Result<(), String> {
            if tree_masks.len() < t {
                return Err("vk-attn verify: tree_masks shorter than t".into());
            }
            self.mt_verify_prepare(
                false,
                t,
                h,
                h_kv,
                pos0,
                scale,
                Some(super::VerifyKv::F16(
                    k_base,
                    k_head_stride,
                    vt_base,
                    v_stride,
                )),
            )?;
            std::ptr::copy_nonoverlapping(
                q_f32,
                self.slots[0].buf_q.ptr as *mut f32,
                t * h * VK_ATTN_HD,
            );
            self.mt_verify_stage_kv_f16_vt(k_base, k_head_stride, vt_base, v_stride, 0, 1);
            self.mt_verify_submit()?;
            self.wait_slot(0)?;
            self.mt_verify_merge_f16_vt(
                tree_masks,
                k_base,
                k_head_stride,
                vt_base,
                v_stride,
                null(),
                0,
                out,
                h * VK_ATTN_HD,
                0,
                1,
            );
            Ok(())
        }

        /// Standalone synchronous Split-KV speculative tree/chain verify for Q8_0 `K` + `V`.
        ///
        /// # Safety
        /// Ensure input pointers cover all rows and strides, keep imported memory live
        /// through completion and provide exclusive storage for the full output tensor.
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn run_verify_q8(
            &mut self,
            t: usize,
            h: usize,
            h_kv: usize,
            pos0: usize,
            scale: f32,
            tree_masks: &[u16],
            q_f32: *const f32,
            k8_base: *const u8,
            k8_head_stride: usize,
            v8_base: *const u8,
            v8_head_stride: usize,
            out: *mut f32,
        ) -> Result<(), String> {
            if tree_masks.len() < t {
                return Err("vk-attn verify: tree_masks shorter than t".into());
            }
            self.mt_verify_prepare(true, t, h, h_kv, pos0, scale, None)?;
            std::ptr::copy_nonoverlapping(
                q_f32,
                self.slots[0].buf_q.ptr as *mut f32,
                t * h * VK_ATTN_HD,
            );
            self.mt_verify_stage_kv_q8(k8_base, k8_head_stride, v8_base, v8_head_stride, 0, 1);
            self.mt_verify_submit()?;
            self.wait_slot(0)?;
            self.mt_verify_merge_q8(
                tree_masks,
                k8_base,
                k8_head_stride,
                v8_base,
                v8_head_stride,
                null(),
                0,
                out,
                h * VK_ATTN_HD,
                0,
                1,
            );
            Ok(())
        }
    }

    struct GlobalVkState {
        mixed_gqa16: bool,
        eng: UnsafeCell<Option<Box<VkGqaAttn>>>,
        sync_lock: Mutex<()>,
        slot_ok: [AtomicBool; 2],
        slot_zc: [AtomicBool; 2],
    }

    // SAFETY: `sync_lock` serializes standalone `try_run_*` calls, while cooperative `mt_*`
    // calls follow strict `ith == 0` / barrier synchronization inside `Engine`'s prefill pool.
    unsafe impl Sync for GlobalVkState {}

    static GLOBAL_VK_ATTN: OnceLock<GlobalVkState> = OnceLock::new();

    fn global_state() -> &'static GlobalVkState {
        GLOBAL_VK_ATTN.get_or_init(|| {
            let eng = VkGqaAttn::open().ok();
            GlobalVkState {
                mixed_gqa16: eng.as_ref().is_some_and(|e| e.mixed_gqa16),
                eng: UnsafeCell::new(eng),
                sync_lock: Mutex::new(()),
                slot_ok: [AtomicBool::new(false), AtomicBool::new(false)],
                slot_zc: [AtomicBool::new(false), AtomicBool::new(false)],
            }
        })
    }

    /// Resolve the actual pipeline for cache identity only when explicitly requested.
    pub fn mixed_gqa16_active() -> bool {
        std::env::var("OXE_VK_ATTN_F16").as_deref() == Ok("1")
            && super::VkAttnMode::from_env() != super::VkAttnMode::Off
            && global_state().mixed_gqa16
    }

    /// Evict cached host zero-copy imports and persistent split-Q8 KV staging buffers overlapping
    /// `[start_addr, end_addr)` if Vulkan has already been initialized. Zero-cost no-op otherwise.
    ///
    /// # Safety
    /// Complete all submissions using the affected host mappings before eviction.
    pub unsafe fn evict_host_range(start_addr: usize, end_addr: usize) {
        if start_addr >= end_addr {
            return;
        }
        if let Some(st) = GLOBAL_VK_ATTN.get() {
            let _lock = st.sync_lock.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(eng) = (*st.eng.get()).as_mut() {
                eng.evict_host_range(start_addr, end_addr);
            }
        }
    }

    /// True when the global Vulkan engine has `VK_EXT_external_memory_host` active and
    /// `OXE_VK_ZEROCOPY` enabled, allowing zero-copy KV import for speculative verify at 2K+.
    #[inline]
    pub fn verify_zerocopy_active() -> bool {
        let st = global_state();
        // SAFETY: read-only inspection of initialized `OnceLock` state (immutable flags on `eng`).
        unsafe {
            (*st.eng.get())
                .as_ref()
                .is_some_and(|e| e.zerocopy_enabled() && e.has_external_memory_host())
        }
    }

    /// Cooperative MT prepare (called ONLY by `ith == 0` before a barrier).
    /// Records slot readiness in `mt_slot_ok(slot)`.
    ///
    /// # Safety
    /// Only the coordinator may prepare an idle slot. Keep imported buffers live
    /// through completion and synchronize workers before staging.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mt_prepare(
        slot: usize,
        is_q8: bool,
        t: usize,
        h: usize,
        h_kv: usize,
        n_kv: usize,
        n_kv_stride_req: usize,
        pos0: usize,
        scale: f32,
        has_gate: bool,
        share_kv_from_slot0: bool,
        zc_hints: Option<VkMtZeroCopyHints>,
    ) -> bool {
        let st = global_state();
        let eng_opt = &mut *st.eng.get();
        let ok = if let Some(eng) = eng_opt.as_mut() {
            match eng.mt_prepare(
                slot,
                is_q8,
                t,
                h,
                h_kv,
                n_kv,
                n_kv_stride_req,
                pos0,
                scale,
                has_gate,
                share_kv_from_slot0,
                zc_hints,
            ) {
                Ok(()) => true,
                Err(_) => {
                    *eng_opt = None;
                    false
                }
            }
        } else {
            false
        };
        st.slot_ok[slot].store(ok, Ordering::Release);
        ok
    }

    /// Cooperative MT prepare for a contiguous KV-head subset `kvh_start .. kvh_start + kvh_count`
    /// (`ith == 0` only, before a barrier). Records slot readiness in `mt_slot_ok(slot)`.
    ///
    /// # Safety
    /// Only the coordinator may prepare an idle slot. Keep imported buffers live
    /// through completion and synchronize workers before staging.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mt_prepare_head_range(
        slot: usize,
        is_q8: bool,
        t: usize,
        h: usize,
        h_kv: usize,
        kvh_start: usize,
        kvh_count: usize,
        n_kv: usize,
        n_kv_stride_req: usize,
        pos0: usize,
        scale: f32,
        has_gate: bool,
        share_kv_from_slot0: bool,
        zc_hints: Option<VkMtZeroCopyHints>,
    ) -> bool {
        let st = global_state();
        let eng_opt = &mut *st.eng.get();
        let ok = if let Some(eng) = eng_opt.as_mut() {
            match eng.mt_prepare_head_range(
                slot,
                is_q8,
                t,
                h,
                h_kv,
                kvh_start,
                kvh_count,
                n_kv,
                n_kv_stride_req,
                pos0,
                scale,
                has_gate,
                share_kv_from_slot0,
                zc_hints,
            ) {
                Ok(()) => true,
                Err(_) => {
                    *eng_opt = None;
                    false
                }
            }
        } else {
            false
        };
        st.slot_ok[slot].store(ok, Ordering::Release);
        ok
    }

    /// Check whether `slot` succeeded in `mt_prepare` / `mt_submit` / `mt_wait`.
    #[inline]
    pub fn mt_slot_ok(slot: usize) -> bool {
        global_state().slot_ok[slot].load(Ordering::Acquire)
    }

    /// Check whether `slot` uses host-imported zero-copy KV buffers.
    #[inline]
    pub fn mt_slot_uses_zc(slot: usize) -> bool {
        global_state().slot_zc[slot].load(Ordering::Acquire)
    }

    /// Cooperative MT staging for F16 `K` / `V^T` (called by ALL threads after `mt_prepare` barrier).
    ///
    /// # Safety
    /// Stage only into prepared storage. Workers must own disjoint ranges and
    /// keep source data readable for the configured dimensions and strides.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mt_stage_f16_vt(
        slot: usize,
        t: usize,
        h: usize,
        h_kv: usize,
        kv_begin: usize,
        n_kv: usize,
        q_f32: *const f32,
        k_base: *const u16,
        k_head_stride: usize,
        vt_base: *const u16,
        v_stride: usize,
        gate: Option<VkGateInput>,
        ith: usize,
        nth: usize,
    ) {
        let st = global_state();
        if let Some(eng) = (*st.eng.get()).as_ref() {
            eng.mt_stage_f16_vt(
                slot,
                t,
                h,
                h_kv,
                kv_begin,
                n_kv,
                q_f32,
                k_base,
                k_head_stride,
                vt_base,
                v_stride,
                gate,
                ith,
                nth,
            );
        }
    }

    /// Cooperative MT staging for F16 `K` / `V^T` over KV-head subset `kvh_start .. kvh_start + kvh_count`.
    ///
    /// # Safety
    /// Stage only into prepared storage. Workers must own disjoint ranges and
    /// keep source data readable for the configured dimensions and strides.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mt_stage_f16_vt_heads(
        slot: usize,
        t: usize,
        h: usize,
        h_kv: usize,
        kvh_start: usize,
        kvh_count: usize,
        kv_begin: usize,
        n_kv: usize,
        q_f32: *const f32,
        k_base: *const u16,
        k_head_stride: usize,
        vt_base: *const u16,
        v_stride: usize,
        gate: Option<VkGateInput>,
        ith: usize,
        nth: usize,
    ) {
        let st = global_state();
        if let Some(eng) = (*st.eng.get()).as_ref() {
            eng.mt_stage_f16_vt_heads(
                slot,
                t,
                h,
                h_kv,
                kvh_start,
                kvh_count,
                kv_begin,
                n_kv,
                q_f32,
                k_base,
                k_head_stride,
                vt_base,
                v_stride,
                gate,
                ith,
                nth,
            );
        }
    }

    /// Cooperative MT staging for Q8_0 `K` / `V` (called by ALL threads after `mt_prepare` barrier).
    ///
    /// # Safety
    /// Stage only into prepared storage. Workers must own disjoint ranges and
    /// keep source data readable for the configured dimensions and strides.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mt_stage_q8(
        slot: usize,
        t: usize,
        h: usize,
        h_kv: usize,
        kv_begin: usize,
        n_kv: usize,
        q_f32: *const f32,
        k8_base: *const u8,
        k8_head_stride: usize,
        v8_base: *const u8,
        v8_head_stride: usize,
        gate: Option<VkGateInput>,
        ith: usize,
        nth: usize,
    ) {
        let st = global_state();
        if let Some(eng) = (*st.eng.get()).as_ref() {
            eng.mt_stage_q8(
                slot,
                t,
                h,
                h_kv,
                kv_begin,
                n_kv,
                q_f32,
                k8_base,
                k8_head_stride,
                v8_base,
                v8_head_stride,
                gate,
                ith,
                nth,
            );
        }
    }

    /// Cooperative MT staging for Q8_0 `K` / `V` over KV-head subset `kvh_start .. kvh_start + kvh_count`.
    ///
    /// # Safety
    /// Stage only into prepared storage. Workers must own disjoint ranges and
    /// keep source data readable for the configured dimensions and strides.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mt_stage_q8_heads(
        slot: usize,
        t: usize,
        h: usize,
        h_kv: usize,
        kvh_start: usize,
        kvh_count: usize,
        kv_begin: usize,
        n_kv: usize,
        q_f32: *const f32,
        k8_base: *const u8,
        k8_head_stride: usize,
        v8_base: *const u8,
        v8_head_stride: usize,
        gate: Option<VkGateInput>,
        ith: usize,
        nth: usize,
    ) {
        let st = global_state();
        if let Some(eng) = (*st.eng.get()).as_ref() {
            eng.mt_stage_q8_heads(
                slot,
                t,
                h,
                h_kv,
                kvh_start,
                kvh_count,
                kv_begin,
                n_kv,
                q_f32,
                k8_base,
                k8_head_stride,
                v8_base,
                v8_head_stride,
                gate,
                ith,
                nth,
            );
        }
    }

    /// Non-blocking submit on `slot` (called ONLY by `ith == 0` after the staging barrier).
    ///
    /// # Safety
    /// Only the coordinator may advance the prepared slot after the worker barrier.
    /// Exclude concurrent access to the engine until the next barrier.
    pub unsafe fn mt_submit(slot: usize) -> bool {
        let st = global_state();
        let eng_opt = &mut *st.eng.get();
        let ok = if let Some(eng) = eng_opt.as_mut() {
            match eng.mt_submit_slot(slot) {
                Ok(()) => true,
                Err(_) => {
                    *eng_opt = None;
                    false
                }
            }
        } else {
            false
        };
        st.slot_ok[slot].store(ok, Ordering::Release);
        ok
    }

    /// Wait for `slot` completion (called ONLY by `ith == 0` before the copy-out barrier).
    ///
    /// # Safety
    /// Only the coordinator may advance the prepared slot after the worker barrier.
    /// Exclude concurrent access to the engine until the next barrier.
    pub unsafe fn mt_wait(slot: usize) -> bool {
        let st = global_state();
        let eng_opt = &mut *st.eng.get();
        let ok = if let Some(eng) = eng_opt.as_mut() {
            match eng.wait_slot(slot) {
                Ok(()) => true,
                Err(_) => {
                    *eng_opt = None;
                    false
                }
            }
        } else {
            false
        };
        st.slot_ok[slot].store(ok, Ordering::Release);
        ok
    }

    /// Cooperative MT copy-out from `slot` into `out_dst` (called by ALL threads after `mt_wait` barrier).
    ///
    /// # Safety
    /// Wait for completion first. Inputs must cover the configured dimensions
    /// and each worker must have exclusive write access to its output range.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mt_copy_out(
        slot: usize,
        t: usize,
        h: usize,
        h_kv: usize,
        out_dst: *mut f32,
        ith: usize,
        nth: usize,
    ) {
        let st = global_state();
        if let Some(eng) = (*st.eng.get()).as_ref() {
            eng.mt_copy_out_slot(slot, t, h, h_kv, out_dst, ith, nth);
        }
    }

    /// Cooperative MT copy-out from `slot` into `out_dst` for KV-head subset
    /// `kvh_start .. kvh_start + kvh_count` (leaving other heads untouched).
    ///
    /// # Safety
    /// Wait for completion first. Inputs must cover the configured dimensions
    /// and each worker must have exclusive write access to its output range.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mt_copy_out_heads(
        slot: usize,
        t: usize,
        h: usize,
        h_kv: usize,
        kvh_start: usize,
        kvh_count: usize,
        out_dst: *mut f32,
        ith: usize,
        nth: usize,
    ) {
        let st = global_state();
        if let Some(eng) = (*st.eng.get()).as_ref() {
            eng.mt_copy_out_heads(slot, t, h, h_kv, kvh_start, kvh_count, out_dst, ith, nth);
        }
    }

    /// Cooperative MT prepare for long-context Split-KV speculative verify (`ith == 0` only).
    ///
    /// # Safety
    /// Only the coordinator may prepare an idle slot. Keep imported buffers live
    /// through completion and synchronize workers before staging.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn prepare_verify_kv(
        is_q8: bool,
        t: usize,
        h: usize,
        h_kv: usize,
        pos0: usize,
        scale: f32,
        kv_hints: Option<super::VerifyKv>,
    ) -> bool {
        let st = global_state();
        let eng_opt = &mut *st.eng.get();
        let ok = if let Some(eng) = eng_opt.as_mut() {
            match eng.mt_verify_prepare(is_q8, t, h, h_kv, pos0, scale, kv_hints) {
                Ok(()) => true,
                Err(_) => {
                    *eng_opt = None;
                    false
                }
            }
        } else {
            false
        };
        let zc = ok && eng_opt.as_ref().is_some_and(|e| e.slots[0].mt_use_zc_dset);
        st.slot_zc[0].store(zc, Ordering::Release);
        st.slot_ok[0].store(ok, Ordering::Release);
        ok
    }

    /// Cooperative MT query head staging for Split-KV verify (called by owning threads).
    #[inline]
    ///
    /// # Safety
    /// Stage only into prepared storage. Workers must own disjoint ranges and
    /// keep source data readable for the configured dimensions and strides.
    pub unsafe fn mt_verify_stage_q_head(ln: usize, hi: usize, q_head_f32: *const f32) {
        let st = global_state();
        if let Some(eng) = (*st.eng.get()).as_ref() {
            eng.mt_verify_stage_q_head(ln, hi, q_head_f32);
        }
    }

    /// Cooperative MT F16 prefix KV staging for Split-KV verify (all threads after prepare barrier).
    ///
    /// # Safety
    /// Stage only into prepared storage. Workers must own disjoint ranges and
    /// keep source data readable for the configured dimensions and strides.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mt_verify_stage_kv_f16_vt(
        k_base: *const u16,
        k_head_stride: usize,
        vt_base: *const u16,
        v_stride: usize,
        ith: usize,
        nth: usize,
    ) {
        let st = global_state();
        if let Some(eng) = (*st.eng.get()).as_ref() {
            eng.mt_verify_stage_kv_f16_vt(k_base, k_head_stride, vt_base, v_stride, ith, nth);
        }
    }

    /// Cooperative MT Q8_0 prefix KV staging for Split-KV verify (all threads after prepare barrier).
    ///
    /// # Safety
    /// Stage only into prepared storage. Workers must own disjoint ranges and
    /// keep source data readable for the configured dimensions and strides.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mt_verify_stage_kv_q8(
        k8_base: *const u8,
        k8_head_stride: usize,
        v8_base: *const u8,
        v8_head_stride: usize,
        ith: usize,
        nth: usize,
    ) {
        let st = global_state();
        if let Some(eng) = (*st.eng.get()).as_ref() {
            eng.mt_verify_stage_kv_q8(k8_base, k8_head_stride, v8_base, v8_head_stride, ith, nth);
        }
    }

    /// Submit Split-KV verify kernel on slot 0 (`ith == 0` only, after staging barrier).
    ///
    /// # Safety
    /// Only the coordinator may advance the prepared slot after the worker barrier.
    /// Exclude concurrent access to the engine until the next barrier.
    pub(crate) unsafe fn mt_verify_submit_only() -> bool {
        let st = global_state();
        let eng_opt = &mut *st.eng.get();
        let ok = if let Some(eng) = eng_opt.as_mut() {
            match eng.mt_verify_submit() {
                Ok(()) => true,
                Err(_) => {
                    *eng_opt = None;
                    false
                }
            }
        } else {
            false
        };
        let zc = ok && eng_opt.as_ref().is_some_and(|e| e.slots[0].mt_use_zc_dset);
        st.slot_zc[0].store(zc, Ordering::Release);
        st.slot_ok[0].store(ok, Ordering::Release);
        ok
    }

    /// Cooperative MT exact FP32 split merge + tree/causal suffix for F16 KV (all threads).
    ///
    /// # Safety
    /// Wait for completion first. Inputs must cover the configured dimensions
    /// and each worker must have exclusive write access to its output range.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mt_verify_merge_f16_vt(
        tree_masks: &[u16],
        k_base: *const u16,
        k_head_stride: usize,
        vt_base: *const u16,
        v_stride: usize,
        agate_base: *const f32,
        agate_lanes: usize,
        out_base: *mut f32,
        out_lane_stride: usize,
        ith: usize,
        nth: usize,
    ) {
        let st = global_state();
        if let Some(eng) = (*st.eng.get()).as_ref() {
            eng.mt_verify_merge_f16_vt(
                tree_masks,
                k_base,
                k_head_stride,
                vt_base,
                v_stride,
                agate_base,
                agate_lanes,
                out_base,
                out_lane_stride,
                ith,
                nth,
            );
        }
    }

    /// Cooperative MT exact FP32 split merge + tree/causal suffix for Q8_0 KV (all threads).
    ///
    /// # Safety
    /// Wait for completion first. Inputs must cover the configured dimensions
    /// and each worker must have exclusive write access to its output range.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mt_verify_merge_q8(
        tree_masks: &[u16],
        k8_base: *const u8,
        k8_head_stride: usize,
        v8_base: *const u8,
        v8_head_stride: usize,
        agate_base: *const f32,
        agate_lanes: usize,
        out_base: *mut f32,
        out_lane_stride: usize,
        ith: usize,
        nth: usize,
    ) {
        let st = global_state();
        if let Some(eng) = (*st.eng.get()).as_ref() {
            eng.mt_verify_merge_q8(
                tree_masks,
                k8_base,
                k8_head_stride,
                v8_base,
                v8_head_stride,
                agate_base,
                agate_lanes,
                out_base,
                out_lane_stride,
                ith,
                nth,
            );
        }
    }

    /// Global cached Vulkan GQA FlashAttention-2 dispatch for F16 KV (`V^T` layout).
    /// Returns `true` on success, `false` if Vulkan is unavailable or errors (caller falls back to CPU).
    ///
    /// # Safety
    /// Ensure input pointers cover all rows and strides, keep imported memory live
    /// through completion and provide exclusive storage for the full output tensor.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn try_run_f16_vt(
        t: usize,
        h: usize,
        h_kv: usize,
        n_kv: usize,
        pos0: usize,
        scale: f32,
        q_f32: *const f32,
        k_base: *const u16,
        k_head_stride: usize,
        vt_base: *const u16,
        v_stride: usize,
        out: *mut f32,
    ) -> bool {
        let st = global_state();
        let Ok(_guard) = st.sync_lock.lock() else {
            return false;
        };
        let eng_opt = &mut *st.eng.get();
        let Some(eng) = eng_opt.as_mut() else {
            return false;
        };
        if eng
            .run_gqa_f16_vt(
                t,
                h,
                h_kv,
                n_kv,
                pos0,
                scale,
                q_f32,
                k_base,
                k_head_stride,
                vt_base,
                v_stride,
                out,
            )
            .is_err()
        {
            *eng_opt = None;
            return false;
        }
        true
    }

    /// Global cached Vulkan GQA FlashAttention-2 dispatch for Q8_0 KV.
    /// Returns `true` on success, `false` on unavailability/failure (caller falls back to CPU).
    ///
    /// # Safety
    /// Ensure input pointers cover all rows and strides, keep imported memory live
    /// through completion and provide exclusive storage for the full output tensor.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn try_run_q8(
        t: usize,
        h: usize,
        h_kv: usize,
        n_kv: usize,
        pos0: usize,
        scale: f32,
        q_f32: *const f32,
        k8_base: *const u8,
        k8_head_stride: usize,
        v8_base: *const u8,
        v8_head_stride: usize,
        out: *mut f32,
    ) -> bool {
        let st = global_state();
        let Ok(_guard) = st.sync_lock.lock() else {
            return false;
        };
        let eng_opt = &mut *st.eng.get();
        let Some(eng) = eng_opt.as_mut() else {
            return false;
        };
        if eng
            .run_gqa_q8(
                t,
                h,
                h_kv,
                n_kv,
                pos0,
                scale,
                q_f32,
                k8_base,
                k8_head_stride,
                v8_base,
                v8_head_stride,
                out,
            )
            .is_err()
        {
            *eng_opt = None;
            return false;
        }
        true
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::engine::pfattn;
        use kernels_sys::{ffi, ops};
        use std::time::Instant;

        fn h2f(h: u16) -> f32 {
            let s = ((h as u32) & 0x8000) << 16;
            let e = ((h >> 10) & 0x1f) as u32;
            let m = (h & 0x3ff) as u32;
            if e == 0 {
                if m == 0 {
                    return f32::from_bits(s);
                }
                let v = (m as f32) * (1.0 / 16_777_216.0);
                return if s != 0 { -v } else { v };
            }
            if e == 31 {
                return f32::from_bits(s | 0x7f80_0000 | (m << 13));
            }
            f32::from_bits(s | ((e + 112) << 23) | (m << 13))
        }

        fn quant_q8_row(src: &[f32], dst: &mut [u8]) {
            unsafe {
                ffi::quantize_row_q8_0(src.as_ptr(), dst.as_mut_ptr(), src.len() as i64);
            }
        }

        fn deq_q8_row(src: &[u8], out: &mut [f32]) {
            for bi in 0..(out.len() / 32) {
                let b = &src[bi * 34..(bi + 1) * 34];
                let d = h2f(u16::from_le_bytes([b[0], b[1]]));
                for j in 0..32 {
                    out[bi * 32 + j] = (b[2 + j] as i8) as f32 * d;
                }
            }
        }

        fn lcg_f32(state: &mut u64) -> f32 {
            *state ^= *state >> 12;
            *state ^= *state << 25;
            *state ^= *state >> 27;
            let u = (state.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as u32;
            (u as f32 * (1.0 / 8_388_608.0) - 1.0) * 1.5
        }

        fn compare_f32(a: &[f32], b: &[f32]) -> (f64, f64) {
            let mut max_abs = 0.0f64;
            let mut dot = 0.0f64;
            let mut na2 = 0.0f64;
            let mut nb2 = 0.0f64;
            for (&x, &y) in a.iter().zip(b.iter()) {
                let xf = x as f64;
                let yf = y as f64;
                max_abs = max_abs.max((xf - yf).abs());
                dot += xf * yf;
                na2 += xf * xf;
                nb2 += yf * yf;
            }
            let cos = if na2 > 0.0 && nb2 > 0.0 {
                dot / (na2.sqrt() * nb2.sqrt())
            } else {
                1.0
            };
            (max_abs, cos)
        }

        #[test]
        fn vk_attn_mode_parsing() {
            if std::env::var_os("OXE_VK_ATTN").is_none() {
                assert_eq!(
                    super::super::VkAttnMode::from_env(),
                    if sched::is_apple_silicon() {
                        super::super::VkAttnMode::Off
                    } else {
                        super::super::VkAttnMode::Auto
                    }
                );
            }
            assert_eq!(
                super::super::VkAttnMode::parse("1"),
                super::super::VkAttnMode::On
            );
            assert_eq!(
                super::super::VkAttnMode::parse("0"),
                super::super::VkAttnMode::Off
            );
            assert_eq!(
                super::super::VkAttnMode::parse("auto"),
                super::super::VkAttnMode::Auto
            );
            assert!(!super::super::VkAttnMode::Auto.should_try(512, 128, 6, true));
            assert!(super::super::VkAttnMode::Auto.should_try(1024, 128, 6, true));
            assert!(!super::super::VkAttnMode::Auto.should_try(512, 128, 8, true));
            assert!(super::super::VkAttnMode::Auto.should_try(1024, 128, 8, true));
            assert!(super::super::VkAttnMode::Auto.should_try(1024, 128, 16, true));
            assert!(!super::super::VkAttnMode::Auto.should_try(1024, 128, 12, true));
            assert!(!super::super::VkAttnMode::Auto.should_try(1024, 128, 4, true));
            assert!(!super::super::VkAttnMode::Auto.should_try(2048, 256, 8, true));
            assert!(super::super::VkAttnMode::On.should_try(64, 128, 6, false));
            assert!(super::super::VkAttnMode::On.should_try(64, 128, 8, false));
            assert!(super::super::VkAttnMode::On.should_try(64, 128, 16, false));
            assert!(!super::super::VkAttnMode::Off.should_try(4096, 128, 8, true));

            // Speculative tree/chain verify thresholds (T = 8..=16, pos0 >= 4096 in Auto)
            assert!(!super::super::VkAttnMode::Auto.should_try_verify(7, 4096, 128, 16, true));
            assert!(!super::super::VkAttnMode::Auto.should_try_verify(8, 4095, 128, 16, true));
            assert!(!super::super::VkAttnMode::Auto.should_try_verify(8, 4096, 128, 16, false));
            assert!(!super::super::VkAttnMode::Auto.should_try_verify(17, 4096, 128, 16, true));
            assert!(!super::super::VkAttnMode::Auto.should_try_verify(8, 4096, 256, 8, true));
            assert!(super::super::VkAttnMode::Auto.should_try_verify(8, 4096, 128, 16, true));
            assert!(super::super::VkAttnMode::Auto.should_try_verify(16, 4096, 128, 6, true));
            assert!(super::super::VkAttnMode::Auto.should_try_verify(12, 8192, 128, 8, true));
            assert!(super::super::VkAttnMode::On.should_try_verify(2, 64, 128, 6, false));
            assert!(!super::super::VkAttnMode::On.should_try_verify(8, 0, 128, 16, true));
            assert!(!super::super::VkAttnMode::Off.should_try_verify(16, 8192, 128, 16, true));

            // Strict parity & short-context guard: `OXE_VK_ATTN=1` (prefill) must never hijack
            // `:strict` verify (Plain T=1 is CPU) or short-context `:fast` verify unless
            // `OXE_VK_VERIFY=1` is explicitly requested.
            assert_eq!(
                super::super::VkAttnMode::On.effective_for_verify(false, false),
                super::super::VkAttnMode::Off
            );
            assert_eq!(
                super::super::VkAttnMode::Auto.effective_for_verify(false, false),
                super::super::VkAttnMode::Off
            );
            assert_eq!(
                super::super::VkAttnMode::On.effective_for_verify(true, false),
                super::super::VkAttnMode::Auto
            );
            assert_eq!(
                super::super::VkAttnMode::Off.effective_for_verify(true, true),
                super::super::VkAttnMode::Off
            );
            assert_eq!(
                super::super::VkAttnMode::On.effective_for_verify(false, true),
                super::super::VkAttnMode::On
            );
            assert_eq!(
                super::super::VkAttnMode::Auto.effective_for_verify(false, true),
                super::super::VkAttnMode::On
            );
            assert!(super::super::parse_verify_flag("1"));
            assert!(super::super::parse_verify_flag("true"));
            assert!(!super::super::parse_verify_flag("0"));
            assert!(!super::super::parse_verify_flag(""));
        }

        #[test]
        #[expect(clippy::manual_div_ceil, clippy::needless_range_loop)]
        fn vk_attn_live_adreno_minicpm5_parity_and_speed_5600() {
            let Ok(mut eng) = VkGqaAttn::open() else {
                eprintln!("[vk_attn] skipping live GPU test (Vulkan compute device unavailable)");
                return;
            };

            let hd = VK_ATTN_HD; // 128
            let h = 16usize;
            let h_kv = 2usize;
            let group = VK_ATTN_GQA; // 8
            let scale = 1.0f32 / (hd as f32).sqrt();

            // 1. Parity vs CPU `pfg_kq_f32` AND exact FP64 reference (MiniCPM5 without QK-norm,
            //    including high-magnitude outlier channels where Q[d]*K[d] exceeds FP16 max 65504!).
            let t_par = 37usize;
            let n_ctx_par = 1024usize;
            let pos0_par = 987usize;
            let n_kv_par = pos0_par + t_par; // 1024
            let mut rng = 0xdead_beef_cafe_babe_u64;

            let mut q_f32 = vec![0.0f32; t_par * h * hd];
            for (i, x) in q_f32.iter_mut().enumerate() {
                let mut v = lcg_f32(&mut rng);
                // Inject MiniCPM5-style unnormed outlier channels (Q*K reaches ~100, stress-testing FP32 KQ)
                if i % hd < 2 {
                    v *= 6.0;
                }
                *x = v;
            }
            let mut q16_pfg = vec![0u16; h_kv * t_par * group * hd];
            let mut q_f32_from_f16 = vec![0.0f32; t_par * h * hd];
            let mut tmp16 = vec![0u16; hd];
            for ti in 0..t_par {
                for hi in 0..h {
                    let src = &q_f32[(ti * h + hi) * hd..(ti * h + hi + 1) * hd];
                    ops::fp32_to_fp16(src, &mut tmp16);
                    let c = ((hi / group) * t_par + ti) * group + hi % group;
                    q16_pfg[c * hd..(c + 1) * hd].copy_from_slice(&tmp16);
                    for d in 0..hd {
                        q_f32_from_f16[(ti * h + hi) * hd + d] = h2f(tmp16[d]);
                    }
                }
            }

            let mut k16 = vec![0u16; h_kv * n_ctx_par * hd];
            let mut vt16 = vec![0u16; h_kv * hd * n_ctx_par];
            let mut tmpf = vec![0.0f32; hd];
            for g in 0..h_kv {
                for p in 0..n_kv_par {
                    for d in 0..hd {
                        let mut v = lcg_f32(&mut rng);
                        if d < 2 {
                            v *= 6.0;
                        }
                        tmpf[d] = v;
                    }
                    ops::fp32_to_fp16(
                        &tmpf,
                        &mut k16[(g * n_ctx_par + p) * hd..(g * n_ctx_par + p + 1) * hd],
                    );
                    for d in 0..hd {
                        tmpf[d] = lcg_f32(&mut rng);
                    }
                    ops::fp32_to_fp16(&tmpf, &mut tmp16);
                    for d in 0..hd {
                        vt16[(g * hd + d) * n_ctx_par + p] = tmp16[d];
                    }
                }
            }

            // Exact FP64 reference over the exact F16 Q/K/V inputs
            let mut f64_out = vec![0.0f32; t_par * h * hd];
            for ti in 0..t_par {
                let lim = pos0_par + ti;
                for hi in 0..h {
                    let g = hi / group;
                    let qv = &q_f32_from_f16[(ti * h + hi) * hd..(ti * h + hi + 1) * hd];
                    let mut scores = Vec::with_capacity(lim + 1);
                    let mut m = f64::NEG_INFINITY;
                    for p in 0..=lim {
                        let kb = (g * n_ctx_par + p) * hd;
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += (qv[d] as f64) * (h2f(k16[kb + d]) as f64);
                        }
                        let s = dot * (scale as f64);
                        m = m.max(s);
                        scores.push(s);
                    }
                    let mut l = 0.0f64;
                    let mut acc = vec![0.0f64; hd];
                    for p in 0..=lim {
                        let w = (scores[p] - m).exp();
                        l += w;
                        for d in 0..hd {
                            acc[d] += w * (h2f(vt16[(g * hd + d) * n_ctx_par + p]) as f64);
                        }
                    }
                    let dst = &mut f64_out[(ti * h + hi) * hd..(ti * h + hi + 1) * hd];
                    for d in 0..hd {
                        dst[d] = (acc[d] / l) as f32;
                    }
                }
            }

            // CPU `pfg_kq_f32` reference
            let mut cpu_out = vec![0.0f32; t_par * h * hd];
            let gp = pfattn::GParams::default();
            let gt = gp.tokens_per_unit(group);
            let mut scr = pfattn::Scratch::new_pfg(hd, group);
            for g in 0..h_kv {
                let mut t0 = 0usize;
                while t0 < t_par {
                    let t1 = (t0 + gt).min(t_par);
                    let ncol = (t1 - t0) * group;
                    let c0 = (g * t_par + t0) * group;
                    let tile = pfattn::Tile {
                        hd,
                        ncol,
                        group,
                        pos0: pos0_par + t0,
                        scale,
                        k: unsafe { k16.as_ptr().add(g * n_ctx_par * hd) },
                        vt: unsafe { vt16.as_ptr().add(g * hd * n_ctx_par) },
                        v_stride: n_ctx_par,
                        n_ctx: n_ctx_par,
                        q16: unsafe { q16_pfg.as_ptr().add(c0 * hd) },
                    };
                    unsafe {
                        tile.run_g_kq_f32(&mut scr, gp, None, true);
                    }
                    for col in 0..ncol {
                        let ti = t0 + col / group;
                        let hi = g * group + col % group;
                        cpu_out[(ti * h + hi) * hd..(ti * h + hi + 1) * hd]
                            .copy_from_slice(scr.out(col));
                    }
                    t0 = t1;
                }
            }

            let mut vk_out = vec![0.0f32; t_par * h * hd];
            unsafe {
                eng.run_gqa_f16_vt(
                    t_par,
                    h,
                    h_kv,
                    n_kv_par,
                    pos0_par,
                    scale,
                    q_f32_from_f16.as_ptr(),
                    k16.as_ptr(),
                    n_ctx_par * hd,
                    vt16.as_ptr(),
                    n_ctx_par,
                    vk_out.as_mut_ptr(),
                )
                .expect("vk_attn F16 parity run failed");
            }
            let (max_abs_f64, cos_f64) = compare_f32(&f64_out, &vk_out);
            let (max_abs_f16, cos_f16) = compare_f32(&cpu_out, &vk_out);
            eprintln!(
                "[vk_attn F16 (1024x37)] vs f64: max_abs={max_abs_f64:.3e} cos={cos_f64:.8} | vs pfg_kq_f32: max_abs={max_abs_f16:.3e} cos={cos_f16:.8}"
            );
            assert!(
                max_abs_f64 < 5e-5 && cos_f64 >= 0.999999,
                "vk_attn F16 vs f64 failed: max_abs={max_abs_f64} cos={cos_f64}"
            );
            assert!(
                max_abs_f16 < 2e-4,
                "vk_attn F16 vs pfg_kq_f32 max_abs {max_abs_f16} >= 2e-4"
            );
            assert!(
                cos_f16 >= 0.99999,
                "vk_attn F16 vs pfg_kq_f32 cos {cos_f16} < 0.99999"
            );

            // 2. Q8_0 KV parity vs exact FP64 dequantized Q8_0 reference.
            let mut k8 = vec![0u8; h_kv * n_kv_par * Q8_0_ROW_BYTES];
            let mut v8 = vec![0u8; h_kv * n_kv_par * Q8_0_ROW_BYTES];
            for g in 0..h_kv {
                for p in 0..n_kv_par {
                    for d in 0..hd {
                        tmpf[d] = h2f(k16[(g * n_ctx_par + p) * hd + d]);
                    }
                    quant_q8_row(
                        &tmpf,
                        &mut k8[(g * n_kv_par + p) * Q8_0_ROW_BYTES
                            ..(g * n_kv_par + p + 1) * Q8_0_ROW_BYTES],
                    );
                    for d in 0..hd {
                        tmpf[d] = h2f(vt16[(g * hd + d) * n_ctx_par + p]);
                    }
                    quant_q8_row(
                        &tmpf,
                        &mut v8[(g * n_kv_par + p) * Q8_0_ROW_BYTES
                            ..(g * n_kv_par + p + 1) * Q8_0_ROW_BYTES],
                    );
                }
            }
            let mut ref_q8 = vec![0.0f32; t_par * h * hd];
            let mut kf = vec![0.0f32; hd];
            let mut vf = vec![0.0f32; hd];
            for ti in 0..t_par {
                let lim = pos0_par + ti;
                for hi in 0..h {
                    let g = hi / group;
                    let qv = &q_f32[(ti * h + hi) * hd..(ti * h + hi + 1) * hd];
                    let mut scores = Vec::with_capacity(lim + 1);
                    let mut m = f64::NEG_INFINITY;
                    for p in 0..=lim {
                        deq_q8_row(
                            &k8[(g * n_kv_par + p) * Q8_0_ROW_BYTES
                                ..(g * n_kv_par + p + 1) * Q8_0_ROW_BYTES],
                            &mut kf,
                        );
                        let mut d = 0.0f64;
                        for di in 0..hd {
                            d += (qv[di] as f64) * (kf[di] as f64);
                        }
                        let s = d * (scale as f64);
                        m = m.max(s);
                        scores.push(s);
                    }
                    let mut l = 0.0f64;
                    let mut acc = vec![0.0f64; hd];
                    for p in 0..=lim {
                        let w = (scores[p] - m).exp();
                        l += w;
                        deq_q8_row(
                            &v8[(g * n_kv_par + p) * Q8_0_ROW_BYTES
                                ..(g * n_kv_par + p + 1) * Q8_0_ROW_BYTES],
                            &mut vf,
                        );
                        for di in 0..hd {
                            acc[di] += w * (vf[di] as f64);
                        }
                    }
                    let dst = &mut ref_q8[(ti * h + hi) * hd..(ti * h + hi + 1) * hd];
                    for di in 0..hd {
                        dst[di] = (acc[di] / l) as f32;
                    }
                }
            }
            let mut vk_q8_out = vec![0.0f32; t_par * h * hd];
            unsafe {
                eng.run_gqa_q8(
                    t_par,
                    h,
                    h_kv,
                    n_kv_par,
                    pos0_par,
                    scale,
                    q_f32.as_ptr(),
                    k8.as_ptr(),
                    n_kv_par * Q8_0_ROW_BYTES,
                    v8.as_ptr(),
                    n_kv_par * Q8_0_ROW_BYTES,
                    vk_q8_out.as_mut_ptr(),
                )
                .expect("vk_attn Q8 parity run failed");
            }
            let (max_abs_q8, cos_q8) = compare_f32(&ref_q8, &vk_q8_out);
            eprintln!(
                "[vk_attn Q8_0 vs f64 ref (1024x37)] max_abs={max_abs_q8:.3e} cos={cos_q8:.8}"
            );
            assert!(max_abs_q8 < 2e-4, "vk_attn Q8 max_abs {max_abs_q8} >= 2e-4");
            assert!(cos_q8 >= 0.99999, "vk_attn Q8 cos {cos_q8} < 0.99999");

            // 3. Live speed benchmark at MiniCPM5 shape: `T=1024, n_kv=5600, pos0=4576` (28 layers equiv)!
            let t_b = 1024usize;
            let n_kv_b = 5600usize;
            let n_ctx_b = 5632usize; // multiple of 32 for pfg
            let pos0_b = n_kv_b - t_b; // 4576
            let mut qb_f32 = vec![0.0f32; t_b * h * hd];
            for x in &mut qb_f32 {
                *x = lcg_f32(&mut rng);
            }
            let mut qb16_pfg = vec![0u16; h_kv * t_b * group * hd];
            for ti in 0..t_b {
                for hi in 0..h {
                    let src = &qb_f32[(ti * h + hi) * hd..(ti * h + hi + 1) * hd];
                    let c = ((hi / group) * t_b + ti) * group + hi % group;
                    ops::fp32_to_fp16(src, &mut qb16_pfg[c * hd..(c + 1) * hd]);
                }
            }
            let mut kb16 = vec![0u16; h_kv * n_ctx_b * hd];
            let mut vtb16 = vec![0u16; h_kv * hd * n_ctx_b];
            for g in 0..h_kv {
                for p in 0..n_kv_b {
                    for d in 0..hd {
                        tmpf[d] = lcg_f32(&mut rng);
                    }
                    ops::fp32_to_fp16(
                        &tmpf,
                        &mut kb16[(g * n_ctx_b + p) * hd..(g * n_ctx_b + p + 1) * hd],
                    );
                    ops::fp32_to_fp16(&tmpf, &mut tmp16);
                    for d in 0..hd {
                        vtb16[(g * hd + d) * n_ctx_b + p] = tmp16[d];
                    }
                }
            }

            // Benchmark CPU `pfg_kq_f32` across 8 threads (parallel over `(kvh, block of 16 tokens)`).
            let nth = std::thread::available_parallelism()
                .map_or(8, |n| n.get())
                .min(8);
            let nbg = t_b.div_ceil(gt);
            let total_units = h_kv * nbg;
            let mut cpu_b_out = vec![0.0f32; t_b * h * hd];
            let cpu_run = |out_slice: &mut [f32]| -> f64 {
                let t0 = Instant::now();
                let out_ptr = out_slice.as_mut_ptr() as usize;
                let kb_ptr = kb16.as_ptr() as usize;
                let vtb_ptr = vtb16.as_ptr() as usize;
                let qp_ptr = qb16_pfg.as_ptr() as usize;
                let next_u = std::sync::atomic::AtomicUsize::new(0);
                std::thread::scope(|s| {
                    for _ in 0..nth {
                        s.spawn(|| {
                            let mut lscr = pfattn::Scratch::new_pfg(hd, group);
                            loop {
                                let u = next_u.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if u >= total_units {
                                    break;
                                }
                                let g = u / nbg;
                                let b = u % nbg;
                                let tok0 = b * gt;
                                let tok1 = (tok0 + gt).min(t_b);
                                let ncol = (tok1 - tok0) * group;
                                let c0 = (g * t_b + tok0) * group;
                                let tile = pfattn::Tile {
                                    hd,
                                    ncol,
                                    group,
                                    pos0: pos0_b + tok0,
                                    scale,
                                    k: unsafe { (kb_ptr as *const u16).add(g * n_ctx_b * hd) },
                                    vt: unsafe { (vtb_ptr as *const u16).add(g * hd * n_ctx_b) },
                                    v_stride: n_ctx_b,
                                    n_ctx: n_ctx_b,
                                    q16: unsafe { (qp_ptr as *const u16).add(c0 * hd) },
                                };
                                unsafe {
                                    tile.run_g_kq_f32(&mut lscr, gp, None, true);
                                    for col in 0..ncol {
                                        let ti = tok0 + col / group;
                                        let hi = g * group + col % group;
                                        let dst = (out_ptr as *mut f32).add((ti * h + hi) * hd);
                                        std::ptr::copy_nonoverlapping(
                                            lscr.out(col).as_ptr(),
                                            dst,
                                            hd,
                                        );
                                    }
                                }
                            }
                        });
                    }
                });
                t0.elapsed().as_secs_f64() * 1000.0
            };
            // Warmup + best of 3
            let _ = cpu_run(&mut cpu_b_out);
            let mut best_cpu_ms = f64::INFINITY;
            for _ in 0..3 {
                best_cpu_ms = best_cpu_ms.min(cpu_run(&mut cpu_b_out));
            }

            // Benchmark Adreno Vulkan GQA FlashAttention (F16 KV)
            let mut vk_b_out = vec![0.0f32; t_b * h * hd];
            unsafe {
                eng.run_gqa_f16_vt(
                    t_b,
                    h,
                    h_kv,
                    n_kv_b,
                    pos0_b,
                    scale,
                    qb_f32.as_ptr(),
                    kb16.as_ptr(),
                    n_ctx_b * hd,
                    vtb16.as_ptr(),
                    n_ctx_b,
                    vk_b_out.as_mut_ptr(),
                )
                .expect("vk_attn 5600 warmup failed");
            }
            let mut best_vk_e2e_ms = f64::INFINITY;
            for _ in 0..3 {
                let t0 = Instant::now();
                unsafe {
                    eng.run_gqa_f16_vt(
                        t_b,
                        h,
                        h_kv,
                        n_kv_b,
                        pos0_b,
                        scale,
                        qb_f32.as_ptr(),
                        kb16.as_ptr(),
                        n_ctx_b * hd,
                        vtb16.as_ptr(),
                        n_ctx_b,
                        vk_b_out.as_mut_ptr(),
                    )
                    .expect("vk_attn 5600 bench failed");
                }
                best_vk_e2e_ms = best_vk_e2e_ms.min(t0.elapsed().as_secs_f64() * 1000.0);
            }
            let n_kv_b_pad = (n_kv_b + 63) & !63;
            let pc = PushConstants {
                t: t_b as u32,
                h: h as u32,
                n_kv: n_kv_b as u32,
                pos0: pos0_b as u32,
                scale,
                pad0: (n_kv_b_pad / 4) as u32,
                pad1: n_kv_b_pad as u32,
                pad2: (group / VK_ATTN_GQA) as u32,
            };
            let mut best_vk_gpu_ms = f64::INFINITY;
            for _ in 0..3 {
                let t0 = Instant::now();
                unsafe {
                    eng.dispatch_and_wait(
                        eng.pipe_f16,
                        eng.pl_f16,
                        eng.slots[0].dset_f16,
                        &pc,
                        ((t_b + 7) / 8) as u32,
                        (h / VK_ATTN_GQA) as u32,
                    )
                    .expect("vk_attn pure gpu");
                }
                best_vk_gpu_ms = best_vk_gpu_ms.min(t0.elapsed().as_secs_f64() * 1000.0);
            }

            // Benchmark Adreno Vulkan GQA FlashAttention (Q8_0 KV, native DP4A)
            let mut kb8 = vec![0u8; h_kv * n_kv_b * Q8_0_ROW_BYTES];
            let mut vb8 = vec![0u8; h_kv * n_kv_b * Q8_0_ROW_BYTES];
            for g in 0..h_kv {
                for p in 0..n_kv_b {
                    for d in 0..hd {
                        tmpf[d] = h2f(kb16[(g * n_ctx_b + p) * hd + d]);
                    }
                    quant_q8_row(
                        &tmpf,
                        &mut kb8[(g * n_kv_b + p) * Q8_0_ROW_BYTES
                            ..(g * n_kv_b + p + 1) * Q8_0_ROW_BYTES],
                    );
                    for d in 0..hd {
                        tmpf[d] = h2f(vtb16[(g * hd + d) * n_ctx_b + p]);
                    }
                    quant_q8_row(
                        &tmpf,
                        &mut vb8[(g * n_kv_b + p) * Q8_0_ROW_BYTES
                            ..(g * n_kv_b + p + 1) * Q8_0_ROW_BYTES],
                    );
                }
            }
            unsafe {
                eng.run_gqa_q8(
                    t_b,
                    h,
                    h_kv,
                    n_kv_b,
                    pos0_b,
                    scale,
                    qb_f32.as_ptr(),
                    kb8.as_ptr(),
                    n_kv_b * Q8_0_ROW_BYTES,
                    vb8.as_ptr(),
                    n_kv_b * Q8_0_ROW_BYTES,
                    vk_b_out.as_mut_ptr(),
                )
                .expect("vk_attn Q8 5600 warmup failed");
            }
            let mut best_vk_q8_e2e_ms = f64::INFINITY;
            for _ in 0..3 {
                let t0 = Instant::now();
                unsafe {
                    eng.run_gqa_q8(
                        t_b,
                        h,
                        h_kv,
                        n_kv_b,
                        pos0_b,
                        scale,
                        qb_f32.as_ptr(),
                        kb8.as_ptr(),
                        n_kv_b * Q8_0_ROW_BYTES,
                        vb8.as_ptr(),
                        n_kv_b * Q8_0_ROW_BYTES,
                        vk_b_out.as_mut_ptr(),
                    )
                    .expect("vk_attn Q8 5600 bench failed");
                }
                best_vk_q8_e2e_ms = best_vk_q8_e2e_ms.min(t0.elapsed().as_secs_f64() * 1000.0);
            }
            let q8_stride = if eng.use_q8_dp4a { n_kv_b_pad } else { n_kv_b };
            let pc_q8 = PushConstants {
                t: t_b as u32,
                h: h as u32,
                n_kv: n_kv_b as u32,
                pos0: pos0_b as u32,
                scale,
                pad0: q8_stride as u32,
                pad1: 0,
                pad2: (group / VK_ATTN_GQA) as u32,
            };
            let q8_ngrp = if eng.use_q8_dp4a {
                (t_b + 7) / 8
            } else {
                (t_b + 3) / 4
            };
            let mut best_vk_q8_gpu_ms = f64::INFINITY;
            for _ in 0..3 {
                let t0 = Instant::now();
                unsafe {
                    eng.dispatch_and_wait(
                        eng.pipe_q8,
                        eng.pl_q8,
                        eng.slots[0].dset_q8,
                        &pc_q8,
                        q8_ngrp as u32,
                        (h / VK_ATTN_GQA) as u32,
                    )
                    .expect("vk_attn Q8 pure gpu");
                }
                best_vk_q8_gpu_ms = best_vk_q8_gpu_ms.min(t0.elapsed().as_secs_f64() * 1000.0);
            }

            eprintln!(
                "[MiniCPM5 5600x1024] CPU pfg_kq_f32 ({nth}T)={best_cpu_ms:.2} ms (28L={:.1} ms) | \
                 Adreno F16 e2e={best_vk_e2e_ms:.2} ms pure-GPU={best_vk_gpu_ms:.2} ms (28L={:.1} ms) | \
                 Adreno Q8_0(dp4a={}) e2e={best_vk_q8_e2e_ms:.2} ms pure-GPU={best_vk_q8_gpu_ms:.2} ms (28L={:.1} ms)",
                best_cpu_ms * 28.0,
                best_vk_e2e_ms * 28.0,
                eng.use_q8_dp4a,
                best_vk_q8_e2e_ms * 28.0
            );
        }

        #[test]
        fn gqa16_mixed_and_storage_only_match_fp32() {
            let mut reference = match unsafe { VkGqaAttn::init_device(false, false) } {
                Ok(device) => device,
                Err(err) => {
                    eprintln!("Skipping GQA parity: {err}");
                    return;
                }
            };
            let mut fallback = unsafe { VkGqaAttn::init_device(false, true) }.unwrap();
            let mut mixed = unsafe { VkGqaAttn::init_device(true, false) }.unwrap();
            if reference.pipe_verify_f16 != 0 {
                assert!(mixed.mixed_gqa16);
            }
            let mut seed = 734_u64;
            for (h, t, pos, gated) in [
                (12, 17, 22, true),
                (16, 9, 68, false),
                (32, 1, 0, false),
                (32, 7, 28, true),
                (32, 41, 471, false),
                (32, 13, 4083, true),
            ] {
                let stride = (pos + t + 7) & !3;
                let mut floats = |len| (0..len).map(|_| lcg_f32(&mut seed)).collect::<Vec<_>>();
                let mut q = floats(t * h * 128);
                let gate = floats(q.len());
                let mut halves = || {
                    floats(2 * stride * 128)
                        .into_iter()
                        .map(oxn::tiles::f32_to_half)
                        .collect::<Vec<_>>()
                };
                let mut k = halves();
                let v = halves();
                if pos == 28 {
                    // An unnormalized query-key product exceeds half range.
                    q[0] = 512.0;
                    k[0] = oxn::tiles::f32_to_half(256.0);
                }
                let run = |eng: &mut VkGqaAttn| {
                    let mut out = vec![0.0; q.len()];
                    unsafe {
                        eng.run_gqa_f16_vt_gated(
                            t,
                            h,
                            2,
                            pos + t,
                            pos,
                            128f32.sqrt().recip(),
                            q.as_ptr(),
                            k.as_ptr(),
                            stride * 128,
                            v.as_ptr(),
                            stride,
                            gated.then_some(VkGateInput::contiguous(gate.as_ptr(), h)),
                            out.as_mut_ptr(),
                        )
                        .unwrap();
                    }
                    out
                };
                let expected = run(&mut reference);
                for (name, engine) in [("storage", &mut fallback), ("mixed", &mut mixed)] {
                    let result = run(engine);
                    assert!(result.iter().all(|v| v.is_finite()));
                    let (max, cos) = compare_f32(&expected, &result);
                    eprintln!("{name} H={h} T={t} pos={pos} max={max} cos={cos:.10}");
                    assert!(cos >= 0.99999);
                }
            }
        }

        #[test]
        fn vk_attn_live_adreno_minicpm5_gqa16_parity() {
            let Ok(mut eng) = VkGqaAttn::open() else {
                eprintln!(
                    "[vk_attn] skipping live GQA=16 GPU test (Vulkan compute device unavailable)"
                );
                return;
            };

            if std::env::var("OXE_VK_ATTN_F16").as_deref() == Ok("1") && eng.pipe_verify_f16 != 0 {
                assert!(eng.mixed_gqa16, "mixed parity requires the mixed pipeline");
            }
            for n in [64, 512, 2048, 4096] {
                check_minicpm5_gqa16(&mut eng, n);
            }
        }

        #[expect(clippy::needless_range_loop)]
        fn check_minicpm5_gqa16(eng: &mut VkGqaAttn, n_kv_par: usize) {
            // Real MiniCPM5-15B-A2.5B shape: H = 32, H_kv = 2, D = 128 -> GQA = 16!
            let hd = VK_ATTN_HD; // 128
            let h = 32usize;
            let h_kv = 2usize;
            let group = h / h_kv; // 16
            let scale = 1.0f32 / (hd as f32).sqrt();

            let t_par = 41usize;
            let n_ctx_par = n_kv_par;
            let pos0_par = n_kv_par - t_par;
            let mut rng = 0x1234_5678_9abc_def0_u64;

            let mut q_f32 = vec![0.0f32; t_par * h * hd];
            for (i, x) in q_f32.iter_mut().enumerate() {
                let mut v = lcg_f32(&mut rng);
                if i % hd < 2 {
                    v *= 6.0;
                }
                *x = v;
            }
            let mut q_f32_from_f16 = vec![0.0f32; t_par * h * hd];
            let mut tmp16 = vec![0u16; hd];
            for ti in 0..t_par {
                for hi in 0..h {
                    let src = &q_f32[(ti * h + hi) * hd..(ti * h + hi + 1) * hd];
                    ops::fp32_to_fp16(src, &mut tmp16);
                    for d in 0..hd {
                        q_f32_from_f16[(ti * h + hi) * hd + d] = h2f(tmp16[d]);
                    }
                }
            }

            let mut k16 = vec![0u16; h_kv * n_ctx_par * hd];
            let mut vt16 = vec![0u16; h_kv * hd * n_ctx_par];
            let mut tmpf = vec![0.0f32; hd];
            for g in 0..h_kv {
                for p in 0..n_kv_par {
                    for d in 0..hd {
                        let mut v = lcg_f32(&mut rng);
                        if d < 2 {
                            v *= 6.0;
                        }
                        tmpf[d] = v;
                    }
                    ops::fp32_to_fp16(
                        &tmpf,
                        &mut k16[(g * n_ctx_par + p) * hd..(g * n_ctx_par + p + 1) * hd],
                    );
                    for d in 0..hd {
                        tmpf[d] = lcg_f32(&mut rng);
                    }
                    ops::fp32_to_fp16(&tmpf, &mut tmp16);
                    for d in 0..hd {
                        vt16[(g * hd + d) * n_ctx_par + p] = tmp16[d];
                    }
                }
            }

            // 1. Exact FP64 reference over F16 K/V (GQA=16: heads 0..16 -> KV head 0, 16..32 -> KV head 1)
            let mut f64_out = vec![0.0f32; t_par * h * hd];
            for ti in 0..t_par {
                let lim = pos0_par + ti;
                for hi in 0..h {
                    let g = hi / group;
                    let qv = &q_f32_from_f16[(ti * h + hi) * hd..(ti * h + hi + 1) * hd];
                    let mut scores = Vec::with_capacity(lim + 1);
                    let mut m = f64::NEG_INFINITY;
                    for p in 0..=lim {
                        let kb = (g * n_ctx_par + p) * hd;
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += (qv[d] as f64) * (h2f(k16[kb + d]) as f64);
                        }
                        let s = dot * (scale as f64);
                        m = m.max(s);
                        scores.push(s);
                    }
                    let mut l = 0.0f64;
                    let mut acc = vec![0.0f64; hd];
                    for p in 0..=lim {
                        let w = (scores[p] - m).exp();
                        l += w;
                        for d in 0..hd {
                            acc[d] += w * (h2f(vt16[(g * hd + d) * n_ctx_par + p]) as f64);
                        }
                    }
                    let dst = &mut f64_out[(ti * h + hi) * hd..(ti * h + hi + 1) * hd];
                    for d in 0..hd {
                        dst[d] = (acc[d] / l) as f32;
                    }
                }
            }

            let gate: Vec<_> = (0..f64_out.len()).map(|_| lcg_f32(&mut rng)).collect();
            for gated in [false, true] {
                let mut vk_out = vec![f32::NAN; f64_out.len()];
                if gated {
                    for (x, &g) in f64_out.iter_mut().zip(&gate) {
                        *x = (f64::from(*x) / (1.0 + (-f64::from(g)).exp())) as f32;
                    }
                }
                unsafe {
                    eng.run_gqa_f16_vt_gated(
                        t_par,
                        h,
                        h_kv,
                        n_kv_par,
                        pos0_par,
                        scale,
                        q_f32_from_f16.as_ptr(),
                        k16.as_ptr(),
                        n_ctx_par * hd,
                        vt16.as_ptr(),
                        n_ctx_par,
                        gated.then_some(VkGateInput::contiguous(gate.as_ptr(), h)),
                        vk_out.as_mut_ptr(),
                    )
                    .expect("vk_attn GQA=16 F16 parity run failed");
                }
                assert!(vk_out.iter().all(|x| x.is_finite()));
                let (max_abs, cos) = compare_f32(&f64_out, &vk_out);
                eprintln!(
                    "[GQA16 mixed={} n={n_kv_par} gated={gated}] vs f64: max_abs={max_abs:.6e} cos={cos:.10}",
                    eng.mixed_gqa16
                );
                assert!(cos >= 0.99999);
                if eng.mixed_gqa16 {
                    assert!(max_abs < 5e-3);
                } else {
                    assert!(max_abs < 2e-4);
                }
            }

            if n_kv_par != 512 {
                return;
            }

            // 2. Q8_0 KV parity at GQA=16 (H=32, H_kv=2, D=128)
            let mut k8 = vec![0u8; h_kv * n_kv_par * Q8_0_ROW_BYTES];
            let mut v8 = vec![0u8; h_kv * n_kv_par * Q8_0_ROW_BYTES];
            for g in 0..h_kv {
                for p in 0..n_kv_par {
                    for d in 0..hd {
                        tmpf[d] = h2f(k16[(g * n_ctx_par + p) * hd + d]);
                    }
                    quant_q8_row(
                        &tmpf,
                        &mut k8[(g * n_kv_par + p) * Q8_0_ROW_BYTES
                            ..(g * n_kv_par + p + 1) * Q8_0_ROW_BYTES],
                    );
                    for d in 0..hd {
                        tmpf[d] = h2f(vt16[(g * hd + d) * n_ctx_par + p]);
                    }
                    quant_q8_row(
                        &tmpf,
                        &mut v8[(g * n_kv_par + p) * Q8_0_ROW_BYTES
                            ..(g * n_kv_par + p + 1) * Q8_0_ROW_BYTES],
                    );
                }
            }
            let mut ref_q8 = vec![0.0f32; t_par * h * hd];
            let mut kf = vec![0.0f32; hd];
            let mut vf = vec![0.0f32; hd];
            for ti in 0..t_par {
                let lim = pos0_par + ti;
                for hi in 0..h {
                    let g = hi / group;
                    let qv = &q_f32[(ti * h + hi) * hd..(ti * h + hi + 1) * hd];
                    let mut scores = Vec::with_capacity(lim + 1);
                    let mut m = f64::NEG_INFINITY;
                    for p in 0..=lim {
                        deq_q8_row(
                            &k8[(g * n_kv_par + p) * Q8_0_ROW_BYTES
                                ..(g * n_kv_par + p + 1) * Q8_0_ROW_BYTES],
                            &mut kf,
                        );
                        let mut d = 0.0f64;
                        for di in 0..hd {
                            d += (qv[di] as f64) * (kf[di] as f64);
                        }
                        let s = d * (scale as f64);
                        m = m.max(s);
                        scores.push(s);
                    }
                    let mut l = 0.0f64;
                    let mut acc = vec![0.0f64; hd];
                    for p in 0..=lim {
                        let w = (scores[p] - m).exp();
                        l += w;
                        deq_q8_row(
                            &v8[(g * n_kv_par + p) * Q8_0_ROW_BYTES
                                ..(g * n_kv_par + p + 1) * Q8_0_ROW_BYTES],
                            &mut vf,
                        );
                        for di in 0..hd {
                            acc[di] += w * (vf[di] as f64);
                        }
                    }
                    let dst = &mut ref_q8[(ti * h + hi) * hd..(ti * h + hi + 1) * hd];
                    for di in 0..hd {
                        dst[di] = (acc[di] / l) as f32;
                    }
                }
            }
            let mut vk_q8_out = vec![0.0f32; t_par * h * hd];
            unsafe {
                eng.run_gqa_q8(
                    t_par,
                    h,
                    h_kv,
                    n_kv_par,
                    pos0_par,
                    scale,
                    q_f32.as_ptr(),
                    k8.as_ptr(),
                    n_kv_par * Q8_0_ROW_BYTES,
                    v8.as_ptr(),
                    n_kv_par * Q8_0_ROW_BYTES,
                    vk_q8_out.as_mut_ptr(),
                )
                .expect("vk_attn GQA=16 Q8 parity run failed");
            }
            let (max_abs_q8, cos_q8) = compare_f32(&ref_q8, &vk_q8_out);
            eprintln!(
                "[vk_attn GQA=16 Q8_0 (H=32,H_kv=2,D=128)] vs f64: max_abs={max_abs_q8:.3e} cos={cos_q8:.8}"
            );
            assert!(
                max_abs_q8 < 2e-4,
                "vk_attn GQA=16 Q8 max_abs {max_abs_q8} >= 2e-4"
            );
            assert!(
                cos_q8 >= 0.99999,
                "vk_attn GQA=16 Q8 cos {cos_q8} < 0.99999"
            );
        }

        #[test]
        #[expect(clippy::needless_range_loop)]
        fn vk_attn_live_adreno_nanbeige_gqa6_parity() {
            let Ok(mut eng) = VkGqaAttn::open() else {
                eprintln!(
                    "[vk_attn] skipping live GQA=6 GPU test (Vulkan compute device unavailable)"
                );
                return;
            };

            // Real Nanbeige4.3-3B shape: H = 48, H_kv = 8, D = 128 -> GQA = 6!
            let hd = VK_ATTN_HD; // 128
            let h = 48usize;
            let h_kv = 8usize;
            let group = h / h_kv; // 6
            let scale = 1.0f32 / (hd as f32).sqrt();

            let t_par = 37usize;
            let n_ctx_par = 512usize;
            let pos0_par = 475usize;
            let n_kv_par = pos0_par + t_par; // 512
            let mut rng = 0xfeed_face_cafe_0006_u64;

            let mut q_f32 = vec![0.0f32; t_par * h * hd];
            for (i, x) in q_f32.iter_mut().enumerate() {
                let mut v = lcg_f32(&mut rng);
                if i % hd < 2 {
                    v *= 6.0;
                }
                *x = v;
            }
            let mut q16_pfg = vec![0u16; h_kv * t_par * group * hd];
            let mut q_f32_from_f16 = vec![0.0f32; t_par * h * hd];
            let mut tmp16 = vec![0u16; hd];
            for ti in 0..t_par {
                for hi in 0..h {
                    let src = &q_f32[(ti * h + hi) * hd..(ti * h + hi + 1) * hd];
                    ops::fp32_to_fp16(src, &mut tmp16);
                    let c = ((hi / group) * t_par + ti) * group + hi % group;
                    q16_pfg[c * hd..(c + 1) * hd].copy_from_slice(&tmp16);
                    for d in 0..hd {
                        q_f32_from_f16[(ti * h + hi) * hd + d] = h2f(tmp16[d]);
                    }
                }
            }

            let mut k16 = vec![0u16; h_kv * n_ctx_par * hd];
            let mut vt16 = vec![0u16; h_kv * hd * n_ctx_par];
            let mut tmpf = vec![0.0f32; hd];
            for g in 0..h_kv {
                for p in 0..n_kv_par {
                    for d in 0..hd {
                        let mut v = lcg_f32(&mut rng);
                        if d < 2 {
                            v *= 6.0;
                        }
                        tmpf[d] = v;
                    }
                    ops::fp32_to_fp16(
                        &tmpf,
                        &mut k16[(g * n_ctx_par + p) * hd..(g * n_ctx_par + p + 1) * hd],
                    );
                    for d in 0..hd {
                        tmpf[d] = lcg_f32(&mut rng);
                    }
                    ops::fp32_to_fp16(&tmpf, &mut tmp16);
                    for d in 0..hd {
                        vt16[(g * hd + d) * n_ctx_par + p] = tmp16[d];
                    }
                }
            }

            // 1. Exact FP64 reference + CPU `pfg_kq_f32` reference for GQA = 6 (F16 KV)
            let mut f64_out = vec![0.0f32; t_par * h * hd];
            for ti in 0..t_par {
                let lim = pos0_par + ti;
                for hi in 0..h {
                    let g = hi / group;
                    let qv = &q_f32_from_f16[(ti * h + hi) * hd..(ti * h + hi + 1) * hd];
                    let mut scores = Vec::with_capacity(lim + 1);
                    let mut m = f64::NEG_INFINITY;
                    for p in 0..=lim {
                        let kb = (g * n_ctx_par + p) * hd;
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += (qv[d] as f64) * (h2f(k16[kb + d]) as f64);
                        }
                        let s = dot * (scale as f64);
                        m = m.max(s);
                        scores.push(s);
                    }
                    let mut l = 0.0f64;
                    let mut acc = vec![0.0f64; hd];
                    for p in 0..=lim {
                        let w = (scores[p] - m).exp();
                        l += w;
                        for d in 0..hd {
                            acc[d] += w * (h2f(vt16[(g * hd + d) * n_ctx_par + p]) as f64);
                        }
                    }
                    let dst = &mut f64_out[(ti * h + hi) * hd..(ti * h + hi + 1) * hd];
                    for d in 0..hd {
                        dst[d] = (acc[d] / l) as f32;
                    }
                }
            }

            let mut cpu_out = vec![0.0f32; t_par * h * hd];
            let gp = pfattn::GParams::default();
            let gt = gp.tokens_per_unit(group);
            let mut scr = pfattn::Scratch::new_pfg(hd, group);
            for g in 0..h_kv {
                let mut t0 = 0usize;
                while t0 < t_par {
                    let t1 = (t0 + gt).min(t_par);
                    let ncol = (t1 - t0) * group;
                    let c0 = (g * t_par + t0) * group;
                    let tile = pfattn::Tile {
                        hd,
                        ncol,
                        group,
                        pos0: pos0_par + t0,
                        scale,
                        k: unsafe { k16.as_ptr().add(g * n_ctx_par * hd) },
                        vt: unsafe { vt16.as_ptr().add(g * hd * n_ctx_par) },
                        v_stride: n_ctx_par,
                        n_ctx: n_ctx_par,
                        q16: unsafe { q16_pfg.as_ptr().add(c0 * hd) },
                    };
                    unsafe {
                        tile.run_g_kq_f32(&mut scr, gp, None, true);
                    }
                    for col in 0..ncol {
                        let ti = t0 + col / group;
                        let hi = g * group + col % group;
                        cpu_out[(ti * h + hi) * hd..(ti * h + hi + 1) * hd]
                            .copy_from_slice(scr.out(col));
                    }
                    t0 = t1;
                }
            }

            let mut vk_out = vec![0.0f32; t_par * h * hd];
            unsafe {
                eng.run_gqa_f16_vt(
                    t_par,
                    h,
                    h_kv,
                    n_kv_par,
                    pos0_par,
                    scale,
                    q_f32_from_f16.as_ptr(),
                    k16.as_ptr(),
                    n_ctx_par * hd,
                    vt16.as_ptr(),
                    n_ctx_par,
                    vk_out.as_mut_ptr(),
                )
                .expect("vk_attn GQA=6 F16 parity run failed");
            }
            let (max_abs_f64, cos_f64) = compare_f32(&f64_out, &vk_out);
            let (max_abs_pfg, cos_pfg) = compare_f32(&cpu_out, &vk_out);
            eprintln!(
                "[vk_attn GQA=6 F16 (H=48,H_kv=8,D=128)] vs f64: max_abs={max_abs_f64:.3e} cos={cos_f64:.8} | vs pfg_kq_f32: max_abs={max_abs_pfg:.3e} cos={cos_pfg:.8}"
            );
            assert!(
                max_abs_f64 < 5e-5 && cos_f64 >= 0.999999,
                "vk_attn GQA=6 F16 vs f64 failed: max_abs={max_abs_f64} cos={cos_f64}"
            );
            assert!(
                max_abs_pfg < 2e-4 && cos_pfg >= 0.99999,
                "vk_attn GQA=6 F16 vs pfg_kq_f32 failed: max_abs={max_abs_pfg} cos={cos_pfg}"
            );

            // 2. Q8_0 KV parity at GQA = 6 (H = 48, H_kv = 8, D = 128)
            let mut k8 = vec![0u8; h_kv * n_kv_par * Q8_0_ROW_BYTES];
            let mut v8 = vec![0u8; h_kv * n_kv_par * Q8_0_ROW_BYTES];
            for g in 0..h_kv {
                for p in 0..n_kv_par {
                    for d in 0..hd {
                        tmpf[d] = h2f(k16[(g * n_ctx_par + p) * hd + d]);
                    }
                    quant_q8_row(
                        &tmpf,
                        &mut k8[(g * n_kv_par + p) * Q8_0_ROW_BYTES
                            ..(g * n_kv_par + p + 1) * Q8_0_ROW_BYTES],
                    );
                    for d in 0..hd {
                        tmpf[d] = h2f(vt16[(g * hd + d) * n_ctx_par + p]);
                    }
                    quant_q8_row(
                        &tmpf,
                        &mut v8[(g * n_kv_par + p) * Q8_0_ROW_BYTES
                            ..(g * n_kv_par + p + 1) * Q8_0_ROW_BYTES],
                    );
                }
            }
            let mut ref_q8 = vec![0.0f32; t_par * h * hd];
            let mut kf = vec![0.0f32; hd];
            let mut vf = vec![0.0f32; hd];
            for ti in 0..t_par {
                let lim = pos0_par + ti;
                for hi in 0..h {
                    let g = hi / group;
                    let qv = &q_f32[(ti * h + hi) * hd..(ti * h + hi + 1) * hd];
                    let mut scores = Vec::with_capacity(lim + 1);
                    let mut m = f64::NEG_INFINITY;
                    for p in 0..=lim {
                        deq_q8_row(
                            &k8[(g * n_kv_par + p) * Q8_0_ROW_BYTES
                                ..(g * n_kv_par + p + 1) * Q8_0_ROW_BYTES],
                            &mut kf,
                        );
                        let mut d = 0.0f64;
                        for di in 0..hd {
                            d += (qv[di] as f64) * (kf[di] as f64);
                        }
                        let s = d * (scale as f64);
                        m = m.max(s);
                        scores.push(s);
                    }
                    let mut l = 0.0f64;
                    let mut acc = vec![0.0f64; hd];
                    for p in 0..=lim {
                        let w = (scores[p] - m).exp();
                        l += w;
                        deq_q8_row(
                            &v8[(g * n_kv_par + p) * Q8_0_ROW_BYTES
                                ..(g * n_kv_par + p + 1) * Q8_0_ROW_BYTES],
                            &mut vf,
                        );
                        for di in 0..hd {
                            acc[di] += w * (vf[di] as f64);
                        }
                    }
                    let dst = &mut ref_q8[(ti * h + hi) * hd..(ti * h + hi + 1) * hd];
                    for di in 0..hd {
                        dst[di] = (acc[di] / l) as f32;
                    }
                }
            }
            let mut vk_q8_out = vec![0.0f32; t_par * h * hd];
            unsafe {
                eng.run_gqa_q8(
                    t_par,
                    h,
                    h_kv,
                    n_kv_par,
                    pos0_par,
                    scale,
                    q_f32.as_ptr(),
                    k8.as_ptr(),
                    n_kv_par * Q8_0_ROW_BYTES,
                    v8.as_ptr(),
                    n_kv_par * Q8_0_ROW_BYTES,
                    vk_q8_out.as_mut_ptr(),
                )
                .expect("vk_attn GQA=6 Q8 parity run failed");
            }
            let (max_abs_q8, cos_q8) = compare_f32(&ref_q8, &vk_q8_out);
            eprintln!(
                "[vk_attn GQA=6 Q8_0 (H=48,H_kv=8,D=128)] vs f64: max_abs={max_abs_q8:.3e} cos={cos_q8:.8}"
            );
            assert!(
                max_abs_q8 < 2e-4,
                "vk_attn GQA=6 Q8 max_abs {max_abs_q8} >= 2e-4"
            );
            assert!(cos_q8 >= 0.99999, "vk_attn GQA=6 Q8 cos {cos_q8} < 0.99999");
        }

        #[test]
        fn vk_attn_zerocopy_flag_and_alignment_checks() {
            use super::super::parse_zerocopy_flag;
            assert!(parse_zerocopy_flag("1"));
            assert!(parse_zerocopy_flag("auto"));
            assert!(parse_zerocopy_flag("on"));
            assert!(parse_zerocopy_flag("true"));
            assert!(!parse_zerocopy_flag("0"));
            assert!(!parse_zerocopy_flag("off"));
            assert!(!parse_zerocopy_flag("false"));
            assert!(!parse_zerocopy_flag(" FALSE "));

            assert!(host_import_eligible(0x10000, 4096, 4096));
            assert!(host_import_eligible(0x10000, 8192, 4096));
            assert!(!host_import_eligible(0, 4096, 4096));
            assert!(!host_import_eligible(0x10000, 0, 4096));
            assert!(!host_import_eligible(0x10004, 4096, 4096));
            assert!(!host_import_eligible(0x10000, 4092, 4096));
            assert!(!host_import_eligible(0x10000, 4096, 0));
            assert!(!host_import_eligible(0x10000, 4096, 3000));

            // Pre-dispatch cache headroom must evict BEFORE acquiring Q/Out/Gate or K/V so a
            // second import in the same dispatch can never destroy the first handle (Codex P1).
            assert!(!host_import_needs_eviction(
                MAX_SCRATCH_HOST_CACHE - 3,
                3,
                MAX_SCRATCH_HOST_CACHE
            ));
            assert!(host_import_needs_eviction(
                MAX_SCRATCH_HOST_CACHE - 2,
                3,
                MAX_SCRATCH_HOST_CACHE
            ));
            assert!(host_import_needs_eviction(
                MAX_SCRATCH_HOST_CACHE - 1,
                2,
                MAX_SCRATCH_HOST_CACHE
            ));
            assert!(!host_import_needs_eviction(
                MAX_KV_HOST_CACHE - 2,
                2,
                MAX_KV_HOST_CACHE
            ));
            assert!(host_import_needs_eviction(
                MAX_KV_HOST_CACHE - 1,
                2,
                MAX_KV_HOST_CACHE
            ));
        }

        #[test]
        fn vk_attn_live_adreno_zerocopy_and_staging_parity() {
            let Ok(mut eng) = VkGqaAttn::open() else {
                eprintln!(
                    "[vk_attn] skipping live zero-copy test (Vulkan compute device unavailable)"
                );
                return;
            };
            // Allocate 4096-aligned contiguous Q, K, V^T, O buffers (n_kv = 128, T = 16, H = 16, H_kv = 2)
            // so every buffer satisfies page alignment & tight-stride zero-copy eligibility when
            // `VK_EXT_external_memory_host` is present, and hits the fast contiguous staging path
            // on Turnip 26.3.1.
            let (t, h, h_kv, n_kv, pos0, hd) =
                (16usize, 16usize, 2usize, 128usize, 112usize, VK_ATTN_HD);
            let scale = 1.0f32 / (hd as f32).sqrt();
            let alloc_aligned = |bytes: usize| -> (*mut u8, std::alloc::Layout) {
                let lay = std::alloc::Layout::from_size_align(bytes, 4096).unwrap();
                let ptr = unsafe { std::alloc::alloc_zeroed(lay) };
                assert!(!ptr.is_null());
                (ptr, lay)
            };
            let q_bytes = t * h * hd * 4;
            let kv_bytes = h_kv * n_kv * hd * 2;
            let (q_ptr, q_lay) = alloc_aligned(q_bytes);
            let (k_ptr, k_lay) = alloc_aligned(kv_bytes);
            let (vt_ptr, vt_lay) = alloc_aligned(kv_bytes);
            let (o_on_ptr, o_on_lay) = alloc_aligned(q_bytes);
            let (o_off_ptr, o_off_lay) = alloc_aligned(q_bytes);

            let mut rng = 0x1234_5678_9abc_def0_u64;
            unsafe {
                let qs = std::slice::from_raw_parts_mut(q_ptr as *mut f32, t * h * hd);
                for x in qs.iter_mut() {
                    *x = lcg_f32(&mut rng);
                }
                let k_f32: Vec<f32> = (0..h_kv * n_kv * hd).map(|_| lcg_f32(&mut rng)).collect();
                let ks = std::slice::from_raw_parts_mut(k_ptr as *mut u16, h_kv * n_kv * hd);
                ops::fp32_to_fp16(&k_f32, ks);
                let vt_f32: Vec<f32> = (0..h_kv * hd * n_kv).map(|_| lcg_f32(&mut rng)).collect();
                let vts = std::slice::from_raw_parts_mut(vt_ptr as *mut u16, h_kv * hd * n_kv);
                ops::fp32_to_fp16(&vt_f32, vts);

                eng.set_zerocopy_enabled(true);
                eng.run_gqa_f16_vt(
                    t,
                    h,
                    h_kv,
                    n_kv,
                    pos0,
                    scale,
                    q_ptr as *const f32,
                    k_ptr as *const u16,
                    n_kv * hd,
                    vt_ptr as *const u16,
                    n_kv,
                    o_on_ptr as *mut f32,
                )
                .expect("vk_attn zerocopy=on failed");

                eng.set_zerocopy_enabled(false);
                eng.run_gqa_f16_vt(
                    t,
                    h,
                    h_kv,
                    n_kv,
                    pos0,
                    scale,
                    q_ptr as *const f32,
                    k_ptr as *const u16,
                    n_kv * hd,
                    vt_ptr as *const u16,
                    n_kv,
                    o_off_ptr as *mut f32,
                )
                .expect("vk_attn zerocopy=off failed");

                let o_on = std::slice::from_raw_parts(o_on_ptr as *const f32, t * h * hd);
                let o_off = std::slice::from_raw_parts(o_off_ptr as *const f32, t * h * hd);
                let (max_abs, cos) = compare_f32(o_on, o_off);
                eprintln!(
                    "[vk_attn zerocopy (ext_mem_host={})] on vs off: max_abs={max_abs:.3e} cos={cos:.8}",
                    eng.has_external_memory_host()
                );
                assert!(max_abs < 1e-6, "zerocopy on vs off max_abs={max_abs}");
                assert!(cos >= 0.999999, "zerocopy on vs off cos={cos}");

                std::alloc::dealloc(q_ptr, q_lay);
                std::alloc::dealloc(k_ptr, k_lay);
                std::alloc::dealloc(vt_ptr, vt_lay);
                std::alloc::dealloc(o_on_ptr, o_on_lay);
                std::alloc::dealloc(o_off_ptr, o_off_lay);
            }
        }

        #[test]
        #[expect(clippy::needless_range_loop)]
        fn vk_attn_live_adreno_fused_gate_and_async_2slot_parity() {
            let Ok(mut eng) = VkGqaAttn::open() else {
                eprintln!("[vk_attn] skipping live fused-gate/async test (Vulkan unavailable)");
                return;
            };
            let hd = VK_ATTN_HD;
            let h = 16usize;
            let h_kv = 2usize;
            let group = h / h_kv;
            let scale = 1.0f32 / (hd as f32).sqrt();
            let t = 64usize;
            let n_a = 32usize;
            let n_b = t - n_a;
            let pos0 = 256usize;
            let n_kv = pos0 + t; // 320 (aligned to 64 for uA -> uB shared KV test)
            let mut rng = 0xa5a5_1234_5678_9def_u64;

            let mut q_f32 = vec![0.0f32; t * h * hd];
            let mut gate_contig = vec![0.0f32; t * h * hd];
            let mut gate_interleaved = vec![0.0f32; t * h * 2 * hd];
            for ti in 0..t {
                for hi in 0..h {
                    for d in 0..hd {
                        let mut qv = lcg_f32(&mut rng);
                        if d < 2 {
                            qv *= 6.0;
                        }
                        let gv = lcg_f32(&mut rng) * 2.0;
                        q_f32[(ti * h + hi) * hd + d] = qv;
                        gate_contig[(ti * h + hi) * hd + d] = gv;
                        gate_interleaved[(ti * h + hi) * 2 * hd + d] = qv;
                        gate_interleaved[(ti * h + hi) * 2 * hd + hd + d] = gv;
                    }
                }
            }
            let mut k16 = vec![0u16; h_kv * n_kv * hd];
            let mut vt16 = vec![0u16; h_kv * hd * n_kv];
            let mut k8 = vec![0u8; h_kv * n_kv * Q8_0_ROW_BYTES];
            let mut v8 = vec![0u8; h_kv * n_kv * Q8_0_ROW_BYTES];
            let mut tmpf = vec![0.0f32; hd];
            let mut tmp16 = vec![0u16; hd];
            for g in 0..h_kv {
                for p in 0..n_kv {
                    for d in 0..hd {
                        let mut v = lcg_f32(&mut rng);
                        if d < 2 {
                            v *= 6.0;
                        }
                        tmpf[d] = v;
                    }
                    ops::fp32_to_fp16(
                        &tmpf,
                        &mut k16[(g * n_kv + p) * hd..(g * n_kv + p + 1) * hd],
                    );
                    quant_q8_row(
                        &tmpf,
                        &mut k8
                            [(g * n_kv + p) * Q8_0_ROW_BYTES..(g * n_kv + p + 1) * Q8_0_ROW_BYTES],
                    );
                    for d in 0..hd {
                        tmpf[d] = lcg_f32(&mut rng);
                    }
                    ops::fp32_to_fp16(&tmpf, &mut tmp16);
                    for d in 0..hd {
                        vt16[(g * hd + d) * n_kv + p] = tmp16[d];
                    }
                    quant_q8_row(
                        &tmpf,
                        &mut v8
                            [(g * n_kv + p) * Q8_0_ROW_BYTES..(g * n_kv + p + 1) * Q8_0_ROW_BYTES],
                    );
                }
            }

            // 1. Fused gate parity (F16 + Q8_0, contiguous MiniCPM5 & strided interleaved)
            let mut f16_raw = vec![0.0f32; t * h * hd];
            let mut f16_gated_c = vec![0.0f32; t * h * hd];
            let mut f16_gated_i = vec![0.0f32; t * h * hd];
            let mut q8_raw = vec![0.0f32; t * h * hd];
            let mut q8_gated_c = vec![0.0f32; t * h * hd];
            unsafe {
                eng.run_gqa_f16_vt(
                    t,
                    h,
                    h_kv,
                    n_kv,
                    pos0,
                    scale,
                    q_f32.as_ptr(),
                    k16.as_ptr(),
                    n_kv * hd,
                    vt16.as_ptr(),
                    n_kv,
                    f16_raw.as_mut_ptr(),
                )
                .expect("f16 raw");
                eng.run_gqa_f16_vt_gated(
                    t,
                    h,
                    h_kv,
                    n_kv,
                    pos0,
                    scale,
                    q_f32.as_ptr(),
                    k16.as_ptr(),
                    n_kv * hd,
                    vt16.as_ptr(),
                    n_kv,
                    Some(VkGateInput::contiguous(gate_contig.as_ptr(), h)),
                    f16_gated_c.as_mut_ptr(),
                )
                .expect("f16 gated contig");
                eng.run_gqa_f16_vt_gated(
                    t,
                    h,
                    h_kv,
                    n_kv,
                    pos0,
                    scale,
                    q_f32.as_ptr(),
                    k16.as_ptr(),
                    n_kv * hd,
                    vt16.as_ptr(),
                    n_kv,
                    Some(VkGateInput::interleaved(
                        gate_interleaved.as_ptr().add(hd),
                        h,
                    )),
                    f16_gated_i.as_mut_ptr(),
                )
                .expect("f16 gated interleaved");
                eng.run_gqa_q8(
                    t,
                    h,
                    h_kv,
                    n_kv,
                    pos0,
                    scale,
                    q_f32.as_ptr(),
                    k8.as_ptr(),
                    n_kv * Q8_0_ROW_BYTES,
                    v8.as_ptr(),
                    n_kv * Q8_0_ROW_BYTES,
                    q8_raw.as_mut_ptr(),
                )
                .expect("q8 raw");
                eng.run_gqa_q8_gated(
                    t,
                    h,
                    h_kv,
                    n_kv,
                    pos0,
                    scale,
                    q_f32.as_ptr(),
                    k8.as_ptr(),
                    n_kv * Q8_0_ROW_BYTES,
                    v8.as_ptr(),
                    n_kv * Q8_0_ROW_BYTES,
                    Some(VkGateInput::contiguous(gate_contig.as_ptr(), h)),
                    q8_gated_c.as_mut_ptr(),
                )
                .expect("q8 gated contig");
            }
            let f16_ref_gated: Vec<f32> = f16_raw
                .iter()
                .zip(gate_contig.iter())
                .map(|(&o, &g)| o * (1.0f32 / (1.0f32 + (-g).exp())))
                .collect();
            let q8_ref_gated: Vec<f32> = q8_raw
                .iter()
                .zip(gate_contig.iter())
                .map(|(&o, &g)| o * (1.0f32 / (1.0f32 + (-g).exp())))
                .collect();
            let (ma_f16_c, cos_f16_c) = compare_f32(&f16_ref_gated, &f16_gated_c);
            let (ma_f16_i, cos_f16_i) = compare_f32(&f16_ref_gated, &f16_gated_i);
            let (ma_q8_c, cos_q8_c) = compare_f32(&q8_ref_gated, &q8_gated_c);
            eprintln!(
                "[vk_attn fused gate] F16 contig max_abs={ma_f16_c:.3e} cos={cos_f16_c:.8} | \
                 F16 interlv max_abs={ma_f16_i:.3e} cos={cos_f16_i:.8} | \
                 Q8_0 contig max_abs={ma_q8_c:.3e} cos={cos_q8_c:.8}"
            );
            assert!(ma_f16_c < 1e-6 && cos_f16_c >= 0.999999);
            assert!(ma_f16_i < 1e-6 && cos_f16_i >= 0.999999);
            assert!(ma_q8_c < 1e-6 && cos_q8_c >= 0.999999);

            // 2. 2-slot async ping-pong `submit(0)` + `submit(1)` -> `wait(0)` + `wait(1)`
            let mut async_out = vec![0.0f32; t * h * hd];
            let mut async_q8_out = vec![0.0f32; t * h * hd];
            unsafe {
                let p0 = eng
                    .submit_gqa_f16_vt(
                        0,
                        n_a,
                        h,
                        h_kv,
                        pos0 + n_a,
                        pos0,
                        scale,
                        q_f32.as_ptr(),
                        k16.as_ptr(),
                        n_kv * hd,
                        vt16.as_ptr(),
                        n_kv,
                        Some(VkGateInput::contiguous(gate_contig.as_ptr(), h)),
                        None,
                    )
                    .expect("submit f16 slot0");
                let p1 = eng
                    .submit_gqa_f16_vt(
                        1,
                        n_b,
                        h,
                        h_kv,
                        n_kv,
                        pos0 + n_a,
                        scale,
                        q_f32.as_ptr().add(n_a * h * hd),
                        k16.as_ptr(),
                        n_kv * hd,
                        vt16.as_ptr(),
                        n_kv,
                        Some(VkGateInput::contiguous(
                            gate_contig.as_ptr().add(n_a * h * hd),
                            h,
                        )),
                        None,
                    )
                    .expect("submit f16 slot1");
                eng.wait(p0, async_out.as_mut_ptr())
                    .expect("wait f16 slot0");
                eng.wait(p1, async_out.as_mut_ptr().add(n_a * h * hd))
                    .expect("wait f16 slot1");

                let q0 = eng
                    .submit_gqa_q8(
                        0,
                        n_a,
                        h,
                        h_kv,
                        pos0 + n_a,
                        pos0,
                        scale,
                        q_f32.as_ptr(),
                        k8.as_ptr(),
                        n_kv * Q8_0_ROW_BYTES,
                        v8.as_ptr(),
                        n_kv * Q8_0_ROW_BYTES,
                        Some(VkGateInput::contiguous(gate_contig.as_ptr(), h)),
                        None,
                    )
                    .expect("submit q8 slot0");
                let q1 = eng
                    .submit_gqa_q8(
                        1,
                        n_b,
                        h,
                        h_kv,
                        n_kv,
                        pos0 + n_a,
                        scale,
                        q_f32.as_ptr().add(n_a * h * hd),
                        k8.as_ptr(),
                        n_kv * Q8_0_ROW_BYTES,
                        v8.as_ptr(),
                        n_kv * Q8_0_ROW_BYTES,
                        Some(VkGateInput::contiguous(
                            gate_contig.as_ptr().add(n_a * h * hd),
                            h,
                        )),
                        None,
                    )
                    .expect("submit q8 slot1");
                eng.wait(q0, async_q8_out.as_mut_ptr())
                    .expect("wait q8 slot0");
                eng.wait(q1, async_q8_out.as_mut_ptr().add(n_a * h * hd))
                    .expect("wait q8 slot1");
            }
            let (ma_a_f16, cos_a_f16) = compare_f32(&f16_gated_c, &async_out);
            let (ma_a_q8, cos_a_q8) = compare_f32(&q8_gated_c, &async_q8_out);
            eprintln!(
                "[vk_attn 2-slot async] F16 max_abs={ma_a_f16:.3e} cos={cos_a_f16:.8} | \
                 Q8_0 max_abs={ma_a_q8:.3e} cos={cos_a_q8:.8}"
            );
            assert!(ma_a_f16 < 1e-6 && cos_a_f16 >= 0.999999);
            assert!(ma_a_q8 < 1e-6 && cos_a_q8 >= 0.999999);

            // 3. Cooperative MT incremental DualPipe shared-KV (`uA` slot 0 + `uB` slot 1 sharing
            //    slot 0's KV bank when `(pos0 + n_a) % 64 == 0`, e.g., `pos0=192, n_a=64, n_kv=320`).
            let p0_dp = 192usize;
            let na_dp = 64usize; // p0_dp + na_dp = 256 (multiple of 64!)
            let nb_dp = 64usize;
            let t_dp = na_dp + nb_dp;
            let n_kv_dp = p0_dp + t_dp; // 320
            let q_dp: Vec<f32> = (0..t_dp * h * hd).map(|_| lcg_f32(&mut rng)).collect();
            let g_dp: Vec<f32> = (0..t_dp * h * hd).map(|_| lcg_f32(&mut rng)).collect();
            let mut ref_dp = vec![0.0f32; t_dp * h * hd];
            let mut mt_dp = vec![0.0f32; t_dp * h * hd];
            let mut ref_dp_q8 = vec![0.0f32; t_dp * h * hd];
            let mut mt_dp_q8 = vec![0.0f32; t_dp * h * hd];
            unsafe {
                eng.run_gqa_f16_vt_gated(
                    t_dp,
                    h,
                    h_kv,
                    n_kv_dp,
                    p0_dp,
                    scale,
                    q_dp.as_ptr(),
                    k16.as_ptr(),
                    n_kv * hd,
                    vt16.as_ptr(),
                    n_kv,
                    Some(VkGateInput::contiguous(g_dp.as_ptr(), h)),
                    ref_dp.as_mut_ptr(),
                )
                .expect("ref dp f16");
                eng.run_gqa_q8_gated(
                    t_dp,
                    h,
                    h_kv,
                    n_kv_dp,
                    p0_dp,
                    scale,
                    q_dp.as_ptr(),
                    k8.as_ptr(),
                    n_kv * Q8_0_ROW_BYTES,
                    v8.as_ptr(),
                    n_kv * Q8_0_ROW_BYTES,
                    Some(VkGateInput::contiguous(g_dp.as_ptr(), h)),
                    ref_dp_q8.as_mut_ptr(),
                )
                .expect("ref dp q8");

                // Simulate 4-thread cooperative DualPipe overlap (uA on slot 0, uB on slot 1 shared KV)
                for is_q8 in [false, true] {
                    let hints_a = if !is_q8 {
                        Some(VkMtZeroCopyHints {
                            q_f32: q_dp.as_ptr(),
                            k_f16: k16.as_ptr(),
                            k_head_stride: n_kv * hd,
                            vt_f16: vt16.as_ptr(),
                            v_stride: n_kv,
                            gate: Some(VkGateInput::contiguous(g_dp.as_ptr(), h)),
                            out_f32: mt_dp.as_mut_ptr(),
                            k8_base: null(),
                            v8_base: null(),
                            kv_gen: 0,
                        })
                    } else {
                        None
                    };
                    eng.mt_prepare(
                        0,
                        is_q8,
                        na_dp,
                        h,
                        h_kv,
                        p0_dp + na_dp,
                        n_kv_dp,
                        p0_dp,
                        scale,
                        true,
                        false,
                        hints_a,
                    )
                    .expect("mt_prepare uA");
                    for ith in 0..4 {
                        if !is_q8 {
                            eng.mt_stage_f16_vt(
                                0,
                                na_dp,
                                h,
                                h_kv,
                                0,
                                p0_dp + na_dp,
                                q_dp.as_ptr(),
                                k16.as_ptr(),
                                n_kv * hd,
                                vt16.as_ptr(),
                                n_kv,
                                Some(VkGateInput::contiguous(g_dp.as_ptr(), h)),
                                ith,
                                4,
                            );
                        } else {
                            eng.mt_stage_q8(
                                0,
                                na_dp,
                                h,
                                h_kv,
                                0,
                                p0_dp + na_dp,
                                q_dp.as_ptr(),
                                k8.as_ptr(),
                                n_kv * Q8_0_ROW_BYTES,
                                v8.as_ptr(),
                                n_kv * Q8_0_ROW_BYTES,
                                Some(VkGateInput::contiguous(g_dp.as_ptr(), h)),
                                ith,
                                4,
                            );
                        }
                    }
                    eng.mt_submit_slot(0).expect("mt_submit uA");

                    // Submit uB incrementally while uA is STILL in flight on Adreno!
                    let hints_b = if !is_q8 {
                        Some(VkMtZeroCopyHints {
                            q_f32: q_dp.as_ptr().add(na_dp * h * hd),
                            k_f16: k16.as_ptr(),
                            k_head_stride: n_kv * hd,
                            vt_f16: vt16.as_ptr(),
                            v_stride: n_kv,
                            gate: Some(VkGateInput::contiguous(
                                g_dp.as_ptr().add(na_dp * h * hd),
                                h,
                            )),
                            out_f32: mt_dp.as_mut_ptr().add(na_dp * h * hd),
                            k8_base: null(),
                            v8_base: null(),
                            kv_gen: 0,
                        })
                    } else {
                        None
                    };
                    eng.mt_prepare(
                        1,
                        is_q8,
                        nb_dp,
                        h,
                        h_kv,
                        n_kv_dp,
                        n_kv_dp,
                        p0_dp + na_dp,
                        scale,
                        true,
                        true,
                        hints_b,
                    )
                    .expect("mt_prepare uB");
                    for ith in 0..4 {
                        if !is_q8 {
                            eng.mt_stage_f16_vt(
                                1,
                                nb_dp,
                                h,
                                h_kv,
                                p0_dp + na_dp,
                                n_kv_dp,
                                q_dp.as_ptr().add(na_dp * h * hd),
                                k16.as_ptr(),
                                n_kv * hd,
                                vt16.as_ptr(),
                                n_kv,
                                Some(VkGateInput::contiguous(
                                    g_dp.as_ptr().add(na_dp * h * hd),
                                    h,
                                )),
                                ith,
                                4,
                            );
                        } else {
                            eng.mt_stage_q8(
                                1,
                                nb_dp,
                                h,
                                h_kv,
                                p0_dp + na_dp,
                                n_kv_dp,
                                q_dp.as_ptr().add(na_dp * h * hd),
                                k8.as_ptr(),
                                n_kv * Q8_0_ROW_BYTES,
                                v8.as_ptr(),
                                n_kv * Q8_0_ROW_BYTES,
                                Some(VkGateInput::contiguous(
                                    g_dp.as_ptr().add(na_dp * h * hd),
                                    h,
                                )),
                                ith,
                                4,
                            );
                        }
                    }
                    eng.mt_submit_slot(1).expect("mt_submit uB");

                    let out_buf = if !is_q8 { &mut mt_dp } else { &mut mt_dp_q8 };
                    eng.wait_slot(0).expect("wait uA");
                    for ith in 0..4 {
                        eng.mt_copy_out_slot(0, na_dp, h, h_kv, out_buf.as_mut_ptr(), ith, 4);
                    }
                    eng.wait_slot(1).expect("wait uB");
                    for ith in 0..4 {
                        eng.mt_copy_out_slot(
                            1,
                            nb_dp,
                            h,
                            h_kv,
                            out_buf.as_mut_ptr().add(na_dp * h * hd),
                            ith,
                            4,
                        );
                    }
                }
            }
            let (ma_dp_f16, cos_dp_f16) = compare_f32(&ref_dp, &mt_dp);
            let (ma_dp_q8, cos_dp_q8) = compare_f32(&ref_dp_q8, &mt_dp_q8);
            eprintln!(
                "[vk_attn MT DualPipe shared-KV] F16 max_abs={ma_dp_f16:.3e} cos={cos_dp_f16:.8} | \
                 Q8_0 max_abs={ma_dp_q8:.3e} cos={cos_dp_q8:.8}"
            );
            assert!(ma_dp_f16 < 1e-6 && cos_dp_f16 >= 0.999999);
            assert!(ma_dp_q8 < 1e-6 && cos_dp_q8 >= 0.999999);
            let _ = group;
        }

        #[test]
        #[ignore = "requires Adreno Vulkan"]
        fn packed_verify_abba() {
            let mut eng = VkGqaAttn::open().unwrap();
            assert!(eng.packed_verify.is_some());
            eprintln!("host extension active: {}", eng.has_external_memory_host());
            let mut seed = 123456;
            let (t, h, heads) = (8, 16, 2);
            let scale = 1. / 128f32.sqrt();
            let masks: Vec<u16> = (1..=t).map(|i| (1 << i) - 1).collect();
            for pos in [257, 8193] {
                let stride = (pos + t) * Q8_0_ROW_BYTES;
                let mut kv = vec![0u8; 2 * heads * stride];
                for row in kv.as_chunks_mut::<Q8_0_ROW_BYTES>().0 {
                    let data: [f32; 128] = std::array::from_fn(|_| lcg_f32(&mut seed));
                    quant_q8_row(&data, row);
                }
                let (k, v) = kv.split_at(heads * stride);
                let q: Vec<_> = (0..t * h * 128).map(|_| lcg_f32(&mut seed)).collect();
                let mut out = vec![0f32; q.len()];
                let mut reference = None;
                for packed in [false, true, true, false] {
                    // SAFETY: full head strides include the local suffix. Slot 0
                    // is idle before staging, and fenced before CPU merge.
                    unsafe {
                        eng.mt_verify_prepare(true, t, h, heads, pos, scale, None)
                            .unwrap();
                        let slot = &mut eng.slots[0];
                        std::ptr::copy_nonoverlapping(q.as_ptr(), slot.buf_q.ptr.cast(), q.len());
                        if packed {
                            // Exercise the imported layout even on ICDs without host import.
                            for (buf, src) in [(&slot.buf_k, k), (&slot.buf_v, v)] {
                                assert!(buf.size >= src.len() as u64);
                                std::ptr::copy_nonoverlapping(
                                    src.as_ptr(),
                                    buf.ptr.cast(),
                                    src.len(),
                                );
                            }
                            slot.mt_pc.pad0 = (pos + t) as u32;
                            slot.mt_use_zc_dset = true;
                            let ki = VkGqaAttn::buf_info(&slot.buf_k);
                            let vi = VkGqaAttn::buf_info(&slot.buf_v);
                            eng.bind_packed_verify(ki, vi);
                        }
                        let mut step = || {
                            eng.mt_verify_stage_kv_q8(k.as_ptr(), stride, v.as_ptr(), stride, 0, 1);
                            eng.mt_verify_submit().unwrap();
                            eng.wait_slot(0).unwrap();
                            eng.mt_verify_merge_q8(
                                &masks,
                                k.as_ptr(),
                                stride,
                                v.as_ptr(),
                                stride,
                                null(),
                                0,
                                out.as_mut_ptr(),
                                h * 128,
                                0,
                                1,
                            );
                        };
                        step();
                        let start = std::time::Instant::now();
                        for _ in 0..32 {
                            step();
                        }
                        eprintln!(
                            "pos={pos} packed={packed} ms={:.4}",
                            start.elapsed().as_secs_f64() * 1000. / 32.
                        );
                    }
                    assert!(out.iter().all(|x| x.is_finite()));
                    let bits: Vec<_> = out.iter().map(|x| x.to_bits()).collect();
                    assert!(reference.get_or_insert_with(|| bits.clone()) == &bits);
                }
            }
        }

        #[test]
        #[expect(clippy::needless_range_loop)]
        fn vk_attn_live_adreno_verify_t8_t16_tree_and_chain_parity_vs_fattn() {
            use crate::engine::{fattn, MAX_LANES};

            let Ok(mut eng) = VkGqaAttn::open() else {
                eprintln!(
                    "[vk_attn] skipping live verify test (Vulkan compute device unavailable)"
                );
                return;
            };
            let hd = VK_ATTN_HD; // 128
            let scale = 1.0f32 / (hd as f32).sqrt();

            // Exact f64 tree-masked attention reference (matches prefix [0..pos0) + tree_masks[ln]).
            let ref_tree_f64 = |t: usize,
                                h: usize,
                                h_kv: usize,
                                pos0: usize,
                                tree_masks: &[u16],
                                q: &[f32],
                                k_f64: &[f64], // [h_kv][pos0 + t][hd]
                                v_f64: &[f64], // [h_kv][pos0 + t][hd]
                                out: &mut [f32]| {
                let group = h / h_kv;
                let n_kv = pos0 + t;
                let mut scores = vec![0.0f64; n_kv];
                let mut active_pos = Vec::with_capacity(n_kv);
                for ln in 0..t {
                    active_pos.clear();
                    for p in 0..pos0 {
                        active_pos.push(p);
                    }
                    let mask = tree_masks[ln];
                    for j in 0..t {
                        if (mask & (1u16 << j)) != 0 {
                            active_pos.push(pos0 + j);
                        }
                    }
                    for hi in 0..h {
                        let g = hi / group;
                        let qr = &q[(ln * h + hi) * hd..(ln * h + hi + 1) * hd];
                        let mut m = f64::NEG_INFINITY;
                        for &p in &active_pos {
                            let kr = &k_f64[(g * n_kv + p) * hd..(g * n_kv + p + 1) * hd];
                            let mut dot = 0.0f64;
                            for d in 0..hd {
                                dot += qr[d] as f64 * kr[d];
                            }
                            let sc = dot * scale as f64;
                            scores[p] = sc;
                            if sc > m {
                                m = sc;
                            }
                        }
                        let mut l = 0.0f64;
                        let mut acc = [0.0f64; VK_ATTN_HD];
                        for &p in &active_pos {
                            let w = (scores[p] - m).exp();
                            l += w;
                            let vr = &v_f64[(g * n_kv + p) * hd..(g * n_kv + p + 1) * hd];
                            for d in 0..hd {
                                acc[d] += w * vr[d];
                            }
                        }
                        let dst = &mut out[(ln * h + hi) * hd..(ln * h + hi + 1) * hd];
                        for d in 0..hd {
                            dst[d] = (acc[d] / l) as f32;
                        }
                    }
                }
            };

            // Test both MiniCPM5 (GQA=16, T=8, pos0=4103 non-multiple of 16) and
            // Nanbeige4.3-3B (GQA=6, T=16, pos0=4096) with arbitrary branching trees!
            let cases: &[(&str, usize, usize, usize, &[i32])] = &[
                (
                    "minicpm5_gqa16_t8_pos4103_tree",
                    32,
                    2,
                    4103,
                    &[-1, 0, 1, 2, 0, 4, 1, 6],
                ),
                (
                    "nanbeige_gqa6_t16_pos4096_tree",
                    48,
                    8,
                    4096,
                    &[-1, 0, 1, 2, 3, 0, 5, 6, 1, 8, 9, 2, 11, 5, 13, 8],
                ),
            ];

            let mut rng = 0x51e7_cafe_1234_9876_u64;
            for &(label, h, h_kv, pos0, parents) in cases {
                let t = parents.len();
                let group = h / h_kv;
                let n_kv = pos0 + t;
                let n_ctx = (n_kv + 63) & !31;
                let tr = fattn::TreeSpec::from_parents(parents).unwrap();

                let mut q_f32 = vec![0.0f32; t * h * hd];
                for v in &mut q_f32 {
                    *v = lcg_f32(&mut rng);
                }
                let mut k16 = vec![0u16; h_kv * n_ctx * hd];
                let mut vt16 = vec![0u16; h_kv * hd * n_ctx];
                let mut k8 = vec![0u8; h_kv * n_ctx * Q8_0_ROW_BYTES];
                let mut v8 = vec![0u8; h_kv * n_ctx * Q8_0_ROW_BYTES];
                let mut k_f64_f16 = vec![0.0f64; h_kv * n_kv * hd];
                let mut v_f64_f16 = vec![0.0f64; h_kv * n_kv * hd];
                let mut k_f64_q8 = vec![0.0f64; h_kv * n_kv * hd];
                let mut v_f64_q8 = vec![0.0f64; h_kv * n_kv * hd];
                let mut vraw_local = vec![0.0f32; t * h_kv * hd];
                let mut tmpf = [0.0f32; VK_ATTN_HD];
                let mut tmp16 = [0u16; VK_ATTN_HD];
                let mut tmpd = [0.0f32; VK_ATTN_HD];

                for g in 0..h_kv {
                    for p in 0..n_kv {
                        for d in 0..hd {
                            let mut v = lcg_f32(&mut rng);
                            if d < 2 {
                                v *= 4.0;
                            }
                            tmpf[d] = v;
                        }
                        ops::fp32_to_fp16(
                            &tmpf,
                            &mut k16[(g * n_ctx + p) * hd..(g * n_ctx + p + 1) * hd],
                        );
                        for d in 0..hd {
                            k_f64_f16[(g * n_kv + p) * hd + d] =
                                h2f(k16[(g * n_ctx + p) * hd + d]) as f64;
                        }
                        quant_q8_row(
                            &tmpf,
                            &mut k8[(g * n_ctx + p) * Q8_0_ROW_BYTES
                                ..(g * n_ctx + p + 1) * Q8_0_ROW_BYTES],
                        );
                        deq_q8_row(
                            &k8[(g * n_ctx + p) * Q8_0_ROW_BYTES
                                ..(g * n_ctx + p + 1) * Q8_0_ROW_BYTES],
                            &mut tmpd,
                        );
                        for d in 0..hd {
                            k_f64_q8[(g * n_kv + p) * hd + d] = tmpd[d] as f64;
                        }

                        for d in 0..hd {
                            tmpf[d] = lcg_f32(&mut rng);
                        }
                        if p >= pos0 {
                            let ln = p - pos0;
                            vraw_local[(ln * h_kv + g) * hd..(ln * h_kv + g + 1) * hd]
                                .copy_from_slice(&tmpf);
                        }
                        ops::fp32_to_fp16(&tmpf, &mut tmp16);
                        for d in 0..hd {
                            vt16[(g * hd + d) * n_ctx + p] = tmp16[d];
                            v_f64_f16[(g * n_kv + p) * hd + d] = h2f(tmp16[d]) as f64;
                        }
                        quant_q8_row(
                            &tmpf,
                            &mut v8[(g * n_ctx + p) * Q8_0_ROW_BYTES
                                ..(g * n_ctx + p + 1) * Q8_0_ROW_BYTES],
                        );
                        deq_q8_row(
                            &v8[(g * n_ctx + p) * Q8_0_ROW_BYTES
                                ..(g * n_ctx + p + 1) * Q8_0_ROW_BYTES],
                            &mut tmpd,
                        );
                        for d in 0..hd {
                            v_f64_q8[(g * n_kv + p) * hd + d] = tmpd[d] as f64;
                        }
                    }
                }

                // 1. Live Adreno Vulkan Split-KV verify (F16 + Q8_0)
                let mut vk_f16 = vec![0.0f32; t * h * hd];
                let mut vk_q8 = vec![0.0f32; t * h * hd];
                unsafe {
                    eng.run_verify_f16_vt(
                        t,
                        h,
                        h_kv,
                        pos0,
                        scale,
                        &tr.mask[..t],
                        q_f32.as_ptr(),
                        k16.as_ptr(),
                        n_ctx * hd,
                        vt16.as_ptr(),
                        n_ctx,
                        vk_f16.as_mut_ptr(),
                    )
                    .expect("run_verify_f16_vt failed");
                    eng.run_verify_q8(
                        t,
                        h,
                        h_kv,
                        pos0,
                        scale,
                        &tr.mask[..t],
                        q_f32.as_ptr(),
                        k8.as_ptr(),
                        n_ctx * Q8_0_ROW_BYTES,
                        v8.as_ptr(),
                        n_ctx * Q8_0_ROW_BYTES,
                        vk_q8.as_mut_ptr(),
                    )
                    .expect("run_verify_q8 failed");
                }

                // 2. Exact f64 reference
                let mut f64_f16 = vec![0.0f32; t * h * hd];
                let mut f64_q8 = vec![0.0f32; t * h * hd];
                ref_tree_f64(
                    t,
                    h,
                    h_kv,
                    pos0,
                    &tr.mask[..t],
                    &q_f32,
                    &k_f64_f16,
                    &v_f64_f16,
                    &mut f64_f16,
                );
                ref_tree_f64(
                    t,
                    h,
                    h_kv,
                    pos0,
                    &tr.mask[..t],
                    &q_f32,
                    &k_f64_q8,
                    &v_f64_q8,
                    &mut f64_q8,
                );

                // 3. CPU `fattn::Fa` (F16) + `fattn::FaQ8` (Q8_0) with the exact same TreeSpec
                let cpk = t * group;
                let mut q16_col = vec![0u16; h_kv * cpk * hd];
                let mut q8_col = vec![0u8; h_kv * cpk * Q8_0_ROW_BYTES];
                for ln in 0..t {
                    for hi in 0..h {
                        let g = hi / group;
                        let col = g * cpk + ln * group + (hi % group);
                        let qr = &q_f32[(ln * h + hi) * hd..(ln * h + hi + 1) * hd];
                        ops::fp32_to_fp16(qr, &mut q16_col[col * hd..(col + 1) * hd]);
                        quant_q8_row(
                            qr,
                            &mut q8_col[col * Q8_0_ROW_BYTES..(col + 1) * Q8_0_ROW_BYTES],
                        );
                    }
                }
                let gate_ones = vec![1.0f32; h_kv * cpk * hd];
                let mut fpart = vec![0.0f32; fattn::part_len(n_ctx, h_kv, group, hd, t)];
                let mut fml = vec![0.0f32; fattn::ml_len(n_ctx, h_kv, group, t)];
                let mut k_local16 = vec![0u16; t * h_kv * hd];
                let mut k_local8 = vec![0u8; t * h_kv * Q8_0_ROW_BYTES];
                let mut k_loc16_ptrs = [null::<u16>(); MAX_LANES];
                let mut k_loc8_ptrs = [null::<u8>(); MAX_LANES];
                let mut vraw_ptrs = [null::<f32>(); MAX_LANES];
                for ln in 0..t {
                    for g in 0..h_kv {
                        k_local16[(ln * h_kv + g) * hd..(ln * h_kv + g + 1) * hd].copy_from_slice(
                            &k16[(g * n_ctx + pos0 + ln) * hd..(g * n_ctx + pos0 + ln + 1) * hd],
                        );
                        k_local8[(ln * h_kv + g) * Q8_0_ROW_BYTES
                            ..(ln * h_kv + g + 1) * Q8_0_ROW_BYTES]
                            .copy_from_slice(
                                &k8[(g * n_ctx + pos0 + ln) * Q8_0_ROW_BYTES
                                    ..(g * n_ctx + pos0 + ln + 1) * Q8_0_ROW_BYTES],
                            );
                    }
                    k_loc16_ptrs[ln] = unsafe { k_local16.as_ptr().add(ln * h_kv * hd) };
                    k_loc8_ptrs[ln] = unsafe { k_local8.as_ptr().add(ln * h_kv * Q8_0_ROW_BYTES) };
                    vraw_ptrs[ln] = unsafe { vraw_local.as_ptr().add(ln * h_kv * hd) };
                }

                let mut cpu_f16 = vec![0.0f32; t * h * hd];
                let mut cpu_q8 = vec![0.0f32; t * h * hd];
                let mut scr = fattn::FaScratch::default();
                let fa = fattn::Fa {
                    hd,
                    nkv: h_kv,
                    group,
                    nl: t,
                    pos0,
                    ch: fattn::FUSED_CH_DEFAULT,
                    scale,
                    k: k16.as_ptr(),
                    n_ctx,
                    k_local: k_loc16_ptrs,
                    vt: vt16.as_ptr(),
                    v_stride: n_ctx,
                    q16: q16_col.as_ptr(),
                    gate: gate_ones.as_ptr(),
                    cpk,
                    part: fpart.as_mut_ptr(),
                    ml: fml.as_mut_ptr(),
                    out: cpu_f16.as_mut_ptr(),
                    out_ls: h * hd,
                    fast_max_mid_chunks: 0,
                };
                unsafe {
                    fa.chunks_stats_kq_f32_tree(0, 1, &mut scr, None, true, Some(&tr));
                    fa.merge_tree(0, 1, &mut scr, Some(&tr));
                }
                let fa_q8 = fattn::FaQ8 {
                    hd,
                    nkv: h_kv,
                    group,
                    nl: t,
                    pos0,
                    ch: fattn::FUSED_CH_DEFAULT,
                    scale,
                    k: k8.as_ptr(),
                    n_ctx,
                    k_local: k_loc8_ptrs,
                    v: v8.as_ptr(),
                    vraw: vraw_ptrs,
                    q8: q8_col.as_ptr(),
                    gate: gate_ones.as_ptr(),
                    cpk,
                    part: fpart.as_mut_ptr(),
                    ml: fml.as_mut_ptr(),
                    out: cpu_q8.as_mut_ptr(),
                    out_ls: h * hd,
                    fast_max_mid_chunks: 0,
                };
                unsafe {
                    fa_q8.chunks_stats_tree(0, 1, &mut scr, None, Some(&tr));
                    fa_q8.merge_tree(0, 1, &mut scr, Some(&tr));
                }

                let (ma_f16_64, cos_f16_64) = compare_f32(&f64_f16, &vk_f16);
                let (ma_f16_cpu, cos_f16_cpu) = compare_f32(&cpu_f16, &vk_f16);
                let (ma_q8_64, cos_q8_64) = compare_f32(&f64_q8, &vk_q8);
                let (ma_q8_cpu, cos_q8_cpu) = compare_f32(&cpu_q8, &vk_q8);
                eprintln!(
                    "[vk_attn verify {label}] F16 vs f64: ma={ma_f16_64:.3e} cos={cos_f16_64:.8} | \
                     vs fattn::Fa: ma={ma_f16_cpu:.3e} cos={cos_f16_cpu:.8} | \
                     Q8 vs f64: ma={ma_q8_64:.3e} cos={cos_q8_64:.8} | \
                     vs fattn::FaQ8: ma={ma_q8_cpu:.3e} cos={cos_q8_cpu:.8}"
                );
                assert!(
                    ma_f16_64 < 2e-4 && cos_f16_64 >= 0.999999,
                    "{label} F16 vs f64 failed: ma={ma_f16_64} cos={cos_f16_64}"
                );
                assert!(
                    ma_f16_cpu < 5e-4 && cos_f16_cpu >= 0.99999,
                    "{label} F16 vs fattn::Fa failed: ma={ma_f16_cpu} cos={cos_f16_cpu}"
                );
                assert!(
                    ma_q8_64 < 2e-4 && cos_q8_64 >= 0.999999,
                    "{label} Q8 vs f64 failed: ma={ma_q8_64} cos={cos_q8_64}"
                );
                // Note: fattn::FaQ8 quantizes Q to Q8_0 while vk_attn keeps exact FP32 Q (more accurate!).
                assert!(
                    cos_q8_cpu >= 0.9995,
                    "{label} Q8 vs fattn::FaQ8 failed: ma={ma_q8_cpu} cos={cos_q8_cpu}"
                );

                // 4. Cooperative 4-thread `mt_verify_*` with `agate` (gated attention epilogue)
                let mut agate = vec![0.0f32; h_kv * cpk * hd];
                for v in &mut agate {
                    let x = lcg_f32(&mut rng);
                    *v = 1.0f32 / (1.0f32 + (-x).exp());
                }
                let mut mt_out = vec![0.0f32; t * h * hd];
                unsafe {
                    eng.mt_verify_prepare(
                        false,
                        t,
                        h,
                        h_kv,
                        pos0,
                        scale,
                        Some(crate::vk_attn::VerifyKv::F16(
                            k16.as_ptr(),
                            n_ctx * hd,
                            vt16.as_ptr(),
                            n_ctx,
                        )),
                    )
                    .expect("mt_verify_prepare");
                    for ln in 0..t {
                        for hi in 0..h {
                            eng.mt_verify_stage_q_head(
                                ln,
                                hi,
                                q_f32.as_ptr().add((ln * h + hi) * hd),
                            );
                        }
                    }
                    for ith in 0..4 {
                        eng.mt_verify_stage_kv_f16_vt(
                            k16.as_ptr(),
                            n_ctx * hd,
                            vt16.as_ptr(),
                            n_ctx,
                            ith,
                            4,
                        );
                    }
                    eng.mt_verify_submit().expect("mt_verify_submit");
                    eng.wait_slot(0).expect("mt_verify wait_slot");
                    for ith in 0..4 {
                        eng.mt_verify_merge_f16_vt(
                            &tr.mask[..t],
                            k16.as_ptr(),
                            n_ctx * hd,
                            vt16.as_ptr(),
                            n_ctx,
                            agate.as_ptr(),
                            t,
                            mt_out.as_mut_ptr(),
                            h * hd,
                            ith,
                            4,
                        );
                    }
                }
                let mut ref_gated = vec![0.0f32; t * h * hd];
                for ln in 0..t {
                    for hi in 0..h {
                        let col = (hi / group) * cpk + ln * group + (hi % group);
                        for d in 0..hd {
                            ref_gated[(ln * h + hi) * hd + d] =
                                f64_f16[(ln * h + hi) * hd + d] * agate[col * hd + d];
                        }
                    }
                }
                let (ma_g, cos_g) = compare_f32(&ref_gated, &mt_out);
                assert!(
                    ma_g < 2e-4 && cos_g >= 0.999999,
                    "{label} MT gated verify failed: ma={ma_g} cos={cos_g}"
                );
            }
        }

        #[test]
        fn vk_attn_wave2_verify_threshold_and_import_eligibility() {
            use super::super::{VkAttnMode, VK_ATTN_VERIFY_MIN_KV, VK_ATTN_VERIFY_MIN_KV_ZEROCOPY};
            assert_eq!(VkAttnMode::verify_min_kv(false), VK_ATTN_VERIFY_MIN_KV);
            assert_eq!(
                VkAttnMode::verify_min_kv(true),
                VK_ATTN_VERIFY_MIN_KV_ZEROCOPY
            );
            assert_eq!(VK_ATTN_VERIFY_MIN_KV, 4096);
            assert_eq!(VK_ATTN_VERIFY_MIN_KV_ZEROCOPY, 2048);

            // Auto mode: 2048..4095 only enabled when zero-copy KV import is active.
            assert!(!VkAttnMode::Auto.should_try_verify_with_zc(8, 2047, 128, 16, true, true));
            assert!(VkAttnMode::Auto.should_try_verify_with_zc(8, 2048, 128, 16, true, true));
            assert!(VkAttnMode::Auto.should_try_verify_with_zc(16, 2048, 128, 6, true, true));
            assert!(!VkAttnMode::Auto.should_try_verify_with_zc(8, 2048, 128, 16, true, false));
            assert!(!VkAttnMode::Auto.should_try_verify_with_zc(8, 4095, 128, 16, true, false));
            assert!(VkAttnMode::Auto.should_try_verify_with_zc(8, 4096, 128, 16, true, false));
            assert!(!VkAttnMode::Auto.should_try_verify_with_zc(7, 2048, 128, 16, true, true));

            // Stride-general F16 K & V^T zero-copy import sizing (including KV_VPAD = 32).
            let n_ctx = 4096usize;
            let v_stride = n_ctx + 32;
            assert_eq!(
                VkGqaAttn::f16_k_import_bytes(8, n_ctx * 128, 2048),
                Some(8 * n_ctx * 128 * 2)
            );
            assert_eq!(
                VkGqaAttn::f16_v_import_bytes(8, v_stride, 2048),
                Some(8 * 128 * v_stride * 2)
            );
            assert!(host_import_eligible(
                0x10000,
                VkGqaAttn::f16_k_import_bytes(8, n_ctx * 128, 2048).unwrap(),
                4096
            ));
            assert!(host_import_eligible(
                0x10000,
                VkGqaAttn::f16_v_import_bytes(8, v_stride, 2048).unwrap(),
                4096
            ));
            // Reject invalid / unaligned / too-small strides.
            assert_eq!(VkGqaAttn::f16_k_import_bytes(8, 2047 * 128, 2048), None);
            assert_eq!(
                VkGqaAttn::f16_k_import_bytes(8, n_ctx * 128 + 64, 2048),
                None
            );
            assert_eq!(VkGqaAttn::f16_v_import_bytes(8, 2047, 2048), None);
            assert_eq!(VkGqaAttn::f16_v_import_bytes(8, n_ctx + 2, 2048), None);
        }

        #[test]
        #[expect(clippy::needless_range_loop)]
        fn vk_attn_live_adreno_wave2_gqa6_minicpm5_and_verify_2k_4k() {
            let Ok(mut eng) = VkGqaAttn::open() else {
                eprintln!(
                    "[vk_attn] skipping live Wave 2 test (Vulkan compute device unavailable)"
                );
                return;
            };
            let hd = VK_ATTN_HD;
            let scale = 1.0f32 / (hd as f32).sqrt();
            let mut rng = 0x2026_0580_cafe_babe_u64;

            // 1. Live Adreno Wave 2 parity + latency benchmark for Nanbeige 48:8 (GQA=6),
            //    MiniCPM5 32:2 (GQA=16), and MiniCPM5 32:4 (GQA=8) at 2K context, including
            //    KV_VPAD = 32 stride and NaN-poisoned tail past `n_kv` to prove bounds-safety!
            let bench_cases: &[(&str, usize, usize, usize, usize, usize)] = &[
                ("Nanbeige_48:8_GQA6_2K", 1024, 48, 8, 2048, 1024),
                ("MiniCPM5_32:2_GQA16_2K", 1024, 32, 2, 2048, 1024),
                ("MiniCPM5_32:4_GQA8_2K", 1024, 32, 4, 2048, 1024),
            ];
            for &(label, t, h, h_kv, n_kv, pos0) in bench_cases {
                let group = h / h_kv;
                let n_ctx = n_kv + 64;
                let v_stride = n_ctx + 32; // mirrors Engine KV_VPAD_DEFAULT = 32
                let mut q = vec![0.0f32; t * h * hd];
                for v in &mut q {
                    *v = lcg_f32(&mut rng);
                }
                // Fill unused tail [n_kv..n_ctx) with FP16 NaN (0x7e00) to prove bounds-safety!
                let mut k16 = vec![0x7e00u16; h_kv * n_ctx * hd];
                let mut vt16 = vec![0x7e00u16; h_kv * hd * v_stride];
                let mut tmpf = [0.0f32; VK_ATTN_HD];
                let mut tmp16 = [0u16; VK_ATTN_HD];
                for g in 0..h_kv {
                    for p in 0..n_kv {
                        for d in 0..hd {
                            tmpf[d] = lcg_f32(&mut rng);
                        }
                        ops::fp32_to_fp16(
                            &tmpf,
                            &mut k16[(g * n_ctx + p) * hd..(g * n_ctx + p + 1) * hd],
                        );
                        for d in 0..hd {
                            tmpf[d] = lcg_f32(&mut rng);
                        }
                        ops::fp32_to_fp16(&tmpf, &mut tmp16);
                        for d in 0..hd {
                            vt16[(g * hd + d) * v_stride + p] = tmp16[d];
                        }
                    }
                }
                let mut out_run = vec![0.0f32; t * h * hd];
                let mut out_mt = vec![0.0f32; t * h * hd];
                unsafe {
                    // Warmup + timed e2e run
                    eng.run_gqa_f16_vt(
                        t,
                        h,
                        h_kv,
                        n_kv,
                        pos0,
                        scale,
                        q.as_ptr(),
                        k16.as_ptr(),
                        n_ctx * hd,
                        vt16.as_ptr(),
                        v_stride,
                        out_run.as_mut_ptr(),
                    )
                    .expect("run_gqa_f16_vt warmup");
                    let t0 = std::time::Instant::now();
                    eng.run_gqa_f16_vt(
                        t,
                        h,
                        h_kv,
                        n_kv,
                        pos0,
                        scale,
                        q.as_ptr(),
                        k16.as_ptr(),
                        n_ctx * hd,
                        vt16.as_ptr(),
                        v_stride,
                        out_run.as_mut_ptr(),
                    )
                    .expect("run_gqa_f16_vt timed");
                    let e2e_ms = t0.elapsed().as_secs_f64() * 1e3;

                    // Cooperative 4-thread `mt_*` with zero-copy hints
                    let hints = Some(VkMtZeroCopyHints {
                        q_f32: q.as_ptr(),
                        k_f16: k16.as_ptr(),
                        k_head_stride: n_ctx * hd,
                        vt_f16: vt16.as_ptr(),
                        v_stride,
                        gate: None,
                        out_f32: out_mt.as_mut_ptr(),
                        k8_base: null(),
                        v8_base: null(),
                        kv_gen: 0,
                    });
                    eng.mt_prepare(
                        0, false, t, h, h_kv, n_kv, n_kv, pos0, scale, false, false, hints,
                    )
                    .expect("mt_prepare");
                    for ith in 0..4 {
                        eng.mt_stage_f16_vt(
                            0,
                            t,
                            h,
                            h_kv,
                            0,
                            n_kv,
                            q.as_ptr(),
                            k16.as_ptr(),
                            n_ctx * hd,
                            vt16.as_ptr(),
                            v_stride,
                            None,
                            ith,
                            4,
                        );
                    }
                    let t_gpu = std::time::Instant::now();
                    eng.mt_submit_slot(0).expect("mt_submit_slot");
                    eng.wait_slot(0).expect("wait_slot");
                    let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1e3;
                    for ith in 0..4 {
                        eng.mt_copy_out_slot(0, t, h, h_kv, out_mt.as_mut_ptr(), ith, 4);
                    }

                    // Spot-check exact f64 parity across 4 tokens x all heads (including non-aligned indices)
                    let mut ref_vals = Vec::new();
                    let mut got_vals = Vec::new();
                    let mut scores = vec![0.0f64; n_kv];
                    for &ti in &[0usize, 7, t / 2, t - 1] {
                        let lim = (pos0 + ti + 1).min(n_kv);
                        for hi in 0..h {
                            let g = hi / group;
                            let qr = &q[(ti * h + hi) * hd..(ti * h + hi + 1) * hd];
                            let mut m = f64::NEG_INFINITY;
                            for p in 0..lim {
                                let kr = &k16[(g * n_ctx + p) * hd..(g * n_ctx + p + 1) * hd];
                                let mut dot = 0.0f64;
                                for d in 0..hd {
                                    dot += qr[d] as f64 * h2f(kr[d]) as f64;
                                }
                                let sc = dot * scale as f64;
                                scores[p] = sc;
                                if sc > m {
                                    m = sc;
                                }
                            }
                            let mut l = 0.0f64;
                            let mut acc = [0.0f64; VK_ATTN_HD];
                            for p in 0..lim {
                                let w = (scores[p] - m).exp();
                                l += w;
                                for d in 0..hd {
                                    acc[d] += w * h2f(vt16[(g * hd + d) * v_stride + p]) as f64;
                                }
                            }
                            let out_r = &out_mt[(ti * h + hi) * hd..(ti * h + hi + 1) * hd];
                            for d in 0..hd {
                                ref_vals.push((acc[d] / l) as f32);
                                got_vals.push(out_r[d]);
                            }
                        }
                    }
                    let (ma_64, cos_64) = compare_f32(&ref_vals, &got_vals);
                    let (ma_mt, cos_mt) = compare_f32(&out_run, &out_mt);
                    eprintln!(
                        "[Wave 2 {label}] pure-GPU={gpu_ms:.2} ms e2e={e2e_ms:.2} ms | \
                         vs f64: max_abs={ma_64:.3e} cos={cos_64:.8} | run vs mt: max_abs={ma_mt:.3e}"
                    );
                    assert!(
                        ma_64 < 2e-4 && cos_64 >= 0.99999,
                        "{label} vs f64 failed: ma={ma_64} cos={cos_64}"
                    );
                    assert!(
                        ma_mt < 1e-6 && cos_mt >= 0.999999,
                        "{label} run vs mt failed: ma={ma_mt} cos={cos_mt}"
                    );
                }
            }

            // 2. Native GQA=6 DualPipe 2-slot shared-KV overlap (`(p0 + n_a) % 64 == 0`, BC=128)
            {
                let (h, h_kv, p0, n_a, n_b) = (48usize, 8usize, 192usize, 64usize, 64usize);
                let t_dp = n_a + n_b;
                let n_kv = p0 + t_dp;
                let q_dp: Vec<f32> = (0..t_dp * h * hd).map(|_| lcg_f32(&mut rng)).collect();
                let mut k16 = vec![0u16; h_kv * n_kv * hd];
                let mut vt16 = vec![0u16; h_kv * hd * n_kv];
                let mut tmpf = [0.0f32; VK_ATTN_HD];
                let mut tmp16 = [0u16; VK_ATTN_HD];
                for g in 0..h_kv {
                    for p in 0..n_kv {
                        for d in 0..hd {
                            tmpf[d] = lcg_f32(&mut rng);
                        }
                        ops::fp32_to_fp16(
                            &tmpf,
                            &mut k16[(g * n_kv + p) * hd..(g * n_kv + p + 1) * hd],
                        );
                        for d in 0..hd {
                            tmpf[d] = lcg_f32(&mut rng);
                        }
                        ops::fp32_to_fp16(&tmpf, &mut tmp16);
                        for d in 0..hd {
                            vt16[(g * hd + d) * n_kv + p] = tmp16[d];
                        }
                    }
                }
                let mut ref_dp = vec![0.0f32; t_dp * h * hd];
                let mut mt_dp = vec![0.0f32; t_dp * h * hd];
                unsafe {
                    eng.run_gqa_f16_vt(
                        t_dp,
                        h,
                        h_kv,
                        n_kv,
                        p0,
                        scale,
                        q_dp.as_ptr(),
                        k16.as_ptr(),
                        n_kv * hd,
                        vt16.as_ptr(),
                        n_kv,
                        ref_dp.as_mut_ptr(),
                    )
                    .expect("gqa6 ref dp");
                    eng.mt_prepare(
                        0,
                        false,
                        n_a,
                        h,
                        h_kv,
                        p0 + n_a,
                        n_kv,
                        p0,
                        scale,
                        false,
                        false,
                        None,
                    )
                    .expect("gqa6 mt_prepare uA");
                    for ith in 0..4 {
                        eng.mt_stage_f16_vt(
                            0,
                            n_a,
                            h,
                            h_kv,
                            0,
                            p0 + n_a,
                            q_dp.as_ptr(),
                            k16.as_ptr(),
                            n_kv * hd,
                            vt16.as_ptr(),
                            n_kv,
                            None,
                            ith,
                            4,
                        );
                    }
                    eng.mt_submit_slot(0).expect("gqa6 submit uA");
                    eng.mt_prepare(
                        1,
                        false,
                        n_b,
                        h,
                        h_kv,
                        n_kv,
                        n_kv,
                        p0 + n_a,
                        scale,
                        false,
                        true,
                        None,
                    )
                    .expect("gqa6 mt_prepare uB");
                    for ith in 0..4 {
                        eng.mt_stage_f16_vt(
                            1,
                            n_b,
                            h,
                            h_kv,
                            p0 + n_a,
                            n_kv,
                            q_dp.as_ptr().add(n_a * h * hd),
                            k16.as_ptr(),
                            n_kv * hd,
                            vt16.as_ptr(),
                            n_kv,
                            None,
                            ith,
                            4,
                        );
                    }
                    eng.mt_submit_slot(1).expect("gqa6 submit uB");
                    eng.wait_slot(0).expect("gqa6 wait uA");
                    for ith in 0..4 {
                        eng.mt_copy_out_slot(0, n_a, h, h_kv, mt_dp.as_mut_ptr(), ith, 4);
                    }
                    eng.wait_slot(1).expect("gqa6 wait uB");
                    for ith in 0..4 {
                        eng.mt_copy_out_slot(
                            1,
                            n_b,
                            h,
                            h_kv,
                            mt_dp.as_mut_ptr().add(n_a * h * hd),
                            ith,
                            4,
                        );
                    }
                }
                let (ma, cos) = compare_f32(&ref_dp, &mt_dp);
                eprintln!("[Wave 2 GQA=6 DualPipe shared-KV] max_abs={ma:.3e} cos={cos:.8}");
                assert!(ma < 1e-6 && cos >= 0.999999);
            }

            // 3. Speculative verify T=8..16 at BOTH 2K (pos0=2048) and 4K (pos0=4096) with
            //    KV_VPAD = 32 (`v_stride = n_ctx + 32 != n_ctx`) + NEON `mt_verify_merge_f16_vt`!
            for &(label, t, h, h_kv, pos0) in &[
                ("verify_2K_minicpm5_t8", 8usize, 32usize, 2usize, 2048usize),
                (
                    "verify_2K_nanbeige_t16",
                    16usize,
                    48usize,
                    8usize,
                    2048usize,
                ),
                ("verify_4K_minicpm5_t8", 8usize, 32usize, 2usize, 4096usize),
                (
                    "verify_4K_nanbeige_t16",
                    16usize,
                    48usize,
                    8usize,
                    4096usize,
                ),
            ] {
                let group = h / h_kv;
                let n_kv = pos0 + t;
                let n_ctx = (n_kv + 63) & !63;
                let v_stride = n_ctx + 32;
                let q: Vec<f32> = (0..t * h * hd).map(|_| lcg_f32(&mut rng)).collect();
                let mut k16 = vec![0u16; h_kv * n_ctx * hd];
                let mut vt16 = vec![0u16; h_kv * hd * v_stride];
                let mut tmpf = [0.0f32; VK_ATTN_HD];
                let mut tmp16 = [0u16; VK_ATTN_HD];
                for g in 0..h_kv {
                    for p in 0..n_kv {
                        for d in 0..hd {
                            tmpf[d] = lcg_f32(&mut rng);
                        }
                        ops::fp32_to_fp16(
                            &tmpf,
                            &mut k16[(g * n_ctx + p) * hd..(g * n_ctx + p + 1) * hd],
                        );
                        for d in 0..hd {
                            tmpf[d] = lcg_f32(&mut rng);
                        }
                        ops::fp32_to_fp16(&tmpf, &mut tmp16);
                        for d in 0..hd {
                            vt16[(g * hd + d) * v_stride + p] = tmp16[d];
                        }
                    }
                }
                let masks: Vec<u16> = (0..t).map(|ln| ((1u32 << (ln + 1)) - 1) as u16).collect();
                let mut out_vk = vec![0.0f32; t * h * hd];
                let t0 = std::time::Instant::now();
                unsafe {
                    eng.run_verify_f16_vt(
                        t,
                        h,
                        h_kv,
                        pos0,
                        scale,
                        &masks,
                        q.as_ptr(),
                        k16.as_ptr(),
                        n_ctx * hd,
                        vt16.as_ptr(),
                        v_stride,
                        out_vk.as_mut_ptr(),
                    )
                    .expect("run_verify_f16_vt");
                }
                let ver_ms = t0.elapsed().as_secs_f64() * 1e3;

                // Exact f64 reference for causal chain verify
                let mut out_ref = vec![0.0f32; t * h * hd];
                let mut scores = vec![0.0f64; n_kv];
                for ln in 0..t {
                    let lim = pos0 + ln + 1;
                    for hi in 0..h {
                        let g = hi / group;
                        let qr = &q[(ln * h + hi) * hd..(ln * h + hi + 1) * hd];
                        let mut m = f64::NEG_INFINITY;
                        for p in 0..lim {
                            let kr = &k16[(g * n_ctx + p) * hd..(g * n_ctx + p + 1) * hd];
                            let mut dot = 0.0f64;
                            for d in 0..hd {
                                dot += qr[d] as f64 * h2f(kr[d]) as f64;
                            }
                            let sc = dot * scale as f64;
                            scores[p] = sc;
                            if sc > m {
                                m = sc;
                            }
                        }
                        let mut l = 0.0f64;
                        let mut acc = [0.0f64; VK_ATTN_HD];
                        for p in 0..lim {
                            let w = (scores[p] - m).exp();
                            l += w;
                            for d in 0..hd {
                                acc[d] += w * h2f(vt16[(g * hd + d) * v_stride + p]) as f64;
                            }
                        }
                        let dst = &mut out_ref[(ln * h + hi) * hd..(ln * h + hi + 1) * hd];
                        for d in 0..hd {
                            dst[d] = (acc[d] / l) as f32;
                        }
                    }
                }
                let (ma, cos) = compare_f32(&out_ref, &out_vk);
                eprintln!(
                    "[Wave 2 {label} (v_stride={v_stride})] e2e={ver_ms:.2} ms | vs f64: max_abs={ma:.3e} cos={cos:.8}"
                );
                assert!(
                    ma < 2e-4 && cos >= 0.999999,
                    "{label} vs f64 failed: ma={ma} cos={cos}"
                );
            }
            unsafe {
                eng.clear_kv_host_cache();
            }
        }

        #[test]
        #[expect(clippy::needless_range_loop)]
        fn vk_attn_live_adreno_wave3_q8_gqa6_and_gqa8_parity_and_speed() {
            let Ok(mut eng) = VkGqaAttn::open() else {
                eprintln!("[vk_attn Wave 3 Q8] skipped: no Vulkan compute device");
                return;
            };
            // Require the accelerated pipeline on Adreno. Run the same
            // Q8 parity and timing checks on other vendors' fallback pipelines.
            const QUALCOMM: u32 = 0x5143;
            if eng.vendor_id.is_none_or(|vendor| vendor == QUALCOMM) {
                assert!(
                    eng.use_q8_dp4a,
                    "expected DP4A support on live Adreno device"
                );
            }
            let hd = VK_ATTN_HD;
            let scale = 1.0f32 / (hd as f32).sqrt();
            let mut rng = 0x5761_7665_335f_5138u64;

            // Exact f64 reference for selected token indices on Q8_0 KV (with optional fused gate).
            let ref_q8_tokens = |t_indices: &[usize],
                                 h: usize,
                                 h_kv: usize,
                                 n_kv: usize,
                                 n_ctx: usize,
                                 pos0: usize,
                                 q: &[f32],
                                 k8: &[u8],
                                 v8: &[u8],
                                 gate: Option<&[f32]>|
             -> Vec<f32> {
                let group = h / h_kv;
                let mut out = vec![0.0f32; t_indices.len() * h * hd];
                let mut kd = vec![0.0f32; hd];
                let mut vd = vec![0.0f32; hd];
                let mut scores = vec![0.0f64; n_kv];
                for (oi, &ti) in t_indices.iter().enumerate() {
                    let lim = (pos0 + ti + 1).min(n_kv);
                    for g in 0..h_kv {
                        for gh in 0..group {
                            let hi = g * group + gh;
                            let qr = &q[(ti * h + hi) * hd..(ti * h + hi + 1) * hd];
                            let mut m = f64::NEG_INFINITY;
                            for p in 0..lim {
                                let krow = &k8[(g * n_ctx + p) * Q8_0_ROW_BYTES
                                    ..(g * n_ctx + p + 1) * Q8_0_ROW_BYTES];
                                deq_q8_row(krow, &mut kd);
                                let mut dot = 0.0f64;
                                for d in 0..hd {
                                    dot += qr[d] as f64 * kd[d] as f64;
                                }
                                let sc = dot * scale as f64;
                                scores[p] = sc;
                                if sc > m {
                                    m = sc;
                                }
                            }
                            let mut l = 0.0f64;
                            let mut acc = [0.0f64; VK_ATTN_HD];
                            for p in 0..lim {
                                let w = (scores[p] - m).exp();
                                l += w;
                                let vrow = &v8[(g * n_ctx + p) * Q8_0_ROW_BYTES
                                    ..(g * n_ctx + p + 1) * Q8_0_ROW_BYTES];
                                deq_q8_row(vrow, &mut vd);
                                for d in 0..hd {
                                    acc[d] += w * vd[d] as f64;
                                }
                            }
                            let dst = &mut out[(oi * h + hi) * hd..(oi * h + hi + 1) * hd];
                            for d in 0..hd {
                                let mut y = if l > 0.0 { (acc[d] / l) as f32 } else { 0.0 };
                                if let Some(gp) = gate {
                                    let gv = gp[(ti * h + hi) * hd + d].clamp(-88.0, 88.0);
                                    y *= 1.0 / (1.0 + (-gv).exp());
                                }
                                dst[d] = y;
                            }
                        }
                    }
                }
                out
            };

            // 1. Edge-case parity (non-multiple-of-64 n_kv, non-multiple-of-8/6 T, NaN-poisoned
            //    Q8_0 KV tails, fused gate off + on) for both Wave 3 GQA=6 and Wave 3 GQA=8/16.
            for &(label, t, h, h_kv, n_kv, pos0) in &[
                (
                    "GQA6_edge_T37_KV511",
                    37usize,
                    48usize,
                    8usize,
                    511usize,
                    474usize,
                ),
                (
                    "GQA8_edge_T37_KV511",
                    37usize,
                    32usize,
                    4usize,
                    511usize,
                    474usize,
                ),
                (
                    "GQA16_edge_T37_KV511",
                    37usize,
                    32usize,
                    2usize,
                    511usize,
                    474usize,
                ),
            ] {
                let n_ctx = ((n_kv + 63) & !63) + 64;
                let q: Vec<f32> = (0..t * h * hd).map(|_| lcg_f32(&mut rng)).collect();
                let gate: Vec<f32> = (0..t * h * hd).map(|_| lcg_f32(&mut rng)).collect();
                // Poison entire KV buffer with FP16 NaN scale (0x7e00) + 0x7f bytes so any OOB read explodes!
                let mut k8 = vec![0x7fu8; h_kv * n_ctx * Q8_0_ROW_BYTES];
                let mut v8 = vec![0x7fu8; h_kv * n_ctx * Q8_0_ROW_BYTES];
                for g in 0..h_kv {
                    for p in 0..n_ctx {
                        for bi in 0..Q8_0_NBLK {
                            let off = (g * n_ctx + p) * Q8_0_ROW_BYTES + bi * Q8_0_BLK_BYTES;
                            k8[off] = 0x00;
                            k8[off + 1] = 0x7e;
                            v8[off] = 0x00;
                            v8[off + 1] = 0x7e;
                        }
                    }
                }
                let mut tmpf = [0.0f32; VK_ATTN_HD];
                for g in 0..h_kv {
                    for p in 0..n_kv {
                        for d in 0..hd {
                            tmpf[d] = lcg_f32(&mut rng);
                        }
                        quant_q8_row(
                            &tmpf,
                            &mut k8[(g * n_ctx + p) * Q8_0_ROW_BYTES
                                ..(g * n_ctx + p + 1) * Q8_0_ROW_BYTES],
                        );
                        for d in 0..hd {
                            tmpf[d] = lcg_f32(&mut rng);
                        }
                        quant_q8_row(
                            &tmpf,
                            &mut v8[(g * n_ctx + p) * Q8_0_ROW_BYTES
                                ..(g * n_ctx + p + 1) * Q8_0_ROW_BYTES],
                        );
                    }
                }
                let all_t: Vec<usize> = (0..t).collect();
                for has_gate in [false, true] {
                    let mut out_vk = vec![0.0f32; t * h * hd];
                    let gi = has_gate.then(|| VkGateInput {
                        ptr: gate.as_ptr(),
                        tok_stride: h * hd,
                        head_stride: hd,
                    });
                    unsafe {
                        eng.run_gqa_q8_gated(
                            t,
                            h,
                            h_kv,
                            n_kv,
                            pos0,
                            scale,
                            q.as_ptr(),
                            k8.as_ptr(),
                            n_ctx * Q8_0_ROW_BYTES,
                            v8.as_ptr(),
                            n_ctx * Q8_0_ROW_BYTES,
                            gi,
                            out_vk.as_mut_ptr(),
                        )
                        .expect("Wave 3 Q8 run_gqa_q8_gated failed");
                    }
                    let out_ref = ref_q8_tokens(
                        &all_t,
                        h,
                        h_kv,
                        n_kv,
                        n_ctx,
                        pos0,
                        &q,
                        &k8,
                        &v8,
                        has_gate.then_some(gate.as_slice()),
                    );
                    let (ma, cos) = compare_f32(&out_ref, &out_vk);
                    eprintln!(
                        "[Wave 3 Q8 {label} gate={has_gate}] vs f64: max_abs={ma:.3e} cos={cos:.8}"
                    );
                    assert!(
                        ma < 2e-4 && cos >= 0.99999,
                        "{label} gate={has_gate} parity failed: ma={ma} cos={cos}"
                    );
                }
            }

            // 2. Full-scale Adreno X1-45 timing + sampled f64 parity for Nanbeige 48:8 & MiniCPM5.
            for &(label, t, h, h_kv, n_kv, pos0) in &[
                (
                    "Nanbeige_48:8_GQA6_T1024_KV2048",
                    1024usize,
                    48usize,
                    8usize,
                    2048usize,
                    1024usize,
                ),
                (
                    "Nanbeige_48:8_GQA6_T2048_KV2048",
                    2048usize,
                    48usize,
                    8usize,
                    2048usize,
                    0usize,
                ),
                (
                    "MiniCPM5_32:4_GQA8_T1024_KV2048",
                    1024usize,
                    32usize,
                    4usize,
                    2048usize,
                    1024usize,
                ),
                (
                    "MiniCPM5_32:2_GQA16_T1024_KV2048",
                    1024usize,
                    32usize,
                    2usize,
                    2048usize,
                    1024usize,
                ),
            ] {
                let n_ctx = (n_kv + 63) & !63;
                let q: Vec<f32> = (0..t * h * hd).map(|_| lcg_f32(&mut rng)).collect();
                let mut k8 = vec![0u8; h_kv * n_ctx * Q8_0_ROW_BYTES];
                let mut v8 = vec![0u8; h_kv * n_ctx * Q8_0_ROW_BYTES];
                let mut tmpf = [0.0f32; VK_ATTN_HD];
                for g in 0..h_kv {
                    for p in 0..n_kv {
                        for d in 0..hd {
                            tmpf[d] = lcg_f32(&mut rng);
                        }
                        quant_q8_row(
                            &tmpf,
                            &mut k8[(g * n_ctx + p) * Q8_0_ROW_BYTES
                                ..(g * n_ctx + p + 1) * Q8_0_ROW_BYTES],
                        );
                        for d in 0..hd {
                            tmpf[d] = lcg_f32(&mut rng);
                        }
                        quant_q8_row(
                            &tmpf,
                            &mut v8[(g * n_ctx + p) * Q8_0_ROW_BYTES
                                ..(g * n_ctx + p + 1) * Q8_0_ROW_BYTES],
                        );
                    }
                }
                let mut out_vk = vec![0.0f32; t * h * hd];
                // Warmup + timed e2e
                unsafe {
                    eng.run_gqa_q8(
                        t,
                        h,
                        h_kv,
                        n_kv,
                        pos0,
                        scale,
                        q.as_ptr(),
                        k8.as_ptr(),
                        n_ctx * Q8_0_ROW_BYTES,
                        v8.as_ptr(),
                        n_ctx * Q8_0_ROW_BYTES,
                        out_vk.as_mut_ptr(),
                    )
                    .expect("Wave 3 Q8 warmup");
                }
                let t0 = Instant::now();
                unsafe {
                    eng.run_gqa_q8(
                        t,
                        h,
                        h_kv,
                        n_kv,
                        pos0,
                        scale,
                        q.as_ptr(),
                        k8.as_ptr(),
                        n_ctx * Q8_0_ROW_BYTES,
                        v8.as_ptr(),
                        n_ctx * Q8_0_ROW_BYTES,
                        out_vk.as_mut_ptr(),
                    )
                    .expect("Wave 3 Q8 timed e2e");
                }
                let e2e_ms = t0.elapsed().as_secs_f64() * 1e3;

                // Pure-GPU timing via mt_prepare + mt_stage_q8 + mt_submit_slot + wait_slot
                let mut out_mt = vec![0.0f32; t * h * hd];
                unsafe {
                    eng.mt_prepare(
                        0, true, t, h, h_kv, n_kv, n_kv, pos0, scale, false, false, None,
                    )
                    .expect("Wave 3 mt_prepare");
                    eng.mt_stage_q8(
                        0,
                        t,
                        h,
                        h_kv,
                        0,
                        n_kv,
                        q.as_ptr(),
                        k8.as_ptr(),
                        n_ctx * Q8_0_ROW_BYTES,
                        v8.as_ptr(),
                        n_ctx * Q8_0_ROW_BYTES,
                        None,
                        0,
                        1,
                    );
                    let tg = Instant::now();
                    eng.mt_submit_slot(0).expect("Wave 3 mt_submit_slot");
                    eng.wait_slot(0).expect("Wave 3 wait_slot");
                    let gpu_ms = tg.elapsed().as_secs_f64() * 1e3;
                    eng.mt_copy_out_slot(0, t, h, h_kv, out_mt.as_mut_ptr(), 0, 1);

                    let (ma_mt, _) = compare_f32(&out_vk, &out_mt);
                    assert_eq!(ma_mt, 0.0, "{label}: run_gqa_q8 vs mt_* mismatch");

                    // Sample 4 tokens across the prompt for exact f64 check
                    let sample_t = [0usize, t / 3, (2 * t) / 3, t - 1];
                    let ref_s =
                        ref_q8_tokens(&sample_t, h, h_kv, n_kv, n_ctx, pos0, &q, &k8, &v8, None);
                    let mut vk_s = Vec::with_capacity(ref_s.len());
                    for &ti in &sample_t {
                        vk_s.extend_from_slice(&out_vk[ti * h * hd..(ti + 1) * h * hd]);
                    }
                    let (ma, cos) = compare_f32(&ref_s, &vk_s);
                    eprintln!(
                        "[Wave 3 Q8 {label}] pure-GPU={gpu_ms:.2} ms e2e={e2e_ms:.2} ms | vs f64: max_abs={ma:.3e} cos={cos:.8}"
                    );
                    assert!(
                        ma < 2e-4 && cos >= 0.99999,
                        "{label} vs f64 failed: ma={ma} cos={cos}"
                    );
                }
            }
        }

        #[test]
        #[expect(clippy::needless_range_loop)]
        fn vk_attn_live_adreno_mt_head_range_split_bit_exact_parity() {
            let Ok(mut eng) = VkGqaAttn::open() else {
                eprintln!("[vk_attn head-range split] skipped: no Vulkan compute device");
                return;
            };
            let hd = VK_ATTN_HD;
            let scale = 1.0f32 / (hd as f32).sqrt();
            let mut rng = 0x4845_4144_5350_4c49u64;

            // Test Nanbeige 48:8 split (0..5 + 5..8) and MiniCPM5 32:2 split (0..1 + 1..2)
            // for BOTH F16 and Q8, with and without fused gate, and cooperative nth=4 staging.
            for &(label, t, h, h_kv, split_at, n_kv, pos0) in &[
                (
                    "Nanbeige_48:8_split_5_3",
                    37usize,
                    48usize,
                    8usize,
                    5usize,
                    511usize,
                    474usize,
                ),
                (
                    "MiniCPM5_32:2_split_1_1",
                    37usize,
                    32usize,
                    2usize,
                    1usize,
                    511usize,
                    474usize,
                ),
            ] {
                let n_ctx = (n_kv + 63) & !63;
                let q: Vec<f32> = (0..t * h * hd).map(|_| lcg_f32(&mut rng)).collect();
                let gate: Vec<f32> = (0..t * h * hd).map(|_| lcg_f32(&mut rng)).collect();
                let mut k16 = vec![0u16; h_kv * n_ctx * hd];
                let mut vt16 = vec![0u16; h_kv * hd * n_ctx];
                let mut k8 = vec![0u8; h_kv * n_ctx * Q8_0_ROW_BYTES];
                let mut v8 = vec![0u8; h_kv * n_ctx * Q8_0_ROW_BYTES];
                let mut tmpf = [0.0f32; VK_ATTN_HD];
                let mut tmp16 = [0u16; VK_ATTN_HD];
                for g in 0..h_kv {
                    for p in 0..n_kv {
                        for d in 0..hd {
                            tmpf[d] = lcg_f32(&mut rng);
                        }
                        ops::fp32_to_fp16(
                            &tmpf,
                            &mut k16[(g * n_ctx + p) * hd..(g * n_ctx + p + 1) * hd],
                        );
                        quant_q8_row(
                            &tmpf,
                            &mut k8[(g * n_ctx + p) * Q8_0_ROW_BYTES
                                ..(g * n_ctx + p + 1) * Q8_0_ROW_BYTES],
                        );
                        for d in 0..hd {
                            tmpf[d] = lcg_f32(&mut rng);
                        }
                        ops::fp32_to_fp16(&tmpf, &mut tmp16);
                        for d in 0..hd {
                            vt16[(g * hd + d) * n_ctx + p] = tmp16[d];
                        }
                        quant_q8_row(
                            &tmpf,
                            &mut v8[(g * n_ctx + p) * Q8_0_ROW_BYTES
                                ..(g * n_ctx + p + 1) * Q8_0_ROW_BYTES],
                        );
                    }
                }

                for is_q8 in [false, true] {
                    for has_gate in [false, true] {
                        let gi = has_gate.then(|| VkGateInput {
                            ptr: gate.as_ptr(),
                            tok_stride: h * hd,
                            head_stride: hd,
                        });
                        // Full 0..h_kv baseline
                        let mut out_full = vec![0.0f32; t * h * hd];
                        unsafe {
                            eng.mt_prepare(
                                0, is_q8, t, h, h_kv, n_kv, n_kv, pos0, scale, has_gate, false,
                                None,
                            )
                            .expect("full mt_prepare");
                            for ith in 0..4 {
                                if is_q8 {
                                    eng.mt_stage_q8(
                                        0,
                                        t,
                                        h,
                                        h_kv,
                                        0,
                                        n_kv,
                                        q.as_ptr(),
                                        k8.as_ptr(),
                                        n_ctx * Q8_0_ROW_BYTES,
                                        v8.as_ptr(),
                                        n_ctx * Q8_0_ROW_BYTES,
                                        gi,
                                        ith,
                                        4,
                                    );
                                } else {
                                    eng.mt_stage_f16_vt(
                                        0,
                                        t,
                                        h,
                                        h_kv,
                                        0,
                                        n_kv,
                                        q.as_ptr(),
                                        k16.as_ptr(),
                                        n_ctx * hd,
                                        vt16.as_ptr(),
                                        n_ctx,
                                        gi,
                                        ith,
                                        4,
                                    );
                                }
                            }
                            eng.mt_submit_slot(0).expect("full mt_submit_slot");
                            eng.wait_slot(0).expect("full wait_slot");
                            for ith in 0..4 {
                                eng.mt_copy_out_slot(0, t, h, h_kv, out_full.as_mut_ptr(), ith, 4);
                            }
                        }

                        // Split 0..split_at (slot 0) + split_at..h_kv (slot 1) into poisoned out_split
                        let sentinel = f32::from_bits(0x7fc0_1234);
                        let mut out_split = vec![sentinel; t * h * hd];
                        let ranges = [
                            (0usize, 0usize, split_at),
                            (1usize, split_at, h_kv - split_at),
                        ];
                        unsafe {
                            for &(slot, kvh_start, kvh_count) in &ranges {
                                eng.mt_prepare_head_range(
                                    slot, is_q8, t, h, h_kv, kvh_start, kvh_count, n_kv, n_kv,
                                    pos0, scale, has_gate, false, None,
                                )
                                .expect("split mt_prepare_head_range");
                                for ith in 0..4 {
                                    if is_q8 {
                                        eng.mt_stage_q8_heads(
                                            slot,
                                            t,
                                            h,
                                            h_kv,
                                            kvh_start,
                                            kvh_count,
                                            0,
                                            n_kv,
                                            q.as_ptr(),
                                            k8.as_ptr(),
                                            n_ctx * Q8_0_ROW_BYTES,
                                            v8.as_ptr(),
                                            n_ctx * Q8_0_ROW_BYTES,
                                            gi,
                                            ith,
                                            4,
                                        );
                                    } else {
                                        eng.mt_stage_f16_vt_heads(
                                            slot,
                                            t,
                                            h,
                                            h_kv,
                                            kvh_start,
                                            kvh_count,
                                            0,
                                            n_kv,
                                            q.as_ptr(),
                                            k16.as_ptr(),
                                            n_ctx * hd,
                                            vt16.as_ptr(),
                                            n_ctx,
                                            gi,
                                            ith,
                                            4,
                                        );
                                    }
                                }
                                eng.mt_submit_slot(slot).expect("split mt_submit_slot");
                            }
                            for &(slot, kvh_start, kvh_count) in &ranges {
                                eng.wait_slot(slot).expect("split wait_slot");
                                for ith in 0..4 {
                                    eng.mt_copy_out_heads(
                                        slot,
                                        t,
                                        h,
                                        h_kv,
                                        kvh_start,
                                        kvh_count,
                                        out_split.as_mut_ptr(),
                                        ith,
                                        4,
                                    );
                                }
                            }
                        }

                        // Exact bit-for-bit equality!
                        let mut mismatches = 0usize;
                        for (a, b) in out_full.iter().zip(out_split.iter()) {
                            if a.to_bits() != b.to_bits() {
                                mismatches += 1;
                            }
                        }
                        let (ma, cos) = compare_f32(&out_full, &out_split);
                        eprintln!(
                            "[vk_attn head-range {label} is_q8={is_q8} gate={has_gate}] bit_mismatches={mismatches} max_abs={ma:.3e} cos={cos:.8}"
                        );
                        assert_eq!(
                            mismatches, 0,
                            "{label} is_q8={is_q8} gate={has_gate}: expected bit-exact split parity"
                        );
                    }
                }

                // Also verify DualPipe shared-KV on a head subset (0..split_at): slot 0 covers
                // uA [0..t_a), slot 1 shares slot 0's KV bank for uB [t_a..t), bit-exact vs single!
                let t_a = 17usize;
                let t_b = t - t_a;
                for is_q8 in [false, true] {
                    let mut out_ref = vec![0.0f32; t * h * hd];
                    let mut out_dp = vec![0.0f32; t * h * hd];
                    unsafe {
                        eng.mt_prepare_head_range(
                            0, is_q8, t, h, h_kv, 0, split_at, n_kv, n_kv, pos0, scale, false,
                            false, None,
                        )
                        .expect("dp ref prepare");
                        if is_q8 {
                            eng.mt_stage_q8_heads(
                                0,
                                t,
                                h,
                                h_kv,
                                0,
                                split_at,
                                0,
                                n_kv,
                                q.as_ptr(),
                                k8.as_ptr(),
                                n_ctx * Q8_0_ROW_BYTES,
                                v8.as_ptr(),
                                n_ctx * Q8_0_ROW_BYTES,
                                None,
                                0,
                                1,
                            );
                        } else {
                            eng.mt_stage_f16_vt_heads(
                                0,
                                t,
                                h,
                                h_kv,
                                0,
                                split_at,
                                0,
                                n_kv,
                                q.as_ptr(),
                                k16.as_ptr(),
                                n_ctx * hd,
                                vt16.as_ptr(),
                                n_ctx,
                                None,
                                0,
                                1,
                            );
                        }
                        eng.mt_submit_slot(0).expect("dp ref submit");
                        eng.wait_slot(0).expect("dp ref wait");
                        eng.mt_copy_out_heads(
                            0,
                            t,
                            h,
                            h_kv,
                            0,
                            split_at,
                            out_ref.as_mut_ptr(),
                            0,
                            1,
                        );

                        let n_kv_a = pos0 + t_a;
                        eng.mt_prepare_head_range(
                            0, is_q8, t_a, h, h_kv, 0, split_at, n_kv_a, n_kv, pos0, scale, false,
                            false, None,
                        )
                        .expect("dp uA prepare");
                        if is_q8 {
                            eng.mt_stage_q8_heads(
                                0,
                                t_a,
                                h,
                                h_kv,
                                0,
                                split_at,
                                0,
                                n_kv_a,
                                q.as_ptr(),
                                k8.as_ptr(),
                                n_ctx * Q8_0_ROW_BYTES,
                                v8.as_ptr(),
                                n_ctx * Q8_0_ROW_BYTES,
                                None,
                                0,
                                1,
                            );
                        } else {
                            eng.mt_stage_f16_vt_heads(
                                0,
                                t_a,
                                h,
                                h_kv,
                                0,
                                split_at,
                                0,
                                n_kv_a,
                                q.as_ptr(),
                                k16.as_ptr(),
                                n_ctx * hd,
                                vt16.as_ptr(),
                                n_ctx,
                                None,
                                0,
                                1,
                            );
                        }
                        eng.mt_submit_slot(0).expect("dp uA submit");
                        eng.wait_slot(0).expect("dp uA wait");
                        eng.mt_copy_out_heads(
                            0,
                            t_a,
                            h,
                            h_kv,
                            0,
                            split_at,
                            out_dp.as_mut_ptr(),
                            0,
                            1,
                        );

                        eng.mt_prepare_head_range(
                            1,
                            is_q8,
                            t_b,
                            h,
                            h_kv,
                            0,
                            split_at,
                            n_kv,
                            n_kv,
                            pos0 + t_a,
                            scale,
                            false,
                            true,
                            None,
                        )
                        .expect("dp uB shared prepare");
                        if is_q8 {
                            eng.mt_stage_q8_heads(
                                1,
                                t_b,
                                h,
                                h_kv,
                                0,
                                split_at,
                                n_kv_a,
                                n_kv,
                                q.as_ptr().add(t_a * h * hd),
                                k8.as_ptr(),
                                n_ctx * Q8_0_ROW_BYTES,
                                v8.as_ptr(),
                                n_ctx * Q8_0_ROW_BYTES,
                                None,
                                0,
                                1,
                            );
                        } else {
                            eng.mt_stage_f16_vt_heads(
                                1,
                                t_b,
                                h,
                                h_kv,
                                0,
                                split_at,
                                n_kv_a,
                                n_kv,
                                q.as_ptr().add(t_a * h * hd),
                                k16.as_ptr(),
                                n_ctx * hd,
                                vt16.as_ptr(),
                                n_ctx,
                                None,
                                0,
                                1,
                            );
                        }
                        eng.mt_submit_slot(1).expect("dp uB submit");
                        eng.wait_slot(1).expect("dp uB wait");
                        eng.mt_copy_out_heads(
                            1,
                            t_b,
                            h,
                            h_kv,
                            0,
                            split_at,
                            out_dp.as_mut_ptr().add(t_a * h * hd),
                            0,
                            1,
                        );
                    }
                    assert!(
                        out_ref
                            .iter()
                            .zip(out_dp.iter())
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{label} DualPipe shared-KV head subset is_q8={is_q8} mismatch"
                    );
                }
            }

            // Invalid range and mismatched shared-KV head-range guards
            unsafe {
                assert!(eng
                    .mt_prepare_head_range(
                        0, true, 8, 48, 8, 0, 0, 64, 64, 56, scale, false, false, None
                    )
                    .is_err());
                assert!(eng
                    .mt_prepare_head_range(
                        0, true, 8, 48, 8, 5, 4, 64, 64, 56, scale, false, false, None
                    )
                    .is_err());
                eng.mt_prepare_head_range(
                    0, true, 8, 48, 8, 0, 5, 64, 64, 56, scale, false, false, None,
                )
                .expect("slot0 0..5");
                assert!(eng
                    .mt_prepare_head_range(
                        1, true, 8, 48, 8, 5, 3, 64, 64, 56, scale, false, true, None
                    )
                    .is_err());
            }
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod imp {
    use super::{VkGateInput, VkMtZeroCopyHints};

    pub struct VkGqaAttn;
    pub struct VkAttnPending;

    impl VkGqaAttn {
        pub fn open() -> Result<Box<Self>, String> {
            Err("vk-attn: Linux only".into())
        }

        pub fn has_external_memory_host(&self) -> bool {
            false
        }

        pub fn zerocopy_enabled(&self) -> bool {
            false
        }
    }

    /// # Safety
    /// This backend is unavailable and never dereferences the supplied pointers.
    pub unsafe fn evict_host_range(_start_addr: usize, _end_addr: usize) {}

    pub fn mixed_gqa16_active() -> bool {
        false
    }

    pub fn verify_zerocopy_active() -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    /// # Safety
    /// This backend is unavailable and never dereferences the supplied pointers.
    pub unsafe fn mt_prepare(
        _slot: usize,
        _is_q8: bool,
        _t: usize,
        _h: usize,
        _h_kv: usize,
        _n_kv: usize,
        _n_kv_stride_req: usize,
        _pos0: usize,
        _scale: f32,
        _has_gate: bool,
        _share_kv_from_slot0: bool,
        _zc_hints: Option<VkMtZeroCopyHints>,
    ) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    /// # Safety
    /// This backend is unavailable and never dereferences the supplied pointers.
    pub unsafe fn mt_prepare_head_range(
        _slot: usize,
        _is_q8: bool,
        _t: usize,
        _h: usize,
        _h_kv: usize,
        _kvh_start: usize,
        _kvh_count: usize,
        _n_kv: usize,
        _n_kv_stride_req: usize,
        _pos0: usize,
        _scale: f32,
        _has_gate: bool,
        _share_kv_from_slot0: bool,
        _zc_hints: Option<VkMtZeroCopyHints>,
    ) -> bool {
        false
    }

    pub fn mt_slot_ok(_slot: usize) -> bool {
        false
    }

    pub fn mt_slot_uses_zc(_slot: usize) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    /// # Safety
    /// This backend is unavailable and never dereferences the supplied pointers.
    pub unsafe fn mt_stage_f16_vt(
        _slot: usize,
        _t: usize,
        _h: usize,
        _h_kv: usize,
        _kv_begin: usize,
        _n_kv: usize,
        _q_f32: *const f32,
        _k_base: *const u16,
        _k_head_stride: usize,
        _vt_base: *const u16,
        _v_stride: usize,
        _gate: Option<VkGateInput>,
        _ith: usize,
        _nth: usize,
    ) {
    }

    #[allow(clippy::too_many_arguments)]
    /// # Safety
    /// This backend is unavailable and never dereferences the supplied pointers.
    pub unsafe fn mt_stage_f16_vt_heads(
        _slot: usize,
        _t: usize,
        _h: usize,
        _h_kv: usize,
        _kvh_start: usize,
        _kvh_count: usize,
        _kv_begin: usize,
        _n_kv: usize,
        _q_f32: *const f32,
        _k_base: *const u16,
        _k_head_stride: usize,
        _vt_base: *const u16,
        _v_stride: usize,
        _gate: Option<VkGateInput>,
        _ith: usize,
        _nth: usize,
    ) {
    }

    #[allow(clippy::too_many_arguments)]
    /// # Safety
    /// This backend is unavailable and never dereferences the supplied pointers.
    pub unsafe fn mt_stage_q8(
        _slot: usize,
        _t: usize,
        _h: usize,
        _h_kv: usize,
        _kv_begin: usize,
        _n_kv: usize,
        _q_f32: *const f32,
        _k8_base: *const u8,
        _k8_head_stride: usize,
        _v8_base: *const u8,
        _v8_head_stride: usize,
        _gate: Option<VkGateInput>,
        _ith: usize,
        _nth: usize,
    ) {
    }

    #[allow(clippy::too_many_arguments)]
    /// # Safety
    /// This backend is unavailable and never dereferences the supplied pointers.
    pub unsafe fn mt_stage_q8_heads(
        _slot: usize,
        _t: usize,
        _h: usize,
        _h_kv: usize,
        _kvh_start: usize,
        _kvh_count: usize,
        _kv_begin: usize,
        _n_kv: usize,
        _q_f32: *const f32,
        _k8_base: *const u8,
        _k8_head_stride: usize,
        _v8_base: *const u8,
        _v8_head_stride: usize,
        _gate: Option<VkGateInput>,
        _ith: usize,
        _nth: usize,
    ) {
    }

    /// # Safety
    /// This backend is unavailable and never dereferences the supplied pointers.
    pub unsafe fn mt_submit(_slot: usize) -> bool {
        false
    }

    /// # Safety
    /// This backend is unavailable and never dereferences the supplied pointers.
    pub unsafe fn mt_wait(_slot: usize) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    /// # Safety
    /// This backend is unavailable and never dereferences the supplied pointers.
    pub unsafe fn mt_copy_out(
        _slot: usize,
        _t: usize,
        _h: usize,
        _h_kv: usize,
        _out_dst: *mut f32,
        _ith: usize,
        _nth: usize,
    ) {
    }

    #[allow(clippy::too_many_arguments)]
    /// # Safety
    /// This backend is unavailable and never dereferences the supplied pointers.
    pub unsafe fn mt_copy_out_heads(
        _slot: usize,
        _t: usize,
        _h: usize,
        _h_kv: usize,
        _kvh_start: usize,
        _kvh_count: usize,
        _out_dst: *mut f32,
        _ith: usize,
        _nth: usize,
    ) {
    }

    #[allow(clippy::too_many_arguments)]
    /// # Safety
    /// This backend is unavailable and never dereferences the supplied pointers.
    pub(crate) unsafe fn prepare_verify_kv(
        _is_q8: bool,
        _t: usize,
        _h: usize,
        _h_kv: usize,
        _pos0: usize,
        _scale: f32,
        _kv_hints: Option<super::VerifyKv>,
    ) -> bool {
        false
    }

    /// # Safety
    /// This backend is unavailable and never dereferences the supplied pointers.
    pub unsafe fn mt_verify_stage_q_head(_ln: usize, _hi: usize, _q_head_f32: *const f32) {}

    #[allow(clippy::too_many_arguments)]
    /// # Safety
    /// This backend is unavailable and never dereferences the supplied pointers.
    pub unsafe fn mt_verify_stage_kv_f16_vt(
        _k_base: *const u16,
        _k_head_stride: usize,
        _vt_base: *const u16,
        _v_stride: usize,
        _ith: usize,
        _nth: usize,
    ) {
    }

    #[allow(clippy::too_many_arguments)]
    /// # Safety
    /// This backend is unavailable and never dereferences the supplied pointers.
    pub unsafe fn mt_verify_stage_kv_q8(
        _k8_base: *const u8,
        _k8_head_stride: usize,
        _v8_base: *const u8,
        _v8_head_stride: usize,
        _ith: usize,
        _nth: usize,
    ) {
    }

    /// # Safety
    /// This backend is unavailable and never dereferences the supplied pointers.
    pub(crate) unsafe fn mt_verify_submit_only() -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    /// # Safety
    /// This backend is unavailable and never dereferences the supplied pointers.
    pub unsafe fn mt_verify_merge_f16_vt(
        _tree_masks: &[u16],
        _k_base: *const u16,
        _k_head_stride: usize,
        _vt_base: *const u16,
        _v_stride: usize,
        _agate_base: *const f32,
        _agate_lanes: usize,
        _out_base: *mut f32,
        _out_lane_stride: usize,
        _ith: usize,
        _nth: usize,
    ) {
    }

    #[allow(clippy::too_many_arguments)]
    /// # Safety
    /// This backend is unavailable and never dereferences the supplied pointers.
    pub unsafe fn mt_verify_merge_q8(
        _tree_masks: &[u16],
        _k8_base: *const u8,
        _k8_head_stride: usize,
        _v8_base: *const u8,
        _v8_head_stride: usize,
        _agate_base: *const f32,
        _agate_lanes: usize,
        _out_base: *mut f32,
        _out_lane_stride: usize,
        _ith: usize,
        _nth: usize,
    ) {
    }

    #[allow(clippy::too_many_arguments)]
    /// # Safety
    /// This backend is unavailable and never dereferences the supplied pointers.
    pub unsafe fn try_run_f16_vt(
        _t: usize,
        _h: usize,
        _h_kv: usize,
        _n_kv: usize,
        _pos0: usize,
        _scale: f32,
        _q_f32: *const f32,
        _k_base: *const u16,
        _k_head_stride: usize,
        _vt_base: *const u16,
        _v_stride: usize,
        _out: *mut f32,
    ) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    /// # Safety
    /// This backend is unavailable and never dereferences the supplied pointers.
    pub unsafe fn try_run_q8(
        _t: usize,
        _h: usize,
        _h_kv: usize,
        _n_kv: usize,
        _pos0: usize,
        _scale: f32,
        _q_f32: *const f32,
        _k8_base: *const u8,
        _k8_head_stride: usize,
        _v8_base: *const u8,
        _v8_head_stride: usize,
        _out: *mut f32,
    ) -> bool {
        false
    }
}

pub use imp::{
    evict_host_range, mixed_gqa16_active, mt_copy_out, mt_copy_out_heads, mt_prepare,
    mt_prepare_head_range, mt_slot_ok, mt_slot_uses_zc, mt_stage_f16_vt, mt_stage_f16_vt_heads,
    mt_stage_q8, mt_stage_q8_heads, mt_submit, mt_verify_merge_f16_vt, mt_verify_merge_q8,
    mt_verify_stage_kv_f16_vt, mt_verify_stage_kv_q8, mt_verify_stage_q_head, mt_wait,
    try_run_f16_vt, try_run_q8, verify_zerocopy_active, VkAttnPending, VkGqaAttn,
};

pub(crate) use imp::{mt_verify_submit_only, prepare_verify_kv};

/// Prepare with optional F16 host hints.
///
/// # Safety
/// Only the coordinator may prepare an idle slot. Keep imported buffers
/// live until eviction and synchronize workers before staging.
pub unsafe fn mt_verify_prepare(
    is_q8: bool,
    t: usize,
    h: usize,
    h_kv: usize,
    pos0: usize,
    scale: f32,
    hints: Option<(*const u16, usize, *const u16, usize)>,
) -> bool {
    prepare_verify_kv(
        is_q8,
        t,
        h,
        h_kv,
        pos0,
        scale,
        hints.map(|(k, ks, v, vs)| VerifyKv::F16(k, ks, v, vs)),
    )
}

/// Submit and fence the prepared verify slot.
///
/// # Safety
/// Only the coordinator may advance the slot after the staging barrier.
pub unsafe fn mt_verify_submit_and_wait() -> bool {
    mt_verify_submit_only() && mt_wait(0)
}
