//! oxn: host-side GEMM contract for the NPU-1 oxn HMX kernels.
//!
//! `Backend` is the contract: `Y[T,O] = X[T,K] * W[O,K]^T` in the 32x32 fp16 tile layouts of
//! `npu/oxn/common/oxn_tiles.h` (W as W8 records with `GF_W8`, see `npu/oxn/common/oxn_w8.h`).
//! `emu::Emu` is a pure-Rust implementation for tests. `device::Device` (feature `device`) runs
//! the same contract on the DSP through the C host library in `npu/oxn/host`.

pub mod linear;
pub mod mapping_probe;
pub mod shared_memory;
mod weight_imports;
pub use weight_imports::ImportedWeight;
#[cfg(feature = "device")]
pub mod device;
pub mod emu;
pub mod tiles;
pub mod wfmt;

pub const GF_YCOL: u32 = 0x01;
pub const GF_NO_WFETCH: u32 = 0x02;
pub const GF_NO_YWRITE: u32 = 0x04;
pub const GF_NO_HMX: u32 = 0x08;
pub const GF_W8: u32 = 0x10;

pub const MOE_KIND_LUT4_IQ4_XS: u32 = 0;
pub const MOE_KIND_LUT4_IQ3_S: u32 = 1;
pub const MOE_KIND_LUT4_IQ3_XXS: u32 = 2;
pub const MOE_KIND_Q4K_8X8: u32 = 4;
pub const MOE_KIND_Q5K_8X8: u32 = 5;
pub const MOE_KIND_Q6K_8X8: u32 = 6;

/// `OXN_OP_MOE_FFN` flags (`MoeFfnArgs::flags`).
pub const MOE_F_FULL: u32 = 0;
pub const MOE_F_GATE_ONLY: u32 = 1;
/// High 16 bits of `MoeDesc::r_tiles` carry per-expert `w_slot` (zero-copy multi-slab weights).
pub const MOE_F_PER_EXPERT_WSLOT: u32 = 2;
pub const MOE_F_KNOWN: u32 = MOE_F_GATE_ONLY | MOE_F_PER_EXPERT_WSLOT;

/// `OXN_OP_INFO` capability bits in `rsp.v[4]`.
pub const MOE_CAP_FFN: u32 = 1 << 0;
pub const MOE_CAP_PER_EXPERT_WSLOT: u32 = 1 << 1;
pub const HC_CAP_CHAIN: u32 = 1 << 2;
pub const MOE_CAP_Q6K_8X8: u32 = 1 << 3;
pub const HC_CAP_PRE_GATED: u32 = 1 << 4;
pub const HC_CAP_SWIGLU: u32 = 1 << 5;

/// `OXN_OP_HC_CHAIN` flags (`HcChainArgs::flags`).
pub const HC_F_YCOL: u32 = 0;
pub const HC_F_PRE_GATED: u32 = 0x01;
pub const HC_F_SWIGLU: u32 = 0x02;
pub const HC_F_KNOWN: u32 = HC_F_PRE_GATED | HC_F_SWIGLU;
pub const HC_MAX_M: u32 = 512;

/// Maximum mapped buffer slots per FastRPC session (`OXN_MAX_SLOTS`).
pub const MAX_SLOTS: usize = 32;
/// Maximum single buffer allocation size (`OXN_HOST_MAX_BYTES`).
pub const MAX_SLOT_BYTES: usize = 512 << 20;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MoeDesc {
    pub x_off: u32,
    pub w_off: u32,
    pub y_off: u32,
    pub r_tiles: u32,
}

impl MoeDesc {
    /// Legacy single-`w_slot` descriptor (v0.4.0 compatible).
    #[inline]
    pub const fn new(x_off: u32, w_off: u32, y_off: u32, r_tiles: u32) -> Self {
        Self {
            x_off,
            w_off,
            y_off,
            r_tiles,
        }
    }

    /// Multi-slab descriptor packing per-expert `w_slot` into the upper 16 bits of `r_tiles`
    /// (requires `MOE_F_PER_EXPERT_WSLOT` in `MoeFfnArgs::flags`).
    #[inline]
    pub const fn with_wslot(x_off: u32, w_slot: u32, w_off: u32, y_off: u32, r_tiles: u32) -> Self {
        Self {
            x_off,
            w_off,
            y_off,
            r_tiles: (r_tiles & 0xffff) | ((w_slot & 0xffff) << 16),
        }
    }

    #[inline]
    pub const fn r_tiles_val(self, flags: u32) -> u32 {
        if (flags & MOE_F_PER_EXPERT_WSLOT) != 0 {
            self.r_tiles & 0xffff
        } else {
            self.r_tiles
        }
    }

    #[inline]
    pub const fn w_slot_val(self, flags: u32, fallback_slot: u32) -> u32 {
        if (flags & MOE_F_PER_EXPERT_WSLOT) != 0 {
            self.r_tiles >> 16
        } else {
            fallback_slot
        }
    }
}

/// Bytes for 32 output rows across `k` columns (multiple of 256) in native MoE expert layout.
#[inline]
pub const fn moe_strip32_bytes(kind: u32, k: u32) -> u32 {
    let nb = k / 256;
    match kind {
        MOE_KIND_LUT4_IQ4_XS | MOE_KIND_LUT4_IQ3_S | MOE_KIND_LUT4_IQ3_XXS => 8 * nb * 560,
        MOE_KIND_Q4K_8X8 => 4 * nb * 1152,
        MOE_KIND_Q5K_8X8 => 4 * nb * 1408,
        MOE_KIND_Q6K_8X8 => 4 * nb * 1680,
        _ => 0,
    }
}

/// Bytes for one `[o, k]` matrix in native MoE expert layout.
#[inline]
pub const fn moe_matrix_bytes(kind: u32, o: u32, k: u32) -> usize {
    (o / 32) as usize * moe_strip32_bytes(kind, k) as usize
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MoeFfnArgs {
    pub x_slot: u32,
    pub x_off: u32,
    pub w_slot: u32,
    pub w_off: u32,
    pub y_slot: u32,
    pub y_off: u32,
    pub d_slot: u32,
    pub d_off: u32,
    pub k: u32,
    pub ff: u32,
    pub experts: u32,
    pub gate_kind: u32,
    pub down_kind: u32,
    pub flags: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct HcChainArgs {
    pub x_slot: u32,
    pub x_off: u32,
    pub wd_slot: u32,
    pub wd_off: u32,
    pub wu_slot: u32,
    pub wu_off: u32,
    pub y_slot: u32,
    pub y_off: u32,
    pub r_tot: u32,
    pub k: u32,
    pub m: u32,
    pub o: u32,
    pub scale_f32_bits: u32,
    pub flags: u32,
}

/// A buffer shared with the accelerator. `ptr` stays valid until the backend is dropped.
/// `session` and `slot` name it in the backend: slots count from 0 in each session.
#[derive(Clone, Copy, Debug)]
pub struct Buf {
    pub session: u32,
    pub slot: u32,
    pub ptr: *mut u8,
    pub len: usize,
}
unsafe impl Send for Buf {}
unsafe impl Sync for Buf {}

#[derive(Clone, Copy, Debug, Default)]
pub struct GemmArgs {
    pub x_slot: u32,
    pub x_off: u32,
    pub w_slot: u32,
    pub w_off: u32,
    pub y_slot: u32,
    pub y_off: u32,
    pub t: u32,
    pub k: u32,
    pub o: u32,
    pub flags: u32,
    pub r: u32,
    pub c: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct GemmStats {
    pub wall_s: f64,
    pub dsp_us: u32,
    pub pcycles: u64,
    pub wait_pcycles: u64,
    pub hmx_pcycles: u64,
    /// W8 expansion (dequantisation) cycles on the DSP
    pub deq_pcycles: u64,
    pub steps: u32,
    pub r: u32,
    pub c: u32,
}

pub trait Backend: Send {
    fn name(&self) -> &'static str;
    /// Number of sessions (independent address spaces on the accelerator), 1 or more.
    fn sessions(&self) -> usize;
    /// VTCM bytes of session 0.
    fn vtcm_bytes(&self) -> u32;
    /// Zero-filled buffer in `session`. bytes: multiple of 4096, <= 512 MiB.
    fn alloc(&mut self, session: usize, bytes: usize) -> Result<Buf, String>;
    /// Y[T,O] = X[T,K] * W[O,K]^T in the tile layouts of npu/oxn/common/oxn_tiles.h (W: fp16 tiles, or W8 records with GF_W8).
    /// The three slots in `a` are slots of `session`.
    fn gemm(&mut self, session: usize, a: &GemmArgs) -> Result<GemmStats, String>;
    /// Fused routed-MoE FFN (gate + up + HVX SwiGLU + down) on native 4/5-bit expert layouts (`OXN_OP_MOE_FFN = 15`).
    fn moe_ffn(&mut self, _session: usize, _a: &MoeFfnArgs) -> Result<GemmStats, String> {
        Err("oxn: moe_ffn unsupported by backend".into())
    }
    /// True when the loaded accelerator skeleton advertises `OXN_OP_MOE_FFN` support via `OXN_OP_INFO`.
    fn supports_moe_ffn(&mut self) -> bool {
        false
    }
    /// True when the loaded accelerator skeleton also advertises `MOE_F_PER_EXPERT_WSLOT` (bit 1 of
    /// `OXN_OP_INFO` `v[4]`) for zero-copy multi-slab expert weight descriptors.
    fn supports_moe_ffn_slab(&mut self) -> bool {
        false
    }
    /// True when the loaded accelerator skeleton advertises `MOE_KIND_Q6K_8X8` (`kind = 6`, bit 3 of
    /// `OXN_OP_INFO` `v[4]`) for native `block_q6_Kx8` MoE experts.
    fn supports_moe_ffn_q6k(&mut self) -> bool {
        false
    }
    /// Fused in-VTCM HyperConnections chain (`hc_down -> scale -> HVX SiLU -> hc_up`, `OXN_OP_HC_CHAIN = 16`).
    fn hc_chain(&mut self, _session: usize, _a: &HcChainArgs) -> Result<GemmStats, String> {
        Err("oxn: hc_chain unsupported by backend".into())
    }
    /// True when the loaded accelerator skeleton advertises `OXN_OP_HC_CHAIN` (bit 2 of `OXN_OP_INFO` `v[4]`).
    fn supports_hc_chain(&mut self) -> bool {
        false
    }
    /// True when the loaded accelerator skeleton advertises `OXN_CAP_HC_PRE_GATED` (bit 4 of `OXN_OP_INFO` `v[4]`).
    fn supports_hc_pre_gated(&mut self) -> bool {
        false
    }
    /// True when the loaded accelerator skeleton advertises `OXN_CAP_HC_SWIGLU` (bit 5 of `OXN_OP_INFO` `v[4]`).
    fn supports_hc_swiglu(&mut self) -> bool {
        false
    }
}
