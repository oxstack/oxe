//! oxn: host-side GEMM contract for the NPU-1 oxn HMX kernels.
//!
//! `Backend` is the contract: `Y[T,O] = X[T,K] * W[O,K]^T` in the 32x32 fp16 tile layouts of
//! `npu/oxn/common/oxn_tiles.h` (W as W8 records with `GF_W8`, see `npu/oxn/common/oxn_w8.h`).
//! `emu::Emu` is a pure-Rust implementation for tests. `device::Device` (feature `device`) runs
//! the same contract on the DSP through the C host library in `npu/oxn/host`.

pub mod cache;
pub mod hex_jit;
pub mod hmx_cert;
pub mod linear;
pub mod mapping_probe;
pub mod shared_memory;
mod weight_imports;
pub use weight_imports::ImportedWeight;
#[cfg(feature = "device")]
pub mod device;
// Keep the path check testable without a FastRPC build or a DSP.
#[cfg(any(feature = "device", test))]
fn suspect_library_path(path: &std::path::Path) -> bool {
    let bytes = path.as_os_str().as_encoded_bytes();
    bytes.contains(&b':') && !bytes.contains(&b';') && !path.exists()
}

#[test]
fn fastrpc_library_path_separators() {
    use std::path::Path;
    let dir = tempfile::tempdir().unwrap();
    let single = dir.path().join("a:b");
    assert!(suspect_library_path(&single));
    std::fs::create_dir(&single).unwrap();
    assert!(!suspect_library_path(&single));
    for path in ["", "/dsp", "/a;/b", "/a:b;/c"] {
        assert!(!suspect_library_path(Path::new(path)));
    }
}

pub mod bf16;
pub mod emu;
pub mod fitq;
pub mod tiles;
pub mod vdraft;
pub mod vdraft_v2;
pub mod wfmt;

pub const OXN_PROTO_VER: u32 = 3;

pub const OP_GEMM: u32 = 6;
pub const OP_RESMODE: u32 = 10;
pub const OP_HMXCLK: u32 = 12;
pub const OP_NATIVE_BATCH: u32 = 14;
pub const OP_MOE_FFN: u32 = 15;
pub const OP_HC_CHAIN: u32 = 16;
pub const OP_BATCH: u32 = 17;
pub const OP_RMS_QUANT: u32 = 36;
pub const OP_GEMM_W8A8: u32 = 18;
pub const OP_ATTN: u32 = 19;
pub const OP_DSA: u32 = 25;
pub const OP_VTCM_DRAFT: u32 = 26;
pub const OP_NEMO_MXFP4_MOE: u32 = 27;
pub const OP_NEMO_GDP: u32 = 28;

/// `OXN_OP_RESMODE` mode values (`npu/oxn/common/oxn_proto.h`: `OXN_RES_HOLD = 0`, `OXN_RES_PEROP = 1`).
pub const RES_HOLD: u32 = 0;
pub const RES_PEROP: u32 = 1;

pub const GF_YCOL: u32 = 0x01;
pub const GF_NO_WFETCH: u32 = 0x02;
pub const GF_NO_YWRITE: u32 = 0x04;
pub const GF_NO_HMX: u32 = 0x08;
pub const GF_W8: u32 = 0x10;
pub const GF_Q4K: u32 = 0x20;
pub const GF_Q5K: u32 = 0x40;
pub const GF_Q6K: u32 = 0x80;
pub const GF_LUT4_IQ4_XS: u32 = 0x100;
pub const GF_LUT4_IQ3_S: u32 = 0x200;
pub const GF_LUT4_IQ3_XXS: u32 = 0x400;
/// W9-3: fused gate+up HVX SwiGLU epilogue (interleaved `[g_j, u_j]` 32-col tile pairs -> half-width `Y[T, O/2]`).
pub const GF_SWIGLU: u32 = 0x800;
pub const GF_NATIVE_MASK: u32 =
    GF_Q4K | GF_Q5K | GF_Q6K | GF_LUT4_IQ4_XS | GF_LUT4_IQ3_S | GF_LUT4_IQ3_XXS;
pub const GF_WFMT_MASK: u32 = GF_W8 | GF_NATIVE_MASK;
pub const GF_KNOWN: u32 = 0x1f | GF_NATIVE_MASK | GF_SWIGLU;

pub const MOE_KIND_LUT4_IQ4_XS: u32 = 0;
pub const MOE_KIND_LUT4_IQ3_S: u32 = 1;
pub const MOE_KIND_LUT4_IQ3_XXS: u32 = 2;
pub const MOE_KIND_Q4K_8X8: u32 = 4;
pub const MOE_KIND_Q5K_8X8: u32 = 5;
pub const MOE_KIND_Q6K_8X8: u32 = 6;
/// Wave 12 Coarse-Scale W4A8 INT8xINT8 HMX MoE (`(K/32)*512 B` packed int4 nibbles + `128 B` f32 scales + `128 B` i32 bias per 32-row strip).
pub const MOE_KIND_W4A8: u32 = 7;
/// One signed Q7 multiplier and offset per output and group.
pub const MOE_KIND_W4A8_GROUPED: u32 = 8;

// Qwen4 down uses a tighter grid to preserve the Q5_K distribution.
const fn moe_w4_group(k: u32) -> u32 {
    if k == 512 {
        16
    } else {
        32
    }
}

const fn moe_is_w4a8(kind: u32) -> bool {
    matches!(kind, MOE_KIND_W4A8 | MOE_KIND_W4A8_GROUPED)
}

/// `OXN_OP_MOE_FFN` flags (`MoeFfnArgs::flags`).
pub const MOE_F_FULL: u32 = 0;
pub const MOE_F_GATE_ONLY: u32 = 1;
/// High 16 bits of `MoeDesc::r_tiles` carry per-expert `w_slot` (zero-copy multi-slab weights).
pub const MOE_F_PER_EXPERT_WSLOT: u32 = 2;
/// W9-1: X slot holds shared row-major fp16 `[T, K]`; `MoeDesc::x_off` is 64B-aligned byte offset
/// inside `d_slot` (from `d_off`) to `u16 tok_idx[R_e * 32]` (`MOE_GATHER_PAD` = zero-pad row).
pub const MOE_F_GATHER_ROWS: u32 = 4;
/// Down output tiles in [K/32][R] order within each descriptor.
pub const MOE_F_YCOL: u32 = 8;
pub const MOE_F_KNOWN: u32 =
    MOE_F_GATE_ONLY | MOE_F_PER_EXPERT_WSLOT | MOE_F_GATHER_ROWS | MOE_F_YCOL;

/// Sentinel token index in `u16 tok_idx[R_e * 32]` for `MOE_F_GATHER_ROWS` (emits exact 0.0 row).
pub const MOE_GATHER_PAD: u16 = 0xffff;

/// `OXN_OP_INFO` capability bits in `rsp.v[4]` (and `OXN_OP_START` `rsp.v[6]`).
pub const MOE_CAP_FFN: u32 = 1 << 0;
pub const MOE_CAP_PER_EXPERT_WSLOT: u32 = 1 << 1;
pub const HC_CAP_CHAIN: u32 = 1 << 2;
pub const MOE_CAP_Q6K_8X8: u32 = 1 << 3;
pub const HC_CAP_PRE_GATED: u32 = 1 << 4;
pub const HC_CAP_SWIGLU: u32 = 1 << 5;
pub const CAP_GEMM_NATIVE_QUANT: u32 = 1 << 6;
pub const CAP_BATCH: u32 = 1 << 7;
pub const CAP_GEMM_W8A8: u32 = 1 << 8;
pub const HC_CAP_OUT_ACT: u32 = 1 << 9;
pub const CAP_GEMM_SWIGLU: u32 = 1 << 10;
pub const MOE_CAP_GATHER_ROWS: u32 = 1 << 11;
pub const CAP_ATTN: u32 = 1 << 12;
/// Wave 10B: `ATTN_F_KV_Q8` Q8_0 KV cache dequantization, `head_dim = 256`, and `Bk = 256` HMX tiling.
pub const CAP_ATTN_V2: u32 = 1 << 13;
/// Wave 11B: `OXN_W8A8_F_SWIGLU` fused gate+up HVX Q15 SwiGLU epilogue inside `w8a8_combine_worker`.
pub const CAP_W8A8_SWIGLU: u32 = 1 << 14;
/// Wave 12: `OXN_MOE_W_W4A8` coarse-scale W4A8 INT8xINT8 HMX MoE (`kind = 7`, bit 15).
pub const CAP_W4A8_MOE: u32 = 1 << 15;
pub const CAP_FULL_PASS: u32 = 1 << 16;
pub const CAP_VTCM_FFN: u32 = 1 << 17;
pub const CAP_STREAM: u32 = 1 << 18;
/// Packed dense W4 records on the integer GEMM command, independent of MoE.
pub const CAP_GEMM_W4A8: u32 = 1 << 19;
pub const CAP_W8A8_RELU2: u32 = 1 << 20;
pub const CAP_W8A8_XU8: u32 = 1 << 21;
/// Phase 5G: `OXN_OP_DSA` VTCM-resident FP16 HMX DeepSeek Sparse Attention (bit 22).
pub const CAP_DSA: u32 = 1 << 22;
/// Phase 5F.2: `OXN_OP_VTCM_DRAFT` 100%-VTCM-resident INT8 micro-drafter (bit 23).
pub const CAP_VTCM_DRAFT: u32 = 1 << 23;
/// Independent private FFN pairs can share a single submission.
pub const CAP_MULTI_FFN: u32 = 1 << 24;
/// Tiled streaming `OXN_OP_DSA` past `nkv = 4096` (up to `65535` keys, bit 25).
pub const CAP_DSA_STREAM: u32 = 1 << 25;
/// Exact in-VTCM HVX `E2M1 -> FP16` + FP16 HMX `ReLU^2` MoE op (`OXN_OP_NEMO_MXFP4_MOE = 27`, bit 26).
pub const CAP_NEMO_MXFP4_MOE: u32 = 1 << 26;
/// Strike #12: `OXN_OP_NEMO_GDP` in-VTCM HVX FP32/qf32 Gated Delta Product recurrence (bit 27).
pub const CAP_NEMO_GDP: u32 = 1 << 27;
pub const CAP_CERT_INT: u32 = 1 << 29;
pub const OP_CERT_INT: u32 = 29;
pub const OP_BF16_GEMM: u32 = 32;
pub const OP_FITQ2_MOE: u32 = 31;
pub const CAP_FITQ2_MOE: u32 = 1 << 31;
pub const OP_FITQ2_GEMM: u32 = 30;
pub const CAP_FITQ2_GEMM: u32 = 1 << 30;
pub const CAP_VTCM_DRAFT_INT4: u32 = 1 << 28;
pub const CAPS_ALL: u32 = u32::MAX;

/// `OXN_OP_NEMO_MXFP4_MOE = 27` constants (mirrors `npu/oxn/common/oxn_nemo_mxfp4_check.h`).
pub const NEMO_MOE_MAX_K: u32 = 1024;
pub const NEMO_MOE_MAX_FF: u32 = 4096;
pub const NEMO_MOE_MAX_E: u32 = 512;
pub const NEMO_MOE_MAX_ROUTES: u32 = 65535;
pub const NEMO_MOE_F_X_FP16: u32 = 1 << 0;
pub const NEMO_MOE_F_Y_ACCUM: u32 = 1 << 1;
pub const NEMO_MOE_F_W2_TRANSPOSED: u32 = 1 << 2;
pub const NEMO_MOE_F_KNOWN: u32 = NEMO_MOE_F_X_FP16 | NEMO_MOE_F_Y_ACCUM | NEMO_MOE_F_W2_TRANSPOSED;

#[inline]
pub const fn nemo_mxfp4_matrix_bytes(k: u32, ff: u32) -> u64 {
    (ff as u64) * ((k / 32) as u64) * 17
}

#[inline]
const fn nemo_au2048(v: u32) -> u32 {
    (v + 2047) & !2047
}

#[inline]
pub const fn nemo_mxfp4_vtcm_min(k: u32, ff: u32) -> u64 {
    let nkt = k / 32;
    let nff = ff / 32;
    let pbuf_sz = nemo_au2048((if nkt > nff { nkt } else { nff }) * 32 * 17 + 128) as u64;
    let raw_chunk_sz = nemo_au2048(32 * k * 4) as u64;
    let w1_s = (nkt as u64) * 2048;
    let w2_s = (nff as u64) * 2048;
    let wfp16_sz = nemo_au2048(if w1_s > w2_s { w1_s } else { w2_s } as u32) as u64;
    65536 + 2 * pbuf_sz + 2 * raw_chunk_sz + ((nkt + nff + nkt) as u64) * 2048 + 2 * wfp16_sz
}

/// Per-expert descriptor (`32 B`, little-endian), matching `struct oxn_nemo_mxfp4_desc`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NemoMxfp4Desc {
    pub w1_slot: u32,
    pub w1_off: u32,
    pub w2_slot: u32,
    pub w2_off: u32,
    pub route_off: u32,
    pub m_rows: u32,
    pub reserved: [u32; 2],
}

/// Per-route entry (`16 B`, little-endian), matching `struct oxn_nemo_mxfp4_route`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NemoMxfp4Route {
    pub src_idx: u32,
    pub dst_idx: u32,
    pub weight: f32,
    pub reserved: u32,
}

/// Wire arguments for `OXN_OP_NEMO_MXFP4_MOE = 27`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NemoMxfp4Args {
    pub x_slot: u32,
    pub x_off: u32,
    pub y_slot: u32,
    pub y_off: u32,
    pub d_slot: u32,
    pub d_off: u32,
    pub r_slot: u32,
    pub r_off: u32,
    pub n_x: u32,
    pub n_y: u32,
    pub k: u32,
    pub ff: u32,
    pub e: u32,
    pub flags: u32,
    pub total_r: u32,
}

impl NemoMxfp4Args {
    pub fn try_to_wire_args(&self) -> Result<[u32; 14], String> {
        if self.k == 0 || !self.k.is_multiple_of(32) || self.k > NEMO_MOE_MAX_K {
            return Err(format!("oxn NEMO_MXFP4_MOE: invalid k {}", self.k));
        }
        if (self.flags & NEMO_MOE_F_X_FP16) != 0 && !self.k.is_multiple_of(64) {
            return Err(format!(
                "oxn NEMO_MXFP4_MOE: X_FP16 requires k % 64 == 0, got {}",
                self.k
            ));
        }
        if self.ff == 0 || !self.ff.is_multiple_of(32) || self.ff > NEMO_MOE_MAX_FF {
            return Err(format!("oxn NEMO_MXFP4_MOE: invalid ff {}", self.ff));
        }
        if self.e == 0 || self.e > NEMO_MOE_MAX_E {
            return Err(format!("oxn NEMO_MXFP4_MOE: invalid e {}", self.e));
        }
        if self.n_x == 0 || self.n_x > 0xffff || self.n_y == 0 || self.n_y > 0xffff {
            return Err(format!(
                "oxn NEMO_MXFP4_MOE: invalid n_x={} n_y={}",
                self.n_x, self.n_y
            ));
        }
        if self.total_r == 0 || self.total_r > NEMO_MOE_MAX_ROUTES {
            return Err(format!(
                "oxn NEMO_MXFP4_MOE: invalid total_r {}",
                self.total_r
            ));
        }
        if (self.flags & !NEMO_MOE_F_KNOWN) != 0 {
            return Err(format!(
                "oxn NEMO_MXFP4_MOE: unknown flags 0x{:x}",
                self.flags
            ));
        }
        Ok([
            self.x_slot,
            self.x_off,
            self.y_slot,
            self.y_off,
            self.d_slot,
            self.d_off,
            self.r_slot,
            self.r_off,
            self.n_x | (self.n_y << 16),
            self.k,
            self.ff,
            self.e,
            self.flags,
            self.total_r,
        ])
    }
}

/// `OXN_OP_HC_CHAIN` flags (`HcChainArgs::flags`).
pub const HC_F_YCOL: u32 = 0;
pub const HC_F_PRE_GATED: u32 = 0x01;
pub const HC_F_SWIGLU: u32 = 0x02;
pub const HC_F_OUT_ACT: u32 = 0x04;
pub const HC_F_KNOWN: u32 = HC_F_PRE_GATED | HC_F_SWIGLU | HC_F_OUT_ACT;
pub const HC_MAX_M: u32 = 512;

/// `OXN_OP_BATCH` constants.
pub const BATCH_MAX: u32 = 64;
pub const FULL_PASS_MAX: usize = 256;
pub const BATCH_F_FULL_PASS: u32 = 1;
/// Exactly two W8A8 records. The SwiGLU or RELU2T16 result is private to the pair.
pub const BATCH_F_VTCM_FFN: u32 = 2;
/// Two through 32 private FFN pairs. Mutually exclusive with other batch modes.
pub const BATCH_F_MULTI_FFN: u32 = 4;
pub const BATCH_F_KNOWN: u32 = BATCH_F_MULTI_FFN | BATCH_F_FULL_PASS | BATCH_F_VTCM_FFN;

/// `OXN_OP_ATTN` (Wave 10/10B Hexagon v73 HMX FlashAttention-2) flags & constants
/// (`npu/oxn/common/oxn_proto.h`, `npu/oxn/common/oxn_attn_check.h`).
pub const ATTN_F_CAUSAL: u32 = 0x01;
pub const ATTN_F_GATED: u32 = 0x02;
/// Wave 10B: K and V are stored as contiguous ggml `block_q8_0` rows (`34 B` per 32 elements:
/// `136 B/row` for `D = 128`, `272 B/row` for `D = 256`), dequantized into FP16 HMX tiles in VTCM.
/// When set, `AttnParams::kv_head_stride_elems` specifies the KV-head stride in **bytes**
/// (`>= nkv * attn_kv_q8_row_bytes(head_dim)`, multiple of `128`). Requires [`CAP_ATTN_V2`].
pub const ATTN_F_KV_Q8: u32 = 0x04;
/// Write FP16 output directly in HMX activation tile layout `[align_up(Nq,32)/32][Hq*(D/32)]`
/// with exact `0.0` row padding in `[Nq, T_pad)` for zero-copy `OXN_OP_BATCH` chaining into `out_proj`.
pub const ATTN_F_OUT_HMX_TILES: u32 = 0x08;
/// Use degree-3 minimax polynomial for `exp(x)` on HVX (Wave 10B uses lossless 0.22-ULP deg-3 by default).
pub const ATTN_F_FAST_EXP: u32 = 0x10;
pub const ATTN_F_KNOWN: u32 =
    ATTN_F_CAUSAL | ATTN_F_GATED | ATTN_F_KV_Q8 | ATTN_F_OUT_HMX_TILES | ATTN_F_FAST_EXP;
pub const ATTN_GATE_NONE: u32 = 0xffff_ffff;
pub const ATTN_HEAD_DIM_SUPPORTED: u32 = 128;
pub const ATTN_HEAD_DIM_256: u32 = 256;
pub const ATTN_Q8_BLK_BYTES: u32 = 34;

/// True when `head_dim` is supported by Wave 10B `OXN_OP_ATTN` (`128` or `256`).
#[inline]
pub const fn attn_head_dim_supported(head_dim: u32) -> bool {
    head_dim == ATTN_HEAD_DIM_SUPPORTED || head_dim == ATTN_HEAD_DIM_256
}

/// Bytes per `Q8_0` K/V row for `head_dim` (`136` for `D = 128`, `272` for `D = 256`).
#[inline]
pub const fn attn_kv_q8_row_bytes(head_dim: u32) -> u32 {
    (head_dim / 32) * ATTN_Q8_BLK_BYTES
}

/// 128-byte-aligned head stride in bytes for `ATTN_F_KV_Q8` given `nkv_stride_tok` rows per KV head.
#[inline]
pub const fn attn_kv_q8_head_stride_bytes(nkv_stride_tok: u32, head_dim: u32) -> u32 {
    (nkv_stride_tok * attn_kv_q8_row_bytes(head_dim) + 127) & !127
}

/// Strongly-typed bitflags for [`AttnParams::flags`].
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AttnFlags(pub u32);

impl AttnFlags {
    pub const NONE: Self = Self(0);
    pub const CAUSAL: Self = Self(ATTN_F_CAUSAL);
    pub const GATED: Self = Self(ATTN_F_GATED);
    pub const KV_Q8: Self = Self(ATTN_F_KV_Q8);
    pub const OUT_HMX_TILES: Self = Self(ATTN_F_OUT_HMX_TILES);
    pub const FAST_EXP: Self = Self(ATTN_F_FAST_EXP);

    #[inline]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl std::ops::BitOr for AttnFlags {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl std::ops::BitOrAssign for AttnFlags {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl std::ops::BitAnd for AttnFlags {
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

/// Parameters for `OXN_OP_ATTN = 19` (Hexagon v73 HMX FlashAttention-2).
///
/// ## Tensor Layouts (all DDR byte offsets 128-byte aligned)
/// Let `gqa = hq / hkv` and `d = head_dim` (`128` for Wave 10A/10B, `256` with [`CAP_ATTN_V2`]):
/// - **Q** (`q_slot`, `q_off`): `[hkv, nq, gqa, d]` row-major FP16.
///   Element `(hkv_i, t, g, dim)` (query head `h = hkv_i * gqa + g`, token `t`) is at
///   FP16 index `((hkv_i * nq + t) * gqa + g) * d + dim`.
/// - **Gate** (`q_slot`, `gate_off`, when [`AttnFlags::GATED`] is set; else [`ATTN_GATE_NONE`]):
///   Same `[hkv, nq, gqa, d]` row-major FP16 layout as Q. Fused epilogue computes
///   `O *= sigmoid(gate)` before storing FP16 output.
/// - **K, V** (`kv_slot`, `k_off` / `v_off`):
///   - When [`AttnFlags::KV_Q8`] is **not** set: `[hkv, kv_stride_tok, d]` row-major FP16, where
///     consecutive KV heads are `kv_head_stride_elems` FP16 elements apart
///     (`>= nkv * d`, multiple of 64 so every KV head is 128-byte aligned).
///     Element `(hkv_i, j, dim)` is at FP16 index `hkv_i * kv_head_stride_elems + j * d + dim`.
///   - When [`AttnFlags::KV_Q8`] **is** set (requires [`CAP_ATTN_V2`]): `[hkv, nkv]` rows of ggml
///     `block_q8_0` (`34 B` per 32 elements: `136 B/row` for `d = 128`, `272 B/row` for `d = 256`).
///     `kv_head_stride_elems` carries the KV-head stride in **bytes**
///     (`>= nkv * attn_kv_q8_row_bytes(d)`, multiple of 128).
/// - **O** (`o_slot`, `o_off`):
///   - When [`AttnFlags::OUT_HMX_TILES`] is **not** set: row-major FP16 `[nq, hq, d]`
///     (`((t * hq + h) * d + dim)`).
///   - When [`AttnFlags::OUT_HMX_TILES`] **is** set: HMX FP16 activation tiles
///     `[align_up(nq, 32) / 32][hq * (d / 32)]`, with rows `[nq, align_up(nq, 32))` zero-padded,
///     ready to feed directly into `out_proj` (`OXN_OP_GEMM` or `OXN_OP_GEMM_W8A8` with `W8A8_F_X_TILES`)
///     inside the same `OXN_OP_BATCH`!
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AttnParams {
    pub q_slot: u32,
    pub q_off: u32,
    pub kv_slot: u32,
    pub k_off: u32,
    pub v_off: u32,
    pub o_slot: u32,
    pub o_off: u32,
    pub gate_off: u32,
    pub nq: u32,
    pub nkv: u32,
    pub hq: u32,
    pub hkv: u32,
    pub q_pos0: u32,
    pub kv_head_stride_elems: u32,
    pub scale_f32_bits: u32,
    pub flags: AttnFlags,
    pub head_dim: u32,
}

impl AttnParams {
    /// Set `scale_f32_bits` from an `f32` value (e.g. `1.0 / (head_dim as f32).sqrt()`).
    #[inline]
    pub const fn with_scale(mut self, scale: f32) -> Self {
        self.scale_f32_bits = scale.to_bits();
        self
    }

    /// Validate that all packed wire dimensions fit their exact bitfield widths
    /// (`nq, nkv, q_pos0 <= 65535`, `hq, hkv <= 255`) so packing can never silently truncate.
    #[inline]
    pub fn validate_wire_bounds(&self) -> Result<(), String> {
        if self.nq == 0 || self.nq > 0xffff {
            return Err(format!(
                "oxn ATTN: nq={} out of 1..=65535 wire range",
                self.nq
            ));
        }
        if self.nkv == 0 || self.nkv > 0xffff {
            return Err(format!(
                "oxn ATTN: nkv={} out of 1..=65535 wire range",
                self.nkv
            ));
        }
        if self.q_pos0 > 0xffff {
            return Err(format!(
                "oxn ATTN: q_pos0={} out of 0..=65535 wire range",
                self.q_pos0
            ));
        }
        if self.hq == 0 || self.hq > 0xff {
            return Err(format!(
                "oxn ATTN: hq={} out of 1..=255 wire range",
                self.hq
            ));
        }
        if self.hkv == 0 || self.hkv > 0xff {
            return Err(format!(
                "oxn ATTN: hkv={} out of 1..=255 wire range",
                self.hkv
            ));
        }
        Ok(())
    }

    /// Checked packing into the 14-word wire argument array for `OXN_OP_ATTN = 19`.
    #[inline]
    pub fn try_to_wire_args(&self) -> Result<[u32; 14], String> {
        self.validate_wire_bounds()?;
        Ok([
            self.q_slot,
            self.q_off,
            self.kv_slot,
            self.k_off,
            self.v_off,
            self.o_slot,
            self.o_off,
            self.gate_off,
            self.nq | (self.nkv << 16),
            self.hq | (self.hkv << 8) | (self.q_pos0 << 16),
            self.kv_head_stride_elems,
            self.scale_f32_bits,
            self.flags.0,
            self.head_dim,
        ])
    }

    /// Pack into the 14-word wire argument array for `OXN_OP_ATTN = 19`.
    /// Panics if any packed dimension exceeds its wire bitfield width (`nq/nkv/q_pos0 <= 65535`,
    /// `hq/hkv <= 255`); prefer [`Self::try_to_wire_args`] for runtime error handling.
    #[inline]
    pub const fn to_wire_args(&self) -> [u32; 14] {
        assert!(
            self.nq > 0 && self.nq <= 0xffff,
            "oxn ATTN: nq out of wire range"
        );
        assert!(
            self.nkv > 0 && self.nkv <= 0xffff,
            "oxn ATTN: nkv out of wire range"
        );
        assert!(self.q_pos0 <= 0xffff, "oxn ATTN: q_pos0 out of wire range");
        assert!(
            self.hq > 0 && self.hq <= 0xff,
            "oxn ATTN: hq out of wire range"
        );
        assert!(
            self.hkv > 0 && self.hkv <= 0xff,
            "oxn ATTN: hkv out of wire range"
        );
        [
            self.q_slot,
            self.q_off,
            self.kv_slot,
            self.k_off,
            self.v_off,
            self.o_slot,
            self.o_off,
            self.gate_off,
            self.nq | (self.nkv << 16),
            self.hq | (self.hkv << 8) | (self.q_pos0 << 16),
            self.kv_head_stride_elems,
            self.scale_f32_bits,
            self.flags.0,
            self.head_dim,
        ]
    }

    /// Unpack from the 14-word wire argument array of `OXN_OP_ATTN = 19`.
    #[inline]
    pub const fn from_wire_args(a: &[u32; 14]) -> Self {
        Self {
            q_slot: a[0],
            q_off: a[1],
            kv_slot: a[2],
            k_off: a[3],
            v_off: a[4],
            o_slot: a[5],
            o_off: a[6],
            gate_off: a[7],
            nq: a[8] & 0xffff,
            nkv: a[8] >> 16,
            hq: a[9] & 0xff,
            hkv: (a[9] >> 8) & 0xff,
            q_pos0: a[9] >> 16,
            kv_head_stride_elems: a[10],
            scale_f32_bits: a[11],
            flags: AttnFlags(a[12]),
            head_dim: a[13],
        }
    }
}

/// `OXN_OP_DSA = 25` (Phase 5G VTCM-resident FP16 HMX DeepSeek Sparse Attention) constants
/// (`npu/oxn/common/oxn_proto.h`, `npu/oxn/common/oxn_dsa_check.h`).
pub const DSA_HQ: u32 = 16;
pub const DSA_HKV: u32 = 1;
pub const DSA_D: u32 = 256;
pub const DSA_IH: u32 = 4;
pub const DSA_D_IDX: u32 = 128;
pub const DSA_TOPK: u32 = 2048;
pub const DSA_MAX_N: u32 = 4096;
pub const DSA_STREAM_MAX_N: u32 = 65535;
pub const DSA_STR_CHUNK_BK: u32 = 8;
pub const DSA_STR_CHUNK_K: u32 = 2048;
pub const DSA_STR_MAX_KBLK: u32 = 256;
pub const DSA_STR_MASK_BYTES: u32 = 8192;
pub const DSA_BQ_TOK: u32 = 16;
pub const DSA_R: u32 = 8;
pub const DSA_BK: u32 = 256;
pub const DSA_CK: u32 = 8;
pub const DSA_R_IDX: u32 = 2;
pub const DSA_MAX_TOPK_WORKERS: u32 = 7;
pub const DSA_IDX_SCORE_STRIDE: u64 = DSA_MAX_N as u64 * 6;
pub const DSA_F_CAUSAL: u32 = 0x01;
pub const DSA_F_KNOWN: u32 = DSA_F_CAUSAL;

/// `OXN_OP_VTCM_DRAFT = 26` sub-actions & flags (`npu/oxn/common/oxn_proto.h`).
pub const VDRAFT_SUB_LOAD: u32 = 1;
pub const VDRAFT_SUB_RESET_KV: u32 = 2;
pub const VDRAFT_SUB_REWIND_KV: u32 = 3;
pub const VDRAFT_SUB_STEP: u32 = 4;
pub const VDRAFT_SUB_CRC: u32 = 5;
pub const VDRAFT_F_CHECK_CRC: u32 = 0x01;

/// `OXN_OP_NEMO_GDP = 28` (Strike #12 in-VTCM HVX FP32/qf32 Gated Delta Product recurrence).
pub const NEMO_GDP_F_OUT_THD: u32 = 0x01;
pub const NEMO_GDP_F_PRE_NORM: u32 = 0x02;
pub const NEMO_GDP_F_KNOWN: u32 = NEMO_GDP_F_OUT_THD | NEMO_GDP_F_PRE_NORM;
pub const NEMO_GDP_MAX_T: u32 = 4096;
pub const NEMO_GDP_MAX_H: u32 = 64;
pub const NEMO_GDP_MAX_DK: u32 = 256;
pub const NEMO_GDP_MAX_DV: u32 = 128;
pub const NEMO_GDP_MAX_STATE_BYTES: u64 = 2 * 1024 * 1024;

/// Parameters for `OXN_OP_NEMO_GDP = 28`.
/// All DDR offsets must be 128-byte aligned; `alpha` and `beta` slot bounds are rounded up to 128 B.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NemoGdpParams {
    pub mixed_slot: u32,
    pub mixed_off: u32,
    pub ab_slot: u32,
    pub alpha_off: u32,
    pub beta_off: u32,
    pub state_in_slot: u32,
    pub state_in_off: u32,
    pub state_out_slot: u32,
    pub state_out_off: u32,
    pub out_slot: u32,
    pub out_off: u32,
    pub t: u32,
    pub h: u32,
    pub dk: u32,
    pub dv: u32,
    pub flags: u32,
}

impl NemoGdpParams {
    /// Checked packing into the 14-word wire argument array for `OXN_OP_NEMO_GDP = 28`.
    #[inline]
    pub fn try_to_wire_args(&self) -> Result<[u32; 14], String> {
        if self.t == 0 || self.t > NEMO_GDP_MAX_T {
            return Err(format!("NEMO_GDP_ARGS: invalid t {}", self.t));
        }
        if self.h == 0 || self.h > NEMO_GDP_MAX_H {
            return Err(format!("NEMO_GDP_ARGS: invalid h {}", self.h));
        }
        if self.dk == 0 || !self.dk.is_multiple_of(32) || self.dk > NEMO_GDP_MAX_DK {
            return Err(format!("NEMO_GDP_ARGS: invalid dk {}", self.dk));
        }
        if self.dv == 0 || !self.dv.is_multiple_of(32) || self.dv > NEMO_GDP_MAX_DV {
            return Err(format!("NEMO_GDP_ARGS: invalid dv {}", self.dv));
        }
        if (self.flags & !NEMO_GDP_F_KNOWN) != 0 {
            return Err(format!("NEMO_GDP_ARGS: invalid flags {:#x}", self.flags));
        }
        Ok([
            self.mixed_slot,
            self.mixed_off,
            self.ab_slot,
            self.alpha_off,
            self.beta_off,
            self.state_in_slot,
            self.state_in_off,
            self.state_out_slot,
            self.state_out_off,
            self.out_slot,
            self.out_off,
            (self.t & 0xffff) | (self.h << 16),
            (self.dk & 0xffff) | (self.dv << 16),
            self.flags,
        ])
    }

    /// Unpack from the 14-word wire argument array of `OXN_OP_NEMO_GDP = 28`.
    #[inline]
    pub const fn from_wire_args(a: &[u32; 14]) -> Self {
        Self {
            mixed_slot: a[0],
            mixed_off: a[1],
            ab_slot: a[2],
            alpha_off: a[3],
            beta_off: a[4],
            state_in_slot: a[5],
            state_in_off: a[6],
            state_out_slot: a[7],
            state_out_off: a[8],
            out_slot: a[9],
            out_off: a[10],
            t: a[11] & 0xffff,
            h: a[11] >> 16,
            dk: a[12] & 0xffff,
            dv: a[12] >> 16,
            flags: a[13],
        }
    }
}

/// Telemetry returned by `OXN_OP_NEMO_GDP = 28`.
#[derive(Clone, Copy, Debug, Default)]
pub struct NemoGdpStats {
    pub wall_s: f64,
    pub dsp_us: u32,
    pub pcycles: u64,
    pub wait_pcycles: u64,
    pub compute_pcycles: u64,
    pub chunk_t: u32,
    pub nchunks: u32,
    pub nw: u32,
    pub vtcm_used: u32,
}

/// VTCM bytes required for a minimum single-token `OXN_OP_NEMO_GDP` invocation.
#[inline]
pub const fn nemo_gdp_vtcm_min_bytes(h: u32, dk: u32, dv: u32) -> u64 {
    const fn a128(n: u64) -> u64 {
        (n + 127) & !127
    }
    let state = a128(h as u64 * dk as u64 * dv as u64 * 4);
    let scratch = 7 * a128(16 * dk as u64 * 4 + 28 * dv as u64 * 4);
    let mixed = a128(h as u64 * (4 * dk as u64 + 3 * dv as u64) * 4);
    let alpha = a128(h as u64 * 4 + 128);
    let beta = a128(3 * h as u64 * 4 + 128);
    let out = a128(h as u64 * dv as u64 * 4);
    state + scratch + mixed + alpha + beta + out
}

/// Response from `OXN_VDRAFT_LOAD`.
#[derive(Clone, Copy, Debug, Default)]
pub struct VtcmDraftLoadStats {
    pub crc: u32,
    pub payload_bytes: u32,
    pub vtcm_min_bytes: u32,
    pub dsp_us: u32,
    pub wall_s: f64,
    pub pcycles: u32,
    pub magic: u32,
}

/// Response from `OXN_VDRAFT_RESET_KV` or `OXN_VDRAFT_REWIND_KV`.
#[derive(Clone, Copy, Debug, Default)]
pub struct VtcmDraftKvStats {
    pub crc: u32,
    pub kv_pos: u32,
    pub dsp_us: u32,
    pub wall_s: f64,
    pub magic: u32,
}

/// Response from `OXN_VDRAFT_CRC`.
#[derive(Clone, Copy, Debug, Default)]
pub struct VtcmDraftCrcStats {
    pub live_crc: u32,
    pub expected_crc: u32,
    pub ok: bool,
    pub kv_pos: u32,
    pub dsp_us: u32,
    pub wall_s: f64,
    pub magic: u32,
}

/// Response from `OXN_VDRAFT_STEP`.
#[derive(Clone, Copy, Debug, Default)]
pub struct VtcmDraftStepStats {
    pub steps: u32,
    pub tokens: [u32; 4],
    pub logits: [f32; 4],
    pub kv_pos: u32,
    pub dsp_us: u32,
    pub wall_s: f64,
    pub crc: u32,
    pub magic: u32,
}

/// VTCM bytes required by `OXN_OP_DSA` for `n_kblk = ceil((q_pos0 + nq) / 256)` and `need_idx`.
/// Mirrors `oxn_dsa_vtcm_bytes` in `npu/oxn/common/oxn_dsa_check.h` byte-for-byte.
/// At `nkv = 4096` (`n_kblk = 16, need_idx = true`): `8,331,264` B (`7.945 MiB <= 8.00 MiB`).
#[inline]
pub const fn dsa_vtcm_bytes(n_kblk: u32, need_idx: bool) -> u64 {
    let hdr = 4096u64;
    let q_raw_sz = DSA_R as u64 * (DSA_D / 32) as u64 * 2048;
    let q_tile_sz = DSA_R as u64 * (DSA_D / 32) as u64 * 2048;
    let sp_sz = DSA_R as u64 * DSA_CK as u64 * 2048;
    let pv_sz = DSA_R as u64 * (DSA_D / 32) as u64 * 2048;
    let o_acc_sz = DSA_R as u64 * (DSA_D / 32) as u64 * 4096;
    let ml_sz = 12288u64;
    let m_hf_sz = DSA_R as u64 * 16 * 128;
    let o_out_sz = DSA_BQ_TOK as u64 * DSA_HQ as u64 * DSA_D as u64 * 2;
    let mask_sz = DSA_BQ_TOK as u64 * DSA_MAX_N as u64;
    let kv_wt_blk = DSA_CK as u64 * (DSA_D / 32) as u64 * 2048;
    let idxk_wt_blk = DSA_CK as u64 * (DSA_D_IDX / 32) as u64 * 2048;
    let idx_q_raw_sz = DSA_BQ_TOK as u64 * DSA_IH as u64 * DSA_D_IDX as u64 * 2;
    let idx_q_tl_sz = DSA_R_IDX as u64 * (DSA_D_IDX / 32) as u64 * 2048;
    let idx_s_sz = n_kblk as u64 * DSA_R_IDX as u64 * DSA_CK as u64 * 2048;
    let idx_scr_sz = DSA_MAX_TOPK_WORKERS as u64 * DSA_IDX_SCORE_STRIDE;

    let mut total = hdr
        + 2 * q_raw_sz
        + q_tile_sz
        + 2 * sp_sz
        + 2 * pv_sz
        + 2 * o_acc_sz
        + ml_sz
        + m_hf_sz
        + 2 * o_out_sz
        + mask_sz
        + 2 * n_kblk as u64 * kv_wt_blk;
    if need_idx {
        total += 2 * idx_q_raw_sz
            + 2 * idx_q_tl_sz
            + 2 * idx_s_sz
            + idx_scr_sz
            + n_kblk as u64 * idxk_wt_blk;
    }
    total
}

/// Fixed VTCM bytes required by tiled streaming `OXN_OP_DSA` for `nkv_eff > 4096` (up to `65535`).
/// Mirrors `oxn_dsa_stream_vtcm_bytes` in `npu/oxn/common/oxn_dsa_check.h` byte-for-byte:
/// `8,228,864` B (`7.848 MiB <= 8.00 MiB`).
#[inline]
pub const fn dsa_stream_vtcm_bytes() -> u64 {
    let hdr = 4096u64;
    let q_raw_sz = DSA_R as u64 * (DSA_D / 32) as u64 * 2048;
    let q_tile_sz = DSA_R as u64 * (DSA_D / 32) as u64 * 2048;
    let sp_sz = DSA_R as u64 * DSA_CK as u64 * 2048;
    let pv_sz = DSA_R as u64 * (DSA_D / 32) as u64 * 2048;
    let o_acc_sz = DSA_R as u64 * (DSA_D / 32) as u64 * 4096;
    let ml_sz = 12288u64;
    let m_hf_sz = DSA_R as u64 * 16 * 128;
    let o_out_sz = DSA_BQ_TOK as u64 * DSA_HQ as u64 * DSA_D as u64 * 2;
    let idx_q_raw_sz = DSA_BQ_TOK as u64 * DSA_IH as u64 * DSA_D_IDX as u64 * 2;
    let idx_q_tl_sz = DSA_R_IDX as u64 * (DSA_D_IDX / 32) as u64 * 2048;
    let mask_bits_sz = DSA_BQ_TOK as u64 * DSA_STR_MASK_BYTES as u64;
    let blk_st_sz = DSA_BQ_TOK as u64 * DSA_STR_MAX_KBLK as u64;
    let union_sz = 6u64 * 1024 * 1024;
    hdr + 2 * q_raw_sz
        + q_tile_sz
        + 2 * sp_sz
        + 2 * pv_sz
        + 2 * o_acc_sz
        + ml_sz
        + m_hf_sz
        + 2 * o_out_sz
        + 2 * idx_q_raw_sz
        + 2 * idx_q_tl_sz
        + mask_bits_sz
        + blk_st_sz
        + union_sz
}

/// Strongly-typed bitflags for [`DsaParams::flags`].
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DsaFlags(pub u32);

impl DsaFlags {
    pub const NONE: Self = Self(0);
    pub const CAUSAL: Self = Self(DSA_F_CAUSAL);

    #[inline]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// Parameters for `OXN_OP_DSA = 25` (VTCM-resident FP16 HMX DeepSeek Sparse Attention).
///
/// Fixed geometry: `Hq = 16`, `Hkv = 1`, `D = 256`, `ih = 4`, `d_idx = 128`, `top_k = 2048`,
/// `nkv <= 4096` (resident) or `nkv <= 65535` (tiled streaming with `CAP_DSA_STREAM`),
/// `scale = 1 / sqrt(256) = 1/16`, indexer scale = `1 / sqrt(512)`.
/// All DDR byte offsets must be 128-byte aligned:
/// - **Q** (`q_slot`, `q_off`): row-major FP16 `[nq, 16, 256]`
/// - **K** (`kv_slot`, `k_off`): row-major FP16 `[nkv, 256]`
/// - **V** (`kv_slot`, `v_off`): row-major FP16 `[nkv, 256]`
/// - **idx_K** (`kv_slot`, `idxk_off`): row-major FP16 `[nkv, 128]`
/// - **idx_Q** (`idx_slot`, `idxq_off`): row-major FP16 `[nq, 4, 128]`
/// - **proj** (`idx_slot`, `proj_off`): row-major F32 `[nq, 4]` (padded to a 128-byte DMA line)
/// - **O** (`o_slot`, `o_off`): row-major FP16 `[nq, 16, 256]` (must not overlap any input)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DsaParams {
    pub q_slot: u32,
    pub q_off: u32,
    pub kv_slot: u32,
    pub k_off: u32,
    pub v_off: u32,
    pub idxk_off: u32,
    pub idx_slot: u32,
    pub idxq_off: u32,
    pub proj_off: u32,
    pub o_slot: u32,
    pub o_off: u32,
    pub nq: u32,
    pub nkv: u32,
    pub q_pos0: u32,
    pub top_k: u32,
    pub flags: DsaFlags,
}

impl DsaParams {
    /// Validate that packed wire fields fit their exact bitfield widths and contract bounds.
    #[inline]
    pub fn validate_wire_bounds(&self) -> Result<(), String> {
        if self.nq == 0 || self.nq > DSA_MAX_N {
            return Err(format!(
                "oxn DSA: nq={} out of 1..={DSA_MAX_N} wire range",
                self.nq
            ));
        }
        if self.nkv == 0 || self.nkv > DSA_STREAM_MAX_N {
            return Err(format!(
                "oxn DSA: nkv={} out of 1..={DSA_STREAM_MAX_N} wire range",
                self.nkv
            ));
        }
        if self.q_pos0 > 0xffff {
            return Err(format!(
                "oxn DSA: q_pos0={} out of 0..=65535 wire range",
                self.q_pos0
            ));
        }
        if (self.q_pos0 as u64) + (self.nq as u64) > self.nkv as u64 {
            return Err(format!(
                "oxn DSA: q_pos0({}) + nq({}) > nkv({})",
                self.q_pos0, self.nq, self.nkv
            ));
        }
        if self.top_k != DSA_TOPK {
            return Err(format!(
                "oxn DSA: top_k={} unsupported (expected {DSA_TOPK})",
                self.top_k
            ));
        }
        if (self.flags.0 & !DSA_F_KNOWN) != 0 || (self.flags.0 & DSA_F_CAUSAL) == 0 {
            return Err(format!(
                "oxn DSA: invalid flags 0x{:x} (require DSA_F_CAUSAL only)",
                self.flags.0
            ));
        }
        Ok(())
    }

    /// Checked packing into the 14-word wire argument array for `OXN_OP_DSA = 25`.
    #[inline]
    pub fn try_to_wire_args(&self) -> Result<[u32; 14], String> {
        self.validate_wire_bounds()?;
        Ok([
            self.q_slot,
            self.q_off,
            self.kv_slot,
            self.k_off,
            self.v_off,
            self.idxk_off,
            self.idx_slot,
            self.idxq_off,
            self.proj_off,
            self.o_slot,
            self.o_off,
            self.nq | (self.nkv << 16),
            self.q_pos0 | (self.top_k << 16),
            self.flags.0,
        ])
    }

    /// Pack into the 14-word wire argument array for `OXN_OP_DSA = 25`.
    /// Prefer [`Self::try_to_wire_args`] for runtime error handling.
    #[inline]
    pub const fn to_wire_args(&self) -> [u32; 14] {
        assert!(
            self.nq > 0 && self.nq <= DSA_MAX_N,
            "oxn DSA: nq out of range"
        );
        assert!(
            self.nkv > 0 && self.nkv <= DSA_STREAM_MAX_N,
            "oxn DSA: nkv out of range"
        );
        assert!(self.q_pos0 <= 0xffff, "oxn DSA: q_pos0 out of range");
        assert!(
            self.q_pos0 as u64 + self.nq as u64 <= self.nkv as u64,
            "oxn DSA: q_pos0 + nq > nkv"
        );
        assert!(self.top_k == DSA_TOPK, "oxn DSA: top_k must equal 2048");
        assert!(
            (self.flags.0 & !DSA_F_KNOWN) == 0 && (self.flags.0 & DSA_F_CAUSAL) != 0,
            "oxn DSA: flags must be DSA_F_CAUSAL"
        );
        [
            self.q_slot,
            self.q_off,
            self.kv_slot,
            self.k_off,
            self.v_off,
            self.idxk_off,
            self.idx_slot,
            self.idxq_off,
            self.proj_off,
            self.o_slot,
            self.o_off,
            self.nq | (self.nkv << 16),
            self.q_pos0 | (self.top_k << 16),
            self.flags.0,
        ]
    }

    /// Unpack from the 14-word wire argument array of `OXN_OP_DSA = 25`.
    #[inline]
    pub const fn from_wire_args(a: &[u32; 14]) -> Self {
        Self {
            q_slot: a[0],
            q_off: a[1],
            kv_slot: a[2],
            k_off: a[3],
            v_off: a[4],
            idxk_off: a[5],
            idx_slot: a[6],
            idxq_off: a[7],
            proj_off: a[8],
            o_slot: a[9],
            o_off: a[10],
            nq: a[11] & 0xffff,
            nkv: a[11] >> 16,
            q_pos0: a[12] & 0xffff,
            top_k: a[12] >> 16,
            flags: DsaFlags(a[13]),
        }
    }
}

/// `OXN_OP_GEMM_W8A8` flags & constants (`npu/oxn/common/oxn_w8a8.h`).
pub const W8A8_F_YCOL: u32 = 0x01;
pub const W8A8_F_FWHT64: u32 = 0x02;
pub const W8A8_F_2PASS: u32 = 0x04;
pub const W8A8_F_X_TILES: u32 = 0x08;
/// Wave 11B: fused gate+up HVX Q15 SwiGLU epilogue (interleaved `[g_j, u_j]` -> half-width `Y[T, O/2]`).
pub const W8A8_F_SWIGLU: u32 = 0x10;
/// Packed pairs of 128-byte vectors with q+8 nibbles and unchanged metadata.
pub const W8A8_F_W4: u32 = 0x20;
/// Apply register-only `squared_relu` epilogue after the final readout (2-pass or 3-pass).
pub const W8A8_F_RELU2T16: u32 = 0x40;
/// Unsigned zero-point-zero tiled activations (3-pass `K_blk <= 256`; 2-pass `K_blk <= 1024` with safe shift).
pub const W8A8_F_X_NONNEG: u32 = 0x80;
pub const W8A8_F_WEIGHT_OUTER: u32 = 0x100;
pub const W8A8_F_KNOWN: u32 = 0x1ff;
#[allow(dead_code)]
const W8A8_LUT_PAD: usize = 63488;
pub const W8A8_AUX_OFF: usize = 13;
pub const W8A8_LUT_BYTES: usize = 65536;

/// Little-endian FP16 table matching NemoChonk's tanh soft clamp in
/// mxfp4::squared_relu. Signed-negative inputs select entry zero on HVX.
pub fn w8a8_relu2t16_lut() -> Vec<u8> {
    squared_lut(|x| 16.0 * (x / 16.0).tanh())
}

/// Hard-clamp variant for models using min(max(x, 0), 16) squared.
pub fn w8a8_clamp16_squared_lut() -> Vec<u8> {
    squared_lut(|x| x.min(16.0))
}

fn squared_lut(clamp: impl Fn(f32) -> f32) -> Vec<u8> {
    let mut table = vec![0; W8A8_LUT_BYTES];
    // Leave positive NaNs zero, including signalling payloads.
    for i in 0..=0x7c00u16 {
        let u = clamp(tiles::half_to_f32(i));
        let off = usize::from(i) * 2;
        table[off..off + 2].copy_from_slice(&tiles::f32_to_half(u * u).to_le_bytes());
    }
    table
}

pub const fn w4a8_kblk_col_bytes(group: u32) -> usize {
    group as usize * 16 + W8A8_META_BYTES
}
pub const W8A8_WT_TILE_BYTES: usize = 1024;
pub const W8A8_META_BYTES: usize = 256;
pub const W8A8_MAX_K_BLK: u32 = 2048;

/// Bytes of one W8A8 weight record (32 output cols x `k_blk` K elements + 128 B scales + 128 B bias).
#[inline]
pub const fn w8a8_kblk_col_bytes(k_blk: u32) -> usize {
    (k_blk as usize / 32) * W8A8_WT_TILE_BYTES + W8A8_META_BYTES
}

/// Total bytes of one `[o, k]` matrix in W8A8 weight layout (`[K/k_blk][O/32]` records).
#[inline]
pub const fn w8a8_weight_bytes(o: u32, k: u32, k_blk: u32) -> usize {
    (k as usize / k_blk as usize) * (o as usize / 32) * w8a8_kblk_col_bytes(k_blk)
}

/// Automatic 2-pass arithmetic right shift for a given `k_blk`.
#[inline]
pub const fn w8a8_auto_shift(k_blk: u32) -> u32 {
    if k_blk <= 512 {
        3
    } else if k_blk <= 1024 {
        4
    } else {
        5
    }
}

/// Effective 2-pass arithmetic right shift matching `oxn_w8a8_eff_shift`.
#[inline]
pub const fn w8a8_eff_shift(k_blk: u32, flags: u32, sh1: u32) -> u32 {
    if sh1 != 0 {
        return sh1 - 1;
    }
    let sh = w8a8_auto_shift(k_blk);
    if (flags & (W8A8_F_X_NONNEG | W8A8_F_2PASS)) == (W8A8_F_X_NONNEG | W8A8_F_2PASS) {
        sh + 1
    } else {
        sh
    }
}

/// Minimum VTCM bytes required by `OXN_OP_GEMM_W8A8` (`oxn_w8a8_vtcm_min` in `oxn_w8a8.h`).
#[inline]
pub const fn w8a8_vtcm_min(k: u32, k_blk: u32, flags: u32) -> usize {
    const fn au2048(v: usize) -> usize {
        (v + 2047) & !2047
    }
    let nkt = (k / 32) as usize;
    let nkb = (k / k_blk) as usize;
    let rec = w8a8_kblk_col_bytes(k_blk);
    let n_passes = if (flags & W8A8_F_2PASS) != 0 { 2 } else { 3 };
    let c_min = if (flags & W8A8_F_SWIGLU) != 0 { 2 } else { 1 };
    let nonneg = (flags & W8A8_F_X_NONNEG) != 0;
    let fixed = (if nonneg { 2048 } else { 0 }) + au2048(nkt * 2048) + au2048(nkb * 64 * 4);
    let bias_buf = if nonneg {
        0
    } else {
        au2048(c_min * n_passes * 256)
    };
    let ov_prep = 2 * au2048(64 * k_blk as usize * 2) + au2048(64 * k_blk as usize * 4);
    let ov_gemm = 2 * au2048(c_min * rec)
        + 2 * bias_buf
        + 2 * au2048(c_min * 128)
        + 2 * au2048(n_passes * c_min * 2048)
        + au2048(c_min * 64 * 32 * 4)
        + 2 * au2048(2 * 2048);
    fixed + if ov_prep > ov_gemm { ov_prep } else { ov_gemm }
}

/// Maximum mapped buffer slots per FastRPC session (`OXN_MAX_SLOTS`).
pub const MAX_SLOTS: usize = 32;

/// ABI zero indicates legacy INFO. Unavailable properties are zero.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct OxnCapInfo {
    pub abi_version: u32,
    pub struct_bytes: u32,
    pub cap_words: [u32; 4],
    pub vtcm_bytes: u32,
    pub hvx_units: u32,
    pub hmx_present: u32,
    pub max_slots: u32,
    pub reserved_cmd_slots: u32,
    pub dma_stride_limit: u32,
    pub va_window_mib: u32,
    pub reserved: [u32; 3],
}
const _: () = assert!(std::mem::size_of::<OxnCapInfo>() == 64);
pub const CAP2_POWER_PROFILE: u32 = 1;
pub const CAP2_RING_DOORBELL: u32 = 2;
pub const CAP2_CAP_INFO: u32 = 4;
pub const CAP2_MOE_YCOL: u32 = 8;
pub const CAP2_RMS_QUANT: u32 = 16;
pub const CAP2_MOE_W4A8_GROUPED: u32 = 32;

#[repr(u32)]
#[derive(Debug, Clone, Copy)]
pub enum PowerProfile {
    DecodeQuiet = 0,
    PrefillBurst = 1,
}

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

/// Bytes for 32 output rows across `k` columns (`k % 256 == 0` for k-quants/LUT4, `k % 64 == 0` for W4A8).
#[inline]
pub const fn moe_strip32_bytes(kind: u32, k: u32) -> u32 {
    if kind == MOE_KIND_W4A8_GROUPED {
        return (k / 32) * 512 + (k / moe_w4_group(k)) * 128 + 256;
    }
    if kind == MOE_KIND_W4A8 {
        return (k / 32) * 512 + 256;
    }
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

#[test]
fn w4a8_vtcm_matches_c_overlay_planner() {
    // Values from oxn_moe_ffn_vtcm_need_w4a8_ex(..., overlay_rg=1).
    // Cover both sides of the overlay, padded rows and double buffering.
    for (k, ff, rows, gu, dn, double, coarse, grouped) in [
        (2048, 512, 1, 4, 4, false, 1_157_120, 1_222_656),
        (2048, 512, 3, 8, 16, true, 3_065_856, 3_196_928),
        (512, 2048, 1, 4, 4, false, 1_286_144, 1_351_680),
        (2560, 640, 8, 8, 16, true, 5_838_848, 6_002_688),
    ] {
        for (kind, expected) in [(MOE_KIND_W4A8, coarse), (MOE_KIND_W4A8_GROUPED, grouped)] {
            assert_eq!(
                moe_ffn_vtcm_need_ex(k, ff, kind, kind, rows, gu, dn, 0, double),
                expected
            );
        }
    }
}

/// VTCM bytes for coarse W4A8 with the raw input and gate buffers overlaid,
/// matching `oxn_moe_ffn_vtcm_need_w4a8` in `oxn_moe_check.h`.
#[inline]
pub const fn moe_ffn_vtcm_need_w4a8(
    k: u32,
    ff: u32,
    r_cap: u32,
    c_gu: u32,
    c_dn: u32,
    dbl_abuf: bool,
) -> u64 {
    w4a8_vtcm(MOE_KIND_W4A8, k, ff, r_cap, c_gu, c_dn, dbl_abuf)
}

const fn w4a8_vtcm(
    kind: u32,
    k: u32,
    ff: u32,
    r_cap: u32,
    c_gu: u32,
    c_dn: u32,
    dbl_abuf: bool,
) -> u64 {
    const fn au2048(v: u64) -> u64 {
        (v + 2047) & !2047
    }
    let r = r_cap as u64;
    let r64_cap = r.div_ceil(2);
    let nkt_k = (k / 32) as u64;
    let nkt_ff = (ff / 32) as u64;
    let cg = c_gu as u64;
    let cd = c_dn as u64;
    let c_max = if cd > cg { cd } else { cg };
    let gu_strip = moe_strip32_bytes(kind, k) as u64;
    let dn_strip = moe_strip32_bytes(kind, ff) as u64;
    let act_ub = au2048(r64_cap * nkt_k * 2048);
    // Match oxn_moe_ffn_vtcm_need_w4a8_ex with overlay_rg=1. FP16
    // input rows get 128 bytes of padding at a 4 KiB bank boundary.
    let row = 2 * k as u64;
    let raw_row = if row.is_multiple_of(4096) {
        row + 128
    } else {
        row
    };
    let raw_sz = au2048(r * 32 * raw_row);
    let gbuf_sz = au2048(r64_cap * (nkt_ff * 4096 + 2048));
    let rg_sz = if raw_sz > gbuf_sz { raw_sz } else { gbuf_sz };
    let mid_ub = au2048(r64_cap * nkt_ff * 2048);
    let s_gu = cg * gu_strip;
    let s_dn = cd * dn_strip;
    let s_blk_sz = au2048((if s_gu > s_dn { s_gu } else { s_dn }) + 128);
    let w_gu = cg * nkt_k * 1024;
    let w_dn = cd * nkt_ff * 1024;
    let w_blk_sz = au2048(if w_gu > w_dn { w_gu } else { w_dn });
    let sc_sz = au2048(c_max * 128);
    let bias2_sz = au2048(c_max * 512);
    let out_slot = au2048(2 * r64_cap * c_max * 2048);
    let o_blk_sz = au2048(r * c_max * 2048);
    let n_act = if dbl_abuf { 2 } else { 1 };
    8192 + n_act * act_ub
        + rg_sz
        + mid_ub
        + 2 * s_blk_sz
        + 2 * w_blk_sz
        + 3 * sc_sz
        + 2 * bias2_sz
        + 2 * out_slot
        + 2 * o_blk_sz
}

/// Exact VTCM bytes needed by `oxn_moe_ffn_run` (`oxn_moe_ffn_vtcm_need_ex` in `oxn_moe_check.h`).
/// Reflects Wave 11A `ubuf`/`obuf[0..1]` overlay and optional `abuf[2]` in `MOE_F_GATHER_ROWS` mode.
#[inline]
#[allow(clippy::too_many_arguments)]
pub const fn moe_ffn_vtcm_need_ex(
    k: u32,
    ff: u32,
    gate_kind: u32,
    down_kind: u32,
    r_cap: u32,
    c_gu: u32,
    c_dn: u32,
    flags: u32,
    dbl_abuf: bool,
) -> u64 {
    if moe_is_w4a8(gate_kind) || moe_is_w4a8(down_kind) {
        return w4a8_vtcm(gate_kind, k, ff, r_cap, c_gu, c_dn, dbl_abuf);
    }
    const fn au2048(v: u64) -> u64 {
        (v + 2047) & !2047
    }
    let nkt_k = (k / 32) as u64;
    let nkt_ff = (ff / 32) as u64;
    let gu_strip = moe_strip32_bytes(gate_kind, k) as u64;
    let dn_strip = moe_strip32_bytes(down_kind, ff) as u64;
    let r = r_cap as u64;
    let cg = c_gu as u64;
    let cd = c_dn as u64;
    let a_blk_sz = au2048(r * nkt_k * 2048);
    let gu_act_sz = au2048(r * nkt_ff * 2048);
    let s_gu = cg * gu_strip;
    let s_dn = cd * dn_strip;
    let s_blk_sz = au2048((if s_gu > s_dn { s_gu } else { s_dn }) + 128);
    let w_gu = cg * nkt_k * 2048;
    let w_dn = cd * nkt_ff * 2048;
    let w_blk_sz = au2048(if w_gu > w_dn { w_gu } else { w_dn });
    let c_max = if cd > cg { cd } else { cg };
    let o_blk_sz = au2048(r * c_max * 2048);
    let uo_blk_sz = if 2 * o_blk_sz > gu_act_sz {
        2 * o_blk_sz
    } else {
        gu_act_sz
    };
    let act_bytes = if (flags & MOE_F_GATHER_ROWS) != 0 {
        (if dbl_abuf { 3 } else { 2 }) * a_blk_sz
    } else if dbl_abuf {
        2 * a_blk_sz
    } else {
        a_blk_sz
    };
    8192 + act_bytes + gu_act_sz + uo_blk_sz + 2 * s_blk_sz + 2 * w_blk_sz
}

/// Exact VTCM bytes needed by `oxn_moe_ffn_run` (`oxn_moe_ffn_vtcm_need` in `oxn_moe_check.h`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub const fn moe_ffn_vtcm_need(
    k: u32,
    ff: u32,
    gate_kind: u32,
    down_kind: u32,
    r_cap: u32,
    c_gu: u32,
    flags: u32,
    dbl_abuf: bool,
) -> u64 {
    let nkt_k = k / 32;
    let c_dn: u32 = if k >= 512 && ff <= 512 && nkt_k >= 16 {
        16
    } else if nkt_k < 4 {
        nkt_k
    } else {
        4
    };
    moe_ffn_vtcm_need_ex(
        k, ff, gate_kind, down_kind, r_cap, c_gu, c_dn, flags, dbl_abuf,
    )
}

/// Minimum VTCM bytes (`R_cap = 1`, `C_gu = min(FF/32, 4)`) required by `oxn_moe_ffn_check`.
#[inline]
pub const fn moe_ffn_vtcm_min(k: u32, ff: u32, gate_kind: u32, down_kind: u32, flags: u32) -> u64 {
    let nkt_ff = ff / 32;
    let nkt_k = k / 32;
    let c_min = if nkt_ff < 4 { nkt_ff } else { 4 };
    if moe_is_w4a8(gate_kind) || moe_is_w4a8(down_kind) {
        let c_dn_min = if nkt_k < 4 { nkt_k } else { 4 };
        return w4a8_vtcm(gate_kind, k, ff, 1, c_min, c_dn_min, false);
    }
    moe_ffn_vtcm_need(k, ff, gate_kind, down_kind, 1, c_min, flags, false)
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

#[derive(Clone, Copy, Debug, Default)]
pub struct GemmW8a8Args {
    pub x_slot: u32,
    pub x_off: u32,
    pub w_slot: u32,
    pub w_off: u32,
    pub y_slot: u32,
    pub y_off: u32,
    pub t: u32,
    pub k: u32,
    pub o: u32,
    pub k_blk: u32,
    pub flags: u32,
    /// `0` = auto shift for 2-pass; `1..=9` = explicit shift `(shift_plus_1 - 1) in 0..=8`.
    pub shift_plus_1: u32,
    /// `0` = use all acquired VTCM.
    pub vtcm_cap: u32,
}

/// Wire-format command descriptor (`struct oxn_cmd`, 64 bytes) placed in mapped `rpcmem`
/// for `OXN_OP_BATCH`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BatchCmd {
    pub op: u32,
    pub ver: u32,
    pub a: [u32; 14],
}
const _: () = assert!(std::mem::size_of::<BatchCmd>() == 64);

/// Mirrors oxn_ffn_edge_bytes. Per-op span and shape checks still apply.
fn ffn_edge_bytes(cmds: &[BatchCmd], vtcm: u32) -> Option<usize> {
    let [gate, down] = cmds else { return None };
    let (g, d) = (&gate.a, &down.a);
    let activations = W8A8_F_SWIGLU | W8A8_F_RELU2T16;
    if gate.op == OP_RMS_QUANT {
        if !(64..=512).contains(&g[6])
            || !g[6].is_multiple_of(64)
            || !(64..=8192).contains(&g[7])
            || !g[7].is_power_of_two()
        {
            return None;
        }
        let bytes = 2 * g[6] * g[7];
        return (g[0] < MAX_SLOTS as u32
            && g[2] < MAX_SLOTS as u32
            && down.op == OP_GEMM_W8A8
            && g[0..2] == g[4..6]
            && g[4..8] == [d[0], d[1], d[6], d[7]]
            && (g[1] | g[3]) & 127 == 0
            && g[8] <= 1
            && g[9..].iter().all(|&v| v == 0)
            && d[12] == 0
            && d[10] & (activations | W8A8_F_X_TILES | W8A8_F_X_NONNEG) == W8A8_F_X_TILES
            && bytes <= 2 << 20
            && bytes + (2 << 20) <= vtcm)
            .then_some(bytes as usize);
    }
    let (factor, lut) = match g[10] & (activations | W8A8_F_YCOL) {
        W8A8_F_SWIGLU if d[10] & W8A8_F_X_NONNEG == 0 => (2, 0),
        W8A8_F_RELU2T16 => (1, 0),
        _ => return None,
    };
    if d[7] > 8192 {
        return None;
    }
    let bytes = 2 * u64::from(g[6]) * u64::from(d[7]);
    (gate.op == OP_GEMM_W8A8
        && down.op == OP_GEMM_W8A8
        && d[10] & (activations | W8A8_F_X_TILES) == W8A8_F_X_TILES
        && g[4..6] == d[0..2]
        && g[6] == d[6]
        && g[7] <= 8192
        && g[8] == factor * d[7]
        && g[12] == 0
        && d[12] == 0
        && (1..=2 << 20).contains(&bytes)
        && bytes + (2 << 20) + lut <= u64::from(vtcm))
    .then_some(bytes as usize)
}

impl BatchCmd {
    pub const fn gemm(g: &GemmArgs) -> Self {
        Self {
            op: OP_GEMM,
            ver: OXN_PROTO_VER,
            a: [
                g.x_slot, g.x_off, g.w_slot, g.w_off, g.y_slot, g.y_off, g.t, g.k, g.o, 0, g.flags,
                g.r, g.c, 0,
            ],
        }
    }

    pub const fn moe_ffn(m: &MoeFfnArgs) -> Self {
        Self {
            op: OP_MOE_FFN,
            ver: OXN_PROTO_VER,
            a: [
                m.x_slot,
                m.x_off,
                m.w_slot,
                m.w_off,
                m.y_slot,
                m.y_off,
                m.d_slot,
                m.d_off,
                m.k,
                m.ff,
                m.experts,
                m.gate_kind,
                m.down_kind,
                m.flags,
            ],
        }
    }

    pub const fn hc_chain(h: &HcChainArgs) -> Self {
        Self {
            op: OP_HC_CHAIN,
            ver: OXN_PROTO_VER,
            a: [
                h.x_slot,
                h.x_off,
                h.wd_slot,
                h.wd_off,
                h.wu_slot,
                h.wu_off,
                h.y_slot,
                h.y_off,
                h.r_tot,
                h.k,
                h.m,
                h.o,
                h.scale_f32_bits,
                h.flags,
            ],
        }
    }

    /// Build a W8A8 producer with `W8A8_F_RELU2T16` and a 128-byte aligned `aux_off`
    /// retained for wire compatibility with legacy LUT callers.
    pub const fn gemm_w8a8_relu2(w: &GemmW8a8Args, aux_off: u32) -> Self {
        let mut cmd = Self::gemm_w8a8(w);
        cmd.a[10] |= W8A8_F_RELU2T16;
        cmd.a[W8A8_AUX_OFF] = aux_off;
        cmd
    }

    /// Private VTCM pair. X contains FP16 activation tiles, gamma is FP32
    /// and epsilon is 1e-6. The consumer dynamically quantizes the result.
    pub fn rms_quant_pair(
        w: &GemmW8a8Args,
        gamma_slot: u32,
        gamma_off: u32,
        vtcm: u32,
    ) -> Option<[Self; 2]> {
        let pair = [
            Self {
                op: OP_RMS_QUANT,
                ver: OXN_PROTO_VER,
                a: [
                    w.x_slot, w.x_off, gamma_slot, gamma_off, w.x_slot, w.x_off, w.t, w.k, 0, 0, 0,
                    0, 0, 0,
                ],
            },
            Self::gemm_w8a8(w),
        ];
        ffn_edge_bytes(&pair, vtcm).map(|_| pair)
    }

    pub const fn gemm_w8a8(w: &GemmW8a8Args) -> Self {
        Self {
            op: OP_GEMM_W8A8,
            ver: OXN_PROTO_VER,
            a: [
                w.x_slot,
                w.x_off,
                w.w_slot,
                w.w_off,
                w.y_slot,
                w.y_off,
                w.t,
                w.k,
                w.o,
                w.k_blk,
                w.flags,
                w.shift_plus_1,
                w.vtcm_cap,
                0,
            ],
        }
    }

    pub fn try_attn(a: &AttnParams) -> Result<Self, String> {
        Ok(Self {
            op: OP_ATTN,
            ver: OXN_PROTO_VER,
            a: a.try_to_wire_args()?,
        })
    }

    pub const fn attn(a: &AttnParams) -> Self {
        Self {
            op: OP_ATTN,
            ver: OXN_PROTO_VER,
            a: a.to_wire_args(),
        }
    }

    pub fn try_dsa(d: &DsaParams) -> Result<Self, String> {
        Ok(Self {
            op: OP_DSA,
            ver: OXN_PROTO_VER,
            a: d.try_to_wire_args()?,
        })
    }

    pub const fn dsa(d: &DsaParams) -> Self {
        Self {
            op: OP_DSA,
            ver: OXN_PROTO_VER,
            a: d.to_wire_args(),
        }
    }
}

/// High-level typed sub-operation for `OXN_OP_BATCH` command lists (converts cleanly to [`BatchCmd`]).
#[derive(Clone, Copy, Debug)]
pub enum BatchOp {
    Gemm(GemmArgs),
    MoeFfn(MoeFfnArgs),
    HcChain(HcChainArgs),
    GemmW8a8(GemmW8a8Args),
    Attn(AttnParams),
    Dsa(DsaParams),
}

impl BatchOp {
    #[inline]
    pub fn try_to_cmd(&self) -> Result<BatchCmd, String> {
        match self {
            Self::Gemm(g) => Ok(BatchCmd::gemm(g)),
            Self::MoeFfn(m) => Ok(BatchCmd::moe_ffn(m)),
            Self::HcChain(h) => Ok(BatchCmd::hc_chain(h)),
            Self::GemmW8a8(w) => Ok(BatchCmd::gemm_w8a8(w)),
            Self::Attn(a) => BatchCmd::try_attn(a),
            Self::Dsa(d) => BatchCmd::try_dsa(d),
        }
    }

    #[inline]
    pub const fn to_cmd(&self) -> BatchCmd {
        match self {
            Self::Gemm(g) => BatchCmd::gemm(g),
            Self::MoeFfn(m) => BatchCmd::moe_ffn(m),
            Self::HcChain(h) => BatchCmd::hc_chain(h),
            Self::GemmW8a8(w) => BatchCmd::gemm_w8a8(w),
            Self::Attn(a) => BatchCmd::attn(a),
            Self::Dsa(d) => BatchCmd::dsa(d),
        }
    }
}

impl From<BatchOp> for BatchCmd {
    #[inline]
    fn from(op: BatchOp) -> Self {
        op.to_cmd()
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct BatchArgs {
    pub cmd_slot: u32,
    pub cmd_off: u32,
    pub count: u32,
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

pub trait Backend: Send + std::any::Any {
    /// Bracket multi-token prefill. Device backends join any automatic stream on exit.
    fn prefill_stream(&mut self, _active: bool) {}
    /// True when the loaded accelerator skeleton advertises `OXN_CAP_STREAM`.
    fn supports_stream(&mut self) -> bool {
        false
    }
    /// True when `session` has an active `OXN_OP_STREAM` doorbell ring and no command in flight.
    fn stream_ready(&self, _session: usize) -> bool {
        false
    }
    /// Non-blocking submit of an FP16/W8/native `OXN_OP_GEMM` over the async doorbell ring.
    /// Plain FP16 GEMMs may share immutable inputs and queue independent outputs.
    /// Keep buffers untouched until the last dependent FIFO completion.
    fn stream_submit_gemm(&mut self, _session: usize, _g: &GemmArgs) -> Result<(), String> {
        Err("oxn: async stream unsupported by backend".into())
    }
    /// Non-blocking submit of `OXN_OP_GEMM_W8A8` over the async doorbell ring.
    fn stream_submit_gemm_w8a8(
        &mut self,
        _session: usize,
        _w: &GemmW8a8Args,
    ) -> Result<(), String> {
        Err("oxn: async stream unsupported by backend".into())
    }
    /// Non-blocking submit of `OXN_OP_HC_CHAIN` over the async doorbell ring.
    fn stream_submit_hc_chain(&mut self, _session: usize, _h: &HcChainArgs) -> Result<(), String> {
        Err("oxn: async stream unsupported by backend".into())
    }
    /// Non-blocking submit of `OXN_OP_BATCH` over the async doorbell ring.
    fn stream_submit_batch(&mut self, _session: usize, _b: &BatchArgs) -> Result<(), String> {
        Err("oxn: async stream unsupported by backend".into())
    }
    /// Non-blocking submit of `OXN_OP_VTCM_DRAFT` `STEP` over the async doorbell ring.
    fn stream_submit_vtcm_draft_step(
        &mut self,
        _session: usize,
        _target_h_slot: u32,
        _target_h_off: u32,
        _target_h_bytes: u32,
        _steps: u32,
        _seed_tok: u32,
    ) -> Result<(), String> {
        Err("oxn: async stream unsupported by backend".into())
    }
    /// Non-blocking poll for an in-flight stats-returning async stream command.
    fn stream_poll_stats(&mut self, _session: usize) -> Result<Option<GemmStats>, String> {
        Err("oxn: async stream unsupported by backend".into())
    }
    /// Wait for an in-flight stats-returning async stream command.
    fn stream_wait_stats(&mut self, _session: usize) -> Result<GemmStats, String> {
        Err("oxn: async stream unsupported by backend".into())
    }
    /// Non-blocking poll for an in-flight `OXN_VDRAFT_STEP` async stream command.
    fn stream_poll_vtcm_draft_step(
        &mut self,
        _session: usize,
        _steps: u32,
    ) -> Result<Option<VtcmDraftStepStats>, String> {
        Err("oxn: async stream unsupported by backend".into())
    }
    /// Wait for an in-flight `OXN_VDRAFT_STEP` async stream command.
    fn stream_wait_vtcm_draft_step(
        &mut self,
        _session: usize,
        _steps: u32,
    ) -> Result<VtcmDraftStepStats, String> {
        Err("oxn: async stream unsupported by backend".into())
    }

    fn name(&self) -> &'static str;
    /// Number of sessions (independent address spaces on the accelerator), 1 or more.
    fn sessions(&self) -> usize;
    /// VTCM bytes of session 0.
    fn vtcm_bytes(&self) -> u32;
    /// Zero-filled buffer in `session`. bytes: multiple of 4096, <= 512 MiB.
    fn alloc(&mut self, session: usize, bytes: usize) -> Result<Buf, String>;
    /// Allocate batch command storage, including the reserved final slot on hardware.
    fn alloc_commands(&mut self, session: usize, bytes: usize) -> Result<Buf, String> {
        self.alloc(session, bytes)
    }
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
    /// True when the loaded accelerator skeleton advertises native dense quantized GEMM (`Q4_K`/`Q5_K`/`Q6_K`/`LUT4`
    /// via `GF_*` flags + `cb`-outer weight-stationary loop, bit 6 of `OXN_OP_INFO` `v[4]`).
    fn supports_gemm_native_quant(&mut self) -> bool {
        false
    }
    /// Execute a multi-op command list (`OXN_OP_BATCH = 17`) under a single FastRPC ioctl + DSP resource lock.
    fn batch(&mut self, _session: usize, _a: &BatchArgs) -> Result<GemmStats, String> {
        Err("oxn: batch unsupported by backend".into())
    }
    /// True when the loaded accelerator skeleton advertises `OXN_OP_BATCH` (bit 7 of `OXN_OP_INFO` `v[4]`).
    fn supports_batch(&mut self) -> bool {
        false
    }
    /// Whether a failed submission left the session unsafe to reuse.
    fn session_failed(&self) -> bool {
        false
    }
    /// Supports multiple independent private edges under one batch lock.
    fn supports_multi_ffn(&mut self) -> bool {
        false
    }
    /// Supports a private VTCM activation edge under a single batch lock.
    fn supports_vtcm_ffn(&mut self) -> bool {
        false
    }
    /// One submission for up to FULL_PASS_MAX commands, without legacy chunking.
    fn supports_full_pass(&mut self) -> bool {
        false
    }
    fn supports_gemm_w4a8(&mut self) -> bool {
        false
    }
    /// Execute 45 TOPS INT8xINT8 HMX GEMM (`OXN_OP_GEMM_W8A8 = 18`).
    fn gemm_w8a8(&mut self, session: usize, a: &GemmW8a8Args) -> Result<GemmStats, String> {
        self.gemm_w8a8_with_aux(session, a, 0)
    }
    /// Execute W8A8 with an explicit W-slot LUT byte offset for RELU2T16.
    fn gemm_w8a8_with_aux(
        &mut self,
        _session: usize,
        _a: &GemmW8a8Args,
        _aux_off: u32,
    ) -> Result<GemmStats, String> {
        Err("oxn: gemm_w8a8 unsupported by backend".into())
    }
    /// True when the loaded accelerator skeleton advertises `OXN_OP_GEMM_W8A8` (bit 8 of `OXN_OP_INFO` `v[4]`).
    fn supports_w8a8(&mut self) -> bool {
        false
    }
    /// True when the loaded accelerator skeleton advertises `OXN_HC_F_OUT_ACT` + `abuf[2]` overlap (bit 9).
    fn supports_hc_out_act(&mut self) -> bool {
        false
    }
    /// True when the loaded accelerator skeleton advertises `OXN_GF_SWIGLU` fused gate+up HVX SwiGLU epilogue (bit 10).
    fn supports_gemm_swiglu(&mut self) -> bool {
        false
    }
    /// True when the loaded accelerator skeleton advertises `OXN_MOE_F_GATHER_ROWS` DSP-side row gather (bit 11).
    fn supports_moe_ffn_gather_rows(&mut self) -> bool {
        false
    }
    /// Execute Wave 10 Hexagon v73 HMX FlashAttention-2 (`OXN_OP_ATTN = 19`).
    fn attn(&mut self, _session: usize, _a: &AttnParams) -> Result<GemmStats, String> {
        Err("oxn: attn unsupported by backend".into())
    }
    /// True when the loaded accelerator skeleton advertises `OXN_CAP_ATTN` (`OXN_OP_ATTN = 19`, bit 12).
    fn supports_attn(&mut self) -> bool {
        false
    }
    /// True when the loaded accelerator skeleton advertises `OXN_CAP_ATTN_V2` (Wave 10B:
    /// `ATTN_F_KV_Q8` + `head_dim = 256` + `Bk = 256`, bit 13).
    fn supports_attn_v2(&mut self) -> bool {
        false
    }
    /// Execute Phase 5G VTCM-resident FP16 HMX DeepSeek Sparse Attention (`OXN_OP_DSA = 25`).
    fn dsa(&mut self, _session: usize, _d: &DsaParams) -> Result<GemmStats, String> {
        Err("oxn: dsa unsupported by backend".into())
    }
    /// True when the loaded accelerator skeleton advertises `OXN_CAP_DSA` (`OXN_OP_DSA = 25`, bit 22).
    fn supports_dsa(&mut self) -> bool {
        false
    }
    /// True when the loaded accelerator skeleton advertises `OXN_CAP_DSA_STREAM` (bit 25).
    fn supports_dsa_stream(&mut self) -> bool {
        false
    }
    /// True when the loaded accelerator skeleton advertises `OXN_CAP_NEMO_MXFP4_MOE` (bit 26).
    fn supports_nemo_mxfp4_moe(&mut self) -> bool {
        false
    }
    /// Execute `OXN_OP_NEMO_MXFP4_MOE = 27` (exact in-VTCM E2M1->FP16 HMX ReLU^2 MoE batch).
    fn nemo_mxfp4_moe(
        &mut self,
        _session: usize,
        _args: &NemoMxfp4Args,
    ) -> Result<GemmStats, String> {
        Err("oxn: nemo_mxfp4_moe unsupported by backend".into())
    }
    /// Synchronous exact signed tile dots. No implicit conversion of input codes.
    fn cert_int(&mut self, _x: u32, _y: u32, _blocks: u32) -> Result<(), String> {
        Err("integer tiles unsupported".into())
    }

    /// True when the loaded accelerator skeleton advertises `OXN_CAP_VTCM_DRAFT` (`OXN_OP_VTCM_DRAFT = 26`, bit 23).
    fn supports_vtcm_draft(&mut self) -> bool {
        false
    }
    /// True when the loaded accelerator skeleton advertises `OXN_CAP_NEMO_GDP` (`OXN_OP_NEMO_GDP = 28`, bit 27).
    fn supports_nemo_gdp(&mut self) -> bool {
        false
    }
    /// Execute Strike #12 in-VTCM HVX FP32/qf32 NemoChonk GDP recurrence (`OXN_OP_NEMO_GDP = 28`).
    fn nemo_gdp(&mut self, _session: usize, _p: &NemoGdpParams) -> Result<NemoGdpStats, String> {
        Err("oxn: nemo_gdp unsupported by backend".into())
    }
    /// Load a `6,893,568 B` `OXVD01` payload into `OXN_RES_HOLD` VTCM (`OXN_VDRAFT_LOAD`).
    fn vtcm_draft_load(
        &mut self,
        _session: usize,
        _slot: u32,
        _off: u32,
        _bytes: u32,
        _expected_crc: Option<u32>,
    ) -> Result<VtcmDraftLoadStats, String> {
        Err("oxn: vtcm_draft unsupported by backend".into())
    }
    /// O(1) sliding-window KV reset to position 0 (`OXN_VDRAFT_RESET_KV`).
    fn vtcm_draft_reset_kv(&mut self, _session: usize) -> Result<VtcmDraftKvStats, String> {
        Err("oxn: vtcm_draft unsupported by backend".into())
    }
    /// Rewind to `new_pos <= kv_pos`. Only the last four evictions are recoverable.
    /// Expired history returns VDRAFT_ARGS without changing KV. Use RESET_KV to restart.
    fn vtcm_draft_rewind_kv(
        &mut self,
        _session: usize,
        _new_pos: u32,
    ) -> Result<VtcmDraftKvStats, String> {
        Err("oxn: vtcm_draft unsupported by backend".into())
    }
    /// Recompute and verify full FNV-1a-32 CRC across VTCM payload (`OXN_VDRAFT_CRC`).
    fn vtcm_draft_crc(&mut self, _session: usize) -> Result<VtcmDraftCrcStats, String> {
        Err("oxn: vtcm_draft unsupported by backend".into())
    }
    /// Run `1..=4` sequential autoregressive draft steps in one call (`OXN_VDRAFT_STEP`).
    fn vtcm_draft_step(
        &mut self,
        _session: usize,
        _target_h_slot: u32,
        _target_h_off: u32,
        _target_h_bytes: u32,
        _steps: u32,
        _seed_tok: u32,
    ) -> Result<VtcmDraftStepStats, String> {
        Err("oxn: vtcm_draft unsupported by backend".into())
    }
    fn supports_w8a8_xu8(&mut self) -> bool {
        false
    }

    fn supports_w8a8_relu2(&mut self) -> bool {
        false
    }
    /// True when the loaded accelerator skeleton advertises `OXN_CAP_W8A8_SWIGLU` (Wave 11B:
    /// `OXN_W8A8_F_SWIGLU` fused gate+up HVX Q15 SwiGLU epilogue, bit 14).
    fn supports_w8a8_swiglu(&mut self) -> bool {
        false
    }
    /// Column-major MoE Down tiles require explicit paged capability support.
    fn supports_moe_ycol(&mut self) -> bool {
        false
    }
    /// True when the loaded accelerator skeleton advertises `OXN_CAP_W4A8_MOE` (Wave 12:
    /// `OXN_MOE_W_W4A8` coarse-scale W4A8 INT8xINT8 HMX MoE, bit 15).
    fn supports_moe_ffn_w4a8(&mut self) -> bool {
        false
    }
    /// Group-scaled MoE requires the second capability word.
    fn supports_moe_w4a8_grouped(&mut self) -> bool {
        false
    }
    /// Switch VTCM+HMX resource mode on `session` (`hold == true` => `OXN_RES_HOLD`,
    /// `hold == false` => `OXN_RES_PEROP`). Default no-op for non-device backends.
    fn set_resmode(&mut self, _session: usize, _hold: bool) -> Result<(), String> {
        Ok(())
    }
    /// Best-effort phase vote for Nano CPU decode and accelerated prefill.
    fn nano_power(&mut self, _active: bool) {}

    fn supports_vae_band(&self) -> bool {
        false
    }
    fn vae_band(&mut self, _session: usize, _args: [u32; 5]) -> Result<u32, String> {
        Err("VAE bands unavailable".into())
    }

    /// Fixed VTCM roof probe on an idle, held session. Requires a matching skeleton.
    fn vae_roof(&mut self, _session: usize) -> Result<[u32; 4], String> {
        Err("VAE roof unavailable".into())
    }

    /// Vote explicit HMX clock corner on `session` (`OXN_OP_HMXCLK = 12`):
    /// `enable == true` requests `HAP_power_set_HMX_v2` at `HAP_DCVS_EXP_VCORNER_MAX` /
    /// `HAP_CLK_PERF_HIGH`; `enable == false` restores plain HMX power-on vote.
    /// Returns the DSP firmware vote return code (data, not a fatal op error).
    fn set_hmxclk(&mut self, _session: usize, _enable: bool) -> Result<u32, String> {
        Ok(0)
    }
    /// Release the most recently allocated owned buffer slot (`slot == nbuf - 1`) in `buf.session`
    /// so partial multi-buffer staging allocations never leak IOVA or slots on failure.
    fn free_last(&mut self, _buf: Buf) -> Result<(), String> {
        Ok(())
    }
}

#[cfg(test)]
mod attn_wire_tests {
    use super::*;

    #[test]
    fn attn_wire_bounds_reject_oversized_fields() {
        let base = AttnParams {
            nq: 1,
            nkv: 128,
            hq: 32,
            hkv: 2,
            q_pos0: 0,
            head_dim: 128,
            ..Default::default()
        };
        assert!(base.try_to_wire_args().is_ok());
        assert!(BatchCmd::try_attn(&base).is_ok());

        let bad_nkv = AttnParams {
            nkv: 65537,
            q_pos0: 65536,
            ..base
        };
        assert!(bad_nkv.try_to_wire_args().is_err());
        assert!(BatchCmd::try_attn(&bad_nkv).is_err());

        let bad_nq = AttnParams { nq: 65536, ..base };
        assert!(bad_nq.try_to_wire_args().is_err());

        let bad_hq = AttnParams { hq: 256, ..base };
        assert!(bad_hq.try_to_wire_args().is_err());

        let bad_hkv = AttnParams { hkv: 256, ..base };
        assert!(bad_hkv.try_to_wire_args().is_err());
    }

    #[test]
    fn dsa_wire_bounds_and_roundtrip() {
        let base = DsaParams {
            q_slot: 0,
            q_off: 0,
            kv_slot: 1,
            k_off: 0,
            v_off: 4096 * 256 * 2,
            idxk_off: 4096 * 512 * 2,
            idx_slot: 2,
            idxq_off: 0,
            proj_off: 4096 * 4 * 128 * 2,
            o_slot: 3,
            o_off: 0,
            nq: 16,
            nkv: 4096,
            q_pos0: 4080,
            top_k: DSA_TOPK,
            flags: DsaFlags::CAUSAL,
        };
        let wire = base.try_to_wire_args().expect("valid DSA wire args");
        assert_eq!(DsaParams::from_wire_args(&wire), base);
        assert_eq!(base.to_wire_args(), wire);
        assert!(BatchCmd::try_dsa(&base).is_ok());
        assert_eq!(BatchOp::Dsa(base).to_cmd().a, wire);
        assert_eq!(dsa_vtcm_bytes(16, true), 8_331_264);
        assert!(dsa_vtcm_bytes(16, true) <= 8 * 1024 * 1024);
        assert_eq!(dsa_stream_vtcm_bytes(), 8_228_864);
        assert!(dsa_stream_vtcm_bytes() <= 8 * 1024 * 1024);
        assert_eq!(size_of::<NemoMxfp4Desc>(), 32);
        assert_eq!(size_of::<NemoMxfp4Route>(), 16);
        assert_eq!(nemo_mxfp4_matrix_bytes(768, 4096), 1_671_168);
        assert_eq!(
            nemo_mxfp4_vtcm_min(768, 4096),
            65536 + 2 * 71680 + 2 * 98304 + 176 * 2048 + 2 * 262144
        );
        assert_eq!(CAP_NEMO_MXFP4_MOE, 1 << 26);
        assert_eq!(CAP_NEMO_GDP, 1 << 27);
        assert_eq!(CAPS_ALL, u32::MAX);

        let stream_base = DsaParams {
            nkv: 8192,
            q_pos0: 8176,
            ..base
        };
        assert_eq!(
            DsaParams::from_wire_args(&stream_base.try_to_wire_args().unwrap()),
            stream_base
        );
        let max_stream = DsaParams {
            nkv: DSA_STREAM_MAX_N,
            q_pos0: DSA_STREAM_MAX_N - 16,
            ..base
        };
        assert_eq!(
            DsaParams::from_wire_args(&max_stream.try_to_wire_args().unwrap()),
            max_stream
        );

        assert!(DsaParams { nq: 0, ..base }.try_to_wire_args().is_err());
        assert!(DsaParams { nq: 4097, ..base }.try_to_wire_args().is_err());
        assert!(DsaParams {
            nkv: DSA_STREAM_MAX_N + 1,
            ..base
        }
        .try_to_wire_args()
        .is_err());
        assert!(DsaParams {
            q_pos0: 4081,
            ..base
        }
        .try_to_wire_args()
        .is_err());
        assert!(DsaParams {
            top_k: 1024,
            ..base
        }
        .try_to_wire_args()
        .is_err());
        assert!(DsaParams {
            flags: DsaFlags::NONE,
            ..base
        }
        .try_to_wire_args()
        .is_err());
        assert!(DsaParams {
            flags: DsaFlags(DSA_F_CAUSAL | 0x2),
            ..base
        }
        .try_to_wire_args()
        .is_err());
    }
}
