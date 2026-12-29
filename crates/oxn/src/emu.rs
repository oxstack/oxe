//! Pure-Rust CPU emulation of the oxn GEMM contract on heap memory. For tests without hardware.
//!
//! Validation mirrors `oxn_gemm_check` (npu/oxn/common/oxn_check.h); the arithmetic is an f32
//! accumulation in ascending k, rounded to IEEE half on store. Sessions are independent slot tables
//! (as the device's FastRPC sessions): a slot of one session cannot be used in another.

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::time::Instant;

use crate::{
    attn_head_dim_supported, attn_kv_q8_row_bytes, moe_ffn_vtcm_min, moe_matrix_bytes,
    w8a8_eff_shift, w8a8_kblk_col_bytes, w8a8_weight_bytes,
    wfmt::{fwht64_inplace, w8a8_wt_byte_idx},
    AttnParams, Backend, BatchArgs, BatchCmd, Buf, DsaParams, GemmArgs, GemmStats, GemmW8a8Args,
    HcChainArgs, MoeDesc, MoeFfnArgs, VtcmDraftCrcStats, VtcmDraftKvStats, VtcmDraftLoadStats,
    VtcmDraftStepStats, ATTN_F_CAUSAL, ATTN_F_GATED, ATTN_F_KNOWN, ATTN_F_KV_Q8,
    ATTN_F_OUT_HMX_TILES, ATTN_HEAD_DIM_256, ATTN_Q8_BLK_BYTES, BATCH_F_KNOWN, BATCH_MAX, CAP_ATTN,
    CAP_ATTN_V2, CAP_BATCH, CAP_DSA, CAP_GEMM_NATIVE_QUANT, CAP_GEMM_SWIGLU, CAP_GEMM_W8A8,
    CAP_VTCM_DRAFT, CAP_W4A8_MOE, CAP_W8A8_SWIGLU, DSA_D, DSA_D_IDX, DSA_F_CAUSAL, DSA_F_KNOWN,
    DSA_HQ, DSA_IH, DSA_MAX_N, DSA_TOPK, GF_KNOWN, GF_LUT4_IQ3_S, GF_LUT4_IQ3_XXS, GF_LUT4_IQ4_XS,
    GF_NO_HMX, GF_NO_WFETCH, GF_NO_YWRITE, GF_Q4K, GF_Q5K, GF_Q6K, GF_SWIGLU, GF_W8, GF_WFMT_MASK,
    GF_YCOL, HC_CAP_CHAIN, HC_CAP_OUT_ACT, HC_CAP_PRE_GATED, HC_CAP_SWIGLU, HC_F_KNOWN,
    HC_F_OUT_ACT, HC_F_PRE_GATED, HC_F_SWIGLU, HC_MAX_M, MAX_SLOTS, MAX_SLOT_BYTES, MOE_CAP_FFN,
    MOE_CAP_GATHER_ROWS, MOE_CAP_PER_EXPERT_WSLOT, MOE_CAP_Q6K_8X8, MOE_F_GATE_ONLY,
    MOE_F_GATHER_ROWS, MOE_F_KNOWN, MOE_F_PER_EXPERT_WSLOT, MOE_GATHER_PAD, MOE_KIND_LUT4_IQ3_S,
    MOE_KIND_LUT4_IQ3_XXS, MOE_KIND_LUT4_IQ4_XS, MOE_KIND_Q4K_8X8, MOE_KIND_Q5K_8X8,
    MOE_KIND_Q6K_8X8, MOE_KIND_W4A8, OP_ATTN, OP_DSA, OP_GEMM, OP_GEMM_W8A8, OP_HC_CHAIN,
    OP_MOE_FFN, OXN_PROTO_VER, W8A8_F_2PASS, W8A8_F_FWHT64, W8A8_F_KNOWN, W8A8_F_SWIGLU,
    W8A8_F_X_TILES, W8A8_F_YCOL, W8A8_MAX_K_BLK, W8A8_WT_TILE_BYTES,
};

const ALIGN: usize = 4096;
const MAX_BYTES: usize = MAX_SLOT_BYTES;
const TILE_ELMS: usize = 1024;
const W8_TILE_BYTES: usize = 1152;
const W8_SCALE_OFF: usize = 1024;
const KNOWN: u32 = GF_KNOWN;
const PROBES: u32 = GF_NO_WFETCH | GF_NO_YWRITE | GF_NO_HMX;

// Only populated across adjacent compatible W8A8 commands in one snapshot.
// K-block major, then row. A scalar equivalent of the VTCM activation prefix.
struct PackedInput {
    values: Vec<u8>,
    scales: Vec<f32>,
}

/// Branchless register-only `squared_relu(x) = (16 * tanh(x / 16))^2` via Lambert
/// continued fraction `[7/6]` mirroring `oxn_hvx_w8a8_relu2_pairs` in `npu/oxn/dsp/oxn_hmx_w8a8.c`.
pub(crate) fn relu2_f32_approx(x: f32) -> u16 {
    if x.is_nan() || x <= 0.0 {
        return 0;
    }
    if x > 80.0 {
        return 0x5c00;
    }
    let x2 = x * x;
    let x4 = x2 * x2;
    let na = 5.008_013e-4_f32 * x2 + 1.0_f32;
    let nb = 4.410_748e-13_f32 * x2 + 4.268_193e-8_f32;
    let da = 1.802_884_6e-3_f32 * x2 + 1.0_f32;
    let db = 1.235_009_5e-11_f32 * x2 + 3.556_827_2e-7_f32;
    let num = (x4 * nb + na) * x;
    let den = x4 * db + da;
    let mut r = f32::from_bits(0x7ef4_a300u32.wrapping_sub(den.to_bits()));
    r *= 2.0_f32 - den * r;
    r *= 2.0_f32 - den * r;
    let u = num * r;
    f32_to_half(u * u)
}

fn shared_activation(a: &BatchCmd, b: &BatchCmd) -> bool {
    a.op == OP_GEMM_W8A8
        && b.op == OP_GEMM_W8A8
        && a.a[..2] == b.a[..2]
        && a.a[6..8] == b.a[6..8]
        && a.a[9] == b.a[9]
        && (a.a[10] ^ b.a[10]) & (W8A8_F_X_TILES | W8A8_F_FWHT64 | crate::W8A8_F_X_NONNEG) == 0
}

struct Slot {
    ptr: *mut u8,
    len: usize,
}

/// CPU emulation backend. Owns its slots; they are freed on drop.
pub struct Emu {
    vtcm: u32,
    /// slot table per session
    sessions: Vec<Vec<Slot>>,
    /// Simulated `OXN_OP_INFO` `v[4]` capability mask (`0` = dense GEMM only).
    moe_caps: u32,
    snapshot: Box<[BatchCmd]>,
    validating: bool,
    retain_input: bool,
    ffn_edge: Option<Vec<u8>>,
    packed: Option<PackedInput>,
    batch_reuses: u32,
    vdraft: Option<Box<VtcmDraftEmuState>>,
}

struct VtcmDraftEmuState {
    session: usize,
    crc: u32,
    kv_pos: u32,
    int4: bool,
    raw_payload: Vec<u8>,
    weights: Vec<Vec<f32>>, // row-major [O * K] matching crate::vdraft::VDRAFT_MATRICES
    norms: Vec<Vec<f32>>,   // 5 x 384
    kv_floor: u32,
    rollback_k: Vec<f32>,
    rollback_v: Vec<f32>,
    kv_k: Vec<f32>, // [2][2][512][64]
    kv_v: Vec<f32>, // [2][2][512][64]
}

impl VtcmDraftEmuState {
    fn from_payload(session: usize, payload: &[u8]) -> Result<Self, String> {
        use crate::vdraft::{
            dequant_packed_row, fnv1a32, validate_payload, VDRAFT_D, VDRAFT_HEAD_DIM,
            VDRAFT_KV_HEADS, VDRAFT_LAYERS, VDRAFT_MATRICES, VDRAFT_NORMS, VDRAFT_PACKED_BYTES,
            VDRAFT_WINDOW,
        };
        use crate::vdraft_v2 as v2;
        let int4 = payload.len() == v2::VDRAFT_PAYLOAD_BYTES;
        let (width, packed) = if int4 {
            v2::validate_payload(payload)?;
            (v2::VDRAFT_D, v2::VDRAFT_PACKED_BYTES)
        } else {
            validate_payload(payload)?;
            (VDRAFT_D, VDRAFT_PACKED_BYTES)
        };

        let crc = fnv1a32(payload);
        let mut weights = Vec::with_capacity(VDRAFT_MATRICES.len());
        for spec in VDRAFT_MATRICES.iter().filter(|_| !int4) {
            let mut mat = vec![0.0f32; spec.rows * spec.cols];
            for r in 0..spec.rows {
                dequant_packed_row(
                    payload,
                    spec,
                    r,
                    &mut mat[r * spec.cols..(r + 1) * spec.cols],
                );
            }
            weights.push(mat);
        }
        let mut norms = Vec::with_capacity(VDRAFT_NORMS);
        for n in 0..VDRAFT_NORMS {
            let base = packed + n * width * 4;
            let mut v = vec![0.0f32; width];
            for (i, dst) in v.iter_mut().enumerate() {
                let off = base + i * 4;
                *dst = f32::from_le_bytes([
                    payload[off],
                    payload[off + 1],
                    payload[off + 2],
                    payload[off + 3],
                ]);
            }
            norms.push(v);
        }
        let saved_len = VDRAFT_LAYERS
            * VDRAFT_KV_HEADS
            * crate::vdraft::VDRAFT_ROLLBACK_SLOTS
            * VDRAFT_HEAD_DIM;
        let kv_len = VDRAFT_LAYERS * VDRAFT_KV_HEADS * VDRAFT_WINDOW * VDRAFT_HEAD_DIM;
        Ok(Self {
            session,
            crc,
            kv_pos: 0,
            int4,
            raw_payload: payload.to_vec(),
            weights,
            norms,
            kv_floor: 0,
            rollback_k: vec![0.0; saved_len],
            rollback_v: vec![0.0; saved_len],
            kv_k: vec![0.0f32; kv_len],
            kv_v: vec![0.0f32; kv_len],
        })
    }

    fn rmsnorm(x: &[f32], w: &[f32], out: &mut [f32]) {
        let mut ss = 0.0f32;
        for &v in x {
            ss += v * v;
        }
        let inv = 1.0f32 / (ss / x.len() as f32 + 1.0e-6f32).sqrt();
        for i in 0..x.len() {
            out[i] = x[i] * inv * w[i];
        }
    }

    fn matvec(&self, index: usize, x: &[f32], out: &mut [f32]) {
        let rows = out.len();
        let cols = x.len();
        if self.int4 {
            use crate::vdraft_v2::{group, VDRAFT_MATRICES};
            let m = &VDRAFT_MATRICES[index];
            let peak = x.iter().fold(0f32, |p, v| p.max(v.abs()));
            let xs = if peak == 0. { 1. } else { peak / 127. };
            let q: Vec<i8> = x
                .iter()
                .map(|v| (v / xs).round().clamp(-127., 127.) as i8)
                .collect();
            for (row, dst) in out.iter_mut().enumerate() {
                *dst = 0.;
                for (k, a) in q.as_chunks::<32>().0.iter().enumerate() {
                    let (w, ws) = group(&self.raw_payload, m, row, k);
                    let dot: i32 = w
                        .iter()
                        .zip(a)
                        .map(|(&w, &a)| i32::from(w) * i32::from(a))
                        .sum();
                    *dst += dot as f32 * (xs * ws);
                }
            }
            return;
        }
        let w = &self.weights[index];
        for (r, dst) in out.iter_mut().take(rows).enumerate() {
            let row = &w[r * cols..(r + 1) * cols];
            let mut acc = 0.0f32;
            for c in 0..cols {
                acc += row[c] * x[c];
            }
            *dst = acc;
        }
    }

    fn rope_row(pos: u32) -> ([f32; 32], [f32; 32]) {
        let mut cos = [0.0; 32];
        let mut sin = [0.0; 32];
        let mut freq = 1.0;
        for j in 0..32 {
            let (s, c) = (f64::from(pos) * freq).sin_cos();
            cos[j] = c as f32;
            sin[j] = s as f32;
            freq *= 0.749_894_209_332_455_9; // 10000^(-1/32), as in vdraft_rope_row
        }
        (cos, sin)
    }

    // Write p evicts p-W. Only writes in [max(W, kv_floor), kv_pos) are live.
    fn transfer_slot(&mut self, p: usize, restore: bool) {
        use crate::vdraft::{
            VDRAFT_HEAD_DIM as D, VDRAFT_KV_HEADS, VDRAFT_LAYERS, VDRAFT_ROLLBACK_SLOTS as DEPTH,
            VDRAFT_WINDOW as W,
        };
        for h in 0..VDRAFT_LAYERS * VDRAFT_KV_HEADS {
            let slot = (h * W + p % W) * D;
            let saved = (h * DEPTH + p % DEPTH) * D;
            for (kv, backup) in [
                (&mut self.kv_k, &mut self.rollback_k),
                (&mut self.kv_v, &mut self.rollback_v),
            ] {
                let row = &mut kv[slot..slot + D];
                let copy = &mut backup[saved..saved + D];
                if restore {
                    row.copy_from_slice(copy);
                } else {
                    copy.copy_from_slice(row);
                }
            }
        }
    }

    fn step_one(&mut self, target_h: &[f32], tok: u32, pos: u32) -> (u32, f32) {
        use crate::vdraft::{
            VDRAFT_FF, VDRAFT_HEAD_DIM, VDRAFT_KV_HEADS, VDRAFT_LAYERS, VDRAFT_WINDOW,
        };
        use crate::{vdraft as v1, vdraft_v2 as v2};
        let (width, hidden, qkv_dim, heads, vocab) = if self.int4 {
            (
                v2::VDRAFT_D,
                v2::VDRAFT_H,
                v2::VDRAFT_QKV_OUT,
                v2::VDRAFT_Q_HEADS,
                v2::VDRAFT_VOCAB,
            )
        } else {
            (
                v1::VDRAFT_D,
                v1::VDRAFT_H,
                v1::VDRAFT_QKV_OUT,
                v1::VDRAFT_Q_HEADS,
                v1::VDRAFT_VOCAB,
            )
        };
        let pos_slot = (pos as usize) & (VDRAFT_WINDOW - 1);
        let n_valid = (pos as usize + 1).min(VDRAFT_WINDOW);

        let (cos, sin) = Self::rope_row(pos);
        if pos as usize >= VDRAFT_WINDOW {
            self.transfer_slot(pos as usize, false);
            let depth = crate::vdraft::VDRAFT_ROLLBACK_SLOTS;
            if pos as usize >= VDRAFT_WINDOW + depth {
                self.kv_floor = self.kv_floor.max(pos + 1 - depth as u32);
            }
        }

        let mut x_in = vec![0.0f32; hidden + width];
        x_in[..hidden].copy_from_slice(target_h);
        let e_off = tok as usize * width;
        if self.int4 {
            for (k, dst) in x_in[hidden..]
                .as_chunks_mut::<32>()
                .0
                .iter_mut()
                .enumerate()
            {
                let (q, s) = v2::group(&self.raw_payload, &v2::VDRAFT_MATRICES[9], tok as usize, k);
                for (x, v) in dst.iter_mut().zip(q) {
                    *x = v as f32 * s;
                }
            }
        } else {
            x_in[hidden..].copy_from_slice(&self.weights[9][e_off..e_off + width]);
        }

        let mut h = vec![0.0f32; width];
        self.matvec(0, &x_in, &mut h);

        let mut h_norm = vec![0.0f32; width];
        let mut qkv = vec![0.0f32; qkv_dim];
        let mut attn_out = vec![0.0f32; width];
        let mut tmp_d = vec![0.0f32; width];
        let mut ff = vec![0.0f32; VDRAFT_FF];
        let mut scores = vec![0.0f32; VDRAFT_WINDOW];
        let scale = 1.0f32 / (VDRAFT_HEAD_DIM as f32).sqrt();
        for l in 0..VDRAFT_LAYERS {
            let wi = 1 + l * 4;
            let ni = l * 2;
            Self::rmsnorm(&h, &self.norms[ni], &mut h_norm);
            self.matvec(wi, &h_norm, &mut qkv);

            // RoPE Q
            for qh in 0..heads {
                let base = qh * VDRAFT_HEAD_DIM;
                for j in 0..32 {
                    let e = qkv[base + 2 * j];
                    let o = qkv[base + 2 * j + 1];
                    qkv[base + 2 * j] = e * cos[j] - o * sin[j];
                    qkv[base + 2 * j + 1] = o * cos[j] + e * sin[j];
                }
            }
            // RoPE K + KV store
            let kv_layer_off = l * VDRAFT_KV_HEADS * VDRAFT_WINDOW * VDRAFT_HEAD_DIM;
            for hk in 0..VDRAFT_KV_HEADS {
                let k_off = width + hk * VDRAFT_HEAD_DIM;
                let v_off = width + VDRAFT_KV_HEADS * VDRAFT_HEAD_DIM + hk * VDRAFT_HEAD_DIM;
                let slot_off = kv_layer_off + (hk * VDRAFT_WINDOW + pos_slot) * VDRAFT_HEAD_DIM;
                for j in 0..32 {
                    let e = qkv[k_off + 2 * j];
                    let o = qkv[k_off + 2 * j + 1];
                    self.kv_k[slot_off + 2 * j] = e * cos[j] - o * sin[j];
                    self.kv_k[slot_off + 2 * j + 1] = o * cos[j] + e * sin[j];
                }
                self.kv_v[slot_off..slot_off + VDRAFT_HEAD_DIM]
                    .copy_from_slice(&qkv[v_off..v_off + VDRAFT_HEAD_DIM]);
            }

            if self.int4 {
                for hk in 0..VDRAFT_KV_HEADS {
                    let off = kv_layer_off + (hk * VDRAFT_WINDOW + pos_slot) * VDRAFT_HEAD_DIM;
                    for bank in [&mut self.kv_k, &mut self.kv_v] {
                        for x in &mut bank[off..off + VDRAFT_HEAD_DIM] {
                            *x = half_to_f32(f32_to_half(*x));
                        }
                    }
                }
            }
            // GQA causal sliding-window attention
            for qh in 0..heads {
                let hk = qh / (heads / VDRAFT_KV_HEADS);
                let q = &qkv[qh * VDRAFT_HEAD_DIM..(qh + 1) * VDRAFT_HEAD_DIM];
                let head_base = kv_layer_off + hk * VDRAFT_WINDOW * VDRAFT_HEAD_DIM;
                let mut m = f32::NEG_INFINITY;
                for (p, s_dst) in scores.iter_mut().take(n_valid).enumerate() {
                    let k = &self.kv_k
                        [head_base + p * VDRAFT_HEAD_DIM..head_base + (p + 1) * VDRAFT_HEAD_DIM];
                    let mut dot = 0.0f32;
                    for d in 0..VDRAFT_HEAD_DIM {
                        dot += q[d] * k[d];
                    }
                    let sv = dot * scale;
                    *s_dst = sv;
                    if sv > m {
                        m = sv;
                    }
                }
                let mut lsum = 0.0f32;
                for s_dst in scores.iter_mut().take(n_valid) {
                    let ev = (*s_dst - m).exp();
                    *s_dst = ev;
                    lsum += ev;
                }
                let inv_l = 1.0f32 / lsum;
                let o_dst = &mut attn_out[qh * VDRAFT_HEAD_DIM..(qh + 1) * VDRAFT_HEAD_DIM];
                o_dst.fill(0.0);
                for (p, &sp) in scores.iter().take(n_valid).enumerate() {
                    let wv = sp * inv_l;
                    let v = &self.kv_v
                        [head_base + p * VDRAFT_HEAD_DIM..head_base + (p + 1) * VDRAFT_HEAD_DIM];
                    for d in 0..VDRAFT_HEAD_DIM {
                        o_dst[d] += wv * v[d];
                    }
                }
            }

            // O_proj + residual
            self.matvec(wi + 1, &attn_out, &mut tmp_d);
            for i in 0..width {
                h[i] += tmp_d[i];
            }

            // FF_norm + FF_up + sqReLU + FF_down + residual
            Self::rmsnorm(&h, &self.norms[ni + 1], &mut h_norm);
            self.matvec(wi + 2, &h_norm, &mut ff);
            for v in &mut ff {
                let r = (*v).max(0.0);
                *v = r * r;
            }
            self.matvec(wi + 3, &ff, &mut tmp_d);
            for i in 0..width {
                h[i] += tmp_d[i];
            }
        }

        // final_norm + tied lm_head argmax
        Self::rmsnorm(&h, &self.norms[4], &mut h_norm);
        let mut best_val = f32::NEG_INFINITY;
        let mut best_idx = 0u32;
        let mut logits = vec![0.; vocab];
        self.matvec(9, &h_norm, &mut logits);
        for (r, acc) in logits.into_iter().enumerate() {
            if acc > best_val {
                best_idx = r as u32;
                best_val = acc;
            }
        }
        (best_idx, best_val)
    }
}

// The raw pointers are exclusively owned by this Emu (allocated in `alloc`, freed in `drop`).
unsafe impl Send for Emu {}

impl Emu {
    /// `n_sessions` >= 1 independent sessions, each with VTCM `vtcm_bytes` (the same size) and its own slots.
    pub fn new(vtcm_bytes: u32, n_sessions: usize) -> Emu {
        Self::with_moe_caps(vtcm_bytes, n_sessions, 0)
    }

    /// Construct an emulator advertising `moe_caps` (e.g. `MOE_CAP_FFN` or
    /// `MOE_CAP_FFN | MOE_CAP_PER_EXPERT_WSLOT`) for testing fused MoE dispatch.
    pub fn with_moe_caps(vtcm_bytes: u32, n_sessions: usize, moe_caps: u32) -> Emu {
        assert!(n_sessions >= 1, "Emu needs at least one session");
        Emu {
            vtcm: vtcm_bytes,
            sessions: (0..n_sessions).map(|_| Vec::new()).collect(),
            moe_caps,
            snapshot: vec![BatchCmd::default(); crate::FULL_PASS_MAX].into_boxed_slice(),
            validating: false,
            retain_input: false,
            ffn_edge: None,
            packed: None,
            batch_reuses: 0,
            vdraft: None,
        }
    }
}

impl Drop for Emu {
    fn drop(&mut self) {
        for slots in &self.sessions {
            for s in slots {
                unsafe { dealloc(s.ptr, Layout::from_size_align(s.len, ALIGN).unwrap()) };
            }
        }
    }
}

/// IEEE binary16 bits -> f32 (scalar, exact).
fn half_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            sign
        } else {
            // subnormal: value = m * 2^-24; normalise so bit 10 is the implicit one
            let mut mm = m;
            let mut ex: u32 = 113;
            while mm & 0x400 == 0 {
                mm <<= 1;
                ex -= 1;
            }
            sign | (ex << 23) | ((mm & 0x3ff) << 13)
        }
    } else if e == 31 {
        sign | 0x7f80_0000 | (m << 13)
    } else {
        sign | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

/// f32 -> IEEE binary16 bits, round to nearest even. NaN maps to a quiet NaN.
fn f32_to_half(f: f32) -> u16 {
    let x = f.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xff) as i32;
    let man = x & 0x7f_ffff;
    if exp == 0xff {
        return if man != 0 {
            sign | 0x7e00
        } else {
            sign | 0x7c00
        };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        // half subnormal or zero: result = round(m * 2^(exp-126)) with m the 24-bit significand
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let mut hm = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        if rem > half || (rem == half && (hm & 1) == 1) {
            hm += 1;
        }
        // hm == 1024 after rounding is the smallest normal, which the bit pattern already encodes
        return sign | hm as u16;
    }
    let mut hm = man >> 13;
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (hm & 1) == 1) {
        hm += 1;
    }
    // a carry out of the mantissa bumps the exponent (and to inf at the top), which the sum encodes
    sign | (((e as u32) << 10) + hm) as u16
}

/// Element index within a 1024-element tile: activation (m,k), weight (k,n) and output (m,n) use the same rule
/// with the first index in pairs: (i/2)*64 + 2*j + (i&1), where i is the row-like and j the column-like index.
#[inline]
fn tile_idx(i: usize, j: usize) -> usize {
    let i = i % 32;
    let j = j % 32;
    (i / 2) * 64 + 2 * j + (i & 1)
}

#[inline]
fn u16_at(b: &[u8], pos: usize) -> u16 {
    u16::from_le_bytes([b[pos], b[pos + 1]])
}

fn rms_to_half(value: f32) -> u16 {
    // Match the private DSP edge independently of native NaN propagation.
    if value.is_nan() {
        0x7e00
    } else {
        f32_to_half(value)
    }
}

/// Exact scalar dequantization of `block_q4_Kx8` (`is_q5 = false`, 1152 B) or
/// `block_q5_Kx8` (`is_q5 = true`, 1408 B) into row-major `[o, k]` f32 weights.
fn deq_q45k_matrix_f32(src: &[u8], o: usize, k: usize, is_q5: bool) -> Vec<f32> {
    let blk_bytes = if is_q5 { 1408usize } else { 1152usize };
    let no = o / 32;
    let nb = k / 256;
    let strip_bytes = 4 * nb * blk_bytes;
    let qs_base = if is_q5 { 384usize } else { 128usize };
    let mut out = vec![0f32; o * k];
    for ot in 0..no {
        let strip = &src[ot * strip_bytes..(ot + 1) * strip_bytes];
        for g in 0..4 {
            for kb in 0..nb {
                let b = &strip[(g * nb + kb) * blk_bytes..(g * nb + kb + 1) * blk_bytes];
                for j in 0..8 {
                    let row = ot * 32 + g * 8 + j;
                    let d = half_to_f32(u16_at(b, 2 * j));
                    let dmin = half_to_f32(u16_at(b, 16 + 2 * j));
                    for ib in 0..8 {
                        let sc = &b[32 + 12 * ib..32 + 12 * ib + 12];
                        let c = j & 3;
                        let sv = if j < 4 {
                            (sc[c] & 63) as u32
                        } else {
                            ((sc[8 + c] & 15) | ((sc[c] >> 6) << 4)) as u32
                        };
                        let mv = if j < 4 {
                            (sc[4 + c] & 63) as u32
                        } else {
                            ((sc[8 + c] >> 4) | ((sc[4 + c] >> 6) << 4)) as u32
                        };
                        let scale = d * sv as f32;
                        let minv = dmin * mv as f32;
                        let sb = ib >> 1;
                        let hi_nib = (ib & 1) != 0;
                        for kl in 0..32 {
                            let chunk = kl >> 3;
                            let pos = kl & 7;
                            let qbyte = b[qs_base + sb * 256 + chunk * 64 + j * 8 + pos];
                            let mut q = if hi_nib { qbyte >> 4 } else { qbyte & 0x0f } as u32;
                            if is_q5 {
                                let hbyte = b[128 + chunk * 64 + j * 8 + pos];
                                q |= (((hbyte >> ib) & 1) as u32) << 4;
                            }
                            out[row * k + kb * 256 + ib * 32 + kl] = scale * q as f32 - minv;
                        }
                    }
                }
            }
        }
    }
    out
}

/// Exact scalar dequantization of `block_q6_Kx8` (1680 B / 8 rows x 256 K)
/// into row-major `[o, k]` f32 weights.
fn deq_q6k_matrix_f32(src: &[u8], o: usize, k: usize) -> Vec<f32> {
    const BLK_BYTES: usize = 1680;
    let no = o / 32;
    let nb = k / 256;
    let strip_bytes = 4 * nb * BLK_BYTES;
    let mut out = vec![0f32; o * k];
    for ot in 0..no {
        let strip = &src[ot * strip_bytes..(ot + 1) * strip_bytes];
        for g in 0..4 {
            for kb in 0..nb {
                let b = &strip[(g * nb + kb) * BLK_BYTES..(g * nb + kb + 1) * BLK_BYTES];
                for j in 0..8 {
                    let row = ot * 32 + g * 8 + j;
                    let d = half_to_f32(u16_at(b, 2 * j));
                    for k_in_blk in 0..256 {
                        let sb16 = k_in_blk >> 4;
                        let sc = b[16 + sb16 * 8 + j] as i8;
                        let half = k_in_blk >> 7;
                        let kh = k_in_blk & 127;
                        let q = kh >> 5;
                        let kl = kh & 31;
                        let chunk = kl >> 3;
                        let pos = kl & 7;
                        let ql_off = 144 + half * 512 + (q & 1) * 256 + chunk * 64 + j * 8 + pos;
                        let qh_off = 1168 + half * 256 + chunk * 64 + j * 8 + pos;
                        let lo4 = if (q & 2) != 0 {
                            b[ql_off] >> 4
                        } else {
                            b[ql_off] & 0x0f
                        };
                        let hi2 = (b[qh_off] >> (q * 2)) & 0x03;
                        let q6 = ((hi2 << 4) | lo4) as i32 - 32;
                        out[row * k + kb * 256 + k_in_blk] = d * sc as f32 * q6 as f32;
                    }
                }
            }
        }
    }
    out
}

/// Exact scalar dequantization of `block_lut4_r4` (560 B / 4 rows x 256 K)
/// into row-major `[o, k]` f32 weights, matching `oxn_moe_lut4_k256_hvx`.
fn deq_lut4_matrix_f32(kind: u32, src: &[u8], o: usize, k: usize) -> Vec<f32> {
    const T0: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    const T1: [i8; 16] = [1, 3, 5, 7, 9, 11, 13, 15, -1, -3, -5, -7, -9, -11, -13, -15];
    const T2: [i8; 16] = [
        4, 12, 20, 28, 36, 44, 52, 62, -4, -12, -20, -28, -36, -44, -52, -62,
    ];
    let lut = match kind {
        MOE_KIND_LUT4_IQ4_XS => &T0,
        MOE_KIND_LUT4_IQ3_S => &T1,
        _ => &T2,
    };
    let no = o / 32;
    let nb = k / 256;
    let strip_bytes = 8 * nb * 560;
    let mut out = vec![0f32; o * k];
    for ot in 0..no {
        let strip = &src[ot * strip_bytes..(ot + 1) * strip_bytes];
        for g in 0..8 {
            for kb in 0..nb {
                let b = &strip[(g * nb + kb) * 560..(g * nb + kb + 1) * 560];
                let mut df = [0f32; 4];
                for r in 0..4 {
                    df[r] = f32::from_le_bytes(b[r * 4..(r + 1) * 4].try_into().unwrap());
                }
                for ib in 0..8 {
                    for r in 0..4 {
                        let row = ot * 32 + g * 4 + r;
                        let sc = df[r] * (b[16 + ib * 4 + r] as i8) as f32;
                        let hi = r >= 2;
                        let pair = r & 1;
                        for kl in 0..32 {
                            let chunk = kl >> 3;
                            let pos = kl & 7;
                            let qbyte = b[48 + ib * 64 + chunk * 16 + pair * 8 + pos];
                            let nib = if hi { qbyte >> 4 } else { qbyte & 0x0f } as usize;
                            out[row * k + kb * 256 + ib * 32 + kl] = sc * lut[nib] as f32;
                        }
                    }
                }
            }
        }
    }
    out
}

pub(crate) fn deq_kquant_matrix_f32(kind: u32, src: &[u8], o: usize, k: usize) -> Vec<f32> {
    match kind {
        MOE_KIND_LUT4_IQ4_XS | MOE_KIND_LUT4_IQ3_S | MOE_KIND_LUT4_IQ3_XXS => {
            deq_lut4_matrix_f32(kind, src, o, k)
        }
        MOE_KIND_Q4K_8X8 => deq_q45k_matrix_f32(src, o, k, false),
        MOE_KIND_Q5K_8X8 => deq_q45k_matrix_f32(src, o, k, true),
        MOE_KIND_Q6K_8X8 => deq_q6k_matrix_f32(src, o, k),
        _ => unreachable!("non-kquant kind {kind}"),
    }
}

fn gf_native_to_moe_kind(wf: u32) -> Option<u32> {
    match wf {
        GF_Q4K => Some(MOE_KIND_Q4K_8X8),
        GF_Q5K => Some(MOE_KIND_Q5K_8X8),
        GF_Q6K => Some(MOE_KIND_Q6K_8X8),
        GF_LUT4_IQ4_XS => Some(MOE_KIND_LUT4_IQ4_XS),
        GF_LUT4_IQ3_S => Some(MOE_KIND_LUT4_IQ3_S),
        GF_LUT4_IQ3_XXS => Some(MOE_KIND_LUT4_IQ3_XXS),
        _ => None,
    }
}

use crate::fitq::{Completion, Submission};
impl crate::fitq::Stream for Emu {
    fn stream_submit_bf16(&mut self, a: [u32; 8]) -> Result<Submission, String> {
        use crate::fitq::sealed::Engine;
        crate::fitq::check_slots(&a)?;
        let mut v = [0; 12];
        v[0] = self.execute_bf16(a)?;
        Ok(Submission(Completion::Completed(v)))
    }
    fn stream_submit_fitq(&mut self, a: [u32; 8]) -> Result<Submission, String> {
        use crate::fitq::sealed::Engine;
        crate::fitq::check_slots(&a)?;
        Ok(Submission(Completion::Completed(self.execute_fitq(a)?)))
    }
    fn stream_submit_moe(&mut self, a: [u32; 8]) -> Result<Submission, String> {
        use crate::fitq::sealed::Engine;
        crate::fitq::check_slots(&a)?;
        Ok(Submission(Completion::Completed(self.execute_moe(a)?)))
    }
    fn stream_wait_u32_rsp(&mut self, p: Submission) -> Result<[u32; 12], String> {
        match p.0 {
            Completion::Completed(v) => Ok(v),
            #[cfg(feature = "device")]
            Completion::InFlight(_) => Err("unexpected device command".into()),
        }
    }
}
impl crate::fitq::sealed::Engine for Emu {
    fn fitq_slots(&mut self) -> Result<usize, String> {
        Ok(self.sessions[0].len())
    }
    fn execute_bf16(&mut self, a: [u32; 8]) -> Result<u32, String> {
        use crate::bf16::{float, weight, Shape};
        use crate::tiles::{f32_to_half, half_to_f32};
        let [x, w, y, m, k, n, offset, mode] = a.map(|v| v as usize);
        let mut sizes = Shape { m, k, n }.sizes()?;
        sizes[1] = sizes[1].checked_add(offset).ok_or("BF16: offset")?;
        let t = self.sessions.first().ok_or("BF16: session")?;
        if x == w
            || x == y
            || w == y
            || offset & 127 != 0
            || sizes[1] > 64 << 20
            || (self.vtcm as usize) < crate::bf16::minimum(k, mode >= 2)
            || mode > 3
            || [x, w, y]
                .into_iter()
                .zip(sizes)
                .any(|(i, b)| t.get(i).is_none_or(|s| s.len < b))
        {
            return Err("BF16: command".into());
        }
        // SAFETY: checked distinct, live, aligned slots sized for complete tiles.
        let (a, b) = unsafe {
            (
                std::slice::from_raw_parts(t[x].ptr.cast::<f32>(), m * k),
                std::slice::from_raw_parts(t[w].ptr.add(offset).cast::<u16>(), n * k),
            )
        };
        let convert = |v| {
            if mode >= 2 {
                half_to_f32(f32_to_half(v))
            } else {
                v
            }
        };
        for c in 0..n {
            for r in 0..m {
                let sum = (0..k).fold(0., |s, i| {
                    let value = if mode == 3 {
                        let at = (r / 32) * 32 * k
                            + (i / 32) * 1024
                            + crate::tiles::act_elem_idx(r % 32, i % 32);
                        // SAFETY: whole 32x32 tiles within the checked input slot.
                        half_to_f32(unsafe { t[x].ptr.cast::<u16>().add(at).read() })
                    } else {
                        convert(a[r * k + i])
                    };
                    s + value * convert(float(b[weight(c, i, k)]))
                });

                // SAFETY: the output slot holds M*N halves or floats.
                unsafe {
                    if mode >= 2 {
                        t[y].ptr
                            .cast::<u16>()
                            .add(r * n + c)
                            .write(f32_to_half(sum));
                    } else {
                        t[y].ptr.cast::<f32>().add(r * n + c).write(sum);
                    }
                }
            }
        }
        self.vdraft = None;
        Ok(0)
    }
    fn execute_moe(&mut self, a: [u32; 8]) -> Result<[u32; 12], String> {
        use crate::fitq::{moe_sizes, reference_step, Code::*, Shape};
        let [x, w, y, count, k, ff, z, t] = a.map(|v| v as usize);
        let tab = &self.sessions[0];
        if z & 3 != 0
            || z >= 64 << 20
            || t > 15
            || count > 32
            || x == y
            || x == w
            || w == y
            || tab.get(x).is_none_or(|b| b.len < 256)
        {
            return Err("FITQ2_MOE: command".into());
        }
        // SAFETY: header is 64 aligned u32 words, read only before execution.
        let header = unsafe { std::slice::from_raw_parts(tab[x].ptr.cast::<u32>(), 64) };
        let mut desc = Vec::with_capacity(count);
        for pair in header[..count * 2].as_chunks::<2>().0 {
            let [g, u, d, 0] = pair[1].to_le_bytes() else {
                return Err("FITQ2_MOE: reserved".into());
            };
            let code = |c| match c {
                3 => Ok(T1p5),
                4 => Ok(Fq2),
                5 => Ok(Fq2p5),
                6 => Ok(Fq3),
                7 => Ok(Fq3p5),
                8 => Ok(Fq4),
                12 => Ok(Fq6),
                16 => Ok(Plain8),
                _ => Err("FITQ2_MOE: code"),
            };
            desc.push((pair[0] as usize, [code(g)?, code(u)?, code(d)?]));
        }
        let sizes = moe_sizes(k, ff, &desc)?;
        let vtcm = if t & 8 != 0 {
            crate::fitq::moe_qfloat_vtcm(k, ff)
        } else {
            crate::fitq::moe_vtcm(k, ff)
        };
        if vtcm > self.vtcm as usize
            || tab
                .get(w)
                .is_none_or(|b| z > b.len.saturating_sub(sizes[1]))
            || [x, w, y]
                .into_iter()
                .zip(sizes)
                .any(|(i, n)| tab.get(i).is_none_or(|b| b.len < n))
        {
            return Err("FITQ2_MOE: bounds".into());
        }
        self.vdraft = None;
        // SAFETY: separate live allocations with all payload bounds checked above.
        let (input, weights, output) = unsafe {
            (
                std::slice::from_raw_parts(tab[x].ptr, sizes[0]),
                std::slice::from_raw_parts(tab[w].ptr.add(z), sizes[1]),
                std::slice::from_raw_parts_mut(tab[y].ptr.cast::<f32>(), sizes[2] / 4),
            )
        };
        fn read(data: &[u8], i: usize) -> i32 {
            i32::from_le_bytes(data[i..i + 4].try_into().unwrap())
        }
        fn transform(row: &mut [f32]) {
            for d in [1, 2, 4, 8, 16, 32, 64] {
                for pair in row.chunks_exact_mut(d * 2) {
                    let (a, b) = pair.split_at_mut(d);
                    for (x, y) in a.iter_mut().zip(b) {
                        (*x, *y) = (*x + *y, *x - *y)
                    }
                }
            }
            for x in row {
                *x *= 0.088388346;
            }
        }
        let sign = |bits: &[u8], i: usize| {
            if bits[i / 8] >> (i % 8) & 1 != 0 {
                -1.0
            } else {
                1.0
            }
        };
        let (mut xp, mut wp, mut yp) = (256, 0, 0);
        for (m, codes) in desc {
            let projections = codes
                .into_iter()
                .enumerate()
                .map(|(i, code)| {
                    let (k, n) = if i == 2 { (ff, k) } else { (k, ff) };
                    let shape = Shape { m: 64, k, n, code };
                    let len = k * n / 16 * code as usize;
                    let mut stream = &weights[wp..wp + len];
                    let mut original;
                    if t & 4 != 0 && matches!(code, T1p5 | Fq2p5 | Fq3p5) {
                        original = vec![0; len];
                        crate::fitq::transpose::<true>(stream, &mut original, code);
                        stream = &original;
                    }
                    let mut matrix = Vec::with_capacity(k * n);
                    for col in 0..n {
                        for l in (0..k).step_by(4) {
                            matrix.extend(reference_step(shape, stream, col, l))
                        }
                    }
                    wp += k * n / 16 * code as usize;
                    let meta = &weights[wp..wp + 4 + n * 33 / 8];
                    wp += meta.len();
                    move |act: &[i8], sums: &[i32], alpha: &[f32], dst: &mut [f32]| {
                        for (col, (row, y)) in
                            matrix.chunks_exact(k).zip(dst.iter_mut()).enumerate()
                        {
                            let mut acc = 0.;
                            for (b, (a, w)) in act
                                .as_chunks::<128>()
                                .0
                                .iter()
                                .zip(row.as_chunks::<128>().0)
                                .enumerate()
                            {
                                let dot: i32 =
                                    a.iter().zip(w).map(|(&a, &w)| a as i32 * w as i32).sum();
                                if code == T1p5 {
                                    acc += (dot * 256).wrapping_add(sums[b].wrapping_mul(421))
                                        as f32
                                        * (alpha[b] / 256.);
                                    continue;
                                }
                                acc += ((dot * 2)
                                    .wrapping_add(sums[b].wrapping_mul(code.centre_delta2())))
                                    as f32
                                    * (0.5 * alpha[b]);
                            }
                            *y = acc
                                * f32::from_bits(read(meta, 0) as _)
                                * f32::from_bits(read(meta, 4 + 4 * col) as _);
                        }
                        transform(dst);
                        for (i, y) in dst.iter_mut().enumerate() {
                            *y *= sign(&meta[4 + n * 4..], i)
                        }
                    }
                })
                .collect::<Vec<_>>();
            let signs = &weights[wp..wp + ff / 8];
            wp += ff / 8;
            let mut g = vec![0.; ff];
            let mut u = g.clone();
            let mut a = vec![0; k.max(ff)];
            let mut sums = vec![0; a.len() / 128];
            let mut alpha = vec![0.; sums.len()];
            for r in 0..m {
                let p = xp + r / 64 * 68 * k;
                let row = r % 64;
                for b in 0..k / 128 {
                    for l in 0..128 {
                        a[b * 128 + l] = (input
                            [p + b * 8192 + l / 32 * 2048 + row / 4 * 128 + l % 32 * 4 + row % 4]
                            ^ 128) as i8;
                    }
                    let off = p + 64 * k + (b * 64 + row) * 4;
                    sums[b] = read(input, off);
                    alpha[b] = f32::from_bits(read(input, off + 2 * k) as _);
                }
                projections[0](&a, &sums, &alpha, &mut g);
                projections[1](&a, &sums, &alpha, &mut u);
                for (i, (v, &up)) in g.iter_mut().zip(&u).enumerate() {
                    *v = if !v.is_finite() || !up.is_finite() {
                        f32::NAN
                    } else {
                        let e = (-*v).exp();
                        if e.is_infinite() {
                            0.
                        } else {
                            *v / (1. + e) * up * sign(signs, i)
                        }
                    };
                }
                transform(&mut g);
                for (b, block) in g.as_chunks::<128>().0.iter().enumerate() {
                    let peak = block.iter().map(|v| v.abs()).fold(0., f32::max);
                    sums[b] = 0;
                    if peak < 127. * f32::MIN_POSITIVE || !block.iter().all(|x| x.is_finite()) {
                        alpha[b] = 0.;
                        a[b * 128..][..128].fill(0);
                        continue;
                    }
                    alpha[b] = peak / 127.;
                    let inv = 127. / peak;
                    for (l, v) in block.iter().enumerate() {
                        let q = (v * inv).round().clamp(-127., 127.) as i8;
                        a[b * 128 + l] = q;
                        sums[b] += q as i32;
                    }
                }
                projections[2](&a, &sums, &alpha, &mut output[yp..yp + k]);
                yp += k;
            }
            xp += m.div_ceil(64) * 68 * k;
        }
        if t & 2 != 0 {
            // Compact in place after all FP32 results are final, low indices first.
            for i in 0..output.len() / 2 {
                let lo = crate::tiles::f32_to_half(output[2 * i]);
                let hi = crate::tiles::f32_to_half(output[2 * i + 1]);
                output[i] = f32::from_bits(u32::from(lo) | (u32::from(hi) << 16));
            }
        }
        let mut stats = [0; 12];
        stats[6] = vtcm as u32;
        Ok(stats)
    }
    fn execute_fitq(&mut self, a: [u32; 8]) -> Result<[u32; 12], String> {
        use crate::fitq::{reference_step, Code::*, Shape};
        let [x, w, y, m, k, n, c, mode] = a.map(|v| v as usize);
        let code = match c {
            3 => T1p5,
            4 => Fq2,
            5 => Fq2p5,
            6 => Fq3,
            7 => Fq3p5,
            8 => Fq4,
            12 => Fq6,
            16 => Plain8,
            _ => return Err("FITQ2: code".into()),
        };
        let shape = Shape { m, k, n, code };
        let scaled_output = mode & 1 != 0;
        let sizes = shape.sizes(scaled_output)?;
        let tab = self.sessions.first().ok_or("FITQ2: session")?;
        if mode > 3
            || self.vtcm < 512 * 1024
            || x == w
            || x == y
            || w == y
            || [x, w, y]
                .into_iter()
                .zip(sizes)
                .any(|(i, s)| tab.get(i).is_none_or(|b| b.len < s))
        {
            return Err("FITQ2: bounds".into());
        }
        self.vdraft = None;
        // SAFETY: distinct live, page-aligned allocations checked against all wire sizes.
        let (act, wt, dst) = unsafe {
            (
                std::slice::from_raw_parts(tab[x].ptr, sizes[0]),
                std::slice::from_raw_parts(tab[w].ptr, sizes[1]),
                std::slice::from_raw_parts_mut(tab[y].ptr.cast::<i32>(), m * n),
            )
        };
        let read = |pos| i32::from_le_bytes(act[pos..pos + 4].try_into().unwrap());
        let float = |pos| f32::from_bits(read(pos) as u32);
        let scales = m * k + m * k / 16;
        for (r, row) in dst.chunks_exact_mut(n).enumerate() {
            for (col, out) in row.iter_mut().enumerate() {
                let mut raw = 0;
                let mut scaled = 0.0;
                for b in 0..k / 128 {
                    let mut dot = 0;
                    for l in (0..128).step_by(4) {
                        let weights = reference_step(shape, wt, col, b * 128 + l);
                        let i = (b * m + r / 64 * 64) * 128
                            + l / 32 * 2048
                            + r % 64 / 4 * 128
                            + l % 32 * 4
                            + r % 4;
                        for (p, v) in weights.into_iter().enumerate() {
                            dot += (act[i + p * 4] as i32 - 128) * v as i32;
                        }
                    }
                    let pos = m * k + (b * m + r) * 4;
                    let twice = 2 * dot + code.centre_delta2() * read(pos);
                    raw += twice;
                    if scaled_output {
                        if code == T1p5 {
                            scaled += (dot * 256).wrapping_add(read(pos).wrapping_mul(421)) as f32
                                * (float(pos + m * k / 32) / 256.);
                            continue;
                        }
                        scaled += twice as f32 * (0.5 * float(pos + m * k / 32));
                    }
                }
                *out = if scaled_output {
                    (scaled * float(scales) * float(scales + 4 + col * 4)).to_bits() as i32
                } else {
                    raw
                };
            }
            if scaled_output {
                for group in row.as_chunks_mut::<128>().0 {
                    for d in [1, 2, 4, 8, 16, 32, 64] {
                        for pair in group.chunks_exact_mut(2 * d) {
                            let (a, b) = pair.split_at_mut(d);
                            for (a, b) in a.iter_mut().zip(b) {
                                let (x, y) = (f32::from_bits(*a as _), f32::from_bits(*b as _));
                                *a = (x + y).to_bits() as _;
                                *b = (x - y).to_bits() as _;
                            }
                        }
                    }
                }
                for (i, o) in row.iter_mut().enumerate() {
                    let sign = act[scales + 4 + 4 * n + i / 8] >> (i % 8) & 1;
                    *o = (f32::from_bits(*o as _)
                        * if sign == 0 { 0.088388346 } else { -0.088388346 })
                    .to_bits() as _;
                }
            }
        }
        Ok([0; 12])
    }
}
impl Backend for Emu {
    fn name(&self) -> &'static str {
        "emu"
    }

    fn sessions(&self) -> usize {
        self.sessions.len()
    }

    fn vtcm_bytes(&self) -> u32 {
        self.vtcm
    }

    #[expect(clippy::manual_is_multiple_of)]
    fn alloc(&mut self, session: usize, bytes: usize) -> Result<Buf, String> {
        if session >= self.sessions.len() {
            return Err(format!(
                "alloc: session {session} out of range (have {})",
                self.sessions.len()
            ));
        }
        if bytes == 0 || bytes % ALIGN != 0 || bytes > MAX_BYTES {
            return Err(format!(
                "alloc: {bytes} bytes must be a non-zero multiple of 4096 and <= 512 MiB"
            ));
        }
        let tab = &mut self.sessions[session];
        if tab.len() >= MAX_SLOTS {
            return Err(format!(
                "alloc: session {session}: all {MAX_SLOTS} slots in use"
            ));
        }
        let layout = Layout::from_size_align(bytes, ALIGN).map_err(|e| e.to_string())?;
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(format!("alloc: out of memory for {bytes} bytes"));
        }
        let slot = tab.len() as u32;
        tab.push(Slot { ptr, len: bytes });
        Ok(Buf {
            session: session as u32,
            slot,
            ptr,
            len: bytes,
        })
    }

    #[expect(clippy::manual_is_multiple_of)]
    fn gemm(&mut self, session: usize, a: &GemmArgs) -> Result<GemmStats, String> {
        self.vdraft = None;
        let t0 = Instant::now();
        if session >= self.sessions.len() {
            return Err(format!(
                "GEMM_SESSION: session {session} out of range (have {})",
                self.sessions.len()
            ));
        }
        let tab = &self.sessions[session];
        let (t, k, o) = (a.t as usize, a.k as usize, a.o as usize);
        for (name, d) in [("T", a.t), ("K", a.k), ("O", a.o)] {
            if d == 0 || d % 32 != 0 || d > 65536 {
                return Err(format!(
                    "GEMM_DIMS: {name}={d} must be a non-zero multiple of 32 and <= 65536"
                ));
            }
        }
        let mut allowed = 0x1fu32;
        if (self.moe_caps & CAP_GEMM_NATIVE_QUANT) != 0 {
            allowed |= crate::GF_NATIVE_MASK;
        }
        if (self.moe_caps & CAP_GEMM_SWIGLU) != 0 {
            allowed |= GF_SWIGLU;
        }
        let _ = KNOWN;
        if a.flags & !allowed != 0 {
            return Err(format!(
                "GEMM_FLAGS: unknown flag bits 0x{:x}",
                a.flags & !allowed
            ));
        }
        if a.flags & PROBES != 0 {
            return Err("probe flags not emulated".to_string());
        }
        let swiglu = (a.flags & GF_SWIGLU) != 0;
        if swiglu && a.o % 64 != 0 {
            return Err(format!(
                "GEMM_DIMS: GF_SWIGLU requires O % 64 == 0 (O={})",
                a.o
            ));
        }
        if a.r > 255 || a.c > 255 {
            return Err(format!(
                "GEMM_FLAGS: R/C override above 255 (r {}, c {})",
                a.r, a.c
            ));
        }
        if swiglu && a.c != 0 && (a.c & 1) != 0 {
            return Err(format!(
                "GEMM_FLAGS: GF_SWIGLU requires even C override (c {})",
                a.c
            ));
        }
        let wf = a.flags & GF_WFMT_MASK;
        if wf != 0 && (wf & (wf - 1)) != 0 {
            return Err(format!(
                "GEMM_FLAGS: multiple weight format bits set 0x{:x}",
                wf
            ));
        }
        let native_kind = gf_native_to_moe_kind(wf);
        if native_kind.is_some() && (a.k % 256 != 0) {
            return Err(format!(
                "GEMM_DIMS: native quant requires K % 256 == 0 (K={})",
                a.k
            ));
        }
        let w8 = wf == GF_W8;
        let nkt = (k / 32) as u64;
        let wlen: u64 = if let Some(kind) = native_kind {
            moe_matrix_bytes(kind, a.o, a.k) as u64
        } else if w8 {
            (o / 32) as u64 * nkt * W8_TILE_BYTES as u64
        } else {
            2 * o as u64 * k as u64
        };
        let ylen: u64 = if swiglu {
            t as u64 * o as u64
        } else {
            2 * t as u64 * o as u64
        };
        let len = [2 * t as u64 * k as u64, wlen, ylen];
        let slot = [a.x_slot, a.w_slot, a.y_slot];
        let off = [a.x_off as u64, a.w_off as u64, a.y_off as u64];
        let names = ["X", "W", "Y"];
        for i in 0..3 {
            let s = slot[i] as usize;
            if s >= tab.len() {
                return Err(format!(
                    "GEMM_SLOT_{}: slot {} not mapped in session {session}",
                    names[i], slot[i]
                ));
            }
        }
        for i in 0..3 {
            let cap = tab[slot[i] as usize].len as u64;
            if off[i] + len[i] > cap {
                return Err(format!(
                    "GEMM_BOUNDS_{}: {} + {} bytes past slot of {} bytes",
                    names[i], off[i], len[i], cap
                ));
            }
        }
        for i in 0..3 {
            if off[i] % 128 != 0 {
                return Err(format!(
                    "GEMM_ALIGN: {} offset {} not 128-byte aligned",
                    names[i], off[i]
                ));
            }
        }
        for i in 0..2 {
            if slot[i] == slot[2] && off[i] < off[2] + len[2] && off[2] < off[i] + len[i] {
                return Err(format!("GEMM_OVERLAP: Y overlaps {}", names[i]));
            }
        }
        let c_min = if swiglu { 2u64 } else { 1u64 };
        let min_vtcm = 4096u64 + 2048 * nkt + 2 * c_min * 2048 * nkt + 2 * c_min * 2048;
        if (self.vtcm as u64) < min_vtcm {
            return Err(format!(
                "GEMM_VTCM_CAP: VTCM {} below the minimum {} bytes",
                self.vtcm, min_vtcm
            ));
        }

        if self.validating {
            return Ok(GemmStats::default());
        }

        // decode X [T][K] and W [O][K] to f32 (tile layouts)
        let mut x = vec![0f32; t * k];
        {
            let xb = unsafe {
                std::slice::from_raw_parts(
                    tab[a.x_slot as usize].ptr.add(off[0] as usize),
                    len[0] as usize,
                )
            };
            for m in 0..t {
                for kk in 0..k {
                    let tile = (m / 32) * (k / 32) + kk / 32;
                    let pos = (tile * TILE_ELMS + tile_idx(m, kk)) * 2;
                    x[m * k + kk] = half_to_f32(u16_at(xb, pos));
                }
            }
        }
        let w = if let Some(kind) = native_kind {
            let wb = unsafe {
                std::slice::from_raw_parts(
                    tab[a.w_slot as usize].ptr.add(off[1] as usize),
                    len[1] as usize,
                )
            };
            deq_kquant_matrix_f32(kind, wb, o, k)
        } else {
            let mut w = vec![0f32; o * k];
            let wb = unsafe {
                std::slice::from_raw_parts(
                    tab[a.w_slot as usize].ptr.add(off[1] as usize),
                    len[1] as usize,
                )
            };
            for n in 0..o {
                for kk in 0..k {
                    let tile = (n / 32) * (k / 32) + kk / 32;
                    let idx = tile_idx(kk, n);
                    w[n * k + kk] = if w8 {
                        let rec = tile * W8_TILE_BYTES;
                        let q = wb[rec + idx] as i8;
                        let s = half_to_f32(u16_at(wb, rec + W8_SCALE_OFF + 2 * (n % 32)));
                        s * q as f32
                    } else {
                        half_to_f32(u16_at(wb, (tile * TILE_ELMS + idx) * 2))
                    };
                }
            }
            w
        };

        // accumulate and round to half, logical [T][O]
        let mut y = vec![0u16; t * o];
        for m in 0..t {
            let xr = &x[m * k..(m + 1) * k];
            for n in 0..o {
                let wr = &w[n * k..(n + 1) * k];
                let mut acc = 0f32;
                for kk in 0..k {
                    acc += xr[kk] * wr[kk];
                }
                y[m * o + n] = f32_to_half(acc);
            }
        }

        // store into the Y tile layout (or apply fused HVX SwiGLU epilogue on interleaved [g_j, u_j] 32-col tile pairs)
        let ycol = a.flags & GF_YCOL != 0;
        let nrt = t / 32;
        let yb = tab[a.y_slot as usize].ptr;
        if swiglu {
            let oh = o / 2;
            let not_h = oh / 32;
            for m in 0..t {
                for j in 0..not_h {
                    for col in 0..32 {
                        let gn = (2 * j) * 32 + col;
                        let un = (2 * j + 1) * 32 + col;
                        let gh = half_to_f32(y[m * o + gn]);
                        let uh = half_to_f32(y[m * o + un]);
                        let h = f32_to_half((gh / (1.0f32 + (-gh).exp())) * uh);
                        let out_n = j * 32 + col;
                        let tile = if ycol {
                            j * nrt + m / 32
                        } else {
                            (m / 32) * not_h + j
                        };
                        let pos = off[2] as usize + (tile * TILE_ELMS + tile_idx(m, out_n)) * 2;
                        let bytes = h.to_le_bytes();
                        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), yb.add(pos), 2) };
                    }
                }
            }
        } else {
            let not = o / 32;
            for m in 0..t {
                for n in 0..o {
                    let tile = if ycol {
                        (n / 32) * nrt + m / 32
                    } else {
                        (m / 32) * not + n / 32
                    };
                    let pos = off[2] as usize + (tile * TILE_ELMS + tile_idx(m, n)) * 2;
                    let bytes = y[m * o + n].to_le_bytes();
                    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), yb.add(pos), 2) };
                }
            }
        }

        Ok(GemmStats {
            wall_s: t0.elapsed().as_secs_f64(),
            ..Default::default()
        })
    }

    fn supports_moe_ffn(&mut self) -> bool {
        (self.moe_caps & MOE_CAP_FFN) != 0
    }

    fn supports_moe_ffn_slab(&mut self) -> bool {
        (self.moe_caps & (MOE_CAP_FFN | MOE_CAP_PER_EXPERT_WSLOT))
            == (MOE_CAP_FFN | MOE_CAP_PER_EXPERT_WSLOT)
    }

    fn supports_moe_ffn_q6k(&mut self) -> bool {
        (self.moe_caps & (MOE_CAP_FFN | MOE_CAP_Q6K_8X8)) == (MOE_CAP_FFN | MOE_CAP_Q6K_8X8)
    }

    fn supports_hc_chain(&mut self) -> bool {
        (self.moe_caps & HC_CAP_CHAIN) != 0
    }

    fn supports_hc_pre_gated(&mut self) -> bool {
        (self.moe_caps & (HC_CAP_CHAIN | HC_CAP_PRE_GATED)) == (HC_CAP_CHAIN | HC_CAP_PRE_GATED)
    }

    fn supports_hc_swiglu(&mut self) -> bool {
        (self.moe_caps & (HC_CAP_CHAIN | HC_CAP_SWIGLU)) == (HC_CAP_CHAIN | HC_CAP_SWIGLU)
    }

    fn supports_gemm_native_quant(&mut self) -> bool {
        (self.moe_caps & CAP_GEMM_NATIVE_QUANT) != 0
    }

    fn supports_multi_ffn(&mut self) -> bool {
        self.moe_caps & crate::CAP_MULTI_FFN != 0
    }
    fn supports_vtcm_ffn(&mut self) -> bool {
        self.moe_caps & crate::CAP_VTCM_FFN != 0
    }

    fn supports_full_pass(&mut self) -> bool {
        self.supports_batch() && self.moe_caps & crate::CAP_FULL_PASS != 0
    }

    fn supports_batch(&mut self) -> bool {
        (self.moe_caps & CAP_BATCH) != 0
    }

    fn supports_gemm_w4a8(&mut self) -> bool {
        self.moe_caps & crate::CAP_GEMM_W4A8 != 0
    }
    fn supports_w8a8(&mut self) -> bool {
        (self.moe_caps & CAP_GEMM_W8A8) != 0
    }

    fn supports_hc_out_act(&mut self) -> bool {
        (self.moe_caps & (HC_CAP_CHAIN | HC_CAP_OUT_ACT)) == (HC_CAP_CHAIN | HC_CAP_OUT_ACT)
    }

    fn supports_gemm_swiglu(&mut self) -> bool {
        (self.moe_caps & CAP_GEMM_SWIGLU) != 0
    }

    fn supports_moe_ffn_gather_rows(&mut self) -> bool {
        (self.moe_caps & (MOE_CAP_FFN | MOE_CAP_GATHER_ROWS)) == (MOE_CAP_FFN | MOE_CAP_GATHER_ROWS)
    }

    fn supports_attn(&mut self) -> bool {
        (self.moe_caps & CAP_ATTN) != 0
    }

    fn supports_attn_v2(&mut self) -> bool {
        (self.moe_caps & (CAP_ATTN | CAP_ATTN_V2)) == (CAP_ATTN | CAP_ATTN_V2)
    }

    fn supports_dsa(&mut self) -> bool {
        (self.moe_caps & CAP_DSA) != 0
    }

    fn supports_dsa_stream(&mut self) -> bool {
        (self.moe_caps & (CAP_DSA | crate::CAP_DSA_STREAM)) == (CAP_DSA | crate::CAP_DSA_STREAM)
    }

    fn supports_nemo_mxfp4_moe(&mut self) -> bool {
        (self.moe_caps & crate::CAP_NEMO_MXFP4_MOE) != 0
    }

    fn nemo_mxfp4_moe(
        &mut self,
        session: usize,
        p: &crate::NemoMxfp4Args,
    ) -> Result<GemmStats, String> {
        self.vdraft = None;
        let t0 = Instant::now();
        if (self.moe_caps & crate::CAP_NEMO_MXFP4_MOE) == 0 {
            return Err("oxn: nemo_mxfp4_moe unsupported by backend".into());
        }
        if session >= self.sessions.len() {
            return Err(format!(
                "NEMO_MOE_ARGS: session {session} out of range (have {})",
                self.sessions.len()
            ));
        }
        p.try_to_wire_args()?;
        let tab = &self.sessions[session];
        let x_elem = if (p.flags & crate::NEMO_MOE_F_X_FP16) != 0 {
            2u64
        } else {
            4u64
        };
        let lens = [
            (p.x_slot, p.x_off, (p.n_x as u64) * (p.k as u64) * x_elem),
            (p.y_slot, p.y_off, (p.n_y as u64) * (p.k as u64) * 4u64),
            (
                p.d_slot,
                p.d_off,
                (p.e as u64) * size_of::<crate::NemoMxfp4Desc>() as u64,
            ),
            (
                p.r_slot,
                p.r_off,
                (p.total_r as u64) * size_of::<crate::NemoMxfp4Route>() as u64,
            ),
        ];
        for (slot, off, need) in lens {
            if slot as usize >= tab.len() || tab[slot as usize].len == 0 {
                return Err(format!("NEMO_MOE_ARGS: unmapped slot {slot}"));
            }
            if (off & 127) != 0 {
                return Err(format!("NEMO_MOE_ARGS: unaligned offset {off}"));
            }
            let cap = tab[slot as usize].len as u64;
            if (off as u64) > cap || need > cap - (off as u64) {
                return Err(format!("NEMO_MOE_ARGS: slot {slot} out of bounds"));
            }
        }
        let overlaps = |s0: u32, o0: u32, n0: u64, s1: u32, o1: u32, n1: u64| {
            s0 == s1
                && n0 > 0
                && n1 > 0
                && (o0 as u64) < (o1 as u64) + n1
                && (o1 as u64) < (o0 as u64) + n0
        };
        for &(s, o, n) in &[lens[0], lens[2], lens[3]] {
            if overlaps(lens[1].0, lens[1].1, lens[1].2, s, o, n) {
                return Err("NEMO_MOE_ARGS: output Y overlaps input buffer".into());
            }
        }
        let vtcm_min = crate::nemo_mxfp4_vtcm_min(p.k, p.ff);
        if (self.vtcm as u64) < vtcm_min {
            return Err(format!(
                "GEMM_VTCM_CAP: vtcm {} below minimum {vtcm_min}",
                self.vtcm
            ));
        }
        if self.validating {
            return Ok(GemmStats::default());
        }
        const LUT: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
        let mx_deq = |e: u8, code: u8| -> f32 {
            if e == 255 || code == 8 {
                return 0.0;
            }
            let sc = f32::from_bits(match e {
                0 => 1 << 21,
                1 => 1 << 22,
                _ => ((e - 1) as u32) << 23,
            });
            LUT[(code & 15) as usize] as f32 * sc
        };
        let relu2 = |x: f32| -> f32 {
            if x <= 0.0 {
                0.0
            } else {
                let u = (16.0 * (x / 16.0).tanh()).max(0.0);
                u * u
            }
        };
        let mat_bytes = crate::nemo_mxfp4_matrix_bytes(p.k, p.ff);
        let k = p.k as usize;
        let ff = p.ff as usize;
        let nb1 = k / 32;
        let nb2 = ff / 32;
        let is_x_fp16 = (p.flags & crate::NEMO_MOE_F_X_FP16) != 0;
        let is_accum = (p.flags & crate::NEMO_MOE_F_Y_ACCUM) != 0;
        let is_w2_tr = (p.flags & crate::NEMO_MOE_F_W2_TRANSPOSED) != 0;

        // SAFETY: all four ranges were checked against mapped session slots above.
        let (x_ptr, y_ptr, d_ptr, r_ptr) = unsafe {
            (
                tab[p.x_slot as usize].ptr.add(p.x_off as usize),
                tab[p.y_slot as usize].ptr.add(p.y_off as usize),
                tab[p.d_slot as usize].ptr.add(p.d_off as usize),
                tab[p.r_slot as usize].ptr.add(p.r_off as usize),
            )
        };
        let mut descs = vec![crate::NemoMxfp4Desc::default(); p.e as usize];
        unsafe {
            std::ptr::copy_nonoverlapping(
                d_ptr,
                descs.as_mut_ptr().cast::<u8>(),
                descs.len() * size_of::<crate::NemoMxfp4Desc>(),
            );
        }
        let r_total_bytes = lens[3].2 as usize;
        let r_bytes = unsafe { std::slice::from_raw_parts(r_ptr, r_total_bytes) };
        for d in &descs {
            if d.reserved != [0, 0] || d.m_rows == 0 || d.m_rows > p.total_r {
                return Err("NEMO_MOE_KERNEL: bad descriptor".into());
            }
            for (ws, wo) in [(d.w1_slot, d.w1_off), (d.w2_slot, d.w2_off)] {
                if ws as usize >= tab.len() || tab[ws as usize].len == 0 || (wo & 127) != 0 {
                    return Err("NEMO_MOE_KERNEL: bad weight slot/align".into());
                }
                let cap = tab[ws as usize].len as u64;
                if (wo as u64) > cap || mat_bytes > cap - (wo as u64) {
                    return Err("NEMO_MOE_KERNEL: weight out of bounds".into());
                }
                if overlaps(lens[1].0, lens[1].1, lens[1].2, ws, wo, mat_bytes) {
                    return Err("NEMO_MOE_KERNEL: output Y overlaps weight".into());
                }
            }
            if (d.route_off & 15) != 0 {
                return Err("NEMO_MOE_KERNEL: unaligned route_off".into());
            }
            let r_need = (d.m_rows as u64) * size_of::<crate::NemoMxfp4Route>() as u64;
            if (d.route_off as u64) > lens[3].2 || r_need > lens[3].2 - (d.route_off as u64) {
                return Err("NEMO_MOE_KERNEL: route range out of bounds".into());
            }
        }
        let mut h = vec![0f32; ff];
        let mut x_row = vec![0f32; k];
        let mut total_steps = 0u32;
        for d in &descs {
            let w1 = unsafe {
                std::slice::from_raw_parts(
                    tab[d.w1_slot as usize].ptr.add(d.w1_off as usize),
                    mat_bytes as usize,
                )
            };
            let w2 = unsafe {
                std::slice::from_raw_parts(
                    tab[d.w2_slot as usize].ptr.add(d.w2_off as usize),
                    mat_bytes as usize,
                )
            };
            let mut routes = vec![crate::NemoMxfp4Route::default(); d.m_rows as usize];
            unsafe {
                std::ptr::copy_nonoverlapping(
                    r_bytes.as_ptr().add(d.route_off as usize),
                    routes.as_mut_ptr().cast::<u8>(),
                    routes.len() * size_of::<crate::NemoMxfp4Route>(),
                );
            }
            for rt in &routes {
                if rt.reserved != 0
                    || rt.src_idx >= p.n_x
                    || rt.dst_idx >= p.n_y
                    || !rt.weight.is_finite()
                {
                    return Err("NEMO_MOE_KERNEL: invalid route".into());
                }
                if is_x_fp16 {
                    let s = unsafe {
                        std::slice::from_raw_parts(
                            x_ptr.cast::<u16>().add(rt.src_idx as usize * k),
                            k,
                        )
                    };
                    for (dst, &bits) in x_row.iter_mut().zip(s) {
                        *dst = crate::tiles::half_to_f32(bits);
                    }
                } else {
                    let s = unsafe {
                        std::slice::from_raw_parts(
                            x_ptr.cast::<f32>().add(rt.src_idx as usize * k),
                            k,
                        )
                    };
                    x_row.copy_from_slice(s);
                }
                for (f, hf) in h.iter_mut().enumerate() {
                    let mut acc = 0f32;
                    let row = &w1[f * nb1 * 17..];
                    for b in 0..nb1 {
                        let blk = &row[b * 17..];
                        for j in 0..32 {
                            let nib = (blk[1 + j % 16] >> (4 * (j / 16))) & 15;
                            acc += mx_deq(blk[0], nib) * x_row[b * 32 + j];
                        }
                    }
                    *hf = relu2(acc);
                }
                let y_dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        y_ptr.cast::<f32>().add(rt.dst_idx as usize * k),
                        k,
                    )
                };
                for (o, yo) in y_dst.iter_mut().enumerate() {
                    let mut acc = 0f32;
                    if is_w2_tr {
                        let (scales, codes) = w2.split_at(nb2 * k);
                        for b in 0..nb2 {
                            let e = scales[b * k + o];
                            if e <= 252 && h[b * 32..][..32].iter().all(|&v| v == 0.) {
                                continue;
                            }
                            for j in 0..32 {
                                let byte = codes[(b * 32 + j) * (k / 2) + (o / 32) * 16 + (o % 16)];
                                let nib = (byte >> (4 * ((o / 16) % 2))) & 15;
                                acc += mx_deq(e, nib) * h[b * 32 + j];
                            }
                        }
                    } else {
                        let row = &w2[o * nb2 * 17..];
                        for b in 0..nb2 {
                            let blk = &row[b * 17..];
                            for j in 0..32 {
                                let nib = (blk[1 + j % 16] >> (4 * (j / 16))) & 15;
                                acc += mx_deq(blk[0], nib) * h[b * 32 + j];
                            }
                        }
                    }
                    let val = rt.weight * acc;
                    if is_accum {
                        *yo += val;
                    } else {
                        *yo = val;
                    }
                }
                total_steps += 1;
            }
        }
        Ok(GemmStats {
            wall_s: t0.elapsed().as_secs_f64(),
            dsp_us: t0.elapsed().as_micros().min(u32::MAX as u128) as u32,
            steps: total_steps,
            ..Default::default()
        })
    }

    fn cert_int(&mut self, x: u32, y: u32, blocks: u32) -> Result<(), String> {
        use crate::hmx_cert::*;
        let n = blocks as usize;
        if self.moe_caps & crate::CAP_CERT_INT == 0 || !(1..=MAX_BLOCKS).contains(&n) || x == y {
            return Err("invalid integer command".into());
        }
        let a = self.sessions[0]
            .get(x as usize)
            .filter(|s| s.len >= n * RECORD)
            .ok_or("invalid integer input")?;
        let b = self.sessions[0]
            .get(y as usize)
            .filter(|s| s.len >= n * DOTS * 4)
            .ok_or("invalid integer output")?;
        self.vdraft = None;
        // SAFETY: distinct live aligned emulator allocations with checked extents.
        unsafe {
            emulate(
                std::slice::from_raw_parts(a.ptr, n * RECORD),
                std::slice::from_raw_parts_mut(b.ptr.cast(), n * DOTS),
            )
        }
        Ok(())
    }

    fn supports_vtcm_draft(&mut self) -> bool {
        (self.moe_caps & CAP_VTCM_DRAFT) != 0
    }

    fn supports_nemo_gdp(&mut self) -> bool {
        (self.moe_caps & crate::CAP_NEMO_GDP) != 0
    }

    fn supports_w8a8_xu8(&mut self) -> bool {
        self.moe_caps & crate::CAP_W8A8_XU8 != 0
    }

    fn supports_w8a8_relu2(&mut self) -> bool {
        let required = crate::CAP_GEMM_W8A8 | crate::CAP_W8A8_RELU2;
        self.moe_caps & required == required
    }

    fn supports_w8a8_swiglu(&mut self) -> bool {
        (self.moe_caps & (CAP_GEMM_W8A8 | CAP_W8A8_SWIGLU)) == (CAP_GEMM_W8A8 | CAP_W8A8_SWIGLU)
    }

    fn supports_moe_w4a8_grouped(&mut self) -> bool {
        self.supports_moe_ffn_w4a8()
    }

    fn supports_moe_ffn_w4a8(&mut self) -> bool {
        (self.moe_caps & (MOE_CAP_FFN | CAP_W4A8_MOE)) == (MOE_CAP_FFN | CAP_W4A8_MOE)
    }

    fn set_resmode(&mut self, session: usize, hold: bool) -> Result<(), String> {
        if session >= self.sessions.len() {
            return Err(format!(
                "set_resmode: session {session} out of range (have {})",
                self.sessions.len()
            ));
        }
        if !hold {
            self.vdraft = None;
        }
        Ok(())
    }

    fn set_hmxclk(&mut self, session: usize, _enable: bool) -> Result<u32, String> {
        if session >= self.sessions.len() {
            return Err(format!(
                "set_hmxclk: session {session} out of range (have {})",
                self.sessions.len()
            ));
        }
        Ok(0)
    }

    fn free_last(&mut self, buf: Buf) -> Result<(), String> {
        let tab = self
            .sessions
            .get_mut(buf.session as usize)
            .ok_or_else(|| format!("free_last: session {} out of range", buf.session))?;
        if tab.is_empty() || buf.slot as usize != tab.len() - 1 {
            return Err(format!("free_last: slot {} is not top slot", buf.slot));
        }
        let s = tab.pop().unwrap();
        // SAFETY: `s.ptr` was allocated by `alloc_zeroed` with `(s.len, ALIGN)` in `Emu::alloc`.
        unsafe { dealloc(s.ptr, Layout::from_size_align(s.len, ALIGN).unwrap()) };
        Ok(())
    }

    #[expect(clippy::manual_is_multiple_of)]
    fn hc_chain(&mut self, session: usize, a: &HcChainArgs) -> Result<GemmStats, String> {
        self.vdraft = None;
        let t0 = Instant::now();
        if (self.moe_caps & HC_CAP_CHAIN) == 0 {
            return Err("oxn: hc_chain unsupported by backend".into());
        }
        if session >= self.sessions.len() {
            return Err(format!(
                "HC_SESSION: session {session} out of range (have {})",
                self.sessions.len()
            ));
        }
        if a.r_tot == 0
            || a.r_tot > 2048
            || a.k == 0
            || a.k % 32 != 0
            || a.k > 16384
            || a.m == 0
            || a.m % 32 != 0
            || a.m > HC_MAX_M
            || a.o == 0
            || a.o % 32 != 0
            || a.o > 65536
        {
            return Err(format!(
                "HC_DIMS: invalid dims r_tot={} K={} M={} O={}",
                a.r_tot, a.k, a.m, a.o
            ));
        }
        let scale = f32::from_bits(a.scale_f32_bits);
        if !scale.is_finite() {
            return Err(format!(
                "HC_DIMS: nonfinite scale bits 0x{:08x}",
                a.scale_f32_bits
            ));
        }
        if (a.flags & !HC_F_KNOWN) != 0 {
            return Err(format!("HC_FLAGS: unknown flag bits 0x{:x}", a.flags));
        }
        let pre_gated = (a.flags & HC_F_PRE_GATED) != 0;
        let swiglu = (a.flags & HC_F_SWIGLU) != 0;
        let out_act = (a.flags & HC_F_OUT_ACT) != 0;
        if pre_gated && swiglu {
            return Err("HC_FLAGS: HC_F_PRE_GATED and HC_F_SWIGLU are mutually exclusive".into());
        }
        if pre_gated && (self.moe_caps & HC_CAP_PRE_GATED) == 0 {
            return Err("HC_FLAGS: HC_F_PRE_GATED unsupported by skeleton".into());
        }
        if swiglu && (self.moe_caps & HC_CAP_SWIGLU) == 0 {
            return Err("HC_FLAGS: HC_F_SWIGLU unsupported by skeleton".into());
        }
        if out_act && (self.moe_caps & HC_CAP_OUT_ACT) == 0 {
            return Err("HC_FLAGS: HC_F_OUT_ACT unsupported by skeleton".into());
        }
        if pre_gated && (a.k != a.o || a.o % 128 != 0) {
            return Err(format!(
                "HC_DIMS: HC_F_PRE_GATED requires K == O and O % 128 == 0 (K={} O={})",
                a.k, a.o
            ));
        }

        let tab = &self.sessions[session];
        let (r_tot, k, m, o) = (a.r_tot as usize, a.k as usize, a.m as usize, a.o as usize);
        let t = r_tot * 32;
        let (nkt, nmt, not) = (k / 32, m / 32, o / 32);
        let wd_nmt = if swiglu { 2 * nmt } else { nmt };
        let y_not = if pre_gated { not / 4 } else { not };
        let len = [
            (r_tot * nkt * 2048) as u64,
            (wd_nmt * nkt * W8_TILE_BYTES) as u64,
            (not * nmt * W8_TILE_BYTES) as u64,
            (r_tot * y_not * 2048) as u64,
        ];
        let slot = [a.x_slot, a.wd_slot, a.wu_slot, a.y_slot];
        let off = [
            a.x_off as u64,
            a.wd_off as u64,
            a.wu_off as u64,
            a.y_off as u64,
        ];
        let names = ["X", "WD", "WU", "Y"];
        for i in 0..4 {
            let s = slot[i] as usize;
            if s >= tab.len() {
                return Err(format!("HC_SLOT_{}: slot {} not mapped", names[i], slot[i]));
            }
            if off[i] % 128 != 0 {
                return Err(format!(
                    "HC_ALIGN: {} offset {} not 128B aligned",
                    names[i], off[i]
                ));
            }
            let cap = tab[s].len as u64;
            if off[i] + len[i] > cap {
                return Err(format!(
                    "HC_BOUNDS_{}: {} + {} bytes past slot len {}",
                    names[i], off[i], len[i], cap
                ));
            }
        }
        for i in 0..3 {
            if slot[i] == slot[3] && off[i] < off[3] + len[3] && off[3] < off[i] + len[i] {
                return Err(format!("HC_OVERLAP: Y overlaps {}", names[i]));
            }
        }
        let au2048 = |v: u64| (v + 2047) & !2047;
        let min_vtcm = if pre_gated {
            let hdr = 2048 + au2048(nmt as u64 * 2048) + au2048(nkt as u64 * 2048);
            let s1 = 2 * (au2048(nkt as u64 * W8_TILE_BYTES as u64) + au2048(nkt as u64 * 2048));
            let s3 = 2
                * (au2048(4 * nmt as u64 * W8_TILE_BYTES as u64)
                    + au2048(4 * nmt as u64 * 2048)
                    + au2048(4 * 2048)
                    + au2048(2048));
            hdr + s1.max(s3)
        } else {
            let lo_nmt = if swiglu { 2 * nmt } else { nmt } as u64;
            let hdr = 2048 + au2048(lo_nmt * 2048);
            let s1 = au2048(nkt as u64 * 2048)
                + 2 * (au2048(nkt as u64 * W8_TILE_BYTES as u64) + au2048(nkt as u64 * 2048));
            let s3 =
                2 * (au2048(nmt as u64 * W8_TILE_BYTES as u64) + au2048(nmt as u64 * 2048) + 2048);
            hdr + s1.max(s3)
        };
        if (self.vtcm as u64) < min_vtcm {
            return Err(format!(
                "HC_VTCM_CAP: VTCM {} below minimum {} bytes",
                self.vtcm, min_vtcm
            ));
        }

        if self.validating {
            return Ok(GemmStats::default());
        }

        // Decode X [T, K] from fp16 tiles
        let mut x = vec![0f32; t * k];
        {
            let xb = unsafe {
                std::slice::from_raw_parts(
                    tab[a.x_slot as usize].ptr.add(off[0] as usize),
                    len[0] as usize,
                )
            };
            for row in 0..t {
                for kk in 0..k {
                    let tile = (row / 32) * nkt + kk / 32;
                    let pos = (tile * TILE_ELMS + tile_idx(row, kk)) * 2;
                    x[row * k + kk] = half_to_f32(u16_at(xb, pos));
                }
            }
        }
        // Decode W_down [wd_rows, K] from W8 tiles (`2*M` rows for SwiGLU gate||up, `M` otherwise)
        let wd_rows = if swiglu { 2 * m } else { m };
        let mut wd = vec![0f32; wd_rows * k];
        {
            let wb = unsafe {
                std::slice::from_raw_parts(
                    tab[a.wd_slot as usize].ptr.add(off[1] as usize),
                    len[1] as usize,
                )
            };
            for mm in 0..wd_rows {
                for kk in 0..k {
                    let tile = (mm / 32) * nkt + kk / 32;
                    let rec = tile * W8_TILE_BYTES;
                    let q = wb[rec + tile_idx(kk, mm)] as i8;
                    let s = half_to_f32(u16_at(wb, rec + W8_SCALE_OFF + 2 * (mm % 32)));
                    wd[mm * k + kk] = s * q as f32;
                }
            }
        }
        // Decode W_up / W_down_shexp [O, M] from W8 tiles
        let mut wu = vec![0f32; o * m];
        {
            let wb = unsafe {
                std::slice::from_raw_parts(
                    tab[a.wu_slot as usize].ptr.add(off[2] as usize),
                    len[2] as usize,
                )
            };
            for oo in 0..o {
                for mm in 0..m {
                    let tile = (oo / 32) * nmt + mm / 32;
                    let rec = tile * W8_TILE_BYTES;
                    let q = wb[rec + tile_idx(mm, oo)] as i8;
                    let s = half_to_f32(u16_at(wb, rec + W8_SCALE_OFF + 2 * (oo % 32)));
                    wu[oo * m + mm] = s * q as f32;
                }
            }
        }

        // Stage 1 + 2: compute lo [T, M] in fp16 domain
        let mut lo = vec![0f32; t * m];
        if swiglu {
            for row in 0..t {
                let xr = &x[row * k..(row + 1) * k];
                for mm in 0..m {
                    let wgr = &wd[mm * k..(mm + 1) * k];
                    let wur = &wd[(m + mm) * k..(m + mm + 1) * k];
                    let mut ga = 0f32;
                    let mut ua = 0f32;
                    for kk in 0..k {
                        ga += xr[kk] * wgr[kk];
                        ua += xr[kk] * wur[kk];
                    }
                    let gh = half_to_f32(f32_to_half(ga));
                    let uh = half_to_f32(f32_to_half(ua));
                    let sig = 1.0f32 / (1.0f32 + (-gh).exp());
                    lo[row * m + mm] = half_to_f32(f32_to_half(gh * sig * uh));
                }
            }
        } else {
            for row in 0..t {
                let xr = &x[row * k..(row + 1) * k];
                for mm in 0..m {
                    let wr = &wd[mm * k..(mm + 1) * k];
                    let mut acc = 0f32;
                    for kk in 0..k {
                        acc += xr[kk] * wr[kk];
                    }
                    let raw_h = half_to_f32(f32_to_half(acc));
                    let g = scale * raw_h;
                    let sig = 1.0f32 / (1.0f32 + (-g).exp());
                    lo[row * m + mm] = half_to_f32(f32_to_half(g * sig));
                }
            }
        }

        // Stage 3: write Y in ycol=1 ([ot][rt]) or HC_F_OUT_ACT ([rt][ot]) fp16 tiles
        let yb = tab[a.y_slot as usize].ptr;
        if pre_gated {
            let embd = o / 4;
            for row in 0..t {
                let lr = &lo[row * m..(row + 1) * m];
                let xr = &x[row * k..(row + 1) * k];
                for d in 0..embd {
                    let mut sum = 0f32;
                    for s in 0..4 {
                        let oo = s * embd + d;
                        let wr = &wu[oo * m..(oo + 1) * m];
                        let mut gate_acc = 0f32;
                        for mm in 0..m {
                            gate_acc += lr[mm] * wr[mm];
                        }
                        let gate_h = half_to_f32(f32_to_half(gate_acc));
                        let sig = 1.0f32 / (1.0f32 + (-gate_h).exp());
                        sum += xr[oo] * sig;
                    }
                    let yh = f32_to_half(0.25f32 * sum);
                    let tile = if out_act {
                        (row / 32) * y_not + d / 32
                    } else {
                        (d / 32) * r_tot + row / 32
                    };
                    let pos = off[3] as usize + (tile * TILE_ELMS + tile_idx(row, d)) * 2;
                    let bytes = yh.to_le_bytes();
                    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), yb.add(pos), 2) };
                }
            }
        } else {
            for row in 0..t {
                let lr = &lo[row * m..(row + 1) * m];
                for oo in 0..o {
                    let wr = &wu[oo * m..(oo + 1) * m];
                    let mut acc = 0f32;
                    for mm in 0..m {
                        acc += lr[mm] * wr[mm];
                    }
                    let yh = f32_to_half(acc);
                    let tile = if out_act {
                        (row / 32) * y_not + oo / 32
                    } else {
                        (oo / 32) * r_tot + row / 32
                    };
                    let pos = off[3] as usize + (tile * TILE_ELMS + tile_idx(row, oo)) * 2;
                    let bytes = yh.to_le_bytes();
                    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), yb.add(pos), 2) };
                }
            }
        }

        Ok(GemmStats {
            wall_s: t0.elapsed().as_secs_f64(),
            ..Default::default()
        })
    }

    #[expect(
        clippy::chunks_exact_to_as_chunks,
        clippy::manual_checked_ops,
        clippy::manual_is_multiple_of
    )]
    fn moe_ffn(&mut self, session: usize, m: &MoeFfnArgs) -> Result<GemmStats, String> {
        self.vdraft = None;
        let t0 = Instant::now();
        if (self.moe_caps & MOE_CAP_FFN) == 0 {
            return Err("oxn: moe_ffn unsupported by backend".into());
        }
        if session >= self.sessions.len() {
            return Err(format!(
                "MOE_SESSION: session {session} out of range (have {})",
                self.sessions.len()
            ));
        }
        let kind_ok = |k: u32| {
            matches!(
                k,
                MOE_KIND_LUT4_IQ4_XS
                    | MOE_KIND_LUT4_IQ3_S
                    | MOE_KIND_LUT4_IQ3_XXS
                    | MOE_KIND_Q4K_8X8
                    | MOE_KIND_Q5K_8X8
                    | MOE_KIND_Q6K_8X8
                    | MOE_KIND_W4A8
                    | crate::MOE_KIND_W4A8_GROUPED
            )
        };
        let is_w4a8 = crate::moe_is_w4a8(m.gate_kind) || crate::moe_is_w4a8(m.down_kind);
        let dim_align = if is_w4a8 { 64 } else { 256 };
        if m.k == 0
            || m.k % dim_align != 0
            || m.k > 4096
            || m.ff == 0
            || m.ff % dim_align != 0
            || m.ff > 4096
            || m.experts == 0
            || m.experts > 256
            || !kind_ok(m.gate_kind)
            || !kind_ok(m.down_kind)
            || (is_w4a8 && m.gate_kind != m.down_kind)
            || (m.flags & crate::MOE_F_YCOL != 0 && m.flags & MOE_F_GATE_ONLY != 0)
            || (m.flags & !MOE_F_KNOWN) != 0
        {
            return Err("MOE_DIMS: invalid moe_ffn dimensions, kinds, or flags".into());
        }
        if is_w4a8 && (self.moe_caps & CAP_W4A8_MOE) == 0 {
            return Err("MOE_DIMS: MOE_KIND_W4A8 unsupported by skeleton".into());
        }
        if (m.gate_kind == MOE_KIND_Q6K_8X8 || m.down_kind == MOE_KIND_Q6K_8X8)
            && (self.moe_caps & MOE_CAP_Q6K_8X8) == 0
        {
            return Err("MOE_DIMS: MOE_KIND_Q6K_8X8 unsupported by skeleton".into());
        }
        let per_expert_wslot = (m.flags & MOE_F_PER_EXPERT_WSLOT) != 0;
        if per_expert_wslot && (self.moe_caps & MOE_CAP_PER_EXPERT_WSLOT) == 0 {
            return Err("MOE_FLAGS: MOE_F_PER_EXPERT_WSLOT unsupported by skeleton".into());
        }
        let gather_rows = (m.flags & MOE_F_GATHER_ROWS) != 0;
        if gather_rows && (self.moe_caps & MOE_CAP_GATHER_ROWS) == 0 {
            return Err("MOE_FLAGS: MOE_F_GATHER_ROWS unsupported by skeleton".into());
        }
        let vtcm_min = moe_ffn_vtcm_min(m.k, m.ff, m.gate_kind, m.down_kind, m.flags);
        if self.vtcm < (4 << 20) || (self.vtcm as u64) < vtcm_min {
            return Err(format!(
                "MOE_VTCM_CAP: VTCM {} below required {} bytes",
                self.vtcm,
                vtcm_min.max(4 << 20)
            ));
        }
        let tab = &self.sessions[session];
        let operands = [
            ("X", m.x_slot, m.x_off),
            ("W", m.w_slot, m.w_off),
            ("Y", m.y_slot, m.y_off),
            ("D", m.d_slot, m.d_off),
        ];
        for (name, slot, off) in operands {
            let s = slot as usize;
            if s >= tab.len() {
                return Err(format!("MOE_SLOT_{name}: slot {slot} not mapped"));
            }
            if off % 128 != 0 {
                return Err(format!("MOE_ALIGN: {name} offset {off} not 128B aligned"));
            }
            if (off as usize) > tab[s].len {
                return Err(format!(
                    "MOE_BOUNDS_{name}: offset {off} past slot len {}",
                    tab[s].len
                ));
            }
        }
        let desc_bytes = m.experts as usize * std::mem::size_of::<MoeDesc>();
        let d_cap = tab[m.d_slot as usize].len - m.d_off as usize;
        if desc_bytes > d_cap {
            return Err(format!(
                "MOE_BOUNDS_D: {desc_bytes} descriptor bytes exceed remaining {d_cap}"
            ));
        }

        let gate_only = (m.flags & MOE_F_GATE_ONLY) != 0;
        let gate_mat_bytes = moe_matrix_bytes(m.gate_kind, m.ff, m.k);
        let down_mat_bytes = moe_matrix_bytes(m.down_kind, m.k, m.ff);
        let exp_w_bytes = if gate_only {
            gate_mat_bytes
        } else {
            2 * gate_mat_bytes + down_mat_bytes
        };
        let nkt_k = (m.k / 32) as usize;
        let nkt_ff = (m.ff / 32) as usize;
        let x_cap = tab[m.x_slot as usize].len - m.x_off as usize;
        let w_cap = tab[m.w_slot as usize].len - m.w_off as usize;
        let y_cap = tab[m.y_slot as usize].len - m.y_off as usize;

        // Read descriptors and validate every expert upfront (mirroring `oxn_moe_ffn_run`).
        let descs: Vec<MoeDesc> = (0..m.experts as usize)
            .map(|i| unsafe {
                let p = tab[m.d_slot as usize]
                    .ptr
                    .add(m.d_off as usize + i * std::mem::size_of::<MoeDesc>())
                    as *const MoeDesc;
                std::ptr::read_unaligned(p)
            })
            .collect();

        let row_bytes = 2 * m.k as usize;
        let max_tok = if row_bytes > 0 { x_cap / row_bytes } else { 0 };
        for (ei, &d) in descs.iter().enumerate() {
            let r_tiles = d.r_tiles_val(m.flags) as usize;
            if r_tiles == 0 || r_tiles > 16 || ((d.w_off | d.y_off) & 127) != 0 {
                return Err(format!("MOE_DESC: invalid descriptor {ei}: {d:?}"));
            }
            let y_sz = r_tiles * if gate_only { nkt_ff } else { nkt_k } * 2048;
            if d.y_off as usize + y_sz > y_cap {
                return Err(format!("MOE_DESC_BOUNDS: expert {ei} Y out of bounds"));
            }
            if gather_rows {
                let idx_sz = r_tiles * 64;
                if (d.x_off & 63) != 0
                    || (d.x_off as usize) < desc_bytes
                    || d.x_off as usize + idx_sz > d_cap
                {
                    return Err(format!(
                        "MOE_DESC_GATHER: expert {ei} tok_idx offset {} / len {idx_sz} invalid (desc_bytes={desc_bytes}, d_cap={d_cap})",
                        d.x_off
                    ));
                }
                let n_rows = r_tiles * 32;
                for ri in 0..n_rows {
                    let idx = unsafe {
                        let p = tab[m.d_slot as usize]
                            .ptr
                            .add(m.d_off as usize + d.x_off as usize + ri * 2);
                        u16::from_le_bytes([*p, *p.add(1)])
                    };
                    if idx != MOE_GATHER_PAD && (idx as usize) >= max_tok {
                        return Err(format!(
                            "MOE_DESC_GATHER_IDX: expert {ei} row {ri} tok_idx {idx} >= max_tok {max_tok}"
                        ));
                    }
                }
            } else {
                let x_sz = r_tiles * nkt_k * 2048;
                if (d.x_off & 127) != 0 || d.x_off as usize + x_sz > x_cap {
                    return Err(format!("MOE_DESC_BOUNDS: expert {ei} X out of bounds"));
                }
            }
            if per_expert_wslot {
                let ws = d.w_slot_val(m.flags, m.w_slot) as usize;
                if ws >= tab.len() || d.w_off as usize + exp_w_bytes > tab[ws].len {
                    return Err(format!(
                        "MOE_DESC_WSLOT: expert {ei} w_slot={ws} w_off={} len={exp_w_bytes} out of bounds",
                        d.w_off
                    ));
                }
            } else if d.w_off as usize + exp_w_bytes > w_cap {
                return Err(format!("MOE_DESC_BOUNDS: expert {ei} W out of bounds"));
            }
        }

        if self.validating {
            return Ok(GemmStats::default());
        }

        let x_base = unsafe { tab[m.x_slot as usize].ptr.add(m.x_off as usize) };
        let d_base = unsafe { tab[m.d_slot as usize].ptr.add(m.d_off as usize) };
        let y_base = unsafe { tab[m.y_slot as usize].ptr.add(m.y_off as usize) };
        let exact_kquant = matches!(
            m.gate_kind,
            MOE_KIND_Q4K_8X8 | MOE_KIND_Q5K_8X8 | MOE_KIND_Q6K_8X8
        ) && matches!(
            m.down_kind,
            MOE_KIND_Q4K_8X8 | MOE_KIND_Q5K_8X8 | MOE_KIND_Q6K_8X8
        );
        let k_dim = m.k as usize;
        let ff_dim = m.ff as usize;

        for &d in &descs {
            let r_tiles = d.r_tiles_val(m.flags) as usize;
            let w_ptr = if per_expert_wslot {
                let ws = d.w_slot_val(m.flags, m.w_slot) as usize;
                unsafe { tab[ws].ptr.add(d.w_off as usize) }
            } else {
                unsafe {
                    tab[m.w_slot as usize]
                        .ptr
                        .add(m.w_off as usize + d.w_off as usize)
                }
            };
            if is_w4a8 {
                // Exact Wave 12 W4A8 INT8xINT4 HMX emulation:
                // 1) per-row symmetric int8 activation quantization (matching HVX 126.9/amax FP16-floor scale)
                // 2) exact int32 dot against unpacked int4 weights + f32 scale -> fp16
                // 3) SwiGLU -> per-row int8 quantization -> Down int32 dot -> fp16 HMX tiles.
                let t_rows = r_tiles * 32;
                let mut x_f32 = vec![0f32; t_rows * k_dim];
                if gather_rows {
                    let idx_bytes = unsafe {
                        std::slice::from_raw_parts(d_base.add(d.x_off as usize), t_rows * 2)
                    };
                    let xb = unsafe { std::slice::from_raw_parts(x_base, x_cap) };
                    for row in 0..t_rows {
                        let tok = u16::from_le_bytes([idx_bytes[2 * row], idx_bytes[2 * row + 1]]);
                        if tok == MOE_GATHER_PAD {
                            continue;
                        }
                        let src_off = tok as usize * row_bytes;
                        for kk in 0..k_dim {
                            x_f32[row * k_dim + kk] = half_to_f32(u16_at(xb, src_off + 2 * kk));
                        }
                    }
                } else {
                    let xb = unsafe {
                        std::slice::from_raw_parts(
                            x_base.add(d.x_off as usize),
                            r_tiles * nkt_k * 2048,
                        )
                    };
                    for row in 0..t_rows {
                        for kk in 0..k_dim {
                            let tile = (row / 32) * nkt_k + kk / 32;
                            let pos = (tile * TILE_ELMS + tile_idx(row, kk)) * 2;
                            x_f32[row * k_dim + kk] = half_to_f32(u16_at(xb, pos));
                        }
                    }
                }

                let quant_rows_i8 =
                    |mat: &[f32], rows: usize, cols: usize| -> (Vec<i8>, Vec<f32>) {
                        let mut q = vec![0i8; rows * cols];
                        let mut sc = vec![0f32; rows];
                        for r in 0..rows {
                            let row = &mat[r * cols..(r + 1) * cols];
                            let amax = row.iter().fold(0f32, |m, &v| m.max(v.abs()));
                            if amax > 1e-30 {
                                let inv_s = (126.9f32 / amax).min(65000.0f32);
                                let u = inv_s.to_bits();
                                let exp = ((u >> 23) & 0xff) as i32 - 127 + 15;
                                let man = (u >> 13) & 0x3ff;
                                let ih = if exp <= 0 {
                                    0u16
                                } else if exp >= 31 {
                                    0x7bffu16
                                } else {
                                    (((exp as u32) << 10) | man) as u16
                                };
                                let ih_f = half_to_f32(ih);
                                if ih_f > 0.0 {
                                    sc[r] = 1.0f32 / ih_f;
                                    for c in 0..cols {
                                        let qi = (row[c] * ih_f + 128.5f32) as i32;
                                        q[r * cols + c] = (qi.clamp(1, 255) - 128) as i8;
                                    }
                                }
                            }
                        }
                        (q, sc)
                    };
                let unpack_w4 = |blob: &[u8], o: usize, k: usize| -> (Vec<i8>, Vec<f32>) {
                    let nkt = k / 32;
                    let group = m.gate_kind == crate::MOE_KIND_W4A8_GROUPED;
                    let size = crate::moe_w4_group(k as u32) as usize;
                    let bytes = if group { 512 + (32 / size) * 128 } else { 512 };
                    let nib_b = nkt * bytes;
                    let strip_b = nib_b + 256;
                    let mut wq = vec![0i8; o * k];
                    let mut ws = vec![0f32; o];
                    for ot in 0..o / 32 {
                        let strip = &blob[ot * strip_b..(ot + 1) * strip_b];
                        for nl in 0..32 {
                            let row = ot * 32 + nl;
                            ws[row] = f32::from_le_bytes(
                                strip[nib_b + nl * 4..nib_b + (nl + 1) * 4]
                                    .try_into()
                                    .unwrap(),
                            );
                            for kt in 0..nkt {
                                let tile = &strip[kt * bytes..(kt + 1) * bytes];
                                let k0 = kt * 32;
                                for i in 0..4 {
                                    let meta = 512 + 128 * (i * 8 / size) + 2 * nl;
                                    let (mult, offset) = if group {
                                        (u16_at(tile, meta) as i16, u16_at(tile, meta + 64) as i16)
                                    } else {
                                        (128, -1024)
                                    };
                                    let expand = |q| crate::wfmt::expand_q7(q, mult, offset);
                                    let base = i * 128 + nl * 4;
                                    for mm in 0..4 {
                                        let p = tile[base + mm];
                                        wq[row * k + k0 + i * 8 + mm] = expand(p & 15);
                                        wq[row * k + k0 + i * 8 + 4 + mm] = expand(p >> 4);
                                    }
                                }
                            }
                        }
                    }
                    (wq, ws)
                };

                let w_slice = unsafe { std::slice::from_raw_parts(w_ptr, exp_w_bytes) };
                let (xq, xsc) = quant_rows_i8(&x_f32, t_rows, k_dim);
                let (wg_q, wg_s) = unpack_w4(&w_slice[..gate_mat_bytes], ff_dim, k_dim);
                let y_dst = unsafe { y_base.add(d.y_off as usize) };

                if gate_only {
                    for row in 0..t_rows {
                        let xr = &xq[row * k_dim..(row + 1) * k_dim];
                        for fi in 0..ff_dim {
                            let wr = &wg_q[fi * k_dim..(fi + 1) * k_dim];
                            let mut acc = 0i32;
                            for kk in 0..k_dim {
                                acc += xr[kk] as i32 * wr[kk] as i32;
                            }
                            let h = f32_to_half(acc as f32 * (xsc[row] * wg_s[fi])).to_le_bytes();
                            let tile = (row / 32) * nkt_ff + fi / 32;
                            let pos = (tile * TILE_ELMS + tile_idx(row, fi)) * 2;
                            unsafe {
                                std::ptr::copy_nonoverlapping(h.as_ptr(), y_dst.add(pos), 2);
                            }
                        }
                    }
                } else {
                    let (wu_q, wu_s) =
                        unpack_w4(&w_slice[gate_mat_bytes..2 * gate_mat_bytes], ff_dim, k_dim);
                    let (wd_q, wd_s) = unpack_w4(
                        &w_slice[2 * gate_mat_bytes..2 * gate_mat_bytes + down_mat_bytes],
                        k_dim,
                        ff_dim,
                    );
                    let mut mid_f32 = vec![0f32; t_rows * ff_dim];
                    for row in 0..t_rows {
                        let xr = &xq[row * k_dim..(row + 1) * k_dim];
                        for fi in 0..ff_dim {
                            let wgr = &wg_q[fi * k_dim..(fi + 1) * k_dim];
                            let wur = &wu_q[fi * k_dim..(fi + 1) * k_dim];
                            let mut ga = 0i32;
                            let mut ua = 0i32;
                            for kk in 0..k_dim {
                                let xv = xr[kk] as i32;
                                ga += xv * wgr[kk] as i32;
                                ua += xv * wur[kk] as i32;
                            }
                            let gh = half_to_f32(f32_to_half(ga as f32 * (xsc[row] * wg_s[fi])));
                            let uh = half_to_f32(f32_to_half(ua as f32 * (xsc[row] * wu_s[fi])));
                            let swiglu = (gh / (1.0f32 + (-gh).exp())) * uh;
                            mid_f32[row * ff_dim + fi] = half_to_f32(f32_to_half(swiglu));
                        }
                    }
                    let (mq, msc) = quant_rows_i8(&mid_f32, t_rows, ff_dim);
                    for row in 0..t_rows {
                        let mr = &mq[row * ff_dim..(row + 1) * ff_dim];
                        for kk in 0..k_dim {
                            let wdr = &wd_q[kk * ff_dim..(kk + 1) * ff_dim];
                            let mut acc = 0i32;
                            for fi in 0..ff_dim {
                                acc += mr[fi] as i32 * wdr[fi] as i32;
                            }
                            let h = f32_to_half(acc as f32 * (msc[row] * wd_s[kk])).to_le_bytes();
                            let tile = if m.flags & crate::MOE_F_YCOL != 0 {
                                (kk / 32) * r_tiles + row / 32
                            } else {
                                (row / 32) * nkt_k + kk / 32
                            };
                            let pos = (tile * TILE_ELMS + tile_idx(row, kk)) * 2;
                            unsafe {
                                std::ptr::copy_nonoverlapping(h.as_ptr(), y_dst.add(pos), 2);
                            }
                        }
                    }
                }
                continue;
            }
            if exact_kquant {
                let t_rows = r_tiles * 32;
                let mut x_f32 = vec![0f32; t_rows * k_dim];
                if gather_rows {
                    let idx_bytes = unsafe {
                        std::slice::from_raw_parts(d_base.add(d.x_off as usize), t_rows * 2)
                    };
                    let xb = unsafe { std::slice::from_raw_parts(x_base, x_cap) };
                    for row in 0..t_rows {
                        let tok = u16::from_le_bytes([idx_bytes[2 * row], idx_bytes[2 * row + 1]]);
                        if tok == MOE_GATHER_PAD {
                            continue;
                        }
                        let src_off = tok as usize * row_bytes;
                        for kk in 0..k_dim {
                            x_f32[row * k_dim + kk] = half_to_f32(u16_at(xb, src_off + 2 * kk));
                        }
                    }
                } else {
                    let xb = unsafe {
                        std::slice::from_raw_parts(
                            x_base.add(d.x_off as usize),
                            r_tiles * nkt_k * 2048,
                        )
                    };
                    for row in 0..t_rows {
                        for kk in 0..k_dim {
                            let tile = (row / 32) * nkt_k + kk / 32;
                            let pos = (tile * TILE_ELMS + tile_idx(row, kk)) * 2;
                            x_f32[row * k_dim + kk] = half_to_f32(u16_at(xb, pos));
                        }
                    }
                }
                let w_slice = unsafe { std::slice::from_raw_parts(w_ptr, exp_w_bytes) };
                let wg =
                    deq_kquant_matrix_f32(m.gate_kind, &w_slice[..gate_mat_bytes], ff_dim, k_dim);

                let y_dst = unsafe { y_base.add(d.y_off as usize) };
                if gate_only {
                    for row in 0..t_rows {
                        let xr = &x_f32[row * k_dim..(row + 1) * k_dim];
                        for fi in 0..ff_dim {
                            let wr = &wg[fi * k_dim..(fi + 1) * k_dim];
                            let mut acc = 0f32;
                            for kk in 0..k_dim {
                                acc += xr[kk] * wr[kk];
                            }
                            let h = f32_to_half(acc).to_le_bytes();
                            let tile = (row / 32) * nkt_ff + fi / 32;
                            let pos = (tile * TILE_ELMS + tile_idx(row, fi)) * 2;
                            unsafe {
                                std::ptr::copy_nonoverlapping(h.as_ptr(), y_dst.add(pos), 2);
                            }
                        }
                    }
                } else {
                    let wu = deq_kquant_matrix_f32(
                        m.gate_kind,
                        &w_slice[gate_mat_bytes..2 * gate_mat_bytes],
                        ff_dim,
                        k_dim,
                    );
                    let wd = deq_kquant_matrix_f32(
                        m.down_kind,
                        &w_slice[2 * gate_mat_bytes..2 * gate_mat_bytes + down_mat_bytes],
                        k_dim,
                        ff_dim,
                    );
                    let mut act = vec![0f32; t_rows * ff_dim];
                    for row in 0..t_rows {
                        let xr = &x_f32[row * k_dim..(row + 1) * k_dim];
                        for fi in 0..ff_dim {
                            let wgr = &wg[fi * k_dim..(fi + 1) * k_dim];
                            let wur = &wu[fi * k_dim..(fi + 1) * k_dim];
                            let mut gacc = 0f32;
                            let mut uacc = 0f32;
                            for kk in 0..k_dim {
                                gacc += xr[kk] * wgr[kk];
                                uacc += xr[kk] * wur[kk];
                            }
                            let gh = half_to_f32(f32_to_half(gacc));
                            let uh = half_to_f32(f32_to_half(uacc));
                            let swiglu = (gh / (1.0f32 + (-gh).exp())) * uh;
                            act[row * ff_dim + fi] = half_to_f32(f32_to_half(swiglu));
                        }
                    }
                    for row in 0..t_rows {
                        let ar = &act[row * ff_dim..(row + 1) * ff_dim];
                        for kk in 0..k_dim {
                            let wdr = &wd[kk * ff_dim..(kk + 1) * ff_dim];
                            let mut acc = 0f32;
                            for fi in 0..ff_dim {
                                acc += ar[fi] * wdr[fi];
                            }
                            let h = f32_to_half(acc).to_le_bytes();
                            let tile = if m.flags & crate::MOE_F_YCOL != 0 {
                                (kk / 32) * r_tiles + row / 32
                            } else {
                                (row / 32) * nkt_k + kk / 32
                            };
                            let pos = (tile * TILE_ELMS + tile_idx(row, kk)) * 2;
                            unsafe {
                                std::ptr::copy_nonoverlapping(h.as_ptr(), y_dst.add(pos), 2);
                            }
                        }
                    }
                }
                continue;
            }

            // LUT4 lightweight deterministic weight-signature path (used by routing/slab tests).
            let g0 = unsafe { *w_ptr } as u32;
            let (u0, dn0) = if gate_only {
                (0u32, 0u32)
            } else {
                unsafe {
                    (
                        *w_ptr.add(gate_mat_bytes) as u32,
                        *w_ptr.add(2 * gate_mat_bytes) as u32,
                    )
                }
            };
            // Finite fp16 tag encoding the resolved weight signature (exact multiple of 1/16).
            let sig = ((g0.wrapping_mul(3) ^ u0.wrapping_mul(5) ^ dn0.wrapping_mul(7)) & 0xff)
                as f32
                * 0.0625;
            let h = f32_to_half(sig);
            let h_bytes = h.to_le_bytes();
            let y_sz = r_tiles * if gate_only { nkt_ff } else { nkt_k } * 2048;
            let dst = unsafe { std::slice::from_raw_parts_mut(y_base.add(d.y_off as usize), y_sz) };
            for chunk in dst.chunks_exact_mut(2) {
                chunk[0] = h_bytes[0];
                chunk[1] = h_bytes[1];
            }
        }

        Ok(GemmStats {
            wall_s: t0.elapsed().as_secs_f64(),
            steps: m.experts,
            ..Default::default()
        })
    }

    #[expect(clippy::manual_is_multiple_of)]
    fn batch(&mut self, session: usize, b: &BatchArgs) -> Result<GemmStats, String> {
        self.vdraft = None;
        let t0 = Instant::now();
        if (self.moe_caps & CAP_BATCH) == 0 {
            return Err("oxn: batch unsupported by backend".into());
        }
        if session >= self.sessions.len() {
            return Err(format!(
                "BATCH_SESSION: session {session} out of range (have {})",
                self.sessions.len()
            ));
        }
        let multi = b.flags == crate::BATCH_F_MULTI_FFN;
        let resident = b.flags & (crate::BATCH_F_VTCM_FFN | crate::BATCH_F_MULTI_FFN) != 0;
        if (multi && (b.count < 4 || b.count % 2 != 0 || !self.supports_multi_ffn()))
            || (resident
                && !multi
                && (b.flags != crate::BATCH_F_VTCM_FFN
                    || b.count != 2
                    || !self.supports_vtcm_ffn()))
        {
            return Err("BATCH_ARGS: invalid or unsupported VTCM FFN".into());
        }
        let full = b.flags & crate::BATCH_F_FULL_PASS != 0;
        if full && !self.supports_full_pass() {
            return Err("BATCH_ARGS: full pass unsupported".into());
        }
        let limit = if full {
            crate::FULL_PASS_MAX
        } else {
            BATCH_MAX as usize
        };
        if b.count == 0 || b.count as usize > limit {
            return Err(format!(
                "BATCH_ARGS: count {} must be in 1..={limit}",
                b.count
            ));
        }
        if (b.flags & !BATCH_F_KNOWN) != 0 {
            return Err(format!("BATCH_ARGS: unknown flags 0x{:x}", b.flags));
        }
        if b.cmd_off % 128 != 0 {
            return Err(format!(
                "BATCH_ARGS: cmd_off {} not 128B aligned",
                b.cmd_off
            ));
        }
        let tab = &self.sessions[session];
        let slot = b.cmd_slot as usize;
        if slot >= tab.len() {
            return Err(format!("BATCH_ARGS: cmd_slot {} not mapped", b.cmd_slot));
        }
        let need_bytes = b.count as usize * std::mem::size_of::<BatchCmd>();
        let dma_bytes = need_bytes.next_multiple_of(128);
        if dma_bytes > self.vtcm as usize
            || dma_bytes > tab[slot].len.saturating_sub(b.cmd_off as usize)
        {
            return Err("BATCH_ARGS: padded DMA exceeds slot or VTCM".into());
        }
        let count = b.count as usize;
        let cmds = &mut self.snapshot[..count];
        // SAFETY: the entire padded transfer is in the mapped slot. BatchCmd is
        // repr(C), with only u32 fields and all bit patterns valid.
        unsafe {
            std::ptr::copy_nonoverlapping(
                tab[slot].ptr.add(b.cmd_off as usize),
                cmds.as_mut_ptr().cast(),
                need_bytes,
            );
        }
        for (i, c) in cmds.iter().enumerate() {
            let output = match c.op {
                OP_DSA => c.a[9],
                OP_ATTN => c.a[5],
                OP_HC_CHAIN => c.a[6],
                _ => c.a[4],
            };
            if (full || resident) && output == b.cmd_slot {
                return Err(format!("BATCH[{i}]: output aliases command store"));
            }
            if c.ver != OXN_PROTO_VER {
                return Err(format!("BATCH[{i}]: bad proto ver {}", c.ver));
            }
            if !matches!(
                c.op,
                OP_GEMM
                    | OP_MOE_FFN
                    | OP_HC_CHAIN
                    | OP_GEMM_W8A8
                    | OP_ATTN
                    | OP_DSA
                    | crate::OP_RMS_QUANT
            ) {
                return Err(format!("BATCH[{i}]: unsupported sub-op {}", c.op));
            }
        }
        let dispatch = |emu: &mut Self, i: usize, c: &BatchCmd| {
            match c.op {
                OP_GEMM => emu.gemm(
                    session,
                    &GemmArgs {
                        x_slot: c.a[0],
                        x_off: c.a[1],
                        w_slot: c.a[2],
                        w_off: c.a[3],
                        y_slot: c.a[4],
                        y_off: c.a[5],
                        t: c.a[6],
                        k: c.a[7],
                        o: c.a[8],
                        flags: c.a[10],
                        r: c.a[11],
                        c: c.a[12],
                    },
                ),
                OP_MOE_FFN => emu.moe_ffn(
                    session,
                    &MoeFfnArgs {
                        x_slot: c.a[0],
                        x_off: c.a[1],
                        w_slot: c.a[2],
                        w_off: c.a[3],
                        y_slot: c.a[4],
                        y_off: c.a[5],
                        d_slot: c.a[6],
                        d_off: c.a[7],
                        k: c.a[8],
                        ff: c.a[9],
                        experts: c.a[10],
                        gate_kind: c.a[11],
                        down_kind: c.a[12],
                        flags: c.a[13],
                    },
                ),
                OP_HC_CHAIN => emu.hc_chain(
                    session,
                    &HcChainArgs {
                        x_slot: c.a[0],
                        x_off: c.a[1],
                        wd_slot: c.a[2],
                        wd_off: c.a[3],
                        wu_slot: c.a[4],
                        wu_off: c.a[5],
                        y_slot: c.a[6],
                        y_off: c.a[7],
                        r_tot: c.a[8],
                        k: c.a[9],
                        m: c.a[10],
                        o: c.a[11],
                        scale_f32_bits: c.a[12],
                        flags: c.a[13],
                    },
                ),
                crate::OP_RMS_QUANT => {
                    if !resident
                        || c.a[2] == b.cmd_slot
                        || i % 2 != 0
                        || crate::ffn_edge_bytes(&emu.snapshot[i..i + 2], emu.vtcm).is_none()
                    {
                        return Err("invalid RMS_QUANT edge".into());
                    }
                    let (t, k) = (c.a[6] as usize, c.a[7] as usize);
                    let input = |slot: u32, off: u32, bytes: usize| -> Result<&[u8], String> {
                        let b = emu.sessions[session].get(slot as usize).ok_or("RMS slot")?;
                        if bytes > b.len.saturating_sub(off as usize) {
                            return Err("RMS span".into());
                        }
                        // SAFETY: checked mapped span. Only the separate private edge is written.
                        Ok(unsafe { std::slice::from_raw_parts(b.ptr.add(off as usize), bytes) })
                    };
                    let x = input(c.a[0], c.a[1], 2 * t * k)?;
                    let data = input(c.a[2], c.a[3], 4 * k + c.a[8] as usize * 2 * t * k)?;
                    let (gamma, reference) = data.split_at(4 * k);
                    if !emu.validating {
                        let edge = emu.ffn_edge.as_mut().ok_or("missing RMS edge")?;
                        for m in 0..t {
                            let pos =
                                |j: usize| 2 * ((m / 32 * k / 32 + j / 32) * 1024 + tile_idx(m, j));
                            let value = |j| half_to_f32(u16_at(x, pos(j)));
                            let scale = ((0..k).map(|j| value(j) * value(j)).sum::<f32>()
                                / k as f32
                                + 1e-6)
                                .sqrt()
                                .recip();
                            for (j, g) in gamma.as_chunks::<4>().0.iter().enumerate() {
                                let v = rms_to_half(value(j) * scale * f32::from_le_bytes(*g));
                                edge[pos(j)..][..2].copy_from_slice(&v.to_le_bytes());
                            }
                        }
                        if !reference.is_empty() && reference != &edge[..2 * t * k] {
                            return Err("RMS parity".into());
                        }
                    }
                    Ok(GemmStats::default())
                }
                OP_GEMM_W8A8 => emu.gemm_w8a8_with_aux(
                    session,
                    &GemmW8a8Args {
                        x_slot: c.a[0],
                        x_off: c.a[1],
                        w_slot: c.a[2],
                        w_off: c.a[3],
                        y_slot: c.a[4],
                        y_off: c.a[5],
                        t: c.a[6],
                        k: c.a[7],
                        o: c.a[8],
                        k_blk: c.a[9],
                        flags: c.a[10],
                        shift_plus_1: c.a[11],
                        vtcm_cap: c.a[12],
                    },
                    c.a[crate::W8A8_AUX_OFF],
                ),
                OP_ATTN => emu.attn(session, &AttnParams::from_wire_args(&c.a)),
                OP_DSA => emu.dsa(session, &DsaParams::from_wire_args(&c.a)),
                _ => Err(format!("BATCH[{i}]: unsupported sub-op {}", c.op)),
            }
            .map_err(|e| format!("BATCH[{i}]: {e}"))
        };
        // Validate through the same per-op checks before the first write.
        self.validating = true;
        let checked = (0..count).try_for_each(|i| {
            let c = self.snapshot[i];
            dispatch(self, i, &c).map(drop)
        });
        self.validating = false;
        checked?;
        let mut tot = GemmStats::default();
        if resident {
            let mut bytes = 0;
            for pair in self.snapshot[..count].as_chunks::<2>().0 {
                bytes = bytes.max(
                    crate::ffn_edge_bytes(pair, self.vtcm)
                        .ok_or("BATCH_ARGS: invalid VTCM FFN edge")?,
                );
            }
            self.ffn_edge = Some(vec![0; bytes]);
        }
        self.batch_reuses = 0;
        for i in 0..count {
            let c = self.snapshot[i];
            self.retain_input =
                !resident && i + 1 < count && shared_activation(&c, &self.snapshot[i + 1]);
            let result = dispatch(self, i, &c);
            self.retain_input = false;
            if result.is_err() || i + 1 == count {
                self.ffn_edge = None;
            }
            if result.is_err() {
                self.packed = None;
            }
            let st = result?;
            tot.steps = tot.steps.saturating_add(st.steps.max(1));
            tot.pcycles += st.pcycles;
            tot.wait_pcycles += st.wait_pcycles;
            tot.hmx_pcycles += st.hmx_pcycles;
            tot.deq_pcycles += st.deq_pcycles;
        }
        tot.wall_s = t0.elapsed().as_secs_f64();
        tot.r = b.count;
        Ok(tot)
    }

    #[expect(
        clippy::chunks_exact_to_as_chunks,
        clippy::manual_is_multiple_of,
        clippy::needless_range_loop
    )]
    fn gemm_w8a8_with_aux(
        &mut self,
        session: usize,
        a: &GemmW8a8Args,
        aux_off: u32,
    ) -> Result<GemmStats, String> {
        self.vdraft = None;
        let t0 = Instant::now();
        if (self.moe_caps & CAP_GEMM_W8A8) == 0 {
            return Err("oxn: gemm_w8a8 unsupported by backend".into());
        }
        if session >= self.sessions.len() {
            return Err(format!(
                "W8A8_SESSION: session {session} out of range (have {})",
                self.sessions.len()
            ));
        }
        if a.t == 0 || a.t % 32 != 0 || a.t > 65536 {
            return Err(format!("W8A8_DIMS: invalid T={}", a.t));
        }
        if a.k == 0 || a.k % 64 != 0 || a.k > 65536 {
            return Err(format!("W8A8_DIMS: invalid K={}", a.k));
        }
        if a.o == 0 || a.o % 32 != 0 || a.o > 65536 {
            return Err(format!("W8A8_DIMS: invalid O={}", a.o));
        }
        if a.k_blk == 0 || a.k_blk % 64 != 0 || a.k_blk > W8A8_MAX_K_BLK || a.k % a.k_blk != 0 {
            return Err(format!(
                "W8A8_DIMS: invalid K_blk={} for K={}",
                a.k_blk, a.k
            ));
        }
        if (a.flags & !W8A8_F_KNOWN) != 0
            || (a.flags & crate::W8A8_F_WEIGHT_OUTER != 0
                && (a.k_blk != 512
                    || a.flags & W8A8_F_FWHT64 == 0
                    || a.flags & crate::W8A8_F_RELU2T16 != 0))
        {
            return Err(format!("W8A8_FLAGS: unknown flags 0x{:x}", a.flags));
        }
        if a.shift_plus_1 > 9 {
            return Err(format!("W8A8_FLAGS: shift_plus_1 {} > 9", a.shift_plus_1));
        }
        let nonneg = a.flags & crate::W8A8_F_X_NONNEG != 0;
        if nonneg {
            let eff_sh = w8a8_eff_shift(a.k_blk, a.flags, a.shift_plus_1);
            let bad_kb = if a.flags & W8A8_F_2PASS != 0 {
                a.k_blk > 1024 || (a.k_blk > 512 && eff_sh < 5) || (a.k_blk > 256 && eff_sh < 4)
            } else {
                a.k_blk > 256
            };
            if self.moe_caps & crate::CAP_W8A8_XU8 == 0
                || a.flags & (W8A8_F_X_TILES | W8A8_F_FWHT64) != W8A8_F_X_TILES
                || bad_kb
            {
                return Err("W8A8_FLAGS: unsupported X_NONNEG combination or capability".into());
            }
        }
        let relu2 = a.flags & crate::W8A8_F_RELU2T16 != 0;
        if relu2 && (!self.supports_w8a8_relu2() || a.flags & W8A8_F_SWIGLU != 0) {
            return Err("W8A8_FLAGS: unsupported RELU2T16 combination or capability".into());
        }
        let swiglu = (a.flags & W8A8_F_SWIGLU) != 0;
        if swiglu && (self.moe_caps & CAP_W8A8_SWIGLU) == 0 {
            return Err("W8A8_FLAGS: W8A8_F_SWIGLU unsupported by backend".into());
        }
        if swiglu && a.o % 64 != 0 {
            return Err(format!(
                "W8A8_DIMS: W8A8_F_SWIGLU requires O % 64 == 0 (O={})",
                a.o
            ));
        }

        let tab = &self.sessions[session];
        let (t, k, o, k_blk) = (a.t as usize, a.k as usize, a.o as usize, a.k_blk as usize);
        let w4 = a.flags & crate::W8A8_F_W4 != 0;
        if w4 && (self.moe_caps & crate::CAP_GEMM_W4A8 == 0 || !matches!(a.k_blk, 64 | 128)) {
            return Err("unsupported dense W4A8 group or capability".into());
        }
        let wlen = if w4 {
            u64::from(a.k / a.k_blk)
                * u64::from(a.o / 32)
                * crate::w4a8_kblk_col_bytes(a.k_blk) as u64
        } else {
            w8a8_weight_bytes(a.o, a.k, a.k_blk) as u64
        };
        let xlen = 2u64
            .checked_mul(t as u64)
            .and_then(|v| v.checked_mul(k as u64))
            .ok_or_else(|| "W8A8_DIMS: X size overflow".to_string())?;
        let ylen = if swiglu {
            (t as u64)
                .checked_mul(o as u64)
                .ok_or_else(|| "W8A8_DIMS: Y size overflow".to_string())?
        } else {
            2u64.checked_mul(t as u64)
                .and_then(|v| v.checked_mul(o as u64))
                .ok_or_else(|| "W8A8_DIMS: Y size overflow".to_string())?
        };
        let len = [xlen, wlen, ylen];
        let slot = [a.x_slot, a.w_slot, a.y_slot];
        let off = [a.x_off as u64, a.w_off as u64, a.y_off as u64];
        let names = ["X", "W", "Y"];
        for i in 0..3 {
            let s = slot[i] as usize;
            if s >= tab.len() {
                return Err(format!(
                    "W8A8_SLOT_{}: slot {} not mapped",
                    names[i], slot[i]
                ));
            }
            if off[i] % 128 != 0 {
                return Err(format!(
                    "W8A8_ALIGN: {} offset {} not 128B aligned",
                    names[i], off[i]
                ));
            }
            let cap = tab[s].len as u64;
            let end = off[i]
                .checked_add(len[i])
                .ok_or_else(|| format!("W8A8_BOUNDS_{}: offset overflow", names[i]))?;
            if end > cap {
                return Err(format!(
                    "W8A8_BOUNDS_{}: {} + {} past slot len {}",
                    names[i], off[i], len[i], cap
                ));
            }
        }
        for i in 0..2 {
            if slot[i] == slot[2] && off[i] < off[2] + len[2] && off[2] < off[i] + len[i] {
                return Err(format!("W8A8_OVERLAP: Y overlaps {}", names[i]));
            }
        }

        let ycol = (a.flags & W8A8_F_YCOL) != 0;
        let use_fwht = (a.flags & W8A8_F_FWHT64) != 0;
        let two_pass = (a.flags & W8A8_F_2PASS) != 0;
        let x_tiles = (a.flags & W8A8_F_X_TILES) != 0;
        let shift = w8a8_eff_shift(a.k_blk, a.flags, a.shift_plus_1);

        let nkt = k / 32;
        let nkb = k / k_blk;
        let not = o / 32;
        let nrt = t / 32;
        let rec_bytes = if w4 {
            crate::w4a8_kblk_col_bytes(a.k_blk)
        } else {
            w8a8_kblk_col_bytes(a.k_blk)
        };
        let wt_bytes = rec_bytes - crate::W8A8_META_BYTES;

        let cap = if a.vtcm_cap == 0 {
            self.vtcm
        } else {
            self.vtcm.min(a.vtcm_cap)
        } as usize;
        let lut_bytes = if relu2 { crate::W8A8_LUT_BYTES } else { 0 };
        if relu2 {
            let start = u64::from(aux_off);
            let end = start + lut_bytes as u64;
            if aux_off % 128 != 0 {
                return Err("W8A8_ALIGN: unaligned LUT".into());
            }
            if end > tab[a.w_slot as usize].len as u64 {
                return Err("W8A8_BOUNDS_W: LUT past slot".into());
            }
            if slot[1] == slot[2] && start < off[2] + len[2] && off[2] < end {
                return Err("W8A8_OVERLAP: Y overlaps LUT".into());
            }
        }
        if crate::w8a8_vtcm_min(a.k, a.k_blk, a.flags) > cap {
            return Err("W8A8_VTCM_CAP: insufficient VTCM".into());
        }
        if self.validating {
            return Ok(GemmStats::default());
        }
        let cached = self.packed.take();
        if cached.is_some() {
            self.batch_reuses += 1;
        }
        let mut packed = if self.retain_input
            && t <= 1024
            && t * k + 4 * t * nkb <= cap.min(8 << 20)
            && cached.is_none()
        {
            Some(PackedInput {
                values: vec![0; t * k],
                scales: vec![0.; t * nkb],
            })
        } else {
            None
        };
        let x = if cached.is_some() {
            Vec::new()
        } else {
            // Decode X[t][k] to FP32 (from HMX activation tiles or row-major FP16)
            let mut x = vec![0f32; t * k];
            {
                let xb = if let Some(edge) = self.ffn_edge.as_deref().filter(|_| !swiglu && !relu2)
                {
                    edge
                } else {
                    unsafe {
                        std::slice::from_raw_parts(
                            tab[a.x_slot as usize].ptr.add(off[0] as usize),
                            len[0] as usize,
                        )
                    }
                };
                if x_tiles {
                    for m in 0..t {
                        for kk in 0..k {
                            let tile = (m / 32) * nkt + kk / 32;
                            let pos = (tile * TILE_ELMS + tile_idx(m, kk)) * 2;
                            let value = half_to_f32(u16_at(xb, pos));
                            x[m * k + kk] = if nonneg { value.max(0.0) } else { value };
                        }
                    }
                } else {
                    for i in 0..t * k {
                        x[i] = half_to_f32(u16_at(xb, i * 2));
                    }
                }
            }
            if use_fwht {
                for row in x.chunks_exact_mut(k) {
                    for chunk in row.chunks_exact_mut(64) {
                        let arr: &mut [f32; 64] = chunk.try_into().unwrap();
                        fwht64_inplace(arr);
                    }
                }
            }

            x
        };
        let wb = unsafe {
            std::slice::from_raw_parts(
                tab[a.w_slot as usize].ptr.add(off[1] as usize),
                len[1] as usize,
            )
        };

        let zero = if nonneg { 0 } else { 128 };
        let mut acc_f32 = vec![0f32; t * o];
        let mut qa = vec![0i32; t * k_blk];
        let mut sa = vec![0f32; t];
        let mut qw = vec![0i32; o * k_blk];
        let mut sw = vec![0f32; o];

        for kb in 0..nkb {
            let q_range = kb * t * k_blk..(kb + 1) * t * k_blk;
            let scale_range = kb * t..(kb + 1) * t;
            if let Some(input) = &cached {
                for (dst, &v) in qa.iter_mut().zip(&input.values[q_range]) {
                    *dst = i32::from(v) - zero;
                }
                sa.copy_from_slice(&input.scales[scale_range]);
            } else {
                // Dynamic per-row activation quantization matching oxn_hvx_w8a8_quant_pack_act_64
                for m in 0..t {
                    let xr = &x[m * k + kb * k_blk..m * k + (kb + 1) * k_blk];
                    let amax = xr.iter().fold(0f32, |acc, &v| acc.max(v.abs()));
                    let (scale, inv) = if amax <= 1e-30 {
                        (0.0, 0.0)
                    } else if x_tiles {
                        // DSP stores the reciprocal before truncating the positive
                        // normal multiplier to the ten FP16 fraction bits.
                        let inv = ((if nonneg { 254.9_f32 } else { 126.9 }) / amax).min(65000.0);
                        (1.0 / inv, f32::from_bits(inv.to_bits() & !0x1fff))
                    } else {
                        (amax * (1.0 / 127.0), 127.0 / amax)
                    };
                    sa[m] = scale;
                    for kk in 0..k_blk {
                        let shifted = xr[kk] * inv + (zero as f32 + 0.5);
                        let q = if x_tiles {
                            half_to_f32(f32_to_half(shifted))
                        } else {
                            shifted
                        };
                        qa[m * k_blk + kk] = (q as i32).clamp(i32::from(!nonneg), 255) - zero;
                    }
                }
                if let Some(input) = &mut packed {
                    for (dst, &v) in input.values[q_range].iter_mut().zip(&qa) {
                        *dst = (v + zero) as u8;
                    }
                    input.scales[scale_range].copy_from_slice(&sa);
                }
            }
            let block_rne =
                use_fwht && !two_pass && matches!(k_blk, 256 | 512) && a.shift_plus_1 == 1;
            // Decode W[o][k_blk] croutons + scales for this K-block
            for ot in 0..not {
                let rec = &wb[(kb * not + ot) * rec_bytes..(kb * not + ot + 1) * rec_bytes];
                for nl in 0..32 {
                    let n = ot * 32 + nl;
                    sw[n] = f32::from_le_bytes(
                        rec[wt_bytes + nl * 4..wt_bytes + (nl + 1) * 4]
                            .try_into()
                            .unwrap(),
                    );
                    for kk in 0..k_blk {
                        let idx = (kk / 32) * W8A8_WT_TILE_BYTES + w8a8_wt_byte_idx(kk % 32, nl);
                        qw[n * k_blk + kk] = if w4 {
                            let byte = rec[(idx / 256) * 128 + idx % 128];
                            i32::from((byte >> ((idx / 128 % 2) * 4)) & 15) - 8
                        } else {
                            (rec[idx] as i8) as i32
                        };
                    }
                }
            }
            // Exact INT8xINT8 HMX accumulate + 2-pass/3-pass readout + FP32 scale-accumulate
            for m in 0..t {
                let qar = &qa[m * k_blk..(m + 1) * k_blk];
                let s_a = sa[m];
                for n in 0..o {
                    let qwr = &qw[n * k_blk..(n + 1) * k_blk];
                    let mut sum: i32 = 0;
                    for kk in 0..k_blk {
                        sum += qar[kk] * qwr[kk];
                    }
                    let eff = if two_pass {
                        let shifted = (sum >> shift) as i16 as i32;
                        (shifted as f32) * ((1u32 << shift) as f32)
                    } else if block_rne {
                        let s = (sw[n / 32 * 32].to_bits() & 15).min(8);
                        let step = (1u32 << s) as f32;
                        (sum as f32 / step).round_ties_even() * step
                    } else {
                        // 3-pass exact 24-bit signed
                        ((sum << 8) >> 8) as f32
                    };
                    acc_f32[m * o + n] += eff * (s_a * sw[n]);
                }
            }
        }

        // Store FP16 HMX tiles in ycol or row-major order (or half-width fused SwiGLU!)
        let yb = tab[a.y_slot as usize].ptr;
        if swiglu {
            let not_out = not / 2;
            for m in 0..t {
                for p in 0..not_out {
                    let tile = if ycol {
                        p * nrt + m / 32
                    } else {
                        (m / 32) * not_out + p
                    };
                    for nl in 0..32 {
                        let g_f16 = half_to_f32(f32_to_half(acc_f32[m * o + (2 * p) * 32 + nl]));
                        let u_f16 =
                            half_to_f32(f32_to_half(acc_f32[m * o + (2 * p + 1) * 32 + nl]));
                        let sig = 1.0f32 / (1.0f32 + (-g_f16).exp());
                        let yh = f32_to_half((g_f16 * sig) * u_f16);
                        let pos = off[2] as usize + (tile * TILE_ELMS + tile_idx(m, nl)) * 2;
                        let bytes = yh.to_le_bytes();
                        if let Some(edge) = self.ffn_edge.as_mut() {
                            let offset = pos - off[2] as usize;
                            edge[offset..offset + 2].copy_from_slice(&bytes);
                        } else {
                            unsafe {
                                std::ptr::copy_nonoverlapping(bytes.as_ptr(), yb.add(pos), 2)
                            };
                        }
                    }
                }
            }
        } else {
            for m in 0..t {
                for n in 0..o {
                    let yh = if relu2 {
                        relu2_f32_approx(acc_f32[m * o + n])
                    } else {
                        f32_to_half(acc_f32[m * o + n])
                    };
                    let tile = if ycol {
                        (n / 32) * nrt + m / 32
                    } else {
                        (m / 32) * not + n / 32
                    };
                    let pos = off[2] as usize + (tile * TILE_ELMS + tile_idx(m, n)) * 2;
                    let bytes = yh.to_le_bytes();
                    if let Some(edge) = self.ffn_edge.as_mut().filter(|_| relu2) {
                        let offset = pos - off[2] as usize;
                        edge[offset..offset + 2].copy_from_slice(&bytes);
                    } else {
                        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), yb.add(pos), 2) };
                    }
                }
            }
        }

        if self.retain_input {
            self.packed = cached.or(packed);
        }
        Ok(GemmStats {
            wall_s: t0.elapsed().as_secs_f64(),
            steps: (nkb * not) as u32,
            ..Default::default()
        })
    }

    fn attn(&mut self, session: usize, a: &AttnParams) -> Result<GemmStats, String> {
        self.vdraft = None;
        let t0 = Instant::now();
        if (self.moe_caps & CAP_ATTN) == 0 {
            return Err("oxn: attn unsupported by backend".into());
        }
        if session >= self.sessions.len() {
            return Err(format!(
                "ATTN_SESSION: session {session} out of range (have {})",
                self.sessions.len()
            ));
        }

        // Mirror `oxn_attn_check` in npu/oxn/common/oxn_attn_check.h strictly.
        if !attn_head_dim_supported(a.head_dim) {
            return Err(format!(
                "ATTN_ARGS: unsupported head_dim {} (expected 128 or 256)",
                a.head_dim
            ));
        }
        if a.nq == 0 || a.nq > 0xffff {
            return Err(format!("ATTN_ARGS: invalid nq {}", a.nq));
        }
        if a.nkv == 0 || a.nkv > 0xffff {
            return Err(format!("ATTN_ARGS: invalid nkv {}", a.nkv));
        }
        if a.hq == 0 || a.hq > 0xff || a.hkv == 0 || a.hkv > 0xff || !a.hq.is_multiple_of(a.hkv) {
            return Err(format!(
                "ATTN_ARGS: invalid heads hq={} hkv={}",
                a.hq, a.hkv
            ));
        }
        if a.q_pos0 > 0xffff {
            return Err(format!("ATTN_ARGS: invalid q_pos0 {}", a.q_pos0));
        }
        let flags = a.flags.bits();
        if (flags & !ATTN_F_KNOWN) != 0 {
            return Err(format!("ATTN_ARGS: unknown/reserved flags 0x{flags:x}"));
        }
        let kv_q8 = (flags & ATTN_F_KV_Q8) != 0;
        if (kv_q8 || a.head_dim == ATTN_HEAD_DIM_256) && (self.moe_caps & CAP_ATTN_V2) == 0 {
            return Err("oxn: ATTN_F_KV_Q8 / head_dim=256 require CAP_ATTN_V2".into());
        }
        let scale = f32::from_bits(a.scale_f32_bits);
        if !scale.is_finite() {
            return Err(format!(
                "ATTN_ARGS: non-finite scale 0x{:08x}",
                a.scale_f32_bits
            ));
        }

        let causal = (flags & ATTN_F_CAUSAL) != 0;
        let gated = (flags & ATTN_F_GATED) != 0;
        let out_tiles = (flags & ATTN_F_OUT_HMX_TILES) != 0;
        if causal && (a.q_pos0 as u64 + a.nq as u64 > a.nkv as u64) {
            return Err(format!(
                "ATTN_ARGS: causal q_pos0({}) + nq({}) > nkv({})",
                a.q_pos0, a.nq, a.nkv
            ));
        }

        let d = a.head_dim as usize;
        let nd = d / 32;
        let nq = a.nq as usize;
        let nkv = a.nkv as usize;
        let hq = a.hq as usize;
        let hkv = a.hkv as usize;
        let gqa = hq / hkv;
        let q_pos0 = a.q_pos0 as usize;
        let kv_stride = a.kv_head_stride_elems as usize;
        let kv_row_bytes = if kv_q8 {
            attn_kv_q8_row_bytes(a.head_dim) as usize
        } else {
            d * 2
        };
        let kv_bytes: u64 = if kv_q8 {
            let head_min = nkv as u64 * kv_row_bytes as u64;
            if (kv_stride as u64) < head_min || (kv_stride & 127) != 0 {
                return Err(format!(
                    "ATTN_ARGS: invalid Q8 kv_head_stride_bytes {kv_stride}"
                ));
            }
            (hkv - 1) as u64 * kv_stride as u64 + head_min
        } else {
            let head_min = nkv as u64 * d as u64;
            if (kv_stride as u64) < head_min || (kv_stride & 63) != 0 {
                return Err(format!(
                    "ATTN_ARGS: invalid kv_head_stride_elems {kv_stride}"
                ));
            }
            ((hkv - 1) as u64 * kv_stride as u64 + head_min) * 2
        };

        let tab = &self.sessions[session];
        for (name, sl) in [("Q", a.q_slot), ("KV", a.kv_slot), ("O", a.o_slot)] {
            if sl as usize >= tab.len() {
                return Err(format!("ATTN_ARGS: {name} slot {sl} not mapped"));
            }
        }
        for (name, off) in [
            ("q_off", a.q_off),
            ("k_off", a.k_off),
            ("v_off", a.v_off),
            ("o_off", a.o_off),
        ] {
            if off % 128 != 0 {
                return Err(format!("ATTN_ARGS: {name} {off} not 128B aligned"));
            }
        }
        if gated && !a.gate_off.is_multiple_of(128) {
            return Err(format!(
                "ATTN_ARGS: gate_off {} not 128B aligned",
                a.gate_off
            ));
        }

        let q_bytes = nq as u64 * hq as u64 * d as u64 * 2;
        let t_out = if out_tiles { (nq + 31) & !31 } else { nq };
        let o_bytes = t_out as u64 * hq as u64 * d as u64 * 2;

        let check_bounds = |name: &str, sl: u32, off: u32, len: u64| -> Result<(), String> {
            let cap = tab[sl as usize].len as u64;
            if off as u64 + len > cap {
                Err(format!(
                    "ATTN_ARGS: {name} {off} + {len} past slot len {cap}"
                ))
            } else {
                Ok(())
            }
        };
        check_bounds("Q", a.q_slot, a.q_off, q_bytes)?;
        if gated {
            check_bounds("gate", a.q_slot, a.gate_off, q_bytes)?;
        }
        check_bounds("K", a.kv_slot, a.k_off, kv_bytes)?;
        check_bounds("V", a.kv_slot, a.v_off, kv_bytes)?;
        check_bounds("O", a.o_slot, a.o_off, o_bytes)?;

        let overlaps = |s0: u32, o0: u32, l0: u64, s1: u32, o1: u32, l1: u64| -> bool {
            s0 == s1 && (o0 as u64) < (o1 as u64 + l1) && (o1 as u64) < (o0 as u64 + l0)
        };
        if overlaps(a.o_slot, a.o_off, o_bytes, a.q_slot, a.q_off, q_bytes)
            || (gated && overlaps(a.o_slot, a.o_off, o_bytes, a.q_slot, a.gate_off, q_bytes))
            || overlaps(a.o_slot, a.o_off, o_bytes, a.kv_slot, a.k_off, kv_bytes)
            || overlaps(a.o_slot, a.o_off, o_bytes, a.kv_slot, a.v_off, kv_bytes)
        {
            return Err("ATTN_ARGS: output buffer overlaps an input buffer".into());
        }

        // Minimum 3-slot streaming VTCM check matching `oxn_attn_vtcm_stream_need(2, gqa, D, 128, flags, 0)`.
        let r_min = (2u64 * gqa as u64).div_ceil(32);
        let nd64 = nd as u64;
        let q_raw_sz = r_min * nd64 * 2048;
        let sp_sz = r_min * 4 * 2048;
        let o_acc_sz = r_min * nd64 * 4096;
        let ml_sz = (12 * r_min * 128).div_ceil(2048) * 2048;
        let o_rows = if out_tiles { 32u64 } else { 2u64 };
        let o_out_sz = (o_rows * gqa as u64 * d as u64 * 2).div_ceil(2048) * 2048;
        let gate_sz = if gated { 2 * q_raw_sz } else { 0 };
        let kv_raw_blk = if kv_q8 {
            (128u64 * kv_row_bytes as u64 + 128).div_ceil(2048) * 2048
        } else {
            128u64 * d as u64 * 2
        };
        let kv_wt_blk = 4u64 * nd64 * 2048;
        let vtcm_min = 4096
            + 5 * q_raw_sz
            + 2 * sp_sz
            + o_acc_sz
            + ml_sz
            + 2 * o_out_sz
            + gate_sz
            + 4 * kv_raw_blk
            + 6 * kv_wt_blk;
        if (self.vtcm as u64) < vtcm_min {
            return Err(format!(
                "ATTN_ARGS: vtcm {} below minimum {vtcm_min}",
                self.vtcm
            ));
        }

        if self.validating {
            return Ok(GemmStats::default());
        }

        let q_slice = unsafe {
            std::slice::from_raw_parts(
                tab[a.q_slot as usize].ptr.add(a.q_off as usize),
                q_bytes as usize,
            )
        };
        let gate_slice = if gated {
            Some(unsafe {
                std::slice::from_raw_parts(
                    tab[a.q_slot as usize].ptr.add(a.gate_off as usize),
                    q_bytes as usize,
                )
            })
        } else {
            None
        };
        let k_slice = unsafe {
            std::slice::from_raw_parts(
                tab[a.kv_slot as usize].ptr.add(a.k_off as usize),
                kv_bytes as usize,
            )
        };
        let v_slice = unsafe {
            std::slice::from_raw_parts(
                tab[a.kv_slot as usize].ptr.add(a.v_off as usize),
                kv_bytes as usize,
            )
        };
        let o_ptr = unsafe { tab[a.o_slot as usize].ptr.add(a.o_off as usize) };
        if out_tiles {
            // Zero output first so padding rows [nq, t_out) are guaranteed exact 0.0 FP16.
            unsafe { std::ptr::write_bytes(o_ptr, 0, o_bytes as usize) };
        }

        let nkt_out = hq * nd;
        let mut scores = vec![0.0f32; nkv];
        let mut acc = vec![0.0f32; d];
        let mut kv_row_f32 = vec![0.0f32; d];
        let kv_head_stride_b = if kv_q8 { kv_stride } else { kv_stride * 2 };

        let decode_kv_row = |src: &[u8], row_off_b: usize, dst: &mut [f32]| {
            if kv_q8 {
                let blk_b = ATTN_Q8_BLK_BYTES as usize;
                for bi in 0..nd {
                    let boff = row_off_b + bi * blk_b;
                    let scale_d = half_to_f32(u16_at(src, boff));
                    for j in 0..32 {
                        let q = src[boff + 2 + j] as i8;
                        dst[bi * 32 + j] = half_to_f32(f32_to_half((q as f32) * scale_d));
                    }
                }
            } else {
                for (dim, dst_d) in dst.iter_mut().enumerate() {
                    *dst_d = half_to_f32(u16_at(src, row_off_b + dim * 2));
                }
            }
        };

        for hkv_i in 0..hkv {
            let kv_head_off_b = hkv_i * kv_head_stride_b;
            for t in 0..nq {
                let valid_end = if causal {
                    (q_pos0 + t + 1).min(nkv)
                } else {
                    nkv
                };
                for g in 0..gqa {
                    let h = hkv_i * gqa + g;
                    let q_row = ((hkv_i * nq + t) * gqa + g) * d;

                    let mut max_s = f32::NEG_INFINITY;
                    for (j, slot_s) in scores.iter_mut().enumerate().take(valid_end) {
                        decode_kv_row(k_slice, kv_head_off_b + j * kv_row_bytes, &mut kv_row_f32);
                        let mut dot = 0.0f32;
                        for (dim, &kv) in kv_row_f32.iter().enumerate() {
                            let qv = half_to_f32(u16_at(q_slice, (q_row + dim) * 2));
                            dot += qv * kv;
                        }
                        let s = dot * scale;
                        *slot_s = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }

                    acc.fill(0.0);
                    let mut sum_p = 0.0f32;
                    for (j, &s) in scores.iter().enumerate().take(valid_end) {
                        let p = (s - max_s).exp();
                        sum_p += p;
                        decode_kv_row(v_slice, kv_head_off_b + j * kv_row_bytes, &mut kv_row_f32);
                        for (a_d, &vv) in acc.iter_mut().zip(kv_row_f32.iter()) {
                            *a_d += p * vv;
                        }
                    }

                    let inv_l = if sum_p > 0.0 { 1.0 / sum_p } else { 0.0 };
                    for (dim, &val) in acc.iter().enumerate() {
                        let mut out_f = val * inv_l;
                        if let Some(gs) = gate_slice {
                            let gv = half_to_f32(u16_at(gs, (q_row + dim) * 2));
                            out_f *= 1.0 / (1.0 + (-gv).exp());
                        }
                        let oh = f32_to_half(out_f).to_le_bytes();
                        if out_tiles {
                            let rt = t / 32;
                            let kt = h * (d / 32) + dim / 32;
                            let pos =
                                ((rt * nkt_out + kt) * TILE_ELMS + tile_idx(t % 32, dim % 32)) * 2;
                            unsafe {
                                std::ptr::copy_nonoverlapping(oh.as_ptr(), o_ptr.add(pos), 2)
                            };
                        } else {
                            let pos = ((t * hq + h) * d + dim) * 2;
                            unsafe {
                                std::ptr::copy_nonoverlapping(oh.as_ptr(), o_ptr.add(pos), 2)
                            };
                        }
                    }
                }
            }
        }

        Ok(GemmStats {
            wall_s: t0.elapsed().as_secs_f64(),
            steps: (hkv * nq.div_ceil(16) * nkv.div_ceil(128)) as u32,
            ..Default::default()
        })
    }

    fn dsa(&mut self, session: usize, d: &DsaParams) -> Result<GemmStats, String> {
        self.vdraft = None;
        let t0 = Instant::now();
        if (self.moe_caps & CAP_DSA) == 0 {
            return Err("oxn: dsa unsupported by backend".into());
        }
        if session >= self.sessions.len() {
            return Err(format!(
                "DSA_SESSION: session {session} out of range (have {})",
                self.sessions.len()
            ));
        }

        // Mirror `oxn_dsa_check` in npu/oxn/common/oxn_dsa_check.h strictly.
        if d.nq == 0 || d.nq > DSA_MAX_N {
            return Err(format!("DSA_ARGS: invalid nq {}", d.nq));
        }
        if d.nkv == 0 || d.nkv > crate::DSA_STREAM_MAX_N {
            return Err(format!("DSA_ARGS: invalid nkv {}", d.nkv));
        }
        if d.nkv > DSA_MAX_N && (self.moe_caps & crate::CAP_DSA_STREAM) == 0 {
            return Err(format!(
                "DSA_ARGS: nkv {} > {DSA_MAX_N} requires CAP_DSA_STREAM",
                d.nkv
            ));
        }
        if d.q_pos0 as u64 + d.nq as u64 > d.nkv as u64 {
            return Err(format!(
                "DSA_ARGS: causal q_pos0({}) + nq({}) > nkv({})",
                d.q_pos0, d.nq, d.nkv
            ));
        }
        if d.top_k != DSA_TOPK {
            return Err(format!(
                "DSA_ARGS: unsupported top_k {} (expected {DSA_TOPK})",
                d.top_k
            ));
        }
        let flags = d.flags.bits();
        if (flags & !DSA_F_KNOWN) != 0 || (flags & DSA_F_CAUSAL) == 0 {
            return Err(format!("DSA_ARGS: invalid flags 0x{flags:x}"));
        }

        let tab = &self.sessions[session];
        for (name, sl) in [
            ("Q", d.q_slot),
            ("KV", d.kv_slot),
            ("IDX", d.idx_slot),
            ("O", d.o_slot),
        ] {
            if sl as usize >= tab.len() {
                return Err(format!("DSA_ARGS: {name} slot {sl} not mapped"));
            }
        }
        for (name, off) in [
            ("q_off", d.q_off),
            ("k_off", d.k_off),
            ("v_off", d.v_off),
            ("idxk_off", d.idxk_off),
            ("idxq_off", d.idxq_off),
            ("proj_off", d.proj_off),
            ("o_off", d.o_off),
        ] {
            if !off.is_multiple_of(128) {
                return Err(format!("DSA_ARGS: {name} {off} not 128B aligned"));
            }
        }

        let nq = d.nq as usize;
        let nkv = d.nkv as usize;
        let q_pos0 = d.q_pos0 as usize;
        let top_k = d.top_k as usize;
        let hq = DSA_HQ as usize;
        let dim = DSA_D as usize;
        let ih = DSA_IH as usize;
        let d_idx = DSA_D_IDX as usize;

        let q_bytes = nq as u64 * hq as u64 * dim as u64 * 2;
        let kv_bytes = nkv as u64 * dim as u64 * 2;
        let idxk_bytes = nkv as u64 * d_idx as u64 * 2;
        let idxq_bytes = nq as u64 * ih as u64 * d_idx as u64 * 2;
        let proj_bytes = (nq as u64 * ih as u64 * 4 + 127) & !127u64;
        let o_bytes = q_bytes;

        let check_bounds = |name: &str, sl: u32, off: u32, len: u64| -> Result<(), String> {
            let cap = tab[sl as usize].len as u64;
            if off as u64 + len > cap {
                Err(format!(
                    "DSA_ARGS: {name} {off} + {len} past slot len {cap}"
                ))
            } else {
                Ok(())
            }
        };
        check_bounds("Q", d.q_slot, d.q_off, q_bytes)?;
        check_bounds("K", d.kv_slot, d.k_off, kv_bytes)?;
        check_bounds("V", d.kv_slot, d.v_off, kv_bytes)?;
        check_bounds("idx_K", d.kv_slot, d.idxk_off, idxk_bytes)?;
        check_bounds("idx_Q", d.idx_slot, d.idxq_off, idxq_bytes)?;
        check_bounds("proj", d.idx_slot, d.proj_off, proj_bytes)?;
        check_bounds("O", d.o_slot, d.o_off, o_bytes)?;

        let overlaps = |s0: u32, o0: u32, l0: u64, s1: u32, o1: u32, l1: u64| -> bool {
            s0 == s1 && (o0 as u64) < (o1 as u64 + l1) && (o1 as u64) < (o0 as u64 + l0)
        };
        if overlaps(d.o_slot, d.o_off, o_bytes, d.q_slot, d.q_off, q_bytes)
            || overlaps(d.o_slot, d.o_off, o_bytes, d.kv_slot, d.k_off, kv_bytes)
            || overlaps(d.o_slot, d.o_off, o_bytes, d.kv_slot, d.v_off, kv_bytes)
            || overlaps(
                d.o_slot, d.o_off, o_bytes, d.kv_slot, d.idxk_off, idxk_bytes,
            )
            || overlaps(
                d.o_slot, d.o_off, o_bytes, d.idx_slot, d.idxq_off, idxq_bytes,
            )
            || overlaps(
                d.o_slot, d.o_off, o_bytes, d.idx_slot, d.proj_off, proj_bytes,
            )
        {
            return Err("DSA_ARGS: output buffer overlaps an input buffer".into());
        }

        let nkv_eff = d.q_pos0 + d.nq;
        let n_kblk = nkv_eff.div_ceil(crate::DSA_BK);
        let need_idx = nkv_eff > d.top_k;
        let vtcm_req = if nkv_eff > DSA_MAX_N {
            crate::dsa_stream_vtcm_bytes()
        } else {
            crate::dsa_vtcm_bytes(n_kblk, need_idx)
        };
        if (self.vtcm as u64) < vtcm_req {
            return Err(format!(
                "DSA_ARGS: vtcm {} below required {vtcm_req}",
                self.vtcm
            ));
        }

        if self.validating {
            return Ok(GemmStats::default());
        }

        let q_bytes_s = unsafe {
            std::slice::from_raw_parts(
                tab[d.q_slot as usize].ptr.add(d.q_off as usize),
                q_bytes as usize,
            )
        };
        let k_bytes_s = unsafe {
            std::slice::from_raw_parts(
                tab[d.kv_slot as usize].ptr.add(d.k_off as usize),
                kv_bytes as usize,
            )
        };
        let v_bytes_s = unsafe {
            std::slice::from_raw_parts(
                tab[d.kv_slot as usize].ptr.add(d.v_off as usize),
                kv_bytes as usize,
            )
        };
        let idxk_bytes_s = unsafe {
            std::slice::from_raw_parts(
                tab[d.kv_slot as usize].ptr.add(d.idxk_off as usize),
                idxk_bytes as usize,
            )
        };
        let idxq_bytes_s = unsafe {
            std::slice::from_raw_parts(
                tab[d.idx_slot as usize].ptr.add(d.idxq_off as usize),
                idxq_bytes as usize,
            )
        };
        let proj_raw_bytes = nq * ih * 4;
        let proj_bytes_s = unsafe {
            std::slice::from_raw_parts(
                tab[d.idx_slot as usize].ptr.add(d.proj_off as usize),
                proj_raw_bytes,
            )
        };
        let o_ptr = unsafe { tab[d.o_slot as usize].ptr.add(d.o_off as usize) };

        let scale = 1.0f64 / (dim as f64).sqrt();
        let idx_scale = 1.0f64 / ((ih * d_idx) as f64).sqrt();
        let mut cands = Vec::<(f64, usize)>::with_capacity(nkv);
        let mut sel = vec![false; nkv];
        let mut scores = vec![0.0f64; nkv];
        let mut acc = vec![0.0f64; dim];
        let mut q_row = vec![0.0f64; dim];
        let mut iq_row = vec![0.0f64; ih * d_idx];

        let mut total_steps = 0u32;
        for t in 0..nq {
            let n_keys = (q_pos0 + t + 1).min(nkv);
            sel[..n_keys].fill(false);
            if n_keys <= top_k {
                sel[..n_keys].fill(true);
            } else {
                for (x, slot) in iq_row.iter_mut().enumerate().take(ih * d_idx) {
                    *slot = half_to_f32(u16_at(idxq_bytes_s, (t * ih * d_idx + x) * 2)) as f64;
                }
                let p_vals: [f64; 4] = std::array::from_fn(|h| {
                    let off = (t * ih + h) * 4;
                    let bits = u32::from_le_bytes(proj_bytes_s[off..off + 4].try_into().unwrap());
                    f32::from_bits(bits) as f64 * idx_scale
                });
                cands.clear();
                for i in 0..n_keys {
                    let mut sc = 0.0f64;
                    let ik_base = i * d_idx * 2;
                    for (h, &ph) in p_vals.iter().enumerate() {
                        let mut dot = 0.0f64;
                        let iq_h = &iq_row[h * d_idx..(h + 1) * d_idx];
                        for (j, &qv) in iq_h.iter().enumerate() {
                            dot += qv * half_to_f32(u16_at(idxk_bytes_s, ik_base + j * 2)) as f64;
                        }
                        if dot > 0.0 {
                            sc += dot * ph;
                        }
                    }
                    if sc == 0.0 {
                        sc = 0.0; // canonicalize -0.0 to +0.0
                    }
                    cands.push((sc, i));
                }
                cands.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                for &(_, idx) in &cands[..top_k] {
                    sel[idx] = true;
                }
            }

            for h in 0..hq {
                let q_base = (t * hq + h) * dim * 2;
                for (j, qv) in q_row.iter_mut().enumerate() {
                    *qv = half_to_f32(u16_at(q_bytes_s, q_base + j * 2)) as f64;
                }
                let mut mx = f64::NEG_INFINITY;
                for i in 0..n_keys {
                    if !sel[i] {
                        continue;
                    }
                    let k_base = i * dim * 2;
                    let mut dot = 0.0f64;
                    for (j, &qv) in q_row.iter().enumerate() {
                        dot += qv * half_to_f32(u16_at(k_bytes_s, k_base + j * 2)) as f64;
                    }
                    let s = dot * scale;
                    scores[i] = s;
                    if s > mx {
                        mx = s;
                    }
                }
                let mut lsum = 0.0f64;
                acc.fill(0.0);
                for i in 0..n_keys {
                    if !sel[i] {
                        continue;
                    }
                    let w = (scores[i] - mx).exp();
                    lsum += w;
                    let v_base = i * dim * 2;
                    for (j, av) in acc.iter_mut().enumerate() {
                        *av += w * half_to_f32(u16_at(v_bytes_s, v_base + j * 2)) as f64;
                    }
                }
                let inv_l = 1.0 / lsum;
                let o_base = (t * hq + h) * dim * 2;
                for (j, &av) in acc.iter().enumerate() {
                    let oh = f32_to_half((av * inv_l) as f32).to_le_bytes();
                    unsafe {
                        std::ptr::copy_nonoverlapping(oh.as_ptr(), o_ptr.add(o_base + j * 2), 2);
                    }
                }
            }
            if t.is_multiple_of(16) {
                total_steps += (q_pos0 + t + 1).min(nkv).div_ceil(crate::DSA_BK as usize) as u32;
            }
        }

        Ok(GemmStats {
            wall_s: t0.elapsed().as_secs_f64(),
            steps: total_steps,
            r: crate::DSA_R,
            c: crate::DSA_CK,
            ..Default::default()
        })
    }

    fn nemo_gdp(
        &mut self,
        session: usize,
        p: &crate::NemoGdpParams,
    ) -> Result<crate::NemoGdpStats, String> {
        self.vdraft = None;
        let t0 = Instant::now();
        if (self.moe_caps & crate::CAP_NEMO_GDP) == 0 {
            return Err("oxn: nemo_gdp unsupported by backend".into());
        }
        if session >= self.sessions.len() {
            return Err(format!(
                "NEMO_GDP_SESSION: session {session} out of range (have {})",
                self.sessions.len()
            ));
        }
        let _ = p.try_to_wire_args()?;
        let t_len = p.t as usize;
        let h_len = p.h as usize;
        let dk = p.dk as usize;
        let dv = p.dv as usize;
        let state_bytes = h_len * dk * dv * 4;
        if state_bytes as u64 > crate::NEMO_GDP_MAX_STATE_BYTES {
            return Err(format!(
                "NEMO_GDP_ARGS: state_bytes {state_bytes} exceeds limit"
            ));
        }
        let vtcm_min = crate::nemo_gdp_vtcm_min_bytes(p.h, p.dk, p.dv);
        if vtcm_min > self.vtcm_bytes() as u64 {
            return Err(format!(
                "NEMO_GDP_ARGS: vtcm {} < min {vtcm_min}",
                self.vtcm_bytes()
            ));
        }
        let tab = &self.sessions[session];
        for (name, sl) in [
            ("MIXED", p.mixed_slot),
            ("AB", p.ab_slot),
            ("STATE_IN", p.state_in_slot),
            ("STATE_OUT", p.state_out_slot),
            ("OUT", p.out_slot),
        ] {
            if sl as usize >= tab.len() {
                return Err(format!("NEMO_GDP_ARGS: {name} slot {sl} not mapped"));
            }
        }
        for (name, off) in [
            ("mixed_off", p.mixed_off),
            ("alpha_off", p.alpha_off),
            ("beta_off", p.beta_off),
            ("state_in_off", p.state_in_off),
            ("state_out_off", p.state_out_off),
            ("out_off", p.out_off),
        ] {
            if off & 127 != 0 {
                return Err(format!("NEMO_GDP_ARGS: {name} {off} not 128B aligned"));
            }
        }
        let align128 = |n: usize| (n + 127) & !127;
        let mixed_bytes = t_len * h_len * (4 * dk + 3 * dv) * 4;
        let alpha_bytes = align128(t_len * h_len * 4);
        let beta_bytes = align128(t_len * 3 * h_len * 4);
        let out_bytes = t_len * h_len * dv * 4;
        let check_bounds = |name: &str, sl: u32, off: u32, len: usize| -> Result<(), String> {
            let cap = tab[sl as usize].len;
            if (off as u64) + (len as u64) > cap as u64 {
                return Err(format!("NEMO_GDP_ARGS: {name} out of bounds"));
            }
            Ok(())
        };
        check_bounds("mixed", p.mixed_slot, p.mixed_off, mixed_bytes)?;
        check_bounds("alpha", p.ab_slot, p.alpha_off, alpha_bytes)?;
        check_bounds("beta", p.ab_slot, p.beta_off, beta_bytes)?;
        check_bounds("state_in", p.state_in_slot, p.state_in_off, state_bytes)?;
        check_bounds("state_out", p.state_out_slot, p.state_out_off, state_bytes)?;
        check_bounds("out", p.out_slot, p.out_off, out_bytes)?;
        let overlap = |s0: u32, o0: u32, l0: usize, s1: u32, o1: u32, l1: usize| {
            s0 == s1
                && (o0 as u64) < (o1 as u64) + (l1 as u64)
                && (o1 as u64) < (o0 as u64) + (l0 as u64)
        };
        if overlap(
            p.ab_slot,
            p.alpha_off,
            alpha_bytes,
            p.ab_slot,
            p.beta_off,
            beta_bytes,
        ) {
            return Err("NEMO_GDP_ARGS: alpha overlaps beta".into());
        }
        let inplace = p.state_out_slot == p.state_in_slot && p.state_out_off == p.state_in_off;
        if !inplace
            && overlap(
                p.state_out_slot,
                p.state_out_off,
                state_bytes,
                p.state_in_slot,
                p.state_in_off,
                state_bytes,
            )
        {
            return Err("NEMO_GDP_ARGS: partial state overlap".into());
        }
        if overlap(
            p.state_out_slot,
            p.state_out_off,
            state_bytes,
            p.mixed_slot,
            p.mixed_off,
            mixed_bytes,
        ) || overlap(
            p.state_out_slot,
            p.state_out_off,
            state_bytes,
            p.ab_slot,
            p.alpha_off,
            alpha_bytes,
        ) || overlap(
            p.state_out_slot,
            p.state_out_off,
            state_bytes,
            p.ab_slot,
            p.beta_off,
            beta_bytes,
        ) || overlap(
            p.out_slot,
            p.out_off,
            out_bytes,
            p.mixed_slot,
            p.mixed_off,
            mixed_bytes,
        ) || overlap(
            p.out_slot,
            p.out_off,
            out_bytes,
            p.ab_slot,
            p.alpha_off,
            alpha_bytes,
        ) || overlap(
            p.out_slot, p.out_off, out_bytes, p.ab_slot, p.beta_off, beta_bytes,
        ) || overlap(
            p.out_slot,
            p.out_off,
            out_bytes,
            p.state_in_slot,
            p.state_in_off,
            state_bytes,
        ) || overlap(
            p.out_slot,
            p.out_off,
            out_bytes,
            p.state_out_slot,
            p.state_out_off,
            state_bytes,
        ) {
            return Err("NEMO_GDP_ARGS: buffer overlap".into());
        }

        // Snapshot all inputs before mutating state_out or out (handles in-place cleanly).
        let read_f32s = |sl: u32, off: u32, count: usize| -> Vec<f32> {
            let b = &tab[sl as usize];
            let mut out = vec![0f32; count];
            // SAFETY: bounds checked above against b.len.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    b.ptr.add(off as usize),
                    out.as_mut_ptr().cast::<u8>(),
                    count * 4,
                );
            }
            out
        };
        let n_tok = h_len * (4 * dk + 3 * dv);
        let mixed = read_f32s(p.mixed_slot, p.mixed_off, t_len * n_tok);
        let alpha = read_f32s(p.ab_slot, p.alpha_off, t_len * h_len);
        let beta = read_f32s(p.ab_slot, p.beta_off, t_len * 3 * h_len);
        let mut state = read_f32s(p.state_in_slot, p.state_in_off, h_len * dk * dv);
        let mut out = vec![0f32; t_len * h_len * dv];

        let pre_norm = (p.flags & crate::NEMO_GDP_F_PRE_NORM) != 0;
        let out_thd = (p.flags & crate::NEMO_GDP_F_OUT_THD) != 0;
        let inv_dk = (dk as f32).sqrt().recip();
        let map = [1usize, 2, 3, 0];
        let mut keys = vec![0f32; 4 * dk];
        let mut acc = vec![0f32; dv];
        let mut diff = vec![0f32; dv];

        for h in 0..h_len {
            let sh = &mut state[h * dk * dv..(h + 1) * dk * dv];
            for t in 0..t_len {
                let qk = &mixed[t * n_tok..][..4 * h_len * dk];
                let val = &mixed[t * n_tok + 4 * h_len * dk..][..3 * h_len * dv];
                for (i, &stripe) in map.iter().enumerate() {
                    let src = &qk[(stripe * h_len + h) * dk..][..dk];
                    let dst = &mut keys[i * dk..(i + 1) * dk];
                    if pre_norm {
                        dst.copy_from_slice(src);
                    } else {
                        let sum: f32 = src.iter().map(|x| x * x).sum();
                        let r = (sum + 1e-6f32).sqrt().recip();
                        for (d, &x) in dst.iter_mut().zip(src) {
                            *d = x * r;
                        }
                    }
                }
                let a = alpha[t * h_len + h];
                acc.fill(-0.0);
                for (k, &kk) in keys[..dk].iter().enumerate() {
                    let row = &mut sh[k * dv..(k + 1) * dv];
                    for (x, y) in row.iter_mut().zip(&mut acc) {
                        *x *= a;
                        *y += *x * kk;
                    }
                }
                for i in 0..3 {
                    let vi = &val[(i * h_len + h) * dv..][..dv];
                    let bi = beta[t * 3 * h_len + i * h_len + h];
                    for ((d, &v), &pred) in diff.iter_mut().zip(vi).zip(&acc) {
                        *d = (v - pred) * bi;
                    }
                    acc.fill(-0.0);
                    for k in 0..dk {
                        let kk = keys[i * dk + k];
                        let qn = keys[(i + 1) * dk + k];
                        let row = &mut sh[k * dv..(k + 1) * dv];
                        for ((x, y), &d) in row.iter_mut().zip(&mut acc).zip(&diff) {
                            *x += d * kk;
                            *y += *x * qn;
                        }
                    }
                }
                let dst = if out_thd {
                    &mut out[(t * h_len + h) * dv..][..dv]
                } else {
                    &mut out[(h * t_len + t) * dv..][..dv]
                };
                for (d, &v) in dst.iter_mut().zip(&acc) {
                    *d = v * inv_dk;
                }
            }
        }

        let so_buf = &self.sessions[session][p.state_out_slot as usize];
        let o_buf = &self.sessions[session][p.out_slot as usize];
        // SAFETY: bounds, non-readonly, and non-overlap verified above.
        unsafe {
            std::ptr::copy_nonoverlapping(
                state.as_ptr().cast::<u8>(),
                so_buf.ptr.add(p.state_out_off as usize),
                state_bytes,
            );
            std::ptr::copy_nonoverlapping(
                out.as_ptr().cast::<u8>(),
                o_buf.ptr.add(p.out_off as usize),
                out_bytes,
            );
        }

        Ok(crate::NemoGdpStats {
            wall_s: t0.elapsed().as_secs_f64(),
            chunk_t: p.t.min(48),
            nchunks: p.t.div_ceil(p.t.min(48)),
            nw: 1,
            vtcm_used: vtcm_min as u32,
            ..Default::default()
        })
    }

    fn vtcm_draft_load(
        &mut self,
        session: usize,
        slot: u32,
        off: u32,
        bytes: u32,
        expected_crc: Option<u32>,
    ) -> Result<VtcmDraftLoadStats, String> {
        use crate::{vdraft as v1, vdraft_v2 as v2};
        use v1::VDRAFT_MAGIC;
        let (size, minimum) = if bytes as usize == v2::VDRAFT_PAYLOAD_BYTES {
            if expected_crc.is_none() || self.moe_caps & crate::CAP_VTCM_DRAFT_INT4 == 0 {
                return Err("OXVD02 unsupported".into());
            }
            (v2::VDRAFT_PAYLOAD_BYTES, v2::VDRAFT_VTCM_MIN_BYTES)
        } else {
            (v1::VDRAFT_PAYLOAD_BYTES, v1::VDRAFT_VTCM_MIN_BYTES)
        };
        let t0 = Instant::now();
        if (self.moe_caps & CAP_VTCM_DRAFT) == 0 {
            return Err("oxn: vtcm_draft unsupported by backend".into());
        }
        if session >= self.sessions.len() {
            return Err(format!("VDRAFT_SESSION: session {session} out of range"));
        }
        if self.vtcm < minimum {
            return Err(format!(
                "VDRAFT_ARGS: vtcm {} < minimum {minimum}",
                self.vtcm
            ));
        }
        if (off & 127) != 0 {
            return Err(format!("VDRAFT_ARGS: unaligned offset {off}"));
        }
        if bytes as usize != size {
            return Err(format!("VDRAFT_ARGS: payload bytes {bytes} != {size}"));
        }
        let s = self.sessions[session]
            .get(slot as usize)
            .ok_or_else(|| format!("VDRAFT_ARGS: slot {slot} not mapped"))?;
        if (off as u64) + (bytes as u64) > s.len as u64 {
            return Err("VDRAFT_ARGS: payload out of slot bounds".into());
        }
        self.vdraft = None;
        let payload =
            unsafe { std::slice::from_raw_parts(s.ptr.add(off as usize), bytes as usize) };
        let st = VtcmDraftEmuState::from_payload(session, payload)?;
        if let Some(want) = expected_crc {
            if st.crc != want {
                return Err(format!(
                    "VDRAFT_KERNEL: CRC mismatch got 0x{:08x} expected 0x{want:08x}",
                    st.crc
                ));
            }
        }
        let crc = st.crc;
        self.vdraft = Some(Box::new(st));
        let wall_s = t0.elapsed().as_secs_f64();
        Ok(VtcmDraftLoadStats {
            crc,
            payload_bytes: size as u32,
            vtcm_min_bytes: minimum,
            dsp_us: (wall_s * 1e6) as u32,
            wall_s,
            pcycles: 0,
            magic: VDRAFT_MAGIC,
        })
    }

    fn vtcm_draft_reset_kv(&mut self, session: usize) -> Result<VtcmDraftKvStats, String> {
        let t0 = Instant::now();
        if (self.moe_caps & CAP_VTCM_DRAFT) == 0 {
            return Err("oxn: vtcm_draft unsupported by backend".into());
        }
        let st = self
            .vdraft
            .as_mut()
            .filter(|st| st.session == session)
            .ok_or_else(|| "VDRAFT_KERNEL: model not loaded".to_string())?;
        st.kv_pos = 0;
        st.kv_floor = 0;
        let wall_s = t0.elapsed().as_secs_f64();
        Ok(VtcmDraftKvStats {
            crc: st.crc,
            kv_pos: 0,
            dsp_us: (wall_s * 1e6) as u32,
            wall_s,
            magic: crate::vdraft::VDRAFT_MAGIC,
        })
    }

    fn vtcm_draft_rewind_kv(
        &mut self,
        session: usize,
        new_pos: u32,
    ) -> Result<VtcmDraftKvStats, String> {
        let t0 = Instant::now();
        if (self.moe_caps & CAP_VTCM_DRAFT) == 0 {
            return Err("oxn: vtcm_draft unsupported by backend".into());
        }
        let st = self
            .vdraft
            .as_mut()
            .filter(|st| st.session == session)
            .ok_or_else(|| "VDRAFT_KERNEL: model not loaded".to_string())?;
        if new_pos > st.kv_pos {
            return Err(format!(
                "VDRAFT_ARGS: rewind new_pos {new_pos} > current kv_pos {}",
                st.kv_pos
            ));
        }
        if new_pos < st.kv_floor {
            return Err(format!(
                "VDRAFT_ARGS: rewind {new_pos} precedes oldest recoverable position {}",
                st.kv_floor
            ));
        }
        for p in (new_pos.max(crate::vdraft::VDRAFT_WINDOW as u32)..st.kv_pos).rev() {
            st.transfer_slot(p as usize, true);
        }
        st.kv_pos = new_pos;
        let wall_s = t0.elapsed().as_secs_f64();
        Ok(VtcmDraftKvStats {
            crc: st.crc,
            kv_pos: new_pos,
            dsp_us: (wall_s * 1e6) as u32,
            wall_s,
            magic: crate::vdraft::VDRAFT_MAGIC,
        })
    }

    fn vtcm_draft_crc(&mut self, session: usize) -> Result<VtcmDraftCrcStats, String> {
        let t0 = Instant::now();
        if (self.moe_caps & CAP_VTCM_DRAFT) == 0 {
            return Err("oxn: vtcm_draft unsupported by backend".into());
        }
        let st = self
            .vdraft
            .as_ref()
            .filter(|st| st.session == session)
            .ok_or_else(|| "VDRAFT_KERNEL: model not loaded".to_string())?;
        let live = crate::vdraft::fnv1a32(&st.raw_payload);
        if live != st.crc {
            return Err(format!(
                "VDRAFT_KERNEL: live CRC 0x{live:08x} != expected 0x{:08x}",
                st.crc
            ));
        }
        let wall_s = t0.elapsed().as_secs_f64();
        Ok(VtcmDraftCrcStats {
            live_crc: live,
            expected_crc: st.crc,
            ok: true,
            kv_pos: st.kv_pos,
            dsp_us: (wall_s * 1e6) as u32,
            wall_s,
            magic: crate::vdraft::VDRAFT_MAGIC,
        })
    }

    fn vtcm_draft_step(
        &mut self,
        session: usize,
        target_h_slot: u32,
        target_h_off: u32,
        target_h_bytes: u32,
        steps: u32,
        seed_tok: u32,
    ) -> Result<VtcmDraftStepStats, String> {
        use crate::{vdraft as v1, vdraft_v2 as v2};
        use v1::{VDRAFT_MAGIC, VDRAFT_MAX_STEPS};
        let (hidden, vocab, minimum) = if self.vdraft.as_ref().is_some_and(|st| st.int4) {
            (v2::VDRAFT_H, v2::VDRAFT_VOCAB, v2::VDRAFT_VTCM_MIN_BYTES)
        } else {
            (v1::VDRAFT_H, v1::VDRAFT_VOCAB, v1::VDRAFT_VTCM_MIN_BYTES)
        };
        let t0 = Instant::now();
        if (self.moe_caps & CAP_VTCM_DRAFT) == 0 {
            return Err("oxn: vtcm_draft unsupported by backend".into());
        }
        if session >= self.sessions.len() {
            return Err(format!("VDRAFT_SESSION: session {session} out of range"));
        }
        if self.vtcm < minimum {
            return Err("VDRAFT_ARGS: insufficient VTCM".into());
        }
        if (target_h_off & 127) != 0 {
            return Err(format!("VDRAFT_ARGS: unaligned offset {target_h_off}"));
        }
        if target_h_bytes as usize != (hidden * 2) {
            return Err(format!(
                "VDRAFT_ARGS: target_h bytes {target_h_bytes} != {}",
                hidden * 2
            ));
        }
        if steps == 0 || steps as usize > VDRAFT_MAX_STEPS {
            return Err(format!("VDRAFT_ARGS: invalid steps {steps}"));
        }
        if seed_tok as usize >= vocab {
            return Err(format!("VDRAFT_ARGS: seed_tok {seed_tok} out of range"));
        }
        let s = self.sessions[session]
            .get(target_h_slot as usize)
            .ok_or_else(|| format!("VDRAFT_ARGS: slot {target_h_slot} not mapped"))?;
        if (target_h_off as u64) + (target_h_bytes as u64) > s.len as u64 {
            return Err("VDRAFT_ARGS: target_h out of slot bounds".into());
        }
        let target_h_bytes_slice = unsafe {
            std::slice::from_raw_parts(s.ptr.add(target_h_off as usize), target_h_bytes as usize)
        };
        let mut target_h = vec![0.0f32; hidden];
        for (i, dst) in target_h.iter_mut().enumerate() {
            let bits =
                u16::from_le_bytes([target_h_bytes_slice[i * 2], target_h_bytes_slice[i * 2 + 1]]);
            *dst = half_to_f32(bits);
        }
        let st = self
            .vdraft
            .as_mut()
            .filter(|st| st.session == session)
            .ok_or_else(|| "VDRAFT_KERNEL: model not loaded".to_string())?;
        if st.kv_pos > u32::MAX - steps {
            return Err("VDRAFT_ARGS: kv_pos overflow".into());
        }
        let mut tokens = [0u32; 4];
        let mut logits = [0.0f32; 4];
        let mut cur_tok = seed_tok;
        let kv_pos0 = st.kv_pos;
        for i in 0..steps as usize {
            let (tok, logit) = st.step_one(&target_h, cur_tok, kv_pos0 + i as u32);
            tokens[i] = tok;
            logits[i] = logit;
            cur_tok = tok;
        }
        st.kv_pos = kv_pos0 + steps;
        let wall_s = t0.elapsed().as_secs_f64();
        Ok(VtcmDraftStepStats {
            steps,
            tokens,
            logits,
            kv_pos: st.kv_pos,
            dsp_us: (wall_s * 1e6) as u32,
            wall_s,
            crc: st.crc,
            magic: VDRAFT_MAGIC,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AttnFlags, BatchOp, ATTN_GATE_NONE};

    fn rng(s: &mut u32) -> u32 {
        let mut x = *s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        *s = x;
        x
    }

    /// uniform in [-scale, scale)
    fn rand_f(s: &mut u32, scale: f32) -> f32 {
        let u = (rng(s) >> 8) as f32 * (1.0 / 16_777_216.0);
        (2.0 * u - 1.0) * scale
    }

    fn round_up(n: usize) -> usize {
        n.div_ceil(ALIGN) * ALIGN
    }

    fn write_u16(buf: &Buf, byte_off: usize, vals: &[u16]) {
        for (i, v) in vals.iter().enumerate() {
            let b = v.to_le_bytes();
            unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), buf.ptr.add(byte_off + 2 * i), 2) };
        }
    }

    #[test]
    fn rms_quant_edge() {
        let mut emu = Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL);
        check_rms(&mut emu);
        assert!(emu.ffn_edge.is_none());
    }

    #[cfg(all(feature = "device", target_arch = "aarch64", target_os = "linux"))]
    #[test]
    #[ignore = "attended v73 RMSNorm and W8A8 parity"]
    fn rms_quant_live() {
        check_rms(&mut crate::device::Device::open(1).unwrap());
    }

    fn check_rms(be: &mut dyn Backend) {
        be.set_resmode(0, true).unwrap();
        check_rms_config(be, 256, false);
        check_rms_config(be, 512, true);
    }

    fn check_rms_config(be: &mut dyn Backend, k_blk: u32, fwht64: bool) {
        const T: usize = 64;
        const K: usize = 512;
        const O: usize = 256;
        let mut seed = 713;
        let weights: Vec<_> = (0..K * O).map(|_| rand_f(&mut seed, 0.125)).collect();
        let mut packed = vec![0; w8a8_weight_bytes(O as u32, K as u32, k_blk)];
        crate::wfmt::pack_w8a8_from_f32(&mut packed, &weights, O, K, k_blk as usize, fwht64);
        let w = be.alloc(0, round_up(packed.len())).unwrap();
        let gamma = be.alloc(0, round_up(4 * K + 2 * T * K)).unwrap();
        let x = be.alloc(0, 2 * T * K).unwrap();
        let y = be.alloc(0, 2 * T * O).unwrap();
        let cmd = be.alloc(0, 4096).unwrap();
        let scales: Vec<_> = (0..K).map(|i| 0.5 + (i % 5) as f32 * 0.125).collect();
        let args = GemmW8a8Args {
            x_slot: x.slot,
            w_slot: w.slot,
            y_slot: y.slot,
            t: T as u32,
            k: K as u32,
            o: O as u32,
            k_blk,
            flags: W8A8_F_X_TILES | if fwht64 { W8A8_F_FWHT64 } else { 0 },
            ..Default::default()
        };
        let pair = BatchCmd::rms_quant_pair(&args, gamma.slot, 0, be.vtcm_bytes()).unwrap();
        for (idx, value) in [
            (1, 1),
            (2, u32::MAX),
            (3, 1),
            (4, u32::MAX),
            (6, 0),
            (7, 768),
            (8, 2),
            (13, 1),
        ] {
            let mut bad = pair;
            bad[0].a[idx] = value;
            assert!(crate::ffn_edge_bytes(&bad, 8 << 20).is_none());
        }
        // SAFETY: fresh exclusive mappings cover the packed bytes, 512
        // aligned floats and two 64-byte commands respectively.
        unsafe {
            std::ptr::copy_nonoverlapping(packed.as_ptr(), w.ptr, packed.len());
            std::ptr::copy_nonoverlapping(scales.as_ptr(), gamma.ptr.cast(), K);
            std::ptr::copy_nonoverlapping(pair.as_ptr(), cmd.ptr.cast(), 2);
        }
        let input: Vec<_> = (0..T * K)
            .map(|_| f32_to_half(rand_f(&mut seed, 2.)))
            .collect();
        let batch = BatchArgs {
            cmd_slot: cmd.slot,
            cmd_off: 0,
            count: 2,
            flags: crate::BATCH_F_VTCM_FFN,
        };
        assert!(BatchCmd::rms_quant_pair(&args, gamma.slot, 0, 2 << 20).is_none());
        let mut norm = vec![0; T * K];
        let mut plain = Vec::new();
        let mut fused = Vec::new();
        let pos = |m, j| (m / 32 * K / 32 + j / 32) * 1024 + tile_idx(m, j);
        let mut exceptional = input.clone();
        for (m, j, bits) in [
            (0, 0, 0x0001),
            (0, 32, 0x83ff),
            (1, 1, 0x8000),
            (1, 34, 0x0003),
            (2, 63, 0x7c00),
            (3, 66, 0xfc00),
            (4, 78, 0x7c01),
            (5, 511, 0xfe34),
        ] {
            exceptional[pos(m, j)] = bits;
        }
        for iter in 0..=12 {
            let edge_cases = iter == 12;
            let input = if edge_cases { &exceptional } else { &input };
            let start = Instant::now();
            for m in 0..T {
                let value = |j| half_to_f32(input[pos(m, j)]);
                let inv = ((0..K).map(|j| value(j) * value(j)).sum::<f32>() / K as f32 + 1e-6)
                    .sqrt()
                    .recip();
                for (j, &g) in scales.iter().enumerate() {
                    norm[pos(m, j)] = rms_to_half(value(j) * inv * g);
                }
            }
            write_u16(&x, 0, &norm);
            be.gemm_w8a8(0, &args).unwrap();
            if iter != 0 && !edge_cases {
                plain.push(start.elapsed().as_micros());
            }
            let want = read_u16(&y, 0, T * O);
            write_u16(&x, 0, input);
            write_u16(&y, 0, &vec![0; T * O]);
            let start = Instant::now();
            if iter == 0 || edge_cases {
                if edge_cases {
                    assert!((1..0x400).contains(&norm[pos(1, 34)]));
                    assert_eq!(norm[pos(1, 1)], 0x8000);
                    for (m, j) in [(2, 63), (3, 66), (4, 78), (5, 511)] {
                        assert_eq!(norm[pos(m, j)], 0x7e00);
                    }
                    for m in [4, 5] {
                        assert!((0..K).all(|j| norm[pos(m, j)] == 0x7e00));
                    }
                }
                write_u16(&gamma, 4 * K, &norm);
                let mut checked = pair;
                checked[0].a[8] = 1;
                // SAFETY: the previous operation completed and the command mapping holds two records.
                unsafe {
                    std::ptr::copy_nonoverlapping(checked.as_ptr(), cmd.ptr.cast(), 2);
                }
            }
            be.batch(0, &batch).unwrap_or_else(|e| {
                panic!("RMS batch K_blk={k_blk}, edge cases={edge_cases}: {e}")
            });
            if iter == 0 {
                // SAFETY: synchronous completion releases the command mapping.
                unsafe { std::ptr::copy_nonoverlapping(pair.as_ptr(), cmd.ptr.cast(), 2) };
            } else if !edge_cases {
                fused.push(start.elapsed().as_micros());
            }
            assert_eq!(read_u16(&x, 0, T * K), *input);
            let got = read_u16(&y, 0, T * O);
            let max = got
                .iter()
                .zip(&want)
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap();
            assert!(max <= 1, "max output ULP {max}");
        }
        plain.sort_unstable();
        fused.sort_unstable();
        eprintln!(
            "64x512x256 K_blk={k_blk} FWHT64={fwht64} median_us host={} batch={}",
            plain[5], fused[5]
        );
        for buf in [cmd, y, x, gamma, w] {
            be.free_last(buf).unwrap();
        }
    }

    fn assert_ycol(row: &[u16], col: &[u16], rows: usize, cols: usize) {
        for r in 0..rows {
            for c in 0..cols {
                let i = (r * cols + c) * TILE_ELMS;
                let j = (c * rows + r) * TILE_ELMS;
                assert_eq!(row[i..i + TILE_ELMS], col[j..j + TILE_ELMS]);
            }
        }
    }

    fn read_u16(buf: &Buf, byte_off: usize, count: usize) -> Vec<u16> {
        let s = unsafe { std::slice::from_raw_parts(buf.ptr.add(byte_off), 2 * count) };
        (0..count).map(|i| u16_at(s, 2 * i)).collect()
    }

    // Compare disjoint outputs, including a shorter tail. An invalid
    // second pair must leave even the first output untouched.
    fn check_multi_ffn(dev: &mut dyn Backend) {
        use crate::{BatchCmd, BATCH_F_MULTI_FFN, BATCH_F_VTCM_FFN};
        let x = dev.alloc(0, 16384).unwrap();
        let y = dev.alloc(0, 16384).unwrap();
        let mid = dev.alloc(0, 8192).unwrap();
        let cmd = dev.alloc(0, 4096).unwrap();
        let mut seed = 1234;
        let mut weight = |o| {
            let mut packed = vec![0; crate::w8a8_weight_bytes(o, 64, 64)];
            let values: Vec<_> = (0..o * 64).map(|_| rand_f(&mut seed, 0.1)).collect();
            crate::wfmt::pack_w8a8_from_f32(&mut packed, &values, o as usize, 64, 64, false);
            let buf = dev.alloc(0, round_up(packed.len())).unwrap();
            // SAFETY: the fresh exclusive mapping covers the packed records.
            unsafe { std::ptr::copy_nonoverlapping(packed.as_ptr(), buf.ptr, packed.len()) };
            buf.slot
        };
        let gu = weight(128);
        let down = weight(64);
        let input: Vec<_> = (0..8192)
            .map(|_| f32_to_half(rand_f(&mut seed, 1.)))
            .collect();
        write_u16(&x, 0, &input);
        let poison = vec![0x7e01; 4096];
        write_u16(&mid, 0, &poison);
        let pair = |t, offset| {
            let up = GemmW8a8Args {
                x_slot: x.slot,
                x_off: offset,
                w_slot: gu,
                y_slot: mid.slot,
                t,
                k: 64,
                o: 128,
                k_blk: 64,
                flags: W8A8_F_SWIGLU,
                ..Default::default()
            };
            let dn = GemmW8a8Args {
                x_slot: mid.slot,
                x_off: 0,
                w_slot: down,
                y_slot: y.slot,
                y_off: offset,
                o: 64,
                flags: W8A8_F_X_TILES,
                ..up
            };
            [BatchCmd::gemm_w8a8(&up), BatchCmd::gemm_w8a8(&dn)]
        };
        let [a, b] = pair(64, 0);
        let [c, d] = pair(32, 8192);
        let upload = |list: [BatchCmd; 4]| {
            // SAFETY: the exclusive command mapping covers four 64-byte records.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    list.as_ptr().cast::<u8>(),
                    cmd.ptr,
                    std::mem::size_of_val(&list),
                )
            };
        };
        upload([a, b, c, d]);
        for cmd_off in [0, 128] {
            dev.batch(
                0,
                &BatchArgs {
                    cmd_slot: cmd.slot,
                    cmd_off,
                    count: 2,
                    flags: BATCH_F_VTCM_FFN,
                },
            )
            .unwrap();
        }
        let expected = read_u16(&y, 0, 6144);
        assert!(expected.iter().any(|&v| v != 0));
        let multi = BatchArgs {
            cmd_slot: cmd.slot,
            cmd_off: 0,
            count: 4,
            flags: BATCH_F_MULTI_FFN,
        };
        let zeros = vec![0; 6144];
        write_u16(&y, 0, &zeros);
        for invalid in [
            BatchArgs { count: 3, ..multi },
            BatchArgs {
                flags: BATCH_F_MULTI_FFN | BATCH_F_VTCM_FFN,
                ..multi
            },
        ] {
            assert!(dev.batch(0, &invalid).is_err());
        }
        let mut bad = d;
        bad.a[10] = 0;
        upload([a, b, c, bad]);
        assert!(dev.batch(0, &multi).is_err());
        assert!(!dev.session_failed());
        assert_eq!(read_u16(&y, 0, 6144), zeros);
        upload([a, b, c, d]);
        dev.batch(0, &multi).unwrap();
        assert_eq!(read_u16(&y, 0, 6144), expected);
        assert_eq!(read_u16(&mid, 0, 4096), poison);
    }

    #[test]
    fn multi_ffn_recovery() {
        check_multi_ffn(&mut Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL));
    }

    #[cfg(feature = "device")]
    #[test]
    #[ignore = "requires an attended v73 with the multi-FFN skeleton"]
    fn multi_ffn_recovery_live() {
        let mut dev = crate::device::Device::open(1).unwrap();
        check_multi_ffn(&mut dev);
        dev.close().unwrap();
    }

    // Isolate the packed transport from the existing Vhf vs scalar
    // activation and epilogue rounding. Compare all output bits on each backend.
    fn check_dense_w4_records(dev: &mut dyn Backend) {
        assert!(dev.supports_gemm_w4a8());
        let (t, k, o) = (96, 512, 544);
        let x = dev.alloc(0, round_up(t * k * 2)).unwrap();
        let y = dev.alloc(0, round_up(t * o * 2)).unwrap();
        let w = dev.alloc(0, round_up(o * k * 2)).unwrap();
        let mut seed = 817;
        let input: Vec<_> = (0..t * k)
            .map(|_| f32_to_half(rand_f(&mut seed, 1.)))
            .collect();
        write_u16(&x, 0, &input);
        for g in [64, 128] {
            let bytes = crate::w4a8_kblk_col_bytes(g);
            let mut packed = vec![0; bytes * (k / g as usize) * (o / 32)];
            let mut expanded = vec![];
            for rec in packed.chunks_exact_mut(bytes) {
                for n in 0..32 {
                    let data: Vec<_> = (0..g).map(|_| rand_f(&mut seed, 0.25)).collect();
                    crate::wfmt::pack_w4a8_record_row(rec, n, &data);
                }
                for block in rec[..bytes - 256].as_chunks::<128>().0 {
                    for shift in [0, 4] {
                        expanded
                            .extend(block.iter().map(|b| ((b >> shift) & 15u8).wrapping_sub(8)));
                    }
                }
                expanded.extend_from_slice(&rec[bytes - 256..]);
            }
            let mut run = |data: &[u8], flag| {
                let words: Vec<_> = data
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| u16::from_le_bytes([b[0], b[1]]))
                    .collect();
                write_u16(&w, 0, &words);
                dev.gemm_w8a8(
                    0,
                    &GemmW8a8Args {
                        x_slot: x.slot,
                        w_slot: w.slot,
                        y_slot: y.slot,
                        t: t as u32,
                        k: k as u32,
                        o: o as u32,
                        k_blk: g,
                        flags: W8A8_F_X_TILES | W8A8_F_YCOL | W8A8_F_2PASS | flag,
                        shift_plus_1: if g == 64 { 2 } else { 3 },
                        ..Default::default()
                    },
                )
                .unwrap();
                read_u16(&y, 0, t * o)
            };
            let expected = run(&expanded, 0);
            assert!(expected.iter().any(|&v| v != 0));
            let actual = run(&packed, crate::W8A8_F_W4);
            assert_eq!(
                actual
                    .iter()
                    .zip(expected)
                    .filter(|(a, b)| **a != *b)
                    .count(),
                0
            );
        }
    }

    #[test]
    fn dense_w4_matches_expanded_records() {
        check_dense_w4_records(&mut Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL));
    }

    #[cfg(feature = "device")]
    #[test]
    #[ignore = "requires v73 with dense W4A8"]
    fn dense_w4_matches_expanded_records_live() {
        check_dense_w4_records(&mut crate::device::Device::open(1).unwrap());
    }

    mod relu2;
    mod wave16;

    #[test]
    fn half_round_trip_all_patterns() {
        for h in 0..=u16::MAX {
            let f = half_to_f32(h);
            let is_nan = (h & 0x7c00) == 0x7c00 && (h & 0x3ff) != 0;
            if is_nan {
                assert!(f.is_nan(), "pattern 0x{h:04x} should decode to NaN");
                assert_eq!(f32_to_half(f) & 0x7c00, 0x7c00);
                assert_ne!(f32_to_half(f) & 0x3ff, 0);
            } else {
                assert_eq!(
                    f32_to_half(f),
                    h,
                    "pattern 0x{h:04x} ({f}) did not round-trip"
                );
            }
        }
    }

    #[test]
    fn half_ties_round_to_even() {
        // midpoints between adjacent positive finite halves; the result must be the one with an even bit pattern
        for h in 0u16..0x7bff {
            let mid = (half_to_f32(h) + half_to_f32(h + 1)) * 0.5;
            let even = if h & 1 == 0 { h } else { h + 1 };
            assert_eq!(f32_to_half(mid), even, "midpoint above 0x{h:04x}");
            assert_eq!(
                f32_to_half(-mid),
                even | 0x8000,
                "negative midpoint above 0x{h:04x}"
            );
        }
        assert_eq!(f32_to_half(65519.0), 0x7bff);
        assert_eq!(
            f32_to_half(65520.0),
            0x7c00,
            "65520 is the tie between max half and inf: even is inf"
        );
        assert_eq!(f32_to_half(f32::INFINITY), 0x7c00);
        assert_eq!(f32_to_half(1e-9), 0);
    }

    /// Logical X [T][K] -> activation tiles [rt][kt]; element (m,k) uses the row-paired index.
    fn pack_x(logical: &[u16], t: usize, k: usize) -> Vec<u16> {
        let nkt = k / 32;
        let mut out = vec![0u16; (t / 32) * nkt * TILE_ELMS];
        for m in 0..t {
            for kk in 0..k {
                out[((m / 32) * nkt + kk / 32) * TILE_ELMS + tile_idx(m, kk)] = logical[m * k + kk];
            }
        }
        out
    }

    /// Logical W [O][K] -> weight tiles [ot][kt]; element (k,n) uses the k-paired index.
    fn pack_w(logical: &[u16], o: usize, k: usize) -> Vec<u16> {
        let nkt = k / 32;
        let mut out = vec![0u16; (o / 32) * nkt * TILE_ELMS];
        for n in 0..o {
            for kk in 0..k {
                out[((n / 32) * nkt + kk / 32) * TILE_ELMS + tile_idx(kk, n)] = logical[n * k + kk];
            }
        }
        out
    }

    struct Case {
        t: usize,
        k: usize,
        o: usize,
        flags: u32,
        x: Vec<u16>,
        w_fp16: Vec<u16>,
        w_deq: Vec<f64>,
        w8: Vec<u8>,
    }

    /// Random X [T][K] and W [O][K]: fp16 weights, or W8 records (random int8 and random half scale per (n, k-block)).
    fn make_case(t: usize, k: usize, o: usize, w8: bool, seed: u32) -> Case {
        let mut s = seed;
        let xf: Vec<f32> = (0..t * k).map(|_| rand_f(&mut s, 1.0)).collect();
        let x: Vec<u16> = xf.iter().map(|&v| f32_to_half(v)).collect();
        let nkt = k / 32;
        if !w8 {
            let wf: Vec<f32> = (0..o * k)
                .map(|_| rand_f(&mut s, 1.0 / (k as f32).sqrt()))
                .collect();
            let wh: Vec<u16> = wf.iter().map(|&v| f32_to_half(v)).collect();
            let w_deq = wh.iter().map(|&h| half_to_f32(h) as f64).collect();
            let w_fp16 = pack_w(&wh, o, k);
            return Case {
                t,
                k,
                o,
                flags: 0,
                x: pack_x(&x, t, k),
                w_fp16,
                w_deq,
                w8: Vec::new(),
            };
        }
        let mut rec = vec![0u8; (o / 32) * nkt * W8_TILE_BYTES];
        let mut w_deq = vec![0f64; o * k];
        for n in 0..o {
            for kb in 0..nkt {
                let scale_bits =
                    f32_to_half(0.01 + 0.04 * (rng(&mut s) >> 8) as f32 / 16_777_216.0);
                let tile = (n / 32) * nkt + kb;
                let base = tile * W8_TILE_BYTES;
                let j = n % 32;
                rec[base + W8_SCALE_OFF + 2 * j..base + W8_SCALE_OFF + 2 * j + 2]
                    .copy_from_slice(&scale_bits.to_le_bytes());
                for kk in 0..32 {
                    let q = (rng(&mut s) % 255) as i32 - 127;
                    rec[base + tile_idx(kk, j)] = q as i8 as u8;
                    w_deq[n * k + kb * 32 + kk] = half_to_f32(scale_bits) as f64 * q as f64;
                }
            }
        }
        Case {
            t,
            k,
            o,
            flags: GF_W8,
            x: pack_x(&x, t, k),
            w_fp16: Vec::new(),
            w_deq,
            w8: rec,
        }
    }

    /// Runs the GEMM and returns the relative RMSE against the f64 reference of the same inputs.
    fn run_case(c: &Case, ycol: bool) -> f64 {
        let mut e = Emu::new(8 << 20, 1);
        let (t, k, o) = (c.t, c.k, c.o);
        let xb = e.alloc(0, round_up(2 * t * k)).unwrap();
        let wlen = if c.flags & GF_W8 != 0 {
            c.w8.len()
        } else {
            2 * o * k
        };
        let wb = e.alloc(0, round_up(wlen)).unwrap();
        let yb = e.alloc(0, round_up(2 * t * o)).unwrap();
        write_u16(&xb, 0, &c.x);
        if c.flags & GF_W8 != 0 {
            unsafe { std::ptr::copy_nonoverlapping(c.w8.as_ptr(), wb.ptr, c.w8.len()) };
        } else {
            write_u16(&wb, 0, &c.w_fp16);
        }
        let flags = c.flags | if ycol { GF_YCOL } else { 0 };
        let a = GemmArgs {
            x_slot: xb.slot,
            w_slot: wb.slot,
            y_slot: yb.slot,
            t: t as u32,
            k: k as u32,
            o: o as u32,
            flags,
            ..Default::default()
        };
        e.gemm(0, &a).unwrap();
        let yt = read_u16(&yb, 0, (t / 32) * (o / 32) * TILE_ELMS);
        let nrt = t / 32;
        let not = o / 32;
        let (mut se, mut sr) = (0f64, 0f64);
        for m in 0..t {
            for n in 0..o {
                let tile = if ycol {
                    (n / 32) * nrt + m / 32
                } else {
                    (m / 32) * not + n / 32
                };
                let got = half_to_f32(yt[tile * TILE_ELMS + tile_idx(m, n)]) as f64;
                let reference: f64 = (0..k)
                    .map(|kk| {
                        let xv = half_to_f32(read_x(&c.x, t, k, m, kk)) as f64;
                        xv * c.w_deq[n * k + kk]
                    })
                    .sum();
                se += (got - reference).powi(2);
                sr += reference * reference;
            }
        }
        (se / sr).sqrt()
    }

    fn read_x(xt: &[u16], _t: usize, k: usize, m: usize, kk: usize) -> u16 {
        let tile = (m / 32) * (k / 32) + kk / 32;
        xt[tile * TILE_ELMS + tile_idx(m, kk)]
    }

    #[test]
    fn gemm_fp16_matches_reference() {
        let c = make_case(64, 96, 160, false, 0x1234_5678);
        let rows = run_case(&c, false);
        assert!(rows < 1e-3, "row-major rel RMSE {rows}");
        let cols = run_case(&c, true);
        assert!(cols < 1e-3, "column-major rel RMSE {cols}");
    }

    #[test]
    fn gemm_w8_matches_dequantised_reference() {
        let c = make_case(64, 96, 160, true, 0x9abc_def1);
        let rel = run_case(&c, false);
        assert!(rel < 1e-3, "W8 rel RMSE {rel}");
        let rel_col = run_case(&c, true);
        assert!(rel_col < 1e-3, "W8 column-major rel RMSE {rel_col}");
    }

    #[test]
    fn gemm_rejections() {
        let mut e = Emu::new(8 << 20, 1);
        let big = e.alloc(0, 40960).unwrap(); // X at 0 (12288 bytes), Y in the same slot
        let w = e.alloc(0, 32768).unwrap(); // W [160][96] fp16 = 30720 bytes
        let y = e.alloc(0, 20480).unwrap();
        let base = GemmArgs {
            x_slot: big.slot,
            w_slot: w.slot,
            y_slot: y.slot,
            t: 64,
            k: 96,
            o: 160,
            ..Default::default()
        };
        let expect = |a: GemmArgs, needle: &str, e: &mut Emu| {
            let err = e.gemm(0, &a).expect_err("expected rejection");
            assert!(err.contains(needle), "wanted '{needle}' in '{err}'");
        };
        // bad dims
        expect(GemmArgs { t: 0, ..base }, "GEMM_DIMS", &mut e);
        expect(GemmArgs { t: 33, ..base }, "GEMM_DIMS", &mut e);
        expect(GemmArgs { k: 100, ..base }, "GEMM_DIMS", &mut e);
        // unmapped slot
        expect(GemmArgs { x_slot: 9, ..base }, "not mapped", &mut e);
        // out of bounds: X offset pushes past its 40960-byte slot
        expect(
            GemmArgs {
                x_off: 40960 - 12288 + 128,
                ..base
            },
            "GEMM_BOUNDS_X",
            &mut e,
        );
        // Y in the same slot as X, overlapping [0, 12288)
        let same = GemmArgs {
            y_slot: big.slot,
            y_off: 8192,
            ..base
        };
        expect(same, "GEMM_OVERLAP", &mut e);
        // unknown flag bit
        expect(
            GemmArgs {
                flags: 0x20,
                ..base
            },
            "unknown flag",
            &mut e,
        );
        // probe flags
        expect(
            GemmArgs {
                flags: GF_NO_HMX,
                ..base
            },
            "probe flags not emulated",
            &mut e,
        );
        // alignment
        expect(GemmArgs { x_off: 64, ..base }, "GEMM_ALIGN", &mut e);
        // R/C override above 255
        expect(GemmArgs { r: 256, ..base }, "GEMM_FLAGS", &mut e);
        // VTCM below the R=C=1 minimum
        let mut small = Emu::new(4096, 1);
        let sx = small.alloc(0, 12288).unwrap();
        let sw = small.alloc(0, 30720_usize.div_ceil(4096) * 4096).unwrap();
        let sy = small.alloc(0, 20480).unwrap();
        let a = GemmArgs {
            x_slot: sx.slot,
            w_slot: sw.slot,
            y_slot: sy.slot,
            t: 64,
            k: 96,
            o: 160,
            ..Default::default()
        };
        expect(a, "GEMM_VTCM_CAP", &mut small);
        // a valid request on the same buffers still runs
        assert!(e.gemm(0, &GemmArgs { ..base }).is_ok());
    }

    #[test]
    fn two_sessions_are_independent() {
        let mut e = Emu::new(8 << 20, 2);
        assert_eq!(e.sessions(), 2);
        // same shape on both sessions, different data: slot 0 = X, 1 = W, 2 = Y in each session
        let (t, k, o) = (64usize, 96usize, 160usize);
        let mut runs = Vec::new();
        for (sess, seed) in [(0usize, 0x1111_2222u32), (1, 0x3333_4444u32)] {
            let c = make_case(t, k, o, false, seed);
            let xb = e.alloc(sess, round_up(2 * t * k)).unwrap();
            let wb = e.alloc(sess, round_up(2 * o * k)).unwrap();
            let yb = e.alloc(sess, round_up(2 * t * o)).unwrap();
            assert_eq!(
                (
                    xb.session as usize,
                    wb.session as usize,
                    yb.session as usize
                ),
                (sess, sess, sess)
            );
            assert_eq!(
                (xb.slot, wb.slot, yb.slot),
                (0, 1, 2),
                "slots count from 0 in each session"
            );
            write_u16(&xb, 0, &c.x);
            write_u16(&wb, 0, &c.w_fp16);
            let a = GemmArgs {
                x_slot: xb.slot,
                w_slot: wb.slot,
                y_slot: yb.slot,
                t: t as u32,
                k: k as u32,
                o: o as u32,
                ..Default::default()
            };
            e.gemm(sess, &a).unwrap();
            runs.push((c, read_u16(&yb, 0, (t / 32) * (o / 32) * TILE_ELMS)));
        }
        // each session's result matches its own reference (run_case checks the same path)
        for (c, yt) in &runs {
            let not = o / 32;
            let mut se = 0f64;
            let mut sr = 0f64;
            for m in 0..t {
                for n in 0..o {
                    let tile = (m / 32) * not + n / 32;
                    let got = half_to_f32(yt[tile * TILE_ELMS + tile_idx(m, n)]) as f64;
                    let reference: f64 = (0..k)
                        .map(|kk| {
                            half_to_f32(read_x(&c.x, t, k, m, kk)) as f64 * c.w_deq[n * k + kk]
                        })
                        .sum();
                    se += (got - reference).powi(2);
                    sr += reference * reference;
                }
            }
            assert!((se / sr).sqrt() < 1e-3, "session result off the reference");
        }
        // the two sessions hold different data, so their results differ
        assert_ne!(runs[0].1, runs[1].1);
        // a slot that exists only in session 0 is not a slot of session 1
        let extra = e.alloc(0, 4096).unwrap();
        let only0 = GemmArgs {
            x_slot: extra.slot,
            w_slot: 1,
            y_slot: 2,
            t: 32,
            k: 32,
            o: 32,
            ..Default::default()
        };
        let err = e
            .gemm(1, &only0)
            .expect_err("session 0's slot 3 used in session 1");
        assert!(err.contains("not mapped in session 1"), "{err}");
        // and the session index itself is checked
        assert!(e.alloc(2, 4096).is_err());
        assert!(e.gemm(2, &only0).is_err());
    }

    #[test]
    fn moe_ffn_mixed_zero_copy_slabs_and_legacy_fallback() {
        let k = 256u32;
        let ff = 256u32;
        let gk = MOE_KIND_LUT4_IQ4_XS;
        let dk = MOE_KIND_LUT4_IQ4_XS;
        let gate_bytes = moe_matrix_bytes(gk, ff, k);
        let down_bytes = moe_matrix_bytes(dk, k, ff);
        let exp_bytes = 2 * gate_bytes + down_bytes;
        let stride = exp_bytes.div_ceil(4096) * 4096;

        // 1. Legacy v0.4.0 skeleton (MOE_CAP_FFN only, no bit 1): supports_moe_ffn_slab() == false
        //    and MOE_F_PER_EXPERT_WSLOT must be rejected cleanly.
        let mut legacy = Emu::with_moe_caps(8 << 20, 1, MOE_CAP_FFN);
        assert!(legacy.supports_moe_ffn());
        assert!(!legacy.supports_moe_ffn_slab());
        let x = legacy.alloc(0, 64 << 10).unwrap();
        let w = legacy.alloc(0, 2 * stride).unwrap();
        let y = legacy.alloc(0, 64 << 10).unwrap();
        let d = legacy.alloc(0, 4096).unwrap();
        unsafe {
            *w.ptr = 11;
            *w.ptr.add(gate_bytes) = 22;
            *w.ptr.add(2 * gate_bytes) = 33;
            *(d.ptr as *mut MoeDesc) = MoeDesc::new(0, 0, 0, 1);
        }
        let mut args = MoeFfnArgs {
            x_slot: x.slot,
            w_slot: w.slot,
            y_slot: y.slot,
            d_slot: d.slot,
            k,
            ff,
            experts: 1,
            gate_kind: gk,
            down_kind: dk,
            flags: 0,
            ..Default::default()
        };
        legacy.moe_ffn(0, &args).unwrap();
        let want_sig = (((11u32 * 3) ^ (22u32 * 5) ^ (33u32 * 7)) & 0xff) as f32 * 0.0625;
        assert_eq!(read_u16(&y, 0, 1)[0], f32_to_half(want_sig));
        // Reject per-expert wslot on legacy skeleton
        args.flags = MOE_F_PER_EXPERT_WSLOT;
        assert!(legacy
            .moe_ffn(0, &args)
            .unwrap_err()
            .contains("MOE_F_PER_EXPERT_WSLOT"));

        // 2. v0.4.1 skeleton (MOE_CAP_FFN | MOE_CAP_PER_EXPERT_WSLOT): mixed zero-copy slabs + staging.w
        let mut emu = Emu::with_moe_caps(8 << 20, 1, MOE_CAP_FFN | MOE_CAP_PER_EXPERT_WSLOT);
        assert!(emu.supports_moe_ffn());
        assert!(emu.supports_moe_ffn_slab());
        let x = emu.alloc(0, 256 << 10).unwrap();
        let staging_w = emu.alloc(0, 2 * stride).unwrap();
        let hot_slab_a = emu.alloc(0, 2 * stride).unwrap();
        let hot_slab_b = emu.alloc(0, 2 * stride).unwrap();
        let y = emu.alloc(0, 256 << 10).unwrap();
        let d = emu.alloc(0, 4096).unwrap();

        // Populate distinct weight signatures:
        // Expert 0 -> zero-copy hot_slab_a @ offset 0
        // Expert 1 -> staged in staging_w @ offset 0
        // Expert 2 -> zero-copy hot_slab_b @ offset stride
        let fill_sig = |buf: &Buf, off: usize, g: u8, u: u8, dn: u8| unsafe {
            *buf.ptr.add(off) = g;
            *buf.ptr.add(off + gate_bytes) = u;
            *buf.ptr.add(off + 2 * gate_bytes) = dn;
        };
        fill_sig(&hot_slab_a, 0, 10, 20, 30);
        fill_sig(&staging_w, 0, 40, 50, 60);
        fill_sig(&hot_slab_b, stride, 70, 80, 90);
        // Poison staging_w at offset `stride` to prove hot_slab_b did NOT read staging_w!
        fill_sig(&staging_w, stride, 0xff, 0xff, 0xff);

        let tile_bytes = ((k / 32) as usize * 2048) as u32;
        let descs = [
            MoeDesc::with_wslot(0, hot_slab_a.slot, 0, 0, 1),
            MoeDesc::with_wslot(tile_bytes, staging_w.slot, 0, tile_bytes, 1),
            MoeDesc::with_wslot(
                2 * tile_bytes,
                hot_slab_b.slot,
                stride as u32,
                2 * tile_bytes,
                2,
            ),
        ];
        for (i, &desc) in descs.iter().enumerate() {
            unsafe {
                *(d.ptr as *mut MoeDesc).add(i) = desc;
            }
        }
        let args = MoeFfnArgs {
            x_slot: x.slot,
            w_slot: staging_w.slot,
            y_slot: y.slot,
            d_slot: d.slot,
            k,
            ff,
            experts: 3,
            gate_kind: gk,
            down_kind: dk,
            flags: MOE_F_PER_EXPERT_WSLOT,
            ..Default::default()
        };
        emu.moe_ffn(0, &args).unwrap();

        let expected = [
            (0usize, (10u32, 20u32, 30u32)),
            (tile_bytes as usize, (40u32, 50u32, 60u32)),
            (2 * tile_bytes as usize, (70u32, 80u32, 90u32)),
        ];
        for (y_off, (g, u, dn)) in expected {
            let sig = (((g * 3) ^ (u * 5) ^ (dn * 7)) & 0xff) as f32 * 0.0625;
            assert_eq!(read_u16(&y, y_off, 1)[0], f32_to_half(sig));
        }

        // Reject out-of-range per-expert w_slot and out-of-bounds per-expert w_off.
        unsafe {
            *(d.ptr as *mut MoeDesc) = MoeDesc::with_wslot(0, 31, 0, 0, 1);
        }
        assert!(emu
            .moe_ffn(0, &args)
            .unwrap_err()
            .contains("MOE_DESC_WSLOT"));
        unsafe {
            *(d.ptr as *mut MoeDesc) =
                MoeDesc::with_wslot(0, hot_slab_a.slot, (2 * stride) as u32, 0, 1);
        }
        assert!(emu
            .moe_ffn(0, &args)
            .unwrap_err()
            .contains("MOE_DESC_WSLOT"));
    }

    #[test]
    fn hc_chain_matches_two_gemm_scale_silu_and_rejects_legacy_skel() {
        let (r_tot, k, m, o) = (2usize, 128usize, 64usize, 128usize);
        let t = r_tot * 32;
        let scale = 0.25f32;

        // 1. Legacy skeleton (no HC_CAP_CHAIN): supports_hc_chain == false, hc_chain errors.
        let mut legacy = Emu::with_moe_caps(8 << 20, 1, MOE_CAP_FFN | MOE_CAP_PER_EXPERT_WSLOT);
        assert!(!legacy.supports_hc_chain());
        assert!(legacy.hc_chain(0, &HcChainArgs::default()).is_err());

        // 2. v0.4.1 HC_CHAIN skeleton: matches 2x W8 GEMM + scale(0.25)*SiLU bit-for-bit.
        let mut emu = Emu::with_moe_caps(
            8 << 20,
            1,
            MOE_CAP_FFN | MOE_CAP_PER_EXPERT_WSLOT | HC_CAP_CHAIN,
        );
        assert!(emu.supports_hc_chain());
        let x_buf = emu.alloc(0, (t * k * 2).div_ceil(4096) * 4096).unwrap();
        let wd_buf = emu
            .alloc(
                0,
                ((m / 32) * (k / 32) * W8_TILE_BYTES).div_ceil(4096) * 4096,
            )
            .unwrap();
        let wu_buf = emu
            .alloc(
                0,
                ((o / 32) * (m / 32) * W8_TILE_BYTES).div_ceil(4096) * 4096,
            )
            .unwrap();
        let lo_raw_buf = emu.alloc(0, (t * m * 2).div_ceil(4096) * 4096).unwrap();
        let lo_act_buf = emu.alloc(0, (t * m * 2).div_ceil(4096) * 4096).unwrap();
        let y_ref_buf = emu.alloc(0, (t * o * 2).div_ceil(4096) * 4096).unwrap();
        let y_chain_buf = emu.alloc(0, (t * o * 2).div_ceil(4096) * 4096).unwrap();

        // Fill X tiles and W8 records deterministically
        let mut seed = 0x1234_5678u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        unsafe {
            let xp = std::slice::from_raw_parts_mut(x_buf.ptr as *mut u16, t * k);
            for v in xp.iter_mut() {
                let u = ((next() & 0xff) as f32 / 127.5) - 1.0;
                *v = f32_to_half(u * 0.8);
            }
            for (buf, nt) in [
                (&wd_buf, (m / 32) * (k / 32)),
                (&wu_buf, (o / 32) * (m / 32)),
            ] {
                let wp = std::slice::from_raw_parts_mut(buf.ptr, nt * W8_TILE_BYTES);
                for ti in 0..nt {
                    let rec = &mut wp[ti * W8_TILE_BYTES..(ti + 1) * W8_TILE_BYTES];
                    for b in &mut rec[..W8_SCALE_OFF] {
                        *b = ((next() % 201) as i32 - 100) as i8 as u8;
                    }
                    for j in 0..32 {
                        let sc = f32_to_half(0.002 + (j as f32) * 0.0001).to_le_bytes();
                        rec[W8_SCALE_OFF + 2 * j] = sc[0];
                        rec[W8_SCALE_OFF + 2 * j + 1] = sc[1];
                    }
                }
            }
        }

        // Reference 2-op path: GEMM(wd) -> scale(0.25)*SiLU -> GEMM(wu, ycol=1)
        emu.gemm(
            0,
            &GemmArgs {
                x_slot: x_buf.slot,
                w_slot: wd_buf.slot,
                y_slot: lo_raw_buf.slot,
                t: t as u32,
                k: k as u32,
                o: m as u32,
                flags: GF_W8,
                ..Default::default()
            },
        )
        .unwrap();
        unsafe {
            let raw = std::slice::from_raw_parts(lo_raw_buf.ptr as *const u16, t * m);
            let act = std::slice::from_raw_parts_mut(lo_act_buf.ptr as *mut u16, t * m);
            for (d, &h) in act.iter_mut().zip(raw.iter()) {
                let g = scale * half_to_f32(h);
                *d = f32_to_half(g / (1.0 + (-g).exp()));
            }
        }
        emu.gemm(
            0,
            &GemmArgs {
                x_slot: lo_act_buf.slot,
                w_slot: wu_buf.slot,
                y_slot: y_ref_buf.slot,
                t: t as u32,
                k: m as u32,
                o: o as u32,
                flags: GF_W8 | GF_YCOL,
                ..Default::default()
            },
        )
        .unwrap();

        // Fused single-op HC_CHAIN
        emu.hc_chain(
            0,
            &HcChainArgs {
                x_slot: x_buf.slot,
                x_off: 0,
                wd_slot: wd_buf.slot,
                wd_off: 0,
                wu_slot: wu_buf.slot,
                wu_off: 0,
                y_slot: y_chain_buf.slot,
                y_off: 0,
                r_tot: r_tot as u32,
                k: k as u32,
                m: m as u32,
                o: o as u32,
                scale_f32_bits: scale.to_bits(),
                flags: 0,
            },
        )
        .unwrap();

        let ref_u16 = read_u16(&y_ref_buf, 0, t * o);
        let got_u16 = read_u16(&y_chain_buf, 0, t * o);
        assert_eq!(
            got_u16, ref_u16,
            "hc_chain must match 2-op path bit-for-bit in Emu"
        );
    }

    /// Build a deterministic `block_q4_Kx8` matrix (`[o, k]`) and return `(raw_bytes, f32_ref)`.
    fn build_q4k_matrix(o: usize, k: usize, seed: &mut u32) -> (Vec<u8>, Vec<f32>) {
        let no = o / 32;
        let nb = k / 256;
        let strip_bytes = 4 * nb * 1152;
        let mut raw = vec![0u8; no * strip_bytes];
        let mut w_ref = vec![0f32; o * k];
        let base_d = 0.003f32 / (k as f32).sqrt();
        let base_m = 0.002f32 / (k as f32).sqrt();
        for ot in 0..no {
            let strip = &mut raw[ot * strip_bytes..(ot + 1) * strip_bytes];
            for g in 0..4 {
                for kb in 0..nb {
                    let b = &mut strip[(g * nb + kb) * 1152..(g * nb + kb + 1) * 1152];
                    for j in 0..8 {
                        let dh = f32_to_half(base_d * (0.6 + 0.1 * j as f32));
                        let dm = f32_to_half(base_m * (0.5 + 0.1 * j as f32));
                        b[2 * j..2 * j + 2].copy_from_slice(&dh.to_le_bytes());
                        b[16 + 2 * j..16 + 2 * j + 2].copy_from_slice(&dm.to_le_bytes());
                    }
                    for byte in &mut b[32..1152] {
                        *byte = rng(seed) as u8;
                    }
                    // Independent reference from ggml block_q4_Kx8 spec
                    for j in 0..8 {
                        let row = ot * 32 + g * 8 + j;
                        let d = half_to_f32(u16_at(b, 2 * j));
                        let dmin = half_to_f32(u16_at(b, 16 + 2 * j));
                        for ib in 0..8 {
                            let sc = &b[32 + 12 * ib..32 + 12 * ib + 12];
                            let c = j & 3;
                            let (sv, mv) = if j < 4 {
                                ((sc[c] & 63) as f32, (sc[4 + c] & 63) as f32)
                            } else {
                                (
                                    ((sc[8 + c] & 15) | ((sc[c] >> 6) << 4)) as f32,
                                    ((sc[8 + c] >> 4) | ((sc[4 + c] >> 6) << 4)) as f32,
                                )
                            };
                            let sb = ib >> 1;
                            let hi = (ib & 1) != 0;
                            for kl in 0..32 {
                                let qbyte = b[128 + sb * 256 + (kl / 8) * 64 + j * 8 + (kl % 8)];
                                let q = if hi { qbyte >> 4 } else { qbyte & 0x0f } as f32;
                                w_ref[row * k + kb * 256 + ib * 32 + kl] = d * sv * q - dmin * mv;
                            }
                        }
                    }
                }
            }
        }
        (raw, w_ref)
    }

    /// Build a deterministic `block_q6_Kx8` matrix (`[o, k]`) and return `(raw_bytes, f32_ref)`
    /// using the exact ggml `ggml_gemv_q6_K_NxM_q8_K_generic_impl<8, 8>` indexing.
    fn build_q6k_matrix(o: usize, k: usize, seed: &mut u32) -> (Vec<u8>, Vec<f32>) {
        let no = o / 32;
        let nb = k / 256;
        let strip_bytes = 4 * nb * 1680;
        let mut raw = vec![0u8; no * strip_bytes];
        let mut w_ref = vec![0f32; o * k];
        let base_d = 0.0015f32 / (k as f32).sqrt();
        for ot in 0..no {
            let strip = &mut raw[ot * strip_bytes..(ot + 1) * strip_bytes];
            for g in 0..4 {
                for kb in 0..nb {
                    let b = &mut strip[(g * nb + kb) * 1680..(g * nb + kb + 1) * 1680];
                    for j in 0..8 {
                        let dh = f32_to_half(base_d * (0.65 + 0.09 * j as f32));
                        b[2 * j..2 * j + 2].copy_from_slice(&dh.to_le_bytes());
                    }
                    for byte in &mut b[16..144] {
                        let sv = (rng(seed) % 121) as i32 - 60;
                        *byte = sv as i8 as u8;
                    }
                    for byte in &mut b[144..1680] {
                        *byte = rng(seed) as u8;
                    }
                    // Independent reference directly mirroring ggml_gemv_q6_K_NxM_q8_K_generic_impl<8, 8>
                    for kk_chunk in 0..16 {
                        let base_l = (kk_chunk / 8) * 128 + (kk_chunk % 8) * 8;
                        let base_h = base_l + 64;
                        let scale_idx_l = base_l / 16;
                        let scale_idx_h = base_h / 16;
                        let qh_shift_l = ((base_l % 128) / 32) * 2;
                        let qh_shift_h = ((base_h % 128) / 32) * 2;
                        let qh_half_l = (base_l / 128) * 32;
                        let qh_half_h = (base_h / 128) * 32;
                        for j in 0..8 {
                            let row = ot * 32 + g * 8 + j;
                            let d = half_to_f32(u16_at(b, 2 * j));
                            let sc_l = b[16 + scale_idx_l * 8 + j] as i8 as f32;
                            let sc_h = b[16 + scale_idx_h * 8 + j] as i8 as f32;
                            for i in 0..8 {
                                let ql_pos = 144 + kk_chunk * 64 + j * 8 + i;
                                let l4 = (b[ql_pos] & 0x0f) as i32;
                                let h4 = ((b[ql_pos] >> 4) & 0x0f) as i32;

                                let qh_idx_l = qh_half_l + ((base_l + i) % 32);
                                let qh_off_l = 1168 + (qh_idx_l / 8) * 64 + j * 8 + (qh_idx_l % 8);
                                let hi2_l = ((b[qh_off_l] >> qh_shift_l) & 0x03) as i32;

                                let qh_idx_h = qh_half_h + ((base_h + i) % 32);
                                let qh_off_h = 1168 + (qh_idx_h / 8) * 64 + j * 8 + (qh_idx_h % 8);
                                let hi2_h = ((b[qh_off_h] >> qh_shift_h) & 0x03) as i32;

                                let q_l = ((hi2_l << 4) | l4) - 32;
                                let q_h = ((hi2_h << 4) | h4) - 32;
                                w_ref[row * k + kb * 256 + base_l + i] = d * sc_l * q_l as f32;
                                w_ref[row * k + kb * 256 + base_h + i] = d * sc_h * q_h as f32;
                            }
                        }
                    }
                }
            }
        }
        (raw, w_ref)
    }

    #[test]
    fn minicpm5_w4a8_packing_matches_independent_float_source() {
        use crate::wfmt::{
            pack_moe_w4a8_from_f32, pack_moe_w4a8_from_q45k_8x8, pack_moe_w4a8_from_q6k_8x8,
        };
        let mut seed = 0x4532;
        for (o, k) in [(512, 2048), (2048, 512)] {
            let (raw, weights) = if o == 512 {
                build_q4k_matrix(o, k, &mut seed)
            } else {
                build_q6k_matrix(o, k, &mut seed)
            };
            let mut expected =
                vec![0; crate::moe_matrix_bytes(crate::MOE_KIND_W4A8, o as u32, k as u32)];
            let mut packed = expected.clone();
            pack_moe_w4a8_from_f32(&mut expected, &weights, o, k);
            if o == 512 {
                pack_moe_w4a8_from_q45k_8x8(&mut packed, &raw, o, k, false);
            } else {
                pack_moe_w4a8_from_q6k_8x8(&mut packed, &raw, o, k);
            }
            assert!(packed == expected, "W4A8 packed bytes differ for {o}x{k}");
        }
    }

    /// Exact native baseline for the routed expert geometry. Keep the independent
    /// per-group scale/minimum reference, including the final half rounding.
    #[test]
    fn minicpm5_native_expert_tile_parity() {
        let mut seed = 0x4531;
        for (o, k, flag) in [(512, 2048, GF_Q4K), (2048, 512, GF_Q6K)] {
            let (raw, weights) = if flag == GF_Q4K {
                build_q4k_matrix(o, k, &mut seed)
            } else {
                build_q6k_matrix(o, k, &mut seed)
            };
            let mut emu = Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL);
            let w = emu.alloc(0, round_up(raw.len())).unwrap();
            let words: Vec<_> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(u16::from_ne_bytes)
                .collect();
            write_u16(&w, 0, &words);
            let x = emu.alloc(0, round_up(224 * k * 2)).unwrap();
            let y = emu.alloc(0, round_up(224 * o * 2)).unwrap();
            for rows in [1usize, 8, 32, 64, 205] {
                let t = rows.next_multiple_of(32);
                let mut tiles = vec![0u16; t * k];
                let mut input = vec![0f32; rows * k];
                for (m, row) in input.chunks_mut(k).enumerate() {
                    for (i, a) in row.iter_mut().enumerate() {
                        let h = f32_to_half(rand_f(&mut seed, 1.0));
                        *a = half_to_f32(h);
                        tiles[((m / 32) * (k / 32) + i / 32) * TILE_ELMS + tile_idx(m, i)] = h;
                    }
                }
                write_u16(&x, 0, &tiles);
                emu.gemm(
                    0,
                    &GemmArgs {
                        x_slot: x.slot,
                        w_slot: w.slot,
                        y_slot: y.slot,
                        t: t as u32,
                        k: k as u32,
                        o: o as u32,
                        flags: flag | GF_YCOL,
                        ..Default::default()
                    },
                )
                .unwrap();
                let output = read_u16(&y, 0, t * o);
                for (m, row) in input.chunks(k).enumerate() {
                    for (n, col) in weights.chunks(k).enumerate() {
                        let expected = row.iter().zip(col).fold(0f32, |acc, (a, b)| acc + a * b);
                        let got = output[(n / 32 * (t / 32) + m / 32) * TILE_ELMS + tile_idx(m, n)];
                        assert_eq!(
                            got,
                            f32_to_half(expected),
                            "flag={flag} rows={rows} m={m} n={n}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[expect(clippy::needless_range_loop)]
    fn moe_ffn_q4k_q6k_matches_scalar_ref_and_gates_legacy_skel() {
        assert_eq!(crate::moe_strip32_bytes(MOE_KIND_Q6K_8X8, 512), 13440);
        assert_eq!(crate::moe_strip32_bytes(MOE_KIND_Q6K_8X8, 512) % 128, 0);

        // 1. Legacy v0.4.1 skeleton (caps = 7: no MOE_CAP_Q6K_8X8): graceful false + clean rejection.
        let mut legacy = Emu::with_moe_caps(
            8 << 20,
            1,
            MOE_CAP_FFN | MOE_CAP_PER_EXPERT_WSLOT | HC_CAP_CHAIN,
        );
        assert!(legacy.supports_moe_ffn());
        assert!(legacy.supports_moe_ffn_slab());
        assert!(legacy.supports_hc_chain());
        assert!(!legacy.supports_moe_ffn_q6k());
        let leg_err = legacy
            .moe_ffn(
                0,
                &MoeFfnArgs {
                    k: 512,
                    ff: 256,
                    experts: 1,
                    gate_kind: MOE_KIND_Q4K_8X8,
                    down_kind: MOE_KIND_Q6K_8X8,
                    ..Default::default()
                },
            )
            .expect_err("legacy v0.4.1 skeleton must reject MOE_KIND_Q6K_8X8");
        assert!(leg_err.contains("MOE_KIND_Q6K_8X8"), "{leg_err}");

        // 2. Mixed Q4_K gate/up + Q6_K down (MiniCPM5 layout) AND all-Q6_K shape on caps = 15.
        let mut emu = Emu::with_moe_caps(
            8 << 20,
            1,
            MOE_CAP_FFN | MOE_CAP_PER_EXPERT_WSLOT | HC_CAP_CHAIN | MOE_CAP_Q6K_8X8,
        );
        assert!(emu.supports_moe_ffn_q6k());

        for &(k, ff, gk, dk, use_per_slot, seed_init) in &[
            (
                512usize,
                256usize,
                MOE_KIND_Q4K_8X8,
                MOE_KIND_Q6K_8X8,
                true,
                0x51a7_0001u32,
            ),
            (
                256usize,
                256usize,
                MOE_KIND_Q6K_8X8,
                MOE_KIND_Q6K_8X8,
                false,
                0x51a7_0002u32,
            ),
        ] {
            let mut seed = seed_init;
            let e_cnt = if use_per_slot { 2usize } else { 1usize };
            let r_tiles_list = if use_per_slot {
                vec![1usize, 2]
            } else {
                vec![2usize]
            };
            let total_r: usize = r_tiles_list.iter().sum();
            let nkt_k = k / 32;
            let gate_bytes = moe_matrix_bytes(gk, ff as u32, k as u32);
            let down_bytes = moe_matrix_bytes(dk, k as u32, ff as u32);
            let exp_bytes = 2 * gate_bytes + down_bytes;

            let x_buf = emu.alloc(0, round_up(total_r * nkt_k * 2048)).unwrap();
            let w_buf0 = emu.alloc(0, round_up(exp_bytes)).unwrap();
            let w_buf1 = emu.alloc(0, round_up(exp_bytes)).unwrap();
            let y_buf = emu.alloc(0, round_up(total_r * nkt_k * 2048)).unwrap();
            let d_buf = emu.alloc(0, 4096).unwrap();

            let mut x_per_exp = Vec::new();
            let mut w_refs = Vec::new();
            let mut r_cur = 0usize;
            for ei in 0..e_cnt {
                let r_e = r_tiles_list[ei];
                let t_e = r_e * 32;
                let x_h: Vec<u16> = (0..t_e * k)
                    .map(|_| f32_to_half(rand_f(&mut seed, 0.9)))
                    .collect();
                let x_packed = pack_x(&x_h, t_e, k);
                let x_off = r_cur * nkt_k * 2048;
                write_u16(&x_buf, x_off, &x_packed);
                let x_f32: Vec<f32> = x_h.iter().map(|&h| half_to_f32(h)).collect();
                x_per_exp.push(x_f32);

                let (wg_raw, wg_ref) = if gk == MOE_KIND_Q4K_8X8 {
                    build_q4k_matrix(ff, k, &mut seed)
                } else {
                    build_q6k_matrix(ff, k, &mut seed)
                };
                let (wu_raw, wu_ref) = if gk == MOE_KIND_Q4K_8X8 {
                    build_q4k_matrix(ff, k, &mut seed)
                } else {
                    build_q6k_matrix(ff, k, &mut seed)
                };
                let (wd_raw, wd_ref) = build_q6k_matrix(k, ff, &mut seed);

                let target_w = if ei == 0 { &w_buf0 } else { &w_buf1 };
                unsafe {
                    std::ptr::copy_nonoverlapping(wg_raw.as_ptr(), target_w.ptr, gate_bytes);
                    std::ptr::copy_nonoverlapping(
                        wu_raw.as_ptr(),
                        target_w.ptr.add(gate_bytes),
                        gate_bytes,
                    );
                    std::ptr::copy_nonoverlapping(
                        wd_raw.as_ptr(),
                        target_w.ptr.add(2 * gate_bytes),
                        down_bytes,
                    );
                }
                w_refs.push((wg_ref, wu_ref, wd_ref));

                let desc = if use_per_slot {
                    MoeDesc::with_wslot(x_off as u32, target_w.slot, 0, x_off as u32, r_e as u32)
                } else {
                    MoeDesc::new(x_off as u32, 0, x_off as u32, r_e as u32)
                };
                unsafe {
                    *(d_buf.ptr as *mut MoeDesc).add(ei) = desc;
                }
                r_cur += r_e;
            }

            let args = MoeFfnArgs {
                x_slot: x_buf.slot,
                w_slot: w_buf0.slot,
                y_slot: y_buf.slot,
                d_slot: d_buf.slot,
                k: k as u32,
                ff: ff as u32,
                experts: e_cnt as u32,
                gate_kind: gk,
                down_kind: dk,
                flags: if use_per_slot {
                    MOE_F_PER_EXPERT_WSLOT
                } else {
                    0
                },
                ..Default::default()
            };
            emu.moe_ffn(0, &args).unwrap();

            let row_major = read_u16(&y_buf, 0, total_r * nkt_k * TILE_ELMS);
            emu.moe_ffn(
                0,
                &MoeFfnArgs {
                    flags: args.flags | crate::MOE_F_YCOL,
                    ..args
                },
            )
            .unwrap();
            let column_major = read_u16(&y_buf, 0, row_major.len());
            let mut base = 0;
            for &rows in &r_tiles_list {
                assert_ycol(&row_major[base..], &column_major[base..], rows, nkt_k);
                base += rows * nkt_k * TILE_ELMS;
            }
            emu.moe_ffn(0, &args).unwrap();

            // Verify every single output element against exact scalar FP32 reference!
            let mut r_cur = 0usize;
            let (mut se, mut sr, mut dot, mut na, mut nb, mut max_abs, mut max_ref) =
                (0f64, 0f64, 0f64, 0f64, 0f64, 0f64, 0f64);
            for ei in 0..e_cnt {
                let r_e = r_tiles_list[ei];
                let t_e = r_e * 32;
                let y_off = r_cur * nkt_k * 2048;
                let yt = read_u16(&y_buf, y_off, r_e * nkt_k * TILE_ELMS);
                let x_f = &x_per_exp[ei];
                let (wg_ref, wu_ref, wd_ref) = &w_refs[ei];
                let mut act = vec![0f32; t_e * ff];
                for row in 0..t_e {
                    for fi in 0..ff {
                        let mut ga = 0f32;
                        let mut ua = 0f32;
                        for kk in 0..k {
                            ga += x_f[row * k + kk] * wg_ref[fi * k + kk];
                            ua += x_f[row * k + kk] * wu_ref[fi * k + kk];
                        }
                        act[row * ff + fi] = (ga / (1.0 + (-ga).exp())) * ua;
                    }
                }
                for row in 0..t_e {
                    for kk in 0..k {
                        let mut ref_v = 0f32;
                        for fi in 0..ff {
                            ref_v += act[row * ff + fi] * wd_ref[kk * ff + fi];
                        }
                        let tile = (row / 32) * nkt_k + kk / 32;
                        let got = half_to_f32(yt[tile * TILE_ELMS + tile_idx(row, kk)]);
                        assert!(got.is_finite(), "non-finite output at e={ei} ({row},{kk})");
                        let diff = (got as f64 - ref_v as f64).abs();
                        if diff > max_abs {
                            max_abs = diff;
                        }
                        if (ref_v as f64).abs() > max_ref {
                            max_ref = (ref_v as f64).abs();
                        }
                        se += diff * diff;
                        sr += (ref_v as f64) * (ref_v as f64);
                        dot += (got as f64) * (ref_v as f64);
                        na += (got as f64) * (got as f64);
                        nb += (ref_v as f64) * (ref_v as f64);
                    }
                }
                r_cur += r_e;
            }
            let rel_l2 = (se / sr).sqrt();
            let max_rel = max_abs / max_ref;
            let cos_sim = dot / (na.sqrt() * nb.sqrt());
            assert!(
                rel_l2 < 1e-3 && max_rel < 2e-3 && cos_sim > 0.99999,
                "gk={gk} dk={dk} parity failed: max_abs={max_abs:.3e} max_rel={max_rel:.3e} rel_l2={rel_l2:.3e} cos={cos_sim:.8}"
            );
        }
    }

    #[test]
    fn hc_chain_pre_gated_and_swiglu_emulation() {
        // 1. Capability gating: legacy HC_CAP_CHAIN must reject PRE_GATED and SWIGLU.
        let mut legacy = Emu::with_moe_caps(8 << 20, 1, HC_CAP_CHAIN);
        assert!(legacy.supports_hc_chain());
        assert!(!legacy.supports_hc_pre_gated());
        assert!(!legacy.supports_hc_swiglu());
        let x0 = legacy.alloc(0, 128 * 1024).unwrap();
        let w0 = legacy.alloc(0, 128 * 1024).unwrap();
        let w1 = legacy.alloc(0, 128 * 1024).unwrap();
        let y0 = legacy.alloc(0, 128 * 1024).unwrap();
        let base_args = HcChainArgs {
            x_slot: x0.slot,
            wd_slot: w0.slot,
            wu_slot: w1.slot,
            y_slot: y0.slot,
            r_tot: 1,
            k: 128,
            m: 32,
            o: 128,
            scale_f32_bits: 0.25f32.to_bits(),
            flags: HC_F_PRE_GATED,
            ..Default::default()
        };
        assert!(legacy.hc_chain(0, &base_args).is_err());
        assert!(legacy
            .hc_chain(
                0,
                &HcChainArgs {
                    flags: HC_F_SWIGLU,
                    ..base_args
                }
            )
            .is_err());

        // 2. Full Wave 4A capabilities
        let mut emu = Emu::with_moe_caps(
            8 << 20,
            1,
            MOE_CAP_FFN
                | MOE_CAP_PER_EXPERT_WSLOT
                | HC_CAP_CHAIN
                | MOE_CAP_Q6K_8X8
                | HC_CAP_PRE_GATED
                | HC_CAP_SWIGLU,
        );
        assert!(emu.supports_hc_pre_gated());
        assert!(emu.supports_hc_swiglu());

        // Reject mutually exclusive flags & bad PRE_GATED dims (K != O, O % 128 != 0)
        let r_tot = 2usize;
        let t = r_tot * 32;
        let k = 256usize;
        let m = 64usize;
        let o = 256usize;
        let embd = o / 4;
        let scale = 0.25f32;

        let x_buf = emu.alloc(0, (t * k * 2).div_ceil(4096) * 4096).unwrap();
        let wd_buf = emu
            .alloc(
                0,
                ((m / 32) * (k / 32) * W8_TILE_BYTES).div_ceil(4096) * 4096,
            )
            .unwrap();
        let wu_buf = emu
            .alloc(
                0,
                ((o / 32) * (m / 32) * W8_TILE_BYTES).div_ceil(4096) * 4096,
            )
            .unwrap();
        let y_full = emu.alloc(0, (t * o * 2).div_ceil(4096) * 4096).unwrap();
        // Exact 4x-smaller output buffer for PRE_GATED!
        let y_small = emu.alloc(0, (t * embd * 2).div_ceil(4096) * 4096).unwrap();

        let mut seed = 0x51a7_4242u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        unsafe {
            let xp = std::slice::from_raw_parts_mut(x_buf.ptr as *mut u16, t * k);
            for v in xp.iter_mut() {
                let u = ((next() & 0xff) as f32 / 127.5) - 1.0;
                *v = f32_to_half(u * 0.9);
            }
            for (buf, nt) in [
                (&wd_buf, (m / 32) * (k / 32)),
                (&wu_buf, (o / 32) * (m / 32)),
            ] {
                let wp = std::slice::from_raw_parts_mut(buf.ptr, nt * W8_TILE_BYTES);
                for ti in 0..nt {
                    let rec = &mut wp[ti * W8_TILE_BYTES..(ti + 1) * W8_TILE_BYTES];
                    for b in &mut rec[..W8_SCALE_OFF] {
                        *b = ((next() % 201) as i32 - 100) as i8 as u8;
                    }
                    for j in 0..32 {
                        let sc = f32_to_half(0.002 + (j as f32) * 0.0001).to_le_bytes();
                        rec[W8_SCALE_OFF + 2 * j] = sc[0];
                        rec[W8_SCALE_OFF + 2 * j + 1] = sc[1];
                    }
                }
            }
        }

        let pg_args = HcChainArgs {
            x_slot: x_buf.slot,
            wd_slot: wd_buf.slot,
            wu_slot: wu_buf.slot,
            y_slot: y_small.slot,
            r_tot: r_tot as u32,
            k: k as u32,
            m: m as u32,
            o: o as u32,
            scale_f32_bits: scale.to_bits(),
            flags: HC_F_PRE_GATED,
            ..Default::default()
        };
        assert!(emu
            .hc_chain(
                0,
                &HcChainArgs {
                    flags: HC_F_PRE_GATED | HC_F_SWIGLU,
                    ..pg_args
                }
            )
            .is_err());
        assert!(emu.hc_chain(0, &HcChainArgs { o: 128, ..pg_args }).is_err());
        assert!(emu
            .hc_chain(
                0,
                &HcChainArgs {
                    k: 96,
                    o: 96,
                    ..pg_args
                }
            )
            .is_err());

        // Compare legacy HC_CHAIN + host pre_gated mix vs fused HC_F_PRE_GATED
        emu.hc_chain(
            0,
            &HcChainArgs {
                y_slot: y_full.slot,
                flags: 0,
                ..pg_args
            },
        )
        .unwrap();
        emu.hc_chain(0, &pg_args).unwrap();

        let x_u16 = read_u16(&x_buf, 0, t * k);
        let gate_u16 = read_u16(&y_full, 0, t * o);
        let got_u16 = read_u16(&y_small, 0, t * embd);
        let nkt = k / 32;
        for row in 0..t {
            for d in 0..embd {
                let mut sum = 0.0f32;
                for s in 0..4 {
                    let oo = s * embd + d;
                    let xtile = (row / 32) * nkt + oo / 32;
                    let xv = half_to_f32(x_u16[xtile * TILE_ELMS + tile_idx(row, oo)]);
                    let gtile = (oo / 32) * r_tot + row / 32;
                    let gv = half_to_f32(gate_u16[gtile * TILE_ELMS + tile_idx(row, oo)]);
                    let sig = 1.0f32 / (1.0f32 + (-gv).exp());
                    sum += xv * sig;
                }
                let expected = f32_to_half(0.25f32 * sum);
                let ytile = (d / 32) * r_tot + row / 32;
                let got = got_u16[ytile * TILE_ELMS + tile_idx(row, d)];
                assert_eq!(got, expected, "PRE_GATED mismatch at ({row}, {d})");
            }
        }

        // 3. HC_F_SWIGLU parity vs 2 separate W8 GEMMs + SwiGLU
        let wd2_buf = emu
            .alloc(
                0,
                ((2 * m / 32) * (k / 32) * W8_TILE_BYTES).div_ceil(4096) * 4096,
            )
            .unwrap();
        let gu_out = emu.alloc(0, (t * 2 * m * 2).div_ceil(4096) * 4096).unwrap();
        let act_buf = emu.alloc(0, (t * m * 2).div_ceil(4096) * 4096).unwrap();
        let y_sw_ref = emu.alloc(0, (t * o * 2).div_ceil(4096) * 4096).unwrap();
        let y_sw_got = emu.alloc(0, (t * o * 2).div_ceil(4096) * 4096).unwrap();
        unsafe {
            let nt = (2 * m / 32) * (k / 32);
            let wp = std::slice::from_raw_parts_mut(wd2_buf.ptr, nt * W8_TILE_BYTES);
            for ti in 0..nt {
                let rec = &mut wp[ti * W8_TILE_BYTES..(ti + 1) * W8_TILE_BYTES];
                for b in &mut rec[..W8_SCALE_OFF] {
                    *b = ((next() % 201) as i32 - 100) as i8 as u8;
                }
                for j in 0..32 {
                    let sc = f32_to_half(0.002 + (j as f32) * 0.0001).to_le_bytes();
                    rec[W8_SCALE_OFF + 2 * j] = sc[0];
                    rec[W8_SCALE_OFF + 2 * j + 1] = sc[1];
                }
            }
        }
        // Reference: GEMM(x, wd2[2*m, k]) -> SwiGLU -> GEMM(act, wu[o, m], ycol=1)
        emu.gemm(
            0,
            &GemmArgs {
                x_slot: x_buf.slot,
                w_slot: wd2_buf.slot,
                y_slot: gu_out.slot,
                t: t as u32,
                k: k as u32,
                o: (2 * m) as u32,
                flags: GF_W8,
                ..Default::default()
            },
        )
        .unwrap();
        let gu_u16 = read_u16(&gu_out, 0, t * 2 * m);
        let nmt = m / 32;
        let mut act_u16 = vec![0u16; t * m];
        for row in 0..t {
            for mm in 0..m {
                let gtile = (row / 32) * (2 * nmt) + mm / 32;
                let utile = (row / 32) * (2 * nmt) + (nmt + mm / 32);
                let g = half_to_f32(gu_u16[gtile * TILE_ELMS + tile_idx(row, mm)]);
                let u = half_to_f32(gu_u16[utile * TILE_ELMS + tile_idx(row, mm)]);
                let v = f32_to_half((g / (1.0f32 + (-g).exp())) * u);
                let atile = (row / 32) * nmt + mm / 32;
                act_u16[atile * TILE_ELMS + tile_idx(row, mm)] = v;
            }
        }
        write_u16(&act_buf, 0, &act_u16);
        emu.gemm(
            0,
            &GemmArgs {
                x_slot: act_buf.slot,
                w_slot: wu_buf.slot,
                y_slot: y_sw_ref.slot,
                t: t as u32,
                k: m as u32,
                o: o as u32,
                flags: GF_W8 | GF_YCOL,
                ..Default::default()
            },
        )
        .unwrap();

        emu.hc_chain(
            0,
            &HcChainArgs {
                x_slot: x_buf.slot,
                wd_slot: wd2_buf.slot,
                wu_slot: wu_buf.slot,
                y_slot: y_sw_got.slot,
                r_tot: r_tot as u32,
                k: k as u32,
                m: m as u32,
                o: o as u32,
                scale_f32_bits: 1.0f32.to_bits(),
                flags: HC_F_SWIGLU,
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(
            read_u16(&y_sw_got, 0, t * o),
            read_u16(&y_sw_ref, 0, t * o),
            "HC_F_SWIGLU must match 2-GEMM + SwiGLU bit-for-bit in Emu"
        );
    }

    #[test]
    #[expect(clippy::chunks_exact_to_as_chunks)]
    fn native_quant_dense_gemm_all_six_formats_and_validation() {
        let mut emu = Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL);
        assert!(emu.supports_gemm_native_quant());
        let (t, k, o) = (64usize, 256usize, 64usize);
        let mut seed = 0x3141_5926u32;

        let x_buf = emu.alloc(0, round_up(t * k * 2)).unwrap();
        let mut x_f32 = vec![0f32; t * k];
        let mut x_tiles = vec![0u16; t * k];
        for m in 0..t {
            for kk in 0..k {
                let h = f32_to_half(rand_f(&mut seed, 1.0));
                x_f32[m * k + kk] = half_to_f32(h);
                let tile = (m / 32) * (k / 32) + kk / 32;
                x_tiles[tile * TILE_ELMS + tile_idx(m, kk)] = h;
            }
        }
        write_u16(&x_buf, 0, &x_tiles);
        let y_buf = emu.alloc(0, round_up(t * o * 2)).unwrap();

        let cases: &[(u32, u32)] = &[
            (GF_Q4K, MOE_KIND_Q4K_8X8),
            (GF_Q5K, MOE_KIND_Q5K_8X8),
            (GF_Q6K, MOE_KIND_Q6K_8X8),
            (GF_LUT4_IQ4_XS, MOE_KIND_LUT4_IQ4_XS),
            (GF_LUT4_IQ3_S, MOE_KIND_LUT4_IQ3_S),
            (GF_LUT4_IQ3_XXS, MOE_KIND_LUT4_IQ3_XXS),
        ];

        for &(flag, kind) in cases {
            let wlen = moe_matrix_bytes(kind, o as u32, k as u32);
            let w_buf = emu.alloc(0, round_up(wlen)).unwrap();
            let mut raw = vec![0u8; wlen];
            // Populate valid finite scales and deterministic quant bytes.
            match kind {
                MOE_KIND_Q4K_8X8 | MOE_KIND_Q5K_8X8 => {
                    let blk_b = if kind == MOE_KIND_Q5K_8X8 { 1408 } else { 1152 };
                    for blk in raw.chunks_exact_mut(blk_b) {
                        for j in 0..8 {
                            let d = f32_to_half(0.002 * (1 + j) as f32).to_le_bytes();
                            let dm = f32_to_half(0.001 * (1 + j) as f32).to_le_bytes();
                            blk[2 * j..2 * j + 2].copy_from_slice(&d);
                            blk[16 + 2 * j..16 + 2 * j + 2].copy_from_slice(&dm);
                        }
                        for b in &mut blk[32..] {
                            *b = (rng(&mut seed) & 0xff) as u8;
                        }
                    }
                }
                MOE_KIND_Q6K_8X8 => {
                    for blk in raw.chunks_exact_mut(1680) {
                        for j in 0..8 {
                            let d = f32_to_half(0.001 * (1 + j) as f32).to_le_bytes();
                            blk[2 * j..2 * j + 2].copy_from_slice(&d);
                        }
                        for b in &mut blk[16..144] {
                            *b = ((rng(&mut seed) % 31) as i8 - 15) as u8;
                        }
                        for b in &mut blk[144..] {
                            *b = (rng(&mut seed) & 0xff) as u8;
                        }
                    }
                }
                _ => {
                    for blk in raw.chunks_exact_mut(560) {
                        for j in 0..4 {
                            let d = (0.0005 * (1 + j) as f32).to_le_bytes();
                            blk[4 * j..4 * j + 4].copy_from_slice(&d);
                        }
                        for b in &mut blk[16..48] {
                            *b = ((rng(&mut seed) % 17) as i8 - 8) as u8;
                        }
                        for b in &mut blk[48..] {
                            *b = (rng(&mut seed) & 0xff) as u8;
                        }
                    }
                }
            }
            unsafe {
                std::ptr::copy_nonoverlapping(raw.as_ptr(), w_buf.ptr, wlen);
            }
            emu.gemm(
                0,
                &GemmArgs {
                    x_slot: x_buf.slot,
                    w_slot: w_buf.slot,
                    y_slot: y_buf.slot,
                    t: t as u32,
                    k: k as u32,
                    o: o as u32,
                    flags: flag | GF_YCOL,
                    ..Default::default()
                },
            )
            .expect("native quant dense gemm");

            let w_ref = deq_kquant_matrix_f32(kind, &raw, o, k);
            let y_got = read_u16(&y_buf, 0, t * o);
            let nrt = t / 32;
            for m in 0..t {
                for n in 0..o {
                    let mut acc = 0f32;
                    for kk in 0..k {
                        acc += x_f32[m * k + kk] * w_ref[n * k + kk];
                    }
                    let tile = (n / 32) * nrt + m / 32;
                    let got = y_got[tile * TILE_ELMS + tile_idx(m, n)];
                    assert_eq!(got, f32_to_half(acc), "mismatch kind={kind} m={m} n={n}");
                }
            }
        }

        // Reject mutually-exclusive weight formats and K % 256 != 0.
        assert!(emu
            .gemm(
                0,
                &GemmArgs {
                    x_slot: x_buf.slot,
                    w_slot: x_buf.slot,
                    y_slot: y_buf.slot,
                    t: 32,
                    k: 256,
                    o: 32,
                    flags: GF_W8 | GF_Q4K,
                    ..Default::default()
                },
            )
            .is_err());
        assert!(emu
            .gemm(
                0,
                &GemmArgs {
                    x_slot: x_buf.slot,
                    w_slot: x_buf.slot,
                    y_slot: y_buf.slot,
                    t: 32,
                    k: 128,
                    o: 32,
                    flags: GF_Q4K,
                    ..Default::default()
                },
            )
            .is_err());
    }

    #[test]
    fn w8a8_emu_reference_parity_3pass_2pass_fwht_tiles_and_odd_t() {
        let mut emu = Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL);
        assert!(emu.supports_w8a8());
        let (k, o, k_blk) = (512usize, 64usize, 256usize);
        let mut seed = 0x55aa_1234u32;

        // Random W[o][k]
        let ws = 1.0f32 / (k as f32).sqrt();
        let w_f32: Vec<f32> = (0..o * k).map(|_| rand_f(&mut seed, ws)).collect();
        let wlen = w8a8_weight_bytes(o as u32, k as u32, k_blk as u32);

        for &(t, apply_fwht, two_pass, x_tiles, ycol) in &[
            (64usize, true, false, false, false),
            (64, true, true, true, true),
            (32, true, true, true, true),    // odd T/32 = 1!
            (96, false, false, true, false), // odd T/32 = 3, no FWHT!
        ] {
            let mut packed_w = vec![0u8; wlen];
            crate::wfmt::pack_w8a8_from_f32(&mut packed_w, &w_f32, o, k, k_blk, apply_fwht);
            let w_buf = emu.alloc(0, round_up(wlen)).unwrap();
            unsafe { std::ptr::copy_nonoverlapping(packed_w.as_ptr(), w_buf.ptr, wlen) };

            let x_buf = emu.alloc(0, round_up(t * k * 2)).unwrap();
            let y_buf = emu.alloc(0, round_up(t * o * 2)).unwrap();
            let mut x_ref = vec![0f32; t * k];
            let mut x_u16 = vec![0u16; t * k];
            for m in 0..t {
                for kk in 0..k {
                    let mut v = rand_f(&mut seed, 1.5);
                    if apply_fwht && kk % 100 == 0 {
                        v *= 20.0; // 1% 20x outlier channels!
                    }
                    let h = f32_to_half(v);
                    x_ref[m * k + kk] = half_to_f32(h);
                    if x_tiles {
                        let tile = (m / 32) * (k / 32) + kk / 32;
                        x_u16[tile * TILE_ELMS + tile_idx(m, kk)] = h;
                    } else {
                        x_u16[m * k + kk] = h;
                    }
                }
            }
            write_u16(&x_buf, 0, &x_u16);

            let mut flags = 0u32;
            if ycol {
                flags |= W8A8_F_YCOL;
            }
            if apply_fwht {
                flags |= W8A8_F_FWHT64;
            }
            if two_pass {
                flags |= W8A8_F_2PASS;
            }
            if x_tiles {
                flags |= W8A8_F_X_TILES;
            }
            emu.gemm_w8a8(
                0,
                &GemmW8a8Args {
                    x_slot: x_buf.slot,
                    w_slot: w_buf.slot,
                    y_slot: y_buf.slot,
                    t: t as u32,
                    k: k as u32,
                    o: o as u32,
                    k_blk: k_blk as u32,
                    flags,
                    shift_plus_1: 0,
                    vtcm_cap: 0,
                    ..Default::default()
                },
            )
            .expect("gemm_w8a8");

            let y_u16 = read_u16(&y_buf, 0, t * o);
            let (nrt, not) = (t / 32, o / 32);
            let (mut se, mut sr, mut dot, mut g2) = (0f64, 0f64, 0f64, 0f64);
            for m in 0..t {
                for n in 0..o {
                    let mut ref_v = 0f64;
                    for kk in 0..k {
                        ref_v += x_ref[m * k + kk] as f64 * w_f32[n * k + kk] as f64;
                    }
                    let tile = if ycol {
                        (n / 32) * nrt + m / 32
                    } else {
                        (m / 32) * not + n / 32
                    };
                    let got = half_to_f32(y_u16[tile * TILE_ELMS + tile_idx(m, n)]) as f64;
                    se += (got - ref_v).powi(2);
                    sr += ref_v.powi(2);
                    dot += got * ref_v;
                    g2 += got.powi(2);
                }
            }
            let rel_rmse = (se / sr).sqrt();
            let cos = dot / (g2 * sr).sqrt();
            assert!(
                cos > 0.9995 && rel_rmse < 0.02,
                "W8A8 parity failed (t={t}, fwht={apply_fwht}, 2p={two_pass}, xt={x_tiles}, yc={ycol}): cos={cos:.6} rel_rmse={rel_rmse:.4}"
            );
        }
    }

    #[test]
    fn wave18_w8a8_swiglu_emu_parity_chained_batch_and_validation() {
        use crate::{BatchArgs, BatchCmd, W8A8_F_SWIGLU};

        let mut emu = Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL);
        assert!(emu.supports_w8a8());
        assert!(emu.supports_w8a8_swiglu());

        // 1. Parity across (T, K, FF, K_blk, fwht, 2pass, x_tiles, ycol)
        let cases = [
            (
                32usize, 128usize, 64usize, 64usize, false, false, false, false,
            ),
            (96, 256, 128, 128, true, true, true, false),
            (64, 256, 128, 256, true, true, false, true),
            (96, 256, 64, 128, true, false, true, true),
        ];
        for (idx, &(t, k, ff, k_blk, apply_fwht, two_pass, x_tiles, ycol)) in
            cases.iter().enumerate()
        {
            let o = 2 * ff;
            let mut rng = 0x11b0_0001u32 + idx as u32 * 7919;
            let mut next_f = || -> f32 {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                ((rng >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
            };
            let x_f16: Vec<u16> = (0..t * k).map(|_| f32_to_half(next_f() * 0.7)).collect();
            let x_ref: Vec<f32> = x_f16.iter().map(|&h| half_to_f32(h)).collect();
            let w_gate: Vec<f32> = (0..ff * k).map(|_| next_f() * 0.3).collect();
            let w_up: Vec<f32> = (0..ff * k).map(|_| next_f() * 0.3).collect();
            // Interleaved [g_p, u_p] 32-row tile pairs
            let mut w_inter = vec![0f32; o * k];
            for p in 0..(ff / 32) {
                for r in 0..32 {
                    let g_src = (p * 32 + r) * k;
                    let g_dst = ((2 * p) * 32 + r) * k;
                    let u_dst = ((2 * p + 1) * 32 + r) * k;
                    w_inter[g_dst..g_dst + k].copy_from_slice(&w_gate[g_src..g_src + k]);
                    w_inter[u_dst..u_dst + k].copy_from_slice(&w_up[g_src..g_src + k]);
                }
            }
            let wlen = w8a8_weight_bytes(o as u32, k as u32, k_blk as u32);
            let mut packed_w = vec![0u8; wlen];
            crate::wfmt::pack_w8a8_from_f32(&mut packed_w, &w_inter, o, k, k_blk, apply_fwht);

            let x_buf = emu.alloc(0, (t * k * 2).div_ceil(4096) * 4096).unwrap();
            let w_buf = emu.alloc(0, wlen.div_ceil(4096) * 4096).unwrap();
            let y_buf = emu.alloc(0, (t * ff * 2).div_ceil(4096) * 4096).unwrap();
            if x_tiles {
                let mut xt = vec![0u16; t * k];
                let nkt = k / 32;
                for m in 0..t {
                    for kk in 0..k {
                        let tile = (m / 32) * nkt + kk / 32;
                        xt[tile * TILE_ELMS + tile_idx(m, kk)] = x_f16[m * k + kk];
                    }
                }
                write_u16(&x_buf, 0, &xt);
            } else {
                write_u16(&x_buf, 0, &x_f16);
            }
            unsafe {
                std::ptr::copy_nonoverlapping(packed_w.as_ptr(), w_buf.ptr, packed_w.len());
            }

            let mut flags = W8A8_F_SWIGLU;
            if ycol {
                flags |= W8A8_F_YCOL;
            }
            if apply_fwht {
                flags |= W8A8_F_FWHT64;
            }
            if two_pass {
                flags |= W8A8_F_2PASS;
            }
            if x_tiles {
                flags |= W8A8_F_X_TILES;
            }
            emu.gemm_w8a8(
                0,
                &GemmW8a8Args {
                    x_slot: x_buf.slot,
                    w_slot: w_buf.slot,
                    y_slot: y_buf.slot,
                    t: t as u32,
                    k: k as u32,
                    o: o as u32,
                    k_blk: k_blk as u32,
                    flags,
                    shift_plus_1: 0,
                    vtcm_cap: 0,
                    ..Default::default()
                },
            )
            .expect("gemm_w8a8 swiglu");

            let y_u16 = read_u16(&y_buf, 0, t * ff);
            let (nrt, not_out) = (t / 32, ff / 32);
            let (mut dot, mut g2, mut r2) = (0f64, 0f64, 0f64);
            for m in 0..t {
                for n in 0..ff {
                    let (mut gv, mut uv) = (0f64, 0f64);
                    for kk in 0..k {
                        let xv = x_ref[m * k + kk] as f64;
                        gv += xv * w_gate[n * k + kk] as f64;
                        uv += xv * w_up[n * k + kk] as f64;
                    }
                    let ref_v = (gv / (1.0 + (-gv).exp())) * uv;
                    let tile = if ycol {
                        (n / 32) * nrt + m / 32
                    } else {
                        (m / 32) * not_out + n / 32
                    };
                    let got = half_to_f32(y_u16[tile * TILE_ELMS + tile_idx(m, n)]) as f64;
                    dot += got * ref_v;
                    g2 += got * got;
                    r2 += ref_v * ref_v;
                }
            }
            let cos = dot / (g2 * r2).sqrt();
            assert!(
                cos > 0.999,
                "W8A8+SwiGLU parity failed (case {idx}): cos={cos:.6}"
            );
        }

        // 2. Chained OXN_OP_BATCH: GateUp(W8A8+SWIGLU, ycol=0) -> Down(W8A8, X_TILES)
        let (t, k, ff, k_blk) = (64usize, 128usize, 128usize, 64usize);
        let mut rng = 0x55aa_11b2u32;
        let mut next_f = || -> f32 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            ((rng >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };
        let x_f16: Vec<u16> = (0..t * k).map(|_| f32_to_half(next_f() * 0.5)).collect();
        let w_gu_f32: Vec<f32> = (0..2 * ff * k).map(|_| next_f() * 0.25).collect();
        let w_dn_f32: Vec<f32> = (0..k * ff).map(|_| next_f() * 0.25).collect();
        let mut w_gu_p = vec![0u8; w8a8_weight_bytes((2 * ff) as u32, k as u32, k_blk as u32)];
        let mut w_dn_p = vec![0u8; w8a8_weight_bytes(k as u32, ff as u32, k_blk as u32)];
        crate::wfmt::pack_w8a8_from_f32(&mut w_gu_p, &w_gu_f32, 2 * ff, k, k_blk, true);
        crate::wfmt::pack_w8a8_from_f32(&mut w_dn_p, &w_dn_f32, k, ff, k_blk, true);

        let x_buf = emu.alloc(0, (t * k * 2).div_ceil(4096) * 4096).unwrap();
        let wgu_buf = emu.alloc(0, w_gu_p.len().div_ceil(4096) * 4096).unwrap();
        let wdn_buf = emu.alloc(0, w_dn_p.len().div_ceil(4096) * 4096).unwrap();
        let mid_buf = emu.alloc(0, (t * ff * 2).div_ceil(4096) * 4096).unwrap();
        let y_buf = emu.alloc(0, (t * k * 2).div_ceil(4096) * 4096).unwrap();
        let cmd_buf = emu.alloc(0, 4096).unwrap();
        write_u16(&x_buf, 0, &x_f16);
        unsafe {
            std::ptr::copy_nonoverlapping(w_gu_p.as_ptr(), wgu_buf.ptr, w_gu_p.len());
            std::ptr::copy_nonoverlapping(w_dn_p.as_ptr(), wdn_buf.ptr, w_dn_p.len());
        }

        let cmds = [
            BatchCmd::gemm_w8a8(&GemmW8a8Args {
                x_slot: x_buf.slot,
                w_slot: wgu_buf.slot,
                y_slot: mid_buf.slot,
                t: t as u32,
                k: k as u32,
                o: (2 * ff) as u32,
                k_blk: k_blk as u32,
                flags: W8A8_F_FWHT64 | W8A8_F_2PASS | W8A8_F_SWIGLU,
                ..Default::default()
            }),
            BatchCmd::gemm_w8a8(&GemmW8a8Args {
                x_slot: mid_buf.slot,
                w_slot: wdn_buf.slot,
                y_slot: y_buf.slot,
                t: t as u32,
                k: ff as u32,
                o: k as u32,
                k_blk: k_blk as u32,
                flags: W8A8_F_FWHT64 | W8A8_F_2PASS | W8A8_F_X_TILES | W8A8_F_YCOL,
                ..Default::default()
            }),
        ];
        let cmd_bytes = unsafe {
            std::slice::from_raw_parts(cmds.as_ptr() as *const u8, std::mem::size_of_val(&cmds))
        };
        unsafe {
            std::ptr::copy_nonoverlapping(cmd_bytes.as_ptr(), cmd_buf.ptr, cmd_bytes.len());
        }
        emu.batch(
            0,
            &BatchArgs {
                cmd_slot: cmd_buf.slot,
                cmd_off: 0,
                count: 2,
                flags: 0,
            },
        )
        .expect("chained W8A8+SwiGLU -> Down batch");

        let y_chained = read_u16(&y_buf, 0, t * k);
        // Compare against separate calls: must be bit-exact!
        let y_sep_buf = emu.alloc(0, (t * k * 2).div_ceil(4096) * 4096).unwrap();
        emu.gemm_w8a8(
            0,
            &GemmW8a8Args {
                x_slot: mid_buf.slot,
                w_slot: wdn_buf.slot,
                y_slot: y_sep_buf.slot,
                t: t as u32,
                k: ff as u32,
                o: k as u32,
                k_blk: k_blk as u32,
                flags: W8A8_F_FWHT64 | W8A8_F_2PASS | W8A8_F_X_TILES | W8A8_F_YCOL,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(y_chained, read_u16(&y_sep_buf, 0, t * k));

        let resident = BatchArgs {
            cmd_slot: cmd_buf.slot,
            cmd_off: 0,
            count: 2,
            flags: crate::BATCH_F_VTCM_FFN,
        };
        let poison = vec![0x7e01; t * ff];
        write_u16(&mid_buf, 0, &poison);
        write_u16(&y_buf, 0, &vec![0; t * k]);
        emu.batch(0, &resident).unwrap();
        assert_eq!(read_u16(&y_buf, 0, t * k), y_chained);
        assert_eq!(read_u16(&mid_buf, 0, t * ff), poison);
        assert!(emu.ffn_edge.is_none());
        emu.moe_caps &= !crate::CAP_VTCM_FFN;
        assert!(emu.batch(0, &resident).is_err());
        emu.moe_caps |= crate::CAP_VTCM_FFN;
        assert!(emu
            .batch(
                0,
                &BatchArgs {
                    count: 1,
                    ..resident
                }
            )
            .is_err());
        for (i, field, value) in [
            (1, 1, 128),
            (0, 10, W8A8_F_SWIGLU | W8A8_F_YCOL),
            (1, 10, 0),
            (0, 12, 1 << 22),
            (1, 7, u32::MAX),
        ] {
            let mut invalid = cmds;
            invalid[i].a[field] = value;
            assert!(crate::ffn_edge_bytes(&invalid, 8 << 20).is_none());
        }
        assert!(crate::ffn_edge_bytes(&cmds, (2 << 20) + (t * ff * 2) as u32 - 1).is_none());

        emu.moe_caps &= !crate::CAP_MULTI_FFN;
        assert!(emu
            .batch(
                0,
                &BatchArgs {
                    count: 4,
                    flags: crate::BATCH_F_MULTI_FFN,
                    ..resident
                }
            )
            .is_err());

        // 3. Rejections: O % 64 != 0, missing CAP_W8A8_SWIGLU, short Y buffer, Y overlap
        assert!(emu
            .gemm_w8a8(
                0,
                &GemmW8a8Args {
                    x_slot: x_buf.slot,
                    w_slot: wgu_buf.slot,
                    y_slot: mid_buf.slot,
                    t: 32,
                    k: 128,
                    o: 96, // not multiple of 64!
                    k_blk: 64,
                    flags: W8A8_F_SWIGLU,
                    ..Default::default()
                },
            )
            .is_err());
        let short_y = emu.alloc(0, 4096).unwrap();
        assert!(emu
            .gemm_w8a8(
                0,
                &GemmW8a8Args {
                    x_slot: x_buf.slot,
                    w_slot: wgu_buf.slot,
                    y_slot: short_y.slot,
                    t: 64,
                    k: 128,
                    o: 256, // needs 64*256 = 16384 B > 4096 B
                    k_blk: 64,
                    flags: W8A8_F_SWIGLU,
                    ..Default::default()
                },
            )
            .is_err());
        let mut legacy_emu = Emu::with_moe_caps(8 << 20, 1, CAP_GEMM_W8A8);
        assert!(legacy_emu.supports_w8a8());
        assert!(!legacy_emu.supports_w8a8_swiglu());
        let lx = legacy_emu.alloc(0, 16384).unwrap();
        let lw = legacy_emu.alloc(0, 65536).unwrap();
        let ly = legacy_emu.alloc(0, 16384).unwrap();
        assert!(legacy_emu
            .gemm_w8a8(
                0,
                &GemmW8a8Args {
                    x_slot: lx.slot,
                    w_slot: lw.slot,
                    y_slot: ly.slot,
                    t: 32,
                    k: 128,
                    o: 128,
                    k_blk: 64,
                    flags: W8A8_F_SWIGLU,
                    ..Default::default()
                },
            )
            .is_err());
    }

    #[test]
    #[expect(clippy::chunks_exact_to_as_chunks)]
    fn batch_multi_op_and_hc_out_act_chaining_bit_exact() {
        let mut emu = Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL);
        assert!(emu.supports_batch());
        assert!(emu.supports_hc_out_act());

        let (r_tot, k, m, o) = (2usize, 128usize, 64usize, 128usize);
        let t = r_tot * 32;
        let mut seed = 0xfeed_faceu32;

        let x_buf = emu.alloc(0, round_up(t * k * 2)).unwrap();
        let wd_buf = emu
            .alloc(0, round_up((m / 32) * (k / 32) * W8_TILE_BYTES))
            .unwrap();
        let wu_buf = emu
            .alloc(0, round_up((o / 32) * (m / 32) * W8_TILE_BYTES))
            .unwrap();
        let w2_buf = emu
            .alloc(0, round_up((o / 32) * (o / 32) * W8_TILE_BYTES))
            .unwrap();
        let mid_act_ref = emu.alloc(0, round_up(t * o * 2)).unwrap();
        let mid_ycol_ref = emu.alloc(0, round_up(t * o * 2)).unwrap();
        let mid_act_batch = emu.alloc(0, round_up(t * o * 2)).unwrap();
        let out_ref = emu.alloc(0, round_up(t * o * 2)).unwrap();
        let out_batch = emu.alloc(0, round_up(t * o * 2)).unwrap();
        let cmd_buf = emu.alloc(0, 4096).unwrap();

        let x_tiles: Vec<u16> = (0..t * k)
            .map(|_| f32_to_half(rand_f(&mut seed, 0.5)))
            .collect();
        write_u16(&x_buf, 0, &x_tiles);
        for (buf, rows, cols) in [(&wd_buf, m, k), (&wu_buf, o, m), (&w2_buf, o, o)] {
            let mut raw = vec![0u8; (rows / 32) * (cols / 32) * W8_TILE_BYTES];
            for tile in raw.chunks_exact_mut(W8_TILE_BYTES) {
                for b in &mut tile[..1024] {
                    *b = ((rng(&mut seed) % 127) as i8 - 63) as u8;
                }
                let s = f32_to_half(0.005).to_le_bytes();
                for j in 0..32 {
                    tile[1024 + 2 * j] = s[0];
                    tile[1024 + 2 * j + 1] = s[1];
                }
            }
            unsafe { std::ptr::copy_nonoverlapping(raw.as_ptr(), buf.ptr, raw.len()) };
        }

        // 1. Verify HC_F_OUT_ACT is bit-exact tile-transpose of default ycol=1 output!
        let hc_ycol = HcChainArgs {
            x_slot: x_buf.slot,
            wd_slot: wd_buf.slot,
            wu_slot: wu_buf.slot,
            y_slot: mid_ycol_ref.slot,
            r_tot: r_tot as u32,
            k: k as u32,
            m: m as u32,
            o: o as u32,
            scale_f32_bits: 0.5f32.to_bits(),
            flags: 0,
            ..Default::default()
        };
        let hc_out_act = HcChainArgs {
            y_slot: mid_act_ref.slot,
            flags: HC_F_OUT_ACT,
            ..hc_ycol
        };
        emu.hc_chain(0, &hc_ycol).unwrap();
        emu.hc_chain(0, &hc_out_act).unwrap();
        let yc = read_u16(&mid_ycol_ref, 0, t * o);
        let oa = read_u16(&mid_act_ref, 0, t * o);
        let not = o / 32;
        for rt in 0..r_tot {
            for ot in 0..not {
                let s_yc = &yc[(ot * r_tot + rt) * TILE_ELMS..(ot * r_tot + rt + 1) * TILE_ELMS];
                let s_oa = &oa[(rt * not + ot) * TILE_ELMS..(rt * not + ot + 1) * TILE_ELMS];
                assert_eq!(s_oa, s_yc, "HC_F_OUT_ACT tile ({rt},{ot}) mismatch");
            }
        }

        // 2. Chain HC_CHAIN (HC_F_OUT_ACT) -> GEMM directly via OXN_OP_BATCH and compare bit-exact!
        let gemm_ref = GemmArgs {
            x_slot: mid_act_ref.slot,
            w_slot: w2_buf.slot,
            y_slot: out_ref.slot,
            t: t as u32,
            k: o as u32,
            o: o as u32,
            flags: GF_W8 | GF_YCOL,
            ..Default::default()
        };
        emu.gemm(0, &gemm_ref).unwrap();

        let cmds = [
            BatchCmd::hc_chain(&HcChainArgs {
                y_slot: mid_act_batch.slot,
                ..hc_out_act
            }),
            BatchCmd::gemm(&GemmArgs {
                x_slot: mid_act_batch.slot,
                y_slot: out_batch.slot,
                ..gemm_ref
            }),
        ];
        unsafe {
            std::ptr::copy_nonoverlapping(
                cmds.as_ptr() as *const u8,
                cmd_buf.ptr,
                std::mem::size_of_val(&cmds),
            );
        }
        let st = emu
            .batch(
                0,
                &BatchArgs {
                    cmd_slot: cmd_buf.slot,
                    cmd_off: 0,
                    count: cmds.len() as u32,
                    flags: 0,
                },
            )
            .expect("batch");
        assert_eq!(st.r, 2);
        assert_eq!(read_u16(&out_batch, 0, t * o), read_u16(&out_ref, 0, t * o));

        // 3. Batch validation rejections: count=0, count>64, misaligned offset, bad ver, nested OP_BATCH.
        assert!(emu
            .batch(
                0,
                &BatchArgs {
                    cmd_slot: cmd_buf.slot,
                    cmd_off: 0,
                    count: 0,
                    flags: 0,
                }
            )
            .is_err());
        assert!(emu
            .batch(
                0,
                &BatchArgs {
                    cmd_slot: cmd_buf.slot,
                    cmd_off: 64,
                    count: 1,
                    flags: 0,
                }
            )
            .is_err());
        let bad_cmd = BatchCmd {
            op: crate::OP_BATCH,
            ver: OXN_PROTO_VER,
            a: [0; 14],
        };
        unsafe {
            std::ptr::copy_nonoverlapping(
                &bad_cmd as *const BatchCmd as *const u8,
                cmd_buf.ptr.add(256),
                std::mem::size_of::<BatchCmd>(),
            );
        }
        assert!(emu
            .batch(
                0,
                &BatchArgs {
                    cmd_slot: cmd_buf.slot,
                    cmd_off: 256,
                    count: 1,
                    flags: 0,
                }
            )
            .is_err());
    }

    #[test]
    fn hmxclk_op_code_and_session_bounds() {
        assert_eq!(crate::OP_HMXCLK, 12);
        let mut emu = Emu::new(4 << 20, 2);
        assert_eq!(emu.set_hmxclk(0, true).expect("session 0 enable"), 0);
        assert_eq!(emu.set_hmxclk(1, false).expect("session 1 disable"), 0);
        assert!(emu.set_hmxclk(2, true).is_err());
    }

    #[test]
    #[expect(clippy::identity_op)]
    fn moe_gather_rows_bit_exact_and_vtcm_budget() {
        use crate::{
            moe_ffn_vtcm_need, moe_matrix_bytes, MOE_CAP_FFN, MOE_CAP_GATHER_ROWS, MOE_F_FULL,
            MOE_F_GATE_ONLY, MOE_F_GATHER_ROWS, MOE_GATHER_PAD, MOE_KIND_Q4K_8X8, MOE_KIND_Q6K_8X8,
        };

        // Spec W9-1 VTCM checks (<= 6.1 MiB for K=2048, FF=512, R_cap=8, C_gu=8).
        let vtcm_q4 = moe_ffn_vtcm_need(
            2048,
            512,
            MOE_KIND_Q4K_8X8,
            MOE_KIND_Q4K_8X8,
            8,
            8,
            MOE_F_GATHER_ROWS,
            false,
        );
        let vtcm_q6 = moe_ffn_vtcm_need(
            2048,
            512,
            MOE_KIND_Q6K_8X8,
            MOE_KIND_Q6K_8X8,
            8,
            8,
            MOE_F_GATHER_ROWS,
            false,
        );
        assert!(
            vtcm_q4 <= 6_396_313,
            "Q4K gather VTCM {vtcm_q4} exceeded 6.1 MiB"
        );
        assert!(
            vtcm_q6 <= 6_396_313,
            "Q6K gather VTCM {vtcm_q6} exceeded 6.1 MiB"
        );
        assert!(vtcm_q4 <= (8 << 20) && vtcm_q6 <= (8 << 20));

        // Build synthetic shared row-major fp16 X [T=80, K=256], 2 experts (R=1 and R=2) with
        // contiguous runs, non-contiguous jumps, and MOE_GATHER_PAD rows.
        let (t_total, k, ff) = (80usize, 256usize, 256usize);
        let mut emu = Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL);
        assert!(emu.supports_moe_ffn_gather_rows());

        let x_rm_buf = emu.alloc(0, 64 << 10).unwrap();
        let x_tile_buf = emu.alloc(0, 256 << 10).unwrap();
        let w_buf = emu.alloc(0, 512 << 10).unwrap();
        let y_ref_buf = emu.alloc(0, 256 << 10).unwrap();
        let y_gath_buf = emu.alloc(0, 256 << 10).unwrap();
        let d_ref_buf = emu.alloc(0, 64 << 10).unwrap();
        let d_gath_buf = emu.alloc(0, 64 << 10).unwrap();

        // Populate deterministic row-major fp16 X[T, K].
        let mut x_rm_h = vec![0u16; t_total * k];
        let mut rng = 0x1357_9bdfu32;
        for v in &mut x_rm_h {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            let f = (((rng >> 8) as f32) / 16_777_216.0 - 0.5) * 0.5;
            *v = f32_to_half(f);
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                x_rm_h.as_ptr() as *const u8,
                x_rm_buf.ptr,
                x_rm_h.len() * 2,
            );
        }

        // Populate 2 experts of deterministic Q4_K_8x8 gate|up|down weights.
        let gate_bytes = moe_matrix_bytes(MOE_KIND_Q4K_8X8, ff as u32, k as u32);
        let down_bytes = moe_matrix_bytes(MOE_KIND_Q4K_8X8, k as u32, ff as u32);
        let exp_bytes = (2 * gate_bytes + down_bytes + 127) & !127;
        for e in 0..2usize {
            let dst =
                unsafe { std::slice::from_raw_parts_mut(w_buf.ptr.add(e * exp_bytes), exp_bytes) };
            for (i, b) in dst.iter_mut().enumerate() {
                rng ^= rng << 13;
                rng ^= rng >> 17;
                rng ^= rng << 5;
                // Keep fp16 d/dmin fields small & finite (exponent <= 12 -> ~0.125)
                let blk_off = i % 1152;
                *b = if blk_off < 32 {
                    if blk_off % 2 == 1 {
                        0x2c
                    } else {
                        (rng & 0xff) as u8
                    }
                } else {
                    (rng & 0xff) as u8
                };
            }
        }

        // Expert 0: R=1 (32 rows: 25 tokens + 7 PAD); Expert 1: R=2 (64 rows: 53 tokens + 11 PAD)
        let idx0: Vec<u16> = (0..32)
            .map(|i| {
                if i < 25 {
                    (i * 3) as u16 % t_total as u16
                } else {
                    MOE_GATHER_PAD
                }
            })
            .collect();
        let idx1: Vec<u16> = (0..64)
            .map(|i| {
                if i < 20 {
                    (10 + i) as u16 // contiguous run
                } else if i < 53 {
                    ((i * 7 + 5) % t_total) as u16
                } else {
                    MOE_GATHER_PAD
                }
            })
            .collect();

        // Host-pack pre-tiled X for reference non-gather call.
        let nkt_k = k / 32;
        let pack_expert_tiles = |idxs: &[u16], dst_off: usize| {
            let r_tiles = idxs.len() / 32;
            let dst = unsafe {
                std::slice::from_raw_parts_mut(x_tile_buf.ptr.add(dst_off), r_tiles * nkt_k * 2048)
            };
            dst.fill(0);
            for (row, &tok) in idxs.iter().enumerate() {
                if tok == MOE_GATHER_PAD {
                    continue;
                }
                for kk in 0..k {
                    let h = x_rm_h[tok as usize * k + kk].to_le_bytes();
                    let tile = (row / 32) * nkt_k + kk / 32;
                    let pos = (tile * TILE_ELMS + tile_idx(row, kk)) * 2;
                    dst[pos] = h[0];
                    dst[pos + 1] = h[1];
                }
            }
        };
        let x0_off = 0usize;
        let x1_off = 1 * nkt_k * 2048;
        pack_expert_tiles(&idx0, x0_off);
        pack_expert_tiles(&idx1, x1_off);

        let y0_off = 0u32;
        let y1_off = (1 * nkt_k * 2048) as u32;
        let ref_descs = [
            MoeDesc::new(x0_off as u32, 0, y0_off, 1),
            MoeDesc::new(x1_off as u32, exp_bytes as u32, y1_off, 2),
        ];
        unsafe {
            std::ptr::copy_nonoverlapping(
                ref_descs.as_ptr() as *const u8,
                d_ref_buf.ptr,
                std::mem::size_of_val(&ref_descs),
            );
        }

        // Pack gather descriptors + u16 token indices in d_gath_buf (64B aligned after descs).
        let idx0_off = 128u32;
        let idx1_off = idx0_off + 64u32;
        let gath_descs = [
            MoeDesc::new(idx0_off, 0, y0_off, 1),
            MoeDesc::new(idx1_off, exp_bytes as u32, y1_off, 2),
        ];
        unsafe {
            std::ptr::copy_nonoverlapping(
                gath_descs.as_ptr() as *const u8,
                d_gath_buf.ptr,
                std::mem::size_of_val(&gath_descs),
            );
            std::ptr::copy_nonoverlapping(
                idx0.as_ptr() as *const u8,
                d_gath_buf.ptr.add(idx0_off as usize),
                idx0.len() * 2,
            );
            std::ptr::copy_nonoverlapping(
                idx1.as_ptr() as *const u8,
                d_gath_buf.ptr.add(idx1_off as usize),
                idx1.len() * 2,
            );
        }

        for extra_flag in [MOE_F_FULL, MOE_F_GATE_ONLY] {
            let ref_args = MoeFfnArgs {
                x_slot: x_tile_buf.slot,
                x_off: 0,
                w_slot: w_buf.slot,
                w_off: 0,
                y_slot: y_ref_buf.slot,
                y_off: 0,
                d_slot: d_ref_buf.slot,
                d_off: 0,
                k: k as u32,
                ff: ff as u32,
                experts: 2,
                gate_kind: MOE_KIND_Q4K_8X8,
                down_kind: MOE_KIND_Q4K_8X8,
                flags: extra_flag,
            };
            let gath_args = MoeFfnArgs {
                x_slot: x_rm_buf.slot,
                d_slot: d_gath_buf.slot,
                y_slot: y_gath_buf.slot,
                flags: extra_flag | MOE_F_GATHER_ROWS,
                ..ref_args
            };
            emu.moe_ffn(0, &ref_args).expect("ref moe_ffn");
            emu.moe_ffn(0, &gath_args).expect("gather moe_ffn");
            let total_y_bytes = 3 * nkt_k * 2048;
            let y_ref = unsafe { std::slice::from_raw_parts(y_ref_buf.ptr, total_y_bytes) };
            let y_got = unsafe { std::slice::from_raw_parts(y_gath_buf.ptr, total_y_bytes) };
            assert_eq!(
                y_ref, y_got,
                "gather_rows must be bit-exact (flag={extra_flag})"
            );
        }

        // Negative checks: capability gating & OOB token index rejection.
        let mut legacy = Emu::with_moe_caps(8 << 20, 1, MOE_CAP_FFN);
        assert!(!legacy.supports_moe_ffn_gather_rows());
        let lx = legacy.alloc(0, 64 << 10).unwrap();
        let lw = legacy.alloc(0, 512 << 10).unwrap();
        let ly = legacy.alloc(0, 256 << 10).unwrap();
        let ld = legacy.alloc(0, 64 << 10).unwrap();
        assert!(legacy
            .moe_ffn(
                0,
                &MoeFfnArgs {
                    x_slot: lx.slot,
                    w_slot: lw.slot,
                    y_slot: ly.slot,
                    d_slot: ld.slot,
                    k: k as u32,
                    ff: ff as u32,
                    experts: 1,
                    gate_kind: MOE_KIND_Q4K_8X8,
                    down_kind: MOE_KIND_Q4K_8X8,
                    flags: MOE_F_GATHER_ROWS,
                    ..Default::default()
                }
            )
            .is_err());

        // OOB token index (> x_cap / row_bytes) must fail cleanly.
        let mut bad_emu = Emu::with_moe_caps(8 << 20, 1, MOE_CAP_FFN | MOE_CAP_GATHER_ROWS);
        let bx = bad_emu.alloc(0, 4096).unwrap(); // 4096 / 512 = 8 tokens max
        let bw = bad_emu.alloc(0, 256 << 10).unwrap();
        let by = bad_emu.alloc(0, 64 << 10).unwrap();
        let bd = bad_emu.alloc(0, 4096).unwrap();
        let bdesc = MoeDesc::new(64, 0, 0, 1);
        let mut bidx = [0u16; 32];
        bidx[5] = 8; // out of bounds!
        unsafe {
            std::ptr::copy_nonoverlapping(
                &bdesc as *const MoeDesc as *const u8,
                bd.ptr,
                std::mem::size_of::<MoeDesc>(),
            );
            std::ptr::copy_nonoverlapping(bidx.as_ptr() as *const u8, bd.ptr.add(64), 64);
        }
        assert!(bad_emu
            .moe_ffn(
                0,
                &MoeFfnArgs {
                    x_slot: bx.slot,
                    w_slot: bw.slot,
                    y_slot: by.slot,
                    d_slot: bd.slot,
                    k: k as u32,
                    ff: ff as u32,
                    experts: 1,
                    gate_kind: MOE_KIND_Q4K_8X8,
                    down_kind: MOE_KIND_Q4K_8X8,
                    flags: MOE_F_GATHER_ROWS,
                    ..Default::default()
                }
            )
            .is_err());
    }

    #[test]
    fn gemm_swiglu_epilogue_and_chained_down_batch() {
        let mut emu = Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL);
        assert!(emu.supports_gemm_swiglu());

        let (t, k, ff) = (64usize, 64usize, 64usize);
        let o_gu = 2 * ff; // 128 cols = 2 interleaved [g_j, u_j] pairs
        let x_buf = emu.alloc(0, 64 << 10).unwrap();
        let w_gu_buf = emu.alloc(0, 64 << 10).unwrap();
        let w_dn_buf = emu.alloc(0, 64 << 10).unwrap();
        let h_buf = emu.alloc(0, 64 << 10).unwrap();
        let y_ref_gu = emu.alloc(0, 64 << 10).unwrap();
        let y_batch_dn = emu.alloc(0, 64 << 10).unwrap();
        let y_ref_dn = emu.alloc(0, 64 << 10).unwrap();
        let cmd_buf = emu.alloc(0, 4096).unwrap();

        let mut rng = 0x2468_ace1u32;
        let mut next_h = || -> u16 {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            let f = (((rng >> 8) as f32) / 16_777_216.0 - 0.5) * 0.4;
            f32_to_half(f)
        };

        // Pack X[t, k], W_gu[o_gu, k] (interleaved 32-col [g_j, u_j] pairs), W_dn[k, ff].
        let nff = ff / 32;
        let pack_act = |buf: Buf, rows: usize, cols: usize, vals: &[u16]| {
            let nc = cols / 32;
            for m in 0..rows {
                for kk in 0..cols {
                    let tile = (m / 32) * nc + kk / 32;
                    let pos = (tile * TILE_ELMS + tile_idx(m, kk)) * 2;
                    let b = vals[m * cols + kk].to_le_bytes();
                    unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), buf.ptr.add(pos), 2) };
                }
            }
        };
        let pack_wt = |buf: Buf, out_d: usize, in_d: usize, vals: &[u16]| {
            let ni = in_d / 32;
            for n in 0..out_d {
                for kk in 0..in_d {
                    let tile = (n / 32) * ni + kk / 32;
                    let pos = (tile * TILE_ELMS + tile_idx(kk, n)) * 2;
                    let b = vals[n * in_d + kk].to_le_bytes();
                    unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), buf.ptr.add(pos), 2) };
                }
            }
        };

        let x_h: Vec<u16> = (0..t * k).map(|_| next_h()).collect();
        let w_gu_h: Vec<u16> = (0..o_gu * k).map(|_| next_h()).collect();
        let w_dn_h: Vec<u16> = (0..k * ff).map(|_| next_h()).collect();
        pack_act(x_buf, t, k, &x_h);
        pack_wt(w_gu_buf, o_gu, k, &w_gu_h);
        pack_wt(w_dn_buf, k, ff, &w_dn_h);

        // Reference: plain GEMM gate_up (ycol=0) -> host SwiGLU -> down GEMM.
        emu.gemm(
            0,
            &GemmArgs {
                x_slot: x_buf.slot,
                w_slot: w_gu_buf.slot,
                y_slot: y_ref_gu.slot,
                t: t as u32,
                k: k as u32,
                o: o_gu as u32,
                ..Default::default()
            },
        )
        .unwrap();
        let mut h_ref_rm = vec![0u16; t * ff];
        let not_gu = o_gu / 32;
        let yb_gu = unsafe { std::slice::from_raw_parts(y_ref_gu.ptr, 2 * t * o_gu) };
        for m in 0..t {
            for j in 0..nff {
                for col in 0..32 {
                    let g_tile = (m / 32) * not_gu + 2 * j;
                    let u_tile = (m / 32) * not_gu + 2 * j + 1;
                    let gh =
                        half_to_f32(u16_at(yb_gu, (g_tile * TILE_ELMS + tile_idx(m, col)) * 2));
                    let uh =
                        half_to_f32(u16_at(yb_gu, (u_tile * TILE_ELMS + tile_idx(m, col)) * 2));
                    h_ref_rm[m * ff + j * 32 + col] =
                        f32_to_half((gh / (1.0f32 + (-gh).exp())) * uh);
                }
            }
        }
        pack_act(h_buf, t, ff, &h_ref_rm);
        emu.gemm(
            0,
            &GemmArgs {
                x_slot: h_buf.slot,
                w_slot: w_dn_buf.slot,
                y_slot: y_ref_dn.slot,
                t: t as u32,
                k: ff as u32,
                o: k as u32,
                flags: GF_YCOL,
                ..Default::default()
            },
        )
        .unwrap();

        // Chained OXN_OP_BATCH: GF_SWIGLU (ycol=0 -> activation-tiled h_buf) -> down GEMM!
        unsafe { std::ptr::write_bytes(h_buf.ptr, 0, 2 * t * ff) };
        let cmds = [
            BatchCmd::gemm(&GemmArgs {
                x_slot: x_buf.slot,
                w_slot: w_gu_buf.slot,
                y_slot: h_buf.slot,
                t: t as u32,
                k: k as u32,
                o: o_gu as u32,
                flags: GF_SWIGLU,
                ..Default::default()
            }),
            BatchCmd::gemm(&GemmArgs {
                x_slot: h_buf.slot,
                w_slot: w_dn_buf.slot,
                y_slot: y_batch_dn.slot,
                t: t as u32,
                k: ff as u32,
                o: k as u32,
                flags: GF_YCOL,
                ..Default::default()
            }),
        ];
        unsafe {
            std::ptr::copy_nonoverlapping(
                cmds.as_ptr() as *const u8,
                cmd_buf.ptr,
                std::mem::size_of_val(&cmds),
            );
        }
        emu.batch(
            0,
            &BatchArgs {
                cmd_slot: cmd_buf.slot,
                cmd_off: 0,
                count: 2,
                flags: 0,
            },
        )
        .expect("chained swiglu+down batch");

        let y_ref = unsafe { std::slice::from_raw_parts(y_ref_dn.ptr, 2 * t * k) };
        let y_got = unsafe { std::slice::from_raw_parts(y_batch_dn.ptr, 2 * t * k) };
        assert_eq!(y_ref, y_got, "chained GF_SWIGLU -> down must be bit-exact");

        // Negative checks: O % 64 != 0, odd C override, and missing capability bit.
        assert!(emu
            .gemm(
                0,
                &GemmArgs {
                    x_slot: x_buf.slot,
                    w_slot: w_gu_buf.slot,
                    y_slot: h_buf.slot,
                    t: t as u32,
                    k: k as u32,
                    o: 96,
                    flags: GF_SWIGLU,
                    ..Default::default()
                }
            )
            .is_err());
        assert!(emu
            .gemm(
                0,
                &GemmArgs {
                    x_slot: x_buf.slot,
                    w_slot: w_gu_buf.slot,
                    y_slot: h_buf.slot,
                    t: t as u32,
                    k: k as u32,
                    o: o_gu as u32,
                    flags: GF_SWIGLU,
                    c: 3,
                    ..Default::default()
                }
            )
            .is_err());
        let mut legacy = Emu::with_moe_caps(8 << 20, 1, CAP_GEMM_NATIVE_QUANT);
        assert!(!legacy.supports_gemm_swiglu());
        let lx = legacy.alloc(0, 64 << 10).unwrap();
        let lw = legacy.alloc(0, 64 << 10).unwrap();
        let ly = legacy.alloc(0, 64 << 10).unwrap();
        assert!(legacy
            .gemm(
                0,
                &GemmArgs {
                    x_slot: lx.slot,
                    w_slot: lw.slot,
                    y_slot: ly.slot,
                    t: t as u32,
                    k: k as u32,
                    o: o_gu as u32,
                    flags: GF_SWIGLU,
                    ..Default::default()
                }
            )
            .is_err());
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_ref_f32_d(
        q: &[u16],
        gate: Option<&[u16]>,
        k: &[u16],
        v: &[u16],
        nq: usize,
        nkv: usize,
        hq: usize,
        hkv: usize,
        q_pos0: usize,
        kv_stride: usize,
        d: usize,
        scale: f32,
        causal: bool,
    ) -> Vec<u16> {
        let gqa = hq / hkv;
        let mut out = vec![0u16; nq * hq * d];
        for hkv_i in 0..hkv {
            for t in 0..nq {
                let valid_end = if causal {
                    (q_pos0 + t + 1).min(nkv)
                } else {
                    nkv
                };
                for g in 0..gqa {
                    let h = hkv_i * gqa + g;
                    let q_row = ((hkv_i * nq + t) * gqa + g) * d;
                    let mut s = vec![0.0f32; valid_end];
                    let mut m = f32::NEG_INFINITY;
                    for (j, sj) in s.iter_mut().enumerate() {
                        let k_row = hkv_i * kv_stride + j * d;
                        let mut dot = 0.0f32;
                        for dim in 0..d {
                            dot += half_to_f32(q[q_row + dim]) * half_to_f32(k[k_row + dim]);
                        }
                        *sj = dot * scale;
                        if *sj > m {
                            m = *sj;
                        }
                    }
                    let mut acc = vec![0.0f32; d];
                    let mut l = 0.0f32;
                    for (j, &sj) in s.iter().enumerate() {
                        let p = (sj - m).exp();
                        l += p;
                        let v_row = hkv_i * kv_stride + j * d;
                        for (dim, a_d) in acc.iter_mut().enumerate() {
                            *a_d += p * half_to_f32(v[v_row + dim]);
                        }
                    }
                    let inv_l = if l > 0.0 { 1.0 / l } else { 0.0 };
                    for (dim, &a_d) in acc.iter().enumerate() {
                        let mut val = a_d * inv_l;
                        if let Some(gs) = gate {
                            let gv = half_to_f32(gs[q_row + dim]);
                            val *= 1.0 / (1.0 + (-gv).exp());
                        }
                        out[(t * hq + h) * d + dim] = f32_to_half(val);
                    }
                }
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_ref_f32(
        q: &[u16],
        gate: Option<&[u16]>,
        k: &[u16],
        v: &[u16],
        nq: usize,
        nkv: usize,
        hq: usize,
        hkv: usize,
        q_pos0: usize,
        kv_stride: usize,
        scale: f32,
        causal: bool,
    ) -> Vec<u16> {
        attn_ref_f32_d(
            q, gate, k, v, nq, nkv, hq, hkv, q_pos0, kv_stride, 128, scale, causal,
        )
    }

    #[test]
    fn attn_emu_gqa16_gqa6_causal_gated_tails_and_batch_chain() {
        let mut emu = Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL);
        assert!(emu.supports_attn());

        let d = 128usize;
        let scale = 1.0f32 / (d as f32).sqrt();

        // 1. MiniCPM5 GQA=16 (q_pos0=0), GQA=16 chunked (q_pos0=1024), Nanbeige GQA=6, and non-aligned tail (37, 513).
        let cases = [
            // (nq, nkv, hq, hkv, q_pos0, kv_stride_tok, flags, seed)
            (16, 64, 32, 2, 0, 128, AttnFlags::CAUSAL, 0x1001),
            (
                8,
                1032,
                32,
                2,
                1024,
                1088,
                AttnFlags::CAUSAL | AttnFlags::GATED,
                0x1002,
            ),
            (12, 96, 24, 4, 0, 128, AttnFlags::CAUSAL, 0x1003),
            (12, 96, 24, 4, 0, 96, AttnFlags::NONE, 0x1004),
            (
                37,
                513,
                32,
                2,
                476,
                576,
                AttnFlags::CAUSAL | AttnFlags::OUT_HMX_TILES,
                0x1005,
            ),
            (
                37,
                513,
                24,
                4,
                0,
                513,
                AttnFlags::CAUSAL | AttnFlags::GATED | AttnFlags::OUT_HMX_TILES,
                0x1006,
            ),
        ];

        for &(nq, nkv, hq, hkv, q_pos0, kv_stride_tok, flags, mut seed) in &cases {
            let kv_stride = kv_stride_tok * d;
            let q_len = nq * hq * d;
            let kv_len = (hkv - 1) * kv_stride + nkv * d;
            let q_vals: Vec<u16> = (0..q_len)
                .map(|_| f32_to_half(rand_f(&mut seed, 0.5)))
                .collect();
            let g_vals: Vec<u16> = (0..q_len)
                .map(|_| f32_to_half(rand_f(&mut seed, 1.5)))
                .collect();
            let k_vals: Vec<u16> = (0..kv_len)
                .map(|_| f32_to_half(rand_f(&mut seed, 0.5)))
                .collect();
            let v_vals: Vec<u16> = (0..kv_len)
                .map(|_| f32_to_half(rand_f(&mut seed, 0.5)))
                .collect();

            let gated = flags.contains(AttnFlags::GATED);
            let out_tiles = flags.contains(AttnFlags::OUT_HMX_TILES);
            let t_out = if out_tiles { (nq + 31) & !31 } else { nq };

            let q_bytes = q_len * 2;
            let gate_off = ((q_bytes + 127) & !127) as u32;
            let q_slot_bytes = round_up(if gated {
                gate_off as usize + q_bytes
            } else {
                q_bytes
            });
            let kv_bytes = kv_len * 2;
            let v_off = ((kv_bytes + 127) & !127) as u32;
            let kv_slot_bytes = round_up(v_off as usize + kv_bytes);
            let o_slot_bytes = round_up(t_out * hq * d * 2);

            let qb = emu.alloc(0, q_slot_bytes).unwrap();
            let kvb = emu.alloc(0, kv_slot_bytes).unwrap();
            let ob = emu.alloc(0, o_slot_bytes).unwrap();

            write_u16(&qb, 0, &q_vals);
            if gated {
                write_u16(&qb, gate_off as usize, &g_vals);
            }
            write_u16(&kvb, 0, &k_vals);
            write_u16(&kvb, v_off as usize, &v_vals);
            // Pre-fill O with garbage to prove padding rows get zeroed in OUT_HMX_TILES mode.
            unsafe { std::ptr::write_bytes(ob.ptr, 0xaa, o_slot_bytes) };

            let params = AttnParams {
                q_slot: qb.slot,
                q_off: 0,
                kv_slot: kvb.slot,
                k_off: 0,
                v_off,
                o_slot: ob.slot,
                o_off: 0,
                gate_off: if gated { gate_off } else { ATTN_GATE_NONE },
                nq: nq as u32,
                nkv: nkv as u32,
                hq: hq as u32,
                hkv: hkv as u32,
                q_pos0: q_pos0 as u32,
                kv_head_stride_elems: kv_stride as u32,
                scale_f32_bits: scale.to_bits(),
                flags,
                head_dim: d as u32,
            };
            emu.attn(0, &params).unwrap();

            let ref_o = attn_ref_f32(
                &q_vals,
                if gated { Some(&g_vals) } else { None },
                &k_vals,
                &v_vals,
                nq,
                nkv,
                hq,
                hkv,
                q_pos0,
                kv_stride,
                scale,
                flags.contains(AttnFlags::CAUSAL),
            );

            if !out_tiles {
                let got = read_u16(&ob, 0, nq * hq * d);
                assert_eq!(got, ref_o, "row-major attn mismatch for nq={nq} nkv={nkv}");
            } else {
                let got_tiles = read_u16(&ob, 0, t_out * hq * d);
                let nkt = hq * (d / 32);
                for t in 0..t_out {
                    for h in 0..hq {
                        for dim in 0..d {
                            let rt = t / 32;
                            let kt = h * (d / 32) + dim / 32;
                            let got =
                                got_tiles[(rt * nkt + kt) * TILE_ELMS + tile_idx(t % 32, dim % 32)];
                            let exp = if t < nq {
                                ref_o[(t * hq + h) * d + dim]
                            } else {
                                0u16
                            };
                            assert_eq!(got, exp, "tiled attn mismatch at t={t} h={h} dim={dim}");
                        }
                    }
                }
            }
            emu.free_last(ob).unwrap();
            emu.free_last(kvb).unwrap();
            emu.free_last(qb).unwrap();
        }

        // 2. BatchOp::Attn(OUT_HMX_TILES) -> BatchOp::Gemm(out_proj) in a single OXN_OP_BATCH!
        let (nq, nkv, hq, hkv, o_proj) = (37usize, 64usize, 4usize, 2usize, 64usize);
        let t_pad = (nq + 31) & !31;
        let k_out = hq * d;
        let mut s = 0x5151_u32;
        let q_vals: Vec<u16> = (0..nq * k_out)
            .map(|_| f32_to_half(rand_f(&mut s, 0.5)))
            .collect();
        let k_vals: Vec<u16> = (0..hkv * nkv * d)
            .map(|_| f32_to_half(rand_f(&mut s, 0.5)))
            .collect();
        let v_vals: Vec<u16> = (0..hkv * nkv * d)
            .map(|_| f32_to_half(rand_f(&mut s, 0.5)))
            .collect();
        let w_rm: Vec<u16> = (0..o_proj * k_out)
            .map(|_| f32_to_half(rand_f(&mut s, 0.2)))
            .collect();
        let w_tiles = pack_w(&w_rm, o_proj, k_out);

        let qb = emu.alloc(0, round_up(q_vals.len() * 2)).unwrap();
        let kv_voff = ((k_vals.len() * 2 + 127) & !127) as u32;
        let kvb = emu
            .alloc(0, round_up(kv_voff as usize + v_vals.len() * 2))
            .unwrap();
        let ob = emu.alloc(0, round_up(t_pad * k_out * 2)).unwrap();
        let wb = emu.alloc(0, round_up(w_tiles.len() * 2)).unwrap();
        let yb_batch = emu.alloc(0, round_up(t_pad * o_proj * 2)).unwrap();
        let yb_solo = emu.alloc(0, round_up(t_pad * o_proj * 2)).unwrap();
        let cb = emu.alloc(0, ALIGN).unwrap();

        write_u16(&qb, 0, &q_vals);
        write_u16(&kvb, 0, &k_vals);
        write_u16(&kvb, kv_voff as usize, &v_vals);
        write_u16(&wb, 0, &w_tiles);

        let attn_p = AttnParams {
            q_slot: qb.slot,
            q_off: 0,
            kv_slot: kvb.slot,
            k_off: 0,
            v_off: kv_voff,
            o_slot: ob.slot,
            o_off: 0,
            gate_off: ATTN_GATE_NONE,
            nq: nq as u32,
            nkv: nkv as u32,
            hq: hq as u32,
            hkv: hkv as u32,
            q_pos0: 0,
            kv_head_stride_elems: (nkv * d) as u32,
            scale_f32_bits: scale.to_bits(),
            flags: AttnFlags::CAUSAL | AttnFlags::OUT_HMX_TILES,
            head_dim: d as u32,
        };
        let gemm_batch = GemmArgs {
            x_slot: ob.slot,
            x_off: 0,
            w_slot: wb.slot,
            w_off: 0,
            y_slot: yb_batch.slot,
            y_off: 0,
            t: t_pad as u32,
            k: k_out as u32,
            o: o_proj as u32,
            flags: 0,
            r: 0,
            c: 0,
        };
        let cmds: [BatchCmd; 2] = [
            BatchOp::Attn(attn_p).into(),
            BatchOp::Gemm(gemm_batch).into(),
        ];
        unsafe {
            std::ptr::copy_nonoverlapping(
                cmds.as_ptr() as *const u8,
                cb.ptr,
                std::mem::size_of_val(&cmds),
            );
        }
        emu.batch(
            0,
            &BatchArgs {
                cmd_slot: cb.slot,
                cmd_off: 0,
                count: 2,
                flags: 0,
            },
        )
        .unwrap();

        // Compare against standalone attn -> gemm
        emu.attn(0, &attn_p).unwrap();
        emu.gemm(
            0,
            &GemmArgs {
                y_slot: yb_solo.slot,
                ..gemm_batch
            },
        )
        .unwrap();
        assert_eq!(
            read_u16(&yb_batch, 0, t_pad * o_proj),
            read_u16(&yb_solo, 0, t_pad * o_proj),
            "BatchOp::Attn -> BatchOp::Gemm mismatch"
        );
    }

    #[test]
    fn attn_emu_invalid_args_rejected() {
        let mut emu = Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL);
        let buf = emu.alloc(0, 1 << 20).unwrap();
        let valid = AttnParams {
            q_slot: buf.slot,
            q_off: 0,
            kv_slot: buf.slot,
            k_off: 64 << 10,
            v_off: 128 << 10,
            o_slot: buf.slot,
            o_off: 256 << 10,
            gate_off: ATTN_GATE_NONE,
            nq: 16,
            nkv: 64,
            hq: 8,
            hkv: 2,
            q_pos0: 0,
            kv_head_stride_elems: 64 * 128,
            scale_f32_bits: (1.0f32 / 128.0f32.sqrt()).to_bits(),
            flags: AttnFlags::CAUSAL,
            head_dim: 128,
        };
        assert!(emu.attn(0, &valid).is_ok());

        // Bad head_dim
        assert!(emu
            .attn(
                0,
                &AttnParams {
                    head_dim: 64,
                    ..valid
                }
            )
            .is_err());
        // Zero dims / bad GQA ratio
        assert!(emu.attn(0, &AttnParams { nq: 0, ..valid }).is_err());
        assert!(emu.attn(0, &AttnParams { nkv: 0, ..valid }).is_err());
        assert!(emu
            .attn(
                0,
                &AttnParams {
                    hq: 7,
                    hkv: 2,
                    ..valid
                }
            )
            .is_err());
        // Causal q_pos0 + nq > nkv
        assert!(emu
            .attn(
                0,
                &AttnParams {
                    q_pos0: 49,
                    ..valid
                }
            )
            .is_err());
        // Invalid Q8 stride (too small or unaligned) & unknown flag rejected;
        // Wave 10A caps (without CAP_ATTN_V2) reject KV_Q8 and head_dim=256.
        assert!(emu
            .attn(
                0,
                &AttnParams {
                    flags: AttnFlags::KV_Q8,
                    kv_head_stride_elems: 64 * 136 - 128,
                    ..valid
                }
            )
            .is_err());
        assert!(emu
            .attn(
                0,
                &AttnParams {
                    flags: AttnFlags::KV_Q8,
                    kv_head_stride_elems: 64 * 136 + 64,
                    ..valid
                }
            )
            .is_err());
        assert!(emu
            .attn(
                0,
                &AttnParams {
                    flags: AttnFlags::from_bits(0x80),
                    ..valid
                }
            )
            .is_err());
        {
            let mut w10a = Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL & !CAP_ATTN_V2);
            assert!(w10a.supports_attn());
            assert!(!w10a.supports_attn_v2());
            let b10a = w10a.alloc(0, 1 << 20).unwrap();
            let base10a = AttnParams {
                q_slot: b10a.slot,
                kv_slot: b10a.slot,
                o_slot: b10a.slot,
                ..valid
            };
            assert!(w10a.attn(0, &base10a).is_ok());
            assert!(w10a
                .attn(
                    0,
                    &AttnParams {
                        flags: AttnFlags::CAUSAL | AttnFlags::KV_Q8,
                        kv_head_stride_elems: crate::attn_kv_q8_head_stride_bytes(64, 128),
                        ..base10a
                    }
                )
                .is_err());
            assert!(w10a
                .attn(
                    0,
                    &AttnParams {
                        head_dim: 256,
                        kv_head_stride_elems: 64 * 256,
                        ..base10a
                    }
                )
                .is_err());
        }
        // Non-finite scale
        assert!(emu
            .attn(
                0,
                &AttnParams {
                    scale_f32_bits: f32::NAN.to_bits(),
                    ..valid
                }
            )
            .is_err());
        // Unaligned offset & bad kv_stride
        assert!(emu.attn(0, &AttnParams { q_off: 64, ..valid }).is_err());
        assert!(emu
            .attn(
                0,
                &AttnParams {
                    kv_head_stride_elems: 64 * 128 - 64,
                    ..valid
                }
            )
            .is_err());
        assert!(emu
            .attn(
                0,
                &AttnParams {
                    kv_head_stride_elems: 64 * 128 + 32,
                    ..valid
                }
            )
            .is_err());
        // Output overlaps Q or K
        assert!(emu.attn(0, &AttnParams { o_off: 0, ..valid }).is_err());
        assert!(emu
            .attn(
                0,
                &AttnParams {
                    o_off: 64 << 10,
                    ..valid
                }
            )
            .is_err());
        // Gated with unaligned / out-of-bounds gate_off
        assert!(emu
            .attn(
                0,
                &AttnParams {
                    flags: AttnFlags::CAUSAL | AttnFlags::GATED,
                    gate_off: ATTN_GATE_NONE,
                    ..valid
                }
            )
            .is_err());
        // Tiny VTCM rejected
        let mut tiny = Emu::with_moe_caps(4096, 1, crate::CAPS_ALL);
        let tbuf = tiny.alloc(0, 1 << 20).unwrap();
        assert!(tiny
            .attn(
                0,
                &AttnParams {
                    q_slot: tbuf.slot,
                    kv_slot: tbuf.slot,
                    o_slot: tbuf.slot,
                    ..valid
                }
            )
            .is_err());
        // Legacy backend without CAP_ATTN rejected
        let mut legacy = Emu::with_moe_caps(8 << 20, 1, CAP_BATCH);
        assert!(!legacy.supports_attn());
        let lbuf = legacy.alloc(0, 1 << 20).unwrap();
        assert!(legacy
            .attn(
                0,
                &AttnParams {
                    q_slot: lbuf.slot,
                    kv_slot: lbuf.slot,
                    o_slot: lbuf.slot,
                    ..valid
                }
            )
            .is_err());
    }

    #[test]
    fn attn_emu_wave10b_kv_q8_and_d256() {
        let mut emu = Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL);
        assert!(emu.supports_attn());
        assert!(emu.supports_attn_v2());

        let quantize_q8_0 = |src_f16: &[u16], d: usize| -> (Vec<u8>, Vec<u16>) {
            let nrows = src_f16.len() / d;
            let nb = d / 32;
            let row_b = nb * 34;
            let mut q8 = vec![0u8; nrows * row_b];
            let mut deq_f16 = vec![0u16; src_f16.len()];
            for r in 0..nrows {
                for bi in 0..nb {
                    let mut amax = 0.0f32;
                    let mut vals = [0.0f32; 32];
                    for j in 0..32 {
                        let v = half_to_f32(src_f16[r * d + bi * 32 + j]);
                        vals[j] = v;
                        amax = amax.max(v.abs());
                    }
                    let dh = f32_to_half(amax / 127.0);
                    let df = half_to_f32(dh);
                    let inv = if df > 0.0 { 1.0 / df } else { 0.0 };
                    let off = r * row_b + bi * 34;
                    q8[off..off + 2].copy_from_slice(&dh.to_le_bytes());
                    for j in 0..32 {
                        let q = (vals[j] * inv).round().clamp(-127.0, 127.0) as i8;
                        q8[off + 2 + j] = q as u8;
                        deq_f16[r * d + bi * 32 + j] = f32_to_half((q as f32) * df);
                    }
                }
            }
            (q8, deq_f16)
        };

        // Test D=128 KV_Q8 (MiniCPM5 GQA=16 gated + HMX tiles) and D=256 F16 & KV_Q8 (Qwen4 QSA GQA=8)
        let cases: [(usize, usize, usize, usize, usize, usize, AttnFlags); 4] = [
            (
                128,
                19,
                67,
                32,
                2,
                48,
                AttnFlags::CAUSAL | AttnFlags::GATED | AttnFlags::KV_Q8 | AttnFlags::OUT_HMX_TILES,
            ),
            (256, 16, 48, 16, 2, 32, AttnFlags::CAUSAL),
            (
                256,
                23,
                55,
                16,
                2,
                32,
                AttnFlags::CAUSAL | AttnFlags::KV_Q8 | AttnFlags::OUT_HMX_TILES,
            ),
            (256, 8, 32, 16, 2, 0, AttnFlags::GATED | AttnFlags::KV_Q8),
        ];

        for (ci, &(d, nq, nkv, hq, hkv, q_pos0, flags)) in cases.iter().enumerate() {
            let mut seed = 0x10b0_0001u32 + ci as u32 * 997;
            let mut rf = || {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 8) as f32 / 16_777_216.0 - 0.5) * 1.4
            };
            let gated = flags.contains(AttnFlags::GATED);
            let kv_q8 = flags.contains(AttnFlags::KV_Q8);
            let out_tiles = flags.contains(AttnFlags::OUT_HMX_TILES);
            let causal = flags.contains(AttnFlags::CAUSAL);
            let scale = 1.0f32 / (d as f32).sqrt();

            let q_vals: Vec<u16> = (0..nq * hq * d).map(|_| f32_to_half(rf())).collect();
            let g_vals: Vec<u16> = if gated {
                (0..nq * hq * d).map(|_| f32_to_half(rf() * 2.0)).collect()
            } else {
                Vec::new()
            };
            let k_f16: Vec<u16> = (0..hkv * nkv * d).map(|_| f32_to_half(rf())).collect();
            let v_f16: Vec<u16> = (0..hkv * nkv * d).map(|_| f32_to_half(rf())).collect();

            let q_bytes = q_vals.len() * 2;
            let gate_off = ((q_bytes + 127) & !127) as u32;
            let qb = emu
                .alloc(
                    0,
                    (if gated {
                        gate_off as usize + q_bytes
                    } else {
                        q_bytes
                    })
                    .div_ceil(4096)
                        * 4096,
                )
                .unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(q_vals.as_ptr() as *const u8, qb.ptr, q_bytes);
                if gated {
                    std::ptr::copy_nonoverlapping(
                        g_vals.as_ptr() as *const u8,
                        qb.ptr.add(gate_off as usize),
                        q_bytes,
                    );
                }
            }

            let (kv_head_stride, kvb, v_off, k_ref, v_ref) = if kv_q8 {
                let row_b = crate::attn_kv_q8_row_bytes(d as u32) as usize;
                let stride_b = crate::attn_kv_q8_head_stride_bytes(nkv as u32, d as u32) as usize;
                let tot_b = (hkv - 1) * stride_b + nkv * row_b;
                let v_off = ((tot_b + 127) & !127) as u32;
                let kvb = emu
                    .alloc(0, (v_off as usize + tot_b).div_ceil(4096) * 4096)
                    .unwrap();
                let mut k_deq_all = vec![0u16; hkv * nkv * d];
                let mut v_deq_all = vec![0u16; hkv * nkv * d];
                for hi in 0..hkv {
                    let (kq, kd) = quantize_q8_0(&k_f16[hi * nkv * d..(hi + 1) * nkv * d], d);
                    let (vq, vd) = quantize_q8_0(&v_f16[hi * nkv * d..(hi + 1) * nkv * d], d);
                    k_deq_all[hi * nkv * d..(hi + 1) * nkv * d].copy_from_slice(&kd);
                    v_deq_all[hi * nkv * d..(hi + 1) * nkv * d].copy_from_slice(&vd);
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            kq.as_ptr(),
                            kvb.ptr.add(hi * stride_b),
                            kq.len(),
                        );
                        std::ptr::copy_nonoverlapping(
                            vq.as_ptr(),
                            kvb.ptr.add(v_off as usize + hi * stride_b),
                            vq.len(),
                        );
                    }
                }
                (stride_b as u32, kvb, v_off, k_deq_all, v_deq_all)
            } else {
                let stride_e = ((nkv * d) + 63) & !63;
                let tot_b = ((hkv - 1) * stride_e + nkv * d) * 2;
                let v_off = ((tot_b + 127) & !127) as u32;
                let kvb = emu
                    .alloc(0, (v_off as usize + tot_b).div_ceil(4096) * 4096)
                    .unwrap();
                for hi in 0..hkv {
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            k_f16[hi * nkv * d..].as_ptr() as *const u8,
                            kvb.ptr.add(hi * stride_e * 2),
                            nkv * d * 2,
                        );
                        std::ptr::copy_nonoverlapping(
                            v_f16[hi * nkv * d..].as_ptr() as *const u8,
                            kvb.ptr.add(v_off as usize + hi * stride_e * 2),
                            nkv * d * 2,
                        );
                    }
                }
                (stride_e as u32, kvb, v_off, k_f16, v_f16)
            };

            let t_out = if out_tiles { (nq + 31) & !31 } else { nq };
            let ob = emu
                .alloc(0, (t_out * hq * d * 2).div_ceil(4096) * 4096)
                .unwrap();

            let params = AttnParams {
                q_slot: qb.slot,
                q_off: 0,
                kv_slot: kvb.slot,
                k_off: 0,
                v_off,
                o_slot: ob.slot,
                o_off: 0,
                gate_off: if gated { gate_off } else { ATTN_GATE_NONE },
                nq: nq as u32,
                nkv: nkv as u32,
                hq: hq as u32,
                hkv: hkv as u32,
                q_pos0: q_pos0 as u32,
                kv_head_stride_elems: kv_head_stride,
                scale_f32_bits: scale.to_bits(),
                flags,
                head_dim: d as u32,
            };
            emu.attn(0, &params).unwrap();

            // Verify bit-exact match against FP32 reference on the dequantized KV!
            let ref_o = attn_ref_f32_d(
                &q_vals,
                if gated { Some(&g_vals) } else { None },
                &k_ref,
                &v_ref,
                nq,
                nkv,
                hq,
                hkv,
                q_pos0,
                nkv * d,
                d,
                scale,
                causal,
            );
            let mut got = vec![0u16; t_out * hq * d];
            unsafe {
                std::ptr::copy_nonoverlapping(ob.ptr, got.as_mut_ptr() as *mut u8, got.len() * 2);
            }
            if !out_tiles {
                assert_eq!(got, ref_o, "wave10b emu row-major mismatch case {ci}");
            } else {
                let nkt = hq * (d / 32);
                for t in 0..t_out {
                    for h in 0..hq {
                        for dim in 0..d {
                            let rt = t / 32;
                            let kt = h * (d / 32) + dim / 32;
                            let v = got[(rt * nkt + kt) * TILE_ELMS + tile_idx(t % 32, dim % 32)];
                            let exp = if t < nq {
                                ref_o[(t * hq + h) * d + dim]
                            } else {
                                0u16
                            };
                            assert_eq!(
                                v, exp,
                                "wave10b emu tiled mismatch case {ci} t={t} h={h} dim={dim}"
                            );
                        }
                    }
                }
            }
            emu.free_last(ob).unwrap();
            emu.free_last(kvb).unwrap();
            emu.free_last(qb).unwrap();
        }
    }

    #[test]
    fn grouped_qwen4_direct_and_fit_match_on_exact_grids() {
        use crate::{moe_matrix_bytes, wfmt, MOE_KIND_W4A8_GROUPED as KIND};
        let (k, ff) = (2048usize, 512usize);
        let gate = moe_matrix_bytes(KIND, ff as u32, k as u32);
        let down = moe_matrix_bytes(KIND, k as u32, ff as u32);
        let mut emu = Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL);
        let xb = emu.alloc(0, 32 * k * 2).unwrap();
        let yb = emu.alloc(0, 32 * k * 2).unwrap();
        let wb = emu.alloc(0, 2 * gate + down).unwrap();
        let db = emu.alloc(0, 4096).unwrap();
        // SAFETY: the sole descriptor fits in the fresh 4 KiB buffer.
        unsafe { db.ptr.cast::<MoeDesc>().write(MoeDesc::new(0, 0, 0, 1)) };
        let mut seed = 0x51c8;
        let input: Vec<_> = (0..32 * k)
            .map(|_| f32_to_half(rand_f(&mut seed, 1.)))
            .collect();
        write_u16(&xb, 0, &input);
        let args = MoeFfnArgs {
            x_slot: xb.slot,
            w_slot: wb.slot,
            y_slot: yb.slot,
            d_slot: db.slot,
            k: k as u32,
            ff: ff as u32,
            experts: 1,
            gate_kind: KIND,
            down_kind: KIND,
            ..Default::default()
        };
        let mut reference = None;
        for pack in [
            wfmt::pack_moe_grouped_from_q45k_8x8,
            wfmt::pack_moe_grouped_direct,
        ] {
            // SAFETY: one complete expert. No command is in flight during packing.
            let packed = unsafe { std::slice::from_raw_parts_mut(wb.ptr, 2 * gate + down) };
            for (i, dst) in [0..gate, gate..2 * gate, 2 * gate..2 * gate + down]
                .into_iter()
                .enumerate()
            {
                let q5 = i == 2;
                let block = if q5 { 1408 } else { 1152 };
                let mut src = vec![0; k * ff / 2048 * block];
                for (n, b) in src.chunks_exact_mut(block).enumerate() {
                    for d in b[..16].as_chunks_mut::<2>().0 {
                        *d = f32_to_half(0.001).to_le_bytes();
                    }
                    for sc in b[32..128].as_chunks_mut::<12>().0 {
                        sc[..4].fill(1);
                        sc[8..].fill(1);
                    }
                    // Each half-group visits all 16 levels. Q5 uses even codes
                    // from 0 to 30, with the fifth bit in a separate plane.
                    for pos in 0..256 {
                        let x = ((n + pos / 64 * 8 + pos % 8 + i) % 16) as u8;
                        let q = if q5 { 2 * x } else { x };
                        if q5 && q >= 16 {
                            b[128 + pos] = 255;
                        }
                        for pair in 0..4 {
                            b[block - 1024 + pair * 256 + pos] = (q & 15) * 17;
                        }
                    }
                }
                let (o, k) = if q5 { (k, ff) } else { (ff, k) };
                pack(&mut packed[dst], &src, o, k, q5);
            }
            emu.moe_ffn(0, &args).unwrap();
            let result = read_u16(&yb, 0, 32 * k);
            assert!(result.iter().any(|&x| half_to_f32(x).abs() > 0.));
            assert!(result.iter().all(|&x| half_to_f32(x).is_finite()));
            assert!(reference.get_or_insert_with(|| result.clone()) == &result);
        }
    }

    #[test]
    #[expect(clippy::needless_range_loop)]
    fn v0516_wave12_w4a8_moe_parity_and_caps() {
        use crate::wfmt::{deq_moe_w4a8_matrix_f32, pack_moe_w4a8_from_f32};
        use crate::{moe_matrix_bytes, moe_strip32_bytes, CAPS_ALL};

        // 1. Capability gating: without CAP_W4A8_MOE, MOE_KIND_W4A8 must be refused.
        let mut emu_old = Emu::with_moe_caps(8 << 20, 1, MOE_CAP_FFN | MOE_CAP_GATHER_ROWS);
        assert!(!emu_old.supports_moe_ffn_w4a8());
        let x0 = emu_old.alloc(0, 64 << 10).unwrap();
        let w0 = emu_old.alloc(0, 1 << 20).unwrap();
        let y0 = emu_old.alloc(0, 64 << 10).unwrap();
        let d0 = emu_old.alloc(0, 4096).unwrap();
        unsafe {
            *(d0.ptr as *mut MoeDesc) = MoeDesc::new(0, 0, 0, 1);
        }
        let err = emu_old
            .moe_ffn(
                0,
                &MoeFfnArgs {
                    x_slot: x0.slot,
                    w_slot: w0.slot,
                    y_slot: y0.slot,
                    d_slot: d0.slot,
                    k: 128,
                    ff: 128,
                    experts: 1,
                    gate_kind: MOE_KIND_W4A8,
                    down_kind: MOE_KIND_W4A8,
                    flags: 0,
                    ..Default::default()
                },
            )
            .unwrap_err();
        assert!(err.contains("MOE_KIND_W4A8"), "unexpected err: {err}");

        // 2. Strip byte density: 512 B/tile + 256 B metadata (1.89x-2.24x smaller than W8!).
        assert_eq!(moe_strip32_bytes(MOE_KIND_W4A8, 2560), 80 * 512 + 256);
        assert_eq!(moe_strip32_bytes(MOE_KIND_W4A8, 640), 20 * 512 + 256);
        assert_eq!(moe_strip32_bytes(MOE_KIND_W4A8, 2048), 64 * 512 + 256);
        assert_eq!(moe_strip32_bytes(MOE_KIND_W4A8, 512), 16 * 512 + 256);

        // 3. Full parity + cosine similarity on MiniCPM5-like (K=2560, FF=640 — non-256-aligned FF!)
        //    and Qwen4-like (K=256, FF=128) shapes with BOTH tiled and MOE_F_GATHER_ROWS + PER_EXPERT_WSLOT.
        let mut emu = Emu::with_moe_caps(8 << 20, 1, CAPS_ALL);
        assert!(emu.supports_moe_ffn_w4a8());

        let mut seed = 0x5160_1234u32;
        let mut next_f = || -> f32 {
            // Sum 3 uniform variables for realistic bell-shaped LLM distribution
            let mut s = 0f32;
            for _ in 0..3 {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                let u = (seed >> 8) as f32 * (1.0 / 16_777_216.0);
                s += 2.0 * u - 1.0;
            }
            s * 0.25
        };

        for &(k, ff, gather, gate_only) in &[
            (2560usize, 640usize, false, false),
            (2560usize, 640usize, true, false),
            (256usize, 128usize, false, true),
            (256usize, 128usize, true, false),
        ] {
            let r_tiles = 1usize; // 32 rows (also tests odd R -> R64=1 padding!)
            let t_rows = r_tiles * 32;
            let x_f32: Vec<f32> = (0..t_rows * k).map(|_| next_f()).collect();
            let wg_f32: Vec<f32> = (0..ff * k).map(|_| next_f()).collect();
            let wu_f32: Vec<f32> = (0..ff * k).map(|_| next_f()).collect();
            let wd_f32: Vec<f32> = (0..k * ff).map(|_| next_f()).collect();

            let gb = moe_matrix_bytes(MOE_KIND_W4A8, ff as u32, k as u32);
            let db = moe_matrix_bytes(MOE_KIND_W4A8, k as u32, ff as u32);
            let mut wg_p = vec![0u8; gb];
            let mut wu_p = vec![0u8; gb];
            let mut wd_p = vec![0u8; db];
            pack_moe_w4a8_from_f32(&mut wg_p, &wg_f32, ff, k);
            pack_moe_w4a8_from_f32(&mut wu_p, &wu_f32, ff, k);
            pack_moe_w4a8_from_f32(&mut wd_p, &wd_f32, k, ff);

            // Verify dequant roundtrip cosine > 0.99 on packed weights
            let wg_deq = deq_moe_w4a8_matrix_f32(&wg_p, ff, k);
            let (mut dot_w, mut nw0, mut nw1) = (0f64, 0f64, 0f64);
            for (&a, &b) in wg_f32.iter().zip(&wg_deq) {
                dot_w += a as f64 * b as f64;
                nw0 += (a as f64).powi(2);
                nw1 += (b as f64).powi(2);
            }
            let cos_w = dot_w / (nw0.sqrt() * nw1.sqrt());
            assert!(cos_w > 0.99, "weight pack cos too low: {cos_w:.6}");

            let xb = emu
                .alloc(0, (t_rows * k * 2).div_ceil(4096) * 4096)
                .unwrap();
            let wb = emu.alloc(0, (2 * gb + db).div_ceil(4096) * 4096).unwrap();
            let out_cols = if gate_only { ff } else { k };
            let yb = emu
                .alloc(0, (t_rows * out_cols * 2).div_ceil(4096) * 4096)
                .unwrap();
            let dbuf = emu.alloc(0, 4096).unwrap();

            unsafe {
                std::ptr::copy_nonoverlapping(wg_p.as_ptr(), wb.ptr, gb);
                if !gate_only {
                    std::ptr::copy_nonoverlapping(wu_p.as_ptr(), wb.ptr.add(gb), gb);
                    std::ptr::copy_nonoverlapping(wd_p.as_ptr(), wb.ptr.add(2 * gb), db);
                }
                if gather {
                    let x_u16 = std::slice::from_raw_parts_mut(xb.ptr as *mut u16, t_rows * k);
                    for (i, &v) in x_f32.iter().enumerate() {
                        x_u16[i] = f32_to_half(v);
                    }
                    // Reverse token order + 2 MOE_GATHER_PAD rows
                    let idx_off = 64usize;
                    let idx_u16 =
                        std::slice::from_raw_parts_mut(dbuf.ptr.add(idx_off) as *mut u16, t_rows);
                    for r in 0..t_rows {
                        idx_u16[r] = if r >= t_rows - 2 {
                            MOE_GATHER_PAD
                        } else {
                            (t_rows - 1 - r) as u16
                        };
                    }
                    *(dbuf.ptr as *mut MoeDesc) =
                        MoeDesc::with_wslot(idx_off as u32, wb.slot, 0, 0, r_tiles as u32);
                } else {
                    let nkt = k / 32;
                    let x_u16 = std::slice::from_raw_parts_mut(xb.ptr as *mut u16, t_rows * k);
                    for m in 0..t_rows {
                        for kk in 0..k {
                            let tile = (m / 32) * nkt + kk / 32;
                            x_u16[tile * TILE_ELMS + tile_idx(m, kk)] =
                                f32_to_half(x_f32[m * k + kk]);
                        }
                    }
                    *(dbuf.ptr as *mut MoeDesc) =
                        MoeDesc::with_wslot(0, wb.slot, 0, 0, r_tiles as u32);
                }
            }

            let mut flags = MOE_F_PER_EXPERT_WSLOT;
            if gather {
                flags |= MOE_F_GATHER_ROWS;
            }
            if gate_only {
                flags |= MOE_F_GATE_ONLY;
            }

            let args = MoeFfnArgs {
                x_slot: xb.slot,
                w_slot: wb.slot,
                y_slot: yb.slot,
                d_slot: dbuf.slot,
                k: k as u32,
                ff: ff as u32,
                experts: 1,
                gate_kind: MOE_KIND_W4A8,
                down_kind: MOE_KIND_W4A8,
                flags,
                ..Default::default()
            };
            emu.moe_ffn(0, &args).unwrap();
            let row_major = read_u16(&yb, 0, t_rows * out_cols);
            let col = emu.moe_ffn(
                0,
                &MoeFfnArgs {
                    flags: flags | crate::MOE_F_YCOL,
                    ..args
                },
            );
            if gate_only {
                assert!(col.is_err());
            } else {
                col.unwrap();
                assert_ycol(
                    &row_major,
                    &read_u16(&yb, 0, t_rows * out_cols),
                    r_tiles,
                    k / 32,
                );
                emu.moe_ffn(0, &args).unwrap();
            }

            // Compute pure FP32 reference and check cosine similarity
            let nkt_out = out_cols / 32;
            let y_u16 =
                unsafe { std::slice::from_raw_parts(yb.ptr as *const u16, t_rows * out_cols) };
            let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
            for r in 0..t_rows {
                let src_row = if gather {
                    if r >= t_rows - 2 {
                        None
                    } else {
                        Some(t_rows - 1 - r)
                    }
                } else {
                    Some(r)
                };
                if let Some(sr) = src_row {
                    let xr = &x_f32[sr * k..(sr + 1) * k];
                    let ref_row: Vec<f32> = if gate_only {
                        (0..ff)
                            .map(|fi| {
                                xr.iter()
                                    .zip(&wg_f32[fi * k..(fi + 1) * k])
                                    .map(|(&a, &b)| a * b)
                                    .sum()
                            })
                            .collect()
                    } else {
                        let mid: Vec<f32> = (0..ff)
                            .map(|fi| {
                                let g: f32 = xr
                                    .iter()
                                    .zip(&wg_f32[fi * k..(fi + 1) * k])
                                    .map(|(&a, &b)| a * b)
                                    .sum();
                                let u: f32 = xr
                                    .iter()
                                    .zip(&wu_f32[fi * k..(fi + 1) * k])
                                    .map(|(&a, &b)| a * b)
                                    .sum();
                                (g / (1.0f32 + (-g).exp())) * u
                            })
                            .collect();
                        (0..k)
                            .map(|kk| {
                                mid.iter()
                                    .zip(&wd_f32[kk * ff..(kk + 1) * ff])
                                    .map(|(&a, &b)| a * b)
                                    .sum()
                            })
                            .collect()
                    };
                    for c in 0..out_cols {
                        let tile = (r / 32) * nkt_out + c / 32;
                        let got = half_to_f32(y_u16[tile * TILE_ELMS + tile_idx(r, c)]);
                        let exp = ref_row[c];
                        dot += got as f64 * exp as f64;
                        na += (got as f64).powi(2);
                        nb += (exp as f64).powi(2);
                    }
                } else {
                    for c in 0..out_cols {
                        let tile = (r / 32) * nkt_out + c / 32;
                        let got = half_to_f32(y_u16[tile * TILE_ELMS + tile_idx(r, c)]);
                        assert_eq!(got, 0.0, "MOE_GATHER_PAD row must be exact 0.0");
                    }
                }
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            let min_cos = if gate_only { 0.99 } else { 0.98 };
            assert!(
                cos > min_cos,
                "W4A8 MoE FP32 cosine too low for ({k}x{ff}, gather={gather}, gate_only={gate_only}): {cos:.6}"
            );

            emu.free_last(dbuf).unwrap();
            emu.free_last(yb).unwrap();
            emu.free_last(wb).unwrap();
            emu.free_last(xb).unwrap();
        }
    }

    fn write_f32(buf: &Buf, byte_off: usize, vals: &[f32]) {
        for (i, v) in vals.iter().enumerate() {
            let b = v.to_le_bytes();
            unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), buf.ptr.add(byte_off + 4 * i), 4) };
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dsa_ref_f64(
        q: &[u16],
        k: &[u16],
        v: &[u16],
        ik: &[u16],
        iq: &[u16],
        proj: &[f32],
        nq: usize,
        nkv: usize,
        q_pos0: usize,
    ) -> Vec<f64> {
        let hq = DSA_HQ as usize;
        let dim = DSA_D as usize;
        let ih = DSA_IH as usize;
        let d_idx = DSA_D_IDX as usize;
        let top_k = DSA_TOPK as usize;
        let scale = 1.0f64 / (dim as f64).sqrt();
        let idx_scale = 1.0f64 / ((ih * d_idx) as f64).sqrt();
        let mut out = vec![0.0f64; nq * hq * dim];
        for t in 0..nq {
            let n_keys = (q_pos0 + t + 1).min(nkv);
            let mut sel = vec![false; nkv];
            if n_keys <= top_k {
                sel[..n_keys].fill(true);
            } else {
                let mut cands = Vec::with_capacity(n_keys);
                for i in 0..n_keys {
                    let mut sc = 0.0f64;
                    for h in 0..ih {
                        let mut dot = 0.0f64;
                        for d in 0..d_idx {
                            dot += half_to_f32(iq[(t * ih + h) * d_idx + d]) as f64
                                * half_to_f32(ik[i * d_idx + d]) as f64;
                        }
                        if dot > 0.0 {
                            sc += dot * proj[t * ih + h] as f64 * idx_scale;
                        }
                    }
                    if sc == 0.0 {
                        sc = 0.0;
                    }
                    cands.push((sc, i));
                }
                cands.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                for &(_, idx) in &cands[..top_k] {
                    sel[idx] = true;
                }
            }
            for h in 0..hq {
                let mut mx = f64::NEG_INFINITY;
                let mut scores = vec![0.0f64; n_keys];
                for (i, s_slot) in scores.iter_mut().enumerate() {
                    if !sel[i] {
                        continue;
                    }
                    let mut dot = 0.0f64;
                    for d in 0..dim {
                        dot += half_to_f32(q[(t * hq + h) * dim + d]) as f64
                            * half_to_f32(k[i * dim + d]) as f64;
                    }
                    let s = dot * scale;
                    *s_slot = s;
                    if s > mx {
                        mx = s;
                    }
                }
                let mut lsum = 0.0f64;
                let o_base = (t * hq + h) * dim;
                for (i, &s) in scores.iter().enumerate() {
                    if !sel[i] {
                        continue;
                    }
                    let w = (s - mx).exp();
                    lsum += w;
                    for d in 0..dim {
                        out[o_base + d] += w * half_to_f32(v[i * dim + d]) as f64;
                    }
                }
                for d in 0..dim {
                    out[o_base + d] /= lsum;
                }
            }
        }
        out
    }

    #[test]
    fn dsa_emu_shapes_ties_negative_proj_and_batch() {
        let mut emu = Emu::with_moe_caps(8 << 20, 1, CAP_DSA | CAP_BATCH | crate::CAP_FULL_PASS);
        assert!(emu.supports_dsa());
        assert!(!emu.supports_dsa_stream());
        assert!(emu.supports_dsa());
        let mut seed = 0x51a7_3021u32;

        // (nq, nkv, q_pos0, sharp, exact_tie, neg_proj, via_batch)
        let cases = [
            (64usize, 64usize, 0usize, false, false, false, false),
            (4, 512, 508, false, false, false, false),
            (4, 1024, 1020, false, false, false, false),
            (4, 2048, 2044, false, false, false, false),
            (24, 2064, 2040, false, false, false, true), // crosses 2048 boundary + OP_BATCH
            (4, 4096, 4092, false, false, false, false),
            (4, 4096, 4092, true, false, false, false),
            (2, 4096, 4094, false, true, false, false), // exact ascending-index tie-break
            (2, 4096, 4094, false, false, true, false), // all-negative proj
        ];

        for (nq, nkv, q_pos0, sharp, exact_tie, neg_proj, via_batch) in cases {
            let hq = DSA_HQ as usize;
            let dim = DSA_D as usize;
            let ih = DSA_IH as usize;
            let d_idx = DSA_D_IDX as usize;

            let q: Vec<u16> = (0..nq * hq * dim)
                .map(|_| f32_to_half(rand_f(&mut seed, if sharp { 1.0 } else { 0.5 })))
                .collect();
            let mut k: Vec<u16> = (0..nkv * dim)
                .map(|_| f32_to_half(rand_f(&mut seed, if sharp { 1.0 } else { 0.5 })))
                .collect();
            let mut v: Vec<u16> = (0..nkv * dim)
                .map(|_| f32_to_half(rand_f(&mut seed, 0.5)))
                .collect();
            let mut ik: Vec<u16> = (0..nkv * d_idx)
                .map(|_| {
                    if exact_tie {
                        f32_to_half(0.25)
                    } else {
                        f32_to_half(rand_f(&mut seed, 0.5))
                    }
                })
                .collect();
            let iq: Vec<u16> = (0..nq * ih * d_idx)
                .map(|_| {
                    if exact_tie {
                        f32_to_half(0.25)
                    } else {
                        f32_to_half(rand_f(&mut seed, 0.5))
                    }
                })
                .collect();
            let proj: Vec<f32> = (0..nq * ih)
                .map(|i| {
                    if exact_tie {
                        1.0
                    } else if neg_proj {
                        -(rand_f(&mut seed, 0.6).abs() + 0.2)
                    } else if sharp && i % ih == 2 {
                        -0.6
                    } else {
                        rand_f(&mut seed, 1.5)
                    }
                })
                .collect();
            if sharp {
                for &idx in &[0usize, 1, nkv / 2, nkv - 1] {
                    for d in 0..16 {
                        k[idx * dim + d] = f32_to_half(2.5);
                    }
                    for d in 0..d_idx {
                        ik[idx * d_idx + d] = f32_to_half(1.5);
                    }
                }
            }
            if exact_tie {
                // Plant distinct values at keys 2047 (must be kept) and 2048 (must be dropped).
                for d in 0..dim {
                    v[2047 * dim + d] = f32_to_half(4.0);
                    v[2048 * dim + d] = f32_to_half(-8.0);
                }
            }

            let v_off = round_up(nkv * dim * 2);
            let ik_off = v_off + round_up(nkv * dim * 2);
            let kv_len = ik_off + round_up(nkv * d_idx * 2);
            let proj_off = round_up(nq * ih * d_idx * 2);
            let idx_len = proj_off + round_up(((nq * ih * 4) + 127) & !127);
            let q_len = round_up(nq * hq * dim * 2);

            let q_buf = emu.alloc(0, q_len).unwrap();
            let kv_buf = emu.alloc(0, kv_len).unwrap();
            let idx_buf = emu.alloc(0, idx_len).unwrap();
            let o_buf = emu.alloc(0, q_len).unwrap();
            write_u16(&q_buf, 0, &q);
            write_u16(&kv_buf, 0, &k);
            write_u16(&kv_buf, v_off, &v);
            write_u16(&kv_buf, ik_off, &ik);
            write_u16(&idx_buf, 0, &iq);
            write_f32(&idx_buf, proj_off, &proj);

            let params = DsaParams {
                q_slot: q_buf.slot,
                q_off: 0,
                kv_slot: kv_buf.slot,
                k_off: 0,
                v_off: v_off as u32,
                idxk_off: ik_off as u32,
                idx_slot: idx_buf.slot,
                idxq_off: 0,
                proj_off: proj_off as u32,
                o_slot: o_buf.slot,
                o_off: 0,
                nq: nq as u32,
                nkv: nkv as u32,
                q_pos0: q_pos0 as u32,
                top_k: DSA_TOPK,
                flags: crate::DsaFlags::CAUSAL,
            };

            let cmd_buf = if via_batch {
                let cb = emu.alloc(0, ALIGN).unwrap();
                let cmd = BatchCmd::try_dsa(&params).unwrap();
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        std::ptr::from_ref(&cmd).cast::<u8>(),
                        cb.ptr,
                        std::mem::size_of::<BatchCmd>(),
                    );
                }
                emu.batch(
                    0,
                    &BatchArgs {
                        cmd_slot: cb.slot,
                        cmd_off: 0,
                        count: 1,
                        flags: crate::BATCH_F_FULL_PASS,
                    },
                )
                .unwrap();
                Some(cb)
            } else {
                emu.dsa(0, &params).unwrap();
                None
            };

            let got_u16 = read_u16(&o_buf, 0, nq * hq * dim);
            let want = dsa_ref_f64(&q, &k, &v, &ik, &iq, &proj, nq, nkv, q_pos0);
            let mut max_abs = 0.0f64;
            for (g, &w) in got_u16.iter().zip(want.iter()) {
                let gf = half_to_f32(*g) as f64;
                assert!(gf.is_finite());
                max_abs = max_abs.max((gf - w).abs());
            }
            assert!(
                max_abs < 0.01,
                "DSA emu mismatch for ({nq},{nkv},{q_pos0}): max_abs={max_abs}"
            );

            if let Some(cb) = cmd_buf {
                emu.free_last(cb).unwrap();
            }
            emu.free_last(o_buf).unwrap();
            emu.free_last(idx_buf).unwrap();
            emu.free_last(kv_buf).unwrap();
            emu.free_last(q_buf).unwrap();
        }
    }

    #[test]
    fn dsa_emu_streaming_shapes_and_cross_chunk_ties() {
        let mut emu = Emu::with_moe_caps(
            8 << 20,
            1,
            CAP_DSA | crate::CAP_DSA_STREAM | CAP_BATCH | crate::CAP_FULL_PASS,
        );
        assert!(emu.supports_dsa_stream());
        let hq = DSA_HQ as usize;
        let dim = crate::DSA_D as usize;
        let ih = DSA_IH as usize;
        let d_idx = crate::DSA_D_IDX as usize;

        for (nq, nkv, q_pos0, tie_mode) in [
            (1usize, 4097usize, 4096usize, false),
            (17, 4097, 4080, false),
            (2, 6144, 6142, true),
            (4, 8192, 0, false),
            (4, 8192, 8188, false),
        ] {
            let mut seed = 0x517cc1b7u32 ^ (nkv as u32) ^ ((q_pos0 as u32) << 8);
            let mut next = || {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 16) as f32 / 32768.0) - 1.0
            };
            let q: Vec<u16> = (0..nq * hq * dim)
                .map(|_| f32_to_half(next() * 0.5))
                .collect();
            let k: Vec<u16> = (0..nkv * dim).map(|_| f32_to_half(next() * 0.5)).collect();
            let v: Vec<u16> = (0..nkv * dim).map(|_| f32_to_half(next() * 0.5)).collect();
            let ik: Vec<u16> = if tie_mode {
                vec![f32_to_half(0.25); nkv * d_idx]
            } else {
                (0..nkv * d_idx)
                    .map(|_| f32_to_half(next() * 0.5))
                    .collect()
            };
            let iq: Vec<u16> = if tie_mode {
                vec![f32_to_half(0.25); nq * ih * d_idx]
            } else {
                (0..nq * ih * d_idx)
                    .map(|_| f32_to_half(next() * 0.5))
                    .collect()
            };
            let proj: Vec<f32> = if tie_mode {
                vec![1.0; nq * ih]
            } else {
                (0..nq * ih).map(|_| next()).collect()
            };

            let q_buf = emu.alloc(0, (q.len() * 2).next_multiple_of(4096)).unwrap();
            let kv_k = (k.len() * 2).next_multiple_of(4096);
            let kv_v = (v.len() * 2).next_multiple_of(4096);
            let kv_ik = (ik.len() * 2).next_multiple_of(4096);
            let kv_buf = emu.alloc(0, kv_k + kv_v + kv_ik).unwrap();
            let iq_b = (iq.len() * 2).next_multiple_of(4096);
            let pr_b = (proj.len() * 4 + 128).next_multiple_of(4096);
            let idx_buf = emu.alloc(0, iq_b + pr_b).unwrap();
            let o_buf = emu.alloc(0, (q.len() * 2).next_multiple_of(4096)).unwrap();

            let write_u16 = |buf: &Buf, off: usize, vals: &[u16]| unsafe {
                for (i, &val) in vals.iter().enumerate() {
                    let le = val.to_le_bytes();
                    std::ptr::copy_nonoverlapping(le.as_ptr(), buf.ptr.add(off + i * 2), 2);
                }
            };
            write_u16(&q_buf, 0, &q);
            write_u16(&kv_buf, 0, &k);
            write_u16(&kv_buf, kv_k, &v);
            write_u16(&kv_buf, kv_k + kv_v, &ik);
            write_u16(&idx_buf, 0, &iq);
            unsafe {
                for (i, &val) in proj.iter().enumerate() {
                    let le = val.to_le_bytes();
                    std::ptr::copy_nonoverlapping(le.as_ptr(), idx_buf.ptr.add(iq_b + i * 4), 4);
                }
            }
            let params = DsaParams {
                q_slot: q_buf.slot,
                q_off: 0,
                kv_slot: kv_buf.slot,
                k_off: 0,
                v_off: kv_k as u32,
                idxk_off: (kv_k + kv_v) as u32,
                idx_slot: idx_buf.slot,
                idxq_off: 0,
                proj_off: iq_b as u32,
                o_slot: o_buf.slot,
                o_off: 0,
                nq: nq as u32,
                nkv: nkv as u32,
                q_pos0: q_pos0 as u32,
                top_k: DSA_TOPK,
                flags: crate::DsaFlags::CAUSAL,
            };
            emu.dsa(0, &params).unwrap();
            let got: Vec<u16> = (0..nq * hq * dim)
                .map(|i| unsafe {
                    u16::from_le_bytes([*o_buf.ptr.add(i * 2), *o_buf.ptr.add(i * 2 + 1)])
                })
                .collect();
            let want = dsa_ref_f64(&q, &k, &v, &ik, &iq, &proj, nq, nkv, q_pos0);
            let max_abs = got
                .iter()
                .zip(want.iter())
                .map(|(g, &w)| (half_to_f32(*g) as f64 - w).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_abs < 0.01,
                "streaming DSA mismatch ({nq},{nkv},{q_pos0}): max_abs={max_abs}"
            );
            emu.free_last(o_buf).unwrap();
            emu.free_last(idx_buf).unwrap();
            emu.free_last(kv_buf).unwrap();
            emu.free_last(q_buf).unwrap();
        }
    }

    #[test]
    fn dsa_emu_invalid_args_rejected() {
        let mut legacy = Emu::with_moe_caps(8 << 20, 1, CAP_BATCH);
        assert!(!legacy.supports_dsa());
        let qb = legacy.alloc(0, ALIGN).unwrap();
        let base_legacy = DsaParams {
            q_slot: qb.slot,
            kv_slot: qb.slot,
            idx_slot: qb.slot,
            o_slot: qb.slot,
            nq: 1,
            nkv: 1,
            q_pos0: 0,
            top_k: DSA_TOPK,
            flags: crate::DsaFlags::CAUSAL,
            ..Default::default()
        };
        assert!(legacy.dsa(0, &base_legacy).is_err());

        let mut emu = Emu::with_moe_caps(8 << 20, 1, CAP_DSA | CAP_BATCH | crate::CAP_FULL_PASS);
        assert!(emu.supports_dsa());
        assert!(!emu.supports_dsa_stream());
        let q_buf = emu.alloc(0, 16 * 1024).unwrap();
        let kv_buf = emu.alloc(0, 16 * 1024).unwrap();
        let idx_buf = emu.alloc(0, 4096).unwrap();
        let o_buf = emu.alloc(0, 16 * 1024).unwrap();
        let valid = DsaParams {
            q_slot: q_buf.slot,
            q_off: 0,
            kv_slot: kv_buf.slot,
            k_off: 0,
            v_off: 4096,
            idxk_off: 8192,
            idx_slot: idx_buf.slot,
            idxq_off: 0,
            proj_off: 2048,
            o_slot: o_buf.slot,
            o_off: 0,
            nq: 1,
            nkv: 8,
            q_pos0: 0,
            top_k: DSA_TOPK,
            flags: crate::DsaFlags::CAUSAL,
        };
        assert!(emu.dsa(0, &valid).is_ok());
        assert!(emu.dsa(1, &valid).is_err());
        assert!(emu.dsa(0, &DsaParams { nq: 0, ..valid }).is_err());
        assert!(emu.dsa(0, &DsaParams { nkv: 4097, ..valid }).is_err());
        assert!(emu
            .dsa(
                0,
                &DsaParams {
                    nkv: crate::DSA_STREAM_MAX_N + 1,
                    ..valid
                }
            )
            .is_err());
        assert!(emu.dsa(0, &DsaParams { q_pos0: 8, ..valid }).is_err());
        assert!(emu
            .dsa(
                0,
                &DsaParams {
                    top_k: 1024,
                    ..valid
                }
            )
            .is_err());
        assert!(emu
            .dsa(
                0,
                &DsaParams {
                    flags: crate::DsaFlags::NONE,
                    ..valid
                }
            )
            .is_err());
        assert!(emu
            .dsa(
                0,
                &DsaParams {
                    flags: crate::DsaFlags(DSA_F_CAUSAL | 0x2),
                    ..valid
                }
            )
            .is_err());
        // 128B alignment checks
        assert!(emu.dsa(0, &DsaParams { q_off: 64, ..valid }).is_err());
        assert!(emu.dsa(0, &DsaParams { k_off: 64, ..valid }).is_err());
        assert!(emu
            .dsa(
                0,
                &DsaParams {
                    v_off: 4096 + 64,
                    ..valid
                }
            )
            .is_err());
        assert!(emu
            .dsa(
                0,
                &DsaParams {
                    idxk_off: 8192 + 64,
                    ..valid
                }
            )
            .is_err());
        assert!(emu
            .dsa(
                0,
                &DsaParams {
                    idxq_off: 64,
                    ..valid
                }
            )
            .is_err());
        assert!(emu
            .dsa(
                0,
                &DsaParams {
                    proj_off: 2048 + 64,
                    ..valid
                }
            )
            .is_err());
        assert!(emu.dsa(0, &DsaParams { o_off: 64, ..valid }).is_err());
        // Short proj 128B tail
        assert!(emu
            .dsa(
                0,
                &DsaParams {
                    proj_off: 4096,
                    ..valid
                }
            )
            .is_err());
        // Output overlaps each of the 6 inputs
        assert!(emu
            .dsa(
                0,
                &DsaParams {
                    o_slot: valid.q_slot,
                    o_off: valid.q_off,
                    ..valid
                }
            )
            .is_err());
        assert!(emu
            .dsa(
                0,
                &DsaParams {
                    o_slot: valid.kv_slot,
                    o_off: valid.k_off,
                    ..valid
                }
            )
            .is_err());
        assert!(emu
            .dsa(
                0,
                &DsaParams {
                    o_slot: valid.kv_slot,
                    o_off: valid.v_off,
                    ..valid
                }
            )
            .is_err());
        assert!(emu
            .dsa(
                0,
                &DsaParams {
                    o_slot: valid.kv_slot,
                    o_off: valid.idxk_off,
                    ..valid
                }
            )
            .is_err());
        assert!(emu
            .dsa(
                0,
                &DsaParams {
                    o_slot: valid.idx_slot,
                    o_off: valid.idxq_off,
                    ..valid
                }
            )
            .is_err());
        assert!(emu
            .dsa(
                0,
                &DsaParams {
                    o_slot: valid.idx_slot,
                    o_off: valid.proj_off,
                    ..valid
                }
            )
            .is_err());
        // Insufficient VTCM
        let mut tiny = Emu::with_moe_caps(1024, 1, CAP_DSA);
        let tq = tiny.alloc(0, 16 * 1024).unwrap();
        let tkv = tiny.alloc(0, 16 * 1024).unwrap();
        let ti = tiny.alloc(0, 4096).unwrap();
        let to = tiny.alloc(0, 16 * 1024).unwrap();
        assert!(tiny
            .dsa(
                0,
                &DsaParams {
                    q_slot: tq.slot,
                    kv_slot: tkv.slot,
                    idx_slot: ti.slot,
                    o_slot: to.slot,
                    ..valid
                }
            )
            .is_err());
        // OP_BATCH command store alias rejection
        let cb = emu.alloc(0, ALIGN).unwrap();
        let alias_cmd = BatchCmd::try_dsa(&DsaParams {
            o_slot: cb.slot,
            o_off: 0,
            ..valid
        })
        .unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(
                std::ptr::from_ref(&alias_cmd).cast::<u8>(),
                cb.ptr,
                std::mem::size_of::<BatchCmd>(),
            );
        }
        assert!(emu
            .batch(
                0,
                &BatchArgs {
                    cmd_slot: cb.slot,
                    cmd_off: 0,
                    count: 1,
                    flags: crate::BATCH_F_FULL_PASS,
                }
            )
            .is_err());
    }

    #[test]
    fn vdraft_v2_export_replay_and_rollback() {
        use crate::vdraft_v2::*;
        let pack = if let Some(path) = std::env::var_os("VDRAFT_TEST_PACK") {
            OxvdPack::from_file(std::path::Path::new(&path)).unwrap()
        } else {
            let mut payload = Vec::with_capacity(VDRAFT_PAYLOAD_BYTES);
            for spec in VDRAFT_MATRICES {
                let w: Vec<_> = (0..spec.rows * spec.cols)
                    .map(|i| (((i * 73 + i / 29) % 127) as f32 - 63.) / 2048.)
                    .collect();
                payload.extend(pack_matrix_f32(&w, spec.rows, spec.cols).unwrap());
            }
            for _ in 0..VDRAFT_NORM_BYTES / 4 {
                payload.extend(1f32.to_le_bytes());
            }
            OxvdPack::from_payload_and_vocab(&payload, std::array::from_fn(|i| i as u32)).unwrap()
        };
        let mut blob = pack.to_bytes();
        assert_eq!(OxvdPack::from_bytes(&blob).unwrap().checksum, pack.checksum);
        blob[VDRAFT_FILE_BYTES - 1] ^= 1;
        assert!(OxvdPack::from_bytes(&blob).is_err());
        let mut emu = Emu::with_moe_caps(VDRAFT_VTCM_MIN_BYTES, 2, CAP_VTCM_DRAFT);
        let buf = emu
            .alloc(0, VDRAFT_PAYLOAD_BYTES.next_multiple_of(ALIGN))
            .unwrap();
        // SAFETY: freshly allocated emulator mapping covers the whole checked payload.
        unsafe {
            std::ptr::copy_nonoverlapping(pack.payload.as_ptr(), buf.ptr, VDRAFT_PAYLOAD_BYTES)
        }
        let load = |emu: &mut Emu| {
            emu.vtcm_draft_load(
                0,
                buf.slot,
                0,
                VDRAFT_PAYLOAD_BYTES as u32,
                Some(pack.checksum),
            )
        };
        assert!(load(&mut emu).is_err());
        emu.moe_caps |= crate::CAP_VTCM_DRAFT_INT4;
        assert_eq!(load(&mut emu).unwrap().crc, pack.checksum);
        assert!(emu.vtcm_draft_reset_kv(1).is_err());
        let h = emu.alloc(0, 8192).unwrap();
        vdraft_fill_target_h(h, 23);
        let step = |emu: &mut Emu| emu.vtcm_draft_step(0, h.slot, 0, 4096, 4, 12799).unwrap();
        let first = step(&mut emu);
        assert!(first.logits.iter().all(|x| x.is_finite()));
        assert!(first.tokens.iter().all(|&i| i < 12800));
        assert!(first.logits.iter().any(|&x| x != 0.));
        emu.vtcm_draft_rewind_kv(0, 0).unwrap();
        let replay = step(&mut emu);
        assert_eq!(replay.tokens, first.tokens);
        assert_eq!(
            replay.logits.map(f32::to_bits),
            first.logits.map(f32::to_bits)
        );
        emu.vdraft.as_mut().unwrap().kv_pos = 513;
        step(&mut emu);
        assert!(emu
            .vtcm_draft_rewind_kv(0, 512)
            .unwrap_err()
            .contains("VDRAFT_ARGS"));
        emu.vtcm_draft_rewind_kv(0, 513).unwrap();
        assert_eq!(emu.vtcm_draft_crc(0).unwrap().kv_pos, 513);
    }

    fn vdraft_make_pack() -> crate::vdraft::OxvdPack {
        use crate::vdraft::{
            pack_matrix_f32, OxvdPack, VDRAFT_D, VDRAFT_MATRICES, VDRAFT_NORMS,
            VDRAFT_PACKED_BYTES, VDRAFT_PAYLOAD_BYTES, VDRAFT_VOCAB,
        };
        let mut payload = vec![0u8; VDRAFT_PAYLOAD_BYTES];
        let mut state = 0x9e37_79b9u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };
        for m in &VDRAFT_MATRICES {
            let inv = 1.0 / (m.cols as f32).sqrt();
            let mut w = vec![0.0f32; m.rows * m.cols];
            for v in &mut w {
                *v = next() * inv;
            }
            let packed = pack_matrix_f32(&w, m.rows, m.cols).unwrap();
            payload[m.weights_off..m.weights_off + packed.len()].copy_from_slice(&packed);
        }
        for n in 0..VDRAFT_NORMS {
            let base = VDRAFT_PACKED_BYTES + n * VDRAFT_D * 4;
            for i in 0..VDRAFT_D {
                payload[base + i * 4..base + (i + 1) * 4].copy_from_slice(&1.0f32.to_le_bytes());
            }
        }
        let mut vocab = [0u32; VDRAFT_VOCAB];
        for (i, dst) in vocab.iter_mut().enumerate() {
            *dst = (i as u32) * 5 + 11;
        }
        OxvdPack::from_payload_and_vocab(&payload, vocab).unwrap()
    }

    fn vdraft_fill_target_h(buf: Buf, seed: u32) {
        let mut state = seed;
        for i in 0..crate::vdraft::VDRAFT_H {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let f = (((state >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0) * 0.5;
            let h = f32_to_half(f).to_le_bytes();
            unsafe {
                std::ptr::copy_nonoverlapping(h.as_ptr(), buf.ptr.add(i * 2), 2);
            }
        }
    }

    #[test]
    fn vdraft_emu_load_step_rewind_determinism_and_crc() {
        use crate::vdraft::{VDRAFT_MAGIC, VDRAFT_PAYLOAD_BYTES, VDRAFT_TARGET_H_BYTES};
        let pack = vdraft_make_pack();
        let mut emu = Emu::with_moe_caps(8 << 20, 1, CAP_VTCM_DRAFT);
        assert!(emu.supports_vtcm_draft());

        let wbuf = emu
            .alloc(0, VDRAFT_PAYLOAD_BYTES.next_multiple_of(ALIGN))
            .unwrap();
        let tbuf = emu.alloc(0, 8192).unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(pack.payload.as_ptr(), wbuf.ptr, VDRAFT_PAYLOAD_BYTES);
        }
        vdraft_fill_target_h(tbuf, 0xabcd_1234);

        let l = emu
            .vtcm_draft_load(
                0,
                wbuf.slot,
                0,
                VDRAFT_PAYLOAD_BYTES as u32,
                Some(pack.checksum),
            )
            .expect("load valid OXVD01 payload");
        assert_eq!(l.crc, pack.checksum);
        assert_eq!(l.magic, VDRAFT_MAGIC);
        assert_eq!(l.payload_bytes, VDRAFT_PAYLOAD_BYTES as u32);

        let r1 = emu
            .vtcm_draft_step(0, tbuf.slot, 0, VDRAFT_TARGET_H_BYTES as u32, 3, 42)
            .expect("first 3-step draft");
        assert_eq!(r1.kv_pos, 3);
        assert_eq!(r1.crc, pack.checksum);
        assert_eq!(r1.magic, VDRAFT_MAGIC);
        assert!(pack.map_shortlist_tok(r1.tokens[0]).is_ok());

        let r_adv = emu
            .vtcm_draft_step(
                0,
                tbuf.slot,
                0,
                VDRAFT_TARGET_H_BYTES as u32,
                2,
                r1.tokens[2],
            )
            .expect("advance to pos 5");
        assert_eq!(r_adv.kv_pos, 5);

        let rw = emu.vtcm_draft_rewind_kv(0, 0).expect("rewind to 0");
        assert_eq!(rw.kv_pos, 0);
        let r2 = emu
            .vtcm_draft_step(0, tbuf.slot, 0, VDRAFT_TARGET_H_BYTES as u32, 3, 42)
            .expect("replay 3-step draft after rewind");
        assert_eq!(r2.tokens, r1.tokens);
        for i in 0..3 {
            assert_eq!(r2.logits[i].to_bits(), r1.logits[i].to_bits());
        }
        assert_eq!(r2.kv_pos, 3);

        // Partial rewind to pos 1 preserves slot 0 and replays steps 1..3 deterministically.
        let r_full4 = emu
            .vtcm_draft_step(0, tbuf.slot, 0, VDRAFT_TARGET_H_BYTES as u32, 4, 7)
            .unwrap();
        assert_eq!(r_full4.kv_pos, 7);
        emu.vtcm_draft_rewind_kv(0, 4).unwrap();
        let r_replay3 = emu
            .vtcm_draft_step(
                0,
                tbuf.slot,
                0,
                VDRAFT_TARGET_H_BYTES as u32,
                3,
                r_full4.tokens[0],
            )
            .unwrap();
        assert_eq!(r_replay3.tokens[..3], r_full4.tokens[1..4]);

        let crc = emu.vtcm_draft_crc(0).expect("CRC check");
        assert!(crc.ok);
        assert_eq!(crc.live_crc, pack.checksum);
        assert_eq!(crc.expected_crc, pack.checksum);

        let rst = emu.vtcm_draft_reset_kv(0).expect("reset KV");
        assert_eq!(rst.kv_pos, 0);
        let r3 = emu
            .vtcm_draft_step(0, tbuf.slot, 0, VDRAFT_TARGET_H_BYTES as u32, 1, 42)
            .unwrap();
        assert_eq!(r3.tokens[0], r1.tokens[0]);
        assert_eq!(r3.logits[0].to_bits(), r1.logits[0].to_bits());
    }

    #[test]
    fn vdraft_emu_clobber_and_invalid_args() {
        use crate::vdraft::{VDRAFT_PAYLOAD_BYTES, VDRAFT_TARGET_H_BYTES};
        let pack = vdraft_make_pack();

        // Missing CAP_VTCM_DRAFT
        let mut no_cap = Emu::new(8 << 20, 1);
        assert!(!no_cap.supports_vtcm_draft());
        assert!(no_cap.vtcm_draft_crc(0).is_err());

        // Insufficient VTCM
        let mut tiny = Emu::with_moe_caps(7_000_000, 1, CAP_VTCM_DRAFT);
        let tb = tiny
            .alloc(0, VDRAFT_PAYLOAD_BYTES.next_multiple_of(ALIGN))
            .unwrap();
        assert!(tiny
            .vtcm_draft_load(0, tb.slot, 0, VDRAFT_PAYLOAD_BYTES as u32, None)
            .is_err());

        let mut emu = Emu::with_moe_caps(8 << 20, 1, CAP_VTCM_DRAFT);
        let wbuf = emu
            .alloc(0, VDRAFT_PAYLOAD_BYTES.next_multiple_of(ALIGN))
            .unwrap();
        let tbuf = emu.alloc(0, 8192).unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(pack.payload.as_ptr(), wbuf.ptr, VDRAFT_PAYLOAD_BYTES);
        }
        vdraft_fill_target_h(tbuf, 0x55aa);

        // Step before load fails
        assert!(emu
            .vtcm_draft_step(0, tbuf.slot, 0, VDRAFT_TARGET_H_BYTES as u32, 1, 0)
            .is_err());
        // Wrong expected CRC fails
        assert!(emu
            .vtcm_draft_load(
                0,
                wbuf.slot,
                0,
                VDRAFT_PAYLOAD_BYTES as u32,
                Some(pack.checksum ^ 1)
            )
            .is_err());
        // Unaligned / wrong size / bad steps / bad seed_tok fail
        assert!(emu
            .vtcm_draft_load(0, wbuf.slot, 64, VDRAFT_PAYLOAD_BYTES as u32, None)
            .is_err());
        assert!(emu
            .vtcm_draft_load(0, wbuf.slot, 0, VDRAFT_PAYLOAD_BYTES as u32 - 128, None)
            .is_err());
        emu.vtcm_draft_load(0, wbuf.slot, 0, VDRAFT_PAYLOAD_BYTES as u32, None)
            .unwrap();
        assert!(emu
            .vtcm_draft_step(0, tbuf.slot, 0, VDRAFT_TARGET_H_BYTES as u32, 0, 0)
            .is_err());
        assert!(emu
            .vtcm_draft_step(0, tbuf.slot, 0, VDRAFT_TARGET_H_BYTES as u32, 5, 0)
            .is_err());
        assert!(emu
            .vtcm_draft_step(0, tbuf.slot, 0, VDRAFT_TARGET_H_BYTES as u32, 1, 8192)
            .is_err());
        assert!(emu
            .vtcm_draft_step(0, tbuf.slot, 64, VDRAFT_TARGET_H_BYTES as u32, 1, 0)
            .is_err());
        assert!(emu.vtcm_draft_rewind_kv(0, 1).is_err());

        // Switching to PEROP invalidates resident state
        emu.set_resmode(0, false).unwrap();
        assert!(emu.vtcm_draft_crc(0).is_err());

        // Reload then clobber with GEMM
        emu.vtcm_draft_load(0, wbuf.slot, 0, VDRAFT_PAYLOAD_BYTES as u32, None)
            .unwrap();
        let x = emu.alloc(0, ALIGN).unwrap();
        let w = emu.alloc(0, ALIGN).unwrap();
        let y = emu.alloc(0, ALIGN).unwrap();
        emu.gemm(
            0,
            &GemmArgs {
                x_slot: x.slot,
                w_slot: w.slot,
                y_slot: y.slot,
                t: 32,
                k: 32,
                o: 32,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(emu.vtcm_draft_crc(0).is_err());
    }

    #[test]
    fn vdraft_rope_relative_phase_across_wrap() {
        for pos in 511..515 {
            let (c, s) = VtcmDraftEmuState::rope_row(pos);
            let (next_c, next_s) = VtcmDraftEmuState::rope_row(pos + 1);
            for j in 0..32 {
                let theta = 10000_f64.powf(-(j as f64) / 32.0);
                let dot = c[j] * next_c[j] + s[j] * next_s[j];
                let cross = c[j] * next_s[j] - s[j] * next_c[j];
                assert!((dot - theta.cos() as f32).abs() < 2e-7);
                assert!((cross - theta.sin() as f32).abs() < 2e-7);
            }
        }
    }

    #[test]
    fn vdraft_emu_sliding_window_wrap() {
        use crate::vdraft::{VDRAFT_PAYLOAD_BYTES, VDRAFT_TARGET_H_BYTES};
        let pack = vdraft_make_pack();
        let mut emu = Emu::with_moe_caps(8 << 20, 1, CAP_VTCM_DRAFT);
        let wbuf = emu
            .alloc(0, VDRAFT_PAYLOAD_BYTES.next_multiple_of(ALIGN))
            .unwrap();
        let tbuf = emu.alloc(0, 8192).unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(pack.payload.as_ptr(), wbuf.ptr, VDRAFT_PAYLOAD_BYTES);
        }
        vdraft_fill_target_h(tbuf, 0x1111);
        emu.vtcm_draft_load(0, wbuf.slot, 0, VDRAFT_PAYLOAD_BYTES as u32, None)
            .unwrap();
        // Seed distinct nonzero history for every layer, head and lane.
        let st = emu.vdraft.as_mut().unwrap();
        st.kv_pos = 510;
        for (i, (k, v)) in st.kv_k.iter_mut().zip(&mut st.kv_v).enumerate() {
            *k = i as f32 / 262144.0;
            *v = -*k - 0.25;
        }
        let snapshot = |emu: &Emu| {
            let st = emu.vdraft.as_ref().unwrap();
            st.kv_k
                .iter()
                .chain(&st.kv_v)
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        };
        let step = |emu: &mut Emu, steps, seed| {
            emu.vtcm_draft_step(0, tbuf.slot, 0, VDRAFT_TARGET_H_BYTES as u32, steps, seed)
                .unwrap()
        };
        let first = step(&mut emu, 1, 3);
        let before = snapshot(&emu);
        let r = step(&mut emu, 3, first.tokens[0]);
        assert_eq!(r.kv_pos, 514);
        assert!(r.tokens.iter().all(|&t| t < 8192));
        assert!(r.logits.iter().all(|v| v.is_finite()));
        let after = snapshot(&emu);
        emu.vtcm_draft_rewind_kv(0, 511).unwrap();
        let restored = snapshot(&emu);
        // Slot 511 is outside the live prefix until replay writes it.
        for (a, b) in restored
            .as_chunks::<{ 512 * 64 }>()
            .0
            .iter()
            .zip(before.as_chunks::<{ 512 * 64 }>().0.iter())
        {
            assert!(a[..511 * 64] == b[..511 * 64]);
        }
        let replay = step(&mut emu, 3, first.tokens[0]);
        assert_eq!(r.tokens, replay.tokens);
        assert_eq!(r.logits.map(f32::to_bits), replay.logits.map(f32::to_bits));
        assert!(after == snapshot(&emu));

        step(&mut emu, 4, 7);
        assert_eq!(step(&mut emu, 2, 9).kv_pos, 520);
        let full = snapshot(&emu);
        let err = emu.vtcm_draft_rewind_kv(0, 511).err().unwrap();
        assert!(err.contains("VDRAFT_ARGS"));
        assert_eq!(emu.vdraft.as_ref().unwrap().kv_pos, 520);
        assert!(full == snapshot(&emu));
        assert!(emu.vtcm_draft_crc(0).unwrap().ok);
        emu.vtcm_draft_rewind_kv(0, 516).unwrap();
        assert!(emu.vtcm_draft_rewind_kv(0, 515).is_err());
        assert!(emu.vtcm_draft_crc(0).unwrap().ok);
        emu.vtcm_draft_reset_kv(0).unwrap();
        assert_eq!(step(&mut emu, 1, 3).kv_pos, 1);
        emu.vtcm_draft_rewind_kv(0, 0).unwrap();
    }

    #[test]
    fn nemo_mxfp4_moe_emu_rm_tr_and_accum() {
        let (k, ff) = (64u32, 64u32);
        let mat = crate::nemo_mxfp4_matrix_bytes(k, ff) as usize;
        let mut emu = Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL);
        assert!(emu.supports_nemo_mxfp4_moe());
        let no_cap =
            &mut Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL & !crate::CAP_NEMO_MXFP4_MOE);
        assert!(!no_cap.supports_nemo_mxfp4_moe());

        let w = emu.alloc(0, (2 * mat).next_multiple_of(4096)).unwrap();
        let x_buf = emu.alloc(0, 4096).unwrap();
        let y_buf = emu.alloc(0, 4096).unwrap();
        let d_buf = emu.alloc(0, 4096).unwrap();
        let r_buf = emu.alloc(0, 4096).unwrap();
        let (w_slot, w_ptr) = (w.slot, w.ptr);
        let (x_slot, x_ptr) = (x_buf.slot, x_buf.ptr);
        let (y_slot, y_ptr) = (y_buf.slot, y_buf.ptr);
        let (d_slot, d_ptr) = (d_buf.slot, d_buf.ptr);
        let (r_slot, r_ptr) = (r_buf.slot, r_buf.ptr);

        let mut w1 = vec![0u8; mat];
        let mut w2_rm = vec![0u8; mat];
        for (i, b) in w1.iter_mut().enumerate() {
            *b = if i % 17 == 0 {
                125
            } else {
                ((i * 7 + 3) & 0xff) as u8
            };
        }
        // Force a whole zero activation tile before the live tail.
        w1[..mat / 2].fill(0);
        for (i, b) in w2_rm.iter_mut().enumerate() {
            *b = if i % 17 == 0 {
                124
            } else {
                ((i * 11 + 5) & 0xff) as u8
            };
        }
        let nb2 = (ff / 32) as usize;
        let mut w2_tr = vec![0u8; mat];
        let (scales, codes) = w2_tr.split_at_mut(nb2 * k as usize);
        for n in 0..k as usize {
            for b in 0..nb2 {
                let blk = &w2_rm[(n * nb2 + b) * 17..];
                scales[b * k as usize + n] = blk[0];
                for j in 0..32usize {
                    let nib = (blk[1 + j % 16] >> (4 * (j / 16))) & 15;
                    let idx = (b * 32 + j) * (k as usize / 2) + (n / 32) * 16 + (n % 16);
                    codes[idx] |= nib << (4 * ((n / 16) % 2));
                }
            }
        }
        let x: Vec<f32> = (0..k as usize).map(|i| (i as f32 - 31.5) * 0.02).collect();
        let desc = crate::NemoMxfp4Desc {
            w1_slot: w_slot,
            w1_off: 0,
            w2_slot: w_slot,
            w2_off: mat as u32,
            route_off: 0,
            m_rows: 1,
            reserved: [0, 0],
        };
        let route = crate::NemoMxfp4Route {
            src_idx: 0,
            dst_idx: 0,
            weight: 0.75,
            reserved: 0,
        };
        unsafe {
            std::ptr::copy_nonoverlapping(w1.as_ptr(), w_ptr, mat);
            std::ptr::copy_nonoverlapping(w2_rm.as_ptr(), w_ptr.add(mat), mat);
            std::ptr::copy_nonoverlapping(x.as_ptr().cast::<u8>(), x_ptr, k as usize * 4);
            std::ptr::copy_nonoverlapping(
                (&desc as *const crate::NemoMxfp4Desc).cast::<u8>(),
                d_ptr,
                size_of::<crate::NemoMxfp4Desc>(),
            );
            std::ptr::copy_nonoverlapping(
                (&route as *const crate::NemoMxfp4Route).cast::<u8>(),
                r_ptr,
                size_of::<crate::NemoMxfp4Route>(),
            );
        }
        let args = crate::NemoMxfp4Args {
            x_slot,
            x_off: 0,
            y_slot,
            y_off: 0,
            d_slot,
            d_off: 0,
            r_slot,
            r_off: 0,
            n_x: 1,
            n_y: 1,
            k,
            ff,
            e: 1,
            flags: 0,
            total_r: 1,
        };
        emu.nemo_mxfp4_moe(0, &args).unwrap();
        let y_rm: Vec<f32> =
            unsafe { std::slice::from_raw_parts(y_ptr.cast::<f32>(), k as usize) }.to_vec();
        assert!(y_rm.iter().all(|v| v.is_finite()));

        unsafe {
            std::ptr::copy_nonoverlapping(w2_tr.as_ptr(), w_ptr.add(mat), mat);
        }
        let args_tr = crate::NemoMxfp4Args {
            flags: crate::NEMO_MOE_F_W2_TRANSPOSED | crate::NEMO_MOE_F_Y_ACCUM,
            ..args
        };
        emu.nemo_mxfp4_moe(0, &args_tr).unwrap();
        let y_tr: Vec<f32> =
            unsafe { std::slice::from_raw_parts(y_ptr.cast::<f32>(), k as usize) }.to_vec();
        for (a, b) in y_rm.iter().zip(y_tr.iter()) {
            assert_eq!((2.0 * a).to_bits(), b.to_bits());
        }

        // Duplicate dst_idx within the same expert's 32-row chunk under Y_ACCUM.
        let routes = [
            crate::NemoMxfp4Route {
                src_idx: 0,
                dst_idx: 0,
                weight: 0.25,
                reserved: 0,
            },
            crate::NemoMxfp4Route {
                src_idx: 0,
                dst_idx: 0,
                weight: 0.50,
                reserved: 0,
            },
        ];
        let dup_desc = crate::NemoMxfp4Desc { m_rows: 2, ..desc };
        unsafe {
            std::ptr::write_bytes(y_ptr, 0, k as usize * 4);
            std::ptr::copy_nonoverlapping(
                (&dup_desc as *const crate::NemoMxfp4Desc).cast::<u8>(),
                d_ptr,
                size_of::<crate::NemoMxfp4Desc>(),
            );
            std::ptr::copy_nonoverlapping(
                routes.as_ptr().cast::<u8>(),
                r_ptr,
                routes.len() * size_of::<crate::NemoMxfp4Route>(),
            );
        }
        let args_dup = crate::NemoMxfp4Args {
            total_r: 2,
            ..args_tr
        };
        emu.nemo_mxfp4_moe(0, &args_dup).unwrap();
        let y_dup: Vec<f32> =
            unsafe { std::slice::from_raw_parts(y_ptr.cast::<f32>(), k as usize) }.to_vec();
        for (a, b) in y_rm.iter().zip(y_dup.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn nemo_gdp_emu_matches_reference_and_rejects_bad_args() {
        let mut emu = Emu::with_moe_caps(8 << 20, 1, crate::CAP_NEMO_GDP);
        assert!(emu.supports_nemo_gdp());
        let (t, h, dk, dv) = (5usize, 3usize, 64usize, 32usize);
        let n_tok = h * (4 * dk + 3 * dv);
        let a128 = |n: usize| (n + 127) & !127;
        let off_mixed = 0usize;
        let off_alpha = a128(t * n_tok * 4);
        let off_beta = off_alpha + a128(t * h * 4);
        let off_si = off_beta + a128(t * 3 * h * 4);
        let off_so = off_si + a128(h * dk * dv * 4);
        let off_out = off_so + a128(h * dk * dv * 4);
        let total = (off_out + a128(t * h * dv * 4)).next_multiple_of(4096);
        let buf = emu.alloc(0, total).unwrap();
        let mut seed = 42u32;
        let mut rng = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32) / (1u32 << 24) as f32 - 0.5
        };
        let mixed: Vec<f32> = (0..t * n_tok).map(|_| rng()).collect();
        let alpha: Vec<f32> = (0..t * h).map(|_| 0.9 + 0.05 * rng()).collect();
        let beta: Vec<f32> = (0..t * 3 * h).map(|_| 0.5 + 0.4 * rng()).collect();
        let state_in: Vec<f32> = (0..h * dk * dv).map(|_| rng() * 0.1).collect();
        unsafe {
            let write_f = |off: usize, v: &[f32]| {
                std::ptr::copy_nonoverlapping(
                    v.as_ptr().cast::<u8>(),
                    buf.ptr.add(off),
                    v.len() * 4,
                );
            };
            write_f(off_mixed, &mixed);
            write_f(off_alpha, &alpha);
            write_f(off_beta, &beta);
            write_f(off_si, &state_in);
        }
        let p = crate::NemoGdpParams {
            mixed_slot: buf.slot,
            mixed_off: off_mixed as u32,
            ab_slot: buf.slot,
            alpha_off: off_alpha as u32,
            beta_off: off_beta as u32,
            state_in_slot: buf.slot,
            state_in_off: off_si as u32,
            state_out_slot: buf.slot,
            state_out_off: off_so as u32,
            out_slot: buf.slot,
            out_off: off_out as u32,
            t: t as u32,
            h: h as u32,
            dk: dk as u32,
            dv: dv as u32,
            flags: 0,
        };
        emu.nemo_gdp(0, &p).unwrap();
        let mut out_htd = vec![0f32; t * h * dv];
        unsafe {
            std::ptr::copy_nonoverlapping(
                buf.ptr.add(off_out),
                out_htd.as_mut_ptr().cast::<u8>(),
                out_htd.len() * 4,
            );
        }
        let mut p_thd = p;
        p_thd.flags = crate::NEMO_GDP_F_OUT_THD;
        emu.nemo_gdp(0, &p_thd).unwrap();
        let mut out_thd = vec![0f32; t * h * dv];
        unsafe {
            std::ptr::copy_nonoverlapping(
                buf.ptr.add(off_out),
                out_thd.as_mut_ptr().cast::<u8>(),
                out_thd.len() * 4,
            );
        }
        for hi in 0..h {
            for ti in 0..t {
                assert_eq!(
                    &out_htd[(hi * t + ti) * dv..][..dv],
                    &out_thd[(ti * h + hi) * dv..][..dv]
                );
            }
        }
        // In-place update must match out-of-place state identically.
        let mut state_oop = vec![0f32; h * dk * dv];
        unsafe {
            std::ptr::copy_nonoverlapping(
                buf.ptr.add(off_so),
                state_oop.as_mut_ptr().cast::<u8>(),
                state_oop.len() * 4,
            );
        }
        let mut p_ip = p;
        p_ip.state_out_off = off_si as u32;
        emu.nemo_gdp(0, &p_ip).unwrap();
        let mut state_ip = vec![0f32; h * dk * dv];
        unsafe {
            std::ptr::copy_nonoverlapping(
                buf.ptr.add(off_si),
                state_ip.as_mut_ptr().cast::<u8>(),
                state_ip.len() * 4,
            );
        }
        assert_eq!(state_ip, state_oop);
        // Reject bad flags, misalignment, partial overlap, and missing cap.
        let mut bad = p;
        bad.flags = 0x80;
        assert!(emu.nemo_gdp(0, &bad).is_err());
        let mut bad = p;
        bad.mixed_off = 4;
        assert!(emu.nemo_gdp(0, &bad).is_err());
        let mut bad = p;
        bad.state_out_off = (off_si + 128) as u32;
        assert!(emu.nemo_gdp(0, &bad).is_err());
        let mut nocap = Emu::with_moe_caps(8 << 20, 1, 0);
        assert!(!nocap.supports_nemo_gdp());
        assert!(nocap.nemo_gdp(0, &p).is_err());
    }
}
