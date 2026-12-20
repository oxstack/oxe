//! FFI over the vendored Flash kernels (`vendor/ggml-flash`, BigMoeOnEdge llama.cpp fork
//! `claude/flash-r4`): production NEON `vec_dot` for every quant type Flash uses, and the R4
//! interleaved IQ2_S / IQ3_XXS expert layout with its gemv. Activation quantisation and the f32
//! ops come from `kernels-sys` (same functions llama.cpp uses on ARM).

use std::os::raw::c_int;

pub const GGML_TYPE_IQ3_XXS: c_int = 18;
pub const GGML_TYPE_IQ3_S: c_int = 21;
pub const GGML_TYPE_IQ2_S: c_int = 22;

pub type VecDot = unsafe extern "C" fn(
    n: c_int,
    s: *mut f32,
    bs: usize,
    vx: *const u8,
    bx: usize,
    vy: *const u8,
    by: usize,
    nrc: c_int,
);

use std::ffi::c_void;

// The vendored Flash kernels: no object exists on a non-aarch64 target, so every entry point
// refuses there (kernel_decls! in lib.rs).
kernel_decls! {
    pub fn oxf_vec_dot_q6_K_q8_K(
        n: c_int,
        s: *mut f32,
        bs: usize,
        vx: *const u8,
        bx: usize,
        vy: *const u8,
        by: usize,
        nrc: c_int,
    );
    pub fn oxf_vec_dot_q8_0_q8_0(
        n: c_int,
        s: *mut f32,
        bs: usize,
        vx: *const u8,
        bx: usize,
        vy: *const u8,
        by: usize,
        nrc: c_int,
    );
    pub fn oxf_vec_dot_iq2_s_q8_K(
        n: c_int,
        s: *mut f32,
        bs: usize,
        vx: *const u8,
        bx: usize,
        vy: *const u8,
        by: usize,
        nrc: c_int,
    );
    pub fn oxf_vec_dot_iq3_xxs_q8_K(
        n: c_int,
        s: *mut f32,
        bs: usize,
        vx: *const u8,
        bx: usize,
        vy: *const u8,
        by: usize,
        nrc: c_int,
    );
    pub fn oxf_vec_dot_iq4_xs_q8_K(
        n: c_int,
        s: *mut f32,
        bs: usize,
        vx: *const u8,
        bx: usize,
        vy: *const u8,
        by: usize,
        nrc: c_int,
    );
    pub fn oxf_vec_dot_iq4_nl_q8_0(
        n: c_int,
        s: *mut f32,
        bs: usize,
        vx: *const u8,
        bx: usize,
        vy: *const u8,
        by: usize,
        nrc: c_int,
    );
    pub fn oxf_vec_dot_q2_0_q8_0(
        n: c_int,
        s: *mut f32,
        bs: usize,
        vx: *const u8,
        bx: usize,
        vy: *const u8,
        by: usize,
        nrc: c_int,
    );

    pub fn ggml_cpu_expert_r4_slice_to_r4(ty: c_int, data: *mut u8, ne00: i64, ne01: i64) -> bool;
    pub fn ggml_cpu_expert_r4_gemv(
        ty: c_int,
        ne00: i64,
        s: *mut f32,
        vx: *const u8,
        vy: *const u8,
        nrows: i64,
    );
    /// 4 rows x 4 tokens per i8mm tile set; s[t][r] for rows [0, nrows) of vx; bitwise equal to the gemv per (row, token).
    pub fn ggml_cpu_expert_r4_gemm4(
        ty: c_int,
        ne00: i64,
        s: *const *mut f32,
        vx: *const u8,
        vy: *const *const u8,
        nrows: i64,
    );
    pub fn ggml_cpu_expert_r4_has_gemm() -> bool;

    // PREFILL (csrc/pf_expert.c): 8-token tiles for the IQ2_S R4 gate/up rows; bitwise equal to the gemv per (row, token)
    /// Pack `n <= 8` q8_K rows into one X group: `xc` = ne00 * 8 bytes, `xd` = ne00 / 256 * 8 floats.
    pub fn pf_expert_pack_x8(ne00: i64, n: c_int, vy: *const *const u8, xc: *mut i8, xd: *mut f32);
    pub fn pf_expert_iq2s_scratch(ne00: i64, nrows: i64) -> usize;
    /// Rows [0, nrows) of the R4 matrix `vx` against `ngroups` consecutive X groups: `s[8g + t][r]` (NULL = skip).
    pub fn pf_expert_iq2s_rows(
        ne00: i64,
        vx: *const u8,
        nrows: i64,
        xc: *const i8,
        xd: *const f32,
        ngroups: i64,
        s: *const *mut f32,
        scratch: *mut c_void,
    );
    /// Down rows (plain IQ4_NL matrix, Q8_0 activations): pack `n <= 8` q8_0 rows of `len` values (`xc` = len * 8 bytes,
    /// `xd` = len / 32 * 8 floats), then rows [0, nrows) against the groups; bitwise equal to vec_dot per (row, token).
    pub fn pf_expert_pack_x8_q8_0(
        len: i64,
        n: c_int,
        vy: *const *const u8,
        xc: *mut i8,
        xd: *mut f32,
    );
    pub fn pf_expert_iq4nl_scratch(ne00: i64, nrows: i64) -> usize;
    pub fn pf_expert_iq4nl_rows(
        ne00: i64,
        vx: *const u8,
        nrows: i64,
        xc: *const i8,
        xd: *const f32,
        ngroups: i64,
        s: *const *mut f32,
        scratch: *mut c_void,
    );
    pub fn pf_expert_iq3_scratch(ne00: i64, nrows: i64) -> usize;
    /// As `pf_expert_iq2s_rows` for an IQ3_XXS R4 matrix.
    pub fn pf_expert_iq3_rows(
        ne00: i64,
        vx: *const u8,
        nrows: i64,
        xc: *const i8,
        xd: *const f32,
        ngroups: i64,
        s: *const *mut f32,
        scratch: *mut c_void,
    );
    pub fn pf_expert_iq3s_scratch(ne00: i64, nrows: i64) -> usize;
    /// As `pf_expert_iq2s_rows` for an IQ3_S R4 matrix.
    pub fn pf_expert_iq3s_rows(
        ne00: i64,
        vx: *const u8,
        nrows: i64,
        xc: *const i8,
        xd: *const f32,
        ngroups: i64,
        s: *const *mut f32,
        scratch: *mut c_void,
    );
    /// Prefetched, row-interleaved 4-row x 1-token SDOT kernel for IQ3_S R4 decode.
    pub fn pf_expert_iq3s_vl1(
        ne00: i64,
        vx: *const u8,
        nrows: i64,
        vy0: *const u8,
        s0: *mut f32,
    );
    /// Dedicated 4-row x 2-token SMMLA kernel for IQ3_S R4 (half the work of gemm4 on np == 2).
    pub fn pf_expert_iq3s_vl2(
        ne00: i64,
        vx: *const u8,
        nrows: i64,
        vy0: *const u8,
        vy1: *const u8,
        s0: *mut f32,
        s1: *mut f32,
    );
    /// Dedicated 4-row x 3-token SMMLA+SDOT kernel for IQ3_S R4 (avoids gemm4 padding on np == 3).
    pub fn pf_expert_iq3s_vl3(
        ne00: i64,
        vx: *const u8,
        nrows: i64,
        vy0: *const u8,
        vy1: *const u8,
        vy2: *const u8,
        s0: *mut f32,
        s1: *mut f32,
        s2: *mut f32,
    );
    pub fn pf_expert_iq4xs_scratch(ne00: i64, nrows: i64) -> usize;
    /// 8-token SMMLA tiles for raw IQ4_XS expert matrices.
    pub fn pf_expert_iq4xs_rows(
        ne00: i64,
        vx: *const u8,
        nrows: i64,
        xc: *const i8,
        xd: *const f32,
        ngroups: i64,
        s: *const *mut f32,
        scratch: *mut c_void,
    );
    /// 1..=4-lane verify GEMV for raw IQ4_XS expert matrices (unpacks weights once).
    pub fn pf_expert_iq4xs_vl(
        ne00: i64,
        vx: *const u8,
        nrows: i64,
        vy: *const *const u8,
        s: *const *mut f32,
        nl: c_int,
    );
    /// Lossless sidecar transcoder: IQ4_XS (kind=0), IQ3_S (kind=1), IQ3_XXS (kind=2) -> block_lut4 (140 B/256).
    pub fn pf_lut4_transcode_rows(
        kind: c_int,
        ne00: i64,
        nrows: i64,
        src: *const u8,
        dst: *mut u8,
    ) -> c_int;
    pub fn pf_expert_lut4_scratch(ne00: i64, nrows: i64) -> usize;
    /// 8-token SMMLA tiles for transcoded block_lut4 expert matrices.
    pub fn pf_expert_lut4_rows(
        kind: c_int,
        ne00: i64,
        vx: *const u8,
        nrows: i64,
        xc: *const i8,
        xd: *const f32,
        ngroups: i64,
        s: *const *mut f32,
        scratch: *mut c_void,
    );
    /// 1..=8-lane verify GEMV/SMMLA for transcoded block_lut4 expert matrices (zero dead-lane padding).
    pub fn pf_expert_lut4_vl(
        kind: c_int,
        ne00: i64,
        vx: *const u8,
        nrows: i64,
        vy: *const *const u8,
        s: *const *mut f32,
        nl: c_int,
    );
    /// Paired gate+up multi-lane GEMV/SMMLA sharing one L1D-resident `xp_buf` activation interleave.
    pub fn pf_expert_lut4_vl_gate_up(
        kind: c_int,
        ne00: i64,
        vx_gate: *const u8,
        vx_up: *const u8,
        nrows: i64,
        vy: *const *const u8,
        s_gate: *const *mut f32,
        s_up: *const *mut f32,
        nl: c_int,
    );
}

/// Weight quant types present in the Flash GGUF (ggml type ids).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W {
    F32,
    Bf16,
    Q5_0,
    Q5_1,
    Iq2Xxs,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Iq2S,
    Iq3Xxs,
    Iq3S,
    Iq4Xs,
    Iq4Nl,
    Q2_0,
}

impl W {
    pub fn from_ggml(t: u32) -> Option<W> {
        Some(match t {
            0 => W::F32,
            30 => W::Bf16,
            6 => W::Q5_0,
            7 => W::Q5_1,
            16 => W::Iq2Xxs,
            8 => W::Q8_0,
            10 => W::Q2K,
            11 => W::Q3K,
            12 => W::Q4K,
            13 => W::Q5K,
            14 => W::Q6K,
            22 => W::Iq2S,
            18 => W::Iq3Xxs,
            21 => W::Iq3S,
            23 => W::Iq4Xs,
            20 => W::Iq4Nl,
            42 => W::Q2_0,
            _ => return None,
        })
    }
    pub fn ggml_type(self) -> i32 {
        match self {
            W::F32 => 0,
            W::Bf16 => 30,
            W::Q5_0 => 6,
            W::Q5_1 => 7,
            W::Iq2Xxs => 16,
            W::Q8_0 => 8,
            W::Q2K => 10,
            W::Q3K => 11,
            W::Q4K => 12,
            W::Q5K => 13,
            W::Q6K => 14,
            W::Iq2S => 22,
            W::Iq3Xxs => 18,
            W::Iq3S => 21,
            W::Iq4Xs => 23,
            W::Iq4Nl => 20,
            W::Q2_0 => 42,
        }
    }
    /// (block elements, block bytes)
    pub fn block(self) -> (usize, usize) {
        match self {
            W::F32 => (1, 4),
            W::Bf16 => (1, 2),
            W::Q5_0 => (32, 22),
            W::Q5_1 => (32, 24),
            W::Iq2Xxs => (256, 66),
            W::Q8_0 => (32, 34),
            W::Q2K => (256, 84),
            W::Q3K => (256, 110),
            W::Q4K => (256, 144),
            W::Q5K => (256, 176),
            W::Q6K => (256, 210),
            W::Iq2S => (256, 82),
            W::Iq3Xxs => (256, 98),
            W::Iq3S => (256, 110),
            W::Iq4Xs => (256, 136),
            W::Iq4Nl => (32, 18),
            W::Q2_0 => (64, 18),
        }
    }
    #[expect(clippy::manual_is_multiple_of)]
    pub fn row_bytes(self, k: usize) -> usize {
        let (qk, bb) = self.block();
        assert!(k % qk == 0, "{self:?}: k={k} not a multiple of {qk}");
        k / qk * bb
    }
    /// Activation format of the vec_dot for standalone kernels. Q5_1 uses Q8_1 only available
    /// through the graph and stream, which query ggml directly.
    pub fn act(self) -> Option<kernels_sys::ActType> {
        use kernels_sys::ActType::*;
        match self {
            W::Iq2Xxs
            | W::Q2K
            | W::Q3K
            | W::Q4K
            | W::Q5K
            | W::Q6K
            | W::Iq2S
            | W::Iq3Xxs
            | W::Iq3S
            | W::Iq4Xs => Some(Q8K),
            W::Q5_0 | W::Q8_0 | W::Iq4Nl | W::Q2_0 => Some(Q8_0),
            W::F32 | W::Bf16 | W::Q5_1 => None,
        }
    }
    pub fn vec_dot(self) -> Option<VecDot> {
        Some(match self {
            W::Q6K => oxf_vec_dot_q6_K_q8_K,
            W::Q8_0 => oxf_vec_dot_q8_0_q8_0,
            W::Iq2S => oxf_vec_dot_iq2_s_q8_K,
            W::Iq3Xxs => oxf_vec_dot_iq3_xxs_q8_K,
            W::Iq4Xs => oxf_vec_dot_iq4_xs_q8_K,
            W::Iq4Nl => oxf_vec_dot_iq4_nl_q8_0,
            W::Q2_0 => oxf_vec_dot_q2_0_q8_0,
            W::F32
            | W::Bf16
            | W::Q5_0
            | W::Q5_1
            | W::Iq2Xxs
            | W::Q2K
            | W::Q3K
            | W::Q4K
            | W::Q5K
            | W::Iq3S => return None,
        })
    }
    /// The R4 layout exists for this type (gate/up expert slices only).
    pub fn r4(self) -> Option<c_int> {
        match self {
            W::Iq2S => Some(GGML_TYPE_IQ2_S),
            W::Iq3Xxs => Some(GGML_TYPE_IQ3_XXS),
            W::Iq3S => Some(GGML_TYPE_IQ3_S),
            _ => None,
        }
    }
}

/// Rows `[r0, r1)` of a row-major quantised matrix (`k` weights per row) times one activation
/// vector `act` (already quantised to `w.act()`), written to `out[r - r0]`.
///
/// # Safety
/// `base` must point at the matrix's row 0 and the rows must exist; `act` must hold
/// `w.act().bytes(k)` bytes; `out` must hold `r1 - r0` floats.
#[inline]
pub unsafe fn gemv_vecdot(
    w: W,
    base: *const u8,
    k: usize,
    r0: usize,
    r1: usize,
    act: *const u8,
    out: *mut f32,
) {
    let rb = w.row_bytes(k);
    let f = w.vec_dot().expect("quantised type");
    for r in r0..r1 {
        f(
            k as c_int,
            out.add(r - r0),
            0,
            base.add(r * rb),
            0,
            act,
            0,
            1,
        );
    }
}

/// R4 gemv over rows `[r0, r1)` (both multiples of 4) of an R4-encoded slice.
///
/// # Safety
/// As [`gemv_vecdot`]; the slice must have been transformed by `slice_to_r4`.
#[inline]
#[expect(clippy::manual_is_multiple_of, clippy::too_many_arguments)]
pub unsafe fn gemv_r4(
    ty: c_int,
    w: W,
    base: *const u8,
    k: usize,
    r0: usize,
    r1: usize,
    act: *const u8,
    out: *mut f32,
) {
    debug_assert!(r0 % 4 == 0 && r1 % 4 == 0);
    let rb = w.row_bytes(k);
    ggml_cpu_expert_r4_gemv(ty, k as i64, out, base.add(r0 * rb), act, (r1 - r0) as i64);
}

/// f32 rows `[r0, r1)` of a row-major f32 matrix times x.
///
/// # Safety
/// `base` must hold the rows.
#[inline]
pub unsafe fn gemv_f32(
    base: *const f32,
    k: usize,
    r0: usize,
    r1: usize,
    x: &[f32],
    out: &mut [f32],
) {
    for r in r0..r1 {
        out[r - r0] = kernels_sys::ffi::oxe_vec_dot_f32(k as c_int, base.add(r * k), x.as_ptr());
    }
}

/// bf16 rows `[r0, r1)` times x (bf16 = upper half of an f32).
///
/// # Safety
/// `base` must hold the rows.
#[inline]
#[expect(clippy::chunks_exact_to_as_chunks)]
pub unsafe fn gemv_bf16(
    base: *const u16,
    k: usize,
    r0: usize,
    r1: usize,
    x: &[f32],
    out: &mut [f32],
) {
    for r in r0..r1 {
        let row = std::slice::from_raw_parts(base.add(r * k), k);
        let mut acc = [0f32; 8];
        for (c, xs) in row.chunks_exact(8).zip(x.chunks_exact(8)) {
            for j in 0..8 {
                acc[j] += f32::from_bits((c[j] as u32) << 16) * xs[j];
            }
        }
        out[r - r0] = acc.iter().sum();
    }
}

pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h as u32) & 0x8000) << 16;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            // subnormal
            let mut e2 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            s | (e2 << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 {
        s | 0x7f80_0000 | (m << 13)
    } else {
        s | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

pub(crate) const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Dequantise IQ4_NL blocks (18 B: fp16 d, 16 nibble bytes; low nibbles = weights 0-15,
/// high nibbles = 16-31, as ggml's dequantize_row_iq4_nl).
#[expect(clippy::chunks_exact_to_as_chunks)]
pub fn dequant_iq4_nl(src: &[u8], out: &mut [f32]) {
    for (b, o) in src.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
        let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        for j in 0..16 {
            o[j] = d * KVALUES_IQ4NL[(b[2 + j] & 0xf) as usize] as f32;
            o[j + 16] = d * KVALUES_IQ4NL[(b[2 + j] >> 4) as usize] as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const UNSLOTH: [(u32, W, usize, usize); 3] = [
        (6, W::Q5_0, 32, 22),
        (7, W::Q5_1, 32, 24),
        (16, W::Iq2Xxs, 256, 66),
    ];

    #[test]
    fn unsloth_block_layouts() {
        for (id, w, n, b) in UNSLOTH {
            assert_eq!(W::from_ggml(id), Some(w));
            assert_eq!(w.ggml_type(), id as i32);
            assert_eq!(w.block(), (n, b));
            assert_eq!(w.row_bytes(2560), 2560 / n * b);
            assert!(w.r4().is_none());
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn unsloth_ggml_row_and_dequantized_dot() {
        use crate::stream::{fg_from_float, fg_row_size, fg_vec_dot, fg_vec_dot_type};
        for (_, w, n, b) in UNSLOTH {
            let ty = w.ggml_type();
            // Unit FP16 scale, zero codes: Q5_0 gives -16, Q5_1 with
            // minimum 1 gives 1, IQ2_XXS grid zero gives 8 * 0.125.
            let mut block = [0u16; 33];
            block[0] = 0x3c00;
            if w == W::Q5_1 {
                block[1] = 0x3c00;
            }
            let mut act = [0u32; 80];
            let mut dot = 0.;
            // SAFETY: one complete aligned block and one activation row,
            // with both lengths checked against the linked ggml traits.
            unsafe {
                assert_eq!(fg_row_size(ty, n as i64), b);
                let vdt = fg_vec_dot_type(ty);
                assert_eq!(
                    vdt,
                    match w {
                        W::Q5_0 => 8,
                        W::Q5_1 => 9,
                        _ => 15,
                    }
                );
                assert!(fg_row_size(vdt, n as i64) <= std::mem::size_of_val(&act));
                fg_from_float(vdt, [1f32; 256].as_ptr(), act.as_mut_ptr().cast(), n as i64);
                fg_vec_dot(
                    ty,
                    n as i32,
                    &mut dot,
                    block.as_ptr().cast(),
                    act.as_ptr().cast(),
                );
            }
            let expected = n as f32 * if w == W::Q5_0 { -16. } else { 1. };
            assert!((dot - expected).abs() < 0.5, "{w:?}: {dot}");
        }
    }

    #[test]
    fn f16_roundtrip_basics() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert!((f16_to_f32(0x0001) - 5.960464e-8).abs() < 1e-12);
    }
    /// R4 gemv through the crate's own FFI is bitwise equal to the NEON vec_dot on the file layout.
    #[test]
    #[cfg(target_arch = "aarch64")]
    fn r4_gemv_bitwise_vs_vec_dot() {
        for (w, d_off) in [(W::Iq2S, 0usize), (W::Iq3Xxs, 0usize)] {
            let (k, rows) = (2560usize, 64usize);
            let rb = w.row_bytes(k);
            let mut x = 0x1234_5678_9abc_def1u64;
            let mut m: Vec<u8> = (0..rows * rb)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    x as u8
                })
                .collect();
            // sane fp16 scale at the start of every block (d is the first field)
            let bb = w.block().1;
            for b in 0..rows * rb / bb {
                let h: u16 = 0x2000 + (b as u16 % 512);
                m[b * bb + d_off..b * bb + d_off + 2].copy_from_slice(&h.to_le_bytes());
            }
            let act_f: Vec<f32> = (0..k)
                .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
                .collect();
            let mut act = vec![0u8; kernels_sys::ActType::Q8K.bytes(k)];
            kernels_sys::quantize_act(kernels_sys::ActType::Q8K, &act_f, &mut act);
            let mut want = vec![0f32; rows];
            let mut got = vec![0f32; rows];
            unsafe {
                gemv_vecdot(w, m.as_ptr(), k, 0, rows, act.as_ptr(), want.as_mut_ptr());
                let t = w.r4().unwrap();
                assert!(ggml_cpu_expert_r4_slice_to_r4(
                    t,
                    m.as_mut_ptr(),
                    k as i64,
                    rows as i64
                ));
                gemv_r4(t, w, m.as_ptr(), k, 0, rows, act.as_ptr(), got.as_mut_ptr());
            }
            assert!(want.iter().all(|v| v.is_finite()));
            assert_eq!(
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{w:?}"
            );
        }
    }

    /// R4 gemm4 (4 tokens per call, i8mm) is bitwise equal to the NEON vec_dot per (row, token).
    #[test]
    #[cfg(target_arch = "aarch64")]
    fn r4_gemm4_bitwise_vs_vec_dot() {
        assert!(
            unsafe { ggml_cpu_expert_r4_has_gemm() },
            "build without i8mm gemm"
        );
        for w in [W::Iq2S, W::Iq3Xxs] {
            let (k, rows) = (2560usize, 64usize);
            let rb = w.row_bytes(k);
            let mut x = 0x9e37_79b9_7f4a_7c15u64;
            let mut rnd = move || {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x
            };
            let mut m: Vec<u8> = (0..rows * rb).map(|_| rnd() as u8).collect();
            let bb = w.block().1;
            for b in 0..rows * rb / bb {
                let h: u16 = 0x2000 + (b as u16 % 512);
                m[b * bb..b * bb + 2].copy_from_slice(&h.to_le_bytes());
            }
            let ab = kernels_sys::ActType::Q8K.bytes(k);
            let mut acts = vec![0u8; 4 * ab];
            for t in 0..4 {
                let f: Vec<f32> = (0..k)
                    .map(|_| ((rnd() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0)
                    .collect();
                kernels_sys::quantize_act(
                    kernels_sys::ActType::Q8K,
                    &f,
                    &mut acts[t * ab..(t + 1) * ab],
                );
            }
            let mut want = vec![0f32; 4 * rows];
            for t in 0..4 {
                unsafe {
                    gemv_vecdot(
                        w,
                        m.as_ptr(),
                        k,
                        0,
                        rows,
                        acts[t * ab..].as_ptr(),
                        want[t * rows..].as_mut_ptr(),
                    )
                };
            }
            let ty = w.r4().unwrap();
            assert!(unsafe {
                ggml_cpu_expert_r4_slice_to_r4(ty, m.as_mut_ptr(), k as i64, rows as i64)
            });
            let mut got = vec![0f32; 4 * rows];
            // two calls of 16 + 48 rows at the row offsets the stream op uses
            for (r0, r1) in [(0usize, 16usize), (16, 64)] {
                let s: [*mut f32; 4] =
                    std::array::from_fn(|t| unsafe { got.as_mut_ptr().add(t * rows + r0) });
                let vy: [*const u8; 4] = std::array::from_fn(|t| acts[t * ab..].as_ptr());
                unsafe {
                    ggml_cpu_expert_r4_gemm4(
                        ty,
                        k as i64,
                        s.as_ptr(),
                        m.as_ptr().add(r0 * rb),
                        vy.as_ptr(),
                        (r1 - r0) as i64,
                    )
                };
            }
            assert!(want.iter().all(|v| v.is_finite() && *v != 0.0));
            assert_eq!(
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{w:?}"
            );
        }
    }

    /// PREFILL: the 8-token tile paths (IQ2_S, IQ3_XXS) are bitwise equal to the NEON vec_dot per (row, token), incl. partial groups.
    #[test]
    #[cfg(target_arch = "aarch64")]
    fn pf_expert_rows_bitwise() {
        for w in [W::Iq2S, W::Iq3Xxs] {
            pf_rows_case(w);
        }
    }

    #[cfg(target_arch = "aarch64")]
    fn pf_rows_case(w: W) {
        let (k, rows, nt) = (2560usize, 64usize, 19usize);
        let rb = w.row_bytes(k);
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut m: Vec<u8> = (0..rows * rb).map(|_| rnd() as u8).collect();
        let bb = w.block().1;
        for b in 0..rows * rb / bb {
            let h: u16 = 0x2000 + (b as u16 % 512);
            m[b * bb..b * bb + 2].copy_from_slice(&h.to_le_bytes());
        }
        let ab = kernels_sys::ActType::Q8K.bytes(k);
        let mut acts = vec![0u8; nt * ab];
        for t in 0..nt {
            let mag = if t == 3 {
                0.0
            } else if t % 5 == 1 {
                250.0
            } else {
                1.0
            };
            let f: Vec<f32> = (0..k)
                .map(|_| (((rnd() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * mag)
                .collect();
            kernels_sys::quantize_act(
                kernels_sys::ActType::Q8K,
                &f,
                &mut acts[t * ab..(t + 1) * ab],
            );
        }
        let mut want = vec![0f32; nt * rows];
        for t in 0..nt {
            unsafe {
                gemv_vecdot(
                    w,
                    m.as_ptr(),
                    k,
                    0,
                    rows,
                    acts[t * ab..].as_ptr(),
                    want[t * rows..].as_mut_ptr(),
                )
            };
        }
        assert!(unsafe {
            ggml_cpu_expert_r4_slice_to_r4(w.r4().unwrap(), m.as_mut_ptr(), k as i64, rows as i64)
        });
        let ng = nt.div_ceil(8);
        let mut xc = vec![0i8; ng * k * 8];
        let mut xd = vec![0f32; ng * (k / 256) * 8];
        for g in 0..ng {
            let n = (nt - g * 8).min(8);
            let vy: [*const u8; 8] = std::array::from_fn(|t| {
                if t < n {
                    acts[(g * 8 + t) * ab..].as_ptr()
                } else {
                    std::ptr::null()
                }
            });
            unsafe {
                pf_expert_pack_x8(
                    k as i64,
                    n as c_int,
                    vy.as_ptr(),
                    xc[g * k * 8..].as_mut_ptr(),
                    xd[g * (k / 256) * 8..].as_mut_ptr(),
                )
            };
        }
        let mut got = vec![0f32; nt * rows];
        // two calls of 32 rows at the row offsets the stream op uses
        for r0 in [0usize, 32] {
            let n = 32usize;
            let iq2 = w == W::Iq2S;
            let mut scratch = vec![
                0u32;
                unsafe {
                    if iq2 {
                        pf_expert_iq2s_scratch(k as i64, n as i64)
                    } else {
                        pf_expert_iq3_scratch(k as i64, n as i64)
                    }
                }
                .div_ceil(4)
            ];
            let s: Vec<*mut f32> = (0..ng * 8)
                .map(|t| {
                    if t < nt {
                        unsafe { got.as_mut_ptr().add(t * rows + r0) }
                    } else {
                        std::ptr::null_mut()
                    }
                })
                .collect();
            let f = if iq2 {
                pf_expert_iq2s_rows
            } else {
                pf_expert_iq3_rows
            };
            unsafe {
                f(
                    k as i64,
                    m.as_ptr().add(r0 * rb),
                    n as i64,
                    xc.as_ptr(),
                    xd.as_ptr(),
                    ng as i64,
                    s.as_ptr(),
                    scratch.as_mut_ptr() as *mut c_void,
                )
            };
        }
        assert!(want
            .iter()
            .enumerate()
            .all(|(i, v)| v.is_finite() && (*v != 0.0 || i / rows == 3)));
        assert_eq!(
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{w:?}"
        );
    }

    /// PREFILL: the 8-token IQ4_NL down tile is bitwise equal to the NEON vec_dot per (row, token).
    #[test]
    #[cfg(target_arch = "aarch64")]
    fn pf_expert_down_bitwise() {
        let w = W::Iq4Nl;
        let (k, rows, nt) = (640usize, 96usize, 21usize);
        let rb = w.row_bytes(k);
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut m: Vec<u8> = (0..rows * rb).map(|_| rnd() as u8).collect();
        let bb = w.block().1;
        for b in 0..rows * rb / bb {
            let h: u16 = 0x2000 + (b as u16 % 512);
            m[b * bb..b * bb + 2].copy_from_slice(&h.to_le_bytes());
        }
        let ab = kernels_sys::ActType::Q8_0.bytes(k);
        let mut acts = vec![0u8; nt * ab];
        for t in 0..nt {
            let mag = if t == 3 {
                0.0
            } else if t % 5 == 1 {
                250.0
            } else {
                1.0
            };
            let f: Vec<f32> = (0..k)
                .map(|_| (((rnd() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * mag)
                .collect();
            kernels_sys::quantize_act(
                kernels_sys::ActType::Q8_0,
                &f,
                &mut acts[t * ab..(t + 1) * ab],
            );
        }
        let mut want = vec![0f32; nt * rows];
        for t in 0..nt {
            unsafe {
                gemv_vecdot(
                    w,
                    m.as_ptr(),
                    k,
                    0,
                    rows,
                    acts[t * ab..].as_ptr(),
                    want[t * rows..].as_mut_ptr(),
                )
            };
        }
        let ng = nt.div_ceil(8);
        let mut xc = vec![0i8; ng * k * 8];
        let mut xd = vec![0f32; ng * (k / 32) * 8];
        for g in 0..ng {
            let n = (nt - g * 8).min(8);
            let vy: [*const u8; 8] = std::array::from_fn(|t| {
                if t < n {
                    acts[(g * 8 + t) * ab..].as_ptr()
                } else {
                    std::ptr::null()
                }
            });
            unsafe {
                pf_expert_pack_x8_q8_0(
                    k as i64,
                    n as c_int,
                    vy.as_ptr(),
                    xc[g * k * 8..].as_mut_ptr(),
                    xd[g * (k / 32) * 8..].as_mut_ptr(),
                )
            };
        }
        let mut got = vec![0f32; nt * rows];
        for r0 in [0usize, 32, 64] {
            let n = 32usize;
            let mut scratch =
                vec![0u32; unsafe { pf_expert_iq4nl_scratch(k as i64, n as i64) }.div_ceil(4)];
            let s: Vec<*mut f32> = (0..ng * 8)
                .map(|t| {
                    if t < nt {
                        unsafe { got.as_mut_ptr().add(t * rows + r0) }
                    } else {
                        std::ptr::null_mut()
                    }
                })
                .collect();
            unsafe {
                pf_expert_iq4nl_rows(
                    k as i64,
                    m.as_ptr().add(r0 * rb),
                    n as i64,
                    xc.as_ptr(),
                    xd.as_ptr(),
                    ng as i64,
                    s.as_ptr(),
                    scratch.as_mut_ptr() as *mut c_void,
                )
            };
        }
        assert!(want
            .iter()
            .enumerate()
            .all(|(i, v)| v.is_finite() && (*v != 0.0 || i / rows == 3)));
        assert_eq!(
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn iq3s_r4_and_pf_bitwise() {
        let mut s = 0x7319_AB45_2211_9981u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let k = 512usize;
        let rows = 64usize;
        let nt = 19usize;
        let rb = W::Iq3S.row_bytes(k);
        let nb = k / 256;
        let mut raw = vec![0u8; rows * rb];
        for r in 0..rows {
            for b in 0..nb {
                let blk = &mut raw[r * rb + b * 110..r * rb + (b + 1) * 110];
                for x in blk.iter_mut() {
                    *x = next() as u8;
                }
                // finite non-zero fp16 d (exponent in 10..20)
                let sign = (next() & 1) as u16;
                let exp = (10 + (next() % 10)) as u16;
                let mant = (next() & 0x3ff) as u16;
                let h = (sign << 15) | (exp << 10) | mant;
                blk[0..2].copy_from_slice(&h.to_le_bytes());
            }
        }
        let ab = kernels_sys::ActType::Q8K.bytes(k);
        let mut acts = vec![0u8; nt * ab];
        let mut xf = vec![0f32; k];
        for t in 0..nt {
            for v in &mut xf {
                *v = ((next() as i32) as f32) * (1.0 / 2147483648.0);
            }
            unsafe {
                kernels_sys::quantize_row_raw(
                    kernels_sys::ActType::Q8K,
                    xf.as_ptr(),
                    acts[t * ab..].as_mut_ptr(),
                    k,
                )
            };
        }
        // Reference: production ggml_vec_dot_iq3_s_q8_K via fg_vec_dot
        let mut want = vec![0f32; nt * rows];
        for t in 0..nt {
            for r in 0..rows {
                let mut v = 0f32;
                unsafe {
                    crate::stream::fg_vec_dot(
                        GGML_TYPE_IQ3_S,
                        k as c_int,
                        &mut v,
                        raw.as_ptr().add(r * rb) as *const c_void,
                        acts.as_ptr().add(t * ab) as *const c_void,
                    );
                }
                want[t * rows + r] = v;
            }
        }
        // R4 transform + gemv + gemm4 + pf_expert_iq3s_rows
        let mut r4 = raw.clone();
        assert!(unsafe {
            ggml_cpu_expert_r4_slice_to_r4(GGML_TYPE_IQ3_S, r4.as_mut_ptr(), k as i64, rows as i64)
        });
        let mut got_gemv = vec![0f32; nt * rows];
        for t in 0..nt {
            unsafe {
                ggml_cpu_expert_r4_gemv(
                    GGML_TYPE_IQ3_S,
                    k as i64,
                    got_gemv[t * rows..].as_mut_ptr(),
                    r4.as_ptr(),
                    acts[t * ab..].as_ptr(),
                    rows as i64,
                );
            }
        }
        assert_eq!(
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            got_gemv.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "IQ3_S R4 gemv must be bitwise equal to production ggml_vec_dot_iq3_s_q8_K"
        );
        // gemm4 on first 4 tokens
        let mut got4 = [
            vec![0f32; rows],
            vec![0f32; rows],
            vec![0f32; rows],
            vec![0f32; rows],
        ];
        let s4: [*mut f32; 4] = std::array::from_fn(|t| got4[t].as_mut_ptr());
        let y4: [*const u8; 4] = std::array::from_fn(|t| acts[t * ab..].as_ptr());
        unsafe {
            ggml_cpu_expert_r4_gemm4(
                GGML_TYPE_IQ3_S,
                k as i64,
                s4.as_ptr(),
                r4.as_ptr(),
                y4.as_ptr(),
                rows as i64,
            );
        }
        for t in 0..4 {
            assert_eq!(
                want[t * rows..(t + 1) * rows]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                got4[t].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "IQ3_S R4 gemm4 token {t} must be bitwise equal"
            );
        }
        // pf_expert_iq3s_vl1 on token 0
        let mut got1 = vec![0f32; rows];
        unsafe {
            pf_expert_iq3s_vl1(
                k as i64,
                r4.as_ptr(),
                rows as i64,
                acts[0..].as_ptr(),
                got1.as_mut_ptr(),
            );
        }
        assert_eq!(
            want[..rows].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            got1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "IQ3_S R4 pf_expert_iq3s_vl1 must be bitwise equal"
        );
        // pf_expert_iq3s_vl2 on first 2 tokens
        let mut got2 = [vec![0f32; rows], vec![0f32; rows]];
        unsafe {
            pf_expert_iq3s_vl2(
                k as i64,
                r4.as_ptr(),
                rows as i64,
                acts[0..].as_ptr(),
                acts[ab..].as_ptr(),
                got2[0].as_mut_ptr(),
                got2[1].as_mut_ptr(),
            );
        }
        for t in 0..2 {
            assert_eq!(
                want[t * rows..(t + 1) * rows]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                got2[t].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "IQ3_S R4 pf_expert_iq3s_vl2 token {t} must be bitwise equal"
            );
        }
        // pf_expert_iq3s_vl3 on first 3 tokens
        let mut got3 = [vec![0f32; rows], vec![0f32; rows], vec![0f32; rows]];
        unsafe {
            pf_expert_iq3s_vl3(
                k as i64,
                r4.as_ptr(),
                rows as i64,
                acts[0..].as_ptr(),
                acts[ab..].as_ptr(),
                acts[2 * ab..].as_ptr(),
                got3[0].as_mut_ptr(),
                got3[1].as_mut_ptr(),
                got3[2].as_mut_ptr(),
            );
        }
        for t in 0..3 {
            assert_eq!(
                want[t * rows..(t + 1) * rows]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                got3[t].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "IQ3_S R4 pf_expert_iq3s_vl3 token {t} must be bitwise equal"
            );
        }
        // pf_expert_iq3s_rows on all 19 tokens
        let ng = nt.div_ceil(8);
        let mut xc = vec![0i8; ng * k * 8];
        let mut xd = vec![0f32; ng * nb * 8];
        for g in 0..ng {
            let n = (nt - g * 8).min(8);
            let vy: [*const u8; 8] = std::array::from_fn(|t| {
                if t < n {
                    acts[(g * 8 + t) * ab..].as_ptr()
                } else {
                    std::ptr::null()
                }
            });
            unsafe {
                pf_expert_pack_x8(
                    k as i64,
                    n as c_int,
                    vy.as_ptr(),
                    xc[g * k * 8..].as_mut_ptr(),
                    xd[g * nb * 8..].as_mut_ptr(),
                );
            }
        }
        let mut got_pf = vec![0f32; nt * rows];
        let mut scratch =
            vec![0u32; unsafe { pf_expert_iq3s_scratch(k as i64, rows as i64) }.div_ceil(4)];
        let sp: Vec<*mut f32> = (0..ng * 8)
            .map(|t| {
                if t < nt {
                    unsafe { got_pf.as_mut_ptr().add(t * rows) }
                } else {
                    std::ptr::null_mut()
                }
            })
            .collect();
        unsafe {
            pf_expert_iq3s_rows(
                k as i64,
                r4.as_ptr(),
                rows as i64,
                xc.as_ptr(),
                xd.as_ptr(),
                ng as i64,
                sp.as_ptr(),
                scratch.as_mut_ptr() as *mut c_void,
            );
        }
        assert!(want.iter().all(|v| v.is_finite() && *v != 0.0));
        assert_eq!(
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            got_pf.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "IQ3_S pf_expert_iq3s_rows must be bitwise equal to production ggml_vec_dot_iq3_s_q8_K"
        );
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn iq4xs_single_group_bits() {
        let mut seed = 13u32;
        let mut draw = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        for k in [256usize, 512, 2048] {
            let nb = k / 256;
            let rows = 12;
            let mut w: Vec<u8> = (0..rows * nb * 136).map(|_| draw()).collect();
            for (i, b) in w.as_chunks_mut::<136>().0.iter_mut().enumerate() {
                b[..2]
                    .copy_from_slice(&[0x3400u16, 0x8000, 1, 0xb555, 0x7bff][i % 5].to_le_bytes());
                if i % 3 != 0 {
                    b[2..8].fill(if i % 3 == 1 { 0 } else { 255 });
                }
            }
            let mut x = vec![0u8; 8 * nb * 292];
            for (i, b) in x.as_chunks_mut::<292>().0.iter_mut().enumerate() {
                b[..4].copy_from_slice(&[0.0f32, -0.125, 1.0, 0.03125][i % 4].to_le_bytes());
                b[4..260].fill_with(&mut draw);
            }
            let mut xc = vec![0i8; 8 * k];
            let mut xd = vec![0f32; 8 * nb];
            let mut scratch =
                vec![0u32; unsafe { pf_expert_iq4xs_scratch(k as i64, rows as i64) }.div_ceil(4)];
            let inputs: [_; 8] = std::array::from_fn(|t| x[t * nb * 292..].as_ptr());
            let mut got = vec![0f32; 8 * rows];
            let outputs: [_; 8] = std::array::from_fn(|t| got[t * rows..].as_mut_ptr());
            // SAFETY: complete IQ4_XS and Q8_K rows, eight output slices and sized scratch.
            unsafe {
                pf_expert_pack_x8(
                    k as i64,
                    8,
                    inputs.as_ptr(),
                    xc.as_mut_ptr(),
                    xd.as_mut_ptr(),
                );
                pf_expert_iq4xs_rows(
                    k as i64,
                    w.as_ptr(),
                    rows as i64,
                    xc.as_ptr(),
                    xd.as_ptr(),
                    1,
                    outputs.as_ptr(),
                    scratch.as_mut_ptr().cast(),
                );
            }
            for (t, &input) in inputs.iter().enumerate() {
                let mut single = [0f32; 12];
                // SAFETY: one complete Q8_K row and one destination for all 12 weights.
                unsafe {
                    pf_expert_iq4xs_vl(
                        k as i64,
                        w.as_ptr(),
                        rows as i64,
                        &input,
                        &single.as_mut_ptr(),
                        1,
                    );
                }
                for r in 0..rows {
                    let mut want = 0f32;
                    // SAFETY: one complete pair of rows and one output float.
                    unsafe {
                        oxf_vec_dot_iq4_xs_q8_K(
                            k as c_int,
                            &mut want,
                            0,
                            w[r * nb * 136..].as_ptr(),
                            0,
                            input,
                            0,
                            1,
                        );
                    }
                    assert_eq!(single[r].to_bits(), want.to_bits());
                    assert_eq!(got[t * rows + r].to_bits(), want.to_bits());
                }
            }
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn iq4xs_vl_and_pf_bitwise() {
        let k = 2048usize;
        let rows = 32usize;
        let nt = 19usize;
        let rb = W::Iq4Xs.row_bytes(k);
        let nb = k / 256;
        let mut s = 0x3c6e_f372_fe94_f82bu64;
        let next = |st: &mut u64| {
            *st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *st
        };
        let mut raw = vec![0u8; rows * rb];
        for b in &mut raw {
            *b = (next(&mut s) >> 56) as u8;
        }
        // Exercise signed, subnormal and zero scales as well as both
        // extremes of the six-bit sub-block scales.
        for r in 0..rows {
            for b in 0..nb {
                let off = r * rb + b * 136;
                let d = [0x3400u16, 0xb555, 0x0001, 0x8000, 0x7bff][(r + b) % 5];
                raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                if b < 2 {
                    raw[off + 2..off + 8].fill(if b == 0 { 0 } else { 255 });
                }
            }
        }
        let act_rb = kernels_sys::ActType::Q8K.bytes(k);
        let mut acts = vec![0u8; nt * act_rb];
        let mut xf = vec![0f32; k];
        for t in 0..nt {
            for v in &mut xf {
                *v = ((next(&mut s) >> 40) as f32) * (2.0 / 16_777_216.0) - 1.0;
            }
            unsafe {
                kernels_sys::quantize_row_raw(
                    kernels_sys::ActType::Q8K,
                    xf.as_ptr(),
                    acts[t * act_rb..].as_mut_ptr(),
                    k,
                );
            }
        }
        // Reference: production oxf_vec_dot_iq4_xs_q8_K per (token, row)
        let mut want = vec![0f32; nt * rows];
        for t in 0..nt {
            for r in 0..rows {
                unsafe {
                    oxf_vec_dot_iq4_xs_q8_K(
                        k as c_int,
                        want.as_mut_ptr().add(t * rows + r),
                        0,
                        raw[r * rb..].as_ptr(),
                        0,
                        acts[t * act_rb..].as_ptr(),
                        0,
                        1,
                    );
                }
            }
        }
        assert!(want.iter().all(|v| v.is_finite() && *v != 0.0));

        // Check pf_expert_iq4xs_vl for nl = 1, 2, 3, 4
        for nl in 1..=4usize {
            let mut got = vec![0f32; nl * rows];
            let vy: Vec<*const u8> = (0..nl).map(|t| acts[t * act_rb..].as_ptr()).collect();
            let sp: Vec<*mut f32> = (0..nl)
                .map(|t| unsafe { got.as_mut_ptr().add(t * rows) })
                .collect();
            unsafe {
                pf_expert_iq4xs_vl(
                    k as i64,
                    raw.as_ptr(),
                    rows as i64,
                    vy.as_ptr(),
                    sp.as_ptr(),
                    nl as c_int,
                );
            }
            assert_eq!(
                want[..nl * rows]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "IQ4_XS pf_expert_iq4xs_vl(nl={nl}) must be bitwise equal to oxf_vec_dot_iq4_xs_q8_K"
            );
        }

        // Check pf_expert_iq4xs_rows on all 19 tokens
        let ng = nt.div_ceil(8);
        let mut xc = vec![0i8; ng * k * 8];
        let mut xd = vec![0f32; ng * nb * 8];
        for g in 0..ng {
            let n = (nt - g * 8).min(8);
            let vy: [*const u8; 8] = std::array::from_fn(|j| {
                if j < n {
                    acts[(g * 8 + j) * act_rb..].as_ptr()
                } else {
                    std::ptr::null()
                }
            });
            unsafe {
                pf_expert_pack_x8(
                    k as i64,
                    n as c_int,
                    vy.as_ptr(),
                    xc[g * k * 8..].as_mut_ptr(),
                    xd[g * nb * 8..].as_mut_ptr(),
                );
            }
        }
        let mut scratch =
            vec![0u32; unsafe { pf_expert_iq4xs_scratch(k as i64, rows as i64) }.div_ceil(4)];
        let mut got_pf = vec![0f32; nt * rows];
        let sp: Vec<*mut f32> = (0..ng * 8)
            .map(|t| {
                if t < nt {
                    unsafe { got_pf.as_mut_ptr().add(t * rows) }
                } else {
                    std::ptr::null_mut()
                }
            })
            .collect();
        unsafe {
            pf_expert_iq4xs_rows(
                k as i64,
                raw.as_ptr(),
                rows as i64,
                xc.as_ptr(),
                xd.as_ptr(),
                ng as i64,
                sp.as_ptr(),
                scratch.as_mut_ptr() as *mut c_void,
            );
        }
        assert_eq!(
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            got_pf.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "IQ4_XS pf_expert_iq4xs_rows must be bitwise equal to oxf_vec_dot_iq4_xs_q8_K"
        );
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn iq4xs_verify_all_widths_and_edges_bitwise() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            s
        };
        for (k, nrows) in [
            (256usize, 1usize),
            (256, 3),
            (512, 4),
            (512, 7),
            (2048, 12),
            (4096, 8),
        ] {
            let nb = k / 256;
            let rb = W::Iq4Xs.row_bytes(k);
            let mut raw = vec![0u8; nrows * rb];
            for b in &mut raw {
                *b = (next() >> 56) as u8;
            }
            for r in 0..nrows {
                for b in 0..nb {
                    let off = r * rb + b * 136;
                    let d = [0x0000u16, 0x8000, 0x0001, 0x8001, 0x3400, 0xb555, 0x7bff]
                        [(r * 3 + b) % 7];
                    raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                }
            }
            let act_rb = kernels_sys::ActType::Q8K.bytes(k);
            let mut acts = vec![0u8; 16 * act_rb];
            for (t, chunk) in acts.chunks_exact_mut(act_rb).enumerate() {
                let d = [0.0f32, -0.0f32, f32::from_bits(1), -0.125, 0.03125, 1.0][t % 6];
                for b in 0..nb {
                    chunk[b * 292..b * 292 + 4].copy_from_slice(&d.to_le_bytes());
                    for byte in &mut chunk[b * 292 + 4..b * 292 + 260] {
                        *byte = (next() >> 56) as u8;
                    }
                }
            }
            let mut want = vec![0f32; 16 * nrows];
            for t in 0..16 {
                for r in 0..nrows {
                    // SAFETY: valid complete IQ4_XS row and Q8_K activation row.
                    unsafe {
                        oxf_vec_dot_iq4_xs_q8_K(
                            k as c_int,
                            want.as_mut_ptr().add(t * nrows + r),
                            0,
                            raw[r * rb..].as_ptr(),
                            0,
                            acts[t * act_rb..].as_ptr(),
                            0,
                            1,
                        );
                    }
                }
            }
            for nl in 1..=4usize {
                let mut got = vec![0f32; nl * nrows];
                let vy: Vec<*const u8> = (0..nl).map(|t| acts[t * act_rb..].as_ptr()).collect();
                let sp: Vec<*mut f32> = (0..nl)
                    .map(|t| unsafe { got.as_mut_ptr().add(t * nrows) })
                    .collect();
                // SAFETY: complete IQ4_XS rows, nl Q8_K activations, disjoint outputs.
                unsafe {
                    pf_expert_iq4xs_vl(
                        k as i64,
                        raw.as_ptr(),
                        nrows as i64,
                        vy.as_ptr(),
                        sp.as_ptr(),
                        nl as c_int,
                    );
                }
                for i in 0..nl * nrows {
                    assert_eq!(
                        got[i].to_bits(),
                        want[i].to_bits(),
                        "vl mismatch k={k} nrows={nrows} nl={nl} idx={i}"
                    );
                }
            }
            if nrows.is_multiple_of(4) {
                let mut xc = vec![0i8; 2 * k * 8];
                let mut xd = vec![0f32; 2 * nb * 8];
                let mut scratch = vec![
                    0u32;
                    unsafe { pf_expert_iq4xs_scratch(k as i64, nrows as i64) }
                        .div_ceil(4)
                ];
                for m in 1..=16usize {
                    let ng = m.div_ceil(8);
                    for g in 0..ng {
                        let n = (m - g * 8).min(8);
                        let vy: [*const u8; 8] = std::array::from_fn(|j| {
                            if j < n {
                                acts[(g * 8 + j) * act_rb..].as_ptr()
                            } else {
                                std::ptr::null()
                            }
                        });
                        // SAFETY: packed buffer sized for 2 groups of 8.
                        unsafe {
                            pf_expert_pack_x8(
                                k as i64,
                                n as c_int,
                                vy.as_ptr(),
                                xc[g * k * 8..].as_mut_ptr(),
                                xd[g * nb * 8..].as_mut_ptr(),
                            );
                        }
                    }
                    let mut got = vec![0f32; m * nrows];
                    let sp: Vec<*mut f32> = (0..ng * 8)
                        .map(|t| {
                            if t < m {
                                unsafe { got.as_mut_ptr().add(t * nrows) }
                            } else {
                                std::ptr::null_mut()
                            }
                        })
                        .collect();
                    // SAFETY: complete rows, packed inputs, and sized scratch.
                    unsafe {
                        pf_expert_iq4xs_rows(
                            k as i64,
                            raw.as_ptr(),
                            nrows as i64,
                            xc.as_ptr(),
                            xd.as_ptr(),
                            ng as i64,
                            sp.as_ptr(),
                            scratch.as_mut_ptr().cast(),
                        );
                    }
                    for i in 0..m * nrows {
                        assert_eq!(
                            got[i].to_bits(),
                            want[i].to_bits(),
                            "rows mismatch k={k} nrows={nrows} m={m} idx={i}"
                        );
                    }
                }
                let mut got = vec![0xdead_beefu32; 16 * nrows];
                let sp: Vec<*mut f32> = (0..16)
                    .map(|t| {
                        if matches!(t, 0 | 2 | 4 | 9 | 10) {
                            unsafe { (got.as_mut_ptr() as *mut f32).add(t * nrows) }
                        } else {
                            std::ptr::null_mut()
                        }
                    })
                    .collect();
                // SAFETY: non-null entries point to disjoint rows of `got`.
                unsafe {
                    pf_expert_iq4xs_rows(
                        k as i64,
                        raw.as_ptr(),
                        nrows as i64,
                        xc.as_ptr(),
                        xd.as_ptr(),
                        2,
                        sp.as_ptr(),
                        scratch.as_mut_ptr().cast(),
                    );
                }
                for t in 0..16 {
                    for r in 0..nrows {
                        if matches!(t, 0 | 2 | 4 | 9 | 10) {
                            assert_eq!(got[t * nrows + r], want[t * nrows + r].to_bits());
                        } else {
                            assert_eq!(got[t * nrows + r], 0xdead_beef);
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn lut4_transcode_and_kernels_match_ggml_exact() {
        let k = 512usize;
        let nb = k / 256;
        let rows = 16usize;
        let nt = 13usize;
        let act_rb = kernels_sys::ActType::Q8K.bytes(k);

        let mut st = 0x517cc1b727220a95u64;
        let mut next_u64 = || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        };

        let mut acts = vec![0u8; nt * act_rb];
        for t in 0..nt {
            let xf: Vec<f32> = (0..k)
                .map(|_| ((next_u64() >> 40) as f32 / 16777216.0 - 0.5) * 4.0)
                .collect();
            unsafe {
                kernels_sys::quantize_row_raw(
                    kernels_sys::ActType::Q8K,
                    xf.as_ptr(),
                    acts[t * act_rb..].as_mut_ptr(),
                    k,
                );
            }
        }

        let cases: [(c_int, W, &str); 3] = [
            (0, W::Iq4Xs, "IQ4_XS"),
            (1, W::Iq3S, "IQ3_S"),
            (2, W::Iq3Xxs, "IQ3_XXS"),
        ];
        for (kind, w, label) in cases {
            let raw_rb = w.row_bytes(k);
            let raw_blk = raw_rb / nb;
            let mut raw = vec![0u8; rows * raw_rb];
            for r in 0..rows {
                for b in 0..nb {
                    let blk = &mut raw[r * raw_rb + b * raw_blk..r * raw_rb + (b + 1) * raw_blk];
                    // Valid positive fp16 scale d (~0.01..0.05)
                    let d_bits: u16 = 0x2200 + ((next_u64() & 0x3ff) as u16);
                    blk[0] = (d_bits & 0xff) as u8;
                    blk[1] = (d_bits >> 8) as u8;
                    for byte in &mut blk[2..] {
                        *byte = (next_u64() & 0xff) as u8;
                    }
                }
            }

            let lut4_rb = nb * 140;
            let mut lut4 = vec![0u8; rows * lut4_rb];
            let rc = unsafe {
                pf_lut4_transcode_rows(kind, k as i64, rows as i64, raw.as_ptr(), lut4.as_mut_ptr())
            };
            assert_eq!(rc, 0, "{label}: pf_lut4_transcode_rows failed");

            // Reference: ggml vec_dot on raw GGUF blocks
            let mut want = vec![0f32; nt * rows];
            for t in 0..nt {
                for r in 0..rows {
                    let mut out = 0f32;
                    unsafe {
                        crate::stream::fg_vec_dot(
                            w.ggml_type(),
                            k as c_int,
                            &mut out,
                            raw[r * raw_rb..].as_ptr() as *const c_void,
                            acts[t * act_rb..].as_ptr() as *const c_void,
                        );
                    }
                    want[t * rows + r] = out;
                }
            }

            // Check pf_expert_lut4_vl for ALL nl = 1..=8
            let mut vl1_out = Vec::new();
            for nl in 1..=8usize {
                let mut got = vec![0f32; nl * rows];
                let vy: Vec<*const u8> = (0..nl).map(|t| acts[t * act_rb..].as_ptr()).collect();
                let sp: Vec<*mut f32> = (0..nl)
                    .map(|t| unsafe { got.as_mut_ptr().add(t * rows) })
                    .collect();
                unsafe {
                    pf_expert_lut4_vl(
                        kind,
                        k as i64,
                        lut4.as_ptr(),
                        rows as i64,
                        vy.as_ptr(),
                        sp.as_ptr(),
                        nl as c_int,
                    );
                }
                if nl == 1 {
                    vl1_out = got.clone();
                } else {
                    assert_eq!(
                        got[..rows].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        vl1_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "{label}: lut4_vl(nl={nl}) lane 0 must be bitwise equal to vl(nl=1)"
                    );
                }
                for idx in 0..nl * rows {
                    let diff = (got[idx] - want[idx]).abs();
                    let tol = if w == W::Iq3Xxs {
                        // ggml ARM NEON IQ3_XXS uses float accumulation inside sub-blocks (0.5f + scale),
                        // whereas generic & lut4 use exact int32 sub-block sum * 0.25f (diff <= 1e-5 relative).
                        1e-4 * want[idx].abs().max(1.0)
                    } else {
                        0.0
                    };
                    assert!(
                        diff <= tol,
                        "{label} nl={nl} idx={idx}: got {} vs want {} (diff {diff:e} > tol {tol:e})",
                        got[idx],
                        want[idx]
                    );
                }
            }

            // Check 8-token SMMLA prefill kernel pf_expert_lut4_rows bitwise == vl1..6
            let ng = nt.div_ceil(8);
            let mut xc = vec![0i8; ng * k * 8];
            let mut xd = vec![0f32; ng * nb * 8];
            for g in 0..ng {
                let n = (nt - g * 8).min(8);
                let vy: [*const u8; 8] = std::array::from_fn(|j| {
                    if j < n {
                        acts[(g * 8 + j) * act_rb..].as_ptr()
                    } else {
                        std::ptr::null()
                    }
                });
                unsafe {
                    pf_expert_pack_x8(
                        k as i64,
                        n as c_int,
                        vy.as_ptr(),
                        xc[g * k * 8..].as_mut_ptr(),
                        xd[g * nb * 8..].as_mut_ptr(),
                    );
                }
            }
            let mut scratch =
                vec![0u32; unsafe { pf_expert_lut4_scratch(k as i64, rows as i64) }.div_ceil(4)];
            let mut got_pf = vec![0f32; nt * rows];
            let sp: Vec<*mut f32> = (0..ng * 8)
                .map(|t| {
                    if t < nt {
                        unsafe { got_pf.as_mut_ptr().add(t * rows) }
                    } else {
                        std::ptr::null_mut()
                    }
                })
                .collect();
            unsafe {
                pf_expert_lut4_rows(
                    kind,
                    k as i64,
                    lut4.as_ptr(),
                    rows as i64,
                    xc.as_ptr(),
                    xd.as_ptr(),
                    ng as i64,
                    sp.as_ptr(),
                    scratch.as_mut_ptr() as *mut c_void,
                );
            }
            assert_eq!(
                got_pf[..rows]
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                vl1_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{label}: pf_expert_lut4_rows must be bitwise equal to pf_expert_lut4_vl"
            );
            for idx in 0..nt * rows {
                let diff = (got_pf[idx] - want[idx]).abs();
                let tol = if w == W::Iq3Xxs {
                    1e-4 * want[idx].abs().max(1.0)
                } else {
                    0.0
                };
                assert!(diff <= tol, "{label} pf idx={idx}: diff {diff:e}");
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn lut4_vl_gate_up_bitwise_parity_and_bench() {
        let k = 2048usize;
        let rows = 512usize;
        let nb = k / 256;
        let act_rb = nb * 292;
        let lut4_bytes = (rows / 4) * nb * 560;

        let mut rng = 0x517C_C1B7_2722_0A95u64;
        let mut next_u64 = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut acts = vec![0u8; 8 * act_rb];
        let mut fx = vec![0f32; k];
        for t in 0..8 {
            for v in &mut fx {
                *v = (((next_u64() >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0) * 0.5;
            }
            unsafe {
                kernels_sys::quantize_row_raw(
                    kernels_sys::ActType::Q8K,
                    fx.as_ptr(),
                    acts[t * act_rb..].as_mut_ptr(),
                    k,
                );
            }
        }

        for &(w, kind, label) in &[
            (W::Iq4Xs, 0 as c_int, "IQ4_XS"),
            (W::Iq3S, 1 as c_int, "IQ3_S"),
            (W::Iq3Xxs, 2 as c_int, "IQ3_XXS"),
        ] {
            let raw_rb = w.row_bytes(k);
            let mut raw_g = vec![0u8; rows * raw_rb];
            let mut raw_u = vec![0u8; rows * raw_rb];
            for b in &mut raw_g {
                *b = (next_u64() >> 56) as u8;
            }
            for b in &mut raw_u {
                *b = (next_u64() >> 56) as u8;
            }
            // Sanitize fp16 block scales to clean finite values
            let bsz = raw_rb / nb;
            for raw in [&mut raw_g, &mut raw_u] {
                for r in 0..rows {
                    for bi in 0..nb {
                        let off = r * raw_rb + bi * bsz;
                        raw[off] = 0x00;
                        raw[off + 1] = 0x2c + ((r + bi) % 6) as u8;
                    }
                }
            }
            let mut lut4_g = vec![0u8; lut4_bytes];
            let mut lut4_u = vec![0u8; lut4_bytes];
            assert_eq!(
                unsafe {
                    pf_lut4_transcode_rows(
                        kind,
                        k as i64,
                        rows as i64,
                        raw_g.as_ptr(),
                        lut4_g.as_mut_ptr(),
                    )
                },
                0
            );
            assert_eq!(
                unsafe {
                    pf_lut4_transcode_rows(
                        kind,
                        k as i64,
                        rows as i64,
                        raw_u.as_ptr(),
                        lut4_u.as_mut_ptr(),
                    )
                },
                0
            );

            for nl in 1..=8usize {
                let vy: Vec<*const u8> = (0..nl).map(|t| acts[t * act_rb..].as_ptr()).collect();
                let mut ref_g = vec![0f32; nl * rows];
                let mut ref_u = vec![0f32; nl * rows];
                let mut got_g = vec![f32::INFINITY; nl * (rows + 2)];
                let mut got_u = vec![f32::INFINITY; nl * (rows + 2)];
                let rg_p: Vec<*mut f32> = (0..nl)
                    .map(|t| unsafe { ref_g.as_mut_ptr().add(t * rows) })
                    .collect();
                let ru_p: Vec<*mut f32> = (0..nl)
                    .map(|t| unsafe { ref_u.as_mut_ptr().add(t * rows) })
                    .collect();
                let gg_p: Vec<*mut f32> = (0..nl)
                    .map(|t| unsafe { got_g.as_mut_ptr().add(t * (rows + 2) + 1) })
                    .collect();
                let gu_p: Vec<*mut f32> = (0..nl)
                    .map(|t| unsafe { got_u.as_mut_ptr().add(t * (rows + 2) + 1) })
                    .collect();
                unsafe {
                    pf_expert_lut4_vl(
                        kind,
                        k as i64,
                        lut4_g.as_ptr(),
                        rows as i64,
                        vy.as_ptr(),
                        rg_p.as_ptr(),
                        nl as c_int,
                    );
                    pf_expert_lut4_vl(
                        kind,
                        k as i64,
                        lut4_u.as_ptr(),
                        rows as i64,
                        vy.as_ptr(),
                        ru_p.as_ptr(),
                        nl as c_int,
                    );
                    pf_expert_lut4_vl_gate_up(
                        kind,
                        k as i64,
                        lut4_g.as_ptr(),
                        lut4_u.as_ptr(),
                        rows as i64,
                        vy.as_ptr(),
                        gg_p.as_ptr(),
                        gu_p.as_ptr(),
                        nl as c_int,
                    );
                }
                for (name, got, expected) in [("gate", &got_g, &ref_g), ("up", &got_u, &ref_u)] {
                    for (lane, chunk) in got.chunks_exact(rows + 2).enumerate() {
                        assert_eq!((chunk[0], chunk[rows + 1]), (f32::INFINITY, f32::INFINITY));
                        for (row, value) in chunk[1..=rows].iter().enumerate() {
                            assert_eq!(
                                value.to_bits(),
                                expected[lane * rows + row].to_bits(),
                                "{label} {name} nl={nl} lane={lane} row={row}"
                            );
                        }
                    }
                }

                // Microbenchmark across narrow widths on IQ4_XS (per-thread rows=64 and full rows=512)
                if kind == 0 && nl >= 2 {
                    for &bench_rows in &[64usize, rows] {
                        let reps = 80usize;
                        let warm = 10usize;
                        let mut dt_before = 0.0f64;
                        let mut dt_after = 0.0f64;
                        for r in 0..reps {
                            let t0 = std::time::Instant::now();
                            unsafe {
                                pf_expert_lut4_vl(
                                    kind,
                                    k as i64,
                                    lut4_g.as_ptr(),
                                    bench_rows as i64,
                                    vy.as_ptr(),
                                    rg_p.as_ptr(),
                                    nl as c_int,
                                );
                                pf_expert_lut4_vl(
                                    kind,
                                    k as i64,
                                    lut4_u.as_ptr(),
                                    bench_rows as i64,
                                    vy.as_ptr(),
                                    ru_p.as_ptr(),
                                    nl as c_int,
                                );
                            }
                            if r >= warm {
                                dt_before += t0.elapsed().as_secs_f64() * 1e6;
                            }
                        }
                        for r in 0..reps {
                            let t0 = std::time::Instant::now();
                            unsafe {
                                pf_expert_lut4_vl_gate_up(
                                    kind,
                                    k as i64,
                                    lut4_g.as_ptr(),
                                    lut4_u.as_ptr(),
                                    bench_rows as i64,
                                    vy.as_ptr(),
                                    rg_p.as_ptr(),
                                    ru_p.as_ptr(),
                                    nl as c_int,
                                );
                            }
                            if r >= warm {
                                dt_after += t0.elapsed().as_secs_f64() * 1e6;
                            }
                        }
                        let meas = (reps - warm) as f64;
                        let us_b = dt_before / meas;
                        let us_a = dt_after / meas;
                        eprintln!(
                            "[wave5a lut4_vl_gate_up {label} K={k} rows={bench_rows} nl={nl}] before(2x vl)={us_b:.1}us after(gate_up)={us_a:.1}us speedup={:.3}x",
                            us_b / us_a
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn row_bytes_match_header_audit() {
        // bytes_per_expert from flash-post-memlat-header-audit.json, 640 rows each
        assert_eq!(W::Iq2S.row_bytes(2560) * 640, 524800);
        assert_eq!(W::Iq3Xxs.row_bytes(2560) * 640, 627200);
        assert_eq!(W::Iq4Xs.row_bytes(2560) * 640, 870400);
        assert_eq!(W::Iq4Nl.row_bytes(640) * 2560, 921600);
        assert_eq!(W::Q2_0.row_bytes(640) * 2560, 460800);
    }
}
