//! Packed KV storage and attention. Mixed mode stores Q8_0 keys and Q4_0 values.
//! A Q8_0 row of one (layer, KV head, position) has head_dim values in blocks of 32
//! (f16 scale d = amax/127, q = round(x/d)), quantised once when the row is written, with the
//! vendored ggml `quantize_row_q8_0` (the arm build llama.cpp's own f32 -> q8_0 KV copy runs).
//! Reads dequantise (q * d in f32, exact; then f32 -> f16 as the f16 cache would hold it) into a
//! per-thread f16 scratch in L1-sized chunks and run the existing `oxe_dot_f16_tile` kernels.
//! Every reader of a row sees the same f16 values, whoever wrote it and however it was batched.

use kernels_sys::{ffi, ops};

/// Values per Q8_0 block and bytes per block (f16 scale + 32 int8).
pub const QK: usize = 32;
pub const BLK: usize = 34;
/// K rows dequantised per chunk of the score tile (rows x head_dim f16 + f32: 48 KB at 256 dims).
pub const K_ROWS: usize = 32;
/// Positions per V block of the output tile (32 dims x 256 positions: 16 KB f16 + 32 KB f32).
pub const V_POS: usize = 256;

/// KV cache element type (`OXE_KV_TYPE=f16|k8|v8|kv8|k8v4`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvType {
    /// f16 K rows and f16 V^T rows (the default; bit-identical to the engine before O-13)
    #[default]
    F16,
    /// Q8_0 K rows, f16 V^T
    K8,
    /// f16 K rows, Q8_0 V rows (per position)
    V8,
    /// Q8_0 K and V rows
    KV8,
    /// Q8_0 keys and Q4_0 values (explicit lossy configuration).
    K8V4,
    /// Request-local MiniCPM5 fast KV over a strict F16 prompt.
    Tq4,
}

impl KvType {
    pub fn parse(s: &str) -> Option<KvType> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f16" | "" => Some(KvType::F16),
            "tq4" => Some(KvType::Tq4),
            "k8" => Some(KvType::K8),
            "v8" => Some(KvType::V8),
            "q4_0" | "k8v4" => Some(KvType::K8V4),
            "kv8" | "q8_0" => Some(KvType::KV8),
            _ => None,
        }
    }
    /// `OXE_KV_TYPE` (unset: f16).
    pub fn from_env() -> Result<KvType, String> {
        match std::env::var("OXE_KV_TYPE") {
            Err(_) => Ok(KvType::F16),
            Ok(v) => KvType::parse(&v)
                .ok_or_else(|| format!("OXE_KV_TYPE={v}: expected f16, k8, v8, kv8, k8v4 or tq4")),
        }
    }
    pub fn for_model(d: &crate::desc::ModelDesc) -> Result<Self, String> {
        if std::env::var("OXE_KV_TYPE").is_err()
            && d.arch == "nanbeige"
            && d.head_dim.is_multiple_of(QK)
        {
            Ok(Self::KV8)
        } else {
            // The model is always constructed for strict prefill. TQ4 is
            // activated separately after entering fast generation.
            match Self::from_env()? {
                Self::Tq4 => Ok(Self::F16),
                kv => Ok(kv),
            }
        }
    }
    /// Persist the original F16 ABI verbatim.
    pub fn state_tag(self) -> String {
        if self == Self::F16 {
            "f16kv".into()
        } else {
            format!("kv={}", self.name())
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            KvType::Tq4 => "tq4",
            KvType::F16 => "f16",
            KvType::K8 => "k8",
            KvType::V8 => "v8",
            KvType::K8V4 => "k8v4",
            KvType::KV8 => "kv8",
        }
    }
    #[inline]
    pub fn k8(self) -> bool {
        matches!(self, KvType::K8 | KvType::KV8 | KvType::K8V4)
    }
    #[inline]
    pub fn v8(self) -> bool {
        matches!(self, KvType::V8 | KvType::KV8)
    }
    #[inline]
    pub fn packed_v(self) -> bool {
        matches!(self, KvType::V8 | KvType::KV8 | KvType::K8V4)
    }
    #[inline]
    pub fn packed_v_bytes(self, hd: usize) -> usize {
        hd / QK * self.v_block()
    }

    fn v_block(self) -> usize {
        if self == Self::K8V4 {
            18
        } else {
            BLK
        }
    }

    pub(crate) fn pack_v(self, x: &[f32], out: &mut [u8]) {
        assert_eq!(out.len(), self.packed_v_bytes(x.len()));
        assert_eq!(x.len() % QK, 0);
        if self != Self::K8V4 {
            return quant_row(x, out);
        }
        // GGML Q4_0: first signed extremum maps to -8. Low/high nibbles
        // hold the first/second 16 values, sharing a little-endian half.
        for (xs, block) in x
            .as_chunks::<QK>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<18>().0)
        {
            let peak = xs
                .iter()
                .copied()
                .fold(0f32, |p, v| if v.abs() > p.abs() { v } else { p });
            let d = peak / -8.;
            let inv = if d == 0. { 0. } else { d.recip() };
            block[..2].copy_from_slice(&oxn::tiles::f32_to_half(d).to_le_bytes());
            let q = |v: f32| ((v * inv + 8.5) as u8).min(15);
            for i in 0..16 {
                block[2 + i] = q(xs[i]) | (q(xs[i + 16]) << 4);
            }
        }
    }

    fn unpack_block(self, src: &[u8], dst: &mut [f32]) {
        if self != Self::K8V4 {
            return deq_block(src, dst);
        }
        let d = h2f(u16::from_le_bytes([src[0], src[1]]));
        for i in 0..16 {
            dst[i] = ((src[2 + i] & 15) as f32 - 8.) * d;
            dst[i + 16] = ((src[2 + i] >> 4) as f32 - 8.) * d;
        }
    }

    pub(super) fn unpack_v(self, src: &[u8], dst: &mut [f32]) {
        for (block, xs) in src
            .chunks_exact(self.v_block())
            .zip(dst.as_chunks_mut::<QK>().0)
        {
            self.unpack_block(block, xs);
        }
    }

    pub fn any8(self) -> bool {
        self != KvType::F16
    }
}

/// Bytes of one Q8_0 row of `hd` values.
#[inline]
pub fn row_bytes(hd: usize) -> usize {
    hd / QK * BLK
}

/// IEEE half -> f32 (exact; GGML_FP16_TO_FP32).
#[inline]
pub fn h2f(h: u16) -> f32 {
    let s = ((h as u32) & 0x8000) << 16;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            // subnormal: m * 2^-24 (exact)
            let v = m as f32 * (1.0 / 16777216.0);
            return if s != 0 { -v } else { v };
        }
    } else if e == 31 {
        s | 0x7f80_0000 | (m << 13)
    } else {
        s | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

/// Quantise `x` (len a multiple of 32) into Q8_0 `out` (len row_bytes(x.len())).
#[inline]
#[expect(clippy::manual_is_multiple_of)]
pub fn quant_row(x: &[f32], out: &mut [u8]) {
    debug_assert!(x.len() % QK == 0 && out.len() >= row_bytes(x.len()));
    // SAFETY: x has k floats, out has k/32 blocks.
    unsafe { ffi::quantize_row_q8_0(x.as_ptr(), out.as_mut_ptr(), x.len() as i64) }
}

/// Score one new key against contiguous Q8_0 queries. A 4x4 tile would
/// replicate this key four times. Use the row dot for a single query group,
/// keeping the tiled path for wider verify batches.
///
/// # Safety
/// `hd` must be a valid Q8_0 head width. `key` and `queries` must hold one
/// and `cols` packed rows respectively. The caller owns the disjoint output
/// floats at `out[c * stride]` for each column.
#[inline]
pub(super) unsafe fn score_local(
    hd: usize,
    key: *const u8,
    queries: *const u8,
    cols: usize,
    out: *mut f32,
    stride: usize,
) {
    let rb = row_bytes(hd);
    let n = i32::try_from(hd).expect("head width exceeds kernel range");
    if cols <= 4 {
        for c in 0..cols {
            ffi::ggml_vec_dot_q8_0_q8_0_generic(
                n,
                out.add(c * stride),
                0,
                key,
                0,
                queries.add(c * rb),
                0,
                1,
            );
        }
    } else {
        ffi::oxe_dot_q8_tile(
            n,
            key,
            rb as i64,
            1,
            queries,
            rb as i64,
            cols as i32,
            out,
            1,
            stride as i64,
        );
    }
}

/// Dequantise one Q8_0 block to f32 (ggml dequantize_row_q8_0: qs[j] * d, exact in f32).
#[inline]
pub fn deq_block(b: &[u8], out: &mut [f32]) {
    let d = h2f(u16::from_le_bytes([b[0], b[1]]));
    for j in 0..QK {
        out[j] = (b[2 + j] as i8) as f32 * d;
    }
}

/// Dequantise `n` values of Q8_0 data to f32.
#[inline]
pub fn deq_f32(src: &[u8], n: usize, out: &mut [f32]) {
    for i in 0..n / QK {
        deq_block(&src[i * BLK..(i + 1) * BLK], &mut out[i * QK..(i + 1) * QK]);
    }
}

/// The f16 values every attention read of a stored Q8_0 row uses: f16(q * d).
#[inline]
pub fn deq_f16(src: &[u8], n: usize, tmp: &mut [f32], out: &mut [u16]) {
    deq_f32(src, n, tmp);
    ops::fp32_to_fp16(&tmp[..n], &mut out[..n]);
}

/// Per-thread scratch of the int8 attention reads.
pub struct Kv8Scratch {
    f32s: Vec<f32>,
    f16s: Vec<u16>,
    part: Vec<f32>,
    /// fused path: one chunk's f32 probabilities [p][col] and one chunk's outputs [col][dim]
    pscr: Vec<f32>,
    pub pacc: Vec<f32>,
}

impl Kv8Scratch {
    pub fn new(kv: KvType, hd: usize, max_ncol: usize) -> Kv8Scratch {
        let n = (K_ROWS * hd).max(QK * V_POS);
        let nc = max_ncol.max(1);
        Kv8Scratch {
            f32s: vec![0.0; n],
            f16s: vec![0; n],
            part: vec![0.0; QK * nc],
            // the largest of the V . p kernels' scratches (reference, fast: floats; integer: bytes)
            // SAFETY: a pure size computation.
            pscr: if kv.v8() {
                vec![
                    0.0;
                    (2 * PV_CHUNK * nc.div_ceil(4) * 4).max(
                        unsafe { ffi::oxe_pv_q8_int_scratch(hd as i32, PV_CHUNK as i32, nc as i32) }
                            as usize
                            / 4
                            + 1
                    )
                ]
            } else {
                Vec::new()
            },
            pacc: if kv.v8() {
                vec![0.0; nc * hd]
            } else {
                Vec::new()
            },
        }
    }
    pub fn empty() -> Kv8Scratch {
        Kv8Scratch {
            f32s: Vec::new(),
            f16s: Vec::new(),
            part: Vec::new(),
            pscr: Vec::new(),
            pacc: Vec::new(),
        }
    }
}

/// Positions per partial of the fused V . p (absolute boundaries 0, 256, ...): the unit of the
/// decode work split and of the fixed-order f32 reduction (also used by the prefill).
pub const PV_CHUNK: usize = 256;

/// `OXE_KV8_FUSED=0`: the first-version reads (dequantise to f16 scratch + f16 tiles) for A/B.
pub fn fused_from_env() -> bool {
    std::env::var("OXE_KV8_FUSED")
        .map(|v| v.trim() != "0")
        .unwrap_or(true)
}

/// Kernel of the fused V . p (`OXE_KV8_PV=fast|ref|i16|i8`, read at engine construction).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PvMode {
    /// `oxe_pv_q8_fast`: fp32, bit-identical to `Ref` (the default)
    #[default]
    Fast,
    /// `oxe_pv_q8`: the first fused kernel, kept as the reference
    Ref,
    /// `oxe_pv_q8_int` with 16-bit weights: LOSSY (about 3e-4 of the output norm; needs the KLD gate)
    I16,
    /// `oxe_pv_q8_int` with 8-bit weights: LOSSY (up to about 2x the int8 V error; needs the KLD gate)
    I8,
}

impl PvMode {
    pub fn parse(s: &str) -> Option<PvMode> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fast" | "" => Some(PvMode::Fast),
            "ref" => Some(PvMode::Ref),
            "i16" | "int16" => Some(PvMode::I16),
            "i8" | "int8" => Some(PvMode::I8),
            _ => None,
        }
    }
    /// True when the outputs equal the reference kernel's bit for bit.
    pub fn lossless(self) -> bool {
        matches!(self, PvMode::Fast | PvMode::Ref)
    }
}

/// `OXE_KV8_PV`: the V . p kernel (unset or unknown: `Fast`). An unknown value and a lossy choice
/// are reported on stderr, so a run's log shows that its outputs are not the reference's.
pub fn pv_mode_from_env() -> PvMode {
    match std::env::var("OXE_KV8_PV") {
        Ok(v) => {
            let m = PvMode::parse(&v).unwrap_or_else(|| {
                eprintln!("oxe: OXE_KV8_PV={v:?} is not fast|ref|i16|i8, using fast");
                PvMode::Fast
            });
            if !m.lossless() {
                eprintln!("oxe: OXE_KV8_PV={m:?}: LOSSY integer V . p for int8 V (not bit-identical to the reference kernel)");
            }
            m
        }
        Err(_) => PvMode::Fast,
    }
}

/// Fused V . p of positions [p0, p1) (one chunk, <= PV_CHUNK): out[c * hd + d] (overwritten).
/// `Fast` and `Ref` give the same bits; `I16` / `I8` are the lossy integer kernels (probabilities
/// must be >= 0, as attention probabilities are).
///
/// # Safety
/// vrows holds rows < p1 (`row_bytes(hd)` apart); probs has ncol columns `ps` apart readable on
/// [p0, p1); out has ncol * hd floats; sc from `Kv8Scratch::new(kv, hd, >= ncol) with Q8 values`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn pv_chunk(
    mode: PvMode,
    vrows: *const u8,
    hd: usize,
    p0: usize,
    p1: usize,
    probs: *const u16,
    ps: usize,
    ncol: usize,
    out: *mut f32,
    sc: &mut Kv8Scratch,
) {
    debug_assert!(p1 - p0 <= PV_CHUNK && sc.pscr.len() >= 2 * (p1 - p0) * ncol.div_ceil(4) * 4);
    let (hd_, rb, a, b, ps_, nc) = (
        hd as i32,
        row_bytes(hd) as i64,
        p0 as i32,
        p1 as i32,
        ps as i64,
        ncol as i32,
    );
    match mode {
        PvMode::Fast => ffi::oxe_pv_q8_fast(
            hd_,
            vrows,
            rb,
            a,
            b,
            probs,
            ps_,
            nc,
            out,
            sc.pscr.as_mut_ptr(),
        ),
        PvMode::Ref => ffi::oxe_pv_q8(
            hd_,
            vrows,
            rb,
            a,
            b,
            probs,
            ps_,
            nc,
            out,
            sc.pscr.as_mut_ptr(),
        ),
        PvMode::I16 | PvMode::I8 => {
            debug_assert!(sc.pscr.len() * 4 >= ffi::oxe_pv_q8_int_scratch(hd_, b - a, nc) as usize);
            ffi::oxe_pv_q8_int(
                hd_,
                vrows,
                rb,
                a,
                b,
                probs,
                ps_,
                nc,
                out,
                sc.pscr.as_mut_ptr() as *mut core::ffi::c_void,
                if mode == PvMode::I16 { 16 } else { 8 },
            )
        }
    }
}

/// Scores of Q8_0 K rows [p0, p1) of one KV head against `ncol` f16 query columns:
/// out[(p - p0) + c * oy] = vec_dot_f16(f16(deq K[p]), q[c]) (the f16 tile on the dequantised rows).
/// `krows`: row 0 of the KV head (rows `rb` bytes apart).
///
/// # Safety
/// krows holds rows < p1; q has ncol columns of hd halves `qs` apart; out is writable at every
/// (p - p0) + c * oy.
#[allow(clippy::too_many_arguments)]
pub unsafe fn scores_q8(
    krows: *const u8,
    hd: usize,
    p0: usize,
    p1: usize,
    q: *const u16,
    qs: usize,
    ncol: usize,
    out: *mut f32,
    oy: usize,
    sc: &mut Kv8Scratch,
    kq_f32: bool,
) {
    let rb = row_bytes(hd);
    let dot_fn = if kq_f32 {
        ffi::oxe_dot_f16_tile_f32
    } else {
        ffi::oxe_dot_f16_tile
    };
    let mut p = p0;
    while p < p1 {
        let pe = (p + K_ROWS).min(p1);
        let n = (pe - p) * hd;
        // rows of one KV head are contiguous: one dequantisation run for the chunk
        let src = std::slice::from_raw_parts(krows.add(p * rb), (pe - p) * rb);
        deq_f16(src, n, &mut sc.f32s, &mut sc.f16s);
        dot_fn(
            hd as i32,
            sc.f16s.as_ptr(),
            hd as i64,
            (pe - p) as i32,
            q,
            qs as i64,
            ncol as i32,
            out.add(p - p0),
            1,
            oy as i64,
            std::ptr::null(),
        );
        p = pe;
    }
}

/// Outputs over Q8_0 V rows (per position) of one KV head, dims [d0, d1), positions [0, n)
/// (n a multiple of 32): out[(d - d0) * ncol + c] = sum_p f16(deq V[p][d]) * prob[c][p], as f16
/// tiles over position blocks of `V_POS` (absolute boundaries 0, 256, ...) summed in f32 in
/// block order. Positions past a column's own range must hold +0 probabilities (and finite V).
///
/// # Safety
/// vrows holds rows < n (`kv.packed_v_bytes(hd)` apart); probs has ncol columns `ps` apart readable on
/// [0, n); out has (d1 - d0) * ncol floats.
#[allow(clippy::too_many_arguments)]
pub unsafe fn outputs_packed(
    kv: KvType,
    vrows: *const u8,
    hd: usize,
    d0: usize,
    d1: usize,
    n: usize,
    probs: *const u16,
    ps: usize,
    ncol: usize,
    out: *mut f32,
    sc: &mut Kv8Scratch,
) {
    outputs_packed_strided(
        kv, vrows, hd, d0, d1, n, probs, ps, ncol, out, ncol, sc, true,
    );
}

/// Like [`outputs_packed`], with caller-chosen output row stride `out_rs >= ncol` and `zero_out`
/// control so a tree attention tail `[p_blk, n32)` can accumulate directly onto the shared prefix
/// `[0, p_blk)` in exact `V_POS` block order (bit-identical to a single contiguous pass).
///
/// # Safety
/// Same as [`outputs_packed`], with `out` valid for `(d1 - d0) * out_rs` floats (only columns
/// `0..ncol` of each row are touched).
#[allow(clippy::too_many_arguments)]
pub unsafe fn outputs_packed_strided(
    kv: KvType,
    vrows: *const u8,
    hd: usize,
    d0: usize,
    d1: usize,
    n: usize,
    probs: *const u16,
    ps: usize,
    ncol: usize,
    out: *mut f32,
    out_rs: usize,
    sc: &mut Kv8Scratch,
    zero_out: bool,
) {
    let rb = kv.packed_v_bytes(hd);
    if d1 <= d0 {
        return;
    }
    if zero_out {
        for r in 0..(d1 - d0) {
            for c in 0..ncol {
                *out.add(r * out_rs + c) = 0.0;
            }
        }
    }
    if n == 0 {
        return;
    }
    let mut blk = [0f32; QK];
    for bi in d0 / QK..d1.div_ceil(QK) {
        let (a, b) = (d0.max(bi * QK), d1.min((bi + 1) * QK));
        let nd = b - a;
        let mut pb = 0;
        while pb < n {
            let len = (n - pb).min(V_POS);
            // dequantise + transpose: f32s[j * V_POS + (p - pb)] = V[p][bi*32 + j]
            for i in 0..len {
                let src = std::slice::from_raw_parts(
                    vrows.add((pb + i) * rb + bi * kv.v_block()),
                    kv.v_block(),
                );
                kv.unpack_block(src, &mut blk);
                for j in 0..QK {
                    sc.f32s[j * V_POS + i] = blk[j];
                }
            }
            for j in a - bi * QK..b - bi * QK {
                ops::fp32_to_fp16(
                    &sc.f32s[j * V_POS..j * V_POS + len],
                    &mut sc.f16s[j * V_POS..j * V_POS + len],
                );
            }
            ffi::oxe_dot_f16_tile(
                len as i32,
                sc.f16s.as_ptr().add((a - bi * QK) * V_POS),
                V_POS as i64,
                nd as i32,
                probs.add(pb),
                ps as i64,
                ncol as i32,
                sc.part.as_mut_ptr(),
                ncol as i64,
                1,
                std::ptr::null(),
            );
            for r in 0..nd {
                for c in 0..ncol {
                    *out.add((a - d0 + r) * out_rs + c) += sc.part[r * ncol + c];
                }
            }
            pb += len;
        }
    }
}

#[cfg(test)]
mod mixed_tests {
    use super::*;
    use oxn::tiles::f32_to_half;

    #[test]
    fn mixed_kv_block_order_and_zero() {
        let mut x = [0.; 64];
        x[0] = -8.;
        x[16] = 7.;
        let mut packed = [0; 36];
        KvType::K8V4.pack_v(&x, &mut packed);
        assert_eq!(&packed[..3], &[0, 0x3c, 0xf0]);
        assert!(packed[20..].iter().all(|&b| b == 0x88));
        let mut y = [1.; 64];
        KvType::K8V4.unpack_v(&packed, &mut y);
        assert_eq!(x, y);
    }

    // Portable GGML scalar reference for the AArch64-only Q8 writer.
    fn q8(row: &[f32; QK]) -> [f32; QK] {
        let d = row.iter().map(|v| v.abs()).fold(0f32, f32::max) / 127.;
        let mut bytes = [0; BLK];
        bytes[..2].copy_from_slice(&f32_to_half(d).to_le_bytes());
        for (q, v) in bytes[2..].iter_mut().zip(row) {
            *q = (v / d).round() as i8 as u8;
        }
        let mut out = [0.; QK];
        deq_block(&bytes, &mut out);
        out
    }

    #[test]
    fn mixed_kv_long_attention_needle() {
        let mut seed = 17u32;
        let mut noise = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 8388608. - 1.
        };
        let half = |x| h2f(f32_to_half(x));
        let mut out = [[0f64; QK]; 3];
        let mut mass = [0.; 3];
        let mut best = [(f32::NEG_INFINITY, 0); 3];
        let mut max_error = 0f32;
        let needle = 98_311;
        for p in 0..262_144 {
            let k = std::array::from_fn(|_| noise() + if p == needle { 3. } else { 0. });
            let v = std::array::from_fn(|_| noise());
            let mut buf = [0; 18];
            KvType::K8V4.pack_v(&v, &mut buf);
            let mut v4 = [0.; QK];
            KvType::K8V4.unpack_v(&buf, &mut v4);
            let dot = |r: [f32; QK]| r.iter().sum::<f32>() / (QK as f32).sqrt();
            let f = dot(k.map(half));
            let q = dot(q8(&k));
            max_error = max_error.max((q - f).abs());
            for (i, (score, row)) in [(f, v.map(half)), (q, q8(&v)), (q, v4.map(half))]
                .into_iter()
                .enumerate()
            {
                if score > best[i].0 {
                    best[i] = (score, p);
                }
                let w = f64::from(score).exp();
                mass[i] += w;
                for (o, x) in out[i].iter_mut().zip(row) {
                    *o += w * f64::from(x);
                }
            }
            if matches!(p + 1, 131_072 | 262_144) {
                for i in 0..3 {
                    assert_eq!(best[i].1, needle);
                    assert!(f64::from(best[i].0).exp() / mass[i] > 0.9);
                    let dot = |a: usize, b: usize| {
                        out[a].iter().zip(out[b]).map(|(x, y)| x * y).sum::<f64>()
                    };
                    let cos = dot(0, i) / (dot(0, 0) * dot(i, i)).sqrt();
                    eprintln!(
                        "n={} mode={i} cosine={cos:.7} max_attention_logit_error={max_error:.7}",
                        p + 1
                    );
                    assert!(cos > [0.999999, 0.999, 0.99][i]);
                    assert!(max_error < 0.03);
                }
            }
        }
    }
}
