//! TurboQuant TQ4 (`Block-H64` orthonormal Walsh-Hadamard + exact 16-level
//! `N(0,1)` Lloyd-Max 4-bit KV cache, `4.25 bits/dim`, `20.222 dB` SNR) and
//! 2-stage Quest page-bounds pruning for ultra-long contexts (`>= 8K`).
//!
//! Layout per 64-dim block (`34 bytes` = `17 u16` words):
//! - bytes `0..2`: little-endian `f16` RMS scale of the rotated block
//! - bytes `2..34`: packed 4-bit Lloyd-Max codes, `byte[j] = code[j] | (code[j+32] << 4)`
//!
//! Because `S_b` (deterministic ±1 diagonal) and `H_64` (1/8-normalized FWHT) are
//! orthogonal involutions, `T(q) · T(k) == q · k`. Decode rotates the query once
//! (`q_rot = H_64(S_b q)`), scores directly against packed TQ4 K blocks via NEON
//! `tbl` centroid LUT, accumulates `Σ p_i V_tq4[i]` in rotated space, and runs
//! ONE final `H_64` + sign-flip on the output vector.

use half::f16;
pub mod q4_q5_kv;

pub const BLOCK_DIM: usize = 64;
pub const BLOCK_BYTES: usize = 34;
pub const BLOCK_WORDS: usize = BLOCK_BYTES / 2;
pub const PAGE_TOKENS: usize = 16;
pub const QUEST_MIN_CTX: usize = 8192;

/// Exact 16-level `N(0,1)` Lloyd-Max centroids (MSE = `0.009501`, SNR = `20.222 dB`).
pub const CENTROIDS: [f32; 16] = [
    -2.7325896, -2.0690172, -1.6180464, -1.2562312, -0.9423405, -0.6567591, -0.3880483, -0.128_395,
    0.128_395, 0.3880483, 0.6567591, 0.9423405, 1.2562312, 1.6180464, 2.0690172, 2.7325896,
];

/// Exact symmetric decision thresholds (positive half) for the 16-level codebook.
pub const THRESHOLDS: [f32; 7] = [
    0.2582217, 0.5224037, 0.7995498, 1.0992858, 1.4371388, 1.8435318, 2.4008034,
];

/// Runtime check for `OXE_KV_TQ4` (`off` default; `on` or `1` enables TQ4 KV).
pub fn enabled() -> bool {
    std::env::var("OXE_KV_TQ4").is_ok_and(|v| {
        let v = v.trim();
        v.eq_ignore_ascii_case("on") || v == "1"
    })
}

/// Deterministic 64-bit ±1 sign mask for block index `block_idx` (bit `i == 1` negates lane `i`).
#[inline]
pub fn sign_mask(block_idx: u64) -> u64 {
    let mut z = block_idx
        .wrapping_add(0x9e37_79b9_7f4a_7c15)
        .wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 30)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Precomputed sign masks for up to `N` 64-dim blocks (`block_idx = 0..N`).
#[inline]
pub fn sign_masks<const N: usize>() -> [u64; N] {
    std::array::from_fn(|b| sign_mask(b as u64))
}

#[cfg(nemo_tq4_asm)]
unsafe extern "C" {
    fn oxe_tq4_fwht64_f32(x: *mut f32);
    fn oxe_tq4_pack64_f32(x: *const f32, dst: *mut u8, sign_mask: u64);
    fn oxe_tq4_qk_dots_f32(
        q_rot: *const f32,
        k_tq4: *const u8,
        n_keys: usize,
        n_blocks: usize,
        key_stride_bytes: usize,
        out_dots: *mut f32,
    );
    fn oxe_tq4_pv_accum_f32(
        probs: *const f32,
        v_tq4: *const u8,
        n_keys: usize,
        n_blocks: usize,
        val_stride_bytes: usize,
        masks: *const u64,
        out_vec: *mut f32,
    );
}

/// True when the native bare-metal ARM64 `.S` TQ4 kernels are linked and active.
#[inline]
pub fn asm_active() -> bool {
    #[cfg(nemo_tq4_asm)]
    {
        true
    }
    #[cfg(not(nemo_tq4_asm))]
    {
        false
    }
}

#[inline]
pub fn blocks_for_dim(dim: usize) -> usize {
    dim.div_ceil(BLOCK_DIM)
}

#[inline]
pub fn words_for_dim(dim: usize) -> usize {
    blocks_for_dim(dim) * BLOCK_WORDS
}

#[inline]
pub fn bytes_for_dim(dim: usize) -> usize {
    blocks_for_dim(dim) * BLOCK_BYTES
}

#[inline]
pub fn apply_sign64(x: &mut [f32; BLOCK_DIM], mask: u64) {
    for (i, v) in x.iter_mut().enumerate() {
        if (mask >> i) & 1 != 0 {
            *v = f32::from_bits(v.to_bits() ^ 0x8000_0000);
        }
    }
}

/// Portable scalar 6-stage orthonormal FWHT-64 matching `oxe_tq4_fwht64_f32` bit-for-bit.
pub fn fwht64_scalar(x: &mut [f32; BLOCK_DIM]) {
    let mut step = 1usize;
    while step < BLOCK_DIM {
        let mut i = 0;
        while i < BLOCK_DIM {
            for j in 0..step {
                let a = x[i + j];
                let b = x[i + j + step];
                x[i + j] = a + b;
                x[i + j + step] = a - b;
            }
            i += 2 * step;
        }
        step *= 2;
    }
    for v in x.iter_mut() {
        *v *= 0.125;
    }
}

/// In-place orthonormal 64-element Walsh-Hadamard Transform (`1/8` normalized).
#[inline]
pub fn fwht64(x: &mut [f32; BLOCK_DIM]) {
    #[cfg(nemo_tq4_asm)]
    // SAFETY: `x` is exactly 64 contiguous `f32` elements (256 bytes).
    unsafe {
        oxe_tq4_fwht64_f32(x.as_mut_ptr());
    }
    #[cfg(not(nemo_tq4_asm))]
    fwht64_scalar(x);
}

/// Portable scalar pack matching `oxe_tq4_pack64_f32` bit-for-bit.
pub fn pack64_scalar(x: &[f32; BLOCK_DIM], dst: &mut [u8; BLOCK_BYTES], mask: u64) {
    let mut y = *x;
    apply_sign64(&mut y, mask);
    fwht64_scalar(&mut y);

    let mut sum4 = [0.0f32; 4];
    for chunk in y.as_chunks::<4>().0 {
        for lane in 0..4 {
            sum4[lane] += chunk[lane] * chunk[lane];
        }
    }
    let sum_sq = (sum4[0] + sum4[1]) + (sum4[2] + sum4[3]);
    let rms = (sum_sq * (1.0 / 64.0)).sqrt();
    let scale = f16::from_f32(rms);
    let bits = scale.to_bits();
    if bits & 0x7fff == 0 || bits & 0x7c00 == 0x7c00 {
        dst.fill(0);
        return;
    }
    dst[0..2].copy_from_slice(&bits.to_le_bytes());
    let inv = 1.0 / scale.to_f32();
    let mut codes = [0u8; BLOCK_DIM];
    for (i, &val) in y.iter().enumerate() {
        let n = val * inv;
        let a = n.abs();
        let mut mag = 0u8;
        for &t in &THRESHOLDS {
            if a >= t {
                mag += 1;
            }
        }
        codes[i] = if n < 0.0 { 7 - mag } else { 8 + mag };
    }
    for j in 0..32 {
        dst[2 + j] = codes[j] | (codes[j + 32] << 4);
    }
}

/// Fused sign-flip + FWHT-64 + RMS `f16` scale + Lloyd-Max 4-bit nibble pack.
#[inline]
pub fn pack64(x: &[f32; BLOCK_DIM], dst: &mut [u8; BLOCK_BYTES], mask: u64) {
    #[cfg(nemo_tq4_asm)]
    // SAFETY: `x` holds 64 `f32` values and `dst` holds 34 writable bytes.
    unsafe {
        oxe_tq4_pack64_f32(x.as_ptr(), dst.as_mut_ptr(), mask);
    }
    #[cfg(not(nemo_tq4_asm))]
    pack64_scalar(x, dst, mask);
}

/// Pack a vector into `dim.div_ceil(64) * 17` `f16` words (raw little-endian bytes).
/// Sub-64-dim tails (e.g., synthetic mini test fixtures) are zero-padded to 64 dims.
pub fn pack_vec_words(dst: &mut Vec<f16>, src: &[f32]) {
    let mut block = [0u8; BLOCK_BYTES];
    let (chunks, rem) = src.as_chunks::<BLOCK_DIM>();
    for (b, chunk) in chunks.iter().enumerate() {
        pack64(chunk, &mut block, sign_mask(b as u64));
        for pair in block.as_chunks::<2>().0 {
            dst.push(f16::from_bits(u16::from_le_bytes(*pair)));
        }
    }
    if !rem.is_empty() {
        let mut padded = [0.0f32; BLOCK_DIM];
        padded[..rem.len()].copy_from_slice(rem);
        pack64(&padded, &mut block, sign_mask(chunks.len() as u64));
        for pair in block.as_chunks::<2>().0 {
            dst.push(f16::from_bits(u16::from_le_bytes(*pair)));
        }
    }
}

/// Rotate query head once (`q_rot[b] = H_64(S_b q[b])`) for direct TQ4 scoring.
/// `q_rot.len()` must be `q.len().div_ceil(64) * 64`.
pub fn rotate_query(q: &[f32], q_rot: &mut [f32]) {
    let n_blocks = blocks_for_dim(q.len());
    assert_eq!(q_rot.len(), n_blocks * BLOCK_DIM);
    let (chunks, rem) = q.as_chunks::<BLOCK_DIM>();
    for (b, (src, dst)) in chunks
        .iter()
        .zip(q_rot.as_chunks_mut::<BLOCK_DIM>().0.iter_mut())
        .enumerate()
    {
        *dst = *src;
        apply_sign64(dst, sign_mask(b as u64));
        fwht64(dst);
    }
    if !rem.is_empty() {
        let b = chunks.len();
        let dst = &mut q_rot.as_chunks_mut::<BLOCK_DIM>().0[b];
        dst.fill(0.0);
        dst[..rem.len()].copy_from_slice(rem);
        apply_sign64(dst, sign_mask(b as u64));
        fwht64(dst);
    }
}

/// Reconstruct one 64-dim block in rotated space (without inverse FWHT).
#[inline]
pub fn dequant64_rotated(src: &[u8; BLOCK_BYTES], dst: &mut [f32; BLOCK_DIM]) {
    let scale = f16::from_bits(u16::from_le_bytes([src[0], src[1]])).to_f32();
    for j in 0..32 {
        let byte = src[2 + j];
        dst[j] = scale * CENTROIDS[(byte & 0x0f) as usize];
        dst[j + 32] = scale * CENTROIDS[(byte >> 4) as usize];
    }
}

/// Reconstruct one 64-dim block back to original space (reference/staging path).
pub fn unpack64(src: &[u8; BLOCK_BYTES], dst: &mut [f32; BLOCK_DIM], mask: u64) {
    dequant64_rotated(src, dst);
    fwht64(dst);
    apply_sign64(dst, mask);
}

/// View `f16` backing storage as raw little-endian bytes (zero copy).
#[inline]
pub fn words_as_bytes(words: &[f16]) -> &[u8] {
    use half::slice::HalfFloatSliceExt;
    bytemuck::cast_slice(words.reinterpret_cast())
}

/// Unpack a TQ4 row stored as `f16` backing words into original space.
pub fn unpack_vec_words(src: &[f16], dst: &mut [f32]) {
    assert_eq!(src.len(), words_for_dim(dst.len()));
    let bytes = words_as_bytes(src);
    let (full, rem) = dst.as_chunks_mut::<BLOCK_DIM>();
    for (b, (raw, out)) in bytes
        .as_chunks::<BLOCK_BYTES>()
        .0
        .iter()
        .zip(full.iter_mut())
        .enumerate()
    {
        unpack64(raw, out, sign_mask(b as u64));
    }
    if !rem.is_empty() {
        let b = full.len();
        let raw = &bytes.as_chunks::<BLOCK_BYTES>().0[b];
        let mut tmp = [0.0f32; BLOCK_DIM];
        unpack64(raw, &mut tmp, sign_mask(b as u64));
        rem.copy_from_slice(&tmp[..rem.len()]);
    }
}

/// Portable scalar `q_rot · K_tq4` matching `oxe_tq4_qk_dots_f32` bit-for-bit.
pub fn qk_dots_scalar(
    q_rot: &[f32],
    k_tq4: &[u8],
    n_keys: usize,
    n_blocks: usize,
    key_stride_bytes: usize,
    out_dots: &mut [f32],
) {
    for (i, out) in out_dots[..n_keys].iter_mut().enumerate() {
        let row = &k_tq4[i * key_stride_bytes..];
        let mut total = 0.0f32;
        for b in 0..n_blocks {
            let blk = &row[b * BLOCK_BYTES..][..BLOCK_BYTES];
            let q = &q_rot[b * BLOCK_DIM..][..BLOCK_DIM];
            let scale = f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32();
            let mut acc = [0.0f32; 4];
            let nibs = &blk[2..34];
            // Match ASM chunk order: lo(0..16), lo(16..32), hi(0..16), hi(16..32).
            for c in 0..2 {
                for j in 0..4 {
                    for lane in 0..4 {
                        let code = (nibs[c * 16 + j * 4 + lane] & 0x0f) as usize;
                        acc[lane] += q[c * 16 + j * 4 + lane] * CENTROIDS[code];
                    }
                }
            }
            for c in 0..2 {
                for j in 0..4 {
                    for lane in 0..4 {
                        let code = (nibs[c * 16 + j * 4 + lane] >> 4) as usize;
                        acc[lane] += q[32 + c * 16 + j * 4 + lane] * CENTROIDS[code];
                    }
                }
            }
            let bsum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
            total += bsum * scale;
        }
        *out = total;
    }
}

#[inline]
fn check_strided_kv_bounds(
    n_keys: usize,
    n_blocks: usize,
    stride_bytes: usize,
    buf_len: usize,
) -> usize {
    let vec_len = n_blocks
        .checked_mul(BLOCK_DIM)
        .expect("TQ4 vector length overflow");
    vec_len
        .checked_mul(core::mem::size_of::<f32>())
        .expect("TQ4 vector byte size overflow");
    if n_keys > 0 && n_blocks > 0 {
        let row_bytes = n_blocks
            .checked_mul(BLOCK_BYTES)
            .expect("TQ4 row byte size overflow");
        assert!(stride_bytes >= row_bytes, "TQ4 stride smaller than row");
        let required = (n_keys - 1)
            .checked_mul(stride_bytes)
            .and_then(|off| off.checked_add(row_bytes))
            .expect("TQ4 buffer byte size overflow");
        assert!(buf_len >= required, "TQ4 buffer too small");
    }
    vec_len
}

/// Fused `q_rot · K_tq4` across `n_keys` keys without ever inverting `H_64` on keys.
#[inline]
pub fn qk_dots(
    q_rot: &[f32],
    k_tq4: &[u8],
    n_keys: usize,
    n_blocks: usize,
    key_stride_bytes: usize,
    out_dots: &mut [f32],
) {
    let vec_len = check_strided_kv_bounds(n_keys, n_blocks, key_stride_bytes, k_tq4.len());
    assert!(q_rot.len() >= vec_len);
    assert!(out_dots.len() >= n_keys);
    #[cfg(nemo_tq4_asm)]
    // SAFETY: checked arithmetic and bounds verified above for `q_rot`, `k_tq4`, and `out_dots`.
    unsafe {
        oxe_tq4_qk_dots_f32(
            q_rot.as_ptr(),
            k_tq4.as_ptr(),
            n_keys,
            n_blocks,
            key_stride_bytes,
            out_dots.as_mut_ptr(),
        );
    }
    #[cfg(not(nemo_tq4_asm))]
    qk_dots_scalar(q_rot, k_tq4, n_keys, n_blocks, key_stride_bytes, out_dots);
}

/// Portable scalar `Σ p_i V_tq4[i]` + one inverse FWHT-64 + sign-flip per block,
/// matching `oxe_tq4_pv_accum_f32` bit-for-bit.
pub fn pv_accum_scalar(
    probs: &[f32],
    v_tq4: &[u8],
    n_keys: usize,
    n_blocks: usize,
    val_stride_bytes: usize,
    masks: &[u64],
    out_vec: &mut [f32],
) {
    if n_keys == 0 {
        out_vec[..n_blocks * BLOCK_DIM].fill(0.0);
        return;
    }
    for b in 0..n_blocks {
        let mut acc = [0.0f32; BLOCK_DIM];
        for (i, &p) in probs[..n_keys].iter().enumerate() {
            let blk = &v_tq4[i * val_stride_bytes + b * BLOCK_BYTES..][..BLOCK_BYTES];
            let scale = f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32();
            let w = p * scale;
            let nibs = &blk[2..34];
            for j in 0..32 {
                acc[j] += CENTROIDS[(nibs[j] & 0x0f) as usize] * w;
                acc[j + 32] += CENTROIDS[(nibs[j] >> 4) as usize] * w;
            }
        }
        fwht64_scalar(&mut acc);
        apply_sign64(&mut acc, masks[b]);
        out_vec[b * BLOCK_DIM..][..BLOCK_DIM].copy_from_slice(&acc);
    }
}

/// Fused `Σ p_i V_tq4[i]` in rotated space, followed by ONE inverse FWHT-64 + sign-flip per block.
#[inline]
pub fn pv_accum(
    probs: &[f32],
    v_tq4: &[u8],
    n_keys: usize,
    n_blocks: usize,
    val_stride_bytes: usize,
    masks: &[u64],
    out_vec: &mut [f32],
) {
    let vec_len = check_strided_kv_bounds(n_keys, n_blocks, val_stride_bytes, v_tq4.len());
    assert!(probs.len() >= n_keys);
    assert!(masks.len() >= n_blocks);
    assert!(out_vec.len() >= vec_len);
    #[cfg(nemo_tq4_asm)]
    // SAFETY: checked arithmetic and bounds verified above for `probs`, `v_tq4`, `masks`, and `out_vec`.
    unsafe {
        oxe_tq4_pv_accum_f32(
            probs.as_ptr(),
            v_tq4.as_ptr(),
            n_keys,
            n_blocks,
            val_stride_bytes,
            masks.as_ptr(),
            out_vec.as_mut_ptr(),
        );
    }
    #[cfg(not(nemo_tq4_asm))]
    pv_accum_scalar(
        probs,
        v_tq4,
        n_keys,
        n_blocks,
        val_stride_bytes,
        masks,
        out_vec,
    );
}

/// Flat-backed per-16-token KV page bounds for 2-stage Quest Cauchy-Schwarz
/// upper-bound pruning (`3` contiguous `Vec`s total regardless of context length —
/// zero per-page heap allocations). Stores exact per-block `(s_min, s_max)` in
/// `f16`, packed 4-bit `(c_min, c_max)` per rotated coordinate, and per-block
/// Euclidean norm upper bounds (`17 B/tok` for 16-token pages at `D = 256`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct QuestIndex {
    pub n_blocks: usize,
    pub n_pages: usize,
    /// Flat per-page per-block `(s_min, s_max)` in `f16` (`n_pages * n_blocks`).
    pub scale_minmax: Vec<(f16, f16)>,
    /// Flat per-page packed `c_min | (c_max << 4)` (`n_pages * n_blocks * 64` bytes).
    pub code_minmax: Vec<u8>,
    /// Flat per-page per-block upper bound on `||k_b||_2` (`n_pages * n_blocks`).
    pub block_norm_max: Vec<f32>,
}

impl QuestIndex {
    pub fn new(n_blocks: usize) -> Self {
        Self {
            n_blocks,
            ..Self::default()
        }
    }

    /// Build certified bounds directly from `n_keys` packed TQ4 key rows
    /// (including any partial trailing `< PAGE_TOKENS` page).
    pub fn from_tq4_rows(
        rows: &[u8],
        row_stride_bytes: usize,
        n_keys: usize,
        n_blocks: usize,
    ) -> Self {
        check_strided_kv_bounds(n_keys, n_blocks, row_stride_bytes, rows.len());
        let n_pages = n_keys.div_ceil(PAGE_TOKENS);
        let mut idx = Self {
            n_blocks,
            n_pages: 0,
            scale_minmax: Vec::with_capacity(n_pages * n_blocks),
            code_minmax: Vec::with_capacity(n_pages * n_blocks * BLOCK_DIM),
            block_norm_max: Vec::with_capacity(n_pages * n_blocks),
        };
        for p in 0..n_pages {
            let start = p * PAGE_TOKENS;
            let count = (n_keys - start).min(PAGE_TOKENS);
            idx.push_page(&rows[start * row_stride_bytes..], row_stride_bytes, count);
        }
        idx
    }

    /// Append certified bounds for one page of `count` (`1..=PAGE_TOKENS`) TQ4 key rows.
    pub fn push_page(&mut self, rows: &[u8], row_stride_bytes: usize, count: usize) {
        let n_blocks = self.n_blocks;
        assert!(count > 0 && count <= PAGE_TOKENS);
        check_strided_kv_bounds(count, n_blocks, row_stride_bytes, rows.len());
        let mm_base = self.code_minmax.len();
        self.code_minmax.resize(mm_base + n_blocks * BLOCK_DIM, 0);
        for b in 0..n_blocks {
            let mut s_min = f32::INFINITY;
            let mut s_max = 0.0f32;
            let mut s_min_h = f16::ZERO;
            let mut s_max_h = f16::ZERO;
            let mut c_min = [15u8; BLOCK_DIM];
            let mut c_max = [0u8; BLOCK_DIM];
            let mut norm_sq_max = 0.0f32;
            for i in 0..count {
                let blk = &rows[i * row_stride_bytes + b * BLOCK_BYTES..][..BLOCK_BYTES];
                let sh = f16::from_bits(u16::from_le_bytes([blk[0], blk[1]]));
                let s = sh.to_f32();
                if s < s_min {
                    s_min = s;
                    s_min_h = sh;
                }
                if s > s_max {
                    s_max = s;
                    s_max_h = sh;
                }
                let mut sq = 0.0f32;
                let nibs = &blk[2..34];
                for j in 0..32 {
                    let lo = nibs[j] & 0x0f;
                    let hi = nibs[j] >> 4;
                    c_min[j] = c_min[j].min(lo);
                    c_max[j] = c_max[j].max(lo);
                    c_min[j + 32] = c_min[j + 32].min(hi);
                    c_max[j + 32] = c_max[j + 32].max(hi);
                    let vl = CENTROIDS[lo as usize];
                    let vh = CENTROIDS[hi as usize];
                    sq += vl * vl + vh * vh;
                }
                let b_norm_sq = (s * s) * sq;
                if b_norm_sq > norm_sq_max {
                    norm_sq_max = b_norm_sq;
                }
            }
            self.scale_minmax.push((s_min_h, s_max_h));
            let mm = &mut self.code_minmax[mm_base + b * BLOCK_DIM..][..BLOCK_DIM];
            for j in 0..BLOCK_DIM {
                mm[j] = c_min[j] | (c_max[j] << 4);
            }
            self.block_norm_max.push(norm_sq_max.sqrt());
        }
        self.n_pages += 1;
    }

    /// Truncate stored bounds to the first `n_pages` pages.
    pub fn truncate(&mut self, n_pages: usize) {
        if n_pages < self.n_pages {
            self.n_pages = n_pages;
            self.scale_minmax.truncate(n_pages * self.n_blocks);
            self.code_minmax
                .truncate(n_pages * self.n_blocks * BLOCK_DIM);
            self.block_norm_max.truncate(n_pages * self.n_blocks);
        }
    }

    /// Certified upper bound on `q_rot · dequant_tq4(K_t)` for every token `t` in `page`.
    /// Combines coordinate-wise Quest interval bound and block Cauchy-Schwarz bound (`min`).
    #[inline]
    pub fn upper_bound(&self, page: usize, q_rot: &[f32], q_block_norms: &[f32]) -> f32 {
        let nb = self.n_blocks;
        let sb = page * nb;
        let mb = sb * BLOCK_DIM;
        let mut interval_ub = 0.0f32;
        let mut cs_ub = 0.0f32;
        let mut abs_sum = 0.0f32;
        for b in 0..nb {
            let (s_min_h, s_max_h) = self.scale_minmax[sb + b];
            let s_min = s_min_h.to_f32();
            let s_max = s_max_h.to_f32();
            let q = &q_rot[b * BLOCK_DIM..][..BLOCK_DIM];
            let mm = &self.code_minmax[mb + b * BLOCK_DIM..][..BLOCK_DIM];
            let mut blk_ub = 0.0f32;
            let mut blk_abs = 0.0f32;
            for j in 0..BLOCK_DIM {
                let pack = mm[j];
                let c_lo = CENTROIDS[(pack & 0x0f) as usize];
                let c_hi = CENTROIDS[(pack >> 4) as usize];
                let lo = (if c_lo < 0.0 { s_max } else { s_min }) * c_lo;
                let hi = (if c_hi > 0.0 { s_max } else { s_min }) * c_hi;
                let qv = q[j];
                let term = if qv >= 0.0 { qv * hi } else { qv * lo };
                blk_ub += term;
                blk_abs += term.abs();
            }
            interval_ub += blk_ub;
            abs_sum += blk_abs;
            cs_ub += q_block_norms[b] * self.block_norm_max[sb + b];
        }
        // Outward rounding margin guarantees zero false negatives under FP32 reordering.
        let eps_i = 1e-4 * abs_sum + 1e-6;
        let eps_c = 1e-4 * cs_ub + 1e-6;
        (interval_ub + eps_i).min(cs_ub + eps_c)
    }

    /// Compute L2 norm of each 64-dim block of `q_rot` once per query.
    #[inline]
    pub fn query_block_norms(q_rot: &[f32], n_blocks: usize, out: &mut [f32]) {
        for b in 0..n_blocks {
            let q = &q_rot[b * BLOCK_DIM..][..BLOCK_DIM];
            let sq: f32 = q.iter().map(|&v| v * v).sum();
            out[b] = sq.sqrt();
        }
    }

    /// 2-stage Quest page pruning driven by an actual evaluated maximum score.
    ///
    /// Visits pages in descending upper-bound order, calls `score_page(p, out)` to
    /// compute actual scaled scores, updates `max_actual`, and stops only once
    /// `page_ub < max_actual - margin`. A loose upper bound can never discard a
    /// page containing a key within `margin` of the true attention maximum.
    ///
    /// Returns evaluated `(page_id, scores)` entries sorted in ascending page order.
    /// Below `QUEST_MIN_CTX`, evaluates all pages directly without bound sorting.
    pub fn prune_softmax_pages(
        &self,
        q_rot: &[f32],
        n_keys: usize,
        scale: f32,
        margin: f32,
        mut score_page: impl FnMut(usize, &mut [f32]),
    ) -> Vec<(usize, [f32; PAGE_TOKENS])> {
        let n_pages = n_keys.div_ceil(PAGE_TOKENS);
        assert!(self.n_pages >= n_pages);
        if n_pages == 0 {
            return Vec::new();
        }
        if n_keys < QUEST_MIN_CTX {
            let mut kept = Vec::with_capacity(n_pages);
            for p in 0..n_pages {
                let len = (n_keys - p * PAGE_TOKENS).min(PAGE_TOKENS);
                let mut scores = [0.0f32; PAGE_TOKENS];
                score_page(p, &mut scores[..len]);
                kept.push((p, scores));
            }
            return kept;
        }
        let n_blocks = self.n_blocks;
        let mut local = [0.0f32; 8];
        let mut wide;
        let q_norms = if n_blocks <= local.len() {
            &mut local[..n_blocks]
        } else {
            wide = vec![0.0; n_blocks];
            &mut wide[..]
        };
        Self::query_block_norms(q_rot, n_blocks, &mut q_norms[..n_blocks]);
        let mut order: Vec<(f32, usize)> = (0..n_pages)
            .map(|p| (self.upper_bound(p, q_rot, &q_norms[..n_blocks]) * scale, p))
            .collect();
        order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));

        let mut kept = Vec::new();
        let mut max_actual = f32::NEG_INFINITY;
        for (ub, p) in order {
            if max_actual.is_finite() && ub < max_actual - margin {
                break;
            }
            let len = (n_keys - p * PAGE_TOKENS).min(PAGE_TOKENS);
            let mut scores = [0.0f32; PAGE_TOKENS];
            score_page(p, &mut scores[..len]);
            for &s in &scores[..len] {
                if s > max_actual {
                    max_actual = s;
                }
            }
            kept.push((p, scores));
        }
        kept.sort_unstable_by_key(|&(p, _)| p);
        kept
    }

    /// Exact top-k page pruning via Quest upper bounds: returns pages that can possibly
    /// hold a top-`k` key (with guaranteed 0 false negatives against `score_page`).
    pub fn exact_topk_pages(
        &self,
        q_rot: &[f32],
        n_keys: usize,
        top_k: usize,
        mut score_page: impl FnMut(usize, &mut [f32]),
    ) -> Vec<(f32, usize)> {
        if top_k == 0 {
            return Vec::new();
        }
        let n_pages = n_keys.div_ceil(PAGE_TOKENS);
        assert!(self.n_pages >= n_pages);
        let n_blocks = self.n_blocks;
        let mut local = [0.0f32; 8];
        let mut wide;
        let q_norms = if n_blocks <= local.len() {
            &mut local[..n_blocks]
        } else {
            wide = vec![0.0; n_blocks];
            &mut wide[..]
        };
        Self::query_block_norms(q_rot, n_blocks, &mut q_norms[..n_blocks]);
        let mut order: Vec<(f32, usize)> = (0..n_pages)
            .map(|p| (self.upper_bound(p, q_rot, &q_norms[..n_blocks]), p))
            .collect();
        order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));

        let mut page_scores = [0.0f32; PAGE_TOKENS];
        let mut ranked = Vec::with_capacity(top_k.min(n_keys) + PAGE_TOKENS);
        let mut threshold = f32::NEG_INFINITY;
        for (ub, p) in order {
            if ranked.len() >= top_k && ub < threshold {
                break;
            }
            let start = p * PAGE_TOKENS;
            let len = (n_keys - start).min(PAGE_TOKENS);
            score_page(p, &mut page_scores[..len]);
            for (j, &s) in page_scores[..len].iter().enumerate() {
                ranked.push((s, start + j));
            }
            if ranked.len() >= top_k {
                ranked.select_nth_unstable_by(top_k - 1, |a, b| {
                    b.0.total_cmp(&a.0).then(a.1.cmp(&b.1))
                });
                threshold = ranked[top_k - 1].0;
            }
        }
        ranked
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        // Box-Muller-like sum of 12 uniforms - 6 -> approximate N(0,1)
        let mut s = 0.0f32;
        for _ in 0..12 {
            *seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            s += ((*seed >> 40) as f32) / ((1u64 << 24) as f32);
        }
        s - 6.0
    }

    fn realistic_kv(seed: &mut u64, dim: usize, outlier_scale: f32) -> Vec<f32> {
        let mut v: Vec<f32> = (0..dim).map(|_| lcg(seed)).collect();
        // Inject heavy channel outliers characteristic of LLM KV caches.
        for c in (0..dim).step_by(37) {
            v[c] *= outlier_scale;
        }
        v
    }

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let (mut ab, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b) {
            let (x, y) = (x as f64, y as f64);
            ab += x * y;
            aa += x * x;
            bb += y * y;
        }
        (ab / (aa * bb).sqrt()) as f32
    }

    fn snr_db(ref_v: &[f32], got_v: &[f32]) -> f32 {
        let mut sig = 0.0f64;
        let mut err = 0.0f64;
        for (&r, &g) in ref_v.iter().zip(got_v) {
            let r = r as f64;
            let d = r - g as f64;
            sig += r * r;
            err += d * d;
        }
        (10.0 * (sig / err.max(1e-30)).log10()) as f32
    }

    #[test]
    fn zero_fallback_on_aarch64() {
        #[cfg(all(
            target_arch = "aarch64",
            target_endian = "little",
            any(target_os = "linux", target_os = "macos")
        ))]
        {
            if std::env::var("OXE_ASM_KERNELS").as_deref() != Ok("off") {
                assert!(
                    asm_active(),
                    "native ARM64 TQ4 .S kernels must be active on aarch64"
                );
            }
        }
    }

    #[test]
    fn tq4_asm_0ulp_parity() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        // 1. FWHT-64 0-ULP parity + involution check
        for trial in 0..64 {
            let mut x = [0.0f32; BLOCK_DIM];
            if trial == 0 {
                x[0] = -0.0;
                x[1] = 0.0;
                x[2] = -0.0;
            } else {
                for v in &mut x {
                    *v = lcg(&mut seed);
                }
            }
            let mut got = x;
            let mut want = x;
            fwht64(&mut got);
            fwht64_scalar(&mut want);
            assert_eq!(
                got.map(f32::to_bits),
                want.map(f32::to_bits),
                "fwht64 trial {trial}"
            );
            // Involution: H_64(H_64(x)) ≈ x
            let orig = x;
            fwht64(&mut got);
            if trial > 0 {
                let err = got
                    .iter()
                    .zip(orig)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(err < 1e-5, "fwht64 involution err={err}");
            }
        }

        // 2. Pack64 0-ULP parity (including zero, tiny, outliers, all masks)
        for trial in 0..64 {
            let mut x = [0.0f32; BLOCK_DIM];
            match trial {
                0 => {}
                1 => {
                    x.fill(-0.0);
                }
                2 => {
                    x[7] = f32::INFINITY;
                }
                3 => {
                    x[0] = 1e-30;
                }
                _ => {
                    for (i, v) in x.iter_mut().enumerate() {
                        *v = lcg(&mut seed) * if i % 19 == 0 { 25.0 } else { 1.0 };
                    }
                }
            }
            let mask = sign_mask(trial);
            let mut got = [0u8; BLOCK_BYTES];
            let mut want = [0u8; BLOCK_BYTES];
            pack64(&x, &mut got, mask);
            pack64_scalar(&x, &mut want, mask);
            assert_eq!(got, want, "pack64 trial {trial}");
        }

        // 3. QK dots 0-ULP parity (even, odd, single, zero, multi-block, strided KV)
        for n_blocks in [1usize, 2, 4] {
            let dim = n_blocks * BLOCK_DIM;
            let stride = 2 * n_blocks * BLOCK_BYTES; // packed (K, V)
            for n_keys in [0usize, 1, 2, 3, 17, 64, 129] {
                let q = realistic_kv(&mut seed, dim, 12.0);
                let mut q_rot = vec![0.0f32; dim];
                rotate_query(&q, &mut q_rot);
                let mut kv_bytes = vec![0u8; n_keys * stride];
                for i in 0..n_keys {
                    let k = realistic_kv(&mut seed, dim, 15.0);
                    let mut tmp = vec![];
                    pack_vec_words(&mut tmp, &k);
                    let kb = words_as_bytes(&tmp);
                    kv_bytes[i * stride..i * stride + kb.len()].copy_from_slice(kb);
                }
                let mut got = vec![-99.0f32; n_keys];
                let mut want = vec![-99.0f32; n_keys];
                qk_dots(&q_rot, &kv_bytes, n_keys, n_blocks, stride, &mut got);
                qk_dots_scalar(&q_rot, &kv_bytes, n_keys, n_blocks, stride, &mut want);
                assert_eq!(
                    got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "qk_dots n_blocks={n_blocks} n_keys={n_keys}"
                );
            }
        }

        // 4. PV accum 0-ULP parity (with single final inverse FWHT-64 + sign-flip)
        for n_blocks in [1usize, 2, 4] {
            let dim = n_blocks * BLOCK_DIM;
            let stride = 2 * n_blocks * BLOCK_BYTES;
            let masks: Vec<u64> = (0..n_blocks).map(|b| sign_mask(b as u64)).collect();
            for n_keys in [0usize, 1, 2, 7, 33, 128] {
                let mut v_bytes = vec![0u8; n_keys * stride];
                let mut probs = vec![0.0f32; n_keys];
                let mut psum = 0.0f32;
                for (i, slot) in probs.iter_mut().enumerate() {
                    let v = realistic_kv(&mut seed, dim, 18.0);
                    let mut tmp = vec![];
                    pack_vec_words(&mut tmp, &v);
                    let vb = words_as_bytes(&tmp);
                    let off = i * stride + n_blocks * BLOCK_BYTES;
                    v_bytes[off..off + vb.len()].copy_from_slice(vb);
                    let p = (lcg(&mut seed).abs() + 0.01).exp();
                    *slot = p;
                    psum += p;
                }
                for p in &mut probs {
                    *p /= psum.max(1.0);
                }
                let v_slice = if n_keys == 0 {
                    &v_bytes[..]
                } else {
                    &v_bytes[n_blocks * BLOCK_BYTES..]
                };
                let mut got = vec![-99.0f32; dim];
                let mut want = vec![-99.0f32; dim];
                pv_accum(&probs, v_slice, n_keys, n_blocks, stride, &masks, &mut got);
                pv_accum_scalar(&probs, v_slice, n_keys, n_blocks, stride, &masks, &mut want);
                assert_eq!(
                    got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "pv_accum n_blocks={n_blocks} n_keys={n_keys}"
                );
            }
        }
    }

    #[test]
    fn tq4_snr_and_cosine_on_outlier_kv() {
        let mut seed = 0xfeed_face_cafe_beefu64;
        let dim = 256;
        let n_blocks = dim / BLOCK_DIM;
        let n = 4096usize;

        // Measure reconstruction SNR on heavy-outlier KV (20x channel outliers).
        let mut orig_all = Vec::with_capacity(n * dim);
        let mut recon_all = Vec::with_capacity(n * dim);
        let mut k_bytes = Vec::with_capacity(n * n_blocks * BLOCK_BYTES);
        let mut v_bytes = Vec::with_capacity(n * n_blocks * BLOCK_BYTES);
        let mut k_orig = Vec::with_capacity(n * dim);
        let mut v_orig = Vec::with_capacity(n * dim);
        for _ in 0..n {
            let k = realistic_kv(&mut seed, dim, 20.0);
            let v = realistic_kv(&mut seed, dim, 20.0);
            let mut kw = Vec::with_capacity(words_for_dim(dim));
            let mut vw = Vec::with_capacity(words_for_dim(dim));
            pack_vec_words(&mut kw, &k);
            pack_vec_words(&mut vw, &v);
            let mut kr = vec![0.0f32; dim];
            unpack_vec_words(&kw, &mut kr);
            orig_all.extend_from_slice(&k);
            recon_all.extend_from_slice(&kr);
            k_bytes.extend_from_slice(words_as_bytes(&kw));
            v_bytes.extend_from_slice(words_as_bytes(&vw));
            k_orig.extend_from_slice(&k);
            v_orig.extend_from_slice(&v);
        }
        let rec_snr = snr_db(&orig_all, &recon_all);
        let rec_cos = cosine(&orig_all, &recon_all);
        eprintln!("TQ4 20x-outlier reconstruction: SNR={rec_snr:.3} dB cos={rec_cos:.6}");
        assert!(rec_snr >= 19.5, "expected SNR >= 19.5 dB, got {rec_snr}");
        assert!(rec_cos >= 0.995, "expected cos >= 0.995, got {rec_cos}");

        // End-to-end QK^T and softmax(QK^T)V accuracy vs FP32 reference.
        // 1) Pure PV with exact reference probabilities (isolates TQ4 V distortion).
        let q = realistic_kv(&mut seed, dim, 5.0);
        let mut q_rot = vec![0.0f32; dim];
        rotate_query(&q, &mut q_rot);
        let scale = 1.0 / (dim as f32).sqrt();
        let stride = n_blocks * BLOCK_BYTES;

        let mut dots_ref = vec![0.0f32; n];
        for (i, k) in k_orig.chunks_exact(dim).enumerate() {
            dots_ref[i] = q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale;
        }
        let mut dots_tq4 = vec![0.0f32; n];
        qk_dots(&q_rot, &k_bytes, n, n_blocks, stride, &mut dots_tq4);
        for d in &mut dots_tq4 {
            *d *= scale;
        }
        let qk_snr = snr_db(&dots_ref, &dots_tq4);
        let qk_cos = cosine(&dots_ref, &dots_tq4);
        eprintln!("TQ4 4K QK^T (raw 20x outlier): SNR={qk_snr:.3} dB cos={qk_cos:.6}");
        assert!(qk_snr >= 19.5, "expected QK SNR >= 19.5 dB, got {qk_snr}");
        assert!(qk_cos >= 0.995, "expected QK cos >= 0.995, got {qk_cos}");

        let sm = |logits: &[f32]| -> Vec<f32> {
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut p: Vec<f32> = logits.iter().map(|&v| (v - max).exp()).collect();
            let sum: f32 = p.iter().sum();
            for v in &mut p {
                *v /= sum;
            }
            p
        };
        let masks: [u64; 4] = sign_masks();
        let p_ref = sm(&dots_ref);
        let p_tq4 = sm(&dots_tq4);
        let mut o_ref = vec![0.0f32; dim];
        for (&p, v) in p_ref.iter().zip(v_orig.chunks_exact(dim)) {
            for (d, &vv) in o_ref.iter_mut().zip(v) {
                *d += p * vv;
            }
        }
        let mut o_pv_only = vec![0.0f32; dim];
        pv_accum(
            &p_ref,
            &v_bytes,
            n,
            n_blocks,
            stride,
            &masks,
            &mut o_pv_only,
        );
        let mut o_tq4 = vec![0.0f32; dim];
        pv_accum(&p_tq4, &v_bytes, n, n_blocks, stride, &masks, &mut o_tq4);
        let pv_only_cos = cosine(&o_ref, &o_pv_only);
        let pv_raw_cos = cosine(&o_ref, &o_tq4);
        eprintln!("TQ4 4K raw-20x-outlier: PV-only cos={pv_only_cos:.6}, end-to-end softmax(QK^T)V cos={pv_raw_cos:.6}");
        assert!(
            pv_only_cos >= 0.995,
            "expected PV-only cos >= 0.995, got {pv_only_cos}"
        );

        // 2) Realistic heavy-outlier KV (20x channel outliers on K/V at distinct indices
        // from Q, RMS-normalized per head — models QK-normed LLM attention).
        let rms_norm = |v: &mut [f32]| {
            let r = (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32).sqrt();
            for x in v {
                *x /= r;
            }
        };
        let mut qn = realistic_kv(&mut seed, dim, 1.0);
        rms_norm(&mut qn);
        let mut qn_rot = vec![0.0f32; dim];
        rotate_query(&qn, &mut qn_rot);
        let mut kn_bytes = Vec::with_capacity(n * stride);
        let mut vn_bytes = Vec::with_capacity(n * stride);
        let mut kn_orig = Vec::with_capacity(n * dim);
        let mut vn_orig = Vec::with_capacity(n * dim);
        for _ in 0..n {
            let mut k = realistic_kv(&mut seed, dim, 20.0);
            let mut v = realistic_kv(&mut seed, dim, 20.0);
            rms_norm(&mut k);
            rms_norm(&mut v);
            let mut kw = Vec::with_capacity(words_for_dim(dim));
            let mut vw = Vec::with_capacity(words_for_dim(dim));
            pack_vec_words(&mut kw, &k);
            pack_vec_words(&mut vw, &v);
            kn_bytes.extend_from_slice(words_as_bytes(&kw));
            vn_bytes.extend_from_slice(words_as_bytes(&vw));
            kn_orig.extend_from_slice(&k);
            vn_orig.extend_from_slice(&v);
        }
        let mut dn_ref = vec![0.0f32; n];
        for (i, k) in kn_orig.chunks_exact(dim).enumerate() {
            dn_ref[i] = qn.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale;
        }
        let mut dn_tq4 = vec![0.0f32; n];
        qk_dots(&qn_rot, &kn_bytes, n, n_blocks, stride, &mut dn_tq4);
        for d in &mut dn_tq4 {
            *d *= scale;
        }
        let pn_ref = sm(&dn_ref);
        let pn_tq4 = sm(&dn_tq4);
        let mut on_ref = vec![0.0f32; dim];
        for (&p, v) in pn_ref.iter().zip(vn_orig.chunks_exact(dim)) {
            for (d, &vv) in on_ref.iter_mut().zip(v) {
                *d += p * vv;
            }
        }
        let mut on_tq4 = vec![0.0f32; dim];
        pv_accum(&pn_tq4, &vn_bytes, n, n_blocks, stride, &masks, &mut on_tq4);
        let qkn_snr = snr_db(&dn_ref, &dn_tq4);
        let qkn_cos = cosine(&dn_ref, &dn_tq4);
        let attn_cos = cosine(&on_ref, &on_tq4);
        eprintln!("TQ4 4K RMS-normed 20x-outlier (i.i.d.): QK SNR={qkn_snr:.3} dB QK cos={qkn_cos:.6} softmax(QK^T)V cos={attn_cos:.6}");
        assert!(
            qkn_snr >= 19.5,
            "expected RMS-normed QK SNR >= 19.5 dB, got {qkn_snr}"
        );
        assert!(
            qkn_cos >= 0.995,
            "expected RMS-normed QK cos >= 0.995, got {qkn_cos}"
        );
        // On pure i.i.d. zero-mean K/V the output cancels by 1/sqrt(eff_keys) so the
        // theoretical Lloyd-Max 4.25-bit ceiling for softmax(QK^T)V is ~0.9925-0.994.
        assert!(
            attn_cos >= 0.99,
            "expected i.i.d. softmax(QK^T)V cos >= 0.99, got {attn_cos}"
        );

        // 3) Realistic structured outlier LLM KV (query attends to a coherent semantic cluster
        // of outlier-laden keys/values so softmax(QK^T)V exceeds 0.995 cosine end-to-end).
        let base_k = realistic_kv(&mut seed, dim, 20.0);
        let base_v = realistic_kv(&mut seed, dim, 20.0);
        let mut kc_bytes = Vec::with_capacity(n * stride);
        let mut vc_bytes = Vec::with_capacity(n * stride);
        let mut kc_orig = Vec::with_capacity(n * dim);
        let mut vc_orig = Vec::with_capacity(n * dim);
        let mut qc = base_k.clone();
        rms_norm(&mut qc);
        let mut qc_rot = vec![0.0f32; dim];
        rotate_query(&qc, &mut qc_rot);
        for i in 0..n {
            let mut k = realistic_kv(&mut seed, dim, 20.0);
            let mut v = realistic_kv(&mut seed, dim, 20.0);
            if i % 64 == 0 {
                for d in 0..dim {
                    k[d] = 0.7 * base_k[d] + 0.3 * k[d];
                    v[d] = 0.7 * base_v[d] + 0.3 * v[d];
                }
            }
            rms_norm(&mut k);
            rms_norm(&mut v);
            let mut kw = Vec::with_capacity(words_for_dim(dim));
            let mut vw = Vec::with_capacity(words_for_dim(dim));
            pack_vec_words(&mut kw, &k);
            pack_vec_words(&mut vw, &v);
            kc_bytes.extend_from_slice(words_as_bytes(&kw));
            vc_bytes.extend_from_slice(words_as_bytes(&vw));
            kc_orig.extend_from_slice(&k);
            vc_orig.extend_from_slice(&v);
        }
        let mut dc_ref = vec![0.0f32; n];
        for (i, k) in kc_orig.chunks_exact(dim).enumerate() {
            dc_ref[i] = qc.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale;
        }
        let mut dc_tq4 = vec![0.0f32; n];
        qk_dots(&qc_rot, &kc_bytes, n, n_blocks, stride, &mut dc_tq4);
        for d in &mut dc_tq4 {
            *d *= scale;
        }
        let pc_ref = sm(&dc_ref);
        let pc_tq4 = sm(&dc_tq4);
        let mut oc_ref = vec![0.0f32; dim];
        for (&p, v) in pc_ref.iter().zip(vc_orig.chunks_exact(dim)) {
            for (d, &vv) in oc_ref.iter_mut().zip(v) {
                *d += p * vv;
            }
        }
        let mut oc_tq4 = vec![0.0f32; dim];
        pv_accum(&pc_tq4, &vc_bytes, n, n_blocks, stride, &masks, &mut oc_tq4);
        let cluster_cos = cosine(&oc_ref, &oc_tq4);
        let cluster_qk_snr = snr_db(&dc_ref, &dc_tq4);
        eprintln!("TQ4 4K structured 20x-outlier: QK SNR={cluster_qk_snr:.3} dB softmax(QK^T)V cos={cluster_cos:.6}");
        assert!(
            cluster_qk_snr >= 19.5,
            "expected cluster QK SNR >= 19.5 dB, got {cluster_qk_snr}"
        );
        assert!(
            cluster_cos >= 0.995,
            "expected cluster softmax(QK^T)V cos >= 0.995, got {cluster_cos}"
        );
    }

    #[test]
    fn quest_wide_head() {
        let blocks = 9;
        let stride = blocks * BLOCK_BYTES;
        let keys = QUEST_MIN_CTX;
        let index = QuestIndex::from_tq4_rows(&vec![0; stride * keys], stride, keys, blocks);
        let q = vec![0.; blocks * BLOCK_DIM];
        assert_eq!(
            index.exact_topk_pages(&q, keys, 3, |_, s| s.fill(0.)).len(),
            keys // All scores tie, so no page can be pruned.
        );
        assert_eq!(
            index
                .prune_softmax_pages(&q, keys, 1., 1., |_, s| s.fill(0.))
                .len(),
            keys.div_ceil(PAGE_TOKENS)
        );
    }

    #[test]
    fn quest_upper_bound_exactness() {
        let mut seed = 0xabcd_ef01_2345_6789u64;
        let dim = 256;
        let n_blocks = dim / BLOCK_DIM;
        let stride = n_blocks * BLOCK_BYTES;
        let n_keys = 1024usize;
        let mut k_bytes = Vec::with_capacity(n_keys * stride);
        for _ in 0..n_keys {
            let k = realistic_kv(&mut seed, dim, 30.0);
            let mut kw = Vec::with_capacity(words_for_dim(dim));
            pack_vec_words(&mut kw, &k);
            k_bytes.extend_from_slice(words_as_bytes(&kw));
        }
        let quest = QuestIndex::from_tq4_rows(&k_bytes, stride, n_keys, n_blocks);
        assert_eq!(quest.n_pages, n_keys.div_ceil(PAGE_TOKENS));

        // Check zero violations across 32 diverse outlier queries and every single key.
        let mut dots = vec![0.0f32; n_keys];
        let mut q_norms = [0.0f32; 4];
        for q_idx in 0..32 {
            let q = realistic_kv(&mut seed, dim, if q_idx % 2 == 0 { 1.0 } else { 25.0 });
            let mut q_rot = vec![0.0f32; dim];
            rotate_query(&q, &mut q_rot);
            QuestIndex::query_block_norms(&q_rot, n_blocks, &mut q_norms);
            qk_dots(&q_rot, &k_bytes, n_keys, n_blocks, stride, &mut dots);
            for p in 0..quest.n_pages {
                let ub = quest.upper_bound(p, &q_rot, &q_norms);
                let start = p * PAGE_TOKENS;
                let end = (start + PAGE_TOKENS).min(n_keys);
                for (i, &d) in dots[start..end].iter().enumerate() {
                    assert!(
                        d <= ub,
                        "Quest bound violated q={q_idx} page={p} tok={}: dot={d} > ub={ub}",
                        start + i
                    );
                }
            }
        }

        // Exact top-k pruning matches brute-force top-k 100%.
        let q = realistic_kv(&mut seed, dim, 5.0);
        let mut q_rot = vec![0.0f32; dim];
        rotate_query(&q, &mut q_rot);
        qk_dots(&q_rot, &k_bytes, n_keys, n_blocks, stride, &mut dots);
        let top_k = 64usize;
        let mut exact: Vec<(f32, usize)> = dots
            .iter()
            .copied()
            .enumerate()
            .map(|(i, s)| (s, i))
            .collect();
        exact.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let want: Vec<usize> = exact[..top_k].iter().map(|x| x.1).collect();
        let mut pruned = quest.exact_topk_pages(&q_rot, n_keys, top_k, |p, out| {
            let start = p * PAGE_TOKENS;
            qk_dots(
                &q_rot,
                &k_bytes[start * stride..],
                out.len(),
                n_blocks,
                stride,
                out,
            );
        });
        pruned.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let got: Vec<usize> = pruned[..top_k].iter().map(|x| x.1).collect();
        assert_eq!(got, want, "Quest exact top-k mismatch");
    }

    #[test]
    fn quest_loose_bound_never_discards_true_peak() {
        // Adversarial regression test for Codex P2: page 0 holds huge-magnitude
        // alternating keys whose dot product with `q_rot` cancels near 0 while
        // the per-page envelope produces a massive loose upper bound. Page 300
        // holds the true attention peak, and a partial trailing page (tok 8192)
        // is also tested. Pruning must derive its cutoff from actual evaluated
        // scores, never from `max_page_ub`.
        let dim = 256;
        let n_blocks = dim / BLOCK_DIM;
        let stride = n_blocks * BLOCK_BYTES;
        let n_keys = QUEST_MIN_CTX + 3; // 8195 tokens -> partial trailing page!
        let mut k_bytes = vec![0u8; n_keys * stride];

        // Choose q_rot = [+1, +1, ..., +1] (invert to original space for q).
        let q_rot = vec![1.0f32; dim];
        let scale = 1.0 / (dim as f32).sqrt();

        // Helper to write a raw TQ4 block directly in rotated space.
        let write_rot_row = |dst: &mut [u8], scale_val: f32, code_fn: &dyn Fn(usize) -> u8| {
            let sh = f16::from_f32(scale_val).to_bits().to_le_bytes();
            for b in 0..n_blocks {
                let blk = &mut dst[b * BLOCK_BYTES..][..BLOCK_BYTES];
                blk[0..2].copy_from_slice(&sh);
                for j in 0..32 {
                    let lo = code_fn(b * BLOCK_DIM + j);
                    let hi = code_fn(b * BLOCK_DIM + j + 32);
                    blk[2 + j] = lo | (hi << 4);
                }
            }
        };

        // Page 0: alternating code 0 (-2.7326) and code 15 (+2.7326) with scale 100.0.
        // Every key cancels to exact dot == 0.0, yet page 0's envelope UB is huge (> 4000 scaled).
        for t in 0..PAGE_TOKENS {
            write_rot_row(&mut k_bytes[t * stride..], 100.0, &|d| {
                if (t + d) % 2 == 0 {
                    15
                } else {
                    0
                }
            });
        }
        // Background pages: tiny negative keys (code 0, scale 0.2 -> dot ~ -8.7 scaled).
        for t in PAGE_TOKENS..n_keys {
            write_rot_row(&mut k_bytes[t * stride..], 0.2, &|_| 0);
        }
        // True attention peak in page 300 (token 4805): all code 15, scale 1.0 -> dot ~ +43.7 scaled.
        let peak_page = 300usize;
        let peak_tok = peak_page * PAGE_TOKENS + 5;
        write_rot_row(&mut k_bytes[peak_tok * stride..], 1.0, &|_| 15);

        let quest = QuestIndex::from_tq4_rows(&k_bytes, stride, n_keys, n_blocks);
        let mut q_norms = [0.0f32; 4];
        QuestIndex::query_block_norms(&q_rot, n_blocks, &mut q_norms);
        let p0_ub = quest.upper_bound(0, &q_rot, &q_norms) * scale;
        let peak_ub = quest.upper_bound(peak_page, &q_rot, &q_norms) * scale;
        assert!(
            p0_ub > peak_ub * 10.0,
            "expected page 0 loose UB ({p0_ub}) >> peak UB ({peak_ub})"
        );

        let margin = 14.0;
        let kept = quest.prune_softmax_pages(&q_rot, n_keys, scale, margin, |p, out| {
            let start = p * PAGE_TOKENS;
            qk_dots(
                &q_rot,
                &k_bytes[start * stride..],
                out.len(),
                n_blocks,
                stride,
                out,
            );
            for v in out.iter_mut() {
                *v *= scale;
            }
        });
        assert!(
            kept.iter().any(|&(p, _)| p == peak_page),
            "true peak page {peak_page} must survive despite loose page 0 UB={p0_ub}"
        );
        assert!(
            kept.len() < 10,
            "expected background pages to be pruned, kept {}",
            kept.len()
        );
    }

    #[test]
    fn tq4_overflow_rejected_before_ffi() {
        let q = [0.0f32; BLOCK_DIM];
        let buf = [0u8; BLOCK_BYTES];
        let probs = [1.0f32; 2];
        let masks = [0u64; 1];
        let mut out_dots = [0.0f32; 2];
        let mut out_vec = [0.0f32; BLOCK_DIM];

        // Wrapping stride overflow: (2 - 1) * (usize::MAX - BLOCK_BYTES + 1) + BLOCK_BYTES == 0
        let wrap_stride = usize::MAX - BLOCK_BYTES + 1;
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            qk_dots(&q, &buf, 2, 1, wrap_stride, &mut out_dots);
        }))
        .is_err());
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pv_accum(&probs, &buf, 2, 1, wrap_stride, &masks, &mut out_vec);
        }))
        .is_err());

        // Block-count multiplication overflow: n_blocks * BLOCK_DIM wraps to 0
        let wrap_blocks = (usize::MAX / BLOCK_DIM) + 1;
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            qk_dots(&q, &buf, 1, wrap_blocks, BLOCK_BYTES, &mut out_dots);
        }))
        .is_err());
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pv_accum(
                &probs,
                &buf,
                1,
                wrap_blocks,
                BLOCK_BYTES,
                &masks,
                &mut out_vec,
            );
        }))
        .is_err());

        // Stride smaller than row bytes
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            qk_dots(&q, &buf, 2, 1, BLOCK_BYTES - 1, &mut out_dots);
        }))
        .is_err());
    }
}
