//! Exact `0-ULP` column-major `ReLU²`-sparse `W2` for shared experts and dense FFNs.
//!
//! Rotates each `rows`-element **column** of `W2` by the orthogonal 128-point signed FWHT
//! `R = H·D`, leaving the `ReLU²` hidden activation `h` unrotated so exact `0.0` entries skip
//! the entire column (`1,728 B = 27 × 64 B` exact cache lines at `rows = 3072`).
//! After summing active columns in rotated space across 8 fixed deterministic shards,
//! applies `R^T` (`rotation::inverse`) once per token.
//!
//! Uses ARMv8.2-A `FMLAL`/`FMLAL2` (`fp16×fp16→f32`) for normal activations `|h| ∈ [1e-2, 1e3]`
//! (bit-exact vs `f16(d * h).mul_add(q, acc)`) and exact `f32` `FMLA` otherwise or when
//! `FEAT_FHM` is unavailable. Skipping `h == 0.0` is `0-ULP` identical to dense evaluation.
//!
//! Total weight bytes equal row-major `Q4_HAD` (`rows * cols / 32 * 18`, zero RAM overhead).

use crate::{Batch, Result, Row};
use half::bf16;

pub(crate) const BYTES_PER_BLOCK: usize = crate::q4::BYTES; // 2 B bf16 scale + 16 B nibbles
const SHARDS: usize = 8;

pub(crate) struct Q4SparseCols {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    /// `[cols]` contiguous column records; each column is `[bf16; groups]` followed by
    /// `[u8; groups * 16]`, where `groups = rows / 32`.
    pub(crate) data: Vec<u8>,
}

impl Q4SparseCols {
    #[inline]
    pub(crate) fn col_stride(rows: usize) -> usize {
        rows / 32 * BYTES_PER_BLOCK
    }

    pub(crate) fn pack_column(col: &mut [f32], dst: &mut [u8]) -> Result<()> {
        let rows = col.len();
        if rows == 0 || !rows.is_multiple_of(128) || dst.len() != Self::col_stride(rows) {
            return Err("invalid sparse Q4 column shape".into());
        }
        crate::rotation::rotate(col);
        let groups = rows / 32;
        let (scales, nibbles) = dst.split_at_mut(groups * 2);
        for ((x, sb), nb) in col
            .as_chunks::<32>()
            .0
            .iter()
            .zip(scales.as_chunks_mut::<2>().0)
            .zip(nibbles.as_chunks_mut::<16>().0)
        {
            if !x.iter().all(|v| v.is_finite()) {
                return Err("nonfinite sparse Q4 weight".into());
            }
            let peak = x
                .iter()
                .copied()
                .fold(0f32, |a, b| if b.abs() > a.abs() { b } else { a });
            let scale = bf16::from_f32(peak / -8.0);
            sb.copy_from_slice(&scale.to_le_bytes());
            let d = scale.to_f32();
            let code = |v: f32| {
                if d == 0.0 {
                    8u8
                } else {
                    ((v / d).round_ties_even().clamp(-8.0, 7.0) as i8 + 8) as u8
                }
            };
            for j in 0..16 {
                nb[j] = code(x[j]) | (code(x[j + 16]) << 4);
            }
        }
        Ok(())
    }

    #[inline]
    fn accum_chunk32_scalar(
        &self,
        col_ptrs: &[*const u8],
        h_vals: &[f32],
        acc: &mut [f32; 32],
        block: usize,
    ) {
        let groups = self.rows / 32;
        let scale_off = block * 2;
        let nib_off = groups * 2 + block * 16;
        for (&ptr, &hv) in col_ptrs.iter().zip(h_vals) {
            // SAFETY: caller built col_ptrs from `self.data` with exact column stride.
            let (s0, s1, nib) = unsafe {
                let s0 = *ptr.add(scale_off);
                let s1 = *ptr.add(scale_off + 1);
                let nib = std::slice::from_raw_parts(ptr.add(nib_off), 16);
                (s0, s1, nib)
            };
            let d = bf16::from_le_bytes([s0, s1]).to_f32();
            let s = d * hv;
            for j in 0..16 {
                let byte = nib[j];
                let lo = (i32::from(byte & 15) - 8) as f32;
                let hi = (i32::from(byte >> 4) - 8) as f32;
                acc[j] = s.mul_add(lo, acc[j]);
                acc[j + 16] = s.mul_add(hi, acc[j + 16]);
            }
        }
    }

    #[inline]
    fn accum_cols_fhm_m1(&self, col_ptrs: &[*const u8], h_vals: &[f32], acc: &mut [f32]) {
        #[cfg(nemo_block_asm)]
        if !col_ptrs.is_empty()
            && (self.rows / 32).is_multiple_of(2)
            && std::arch::is_aarch64_feature_detected!("fhm")
        {
            unsafe extern "C" {
                fn nemo_q4_sparse_cols_fhm_m1(
                    col_ptrs: *const *const u8,
                    h_vals: *const f32,
                    count: usize,
                    acc: *mut f32,
                    groups: usize,
                );
            }
            let groups = self.rows / 32;
            // SAFETY: fhm detected, pointers reference valid `self.data` columns with even `groups`.
            unsafe {
                nemo_q4_sparse_cols_fhm_m1(
                    col_ptrs.as_ptr(),
                    h_vals.as_ptr(),
                    col_ptrs.len(),
                    acc.as_mut_ptr(),
                    groups,
                );
            }
            return;
        }
        self.accum_cols_m1(col_ptrs, h_vals, acc);
    }

    #[inline]
    fn accum_cols_m1(&self, col_ptrs: &[*const u8], h_vals: &[f32], acc: &mut [f32]) {
        #[cfg(nemo_block_asm)]
        if !col_ptrs.is_empty() && (self.rows / 32).is_multiple_of(2) {
            unsafe extern "C" {
                fn nemo_q4_sparse_cols_m1(
                    col_ptrs: *const *const u8,
                    h_vals: *const f32,
                    count: usize,
                    acc: *mut f32,
                    groups: usize,
                );
            }
            let groups = self.rows / 32;
            // SAFETY: all pointers reference valid `self.data` columns with even `groups`.
            unsafe {
                nemo_q4_sparse_cols_m1(
                    col_ptrs.as_ptr(),
                    h_vals.as_ptr(),
                    col_ptrs.len(),
                    acc.as_mut_ptr(),
                    groups,
                );
            }
            return;
        }
        let groups = self.rows / 32;
        for b in 0..groups {
            let dst: &mut [f32; 32] = (&mut acc[b * 32..][..32]).try_into().unwrap();
            self.accum_chunk32_scalar(col_ptrs, h_vals, dst, b);
        }
    }

    #[inline]
    fn accum_cols_fhm_b4(&self, col_ptrs: &[*const u8], h_vals: &[[f32; 4]], accs: [*mut f32; 4]) {
        #[cfg(nemo_block_asm)]
        if !col_ptrs.is_empty() && self.rows >= 32 && std::arch::is_aarch64_feature_detected!("fhm")
        {
            unsafe extern "C" {
                fn nemo_q4_sparse_cols_fhm_b4(
                    col_ptrs: *const *const u8,
                    h_vals: *const [f32; 4],
                    count: usize,
                    accs: *const *mut f32,
                    groups: usize,
                );
            }
            let groups = self.rows / 32;
            // SAFETY: fhm detected, col_ptrs reference valid columns, accs point to 4 disjoint
            // `self.rows`-float buffers.
            unsafe {
                nemo_q4_sparse_cols_fhm_b4(
                    col_ptrs.as_ptr(),
                    h_vals.as_ptr(),
                    col_ptrs.len(),
                    accs.as_ptr(),
                    groups,
                );
            }
            return;
        }
        self.accum_cols_f32_b4(col_ptrs, h_vals, accs);
    }

    #[inline]
    fn accum_cols_f32_b4(&self, col_ptrs: &[*const u8], h_vals: &[[f32; 4]], accs: [*mut f32; 4]) {
        #[cfg(nemo_block_asm)]
        if !col_ptrs.is_empty() && self.rows >= 32 {
            unsafe extern "C" {
                fn nemo_q4_sparse_cols_f32_b4(
                    col_ptrs: *const *const u8,
                    h_vals: *const [f32; 4],
                    count: usize,
                    accs: *const *mut f32,
                    groups: usize,
                );
            }
            let groups = self.rows / 32;
            // SAFETY: col_ptrs reference valid columns, accs point to 4 disjoint `self.rows`-float
            // buffers.
            unsafe {
                nemo_q4_sparse_cols_f32_b4(
                    col_ptrs.as_ptr(),
                    h_vals.as_ptr(),
                    col_ptrs.len(),
                    accs.as_ptr(),
                    groups,
                );
            }
            return;
        }
        let groups = self.rows / 32;
        for (lane, &acc_ptr) in accs.iter().enumerate() {
            let acc = unsafe { std::slice::from_raw_parts_mut(acc_ptr, self.rows) };
            for b in 0..groups {
                let dst: &mut [f32; 32] = (&mut acc[b * 32..][..32]).try_into().unwrap();
                for (&ptr, hv4) in col_ptrs.iter().zip(h_vals) {
                    let hv = hv4[lane];
                    if hv == 0.0 {
                        continue;
                    }
                    self.accum_chunk32_scalar(&[ptr], &[hv], dst, b);
                }
            }
        }
    }

    /// Exact `0-ULP` sparse matvec/matbatch skipping every column with `h[c] == 0.0`.
    /// For `x.len() >= 2`, dispatches ALL `SHARDS = 8` shards ONCE per batch and processes
    /// 4-token tiles via union-active multi-lane kernels (`nemo_q4_sparse_cols_{fhm,f32}_b4`)
    /// so each active Q4 column is loaded and unpacked once across all 4 tokens while keeping
    /// exact bit-identical arithmetic to 1-token evaluation.
    pub(crate) fn apply(&self, x: &[Row]) -> Batch {
        if x.len() == 1 {
            self.apply_fhm(x)
        } else {
            self.apply_batched_fhm(x)
        }
    }

    fn apply_batched_fhm(&self, x: &[Row]) -> Batch {
        use std::cell::RefCell;
        #[derive(Default)]
        struct BatchScratch {
            fhm_ptrs: Vec<*const u8>,
            fhm_vals: Vec<[f32; 4]>,
            f32_ptrs: Vec<*const u8>,
            f32_vals: Vec<[f32; 4]>,
            dummy: Vec<f32>,
        }
        thread_local! {
            static BS: RefCell<BatchScratch> = RefCell::new(BatchScratch::default());
            static BPARTIALS: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
        }
        if x.is_empty() {
            return Vec::new();
        }
        let rows = self.rows;
        let cols = self.cols;
        let n_tok = x.len();
        for h in x {
            assert_eq!(h.len(), cols);
        }
        let stride = Self::col_stride(rows);
        let shard_cols = cols.div_ceil(SHARDS);
        let mut out = Vec::with_capacity(n_tok);
        BPARTIALS.with(|cell| {
            let mut partials = cell.borrow_mut();
            // Chunk at 16 tokens so thread-local `BPARTIALS` stays bounded (<= 1.5 MiB at D=3072)
            // while still issuing a single 8-shard dispatch for M=2..8 verification and M=16 tiles.
            for chunk in x.chunks(16) {
                let cn = chunk.len();
                let shard_stride = cn * rows;
                partials.resize(SHARDS * shard_stride, 0.0);
                partials[..SHARDS * shard_stride].fill(0.0);
                let data = &self.data;
                crate::dispatch::chunks(
                    &mut partials[..SHARDS * shard_stride],
                    shard_stride,
                    1,
                    |s, shard_acc| {
                        let start = s * shard_cols;
                        let end = (start + shard_cols).min(cols);
                        if start >= end {
                            return;
                        }
                        BS.with(|bc| {
                            let mut ws = bc.borrow_mut();
                            let mut base_tok = 0;
                            while base_tok < cn {
                                let t_len = (cn - base_tok).min(4);
                                ws.fhm_ptrs.clear();
                                ws.fhm_vals.clear();
                                ws.f32_ptrs.clear();
                                ws.f32_vals.clear();
                                let rows_x = &chunk[base_tok..base_tok + t_len];
                                for c in start..end {
                                    let mut fhm_v = [0.0f32; 4];
                                    let mut f32_v = [0.0f32; 4];
                                    let mut any_fhm = false;
                                    let mut any_f32 = false;
                                    for (lane, h) in rows_x.iter().enumerate() {
                                        let hv = h[c];
                                        if hv == 0.0 {
                                            continue;
                                        }
                                        if (1e-2..=1e3).contains(&hv.abs()) {
                                            fhm_v[lane] = hv;
                                            any_fhm = true;
                                        } else {
                                            f32_v[lane] = hv;
                                            any_f32 = true;
                                        }
                                    }
                                    if any_fhm || any_f32 {
                                        // SAFETY: `c < cols`, stride matches `self.data.len() / cols`.
                                        let ptr = unsafe { data.as_ptr().add(c * stride) };
                                        if any_fhm {
                                            ws.fhm_ptrs.push(ptr);
                                            ws.fhm_vals.push(fhm_v);
                                        }
                                        if any_f32 {
                                            ws.f32_ptrs.push(ptr);
                                            ws.f32_vals.push(f32_v);
                                        }
                                    }
                                }
                                let mut accs = [std::ptr::null_mut(); 4];
                                // SAFETY: `shard_acc[base_tok * rows .. (base_tok + t_len) * rows]`
                                // holds `t_len` disjoint `rows`-float slices.
                                for (lane, slot) in accs.iter_mut().enumerate().take(t_len) {
                                    *slot = unsafe {
                                        shard_acc.as_mut_ptr().add((base_tok + lane) * rows)
                                    };
                                }
                                if t_len < 4 {
                                    // Keep dummy pointers distinct even though zero lanes are skipped.
                                    ws.dummy.resize((4 - t_len) * rows, 0.0);
                                    for (i, slot) in accs.iter_mut().enumerate().skip(t_len) {
                                        *slot = unsafe {
                                            ws.dummy.as_mut_ptr().add((i - t_len) * rows)
                                        };
                                    }
                                }
                                self.accum_cols_fhm_b4(&ws.fhm_ptrs, &ws.fhm_vals, accs);
                                self.accum_cols_f32_b4(&ws.f32_ptrs, &ws.f32_vals, accs);
                                base_tok += t_len;
                            }
                        });
                    },
                );
                for t in 0..cn {
                    let mut y = vec![0.0f32; rows];
                    for s in 0..SHARDS {
                        let part = &partials[s * shard_stride + t * rows..][..rows];
                        for (dst, &v) in y.iter_mut().zip(part) {
                            *dst += v;
                        }
                    }
                    crate::rotation::inverse(&mut y);
                    out.push(y);
                }
            }
        });
        out
    }

    fn apply_fhm(&self, x: &[Row]) -> Batch {
        use std::cell::RefCell;
        #[derive(Default)]
        struct WorkerScratch {
            fhm_ptrs: Vec<*const u8>,
            fhm_vals: Vec<f32>,
            f32_ptrs: Vec<*const u8>,
            f32_vals: Vec<f32>,
        }
        thread_local! {
            static WS: RefCell<WorkerScratch> = RefCell::new(WorkerScratch::default());
            static PARTIALS: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
        }
        let rows = self.rows;
        let cols = self.cols;
        let stride = Self::col_stride(rows);
        let shard_cols = cols.div_ceil(SHARDS);
        let mut out = Vec::with_capacity(x.len());
        PARTIALS.with(|cell| {
            let mut partials = cell.borrow_mut();
            partials.resize(SHARDS * rows, 0.0);
            for h in x {
                assert_eq!(h.len(), cols);
                partials.fill(0.0);
                let data = &self.data;
                crate::dispatch::chunks(&mut partials, rows, 1, |s, acc| {
                    let start = s * shard_cols;
                    let end = (start + shard_cols).min(cols);
                    if start >= end {
                        return;
                    }
                    WS.with(|wc| {
                        let mut ws = wc.borrow_mut();
                        ws.fhm_ptrs.clear();
                        ws.fhm_vals.clear();
                        ws.f32_ptrs.clear();
                        ws.f32_vals.clear();
                        for (c, &hv) in h[start..end].iter().enumerate() {
                            if hv == 0.0 {
                                continue;
                            }
                            // SAFETY: `(start + c) < cols`, stride matches `self.data.len() / cols`.
                            let ptr = unsafe { data.as_ptr().add((start + c) * stride) };
                            let a = hv.abs();
                            if (1e-2..=1e3).contains(&a) {
                                ws.fhm_ptrs.push(ptr);
                                ws.fhm_vals.push(hv);
                            } else {
                                ws.f32_ptrs.push(ptr);
                                ws.f32_vals.push(hv);
                            }
                        }
                        self.accum_cols_fhm_m1(&ws.fhm_ptrs, &ws.fhm_vals, acc);
                        self.accum_cols_m1(&ws.f32_ptrs, &ws.f32_vals, acc);
                    });
                });
                let mut y = vec![0.0f32; rows];
                for s in 0..SHARDS {
                    let part = &partials[s * rows..][..rows];
                    for (dst, &v) in y.iter_mut().zip(part) {
                        *dst += v;
                    }
                }
                crate::rotation::inverse(&mut y);
                out.push(y);
            }
        });
        out
    }

    /// Reference dense `f32` evaluation (multiplying ALL columns, including zeros).
    #[cfg(test)]
    fn apply_f32(&self, x: &[Row]) -> Batch {
        let rows = self.rows;
        let cols = self.cols;
        let stride = Self::col_stride(rows);
        let shard_cols = cols.div_ceil(SHARDS);
        let mut out = Vec::with_capacity(x.len());
        let mut partials = vec![0.0f32; SHARDS * rows];
        for h in x {
            assert_eq!(h.len(), cols);
            partials.fill(0.0);
            let data = &self.data;
            crate::dispatch::chunks(&mut partials, rows, 1, |s, acc| {
                let start = s * shard_cols;
                let end = (start + shard_cols).min(cols);
                if start >= end {
                    return;
                }
                let mut ptrs = Vec::with_capacity((end - start) / 2);
                let mut vals = Vec::with_capacity((end - start) / 2);
                for (c, &hv) in h[start..end].iter().enumerate() {
                    if hv != 0.0 {
                        // SAFETY: `(start + c) < cols`, stride matches `self.data.len() / cols`.
                        ptrs.push(unsafe { data.as_ptr().add((start + c) * stride) });
                        vals.push(hv);
                    }
                }
                if !ptrs.is_empty() {
                    self.accum_cols_m1(&ptrs, &vals, acc);
                }
            });
            let mut y = vec![0.0f32; rows];
            for s in 0..SHARDS {
                let part = &partials[s * rows..][..rows];
                for (dst, &v) in y.iter_mut().zip(part) {
                    *dst += v;
                }
            }
            crate::rotation::inverse(&mut y);
            out.push(y);
        }
        out
    }

    /// Reference dense evaluation (multiplying ALL columns, including zeros) for `0-ULP` parity.
    #[cfg(test)]
    fn apply_dense_ref(&self, x: &Batch) -> Batch {
        let rows = self.rows;
        let cols = self.cols;
        let stride = Self::col_stride(rows);
        let groups = rows / 32;
        let shard_cols = cols.div_ceil(SHARDS);
        x.iter()
            .map(|h| {
                let mut y = vec![0.0f32; rows];
                for s in 0..SHARDS {
                    let start = s * shard_cols;
                    let end = (start + shard_cols).min(cols);
                    let mut acc = vec![0.0f32; rows];
                    let ptrs: Vec<*const u8> = (start..end)
                        .map(|c| unsafe { self.data.as_ptr().add(c * stride) })
                        .collect();
                    let vals = &h[start..end];
                    for b in 0..groups {
                        let dst: &mut [f32; 32] = (&mut acc[b * 32..][..32]).try_into().unwrap();
                        self.accum_chunk32_scalar(&ptrs, vals, dst, b);
                    }
                    for (dst, &v) in y.iter_mut().zip(&acc) {
                        *dst += v;
                    }
                }
                crate::rotation::inverse(&mut y);
                y
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;

    fn make_cols(rows: usize, cols: usize) -> Q4SparseCols {
        let stride = Q4SparseCols::col_stride(rows);
        let mut data = vec![0u8; cols * stride];
        let mut seed = 42u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };
        data.par_chunks_exact_mut(stride).for_each(|dst| {
            let mut s = (dst.as_ptr() as usize as u32) ^ 0x9e37_79b9;
            let mut col: Vec<f32> = (0..rows)
                .map(|_| {
                    s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                    (s as i32 as f32) / 2147483648.0
                })
                .collect();
            Q4SparseCols::pack_column(&mut col, dst).unwrap();
        });
        let _ = next();
        Q4SparseCols { rows, cols, data }
    }

    #[test]
    fn sparse_w2_zero_ulp_parity() {
        let rows = 256;
        let cols = 512;
        let w = make_cols(rows, cols);
        let mut h = vec![0.0f32; cols];
        for (i, v) in h.iter_mut().enumerate() {
            if i == 0 {
                *v = 1e-4; // below fhm range -> exact f32 path
            } else if i == 1 {
                *v = 5000.0; // above fhm range -> exact f32 path
            } else if i % 10 < 3 {
                *v = ((i as f32 * 0.37).sin() * 2.5).powi(2);
            } else if i % 2 == 0 {
                *v = -0.0;
            }
        }
        let batch = vec![h, vec![0.0f32; cols]];
        let want = w.apply_dense_ref(&batch);
        let got_col = w.apply_f32(&batch);
        for t in 0..batch.len() {
            for r in 0..rows {
                assert_eq!(
                    got_col[t][r].to_bits(),
                    want[t][r].to_bits(),
                    "col t={t} r={r}"
                );
            }
        }
        // Verify exact end-to-end `apply` (mixed FMLAL/FMLAL2 + f32 boundary fallback + -0.0/+0.0).
        let stride = Q4SparseCols::col_stride(rows);
        let groups = rows / 32;
        let shard_cols = cols.div_ceil(SHARDS);
        let got_apply = w.apply(&batch);
        #[cfg(nemo_block_asm)]
        let use_fhm = std::arch::is_aarch64_feature_detected!("fhm");
        #[cfg(not(nemo_block_asm))]
        let use_fhm = false;
        for (t, hv_row) in batch.iter().enumerate() {
            let mut ref_y = vec![0.0f32; rows];
            for s in 0..SHARDS {
                let start = s * shard_cols;
                let end = (start + shard_cols).min(cols);
                let mut acc = vec![0.0f32; rows];
                for pass_fhm in [true, false] {
                    for (c, &hv) in hv_row[start..end].iter().enumerate() {
                        if hv == 0.0 {
                            continue;
                        }
                        let in_fhm = (1e-2..=1e3).contains(&hv.abs());
                        if in_fhm != pass_fhm {
                            continue;
                        }
                        let ptr = unsafe { w.data.as_ptr().add((start + c) * stride) };
                        for b in 0..groups {
                            let s0 = unsafe { *ptr.add(b * 2) };
                            let s1 = unsafe { *ptr.add(b * 2 + 1) };
                            let d = bf16::from_le_bytes([s0, s1]).to_f32();
                            let sf = if pass_fhm && use_fhm {
                                half::f16::from_f32(d * hv).to_f32()
                            } else {
                                d * hv
                            };
                            let nib = unsafe {
                                std::slice::from_raw_parts(ptr.add(groups * 2 + b * 16), 16)
                            };
                            for j in 0..16 {
                                let lo = (i32::from(nib[j] & 15) - 8) as f32;
                                let hi = (i32::from(nib[j] >> 4) - 8) as f32;
                                acc[b * 32 + j] = sf.mul_add(lo, acc[b * 32 + j]);
                                acc[b * 32 + j + 16] = sf.mul_add(hi, acc[b * 32 + j + 16]);
                            }
                        }
                    }
                }
                for (dst, &v) in ref_y.iter_mut().zip(&acc) {
                    *dst += v;
                }
            }
            crate::rotation::inverse(&mut ref_y);
            for r in 0..rows {
                assert_eq!(
                    got_apply[t][r].to_bits(),
                    ref_y[r].to_bits(),
                    "apply t={t} r={r} got={} want={}",
                    got_apply[t][r],
                    ref_y[r]
                );
            }
        }
        // Verify multi-lane batched `apply_batched_fhm` is 0-ULP bit-identical to 1-token
        // `apply_fhm` across every batch width 1..=9 and 16 (including mixed fhm/f32/-0.0/all-zero).
        let multi: Vec<Row> = (0..16)
            .map(|t| {
                if t == 3 {
                    return vec![0.0f32; cols];
                }
                (0..cols)
                    .map(|c| {
                        if (c + t * 17) % 10 == 0 {
                            1e-4 * (t + 1) as f32
                        } else if (c + t * 23) % 37 == 0 {
                            5000.0 + t as f32
                        } else if (c + t * 7) % 10 < 3 {
                            (((c * 3 + t * 11) as f32 * 0.21).sin() * 2.0).powi(2)
                        } else if (c + t) % 2 == 0 {
                            -0.0
                        } else {
                            0.0
                        }
                    })
                    .collect()
            })
            .collect();
        let ref_1t: Batch = multi
            .iter()
            .map(|r| w.apply_fhm(std::slice::from_ref(r)).pop().unwrap())
            .collect();
        for width in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 16] {
            let got = w.apply(&multi[..width]);
            assert_eq!(got.len(), width);
            for t in 0..width {
                for r in 0..rows {
                    assert_eq!(
                        got[t][r].to_bits(),
                        ref_1t[t][r].to_bits(),
                        "batch w={width} t={t} r={r} got={} want={}",
                        got[t][r],
                        ref_1t[t][r]
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "native Oryon sparse W2 benchmark"]
    fn bench_sparse_w2() {
        use std::{hint::black_box, time::Instant};
        let rows = 3072;
        for cols in [4096usize, 12288usize] {
            let w = make_cols(rows, cols);
            let dense_w = vec![0x55u8; rows * cols / 32 * crate::q4::BYTES];
            let mut buffers = Default::default();
            for active_tenths in [3usize, 2usize] {
                let sparsity = (10 - active_tenths) * 10;
                let h: Row = (0..cols)
                    .map(|i| {
                        if i % 10 < active_tenths {
                            ((i as f32 * 0.13).sin() + 1.5).powi(2)
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let batch = vec![h];
                for _ in 0..5 {
                    black_box(crate::q4::project::<false>(
                        &crate::q8::Shared::new(&batch),
                        &dense_w,
                        rows,
                        &mut buffers,
                    ));
                    black_box(w.apply_fhm(&batch));
                }
                fn measure(mut f: impl FnMut()) -> f64 {
                    let mut ns = Vec::with_capacity(21);
                    for _ in 0..21 {
                        let t = Instant::now();
                        f();
                        ns.push(t.elapsed().as_nanos());
                    }
                    ns.sort_unstable();
                    ns[10] as f64 / 1e6
                }
                let dense_ms = measure(|| {
                    let y = crate::q4::project::<false>(
                        &crate::q8::Shared::new(&batch),
                        &dense_w,
                        rows,
                        &mut buffers,
                    );
                    black_box(y);
                });
                let col_ms = measure(|| {
                    black_box(w.apply_fhm(&batch));
                });
                let dense_mb = dense_w.len() as f64 / 1e6;
                let active_mb = dense_mb * (active_tenths as f64 / 10.0);
                println!(
                    "W2 {cols}->{rows} 8T ({sparsity}% sparse): dense={dense_ms:.3} ms ({dense_mb:.1} MB) | col_fhm={col_ms:.3} ms ({active_mb:.1} MB, {:.2}x)",
                    dense_ms / col_ms
                );
                // 1T pure kernel comparison (isolates core throughput from Rayon/OS scheduling noise).
                let mut active_ptrs = Vec::new();
                let mut active_vals = Vec::new();
                let stride = Q4SparseCols::col_stride(rows);
                for (c, &hv) in batch[0].iter().enumerate() {
                    if hv != 0.0 {
                        active_ptrs.push(unsafe { w.data.as_ptr().add(c * stride) });
                        active_vals.push(hv);
                    }
                }
                let shared1 = crate::q8::Shared::new(&batch);
                let blocks1 = shared1.rotated();
                let mut acc_col = vec![0.0f32; rows];
                let mut out_dense = vec![[0.0f32; 1]; 4];
                let mut d1 = Vec::new();
                let mut s1 = Vec::new();
                let mut f1 = Vec::new();
                for _ in 0..9 {
                    let t = Instant::now();
                    for r in (0..rows).step_by(4) {
                        crate::q4::Inputs([blocks1]).tile::<false>(
                            &dense_w,
                            r,
                            &mut out_dense,
                            &[],
                        );
                    }
                    black_box(&out_dense);
                    d1.push(t.elapsed().as_secs_f64() * 1000.0);
                    let t = Instant::now();
                    w.accum_cols_m1(&active_ptrs, &active_vals, &mut acc_col);
                    black_box(&acc_col);
                    s1.push(t.elapsed().as_secs_f64() * 1000.0);
                    let t = Instant::now();
                    w.accum_cols_fhm_m1(&active_ptrs, &active_vals, &mut acc_col);
                    black_box(&acc_col);
                    f1.push(t.elapsed().as_secs_f64() * 1000.0);
                }
                d1.sort_by(f64::total_cmp);
                s1.sort_by(f64::total_cmp);
                f1.sort_by(f64::total_cmp);
                println!(
                    "  1T pure kernel: dense={:.3} ms ({:.1} GB/s) | col_f32={:.3} ({:.2}x) | col_fhm={:.3} ({:.1} GB/s, {:.2}x)",
                    d1[4], dense_mb / d1[4],
                    s1[4], d1[4] / s1[4],
                    f1[4], active_mb / f1[4], d1[4] / f1[4],
                );
                // Multi-lane batched W2 benchmark (M=4, M=8): dense q4 vs 1T loop vs multi-lane b4
                // for both staggered (disjoint) and correlated (overlapping) active columns.
                for (pat, stagger) in [("staggered", 1usize), ("correlated", 0usize)] {
                    for width in [4usize, 8usize] {
                        let mbatch: Batch = (0..width)
                            .map(|t| {
                                (0..cols)
                                    .map(|i| {
                                        if (i + t * stagger) % 10 < active_tenths {
                                            (((i + t * 13) as f32 * 0.13).sin() + 1.5).powi(2)
                                        } else {
                                            0.0
                                        }
                                    })
                                    .collect()
                            })
                            .collect();
                        for _ in 0..3 {
                            black_box(crate::q4::project::<false>(
                                &crate::q8::Shared::new(&mbatch),
                                &dense_w,
                                rows,
                                &mut buffers,
                            ));
                            black_box(w.apply_fhm(&mbatch));
                            black_box(w.apply_batched_fhm(&mbatch));
                        }
                        let d_ms = measure(|| {
                            black_box(crate::q4::project::<false>(
                                &crate::q8::Shared::new(&mbatch),
                                &dense_w,
                                rows,
                                &mut buffers,
                            ));
                        });
                        let loop_ms = measure(|| {
                            black_box(w.apply_fhm(&mbatch));
                        });
                        let b4_ms = measure(|| {
                            black_box(w.apply_batched_fhm(&mbatch));
                        });
                        println!(
                            "  M={width} 8T ({sparsity}% sparse, {pat}): dense={d_ms:.3} ms | 1T_loop={loop_ms:.3} ms | b4_shared={b4_ms:.3} ms ({:.2}x vs dense, {:.2}x vs 1T_loop)",
                            d_ms / b4_ms,
                            loop_ms / b4_ms
                        );
                    }
                }
            }
        }
    }
}
