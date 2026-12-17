//! O-70: fused single-pass decode / verify attention (flash-decoding style) over the f16 KV
//! cache, for the full-attention layers. Opt-in (`OXE_ATTN=fused` or
//! [`super::Engine::set_attn_fused`]); the tiled path stays the default.
//!
//! The tiled path ([`super::Engine`]'s `attn_core_tiled`) runs three steps with a barrier after
//! each: [1] all scores K^T q into an f32 matrix (positions split over the threads), [2] softmax
//! rows -> f16 probabilities (rows split), [3] V^T p (head dims split). The score matrix is written
//! by one set of threads and read by another (~3.8 KB per position per verify step).
//!
//! Here the work items are (KV head, position chunk) pairs with fixed chunk boundaries
//! (`ch` positions, a multiple of 32). One item computes the scores of its chunk for every query
//! column of the KV head (all query heads of the group and all lanes: each K row is read once),
//! a chunk-local softmax (max m, f16 weights exp(x - m), their sum l) and the chunk's V^T . p
//! (each V^T row segment read once for all columns), all while the chunk's scores and weights sit
//! in L1, and writes a small partial ([col][head_dim] f32 + m, l). After ONE barrier, every
//! output element is the rescaled sum of its chunk partials in chunk order. Results are
//! therefore independent of the thread count (bitwise), but not bitwise equal to the ggml FA-off
//! order: see `oxe_attn_fchunk_f16` in `oxe_ops.cpp` for the exact numerics.
//!
//! The same code runs inside the engine and in the model-free tests / micro-benchmark
//! (`tests/fattn.rs`, `tests/fattn_kbench.rs`).

use kernels_sys::ffi;
use std::sync::{
    atomic::{AtomicU64, Ordering::Relaxed},
    OnceLock,
};

use super::kv8::PvMode;
use super::long_ctx::{CertifiedQuery, DuoLayerMask, PreparedQuestQuery, QuestSubPageIndex};
use super::MAX_LANES;

/// v0.5.14 Track D (backport of v0.6.0): leading attention-sink positions (`pos < 4`) pinned to
/// exact FP32 inside quantized `i8mm` (`USMMLA`) Q8_0 PV (`oxe_pv_q8_int_pinned`).
pub const Q8_PV_PIN_HEAD: usize = 4;
/// v0.5.14 Track D: trailing recency-tail positions (`last 16`) pinned to exact FP32 inside
/// quantized `i8mm` (`USMMLA`) Q8_0 PV (`oxe_pv_q8_int_pinned`).
pub const Q8_PV_PIN_TAIL: usize = 16;

/// Optional benchmark override `OXE_KV8_PV_MODE=fast|i16|i8` (read once via `OnceLock`).
fn kv8_pv_mode_env_override() -> Option<PvMode> {
    static OVERRIDE: OnceLock<Option<PvMode>> = OnceLock::new();
    *OVERRIDE.get_or_init(|| {
        std::env::var("OXE_KV8_PV_MODE")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .and_then(|v| PvMode::parse(&v))
    })
}

/// Precomputed topology for tree verification (up to `MAX_LANES` = 32 nodes in topological order:
/// `parents[0] == -1`, and for `ln >= 1`, `0 <= parents[ln] < ln`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeSpec {
    pub n: usize,
    pub parents: [i32; MAX_LANES],
    /// Depth of each lane (`depth[0] == 0`, `depth[ln] == depth[parents[ln]] + 1`).
    pub depth: [u8; MAX_LANES],
    /// Low 16-bit ancestor mask for `vk_attn` (`T <= 16`) compatibility (`ln < 16`).
    /// Full 32-lane ancestor bitmask lives in [`TreeSpec::mask32`].
    pub mask: [u16; MAX_LANES],
    /// Full 32-bit ancestor mask: bit `j` is set iff `j == ln` or `j` is an ancestor of `ln`.
    pub mask32: [u32; MAX_LANES],
    /// Root-to-`ln` ancestor list `anc[ln][0..=depth[ln]]` (`anc[ln][0] == 0`, `anc[ln][d] == ln`).
    pub anc: [[u8; MAX_LANES]; MAX_LANES],
    /// True iff `anc[ln][k] == k` for all `k <= depth[ln]`.
    pub linear: [bool; MAX_LANES],
}

impl TreeSpec {
    pub fn from_parents(parents: &[i32]) -> Result<TreeSpec, String> {
        let n = parents.len();
        if n == 0 || n > MAX_LANES {
            return Err(format!("tree size {n} out of range 1..={MAX_LANES}"));
        }
        if parents[0] != -1 {
            return Err(format!(
                "tree root parents[0] must be -1, got {}",
                parents[0]
            ));
        }
        let mut spec = TreeSpec {
            n,
            parents: [-1; MAX_LANES],
            depth: [0; MAX_LANES],
            mask: [0; MAX_LANES],
            mask32: [0; MAX_LANES],
            anc: [[0; MAX_LANES]; MAX_LANES],
            linear: [false; MAX_LANES],
        };
        spec.parents[0] = -1;
        spec.depth[0] = 0;
        spec.mask[0] = 1;
        spec.mask32[0] = 1;
        spec.anc[0][0] = 0;
        spec.linear[0] = true;
        for ln in 1..n {
            let p = parents[ln];
            if p < 0 || (p as usize) >= ln {
                return Err(format!(
                    "tree parents[{ln}] = {p} must be in 0..{ln} (topological order)"
                ));
            }
            let pu = p as usize;
            let d = spec.depth[pu] + 1;
            spec.parents[ln] = p;
            spec.depth[ln] = d;
            spec.mask32[ln] = spec.mask32[pu] | (1u32 << ln);
            spec.mask[ln] = spec.mask32[ln] as u16;
            let parent_anc = spec.anc[pu];
            spec.anc[ln][..d as usize].copy_from_slice(&parent_anc[..d as usize]);
            spec.anc[ln][d as usize] = ln as u8;
            spec.linear[ln] = spec.linear[pu] && (ln == d as usize);
        }
        Ok(spec)
    }

    #[inline]
    pub fn is_all_linear(&self) -> bool {
        self.linear[..self.n].iter().all(|&x| x)
    }

    #[inline]
    pub fn max_depth(&self, nl: usize) -> usize {
        self.depth[..nl].iter().copied().max().unwrap_or(0) as usize
    }
}

/// Default positions per work item (a multiple of 32): 128 KiB of K and V^T per KV head and the
/// scores / weights of 16 columns (16 KiB + 8 KiB) in L1.
pub const FUSED_CH_DEFAULT: usize = 256;
/// Smallest / largest accepted chunk (the partial buffers are sized for the smallest).
pub const FUSED_CH_MIN: usize = 128;
pub const FUSED_CH_MAX: usize = 4096;

/// A chunk size from a request: a multiple of 32 in [FUSED_CH_MIN, FUSED_CH_MAX].
pub fn chunk_from(req: usize) -> usize {
    (req.clamp(FUSED_CH_MIN, FUSED_CH_MAX) / 32) * 32
}

/// `OXE_ATTN_FUSED_CH` (default [`FUSED_CH_DEFAULT`]).
pub fn chunk_from_env() -> usize {
    chunk_from(
        std::env::var("OXE_ATTN_FUSED_CH")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(FUSED_CH_DEFAULT),
    )
}

/// Partial-output floats for `n_ctx` positions (a multiple of 256) and up to `lanes` lanes.
pub fn part_len(n_ctx: usize, nkv: usize, group: usize, hd: usize, lanes: usize) -> usize {
    nkv * n_ctx.div_ceil(FUSED_CH_MIN) * lanes * group * hd
}

/// (m, l) floats for the same.
pub fn ml_len(n_ctx: usize, nkv: usize, group: usize, lanes: usize) -> usize {
    nkv * n_ctx.div_ceil(FUSED_CH_MIN) * 2 * lanes * group
}

/// Per-thread scratch (grown on first use).
#[derive(Default)]
pub struct FaScratch {
    s: Vec<f32>,
    p: Vec<u16>,
    nv: Vec<i32>,
    w: Vec<f32>,
    /// Q8_0 fused attention: `oxe_pv_q8_fast` scratch (2 * ch * round_up(ncol, 4) floats)
    pv_scr: Vec<f32>,
    /// Q8_0 fused attention: quantized local V rows for this run's lanes (nl * row_bytes(hd))
    v_local: Vec<u8>,
    /// Tree verification scratch: dense per-lane V^T chunk for non-linear tree branches
    vt_lane: Vec<u16>,
    /// Tree verification scratch: per-lane (m, l) output before scattering into `ml`
    ml_tmp: Vec<f32>,
    /// v0.5.11 zero-RAM sparse attention: per-KV-head cached selected chunk indices & probe scores.
    sparse_kvh: usize,
    sparse_chunks: Vec<usize>,
    sparse_scores: Vec<f32>,
    /// v0.5.15 Quest `4×64` sub-page query dequantization scratch.
    quest_q_deq: Vec<f32>,
    cert_queries: Vec<CertifiedQuery>,
    cert_bounds: Vec<f32>,
}

// Bound both split and fused scale/subtract. Compare the difference in
// f64 so that subtracting 18 cannot round back to a large chunk maximum.
// The product of two finite f32 operands is exact in f64.
fn cert_zero(upper: f32, scale: f32, lower: f32) -> bool {
    let fused = f64::from(upper) * f64::from(scale);
    let split = f64::from(upper * scale);
    lower.is_finite() && fused.max(split) - f64::from(lower) <= -18.
}

/// One attention layer's fused attention for a run of `nl` lanes at positions pos0..pos0+nl
/// (lane i attends to positions <= pos0 + i). Raw pointers: the engine's buffers or a test's.
#[derive(Clone, Copy)]
pub struct Fa {
    pub hd: usize,
    pub nkv: usize,
    /// query heads per KV head
    pub group: usize,
    pub nl: usize,
    pub pos0: usize,
    /// positions per work item ([`chunk_from`])
    pub ch: usize,
    pub scale: f32,
    /// K row (kv head h, position p) at `k + (h * n_ctx + p) * hd`; rows >= pos0 are NOT read
    pub k: *const u16,
    pub n_ctx: usize,
    /// lane i's own K rows (position pos0 + i): kv head h at `k_local[i] + h * hd`
    pub k_local: [*const u16; MAX_LANES],
    /// V^T row (kv head h, dim d) at `vt + (h * hd + d) * v_stride`; read on [0, round_up(last+1, 32)),
    /// and must be finite up to n_ctx (the tail rule of the last chunk may read up to its end)
    pub vt: *const u16,
    pub v_stride: usize,
    /// query columns (f16) and sigmoid gates (f32), `hd` each, column (kvh, lane, g) at
    /// `kvh * cpk + lane * group + g`
    pub q16: *const u16,
    pub gate: *const f32,
    pub cpk: usize,
    /// partials: [`part_len`] / [`ml_len`] floats (shared by the threads)
    pub part: *mut f32,
    pub ml: *mut f32,
    /// output (lane ln, query head h, dim d) at `out + ln * out_ls + h * hd + d` (gated)
    pub out: *mut f32,
    pub out_ls: usize,
    /// v0.5.11 zero-RAM Sink256 + Local768 + Top-Chunk landmark sparse attention cap:
    /// `0` = strict all chunks; `> 0` (e.g. `2` `:fast`, `1` `:turbo`) activates when `pos0 >= 4096`.
    pub fast_max_mid_chunks: usize,
}
// SAFETY: plain pointers into buffers whose ownership rules the callers uphold (see `chunks`).
unsafe impl Send for Fa {}
unsafe impl Sync for Fa {}

impl Fa {
    #[inline]
    pub fn last(&self) -> usize {
        self.pos0 + self.nl - 1
    }

    #[inline]
    pub fn ncol(&self) -> usize {
        self.nl * self.group
    }

    /// Chunks per KV head of this run.
    #[inline]
    pub fn nch(&self) -> usize {
        ((self.last() + 1).div_ceil(32) * 32).div_ceil(self.ch)
    }

    /// Last effective position across active lanes (accounting for optional tree depths).
    #[inline]
    pub fn last_tree(&self, tree: Option<&TreeSpec>) -> usize {
        match tree {
            Some(tr) => self.pos0 + tr.max_depth(self.nl),
            None => self.last(),
        }
    }

    /// Chunks per KV head with optional tree topology.
    #[inline]
    pub fn nch_tree(&self, tree: Option<&TreeSpec>) -> usize {
        ((self.last_tree(tree) + 1).div_ceil(32) * 32).div_ceil(self.ch)
    }

    /// True when zero-RAM Sink256 + Local768 + Top-Chunk sparse attention is active.
    #[inline]
    pub fn is_sparse(&self, nch_full: usize) -> bool {
        self.pos0 >= 4096 && self.fast_max_mid_chunks > 0 && nch_full > 4 + self.fast_max_mid_chunks
    }

    /// Effective number of attended chunks per KV head (reduced when sparse is active).
    #[inline]
    pub fn eff_nch_tree(&self, tree: Option<&TreeSpec>) -> usize {
        let full = self.nch_tree(tree);
        if self.is_sparse(full) {
            4 + self.fast_max_mid_chunks
        } else {
            full
        }
    }

    /// Populate `scr.sparse_chunks` with the sorted `[0, top_mid..., nch-3, nch-2, nch-1]`
    /// chunk indices for KV head `kvh` by probing 2 stride-128 landmark keys directly from `self.k`
    /// (`0 B` extra model/KV RAM, deterministic across all threads).
    #[expect(clippy::needless_range_loop)]
    unsafe fn select_sparse_chunks(
        &self,
        kvh: usize,
        nch_full: usize,
        kq_f32: bool,
        scr: &mut FaScratch,
    ) {
        let mid_end = nch_full - 3; // middle chunks are 1..mid_end
        let k_top = self.fast_max_mid_chunks;
        let group = self.group;
        let hd = self.hd;
        let qc = self.q16.add(kvh * self.cpk * hd);
        let dot_fn = if kq_f32 {
            ffi::oxe_dot_f16_tile_f32
        } else {
            ffi::oxe_dot_f16_tile
        };
        if scr.sparse_scores.len() < 2 * group {
            scr.sparse_scores.resize(2 * group, 0.0);
        }
        let mut best: [(f32, usize); 16] = [(f32::NEG_INFINITY, usize::MAX); 16];
        let k_cap = k_top.min(best.len());
        let stride_lm = (self.ch / 2).max(1);
        for c in 1..mid_end {
            let p0 = c * self.ch;
            let p1 = (p0 + stride_lm).min(self.pos0.saturating_sub(1));
            let mut score = f32::NEG_INFINITY;
            for &p in &[p0, p1] {
                if p < self.pos0 {
                    dot_fn(
                        hd as i32,
                        self.k.add((kvh * self.n_ctx + p) * hd),
                        hd as i64,
                        1,
                        qc,
                        hd as i64,
                        group as i32,
                        scr.sparse_scores.as_mut_ptr(),
                        1,
                        1,
                        std::ptr::null(),
                    );
                    for g in 0..group {
                        let v = scr.sparse_scores[g];
                        if v > score {
                            score = v;
                        }
                    }
                }
            }
            let mut pos = k_cap;
            while pos > 0 {
                let (bs, bc) = best[pos - 1];
                if score > bs || (score == bs && c < bc) {
                    pos -= 1;
                } else {
                    break;
                }
            }
            if pos < k_cap {
                for j in (pos + 1..k_cap).rev() {
                    best[j] = best[j - 1];
                }
                best[pos] = (score, c);
            }
        }
        scr.sparse_chunks.clear();
        scr.sparse_chunks.push(0);
        for &(_, c) in best.iter().take(k_cap) {
            if c != usize::MAX {
                scr.sparse_chunks.push(c);
            }
        }
        scr.sparse_chunks[1..].sort_unstable();
        scr.sparse_chunks.push(nch_full - 3);
        scr.sparse_chunks.push(nch_full - 2);
        scr.sparse_chunks.push(nch_full - 1);
        scr.sparse_kvh = kvh;
    }

    /// Step 1 (before the barrier): this thread's (KV head, chunk) items.
    ///
    /// # Safety
    /// All pointers valid for the shapes above; K rows < pos0, the local rows, V^T rows up to
    /// the chunk end (min(chunk start + ch, n_ctx)), q16 and gates complete and not written during the call; the partial
    /// slots of this thread's items are written by no one else; `ch % 32 == 0`, nl <= MAX_LANES.
    pub unsafe fn chunks(&self, tid: usize, nth: usize, scr: &mut FaScratch) {
        self.chunks_stats(tid, nth, scr, None)
    }

    /// [`Self::chunks`] that also counts `OXE_ATTN_STATS` (O70-KEEP): per column, the 32-position
    /// blocks of the chunk entirely inside the column's valid prefix (total, all f16 weights exactly
    /// zero, all below 2^-10). The weights seen here are the chunk-local exp(x - m_chunk), the
    /// values a fused zero-block skip would test; since m_chunk <= the row max, a block that is zero
    /// here is zero in the normalised row too (the count is exact for "zero", and "< 2^-10" is
    /// relative to the chunk max). Totals equal the tiled path's (floor((pos + 1) / 32) per column).
    ///
    /// # Safety
    /// As [`Self::chunks`].
    pub unsafe fn chunks_stats(
        &self,
        tid: usize,
        nth: usize,
        scr: &mut FaScratch,
        stats: Option<&[AtomicU64; 3]>,
    ) {
        self.chunks_stats_kq_f32(tid, nth, scr, stats, false)
    }

    /// [`Self::chunks_stats`] with optional f32 accumulation for KQ scores (`kq_f32 = true` for
    /// architectures without QK-norm).
    ///
    /// # Safety
    /// As [`Self::chunks`].
    pub unsafe fn chunks_stats_kq_f32(
        &self,
        tid: usize,
        nth: usize,
        scr: &mut FaScratch,
        stats: Option<&[AtomicU64; 3]>,
        kq_f32: bool,
    ) {
        self.chunks_stats_kq_f32_tree(tid, nth, scr, stats, kq_f32, None)
    }

    /// [`Self::chunks_stats_kq_f32`] with optional branching tree topology (`tree = Some(..)`).
    /// Prefix chunks (`e <= pos0`) run identically across all lanes with zero overhead; chunks
    /// overlapping `[pos0, last]` gather each lane's dense ancestor chain `anc[0..=depth]` so
    /// the output is bit-identical to sequential 1-token decode along the root-to-lane path.
    ///
    /// # Safety
    /// As [`Self::chunks`].
    #[expect(clippy::chunks_exact_to_as_chunks)]
    pub unsafe fn chunks_stats_kq_f32_tree(
        &self,
        tid: usize,
        nth: usize,
        scr: &mut FaScratch,
        stats: Option<&[AtomicU64; 3]>,
        kq_f32: bool,
        tree: Option<&TreeSpec>,
    ) {
        let (hd, group, nl, pos0) = (self.hd, self.group, self.nl, self.pos0);
        let ncol = self.ncol();
        let last = self.last_tree(tree);
        let n32 = (last + 1).div_ceil(32) * 32;
        let nch_full = self.nch_tree(tree);
        let sparse = self.is_sparse(nch_full);
        let nch = if sparse {
            4 + self.fast_max_mid_chunks
        } else {
            nch_full
        };
        let items = self.nkv * nch;
        let ss = self.ch;
        if scr.s.len() < ncol * ss {
            scr.s.resize(ncol * ss, 0.0);
        }
        if scr.p.len() < ncol * ss {
            scr.p.resize(ncol * ss, 0);
        }
        if scr.nv.len() < ncol {
            scr.nv.resize(ncol, 0);
        }
        if sparse {
            scr.sparse_kvh = usize::MAX;
        }
        let dot_fn = if kq_f32 {
            ffi::oxe_dot_f16_tile_f32
        } else {
            ffi::oxe_dot_f16_tile
        };
        let s = scr.s.as_mut_ptr();
        for it in items * tid / nth..items * (tid + 1) / nth {
            let (kvh, slot) = (it / nch, it % nch);
            let ch = if sparse {
                if scr.sparse_kvh != kvh {
                    self.select_sparse_chunks(kvh, nch_full, kq_f32, scr);
                }
                scr.sparse_chunks[slot]
            } else {
                slot
            };
            let s0 = ch * self.ch;
            let e = (s0 + self.ch).min(n32);
            let len = e - s0;
            let qc = self.q16.add(kvh * self.cpk * hd);
            // cache rows (< pos0): every lane attends to them
            let ce = e.min(pos0);
            if s0 < ce {
                dot_fn(
                    hd as i32,
                    self.k.add((kvh * self.n_ctx + s0) * hd),
                    hd as i64,
                    (ce - s0) as i32,
                    qc,
                    hd as i64,
                    ncol as i32,
                    s,
                    1,
                    ss as i64,
                    std::ptr::null(),
                );
            }
            let idx = kvh * nch + slot;
            if let Some(tr) = tree.filter(|_| e > pos0) {
                let len_full = (s0 + self.ch).min(self.n_ctx) - s0;
                if scr.ml_tmp.len() < 2 * group {
                    scr.ml_tmp.resize(2 * group, 0.0);
                }
                if scr.vt_lane.len() < hd * len_full {
                    scr.vt_lane.resize(hd * len_full, 0);
                }
                let n_cached = ce.saturating_sub(s0);
                for ln in 0..nl {
                    let d = tr.depth[ln] as usize;
                    let pos_eff = pos0 + d;
                    let loc_start = s0.max(pos0);
                    let loc_end = e.min(pos_eff + 1);
                    for p in loc_start..loc_end {
                        let k = p - pos0;
                        let anc_ln = tr.anc[ln][k] as usize;
                        dot_fn(
                            hd as i32,
                            self.k_local[anc_ln].add(kvh * hd),
                            hd as i64,
                            1,
                            qc.add(ln * group * hd),
                            hd as i64,
                            group as i32,
                            s.add(ln * group * ss + (p - s0)),
                            1,
                            ss as i64,
                            std::ptr::null(),
                        );
                    }
                    let nv_ln = (pos_eff + 1).saturating_sub(s0).min(len) as i32;
                    scr.nv[..group].fill(nv_ln);
                    let (vt_ptr, vt_stride) = if tr.linear[ln] || loc_start >= loc_end {
                        (self.vt.add(kvh * hd * self.v_stride + s0), self.v_stride)
                    } else {
                        for dim in 0..hd {
                            let dst = &mut scr.vt_lane[dim * len_full..(dim + 1) * len_full];
                            let src_row = self.vt.add((kvh * hd + dim) * self.v_stride);
                            if n_cached > 0 {
                                dst[..n_cached].copy_from_slice(std::slice::from_raw_parts(
                                    src_row.add(s0),
                                    n_cached,
                                ));
                            }
                            for p in loc_start..loc_end {
                                let k = p - pos0;
                                let anc_ln = tr.anc[ln][k] as usize;
                                dst[p - s0] = *src_row.add(pos0 + anc_ln);
                            }
                            let z0 = (nv_ln.max(0) as usize).min(len_full);
                            dst[z0..len_full].fill(0);
                        }
                        (scr.vt_lane.as_ptr(), len_full)
                    };
                    ffi::oxe_attn_fchunk_f16(
                        s.add(ln * group * ss),
                        ss as i64,
                        group as i32,
                        scr.nv.as_ptr(),
                        len as i32,
                        len_full as i32,
                        self.scale,
                        vt_ptr,
                        vt_stride as i64,
                        hd as i32,
                        scr.p.as_mut_ptr().add(ln * group * len),
                        self.part.add(idx * ncol * hd + ln * group * hd),
                        scr.ml_tmp.as_mut_ptr(),
                    );
                    let ml_dst = self.ml.add(idx * 2 * ncol);
                    for g in 0..group {
                        *ml_dst.add(ln * group + g) = scr.ml_tmp[g];
                        *ml_dst.add(ncol + ln * group + g) = scr.ml_tmp[group + g];
                    }
                }
                if let Some(st) = stats {
                    let (mut full, mut z, mut t) = (0u64, 0u64, 0u64);
                    for c in 0..ncol {
                        let d = tr.depth[c / group] as usize;
                        let nv = (pos0 + d + 1).saturating_sub(s0).min(len);
                        let w = &scr.p[c * len..c * len + nv];
                        for b in w.chunks_exact(32) {
                            let m = b.iter().map(|&x| x & 0x7fff).max().unwrap_or(0);
                            full += 1;
                            z += (m == 0) as u64;
                            t += (m < 0x1400) as u64;
                        }
                    }
                    st[0].fetch_add(full, Relaxed);
                    st[1].fetch_add(z, Relaxed);
                    st[2].fetch_add(t, Relaxed);
                }
                continue;
            }
            // this run's rows: row pos0+i is seen by lanes i..nl (their columns are contiguous)
            for p in s0.max(pos0)..e.min(last + 1) {
                let i = p - pos0;
                dot_fn(
                    hd as i32,
                    self.k_local[i].add(kvh * hd),
                    hd as i64,
                    1,
                    qc.add(i * group * hd),
                    hd as i64,
                    ((nl - i) * group) as i32,
                    s.add(i * group * ss + (p - s0)),
                    1,
                    ss as i64,
                    std::ptr::null(),
                );
            }
            for (c, v) in scr.nv.iter_mut().enumerate().take(ncol) {
                *v = (pos0 + c / group + 1).saturating_sub(s0).min(len) as i32;
            }
            ffi::oxe_attn_fchunk_f16(
                s,
                ss as i64,
                ncol as i32,
                scr.nv.as_ptr(),
                len as i32,
                ((s0 + self.ch).min(self.n_ctx) - s0) as i32,
                self.scale,
                self.vt.add(kvh * hd * self.v_stride + s0),
                self.v_stride as i64,
                hd as i32,
                scr.p.as_mut_ptr(),
                self.part.add(idx * ncol * hd),
                self.ml.add(idx * 2 * ncol),
            );
            if let Some(st) = stats {
                // weights of column c at p[c * len ..], valid prefix nv[c] (a multiple of 32 except
                // in the column's last chunk; only whole blocks are counted)
                let (mut full, mut z, mut t) = (0u64, 0u64, 0u64);
                for c in 0..ncol {
                    let nv = scr.nv[c].max(0) as usize;
                    let w = &scr.p[c * len..c * len + nv];
                    for b in w.chunks_exact(32) {
                        let m = b.iter().map(|&x| x & 0x7fff).max().unwrap_or(0);
                        full += 1;
                        z += (m == 0) as u64;
                        t += (m < 0x1400) as u64; // < 2^-10
                    }
                }
                st[0].fetch_add(full, Relaxed);
                st[1].fetch_add(z, Relaxed);
                st[2].fetch_add(t, Relaxed);
            }
        }
    }

    /// Step 2 (after the barrier): outputs of this thread's (KV head, dim) rows, every column.
    ///
    /// # Safety
    /// As [`Self::chunks`]; every item's partial complete; the output elements of this thread's
    /// rows are written by no one else.
    pub unsafe fn merge(&self, tid: usize, nth: usize, scr: &mut FaScratch) {
        self.merge_tree(tid, nth, scr, None)
    }

    /// [`Self::merge`] with optional tree topology.
    ///
    /// # Safety
    /// As [`Self::merge`].
    pub unsafe fn merge_tree(
        &self,
        tid: usize,
        nth: usize,
        scr: &mut FaScratch,
        tree: Option<&TreeSpec>,
    ) {
        let (hd, group) = (self.hd, self.group);
        let ncol = self.ncol();
        let nch = self.eff_nch_tree(tree);
        if scr.w.len() < nch.div_ceil(4) * 4 {
            scr.w.resize(nch.div_ceil(4) * 4, 0.0);
        }
        let rows = self.nkv * hd;
        let my = rows * tid / nth..rows * (tid + 1) / nth;
        for kvh in 0..self.nkv {
            let a = my.start.max(kvh * hd).min((kvh + 1) * hd) - kvh * hd;
            let b = my.end.max(kvh * hd).min((kvh + 1) * hd) - kvh * hd;
            if a >= b {
                continue;
            }
            let base = kvh * nch;
            for col in 0..ncol {
                let (ln, g) = (col / group, col % group);
                let h = kvh * group + g;
                let ml = self.ml.add(base * 2 * ncol + col);
                ffi::oxe_attn_fmerge_f32(
                    nch as i32,
                    self.part.add(base * ncol * hd + col * hd),
                    (ncol * hd) as i64,
                    ml,
                    ml.add(ncol),
                    (2 * ncol) as i64,
                    a as i32,
                    b as i32,
                    self.gate.add((kvh * self.cpk + col) * hd),
                    self.out.add(ln * self.out_ls + h * hd),
                    scr.w.as_mut_ptr(),
                );
            }
        }
    }

    /// Merge all `(kvh, g)` heads of a 1-lane run directly into thread-local `out_local[0..n_head*hd]`
    /// (bit-identical to [`Self::merge`], eliminating the `self.o` DRAM round-trip and the
    /// `AttnCore -> AttnOut` barrier on `T=1` decode).
    ///
    /// # Safety
    /// `self.nl == 1`, `out_local.len() >= self.nkv * self.group * self.hd`, every partial and
    /// gate complete and read-only.
    pub unsafe fn merge_all_1lane(&self, scr: &mut FaScratch, out_local: &mut [f32]) {
        debug_assert_eq!(self.nl, 1);
        let (hd, group) = (self.hd, self.group);
        let ncol = group;
        let nch = self.eff_nch_tree(None);
        if scr.w.len() < nch.div_ceil(4) * 4 {
            scr.w.resize(nch.div_ceil(4) * 4, 0.0);
        }
        for kvh in 0..self.nkv {
            let base = kvh * nch;
            for g in 0..group {
                let h = kvh * group + g;
                let ml = self.ml.add(base * 2 * ncol + g);
                ffi::oxe_attn_fmerge_f32(
                    nch as i32,
                    self.part.add(base * ncol * hd + g * hd),
                    (ncol * hd) as i64,
                    ml,
                    ml.add(ncol),
                    (2 * ncol) as i64,
                    0,
                    hd as i32,
                    self.gate.add((kvh * self.cpk + g) * hd),
                    out_local.as_mut_ptr().add(h * hd),
                    scr.w.as_mut_ptr(),
                );
            }
        }
    }
}

/// Single-pass fused decode / verify attention over Q8_0 K and Q8_0 V (`KvType::KV8`).
/// Matches [`Fa`]: 1 internal barrier instead of 3, zero `akq`/`ap16` DRAM scratch traffic,
/// chunk-local softmax, f32 V·p accumulation with exact zero-probability position skip,
/// and deterministic chunk-ordered merge (thread-count and batch invariant).
#[derive(Clone, Copy)]
pub struct FaQ8 {
    pub hd: usize,
    pub nkv: usize,
    pub group: usize,
    pub nl: usize,
    pub pos0: usize,
    pub ch: usize,
    pub scale: f32,
    /// Q8_0 K rows: row (kv head h, pos p) at `k + (h * n_ctx + p) * row_bytes(hd)`
    pub k: *const u8,
    pub n_ctx: usize,
    /// lane i's own Q8_0 K rows: kv head h at `k_local[i] + h * row_bytes(hd)`
    pub k_local: [*const u8; MAX_LANES],
    /// Q8_0 V rows: row (kv head h, pos p) at `v + (h * n_ctx + p) * row_bytes(hd)` (p < pos0 only)
    pub v: *const u8,
    /// lane i's raw f32 V rows: kv head h at `vraw[i] + h * hd` (complete since AttnQkv barrier)
    pub vraw: [*const f32; MAX_LANES],
    /// Q8_0 query columns and f32 sigmoid gates: column (kvh, lane, g) at `kvh * cpk + lane * group + g`
    pub q8: *const u8,
    pub gate: *const f32,
    pub cpk: usize,
    pub part: *mut f32,
    pub ml: *mut f32,
    pub out: *mut f32,
    pub out_ls: usize,
    /// v0.5.11 zero-RAM Sink256 + Local768 + Top-Chunk landmark sparse attention cap:
    /// `0` = strict all chunks; `> 0` (e.g. `2` `:fast`, `1` `:turbo`) activates when `pos0 >= 4096`.
    pub fast_max_mid_chunks: usize,
}
// SAFETY: plain pointers into buffers whose ownership rules the callers uphold.
unsafe impl Send for FaQ8 {}
unsafe impl Sync for FaQ8 {}

impl FaQ8 {
    #[inline]
    pub fn last(&self) -> usize {
        self.pos0 + self.nl - 1
    }

    #[inline]
    pub fn ncol(&self) -> usize {
        self.nl * self.group
    }

    #[inline]
    pub fn nch(&self) -> usize {
        ((self.last() + 1).div_ceil(32) * 32).div_ceil(self.ch)
    }

    #[inline]
    pub fn last_tree(&self, tree: Option<&TreeSpec>) -> usize {
        match tree {
            Some(tr) => self.pos0 + tr.max_depth(self.nl),
            None => self.last(),
        }
    }

    #[inline]
    pub fn nch_tree(&self, tree: Option<&TreeSpec>) -> usize {
        ((self.last_tree(tree) + 1).div_ceil(32) * 32).div_ceil(self.ch)
    }

    #[inline]
    pub fn is_sparse(&self, nch_full: usize) -> bool {
        self.pos0 >= 4096 && self.fast_max_mid_chunks > 0 && nch_full > 4 + self.fast_max_mid_chunks
    }

    #[inline]
    pub fn eff_nch_tree(&self, tree: Option<&TreeSpec>) -> usize {
        let full = self.nch_tree(tree);
        if self.is_sparse(full) {
            4 + self.fast_max_mid_chunks
        } else {
            full
        }
    }

    /// Effective attended chunks for KV head `kvh` under optional DuoAttention head mask.
    /// `:strict` (`fast_max_mid_chunks == 0`) ALWAYS returns `nch_full` (100% lossless full retrieval).
    #[inline]
    pub fn kvh_nch(&self, kvh: usize, nch_full: usize, duo: Option<DuoLayerMask<'_>>) -> usize {
        if !self.is_sparse(nch_full) {
            return nch_full;
        }
        if let Some(d) = duo {
            if d.is_streaming(kvh) {
                return d.streaming_nch(self.ch, self.pos0, nch_full);
            }
        }
        (4 + self.fast_max_mid_chunks).min(nch_full)
    }

    /// Per-KV-head partial-slot stride (`<= nch_full`) matching [`Self::chunks_stats_tree_long_ctx`].
    #[inline]
    pub fn eff_slot_stride(&self, tree: Option<&TreeSpec>, duo: Option<DuoLayerMask<'_>>) -> usize {
        let full = self.nch_tree(tree);
        if !self.is_sparse(full) {
            return full;
        }
        let mut stride = 0usize;
        for kvh in 0..self.nkv {
            stride = stride.max(self.kvh_nch(kvh, full, duo));
        }
        stride.max(1)
    }

    /// Populate `scr.sparse_chunks` with `[0, top_mid..., nch-3, nch-2, nch-1]` for Q8_0 KV head
    /// `kvh` using Quest `4×64` sub-page `(k_min, k_max)` bounding-box upper-bound recall
    /// (always pinning chunk 0 `pos < 4` sinks + last 3 recency chunks).
    ///
    /// # Safety
    /// `kvh` must index a live head in `self.q8` with all query lanes readable
    /// for the configured group size and head width throughout selection.
    pub unsafe fn select_sparse_chunks_quest(
        &self,
        kvh: usize,
        nch_full: usize,
        quest: &QuestSubPageIndex,
        scr: &mut FaScratch,
    ) {
        let group = self.group;
        let hd = self.hd;
        let rb = super::kv8::row_bytes(hd);
        let qc_base = self.q8.add(kvh * self.cpk * rb);
        let lane_probe_count = if self.nl > 1 { 2 } else { 1 };
        let mut queries = Vec::with_capacity(group * lane_probe_count);
        let probe_lanes = [0usize, self.nl.saturating_sub(1)];
        for &ln in probe_lanes.iter().take(lane_probe_count) {
            for g in 0..group {
                let col = ln * group + g;
                let row = std::slice::from_raw_parts(qc_base.add(col * rb), rb);
                queries.push(PreparedQuestQuery::from_q8(row, hd, &mut scr.quest_q_deq));
            }
        }
        quest.select_top_mid_chunks(
            kvh,
            self.ch,
            self.pos0,
            nch_full,
            self.fast_max_mid_chunks,
            &queries,
            &mut scr.sparse_chunks,
        );
        scr.sparse_kvh = kvh;
    }

    /// Populate `scr.sparse_chunks` with `[0, top_mid..., nch-3, nch-2, nch-1]` for Q8_0 KV head
    /// `kvh` by probing 2 stride-128 landmark keys directly from `self.k` (`0 B` extra RAM).
    #[expect(clippy::needless_range_loop)]
    unsafe fn select_sparse_chunks(&self, kvh: usize, nch_full: usize, scr: &mut FaScratch) {
        let mid_end = nch_full - 3;
        let k_top = self.fast_max_mid_chunks;
        let group = self.group;
        let hd = self.hd;
        let rb = super::kv8::row_bytes(hd);
        let qc = self.q8.add(kvh * self.cpk * rb);
        if scr.sparse_scores.len() < 2 * group {
            scr.sparse_scores.resize(2 * group, 0.0);
        }
        let mut best: [(f32, usize); 16] = [(f32::NEG_INFINITY, usize::MAX); 16];
        let k_cap = k_top.min(best.len());
        let stride_lm = (self.ch / 2).max(1);
        for c in 1..mid_end {
            let p0 = c * self.ch;
            let p1 = (p0 + stride_lm).min(self.pos0.saturating_sub(1));
            let mut score = f32::NEG_INFINITY;
            for &p in &[p0, p1] {
                if p < self.pos0 {
                    super::kv8::score_local(
                        hd,
                        self.k.add((kvh * self.n_ctx + p) * rb),
                        qc,
                        group,
                        scr.sparse_scores.as_mut_ptr(),
                        1,
                    );
                    for g in 0..group {
                        let v = scr.sparse_scores[g];
                        if v > score {
                            score = v;
                        }
                    }
                }
            }
            let mut pos = k_cap;
            while pos > 0 {
                let (bs, bc) = best[pos - 1];
                if score > bs || (score == bs && c < bc) {
                    pos -= 1;
                } else {
                    break;
                }
            }
            if pos < k_cap {
                for j in (pos + 1..k_cap).rev() {
                    best[j] = best[j - 1];
                }
                best[pos] = (score, c);
            }
        }
        scr.sparse_chunks.clear();
        scr.sparse_chunks.push(0);
        for &(_, c) in best.iter().take(k_cap) {
            if c != usize::MAX {
                scr.sparse_chunks.push(c);
            }
        }
        scr.sparse_chunks[1..].sort_unstable();
        scr.sparse_chunks.push(nch_full - 3);
        scr.sparse_chunks.push(nch_full - 2);
        scr.sparse_chunks.push(nch_full - 1);
        scr.sparse_kvh = kvh;
    }

    /// Effective Q8_0 PV mode for this run:
    /// - `:strict` (`fast_max_mid_chunks == 0`) ALWAYS stays 100% lossless bit-identical
    ///   (`PvMode::Fast`), ignoring `OXE_KV8_PV_MODE`.
    /// - `:fast` / `:turbo` (`fast_max_mid_chunks > 0`) defaults to `PvMode::I16` with
    ///   attention-sink (`pos < 4`) + recency-tail (`last 16`) FP32 pinning, overridable via
    ///   `OXE_KV8_PV_MODE=fast|i16|i8`.
    #[inline]
    pub fn effective_pv_mode(&self) -> PvMode {
        if self.fast_max_mid_chunks == 0 {
            return PvMode::Fast;
        }
        if let Some(m) = kv8_pv_mode_env_override() {
            return m;
        }
        PvMode::I16
    }

    /// Step 1 (before the single internal barrier): this thread's (KV head, chunk) items.
    ///
    /// # Safety
    /// All pointers valid for the shapes above; cached K/V rows < pos0 complete and read-only;
    /// local K rows, raw V rows, q8 and gates complete and read-only; partial slots of this
    /// thread's items are written by no one else; `ch % 32 == 0`, `hd % 32 == 0`, `nl <= MAX_LANES`.
    pub unsafe fn chunks_stats(
        &self,
        tid: usize,
        nth: usize,
        scr: &mut FaScratch,
        stats: Option<&[AtomicU64; 3]>,
    ) {
        self.chunks_stats_tree(tid, nth, scr, stats, None)
    }

    /// [`Self::chunks_stats`] with optional tree topology (`tree = Some(..)`).
    ///
    /// # Safety
    /// As [`Self::chunks_stats`].
    pub unsafe fn chunks_stats_tree(
        &self,
        tid: usize,
        nth: usize,
        scr: &mut FaScratch,
        stats: Option<&[AtomicU64; 3]>,
        tree: Option<&TreeSpec>,
    ) {
        self.chunks_stats_tree_pv(tid, nth, scr, stats, tree, self.effective_pv_mode())
    }

    /// [`Self::chunks_stats_tree`] with an explicit [`PvMode`] override (`Fast` = lossless FP32;
    /// `I16` / `I8` = `i8mm` USMMLA with attention-sink [`Q8_PV_PIN_HEAD`] + recency-tail
    /// [`Q8_PV_PIN_TAIL`] FP32 pinning).
    ///
    /// # Safety
    /// As [`Self::chunks_stats`].
    pub unsafe fn chunks_stats_tree_pv(
        &self,
        tid: usize,
        nth: usize,
        scr: &mut FaScratch,
        stats: Option<&[AtomicU64; 3]>,
        tree: Option<&TreeSpec>,
        pv_mode: PvMode,
    ) {
        self.chunks_stats_tree_long_ctx(tid, nth, scr, stats, tree, pv_mode, None, None)
    }

    /// [`Self::chunks_stats_tree_pv`] with optional `:fast` / `:turbo` Rank #6 Long-Context
    /// acceleration: [`QuestSubPageIndex`] (`4×64` sub-page bounding-box top-K recall replacing
    /// naive stride-128 landmarks) and [`DuoLayerMask`] (Retrieval vs Streaming `sink + local`
    /// head split).
    ///
    /// **Strict Isolation Invariant**: when `fast_max_mid_chunks == 0` (`:strict`), all heads attend to every chunk.
    /// Only proven zero weights may be elided with an explicitly enabled live index.
    ///
    /// # Safety
    /// As [`Self::chunks_stats`].
    #[allow(clippy::too_many_arguments)]
    #[expect(clippy::chunks_exact_to_as_chunks, clippy::needless_range_loop)]
    pub unsafe fn chunks_stats_tree_long_ctx(
        &self,
        tid: usize,
        nth: usize,
        scr: &mut FaScratch,
        stats: Option<&[AtomicU64; 3]>,
        tree: Option<&TreeSpec>,
        pv_mode: PvMode,
        quest: Option<&QuestSubPageIndex>,
        duo: Option<DuoLayerMask<'_>>,
    ) {
        let (hd, group, nl, pos0) = (self.hd, self.group, self.nl, self.pos0);
        let rb = super::kv8::row_bytes(hd);
        let ncol = self.ncol();
        let nc4 = ncol.div_ceil(4) * 4;
        let last = self.last_tree(tree);
        let n32 = (last + 1).div_ceil(32) * 32;
        let nch_full = self.nch_tree(tree);
        let sparse = self.is_sparse(nch_full);
        let slot_stride = self.eff_slot_stride(tree, duo);
        let mut head_offsets = [0usize; 65];
        let mut head_offsets_dyn: Vec<usize> = Vec::new();
        let offsets: &[usize] = if self.nkv < head_offsets.len() {
            let mut acc = 0usize;
            for kvh in 0..self.nkv {
                head_offsets[kvh] = acc;
                acc += self.kvh_nch(kvh, nch_full, duo);
            }
            head_offsets[self.nkv] = acc;
            &head_offsets[..=self.nkv]
        } else {
            head_offsets_dyn.reserve(self.nkv + 1);
            let mut acc = 0usize;
            for kvh in 0..self.nkv {
                head_offsets_dyn.push(acc);
                acc += self.kvh_nch(kvh, nch_full, duo);
            }
            head_offsets_dyn.push(acc);
            &head_offsets_dyn
        };
        let items = offsets[self.nkv];
        let ss = self.ch;
        let pv_bits: i32 = match pv_mode {
            PvMode::I16 => 16,
            PvMode::I8 => 8,
            PvMode::Fast | PvMode::Ref => 0,
        };
        if scr.s.len() < ncol * ss {
            scr.s.resize(ncol * ss, 0.0);
        }
        if scr.p.len() < ncol * ss {
            scr.p.resize(ncol * ss, 0);
        }
        if scr.nv.len() < ncol {
            scr.nv.resize(ncol, 0);
        }
        let int_floats = if pv_bits != 0 {
            (ffi::oxe_pv_q8_int_scratch(hd as i32, ss as i32, ncol as i32) as usize).div_ceil(4)
        } else {
            0
        };
        let need_pv = (2 * ss * nc4).max(int_floats);
        if scr.pv_scr.len() < need_pv {
            scr.pv_scr.resize(need_pv, 0.0);
        }
        if scr.v_local.len() < nl * rb {
            scr.v_local.resize(nl * rb, 0);
        }
        if sparse {
            scr.sparse_kvh = usize::MAX;
        }
        let tail_start = (pos0 + 1).saturating_sub(Q8_PV_PIN_TAIL);
        let cert = quest.filter(|q| {
            q.cert.is_some()
                && !sparse
                && tree.is_none()
                && ss.is_multiple_of(64)
                && hd <= 256
                && ncol <= 64
                && self.scale.is_finite()
                && self.scale > 0.
        });
        let mut prepared_head = None;
        let s = scr.s.as_mut_ptr();
        let mut cur_kvh = 0usize;
        for it in items * tid / nth..items * (tid + 1) / nth {
            while cur_kvh + 1 < self.nkv && it >= offsets[cur_kvh + 1] {
                cur_kvh += 1;
            }
            let kvh = cur_kvh;
            let slot = it - offsets[kvh];
            let ch = if sparse {
                if scr.sparse_kvh != kvh {
                    if let Some(d) = duo.filter(|d| d.is_streaming(kvh)) {
                        d.fill_streaming_chunks(
                            self.ch,
                            self.pos0,
                            nch_full,
                            &mut scr.sparse_chunks,
                        );
                        scr.sparse_kvh = kvh;
                    } else if let Some(q_idx) = quest {
                        self.select_sparse_chunks_quest(kvh, nch_full, q_idx, scr);
                    } else {
                        self.select_sparse_chunks(kvh, nch_full, scr);
                    }
                }
                scr.sparse_chunks[slot]
            } else {
                slot
            };
            let s0 = ch * self.ch;
            let e = (s0 + self.ch).min(n32);
            let len = e - s0;
            let qc = self.q8.add(kvh * self.cpk * rb);
            // [1] Q8_0 K . Q scores into L1 scratch `s`
            let ce = e.min(pos0);
            let n_cached = ce.saturating_sub(s0);
            let score = |offset: usize, count: usize| {
                ffi::oxe_dot_q8_tile(
                    hd as i32,
                    self.k.add((kvh * self.n_ctx + s0 + offset) * rb),
                    rb as i64,
                    count as i32,
                    qc,
                    rb as i64,
                    ncol as i32,
                    s.add(offset),
                    1,
                    ss as i64,
                );
            };
            // Whole cached chunks only. Splitting at multiples of 64 keeps
            // the same microkernel and reduction order, even on short tails.
            let indexed = cert.filter(|_| n_cached == ss && ss >= 128);
            if let Some(index) = indexed {
                if prepared_head != Some(kvh) {
                    prepared_head = Some(kvh);
                    scr.cert_queries.clear();
                    scr.quest_q_deq.resize(hd, 0.);
                    for c in 0..ncol {
                        let row = std::slice::from_raw_parts(qc.add(c * rb), rb);
                        super::kv8::deq_f32(row, hd, &mut scr.quest_q_deq);
                        scr.cert_queries.push(CertifiedQuery::new(&scr.quest_q_deq));
                    }
                }
                let pages = ss / 64;
                let mut peak = f32::NEG_INFINITY;
                let mut first = 0;
                scr.cert_bounds.clear();
                for page in 0..pages {
                    for q in &scr.cert_queries {
                        let u = q.score_subpage(index, kvh, s0 / 64 + page);
                        scr.cert_bounds.push(u);
                        if u > peak {
                            peak = u;
                            first = page;
                        }
                    }
                }
                score(first * 64, 64);
                let mut lower = [f32::NEG_INFINITY; 64];
                for (c, m) in lower[..ncol].iter_mut().enumerate() {
                    let start = c * ss + first * 64;
                    *m = std::slice::from_raw_parts(s.add(start), 64)
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max)
                        * self.scale;
                }
                let mut skipped = 0;
                for (page, bounds) in scr.cert_bounds.chunks_exact(ncol).enumerate() {
                    if page == first {
                        continue;
                    }
                    if bounds
                        .iter()
                        .zip(lower.iter())
                        .all(|(&u, &m)| cert_zero(u, self.scale, m))
                    {
                        for c in 0..ncol {
                            std::slice::from_raw_parts_mut(s.add(c * ss + page * 64), 64)
                                .fill(f32::NEG_INFINITY);
                        }
                        skipped += 1;
                    } else {
                        score(page * 64, 64);
                    }
                }
                let counts = index.cert.as_ref().unwrap();
                counts.pages.fetch_add(pages as u64, Relaxed);
                counts.skipped.fetch_add(skipped, Relaxed);
            } else if n_cached > 0 {
                score(0, n_cached);
            }
            let pin_head = if pv_bits != 0 {
                Q8_PV_PIN_HEAD.saturating_sub(s0).min(n_cached) as i32
            } else {
                0
            };
            let idx = kvh * slot_stride + slot;
            if let Some(tr) = tree.filter(|_| e > pos0) {
                if scr.ml_tmp.len() < 2 * group {
                    scr.ml_tmp.resize(2 * group, 0.0);
                }
                for i in 0..nl {
                    let dst = &mut scr.v_local[i * rb..(i + 1) * rb];
                    let vr = std::slice::from_raw_parts(self.vraw[i].add(kvh * hd), hd);
                    super::kv8::quant_row(vr, dst);
                }
                for ln in 0..nl {
                    let d = tr.depth[ln] as usize;
                    let pos_eff = pos0 + d;
                    let loc_start = s0.max(pos0);
                    let loc_end = e.min(pos_eff + 1);
                    let n_local = loc_end.saturating_sub(loc_start);
                    let mut v_loc_ptrs = [std::ptr::null::<u8>(); MAX_LANES];
                    for (li, p) in (loc_start..loc_end).enumerate() {
                        let k = p - pos0;
                        let anc_ln = tr.anc[ln][k] as usize;
                        super::kv8::score_local(
                            hd,
                            self.k_local[anc_ln].add(kvh * rb),
                            qc.add(ln * group * rb),
                            group,
                            s.add(ln * group * ss + (p - s0)),
                            ss,
                        );
                        v_loc_ptrs[li] = scr.v_local.as_ptr().add(anc_ln * rb);
                    }
                    let nv_ln = (pos_eff + 1).saturating_sub(s0).min(len) as i32;
                    scr.nv[..group].fill(nv_ln);
                    let pin_tail_ln = if pv_bits != 0 {
                        let ts_ln = (pos_eff + 1).saturating_sub(Q8_PV_PIN_TAIL);
                        (s0 + n_cached).saturating_sub(ts_ln.max(s0)) as i32
                    } else {
                        0
                    };
                    ffi::oxe_attn_fchunk_q8_ex(
                        s.add(ln * group * ss),
                        ss as i64,
                        group as i32,
                        scr.nv.as_ptr(),
                        len as i32,
                        self.scale,
                        self.v.add((kvh * self.n_ctx + s0) * rb),
                        n_cached as i32,
                        v_loc_ptrs.as_ptr(),
                        loc_start.saturating_sub(s0) as i32,
                        n_local as i32,
                        rb as i64,
                        hd as i32,
                        scr.p.as_mut_ptr().add(ln * group * len),
                        scr.pv_scr.as_mut_ptr() as *mut core::ffi::c_void,
                        self.part.add(idx * ncol * hd + ln * group * hd),
                        scr.ml_tmp.as_mut_ptr(),
                        pv_bits,
                        pin_head,
                        pin_tail_ln,
                    );
                    let ml_dst = self.ml.add(idx * 2 * ncol);
                    for g in 0..group {
                        *ml_dst.add(ln * group + g) = scr.ml_tmp[g];
                        *ml_dst.add(ncol + ln * group + g) = scr.ml_tmp[group + g];
                    }
                }
                if let Some(st) = stats {
                    let (mut full, mut z, mut t) = (0u64, 0u64, 0u64);
                    for c in 0..ncol {
                        let d = tr.depth[c / group] as usize;
                        let nv = (pos0 + d + 1).saturating_sub(s0).min(len);
                        let w = &scr.p[c * len..c * len + nv];
                        for b in w.chunks_exact(32) {
                            let m = b.iter().map(|&x| x & 0x7fff).max().unwrap_or(0);
                            full += 1;
                            z += (m == 0) as u64;
                            t += (m < 0x1400) as u64;
                        }
                    }
                    st[0].fetch_add(full, Relaxed);
                    st[1].fetch_add(z, Relaxed);
                    st[2].fetch_add(t, Relaxed);
                }
                continue;
            }
            let loc_start = s0.max(pos0);
            let loc_end = e.min(last + 1);
            let n_local = loc_end.saturating_sub(loc_start);
            let mut v_loc_ptrs = [std::ptr::null::<u8>(); MAX_LANES];
            for (li, p) in (loc_start..loc_end).enumerate() {
                let i = p - pos0;
                super::kv8::score_local(
                    hd,
                    self.k_local[i].add(kvh * rb),
                    qc.add(i * group * rb),
                    (nl - i) * group,
                    s.add(i * group * ss + (p - s0)),
                    ss,
                );
                // Quantize this run's V row locally (zero race with designated vcache8 writer)
                let dst = &mut scr.v_local[li * rb..(li + 1) * rb];
                let vr = std::slice::from_raw_parts(self.vraw[i].add(kvh * hd), hd);
                super::kv8::quant_row(vr, dst);
                v_loc_ptrs[li] = dst.as_ptr();
            }
            for (c, v) in scr.nv.iter_mut().enumerate().take(ncol) {
                *v = (pos0 + c / group + 1).saturating_sub(s0).min(len) as i32;
            }
            let pin_tail = if pv_bits != 0 {
                (s0 + n_cached).saturating_sub(tail_start.max(s0)) as i32
            } else {
                0
            };
            ffi::oxe_attn_fchunk_q8_ex(
                s,
                ss as i64,
                ncol as i32,
                scr.nv.as_ptr(),
                len as i32,
                self.scale,
                self.v.add((kvh * self.n_ctx + s0) * rb),
                n_cached as i32,
                v_loc_ptrs.as_ptr(),
                loc_start.saturating_sub(s0) as i32,
                n_local as i32,
                rb as i64,
                hd as i32,
                scr.p.as_mut_ptr(),
                scr.pv_scr.as_mut_ptr() as *mut core::ffi::c_void,
                self.part.add(idx * ncol * hd),
                self.ml.add(idx * 2 * ncol),
                pv_bits,
                pin_head,
                pin_tail,
            );
            if let Some(index) = indexed {
                let zeros = (0..len)
                    .filter(|&p| (0..ncol).all(|c| scr.p[c * len + p] == 0))
                    .count();
                index
                    .cert
                    .as_ref()
                    .unwrap()
                    .zeros
                    .fetch_add(zeros as u64, Relaxed);
            }
            if let Some(st) = stats {
                let (mut full, mut z, mut t) = (0u64, 0u64, 0u64);
                for c in 0..ncol {
                    let nv = scr.nv[c].max(0) as usize;
                    let w = &scr.p[c * len..c * len + nv];
                    for b in w.chunks_exact(32) {
                        let m = b.iter().map(|&x| x & 0x7fff).max().unwrap_or(0);
                        full += 1;
                        z += (m == 0) as u64;
                        t += (m < 0x1400) as u64;
                    }
                }
                st[0].fetch_add(full, Relaxed);
                st[1].fetch_add(z, Relaxed);
                st[2].fetch_add(t, Relaxed);
            }
        }
    }

    /// Step 2 (after the single internal barrier): chunk-ordered merge + sigmoid gate.
    ///
    /// # Safety
    /// As [`Self::chunks_stats`]; every partial complete.
    pub unsafe fn merge(&self, tid: usize, nth: usize, scr: &mut FaScratch) {
        self.merge_tree(tid, nth, scr, None)
    }

    /// [`Self::merge`] with optional tree topology.
    ///
    /// # Safety
    /// As [`Self::merge`].
    pub unsafe fn merge_tree(
        &self,
        tid: usize,
        nth: usize,
        scr: &mut FaScratch,
        tree: Option<&TreeSpec>,
    ) {
        self.merge_tree_long_ctx(tid, nth, scr, tree, None)
    }

    /// [`Self::merge_tree`] matching [`Self::chunks_stats_tree_long_ctx`] (honoring per-KV-head
    /// DuoAttention streaming vs retrieval chunk counts in `:fast` / `:turbo`).
    ///
    /// # Safety
    /// As [`Self::merge`].
    pub unsafe fn merge_tree_long_ctx(
        &self,
        tid: usize,
        nth: usize,
        scr: &mut FaScratch,
        tree: Option<&TreeSpec>,
        duo: Option<DuoLayerMask<'_>>,
    ) {
        let (hd, group) = (self.hd, self.group);
        let ncol = self.ncol();
        let nch_full = self.nch_tree(tree);
        let slot_stride = self.eff_slot_stride(tree, duo);
        if scr.w.len() < slot_stride.div_ceil(4) * 4 {
            scr.w.resize(slot_stride.div_ceil(4) * 4, 0.0);
        }
        let rows = self.nkv * hd;
        let my = rows * tid / nth..rows * (tid + 1) / nth;
        for kvh in 0..self.nkv {
            let a = my.start.max(kvh * hd).min((kvh + 1) * hd) - kvh * hd;
            let b = my.end.max(kvh * hd).min((kvh + 1) * hd) - kvh * hd;
            if a >= b {
                continue;
            }
            let head_nch = self.kvh_nch(kvh, nch_full, duo);
            let base = kvh * slot_stride;
            for col in 0..ncol {
                let (ln, g) = (col / group, col % group);
                let h = kvh * group + g;
                let ml = self.ml.add(base * 2 * ncol + col);
                ffi::oxe_attn_fmerge_f32(
                    head_nch as i32,
                    self.part.add(base * ncol * hd + col * hd),
                    (ncol * hd) as i64,
                    ml,
                    ml.add(ncol),
                    (2 * ncol) as i64,
                    a as i32,
                    b as i32,
                    self.gate.add((kvh * self.cpk + col) * hd),
                    self.out.add(ln * self.out_ls + h * hd),
                    scr.w.as_mut_ptr(),
                );
            }
        }
    }

    /// Merge all `(kvh, g)` heads of a 1-lane run directly into thread-local `out_local[0..n_head*hd]`
    /// (bit-identical to [`Self::merge`], eliminating the `self.o` DRAM round-trip and the
    /// `AttnCore -> AttnOut` barrier on `T=1` decode).
    ///
    /// # Safety
    /// `self.nl == 1`, `out_local.len() >= self.nkv * self.group * self.hd`, every partial and
    /// gate complete and read-only.
    pub unsafe fn merge_all_1lane(&self, scr: &mut FaScratch, out_local: &mut [f32]) {
        self.merge_all_1lane_long_ctx(scr, out_local, None)
    }

    /// [`Self::merge_all_1lane`] matching [`Self::chunks_stats_tree_long_ctx`] under optional
    /// [`DuoLayerMask`].
    ///
    /// # Safety
    /// As [`Self::merge_all_1lane`].
    pub unsafe fn merge_all_1lane_long_ctx(
        &self,
        scr: &mut FaScratch,
        out_local: &mut [f32],
        duo: Option<DuoLayerMask<'_>>,
    ) {
        debug_assert_eq!(self.nl, 1);
        let (hd, group) = (self.hd, self.group);
        let ncol = group;
        let nch_full = self.nch_tree(None);
        let slot_stride = self.eff_slot_stride(None, duo);
        if scr.w.len() < slot_stride.div_ceil(4) * 4 {
            scr.w.resize(slot_stride.div_ceil(4) * 4, 0.0);
        }
        for kvh in 0..self.nkv {
            let head_nch = self.kvh_nch(kvh, nch_full, duo);
            let base = kvh * slot_stride;
            for g in 0..group {
                let h = kvh * group + g;
                let ml = self.ml.add(base * 2 * ncol + g);
                ffi::oxe_attn_fmerge_f32(
                    head_nch as i32,
                    self.part.add(base * ncol * hd + g * hd),
                    (ncol * hd) as i64,
                    ml,
                    ml.add(ncol),
                    (2 * ncol) as i64,
                    0,
                    hd as i32,
                    self.gate.add((kvh * self.cpk + g) * hd),
                    out_local.as_mut_ptr().add(h * hd),
                    scr.w.as_mut_ptr(),
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::kv8;

    #[test]
    fn cert_zero_margin_bitwise() {
        // Exercise the real vector exponential, fp16 rounding, normalizer and P.V.
        let run = |m: f32, v: f32| {
            let mut scores = [v; 128];
            scores[0] = m;
            let mut prob = [0; 128];
            let mut ml = [0.; 2];
            let mut out = [0.; 32];
            let mut scratch = [0.; 1024];
            let mut values = [1u8; 34 * 128];
            for block in values.as_chunks_mut::<34>().0 {
                block[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
            }
            // SAFETY: one column, 128 full cached Q8 rows, no local rows.
            unsafe {
                ffi::oxe_attn_fchunk_q8(
                    scores.as_mut_ptr(),
                    128,
                    1,
                    &128,
                    128,
                    1.,
                    values.as_ptr(),
                    128,
                    std::ptr::null(),
                    0,
                    0,
                    34,
                    32,
                    prob.as_mut_ptr(),
                    scratch.as_mut_ptr(),
                    out.as_mut_ptr(),
                    ml.as_mut_ptr(),
                );
            }
            (prob, ml.map(f32::to_bits), out.map(f32::to_bits))
        };
        for m in [-32., -0., f32::from_bits(1), 32.] {
            for gap in [0., 17.32, 17.33, 17.5, 17.999, 18., 18.001, 32.] {
                let v = m - gap;
                let original = run(m, v);
                assert_eq!(original.0[1] == 0, gap >= 17.33);
                if cert_zero(v, 1., m) {
                    assert_eq!(original, run(m, f32::NEG_INFINITY));
                }
                assert_eq!(cert_zero(v, 1., m), gap >= 18.);
            }
        }
        assert!(!cert_zero(1e30, 1., 1e30));
        assert!(!cert_zero(f32::NAN, 1., 0.));
    }

    #[test]
    fn cert_zero_random_q8_bound() {
        let mut seed = 41u64;
        for hd in [32, 64, 128, 256] {
            let rb = kv8::row_bytes(hd);
            let mut rows = vec![0; rb * 65];
            for round in 0..64 {
                for block in rows.as_chunks_mut::<34>().0 {
                    for byte in block.iter_mut() {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        *byte = (seed >> 56) as u8;
                    }
                    // Signed half subnormal through largest finite scale.
                    block[1] &= 0xfb;
                    if round == 0 {
                        block[..2].copy_from_slice(&1u16.to_le_bytes());
                    }
                }
                let (keys, q) = rows.split_at(rb * 64);
                let mut index = QuestSubPageIndex::new(1, hd, 64);
                let mut scores = [0.; 64];
                // SAFETY: 64 contiguous rows of keys and one query of the same size.
                unsafe {
                    index.sync_from_q8_cache(keys.as_ptr(), 64, 0, 64);
                    ffi::oxe_dot_q8_tile(
                        hd as i32,
                        keys.as_ptr(),
                        rb as i64,
                        64,
                        q.as_ptr(),
                        rb as i64,
                        1,
                        scores.as_mut_ptr(),
                        1,
                        64,
                    );
                }
                let mut values = vec![0.; hd];
                kv8::deq_f32(q, hd, &mut values);
                let u = CertifiedQuery::new(&values).score_subpage(&index, 0, 0);
                assert!(u.is_finite() && scores.iter().all(|&x| x <= u));
            }
        }
    }

    /// Direct model-free parity test of `FaQ8` against reference tiled Q8_0 attention
    /// (`oxe_dot_q8_tile` + `oxe_attn_softmax_row_f16` + `oxe_pv_q8`) across chunk boundaries,
    /// multiple lanes, and multiple threads.
    #[test]
    fn fattn_q8_matches_reference_kv8_across_chunks_lanes_and_threads() {
        let hd = 128usize;
        let rb = kv8::row_bytes(hd);
        let nkv = 2usize;
        let group = 4usize;
        let nhead = nkv * group;
        let ch = 128usize;
        let mut seed = 0xfeed_face_1234_5678u64;
        let mut next_f32 = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) * (2.0 / 16_777_216.0) - 1.0
        };

        for &(n, nl) in &[
            (1usize, 1usize),
            (2, 1),
            (33, 2),
            (127, 4),
            (128, 2),
            (260, 4),
            (261, 1),
            (130, 12),
            (260, 16),
        ] {
            let pos0 = n - 1;
            let last = pos0 + nl - 1;
            let n_ctx = (last + 1).div_ceil(256).max(1) * 256;
            let scale = 1.0 / (hd as f32).sqrt();
            let cpk = nl * group;

            let mut kcache = vec![0u8; nkv * n_ctx * rb];
            let mut vcache = vec![0u8; nkv * n_ctx * rb];
            let mut k_local_buf = vec![vec![0u8; nkv * rb]; nl];
            let mut vraw_buf = vec![vec![0f32; nkv * hd]; nl];
            let mut row_f32 = vec![0f32; hd];
            for kvh in 0..nkv {
                for p in 0..=last {
                    for x in &mut row_f32 {
                        *x = next_f32() * 1.5;
                    }
                    if n == 261 {
                        for x in &mut row_f32 {
                            *x += if p % 128 < 64 { -4. } else { 4. };
                        }
                    }
                    let mut qk = vec![0u8; rb];
                    kv8::quant_row(&row_f32, &mut qk);
                    if p < pos0 {
                        kcache[(kvh * n_ctx + p) * rb..(kvh * n_ctx + p + 1) * rb]
                            .copy_from_slice(&qk);
                    } else {
                        let i = p - pos0;
                        k_local_buf[i][kvh * rb..(kvh + 1) * rb].copy_from_slice(&qk);
                        // Also populate reference cache for the tiled oracle.
                        kcache[(kvh * n_ctx + p) * rb..(kvh * n_ctx + p + 1) * rb]
                            .copy_from_slice(&qk);
                    }

                    for x in &mut row_f32 {
                        *x = next_f32() * 1.5;
                    }
                    let mut qv = vec![0u8; rb];
                    kv8::quant_row(&row_f32, &mut qv);
                    if p < pos0 {
                        vcache[(kvh * n_ctx + p) * rb..(kvh * n_ctx + p + 1) * rb]
                            .copy_from_slice(&qv);
                    } else {
                        let i = p - pos0;
                        vraw_buf[i][kvh * hd..(kvh + 1) * hd].copy_from_slice(&row_f32);
                        vcache[(kvh * n_ctx + p) * rb..(kvh * n_ctx + p + 1) * rb]
                            .copy_from_slice(&qv);
                    }
                }
            }
            let mut q8 = vec![0u8; nkv * cpk * rb];
            let mut gate = vec![0f32; nkv * cpk * hd];
            for c in 0..nkv * cpk {
                for x in &mut row_f32 {
                    *x = next_f32() * 2.0 + if n == 261 { 2. } else { 0. };
                }
                kv8::quant_row(&row_f32, &mut q8[c * rb..(c + 1) * rb]);
                for d in 0..hd {
                    gate[c * hd + d] = 0.25 + 0.5 * (next_f32() * 0.5 + 0.5);
                }
            }

            // Reference tiled Q8_0 attention: oxe_dot_q8_tile -> oxe_attn_softmax_row_f16 -> oxe_pv_q8
            let n32 = (last + 1).div_ceil(32) * 32;
            let mut ref_out = vec![0f32; nl * nhead * hd];
            let mut scores = vec![0f32; cpk * n_ctx];
            let mut probs = vec![0u16; cpk * n32];
            let mut wp = vec![0f32; n_ctx];
            let mut dp = vec![0f32; n_ctx];
            let mut pv_out = vec![0f32; cpk * hd];
            let mut pv_scr = vec![0f32; n32 * cpk.div_ceil(4) * 4];
            for kvh in 0..nkv {
                unsafe {
                    ffi::oxe_dot_q8_tile(
                        hd as i32,
                        kcache[kvh * n_ctx * rb..].as_ptr(),
                        rb as i64,
                        (last + 1) as i32,
                        q8[kvh * cpk * rb..].as_ptr(),
                        rb as i64,
                        cpk as i32,
                        scores.as_mut_ptr(),
                        1,
                        n_ctx as i64,
                    );
                    for col in 0..cpk {
                        let ln = col / group;
                        let pos = pos0 + ln;
                        ffi::oxe_attn_softmax_row_f16(
                            scores[col * n_ctx..].as_ptr(),
                            pos as i32,
                            n_ctx as i32,
                            scale,
                            wp.as_mut_ptr(),
                            dp.as_mut_ptr(),
                            probs[col * n32..].as_mut_ptr(),
                            n32 as i32,
                        );
                    }
                    ffi::oxe_pv_q8(
                        hd as i32,
                        vcache[kvh * n_ctx * rb..].as_ptr(),
                        rb as i64,
                        0,
                        n32 as i32,
                        probs.as_ptr(),
                        n32 as i64,
                        cpk as i32,
                        pv_out.as_mut_ptr(),
                        pv_scr.as_mut_ptr(),
                    );
                }
                for col in 0..cpk {
                    let (ln, g) = (col / group, col % group);
                    let h = kvh * group + g;
                    for d in 0..hd {
                        ref_out[ln * nhead * hd + h * hd + d] =
                            pv_out[col * hd + d] * gate[(kvh * cpk + col) * hd + d];
                    }
                }
            }

            // Poison cache rows >= pos0 so FaQ8 proves it never reads them!
            for kvh in 0..nkv {
                for p in pos0..n_ctx {
                    kcache[(kvh * n_ctx + p) * rb..(kvh * n_ctx + p + 1) * rb].fill(0xff);
                    vcache[(kvh * n_ctx + p) * rb..(kvh * n_ctx + p + 1) * rb].fill(0xff);
                }
            }

            let mut k_local = [std::ptr::null::<u8>(); MAX_LANES];
            let mut vraw = [std::ptr::null::<f32>(); MAX_LANES];
            for i in 0..nl {
                k_local[i] = k_local_buf[i].as_ptr();
                vraw[i] = vraw_buf[i].as_ptr();
            }

            let mut index = QuestSubPageIndex::new(nkv, hd, n_ctx);
            index.cert = Some(Default::default());
            // SAFETY: only the complete cached prefix is indexed.
            unsafe {
                index.sync_from_q8_cache(kcache.as_ptr(), n_ctx, 0, pos0);
            }
            let mut out1: Option<Vec<f32>> = None;
            for nth in [1usize, 2, 4] {
                let mut part = vec![0f32; part_len(n_ctx, nkv, group, hd, nl)];
                let mut ml = vec![0f32; ml_len(n_ctx, nkv, group, nl)];
                let mut out = vec![f32::NAN; nl * nhead * hd];
                let fa = FaQ8 {
                    hd,
                    nkv,
                    group,
                    nl,
                    pos0,
                    ch,
                    scale,
                    k: kcache.as_ptr(),
                    n_ctx,
                    k_local,
                    v: vcache.as_ptr(),
                    vraw,
                    q8: q8.as_ptr(),
                    gate: gate.as_ptr(),
                    cpk,
                    part: part.as_mut_ptr(),
                    ml: ml.as_mut_ptr(),
                    out: out.as_mut_ptr(),
                    out_ls: nhead * hd,
                    fast_max_mid_chunks: 0,
                };
                let mut scrs = (0..nth).map(|_| FaScratch::default()).collect::<Vec<_>>();
                for (tid, scr) in scrs.iter_mut().enumerate() {
                    unsafe {
                        fa.chunks_stats_tree_long_ctx(
                            tid,
                            nth,
                            scr,
                            None,
                            None,
                            fa.effective_pv_mode(),
                            (nth > 1).then_some(&index),
                            None,
                        )
                    };
                }
                if n == 261 && nth > 1 {
                    assert!(index.cert.as_ref().unwrap().skipped.load(Relaxed) > 0);
                }
                for (tid, scr) in scrs.iter_mut().enumerate() {
                    unsafe { fa.merge(tid, nth, scr) };
                }
                match &out1 {
                    None => {
                        let (mut e2, mut r2) = (0f64, 0f64);
                        for (&a, &b) in out.iter().zip(&ref_out) {
                            assert!(a.is_finite());
                            e2 += ((a - b) as f64).powi(2);
                            r2 += (b as f64).powi(2);
                        }
                        let rel = (e2 / r2.max(1e-30)).sqrt();
                        assert!(
                            rel < 1e-3,
                            "FaQ8 n={n} nl={nl} rel_L2 vs ref kv8 = {rel:.3e}"
                        );
                        out1 = Some(out);
                    }
                    Some(w) => {
                        assert_eq!(
                            out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                            "FaQ8 n={n} nl={nl} nth={nth} differs from 1 thread"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn tree_spec_16_lanes_u16_mask() {
        let parents = [-1i32, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 11];
        let spec = TreeSpec::from_parents(&parents).unwrap();
        assert_eq!(spec.n, 16);
        assert_eq!(spec.depth[15], 4);
        // Ancestors of node 15: 0 -> 2 -> 5 -> 11 -> 15
        let expected_mask = (1u16 << 0) | (1u16 << 2) | (1u16 << 5) | (1u16 << 11) | (1u16 << 15);
        assert_eq!(spec.mask[15], expected_mask);
        assert_eq!(spec.mask32[15], expected_mask as u32);
        assert_eq!(&spec.anc[15][..=4], &[0, 2, 5, 11, 15]);
        assert!(!spec.linear[15]);
        assert!(spec.linear[0]);
        assert!(spec.linear[1]);
    }

    #[test]
    #[expect(clippy::needless_range_loop)]
    fn v0513_tree_spec_32_lanes_u32_mask() {
        let mut lin_parents = [-1i32; 32];
        for i in 1..32 {
            lin_parents[i] = (i - 1) as i32;
        }
        let lin = TreeSpec::from_parents(&lin_parents).unwrap();
        assert_eq!(lin.n, 32);
        assert!(lin.is_all_linear());
        assert_eq!(lin.depth[31], 31);
        assert_eq!(lin.mask32[31], u32::MAX);

        // 32-node branching tree with node 31 descending 0 -> 1 -> 16 -> 24 -> 31.
        let mut br_parents = [-1i32; 32];
        for i in 1..32 {
            br_parents[i] = (i - 1) as i32;
        }
        br_parents[16] = 1;
        br_parents[24] = 16;
        br_parents[31] = 24;
        let br = TreeSpec::from_parents(&br_parents).unwrap();
        assert_eq!(br.depth[31], 4);
        assert_eq!(
            br.mask32[31],
            (1u32 << 0) | (1u32 << 1) | (1u32 << 16) | (1u32 << 24) | (1u32 << 31)
        );
        assert_eq!(&br.anc[31][..=4], &[0, 1, 16, 24, 31]);
    }

    #[test]
    #[expect(clippy::needless_range_loop)]
    fn v0511_fattn_sparse_sink_local_top_landmarks_f16_and_q8() {
        let hd = 128usize;
        let rb = kv8::row_bytes(hd);
        let nkv = 2usize;
        let group = 4usize;
        let nhead = nkv * group;
        let ch = 256usize;
        let pos0 = 4096usize; // 17 chunks of 256: chunk 0 (sink), chunks 1..=13 (mid), chunks 14..=16 (local+tail)
        let nl = 2usize;
        let n_ctx = 4352usize;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let mut seed = 0x511a_c0de_2026_0511u64;
        let mut next_f32 = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) * (2.0 / 16_777_216.0) - 1.0
        };

        let mut k_f32 = vec![0.0f32; nkv * n_ctx * hd];
        let mut v_f32 = vec![0.0f32; nkv * n_ctx * hd];
        for x in &mut k_f32 {
            *x = next_f32() * 0.25;
        }
        for x in &mut v_f32 {
            *x = next_f32() * 0.5;
        }
        let mut q_f32 = vec![0.0f32; nl * nhead * hd];
        for (h, qh) in q_f32.chunks_exact_mut(hd).enumerate() {
            for d in 0..hd {
                qh[d] = if d == (h % 8) { 2.0 } else { next_f32() * 0.05 };
            }
        }
        // Plant strong landmark keys in middle chunk 2 (pos 512..768, stride-128 probes at 512 & 640)
        // and negative keys across all other mid chunks (1, 3..=13) so `fast_max_mid_chunks = 1`
        // unambiguously selects chunk 2!
        for kvh in 0..nkv {
            for c in 1usize..=13usize {
                let val = if c == 2 { 3.0 } else { -2.0 };
                for &p in &[c * 256, c * 256 + 128] {
                    let row = &mut k_f32[(kvh * n_ctx + p) * hd..(kvh * n_ctx + p + 1) * hd];
                    for d in 0..8 {
                        row[d] = val;
                    }
                }
            }
        }

        // Prepare F16 K, V^T, Q16
        let mut k16 = vec![0u16; nkv * n_ctx * hd];
        unsafe { ffi::oxe_f32_to_f16(k_f32.as_ptr(), k16.as_mut_ptr(), k_f32.len() as i64) };
        let mut vt16 = vec![0u16; nkv * hd * n_ctx];
        let mut v16_tmp = vec![0u16; hd];
        for kvh in 0..nkv {
            for p in 0..pos0 + nl {
                unsafe {
                    ffi::oxe_f32_to_f16(
                        v_f32[(kvh * n_ctx + p) * hd..].as_ptr(),
                        v16_tmp.as_mut_ptr(),
                        hd as i64,
                    );
                }
                for d in 0..hd {
                    vt16[(kvh * hd + d) * n_ctx + p] = v16_tmp[d];
                }
            }
        }
        let mut k_local16 = vec![vec![0u16; nkv * hd]; nl];
        for ln in 0..nl {
            for kvh in 0..nkv {
                let src = (kvh * n_ctx + pos0 + ln) * hd;
                k_local16[ln][kvh * hd..(kvh + 1) * hd].copy_from_slice(&k16[src..src + hd]);
            }
        }
        let cpk = nl * group;
        let mut q16_col = vec![0u16; nkv * cpk * hd];
        let mut q8_col = vec![0u8; nkv * cpk * rb];
        for kvh in 0..nkv {
            for ln in 0..nl {
                for g in 0..group {
                    let h = kvh * group + g;
                    let col = ln * group + g;
                    let qh = &q_f32[(ln * nhead + h) * hd..(ln * nhead + h + 1) * hd];
                    unsafe {
                        ffi::oxe_f32_to_f16(
                            qh.as_ptr(),
                            q16_col[(kvh * cpk + col) * hd..].as_mut_ptr(),
                            hd as i64,
                        );
                    }
                    kv8::quant_row(
                        qh,
                        &mut q8_col[(kvh * cpk + col) * rb..(kvh * cpk + col + 1) * rb],
                    );
                }
            }
        }
        let mut k8 = vec![0u8; nkv * n_ctx * rb];
        let mut v8 = vec![0u8; nkv * n_ctx * rb];
        for kvh in 0..nkv {
            for p in 0..pos0 + nl {
                kv8::quant_row(
                    &k_f32[(kvh * n_ctx + p) * hd..(kvh * n_ctx + p + 1) * hd],
                    &mut k8[(kvh * n_ctx + p) * rb..(kvh * n_ctx + p + 1) * rb],
                );
                kv8::quant_row(
                    &v_f32[(kvh * n_ctx + p) * hd..(kvh * n_ctx + p + 1) * hd],
                    &mut v8[(kvh * n_ctx + p) * rb..(kvh * n_ctx + p + 1) * rb],
                );
            }
        }
        let mut k_local8 = vec![vec![0u8; nkv * rb]; nl];
        let mut vraw_local = vec![vec![0.0f32; nkv * hd]; nl];
        for ln in 0..nl {
            for kvh in 0..nkv {
                let src_k = (kvh * n_ctx + pos0 + ln) * rb;
                k_local8[ln][kvh * rb..(kvh + 1) * rb].copy_from_slice(&k8[src_k..src_k + rb]);
                let src_v = (kvh * n_ctx + pos0 + ln) * hd;
                vraw_local[ln][kvh * hd..(kvh + 1) * hd].copy_from_slice(&v_f32[src_v..src_v + hd]);
            }
        }
        let gate = vec![1.0f32; nkv * cpk * hd];
        let mut k_loc16_ptrs = [std::ptr::null::<u16>(); MAX_LANES];
        let mut k_loc8_ptrs = [std::ptr::null::<u8>(); MAX_LANES];
        let mut vraw_ptrs = [std::ptr::null::<f32>(); MAX_LANES];
        for ln in 0..nl {
            k_loc16_ptrs[ln] = k_local16[ln].as_ptr();
            k_loc8_ptrs[ln] = k_local8[ln].as_ptr();
            vraw_ptrs[ln] = vraw_local[ln].as_ptr();
        }

        // Verify exact chunk selection for both Fa (F16) and FaQ8 (KV8):
        // With pos0=4096, ch=256 -> full_nch = 17 (chunks 0..=16; 0=sink, 1..=13=mid, 14..=16=local+tail)
        // fast_max_mid_chunks=1 must select `[0, 2, 14, 15, 16]` (selecting planted landmark chunk 2)!
        let mut part = vec![0.0f32; part_len(n_ctx, nkv, group, hd, nl)];
        let mut ml = vec![0.0f32; ml_len(n_ctx, nkv, group, nl)];
        let mut out = vec![0.0f32; nl * nhead * hd];
        let fa_probe = Fa {
            hd,
            nkv,
            group,
            nl,
            pos0,
            ch,
            scale,
            k: k16.as_ptr(),
            n_ctx,
            k_local: k_loc16_ptrs,
            vt: vt16.as_ptr(),
            v_stride: n_ctx,
            q16: q16_col.as_ptr(),
            gate: gate.as_ptr(),
            cpk,
            part: part.as_mut_ptr(),
            ml: ml.as_mut_ptr(),
            out: out.as_mut_ptr(),
            out_ls: nhead * hd,
            fast_max_mid_chunks: 1,
        };
        let mut scr_p = FaScratch::default();
        unsafe { fa_probe.select_sparse_chunks(0, 17, true, &mut scr_p) };
        assert_eq!(&scr_p.sparse_chunks, &[0, 2, 14, 15, 16]);

        let fa_q8_probe = FaQ8 {
            hd,
            nkv,
            group,
            nl,
            pos0,
            ch,
            scale,
            k: k8.as_ptr(),
            n_ctx,
            k_local: k_loc8_ptrs,
            v: v8.as_ptr(),
            vraw: vraw_ptrs,
            q8: q8_col.as_ptr(),
            gate: gate.as_ptr(),
            cpk,
            part: part.as_mut_ptr(),
            ml: ml.as_mut_ptr(),
            out: out.as_mut_ptr(),
            out_ls: nhead * hd,
            fast_max_mid_chunks: 1,
        };
        let mut scr_p8 = FaScratch::default();
        unsafe { fa_q8_probe.select_sparse_chunks(0, 17, &mut scr_p8) };
        assert_eq!(&scr_p8.sparse_chunks, &[0, 2, 14, 15, 16]);

        // Verify thread-count invariance (nth = 1, 2, 4) for both F16 and KV8 sparse modes
        // AND verify fast_max_mid_chunks = 0 vs 2 (since only 2 mid chunks exist, 2 == all chunks!).
        for &mid_cap in &[0usize, 1, 2] {
            let mut ref_f16: Option<Vec<u32>> = None;
            let mut ref_q8: Option<Vec<u32>> = None;
            for &nth in &[1usize, 2, 4] {
                let mut part_f = vec![f32::NAN; part_len(n_ctx, nkv, group, hd, nl)];
                let mut ml_f = vec![f32::NAN; ml_len(n_ctx, nkv, group, nl)];
                let mut out_f = vec![f32::NAN; nl * nhead * hd];
                let fa = Fa {
                    fast_max_mid_chunks: mid_cap,
                    part: part_f.as_mut_ptr(),
                    ml: ml_f.as_mut_ptr(),
                    out: out_f.as_mut_ptr(),
                    ..fa_probe
                };
                let mut scrs: Vec<FaScratch> = (0..nth).map(|_| FaScratch::default()).collect();
                for tid in 0..nth {
                    unsafe {
                        fa.chunks_stats_kq_f32_tree(tid, nth, &mut scrs[tid], None, true, None)
                    };
                }
                for tid in 0..nth {
                    unsafe { fa.merge_tree(tid, nth, &mut scrs[tid], None) };
                }
                assert!(out_f.iter().all(|v| v.is_finite()));
                let bits_f: Vec<u32> = out_f.iter().map(|v| v.to_bits()).collect();
                match &ref_f16 {
                    None => ref_f16 = Some(bits_f),
                    Some(prev) => {
                        assert_eq!(&bits_f, prev, "Fa sparse mid_cap={mid_cap} nth={nth}")
                    }
                }

                let mut part_q = vec![f32::NAN; part_len(n_ctx, nkv, group, hd, nl)];
                let mut ml_q = vec![f32::NAN; ml_len(n_ctx, nkv, group, nl)];
                let mut out_q = vec![f32::NAN; nl * nhead * hd];
                let faq = FaQ8 {
                    fast_max_mid_chunks: mid_cap,
                    part: part_q.as_mut_ptr(),
                    ml: ml_q.as_mut_ptr(),
                    out: out_q.as_mut_ptr(),
                    ..fa_q8_probe
                };
                let mut scrs_q: Vec<FaScratch> = (0..nth).map(|_| FaScratch::default()).collect();
                for tid in 0..nth {
                    unsafe { faq.chunks_stats_tree(tid, nth, &mut scrs_q[tid], None, None) };
                }
                for tid in 0..nth {
                    unsafe { faq.merge_tree(tid, nth, &mut scrs_q[tid], None) };
                }
                assert!(out_q.iter().all(|v| v.is_finite()));
                let bits_q: Vec<u32> = out_q.iter().map(|v| v.to_bits()).collect();
                match &ref_q8 {
                    None => ref_q8 = Some(bits_q),
                    Some(prev) => {
                        assert_eq!(&bits_q, prev, "FaQ8 sparse mid_cap={mid_cap} nth={nth}")
                    }
                }
            }
        }
    }

    #[test]
    fn v0514_fattn_q8_pv_i16_sink_tail_pinning_and_strict_parity() {
        let hd = 128usize;
        let rb = kv8::row_bytes(hd);
        let nkv = 2usize;
        let group = 4usize;
        let nhead = nkv * group;
        let ch = 256usize;
        let pos0 = 516usize; // crosses chunk 2 boundary so recency tail spans chunk 1 (256..512) & chunk 2 (512..516)
        let nl = 4usize;
        let last = pos0 + nl - 1;
        let n_ctx = 768usize;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let cpk = nl * group;

        let mut seed = 0x514d_fa77_0001_0514u64;
        let mut next_f32 = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) * (2.0 / 16_777_216.0) - 1.0
        };

        let mut k8 = vec![0u8; nkv * n_ctx * rb];
        let mut v8 = vec![0u8; nkv * n_ctx * rb];
        let mut k_local_buf = vec![vec![0u8; nkv * rb]; nl];
        let mut vraw_buf = vec![vec![0.0f32; nkv * hd]; nl];
        let mut q8 = vec![0u8; nkv * cpk * rb];
        let mut gate = vec![1.0f32; nkv * cpk * hd];
        let mut row = vec![0.0f32; hd];

        // Plant strong attention-sink keys at pos 0..4 (holding ~90% softmax mass) with outlier V
        // magnitude (12x) AND strong recency keys in the last 16 tokens!
        for kvh in 0..nkv {
            for p in 0..=last {
                for (d, x) in row.iter_mut().enumerate() {
                    *x = if p < 4 {
                        if d < 16 {
                            2.6
                        } else {
                            next_f32() * 0.2
                        }
                    } else if p + 16 >= pos0 {
                        if d < 16 {
                            1.2
                        } else {
                            next_f32() * 0.2
                        }
                    } else {
                        next_f32() * 0.35
                    };
                }
                let mut qk = vec![0u8; rb];
                kv8::quant_row(&row, &mut qk);
                if p < pos0 {
                    k8[(kvh * n_ctx + p) * rb..(kvh * n_ctx + p + 1) * rb].copy_from_slice(&qk);
                } else {
                    let i = p - pos0;
                    k_local_buf[i][kvh * rb..(kvh + 1) * rb].copy_from_slice(&qk);
                }

                let v_amp = if p < 4 {
                    12.0
                } else if p + 16 >= pos0 {
                    3.0
                } else {
                    1.0
                };
                for x in &mut row {
                    *x = next_f32() * v_amp;
                }
                if p < pos0 {
                    kv8::quant_row(
                        &row,
                        &mut v8[(kvh * n_ctx + p) * rb..(kvh * n_ctx + p + 1) * rb],
                    );
                } else {
                    let i = p - pos0;
                    vraw_buf[i][kvh * hd..(kvh + 1) * hd].copy_from_slice(&row);
                }
            }
        }
        for c in 0..nkv * cpk {
            for (d, x) in row.iter_mut().enumerate() {
                *x = if d < 16 { 2.2 } else { next_f32() * 0.4 };
            }
            kv8::quant_row(&row, &mut q8[c * rb..(c + 1) * rb]);
            for d in 0..hd {
                gate[c * hd + d] = 0.3 + 0.7 * (next_f32() * 0.5 + 0.5);
            }
        }

        let mut k_local = [std::ptr::null::<u8>(); MAX_LANES];
        let mut vraw = [std::ptr::null::<f32>(); MAX_LANES];
        for i in 0..nl {
            k_local[i] = k_local_buf[i].as_ptr();
            vraw[i] = vraw_buf[i].as_ptr();
        }

        let run_faq8 = |fast_mid: usize,
                        pv_override: Option<PvMode>,
                        tree: Option<&TreeSpec>,
                        nth: usize|
         -> Vec<f32> {
            let mut part = vec![0.0f32; part_len(n_ctx, nkv, group, hd, nl)];
            let mut ml = vec![0.0f32; ml_len(n_ctx, nkv, group, nl)];
            let mut out = vec![f32::NAN; nl * nhead * hd];
            let fa = FaQ8 {
                hd,
                nkv,
                group,
                nl,
                pos0,
                ch,
                scale,
                k: k8.as_ptr(),
                n_ctx,
                k_local,
                v: v8.as_ptr(),
                vraw,
                q8: q8.as_ptr(),
                gate: gate.as_ptr(),
                cpk,
                part: part.as_mut_ptr(),
                ml: ml.as_mut_ptr(),
                out: out.as_mut_ptr(),
                out_ls: nhead * hd,
                fast_max_mid_chunks: fast_mid,
            };
            if pv_override.is_none() && kv8_pv_mode_env_override().is_none() {
                if fast_mid == 0 {
                    assert_eq!(fa.effective_pv_mode(), PvMode::Fast);
                } else {
                    assert_eq!(fa.effective_pv_mode(), PvMode::I16);
                }
            }
            let mut scrs: Vec<FaScratch> = (0..nth).map(|_| FaScratch::default()).collect();
            for (tid, scr) in scrs.iter_mut().enumerate() {
                unsafe {
                    match pv_override {
                        Some(m) => fa.chunks_stats_tree_pv(tid, nth, scr, None, tree, m),
                        None => fa.chunks_stats_tree(tid, nth, scr, None, tree),
                    }
                }
            }
            for (tid, scr) in scrs.iter_mut().enumerate() {
                unsafe { fa.merge_tree(tid, nth, scr, tree) };
            }
            assert!(out.iter().all(|v| v.is_finite()));
            out
        };

        let cos_rel = |a: &[f32], b: &[f32]| -> (f64, f64) {
            let (mut dot, mut na, mut nb, mut e2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b.iter()) {
                let (xf, yf) = (x as f64, y as f64);
                dot += xf * yf;
                na += xf * xf;
                nb += yf * yf;
                e2 += (xf - yf).powi(2);
            }
            (
                dot / (na.sqrt() * nb.sqrt()).max(1e-30),
                (e2 / nb.max(1e-30)).sqrt(),
            )
        };

        // Test both linear decode/verify and branching tree verify!
        let tree = TreeSpec::from_parents(&[-1, 0, 0, 1]).unwrap();
        for (label, tr) in [("linear", None), ("tree", Some(&tree))] {
            let out_strict = run_faq8(0, Some(PvMode::Fast), tr, 1);
            let out_strict_default = run_faq8(0, None, tr, 4);
            if kv8_pv_mode_env_override().is_none() {
                assert_eq!(
                    out_strict.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    out_strict_default
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>(),
                    "{label}: strict default must stay 100% bit-identical to PvMode::Fast"
                );
            }
            for &pv_m in &[PvMode::I16, PvMode::I8] {
                let out_1 = run_faq8(2, Some(pv_m), tr, 1);
                let out_4 = run_faq8(2, Some(pv_m), tr, 4);
                assert_eq!(
                    out_1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    out_4.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "{label} {pv_m:?}: must be thread-count bit-invariant"
                );
                let (cos, rel) = cos_rel(&out_1, &out_strict);
                eprintln!("[fattn FaQ8 {label} {pv_m:?}] cos={cos:.8} rel_L2={rel:.3e}");
                assert!(
                    cos >= 0.99998,
                    "{label} {pv_m:?}: cos={cos:.8} < 0.99998 (rel={rel:.3e})"
                );
            }
        }
    }

    /// Rank #6 Long-Context Proof (16K Needle-in-a-Haystack at non-stride-128 `pos = 4,137`):
    /// - Naive stride-128 landmarks MISS the needle (`cos << 0.5`).
    /// - Quest `4×64` sub-page bounding boxes RECALL the needle with 100% accuracy (`cos >= 0.9999`),
    ///   pinning chunk 0 (`pos < 4` sinks) + last 3 recency chunks, bit-invariant across threads.
    /// - DuoAttention splits Retrieval (`kvh 0`) vs Streaming (`kvh 1`, sink + local 1024 only)
    ///   in `:fast` while `:strict` (`fast_max_mid_chunks = 0`) stays 100% bit-identical even if
    ///   Quest & DuoAttention masks are passed!
    #[test]
    #[expect(clippy::needless_range_loop)]
    fn v0515_quest_4x64_needle_in_haystack_16k_beats_stride128_and_duo_strict_isolation() {
        use crate::engine::long_ctx::{DuoAttentionMask, QuestSubPageIndex};

        let hd = 128usize;
        let rb = kv8::row_bytes(hd);
        let nkv = 2usize;
        let group = 4usize;
        let nhead = nkv * group;
        let ch = 256usize;
        let pos0 = 16_384usize; // 16K context = 64 prefix chunks + chunk 64 local tail -> nch_full = 65
        let nl = 2usize;
        let last = pos0 + nl - 1;
        let n_ctx = 16_640usize;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let cpk = nl * group;
        let needle_pos = 4_137usize; // chunk 16 (4096..4352), offset 41 (NOT on stride-128!)
        let needle_chunk = needle_pos / ch;
        assert_eq!(needle_chunk, 16);
        assert_ne!(needle_pos % 128, 0);

        let mut seed = 0x0515_9e3d_1e16_4137u64;
        let mut next_f32 = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) * (2.0 / 16_777_216.0) - 1.0
        };

        let mut k8 = vec![0u8; nkv * n_ctx * rb];
        let mut v8 = vec![0u8; nkv * n_ctx * rb];
        let mut k_local_buf = vec![vec![0u8; nkv * rb]; nl];
        let mut vraw_buf = vec![vec![0.0f32; nkv * hd]; nl];
        let mut q8 = vec![0u8; nkv * cpk * rb];
        let gate = vec![1.0f32; nkv * cpk * hd];
        let mut row = vec![0.0f32; hd];

        // Query aligned on channels 0..16 (positive) and 16..32 (negative).
        let mut q_vec = vec![0.0f32; hd];
        for d in 0..16 {
            q_vec[d] = 2.0;
        }
        for d in 16..32 {
            q_vec[d] = -2.0;
        }
        for c in 0..nkv * cpk {
            kv8::quant_row(&q_vec, &mut q8[c * rb..(c + 1) * rb]);
        }

        // Populate 16K haystack K & V:
        // - Ordinary haystack tokens: small random keys & mild values.
        // - Stride-128 decoy landmarks in chunks 3, 7, 11: mildly positive keys at p % 128 == 0
        //   so naive stride-128 picks decoy chunks instead of chunk 16!
        // - Single-token needle at pos = 4,137 (chunk 16, offset 41): very strong matching K
        //   (+4.5 on 0..16, -4.5 on 16..32 -> dot ≈ 288 -> scaled logit ≈ 25.5!) and distinct V!
        for kvh in 0..nkv {
            for p in 0..=last {
                let c_idx = p / ch;
                for (d, x) in row.iter_mut().enumerate() {
                    *x = if p == needle_pos {
                        if d < 16 {
                            4.5
                        } else if d < 32 {
                            -4.5
                        } else {
                            0.0
                        }
                    } else if (c_idx == 3 || c_idx == 7 || c_idx == 11) && (p % 128 == 0) {
                        if d < 16 {
                            0.9
                        } else if d < 32 {
                            -0.9
                        } else {
                            next_f32() * 0.1
                        }
                    } else if p < 4 {
                        if d < 16 {
                            0.35
                        } else {
                            next_f32() * 0.1
                        }
                    } else {
                        next_f32() * 0.18
                    };
                }
                let mut qk = vec![0u8; rb];
                kv8::quant_row(&row, &mut qk);
                if p < pos0 {
                    k8[(kvh * n_ctx + p) * rb..(kvh * n_ctx + p + 1) * rb].copy_from_slice(&qk);
                } else {
                    k_local_buf[p - pos0][kvh * rb..(kvh + 1) * rb].copy_from_slice(&qk);
                }

                // Needle carries a strong distinctive payload vector in V; haystack is low-norm noise.
                for (d, x) in row.iter_mut().enumerate() {
                    *x = if p == needle_pos {
                        if d % 2 == 0 {
                            6.0
                        } else {
                            -6.0
                        }
                    } else {
                        next_f32() * 0.25
                    };
                }
                if p < pos0 {
                    kv8::quant_row(
                        &row,
                        &mut v8[(kvh * n_ctx + p) * rb..(kvh * n_ctx + p + 1) * rb],
                    );
                } else {
                    vraw_buf[p - pos0][kvh * hd..(kvh + 1) * hd].copy_from_slice(&row);
                }
            }
        }

        // Build Quest `4×64` sub-page bounding-box index directly from the Q8_0 K cache.
        let mut quest_idx = QuestSubPageIndex::new(nkv, hd, n_ctx);
        unsafe { quest_idx.sync_from_q8_cache(k8.as_ptr(), n_ctx, 0, pos0) };

        let mut k_local = [std::ptr::null::<u8>(); MAX_LANES];
        let mut vraw = [std::ptr::null::<f32>(); MAX_LANES];
        for i in 0..nl {
            k_local[i] = k_local_buf[i].as_ptr();
            vraw[i] = vraw_buf[i].as_ptr();
        }

        let make_fa =
            |fast_mid: usize, part: &mut [f32], ml: &mut [f32], out: &mut [f32]| -> FaQ8 {
                FaQ8 {
                    hd,
                    nkv,
                    group,
                    nl,
                    pos0,
                    ch,
                    scale,
                    k: k8.as_ptr(),
                    n_ctx,
                    k_local,
                    v: v8.as_ptr(),
                    vraw,
                    q8: q8.as_ptr(),
                    gate: gate.as_ptr(),
                    cpk,
                    part: part.as_mut_ptr(),
                    ml: ml.as_mut_ptr(),
                    out: out.as_mut_ptr(),
                    out_ls: nhead * hd,
                    fast_max_mid_chunks: fast_mid,
                }
            };

        // 1. Verify chunk selection directly: naive stride-128 MISSES chunk 16, Quest RECALLS chunk 16!
        let mut part_tmp = vec![0.0f32; part_len(n_ctx, nkv, group, hd, nl)];
        let mut ml_tmp = vec![0.0f32; ml_len(n_ctx, nkv, group, nl)];
        let mut out_tmp = vec![0.0f32; nl * nhead * hd];
        let fa_probe = make_fa(2, &mut part_tmp, &mut ml_tmp, &mut out_tmp);
        let nch_full = fa_probe.nch_tree(None);
        assert_eq!(nch_full, 65);

        let mut scr_stride = FaScratch::default();
        unsafe { fa_probe.select_sparse_chunks(0, nch_full, &mut scr_stride) };
        assert!(
            !scr_stride.sparse_chunks.contains(&needle_chunk),
            "naive stride-128 should miss non-stride-128 needle chunk 16, selected {:?}",
            scr_stride.sparse_chunks
        );

        let mut scr_quest = FaScratch::default();
        unsafe { fa_probe.select_sparse_chunks_quest(0, nch_full, &quest_idx, &mut scr_quest) };
        assert!(
            scr_quest.sparse_chunks.contains(&needle_chunk),
            "Quest 4x64 bounding boxes MUST recall needle chunk 16, selected {:?}",
            scr_quest.sparse_chunks
        );
        // Verify chunk 0 (pos < 4 sinks) + last 3 recency chunks (62, 63, 64) are ALWAYS pinned!
        assert_eq!(scr_quest.sparse_chunks[0], 0);
        assert_eq!(
            &scr_quest.sparse_chunks[scr_quest.sparse_chunks.len() - 3..],
            &[nch_full - 3, nch_full - 2, nch_full - 1]
        );

        let run = |fast_mid: usize,
                   pv_mode: PvMode,
                   quest: Option<&QuestSubPageIndex>,
                   duo: Option<DuoLayerMask<'_>>,
                   nth: usize|
         -> Vec<f32> {
            let mut part = vec![0.0f32; part_len(n_ctx, nkv, group, hd, nl)];
            let mut ml = vec![0.0f32; ml_len(n_ctx, nkv, group, nl)];
            let mut out = vec![f32::NAN; nl * nhead * hd];
            let fa = make_fa(fast_mid, &mut part, &mut ml, &mut out);
            let mut scrs: Vec<FaScratch> = (0..nth).map(|_| FaScratch::default()).collect();
            for (tid, scr) in scrs.iter_mut().enumerate() {
                unsafe {
                    fa.chunks_stats_tree_long_ctx(tid, nth, scr, None, None, pv_mode, quest, duo);
                }
            }
            for (tid, scr) in scrs.iter_mut().enumerate() {
                unsafe { fa.merge_tree_long_ctx(tid, nth, scr, None, duo) };
            }
            assert!(out.iter().all(|v| v.is_finite()));
            out
        };

        let cos_sim = |a: &[f32], b: &[f32]| -> f64 {
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b.iter()) {
                let (xf, yf) = (x as f64, y as f64);
                dot += xf * yf;
                na += xf * xf;
                nb += yf * yf;
            }
            dot / (na.sqrt() * nb.sqrt()).max(1e-30)
        };

        // 2. `:strict` full reference vs `:strict` with Quest & DuoAttention passed: 100% bit-exact!
        let duo_mask = DuoAttentionMask::from_vec(1, nkv, vec![true, false], 16, 1024).unwrap();
        let duo_layer = duo_mask.layer_mask(0);

        let out_strict = run(0, PvMode::Fast, None, None, 1);
        let out_strict_with_long_ctx = run(0, PvMode::Fast, Some(&quest_idx), Some(duo_layer), 4);
        assert_eq!(
            out_strict.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            out_strict_with_long_ctx
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            ":strict MUST remain 100% bit-identical even when Quest & DuoAttention masks are attached"
        );

        // 3. `:fast` Naive Stride-128 vs `:fast` Quest 4×64 Sub-Page Bounding Boxes!
        let out_stride = run(2, PvMode::Fast, None, None, 4);
        let out_quest_1 = run(2, PvMode::Fast, Some(&quest_idx), None, 1);
        let out_quest_4 = run(2, PvMode::Fast, Some(&quest_idx), None, 4);
        assert_eq!(
            out_quest_1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            out_quest_4.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "Quest 4x64 FaQ8 must be bit-identical across thread counts"
        );
        let cos_stride = cos_sim(&out_stride, &out_strict);
        let cos_quest = cos_sim(&out_quest_4, &out_strict);
        eprintln!(
            "[16K NIAH pos={needle_pos}] stride-128 cos={cos_stride:.6} (chunks={:?}) vs Quest 4x64 cos={cos_quest:.8} (chunks={:?})",
            scr_stride.sparse_chunks, scr_quest.sparse_chunks
        );
        assert!(
            cos_stride < 0.5,
            "expected naive stride-128 to miss needle (cos < 0.5), got {cos_stride:.6}"
        );
        assert!(
            cos_quest >= 0.9999,
            "Quest 4x64 must recall needle with cos >= 0.9999, got {cos_quest:.8}"
        );

        // 4. `:fast` DuoAttention split: kvh 0 (Retrieval) recalls needle with cos >= 0.9999,
        //    kvh 1 (Streaming) attends ONLY to sink (chunk 0) + local (last 4 chunks = 1024 tok),
        //    and is 100% bit-invariant across thread counts!
        let out_duo_1 = run(2, PvMode::Fast, Some(&quest_idx), Some(duo_layer), 1);
        let out_duo_4 = run(2, PvMode::Fast, Some(&quest_idx), Some(duo_layer), 4);
        assert_eq!(
            out_duo_1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            out_duo_4.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "DuoAttention FaQ8 must be bit-identical across thread counts"
        );
        // Extract lane 0, kvh 0 (heads 0..4 = Retrieval) vs kvh 1 (heads 4..8 = Streaming).
        let ret_duo = &out_duo_4[0..group * hd];
        let ret_strict = &out_strict[0..group * hd];
        let cos_ret = cos_sim(ret_duo, ret_strict);
        assert!(
            cos_ret >= 0.9999,
            "DuoAttention Retrieval head (kvh 0) must recall needle with cos >= 0.9999, got {cos_ret:.8}"
        );
        let stream_duo = &out_duo_4[group * hd..2 * group * hd];
        let stream_strict = &out_strict[group * hd..2 * group * hd];
        let cos_stream = cos_sim(stream_duo, stream_strict);
        assert!(
            cos_stream < 0.5,
            "DuoAttention Streaming head (kvh 1) must skip mid-context needle (sink+local only), got cos={cos_stream:.6}"
        );
    }
}
