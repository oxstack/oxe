//! Rank #6 Long-Context Low-RAM Foundation (`v0.5.15`):
//! - [`QuestSubPageIndex`]: `OXEBLK02` `8 × 32`-token sub-page per-channel `(k_min, k_max)`
//!   bounding boxes per `256`-token KV block, quantized in compact outward-rounded `i8`
//!   (`~3%` of KV8 RAM for `8×32` sub-pages, `~0.4%` for `1×256` blocks) and scored with
//!   ARM64 NEON `SDOT` (`vdotq_s32`) in `< 0.15 ms` for `128K–1M` context.
//! - [`DuoAttentionMask`] & [`DuoHeadProfiler`]: per-`(layer, kv_head)` Retrieval vs Streaming
//!   head split (`sink 16 + local 1024` O(1) ring for Streaming heads; full Quest top-K recall
//!   for Retrieval heads), strictly gated to `:fast` / `:turbo` (`:strict` ALWAYS stays 100%
//!   lossless full retrieval across all heads).

use super::kv8;

/// Tokens per content-addressed `OXEBLK02` block (matches `state_store::BLOCK`).
pub const QUEST_BLOCK_TOKENS: usize = 256;
/// Tokens per Quest/ArkVale sub-page bounding box (`8 × 32` sub-pages per 256-token block).
pub const QUEST_SUBPAGE_TOKENS: usize = 32;
pub(super) const DRAFT_CHUNK: usize = 64;
const DRAFT_SINK: usize = 128 / DRAFT_CHUNK;
const DRAFT_TOP: usize = 32;
const DRAFT_TAIL: usize = 512 / DRAFT_CHUNK + 1;
pub(super) const DRAFT_RECENT_START: usize = DRAFT_SINK + DRAFT_TOP;
pub(super) const DRAFT_PAGES: usize = DRAFT_RECENT_START + DRAFT_TAIL;
/// Number of sub-pages per 256-token block (`256 / 32 = 8`).
pub const QUEST_SUBPAGES_PER_BLOCK: usize = QUEST_BLOCK_TOKENS / QUEST_SUBPAGE_TOKENS;

/// Header magic and format version for `OXEBLK02` sub-page bounding-box headers.
pub const OXEBLK02_MAGIC: &[u8; 8] = b"OXEBLK02";
pub const OXEBLK02_VERSION: u32 = 3;

/// Default DuoAttention streaming-head attention sink tokens (`pos < 16`).
pub const DUO_DEFAULT_SINK_TOKENS: usize = 16;
/// Default DuoAttention streaming-head local sliding window tokens (`last 1024`).
pub const DUO_DEFAULT_LOCAL_TOKENS: usize = 1024;

/// Pre-split positive/negative `i8` query vector for branchless Quest upper-bound scoring:
///
/// For any channel `d` with `k_min[d] <= k_max[d]`:
/// `max(q[d] * k_min[d], q[d] * k_max[d]) = max(q[d], 0) * k_max[d] + min(q[d], 0) * k_min[d]`.
///
/// Splitting `q` once into `(q_pos_i8, q_neg_i8)` reduces every sub-page upper bound to two
/// pure INT8 dot products (`vdotq_s32` / `SDOT` on ARM64 Oryon).
#[derive(Clone, Debug)]
pub struct PreparedQuestQuery {
    pub q_pos_i8: Vec<i8>,
    pub q_neg_i8: Vec<i8>,
    pub q_scale: f32,
}

impl PreparedQuestQuery {
    /// Prepare a query vector `q` (`len == hd`) for fast Quest upper-bound scoring.
    pub fn from_f32(q: &[f32]) -> Self {
        let mut amax = 0.0f32;
        for &v in q {
            let a = v.abs();
            if a.is_finite() && a > amax {
                amax = a;
            }
        }
        let hd = q.len();
        let mut q_pos_i8 = vec![0i8; hd];
        let mut q_neg_i8 = vec![0i8; hd];
        if amax == 0.0 {
            return Self {
                q_pos_i8,
                q_neg_i8,
                q_scale: 0.0,
            };
        }
        let inv = 127.0 / amax;
        for d in 0..hd {
            let v = q[d];
            if v > 0.0 {
                q_pos_i8[d] = (v * inv).round().clamp(0.0, 127.0) as i8;
            } else if v < 0.0 {
                q_neg_i8[d] = (v * inv).round().clamp(-127.0, 0.0) as i8;
            }
        }
        Self {
            q_pos_i8,
            q_neg_i8,
            q_scale: amax / 127.0,
        }
    }

    /// Prepare directly from a `Q8_0` quantized query row (`len == kv8::row_bytes(hd)`).
    pub fn from_q8(q8_row: &[u8], hd: usize, scratch: &mut Vec<f32>) -> Self {
        if scratch.len() < hd {
            scratch.resize(hd, 0.0);
        }
        kv8::deq_f32(q8_row, hd, &mut scratch[..hd]);
        Self::from_f32(&scratch[..hd])
    }
}

/// Scalar fallback for `sum_d (q_pos[d] * k_max[d] + q_neg[d] * k_min[d])`.
#[inline]
pub(crate) fn quest_box_dot_i8_scalar(
    q_pos: &[i8],
    q_neg: &[i8],
    k_max: &[i8],
    k_min: &[i8],
) -> i32 {
    let hd = q_pos.len();
    let mut sum = 0i32;
    for d in 0..hd {
        sum += (q_pos[d] as i32) * (k_max[d] as i32) + (q_neg[d] as i32) * (k_min[d] as i32);
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn quest_box_dot_i8_dotprod(
    q_pos: *const i8,
    q_neg: *const i8,
    k_max: *const i8,
    k_min: *const i8,
    hd: usize,
) -> i32 {
    use core::arch::aarch64::*;
    let mut acc0 = vdupq_n_s32(0);
    let mut acc1 = vdupq_n_s32(0);
    let mut acc2 = vdupq_n_s32(0);
    let mut acc3 = vdupq_n_s32(0);
    let mut d = 0usize;
    while d + 32 <= hd {
        let qp0 = vld1q_s8(q_pos.add(d));
        let qn0 = vld1q_s8(q_neg.add(d));
        let kmx0 = vld1q_s8(k_max.add(d));
        let kmn0 = vld1q_s8(k_min.add(d));
        acc0 = vdotq_s32(acc0, qp0, kmx0);
        acc1 = vdotq_s32(acc1, qn0, kmn0);

        let qp1 = vld1q_s8(q_pos.add(d + 16));
        let qn1 = vld1q_s8(q_neg.add(d + 16));
        let kmx1 = vld1q_s8(k_max.add(d + 16));
        let kmn1 = vld1q_s8(k_min.add(d + 16));
        acc2 = vdotq_s32(acc2, qp1, kmx1);
        acc3 = vdotq_s32(acc3, qn1, kmn1);
        d += 32;
    }
    while d + 16 <= hd {
        let qp0 = vld1q_s8(q_pos.add(d));
        let qn0 = vld1q_s8(q_neg.add(d));
        let kmx0 = vld1q_s8(k_max.add(d));
        let kmn0 = vld1q_s8(k_min.add(d));
        acc0 = vdotq_s32(acc0, qp0, kmx0);
        acc1 = vdotq_s32(acc1, qn0, kmn0);
        d += 16;
    }
    let acc = vaddq_s32(vaddq_s32(acc0, acc1), vaddq_s32(acc2, acc3));
    let mut sum = vaddvq_s32(acc);
    while d < hd {
        sum += (*q_pos.add(d) as i32) * (*k_max.add(d) as i32)
            + (*q_neg.add(d) as i32) * (*k_min.add(d) as i32);
        d += 1;
    }
    sum
}

/// Fast Quest upper-bound dot product over outward-rounded `i8` bounding box vectors.
/// Uses ARM64 NEON `SDOT` (`vdotq_s32`) when available, with exact scalar fallback.
#[inline]
fn quest_box_dot_i8(q_pos: &[i8], q_neg: &[i8], k_max: &[i8], k_min: &[i8]) -> i32 {
    let hd = q_pos.len();
    debug_assert_eq!(q_neg.len(), hd);
    debug_assert_eq!(k_max.len(), hd);
    debug_assert_eq!(k_min.len(), hd);
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: slices have equal length `hd` and `dotprod` is verified present.
            return unsafe {
                quest_box_dot_i8_dotprod(
                    q_pos.as_ptr(),
                    q_neg.as_ptr(),
                    k_max.as_ptr(),
                    k_min.as_ptr(),
                    hd,
                )
            };
        }
    }
    quest_box_dot_i8_scalar(q_pos, q_neg, k_max, k_min)
}

/// Outward-quantize exact `f32` channel `(min, max)` vectors into `(scale, min_i8, max_i8)`
/// guaranteeing `min_i8[d] * scale <= min_f32[d] <= max_f32[d] <= max_i8[d] * scale` for all `d`.
#[inline]
fn quantize_box_outward(
    min_f32: &[f32],
    max_f32: &[f32],
    min_i8: &mut [i8],
    max_i8: &mut [i8],
) -> f32 {
    let hd = min_f32.len();
    let mut amax = 0.0f32;
    for d in 0..hd {
        let a = min_f32[d].abs().max(max_f32[d].abs());
        if a.is_finite() && a > amax {
            amax = a;
        }
    }
    if amax == 0.0 {
        min_i8.fill(0);
        max_i8.fill(0);
        return 0.0;
    }
    // Slight upward nudge (1 + 1e-6) guards against IEEE-754 rounding shrinking the box.
    let scale = (amax / 127.0) * (1.0 + 1e-6);
    let inv = 1.0 / scale;
    for d in 0..hd {
        min_i8[d] = (min_f32[d] * inv).floor().clamp(-127.0, 127.0) as i8;
        max_i8[d] = (max_f32[d] * inv).ceil().clamp(-127.0, 127.0) as i8;
    }
    scale
}

/// Per-layer Quest/ArkVale `8 × 32`-token sub-page bounding-box index (`OXEBLK02` layout).
///
/// For each KV head `kvh` and each `32`-token sub-page `sp = pos / 32`, stores outward-rounded
/// symmetric `i8` channel bounds `(k_min[d], k_max[d])` plus one `f32` scale (`2 * hd + 4` B
/// per 32 tokens = `~8.125 B/tok` per KV head at `hd = 128`, only `~3%` of KV8 RAM).
#[derive(Clone, Debug)]
pub struct QuestSubPageIndex {
    page_tokens: usize,
    nkv: usize,
    hd: usize,
    max_subpages: usize,
    /// Layout: `[(kvh * max_subpages + sp) * hd .. +hd]`
    k_min: Vec<i8>,
    k_max: Vec<i8>,
    /// Layout: `[kvh * max_subpages + sp]`
    scales: Vec<f32>,
    /// Number of tokens folded into each sub-page (`0..=32`).
    counts: Vec<u16>,
    /// Exact `f32` staging for the currently open sub-page of each KV head (zero incremental drift).
    open_sp: Vec<usize>,
    open_min: Vec<f32>,
    open_max: Vec<f32>,
}

impl QuestSubPageIndex {
    /// Allocate a sub-page index for one attention layer (`nkv` KV heads, head dim `hd`, up to
    /// `n_ctx` context positions).
    pub fn new(nkv: usize, hd: usize, n_ctx: usize) -> Self {
        Self::with_page(nkv, hd, n_ctx, QUEST_SUBPAGE_TOKENS)
    }
    fn with_page(nkv: usize, hd: usize, n_ctx: usize, page_tokens: usize) -> Self {
        let max_subpages = n_ctx.div_ceil(page_tokens).max(1);
        let total_boxes = nkv * max_subpages;
        Self {
            nkv,
            hd,
            max_subpages,
            page_tokens,
            k_min: vec![0i8; total_boxes * hd],
            k_max: vec![0i8; total_boxes * hd],
            scales: vec![0.0f32; total_boxes],
            counts: vec![0u16; total_boxes],
            open_sp: vec![usize::MAX; nkv],
            open_min: vec![f32::INFINITY; nkv * hd],
            open_max: vec![f32::NEG_INFINITY; nkv * hd],
        }
    }

    #[inline]
    pub fn nkv(&self) -> usize {
        self.nkv
    }

    #[inline]
    pub fn hd(&self) -> usize {
        self.hd
    }

    #[inline]
    pub fn max_subpages(&self) -> usize {
        self.max_subpages
    }

    /// Compact quantized bounding-box RAM footprint in bytes (`k_min + k_max + scales`).
    pub fn box_bytes(&self) -> usize {
        self.k_min.len() + self.k_max.len() + self.scales.len() * std::mem::size_of::<f32>()
    }

    /// Number of tokens currently folded into `(kvh, sp)`.
    #[inline]
    pub fn subpage_count(&self, kvh: usize, sp: usize) -> usize {
        self.counts[kvh * self.max_subpages + sp] as usize
    }

    /// Reset all sub-pages to empty.
    pub fn reset(&mut self) {
        self.k_min.fill(0);
        self.k_max.fill(0);
        self.scales.fill(0.0);
        self.counts.fill(0);
        self.open_sp.fill(usize::MAX);
        self.open_min.fill(f32::INFINITY);
        self.open_max.fill(f32::NEG_INFINITY);
    }

    /// Truncate all sub-pages covering positions `>= pos` (called on rewind / KV truncation).
    /// Returns the clean sub-page-aligned position `<= pos` (`(pos / 32) * 32`) from which any
    /// partial tail `[aligned..pos)` must be re-folded if `pos % 32 != 0`.
    pub fn truncate_to(&mut self, pos: usize) -> usize {
        let keep_sp = pos / self.page_tokens;
        let aligned = keep_sp * self.page_tokens;
        for kvh in 0..self.nkv {
            let base = kvh * self.max_subpages;
            for sp in keep_sp..self.max_subpages {
                let idx = base + sp;
                if self.counts[idx] != 0 {
                    self.counts[idx] = 0;
                    self.scales[idx] = 0.0;
                    let off = idx * self.hd;
                    self.k_min[off..off + self.hd].fill(0);
                    self.k_max[off..off + self.hd].fill(0);
                }
            }
            if self.open_sp[kvh] >= keep_sp {
                self.open_sp[kvh] = usize::MAX;
                let off = kvh * self.hd;
                self.open_min[off..off + self.hd].fill(f32::INFINITY);
                self.open_max[off..off + self.hd].fill(f32::NEG_INFINITY);
            }
        }
        aligned
    }

    /// Incrementally fold one K row (`f32`, length `hd`) at `(kvh, pos)` into its `32`-token
    /// sub-page bounding box and keep the outward-rounded `i8` box immediately up-to-date.
    pub fn update_row_f32(&mut self, kvh: usize, pos: usize, k_row: &[f32]) {
        debug_assert!(kvh < self.nkv);
        debug_assert_eq!(k_row.len(), self.hd);
        let sp = pos / self.page_tokens;
        if sp >= self.max_subpages {
            return;
        }
        let hd = self.hd;
        let box_idx = kvh * self.max_subpages + sp;
        let box_off = box_idx * hd;
        let open_off = kvh * hd;

        if self.open_sp[kvh] != sp {
            if self.counts[box_idx] == 0 {
                // Fresh sub-page: initialize exact f32 staging directly from `k_row`.
                self.open_min[open_off..open_off + hd].copy_from_slice(k_row);
                self.open_max[open_off..open_off + hd].copy_from_slice(k_row);
            } else {
                // Re-opening a previously sealed sub-page: expand from its outward-rounded box.
                let sc = self.scales[box_idx];
                for d in 0..hd {
                    let mn = (self.k_min[box_off + d] as f32) * sc;
                    let mx = (self.k_max[box_off + d] as f32) * sc;
                    self.open_min[open_off + d] = mn.min(k_row[d]);
                    self.open_max[open_off + d] = mx.max(k_row[d]);
                }
            }
            self.open_sp[kvh] = sp;
        } else if self.counts[box_idx] == 0 {
            self.open_min[open_off..open_off + hd].copy_from_slice(k_row);
            self.open_max[open_off..open_off + hd].copy_from_slice(k_row);
        } else {
            for d in 0..hd {
                let v = k_row[d];
                if v < self.open_min[open_off + d] {
                    self.open_min[open_off + d] = v;
                }
                if v > self.open_max[open_off + d] {
                    self.open_max[open_off + d] = v;
                }
            }
        }

        self.counts[box_idx] =
            (self.counts[box_idx].saturating_add(1)).min(self.page_tokens as u16);
        self.scales[box_idx] = quantize_box_outward(
            &self.open_min[open_off..open_off + hd],
            &self.open_max[open_off..open_off + hd],
            &mut self.k_min[box_off..box_off + hd],
            &mut self.k_max[box_off..box_off + hd],
        );
    }

    /// Incrementally fold one `Q8_0` K row at `(kvh, pos)` using `deq_buf` (`len >= hd`).
    pub fn update_row_q8(&mut self, kvh: usize, pos: usize, q8_row: &[u8], deq_buf: &mut [f32]) {
        kv8::deq_f32(q8_row, self.hd, &mut deq_buf[..self.hd]);
        self.update_row_f32(kvh, pos, &deq_buf[..self.hd]);
    }

    /// Bulk/incremental sync of positions `[from_pos, to_pos)` directly from a layer's `Q8_0`
    /// K cache (`k_base` layout: `(kvh * n_ctx + p) * kv8::row_bytes(hd)`).
    ///
    /// # Safety
    /// `k_base` must be valid and read-only for all `(kvh, p)` with `kvh < self.nkv`,
    /// `p < to_pos <= n_ctx`.
    pub unsafe fn sync_from_q8_cache(
        &mut self,
        k_base: *const u8,
        n_ctx: usize,
        from_pos: usize,
        to_pos: usize,
    ) {
        if from_pos >= to_pos {
            return;
        }
        let hd = self.hd;
        let rb = kv8::row_bytes(hd);
        let mut deq = vec![0.0f32; hd];
        for kvh in 0..self.nkv {
            for p in from_pos..to_pos {
                let row = std::slice::from_raw_parts(k_base.add((kvh * n_ctx + p) * rb), rb);
                self.update_row_q8(kvh, p, row, &mut deq);
            }
        }
    }

    /// Exact Quest upper-bound score for one `(kvh, sp)` sub-page against a prepared query:
    /// `sum_d max(q[d] * k_min[d], q[d] * k_max[d])`.
    #[inline]
    pub fn score_subpage(&self, kvh: usize, sp: usize, pq: &PreparedQuestQuery) -> f32 {
        let box_idx = kvh * self.max_subpages + sp;
        let scale = self.scales[box_idx];
        if self.counts[box_idx] == 0 || scale == 0.0 || pq.q_scale == 0.0 {
            return 0.0;
        }
        let off = box_idx * self.hd;
        let dot = quest_box_dot_i8(
            &pq.q_pos_i8,
            &pq.q_neg_i8,
            &self.k_max[off..off + self.hd],
            &self.k_min[off..off + self.hd],
        );
        (dot as f32) * (pq.q_scale * scale)
    }

    /// Maximum Quest upper-bound score across all `32`-token sub-pages overlapping
    /// `[chunk_start, chunk_end)` and all query heads in `queries`.
    #[inline]
    pub fn score_chunk_max(
        &self,
        kvh: usize,
        chunk_start: usize,
        chunk_end: usize,
        queries: &[PreparedQuestQuery],
    ) -> f32 {
        if chunk_start >= chunk_end || queries.is_empty() {
            return f32::NEG_INFINITY;
        }
        let sp0 = chunk_start / self.page_tokens;
        let sp1 = chunk_end.div_ceil(self.page_tokens).min(self.max_subpages);
        let mut best = f32::NEG_INFINITY;
        for sp in sp0..sp1 {
            if self.counts[kvh * self.max_subpages + sp] == 0 {
                continue;
            }
            for pq in queries {
                let sc = self.score_subpage(kvh, sp, pq);
                if sc > best {
                    best = sc;
                }
            }
        }
        best
    }

    /// Populate `out` with sorted `[0, top_mid..., nch_full-3, nch_full-2, nch_full-1]` chunk
    /// indices for `kvh` using Quest `8×32` sub-page bounding-box upper-bound recall.
    ///
    /// Always pins chunk `0` (`pos < 4` attention sinks) and the last 3 recency chunks!
    #[expect(clippy::too_many_arguments)]
    pub fn select_top_mid_chunks(
        &self,
        kvh: usize,
        ch: usize,
        pos0: usize,
        nch_full: usize,
        k_top: usize,
        queries: &[PreparedQuestQuery],
        out: &mut Vec<usize>,
    ) {
        debug_assert!(nch_full >= 4);
        self.select_pages(
            kvh,
            ch,
            pos0,
            1..nch_full - 3,
            nch_full,
            k_top,
            queries,
            out,
        );
    }

    /// Two sink pages, 32 ranked pages and eight cached pages plus the open page.
    pub(super) fn draft_pages(
        &self,
        kvh: usize,
        pos: usize,
        queries: &[PreparedQuestQuery],
        out: &mut Vec<usize>,
    ) {
        let full = pos / DRAFT_CHUNK + 1;
        self.select_pages(
            kvh,
            DRAFT_CHUNK,
            pos,
            DRAFT_SINK..full - DRAFT_TAIL,
            full,
            DRAFT_TOP,
            queries,
            out,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn select_pages(
        &self,
        kvh: usize,
        ch: usize,
        pos0: usize,
        mid: std::ops::Range<usize>,
        nch_full: usize,
        k_top: usize,
        queries: &[PreparedQuestQuery],
        out: &mut Vec<usize>,
    ) {
        let mut best: [(f32, usize); 32] = [(f32::NEG_INFINITY, usize::MAX); 32];
        let k_cap = k_top.min(best.len()).min(mid.len());

        for c in mid.clone() {
            let s0 = c * ch;
            let e = (s0 + ch).min(pos0);
            let score = self.score_chunk_max(kvh, s0, e, queries);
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

        out.clear();
        out.extend(0..mid.start);
        for &(_, c) in best.iter().take(k_cap) {
            if c != usize::MAX {
                out.push(c);
            }
        }
        out[mid.start..].sort_unstable();
        out.extend(mid.end..nch_full);
    }

    /// Serialize the `8 × 32` sub-page bounding boxes of `256`-token block `block_idx` into the
    /// compact `OXEBLK02` header format (`magic + version + nkv + hd + 8*(scale, count, min, max)`).
    pub fn encode_oxeblk02_header(&self, block_idx: usize, out: &mut Vec<u8>) {
        let sp_base = block_idx * QUEST_SUBPAGES_PER_BLOCK;
        out.extend_from_slice(OXEBLK02_MAGIC);
        out.extend_from_slice(&OXEBLK02_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.nkv as u32).to_le_bytes());
        out.extend_from_slice(&(self.hd as u32).to_le_bytes());
        for kvh in 0..self.nkv {
            for sub in 0..QUEST_SUBPAGES_PER_BLOCK {
                let sp = sp_base + sub;
                let idx = kvh * self.max_subpages + sp;
                out.extend_from_slice(&self.scales[idx].to_le_bytes());
                out.extend_from_slice(&self.counts[idx].to_le_bytes());
                let off = idx * self.hd;
                for &v in &self.k_min[off..off + self.hd] {
                    out.push(v as u8);
                }
                for &v in &self.k_max[off..off + self.hd] {
                    out.push(v as u8);
                }
            }
        }
    }

    /// Decode an `OXEBLK02` `8 × 32` sub-page bounding-box header into `block_idx`.
    /// Returns the number of bytes consumed.
    pub fn decode_oxeblk02_header(
        &mut self,
        block_idx: usize,
        data: &[u8],
    ) -> Result<usize, String> {
        let sp_base = block_idx
            .checked_mul(QUEST_SUBPAGES_PER_BLOCK)
            .ok_or("block index overflow")?;
        if sp_base.saturating_add(QUEST_SUBPAGES_PER_BLOCK) > self.max_subpages {
            return Err("OXEBLK02 block_idx exceeds index capacity".into());
        }
        let per_box = 4 + 2 + 2 * self.hd;
        let expected = 8 + 4 + 4 + 4 + self.nkv * QUEST_SUBPAGES_PER_BLOCK * per_box;
        if data.len() < expected {
            return Err(format!(
                "OXEBLK02 header too short: {} < {expected}",
                data.len()
            ));
        }
        if &data[0..8] != OXEBLK02_MAGIC {
            return Err("OXEBLK02 bad magic".into());
        }
        let ver = u32::from_le_bytes(data[8..12].try_into().unwrap());
        let nkv = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
        let hd = u32::from_le_bytes(data[16..20].try_into().unwrap()) as usize;
        if ver != OXEBLK02_VERSION || nkv != self.nkv || hd != self.hd {
            return Err(format!(
                "OXEBLK02 shape mismatch: ver={ver} nkv={nkv} hd={hd} (expected v{OXEBLK02_VERSION} nkv={} hd={})",
                self.nkv, self.hd
            ));
        }
        let mut off = 20usize;
        for kvh in 0..self.nkv {
            for sub in 0..QUEST_SUBPAGES_PER_BLOCK {
                let sp = sp_base + sub;
                let idx = kvh * self.max_subpages + sp;
                self.scales[idx] = f32::from_le_bytes(data[off..off + 4].try_into().unwrap());
                off += 4;
                self.counts[idx] = u16::from_le_bytes(data[off..off + 2].try_into().unwrap());
                off += 2;
                let boff = idx * self.hd;
                for d in 0..self.hd {
                    self.k_min[boff + d] = data[off + d] as i8;
                }
                off += self.hd;
                for d in 0..self.hd {
                    self.k_max[boff + d] = data[off + d] as i8;
                }
                off += self.hd;
            }
            if self.open_sp[kvh] >= sp_base
                && self.open_sp[kvh] < sp_base + QUEST_SUBPAGES_PER_BLOCK
            {
                self.open_sp[kvh] = usize::MAX;
            }
        }
        Ok(off)
    }
}

/// Multi-layer `QuestSubPageIndex` container owned by `model::Engine`, lazily allocated ONLY when
/// `:fast` / `:turbo` sparse attention activates (`0 B` overhead in `:strict` mode).
#[derive(Debug)]
pub struct QuestEngineIndex {
    layers: Vec<QuestSubPageIndex>,
    synced_pos: usize,
}

impl QuestEngineIndex {
    // Preserve the independent strict F16 proposal schedule and RAM budget.
    pub(super) fn draft(n_att: usize, nkv: usize, hd: usize, n_ctx: usize) -> Self {
        Self {
            layers: (0..n_att)
                .map(|_| QuestSubPageIndex::with_page(nkv, hd, n_ctx, DRAFT_CHUNK))
                .collect(),
            synced_pos: 0,
        }
    }

    pub fn new(n_att: usize, nkv: usize, hd: usize, n_ctx: usize) -> Self {
        Self {
            layers: (0..n_att)
                .map(|_| QuestSubPageIndex::new(nkv, hd, n_ctx))
                .collect(),
            synced_pos: 0,
        }
    }

    #[inline]
    pub fn layer(&self, ai: usize) -> &QuestSubPageIndex {
        &self.layers[ai]
    }

    #[inline]
    pub fn synced_pos(&self) -> usize {
        self.synced_pos
    }

    /// Synchronize all attention layers against `kcache8` up to `pos`, preserving the indexed
    /// prefix strictly before `dirty_from` (`usize::MAX` when no prior rows were mutated, `pos0`
    /// after `commit_tree`/`compact_loop1_survivors`/`rewind`, `a` after `read_kv_rows(a..b)`,
    /// and `0` after `reset`/`read_state`). Returns the number of KV rows scanned per layer.
    ///
    /// # Safety
    /// `layer_k_ptr(ai)` must return a valid read-only pointer to attention layer `ai`'s Q8_0 K
    /// cache for positions `< pos <= n_ctx`.
    pub unsafe fn sync_all_q8(
        &mut self,
        pos: usize,
        dirty_from: usize,
        n_ctx: usize,
        layer_k_ptr: impl Fn(usize) -> *const u8,
    ) -> usize {
        if dirty_from >= self.synced_pos && self.synced_pos == pos {
            return 0;
        }
        let retain_to = self.synced_pos.min(pos).min(dirty_from);
        let from_pos = if retain_to == 0 && self.synced_pos > 0 {
            for layer in &mut self.layers {
                layer.reset();
            }
            0
        } else if retain_to < self.synced_pos {
            let mut aligned = retain_to;
            for layer in &mut self.layers {
                aligned = layer.truncate_to(retain_to);
            }
            aligned
        } else {
            self.synced_pos
        };
        let scanned = pos.saturating_sub(from_pos);
        if from_pos < pos {
            for (ai, layer) in self.layers.iter_mut().enumerate() {
                layer.sync_from_q8_cache(layer_k_ptr(ai), n_ctx, from_pos, pos);
            }
        }
        self.synced_pos = pos;
        scanned
    }

    /// Seal complete F16 pages only. The unsealed tail is always attended.
    pub(super) fn sync_f16(
        &mut self,
        pos: usize,
        dirty: usize,
        keys: impl Fn(usize, usize, usize, &mut [f32], &mut [f32]),
    ) {
        let end = pos / DRAFT_CHUNK * DRAFT_CHUNK;
        let from = end.min(self.synced_pos).min(dirty) / DRAFT_CHUNK * DRAFT_CHUNK;
        if from == end && end == self.synced_pos {
            return;
        }
        for (ai, layer) in self.layers.iter_mut().enumerate() {
            if from < self.synced_pos {
                layer.truncate_to(from);
            }
            let mut lo = vec![0.; layer.hd];
            let mut hi = lo.clone();
            for h in 0..layer.nkv {
                for p in (from..end).step_by(DRAFT_CHUNK) {
                    lo.fill(f32::INFINITY);
                    hi.fill(f32::NEG_INFINITY);
                    keys(ai, h, p, &mut lo, &mut hi);
                    let b = h * layer.max_subpages + p / DRAFT_CHUNK;
                    let r = b * layer.hd..(b + 1) * layer.hd;
                    layer.scales[b] = quantize_box_outward(
                        &lo,
                        &hi,
                        &mut layer.k_min[r.clone()],
                        &mut layer.k_max[r],
                    );
                    layer.counts[b] = DRAFT_CHUNK as u16;
                }
            }
        }
        self.synced_pos = end;
    }

    pub fn total_box_bytes(&self) -> usize {
        self.layers.iter().map(QuestSubPageIndex::box_bytes).sum()
    }
}

/// Borrowed per-layer view of a [`DuoAttentionMask`], passed into `FaQ8` in `:fast` / `:turbo`.
#[derive(Clone, Copy, Debug)]
pub struct DuoLayerMask<'a> {
    pub retrieval: &'a [bool],
    pub sink_tokens: usize,
    pub local_tokens: usize,
}

impl<'a> DuoLayerMask<'a> {
    /// True iff KV head `kvh` is a Retrieval Head (full Quest/KV access).
    #[inline]
    pub fn is_retrieval(&self, kvh: usize) -> bool {
        self.retrieval.get(kvh).copied().unwrap_or(true)
    }

    /// True iff KV head `kvh` is a Streaming Head (`O(1)` sink + local ring only).
    #[inline]
    pub fn is_streaming(&self, kvh: usize) -> bool {
        !self.is_retrieval(kvh)
    }

    /// Number of chunks a Streaming Head attends to (`0..sink_ch` sink chunks + trailing local
    /// window covering `[pos0.saturating_sub(local_tokens)..]` and at least the last 3 chunks,
    /// deduplicated when they overlap).
    #[inline]
    pub fn streaming_nch(&self, ch: usize, pos0: usize, nch_full: usize) -> usize {
        if nch_full == 0 {
            return 0;
        }
        let ch = ch.max(1);
        let sink_ch = self.sink_tokens.div_ceil(ch).max(1).min(nch_full);
        let local_start =
            (pos0.saturating_sub(self.local_tokens) / ch).min(nch_full.saturating_sub(3));
        let start = local_start.max(sink_ch).min(nch_full);
        sink_ch + (nch_full - start)
    }

    /// Populate `out` with the sorted, deduplicated chunk indices for a Streaming Head covering
    /// both `[0..sink_tokens)` and `[pos0.saturating_sub(local_tokens)..]` (accounting for any
    /// partial tail chunk at `pos0`).
    pub fn fill_streaming_chunks(
        &self,
        ch: usize,
        pos0: usize,
        nch_full: usize,
        out: &mut Vec<usize>,
    ) {
        out.clear();
        if nch_full == 0 {
            return;
        }
        let ch = ch.max(1);
        let sink_ch = self.sink_tokens.div_ceil(ch).max(1).min(nch_full);
        let local_start =
            (pos0.saturating_sub(self.local_tokens) / ch).min(nch_full.saturating_sub(3));
        for c in 0..sink_ch {
            out.push(c);
        }
        let start = local_start.max(sink_ch).min(nch_full);
        for c in start..nch_full {
            out.push(c);
        }
    }
}

/// Per-`(layer, kv_head)` DuoAttention Retrieval vs Streaming head split mask.
///
/// - **Retrieval Heads** (`true`): full Quest/ArkVale top-K recall across the entire context.
/// - **Streaming Heads** (`false`): fixed `O(1)` `sink_tokens` (`pos < 16`) + `local_tokens`
///   (`last 1024`) ring only — zero middle-context scan, zero NVMe paging.
/// - **Strict Isolation Invariant**: `:strict` ALWAYS ignores [`DuoAttentionMask`] and treats
///   100% of heads as full retrieval!
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DuoAttentionMask {
    n_layers: usize,
    n_kv_heads: usize,
    retrieval: Vec<bool>,
    pub sink_tokens: usize,
    pub local_tokens: usize,
}

impl DuoAttentionMask {
    /// Safe all-retrieval mask (100% Retrieval Heads, 0% Streaming Heads).
    pub fn all_retrieval(n_layers: usize, n_kv_heads: usize) -> Self {
        Self {
            n_layers,
            n_kv_heads,
            retrieval: vec![true; n_layers * n_kv_heads],
            sink_tokens: DUO_DEFAULT_SINK_TOKENS,
            local_tokens: DUO_DEFAULT_LOCAL_TOKENS,
        }
    }

    /// Construct from an explicit `n_layers * n_kv_heads` boolean slice (`true` = Retrieval).
    pub fn from_vec(
        n_layers: usize,
        n_kv_heads: usize,
        retrieval: Vec<bool>,
        sink_tokens: usize,
        local_tokens: usize,
    ) -> Result<Self, String> {
        let want = n_layers * n_kv_heads;
        if retrieval.len() != want {
            return Err(format!(
                "DuoAttentionMask len {} != n_layers({n_layers}) * n_kv_heads({n_kv_heads}) = {want}",
                retrieval.len()
            ));
        }
        Ok(Self {
            n_layers,
            n_kv_heads,
            retrieval,
            sink_tokens: sink_tokens.max(4),
            local_tokens: local_tokens.max(256),
        })
    }

    /// Select the top `ceil(total * retrieval_ratio)` heads by retrieval score as Retrieval Heads
    /// and the remainder as Streaming Heads (deterministic tie-break by smaller index).
    pub fn from_scores(
        scores: &[f32],
        n_layers: usize,
        n_kv_heads: usize,
        retrieval_ratio: f32,
        sink_tokens: usize,
        local_tokens: usize,
    ) -> Result<Self, String> {
        let total = n_layers * n_kv_heads;
        if scores.len() != total {
            return Err(format!(
                "DuoAttentionMask::from_scores len {} != {total}",
                scores.len()
            ));
        }
        let ratio = retrieval_ratio.clamp(0.0, 1.0);
        let k_keep = if ratio <= 0.0 || total == 0 {
            0
        } else {
            ((total as f32) * ratio).ceil() as usize
        }
        .min(total);
        let mut order: Vec<usize> = (0..total).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
        let mut retrieval = vec![false; total];
        for &idx in order.iter().take(k_keep) {
            retrieval[idx] = true;
        }
        Self::from_vec(n_layers, n_kv_heads, retrieval, sink_tokens, local_tokens)
    }

    /// Parse a compact `OXE_DUO_ATTN` mask specification string:
    /// - `off` | `0` | `none` | `false` -> `Ok(None)` (disabled; all heads retrieval)
    /// - `bits:<0/1 string>` (`,` / `_` / whitespace ignored; length `n_layers * n_kv_heads`)
    /// - `hex:<hex string>` (LSB-first bit per `layer * n_kv_heads + kvh`)
    /// - `ratio:<0.0..=1.0>` (deterministic uniform retrieval head fraction for lab A/B sweeps)
    /// - Optional comma-separated prefixes `sink=<N>,local=<M>,<bits|hex|ratio=...>`
    pub fn parse_spec(
        spec: &str,
        n_layers: usize,
        n_kv_heads: usize,
    ) -> Result<Option<Self>, String> {
        let trimmed = spec.trim();
        if trimmed.is_empty()
            || matches!(
                trimmed.to_ascii_lowercase().as_str(),
                "off" | "0" | "none" | "false"
            )
        {
            return Ok(None);
        }
        let mut sink = DUO_DEFAULT_SINK_TOKENS;
        let mut local = DUO_DEFAULT_LOCAL_TOKENS;
        let mut mode: Option<(&str, &str)> = None;

        // If the spec starts directly with `bits:` / `hex:` / `ratio:`, accept without comma-splitting
        // the bit payload (since `bits:` may use commas as per-layer separators).
        let lower = trimmed.to_ascii_lowercase();
        if lower.starts_with("bits:") || lower.starts_with("bits=") {
            mode = Some(("bits", &trimmed[5..]));
        } else if lower.starts_with("hex:") || lower.starts_with("hex=") {
            mode = Some(("hex", &trimmed[4..]));
        } else if lower.starts_with("ratio:") || lower.starts_with("ratio=") {
            mode = Some(("ratio", &trimmed[6..]));
        } else {
            for part in trimmed.split(',').map(str::trim).filter(|p| !p.is_empty()) {
                let (k, v) = part
                    .split_once('=')
                    .or_else(|| part.split_once(':'))
                    .ok_or_else(|| format!("OXE_DUO_ATTN: expected key=val, got `{part}`"))?;
                match k.trim().to_ascii_lowercase().as_str() {
                    "sink" => {
                        sink = v
                            .trim()
                            .parse::<usize>()
                            .map_err(|_| format!("OXE_DUO_ATTN: invalid sink `{v}`"))?;
                    }
                    "local" => {
                        local = v
                            .trim()
                            .parse::<usize>()
                            .map_err(|_| format!("OXE_DUO_ATTN: invalid local `{v}`"))?;
                    }
                    "bits" => mode = Some(("bits", v.trim())),
                    "hex" => mode = Some(("hex", v.trim())),
                    "ratio" => mode = Some(("ratio", v.trim())),
                    other => {
                        return Err(format!("OXE_DUO_ATTN: unknown key `{other}`"));
                    }
                }
            }
        }

        let total = n_layers * n_kv_heads;
        match mode {
            None => Ok(None),
            Some(("bits", raw)) => {
                let mut retrieval = Vec::with_capacity(total);
                for ch in raw.chars() {
                    match ch {
                        '1' => retrieval.push(true),
                        '0' => retrieval.push(false),
                        ',' | '_' | ' ' | '\t' | '\n' => {}
                        _ => {
                            return Err(format!(
                                "OXE_DUO_ATTN bits: unexpected char `{ch}` (expected 0/1)"
                            ));
                        }
                    }
                }
                Self::from_vec(n_layers, n_kv_heads, retrieval, sink, local).map(Some)
            }
            Some(("hex", raw)) => {
                let hex = raw.trim().trim_start_matches("0x").trim_start_matches("0X");
                if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err(format!("OXE_DUO_ATTN hex: invalid hex `{raw}`"));
                }
                let mut bytes = Vec::with_capacity(hex.len().div_ceil(2));
                let mut i = 0;
                while i < hex.len() {
                    let end = (i + 2).min(hex.len());
                    let b = u8::from_str_radix(&hex[i..end], 16)
                        .map_err(|_| format!("OXE_DUO_ATTN hex: bad byte `{}`", &hex[i..end]))?;
                    bytes.push(b);
                    i += 2;
                }
                if bytes.len() * 8 < total {
                    return Err(format!(
                        "OXE_DUO_ATTN hex: {} bits < required {total} heads",
                        bytes.len() * 8
                    ));
                }
                let mut retrieval = vec![false; total];
                for idx in 0..total {
                    retrieval[idx] = ((bytes[idx / 8] >> (idx % 8)) & 1) != 0;
                }
                Self::from_vec(n_layers, n_kv_heads, retrieval, sink, local).map(Some)
            }
            Some(("ratio", raw)) => {
                let r = raw
                    .trim()
                    .parse::<f32>()
                    .map_err(|_| format!("OXE_DUO_ATTN ratio: invalid float `{raw}`"))?;
                if !r.is_finite() || !(0.0..=1.0).contains(&r) {
                    return Err(format!("OXE_DUO_ATTN ratio: `{r}` out of [0.0, 1.0]"));
                }
                // Deterministic uniform distribution favoring early/mid layers (head 0 priority).
                let mut scores = vec![0.0f32; total];
                for l in 0..n_layers {
                    for h in 0..n_kv_heads {
                        // Layer-balanced pseudo-score so every layer gets proportional coverage.
                        let idx = l * n_kv_heads + h;
                        let frac = ((idx * 2654435761usize) & 0xffff) as f32 / 65536.0;
                        scores[idx] = if l == 0 { 2.0 + frac } else { frac };
                    }
                }
                Self::from_scores(&scores, n_layers, n_kv_heads, r, sink, local).map(Some)
            }
            Some((other, _)) => Err(format!("OXE_DUO_ATTN: unsupported mode `{other}`")),
        }
    }

    /// Read optional `OXE_DUO_ATTN` env var (only applied in `:fast` / `:turbo`, NEVER `:strict`).
    pub fn from_env(n_layers: usize, n_kv_heads: usize) -> Option<Self> {
        let raw = std::env::var("OXE_DUO_ATTN").ok()?;
        match Self::parse_spec(&raw, n_layers, n_kv_heads) {
            Ok(mask) => mask,
            Err(e) => {
                eprintln!("oxe: ignoring invalid OXE_DUO_ATTN ({e})");
                None
            }
        }
    }

    /// Serialize to compact `sink=...,local=...,hex=...` format (`< 1 KiB` even for 44×8 heads).
    pub fn to_hex_spec(&self) -> String {
        let n_bytes = self.retrieval.len().div_ceil(8);
        let mut bytes = vec![0u8; n_bytes];
        for (i, &is_ret) in self.retrieval.iter().enumerate() {
            if is_ret {
                bytes[i / 8] |= 1u8 << (i % 8);
            }
        }
        let mut hex = String::with_capacity(n_bytes * 2);
        for b in bytes {
            use std::fmt::Write;
            let _ = write!(&mut hex, "{b:02x}");
        }
        format!(
            "sink={},local={},hex={hex}",
            self.sink_tokens, self.local_tokens
        )
    }

    /// Serialize to human-readable `bits:` string (comma-separated per layer).
    pub fn to_bits_spec(&self) -> String {
        let mut out = String::from("bits:");
        for l in 0..self.n_layers {
            if l > 0 {
                out.push(',');
            }
            for h in 0..self.n_kv_heads {
                out.push(if self.is_retrieval(l, h) { '1' } else { '0' });
            }
        }
        out
    }

    #[inline]
    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    #[inline]
    pub fn n_kv_heads(&self) -> usize {
        self.n_kv_heads
    }

    #[inline]
    pub fn is_retrieval(&self, layer: usize, kvh: usize) -> bool {
        self.retrieval
            .get(layer * self.n_kv_heads + kvh)
            .copied()
            .unwrap_or(true)
    }

    #[inline]
    pub fn is_streaming(&self, layer: usize, kvh: usize) -> bool {
        !self.is_retrieval(layer, kvh)
    }

    #[inline]
    pub fn layer_mask(&self, layer: usize) -> DuoLayerMask<'_> {
        let start = layer * self.n_kv_heads;
        let end = (start + self.n_kv_heads).min(self.retrieval.len());
        DuoLayerMask {
            retrieval: &self.retrieval[start..end],
            sink_tokens: self.sink_tokens,
            local_tokens: self.local_tokens,
        }
    }

    pub fn retrieval_head_count(&self) -> usize {
        self.retrieval.iter().filter(|&&r| r).count()
    }

    pub fn streaming_head_count(&self) -> usize {
        self.retrieval.iter().filter(|&&r| !r).count()
    }

    pub fn retrieval_fraction(&self) -> f32 {
        if self.retrieval.is_empty() {
            return 1.0;
        }
        self.retrieval_head_count() as f32 / self.retrieval.len() as f32
    }
}

/// Fast offline/online head-attention-score profiler for calibrating [`DuoAttentionMask`]
/// profiles on GQA models (`MiniCPM5` `32:2`, `Nanbeige` `48:8`, `Qwen4` `16:2`).
///
/// Ranks each `(layer, kv_head)` by the attention probability mass falling OUTSIDE the
/// `(sink_tokens, local_tokens)` streaming window, honoring the GQA rule that a KV head is
/// Retrieval if **any** query head in its GQA group attends long-range.
#[derive(Clone, Debug)]
pub struct DuoHeadProfiler {
    n_layers: usize,
    n_kv_heads: usize,
    pub sink_tokens: usize,
    pub local_tokens: usize,
    /// Cumulative GQA-group-max long-range attention mass per `(layer, kv_head)`.
    long_range_sum: Vec<f64>,
    /// Cumulative number of observed long-context query steps per `(layer, kv_head)`.
    steps: Vec<u64>,
}

impl DuoHeadProfiler {
    pub fn new(
        n_layers: usize,
        n_kv_heads: usize,
        sink_tokens: usize,
        local_tokens: usize,
    ) -> Self {
        let total = n_layers * n_kv_heads;
        Self {
            n_layers,
            n_kv_heads,
            sink_tokens: sink_tokens.max(4),
            local_tokens: local_tokens.max(256),
            long_range_sum: vec![0.0; total],
            steps: vec![0; total],
        }
    }

    /// Compute long-range attention probability mass (strictly outside `[0..sink_tokens)` and
    /// `[query_pos + 1 - local_tokens ..= query_pos]`) for one softmax probability row `weights`.
    #[inline]
    pub fn long_range_mass(&self, query_pos: usize, weights: &[f32]) -> f64 {
        let valid_end = (query_pos + 1).min(weights.len());
        let local_start = valid_end.saturating_sub(self.local_tokens);
        if local_start <= self.sink_tokens {
            return 0.0;
        }
        let mut total = 0.0f64;
        let mut mid = 0.0f64;
        for (p, &w) in weights.iter().enumerate().take(valid_end) {
            let wf = w.max(0.0) as f64;
            total += wf;
            if p >= self.sink_tokens && p < local_start {
                mid += wf;
            }
        }
        if total <= 0.0 {
            0.0
        } else {
            (mid / total).clamp(0.0, 1.0)
        }
    }

    /// Observe a single query head's softmax attention weights for `(layer, kvh)`.
    pub fn observe_attention_weights(
        &mut self,
        layer: usize,
        kvh: usize,
        query_pos: usize,
        weights: &[f32],
    ) {
        self.observe_gqa_group_weights(layer, kvh, query_pos, &[weights]);
    }

    /// Observe all `G` query heads in a GQA group sharing `(layer, kvh)` at `query_pos`.
    /// Records the **max** long-range mass across the GQA group so a KV head with even one
    /// active retrieval Q head is never misclassified as Streaming!
    pub fn observe_gqa_group_weights(
        &mut self,
        layer: usize,
        kvh: usize,
        query_pos: usize,
        group_weights: &[&[f32]],
    ) {
        if layer >= self.n_layers || kvh >= self.n_kv_heads || group_weights.is_empty() {
            return;
        }
        let valid_end = query_pos + 1;
        if valid_end <= self.sink_tokens + self.local_tokens {
            return;
        }
        let mut max_mid = 0.0f64;
        for &w in group_weights {
            let m = self.long_range_mass(query_pos, w);
            if m > max_mid {
                max_mid = m;
            }
        }
        let idx = layer * self.n_kv_heads + kvh;
        self.long_range_sum[idx] += max_mid;
        self.steps[idx] += 1;
    }

    /// Observe raw pre-softmax attention dot-product logits for a GQA group (`scale = 1/sqrt(hd)`).
    pub fn observe_gqa_group_logits(
        &mut self,
        layer: usize,
        kvh: usize,
        query_pos: usize,
        scale: f32,
        group_logits: &[&[f32]],
    ) {
        if layer >= self.n_layers || kvh >= self.n_kv_heads || group_logits.is_empty() {
            return;
        }
        let valid_end = query_pos + 1;
        if valid_end <= self.sink_tokens + self.local_tokens {
            return;
        }
        let local_start = valid_end.saturating_sub(self.local_tokens);
        let mut max_mid = 0.0f64;
        for &logits in group_logits {
            let n = valid_end.min(logits.len());
            if n <= self.sink_tokens + self.local_tokens {
                continue;
            }
            let mut m = f32::NEG_INFINITY;
            for &x in &logits[..n] {
                let s = x * scale;
                if s > m {
                    m = s;
                }
            }
            if !m.is_finite() {
                continue;
            }
            let mut total = 0.0f64;
            let mut mid = 0.0f64;
            for (p, &x) in logits.iter().enumerate().take(n) {
                let e = ((x * scale - m) as f64).exp();
                total += e;
                if p >= self.sink_tokens && p < local_start {
                    mid += e;
                }
            }
            if total > 0.0 {
                let frac = (mid / total).clamp(0.0, 1.0);
                if frac > max_mid {
                    max_mid = frac;
                }
            }
        }
        let idx = layer * self.n_kv_heads + kvh;
        self.long_range_sum[idx] += max_mid;
        self.steps[idx] += 1;
    }

    /// Mean GQA-group-max long-range attention score in `[0.0, 1.0]` per `(layer, kv_head)`.
    pub fn head_scores(&self) -> Vec<f32> {
        self.long_range_sum
            .iter()
            .zip(&self.steps)
            .map(|(&s, &n)| if n == 0 { 0.0 } else { (s / n as f64) as f32 })
            .collect()
    }

    /// All `(layer, kv_head, retrieval_score)` sorted descending by retrieval importance.
    pub fn ranked_heads(&self) -> Vec<(usize, usize, f32)> {
        let scores = self.head_scores();
        let mut out: Vec<(usize, usize, f32)> = (0..self.n_layers)
            .flat_map(|l| {
                let nkv = self.n_kv_heads;
                let scores_ref = &scores;
                (0..nkv).map(move |h| (l, h, scores_ref[l * nkv + h]))
            })
            .collect();
        out.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        });
        out
    }

    /// Calibrate a [`DuoAttentionMask`] keeping the top `retrieval_ratio` KV heads as Retrieval.
    pub fn calibrate_mask(&self, retrieval_ratio: f32) -> DuoAttentionMask {
        let scores = self.head_scores();
        DuoAttentionMask::from_scores(
            &scores,
            self.n_layers,
            self.n_kv_heads,
            retrieval_ratio,
            self.sink_tokens,
            self.local_tokens,
        )
        .expect("profiler scores match profiler geometry")
    }

    /// Calibrate a [`DuoAttentionMask`] marking every KV head whose long-range attention mass
    /// meets or exceeds `min_long_range_mass` as Retrieval.
    pub fn calibrate_mask_threshold(&self, min_long_range_mass: f32) -> DuoAttentionMask {
        let retrieval: Vec<bool> = self
            .head_scores()
            .into_iter()
            .map(|s| s >= min_long_range_mass)
            .collect();
        DuoAttentionMask::from_vec(
            self.n_layers,
            self.n_kv_heads,
            retrieval,
            self.sink_tokens,
            self.local_tokens,
        )
        .expect("profiler threshold mask matches geometry")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draft_finds_signed_needles_and_reindexes_dirty_pages() {
        for pos in [16384, 32768] {
            let mut index = QuestEngineIndex::draft(1, 2, 64, pos + 64);
            for needle in [183, 127] {
                index.sync_f16(pos, 0, |_, h, p, lo, hi| {
                    lo.fill(0.);
                    hi.fill(0.);
                    if p / 64 == needle + h {
                        lo[0] = -10.;
                        hi[1] = 10.;
                    }
                });
                for h in 0..2 {
                    let mut q = [0.; 64];
                    q[h] = if h == 0 { -1. } else { 1. };
                    let mut pages = Vec::new();
                    index.layer(0).draft_pages(
                        h,
                        pos,
                        &[PreparedQuestQuery::from_f32(&q)],
                        &mut pages,
                    );
                    assert_eq!(pages.len(), 43);
                    assert_eq!(pages[0..2], [0, 1]);
                    assert!(pages.contains(&(needle + h)));
                    assert_eq!(pages[34], pos / 64 - 8);
                    assert!(pages.windows(2).all(|p| p[0] < p[1]));
                }
            }
        }
    }

    #[test]
    #[expect(clippy::needless_range_loop)]
    fn quest_outward_i8_bounding_box_upper_bounds_all_tokens_and_oxeblk02_roundtrip() {
        let nkv = 2usize;
        let hd = 128usize;
        let n_ctx = 4096usize;
        let mut idx = QuestSubPageIndex::new(nkv, hd, n_ctx);

        // Verify compact RAM footprint: 2*hd + 4 = 260 B per 32-tok subpage per KV head (~8.125 B/tok/head).
        let bytes_per_tok_per_head = idx.box_bytes() as f64 / (n_ctx * nkv) as f64;
        assert!(
            bytes_per_tok_per_head < 8.3,
            "expected <= 8.3 B/tok/head, got {bytes_per_tok_per_head:.2}"
        );

        let mut seed = 0x0515_cafe_babe_0001u64;
        let mut next_f32 = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) * (2.0 / 16_777_216.0) - 1.0
        };

        let n_pos = 1024usize;
        let mut k_f32 = vec![0.0f32; nkv * n_pos * hd];
        for kvh in 0..nkv {
            for p in 0..n_pos {
                let row = &mut k_f32[(kvh * n_pos + p) * hd..(kvh * n_pos + p + 1) * hd];
                for x in row.iter_mut() {
                    *x = next_f32() * 2.5;
                }
                // Plant a sharp single-token needle at non-aligned pos = 413 inside block 1, subpage 12!
                if p == 413 {
                    for d in 0..16 {
                        row[d] = 7.5;
                    }
                }
                idx.update_row_f32(kvh, p, row);
            }
        }

        // Check Quest upper-bound property across random queries + needle query!
        let mut needle_q = vec![0.0f32; hd];
        for d in 0..16 {
            needle_q[d] = 2.0;
        }
        let pq_needle = PreparedQuestQuery::from_f32(&needle_q);
        let mut max_true_sp = vec![f32::NEG_INFINITY; n_pos / QUEST_SUBPAGE_TOKENS];
        for p in 0..n_pos {
            let row = &k_f32[p * hd..(p + 1) * hd];
            let dot: f32 = row.iter().zip(&needle_q).map(|(a, b)| a * b).sum();
            let sp = p / QUEST_SUBPAGE_TOKENS;
            if dot > max_true_sp[sp] {
                max_true_sp[sp] = dot;
            }
        }
        for (sp, &true_max) in max_true_sp.iter().enumerate() {
            let ub = idx.score_subpage(0, sp, &pq_needle);
            // Allow <= 1.5% query i8 rounding tolerance; outward k-box guarantees upper bound.
            assert!(
                ub >= true_max - true_max.abs() * 0.015 - 0.5,
                "subpage {sp}: Quest UB {ub:.3} < true max {true_max:.3}"
            );
        }
        // Needle subpage (413 / 32 = 12) MUST be the clear #1 highest-scoring subpage!
        let best_sp = (0..n_pos / QUEST_SUBPAGE_TOKENS)
            .max_by(|&a, &b| {
                idx.score_subpage(0, a, &pq_needle)
                    .total_cmp(&idx.score_subpage(0, b, &pq_needle))
            })
            .unwrap();
        assert_eq!(best_sp, 413 / QUEST_SUBPAGE_TOKENS);

        // OXEBLK02 header encode/decode round-trip must be 100% bit-exact!
        let mut hdr = Vec::new();
        idx.encode_oxeblk02_header(1, &mut hdr); // block 1 = pos 256..512 (contains needle 413)
        let mut idx2 = QuestSubPageIndex::new(nkv, hd, n_ctx);
        let consumed = idx2.decode_oxeblk02_header(1, &hdr).unwrap();
        assert_eq!(consumed, hdr.len());
        for sub in 0..QUEST_SUBPAGES_PER_BLOCK {
            let sp = QUEST_SUBPAGES_PER_BLOCK + sub;
            assert_eq!(
                idx.score_subpage(0, sp, &pq_needle).to_bits(),
                idx2.score_subpage(0, sp, &pq_needle).to_bits(),
                "OXEBLK02 header round-trip must preserve exact Quest scores"
            );
        }
    }

    #[test]
    fn quest_neon_scorer_128k_latency_and_exact_scalar_parity() {
        let nkv = 1usize;
        let hd = 128usize;
        let n_ctx = 131_072usize; // 128K context = 4,096 sub-pages of 32 tokens
        let n_sp = n_ctx / QUEST_SUBPAGE_TOKENS;
        let mut idx = QuestSubPageIndex::new(nkv, hd, n_ctx);

        // Fill all 4,096 sub-pages directly with deterministic outward boxes.
        let mut seed = 0x128c_0de0_2026_0515u64;
        let mut next_i8 = || -> i8 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 56) as i8).clamp(-120, 120)
        };
        for sp in 0..n_sp {
            let off = sp * hd;
            idx.scales[sp] = 0.02;
            idx.counts[sp] = QUEST_SUBPAGE_TOKENS as u16;
            for d in 0..hd {
                let a = next_i8();
                let b = next_i8();
                idx.k_min[off + d] = a.min(b);
                idx.k_max[off + d] = a.max(b);
            }
        }
        let q: Vec<f32> = (0..hd)
            .map(|d| if d % 2 == 0 { 1.3 } else { -0.9 })
            .collect();
        let pq = PreparedQuestQuery::from_f32(&q);

        // Verify NEON dotprod matches scalar bit-for-bit across all 4,096 sub-pages.
        for sp in 0..n_sp {
            let off = sp * hd;
            let got = quest_box_dot_i8(
                &pq.q_pos_i8,
                &pq.q_neg_i8,
                &idx.k_max[off..off + hd],
                &idx.k_min[off..off + hd],
            );
            let exp = quest_box_dot_i8_scalar(
                &pq.q_pos_i8,
                &pq.q_neg_i8,
                &idx.k_max[off..off + hd],
                &idx.k_min[off..off + hd],
            );
            assert_eq!(got, exp, "NEON vs scalar mismatch at subpage {sp}");
        }

        // Measure 128K context (4,096 sub-pages) full scan latency!
        let t0 = std::time::Instant::now();
        let mut acc = 0.0f32;
        for sp in 0..n_sp {
            acc += idx.score_subpage(0, sp, &pq);
        }
        let us = t0.elapsed().as_secs_f64() * 1e6;
        assert!(acc.is_finite());
        eprintln!("[long_ctx] 128K Quest 8x32 sub-page scan (4096 boxes, hd=128): {us:.1} us");
    }

    #[test]
    fn duo_attention_mask_spec_roundtrip_and_profiler_calibration() {
        // Simulate MiniCPM5 geometry: 28 layers × 2 KV heads (56 KV heads, GQA=16).
        // Plant 20 retrieval KV heads (35.7%): including heads where ONLY 1 of 16 Q heads in the
        // GQA group attends long-range (verifying the GQA max-over-group rule!).
        let n_layers = 28usize;
        let nkv = 2usize;
        let gqa = 16usize;
        let query_pos = 8192usize;
        let mut prof = DuoHeadProfiler::new(n_layers, nkv, 16, 1024);

        let mut planted_retrieval = vec![false; n_layers * nkv];
        for l in 0..n_layers {
            for h in 0..nkv {
                let idx = l * nkv + h;
                // Plant 20 retrieval heads spread across layers.
                if (l % 3 == 0 && h == 0) || (l % 4 == 1 && h == 1) || (l < 3) {
                    planted_retrieval[idx] = true;
                }
            }
        }
        let planted_count = planted_retrieval.iter().filter(|&&r| r).count();

        let mut streaming_w = vec![0.0f32; query_pos + 1];
        streaming_w[0] = 0.55; // sink
        streaming_w[query_pos - 10] = 0.45; // local

        let mut retrieval_w = vec![0.0f32; query_pos + 1];
        retrieval_w[0] = 0.10; // sink
        retrieval_w[4137] = 0.80; // distant needle!
        retrieval_w[query_pos - 2] = 0.10; // local

        for l in 0..n_layers {
            for h in 0..nkv {
                let is_ret = planted_retrieval[l * nkv + h];
                // 15 streaming Q heads + 1 retrieval Q head (only for retrieval KV heads)
                let mut group: Vec<&[f32]> = vec![&streaming_w; gqa];
                if is_ret {
                    group[7] = &retrieval_w;
                }
                prof.observe_gqa_group_weights(l, h, query_pos, &group);
            }
        }

        let ratio = planted_count as f32 / (n_layers * nkv) as f32;
        let mask = prof.calibrate_mask(ratio);
        assert_eq!(mask.retrieval_head_count(), planted_count);
        for l in 0..n_layers {
            for h in 0..nkv {
                assert_eq!(
                    mask.is_retrieval(l, h),
                    planted_retrieval[l * nkv + h],
                    "layer={l} kvh={h} classification mismatch"
                );
            }
        }

        // Round-trip through both hex and bits OXE_DUO_ATTN specs!
        let hex_spec = mask.to_hex_spec();
        assert!(hex_spec.len() < 128, "compact spec len {}", hex_spec.len());
        let parsed_hex = DuoAttentionMask::parse_spec(&hex_spec, n_layers, nkv)
            .unwrap()
            .unwrap();
        assert_eq!(parsed_hex, mask);

        let bits_spec = mask.to_bits_spec();
        let parsed_bits = DuoAttentionMask::parse_spec(&bits_spec, n_layers, nkv)
            .unwrap()
            .unwrap();
        assert_eq!(parsed_bits, mask);

        // `off` / `0` cleanly disables DuoAttention (returns None).
        assert!(DuoAttentionMask::parse_spec("off", n_layers, nkv)
            .unwrap()
            .is_none());
        assert!(DuoAttentionMask::parse_spec("0", n_layers, nkv)
            .unwrap()
            .is_none());

        // Also test `ratio:0.25` on Nanbeige geometry (44L × 8 KV heads = 352 KV heads).
        let nb_mask = DuoAttentionMask::parse_spec("ratio:0.25", 44, 8)
            .unwrap()
            .unwrap();
        assert_eq!(nb_mask.retrieval_head_count(), 88);
        assert_eq!(nb_mask.streaming_head_count(), 264);
    }

    #[test]
    fn v0515_quest_engine_index_preserves_prefix_across_commit_tree_and_cow_writes() {
        let n_att = 2;
        let nkv = 2;
        let hd = 128;
        let n_ctx = 4352;
        let rb = kv8::row_bytes(hd);
        let mut k8 = vec![0u8; n_att * nkv * n_ctx * rb];
        for ai in 0..n_att {
            for kvh in 0..nkv {
                for pos in 0..4200 {
                    let off = ((ai * nkv + kvh) * n_ctx + pos) * rb;
                    let mut row = [0.0f32; 128];
                    row[0] = ((pos % 37) as f32 - 18.0) * 0.05 + (ai as f32) * 0.1;
                    row[1] = (kvh as f32) * 0.25 - 0.1;
                    kv8::quant_row(&row, &mut k8[off..off + rb]);
                }
            }
        }
        let mut idx = QuestEngineIndex::new(n_att, nkv, hd, n_ctx);
        let ptr = |ai: usize| unsafe { k8.as_ptr().add(ai * nkv * n_ctx * rb) };

        // 1. Initial sync up to 4096 scans all 4096 rows.
        let s0 = unsafe { idx.sync_all_q8(4096, usize::MAX, n_ctx, ptr) };
        assert_eq!(s0, 4096);
        assert_eq!(idx.synced_pos(), 4096);

        // 2. Speculative `commit_tree` at pos0=4096 accepting 8 tokens (new pos=4104) marks
        //    `dirty_from = 4096`: MUST preserve `[0..4096)` and scan ONLY the 8 new rows!
        let s1 = unsafe { idx.sync_all_q8(4104, 4096, n_ctx, ptr) };
        assert_eq!(
            s1, 8,
            "commit_tree at 4096 must not rescan prefix [0..4096)"
        );
        assert_eq!(idx.synced_pos(), 4104);

        // 3. Rewind/overwrite mid-subpage at 4100 (`dirty_from = 4100`, new pos = 4108) truncates
        //    only sub-page 64 (`aligned = 4096`) and scans only `4096..4108` (12 rows).
        let s2 = unsafe { idx.sync_all_q8(4108, 4100, n_ctx, ptr) };
        assert_eq!(s2, 12);

        // 4. Steady-state hit with no mutations scans 0 rows.
        let s3 = unsafe { idx.sync_all_q8(4108, usize::MAX, n_ctx, ptr) };
        assert_eq!(s3, 0);

        // 5. Full reset (`dirty_from = 0`) rebuilds all rows up to the new pos.
        let s4 = unsafe { idx.sync_all_q8(4096, 0, n_ctx, ptr) };
        assert_eq!(s4, 4096);

        // 6. DuoLayerMask honors multi-chunk sink windows, partial tail chunks, and deduplicates overlap.
        let ret = [false];
        let lm = DuoLayerMask {
            retrieval: &ret,
            sink_tokens: 1024,
            local_tokens: 1024,
        };
        let mut chunks = Vec::new();
        // pos0 = 16384 (1-token partial tail in chunk 64): local window [15360..=16384] starts at chunk 60!
        lm.fill_streaming_chunks(256, 16384, 65, &mut chunks);
        assert_eq!(chunks, vec![0, 1, 2, 3, 60, 61, 62, 63, 64]);
        assert_eq!(chunks.len(), lm.streaming_nch(256, 16384, 65));
        lm.fill_streaming_chunks(256, 1500, 6, &mut chunks);
        assert_eq!(chunks, vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(chunks.len(), lm.streaming_nch(256, 1500, 6));
    }
}
