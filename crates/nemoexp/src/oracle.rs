//! Online cross-layer MoE expert co-activation oracle and async `io_uring`
//! speculative prefetch worker.
//!
//! Strictly advisory and 0-ULP lossless: predicted experts are loaded into a
//! bounded speculative buffer without touching LFU residency, counts, or ages
//! until a layer actually demands them. Unclaimed entries are evicted from the
//! speculative buffer only, never displacing hot/active cache slots.

use crate::cache::{Expert, Image};
use crate::engine::overlap::Mode;
use crate::pack_cache::PackCache;
use crate::{Result, Shape};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

pub(crate) const DEFAULT_HORIZON: usize = 2;
pub(crate) const MIN_HORIZON: usize = 1;
pub(crate) const MAX_HORIZON: usize = 4;

/// Maximum experts tracked per `(src_layer, delta, src_expert)` row (matches Nano top-10).
const TRANS_WIDTH: usize = 10;
/// Direct-mapped token-conditioned hotset buckets (exact `token_id` tagged).
const TOKEN_SLOTS: usize = 512;
/// Top experts tracked per `(token_bucket, moe_layer)`.
const TOKEN_WIDTH: usize = 10;
/// Halve row counts once `src_seen` or `tok_seen` reaches this value.
const DECAY_AT: u16 = 512;
/// Maximum unique expert IDs supported inline by bitsets / lookup tables.
const MAX_EXPERTS: usize = 512;
const BITSET_WORDS: usize = MAX_EXPERTS / 64;
/// Maximum trunk blocks supported in the block->ordinal mapping.
const MAX_BLOCKS: usize = 40;
/// Maximum tokens remembered for one decode/verify step (matches MAX_VERIFY_ROWS).
const MAX_STEP_TOKENS: usize = crate::MAX_VERIFY_ROWS;
/// Maximum unique expert IDs retained per history ring slot.
const MAX_HIST_IDS: usize = 24;
/// Inline candidate accumulator capacity (zero hot-path allocations).
const MAX_CANDS: usize = 128;
/// Default minimum conditional activation probability to issue a prefetch.
const MIN_CONFIDENCE: f32 = 0.25;
/// Maximum queued speculative jobs waiting for the background worker.
const MAX_QUEUE: usize = 32;
/// Maximum completed speculative images held outside the LFU arena.
pub(crate) const MAX_READY_SLOTS: usize = crate::cache::STREAM_SLOTS;
/// Maximum STQ advisory entries tracked for hit/eviction accounting.
const MAX_ADVISED: usize = 64;
const EMPTY_U16: u16 = u16::MAX;
const EMPTY_U32: u32 = u32::MAX;
const EMPTY_BLOCK: u8 = u8::MAX;
/// Number of consecutive miss-free layers before `Mode::Auto` pauses.
pub(crate) const AUTO_PAUSE_STREAK: u8 = 16;

pub(crate) fn parse_mode(value: std::result::Result<String, std::env::VarError>) -> Result<Mode> {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Err(std::env::VarError::NotPresent) | Ok("" | "off") => Ok(Mode::Off),
        Ok("auto") => Ok(Mode::Auto),
        Ok("on") => Ok(Mode::On),
        _ => Err("expected OXE_NEMO_ORACLE_PREFETCH=auto, on or off".into()),
    }
}

pub(crate) fn parse_horizon(
    value: std::result::Result<String, std::env::VarError>,
) -> Result<usize> {
    match value.map(|v| v.trim().to_string()) {
        Err(std::env::VarError::NotPresent) => Ok(DEFAULT_HORIZON),
        Ok(v) if v.is_empty() => Ok(DEFAULT_HORIZON),
        Ok(v) => v
            .parse::<usize>()
            .ok()
            .filter(|&h| (MIN_HORIZON..=MAX_HORIZON).contains(&h))
            .ok_or_else(|| "expected OXE_NEMO_ORACLE_HORIZON=1..=4".into()),
        Err(_) => Err("expected OXE_NEMO_ORACLE_HORIZON=1..=4".into()),
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Prediction {
    pub block: u8,
    pub expert: u16,
    pub score: f32,
}

impl Default for Prediction {
    fn default() -> Self {
        Self {
            block: EMPTY_BLOCK,
            expert: EMPTY_U16,
            score: 0.0,
        }
    }
}

#[inline]
fn pack_entry(id: u16, count: u16) -> u32 {
    (u32::from(count) << 16) | u32::from(id)
}

#[inline]
fn unpack_entry(entry: u32) -> (u16, u16) {
    ((entry & 0xFFFF) as u16, (entry >> 16) as u16)
}

#[inline]
fn token_bucket(token: u32) -> usize {
    (token.wrapping_mul(0x9E37_79B1) as usize) & (TOKEN_SLOTS - 1)
}

#[inline]
fn pack_stq_key(block: usize, id: usize) -> u32 {
    ((block as u32) << 16) | (id as u32)
}

/// Inline candidate accumulator with O(touched) clearing and zero heap allocation.
struct Scratch {
    index: [u16; MAX_EXPERTS],
    ids: [u16; MAX_CANDS],
    scores: [f32; MAX_CANDS],
    len: usize,
}

impl Scratch {
    fn new() -> Self {
        Self {
            index: [EMPTY_U16; MAX_EXPERTS],
            ids: [0; MAX_CANDS],
            scores: [0.0; MAX_CANDS],
            len: 0,
        }
    }

    fn clear(&mut self) {
        for &id in &self.ids[..self.len] {
            self.index[id as usize] = EMPTY_U16;
        }
        self.len = 0;
    }

    #[inline]
    fn add(&mut self, id: u16, weight: f32) {
        let idx = id as usize;
        if idx >= MAX_EXPERTS || weight <= 0.0 {
            return;
        }
        let slot = self.index[idx];
        if slot == EMPTY_U16 {
            if self.len < MAX_CANDS {
                let s = self.len;
                self.index[idx] = s as u16;
                self.ids[s] = id;
                self.scores[s] = weight;
                self.len += 1;
            }
        } else {
            self.scores[slot as usize] += weight;
        }
    }

    /// Emit highest-scoring entries meeting `min_score` into `out[..limit]`,
    /// preserving earlier entries already placed in `out[..start]`.
    fn emit(
        &mut self,
        block: u8,
        min_score: f32,
        out: &mut [Prediction],
        start: usize,
        limit: usize,
    ) -> usize {
        let cap = out.len().min(start + limit);
        let mut count = start;
        for i in 0..self.len {
            let score = self.scores[i];
            if score < min_score {
                continue;
            }
            let cand = Prediction {
                block,
                expert: self.ids[i],
                score,
            };
            if count < cap {
                let mut pos = count;
                while pos > start && out[pos - 1].score < cand.score {
                    out[pos] = out[pos - 1];
                    pos -= 1;
                }
                out[pos] = cand;
                count += 1;
            } else if cap > start && cand.score > out[cap - 1].score {
                let mut pos = cap - 1;
                while pos > start && out[pos - 1].score < cand.score {
                    out[pos] = out[pos - 1];
                    pos -= 1;
                }
                out[pos] = cand;
            }
        }
        self.clear();
        count
    }
}

/// Bounded (`< 4 MiB`), allocation-free-on-hot-path online cross-layer MoE oracle.
pub(crate) struct Oracle {
    horizon: usize,
    n_moe: usize,
    n_experts: usize,
    min_conf: f32,
    block_to_moe: [u8; MAX_BLOCKS],
    moe_to_block: [u8; MAX_BLOCKS],
    // Flat table indexed by `((src_ord * horizon + delta) * n_experts + src_id) * TRANS_WIDTH`.
    trans: Box<[u32]>,
    // Flat table indexed by `(src_ord * horizon + delta) * n_experts + src_id`.
    src_seen: Box<[u16]>,
    // Token-conditioned unigram hotset indexed by `(bucket * n_moe + moe_ord) * TOKEN_WIDTH`.
    tok_entries: Box<[u32]>,
    tok_tags: Box<[u32]>,
    tok_seen: Box<[u16]>,
    // History of recent MoE layers seen within the current forward step.
    hist_ord: [u8; MAX_HORIZON],
    hist_ids: [[u16; MAX_HIST_IDS]; MAX_HORIZON],
    hist_lens: [u8; MAX_HORIZON],
    hist_count: usize,
    hist_head: usize,
    // Tokens active in the current forward step (for token hotset learning).
    step_tokens: [u32; MAX_STEP_TOKENS],
    step_tokens_len: usize,
    scratch: Scratch,
    // Advisory ring used only in STQ mode for hit/evicted accounting.
    advised_ring: [u32; MAX_ADVISED],
    advised_head: usize,
}

/// Worst-case memory (in bytes) retained by an enabled oracle runtime:
/// oracle tables, page-rounded ready speculative images, and one in-flight
/// read + conversion/ring staging window.
pub(crate) fn reserved_bytes(
    shape: Shape,
    n_moe: usize,
    horizon: usize,
    max_ready: usize,
    with_worker: bool,
) -> u64 {
    let tables = Oracle::estimate_bytes(n_moe, shape.experts, horizon) as u64;
    if !with_worker {
        return tables;
    }
    let stride = (shape.latent * shape.hidden / 32 * 34) as u64;
    let ready_stride = stride.next_multiple_of(4096);
    let ready = max_ready as u64 * ready_stride;
    // One in-flight read (`ring::Reads` + scale/interleave conversion + pack buffer)
    // plus io_uring ring/page-rounding headroom.
    let staging = 3 * ready_stride + (1 << 20);
    tables + ready + staging
}

impl Oracle {
    pub(crate) fn new(moe_blocks: &[usize], n_experts: usize, horizon: usize) -> Result<Self> {
        let horizon = horizon.clamp(MIN_HORIZON, MAX_HORIZON);
        if n_experts == 0 || n_experts > MAX_EXPERTS {
            return Err(format!(
                "oracle supports 1..={MAX_EXPERTS} experts, got {n_experts}"
            ));
        }
        if moe_blocks.len() > MAX_BLOCKS {
            return Err(format!(
                "oracle supports up to {MAX_BLOCKS} MoE layers, got {}",
                moe_blocks.len()
            ));
        }
        let mut block_to_moe = [EMPTY_BLOCK; MAX_BLOCKS];
        let mut moe_to_block = [EMPTY_BLOCK; MAX_BLOCKS];
        for (ord, &b) in moe_blocks.iter().enumerate() {
            if b >= MAX_BLOCKS {
                return Err(format!("oracle block index {b} out of range"));
            }
            block_to_moe[b] = ord as u8;
            moe_to_block[ord] = b as u8;
        }
        let n_moe = moe_blocks.len();
        let seen_len = n_moe * horizon * n_experts;
        let trans_len = seen_len * TRANS_WIDTH;
        let tok_len = TOKEN_SLOTS * n_moe * TOKEN_WIDTH;
        let oracle = Self {
            horizon,
            n_moe,
            n_experts,
            min_conf: MIN_CONFIDENCE,
            block_to_moe,
            moe_to_block,
            trans: vec![0u32; trans_len].into_boxed_slice(),
            src_seen: vec![0u16; seen_len].into_boxed_slice(),
            tok_entries: vec![0u32; tok_len].into_boxed_slice(),
            tok_tags: vec![EMPTY_U32; TOKEN_SLOTS].into_boxed_slice(),
            tok_seen: vec![0u16; TOKEN_SLOTS].into_boxed_slice(),
            hist_ord: [EMPTY_BLOCK; MAX_HORIZON],
            hist_ids: [[0u16; MAX_HIST_IDS]; MAX_HORIZON],
            hist_lens: [0u8; MAX_HORIZON],
            hist_count: 0,
            hist_head: 0,
            step_tokens: [0u32; MAX_STEP_TOKENS],
            step_tokens_len: 0,
            scratch: Scratch::new(),
            advised_ring: [EMPTY_U32; MAX_ADVISED],
            advised_head: 0,
        };
        Ok(oracle)
    }

    /// Exact memory owned by an `Oracle` with the given dimensions, in bytes.
    pub(crate) fn estimate_bytes(n_moe: usize, n_experts: usize, horizon: usize) -> usize {
        let horizon = horizon.clamp(MIN_HORIZON, MAX_HORIZON);
        let seen_len = n_moe * horizon * n_experts;
        let trans_len = seen_len * TRANS_WIDTH;
        let tok_len = TOKEN_SLOTS * n_moe * TOKEN_WIDTH;
        std::mem::size_of::<Self>()
            + trans_len * std::mem::size_of::<u32>()
            + seen_len * std::mem::size_of::<u16>()
            + tok_len * std::mem::size_of::<u32>()
            + TOKEN_SLOTS * std::mem::size_of::<u32>()
            + TOKEN_SLOTS * std::mem::size_of::<u16>()
    }

    /// Total memory owned by the Oracle tables and inline state, in bytes.
    #[cfg(test)]
    pub(crate) fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.trans.len() * std::mem::size_of::<u32>()
            + self.src_seen.len() * std::mem::size_of::<u16>()
            + self.tok_entries.len() * std::mem::size_of::<u32>()
            + self.tok_tags.len() * std::mem::size_of::<u32>()
            + self.tok_seen.len() * std::mem::size_of::<u16>()
    }

    #[cfg(test)]
    pub(crate) fn step_tokens(&self) -> &[u32] {
        &self.step_tokens[..self.step_tokens_len]
    }

    #[inline]
    fn trans_row_range(&self, src_ord: usize, delta: usize, src_id: usize) -> (usize, usize) {
        let seen_idx = (src_ord * self.horizon + delta) * self.n_experts + src_id;
        (seen_idx, seen_idx * TRANS_WIDTH)
    }

    #[inline]
    fn tok_row_start(&self, bucket: usize, moe_ord: usize) -> usize {
        (bucket * self.n_moe + moe_ord) * TOKEN_WIDTH
    }

    /// Update a bounded associative top-K row using decaying counts.
    fn update_row(row: &mut [u32], dst: u16) {
        let mut empty_slot = None;
        let mut min_slot = 0usize;
        let mut min_count = u16::MAX;
        for (i, slot) in row.iter_mut().enumerate() {
            let (id, count) = unpack_entry(*slot);
            if count == 0 {
                if empty_slot.is_none() {
                    empty_slot = Some(i);
                }
                continue;
            }
            if id == dst {
                *slot = pack_entry(id, count.saturating_add(1));
                return;
            }
            if count < min_count {
                min_count = count;
                min_slot = i;
            }
        }
        if let Some(i) = empty_slot {
            row[i] = pack_entry(dst, 1);
        } else if min_count <= 1 {
            row[min_slot] = pack_entry(dst, 1);
        } else {
            let (old_id, _) = unpack_entry(row[min_slot]);
            row[min_slot] = pack_entry(old_id, min_count - 1);
        }
    }

    fn decay_row(row: &mut [u32]) {
        for slot in row.iter_mut() {
            let (id, count) = unpack_entry(*slot);
            let next = count >> 1;
            *slot = if next == 0 { 0 } else { pack_entry(id, next) };
        }
    }

    fn dedup_ids(ids: &[usize], n_experts: usize, out: &mut [u16; MAX_HIST_IDS]) -> usize {
        let mut bits = [0u64; BITSET_WORDS];
        let mut n = 0usize;
        for &id in ids {
            if id >= n_experts {
                continue;
            }
            let word = &mut bits[id / 64];
            let mask = 1u64 << (id % 64);
            if *word & mask == 0 {
                *word |= mask;
                if n < out.len() {
                    out[n] = id as u16;
                    n += 1;
                } else {
                    break;
                }
            }
        }
        n
    }

    /// Reset per-step history and pre-sweep cold experts predicted by the
    /// token-conditioned hotset for `tokens` (single token or draft burst).
    /// Zero heap allocations.
    pub(crate) fn begin_step(
        &mut self,
        tokens: &[u32],
        is_resident: impl Fn(usize, usize) -> bool,
        out: &mut [Prediction],
    ) -> usize {
        self.hist_count = 0;
        self.hist_head = 0;
        self.step_tokens_len = tokens.len().min(MAX_STEP_TOKENS);
        self.step_tokens[..self.step_tokens_len].copy_from_slice(&tokens[..self.step_tokens_len]);
        for &tok in &self.step_tokens[..self.step_tokens_len] {
            let bucket = token_bucket(tok);
            if self.tok_tags[bucket] == tok {
                let seen = self.tok_seen[bucket];
                if seen >= DECAY_AT {
                    self.tok_seen[bucket] = (seen >> 1).saturating_add(1);
                    for m in 0..self.n_moe {
                        let start = self.tok_row_start(bucket, m);
                        Self::decay_row(&mut self.tok_entries[start..start + TOKEN_WIDTH]);
                    }
                } else {
                    self.tok_seen[bucket] = seen.saturating_add(1);
                }
            } else if self.tok_seen[bucket] <= 1 {
                self.tok_tags[bucket] = tok;
                self.tok_seen[bucket] = 1;
                let start = bucket * self.n_moe * TOKEN_WIDTH;
                self.tok_entries[start..start + self.n_moe * TOKEN_WIDTH].fill(0);
            } else {
                self.tok_seen[bucket] -= 1;
            }
        }
        if out.is_empty() || self.step_tokens_len == 0 {
            return 0;
        }
        // Draft-token multi-step pre-sweep: prioritize early MoE layers first,
        // then later layers if budget remains (multi-token verify bursts).
        let layer_limit = if self.step_tokens_len > 1 {
            self.n_moe
        } else {
            self.horizon.min(self.n_moe)
        };
        let total_cap = out.len().min(if self.step_tokens_len > 1 {
            self.step_tokens_len.saturating_mul(4).max(8)
        } else {
            8
        });
        let mut written = 0usize;
        for m in 0..layer_limit {
            if written >= total_cap {
                break;
            }
            let block = self.moe_to_block[m];
            self.scratch.clear();
            for &tok in &self.step_tokens[..self.step_tokens_len] {
                let bucket = token_bucket(tok);
                if self.tok_tags[bucket] != tok {
                    continue;
                }
                let seen = self.tok_seen[bucket].max(1) as f32;
                let start = self.tok_row_start(bucket, m);
                for &entry in &self.tok_entries[start..start + TOKEN_WIDTH] {
                    let (id, count) = unpack_entry(entry);
                    if count == 0 || is_resident(block as usize, id as usize) {
                        continue;
                    }
                    // Sum probabilities across tokens so experts shared by multiple
                    // draft rows rank highest for the pre-sweep I/O budget.
                    let prob = count as f32 / seen;
                    self.scratch.add(id, prob);
                }
            }
            let per_layer = if m == 0 {
                (total_cap - written).min(TRANS_WIDTH)
            } else {
                (total_cap - written).min(6)
            };
            written = self.scratch.emit(
                block,
                self.min_conf,
                &mut out[..total_cap],
                written,
                per_layer,
            );
        }
        written
    }

    /// Learn from MoE block `block`'s exact routed `ids` (both cross-layer
    /// transitions from the previous `H` layers and token-conditioned hotset)
    /// and write highest-confidence cold predictions for `L+1..=L+H` into `out`.
    /// Zero heap allocations.
    pub(crate) fn observe_and_predict(
        &mut self,
        block: usize,
        ids: &[usize],
        is_resident: impl Fn(usize, usize) -> bool,
        out: &mut [Prediction],
    ) -> usize {
        if block >= MAX_BLOCKS || ids.is_empty() {
            return 0;
        }
        let ord = self.block_to_moe[block];
        if ord == EMPTY_BLOCK {
            return 0;
        }
        let cur_ord = ord as usize;

        // 1. Deduplicate current layer's routed experts inline.
        let mut cur_ids = [0u16; MAX_HIST_IDS];
        let cur_len = Self::dedup_ids(ids, self.n_experts, &mut cur_ids);
        if cur_len == 0 {
            return 0;
        }

        // 2. Update token-conditioned hotset using per-token route slices when aligned.
        if let Some(stride) = ids.len().checked_div(self.step_tokens_len) {
            if stride > 0 && stride * self.step_tokens_len == ids.len() && stride <= 16 {
                for (tok_idx, &tok) in self.step_tokens[..self.step_tokens_len].iter().enumerate() {
                    let bucket = token_bucket(tok);
                    if self.tok_tags[bucket] != tok {
                        continue;
                    }
                    let start = self.tok_row_start(bucket, cur_ord);
                    let slice = &ids[tok_idx * stride..(tok_idx + 1) * stride];
                    let mut seen_tok = [0u64; BITSET_WORDS];
                    for &id in slice {
                        if id >= self.n_experts {
                            continue;
                        }
                        let mask = 1u64 << (id % 64);
                        if seen_tok[id / 64] & mask != 0 {
                            continue;
                        }
                        seen_tok[id / 64] |= mask;
                        Self::update_row(
                            &mut self.tok_entries[start..start + TOKEN_WIDTH],
                            id as u16,
                        );
                    }
                }
            } else {
                let tok = self.step_tokens[0];
                let bucket = token_bucket(tok);
                if self.tok_tags[bucket] == tok {
                    let start = self.tok_row_start(bucket, cur_ord);
                    for &dst in &cur_ids[..cur_len] {
                        Self::update_row(&mut self.tok_entries[start..start + TOKEN_WIDTH], dst);
                    }
                }
            }
        }

        // 3. Learn cross-layer transitions from recent history layers -> cur_ord.
        for slot in 0..self.hist_count {
            let prev_ord = self.hist_ord[slot];
            if prev_ord == EMPTY_BLOCK {
                continue;
            }
            let prev_ord = prev_ord as usize;
            let dist = cur_ord.checked_sub(prev_ord);
            let Some(dist) = dist.filter(|&d| (1..=self.horizon).contains(&d)) else {
                continue;
            };
            let delta = dist - 1;
            let prev_len = self.hist_lens[slot] as usize;
            for &src in &self.hist_ids[slot][..prev_len] {
                let (seen_idx, row_start) = self.trans_row_range(prev_ord, delta, src as usize);
                let seen = self.src_seen[seen_idx];
                if seen >= DECAY_AT {
                    self.src_seen[seen_idx] = (seen >> 1).saturating_add(1);
                    Self::decay_row(&mut self.trans[row_start..row_start + TRANS_WIDTH]);
                } else {
                    self.src_seen[seen_idx] = seen.saturating_add(1);
                }
                let row = &mut self.trans[row_start..row_start + TRANS_WIDTH];
                for &dst in &cur_ids[..cur_len] {
                    Self::update_row(row, dst);
                }
            }
        }

        // 4. Push current layer into history ring.
        let h_idx = self.hist_head;
        self.hist_ord[h_idx] = ord;
        self.hist_lens[h_idx] = cur_len as u8;
        self.hist_ids[h_idx][..cur_len].copy_from_slice(&cur_ids[..cur_len]);
        self.hist_head = (self.hist_head + 1) % self.horizon;
        if self.hist_count < self.horizon {
            self.hist_count += 1;
        }

        // 5. Predict cold experts for target MoE layers `cur_ord + 1 ..= cur_ord + horizon`.
        if out.is_empty() {
            return 0;
        }
        let inv_src = 1.0 / cur_len as f32;
        let mut written = 0usize;
        for delta in 0..self.horizon {
            let dst_ord = cur_ord + delta + 1;
            if dst_ord >= self.n_moe || written >= out.len() {
                break;
            }
            let dst_block = self.moe_to_block[dst_ord];
            self.scratch.clear();
            for &src in &cur_ids[..cur_len] {
                let (seen_idx, row_start) = self.trans_row_range(cur_ord, delta, src as usize);
                let seen = self.src_seen[seen_idx];
                if seen == 0 {
                    continue;
                }
                let norm = inv_src / seen as f32;
                for &entry in &self.trans[row_start..row_start + TRANS_WIDTH] {
                    let (dst_id, count) = unpack_entry(entry);
                    if count == 0 || is_resident(dst_block as usize, dst_id as usize) {
                        continue;
                    }
                    self.scratch.add(dst_id, count as f32 * norm);
                }
            }
            let limit = if delta == 0 {
                (out.len() - written).min(TRANS_WIDTH)
            } else {
                out.len() - written
            };
            written = self
                .scratch
                .emit(dst_block, self.min_conf, out, written, limit);
        }
        written
    }

    /// Track an advisory STQ `posix_fadvise` entry, returning `true` if newly added
    /// and the number of evicted unused entries (0 or 1).
    pub(crate) fn record_stq_advised(&mut self, block: usize, id: usize) -> (bool, u64) {
        let key = pack_stq_key(block, id);
        if self.advised_ring.contains(&key) {
            return (false, 0);
        }
        let evicted = u64::from(self.advised_ring[self.advised_head] != EMPTY_U32);
        self.advised_ring[self.advised_head] = key;
        self.advised_head = (self.advised_head + 1) % MAX_ADVISED;
        (true, evicted)
    }

    /// Count how many unique routed experts in `(block, ids)` were previously
    /// advised for STQ, consuming them from the advisory ring.
    pub(crate) fn claim_stq_hits(&mut self, block: usize, ids: &[usize]) -> u64 {
        let mut hits = 0u64;
        let mut seen = [0u64; BITSET_WORDS];
        for &id in ids {
            if id >= MAX_EXPERTS {
                continue;
            }
            let mask = 1u64 << (id % 64);
            if seen[id / 64] & mask != 0 {
                continue;
            }
            seen[id / 64] |= mask;
            let key = pack_stq_key(block, id);
            if let Some(slot) = self.advised_ring.iter_mut().find(|&&mut k| k == key) {
                *slot = EMPTY_U32;
                hits += 1;
            }
        }
        hits
    }
}

pub(crate) struct PrefetchJob {
    pub key: usize,
    pub expert: Expert,
}

struct PrefetchState {
    stop: bool,
    generation: u64,
    queue: VecDeque<PrefetchJob>,
    active: Option<usize>,
    ready: VecDeque<(usize, Image)>,
    // Consumer-held images retrieved via `take_or_wait` that are awaiting
    // admission into the LFU cache. `ready.len() + held <= max_ready` holds
    // at every instant so speculative residency never exceeds the charge.
    held: usize,
}

struct PrefetchShared {
    state: Mutex<PrefetchState>,
    cv: Condvar,
    evicted_unused: AtomicU64,
    #[cfg(test)]
    peak_live: std::sync::atomic::AtomicUsize,
}

/// RAII permit wrapping a speculative image taken from `PrefetchWorker::ready`.
/// Releases the image memory before returning its slot permit to the worker.
pub(crate) struct HeldImage {
    shared: Arc<PrefetchShared>,
    image: Option<Image>,
}

impl HeldImage {
    pub(crate) fn consume<T>(mut self, f: impl FnOnce(Image) -> T) -> T {
        let img = self.image.take().expect("HeldImage consumed once");
        f(img)
    }
}

impl Drop for HeldImage {
    fn drop(&mut self) {
        // Release the image buffer before returning the permit so another
        // speculative completion cannot overlap this allocation.
        drop(self.image.take());
        if let Ok(mut guard) = self.shared.state.lock() {
            guard.held = guard.held.saturating_sub(1);
            self.shared.cv.notify_all();
        }
    }
}

/// Dedicated background async `io_uring` prefetch worker owning a bounded
/// low-priority speculative buffer disjoint from the LFU arena.
pub(crate) struct PrefetchWorker {
    shared: Arc<PrefetchShared>,
    thread: Option<std::thread::JoinHandle<()>>,
    #[cfg(test)]
    max_ready: usize,
}

impl PrefetchWorker {
    pub(crate) fn new(
        shape: Shape,
        sidecar: Option<Arc<PackCache>>,
        max_ready: usize,
        #[cfg(target_os = "linux")] io_mask: Option<crate::affinity::Mask>,
    ) -> Result<Self> {
        let max_ready = max_ready.clamp(1, MAX_READY_SLOTS);
        let shared = Arc::new(PrefetchShared {
            state: Mutex::new(PrefetchState {
                stop: false,
                generation: 0,
                queue: VecDeque::with_capacity(MAX_QUEUE),
                active: None,
                ready: VecDeque::with_capacity(max_ready),
                held: 0,
            }),
            cv: Condvar::new(),
            evicted_unused: AtomicU64::new(0),
            #[cfg(test)]
            peak_live: std::sync::atomic::AtomicUsize::new(0),
        });
        let worker_shared = shared.clone();
        let thread = std::thread::Builder::new()
            .name("nano-oracle".into())
            .spawn(move || {
                #[cfg(target_os = "linux")]
                if let Some(mask) = io_mask {
                    let _ = mask.pin();
                }
                #[cfg(target_os = "linux")]
                let mut ring = io_uring::IoUring::new(64).ok();
                loop {
                    let (job, gen) = {
                        let mut guard = match worker_shared.state.lock() {
                            Ok(g) => g,
                            Err(_) => return,
                        };
                        while !guard.stop && guard.queue.is_empty() {
                            guard = match worker_shared.cv.wait(guard) {
                                Ok(g) => g,
                                Err(_) => return,
                            };
                        }
                        if guard.stop {
                            return;
                        }
                        let Some(job) = guard.queue.pop_front() else {
                            continue;
                        };
                        let gen = guard.generation;
                        guard.active = Some(job.key);
                        (job, gen)
                    };
                    #[cfg(target_os = "linux")]
                    let loaded = crate::cache::load_with_ring(
                        job.key,
                        &job.expert,
                        shape,
                        sidecar.as_deref(),
                        &mut ring,
                    );
                    #[cfg(not(target_os = "linux"))]
                    let loaded =
                        crate::cache::load_hint(job.key, &job.expert, shape, sidecar.as_deref());
                    let mut guard = match worker_shared.state.lock() {
                        Ok(g) => g,
                        Err(_) => return,
                    };
                    guard.active = None;
                    if !guard.stop && guard.generation == gen {
                        if let Ok(image) = loaded {
                            if !guard.ready.iter().any(|(k, _)| *k == job.key) {
                                let cap = max_ready.saturating_sub(guard.held);
                                while guard.ready.len() >= cap && !guard.ready.is_empty() {
                                    guard.ready.pop_front();
                                    worker_shared.evicted_unused.fetch_add(1, Ordering::Relaxed);
                                }
                                if cap > 0 {
                                    guard.ready.push_back((job.key, image));
                                    #[cfg(test)]
                                    worker_shared.peak_live.fetch_max(
                                        guard.ready.len() + guard.held,
                                        Ordering::Relaxed,
                                    );
                                } else {
                                    // All permits are held by the consumer awaiting admission;
                                    // drop this speculative image rather than exceeding max_ready.
                                    worker_shared.evicted_unused.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        }
                    }
                    worker_shared.cv.notify_all();
                }
            })
            .map_err(|e| e.to_string())?;
        Ok(Self {
            shared,
            thread: Some(thread),
            #[cfg(test)]
            max_ready,
        })
    }

    #[cfg(test)]
    pub(crate) fn max_ready(&self) -> usize {
        self.max_ready
    }

    #[cfg(test)]
    pub(crate) fn wait_idle(&self) {
        if let Ok(guard) = self.shared.state.lock() {
            drop(self.shared.cv.wait_while(guard, |s| {
                !s.stop && (!s.queue.is_empty() || s.active.is_some())
            }));
        }
    }

    /// Non-blocking enqueue. Skips keys already queued, active, or ready,
    /// and drops excess jobs when the queue is full. Returns count enqueued.
    pub(crate) fn enqueue(&self, jobs: impl IntoIterator<Item = PrefetchJob>) -> u64 {
        let Ok(mut guard) = self.shared.state.lock() else {
            return 0;
        };
        if guard.stop {
            return 0;
        }
        let mut pushed = 0u64;
        for job in jobs {
            if guard.queue.len() >= MAX_QUEUE {
                break;
            }
            if guard.active == Some(job.key)
                || guard.ready.iter().any(|(k, _)| *k == job.key)
                || guard.queue.iter().any(|j| j.key == job.key)
            {
                continue;
            }
            guard.queue.push_back(job);
            pushed += 1;
        }
        if pushed > 0 {
            self.shared.cv.notify_one();
        }
        pushed
    }

    #[cfg(test)]
    pub(crate) fn peak_live(&self) -> usize {
        self.shared.peak_live.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub(crate) fn live_counts(&self) -> (usize, usize) {
        let guard = self.shared.state.lock().unwrap();
        (guard.ready.len(), guard.held)
    }

    /// Retrieve a ready speculative image for `key`, or wait if `key` is the
    /// single expert currently in-flight on the worker (avoiding duplicate SSD
    /// reads). Cancels `key` if it is merely queued and not yet started.
    /// Holds the `max_ready` permit until the returned `HeldImage` drops.
    pub(crate) fn take_or_wait(&self, key: usize) -> Option<HeldImage> {
        let mut guard = self.shared.state.lock().ok()?;
        if let Some(pos) = guard.ready.iter().position(|(k, _)| *k == key) {
            let (_, img) = guard.ready.remove(pos)?;
            guard.held += 1;
            #[cfg(test)]
            self.shared
                .peak_live
                .fetch_max(guard.ready.len() + guard.held, Ordering::Relaxed);
            return Some(HeldImage {
                shared: self.shared.clone(),
                image: Some(img),
            });
        }
        if let Some(pos) = guard.queue.iter().position(|j| j.key == key) {
            guard.queue.remove(pos);
            return None;
        }
        if guard.active == Some(key) {
            guard = self
                .shared
                .cv
                .wait_while(guard, |s| !s.stop && s.active == Some(key))
                .ok()?;
            if let Some(pos) = guard.ready.iter().position(|(k, _)| *k == key) {
                let (_, img) = guard.ready.remove(pos)?;
                guard.held += 1;
                #[cfg(test)]
                self.shared
                    .peak_live
                    .fetch_max(guard.ready.len() + guard.held, Ordering::Relaxed);
                return Some(HeldImage {
                    shared: self.shared.clone(),
                    image: Some(img),
                });
            }
        }
        None
    }

    /// Drop all queued and ready speculative entries (e.g. under KV memory pressure).
    pub(crate) fn clear(&self) {
        if let Ok(mut guard) = self.shared.state.lock() {
            guard.generation = guard.generation.wrapping_add(1);
            guard.queue.clear();
            let dropped = guard.ready.len() as u64;
            guard.ready.clear();
            if dropped > 0 {
                self.shared
                    .evicted_unused
                    .fetch_add(dropped, Ordering::Relaxed);
            }
        }
    }

    pub(crate) fn take_evicted_unused(&self) -> u64 {
        self.shared.evicted_unused.swap(0, Ordering::Relaxed)
    }

    pub(crate) fn peek_evicted_unused(&self) -> u64 {
        self.shared.evicted_unused.load(Ordering::Relaxed)
    }
}

impl Drop for PrefetchWorker {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.shared.state.lock() {
            guard.stop = true;
            guard.queue.clear();
            guard.ready.clear();
            self.shared.cv.notify_all();
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Bundle attached as `Option<Box<OracleRuntime>>` inside `Cache` so disabled
/// runs carry only one null pointer and zero thread/memory overhead.
pub(crate) struct OracleRuntime {
    pub mode: Mode,
    pub oracle: Oracle,
    pub worker: Option<PrefetchWorker>,
    // Fixed inline prediction buffer avoids heap allocation on the hot path.
    pub preds: [Prediction; 16],
}

impl OracleRuntime {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        mode: Mode,
        horizon: usize,
        shape: Shape,
        moe_blocks: &[usize],
        sidecar: Option<Arc<PackCache>>,
        max_ready: usize,
        with_worker: bool,
        #[cfg(target_os = "linux")] io_mask: Option<crate::affinity::Mask>,
    ) -> Result<Self> {
        let oracle = Oracle::new(moe_blocks, shape.experts, horizon)?;
        let worker = if with_worker {
            Some(PrefetchWorker::new(
                shape,
                sidecar,
                max_ready,
                #[cfg(target_os = "linux")]
                io_mask,
            )?)
        } else {
            None
        };
        Ok(Self {
            mode,
            oracle,
            worker,
            preds: [Prediction::default(); 16],
        })
    }

    pub(crate) fn fill_predictions_begin(
        &mut self,
        tokens: &[u32],
        is_resident: impl Fn(usize, usize) -> bool,
    ) -> usize {
        self.oracle.begin_step(tokens, is_resident, &mut self.preds)
    }

    pub(crate) fn fill_predictions_after_route(
        &mut self,
        block: usize,
        ids: &[usize],
        is_resident: impl Fn(usize, usize) -> bool,
    ) -> usize {
        self.oracle
            .observe_and_predict(block, ids, is_resident, &mut self.preds)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::{Source, Span};
    use std::io::Write;

    #[test]
    fn parses_mode_and_horizon() {
        assert!(parse_mode(Err(std::env::VarError::NotPresent)).unwrap() == Mode::Off);
        for (v, expected) in [
            ("", Mode::Off),
            ("off", Mode::Off),
            ("OFF", Mode::Off),
            ("auto", Mode::Auto),
            (" Auto ", Mode::Auto),
            ("on", Mode::On),
            (" ON ", Mode::On),
        ] {
            assert!(parse_mode(Ok(v.into())).unwrap() == expected, "{v:?}");
        }
        assert!(parse_mode(Ok("invalid".into())).is_err());

        assert_eq!(
            parse_horizon(Err(std::env::VarError::NotPresent)).unwrap(),
            DEFAULT_HORIZON
        );
        assert_eq!(parse_horizon(Ok("".into())).unwrap(), DEFAULT_HORIZON);
        for h in 1..=4 {
            assert_eq!(parse_horizon(Ok(format!(" {h} "))).unwrap(), h);
        }
        for bad in ["0", "5", "-1", "abc", "0x2"] {
            assert!(parse_horizon(Ok(bad.into())).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn bounded_memory_under_4mib_for_nano_max_horizon() {
        let moe_blocks: Vec<usize> = (0..28).collect();
        let oracle = Oracle::new(&moe_blocks, 512, MAX_HORIZON).unwrap();
        let bytes = oracle.memory_bytes();
        assert_eq!(bytes, Oracle::estimate_bytes(28, 512, MAX_HORIZON));
        assert!(
            bytes < 4 * 1024 * 1024,
            "oracle memory {bytes} bytes must stay < 4 MiB"
        );
        let tables_only = reserved_bytes(crate::NANO, 28, MAX_HORIZON, 16, false);
        assert_eq!(tables_only, bytes as u64);
        let with_worker = reserved_bytes(crate::NANO, 28, MAX_HORIZON, 16, true);
        let stride = (crate::NANO.latent * crate::NANO.hidden / 32 * 34) as u64;
        assert!(with_worker >= bytes as u64 + 16 * stride + 3 * stride);
    }

    #[test]
    fn learns_cross_layer_transitions_and_decays() {
        let moe_blocks = [1, 3, 5, 7];
        let mut oracle = Oracle::new(&moe_blocks, 16, 2).unwrap();
        let mut preds = [Prediction::default(); 16];

        // First observation learns 1 -> 3 (experts 2,3 -> 8,9) and 1 -> 5 (-> 12,13).
        oracle.begin_step(&[42], |_, _| false, &mut preds);
        assert_eq!(
            oracle.observe_and_predict(1, &[2, 3], |_, _| false, &mut preds),
            0
        );
        assert_eq!(
            oracle.observe_and_predict(3, &[8, 9], |_, _| false, &mut preds),
            0
        );
        assert_eq!(
            oracle.observe_and_predict(5, &[12, 13], |_, _| false, &mut preds),
            0
        );

        // Second step: begin_step predicts token-hot experts for token 42;
        // after layer 1 routes [2, 3], oracle predicts layer 3 -> [8, 9] and layer 5 -> [12, 13].
        let n_pre = oracle.begin_step(&[42], |_, _| false, &mut preds);
        assert!(n_pre >= 4);
        assert!(preds[..n_pre].iter().any(|p| p.block == 1 && p.expert == 2));

        // Skip resident expert 8 -> only cold expert 9 should be predicted for block 3.
        let n = oracle.observe_and_predict(1, &[2, 3], |b, e| b == 3 && e == 8, &mut preds);
        let p3: Vec<_> = preds[..n].iter().filter(|p| p.block == 3).collect();
        let p5: Vec<_> = preds[..n].iter().filter(|p| p.block == 5).collect();
        assert_eq!(p3.len(), 1);
        assert_eq!(p3[0].expert, 9);
        assert!((p3[0].score - 1.0).abs() < 1e-6);
        assert_eq!(p5.len(), 2);
        assert!(p5.iter().any(|p| p.expert == 12));
        assert!(p5.iter().any(|p| p.expert == 13));

        // Shift regime repeatedly so old transitions decay away and new experts win.
        for _ in 0..8 {
            oracle.begin_step(&[99], |_, _| false, &mut preds);
            oracle.observe_and_predict(1, &[2, 3], |_, _| false, &mut preds);
            oracle.observe_and_predict(3, &[14, 15], |_, _| false, &mut preds);
        }
        oracle.begin_step(&[99], |_, _| false, &mut preds);
        let n = oracle.observe_and_predict(1, &[2, 3], |_, _| false, &mut preds);
        let top: Vec<_> = preds[..n]
            .iter()
            .filter(|p| p.block == 3)
            .map(|p| p.expert)
            .collect();
        assert!(top.contains(&14) && top.contains(&15), "got {top:?}");
        assert!(preds[..n]
            .iter()
            .filter(|p| p.block == 3)
            .take(2)
            .all(|p| p.expert == 14 || p.expert == 15));
    }

    #[test]
    fn stq_advised_ring_tracks_hits_and_evictions() {
        let mut oracle = Oracle::new(&[0, 1], 16, 1).unwrap();
        let (added, ev) = oracle.record_stq_advised(0, 3);
        assert!(added && ev == 0);
        assert_eq!(oracle.record_stq_advised(0, 3), (false, 0));
        assert_eq!(oracle.claim_stq_hits(0, &[3, 3, 4]), 1);
        assert_eq!(oracle.claim_stq_hits(0, &[3]), 0);

        let mut evicted_total = 0;
        for i in 0..(MAX_ADVISED + 5) {
            let (_, ev) = oracle.record_stq_advised(i / 16, i % 16);
            evicted_total += ev;
        }
        assert!(evicted_total >= 5, "evicted_total={evicted_total}");
    }

    #[test]
    fn prefetch_worker_coalesces_evicts_unused_and_respects_bound() {
        let shape = Shape {
            latent: 32,
            hidden: 32,
            experts: 16,
            ..crate::NANO
        };
        let stride = shape.latent * shape.hidden / 32 * 34;
        let half = stride / 2;
        let mut file = tempfile::NamedTempFile::new().unwrap();
        for i in 0..8usize {
            let mut bytes = vec![0u8; stride];
            for block in bytes.as_chunks_mut::<17>().0 {
                block[0] = 120;
                block[1..].fill(0x11 * (1 + i as u8));
            }
            file.write_all(&bytes).unwrap();
        }
        file.as_file().sync_data().unwrap();
        let src = Source::open(file.path()).unwrap();
        let make_expert = |i: usize| {
            Expert([
                (Span::new(&src, (i * stride) as u64, half).unwrap(), None),
                (
                    Span::new(&src, (i * stride + half) as u64, half).unwrap(),
                    None,
                ),
            ])
        };
        let worker = PrefetchWorker::new(
            shape,
            None,
            2,
            #[cfg(target_os = "linux")]
            None,
        )
        .unwrap();
        assert_eq!(worker.max_ready(), 2);

        // Enqueue 4 distinct experts into a 2-slot buffer -> at least 2 evicted unused.
        let enq = worker.enqueue((0..4).map(|i| PrefetchJob {
            key: i,
            expert: make_expert(i),
        }));
        assert_eq!(enq, 4);
        // Duplicate key is skipped.
        assert_eq!(
            worker.enqueue([PrefetchJob {
                key: 3,
                expert: make_expert(3),
            }]),
            0
        );
        // Wait until all 4 complete and at least 2 oldest speculative entries are evicted.
        worker.wait_idle();
        assert!(worker.take_evicted_unused() >= 2);
        // Ready retrieval returns exact converted bytes.
        assert_eq!(
            worker.enqueue([PrefetchJob {
                key: 5,
                expert: make_expert(5),
            }]),
            1
        );
        worker.wait_idle();
        match worker.take_or_wait(5) {
            Some(held) => held.consume(|img| match img {
                Image::Converted(bytes) => assert_eq!(bytes, make_expert(5).load(shape).unwrap()),
                _ => panic!("expected converted image for key 5"),
            }),
            None => panic!("expected prefetched image for key 5"),
        }
        assert_eq!(worker.live_counts().1, 0);
        assert!(worker.peak_live() <= 2);
        worker.clear();
        assert_eq!(worker.live_counts(), (0, 0));
    }

    #[test]
    fn max_ready_one_bounds_ready_plus_held_across_many_experts() {
        let shape = Shape {
            latent: 32,
            hidden: 32,
            experts: 16,
            ..crate::NANO
        };
        let stride = shape.latent * shape.hidden / 32 * 34;
        let half = stride / 2;
        let mut file = tempfile::NamedTempFile::new().unwrap();
        for i in 0..8usize {
            let mut bytes = vec![0u8; stride];
            for block in bytes.as_chunks_mut::<17>().0 {
                block[0] = 120;
                block[1..].fill(0x11 * (1 + i as u8));
            }
            file.write_all(&bytes).unwrap();
        }
        file.as_file().sync_data().unwrap();
        let src = Source::open(file.path()).unwrap();
        let make_expert = |i: usize| {
            Expert([
                (Span::new(&src, (i * stride) as u64, half).unwrap(), None),
                (
                    Span::new(&src, (i * stride + half) as u64, half).unwrap(),
                    None,
                ),
            ])
        };
        let worker = PrefetchWorker::new(
            shape,
            None,
            1,
            #[cfg(target_os = "linux")]
            None,
        )
        .unwrap();
        assert_eq!(worker.max_ready(), 1);

        // First fill the sole slot with key 0 and hold it across 5 more speculative completions.
        assert_eq!(
            worker.enqueue([PrefetchJob {
                key: 0,
                expert: make_expert(0),
            }]),
            1
        );
        worker.wait_idle();
        assert_eq!(worker.live_counts(), (1, 0));
        let held = worker.take_or_wait(0).expect("key 0 ready");
        assert_eq!(worker.live_counts(), (0, 1));

        // While key 0 is held awaiting admission, enqueue 5 more experts.
        // The worker must drop them instead of exceeding `max_ready == 1`.
        assert_eq!(
            worker.enqueue((1..6).map(|i| PrefetchJob {
                key: i,
                expert: make_expert(i),
            })),
            5
        );
        worker.wait_idle();
        assert_eq!(worker.live_counts(), (0, 1));
        assert_eq!(worker.peak_live(), 1);
        assert_eq!(worker.take_evicted_unused(), 5);

        // Verify the held image is bit-exact and releases the permit cleanly.
        held.consume(|img| match img {
            Image::Converted(bytes) => assert_eq!(bytes, make_expert(0).load(shape).unwrap()),
            _ => panic!("expected converted image for key 0"),
        });
        assert_eq!(worker.live_counts(), (0, 0));

        // After release, the worker can buffer another demanded expert normally.
        assert_eq!(
            worker.enqueue([PrefetchJob {
                key: 6,
                expert: make_expert(6),
            }]),
            1
        );
        worker.wait_idle();
        assert_eq!(worker.live_counts(), (1, 0));
        assert_eq!(worker.peak_live(), 1);
        let held6 = worker.take_or_wait(6).expect("key 6 ready");
        held6.consume(|img| match img {
            Image::Converted(bytes) => assert_eq!(bytes, make_expert(6).load(shape).unwrap()),
            _ => panic!("expected converted image for key 6"),
        });
        assert_eq!(worker.live_counts(), (0, 0));
        assert_eq!(worker.peak_live(), 1);
    }
}
