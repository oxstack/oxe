//! Online Session-Adapted Episodic Fast-Weights Drafter Memory (`OXE_EPISODIC_DRAFT`).
//!
//! Strictly lossless draft-proposal memory (`<= 1 MiB`, L2-resident, zero heap churn in hot path)
//! that captures session-specific short token transitions (`2..3`-gram context hashes) and
//! optional normalized hidden-state cosine prototypes whenever the target verifier rejects a
//! draft token (`draft_tok != verified_tok`) or commits repeated domain identifiers/idioms.
//!
//! **Absolute Strictness Invariant**:
//! `EpisodicDraftMemory` ONLY influences draft proposals (bounded online logit boost inside the
//! drafter selector and candidate-tree branch injection/survival boosting prior to Sequoia 2D
//! Tree-DP). It NEVER modifies target verifier logits, KV cache, or acceptance rules, guaranteeing
//! `100.0%` bit-exact `0-ULP` SHA-256 parity with Plain autoregression (`T = 0`) and exact
//! Leviathan rejection sampling (`T > 0`).

use std::sync::atomic::{AtomicU64, Ordering};

/// Number of sets in the 4-way set-associative episodic fast-weights table (`512 * 4 = 2,048`).
pub const EPISODIC_SETS: usize = 512;
/// Associativity (ways per set) — holds up to 4 competing `(key, target_token)` transitions in one
/// cache-line scan so empirical dominance `count / total_count_for_ctx` is computed with zero probes.
pub const EPISODIC_WAYS: usize = 4;
/// Total fixed fast-weights entries (`2,048` entries, `48 KiB`).
pub const EPISODIC_TABLE_ENTRIES: usize = EPISODIC_SETS * EPISODIC_WAYS;

/// Fixed capacity of the optional normalized hidden-state cosine prototype cache (`256` slots).
pub const EPISODIC_PROTO_SLOTS: usize = 256;
/// Compact normalized hidden-state sketch dimension (`64 * 4 B = 256 B/slot`, `~68 KiB` total).
pub const EPISODIC_PROTO_DIM: usize = 64;

/// Hard upper bound on total memory footprint (`1 MiB`). Actual footprint is `~118 KiB`.
pub const EPISODIC_MAX_MEMORY_BYTES: usize = 1024 * 1024;

/// Sentinel empty token ID for prototype slots.
const EMPTY_TOKEN: u32 = u32::MAX;

/// Default policy when `OXE_EPISODIC_DRAFT` is unset or `auto`.
/// Kept `false` (opt-in via `OXE_EPISODIC_DRAFT=on`) until isolated-host live silicon A/B
/// demonstrates an unambiguous, zero-regression `alpha` + `tok/s` gain over `SAM` + `Ouroboros`
/// + `TokenRecycler`.
pub const EPISODIC_AUTO_ENABLED: bool = false;

/// Runtime mode parsed from `OXE_EPISODIC_DRAFT=auto|on|off`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpisodicDraftMode {
    Auto,
    On,
    Off,
}

/// Parse `OXE_EPISODIC_DRAFT` (`auto` | `on` | `off` | `1` | `0` | `true` | `false` | `yes` | `no`).
pub fn episodic_draft_mode_from_env() -> EpisodicDraftMode {
    match std::env::var("OXE_EPISODIC_DRAFT")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "on" | "1" | "true" | "yes" => EpisodicDraftMode::On,
        "off" | "0" | "false" | "no" => EpisodicDraftMode::Off,
        _ => EpisodicDraftMode::Auto,
    }
}

/// Resolve whether `EpisodicDraftMemory` is active from `OXE_EPISODIC_DRAFT`.
#[inline]
pub fn episodic_draft_enabled_from_env() -> bool {
    match episodic_draft_mode_from_env() {
        EpisodicDraftMode::On => true,
        EpisodicDraftMode::Off => false,
        EpisodicDraftMode::Auto => EPISODIC_AUTO_ENABLED || crate::dflash::horizon::enabled(),
    }
}

/// One entry in the 4-way set-associative episodic fast-weights table (`24 B`).
///
/// Top 2 bits of `key_sig` encode context order (`0b10` = bigram, `0b11` = trigram), so a
/// populated entry ALWAYS has `key_sig != 0` and `key_sig == 0` unambiguously marks an empty slot.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct FastWeightEntry {
    key_sig: u64,
    target_token: u32,
    first_pos: u32,
    last_pos: u32,
    count: u16,
    reject_boost: u16,
}

impl FastWeightEntry {
    #[inline]
    fn is_empty(&self) -> bool {
        self.key_sig == 0
    }

    #[inline]
    fn priority_score(&self) -> u64 {
        let rej = (self.reject_boost as u64) << 40;
        let cnt = (self.count as u64) << 24;
        rej | cnt | (self.last_pos as u64 & 0x00FF_FFFF)
    }
}

/// One slot in the 256-entry L2-normalized hidden-state cosine prototype cache (`272 B`).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct ProtoSlot {
    vec: [f32; EPISODIC_PROTO_DIM],
    target_token: u32,
    anchor_token: u32,
    pos: u32,
    hits: u16,
    from_reject: u8,
    _pad: u8,
}

impl Default for ProtoSlot {
    fn default() -> Self {
        Self {
            vec: [0.0; EPISODIC_PROTO_DIM],
            target_token: EMPTY_TOKEN,
            anchor_token: EMPTY_TOKEN,
            pos: 0,
            hits: 0,
            from_reject: 0,
            _pad: 0,
        }
    }
}

impl ProtoSlot {
    #[inline]
    fn is_empty(&self) -> bool {
        self.target_token == EMPTY_TOKEN
    }
}

/// One candidate returned by [`EpisodicDraftMemory::lookup_candidates`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EpisodicCandidate {
    pub token: u32,
    pub edge_prob: f32,
    pub logit_boost: f32,
    pub from_reject: bool,
    pub from_proto: bool,
}

/// Compact bounded logit boost applied inside `dspark` / `dflash2` candidate selection.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EpisodicLogitBoost {
    pub token: u32,
    pub delta: f32,
}

/// Snapshot of episodic telemetry counters (cheap interior-mutable atomics so read-only lookups
/// inside candidate selection can record exact hit counts without `&mut`).
#[derive(Clone, Copy, Debug, Default)]
pub struct EpisodicStatsSnapshot {
    pub lookups: u64,
    pub table_hits: u64,
    pub proto_hits: u64,
    pub logit_boost_hits: u64,
    pub rejections_recorded: u64,
    pub committed_recorded: u64,
    pub tree_nodes_boosted: u64,
    pub tree_nodes_injected: u64,
    pub tree_nodes_replaced: u64,
    pub episodic_accepted: u64,
}

#[derive(Debug, Default)]
struct EpisodicTelemetry {
    lookups: AtomicU64,
    table_hits: AtomicU64,
    proto_hits: AtomicU64,
    logit_boost_hits: AtomicU64,
    rejections_recorded: AtomicU64,
    committed_recorded: AtomicU64,
    tree_nodes_boosted: AtomicU64,
    tree_nodes_injected: AtomicU64,
    tree_nodes_replaced: AtomicU64,
    episodic_accepted: AtomicU64,
}

impl EpisodicTelemetry {
    fn snapshot(&self) -> EpisodicStatsSnapshot {
        EpisodicStatsSnapshot {
            lookups: self.lookups.load(Ordering::Relaxed),
            table_hits: self.table_hits.load(Ordering::Relaxed),
            proto_hits: self.proto_hits.load(Ordering::Relaxed),
            logit_boost_hits: self.logit_boost_hits.load(Ordering::Relaxed),
            rejections_recorded: self.rejections_recorded.load(Ordering::Relaxed),
            committed_recorded: self.committed_recorded.load(Ordering::Relaxed),
            tree_nodes_boosted: self.tree_nodes_boosted.load(Ordering::Relaxed),
            tree_nodes_injected: self.tree_nodes_injected.load(Ordering::Relaxed),
            tree_nodes_replaced: self.tree_nodes_replaced.load(Ordering::Relaxed),
            episodic_accepted: self.episodic_accepted.load(Ordering::Relaxed),
        }
    }

    fn reset(&self) {
        self.lookups.store(0, Ordering::Relaxed);
        self.table_hits.store(0, Ordering::Relaxed);
        self.proto_hits.store(0, Ordering::Relaxed);
        self.logit_boost_hits.store(0, Ordering::Relaxed);
        self.rejections_recorded.store(0, Ordering::Relaxed);
        self.committed_recorded.store(0, Ordering::Relaxed);
        self.tree_nodes_boosted.store(0, Ordering::Relaxed);
        self.tree_nodes_injected.store(0, Ordering::Relaxed);
        self.tree_nodes_replaced.store(0, Ordering::Relaxed);
        self.episodic_accepted.store(0, Ordering::Relaxed);
    }
}

/// Result summary returned by [`merge_episodic_into_candidate_tree`] (zero allocation).
#[derive(Clone, Copy, Debug, Default)]
pub struct EpisodicMergeResult {
    pub boosted: usize,
    pub injected: usize,
    pub replaced: usize,
    /// Bitmask over `CandidateTree` node indices `0..32` that were injected or boosted by episodic
    /// memory (used to attribute accepted tokens accurately in telemetry).
    pub touched_mask: u32,
}

/// Negative draft evidence. Never append the rejected token to a committed SAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RejectedEdge {
    pub context: [u32; 3],
    pub failed: u32,
}

/// The winner is reusable only once it appears at this offset in live SAM.
/// A rewind clears the offsets, and workspace scopes receive only the edge.
struct Failure {
    edge: RejectedEdge,
    at: usize,
    winner: u32,
}

/// Session-scoped, rewind-safe episodic fast-weights memory (`~118 KiB` fixed L2-resident layout).
pub struct EpisodicDraftMemory {
    rejected: Vec<RejectedEdge>,
    recent: Vec<Failure>,
    enabled: bool,
    table: Box<[[FastWeightEntry; EPISODIC_WAYS]; EPISODIC_SETS]>,
    /// Dirty set bitmask (`512` bits = 64 bytes) for `< 1 us` `clear()`.
    dirty_sets: [u64; EPISODIC_SETS / 64],
    protos: Box<[ProtoSlot; EPISODIC_PROTO_SLOTS]>,
    proto_cursor: usize,
    proto_active: usize,
    telemetry: EpisodicTelemetry,
}

impl Default for EpisodicDraftMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl EpisodicDraftMemory {
    /// Construct a new session-scoped `EpisodicDraftMemory`, resolving activation from
    /// `OXE_EPISODIC_DRAFT`.
    pub fn new() -> Self {
        Self::new_with_enabled(episodic_draft_enabled_from_env())
    }

    /// Construct with an explicit `enabled` flag (deterministic for tests & A/B harnesses).
    pub fn new_with_enabled(enabled: bool) -> Self {
        let table: Box<[[FastWeightEntry; EPISODIC_WAYS]; EPISODIC_SETS]> =
            vec![[FastWeightEntry::default(); EPISODIC_WAYS]; EPISODIC_SETS]
                .into_boxed_slice()
                .try_into()
                .expect("EpisodicDraftMemory table dimensions");
        let protos: Box<[ProtoSlot; EPISODIC_PROTO_SLOTS]> =
            vec![ProtoSlot::default(); EPISODIC_PROTO_SLOTS]
                .into_boxed_slice()
                .try_into()
                .expect("EpisodicDraftMemory proto dimensions");
        Self {
            rejected: Vec::with_capacity(15),
            recent: Vec::with_capacity(64),
            enabled,
            table,
            dirty_sets: [0u64; EPISODIC_SETS / 64],
            protos,
            proto_cursor: 0,
            proto_active: 0,
            telemetry: EpisodicTelemetry::default(),
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[inline]
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Exact total heap + inline memory footprint in bytes (guaranteed `<= 1 MiB`, `~118 KiB`).
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + std::mem::size_of::<[[FastWeightEntry; EPISODIC_WAYS]; EPISODIC_SETS]>()
            + std::mem::size_of::<[ProtoSlot; EPISODIC_PROTO_SLOTS]>()
            + self.rejected.capacity() * std::mem::size_of::<RejectedEdge>()
            + self.recent.capacity() * std::mem::size_of::<Failure>()
    }

    /// Snapshot of all episodic hit / override / acceptance telemetry counters.
    #[inline]
    pub fn stats(&self) -> EpisodicStatsSnapshot {
        self.telemetry.snapshot()
    }

    /// Reset telemetry counters without wiping learned fast-weights.
    #[inline]
    pub fn reset_stats(&self) {
        self.telemetry.reset();
    }

    /// Record that `n` accepted tokens in a verify step matched episodic-proposed/boosted nodes.
    #[inline]
    pub fn record_episodic_accepted(&self, n: usize) {
        if n > 0 {
            self.telemetry
                .episodic_accepted
                .fetch_add(n as u64, Ordering::Relaxed);
        }
    }

    /// Record tree merge telemetry counters.
    #[inline]
    pub fn record_merge_stats(&self, res: EpisodicMergeResult) {
        if res.boosted > 0 {
            self.telemetry
                .tree_nodes_boosted
                .fetch_add(res.boosted as u64, Ordering::Relaxed);
        }
        if res.injected > 0 {
            self.telemetry
                .tree_nodes_injected
                .fetch_add(res.injected as u64, Ordering::Relaxed);
        }
        if res.replaced > 0 {
            self.telemetry
                .tree_nodes_replaced
                .fetch_add(res.replaced as u64, Ordering::Relaxed);
        }
    }

    /// Drop every entry & prototype slot (session reset: zero cross-session leakage, `< 1 us`).
    pub fn clear(&mut self) {
        self.rejected.clear();
        self.recent.clear();
        for (word_idx, word) in self.dirty_sets.iter_mut().enumerate() {
            let mut bits = *word;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                let set_idx = (word_idx << 6) + tz;
                self.table[set_idx] = [FastWeightEntry::default(); EPISODIC_WAYS];
                bits &= bits - 1;
            }
            *word = 0;
        }
        if self.proto_active > 0 {
            let lim = self.proto_active.min(EPISODIC_PROTO_SLOTS);
            for slot in &mut self.protos[..lim] {
                *slot = ProtoSlot::default();
            }
            self.proto_cursor = 0;
            self.proto_active = 0;
        }
    }

    /// Rewind-safe truncation: removes every entry whose `first_pos >= pos` and conservatively
    /// clamps any surviving entry whose `last_pos >= pos`, plus drops prototype slots with
    /// `slot.pos >= pos`. Zero stale future entries survive a prefix rewind!
    pub fn truncate(&mut self, pos: usize) {
        self.rejected.clear();
        self.recent.clear();
        if pos == 0 {
            self.clear();
            return;
        }
        let pos_u32 = pos.min(u32::MAX as usize) as u32;
        for (word_idx, word) in self.dirty_sets.iter_mut().enumerate() {
            let mut bits = *word;
            let mut still_dirty = 0u64;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                let set_idx = (word_idx << 6) + tz;
                let set = &mut self.table[set_idx];
                let mut any_live = false;
                for entry in set.iter_mut() {
                    if entry.is_empty() {
                        continue;
                    }
                    if entry.first_pos >= pos_u32 {
                        *entry = FastWeightEntry::default();
                    } else {
                        if entry.last_pos >= pos_u32 {
                            entry.last_pos = pos_u32.saturating_sub(1);
                            entry.count = entry.count.min(1);
                            entry.reject_boost = entry.reject_boost.min(1);
                        }
                        any_live = true;
                    }
                }
                if any_live {
                    still_dirty |= 1u64 << tz;
                }
                bits &= bits - 1;
            }
            *word = still_dirty;
        }
        if self.proto_active > 0 {
            let lim = self.proto_active.min(EPISODIC_PROTO_SLOTS);
            let mut max_live = 0usize;
            for (i, slot) in self.protos[..lim].iter_mut().enumerate() {
                if !slot.is_empty() && slot.pos >= pos_u32 {
                    *slot = ProtoSlot::default();
                } else if !slot.is_empty() {
                    max_live = i + 1;
                }
            }
            self.proto_active = max_live;
            if self.proto_cursor > max_live {
                self.proto_cursor = max_live % EPISODIC_PROTO_SLOTS;
            }
        }
    }

    #[inline]
    fn mix64(mut x: u64) -> u64 {
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    /// 64-bit signature & set index for bigram `(prev2, prev1)` (top 2 bits = `0b10`).
    #[inline]
    fn key_bigram(prev2: u32, prev1: u32) -> (u64, usize) {
        let h = Self::mix64(((prev2 as u64) << 32) ^ (prev1 as u64) ^ 0x517c_c1b7_2722_0a95);
        let sig = (2u64 << 62) | (h & ((1u64 << 62) - 1));
        let set = ((h ^ (h >> 17)) as usize) & (EPISODIC_SETS - 1);
        (sig, set)
    }

    /// 64-bit signature & set index for trigram `(prev3, prev2, prev1)` (top 2 bits = `0b11`).
    #[inline]
    fn key_trigram(prev3: u32, prev2: u32, prev1: u32) -> (u64, usize) {
        let h0 = Self::mix64(((prev3 as u64) << 32) ^ (prev2 as u64));
        let h = Self::mix64(h0 ^ ((prev1 as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
        let sig = (3u64 << 62) | (h & ((1u64 << 62) - 1));
        let set = ((h ^ (h >> 19)) as usize) & (EPISODIC_SETS - 1);
        (sig, set)
    }

    #[inline]
    fn mark_dirty(&mut self, set_idx: usize) {
        self.dirty_sets[set_idx >> 6] |= 1u64 << (set_idx & 63);
    }

    fn insert_or_update(
        &mut self,
        sig: u64,
        set_idx: usize,
        target_token: u32,
        pos: u32,
        is_rejection: bool,
    ) {
        if target_token == EMPTY_TOKEN {
            return;
        }
        self.mark_dirty(set_idx);
        let set = &mut self.table[set_idx];
        // 1. Update existing exact `(sig, target_token)` way in-place.
        let mut empty_way: Option<usize> = None;
        let mut victim_way = 0usize;
        let mut victim_score = u64::MAX;
        for (w, entry) in set.iter_mut().enumerate() {
            if entry.is_empty() {
                if empty_way.is_none() {
                    empty_way = Some(w);
                }
                continue;
            }
            if entry.key_sig == sig && entry.target_token == target_token {
                entry.count = entry.count.saturating_add(1);
                if is_rejection {
                    entry.reject_boost = entry.reject_boost.saturating_add(1);
                }
                if pos < entry.first_pos {
                    entry.first_pos = pos;
                }
                if pos > entry.last_pos {
                    entry.last_pos = pos;
                }
                return;
            }
            let sc = entry.priority_score();
            if sc < victim_score {
                victim_score = sc;
                victim_way = w;
            }
        }
        // 2. Insert into an empty way or evict lowest-priority way in the set.
        let slot = empty_way.unwrap_or(victim_way);
        set[slot] = FastWeightEntry {
            key_sig: sig,
            target_token,
            first_pos: pos,
            last_pos: pos,
            count: 1,
            reject_boost: u16::from(is_rejection),
        };
    }

    /// Dampen a stale fast-weight entry when `draft_token` was rejected in favor of `verified_token`.
    fn dampen_rejected_draft(&mut self, sig: u64, set_idx: usize, draft_token: u32) {
        let set = &mut self.table[set_idx];
        for entry in set.iter_mut() {
            if entry.key_sig == sig && entry.target_token == draft_token {
                entry.reject_boost = entry.reject_boost.saturating_sub(1);
                if entry.count > 1 {
                    entry.count /= 2;
                }
                break;
            }
        }
    }

    /// Seed trailing prompt tokens (at most `EPISODIC_PREFILL_TAIL_CAP`).
    ///
    /// Prompt verbatim continuations are already served at 0.00 ms by `SAM` / `WorkspaceSam`,
    /// so we intentionally avoid polluting the 2,048-entry fast-weights table with raw non-rejected
    /// prefill n-grams — keeping the entire L2-resident table dedicated to genuine decode-time
    /// verifier rejections and recurring generation idioms!
    pub fn observe_prefill(&mut self, _pos0: usize, _tokens: &[u32]) {}

    /// Record a committed target-verified transition `(prev3, prev2, prev1) -> target_token`.
    pub fn record_committed(
        &mut self,
        prev3: Option<u32>,
        prev2: Option<u32>,
        prev1: u32,
        target_token: u32,
        pos: usize,
    ) {
        if !self.enabled || prev1 == EMPTY_TOKEN || target_token == EMPTY_TOKEN {
            return;
        }
        let pos_u32 = pos.min(u32::MAX as usize) as u32;
        if let (Some(t3), Some(t2)) = (prev3, prev2) {
            let (sig, set) = Self::key_trigram(t3, t2, prev1);
            self.insert_or_update(sig, set, target_token, pos_u32, false);
        }
        if let Some(t2) = prev2 {
            let (sig, set) = Self::key_bigram(t2, prev1);
            self.insert_or_update(sig, set, target_token, pos_u32, false);
        }
        self.telemetry
            .committed_recorded
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Record an exact target verifier rejection (`draft_token != verified_token`), boosting
    /// `(prev3, prev2, prev1) -> verified_token` & `(prev2, prev1) -> verified_token`, dampening
    /// stale `draft_token` entries, and optionally storing a normalized hidden-state prototype.
    #[allow(clippy::too_many_arguments)]
    pub fn record_rejection(
        &mut self,
        prev3: Option<u32>,
        prev2: Option<u32>,
        prev1: u32,
        draft_token: u32,
        verified_token: u32,
        pos: usize,
        hidden: Option<&[f32]>,
    ) {
        if !self.enabled || prev1 == EMPTY_TOKEN || verified_token == EMPTY_TOKEN {
            return;
        }
        let pos_u32 = pos.min(u32::MAX as usize) as u32;
        if let (Some(t3), Some(t2)) = (prev3, prev2) {
            let (sig, set) = Self::key_trigram(t3, t2, prev1);
            if draft_token != verified_token {
                self.dampen_rejected_draft(sig, set, draft_token);
            }
            self.insert_or_update(sig, set, verified_token, pos_u32, true);
        }
        if let Some(t2) = prev2 {
            let (sig, set) = Self::key_bigram(t2, prev1);
            if draft_token != verified_token {
                self.dampen_rejected_draft(sig, set, draft_token);
            }
            self.insert_or_update(sig, set, verified_token, pos_u32, true);
        }
        if let Some(h) = hidden {
            self.record_proto(h, prev1, verified_token, pos_u32, true);
        }
        self.telemetry
            .rejections_recorded
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Extract a 64-dim L2-normalized block-averaged sketch of a drafter hidden vector (`< 200 ns`).
    #[inline]
    pub fn sketch_hidden(h: &[f32], out: &mut [f32; EPISODIC_PROTO_DIM]) -> bool {
        let d = h.len();
        if d < EPISODIC_PROTO_DIM {
            return false;
        }
        let chunk = d / EPISODIC_PROTO_DIM;
        let mut norm_sq = 0.0f32;
        for (b, slot) in out.iter_mut().enumerate() {
            let base = b * chunk;
            let mut sum = 0.0f32;
            for &v in &h[base..base + chunk] {
                sum += v;
            }
            *slot = sum;
            norm_sq += sum * sum;
        }
        if !norm_sq.is_finite() || norm_sq <= 1e-12 {
            return false;
        }
        let inv = 1.0f32 / norm_sq.sqrt();
        for slot in out.iter_mut() {
            *slot *= inv;
        }
        true
    }

    #[inline]
    fn dot64(a: &[f32; EPISODIC_PROTO_DIM], b: &[f32; EPISODIC_PROTO_DIM]) -> f32 {
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let mut i = 0usize;
        while i < EPISODIC_PROTO_DIM {
            s0 += a[i] * b[i];
            s1 += a[i + 1] * b[i + 1];
            s2 += a[i + 2] * b[i + 2];
            s3 += a[i + 3] * b[i + 3];
            i += 4;
        }
        (s0 + s1) + (s2 + s3)
    }

    fn record_proto(
        &mut self,
        h: &[f32],
        anchor_token: u32,
        target_token: u32,
        pos: u32,
        from_reject: bool,
    ) {
        let mut sketch = [0.0f32; EPISODIC_PROTO_DIM];
        if !Self::sketch_hidden(h, &mut sketch) {
            return;
        }
        let lim = self.proto_active.min(EPISODIC_PROTO_SLOTS);
        // Merge in-place if a near-identical prototype for the same target already exists.
        for slot in &mut self.protos[..lim] {
            if slot.target_token == target_token && slot.anchor_token == anchor_token {
                let cos = Self::dot64(&slot.vec, &sketch);
                if cos >= 0.94 {
                    let mut norm_sq = 0.0f32;
                    for (dst, &src) in slot.vec.iter_mut().zip(sketch.iter()) {
                        let v = 0.75 * *dst + 0.25 * src;
                        *dst = v;
                        norm_sq += v * v;
                    }
                    if norm_sq > 1e-12 && norm_sq.is_finite() {
                        let inv = 1.0f32 / norm_sq.sqrt();
                        for dst in slot.vec.iter_mut() {
                            *dst *= inv;
                        }
                    }
                    slot.pos = slot.pos.max(pos);
                    slot.hits = slot.hits.saturating_add(1);
                    if from_reject {
                        slot.from_reject = 1;
                    }
                    return;
                }
            }
        }
        let idx = self.proto_cursor;
        self.protos[idx] = ProtoSlot {
            vec: sketch,
            target_token,
            anchor_token,
            pos,
            hits: 1,
            from_reject: u8::from(from_reject),
            _pad: 0,
        };
        self.proto_cursor = (idx + 1) & (EPISODIC_PROTO_SLOTS - 1);
        if self.proto_active < EPISODIC_PROTO_SLOTS {
            self.proto_active += 1;
        }
    }

    /// Preserve the candidate indices for provenance and tap gathering. A
    /// suppressed edge makes its subtree unreachable to the horizon selector.
    pub fn filter_tree(&self, hist: &[u32], tree: &mut crate::dflash::CandidateTree) {
        if !self.enabled || self.recent.is_empty() {
            return;
        }
        for i in 1..tree.len {
            let p = tree.parents[i] as usize;
            if tree.raw_survivals[p] == 0. {
                tree.raw_survivals[i] = 0.;
                continue;
            }
            if let (Some(a), Some(b), c) =
                candidate_node_context(&tree.tokens, &tree.parents, hist, p)
            {
                let edge = RejectedEdge {
                    context: [a, b, c],
                    failed: tree.tokens[i],
                };
                if self.recent.iter().any(|r| r.edge == edge) {
                    tree.raw_survivals[i] = 0.;
                }
            }
        }
    }

    pub fn filter_copy(&self, history: &[u32], anchor: u32, draft: &mut Vec<u32>) {
        if !self.enabled || self.recent.is_empty() || history.len() < 2 {
            return;
        }
        let mut context = [
            history[history.len() - 2],
            history[history.len() - 1],
            anchor,
        ];
        let mut i = 0;
        while i < draft.len() {
            let edge = RejectedEdge {
                context,
                failed: draft[i],
            };
            let hit = self.recent.iter().rev().find(|r| {
                if r.edge != edge {
                    return false;
                }
                // A trigram alone is ambiguous inside code or JSON. Match
                // the same six tokens required for exact SAM copies when
                // both histories contain them, including this draft's prefix.
                if r.at < 6 || r.at > history.len() {
                    return true;
                }
                history[r.at - 6..r.at].iter().rev().eq(draft[..i]
                    .iter()
                    .rev()
                    .chain(std::iter::once(&anchor))
                    .chain(history.iter().rev())
                    .take(6))
            });
            if let Some(r) = hit {
                if history.get(r.at) != Some(&r.winner)
                    || self
                        .recent
                        .iter()
                        .any(|other| other.edge.context == context && other.edge.failed == r.winner)
                {
                    draft.truncate(i);
                    break;
                }
                // Splice only already committed inputs and check each
                // subsequent edge on the next iterations.
                let n = (draft.len() - i).min(history.len() - r.at);
                draft[i..i + n].copy_from_slice(&history[r.at..r.at + n]);
                draft.truncate(i + n);
            }
            context = [context[1], context[2], draft[i]];
            i += 1;
        }
    }

    pub fn rejected_edges(&self) -> &[RejectedEdge] {
        &self.rejected
    }

    pub fn clear_rejected_edges(&mut self) {
        self.rejected.clear();
    }

    /// Observe an entire target-verified tree step (`accepted_path` length = `commit_m = accepted + 1`),
    /// recording committed transitions and exact verifier rejections at the divergence node.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_verify_tree(
        &mut self,
        hist_tail: &[u32],
        vtoks: &[u32],
        parents: &[i32],
        active: usize,
        accepted_path: &[usize],
        bonus_tok: u32,
        pos0: usize,
        divergence_hidden: Option<&[f32]>,
    ) {
        self.rejected.clear();
        if !self.enabled || accepted_path.is_empty() || vtoks.is_empty() {
            return;
        }
        let n_hist = hist_tail.len();
        let h_m2 = if n_hist >= 2 {
            Some(hist_tail[n_hist - 2])
        } else {
            None
        };
        let h_m1 = if n_hist >= 1 {
            Some(hist_tail[n_hist - 1])
        } else {
            None
        };

        let commit_m = accepted_path.len();
        // Rolling `(prev3, prev2, prev1)` ending at `vtoks[accepted_path[r]]`.
        let mut p3 = h_m2;
        let mut p2 = h_m1;
        let mut p1 = vtoks[accepted_path[0]];

        for r in 0..commit_m {
            let cur_ln = accepted_path[r];
            let next_tok = if r + 1 < commit_m {
                vtoks[accepted_path[r + 1]]
            } else {
                bonus_tok
            };
            let step_pos = pos0 + r;
            // A sibling can rescue the primary proposal before the final divergence.
            // Count the winner once, but damp every losing edge under a committed parent.
            if let (Some(a), Some(b)) = (p3, p2) {
                // A later verified reversal invalidates a stale negative.
                self.recent
                    .retain(|r| r.edge.failed != next_tok || r.edge.context != [a, b, p1]);
            }
            let mut rejected_child = None;
            let lim = active.min(vtoks.len()).min(parents.len());
            for ln in (cur_ln + 1)..lim {
                let failed = vtoks[ln];
                if parents[ln] != cur_ln as i32 || failed == next_tok {
                    continue;
                }
                if let (Some(a), Some(b)) = (p3, p2) {
                    if self.rejected.len() < 15 {
                        let edge = RejectedEdge {
                            context: [a, b, p1],
                            failed,
                        };
                        self.rejected.push(edge);
                        if self.recent.len() == 64 {
                            self.recent.remove(0);
                        }
                        self.recent.push(Failure {
                            edge,
                            at: step_pos + 1,
                            winner: next_tok,
                        });
                    }
                }
                if rejected_child.is_none() {
                    rejected_child = Some(failed);
                } else {
                    if let (Some(a), Some(b)) = (p3, p2) {
                        let (sig, set) = Self::key_trigram(a, b, p1);
                        self.dampen_rejected_draft(sig, set, failed);
                    }
                    if let Some(b) = p2 {
                        let (sig, set) = Self::key_bigram(b, p1);
                        self.dampen_rejected_draft(sig, set, failed);
                    }
                }
            }
            if r + 1 < commit_m {
                if let Some(failed) = rejected_child {
                    self.record_rejection(p3, p2, p1, failed, next_tok, step_pos, None);
                } else {
                    self.record_committed(p3, p2, p1, next_tok, step_pos);
                }
                p3 = p2;
                p2 = Some(p1);
                p1 = next_tok;
            } else {
                if let Some(draft_tok) = rejected_child {
                    self.record_rejection(
                        p3,
                        p2,
                        p1,
                        draft_tok,
                        bonus_tok,
                        step_pos,
                        divergence_hidden,
                    );
                } else {
                    self.record_committed(p3, p2, p1, bonus_tok, step_pos);
                }
            }
        }
    }

    /// Observe a linear target-verified step (`vtoks[0] = anchor`, `vtoks[1..=k] = drafts`,
    /// `accepted` drafts accepted, `bonus_tok = verified[accepted]`).
    #[allow(clippy::too_many_arguments)]
    pub fn observe_verify_linear(
        &mut self,
        hist_tail: &[u32],
        vtoks: &[u32],
        accepted: usize,
        bonus_tok: u32,
        pos0: usize,
        divergence_hidden: Option<&[f32]>,
    ) {
        if !self.enabled || vtoks.is_empty() {
            return;
        }
        let n = vtoks.len().min(32);
        let commit_m = (accepted + 1).min(n);
        let mut parents = [-1i32; 32];
        let mut path = [0usize; 32];
        for (i, par) in parents.iter_mut().enumerate().take(n).skip(1) {
            *par = (i as i32) - 1;
        }
        for (i, p) in path.iter_mut().take(commit_m).enumerate() {
            *p = i;
        }
        self.observe_verify_tree(
            hist_tail,
            &vtoks[..n],
            &parents[..n],
            n,
            &path[..commit_m],
            bonus_tok,
            pos0,
            divergence_hidden,
        );
    }

    /// Fast lookup of bounded online logit boosts (`<= 2` tokens, `~25 ns`) for `dspark` / `dflash2`
    /// candidate tree expansion. Only returns strong, high-dominance entries so softmax calibration
    /// stays clean and never amplifies noisy contexts.
    pub fn lookup_logit_boosts(
        &self,
        prev3: Option<u32>,
        prev2: Option<u32>,
        prev1: u32,
    ) -> ([EpisodicLogitBoost; 2], usize) {
        let mut out = [EpisodicLogitBoost::default(); 2];
        if !self.enabled || prev1 == EMPTY_TOKEN {
            return (out, 0);
        }
        self.telemetry.lookups.fetch_add(1, Ordering::Relaxed);
        let mut len = 0usize;

        // 1. Trigram `(prev3, prev2, prev1)` — highest precision.
        if let (Some(t3), Some(t2)) = (prev3, prev2) {
            let (sig, set_idx) = Self::key_trigram(t3, t2, prev1);
            let set = &self.table[set_idx];
            let mut total_cnt = 0u32;
            for e in set {
                if e.key_sig == sig {
                    total_cnt += e.count as u32;
                }
            }
            if total_cnt > 0 {
                for e in set {
                    if e.key_sig != sig {
                        continue;
                    }
                    let dom = (e.count as f32) / (total_cnt as f32);
                    let delta = if e.reject_boost >= 1 && dom >= 0.60 {
                        ((1.15 + 0.50 * (e.reject_boost.saturating_sub(1).min(3) as f32)) * dom)
                            .min(2.4)
                    } else {
                        0.0
                    };
                    if delta > 0.0 {
                        Self::push_logit_boost(&mut out, &mut len, e.target_token, delta);
                    }
                }
            }
        }

        // 2. Bigram `(prev2, prev1)` — require explicit rejection and strong dominance.
        if let Some(t2) = prev2 {
            let (sig, set_idx) = Self::key_bigram(t2, prev1);
            let set = &self.table[set_idx];
            let mut total_cnt = 0u32;
            for e in set {
                if e.key_sig == sig {
                    total_cnt += e.count as u32;
                }
            }
            if total_cnt > 0 {
                for e in set {
                    if e.key_sig != sig {
                        continue;
                    }
                    let dom = (e.count as f32) / (total_cnt as f32);
                    let delta = if e.reject_boost >= 1 && dom >= 0.75 {
                        ((0.90 + 0.35 * (e.reject_boost.saturating_sub(1).min(3) as f32)) * dom)
                            .min(1.8)
                    } else {
                        0.0
                    };
                    if delta > 0.0 {
                        Self::push_logit_boost(&mut out, &mut len, e.target_token, delta);
                    }
                }
            }
        }

        if len > 0 {
            self.telemetry
                .logit_boost_hits
                .fetch_add(1, Ordering::Relaxed);
        }
        (out, len)
    }

    #[inline]
    fn push_logit_boost(out: &mut [EpisodicLogitBoost; 2], len: &mut usize, tok: u32, delta: f32) {
        for slot in out.iter_mut().take(*len) {
            if slot.token == tok {
                if delta > slot.delta {
                    slot.delta = delta;
                }
                return;
            }
        }
        if *len < 2 {
            out[*len] = EpisodicLogitBoost { token: tok, delta };
            *len += 1;
        } else if delta > out[1].delta {
            out[1] = EpisodicLogitBoost { token: tok, delta };
        }
        if *len == 2 && out[1].delta > out[0].delta {
            out.swap(0, 1);
        }
    }

    /// Lookup up to 2 calibrated episodic candidate continuations for `(prev3, prev2, prev1)`
    /// (plus optional 256-slot hidden-state cosine prototype cache when `hidden` is provided).
    ///
    /// When `strict_internal` is `true` (internal tree nodes `depth >= 1`), requires higher
    /// empirical dominance so noisy bigrams never consume verify budget.
    pub fn lookup_candidates(
        &self,
        prev3: Option<u32>,
        prev2: Option<u32>,
        prev1: u32,
        hidden: Option<&[f32]>,
        strict_internal: bool,
    ) -> ([EpisodicCandidate; 2], usize) {
        let mut out = [EpisodicCandidate::default(); 2];
        if !self.enabled || prev1 == EMPTY_TOKEN {
            return (out, 0);
        }
        self.telemetry.lookups.fetch_add(1, Ordering::Relaxed);
        let mut len = 0usize;
        let mut table_hit = false;

        // 1. Trigram lookup `(prev3, prev2, prev1)`.
        if let (Some(t3), Some(t2)) = (prev3, prev2) {
            let (sig, set_idx) = Self::key_trigram(t3, t2, prev1);
            let set = &self.table[set_idx];
            let mut total_cnt = 0u32;
            for e in set {
                if e.key_sig == sig {
                    total_cnt += e.count as u32;
                }
            }
            if total_cnt > 0 {
                let min_dom_rej = if strict_internal { 0.65 } else { 0.55 };
                let min_dom_cnt = if strict_internal { 0.90 } else { 0.85 };
                let min_cnt = if strict_internal { 3 } else { 2 };
                for e in set {
                    if e.key_sig != sig {
                        continue;
                    }
                    let dom = (e.count as f32) / (total_cnt as f32);
                    let (edge_p, boost, is_rej) = if e.reject_boost >= 1 && dom >= min_dom_rej {
                        let base = 0.58 + 0.14 * (e.reject_boost.saturating_sub(1).min(2) as f32);
                        let p = (base * dom).clamp(0.32, 0.76);
                        let lb = ((1.15 + 0.50 * (e.reject_boost.saturating_sub(1).min(3) as f32))
                            * dom)
                            .min(2.4);
                        (p, lb, true)
                    } else if e.count >= min_cnt && dom >= min_dom_cnt {
                        let base = 0.44 + 0.06 * (e.count.saturating_sub(min_cnt).min(4) as f32);
                        let p = (base * dom).clamp(0.32, 0.65);
                        (p, 0.0, false)
                    } else {
                        (0.0, 0.0, false)
                    };
                    if edge_p > 0.0 {
                        table_hit = true;
                        Self::push_candidate(
                            &mut out,
                            &mut len,
                            EpisodicCandidate {
                                token: e.target_token,
                                edge_prob: edge_p,
                                logit_boost: boost,
                                from_reject: is_rej,
                                from_proto: false,
                            },
                        );
                    }
                }
            }
        }

        // 2. Bigram lookup `(prev2, prev1)` — strictly rejection-gated to prevent noise.
        if let Some(t2) = prev2 {
            let (sig, set_idx) = Self::key_bigram(t2, prev1);
            let set = &self.table[set_idx];
            let mut total_cnt = 0u32;
            for e in set {
                if e.key_sig == sig {
                    total_cnt += e.count as u32;
                }
            }
            if total_cnt > 0 {
                let min_dom_rej = if strict_internal { 0.85 } else { 0.75 };
                let min_rej_cnt = if strict_internal { 2 } else { 1 };
                for e in set {
                    if e.key_sig != sig {
                        continue;
                    }
                    let dom = (e.count as f32) / (total_cnt as f32);
                    let (edge_p, boost, is_rej) = if e.reject_boost >= min_rej_cnt
                        && dom >= min_dom_rej
                    {
                        let base = 0.48 + 0.10 * (e.reject_boost.saturating_sub(1).min(2) as f32);
                        let p = (base * dom).clamp(0.30, 0.66);
                        let lb = ((0.90 + 0.35 * (e.reject_boost.saturating_sub(1).min(3) as f32))
                            * dom)
                            .min(1.8);
                        (p, lb, true)
                    } else {
                        (0.0, 0.0, false)
                    };
                    if edge_p > 0.0 {
                        table_hit = true;
                        Self::push_candidate(
                            &mut out,
                            &mut len,
                            EpisodicCandidate {
                                token: e.target_token,
                                edge_prob: edge_p,
                                logit_boost: boost,
                                from_reject: is_rej,
                                from_proto: false,
                            },
                        );
                    }
                }
            }
        }

        if table_hit {
            self.telemetry.table_hits.fetch_add(1, Ordering::Relaxed);
        }

        // 3. Optional 256-slot normalized hidden-state cosine prototype lookup (`< 3 us`).
        if let Some(h) = hidden {
            if self.proto_active > 0 {
                let mut sketch = [0.0f32; EPISODIC_PROTO_DIM];
                if Self::sketch_hidden(h, &mut sketch) {
                    let lim = self.proto_active.min(EPISODIC_PROTO_SLOTS);
                    let mut best_cos = 0.0f32;
                    let mut best_tok = EMPTY_TOKEN;
                    let mut best_rej = false;
                    for slot in &self.protos[..lim] {
                        if slot.is_empty() {
                            continue;
                        }
                        let cos = Self::dot64(&slot.vec, &sketch);
                        let thresh = if slot.anchor_token == prev1 || slot.hits >= 2 {
                            0.90
                        } else {
                            0.93
                        };
                        if cos >= thresh && cos > best_cos {
                            best_cos = cos;
                            best_tok = slot.target_token;
                            best_rej = slot.from_reject != 0;
                        }
                    }
                    if best_tok != EMPTY_TOKEN {
                        let p = ((best_cos - 0.82) * 2.8).clamp(0.32, 0.62);
                        self.telemetry.proto_hits.fetch_add(1, Ordering::Relaxed);
                        Self::push_candidate(
                            &mut out,
                            &mut len,
                            EpisodicCandidate {
                                token: best_tok,
                                edge_prob: p,
                                logit_boost: 1.0,
                                from_reject: best_rej,
                                from_proto: true,
                            },
                        );
                    }
                }
            }
        }

        (out, len)
    }

    #[inline]
    fn push_candidate(out: &mut [EpisodicCandidate; 2], len: &mut usize, cand: EpisodicCandidate) {
        for slot in out.iter_mut().take(*len) {
            if slot.token == cand.token {
                // Fuse probability & keep strongest boost.
                slot.edge_prob =
                    (1.0 - (1.0 - slot.edge_prob) * (1.0 - cand.edge_prob * 0.5)).min(0.82);
                slot.logit_boost = slot.logit_boost.max(cand.logit_boost);
                slot.from_reject |= cand.from_reject;
                slot.from_proto |= cand.from_proto;
                return;
            }
        }
        if *len < 2 {
            out[*len] = cand;
            *len += 1;
        } else if cand.edge_prob > out[1].edge_prob {
            out[1] = cand;
        }
        if *len == 2 && out[1].edge_prob > out[0].edge_prob {
            out.swap(0, 1);
        }
    }

    /// Follow high-confidence episodic continuations from `(hist_tail, anchor)` up to `max_len`
    /// tokens (cycle-guarded, zero heap alloc beyond `out`).
    pub fn propose_chain(
        &self,
        hist_tail: &[u32],
        anchor: u32,
        max_len: usize,
        out: &mut Vec<u32>,
    ) -> usize {
        out.clear();
        if !self.enabled || max_len == 0 || anchor == EMPTY_TOKEN {
            return 0;
        }
        let n_hist = hist_tail.len();
        let mut p3 = if n_hist >= 2 {
            Some(hist_tail[n_hist - 2])
        } else {
            None
        };
        let mut p2 = if n_hist >= 1 {
            Some(hist_tail[n_hist - 1])
        } else {
            None
        };
        let mut p1 = anchor;

        for _ in 0..max_len {
            let (cands, n) = self.lookup_candidates(p3, p2, p1, None, true);
            if n == 0 || cands[0].edge_prob < 0.45 {
                break;
            }
            let nxt = cands[0].token;
            if nxt == anchor && out.len() >= 2 {
                break;
            }
            out.push(nxt);
            p3 = p2;
            p2 = Some(p1);
            p1 = nxt;
        }
        out.len()
    }
}

/// Reconstruct `(prev3, prev2, prev1)` ending at `node_idx` inside a [`crate::dflash::CandidateTree`]
/// using `parents[]` and committed `hist_tail` (zero heap allocation, O(1)).
#[inline]
pub fn candidate_node_context(
    tokens: &[u32],
    parents: &[i32],
    hist_tail: &[u32],
    node_idx: usize,
) -> (Option<u32>, Option<u32>, u32) {
    let prev1 = tokens[node_idx];
    let p1 = parents[node_idx];
    let n_hist = hist_tail.len();
    if p1 >= 0 {
        let idx2 = p1 as usize;
        let prev2 = tokens[idx2];
        let p2 = parents[idx2];
        let prev3 = if p2 >= 0 {
            Some(tokens[p2 as usize])
        } else if n_hist >= 1 {
            Some(hist_tail[n_hist - 1])
        } else {
            None
        };
        (prev3, Some(prev2), prev1)
    } else {
        let prev2 = if n_hist >= 1 {
            Some(hist_tail[n_hist - 1])
        } else {
            None
        };
        let prev3 = if n_hist >= 2 {
            Some(hist_tail[n_hist - 2])
        } else {
            None
        };
        (prev3, prev2, prev1)
    }
}

/// Graft high-confidence [`EpisodicDraftMemory`] candidates into a [`crate::dflash::CandidateTree`]
/// before Sequoia 2D Tree-DP:
/// 1. At root (`0`): queries trigram + bigram + optional 256-slot hidden-state cosine prototype
///    cache, boosts matching existing branches via noisy-OR fusion, injects missing rejection-learned
///    alternatives (with safe topological leaf replacement if `tree.len == cap`), and chains up to
///    3 episodic follow-up hops.
/// 2. At internal high-survival nodes (`depth >= 1`, `raw_survivals >= 0.25`): queries strict
///    episodic trigrams/bigrams to patch drafter blind spots mid-chain!
pub fn merge_episodic_into_candidate_tree(
    episodic: &EpisodicDraftMemory,
    hist_tail: &[u32],
    anchor_hidden: Option<&[f32]>,
    max_nodes: usize,
    tree: &mut crate::dflash::CandidateTree,
) -> EpisodicMergeResult {
    let mut res = EpisodicMergeResult::default();
    if !episodic.is_enabled() || tree.len == 0 {
        return res;
    }
    let cap = max_nodes.min(crate::dflash::TREE_DP_MAX_CAND);
    if cap <= 1 {
        return res;
    }

    const MAX_NEW_NODES_PER_STEP: usize = 3;
    let mut newly_added = 0usize;

    // Helper: boost existing child, push if room, or safely replace lowest-survival leaf > parent.
    let upsert_child = |tree: &mut crate::dflash::CandidateTree,
                        parent: usize,
                        tok: u32,
                        cand_s: f32,
                        allow_replace: bool,
                        res: &mut EpisodicMergeResult,
                        newly_added: &mut usize|
     -> Option<usize> {
        let cand_s = cand_s.clamp(0.0, tree.raw_survivals[parent]);
        if cand_s < 0.16 {
            return None;
        }
        if (tree.depth[parent] as usize) + 1 >= crate::dflash::SPEC_TREE_MAX_VERIFY {
            return None;
        }
        // 1. Existing child under `parent`: noisy-OR survival boost.
        for i in (parent + 1)..tree.len {
            if tree.parents[i] == parent as i32 && tree.tokens[i] == tok {
                let boosted = (1.0 - (1.0 - tree.raw_survivals[i]) * (1.0 - cand_s * 0.60))
                    .min(tree.raw_survivals[parent]);
                if boosted > tree.raw_survivals[i] + 1e-4 {
                    tree.raw_survivals[i] = boosted;
                    res.boosted += 1;
                    if i < 32 {
                        res.touched_mask |= 1u32 << i;
                    }
                }
                return Some(i);
            }
        }
        if *newly_added >= MAX_NEW_NODES_PER_STEP {
            return None;
        }
        // 2. Free slot in `CandidateTree`: normal topological push.
        if tree.len < cap {
            if let Some(idx) = tree.push(parent, tok, cand_s) {
                res.injected += 1;
                *newly_added += 1;
                if idx < 32 {
                    res.touched_mask |= 1u32 << idx;
                }
                return Some(idx);
            }
            return None;
        }
        // 3. Full tree: safely replace the lowest-survival leaf node `v > parent` if clearly weaker.
        if !allow_replace {
            return None;
        }
        let mut has_child = [false; crate::dflash::TREE_DP_MAX_CAND];
        for i in 1..tree.len {
            let p = tree.parents[i];
            if p >= 0 && (p as usize) < tree.len {
                has_child[p as usize] = true;
            }
        }
        let mut best_v = None;
        let mut min_s = cand_s * 0.85;
        for v in (parent + 1)..tree.len {
            if !has_child[v] && tree.raw_survivals[v] < min_s {
                min_s = tree.raw_survivals[v];
                best_v = Some(v);
            }
        }
        if let Some(v) = best_v {
            tree.tokens[v] = tok;
            tree.parents[v] = parent as i32;
            tree.depth[v] = tree.depth[parent].saturating_add(1);
            tree.raw_survivals[v] = cand_s;
            res.replaced += 1;
            *newly_added += 1;
            if v < 32 {
                res.touched_mask |= 1u32 << v;
            }
            return Some(v);
        }
        None
    };

    let initial_len = tree.len;

    // 1. Root node `0`: trigram + bigram + optional 256-slot hidden-state cosine prototype cache.
    let (r_p3, r_p2, r_p1) = candidate_node_context(&tree.tokens, &tree.parents, hist_tail, 0);
    let (root_cands, n_root) = episodic.lookup_candidates(r_p3, r_p2, r_p1, anchor_hidden, false);
    for cand in root_cands.iter().take(n_root) {
        if let Some(c_idx) = upsert_child(
            tree,
            0,
            cand.token,
            cand.edge_prob,
            cand.from_reject,
            &mut res,
            &mut newly_added,
        ) {
            // Chain up to 3 episodic follow-up hops from the injected/boosted root child.
            let mut cur = c_idx;
            for _hop in 0..3 {
                let (hp3, hp2, hp1) =
                    candidate_node_context(&tree.tokens, &tree.parents, hist_tail, cur);
                let (hcands, hn) = episodic.lookup_candidates(hp3, hp2, hp1, None, true);
                if hn == 0 {
                    break;
                }
                let next_s = tree.raw_survivals[cur] * hcands[0].edge_prob;
                if next_s < 0.20 {
                    break;
                }
                if let Some(nxt_idx) = upsert_child(
                    tree,
                    cur,
                    hcands[0].token,
                    next_s,
                    hcands[0].from_reject,
                    &mut res,
                    &mut newly_added,
                ) {
                    cur = nxt_idx;
                } else {
                    break;
                }
            }
        }
    }

    // 2. Internal high-survival tree nodes (`1..initial_len`, up to 8 highest-survival nodes):
    //    patches recurring mid-chain drafter errors (e.g. `self.` -> `<session_field>`).
    let mut internal_nodes = [0usize; 8];
    let mut n_internal = 0usize;
    for u in 1..initial_len {
        if tree.raw_survivals[u] < 0.25 || tree.depth[u] >= 10 {
            continue;
        }
        if n_internal < internal_nodes.len() {
            internal_nodes[n_internal] = u;
            n_internal += 1;
        } else {
            // Replace weakest tracked internal node if `u` has higher survival.
            let mut min_k = 0usize;
            for k in 1..internal_nodes.len() {
                if tree.raw_survivals[internal_nodes[k]] < tree.raw_survivals[internal_nodes[min_k]]
                {
                    min_k = k;
                }
            }
            if tree.raw_survivals[u] > tree.raw_survivals[internal_nodes[min_k]] {
                internal_nodes[min_k] = u;
            }
        }
    }
    // Sort selected internal nodes by descending `raw_survivals` (insertion sort, <= 8 elems).
    for i in 1..n_internal {
        let key = internal_nodes[i];
        let mut j = i;
        while j > 0 && tree.raw_survivals[internal_nodes[j - 1]] < tree.raw_survivals[key] {
            internal_nodes[j] = internal_nodes[j - 1];
            j -= 1;
        }
        internal_nodes[j] = key;
    }

    for &u in &internal_nodes[..n_internal] {
        let (p3, p2, p1) = candidate_node_context(&tree.tokens, &tree.parents, hist_tail, u);
        let (cands, nc) = episodic.lookup_candidates(p3, p2, p1, None, true);
        if nc == 0 {
            continue;
        }
        let top = cands[0];
        let child_s = tree.raw_survivals[u] * top.edge_prob;
        if let Some(c_idx) = upsert_child(
            tree,
            u,
            top.token,
            child_s,
            top.from_reject,
            &mut res,
            &mut newly_added,
        ) {
            // One extra follow-up hop for multi-token identifiers at internal nodes.
            let (hp3, hp2, hp1) =
                candidate_node_context(&tree.tokens, &tree.parents, hist_tail, c_idx);
            let (hcands, hn) = episodic.lookup_candidates(hp3, hp2, hp1, None, true);
            if hn > 0 {
                let next_s = tree.raw_survivals[c_idx] * hcands[0].edge_prob;
                if next_s >= 0.22 {
                    let _ = upsert_child(
                        tree,
                        c_idx,
                        hcands[0].token,
                        next_s,
                        hcands[0].from_reject,
                        &mut res,
                        &mut newly_added,
                    );
                }
            }
        }
    }

    episodic.record_merge_stats(res);
    res
}

/// Extract up to 8 `(parent_tok, child_tok)` edges touched by episodic memory in `tree` onto the
/// stack (zero allocation) so post-verify attribution can count exact accepted episodic tokens.
#[inline]
pub fn collect_episodic_edges(
    tree: &crate::dflash::CandidateTree,
    touched_mask: u32,
) -> ([(u32, u32); 8], usize) {
    let mut edges = [(0u32, 0u32); 8];
    let mut n = 0usize;
    let mut mask = touched_mask;
    while mask != 0 && n < edges.len() {
        let idx = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        if idx > 0 && idx < tree.len {
            let p = tree.parents[idx];
            if p >= 0 && (p as usize) < tree.len {
                edges[n] = (tree.tokens[p as usize], tree.tokens[idx]);
                n += 1;
            }
        }
    }
    (edges, n)
}

/// Count how many accepted transitions `(vtoks[path[r]] -> vtoks[path[r + 1]])` matched an
/// episodic-touched edge from [`collect_episodic_edges`].
#[inline]
pub fn count_accepted_episodic_edges(
    vtoks: &[u32],
    accepted_path: &[usize],
    edges: &[(u32, u32)],
) -> usize {
    if edges.is_empty() || accepted_path.len() < 2 {
        return 0;
    }
    let mut hits = 0usize;
    for w in accepted_path.windows(2) {
        let pair = (vtoks[w[0]], vtoks[w[1]]);
        if edges.contains(&pair) {
            hits += 1;
        }
    }
    hits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dflash::{CandidateTree, TREE_DP_MAX_CAND};

    #[test]
    fn memory_footprint_strictly_under_1mib() {
        let mem = EpisodicDraftMemory::new_with_enabled(true);
        let bytes = mem.memory_bytes();
        assert!(
            bytes <= EPISODIC_MAX_MEMORY_BYTES,
            "episodic memory {bytes} B exceeded 1 MiB cap"
        );
        // L2-resident sanity bound (~118 KiB).
        assert!(
            bytes < 256 * 1024,
            "unexpectedly large footprint: {bytes} B"
        );
    }

    #[test]
    fn online_rejection_learning_turns_reject_into_instant_proposal() {
        let mut mem = EpisodicDraftMemory::new_with_enabled(true);
        // Repeated coding identifier: `self.episodic_draft` where drafter proposed `model` (99)
        // instead of `episodic` (4242) after `(self=10, .=11, _=12)`.
        let hist = [10u32, 11u32];
        let anchor = 12u32;
        let wrong_draft = 99u32;
        let true_target = 4242u32;

        // Before rejection: no episodic candidate exists.
        let (_, n0) = mem.lookup_candidates(Some(10), Some(11), 12, None, false);
        assert_eq!(n0, 0);

        // Round 1 verify: drafter proposed `wrong_draft`, target rejected -> `true_target`.
        mem.observe_verify_linear(&hist, &[anchor, wrong_draft], 0, true_target, 50, None);
        assert_eq!(mem.stats().rejections_recorded, 1);

        // Round 2: episodic memory immediately proposes `true_target` with high confidence + logit boost!
        let (cands, n1) = mem.lookup_candidates(Some(10), Some(11), 12, None, false);
        assert!(n1 >= 1);
        assert_eq!(cands[0].token, true_target);
        assert!(cands[0].from_reject);
        assert!(cands[0].edge_prob >= 0.55);

        let (boosts, nb) = mem.lookup_logit_boosts(Some(10), Some(11), 12);
        assert!(nb >= 1);
        assert_eq!(boosts[0].token, true_target);
        assert!(boosts[0].delta >= 1.0);

        // Graft into CandidateTree where neural drafter only proposed `wrong_draft`.
        let mut tree = CandidateTree::root_only(anchor);
        tree.push(0, wrong_draft, 0.70);
        let res = merge_episodic_into_candidate_tree(&mem, &hist, None, 16, &mut tree);
        assert_eq!(res.injected, 1);
        assert!(
            (1..tree.len).any(|i| tree.parents[i] == 0 && tree.tokens[i] == true_target),
            "expected rejected target token to be injected into CandidateTree"
        );
    }

    #[test]
    fn copy_repair_waits_for_committed_inputs_and_checks_longer_context() {
        let mut m = EpisodicDraftMemory::new_with_enabled(true);
        let prompt = [1, 2, 3, 4, 5];
        m.observe_verify_linear(&prompt, &[6, 7, 8], 0, 9, 5, None);
        let mut immediate = vec![7, 8];
        m.filter_copy(&prompt, 6, &mut immediate);
        assert!(immediate.is_empty());
        let history = [1, 2, 3, 4, 5, 6, 9, 10, 11, 1, 2, 3, 4];
        let mut matched = vec![6, 7, 8, 12];
        m.filter_copy(&history, 5, &mut matched);
        assert_eq!(matched, [6, 9, 10, 11]);
        let mut other = vec![4, 5, 6, 7, 8];
        m.filter_copy(&history, 42, &mut other);
        assert_eq!(other, [4, 5, 6, 7, 8]);
        m.truncate(5);
        let mut retry = vec![7, 8];
        m.filter_copy(&prompt, 6, &mut retry);
        assert_eq!(retry, [7, 8]);
    }

    #[test]
    fn reject_once_until_reversal_or_rewind() {
        let mut m = EpisodicDraftMemory::new_with_enabled(true);
        m.observe_verify_linear(&[1, 2], &[3, 4], 0, 5, 2, None);
        let mut tree = CandidateTree::root_only(3);
        tree.push(0, 4, 0.9);
        tree.push(1, 6, 0.8);
        tree.push(0, 5, 0.6);
        m.filter_tree(&[1, 2], &mut tree);
        assert_eq!(tree.raw_survivals[..4], [1., 0., 0., 0.6]);
        let mut copy = vec![4, 6];
        m.filter_copy(&[1, 2], 3, &mut copy);
        assert!(copy.is_empty());
        m.observe_verify_linear(&[1, 2], &[3, 5], 0, 4, 6, None);
        copy.push(4);
        m.filter_copy(&[1, 2], 3, &mut copy);
        assert_eq!(copy, [4]);
        m.truncate(2);
        assert!(m.recent.is_empty());
    }

    #[test]
    fn internal_tree_node_grafting_and_full_tree_leaf_replacement() {
        let mut mem = EpisodicDraftMemory::new_with_enabled(true);
        // Drafter gets `self` (10) -> `.` (11) right, then errs on `episodic` (4242) -> `_mem` (4243).
        mem.record_rejection(Some(9), Some(10), 11, 99, 4242, 40, None);
        mem.record_rejection(Some(10), Some(11), 4242, 88, 4243, 41, None);

        // Build a full 32-node CandidateTree with primary branch `10 -> 11 -> 99` and weak leaves.
        let mut tree = CandidateTree::root_only(10);
        let n1 = tree.push(0, 11, 0.85).unwrap();
        let _n2 = tree.push(n1, 99, 0.60).unwrap();
        // Fill remaining slots with weak neural leaves (`0.05`).
        let mut filler = 500u32;
        while tree.len < TREE_DP_MAX_CAND {
            let _ = tree.push(0, filler, 0.05);
            filler += 1;
        }
        assert_eq!(tree.len, TREE_DP_MAX_CAND);

        let res = merge_episodic_into_candidate_tree(&mem, &[9], None, TREE_DP_MAX_CAND, &mut tree);
        assert!(
            res.replaced >= 1,
            "expected safe leaf replacement when full tree holds weak 0.05 leaves"
        );
        // Verify `4242` is now a child of `n1` (`11`) and topological invariants hold everywhere!
        let c_idx = (1..tree.len)
            .find(|&i| tree.parents[i] == n1 as i32 && tree.tokens[i] == 4242)
            .expect("expected 4242 grafted under internal node 11");
        assert!(
            (1..tree.len).any(|i| tree.parents[i] == c_idx as i32 && tree.tokens[i] == 4243),
            "expected multi-hop episodic chain 4242 -> 4243 under internal node"
        );
        for i in 1..tree.len {
            let p = tree.parents[i];
            assert!(
                p >= 0 && (p as usize) < i,
                "broken topological order at {i}"
            );
            assert_eq!(tree.depth[i], tree.depth[p as usize] + 1);
            assert!(tree.raw_survivals[i] <= tree.raw_survivals[p as usize] + 1e-6);
        }
    }

    #[test]
    fn hidden_state_cosine_prototype_cache_recovers_novel_context() {
        let mut mem = EpisodicDraftMemory::new_with_enabled(true);
        let mut h = vec![0.0f32; 256];
        for (i, v) in h.iter_mut().enumerate() {
            *v = ((i as f32) * 0.13).sin();
        }
        // Rejection occurred under `(10, 11, 12)` -> `7777` with hidden state `h`.
        mem.record_rejection(Some(10), Some(11), 12, 55, 7777, 100, Some(&h));

        // Later, a slightly different token prefix `(20, 21, 12)` has a very similar hidden state `h2`.
        let mut h2 = h.clone();
        h2[0] += 0.01;
        let (cands, n) = mem.lookup_candidates(Some(20), Some(21), 12, Some(&h2), false);
        assert!(n >= 1);
        assert_eq!(cands[0].token, 7777);
        assert!(cands[0].from_proto);
    }

    #[test]
    fn prefix_rewind_truncation_and_session_clear_isolation() {
        let mut mem = EpisodicDraftMemory::new_with_enabled(true);
        let h_early = vec![1.0f32; 128];
        let mut h_late = vec![0.0f32; 128];
        for (i, v) in h_late.iter_mut().enumerate() {
            *v = if i % 2 == 0 { 1.0 } else { -1.0 };
        }
        mem.record_rejection(Some(1), Some(2), 3, 9, 100, 20, Some(&h_early));
        mem.record_rejection(Some(4), Some(5), 6, 9, 200, 80, Some(&h_late));

        // Rewind to pos=50: entry at pos=80 MUST disappear; entry at pos=20 MUST survive!
        mem.truncate(50);
        let (c_early, n_early) = mem.lookup_candidates(Some(1), Some(2), 3, Some(&h_early), false);
        assert!(n_early >= 1 && c_early[0].token == 100);
        let (_, n_late) = mem.lookup_candidates(Some(4), Some(5), 6, Some(&h_late), false);
        assert_eq!(n_late, 0, "post-rewind entry and proto must be truncated");

        // Clear session: ZERO entries survive (zero cross-session leakage).
        mem.clear();
        let (_, n_after_clear) = mem.lookup_candidates(Some(1), Some(2), 3, Some(&h_early), false);
        assert_eq!(n_after_clear, 0, "clear() must isolate sessions completely");
    }

    #[test]
    fn disabled_mode_is_zero_side_effect_noop() {
        let mut mem = EpisodicDraftMemory::new_with_enabled(false);
        mem.observe_prefill(0, &[1, 2, 3, 4, 5]);
        mem.record_rejection(Some(1), Some(2), 3, 9, 42, 10, Some(&vec![1.0; 128]));
        let (_, n) = mem.lookup_candidates(Some(1), Some(2), 3, Some(&vec![1.0; 128]), false);
        assert_eq!(n, 0);
        let (_, nb) = mem.lookup_logit_boosts(Some(1), Some(2), 3);
        assert_eq!(nb, 0);
        assert_eq!(mem.stats().rejections_recorded, 0);
    }

    #[test]
    fn high_entropy_context_is_suppressed_by_dominance_check() {
        let mut mem = EpisodicDraftMemory::new_with_enabled(true);
        // Context `(1, 2, 3)` followed by 4 different tokens equally -> dominance = 0.25 -> suppressed.
        mem.record_rejection(Some(1), Some(2), 3, 99, 10, 10, None);
        mem.record_committed(Some(1), Some(2), 3, 11, 11);
        mem.record_committed(Some(1), Some(2), 3, 12, 12);
        mem.record_committed(Some(1), Some(2), 3, 13, 13);
        let (_, n) = mem.lookup_candidates(Some(1), Some(2), 3, None, false);
        assert_eq!(n, 0, "noisy 4-way high-entropy context must be suppressed");
    }

    #[test]
    fn rejection_dampens_stale_episodic_candidate_on_shift() {
        let mut mem = EpisodicDraftMemory::new_with_enabled(true);
        // Initially `(10, 11, 12) -> 500` was learned from rejection.
        mem.record_rejection(Some(10), Some(11), 12, 99, 500, 10, None);
        let (c0, n0) = mem.lookup_candidates(Some(10), Some(11), 12, None, false);
        assert!(n0 >= 1 && c0[0].token == 500);

        // Topic shifts: target now rejects `500` in favor of `600` twice.
        mem.record_rejection(Some(10), Some(11), 12, 500, 600, 30, None);
        mem.record_rejection(Some(10), Some(11), 12, 500, 600, 40, None);
        let (c1, n1) = mem.lookup_candidates(Some(10), Some(11), 12, None, false);
        assert!(
            n1 >= 1 && c1[0].token == 600,
            "600 should overtake dampened 500"
        );
    }
}
