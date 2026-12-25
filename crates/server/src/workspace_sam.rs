//! Scoped cross-turn / workspace Suffix Automaton (`WorkspaceSam`) for `0.00 ms` verbatim
//! multi-turn drafting (`SAM-15`) and cross-turn hybrid verify-tree grafting (`min_match >= 4`).
//!
//! Design goals:
//! - **Memory-compact flat arena (`CompactSam`)**: inline transition per state (`28 B/state`)
//!   plus a flat `12 B` overflow slab and root transition map -> `~50-56 B/tok`, `~3.4 MiB` at `64K`
//!   tokens per active scope, LRU-capped at 8 scopes (`<= 28 MiB` total).
//! - **Generalized multi-turn automaton**: turns are separated by [`TURN_SENTINEL`] (`u32::MAX`)
//!   which resets the active suffix state to root `0` without adding sentinel transitions, so
//!   neither suffix matches nor drafted continuations can ever cross turn boundaries.
//! - **Strict multi-tenant isolation**: keyed by `(api_key_hash: u64, scope_key: String)`,
//!   bypassing both reads and writes for `ephemeral == true` requests and purging cleanly on
//!   `POST /state-cache/clear` (`session`, `hint`, `all`, or current `model` scope).
//! - **Runtime kill-switch**: gated by `OXE_WORKSPACE_SAM` (default ON; `0`/`false`/`off`/`no`
//!   disables all reads and writes with zero lock acquisition).

mod context;
pub(crate) use context::Lexicon;

use std::collections::hash_map::RandomState;
use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher};
use std::sync::{Arc, Mutex, OnceLock};

/// Sentinel placed between appended turns so suffix matches and continuations never cross turns.
pub const TURN_SENTINEL: u32 = u32::MAX;

/// Default bounded token ring capacity per active scope (`64K` tokens ≈ `~3.5 MiB`).
pub const DEFAULT_MAX_TOKENS_PER_SCOPE: usize = 65_536;

/// Default LRU cap of active scoped automatons (`8` scopes ≈ `<= 28-30 MiB` total).
pub const DEFAULT_MAX_SCOPES: usize = 8;

/// Fallback scope key when no `X-Oxe-Session` header is present on a non-ephemeral request.
/// Still isolated per `api_key_hash`.
pub const DEFAULT_SCOPE_KEY: &str = "__default__";

/// Maximum trailing context window walked during a suffix query.
pub const SAM_QUERY_WINDOW: usize = 128;

/// Sentinel index for empty overflow chain / unset end position.
const NONE_U32: u32 = u32::MAX;

/// Whether `WorkspaceSam` is enabled via `OXE_WORKSPACE_SAM` (default ON; `0`/`false`/`off`/`no` disables).
pub fn workspace_sam_enabled_from_env() -> bool {
    match std::env::var("OXE_WORKSPACE_SAM") {
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        Err(_) => true,
    }
}

/// Hash an authenticated API key into a per-process 64-bit tenant identifier using keyed SipHash.
/// Always returns a non-zero value so authenticated tenants never collide with the unauthenticated
/// (`0`) bucket.
pub fn hash_api_key(key: &[u8]) -> u64 {
    static STATE: OnceLock<RandomState> = OnceLock::new();
    let rs = STATE.get_or_init(RandomState::new);
    let mut h = rs.build_hasher();
    h.write(key);
    let out = h.finish();
    if out == 0 {
        1
    } else {
        out
    }
}

/// Tenant-isolated scope key for [`WorkspaceSamStore`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct WorkspaceSamKey {
    /// Per-process hash of the authenticated API key (`0` when no API key is configured).
    pub api_key_hash: u64,
    /// Session/workspace scope identifier (from `X-Oxe-Session`, or [`DEFAULT_SCOPE_KEY`]).
    pub scope_key: String,
    pub(crate) mode: &'static str,
}

impl WorkspaceSamKey {
    pub fn new(api_key_hash: u64, scope_key: impl Into<String>) -> Self {
        let raw = scope_key.into();
        let scope_key = if raw.is_empty() {
            DEFAULT_SCOPE_KEY.to_string()
        } else {
            raw
        };
        Self {
            api_key_hash,
            mode: "strict",
            scope_key,
        }
    }
}

/// Request-scoped handle passed into [`crate::engine::Engine::set_sam_scope`].
/// Absent (`None`) on `ephemeral == true` requests and whenever `WorkspaceSam` is disabled.
#[derive(Clone, Debug)]
pub struct WorkspaceSamScope {
    /// Set only by HTTP for a keyless listener bound to loopback.
    pub(crate) local_loopback: bool,
    pub key: WorkspaceSamKey,
    pub store: Arc<WorkspaceSamStore>,
    prior: Option<Arc<[u32]>>,
}

impl WorkspaceSamScope {
    pub(crate) fn edit_hint(
        &self,
        lex: &Lexicon,
        tail: &[u32],
        cap: usize,
    ) -> Option<(usize, Vec<u32>)> {
        if !self.store.enabled {
            return None;
        }
        let mut inner = self.store.inner.lock().unwrap_or_else(|p| p.into_inner());
        let entry = inner.entries.iter_mut().find(|e| e.key == self.key)?;
        entry
            .sam
            .edit(lex, tail, cap)
            .or_else(|| entry.repo.as_mut()?.edit(lex, tail, cap))
    }

    pub fn new(key: WorkspaceSamKey, store: Arc<WorkspaceSamStore>) -> Self {
        Self {
            key,
            store,
            local_loopback: false,
            prior: None,
        }
    }

    #[cfg(feature = "flash")]
    pub(crate) fn has_prior(&self) -> bool {
        self.prior.is_some()
    }

    // A request can read only a named strict session's previous answer.
    // The checked suffix includes the generation opener. No KV or logits
    // are taken from the old suffix, even for a perfect token match.
    pub(crate) fn match_prior(&mut self, prompt: &[u32]) {
        self.prior = None;
        if self.key.mode != "strict"
            || self.key.scope_key == DEFAULT_SCOPE_KEY
            || prompt.len() < SUFFIX
        {
            return;
        }
        let inner = self.store.inner.lock().unwrap_or_else(|p| p.into_inner());
        self.prior = inner
            .entries
            .iter()
            .find(|e| e.key == self.key)
            .and_then(|e| e.prior.as_ref())
            .filter(|seed| prompt.ends_with(&seed[..SUFFIX]))
            .cloned();
    }

    pub(crate) fn save_prior(&self, prompt: &[u32], answer: &[u32]) {
        if self.key.mode != "strict"
            || self.key.scope_key == DEFAULT_SCOPE_KEY
            || prompt.len() < SUFFIX
            || answer.is_empty()
        {
            return;
        }
        let mut inner = self.store.inner.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(entry) = inner.entries.iter_mut().find(|e| e.key == self.key) {
            let answer = &answer[..answer.len().min(256)];
            entry.prior = Some(Arc::from(
                [&prompt[prompt.len() - SUFFIX..], answer].concat(),
            ));
        }
    }

    pub(crate) fn reject_edges(&self, edges: &[model::episodic::RejectedEdge]) {
        if edges.is_empty() || !self.store.enabled {
            return;
        }
        let mut inner = self.store.inner.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(entry) = inner.entries.iter_mut().find(|e| e.key == self.key) {
            entry.sam.reject_edges(edges);
        }
    }

    #[inline]
    pub fn observe_tokens(&self, tokens: &[u32]) {
        self.store.observe_tokens(&self.key, tokens);
    }

    #[inline]
    pub fn observe_stream(&self, tokens: &[u32], new_turn: bool) {
        self.store.observe_stream(&self.key, tokens, new_turn);
    }

    #[inline]
    pub fn try_draft(
        &self,
        anchor: &[u32],
        min_match: usize,
        max_len: usize,
        out: &mut Vec<u32>,
    ) -> bool {
        self.try_draft_min_avail(anchor, min_match, 1, max_len, out)
    }

    #[inline]
    pub fn try_draft_min_avail(
        &self,
        anchor: &[u32],
        min_match: usize,
        min_avail: usize,
        max_len: usize,
        out: &mut Vec<u32>,
    ) -> bool {
        self.draft_match_len(anchor, min_match, min_avail, max_len, out)
            .is_some()
    }

    pub(crate) fn draft_match_len(
        &self,
        anchor: &[u32],
        min_match: usize,
        min_avail: usize,
        max_len: usize,
        out: &mut Vec<u32>,
    ) -> Option<usize> {
        if let Some(seed) = &self.prior {
            let width = anchor.len().min(SUFFIX);
            if width >= min_match.max(1) && max_len >= min_avail.max(1) {
                for end in SUFFIX..seed.len() {
                    if seed.len() - end < min_avail {
                        break;
                    }
                    if anchor.ends_with(&seed[end - width..end]) {
                        out.clear();
                        out.extend_from_slice(
                            &seed[end..end.saturating_add(max_len).min(seed.len())],
                        );
                        return Some(width);
                    }
                }
            }
        }
        self.store
            .draft_match_len(&self.key, anchor, min_match, min_avail, max_len, out)
    }

    #[inline]
    pub fn query_tree_branches(
        &self,
        tail_tokens: &[u32],
        min_match: usize,
        max_branches: usize,
        max_depth: usize,
    ) -> Vec<(usize, Vec<u32>)> {
        self.store
            .query_tree_branches(&self.key, tail_tokens, min_match, max_branches, max_depth)
    }
}

/// Flat-packed SAM state (`28 bytes`, zero per-state heap allocations).
///
/// Invariant: root state `0` is never a transition target, so `edge_dst == 0` unambiguously
/// marks an empty inline transition slot. ~80%+ of non-root SAM states have out-degree `<= 1`
/// and fit completely inline; states with out-degree `>= 2` spill extra edges into the flat
/// [`OverflowEdge`] slab, keeping total memory at `~50-56 B/tok` (`~3.3-3.5 MiB` at 64K tokens).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct CompactState {
    len: u32,
    link: i32,
    prev_end_pos: u32,
    latest_end_pos: u32,
    overflow_head: u32,
    edge_tok: u32,
    edge_dst: u32,
}

impl CompactState {
    #[inline]
    fn new(len: u32, link: i32, end_pos: u32) -> Self {
        Self {
            len,
            link,
            prev_end_pos: NONE_U32,
            latest_end_pos: end_pos,
            overflow_head: NONE_U32,
            edge_tok: 0,
            edge_dst: 0,
        }
    }

    #[inline]
    fn record_end_pos(&mut self, pos: u32) {
        if self.latest_end_pos != pos {
            self.prev_end_pos = self.latest_end_pos;
            self.latest_end_pos = pos;
        }
    }
}

/// Grow a flat arena `Vec` in bounded chunks instead of 2x doubling past large capacities,
/// eliminating wasted headroom above 64K tokens.
#[inline]
fn push_bounded<T>(v: &mut Vec<T>, val: T, chunk: usize) {
    if v.len() == v.capacity() {
        let grow = if v.capacity() < chunk {
            v.capacity().max(64)
        } else {
            chunk
        };
        v.reserve_exact(grow);
    }
    v.push(val);
}

/// Flat linked-list transition node for non-root states with out-degree `> 2` (`12 bytes`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct OverflowEdge {
    tok: u32,
    dst: u32,
    next: u32,
}

/// Compact arena-packed generalized Suffix Automaton with bounded sliding ring retention.
#[derive(Clone, Debug)]
pub struct CompactSam {
    context: context::ContextIndex,
    rejected: Vec<model::episodic::RejectedEdge>,
    tokens: Vec<u32>,
    states: Vec<CompactState>,
    overflow: Vec<OverflowEdge>,
    root_next: HashMap<u32, u32>,
    last: usize,
    max_tokens: usize,
}

impl Default for CompactSam {
    fn default() -> Self {
        Self::new(DEFAULT_MAX_TOKENS_PER_SCOPE)
    }
}

impl CompactSam {
    pub fn new(max_tokens: usize) -> Self {
        let cap = max_tokens.max(16);
        let mut sam = Self {
            context: Default::default(),
            rejected: Vec::new(),
            tokens: Vec::new(),
            states: Vec::with_capacity(64),
            overflow: Vec::new(),
            root_next: HashMap::new(),
            last: 0,
            max_tokens: cap,
        };
        sam.init_root();
        sam
    }

    fn reject_edges(&mut self, edges: &[model::episodic::RejectedEdge]) {
        for &edge in edges {
            if self.rejected.len() == 32 {
                self.rejected.remove(0);
            }
            self.rejected.push(edge);
        }
    }

    fn init_root(&mut self) {
        self.context = Default::default();
        self.rejected.clear();
        self.states.clear();
        self.overflow.clear();
        self.root_next.clear();
        self.states.push(CompactState::new(0, -1, NONE_U32));
        self.last = 0;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    #[inline]
    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    #[inline]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn clear(&mut self) {
        self.tokens.clear();
        self.init_root();
    }

    /// Estimated heap memory footprint in bytes (tokens + flat state arena + overflow slab + root map).
    pub fn estimated_bytes(&self) -> usize {
        let tok_b = self.tokens.capacity() * std::mem::size_of::<u32>();
        let st_b = self.states.capacity() * std::mem::size_of::<CompactState>();
        let ov_b = self.overflow.capacity() * std::mem::size_of::<OverflowEdge>();
        // HashMap bucket estimate: ~(key + val + ctrl byte) * capacity (~12-16 B/entry).
        let root_b = self.root_next.capacity() * (std::mem::size_of::<(u32, u32)>() + 4);
        tok_b
            + self.context.bytes()
            + st_b
            + ov_b
            + root_b
            + self.rejected.capacity() * std::mem::size_of::<model::episodic::RejectedEdge>()
    }

    #[inline]
    fn trans_get(&self, state: usize, tok: u32) -> Option<u32> {
        if state == 0 {
            return self.root_next.get(&tok).copied();
        }
        let st = &self.states[state];
        if st.edge_dst != 0 && st.edge_tok == tok {
            return Some(st.edge_dst);
        }
        let mut e = st.overflow_head;
        while e != NONE_U32 {
            let edge = self.overflow[e as usize];
            if edge.tok == tok {
                return Some(edge.dst);
            }
            e = edge.next;
        }
        None
    }

    #[inline]
    fn trans_set(&mut self, state: usize, tok: u32, dst: u32) {
        debug_assert!(dst != 0, "root state 0 is never a valid transition target");
        if state == 0 {
            self.root_next.insert(tok, dst);
            return;
        }
        let st = &mut self.states[state];
        if st.edge_dst != 0 && st.edge_tok == tok {
            st.edge_dst = dst;
            return;
        }
        let mut e = st.overflow_head;
        while e != NONE_U32 {
            let edge = &mut self.overflow[e as usize];
            if edge.tok == tok {
                edge.dst = dst;
                return;
            }
            e = edge.next;
        }
        if st.edge_dst == 0 {
            st.edge_tok = tok;
            st.edge_dst = dst;
            return;
        }
        let next = st.overflow_head;
        let new_idx = self.overflow.len() as u32;
        push_bounded(&mut self.overflow, OverflowEdge { tok, dst, next }, 2048);
        self.states[state].overflow_head = new_idx;
    }

    /// Clone a state's overflow edge chain into fresh slab nodes so subsequent `trans_set` updates
    /// on the original state or clone never alias.
    fn clone_overflow_chain(&mut self, head: u32) -> u32 {
        let mut cur = head;
        let mut new_head = NONE_U32;
        while cur != NONE_U32 {
            let edge = self.overflow[cur as usize];
            let idx = self.overflow.len() as u32;
            push_bounded(
                &mut self.overflow,
                OverflowEdge {
                    tok: edge.tok,
                    dst: edge.dst,
                    next: new_head,
                },
                2048,
            );
            new_head = idx;
            cur = edge.next;
        }
        new_head
    }

    /// Extend the generalized Suffix Automaton with one token (or [`TURN_SENTINEL`]).
    fn extend_one(&mut self, tok: u32) {
        let idx = self.tokens.len() as u32;
        push_bounded(&mut self.tokens, tok, 4096);
        if tok == TURN_SENTINEL {
            self.last = 0;
            return;
        }

        // Generalized SAM rule: if `last` already has a transition on `tok` (e.g. restarting from
        // root `0` after a turn sentinel), reuse or split `q` without creating an unreachable state.
        let p0 = self.last;
        if let Some(q_u32) = self.trans_get(p0, tok) {
            let q = q_u32 as usize;
            if self.states[p0].len + 1 == self.states[q].len {
                self.states[q].record_end_pos(idx);
                self.last = q;
            } else {
                let clone = self.states.len();
                let ov_head = self.states[q].overflow_head;
                let cloned_ov = self.clone_overflow_chain(ov_head);
                let mut q_clone = self.states[q];
                q_clone.len = self.states[p0].len + 1;
                q_clone.overflow_head = cloned_ov;
                q_clone.record_end_pos(idx);
                push_bounded(&mut self.states, q_clone, 4096);

                let mut pp = p0 as i32;
                while pp != -1 {
                    let pp_u = pp as usize;
                    if self.trans_get(pp_u, tok) == Some(q as u32) {
                        self.trans_set(pp_u, tok, clone as u32);
                        pp = self.states[pp_u].link;
                    } else {
                        break;
                    }
                }
                self.states[q].link = clone as i32;
                self.last = clone;
            }
            return;
        }

        let cur = self.states.len();
        let cur_len = self.states[p0].len + 1;
        push_bounded(&mut self.states, CompactState::new(cur_len, 0, idx), 4096);

        let mut p = p0 as i32;
        while p != -1 && self.trans_get(p as usize, tok).is_none() {
            self.trans_set(p as usize, tok, cur as u32);
            p = self.states[p as usize].link;
        }

        if p == -1 {
            self.states[cur].link = 0;
        } else {
            let p_u = p as usize;
            let q = self.trans_get(p_u, tok).unwrap() as usize;
            if self.states[p_u].len + 1 == self.states[q].len {
                self.states[cur].link = q as i32;
                self.states[q].record_end_pos(idx);
            } else {
                let clone = self.states.len();
                let ov_head = self.states[q].overflow_head;
                let cloned_ov = self.clone_overflow_chain(ov_head);
                let mut q_clone = self.states[q];
                q_clone.len = self.states[p_u].len + 1;
                q_clone.overflow_head = cloned_ov;
                q_clone.record_end_pos(idx);
                push_bounded(&mut self.states, q_clone, 4096);

                let mut pp = p;
                while pp != -1 {
                    let pp_u = pp as usize;
                    if self.trans_get(pp_u, tok) == Some(q as u32) {
                        self.trans_set(pp_u, tok, clone as u32);
                        pp = self.states[pp_u].link;
                    } else {
                        break;
                    }
                }
                self.states[q].link = clone as i32;
                self.states[cur].link = clone as i32;
            }
        }
        self.last = cur;
    }

    /// Append tokens to the bounded ring, optionally prepending [`TURN_SENTINEL`] when `new_turn`
    /// is true and the ring is non-empty.
    pub fn observe_stream(&mut self, tokens: &[u32], new_turn: bool) {
        if tokens.is_empty() {
            return;
        }
        // Keep only the trailing `max_tokens` if a single turn exceeds the ring capacity.
        let slice = if tokens.len() > self.max_tokens {
            &tokens[tokens.len() - self.max_tokens..]
        } else {
            tokens
        };
        let need_sentinel = new_turn
            && !self.tokens.is_empty()
            && self.tokens.last().copied() != Some(TURN_SENTINEL)
            && slice.first().copied() != Some(TURN_SENTINEL);
        let incoming = slice.len() + usize::from(need_sentinel);

        if self.tokens.len() + incoming > self.max_tokens {
            // Compact with ~25% headroom so full rings amortize rebuilds to O(1)/token.
            let target_total = if incoming >= self.max_tokens {
                self.max_tokens
            } else {
                let headroom = (self.max_tokens / 4).max(1);
                let keep_cap = self.max_tokens.saturating_sub(headroom);
                keep_cap.max(incoming).min(self.max_tokens)
            };
            let keep_old = target_total.saturating_sub(incoming).min(self.tokens.len());
            let mut drop_n = self.tokens.len() - keep_old;
            while drop_n < self.tokens.len() && self.tokens[drop_n] == TURN_SENTINEL {
                drop_n += 1;
            }
            let mut kept = Vec::with_capacity(
                (self.tokens.len() - drop_n) + usize::from(need_sentinel) + slice.len(),
            );
            kept.extend_from_slice(&self.tokens[drop_n..]);
            if need_sentinel && !kept.is_empty() && kept.last().copied() != Some(TURN_SENTINEL) {
                kept.push(TURN_SENTINEL);
            }
            kept.extend_from_slice(slice);

            self.tokens.clear();
            self.tokens.shrink_to(self.max_tokens);
            self.init_root();
            self.states.shrink_to(self.max_tokens.saturating_mul(2));
            self.overflow.shrink_to(self.max_tokens / 2);
            self.tokens
                .reserve_exact(kept.len().saturating_sub(self.tokens.capacity()));
            for &t in &kept {
                self.extend_one(t);
            }
            return;
        }

        if need_sentinel {
            self.extend_one(TURN_SENTINEL);
        }
        let target_tok_cap = self.tokens.len() + slice.len();
        if target_tok_cap > self.tokens.capacity() {
            let extra = (target_tok_cap - self.tokens.capacity()).max(1024);
            self.tokens
                .reserve_exact(extra.min(self.max_tokens.saturating_sub(self.tokens.capacity())));
        }
        for &t in slice {
            self.extend_one(t);
        }
    }

    /// Append a complete turn, inserting [`TURN_SENTINEL`] if the automaton already holds earlier turns.
    #[inline]
    pub fn observe_tokens(&mut self, tokens: &[u32]) {
        self.observe_stream(tokens, true);
    }

    /// Walk the trailing window of `anchor` to find the longest suffix match `(state, match_len)`.
    fn walk_suffix(&self, anchor: &[u32]) -> (usize, usize) {
        if anchor.is_empty() || self.tokens.is_empty() {
            return (0, 0);
        }
        let start = anchor.len().saturating_sub(SAM_QUERY_WINDOW);
        let mut v = 0usize;
        let mut l = 0usize;
        for &t in &anchor[start..] {
            if t == TURN_SENTINEL {
                v = 0;
                l = 0;
                continue;
            }
            while v != 0 && self.trans_get(v, t).is_none() {
                v = self.states[v].link as usize;
                l = self.states[v].len as usize;
            }
            if let Some(nxt) = self.trans_get(v, t) {
                v = nxt as usize;
                l += 1;
            } else {
                v = 0;
                l = 0;
            }
        }
        (v, l)
    }

    /// Count contiguous non-sentinel continuation tokens immediately following `ep`, capped at `max_len`.
    #[inline]
    fn avail_after(&self, anchor: &[u32], ep: usize, max_len: usize) -> usize {
        self.avail_after_matched(anchor, ep, max_len, 0)
    }

    /// Count contiguous non-sentinel continuation tokens immediately following `ep`, capped at `max_len`.
    /// Short 3-token rejected edges from another position only filter short/ambiguous matches
    /// (`match_len < 12`), never vetoing long (`>= 12`-token) verbatim turn replays.
    #[inline]
    fn avail_after_matched(
        &self,
        anchor: &[u32],
        ep: usize,
        max_len: usize,
        match_len: usize,
    ) -> usize {
        let start = ep + 1;
        let end = start.saturating_add(max_len).min(self.tokens.len());
        let span = &self.tokens[start..end];
        if self.rejected.is_empty() || match_len >= 12 {
            return span
                .iter()
                .position(|&t| t == TURN_SENTINEL)
                .unwrap_or(span.len());
        }
        // A later turn can begin copying before the failed edge. Only
        // the live anchor supplies context outside the matched span.
        let mut context = [TURN_SENTINEL; 3];
        let n = anchor.len().min(3);
        context[3 - n..].copy_from_slice(&anchor[anchor.len() - n..]);
        for (i, &failed) in span.iter().enumerate() {
            if failed == TURN_SENTINEL
                || self
                    .rejected
                    .contains(&model::episodic::RejectedEdge { context, failed })
            {
                return i;
            }
            context = [context[1], context[2], failed];
        }
        span.len()
    }

    /// Query the longest suffix of `anchor` matching an earlier turn span with match length
    /// `>= min_match` and at least `min_avail` non-sentinel continuation tokens. Writes up to
    /// `max_len` continuation tokens into `out` and returns `true` on hit.
    pub fn try_draft_min_avail(
        &self,
        anchor: &[u32],
        min_match: usize,
        min_avail: usize,
        max_len: usize,
        out: &mut Vec<u32>,
    ) -> bool {
        self.draft_match_len(anchor, min_match, min_avail, max_len, out)
            .is_some()
    }

    fn draft_match_len(
        &self,
        anchor: &[u32],
        min_match: usize,
        min_avail: usize,
        max_len: usize,
        out: &mut Vec<u32>,
    ) -> Option<usize> {
        out.clear();
        if min_match == 0 || min_avail == 0 || max_len == 0 || self.tokens.len() < min_match + 1 {
            return None;
        }
        let (v, l) = self.walk_suffix(anchor);
        if l < min_match {
            return None;
        }
        let mut cur = v;
        let mut cur_len = l;
        while cur != 0 && cur_len >= min_match {
            let st = &self.states[cur];
            for ep_u32 in [st.latest_end_pos, st.prev_end_pos] {
                if ep_u32 == NONE_U32 {
                    continue;
                }
                let ep = ep_u32 as usize;
                let avail = self.avail_after_matched(anchor, ep, max_len, cur_len);
                if avail >= min_avail {
                    out.extend_from_slice(&self.tokens[ep + 1..ep + 1 + avail]);
                    return Some(cur_len);
                }
            }
            if st.link <= 0 {
                break;
            }
            cur = st.link as usize;
            cur_len = self.states[cur].len as usize;
        }
        None
    }

    /// Convenience wrapper over [`CompactSam::try_draft_min_avail`] with `min_avail = 1`.
    #[inline]
    pub fn try_draft(
        &self,
        anchor: &[u32],
        min_match: usize,
        max_len: usize,
        out: &mut Vec<u32>,
    ) -> bool {
        self.try_draft_min_avail(anchor, min_match, 1, max_len, out)
    }

    /// Query up to `max_branches` distinct continuation chains of length `<= max_depth` for
    /// suffixes of `tail_tokens` with match length `>= min_match`. Never crosses [`TURN_SENTINEL`].
    /// Returns `(match_len, continuation_tokens)` pairs ordered from longest/most-recent match
    /// downward and deduplicated by first continuation token.
    pub fn query_tree_branches(
        &self,
        tail_tokens: &[u32],
        min_match: usize,
        max_branches: usize,
        max_depth: usize,
    ) -> Vec<(usize, Vec<u32>)> {
        if min_match == 0
            || max_branches == 0
            || max_depth == 0
            || self.tokens.len() < min_match + 1
        {
            return Vec::new();
        }
        let (v, l) = self.walk_suffix(tail_tokens);
        if l < min_match {
            return Vec::new();
        }
        let mut out: Vec<(usize, Vec<u32>)> = Vec::with_capacity(max_branches);
        let mut cur = v;
        let mut cur_len = l;
        while cur != 0 && cur_len >= min_match && out.len() < max_branches {
            let st = &self.states[cur];
            for ep_u32 in [st.latest_end_pos, st.prev_end_pos] {
                if ep_u32 == NONE_U32 || out.len() >= max_branches {
                    continue;
                }
                let ep = ep_u32 as usize;
                let avail = self.avail_after_matched(tail_tokens, ep, max_depth, cur_len);
                if avail == 0 {
                    continue;
                }
                let cand = &self.tokens[ep + 1..ep + 1 + avail];
                if out.iter().any(|(_, prev)| prev.first() == cand.first()) {
                    continue;
                }
                out.push((cur_len, cand.to_vec()));
            }
            if st.link <= 0 {
                break;
            }
            cur = st.link as usize;
            cur_len = self.states[cur].len as usize;
        }
        out
    }
}

const SUFFIX: usize = 64;

struct ScopeEntry {
    prior: Option<Arc<[u32]>>,
    key: WorkspaceSamKey,
    /// `crate::state_store::hint_hash(&key.scope_key)` for `/state-cache/clear` purging.
    hint_hash: String,
    last_used: u64,
    sam: CompactSam,
    repo: Option<Box<CompactSam>>,
}

struct WorkspaceSamInner {
    tick: u64,
    entries: Vec<ScopeEntry>,
}

/// Thread-safe, LRU-bounded, tenant-isolated collection of [`CompactSam`] instances.
pub struct WorkspaceSamStore {
    enabled: bool,
    max_scopes: usize,
    max_tokens_per_scope: usize,
    inner: Mutex<WorkspaceSamInner>,
}

impl std::fmt::Debug for WorkspaceSamStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkspaceSamStore")
            .field("enabled", &self.enabled)
            .field("max_scopes", &self.max_scopes)
            .field("max_tokens_per_scope", &self.max_tokens_per_scope)
            .finish()
    }
}

impl Default for WorkspaceSamStore {
    fn default() -> Self {
        Self::new()
    }
}

impl WorkspaceSamStore {
    pub fn new() -> Self {
        Self::with_limits(true, DEFAULT_MAX_SCOPES, DEFAULT_MAX_TOKENS_PER_SCOPE)
    }

    pub fn from_env() -> Self {
        Self::with_limits(
            workspace_sam_enabled_from_env(),
            DEFAULT_MAX_SCOPES,
            DEFAULT_MAX_TOKENS_PER_SCOPE,
        )
    }

    pub fn with_limits(enabled: bool, max_scopes: usize, max_tokens_per_scope: usize) -> Self {
        Self {
            enabled,
            max_scopes: max_scopes.max(1),
            max_tokens_per_scope: max_tokens_per_scope.max(16),
            inner: Mutex::new(WorkspaceSamInner {
                tick: 0,
                entries: Vec::new(),
            }),
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Append a new turn's tokens into `key`'s bounded [`CompactSam`], inserting [`TURN_SENTINEL`]
    /// between turns. No-op when disabled or `tokens.is_empty()`.
    pub fn observe_tokens(&self, key: &WorkspaceSamKey, tokens: &[u32]) {
        self.observe_stream(key, tokens, true);
    }

    /// Append tokens to `key`'s [`CompactSam`], inserting [`TURN_SENTINEL`] iff `new_turn` is true.
    pub fn observe_stream(&self, key: &WorkspaceSamKey, tokens: &[u32], new_turn: bool) {
        self.observe_index(key, tokens, new_turn, false);
    }

    pub fn observe_repo(&self, key: &WorkspaceSamKey, tokens: &[u32]) {
        self.observe_index(key, tokens, true, true);
    }

    fn observe_index(&self, key: &WorkspaceSamKey, tokens: &[u32], new_turn: bool, repo: bool) {
        fn append(entry: &mut ScopeEntry, tokens: &[u32], new_turn: bool, repo: bool) {
            if repo {
                let index = entry
                    .repo
                    .get_or_insert_with(|| Box::new(CompactSam::new(256 * 1024)));
                // A replayed chat often ends with the same tool result.
                if !index.tokens.ends_with(tokens) {
                    index.observe_tokens(tokens)
                }
            } else {
                entry.sam.observe_stream(tokens, new_turn)
            }
        }
        if !self.enabled || tokens.is_empty() {
            return;
        }
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.tick = inner.tick.wrapping_add(1);
        let tick = inner.tick;
        if let Some(entry) = inner.entries.iter_mut().find(|e| &e.key == key) {
            entry.last_used = tick;
            append(entry, tokens, new_turn, repo);
            return;
        }
        if inner.entries.len() >= self.max_scopes {
            if let Some((evict_idx, _)) = inner
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
            {
                inner.entries.swap_remove(evict_idx);
            }
        }
        let sam = CompactSam::new(self.max_tokens_per_scope);
        let hint_hash = crate::state_store::hint_hash(&key.scope_key);
        let mut entry = ScopeEntry {
            repo: None,
            prior: None,
            key: key.clone(),
            hint_hash,
            last_used: tick,
            sam,
        };
        append(&mut entry, tokens, new_turn, repo);
        inner.entries.push(entry);
    }

    /// Query `key`'s [`CompactSam`] for a verbatim continuation (`min_avail = 1`).
    pub fn try_draft(
        &self,
        key: &WorkspaceSamKey,
        anchor: &[u32],
        min_match: usize,
        max_len: usize,
        out: &mut Vec<u32>,
    ) -> bool {
        self.try_draft_min_avail(key, anchor, min_match, 1, max_len, out)
    }

    /// Query `key`'s [`CompactSam`] for a verbatim continuation requiring at least `min_avail`
    /// non-sentinel tokens after the matched suffix.
    pub fn try_draft_min_avail(
        &self,
        key: &WorkspaceSamKey,
        anchor: &[u32],
        min_match: usize,
        min_avail: usize,
        max_len: usize,
        out: &mut Vec<u32>,
    ) -> bool {
        self.draft_match_len(key, anchor, min_match, min_avail, max_len, out)
            .is_some()
    }

    fn draft_match_len(
        &self,
        key: &WorkspaceSamKey,
        anchor: &[u32],
        min_match: usize,
        min_avail: usize,
        max_len: usize,
        out: &mut Vec<u32>,
    ) -> Option<usize> {
        out.clear();
        if !self.enabled || anchor.is_empty() || max_len == 0 {
            return None;
        }
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.tick = inner.tick.wrapping_add(1);
        let tick = inner.tick;
        let entry = inner.entries.iter_mut().find(|e| &e.key == key)?;
        entry.last_used = tick;
        entry
            .sam
            .draft_match_len(anchor, min_match, min_avail, max_len, out)
            .or_else(|| {
                entry.repo.as_ref()?.draft_match_len(
                    anchor,
                    min_match.max(4),
                    min_avail,
                    max_len,
                    out,
                )
            })
    }

    /// Query up to `max_branches` distinct cross-turn continuation chains for hybrid tree grafting.
    pub fn query_tree_branches(
        &self,
        key: &WorkspaceSamKey,
        tail_tokens: &[u32],
        min_match: usize,
        max_branches: usize,
        max_depth: usize,
    ) -> Vec<(usize, Vec<u32>)> {
        if !self.enabled || tail_tokens.is_empty() || max_branches == 0 || max_depth == 0 {
            return Vec::new();
        }
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.tick = inner.tick.wrapping_add(1);
        let tick = inner.tick;
        let Some(entry) = inner.entries.iter_mut().find(|e| &e.key == key) else {
            return Vec::new();
        };
        entry.last_used = tick;
        let mut branches =
            entry
                .sam
                .query_tree_branches(tail_tokens, min_match, max_branches, max_depth);
        if let Some(repo) = &entry.repo {
            branches.extend(repo.query_tree_branches(
                tail_tokens,
                min_match.max(4),
                max_branches,
                max_depth,
            ));
            branches.sort_by_key(|b| std::cmp::Reverse(b.0));
            let mut seen = Vec::new();
            branches.retain(|(_, b)| {
                if seen.contains(&b[0]) {
                    false
                } else {
                    seen.push(b[0]);
                    true
                }
            });
            branches.truncate(max_branches);
        }
        branches
    }

    /// Purge all entries matching an exact `scope_key` (across all API keys).
    pub fn purge_scope_key(&self, scope_key: &str) -> usize {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let before = inner.entries.len();
        inner.entries.retain(|e| e.key.scope_key != scope_key);
        before - inner.entries.len()
    }

    /// Purge all entries whose `hint_hash(scope_key)` equals `hint_hash` (used by `/state-cache/clear`).
    pub fn purge_hint_hash(&self, hint_hash: &str) -> usize {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let before = inner.entries.len();
        inner.entries.retain(|e| e.hint_hash != hint_hash);
        before - inner.entries.len()
    }

    /// Purge all entries using the fallback [`DEFAULT_SCOPE_KEY`].
    pub fn purge_default_scopes(&self) -> usize {
        self.purge_scope_key(DEFAULT_SCOPE_KEY)
    }

    /// Drop every scoped automaton (`POST /state-cache/clear` with `scope: "all"` / current model).
    pub fn clear_all(&self) -> usize {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let n = inner.entries.len();
        inner.entries.clear();
        n
    }

    pub fn scope_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .entries
            .len()
    }

    pub fn estimated_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .entries
            .iter()
            .map(|e| {
                e.sam.estimated_bytes()
                    + e.repo.as_ref().map_or(0, |r| r.estimated_bytes())
                    + e.prior.as_ref().map_or(0, |s| s.len() * 4)
            })
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agent_seed_requires_exact_suffix_tenant_session_and_mode() {
        let store = Arc::new(WorkspaceSamStore::with_limits(true, 2, 1024));
        let scope = |tenant, name| {
            WorkspaceSamScope::new(WorkspaceSamKey::new(tenant, name), store.clone())
        };
        let mut a = scope(1, "a");
        let mut prompt: Vec<_> = (0..128).collect();
        a.observe_tokens(&prompt);
        a.save_prior(&prompt, &[128, 129, 130, 131, 132]);
        prompt[20] = 9;
        a.match_prior(&prompt);
        let mut out = Vec::new();
        assert!(a.try_draft_min_avail(&[126, 127, 128], 3, 4, 4, &mut out));
        assert_eq!(out, [129, 130, 131, 132]);
        let long_anchor: Vec<_> = (117..=128).collect();
        assert_eq!(a.draft_match_len(&long_anchor, 6, 4, 4, &mut out), Some(12));
        assert_eq!(out, [129, 130, 131, 132]);
        let mut fast = scope(1, "a");
        fast.key.mode = "fast";
        for mut other in [
            scope(2, "a"),
            scope(1, "b"),
            fast,
            scope(1, DEFAULT_SCOPE_KEY),
        ] {
            other.match_prior(&prompt);
            assert!(other.prior.is_none());
        }
        prompt[100] = 2;
        a.match_prior(&prompt);
        assert!(a.prior.is_none());
        store.clear_all();
        prompt[100] = 100;
        a.match_prior(&prompt);
        assert!(a.prior.is_none());
    }

    #[test]
    fn multi_turn_rejection_filters_only_failed_edges() {
        let mut mem = model::episodic::EpisodicDraftMemory::new_with_enabled(true);
        mem.observe_verify_tree(
            &[1, 2],
            &[3, 4, 5, 6, 7, 8],
            &[-1, 0, 0, 1, 2, 2],
            5,
            &[0, 2],
            9,
            2,
            None,
        );
        // 6 is below an uncommitted parent and 8 is a dropped lane.
        assert_eq!(
            mem.rejected_edges()
                .iter()
                .map(|e| e.failed)
                .collect::<Vec<_>>(),
            [4, 7]
        );
        let mut sam = CompactSam::new(128);
        sam.observe_tokens(&[1, 2, 3, 5, 9]);
        sam.observe_tokens(&[1, 2, 3, 4, 6]);
        let mut out = Vec::new();
        assert!(sam.try_draft(&[1, 2, 3], 3, 2, &mut out));
        assert_eq!(out, [4, 6]);
        sam.reject_edges(mem.rejected_edges());
        assert!(sam.try_draft(&[1, 2, 3], 3, 2, &mut out));
        assert_eq!(out, [5, 9]);
        assert_eq!(
            sam.query_tree_branches(&[1, 2, 3], 3, 2, 2),
            vec![(3, vec![5, 9])]
        );
        assert!(sam.try_draft(&[1, 2], 2, 4, &mut out));
        assert_eq!(out, [3]);
        assert_eq!(
            sam.query_tree_branches(&[1, 2], 2, 2, 4),
            vec![(2, vec![3])]
        );
        assert!(sam.try_draft_min_avail(&[1, 2], 2, 2, 4, &mut out));
        assert_eq!(out, [3, 5, 9]);
        mem.truncate(2);
        assert!(mem.rejected_edges().is_empty());
        sam.clear();
        assert!(sam.rejected.is_empty());
    }

    fn assert_sam_invariants(sam: &CompactSam) {
        assert!(!sam.states.is_empty());
        assert_eq!(sam.states[0].len, 0);
        assert_eq!(sam.states[0].link, -1);
        for (idx, st) in sam.states.iter().enumerate().skip(1) {
            assert!(
                st.link >= 0 && (st.link as usize) < sam.states.len(),
                "state {idx} has invalid link {}",
                st.link
            );
            let parent_len = sam.states[st.link as usize].len;
            assert!(
                parent_len < st.len,
                "SAM invariant violated: state {idx} len={} <= link {} len={}",
                st.len,
                st.link,
                parent_len
            );
        }
    }

    #[test]
    fn compact_state_layout_and_memory_footprint_at_64k() {
        assert_eq!(std::mem::size_of::<CompactState>(), 28);
        assert_eq!(std::mem::size_of::<OverflowEdge>(), 12);

        // Generate 64K code-like tokens with realistic vocabulary & repetition.
        let mut sam = CompactSam::new(DEFAULT_MAX_TOKENS_PER_SCOPE);
        let mut turn = Vec::with_capacity(2048);
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        for t_idx in 0..32usize {
            turn.clear();
            for j in 0..2000usize {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                // Mix repeated identifier motifs + unique tokens (realistic Rust/TS code distribution).
                let tok = if j % 16 < 10 {
                    100 + ((j % 10) as u32) + ((t_idx % 4) as u32) * 32
                } else {
                    1000 + (rng as u32 % 4096)
                };
                turn.push(tok);
            }
            sam.observe_tokens(&turn);
        }
        assert!(sam.len() <= DEFAULT_MAX_TOKENS_PER_SCOPE);
        assert_sam_invariants(&sam);

        let bytes = sam.estimated_bytes();
        let b_per_tok = bytes as f64 / sam.len() as f64;
        assert!(
            b_per_tok <= 60.0,
            "CompactSam footprint too high: {b_per_tok:.1} B/tok ({:.2} MiB for {} toks)",
            bytes as f64 / (1024.0 * 1024.0),
            sam.len()
        );
        assert!(
            bytes <= 3_800_000,
            "64K scope should stay <= 3.6 MiB (~56 B/tok), got {:.2} MiB ({b_per_tok:.1} B/tok)",
            bytes as f64 / (1024.0 * 1024.0)
        );
    }

    #[test]
    fn turn_sentinels_block_cross_boundary_matches_and_continuations() {
        let mut sam = CompactSam::new(4096);
        let turn1: Vec<u32> = (10..30).collect(); // 10, 11, ..., 29
        let turn2: Vec<u32> = (100..120).collect(); // 100, 101, ..., 119
        sam.observe_tokens(&turn1);
        sam.observe_tokens(&turn2);
        assert_sam_invariants(&sam);

        // Sentinel sits between turn1 and turn2.
        assert_eq!(sam.tokens()[20], TURN_SENTINEL);

        let mut out = Vec::new();
        // Query ending right at the end of turn1: continuation would hit TURN_SENTINEL -> must NOT leak turn2!
        assert!(!sam.try_draft(&[25, 26, 27, 28, 29], 5, 15, &mut out));
        assert!(out.is_empty());

        // Query spanning across the turn boundary [28, 29, 100, 101]: must NOT match!
        assert!(!sam.try_draft(&[28, 29, 100, 101], 4, 15, &mut out));

        // Query inside turn1 stops cleanly right before TURN_SENTINEL (never emits u32::MAX or turn2).
        assert!(sam.try_draft(&[22, 23, 24, 25, 26], 5, 15, &mut out));
        assert_eq!(out, vec![27, 28, 29]);

        // Query inside turn1 with plenty of tokens drafts up to SAM-15 verbatim tokens in one pass!
        assert!(sam.try_draft(&[10, 11, 12, 13, 14], 5, 15, &mut out));
        assert_eq!(out, (15..30).collect::<Vec<u32>>());
        assert_eq!(out.len(), 15);
    }

    #[test]
    fn generalized_sam_identical_prefixes_and_recency_fallback() {
        let mut sam = CompactSam::new(4096);
        // Three turns sharing identical prefix [1, 2, 3, 4, 5, 6]:
        // Turn 1 continues with [50, 51, 52, 53]
        // Turn 2 continues with [60, 61, 62, 63]
        // Turn 3 ends right at [1, 2, 3, 4, 5, 6] (0 continuation before TURN_SENTINEL)
        sam.observe_tokens(&[1, 2, 3, 4, 5, 6, 50, 51, 52, 53]);
        sam.observe_tokens(&[1, 2, 3, 4, 5, 6, 60, 61, 62, 63]);
        sam.observe_tokens(&[1, 2, 3, 4, 5, 6]);
        assert_sam_invariants(&sam);

        // `latest_end_pos` is Turn 3 (0 continuation), so `prev_end_pos` recovers Turn 2's recent
        // continuation [60, 61, 62, 63] rather than failing or falling back to stale Turn 1!
        let mut out = Vec::new();
        assert!(sam.try_draft_min_avail(&[1, 2, 3, 4, 5, 6], 6, 4, 15, &mut out));
        assert_eq!(out, vec![60, 61, 62, 63]);

        // `query_tree_branches` returns deduplicated branches from distinct occurrences without crossing sentinels.
        sam.observe_tokens(&[1, 2, 3, 4, 5, 6, 70, 71, 72]);
        assert_sam_invariants(&sam);
        let branches = sam.query_tree_branches(&[1, 2, 3, 4, 5, 6], 4, 3, 8);
        assert!(!branches.is_empty());
        assert_eq!(branches[0], (6, vec![70, 71, 72]));
        assert!(branches
            .iter()
            .all(|(_, seq)| !seq.contains(&TURN_SENTINEL)));
    }

    #[test]
    fn bounded_ring_evicts_oldest_turns_and_preserves_recent() {
        let mut sam = CompactSam::new(64);
        let old_turn: Vec<u32> = (1000..1030).collect();
        let mid_turn: Vec<u32> = (2000..2030).collect();
        let new_turn: Vec<u32> = (3000..3030).collect();
        sam.observe_tokens(&old_turn);
        sam.observe_tokens(&mid_turn);
        sam.observe_tokens(&new_turn);
        assert!(sam.len() <= 64);
        assert_sam_invariants(&sam);

        let mut out = Vec::new();
        assert!(!sam.try_draft(&[1000, 1001, 1002, 1003, 1004], 5, 8, &mut out));
        assert!(sam.try_draft(&[3000, 3001, 3002, 3003, 3004], 5, 8, &mut out));
        assert_eq!(out, vec![3005, 3006, 3007, 3008, 3009, 3010, 3011, 3012]);
    }

    #[test]
    fn strict_tenant_isolation_lru_cap_and_purge() {
        let store = WorkspaceSamStore::with_limits(true, 3, 1024);
        let k_a = hash_api_key(b"tenant-alpha-key");
        let k_b = hash_api_key(b"tenant-beta-key");
        assert_ne!(k_a, 0);
        assert_ne!(k_b, 0);
        assert_ne!(k_a, k_b);

        let key_a_s1 = WorkspaceSamKey::new(k_a, "sess-1");
        let key_b_s1 = WorkspaceSamKey::new(k_b, "sess-1");
        let key_a_s2 = WorkspaceSamKey::new(k_a, "sess-2");
        let key_a_s3 = WorkspaceSamKey::new(k_a, "sess-3");
        let key_a_s4 = WorkspaceSamKey::new(k_a, "sess-4");

        let secret_span: Vec<u32> = (500..525).collect();
        store.observe_tokens(&key_a_s1, &secret_span);

        // Tenant A hits SAM-15 on sess-1.
        let mut out = Vec::new();
        assert!(store.try_draft(&key_a_s1, &secret_span[..6], 6, 15, &mut out));
        assert_eq!(out, (506..521).collect::<Vec<u32>>());

        // Tenant B with the SAME session name "sess-1" MUST NOT see Tenant A's tokens!
        assert!(!store.try_draft(&key_b_s1, &secret_span[..6], 6, 15, &mut out));
        assert!(out.is_empty());
        assert!(store
            .query_tree_branches(&key_b_s1, &secret_span[..6], 4, 2, 8)
            .is_empty());

        // Tenant A on a DIFFERENT session "sess-2" MUST NOT see "sess-1"!
        assert!(!store.try_draft(&key_a_s2, &secret_span[..6], 6, 15, &mut out));

        // LRU eviction: cap = 3. Fill s1, s2, s3; touch s1 via read; insert s4 -> evicts s2!
        store.observe_tokens(&key_a_s2, &(600..620).collect::<Vec<u32>>());
        store.observe_tokens(&key_a_s3, &(700..720).collect::<Vec<u32>>());
        assert_eq!(store.scope_count(), 3);
        assert!(store.try_draft(&key_a_s1, &secret_span[..6], 6, 8, &mut out)); // refreshes s1
        store.observe_tokens(&key_a_s4, &(800..820).collect::<Vec<u32>>());
        assert_eq!(store.scope_count(), 3);
        assert!(!store.try_draft(&key_a_s2, &[600, 601, 602, 603, 604, 605], 6, 8, &mut out));
        assert!(store.try_draft(&key_a_s1, &secret_span[..6], 6, 8, &mut out));

        // Purge by hint_hash (matching `/state-cache/clear` session/hint scope).
        let h_s1 = crate::state_store::hint_hash("sess-1");
        assert_eq!(store.purge_hint_hash(&h_s1), 1);
        assert!(!store.try_draft(&key_a_s1, &secret_span[..6], 6, 8, &mut out));
        assert_eq!(store.scope_count(), 2);

        // `clear_all` purges everything cleanly.
        assert_eq!(store.clear_all(), 2);
        assert_eq!(store.scope_count(), 0);
    }

    #[test]
    fn disabled_store_skips_reads_and_writes() {
        let store = WorkspaceSamStore::with_limits(false, 8, 1024);
        let key = WorkspaceSamKey::new(0, "local");
        store.observe_tokens(&key, &(1..30).collect::<Vec<u32>>());
        assert_eq!(store.scope_count(), 0);
        let mut out = Vec::new();
        assert!(!store.try_draft(&key, &[1, 2, 3, 4, 5, 6], 6, 15, &mut out));
        assert!(store
            .query_tree_branches(&key, &[1, 2, 3, 4, 5, 6], 4, 2, 8)
            .is_empty());
    }

    #[test]
    fn http_access_api_key_hash_isolates_tenants() {
        use crate::http::Access;
        use hyper::header::{HeaderMap, HeaderValue};

        let no_keys = Access::default();
        assert_eq!(no_keys.api_key_hash(&HeaderMap::new()), 0);

        let access = Access {
            port: 8080,
            keys: vec![b"alpha-tenant-key".to_vec(), b"beta-tenant-key".to_vec()],
            ..Default::default()
        };
        let mut h_a = HeaderMap::new();
        h_a.insert(
            "authorization",
            HeaderValue::from_static("Bearer alpha-tenant-key"),
        );
        let mut h_b = HeaderMap::new();
        h_b.insert("x-api-key", HeaderValue::from_static("beta-tenant-key"));

        let hash_a = access.api_key_hash(&h_a);
        let hash_b = access.api_key_hash(&h_b);
        assert_ne!(hash_a, 0);
        assert_ne!(hash_b, 0);
        assert_ne!(hash_a, hash_b);
        assert_eq!(hash_a, hash_api_key(b"alpha-tenant-key"));
        assert_eq!(hash_b, hash_api_key(b"beta-tenant-key"));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn service_ephemeral_tenant_isolation_and_state_cache_clear() {
        use crate::engine::{Engine, Result as EngineResult, StubEngine, StubSnapshot};
        use crate::generate::Worker;
        use crate::service::{handle_hints_with_key, Config, Hints, Reply, State};
        use crate::tests_echo::synth_tokenizer;
        use crate::tests_state::{call, sys, tmp};
        use crate::tests_state_p2b::server_echo;
        use serde_json::json;

        /// Minimal engine wrapper over `StubEngine` that records `set_sam_scope` calls and
        /// feeds observed tokens into the active `WorkspaceSamScope` just like `Qwen4Engine`.
        struct SamSpyEngine {
            inner: StubEngine,
            scope: Option<WorkspaceSamScope>,
            new_turn: bool,
            scopes_seen: Arc<Mutex<Vec<Option<WorkspaceSamKey>>>>,
        }

        impl Engine for SamSpyEngine {
            type Snapshot = StubSnapshot;
            fn n_ctx(&self) -> usize {
                self.inner.n_ctx()
            }
            fn n_vocab(&self) -> usize {
                self.inner.n_vocab()
            }
            fn n_past(&self) -> usize {
                self.inner.n_past()
            }
            fn reset(&mut self) {
                self.inner.reset();
                if self.scope.is_some() {
                    self.new_turn = true;
                }
            }
            fn prefill(&mut self, tokens: &[u32]) -> EngineResult<&[f32]> {
                if let Some(scope) = &self.scope {
                    scope.observe_stream(tokens, self.new_turn);
                    self.new_turn = false;
                }
                self.inner.prefill(tokens)
            }
            fn snapshot(&mut self) -> EngineResult<Self::Snapshot> {
                self.inner.snapshot()
            }
            fn restore(&mut self, snap: &Self::Snapshot) -> EngineResult<()> {
                self.inner.restore(snap)
            }
            fn set_sam_scope(&mut self, scope: Option<WorkspaceSamScope>) {
                self.scopes_seen
                    .lock()
                    .unwrap()
                    .push(scope.as_ref().map(|s| s.key.clone()));
                self.new_turn = scope.is_some();
                self.scope = scope;
            }
        }

        let tok = synth_tokenizer();
        let prompt_toks = tok.encode(
            "fn alpha_beta_gamma_delta_epsilon() { return 42; }",
            false,
            true,
        );
        let ans_a = tok.encode("Answer A.", false, true);
        let ans_b = tok.encode("Answer B.", false, true);
        let scopes_seen = Arc::new(Mutex::new(Vec::new()));
        let stub = StubEngine::new(
            512,
            tok.n_vocab(),
            tok.eos.unwrap_or(0),
            tok.encode("reply ok", false, true),
        );
        let spy = SamSpyEngine {
            inner: stub,
            scope: None,
            new_turn: false,
            scopes_seen: scopes_seen.clone(),
        };
        let cfg = Config {
            model_name: "stub".into(),
            fast_alias: None,
            model_path: "stub".into(),
            chat_opts: Default::default(),
            fingerprint: "fp".into(),
            slots: false,
            idle_reprefill: false,
            engine_status: None,
        };
        let st = Arc::new(State::new(cfg, tok, Worker::new(spy, 4)).unwrap());
        let body = serde_json::to_vec(&json!({
            "prompt": "fn alpha_beta_gamma_delta_epsilon() { return 42; }",
            "n_predict": 4,
            "temperature": 0.0
        }))
        .unwrap();

        let key_a = hash_api_key(b"tenant-a");
        let key_b = hash_api_key(b"tenant-b");

        // 1. Ephemeral request: MUST pass `None` to `set_sam_scope` and write nothing to WorkspaceSam!
        let r_eph = handle_hints_with_key(
            st.clone(),
            "POST",
            "/completion",
            "",
            &body,
            Some("shared-sess".into()),
            None,
            true,
            Hints::default(),
            key_a,
        )
        .await;
        assert!(matches!(r_eph, Reply::Json(200, _)));
        assert_eq!(st.workspace_sam.scope_count(), 0);
        assert!(scopes_seen.lock().unwrap().iter().all(Option::is_none));

        // 2. Non-ephemeral Tenant A writes to `(key_a, "shared-sess")`.
        let r_a = handle_hints_with_key(
            st.clone(),
            "POST",
            "/completion",
            "",
            &body,
            Some("shared-sess".into()),
            None,
            false,
            Hints::default(),
            key_a,
        )
        .await;
        assert!(matches!(r_a, Reply::Json(200, _)));
        assert_eq!(st.workspace_sam.scope_count(), 1);

        let mut out = Vec::new();
        let ws_key_a = WorkspaceSamKey::new(key_a, "shared-sess");
        let ws_key_b = WorkspaceSamKey::new(key_b, "shared-sess");
        assert!(st
            .workspace_sam
            .try_draft(&ws_key_a, &prompt_toks[..5], 4, 8, &mut out));
        assert!(!out.is_empty());
        // Tenant B on the SAME session header MUST NOT see Tenant A's tokens!
        assert!(!st
            .workspace_sam
            .try_draft(&ws_key_b, &prompt_toks[..5], 4, 8, &mut out));

        // 3. `POST /state-cache/clear` with scope "session", "hint", and "all" purges WorkspaceSam!
        let dir = tmp("ws-sam-clear");
        let srv = server_echo(&dir, vec![ans_a, ans_b], 1 << 40);
        let ma = json!([{"role":"system","content":sys()},{"role":"user","content":"conv A"}]);
        let mb = json!([{"role":"system","content":sys()},{"role":"user","content":"conv B"}]);
        crate::tests_state_p2b::chat_h(&srv, ma, "sess-a").await;
        crate::tests_state_p2b::chat_h(&srv, mb, "sess-b").await;

        let ka = WorkspaceSamKey::new(0, "sess-a");
        let kb = WorkspaceSamKey::new(0, "sess-b");
        let kc = WorkspaceSamKey::new(0, "sess-c");
        srv.workspace_sam
            .observe_tokens(&ka, &(1..20).collect::<Vec<u32>>());
        srv.workspace_sam
            .observe_tokens(&kb, &(100..120).collect::<Vec<u32>>());
        srv.workspace_sam
            .observe_tokens(&kc, &(200..220).collect::<Vec<u32>>());
        assert_eq!(srv.workspace_sam.scope_count(), 3);

        // Clear scope "session" for sess-a's manifest sid -> purges sess-a, keeps sess-b & sess-c.
        let sid_a = {
            let w = srv.worker.lock().unwrap();
            let s = w.states.as_ref().unwrap();
            let ha = crate::state_store::hint_hash("sess-a");
            s.manifests
                .values()
                .find(|m| m.hint.as_deref() == Some(ha.as_str()))
                .unwrap()
                .sid
                .clone()
        };
        let (code, _) = call(
            &srv,
            "POST",
            "/state-cache/clear",
            json!({"scope": "session", "session": sid_a}),
        )
        .await;
        assert_eq!(code, 200);
        assert!(!srv
            .workspace_sam
            .try_draft(&ka, &[1, 2, 3, 4], 4, 8, &mut out));
        assert!(srv
            .workspace_sam
            .try_draft(&kb, &[100, 101, 102, 103], 4, 8, &mut out));

        // Clear scope "hint" for sess-b -> purges sess-b, keeps sess-c.
        let (code, _) = call(
            &srv,
            "POST",
            "/state-cache/clear",
            json!({"scope": "hint", "hint": "sess-b"}),
        )
        .await;
        assert_eq!(code, 200);
        assert!(!srv
            .workspace_sam
            .try_draft(&kb, &[100, 101, 102, 103], 4, 8, &mut out));
        assert!(srv
            .workspace_sam
            .try_draft(&kc, &[200, 201, 202, 203], 4, 8, &mut out));

        // Clear scope "all" -> purges everything remaining!
        let (code, _) = call(&srv, "POST", "/state-cache/clear", json!({"scope": "all"})).await;
        assert_eq!(code, 200);
        assert_eq!(srv.workspace_sam.scope_count(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn repo_multi_file_and_purge() {
    let store = WorkspaceSamStore::new();
    let key = WorkspaceSamKey::new(0, "edit");
    for base in [10, 100] {
        store.observe_repo(&key, &(base..base + 16).collect::<Vec<_>>());
    }
    for base in [10, 100] {
        let tail = (base..base + 6).collect::<Vec<_>>();
        let expected = (base + 6..base + 16).collect::<Vec<_>>();
        assert_eq!(
            store.query_tree_branches(&key, &tail, 6, 1, 32),
            vec![(6, expected)]
        );
        assert!(store
            .query_tree_branches(&WorkspaceSamKey::new(1, "edit"), &tail, 6, 1, 32)
            .is_empty());
    }
    assert_eq!(store.purge_scope_key("edit"), 1);
    assert_eq!(store.scope_count(), 0);
}
