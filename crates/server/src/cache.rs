//! Prefix cache over a single engine sequence, backed by a unified 256-token-block
//! [`RadixPrefixCache`] for zero-copy CoW multi-session KV sharing.
//!
//! Tracks which tokens are in the engine state and a few snapshots (checkpoints). For a new
//! prompt it reuses the longest prefix that is reachable: either the live state (when it is
//! a prefix of the prompt) or the deepest checkpoint inside the common prefix. At least one
//! prompt token is always evaluated unless an exact-prompt-repeat hit reuses the cached
//! Token #1 logits at the exact prompt end.
//!
//! Recurrent (delta-net) state cannot be rewound, so only positions with a snapshot can be
//! resumed. The generation loop (`generate.rs`) takes them at:
//! - prompt end (or `prompt_len - 1` under `OXE_STRICT_T1_TAIL=1`) and at the end of each
//!   generation;
//! - for chat requests, at ubatch-grid positions just before the first user message (the
//!   system prompt + tools "anchor", shared by every conversation with the same agent) and,
//!   when the request ends with a user message, just before the generation prompt (a
//!   "query" checkpoint: the next user message re-renders the assistant turns of this query
//!   without their `<think>` blocks, Qwen3.x/Ornith templates, so the next prompt diverges
//!   right there).
//! - for chat requests, at the ubatch-grid floor of each message start in the newly
//!   evaluated part of the prompt ("turn" checkpoints, WP-P1: an edit or retry of an
//!   earlier message resumes there instead of at the anchor).
//!
//! Grid positions are multiples of the prefill ubatch counted from where the prefill call
//! started, so splitting the prefill there changes no ubatch boundary: the request's
//! numerics are exactly those of an unsplit prefill. Eviction keeps anchors, then query
//! checkpoints, then turn checkpoints (at most `max_turn`), then the most recently used.
//!
//! Unified 256-token-block [`RadixPrefixCache`] (Wave 5B): parked sessions from segmented
//! engines (`Engine::kv_row_bytes() > 0`) decompose their KV cache into immutable 256-token
//! blocks (`Arc<Vec<u8>>`) keyed by the exact same SHA-256 block-hash chain used by
//! `state_store.rs`. Sessions sharing a system prompt, tool schema, or repository prefix share
//! the same `Arc` KV blocks in RAM with zero duplication. Switching between branching sessions
//! performs an `O(depth)` radix walk and a fast CoW fork that loads **only** the divergent KV
//! blocks after the shared live prefix plus the target recurrent/draft snapshot. Unpinned leaf
//! blocks evict in LRU order, demoting RAM `kv_block` to `None` while retaining any `StateStore`
//! disk reference for RAM<->NVMe tiering, while pinned anchor nodes (`PRIO_ANCHOR`) stay
//! protected in RAM.

use crate::engine::{Engine, Result};
use crate::prefix_store::{check64, Sha256};
use std::collections::HashMap;
use std::sync::Arc;

/// Block size of the unified radix tree (matches `state_store::BLOCK` = 256 tokens).
pub const RADIX_BLOCK: usize = crate::state_store::BLOCK;

/// Snapshot tag passed to [`Engine::snap_load`] for 1-token exact KV length truncation on
/// pure-attention engines (`n_recurrent == 0`, e.g. MiniCPM5, Nanbeige).
pub(crate) const SNAP_KV_TRUNCATE: u8 = 0xFE;

/// Pure-attention engines (`n_recurrent == 0`) advertise `" conv=0 ssm=0 "` in `Engine::state_id()`
/// and support 1-token exact KV truncation without snapping down to an earlier checkpoint.
/// Never returns true for recurrent/GDN models (Qwen3.5/3.6/4, Ornith, Flash).
fn supports_exact_kv_truncate<E: Engine>(eng: &E) -> bool {
    eng.state_id()
        .is_some_and(|id| id.contains(" conv=0 ssm=0 "))
}

/// Which KV taint tiers a request is permitted to reuse from the prefix cache.
///
/// Two-tier isolation (`v0.5.19`):
/// - `fast_taint_pos`: first KV position using fast experts or decoded under `:fast` / `:turbo`.
/// - `prefill_taint_pos`: first KV position prefilled under `:turbo` approximation (e.g. Skip-Token MoE).
/// - `:strict` clamps to `<= min(fast_taint_pos, prefill_taint_pos)`.
/// - `:fast` allows `:fast`-decoded KV (`fast_taint_pos`), NEVER `:turbo`-prefilled KV (`<= prefill_taint_pos`).
/// - `:turbo` allows reusing its own `:turbo`-prefilled and `:fast`-decoded KV.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TaintReuse {
    Strict,
    Fast,
    Turbo,
}

#[inline]
fn min_opt(a: Option<usize>, b: Option<usize>) -> Option<usize> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

#[inline]
fn taint_cap_for(
    fast_taint_pos: Option<usize>,
    prefill_taint_pos: Option<usize>,
    reuse: TaintReuse,
) -> usize {
    match reuse {
        TaintReuse::Strict => min_opt(fast_taint_pos, prefill_taint_pos).unwrap_or(usize::MAX),
        TaintReuse::Fast => prefill_taint_pos.unwrap_or(usize::MAX),
        TaintReuse::Turbo => usize::MAX,
    }
}

/// Snapshot priority (eviction order: lowest first, then least recently used).
pub const PRIO_TAIL: u8 = 0;
pub const PRIO_TURN: u8 = 1;
pub const PRIO_QUERY: u8 = 2;
pub const PRIO_ANCHOR: u8 = 3;
/// v0.1.3 class tags (not ranks; see [`rank`]): a pre-think point (the prompt position just before
/// the generation prompt's `<think>`, RAM only, at most `max_pre`), and the compaction cut (the start
/// of a compaction request's instruction message, at most one, persisted as class "cut").
pub const PRIO_PRETHINK: u8 = 4;
pub const PRIO_CUT: u8 = 5;
/// v0.1.4 session levers: a user-message start inside the turn user window (`--turn-user-window`),
/// at most `max_user` (`--user-snapshots`), the newest kept.
pub const PRIO_USER: u8 = 6;
/// v0.2.0 H4 (`X-Oxe-Snapshot: keep`): a point the CLIENT asked for, at the deepest boundary of the
/// request's own schedule at or before the end of its last message (`Worker::snap_choice`), the
/// newest `max_snap` (2) kept.
pub const PRIO_SNAP: u8 = 7;
/// H4: client snapshot points kept per session (the default of `PrefixCache::max_snap`)
pub const MAX_SNAP: usize = 2;

/// Eviction rank of a priority tag: a pre-think point ranks with turn points, a cut with anchors,
/// a user-message start with query points.
pub fn rank(prio: u8) -> u8 {
    match prio {
        PRIO_PRETHINK => PRIO_TURN,
        PRIO_CUT => PRIO_ANCHOR,
        PRIO_USER => PRIO_QUERY,
        PRIO_SNAP => PRIO_ANCHOR,
        p => p,
    }
}

/// SHA-256 block-hash chain matching `state_store::chain` (256-token blocks).
pub fn block_chain(id_hash: &str, tokens: &[u32]) -> Vec<String> {
    crate::state_store::chain(id_hash, tokens)
}

/// SHA-256 hex digest of a token sequence (used for exact-prompt-repeat logits lookup).
pub fn prompt_hash(tokens: &[u32]) -> String {
    let mut s = Sha256::default();
    for &t in tokens {
        s.update(&t.to_le_bytes());
    }
    s.hex()
}

// Length comes from a local checkpoint, never from the zstd frame.
// Independent frames keep eviction and accounting independent of ancestry.
pub(crate) struct Frame {
    data: Box<[u8]>,
    raw: usize,
}
impl Frame {
    pub(crate) const LIMIT: usize = 128 << 20;
    pub(crate) fn pack(src: &[u8]) -> Option<Self> {
        if src.is_empty() || src.len() > Self::LIMIT {
            return None;
        }
        let mut compressor = zstd::bulk::Compressor::new(1).ok()?;
        compressor.include_checksum(true).ok()?;
        let data = compressor.compress(src).ok()?;
        (data.len() < src.len()).then(|| Self {
            data: data.into_boxed_slice(),
            raw: src.len(),
        })
    }
    pub(crate) fn len(&self) -> usize {
        self.data.len()
    }
    pub(crate) fn sizes(&self) -> (usize, usize) {
        (self.raw, self.len())
    }
    pub(crate) fn decode(&self) -> Result<Vec<u8>> {
        let bytes = zstd::bulk::decompress(&self.data, self.raw)
            .map_err(|e| crate::engine::EngineError(e.to_string()))?;
        if bytes.len() != self.raw {
            return Err(crate::engine::EngineError("short snapshot".into()));
        }
        Ok(bytes)
    }
}
enum Head {
    Raw(Vec<u8>),
    Packed(Frame),
}
impl Head {
    fn new(raw: Vec<u8>, compress: bool) -> Self {
        if compress {
            if let Some(f) = Frame::pack(&raw) {
                return Self::Packed(f);
            }
        }
        Self::Raw(raw)
    }
    fn len(&self) -> usize {
        match self {
            Self::Raw(v) => v.len(),
            Self::Packed(f) => f.len(),
        }
    }
    fn load<E: Engine>(&self, eng: &mut E, n: usize) -> Result<()> {
        match self {
            Self::Raw(v) => eng.snap_load(&mut &v[..], n),
            Self::Packed(f) => eng.snap_load(&mut &f.decode()?[..], n),
        }
    }
}
struct Snap<S> {
    compressed: bool,
    pos: usize,
    s: S,
    used: u64,
    prio: u8,
    clean: bool,
    bytes: usize,
}

/// Identifier of a node inside [`RadixPrefixCache`]. Slot `0` is always the root.
pub type RadixNodeId = usize;

/// Exact identity of a 256-token KV block currently resident in the live engine.
#[derive(Clone, Debug, PartialEq, Eq)]
struct LiveBlock {
    block_hash: String,
    check: u64,
}

/// Rare per-session block override used only if two sessions with identical tokens had different
/// KV numerics (e.g. non-canonical ubatch split vs decode). Empty in all shared-prefix cases.
#[derive(Clone)]
struct BlockOverride {
    block_idx: usize,
    check: u64,
    bytes: Arc<Vec<u8>>,
}

/// Backing storage of a parked session inside [`RadixPrefixCache`].
enum ParkedKind {
    /// Segmented 256-token-block radix session: full blocks `0..n_full` live on ancestor
    /// [`RadixNode`]s as shared `Arc<Vec<u8>>`; only partial tail KV and recurrent/draft head
    /// snapshot are private to this session.
    Radix {
        node_id: RadixNodeId,
        block_checks: Vec<(String, u64)>,
        overrides: Vec<BlockOverride>,
        tail_kv: Vec<u8>,
        head_snap: Head,
    },
    /// Monolithic fallback for `< 256`-token sessions, engines without segmented KV
    /// (`kv_row_bytes() == 0`), or legacy monolithic `spill` mode.
    Mono { state: Vec<u8> },
}

/// A parked session stored on a [`RadixNode`].
struct ParkedSession<S> {
    approximate_prompt: bool,
    id: u64,
    tokens: Vec<u32>,
    kind: ParkedKind,
    snaps: Vec<Snap<S>>,
    clean: bool,
    prompt_len: usize,
    used: u64,
    pinned: bool,
    /// First KV position computed under `FastMode::NearLossless` decode (`None` = 100% strict).
    fast_taint_pos: Option<usize>,
    /// First KV position computed under `:turbo` prefill approximation (`None` = 100% strict prefill).
    prefill_taint_pos: Option<usize>,
}

impl<S> ParkedSession<S> {
    /// Bytes private to this session (excluding shared `RadixNode::kv_block` blocks).
    fn own_bytes(&self) -> usize {
        let snap_b: usize = self.snaps.iter().map(|s| s.bytes).sum();
        let body_b = match &self.kind {
            ParkedKind::Radix {
                overrides,
                tail_kv,
                head_snap,
                ..
            } => {
                tail_kv.len()
                    + head_snap.len()
                    + overrides.iter().map(|o| o.bytes.len()).sum::<usize>()
            }
            ParkedKind::Mono { state } => state.len(),
        };
        body_b + snap_b
    }

    fn full_blocks(&self) -> usize {
        match &self.kind {
            ParkedKind::Radix { block_checks, .. } => block_checks.len(),
            ParkedKind::Mono { .. } => 0,
        }
    }
}

/// A parked session removed from [`RadixPrefixCache`] for unparking, carrying zero-copy `Arc`
/// handles to its full-block KV buffers so an intervening `park()` + `fit_budget()` can never
/// invalidate them before `unpark()` reads them.
#[expect(clippy::type_complexity)]
struct TakenSession<S> {
    session: ParkedSession<S>,
    /// `(block_hash, check, block_tokens, kv_block_arc, clean)` for blocks `0..n_full`.
    blocks: Vec<(String, u64, Vec<u32>, Arc<Vec<u8>>, bool)>,
}

/// Maximum number of recent prompt Token #1 logits retained for exact-prompt-repeat hits across
/// live and parked sessions.
const MAX_RECENT_PROMPTS: usize = 8;

/// One node in the 256-token-block radix tree.
struct RadixNode<S> {
    id: RadixNodeId,
    parent: Option<RadixNodeId>,
    block_hash: String,
    block_check: u64,
    block_tokens: Vec<u32>,
    children: HashMap<String, RadixNodeId>,
    /// Zero-copy shared KV block bytes (`kv_rows_save(k*256, (k+1)*256)`). `None` when demoted to
    /// NVMe (`disk_ref = Some(...)`) or for the root node.
    kv_block: Option<Arc<Vec<u8>>>,
    /// Optional disk `StateStore` reference `(chain_hash, content_checksum)` retained across RAM
    /// demotion for RAM<->NVMe tiering.
    disk_ref: Option<(String, String)>,
    pinned: bool,
    clean: bool,
    /// True when this block was populated from KV rows at or past `fast_taint_pos`; never served
    /// as a strict block to `StateStore` CoW restore.
    fast_tainted: bool,
    last_used: u64,
    sessions: Vec<ParkedSession<S>>,
}

impl<S> RadixNode<S> {
    fn root() -> Self {
        RadixNode {
            id: 0,
            parent: None,
            block_hash: String::new(),
            block_check: 0,
            block_tokens: Vec::new(),
            children: HashMap::new(),
            kv_block: None,
            disk_ref: None,
            pinned: false,
            clean: true,
            fast_tainted: false,
            last_used: 0,
            sessions: Vec::new(),
        }
    }
}

/// Snapshot of the unified radix tree's memory and deduplication metrics.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RadixStats {
    /// Non-root nodes currently in the radix tree (resident + disk-demoted).
    pub nodes: usize,
    /// Unique 256-token KV blocks currently resident in RAM (`kv_block.is_some()`).
    pub resident_blocks: usize,
    /// Blocks demoted from RAM (`kv_block.is_none()`) while retaining a disk `StateStore` ref.
    pub demoted_blocks: usize,
    /// Nodes pinned against LRU eviction (`PRIO_ANCHOR` / explicit pin).
    pub pinned_blocks: usize,
    /// Parked sessions currently indexed in the radix tree.
    pub sessions: usize,
    /// Sum of full-block references across all parked sessions (compare with `resident_blocks`
    /// to measure CoW deduplication).
    pub shared_block_refs: usize,
    /// Unique RAM bytes held by the radix tree (unique KV blocks + private session tails/snaps).
    pub ram_bytes: usize,
    /// Cumulative KV blocks skipped during CoW session fork because they were already live.
    pub cow_blocks_skipped: u64,
    /// Cumulative divergent KV blocks loaded into the engine during CoW session fork.
    pub cow_blocks_loaded: u64,
    /// Cumulative RAM->NVMe block demotions (`kv_block` dropped to `None`, `disk_ref` kept).
    pub demotions: u64,
}

/// Result of an `O(depth)` longest-prefix match in [`RadixPrefixCache`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RadixMatch {
    node_id: RadixNodeId,
    session_id: u64,
    pos: usize,
    prefill_tainted: bool,
}

/// A non-mutating choice. Consume before changing the radix tree or engine.
pub(crate) struct RamPlan {
    live: usize,
    live_snap: usize,
    parked: Option<RadixMatch>,
    pub(crate) restore_ms: f64,
}

impl RamPlan {
    pub(crate) fn pos(&self) -> usize {
        self.parked.map_or(self.live, |m| m.pos)
    }
}

/// Unified 256-token-block radix tree for parked sessions with zero-copy `Arc<Vec<u8>>` CoW KV
/// sharing, pinned anchors, LRU leaf eviction, and RAM<->NVMe `disk_ref` tiering.
pub struct RadixPrefixCache<S> {
    approximate_prompt: bool,
    identity_hash: String,
    nodes: Vec<Option<RadixNode<S>>>,
    free_ids: Vec<RadixNodeId>,
    next_session_id: u64,
    cow_blocks_skipped: u64,
    cow_blocks_loaded: u64,
    demotions: u64,
}

impl<S> Default for RadixPrefixCache<S> {
    fn default() -> Self {
        Self::new("radix-root")
    }
}

impl<S> RadixPrefixCache<S> {
    pub fn new(identity_hash: impl Into<String>) -> Self {
        RadixPrefixCache {
            approximate_prompt: false,
            identity_hash: identity_hash.into(),
            nodes: vec![Some(RadixNode::root())],
            free_ids: Vec::new(),
            next_session_id: 1,
            cow_blocks_skipped: 0,
            cow_blocks_loaded: 0,
            demotions: 0,
        }
    }

    pub fn identity_hash(&self) -> &str {
        &self.identity_hash
    }

    /// Update the chain root hash (`h_0`, e.g. `StateStore::id.hash`) when no radix blocks are
    /// loaded yet; if non-root nodes already exist with a different identity, clears them so
    /// chain hashes never mix identities.
    pub fn set_identity_hash(&mut self, hash: impl Into<String>) {
        let hash = hash.into();
        if self.identity_hash == hash {
            return;
        }
        self.identity_hash = hash;
        // Re-root cleanly if any non-root block nodes exist under the old hash chain.
        if self.nodes.iter().skip(1).any(Option::is_some) {
            let root_sessions = std::mem::take(&mut self.node_mut(0).sessions);
            self.nodes.clear();
            self.free_ids.clear();
            let mut root = RadixNode::root();
            root.sessions = root_sessions;
            self.nodes.push(Some(root));
        }
    }

    fn node(&self, id: RadixNodeId) -> &RadixNode<S> {
        self.nodes[id].as_ref().expect("valid radix node id")
    }

    fn node_mut(&mut self, id: RadixNodeId) -> &mut RadixNode<S> {
        self.nodes[id].as_mut().expect("valid radix node id")
    }

    fn alloc_node(&mut self, mut node: RadixNode<S>) -> RadixNodeId {
        if let Some(id) = self.free_ids.pop() {
            node.id = id;
            self.nodes[id] = Some(node);
            id
        } else {
            let id = self.nodes.len();
            node.id = id;
            self.nodes.push(Some(node));
            id
        }
    }

    fn alloc_session_id(&mut self) -> u64 {
        let id = self.next_session_id;
        self.next_session_id += 1;
        id
    }

    /// Compute chain hashes for the full 256-token blocks of `tokens` under this tree's identity.
    pub fn chain_for(&self, tokens: &[u32]) -> Vec<String> {
        block_chain(&self.identity_hash, tokens)
    }

    /// Walk existing nodes along `tokens`'s full-block chain, returning the deepest matched node
    /// id and the number of full blocks matched (`0..=tokens.len()/256`).
    fn walk_existing(&self, tokens: &[u32]) -> (RadixNodeId, usize, Vec<String>) {
        let hs = self.chain_for(tokens);
        let mut cur = 0usize;
        let mut matched = 0usize;
        for (k, h) in hs.iter().enumerate() {
            let Some(&child_id) = self.node(cur).children.get(h) else {
                break;
            };
            let child = self.node(child_id);
            let blk = &tokens[k * RADIX_BLOCK..(k + 1) * RADIX_BLOCK];
            if child.block_tokens.as_slice() != blk {
                break;
            }
            cur = child_id;
            matched = k + 1;
        }
        (cur, matched, hs)
    }

    /// Return a clone of the shared `Arc<Vec<u8>>` KV block at `block_idx` along `tokens`'s chain.
    pub fn block_arc(&self, tokens: &[u32], block_idx: usize) -> Option<Arc<Vec<u8>>> {
        let hs = self.chain_for(tokens);
        if block_idx >= hs.len() {
            return None;
        }
        let mut cur = 0usize;
        for (k, h) in hs.iter().enumerate().take(block_idx + 1) {
            let &child_id = self.node(cur).children.get(h)?;
            let child = self.node(child_id);
            let blk = &tokens[k * RADIX_BLOCK..(k + 1) * RADIX_BLOCK];
            if child.block_tokens.as_slice() != blk {
                return None;
            }
            cur = child_id;
        }
        self.node(cur).kv_block.clone()
    }

    /// Return a RAM-resident strict-clean `Arc<Vec<u8>>` KV block at `block_idx` matching the
    /// exact `StateStore` `(chain_hash, checksum_16hex)` prefix chain `blocks[0..=block_idx]`,
    /// with zero SHA-256 recomputation. Never returns fast-tainted blocks.
    pub fn block_arc_by_chain(
        &self,
        blocks: &[(String, String)],
        block_idx: usize,
    ) -> Option<Arc<Vec<u8>>> {
        let (_, want_hex) = blocks.get(block_idx)?;
        let want_check = u64::from_str_radix(want_hex, 16).ok()?;
        let mut cur = 0usize;
        for (h, _) in blocks.iter().take(block_idx + 1) {
            cur = *self.node(cur).children.get(h)?;
        }
        let node = self.node(cur);
        if node.fast_tainted || node.block_check != want_check {
            return None;
        }
        node.kv_block.clone()
    }

    /// Return the retained NVMe `StateStore` reference `(chain_hash, content_checksum)` for
    /// `block_idx` along `tokens`'s chain (present even after RAM demotion).
    pub fn block_disk_ref(&self, tokens: &[u32], block_idx: usize) -> Option<&(String, String)> {
        let hs = self.chain_for(tokens);
        if block_idx >= hs.len() {
            return None;
        }
        let mut cur = 0usize;
        for (k, h) in hs.iter().enumerate().take(block_idx + 1) {
            let &child_id = self.node(cur).children.get(h)?;
            let child = self.node(child_id);
            let blk = &tokens[k * RADIX_BLOCK..(k + 1) * RADIX_BLOCK];
            if child.block_tokens.as_slice() != blk {
                return None;
            }
            cur = child_id;
        }
        self.node(cur).disk_ref.as_ref()
    }

    /// Attach `StateStore` `(chain_hash, content_checksum)` disk references onto matching nodes
    /// along `tokens`'s full-block chain (creating disk-only placeholder nodes if not yet in RAM),
    /// enabling clean RAM->NVMe demotion without losing the tree path.
    pub fn attach_disk_refs(&mut self, tokens: &[u32], refs: &[(String, String)], clock: u64) {
        let hs = self.chain_for(tokens);
        let n = hs.len().min(refs.len());
        let mut cur = 0usize;
        for k in 0..n {
            let h = &hs[k];
            let blk = &tokens[k * RADIX_BLOCK..(k + 1) * RADIX_BLOCK];
            let next_id = if let Some(&cid) = self.node(cur).children.get(h) {
                if self.node(cid).block_tokens.as_slice() != blk {
                    break;
                }
                cid
            } else {
                let nid = self.alloc_node(RadixNode {
                    id: 0,
                    parent: Some(cur),
                    block_hash: h.clone(),
                    block_check: 0,
                    block_tokens: blk.to_vec(),
                    children: HashMap::new(),
                    kv_block: None,
                    disk_ref: Some(refs[k].clone()),
                    pinned: false,
                    clean: true,
                    fast_tainted: false,
                    last_used: clock,
                    sessions: Vec::new(),
                });
                self.node_mut(cur).children.insert(h.clone(), nid);
                nid
            };
            self.node_mut(next_id).disk_ref = Some(refs[k].clone());
            cur = next_id;
        }
    }

    /// Pin all existing full-block nodes along `tokens`'s prefix against LRU eviction.
    /// Returns the number of blocks pinned.
    pub fn pin_prefix(&mut self, tokens: &[u32]) -> usize {
        let hs = self.chain_for(tokens);
        let mut cur = 0usize;
        let mut count = 0usize;
        for (k, h) in hs.iter().enumerate() {
            let Some(&cid) = self.node(cur).children.get(h) else {
                break;
            };
            let blk = &tokens[k * RADIX_BLOCK..(k + 1) * RADIX_BLOCK];
            if self.node(cid).block_tokens.as_slice() != blk {
                break;
            }
            self.node_mut(cid).pinned = true;
            cur = cid;
            count += 1;
        }
        count
    }

    /// Unpin full-block nodes along `tokens`'s prefix (and any pinned sessions at those nodes).
    pub fn unpin_prefix(&mut self, tokens: &[u32]) -> usize {
        let hs = self.chain_for(tokens);
        let mut cur = 0usize;
        let mut count = 0usize;
        for (k, h) in hs.iter().enumerate() {
            let Some(&cid) = self.node(cur).children.get(h) else {
                break;
            };
            let blk = &tokens[k * RADIX_BLOCK..(k + 1) * RADIX_BLOCK];
            if self.node(cid).block_tokens.as_slice() != blk {
                break;
            }
            let n = self.node_mut(cid);
            if n.pinned {
                n.pinned = false;
                count += 1;
            }
            for s in &mut n.sessions {
                s.pinned = false;
            }
            cur = cid;
        }
        count
    }

    /// Return the longest contiguous chain of NVMe `disk_ref`s `(block_idx, hash, checksum)`
    /// along `prompt` (including blocks demoted from RAM).
    pub fn longest_disk_prefix(&self, prompt: &[u32]) -> Vec<(usize, String, String)> {
        let hs = self.chain_for(prompt);
        let mut out = Vec::new();
        let mut cur = 0usize;
        for (k, h) in hs.iter().enumerate() {
            let Some(&cid) = self.node(cur).children.get(h) else {
                break;
            };
            let child = self.node(cid);
            let blk = &prompt[k * RADIX_BLOCK..(k + 1) * RADIX_BLOCK];
            if child.block_tokens.as_slice() != blk {
                break;
            }
            if let Some((dh, dc)) = &child.disk_ref {
                out.push((k, dh.clone(), dc.clone()));
            } else {
                break;
            }
            cur = cid;
        }
        out
    }

    /// Total unique RAM bytes held by the radix tree (every shared `Arc<Vec<u8>>` block counted
    /// once, plus private session tails/snapshots/monolithic states).
    pub fn ram_bytes(&self) -> usize {
        let mut total = 0usize;
        for n in self.nodes.iter().flatten() {
            if let Some(b) = &n.kv_block {
                total = total.saturating_add(b.len());
            }
            for s in &n.sessions {
                total = total.saturating_add(s.own_bytes());
            }
        }
        total
    }

    /// RAM bytes locked in pinned nodes and pinned sessions.
    pub fn pinned_bytes(&self) -> usize {
        let mut total = 0usize;
        for n in self.nodes.iter().flatten() {
            if n.pinned {
                if let Some(b) = &n.kv_block {
                    total = total.saturating_add(b.len());
                }
            }
            for s in &n.sessions {
                if s.pinned {
                    total = total.saturating_add(s.own_bytes());
                }
            }
        }
        total
    }

    /// Inspect current radix tree metrics (nodes, resident/demoted/pinned blocks, dedup refs).
    pub fn stats(&self) -> RadixStats {
        let mut st = RadixStats {
            cow_blocks_skipped: self.cow_blocks_skipped,
            cow_blocks_loaded: self.cow_blocks_loaded,
            demotions: self.demotions,
            ..Default::default()
        };
        for n in self.nodes.iter().flatten() {
            if n.id != 0 {
                st.nodes += 1;
                if let Some(b) = &n.kv_block {
                    st.resident_blocks += 1;
                    st.ram_bytes = st.ram_bytes.saturating_add(b.len());
                } else if n.disk_ref.is_some() {
                    st.demoted_blocks += 1;
                }
                if n.pinned {
                    st.pinned_blocks += 1;
                }
            }
            for s in &n.sessions {
                st.sessions += 1;
                st.shared_block_refs += s.full_blocks();
                st.ram_bytes = st.ram_bytes.saturating_add(s.own_bytes());
            }
        }
        st
    }

    /// Collect the chain of node ids `[root_child, ..., node_id]` (length `depth`).
    fn path_ids(&self, mut node_id: RadixNodeId) -> Vec<RadixNodeId> {
        let mut rev = Vec::new();
        while node_id != 0 {
            rev.push(node_id);
            node_id = self.node(node_id).parent.expect("non-root node has parent");
        }
        rev.reverse();
        rev
    }

    /// Evaluate all sessions at `node_id` against `prompt[..lim]`, updating `best`.
    fn check_node_sessions(
        &self,
        node_id: RadixNodeId,
        prompt: &[u32],
        lim: usize,
        reuse: TaintReuse,
        best: &mut Option<RadixMatch>,
    ) {
        let n = self.node(node_id);
        for s in &n.sessions {
            if s.approximate_prompt != self.approximate_prompt {
                continue;
            }
            let eff_lim = lim.min(taint_cap_for(s.fast_taint_pos, s.prefill_taint_pos, reuse));
            let l = common_prefix(&s.tokens, prompt).min(eff_lim);
            let pos = if l == s.tokens.len() {
                l
            } else {
                deepest(&s.snaps, l)
            };
            if pos > best.map(|b| b.pos).unwrap_or(0) {
                *best = Some(RadixMatch {
                    node_id,
                    session_id: s.id,
                    pos,
                    prefill_tainted: s.prefill_taint_pos.is_some_and(|t| t < pos),
                });
            }
        }
    }

    /// Recursively inspect resident descendants of `node_id` whose block starts with the matching
    /// partial suffix of `prompt` (or holds a checkpoint inside the shared prefix).
    fn check_subtree_checkpoints(
        &self,
        node_id: RadixNodeId,
        prompt: &[u32],
        lim: usize,
        reuse: TaintReuse,
        best: &mut Option<RadixMatch>,
    ) {
        let n = self.node(node_id);
        for &cid in n.children.values() {
            let child = self.node(cid);
            if child.kv_block.is_none() {
                continue;
            }
            self.check_node_sessions(cid, prompt, lim, reuse, best);
            self.check_subtree_checkpoints(cid, prompt, lim, reuse, best);
        }
    }

    /// `O(depth)` longest-prefix match across all RAM-resident parked sessions in the radix tree.
    /// Walks down the SHA-256 block chain via `HashMap` lookups; only inspects the subtree at the
    /// deepest matched full-block node (never unrelated sibling branches).
    fn longest_match(&self, prompt: &[u32], lim: usize, reuse: TaintReuse) -> Option<RadixMatch> {
        let mut best: Option<RadixMatch> = None;
        // Root sessions (< 256 tokens or monolithic fallback)
        self.check_node_sessions(0, prompt, lim, reuse, &mut best);

        // O(depth) block-by-block SHA-256 chain descent (stops at first diverging 256-token block)
        let mut cur = 0usize;
        let mut prev_hash = self.identity_hash.clone();
        let n_full = lim / RADIX_BLOCK;
        for k in 0..n_full {
            let blk = &prompt[k * RADIX_BLOCK..(k + 1) * RADIX_BLOCK];
            let mut sha = Sha256::default();
            sha.update(prev_hash.as_bytes());
            for &t in blk {
                sha.update(&t.to_le_bytes());
            }
            let h = sha.hex();
            let Some(&cid) = self.node(cur).children.get(&h) else {
                break;
            };
            let child = self.node(cid);
            if child.kv_block.is_none() || child.block_tokens.as_slice() != blk {
                break;
            }
            cur = cid;
            prev_hash = h;
            self.check_node_sessions(cur, prompt, lim, reuse, &mut best);
        }

        // At the deepest matched full-block node `cur`, check resident children for sessions
        // whose checkpoints lie inside the matched prefix or partial next block.
        if cur != 0 {
            self.check_subtree_checkpoints(cur, prompt, lim, reuse, &mut best);
        } else {
            // Even when block 0 diverges before token 256, a child of root may share a prefix
            // < 256 tokens with a checkpoint inside block 0.
            let mut best_child = best;
            for &cid in self.node(0).children.values() {
                let child = self.node(cid);
                if child.kv_block.is_none() {
                    continue;
                }
                if !prompt.is_empty()
                    && !child.block_tokens.is_empty()
                    && child.block_tokens[0] == prompt[0]
                {
                    self.check_node_sessions(cid, prompt, lim, reuse, &mut best_child);
                    self.check_subtree_checkpoints(cid, prompt, lim, reuse, &mut best_child);
                }
            }
            best = best_child;
        }
        best
    }

    /// Take a matched session out of the tree together with zero-copy `Arc<Vec<u8>>` handles for
    /// every full block on its path.
    fn take_session(&mut self, node_id: RadixNodeId, session_id: u64) -> Option<TakenSession<S>> {
        let idx = self
            .node(node_id)
            .sessions
            .iter()
            .position(|s| s.id == session_id)?;
        let session = self.node_mut(node_id).sessions.remove(idx);
        let blocks = match &session.kind {
            ParkedKind::Radix {
                node_id: nid,
                overrides,
                ..
            } => {
                let path = self.path_ids(*nid);
                let mut out = Vec::with_capacity(path.len());
                for (k, pid) in path.into_iter().enumerate() {
                    let n = self.node(pid);
                    if let Some(ov) = overrides.iter().find(|o| o.block_idx == k) {
                        out.push((
                            n.block_hash.clone(),
                            ov.check,
                            n.block_tokens.clone(),
                            Arc::clone(&ov.bytes),
                            n.clean,
                        ));
                    } else if let Some(arc) = &n.kv_block {
                        out.push((
                            n.block_hash.clone(),
                            n.block_check,
                            n.block_tokens.clone(),
                            Arc::clone(arc),
                            n.clean,
                        ));
                    } else {
                        return None;
                    }
                }
                out
            }
            ParkedKind::Mono { .. } => Vec::new(),
        };
        Some(TakenSession { session, blocks })
    }

    /// Re-insert a taken session (e.g. when branching at a checkpoint `pos < n`), re-attaching
    /// any block node along its path that might have been pruned during an intervening `park()`.
    fn put_back_taken(&mut self, mut taken: TakenSession<S>, clock: u64) {
        if let ParkedKind::Radix { node_id, .. } = &mut taken.session.kind {
            let mut cur = 0usize;
            for (k, (h, chk, toks, arc, clean)) in taken.blocks.into_iter().enumerate() {
                let blk_tainted = min_opt(
                    taken.session.fast_taint_pos,
                    taken.session.prefill_taint_pos,
                )
                .is_some_and(|t| (k + 1) * RADIX_BLOCK > t);
                let next_id = if let Some(&cid) = self.node(cur).children.get(&h) {
                    let n = self.node_mut(cid);
                    if n.kv_block.is_none() {
                        n.kv_block = Some(arc);
                        n.block_check = chk;
                        n.clean = clean;
                        n.fast_tainted = blk_tainted;
                    }
                    n.last_used = clock;
                    cid
                } else {
                    let nid = self.alloc_node(RadixNode {
                        id: 0,
                        parent: Some(cur),
                        block_hash: h.clone(),
                        block_check: chk,
                        block_tokens: toks,
                        children: HashMap::new(),
                        kv_block: Some(arc),
                        disk_ref: None,
                        pinned: false,
                        clean,
                        fast_tainted: blk_tainted,
                        last_used: clock,
                        sessions: Vec::new(),
                    });
                    self.node_mut(cur).children.insert(h, nid);
                    nid
                };
                cur = next_id;
            }
            *node_id = cur;
            taken.session.used = clock;
            self.node_mut(cur).sessions.push(taken.session);
        } else {
            taken.session.used = clock;
            self.node_mut(0).sessions.push(taken.session);
        }
    }

    /// Remove any parked session along `tokens`'s ancestor path (including root) that is a prefix
    /// of `tokens` (superseded by the longer session). Returns whether any removed session was
    /// pinned so the caller can preserve that pin.
    fn supersede_prefixes(
        &mut self,
        path: &[RadixNodeId],
        tokens: &[u32],
        approximate: bool,
    ) -> bool {
        let mut any_pinned = false;
        for &nid in std::iter::once(&0usize).chain(path.iter()) {
            let n = self.node_mut(nid);
            n.sessions.retain(|q| {
                let superseded = approximate == q.approximate_prompt
                    && q.tokens.len() <= tokens.len()
                    && tokens.starts_with(&q.tokens);
                if superseded && q.pinned {
                    any_pinned = true;
                }
                !superseded
            });
        }
        any_pinned
    }

    /// Whether any descendant of `node_id` currently holds RAM (`kv_block.is_some()` or sessions).
    fn has_resident_descendant(&self, node_id: RadixNodeId) -> bool {
        let n = self.node(node_id);
        for &cid in n.children.values() {
            let c = self.node(cid);
            if c.kv_block.is_some()
                || !c.sessions.is_empty()
                || c.pinned
                || self.has_resident_descendant(cid)
            {
                return true;
            }
        }
        false
    }

    /// Walk up from `start_id` toward root, demoting or pruning unpinned nodes that no longer
    /// serve any session or resident descendant (skipping any node id listed in `protected`).
    fn prune_or_demote_up_except(&mut self, start_id: RadixNodeId, protected: &[RadixNodeId]) {
        let mut cur = start_id;
        while cur != 0 {
            let parent = self.node(cur).parent.expect("non-root has parent");
            if protected.contains(&cur)
                || self.node(cur).pinned
                || !self.node(cur).sessions.is_empty()
                || self.has_resident_descendant(cur)
            {
                break;
            }
            let had_ram = self.node(cur).kv_block.is_some();
            let has_disk = self.node(cur).disk_ref.is_some();
            if had_ram {
                self.node_mut(cur).kv_block = None;
                if has_disk {
                    // Clean RAM->NVMe tier demotion: keep the node and its StateStore disk_ref!
                    self.demotions += 1;
                }
            }
            if !has_disk && self.node(cur).children.is_empty() {
                let h = self.node(cur).block_hash.clone();
                self.node_mut(parent).children.remove(&h);
                self.nodes[cur] = None;
                self.free_ids.push(cur);
            }
            cur = parent;
        }
    }

    /// Walk up from `start_id` toward root, demoting or pruning unpinned nodes that no longer
    /// serve any session or resident descendant.
    fn prune_or_demote_up(&mut self, start_id: RadixNodeId) {
        self.prune_or_demote_up_except(start_id, &[]);
    }

    /// Demote one LRU unpinned `disk_ref`-backed orphan block or disk-backed parked session to
    /// NVMe (preserving `disk_ref` and never touching `protected` ancestor blocks). Returns
    /// `Some(true)` if a parked session was evicted/demoted, `Some(false)` if an orphan block was
    /// demoted, or `None` if nothing could be demoted.
    fn demote_one_lru_disk_backed(&mut self, protected: &[RadixNodeId]) -> Option<bool> {
        // 1. Prefer unpinned orphan leaf blocks already backed on NVMe (`disk_ref.is_some()`).
        let mut leaf_victim: Option<(RadixNodeId, u64)> = None;
        for n in self.nodes.iter().flatten() {
            if n.id == 0
                || n.pinned
                || n.kv_block.is_none()
                || n.disk_ref.is_none()
                || !n.sessions.is_empty()
                || protected.contains(&n.id)
                || self.has_resident_descendant(n.id)
            {
                continue;
            }
            if leaf_victim.is_none_or(|(_, u)| n.last_used < u) {
                leaf_victim = Some((n.id, n.last_used));
            }
        }
        if let Some((nid, _)) = leaf_victim {
            self.prune_or_demote_up_except(nid, protected);
            return Some(false);
        }
        // 2. Next, demote the LRU unpinned parked session whose node carries a `disk_ref` so its
        //    blocks remain resumable from NVMe via StateStore CoW restore.
        let mut sess_victim: Option<(RadixNodeId, usize, u64)> = None;
        for n in self.nodes.iter().flatten() {
            if n.id == 0 || n.disk_ref.is_none() {
                continue;
            }
            for (idx, s) in n.sessions.iter().enumerate() {
                if s.pinned {
                    continue;
                }
                if sess_victim.is_none_or(|(_, _, u)| s.used < u) {
                    sess_victim = Some((n.id, idx, s.used));
                }
            }
        }
        let (nid, idx, _) = sess_victim?;
        self.node_mut(nid).sessions.remove(idx);
        self.prune_or_demote_up_except(nid, protected);
        Some(true)
    }

    /// Evict one LRU session (preferring unpinned sessions; only evicting pinned sessions when
    /// `allow_pinned` is true), preserving any block listed in `protected`.
    fn evict_one_session_except(
        &mut self,
        allow_pinned: bool,
        protected: &[RadixNodeId],
    ) -> Option<(Vec<u32>, Option<Vec<u8>>)> {
        let mut victim: Option<(RadixNodeId, usize, u64, bool)> = None;
        for n in self.nodes.iter().flatten() {
            for (idx, s) in n.sessions.iter().enumerate() {
                if s.pinned && !allow_pinned {
                    continue;
                }
                let better = match victim {
                    None => true,
                    Some((_, _, v_used, v_pin)) => {
                        (!s.pinned && v_pin) || (s.pinned == v_pin && s.used < v_used)
                    }
                };
                if better {
                    victim = Some((n.id, idx, s.used, s.pinned));
                }
            }
        }
        let (nid, idx, _, _) = victim?;
        self.remove_session(nid, idx, allow_pinned, protected)
    }

    fn remove_session(
        &mut self,
        nid: RadixNodeId,
        idx: usize,
        allow_pinned: bool,
        protected: &[RadixNodeId],
    ) -> Option<(Vec<u32>, Option<Vec<u8>>)> {
        let sess = self.node_mut(nid).sessions.remove(idx);
        if allow_pinned && nid != 0 {
            // Unpin orphaned blocks if forced eviction (e.g. budget=0 or fair slicing reserve)
            let mut cur = nid;
            while cur != 0 {
                if protected.contains(&cur)
                    || !self.node(cur).sessions.is_empty()
                    || self.has_resident_descendant(cur)
                {
                    break;
                }
                self.node_mut(cur).pinned = false;
                cur = self.node(cur).parent.expect("non-root");
            }
        }
        self.prune_or_demote_up_except(nid, protected);
        let mono = match sess.kind {
            // Never spill fast-tainted or turbo-prefill-tainted monolithic states to the disk session cache.
            ParkedKind::Mono { state }
                if sess.fast_taint_pos.is_none() && sess.prefill_taint_pos.is_none() =>
            {
                Some(state)
            }
            _ => None,
        };
        Some((sess.tokens, mono))
    }

    /// Evict one LRU session (preferring unpinned sessions; only evicting pinned sessions when
    /// `allow_pinned` is true). Returns `(tokens, optional_mono_state)` if a session was evicted.
    fn evict_one_session(&mut self, allow_pinned: bool) -> Option<(Vec<u32>, Option<Vec<u8>>)> {
        self.evict_one_session_except(allow_pinned, &[])
    }

    /// Evict/demote one orphaned unpinned leaf KV block (skipping `protected`).
    fn evict_one_orphan_block_except(
        &mut self,
        allow_pinned: bool,
        protected: &[RadixNodeId],
    ) -> bool {
        let mut victim: Option<(RadixNodeId, u64, bool)> = None;
        for n in self.nodes.iter().flatten() {
            if n.id == 0
                || n.kv_block.is_none()
                || !n.sessions.is_empty()
                || protected.contains(&n.id)
            {
                continue;
            }
            if n.pinned && !allow_pinned {
                continue;
            }
            if self.has_resident_descendant(n.id) {
                continue;
            }
            let better = match victim {
                None => true,
                Some((_, v_used, v_pin)) => {
                    (!n.pinned && v_pin) || (n.pinned == v_pin && n.last_used < v_used)
                }
            };
            if better {
                victim = Some((n.id, n.last_used, n.pinned));
            }
        }
        let Some((nid, _, _)) = victim else {
            return false;
        };
        if allow_pinned {
            self.node_mut(nid).pinned = false;
        }
        self.prune_or_demote_up_except(nid, protected);
        true
    }

    /// Evict/demote one orphaned unpinned leaf KV block (e.g. a node whose session was already
    /// removed or unpinned). Returns `true` if a block was freed/demoted.
    fn evict_one_orphan_block(&mut self, allow_pinned: bool) -> bool {
        self.evict_one_orphan_block_except(allow_pinned, &[])
    }

    fn parked_lengths(&self) -> Vec<usize> {
        let mut v: Vec<(u64, u64, usize)> = Vec::new();
        for n in self.nodes.iter().flatten() {
            for s in &n.sessions {
                v.push((s.used, s.id, s.tokens.len()));
            }
        }
        v.sort_unstable();
        v.into_iter().map(|x| x.2).collect()
    }

    fn drop_sessions_where(&mut self, f: &dyn Fn(&[u32]) -> bool) -> usize {
        let mut dropped = 0usize;
        let mut touched = Vec::new();
        for n in self.nodes.iter_mut().flatten() {
            let before = n.sessions.len();
            n.sessions.retain(|s| !f(&s.tokens));
            let diff = before - n.sessions.len();
            if diff > 0 {
                dropped += diff;
                if n.id != 0 {
                    touched.push(n.id);
                }
            }
        }
        for nid in touched {
            if self.nodes[nid].is_some() {
                self.prune_or_demote_up(nid);
            }
        }
        dropped
    }

    #[expect(clippy::type_complexity)]
    fn drain_all(&mut self) -> Vec<(Vec<u32>, Vec<u8>, Vec<(usize, S)>)> {
        let mut out = Vec::new();
        for n in self.nodes.iter_mut().flatten() {
            for s in n.sessions.drain(..) {
                // Never persist fast-tainted or turbo-prefill-tainted states into the disk session cache.
                if s.fast_taint_pos.is_some() || s.prefill_taint_pos.is_some() {
                    continue;
                }
                let len = s.tokens.len();
                let pts = persist_points(s.snaps, len);
                if let ParkedKind::Mono { state } = s.kind {
                    out.push((s.tokens, state, pts));
                }
            }
        }
        // Reset non-root nodes cleanly
        self.nodes.truncate(1);
        self.free_ids.clear();
        if let Some(root) = self.nodes[0].as_mut() {
            root.children.clear();
            root.sessions.clear();
        }
        out
    }
}

/// A live session taken out for the length of one ephemeral (LAN share) or suspended (fair
/// slicing) request.
pub struct Held<S> {
    approximate_prompt: bool,
    tokens: Vec<u32>,
    state: Vec<u8>,
    snaps: Vec<Snap<S>>,
    clean: bool,
    prompt_len: usize,
    used: u64,
    low_water: usize,
    fast_taint_pos: Option<usize>,
    prefill_taint_pos: Option<usize>,
}

impl<S> Held<S> {
    /// RAM the held session takes (its state copy and its checkpoints).
    pub fn bytes(&self) -> usize {
        self.state.capacity()
            + self.tokens.capacity() * size_of::<u32>()
            + self.snaps.iter().map(|s| s.bytes).sum::<usize>()
    }
    /// Its length in tokens.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

#[derive(Clone, Debug, Default)]
pub struct CacheStats {
    pub snapshot_zstd_stored: u64,
    pub snapshot_zstd_raw_bytes: u64,
    pub snapshot_zstd_compressed_bytes: u64,
    pub snapshot_zstd_restores: u64,
    pub parks: u64,
    pub unparks: u64,
    pub park_evictions: u64,
    pub park_ms: f64,
    pub unpark_ms: f64,
    /// LONG-CTX: sessions parked to the disk session cache (streamed, no RAM copy)
    pub disk_parks: u64,
    pub disk_park_ms: f64,
    /// Intermediate snapshots (`PRIO_TURN` / `PRIO_PRETHINK` / `PRIO_TAIL`) stripped during
    /// `park_radix` under budget pressure so concurrent agent threads park without silent drop.
    pub park_snaps_stripped: u64,
}

impl CacheStats {
    fn record_frame(&mut self, (raw, stored): (usize, usize)) {
        self.snapshot_zstd_stored += 1;
        self.snapshot_zstd_raw_bytes += raw as u64;
        self.snapshot_zstd_compressed_bytes += stored as u64;
    }
}
pub struct PrefixCache<S> {
    pub(crate) zstd: bool,
    /// tokens currently in the engine state (KV positions 0..len)
    pub tokens: Vec<u32>,
    /// every position <= tokens.len()
    snaps: Vec<Snap<S>>,
    pub max_snapshots: usize,
    clock: u64,
    /// The live state is bit-identical to a prefill of `tokens` from position 0 in
    /// ubatch-sized chunks (true after a reset, after restoring a clean snapshot, and while
    /// prefills continue on the ubatch grid; false after any decode step).
    pub clean: bool,
    /// tokens of `tokens` that came from prompts (the rest is generated text of the last
    /// request); parking is decided on lost prompt tokens
    pub prompt_len: usize,
    /// Unified 256-token-block radix tree holding all parked sessions (shared `Arc` CoW KV).
    pub radix: RadixPrefixCache<S>,
    pub(crate) request_mode: crate::engine::FastMode,
    /// Verified `(block_hash, check64)` of full 256-token blocks currently in the live engine's
    /// KV slots `0..live_blocks.len()*256`, used for fast CoW session fork (skipping shared KV).
    live_blocks: Vec<LiveBlock>,
    /// Cached Token #1 logits of recent evaluated prompts `(hash, len, logits, prefill_tainted)`
    /// (LRU, capped at `MAX_RECENT_PROMPTS`) so exact prompt repeats remain instant across both
    /// live and parked sessions when the final `T=1` prompt pass is folded into prefill.
    /// Entries with `prefill_tainted == true` are ONLY served to `:turbo` requests.
    recent_prompts: Vec<(String, usize, Vec<f32>, bool)>,
    /// RAM for parked sessions in bytes (0: parking off). ONE budget: the parked sessions and the
    /// sessions of suspended generations (`reserved`) share it.
    pub park_budget: usize,
    /// Bytes of this budget taken by sessions held outside the cache for suspended generations
    /// (fair slicing: state copy + checkpoints of each).
    pub reserved: usize,
    /// park the live session when a request would drop at least this many of its prompt tokens
    pub park_min: usize,
    /// turn checkpoints kept at most (the least recently used one goes first)
    pub max_turn: usize,
    /// v0.1.3 pre-think checkpoints kept at most (RAM only; `--pre-think-snapshots`, 0 = off)
    pub max_pre: usize,
    /// v0.1.4 user-message-start checkpoints kept at most (`--user-snapshots`, 0 = off)
    pub max_user: usize,
    /// v0.2.0 H4 client snapshot points kept at most per session
    pub max_snap: usize,
    /// bumped on every change of the live state (tokens appended, a restore, a reset, an adopt)
    pub epoch: u64,
    pub stats: CacheStats,
    /// keep parked sessions evicted from RAM in `spilled` (the worker writes them to the
    /// legacy session cache on disk)
    pub spill: bool,
    pub spilled: Vec<(Vec<u32>, Vec<u8>)>,
    /// LONG-CTX: a session whose state is at least this many bytes is parked to the disk
    /// session cache by the worker instead of copied into RAM. 0 = off.
    pub park_disk_min: usize,
    /// set by the worker after a disk park: the next `prepare` does not park again
    pub skip_park_once: bool,
    /// where the last `prepare` found its prefix: none|live|checkpoint|parked|parked-checkpoint
    pub last_src: &'static str,
    /// CACHE-PERFECT P2: the lowest length `tokens` had since the state store last marked it
    pub low_water: usize,
    /// v0.5.10: first KV position decoded under `FastMode::NearLossless` (`None` = 100% strict).
    /// `Strict` requests clamp prefix reuse to `<= fast_taint_pos` and disk stores never persist
    /// KV past `min(fast_taint_pos, prefill_taint_pos)`.
    pub fast_taint_pos: Option<usize>,
    /// v0.5.19: first KV position prefilled under `:turbo` prefill approximation (e.g. Skip-Token
    /// MoE; `None` = 100% strict prefill). BOTH `:strict` and `:fast` clamp prefix reuse to
    /// `<= prefill_taint_pos`; disk stores never persist KV past `strict_taint_pos()`.
    pub prefill_taint_pos: Option<usize>,
}

fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Checkpoints of a session written to the disk cache besides its full state: the deepest
/// query/anchor checkpoint and the deepest turn/tail one. At most two, below the session's length,
/// deepest first.
fn persist_points<S>(snaps: Vec<Snap<S>>, n: usize) -> Vec<(usize, S)> {
    let mut hi: Option<Snap<S>> = None;
    let mut lo: Option<Snap<S>> = None;
    for s in snaps.into_iter().filter(|s| s.pos < n) {
        let slot = if rank(s.prio) >= PRIO_QUERY && s.prio != PRIO_USER {
            &mut hi
        } else {
            &mut lo
        };
        if slot.as_ref().is_none_or(|b| s.pos > b.pos) {
            *slot = Some(s);
        }
    }
    let mut v: Vec<(usize, S)> = hi.into_iter().chain(lo).map(|s| (s.pos, s.s)).collect();
    v.sort_by_key(|a| std::cmp::Reverse(a.0));
    v.dedup_by(|a, b| a.0 == b.0);
    v
}

/// Deepest checkpoint position in `snaps` that is `<= limit` (0 if none).
fn deepest<S>(snaps: &[Snap<S>], limit: usize) -> usize {
    snaps
        .iter()
        .filter(|s| s.pos <= limit)
        .map(|s| s.pos)
        .max()
        .unwrap_or(0)
}

impl<S> PrefixCache<S> {
    pub fn new(max_snapshots: usize) -> Self {
        PrefixCache {
            zstd: std::env::var("OXE_SNAPSHOT_DELTA_ZSTD").is_ok_and(|v| v.trim() == "1"),
            tokens: Vec::new(),
            snaps: Vec::new(),
            max_snapshots,
            clock: 0,
            clean: true,
            prompt_len: 0,
            radix: RadixPrefixCache::default(),
            request_mode: crate::engine::FastMode::Strict,
            live_blocks: Vec::new(),
            recent_prompts: Vec::new(),
            park_budget: 0,
            reserved: 0,
            park_min: 512,
            max_turn: 4,
            max_pre: 2,
            max_user: 0,
            max_snap: MAX_SNAP,
            epoch: 0,
            stats: CacheStats::default(),
            spill: false,
            spilled: Vec::new(),
            park_disk_min: 0,
            skip_park_once: false,
            last_src: "none",
            low_water: 0,
            fast_taint_pos: None,
            prefill_taint_pos: None,
        }
    }

    /// Record that KV positions `>= pos` were computed with fast experts or relaxed decode.
    pub fn mark_fast_taint(&mut self, pos: usize) {
        self.fast_taint_pos = Some(match self.fast_taint_pos {
            Some(cur) => cur.min(pos),
            None => pos,
        });
    }

    /// Record that KV positions `>= pos` were prefilled under `:turbo` prefill approximation.
    pub fn mark_prefill_taint(&mut self, pos: usize) {
        self.prefill_taint_pos = Some(match self.prefill_taint_pos {
            Some(cur) => cur.min(pos),
            None => pos,
        });
    }

    /// Earliest KV position tainted by fast experts, fast decode or turbo prefill (`None` = 100% strict).
    pub fn strict_taint_pos(&self) -> Option<usize> {
        min_opt(self.fast_taint_pos, self.prefill_taint_pos)
    }

    /// Clear `fast_taint_pos` / `prefill_taint_pos` once the live state is rewound to `pos <= taint`.
    pub fn clamp_taint_to(&mut self, pos: usize) {
        if self.fast_taint_pos.is_some_and(|t| pos <= t) {
            self.fast_taint_pos = None;
        }
        if self.prefill_taint_pos.is_some_and(|t| pos <= t) {
            self.prefill_taint_pos = None;
        }
    }

    // Share the bounded LRU across precisions, but never reuse the other
    // graph's logits when a parked session is brought back.
    fn logit_key(&self, prompt: &[u32]) -> String {
        let mut key = prompt_hash(prompt);
        if self.radix.approximate_prompt {
            key.push_str("-approximate");
        }
        key
    }

    /// Record the strict-prefilled Token #1 logits of the prompt just evaluated so an exact prompt
    /// repeat can reuse them directly without an extra `T=1` decode pass.
    pub fn record_last_prompt(&mut self, prompt: &[u32], logits: &[f32]) {
        let h = self.logit_key(prompt);
        let len = prompt.len();
        self.recent_prompts
            .retain(|(eh, el, _, tainted)| *tainted || *el != len || *eh != h);
        if self.recent_prompts.len() >= MAX_RECENT_PROMPTS {
            self.recent_prompts.remove(0);
        }
        self.recent_prompts.push((h, len, logits.to_vec(), false));
    }

    /// Record `:turbo`-prefill-tainted Token #1 logits so `:turbo -> :turbo` exact prompt repeats
    /// remain instant while `:strict` and `:fast` never observe approximate logits.
    pub fn record_last_prompt_turbo(&mut self, prompt: &[u32], logits: &[f32]) {
        let h = self.logit_key(prompt);
        let len = prompt.len();
        // Keep any clean strict entry intact; only replace an existing turbo-tainted entry.
        self.recent_prompts
            .retain(|(eh, el, _, tainted)| !(*el == len && *eh == h && *tainted));
        if self.recent_prompts.len() >= MAX_RECENT_PROMPTS {
            self.recent_prompts.remove(0);
        }
        self.recent_prompts.push((h, len, logits.to_vec(), true));
    }

    pub fn clear_last_prompt(&mut self) {
        self.recent_prompts.clear();
    }

    /// Return the cached clean Token #1 logits if `prompt` matches a recently recorded prompt
    /// `(prompt_hash, prompt_len)`. Never returns `:turbo`-prefill-tainted logits.
    pub fn cached_prompt_logits(&self, prompt: &[u32]) -> Option<&[f32]> {
        self.cached_prompt_logits_for(prompt, TaintReuse::Strict)
    }

    /// Return the cached Token #1 logits permitted under `reuse` (`TaintReuse::Turbo` may reuse
    /// turbo-prefill-tainted logits; `Strict` and `Fast` only accept clean logits).
    pub fn cached_prompt_logits_for(&self, prompt: &[u32], reuse: TaintReuse) -> Option<&[f32]> {
        let [clean, turbo] = self.prompt_logit_indices(prompt, reuse);
        Some(&self.recent_prompts[clean.or(turbo)?].2)
    }

    // Look up both tiers with a single prompt hash. Indices are valid until
    // the next LRU mutation. Copy only the row matching the selected KV.
    fn prompt_logit_indices(&self, prompt: &[u32], reuse: TaintReuse) -> [Option<usize>; 2] {
        let mut rows = [None; 2];
        let mut key = None;
        for (i, (hash, len, logits, tainted)) in self.recent_prompts.iter().enumerate() {
            if *len == 0
                || *len != prompt.len()
                || logits.is_empty()
                || (*tainted && reuse != TaintReuse::Turbo)
            {
                continue;
            }
            if hash == key.get_or_insert_with(|| self.logit_key(prompt)) {
                rows[usize::from(*tainted)] = Some(i);
            }
        }
        rows
    }

    pub(crate) fn touch_turns(&mut self, points: &[usize]) {
        self.clock += 1;
        for s in &mut self.snaps {
            if s.prio == PRIO_TURN && points.contains(&s.pos) {
                s.used = self.clock;
            }
        }
    }

    /// Whether a live snapshot exists at exact position `pos`.
    pub fn has_snapshot_at(&self, pos: usize) -> bool {
        self.snaps.iter().any(|s| s.pos == pos)
    }

    /// Fast path for exact-prompt-repeat hits when the final `T=1` prompt pass is folded:
    /// if `prompt` matches a cached `(prompt_hash, prompt_len, logits)` entry AND the exact state
    /// at `prompt.len()` is reachable in RAM (live state, live checkpoint, or parked radix
    /// session), restores to `prompt.len()` and returns the cached bit-identical Token #1 logits
    /// with zero forward passes.
    pub fn try_exact_prompt_repeat<E: Engine<Snapshot = S>>(
        &mut self,
        eng: &mut E,
        prompt: &[u32],
    ) -> Result<Option<Vec<f32>>> {
        self.try_exact_prompt_repeat_with_taint(eng, prompt, TaintReuse::Strict)
    }

    /// [`PrefixCache::try_exact_prompt_repeat`] with `allow_fast_taint`: when `false` (`Strict`),
    /// never reuses a state whose KV is fast-tainted or turbo-prefill-tainted below `prompt.len()`.
    pub fn try_exact_prompt_repeat_for<E: Engine<Snapshot = S>>(
        &mut self,
        eng: &mut E,
        prompt: &[u32],
        allow_fast_taint: bool,
    ) -> Result<Option<Vec<f32>>> {
        let reuse = if allow_fast_taint {
            TaintReuse::Fast
        } else {
            TaintReuse::Strict
        };
        self.try_exact_prompt_repeat_with_taint(eng, prompt, reuse)
    }

    /// Two-tier taint-aware exact-prompt-repeat fast path (`Strict`, `Fast`, or `Turbo`).
    pub fn try_exact_prompt_repeat_with_taint<E: Engine<Snapshot = S>>(
        &mut self,
        eng: &mut E,
        prompt: &[u32],
        reuse: TaintReuse,
    ) -> Result<Option<Vec<f32>>> {
        let n = prompt.len();
        let rows = self.prompt_logit_indices(prompt, reuse);
        if rows == [None, None] {
            return Ok(None);
        }
        let taint_cap = taint_cap_for(self.fast_taint_pos, self.prefill_taint_pos, reuse);
        let sparse = self.prefill_taint_pos.is_some_and(|t| t < n);
        if let Some(i) =
            rows[usize::from(sparse)].filter(|_| n <= taint_cap && self.tokens.starts_with(prompt))
        {
            let logits = self.recent_prompts[i].2.clone();
            if self.tokens.len() == n {
                self.clock += 1;
                self.last_src = "live";
                return Ok(Some(logits));
            }
            if self.has_snapshot_at(n) || eng.hot_position(prompt) == n {
                self.clock += 1;
                self.restore_live(eng, n)?;
                self.last_src = "checkpoint";
                return Ok(Some(logits));
            }
            if supports_exact_kv_truncate(eng) {
                self.clock += 1;
                if self.truncate_live(eng, n).is_ok() {
                    self.last_src = "kv-truncate";
                    return Ok(Some(logits));
                }
            }
        }
        // Check parked sessions in the radix tree for an exact checkpoint/end at `n`.
        if let Some(m) = self
            .radix
            .longest_match(prompt, n, reuse)
            .filter(|m| m.pos == n)
        {
            let Some(i) = rows[usize::from(m.prefill_tainted)] else {
                return Ok(None);
            };
            let logits = self.recent_prompts[i].2.clone();
            if let Some(taken) = self.radix.take_session(m.node_id, m.session_id) {
                self.clock += 1;
                let skip_park = std::mem::take(&mut self.skip_park_once);
                if !skip_park {
                    self.park(eng, 0)?;
                }
                let full = n == taken.session.tokens.len();
                let got = self.unpark(eng, taken, n)?;
                if got == n {
                    self.last_src = if full { "parked" } else { "parked-checkpoint" };
                    return Ok(Some(logits));
                }
            }
        }
        Ok(None)
    }

    /// Wire the `StateStore` identity hash (`h_0`) into the radix tree so block chain hashes
    /// match `state_store::chain` identically.
    pub fn set_radix_identity(&mut self, id_hash: impl Into<String>) {
        self.radix.set_identity_hash(id_hash);
    }

    /// Attach persisted `StateStore` block references `(chain_hash, checksum)` to the radix tree
    /// for RAM<->NVMe tiering.
    pub fn attach_disk_refs(&mut self, tokens: &[u32], refs: &[(String, String)]) {
        self.clock += 1;
        let clock = self.clock;
        self.radix.attach_disk_refs(tokens, refs, clock);
    }

    /// Pin the full-block radix nodes of `tokens` (e.g. system+tools anchor) against LRU eviction.
    pub fn pin_radix_prefix(&mut self, tokens: &[u32]) -> usize {
        self.radix.pin_prefix(tokens)
    }

    /// Current radix tree deduplication, residency, pinning, and CoW fork counters.
    pub fn radix_stats(&self) -> RadixStats {
        self.radix.stats()
    }

    /// Estimate CoW savings without cloning block hashes or formatting checksums.
    pub(crate) fn shared_strict_rows(&self, blocks: &[(String, String)]) -> usize {
        let cap = self
            .strict_taint_pos()
            .unwrap_or(self.tokens.len())
            .min(self.tokens.len());
        self.live_blocks
            .iter()
            .take(cap / RADIX_BLOCK)
            .zip(blocks)
            .take_while(|(live, (hash, check))| {
                live.block_hash == *hash && u64::from_str_radix(check, 16).ok() == Some(live.check)
            })
            .count()
            * RADIX_BLOCK
    }

    /// Verified `(block_hash, checksum_16hex)` of currently live strict-clean blocks in the engine
    /// (`<= eng_n_past / 256` and `<= min(fast_taint_pos, prefill_taint_pos) / 256`), for `StateStore` delta-block CoW.
    pub fn live_blocks_hex(&self, eng_n_past: usize) -> Vec<(String, String)> {
        let cap_pos = self
            .strict_taint_pos()
            .map_or(eng_n_past, |t| eng_n_past.min(t));
        let cap = (cap_pos / RADIX_BLOCK).min(self.live_blocks.len());
        self.live_blocks[..cap]
            .iter()
            .map(|lb| (lb.block_hash.clone(), format!("{:016x}", lb.check)))
            .collect()
    }

    /// Synchronize the live engine's verified block list from `StateStore` `(chain_hash, hex_c)`
    /// pairs (after persist, adopt, or CoW restore) so subsequent radix and `StateStore` CoW
    /// forks skip every already-live block in 0.00 ms.
    pub fn set_live_blocks_hex(&mut self, blocks: &[(String, String)]) {
        self.live_blocks.clear();
        self.live_blocks.reserve(blocks.len());
        for (h, c) in blocks {
            if let Ok(chk) = u64::from_str_radix(c, 16) {
                self.live_blocks.push(LiveBlock {
                    block_hash: h.clone(),
                    check: chk,
                });
            } else {
                break;
            }
        }
    }

    /// Look up a RAM-resident strict-clean `Arc<Vec<u8>>` block in the radix tree by its
    /// `StateStore` `(chain_hash, checksum_16hex)` prefix chain.
    pub fn radix_block_by_chain(
        &self,
        blocks: &[(String, String)],
        block_idx: usize,
    ) -> Option<Arc<Vec<u8>>> {
        self.radix.block_arc_by_chain(blocks, block_idx)
    }

    /// Pure check: whether [`PrefixCache::prepare_for`] would reset the live engine to 0
    /// (no usable live prefix and no parked radix hit), which lets `Worker` defer `eng.reset()`
    /// so `StateStore::load_cancellable_cow` can CoW-skip shared live prefix blocks in place.
    pub fn would_reset_live<E: Engine<Snapshot = S>>(
        &self,
        eng: &E,
        prompt: &[u32],
        allow_fast_taint: bool,
    ) -> bool {
        let reuse = if allow_fast_taint {
            TaintReuse::Fast
        } else {
            TaintReuse::Strict
        };
        self.would_reset_live_with_taint(eng, prompt, reuse)
    }

    pub fn would_reset_live_with_taint<E: Engine<Snapshot = S>>(
        &self,
        eng: &E,
        prompt: &[u32],
        reuse: TaintReuse,
    ) -> bool {
        if prompt.is_empty() || self.tokens.is_empty() {
            return false;
        }
        let lim = prompt.len() - 1;
        let lcp = common_prefix(&self.tokens, prompt);
        let taint_cap = taint_cap_for(self.fast_taint_pos, self.prefill_taint_pos, reuse);
        let limit = lcp.min(lim).min(taint_cap);
        if limit == self.tokens.len() {
            return false;
        }
        let raw_live_snap = deepest(&self.snaps, limit).max(eng.turn_position(&prompt[..limit]));
        let live_snap = if self.tokens.len() > 256 && raw_live_snap < 64 {
            0
        } else {
            raw_live_snap
        };
        let can_truncate = limit > live_snap && limit >= 64 && supports_exact_kv_truncate(eng);
        let live = if can_truncate { limit } else { live_snap };
        if live > 0 {
            return false;
        }
        self.radix
            .longest_match(prompt, lim, reuse)
            .is_none_or(|m| m.pos == 0)
    }

    /// Park the currently live session (honoring `skip_park_once` / `park_budget`) WITHOUT
    /// resetting the engine, so an immediately following `StateStore` delta-block CoW restore can
    /// skip any leading prefix blocks still resident in `eng`.
    pub fn park_for_cow_restore<E: Engine<Snapshot = S>>(&mut self, eng: &mut E) -> Result<()> {
        self.clock += 1;
        let skip_park = std::mem::take(&mut self.skip_park_once);
        if !skip_park {
            self.park(eng, 0)?;
        }
        Ok(())
    }

    pub fn snapshot_positions(&self) -> Vec<usize> {
        let mut v: Vec<usize> = self.snaps.iter().map(|s| s.pos).collect();
        v.sort_unstable();
        v
    }

    /// (position, priority) of every live checkpoint, by position.
    pub fn snapshot_info(&self) -> Vec<(usize, u8)> {
        let mut v: Vec<(usize, u8)> = self.snaps.iter().map(|s| (s.pos, s.prio)).collect();
        v.sort_unstable();
        v
    }

    /// H4: whether the live session holds a checkpoint at `pos` that is retained at least like a
    /// client snapshot point (class snap, or an anchor / compaction cut already there: same rank).
    pub fn holds_point(&self, pos: usize) -> bool {
        self.snaps
            .iter()
            .any(|s| s.pos == pos && rank(s.prio) >= rank(PRIO_SNAP))
    }

    /// H4 for a point the request did not evaluate (it lies inside the reused prefix, below the live
    /// end): an existing checkpoint exactly at `pos` takes the snap class.
    pub fn promote_snap(&mut self, pos: usize) -> bool {
        if self.max_snap == 0 || !self.snaps.iter().any(|s| s.pos == pos) {
            return false;
        }
        self.clock += 1;
        let clock = self.clock;
        let s = self.snaps.iter_mut().find(|s| s.pos == pos).unwrap();
        s.used = clock;
        if rank(PRIO_SNAP) > rank(s.prio) {
            s.prio = PRIO_SNAP;
        }
        while self.snaps.iter().filter(|s| s.prio == PRIO_SNAP).count() > self.max_snap {
            let Some((i, _)) = self
                .snaps
                .iter()
                .enumerate()
                .filter(|(_, s)| s.prio == PRIO_SNAP && s.pos != pos)
                .min_by_key(|(_, s)| s.used)
            else {
                break;
            };
            self.snaps.remove(i);
        }
        true
    }

    /// Token counts of the parked sessions (most recently used last).
    pub fn parked_lengths(&self) -> Vec<usize> {
        self.radix.parked_lengths()
    }

    pub(crate) fn prefix_bytes(&self) -> usize {
        self.radix
            .nodes
            .iter()
            .flatten()
            .filter_map(|n| n.kv_block.as_ref())
            .map(|b| b.len())
            .sum()
    }
    pub(crate) fn reclaim_orphans(&mut self, need: usize, limit: usize) -> usize {
        let before = self.parked_bytes();
        for _ in 0..limit {
            if before.saturating_sub(self.parked_bytes()) >= need
                || !self.radix.evict_one_orphan_block(false)
            {
                break;
            }
        }
        before.saturating_sub(self.parked_bytes())
    }
    pub(crate) fn elastic_entries(&self, limit: usize) -> Vec<crate::memory_governor::Entry> {
        let sessions = || self.radix.nodes.iter().flatten().flat_map(|n| &n.sessions);
        let recent = sessions().map(|s| s.used).max().unwrap_or(0);
        crate::memory_governor::cheapest(
            sessions()
                .filter(|s| !s.pinned)
                .map(|s| crate::memory_governor::Entry {
                    id: Some(s.id),
                    bytes: s.own_bytes(),
                    reuse: 1. / (1. + recent.saturating_sub(s.used) as f64),
                    // Approximate replay at 1k tokens/s. Shared blocks are charged once.
                    saved_ms: s.tokens.len() as f64,
                }),
            limit,
        )
    }
    pub(crate) fn reclaim_session(&mut self, id: u64) {
        let found = self.radix.nodes.iter().flatten().find_map(|n| {
            n.sessions
                .iter()
                .position(|s| s.id == id && !s.pinned)
                .map(|i| (n.id, i))
        });
        if let Some((n, i)) = found {
            if let Some((tokens, state)) = self.radix.remove_session(n, i, false, &[]) {
                self.stats.park_evictions += 1;
                if self.spill {
                    if let Some(state) = state {
                        self.spilled.push((tokens, state));
                    }
                }
            }
        }
    }

    pub fn parked_bytes(&self) -> usize {
        self.radix.ram_bytes()
    }

    /// LONG-CTX: the position `prepare(prompt)` would bring the live session back to when it
    /// parks it (`Some(keep)`), None when it would not park. Pure: same decision as
    /// [`PrefixCache::prepare`].
    pub fn park_keep(&self, prompt: &[u32]) -> Option<usize> {
        self.park_keep_with_taint(prompt, TaintReuse::Strict)
    }

    pub fn park_keep_for(&self, prompt: &[u32], allow_fast_taint: bool) -> Option<usize> {
        let reuse = if allow_fast_taint {
            TaintReuse::Fast
        } else {
            TaintReuse::Strict
        };
        self.park_keep_with_taint(prompt, reuse)
    }

    pub fn park_keep_with_taint(&self, prompt: &[u32], reuse: TaintReuse) -> Option<usize> {
        if self.park_budget == 0 || prompt.is_empty() || self.skip_park_once {
            return None;
        }
        let lim = prompt.len() - 1;
        let taint_cap = taint_cap_for(self.fast_taint_pos, self.prefill_taint_pos, reuse);
        let limit = common_prefix(&self.tokens, prompt).min(lim).min(taint_cap);
        if limit == self.tokens.len() {
            return None;
        }
        let live = deepest(&self.snaps, limit);
        let parked_best = self
            .radix
            .longest_match(prompt, lim, reuse)
            .map(|m| m.pos)
            .unwrap_or(0);
        let keep = if parked_best > live { 0 } else { live };
        (self.prompt_len >= keep + self.park_min.max(1)).then_some(keep)
    }

    /// LONG-CTX disk park: take the live checkpoints above `keep` as `(position, snapshot)`, the
    /// ones worth persisting first, at most `max`. The rest are dropped.
    pub fn take_points_above(&mut self, keep: usize, max: usize) -> Vec<(usize, S)> {
        let (stay, go): (Vec<_>, Vec<_>) = std::mem::take(&mut self.snaps)
            .into_iter()
            .partition(|s| s.pos <= keep);
        self.snaps = stay;
        let mut v = persist_points(go, self.tokens.len());
        v.truncate(max);
        v
    }

    /// Go back to the live checkpoint at `pos` (public [`PrefixCache::restore_live`]).
    pub fn rewind_to<E: Engine<Snapshot = S>>(&mut self, eng: &mut E, pos: usize) -> Result<usize> {
        self.restore_live(eng, pos)
    }

    /// Bring the engine to the longest reusable prefix of `prompt`; returns the number of
    /// prompt tokens already in the state (`n_cached`). `use_cache=false` starts from scratch.
    pub fn prepare<E: Engine<Snapshot = S>>(
        &mut self,
        eng: &mut E,
        prompt: &[u32],
        use_cache: bool,
    ) -> Result<usize> {
        self.prepare_with_taint(eng, prompt, use_cache, TaintReuse::Strict)
    }

    /// [`PrefixCache::prepare`] with `allow_fast_taint`: when `false` (`Strict`), clamps reusable
    /// prefix length to `<= min(fast_taint_pos, prefill_taint_pos)`; when `true` (`Fast`), allows
    /// fast-decoded KV reuse while still clamping `<= prefill_taint_pos`.
    pub fn prepare_for<E: Engine<Snapshot = S>>(
        &mut self,
        eng: &mut E,
        prompt: &[u32],
        use_cache: bool,
        allow_fast_taint: bool,
    ) -> Result<usize> {
        let reuse = if allow_fast_taint {
            TaintReuse::Fast
        } else {
            TaintReuse::Strict
        };
        self.prepare_with_taint(eng, prompt, use_cache, reuse)
    }

    /// Two-tier taint-aware prefix preparation (`Strict`, `Fast`, or `Turbo`).
    pub fn prepare_with_taint<E: Engine<Snapshot = S>>(
        &mut self,
        eng: &mut E,
        prompt: &[u32],
        use_cache: bool,
        reuse: TaintReuse,
    ) -> Result<usize> {
        self.prepare_aligned(eng, prompt, use_cache, reuse, std::convert::identity)
    }

    /// Round back a pure-attention rewind inside the previous prompt before
    /// comparing it with parked candidates. Exact repeats and continuations
    /// have their own matching state and need no replay.
    pub(crate) fn prepare_aligned<E: Engine<Snapshot = S>>(
        &mut self,
        eng: &mut E,
        prompt: &[u32],
        use_cache: bool,
        reuse: TaintReuse,
        align: impl FnOnce(usize) -> usize,
    ) -> Result<usize> {
        if !use_cache || prompt.is_empty() {
            self.clock += 1;
            self.last_src = "none";
            self.skip_park_once = false;
            self.reset(eng);
            return Ok(0);
        }
        let plan = self.ram_plan(eng, prompt, reuse, align, None);
        self.prepare_planned(eng, plan)
    }

    pub(crate) fn ram_plan<E: Engine<Snapshot = S>>(
        &self,
        eng: &E,
        prompt: &[u32],
        reuse: TaintReuse,
        align: impl FnOnce(usize) -> usize,
        pricing: Option<(f64, &[usize])>,
    ) -> RamPlan {
        debug_assert_eq!(eng.n_past(), self.tokens.len());
        let lim = prompt.len() - 1;
        let lcp = common_prefix(&self.tokens, prompt);
        let taint_cap = taint_cap_for(self.fast_taint_pos, self.prefill_taint_pos, reuse);
        let limit = lcp.min(lim).min(taint_cap);
        if limit > 0 && limit == self.tokens.len() && pricing.is_none() {
            return RamPlan {
                live: limit,
                live_snap: limit,
                parked: None,
                restore_ms: 0.0,
            };
        }
        let raw_live_snap = deepest(&self.snaps, limit).max(eng.turn_position(&prompt[..limit]));
        // Never restore a tiny `< 64`-token live checkpoint (e.g. a 1-token BOS overlap) after a
        // long (`> 256`-token) prompt: starting fresh from `reset()` keeps drafters 100% clean.
        let live_snap = if self.tokens.len() > 256 && raw_live_snap < 64 {
            0
        } else {
            raw_live_snap
        };
        // Never KV-truncate down to a tiny `< 64`-token shared chat header (e.g. 4 tokens after a
        // 2K+ prompt), which would drop sliding-window drafter BOS KV rows (`kv.start > limit`)
        // to save <0.1 ms; re-prefilling <64 tokens fresh keeps drafters 100% clean.
        let live = if limit == self.tokens.len() {
            limit
        } else if limit > live_snap && limit >= 64 && supports_exact_kv_truncate(eng) {
            let pos = if limit < self.prompt_len {
                align(limit).min(limit)
            } else {
                limit
            };
            if pos >= 64 {
                pos.max(live_snap)
            } else {
                live_snap
            }
        } else {
            live_snap
        };
        let best_parked = self.radix.longest_match(prompt, lim, reuse);
        let mut restore_ms = 0.0;
        let parked = best_parked.filter(|m| m.pos > live).filter(|m| {
            if let Some((ms_per_token, boundaries)) = pricing {
                // Approximate a RAM copy at 20 GB/s. Decoded continuations keep
                // depth priority because replaying them can change rounding.
                let cost = m.pos as f64 * eng.kv_row_bytes() as f64 / 20e6;
                if boundaries.binary_search(&m.pos).is_ok()
                    && cost >= (m.pos - live) as f64 * ms_per_token
                {
                    return false;
                }
                restore_ms = cost;
            }
            true
        });
        RamPlan {
            live,
            live_snap,
            parked,
            restore_ms,
        }
    }

    pub(crate) fn prepare_planned<E: Engine<Snapshot = S>>(
        &mut self,
        eng: &mut E,
        plan: RamPlan,
    ) -> Result<usize> {
        self.clock += 1;
        self.last_src = "none";
        let skip_park = std::mem::take(&mut self.skip_park_once);
        let RamPlan {
            live,
            live_snap,
            parked,
            ..
        } = plan;
        if live > 0 && live == self.tokens.len() && parked.is_none() {
            self.last_src = "live";
            return Ok(live);
        }
        // Take the parked session (and zero-copy Arcs to its KV blocks) out first: parking the
        // live session may evict other sessions.
        let from_parked = parked.and_then(|m| {
            self.radix
                .take_session(m.node_id, m.session_id)
                .map(|t| (t, m.pos))
        });
        if !skip_park {
            self.park(eng, if from_parked.is_some() { 0 } else { live })?;
        }
        if let Some((taken, pos)) = from_parked {
            let full = pos == taken.session.tokens.len();
            let n = self.unpark(eng, taken, pos)?;
            self.last_src = if n == 0 {
                "none"
            } else if full {
                "parked"
            } else {
                "parked-checkpoint"
            };
            return Ok(n);
        }
        if live > live_snap {
            if let Ok(n) = self.truncate_live(eng, live) {
                self.last_src = if n > 0 { "kv-truncate" } else { "none" };
                return Ok(n);
            }
        }
        let n = self.restore_live(eng, live_snap)?;
        self.last_src = if n > 0 { "checkpoint" } else { "none" };
        Ok(n)
    }

    /// Reserve room before copying. A spill retains its buffer for disk I/O,
    /// so don't count spillable evictions as available memory.
    pub(crate) fn hold_for_slice<E: Engine<Snapshot = S>>(
        &mut self,
        eng: &mut E,
    ) -> Option<Held<S>> {
        let reserved = self.reserved;
        let need = reserved
            .checked_add(self.live_snap_bytes())?
            .checked_add(self.tokens.len().checked_mul(size_of::<u32>())?)?
            .checked_add(eng.state_size_hint())?;
        if need > self.park_budget {
            return None;
        }
        if self.parked_bytes() > self.park_budget - need {
            if self.spill {
                return None;
            }
            self.reserved = need;
            self.make_room();
            self.reserved = reserved;
        }
        self.copy_live(eng, self.park_budget.checked_sub(self.parked_bytes())?)
    }

    /// LAN share / fair slicing: take the whole live session out of the engine (state copy and
    /// checkpoints) for [`PrefixCache::restore_held`].
    pub fn hold_live<E: Engine<Snapshot = S>>(&mut self, eng: &mut E) -> Option<Held<S>> {
        self.copy_live(eng, self.park_budget)
    }

    fn copy_live<E: Engine<Snapshot = S>>(
        &mut self,
        eng: &mut E,
        budget: usize,
    ) -> Option<Held<S>> {
        // Some engines only estimate optional draft state. Bound writes as well
        // as the initial reservation, and avoid Vec's geometric over-allocation.
        struct StateBuffer(Vec<u8>, usize);
        impl std::io::Write for StateBuffer {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                if buf.len() > self.1 - self.0.len() {
                    return Err(std::io::Error::other("session exceeds park budget"));
                }
                self.0
                    .try_reserve_exact(buf.len())
                    .map_err(std::io::Error::other)?;
                self.0.extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let limit = budget
            .checked_sub(self.reserved)?
            .checked_sub(self.live_snap_bytes())?
            .checked_sub(self.tokens.len().checked_mul(size_of::<u32>())?)?;
        let hint = eng.state_size_hint();
        if self.tokens.is_empty() || hint > limit {
            return None;
        }
        let mut state = StateBuffer(Vec::new(), limit);
        state.0.try_reserve_exact(hint).ok()?;
        if let Err(e) = eng.save_state(&mut state) {
            eprintln!("oxe-server: hold before a shared request: {}", e.0);
            return None;
        }
        let mut tokens = Vec::new();
        tokens.try_reserve_exact(self.tokens.len()).ok()?;
        tokens.extend_from_slice(&self.tokens);
        let snaps = std::mem::take(&mut self.snaps);
        Some(Held {
            tokens,
            state: state.0,
            snaps,
            clean: self.clean,
            prompt_len: self.prompt_len,
            used: self.clock,
            low_water: self.low_water,
            fast_taint_pos: self.fast_taint_pos,
            approximate_prompt: self.radix.approximate_prompt,
            prefill_taint_pos: self.prefill_taint_pos,
        })
    }

    /// Put a held session back as the live one, bit for bit.
    pub fn restore_held<E: Engine<Snapshot = S>>(
        &mut self,
        eng: &mut E,
        h: Held<S>,
    ) -> Result<usize> {
        // An isolated request may have switched FITQ prompt arithmetic while
        // the session was held. Restore its identity before importing any KV.
        if self.radix.approximate_prompt != h.approximate_prompt {
            use crate::engine::FastMode;
            let mode = if h.approximate_prompt {
                FastMode::Turbo(crate::engine::FastConfig::default_turbo())
            } else {
                FastMode::Strict
            };
            self.prepare_mode(eng, mode)?;
        }
        let n = h.tokens.len();
        let low_water = h.low_water;
        let id = self.radix.alloc_session_id();
        let taken = TakenSession {
            session: ParkedSession {
                id,
                tokens: h.tokens,
                kind: ParkedKind::Mono { state: h.state },
                snaps: h.snaps,
                clean: h.clean,
                prompt_len: h.prompt_len,
                used: h.used,
                pinned: false,
                fast_taint_pos: h.fast_taint_pos,
                approximate_prompt: h.approximate_prompt,
                prefill_taint_pos: h.prefill_taint_pos,
            },
            blocks: Vec::new(),
        };
        let got = self.unpark(eng, taken, n)?;
        if got == n {
            self.low_water = low_water.min(n);
        }
        Ok(got)
    }

    /// 1-token exact KV rewind for pure-attention engines (`n_recurrent == 0`): truncate the live
    /// KV cache directly to `pos` without snapping down to an earlier checkpoint.
    fn truncate_live<E: Engine<Snapshot = S>>(&mut self, eng: &mut E, pos: usize) -> Result<usize> {
        if pos == 0 {
            self.reset(eng);
            return Ok(0);
        }
        let mut buf = [0u8; 25];
        buf[0..8].copy_from_slice(&(pos as u64).to_le_bytes());
        buf[24] = SNAP_KV_TRUNCATE;
        let mut cur = std::io::Cursor::new(&buf[..]);
        eng.snap_load(&mut cur, pos)?;
        self.clean = false;
        self.epoch += 1;
        self.tokens.truncate(pos);
        self.live_blocks.truncate(pos / RADIX_BLOCK);
        self.low_water = self.low_water.min(pos);
        self.prompt_len = self.prompt_len.min(pos);
        self.snaps.retain(|s| s.pos <= pos);
        self.clamp_taint_to(pos);
        Ok(pos)
    }

    /// Restore the live checkpoint at `pos` (0: start over).
    fn restore_live<E: Engine<Snapshot = S>>(&mut self, eng: &mut E, pos: usize) -> Result<usize> {
        if pos == 0 {
            self.reset(eng);
            return Ok(0);
        }
        let clock = self.clock;
        let prefix = self
            .tokens
            .get(..pos)
            .ok_or_else(|| crate::engine::EngineError("invalid turn position".into()))?;
        if eng.hot_position(prefix) == pos {
            eng.restore_turn(prefix, deepest(&self.snaps, pos))?;
            self.clean = self.snaps.iter().any(|s| s.pos == pos && s.clean);
        } else if let Some(s) = self.snaps.iter_mut().find(|s| s.pos == pos) {
            s.used = clock;
            eng.restore(&s.s)?;
            self.stats.snapshot_zstd_restores += u64::from(s.compressed);
            self.clean = s.clean;
        } else {
            eng.restore_turn(prefix, deepest(&self.snaps, pos))?;
            self.clean = false;
        }
        self.epoch += 1;
        self.tokens.truncate(pos);
        self.live_blocks.truncate(pos / RADIX_BLOCK);
        self.low_water = self.low_water.min(pos);
        self.prompt_len = self.prompt_len.min(pos);
        self.snaps.retain(|s| s.pos <= pos);
        self.clamp_taint_to(pos);
        Ok(pos)
    }

    /// Park the live session before the engine goes back to `keep`, when that drops at
    /// least `park_min` prompt tokens.
    fn park<E: Engine<Snapshot = S>>(&mut self, eng: &mut E, keep: usize) -> Result<()> {
        if self.park_budget == 0 || self.prompt_len < keep + self.park_min.max(1) {
            return Ok(());
        }
        self.park_now(eng, keep)
    }

    /// Fair slicing (`fair.rs`): park the live session whole at any length.
    pub fn park_whole<E: Engine<Snapshot = S>>(&mut self, eng: &mut E) -> Result<()> {
        if self.park_budget == 0 || self.tokens.is_empty() {
            return Ok(());
        }
        self.park_now(eng, 0)
    }

    /// Fair slicing: a held session whose generation was cancelled joins the parked sessions.
    pub fn park_held(&mut self, h: Held<S>) {
        if self.park_budget == 0
            || h.bytes().saturating_add(self.reserved) > self.park_budget
            || h.tokens.is_empty()
        {
            return;
        }
        let id = self.radix.alloc_session_id();
        let sess = ParkedSession {
            id,
            tokens: h.tokens,
            kind: ParkedKind::Mono { state: h.state },
            snaps: h.snaps,
            clean: h.clean,
            prompt_len: h.prompt_len,
            used: self.clock,
            pinned: false,
            fast_taint_pos: h.fast_taint_pos,
            approximate_prompt: h.approximate_prompt,
            prefill_taint_pos: h.prefill_taint_pos,
        };
        let pinned = self
            .radix
            .supersede_prefixes(&[], &sess.tokens, sess.approximate_prompt);
        let mut sess = sess;
        sess.pinned = pinned;
        self.radix.node_mut(0).sessions.push(sess);
        self.fit_budget();
    }

    fn park_now<E: Engine<Snapshot = S>>(&mut self, eng: &mut E, keep: usize) -> Result<()> {
        let use_radix = !self.spill && eng.kv_row_bytes() > 0 && self.tokens.len() >= RADIX_BLOCK;
        if use_radix {
            self.park_radix(eng, keep)
        } else {
            self.park_mono(eng, keep)
        }
    }

    /// Park a segmented engine session (`>= 256` tokens) into the shared 256-token-block radix
    /// tree. Shared prefix blocks reuse existing `Arc<Vec<u8>>` nodes with zero copy.
    ///
    /// Under budget pressure (`parked_bytes + est_added + reserved > park_budget` or
    /// `going > park_budget`), strips redundant intermediate `PRIO_TURN` / `PRIO_PRETHINK` /
    /// `PRIO_TAIL` recurrent/GDN snapshots (keeping `head_snap` + `PRIO_QUERY` / anchors) and
    /// demotes LRU `disk_ref`-backed blocks / runs `fit_budget` *before* ever bailing out.
    fn park_radix<E: Engine<Snapshot = S>>(&mut self, eng: &mut E, keep: usize) -> Result<()> {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum StripMode {
            KeepAll,
            StripIntermediate,
            KeepDeepestQuery,
            DropAll,
        }

        let n = self.tokens.len();
        let n_full = n / RADIX_BLOCK;
        let rem = n % RADIX_BLOCK;
        let row_bytes = eng.kv_row_bytes();
        let blk_bytes = RADIX_BLOCK * row_bytes;

        let deepest_query_pos = self
            .snaps
            .iter()
            .filter(|s| s.pos > keep && s.prio == PRIO_QUERY)
            .map(|s| s.pos)
            .max();
        let snap_kept = |s: &Snap<S>, mode: StripMode| -> bool {
            match mode {
                StripMode::KeepAll => true,
                StripMode::StripIntermediate => {
                    !matches!(s.prio, PRIO_TURN | PRIO_PRETHINK | PRIO_TAIL)
                }
                StripMode::KeepDeepestQuery => {
                    deepest_query_pos.is_some_and(|qp| s.pos == qp && s.prio == PRIO_QUERY)
                }
                StripMode::DropAll => false,
            }
        };
        let going_for = |snaps: &[Snap<S>], mode: StripMode| -> usize {
            snaps
                .iter()
                .filter(|s| s.pos > keep && snap_kept(s, mode))
                .map(|s| s.bytes)
                .sum()
        };

        // Check how many prefix blocks already live in RAM so budget pre-check only charges for
        // truly new blocks, and record their node ids so making room never evicts our own prefix!
        let (_, matched_nodes, hs) = self.radix.walk_existing(&self.tokens);
        let mut already_resident = 0usize;
        let mut protected_nodes = Vec::with_capacity(matched_nodes);
        {
            let mut cur = 0usize;
            for h in hs.iter().take(matched_nodes) {
                let cid = self.radix.node(cur).children[h];
                if self.radix.node(cid).kv_block.is_some() {
                    already_resident += 1;
                    protected_nodes.push(cid);
                }
                cur = cid;
            }
        }
        let new_blocks = n_full.saturating_sub(already_resident);
        let est_kv = new_blocks * blk_bytes + rem * row_bytes;
        let est_head = eng
            .state_size_hint()
            .saturating_sub(n.saturating_mul(row_bytes));
        let anchor_blocks = self
            .snaps
            .iter()
            .filter(|s| s.prio == PRIO_ANCHOR)
            .map(|s| s.pos / RADIX_BLOCK)
            .max()
            .unwrap_or(0);
        let pinned_floor = if anchor_blocks > 0 {
            0
        } else {
            self.radix.pinned_bytes()
        };

        let pick_strip_mode = |snaps: &[Snap<S>],
                               base_added: usize,
                               parked_now: usize,
                               pinned_fl: usize,
                               reserved: usize,
                               budget: usize|
         -> (StripMode, usize) {
            let g_all = going_for(snaps, StripMode::KeepAll);
            let need_all = base_added.saturating_add(g_all);
            if parked_now.saturating_add(need_all).saturating_add(reserved) <= budget
                && pinned_fl.saturating_add(need_all).saturating_add(reserved) <= budget
            {
                return (StripMode::KeepAll, g_all);
            }
            for mode in [
                StripMode::StripIntermediate,
                StripMode::KeepDeepestQuery,
                StripMode::DropAll,
            ] {
                let g = going_for(snaps, mode);
                let need = base_added.saturating_add(g);
                if pinned_fl.saturating_add(need).saturating_add(reserved) <= budget {
                    return (mode, g);
                }
            }
            (StripMode::DropAll, 0)
        };

        // For bounded zstd candidates defer the head charge to the actual-size
        // check below, so a raw estimate cannot evict otherwise fitting turns.
        let est_base = if self.zstd && est_head <= Frame::LIMIT {
            est_kv
        } else {
            est_kv.saturating_add(est_head)
        };
        let (mut strip_mode, mut going) = pick_strip_mode(
            &self.snaps,
            est_base,
            self.parked_bytes(),
            pinned_floor,
            self.reserved,
            self.park_budget,
        );
        let est_added = est_base.saturating_add(going);

        // Before bailing out under budget pressure, demote LRU disk_ref-backed blocks and run
        // fit_budget() to make room for this session (protecting our own shared prefix nodes).
        if self
            .parked_bytes()
            .saturating_add(est_added)
            .saturating_add(self.reserved)
            > self.park_budget
        {
            self.make_room_for_park(est_added, &protected_nodes);
        }

        let pinned_floor = if anchor_blocks > 0 {
            0
        } else {
            self.radix.pinned_bytes()
        };
        if pinned_floor
            .saturating_add(est_added)
            .saturating_add(self.reserved)
            > self.park_budget
        {
            return Ok(());
        }

        let t0 = std::time::Instant::now();
        // Extract/verify each 256-token block along the chain.
        let mut tail_kv = Vec::with_capacity(rem * row_bytes);
        if rem > 0 {
            if let Err(e) = eng.kv_rows_save(n_full * RADIX_BLOCK, n, &mut tail_kv) {
                eprintln!("oxe-server: park radix tail: {}", e.0);
                return Ok(());
            }
        }
        let mut raw_head = Vec::new();
        if let Err(e) = eng.snap_save_live(&mut raw_head) {
            eprintln!("oxe-server: park radix snap: {}", e.0);
            return Ok(());
        }

        let head_snap = Head::new(raw_head, self.zstd);
        // Prepare each full block: reuse existing Arc<Vec<u8>> when bit-identical, else extract.
        enum BlockPlan {
            Reuse {
                node_id: RadixNodeId,
                check: u64,
            },
            PopulateExisting {
                node_id: RadixNodeId,
                check: u64,
                bytes: Arc<Vec<u8>>,
            },
            Override {
                node_id: RadixNodeId,
                check: u64,
                bytes: Arc<Vec<u8>>,
            },
            Create {
                check: u64,
                bytes: Arc<Vec<u8>>,
            },
        }

        let mut plans = Vec::with_capacity(n_full);
        let mut added_block_bytes = 0usize;
        let strict_taint = self.strict_taint_pos();
        let mut cur_opt: Option<RadixNodeId> = Some(0);
        for (k, h) in hs.iter().enumerate() {
            let blk_toks = &self.tokens[k * RADIX_BLOCK..(k + 1) * RADIX_BLOCK];
            let blk_tainted = strict_taint.is_some_and(|t| (k + 1) * RADIX_BLOCK > t);
            let existing_id = cur_opt.and_then(|c| {
                self.radix
                    .node(c)
                    .children
                    .get(h)
                    .copied()
                    .filter(|&cid| self.radix.node(cid).block_tokens.as_slice() == blk_toks)
            });
            cur_opt = existing_id;

            if let Some(cid) = existing_id {
                let node = self.radix.node(cid);
                if let Some(existing_arc) = &node.kv_block {
                    // Fast zero-copy path: if the live engine is already verified at this exact
                    // block OR both live and node were computed strictly on the canonical ubatch
                    // grid (never bypassing check when either side is fast/turbo tainted), skip
                    // kv_rows_save completely!
                    let live_verified = self
                        .live_blocks
                        .get(k)
                        .is_some_and(|lb| lb.block_hash == *h && lb.check == node.block_check);
                    if live_verified
                        || (!blk_tainted && !node.fast_tainted && self.clean && node.clean)
                    {
                        plans.push(BlockPlan::Reuse {
                            node_id: cid,
                            check: node.block_check,
                        });
                        continue;
                    }
                    // Otherwise extract and compare bytes: bit-identical => zero-copy Arc reuse!
                    let mut buf = Vec::with_capacity(blk_bytes);
                    if let Err(e) =
                        eng.kv_rows_save(k * RADIX_BLOCK, (k + 1) * RADIX_BLOCK, &mut buf)
                    {
                        eprintln!("oxe-server: park radix block {k}: {}", e.0);
                        return Ok(());
                    }
                    let chk = check64(&buf);
                    if chk == node.block_check && buf.as_slice() == existing_arc.as_slice() {
                        plans.push(BlockPlan::Reuse {
                            node_id: cid,
                            check: chk,
                        });
                    } else {
                        added_block_bytes = added_block_bytes.saturating_add(buf.len());
                        plans.push(BlockPlan::Override {
                            node_id: cid,
                            check: chk,
                            bytes: Arc::new(buf),
                        });
                    }
                } else {
                    // Demoted disk-only node: re-promote into RAM!
                    let mut buf = Vec::with_capacity(blk_bytes);
                    if let Err(e) =
                        eng.kv_rows_save(k * RADIX_BLOCK, (k + 1) * RADIX_BLOCK, &mut buf)
                    {
                        eprintln!("oxe-server: park radix block {k}: {}", e.0);
                        return Ok(());
                    }
                    let chk = check64(&buf);
                    added_block_bytes = added_block_bytes.saturating_add(buf.len());
                    plans.push(BlockPlan::PopulateExisting {
                        node_id: cid,
                        check: chk,
                        bytes: Arc::new(buf),
                    });
                }
            } else {
                let mut buf = Vec::with_capacity(blk_bytes);
                if let Err(e) = eng.kv_rows_save(k * RADIX_BLOCK, (k + 1) * RADIX_BLOCK, &mut buf) {
                    eprintln!("oxe-server: park radix block {k}: {}", e.0);
                    return Ok(());
                }
                let chk = check64(&buf);
                added_block_bytes = added_block_bytes.saturating_add(buf.len());
                plans.push(BlockPlan::Create {
                    check: chk,
                    bytes: Arc::new(buf),
                });
            }
        }

        let actual_base = added_block_bytes
            .saturating_add(tail_kv.len())
            .saturating_add(head_snap.len());
        let (final_strip, final_going) = pick_strip_mode(
            &self.snaps,
            actual_base,
            self.parked_bytes(),
            pinned_floor,
            self.reserved,
            self.park_budget,
        );
        // Never downgrade stripping below what pre-check already decided if still tight.
        if (final_strip as u8) > (strip_mode as u8) {
            strip_mode = final_strip;
            going = final_going;
        } else {
            going = going_for(&self.snaps, strip_mode);
        }
        let actual_added = actual_base.saturating_add(going);
        if self
            .parked_bytes()
            .saturating_add(actual_added)
            .saturating_add(self.reserved)
            > self.park_budget
        {
            self.make_room_for_park(actual_added, &protected_nodes);
        }
        let pinned_floor = if anchor_blocks > 0 {
            0
        } else {
            self.radix.pinned_bytes()
        };
        if pinned_floor
            .saturating_add(actual_added)
            .saturating_add(self.reserved)
            > self.park_budget
        {
            return Ok(());
        }

        // Commit the block path into the radix tree.
        let clock = self.clock;
        let clean = self.clean;
        let mut cur = 0usize;
        let mut path = Vec::with_capacity(n_full);
        let mut block_checks = Vec::with_capacity(n_full);
        let mut overrides = Vec::new();
        let mut new_live_blocks = Vec::with_capacity(n_full);

        for (k, (h, plan)) in hs.into_iter().zip(plans).enumerate() {
            let pin_this = k < anchor_blocks;
            let blk_tainted = strict_taint.is_some_and(|t| (k + 1) * RADIX_BLOCK > t);
            let blk_clean = clean && !blk_tainted;
            let (nid, chk) = match plan {
                BlockPlan::Reuse { node_id, check } => {
                    let node = self.radix.node_mut(node_id);
                    node.last_used = clock;
                    if !blk_tainted {
                        node.fast_tainted = false;
                    }
                    if pin_this {
                        node.pinned = true;
                    }
                    (node_id, check)
                }
                BlockPlan::PopulateExisting {
                    node_id,
                    check,
                    bytes,
                } => {
                    let node = self.radix.node_mut(node_id);
                    node.kv_block = Some(bytes);
                    node.block_check = check;
                    node.clean = blk_clean;
                    node.fast_tainted = blk_tainted;
                    node.last_used = clock;
                    if pin_this {
                        node.pinned = true;
                    }
                    (node_id, check)
                }
                BlockPlan::Override {
                    node_id,
                    check,
                    bytes,
                } => {
                    let node = self.radix.node_mut(node_id);
                    node.last_used = clock;
                    if pin_this {
                        node.pinned = true;
                    }
                    overrides.push(BlockOverride {
                        block_idx: k,
                        check,
                        bytes,
                    });
                    (node_id, check)
                }
                BlockPlan::Create { check, bytes } => {
                    let blk_toks = self.tokens[k * RADIX_BLOCK..(k + 1) * RADIX_BLOCK].to_vec();
                    let nid = self.radix.alloc_node(RadixNode {
                        id: 0,
                        parent: Some(cur),
                        block_hash: h.clone(),
                        block_check: check,
                        block_tokens: blk_toks,
                        children: HashMap::new(),
                        kv_block: Some(bytes),
                        disk_ref: None,
                        pinned: pin_this,
                        clean: blk_clean,
                        fast_tainted: blk_tainted,
                        last_used: clock,
                        sessions: Vec::new(),
                    });
                    self.radix.node_mut(cur).children.insert(h.clone(), nid);
                    (nid, check)
                }
            };
            cur = nid;
            path.push(nid);
            block_checks.push((h.clone(), chk));
            new_live_blocks.push(LiveBlock {
                block_hash: h,
                check: chk,
            });
        }
        // Record the live engine's exact verified blocks so an immediate CoW fork can skip them!
        self.live_blocks = new_live_blocks;

        let (stay, raw_go): (Vec<_>, Vec<_>) = std::mem::take(&mut self.snaps)
            .into_iter()
            .partition(|s| s.pos <= keep);
        self.snaps = stay;
        let raw_go_len = raw_go.len();
        let go: Vec<_> = raw_go
            .into_iter()
            .filter(|s| snap_kept(s, strip_mode))
            .collect();
        let stripped = raw_go_len.saturating_sub(go.len());
        self.stats.park_snaps_stripped += stripped as u64;

        let superseded_pin =
            self.radix
                .supersede_prefixes(&path, &self.tokens, self.radix.approximate_prompt);
        let id = self.radix.alloc_session_id();
        if let Head::Packed(f) = &head_snap {
            self.stats.record_frame(f.sizes());
        }
        let sess = ParkedSession {
            id,
            tokens: self.tokens.clone(),
            kind: ParkedKind::Radix {
                node_id: cur,
                block_checks,
                overrides,
                tail_kv,
                head_snap,
            },
            snaps: go,
            clean: self.clean,
            prompt_len: self.prompt_len,
            used: clock,
            pinned: superseded_pin,
            fast_taint_pos: self.fast_taint_pos,
            approximate_prompt: self.radix.approximate_prompt,
            prefill_taint_pos: self.prefill_taint_pos,
        };
        let sess_len = sess.tokens.len();
        self.radix.node_mut(cur).sessions.push(sess);

        let ms = t0.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "oxe-server: parked a radix session of {} tokens (+{} KiB new, {} MiB total{}) in {ms:.0} ms",
            sess_len,
            actual_added >> 10,
            self.parked_bytes() >> 20,
            if stripped > 0 {
                format!(", stripped {stripped} intermediate snaps")
            } else {
                String::new()
            }
        );
        self.stats.parks += 1;
        self.stats.park_ms += ms;
        self.fit_budget();
        Ok(())
    }

    /// Reclaim RAM before parking an incoming radix session of `need` bytes:
    /// 1. First demote/reclaim unpinned orphan blocks (which serve zero parked sessions, e.g.
    ///    leaves just vacated by `take_session` during a thread switch!).
    /// 2. Next demote LRU `disk_ref`-backed blocks/sessions (preserving `protected` shared prefix
    ///    nodes).
    /// 3. Finally run standard LRU session eviction until `parked_bytes + need + reserved <= park_budget`.
    fn make_room_for_park(&mut self, need: usize, protected: &[RadixNodeId]) {
        while self
            .parked_bytes()
            .saturating_add(need)
            .saturating_add(self.reserved)
            > self.park_budget
        {
            if self.radix.evict_one_orphan_block_except(false, protected) {
                continue;
            }
            if let Some(evicted_session) = self.radix.demote_one_lru_disk_backed(protected) {
                if evicted_session {
                    self.stats.park_evictions += 1;
                }
                continue;
            }
            if let Some((toks, mono)) = self.radix.evict_one_session_except(false, protected) {
                self.stats.park_evictions += 1;
                if self.spill {
                    if let Some(state) = mono {
                        self.spilled.push((toks, state));
                    }
                }
                continue;
            }
            return;
        }
    }

    /// Monolithic park fallback (`< 256` tokens, non-segmented engine, or legacy `spill` mode).
    fn park_mono<E: Engine<Snapshot = S>>(&mut self, eng: &mut E, keep: usize) -> Result<()> {
        let going: usize = self
            .snaps
            .iter()
            .filter(|s| s.pos > keep)
            .map(|s| s.bytes)
            .sum();
        let hint = eng.state_size_hint();
        if hint.saturating_add(going).saturating_add(self.reserved) > self.park_budget {
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        let mut state = Vec::with_capacity(eng.state_size_hint());
        if let Err(e) = eng.save_state(&mut state) {
            eprintln!("oxe-server: park: {}", e.0);
            return Ok(());
        }
        let (stay, go): (Vec<_>, Vec<_>) = std::mem::take(&mut self.snaps)
            .into_iter()
            .partition(|s| s.pos <= keep);
        self.snaps = stay;
        let id = self.radix.alloc_session_id();
        let p = ParkedSession {
            id,
            tokens: self.tokens.clone(),
            kind: ParkedKind::Mono { state },
            snaps: go,
            clean: self.clean,
            prompt_len: self.prompt_len,
            used: self.clock,
            pinned: false,
            fast_taint_pos: self.fast_taint_pos,
            approximate_prompt: self.radix.approximate_prompt,
            prefill_taint_pos: self.prefill_taint_pos,
        };
        if p.own_bytes().saturating_add(self.reserved) > self.park_budget {
            return Ok(());
        }
        let superseded_pin = self
            .radix
            .supersede_prefixes(&[], &p.tokens, p.approximate_prompt);
        let mut p = p;
        p.pinned = superseded_pin;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        eprintln!(
            "oxe-server: parked a session of {} tokens ({} MiB) in {ms:.0} ms",
            p.tokens.len(),
            p.own_bytes() >> 20
        );
        self.stats.parks += 1;
        self.stats.park_ms += ms;
        self.radix.node_mut(0).sessions.push(p);
        self.fit_budget();
        Ok(())
    }

    /// RAM of the live session's checkpoints (they move with it when it is held or parked).
    pub fn live_snap_bytes(&self) -> usize {
        self.snaps.iter().map(|s| s.bytes).sum()
    }

    /// Fair slicing: evict parked sessions (least recently used first) until they fit what the held
    /// sessions (`reserved`) leave of the budget.
    pub fn make_room(&mut self) {
        self.fit_budget();
    }

    /// Drop least recently used unpinned parked sessions/blocks until they fit `park_budget`
    /// beside the held ones (`reserved`). Pinned anchor blocks stay protected unless `park_budget`
    /// is 0 or `reserved` requires the room.
    fn fit_budget(&mut self) {
        while self.parked_bytes().saturating_add(self.reserved) > self.park_budget {
            if self.radix.evict_one_orphan_block(false) {
                continue;
            }
            if let Some((toks, mono)) = self.radix.evict_one_session(false) {
                self.stats.park_evictions += 1;
                if self.spill {
                    if let Some(state) = mono {
                        self.spilled.push((toks, state));
                    }
                }
                continue;
            }
            // Only pinned anchors remain: keep them protected unless budget == 0 or fair-slicing
            // reserved memory needs the room.
            if self.park_budget == 0 || self.reserved > 0 {
                if self.radix.evict_one_orphan_block(true) {
                    continue;
                }
                if let Some((toks, mono)) = self.radix.evict_one_session(true) {
                    self.stats.park_evictions += 1;
                    if self.spill {
                        if let Some(state) = mono {
                            self.spilled.push((toks, state));
                        }
                    }
                    continue;
                }
            }
            return;
        }
    }

    /// Load parked session `taken` and resume it at `pos` (its length or one of its checkpoints).
    /// For radix-backed sessions, performs a fast CoW fork: skips full KV blocks already live in
    /// the engine and loads only divergent KV blocks plus the recurrent/draft snapshot.
    fn unpark<E: Engine<Snapshot = S>>(
        &mut self,
        eng: &mut E,
        mut taken: TakenSession<S>,
        pos: usize,
    ) -> Result<usize> {
        let t0 = std::time::Instant::now();
        let n = taken.session.tokens.len();
        match &taken.session.kind {
            ParkedKind::Mono { state } => {
                if let Err(e) = eng.load_state(&mut &state[..], n) {
                    eprintln!("oxe-server: unpark: {}", e.0);
                    self.reset(eng);
                    return Ok(0);
                }
                self.live_blocks.clear();
            }
            ParkedKind::Radix {
                tail_kv, head_snap, ..
            } => {
                let n_full = taken.blocks.len();
                // Fast CoW fork: skip every leading 256-token block already bit-identically live
                // in the engine's KV slots!
                let skip = self
                    .live_blocks
                    .iter()
                    .zip(taken.blocks.iter())
                    .take_while(|(lb, (bh, chk, _, _, _))| lb.block_hash == *bh && lb.check == *chk)
                    .count()
                    .min(n_full);
                self.radix.cow_blocks_skipped += skip as u64;
                self.radix.cow_blocks_loaded += (n_full - skip) as u64;

                for (k, (_, _, _, arc, _)) in taken.blocks.iter().enumerate().skip(skip) {
                    let a = k * RADIX_BLOCK;
                    let b = a + RADIX_BLOCK;
                    if let Err(e) = eng.kv_rows_load(a, b, &mut &arc[..]) {
                        eprintln!("oxe-server: unpark radix block {k}: {}", e.0);
                        self.reset(eng);
                        return Ok(0);
                    }
                }
                if !tail_kv.is_empty() {
                    let a = n_full * RADIX_BLOCK;
                    if let Err(e) = eng.kv_rows_load(a, n, &mut &tail_kv[..]) {
                        eprintln!("oxe-server: unpark radix tail: {}", e.0);
                        self.reset(eng);
                        return Ok(0);
                    }
                }
                if let Err(e) = head_snap.load(eng, n) {
                    eprintln!("oxe-server: unpark radix snap: {}", e.0);
                    self.reset(eng);
                    return Ok(0);
                }
                self.stats.snapshot_zstd_restores +=
                    u64::from(matches!(head_snap, Head::Packed(_)));
                self.live_blocks = taken
                    .blocks
                    .iter()
                    .map(|(bh, chk, _, _, _)| LiveBlock {
                        block_hash: bh.clone(),
                        check: *chk,
                    })
                    .collect();
            }
        }

        self.snaps.clear();
        self.low_water = 0;
        self.epoch += 1;
        self.tokens = taken.session.tokens.clone();
        self.prompt_len = taken.session.prompt_len;
        self.clean = taken.session.clean;
        self.fast_taint_pos = taken.session.fast_taint_pos.filter(|&t| t < n);
        self.prefill_taint_pos = taken.session.prefill_taint_pos.filter(|&t| t < n);
        let got = if pos == n {
            self.snaps = taken.session.snaps;
            // Prune any orphaned unpinned blocks left behind when a full radix session is taken
            if let ParkedKind::Radix { node_id, .. } = taken.session.kind {
                if self
                    .radix
                    .nodes
                    .get(node_id)
                    .and_then(Option::as_ref)
                    .is_some()
                {
                    self.radix.prune_or_demote_up(node_id);
                }
            }
            n
        } else {
            // A branch inside the parked session: its checkpoints up to `pos` come along, the
            // parked copy stays in the radix tree for its own continuation (sharing all blocks!).
            let (here, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut taken.session.snaps)
                .into_iter()
                .partition(|s| s.pos <= pos);
            taken.session.snaps = keep;
            self.snaps = here;
            self.radix.put_back_taken(taken, self.clock);
            self.fit_budget();
            self.restore_live(eng, pos)?
        };
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        eprintln!("oxe-server: resumed a parked session at {got} of {n} tokens in {ms:.0} ms");
        self.stats.unparks += 1;
        self.stats.unpark_ms += ms;
        Ok(got)
    }

    /// Drop the parked sessions whose tokens match `f` (session clear); returns how many.
    pub fn drop_parked_where(&mut self, f: &dyn Fn(&[u32]) -> bool) -> usize {
        self.radix.drop_sessions_where(f)
    }

    /// Take every parked session out for the session cache: `(tokens, state bytes, checkpoints)`.
    #[expect(clippy::type_complexity)]
    pub fn drain_parked(&mut self) -> Vec<(Vec<u32>, Vec<u8>, Vec<(usize, S)>)> {
        self.radix.drain_all()
    }

    /// The live session's checkpoints worth persisting (deepest first); the cache keeps none.
    pub fn take_live_points(&mut self) -> Vec<(usize, S)> {
        let n = self.tokens.len();
        persist_points(std::mem::take(&mut self.snaps), n)
    }

    pub fn approximate_prompt(&self) -> bool {
        self.radix.approximate_prompt
    }

    pub fn prepare_mode<E: Engine<Snapshot = S>>(
        &mut self,
        eng: &mut E,
        mode: crate::engine::FastMode,
    ) -> Result<()> {
        let approximate = eng.approximate_prompt(mode);
        if approximate != self.radix.approximate_prompt {
            self.park_whole(eng)?;
            self.reset(eng);
            self.radix.approximate_prompt = approximate;
        }
        eng.prepare_request_mode(mode)?;
        self.request_mode = mode;
        Ok(())
    }

    pub fn reset<E: Engine<Snapshot = S>>(&mut self, eng: &mut E) {
        eng.reset();
        self.epoch += 1;
        self.tokens.clear();
        self.live_blocks.clear();
        self.low_water = 0;
        self.snaps.clear();
        self.clean = true;
        self.prompt_len = 0;
        self.fast_taint_pos = None;
        self.prefill_taint_pos = None;
    }

    /// The engine state was replaced wholesale (a prefix-store load): it now holds `tokens`,
    /// computed elsewhere, so no in-memory checkpoint matches its KV any more.
    pub fn adopt(&mut self, tokens: &[u32], clean: bool) {
        self.low_water = 0;
        self.epoch += 1;
        self.tokens.clear();
        self.tokens.extend_from_slice(tokens);
        self.live_blocks.clear();
        self.snaps.clear();
        self.clean = clean;
        self.prompt_len = tokens.len();
        self.fast_taint_pos = None;
        self.prefill_taint_pos = None;
    }

    /// (position, priority, clean, snapshot) of every live checkpoint (the state store persists them).
    pub fn checkpoints(&self) -> Vec<(usize, u8, bool, &S)> {
        self.snaps
            .iter()
            .map(|s| (s.pos, s.prio, s.clean, &s.s))
            .collect()
    }

    /// Record tokens that were just appended to the engine state.
    pub fn appended(&mut self, toks: &[u32]) {
        self.tokens.extend_from_slice(toks);
        self.epoch += 1;
    }

    /// Take a checkpoint at the current position (LRU of the end-of-turn kind).
    pub fn checkpoint<E: Engine<Snapshot = S>>(&mut self, eng: &mut E) -> Result<()> {
        let clean = self.clean;
        self.checkpoint_with(eng, PRIO_TAIL, clean)
    }

    /// Take a checkpoint at the current position with an eviction priority.
    pub fn checkpoint_with<E: Engine<Snapshot = S>>(
        &mut self,
        eng: &mut E,
        prio: u8,
        clean: bool,
    ) -> Result<()> {
        let cap = match prio {
            PRIO_TURN => Some(self.max_turn),
            PRIO_PRETHINK => Some(self.max_pre),
            PRIO_CUT => Some(1),
            PRIO_USER => Some(self.max_user),
            PRIO_SNAP => Some(self.max_snap),
            _ => None,
        };
        if self.max_snapshots == 0 || cap == Some(0) {
            return Ok(());
        }
        let pos = self.tokens.len();
        if pos == 0 {
            return Ok(());
        }
        self.clock += 1;
        if let Some(s) = self.snaps.iter_mut().find(|s| s.pos == pos) {
            let upgraded = rank(prio) > rank(s.prio);
            if upgraded {
                s.prio = prio;
            }
            s.used = self.clock;
            if let (true, Some(cap)) = (upgraded, cap) {
                if self.snaps.iter().filter(|s| s.prio == prio).count() > cap {
                    if let Some((i, _)) = self
                        .snaps
                        .iter()
                        .enumerate()
                        .filter(|(_, s)| s.prio == prio && s.pos != pos)
                        .min_by_key(|(_, s)| s.used)
                    {
                        self.snaps.remove(i);
                    }
                }
            }
            return Ok(());
        }
        // Bound live recurrent checkpoints separately from parked sessions.
        // Use the largest measured point to make room before copying another
        // GDN slab. Recheck actual size below (draft histories can grow).
        const LIVE_LIMIT: usize = 512 << 20;
        let estimate = eng
            .snapshot_size_hint()
            .max(self.snaps.iter().map(|s| s.bytes).max().unwrap_or(0));
        if estimate > LIVE_LIMIT {
            return Ok(());
        }
        let mut spare: Option<S> = None;
        if let Some(cap) = cap {
            if self.snaps.iter().filter(|s| s.prio == prio).count() >= cap {
                let (i, _) = self
                    .snaps
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.prio == prio)
                    .min_by_key(|(_, s)| s.used)
                    .unwrap();
                spare = Some(self.snaps.remove(i).s);
            }
        }
        if self.snaps.len() >= self.max_snapshots {
            let (i, low) = self
                .snaps
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| (rank(s.prio), s.used))
                .map(|(i, s)| (i, rank(s.prio)))
                .unwrap();
            if low > rank(prio) {
                return Ok(());
            }
            spare = Some(self.snaps.remove(i).s);
        }
        while self.live_snap_bytes().saturating_add(estimate) > LIVE_LIMIT {
            let Some((i, _)) = self
                .snaps
                .iter()
                .enumerate()
                .filter(|(_, s)| rank(s.prio) <= rank(prio))
                .min_by_key(|(_, s)| (rank(s.prio), s.used))
            else {
                return Ok(());
            };
            spare = Some(self.snaps.remove(i).s);
        }
        let mut s = match spare {
            Some(old) => eng.snapshot_reuse(old)?,
            None => eng.snapshot()?,
        };
        let packed = if self.zstd {
            eng.compress_snapshot(&mut s)
        } else {
            None
        };
        let bytes = E::snapshot_bytes(&s);
        if self.live_snap_bytes().saturating_add(bytes) > LIVE_LIMIT {
            return Ok(());
        }
        if let Some(sizes) = packed {
            self.stats.record_frame(sizes);
        }
        self.snaps.push(Snap {
            compressed: packed.is_some(),
            pos,
            s,
            used: self.clock,
            prio,
            clean,
            bytes,
        });
        Ok(())
    }
}

/// `(MemTotal, MemAvailable)` in bytes from /proc/meminfo; `None` where it cannot be read.
#[cfg(target_os = "macos")]
pub fn meminfo() -> (Option<u64>, Option<u64>) {
    (sched::physical_memory(), sched::available_memory().ok())
}
#[cfg(target_os = "linux")]
pub fn meminfo() -> (Option<u64>, Option<u64>) {
    let text = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let field = |name: &str| {
        text.lines()
            .find_map(|l| l.strip_prefix(name))
            .and_then(|r| r.trim().strip_suffix("kB"))
            .and_then(|n| n.trim().parse::<u64>().ok())
            .map(|k| k * 1024)
    };
    (field("MemTotal:"), field("MemAvailable:"))
}

/// Clamp host availability to the remaining allowance of every finite cgroup.
#[cfg(target_os = "linux")]
pub fn launch_available_memory(available: u64) -> Option<u64> {
    let groups = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    cgroup_headroom(available, &groups, std::path::Path::new("/sys/fs/cgroup"))
}

/// Resolve a cgroup v2 membership snapshot against its controller mount.
#[cfg(target_os = "linux")]
pub fn cgroup_headroom(mut free: u64, groups: &str, root: &std::path::Path) -> Option<u64> {
    let group = groups.lines().find_map(|l| l.strip_prefix("0::/"))?;
    let dir = root.join(group);
    for parent in dir.ancestors().take_while(|p| p.starts_with(root)) {
        if parent == root && !parent.join("memory.max").exists() {
            break;
        }
        let max = std::fs::read_to_string(parent.join("memory.max")).ok()?;
        if max.trim() != "max" {
            let used = std::fs::read_to_string(parent.join("memory.current")).ok()?;
            free = free.min(
                max.trim()
                    .parse::<u64>()
                    .ok()?
                    .saturating_sub(used.trim().parse().ok()?),
            );
        }
    }
    Some(free)
}

/// Reserve applied by the runtime when admitting long contexts.
pub fn launch_reserve(ctx: usize) -> u64 {
    if ctx >= crate::cow_pool::LONG_CTX {
        crate::cow_pool::reserve(ctx) as u64
    } else {
        0
    }
}

/// Budget for inactive sessions when no explicit byte count was supplied.
pub fn default_session_ram_bytes(total: Option<u64>) -> u64 {
    match total.unwrap_or(0) >> 30 {
        24.. => 512 << 20,
        16.. => 256 << 20,
        _ => 0,
    }
}

#[cfg(test)]
mod kv_truncate_tests {
    use super::*;
    use crate::engine::{EngineError, Result};

    struct KvStub {
        rung: usize,
        pure_attn: bool,
        tokens: Vec<u32>,
        logits: Vec<f32>,
    }

    impl KvStub {
        fn new(pure_attn: bool) -> Self {
            Self {
                rung: 0,
                pure_attn,
                tokens: Vec::new(),
                logits: vec![0.0; 64],
            }
        }
    }

    #[test]
    fn m3_prepare_selects_deepest_clean_live_rung() {
        for (taint, expected) in [(None, 512), (Some(511), 256)] {
            let mut eng = KvStub::new(false);
            let mut cache = PrefixCache::new(4);
            let mut prompt: Vec<_> = (0..800).collect();
            eng.prefill(&prompt[..256]).unwrap();
            cache.appended(&prompt[..256]);
            cache.checkpoint(&mut eng).unwrap();
            eng.prefill(&prompt[256..]).unwrap();
            cache.appended(&prompt[256..]);
            eng.rung = 512;
            if let Some(pos) = taint {
                cache.mark_fast_taint(pos);
            }
            prompt[650] = 0;
            assert_eq!(cache.prepare(&mut eng, &prompt, true).unwrap(), expected);
            assert_eq!(cache.tokens, prompt[..expected]);
            assert_eq!(eng.tokens, cache.tokens);
        }
    }

    impl Engine for KvStub {
        fn turn_position(&self, prefix: &[u32]) -> usize {
            if self.rung <= prefix.len() {
                self.rung
            } else {
                0
            }
        }
        fn restore_turn(&mut self, prefix: &[u32], ordinary: usize) -> Result<()> {
            assert_eq!(ordinary, 256);
            assert_eq!(prefix.len(), self.rung);
            assert!(self.tokens.starts_with(prefix));
            self.tokens.truncate(self.rung);
            Ok(())
        }
        type Snapshot = usize;
        fn n_ctx(&self) -> usize {
            1024
        }
        fn n_vocab(&self) -> usize {
            64
        }
        fn n_past(&self) -> usize {
            self.tokens.len()
        }
        fn reset(&mut self) {
            self.tokens.clear();
        }
        fn prefill(&mut self, tokens: &[u32]) -> Result<&[f32]> {
            self.tokens.extend_from_slice(tokens);
            Ok(&self.logits)
        }
        fn snapshot(&mut self) -> Result<usize> {
            Ok(self.tokens.len())
        }
        fn restore(&mut self, snap: &usize) -> Result<()> {
            self.tokens.truncate(*snap);
            Ok(())
        }
        fn state_id(&self) -> Option<String> {
            if self.pure_attn {
                Some(
                    "oxe-state-v1 att=40 kv_heads=8 head_dim=128 conv=0 ssm=0 f16kv mtp=false"
                        .into(),
                )
            } else {
                Some("oxe-state-v1 att=10 kv_heads=2 head_dim=256 conv=4096 ssm=65536 f16kv mtp=false".into())
            }
        }
        fn snap_load(&mut self, r: &mut dyn std::io::Read, n_pos: usize) -> Result<()> {
            let mut b = [0u8; 25];
            r.read_exact(&mut b)
                .map_err(|e| EngineError(e.to_string()))?;
            if b[24] != SNAP_KV_TRUNCATE || !self.pure_attn || n_pos > self.tokens.len() {
                return Err(EngineError("kv truncate unsupported".into()));
            }
            let pos = u64::from_le_bytes(b[0..8].try_into().unwrap()) as usize;
            assert_eq!(pos, n_pos);
            self.tokens.truncate(n_pos);
            Ok(())
        }
    }

    #[test]
    fn pure_attention_rewinds_at_1_token_granularity_while_recurrent_snaps_to_checkpoint() {
        let base: Vec<u32> = (1..=100).collect();
        let mut diverged = base[..87].to_vec();
        diverged.extend_from_slice(&[200, 201, 202]);

        // Pure-attention (`conv=0 ssm=0`): truncates directly to exact LCP 87 instead of snapping to 32.
        let mut pure_eng = KvStub::new(true);
        let mut pure_cache = PrefixCache::new(8);
        pure_eng.prefill(&base[..32]).unwrap();
        pure_cache.appended(&base[..32]);
        pure_cache.checkpoint(&mut pure_eng).unwrap();
        pure_eng.prefill(&base[32..]).unwrap();
        pure_cache.appended(&base[32..]);
        let n_pure = pure_cache.prepare(&mut pure_eng, &diverged, true).unwrap();
        assert_eq!(n_pure, 87);
        assert_eq!(pure_cache.last_src, "kv-truncate");
        assert_eq!(pure_eng.n_past(), 87);
        assert_eq!(pure_cache.tokens, diverged[..87]);
        assert!(!pure_cache.clean);

        // Recurrent/GDN (`conv > 0, ssm > 0`): NEVER truncates; snaps safely to checkpoint at 32.
        let mut rec_eng = KvStub::new(false);
        let mut rec_cache = PrefixCache::new(8);
        rec_eng.prefill(&base[..32]).unwrap();
        rec_cache.appended(&base[..32]);
        rec_cache.checkpoint(&mut rec_eng).unwrap();
        rec_eng.prefill(&base[32..]).unwrap();
        rec_cache.appended(&base[32..]);
        let n_rec = rec_cache.prepare(&mut rec_eng, &diverged, true).unwrap();
        assert_eq!(n_rec, 32);
        assert_eq!(rec_cache.last_src, "checkpoint");
        assert_eq!(rec_eng.n_past(), 32);
        assert_eq!(rec_cache.tokens, base[..32]);
    }

    #[test]
    fn long_prompt_ignores_tiny_live_checkpoint_and_resets_cleanly() {
        let long_prompt: Vec<u32> = (1..=320).collect();
        // Diverged short prompt sharing only the BOS token (`1`) with the long prompt.
        let short_prompt: Vec<u32> = vec![1, 900, 901, 902, 903];

        let mut eng = KvStub::new(false);
        let mut cache = PrefixCache::new(8);
        eng.prefill(&long_prompt[..1]).unwrap();
        cache.appended(&long_prompt[..1]);
        cache.checkpoint(&mut eng).unwrap(); // tiny BOS checkpoint at pos = 1
        eng.prefill(&long_prompt[1..]).unwrap();
        cache.appended(&long_prompt[1..]);

        let n = cache.prepare(&mut eng, &short_prompt, true).unwrap();
        assert_eq!(
            n, 0,
            "tiny <64 live checkpoint after >256 prompt must reset cleanly"
        );
        assert_eq!(cache.last_src, "none");
        assert_eq!(eng.n_past(), 0);
        assert!(cache.tokens.is_empty());
    }

    #[test]
    fn fast_taint_pos_isolates_fast_to_strict_while_preserving_fast_to_fast_reuse() {
        let prompt: Vec<u32> = (1..=100).collect();
        let fast_reply: Vec<u32> = (101..=120).collect();
        let mut next_turn = prompt.clone();
        next_turn.extend_from_slice(&fast_reply);
        next_turn.extend_from_slice(&[201, 202, 203]);

        // 1. Recurrent engine (checkpoint-based): strict prompt (0..100) + fast reply (100..120).
        let mut eng = KvStub::new(false);
        let mut cache = PrefixCache::new(8);
        eng.prefill(&prompt).unwrap();
        cache.appended(&prompt);
        cache.prompt_len = prompt.len();
        cache.checkpoint(&mut eng).unwrap(); // strict checkpoint at 100
        assert_eq!(cache.fast_taint_pos, None);

        // Simulate fast-decoded reply tokens at positions 100..120.
        cache.mark_fast_taint(cache.tokens.len());
        eng.prefill(&fast_reply).unwrap();
        cache.appended(&fast_reply);
        cache.checkpoint(&mut eng).unwrap(); // fast-tainted checkpoint at 120
        assert_eq!(cache.fast_taint_pos, Some(100));

        // 1a. Fast -> Fast: gets 100% KV reuse across the entire 120-token prefix.
        let n_fast = cache.prepare_for(&mut eng, &next_turn, true, true).unwrap();
        assert_eq!(n_fast, 120);
        assert_eq!(cache.last_src, "live");
        assert_eq!(cache.fast_taint_pos, Some(100));

        // 1b. Fast -> Strict: clamps reusable prefix to <= fast_taint_pos (100), keeping 100%
        //     of the strict prompt cached and clearing fast_taint_pos!
        let n_strict = cache
            .prepare_for(&mut eng, &next_turn, true, false)
            .unwrap();
        assert_eq!(n_strict, 100);
        assert_eq!(cache.last_src, "checkpoint");
        assert_eq!(eng.n_past(), 100);
        assert_eq!(cache.tokens, prompt);
        assert_eq!(cache.fast_taint_pos, None);

        // 2. Pure-attention engine (`conv=0 ssm=0`): clamps via exact KV truncation at 100 even
        //    without a checkpoint at 100.
        let mut pure_eng = KvStub::new(true);
        let mut pure_cache = PrefixCache::new(8);
        pure_eng.prefill(&prompt).unwrap();
        pure_cache.appended(&prompt);
        pure_cache.prompt_len = prompt.len();
        pure_cache.mark_fast_taint(pure_cache.tokens.len());
        pure_eng.prefill(&fast_reply).unwrap();
        pure_cache.appended(&fast_reply);
        assert_eq!(pure_cache.fast_taint_pos, Some(100));

        let n_pure_strict = pure_cache
            .prepare_for(&mut pure_eng, &next_turn, true, false)
            .unwrap();
        assert_eq!(n_pure_strict, 100);
        assert_eq!(pure_cache.last_src, "kv-truncate");
        assert_eq!(pure_eng.n_past(), 100);
        assert_eq!(pure_cache.fast_taint_pos, None);
    }

    /// Segmented recurrent stub simulating Qwen4-35B-A3B's large GDN recurrent snapshots
    /// (`snap_bytes` per checkpoint, `4 B/tok` KV rows) for 3-thread 16K agentic parking tests.
    struct HeavyRecurrentStub {
        tokens: Vec<u32>,
        logits: Vec<f32>,
        snap_bytes: usize,
        head_snap_bytes: usize,
    }

    #[derive(Clone)]
    struct HeavySnap {
        pos: usize,
        tokens: Vec<u32>,
        reported_bytes: usize,
    }

    impl HeavyRecurrentStub {
        fn new(snap_bytes: usize, head_snap_bytes: usize) -> Self {
            Self {
                tokens: Vec::new(),
                logits: vec![0.0; 64],
                snap_bytes,
                head_snap_bytes,
            }
        }
    }

    impl Engine for HeavyRecurrentStub {
        type Snapshot = HeavySnap;
        fn n_ctx(&self) -> usize {
            65536
        }
        fn n_vocab(&self) -> usize {
            64
        }
        fn n_past(&self) -> usize {
            self.tokens.len()
        }
        fn reset(&mut self) {
            self.tokens.clear();
        }
        fn prefill(&mut self, tokens: &[u32]) -> Result<&[f32]> {
            self.tokens.extend_from_slice(tokens);
            Ok(&self.logits)
        }
        fn snapshot(&mut self) -> Result<HeavySnap> {
            Ok(HeavySnap {
                pos: self.tokens.len(),
                tokens: self.tokens.clone(),
                reported_bytes: self.snap_bytes,
            })
        }
        fn restore(&mut self, snap: &HeavySnap) -> Result<()> {
            assert!(self.tokens.len() >= snap.pos && self.tokens[..snap.pos] == snap.tokens[..]);
            self.tokens.truncate(snap.pos);
            Ok(())
        }
        fn snapshot_size_hint(&self) -> usize {
            self.snap_bytes
        }
        fn snapshot_bytes(s: &HeavySnap) -> usize {
            s.reported_bytes
        }
        fn state_size_hint(&self) -> usize {
            self.tokens.len() * 4 + self.head_snap_bytes
        }
        fn state_id(&self) -> Option<String> {
            Some(
                "oxe-state-v1 att=10 kv_heads=2 head_dim=256 conv=4096 ssm=65536 f16kv mtp=false"
                    .into(),
            )
        }
        fn kv_row_bytes(&self) -> usize {
            4
        }
        fn kv_rows_save(&mut self, a: usize, b: usize, w: &mut dyn std::io::Write) -> Result<()> {
            for &t in &self.tokens[a..b] {
                w.write_all(&t.to_le_bytes())
                    .map_err(|e| EngineError(e.to_string()))?;
            }
            Ok(())
        }
        #[expect(clippy::chunks_exact_to_as_chunks)]
        fn kv_rows_load(&mut self, a: usize, b: usize, r: &mut dyn std::io::Read) -> Result<()> {
            let mut buf = vec![0u8; (b - a) * 4];
            r.read_exact(&mut buf)
                .map_err(|e| EngineError(e.to_string()))?;
            self.tokens.truncate(a);
            self.tokens.extend(
                buf.chunks_exact(4)
                    .map(|c| u32::from_le_bytes(c.try_into().unwrap())),
            );
            Ok(())
        }
        fn snap_save_live(&mut self, w: &mut dyn std::io::Write) -> Result<()> {
            let mut buf = vec![0u8; self.head_snap_bytes.max(8)];
            buf[0..8].copy_from_slice(&(self.tokens.len() as u64).to_le_bytes());
            w.write_all(&buf).map_err(|e| EngineError(e.to_string()))
        }
        fn snap_load(&mut self, r: &mut dyn std::io::Read, n_pos: usize) -> Result<()> {
            let mut buf = vec![0u8; self.head_snap_bytes.max(8)];
            r.read_exact(&mut buf)
                .map_err(|e| EngineError(e.to_string()))?;
            let pos = u64::from_le_bytes(buf[0..8].try_into().unwrap()) as usize;
            if pos != n_pos || self.tokens.len() < n_pos {
                return Err(EngineError("heavy stub snap mismatch".into()));
            }
            self.tokens.truncate(n_pos);
            Ok(())
        }
    }

    #[test]
    fn snapshot_zstd_radix_budget() {
        let mut eng = HeavyRecurrentStub::new(0, 48 << 10);
        let mut cache = PrefixCache::new(4);
        cache.zstd = true;
        cache.park_budget = 8 << 10;
        cache.park_min = 256;
        let tokens = vec![4; 512];
        eng.prefill(&tokens).unwrap();
        cache.appended(&tokens);
        cache.prompt_len = tokens.len();
        cache.prepare(&mut eng, &[8; 513], true).unwrap();
        assert_eq!(cache.stats.snapshot_zstd_stored, 1);
        assert_eq!(
            cache.parked_bytes(),
            2048 + cache.stats.snapshot_zstd_compressed_bytes as usize
        );
        assert!(cache.parked_bytes() <= cache.park_budget);
        let mut next = tokens.clone();
        next.push(2);
        assert_eq!(cache.prepare(&mut eng, &next, true).unwrap(), 512);
        assert_eq!(eng.tokens, tokens);
        assert_eq!(cache.stats.snapshot_zstd_restores, 1);
    }

    #[test]
    fn agent_live_budget_evicts_oldest_turn_before_anchor() {
        let mut e = HeavyRecurrentStub::new(200 << 20, 0);
        let mut c = PrefixCache::new(12);
        for prio in [PRIO_ANCHOR, PRIO_TURN, PRIO_TURN] {
            e.prefill(&[1]).unwrap();
            c.appended(&[1]);
            c.checkpoint_with(&mut e, prio, true).unwrap();
        }
        assert_eq!(c.snapshot_positions(), [1, 3]);
        assert_eq!(c.live_snap_bytes(), 400 << 20);
        e.snap_bytes = 513 << 20;
        e.prefill(&[1]).unwrap();
        c.appended(&[1]);
        c.checkpoint_with(&mut e, PRIO_ANCHOR, true).unwrap();
        assert_eq!(c.snapshot_positions(), [1, 3]);
    }

    #[test]
    fn v0515_multi_thread_park_strips_bloated_snaps_and_fits_three_16k_threads() {
        // Simulates 3 concurrent 16K `oxstack/oxa` agent threads sharing a 12K (48-block)
        // system+repo prefix + 4K (16-block) unique suffix each.
        // Scaled 1:1000 of Qwen4-35B-A3B: each GDN snapshot is 48 KiB (representing 48 MiB).
        // With 4 PRIO_TURN + 2 PRIO_PRETHINK + 1 PRIO_TAIL + 1 PRIO_QUERY = 8 snaps (~384 KiB),
        // `going` alone exceeds the tight 320 KiB budget unless intermediate snaps are stripped!
        const SHARED_BLOCKS: usize = 48; // 12,288 tokens
        const SUFFIX_BLOCKS: usize = 16; // 4,096 tokens
        const SHARED_TOKS: usize = SHARED_BLOCKS * RADIX_BLOCK;
        const THREAD_TOKS: usize = (SHARED_BLOCKS + SUFFIX_BLOCKS) * RADIX_BLOCK; // 16,384 tokens
        const SNAP_BYTES: usize = 48 * 1024;
        const HEAD_SNAP_BYTES: usize = 48 * 1024;

        let shared: Vec<u32> = (1..=SHARED_TOKS as u32).collect();
        let make_thread = |tag: u32| -> Vec<u32> {
            let mut v = shared.clone();
            for i in 0..(SUFFIX_BLOCKS * RADIX_BLOCK) as u32 {
                v.push(tag * 100_000 + i + 1);
            }
            v
        };
        let thread_a = make_thread(1);
        let thread_b = make_thread(2);
        let thread_c = make_thread(3);

        let mut eng = HeavyRecurrentStub::new(SNAP_BYTES, HEAD_SNAP_BYTES);
        let mut cache = PrefixCache::new(12);
        // Tight budget: ~320 KiB total RAM for ALL parked threads!
        // Unique KV for 3 threads = (48 shared + 3*16 suffixes) * 1 KiB = 96 KiB.
        // 2 parked threads' head_snap + PRIO_QUERY = 2 * (48 + 48) = 192 KiB.
        // Total with intermediate-snap stripping = 96 + 192 = 288 KiB <= 320 KiB!
        // Without stripping: a SINGLE thread's `going` = 8 * 48 KiB = 384 KiB > 320 KiB -> silent drop!
        cache.park_budget = 320 * 1024;
        cache.park_min = 256;
        cache.max_turn = 4;
        cache.max_pre = 2;

        // Helper: run a thread with anchor + 4 TURN + 2 PRETHINK + 1 TAIL + 1 QUERY checkpoints.
        let populate_thread = |cache: &mut PrefixCache<HeavySnap>,
                               eng: &mut HeavyRecurrentStub,
                               toks: &[u32],
                               from: usize| {
            let ckpts: &[(usize, u8)] = &[
                (SHARED_TOKS, PRIO_ANCHOR),
                (SHARED_TOKS + 512, PRIO_TURN),
                (SHARED_TOKS + 1024, PRIO_TURN),
                (SHARED_TOKS + 1536, PRIO_TURN),
                (SHARED_TOKS + 2048, PRIO_TURN),
                (SHARED_TOKS + 2560, PRIO_PRETHINK),
                (SHARED_TOKS + 3072, PRIO_PRETHINK),
                (SHARED_TOKS + 3328, PRIO_TAIL),
                (SHARED_TOKS + 3584, PRIO_QUERY),
            ];
            let mut cur = from;
            for &(pos, prio) in ckpts {
                if pos > cur {
                    eng.prefill(&toks[cur..pos]).unwrap();
                    cache.appended(&toks[cur..pos]);
                    cur = pos;
                }
                if pos == cur {
                    cache.checkpoint_with(eng, prio, true).unwrap();
                }
            }
            if cur < toks.len() {
                eng.prefill(&toks[cur..]).unwrap();
                cache.appended(&toks[cur..]);
            }
            cache.prompt_len = toks.len();
        };

        // 1. Run Thread A (16K)
        populate_thread(&mut cache, &mut eng, &thread_a, 0);
        assert_eq!(eng.n_past(), THREAD_TOKS);

        // 2. Switch to Thread B (16K): Thread A MUST park cleanly (NOT silently dropped!)
        let mut prompt_b = thread_b.clone();
        prompt_b.push(999_001);
        let n_b = cache.prepare(&mut eng, &prompt_b, true).unwrap();
        assert_eq!(n_b, SHARED_TOKS, "Thread B reuses 12K shared anchor");
        assert!(
            cache.stats.parks >= 1,
            "Thread A must park without silent drop"
        );
        assert!(
            cache.stats.park_snaps_stripped >= 7,
            "intermediate TURN/PRETHINK/TAIL snaps must be stripped under budget pressure, got {}",
            cache.stats.park_snaps_stripped
        );
        populate_thread(&mut cache, &mut eng, &thread_b, n_b);

        // 3. Switch to Thread C (16K): Thread B MUST also park cleanly while Thread A stays parked!
        let mut prompt_c = thread_c.clone();
        prompt_c.push(999_002);
        let n_c = cache.prepare(&mut eng, &prompt_c, true).unwrap();
        assert_eq!(n_c, SHARED_TOKS, "Thread C reuses 12K shared anchor");
        assert_eq!(
            cache.radix_stats().sessions,
            2,
            "both Thread A and Thread B must remain parked while Thread C is live (3 concurrent 16K threads!)"
        );
        assert!(cache.parked_bytes() <= cache.park_budget);
        populate_thread(&mut cache, &mut eng, &thread_c, n_c);

        // 4. Switch back to Thread A (continuation): instant CoW unpark skipping all 48 shared blocks!
        let skip0 = cache.radix_stats().cow_blocks_skipped;
        let load0 = cache.radix_stats().cow_blocks_loaded;
        let mut prompt_a2 = thread_a.clone();
        prompt_a2.push(999_003);
        let n_a2 = cache.prepare(&mut eng, &prompt_a2, true).unwrap();
        assert_eq!(n_a2, THREAD_TOKS, "Thread A resumes at full 16K from RAM");
        assert_eq!(cache.last_src, "parked");
        assert_eq!(
            cache.radix_stats().cow_blocks_skipped - skip0,
            SHARED_BLOCKS as u64,
            "all 48 shared prefix blocks must be CoW-skipped in 0.00 ms"
        );
        assert_eq!(
            cache.radix_stats().cow_blocks_loaded - load0,
            SUFFIX_BLOCKS as u64,
            "only the 16 divergent suffix blocks should load"
        );
        assert_eq!(eng.tokens, thread_a);
        // PRIO_QUERY checkpoint survived stripping so branching at PRIO_QUERY still works!
        assert!(
            cache.has_snapshot_at(SHARED_TOKS + 3584),
            "PRIO_QUERY checkpoint must be preserved when intermediate TURN/PRETHINK snaps are stripped"
        );

        // 5. Switch to Thread B (continuation) AND verify all 3 threads stay resident!
        let skip1 = cache.radix_stats().cow_blocks_skipped;
        let mut prompt_b2 = thread_b.clone();
        prompt_b2.push(999_004);
        let n_b2 = cache.prepare(&mut eng, &prompt_b2, true).unwrap();
        assert_eq!(n_b2, THREAD_TOKS, "Thread B resumes at full 16K from RAM");
        assert_eq!(
            cache.radix_stats().cow_blocks_skipped - skip1,
            SHARED_BLOCKS as u64
        );
        assert_eq!(eng.tokens, thread_b);

        // 6. Fast-taint isolation across parked threads: taint Thread B at SHARED_TOKS + 3584,
        //    park it by switching to Thread C, then verify a `:strict` request for Thread B clamps
        //    at SHARED_TOKS + 3584 while a `:fast` request resumes the full 16K!
        cache.mark_fast_taint(SHARED_TOKS + 3584);
        let mut prompt_c2 = thread_c.clone();
        prompt_c2.push(999_005);
        assert_eq!(
            cache.prepare(&mut eng, &prompt_c2, true).unwrap(),
            THREAD_TOKS
        );

        let n_b_strict = cache
            .prepare_for(&mut eng, &prompt_b2, true, false)
            .unwrap();
        assert_eq!(
            n_b_strict,
            SHARED_TOKS + 3584,
            ":strict must clamp parked fast-tainted thread to <= fast_taint_pos"
        );
        assert_eq!(cache.fast_taint_pos, None);
    }

    #[test]
    fn v0519_prefill_taint_pos_isolates_strict_and_fast_while_preserving_turbo_reuse() {
        let prompt: Vec<u32> = (1..=512).collect();
        let turbo_reply: Vec<u32> = (601..=616).collect();
        let mut next_turn = prompt.clone();
        next_turn.extend_from_slice(&turbo_reply);
        next_turn.extend_from_slice(&[701, 702]);

        // 1. Live recurrent engine: strict prefix 0..256 (checkpoint at 256), then :turbo-prefilled
        //    256..512 (`prefill_taint_pos = Some(256)`), then :turbo decode 512..528 (`fast_taint_pos = Some(512)`).
        let mut eng = KvStub::new(false);
        let mut cache = PrefixCache::new(8);
        eng.prefill(&prompt[..256]).unwrap();
        cache.appended(&prompt[..256]);
        cache.checkpoint(&mut eng).unwrap(); // strict anchor at 256

        cache.mark_prefill_taint(256);
        eng.prefill(&prompt[256..]).unwrap();
        cache.appended(&prompt[256..]);
        cache.prompt_len = prompt.len();
        cache.record_last_prompt_turbo(&prompt, &[1.0; 64]);
        cache.checkpoint(&mut eng).unwrap(); // turbo-tainted checkpoint at 512

        cache.mark_fast_taint(512);
        eng.prefill(&turbo_reply).unwrap();
        cache.appended(&turbo_reply);
        assert_eq!(cache.prefill_taint_pos, Some(256));
        assert_eq!(cache.fast_taint_pos, Some(512));
        assert_eq!(cache.strict_taint_pos(), Some(256));

        // 1a. `cached_prompt_logits` MUST reject turbo-tainted logits for Strict/Fast, allow for Turbo!
        assert!(cache.cached_prompt_logits(&prompt).is_none());
        assert!(cache
            .cached_prompt_logits_for(&prompt, TaintReuse::Fast)
            .is_none());
        assert!(cache
            .cached_prompt_logits_for(&prompt, TaintReuse::Turbo)
            .is_some());

        // 1b. Turbo -> Turbo gets 100% live KV reuse (528 tokens).
        let n_turbo = cache
            .prepare_with_taint(&mut eng, &next_turn, true, TaintReuse::Turbo)
            .unwrap();
        assert_eq!(n_turbo, 528);
        assert_eq!(cache.prefill_taint_pos, Some(256));
        assert_eq!(cache.fast_taint_pos, Some(512));

        // 1c. Turbo -> Fast MUST clamp to <= prefill_taint_pos (256), never reusing turbo-prefilled KV!
        let n_fast = cache
            .prepare_with_taint(&mut eng, &next_turn, true, TaintReuse::Fast)
            .unwrap();
        assert_eq!(n_fast, 256, ":fast must clamp to <= prefill_taint_pos");
        assert_eq!(cache.prefill_taint_pos, None);
        assert_eq!(cache.fast_taint_pos, None);

        // 2. Re-taint from pos 0 (`prefill_taint_pos = Some(0)`), verify Turbo exact-prompt-repeat
        //    succeeds, while Strict and Fast BOTH reject exact-prompt-repeat and reset to 0!
        let mut eng2 = KvStub::new(true);
        let mut cache2 = PrefixCache::new(8);
        cache2.mark_prefill_taint(0);
        eng2.prefill(&prompt).unwrap();
        cache2.appended(&prompt);
        cache2.prompt_len = prompt.len();
        // A prior clean evaluation must never supply the first row for sparse KV.
        cache2.record_last_prompt(&prompt, &[1.0; 64]);
        assert!(cache2
            .try_exact_prompt_repeat_with_taint(&mut eng2, &prompt, TaintReuse::Turbo)
            .unwrap()
            .is_none());
        cache2.record_last_prompt_turbo(&prompt, &[2.0; 64]);
        assert_eq!(
            cache2
                .try_exact_prompt_repeat_with_taint(&mut eng2, &prompt, TaintReuse::Turbo)
                .unwrap(),
            Some(vec![2.0; 64])
        );
        assert!(cache2
            .try_exact_prompt_repeat_with_taint(&mut eng2, &prompt, TaintReuse::Fast)
            .unwrap()
            .is_none());
        assert!(cache2
            .try_exact_prompt_repeat_with_taint(&mut eng2, &prompt, TaintReuse::Strict)
            .unwrap()
            .is_none());
        assert_eq!(
            cache2
                .prepare_with_taint(&mut eng2, &prompt, true, TaintReuse::Strict)
                .unwrap(),
            0
        );
        assert_eq!(cache2.prefill_taint_pos, None);

        // 3. Parked radix + monolithic spill isolation: a turbo-prefilled session parked in radix
        //    must NEVER be matched by Strict or Fast, NEVER appear in `live_blocks_hex()` or
        //    `radix_block_by_chain()`, and NEVER drain into disk session cache.
        let mut r_eng = HeavyRecurrentStub::new(4096, 4096);
        let mut r_cache = PrefixCache::new(8);
        r_cache.park_budget = 1 << 20;
        r_cache.park_min = 64;
        let t_a: Vec<u32> = (1..=512).collect();
        let t_b: Vec<u32> = (10_001..=10_512).collect();
        r_cache.mark_prefill_taint(0);
        r_eng.prefill(&t_a).unwrap();
        r_cache.appended(&t_a);
        r_cache.prompt_len = t_a.len();
        assert!(
            r_cache.live_blocks_hex(r_eng.n_past()).is_empty(),
            "live_blocks_hex must clamp to <= prefill_taint_pos (0)"
        );
        // Switch to unrelated strict session B so turbo session A parks into radix.
        assert_eq!(
            r_cache
                .prepare_with_taint(&mut r_eng, &t_b, true, TaintReuse::Strict)
                .unwrap(),
            0
        );
        r_eng.prefill(&t_b).unwrap();
        r_cache.appended(&t_b);
        r_cache.prompt_len = t_b.len();

        let mut probe_a = t_a.clone();
        probe_a.push(999);
        assert_eq!(
            r_cache
                .prepare_with_taint(&mut r_eng, &probe_a, true, TaintReuse::Fast)
                .unwrap(),
            0,
            ":fast must never unpark a :turbo-prefill-tainted parked session"
        );
        assert_eq!(
            r_cache
                .prepare_with_taint(&mut r_eng, &probe_a, true, TaintReuse::Strict)
                .unwrap(),
            0,
            ":strict must never unpark a :turbo-prefill-tainted parked session"
        );
        assert_eq!(
            r_cache
                .prepare_with_taint(&mut r_eng, &probe_a, true, TaintReuse::Turbo)
                .unwrap(),
            512,
            ":turbo may still reuse its own parked :turbo-prefilled session"
        );
        assert_eq!(r_cache.prefill_taint_pos, Some(0));

        // Park A again and keep both rows in the LRU. Select by the parked
        // session's taint even when the live state is clean.
        r_cache.record_last_prompt_turbo(&t_a, &[2.0; 64]);
        r_cache.record_last_prompt(&t_a, &[1.0; 64]);
        r_cache
            .prepare_with_taint(&mut r_eng, &t_b, true, TaintReuse::Strict)
            .unwrap();
        assert_eq!(r_cache.prefill_taint_pos, None);
        assert_eq!(
            r_cache
                .try_exact_prompt_repeat_with_taint(&mut r_eng, &t_a, TaintReuse::Turbo)
                .unwrap(),
            Some(vec![2.0; 64])
        );
    }
}

#[test]
fn snapshot_zstd_corrupt_frame() {
    let mut frame = Frame::pack(&[0; 4096]).unwrap();
    *frame.data.last_mut().unwrap() ^= 1;
    assert!(frame.decode().is_err());
    assert!(Frame::pack(&[1, 2, 3]).is_none());
}

#[test]
fn snapshot_zstd_density() {
    // Compare dense FP32 recurrent state with a fixed-capacity buffer where
    // one quarter of the rows are populated. Change the active rows each turn.
    let mut seed = 37u32;
    let mut bytes = vec![0u8; 8 << 20];
    for active in [bytes.len() / 4, bytes.len()] {
        let mut stored = 0;
        let mut write = 0.;
        let mut read = 0.;
        for _ in 0..4 {
            for word in bytes[..active].as_chunks_mut::<4>().0 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                word.copy_from_slice(&((seed as i32 as f32) * 1e-11).to_le_bytes());
            }
            let start = std::time::Instant::now();
            let frame = Frame::pack(&bytes).unwrap();
            write += start.elapsed().as_secs_f64();
            stored += frame.len();
            let start = std::time::Instant::now();
            let decoded = frame.decode().unwrap();
            read += start.elapsed().as_secs_f64();
            assert!(bytes == decoded);
        }
        let ratio = 4. * bytes.len() as f64 / stored as f64;
        eprintln!(
            "active={active} ratio={ratio:.3} encode_ms={:.3} decode_ms={:.3}",
            write * 250.,
            read * 250.
        );
        if active < bytes.len() {
            assert!(ratio >= 2.);
        }
    }
}
