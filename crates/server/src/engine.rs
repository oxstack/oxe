//! The model interface the server needs. The real implementation will wrap `model`
//! (qwen35moe decode, M2) once it lands; until then [`StubEngine`] stands in.
//!
//! State model: the engine holds one sequence. Its attention KV covers positions
//! `0..n_past`; the recurrent (delta-net) state is that after token `n_past - 1`. Recurrent
//! state cannot be rewound, so going back to an earlier position is only possible through
//! a [`Engine::snapshot`] taken at that position. Restoring a snapshot taken at position
//! `p` is valid as long as KV positions `< p` were not rewritten since, which the server's
//! prefix cache guarantees (it drops snapshots past the point it rewinds to).

use std::fmt;

#[derive(Debug, Clone)]
pub struct EngineError(pub String);
impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for EngineError {}

pub type Result<T> = std::result::Result<T, EngineError>;

/// A strict greedy winner and its raw target logit before any sampling transforms.
#[derive(Clone, Copy, Debug)]
pub struct Top1 {
    pub token: u32,
    pub score: f32,
}

impl Top1 {
    pub fn from_row(row: &[f32]) -> Self {
        let token = crate::sampling::argmax(row);
        Self {
            token,
            score: row[token as usize],
        }
    }
}

pub type FutureJob =
    Box<dyn FnOnce(&[u8], &[u32], &dyn Fn() -> bool) -> Option<(Vec<u8>, Vec<f32>)> + Send>;

/// The audit API transfers ownership of each retained row. Reuse buffers
/// returned by the decode loop without retaining an unbounded vocabulary.
#[derive(Default)]
pub(crate) struct LogitPool(Vec<Vec<f32>>);
impl LogitPool {
    pub(crate) fn copy(&mut self, src: &[f32]) -> Vec<f32> {
        let mut v = self.0.pop().unwrap_or_default();
        v.clear();
        v.extend_from_slice(src);
        v
    }
    pub(crate) fn recycle(&mut self, mut row: Vec<f32>) {
        if self.0.len() < 16 && (1..=262144).contains(&row.capacity()) {
            row.clear();
            self.0.push(row);
        }
    }
}

#[test]
fn logits_reused_without_stale_values() {
    let mut p = LogitPool::default();
    let row = p.copy(&[1., 2., 3.]);
    let ptr = row.as_ptr();
    p.recycle(row);
    let row = p.copy(&[-0., 4.]);
    assert_eq!(ptr, row.as_ptr());
    assert_eq!(row, [-0., 4.]);
    assert_eq!(row[0].to_bits(), (-0f32).to_bits());
}

/// Target-verified linear path. Winners include the uncommitted bonus.
/// Full rows in commit order are only retained for the logit audit.
pub struct VerifiedBlock {
    pub extra: Vec<u32>,
    pub winners: Vec<u32>,
    pub rows: Vec<Vec<f32>>,
}

/// Prefix of the error an engine returns from a prefill call it aborted on the cancel flag (state rolled back to the
/// call's start); see `Engine::set_cancel`.
pub const CANCELLED_MARK: &str = "[cancelled]";

/// Per-request near-lossless `:fast` / `:turbo` decode/verify acceleration knobs.
/// All levers stay disabled in `FastMode::Strict` (the default).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FastConfig {
    /// Logit margin delta for relaxed greedy speculative acceptance (0.0 = strict exact).
    pub relax_delta: f32,
    /// Minimum top-1 vs top-2 logit gap required to lock out relaxation (0.0 = off).
    pub gap_lock: f32,
    /// Dynamic MoE router weight threshold for multi-token verify pruning (0.0 = strict off).
    pub moe_prune_tau: f32,
    /// Dynamic MoE router weight threshold for solo T=1 decode pruning (0.0 = strict off).
    pub moe_prune_tau_solo: f32,
    /// Minimum active experts retained when MoE pruning is enabled (0 = engine tier default).
    pub moe_min_k: usize,
    /// Leading MoE layers exempt from dynamic pruning.
    pub moe_edge_first: usize,
    /// Trailing MoE layers exempt from dynamic pruning.
    pub moe_edge_last: usize,
    /// Query-sparse attention top-k limit (0 = off).
    pub qsa_top_k: usize,
    /// Flash-attention middle chunk cap (0 = off).
    pub fattn_mid_chunks: usize,
    /// Draft head static row cap (0 = use the configured draft vocabulary).
    pub fast_vocab_cap: usize,
    /// Enable loop-1 cascade fast path for looped/self-speculative models.
    pub loop1_cascade: bool,
    /// Defer the vocabulary head until Loop 2 on looped dense models.
    pub loop1_deferred: bool,
    /// Enable per-request Hexagon HMX dense speculative verify (e.g. Nanbeige).
    pub npu_verify: bool,
    /// Whether this configuration represents `:turbo` mode (vs `:fast`).
    pub turbo: bool,
}

impl FastConfig {
    /// MiniCPM5 routes sixteen experts. Applying an eight-way router's
    /// absolute floor here caused incoherent output in live HTTP trials.
    pub(crate) fn for_router(mut self, used: usize) -> Self {
        if used >= 16 {
            self.moe_min_k = self.moe_min_k.max(if self.turbo { 11 } else { 12 });
            self.relax_delta = self.relax_delta.min(if self.turbo { 1.1 } else { 0.5 });
        }
        self
    }

    /// Default near-lossless `:fast` configuration.
    pub const fn default_near_lossless() -> Self {
        Self {
            relax_delta: 0.80,
            gap_lock: 3.0,
            moe_prune_tau: 0.035,
            moe_prune_tau_solo: 0.055,
            moe_min_k: 0,
            moe_edge_first: 3,
            moe_edge_last: 2,
            qsa_top_k: 512,
            fattn_mid_chunks: 2,
            fast_vocab_cap: 0,
            loop1_cascade: true,
            loop1_deferred: true,
            npu_verify: true,
            turbo: false,
        }
    }

    /// Default aggressive `:turbo` configuration.
    pub const fn default_turbo() -> Self {
        Self {
            relax_delta: 1.9,
            gap_lock: 4.5,
            moe_prune_tau: 0.10,
            moe_prune_tau_solo: 0.12,
            moe_min_k: 4,
            moe_edge_first: 2,
            moe_edge_last: 1,
            qsa_top_k: 256,
            fattn_mid_chunks: 1,
            fast_vocab_cap: 24_576,
            loop1_cascade: true,
            loop1_deferred: true,
            npu_verify: true,
            turbo: true,
        }
    }
}

pub use tokenizer::locks::{token_lock_tier, TOKEN_LOCK_HARD, TOKEN_LOCK_NORMAL, TOKEN_LOCK_TIGHT};

/// Per-request inference precision mode. `Strict` is always the default and 100% lossless.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum FastMode {
    #[default]
    Strict,
    NearLossless(FastConfig),
}

impl FastMode {
    /// Construct a `:turbo` mode configuration (`is_fast() == true`, `as_str() == "turbo"`).
    /// Encoded inside `NearLossless` with `cfg.turbo = true` so all existing engines matching
    /// `Strict | NearLossless(cfg)` remain backwards-compatible and receive the turbo knobs.
    #[allow(non_snake_case)]
    pub const fn Turbo(mut cfg: FastConfig) -> Self {
        cfg.turbo = true;
        Self::NearLossless(cfg)
    }

    pub const fn is_fast(&self) -> bool {
        matches!(self, Self::NearLossless(_))
    }

    pub const fn is_turbo(&self) -> bool {
        matches!(self, Self::NearLossless(cfg) if cfg.turbo)
    }

    pub const fn config(&self) -> Option<FastConfig> {
        match self {
            Self::Strict => None,
            Self::NearLossless(cfg) => Some(*cfg),
        }
    }

    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::NearLossless(cfg) if cfg.turbo => "turbo",
            Self::NearLossless(_) => "fast",
        }
    }
}

pub struct PrefixHit {
    pub tokens: usize,
    pub logits: Option<Vec<f32>>,
}

/// Cumulative (proposed, accepted) pairs from mutually exclusive drivers.
/// Take differences per verification so suspended turns never count a peer's work.
#[derive(Default, Clone, Copy)]
pub struct CascadeCheckpoint {
    pub sam: (u64, u64),
    pub dflash2: (u64, u64),
    pub mtp: (u64, u64),
}

impl CascadeCheckpoint {
    pub(crate) fn record(self, next: Self) {
        let delta =
            |a: (u64, u64), b: (u64, u64)| (b.0.saturating_sub(a.0), b.1.saturating_sub(a.1));
        let (p, a) = delta(self.sam, next.sam);
        crate::telemetry::sam(p, a);
        let (p, a) = delta(self.dflash2, next.dflash2);
        crate::telemetry::dflash2(p, a);
        let (p, a) = delta(self.mtp, next.mtp);
        crate::telemetry::mtp(p, a);
    }
}

pub type HardwareProbe = Box<dyn Fn(&mut oxe_control::status::RuntimeTelemetry) + Send + Sync>;

pub trait Engine: Send + 'static {
    /// The probe must only read independently owned counters, never the worker.
    fn hardware_probe(&self) -> Option<HardwareProbe> {
        None
    }

    fn cascade_checkpoint(&self) -> CascadeCheckpoint {
        CascadeCheckpoint::default()
    }

    fn attach_fitq2(
        &mut self,
        _folder: std::sync::Arc<fitq::container_v2::Folder>,
    ) -> std::result::Result<(), String> {
        Err("FITQ2 GGUF overlay unsupported by selected engine".into())
    }
    /// Opaque saved state at one position (recurrent state + position; KV is kept in place).
    type Snapshot: Send + 'static;

    /// Maximum sequence length (KV slots).
    fn n_ctx(&self) -> usize;
    /// Detached strict prefill. Only immutable weights may be shared with the live engine.
    fn future_job(&self, _rows: usize) -> Option<FutureJob> {
        None
    }
    /// An exact stitch must leave the engine untouched on a miss.
    fn stitch_prompt(
        &mut self,
        _cache: &crate::cache::PrefixCache<Self::Snapshot>,
        _prompt: &[u32],
    ) -> Option<(Vec<f32>, usize)> {
        None
    }
    /// Optional backend-native full checkpoints. Only called for cacheable prompts.
    fn restore_prefix(&mut self, _prompt: &[u32], _past: usize) -> Result<Option<PrefixHit>> {
        Ok(None)
    }
    fn checkpoint_chunk(&self, rows: usize) -> usize {
        rows
    }
    fn checkpoint_prefix(&mut self, _final_prompt: bool) {}
    /// Live recurrent rungs borrow the immutable KV prefix of this engine.
    fn hot_enabled(&self) -> bool {
        false
    }
    fn capture_hot(&mut self) -> Result<()> {
        Ok(())
    }
    fn hot_position(&self, _prefix: &[u32]) -> usize {
        0
    }
    fn turn_ladder_enabled(&self) -> bool {
        false
    }
    fn capture_turn(&mut self) -> Result<()> {
        Ok(())
    }
    fn turn_position(&self, prefix: &[u32]) -> usize {
        self.hot_position(prefix)
    }
    fn restore_turn(&mut self, _prefix: &[u32], _ordinary: usize) -> Result<()> {
        Err(EngineError("missing turn checkpoint".into()))
    }
    fn resident_append(&self, _remaining: usize) -> Option<usize> {
        None
    }
    /// Can this prefix be extended with the same arithmetic as a cold prompt?
    /// Some accelerators select different kernels at batch boundaries.
    fn can_extend_prefix(&self, _prompt_len: usize) -> bool {
        true
    }
    /// Maximum prompt rows between cancellation checks.
    fn prefill_limit(&self) -> usize {
        usize::MAX
    }
    /// Request policy, independent of temporary strict prompt-copy probes.
    fn set_distill_mode(&mut self, _mode: FastMode) {}
    /// All stop conditions have been applied and the last burst is final.
    fn finish_decode(&mut self) {}
    /// Emit backend-specific request timing, when available.
    fn report_stats(&self) {}
    fn time_sampling(&self) -> bool {
        false
    }
    fn record_sampling(&mut self, _elapsed: std::time::Duration) {}
    /// Whether prompt snapshots require a separate approximate namespace.
    fn approximate_prompt(&self, _mode: FastMode) -> bool {
        false
    }
    /// Validate mode-specific resources before prefill or streaming any token.
    fn prepare_request_mode(&mut self, _mode: FastMode) -> Result<()> {
        Ok(())
    }
    /// Check remaining memory commitments before mutating the primary slot.
    fn admit_request(&mut self, _prompt: usize, _predict: i64) -> Result<()> {
        Ok(())
    }
    fn n_vocab(&self) -> usize;
    /// Number of tokens currently in the state.
    fn n_past(&self) -> usize;
    /// Drop all state (empty sequence).
    fn reset(&mut self);
    /// Strict cold graphs can coalesce header splits in ordinary prefill.
    fn strict_resident_prompt(&self, _rows: usize) -> bool {
        false
    }
    /// A single reusable boundary for a cacheable cold prompt without
    /// message anchors. Both halves must support resident execution.
    fn resident_checkpoint(&self, _rows: usize) -> Option<usize> {
        None
    }
    /// First submission for an eligible cold segment. A backend may leave
    /// a short remainder for the normal CPU prefill path.
    fn strict_resident_chunk(&self, rows: usize) -> usize {
        rows
    }
    /// Separate, tainted prefill path available only for turbo requests.
    fn resident_prompt(&self, _rows: usize) -> bool {
        false
    }
    /// Append `tokens` (positions `n_past..`) and return the logits after the last one.
    /// `tokens` is never empty.
    fn prefill(&mut self, tokens: &[u32]) -> Result<&[f32]>;
    /// A separate entry point keeps approximate routing out of decode, replay and verification.
    fn supports_prefill_mass(&self) -> bool {
        false
    }
    fn prefill_mass(
        &mut self,
        _tokens: &[u32],
        _quiet: bool,
        _threshold: f32,
        _prompt_len: usize,
    ) -> Result<&[f32]> {
        Err(EngineError("unsupported prefill routing".into()))
    }
    fn prefill_resident(&mut self, _tokens: &[u32]) -> Result<&[f32]> {
        Err(EngineError("resident prefill unavailable".into()))
    }
    /// Append a constrained segment. Only sorted legal IDs are observable.
    /// The caller applies the ordinary vocabulary mask before sampling.
    fn restricted_logits(&mut self, tokens: &[u32], _ids: &[u32]) -> Result<&[f32]> {
        if let [t] = tokens {
            self.decode(*t)
        } else {
            self.prefill(tokens)
        }
    }
    fn constrained_lanes(&self) -> usize {
        0
    }
    /// Leave a provisional tree pending until commit_constrained.
    fn verify_constrained(&mut self, _tree: &mut crate::json_ff::DecisionTree) -> Result<()> {
        Err(EngineError("unsupported constrained tree".into()))
    }
    fn commit_constrained(&mut self, _tree: &crate::json_ff::DecisionTree) -> Result<()> {
        Err(EngineError("unsupported constrained tree".into()))
    }
    /// CPU workers selected for this segment, or zero if unavailable.
    fn prefill_team_width(&self, _tokens: usize, _step: u8) -> usize {
        0
    }
    fn thermal_teams(&self) -> bool {
        false
    }
    fn set_thermal_step(&mut self, _step: u8) {}

    /// [`Engine::prefill`] for a segment whose logits the caller does not read (every prompt
    /// segment but the last token). Engines may skip the output head; the state afterwards is
    /// the same. Default: plain `prefill`.
    fn prefill_quiet(&mut self, tokens: &[u32]) -> Result<()> {
        self.prefill(tokens).map(|_| ())
    }
    /// Hint the next contiguous prompt chunk (`next_tokens`) that will follow `current_tokens`
    /// so engines with offloaded PLE tables can prefetch and pre-pack it across all layers.
    fn hint_next_prefill_chunk(&mut self, _current_tokens: &[u32], _next_tokens: &[u32]) {}
    /// Cancel any pending chunk lookahead and release temporary packed prefill buffers.
    fn clear_prefill_lookahead(&mut self) {}
    /// F4: the request's cancel flag (None = no request running). An engine that can stop inside one prefill call
    /// (Flash) aborts it when the flag rises, rolls its state back to the call's start and returns an error whose
    /// text starts with [`CANCELLED_MARK`]; generate() then reports a cancel with engine and cache in step.
    fn set_cancel(&mut self, _flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>) {}
    /// v0.5.4: active tenant-scoped cross-turn Suffix Automaton handle (`None` for ephemeral
    /// requests or when `WorkspaceSam` is disabled). Default no-op so engines without cross-turn
    /// SAM (`StubEngine`, etc.) need no changes.
    fn set_sam_scope(&mut self, _scope: Option<crate::workspace_sam::WorkspaceSamScope>) {}
    /// v0.5.10: per-request precision mode (`FastMode::Strict` by default). Prompt prefill always
    /// runs under `FastMode::Strict`; decode/verify sets the request's mode and always resets back
    /// to `FastMode::Strict` on completion, cancel, or error.
    fn set_fast_mode(&mut self, _mode: FastMode) {}
    fn clear_cow_pool(&mut self) {}
    fn clear_cow_scope(&mut self, _matches: &dyn Fn(&str) -> bool) {
        self.clear_cow_pool();
    }

    /// Tighten controls before the first greedy step on sensitive inputs.
    fn greedy_controls(
        &self,
        _tok: &tokenizer::Tokenizer,
        _prompt: &[u32],
        requested: FastMode,
    ) -> FastMode {
        requested
    }

    fn strict_chain(
        &mut self,
        _token: u32,
        _ticks: usize,
        _stops: &[u32],
    ) -> Result<Option<VerifiedBlock>> {
        Ok(None)
    }

    /// Request policy stays fixed even when copy verification temporarily
    /// switches to strict or sampling falls back to lazy row verification.
    fn set_greedy_request(&mut self, greedy: bool, mode: FastMode) {
        self.set_strict_greedy(greedy && !mode.is_fast());
    }

    /// Strict-only backends and the strict batch scheduler use this hook.
    fn set_strict_greedy(&mut self, _enabled: bool) {}

    /// Restore request-local decode bounds after a fair scheduling switch.
    fn resume_request(&mut self, _prompt: usize, _predict: i64) {}

    /// Publish a verified suffix token only when the output loop consumes its row.
    fn consume_spec_token(&mut self, _token: u32) {}
    /// Limit automatic proposals to workloads measured on the current backend.
    fn auto_horizon_eligible(&self, _short_edit: bool) -> bool {
        false
    }
    /// Wide routers can change the opening KV before a copy is detectable.
    fn probe_prompt_copy(&self) -> bool {
        false
    }
    /// Scope automatic proposals to one greedy decode slice.
    /// Explicit horizon settings bypass this hook.
    fn set_auto_horizon(&mut self, _enabled: bool) {}
    /// Select request-specific experts without changing strict prompt or
    /// copy controls. True means these KV rows require fast taint.
    fn prepare_fast_experts(&mut self, _mode: FastMode) -> Result<bool> {
        Ok(false)
    }
    /// Resolve optional decode weights before entering the infallible mode switch.
    fn prepare_decode(&self, _mode: FastMode) -> Result<()> {
        Ok(())
    }
    /// Request-local hint for proposal selection on a fully cached greedy turn.
    fn set_prompt_replay(&mut self, _replay: bool) {}
    /// Remaining decode and context allowance including the anchor.
    fn set_copy_budget(&mut self, _rows: usize) {}
    /// Copy probes tighten verification without changing the request identity.
    fn select_decode_mode(&mut self, request: FastMode, copy: bool) -> Result<()> {
        self.set_decode_mode(if copy { FastMode::Strict } else { request });
        Ok(())
    }
    /// Generation only. Even an explicitly relaxed prompt stays outside this scope.
    fn set_decode_mode(&mut self, mode: FastMode) {
        self.set_fast_mode(mode);
    }
    /// v0.5.10: token IDs that remain strictly locked (`delta = 0.0`) even under
    /// `FastMode::NearLossless` (EOG/EOS, `<|im_end|>`, `<|endoftext|>`, `<think>`, `</think>`,
    /// `<tool_call>`, `</tool_call>`). Passed once at worker startup.
    fn set_strict_tokens(&mut self, _ids: &[u32]) {}
    /// v0.5.11: 2-bit packed token lock tier table (`ceil(n_vocab / 4)` bytes, <= 64 KiB for
    /// 256K vocab): `0` = HARD_LOCK, `1` = TIGHT, `2` = NORMAL. Passed once at worker startup.
    fn set_token_lock_tiers(&mut self, _tiers: &[u8]) {}
    /// W2 opt-in backend teardown while the worker owns its engine exclusively.
    /// Must complete before the process exits, even when returning an error.
    fn release_accelerators(&mut self) -> Result<()> {
        Ok(())
    }

    /// Called exclusively between requests. Engines that opt in must wake in admit_request.
    fn hibernate(&mut self) -> bool {
        false
    }
    /// Optional idle memory release hook called while the worker owns the engine exclusively
    /// after `--oxe-idle-release-secs` of inactivity. Engines with reloadable anonymous caches
    /// may drop physical pages (`MADV_DONTNEED`) without losing KV state.
    fn on_idle(&mut self) {}
    /// Append one token and return the logits after it (the decode hot path).
    fn decode(&mut self, token: u32) -> Result<&[f32]> {
        self.prefill(&[token])
    }
    /// Engines with owned output buffers can replace the caller's last row
    /// directly. False leaves the token unconsumed for standard decode.
    fn decode_reusing(&mut self, _token: u32, _row: &mut Vec<f32>) -> Result<bool> {
        Ok(false)
    }
    fn recycle_logits(&mut self, _row: Vec<f32>) {}
    /// Save the state at the current position.
    fn snapshot(&mut self) -> Result<Self::Snapshot>;
    /// Optionally replace the recurrent allocation, retaining driver metadata.
    /// Return the raw and compressed payload lengths on success.
    fn compress_snapshot(&self, _snap: &mut Self::Snapshot) -> Option<(usize, usize)> {
        None
    }
    /// Go back to a saved position; `n_past` becomes the snapshot's position.
    fn restore(&mut self, snap: &Self::Snapshot) -> Result<()>;
    /// As [`Engine::snapshot`], reusing an evicted snapshot's buffers when the engine can.
    fn snapshot_reuse(&mut self, old: Self::Snapshot) -> Result<Self::Snapshot> {
        drop(old);
        self.snapshot()
    }
    fn elastic_growth(&self, rows: usize) -> usize {
        rows.saturating_mul(self.kv_row_bytes())
    }
    fn elastic_peer_bytes(&self) -> usize {
        self.n_ctx().saturating_mul(self.kv_row_bytes())
    }
    fn elastic_active(&self) -> usize {
        self.state_size_hint()
    }
    fn elastic_slabs(&mut self, _allowance: Option<usize>) -> usize {
        0
    }
    /// Bytes [`Engine::save_state`] will write (capacity hint; 0 = unknown).
    fn state_size_hint(&self) -> usize {
        0
    }
    /// Known checkpoint payload before allocation. Optional draft state can
    /// increase this estimate, so the cache also checks actual bytes.
    fn snapshot_size_hint(&self) -> usize {
        0
    }
    /// Memory held by a snapshot (parked-session budget).
    fn snapshot_bytes(_snap: &Self::Snapshot) -> usize {
        0
    }

    // ---- M3.1 speculative decoding hooks (MTP). Engines without speculation keep the
    // defaults and the server decodes one token at a time.

    /// Greedy speculation: append `token` and, when the engine can prove what greedy
    /// sampling picks next, more tokens. Returns `None` if unsupported, else
    /// `(extra, rows)`: `extra` are the additional tokens appended after `token` (each
    /// equal to the argmax of the row before it) and `rows[i]` the logits after the i-th
    /// appended token (`rows.len() == extra.len() + 1`).
    #[expect(clippy::type_complexity)]
    fn decode_spec(&mut self, _token: u32) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>> {
        Ok(None)
    }
    /// Score-bearing counterparts to the argmax hooks for exactness receipts.
    fn decode_top1(&mut self, token: u32) -> Result<Top1> {
        self.decode(token).map(Top1::from_row)
    }

    fn decode_spec_top1(&mut self, token: u32) -> Result<Option<(Vec<u32>, Vec<Top1>)>> {
        Ok(self
            .decode_spec(token)?
            .map(|(extra, rows)| (extra, rows.iter().map(|r| Top1::from_row(r)).collect())))
    }

    /// Walk a verified tree with the request sampler. Each reached row supplies its
    /// original lane, logits and deterministic proposal. Return chosen tokens (including
    /// the bonus) and corresponding rows in path order. Only the anchor and outputs
    /// before the bonus enter KV. With retain_logits=false each row is an
    /// empty Vec, avoiding vocabulary copies. None consumes neither a token nor a draw.
    #[expect(clippy::type_complexity)]
    fn decode_sampled_tree(
        &mut self,
        _token: u32,
        _retain_logits: bool,
        _choose: &mut dyn FnMut(usize, &[f32], Option<u32>) -> u32,
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>> {
        Ok(None)
    }

    /// Engines with stochastic drafts need the request RNG before verification.
    #[expect(clippy::type_complexity)]
    fn sample_verified_tree(
        &mut self,
        token: u32,
        retain: bool,
        sampler: &mut crate::sampling::Sampler,
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>> {
        self.decode_sampled_tree(token, retain, &mut |_, row, draft| {
            sampler.tree_draw(row, draft)
        })
    }

    /// Exact Leviathan speculation for `temperature > 0`: append `token` and `k` drafted tokens
    /// `extra`, returning `(extra, rows, draft_probs)` where `rows.len() == extra.len() + 1` are
    /// target logit rows and `draft_probs[i]` is the normalized draft probability distribution
    /// `q_i` (`len == n_vocab`) from which `extra[i]` was drawn. Returns `None` if the engine
    /// does not expose draft distributions (caller falls back to `decode_spec`).
    #[expect(clippy::type_complexity)]
    fn decode_spec_probs(
        &mut self,
        _token: u32,
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>, Vec<Vec<f32>>)>> {
        Ok(None)
    }
    /// Optionally consume a single token and sample its successor without
    /// exporting a dense row. None leaves the engine and sampler untouched.
    fn decode_sample_compact(
        &mut self,
        _token: u32,
        _sampler: &mut crate::sampling::Sampler,
    ) -> Result<Option<u32>> {
        Ok(None)
    }
    /// [`Engine::decode`] for greedy requests that do not need the row: returns the argmax
    /// of the logits after `token` with the tie-break of [`crate::sampling::argmax`] (lowest
    /// id among equal maxima; NaN never wins). Engines whose forward already computes it
    /// override this to skip the row copy and the second scan.
    fn decode_argmax(&mut self, token: u32) -> Result<u32> {
        Ok(crate::sampling::argmax(self.decode(token)?))
    }
    /// Temporarily lend the request controller to a sequential draft head.
    fn swap_draft_round(&mut self, _round: &mut Option<Box<crate::series::Round>>) {}
    /// [`Engine::decode_spec`] for the same requests: `(extra, argmax of each row)`.
    fn decode_spec_argmax(&mut self, token: u32) -> Result<Option<(Vec<u32>, Vec<u32>)>> {
        Ok(self
            .decode_spec(token)?
            .map(|(e, rows)| (e, rows.iter().map(|r| crate::sampling::argmax(r)).collect())))
    }
    /// Can a final strict greedy winner use plain decode without changing
    /// the engine's resumable state? Stateful draft drivers opt in individually.
    fn plain_final_argmax(&self) -> bool {
        false
    }
    /// A strict linear draft. The first token is already chosen by the target.
    fn triple_capable(&self) -> bool {
        false
    }
    fn decode_triple(
        &mut self,
        block: &[u32; 16],
        retain: bool,
    ) -> Result<Option<crate::engine::VerifiedBlock>> {
        self.decode_linear(block, retain)
    }
    fn linear_capable(&self) -> bool {
        self.triple_capable()
    }
    /// An engine with a strong live copy can take priority over a tool
    /// template. Called only when the template has an actual proposal.
    fn prefer_live_sam(&mut self, _anchor: u32, _cap: usize) -> bool {
        false
    }
    /// Maximum external proposals, excluding the target-selected anchor.
    fn linear_draft_limit(&self) -> usize {
        15
    }
    /// As for decode_triple, with a variable number of proposed tokens.
    fn decode_linear(
        &mut self,
        _block: &[u32],
        _retain: bool,
    ) -> Result<Option<crate::engine::VerifiedBlock>> {
        Ok(None)
    }
    /// Keep only the first `keep` (>= 1) tokens the last `decode_spec` appended (the
    /// server stopped early). Valid until the next engine call.
    fn spec_rewind(&mut self, _keep: usize) -> Result<()> {
        Ok(())
    }
    /// The deepest speculation the engine was built for (0 = none). Default: no limit known
    /// (engines that only implement `decode_spec` decide themselves).
    fn spec_max_depth(&self) -> usize {
        usize::MAX
    }
    /// Allow opt-in cost-based depth on supported relaxed requests.
    fn relaxed_ev_depth(&self) -> bool {
        false
    }
    /// Optional draft cap near the output limit. The anchor is already emitted.
    fn spec_budget(&self, _predict: i64, _decoded: usize) -> usize {
        usize::MAX
    }
    /// Speculation was requested at load but is not available (the reason); the engine runs
    /// without it. None = as requested.
    fn spec_fallback(&self) -> Option<String> {
        None
    }
    /// Draft depth for the following `decode_spec` calls (1..=spec_max_depth). Depth 0 is the
    /// caller's business: it simply does not call `decode_spec` (the MTP state stays in sync
    /// through `decode`).
    fn spec_set_depth(&mut self, _depth: usize) {}
    /// Incremental verification milliseconds above one target token.
    fn spec_marginal_ms(&self, depth: usize) -> f64 {
        let _ = depth;
        0.
    }
    /// Cumulative seconds in draft and target verification.
    fn spec_times(&self) -> (f64, f64) {
        (0., 0.)
    }
    /// Smallest useful adaptive proposal width, still subject to request and engine limits.
    fn adaptive_min_width(&self) -> usize {
        1
    }
    fn adaptive_limit(&mut self, _limit: usize) {}
    /// Copy rounds for a neural proposer, or None for other engines.
    fn neural_copy_rounds(&self) -> Option<u64> {
        None
    }
    /// Cumulative (drafted, accepted) draft tokens (llama-server `draft_n` counters).
    fn spec_counters(&self) -> (u64, u64) {
        (0, 0)
    }

    // ---- persistent prefix store (crate::prefix_store). Engines without it keep the defaults.

    /// Layout identity of [`Engine::save_state`]'s bytes (None: no persistent state). Two
    /// engines with equal ids read each other's states.
    fn state_id(&self) -> Option<String> {
        None
    }
    /// Write the whole sequence state at the current position (KV, recurrent, MTP).
    fn save_state(&mut self, _w: &mut dyn std::io::Write) -> Result<()> {
        Err(EngineError("engine has no persistent state".into()))
    }
    /// The bytes of [`Engine::save_state`] as one buffer (the prefix store's anchor save). Engines with
    /// large states override it to build the buffer once (Flash: ~285 MB at 5.5K tokens).
    fn save_state_vec(&mut self) -> Result<Vec<u8>> {
        let mut b = Vec::with_capacity(self.state_size_hint());
        self.save_state(&mut b)?;
        Ok(b)
    }
    /// Read a state written by [`Engine::save_state`] at `n_pos` positions; `n_past`
    /// becomes `n_pos`. On error the caller resets the engine.
    fn load_state(&mut self, _r: &mut dyn std::io::Read, _n_pos: usize) -> Result<()> {
        Err(EngineError("engine has no persistent state".into()))
    }

    // ---- CACHE-PERFECT P2 segmented state (crate::state_store). Engines without it keep the
    // defaults (kv_row_bytes 0) and the state store stays off for them (Flash v1).

    /// Bytes [`Engine::kv_rows_save`] writes per position; 0 = no segmented state.
    fn kv_row_bytes(&self) -> usize {
        0
    }
    /// Write the attention KV rows (every attention layer, the MTP layer included) of positions
    /// [a, b), b <= n_past. Layout is the engine's; the same engine reads it back.
    fn kv_rows_save(&mut self, _a: usize, _b: usize, _w: &mut dyn std::io::Write) -> Result<()> {
        Err(EngineError("engine has no segmented state".into()))
    }
    /// Read rows of [`Engine::kv_rows_save`] into positions [a, b). `n_past` does not change; the
    /// caller loads rows from position 0 up and finishes with [`Engine::snap_load`].
    fn kv_rows_load(&mut self, _a: usize, _b: usize, _r: &mut dyn std::io::Read) -> Result<()> {
        Err(EngineError("engine has no segmented state".into()))
    }
    /// Write the non-KV part of a checkpoint (recurrent + conv state, MTP driver state) taken at
    /// some position p; its KV rows below p are written separately.
    fn snap_save(&mut self, _s: &Self::Snapshot, _w: &mut dyn std::io::Write) -> Result<()> {
        Err(EngineError("engine has no segmented state".into()))
    }
    /// [`Engine::snap_save`] of the LIVE state (as of [`Engine::snapshot`] now) without building
    /// a snapshot copy first (CACHE-PERFECT P2b, M2: the shutdown write's memory floor).
    fn snap_save_live(&mut self, w: &mut dyn std::io::Write) -> Result<()> {
        let s = self.snapshot()?;
        self.snap_save(&s, w)
    }
    /// Read a [`Engine::snap_save`] taken at `n_pos`, after the KV rows below `n_pos` were loaded:
    /// the engine is then exactly at that checkpoint and `n_past == n_pos`.
    fn snap_load(&mut self, _r: &mut dyn std::io::Read, _n_pos: usize) -> Result<()> {
        Err(EngineError("engine has no segmented state".into()))
    }
    /// Numerics-relevant settings beyond the state layout (attention path, tiling, fused kernels):
    /// part of the state-store identity (Codex P0 review: the EFFECTIVE arithmetic mode).
    fn arith_id(&self) -> String {
        String::new()
    }

    // ---- warm-up hint (`--flash-hotset`): engine caches worth refilling at process start.

    /// A small description of what the engine holds in its caches (Flash: the expert cache's
    /// (layer, expert) list). None: nothing to save.
    fn warm_hint(&mut self) -> Option<Vec<u8>> {
        None
    }
    /// Start refilling the caches from a hint of [`Engine::warm_hint`] (best effort, does not
    /// wait). Never changes the sequence state or any result. Returns a line for the log.
    fn apply_warm_hint(&mut self, _hint: &[u8]) -> Result<String> {
        Ok(String::new())
    }
}

/// A deterministic fake model over the real vocabulary, for server tests and dry runs.
///
/// It "generates" scripted token sequences: each request pops the next script (or repeats
/// the default one); after the script it emits `eos`. Logits are a one-hot-like vector
/// (`10.0` on the scripted token, `0.0` elsewhere, a second-best at `5.0` so n_probs
/// has something to show). It records every call so tests can check the prefix cache.
pub struct StubEngine {
    #[cfg(test)]
    pub pressure_fallback: bool,
    #[cfg(test)]
    pub isolate_turbo_prompt: bool,
    #[cfg(test)]
    pub resident_calls: Option<usize>,
    #[cfg(test)]
    pub resumed: Option<(usize, i64)>,
    pub n_ctx: usize,
    pub n_vocab: usize,
    pub eos: u32,
    /// tokens in the "KV"
    pub tokens: Vec<u32>,
    pub scripts: std::collections::VecDeque<Vec<u32>>,
    pub default_script: Vec<u32>,
    cur_script: Vec<u32>,
    script_pos: usize,
    /// next prefill starts a new response (pops the next script)
    fresh: bool,
    logits: Vec<f32>,
    /// log of (kind, n_past before, n_tokens) for tests: kind = "prefill"|"decode"|"restore"|"reset"|"snapshot"
    pub calls: Vec<(&'static str, usize, usize)>,
    /// tokens processed in total by prefill/decode
    pub n_evaluated: usize,
    /// LONG-APPEND tests: wall time per prefilled token (a fake slow engine; zero by default)
    pub prefill_sleep_per_token: std::time::Duration,
    /// state-store tests: wall time of every `snap_save` (a fake slow disk; zero by default)
    pub save_sleep: std::time::Duration,
    /// fair-slicing tests: wall time per decoded token (zero by default)
    pub decode_sleep: std::time::Duration,
    /// fair-slicing tests: the script of a sequence whose first token is the key (a function of the
    /// state, so it survives a save/load between other sequences, unlike the popped `scripts`);
    /// empty = the popped scripts as before
    pub scripts_by_first: Vec<(u32, Vec<u32>)>,
    /// number of `save_state` calls (tests: a state copy that was made at all)
    pub saves: usize,
    /// v0.5.10 tests: current fast mode and recorded mode per call
    pub fast_mode: FastMode,
    pub fast_mode_log: Vec<FastMode>,
    #[cfg(test)]
    pub greedy: bool,
    #[cfg(test)]
    pub distill: FastMode,
    #[cfg(test)]
    pub fail_select: bool,
    #[cfg(test)]
    pub cow_entries: usize,
    #[cfg(test)]
    pub fast_experts: bool,
    pub prefill_fast_modes: Vec<FastMode>,
    #[cfg(test)]
    pub mass_chunks: Vec<(usize, usize, bool)>,
    pub decode_fast_modes: Vec<FastMode>,
    pub strict_tokens: Vec<u32>,
    pub token_lock_tiers: Vec<u8>,
    pub released_accelerators: usize,
}

/// Stub snapshot: the token prefix it was taken at (checked on restore).
pub struct StubSnapshot {
    tokens: Vec<u32>,
    script_pos: usize,
}

impl StubEngine {
    pub fn new(n_ctx: usize, n_vocab: usize, eos: u32, default_script: Vec<u32>) -> StubEngine {
        StubEngine {
            n_ctx,
            n_vocab,
            eos,
            tokens: Vec::new(),
            scripts: Default::default(),
            default_script,
            cur_script: Vec::new(),
            script_pos: 0,
            fresh: true,
            logits: vec![0.0; n_vocab],
            calls: Vec::new(),
            n_evaluated: 0,
            prefill_sleep_per_token: std::time::Duration::ZERO,
            save_sleep: std::time::Duration::ZERO,
            decode_sleep: std::time::Duration::ZERO,
            scripts_by_first: Vec::new(),
            saves: 0,
            fast_mode: FastMode::Strict,
            fast_mode_log: Vec::new(),
            #[cfg(test)]
            greedy: false,
            #[cfg(test)]
            distill: FastMode::Strict,
            #[cfg(test)]
            fail_select: false,
            #[cfg(test)]
            cow_entries: 0,
            #[cfg(test)]
            fast_experts: false,
            prefill_fast_modes: Vec::new(),
            #[cfg(test)]
            mass_chunks: Vec::new(),
            decode_fast_modes: Vec::new(),
            strict_tokens: Vec::new(),
            token_lock_tiers: Vec::new(),
            released_accelerators: 0,
            #[cfg(test)]
            pressure_fallback: false,
            #[cfg(test)]
            isolate_turbo_prompt: false,
            #[cfg(test)]
            resident_calls: None,
            #[cfg(test)]
            resumed: None,
        }
    }

    /// The script `scripts_by_first` names for the sequence in the state, if any.
    fn keyed_script(&self) -> Option<Vec<u32>> {
        let first = *self.tokens.first()?;
        self.scripts_by_first
            .iter()
            .find(|x| x.0 == first)
            .map(|x| x.1.clone())
    }

    /// After a load or restore: the keyed script of the sequence now in the state.
    fn rescript(&mut self) {
        if let Some(s) = self.keyed_script() {
            self.cur_script = s;
        }
    }

    fn set_logits(&mut self, next: u32) {
        for x in self.logits.iter_mut() {
            *x = 0.0;
        }
        self.logits[next as usize] = 10.0;
        let second = if next as usize + 1 < self.n_vocab {
            next + 1
        } else {
            0
        };
        if second != next {
            self.logits[second as usize] = 5.0;
        }
    }

    fn next_scripted(&self) -> u32 {
        self.cur_script
            .get(self.script_pos)
            .copied()
            .unwrap_or(self.eos)
    }
}

impl Engine for StubEngine {
    #[cfg(test)]
    fn supports_prefill_mass(&self) -> bool {
        true
    }
    #[cfg(test)]
    fn prefill_mass(
        &mut self,
        tokens: &[u32],
        quiet: bool,
        threshold: f32,
        prompt_len: usize,
    ) -> Result<&[f32]> {
        assert_eq!(self.fast_mode, FastMode::Strict);
        assert!((0.80..=0.95).contains(&threshold));
        assert!(self.n_past() + tokens.len() <= prompt_len);
        self.mass_chunks.push((self.n_past(), tokens.len(), quiet));
        self.prefill(tokens)
    }
    #[cfg(test)]
    fn approximate_prompt(&self, mode: FastMode) -> bool {
        self.isolate_turbo_prompt && mode.is_turbo()
    }
    #[cfg(test)]
    fn clear_cow_pool(&mut self) {
        self.cow_entries = 0;
    }
    #[cfg(test)]
    fn set_greedy_request(&mut self, greedy: bool, _: FastMode) {
        self.greedy = greedy;
    }
    #[cfg(test)]
    fn set_distill_mode(&mut self, mode: FastMode) {
        self.distill = mode;
    }
    #[cfg(test)]
    fn select_decode_mode(&mut self, request: FastMode, copy: bool) -> Result<()> {
        self.set_decode_mode(if copy { FastMode::Strict } else { request });
        if self.fail_select {
            return Err(EngineError("test selection failure".into()));
        }
        Ok(())
    }
    #[cfg(test)]
    fn resume_request(&mut self, prompt: usize, predict: i64) {
        self.resumed = Some((prompt, predict));
    }
    #[cfg(test)]
    fn resident_prompt(&self, rows: usize) -> bool {
        self.resident_calls.is_some() && rows >= 128 && self.n_past() == 0
    }
    #[cfg(test)]
    fn prefill_resident(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        assert_eq!(self.fast_mode, FastMode::Strict);
        *self.resident_calls.as_mut().unwrap() += 1;
        self.prefill(tokens)
    }
    type Snapshot = StubSnapshot;

    fn n_ctx(&self) -> usize {
        self.n_ctx
    }
    fn n_vocab(&self) -> usize {
        self.n_vocab
    }
    fn n_past(&self) -> usize {
        self.tokens.len()
    }
    fn reset(&mut self) {
        self.calls.push(("reset", self.tokens.len(), 0));
        self.tokens.clear();
        self.fresh = true;
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        if tokens.is_empty() {
            return Err(EngineError("empty prefill".into()));
        }
        if self.tokens.len() + tokens.len() > self.n_ctx {
            return Err(EngineError("context full".into()));
        }
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= self.n_vocab) {
            return Err(EngineError(format!("token {t} out of vocab")));
        }
        self.calls
            .push(("prefill", self.tokens.len(), tokens.len()));
        self.prefill_fast_modes.push(self.fast_mode);
        if !self.prefill_sleep_per_token.is_zero() {
            std::thread::sleep(self.prefill_sleep_per_token * tokens.len() as u32);
        }
        self.n_evaluated += tokens.len();
        self.tokens.extend_from_slice(tokens);
        // a new prompt (first prefill after a reset/restore/decode): start the next script
        if self.fresh {
            self.cur_script = match self.keyed_script() {
                Some(s) => s,
                None => self
                    .scripts
                    .pop_front()
                    .unwrap_or_else(|| self.default_script.clone()),
            };
            self.script_pos = 0;
            self.fresh = false;
        }
        let n = self.next_scripted();
        self.set_logits(n);
        Ok(&self.logits)
    }
    fn decode(&mut self, token: u32) -> Result<&[f32]> {
        if self.tokens.len() + 1 > self.n_ctx {
            return Err(EngineError("context full".into()));
        }
        self.calls.push(("decode", self.tokens.len(), 1));
        self.decode_fast_modes.push(self.fast_mode);
        if !self.decode_sleep.is_zero() {
            std::thread::sleep(self.decode_sleep);
        }
        self.n_evaluated += 1;
        self.tokens.push(token);
        self.fresh = true;
        if self.cur_script.get(self.script_pos) == Some(&token) {
            self.script_pos += 1;
        }
        let n = self.next_scripted();
        self.set_logits(n);
        Ok(&self.logits)
    }
    fn snapshot(&mut self) -> Result<StubSnapshot> {
        self.calls.push(("snapshot", self.tokens.len(), 0));
        Ok(StubSnapshot {
            tokens: self.tokens.clone(),
            script_pos: self.script_pos,
        })
    }
    /// Exactly the bytes `save_state` writes (LONG-CTX disk-park threshold tests).
    fn state_size_hint(&self) -> usize {
        4 * self.tokens.len() + 8
    }
    fn snapshot_bytes(s: &StubSnapshot) -> usize {
        4 * s.tokens.len() + 8
    }
    #[cfg(test)]
    fn future_job(&self, _rows: usize) -> Option<FutureJob> {
        let mut other = StubEngine::new(
            self.n_ctx,
            self.n_vocab,
            self.eos,
            self.default_script.clone(),
        );
        let pos = self.n_past();
        Some(Box::new(move |base, suffix, cancel| {
            if cancel() {
                return None;
            }
            other.load_state(&mut &base[..], pos).ok()?;
            let logits = other.prefill(suffix).ok()?.to_vec();
            Some((other.save_state_vec().ok()?, logits))
        }))
    }
    fn state_id(&self) -> Option<String> {
        #[cfg(test)]
        if self.pressure_fallback {
            return None;
        }
        Some(format!("stub vocab={}", self.n_vocab))
    }
    fn save_state(&mut self, w: &mut dyn std::io::Write) -> Result<()> {
        self.saves += 1;
        let e = |e: std::io::Error| EngineError(e.to_string());
        for &t in &self.tokens {
            w.write_all(&t.to_le_bytes()).map_err(e)?;
        }
        w.write_all(&(self.script_pos as u64).to_le_bytes())
            .map_err(e)
    }
    fn warm_hint(&mut self) -> Option<Vec<u8>> {
        (self.n_evaluated > 0).then(|| (self.n_evaluated as u64).to_le_bytes().to_vec())
    }
    fn apply_warm_hint(&mut self, hint: &[u8]) -> Result<String> {
        self.calls.push(("warm", 0, hint.len()));
        Ok(format!("stub warm hint: {} bytes", hint.len()))
    }
    fn load_state(&mut self, r: &mut dyn std::io::Read, n_pos: usize) -> Result<()> {
        let e = |e: std::io::Error| EngineError(e.to_string());
        let mut b = vec![0u8; n_pos * 4 + 8];
        r.read_exact(&mut b).map_err(e)?;
        self.calls.push(("load", self.tokens.len(), n_pos));
        self.tokens = b[..n_pos * 4]
            .chunks(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        self.script_pos = u64::from_le_bytes(b[n_pos * 4..].try_into().unwrap()) as usize;
        self.fresh = true;
        self.rescript();
        Ok(())
    }
    /// "KV rows" of the stub = the token ids at those positions.
    fn kv_row_bytes(&self) -> usize {
        4
    }
    fn kv_rows_save(&mut self, a: usize, b: usize, w: &mut dyn std::io::Write) -> Result<()> {
        if a > b || b > self.tokens.len() {
            return Err(EngineError("stub: rows beyond n_past".into()));
        }
        for &t in &self.tokens[a..b] {
            w.write_all(&t.to_le_bytes())
                .map_err(|e| EngineError(e.to_string()))?;
        }
        Ok(())
    }
    fn kv_rows_load(&mut self, a: usize, b: usize, r: &mut dyn std::io::Read) -> Result<()> {
        if a > b || b > self.n_ctx {
            return Err(EngineError("stub: rows beyond n_ctx".into()));
        }
        let mut buf = vec![0u8; (b - a) * 4];
        r.read_exact(&mut buf)
            .map_err(|e| EngineError(e.to_string()))?;
        self.tokens.truncate(a);
        self.tokens.extend(
            buf.chunks(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap())),
        );
        self.calls.push(("rows", a, b - a));
        Ok(())
    }
    fn snap_save(&mut self, s: &StubSnapshot, w: &mut dyn std::io::Write) -> Result<()> {
        let e = |e: std::io::Error| EngineError(e.to_string());
        if !self.save_sleep.is_zero() {
            std::thread::sleep(self.save_sleep);
        }
        w.write_all(&(s.tokens.len() as u64).to_le_bytes())
            .map_err(e)?;
        w.write_all(&(s.script_pos as u64).to_le_bytes()).map_err(e)
    }
    fn snap_load(&mut self, r: &mut dyn std::io::Read, n_pos: usize) -> Result<()> {
        let e = |e: std::io::Error| EngineError(e.to_string());
        let mut u = [0u8; 16];
        r.read_exact(&mut u).map_err(e)?;
        let pos = u64::from_le_bytes(u[..8].try_into().unwrap()) as usize;
        if pos != n_pos || self.tokens.len() < n_pos {
            return Err(EngineError(
                "stub: snapshot position does not match its rows".into(),
            ));
        }
        self.tokens.truncate(n_pos);
        self.script_pos = u64::from_le_bytes(u[8..].try_into().unwrap()) as usize;
        self.fresh = true;
        self.rescript();
        self.calls.push(("snap", n_pos, 0));
        Ok(())
    }
    fn restore(&mut self, s: &StubSnapshot) -> Result<()> {
        // the KV for positions < pos must be what the snapshot saw
        if self.tokens.len() < s.tokens.len() || self.tokens[..s.tokens.len()] != s.tokens[..] {
            return Err(EngineError(
                "stub: restore of a snapshot whose KV prefix was overwritten".into(),
            ));
        }
        self.calls
            .push(("restore", self.tokens.len(), s.tokens.len()));
        self.tokens.truncate(s.tokens.len());
        self.script_pos = s.script_pos;
        self.fresh = true;
        self.rescript();
        Ok(())
    }
    #[cfg(test)]
    fn prepare_fast_experts(&mut self, mode: FastMode) -> Result<bool> {
        Ok(self.fast_experts && mode.is_fast() && !mode.is_turbo())
    }
    fn set_fast_mode(&mut self, mode: FastMode) {
        self.fast_mode = mode;
        self.fast_mode_log.push(mode);
    }
    fn set_strict_tokens(&mut self, ids: &[u32]) {
        self.strict_tokens = ids.to_vec();
    }
    fn set_token_lock_tiers(&mut self, tiers: &[u8]) {
        self.token_lock_tiers = tiers.to_vec();
    }
    #[cfg(test)]
    fn hibernate(&mut self) -> bool {
        self.release_accelerators().is_ok()
    }
    fn release_accelerators(&mut self) -> Result<()> {
        self.released_accelerators += 1;
        Ok(())
    }
}
