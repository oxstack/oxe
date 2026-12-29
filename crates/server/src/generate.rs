//! The generation loop (llama-server `update_slots` + `process_token` for one slot):
//! prefix-cache restore, prompt prefill, sampling, EOG / stop-string / length stops,
//! UTF-8 hold-back, n_probs, timings.

use crate::cache::{PrefixCache, TaintReuse};
use crate::engine::{token_lock_tier, Engine, EngineError, FastMode};
use crate::sampling::{token_prob, top_probs, Sampler, SamplingParams};
use crate::telemetry::Turn;
use std::time::Instant;
use tokenizer::{StreamDecoder, Token, Tokenizer};

/// Shared by all choices and replays of a single API request.
#[derive(Debug)]
pub struct RequestTiming {
    pub(crate) started: Instant,
    pub(crate) first_token: std::sync::Once,
    pub(crate) first_tool: std::sync::Once,
}

impl RequestTiming {
    pub(crate) fn note_tool_call(&self) {
        self.first_tool
            .call_once(|| crate::telemetry::first_tool_call(self.started));
    }

    pub(crate) fn start() -> Self {
        Self {
            started: Instant::now(),
            first_token: std::sync::Once::new(),
            first_tool: std::sync::Once::new(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct GenParams {
    #[doc(hidden)]
    pub request_timing: Option<std::sync::Arc<RequestTiming>>,
    pub tool_templates: Option<std::sync::Arc<Vec<String>>>,
    pub tool_escape_sam: bool,
    #[doc(hidden)]
    pub future_prefix: Option<std::sync::Arc<crate::service::FuturePrefix>>,
    /// Request a committed-token digest, optionally with an isolated plain replay.
    pub exactness: bool,
    pub verify: bool,
    pub token_heal: bool,
    pub priority: crate::fair::PriorityClass,
    /// -1 = until EOG or context full
    pub n_predict: i64,
    /// Optional generated thinking-text token cap; closing marker counts against total output.
    pub thinking_budget: Option<usize>,
    /// Resolved from the chat template/tokenizer, never supplied as token ids by the caller.
    pub thinking_markers: Option<crate::thinking_budget::Markers>,
    /// Optional generation-time forcing for Mistral/Nano `tool_choice` (`required` or named).
    pub forced_tool: Option<crate::forced_tool::Spec>,
    pub sampling: SamplingParams,
    pub stop: Vec<String>,
    pub n_probs: usize,
    pub cache_prompt: bool,
    /// render special (control) tokens in the text
    pub special: bool,
    /// Chat delimiters that the response parser needs even when the GGUF marks them CONTROL.
    pub preserved_tokens: Vec<Token>,
    pub ignore_eos: bool,
    /// chat requests: token position of the first user message (the system prompt + tools
    /// end there): anchor checkpoint / prefix-store entry below it
    pub first_user: Option<usize>,
    /// per-request speculation depth (`"speculative": false` = 0, `"spec_draft_n_max": n`);
    /// None = the server's MTP tune table for this context, else the engine's depth
    pub spec_depth: Option<usize>,
    /// chat requests whose last message is a user message: query checkpoint before the
    /// generation prompt (see `cache.rs`)
    pub query_start: bool,
    /// chat requests: token position of every message start (turn checkpoints, WP-P1)
    pub msg_starts: Vec<usize>,
    /// Sorted rendered tool result boundaries, mapped through echo splices.
    pub tool_starts: Vec<usize>,
    /// set when the client went away (service: drop guard / closed stream); checked between
    /// prefill chunks and per decoded token
    pub cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// CACHE-PERFECT ECHO report of this request's prompt (`echo.rs`), copied into the ledger line
    pub echo: Option<serde_json::Value>,
    /// the session hint (`X-Oxe-Session`): the state store's prefill-progress manifests (P2b, M1)
    pub session: Option<String>,
    /// v0.1.3 pre-think point: the prompt position just before the generation prompt's `<think>`
    /// (thinking on). A later request whose history drops this turn's reasoning (no think block in
    /// the re-render) diverges exactly there; a RAM checkpoint (class pre-think) is taken at it.
    pub pre_think: Option<usize>,
    /// v0.2.0 H5 `X-Oxe-Turn-Kind`: a free label copied to the ledger only; it never places a
    /// checkpoint or selects any arithmetic
    pub turn_kind: Option<String>,
    /// chat requests: token position of every user-message start (turn points in the last 16K,
    /// the compaction cut = the last one of a compaction request)
    pub user_starts: Vec<usize>,
    /// LAN share (`X-Oxe-State-Policy: ephemeral`, set by the controller for a request from another
    /// device): RAM-only, request-scoped state. No prefix reuse of any kind (live, parked, checkpoint
    /// or disk: no prefix-timing oracle on this machine's conversations), no state-store, session or
    /// prefix-store read or write, no warm-hint write; the local live session is held aside and the
    /// request's own state is dropped when it ends (the held session is then live again).
    pub ephemeral: bool,
    /// LONG-APPEND (v0.1.3 #7): prefill progress of this request, read by the stream's SSE
    /// keepalive (`service::spawn_keepalive`); None = nobody reads it
    pub progress: Option<std::sync::Arc<Progress>>,
    /// v0.2.0 H4 (`X-Oxe-Snapshot: keep`): the client asked for a snapshot point. The reply then
    /// reports `timings.snap_pos` (null when none could be kept).
    pub snap_keep: bool,
    /// H4: the exact prompt position of that point (the end of the last message, see
    /// `service::snapshot_point`); None = the server could not locate it (no snapshot).
    pub snap_at: Option<usize>,
    /// the request number `State::preempt_idle` gave this request (fair slicing decides with it
    /// whether its post-reply jobs run, `fair.rs`); None = not known (the number current when the
    /// generation starts is used)
    pub req_no: Option<u64>,
    /// request-path timings measured by the driver (reported in `timings`, the ledger):
    /// `queue_ms` when the generation first holds the worker, `render_ms` / `tokenize_ms` of the
    /// route before it (see [`Timings`])
    pub queue_ms: f64,
    pub render_ms: f64,
    pub tokenize_ms: f64,
    /// v0.5.4: scoped cross-turn Suffix Automaton handle (`None` for ephemeral requests or when off).
    pub sam_scope: Option<crate::workspace_sam::WorkspaceSamScope>,
    /// v0.5.10: per-request precision mode (`FastMode::Strict` by default).
    pub fast_mode: FastMode,
    /// v0.5.19: optional compiled JSON Schema for exact constrained decoding.
    pub json_schema: Option<std::sync::Arc<crate::json_ff::JsonSchema>>,
    /// v0.5.19: enable deterministic JSON Schema fast-forward batching (`OXE_JSON_FF`, default true).
    pub json_ff: bool,
}

/// LONG-APPEND (v0.1.3 #7): how far a request's prompt is in the engine state. `total` is 0 until
/// the worker takes the request; `done` moves after the cache restore and every prefill chunk
/// (CANCEL_UBATCHES ubatches); `decoding` is set by the stream at its first decoded token.
#[derive(Debug, Default)]
pub struct Progress {
    pub done: std::sync::atomic::AtomicUsize,
    pub total: std::sync::atomic::AtomicUsize,
    pub decoding: std::sync::atomic::AtomicBool,
    /// fair slicing (`fair.rs`): the request runs under the turn queue (its stream keepalive then
    /// stays on after the first token) and is suspended right now (the keepalive sends `: queued`)
    pub fair: std::sync::atomic::AtomicBool,
    pub suspended: std::sync::atomic::AtomicBool,
}

impl GenParams {
    pub(crate) fn check_exactness(&self, prompt_len: usize) -> Result<(), &'static str> {
        if self.token_heal
            && (self.json_schema.is_some()
                || self.forced_tool.is_some()
                || self.thinking_budget.is_some())
        {
            return Err("token_heal conflicts with json_schema, forced tools or thinking_budget");
        }
        if !(self.exactness || self.verify) {
            return Ok(());
        }
        if self.fast_mode.is_fast()
            || self.sampling.temperature != 0.0
            || self.sampling.adjusts_logits()
            || self.json_schema.is_some()
            || self.thinking_budget.is_some()
            || self.forced_tool.is_some()
        {
            return Err("exactness requires strict temperature 0 without penalties, bias, schema or thinking budget");
        }
        if self.verify && (prompt_len > 4096 || !(0..=256).contains(&self.n_predict)) {
            return Err(
                "verify requires at most 4096 prompt tokens and an output limit of 0..=256",
            );
        }
        Ok(())
    }

    pub(crate) fn hot_boundary(&self, pos: usize) -> bool {
        self.user_starts.contains(&pos)
            || self.first_user == Some(pos)
            || (self.user_starts.is_empty()
                && (self.msg_starts.contains(&pos) || self.tool_starts.contains(&pos)))
    }

    pub fn cancelled(&self) -> bool {
        self.cancel
            .as_ref()
            .is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// Dense prefill quantizes complete four-row groups differently from
    /// its GEMV tail. A branch inside a prompt must restart on the cold
    /// group grid, relative to the most recent split and ubatch.
    fn prefill_rewind(
        &self,
        limit: usize,
        n: usize,
        ubatch: usize,
        messages: bool,
        pre_think: bool,
    ) -> usize {
        let base = self
            .msg_starts
            .iter()
            .copied()
            .chain(self.first_user)
            .filter(|_| messages)
            .chain(self.pre_think.filter(|_| pre_think))
            .filter(|&x| x <= limit && x < n - 1)
            .max()
            .unwrap_or(0);
        let in_ubatch = (limit - base) % ubatch;
        limit - in_ubatch % 4
    }

    fn note_progress(&self, done: usize, total: Option<usize>) {
        if let Some(pr) = &self.progress {
            if let Some(t) = total {
                pr.total.store(t, std::sync::atomic::Ordering::Relaxed);
            }
            pr.done.store(done, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Default middle-token keep percentage for opt-in `:turbo` Skip-Token MoE (`L4..L-3`,
/// `prompt >= 4K`, `chunk >= 512`) when enabled via `OXE_TURBO_SKIP_MOE=on`.
/// Tuned to `60%` after live 3-depth NIAH verification on both Qwen4-35B-A3B and MiniCPM5-15B-A2.5B.
pub const TURBO_SKIP_MOE_DEFAULT_KEEP_PCT: usize = 60;
pub const TURBO_SKIP_MOE_MIN_PROMPT: usize = 4096;
pub const TURBO_SKIP_MOE_MIN_CHUNK: usize = 512;

/// Numeric thresholds opt in. Auto remains disabled until device qualification.
pub fn parse_turbo_pyramid_mass(v: &str) -> Result<Option<f32>, String> {
    let v = v.trim();
    if v.is_empty() || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    match v.parse::<f32>() {
        Ok(t) if (0.80..=0.95).contains(&t) => Ok(Some(t)),
        _ => Err("expected off|auto|0.80..=0.95".into()),
    }
}

/// Parse `OXE_TURBO_SKIP_MOE` (`off|auto|on|<keep_pct>`):
/// - unset / `""` / `"off"` / `"auto"` / `"0"` / `"false"` / `"no"` / `"100"` -> `Ok(None)`
///   (default keeps prompt prefill 100% `FastMode::Strict` across `:strict`, `:fast`, and `:turbo`)
/// - `"on"` / `"true"` / `"yes"` -> `Ok(Some(TURBO_SKIP_MOE_DEFAULT_KEEP_PCT))`
/// - `"1"`..=`"99"` -> `Ok(Some(pct))`
/// - anything else -> `Err(reason)`
pub fn parse_turbo_skip_moe(v: &str) -> Result<Option<usize>, String> {
    let t = v.trim().to_ascii_lowercase();
    if t.is_empty() || matches!(t.as_str(), "off" | "auto" | "0" | "false" | "no" | "100") {
        return Ok(None);
    }
    if matches!(t.as_str(), "on" | "true" | "yes") {
        return Ok(Some(TURBO_SKIP_MOE_DEFAULT_KEEP_PCT));
    }
    match t.parse::<usize>() {
        Ok(n) if (1..=99).contains(&n) => Ok(Some(n)),
        Ok(n) => Err(format!(
            "keep percentage {n} is outside 1..=99 (or off|auto|on)"
        )),
        Err(_) => Err("expected off|auto|on|1..=99".into()),
    }
}

/// Resolve active opt-in `:turbo` Skip-Token MoE keep percentage from `OXE_TURBO_SKIP_MOE`.
/// Defaults to `None` so prompt prefill always runs under `FastMode::Strict` unless explicitly opted in.
pub fn turbo_skip_moe_keep_pct() -> Option<usize> {
    match std::env::var("OXE_TURBO_SKIP_MOE") {
        Ok(v) => parse_turbo_skip_moe(&v).unwrap_or(None),
        Err(_) => None,
    }
}

#[inline]
fn taint_reuse(mode: FastMode) -> TaintReuse {
    if mode.is_turbo() {
        TaintReuse::Turbo
    } else if mode.is_fast() {
        TaintReuse::Fast
    } else {
        TaintReuse::Strict
    }
}

#[inline]
fn turbo_prefill_fast_mode(prompt_len: usize, keep_pct: usize) -> FastMode {
    FastMode::Turbo(crate::engine::FastConfig {
        relax_delta: 0.0,
        gap_lock: prompt_len as f32,
        moe_prune_tau: 0.0,
        moe_prune_tau_solo: 0.0,
        moe_min_k: keep_pct,
        moe_edge_first: 4,
        moe_edge_last: 3,
        qsa_top_k: 0,
        fattn_mid_chunks: 0,
        fast_vocab_cap: 0,
        loop1_cascade: false,
        loop1_deferred: false,
        npu_verify: false,
        turbo: true,
    })
}

/// Prefill calls are cut every this many ubatches (on the grid, so numerics are unchanged) to
/// check for a cancel: ~3 s at ~180 tok/s; one extra logits row per cut (<0.5 %).
pub const CANCEL_UBATCHES: usize = 2;

/// Ubatches per engine call for a prompt segment with `left` tokens to go: CANCEL_UBATCHES, or,
/// when the by-size prefill group has a second threshold T2 (`--pf-group-t2`, default never) and
/// at least T2 tokens are left, enough for the engine to see a call of T2 tokens (it then runs 4
/// ubatches per pass; the cancel check interval grows with it). Any multiple of the ubatch keeps
/// the numerics: the engine chunks every call by the ubatch from its start.
fn chunk_ubatches(left: usize, u: usize) -> usize {
    let (_, t2) = model::engine::pf_group_thresholds();
    if model::engine::pf_group() == 0 && t2 != 0 && left >= t2 {
        t2.div_ceil(u.max(1)).max(4)
    } else {
        CANCEL_UBATCHES.max(1)
    }
}

#[test]
fn m3_turn_chunk_preserves_message_and_grid_boundaries() {
    let starts = [0, 37, 519, 702];
    assert_eq!(turn_chunk(0, 1024, 4096, &starts), 37);
    assert_eq!(turn_chunk(37, 1024, 4096, &starts), 475);
    assert_eq!(turn_chunk(512, 1024, 4096, &starts), 7);
    assert_eq!(turn_chunk(519, 10, 4096, &starts), 10);
    assert_eq!(turn_chunk(702, 1024, 4095, &starts), 1024);
}

fn turn_chunk(cur: usize, take: usize, n: usize, starts: &[usize]) -> usize {
    let grid = if n >= 4096 {
        take.min(512 - cur % 512)
    } else {
        take
    };
    starts
        .iter()
        .filter_map(|p| p.checked_sub(cur))
        .filter(|&d| d > 0)
        .min()
        .unwrap_or(grid)
        .min(grid)
}

impl Default for GenParams {
    fn default() -> Self {
        GenParams {
            request_timing: None,
            future_prefix: None,
            exactness: false,
            verify: false,
            token_heal: false,
            priority: Default::default(),
            n_predict: -1,
            thinking_budget: None,
            thinking_markers: None,
            forced_tool: None,
            sampling: SamplingParams::default(),
            stop: Vec::new(),
            n_probs: 0,
            cache_prompt: true,
            special: false,
            preserved_tokens: Vec::new(),
            ignore_eos: false,
            first_user: None,
            query_start: false,
            spec_depth: None,
            msg_starts: Vec::new(),
            tool_starts: Vec::new(),
            cancel: None,
            echo: None,
            session: None,
            pre_think: None,
            turn_kind: None,
            user_starts: Vec::new(),
            ephemeral: false,
            progress: None,
            snap_keep: false,
            snap_at: None,
            req_no: None,
            queue_ms: 0.0,
            render_ms: 0.0,
            tokenize_ms: 0.0,
            sam_scope: None,
            fast_mode: FastMode::Strict,
            tool_templates: None,
            tool_escape_sam: crate::tool_sam::escape_enabled(),
            json_schema: None,
            json_ff: crate::json_ff::fast_forward_enabled(),
        }
    }
}

#[cfg(test)]
use tokenizer::locks::classify_token_piece_tier;
pub use tokenizer::locks::{build_token_lock_tiers, collect_strict_tokens};

/// Read the 2-bit token lock tier for `id` from a table produced by [`build_token_lock_tiers`].
pub fn token_lock_tier_of(tiers: &[u8], id: u32) -> u8 {
    token_lock_tier(tiers, id)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopType {
    None,
    Eos,
    Word,
    Limit,
}

impl StopType {
    pub fn as_str(self) -> &'static str {
        match self {
            StopType::Eos => "eos",
            StopType::Word => "word",
            StopType::Limit => "limit",
            StopType::None => "none",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ProbEntry {
    pub id: Token,
    pub piece: Vec<u8>,
    pub prob: f32,
}

#[derive(Clone, Debug)]
pub struct TokenProbs {
    pub id: Token,
    pub piece: Vec<u8>,
    pub prob: f32,
    pub top: Vec<ProbEntry>,
}

/// One streamed step.
#[derive(Debug)]
pub struct Partial {
    pub text: String,
    pub token: Token,
    pub n_decoded: usize,
    /// the probability rows of every token since the previous partial (a token whose text is an
    /// incomplete UTF-8 sequence sends no partial; its row rides on the next one). Empty without
    /// n_probs. Rows of tokens after the last partial are only in `GenResult::probs` (the caller
    /// reconciles at the end: rows sent = the sum of these lengths).
    pub probs: Vec<TokenProbs>,
}

/// Per-request accounting, independent of other workers and decode pauses.
#[derive(Clone, Copy, Debug, Default)]
pub struct PrefillStats {
    pub pause_ns: u64,
    pub chunks: u64,
    pub team_width_sum: u64,
    pub peak_width: usize,
}

impl PrefillStats {
    pub(crate) fn chunk(&mut self, width: usize) {
        if width == 0 {
            return;
        }
        self.chunks += 1;
        self.team_width_sum += width as u64;
        self.peak_width = self.peak_width.max(width);
    }
}

#[derive(Clone, Debug, Default)]
pub struct Timings {
    pub exactness_sha256: Option<String>,
    pub exactness_verified: Option<bool>,
    pub cache_n: usize,
    pub prompt_n: usize,
    pub prompt_ms: f64,
    pub prefill: PrefillStats,
    pub predicted_n: usize,
    pub predicted_ms: f64,
    pub adaptive: crate::adaptive_drafter::Report,
    /// speculative decoding (MTP): draft tokens proposed / accepted in this request
    pub draft_n: u64,
    pub draft_n_accepted: u64,
    /// P2b (design sec. 7): live | ram | disk | cold, and the restore time in ms
    pub resume_src: &'static str,
    pub resume_ms: f64,
    /// the preload's ms, on the request that continued a preloaded state
    pub preload_ms: Option<f64>,
    /// v0.2.0 H4: the hint was given (`timings.snap_pos` is then present, null when no point is kept)
    pub snap_keep: bool,
    /// H4: the position of the snapshot point this request kept: the deepest boundary it processed on
    /// at or before the end of its last message (not before that message's start)
    pub snap_pos: Option<usize>,
    /// H4: why no point was kept (`timings.snap_reason` when `snap_pos` is null)
    pub snap_reason: Option<&'static str>,
    /// fair slicing (`fair.rs`): how often the generation gave the engine to another one, and how
    /// long it waited suspended in total (not in `predicted_ms`); reported only when > 0
    pub fair_yields: u32,
    pub fair_wait_ms: f64,
    /// request-path measurements (ms; outside `prompt_ms` and `predicted_ms`, always reported):
    /// time from entering the driver until the generation first holds the worker (the fair turn
    /// included; later suspensions are `fair_wait_ms`)
    pub queue_ms: f64,
    /// chat: the template render (`prepare_chat`); 0 on the other routes
    pub render_ms: f64,
    /// the prompt's tokenisation (chat: the render's tokens and the echo splice)
    pub tokenize_ms: f64,
    /// the restore phase of `prefill_head`: from its start to the end of the cache / disk restore
    pub restore_ms: f64,
    /// the summed wall time of the checkpoints this request took on the request path, and of the
    /// state-store write of the session it cut back (`park_to_states`)
    pub ckpt_ms: f64,
    /// v0.5.10: precision mode that ran this request (`"strict"` or `"fast"`).
    pub mode: &'static str,
    /// v0.5.19: deterministic JSON Schema fast-forward tokens prefilled without per-token `lm_head`.
    pub json_ff_tokens: usize,
    /// v0.5.19: number of batched deterministic JSON Schema fast-forward prefill jumps.
    pub json_ff_jumps: usize,
}

#[derive(Clone, Debug)]
pub struct GenResult {
    /// full generated text (stop word removed)
    pub text: String,
    pub tokens: Vec<Token>,
    pub stop: StopType,
    pub stopping_word: String,
    pub truncated: bool,
    pub n_prompt: usize,
    pub n_decoded: usize,
    pub timings: Timings,
    pub probs: Vec<TokenProbs>,
    /// generated tokens that are reasoning (`usage.completion_tokens_details.reasoning_tokens`);
    /// set by the chat route, which knows the template's think markers (0 elsewhere)
    pub reasoning_tokens: usize,
}

#[derive(Debug)]
pub enum GenError {
    /// prompt does not fit: (n_prompt, n_ctx)
    ExceedContext(usize, usize),
    Engine(EngineError),
    Cancelled,
}

impl From<EngineError> for GenError {
    fn from(e: EngineError) -> Self {
        GenError::Engine(e)
    }
}

/// Owns the engine and its prefix cache; one generation at a time.
pub struct Worker<E: Engine> {
    pub(crate) elastic_report: crate::memory_governor::Report,
    pub(crate) elastic_mode: &'static str,
    shadow: crate::shadow_strict::Monitor,
    pub(crate) adaptive_mode: &'static str,
    pub engine: E,
    pub cache: PrefixCache<E::Snapshot>,
    /// the engine's prefill ubatch (checkpoint grid; `--ubatch-size`)
    pub ubatch: usize,
    /// persistent prefix store (`--prefix-cache DIR`)
    pub store: Option<crate::prefix_store::PrefixStore>,
    /// turn checkpoints taken per request at most (the newest message starts win)
    pub turn_checkpoints: usize,
    /// on-disk session cache (`--session-cache DIR`): whole conversations, opt-in
    pub sessions: Option<crate::prefix_store::PrefixStore>,
    /// request ledger (`--ledger PATH`): one JSON line of numbers per generation
    pub ledger: Option<std::fs::File>,
    /// MTP auto-tune table (`--mtp-tune FILE`, tools/mtp_tune.py): depth per context bucket
    pub spec_table: Option<SpecTable>,
    /// F82: no speculation at or beyond this context position (`--mtp-max-ctx N`); combined with
    /// the table (the smaller depth wins: 0 here)
    pub mtp_max_ctx: Option<usize>,
    /// MTP acceptance guard (`--mtp-guard`, `mtp_guard.rs`; None = off): each generation starts
    /// from a fresh copy of it. Speed only: the output is identical at any draft depth.
    pub mtp_guard: Option<crate::mtp_guard::MtpGuard>,
    /// guard trips over all generations (tests, the ledger)
    pub mtp_guard_trips: u64,
    /// Allow sampled speculation. Point proposals preserve the serial seed stream.
    /// Stochastic proposals use independent rejection and residual draws.
    pub mtp_sampled: bool,
    /// diagnostic env knobs, read once when the worker is built
    pub diag: DiagKnobs,
    pub(crate) compiler_oracle: bool,
    pub(crate) spec_series: bool,
    /// repetition-loop watchdog (`--repeat-watchdog N`, 0 = off): stop with finish_reason
    /// "length" when the last N generated tokens end in a loop (see [`repeat_loop`])
    pub repeat_watchdog: usize,
    /// Message-boundary prefill schedule (`--prefill-split messages`, the Flash default): the
    /// prefill is split at every message start of the prompt instead of on the ubatch grid
    /// (see [`Worker::plan_messages`]).
    pub msg_split: bool,
    /// warm-up hint file (`--flash-hotset`), see [`WarmFile`]
    pub warm: Option<WarmFile>,
    /// CACHE-PERFECT P2 disk state store (`--state-cache DIR`), see state_store.rs
    pub states: Option<crate::state_store::StateStore>,
    /// blocks of the live state already on disk (chain hash, checksum), valid below `cache.low_water`
    pub live_blocks: Vec<(String, String)>,
    /// first user message of the last request (the anchor: session ids start past it)
    pub last_first_user: Option<usize>,
    /// P2b M1: during a long prefill the blocks and a head snapshot are written every this many
    /// new tokens (design sec. 4: a kill loses at most this much prefill); 0 = off
    pub persist_every: usize,
    /// position of the last prefill-progress write (or the resume point) of the running request
    progress_mark: usize,
    /// the live state changed since the last complete write (a request, an idle prefill)
    state_dirty: bool,
    /// head snapshot key of the last complete write (nothing new to write while it is still the head)
    persisted_head: Option<String>,
    /// P2b preload: a state loaded from the store before any request (`/state-cache/preload`); the
    /// first request whose prompt continues it adopts it (resume_src ram), any other drops it
    pub preloaded: Option<Preloaded>,
    /// where the last request's reused prefix came from and how long the restore took
    pub last_resume: (&'static str, f64),
    /// v0.2.0 H4: the snapshot point the last request chose (a boundary it processes on anyway), or
    /// why none (`snap_reason`)
    snap_chosen: Option<usize>,
    snap_why: Option<&'static str>,
    /// timings (`restore_ms`, `ckpt_ms`) of the request whose prefill ran last: reset by
    /// `prefill_head`, read into its run by `gen_begin`
    req_restore_ms: f64,
    req_ckpt_ms: f64,
    /// tests: when Some, every logits row the sampler reads is appended (the greedy fast path reads
    /// none: set `n_probs` > 0 to trace a request)
    pub trace_logits: Option<Vec<Vec<f32>>>,
    /// preload ms reported once, on the request that used the preloaded state
    last_preload_ms: Option<f64>,
    /// restore throughput in bytes/s of (the segmented store, the legacy whole-state stores) for
    /// [`Worker::plan_restore`]; defaults from the v0.1.2 Qwen 82K gate (78,876 positions in
    /// 1.95 s, 82,716 in 2.66 s at 20,480 B/position)
    pub restore_bps: (f64, f64),
    /// Estimate from substantial local prefills, starting at 500 tokens/s.
    prefill_ms_per_token: f64,
    /// disk restores attempted (tests: one per request)
    pub restores: u64,
    /// the legacy disk stores (prefix store, session cache) while the disk budget is 0: off
    /// means off for every conversation store (Codex P2/P3 review 2); back when it rises again
    pub legacy_off: Option<(
        Option<crate::prefix_store::PrefixStore>,
        Option<crate::prefix_store::PrefixStore>,
    )>,
    /// v0.1.3: user-message starts within this many tokens of the prompt end come first among the
    /// turn checkpoints (`--turn-user-window`, 0 = off: the newest message starts, as before)
    pub user_window: usize,
    /// v0.1.3: before a request cuts the live session back, its unwritten state and RAM checkpoints
    /// go to the state store (`--state-park-write on|off`): a disk-parked session keeps them
    pub park_write: bool,
    /// v0.1.3: the post-reply write copies the head snapshot and the new blocks under the worker lock
    /// and writes them without it (`--state-write-offlock on|off`)
    pub offlock: bool,
    /// Weak so an idle worker cannot keep the service alive.
    pub(crate) persist_owner: PersistOwner<E>,
    pub(crate) park_pending: bool,
    // At most one writing reply and one queued park, in submission order.
    pub(crate) pending_writes:
        std::collections::VecDeque<std::sync::Arc<crate::service::PendingWrite>>,
    /// The serialized post-reply writer owns this exact live head until
    /// it returns to commit the manifest. Never race it with a park write.
    pub(crate) writing_head: Option<(u64, usize)>,
    /// the optional RAM checkpoints of the live state are not all on disk yet
    snaps_pending: bool,
    /// v0.2.0 EG5: the session hint of the request that last advanced the live state (None: it sent
    /// none); a write without a request of its own (shutdown, the park write of a session being
    /// left) records the live state's owner with it
    live_hint: Option<String>,
    /// v0.1.3 store-depth: the legacy whole-state session cache is written (`--session-cache-writes
    /// auto|on|off`; auto = off while the state cache and its park write are on: the segmented store
    /// then holds every state the legacy park / spill / shutdown would write, so the legacy cache is
    /// read-only, its existing entries still restore). Default true (as before) outside main.rs.
    pub legacy_writes: bool,
    /// Opt-in `:turbo` Skip-Token MoE keep percentage (`OXE_TURBO_SKIP_MOE`, default `None` so
    /// prompt prefill remains 100% `FastMode::Strict` unless explicitly opted in).
    pub turbo_skip_moe: Option<usize>,
    pub turbo_pyramid_mass: Option<f32>,
    /// test hook (usize::MAX in production): the optional snapshot writes of one persist stop after
    /// this many files, as when a request arrives between them
    pub opt_write_limit: usize,
    /// Test-only late decision at the mandatory/optional write boundary.
    #[cfg(test)]
    pub test_optional_write_late: bool,
    /// audit v0.1.2 N2: how far past the shutdown deadline a snapshot file already started may run
    /// before it is cut inside the file (5 s: the 2.5 s deadline + 5 s stays inside the
    /// controller's 10 s unload grace); a test hook too
    pub shutdown_file_grace: std::time::Duration,
    /// fair slicing: RAM of the sessions of suspended generations (held outside the parked list);
    /// a generation only yields while this plus its own state fits the park budget
    held_bytes: usize,
    /// Escape hatch (`OXE_STRICT_T1_TAIL=1`, default `false`): when true, stops prefill at
    /// `prompt[..n-1]` and runs a separate `T=1` pass on `prompt[n-1..]`; when false (default),
    /// folds `prompt[start..n]` into ONE batched prefill pass when `n - start >= 2`.
    pub strict_t1_tail: bool,
}
/// Owns the worker borrow through setup and every fallible decode step.
pub(crate) struct DecodeGuard<'a, E: Engine>(pub &'a mut Worker<E>);
impl<E: Engine> Drop for DecodeGuard<'_, E> {
    fn drop(&mut self) {
        self.0.reset_decode();
    }
}
impl<E: Engine> Worker<E> {
    pub(crate) fn reset_decode(&mut self) {
        let engine = &mut self.engine;
        engine.set_prompt_replay(false);
        engine.set_greedy_request(false, FastMode::Strict);
        engine.set_distill_mode(FastMode::Strict);
        engine.set_fast_mode(FastMode::Strict);
    }
    pub(crate) fn select_request_decode(
        &mut self,
        p: &GenParams,
        copy: bool,
    ) -> Result<(), GenError> {
        let engine = &mut self.engine;
        engine.prepare_decode(p.fast_mode)?;
        engine.set_distill_mode(p.fast_mode);
        engine.set_greedy_request(p.sampling.temperature == 0., p.fast_mode);
        engine.select_decode_mode(p.fast_mode, copy)?;
        Ok(())
    }
}

/// The local live session and its write bookkeeping, held across one ephemeral request.
struct HeldLocal<S> {
    mode: FastMode,
    held: Option<crate::cache::Held<S>>,
    live_blocks: Vec<(String, String)>,
    progress_mark: usize,
    state_dirty: bool,
    snaps_pending: bool,
    last_first_user: Option<usize>,
    live_hint: Option<String>,
}

/// A disk restore source (see [`Worker::plan_restore`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RestoreSrc {
    /// the CACHE-PERFECT segmented state store
    State,
    /// the legacy whole-state session cache (`--session-cache`)
    Session,
    /// the legacy prefix store (`--prefix-cache`)
    Prefix,
}

/// A state the preload put into the engine (see [`Worker::preloaded`]).
#[derive(Clone, Debug)]
pub struct Preloaded {
    pub plan: crate::state_store::Plan,
    pub ms: f64,
}

/// `--session-cache-writes auto|on|off` (v0.1.3 store-depth): whether the legacy whole-state
/// session cache is written (park to disk, RAM-park spill, SIGTERM). `auto` (the default) = off
/// while the state cache and its park write (`--state-park-write on`) are on: the segmented store
/// then holds the deepest state of every session at least as deep as the legacy park did (the head
/// after every reply, its RAM points deepest first, the park write when a session is left, the
/// shutdown write). Existing legacy entries are still read. None: not one of the three words.
pub fn legacy_session_writes(mode: &str, state_cache: bool, park_write: bool) -> Option<bool> {
    match mode {
        "auto" => Some(!(state_cache && park_write)),
        "on" | "1" | "true" => Some(true),
        "off" | "0" | "false" => Some(false),
        _ => None,
    }
}

/// How [`Worker::persist`] runs (P2b).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PersistMode {
    /// after a reply, off the request path: blocks, the head, the RAM checkpoints worth keeping,
    /// the manifest, then the budget; a newer request cuts it between files
    Reply,
    /// during a long prefill (M1): new blocks, the head at the prefill position, the manifest
    Progress,
    /// SIGTERM (M2): only what is not on disk yet (new blocks, the head) and the manifest, then the
    /// optional RAM checkpoints a cut post-reply write left (deepest first), file by file until
    /// `deadline`; no eviction pass (start-up runs it)
    Shutdown(Instant),
}

/// What a [`Worker::persist`] call wrote (logged at shutdown).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PersistReport {
    pub blocks: usize,
    pub snaps: usize,
    pub bytes: u64,
    /// the manifest written names a head at this position
    pub head: Option<usize>,
    /// the session (manifest) written
    pub sid: Option<String>,
    /// why it stopped early or wrote nothing
    pub note: Option<String>,
}

impl PersistReport {
    pub fn files(&self) -> usize {
        self.blocks + self.snaps + self.head.is_some() as usize
    }
    pub fn line(&self) -> String {
        let mut s = match self.head {
            Some(p) => format!(
                "{} blocks + head at {p} tokens ({} MiB)",
                self.blocks,
                self.bytes >> 20
            ),
            None => format!("{} blocks, no head ({} MiB)", self.blocks, self.bytes >> 20),
        };
        if self.snaps > 0 {
            s.push_str(&format!(" + {} snapshots", self.snaps));
        }
        if let Some(n) = &self.note {
            s.push_str(&format!("; {n}"));
        }
        s
    }
}

/// MTP auto-tune result: the measured best depth per context bucket (0 = speculation off there,
/// a valid result: on a MoE speculation can lose). JSON: {"buckets":[{"max_ctx":N,"depth":d},..]},
/// written by tools/mtp_tune.py from `oxe bench` arms on this machine.
#[derive(Clone, Debug, Default)]
pub struct SpecTable {
    /// (context positions up to, depth), ascending; contexts beyond the last bucket use the last
    pub buckets: Vec<(usize, usize)>,
}

impl SpecTable {
    pub fn load(path: &std::path::Path) -> Result<SpecTable, String> {
        let j: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?,
        )
        .map_err(|e| format!("{}: {e}", path.display()))?;
        let mut b: Vec<(usize, usize)> = j["buckets"]
            .as_array()
            .ok_or("mtp tune table: no buckets")?
            .iter()
            .map(|x| {
                Some((
                    x["max_ctx"].as_u64()? as usize,
                    x["depth"].as_u64()? as usize,
                ))
            })
            .collect::<Option<_>>()
            .ok_or("mtp tune table: bucket needs max_ctx and depth")?;
        b.sort();
        if b.is_empty() {
            return Err("mtp tune table: empty".into());
        }
        Ok(SpecTable { buckets: b })
    }
    pub fn depth_for(&self, n_past: usize) -> usize {
        self.buckets
            .iter()
            .find(|&&(m, _)| n_past <= m)
            .or(self.buckets.last())
            .map(|b| b.1)
            .unwrap_or(0)
    }
}

/// The engine's warm-up hint ([`Engine::warm_hint`]) on disk: magic `OXEWRM01`, u32 identity
/// length, identity (the model), the hint. Written to `<path>.pending` and renamed; mode 0600.
/// It names cache contents (Flash: expert ids), never prompt or generated text.
pub struct WarmFile {
    pub path: std::path::PathBuf,
    pub identity: String,
    /// seconds between writes after requests (a forced write ignores it)
    pub min_interval_s: u64,
    last: Option<Instant>,
}

const WARM_MAGIC: &[u8; 8] = b"OXEWRM01";

impl WarmFile {
    pub fn new(path: std::path::PathBuf, identity: String) -> WarmFile {
        WarmFile {
            path,
            identity,
            min_interval_s: 60,
            last: None,
        }
    }

    /// The stored hint, if the file belongs to this identity.
    pub fn read(&self) -> Option<Vec<u8>> {
        // a hot list is <= 8 + 4 * 48 * 512 bytes: refuse anything far larger before reading it (FLASH-PREFIX-1 sweep)
        if std::fs::metadata(&self.path).ok()?.len() > 1 << 20 {
            return None;
        }
        let b = std::fs::read(&self.path).ok()?;
        let id = self.identity.as_bytes();
        let head = 12 + id.len();
        if b.len() < head
            || &b[..8] != WARM_MAGIC
            || u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize != id.len()
            || &b[12..head] != id
        {
            return None;
        }
        Some(b[head..].to_vec())
    }

    fn write(&mut self, hint: &[u8], sync_now: bool) -> std::io::Result<()> {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        if let Some(d) = self.path.parent() {
            std::fs::create_dir_all(d)?;
        }
        let mut pending = self.path.clone().into_os_string();
        pending.push(".pending");
        let mut f = std::fs::File::options()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&pending)?;
        f.write_all(WARM_MAGIC)?;
        f.write_all(&(self.identity.len() as u32).to_le_bytes())?;
        f.write_all(self.identity.as_bytes())?;
        f.write_all(hint)?;
        if sync_now {
            f.sync_all()?;
            std::fs::rename(&pending, &self.path)?;
        } else {
            // Rename immediately so the file is visible without stalling `[DONE]` on NVMe fsync;
            // flush data asynchronously in a background thread.
            std::fs::rename(&pending, &self.path)?;
            std::thread::spawn(move || {
                let _ = f.sync_data();
            });
        }
        self.last = Some(Instant::now());
        Ok(())
    }
}

/// The period of a loop at the end of `toks` within the last `window` tokens: some period L
/// (1 <= L <= window/4) whose last 4 repetitions are identical (4L tokens), and at least 16
/// tokens long in total, so short legitimate repeats (`}}}}`, a blank line) do not trigger.
pub fn repeat_loop(toks: &[u32], window: usize) -> Option<usize> {
    let n = toks.len();
    if window < 16 || n < 16 {
        return None;
    }
    for l in 1..=window / 4 {
        let span = (4 * l).max(16);
        if span > window || span > n {
            break;
        }
        let tail = &toks[n - span..];
        if tail
            .iter()
            .enumerate()
            .all(|(i, &t)| i < l || t == tail[i - l])
        {
            return Some(l);
        }
    }
    None
}

/// Spend up to a quarter of the turn slots on expensive-to-replay boundaries.
/// A long tool result or source file followed by short messages would otherwise
/// fall out of the recency window. Never introduce a new prefill split.
fn agent_points(
    starts: &[usize],
    tools: &[usize],
    slots: usize,
    anchor: Option<usize>,
    query: Option<usize>,
) -> Vec<usize> {
    let mut points = Vec::new();
    let limit = (slots / 4).min(2);
    if limit > 0 {
        for (i, pair) in starts.windows(2).enumerate() {
            // A short tool call often sits between the expensive input and
            // the mutable result. Count both spans at a result boundary.
            let before = if tools.binary_search(&pair[1]).is_ok() {
                starts[i.saturating_sub(1)]
            } else {
                pair[0]
            };
            let gap = pair[1] - before;
            if gap >= 512 && Some(pair[1]) != anchor && Some(pair[1]) != query {
                points.push((gap, pair[1]));
                points.sort_unstable_by(|a, b| b.cmp(a));
                points.truncate(limit);
            }
        }
    }
    points.into_iter().map(|(_, pos)| pos).collect()
}

/// Deepest grid position `base + k*step` that is `<= bound` and `> lo`.
fn grid_floor(base: usize, step: usize, lo: usize, bound: usize) -> Option<usize> {
    if bound <= lo || bound < base {
        return None;
    }
    let p = base + (bound - base) / step * step;
    (p > lo).then_some(p)
}

fn find_stop_full(text: &str, from: usize, stops: &[String]) -> Option<(usize, String)> {
    let mut best: Option<(usize, String)> = None;
    for s in stops {
        if s.is_empty() {
            continue;
        }
        if let Some(i) = text[from..].find(s.as_str()) {
            let p = from + i;
            if best.as_ref().map(|b| p < b.0).unwrap_or(true) {
                best = Some((p, s.clone()));
            }
        }
    }
    best
}

/// The disk class of a RAM checkpoint priority; None = not written (pre-think points are RAM only).
fn snap_class(prio: u8) -> Option<&'static str> {
    match prio {
        crate::cache::PRIO_ANCHOR => Some("anchor"),
        crate::cache::PRIO_QUERY => Some("query"),
        // v0.1.4: a user-message start is stored as a turn point (no new disk class)
        crate::cache::PRIO_TURN | crate::cache::PRIO_USER => Some("turn"),
        // v0.2.0 H4: a client snapshot point is kept on disk like a compaction cut (no new class)
        crate::cache::PRIO_CUT | crate::cache::PRIO_SNAP => Some("cut"),
        crate::cache::PRIO_PRETHINK => None,
        _ => Some("tail"),
    }
}

/// Snapshot classes thinning always keeps (with the head): the anchor and the compaction cut.
fn must_keep(class: &str) -> bool {
    class == "anchor" || class == "cut"
}

/// The lineage of a live state of `tokens` (chain `hs`, blocks `live` on disk) in the store (P2b):
/// the manifest it continues (the deepest whose whole content is a prefix of it), the other such
/// ancestors it absorbs, that manifest, and the snapshots of those manifests still consistent with
/// `live` and `tokens` (positions <= n). Without an ancestor a new manifest starts under the
/// lineage's session id or, when a sibling holds that id (a fork, a retry, an edit), under an id of
/// its own: a sibling's head is never replaced.
type Lineage = (
    String,
    Vec<String>,
    Option<crate::state_store::Manifest>,
    Vec<crate::state_store::SnapRef>,
);

fn lineage(
    st: &crate::state_store::StateStore,
    hs: &[String],
    tokens: &[u32],
    live: &[(String, String)],
    first_user: Option<usize>,
) -> Lineage {
    use crate::state_store::{session_id, snap_key, Manifest, SnapRef, BLOCK};
    let n = tokens.len();
    let head_key = snap_key(&st.ident.hash, hs, tokens, n);
    let is_ancestor = |o: &Manifest| {
        o.n_tokens <= n
            && o.blocks.len() <= live.len()
            && live.starts_with(&o.blocks)
            && o.snaps.iter().any(|x| {
                x.pos == o.n_tokens && snap_key(&st.ident.hash, hs, tokens, x.pos) == x.key
            })
    };
    let mut ancestors: Vec<&Manifest> = st.manifests.values().filter(|o| is_ancestor(o)).collect();
    ancestors.sort_by_key(|o| {
        (
            std::cmp::Reverse(o.n_tokens),
            std::cmp::Reverse(o.atime),
            o.sid.clone(),
        )
    });
    let absorbed: Vec<String> = ancestors.iter().skip(1).map(|o| o.sid.clone()).collect();
    let sid = match ancestors.first() {
        Some(p) => p.sid.clone(),
        None => {
            let base = session_id(&st.ident.hash, tokens, first_user.unwrap_or(0));
            if st.manifests.contains_key(&base) {
                crate::prefix_store::sha256_hex(format!("{base}/{head_key}").as_bytes())[..32]
                    .to_string()
            } else {
                base
            }
        }
    };
    let prev = st.manifest(&sid).cloned();
    let consistent = |s: &SnapRef, blocks: &[(String, String)]| {
        let k = s.pos / BLOCK;
        s.pos <= n
            && k <= live.len()
            && blocks.len() >= k
            && blocks[..k] == live[..k]
            && snap_key(&st.ident.hash, hs, tokens, s.pos) == s.key
    };
    let mut kept: Vec<SnapRef> = Vec::new();
    for m in prev
        .iter()
        .chain(absorbed.iter().filter_map(|a| st.manifests.get(a)))
    {
        for s in &m.snaps {
            if consistent(s, &m.blocks) && !kept.iter().any(|c| c.pos == s.pos) {
                kept.push(s.clone());
            }
        }
    }
    (sid, absorbed, prev, kept)
}

/// Only the consumed path contributes to penalties. During the walk, temporarily
/// count each draw so descendants see exactly the same history as serial decode.
/// Both server loops drain the result in order or end the request on early exit.
#[expect(clippy::type_complexity)]
pub(crate) fn sample_tree<E: Engine>(
    engine: &mut E,
    sampler: &mut Sampler,
    anchor: Token,
    retain_logits: bool,
) -> crate::engine::Result<Option<(Vec<Token>, Vec<Vec<f32>>)>> {
    let tree = engine.sample_verified_tree(anchor, retain_logits, sampler)?;
    if let Some((out, rows)) = &tree {
        debug_assert!(!out.is_empty() && out.len() == rows.len());
        sampler.undo_tree_counts(out);
    }
    Ok(tree)
}

/// What the decode loop holds for the next position: the logits row, or (greedy fast path)
/// only its argmax.
enum NextRow {
    Winner(crate::engine::Top1),
    Logits(Vec<f32>),
    Argmax(u32),
    /// Chosen token and optional verified logits for probabilities and tracing.
    Sampled(u32, Vec<f32>),
}

/// Compute the exact target token probability distribution `p_target` matching
/// `crate::sampling::Sampler::sample_row` for `temperature > 0.0` (top_k -> top_p -> min_p -> T).
#[cfg(test)]
pub(crate) fn target_distribution(
    logits: &[f32],
    p: &crate::sampling::SamplingParams,
) -> Vec<(u32, f64)> {
    if logits.is_empty() {
        return Vec::new();
    }
    if p.temperature <= 0.0 {
        return vec![(crate::sampling::argmax(logits), 1.0)];
    }
    let k = if p.top_k <= 0 {
        logits.len()
    } else {
        (p.top_k as usize).min(logits.len())
    };
    let mut cand = top_probs(logits, k);
    if cand.is_empty() {
        return vec![(crate::sampling::argmax(logits), 1.0)];
    }
    let s: f32 = cand.iter().map(|c| c.1).sum();
    if s > 0.0 && s.is_finite() {
        for c in cand.iter_mut() {
            c.1 /= s;
        }
    }
    if p.top_p < 1.0 {
        let mut acc = 0.0f32;
        let mut keep = cand.len();
        for (i, c) in cand.iter().enumerate() {
            acc += c.1;
            if acc >= p.top_p {
                keep = i + 1;
                break;
            }
        }
        cand.truncate(keep.max(1));
    }
    if p.min_p > 0.0 {
        let thr = cand[0].1 * p.min_p;
        cand.retain(|c| c.1 >= thr);
    }
    if cand.is_empty() {
        return vec![(crate::sampling::argmax(logits), 1.0)];
    }
    let lg: Vec<f64> = cand.iter().map(|c| logits[c.0 as usize] as f64).collect();
    let m = lg.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = lg
        .iter()
        .map(|l| ((l - m) / f64::from(p.temperature)).exp())
        .collect();
    let tot: f64 = w.iter().sum();
    if !(tot.is_finite() && tot > 0.0) {
        return vec![(cand[0].0, 1.0)];
    }
    cand.iter()
        .zip(w.iter())
        .map(|(c, &wi)| (c.0, wi / tot))
        .collect()
}

/// Evaluate a speculative batch `(extra, rows, draft_probs)` using exact Leviathan rejection
/// sampling. Returns `(first_row, first_tok, spec_q)` with `spec_q.len() == extra.len()` so
/// `engine.n_past() - spec_q.len()` and `spec_rewind(1 + spec_used)` stay exact on early stop,
/// EOG, cancel, or rejection.
fn leviathan_verify_batch(
    extra: Vec<u32>,
    rows: Vec<Vec<f32>>,
    draft_probs: Vec<Vec<f32>>,
    sampler: &mut Sampler,
) -> (
    Vec<f32>,
    Option<u32>,
    std::collections::VecDeque<(u32, NextRow)>,
) {
    let k = extra.len();
    if k == 0 || rows.len() != k + 1 || draft_probs.len() != k {
        let mut row_iter = rows.into_iter();
        let first_row = row_iter.next().expect("decode_spec_probs returned no rows");
        let sq = extra
            .into_iter()
            .zip(row_iter.map(NextRow::Logits))
            .collect();
        return (first_row, None, sq);
    }
    let mut chosen = Vec::with_capacity(k);
    let mut all_accepted = true;
    for i in 0..k {
        let decision = sampler.verify_dense(&rows[i], extra[i], &draft_probs[i]);
        let (tok, accepted) = match decision {
            Some(d) => (d.token as u32, d.accepted_edge.is_some()),
            None => {
                // An invalid draft law leaves the already verified target
                // row usable. Sample it and reuse the row only on a match.
                let tok = sampler.sample(&rows[i]);
                (tok, tok == extra[i])
            }
        };
        sampler.accept(tok);
        chosen.push(tok);
        if !accepted {
            all_accepted = false;
            break;
        }
    }
    sampler.undo_tree_counts(&chosen);
    let mut row_iter = rows.into_iter();
    let first_row = row_iter.next().unwrap();
    let first_tok = Some(chosen[0]);
    let mut sq = std::collections::VecDeque::with_capacity(k);
    for (i, d_tok) in extra.into_iter().enumerate() {
        let next_row = row_iter.next().unwrap();
        let entry = if i + 1 < chosen.len() {
            NextRow::Sampled(chosen[i + 1], next_row)
        } else if i + 1 == k && all_accepted {
            NextRow::Logits(next_row)
        } else {
            NextRow::Argmax(0)
        };
        sq.push_back((d_tok, entry));
    }
    (first_row, first_tok, sq)
}

/// OXE_TIMING_DIAG per-request split of the decode loop (ms).
#[derive(Default)]
struct DiagSplit {
    /// engine calls before the warm-up cut (`oxe bench --warmup`, OXE_TIMING_DIAG_WARMUP, default 16)
    warmup: usize,
    /// after the cut: engine ms, engine calls, tokens, and the loop's start time
    engine_ms_warm: f64,
    n_engine_warm: usize,
    warm_at: Option<(Instant, usize)>,
    engine_ms: f64,
    copy_ms: f64,
    sample_ms: f64,
    probs_ms: f64,
    text_ms: f64,
    emit_ms: f64,
    n_engine: usize,
    n_emit: usize,
}

impl DiagSplit {
    fn engine(&mut self, ms: f64, n_decoded: usize) {
        self.engine_ms += ms;
        self.n_engine += 1;
        if self.n_engine > self.warmup {
            self.engine_ms_warm += ms;
            self.n_engine_warm += 1;
        }
        if self.n_engine == self.warmup {
            self.warm_at = Some((Instant::now(), n_decoded));
        }
    }
}

/// ms since `t`.
pub(crate) fn ms_since(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// ms since `*t`, and restart `*t`.
fn lap(t: &mut Instant) -> f64 {
    let now = Instant::now();
    let d = now.duration_since(*t).as_secs_f64() * 1e3;
    *t = now;
    d
}

/// does `text` end with a proper prefix of a stop string?
fn ends_with_partial_stop(text: &str, stops: &[String]) -> bool {
    stops.iter().any(|s| {
        let sb = s.as_bytes();
        let tb = text.as_bytes();
        (1..sb.len()).any(|k| k <= tb.len() && tb.ends_with(&sb[..k]))
    })
}

/// Diagnostic env knobs of the decode loop, read once at [`Worker::new`] (not per request):
/// `OXE_SERVER_LEGACY` (A/B diagnostic: the pre-fast-path loop and full re-parse of the reply),
/// `OXE_TIMING_DIAG` (per-request split on stderr) and `OXE_TIMING_DIAG_WARMUP` (default 16).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiagKnobs {
    pub legacy: bool,
    pub timing: bool,
    pub timing_warmup: usize,
}

impl DiagKnobs {
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Self {
        DiagKnobs {
            legacy: get("OXE_SERVER_LEGACY").is_some(),
            timing: get("OXE_TIMING_DIAG").is_some(),
            timing_warmup: get("OXE_TIMING_DIAG_WARMUP")
                .and_then(|v| v.parse().ok())
                .unwrap_or(16),
        }
    }

    pub fn from_env() -> Self {
        Self::from_lookup(|k| std::env::var_os(k).map(|v| v.to_string_lossy().into_owned()))
    }
}

pub(crate) type PersistOwner<E> =
    std::sync::Arc<std::sync::OnceLock<std::sync::Weak<crate::service::State<E>>>>;

// low_water is lowered on every truncation or reset. During continuous prefill
// reuse that prefix of the chain and the store's synchronized publication index.
// Reply and shutdown reconcile externally deleted files.
fn persist_chain(
    st: &crate::state_store::StateStore,
    tokens: &[Token],
    live: &[(String, String)],
    low_water: usize,
    progress: bool,
) -> (Vec<String>, usize) {
    use crate::state_store::{chain, BLOCK};
    let limit = (low_water.min(tokens.len()) / BLOCK).min(live.len());
    let reuse = if progress { limit } else { 0 };
    let mut hs: Vec<_> = live[..reuse].iter().map(|(h, _)| h.clone()).collect();
    let suffix = chain(
        hs.last().unwrap_or(&st.ident.hash),
        &tokens[reuse * BLOCK..],
    );
    hs.extend(suffix);
    let valid = live[..limit]
        .iter()
        .zip(&hs)
        .take_while(|(block, h)| {
            block.0 == **h
                && if progress {
                    st.indexed_block(block)
                } else {
                    st.has_block(&block.0, &block.1)
                }
        })
        .count();
    (hs, valid)
}

impl<E: Engine> Worker<E> {
    pub fn new(engine: E, max_snapshots: usize) -> Self {
        // turn checkpoints use only the slots beyond the 4 anchor/query/tail checkpoints need
        let turns = 4.min(max_snapshots.saturating_sub(4));
        let mut cache = PrefixCache::new(max_snapshots);
        cache.max_turn = turns;
        let elastic_mode = crate::adaptive_drafter::mode("OXE_ELASTIC_MEM");
        Worker {
            elastic_report: crate::memory_governor::report(elastic_mode),
            elastic_mode,
            shadow: crate::shadow_strict::Monitor::new(),
            adaptive_mode: crate::adaptive_drafter::mode("OXE_ADAPTIVE_DRAFTER"),
            engine,
            cache,
            ubatch: model::engine::UBATCH,
            store: None,
            turn_checkpoints: turns,
            sessions: None,
            ledger: None,
            repeat_watchdog: 0,
            spec_table: None,
            mtp_max_ctx: None,
            mtp_guard: None,
            mtp_guard_trips: 0,
            mtp_sampled: false,
            diag: DiagKnobs::from_env(),
            compiler_oracle: std::env::var("OXE_COMPILER_ORACLE").as_deref() == Ok("1"),
            spec_series: std::env::var("OXE_SPEC_SERIES").as_deref() == Ok("1"),
            msg_split: false,
            warm: None,
            states: None,
            live_blocks: Vec::new(),
            last_first_user: None,
            persist_every: 4096,
            progress_mark: 0,
            state_dirty: true,
            persisted_head: None,
            preloaded: None,
            last_resume: ("cold", 0.0),
            snap_chosen: None,
            snap_why: None,
            req_restore_ms: 0.0,
            req_ckpt_ms: 0.0,
            trace_logits: None,
            last_preload_ms: None,
            legacy_off: None,
            user_window: 16 << 10,
            park_write: true,
            offlock: true,
            persist_owner: Default::default(),
            park_pending: false,
            pending_writes: Default::default(),
            writing_head: None,
            snaps_pending: true,
            live_hint: None,
            legacy_writes: true,
            opt_write_limit: usize::MAX,
            #[cfg(test)]
            test_optional_write_late: false,
            shutdown_file_grace: std::time::Duration::from_secs(5),
            held_bytes: 0,
            strict_t1_tail: std::env::var("OXE_STRICT_T1_TAIL")
                .map(|v| v.trim() == "1")
                .unwrap_or(false),
            turbo_skip_moe: turbo_skip_moe_keep_pct(),
            turbo_pyramid_mass: std::env::var("OXE_TURBO_PYRAMID_MASS")
                .ok()
                .and_then(|v| parse_turbo_pyramid_mass(&v).ok().flatten()),
            restore_bps: (0.83e9, 0.64e9),
            prefill_ms_per_token: 2.0,
            restores: 0,
        }
    }

    /// Process start: hand the stored warm-up hint to the engine (it queues the reads and
    /// returns). Returns the engine's log line, None without a usable file.
    pub fn load_warm(&mut self) -> Option<String> {
        let hint = self.warm.as_ref()?.read()?;
        match self.engine.apply_warm_hint(&hint) {
            Ok(line) => Some(line),
            Err(e) => {
                eprintln!("oxe-server: warm file ignored: {}", e.0);
                None
            }
        }
    }

    /// Write the engine's warm-up hint (after a request: at most every `min_interval_s`;
    /// `force`: shutdown). Returns whether a file was written.
    pub fn save_warm(&mut self, force: bool) -> bool {
        let Some(wf) = &mut self.warm else {
            return false;
        };
        if !force
            && wf
                .last
                .is_some_and(|t| t.elapsed().as_secs() < wf.min_interval_s)
        {
            return false;
        }
        let Some(hint) = self.engine.warm_hint() else {
            return false;
        };
        match wf.write(&hint, force) {
            Ok(()) => true,
            Err(e) => {
                eprintln!("oxe-server: warm file write failed: {e}");
                false
            }
        }
    }

    /// Message-boundary schedule (`msg_split`): where the prefill of `prompt[n_cached..n-1]`
    /// is split and which splits get a checkpoint.
    ///
    /// The splits are every message start of the prompt (`msg_starts` and `first_user`), a
    /// function of the prompt alone: a cold server, a resident one resuming at the anchor and
    /// a process that loaded the anchor from the prefix store all evaluate the same ubatches
    /// (each message in ubatch-sized chunks from its start), so they compute the same bits.
    /// The anchor is exactly the first user message (not its ubatch-grid floor, which with
    /// Flash's 4096-token ubatch would be 0 for most system prompts), the query checkpoint is
    /// the generation prompt's message start, turn checkpoints favor recent starts and
    /// boundaries after expensive messages. Returns (canonical, splits): `canonical` =
    /// the state at `n_cached` is itself on this schedule (position 0 or a message start of
    /// a clean state), so everything computed from it is too.
    fn plan_messages(
        &mut self,
        p: &GenParams,
        n_cached: usize,
        end: usize,
        query_start: bool,
    ) -> (bool, Vec<(usize, Option<u8>)>) {
        let mut b: Vec<usize> = p
            .msg_starts
            .iter()
            .copied()
            .chain(p.first_user)
            .filter(|&x| x > 0 && x < end)
            .collect();
        b.sort_unstable();
        b.dedup();
        let canonical = self.cache.clean && (n_cached == 0 || b.binary_search(&n_cached).is_ok());
        let query = if query_start { b.last().copied() } else { None };
        let valuable = agent_points(
            &b,
            &p.tool_starts,
            self.turn_checkpoints,
            p.first_user,
            query,
        );
        self.cache.touch_turns(&valuable);
        let new: Vec<usize> = b.into_iter().filter(|&x| x > n_cached).collect();
        let ordinary = new
            .iter()
            .filter(|&&x| Some(x) != p.first_user && Some(x) != query && !valuable.contains(&x))
            .count();
        let reserved = valuable
            .iter()
            .filter(|&&x| x > n_cached || self.cache.has_snapshot_at(x))
            .count();
        let mut skip = ordinary.saturating_sub(self.turn_checkpoints - reserved);
        let splits = new
            .into_iter()
            .map(|x| {
                let prio = if Some(x) == p.first_user {
                    Some(crate::cache::PRIO_ANCHOR)
                } else if Some(x) == query {
                    Some(crate::cache::PRIO_QUERY)
                } else if skip > 0 && !valuable.contains(&x) {
                    skip -= 1;
                    None
                } else {
                    Some(crate::cache::PRIO_TURN)
                };
                (x, prio)
            })
            .collect();
        (canonical, splits)
    }

    /// Ubatch-grid schedule (the default): checkpoints only at grid positions, so the split
    /// changes no ubatch boundary (see cache.rs).
    fn plan_grid(
        &self,
        p: &GenParams,
        n_cached: usize,
        n: usize,
    ) -> (bool, Vec<(usize, Option<u8>)>) {
        let u = self.ubatch.max(1);
        let aligned = self.cache.clean && n_cached.is_multiple_of(u);
        let base = if aligned { 0 } else { n_cached };
        let anchor = p
            .first_user
            .and_then(|f| grid_floor(base, u, n_cached, f.min(n - 1)));
        let query = if p.query_start {
            grid_floor(base, u, n_cached, n.saturating_sub(4).min(n - 1))
        } else {
            None
        };
        // turn checkpoints: grid floors of the message starts after the anchor, newest first
        let mut turns: Vec<usize> = p
            .msg_starts
            .iter()
            .filter(|&&m| p.first_user.is_none_or(|f| m > f))
            .filter_map(|&m| grid_floor(base, u, n_cached, m.min(n - 1)))
            .collect();
        turns.sort_unstable();
        turns.dedup();
        let skip = turns.len().saturating_sub(self.turn_checkpoints);
        let mut chosen: Vec<usize> = turns[skip..].to_vec();
        // v0.1.4: the newest `max_user` user-message starts of the last `user_window` tokens get a
        // class of their own (PRIO_USER, cache.rs), so the turn points of the next tool hops no
        // longer evict them; the turn points are the newest other message starts, up to their cap.
        // A user start's point is its grid floor in the new part of the prompt, or, when no grid
        // position lies between the reused prefix and the start (the usual agentic case: a user
        // message right after the previous reply), the reused prefix's end `n_cached` itself: the
        // prefill starts there anyway, so that point is no new split (and often the reply's own
        // end-of-generation checkpoint, which then is kept instead of evicted first). Either way no
        // ubatch boundary moves: the numerics are those of v0.1.3.
        let mut user_pts: Vec<usize> = Vec::new();
        if self.user_window > 0 && self.cache.max_user > 0 && !p.user_starts.is_empty() {
            let lo = n.saturating_sub(self.user_window);
            let mut users: Vec<usize> = p
                .user_starts
                .iter()
                .filter(|&&m| m >= lo && m >= n_cached && p.first_user.is_none_or(|f| m > f))
                .map(|&m| grid_floor(base, u, n_cached, m.min(n - 1)).unwrap_or(n_cached))
                .filter(|&x| x > 0)
                .collect();
            users.sort_unstable();
            users.dedup();
            user_pts = users
                .iter()
                .rev()
                .copied()
                .take(self.cache.max_user)
                .collect();
            user_pts.sort_unstable();
            let others: Vec<usize> = turns
                .iter()
                .copied()
                .filter(|t| !user_pts.contains(t))
                .collect();
            let skip = others.len().saturating_sub(self.turn_checkpoints);
            chosen = others[skip..].to_vec();
        }
        // v0.1.3: the user-message starts of the last `user_window` tokens come first (an edit, a
        // retry or a compaction cuts there), then the newest other message starts, up to the cap
        else if self.user_window > 0 && self.turn_checkpoints > 0 && !p.user_starts.is_empty() {
            let lo = n.saturating_sub(self.user_window);
            let mut users: Vec<usize> = p
                .user_starts
                .iter()
                .filter(|&&m| m >= lo && p.first_user.is_none_or(|f| m > f))
                .filter_map(|&m| grid_floor(base, u, n_cached, m.min(n - 1)))
                .collect();
            users.sort_unstable();
            users.dedup();
            if !users.is_empty() {
                let mut pick: Vec<usize> = users
                    .iter()
                    .rev()
                    .copied()
                    .take(self.turn_checkpoints)
                    .collect();
                for &t in turns.iter().rev() {
                    if pick.len() >= self.turn_checkpoints {
                        break;
                    }
                    if !pick.contains(&t) {
                        pick.push(t);
                    }
                }
                pick.sort_unstable();
                chosen = pick;
            }
        }
        let mut splits: Vec<(usize, u8)> = anchor
            .map(|a| (a, crate::cache::PRIO_ANCHOR))
            .into_iter()
            .chain(query.map(|q| (q, crate::cache::PRIO_QUERY)))
            .chain(chosen.iter().map(|&t| (t, crate::cache::PRIO_TURN)))
            .chain(user_pts.iter().map(|&t| (t, crate::cache::PRIO_USER)))
            .filter(|&(x, _)| x < n - 1)
            .collect();
        splits.sort();
        splits.dedup_by(|b, a| {
            if a.0 == b.0 {
                if crate::cache::rank(b.1) > crate::cache::rank(a.1) {
                    a.1 = b.1;
                }
                true
            } else {
                false
            }
        });
        (
            aligned,
            splits.into_iter().map(|(x, pr)| (x, Some(pr))).collect(),
        )
    }

    /// Load the longest entry of the session cache (`sessions`) or the prefix store that
    /// beats `n_cached`; returns the new n_cached. Seeds `WorkspaceSam` when restored from disk.
    fn load_stored(
        &mut self,
        sessions: bool,
        prompt: &[Token],
        n_cached: usize,
        sam_scope: Option<&crate::workspace_sam::WorkspaceSamScope>,
    ) -> usize {
        if self.engine.state_id().is_none() {
            return n_cached;
        }
        let st = if sessions {
            self.sessions.as_ref()
        } else {
            self.store.as_ref()
        };
        let Some(st) = st else { return n_cached };
        let Some(n) = st.best(prompt, prompt.len() - 1).filter(|&n| n > n_cached) else {
            return n_cached;
        };
        let what = if sessions {
            "session cache"
        } else {
            "prefix store"
        };
        match st.load_and_seed(&mut self.engine, prompt, n, sam_scope) {
            Ok(l) => {
                eprintln!(
                    "oxe-server: {what}: loaded {} tokens in {:.0} ms",
                    l.n, l.ms
                );
                self.cache.last_src = if sessions { "session" } else { "store" };
                // prefix-store entries are on the ubatch grid of a cold prefill; sessions are not
                self.cache.adopt(&prompt[..n], !sessions);
                n
            }
            Err(e) => {
                eprintln!("oxe-server: {e}");
                self.cache.reset(&mut self.engine);
                0
            }
        }
    }

    /// The disk restores worth trying for `prompt`, in order: the DEEPEST usable state first (any
    /// source; a deeper exact state is never traded for a shallower one plus a re-prefill, whose
    /// batched numerics differ from the decoded state: v0.1.2 thinking-restart identity); among
    /// sources of equal depth the cheapest estimated restore (bytes at the source's throughput),
    /// then the segmented store. Only sources deeper than `n_cached` (what the live / RAM state
    /// gives) are listed. Pure: no engine or store state changes.
    #[cfg(test)]
    pub(crate) fn plan_restore(&self, prompt: &[Token], n_cached: usize) -> Vec<RestoreSrc> {
        self.plan_restore_with_state(prompt, n_cached, None).0
    }

    /// Like [`Worker::plan_restore`], also returning the already-computed `StateStore::lookup`
    /// [`crate::state_store::Plan`] so `load_states_with_plan` does not recompute the
    /// SHA-256 token chain a second time.
    fn plan_restore_with_state(
        &self,
        prompt: &[Token],
        n_cached: usize,
        agent: Option<(&GenParams, f64)>,
    ) -> (Vec<RestoreSrc>, Option<crate::state_store::Plan>) {
        if self.engine.state_id().is_none() {
            return (Vec::new(), None);
        }
        let lim = prompt.len() - 1;
        let rb = self.engine.kv_row_bytes().max(1) as f64;
        let restore =
            |pos: usize, fixed: u64, bps: f64| ((pos as f64) * rb + fixed as f64) / bps * 1e3;
        let mut c: Vec<(usize, f64, u8, RestoreSrc)> = Vec::new();
        let mut state_plan = None;
        if let Some(st) = self
            .states
            .as_ref()
            .filter(|s| s.budget > 0 && self.engine.kv_row_bytes() > 0)
        {
            if let Some(pl) = st.lookup(prompt, lim, n_cached) {
                let shared = if agent.is_some() {
                    self.cache.shared_strict_rows(&pl.blocks)
                } else {
                    0
                };
                c.push((
                    pl.snap.pos,
                    restore(
                        pl.snap.pos.saturating_sub(shared),
                        pl.snap.bytes,
                        self.restore_bps.0,
                    ),
                    0,
                    RestoreSrc::State,
                ));
                state_plan = Some(pl);
            }
        }
        for (src, store, rank) in [
            (RestoreSrc::Session, self.sessions.as_ref(), 1u8),
            (RestoreSrc::Prefix, self.store.as_ref(), 2),
        ] {
            if let Some(pos) = store
                .and_then(|s| s.best(prompt, lim))
                .filter(|&p| p > n_cached)
            {
                c.push((pos, restore(pos, 0, self.restore_bps.1), rank, src));
            }
        }
        // An exact decoded continuation has priority over re-prefill (restart
        // identity). Price only replayable agent boundaries, against the best
        // taint-clamped live/parked option, before mutating either tier.
        if let Some((p, ram_ms)) = agent {
            let replayable = c.iter().all(|&(pos, _, _, src)| match src {
                RestoreSrc::Session => false,
                RestoreSrc::Prefix => p.first_user.is_some_and(|end| pos <= end),
                RestoreSrc::State => state_plan.as_ref().is_some_and(|pl| {
                    matches!(pl.snap.class.as_str(), "turn" | "anchor" | "query" | "cut")
                        && (p.msg_starts.binary_search(&pos).is_ok() || p.first_user == Some(pos))
                }),
            });
            if replayable {
                let savings = |pos: usize, io: f64| {
                    (pos - n_cached) as f64 * self.prefill_ms_per_token + ram_ms - io
                };
                c.retain(|&(pos, io, _, _)| savings(pos, io) > 0.0);
                c.sort_by(|a, b| {
                    savings(b.0, b.1)
                        .total_cmp(&savings(a.0, a.1))
                        .then(a.2.cmp(&b.2))
                });
                return (c.into_iter().map(|x| x.3).collect(), state_plan);
            }
        }
        c.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2)));
        (c.into_iter().map(|x| x.3).collect(), state_plan)
    }

    /// CACHE-PERFECT P2: restore the deepest stored snapshot of `prompt` that beats `n_cached`
    /// (blocks + snapshot, verified); returns the new n_cached. Reuses `initial_plan` computed by
    /// `plan_restore_with_state` on the first attempt to avoid duplicate SHA-256 chain hashing; a
    /// bad file is dropped and the next best one is looked up and tried once.
    fn load_states_with_plan(
        &mut self,
        prompt: &[Token],
        mut n_cached: usize,
        sam_scope: Option<&crate::workspace_sam::WorkspaceSamScope>,
        mut initial_plan: Option<crate::state_store::Plan>,
    ) -> usize {
        if self.engine.state_id().is_none() {
            return n_cached;
        }
        if self.engine.kv_row_bytes() == 0 || self.states.as_ref().is_none_or(|s| s.budget == 0) {
            return n_cached;
        }
        let lim = prompt.len() - 1;
        for _ in 0..2 {
            let st = self.states.as_mut().unwrap();
            let Some(plan) = initial_plan
                .take()
                .filter(|p| p.snap.pos > n_cached && p.snap.pos <= lim)
                .or_else(|| st.lookup(prompt, lim, n_cached))
            else {
                return n_cached;
            };
            let live_blocks = self.cache.live_blocks_hex(self.engine.n_past());
            let plan_blocks = plan.blocks.clone();
            match st.load_cancellable_cow(
                &mut self.engine,
                &plan,
                None,
                &live_blocks,
                |i, _h, _c| self.cache.radix_block_by_chain(&plan_blocks, i),
            ) {
                Ok(rep) => {
                    let pos = plan.snap.pos;
                    eprintln!(
                        "oxe-server: state cache: resumed {pos} tokens ({} blocks [live_skip={} ram={} disk={}] + {} snapshot) in {:.0} ms",
                        plan.blocks.len(),
                        rep.skipped_live,
                        rep.from_ram,
                        rep.from_disk,
                        plan.snap.class,
                        rep.ms
                    );
                    if let Some(scope) = sam_scope {
                        scope.observe_tokens(&prompt[..pos]);
                    }
                    self.cache.adopt(&prompt[..pos], plan.snap.clean);
                    self.cache.last_src = "state";
                    self.live_blocks = plan.blocks.clone();
                    self.cache.set_live_blocks_hex(&plan.blocks);
                    self.cache.attach_disk_refs(&prompt[..pos], &plan.blocks);
                    self.cache.low_water = pos;
                    return pos;
                }
                Err(e) => {
                    eprintln!("oxe-server: {e}");
                    self.cache.reset(&mut self.engine);
                    self.live_blocks.clear();
                    n_cached = 0;
                }
            }
        }
        n_cached
    }

    /// CACHE-PERFECT P2: write the live state to the state store (off the request path, after
    /// the reply). `hint`: the session hint (`X-Oxe-Session`, stored hashed). Stops between files
    /// when `cancel` rises (a request arrived; what is written stays valid). Returns files written.
    pub fn persist_states(
        &mut self,
        hint: Option<&str>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> usize {
        self.persist(hint, PersistMode::Reply, cancel).files()
    }

    /// Write the live state to the state store: the blocks not yet on disk, the head snapshot (the
    /// resume point), in `Reply` mode the RAM checkpoints worth keeping (`state_store::thin`), then
    /// the session manifest (written last), then the budget. See [`PersistMode`].
    ///
    /// Lineage (P2b): the manifest continued is the deepest one whose whole content is a prefix of
    /// the live state (its blocks, and its head key at its length); other such ancestors are
    /// absorbed (their consistent snapshots move over, their manifests go). Without an ancestor a
    /// new manifest starts, under `session_id` or, when that id is a sibling's (a fork, a retry, an
    /// edit), under an id of its own: a sibling's head is never replaced.
    pub fn persist(
        &mut self,
        hint: Option<&str>,
        mode: PersistMode,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> PersistReport {
        // The caller holds the worker. Join just the file phase, then publish
        // earlier writes ourselves before starting a synchronous fallback.
        while let Some(job) = self.pending_writes.front().cloned() {
            job.finish(self);
        }
        self.persist_now(hint, mode, cancel)
    }

    fn persist_now(
        &mut self,
        hint: Option<&str>,
        mode: PersistMode,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> PersistReport {
        if self.engine.state_id().is_none() {
            return PersistReport::default();
        }
        use crate::state_store::{snap_key, thin_max, Manifest, SnapRef, BLOCK};
        let mut rep = PersistReport::default();
        let rb = self.engine.kv_row_bytes();
        let Some(st) = self.states.as_mut() else {
            return rep;
        };
        let full_n = self.cache.tokens.len();
        if rb == 0 || st.budget == 0 || self.engine.n_past() != full_n {
            rep.note = Some("nothing to write".into());
            return rep;
        }
        // Never persist fast-tainted or turbo-prefill-tainted KV to disk: clamp to the deepest
        // strict checkpoint <= min(fast_taint_pos, prefill_taint_pos).
        let (n, clamped_to_snap) = match self.cache.strict_taint_pos() {
            None => (full_n, false),
            Some(taint) => match self
                .cache
                .snapshot_positions()
                .into_iter()
                .filter(|&p| p <= taint)
                .max()
            {
                Some(p) if p >= st.min_tokens => (p, true),
                _ => {
                    rep.note = Some("skipped fast-tainted state".into());
                    return rep;
                }
            },
        };
        if n < st.min_tokens {
            rep.note = Some("nothing to write".into());
            return rep;
        }
        let deadline = match mode {
            PersistMode::Shutdown(d) => Some(d),
            _ => None,
        };
        let stop = || {
            cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed))
                || deadline.is_some_and(|d| Instant::now() >= d)
        };
        // audit v0.1.2 N2: a snapshot file started before the shutdown deadline may finish past it,
        // but never past this hard bound (inside the controller's 10 s unload grace)
        let file_deadline = deadline.map(|d| d + self.shutdown_file_grace);
        let tokens = self.cache.tokens[..n].to_vec();
        let (hs, valid) = persist_chain(
            st,
            &tokens,
            &self.live_blocks,
            self.cache.low_water,
            mode == PersistMode::Progress,
        );
        let head_key = snap_key(&st.ident.hash, &hs, &tokens, n);
        // nothing changed since the last complete write and its head is still listed: done (the
        // shutdown after a finished post-reply write costs a lookup, not a 63 MiB re-hash); a reply
        // write still has the optional checkpoints to do when an earlier one was cut (v0.1.3)
        let listed = st
            .manifests
            .values()
            .any(|m| m.snaps.iter().any(|x| x.key == head_key && x.pos == n));
        // v0.1.3 store-depth: a shutdown too (a SIGTERM right after a reply cut its optional writes;
        // the restart then resumed at an older point than the legacy park had kept)
        if mode == PersistMode::Progress
            && (st.staging_head(&head_key)
                || (listed
                    && valid == hs.len()
                    && st.manifests.values().any(|m| {
                        m.n_tokens >= n
                            && m.blocks.starts_with(&self.live_blocks[..valid])
                            && m.snaps.iter().any(|x| {
                                x.pos == n && x.key == head_key && st.has_snap(&x.key, &x.c)
                            })
                    })))
        {
            rep.note = Some("progress covered by existing head".into());
            return rep;
        }
        if !self.state_dirty
            && self.persisted_head.as_deref() == Some(head_key.as_str())
            && listed
            && (mode == PersistMode::Progress || !self.snaps_pending)
        {
            rep.note = Some("already on disk".into());
            return rep;
        }
        self.live_blocks.truncate(valid);
        let mut buf = Vec::new();
        let mut batch = crate::state_store::BlockBatch::default();
        for i in valid..hs.len() {
            if stop() {
                rep.note = Some(format!(
                    "stopped after {} of {} new blocks",
                    rep.blocks,
                    hs.len() - valid
                ));
                return rep;
            }
            let before = st.stats.bytes_written;
            match st.write_block_batch(&mut self.engine, &hs[i], i, &mut buf, Some(&mut batch.0)) {
                Ok(c) => {
                    self.live_blocks.push((hs[i].clone(), c));
                    rep.blocks += 1;
                    rep.bytes += st.stats.bytes_written - before;
                }
                Err(e) => {
                    eprintln!("oxe-server: state cache: block not written: {e}");
                    rep.note = Some(format!("block not written: {e}"));
                    return rep;
                }
            }
        }
        drop(batch); // make all block directories durable before publishing any manifest
        self.cache.low_water = n;
        self.cache.set_radix_identity(st.ident.hash.clone());
        self.cache.set_live_blocks_hex(&self.live_blocks);
        if mode != PersistMode::Progress {
            self.cache.attach_disk_refs(&tokens, &self.live_blocks);
        }
        let now = crate::state_store::now_s();
        let (sid, absorbed, prev, kept0) =
            lineage(st, &hs, &tokens, &self.live_blocks, self.last_first_user);
        // snapshots: the ones of the ancestors still consistent with our blocks and tokens, the
        // head (live state), the live RAM checkpoints
        let mut cands: Vec<(SnapRef, Option<usize>)> =
            kept0.into_iter().map(|r| (r, None)).collect(); // (ref, index into checkpoints to write)
        let cps = self.cache.checkpoints();
        let optional = mode != PersistMode::Progress;
        if optional {
            for (i, &(pos, prio, clean, _)) in cps.iter().enumerate() {
                // pre-think points stay in RAM (v0.1.3: RAM only, design)
                let Some(class) = snap_class(prio) else {
                    continue;
                };
                if pos < n && pos >= BLOCK.min(n) && !cands.iter().any(|c| c.0.pos == pos) {
                    let key = snap_key(&st.ident.hash, &hs, &tokens, pos);
                    cands.push((
                        SnapRef {
                            pos,
                            class: class.into(),
                            key,
                            c: String::new(),
                            clean,
                            bytes: 0,
                        },
                        Some(i),
                    ));
                }
            }
        }
        cands.retain(|c| c.0.pos != n);
        let keep = thin_max(
            cands
                .iter()
                .map(|c| (c.0.pos, must_keep(&c.0.class)))
                .chain([(n, true)])
                .collect(),
            n,
            st.max_snaps,
        );
        // P2 review: the head and the manifest first, the other checkpoints after. A cut (a new
        // request, a kill inside the SIGTERM grace) then costs the optional points, not the resume.
        let (kept, mut todo): (Vec<_>, Vec<_>) = cands
            .into_iter()
            .filter(|c| keep.contains(&c.0.pos))
            .partition(|c| c.1.is_none());
        // v0.1.3 store-depth: deepest first. A request arriving between files cuts the rest; the deep
        // points (the prompt's last token, the compaction cut, the last user turn) save the most
        // re-prefill and are the ones a retry, a warm restart or an edit of the last turn resumes
        // at. Shallowest first, the v0.1.2 gate kept a 74K turn point and lost the 82.7K one.
        todo.sort_by_key(|a| std::cmp::Reverse(a.0.pos));
        let mut snaps: Vec<SnapRef> = kept.into_iter().map(|c| c.0).collect();
        if stop() {
            rep.note = Some("stopped before the head snapshot".into());
            return rep;
        }
        let head_snap = if clamped_to_snap {
            cps.iter().find(|c| c.0 == n).map(|c| c.3)
        } else {
            None
        };
        let head_clean = if clamped_to_snap {
            cps.iter().find(|c| c.0 == n).is_some_and(|c| c.2)
        } else {
            self.cache.clean
        };
        // the head is on disk already (an off-lock write committed it): reuse it (v0.1.3)
        let existing = prev
            .as_ref()
            .and_then(|m| m.snaps.iter().find(|x| x.pos == n && x.key == head_key))
            .filter(|x| st.has_snap(&x.key, &x.c))
            .cloned();
        match existing {
            Some(h) => snaps.push(SnapRef {
                class: "head".into(),
                clean: head_clean,
                ..h
            }),
            None => match st.write_snap_until(
                &mut self.engine,
                &head_key,
                n,
                head_snap,
                cancel,
                file_deadline,
            ) {
                Ok((c, bytes)) => {
                    snaps.push(SnapRef {
                        pos: n,
                        class: "head".into(),
                        key: head_key.clone(),
                        c,
                        clean: head_clean,
                        bytes,
                    });
                    rep.bytes += bytes;
                }
                Err(e) => {
                    eprintln!("oxe-server: state cache: head snapshot not written: {e}");
                    rep.note = Some(format!("head snapshot not written: {e}"));
                    return rep;
                }
            },
        }
        snaps.sort_by_key(|s| s.pos);
        let old_hint = prev.as_ref().and_then(|m| m.hint.clone()).or_else(|| {
            absorbed
                .iter()
                .find_map(|a| st.manifests.get(a).and_then(|m| m.hint.clone()))
        });
        let owners = crate::state_store::merge_owners(
            prev.iter()
                .chain(absorbed.iter().filter_map(|a| st.manifests.get(a))),
            Some(hint.map(crate::state_store::hint_hash)),
        );
        let mut m = Manifest {
            sid: sid.clone(),
            hint: hint.map(crate::state_store::hint_hash).or(old_hint),
            owners,
            created: prev.as_ref().map_or(now, |m| m.created),
            access_seq: 0,
            atime: now,
            n_tokens: n,
            blocks: self.live_blocks.clone(),
            snaps,
        };
        // the manifest is written even past the deadline: it is one small file, and without it
        // the blocks and head just written would be swept at the next start
        if let Err(e) = st.put_manifest(m.clone()) {
            eprintln!("oxe-server: state cache: manifest not written: {e}");
            rep.note = Some(format!("manifest not written: {e}"));
            return rep;
        }
        rep.head = Some(n);
        rep.sid = Some(sid.clone());
        self.persisted_head = Some(head_key);
        self.state_dirty = false;
        for a in &absorbed {
            st.drop_session(a);
        }
        if !optional {
            if st.used_bytes() > st.budget {
                st.enforce_cancellable(Some(&sid), cancel);
            }
            return rep;
        }
        let mut added = false;
        let mut cut = false;
        // a shutdown starts an optional file only while one fits before its deadline
        #[cfg(test)]
        let test_optional_write_late = self.test_optional_write_late;
        let late = || {
            #[cfg(test)]
            if test_optional_write_late {
                return true;
            }
            deadline.is_some_and(|d| Instant::now() + std::time::Duration::from_millis(250) >= d)
        };
        for (k, (r, idx)) in todo.into_iter().enumerate() {
            if stop() || late() || k >= self.opt_write_limit {
                rep.note = Some("optional snapshots cut by a request".into());
                cut = true;
                break;
            }
            // v0.1.3: a request that arrives inside a snapshot file stops it within one buffer
            match st.write_snap_until(
                &mut self.engine,
                &r.key,
                r.pos,
                Some(cps[idx.unwrap()].3),
                cancel,
                file_deadline,
            ) {
                Ok((c, bytes)) => {
                    m.snaps.push(SnapRef { c, bytes, ..r });
                    rep.snaps += 1;
                    rep.bytes += bytes;
                    added = true;
                }
                Err(e) => {
                    if stop() {
                        rep.note = Some("optional snapshots cut by a request".into());
                        cut = true;
                        break;
                    }
                    eprintln!(
                        "oxe-server: state cache: snapshot at {} not written: {e}",
                        r.pos
                    )
                }
            }
        }
        self.snaps_pending = cut;
        if added {
            m.snaps.sort_by_key(|s| s.pos);
            if let Err(e) = st.put_manifest(m) {
                eprintln!("oxe-server: state cache: manifest not written: {e}");
                return rep;
            }
        }
        if stop() || mode != PersistMode::Reply {
            return rep;
        }
        let freed = st.enforce_cancellable(Some(&sid), cancel);
        if freed > 0 {
            eprintln!(
                "oxe-server: state cache: evicted {} MiB (budget {} MiB)",
                freed >> 20,
                st.budget >> 20
            );
        }
        rep
    }

    /// v0.1.3 (lane B item 6), phase 1 of the off-lock post-reply write, under the worker lock: copy
    /// the new blocks and the head snapshot to RAM and build the manifest that names them. Phase 2
    /// ([`crate::state_store::Staged::write`]) needs no lock: a request that arrives meanwhile runs
    /// at once instead of waiting for the head file. Phase 3 is [`Worker::commit_staged`]. None:
    /// nothing to stage; the caller then runs [`Worker::persist_states`] on the lock (nothing new,
    /// only optional snapshots left, more than `STAGE_MAX_BLOCKS` new blocks, a refused write).
    pub fn stage_persist(&mut self, hint: Option<&str>) -> Option<crate::state_store::Staged> {
        self.stage_head(hint, PersistMode::Reply, false)
    }

    fn stage_head(
        &mut self,
        hint: Option<&str>,
        mode: PersistMode,
        park: bool,
    ) -> Option<crate::state_store::Staged> {
        self.engine.state_id()?;
        use crate::state_store::{
            snap_key, thin_max, Manifest, SnapRef, Staged, BLOCK, STAGE_MAX_BLOCKS,
        };
        if !self.offlock || self.cache.strict_taint_pos().is_some() {
            return None;
        }
        let rb = self.engine.kv_row_bytes();
        let st = self.states.as_ref()?;
        let n = self.cache.tokens.len();
        if rb == 0
            || st.budget == 0
            || n < st.min_tokens
            || self.engine.n_past() != n
            || st.write_allowed().is_err()
        {
            return None;
        }
        let tokens = self.cache.tokens.clone();
        let (hs, valid) = persist_chain(
            st,
            &tokens,
            &self.live_blocks,
            self.cache.low_water,
            mode == PersistMode::Progress,
        );
        let head_key = snap_key(&st.ident.hash, &hs, &tokens, n);
        if st
            .manifests
            .values()
            .any(|m| m.snaps.iter().any(|x| x.key == head_key && x.pos == n))
        {
            return None;
        }
        let added = hs.len() - valid;
        let reserve = added.saturating_mul(BLOCK).saturating_mul(rb);
        // Bound a whole staged write, including optional turn snapshots.
        let mut remaining = (1usize << 30).checked_sub(reserve)?;
        if added > STAGE_MAX_BLOCKS
            || (st.mem_available)()
                .is_some_and(|m| m.saturating_sub(st.min_mem_bytes) < reserve as u64)
        {
            return None;
        }
        let mut blocks = Vec::with_capacity(hs.len() - valid);
        for (i, h) in hs.iter().enumerate().skip(valid) {
            match st.stage_block(&mut self.engine, h, i) {
                Ok((c, data)) => blocks.push((h.clone(), i, c, data)),
                Err(e) => {
                    eprintln!("oxe-server: state cache: block not staged: {e}");
                    return None;
                }
            }
        }
        let (head_c, head_payload) = match st.stage_checkpoint(&mut self.engine, n, None, remaining)
        {
            Ok(x) => x,
            Err(e) => {
                eprintln!("oxe-server: state cache: head snapshot not staged: {e}");
                return None;
            }
        };
        remaining = remaining.saturating_sub(head_payload.capacity());
        let mut live: Vec<(String, String)> = self.live_blocks[..valid].to_vec();
        live.extend(blocks.iter().map(|b| (b.0.clone(), b.2.clone())));
        let (sid, absorbed, prev, kept0) = lineage(st, &hs, &tokens, &live, self.last_first_user);
        // Parked sessions may no longer be live at commit. Include the same
        // reusable turn points the synchronous writer would have selected.
        let checkpoints = self.cache.checkpoints();
        let candidates = checkpoints
            .iter()
            .filter_map(|&(pos, prio, clean, snap)| {
                if !park || pos < BLOCK || pos >= n || kept0.iter().any(|r| r.pos == pos) {
                    return None;
                }
                Some((pos, snap_class(prio)?, clean, snap))
            })
            .collect::<Vec<_>>();
        let keep = thin_max(
            kept0
                .iter()
                .filter(|r| r.pos != n)
                .map(|r| (r.pos, must_keep(&r.class)))
                .chain(
                    candidates
                        .iter()
                        .map(|&(pos, class, _, _)| (pos, must_keep(class))),
                )
                .chain([(n, true)])
                .collect(),
            n,
            st.max_snaps,
        );
        let mut snaps: Vec<SnapRef> = kept0
            .into_iter()
            .filter(|r| r.pos != n && keep.contains(&r.pos))
            .collect();
        let mut extras = Vec::new();
        for (pos, class, clean, snap) in candidates {
            if !keep.contains(&pos) || snaps.iter().any(|r| r.pos == pos) {
                continue;
            }
            let key = snap_key(&st.ident.hash, &hs, &tokens, pos);
            let (c, bytes) = st
                .stage_checkpoint(&mut self.engine, pos, Some(snap), remaining)
                .ok()?;
            remaining = remaining.saturating_sub(bytes.capacity());
            snaps.push(SnapRef {
                pos,
                class: class.into(),
                key: key.clone(),
                c: c.clone(),
                clean,
                bytes: crate::state_store::HDR_BYTES + bytes.len() as u64,
            });
            extras.push((key, c, pos, bytes));
        }
        snaps.push(SnapRef {
            pos: n,
            class: "head".into(),
            key: head_key.clone(),
            c: head_c.clone(),
            clean: self.cache.clean,
            bytes: crate::state_store::HDR_BYTES + head_payload.len() as u64,
        });
        snaps.sort_by_key(|s| s.pos);
        let now = crate::state_store::now_s();
        let old_hint = prev.as_ref().and_then(|m| m.hint.clone()).or_else(|| {
            absorbed
                .iter()
                .find_map(|a| st.manifests.get(a).and_then(|m| m.hint.clone()))
        });
        let owners = crate::state_store::merge_owners(
            prev.iter()
                .chain(absorbed.iter().filter_map(|a| st.manifests.get(a))),
            Some(hint.map(crate::state_store::hint_hash)),
        );
        let m = Manifest {
            sid,
            hint: hint.map(crate::state_store::hint_hash).or(old_hint),
            owners,
            created: prev.as_ref().map_or(now, |m| m.created),
            access_seq: 0,
            atime: now,
            n_tokens: n,
            blocks: live,
            snaps,
        };
        Some(Staged::new(
            st,
            blocks,
            head_key,
            head_c,
            head_payload,
            extras,
            m,
            absorbed,
            n,
            self.cache.epoch,
            tokens,
            self.last_first_user,
        ))
    }

    /// v0.1.3 phase 3 (worker lock again): commit what [`Worker::stage_persist`] staged and phase 2
    /// wrote (`written`). The manifest goes in unless a newer write of the same lineage landed
    /// meanwhile; when the live state is still the staged one, the optional RAM checkpoints and the
    /// budget follow on the lock (cut by `cancel` between and inside files).
    pub fn commit_staged(
        &mut self,
        mut s: crate::state_store::Staged,
        written: Result<u64, String>,
        hint: Option<&str>,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> PersistReport {
        if self.engine.state_id().is_none() {
            return PersistReport::default();
        }
        let mut rep = PersistReport::default();
        let Some(st) = self.states.as_mut() else {
            return rep;
        };
        let bytes = match written {
            Ok(b) => b,
            Err(e) => {
                eprintln!("oxe-server: state cache: off-lock write failed: {e}");
                rep.note = Some(format!("off-lock write failed: {e}"));
                return rep;
            }
        };
        // A preceding reply may have claimed our provisional sid, advanced
        // an ancestor or published additional checkpoints since staging.
        let hs = s
            .manifest
            .blocks
            .iter()
            .map(|(h, _)| h.clone())
            .collect::<Vec<_>>();
        let (sid, absorbed, prev, mut kept) =
            lineage(st, &hs, &s.tokens, &s.manifest.blocks, s.first_user);
        if prev.as_ref().is_some_and(|m| m.n_tokens > s.n) {
            rep.note = Some("superseded by a newer write".into());
            return rep;
        }
        let mut man = s.manifest.clone();
        man.sid = sid.clone();
        let mut ancestors = prev
            .iter()
            .chain(absorbed.iter().filter_map(|a| st.manifests.get(a)));
        man.owners = crate::state_store::merge_owners(ancestors.clone().chain([&s.manifest]), None);
        if hint.is_none() {
            man.hint = ancestors.find_map(|m| m.hint.clone()).or(man.hint);
        }
        if let Some(cur) = &prev {
            man.created = cur.created;
            man.atime = man.atime.max(cur.atime);
        }
        // Prefer the current manifest at equal positions. Only thin the
        // combined set after considering newly published turn points.
        for snap in man.snaps.drain(..) {
            if !kept.iter().any(|r| r.pos == snap.pos) {
                kept.push(snap);
            }
        }
        let keep = crate::state_store::thin_max(
            kept.iter()
                .map(|r| (r.pos, r.pos == s.n || must_keep(&r.class)))
                .collect(),
            s.n,
            st.max_snaps,
        );
        kept.retain(|r| keep.contains(&r.pos));
        kept.sort_by_key(|r| r.pos);
        man.snaps = kept;
        let r = st.put_manifest(man);
        s.release();
        if let Err(e) = r {
            eprintln!("oxe-server: state cache: manifest not written: {e}");
            rep.note = Some(format!("manifest not written: {e}"));
            return rep;
        }
        for a in &absorbed {
            st.drop_session(a);
        }
        let new_blocks = s.blocks.iter().filter(|b| b.3.is_some()).count();
        st.stats.blocks_written += new_blocks as u64;
        st.stats.snaps_written += 1 + s.extras.len() as u64;
        st.stats.bytes_written += bytes;
        rep.blocks = new_blocks;
        rep.bytes = bytes;
        rep.head = Some(s.n);
        rep.sid = Some(sid.clone());
        if self.cache.epoch == s.epoch && self.cache.tokens.len() == s.n {
            self.live_blocks = s.manifest.blocks.clone();
            self.cache.set_live_blocks_hex(&self.live_blocks);
            self.cache.low_water = s.n;
            self.persisted_head = Some(s.head_key.clone());
            self.state_dirty = false;
            let r2 = self.persist_now(hint, PersistMode::Reply, cancel);
            rep.snaps = r2.snaps;
            rep.bytes += r2.bytes;
            rep.note = r2.note;
        } else if let Some(st) = self.states.as_mut() {
            st.enforce_cancellable(Some(&sid), cancel);
        }
        rep
    }

    /// The SIGTERM write sequence (P2b M2; Codex review of 63eac16). With the state cache on, its
    /// deadline-bounded write is the ONLY conversation writer: the legacy whole-state session cache
    /// (`legacy`, main.rs passes `persist_sessions`) is skipped, because it streams whole states
    /// with no bound (a clock check before it does not bound it) and the segmented store already
    /// holds the durable state (progress + post-reply + this write). The warm file (a small hint)
    /// is written only while time is left. Without the state cache the legacy sequence is as
    /// before (warm file, then `legacy`; the controller's unload grace bounds it). Returns the log
    /// lines (without the "oxe-server: " prefix).
    pub fn shutdown_writes(
        &mut self,
        state_cache: bool,
        session_cache: bool,
        t0: Instant,
        deadline: Instant,
        legacy: &mut dyn FnMut(&mut Self) -> usize,
    ) -> Vec<String> {
        let mut log = Vec::new();
        let ms = |t0: Instant| t0.elapsed().as_secs_f64() * 1e3;
        if state_cache {
            let live = self.live_hint.clone();
            let r = self.persist(live.as_deref(), PersistMode::Shutdown(deadline), None);
            log.push(format!(
                "state cache: shutdown write: {} in {:.0} ms",
                r.line(),
                ms(t0)
            ));
            if Instant::now() < deadline && self.save_warm(true) {
                log.push("warm file written".into());
            }
            if session_cache {
                log.push("session cache: not written at shutdown (the state cache holds the durable state; the legacy writer is unbounded)".into());
            }
            return log;
        }
        if self.save_warm(true) {
            log.push("warm file written".into());
        }
        if session_cache {
            let n = legacy(self);
            log.push(format!(
                "session cache: wrote {n} sessions in {:.0} ms",
                ms(t0)
            ));
        }
        log
    }

    // A strict chunk reads the engine while the writer owns only immutable
    // bytes. Join before returning to the generation loop, including on engine
    // error. No second progress write, sweep or session switch can interleave.
    fn prefill_with_progress<R>(
        &mut self,
        p: &GenParams,
        step_down: u8,
        run: impl FnOnce(&mut E) -> R,
    ) -> R {
        let run = |engine: &mut E| {
            struct ResetStep<'a, E: Engine>(&'a mut E);
            impl<E: Engine> Drop for ResetStep<'_, E> {
                fn drop(&mut self) {
                    self.0.set_thermal_step(0);
                }
            }
            let guard = ResetStep(engine);
            guard.0.set_thermal_step(step_down);
            run(guard.0)
        };
        let n = self.cache.tokens.len();
        if !self.overlap_progress(p) || n < self.progress_mark.saturating_add(self.persist_every) {
            return run(&mut self.engine);
        }
        let Some(mut staged) = self.stage_head(p.session.as_deref(), PersistMode::Progress, false)
        else {
            self.persist_progress(p);
            return run(&mut self.engine);
        };
        let (result, written) = std::thread::scope(|scope| {
            let job = std::thread::Builder::new().spawn_scoped(scope, || staged.write_progress());
            let result = run(&mut self.engine);
            let written = match job {
                Ok(job) => job
                    .join()
                    .unwrap_or_else(|_| Err("progress writer panicked".into())),
                Err(_) => staged.write_progress(),
            };
            (result, written)
        });
        staged.release();
        self.progress_mark = n;
        match written {
            Ok(bytes) => {
                let st = self.states.as_mut().unwrap();
                self.live_blocks = staged.manifest.blocks.clone();
                self.cache.low_water = n;
                self.cache.set_radix_identity(st.ident.hash.clone());
                self.cache.set_live_blocks_hex(&self.live_blocks);
                self.persisted_head = Some(staged.head_key.clone());
                self.state_dirty = false;
                st.accept_progress(staged, bytes, p.cancel.as_deref());
            }
            Err(e) => eprintln!("oxe-server: state cache: prefill checkpoint failed: {e}"),
        }
        result
    }

    fn overlap_progress(&self, p: &GenParams) -> bool {
        self.offlock
            && self.persist_every != 0
            && !p.ephemeral
            && p.fast_mode == FastMode::Strict
            && p.future_prefix.is_none()
            && self.cache.strict_taint_pos().is_none()
            && self.writing_head.is_none()
            && !self.park_pending
            && self
                .states
                .as_ref()
                .is_some_and(|st| st.budget != 0 && st.kill.at.is_none())
    }

    /// M1: inside a long prefill, write the progress every `persist_every` new tokens (called
    /// between prefill chunks, where the engine and the cache agree). Never fails the request.
    fn persist_progress(&mut self, p: &GenParams) {
        if p.ephemeral
            || self.persist_every == 0
            || self.states.as_ref().is_none_or(|s| s.budget == 0)
            || self.engine.kv_row_bytes() == 0
        {
            return;
        }
        let n = self.cache.tokens.len();
        if n < self.progress_mark.saturating_add(self.persist_every) {
            return;
        }
        let t0 = Instant::now();
        let r = self.persist(
            p.session.as_deref(),
            PersistMode::Progress,
            p.cancel.as_deref(),
        );
        self.progress_mark = n;
        if r.head.is_some() {
            eprintln!(
                "oxe-server: state cache: prefill progress saved at {n} tokens ({}) in {:.0} ms",
                r.line(),
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
    }

    fn prompt_chunk(&self, cur: usize, mut take: usize, n: usize, p: &GenParams) -> usize {
        if !p.cache_prompt || p.ephemeral || self.cache.strict_taint_pos().is_some() {
            return take;
        }
        if self.engine.turn_ladder_enabled() {
            take = turn_chunk(cur, take, n, &p.msg_starts);
            take = turn_chunk(cur, take, n, &p.tool_starts);
        }
        self.engine.checkpoint_chunk(take)
    }

    fn capture_prompt_chunk(&mut self, n: usize, p: &GenParams) -> Result<(), GenError> {
        if p.cache_prompt && !p.ephemeral && self.cache.strict_taint_pos().is_none() {
            let pos = self.cache.tokens.len();
            self.engine.checkpoint_prefix(pos == n);
            // Observe existing prefill cuts only. Extra splits can change strict rounding.
            if pos < n && self.engine.hot_enabled() && p.hot_boundary(pos) {
                self.engine.capture_hot()?;
            }
            if pos < n
                && self.engine.turn_ladder_enabled()
                && ((n >= 4096 && pos.is_multiple_of(512))
                    || p.msg_starts.contains(&pos)
                    || p.tool_starts.contains(&pos))
            {
                self.engine.capture_turn()?;
            }
        }
        Ok(())
    }

    /// Prefill `seg` (which starts on the checkpoint grid `base + k*u`) in calls cut at grid
    /// points every CANCEL_UBATCHES ubatches, checking for a cancel before each call. The
    /// engine chunks each call by `u` from its start, so the ubatch boundaries, and therefore
    /// the numerics, are those of one unsplit call. On a cancel the engine and the cache hold
    /// a consistent prefix of the prompt (a retry resumes from it).
    fn next_prefill_chunk_len(
        &self,
        seg_rest: &[Token],
        next_cur: usize,
        base: usize,
        u: usize,
        prompt_len: usize,
        p: &GenParams,
    ) -> Option<usize> {
        let rem = seg_rest.len();
        if rem == 0 {
            return None;
        }
        let step = (u * chunk_ubatches(rem, u)).min(self.engine.prefill_limit());
        let next = base + ((next_cur.saturating_sub(base)) / step + 1) * step;
        let take = if let Some(rows) = self.engine.resident_append(rem) {
            rows
        } else if next_cur == 0 && self.engine.strict_resident_prompt(rem) {
            self.engine.strict_resident_chunk(rem)
        } else {
            (next - next_cur).min(rem)
        };
        let take = self.prompt_chunk(next_cur, take, prompt_len, p);
        (take > 0).then_some(take)
    }

    fn pyramid_mass(
        &self,
        mode: FastMode,
        resident: bool,
        prompt_len: usize,
        rows: usize,
    ) -> Option<f32> {
        self.turbo_pyramid_mass.filter(|_| {
            mode.is_turbo()
                && !resident
                && self.turbo_skip_moe.is_none()
                && prompt_len >= 4096
                && rows >= 256
                && self.engine.supports_prefill_mass()
        })
    }

    fn prefill_chunks(
        &mut self,
        seg: &[Token],
        base: usize,
        u: usize,
        prompt_len: usize,
        (p, mut telemetry): (&GenParams, Option<&mut Turn<'static>>),
        pause: &mut impl FnMut(&mut Self) -> bool,
    ) -> Result<bool, GenError> {
        let mut i = 0;
        p.note_progress(self.cache.tokens.len(), None);
        let mut pacer = sched::thermal::PrefillPacer::default();
        while i < seg.len() {
            let step_down = pacer.team_step(self.engine.thermal_teams(), || p.cancelled());
            if let Some(turn) = telemetry.as_deref_mut() {
                turn.prefill.pause_ns += pacer.take_pause_ns();
            }
            if p.cancelled() {
                self.engine.clear_prefill_lookahead();
                return Err(GenError::Cancelled);
            }
            if pause(self) {
                self.engine.clear_prefill_lookahead();
                return Ok(true);
            }
            let step = (u * chunk_ubatches(seg.len() - i, u)).min(self.engine.prefill_limit());
            let cur = self.cache.tokens.len();
            let next = base + ((cur.saturating_sub(base)) / step + 1) * step;
            // A cold resident graph has its own bounded row capacity.
            // Preserve explicit checkpoint splits. Avoid a second graph
            // just for the ordinary two-ubatch cancellation boundary.
            let take = if let Some(rows) = self.engine.resident_append(seg.len() - i) {
                rows
            } else if cur == 0 && self.engine.strict_resident_prompt(seg.len()) {
                self.engine.strict_resident_chunk(seg.len())
            } else {
                (next - cur).min(seg.len() - i)
            };
            let take = self.prompt_chunk(cur, take, prompt_len, p);
            let chunk = &seg[i..i + take];
            let fast_experts = self.engine.prepare_fast_experts(p.fast_mode)?;
            let resident =
                cur == 0 && p.fast_mode.is_turbo() && self.engine.resident_prompt(chunk.len());
            let mass = self.pyramid_mass(p.fast_mode, resident, prompt_len, chunk.len());
            let keep_pct_opt = if !resident
                && p.fast_mode.is_turbo()
                && prompt_len >= TURBO_SKIP_MOE_MIN_PROMPT
                && chunk.len() >= TURBO_SKIP_MOE_MIN_CHUNK
            {
                self.turbo_skip_moe
            } else {
                None
            };
            if let Some(keep_pct) = keep_pct_opt {
                self.engine
                    .set_fast_mode(turbo_prefill_fast_mode(prompt_len, keep_pct));
            }
            #[cfg(feature = "flash")]
            let _q4_skip_guard = keep_pct_opt
                .map(|kp| qwen4exp::qwen4_experts::TurboSkipMoeGuard::enter(prompt_len, cur, kp));
            // nobody reads these logits: the last prompt token is evaluated on its own below
            let res = if resident {
                self.engine.prefill_resident(chunk).map(|_| ())
            } else if p
                .future_prefix
                .as_ref()
                .filter(|_| p.fast_mode == FastMode::Strict && p.cache_prompt && !p.ephemeral)
                .map(|f| f.promote(self, chunk))
                .transpose()?
                .flatten()
                .is_some()
            {
                Ok(())
            } else {
                let seg_rest = &seg[i + take..];
                if let Some(next_take) =
                    self.next_prefill_chunk_len(seg_rest, cur + take, base, u, prompt_len, p)
                {
                    self.engine
                        .hint_next_prefill_chunk(chunk, &seg_rest[..next_take]);
                }
                self.prefill_with_progress(p, step_down, |engine| match mass {
                    Some(t) => engine.prefill_mass(chunk, true, t, prompt_len).map(|_| ()),
                    None => engine.prefill_quiet(chunk),
                })
            };
            #[cfg(feature = "flash")]
            drop(_q4_skip_guard);
            if keep_pct_opt.is_some() {
                self.engine.set_fast_mode(FastMode::Strict);
            }
            match res {
                Ok(()) => {}
                // F4: the engine stopped inside this call and rolled back to its start: nothing of the chunk is in
                // the state, so the cache (not yet advanced) and the engine agree
                Err(e) if e.0.starts_with(crate::engine::CANCELLED_MARK) => {
                    self.engine.clear_prefill_lookahead();
                    return Err(GenError::Cancelled);
                }
                Err(e) => {
                    self.engine.clear_prefill_lookahead();
                    return Err(e.into());
                }
            }
            if fast_experts && !p.fast_mode.is_turbo() {
                self.cache.mark_fast_taint(cur);
                self.cache.clean = false;
            }
            if mass.is_some()
                || keep_pct_opt.is_some()
                || resident
                || (fast_experts && p.fast_mode.is_turbo())
            {
                self.cache.mark_prefill_taint(cur);
                self.cache.clean = false;
            }
            self.cache.appended(chunk);
            self.capture_prompt_chunk(prompt_len, p)?;
            // everything in the state is prompt so far: a cancel here leaves a session that
            // parking keeps (P1), so a retry after another request still resumes it
            self.cache.prompt_len = self.cache.tokens.len();
            i += take;
            p.note_progress(self.cache.tokens.len(), None);
            if let Some(turn) = telemetry.as_deref_mut() {
                turn.prefill
                    .chunk(self.engine.prefill_team_width(take, step_down));
                turn.note_prefill(self.cache.tokens.len());
            }
            if i == seg.len() || !self.overlap_progress(p) {
                self.persist_progress(p);
            }
        }
        Ok(false)
    }

    /// As [`Worker::prefill_chunks`], but evaluates the final chunk with [`Engine::prefill`] to
    /// return Token #1 logits directly (folding the final `T=1` prompt pass into the last
    /// batched prefill chunk). Returns `(logits, last_chunk_len)`.
    fn prefill_chunks_logits(
        &mut self,
        seg: &[Token],
        base: usize,
        u: usize,
        prompt_len: usize,
        (p, mut telemetry): (&GenParams, Option<&mut Turn<'static>>),
        pause: &mut impl FnMut(&mut Self) -> bool,
    ) -> Result<Option<(Vec<f32>, usize)>, GenError> {
        let mut i = 0;
        let mut out_logits: Option<(Vec<f32>, usize)> = None;
        p.note_progress(self.cache.tokens.len(), None);
        let mut pacer = sched::thermal::PrefillPacer::default();
        while i < seg.len() {
            let step_down = pacer.team_step(self.engine.thermal_teams(), || p.cancelled());
            if let Some(turn) = telemetry.as_deref_mut() {
                turn.prefill.pause_ns += pacer.take_pause_ns();
            }
            if p.cancelled() {
                self.engine.clear_prefill_lookahead();
                return Err(GenError::Cancelled);
            }
            if pause(self) {
                self.engine.clear_prefill_lookahead();
                return Ok(None);
            }
            let step = (u * chunk_ubatches(seg.len() - i, u)).min(self.engine.prefill_limit());
            let cur = self.cache.tokens.len();
            let next = base + ((cur.saturating_sub(base)) / step + 1) * step;
            // A cold resident graph has its own bounded row capacity.
            // Preserve explicit checkpoint splits. Avoid a second graph
            // just for the ordinary two-ubatch cancellation boundary.
            let take = if let Some(rows) = self.engine.resident_append(seg.len() - i) {
                rows
            } else if cur == 0 && self.engine.strict_resident_prompt(seg.len()) {
                self.engine.strict_resident_chunk(seg.len())
            } else if i == 0
                && p.msg_starts.is_empty()
                && p.first_user.is_none()
                && p.cache_prompt
                && !p.ephemeral
                && cur + seg.len() == prompt_len
                && self.engine.resident_checkpoint(prompt_len) == Some(cur)
            {
                // Use the same single suffix pass on a cold run and after
                // restoring the midpoint. Never coalesce an anchor tail.
                seg.len()
            } else {
                (next - cur).min(seg.len() - i)
            };
            let take = self.prompt_chunk(cur, take, prompt_len, p);
            let chunk = &seg[i..i + take];
            let fast_experts = self.engine.prepare_fast_experts(p.fast_mode)?;
            let is_last = i + take == seg.len();
            let resident =
                cur == 0 && p.fast_mode.is_turbo() && self.engine.resident_prompt(chunk.len());
            let mass = self.pyramid_mass(p.fast_mode, resident, prompt_len, chunk.len());
            let keep_pct_opt = if !resident
                && p.fast_mode.is_turbo()
                && prompt_len >= TURBO_SKIP_MOE_MIN_PROMPT
                && chunk.len() >= TURBO_SKIP_MOE_MIN_CHUNK
            {
                self.turbo_skip_moe
            } else {
                None
            };
            if let Some(keep_pct) = keep_pct_opt {
                self.engine
                    .set_fast_mode(turbo_prefill_fast_mode(prompt_len, keep_pct));
            }
            #[cfg(feature = "flash")]
            let _q4_skip_guard = keep_pct_opt
                .map(|kp| qwen4exp::qwen4_experts::TurboSkipMoeGuard::enter(prompt_len, cur, kp));
            let res: Result<Option<(Vec<f32>, usize)>, crate::engine::EngineError> = if resident {
                self.engine
                    .prefill_resident(chunk)
                    .map(|l| is_last.then(|| (l.to_vec(), chunk.len())))
            } else if let Some(logits) = p
                .future_prefix
                .as_ref()
                .filter(|_| {
                    p.fast_mode == FastMode::Strict && is_last && p.cache_prompt && !p.ephemeral
                })
                .map(|f| f.promote(self, chunk))
                .transpose()?
                .flatten()
            {
                Ok(Some((logits, chunk.len())))
            } else if is_last {
                self.prefill_with_progress(p, step_down, |engine| {
                    match mass {
                        Some(t) => engine.prefill_mass(chunk, false, t, prompt_len),
                        None => engine.prefill(chunk),
                    }
                    .map(|l| Some((l.to_vec(), chunk.len())))
                })
            } else {
                let seg_rest = &seg[i + take..];
                if let Some(next_take) =
                    self.next_prefill_chunk_len(seg_rest, cur + take, base, u, prompt_len, p)
                {
                    self.engine
                        .hint_next_prefill_chunk(chunk, &seg_rest[..next_take]);
                }
                self.prefill_with_progress(p, step_down, |engine| match mass {
                    Some(t) => engine.prefill_mass(chunk, true, t, prompt_len).map(|_| ()),
                    None => engine.prefill_quiet(chunk),
                })
                .map(|()| None)
            };
            #[cfg(feature = "flash")]
            drop(_q4_skip_guard);
            if keep_pct_opt.is_some() {
                self.engine.set_fast_mode(FastMode::Strict);
            }
            match res {
                Ok(maybe_l) => {
                    if let Some(l) = maybe_l {
                        out_logits = Some(l);
                    }
                }
                Err(e) if e.0.starts_with(crate::engine::CANCELLED_MARK) => {
                    self.engine.clear_prefill_lookahead();
                    return Err(GenError::Cancelled);
                }
                Err(e) => {
                    self.engine.clear_prefill_lookahead();
                    return Err(e.into());
                }
            }
            if fast_experts && !p.fast_mode.is_turbo() {
                self.cache.mark_fast_taint(cur);
                self.cache.clean = false;
            }
            if mass.is_some()
                || keep_pct_opt.is_some()
                || resident
                || (fast_experts && p.fast_mode.is_turbo())
            {
                self.cache.mark_prefill_taint(cur);
                self.cache.clean = false;
            }
            self.cache.appended(chunk);
            self.capture_prompt_chunk(prompt_len, p)?;
            self.cache.prompt_len = self.cache.tokens.len();
            i += take;
            p.note_progress(self.cache.tokens.len(), None);
            if let Some(turn) = telemetry.as_deref_mut() {
                turn.prefill
                    .chunk(self.engine.prefill_team_width(take, step_down));
                turn.note_prefill(self.cache.tokens.len());
            }
            if i == seg.len() || !self.overlap_progress(p) {
                self.persist_progress(p);
            }
        }
        out_logits
            .map(Some)
            .ok_or_else(|| GenError::Engine(EngineError("empty folded prefill".into())))
    }

    /// Write parked sessions evicted from RAM to the session cache.
    pub(crate) fn spill_sessions(&mut self) {
        let out = std::mem::take(&mut self.cache.spilled);
        if !self.legacy_writes || self.engine.state_id().is_none() {
            return; // store-depth: the state store holds them (the park write put them there)
        }
        if let Some(st) = &mut self.sessions {
            for (t, b) in out {
                if !st.contains(&t) {
                    st.save_async(t, b);
                }
            }
        }
    }

    /// LONG-CTX disk park: when `prepare(prompt)` would park the live session and its state is at
    /// least `cache.park_disk_min` bytes, stream it to the session cache instead of copying it
    /// into RAM (no full-state copy in memory: 2.75 GiB at 128K f16), together with its deepest
    /// checkpoints beyond the kept prefix (at most 2, as at shutdown: a retry or the next user
    /// message resumes there). The next `prepare` then does not park; a later request finds the
    /// session through the session-cache lookup. Off unless `--park-disk-min-bytes` and
    /// `--session-cache` are set. Returns the number of entries written.
    pub(crate) fn park_large_with_taint(&mut self, prompt: &[Token], reuse: TaintReuse) -> usize {
        if self.engine.state_id().is_none() {
            return 0;
        }
        if self.cache.park_disk_min == 0 || self.sessions.is_none() || !self.legacy_writes {
            return 0;
        }
        let Some(keep) = self.cache.park_keep_with_taint(prompt, reuse) else {
            return 0;
        };
        if self.engine.state_size_hint() < self.cache.park_disk_min {
            return 0;
        }
        let t0 = std::time::Instant::now();
        let tokens = self.cache.tokens.clone();
        let taint = self.cache.strict_taint_pos();
        let mut n = 0;
        if taint.is_none() && self.stream_session(&tokens) {
            n += 1;
        }
        // checkpoints of the dropped part: restore each (KV below it is unchanged) and stream it,
        // deepest first; the cache follows the engine down (consistent for the prepare below)
        for (pos, snap) in self.cache.take_points_above(keep, 2) {
            if taint.is_some_and(|t| pos > t) {
                continue;
            }
            if self.engine.restore(&snap).is_ok() {
                self.cache.tokens.truncate(pos);
                self.cache.epoch += 1;
                self.cache.low_water = self.cache.low_water.min(pos);
                self.cache.prompt_len = self.cache.prompt_len.min(pos);
                self.cache.clean = false;
                self.cache.clamp_taint_to(pos);
                if self.stream_session(&tokens[..pos]) {
                    n += 1;
                }
            }
        }
        if self.engine.n_past() != self.cache.tokens.len() {
            // a failed restore: start the request from the kept prefix's checkpoint
            let _ = self.cache.rewind_to(&mut self.engine, 0);
        }
        self.cache.skip_park_once = true;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        self.cache.stats.disk_parks += 1;
        self.cache.stats.disk_park_ms += ms;
        eprintln!("oxe-server: parked a session of {} tokens to the session cache ({n} entries) in {ms:.0} ms", tokens.len());
        n
    }

    /// Stream the engine's current state to the session cache as the entry for `tokens`
    /// (skipped below the store's minimum or when present). True when written.
    fn stream_session(&mut self, tokens: &[Token]) -> bool {
        if self.engine.state_id().is_none() {
            return false;
        }
        let Some(st) = self.sessions.as_mut() else {
            return false;
        };
        if tokens.len() < st.min_tokens || st.contains(tokens) {
            return false;
        }
        let eng = &mut self.engine;
        match st.save_stream(tokens, &mut |w| eng.save_state(w).map_err(|e| e.0)) {
            Ok(_) => true,
            Err(e) => {
                eprintln!("oxe-server: session cache: {e}");
                false
            }
        }
    }

    /// Shutdown (SIGTERM: unload, model switch): write the live session and every parked one
    /// to the session cache and wait for the writes. Besides each session's full state, its
    /// deepest query and turn checkpoints are written as entries of their own (state at that
    /// position, made by the engine: load/restore + save_state), so a prompt that diverges
    /// inside the session (a new user message re-renders the previous query) still resumes
    /// after a reload. Writes one entry at a time (bounded memory). Leaves the engine reset.
    /// Returns the number of entries written.
    pub fn persist_sessions(&mut self) -> usize {
        if self.engine.state_id().is_none() {
            return 0;
        }
        if self.sessions.is_none() {
            return 0;
        }
        let min = self.sessions.as_ref().unwrap().min_tokens;
        let mut n = 0;
        let mut streamed = 0;
        let mut put = |w: &mut Self, t: Vec<u32>, b: Vec<u8>| {
            let st = w.sessions.as_mut().unwrap();
            if t.len() >= min && !st.contains(&t) {
                st.save_async(t, b);
                st.flush();
                n += 1;
            }
        };
        let err = |e: crate::engine::EngineError| eprintln!("oxe-server: session cache: {}", e.0);
        // the live session: full state, then its checkpoints from the engine as it is
        // (LONG-CTX: streamed into the files, no full-state buffer in RAM)
        if self.cache.prompt_len >= self.cache.park_min.max(1) {
            let tokens = self.cache.tokens.clone();
            let taint = self.cache.strict_taint_pos();
            let points = self.cache.take_live_points();
            if taint.is_none() && self.stream_session(&tokens) {
                streamed += 1;
            }
            for (pos, s) in points {
                if pos < min || taint.is_some_and(|t| pos > t) {
                    continue;
                }
                match self.engine.restore(&s) {
                    Ok(()) => {
                        if self.stream_session(&tokens[..pos]) {
                            streamed += 1;
                        }
                    }
                    Err(e) => err(e),
                }
            }
        }
        // parked sessions: load each, then its checkpoints
        for (tokens, state, points) in self.cache.drain_parked() {
            let want: Vec<_> = points.into_iter().filter(|p| p.0 >= min).collect();
            if !want.is_empty() {
                match self.engine.load_state(&mut &state[..], tokens.len()) {
                    Ok(()) => {
                        for (pos, s) in want {
                            match self.engine.restore(&s) {
                                Ok(()) => {
                                    if self.stream_session(&tokens[..pos]) {
                                        streamed += 1;
                                    }
                                }
                                Err(e) => err(e),
                            }
                        }
                    }
                    Err(e) => err(e),
                }
            }
            put(self, tokens, state);
        }
        for (t, b) in std::mem::take(&mut self.cache.spilled) {
            put(self, t, b);
        }
        self.cache.reset(&mut self.engine);
        n + streamed
    }

    /// P2b preload: if a preloaded state waits in the engine, adopt it when `prompt` continues it
    /// (its chain and snapshot key match: the same check a disk lookup makes) so `prepare` sees it
    /// as the live session; otherwise drop it (reset). Returns the preload's ms when adopted.
    fn adopt_preloaded(&mut self, prompt: &[Token], cache_prompt: bool) -> Option<f64> {
        self.engine.state_id()?;
        let pre = self.preloaded.take()?;
        let st = self.states.as_ref();
        let pos = pre.plan.snap.pos;
        let ok = cache_prompt
            && self.cache.tokens.is_empty()
            && self.engine.n_past() == pos
            && pos < prompt.len()
            && st.is_some_and(|st| {
                let hs = crate::state_store::chain(&st.ident.hash, &prompt[..pos]);
                hs.len() >= pre.plan.blocks.len()
                    && pre.plan.blocks.iter().zip(&hs).all(|((h, _), x)| h == x)
                    && crate::state_store::snap_key(&st.ident.hash, &hs, prompt, pos)
                        == pre.plan.snap.key
            });
        if !ok {
            self.cache.reset(&mut self.engine);
            return None;
        }
        self.cache.adopt(&prompt[..pos], pre.plan.snap.clean);
        self.live_blocks = pre.plan.blocks.clone();
        self.cache.set_live_blocks_hex(&pre.plan.blocks);
        self.cache.low_water = pos;
        eprintln!(
            "oxe-server: state cache: the preloaded state ({pos} tokens) continues in this request"
        );
        Some(pre.ms)
    }

    /// P2b preload (`POST /state-cache/preload`): load the newest session's deepest snapshot (or
    /// the newest of `hint`'s sessions) into the idle engine, checking `cancel` between blocks.
    /// Whole snapshots only: a cancelled or failed preload leaves the engine reset. Never runs over
    /// a live conversation. Returns (status, position, ms).
    pub fn preload(
        &mut self,
        hint: Option<&str>,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> (&'static str, usize, f64) {
        if self.engine.state_id().is_none() {
            return ("off", 0, 0.0);
        }
        if !self.cache.tokens.is_empty() || self.preloaded.is_some() {
            return ("live", self.cache.tokens.len(), 0.0);
        }
        let Some(st) = self.states.as_mut() else {
            return ("off", 0, 0.0);
        };
        if st.budget == 0 {
            // budget 0: the disk tier is off (as in load_states), a preload reads nothing either
            return ("off", 0, 0.0);
        }
        let want = hint.map(crate::state_store::hint_hash);
        let Some(plan) = st.newest_plan(want.as_deref()) else {
            return ("none", 0, 0.0);
        };
        match st.load_cancellable(&mut self.engine, &plan, Some(cancel)) {
            Ok(ms) => {
                let pos = plan.snap.pos;
                eprintln!("oxe-server: state cache: preloaded {pos} tokens ({} blocks + {} snapshot) in {ms:.0} ms", plan.blocks.len(), plan.snap.class);
                self.preloaded = Some(Preloaded { plan, ms });
                ("done", pos, ms)
            }
            Err(e) => {
                self.engine.reset();
                if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                    eprintln!("oxe-server: state cache: preload cancelled by a request");
                    ("cancelled", 0, 0.0)
                } else {
                    eprintln!("oxe-server: {e}");
                    ("failed", 0, 0.0)
                }
            }
        }
    }

    /// H4: where the snapshot for the end of the last message `m` goes, without a new split: the
    /// deepest of (a) the prompt end `n` or `n-1` when `m` is there (the request stops there anyway),
    /// (b) the boundaries of this request's schedule in `(n_cached, m]` (ubatch grid points on the
    /// grid schedule, the message starts of the message schedule: the same floor rule as the turn
    /// checkpoints), (c) `n_cached` itself (the prefill starts there), (d) inside the reused prefix,
    /// an existing checkpoint. It must not lie before the last message's start (the deepest message
    /// start below `m`): such a point is not this message's. Err = the reason none is taken.
    #[expect(clippy::too_many_arguments)]
    fn snap_choice(
        &self,
        p: &GenParams,
        m: usize,
        n_cached: usize,
        n: usize,
        aligned: bool,
        splits: &[(usize, Option<u8>)],
        fold_tail: bool,
    ) -> Result<usize, &'static str> {
        let will_fold = fold_tail && n.saturating_sub(n_cached) >= 2;
        if m >= n || (!will_fold && m >= n - 1) {
            return Ok(m.min(n));
        }
        let lo = p
            .msg_starts
            .iter()
            .copied()
            .chain(p.first_user)
            .filter(|&x| x < m)
            .max()
            .unwrap_or(0);
        let pick = if m < n_cached {
            let c = self
                .cache
                .snapshot_positions()
                .into_iter()
                .filter(|&x| x >= lo && x <= m)
                .max();
            return c.filter(|&c| c > 0).ok_or("inside_reused_prefix");
        } else if self.msg_split {
            // every new message start is a split of the message schedule already
            splits
                .iter()
                .map(|x| x.0)
                .filter(|&x| x > n_cached && x <= m)
                .max()
        } else {
            let u = self.ubatch.max(1);
            grid_floor(if aligned { 0 } else { n_cached }, u, n_cached, m)
        };
        let c = pick.unwrap_or(n_cached);
        if c == 0 || c < lo {
            return Err("no_boundary_in_last_message");
        }
        Ok(c)
    }

    /// A checkpoint taken on the request path: its wall time joins `req_ckpt_ms` (`timings.ckpt_ms`).
    fn timed_checkpoint(&mut self, prio: u8, clean: bool) -> Result<(), GenError> {
        let t = Instant::now();
        let r = self.cache.checkpoint_with(&mut self.engine, prio, clean);
        self.req_ckpt_ms += t.elapsed().as_secs_f64() * 1e3;
        r?;
        Ok(())
    }

    /// Bring the engine to `prompt[..n-1]` (prefix cache, disk stores, grid checkpoints, cancel
    /// checks); returns n_cached. Used by `prefill_idle`.
    fn prefill_head(&mut self, prompt: &[Token], p: &GenParams) -> Result<usize, GenError> {
        self.prefill_prompt(prompt, p, false, None).map(|(n, _)| n)
    }

    /// Bring the engine through the prompt prefix (cache/disk restore, scheduled checkpoints,
    /// cancel checks). When `fold_tail` is true (default unless `OXE_STRICT_T1_TAIL=1`), folds
    /// `prompt[start..n]` into ONE single final batched `engine.prefill(chunk)` when `n - start >= 2`
    /// and `self.snap_chosen != Some(n - 1)`, returning `Some(logits)` and eliminating the separate
    /// `T=1` prompt tail pass. Exact prompt repeats reuse `(last_prompt_hash, last_prompt_len, last_logits)`.
    fn prefill_prompt(
        &mut self,
        prompt: &[Token],
        p: &GenParams,
        fold_tail: bool,
        mut telemetry: Option<&mut Turn<'static>>,
    ) -> Result<(usize, Option<Vec<f32>>), GenError> {
        match self.plan_prompt(prompt, p, fold_tail)? {
            PromptStart::Evaluate(mut plan) => {
                if let Some(turn) = telemetry.as_deref_mut() {
                    turn.set_cached(plan.cached);
                }
                let logits =
                    self.execute_prompt(prompt, p, fold_tail, &mut plan, telemetry, &mut |_| {
                        false
                    })?;
                Ok((plan.cached, logits))
            }
            PromptStart::Repeat(logits, cached) => {
                if let Some(turn) = telemetry {
                    turn.set_cached(cached);
                }
                Ok((cached, Some(logits)))
            }
        }
    }

    // An exact repeat already has logits and needs no plan.
    fn plan_prompt(
        &mut self,
        prompt: &[Token],
        p: &GenParams,
        fold_tail: bool,
    ) -> Result<PromptStart, GenError> {
        if let Some(st) = &self.states {
            self.cache.set_radix_identity(st.ident.hash.clone());
        }
        let reuse = taint_reuse(p.fast_mode);
        // Exact-prompt-repeat fast path when folded: reuse cached Token #1 logits directly
        // without re-evaluating the last token when the live state or a live checkpoint sits at `n`.
        if fold_tail && p.cache_prompt && !p.ephemeral {
            let t_resume = Instant::now();
            let repeat =
                self.cache
                    .try_exact_prompt_repeat_with_taint(&mut self.engine, prompt, reuse)?;
            let mut cached = prompt.len();
            let repeat = repeat.or_else(|| {
                if p.fast_mode != FastMode::Strict || p.snap_at.is_some() || p.cancelled() {
                    return None;
                }
                let (logits, evaluated) = self.engine.stitch_prompt(&self.cache, prompt)?;
                cached -= evaluated;
                self.cache.adopt(prompt, true);
                self.cache.record_last_prompt(prompt, &logits);
                self.live_blocks.clear();
                self.cache.last_src = "hypic";
                if let Some(scope) = p.sam_scope.as_ref() {
                    scope.observe_tokens(prompt);
                }
                Some(logits)
            });
            if let Some(logits) = repeat {
                let n = prompt.len();
                self.live_hint = p.session.clone();
                self.state_dirty = true;
                self.snaps_pending = true;
                self.req_ckpt_ms = 0.0;
                self.req_restore_ms = t_resume.elapsed().as_secs_f64() * 1e3;
                let src = match self.cache.last_src {
                    "live" => "live",
                    _ => "ram",
                };
                self.last_resume = (src, 0.0);
                self.last_preload_ms = None;
                self.progress_mark = n;
                self.last_first_user = p.first_user;
                self.snap_chosen = None;
                self.snap_why = None;
                if let Some(m) = p.snap_at {
                    if m >= n {
                        self.snap_chosen = Some(n);
                        if !self.cache.promote_snap(n) {
                            let clean = self.cache.clean;
                            self.timed_checkpoint(crate::cache::PRIO_SNAP, clean)?;
                        }
                    } else {
                        match self.snap_choice(p, m, n, n, self.cache.clean, &[], fold_tail) {
                            Ok(c) => {
                                self.snap_chosen = Some(c);
                                self.cache.promote_snap(c);
                            }
                            Err(why) => self.snap_why = Some(why),
                        }
                    }
                }
                return Ok(PromptStart::Repeat(logits, cached));
            }
        }
        let park_ms = self.park_to_states(prompt, p);
        self.live_hint = p.session.clone();
        self.state_dirty = true;
        self.snaps_pending = true;
        let t_resume = Instant::now();
        // the park write of the session being left is request-path time too
        self.req_ckpt_ms = park_ms;
        let unpark0 = self.cache.stats.unpark_ms;
        // P2b preload: the state the preload loaded is adopted when this prompt continues it
        let pre = self.adopt_preloaded(prompt, p.cache_prompt);
        if pre.is_some() {
            if let Some(scope) = p.sam_scope.as_ref() {
                scope.observe_tokens(&self.cache.tokens);
            }
        }
        if p.cache_prompt {
            self.park_large_with_taint(prompt, reuse);
        }
        // Unified Radix<->StateStore delta-block CoW: if `prepare_with_taint` would reset the live
        // engine to 0, check whether `StateStore` is about to restore a plan sharing live prefix
        // blocks. If so, park the outgoing session WITHOUT calling `eng.reset()` so
        // `load_cancellable_cow` skips the shared leading blocks in 0.00 ms!
        let mut deferred_reset = false;
        let mut pre_plan: Option<(Vec<RestoreSrc>, Option<crate::state_store::Plan>)> = None;
        let msg_split = self.msg_split;
        let pre_think = self.cache.max_pre > 0;
        let u = self.ubatch.max(1);
        let align = |limit| p.prefill_rewind(limit, prompt.len(), u, msg_split, pre_think);
        let mut n_cached = if p.cache_prompt && !p.ephemeral && !p.tool_starts.is_empty() {
            let ram = self.cache.ram_plan(
                &self.engine,
                prompt,
                reuse,
                align,
                Some((self.prefill_ms_per_token, &p.msg_starts)),
            );
            let plan = self.plan_restore_with_state(prompt, ram.pos(), Some((p, ram.restore_ms)));
            let disk = !plan.0.is_empty();
            pre_plan = Some(plan);
            if disk {
                self.cache.park_for_cow_restore(&mut self.engine)?;
                deferred_reset = true;
                0
            } else {
                self.cache.prepare_planned(&mut self.engine, ram)?
            }
        } else if p.cache_prompt
            && self.engine.kv_row_bytes() > 0
            && self.states.as_ref().is_some_and(|s| s.budget > 0)
            && self
                .cache
                .would_reset_live_with_taint(&self.engine, prompt, reuse)
        {
            let live_hex = self.cache.live_blocks_hex(self.engine.n_past());
            let (order, sp) = self.plan_restore_with_state(prompt, 0, None);
            let cow_shared = order.first() == Some(&RestoreSrc::State)
                && sp.as_ref().is_some_and(|pl| {
                    live_hex
                        .first()
                        .zip(pl.blocks.first())
                        .is_some_and(|(a, b)| a == b)
                });
            if cow_shared {
                self.cache.park_for_cow_restore(&mut self.engine)?;
                deferred_reset = true;
                pre_plan = Some((order, sp));
                0
            } else {
                self.cache.prepare_aligned(
                    &mut self.engine,
                    prompt,
                    p.cache_prompt,
                    reuse,
                    align,
                )?
            }
        } else {
            self.cache
                .prepare_aligned(&mut self.engine, prompt, p.cache_prompt, reuse, align)?
        };
        self.last_first_user = p.first_user;
        if pre.is_some() && n_cached > 0 {
            self.cache.last_src = "preload";
        }
        // the CACHE-PERFECT state store, the on-disk session cache, then the persistent prefix
        // store: a longer stored prefix than the in-memory cache offers
        let mut disk_ms = 0.0;
        if p.cache_prompt {
            let t = Instant::now();
            let n0 = n_cached;
            // ONE restore per request, chosen BEFORE the engine is touched (v0.1.2 gate, Qwen 82K:
            // the segmented store resumed 78,876 tokens in 1.9 s, then the legacy session cache
            // loaded 82,716 in 2.7 s on top). Every candidate (stay with what RAM gave, the
            // segmented store's deepest snapshot, the legacy session cache, the prefix store) is
            // priced as restore time + recompute of what is left; the cheapest one is restored. A
            // failed restore falls back to the next candidate.
            let (order, mut state_plan) = pre_plan
                .take()
                .unwrap_or_else(|| self.plan_restore_with_state(prompt, n_cached, None));
            for src in order {
                let before = n_cached;
                n_cached = match src {
                    RestoreSrc::State => self.load_states_with_plan(
                        prompt,
                        n_cached,
                        p.sam_scope.as_ref(),
                        state_plan.take(),
                    ),
                    RestoreSrc::Session => {
                        if deferred_reset {
                            self.cache.reset(&mut self.engine);
                            self.live_blocks.clear();
                            deferred_reset = false;
                        }
                        self.load_stored(true, prompt, n_cached, p.sam_scope.as_ref())
                    }
                    RestoreSrc::Prefix => {
                        if deferred_reset {
                            self.cache.reset(&mut self.engine);
                            self.live_blocks.clear();
                            deferred_reset = false;
                        }
                        self.load_stored(false, prompt, n_cached, p.sam_scope.as_ref())
                    }
                };
                self.restores += 1;
                if n_cached > before {
                    deferred_reset = false;
                    break; // restored: no second restore on top
                }
            }
            if deferred_reset {
                self.cache.reset(&mut self.engine);
                self.live_blocks.clear();
            }
            // A complete hit includes the projected target row. Keep explicit
            // snapshot requests on the normal split and promotion path.
            if !p.ephemeral && p.snap_at.is_none() && !p.cancelled() {
                let eligible = if fold_tail {
                    prompt
                } else {
                    &prompt[..prompt.len() - 1]
                };
                if let Some(hit) = self.engine.restore_prefix(eligible, n_cached)? {
                    n_cached = hit.tokens;
                    self.cache.adopt(&prompt[..n_cached], true);
                    self.live_blocks.clear();
                    self.cache.last_src = "store";
                    self.restores += 1;
                    if let Some(scope) = p.sam_scope.as_ref() {
                        scope.observe_tokens(&self.cache.tokens);
                    }
                    if n_cached == prompt.len() {
                        let logits = hit.logits.expect("full prefix includes logits");
                        self.cache.record_last_prompt(prompt, &logits);
                        self.req_restore_ms = t_resume.elapsed().as_secs_f64() * 1e3;
                        self.last_resume = ("disk", t.elapsed().as_secs_f64() * 1e3);
                        self.last_preload_ms = None;
                        self.progress_mark = n_cached;
                        self.snap_chosen = None;
                        self.snap_why = None;
                        return Ok(PromptStart::Repeat(logits, prompt.len()));
                    }
                }
            }
            if n_cached != n0 {
                disk_ms = t.elapsed().as_secs_f64() * 1e3;
            }
            self.spill_sessions();
        }
        // A strict prefix must also match the cold backend schedule. Check
        // once after all live, RAM and persistent candidates have resolved.
        if n_cached > 0 && !self.engine.can_extend_prefix(prompt.len()) {
            self.cache.reset(&mut self.engine);
            self.live_blocks.clear();
            n_cached = 0;
        }
        self.req_restore_ms = t_resume.elapsed().as_secs_f64() * 1e3;
        // P2b: resume_src (design sec. 7): where the reused prefix came from
        let src = if n_cached == 0 {
            "cold"
        } else {
            match self.cache.last_src {
                "live" => "live",
                "state" | "session" | "store" => "disk",
                "none" => "cold",
                _ => "ram", // parked, parked-checkpoint, checkpoint, preload
            }
        };
        let ms = match src {
            "disk" => disk_ms,
            "ram" => {
                self.cache.stats.unpark_ms - unpark0
                    + pre
                        .filter(|_| self.cache.last_src == "preload")
                        .map_or(0.0, |_| 0.0)
            }
            _ => 0.0,
        };
        self.last_resume = (src, ms);
        self.last_preload_ms = pre.filter(|_| self.cache.last_src == "preload");
        self.progress_mark = n_cached;
        let n = prompt.len();
        // checkpoint plan for the head prompt[n_cached..n-1] (see cache.rs)
        let (aligned, mut splits) = if self.msg_split {
            self.plan_messages(p, n_cached, n - 1, p.query_start)
        } else {
            self.plan_grid(p, n_cached, n)
        };
        // v0.1.3 / v0.5.5 exact pre-think checkpoint (both grid and message schedules): right
        // before the generation prompt's `<think>`, so a subsequent turn whose reasoning was
        // stripped resumes right after `<|im_start|>assistant\n` instead of re-prefilling from an
        // earlier message or grid boundary.
        {
            let ok = |x: usize| x > n_cached && x < n - 1;
            if let Some(pt) = p.pre_think.filter(|&x| ok(x) && self.cache.max_pre > 0) {
                splits.push((pt, Some(crate::cache::PRIO_PRETHINK)));
            }
        }
        // Skip short chat header splits before the first resident submission.
        // Strict resident graphs (macOS Metal) keep post-anchor message and
        // pre-think splits so anchor restores match the same CPU batch boundaries.
        // Separate turbo-only resident graphs (Linux SPIR-V) own the full cold
        // prompt in one submission and keep only the normal final checkpoint.
        if n_cached == 0 && fold_tail {
            if self.engine.strict_resident_prompt(n) {
                retain_resident_splits(&mut splits, |pos| self.engine.strict_resident_prompt(pos));
                // Raw token-array requests carry no message spans. Preserve
                // existing anchor schedules and the bounded turn-cache policy.
                if splits.is_empty()
                    && p.msg_starts.is_empty()
                    && p.first_user.is_none()
                    && p.cache_prompt
                    && !p.ephemeral
                    && self.turn_checkpoints > 0
                {
                    if let Some(pos) = self.engine.resident_checkpoint(n) {
                        splits.push((pos, Some(crate::cache::PRIO_TURN)));
                    }
                }
            } else if p.fast_mode.is_turbo() && self.engine.resident_prompt(n) {
                splits.clear();
            }
        }
        // v0.2.0 H4: the client's snapshot point. A hint never changes the arithmetic, so no split is
        // added off the request's own schedule: the point is the deepest boundary this request
        // processes on anyway, at or before the end of the last message (`p.snap_at`) and not before
        // that message's start; reported as `snap_pos`, none (with a reason) when no such boundary
        // exists. See `snap_choice`.
        self.snap_chosen = None;
        self.snap_why = None;
        if let Some(m) = p.snap_at {
            match self.snap_choice(p, m, n_cached, n, aligned, &splits, fold_tail) {
                Ok(c) if c == n_cached => {
                    self.snap_chosen = Some(c);
                    let clean = self.cache.clean;
                    self.timed_checkpoint(crate::cache::PRIO_SNAP, clean)?;
                }
                Ok(c) if c >= n - 1 => self.snap_chosen = Some(c), // taken at n-1 below / at n in generate_inner
                Ok(c) if c > n_cached => {
                    self.snap_chosen = Some(c);
                    splits.push((c, Some(crate::cache::PRIO_SNAP)));
                }
                Ok(c) => {
                    // inside the reused prefix: an existing checkpoint there takes the class
                    self.snap_chosen = Some(c);
                    self.cache.promote_snap(c);
                }
                Err(why) => self.snap_why = Some(why),
            }
        }
        splits.sort_by_key(|x| x.0);
        splits.dedup_by(|b, a| {
            if a.0 == b.0 {
                if b.1.map_or(0, |x| crate::cache::rank(x) + 1)
                    > a.1.map_or(0, |x| crate::cache::rank(x) + 1)
                {
                    a.1 = b.1;
                }
                true
            } else {
                false
            }
        });
        // cancel cuts (prefill_chunks): on the grid schedule the checkpoint grid `base + k*u`; on the
        // message schedule each segment's own start (segments start at message starts and the
        // engine chunks a call by `u` from its start), so a cut never moves a ubatch boundary
        let grid_base = if self.cache.clean && n_cached % u == 0 {
            0
        } else {
            n_cached
        };
        Ok(PromptStart::Evaluate(PrefillPlan {
            cached: n_cached,
            grid_base,
            segment_start: n_cached,
            aligned,
            off_grid: false,
            splits: splits.into_iter(),
        }))
    }

    fn execute_prompt(
        &mut self,
        prompt: &[Token],
        p: &GenParams,
        fold_tail: bool,
        plan: &mut PrefillPlan,
        mut telemetry: Option<&mut Turn<'static>>,
        pause: &mut impl FnMut(&mut Self) -> bool,
    ) -> Result<Option<Vec<f32>>, GenError> {
        let n = prompt.len();
        let u = self.ubatch.max(1);
        let msg_split = self.msg_split;
        let aligned = plan.aligned;
        let grid_base = plan.grid_base;
        // past an exact point off the lattice the state is no longer that of a cold grid prefill
        while let Some(&(pos, prio)) = plan.splits.as_slice().first() {
            let start = self.cache.tokens.len();
            let seg = &prompt[start..pos];
            let base = if msg_split {
                plan.segment_start
            } else {
                grid_base
            };
            if !seg.is_empty()
                && self.prefill_chunks(seg, base, u, n, (p, telemetry.as_deref_mut()), pause)?
            {
                return Ok(None);
            }
            let clean = aligned && !plan.off_grid && self.cache.strict_taint_pos().is_none();
            self.cache.clean = clean;
            if !msg_split && (pos.saturating_sub(grid_base)) % u != 0 {
                plan.off_grid = true;
            }
            plan.splits.next();
            plan.segment_start = pos;
            let Some(prio) = prio else { continue };
            self.timed_checkpoint(prio, clean)?;
            if prio == crate::cache::PRIO_ANCHOR
                && p.cache_prompt
                && clean
                && !p.ephemeral
                && self.cache.strict_taint_pos().is_none_or(|t| pos <= t)
            {
                if let Some(st) = self
                    .store
                    .as_mut()
                    .filter(|_| self.engine.state_id().is_some())
                {
                    if pos >= st.min_tokens && !st.contains(&prompt[..pos]) {
                        // FLASH-PREFIX-2: no state buffer while memory is short (checked BEFORE it is built)
                        let hint = self.engine.state_size_hint() as u64;
                        if let Err(why) = st.save_allowed(hint) {
                            eprintln!(
                                "oxe-server: prefix store: save of {pos} tokens skipped: {why}"
                            );
                        } else {
                            // v0.5.5: non-blocking PRIO_ANCHOR save via `save_async` so disk I/O +
                            // fsync never stall Token #1 TTFT; fall back to `save_stream` only for
                            // giant multi-GiB states (> 512 MiB) to keep RAM bounded.
                            const ASYNC_ANCHOR_MAX_BYTES: u64 = 512 << 20;
                            if hint <= ASYNC_ANCHOR_MAX_BYTES {
                                match self.engine.save_state_vec() {
                                    Ok(state) => st.save_async(prompt[..pos].to_vec(), state),
                                    Err(e) => eprintln!("oxe-server: prefix store: {}", e.0),
                                }
                            } else {
                                let eng = &mut self.engine;
                                if let Err(e) = st.save_stream(&prompt[..pos], &mut |w| {
                                    eng.save_state(w).map_err(|e| e.0)
                                }) {
                                    eprintln!("oxe-server: prefix store: {e}");
                                }
                            }
                        }
                    }
                }
            }
        }
        // Fold the final `T=1` prompt pass into the last batched prefill chunk when eligible
        // (`n - start >= 2`, not `OXE_STRICT_T1_TAIL=1`, and no client H4 snap pinned at `n - 1`).
        let start = self.cache.tokens.len();
        let base = if msg_split {
            plan.segment_start
        } else {
            grid_base
        };
        let can_fold = fold_tail
            && n.saturating_sub(plan.segment_start) >= 2
            && self.snap_chosen != Some(n - 1);
        if can_fold {
            let tail = &prompt[start..n];
            let Some((logits, last_len)) =
                self.prefill_chunks_logits(tail, base, u, n, (p, telemetry), pause)?
            else {
                return Ok(None);
            };
            let clean = aligned
                && !plan.off_grid
                && last_len >= 2
                && self.cache.strict_taint_pos().is_none();
            self.cache.clean = clean;
            self.cache.prompt_len = n;
            if self.cache.strict_taint_pos().is_none() {
                self.cache.record_last_prompt(prompt, &logits);
            } else if self.cache.fast_taint_pos.is_none() && self.cache.prefill_taint_pos.is_some()
            {
                self.cache.record_last_prompt_turbo(prompt, &logits);
            }
            let prio = if self.snap_chosen == Some(n) {
                crate::cache::PRIO_SNAP
            } else {
                crate::cache::PRIO_TAIL
            };
            self.timed_checkpoint(prio, clean)?;
            return Ok(Some(logits));
        }
        // Strict T=1 tail path (or n - start <= 1, or H4 snap at n - 1, or prefill_idle):
        // evaluate up to the last prompt token, checkpoint at len-1, then the last token.
        let head = &prompt[start..n - 1];
        if !head.is_empty() {
            if self.prefill_chunks(head, base, u, n, (p, telemetry), pause)? {
                return Ok(None);
            }
            let clean = aligned && !plan.off_grid && self.cache.strict_taint_pos().is_none();
            self.cache.clean = clean;
            // H4: the end of the last message is the prompt's last-but-one position (a 1-token opener)
            let prio = if self.snap_chosen == Some(n - 1) {
                crate::cache::PRIO_SNAP
            } else {
                crate::cache::PRIO_TAIL
            };
            self.timed_checkpoint(prio, clean)?;
        }
        Ok(None)
    }

    /// v0.1.3 (lane B item 3): this request is about to cut the live session back (its prompt does
    /// not continue it): put what of it is not on disk yet (blocks, head, RAM checkpoints worth
    /// keeping, at most `--state-snaps`) into the state store first, on the request path, so the
    /// parked session keeps its resume points (a post-reply write a request cut short, an idle
    /// gap too short for the checkpoints). Nothing to do after a complete post-reply write.
    ///
    /// Returns the wall time (ms) the write took on the request path (0 when nothing ran); the
    /// request reports it in `timings.ckpt_ms` (issue #584).
    fn park_to_states(&mut self, prompt: &[Token], p: &GenParams) -> f64 {
        if self.engine.state_id().is_none() {
            return 0.0;
        }
        if !self.park_write
            || !p.cache_prompt
            || !(self.state_dirty || self.snaps_pending)
            || self.engine.kv_row_bytes() == 0
        {
            return 0.0;
        }
        let Some(st) = self.states.as_ref() else {
            return 0.0;
        };
        let n = self.cache.tokens.len();
        if st.budget == 0 || n < st.min_tokens || self.preloaded.is_some() {
            return 0.0;
        }
        let lcp = self
            .cache
            .tokens
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count();
        let has_points_after = |start| {
            self.cache.checkpoints().iter().any(|&(pos, prio, _, _)| {
                pos > start
                    && pos >= crate::state_store::BLOCK
                    && pos < n
                    && snap_class(prio).is_some()
            })
        };
        if lcp >= n
            || (self.writing_head == Some((self.cache.epoch, n))
                && lcp > 0
                && self.cache.has_snapshot_at(lcp)
                && !has_points_after(lcp))
        {
            return 0.0;
        }
        let t0 = Instant::now();
        let live = self.live_hint.clone();
        if let Some(owner) = self.persist_owner.get().and_then(std::sync::Weak::upgrade) {
            if self.offlock && (self.park_pending || self.writing_head.is_some()) {
                let hs = crate::state_store::chain(&st.ident.hash, &self.cache.tokens);
                let key = crate::state_store::snap_key(&st.ident.hash, &hs, &self.cache.tokens, n);
                if st.staging_head(&key) && !has_points_after(0) {
                    return 0.0;
                }
            }
            // At most one park behind the serialized reply writer. Large
            // deltas and a full queue retain the streaming fallback.
            if !self.park_pending && !p.cancelled() {
                if let Some(staged) = self.stage_head(live.as_deref(), PersistMode::Reply, true) {
                    crate::service::spawn_park(owner, self, staged, live);
                    return ms_since(t0);
                }
            }
        }
        let r = self.persist(live.as_deref(), PersistMode::Reply, p.cancel.as_deref());
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        if r.head.is_some() || r.snaps > 0 {
            eprintln!("oxe-server: state cache: the session being left was written first ({}, {} snapshots) in {ms:.0} ms", r.line(), r.snaps);
        }
        ms
    }

    /// SX-2 idle re-prefill: prefill `hist` (the conversation in the form the next request will
    /// render it, cut before the next user message) while no request is running, up to the
    /// deepest ubatch-grid point of the request's own prefill (restore point + k*ubatch) at or
    /// below its end, where a grid checkpoint is taken. The next request continues from there
    /// with exactly the ubatch boundaries an on-demand prefill would use, so its state is
    /// bit-identical to the no-idle path (lossless); at most ubatch-1 tokens stay on the
    /// critical path. The raw session is parked by `prepare` as usual (a retry still finds it).
    /// Stops at a chunk boundary when `p.cancel` is raised (a request arrived). Returns the
    /// tokens newly evaluated.
    pub fn prefill_idle(&mut self, hist: &[Token], p: &GenParams) -> Result<usize, GenError> {
        let r = self.prefill_idle_inner(hist, p);
        self.engine.set_fast_mode(FastMode::Strict);
        if let Err(GenError::Engine(e)) = &r {
            // same as `generate`: a failed call may have left the engine ahead of the cache
            eprintln!(
                "oxe-server: engine error in idle re-prefill, sequence state dropped ({} tokens): {}",
                self.cache.tokens.len(),
                e.0
            );
            self.cache.reset(&mut self.engine);
        }
        r
    }

    fn prefill_idle_inner(&mut self, hist: &[Token], p: &GenParams) -> Result<usize, GenError> {
        /// Minimum uncached tokens worth running idle re-prefill for (v0.5.5: lowered from
        /// `> ubatch` = 4096 tokens so `<think>`-stripped turns actually re-prefill in the
        /// background; clamped by `ubatch` for tiny-ubatch tests).
        const IDLE_MIN_UNCACHED: usize = 64;
        // v0.5.19: never clobber a live `:turbo`-prefilled session during background strict idle
        // re-prefill (`:turbo -> :turbo` keeps 100% instant reuse; `:strict` / `:fast` still clamp
        // cleanly on demand via `prepare_with_taint`).
        // A fast expert prompt is also unsuitable for native idle
        // replay. It would discard the live prefix and refill R4.
        if self.cache.prefill_taint_pos.is_some()
            || self.cache.approximate_prompt()
            || self
                .cache
                .fast_taint_pos
                .is_some_and(|pos| pos < self.cache.prompt_len)
        {
            return Ok(0);
        }
        if hist.len() < 2 || hist.len() >= self.engine.n_ctx() {
            return Ok(0);
        }
        let u = self.ubatch.max(1);
        let min_gain = u.min(IDLE_MIN_UNCACHED);
        if self.msg_split {
            // Already resident in the live engine up to `hist.len()`: nothing to re-prefill.
            if self.cache.tokens.len() >= hist.len()
                && self.cache.tokens[..hist.len()] == hist[..]
                && self
                    .cache
                    .strict_taint_pos()
                    .is_none_or(|t| hist.len() <= t)
            {
                return Ok(0);
            }
            if self.cache.tokens.len() <= hist.len()
                && hist.starts_with(&self.cache.tokens)
                && hist.len() - self.cache.tokens.len() < min_gain
                && self.cache.strict_taint_pos().is_none()
            {
                return Ok(0);
            }
            let mut n0 = self.cache.prepare(&mut self.engine, hist, p.cache_prompt)?;
            if p.cache_prompt {
                n0 = self.load_stored(true, hist, n0, p.sam_scope.as_ref());
                n0 = self.load_stored(false, hist, n0, p.sam_scope.as_ref());
            }
            if hist.len().saturating_sub(n0) < min_gain {
                return Ok(0);
            }
            // Prefill `hist[n0..hist.len()]` along the exact message-boundary schedule so the next
            // turn continues from `hist.len()` (its next message start) with zero recompute and
            // bit-identical ubatch boundaries.
            let (canonical, splits) = self.plan_messages(p, n0, hist.len(), false);
            for (x, prio) in splits {
                let start = self.cache.tokens.len();
                let seg = &hist[start..x];
                if !seg.is_empty() {
                    self.prefill_chunks(seg, start, u, 0, (p, None), &mut |_| false)?;
                }
                self.cache.clean = canonical;
                if let Some(prio) = prio {
                    self.timed_checkpoint(prio, canonical)?;
                }
            }
            let start = self.cache.tokens.len();
            let tail = &hist[start..];
            if !tail.is_empty() {
                self.prefill_chunks(tail, start, u, 0, (p, None), &mut |_| false)?;
                self.cache.clean = canonical;
                self.timed_checkpoint(crate::cache::PRIO_TAIL, canonical)?;
            }
            return Ok(hist.len().saturating_sub(n0));
        }
        let mut n0 = self.cache.prepare(&mut self.engine, hist, p.cache_prompt)?;
        if p.cache_prompt {
            n0 = self.load_stored(true, hist, n0, p.sam_scope.as_ref());
            n0 = self.load_stored(false, hist, n0, p.sam_scope.as_ref());
        }
        // the lattice the request would prefill on: from the restore point (or 0 when aligned)
        let base = if self.cache.clean && n0 % u == 0 {
            0
        } else {
            n0
        };
        // the last grid point strictly inside `hist` (prefill_head needs g + 1 tokens): an exactly
        // aligned history used to give g == len and slice past the end (abort in release)
        let g = base + (hist.len() - 1).saturating_sub(base) / u * u;
        if g.saturating_sub(n0) < min_gain {
            return Ok(0); // too few uncached tokens to gain
        }
        // prefill_head stops at its prompt's len-1 and checkpoints there (a grid point)
        let n_cached = self.prefill_head(&hist[..g + 1], p)?;
        Ok(g - n_cached)
    }

    /// All choices are transient. No branch can become the next session's
    /// continuation, including on cancellation or a partially completed batch.
    pub(crate) fn generate_choices(
        &mut self,
        tok: &Tokenizer,
        prompt: &[Token],
        p: &GenParams,
        n: usize,
        enabled: bool,
        counters: &crate::batch::quantum::Counters,
    ) -> Result<Vec<GenResult>, GenError> {
        use crate::batch::quantum;
        use std::sync::atomic::Ordering;
        quantum::admit(&self.engine, prompt.len(), p, n)?;
        let params = quantum::params(p, n);
        if !enabled || p.fast_mode != FastMode::Strict || p.verify || p.token_heal {
            return params
                .iter()
                .map(|p| self.generate(tok, prompt, p, &mut |_| true))
                .collect();
        }
        let _qos = sched::CpuDmaLatencyGuard::acquire(sched::CpuDmaLatencyGuard::DEFAULT_US);
        let local = self.enter_ephemeral();
        let result = (|| {
            self.cache
                .prepare_mode(&mut self.engine, FastMode::Strict)?;
            self.admit_elastic(prompt.len(), p.n_predict)?;
            self.engine.set_cancel(p.cancel.clone());
            self.engine.set_fast_mode(FastMode::Strict);
            self.engine.set_sam_scope(None);
            let mut first = self.gen_begin(prompt, &params[0])?;
            if let Some(results) = quantum::try_batch(
                self,
                tok,
                prompt,
                &params,
                &first.logits,
                (first.prompt_ms, &mut first.telemetry),
                counters,
            )? {
                self.engine.finish_decode();
                first.telemetry.finish(&Timings {
                    cache_n: first.n_cached,
                    prompt_n: prompt.len() - first.n_cached,
                    prompt_ms: first.prompt_ms,
                    predicted_n: results
                        .iter()
                        .map(|result| result.timings.predicted_n)
                        .sum(),
                    predicted_ms: ms_since(first.t1),
                    ..Default::default()
                });
                return Ok(results);
            }
            // Recurrent snapshots rewind in place, while attention KV for
            // the prompt remains untouched by every appended suffix.
            let snapshot = self.engine.snapshot()?;
            let logits = first.logits.clone();
            let mut first = Some(first);
            let mut results = Vec::with_capacity(n);
            for p in &params {
                if p.cancelled() {
                    return Err(GenError::Cancelled);
                }
                let mut run = if let Some(run) = first.take() {
                    run
                } else {
                    self.engine.restore(&snapshot)?;
                    self.cache.adopt(prompt, false);
                    let started = Instant::now();
                    let mut turn = Turn::start(prompt.len(), started, p);
                    turn.set_cached(prompt.len());
                    self.begin_decode(
                        prompt,
                        p,
                        (started, 0., turn),
                        self.cache.stats.clone(),
                        prompt.len(),
                        Some(logits.clone()),
                    )?
                };
                self.gen_steps(tok, p, &mut run, &mut |_| true, &mut || false)?;
                results.push(self.gen_end(prompt, p, run)?);
            }
            Ok(results)
        })();
        self.engine.set_fast_mode(FastMode::Strict);
        self.engine.set_cancel(None);
        self.leave_ephemeral(local);
        if result.is_ok() {
            counters.requests.fetch_add(1, Ordering::Relaxed);
            counters.branches.fetch_add(n, Ordering::Relaxed);
            counters
                .saved
                .fetch_add((n - 1) * prompt.len(), Ordering::Relaxed);
        }
        result
    }

    /// Run one generation. `on_partial` returns false to cancel (client went away).
    ///
    /// An engine error (a failed prefill, decode, checkpoint or state load) can leave the engine
    /// ahead of the cache's token list: the failing call may have advanced its position over a
    /// chunk whose results are invalid (Flash: an expert read that failed twice or timed out).
    /// The state is then dropped (engine and cache reset; parked sessions stay), so a retry of
    /// the same prompt starts from an empty engine instead of continuing on the invalid chunk.
    /// A cancel is not an error: it leaves a consistent prefix (see `prefill_chunks`).
    pub fn generate(
        &mut self,
        tok: &Tokenizer,
        prompt: &[Token],
        p: &GenParams,
        on_partial: &mut dyn FnMut(Partial) -> bool,
    ) -> Result<GenResult, GenError> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let _activity = oxe_metal::InferenceActivity::begin();
        if self.shadow_fallback(tok, prompt, p) {
            let strict = GenParams {
                fast_mode: FastMode::Strict,
                ..p.clone()
            };
            return self.generate_once(tok, prompt, &strict, on_partial);
        }
        self.generate_once(tok, prompt, p, on_partial)
    }

    pub(crate) fn shadow_fallback(
        &mut self,
        tok: &Tokenizer,
        prompt: &[Token],
        p: &GenParams,
    ) -> bool {
        let n_ctx = self.engine.n_ctx();
        // Use the normal ephemeral lifecycle for both probes. No partial
        // output, cache writes or request sampler state cross this boundary.
        if p.fast_mode.is_fast() && !prompt.is_empty() && !p.verify && !p.exactness {
            if !self.shadow.stopped
                && self.cache.tokens.is_empty()
                && p.sampling.temperature == 0.
                && self.trace_logits.is_none()
                && self.engine.n_vocab() <= 262144
                && prompt.len() <= 128
                && prompt.len() + 4 < n_ctx
                && !p.cancelled()
                && self.shadow.due()
            {
                let mut probe = |mode: FastMode| {
                    let mut q = GenParams {
                        fast_mode: mode,
                        n_predict: 4,
                        n_probs: 1,
                        ephemeral: true,
                        cache_prompt: false,
                        spec_depth: if mode.is_fast() {
                            p.spec_depth
                        } else {
                            Some(0)
                        },
                        cancel: p.cancel.clone(),
                        ..Default::default()
                    };
                    q.sampling.temperature = 0.;
                    self.trace_logits = Some(Vec::new());
                    let result = self.generate_once(tok, prompt, &q, &mut |_| true);
                    let rows = self.trace_logits.take().unwrap_or_default();
                    result.map(|r| crate::shadow_strict::Probe {
                        tokens: r.tokens,
                        rows,
                        ms: r.timings.predicted_ms,
                    })
                };
                let pair = probe(FastMode::Strict).and_then(|a| probe(p.fast_mode).map(|b| (a, b)));

                if let Ok((a, b)) = pair {
                    self.shadow.observe(&a, &b);
                } else if !p.cancelled() {
                    self.shadow.stopped = true;
                }
            }
            return self.shadow.stopped;
        }
        false
    }
    fn generate_once(
        &mut self,
        tok: &Tokenizer,
        prompt: &[Token],
        p: &GenParams,
        on_partial: &mut dyn FnMut(Partial) -> bool,
    ) -> Result<GenResult, GenError> {
        let _qos = sched::CpuDmaLatencyGuard::acquire(sched::CpuDmaLatencyGuard::DEFAULT_US);
        let n_ctx = self.engine.n_ctx();
        if prompt.is_empty() {
            return Err(GenError::Engine(EngineError("empty prompt".into())));
        }
        if prompt.len() >= n_ctx {
            return Err(GenError::ExceedContext(prompt.len(), n_ctx));
        }
        p.check_exactness(prompt.len())
            .map_err(|e| GenError::Engine(EngineError(e.into())))?;
        let local = (p.ephemeral || p.verify || p.token_heal).then(|| self.enter_ephemeral());
        if let Err(err) = (|| -> Result<(), GenError> {
            self.cache.prepare_mode(&mut self.engine, p.fast_mode)?;
            self.admit_elastic(prompt.len(), p.n_predict)?;
            Ok(())
        })() {
            if let Some(held) = local {
                self.leave_ephemeral(held);
            }
            return Err(err);
        }
        p.note_progress(0, Some(prompt.len()));
        // F4: the engine may stop inside a prefill call on this flag; cleared again whatever happens
        self.engine.set_cancel(p.cancel.clone());
        // Prompt controls stay strict. Optional fast experts taint their own KV.
        self.engine.set_fast_mode(FastMode::Strict);
        if let Some(local) = local {
            self.engine.set_sam_scope(None);
            // nothing of the request may name or find a stored conversation
            let q = GenParams {
                ephemeral: true,
                cache_prompt: false,
                session: None,
                turn_kind: None,
                echo: None,
                snap_at: None,
                sam_scope: None,
                ..p.clone()
            };
            let r = self
                .generate_inner(tok, prompt, &q, on_partial)
                .and_then(|mut result| {
                    if q.verify {
                        if q.cancelled() {
                            return Err(GenError::Cancelled);
                        }
                        // Both runs start cold, inside the same ephemeral scope.
                        // Never emit replay deltas, persist its KV or reuse speculative rows.
                        self.cache.reset(&mut self.engine);
                        self.engine.set_fast_mode(FastMode::Strict);
                        let plain = GenParams {
                            spec_depth: Some(0),
                            progress: None,
                            n_probs: 0,
                            ..q
                        };
                        let reference = self.generate_inner(tok, prompt, &plain, &mut |_| true)?;
                        result.timings.exactness_verified = Some(
                            result.tokens == reference.tokens
                                && result.timings.exactness_sha256.is_some()
                                && result.timings.exactness_sha256
                                    == reference.timings.exactness_sha256,
                        );
                    }
                    Ok(result)
                });
            self.engine.set_fast_mode(FastMode::Strict);
            self.engine.set_sam_scope(None);
            self.engine.set_cancel(None);
            // whatever happened (an engine error too), its state is dropped here
            self.leave_ephemeral(local);
            return r;
        }
        self.engine.set_sam_scope(p.sam_scope.clone());
        let r = self.generate_inner(tok, prompt, p, on_partial);
        self.engine.set_fast_mode(FastMode::Strict);
        self.engine.set_sam_scope(None);
        self.engine.set_cancel(None);
        if let Err(GenError::Engine(e)) = &r {
            eprintln!(
                "oxe-server: engine error, sequence state dropped ({} tokens): {}",
                self.cache.tokens.len(),
                e.0
            );
            self.cache.reset(&mut self.engine);
        }
        r
    }

    /// Fair slicing (`fair.rs`): [`Worker::generate`] in slices. Starts the generation (checks,
    /// prefill, the loop's state); [`Worker::generate_slice`] then decodes. Same invariants as
    /// `generate`: the engine's cancel flag is cleared on every exit (an error here, the end or a
    /// suspension of a slice), an engine error drops the sequence state. Ephemeral (LAN share)
    /// requests are not sliced (they hold the local session aside themselves): use `generate`.
    pub fn generate_start(
        &mut self,
        prompt: &[Token],
        p: &GenParams,
    ) -> Result<SlicedRun<E::Snapshot>, GenError> {
        self.start_fair(prompt, p, || false)
    }

    pub(crate) fn start_fair(
        &mut self,
        prompt: &[Token],
        p: &GenParams,
        want: impl FnMut() -> bool,
    ) -> Result<SlicedRun<E::Snapshot>, GenError> {
        let qos = sched::CpuDmaLatencyGuard::acquire(sched::CpuDmaLatencyGuard::DEFAULT_US);
        let n_ctx = self.engine.n_ctx();
        if prompt.is_empty() {
            return Err(GenError::Engine(EngineError("empty prompt".into())));
        }
        if prompt.len() >= n_ctx {
            return Err(GenError::ExceedContext(prompt.len(), n_ctx));
        }
        if p.ephemeral || p.verify || p.token_heal {
            return Err(GenError::Engine(EngineError(
                "ephemeral, verification and token healing requests cannot be sliced".into(),
            )));
        }
        p.check_exactness(prompt.len())
            .map_err(|e| GenError::Engine(EngineError(e.into())))?;
        self.cache.prepare_mode(&mut self.engine, p.fast_mode)?;
        self.admit_elastic(prompt.len(), p.n_predict)?;
        p.note_progress(0, Some(prompt.len()));
        self.engine.set_cancel(p.cancel.clone());
        self.engine.set_fast_mode(FastMode::Strict);
        self.engine.set_sam_scope(p.sam_scope.clone());
        let mut sr = SlicedRun {
            first_qos: Some(qos),
            prefill: None,
            run: None,
            held: None,
        };
        self.advance_prefill(prompt, p, &mut sr, want)?;
        Ok(sr)
    }

    pub(crate) fn advance_prefill(
        &mut self,
        prompt: &[Token],
        p: &GenParams,
        sr: &mut SlicedRun<E::Snapshot>,
        mut want: impl FnMut() -> bool,
    ) -> Result<(), GenError> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let _activity = oxe_metal::InferenceActivity::begin();
        let _qos = sr
            .held
            .is_some()
            .then(|| sched::CpuDmaLatencyGuard::acquire(sched::CpuDmaLatencyGuard::DEFAULT_US));
        let fold = !self.strict_t1_tail;
        let (mut plan, started, stats, yields, wait_ms, mut turn) =
            if let Some(mut pf) = sr.prefill.take() {
                let held = sr.held.take().expect("paused prefill");
                pf.wait_ms += ms_since(held.at);
                self.resume_session(&mut pf.stats, held, p.fast_mode)
                    .map_err(|e| self.gen_failed(e))?;
                self.engine.resume_request(prompt.len(), p.n_predict);
                self.engine.set_cancel(p.cancel.clone());
                self.engine.set_fast_mode(FastMode::Strict);
                self.engine.set_sam_scope(p.sam_scope.clone());
                self.snap_chosen = pf.snap;
                self.snap_why = pf.why;
                self.cache.last_src = pf.source;
                self.last_resume = pf.resume;
                self.last_preload_ms = pf.preload;
                self.req_restore_ms = pf.restore_ms;
                self.req_ckpt_ms = pf.ckpt_ms;
                (
                    pf.plan,
                    pf.started,
                    pf.stats,
                    pf.yields,
                    pf.wait_ms,
                    pf.telemetry,
                )
            } else {
                let started = Instant::now();
                let mut turn = Turn::start(prompt.len(), started, p);
                let stats = self.cache.stats.clone();
                match self
                    .plan_prompt(prompt, p, fold)
                    .map_err(|e| self.gen_failed(e))?
                {
                    PromptStart::Repeat(logits, cached) => {
                        turn.set_cached(cached);
                        sr.run = Some(
                            self.begin_decode(
                                prompt,
                                p,
                                (started, 0.0, turn),
                                stats,
                                cached,
                                Some(logits),
                            )
                            .map_err(|e| self.gen_failed(e))?,
                        );
                        return Ok(());
                    }
                    PromptStart::Evaluate(plan) => {
                        turn.set_cached(plan.cached);
                        (plan, started, stats, 0, 0.0, turn)
                    }
                }
            };
        turn.set_wait_ms(wait_ms);
        // Always complete at least one original engine submission per turn.
        let initial = self.cache.tokens.len();
        let mut enabled = true;
        let logits = self
            .execute_prompt(prompt, p, fold, &mut plan, Some(&mut turn), &mut |w| {
                if enabled && w.cache.tokens.len() > initial && want() {
                    enabled = false;
                    if w.can_hold() {
                        sr.held = w.suspend_session();
                    }
                }
                sr.held.is_some()
            })
            .map_err(|e| self.gen_failed(e))?;
        if sr.held.is_some() {
            sr.first_qos = None;
            sr.prefill = Some(PrefillRun {
                telemetry: turn,
                plan,
                started,
                stats,
                yields: yields + 1,
                wait_ms,
                snap: self.snap_chosen,
                why: self.snap_why,
                source: self.cache.last_src,
                resume: self.last_resume,
                preload: self.last_preload_ms,
                restore_ms: self.req_restore_ms,
                ckpt_ms: self.req_ckpt_ms,
            });
        } else {
            let mut run = self
                .begin_decode(
                    prompt,
                    p,
                    (started, wait_ms, turn),
                    stats,
                    plan.cached,
                    logits,
                )
                .map_err(|e| self.gen_failed(e))?;
            run.fair_yields = yields;
            sr.run = Some(run);
        }
        Ok(())
    }

    /// Decode one slice of a [`Worker::generate_start`]ed generation: resume it first when it is
    /// suspended (the live session, if any, is put away as a session switch does), then decode
    /// until it ends (`Some(result)`) or `want_yield` asks for the engine at a yield point (see
    /// `gen_steps`) and the whole session could be held aside (`None`: suspended; call again to
    /// continue). A run whose state cannot be held (no park budget, too large, or other suspended
    /// runs already hold that RAM) does not yield: it decodes on, exact.
    pub fn generate_slice(
        &mut self,
        tok: &Tokenizer,
        prompt: &[Token],
        p: &GenParams,
        sr: &mut SlicedRun<E::Snapshot>,
        on_partial: &mut dyn FnMut(Partial) -> bool,
        want_yield: &mut dyn FnMut() -> bool,
    ) -> Result<Option<GenResult>, GenError> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let _activity = oxe_metal::InferenceActivity::begin();
        let _qos = sr.first_qos.take().unwrap_or_else(|| {
            sched::CpuDmaLatencyGuard::acquire(sched::CpuDmaLatencyGuard::DEFAULT_US)
        });
        let Some(mut run) = sr.run.take() else {
            return Err(GenError::Engine(EngineError(
                "generation already finished".into(),
            )));
        };
        if let Some(s) = sr.held.take() {
            if let Err(e) = self.resume(prompt.len(), p, &mut run, s) {
                return Err(self.gen_failed(e));
            }
        }
        loop {
            // Defer state sizing and identity (which can allocate) until a peer
            // actually needs the slot. Recheck the live size at that boundary.
            let can = !run.no_yield && self.cache.park_budget > 0;
            let done =
                match self.gen_steps(tok, p, &mut run, on_partial, &mut || can && want_yield()) {
                    Ok(d) => d,
                    Err(e) => return Err(self.gen_failed(e)),
                };
            if done {
                let r = self.gen_end(prompt, p, run);
                self.engine.set_fast_mode(FastMode::Strict);
                self.engine.set_sam_scope(None);
                self.engine.set_cancel(None);
                return r.map(Some).map_err(|e| self.gen_failed(e));
            }
            // the session grew during the slice: the budget is checked again on what is held now
            // (the size the engine reports for its state, as every park trusts it)
            if !self.can_hold() {
                run.no_yield = true;
                continue;
            }
            match self.suspend(&mut run) {
                Some(s) => {
                    sr.held = Some(s);
                    sr.run = Some(run);
                    return Ok(None);
                }
                // the state could not be copied (the engine said why): no more yields, exact
                None => run.no_yield = true,
            }
        }
    }

    /// A suspended generation that will not continue (its client left, SIGTERM): its session
    /// joins the parked sessions in RAM (budget permitting) like the consistent prefix a cancel
    /// leaves live, so the next turn of that conversation can reuse it.
    pub fn generate_abort(&mut self, sr: SlicedRun<E::Snapshot>) {
        if let Some(s) = sr.held {
            self.held_bytes = self.held_bytes.saturating_sub(s.bytes);
            self.cache.reserved = self.held_bytes;
            if let Some(h) = s.local.held {
                self.cache.park_held(h);
            }
        }
    }

    /// generate()'s exit rule for an error: the cancel flag cleared; an engine error drops the
    /// sequence state (engine and cache reset), a cancel keeps its consistent prefix.
    fn gen_failed(&mut self, e: GenError) -> GenError {
        self.engine.set_fast_mode(FastMode::Strict);
        self.engine.set_sam_scope(None);
        self.engine.set_cancel(None);
        if let GenError::Engine(x) = &e {
            eprintln!(
                "oxe-server: engine error, sequence state dropped ({} tokens): {}",
                self.cache.tokens.len(),
                x.0
            );
            self.cache.reset(&mut self.engine);
        }
        e
    }

    /// Whether the live session could be held aside now (the conditions of `hold_live`, with the
    /// sessions other suspended runs hold counted against the same park budget).
    fn can_hold(&self) -> bool {
        let b = self.cache.park_budget;
        // one budget: what the suspended runs already hold + this session's state copy + its live
        // checkpoints (they move with it); the parked sessions give way (`make_room` in `suspend`)
        let need = self
            .engine
            .state_size_hint()
            .saturating_add(self.cache.live_snap_bytes());
        b > 0 && self.engine.state_id().is_some() && self.held_bytes.saturating_add(need) <= b
    }

    /// Take the live session (this run's) out whole, with the worker fields that describe it, and
    /// leave an empty engine. On failure the live session stays in place.
    fn suspend(&mut self, run: &mut GenRun) -> Option<Suspended<E::Snapshot>> {
        let t = Instant::now();
        let s = self.suspend_session()?;
        let c = self.engine.spec_counters();
        run.draft_acc.0 += c.0.saturating_sub(run.spec0.0);
        run.draft_acc.1 += c.1.saturating_sub(run.spec0.1);
        run.fair_yields += 1;
        run.switch_ms = t.elapsed().as_secs_f64() * 1e3;
        Some(s)
    }

    fn suspend_session(&mut self) -> Option<Suspended<E::Snapshot>> {
        let held = self.cache.hold_for_slice(&mut self.engine)?;
        let bytes = held.bytes();
        self.held_bytes += bytes;
        // the held session counts against the park budget: parked sessions make room for it
        self.cache.reserved = self.held_bytes;
        self.cache.make_room();
        let local = HeldLocal {
            mode: self.cache.request_mode,
            held: Some(held),
            live_blocks: std::mem::take(&mut self.live_blocks),
            progress_mark: self.progress_mark,
            state_dirty: self.state_dirty,
            snaps_pending: self.snaps_pending,
            last_first_user: self.last_first_user,
            live_hint: self.live_hint.take(),
        };
        let persisted_head = self.persisted_head.take();
        self.cache.reset(&mut self.engine);
        self.progress_mark = 0;
        self.state_dirty = false;
        self.snaps_pending = false;
        self.last_first_user = None;
        self.engine.set_fast_mode(FastMode::Strict);
        self.engine.set_sam_scope(None);
        self.engine.set_cancel(None);
        Some(Suspended {
            local,
            persisted_head,
            at: Instant::now(),
            stats: self.cache.stats.clone(),
            bytes,
        })
    }

    fn resume_session(
        &mut self,
        stats0: &mut crate::cache::CacheStats,
        s: Suspended<E::Snapshot>,
        mode: FastMode,
    ) -> Result<(), GenError> {
        self.held_bytes = self.held_bytes.saturating_sub(s.bytes);
        self.cache.reserved = self.held_bytes;
        // the cache's park counters moved for other requests meanwhile: not this one's
        let now = &self.cache.stats;
        stats0.parks += now.parks - s.stats.parks;
        stats0.unparks += now.unparks - s.stats.unparks;
        stats0.snapshot_zstd_stored += now.snapshot_zstd_stored - s.stats.snapshot_zstd_stored;
        stats0.snapshot_zstd_raw_bytes +=
            now.snapshot_zstd_raw_bytes - s.stats.snapshot_zstd_raw_bytes;
        stats0.snapshot_zstd_compressed_bytes +=
            now.snapshot_zstd_compressed_bytes - s.stats.snapshot_zstd_compressed_bytes;
        stats0.snapshot_zstd_restores +=
            now.snapshot_zstd_restores - s.stats.snapshot_zstd_restores;
        stats0.park_evictions += now.park_evictions - s.stats.park_evictions;
        stats0.park_ms += now.park_ms - s.stats.park_ms;
        stats0.unpark_ms += now.unpark_ms - s.stats.unpark_ms;
        if !self.cache.tokens.is_empty() {
            let local = GenParams {
                cache_prompt: true,
                ..Default::default()
            };
            let _ = self.park_to_states(&[], &local);
            self.cache.park_whole(&mut self.engine)?;
            self.cache.reset(&mut self.engine);
        }
        // Restore the suspended request's prefill identity after parking
        // the intervening request and before replaying any of its state.
        self.cache.prepare_mode(&mut self.engine, mode)?;
        // nothing a preload put into the engine survives the load below
        self.preloaded = None;
        let mut l = s.local;
        let h = l.held.take().expect("a suspended run holds its session");
        let n = h.len();
        if self.cache.restore_held(&mut self.engine, h)? != n {
            return Err(GenError::Engine(EngineError(
                "a suspended generation could not be loaded back".into(),
            )));
        }
        self.live_blocks = l.live_blocks;
        self.progress_mark = l.progress_mark;
        self.state_dirty = l.state_dirty;
        self.snaps_pending = l.snaps_pending;
        self.last_first_user = l.last_first_user;
        self.live_hint = l.live_hint;
        self.persisted_head = s.persisted_head;
        Ok(())
    }

    /// Bring a suspended run back: whatever is live now is put away as a session switch does (its
    /// unwritten state to the state store, then the whole session to the RAM park), the held
    /// session is loaded back bit for bit with its worker fields, the engine gets the request's
    /// cancel flag and the MTP depth is set again at the next verify.
    fn resume(
        &mut self,
        prompt_len: usize,
        p: &GenParams,
        run: &mut GenRun,
        s: Suspended<E::Snapshot>,
    ) -> Result<(), GenError> {
        let t = Instant::now();
        run.fair_wait_ms += t.duration_since(s.at).as_secs_f64() * 1e3;
        self.resume_session(&mut run.stats0, s, p.fast_mode)?;
        // the worker's view of "the last request" is this one again
        self.snap_chosen = run.snap_chosen;
        self.snap_why = run.snap_why;
        self.last_resume = run.last_resume;
        self.last_preload_ms = run.last_preload_ms;
        self.engine.resume_request(prompt_len, p.n_predict);
        self.req_restore_ms = run.restore_ms;
        self.req_ckpt_ms = run.ckpt_ms;
        self.engine.set_cancel(p.cancel.clone());
        self.engine.set_sam_scope(if p.ephemeral {
            None
        } else {
            p.sam_scope.clone()
        });
        run.cur_depth = usize::MAX;
        run.spec0 = self.engine.spec_counters();
        run.switch_ms += t.elapsed().as_secs_f64() * 1e3;
        run.tk = Instant::now();
        Ok(())
    }

    /// LAN share, before an ephemeral request: the local live session is taken out of the engine
    /// whole (RAM copy, within the park budget; the parked sessions are not touched) and comes back
    /// after it. When it cannot be held, its unwritten state goes to the state store first (the park
    /// write a session switch makes; local content only). The ephemeral request then starts from an
    /// empty engine (`cache_prompt` off: no lookup anywhere).
    fn enter_ephemeral(&mut self) -> Option<HeldLocal<E::Snapshot>> {
        if self.cache.tokens.is_empty() {
            return None;
        }
        // A held snapshot is a copy. Clear the original before prepare_mode
        // can park it under a different prompt policy.
        let held = self.cache.hold_live(&mut self.engine);
        if held.is_none() {
            let local = GenParams {
                cache_prompt: true,
                ..Default::default()
            };
            let _ = self.park_to_states(&[], &local);
        }
        self.cache.reset(&mut self.engine);
        held.as_ref()?;
        Some(HeldLocal {
            mode: self.cache.request_mode,
            held,
            live_blocks: std::mem::take(&mut self.live_blocks),
            progress_mark: self.progress_mark,
            state_dirty: self.state_dirty,
            snaps_pending: self.snaps_pending,
            last_first_user: self.last_first_user,
            live_hint: self.live_hint.clone(),
        })
    }

    /// LAN share, after an ephemeral request (also after an error or a cancel): its state is dropped
    /// (engine and cache reset: nothing of it to write, resume from or match a prefix against) and
    /// the held local session, if any, is live again exactly as it was.
    fn leave_ephemeral(&mut self, local: Option<HeldLocal<E::Snapshot>>) {
        self.cache.reset(&mut self.engine);
        self.live_blocks.clear();
        self.progress_mark = 0;
        self.state_dirty = false;
        self.snaps_pending = false;
        self.last_first_user = None;
        let Some(mut l) = local else { return };
        let Some(h) = l.held.take() else { return };
        let restored = self
            .cache
            .prepare_mode(&mut self.engine, l.mode)
            .and_then(|()| self.cache.restore_held(&mut self.engine, h));
        match restored {
            Ok(n) if n > 0 => {
                self.live_blocks = l.live_blocks;
                self.progress_mark = l.progress_mark;
                self.state_dirty = l.state_dirty;
                self.snaps_pending = l.snaps_pending;
                self.last_first_user = l.last_first_user;
                self.live_hint = l.live_hint;
            }
            Ok(_) => {}
            Err(e) => {
                eprintln!("oxe-server: the local session could not be restored after a shared request: {}", e.0);
                self.cache.reset(&mut self.engine);
            }
        }
    }

    /// One generation: [`Worker::gen_begin`] (prefill, sampler set-up), [`Worker::gen_steps`] (the
    /// decode loop, never yielding here) and [`Worker::gen_end`] (final checkpoint, ledger, result).
    fn generate_inner(
        &mut self,
        tok: &Tokenizer,
        prompt: &[Token],
        p: &GenParams,
        on_partial: &mut dyn FnMut(Partial) -> bool,
    ) -> Result<GenResult, GenError> {
        let candidates = if p.token_heal && prompt.len() > 1 && p.n_predict != 0 {
            if p.json_schema.is_some() || p.forced_tool.is_some() || p.thinking_budget.is_some() {
                return Err(GenError::Engine(EngineError(
                    "token healing conflicts with forced output".into(),
                )));
            }
            tok.healing_candidates(prompt[prompt.len() - 1])
        } else {
            Vec::new()
        };
        let submitted_prompt = prompt.len();
        let healing = tok.healing_plan(prompt, &candidates);
        let prompt = healing
            .as_ref()
            .map_or(prompt, |h| &prompt[..h.prefill_tokens]);
        let mut run = self.gen_begin(prompt, p)?;
        if let Some(h) = healing {
            let mut masked = vec![0.; run.logits.len()];
            h.constrain(&run.logits, &mut masked)
                .ok_or_else(|| GenError::Engine(EngineError("no viable boundary token".into())))?;
            run.logits = masked;
            let bytes = candidates[0].bytes;
            // A partial scalar can span several prompt pieces. At most
            // three bytes precede the missing final continuation byte.
            let mut tail: Vec<_> = bytes
                .iter()
                .rev()
                .copied()
                .chain(
                    prompt
                        .iter()
                        .rev()
                        .flat_map(|&id| tok.piece(id, false).into_iter().rev()),
                )
                .take(3)
                .collect();
            tail.reverse();
            let seed = &tail[tokenizer::utf8_valid_prefix(&tail)..];
            run.seeded_tail = seed.len();
            run.dec.push(seed);
            run.heal_prefix = Some(bytes.to_vec());
        }
        let done = self.gen_steps(tok, p, &mut run, on_partial, &mut || false)?;
        debug_assert!(done, "a loop that may not yield runs to its end");
        let mut res = self.gen_end(prompt, p, run)?;
        res.n_prompt = submitted_prompt;
        Ok(res)
    }

    /// Everything before the decode loop: the prompt into the engine (cache restore, prefill,
    /// checkpoints), the last prompt token's logits, and the loop's state.
    fn gen_begin(&mut self, prompt: &[Token], p: &GenParams) -> Result<GenRun, GenError> {
        let t0 = Instant::now();
        let stats0 = self.cache.stats.clone();
        let fold_tail = !self.strict_t1_tail;
        let mut turn = Turn::start(prompt.len(), t0, p);
        let (n_cached, folded_logits) =
            self.prefill_prompt(prompt, p, fold_tail, Some(&mut turn))?;
        self.begin_decode(prompt, p, (t0, 0.0, turn), stats0, n_cached, folded_logits)
    }

    fn begin_decode(
        &mut self,
        prompt: &[Token],
        p: &GenParams,
        (t0, prefill_wait_ms, mut turn): (Instant, f64, Turn<'static>),
        stats0: crate::cache::CacheStats,
        n_cached: usize,
        folded_logits: Option<Vec<f32>>,
    ) -> Result<GenRun, GenError> {
        crate::routing::decoding_mode(p.fast_mode);
        self.state_dirty = true;
        self.snaps_pending = true;
        let n = prompt.len();
        let logits = if let Some(logits) = folded_logits {
            logits
        } else {
            let last = &prompt[n - 1..];
            let fast_experts = self.engine.prepare_fast_experts(p.fast_mode)?;
            let logits = self.engine.prefill(last)?.to_vec();
            turn.prefill.chunk(self.engine.prefill_team_width(1, 0));
            if fast_experts {
                if p.fast_mode.is_turbo() {
                    self.cache.mark_prefill_taint(n - 1)
                } else {
                    self.cache.mark_fast_taint(n - 1)
                }
            }
            self.cache.appended(last);
            if p.cache_prompt && !p.ephemeral && self.cache.strict_taint_pos().is_none() {
                self.engine.checkpoint_prefix(true);
            }
            self.cache.prompt_len = n;
            // a single token goes through the decode step, not the batched prefill
            self.cache.clean = false;
            if self.cache.strict_taint_pos().is_none() {
                self.cache.record_last_prompt(prompt, &logits);
            } else if self.cache.fast_taint_pos.is_none() && self.cache.prefill_taint_pos.is_some()
            {
                self.cache.record_last_prompt_turbo(prompt, &logits);
            }
            // H4 at the prompt end (an H6 prefill, a prompt without a generation opener, /completion):
            // the state now, before anything is decoded
            if self.snap_chosen == Some(n) {
                self.timed_checkpoint(crate::cache::PRIO_SNAP, false)?;
            }
            logits
        };
        if p.cache_prompt
            && !p.ephemeral
            && self.cache.strict_taint_pos().is_none()
            && self.engine.hot_enabled()
        {
            self.engine.capture_hot()?;
        }
        let prompt_ms = t0.elapsed().as_secs_f64() * 1e3 - prefill_wait_ms;
        let fresh = n.saturating_sub(n_cached);
        if !p.ephemeral && fresh >= 256 {
            let sample = (prompt_ms - self.req_restore_ms) / fresh as f64;
            if sample > 0.0 {
                self.prefill_ms_per_token = self.prefill_ms_per_token * 0.75 + sample * 0.25;
            }
        }
        // v0.2.0 H6 (`max_tokens: 0`): prefill only. The prompt is in the state (and checkpointed at
        // the end below); nothing is sampled or decoded, no token is generated, the reply is empty
        // with stop = length (the limit of 0 tokens).
        let prefill_only = p.n_predict == 0;

        let t1 = Instant::now();
        turn.finish_prefill(prompt_ms, !prefill_only);
        let spec0 = self.engine.spec_counters();
        // MTP speculation: rows the engine already computed for tokens it appended
        // speculatively, consumed one by one as the loop reaches them (greedy; sampled too with
        // --mtp-sampled: the sampler draws from each row as without speculation)
        let greedy = p.sampling.temperature <= 0.0;
        let has_json_schema = p.json_schema.is_some();
        let spec_ok = (greedy || self.mtp_sampled) && !has_json_schema;
        // greedy fast path: nothing reads the logits row (no n_probs), so take the engine's own
        // argmax (same lowest-id tie-break as sampling::argmax) instead of copying the row
        // and scanning it again
        // OXE_SERVER_LEGACY=1 (A/B diagnostic only): the pre-fast-path loop (row copy + host argmax)
        let legacy = self.diag.legacy;
        // Adjusted rows require the sampler, even for greedy decoding.
        let fast =
            greedy && p.n_probs == 0 && !legacy && !p.sampling.adjusts_logits() && !has_json_schema;
        // speculation depth for this request (MTP auto-tune): see [`GenRun::depth_at`]
        let max_d = self.engine.spec_max_depth();
        // OXE_TIMING_DIAG=1: per-request split of the decode loop (ms): engine calls, logits
        // copies, sampler, text (piece, UTF-8, stop strings), emit (on_partial: JSON + SSE send)
        let diag = self.diag.timing;
        let dg = DiagSplit {
            warmup: self.diag.timing_warmup,
            ..Default::default()
        };
        let triple = if fast
            && max_d > 0
            && (p.n_predict < 0 || p.n_predict >= 32)
            && self.engine.triple_capable()
        {
            model::triple::Lookahead::new(prompt)
        } else {
            None
        };
        let audit = fast
            && !p.fast_mode.is_fast()
            && std::env::var("OXE_TRIPLE_AUDIT").as_deref() == Ok("1");
        // Argmax-only engines discard the score. Request verified rows as for
        // logprobs, retaining speculation and consuming rows only at commit.
        let receipt = p.exactness || p.verify;
        let fast = fast && !audit && !receipt;
        Ok(GenRun {
            thermal: Default::default(),
            telemetry: turn,
            remote: if fast
                && !p.fast_mode.is_fast()
                && spec_ok
                && max_d > 0
                && self.engine.linear_capable()
            {
                crate::mesh_dispatch::MeshDispatch::serving_draft()
            } else {
                None
            },
            oracle: None,
            receipt: receipt.then(Box::default),
            next_score: None,
            compact_scores: receipt && !audit && p.n_probs == 0 && self.trace_logits.is_none(),
            audit: audit.then(Default::default),
            auto_horizon: !prefill_only
                && (fast || audit)
                && (!crate::cpu_pools::x1_elite() || !p.fast_mode.is_fast())
                && max_d >= 7
                && self
                    .engine
                    .auto_horizon_eligible(edit_candidate(n_cached, n))
                && std::env::var_os("OXE_SPEC_HORIZON").is_none_or(|v| v == "auto")
                && model::episodic::episodic_draft_mode_from_env()
                    == model::episodic::EpisodicDraftMode::Auto,
            t0,
            stats0,
            n_cached,
            prompt_replay: greedy && n_cached == n,
            prompt_ms,
            prefill_only,
            thinking_budget: p.thinking_budget.zip(p.thinking_markers.clone()).map(
                |(n, markers)| {
                    let room = if p.n_predict < 0 {
                        usize::MAX
                    } else {
                        p.n_predict as usize
                    };
                    crate::thinking_budget::Budget::new(
                        markers,
                        n,
                        room.min(self.engine.n_ctx() - prompt.len()),
                    )
                },
            ),
            forced_tool: p
                .forced_tool
                .clone()
                .map(crate::forced_tool::ForcedTool::new),
            t1,
            spec0,
            // Keep one block of clean KV while a prompt echo is still
            // too short for SAM. A later mode change cannot repair that KV.
            // On Snapdragon X Elite, only arm the probe on exact-cached `:fast`
            // replays (`n_cached == n`) so cold prompts, warm follow-up edits,
            // and `:turbo` requests do not lock into strict mode before a copy.
            copy_until: if fast
                && p.fast_mode.is_fast()
                && n >= 256
                && max_d > 0
                && if crate::cpu_pools::x1_elite() {
                    !p.fast_mode.is_turbo()
                        && n_cached == n
                        && (self.engine.probe_prompt_copy()
                            || self.engine.neural_copy_rounds().is_some())
                } else {
                    self.engine.probe_prompt_copy()
                        || (n_cached == n && self.engine.neural_copy_rounds().is_some())
                } {
                COPY_PROBE
            } else {
                0
            },
            greedy,
            spec_ok,
            legacy,
            fast,
            max_d,
            spec_table: self.spec_table.clone(),
            mtp_max_ctx: self.mtp_max_ctx,
            ev: if (fast || audit) && triple.is_none() {
                crate::ev_depth::Controller::for_request(
                    &self.engine,
                    p,
                    self.spec_table.is_some(),
                    n_cached != n,
                )
            } else {
                None
            },
            tool_sam: None,
            series: (self.spec_series
                && fast
                && p.fast_mode == FastMode::Strict
                && max_d > 0
                && p.spec_depth != Some(0)
                && !prefill_only
                && !self.compiler_oracle
                && p.thinking_budget.is_none()
                && p.forced_tool.is_none()
                && self.engine.linear_capable())
            .then(|| Box::new(crate::series::Series::new(prompt))),
            triple,
            cur_depth: usize::MAX, // depth last set on the engine
            heal_prefix: None,
            next_tok: None,
            logits,
            spec_q: Default::default(),
            spec_used: 0,
            sampler: Sampler::with_prompt(p.sampling.clone(), prompt),
            seeded_tail: 0,
            dec: StreamDecoder::default(),
            generated: String::new(),
            burst_clock: Default::default(),
            n_sent: 0,
            tokens: Vec::new(),
            probs_all: Vec::new(),
            probs_sent: 0, // rows of probs_all already handed to a partial
            stop: if prefill_only {
                StopType::Limit
            } else {
                StopType::None
            },
            stopping_word: String::new(),
            truncated: false,
            n_decoded: 0,
            diag,
            dg,
            tk: Instant::now(),
            snap_chosen: self.snap_chosen,
            snap_why: self.snap_why,
            last_resume: self.last_resume,
            last_preload_ms: self.last_preload_ms,
            restore_ms: self.req_restore_ms,
            ckpt_ms: self.req_ckpt_ms,
            cache_src: self.cache.last_src,
            adaptive: crate::adaptive_drafter::Controller::new(
                self.adaptive_mode,
                self.engine.adaptive_min_width(),
            ),
            last_drafted: 0,
            guard: self.mtp_guard.clone(),
            draft_acc: (0, 0),
            fair_yields: 0,
            fair_wait_ms: prefill_wait_ms,
            prefill_wait_ms,
            switch_ms: 0.0,
            no_yield: false,
            json_state: None,
            json_tree: None,
            json_limit: if has_json_schema
                && p.json_ff
                && !p.fast_mode.is_fast()
                && self.trace_logits.is_none()
                && !audit
            {
                crate::json_ff::constrained_limit()
            } else {
                0
            },
            json_ff_tokens: 0,
            json_ff_jumps: 0,
        })
    }

    /// The decode loop from where `run` stands. Returns true when the generation ended (stop, EOG,
    /// limit), false when it stopped because `want_yield` said so: that is asked only at the end of
    /// an iteration, after the token is in the cache's list, and only while no speculative token is
    /// in the engine beyond that list (`spec_q` empty), so the engine state is then exactly that of
    /// `cache.tokens` and the loop's own state is all in `run`.
    fn gen_steps(
        &mut self,
        tok: &Tokenizer,
        p: &GenParams,
        run: &mut GenRun,
        on_partial: &mut dyn FnMut(Partial) -> bool,
        want_yield: &mut dyn FnMut() -> bool,
    ) -> Result<bool, GenError> {
        let guard = DecodeGuard(self);
        let controls = if run.greedy && p.fast_mode.is_fast() {
            let prompt_len = guard.0.cache.tokens.len().saturating_sub(run.n_decoded);
            guard
                .0
                .engine
                .greedy_controls(tok, &guard.0.cache.tokens[..prompt_len], p.fast_mode)
        } else {
            p.fast_mode
        };
        if !run.prefill_only {
            guard.0.engine.prepare_decode(controls)?;
            guard.0.engine.set_distill_mode(controls);
            guard
                .0
                .engine
                .set_greedy_request(p.sampling.temperature == 0.0, controls);
            guard.0.engine.set_prompt_replay(run.prompt_replay);
            guard
                .0
                .engine
                .select_decode_mode(controls, run.copy_until > 0)?;
        }
        let worker = &mut *guard.0;
        if run.auto_horizon {
            worker.engine.set_auto_horizon(true);
        }
        let profile = std::env::var_os("OXE_DSPARK_LOG").map(|_| worker.engine.spec_times());
        let res = worker.gen_steps_inner(tok, p, controls, run, on_partial, want_yield);
        if let Some((draft, verify)) = profile {
            let (d, v) = worker.engine.spec_times();
            eprintln!(
                "spec profile replay={} draft_us={:.0} verify_us={:.0}",
                run.prompt_replay,
                (d - draft) * 1e6,
                (v - verify) * 1e6
            );
        }
        let res = worker.flush_json_tree(run).and(res);
        if run.cur_depth != usize::MAX {
            if run.adaptive.report.mode != "off" {
                worker.engine.adaptive_limit(usize::MAX);
            }
            worker.engine.spec_set_depth(run.max_d);
            run.cur_depth = usize::MAX;
        }
        if run.auto_horizon {
            worker.engine.set_auto_horizon(false);
        }
        res
    }

    // Qwen counts provisional lanes in n_past, while Core leaves pos at
    // the root. The cache tracks only the path already consumed by the loop.
    fn logical_past(&self, run: &GenRun) -> usize {
        if run.json_tree.is_some() {
            self.cache.tokens.len()
        } else {
            self.engine.n_past() - run.spec_q.len()
        }
    }

    fn flush_json_tree(&mut self, run: &mut GenRun) -> Result<(), GenError> {
        if let Some(tree) = run.json_tree.take() {
            self.engine.commit_constrained(&tree)?;
        }
        Ok(())
    }

    fn json_forward(
        &mut self,
        tok: &Tokenizer,
        run: &mut GenRun,
        tokens: &[Token],
    ) -> Result<(), GenError> {
        if let Some(tree) = run.json_tree.as_mut() {
            if tree.follow(tokens, &mut run.logits) {
                return Ok(());
            }
            self.flush_json_tree(run)?;
        }
        let limit = run.json_limit;
        let js = run.json_state.as_mut().unwrap();
        if let Some(ids) = js.restricted_ids(limit) {
            let cap = self
                .engine
                .constrained_lanes()
                .min(self.engine.n_ctx().saturating_sub(self.engine.n_past()));
            if let Some(mut tree) = js.compile_tree(tok, tokens, &ids, limit, cap) {
                self.engine.verify_constrained(&mut tree)?;
                assert!(tree.follow(tokens, &mut run.logits));
                run.json_tree = Some(tree);
            } else {
                let row = self.engine.restricted_logits(tokens, &ids)?;
                run.logits.fill(f32::NEG_INFINITY);
                for i in ids {
                    run.logits[i as usize] = row[i as usize];
                }
            }
        } else {
            let row = if let [t] = tokens {
                self.engine.decode(*t)?
            } else {
                self.engine.prefill(tokens)?
            };
            run.logits.copy_from_slice(row);
        }
        Ok(())
    }

    /// Emit a queued canonical forced JSON token run (optionally fused with the just-emitted
    /// `leading_tok`) and advance the engine in ONE batched `prefill` / `prefill_quiet` call
    /// without per-token `lm_head` projections.
    /// Returns:
    /// - `Ok(Some(true))`: generation ended (EOG / stop word / length / context limit).
    /// - `Ok(Some(false))`: batch prefilled and `run.logits` holds logits for the next free token.
    /// - `Ok(None)`: no forced fast-forward run was pending.
    fn run_json_ff_batch(
        &mut self,
        tok: &Tokenizer,
        p: &GenParams,
        run: &mut GenRun,
        leading_tok: Option<Token>,
        on_partial: &mut dyn FnMut(Partial) -> bool,
    ) -> Result<Option<bool>, GenError> {
        if !p.json_ff || run.thinking_budget.is_some() || run.forced_tool.is_some() {
            return Ok(None);
        }
        let forced = match run.json_state.as_ref() {
            Some(js) if js.pending_forced_len() > 0 => js.peek_forced_run(),
            Some(_) if leading_tok.is_some() && run.json_limit > 0 => Vec::new(),
            _ => return Ok(None),
        };
        let n_ctx = self.engine.n_ctx();
        let piece_for = |id| tok.piece(id, p.special || p.preserved_tokens.contains(&id));
        let mut prefill_batch: Vec<Token> = Vec::with_capacity(forced.len() + 1);
        if let Some(lt) = leading_tok {
            prefill_batch.push(lt);
        }

        let has_forced = !forced.is_empty();
        for ft in forced {
            if let Some(js) = run.json_state.as_mut() {
                if !js.accept_token(tok, ft) {
                    return Err(GenError::Engine(EngineError(
                        "json_schema: forced token rejected or runtime state budget exceeded"
                            .into(),
                    )));
                }
            }
            run.sampler.accept(ft);
            run.n_decoded += 1;
            run.telemetry.record_decode_token();
            run.json_ff_tokens += 1;
            let is_eog = tok.is_eog(ft) && !p.ignore_eos;
            run.tokens.push(ft);

            let piece = piece_for(ft);
            if p.n_probs > 0 {
                run.probs_all.push(TokenProbs {
                    id: ft,
                    piece: piece.clone(),
                    prob: 1.0,
                    top: vec![ProbEntry {
                        id: ft,
                        piece: piece.clone(),
                        prob: 1.0,
                    }],
                });
            }
            let decoded = run.decode_piece(&piece);
            run.generated.push_str(&decoded);
            let incomplete = run.dec.has_pending();
            let mut has_next = true;
            let mut send = true;
            if !incomplete {
                if let Some((pos, w)) =
                    find_stop_full(&run.generated, run.n_sent.min(run.generated.len()), &p.stop)
                {
                    run.generated.truncate(pos);
                    run.stop = StopType::Word;
                    run.stopping_word = w;
                    has_next = false;
                } else if !is_eog && ends_with_partial_stop(&run.generated[run.n_sent..], &p.stop) {
                    send = false;
                }
            }
            if has_next && self.logical_past(run) + prefill_batch.len() + 1 >= n_ctx {
                run.stop = StopType::Limit;
                run.truncated = true;
                has_next = false;
            }
            if has_next && is_eog {
                run.stop = StopType::Eos;
                has_next = false;
            }
            if has_next && self.repeat_watchdog > 0 {
                if let Some(l) = repeat_loop(&run.tokens, self.repeat_watchdog) {
                    eprintln!("oxe-server: repetition watchdog: period-{l} loop over the last {} tokens at {} generated; stopping (finish_reason length)", (4 * l).max(16), run.n_decoded);
                    run.stop = StopType::Limit;
                    has_next = false;
                }
            }
            if has_next && p.n_predict >= 0 && run.n_decoded as i64 >= p.n_predict {
                run.stop = StopType::Limit;
                has_next = false;
            }
            let flush_incomplete_end = incomplete && !has_next && run.n_sent < run.generated.len();
            if !incomplete || flush_incomplete_end {
                let text = if send {
                    let s = run.generated[run.n_sent.min(run.generated.len())..].to_string();
                    run.n_sent = run.generated.len();
                    s
                } else {
                    String::new()
                };
                let rows = run.probs_all[run.probs_sent..].to_vec();
                run.probs_sent = run.probs_all.len();
                let go = on_partial(Partial {
                    text,
                    token: ft,
                    n_decoded: run.n_decoded,
                    probs: rows,
                });
                if !go || p.cancelled() {
                    return Err(GenError::Cancelled);
                }
            }
            if !has_next {
                if !prefill_batch.is_empty() {
                    self.flush_json_tree(run)?;
                    self.engine.prefill_quiet(&prefill_batch)?;
                    if p.fast_mode.is_fast() {
                        self.cache.mark_fast_taint(self.cache.tokens.len());
                    }
                    self.cache.appended(&prefill_batch);
                    run.json_ff_jumps += 1;
                }
                return Ok(Some(true));
            }
            prefill_batch.push(ft);
        }

        if !prefill_batch.is_empty() {
            if run.json_limit > 0 {
                self.json_forward(tok, run, &prefill_batch)?;
            } else {
                run.logits = self.engine.prefill(&prefill_batch)?.to_vec();
            }
            if run.diag {
                run.dg.engine(lap(&mut run.tk), run.n_decoded);
            }
            if p.fast_mode.is_fast() {
                self.cache.mark_fast_taint(self.cache.tokens.len());
            }
            self.cache.appended(&prefill_batch);
            run.json_ff_jumps += usize::from(has_forced);
        }
        Ok(Some(false))
    }

    fn gen_steps_inner(
        &mut self,
        tok: &Tokenizer,
        p: &GenParams,
        controls: FastMode,
        run: &mut GenRun,
        on_partial: &mut dyn FnMut(Partial) -> bool,
        want_yield: &mut dyn FnMut() -> bool,
    ) -> Result<bool, GenError> {
        let n_ctx = self.engine.n_ctx();
        let diag = run.diag;
        if run.n_decoded == 0
            && !run.prefill_only
            && (p.tool_escape_sam || p.tool_templates.is_some())
            && run.fast
            && run.max_d > 0
            && p.spec_depth != Some(0)
            && run.forced_tool.is_none()
            && self.engine.linear_capable()
        {
            run.tool_sam = Some(Box::new(crate::tool_sam::ToolSam::new(
                tok,
                &self.cache.tokens,
                p,
            )));
        }
        if self.compiler_oracle
            && run.spec_ok
            && run.max_d > 0
            && !p.fast_mode.is_fast()
            && run.oracle.is_none()
            && run.n_decoded == 0
        {
            run.oracle = Some(Box::new(
                crate::compiler_oracle::CompilerOracle::from_prompt(tok, &self.cache.tokens),
            ));
        }
        if let Some(schema) = p.json_schema.as_ref() {
            if run.json_state.is_none() {
                if tok.n_vocab() != self.engine.n_vocab() || run.logits.len() != tok.n_vocab() {
                    run.json_limit = 0;
                }
                let st = crate::json_ff::JsonConstrainedState::new(schema, tok, p.ignore_eos)
                    .map_err(|e| GenError::Engine(EngineError(e)))?;
                run.json_state = Some(st);
            }
        }
        loop {
            if run.prefill_only {
                return Ok(true);
            }
            if run.spec_q.is_empty() {
                run.thermal.before_decode(|| p.cancelled());
            }
            // Fast-forward any leading forced JSON structural envelope (e.g. `{"tool":"` at Token #1).
            if let Some(done) = self.run_json_ff_batch(tok, p, run, None, on_partial)? {
                if done {
                    return Ok(true);
                }
                if run.spec_q.is_empty() && want_yield() {
                    return Ok(false);
                }
                continue;
            }
            if let Some(hash) = run.audit.as_mut() {
                for chunk in run.logits.chunks(256) {
                    let mut bytes = [0; 1024];
                    for (dst, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(chunk) {
                        dst.copy_from_slice(&value.to_le_bytes());
                    }
                    hash.update(&bytes[..chunk.len() * 4]);
                }
            }
            if run.next_tok.is_none() || !run.greedy {
                if let Some(tr) = self.trace_logits.as_mut() {
                    tr.push(run.logits.clone());
                }
            }
            // Tree lookahead last adjusted the bonus row. Report probabilities
            // against the history actually consumed at this token boundary.
            if !run.greedy && run.next_tok.is_some() && p.n_probs > 0 && p.sampling.adjusts_logits()
            {
                run.sampler.adjust(&run.logits);
            }
            let forced = run
                .thinking_budget
                .as_ref()
                .and_then(|b| b.forced())
                .or_else(|| run.forced_tool.as_ref().and_then(|f| f.forced()));
            let mut json_forced_singleton = false;
            let mut masked_logits: Option<Vec<f32>> = None;
            let sampling_start = self.engine.time_sampling().then(Instant::now);
            let t = match (forced, run.next_tok.take()) {
                (Some(t), _) | (None, Some(t)) => t,
                (None, None) => {
                    if let Some(js) = run.json_state.as_mut() {
                        if let Some(ft) = js.peek_forced_token() {
                            json_forced_singleton = true;
                            ft
                        } else {
                            let mut masked = run.logits.clone();
                            if js.mask_logits(&mut masked) == 0 {
                                return Err(GenError::Engine(EngineError(
                                    "json_schema: no schema-valid continuation tokens remain"
                                        .into(),
                                )));
                            }
                            let picked = run.sampler.sample(&masked);
                            if p.n_probs > 0 {
                                masked_logits = Some(masked);
                            }
                            picked
                        }
                    } else {
                        // Linear decode_spec returns committed deterministic drafts.
                        // Verify lazily so forced tokens and penalties see only consumed history.
                        if let Some(&(token, _)) = run.spec_q.front() {
                            run.sampler
                                .verify(&run.logits, model::spec_tree::Proposal::Point { token })
                                .token
                        } else {
                            run.sampler.sample(&run.logits)
                        }
                    }
                }
            };
            if let Some(start) = sampling_start {
                self.engine.record_sampling(start.elapsed());
            }
            if let Some(js) = run.json_state.as_mut() {
                if !js.accept_token(tok, t) {
                    return Err(GenError::Engine(EngineError(
                        "json_schema: token rejected by automaton or runtime state budget exceeded"
                            .into(),
                    )));
                }
            }
            if let Some(budget) = run.thinking_budget.as_mut() {
                budget.accepted(t);
            }
            if let Some(ft) = run.forced_tool.as_mut() {
                ft.accepted(tok, t);
            }
            run.n_decoded += 1;
            run.telemetry.record_decode_token();
            if diag {
                run.dg.sample_ms += lap(&mut run.tk);
            }
            let prefix = run.heal_prefix.take().unwrap_or_default();
            let piece_for = |id| {
                let bytes = tok.piece(id, p.special || p.preserved_tokens.contains(&id));
                if prefix.is_empty() {
                    bytes
                } else {
                    bytes
                        .strip_prefix(prefix.as_slice())
                        .unwrap_or_default()
                        .to_vec()
                }
            };
            if !prefix.is_empty() && !tok.piece(t, false).starts_with(&prefix) {
                return Err(GenError::Engine(EngineError(
                    "invalid boundary draw".into(),
                )));
            }
            let probs = (p.n_probs > 0).then(|| {
                if json_forced_singleton {
                    let piece = piece_for(t);
                    TokenProbs {
                        id: t,
                        piece: piece.clone(),
                        prob: 1.0,
                        top: vec![ProbEntry {
                            id: t,
                            piece,
                            prob: 1.0,
                        }],
                    }
                } else if let Some(ref masked) = masked_logits {
                    let row = run.sampler.effective_row(masked);
                    TokenProbs {
                        id: t,
                        piece: piece_for(t),
                        prob: token_prob(row, t),
                        top: top_probs(row, p.n_probs)
                            .into_iter()
                            .filter(|&(id, _)| row[id as usize].is_finite())
                            .map(|(id, prob)| ProbEntry {
                                id,
                                piece: piece_for(id),
                                prob,
                            })
                            .collect(),
                    }
                } else {
                    // from the row the token was drawn from (penalties / logit_bias applied), before accept
                    let row = run.sampler.effective_row(&run.logits);
                    TokenProbs {
                        id: t,
                        piece: piece_for(t),
                        prob: token_prob(row, t),
                        top: top_probs(row, p.n_probs)
                            .into_iter()
                            .filter(|&(id, _)| row[id as usize].is_finite())
                            .map(|(id, prob)| ProbEntry {
                                id,
                                piece: piece_for(id),
                                prob,
                            })
                            .collect(),
                    }
                }
            });
            run.sampler.accept(t);
            let is_eog = tok.is_eog(t) && !p.ignore_eos;
            if let Some(hash) = run.receipt.as_mut() {
                let pos = u32::try_from(run.tokens.len()).map_err(|_| {
                    GenError::Engine(EngineError("receipt position overflow".into()))
                })?;
                let score = run
                    .next_score
                    .take()
                    .or_else(|| run.logits.get(t as usize).copied())
                    .ok_or_else(|| GenError::Engine(EngineError("missing target score".into())))?;
                let record = [pos.to_le_bytes(), t.to_le_bytes(), score.to_le_bytes()];
                hash.update(record.as_flattened());
            }
            run.tokens.push(t);
            if let Some(tool) = &mut run.tool_sam {
                tool.commit(tok, t);
            }
            if let Some(pp) = probs {
                run.probs_all.push(pp);
            }
            if diag {
                run.dg.probs_ms += lap(&mut run.tk);
            }
            // process_token: append text, stop strings, send the partial
            let piece = piece_for(t);
            let decoded = run.decode_piece(&piece);
            if let Some(o) = &mut run.oracle {
                o.commit(&decoded, t);
            }
            run.generated.push_str(&decoded);
            let incomplete = run.dec.has_pending();
            let mut has_next = true;
            let mut send = true;
            if !incomplete {
                if let Some((pos, w)) =
                    find_stop_full(&run.generated, run.n_sent.min(run.generated.len()), &p.stop)
                {
                    run.generated.truncate(pos);
                    run.stop = StopType::Word;
                    run.stopping_word = w;
                    has_next = false;
                } else if !is_eog && ends_with_partial_stop(&run.generated[run.n_sent..], &p.stop) {
                    send = false;
                }
            }
            if has_next && self.logical_past(run) + 1 >= n_ctx {
                run.stop = StopType::Limit;
                run.truncated = true;
                has_next = false;
            }
            if has_next && is_eog {
                run.stop = StopType::Eos;
                has_next = false;
            }
            if has_next && self.repeat_watchdog > 0 {
                if let Some(l) = repeat_loop(&run.tokens, self.repeat_watchdog) {
                    eprintln!("oxe-server: repetition watchdog: period-{l} loop over the last {} tokens at {} generated; stopping (finish_reason length)", (4 * l).max(16), run.n_decoded);
                    run.stop = StopType::Limit;
                    has_next = false;
                }
            }
            if has_next && p.n_predict >= 0 && run.n_decoded as i64 >= p.n_predict {
                run.stop = StopType::Limit;
                has_next = false;
            }
            // SAM-15 burst coalescing: when `spec_q` already has a verified match for `t`,
            // accumulate consecutive verified tokens into `run.generated[run.n_sent..]` and emit
            // one `Partial` per verify step (never delaying token #1, stop strings, EOG, logprobs,
            // limits, cancellation, or split UTF-8 boundaries).
            let ready = run.spec_q.front().is_some_and(|&(want, _)| want == t);
            let coalesce_more = run.burst_clock.hold(
                Instant::now(),
                ready
                    && !incomplete
                    && has_next
                    && send
                    && p.n_probs == 0
                    && run.n_decoded > 1
                    && !p.cancelled(),
            );
            let flush_incomplete_end = incomplete && !has_next && run.n_sent < run.generated.len();
            if (!incomplete && !coalesce_more) || flush_incomplete_end {
                let text = if send {
                    let s = run.generated[run.n_sent.min(run.generated.len())..].to_string();
                    run.n_sent = run.generated.len();
                    s
                } else {
                    String::new()
                };
                if diag {
                    run.dg.text_ms += lap(&mut run.tk);
                }
                let rows = run.probs_all[run.probs_sent..].to_vec();
                run.probs_sent = run.probs_all.len();
                let go = on_partial(Partial {
                    text,
                    token: t,
                    n_decoded: run.n_decoded,
                    probs: rows,
                });
                if diag {
                    run.dg.emit_ms += lap(&mut run.tk);
                    run.dg.n_emit += 1;
                }
                if !go || p.cancelled() {
                    // keep the engine state equal to the cache's token list (MTP: drop the
                    // speculative tokens the client never received)
                    if !run.spec_q.is_empty() {
                        self.engine.spec_rewind(1 + run.spec_used)?;
                    }
                    return Err(GenError::Cancelled);
                }
            }
            if !has_next {
                return Ok(true);
            }
            if diag {
                run.dg.text_ms += lap(&mut run.tk);
            }
            // Fuse `t` + any newly forced JSON structural envelope into ONE batched `prefill`!
            if let Some(done) = self.run_json_ff_batch(tok, p, run, Some(t), on_partial)? {
                if done {
                    return Ok(true);
                }
                if run.spec_q.is_empty() && want_yield() {
                    return Ok(false);
                }
                continue;
            }
            match run.spec_q.pop_front() {
                Some((want, row)) if want == t => {
                    self.engine.consume_spec_token(t);
                    run.spec_used += 1;
                    run.set_next_row(row, &mut self.engine);
                }
                popped => {
                    // MTP guard: the last verify is over here (all of its drafts consumed, or the rest
                    // dropped just below): it drafted `last_drafted` tokens, the loop used `spec_used`
                    if run.last_drafted > 0 {
                        if let Some(g) = run.guard.as_mut() {
                            let before = g.trips();
                            g.record(run.last_drafted as usize, run.spec_used);
                            self.mtp_guard_trips += g.trips() - before;
                        }
                        run.adaptive.observe(
                            run.last_drafted,
                            run.spec_used,
                            run.depth_at(p, self.engine.n_past()),
                        );
                        run.last_drafted = 0;
                    }
                    if popped.is_some() {
                        // the sampler left the draft path: drop the unused speculation
                        self.engine.spec_rewind(1 + run.spec_used)?;
                        run.spec_q.clear();
                    }
                    let mut depth = run.depth_at(p, self.engine.n_past());
                    // The anchor supplies the last winner. Avoid verifying a
                    // block that would immediately have to be rewound.
                    if run.fast
                        && p.n_predict > 0
                        && p.n_predict - 1 == run.n_decoded as i64
                        && self.engine.plain_final_argmax()
                    {
                        depth = 0;
                    }
                    // MTP guard: while it refuses, this token is decoded without speculation (`decode`
                    // keeps the MTP state following every token, so drafting can come back)
                    if depth > 0 && run.spec_ok && popped.is_none() {
                        if let Some(g) = run.guard.as_mut() {
                            if !g.allow() {
                                depth = 0;
                            }
                        }
                    }
                    if let Some(ev) = &mut run.ev {
                        if depth > 0 {
                            depth = ev.priced(depth, self.engine.n_past(), &self.engine);
                        }
                    }
                    depth = depth.min(self.engine.spec_budget(p.n_predict, run.n_decoded));
                    // A successful neural block already supplies the bonus winner.
                    // Bound the last greedy round before setting the draft depth.
                    if run.greedy
                        && p.fast_mode.is_fast()
                        && self.engine.neural_copy_rounds().is_some()
                    {
                        depth = depth.min(neural_tail_budget(p.n_predict, run.n_decoded));
                    }
                    depth = run.adaptive.cap(depth);
                    let adaptive = run.adaptive.report.mode != "off";
                    let costs = adaptive.then(|| self.engine.spec_times());
                    if depth > 0 && depth != run.cur_depth {
                        self.engine
                            .adaptive_limit(if adaptive { depth } else { usize::MAX });
                        self.engine.spec_set_depth(depth);
                        run.cur_depth = depth;
                    }
                    if run.greedy && (p.fast_mode.is_turbo() || sched::calibrated_x_plus()) {
                        self.engine.set_copy_budget(
                            usize::try_from(p.n_predict)
                                .unwrap_or(usize::MAX)
                                .saturating_sub(run.n_decoded)
                                .min(n_ctx.saturating_sub(self.engine.n_past())),
                        );
                    }
                    let drafted0 = self.engine.spec_counters().0;
                    let checkpoint = self.engine.cascade_checkpoint();
                    let mut tool_round = false;
                    // A forced thinking delimiter can override a future draw.
                    // Keep those requests on lazy, row-by-row verification.
                    let sampled = !run.greedy
                        && run.spec_ok
                        && popped.is_none()
                        && depth > 0
                        && run.thinking_budget.is_none()
                        && run.forced_tool.is_none();
                    let mut linear = None;
                    let mut series_trial = None;
                    if popped.is_none() && depth > 0 {
                        if let Some(tool) = &mut run.tool_sam {
                            linear = tool.verify(
                                &mut self.engine,
                                &run.tokens,
                                depth,
                                usize::try_from(p.n_predict)
                                    .unwrap_or(usize::MAX)
                                    .saturating_sub(run.n_decoded),
                                controls,
                                run.copy_until > 0,
                            )?;
                            tool_round = linear.is_some();
                        }
                    }
                    if let Some(series) = run
                        .series
                        .as_mut()
                        .filter(|_| linear.is_none() && depth > 0 && popped.is_none())
                    {
                        let left = usize::try_from(p.n_predict)
                            .unwrap_or(usize::MAX)
                            .saturating_sub(run.n_decoded + 1);
                        let window = depth
                            .min(left)
                            .min(n_ctx.saturating_sub(self.engine.n_past() + 1))
                            .min(self.engine.linear_draft_limit());
                        if window == 0 {
                            depth = 0;
                        } else {
                            series.begin_round();
                            let start = Instant::now();
                            if let Some(block) =
                                series.propose(tok, &self.cache.tokens, &run.tokens, window)
                            {
                                linear = self.engine.decode_linear(block, false)?;
                            }
                            // A declined linear block leaves the ordinary scheduler
                            // in charge. Only an executed copy bypasses its policy.
                            series_trial = Some((start, crate::series::Trial::Copy));
                        }
                    }
                    if linear.is_none() && popped.is_none() && depth > 0 {
                        if let Some(o) = &mut run.oracle {
                            let cap = depth.min(n_ctx.saturating_sub(self.engine.n_past() + 1));
                            if let Some(block) = o.block(tok, t, cap) {
                                linear = self.engine.decode_linear(&block, !run.fast)?;
                                if let Some(v) = &linear {
                                    let n = v
                                        .extra
                                        .iter()
                                        .zip(&block[1..])
                                        .take_while(|(a, b)| a == b)
                                        .count();
                                    o.attempted(&block[..=n]);
                                }
                            }
                        }
                    }
                    let sampled = sampled && linear.is_none();
                    let tree = if sampled {
                        sample_tree(
                            &mut self.engine,
                            &mut run.sampler,
                            t,
                            p.n_probs > 0 || self.trace_logits.is_some(),
                        )?
                    } else {
                        None
                    };
                    let verified = if let Some((out, rows)) = tree {
                        let mut rows = rows.into_iter();
                        let first = rows.next().expect("tree includes anchor");
                        // Each queued row consumes the preceding output. The final
                        // draw is a bonus, so n_past - queue.len() counts the anchor.
                        let queue = out
                            .windows(2)
                            .zip(rows)
                            .map(|(pair, row)| (pair[0], NextRow::Sampled(pair[1], row)))
                            .collect();
                        Some((first, Some(out[0]), queue))
                    } else if sampled {
                        self.engine
                            .decode_spec_probs(t)?
                            .map(|(extra, rows, draft_probs)| {
                                leviathan_verify_batch(extra, rows, draft_probs, &mut run.sampler)
                            })
                    } else {
                        None
                    };
                    if let Some((first_row, first_tok, sq)) = verified {
                        run.logits = first_row;
                        run.next_tok = first_tok;
                        run.spec_q = sq;
                        run.spec_used = 0;
                        run.last_drafted = self.engine.spec_counters().0.saturating_sub(drafted0);
                        if diag {
                            run.dg.engine(lap(&mut run.tk), run.n_decoded);
                        }
                    } else {
                        let proposing = run.spec_ok && popped.is_none() && depth > 0;
                        let measurement = run.ev.as_ref().filter(|_| proposing).map(|_| {
                            (
                                self.engine.n_past(),
                                self.engine.neural_copy_rounds(),
                                Instant::now(),
                            )
                        });
                        let spec = if proposing {
                            let copy_before = if run.fast && p.fast_mode.is_fast() {
                                self.engine.neural_copy_rounds()
                            } else {
                                None
                            };
                            let mut verified = linear;
                            if verified.is_none()
                                && run.series.is_none()
                                && run.thinking_budget.is_none()
                                && run.forced_tool.is_none()
                                && self.cache.tokens.len() == self.engine.n_past()
                            {
                                if let Some(remote) = run.remote.as_mut() {
                                    let budget = depth
                                        .min(self.engine.linear_draft_limit())
                                        .min(n_ctx.saturating_sub(self.engine.n_past() + 1))
                                        .min(
                                            usize::try_from(p.n_predict)
                                                .unwrap_or(usize::MAX)
                                                .saturating_sub(run.n_decoded + 1),
                                        );
                                    if let Some(block) = remote.block(
                                        &self.cache.tokens,
                                        t,
                                        budget,
                                        self.engine.n_vocab(),
                                    ) {
                                        verified = self.engine.decode_linear(&block, false)?;
                                    }
                                }
                            }
                            if verified.is_none()
                                && run.fast
                                && !controls.is_fast()
                                && run.thinking_budget.is_none()
                                && run.forced_tool.is_none()
                            {
                                let remaining = usize::try_from(p.n_predict)
                                    .unwrap_or(usize::MAX)
                                    .saturating_sub(run.n_decoded);
                                verified = self.engine.strict_chain(
                                    t,
                                    depth.saturating_add(1).min(remaining),
                                    if p.ignore_eos { &[] } else { tok.eog_tokens() },
                                )?;
                            }
                            let mut trial = None;
                            if let Some(look) = run.triple.as_mut().filter(|_| verified.is_none()) {
                                let pos = self.engine.n_past();
                                let room = n_ctx.saturating_sub(pos);
                                let remaining = if p.n_predict < 0 {
                                    room
                                } else {
                                    room.min((p.n_predict as usize).saturating_sub(run.n_decoded))
                                };
                                if remaining >= 16 && depth == run.max_d {
                                    if let Some(block) =
                                        look.propose(&self.cache.tokens, t, remaining >= 32)
                                    {
                                        trial = Some(Instant::now());
                                        series_trial = None;
                                        verified = self.engine.decode_linear(&block, !run.fast)?;
                                        if verified.as_ref().is_none_or(|v| v.extra.len() != 15) {
                                            look.disable();
                                        }
                                    }
                                    if !look.active() {
                                        run.triple = None;
                                    } else if trial.is_none() {
                                        trial = Some(Instant::now());
                                    }
                                }
                            }
                            let result = if let Some(crate::engine::VerifiedBlock {
                                extra: e,
                                winners: g,
                                rows,
                            }) = verified
                            {
                                let rows = if run.fast {
                                    g.into_iter().map(NextRow::Argmax).collect()
                                } else {
                                    rows.into_iter().map(NextRow::Logits).collect()
                                };
                                Some((e, rows))
                            } else if run.fast {
                                let result = if let (Some(series), Some((_, trial))) =
                                    (&mut run.series, &mut series_trial)
                                {
                                    if series.neural() {
                                        *trial = crate::series::Trial::Draft;
                                        self.engine.swap_draft_round(&mut series.round);
                                        let result = self.engine.decode_spec_argmax(t);
                                        self.engine.swap_draft_round(&mut series.round);
                                        result
                                    } else {
                                        *trial = crate::series::Trial::Plain;
                                        Ok(None)
                                    }
                                } else {
                                    self.engine.decode_spec_argmax(t)
                                };
                                result?.map(|(e, g)| {
                                    (e, g.into_iter().map(NextRow::Argmax).collect::<Vec<_>>())
                                })
                            } else if run.compact_scores {
                                self.engine.decode_spec_top1(t)?.map(|(e, winners)| {
                                    (e, winners.into_iter().map(NextRow::Winner).collect())
                                })
                            } else {
                                self.engine.decode_spec(t)?.map(|(e, r)| {
                                    (e, r.into_iter().map(NextRow::Logits).collect::<Vec<_>>())
                                })
                            };
                            // Keep the same verifier through gaps in a copy (renames,
                            // indentation, etc.). Switching back to a pruned target at
                            // every gap can invalidate the rest of a warm replay.
                            // On Snapdragon X Elite `:turbo`, `verify_copy` / `protect_copy`
                            // already protects each verbatim copy step without locking
                            // subsequent non-copy steps into strict mode for 64-256 tokens.
                            let turbo_lock_bypass =
                                crate::cpu_pools::x1_elite() && controls.is_turbo();
                            let verified_copy = !turbo_lock_bypass
                                && copy_before.is_some()
                                && result.as_ref().is_some_and(|(extra, _)| extra.len() >= 4)
                                && copy_before != self.engine.neural_copy_rounds();
                            let opening_echo = !turbo_lock_bypass
                                && run.copy_until == COPY_PROBE
                                && run.n_decoded >= COPY_PROBE
                                && echoes_prompt(&self.cache.tokens, &run.tokens);
                            if verified_copy || opening_echo {
                                if run.copy_until == 0 {
                                    self.engine.select_decode_mode(controls, true)?;
                                }
                                run.copy_until = copy_deadline(
                                    run.copy_until,
                                    run.n_decoded,
                                    self.engine.probe_prompt_copy(),
                                );
                            } else if run.copy_until != 0 && run.n_decoded >= run.copy_until {
                                run.copy_until = 0;
                                self.engine.select_decode_mode(controls, false)?;
                            }
                            if let (Some(ev), Some((past, before, start)), Some((extra, _))) =
                                (&mut run.ev, measurement, &result)
                            {
                                let ms = start.elapsed().as_secs_f64() * 1000.;
                                let attempted =
                                    self.engine.spec_counters().0.saturating_sub(drafted0);
                                ev.observe(
                                    past,
                                    before != self.engine.neural_copy_rounds(),
                                    depth,
                                    attempted.min(32) as usize,
                                    extra.len(),
                                    ms,
                                );
                            }
                            if let (Some(look), Some(start)) = (run.triple.as_mut(), trial) {
                                look.observe(
                                    result.as_ref().map_or(1, |(e, _)| e.len() + 1),
                                    start.elapsed(),
                                );
                                if !look.active() {
                                    run.triple = None;
                                }
                            }
                            result
                        } else {
                            None
                        };
                        let plain = (run.ev.is_some() && spec.is_none()).then(Instant::now);
                        match spec {
                            Some((extra, rows)) => {
                                let mut rows = rows.into_iter();
                                run.set_next_row(
                                    rows.next().expect("decode_spec returned no rows"),
                                    &mut self.engine,
                                );
                                run.spec_q = extra.into_iter().zip(rows).collect();
                                run.spec_used = 0;
                                run.last_drafted =
                                    self.engine.spec_counters().0.saturating_sub(drafted0);
                                if diag {
                                    run.dg.engine(lap(&mut run.tk), run.n_decoded);
                                }
                            }
                            None if run.compact_scores => {
                                run.set_next_row(
                                    NextRow::Winner(self.engine.decode_top1(t)?),
                                    &mut self.engine,
                                );
                                if diag {
                                    run.dg.engine(lap(&mut run.tk), run.n_decoded);
                                }
                            }
                            None if run.fast => {
                                run.next_tok = Some(self.engine.decode_argmax(t)?);
                                if diag {
                                    run.dg.engine(lap(&mut run.tk), run.n_decoded);
                                }
                            }
                            None if !run.greedy
                                && run.json_state.is_none()
                                && run.thinking_budget.is_none()
                                && run.audit.is_none()
                                && p.n_probs == 0
                                && self.trace_logits.is_none()
                                && {
                                    run.next_tok =
                                        self.engine.decode_sample_compact(t, &mut run.sampler)?;
                                    run.next_tok.is_some()
                                } =>
                            {
                                run.logits.clear();
                                if diag {
                                    run.dg.engine(lap(&mut run.tk), run.n_decoded);
                                }
                            }
                            None if self.engine.decode_reusing(t, &mut run.logits)? => {
                                if diag {
                                    run.dg.engine(lap(&mut run.tk), run.n_decoded);
                                }
                            }
                            None => {
                                let row = self.engine.decode(t)?;
                                if diag {
                                    run.dg.engine(lap(&mut run.tk), run.n_decoded);
                                }
                                run.logits = row.to_vec();
                                if diag {
                                    run.dg.copy_ms += lap(&mut run.tk);
                                }
                            }
                        }
                        if let (Some(ev), Some(start)) = (&mut run.ev, plain) {
                            ev.plain(start.elapsed().as_secs_f64() * 1000.);
                            // A driver that declined to propose still consumed
                            // time. Charge it to the requested width as well.
                            if let Some((past, before, begin)) = measurement {
                                ev.observe(
                                    past,
                                    before != self.engine.neural_copy_rounds(),
                                    depth,
                                    0,
                                    0,
                                    begin.elapsed().as_secs_f64() * 1000.,
                                );
                            }
                        }
                    }
                    if !tool_round {
                        checkpoint.record(self.engine.cascade_checkpoint());
                    }
                    if let (Some((start, trial)), Some(series)) = (series_trial, &mut run.series) {
                        let attempts = self.engine.spec_counters().0.saturating_sub(drafted0);
                        let attempts = usize::try_from(attempts).unwrap_or(usize::MAX);
                        series.observe(
                            attempts,
                            run.spec_q.iter().map(|(id, _)| *id),
                            start.elapsed(),
                            trial,
                        );
                    }
                    if let Some((d, v)) = costs {
                        let (after_d, after_v) = self.engine.spec_times();
                        run.adaptive.cost = Some((after_d - d, after_v - v));
                    }
                }
            }
            if p.fast_mode.is_fast() {
                self.cache.mark_fast_taint(self.cache.tokens.len());
            }
            self.cache.appended(&[t]);
            if diag {
                run.dg.text_ms += lap(&mut run.tk);
            }
            // the only yield point: a token boundary with no speculative token beyond the cache's list
            if run.spec_q.is_empty() && want_yield() {
                return Ok(false);
            }
        }
    }

    /// Everything after the decode loop: drop unused speculation, flush the UTF-8 tail, checkpoint
    /// the end state for the next turn, the ledger line and the result.
    fn gen_end(
        &mut self,
        prompt: &[Token],
        p: &GenParams,
        mut run: GenRun,
    ) -> Result<GenResult, GenError> {
        if !run.spec_q.is_empty() {
            self.engine.spec_rewind(1 + run.spec_used)?;
        }
        run.adaptive.observe(run.last_drafted, run.spec_used, 0);
        run.adaptive.report.publish();
        if let Some(hash) = run.audit.take() {
            eprintln!(
                "oxe-triple: rows={} vocab={} sha256={}",
                run.tokens.len(),
                run.logits.len(),
                hash.hex()
            );
        }
        // the counters of earlier slices are in draft_acc (the spec0 base moves at every resume)
        let spec0 = (
            run.spec0.0.wrapping_sub(run.draft_acc.0),
            run.spec0.1.wrapping_sub(run.draft_acc.1),
        );
        self.engine.finish_decode();
        self.engine.report_stats();
        let spec1 = self.engine.spec_counters();
        let n_cached = run.n_cached;
        let n_decoded = run.n_decoded;
        let stop = run.stop;
        if stop != StopType::Word && run.seeded_tail == 0 {
            run.generated.push_str(&run.dec.finish());
        }
        // active time only: the time suspended is fair_wait_ms
        let loop_ms =
            run.t1.elapsed().as_secs_f64() * 1e3 - (run.fair_wait_ms - run.prefill_wait_ms);
        // after the warm-up cut, like `oxe bench`: loop ms per engine call and per produced token
        let (loop_ms_warm, tokens_warm) = run
            .dg
            .warm_at
            .map(|(t, n)| (t.elapsed().as_secs_f64() * 1e3, n_decoded - n))
            .unwrap_or((0.0, 0));
        // the state now holds prompt + all decoded tokens: checkpoint for the next turn
        let tc = Instant::now();
        self.cache.checkpoint(&mut self.engine)?;
        if !p.ephemeral
            && p.cache_prompt
            && !p.fast_mode.is_fast()
            && !p.msg_starts.is_empty()
            && self.cache.strict_taint_pos().is_none()
        {
            if let Some(scope) = &p.sam_scope {
                scope.save_prior(prompt, &run.tokens);
            }
        }
        let checkpoint_ms = tc.elapsed().as_secs_f64() * 1e3;
        let ckpt_ms = run.ckpt_ms + checkpoint_ms;
        let predicted_ms =
            run.t1.elapsed().as_secs_f64() * 1e3 - (run.fair_wait_ms - run.prefill_wait_ms);
        let prompt_ms = run.prompt_ms;
        let stats0 = &run.stats0;
        if !p.ephemeral {
            self.save_warm(false);
        }
        if let Some(f) = &mut self.ledger {
            use std::io::Write;
            let s = &self.cache.stats;
            let mut line = serde_json::json!({
                "t": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0),
                "n_prompt": prompt.len(), "cache_n": n_cached, "cache_src": run.cache_src,
                "resume_src": run.last_resume.0, "resume_ms": run.last_resume.1,
                "prompt_n": prompt.len() - n_cached, "prompt_ms": prompt_ms,
                "predicted_n": n_decoded, "predicted_ms": predicted_ms, "stop": stop.as_str(),
                "draft_n": spec1.0 - spec0.0, "draft_n_accepted": spec1.1 - spec0.1,
                "parks": s.parks - stats0.parks, "unparks": s.unparks - stats0.unparks,
                "park_ms": s.park_ms - stats0.park_ms, "unpark_ms": s.unpark_ms - stats0.unpark_ms,
                "snapshot_zstd_stored": s.snapshot_zstd_stored - stats0.snapshot_zstd_stored,
                "snapshot_zstd_raw_bytes": s.snapshot_zstd_raw_bytes - stats0.snapshot_zstd_raw_bytes,
                "snapshot_zstd_compressed_bytes": s.snapshot_zstd_compressed_bytes - stats0.snapshot_zstd_compressed_bytes,
                "snapshot_zstd_restores": s.snapshot_zstd_restores - stats0.snapshot_zstd_restores,
                "park_evictions": s.park_evictions - stats0.park_evictions,
                "checkpoints": self.cache.snapshot_positions().len(), "parked": self.cache.parked_lengths().len(),
                "parked_mib": self.cache.parked_bytes() >> 20,
                "turn_kind": p.turn_kind, "pre_think": p.pre_think.is_some(),
                "snap_pos": run.snap_chosen.filter(|&c| self.cache.holds_point(c)),
                "queue_ms": p.queue_ms, "render_ms": p.render_ms, "tokenize_ms": p.tokenize_ms,
                "restore_ms": run.restore_ms, "ckpt_ms": ckpt_ms, "mode": p.fast_mode.as_str(),
            });
            if run.fair_yields > 0 {
                line["fair_yields"] = serde_json::json!(run.fair_yields);
                line["fair_wait_ms"] = serde_json::json!(run.fair_wait_ms);
            }
            if let (Some(serde_json::Value::Object(e)), serde_json::Value::Object(l)) =
                (&p.echo, &mut line)
            {
                for (k, v) in e {
                    l.insert(k.clone(), v.clone());
                }
            }
            let _ = writeln!(f, "{line}");
        }
        if run.diag {
            let dg = &run.dg;
            eprintln!(
                "OXE_DIAG {}",
                serde_json::json!({"phase": "request", "prompt_n": prompt.len() - n_cached, "cache_n": n_cached,
                    "generated_n": n_decoded, "prompt_ms": prompt_ms, "decode_ms": predicted_ms, "loop_ms": loop_ms,
                    "checkpoint_ms": checkpoint_ms, "engine_ms": dg.engine_ms, "engine_calls": dg.n_engine,
                    "warmup_calls": dg.warmup, "loop_ms_warm": loop_ms_warm, "engine_ms_warm": dg.engine_ms_warm,
                    "engine_calls_warm": dg.n_engine_warm, "tokens_warm": tokens_warm, "legacy": run.legacy,
                    "copy_ms": dg.copy_ms, "sample_ms": dg.sample_ms, "probs_ms": dg.probs_ms, "text_ms": dg.text_ms,
                    "emit_ms": dg.emit_ms, "emits": dg.n_emit, "greedy": run.greedy,
                    "draft_n": self.engine.spec_counters().0 - spec0.0,
                    "request_ms": run.t0.elapsed().as_secs_f64() * 1e3})
            );
        }
        // H4 report: the point actually kept (it can sit below the end of the last message), or why none
        let snap_pos = run.snap_chosen.filter(|&c| self.cache.holds_point(c));
        let snap_reason = match (p.snap_at, run.snap_why, run.snap_chosen) {
            (None, _, _) => "end_of_message_not_found",
            (_, Some(why), _) => why,
            _ => "no_slot",
        };
        let result = GenResult {
            text: run.generated,
            tokens: run.tokens,
            stop,
            stopping_word: run.stopping_word,
            truncated: run.truncated,
            n_prompt: prompt.len(),
            n_decoded,
            timings: Timings {
                exactness_sha256: run.receipt.map(|hash| hash.hex()),
                exactness_verified: None,
                cache_n: n_cached,
                prompt_n: prompt.len() - n_cached,
                prompt_ms,
                prefill: run.telemetry.prefill,
                predicted_n: n_decoded,
                predicted_ms,
                adaptive: run.adaptive.report,
                draft_n: spec1.0 - spec0.0,
                draft_n_accepted: spec1.1 - spec0.1,
                resume_src: run.last_resume.0,
                resume_ms: run.last_resume.1,
                preload_ms: run.last_preload_ms,
                snap_keep: p.snap_keep,
                snap_pos,
                snap_reason: if p.snap_keep && snap_pos.is_none() {
                    Some(snap_reason)
                } else {
                    None
                },
                fair_yields: run.fair_yields,
                fair_wait_ms: run.fair_wait_ms,
                queue_ms: p.queue_ms,
                render_ms: p.render_ms,
                tokenize_ms: p.tokenize_ms,
                restore_ms: run.restore_ms,
                ckpt_ms,
                mode: p.fast_mode.as_str(),
                json_ff_tokens: run.json_ff_tokens,
                json_ff_jumps: run.json_ff_jumps,
            },
            probs: run.probs_all,
            reasoning_tokens: 0,
        };
        run.telemetry.finish(&result.timings);
        Ok(result)
    }
}

fn neural_tail_budget(predict: i64, decoded: usize) -> usize {
    usize::try_from(predict).map_or(usize::MAX, |n| n.saturating_sub(decoded).saturating_sub(1))
}

const COPY_PROBE: usize = 16;

// A wide DSpark router can spend more than 64 tokens explaining an edit
// between the opening echo and the source copy. Protect the opening
// only on positive evidence while the initial KV is still exact.
// Later SAM hits can extend the deadline but must never shorten it.
fn copy_deadline(previous: usize, decoded: usize, wide: bool) -> usize {
    let next = previous.max(decoded.saturating_add(64));
    if wide && previous == COPY_PROBE {
        next.max(256)
    } else {
        next
    }
}

// Only probe the opening of the response and a bounded prompt prefix.
// Exclude the generated suffix already appended to the live cache.
fn echoes_prompt(cache: &[Token], generated: &[Token]) -> bool {
    const MATCH: usize = model::dflash::SAM_MIN_MATCH;
    if !(MATCH..=64).contains(&generated.len()) {
        return false;
    }
    let prompt_len = cache.len().saturating_sub(generated.len() - 1);
    let prompt = &cache[..prompt_len.min(256)];
    generated
        .windows(MATCH)
        .any(|span| prompt.windows(MATCH).any(|w| w == span))
}

// DSpark only benefits on small edits after substantial prefix reuse.
fn edit_candidate(cached: usize, prompt: usize) -> bool {
    cached >= 256 && (1..=32).contains(&prompt.saturating_sub(cached))
}

/// Only hold already-verified, immediately drainable tokens. No sleeps,
/// pending timer task or buffering across a model evaluation.
#[derive(Default)]
struct BurstClock {
    last: Option<Instant>,
    start: Option<Instant>,
}
impl BurstClock {
    fn hold(&mut self, now: Instant, ready: bool) -> bool {
        let fast = self
            .last
            .replace(now)
            .is_some_and(|t| now.duration_since(t) <= std::time::Duration::from_millis(10));
        if ready
            && fast
            && now.duration_since(*self.start.get_or_insert(now))
                < std::time::Duration::from_millis(8)
        {
            return true;
        }
        self.start = None;
        false
    }
}
#[test]
fn sse_deadline() {
    let mut clock = BurstClock::default();
    let now = Instant::now();
    for (ms, ready, hold) in [
        (0, true, false),
        (10, true, true),
        (17, true, true),
        (18, true, false),
        (19, true, true),
        (20, false, false),
        (31, true, false),
    ] {
        assert_eq!(
            clock.hold(now + std::time::Duration::from_millis(ms), ready),
            hold
        );
    }
}
#[test]
#[ignore = "SSE formatting microbenchmark"]
fn sse_throughput() {
    let format = crate::api::ChatChunkFast::new(&crate::api::ChatMeta {
        id: "id".into(),
        model: "test".into(),
        created: 0,
        fingerprint: "fp".into(),
    });
    for width in [1, 16] {
        let mut clock = BurstClock::default();
        let mut text = String::with_capacity(128);
        let mut frames = 0;
        let start = Instant::now();
        for i in 1..=1_000_000 {
            text.push_str(" word");
            if !clock.hold(Instant::now(), i % width != 0) {
                std::hint::black_box(format.sse_text_delta("", &text));
                text.clear();
                frames += 1;
            }
        }
        println!(
            "width {width}, frames {frames}, tokens/s {:.0}",
            1e6 / start.elapsed().as_secs_f64()
        );
    }
}

/// One generation between its prefill and its end: every local of the decode loop, so the loop can
/// stop at a token boundary and go on later with exactly the state an uninterrupted loop has.
pub struct GenRun {
    thermal: sched::thermal::PrefillPacer,
    telemetry: Turn<'static>,
    tool_sam: Option<Box<crate::tool_sam::ToolSam>>,
    remote: Option<Box<crate::mesh_dispatch::MeshDispatch>>,
    oracle: Option<Box<crate::compiler_oracle::CompilerOracle>>,
    series: Option<Box<crate::series::Series>>,
    triple: Option<model::triple::Lookahead>,
    receipt: Option<Box<crate::prefix_store::Sha256>>,
    next_score: Option<f32>,
    compact_scores: bool,
    audit: Option<crate::prefix_store::Sha256>,
    auto_horizon: bool,
    t0: Instant,
    stats0: crate::cache::CacheStats,
    n_cached: usize,
    prompt_replay: bool,
    prompt_ms: f64,
    prefill_only: bool,
    thinking_budget: Option<crate::thinking_budget::Budget>,
    forced_tool: Option<crate::forced_tool::ForcedTool>,
    /// start of the decode loop (predicted_ms)
    t1: Instant,
    /// the engine's (drafted, accepted) counters at the loop start
    spec0: (u64, u64),
    copy_until: usize,
    greedy: bool,
    /// this request may speculate (greedy, or sampled with `Worker::mtp_sampled`)
    spec_ok: bool,
    legacy: bool,
    fast: bool,
    max_d: usize,
    spec_table: Option<SpecTable>,
    mtp_max_ctx: Option<usize>,
    /// depth last set on the engine
    cur_depth: usize,
    ev: Option<Box<crate::ev_depth::Controller>>,
    heal_prefix: Option<Vec<u8>>,
    next_tok: Option<u32>,
    logits: Vec<f32>,
    spec_q: std::collections::VecDeque<(u32, NextRow)>,
    spec_used: usize,
    sampler: Sampler,
    // Pending bytes owned entirely by the prompt until output extends them.
    seeded_tail: usize,
    dec: StreamDecoder,
    generated: String,
    burst_clock: BurstClock,
    n_sent: usize,
    tokens: Vec<Token>,
    probs_all: Vec<TokenProbs>,
    probs_sent: usize,
    stop: StopType,
    stopping_word: String,
    truncated: bool,
    n_decoded: usize,
    diag: bool,
    dg: DiagSplit,
    tk: Instant,
    /// what the prefill decided (worker fields written in `prefill_head`, read at the end)
    snap_chosen: Option<usize>,
    snap_why: Option<&'static str>,
    last_resume: (&'static str, f64),
    last_preload_ms: Option<f64>,
    cache_src: &'static str,
    adaptive: crate::adaptive_drafter::Controller,
    /// tokens the last verify drafted (engine counter delta; 0 = no verify yet): with `spec_used`
    /// (its drafts the loop consumed) what an acceptance guard reads
    last_drafted: u64,
    /// this generation's MTP acceptance guard (a copy of `Worker::mtp_guard`)
    guard: Option<crate::mtp_guard::MtpGuard>,
    /// fair slicing: (drafted, accepted) of the slices before the current one (the engine's
    /// counters are global, other generations move them while this one is suspended)
    draft_acc: (u64, u64),
    fair_yields: u32,
    fair_wait_ms: f64,
    prefill_wait_ms: f64,
    /// the request's restore phase and the checkpoints it took before the loop (`timings`)
    restore_ms: f64,
    ckpt_ms: f64,
    /// the last suspend + resume took this long (ms)
    switch_ms: f64,
    /// a hold failed (engine error): this run does not yield again
    no_yield: bool,
    /// v0.5.19: active JSON Schema constrained automaton + fast-forward queue.
    json_state: Option<crate::json_ff::JsonConstrainedState>,
    json_tree: Option<crate::json_ff::DecisionTree>,
    json_limit: usize,
    json_ff_tokens: usize,
    json_ff_jumps: usize,
}

impl GenRun {
    fn decode_piece(&mut self, piece: &[u8]) -> String {
        if !piece.is_empty() {
            self.seeded_tail = 0;
        }
        self.dec.push(piece)
    }

    fn set_next_row(&mut self, row: NextRow, engine: &mut impl Engine) {
        match row {
            NextRow::Logits(r) => engine.recycle_logits(std::mem::replace(&mut self.logits, r)),
            NextRow::Winner(w) => {
                self.next_tok = Some(w.token);
                self.next_score = Some(w.score);
            }
            NextRow::Argmax(g) => self.next_tok = Some(g),
            NextRow::Sampled(g, r) => {
                engine.recycle_logits(std::mem::replace(&mut self.logits, r));
                self.next_tok = Some(g);
            }
        }
    }

    /// F82 context-adaptive MTP: the depth is decided at every new verify from the context the
    /// verify starts at (request override, else the tune table's bucket, else the engine's depth;
    /// 0 at or beyond --mtp-max-ctx). Drafts only: the output is identical at any depth, and with
    /// depth 0 the token goes through `decode`, which keeps the MTP state following every token,
    /// so speculation can switch off and on inside one reply.
    fn depth_at(&self, p: &GenParams, n_past: usize) -> usize {
        if self.mtp_max_ctx.is_some_and(|m| n_past >= m) {
            return 0;
        }
        p.spec_depth
            .or_else(|| self.spec_table.as_ref().map(|t| t.depth_for(n_past)))
            .unwrap_or(self.max_d)
            .min(self.max_d)
    }
}

/// A generation that runs in slices (fair slicing, `fair.rs`): [`Worker::generate_start`],
/// [`Worker::generate_slice`] until it returns a result, or [`Worker::generate_abort`].
pub struct SlicedRun<S> {
    // Keep the prefill guard for the first decode slice. Suspended runs release it.
    first_qos: Option<sched::CpuDmaLatencyGuard>,
    prefill: Option<PrefillRun>,
    run: Option<GenRun>,
    held: Option<Suspended<S>>,
}

impl<S> SlicedRun<S> {
    /// Suspended: its session is held outside the engine.
    pub fn suspended(&self) -> bool {
        self.held.is_some()
    }
    /// Times it yielded so far.
    pub fn yields(&self) -> u32 {
        self.run.as_ref().map_or(0, |r| r.fair_yields)
    }
    /// The last suspend + resume took this long (ms; 0 before the first).
    pub fn switch_ms(&self) -> f64 {
        self.run.as_ref().map_or(0.0, |r| r.switch_ms)
    }
}

// Keep the original checkpoint and batching schedule across worker switches.
// In particular, a resumed message must still use its original grid origin.
enum PromptStart {
    Repeat(Vec<f32>, usize),
    Evaluate(PrefillPlan),
}

struct PrefillPlan {
    cached: usize,
    grid_base: usize,
    segment_start: usize,
    aligned: bool,
    off_grid: bool,
    splits: std::vec::IntoIter<(usize, Option<u8>)>,
}

struct PrefillRun {
    telemetry: Turn<'static>,
    plan: PrefillPlan,
    started: Instant,
    stats: crate::cache::CacheStats,
    yields: u32,
    wait_ms: f64,
    snap: Option<usize>,
    why: Option<&'static str>,
    source: &'static str,
    resume: (&'static str, f64),
    preload: Option<f64>,
    restore_ms: f64,
    ckpt_ms: f64,
}

/// A suspended run's session: the held state with the worker fields that describe it.
struct Suspended<S> {
    local: HeldLocal<S>,
    persisted_head: Option<String>,
    /// when it was suspended (fair_wait_ms)
    at: Instant,
    /// the cache's counters then
    stats: crate::cache::CacheStats,
    bytes: usize,
}

fn retain_resident_splits(splits: &mut Vec<(usize, Option<u8>)>, eligible: impl Fn(usize) -> bool) {
    let first = splits
        .iter()
        .filter_map(|&(pos, prio)| {
            (prio == Some(crate::cache::PRIO_ANCHOR) && eligible(pos)).then_some(pos)
        })
        .min();
    splits.retain(|&(pos, _)| first.is_some_and(|start| pos >= start));
}

#[cfg(test)]
mod v055_ttft_tests {
    use super::*;
    use crate::cache::{PRIO_ANCHOR, PRIO_PRETHINK};
    use crate::engine::StubEngine;
    use crate::prefix_store::PrefixStore;
    use crate::sampling::SamplingParams;
    use crate::tests_echo::synth_tokenizer;

    #[test]
    fn repeated_progress_at_a_durable_head_does_no_io() {
        let root = tempfile::tempdir().unwrap();
        let mut w = crate::tests_state::fill(root.path(), 1 << 40, &[1024]);
        w.persist_every = 256;
        w.state_dirty = true;
        let before = w.states.as_ref().unwrap().kill.taken();
        w.persist_progress(&GenParams::default());
        assert_eq!(w.progress_mark, 1024);
        assert_eq!(w.states.as_ref().unwrap().kill.taken(), before);
    }

    #[tokio::test]
    async fn park_stages_one_head_while_writer_is_gated() {
        let root = tempfile::tempdir().unwrap();
        let st = crate::tests_state_v013::srv(false, &[], Some(root.path()));
        let tokens = crate::tests_state_p2b::toks(1024, 4);
        {
            let _gate = st.persist_gate.lock().unwrap();
            let mut w = st.lock_worker();
            w.persist_owner
                .get_or_init(|| std::sync::Arc::downgrade(&st));
            w.engine.prefill(&tokens).unwrap();
            w.cache.appended(&tokens);
            let mut prior = w.stage_persist(None).unwrap();
            w.writing_head = Some((prior.epoch, prior.n));
            w.engine.prefill(&[5]).unwrap();
            w.cache.appended(&[5]);
            let p = GenParams {
                cache_prompt: true,
                ..Default::default()
            };
            w.park_to_states(&[], &p);
            assert!(w.park_pending);
            let busy = w.states.as_ref().unwrap().inflight.clone();
            assert!(busy.lock().unwrap().values().any(|n| *n == 2));
            prior.release();
            prior.release();
            drop(prior);
            w.writing_head = None;
            assert!(busy.lock().unwrap().values().all(|n| *n == 1));
            w.cache.epoch += 1;
            assert_eq!(w.park_to_states(&[], &p), 0.);
            assert_eq!(st.work.load(std::sync::atomic::Ordering::SeqCst), 1);
            assert!(w.states.as_ref().unwrap().manifests.is_empty());
        }
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while st.work.load(std::sync::atomic::Ordering::SeqCst) > 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let w = st.lock_worker();
        assert!(!w.park_pending);
        let store = w.states.as_ref().unwrap();
        assert_eq!(store.stats.snaps_written, 1);
        assert!(store.inflight.lock().unwrap().is_empty());
        assert_eq!(store.newest_plan(None).unwrap().snap.pos, tokens.len() + 1);
    }

    #[test]
    fn healing_stream_preserves_boundary_and_isolates_cache() {
        use tokenizer::gguf_meta::Meta;
        for (prior, prefix, full, winner, suffix) in [
            ("P", "hel", "hello", 4, "lo"),
            ("P", "\"na", "\"name\":", 4, "me\":"),
            ("P", "Ã", "Ã©x", 4, "éx"),
            // E9 | 9B | AA is a single scalar split across three pieces.
            ("é", "Ľ", "Ľªx", 4, "雪x"),
            // Re-selecting the original token at the length limit adds no bytes.
            ("P", "Ã", "Ã©x", 3, ""),
            ("é", "Ľ", "Ľªx", 3, ""),
        ] {
            let pieces = ["<s>", "</s>", prior, prefix, full];
            let tok = Tokenizer::from_metadata(&std::collections::HashMap::from([
                ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
                ("tokenizer.ggml.pre".into(), Meta::Str("minicpm5".into())),
                (
                    "tokenizer.ggml.tokens".into(),
                    Meta::Array(pieces.iter().map(|s| Meta::Str(s.to_string())).collect()),
                ),
                (
                    "tokenizer.ggml.token_type".into(),
                    Meta::Array([3, 3, 1, 1, 1].map(Meta::Int).to_vec()),
                ),
                ("tokenizer.ggml.merges".into(), Meta::Array(vec![])),
                ("tokenizer.ggml.bos_token_id".into(), Meta::UInt(0)),
                ("tokenizer.ggml.eos_token_id".into(), Meta::UInt(1)),
            ]))
            .unwrap();
            let mut w = Worker::new(StubEngine::new(128, 5, 1, vec![winner]), 2);
            w.cache.park_budget = 1 << 20;
            let mut gp = GenParams {
                n_predict: 1,
                ..Default::default()
            };
            gp.sampling.temperature = 0.;
            let cold = w.generate(&tok, &[2, 3], &gp, &mut |_| true).unwrap();
            let cached = w.cache.tokens.clone();
            gp.token_heal = true;
            gp.n_probs = 5;
            let mut stream = String::new();
            let healed = w
                .generate(&tok, &[2, 3], &gp, &mut |p| {
                    stream.push_str(&p.text);
                    true
                })
                .unwrap();
            assert_eq!(healed.tokens, [winner]);
            assert!(!healed.probs[0].top.is_empty());
            assert!(healed.probs[0].top.iter().all(|p| matches!(p.id, 3 | 4)));
            assert_eq!(healed.n_prompt, 2);
            assert_eq!(stream, healed.text);
            assert_eq!(stream, suffix);
            let mut reconstructed = tok.decode_bytes(&[2, 3], false);
            reconstructed.extend_from_slice(&tok.piece(winner, false)[tok.piece(3, false).len()..]);
            assert_eq!(reconstructed, tok.decode_bytes(&[2, winner], false));
            assert_eq!(cached, w.cache.tokens);
            gp.token_heal = false;
            assert_eq!(
                cold.text,
                w.generate(&tok, &[2, 3], &gp, &mut |_| true).unwrap().text
            );
        }
    }

    #[test]
    fn nano_full_prefix_restart_and_private_requests() {
        let dir = tempfile::tempdir().unwrap();
        let shared = nemoexp::mini_engine().shared();
        let open = || {
            let mut nano = crate::nemo::Nano::fixture(shared.new_session().unwrap());
            nano.prefixes = Some(nemoexp::PrefixStore::new(dir.path().into(), 1 << 24, 8, 4));
            let mut w = Worker::new(nano, 4);
            w.ubatch = 12;
            w
        };
        let mut prompt: Vec<_> = (0..21).map(|i| i % 16).collect();
        let p = GenParams::default();
        let private = GenParams {
            cache_prompt: false,
            ephemeral: true,
            ..Default::default()
        };
        let bits =
            |row: Option<Vec<f32>>| row.unwrap().iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let (_, cold) = open()
            .prefill_prompt(&prompt, &private, true, None)
            .unwrap();
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
        let (_, first) = open().prefill_prompt(&prompt, &p, true, None).unwrap();
        assert_eq!(bits(first), bits(cold));
        for (k, index) in [(21, None), (16, Some(18)), (8, Some(12))] {
            if let Some(i) = index {
                prompt[i] ^= 1;
            }
            let mut warm = open();
            let (cached, row) = warm.prefill_prompt(&prompt, &p, true, None).unwrap();
            assert_eq!(cached, k);
            assert_eq!(warm.engine.evaluated_tokens(), (21 - k) as u64);
            drop(warm);
            let (cached, cold) = open()
                .prefill_prompt(&prompt, &private, true, None)
                .unwrap();
            assert_eq!(cached, 0);
            assert_eq!(bits(row), bits(cold));
        }
    }

    #[test]
    fn nano_cold_restart_reuses_exact_anchor() {
        use crate::nemo::Nano;
        let dir = tempfile::tempdir().unwrap();
        let model = nemoexp::mini_engine();
        let shared = model.shared();
        drop(model);
        let open = || {
            let mut w = Worker::new(Nano::fixture(shared.new_session().unwrap()), 4);
            w.ubatch = 8;
            w.store = Some(
                PrefixStore::open(dir.path(), w.engine.state_id().unwrap(), 1 << 24, 8).unwrap(),
            );
            w
        };
        let mut p = GenParams {
            first_user: Some(16),
            ..Default::default()
        };
        let mut prompt: Vec<_> = (0..21).map(|x| x % 16).collect();
        let mut w = open();
        assert_eq!(w.prefill_head(&prompt, &p).unwrap(), 0);
        let store = w.store.as_mut().unwrap();
        store.flush();
        assert_eq!(store.best(&prompt, 20), Some(16));
        drop(w);
        prompt[16..].copy_from_slice(&[8, 7, 6, 5, 4]);
        let mut w = open();
        assert_eq!(w.prefill_head(&prompt, &p).unwrap(), 16);
        assert_eq!(w.engine.evaluated_tokens(), 4);
        let row = w
            .engine
            .decode(prompt[20])
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>();
        drop(w);
        let mut cold = open();
        p.cache_prompt = false;
        assert_eq!(cold.prefill_head(&prompt, &p).unwrap(), 0);
        assert_eq!(cold.engine.evaluated_tokens(), 20);
        assert_eq!(
            row,
            cold.engine
                .decode(prompt[20])
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        );
        prompt[0] = 9;
        cold.prefill_head(&prompt, &p).unwrap();
        let store = cold.store.as_mut().unwrap();
        store.flush();
        assert_eq!(store.n_entries(), 1);
    }

    #[test]
    fn resident_prefill_keeps_the_same_tail_as_an_anchor_restore() {
        let mut splits = vec![
            (13, None),
            (2122, Some(PRIO_ANCHOR)),
            (2132, None),
            (2134, Some(PRIO_PRETHINK)),
        ];
        let resumed = splits[2..].to_vec();
        let mut ineligible = splits.clone();
        retain_resident_splits(&mut splits, |pos| pos >= 128);
        assert_eq!(splits[0], (2122, Some(PRIO_ANCHOR)));
        assert_eq!(&splits[1..], resumed);
        retain_resident_splits(&mut ineligible, |_| false);
        assert!(ineligible.is_empty());
    }

    #[test]
    fn prefill_rewind_follows_cold_splits() {
        let p = GenParams {
            first_user: Some(891),
            msg_starts: vec![1, 911, 919],
            pre_think: Some(917),
            ..Default::default()
        };
        let rewind = |limit, u, messages, think| p.prefill_rewind(limit, 920, u, messages, think);
        assert_eq!(rewind(897, 2048, true, true), 895);
        assert_eq!(rewind(897, 2048, false, true), 896);
        assert_eq!(rewind(903, 10, true, true), 901);
        assert_eq!(rewind(911, 2048, true, true), 911);
        assert_eq!(rewind(919, 2048, true, true), 917);
        assert_eq!(rewind(918, 2048, true, false), 915);
    }

    #[test]
    fn prompt_echo_excludes_generated_history() {
        let echo = [1, 2, 3, 4, 5, 6];
        assert!(echoes_prompt(&[1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5], &echo));
        assert!(!echoes_prompt(
            &[7, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5],
            &[1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6]
        ));
        assert!(!echoes_prompt(&echo, &[]));
    }

    #[test]
    fn neural_tail_reserves_bonus_without_limiting_open_ended_requests() {
        assert_eq!(neural_tail_budget(32, 24), 7);
        assert_eq!(neural_tail_budget(32, 29), 2);
        assert_eq!(neural_tail_budget(32, 31), 0);
        assert_eq!(neural_tail_budget(32, 32), 0);
        assert_eq!(neural_tail_budget(-1, 99), usize::MAX);
    }

    #[test]
    fn wide_opening_copy_bridges_explanation_without_extending_late_hits() {
        let first = copy_deadline(COPY_PROBE, 17, true);
        assert_eq!(first, 256);
        assert_eq!(copy_deadline(first, 40, true), first);
        assert_eq!(copy_deadline(first, 240, true), 304);
        assert_eq!(copy_deadline(COPY_PROBE, 17, false), 81);
        assert_eq!(copy_deadline(0, 21, true), 85);
        assert_eq!(copy_deadline(0, usize::MAX, true), usize::MAX);
    }

    #[test]
    fn horizon_edit_window() {
        assert!(edit_candidate(256, 257));
        assert!(edit_candidate(324, 337));
        assert!(edit_candidate(376, 391));
        assert!(edit_candidate(256, 288));
        assert!(!edit_candidate(0, 323));
        assert!(!edit_candidate(255, 256));
        assert!(!edit_candidate(256, 289));
        assert!(!edit_candidate(256, 256));
    }

    fn greedy() -> GenParams {
        GenParams {
            n_predict: 4,
            sampling: SamplingParams {
                temperature: 0.0,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "requires MiniCPM5 and OXE_METAL_CHAIN=on"]
    fn mini_chain_stream_rewind() {
        let path = std::path::PathBuf::from(std::env::var_os("OXE_TEST_MODEL").unwrap());
        let tok = tokenizer::Tokenizer::from_gguf(&path).unwrap();
        let eng = crate::oxe_engine::OxeEngine::open_head(
            &path,
            None,
            &[0, 1, 2, 3, 4, 5, 6, 7],
            None,
            512,
            512,
            0,
        )
        .unwrap();
        assert_eq!(eng.spec_max_depth(), 7);
        let mut w = Worker::new(eng, 2);
        let prompt = tok.encode("A boat drifted through the fog.", true, true);
        let mut params = greedy();
        params.n_predict = 24;
        params.ignore_eos = true;
        params.spec_depth = Some(0);
        let plain = w.generate(&tok, &prompt, &params, &mut |_| true).unwrap();
        params.spec_depth = Some(7);
        let mut sent = 0;
        let _ = w.generate(&tok, &prompt, &params, &mut |_| {
            sent += 1;
            sent < 2
        });
        assert_eq!(sent, 2);
        assert_eq!(w.engine.n_past(), w.cache.tokens.len());
        let replay = w.generate(&tok, &prompt, &params, &mut |_| true).unwrap();
        assert_eq!(plain.tokens, replay.tokens);
        assert_eq!(w.engine.n_past(), w.cache.tokens.len());
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "requires MiniCPM5, DSpark, OXE_EV_DEPTH=1 and OXE_SHADOW_STRICT=on"]
    fn metal_shadow_and_spec_cost() {
        let path = std::path::PathBuf::from(std::env::var_os("OXE_TEST_MODEL").unwrap());
        let draft = std::path::PathBuf::from(std::env::var_os("OXE_TEST_DRAFT").unwrap());
        let tok = tokenizer::Tokenizer::from_gguf(&path).unwrap();
        let eng = crate::oxe_engine::OxeEngine::open_head(
            &path,
            Some(&draft),
            &[0, 1, 2, 3, 4, 5, 6, 7],
            None,
            512,
            512,
            15,
        )
        .unwrap();
        let mut w = Worker::new(eng, 2);
        let prompt = tok.encode("A boat drifted through the fog.", true, true);
        let mut params = greedy();
        params.ignore_eos = true;
        params.n_predict = 64;
        params.ephemeral = true;
        params.cache_prompt = false;
        params.spec_depth = None;
        assert!(
            crate::ev_depth::Controller::for_request(&w.engine, &params, false, false).is_some()
        );
        let priced = w.generate(&tok, &prompt, &params, &mut |_| true).unwrap();
        params.spec_depth = Some(0);
        let plain = w.generate(&tok, &prompt, &params, &mut |_| true).unwrap();
        assert_eq!(priced.tokens, plain.tokens);
        assert_eq!(plain.tokens.len(), 64);
        eprintln!(
            "spec_cost ms={} plain ms={}",
            priced.timings.predicted_ms, plain.timings.predicted_ms
        );
        assert!(w.cache.tokens.is_empty());
        params.spec_depth = None;
        params.fast_mode =
            FastMode::NearLossless(crate::engine::FastConfig::default_near_lossless());
        let before = crate::shadow_strict::status()["rows"].as_u64().unwrap();
        w.generate(&tok, &prompt, &params, &mut |_| true).unwrap();
        let after = crate::shadow_strict::status();
        eprintln!("shadow {after}");
        assert!(after["rows"].as_u64().unwrap() > before);
        assert!(w.trace_logits.is_none() && w.cache.tokens.is_empty());
    }

    #[test]
    fn shadow_strict_worker_isolation() {
        let tok = synth_tokenizer();
        let mut w = Worker::new(
            StubEngine::new(4096, tok.n_vocab(), tok.eos.unwrap(), vec![10, 11, 12, 13]),
            4,
        );
        w.shadow.mode = "on";
        let mut p = greedy();
        p.fast_mode = FastMode::NearLossless(crate::engine::FastConfig::default_near_lossless());
        let mut emitted = Vec::new();
        let result = w
            .generate(&tok, &[20, 21], &p, &mut |part| {
                emitted.push(part.token);
                true
            })
            .unwrap();
        assert_eq!(result.tokens, vec![10, 11, 12, 13]);
        assert!(emitted.len() <= 4);
        assert!(w.trace_logits.is_none());
        assert_eq!(w.engine.fast_mode, FastMode::Strict);
        assert!(w.engine.decode_fast_modes.len() >= 9);
        w.shadow.stopped = true;
        let n = w.engine.decode_fast_modes.len();
        w.generate(&tok, &[22, 23], &p, &mut |_| true).unwrap();
        assert!(w.engine.decode_fast_modes[n..]
            .iter()
            .all(|m| *m == FastMode::Strict));
    }
    #[test]
    fn agent_boundary_survives_short_tool_hops_and_repeated_edits() {
        assert_eq!(
            agent_points(&[80, 1100, 1120, 1160], &[1120], 8, Some(80), None),
            [1120, 1100]
        );
        let tok = synth_tokenizer();
        let mut w = Worker::new(
            StubEngine::new(4096, tok.n_vocab(), tok.eos.unwrap(), vec![10, 11, 12]),
            12,
        );
        w.msg_split = true;
        let mut gp = greedy();
        gp.first_user = Some(80);
        gp.msg_starts = vec![0, 80];
        gp.msg_starts.extend((1100..1400).step_by(20));
        let mut prompt = vec![20; 1400];
        w.generate(&tok, &prompt, &gp, &mut |_| true).unwrap();
        assert!(w.cache.has_snapshot_at(1100));
        gp.msg_starts.extend((1400..1500).step_by(20));
        prompt.resize(1500, 21);
        w.generate(&tok, &prompt, &gp, &mut |_| true).unwrap();
        for edit in [22, 23] {
            prompt[1105] = edit;
            let r = w.generate(&tok, &prompt, &gp, &mut |_| true).unwrap();
            assert_eq!(r.timings.cache_n, 1100);
            assert!(w.cache.snapshot_info().len() <= 12);
        }
    }

    #[test]
    fn idle_reprefill_works_under_msg_split_with_64_tok_floor_and_keeps_prethink() {
        let tok = synth_tokenizer();
        let mut w = Worker::new(
            StubEngine::new(16384, tok.n_vocab(), tok.eos.unwrap(), vec![10, 11, 12]),
            12,
        );
        w.msg_split = true;
        w.ubatch = 2048;

        // 1. PRIO_PRETHINK must be placed under msg_split (previously skipped when msg_split=true).
        let prompt1: Vec<u32> = (10..90).collect();
        let mut gp1 = greedy();
        gp1.first_user = Some(40);
        gp1.msg_starts = vec![0, 40, 70];
        gp1.pre_think = Some(76);
        gp1.query_start = true;
        w.generate(&tok, &prompt1, &gp1, &mut |_| true).unwrap();
        let info = w.cache.snapshot_info();
        assert!(
            info.contains(&(40, PRIO_ANCHOR)),
            "anchor must be at first_user=40: {info:?}"
        );
        assert!(
            info.contains(&(76, PRIO_PRETHINK)),
            "PRIO_PRETHINK must stay active under msg_split: {info:?}"
        );

        // 2. Idle re-prefill under msg_split with ubatch=2048 and only 100 uncached tokens
        //    (e.g. a <think>-stripped turn): must run (>= 64 floor) instead of bailing with 0!
        let mut hist = prompt1[..76].to_vec();
        hist.extend(100u32..200u32); // 100 uncached tokens << 2048 ubatch
        let mut gp_idle = greedy();
        gp_idle.first_user = Some(40);
        gp_idle.msg_starts = vec![0, 40, 70];
        let evaluated = w.prefill_idle(&hist, &gp_idle).unwrap();
        assert_eq!(
            evaluated, 100,
            "idle re-prefill under msg_split must evaluate the 100 uncached tokens"
        );
        assert_eq!(w.cache.tokens, hist);

        // Next turn starting with `hist` hits 100% live cache (0 recompute of `hist`)!
        let mut prompt2 = hist.clone();
        prompt2.extend(210u32..220u32);
        let mut gp2 = greedy();
        gp2.first_user = Some(40);
        gp2.msg_starts = vec![0, 40, 70, hist.len()];
        let r2 = w.generate(&tok, &prompt2, &gp2, &mut |_| true).unwrap();
        assert_eq!(r2.timings.cache_n, hist.len());

        // 3. Below 64 uncached tokens under ubatch=2048: idle re-prefill skips cleanly.
        let mut tiny_hist = prompt2.clone();
        tiny_hist.extend(230u32..240u32); // only 10 new tokens (< 64)
        assert_eq!(w.prefill_idle(&tiny_hist, &gp_idle).unwrap(), 0);
    }

    #[test]
    fn pressure_fallback_disables_open_prefix_and_session_stores() {
        let dir = tempfile::tempdir().unwrap();
        let tok = synth_tokenizer();
        let mut w = Worker::new(
            StubEngine::new(4096, tok.n_vocab(), tok.eos.unwrap(), vec![10, 11]),
            12,
        );
        let id = w.engine.state_id().unwrap();
        w.store = Some(PrefixStore::open(dir.path(), id, 1 << 24, 32).unwrap());
        w.msg_split = true;
        let prompt: Vec<u32> = (20..100).collect();
        let mut gp = greedy();
        gp.first_user = Some(48);
        gp.msg_starts = vec![0, 48];
        w.generate(&tok, &prompt, &gp, &mut |_| true).unwrap();
        w.store.as_mut().unwrap().flush();
        assert!(w.store.as_ref().unwrap().contains(&prompt[..48]));
        w.cache.reset(&mut w.engine);
        w.engine.pressure_fallback = true;
        assert_eq!(w.load_stored(false, &prompt, 0, None), 0);
        let other: Vec<u32> = (110..190).collect();
        w.generate(&tok, &other, &gp, &mut |_| true).unwrap();
        assert!(!w.store.as_ref().unwrap().contains(&other[..48]));
        w.sessions = w.store.take();
        w.legacy_writes = true;
        assert_eq!(w.load_stored(true, &prompt, 0, None), 0);
        assert_eq!(w.persist_sessions(), 0);
    }

    #[test]
    fn prio_anchor_saves_asynchronously_without_blocking_and_seeds_cold_restart() {
        let dir = std::env::temp_dir().join(format!(
            "oxe-v055-async-anchor-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let tok = synth_tokenizer();
        let id = "v055-async-anchor-id".to_string();

        let mut w = Worker::new(
            StubEngine::new(4096, tok.n_vocab(), tok.eos.unwrap(), vec![10, 11]),
            12,
        );
        w.msg_split = true;
        w.ubatch = 2048;
        w.store = Some(PrefixStore::open(&dir, id.clone(), 1 << 24, 32).unwrap());

        let prompt: Vec<u32> = (20..100).collect();
        let mut gp = greedy();
        gp.first_user = Some(48);
        gp.msg_starts = vec![0, 48];
        w.generate(&tok, &prompt, &gp, &mut |_| true).unwrap();
        // Immediately queued/tracked via save_async.
        assert!(w.store.as_ref().unwrap().contains(&prompt[..48]));
        w.store.as_mut().unwrap().flush();
        assert_eq!(w.store.as_ref().unwrap().n_entries(), 1);

        // Cold worker restores anchor from disk AND seeds WorkspaceSam!
        let ws_store = std::sync::Arc::new(crate::workspace_sam::WorkspaceSamStore::with_limits(
            true, 8, 4096,
        ));
        let scope = crate::workspace_sam::WorkspaceSamScope::new(
            crate::workspace_sam::WorkspaceSamKey::new(1, "anchor-cold"),
            ws_store,
        );
        let mut w2 = Worker::new(
            StubEngine::new(4096, tok.n_vocab(), tok.eos.unwrap(), vec![10, 11]),
            12,
        );
        w2.msg_split = true;
        w2.ubatch = 2048;
        w2.store = Some(PrefixStore::open(&dir, id, 1 << 24, 32).unwrap());
        let mut gp2 = gp.clone();
        gp2.sam_scope = Some(scope.clone());
        let r2 = w2.generate(&tok, &prompt, &gp2, &mut |_| true).unwrap();
        assert_eq!(r2.timings.cache_n, 48);

        let mut draft = Vec::new();
        assert!(
            scope.try_draft_min_avail(&prompt[10..18], 6, 4, 15, &mut draft),
            "PrefixStore::load on cold restart must seed WorkspaceSam"
        );
        assert_eq!(&draft[..15], &prompt[18..33]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn fast_expert_prompt_isolated_from_strict_replay() {
        let tok = synth_tokenizer();
        let worker = || {
            Worker::new(
                StubEngine::new(4096, tok.n_vocab(), tok.eos.unwrap(), vec![20, 21, 22]),
                12,
            )
        };
        let prompt: Vec<_> = (0..300).map(|i| 30 + i % 180).collect();
        let mut fast = greedy();
        fast.fast_mode = FastMode::NearLossless(crate::engine::FastConfig::default_near_lossless());
        for tail in [true, false] {
            let mut w = worker();
            w.engine.fast_experts = true;
            w.strict_t1_tail = tail;
            w.ubatch = 64;
            w.generate(&tok, &prompt, &fast, &mut |_| true).unwrap();
            assert_eq!(w.cache.fast_taint_pos, Some(0));
            assert_eq!(w.prefill_idle(&prompt, &greedy()).unwrap(), 0);
            assert_eq!(w.cache.fast_taint_pos, Some(0));
            assert!(w
                .engine
                .prefill_fast_modes
                .iter()
                .all(|m| *m == FastMode::Strict));
            let strict = w.generate(&tok, &prompt, &greedy(), &mut |_| true).unwrap();
            assert_eq!(strict.timings.cache_n, 0);
            assert_eq!(w.cache.strict_taint_pos(), None);
            assert_eq!(
                strict.tokens,
                worker()
                    .generate(&tok, &prompt, &greedy(), &mut |_| true)
                    .unwrap()
                    .tokens
            );
        }
    }

    #[test]
    fn fast_mode_prefills_strictly_resets_on_done_and_cancel_and_isolates_kv_and_state_store() {
        use crate::engine::{FastConfig, FastMode};
        use crate::state_store::{Identity, StateStore};
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;

        let tok = synth_tokenizer();
        let strict_ids = collect_strict_tokens(&tok);
        assert!(strict_ids.contains(&tok.eos.unwrap()));
        for special in [
            "<|im_end|>",
            "<|endoftext|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
        ] {
            if let Some(id) = tok.token_id(special) {
                assert!(
                    strict_ids.contains(&id),
                    "strict_tokens must contain {special} ({id})"
                );
            }
        }

        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
            "../../target/tests-v0510-fast-state-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let reply_toks = vec![20, 21, 22, 23, 24, 25];
        let mut eng = StubEngine::new(4096, tok.n_vocab(), tok.eos.unwrap(), reply_toks.clone());
        eng.set_strict_tokens(&strict_ids);
        let mut w = Worker::new(eng, 12);
        w.ubatch = 64;
        let ident = Identity::new(
            "test-model",
            &w.engine.state_id().unwrap(),
            w.ubatch,
            "",
            "test-build",
            false,
        );
        let mut st = StateStore::open(&dir, ident, 1 << 26, 3600, true).unwrap();
        // Exercise the taint boundary even on small test volumes. The
        // production free-space guard would otherwise skip this tiny write.
        st.min_free_bytes = 0;
        st.min_tokens = 64;
        w.states = Some(st);

        // 1. Run a Fast request over a 300-token prompt (> 256 state_store BLOCK).
        let prompt1: Vec<u32> = (0..300).map(|i| 30 + (i % 180) as u32).collect();
        let fast_cfg = FastConfig::default_near_lossless();
        let mut gp_fast = greedy();
        gp_fast.n_predict = 6;
        gp_fast.fast_mode = FastMode::NearLossless(fast_cfg);

        let r1 = w.generate(&tok, &prompt1, &gp_fast, &mut |_| true).unwrap();
        assert_eq!(r1.timings.mode, "fast");
        assert_eq!(r1.n_decoded, 6);
        // Prefill MUST run strictly; decode MUST run under NearLossless; engine MUST reset to Strict.
        assert!(!w.engine.prefill_fast_modes.is_empty());
        assert!(
            w.engine
                .prefill_fast_modes
                .iter()
                .all(|m| *m == FastMode::Strict),
            "all prefill calls must run under FastMode::Strict: {:?}",
            w.engine.prefill_fast_modes
        );
        assert!(!w.engine.decode_fast_modes.is_empty());
        assert!(
            w.engine
                .decode_fast_modes
                .iter()
                .all(|m| *m == FastMode::NearLossless(fast_cfg)),
            "decode calls must run under FastMode::NearLossless: {:?}",
            w.engine.decode_fast_modes
        );
        assert_eq!(
            w.engine.fast_mode,
            FastMode::Strict,
            "fast_mode must reset to Strict after completion"
        );
        assert_eq!(
            w.cache.fast_taint_pos,
            Some(prompt1.len()),
            "fast_taint_pos must mark start of fast-decoded suffix"
        );

        // 2. StateStore must NEVER persist fast-tainted suffix: stage_persist returns None, and
        //    persist() clamps head & blocks strictly to <= prompt1.len() (300).
        assert!(w.stage_persist(Some("s1")).is_none());
        let rep = w.persist(Some("s1"), PersistMode::Reply, None);
        assert!(
            rep.head.is_some_and(|h| h <= prompt1.len()),
            "disk state store must clamp head to <= strict prompt_len ({}), got {:?}",
            prompt1.len(),
            rep.head
        );

        // 3. Follow-up Fast turn gets 100% KV reuse across prompt1 + fast_reply!
        let mut prompt2 = prompt1.clone();
        prompt2.extend_from_slice(&r1.tokens[..5]); // tokens decoded into KV (last token hits n_predict before decode)
        let fast_live_len = prompt2.len();
        prompt2.extend_from_slice(&[40, 41, 42]);
        let r2 = w.generate(&tok, &prompt2, &gp_fast, &mut |_| true).unwrap();
        assert_eq!(r2.timings.mode, "fast");
        assert_eq!(
            r2.timings.cache_n, fast_live_len,
            "fast -> fast must reuse 100% of fast-decoded KV"
        );
        assert_eq!(w.cache.fast_taint_pos, Some(prompt1.len()));

        // 4. Follow-up Strict turn MUST clamp KV reuse to <= prompt1.len() (300), keeping 100%
        //    of the strict prompt cached and clearing fast_taint_pos!
        let mut gp_strict = greedy();
        gp_strict.n_predict = 3;
        gp_strict.fast_mode = FastMode::Strict;
        let r3 = w
            .generate(&tok, &prompt2, &gp_strict, &mut |_| true)
            .unwrap();
        assert_eq!(r3.timings.mode, "strict");
        assert_eq!(
            r3.timings.cache_n,
            prompt1.len(),
            "fast -> strict must rewind only the fast-decoded suffix while keeping strict prompt cached"
        );
        assert_eq!(w.cache.fast_taint_pos, None);

        // 5. Cancellation mid-decode under FastMode::NearLossless MUST reset engine back to Strict!
        let cancel = Arc::new(AtomicBool::new(false));
        let mut gp_cancel = gp_fast.clone();
        gp_cancel.cancel = Some(cancel.clone());
        let err = w
            .generate(&tok, &prompt1, &gp_cancel, &mut |p| {
                if p.n_decoded >= 2 {
                    cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                    false
                } else {
                    true
                }
            })
            .unwrap_err();
        assert!(matches!(err, GenError::Cancelled));
        assert_eq!(
            w.engine.fast_mode,
            FastMode::Strict,
            "fast_mode must reset to Strict on cancel"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Check 50,000 draws per temperature against a mismatched draft law.
    #[test]
    fn leviathan_preserves_target_and_rewinds_rejected_suffix() {
        use crate::engine::Engine;
        use crate::sampling::SamplingParams;
        use crate::tests_hotfix::synthetic_tokenizer;

        struct LeviathanStub {
            width: usize,
            published: Vec<u32>,
            n_vocab: usize,
            target_logits: Vec<f32>,
            q_draft: Vec<f32>,
            tokens: Vec<u32>,
            before: Vec<u32>,
            appended: Vec<u32>,
            rng: u64,
            drafted: u64,
            spec_calls: usize,
            rewinds: usize,
        }

        impl LeviathanStub {
            fn draw_q(&mut self) -> u32 {
                let mut r = crate::sampling::next_f64(&mut self.rng);
                for (id, &q) in self.q_draft.iter().enumerate() {
                    r -= q as f64;
                    if r <= 0.0 {
                        return id as u32;
                    }
                }
                15
            }
        }

        impl Engine for LeviathanStub {
            fn spec_max_depth(&self) -> usize {
                3
            }
            fn spec_set_depth(&mut self, depth: usize) {
                self.width = depth;
            }
            type Snapshot = Vec<u32>;
            fn n_ctx(&self) -> usize {
                1024
            }
            fn n_vocab(&self) -> usize {
                self.n_vocab
            }
            fn n_past(&self) -> usize {
                self.tokens.len()
            }
            fn reset(&mut self) {
                self.tokens.clear();
            }
            fn prefill(&mut self, t: &[u32]) -> crate::engine::Result<&[f32]> {
                self.tokens.extend_from_slice(t);
                Ok(&self.target_logits)
            }
            fn decode(&mut self, t: u32) -> crate::engine::Result<&[f32]> {
                self.tokens.push(t);
                Ok(&self.target_logits)
            }
            fn snapshot(&mut self) -> crate::engine::Result<Vec<u32>> {
                Ok(self.tokens.clone())
            }
            fn restore(&mut self, s: &Vec<u32>) -> crate::engine::Result<()> {
                self.tokens = s.clone();
                Ok(())
            }
            fn spec_counters(&self) -> (u64, u64) {
                (self.drafted, 0)
            }
            fn consume_spec_token(&mut self, t: u32) {
                self.published.push(t);
            }
            fn decode_spec_probs(
                &mut self,
                t: u32,
            ) -> crate::engine::Result<Option<(Vec<u32>, Vec<Vec<f32>>, Vec<Vec<f32>>)>>
            {
                self.spec_calls += 1;
                self.before = self.tokens.clone();
                self.tokens.push(t);
                self.appended = vec![t];
                let mut extra = Vec::with_capacity(3);
                let mut rows = vec![self.target_logits.clone()];
                let mut probs = Vec::with_capacity(3);
                for _ in 0..self.width {
                    let d = self.draw_q();
                    extra.push(d);
                    self.tokens.push(d);
                    self.appended.push(d);
                    rows.push(self.target_logits.clone());
                    probs.push(self.q_draft.clone());
                    self.drafted += 1;
                }
                Ok(Some((extra, rows, probs)))
            }
            fn spec_rewind(&mut self, keep: usize) -> crate::engine::Result<()> {
                self.rewinds += 1;
                self.tokens = self.before.clone();
                self.tokens.extend_from_slice(&self.appended[..keep]);
                Ok(())
            }
        }

        let tok = synthetic_tokenizer();
        let n_vocab = tok.n_vocab();
        let mut target_logits = vec![-100.0f32; n_vocab];
        let active_logits = [2.4f32, 1.9, 1.5, 1.1, 0.7, 0.3];
        for (i, &lg) in active_logits.iter().enumerate() {
            target_logits[10 + i] = lg;
        }
        // Deliberately mismatched draft distribution `q_draft` so low-prob target tokens are
        // over-drafted and rejected frequently, exercising exact residual resampling.
        let mut q_draft = vec![0.0f32; n_vocab];
        let q_weights = [0.05f32, 0.08, 0.12, 0.20, 0.25, 0.30];
        for (i, &qw) in q_weights.iter().enumerate() {
            q_draft[10 + i] = qw;
        }

        for (temp, adaptive) in [0.6f32, 0.7, 1.0]
            .into_iter()
            .flat_map(|t| [(t, "off"), (t, "on")])
        {
            let sp = SamplingParams {
                temperature: temp,
                top_k: 6,
                top_p: 1.0,
                min_p: 0.0,
                seed: if temp < 0.8 { 0x517cc1b7 } else { 0x9e3779b9 },
                ..Default::default()
            };
            let expected = target_distribution(&target_logits, &sp);
            assert_eq!(expected.len(), 6);

            let eng = LeviathanStub {
                width: 3,
                published: vec![],
                n_vocab,
                target_logits: target_logits.clone(),
                q_draft: q_draft.clone(),
                tokens: Vec::new(),
                before: Vec::new(),
                appended: Vec::new(),
                rng: 0x1234_5678_9abc_def0 ^ (temp.to_bits() as u64),
                drafted: 0,
                spec_calls: 0,
                rewinds: 0,
            };
            let mut w = Worker::new(eng, 4);
            w.mtp_sampled = true;
            w.adaptive_mode = "off";

            if temp == 0.6 {
                // Anchor 10 makes 11 the winner. Accept 11, then its penalty
                // promotes 12, rejecting the second proposed 11. The next
                // serial decode must see exactly the anchor and first draft.
                w.engine.q_draft.fill(0.);
                w.engine.q_draft[11] = 1.;
                let gp = GenParams {
                    n_predict: 4,
                    ignore_eos: true,
                    cache_prompt: false,
                    sampling: SamplingParams {
                        top_k: 1,
                        repetition_penalty: 2.,
                        ..sp.clone()
                    },
                    ..Default::default()
                };
                let r = w.generate(&tok, &[20, 21, 22], &gp, &mut |_| true).unwrap();
                assert_eq!(r.tokens, [10, 11, 12, 10]);
                assert_eq!(w.engine.tokens, [20, 21, 22, 10, 11, 12]);
                assert_eq!(w.engine.tokens, w.cache.tokens);
                assert_eq!((w.engine.spec_calls, w.engine.rewinds), (1, 1));
                assert_eq!(
                    w.engine.published,
                    [11],
                    "only the consumed suffix reaches WorkspaceSAM"
                );
                w.engine.q_draft.clone_from(&q_draft);
            }

            let mut counts = [0u64; 6];
            // Exercise the same residual resampling gate under a changing proposal budget.
            w.adaptive_mode = adaptive;
            let total_trials = 50_000usize;
            let per_gen = 250usize;
            let n_gens = total_trials / per_gen;
            let prompt = vec![20u32, 21, 22];
            for g in 0..n_gens {
                w.cache.reset(&mut w.engine);
                let gp = GenParams {
                    n_predict: per_gen as i64,
                    ignore_eos: true,
                    cache_prompt: false,
                    sampling: SamplingParams {
                        seed: sp.seed.wrapping_add(g as u64 * 1337),
                        ..sp.clone()
                    },
                    ..Default::default()
                };
                let r = w.generate(&tok, &prompt, &gp, &mut |_| true).unwrap();
                assert_eq!(r.tokens.len(), per_gen);
                assert_eq!(w.engine.tokens, w.cache.tokens);
                for &t in &r.tokens {
                    let idx = (t as usize)
                        .checked_sub(10)
                        .filter(|&k| k < 6)
                        .expect("token outside support");
                    counts[idx] += 1;
                }
            }

            assert!(
                w.engine.spec_calls > 1000 && w.engine.rewinds > 1000,
                "T={temp}: both speculation ({}) and Leviathan rewinds ({}) must execute heavily",
                w.engine.spec_calls,
                w.engine.rewinds
            );

            let n = total_trials as f64;
            let mut tv = 0.0f64;
            let mut chi2 = 0.0f64;
            for (i, &(_, p_exp)) in expected.iter().enumerate() {
                let obs = counts[i] as f64;
                let exp_c = p_exp * n;
                tv += 0.5 * ((obs / n) - p_exp).abs();
                chi2 += (obs - exp_c).powi(2) / exp_c;
            }
            eprintln!(
                "adaptive={adaptive} T={temp} samples={total_trials} TV={tv:.5} chi2={chi2:.3}"
            );
            assert!(
                tv < 0.01,
                "T={temp}: TV distance {tv:.5} too high (counts={counts:?}, expected={expected:?})"
            );
            assert!(
                chi2 < 20.52,
                "T={temp}: chi-square {chi2:.3} exceeds 99.9% critical value 20.52 (counts={counts:?}, expected={expected:?})"
            );
        }
    }

    #[test]
    fn token_lock_tiers_classifies_hard_tight_normal_and_fits_64kib() {
        use crate::engine::{TOKEN_LOCK_HARD, TOKEN_LOCK_NORMAL, TOKEN_LOCK_TIGHT};
        use crate::tests_hotfix::synthetic_tokenizer;

        let tok = synthetic_tokenizer();
        let tiers = build_token_lock_tiers(&tok);
        assert_eq!(tiers.len(), tok.n_vocab().div_ceil(4));
        assert!(tiers.len() <= 65536);

        assert_eq!(
            token_lock_tier_of(&tiers, tok.eos.unwrap()),
            TOKEN_LOCK_HARD
        );

        for hard in [
            b"0".as_slice(),
            b"a9",
            b"42",
            b" =",
            b"<>",
            b"!=",
            b"&&",
            b"|",
            b" not",
            b"no",
            b"never",
            b"true",
            b"false",
            b"null",
            b"None",
            b" return",
            b"break",
            b" use",
            b"std",
            b"::",
            b"::{",
            b"import",
            b"from",
            b"crate",
        ] {
            assert_eq!(
                classify_token_piece_tier(hard),
                TOKEN_LOCK_HARD,
                "expected HARD_LOCK for {:?}",
                String::from_utf8_lossy(hard)
            );
        }
        for tight in [
            b"+".as_slice(),
            b"-",
            b"*",
            b"/",
            b"^",
            b"%",
            b"~",
            b"{",
            b"}",
            b"[",
            b"]",
            b"(",
            b")",
            b":",
            b";",
            b",",
            b"\"",
            b"'",
            b"Hello",
            b" fooBar",
            b"snake_case",
            b"_priv",
            b"API",
        ] {
            assert_eq!(
                classify_token_piece_tier(tight),
                TOKEN_LOCK_TIGHT,
                "expected TIGHT for {:?}",
                String::from_utf8_lossy(tight)
            );
        }
        for normal in [b"hello".as_slice(), b" the", b" ", b"\n", b"world"] {
            assert_eq!(
                classify_token_piece_tier(normal),
                TOKEN_LOCK_NORMAL,
                "expected NORMAL for {:?}",
                String::from_utf8_lossy(normal)
            );
        }
    }

    #[test]
    fn sam15_burst_coalescing_reduces_emits_while_preserving_exact_text_and_stops() {
        use crate::engine::{Engine, StubEngine, StubSnapshot};
        use crate::tests_hotfix::synthetic_tokenizer;

        struct BurstSpec {
            drafted: u64,
            widths: Vec<usize>,
            inner: StubEngine,
            depth: usize,
            before: Option<StubSnapshot>,
            appended: Vec<u32>,
        }
        impl Engine for BurstSpec {
            type Snapshot = StubSnapshot;
            fn spec_max_depth(&self) -> usize {
                8
            }
            fn spec_set_depth(&mut self, depth: usize) {
                self.depth = depth;
            }
            fn spec_counters(&self) -> (u64, u64) {
                (self.drafted, 0)
            }
            fn plain_final_argmax(&self) -> bool {
                true
            }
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
                self.inner.reset()
            }
            fn prefill(&mut self, t: &[u32]) -> crate::engine::Result<&[f32]> {
                self.inner.prefill(t)
            }
            fn decode(&mut self, t: u32) -> crate::engine::Result<&[f32]> {
                self.inner.decode(t)
            }
            fn snapshot(&mut self) -> crate::engine::Result<StubSnapshot> {
                self.inner.snapshot()
            }
            fn restore(&mut self, s: &StubSnapshot) -> crate::engine::Result<()> {
                self.inner.restore(s)
            }
            fn decode_spec(
                &mut self,
                t: u32,
            ) -> crate::engine::Result<Option<(Vec<u32>, Vec<Vec<f32>>)>> {
                self.before = Some(self.inner.snapshot()?);
                let mut rows = vec![self.inner.decode(t)?.to_vec()];
                let mut extra = Vec::new();
                self.appended = vec![t];
                self.widths.push(self.depth);
                // Simulate a sudden low-acceptance span at the first wide round.
                self.drafted += self.depth as u64;
                if self.widths.as_slice() == [1, 1, 4, 4, 8] {
                    return Ok(Some((extra, rows)));
                }
                while extra.len() < self.depth && self.inner.n_past() + 1 < self.inner.n_ctx {
                    let d = crate::sampling::argmax(rows.last().unwrap());
                    rows.push(self.inner.decode(d)?.to_vec());
                    extra.push(d);
                    self.appended.push(d);
                }
                Ok(Some((extra, rows)))
            }
            fn spec_rewind(&mut self, keep: usize) -> crate::engine::Result<()> {
                let s = self.before.take().unwrap();
                self.inner.restore(&s)?;
                for &t in &self.appended[..keep] {
                    self.inner.decode(t)?;
                }
                Ok(())
            }
        }

        let tok = synthetic_tokenizer();
        let script = tok.encode("abcdefghijklmnopqrstuvwx", false, false);
        let prompt = tok.encode("hello", false, false);

        let mut plain = Worker::new(
            StubEngine::new(1024, tok.n_vocab(), tok.eos.unwrap(), script.clone()),
            4,
        );
        let mut gp = greedy();
        gp.n_predict = 24;
        let mut plain_text = String::new();
        let mut plain_emits = 0usize;
        let r_plain = plain
            .generate(&tok, &prompt, &gp, &mut |p| {
                plain_text.push_str(&p.text);
                plain_emits += 1;
                true
            })
            .unwrap();

        let mut spec = Worker::new(
            BurstSpec {
                drafted: 0,
                widths: vec![],
                inner: StubEngine::new(1024, tok.n_vocab(), tok.eos.unwrap(), script.clone()),
                depth: 4,
                before: None,
                appended: Vec::new(),
            },
            4,
        );
        spec.adaptive_mode = "off";
        gp.spec_depth = Some(4);
        // Only the final winner is missing after the first emission.
        // No speculative block should be submitted or rewound.
        let mut short = greedy();
        short.n_predict = 2;
        let result = spec.generate(&tok, &prompt, &short, &mut |_| true).unwrap();
        assert_eq!(result.tokens, r_plain.tokens[..2]);
        assert!(spec.engine.appended.is_empty());

        let mut spec_text = String::new();
        let mut spec_emits = 0usize;
        let mut first_n_decoded = 0usize;
        let r_spec = spec
            .generate(&tok, &prompt, &gp, &mut |p| {
                if spec_emits == 0 {
                    first_n_decoded = p.n_decoded;
                }
                spec_text.push_str(&p.text);
                spec_emits += 1;
                true
            })
            .unwrap();

        assert_eq!(
            first_n_decoded, 1,
            "token #1 must emit immediately for TTFT"
        );
        assert_eq!(r_spec.tokens, r_plain.tokens);
        assert_eq!(r_spec.text, r_plain.text);
        assert_eq!(spec_text, plain_text);
        assert!(
            spec_emits < plain_emits / 2,
            "expected burst coalescing to cut emits from {plain_emits} by >2x, got {spec_emits}"
        );

        let mut gp_stop = greedy();
        gp_stop.n_predict = 24;
        gp_stop.stop = vec!["mno".to_string()];
        let mut stop_text = String::new();
        let r_stop = spec
            .generate(&tok, &prompt, &gp_stop, &mut |p| {
                stop_text.push_str(&p.text);
                true
            })
            .unwrap();
        assert_eq!(r_stop.stop, StopType::Word);
        assert_eq!(r_stop.stopping_word, "mno");
        assert_eq!(r_stop.text, "abcdefghijkl");
        assert_eq!(stop_text, "abcdefghijkl");

        let mut gp_lp = greedy();
        gp_lp.n_predict = 12;
        gp_lp.n_probs = 2;
        let mut lp_emits = 0usize;
        let r_lp = spec
            .generate(&tok, &prompt, &gp_lp, &mut |p| {
                assert_eq!(p.probs.len(), 1);
                lp_emits += 1;
                true
            })
            .unwrap();
        assert_eq!(lp_emits, r_lp.n_decoded);
        spec.adaptive_mode = "on";
        spec.engine.widths.clear();
        gp.cache_prompt = false;
        gp.spec_depth = Some(8);
        let dynamic = spec.generate(&tok, &prompt, &gp, &mut |_| true).unwrap();
        assert_eq!(dynamic.tokens, r_plain.tokens);
        assert!(spec.engine.widths.starts_with(&[1, 1, 4, 4, 8, 1]));
        assert_eq!(dynamic.timings.adaptive.throttles, 1);
    }

    #[test]
    fn fast_config_and_turbo_mode_defaults_and_kv_isolation() {
        use crate::engine::{FastConfig, FastMode, StubEngine};
        use crate::tests_hotfix::synthetic_tokenizer;

        let fc = FastConfig::default_near_lossless();
        assert_eq!(fc.relax_delta, 0.80);
        assert_eq!(fc.gap_lock, 3.0);
        assert_eq!(fc.moe_prune_tau, 0.035);
        assert_eq!(fc.moe_prune_tau_solo, 0.055);
        assert_eq!(fc.moe_min_k, 0);
        assert_eq!(fc.moe_edge_first, 3);
        assert_eq!(fc.moe_edge_last, 2);
        assert_eq!(fc.qsa_top_k, 512);
        assert_eq!(fc.fattn_mid_chunks, 2);
        assert_eq!(fc.fast_vocab_cap, 0);
        assert!(fc.loop1_cascade);
        assert!(fc.loop1_deferred);
        assert!(fc.npu_verify);
        assert!(!fc.turbo);

        let tc = FastConfig::default_turbo();
        assert_eq!(tc.relax_delta, 1.9);
        assert_eq!(tc.gap_lock, 4.5);
        assert_eq!(tc.moe_prune_tau, 0.10);
        assert_eq!(tc.moe_prune_tau_solo, 0.12);
        assert_eq!(tc.moe_min_k, 4);
        assert_eq!(tc.moe_edge_first, 2);
        assert_eq!(tc.moe_edge_last, 1);
        assert_eq!(tc.qsa_top_k, 256);
        assert_eq!(tc.fattn_mid_chunks, 1);
        assert_eq!(tc.fast_vocab_cap, 24_576);
        assert!(tc.loop1_cascade);
        assert!(tc.loop1_deferred);
        assert_eq!(tc.for_router(8).moe_min_k, 4);
        assert_eq!(tc.for_router(16).moe_min_k, 11);
        assert_eq!(fc.for_router(16).moe_min_k, 12);
        assert!(tc.npu_verify);
        assert!(tc.turbo);

        let m_turbo = FastMode::Turbo(tc);
        assert!(m_turbo.is_fast());
        assert!(m_turbo.is_turbo());
        assert_eq!(m_turbo.as_str(), "turbo");

        let tok = synthetic_tokenizer();
        let eng = StubEngine::new(2048, tok.n_vocab(), tok.eos.unwrap(), vec![20, 21, 22, 23]);
        let mut w = Worker::new(eng, 8);
        let prompt1: Vec<u32> = (30..60).collect();
        let mut gp_turbo = greedy();
        gp_turbo.n_predict = 4;
        gp_turbo.fast_mode = m_turbo;
        let r1 = w
            .generate(&tok, &prompt1, &gp_turbo, &mut |_| true)
            .unwrap();
        assert_eq!(r1.timings.mode, "turbo");
        assert_eq!(w.cache.fast_taint_pos, Some(prompt1.len()));

        let mut prompt2 = prompt1.clone();
        prompt2.extend_from_slice(&r1.tokens[..3]);
        prompt2.push(70);
        let mut gp_strict = greedy();
        gp_strict.n_predict = 2;
        gp_strict.fast_mode = FastMode::Strict;
        let r2 = w
            .generate(&tok, &prompt2, &gp_strict, &mut |_| true)
            .unwrap();
        assert_eq!(r2.timings.mode, "strict");
        assert_eq!(r2.timings.cache_n, prompt1.len());
        assert_eq!(w.cache.fast_taint_pos, None);
    }

    #[test]
    fn resident_prefill_never_crosses_precision_modes() {
        use crate::engine::{FastConfig, FastMode, StubEngine};
        let tok = synth_tokenizer();
        let prompt = vec![30; 512];
        for mode in [
            FastMode::Strict,
            FastMode::NearLossless(FastConfig::default_near_lossless()),
        ] {
            let mut engine =
                StubEngine::new(2048, tok.n_vocab(), tok.eos.unwrap(), vec![20, 21, 22]);
            engine.resident_calls = Some(0);
            let mut w = Worker::new(engine, 8);
            w.ubatch = 512;
            w.turbo_skip_moe = Some(60);
            let mut gp = greedy();
            gp.n_predict = 2;
            gp.fast_mode = FastMode::Turbo(FastConfig::default_turbo());
            w.generate(&tok, &prompt, &gp, &mut |_| true).unwrap();
            assert_eq!(w.engine.resident_calls, Some(1));
            assert_eq!(w.cache.strict_taint_pos(), Some(0));
            gp.fast_mode = mode;
            let next = w.generate(&tok, &prompt, &gp, &mut |_| true).unwrap();
            assert_eq!(next.timings.cache_n, 0);
            assert_eq!(w.engine.resident_calls, Some(1));
            assert_eq!(w.cache.prefill_taint_pos, None);
        }
    }

    #[test]
    fn turbo_resident_prefill_coalesces_short_header_splits() {
        use crate::engine::{FastConfig, FastMode, StubEngine};
        let tok = synth_tokenizer();
        let prompt = vec![30; 512];
        let mut engine = StubEngine::new(2048, tok.n_vocab(), tok.eos.unwrap(), vec![20, 21, 22]);
        engine.resident_calls = Some(0);
        let mut w = Worker::new(engine, 8);
        w.ubatch = 512;
        w.msg_split = true;
        let mut gp = greedy();
        gp.n_predict = 2;
        gp.msg_starts = vec![0, 24];
        gp.fast_mode = FastMode::Turbo(FastConfig::default_turbo());
        w.generate(&tok, &prompt, &gp, &mut |_| true).unwrap();
        assert_eq!(
            w.engine.resident_calls,
            Some(1),
            "short initial message split must coalesce so turbo resident prefill runs from pos 0"
        );
    }

    #[test]
    fn v0519_turbo_prefill_taint_isolates_strict_fast_and_disk_stores() {
        // 1. Validate OXE_TURBO_SKIP_MOE parser (default off/auto -> Strict prefill).
        assert_eq!(parse_turbo_skip_moe("auto").unwrap(), None);
        assert_eq!(parse_turbo_skip_moe("").unwrap(), None);
        assert_eq!(parse_turbo_skip_moe("off").unwrap(), None);
        assert_eq!(parse_turbo_skip_moe("0").unwrap(), None);
        assert_eq!(parse_turbo_skip_moe("false").unwrap(), None);
        assert_eq!(parse_turbo_skip_moe("100").unwrap(), None);
        assert_eq!(parse_turbo_skip_moe("on").unwrap(), Some(60));
        assert_eq!(parse_turbo_skip_moe("true").unwrap(), Some(60));
        assert_eq!(parse_turbo_skip_moe("65").unwrap(), Some(65));
        assert!(parse_turbo_skip_moe("101").is_err());
        assert!(parse_turbo_skip_moe("bogus").is_err());

        check_turbo_prefill_isolation(false);
    }

    #[test]
    fn pyramid_prefill_isolates_strict_fast_and_disk_stores() {
        check_turbo_prefill_isolation(true);
    }

    fn check_turbo_prefill_isolation(pyramid: bool) {
        use crate::engine::{FastConfig, FastMode};
        use crate::state_store::{Identity, StateStore};

        let tok = synth_tokenizer();
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
            "../../target/tests-v0519-turbo-prefill-taint-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let dir_prefix = dir.join("prefix");
        let dir_state = dir.join("state");
        let _ = std::fs::remove_dir_all(&dir);

        let reply_toks = vec![20, 21, 22, 23];
        let eng = StubEngine::new(8192, tok.n_vocab(), tok.eos.unwrap(), reply_toks);
        let mut w = Worker::new(eng, 12);
        assert_eq!(
            w.turbo_skip_moe, None,
            "default :turbo prompt prefill must stay 100% FastMode::Strict unless opted in"
        );
        let turbo = FastMode::Turbo(FastConfig::default_turbo());
        w.turbo_pyramid_mass = Some(0.88);
        assert_eq!(w.pyramid_mass(turbo, false, 4096, 256), Some(0.88));
        assert_eq!(w.pyramid_mass(turbo, false, 4095, 512), None);
        assert_eq!(w.pyramid_mass(turbo, false, 4096, 255), None);
        assert_eq!(w.pyramid_mass(turbo, true, 4096, 512), None);
        if !pyramid {
            w.turbo_skip_moe = Some(60);
            assert_eq!(w.pyramid_mass(turbo, false, 4096, 512), None);
        }
        w.ubatch = 1024;
        let sid = w.engine.state_id().unwrap();
        let ident = Identity::new("test-model", &sid, w.ubatch, "", "test-build", false);
        let mut st = StateStore::open(&dir_state, ident, 1 << 26, 3600, true).unwrap();
        st.min_tokens = 256;
        w.states = Some(st);
        let pid = crate::prefix_store::identity(std::path::Path::new("test-model"), &sid, w.ubatch);
        let mut ps = PrefixStore::open(&dir_prefix, pid, 1 << 24, 32).unwrap();
        ps.min_tokens = 256;
        w.store = Some(ps);

        // 4,608-token prompt (>= 4096) with anchor at 1024 (so anchor itself is turbo-tainted!).
        let prompt: Vec<u32> = (0..4608).map(|i| 30 + (i % 180) as u32).collect();

        // Baseline fresh :strict reference output on a separate clean worker (no shared cache/store).
        let mut gp_strict = greedy();
        gp_strict.n_predict = 4;
        gp_strict.fast_mode = FastMode::Strict;
        let ref_strict = {
            let mut w_ref = Worker::new(
                StubEngine::new(8192, tok.n_vocab(), tok.eos.unwrap(), vec![20, 21, 22, 23]),
                12,
            );
            w_ref.ubatch = 1024;
            w_ref
                .generate(&tok, &prompt, &gp_strict, &mut |_| true)
                .unwrap()
        };

        // 2. Run :turbo on the 4,608-token prompt -> arms turbo prefill skip & marks prefill_taint_pos = Some(0).
        let mut gp_turbo = greedy();
        gp_turbo.n_predict = 4;
        gp_turbo.first_user = Some(1024);
        gp_turbo.fast_mode = FastMode::Turbo(FastConfig::default_turbo());
        w.engine.prefill_fast_modes.clear();
        let r_turbo = w.generate(&tok, &prompt, &gp_turbo, &mut |_| true).unwrap();
        assert_eq!(r_turbo.timings.mode, "turbo");
        assert_eq!(
            w.cache.prefill_taint_pos,
            Some(0),
            ":turbo long-prompt prefill must record prefill_taint_pos = Some(0)"
        );
        assert_eq!(w.cache.fast_taint_pos, Some(prompt.len()));
        assert_eq!(w.cache.strict_taint_pos(), Some(0));
        assert_eq!(
            w.engine.fast_mode,
            FastMode::Strict,
            "engine fast_mode must always reset to Strict after completion"
        );
        if pyramid {
            assert!(w
                .engine
                .prefill_fast_modes
                .iter()
                .all(|m| *m == FastMode::Strict));
            assert_eq!(w.engine.mass_chunks[0], (0, 1024, true));
            let &(pos, rows, quiet) = w.engine.mass_chunks.last().unwrap();
            assert_eq!(pos + rows, prompt.len());
            assert!(!quiet);
        } else {
            assert!(w.engine.prefill_fast_modes.iter().any(|m| m.is_turbo()));
            assert!(w.engine.mass_chunks.is_empty());
        }
        w.engine.mass_chunks.clear();

        // 3. Disk persistence (StateStore AND PrefixStore) MUST NEVER persist :turbo-tainted prefill KV!
        assert!(w.stage_persist(Some("s_turbo")).is_none());
        let rep = w.persist(Some("s_turbo"), PersistMode::Reply, None);
        assert_eq!(
            rep.head, None,
            "StateStore must never persist :turbo-tainted prefill KV, got {rep:?}"
        );
        assert_eq!(
            w.store.as_ref().unwrap().n_entries(),
            0,
            "PrefixStore must never persist a :turbo-tainted anchor"
        );

        // 3b. Idle background strict prefill must NOT clobber live :turbo-tainted KV!
        let idle_res = w.prefill_idle_inner(&prompt, &gp_strict).unwrap();
        assert_eq!(
            idle_res, 0,
            "prefill_idle must skip when live session has prefill_taint_pos"
        );
        assert_eq!(w.cache.prefill_taint_pos, Some(0));

        // 4. :turbo -> :turbo on the exact same prompt reuses 100% of cached prefix cleanly!
        let r_turbo2 = w.generate(&tok, &prompt, &gp_turbo, &mut |_| true).unwrap();
        assert_eq!(
            r_turbo2.timings.cache_n,
            prompt.len(),
            ":turbo -> :turbo exact repeat must reuse 100% of cached prompt"
        );

        // 5. :turbo -> :fast on the exact same prompt MUST NOT reuse :turbo-prefilled KV!
        //    It must re-prefill strictly (all prefill_fast_modes == Strict) and clear prefill_taint_pos!
        let mut gp_fast = greedy();
        gp_fast.n_predict = 4;
        gp_fast.fast_mode = FastMode::NearLossless(FastConfig::default_near_lossless());
        w.engine.prefill_fast_modes.clear();
        let r_fast = w.generate(&tok, &prompt, &gp_fast, &mut |_| true).unwrap();
        assert_eq!(
            r_fast.timings.cache_n, 0,
            ":turbo -> :fast must clamp to <= prefill_taint_pos (0) and re-prefill strictly"
        );
        assert!(
            w.engine
                .prefill_fast_modes
                .iter()
                .all(|m| *m == FastMode::Strict),
            ":fast prefill must remain 100% Strict: {:?}",
            w.engine.prefill_fast_modes
        );
        assert_eq!(w.cache.prefill_taint_pos, None);
        assert!(w.engine.mass_chunks.is_empty());

        // 6. Re-taint via fresh :turbo (uncached) with disk store cleared so we test pure-RAM
        //    :turbo -> :strict isolation on the exact same prompt: MUST clamp to 0, re-prefill
        //    strictly, clear prefill_taint_pos, and match fresh :strict bit-exactly!
        w.states = None;
        gp_turbo.cache_prompt = false;
        let _ = w.generate(&tok, &prompt, &gp_turbo, &mut |_| true).unwrap();
        assert_eq!(w.cache.prefill_taint_pos, Some(0));
        w.engine.prefill_fast_modes.clear();
        w.engine.mass_chunks.clear();
        let r_strict = w
            .generate(&tok, &prompt, &gp_strict, &mut |_| true)
            .unwrap();
        assert_eq!(
            r_strict.timings.cache_n, 0,
            ":turbo -> :strict must clamp to <= prefill_taint_pos (0) and re-prefill strictly"
        );
        assert!(
            w.engine
                .prefill_fast_modes
                .iter()
                .all(|m| *m == FastMode::Strict),
            ":strict prefill must be 100% Strict"
        );
        assert_eq!(w.cache.prefill_taint_pos, None);
        assert_eq!(w.cache.fast_taint_pos, None);
        assert!(w.engine.mass_chunks.is_empty());
        assert_eq!(
            r_strict.tokens, ref_strict.tokens,
            ":turbo -> :strict must produce bit-exact strict output"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn decode_guard_restores_after_selection_error_and_success() {
    let mut worker = Worker::new(crate::engine::StubEngine::new(128, 32, 1, vec![]), 1);
    let mut gp = crate::tests::greedy();
    gp.fast_mode = FastMode::Turbo(crate::engine::FastConfig::default_turbo());
    for fail in [true, false] {
        worker.engine.fail_select = fail;
        {
            let guard = DecodeGuard(&mut worker);
            assert_eq!(guard.0.select_request_decode(&gp, false).is_err(), fail);
            assert!(guard.0.engine.greedy);
            assert_eq!(guard.0.engine.distill, gp.fast_mode);
        }
        assert!(!worker.engine.greedy);
        assert_eq!(worker.engine.distill, FastMode::Strict);
        assert_eq!(worker.engine.fast_mode, FastMode::Strict);
    }
}
