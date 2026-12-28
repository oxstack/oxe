//! Endpoint logic, independent of the HTTP library: a request (method, path, JSON body) gives
//! either a complete JSON response or a stream of SSE strings.

#[path = "future_turn.rs"]
mod future_turn;
use crate::anthropic;
use crate::api::{self, ChatMeta};
use crate::engine::{Engine, FastConfig, FastMode};
use crate::generate::{GenError, GenParams, GenResult, Partial, Progress, Worker};
use chat::{ChatTemplate, ParserConfig, ServerChatOptions, Session};
pub use future_turn::FuturePrefix;
use serde_json::{json, Value as Json};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tokenizer::{Token, Tokenizer};
use tokio::sync::mpsc;

/// Maximum cached turn-prefix tokenization entries in [`State::tok_cut_cache`].
const TOK_CUT_CACHE_CAP: usize = 4;
/// Maximum prompt byte length cached in [`State::tok_cut_cache`].
const TOK_CUT_CACHE_MAX_BYTES: usize = 4 << 20;

/// Cached `(rendered_text, tokens, cut_byte_offsets_and_tok_indices)` entry so multi-turn chat
/// prompts reuse the exact tokenized prefix up to the deepest matching `<|im_start|>` boundary
/// and tokenize only the newly appended turn.
struct TokenCutCacheEntry {
    text: String,
    add_special: bool,
    tokens: Vec<Token>,
    cuts: Vec<(usize, Option<usize>)>,
}

pub fn companion_ttl(value: Option<&str>) -> std::time::Duration {
    std::time::Duration::from_secs(
        value
            .and_then(|value| value.trim().parse().ok())
            .unwrap_or(300),
    )
}

#[cfg(test)]
#[test]
fn companion_weights_are_cold_single_flight_pinned_and_evicted() {
    use oxe_core::lazy_multimodal::{LazyCompanionPool, State};
    use std::sync::{atomic::AtomicUsize, mpsc, Barrier};
    use std::time::Duration;

    struct Weights {
        bytes: Box<[u8]>,
        unloaded: mpsc::Sender<usize>,
    }
    impl Drop for Weights {
        fn drop(&mut self) {
            let bytes = std::mem::take(&mut self.bytes);
            let len = bytes.len();
            drop(bytes);
            self.unloaded.send(len).unwrap();
        }
    }

    assert_eq!(companion_ttl(None), Duration::from_secs(300));
    assert_eq!(companion_ttl(Some("0")), Duration::ZERO);
    let (unloaded, events) = mpsc::channel();
    let loads = AtomicUsize::new(0);
    let pool = LazyCompanionPool::<Weights, ()>::new(companion_ttl(Some("1")));
    let load = || {
        loads.fetch_add(1, Ordering::SeqCst);
        Ok(Weights {
            bytes: vec![7; 4096].into_boxed_slice(),
            unloaded: unloaded.clone(),
        })
    };
    assert_eq!(pool.state(), State::Unloaded);
    assert_eq!(loads.load(Ordering::SeqCst), 0);
    let acquired = Barrier::new(5);
    let release = Barrier::new(5);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                let lease = pool.acquire(load).unwrap();
                acquired.wait();
                release.wait();
                assert_eq!(lease.bytes[0], 7);
            });
        }
        acquired.wait();
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        pool.pressure();
        assert_eq!(pool.state(), State::Resident);
        assert!(events.try_recv().is_err());
        release.wait();
    });
    assert_eq!(events.try_recv().unwrap(), 4096);
    assert_eq!(pool.state(), State::Unloaded);

    drop(pool.acquire(load).unwrap());
    assert_eq!(pool.state(), State::Resident);
    assert_eq!(events.recv_timeout(Duration::from_secs(5)).unwrap(), 4096);
    // The next lease waits for destruction and then performs a fresh load.
    drop(pool.acquire(load).unwrap());
    assert_eq!(loads.load(Ordering::SeqCst), 3);
    pool.pressure();
    assert_eq!(events.try_recv().unwrap(), 4096);
    assert_eq!(pool.state(), State::Unloaded);
}

pub struct Config {
    pub model_name: String,
    /// Optional `:fast` alias advertised side-by-side in `/v1/models` on the same loaded engine.
    pub fast_alias: Option<String>,
    pub model_path: String,
    pub chat_opts: ServerChatOptions,
    pub fingerprint: String,
    /// allow /slots POST (save/restore are not implemented yet)
    pub slots: bool,
    /// SX-2: prefill the next request's history form while the client is idle (`--idle-reprefill`)
    pub idle_reprefill: bool,
    /// engine facts for `/props` (Flash: `flash_cache` = the cache tier decision: chosen, reason, preference, margins)
    pub engine_status: Option<Json>,
}

pub struct State<E: Engine> {
    pub(crate) metrics: crate::metrics::Metrics,
    pub fitq2: Option<Arc<fitq::container_v2::Folder>>,
    pub prompt_cache: bool,
    pub cfg: Config,
    safetensors: bool,
    pub tok: Arc<Tokenizer>,
    pub tmpl: Option<ChatTemplate>,
    pub worker: Mutex<Worker<E>>,
    hardware_probe: Option<crate::engine::HardwareProbe>,
    pub(crate) elastic_report: crate::memory_governor::Report,
    pub n_ctx: usize,
    pub n_vocab: usize,
    /// token ids that open a user message in the rendered prompt (ChatML `<|im_start|>user`;
    /// llama-server's message-span delimiter), None if the template has none
    pub user_delim: Option<Vec<Token>>,
    /// SX-2: cancel flag of the pending/running idle re-prefill
    pub idle: Mutex<Option<Arc<AtomicBool>>>,
    pub(crate) decisions: crate::decision::DecisionLog,
    /// requests started so far (an idle job that sees a newer request does not start)
    pub reqs: std::sync::atomic::AtomicU64,
    request_started: tokio::sync::Notify,
    /// idle jobs finished (tests)
    pub idle_done: std::sync::atomic::AtomicU64,
    /// S8: a stream whose client takes no frame for this long is dropped and its generation
    /// cancelled (`--stream-stall-timeout`, env `OXE_STREAM_STALL_SECS`, default 30 s)
    pub stream_stall: std::time::Duration,
    /// LONG-APPEND (v0.1.3 #7): SSE comment interval while a streamed request waits for the worker
    /// or prefills (`--sse-keepalive SECS`, env `OXE_SSE_KEEPALIVE_SECS`, default 15; 0 = off)
    pub sse_keepalive: std::time::Duration,
    /// OpenAI M2: the output limit of a request that names none (`--default-max-tokens`, env
    /// `OXE_DEFAULT_MAX_TOKENS`; default min(16384, n_ctx / 4); 0 = none, the request then runs to
    /// the context end). An explicit client value always wins (-1 = no limit, 0 = H6).
    pub default_max_tokens: i64,
    /// `/props.speculative`: the speculative decoding this engine runs (decided at load)
    pub speculative: Json,
    /// CACHE-PERFECT ECHO records (see `echo.rs`); config from `OXE_ECHO*` (the `--echo*` flags)
    pub echo: Mutex<crate::echo::EchoStore>,
    /// token ids that open an assistant turn (`<|im_start|>assistant`), None if the template has none
    pub asst_delim: Option<Vec<Token>>,
    /// the turn end id (`<|im_end|>`)
    pub im_end: Option<Token>,
    /// CACHE-PERFECT P2: the worker has a state store (writes after each reply)
    pub state_cache: bool,
    /// cancel flag of the pending/running state-store write
    pub persist: Mutex<Option<Arc<AtomicBool>>>,
    /// state-store writes finished (tests)
    pub persist_done: std::sync::atomic::AtomicU64,
    /// v0.1.3: held by a post-reply state write through all its phases (the off-lock middle one
    /// included). The cache endpoints take it first, so they see a store with no write in flight;
    /// generation requests never take it. Writes queue behind each other in reply order.
    pub persist_gate: Mutex<()>,
    persist_queue: Mutex<std::collections::VecDeque<PersistJob<E>>>,
    persist_owner: crate::generate::PersistOwner<E>,
    pub shutting_down: AtomicBool,
    /// cancel flag of the running generation (SIGTERM cancels it so the bounded shutdown write runs)
    pub running: Mutex<Option<Arc<AtomicBool>>>,
    /// cancel flag of the pending/running preload (P2b; any request raises it)
    pub preload: Mutex<Option<Arc<AtomicBool>>>,
    /// the echo records' disk directory while the disk budget is 0 (Codex P2/P3 review 2)
    pub echo_dir_off: Mutex<Option<std::path::PathBuf>>,
    /// the last preload's status for `GET /state-cache` (idle|running|done|cancelled|failed|used|none|live)
    pub preload_status: Mutex<Json>,
    /// v0.1.4 (PRELOAD-RACE): long holders of the worker in flight: a request from the moment it
    /// queues for the worker, a state write and an idle job from their spawn, a preload from its
    /// start, each until it is done with the worker. Short holders (status reads, budget / clear,
    /// session routes) are not counted: they always let go, so a preload may wait for them.
    pub work: Arc<std::sync::atomic::AtomicUsize>,
    /// fair time-slicing between generations (`fair.rs`; `OXE_FAIR_QUANTUM_MS`, 0 = off)
    pub fair: crate::fair::Fair,
    /// continuous multi-slot agent batching (`batch.rs`; `OXE_BATCH_MAX_SEQS`, default `auto` = 4)
    pub batch: crate::batch::BatchCoordinator,
    quantum: crate::batch::quantum::Counters,
    pub(crate) memo: Option<Mutex<crate::memo::Memo>>,
    /// the diagnostic env knobs, read once by the worker (`OXE_SERVER_LEGACY` ...)
    pub diag: crate::generate::DiagKnobs,
    /// v0.5.4: tenant-scoped cross-turn Suffix Automaton LRU (`workspace_sam.rs`; `OXE_WORKSPACE_SAM`)
    pub workspace_sam: Arc<crate::workspace_sam::WorkspaceSamStore>,
    /// v0.5.11: optional `:turbo` model alias advertised side-by-side in `/v1/models` on the same
    /// loaded engine (`--turbo-alias`).
    pub turbo_alias: Option<String>,
    future_turn: Option<future_turn::FutureTurn>,
    /// v0.5.11: 4-entry LRU cache of `(rendered_text, tokens, cut_offsets -> tok_indices)` so
    /// multi-turn prompts reuse exact tokenized prefixes up to the deepest matching `<|im_start|>`.
    tok_cut_cache: Mutex<Vec<TokenCutCacheEntry>>,
}

/// One unit of [`State::work`]. Register streams before spawning to cover the
/// HTTP admission handoff. Share the guard with the blocking worker since either
/// the worker or the task sending the final frames may finish first.
pub struct WorkGuard(Arc<std::sync::atomic::AtomicUsize>);

impl Drop for WorkGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

pub enum Reply {
    Json(u16, Json),
    /// SSE stream: each item is a complete `data: ...\n\n` frame
    Stream(mpsc::Receiver<String>),
}

fn bad(msg: impl AsRef<str>) -> Reply {
    Reply::Json(400, api::error_json(400, msg.as_ref()))
}

pub(crate) fn register_running(
    running: &Mutex<Option<Arc<AtomicBool>>>,
    shutdown: &AtomicBool,
    flag: Arc<AtomicBool>,
) -> Result<(), crate::generate::GenError> {
    let mut slot = running.lock().unwrap_or_else(|p| p.into_inner());
    if shutdown.load(Ordering::SeqCst) {
        return Err(crate::generate::GenError::Cancelled);
    }
    *slot = Some(flag);
    Ok(())
}

#[test]
fn shutdown_closes_registration_before_cancelling_current() {
    let slot = Mutex::new(None);
    let shutdown = AtomicBool::new(false);
    let active = Arc::new(AtomicBool::new(false));
    register_running(&slot, &shutdown, active.clone()).unwrap();
    shutdown.store(true, Ordering::SeqCst);
    assert!(register_running(&slot, &shutdown, Arc::new(AtomicBool::new(false))).is_err());
    assert!(Arc::ptr_eq(slot.lock().unwrap().as_ref().unwrap(), &active));
}

impl<E: Engine> State<E> {
    pub fn new(cfg: Config, tok: Tokenizer, mut worker: Worker<E>) -> Result<State<E>, String> {
        let strict_tokens = crate::generate::collect_strict_tokens(&tok);
        worker.engine.set_strict_tokens(&strict_tokens);
        let lock_tiers = crate::generate::build_token_lock_tiers(&tok);
        worker.engine.set_token_lock_tiers(&lock_tiers);
        let bos = tok
            .bos
            .and_then(|t| tok.token_text(t))
            .unwrap_or("")
            .to_string();
        let eos = tok
            .eos
            .and_then(|t| tok.token_text(t))
            .unwrap_or("")
            .to_string();
        let tmpl = match &tok.chat_template {
            Some(src) => Some(
                ChatTemplate::new(src, &bos, &eos).map_err(|e| format!("chat template: {e:#}"))?,
            ),
            None => None,
        };
        let n_ctx = worker.engine.n_ctx();
        let state_cache = worker.states.is_some();
        let n_vocab = worker.engine.n_vocab();
        let user_delim = tok
            .chat_template
            .as_deref()
            .filter(|t| t.contains("<|im_start|>"))
            .map(|_| tok.encode("<|im_start|>user", false, true))
            .filter(|d| d.len() >= 2);
        let asst_delim = tok
            .chat_template
            .as_deref()
            .filter(|t| t.contains("<|im_start|>"))
            .map(|_| tok.encode("<|im_start|>assistant", false, true))
            .filter(|d| d.len() >= 2);
        let mut echo = crate::echo::EchoStore::new(crate::echo::EchoConfig::from_env());
        if let Some(store) = &worker.states {
            echo.track_disk_usage(store.usage.clone());
        }
        let im_end = tok.token_id("<|im_end|>");
        let speculative = speculative_json(
            worker.engine.spec_max_depth(),
            worker.engine.spec_fallback(),
        );
        let diag = worker.diag;
        let fair = crate::fair::Fair::from_env();
        let mut batch = crate::batch::BatchCoordinator::from_env();
        batch.enable_nano::<E>()?;
        #[cfg(feature = "flash")]
        batch.enable_qwen4(&worker);
        // Explicit FIFO must not fall through to automatic multi-slot batching.
        // Keep explicit native batching available on engines that support it.
        if fair.quantum().is_none() {
            batch.set_max_seqs(1);
        } else if batch.handles_engine::<E>() && batch.is_explicit() && !fair.is_explicit() {
            fair.set_quantum_ms(0);
        }
        let mode = std::env::var("OXE_FITQ2").unwrap_or_else(|_| "off".into());
        let mut fitq2 = crate::fitq_sidecar::discover(cfg.model_path.as_ref(), &mode)
            .map_err(|e| e.to_string())?;
        if mode.trim().eq_ignore_ascii_case("auto")
            && std::env::var("OXE_AUTO_TUNE").is_ok_and(|s| s.trim().eq_ignore_ascii_case("auto"))
            && fitq2.as_ref().is_some_and(|f| {
                !model::tune::overlay_eligible(cfg.model_path.as_ref(), f).unwrap_or(false)
            })
        {
            fitq2 = None;
        }
        if let Some(folder) = &fitq2 {
            if let Err(err) = worker.engine.attach_fitq2(folder.clone()) {
                if mode.trim().eq_ignore_ascii_case("auto") {
                    eprintln!("oxe: skipping auto FITQ2 sidecar: {err}");
                    fitq2 = None;
                } else {
                    return Err(err);
                }
            }
        }
        Ok(State {
            metrics: crate::metrics::Metrics::new(worker.engine.kv_row_bytes()),
            fitq2,
            prompt_cache: true,
            safetensors: std::path::Path::new(&cfg.model_path).is_dir(),
            diag,
            cfg,
            tok: Arc::new(tok),
            tmpl,
            persist_owner: worker.persist_owner.clone(),
            elastic_report: worker.elastic_report.clone(),
            hardware_probe: worker.engine.hardware_probe(),
            worker: Mutex::new(worker),
            n_ctx,
            n_vocab,
            user_delim,
            idle: Mutex::new(None),
            decisions: Default::default(),
            reqs: Default::default(),
            request_started: Default::default(),
            idle_done: Default::default(),
            stream_stall: std::time::Duration::from_secs_f64(
                std::env::var("OXE_STREAM_STALL_SECS")
                    .ok()
                    .and_then(|v| v.parse::<f64>().ok())
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or(30.0),
            ),
            sse_keepalive: sse_keepalive_from_env(),
            default_max_tokens: default_max_tokens_from_env(n_ctx),
            speculative,
            echo: Mutex::new(echo),
            asst_delim,
            im_end,
            state_cache,
            persist: Mutex::new(None),
            persist_done: Default::default(),
            persist_gate: Mutex::new(()),
            persist_queue: Default::default(),
            shutting_down: AtomicBool::new(false),
            running: Mutex::new(None),
            preload: Mutex::new(None),
            preload_status: Mutex::new(json!({"status": "idle"})),
            echo_dir_off: Mutex::new(None),
            work: Default::default(),
            fair,
            quantum: Default::default(),
            batch,
            memo: std::env::var("OXE_EXACT_MEMO")
                .is_ok_and(|v| v.trim().eq_ignore_ascii_case("on"))
                .then(Default::default),
            workspace_sam: Arc::new(crate::workspace_sam::WorkspaceSamStore::from_env()),
            turbo_alias: None,
            future_turn: future_turn::FutureTurn::from_env(),
            tok_cut_cache: Mutex::new(Vec::with_capacity(TOK_CUT_CACHE_CAP)),
        })
    }

    /// Whether inference dispatches through the shared continuous-batching driver
    /// rather than fair time-slicing or FIFO.
    pub(crate) fn uses_native_batch(&self) -> bool {
        self.batch.handles_engine::<E>()
            && (self.fair.quantum().is_none()
                || (self.batch.is_explicit() && !self.fair.is_explicit()))
    }

    // Only the async finalizer may await a slow consumer on a shared
    // driver. A full 256-frame lane must never block sibling commits.
    pub(crate) fn partial_stall(&self) -> std::time::Duration {
        if self.uses_native_batch() {
            std::time::Duration::ZERO
        } else {
            self.stream_stall
        }
    }

    /// Configure an optional `:turbo` alias advertised alongside the strict and `:fast` models.
    pub fn set_turbo_alias(&mut self, alias: Option<String>) {
        self.turbo_alias = alias.filter(|a| !a.trim().is_empty());
    }

    /// Build a tenant-scoped `WorkspaceSam` handle for this request, or `None` when `ephemeral`
    /// is true or `WorkspaceSam` is disabled (`OXE_WORKSPACE_SAM=0`).
    pub fn sam_scope(
        &self,
        api_key_hash: u64,
        session: Option<&str>,
        ephemeral: bool,
    ) -> Option<crate::workspace_sam::WorkspaceSamScope> {
        if ephemeral || !self.workspace_sam.is_enabled() {
            return None;
        }
        let scope_key = session.unwrap_or(crate::workspace_sam::DEFAULT_SCOPE_KEY);
        Some(crate::workspace_sam::WorkspaceSamScope::new(
            crate::workspace_sam::WorkspaceSamKey::new(api_key_hash, scope_key),
            self.workspace_sam.clone(),
        ))
    }

    /// A request is starting: an idle re-prefill stops at its next chunk boundary (its partial
    /// state is a prefix of the conversation and stays reusable) or does not start at all.
    pub fn preempt_idle(&self) -> u64 {
        self.preempt_jobs();
        let id = self.reqs.fetch_add(1, Ordering::SeqCst) + 1;
        self.request_started.notify_waiters();
        id
    }

    pub fn interrupt_future_turn(&self, clear: bool) {
        if let Some(ft) = &self.future_turn {
            ft.interrupt(clear);
        }
    }

    /// Raise the cancel flags of the pending background jobs (idle re-prefill, state write,
    /// preload), as a starting request does; also a suspended generation whose turn came back.
    pub(crate) fn preempt_jobs(&self) {
        if let Some(f) = self.idle.lock().unwrap().take() {
            f.store(true, Ordering::Relaxed);
        }
        if let Some(f) = self.persist.lock().unwrap().take() {
            f.store(true, Ordering::Relaxed);
        }
        if let Some(f) = self.preload.lock().unwrap().take() {
            f.store(true, Ordering::Relaxed);
        }
    }

    /// Lock the worker. After a panic in an earlier holder the engine and the cache may disagree:
    /// reset them once and clear the poison flag so later holders reuse the cache normally.
    pub fn lock_worker(&self) -> std::sync::MutexGuard<'_, Worker<E>> {
        self.worker.lock().unwrap_or_else(|p| {
            let mut g = p.into_inner();
            let w = &mut *g;
            w.cache.reset(&mut w.engine);
            self.worker.clear_poison();
            g
        })
    }

    fn speculative_enabled(&self) -> bool {
        self.speculative["active"]
            .as_str()
            .is_some_and(|s| s != "none")
    }
    pub(crate) fn enter_slot(&self, gp: &GenParams) -> Option<crate::metrics::Lease> {
        self.metrics.enter(gp, self.speculative_enabled())
    }
    /// Count a long holder of the worker (see [`State::work`]) until the guard drops.
    pub fn begin_work(&self) -> WorkGuard {
        self.work.fetch_add(1, Ordering::SeqCst);
        WorkGuard(self.work.clone())
    }

    fn model_catalog_entry(&self, id: &str) -> Json {
        json!({
            "name": id, "model": id, "modified_at": "", "size": "", "digest": "",
            "type": "model", "description": "", "tags": [""], "capabilities": ["completion"], "parameters": "",
            "details": {"parent_model": "", "format": if self.safetensors {"safetensors"} else {"gguf"}, "family": "", "families": [""], "parameter_size": "", "quantization_level": ""}
        })
    }

    fn model_data_entry(&self, id: &str, created: u64) -> Json {
        json!({
            "id": id, "aliases": [id], "tags": [], "object": "model",
            "created": created, "owned_by": "llamacpp",
            "meta": {"vocab_type": 2, "n_vocab": self.n_vocab, "n_ctx": self.n_ctx, "n_ctx_train": self.n_ctx, "max_output_tokens": self.max_output_json()},
            "context_length": self.n_ctx, "max_output_tokens": self.max_output_json()
        })
    }

    fn active_fast_alias(&self) -> Option<&str> {
        self.cfg
            .fast_alias
            .as_deref()
            .filter(|fa| !fa.is_empty() && *fa != self.cfg.model_name)
    }

    fn active_turbo_alias(&self) -> Option<&str> {
        self.turbo_alias.as_deref().filter(|ta| {
            !ta.is_empty() && *ta != self.cfg.model_name && Some(*ta) != self.active_fast_alias()
        })
    }

    /// Resolve per-request `(fast_mode, echoed_model)` from `body["model"]`, `body["oxe_mode"]`,
    /// `body["oxe_fast"]`, `body["service_tier"]`, and the `X-Oxe-Mode` HTTP header
    /// (`fast` | `turbo` | `strict`).
    pub(crate) fn resolve_request_mode(
        &self,
        body: &Json,
        header_mode: Option<&str>,
    ) -> (FastMode, String) {
        let req_model = body.get("model").and_then(Json::as_str);
        let matched_turbo_alias = self
            .active_turbo_alias()
            .is_some_and(|ta| req_model == Some(ta));
        let matched_fast_alias = self
            .active_fast_alias()
            .is_some_and(|fa| req_model == Some(fa));
        let body_mode = body
            .get("oxe_mode")
            .and_then(Json::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let body_fast = body
            .get("oxe_fast")
            .and_then(Json::as_bool)
            .unwrap_or(false);
        let explicit_strict = body_mode.is_some_and(|m| m.eq_ignore_ascii_case("strict"))
            || header_mode.is_some_and(|m| m.eq_ignore_ascii_case("strict"));
        let service_tier_fast = !explicit_strict
            && body
                .get("service_tier")
                .and_then(Json::as_str)
                .map(str::trim)
                .is_some_and(|t| {
                    t.eq_ignore_ascii_case("priority") || t.eq_ignore_ascii_case("fast")
                });
        let is_turbo = matched_turbo_alias
            || body_mode.is_some_and(|m| m.eq_ignore_ascii_case("turbo"))
            || header_mode.is_some_and(|m| m.eq_ignore_ascii_case("turbo"));
        let is_fast = matched_fast_alias
            || body_fast
            || service_tier_fast
            || body_mode.is_some_and(|m| m.eq_ignore_ascii_case("fast"))
            || header_mode.is_some_and(|m| m.eq_ignore_ascii_case("fast"));
        let fast_mode = if explicit_strict {
            FastMode::Strict
        } else if is_turbo {
            FastMode::Turbo(FastConfig::default_turbo())
        } else if is_fast {
            FastMode::NearLossless(FastConfig::default_near_lossless())
        } else {
            FastMode::Strict
        };
        let echoed = if matched_turbo_alias {
            self.active_turbo_alias()
                .unwrap_or(self.cfg.model_name.as_str())
                .to_string()
        } else if matched_fast_alias {
            self.active_fast_alias()
                .unwrap_or(self.cfg.model_name.as_str())
                .to_string()
        } else {
            self.cfg.model_name.clone()
        };
        (fast_mode, echoed)
    }

    fn models(&self, codex_client: bool) -> Json {
        let created = api::now_secs();
        let fast_alias = self.active_fast_alias();
        let turbo_alias = self.active_turbo_alias();
        let mut data = vec![self.model_data_entry(&self.cfg.model_name, created)];
        if let Some(fa) = fast_alias {
            data.push(self.model_data_entry(fa, created));
        }
        if let Some(ta) = turbo_alias {
            data.push(self.model_data_entry(ta, created));
        }
        let models = if codex_client {
            let mut entries = vec![crate::responses::codex_model_info(
                &self.cfg.model_name,
                "strict",
                self.n_ctx as u64,
                0,
                fast_alias.is_some(),
                false,
            )];
            if let Some(fa) = fast_alias {
                entries.push(crate::responses::codex_model_info(
                    fa,
                    "fast",
                    self.n_ctx as u64,
                    entries.len(),
                    false,
                    false,
                ));
            }
            if let Some(ta) = turbo_alias {
                entries.push(crate::responses::codex_model_info(
                    ta,
                    "turbo",
                    self.n_ctx as u64,
                    entries.len(),
                    false,
                    false,
                ));
            }
            entries
        } else {
            let mut entries = vec![self.model_catalog_entry(&self.cfg.model_name)];
            if let Some(fa) = fast_alias {
                entries.push(self.model_catalog_entry(fa));
            }
            if let Some(ta) = turbo_alias {
                entries.push(self.model_catalog_entry(ta));
            }
            entries
        };
        json!({
            "models": models,
            "object": "list",
            "data": data,
        })
    }

    /// The default output limit as published (null = none).
    fn max_output_json(&self) -> Json {
        if self.default_max_tokens > 0 {
            json!(self.default_max_tokens)
        } else {
            Json::Null
        }
    }

    /// `GET /v1/models/{id}`: the OpenAI model object of this server's strict, `:fast`, or `:turbo`
    /// alias, else 404 model_not_found.
    fn model(&self, id: &str) -> Reply {
        let matches = id == self.cfg.model_name
            || self.active_fast_alias() == Some(id)
            || self.active_turbo_alias() == Some(id);
        if !matches {
            return Reply::Json(
                404,
                api::error_json_with(
                    404,
                    &format!("The model '{id}' does not exist"),
                    "model_not_found",
                    Some("model"),
                ),
            );
        }
        let mut row = self.model_data_entry(id, api::now_secs());
        if let Some(o) = row.as_object_mut() {
            o.remove("aliases");
            o.remove("tags");
        }
        Reply::Json(200, row)
    }

    fn throughput(&self) -> oxe_control::status::ThroughputTelemetry {
        let mut snapshot = crate::telemetry::snapshot();
        if let (Some(probe), Some(runtime)) = (&self.hardware_probe, &mut snapshot.runtime) {
            probe(runtime);
        }
        if let Some(backend) = self
            .cfg
            .engine_status
            .as_ref()
            .and_then(|info| info["active_backend"].as_str())
            .filter(|name| !name.trim().is_empty())
        {
            snapshot.silicon.get_or_insert_with(|| json!({}))["active_backend"] = json!(backend);
        }
        snapshot
    }

    fn engine_status(&self, throughput: &oxe_control::status::ThroughputTelemetry) -> Json {
        let mut status = self.cfg.engine_status.clone().unwrap_or(Json::Null);
        if status["format"] == "fitq2" {
            if let Some(experts) = throughput.runtime.as_ref().and_then(|r| r.experts) {
                status["expert_slots_per_layer"] = json!(experts.resident);
                status["experts_per_layer"] = json!(experts.total);
            }
        }
        status
    }

    fn props(&self) -> Json {
        let adaptive = crate::adaptive_drafter::totals();
        let throughput = self.throughput();
        json!({
            "throughput": throughput,
            "default_generation_settings": {"params": api::generation_settings(&GenParams { n_predict: self.default_max_tokens, ..GenParams::default() }), "n_ctx": self.n_ctx, "max_output_tokens": self.max_output_json()},
            "thinking_budget": self.tmpl.as_ref().is_some_and(|t| t.supports_thinking
                && t.format.thinking_markers().iter().all(|m| self.tok.token_id(m).is_some())),
            "adaptive_drafter_mode": crate::adaptive_drafter::mode("OXE_ADAPTIVE_DRAFTER"),
            "adaptive_escalations":adaptive.escalations,
            "adaptive_throttles":adaptive.throttles,
            "mean_accepted_len":adaptive.mean(),
            "hot_rewind_ring": crate::adaptive_drafter::mode("OXE_HOT_REWIND_RING"),
            "hypic_attempts": crate::hypic::ATTEMPTS.load(Ordering::Relaxed),
            "hypic_hits": crate::hypic::HITS.load(Ordering::Relaxed),
            "hypic_tokens_saved": crate::hypic::SAVED.load(Ordering::Relaxed),
            "hypic_drift_fallbacks": crate::hypic::FALLBACKS.load(Ordering::Relaxed),
            "quantum_fork_requests": self.quantum.requests.load(Ordering::Relaxed),
            "quantum_fork_branches": self.quantum.branches.load(Ordering::Relaxed),
            "quantum_fork_prefill_tokens_saved": self.quantum.saved.load(Ordering::Relaxed),
            "quantum_fork_batched_steps": self.quantum.steps.load(Ordering::Relaxed),
            "total_slots": 1,
            "model_alias": self.cfg.model_name,
            "model_path": self.cfg.model_path,
            "modalities": {"vision": false, "video": false, "audio": false},
            "chat_template": self.tmpl.as_ref().map(|t| t.source.clone()).unwrap_or_default(),
            "bos_token": self.tmpl.as_ref().map(|t| t.bos_token.clone()).unwrap_or_default(),
            "eos_token": self.tmpl.as_ref().map(|t| t.eos_token.clone()).unwrap_or_default(),
            "build_info": self.cfg.fingerprint,
            "is_sleeping": false,
            "fitq2_attached":self.fitq2.is_some(),
            "fitq_scalar_fallbacks":fitq::counters::scalar_fallbacks(),
            "engine_status": self.engine_status(&throughput),
            // v0.2.0: the request hints this server implements (a client sends H4 / H6 only when listed)
            // `sampling`: the OpenAI sampler fields this server applies (others are refused or ignored)
            "oxe_hints": {"snapshot_keep": crate::cache::MAX_SNAP, "prefill_only": true, "cache_warming": true, "hint_clear": true,
                          "sampling": ["presence_penalty", "frequency_penalty", "logit_bias"], "count_only": true},
            // speculative decoding in effect: {"active": "draft-mtp"|"lookup"|"none", "depth",
            // "requested", "fallback": why a requested draft-mtp is not running, else null}
            "future_turn":self.future_turn.as_ref().map(|f|f.counters()),
            "compiler_oracle":crate::compiler_oracle::counters(),
            "speculative": self.speculative,
        })
    }

    /// Tokenize a `/completion` prompt: string, token array, or mixed array (first string
    /// part gets add_special).
    pub(crate) fn tokenize_prompt(
        &self,
        p: &Json,
        add_special: bool,
    ) -> Result<Vec<Token>, String> {
        match p {
            Json::String(s) => Ok(self.tok.encode(s, add_special, true)),
            Json::Array(a) => {
                let mut out = Vec::new();
                let mut first = true;
                for x in a {
                    match x {
                        // ids above u32 used to wrap onto valid ids (`as`)
                        Json::Number(n) => out.push(
                            n.as_u64()
                                .and_then(|v| Token::try_from(v).ok())
                                .ok_or("bad token")?,
                        ),
                        Json::String(s) => {
                            out.extend(self.tok.encode(s, add_special && first, true));
                            first = false;
                        }
                        _ => return Err("prompt array must contain strings or token ids".into()),
                    }
                }
                Ok(out)
            }
            _ => Err("\"prompt\" must be a string or an array".into()),
        }
    }

    /// Tokenize `text` with `cuts` while reusing the deepest matching `<|im_start|>` prefix from
    /// the 4-entry LRU [`State::tok_cut_cache`]. Produces bit-exact identical `(tokens, at)` to a
    /// fresh `self.tok.encode_cuts(text, add_special, true, cuts)`.
    pub(crate) fn encode_cuts_cached(
        &self,
        text: &str,
        add_special: bool,
        starts: &[usize],
        cuts: &[usize],
    ) -> (Vec<Token>, Vec<Option<usize>>) {
        // When `add_eos` appends a trailing EOS token on `add_special`, fall back to fresh encode.
        if add_special && self.tok.add_eos {
            return self.tok.encode_cuts(text, add_special, true, cuts);
        }
        let im_len = chat::request::IM_START.len();
        enum Hit {
            Exact(Vec<Token>, Vec<Option<usize>>),
            Prefix {
                cut_b: usize,
                cut_tok: usize,
                prefix_toks: Vec<Token>,
                prefix_at: Vec<Option<usize>>,
            },
        }
        let hit = {
            let mut cache = self.tok_cut_cache.lock().unwrap_or_else(|p| p.into_inner());
            let mut best_exact: Option<usize> = None;
            let mut best_prefix: Option<(usize, usize, usize)> = None; // (entry_idx, cut_b, cut_tok)
            let mut exact_at_buf: Option<Vec<Option<usize>>> = None;

            for (ei, entry) in cache.iter().enumerate() {
                if entry.add_special != add_special {
                    continue;
                }
                if entry.text == text {
                    let mut at_out = Vec::with_capacity(cuts.len());
                    let mut ok = true;
                    for &b in cuts {
                        match entry.cuts.binary_search_by_key(&b, |&(cb, _)| cb) {
                            Ok(pos) => at_out.push(entry.cuts[pos].1),
                            Err(_) => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        best_exact = Some(ei);
                        exact_at_buf = Some(at_out);
                        break;
                    }
                }
                // Find deepest `<|im_start|>` cut in `starts` where prefix bytes match identically.
                for &cut_b in starts.iter().rev() {
                    if best_prefix.is_some_and(|(_, cur_b, _)| cut_b <= cur_b) {
                        break;
                    }
                    if cut_b == 0
                        || cut_b + im_len > text.len()
                        || cut_b + im_len > entry.text.len()
                    {
                        continue;
                    }
                    if entry.text.as_bytes()[..cut_b] != text.as_bytes()[..cut_b] {
                        continue;
                    }
                    if !text[cut_b..].starts_with(chat::request::IM_START)
                        || !entry.text[cut_b..].starts_with(chat::request::IM_START)
                    {
                        continue;
                    }
                    let Ok(pos) = entry.cuts.binary_search_by_key(&cut_b, |&(cb, _)| cb) else {
                        continue;
                    };
                    let Some(cut_tok) = entry.cuts[pos].1 else {
                        continue;
                    };
                    if cut_tok > entry.tokens.len() {
                        continue;
                    }
                    // Verify all requested cuts before `cut_b` exist in `entry.cuts`.
                    let mut all_ok = true;
                    for &b in cuts.iter().take_while(|&&b| b < cut_b) {
                        if entry.cuts.binary_search_by_key(&b, |&(cb, _)| cb).is_err() {
                            all_ok = false;
                            break;
                        }
                    }
                    if all_ok {
                        best_prefix = Some((ei, cut_b, cut_tok));
                        break;
                    }
                }
            }

            if let Some(ei) = best_exact {
                let entry = cache.remove(ei);
                let toks = entry.tokens.clone();
                cache.push(entry);
                Some(Hit::Exact(toks, exact_at_buf.unwrap()))
            } else if let Some((ei, cut_b, cut_tok)) = best_prefix {
                let entry = &cache[ei];
                let prefix_toks = entry.tokens[..cut_tok].to_vec();
                let mut prefix_at = Vec::with_capacity(cuts.len());
                for &b in cuts.iter().take_while(|&&b| b < cut_b) {
                    let pos = entry.cuts.binary_search_by_key(&b, |&(cb, _)| cb).unwrap();
                    prefix_at.push(entry.cuts[pos].1);
                }
                Some(Hit::Prefix {
                    cut_b,
                    cut_tok,
                    prefix_toks,
                    prefix_at,
                })
            } else {
                None
            }
        };

        let (tokens, at) = match hit {
            Some(Hit::Exact(tokens, at)) => return (tokens, at),
            Some(Hit::Prefix {
                cut_b,
                cut_tok,
                mut prefix_toks,
                mut prefix_at,
            }) => {
                let tail_start = cuts.partition_point(|&b| b < cut_b);
                let tail_cuts: Vec<usize> = cuts[tail_start..].iter().map(|&b| b - cut_b).collect();
                let (tail_toks, tail_at) =
                    self.tok
                        .encode_cuts(&text[cut_b..], false, true, &tail_cuts);
                prefix_toks.reserve(tail_toks.len());
                prefix_toks.extend_from_slice(&tail_toks);
                for o in tail_at {
                    prefix_at.push(o.map(|i| i + cut_tok));
                }
                (prefix_toks, prefix_at)
            }
            None => self.tok.encode_cuts(text, add_special, true, cuts),
        };

        if text.len() <= TOK_CUT_CACHE_MAX_BYTES {
            let cut_pairs: Vec<(usize, Option<usize>)> =
                cuts.iter().copied().zip(at.iter().copied()).collect();
            let mut cache = self.tok_cut_cache.lock().unwrap_or_else(|p| p.into_inner());
            cache.retain(|e| !(e.add_special == add_special && e.text == text));
            if cache.len() >= TOK_CUT_CACHE_CAP {
                cache.remove(0);
            }
            cache.push(TokenCutCacheEntry {
                text: text.to_string(),
                add_special,
                tokens: tokens.clone(),
                cuts: cut_pairs,
            });
        }
        (tokens, at)
    }
    /// the template's own delimiter offsets (CACHE-PERFECT M1, `chat::request::template_marks`):
    /// delimiter text inside a message becomes delimiter tokens too, so it is never counted. The
    /// tokens are exactly `encode(prompt, true, true)`.
    fn render(&self, pc: &PreparedChat, use_cache: bool) -> Rendered {
        self.render_for(pc, use_cache, None)
    }
    fn add_special(&self, text: &str) -> bool {
        // Avoid doubling BOS when the chat template already emitted `bos_token` (e.g. MiniCPM5).
        !self
            .tok
            .bos
            .and_then(|t| self.tok.token_text(t))
            .is_some_and(|b| !b.is_empty() && text.starts_with(b))
    }
    fn render_for(
        &self,
        pc: &PreparedChat,
        use_cache: bool,
        scope: Option<(Tenant, Option<&str>)>,
    ) -> Rendered {
        let text = &pc.applied.prompt;
        let add_special = self.add_special(text);
        let marks = match (&self.tmpl, &self.asst_delim) {
            (Some(t), Some(_)) => chat::request::template_marks(t, &pc.inputs, text)
                .ok()
                .flatten(),
            _ => None,
        };
        let Some((starts, ends)) = marks else {
            let tokens = self.tok.encode(text, add_special, true);
            let (msg_starts, first_user) = match &self.user_delim {
                Some(d) => (
                    tokens
                        .iter()
                        .enumerate()
                        .filter(|(_, &t)| t == d[0])
                        .map(|(i, _)| i)
                        .collect(),
                    tokens.windows(d.len()).position(|w| w == &d[..]),
                ),
                None => (Vec::new(), None),
            };
            let last_user = self
                .user_delim
                .as_ref()
                .and_then(|d| tokens.windows(d.len()).rposition(|w| w == &d[..]));
            let user_starts = match &self.user_delim {
                Some(d) => tokens
                    .windows(d.len())
                    .enumerate()
                    .filter(|(_, w)| *w == &d[..])
                    .map(|(i, _)| i)
                    .collect(),
                None => Vec::new(),
            };
            return Rendered {
                future: None,
                tokens,
                asst: None,
                tool_starts: Vec::new(),
                msg_starts,
                first_user,
                last_user,
                user_starts,
            };
        };
        let mut cuts: Vec<usize> = starts.iter().chain(&ends).copied().collect();
        cuts.sort_unstable();
        cuts.dedup();
        let warm = scope.and_then(|(tenant, session)| {
            self.future_turn
                .as_ref()?
                .take(tenant, session, text, &starts, &ends)
        });
        let mut future = None;
        let (tokens, at) = if let Some(w) = warm {
            future = w.future;
            (w.tokens, w.at)
        } else if use_cache {
            self.encode_cuts_cached(text, add_special, &starts, &cuts)
        } else {
            self.tok.encode_cuts(text, add_special, true, &cuts)
        };
        let tok_at = |b: usize| cuts.binary_search(&b).ok().and_then(|i| at[i]);
        let is = |b: usize, role: &str| text[b + chat::request::IM_START.len()..].starts_with(role);
        let msg_starts: Vec<usize> = starts.iter().filter_map(|&b| tok_at(b)).collect();
        let first_user = starts
            .iter()
            .find(|&&b| is(b, "user"))
            .and_then(|&b| tok_at(b));
        let last_user = starts
            .iter()
            .rev()
            .find(|&&b| is(b, "user"))
            .and_then(|&b| tok_at(b));
        let user_starts: Vec<usize> = starts
            .iter()
            .filter(|&&b| is(b, "user"))
            .filter_map(|&b| tok_at(b))
            .collect();
        // ChatML templates either use a tool role or wrap tool responses
        // in a user turn. Only consider template marks, never content offsets.
        let tool_starts = starts
            .iter()
            .filter(|&&b| is(b, "tool\n") || is(b, "user\n<tool_response>") || is(b, "function\n"))
            .filter_map(|&b| tok_at(b))
            .collect();
        let mut asst = Some(Vec::new());
        let n_starts = starts.len();
        for (k, &b) in starts
            .iter()
            .enumerate()
            .filter(|(_, &b)| is(b, "assistant"))
        {
            let next = starts.get(k + 1).copied().unwrap_or(text.len());
            match ends.iter().find(|&&e| e > b).filter(|&&e| e < next) {
                Some(&e) => match (tok_at(b), tok_at(e), asst.as_mut()) {
                    (Some(s), Some(t), Some(v)) => v.push((s, t)),
                    _ => asst = None,
                },
                // the generation prompt: the last opener, no turn end after it
                None if k + 1 == n_starts && pc.inputs.add_generation_prompt => {}
                None => asst = None,
            }
        }
        if starts.len() != msg_starts.len() {
            asst = None;
        }
        Rendered {
            future,
            tokens,
            asst,
            tool_starts,
            msg_starts,
            first_user,
            last_user,
            user_starts,
        }
    }

    /// v0.1.3 pre-think point of a fed chat prompt: thinking on (the generation prompt ends in an
    /// open `<think>`), the position just before that `<think>`, when the prompt ends with exactly
    /// the tokens of that tail. None otherwise (thinking off, another template).
    fn pre_think(&self, prompt: &[Token], generation_prompt: &str) -> Option<usize> {
        let at = generation_prompt.rfind("<think>")?;
        let tail = &generation_prompt[at..];
        if tail.contains("</think>") {
            return None;
        }
        let t = self.tok.encode(tail, false, true);
        (!t.is_empty() && t.len() < prompt.len() && prompt.ends_with(&t))
            .then(|| prompt.len() - t.len())
    }

    pub(crate) fn structured_prompt(
        &self,
        b: &Json,
        gp: &mut GenParams,
    ) -> Result<(Vec<Token>, String), Reply> {
        let mut pc = prepare_chat(self, b)?;
        // Constrain the answer only. Close a template-opened reasoning span
        // in prefill so neither the parser nor the client sees it as JSON.
        let [open, close] = pc.applied.format.thinking_markers();
        let generation = &mut pc.applied.generation_prompt;
        if generation
            .rfind(open)
            .is_some_and(|i| !generation[i..].contains(close))
        {
            generation.push_str(close);
            pc.applied.prompt.push_str(close);
        }
        let rendered = self.render(&pc, !gp.ephemeral);
        self.check_tokens(&rendered.tokens).map_err(bad)?;
        if gp.snap_keep {
            gp.snap_at = self.snapshot_point(
                &rendered.tokens,
                &pc.applied.generation_prompt,
                pc.inputs.add_generation_prompt,
            );
        }
        Ok((rendered.tokens, pc.applied.prompt))
    }

    /// v0.2.0 H4: the END OF THE LAST MESSAGE in a fed chat prompt, as a token position: the prompt
    /// without the generation prompt the template appends after the last message (the assistant
    /// opener, with `<think>\n` or an empty think block depending on thinking). This is where any
    /// continuation of the conversation (one more message of any role) first differs from this
    /// prompt, so it is the deepest point a client can cut back to. The whole prompt when the
    /// request renders no generation prompt (an H6 prefill, `add_generation_prompt: false`). None
    /// when the prompt does not end with exactly the tokens of that opener (another template shape):
    /// no snapshot is kept and the reply reports `snap_pos: null`.
    fn snapshot_point(
        &self,
        prompt: &[Token],
        generation_prompt: &str,
        added: bool,
    ) -> Option<usize> {
        if !added || generation_prompt.is_empty() {
            return (!prompt.is_empty()).then_some(prompt.len());
        }
        let t = self.tok.encode(generation_prompt, false, true);
        (!t.is_empty() && t.len() < prompt.len() && prompt.ends_with(&t))
            .then(|| prompt.len() - t.len())
    }

    /// ECHO: the prompt to feed for a rendered chat prompt (see `echo.rs`).
    fn splice(
        &self,
        r: &Rendered,
        inputs: &chat::ChatInputs,
    ) -> (Vec<Token>, crate::echo::SpliceReport) {
        match (&self.asst_delim, self.im_end) {
            (Some(_), Some(_)) => self.echo.lock().unwrap_or_else(|p| p.into_inner()).splice(
                &r.tokens,
                &inputs.messages,
                &inputs.reasoning_sent,
                r.asst.as_deref(),
            ),
            _ => (r.tokens.clone(), Default::default()),
        }
    }

    /// ECHO: keep a finished turn (see `echo.rs`). `delivered`: the client received all of the
    /// turn's text (`r.text`); a streamed turn cut at the length limit may have held back a partial
    /// stop word or an unfinished UTF-8 sequence, and such a turn is not kept (V014-SL-1).
    fn echo_record(
        &self,
        prompt: &[Token],
        msg: &chat::ChatMsg,
        r: &GenResult,
        session: Option<&str>,
        delivered: bool,
    ) {
        let (Some(a), Some(e)) = (&self.asst_delim, self.im_end) else {
            return;
        };
        use crate::echo::TurnEnd;
        use crate::generate::StopType;
        let end = if r.stop == StopType::Eos && r.tokens.last().is_some_and(|&t| self.tok.is_eog(t))
        {
            TurnEnd::Eog
        } else if r.stop == StopType::Limit
            && delivered
            && !r.tokens.iter().any(|&t| self.tok.is_eog(t))
        {
            TurnEnd::Length
        } else {
            TurnEnd::Other
        };
        let (_, pending) = self
            .echo
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .record_deferred(prompt, a, e, msg, &r.tokens, end, session);
        // Write to OS page cache immediately (~10 us so subsequent reads/attach see the record)
        // and run the NVMe f.sync_data() in the background so `[DONE]` is never blocked.
        if let Some(f) = pending.and_then(|p| p.write_buffered()) {
            sync_files_bg(vec![f]);
        }
    }

    /// HISTORY-REWRITE: keep the history turns this request fed as rendered (see `EchoStore::adopt`);
    /// the file appends run after the store's mutex is released, with NVMe fsync in the background.
    #[expect(clippy::type_complexity)]
    fn echo_adopt(
        &self,
        prompt: &[Token],
        adopt: Option<&(Vec<(usize, usize, usize)>, Json, Vec<Option<String>>)>,
        session: Option<&str>,
    ) {
        let Some((turns, msgs, sent)) = adopt else {
            return;
        };
        let pending = self
            .echo
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .adopt(prompt, turns, msgs, sent, session);
        let files: Vec<std::fs::File> = pending
            .into_iter()
            .filter_map(|p| p.write_buffered())
            .collect();
        if !files.is_empty() {
            sync_files_bg(files);
        }
    }

    pub(crate) fn check_tokens(&self, toks: &[Token]) -> Result<(), String> {
        if let Some(t) = toks.iter().find(|&&t| t as usize >= self.n_vocab) {
            return Err(format!("token id {t} out of vocab"));
        }
        if toks.is_empty() {
            return Err("empty prompt".into());
        }
        Ok(())
    }
}

/// Route a request. Blocking work (generation) is done in `spawn_blocking`.
pub async fn handle<E: Engine>(
    st: Arc<State<E>>,
    method: &str,
    path: &str,
    query: &str,
    body: &[u8],
) -> Reply {
    handle_session(st, method, path, query, body, None).await
}

/// [`handle`] with the conversation's session hint (`X-Oxe-Session`, forwarded by the
/// controller). A hint only: echo records are found by their token chain, never by this id.
pub async fn handle_session<E: Engine>(
    st: Arc<State<E>>,
    method: &str,
    path: &str,
    query: &str,
    body: &[u8],
    session: Option<String>,
) -> Reply {
    handle_request(st, method, path, query, body, session, None).await
}

/// v0.2.0 H5: `X-Oxe-Turn-Kind` as written to the ledger: at most 32 characters of
/// `[A-Za-z0-9_.-]` (others dropped). A free label (`chat`, `compaction`, `branch_summary`,
/// `prefill`, `subagent`, anything a client uses); it changes nothing else.
pub fn ledger_label(k: &str) -> String {
    k.chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-'))
        .take(32)
        .collect()
}

/// [`handle_session`] with the turn label (`X-Oxe-Turn-Kind`, v0.2.0 H5): a free label copied to
/// the ledger; it places no checkpoint and selects nothing (before v0.2.0 `compaction` placed a cut).
pub async fn handle_request<E: Engine>(
    st: Arc<State<E>>,
    method: &str,
    path: &str,
    query: &str,
    body: &[u8],
    session: Option<String>,
    turn_kind: Option<String>,
) -> Reply {
    handle_policy(st, method, path, query, body, session, turn_kind, false).await
}

/// [`handle_request`] with the controller's state policy (`X-Oxe-State-Policy: ephemeral`, LAN
/// share: a request from another device). An ephemeral generation has RAM-only, request-scoped
/// state (see [`GenParams::ephemeral`]): no echo splice or record, no session hint, no post-reply
/// state write, no idle re-prefill, no prefix reuse; the local live session is held and restored.
#[allow(clippy::too_many_arguments)]
pub async fn handle_policy<E: Engine>(
    st: Arc<State<E>>,
    method: &str,
    path: &str,
    query: &str,
    body: &[u8],
    session: Option<String>,
    turn_kind: Option<String>,
    ephemeral: bool,
) -> Reply {
    handle_hints(
        st,
        method,
        path,
        query,
        body,
        session,
        turn_kind,
        ephemeral,
        Hints::default(),
    )
    .await
}

/// v0.2.0 client-neutral request hints read from headers (HARNESS-RS-PLAN sec. 3; engine API doc
/// `archived docs/lab-notes/SERVER.md`). A hint never selects arithmetic for the tokens it does not touch and
/// is ignored by a server that lacks it. H6 (`max_tokens: 0`) is a body field, not a header.
#[derive(Clone, Copy, Debug, Default)]
pub struct Hints {
    /// H4 `X-Oxe-Snapshot: keep`: keep a snapshot at the deepest boundary the request processes on
    /// anyway (no new split: the hint never changes the arithmetic) at or before the end of its last
    /// message (chat; the prompt end for `/completion`) and not before that message's start; the
    /// newest 2 per session. The reply reports `timings.snap_pos` (null + `snap_reason` when none).
    pub snapshot_keep: bool,
    /// v0.5.10 `X-Oxe-Mode: fast` (case-insensitive): opt into near-lossless fast decode/verify.
    pub fast_mode: bool,
}

/// [`handle_policy`] with the v0.2.0 hints.
#[allow(clippy::too_many_arguments)]
pub async fn handle_hints<E: Engine>(
    st: Arc<State<E>>,
    method: &str,
    path: &str,
    query: &str,
    body: &[u8],
    session: Option<String>,
    turn_kind: Option<String>,
    ephemeral: bool,
    hints: Hints,
) -> Reply {
    handle_hints_with_key(
        st, method, path, query, body, session, turn_kind, ephemeral, hints, 0,
    )
    .await
}

/// [`handle_hints`] with the authenticated API key's per-process tenant hash (`0` when no API
/// key is configured) for strict multi-tenant `WorkspaceSam` isolation.
#[allow(clippy::too_many_arguments)]
pub async fn handle_hints_with_key<E: Engine>(
    st: Arc<State<E>>,
    method: &str,
    path: &str,
    query: &str,
    body: &[u8],
    session: Option<String>,
    turn_kind: Option<String>,
    ephemeral: bool,
    hints: Hints,
    api_key_hash: u64,
) -> Reply {
    let header_mode = hints.fast_mode.then_some("fast");
    handle_hints_with_key_and_mode(
        st,
        method,
        path,
        query,
        body,
        session,
        turn_kind,
        ephemeral,
        hints,
        api_key_hash,
        header_mode,
    )
    .await
}

/// [`handle_hints_with_key`] with an explicit parsed `X-Oxe-Mode` header (`"fast"` | `"turbo"` | `"strict"`).
#[allow(clippy::too_many_arguments)]
pub async fn handle_hints_with_key_and_mode<E: Engine>(
    st: Arc<State<E>>,
    method: &str,
    path: &str,
    query: &str,
    body: &[u8],
    session: Option<String>,
    turn_kind: Option<String>,
    ephemeral: bool,
    hints: Hints,
    api_key_hash: u64,
    header_mode: Option<&str>,
) -> Reply {
    handle_for_tenant(
        st,
        method,
        path,
        query,
        body,
        session,
        turn_kind,
        ephemeral,
        hints,
        Tenant::KeyHash(api_key_hash),
        header_mode,
        None,
    )
    .await
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Tenant {
    KeyHash(u64),
    LocalLoopback,
}

impl Tenant {
    pub(crate) fn scope<E: Engine>(
        self,
        st: &State<E>,
        session: Option<&str>,
        ephemeral: bool,
    ) -> Option<crate::workspace_sam::WorkspaceSamScope> {
        match self {
            Self::KeyHash(hash) => st.sam_scope(hash, session, ephemeral),
            Self::LocalLoopback => {
                let mut scope = st.sam_scope(0, session, ephemeral)?;
                scope.local_loopback = true;
                Some(scope)
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn handle_for_tenant<E: Engine>(
    st: Arc<State<E>>,
    method: &str,
    path: &str,
    query: &str,
    body: &[u8],
    session: Option<String>,
    turn_kind: Option<String>,
    ephemeral: bool,
    hints: Hints,
    tenant: Tenant,
    header_mode: Option<&str>,
    digest: Option<crate::prefix_store::Sha256>,
) -> Reply {
    if method == "POST" {
        if let Some(ft) = &st.future_turn {
            ft.interrupt(path != "/v1/chat/completions" && path != "/v1/messages");
        }
    }
    let header_mode = header_mode.or_else(|| hints.fast_mode.then_some("fast"));
    // exact paths like llama-server (REVIEW S4: a trimmed `/v1/chat/completions/` ran as a chat
    // completion while the controller did not treat it as inference)
    let parse = || -> Result<Json, Reply> {
        if body.is_empty() {
            return Ok(json!({}));
        }
        serde_json::from_slice(body).map_err(|e| bad(format!("invalid JSON body: {e}")))
    };
    match (method, path) {
        ("GET", "/metrics") => Reply::Json(
            200,
            json!({"shadow_strict":crate::shadow_strict::status(),"elastic_memory":st.elastic_report.load().as_ref().clone()}),
        ),
        ("GET", "/health") | ("GET", "/v1/health") | ("GET", "/v1/status") | ("GET", "/status") => {
            if st.shutting_down.load(Ordering::SeqCst) {
                return Reply::Json(503, json!({"status":"draining"}));
            }
            let quantum = st.fair.quantum();
            let throughput = st.throughput();
            let mut health = json!({"status":"ok",
                "throughput": throughput,
                "multi_stream": quantum.is_some() || st.uses_native_batch(),
                "fair_quantum_ms": quantum.map_or(0, |q| q.as_millis())});
            if matches!(path, "/v1/status" | "/status") {
                if st.uses_native_batch() {
                    health["batch_max_seqs"] = json!(st.batch.max_seqs());
                    health["batch_peak_active"] =
                        json!(st.batch.peak_active.load(Ordering::Relaxed));
                }
                health["tuned_width"] = json!(crate::tune::installed_width());
                health["shadow_strict"] = crate::shadow_strict::status();
                health["elastic_memory"] = st.elastic_report.load().as_ref().clone();
                if let Some(fields) = health["throughput"]["silicon"].as_object().cloned() {
                    health.as_object_mut().unwrap().extend(fields);
                }
            }
            if let Some(backend) = health["throughput"]["silicon"]["active_backend"].as_str() {
                health["active_backend"] = json!(backend);
            }
            let info = st.engine_status(&throughput);
            for field in ["expert_slots_per_layer", "experts_per_layer"] {
                if let Some(value) = info.get(field) {
                    health[field] = value.clone();
                }
            }
            #[cfg(feature = "npu-device")]
            if let Some(caps) = oxn::device::live_caps() {
                health["hexagon_v73"] = json!({
                    "fitq_hmx": caps & oxn::CAP_FITQ2_GEMM != 0,
                    "w8a8": caps & oxn::CAP_GEMM_W8A8 != 0,
                    "hmx_w4a8": caps & oxn::CAP_GEMM_W4A8 != 0,
                    "dsa": caps & oxn::CAP_DSA != 0,
                    "vtcm_draft": caps & oxn::CAP_VTCM_DRAFT != 0,
                });
            }
            Reply::Json(200, health)
        }
        ("GET", "/v1/models") | ("GET", "/models") => {
            Reply::Json(200, st.models(crate::responses::has_client_version(query)))
        }
        ("GET", p)
            if p.strip_prefix("/v1/models/")
                .is_some_and(|id| !id.is_empty()) =>
        {
            st.model(&percent_decode(&p["/v1/models/".len()..]))
        }
        // the OpenAI legacy completions (`text_completion`), built on the native completion path; the
        // engine's own /completion(s) keep llama-server's native shape
        ("POST", "/v1/completions") => {
            let b = match parse() {
                Ok(b) => b,
                Err(r) => return r,
            };
            if ephemeral {
                v1_completion(st, b, None, true, false, tenant, header_mode, None).await
            } else {
                v1_completion(
                    st,
                    b,
                    session,
                    false,
                    hints.snapshot_keep,
                    tenant,
                    header_mode,
                    digest,
                )
                .await
            }
        }
        ("GET", "/_local/status") => Reply::Json(
            200,
            json!({
                "active_requests":st.work.load(Ordering::SeqCst).max(crate::http::admissions())
            }),
        ),
        ("GET", "/props") => Reply::Json(200, st.props()),
        ("GET", "/slots") => {
            if !st.cfg.slots {
                return Reply::Json(
                    501,
                    api::error_json(501, "This server does not support slots endpoint."),
                );
            }
            let count = if st.uses_native_batch() {
                st.batch.max_seqs()
            } else {
                1
            };
            Reply::Json(
                200,
                st.metrics.slots(count, st.n_ctx, st.speculative_enabled()),
            )
        }
        ("POST", p) if p.starts_with("/slots") => {
            let _ = query;
            Reply::Json(
                501,
                api::error_json(501, "slot save/restore is not supported by oxe-server yet"),
            )
        }
        ("POST", "/tokenize") => {
            let b = match parse() {
                Ok(b) => b,
                Err(r) => return r,
            };
            let Some(content) = b.get("content").and_then(Json::as_str) else {
                return Reply::Json(200, json!({"tokens": []}));
            };
            let add_special = b
                .get("add_special")
                .and_then(Json::as_bool)
                .unwrap_or(false);
            let parse_special = b
                .get("parse_special")
                .and_then(Json::as_bool)
                .unwrap_or(true);
            let toks = st.tok.encode(content, add_special, parse_special);
            if b.get("with_pieces")
                .and_then(Json::as_bool)
                .unwrap_or(false)
            {
                let v: Vec<Json> = toks
                    .iter()
                    .map(|&t| {
                        let p = st.tok.piece(t, true);
                        let piece = match String::from_utf8(p.clone()) {
                            Ok(s) => Json::String(s),
                            Err(_) => p.iter().map(|&b| Json::from(b)).collect(),
                        };
                        json!({"id": t, "piece": piece})
                    })
                    .collect();
                Reply::Json(200, json!({"tokens": v}))
            } else {
                Reply::Json(200, json!({"tokens": toks}))
            }
        }
        ("POST", "/detokenize") => {
            let b = match parse() {
                Ok(b) => b,
                Err(r) => return r,
            };
            let toks: Vec<Token> = b
                .get("tokens")
                .and_then(Json::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|x| {
                            x.as_u64().map(|v| Token::try_from(v).unwrap_or(Token::MAX))
                        })
                        .collect()
                })
                .unwrap_or_default();
            if let Err(e) =
                st.check_tokens(&toks)
                    .or_else(|e| if toks.is_empty() { Ok(()) } else { Err(e) })
            {
                return bad(e);
            }
            Reply::Json(200, json!({"content": st.tok.decode(&toks, true)}))
        }
        // CACHE-PERFECT P2 state store (the controller's /_local/cache routes forward here)
        ("GET", "/state-cache") => {
            use std::sync::TryLockError;
            let st2 = st.clone();
            // #213: never wait for a running generation (it holds the worker): report busy
            let r = tokio::task::spawn_blocking(move || {
                let _gate = match st2.persist_gate.try_lock() {
                    Ok(g) => g,
                    Err(TryLockError::Poisoned(p)) => p.into_inner(),
                    Err(TryLockError::WouldBlock) => return Err(()),
                };
                let w = match st2.worker.try_lock() {
                    Ok(w) => w,
                    Err(TryLockError::Poisoned(p)) => {
                        // recover with the guard we already hold (locking again would deadlock)
                        let mut g = p.into_inner();
                        let w = &mut *g;
                        w.cache.reset(&mut w.engine);
                        st2.worker.clear_poison();
                        g
                    }
                    Err(TryLockError::WouldBlock) => return Err(()),
                };
                Ok(w.states.as_ref().map(|s| {
                    let mut u = s.usage();
                    u["preload"] = st2.preload_status.lock().unwrap().clone();
                    u
                }))
            })
            .await
            .ok();
            match r {
                Some(Ok(Some(j))) => Reply::Json(200, j),
                Some(Err(())) => Reply::Json(
                    409,
                    api::error_json(409, "busy: a request or state write is running"),
                ),
                _ => Reply::Json(404, api::error_json(404, "state cache is off")),
            }
        }
        // P2b preload (T1-WARM contract): restore a session's newest snapshot into the idle engine
        // in the background; any request cancels it within one block (~5 ms) and it never queues
        // ahead of one (it only runs when it gets the worker at once and no request came since)
        ("POST", "/state-cache/preload") => {
            let b = match parse() {
                Ok(b) => b,
                Err(r) => return r,
            };
            if !st.state_cache {
                return Reply::Json(404, api::error_json(404, "state cache is off"));
            }
            let hint = b.get("session").and_then(Json::as_str).map(str::to_string);
            let req_no = st.reqs.load(Ordering::SeqCst);
            let flag = Arc::new(AtomicBool::new(false));
            // v0.1.4 (PRELOAD-RACE): "busy" means a request, a state write, an idle job or another
            // preload is in flight ([`State::work`]) or a request came since; never a timeout. Any
            // other holder of the worker (a status read, budget / clear) is short: wait for it.
            let work = loop {
                // Register eagerly before checking the generation to avoid a lost preemption.
                let preempted = st.request_started.notified();
                tokio::pin!(preempted);
                preempted.as_mut().enable();
                if st.work.load(Ordering::SeqCst) > 0 || st.reqs.load(Ordering::SeqCst) != req_no {
                    return Reply::Json(200, json!({"status": "busy"}));
                }
                // decided without an await while the guard lives (the route's future stays Send)
                let step: Result<WorkGuard, Option<&str>> = {
                    let w = match st.worker.try_lock() {
                        Ok(w) => Some(w),
                        Err(std::sync::TryLockError::Poisoned(p)) => Some(p.into_inner()),
                        Err(std::sync::TryLockError::WouldBlock) => None,
                    };
                    match w {
                        None => Err(None),
                        Some(w) if !w.cache.tokens.is_empty() || w.preloaded.is_some() => {
                            Err(Some("live"))
                        }
                        Some(w)
                            if w.states
                                .as_ref()
                                .is_none_or(|s| s.budget == 0 || s.newest_plan(None).is_none()) =>
                        {
                            Err(Some("none"))
                        }
                        Some(w) => {
                            // counted and armed while the worker is held: a request that comes after
                            // this finds the flag (and its own counter bump makes the task give up)
                            let work = st.begin_work();
                            *st.preload.lock().unwrap() = Some(flag.clone());
                            *st.preload_status.lock().unwrap() = json!({"status": "running"});
                            drop(w);
                            Ok(work)
                        }
                    }
                };
                match step {
                    Ok(work) => break work,
                    Err(Some(status)) => return Reply::Json(200, json!({"status": status})),
                    Err(None) => {
                        // Avoid detaching blocking mutex waiters on the Tokio blocking pool;
                        // wake immediately on preemption or re-probe the short holder shortly.
                        tokio::select! {
                            biased;
                            _ = preempted => return Reply::Json(200, json!({"status": "busy"})),
                            _ = tokio::time::sleep(std::time::Duration::from_micros(200)) => {}
                        }
                    }
                }
            };
            let st2 = st.clone();
            tokio::task::spawn_blocking(move || {
                // never wait for a request: a request raises `flag` and bumps `reqs` before it
                // queues for the worker, so the preload never runs ahead of one. Any other holder
                // here is short (a status read, budget / clear: a state write or an idle job only
                // follows a request), so the task waits for it instead of giving up on a clock
                // (v0.1.4 FLAKY-PRELOAD-TEST, then PRELOAD-RACE: a preempted short holder outlived
                // the old 200 ms bound under CPU load).
                let r = (|| {
                    let mut w = loop {
                        if flag.load(Ordering::SeqCst) || st2.reqs.load(Ordering::SeqCst) != req_no
                        {
                            return ("cancelled", 0, 0.0);
                        }
                        match st2.worker.try_lock() {
                            Ok(w) => break w,
                            Err(std::sync::TryLockError::Poisoned(p)) => {
                                let mut g = p.into_inner();
                                let w = &mut *g;
                                w.cache.reset(&mut w.engine);
                                st2.worker.clear_poison();
                                break g;
                            }
                            Err(std::sync::TryLockError::WouldBlock) => {
                                std::thread::sleep(std::time::Duration::from_micros(200));
                            }
                        }
                    };
                    if flag.load(Ordering::SeqCst) || st2.reqs.load(Ordering::SeqCst) != req_no {
                        return ("cancelled", 0, 0.0);
                    }
                    w.preload(hint.as_deref(), &flag)
                })();
                // PRELOAD-RACE: the status is published only after the worker is released and the
                // work unit is done, so whoever reads "done" finds the worker free (the old order
                // published it under the lock: a second preload right after saw a held worker)
                drop(work);
                let (status, pos, ms) = r;
                *st2.preload_status.lock().unwrap() =
                    json!({"status": status, "pos": pos, "ms": ms});
            });
            Reply::Json(202, json!({"status": "started"}))
        }
        ("POST", "/state-cache/budget") | ("POST", "/state-cache/clear") => {
            let b = match parse() {
                Ok(b) => b,
                Err(r) => return r,
            };
            let clear = path.ends_with("/clear");
            let st2 = st.clone();
            let r = tokio::task::spawn_blocking(move || -> Result<Json, (u16, String)> {
                // after the state write in flight (if any), then refused while a request runs
                let _gate = st2.persist_gate.lock().unwrap_or_else(|p| p.into_inner());
                let mut w = st2.worker.try_lock().map_err(|_| (409, "a request is running".to_string()))?;
                // fair slicing: a suspended generation is a running request (a resume would undo a clear)
                if w.park_pending || st2.fair.suspended() > 0 {
                    return Err((409, "a request is running".to_string()));
                }
                let w = &mut *w;
                if w.states.is_none() {
                    return Err((404, "state cache is off".into()));
                }
                let mut echo = st2.echo.lock().unwrap_or_else(|p| p.into_inner());
                if !clear {
                    let bytes = b.get("bytes").and_then(Json::as_u64).ok_or((400, "\"bytes\" must be a non-negative integer".to_string()))?;
                    let s = w.states.as_mut().unwrap();
                    let was_off = s.budget == 0;
                    let freed = s.set_budget(bytes);
                    // Codex P2/P3 review 2: budget 0 = no conversation state goes to disk at all: the
                    // segmented store, the echo records' files and the legacy prefix / session stores
                    // (parks fall back to RAM). Raising it again brings all of them back.
                    if bytes == 0 && !was_off {
                        *st2.echo_dir_off.lock().unwrap() = echo.set_disk(None);
                        w.legacy_off = Some((w.store.take(), w.sessions.take()));
                    } else if bytes > 0 && was_off {
                        if let Some(d) = st2.echo_dir_off.lock().unwrap().take() {
                            echo.set_disk(Some(d));
                        }
                        if let Some((p, se)) = w.legacy_off.take() {
                            w.store = p;
                            w.sessions = se;
                        }
                    }
                    let s = w.states.as_ref().unwrap();
                    return Ok(json!({"budget_bytes": s.budget, "used_bytes": s.refresh_usage(), "freed_bytes": freed, "legacy_stores": if w.legacy_off.is_some() { "off" } else { "on" }}));
                }
                let scope = b.get("scope").and_then(Json::as_str).unwrap_or("all").to_string();
                if let Some(memo) = &st2.memo { memo.lock().unwrap().clear(); }
                // Purge in-memory turn-prefix tokenization LRU so cleared sessions leave zero text behind.
                st2.tok_cut_cache
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .clear();
                let s = w.states.as_mut().unwrap();
                let other_model = b.get("model").and_then(Json::as_str).filter(|m| *m != s.ident.model_key());
                if scope == "session" {
                    // Codex P2/P3 review 1: purge the session from every tier, keep what others need
                    let sid = b.get("session").and_then(Json::as_str).ok_or((400, "session scope needs a session id".to_string()))?.to_string();
                    let (freed, ram, legacy, hint) = purge_session(w, &sid)?;
                    // A session may have populated the default or hinted workspace.
                    w.engine.clear_cow_scope(&|key| key == sid || match &hint {
                        Some(h) => crate::state_store::hint_hash(key) == *h,
                        None => key == crate::workspace_sam::DEFAULT_SCOPE_KEY,
                    });
                    let s = w.states.as_ref().unwrap();
                    // the echo records of its hint go when no fork of it (same hint) is left
                    let echo_n = match &hint {
                        Some(h) if !s.hint_in_use(h) => echo.drop_hint_hash(h),
                        _ => 0,
                    };
                    // v0.5.4: purge scoped WorkspaceSam alongside echo records
                    st2.workspace_sam.purge_scope_key(&sid);
                    match &hint {
                        Some(h) if !s.hint_in_use(h) => {
                            st2.workspace_sam.purge_hint_hash(h);
                        }
                        None => {
                            st2.workspace_sam.purge_default_scopes();
                        }
                        _ => {}
                    }
                    return Ok(json!({"freed_bytes": freed, "used_bytes": s.refresh_usage(), "ram_states": ram, "legacy_entries": legacy, "echo_records": echo_n}));
                }
                if scope == "hint" {
                    // v0.2.0 EG5: every session CREATED under this exact request hint (`X-Oxe-Session`),
                    // purged as one session clear each; blocks other sessions still name (a parent's
                    // or shared anchor, the system prompt) stay. Unknown hint: nothing to do (200).
                    let hint = b.get("hint").and_then(Json::as_str).filter(|h| valid_hint(h)).ok_or((400, "hint scope needs a hint of 1-128 characters [A-Za-z0-9._-]".to_string()))?;
                    let h = crate::state_store::hint_hash(hint);
                    // a session another hint also owns (continued or absorbed across hints) is kept:
                    // only this hint's ownership goes (Manifest::owners)
                    w.engine.clear_cow_scope(&|key| key == hint);
                    let sids = w.states.as_ref().unwrap().sessions_with_hint(&h);
                    let (mut freed, mut ram, mut legacy, mut purged, mut released) = (0u64, 0usize, 0usize, 0usize, 0usize);
                    for sid in &sids {
                        if w.states.as_mut().unwrap().release_owner(sid, &h).map_err(|e| (500, e))? {
                            released += 1;
                            continue;
                        }
                        let (f, r, l, _) = purge_session(w, sid)?;
                        freed += f;
                        ram += r;
                        legacy += l;
                        purged += 1;
                    }
                    let s = w.states.as_ref().unwrap();
                    let echo_n = if s.hint_in_use(&h) { 0 } else { echo.drop_hint_hash(&h) };
                    if !s.hint_in_use(&h) {
                        st2.workspace_sam.purge_hint_hash(&h);
                    }
                    return Ok(json!({"freed_bytes": freed, "used_bytes": s.refresh_usage(), "sessions": purged, "released": released, "ram_states": ram, "legacy_entries": legacy, "echo_records": echo_n}));
                }
                let freed = match (scope.as_str(), other_model) {
                    ("model", Some(key)) => {
                        // another model's directory under the root (only one in this store's format)
                        if key.len() != 16 || !key.bytes().all(|c| c.is_ascii_hexdigit()) {
                            return Err((400, "bad model key".into()));
                        }
                        let d = s.root.join(key);
                        let n = crate::state_store::dir_bytes(&d);
                        if d.join("identity.json").is_file() && std::fs::remove_dir_all(&d).is_ok() { n } else { 0 }
                    }
                    _ => s.clear(&scope, None).map_err(|e| (400, e))?,
                };
                let used = s.refresh_usage();
                let mut legacy = 0;
                if other_model.is_none() {
                    // the RAM side of the same scope: live state, parked sessions, echo records, and the
                    // legacy disk stores' entries of this engine (Codex P2/P3 review 3)
                    w.cache.reset(&mut w.engine);
                    let _ = w.cache.drain_parked();
                    w.engine.clear_cow_pool();
                    w.live_blocks.clear();
                    w.preloaded = None;
                    echo.clear();
                    st2.workspace_sam.clear_all();
                    let all = |_: &[u32]| true;
                    for ps in [w.store.as_mut(), w.sessions.as_mut()].into_iter().flatten() {
                        legacy += ps.remove_where(&all);
                    }
                    if let Some((p, se)) = w.legacy_off.as_mut() {
                        for ps in [p.as_mut(), se.as_mut()].into_iter().flatten() {
                            legacy += ps.remove_where(&all);
                        }
                    }
                }
                Ok(json!({"freed_bytes": freed, "used_bytes": used, "legacy_entries": legacy}))
            })
            .await
            .unwrap_or_else(|_| Err((500, "state cache task failed".into())));
            match r {
                Ok(j) => Reply::Json(200, j),
                Err((c, m)) => Reply::Json(c, api::error_json(c, &m)),
            }
        }
        ("POST", "/apply-template") => {
            let b = match parse() {
                Ok(b) => b,
                Err(r) => return r,
            };
            match prepare_chat(&st, &b) {
                // CACHE-PERFECT contract checks (tools/cache_contract.py): `"return_tokens": true` adds
                // the prompt's token ids exactly as a chat request tokenizes it, `"echo": true` the ids
                // after the echo splice and its report; with `--engine stub` no weights are loaded
                Ok(pc) => {
                    // `"count_only": true` (v0.2.0): the exact prompt length and the context size only; the
                    // count is the length of the same render `return_tokens` reports, nothing else
                    if b.get("count_only").and_then(Json::as_bool).unwrap_or(false) {
                        let r = st.render(&pc, false);
                        let mut out = json!({"n_prompt_tokens": r.tokens.len(), "n_ctx": st.n_ctx});
                        if b.get("echo").and_then(Json::as_bool).unwrap_or(false) {
                            let (sp, _) = st.splice(&r, &pc.inputs);
                            out["n_echo_tokens"] = json!(sp.len());
                        }
                        return Reply::Json(200, out);
                    }
                    let mut out = json!({"prompt": pc.applied.prompt});
                    if b.get("return_tokens")
                        .and_then(Json::as_bool)
                        .unwrap_or(false)
                    {
                        let r = st.render(&pc, false);
                        out["generation_prompt"] =
                            Json::String(pc.applied.generation_prompt.clone());
                        out["msg_starts"] = json!(r.msg_starts);
                        out["assistant_spans"] = json!(r.asst);
                        if b.get("echo").and_then(Json::as_bool).unwrap_or(false) {
                            let (sp, rep) = st.splice(&r, &pc.inputs);
                            out["echo_tokens"] = json!(sp);
                            out["echo"] = rep.to_json();
                        }
                        out["tokens"] = json!(r.tokens);
                    }
                    Reply::Json(200, out)
                }
                Err(r) => r,
            }
        }
        ("POST", "/completion") | ("POST", "/completions") => {
            let b = match parse() {
                Ok(b) => b,
                Err(r) => return r,
            };
            // as chat: an ephemeral (LAN share) request keeps no session and writes no state
            completion(
                st,
                b,
                if ephemeral { None } else { session },
                ephemeral,
                hints.snapshot_keep && !ephemeral,
                tenant,
                header_mode,
                digest,
            )
            .await
        }
        (
            "POST",
            "/v1/chat/completions"
            | "/chat/completions"
            | "/v1/messages"
            | "/v1/messages/count_tokens",
        ) => {
            let wire = match path {
                "/v1/messages" => ChatWire::Messages,
                "/v1/messages/count_tokens" => ChatWire::Count,
                _ => ChatWire::OpenAi,
            };
            let body = parse().and_then(|b| match wire {
                ChatWire::OpenAi => Ok(b),
                _ => anthropic::translate(&b, wire == ChatWire::Count).map_err(bad),
            });
            let reply = match body {
                Err(r) => r,
                Ok(b) if ephemeral => {
                    chat_completion(
                        st,
                        b,
                        None,
                        None,
                        true,
                        false,
                        tenant,
                        header_mode,
                        None,
                        wire,
                    )
                    .await
                }
                Ok(b) => {
                    chat_completion(
                        st,
                        b,
                        session,
                        turn_kind,
                        false,
                        hints.snapshot_keep,
                        tenant,
                        header_mode,
                        digest,
                        wire,
                    )
                    .await
                }
            };
            match reply {
                Reply::Json(code, v) if code >= 400 && wire != ChatWire::OpenAi => Reply::Json(
                    code,
                    anthropic::error(
                        code,
                        v["error"]["message"].as_str().unwrap_or("request failed"),
                    ),
                ),
                other => other,
            }
        }
        ("POST", "/v1/responses") | ("POST", "/responses") => {
            let b = match parse() {
                Ok(b) => b,
                Err(r) => return r,
            };
            let prep = match crate::responses::parse_request(&b) {
                Ok(p) => p,
                Err(r) => return r,
            };
            let fallback_model = prep
                .requested_model
                .clone()
                .unwrap_or_else(|| st.cfg.model_name.clone());
            let eff_session = if ephemeral {
                None
            } else {
                session.or(prep.prompt_cache_key)
            };
            let reply = if ephemeral {
                chat_completion(
                    st,
                    prep.chat_body,
                    None,
                    None,
                    true,
                    false,
                    tenant,
                    header_mode,
                    None,
                    ChatWire::OpenAi,
                )
                .await
            } else {
                chat_completion(
                    st,
                    prep.chat_body,
                    eff_session,
                    turn_kind,
                    false,
                    hints.snapshot_keep,
                    tenant,
                    header_mode,
                    digest,
                    ChatWire::OpenAi,
                )
                .await
            };
            match reply {
                Reply::Json(200, v) => Reply::Json(
                    200,
                    crate::responses::chat_json_to_response(&v, &prep.tools),
                ),
                Reply::Json(code, v) => Reply::Json(code, v),
                Reply::Stream(rx) => Reply::Stream(crate::responses::bridge_chat_stream(
                    rx,
                    fallback_model,
                    prep.tools,
                )),
            }
        }
        _ => Reply::Json(404, api::error_json(404, "File Not Found")),
    }
}

/// A rendered chat prompt: tokens and the message layout from the template's delimiter offsets.
struct Rendered {
    future: Option<Arc<FuturePrefix>>,
    tokens: Vec<Token>,
    /// token range [`<|im_start|>`, `<|im_end|>`) of each history assistant turn; None = unknown layout
    asst: Option<Vec<(usize, usize)>>,
    /// every message start (template `<|im_start|>`)
    msg_starts: Vec<usize>,
    tool_starts: Vec<usize>,
    first_user: Option<usize>,
    last_user: Option<usize>,
    /// every user-message start
    user_starts: Vec<usize>,
}

struct PreparedChat {
    applied: chat::Applied,
    inputs: chat::ChatInputs,
}

fn prepare_chat<E: Engine>(st: &State<E>, body: &Json) -> Result<PreparedChat, Reply> {
    let Some(tmpl) = &st.tmpl else {
        return Err(Reply::Json(
            500,
            api::error_json(500, "model has no chat template"),
        ));
    };
    let inputs = chat::chat_inputs(body, &st.cfg.chat_opts, tmpl).map_err(|e| {
        if e.0.contains("(this model takes text only)") {
            Reply::Json(
                400,
                api::error_json_with(400, &e.0, "unsupported_content_type", Some("messages")),
            )
        } else {
            bad(e.0)
        }
    })?;
    let applied =
        chat::apply(tmpl, &inputs).map_err(|e| bad(format!("chat template error: {e:#}")))?;
    Ok(PreparedChat { applied, inputs })
}

/// Echo fields go into `timings` only for requests with assistant turns in their history (the
/// llama-server shape of a first turn stays as it was).
fn add_echo_timings(resp: &mut Json, echo: &Option<Json>) {
    if let (Some(Json::Object(t)), Some(Json::Object(e))) = (resp.get_mut("timings"), echo) {
        for (k, v) in e {
            t.insert(k.clone(), v.clone());
        }
    }
}

fn gen_error_reply(e: GenError) -> Reply {
    match e {
        GenError::ExceedContext(n, c) => Reply::Json(400, api::exceed_context_json(n, c)),
        GenError::Engine(e) => Reply::Json(500, api::error_json(500, &e.0)),
        GenError::Cancelled => Reply::Json(500, api::error_json(500, "cancelled")),
    }
}

fn gen_error_json(e: GenError) -> Json {
    match gen_error_reply(e) {
        Reply::Json(_, j) => j,
        _ => unreachable!(),
    }
}

/// Sets the cancel flag if this future is dropped before the generation returns: hyper
/// drops a non-streamed request's future when its client disconnects.
struct DropCancel(Arc<AtomicBool>, bool);
impl Drop for DropCancel {
    fn drop(&mut self) {
        if !self.1 {
            self.0.store(true, Ordering::Relaxed);
        }
    }
}
/// Clears `running` on every exit, unwinding included.
struct ClearRunning<'a>(&'a Mutex<Option<Arc<AtomicBool>>>);
impl Drop for ClearRunning<'_> {
    fn drop(&mut self) {
        *self.0.lock().unwrap_or_else(|p| p.into_inner()) = None;
    }
}
pub(crate) async fn run_choices<E: Engine>(
    st: &Arc<State<E>>,
    prompt: Vec<Token>,
    mut gp: GenParams,
    n: usize,
    mut render: impl FnMut(&mut GenResult) -> Result<Json, Reply>,
) -> Reply {
    let clock = oxe_core::receipt::RequestClock::start();
    st.persist_owner.get_or_init(|| Arc::downgrade(st));
    let queued = std::time::Instant::now();
    let work = st.begin_work();
    let owner = st;
    let st = st.clone();
    let flag = gp.cancel.get_or_insert_with(Default::default).clone();
    let mut guard = DropCancel(flag.clone(), false);
    let outcome = tokio::task::spawn_blocking(move || {
        let _work = work;
        let mut w = st.lock_worker();
        if gp.cancelled() {
            return Err(GenError::Cancelled);
        }
        register_running(&st.running, &st.shutting_down, flag)?;
        let _running = ClearRunning(&st.running);
        let _slot = st.enter_slot(&gp);
        gp.queue_ms = crate::generate::ms_since(queued);
        let enabled =
            !std::env::var("OXE_QUANTUM_FORK").is_ok_and(|v| v.trim().eq_ignore_ascii_case("off"));
        let start = std::time::Instant::now();
        let rows = w.generate_choices(&st.tok, &prompt, &gp, n, enabled, &st.quantum)?;
        Ok((rows, crate::generate::ms_since(start)))
    })
    .await;
    guard.1 = true;
    let (mut results, elapsed_ms) = match outcome {
        Ok(Ok(rows)) => rows,
        Ok(Err(e)) => return gen_error_reply(e),
        Err(e) => return Reply::Json(500, api::error_json(500, &format!("worker panicked: {e}"))),
    };
    let mut response = Json::Null;
    let mut choices = Vec::with_capacity(n);
    for (i, r) in results.iter_mut().enumerate() {
        let mut row = match render(r) {
            Ok(row) => row,
            Err(e) => return e,
        };
        let mut choice = row["choices"][0].take();
        choice["index"] = i.into();
        if r.timings.exactness_sha256.is_some() {
            choice["timings"] = row["timings"].take();
        }
        choices.push(choice);
        if i == 0 {
            response = row;
        }
    }
    let decoded: usize = results.iter().map(|r| r.n_decoded).sum();
    let evaluated: usize = results.iter().map(|r| r.timings.prompt_n).sum();
    let reasoning: usize = results.iter().map(|r| r.reasoning_tokens).sum();
    response["choices"] = choices.into();
    response["usage"]["completion_tokens"] = decoded.into();
    response["usage"]["total_tokens"] = (results[0].n_prompt + decoded).into();
    response["usage"]["completion_tokens_details"]["reasoning_tokens"] = reasoning.into();
    // Report elapsed worker time once, including when choice zero retired early.
    let mut totals = results[0].timings.clone();
    totals.exactness_sha256 = None;
    totals.exactness_verified = None;
    totals.prompt_n = evaluated;
    totals.prompt_ms = results.iter().map(|r| r.timings.prompt_ms).sum();
    totals.predicted_n = decoded;
    totals.predicted_ms = (elapsed_ms - totals.prompt_ms).max(0.);
    for r in &results[1..] {
        totals.adaptive.add(&r.timings.adaptive);
    }
    totals.draft_n = results.iter().map(|r| r.timings.draft_n).sum();
    totals.draft_n_accepted = results.iter().map(|r| r.timings.draft_n_accepted).sum();
    crate::decision::record_text(owner, &totals, clock, false);
    response["timings"] = api::timings_json(&totals);
    response["timings"]["evaluated_prompt_tokens"] = evaluated.into();
    Reply::Json(200, response)
}

/// Only completed non-streaming requests can bypass the worker.
pub(crate) async fn run_final<E: Engine>(
    st: &Arc<State<E>>,
    prompt: Vec<Token>,
    gp: GenParams,
    digest: Option<crate::prefix_store::Sha256>,
) -> Result<GenResult, GenError> {
    let memo_clock = oxe_core::receipt::RequestClock::start();
    let mut miss = None;
    if let (Some(memo), Some(key)) = (
        &st.memo,
        digest.and_then(|h| crate::memo::key(h, &gp, &prompt)),
    ) {
        let (epoch, hit) = memo.lock().unwrap().lookup(&key, &gp);
        if let Some(result) = hit {
            crate::decision::record_text(st, &result.timings, memo_clock, true);
            return Ok(result);
        }
        miss = Some((memo, epoch, key));
    }
    let work = Arc::new(st.begin_work());
    let result = if gp.json_schema.is_some() {
        crate::http::run_structured_blocking(st.clone(), work, prompt, gp, |_| true).await?
    } else {
        run_blocking(st.clone(), work, prompt, gp, |_| true).await?
    };
    if let Some((memo, epoch, key)) = miss {
        memo.lock().unwrap().insert(epoch, key, &result);
    }
    Ok(result)
}

/// Run the generation on a blocking thread. For streams the first event decides between an
/// HTTP error and a 200 SSE stream, like llama-server (which pre-fetches the first result).
async fn run_blocking<E: Engine, F>(
    st: Arc<State<E>>,
    work: Arc<WorkGuard>,
    prompt: Vec<Token>,
    mut gp: GenParams,
    mut on_partial: F,
) -> Result<GenResult, GenError>
where
    F: FnMut(Partial) -> bool + Send + 'static,
{
    if gp.json_schema.is_some() {
        return crate::http::run_structured_blocking(st, work, prompt, gp, on_partial).await;
    }
    // `timings.queue_ms`: from here until the generation first holds the worker
    let clock = oxe_core::receipt::RequestClock::start();
    st.persist_owner.get_or_init(|| Arc::downgrade(&st));
    let queued = std::time::Instant::now();
    let flag = gp
        .cancel
        .get_or_insert_with(|| Arc::new(AtomicBool::new(false)))
        .clone();
    let mut guard = DropCancel(flag, false);
    // PRELOAD-RACE: a long holder from now until the generation is done with the worker; a preload
    // armed after this request's start (it missed `preempt_idle`) is cancelled here
    if let Some(f) = st.preload.lock().unwrap().take() {
        f.store(true, Ordering::SeqCst);
    }
    let owner = st.clone();
    let r = tokio::task::spawn_blocking(move || {
        let _work = work;
        let mut gp = gp;
        if st.uses_native_batch() {
            return crate::batch::run_batched(&st, prompt, gp, queued, on_partial);
        }
        if st.fair.quantum().is_some() {
            // fair time-slicing between generations (fair.rs)
            let r = crate::fair::run_sliced(&st, &prompt, &mut gp, queued, &mut on_partial);
            if r.as_ref()
                .is_ok_and(|r| r.timings.resume_src != "cold" && r.timings.preload_ms.is_some())
            {
                *st.preload_status.lock().unwrap() = json!({"status": "used"});
            }
            return r;
        }
        let mut w = st.lock_worker();
        if gp.cancelled() {
            return Err(GenError::Cancelled); // the client left while queued for the worker
        }
        gp.queue_ms = crate::generate::ms_since(queued);
        // SIGTERM cancels the running generation (the bounded shutdown write needs the worker)
        let flag = gp.cancel.get_or_insert_with(Default::default).clone();
        crate::service::register_running(&st.running, &st.shutting_down, flag)?;
        let r = {
            let _running = ClearRunning(&st.running);
            let _slot = st.enter_slot(&gp);
            w.generate(&st.tok, &prompt, &gp, &mut on_partial)
        };
        if w.last_resume.0 != "cold" && r.as_ref().is_ok_and(|r| r.timings.preload_ms.is_some()) {
            *st.preload_status.lock().unwrap() = json!({"status": "used"});
        }
        r
    })
    .await
    .unwrap_or_else(|e| {
        Err(GenError::Engine(crate::engine::EngineError(format!(
            "worker panicked: {e}"
        ))))
    });
    guard.1 = true;
    if let Ok(result) = &r {
        crate::decision::record_text(&owner, &result.timings, clock, false);
    }
    r
}

fn sync_files_bg(files: Vec<std::fs::File>) {
    let run = move || {
        for f in files {
            let _ = f.sync_data();
        }
    };
    if let Ok(h) = tokio::runtime::Handle::try_current() {
        h.spawn_blocking(run);
    } else {
        std::thread::spawn(run);
    }
}

/// SX-2 idle speculative re-prefill. After a chat turn that ended in `stop` or `tool_calls`, the
/// next request will be this conversation + the reply + a new user or tool message. All heavy work
/// (Jinja render, BPE tokenization, echo splice, and idle prefill) runs inside `spawn_blocking`
/// AFTER `[DONE]` / HTTP response so the client never waits for it.
fn spawn_idle_reprefill<E: Engine>(
    st: &Arc<State<E>>,
    mut body: Json,
    reply: Json,
    req_no: u64,
    is_tool_call: bool,
) {
    if !st.cfg.idle_reprefill || st.user_delim.is_none() {
        return;
    }
    if body.get("messages").and_then(Json::as_array).is_none() {
        return;
    }
    let req_no = st.fair.post_reply_req(req_no);
    let flag = Arc::new(AtomicBool::new(false));
    *st.idle.lock().unwrap() = Some(flag.clone());
    let work = st.begin_work();
    let st2 = st.clone();
    tokio::task::spawn_blocking(move || {
        let do_work = || {
            if flag.load(Ordering::Relaxed) || st2.reqs.load(Ordering::SeqCst) != req_no {
                return;
            }
            let Some(msgs) = body.get_mut("messages").and_then(Json::as_array_mut) else {
                return;
            };
            let next_msg = if is_tool_call {
                let tc_id = reply
                    .pointer("/tool_calls/0/id")
                    .and_then(Json::as_str)
                    .unwrap_or("call_0");
                json!({"role": "tool", "tool_call_id": tc_id, "content": ""})
            } else {
                json!({"role": "user", "content": ""})
            };
            msgs.push(reply);
            msgs.push(next_msg);
            let Ok(pc) = prepare_chat(&st2, &body) else {
                return;
            };
            if flag.load(Ordering::Relaxed) || st2.reqs.load(Ordering::SeqCst) != req_no {
                return;
            }
            let r = st2.render(&pc, true);
            let (toks, rep) = st2.splice(&r, &pc.inputs);
            let cut_raw = if is_tool_call {
                if pc.inputs.add_generation_prompt {
                    r.msg_starts
                        .len()
                        .checked_sub(2)
                        .map(|i| r.msg_starts[i])
                        .or(r.last_user)
                } else {
                    r.msg_starts.last().copied().or(r.last_user)
                }
            } else {
                r.last_user
            };
            let Some(cut) = cut_raw.map(|c| rep.map_pos(c)) else {
                return;
            };
            let hist = toks[..cut.min(toks.len())].to_vec();
            let Ok(mut gp) = api::gen_params(&body, true) else {
                return;
            };
            gp.first_user = r.first_user.map(|c| rep.map_pos(c)).filter(|&c| c < cut);
            gp.msg_starts = r
                .msg_starts
                .iter()
                .map(|&c| rep.map_pos(c))
                .filter(|&c| c < cut)
                .collect();
            gp.query_start = false;
            gp.cancel = Some(flag.clone());
            let mut w = st2.lock_worker();
            // a newer request started (or is queued): leave the worker to it
            if gp.cancelled() || st2.reqs.load(Ordering::SeqCst) != req_no {
                drop(w);
            } else {
                match w.prefill_idle(&hist, &gp) {
                    Ok(n) if n > 0 => {
                        eprintln!("oxe-server: idle re-prefill: {n} tokens of the history form")
                    }
                    Ok(_) => {}
                    Err(GenError::Cancelled) => {
                        eprintln!("oxe-server: idle re-prefill: preempted by a request")
                    }
                    Err(e) => eprintln!("oxe-server: idle re-prefill failed: {e:?}"),
                }
            }
        };
        do_work();
        drop(work);
        st2.idle_done.fetch_add(1, Ordering::SeqCst);
    });
}

type PersistJob<E> = Box<dyn FnOnce(&State<E>) + Send>;

// Lock acquisition order on the blocking pool is unspecified. Whoever
// acquires the gate runs the oldest submission, including its commit.
fn enqueue<E: Engine>(st: &Arc<State<E>>, job: impl FnOnce(&State<E>) + Send + 'static) {
    let work = st.begin_work();
    st.persist_queue.lock().unwrap().push_back(Box::new(job));
    let st = st.clone();
    tokio::task::spawn_blocking(move || {
        let _work = work;
        let _gate = st.persist_gate.lock().unwrap_or_else(|p| p.into_inner());
        let job = st.persist_queue.lock().unwrap().pop_front().unwrap();
        job(&st);
    });
}

struct FilePhase {
    staged: crate::state_store::Staged,
    written: Option<Result<u64, String>>,
}

pub(crate) struct PendingWrite {
    file: Mutex<Option<FilePhase>>,
    hint: Option<String>,
    cancel: Option<Arc<AtomicBool>>,
}

impl PendingWrite {
    fn register<E: Engine>(
        w: &mut Worker<E>,
        staged: crate::state_store::Staged,
        hint: Option<String>,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Arc<Self> {
        if cancel.is_some() {
            w.writing_head = Some((staged.epoch, staged.n));
        } else {
            w.park_pending = true;
        }
        let job = Arc::new(Self {
            file: Mutex::new(Some(FilePhase {
                staged,
                written: None,
            })),
            hint,
            cancel,
        });
        w.pending_writes.push_back(job.clone());
        job
    }

    fn remove<E: Engine>(self: &Arc<Self>, w: &mut Worker<E>) -> bool {
        let Some(i) = w.pending_writes.iter().position(|j| Arc::ptr_eq(j, self)) else {
            return false;
        };
        w.pending_writes.remove(i);
        if self.cancel.is_some() {
            w.writing_head = None;
        } else {
            w.park_pending = false;
        }
        true
    }

    // Called with the worker locked. A synchronous writer may claim the
    // commit while the background task is writing or waiting for the gate.
    pub(crate) fn finish<E: Engine>(
        self: &Arc<Self>,
        w: &mut Worker<E>,
    ) -> crate::generate::PersistReport {
        if !self.remove(w) {
            return Default::default();
        }
        let Some(file) = self.file.lock().unwrap_or_else(|p| p.into_inner()).take() else {
            return Default::default();
        };
        let written = file.written.unwrap_or_else(|| file.staged.write());
        w.commit_staged(
            file.staged,
            written,
            self.hint.as_deref(),
            self.cancel.as_deref(),
        )
    }
}

pub(crate) fn spawn_park<E: Engine>(
    st: Arc<State<E>>,
    w: &mut Worker<E>,
    staged: crate::state_store::Staged,
    hint: Option<String>,
) {
    let job = PendingWrite::register(w, staged, hint, None);
    enqueue(&st, move |st| {
        flush_staged(st, job);
    });
}

fn flush_staged<E: Engine>(
    st: &State<E>,
    job: Arc<PendingWrite>,
) -> crate::generate::PersistReport {
    struct Reset<'a, E: Engine>(&'a State<E>, Option<&'a Arc<PendingWrite>>);
    impl<E: Engine> Drop for Reset<'_, E> {
        fn drop(&mut self) {
            if let Some(job) = self.1 {
                job.remove(&mut self.0.lock_worker());
            }
        }
    }
    let mut reset = Reset(st, Some(&job));
    // Never acquire the worker under the file lock. The fallback takes
    // these locks in the other order.
    if let Some(file) = job.file.lock().unwrap_or_else(|p| p.into_inner()).as_mut() {
        file.written = Some(file.staged.write());
    }
    let mut w = st.lock_worker();
    let report = job.finish(&mut w);
    reset.1 = None;
    report
}

/// CACHE-PERFECT P2: write the live state to the state store after the reply (off the request
/// path, in the client's idle gap). A newer request preempts it between blocks; what was written
/// stays valid, the next reply writes the rest.
pub(crate) fn spawn_persist<E: Engine>(st: &Arc<State<E>>, session: Option<String>, req_no: u64) {
    if !st.state_cache {
        return;
    }
    // fair slicing: skipped when another generation was queued at this one's end (its switch path
    // writes this state); a sliced one that ended with nobody queued writes although newer requests
    // were counted while it was suspended (they all ended before it). Identity when slicing is off.
    let req_no = st.fair.post_reply_req(req_no);
    let flag = Arc::new(AtomicBool::new(false));
    *st.persist.lock().unwrap() = Some(flag.clone());
    enqueue(st, move |st2| {
        let t0 = std::time::Instant::now();
        // v0.1.3 (item 6): phase 1 copies the head snapshot and the new blocks under the lock ...
        let staged = {
            let mut w = st2.lock_worker();
            if flag.load(Ordering::Relaxed) || st2.reqs.load(Ordering::SeqCst) != req_no {
                None
            } else {
                let s = w.stage_persist(session.as_deref());
                if s.is_none() {
                    // nothing to stage (or more than the stage holds): the on-lock writer, as before
                    let n = w.persist_states(session.as_deref(), Some(&flag));
                    if n > 0 {
                        eprintln!(
                            "oxe-server: state cache: {n} files written in {:.0} ms",
                            t0.elapsed().as_secs_f64() * 1e3
                        );
                    }
                }
                s.map(|s| PendingWrite::register(&mut w, s, session, Some(flag)))
            }
        };
        if let Some(s) = staged {
            // ... phase 2 writes them without it (a request that arrives now runs at once; the
            // write completes behind it), phase 3 commits the manifest under the lock again
            let r = flush_staged(st2, s);
            if r.head.is_some() {
                eprintln!("oxe-server: state cache: {} files written in {:.0} ms (head off the worker lock)", r.files(), t0.elapsed().as_secs_f64() * 1e3);
            }
        }
        st2.persist_done.fetch_add(1, Ordering::SeqCst);
    });
}

/// S8 (REVIEW-v0.1.1): send one SSE frame from the generation thread; false = stop generating.
/// A client that keeps its socket open but stops reading fills the channel; `blocking_send`
/// then held the worker (and every later request) for ever. Now, after `stall` without room
/// for the next frame, the stream is given up: the generation is cancelled like a disconnect.
pub(crate) fn send_frame(
    tx: &mpsc::Sender<String>,
    frame: String,
    stall: std::time::Duration,
) -> bool {
    use tokio::sync::mpsc::error::TrySendError;
    let frame = match tx.try_send(frame) {
        Ok(()) => return true,
        Err(TrySendError::Closed(_)) => return false,
        Err(TrySendError::Full(frame)) => frame,
    };
    if stall.is_zero() {
        return false;
    }
    // Generation threads need no Tokio runtime. Register with the channel's
    // waiter queue and preserve the original deadline across spurious wakes.
    struct WakeThread(std::thread::Thread);
    impl std::task::Wake for WakeThread {
        fn wake(self: Arc<Self>) {
            self.0.unpark()
        }
    }
    let start = std::time::Instant::now();
    let waker = std::task::Waker::from(Arc::new(WakeThread(std::thread::current())));
    let mut ctx = std::task::Context::from_waker(&waker);
    let mut send = std::pin::pin!(tx.send(frame));
    loop {
        if let std::task::Poll::Ready(r) = std::future::Future::poll(send.as_mut(), &mut ctx) {
            return r.is_ok();
        }
        let remaining = stall.saturating_sub(start.elapsed());
        if remaining.is_zero() {
            return false;
        }
        std::thread::park_timeout(remaining);
    }
}

/// The async side of [`send_frame`] (final frames after the worker is free): false when the
/// client is gone or has taken nothing for `stall`.
async fn send_final(tx: &mpsc::Sender<String>, frame: String, stall: std::time::Duration) -> bool {
    matches!(
        tokio::time::timeout(stall, tx.send(frame)).await,
        Ok(Ok(()))
    )
}

/// v0.2.0 EG5: a request hint as `/state-cache/clear {"scope": "hint"}` accepts it: 1-128 characters
/// of `[A-Za-z0-9._-]` (a client's `parent.s1` style child id fits; nothing else is a hint).
pub fn valid_hint(h: &str) -> bool {
    (1..=128).contains(&h.len())
        && h.bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-'))
}

/// Purge stored session `sid` from every tier (Codex P2/P3 review 1): its manifest and the blocks no
/// other session names, the live and parked RAM state that is its own, the legacy stores' entries.
/// Returns (freed bytes, RAM states, legacy entries, its hint hash); the echo records are the
/// caller's. 400 "unknown session" for an id with no manifest.
#[expect(clippy::type_complexity)]
fn purge_session<E: Engine>(
    w: &mut crate::generate::Worker<E>,
    sid: &str,
) -> Result<(u64, usize, usize, Option<String>), (u16, String)> {
    let s = w.states.as_mut().unwrap();
    let m = s
        .session_match(sid)
        .ok_or((400, "unknown session".to_string()))?;
    let freed = s.clear("session", Some(sid)).map_err(|e| (400, e))?;
    let owns = |t: &[u32]| m.owns(t);
    let mut ram = 0;
    let pre = w.preloaded.as_ref().is_some_and(|p| p.plan.sid == sid);
    if pre || (!w.cache.tokens.is_empty() && owns(&w.cache.tokens)) {
        w.cache.reset(&mut w.engine);
        w.live_blocks.clear();
        w.preloaded = None;
        ram += 1;
    }
    ram += w.cache.drop_parked_where(&owns);
    let mut legacy = 0;
    for ps in [w.store.as_mut(), w.sessions.as_mut()]
        .into_iter()
        .flatten()
    {
        legacy += ps.remove_where(&owns);
    }
    if let Some((p, se)) = w.legacy_off.as_mut() {
        for ps in [p.as_mut(), se.as_mut()].into_iter().flatten() {
            legacy += ps.remove_where(&owns);
        }
    }
    Ok((freed, ram, legacy, m.hint))
}

/// `usage.completion_tokens_details.reasoning_tokens`: the generated tokens up to and including the
/// think end (`</think>`) when the generation prompt opened a think block; else the span of a
/// `<think>` .. `</think>` block the model wrote itself; a think block cut by the limit counts to the
/// end. 0 for a template without single-token think markers.
pub fn reasoning_tokens(tok: &Tokenizer, tokens: &[Token], generation_prompt: &str) -> usize {
    reasoning_tokens_with_markers(tok, tokens, generation_prompt, ["<think>", "</think>"])
}

fn reasoning_tokens_with_markers(
    tok: &Tokenizer,
    tokens: &[Token],
    generation_prompt: &str,
    [open, close]: [&str; 2],
) -> usize {
    let Some(end) = tok.token_id(close) else {
        return 0;
    };
    let opened = generation_prompt
        .rfind(open)
        .is_some_and(|i| !generation_prompt[i..].contains(close));
    let start = if opened {
        Some(0)
    } else {
        tok.token_id(open)
            .and_then(|b| tokens.iter().position(|&t| t == b))
    };
    let Some(start) = start else { return 0 };
    match tokens[start..].iter().position(|&t| t == end) {
        Some(e) => e + 1,
        None => tokens.len() - start,
    }
}

/// Move the pending per-token log-probabilities onto a streamed chunk (nothing when none are
/// pending; logprobs not requested = never any).
fn attach_logprobs(chunk: &mut Json, pend: &mut Vec<crate::generate::TokenProbs>) {
    if pend.is_empty() {
        return;
    }
    if let Some(c) = chunk
        .pointer_mut("/choices/0")
        .and_then(Json::as_object_mut)
    {
        c.insert(
            "logprobs".into(),
            json!({"content": api::probs_json(pend, false)}),
        );
        pend.clear();
    }
}

/// Percent-decoding of one URL path segment (`%2F` etc.; invalid escapes are kept as they are).
fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let hex = |c: u8| (c as char).to_digit(16);
        if b[i] == b'%' && i + 2 < b.len() {
            if let (Some(h), Some(l)) = (hex(b[i + 1]), hex(b[i + 2])) {
                out.push((h * 16 + l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// `/props.speculative` from the engine's load-time decision.
pub fn speculative_json(max_depth: usize, fallback: Option<String>) -> Json {
    let lookup = std::env::var("OXE_LOOKUP_LANES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .is_some_and(|l| l > 1);
    let (active, depth) = match max_depth {
        d @ 1..=8 => ("draft-mtp", d),
        _ if lookup => ("lookup", 0),
        _ => ("none", 0),
    };
    let requested = if fallback.is_some() {
        "draft-mtp"
    } else {
        active
    };
    json!({"active": active, "depth": depth, "requested": requested, "fallback": fallback})
}

/// The default output limit (see [`State::default_max_tokens`]): `OXE_DEFAULT_MAX_TOKENS` (0 = none),
/// else min(16384, n_ctx / 4) (at least 1). -1 = no default.
pub fn default_max_tokens_from_env(n_ctx: usize) -> i64 {
    default_max_tokens_for(
        std::env::var("OXE_DEFAULT_MAX_TOKENS").ok().as_deref(),
        n_ctx,
    )
}

/// [`default_max_tokens_from_env`] for a given setting.
pub fn default_max_tokens_for(setting: Option<&str>, n_ctx: usize) -> i64 {
    match setting.and_then(|v| v.trim().parse::<i64>().ok()) {
        Some(0) => -1,
        Some(n) if n > 0 => n,
        _ => (n_ctx as i64 / 4).clamp(1, 16384),
    }
}

/// LONG-APPEND default SSE keepalive interval (seconds).
pub const SSE_KEEPALIVE_SECS: f64 = 15.0;

/// `OXE_SSE_KEEPALIVE_SECS` (0 = off; unset or unparsable: [`SSE_KEEPALIVE_SECS`]).
pub fn sse_keepalive_from_env() -> std::time::Duration {
    let s = std::env::var("OXE_SSE_KEEPALIVE_SECS")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(SSE_KEEPALIVE_SECS);
    std::time::Duration::from_secs_f64(s)
}

/// LONG-APPEND (v0.1.3 #7): the SSE comment the keepalive sends ("queued" before the worker takes
/// the request, then the prefill position). v0.2.0 F10: the queued line has the one format the lab
/// controller's queue uses too, `: queued [pos=<n>] wait_s=<s>` (key=value fields, whole seconds
/// since the request arrived, rounded down; `pos` only where a component keeps an ordered queue: the
/// engine's worker is a lock, not a queue, so it sends no `pos`). See SERVER.md "Long prefills".
pub fn keepalive_comment(pr: &Progress, elapsed: std::time::Duration) -> String {
    let (done, total) = (
        pr.done.load(Ordering::Relaxed),
        pr.total.load(Ordering::Relaxed),
    );
    // fair slicing: a suspended generation waits for its turn again
    if total == 0 || pr.suspended.load(Ordering::Relaxed) {
        format!(": queued wait_s={}\n\n", elapsed.as_secs())
    } else {
        format!(": prefill {done}/{total} {:.0}s\n\n", elapsed.as_secs_f64())
    }
}

/// LONG-APPEND (v0.1.3 #7): a streamed request sends nothing while it waits for the worker or
/// prefills, which at depth can take many minutes (28.5K tokens at ~83K: > 600 s). Every `every`
/// this sends one SSE comment line (`: prefill <done>/<total> <s>s`): SSE parsers ignore comments
/// (WHATWG EventSource, eventsource-parser, Effect's Sse parser in agent clients, the OpenAI SDKs), so
/// clients see no change, but byte-level idle-read timeouts (sockets, proxies, the lab controller)
/// are reset and the controller can show progress. Event-level timeouts are NOT reset (the
/// client's SSE chunk timeout, e.g. 900 s by default, counts only `data:` events): those clients
/// need a generous setting (the lab's client overlay sets 3600 s). Stops at the first decoded token (`decoding`), when the response
/// ends (a weak sender: it never keeps the stream open) or when the client is gone; never blocks
/// the generation (a full channel just skips a tick).
pub(crate) fn spawn_keepalive(
    tx: &mpsc::Sender<String>,
    pr: Arc<Progress>,
    every: std::time::Duration,
) {
    if every.is_zero() {
        return;
    }
    let weak = tx.downgrade();
    let t0 = std::time::Instant::now();
    tokio::spawn(async move {
        let mut tick = tokio::time::interval_at(tokio::time::Instant::now() + every, every);
        loop {
            tick.tick().await;
            if pr.decoding.load(Ordering::Relaxed) && !pr.fair.load(Ordering::Relaxed) {
                return;
            }
            let Some(tx) = weak.upgrade() else { return };
            // fair slicing: a generation can be suspended after its first token; the comments then
            // go on while it waits for its turn (`: queued`), and only then
            if pr.decoding.load(Ordering::Relaxed) && !pr.suspended.load(Ordering::Relaxed) {
                if tx.is_closed() {
                    return;
                }
                continue;
            }
            if let Err(mpsc::error::TrySendError::Closed(_)) =
                tx.try_send(keepalive_comment(&pr, t0.elapsed()))
            {
                return;
            }
        }
    });
}

/// Guard that stops [`cancel_on_close`]'s event-driven watcher as soon as the stream task ends,
/// ensuring its cloned `Sender` is dropped immediately so the client observes EOF.
pub(crate) struct CancelGuard(Arc<tokio::sync::Notify>);

impl Drop for CancelGuard {
    fn drop(&mut self) {
        self.0.notify_one();
    }
}

/// Streams: cancel immediately (event-driven via `tx.closed()`, zero 100 ms polling!) when the
/// client's end of the SSE channel is dropped, including while the prompt is still prefilling.
pub(crate) fn cancel_on_close(gp: &mut GenParams, tx: &mpsc::Sender<String>) -> CancelGuard {
    let flag = Arc::new(AtomicBool::new(false));
    gp.cancel = Some(flag.clone());
    let done = Arc::new(tokio::sync::Notify::new());
    let done_bg = done.clone();
    let tx_bg = tx.clone();
    tokio::spawn(async move {
        tokio::select! {
            biased;
            _ = done_bg.notified() => {}
            _ = tx_bg.closed() => {
                flag.store(true, Ordering::Relaxed);
            }
        }
    });
    CancelGuard(done)
}

/// Structured-output fields that this server does not implement: refuse them instead of
/// silently ignoring them (ENGINE-AUDIT F7).
fn unsupported_constraint(b: &Json) -> Option<String> {
    for k in ["response_format", "grammar", "json_schema"] {
        match b.get(k) {
            None | Some(Json::Null) => {}
            Some(Json::Object(o)) if k == "response_format" && o.get("type").and_then(Json::as_str) == Some("text") => {}
            Some(_) => return Some(format!("\"{k}\" (constrained/structured output) is not supported by oxe-server; remove it or use tools")),
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
async fn completion<E: Engine>(
    st: Arc<State<E>>,
    b: Json,
    session: Option<String>,
    ephemeral: bool,
    snapshot_keep: bool,
    tenant: Tenant,
    header_mode: Option<&str>,
    digest: Option<crate::prefix_store::Sha256>,
) -> Reply {
    if let Some(m) = unsupported_constraint(&b) {
        return bad(m);
    }
    let mut gp = match api::gen_params(&b, false) {
        Ok(g) => g,
        Err(e) => return bad(e),
    };
    gp.cache_prompt &= st.prompt_cache;
    if !api::has_length_field(&b) {
        gp.n_predict = st.default_max_tokens;
    }
    let ephemeral = ephemeral || gp.verify || gp.token_heal;
    let (fast_mode, model) = st.resolve_request_mode(&b, header_mode);
    gp.fast_mode = fast_mode;
    gp.ephemeral = ephemeral;
    gp.session = session.clone();
    gp.sam_scope = tenant.scope(&st, session.as_deref(), ephemeral);
    if let Some(scope) = &mut gp.sam_scope {
        scope.key.mode = fast_mode.as_str();
    }
    let prompt_json = b
        .get("prompt")
        .cloned()
        .unwrap_or(Json::String(String::new()));
    let t_tok = std::time::Instant::now();
    let prompt = match st.tokenize_prompt(&prompt_json, true) {
        Ok(p) => p,
        Err(e) => return bad(e),
    };
    gp.tokenize_ms = crate::generate::ms_since(t_tok);
    if let Err(e) = st.check_tokens(&prompt) {
        return bad(e);
    }
    if let Err(e) = gp.check_exactness(prompt.len()) {
        return bad(e);
    }
    if prompt.len() >= st.n_ctx {
        return Reply::Json(400, api::exceed_context_json(prompt.len(), st.n_ctx));
    }
    // validated: only now does this request preempt the background jobs and take a number
    let req_no = st.preempt_idle();
    gp.req_no = Some(req_no);
    // H4 on a raw prompt: there are no messages, so the point is the prompt end
    gp.snap_keep = snapshot_keep;
    gp.snap_at = snapshot_keep.then_some(prompt.len());
    let prompt_text = match &prompt_json {
        Json::String(s) => s.clone(),
        _ => st.tok.decode(&prompt, true),
    };
    let stream = b.get("stream").and_then(Json::as_bool).unwrap_or(false);
    let post = b
        .get("post_sampling_probs")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let return_tokens = b
        .get("return_tokens")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    if !stream {
        return match run_final(&st, prompt, gp.clone(), digest).await {
            Ok(r) => {
                // CACHE-PERFECT P2 after the reply, as chat (the write runs off the request path)
                if !ephemeral && r.timings.resume_src != "memo" {
                    spawn_persist(&st, session.clone(), req_no);
                }
                Reply::Json(
                    200,
                    api::completion_final(
                        &model,
                        &prompt_text,
                        &r,
                        false,
                        &gp,
                        return_tokens,
                        post,
                    ),
                )
            }
            Err(e) => gen_error_reply(e),
        };
    }
    let (tx, rx) = mpsc::channel::<String>(256);
    let cancel_guard = cancel_on_close(&mut gp, &tx);
    let pr = Arc::new(Progress::default());
    gp.progress = Some(pr.clone());
    spawn_keepalive(&tx, pr.clone(), st.sse_keepalive);
    let n_prompt = prompt.len();
    let tx2 = tx.clone();
    let st2 = st.clone();
    let st3 = st.clone();
    let session3 = session.clone();
    let stall = st.stream_stall;
    let partial_stall = st.partial_stall();
    let work = Arc::new(st.begin_work());
    tokio::spawn(async move {
        let _cancel_guard = cancel_guard;
        let sent = Arc::new(std::sync::atomic::AtomicUsize::new(0)); // probability rows streamed
        let sent2 = sent.clone();
        let res = run_blocking(st2, work.clone(), prompt, gp.clone(), move |p: Partial| {
            pr.decoding.store(true, Ordering::Relaxed);
            sent2.fetch_add(p.probs.len(), Ordering::Relaxed);
            let j = api::completion_partial(&p.text, p.n_decoded, n_prompt, &p.probs, post);
            send_frame(&tx2, api::sse(&j), partial_stall)
        })
        .await;
        let frame = match res {
            Ok(r) => {
                if !ephemeral {
                    spawn_persist(&st3, session3, req_no);
                }
                let mut fin =
                    api::completion_final(&model, &prompt_text, &r, true, &gp, return_tokens, post);
                // rows of the tokens after the last partial (a held-back UTF-8 tail, a stop word)
                let n = sent.load(Ordering::Relaxed).min(r.probs.len());
                if n < r.probs.len() {
                    fin["completion_probabilities"] = api::probs_json(&r.probs[n..], post);
                }
                api::sse(&fin)
            }
            Err(GenError::Cancelled) => return,
            Err(e) => api::sse(&gen_error_json(e)),
        };
        let _ = send_final(&tx, frame, stall).await;
    });
    Reply::Stream(rx)
}

/// The one prompt of a legacy request: a string, an array of one string, an array of token ids, or
/// an array of one token-id array. Several prompts are refused (`unsupported_value`), a malformed
/// one is `invalid_value`; both name `prompt`.
fn legacy_prompt(b: &Json) -> Result<Json, Reply> {
    let refuse =
        |code: &str, m: &str| Reply::Json(400, api::error_json_with(400, m, code, Some("prompt")));
    const SEVERAL: &str = "One prompt per request: send a string, or an array with one prompt.";
    match b.get("prompt") {
        Some(p @ Json::String(_)) => Ok(p.clone()),
        Some(Json::Array(a)) if a.is_empty() => Err(refuse("invalid_value", "\"prompt\" is empty")),
        Some(p @ Json::Array(a)) if a.iter().all(Json::is_number) => Ok(p.clone()),
        Some(Json::Array(a)) if a.iter().all(Json::is_string) || a.iter().all(Json::is_array) => {
            match a.len() {
                1 => Ok(a[0].clone()),
                _ => Err(refuse("unsupported_value", SEVERAL)),
            }
        }
        _ => Err(refuse(
            "invalid_value",
            "\"prompt\" must be a string, an array of one string, or an array of token ids",
        )),
    }
}

/// Running state of one legacy stream: the echo text not yet sent, the character offset of the next
/// logprobs row, the rows and the text bytes already sent.
struct LegacyTally {
    echo: Option<String>,
    offset: usize,
    rows: usize,
    sent: usize,
}

/// OpenAI legacy `POST /v1/completions` (`text_completion`). The same generation as `completion`
/// (tokenisation, default output limit, session and hint handling, state write after the reply,
/// cancel on close, keepalive); only the body and the reply differ. One prompt; `suffix` (insert
/// mode) is refused; `logprobs` is 0..=5; `echo` prefixes the prompt text to the reply.
#[allow(clippy::too_many_arguments)]
async fn v1_completion<E: Engine>(
    st: Arc<State<E>>,
    b: Json,
    session: Option<String>,
    ephemeral: bool,
    snapshot_keep: bool,
    tenant: Tenant,
    header_mode: Option<&str>,
    digest: Option<crate::prefix_store::Sha256>,
) -> Reply {
    let n = match api::check_n(&b) {
        Ok(n) => n,
        Err(j) => return Reply::Json(400, j),
    };
    let mut b = b;
    let schema = if b.pointer("/response_format/type").and_then(Json::as_str) == Some("json_schema")
    {
        match crate::json_ff::parse_response_format(&b["response_format"].take()) {
            Ok(s) => s.map(Arc::new),
            Err(e) => return bad(e),
        }
    } else {
        None
    };
    if let Some(m) = unsupported_constraint(&b) {
        return bad(m);
    }
    let prompt_json = match legacy_prompt(&b) {
        Ok(p) => p,
        Err(r) => return r,
    };
    match b.get("suffix") {
        None | Some(Json::Null) => {}
        Some(Json::String(s)) if s.is_empty() => {}
        Some(_) => {
            return Reply::Json(
                400,
                api::error_json_with(
                    400,
                    "\"suffix\" (insert mode) is not supported by this model server.",
                    "unsupported_value",
                    Some("suffix"),
                ),
            )
        }
    }
    // absent / null: no logprobs object. An explicit 0 is valid: the chosen token's logprob with an
    // empty top list (the sampler then reports one candidate, which the reply leaves out)
    let top_n: Option<usize> = match b.get("logprobs") {
        None | Some(Json::Null) => None,
        Some(v) => match v.as_u64() {
            Some(n) if n <= 5 => Some(n as usize),
            _ => {
                return Reply::Json(
                    400,
                    api::error_json_with(
                        400,
                        "\"logprobs\" must be an integer from 0 to 5",
                        "invalid_value",
                        Some("logprobs"),
                    ),
                )
            }
        },
    };
    let echo = match b.get("echo") {
        None | Some(Json::Null) | Some(Json::Bool(false)) => None,
        Some(Json::Bool(true)) => match &prompt_json {
            Json::String(s) => Some(s.clone()),
            _ => Some(String::new()),
        },
        Some(_) => {
            return Reply::Json(
                400,
                api::error_json_with(
                    400,
                    "\"echo\" must be a boolean",
                    "invalid_value",
                    Some("echo"),
                ),
            )
        }
    };
    // the native parameters, with the legacy `logprobs` count as `n_probs`
    let mut gb = b.clone();
    if let Some(o) = gb.as_object_mut() {
        o.remove("logprobs");
        o.insert("n_probs".into(), Json::from(top_n.map_or(0, |n| n.max(1))));
    }
    let mut gp = match api::gen_params(&gb, false) {
        Ok(g) => g,
        Err(e) => return bad(e),
    };
    if schema.is_some() && gp.thinking_budget.is_some() {
        return bad("thinking_budget is not supported with json_schema response_format");
    }
    gp.json_schema = schema;
    if let Some(ff) = b["json_ff"].as_bool() {
        gp.json_ff = ff;
    }
    gp.cache_prompt &= st.prompt_cache;
    if !api::has_length_field(&b) {
        gp.n_predict = st.default_max_tokens;
    }
    let ephemeral = ephemeral || gp.verify || gp.token_heal;
    let (fast_mode, model) = st.resolve_request_mode(&b, header_mode);
    gp.fast_mode = fast_mode;
    gp.ephemeral = ephemeral;
    gp.session = session.clone();
    gp.sam_scope = tenant.scope(&st, session.as_deref(), ephemeral);
    if let Some(scope) = &mut gp.sam_scope {
        scope.key.mode = fast_mode.as_str();
    }
    let t_tok = std::time::Instant::now();
    let prompt = match st.tokenize_prompt(&prompt_json, true) {
        Ok(p) => p,
        Err(e) => {
            return Reply::Json(
                400,
                api::error_json_with(400, &e, "invalid_value", Some("prompt")),
            )
        }
    };
    gp.tokenize_ms = crate::generate::ms_since(t_tok);
    if let Err(e) = st.check_tokens(&prompt) {
        return Reply::Json(
            400,
            api::error_json_with(400, &e, "invalid_value", Some("prompt")),
        );
    }
    if let Err(e) = gp.check_exactness(prompt.len()) {
        return bad(e);
    }
    if prompt.len() >= st.n_ctx {
        return Reply::Json(400, api::exceed_context_json(prompt.len(), st.n_ctx));
    }
    // validated: only now does this request preempt the background jobs and take a number
    let req_no = st.preempt_idle();
    gp.req_no = Some(req_no);
    gp.snap_keep = snapshot_keep;
    gp.snap_at = snapshot_keep.then_some(prompt.len());
    let stream = b.get("stream").and_then(Json::as_bool).unwrap_or(false);
    let include_usage = b
        .pointer("/stream_options/include_usage")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let meta = Arc::new(ChatMeta {
        id: format!("cmpl-{}", &api::random_hex()[..24]),
        model,
        created: api::now_secs(),
        fingerprint: st.cfg.fingerprint.clone(),
    });
    let echo_chars = echo.as_deref().map_or(0, |e| e.chars().count());
    if n > 1 {
        return run_choices(&st, prompt, gp, n, |r| {
            let mut offset = echo_chars;
            let logprobs = top_n
                .filter(|_| !r.probs.is_empty())
                .map(|n| api::legacy_logprobs(&r.probs, n, &mut offset));
            let text = format!("{}{}", echo.as_deref().unwrap_or_default(), r.text);
            Ok(api::text_completion(&meta, &text, r, logprobs))
        })
        .await;
    }
    if !stream {
        let r = match run_final(&st, prompt, gp, digest).await {
            Ok(r) => r,
            Err(e) => return gen_error_reply(e),
        };
        // CACHE-PERFECT P2 after the reply, as the native route (the write runs off the request path)
        if !ephemeral && r.timings.resume_src != "memo" {
            spawn_persist(&st, session.clone(), req_no);
        }
        let mut offset = echo_chars;
        let logprobs = top_n
            .filter(|_| !r.probs.is_empty())
            .map(|n| api::legacy_logprobs(&r.probs, n, &mut offset));
        let text = format!("{}{}", echo.unwrap_or_default(), r.text);
        return Reply::Json(200, api::text_completion(&meta, &text, &r, logprobs));
    }
    let (tx, rx) = mpsc::channel::<String>(256);
    let cancel_guard = cancel_on_close(&mut gp, &tx);
    let pr = Arc::new(Progress::default());
    gp.progress = Some(pr.clone());
    spawn_keepalive(&tx, pr.clone(), st.sse_keepalive);
    let tally = Arc::new(Mutex::new(LegacyTally {
        echo,
        offset: echo_chars,
        rows: 0,
        sent: 0,
    }));
    let tally2 = tally.clone();
    let meta2 = meta.clone();
    let tx2 = tx.clone();
    let st2 = st.clone();
    let st3 = st.clone();
    let session3 = session.clone();
    let stall = st.stream_stall;
    let partial_stall = st.partial_stall();
    let work = Arc::new(st.begin_work());
    tokio::spawn(async move {
        let _cancel_guard = cancel_guard;
        let tally3 = tally2.clone();
        let res = run_blocking(st2, work.clone(), prompt, gp, move |p: Partial| {
            pr.decoding.store(true, Ordering::Relaxed);
            let mut t = tally2.lock().unwrap_or_else(|q| q.into_inner());
            t.sent += p.text.len();
            let mut text = p.text;
            if let Some(e) = t.echo.take() {
                text = format!("{e}{text}");
            }
            let logprobs = top_n
                .filter(|_| !p.probs.is_empty())
                .map(|n| api::legacy_logprobs(&p.probs, n, &mut t.offset));
            t.rows += p.probs.len();
            drop(t);
            send_frame(
                &tx2,
                api::sse(&api::text_chunk(&meta2, &text, None, logprobs)),
                partial_stall,
            )
        })
        .await;
        let r = match res {
            Ok(r) => r,
            Err(GenError::Cancelled) => return,
            Err(e) => {
                let _ = send_final(&tx, api::sse(&gen_error_json(e)), stall).await;
                return;
            }
        };
        if !ephemeral {
            spawn_persist(&st3, session3, req_no);
        }
        // what the partials did not carry: the tail text, the rows after the last partial (a held-back
        // UTF-8 tail, a stop word) and the echo text when no partial went out
        let frames = {
            let mut t = tally3.lock().unwrap_or_else(|q| q.into_inner());
            let head = t.echo.take().unwrap_or_default();
            let tail_text = r.text.get(t.sent..).unwrap_or("");
            let n = t.rows.min(r.probs.len());
            let logprobs = top_n
                .filter(|_| n < r.probs.len())
                .map(|k| api::legacy_logprobs(&r.probs[n..], k, &mut t.offset));
            let fin = api::text_chunk(
                &meta,
                &format!("{head}{tail_text}"),
                Some(api::finish_reason(r.stop, false)),
                logprobs,
            );
            let mut frames = vec![fin];
            if include_usage {
                frames.push(api::text_usage_chunk(&meta, &r));
            }
            if let Some(last) = frames.last_mut().and_then(Json::as_object_mut) {
                last.insert("timings".into(), api::timings_json(&r.timings));
            }
            frames
        };
        for f in frames {
            if !send_final(&tx, api::sse(&f), stall).await {
                return;
            }
        }
        let _ = send_final(&tx, "data: [DONE]\n\n".to_string(), stall).await;
    });
    Reply::Stream(rx)
}

#[derive(Clone, Copy, PartialEq)]
enum ChatWire {
    OpenAi,
    Messages,
    Count,
}

#[allow(clippy::too_many_arguments)]
async fn chat_completion<E: Engine>(
    st: Arc<State<E>>,
    mut b: Json,
    session: Option<String>,
    turn_kind: Option<String>,
    ephemeral: bool,
    snapshot_keep: bool,
    tenant: Tenant,
    header_mode: Option<&str>,
    digest: Option<crate::prefix_store::Sha256>,
    wire: ChatWire,
) -> Reply {
    let n = match api::check_n(&b) {
        Ok(n) => n,
        Err(j) => return Reply::Json(400, j),
    };
    if let Some(m) = unsupported_constraint(&b) {
        return bad(m);
    }
    let mut gp = match api::gen_params(&b, true) {
        Ok(g) => g,
        Err(e) => return bad(e),
    };
    gp.cache_prompt &= st.prompt_cache;
    if !api::has_length_field(&b) {
        gp.n_predict = st.default_max_tokens;
    }
    let ephemeral = ephemeral || gp.verify;
    let (fast_mode, model) = st.resolve_request_mode(&b, header_mode);
    gp.fast_mode = fast_mode;
    // v0.2.0 H6 (`max_tokens: 0`): prefill only. The prompt is the conversation itself, without the
    // assistant opener a generating request renders, so the next request (this conversation + one
    // more message) continues it exactly (its cache_n = this prompt_tokens). An explicit
    // `add_generation_prompt` from the client is kept.
    let prefill_only = gp.n_predict == 0;
    if prefill_only {
        if let Some(o) = b.as_object_mut() {
            o.entry("add_generation_prompt")
                .or_insert(Json::Bool(false));
        }
    }
    let t_render = std::time::Instant::now();
    // A streamed response may expose the call in several deltas or only
    // on the parser's final flush. Count the first visible call once.
    let timing = gp.request_timing.clone();
    let note_call = move || {
        if let Some(request) = &timing {
            request.note_tool_call();
        }
    };
    let pc = match prepare_chat(&st, &b) {
        Ok(p) => p,
        Err(r) => return r,
    };
    gp.render_ms = crate::generate::ms_since(t_render);
    gp.special = false;
    if !pc.applied.format.mistral_tools() || !pc.inputs.tools.is_empty() {
        gp.preserved_tokens.extend(
            pc.applied
                .format
                .preserved_tokens()
                .iter()
                .filter_map(|s| st.tok.token_id(s)),
        );
    }
    let markers = pc.applied.format.thinking_markers();
    if pc.applied.thinking_start.is_some() {
        gp.preserved_tokens
            .extend(markers.into_iter().filter_map(|s| st.tok.token_id(s)));
    }
    let t_tok = std::time::Instant::now();
    // Ephemeral requests must never read or populate the shared tokenization prefix cache.
    let future = st.future_turn.is_some()
        && !ephemeral
        && gp.cache_prompt
        && fast_mode == FastMode::Strict
        && wire != ChatWire::Count;
    let mut rendered = st.render_for(
        &pc,
        !ephemeral,
        future.then_some((tenant, session.as_deref())),
    );
    if let Some(ft) = &st.future_turn {
        // A non-strict, ephemeral or unmarked next request also burns the entry.
        ft.interrupt(true);
    }
    // ECHO: earlier assistant turns as their exact generated ids (cache keeps every token); an
    // ephemeral request never looks at this machine's echo records (its prompt is the plain render)
    let (prompt, echo) = if ephemeral {
        (rendered.tokens.clone(), Default::default())
    } else {
        st.splice(&rendered, &pc.inputs)
    };
    if wire == ChatWire::Count {
        return Reply::Json(200, json!({"input_tokens":prompt.len()}));
    }
    let messages = wire == ChatWire::Messages;
    gp.tokenize_ms = crate::generate::ms_since(t_tok);
    gp.ephemeral = ephemeral;
    gp.sam_scope = tenant.scope(&st, session.as_deref(), ephemeral);
    if let Some(scope) = &mut gp.sam_scope {
        scope.key.mode = fast_mode.as_str();
    }
    if gp.cache_prompt && !fast_mode.is_fast() {
        if let Some(scope) = &mut gp.sam_scope {
            scope.match_prior(&prompt);
        }
    }
    let echo_json = (echo.blocks > 0).then(|| echo.to_json());
    // HISTORY-REWRITE: the history turns fed as rendered, kept after the request (EchoStore::adopt)
    let adopt = (!echo.unspliced.is_empty()).then(|| {
        (
            echo.unspliced.clone(),
            pc.inputs.messages.clone(),
            pc.inputs.reasoning_sent.clone(),
        )
    });
    gp.echo = echo_json.clone();
    if let Err(e) = st.check_tokens(&prompt) {
        return bad(e);
    }
    if let Err(e) = gp.check_exactness(prompt.len()) {
        return bad(e);
    }
    if prompt.len() >= st.n_ctx {
        return Reply::Json(400, api::exceed_context_json(prompt.len(), st.n_ctx));
    }
    if let Some(scope) = gp
        .sam_scope
        .as_ref()
        .filter(|_| std::env::var("OXE_REPOSAM").is_ok_and(|s| s.trim().eq_ignore_ascii_case("on")))
    {
        repo_spans(&pc.inputs.messages, |text| {
            if !text.is_empty() {
                scope
                    .store
                    .observe_repo(&scope.key, &st.tok.encode(text, false, false));
            }
        });
    }
    gp.first_user = rendered.first_user.map(|c| echo.map_pos(c));
    gp.msg_starts = rendered
        .msg_starts
        .iter()
        .map(|&c| echo.map_pos(c))
        .collect();
    gp.tool_starts = rendered
        .tool_starts
        .iter()
        .map(|&c| echo.map_pos(c))
        .collect();
    gp.user_starts = rendered
        .user_starts
        .iter()
        .map(|&c| echo.map_pos(c))
        .collect();
    gp.pre_think = st.pre_think(&prompt, &pc.applied.generation_prompt);
    if gp.thinking_budget.is_some() {
        if gp.n_predict == 1 {
            return bad(
                "thinking_budget needs at least two output tokens (closing marker and answer)",
            );
        }
        let [open, close] = markers;
        let Some((start, end)) = st.tok.token_id(open).zip(st.tok.token_id(close)) else {
            return bad(format!(
                "thinking_budget requires single-token {open} and {close} markers"
            ));
        };
        if !st.tmpl.as_ref().is_some_and(|t| t.supports_thinking) {
            return bad("thinking_budget requires a thinking-capable chat template");
        }
        if gp.n_predict != 0 && st.n_ctx - prompt.len() < 2 {
            return bad(
                "thinking_budget needs room for a closing marker and answer in the context",
            );
        }
        let opened = pc
            .applied
            .generation_prompt
            .rfind(open)
            .is_some_and(|i| !pc.applied.generation_prompt[i..].contains(close));
        gp.thinking_markers = pc
            .inputs
            .enable_thinking
            .then_some(crate::thinking_budget::Markers { start, end, opened });
    }

    // v0.2.0 H5: a free label for the ledger only (any value; kept to a safe charset there)
    gp.turn_kind = turn_kind
        .map(|k| ledger_label(&k))
        .filter(|k| !k.is_empty());
    gp.future_prefix = rendered
        .future
        .take()
        .filter(|f| prompt.starts_with(&f.tokens));
    drop(rendered);
    gp.query_start = b
        .get("messages")
        .and_then(Json::as_array)
        .and_then(|m| m.last())
        .and_then(|m| m.get("role"))
        .and_then(Json::as_str)
        == Some("user");
    gp.session = session.clone();
    // validated: only now does this request preempt the background jobs and take a number
    let req_no = st.preempt_idle();
    gp.req_no = Some(req_no);
    // H4: the exact end of the last message (`snapshot_point`); none for an ephemeral request
    gp.snap_keep = snapshot_keep && !ephemeral;
    if gp.snap_keep {
        gp.snap_at = st.snapshot_point(
            &prompt,
            &pc.applied.generation_prompt,
            pc.inputs.add_generation_prompt,
        );
    }
    let tmpl = st.tmpl.as_ref().unwrap();
    let pcfg = ParserConfig {
        format: pc.applied.format,
        tools: pc.inputs.tools.clone(),
        tool_choice: pc.inputs.tool_choice,
        parallel_tool_calls: pc.inputs.parallel_tool_calls,
        reasoning_format: pc.inputs.reasoning_format,
        supports_thinking: tmpl.supports_thinking,
        // a valid call with its parameters in another order is still a call (llama.cpp's
        // grammar drops it: required parameters first)
        lenient: true,
    };
    let require_call = !prefill_only
        && pcfg.format.mistral_tools()
        && pcfg.tool_choice == chat::ToolChoice::Required;
    if require_call
        && gp.json_schema.is_none()
        && !pc
            .applied
            .generation_prompt
            .trim_end()
            .ends_with("[TOOL_CALLS]")
    {
        if let Some(tool_calls_id) = st.tok.token_id("[TOOL_CALLS]") {
            let named_tool = b
                .pointer("/tool_choice/function/name")
                .and_then(Json::as_str);
            let use_args = pcfg.format == chat::Format::Nano || tmpl.source.contains("[ARGS]");
            let named_args = use_args
                .then(|| named_tool.zip(st.tok.token_id("[ARGS]")))
                .flatten();
            let opened = [("[THINK]", "[/THINK]"), ("<think>", "</think>")]
                .iter()
                .any(|(open, close)| {
                    pc.applied
                        .generation_prompt
                        .rfind(open)
                        .is_some_and(|i| !pc.applied.generation_prompt[i..].contains(close))
                });
            gp.forced_tool = crate::forced_tool::Spec::new(
                &st.tok,
                tool_calls_id,
                named_args,
                pc.inputs.enable_thinking,
                opened,
            );
        }
    }
    const MISSING_CALL: &str = "Model stopped without producing the required tool call";
    let meta = Arc::new(ChatMeta {
        id: format!("chatcmpl-{}", chat::random_string()),
        model,
        created: api::now_secs(),
        fingerprint: st.cfg.fingerprint.clone(),
    });
    let stream = b.get("stream").and_then(Json::as_bool).unwrap_or(false);
    let include_usage = b
        .pointer("/stream_options/include_usage")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let want_probs = gp.n_probs > 0;
    // The response parser expects a ChatML opener. Other HF templates already
    // rendered their own opener into the input. Only adapt the parser prefix.
    let opener = "<|im_start|>assistant\n";
    let gen_prompt = if st.safetensors
        && !pc.applied.format.mistral_tools()
        && !pc.applied.generation_prompt.starts_with(opener)
    {
        opener.to_owned()
    } else {
        pc.applied.generation_prompt.clone()
    };
    if n > 1 {
        if wire != ChatWire::OpenAi {
            return bad("Multiple choices require the OpenAI API");
        }
        return run_choices(&st, prompt, gp, n, |r| {
            r.reasoning_tokens =
                reasoning_tokens_with_markers(&st.tok, &r.tokens, &gen_prompt, markers);
            let mut sess = Session::new(
                pcfg.clone(),
                gen_prompt.clone(),
                Box::new(chat::random_string),
            );
            sess.incremental = !st.diag.legacy;
            if !prefill_only {
                sess.feed(&r.text, true)
                    .map_err(|e| Reply::Json(500, api::error_json(500, &e)))?;
            }
            if !sess.msg().tool_calls.is_empty() {
                note_call();
            }
            if require_call
                && api::finish_reason(r.stop, !sess.msg().tool_calls.is_empty()) == "stop"
            {
                return Err(Reply::Json(500, api::error_json(500, MISSING_CALL)));
            }
            let mut resp = api::chat_response(&meta, sess.msg(), r, want_probs, false);
            add_echo_timings(&mut resp, &echo_json);
            Ok(resp)
        })
        .await;
    }
    let prompt_kept = prompt.clone();
    if !stream {
        let mut r = match run_final(&st, prompt, gp, digest).await {
            Ok(r) => r,
            Err(e) => return gen_error_reply(e),
        };
        r.reasoning_tokens =
            reasoning_tokens_with_markers(&st.tok, &r.tokens, &gen_prompt, markers);
        let mut sess = Session::new(pcfg, gen_prompt, Box::new(chat::random_string));
        sess.incremental = !st.diag.legacy;
        if !prefill_only {
            if let Err(e) = sess.feed(&r.text, true) {
                return Reply::Json(500, api::error_json(500, &e));
            }
        }
        if !sess.msg().tool_calls.is_empty() {
            note_call();
        }
        let fin_reason = api::finish_reason(r.stop, !sess.msg().tool_calls.is_empty());
        if require_call && fin_reason == "stop" {
            return Reply::Json(500, api::error_json(500, MISSING_CALL));
        }
        if !ephemeral {
            st.echo_adopt(&prompt_kept, adopt.as_ref(), session.as_deref());
            // the whole text was parsed into the reply: nothing held back. H6: no turn, no record
            if !prefill_only {
                st.echo_record(&prompt_kept, sess.msg(), &r, session.as_deref(), true);
            }
            if r.timings.resume_src != "memo" {
                spawn_persist(&st, session.clone(), req_no);
            }
        }
        if !ephemeral && !prefill_only && matches!(fin_reason, "stop" | "tool_calls") {
            if future && fin_reason == "tool_calls" {
                future_turn::schedule(&st, b, sess.msg().to_json(), req_no, tenant, session);
            } else {
                spawn_idle_reprefill(
                    &st,
                    b,
                    sess.msg().to_json(),
                    req_no,
                    fin_reason == "tool_calls",
                );
            }
        }
        if messages {
            return Reply::Json(
                200,
                anthropic::response(&meta.model, sess.msg(), &r, fin_reason),
            );
        }
        let mut resp = api::chat_response(&meta, sess.msg(), &r, want_probs, false);
        add_echo_timings(&mut resp, &echo_json);
        return Reply::Json(200, resp);
    }
    let (tx, rx) = mpsc::channel::<String>(256);
    let blocks = messages.then(|| Arc::new(Mutex::new(anthropic::Stream::default())));
    if messages {
        tx.try_send(anthropic::start(&meta.model, prompt.len()))
            .expect("new channel");
    }
    let cancel_guard = cancel_on_close(&mut gp, &tx);
    let pr = Arc::new(Progress::default());
    gp.progress = Some(pr.clone());
    spawn_keepalive(&tx, pr.clone(), st.sse_keepalive);
    let gen_prompt_r = gen_prompt.clone();
    let tok_r = st.tok.clone();
    let mut sess0 = Session::new(pcfg, gen_prompt, Box::new(chat::random_string));
    // OXE_SERVER_LEGACY=1 (A/B diagnostic only): full re-parse every token
    sess0.incremental = !st.diag.legacy;
    let sess = Arc::new(Mutex::new(sess0));
    let st2 = st.clone();
    let stall = st.stream_stall;
    let partial_stall = st.partial_stall();
    let fast_sse = Arc::new(api::ChatChunkFast::new(&meta));
    // bytes of the turn's text fed to the stream parser (V014-SL-1: a length-cut turn is kept only
    // when that is all of it)
    let fed = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let fed2 = fed.clone();
    let work = Arc::new(st.begin_work());
    tokio::spawn(async move {
        let _cancel_guard = cancel_guard;
        let tx2 = tx.clone();
        let m2 = meta.clone();
        let fast_sse2 = fast_sse.clone();
        let s2 = sess.clone();
        let sent_role = Arc::new(AtomicBool::new(false));
        let sent_role2 = sent_role.clone();
        // streamed logprobs (OpenAI: choices[0].logprobs.content on the delta chunks): each token's
        // entry rides on the next delta chunk; a token the parser held back joins a later one, and
        // whatever is left goes on the finish chunk
        let pend = Arc::new(Mutex::new(Vec::<crate::generate::TokenProbs>::new()));
        let pend2 = pend.clone();
        let rows_seen = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let rows_seen2 = rows_seen.clone();
        let partial_blocks = blocks.clone();
        let note_delta = note_call.clone();
        let logprobs = gp.n_probs != 0;
        let error_frame = move |v: Json| {
            if messages {
                anthropic::stream_error(
                    v["error"]["message"]
                        .as_str()
                        .unwrap_or("generation failed"),
                )
            } else {
                api::sse(&v)
            }
        };
        let res = run_blocking(st2, work.clone(), prompt, gp, move |p: Partial| {
            pr.decoding.store(true, Ordering::Relaxed);
            fed2.fetch_add(p.text.len(), Ordering::Relaxed);
            if !messages
                && !sent_role2.swap(true, Ordering::Relaxed)
                && !send_frame(&tx2, fast_sse2.sse_role_chunk(), partial_stall)
            {
                return false;
            }
            if !p.probs.is_empty() {
                rows_seen2.fetch_add(p.probs.len(), Ordering::Relaxed);
                pend2.lock().unwrap().extend(p.probs);
            }
            let diffs = s2.lock().unwrap().feed(&p.text, false);
            match diffs {
                Ok(ds) => {
                    for d in ds {
                        if d.tool_call_index.is_some() {
                            note_delta();
                        }
                        let frame = if let Some(blocks) = &partial_blocks {
                            blocks.lock().unwrap().delta(&d)
                        } else if d.tool_call_index.is_none()
                            && (!logprobs || pend2.lock().unwrap().is_empty())
                        {
                            // Zero-Value fast-path SSE formatter for text/reasoning deltas.
                            fast_sse2.sse_text_delta(&d.reasoning_content_delta, &d.content_delta)
                        } else {
                            let mut c = api::chat_chunk(&m2, d.to_delta_json(), None);
                            attach_logprobs(&mut c, &mut pend2.lock().unwrap());
                            api::sse(&c)
                        };
                        if !send_frame(&tx2, frame, partial_stall) {
                            return false;
                        }
                    }
                }
                Err(e) => {
                    let _ = send_frame(&tx2, error_frame(api::error_json(500, &e)), partial_stall);
                    return false;
                }
            }
            true
        })
        .await;
        let mut r = match res {
            Ok(r) => r,
            Err(GenError::Cancelled) => return,
            Err(e) => {
                let _ = send_final(&tx, error_frame(gen_error_json(e)), stall).await;
                return;
            }
        };
        r.reasoning_tokens =
            reasoning_tokens_with_markers(&tok_r, &r.tokens, &gen_prompt_r, markers);
        // the rows of tokens after the last partial (a held-back UTF-8 tail, a stop word): every row
        // of the reply is streamed, in order, exactly once
        {
            let n = rows_seen.load(Ordering::Relaxed).min(r.probs.len());
            pend.lock().unwrap().extend(r.probs[n..].iter().cloned());
        }
        let (diffs, has_calls) = if prefill_only {
            (Ok(Vec::new()), false)
        } else {
            let mut s = sess.lock().unwrap();
            // The final decoder flush may have emitted text after the
            // last partial. Feed it exactly once, alongside any held
            // partial stop match that never became a complete stop.
            let tail = r
                .text
                .get(fed.load(Ordering::Relaxed)..)
                .unwrap_or_default();
            let d = s.feed(tail, true);
            let has = !s.msg().tool_calls.is_empty();
            if has && d.is_ok() {
                note_call();
            }
            (d, has)
        };
        let diffs = match diffs {
            Ok(ds) => ds,
            Err(e) => {
                let _ = send_final(&tx, error_frame(api::error_json(500, &e)), stall).await;
                return;
            }
        };
        let fin_reason = api::finish_reason(r.stop, has_calls);
        if require_call && fin_reason == "stop" {
            let _ = send_final(&tx, error_frame(api::error_json(500, MISSING_CALL)), stall).await;
            return;
        }
        let delivered_final = if let Some(blocks) = blocks {
            let tail = {
                let mut blocks = blocks.lock().unwrap();
                let mut tail = String::new();
                for d in diffs {
                    tail.push_str(&blocks.delta(&d));
                }
                tail.push_str(&blocks.end(&r, fin_reason));
                tail
            };
            send_final(&tx, tail, stall).await
        } else {
            let mut frames = Vec::new();
            if r.n_decoded == 0 || !sent_role.load(Ordering::Relaxed) {
                // H6: no token (or no partial emitted), so the stream still opens with the role chunk
                frames.push(api::chat_chunk(
                    &meta,
                    json!({"role": "assistant", "content": null}),
                    None,
                ));
            }
            for d in diffs {
                let mut c = api::chat_chunk(&meta, d.to_delta_json(), None);
                attach_logprobs(&mut c, &mut pend.lock().unwrap());
                frames.push(c);
            }
            let mut fin = api::chat_chunk(&meta, json!({}), Some(fin_reason));
            attach_logprobs(&mut fin, &mut pend.lock().unwrap());
            frames.push(fin);
            if include_usage {
                frames.push(api::chat_usage_chunk(&meta, &r));
            }
            if let Some(Json::Object(last)) = frames.last_mut() {
                last.insert("timings".into(), api::timings_json(&r.timings));
            }
            if let Some(last) = frames.last_mut() {
                add_echo_timings(last, &echo_json);
            }
            // Zero-Block `[DONE]`: deliver finish_reason, usage/timings, and `data: [DONE]\n\n`
            // BEFORE running post-reply echo disk sync, state persistence, or idle re-prefill.
            let mut sent_ok = true;
            for f in frames {
                if !send_final(&tx, api::sse(&f), stall).await {
                    sent_ok = false;
                    break;
                }
            }
            sent_ok && send_final(&tx, "data: [DONE]\n\n".to_string(), stall).await
        };
        if !ephemeral {
            st.echo_adopt(&prompt_kept, adopt.as_ref(), session.as_deref());
            if !prefill_only {
                let msg = sess.lock().unwrap().msg().clone();
                let delivered = fed.load(Ordering::Relaxed) == r.text.len();
                st.echo_record(&prompt_kept, &msg, &r, session.as_deref(), delivered);
            }
            spawn_persist(&st, session.clone(), req_no);
        }
        if !ephemeral && !prefill_only && matches!(fin_reason, "stop" | "tool_calls") {
            let reply = sess.lock().unwrap().msg().to_json();
            if future && fin_reason == "tool_calls" {
                if delivered_final {
                    future_turn::schedule(&st, b, reply, req_no, tenant, session);
                }
            } else {
                spawn_idle_reprefill(&st, b, reply, req_no, fin_reason == "tool_calls");
            }
        }
    });
    Reply::Stream(rx)
}

#[cfg(test)]
mod v055_idle_tool_call_tests {
    use super::*;
    use crate::engine::StubEngine;
    use crate::generate::Worker;
    use crate::tests_echo::synth_tokenizer;

    #[tokio::test(flavor = "multi_thread")]
    async fn idle_reprefill_triggers_on_tool_calls_finish_reason() {
        let tok = synth_tokenizer();
        let tool_reply = "Let me read the file first so I can inspect the implementation in detail.\n</think>\n\n<tool_call>\n<function=read_file>\n<parameter=path>\n/tmp/demo.rs\n</parameter>\n</function>\n</tool_call>";
        let mut eng = StubEngine::new(
            16384,
            tok.n_vocab(),
            tok.eos.unwrap(),
            tok.encode("Done.", false, true),
        );
        eng.scripts.push_back(tok.encode(tool_reply, false, true));
        let cfg = Config {
            model_name: "synth".into(),
            fast_alias: None,
            model_path: "/synth.gguf".into(),
            chat_opts: chat::ServerChatOptions {
                enable_thinking: true,
                ..Default::default()
            },
            fingerprint: "oxe-test".into(),
            slots: false,
            idle_reprefill: true,
            engine_status: None,
        };
        let mut w = Worker::new(eng, 12);
        w.ubatch = 16;
        w.msg_split = true;
        let st = Arc::new(State::new(cfg, tok, w).unwrap());
        let body = serde_json::to_vec(&json!({
            "messages": [
                {"role": "system", "content": "You are a coding assistant."},
                {"role": "user", "content": "Inspect /tmp/demo.rs"}
            ],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"]
                    }
                }
            }],
            "temperature": 0
        }))
        .unwrap();
        let Reply::Json(code, resp) = handle_request(
            st.clone(),
            "POST",
            "/v1/chat/completions",
            "",
            &body,
            None,
            None,
        )
        .await
        else {
            panic!("expected JSON response");
        };
        assert_eq!(code, 200, "{resp}");
        assert_eq!(resp["choices"][0]["finish_reason"], "tool_calls");
        let runtime = st.throughput().runtime.unwrap();
        assert!(runtime.ttft.is_some());
        assert!(runtime.first_tool_call.is_some());

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while st.idle_done.load(Ordering::SeqCst) < 1 {
            assert!(
                std::time::Instant::now() < deadline,
                "spawn_idle_reprefill did not trigger on finish_reason == tool_calls"
            );
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn side_by_side_fast_alias_models_mode_resolution_and_timings() {
        let tok = synth_tokenizer();
        let eng = StubEngine::new(
            16384,
            tok.n_vocab(),
            tok.eos.unwrap(),
            tok.encode("hello fast world", false, true),
        );
        let cfg = Config {
            model_name: "qwen4-local".into(),
            fast_alias: Some("qwen4-local:fast".into()),
            model_path: "/synth.gguf".into(),
            chat_opts: chat::ServerChatOptions {
                enable_thinking: false,
                ..Default::default()
            },
            fingerprint: "oxe-test".into(),
            slots: false,
            idle_reprefill: false,
            engine_status: None,
        };
        let mut w = Worker::new(eng, 12);
        w.ubatch = 16;
        let st = Arc::new(State::new(cfg, tok, w).unwrap());

        // 0. Worker startup passed strict_tokens to engine.
        assert!(
            !st.lock_worker().engine.strict_tokens.is_empty(),
            "State::new must pass strict_tokens to engine at startup"
        );

        // 1. GET /v1/models publishes both strict and :fast aliases.
        let Reply::Json(code, list) = handle(st.clone(), "GET", "/v1/models", "", b"").await else {
            panic!("expected JSON list");
        };
        assert_eq!(code, 200);
        let ids: Vec<&str> = list["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, vec!["qwen4-local", "qwen4-local:fast"]);

        // 2. GET /v1/models/{id} matches both strict and :fast aliases, 404 otherwise.
        let Reply::Json(c1, m1) =
            handle(st.clone(), "GET", "/v1/models/qwen4-local", "", b"").await
        else {
            panic!("expected JSON model");
        };
        assert_eq!(c1, 200);
        assert_eq!(m1["id"], "qwen4-local");
        let Reply::Json(c2, m2) =
            handle(st.clone(), "GET", "/v1/models/qwen4-local:fast", "", b"").await
        else {
            panic!("expected JSON fast model");
        };
        assert_eq!(c2, 200);
        assert_eq!(m2["id"], "qwen4-local:fast");
        let Reply::Json(c3, _) = handle(st.clone(), "GET", "/v1/models/unknown", "", b"").await
        else {
            panic!("expected JSON 404");
        };
        assert_eq!(c3, 404);

        // 3. Default chat completion -> strict mode, echoes strict model name.
        let b_strict = serde_json::to_vec(&json!({
            "model": "qwen4-local",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0,
            "max_tokens": 4
        }))
        .unwrap();
        let Reply::Json(200, r_strict) =
            handle(st.clone(), "POST", "/v1/chat/completions", "", &b_strict).await
        else {
            panic!("expected strict JSON reply");
        };
        assert_eq!(r_strict["model"], "qwen4-local");
        assert_eq!(r_strict["timings"]["mode"], "strict");

        // 4. model == fast_alias -> fast mode, echoes fast_alias!
        let b_fast = serde_json::to_vec(&json!({
            "model": "qwen4-local:fast",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0,
            "max_tokens": 4
        }))
        .unwrap();
        let Reply::Json(200, r_fast) =
            handle(st.clone(), "POST", "/v1/chat/completions", "", &b_fast).await
        else {
            panic!("expected fast JSON reply");
        };
        assert_eq!(r_fast["model"], "qwen4-local:fast");
        assert_eq!(r_fast["timings"]["mode"], "fast");

        // 5. body["oxe_fast"] == true on /v1/completions -> fast mode, echoes base model.
        let b_flag = serde_json::to_vec(&json!({
            "model": "qwen4-local",
            "oxe_fast": true,
            "prompt": "hello",
            "temperature": 0,
            "max_tokens": 4
        }))
        .unwrap();
        let Reply::Json(200, r_flag) =
            handle(st.clone(), "POST", "/v1/completions", "", &b_flag).await
        else {
            panic!("expected /v1/completions reply");
        };
        assert_eq!(r_flag["model"], "qwen4-local");
        assert_eq!(r_flag["timings"]["mode"], "fast");

        // 6. X-Oxe-Mode: FAST header (via Hints.fast_mode + http::fast_mode_header check).
        let mut hdrs = hyper::header::HeaderMap::new();
        hdrs.insert("x-oxe-mode", "FaSt".parse().unwrap());
        assert!(crate::http::fast_mode_header(&hdrs));
        let Reply::Json(200, r_hdr) = handle_hints(
            st.clone(),
            "POST",
            "/v1/chat/completions",
            "",
            &b_strict,
            None,
            None,
            false,
            Hints {
                snapshot_keep: false,
                fast_mode: true,
            },
        )
        .await
        else {
            panic!("expected header fast reply");
        };
        assert_eq!(r_hdr["model"], "qwen4-local");
        assert_eq!(r_hdr["timings"]["mode"], "fast");

        // 7. Native /completion with model == fast_alias echoes fast_alias & mode=fast.
        let b_native = serde_json::to_vec(&json!({
            "model": "qwen4-local:fast",
            "prompt": "hello",
            "temperature": 0,
            "n_predict": 4
        }))
        .unwrap();
        let Reply::Json(200, r_native) =
            handle(st.clone(), "POST", "/completion", "", &b_native).await
        else {
            panic!("expected /completion reply");
        };
        assert_eq!(r_native["model"], "qwen4-local:fast");
        assert_eq!(r_native["timings"]["mode"], "fast");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn opt_in_turbo_alias_token_lock_tiers_cut_cache_and_event_driven_cancel() {
        let tok = synth_tokenizer();
        let eng = StubEngine::new(
            4096,
            tok.n_vocab(),
            tok.eos.unwrap(),
            tok.encode("Hello turbo!", false, true),
        );
        let cfg = Config {
            model_name: "qwen4-local".into(),
            fast_alias: None,
            model_path: "/synth.gguf".into(),
            chat_opts: chat::ServerChatOptions {
                enable_thinking: false,
                ..Default::default()
            },
            fingerprint: "oxe-test".into(),
            slots: false,
            idle_reprefill: false,
            engine_status: None,
        };
        let mut st_raw = State::new(cfg, tok, Worker::new(eng, 8)).unwrap();
        let default_models = st_raw.models(false);
        assert_eq!(default_models["data"].as_array().unwrap().len(), 1);
        assert_eq!(default_models["data"][0]["id"], "qwen4-local");
        st_raw.set_turbo_alias(Some("qwen4-local:turbo".into()));
        for model in ["fast-default-model", "qwen4-local:turbo"] {
            let mut b = json!({"model":model,"oxe_mode":"strict","oxe_fast":true,"service_tier":"priority"});
            assert_eq!(
                st_raw.resolve_request_mode(&b, Some("fast")).0,
                FastMode::Strict
            );
            b["oxe_mode"] = "turbo".into();
            assert_eq!(
                st_raw.resolve_request_mode(&b, Some("strict")).0,
                FastMode::Strict
            );
        }
        // State::new must populate the 2-bit token lock tier table on the engine once at startup.
        assert_eq!(
            st_raw.worker.lock().unwrap().engine.token_lock_tiers.len(),
            st_raw.tok.n_vocab().div_ceil(4)
        );
        let st = Arc::new(st_raw);

        // 1. /v1/models lists strict + :turbo, and GET /v1/models/{turbo} returns 200.
        let Reply::Json(200, models) = handle(st.clone(), "GET", "/v1/models", "", b"").await
        else {
            panic!("expected /v1/models");
        };
        let ids: Vec<&str> = models["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, vec!["qwen4-local", "qwen4-local:turbo"]);
        let Reply::Json(200, turbo_entry) =
            handle(st.clone(), "GET", "/v1/models/qwen4-local:turbo", "", b"").await
        else {
            panic!("expected turbo model object");
        };
        assert_eq!(turbo_entry["id"], "qwen4-local:turbo");

        // 2. model == turbo_alias -> mode="turbo", echoes turbo_alias.
        let b_turbo_alias = serde_json::to_vec(&json!({
            "model": "qwen4-local:turbo",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0,
            "max_tokens": 4
        }))
        .unwrap();
        let Reply::Json(200, r_ta) = handle(
            st.clone(),
            "POST",
            "/v1/chat/completions",
            "",
            &b_turbo_alias,
        )
        .await
        else {
            panic!("expected turbo alias reply");
        };
        assert_eq!(r_ta["model"], "qwen4-local:turbo");
        assert_eq!(r_ta["timings"]["mode"], "turbo");

        // 3. body["oxe_mode"] == "turbo" -> mode="turbo", echoes base model.
        let b_turbo_body = serde_json::to_vec(&json!({
            "model": "qwen4-local",
            "oxe_mode": "turbo",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0,
            "max_tokens": 4
        }))
        .unwrap();
        let Reply::Json(200, r_tb) = handle(
            st.clone(),
            "POST",
            "/v1/chat/completions",
            "",
            &b_turbo_body,
        )
        .await
        else {
            panic!("expected oxe_mode=turbo reply");
        };
        assert_eq!(r_tb["model"], "qwen4-local");
        assert_eq!(r_tb["timings"]["mode"], "turbo");

        // 4. X-Oxe-Mode: TuRbO header -> oxe_mode_header == Some("turbo"), mode="turbo".
        let mut hdrs = hyper::header::HeaderMap::new();
        hdrs.insert("x-oxe-mode", "TuRbO".parse().unwrap());
        assert_eq!(crate::http::oxe_mode_header(&hdrs), Some("turbo"));
        let b_strict = serde_json::to_vec(&json!({
            "model": "qwen4-local",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0,
            "max_tokens": 4
        }))
        .unwrap();
        let Reply::Json(200, r_th) = handle_hints_with_key_and_mode(
            st.clone(),
            "POST",
            "/v1/chat/completions",
            "",
            &b_strict,
            None,
            None,
            false,
            Hints::default(),
            0,
            Some("turbo"),
        )
        .await
        else {
            panic!("expected header turbo reply");
        };
        assert_eq!(r_th["timings"]["mode"], "turbo");

        // 5. Turn-prefix tokenization cut cache: 100% bit-exact vs fresh `tok.encode_cuts`
        //    across multi-turn growth, exact retry, edited branch, and >4-entry LRU eviction.
        let prompts = [
            "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nTurn 1 question.<|im_end|>\n<|im_start|>assistant\n",
            "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nTurn 1 question.<|im_end|>\n<|im_start|>assistant\nTurn 1 answer.<|im_end|>\n<|im_start|>user\nTurn 2 question.<|im_end|>\n<|im_start|>assistant\n",
            "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nTurn 1 question.<|im_end|>\n<|im_start|>assistant\nTurn 1 answer.<|im_end|>\n<|im_start|>user\nTurn 2 question.<|im_end|>\n<|im_start|>assistant\nTurn 2 answer.<|im_end|>\n<|im_start|>user\nTurn 3.<|im_end|>\n<|im_start|>assistant\n",
            // Exact repeat of turn 2
            "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nTurn 1 question.<|im_end|>\n<|im_start|>assistant\nTurn 1 answer.<|im_end|>\n<|im_start|>user\nTurn 2 question.<|im_end|>\n<|im_start|>assistant\n",
            // Branch diverging at turn 2
            "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nTurn 1 question.<|im_end|>\n<|im_start|>assistant\nTurn 1 answer.<|im_end|>\n<|im_start|>user\nDifferent turn 2!<|im_end|>\n<|im_start|>assistant\n",
            // Completely distinct conversation (evicts oldest LRU entry past cap=4)
            "<|im_start|>system\nOther system.<|im_end|>\n<|im_start|>user\nHello!<|im_end|>\n<|im_start|>assistant\n",
        ];
        for text in prompts {
            let starts: Vec<usize> = text
                .match_indices(chat::request::IM_START)
                .map(|(i, _)| i)
                .collect();
            let ends: Vec<usize> = text.match_indices("<|im_end|>").map(|(i, _)| i).collect();
            let mut cuts: Vec<usize> = starts.iter().chain(&ends).copied().collect();
            cuts.sort_unstable();
            cuts.dedup();
            let (got_toks, got_at) = st.encode_cuts_cached(text, true, &starts, &cuts);
            let (want_toks, want_at) = st.tok.encode_cuts(text, true, true, &cuts);
            assert_eq!(got_toks, want_toks, "token mismatch for {text}");
            assert_eq!(got_at, want_at, "cut index mismatch for {text}");
        }
        assert!(st.tok_cut_cache.lock().unwrap().len() <= TOK_CUT_CACHE_CAP);

        // 5b. Ephemeral requests (`X-Oxe-State-Policy: ephemeral`) must never read or populate
        //     `tok_cut_cache` (Codex P1 review: no surviving ephemeral text or prefix timing oracle).
        st.tok_cut_cache.lock().unwrap().clear();
        let eph_body = serde_json::to_vec(&json!({
            "model": "qwen4-local",
            "messages": [{"role": "user", "content": "secret ephemeral prompt"}],
            "max_tokens": 4,
            "temperature": 0.0
        }))
        .unwrap();
        let Reply::Json(200, _) = handle_hints(
            st.clone(),
            "POST",
            "/v1/chat/completions",
            "",
            &eph_body,
            None,
            None,
            true,
            Hints::default(),
        )
        .await
        else {
            panic!("expected 200 on ephemeral chat request");
        };
        assert!(
            st.tok_cut_cache.lock().unwrap().is_empty(),
            "ephemeral chat request must not populate tok_cut_cache"
        );

        // 6. Event-driven `cancel_on_close`: dropping `rx` triggers cancel immediately (< 50 ms).
        let (tx, rx) = mpsc::channel::<String>(8);
        let mut gp = GenParams::default();
        let _guard = cancel_on_close(&mut gp, &tx);
        let flag = gp.cancel.clone().unwrap();
        assert!(!flag.load(Ordering::Relaxed));
        let t0 = std::time::Instant::now();
        drop(rx);
        while !flag.load(Ordering::Relaxed) {
            assert!(
                t0.elapsed() < std::time::Duration::from_millis(50),
                "event-driven cancel_on_close took too long"
            );
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn codex_models_discovery_responses_service_tier_and_messages_hot_switch() {
        let tok = synth_tokenizer();
        let eng = StubEngine::new(
            16384,
            tok.n_vocab(),
            tok.eos.unwrap(),
            tok.encode("hot switch ok", false, true),
        );
        let cfg = Config {
            model_name: "nemochonk-nano-95b".into(),
            fast_alias: Some("nemochonk-nano-95b:fast".into()),
            model_path: "/synth.gguf".into(),
            chat_opts: chat::ServerChatOptions {
                enable_thinking: false,
                ..Default::default()
            },
            fingerprint: "oxe-test".into(),
            slots: false,
            idle_reprefill: false,
            engine_status: None,
        };
        let mut w = Worker::new(eng, 12);
        w.ubatch = 16;
        let st = Arc::new(State::new(cfg, tok, w).unwrap());

        // 1. GET /v1/models without client_version keeps Ollama/OpenAI format; with
        //    client_version emits Codex ModelInfo entries in "models" while keeping "data".
        let Reply::Json(200, plain) = handle(st.clone(), "GET", "/v1/models", "", b"").await else {
            panic!("expected plain /v1/models");
        };
        assert_eq!(plain["object"], "list");
        assert!(plain["models"][0].get("slug").is_none());
        assert_eq!(plain["models"][0]["name"], "nemochonk-nano-95b");

        let Reply::Json(200, codex) = handle(
            st.clone(),
            "GET",
            "/v1/models",
            "client_version=0.177.4",
            b"",
        )
        .await
        else {
            panic!("expected Codex /v1/models");
        };
        assert_eq!(codex["object"], "list");
        assert_eq!(codex["data"][0]["id"], "nemochonk-nano-95b");
        assert_eq!(codex["data"][1]["id"], "nemochonk-nano-95b:fast");
        let codex_models = codex["models"].as_array().unwrap();
        assert_eq!(codex_models.len(), 2);
        assert_eq!(codex_models[0]["slug"], "nemochonk-nano-95b");
        assert_eq!(codex_models[0]["visibility"], "list");
        assert_eq!(codex_models[0]["supported_in_api"], true);
        assert_eq!(codex_models[0]["context_window"], 16384);
        assert_eq!(codex_models[0]["additional_speed_tiers"], json!(["fast"]));
        assert_eq!(codex_models[0]["service_tiers"][0]["id"], "priority");
        assert_eq!(codex_models[1]["slug"], "nemochonk-nano-95b:fast");
        assert_eq!(
            codex_models[1]["display_name"],
            "nemochonk-nano-95b:fast (Fast)"
        );
        assert_eq!(codex_models[1]["visibility"], "list");
        assert_eq!(codex_models[1]["priority"], 1);

        // 2. POST /v1/responses hot-switches strict -> :fast -> strict (JSON + SSE) and honors
        //    service_tier: "priority" | "fast" unless oxe_mode overrides it.
        let post_resp = |payload: Json| {
            let st = st.clone();
            async move {
                let raw = serde_json::to_vec(&payload).unwrap();
                handle(st, "POST", "/v1/responses", "", &raw).await
            }
        };

        let Reply::Json(200, r_strict) = post_resp(json!({
            "model": "nemochonk-nano-95b",
            "input": "hello",
            "temperature": 0,
            "max_output_tokens": 4
        }))
        .await
        else {
            panic!("expected strict /v1/responses JSON");
        };
        assert_eq!(r_strict["model"], "nemochonk-nano-95b");
        assert_eq!(r_strict["timings"]["mode"], "strict");

        let Reply::Json(200, r_fast) = post_resp(json!({
            "model": "nemochonk-nano-95b:fast",
            "input": "hello",
            "temperature": 0,
            "max_output_tokens": 4
        }))
        .await
        else {
            panic!("expected fast /v1/responses JSON");
        };
        assert_eq!(r_fast["model"], "nemochonk-nano-95b:fast");
        assert_eq!(r_fast["timings"]["mode"], "fast");

        // SSE stream on /v1/responses echoes :fast model and fast timings.
        let Reply::Stream(mut rx) = post_resp(json!({
            "model": "nemochonk-nano-95b:fast",
            "input": "hello",
            "stream": true,
            "temperature": 0,
            "max_output_tokens": 4
        }))
        .await
        else {
            panic!("expected fast /v1/responses SSE");
        };
        let mut sse = String::new();
        while let Some(chunk) = rx.recv().await {
            sse.push_str(&chunk);
        }
        assert!(
            sse.contains("\"model\":\"nemochonk-nano-95b:fast\""),
            "SSE must echo :fast model: {sse}"
        );
        assert!(
            sse.contains("\"mode\":\"fast\""),
            "SSE must report fast mode: {sse}"
        );

        // Codex native /fast toggle: service_tier="priority" or "fast" activates NearLossless.
        for tier in ["priority", "fast"] {
            let Reply::Json(200, r_tier) = post_resp(json!({
                "model": "nemochonk-nano-95b",
                "service_tier": tier,
                "input": "hello",
                "temperature": 0,
                "max_output_tokens": 4
            }))
            .await
            else {
                panic!("expected service_tier={tier} /v1/responses JSON");
            };
            assert_eq!(r_tier["model"], "nemochonk-nano-95b");
            assert_eq!(r_tier["timings"]["mode"], "fast");
        }

        // Explicit oxe_mode="strict" or "turbo" takes precedence over service_tier="priority".
        let Reply::Json(200, r_override_strict) = post_resp(json!({
            "model": "nemochonk-nano-95b",
            "service_tier": "priority",
            "oxe_mode": "strict",
            "input": "hello",
            "temperature": 0,
            "max_output_tokens": 4
        }))
        .await
        else {
            panic!("expected oxe_mode=strict override");
        };
        assert_eq!(r_override_strict["timings"]["mode"], "strict");

        let Reply::Json(200, r_override_turbo) = post_resp(json!({
            "model": "nemochonk-nano-95b",
            "service_tier": "priority",
            "oxe_mode": "turbo",
            "input": "hello",
            "temperature": 0,
            "max_output_tokens": 4
        }))
        .await
        else {
            panic!("expected oxe_mode=turbo override");
        };
        assert_eq!(r_override_turbo["timings"]["mode"], "turbo");

        // 3. POST /v1/messages (Claude Code /model) hot-switches strict <-> :fast seamlessly.
        let post_msg = |model: &str, stream: bool| {
            let st = st.clone();
            let raw = serde_json::to_vec(&json!({
                "model": model,
                "max_tokens": 4,
                "temperature": 0,
                "stream": stream,
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .unwrap();
            async move { handle(st, "POST", "/v1/messages", "", &raw).await }
        };

        st.lock_worker().engine.decode_fast_modes.clear();
        let Reply::Json(200, m_strict) = post_msg("nemochonk-nano-95b", false).await else {
            panic!("expected strict /v1/messages JSON");
        };
        assert_eq!(m_strict["model"], "nemochonk-nano-95b");
        assert!(st
            .lock_worker()
            .engine
            .decode_fast_modes
            .iter()
            .all(|m| *m == FastMode::Strict));

        st.lock_worker().engine.decode_fast_modes.clear();
        let Reply::Json(200, m_fast) = post_msg("nemochonk-nano-95b:fast", false).await else {
            panic!("expected fast /v1/messages JSON");
        };
        assert_eq!(m_fast["model"], "nemochonk-nano-95b:fast");
        assert!(st
            .lock_worker()
            .engine
            .decode_fast_modes
            .iter()
            .any(|m| m.is_fast() && !m.is_turbo()));

        let Reply::Stream(mut mrx) = post_msg("nemochonk-nano-95b:fast", true).await else {
            panic!("expected fast /v1/messages SSE");
        };
        let mut msse = String::new();
        while let Some(chunk) = mrx.recv().await {
            msse.push_str(&chunk);
        }
        assert!(
            msse.contains("\"model\":\"nemochonk-nano-95b:fast\""),
            "Messages SSE must echo :fast model: {msse}"
        );

        // Back to strict on the same loaded engine without reload.
        st.lock_worker().engine.decode_fast_modes.clear();
        let Reply::Json(200, m_back) = post_msg("nemochonk-nano-95b", false).await else {
            panic!("expected back-to-strict /v1/messages JSON");
        };
        assert_eq!(m_back["model"], "nemochonk-nano-95b");
        assert!(st
            .lock_worker()
            .engine
            .decode_fast_modes
            .iter()
            .all(|m| *m == FastMode::Strict));
    }
}

fn repo_spans(messages: &Json, mut ingest: impl FnMut(&str)) {
    for msg in messages.as_array().into_iter().flatten() {
        let tool =
            matches!(msg["role"].as_str(), Some("tool" | "function")) || msg["name"] == "read_file";
        let mut content = |text: &str, is_tool: bool| {
            if is_tool {
                ingest(text)
            } else {
                for block in text.split("```").skip(1).step_by(2) {
                    ingest(block.split_once('\n').map_or(block, |(_, body)| body));
                }
            }
        };
        if let Some(text) = msg["content"].as_str() {
            content(text, tool)
        }
        if let Some(parts) = msg["content"].as_array() {
            for part in parts {
                if let Some(text) = part["text"].as_str().or_else(|| part["content"].as_str()) {
                    content(text, tool || part["type"] == "tool_result");
                }
            }
        }
    }
}

#[test]
fn repo_spans_respect_tools_and_fences() {
    let mut spans = Vec::new();
    repo_spans(
        &json!([
        {"role":"user","content":"prose"},
        {"role":"tool","content":"first"},
        {"name":"read_file","content":"second"},
        {"role":"user","content":[{"type":"tool_result","content":"third"}]},
        {"role":"assistant","content":"before ```rust\ncode\n``` after"}
        ]),
        |text| spans.push(text.to_owned()),
    );
    assert_eq!(spans, ["first", "second", "third", "code\n"]);
}
