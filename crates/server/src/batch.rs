//! Continuous multi-slot agent batching (`B = 1..=32`, strict by default).
//!
//! When `OXE_BATCH_MAX_SEQS` is `auto` (default, up to 4) or `2..=32`:
//! - A single active request (`B = 1`) takes the zero-overhead single-slot fast path (`PrefixCache`,
//!   checkpoints, full-width `decode_spec_argmax` / `decode_argmax`) with only a single relaxed
//!   atomic load per decode step to check for arriving peers.
//! - When `2..=MAX_BATCH_SEQS` concurrent requests are in flight (whether arriving simultaneously
//!   or joining mid-generation), each extra request gets an isolated [`OxeBatchSlot`] (4 KiB
//!   demand-paged KV + isolated per-slot Suffix Automaton + isolated per-slot DSpark KV), prefills
//!   strictly losslessly on the exact `B=1` ubatch grid, and packs its active tokens with the
//!   other active slots into bounded shared `model::Engine::verify_multi_slot` 128-row tiled SMMLA passes over
//!   ONE target weight store and ONE Oryon thread team.
//! - Each slot reads and writes ONLY its own KV cache (zero cross-tenant KV leakage), enforces
//!   per-slot `fast_taint_pos`, supports mid-generation cancellation and slot recycling, and
//!   preserves isolated `B=1` target arithmetic in strict mode. Relaxed batches
//!   require explicit opt-in and never share approximate KV with strict requests.

mod adaptive;
mod packed;
mod shared_verify;
use crate::cache::TaintReuse;
use crate::engine::{Engine, EngineError, FastMode};
use crate::generate::{
    repeat_loop, GenError, GenParams, GenResult, Partial, ProbEntry, StopType, Timings, TokenProbs,
    Worker,
};
use crate::oxe_engine::{OxeBatchDraft, OxeBatchSlot, OxeEngine};
use crate::sampling::{token_prob, top_probs, Sampler};
use crate::service::State;
use crate::telemetry::Turn;
use crate::thinking_budget::Budget;
use model::engine::{MultiSlotSeq, MAX_BATCH_ROWS, MAX_BATCH_SLOTS};
use std::any::Any;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};
use tokenizer::{StreamDecoder, Token, Tokenizer};

/// Maximum concurrent sequences supported by continuous multi-slot batching (`1..=32`).
pub const MAX_BATCH_SEQS: usize = model::engine::MAX_FORK_SLOTS;

/// Parse `OXE_BATCH_MAX_SEQS` (`auto|off|1..=32`):
/// - unset / `""` / `"auto"` -> `Ok(4)` (`4`)
/// - `"0"` / `"1"` / `"off"` / `"false"` / `"no"` -> `Ok(1)` (disabled; pure legacy path)
/// - `"2"`..=`"32"` -> `Ok(n)`
/// - anything else -> `Err(reason)`
pub fn parse_batch_max_seqs(raw: &str) -> Result<usize, String> {
    let t = raw.trim().to_ascii_lowercase();
    if t.is_empty() || t == "auto" {
        return Ok(4);
    }
    if matches!(t.as_str(), "0" | "1" | "off" | "false" | "no") {
        return Ok(1);
    }
    match t.parse::<usize>() {
        Ok(n) if (2..=MAX_BATCH_SEQS).contains(&n) => Ok(n),
        Ok(n) => Err(format!(
            "batch max seqs {n} is outside 1..={MAX_BATCH_SEQS} (or auto|off)"
        )),
        Err(_) => Err(format!("expected auto|off|1..={MAX_BATCH_SEQS}")),
    }
}

// Resolve once at engine construction and again for the matching coordinator.
// An explicit legacy cap (including off) always wins over "on".
fn http_limit(mode: &str, cap: Option<&str>) -> usize {
    match mode.trim().to_ascii_lowercase().as_str() {
        "on" if cap
            .is_none_or(|v| v.trim().is_empty() || v.trim().eq_ignore_ascii_case("auto")) =>
        {
            MAX_BATCH_SEQS
        }
        "auto" | "on" => parse_batch_max_seqs(cap.unwrap_or("auto")).unwrap_or(1),
        _ => 1,
    }
}

pub fn batch_max_seqs_from_env() -> usize {
    http_limit(
        &std::env::var("OXE_HTTP_BATCH").unwrap_or_else(|_| "auto".into()),
        std::env::var("OXE_BATCH_MAX_SEQS").ok().as_deref(),
    )
}

pub(crate) fn explicit_batch_from_env() -> bool {
    std::env::var("OXE_HTTP_BATCH").is_ok_and(|v| v.trim().eq_ignore_ascii_case("on"))
        || std::env::var("OXE_BATCH_MAX_SEQS")
            .is_ok_and(|v| v.trim().parse::<usize>().is_ok_and(|n| n > 1))
}

#[cfg(any(feature = "flash", test))]
fn qwen4_multi_batch(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_none_or(|v| v == "1")
}

fn eligible(gp: &GenParams) -> bool {
    (gp.fast_mode == FastMode::Strict
        || (model::engine::batch_npu_enabled() && gp.sampling.temperature == 0.0))
        // Worker initializes prompt history for repetition penalties.
        && gp.sampling.repetition_penalty == 1.0
        && !gp.ephemeral
        && !gp.token_heal && !gp.verify
        && !gp.exactness
        && !gp.snap_keep
        && gp.snap_at.is_none()
        && gp.n_predict != 0
        && gp.json_schema.is_none()
}

// Sampled speculation can consume a different RNG stream even when both
// algorithms preserve the target distribution. Keep serial replay exact.
fn compatible(gp: &GenParams, sampled_spec: bool) -> bool {
    eligible(gp) && !(sampled_spec && gp.sampling.temperature > 0.0 && gp.spec_depth != Some(0))
}

fn pop_active<E: Engine>(st: &State<E>) -> Option<PendingReq> {
    let mut req = st.batch.pop_pending()?;
    req.lease = st.enter_slot(&req.gp);
    Some(req)
}
struct PendingReq {
    lease: Option<crate::metrics::Lease>,
    hashes: Option<oxe_core::prefix_hash::Ticket>,
    prompt: Vec<Token>,
    gp: GenParams,
    queued: Instant,
    on_partial: Box<dyn FnMut(Partial) -> bool + Send>,
    done_tx: std::sync::mpsc::SyncSender<Result<GenResult, GenError>>,
}

#[derive(Default)]
struct BatchQueue {
    driver_active: bool,
    pending: VecDeque<PendingReq>,
    /// Weak cancel flags of currently queued/active batch requests (for SIGTERM `cancel_all`);
    /// entries are dropped automatically as soon as each request returns.
    cancel_flags: Vec<Weak<AtomicBool>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BatchSpec {
    Auto,
    Depths([u8; 4]),
    On,
    Off,
}

impl BatchSpec {
    fn parse(value: &str) -> Self {
        match value.trim().to_ascii_lowercase().as_str() {
            "on" => Self::On,
            "off" => Self::Off,
            curve => {
                let mut values = curve.split(',');
                let mut depths = [0; 4];
                for d in &mut depths {
                    let Some(n) = values.next().and_then(|v| v.trim().parse::<u8>().ok()) else {
                        return Self::Auto;
                    };
                    *d = n;
                }
                if values.next().is_none() {
                    Self::Depths(depths)
                } else {
                    Self::Auto
                }
            }
        }
    }

    // Copy hits cost no neural draft pass. Reserve an anchor for every
    // slot and cap the neural work separately from the packed row count.
    fn budgets(self, lanes: usize, b: usize) -> (usize, usize) {
        if self == Self::Off {
            return (0, 0);
        }
        let sam = (lanes / b)
            .saturating_sub(1)
            .min(model::engine::MAX_LANES - 1);
        let neural = match self {
            Self::Auto => sam.min(match b {
                1 => 3,
                2 | 3 => 2,
                _ => 1,
            }),
            Self::Depths(d) => sam.min(d[b.min(4) - 1] as usize),
            _ => sam,
        };
        (sam, neural)
    }
}

/// Continuous multi-slot batch coordinator attached to [`State`].
pub struct BatchCoordinator {
    hasher: Option<oxe_core::prefix_hash::PrefixHasher>,
    packed: bool,
    shared_verify: bool,
    adaptive: bool,
    #[cfg(feature = "flash")]
    qwen4: bool,
    #[cfg(all(
        feature = "flash",
        any(target_os = "linux", target_os = "macos"),
        any(target_arch = "aarch64", feature = "fitq-testkit")
    ))]
    fitq: bool,
    nano: bool,
    spec: BatchSpec,
    max_seqs: AtomicUsize,
    explicit: AtomicBool,
    pending_count: AtomicUsize,
    q: Mutex<BatchQueue>,
    arrivals: std::sync::Condvar,
    window: Duration,
    #[cfg(test)]
    pub(crate) peak_verified: AtomicUsize,
    pub(crate) peak_active: AtomicUsize,
    #[cfg(test)]
    peak_rows: AtomicUsize,
    #[cfg(test)]
    pub(crate) forked: AtomicUsize,
}

impl BatchCoordinator {
    pub fn new(max_seqs: usize) -> Self {
        Self {
            #[cfg(feature = "flash")]
            qwen4: false,
            hasher: None,
            packed: false,
            shared_verify: false,
            adaptive: false,
            #[cfg(all(
                feature = "flash",
                any(target_os = "linux", target_os = "macos"),
                any(target_arch = "aarch64", feature = "fitq-testkit")
            ))]
            fitq: false,
            nano: false,
            spec: BatchSpec::Auto,
            max_seqs: AtomicUsize::new(max_seqs.clamp(1, MAX_BATCH_SEQS)),
            explicit: AtomicBool::new(false),
            pending_count: AtomicUsize::new(0),
            q: Mutex::new(BatchQueue::default()),
            arrivals: std::sync::Condvar::new(),
            window: Duration::ZERO,
            #[cfg(test)]
            peak_verified: AtomicUsize::new(0),
            peak_active: AtomicUsize::new(0),
            #[cfg(test)]
            peak_rows: AtomicUsize::new(0),
            #[cfg(test)]
            forked: AtomicUsize::new(0),
        }
    }

    pub fn from_env() -> Self {
        let mut batch = Self::new(batch_max_seqs_from_env());
        batch
            .explicit
            .store(explicit_batch_from_env(), Ordering::Relaxed);
        batch.spec = BatchSpec::parse(&std::env::var("OXE_BATCH_SPEC").unwrap_or_default());
        let micros = std::env::var("OXE_HTTP_BATCH_US")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(0)
            .min(250);
        batch.packed = std::env::var("OXE_PACKED_PREFILL").as_deref() == Ok("1");
        batch.shared_verify = crate::adaptive_drafter::mode("OXE_SHARED_VERIFY") == "on";
        batch.adaptive = std::env::var("OXE_ADAPTIVE_BATCH").as_deref() == Ok("1");
        if batch.packed {
            batch.hasher = oxe_core::prefix_hash::PrefixHasher::new().ok();
        }
        batch.window = Duration::from_micros(micros);
        batch
    }

    #[inline]
    pub fn max_seqs(&self) -> usize {
        self.max_seqs.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn is_explicit(&self) -> bool {
        self.explicit.load(Ordering::Relaxed)
    }

    pub fn set_max_seqs(&self, n: usize) {
        let clamped = n.clamp(1, MAX_BATCH_SEQS);
        self.max_seqs.store(clamped, Ordering::Relaxed);
        self.explicit.store(clamped > 1, Ordering::Relaxed);
    }

    #[inline]
    pub fn has_pending(&self) -> bool {
        self.pending_count.load(Ordering::Acquire) > 0
    }

    /// SIGTERM: raise the cancel flag of every queued or active batched request.
    pub fn cancel_all(&self) {
        let mut q = self.q.lock().unwrap_or_else(|p| p.into_inner());
        q.cancel_flags.retain(|w| {
            if let Some(f) = w.upgrade() {
                f.store(true, Ordering::SeqCst);
                true
            } else {
                false
            }
        });
    }

    #[cfg(feature = "flash")]
    pub(crate) fn enable_qwen4<E: Engine>(&mut self, worker: &Worker<E>) {
        use qwen4_driver::BatchEngine;
        #[cfg(all(
            feature = "flash",
            any(target_os = "linux", target_os = "macos"),
            any(target_arch = "aarch64", feature = "fitq-testkit")
        ))]
        if self.is_explicit()
            && self.max_seqs() > 1
            && (&worker.engine as &dyn Any)
                .downcast_ref::<crate::fitq_engine::Native>()
                .is_some_and(BatchEngine::continuous_http)
        {
            self.fitq = true;
            self.set_max_seqs(self.max_seqs().min(4));
        }
        if self.max_seqs() > 1
            && qwen4_multi_batch(std::env::var_os("OXE_QWEN4_MULTI_BATCH").as_deref())
            && !qwen4_driver::requires_serial(worker)
            && (&worker.engine as &dyn Any)
                .downcast_ref::<crate::qwen4_engine::Qwen4Engine>()
                .is_some_and(|e| {
                    e.continuous_http()
                        && e.chat_fits(2, history_bytes(e.n_ctx(), 0).saturating_mul(2), 0)
                })
        {
            self.qwen4 = true;
            self.set_max_seqs(self.max_seqs().min(
                if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
                    16
                } else {
                    8
                },
            ));
        }
    }

    pub(crate) fn enable_nano<E: Engine>(&mut self) -> Result<(), String> {
        if std::any::TypeId::of::<E>() == std::any::TypeId::of::<crate::nemo::Nano>() {
            let limit = match std::env::var("OXE_NEMO_MAX_BATCH") {
                Err(std::env::VarError::NotPresent) => 1,
                raw => raw
                    .ok()
                    .and_then(|s| s.trim().parse::<usize>().ok())
                    .filter(|n| (1..=8).contains(n))
                    .ok_or("expected OXE_NEMO_MAX_BATCH=1..=8")?,
            };
            self.nano = limit > 1;
            self.set_max_seqs(limit.min(self.max_seqs()));
        }
        Ok(())
    }

    /// True if continuous batching should handle requests for engine type `E`.
    #[inline]
    pub fn handles_engine<E: Engine>(&self) -> bool {
        #[cfg(all(
            feature = "flash",
            any(target_os = "linux", target_os = "macos"),
            any(target_arch = "aarch64", feature = "fitq-testkit")
        ))]
        if self.fitq {
            return self.max_seqs() > 1
                && std::any::TypeId::of::<E>()
                    == std::any::TypeId::of::<crate::fitq_engine::Native>();
        }
        if self.nano {
            return self.max_seqs() > 1
                && std::any::TypeId::of::<E>() == std::any::TypeId::of::<crate::nemo::Nano>();
        }
        #[cfg(feature = "flash")]
        if self.qwen4 {
            return self.max_seqs() > 1
                && std::any::TypeId::of::<E>()
                    == std::any::TypeId::of::<crate::qwen4_engine::Qwen4Engine>();
        }
        self.max_seqs() > 1 && std::any::TypeId::of::<E>() == std::any::TypeId::of::<OxeEngine>()
    }

    #[cfg(test)]
    pub(crate) fn pending_len(&self) -> usize {
        self.pending_count.load(Ordering::Acquire)
    }

    fn pop_pending(&self) -> Option<PendingReq> {
        let mut q = self.q.lock().unwrap_or_else(|p| p.into_inner());
        let req = q.pending.pop_front()?;
        self.pending_count.store(q.pending.len(), Release);
        Some(req)
    }

    fn reap_cancelled(&self) -> bool {
        let mut q = self.q.lock().unwrap_or_else(|p| p.into_inner());
        let mut removed = false;
        while q.pending.front().is_some_and(|req| req.gp.cancelled()) {
            let req = q.pending.pop_front().unwrap();
            let _ = req.done_tx.send(Err(GenError::Cancelled));
            removed = true;
        }
        if removed {
            self.pending_count.store(q.pending.len(), Release);
        }
        removed
    }

    // Only wait after a second request exists. Anchor the deadline to its
    // enqueue time so repeated boundaries and spurious wakeups cannot extend it.
    fn coalesce(&self, capacity: usize) {
        if self.window.is_zero() || capacity < 2 {
            return;
        }
        let q = self.q.lock().unwrap_or_else(|p| p.into_inner());
        let Some(first) = q.pending.front().filter(|r| eligible(&r.gp)) else {
            return;
        };
        let left = self.window.saturating_sub(first.queued.elapsed());
        if !left.is_zero() && q.pending.len() < capacity {
            drop(
                self.arrivals
                    .wait_timeout_while(q, left, |q| q.pending.len() < capacity)
                    .unwrap_or_else(|p| p.into_inner()),
            );
        }
    }

    // Only the driver removes requests. Never skip a serial waiter, even
    // under sustained load from strict clients.
    fn next_budget(&self, ctx: usize, sampled_spec: bool) -> Option<(usize, usize)> {
        let q = self.q.lock().unwrap_or_else(|p| p.into_inner());
        let req = q
            .pending
            .front()
            .filter(|r| compatible(&r.gp, sampled_spec))?;
        Some((request_limit(req, ctx), req.gp.n_probs))
    }

    fn finish_driver_if_empty(&self) -> bool {
        let mut q = self.q.lock().unwrap_or_else(|p| p.into_inner());
        if q.pending.is_empty() {
            q.driver_active = false;
            q.cancel_flags.clear();
            self.pending_count.store(0, Release);
            true
        } else {
            self.pending_count.store(q.pending.len(), Release);
            false
        }
    }
}

use std::sync::atomic::Ordering::Release;

fn run_batch_driver<E: Engine>(st: Arc<State<E>>) {
    // Ensure `driver_active` is cleared even if something unwinds unexpectedly.
    struct DriverGuard<'a>(&'a BatchCoordinator);
    impl Drop for DriverGuard<'_> {
        fn drop(&mut self) {
            let mut q = self.0.q.lock().unwrap_or_else(|p| p.into_inner());
            if q.driver_active {
                q.driver_active = false;
                q.cancel_flags.clear();
                while let Some(r) = q.pending.pop_front() {
                    let _ = r.done_tx.send(Err(GenError::Engine(EngineError(
                        "batch driver exited unexpectedly".into(),
                    ))));
                }
                self.0.pending_count.store(0, Release);
            }
        }
    }
    let guard = DriverGuard(&st.batch);
    {
        let mut w = st.lock_worker();
        drive_oxe_batch(&st, &mut w);
    }
    // Only clear `driver_active` when `pending` is truly empty; otherwise keep driving.
    loop {
        if st.batch.finish_driver_if_empty() {
            break;
        }
        let mut w = st.lock_worker();
        drive_oxe_batch(&st, &mut w);
    }
    std::mem::forget(guard);
}

/// Submit one request through [`BatchCoordinator`] (caller already checked
/// `st.batch.handles_engine::<E>()` and `st.fair.quantum().is_none()`).
pub(crate) fn run_batched<E: Engine, F>(
    st: &Arc<State<E>>,
    prompt: Vec<Token>,
    mut gp: GenParams,
    queued: Instant,
    on_partial: F,
) -> Result<GenResult, GenError>
where
    F: FnMut(Partial) -> bool + Send + 'static,
{
    let (done_tx, done_rx) = std::sync::mpsc::sync_channel(1);
    let cancel_flag = gp
        .cancel
        .get_or_insert_with(|| Arc::new(AtomicBool::new(false)))
        .clone();
    // Unregister this request's cancel flag immediately on return or unwind so `cancel_flags`
    // stays bounded by active/queued requests even under sustained continuous traffic.
    struct CancelRegGuard<'a> {
        batch: &'a BatchCoordinator,
        flag: Arc<AtomicBool>,
    }
    impl Drop for CancelRegGuard<'_> {
        fn drop(&mut self) {
            let mut q = self.batch.q.lock().unwrap_or_else(|p| p.into_inner());
            q.cancel_flags
                .retain(|w| w.upgrade().is_some_and(|f| !Arc::ptr_eq(&f, &self.flag)));
        }
    }
    let _cancel_reg = CancelRegGuard {
        batch: &st.batch,
        flag: Arc::clone(&cancel_flag),
    };
    // Copy on ingress only. Bound the optional worker's queued input to 32 MiB.
    let hashes = st
        .batch
        .hasher
        .as_ref()
        .filter(|_| {
            gp.cache_prompt
                && gp.fast_mode == FastMode::Strict
                && (crate::cow_pool::MIN_TOKENS..=1_048_576).contains(&prompt.len())
        })
        .and_then(|h| h.submit(Arc::from(prompt.as_slice())));
    let req = PendingReq {
        lease: None,
        hashes,
        prompt,
        gp,
        queued,
        on_partial: Box::new(on_partial),
        done_tx,
    };

    let become_driver = {
        let mut q = st.batch.q.lock().unwrap_or_else(|p| p.into_inner());
        if st.shutting_down.load(std::sync::atomic::Ordering::SeqCst) {
            return Err(GenError::Cancelled);
        }
        q.cancel_flags.retain(|w| w.strong_count() > 0);
        q.cancel_flags.push(Arc::downgrade(&cancel_flag));
        q.pending.push_back(req);
        st.batch.arrivals.notify_one();
        st.batch.pending_count.store(q.pending.len(), Release);
        if q.driver_active {
            false
        } else {
            q.driver_active = true;
            true
        }
    };

    if become_driver {
        // Run the batch driver on its own lightweight thread so that if Slot 0 finishes before
        // Slot 1..B-1, Slot 0's HTTP response returns immediately without waiting for peers!
        let st_bg = Arc::clone(st);
        if std::thread::Builder::new()
            .name("oxe-batch".into())
            .spawn(move || run_batch_driver(st_bg))
            .is_err()
        {
            run_batch_driver(Arc::clone(st));
        }
    }

    done_rx.recv().unwrap_or_else(|_| {
        Err(GenError::Engine(EngineError(
            "batch request channel closed".into(),
        )))
    })
}

#[inline]
fn downcast_oxe_mut<E: Engine>(eng: &mut E) -> &mut OxeEngine {
    (eng as &mut dyn Any)
        .downcast_mut::<OxeEngine>()
        .expect("BatchCoordinator only dispatches OxeEngine")
}

#[inline]
fn ms_since(t0: Instant) -> f64 {
    t0.elapsed().as_secs_f64() * 1e3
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

fn ends_with_partial_stop(text: &str, stops: &[String]) -> bool {
    stops.iter().any(|s| {
        let sb = s.as_bytes();
        let tb = text.as_bytes();
        (1..sb.len()).any(|k| k <= tb.len() && tb.ends_with(&sb[..k]))
    })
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

/// Resolve the most conservative [`FastMode`] across all active slots in a packed batch so no
/// request ever receives more aggressive approximation than it requested (`Strict` > `Fast` > `Turbo`).
fn resolve_conservative_batch_mode(active: &[ActiveSlot]) -> FastMode {
    let mut best_cfg: Option<crate::engine::FastConfig> = None;
    for s in active {
        match s.gp.fast_mode {
            FastMode::Strict => return FastMode::Strict,
            FastMode::NearLossless(cfg) => {
                best_cfg = Some(match best_cfg {
                    None => cfg,
                    Some(prev) => crate::engine::FastConfig {
                        relax_delta: prev.relax_delta.min(cfg.relax_delta),
                        gap_lock: match (prev.gap_lock > 0.0, cfg.gap_lock > 0.0) {
                            (true, true) => prev.gap_lock.min(cfg.gap_lock),
                            (true, false) => prev.gap_lock,
                            (false, true) => cfg.gap_lock,
                            (false, false) => 0.0,
                        },
                        moe_prune_tau: prev.moe_prune_tau.min(cfg.moe_prune_tau),
                        moe_prune_tau_solo: prev.moe_prune_tau_solo.min(cfg.moe_prune_tau_solo),
                        // Zero selects the engine's tier default. A turbo
                        // override must not replace the fast default in a mixed batch.
                        moe_min_k: match (prev.moe_min_k, cfg.moe_min_k) {
                            (0, _) | (_, 0) => 0,
                            (a, b) => a.max(b),
                        },
                        moe_edge_first: prev.moe_edge_first.max(cfg.moe_edge_first),
                        moe_edge_last: prev.moe_edge_last.max(cfg.moe_edge_last),
                        qsa_top_k: match (prev.qsa_top_k, cfg.qsa_top_k) {
                            (0, _) | (_, 0) => 0,
                            (a, b) => a.max(b),
                        },
                        fattn_mid_chunks: match (prev.fattn_mid_chunks, cfg.fattn_mid_chunks) {
                            (0, _) | (_, 0) => 0,
                            (a, b) => a.max(b),
                        },
                        fast_vocab_cap: match (prev.fast_vocab_cap, cfg.fast_vocab_cap) {
                            (0, _) | (_, 0) => 0,
                            (a, b) => a.max(b),
                        },
                        loop1_cascade: prev.loop1_cascade && cfg.loop1_cascade,
                        loop1_deferred: prev.loop1_deferred && cfg.loop1_deferred,
                        npu_verify: prev.npu_verify && cfg.npu_verify,
                        turbo: prev.turbo && cfg.turbo,
                    },
                });
            }
        }
    }
    match best_cfg {
        Some(cfg) => FastMode::NearLossless(cfg),
        None => FastMode::Strict,
    }
}

#[derive(Default, Clone, Copy)]
struct Affinity {
    prefix: u64,
    routes: [u64; 4],
}

impl Affinity {
    fn new(prompt: &[Token]) -> Self {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        prompt[..prompt.len().min(64)].hash(&mut h);
        Self {
            prefix: h.finish(),
            ..Default::default()
        }
    }

    // Fixed-point Jaccard with a smaller bonus for the same prompt prefix.
    // Neither hint authorizes KV reuse or affects verify/acceptance.
    fn score(self, other: Self) -> u32 {
        let (mut common, mut union) = (0, 0);
        for (a, b) in self.routes.into_iter().zip(other.routes) {
            common += (a & b).count_ones();
            union += (a | b).count_ones();
        }
        1024 * common / union.max(1) + 256 * u32::from(self.prefix == other.prefix)
    }
}

// Fix membership for a whole round. Each slot gets one turn before any
// repeats, even with constant arrivals. Keep the primary at index zero.
fn group_round(active: &mut [ActiveSlot], width: usize) {
    if active.len() <= 16 && active.len() > 1 {
        use oxe_core::verify_forest::{group_cohorts, SlotHistogram};
        let counts: Vec<[u32; 32]> = active
            .iter()
            .map(|s| {
                // Fold each expert sketch into 16 counters. The remaining
                // bins encode prefix affinity before the first route sample.
                let mut bins = [0u32; 32];
                for mut word in s.affinity.routes {
                    while word != 0 {
                        bins[word.trailing_zeros() as usize % 16] += 1;
                        word &= word - 1;
                    }
                }
                bins[16 + (s.affinity.prefix % 16) as usize] = 1;
                bins
            })
            .collect();
        let hist: Vec<_> = counts
            .iter()
            .map(|counts| SlotHistogram { rows: 1, counts })
            .collect();
        if let Some(groups) = group_cohorts(&hist, width) {
            let mut order: Vec<_> = (0..active.len()).collect();
            for (i, id) in groups.into_iter().flatten().enumerate() {
                let j = order.iter().position(|&x| x == id).unwrap();
                order.swap(i, j);
                active.swap(i, j);
            }
            return;
        }
    }
    let mut rest = active;
    while rest.len() > width {
        let anchor = rest[0].affinity;
        for i in 1..width {
            let mut best = i;
            let mut score = anchor.score(rest[i].affinity);
            for (j, candidate) in rest.iter().enumerate().skip(i + 1) {
                let next = anchor.score(candidate.affinity);
                if next > score {
                    best = j;
                    score = next;
                }
            }
            rest.swap(i, best);
        }
        rest = &mut rest[width..];
    }
}

/// Per-sequence decode state inside [`BatchCoordinator`].
struct ActiveSlot {
    _lease: Option<crate::metrics::Lease>,
    telemetry: Option<Turn<'static>>,
    adaptive: crate::adaptive_drafter::Controller,
    ev: Option<Box<crate::ev_depth::Controller>>,
    affinity: Affinity,
    /// `None` => owns the engine's primary KV cache (Slot 0).
    /// `Some(slot)` => owns an isolated demand-paged [`OxeBatchSlot`] (Slots 1..B-1).
    extra: Option<OxeBatchSlot>,
    /// Draft state used when `extra.is_none()` (Slot 0) in multi-slot mode.
    primary_draft: OxeBatchDraft,
    tool_sam: Option<Box<crate::tool_sam::ToolSam>>,
    prompt: Vec<Token>,
    /// Reverify this continuation if the primary drafter misses on the next tick.
    sibling_hint: Option<Token>,
    /// Full token history committed in this slot's KV (`prompt + committed generated tokens`).
    all_tokens: Vec<Token>,
    gp: GenParams,
    on_partial: Box<dyn FnMut(Partial) -> bool + Send>,
    done_tx: std::sync::mpsc::SyncSender<Result<GenResult, GenError>>,
    sampler: Sampler,
    guard: Option<crate::mtp_guard::MtpGuard>,
    thinking_budget: Option<Budget>,
    forced_tool: Option<crate::forced_tool::ForcedTool>,
    dec: StreamDecoder,
    generated: String,
    n_sent: usize,
    tokens: Vec<Token>,
    probs_all: Vec<TokenProbs>,
    probs_sent: usize,
    n_decoded: usize,
    stop: StopType,
    stopping_word: String,
    truncated: bool,
    /// Last sampled token awaiting evaluation by the engine.
    pending_tok: Option<Token>,
    /// Strict per-slot taint position (`None` = 100% strict; `Some(pos)` = fast/turbo taint at `pos`).
    fast_taint_pos: Option<usize>,
    /// Timing accounting.
    queue_ms: f64,
    cache_n: usize,
    prompt_n: usize,
    prompt_ms: f64,
    sampled_n: usize,
    t_decode_start: Instant,
    draft_n: u64,
    draft_n_accepted: u64,
    resume_src: &'static str,
    resume_ms: f64,
    /// True if Slot 0's live KV is still synced with `Worker.cache`.
    cache_live_synced: bool,
}

impl ActiveSlot {
    #[inline]
    fn needs_logits(&self) -> bool {
        self.gp.sampling.temperature > 0.0
            || self.gp.sampling.adjusts_logits()
            || self.gp.n_probs > 0
            || self.thinking_budget.is_some()
            || self.forced_tool.is_some()
    }

    #[inline]
    fn greedy_spec_ok(&self) -> bool {
        self.gp.sampling.temperature == 0.0 && !self.needs_logits() && self.gp.spec_depth != Some(0)
    }

    #[inline]
    fn draft_mut(&mut self) -> &mut OxeBatchDraft {
        match self.extra.as_mut() {
            Some(ex) => &mut ex.draft,
            None => &mut self.primary_draft,
        }
    }

    #[inline]
    fn kv_pos(&self, eng: &OxeEngine) -> usize {
        match self.extra.as_ref() {
            Some(ex) => ex.pos(),
            None => eng.n_past(),
        }
    }

    fn sample_from_logits(&mut self, logits: &[f32]) -> (Token, Option<TokenProbs>, Vec<u8>, bool) {
        let forced = self
            .thinking_budget
            .as_ref()
            .and_then(|b| b.forced())
            .or_else(|| self.forced_tool.as_ref().and_then(|f| f.forced()));
        let t = match forced {
            Some(t) => t,
            None => self.sampler.sample(logits),
        };
        (t, self.probs_for(t, logits), Vec::new(), forced.is_some())
    }

    fn probs_for(&self, t: Token, logits: &[f32]) -> Option<TokenProbs> {
        (self.gp.n_probs > 0).then(|| {
            let row = self.sampler.effective_row(logits);
            let p = token_prob(row, t);
            let top = top_probs(row, self.gp.n_probs)
                .into_iter()
                .map(|(id, prob)| ProbEntry {
                    id,
                    piece: Vec::new(),
                    prob,
                })
                .collect();
            TokenProbs {
                id: t,
                piece: Vec::new(),
                prob: p,
                top,
            }
        })
    }

    /// Accept token `t` into this slot, update `StreamDecoder` / stop strings / EOG / limits,
    /// and emit a `Partial` frame when ready.
    /// Returns:
    /// - `Ok(true)`: continue generating
    /// - `Ok(false)`: finished cleanly (`StopType` set)
    /// - `Err(GenError::Cancelled)`: client disconnected or cancelled
    #[allow(clippy::too_many_arguments)]
    fn accept_token(
        &mut self,
        tok: &Tokenizer,
        t: Token,
        mut probs: Option<TokenProbs>,
        kv_pos_after_commit: usize,
        n_ctx: usize,
        repeat_watchdog: usize,
        coalesce_next: bool,
    ) -> Result<bool, GenError> {
        if let Some(budget) = self.thinking_budget.as_mut() {
            budget.accepted(t);
        }
        if let Some(ft) = self.forced_tool.as_mut() {
            ft.accepted(tok, t);
        }
        self.n_decoded += 1;
        if let Some(turn) = &mut self.telemetry {
            turn.record_decode_token();
        }
        let piece_for = |id| {
            tok.piece(
                id,
                self.gp.special || self.gp.preserved_tokens.contains(&id),
            )
        };
        if let Some(ref mut pp) = probs {
            pp.piece = piece_for(pp.id);
            for e in &mut pp.top {
                e.piece = piece_for(e.id);
            }
            self.probs_all.push(probs.unwrap());
        }
        self.sampler.accept(t);
        let is_eog = tok.is_eog(t) && !self.gp.ignore_eos;
        self.tokens.push(t);
        if let Some(tool) = &mut self.tool_sam {
            tool.commit(tok, t);
        }

        let piece = piece_for(t);
        self.generated.push_str(&self.dec.push(&piece));
        let incomplete = self.dec.has_pending();
        let mut has_next = true;
        let mut send = true;

        if !incomplete {
            if let Some((pos, w)) = find_stop_full(
                &self.generated,
                self.n_sent.min(self.generated.len()),
                &self.gp.stop,
            ) {
                self.generated.truncate(pos);
                self.stop = StopType::Word;
                self.stopping_word = w;
                has_next = false;
            } else if !is_eog
                && ends_with_partial_stop(&self.generated[self.n_sent..], &self.gp.stop)
            {
                send = false;
            }
        }
        if has_next && kv_pos_after_commit + 1 >= n_ctx {
            self.stop = StopType::Limit;
            self.truncated = true;
            has_next = false;
        }
        if has_next && is_eog {
            self.stop = StopType::Eos;
            has_next = false;
        }
        if has_next && repeat_watchdog > 0 && repeat_loop(&self.tokens, repeat_watchdog).is_some() {
            self.stop = StopType::Limit;
            has_next = false;
        }
        if has_next && self.gp.n_predict >= 0 && self.n_decoded as i64 >= self.gp.n_predict {
            self.stop = StopType::Limit;
            has_next = false;
        }

        let coalesce_more = !incomplete
            && has_next
            && send
            && self.gp.n_probs == 0
            && self.n_decoded > 1
            && !self.gp.cancelled()
            && coalesce_next;
        let flush_incomplete_end = incomplete && !has_next && self.n_sent < self.generated.len();
        if (!incomplete && !coalesce_more) || flush_incomplete_end {
            let text = if send {
                let s = self.generated[self.n_sent.min(self.generated.len())..].to_string();
                self.n_sent = self.generated.len();
                s
            } else {
                String::new()
            };
            let rows = self.probs_all[self.probs_sent..].to_vec();
            self.probs_sent = self.probs_all.len();
            let go = (self.on_partial)(Partial {
                text,
                token: t,
                n_decoded: self.n_decoded,
                probs: rows,
            });
            if !go || self.gp.cancelled() {
                return Err(GenError::Cancelled);
            }
        }
        Ok(has_next)
    }

    // Each winner commits its input row. The first mismatch or bonus
    // becomes the next anchor and has no KV row until the next step.
    fn verify_greedy(
        &mut self,
        tok: &Tokenizer,
        chain: &[Token],
        winners: &[Token],
        pos: usize,
        n_ctx: usize,
        watchdog: usize,
    ) -> (usize, SlotStep) {
        self.pending_tok = None;
        for (j, &winner) in winners.iter().enumerate() {
            let keep = j + 1;
            let matched = chain.get(keep) == Some(&winner);
            // Flush every token so a disconnect or stop inside an accepted
            // prefix has the same boundary as serial greedy streaming.
            let result = self.accept_token(tok, winner, None, pos + keep, n_ctx, watchdog, false);
            if matched && result.is_ok() {
                self.draft_n_accepted += 1;
            }
            match result {
                Ok(true) if matched => continue,
                Ok(true) => {
                    self.pending_tok = Some(winner);
                    return (keep, SlotStep::Continue);
                }
                Ok(false) => return (keep, SlotStep::Done),
                Err(_) => return (keep, SlotStep::Cancelled),
            }
        }
        unreachable!("each chain has a final target winner")
    }

    fn send_ok(self) {
        let (tx, result) = self.into_result();
        let _ = tx.send(Ok(result));
    }

    fn send_error(self, error: GenError) {
        drop(self.telemetry);
        let _ = self.done_tx.send(Err(error));
    }

    fn into_result(
        mut self,
    ) -> (
        std::sync::mpsc::SyncSender<Result<GenResult, GenError>>,
        GenResult,
    ) {
        // Match Worker::gen_end when a length cut splits a UTF-8 sequence.
        if self.stop != StopType::Word {
            self.generated.push_str(&self.dec.finish());
        }
        self.adaptive.report.publish();
        let predicted_ms = ms_since(self.t_decode_start);
        let tx = self.done_tx;
        let res = GenResult {
            text: self.generated,
            tokens: self.tokens,
            stop: self.stop,
            stopping_word: self.stopping_word,
            truncated: self.truncated,
            n_prompt: self.prompt.len(),
            n_decoded: self.n_decoded,
            timings: Timings {
                adaptive: self.adaptive.report,
                exactness_sha256: None,
                exactness_verified: None,
                cache_n: self.cache_n,
                prompt_n: self.prompt_n,
                prompt_ms: self.prompt_ms,
                prefill: self
                    .telemetry
                    .as_ref()
                    .map(|t| t.prefill)
                    .unwrap_or_default(),
                predicted_n: self.n_decoded,
                predicted_ms,
                draft_n: self.draft_n,
                draft_n_accepted: self.draft_n_accepted,
                resume_src: self.resume_src,
                resume_ms: self.resume_ms,
                preload_ms: None,
                snap_keep: self.gp.snap_keep,
                snap_pos: None,
                snap_reason: None,
                fair_yields: 0,
                fair_wait_ms: 0.0,
                queue_ms: self.queue_ms,
                render_ms: self.gp.render_ms,
                tokenize_ms: self.gp.tokenize_ms,
                restore_ms: self.resume_ms,
                ckpt_ms: 0.0,
                mode: self.gp.fast_mode.as_str(),
                json_ff_tokens: 0,
                json_ff_jumps: 0,
            },
            probs: self.probs_all,
            reasoning_tokens: 0,
        };
        if let Some(turn) = self.telemetry {
            turn.finish(&res.timings);
        }
        (tx, res)
    }
}

/// Compute the exact prefill split boundaries matching `Worker::prefill_prompt` (including
/// `w.msg_split` message boundaries and `pre_think`), ensuring 0-ULP bit-exact prefill KV and
/// Token #1 logits between `B=1` legacy (`Worker::generate`) and batched `B=1..=32`.
fn compute_prefill_splits(
    msg_split: bool,
    gp: &GenParams,
    n_cached: usize,
    n: usize,
) -> Vec<usize> {
    let mut splits = Vec::new();
    if msg_split {
        for &x in gp.msg_starts.iter().chain(gp.first_user.iter()) {
            if x > n_cached && x < n - 1 {
                splits.push(x);
            }
        }
    }
    if let Some(pt) = gp.pre_think.filter(|&x| x > n_cached && x < n - 1) {
        splits.push(pt);
    }
    splits.sort_unstable();
    splits.dedup();
    splits
}

/// Only a keyless loopback listener can use the default workspace. Keyed
/// listeners still require both authentication and an explicit workspace.
fn fork_scope(req: &PendingReq, ctx: usize) -> Option<&crate::workspace_sam::WorkspaceSamScope> {
    let gp = &req.gp;
    let scope = gp.sam_scope.as_ref()?;
    let local = scope.local_loopback && scope.key.api_key_hash == 0;
    let allowed = match gp.session.as_deref() {
        None => local && scope.key.scope_key == crate::workspace_sam::DEFAULT_SCOPE_KEY,
        Some(session) => {
            (local || scope.key.api_key_hash != 0)
            && !session.trim().is_empty()
            && session.chars().count() < 128 // HTTP truncates longer hints
            && session != crate::workspace_sam::DEFAULT_SCOPE_KEY
            && session == scope.key.scope_key
        }
    };
    (allowed
        && scope.store.is_enabled()
        && gp.fast_mode == FastMode::Strict
        && eligible(gp)
        && gp.cache_prompt
        && !gp.cancelled()
        && !req.prompt.is_empty()
        && req.prompt.len() < ctx)
        .then_some(scope)
}

/// Each tuple records the actual call boundary and whether it computes final
/// logits. A common token alone never justifies subdividing a kernel call.
pub(crate) fn prefill_plan(
    mut pos: usize,
    splits: &[usize],
    n: usize,
    step: usize,
) -> impl Iterator<Item = (usize, bool)> + '_ {
    splits.iter().copied().chain([n]).flat_map(move |end| {
        let start = pos;
        pos = end;
        (start..end).step_by(step).map(move |i| {
            let next = i.saturating_add(step).min(end);
            (next, next == n)
        })
    })
}

// Allow for slot-local SAM states, transitions, token history and allocator
// growth in addition to the engine KV and fixed sampler/draft scratch.
fn history_bytes(tokens: usize, probs: usize) -> usize {
    // Include retained probability rows and pieces for logprob requests.
    tokens.saturating_mul(512usize.saturating_add(probs.saturating_mul(128)))
}

fn fits(free: Option<usize>, ctx: usize, reserved: usize, needed: usize) -> bool {
    crate::cow_pool::require(free, &[crate::cow_pool::reserve(ctx), reserved, needed]).is_ok()
}

fn fork_fits(
    oxe: &OxeEngine,
    free: Option<usize>,
    lanes: usize,
    prefix: usize,
    longest: usize,
    probs: usize,
) -> bool {
    let resident = |n| crate::cow_pool::resident(oxe.core_engine(), n);
    let need = resident(prefix)
        .saturating_add(lanes.saturating_mul(resident(longest.saturating_sub(prefix))));
    fits(
        free,
        oxe.n_ctx(),
        need,
        oxe.additional_scratch_bytes(lanes)
            .saturating_add(lanes.saturating_mul(history_bytes(longest, probs))),
    )
}

fn request_limit(r: &PendingReq, ctx: usize) -> usize {
    r.prompt
        .len()
        .saturating_add(usize::try_from(r.gp.n_predict).unwrap_or(ctx))
        .min(ctx)
}

fn cow_request<'a>(
    oxe: &OxeEngine,
    req: &'a PendingReq,
    ubatch: usize,
    strict_tail: bool,
    splits: &'a [usize],
) -> Option<crate::cow_pool::Request<'a>> {
    if req.prompt.len() < crate::cow_pool::MIN_TOKENS
        || oxe.cow_pool.limit == 0
        || !oxe.can_fork(ubatch)
    {
        return None;
    }
    Some(crate::cow_pool::Request {
        scope: fork_scope(req, oxe.n_ctx())?,
        hashes: req.hashes.as_deref(),
        tokens: &req.prompt,
        ubatch,
        strict_tail,
        splits,
    })
}

fn cold_splits(msg_split: bool, strict_tail: bool, req: &PendingReq) -> Vec<usize> {
    let n = req.prompt.len();
    let mut splits = compute_prefill_splits(msg_split, &req.gp, 0, n);
    if strict_tail && n > 1 {
        splits.push(n - 1);
    }
    splits
}

fn http_splits<E: Engine>(w: &Worker<E>, req: &PendingReq) -> Vec<usize> {
    let splits = cold_splits(w.msg_split, w.strict_t1_tail, req);
    // A peer starts at zero even when the primary is mid-decode. Apply
    // the same resident anchor rule as Worker::generate to both graphs.
    #[cfg(all(feature = "flash", target_os = "macos", target_arch = "aarch64"))]
    if let Some(e) = (&w.engine as &dyn Any)
        .downcast_ref::<crate::qwen4_engine::Qwen4Engine>()
        .filter(|e| !w.strict_t1_tail && e.cold_resident_prompt(req.prompt.len()))
    {
        let mut splits = splits;
        let anchor = req
            .gp
            .first_user
            .filter(|&p| w.msg_split && e.cold_resident_prompt(p));
        splits.retain(|&p| anchor.is_some_and(|start| p >= start));
        return splits;
    }
    splits
}

#[derive(Default)]
struct ForkGroup {
    serial: bool,
    longest: usize,
    max_probs: usize,
    max_seqs: usize,
    plan: Option<(usize, usize)>,
    ready: Vec<(PendingReq, OxeBatchSlot)>,
    logits: Vec<f32>,
}

#[cfg(test)]
thread_local! {
    // Deterministically disconnect between KV capture and copying logits.
    static CANCEL_DURING_FORK: std::cell::Cell<bool> = const {std::cell::Cell::new(false)};
}

impl ForkGroup {
    // The driver is the only consumer. Inspect the FIFO once, then leave it
    // untouched until capture succeeds. A failure follows ordinary admission.
    fn boundary<E: Engine>(
        &mut self,
        st: &State<E>,
        w: &mut Worker<E>,
        req: &PendingReq,
        end: usize,
        logits: Option<&[f32]>,
        cow: Option<&crate::cow_pool::Request<'_>>,
    ) {
        if self.plan.is_none() && st.batch.has_pending() {
            self.plan = Some((0, 0));
            let ctx = w.engine.n_ctx();
            let Some(scope) = fork_scope(req, ctx) else {
                return;
            };
            if w.strict_t1_tail
                || w.cache.strict_taint_pos().is_some()
                || !downcast_oxe_mut(&mut w.engine).can_fork(w.ubatch)
            {
                return;
            }
            let step = w
                .ubatch
                .max(1)
                .saturating_mul(crate::generate::CANCEL_UBATCHES.max(1));
            let n = req.prompt.len();
            let splits = compute_prefill_splits(w.msg_split, &req.gp, 0, n);
            st.batch.coalesce(self.max_seqs.saturating_sub(1));
            let q = st.batch.q.lock().unwrap_or_else(|p| p.into_inner());
            let mut common = n;
            self.longest = request_limit(req, ctx);
            self.max_probs = req.gp.n_probs;
            let mut count = 0;
            for peer in q.pending.iter().take(self.max_seqs.saturating_sub(1)) {
                if !compatible(&peer.gp, w.mtp_sampled && w.engine.spec_max_depth() > 0) {
                    break;
                }
                let Some(other) = fork_scope(peer, ctx) else {
                    break;
                };
                if scope.key != other.key || !Arc::ptr_eq(&scope.store, &other.store) {
                    break;
                }
                let m = peer.prompt.len();
                let ps = compute_prefill_splits(w.msg_split, &peer.gp, 0, m);
                let mut prefix = 0;
                for (a, b) in prefill_plan(0, &splits, n, step).zip(prefill_plan(0, &ps, m, step)) {
                    if a != b || a.0 > common || req.prompt[prefix..a.0] != peer.prompt[prefix..a.0]
                    {
                        break;
                    }
                    prefix = a.0;
                }
                if prefix < end
                    || peer.prompt[prefix..]
                        .iter()
                        .any(|&t| t as usize >= w.engine.n_vocab())
                {
                    break;
                }
                self.longest = self.longest.max(request_limit(peer, ctx));
                self.max_probs = self.max_probs.max(peer.gp.n_probs);
                common = prefix;
                count += 1;
            }
            self.plan = Some((common, count));
        }
        let Some((at, count)) = self.plan else { return };
        if count == 0 || at != end || w.engine.n_past() != end {
            return;
        }
        let oxe = downcast_oxe_mut(&mut w.engine);
        // Trim the FIFO group before creating any mappings. Leave the tail queued.
        let free = crate::cow_pool::headroom().map(|f| {
            if st.batch.adaptive {
                f.min(adaptive::free())
            } else {
                f
            }
        });
        let Some(count) = (1..=count).rev().find(|&n| {
            oxe.can_fork(w.ubatch) && fork_fits(oxe, free, n + 1, at, self.longest, self.max_probs)
        }) else {
            // DFlash2 has no forkable draft state. Admit peers with
            // independent target KV instead of serializing the whole queue.
            self.serial = oxe.can_fork(w.ubatch);
            return;
        };
        let pooled = cow
            .filter(|_| {
                count < crate::cow_pool::POOL_FOLLOWERS
                    && at >= crate::cow_pool::MIN_TOKENS
                    && !req.gp.cancelled()
            })
            .and_then(|key| {
                let growth =
                    crate::cow_pool::resident(oxe.core_engine(), self.longest.saturating_sub(at))
                        .saturating_mul(count + 1);
                oxe.capture_cow(key, logits, growth);
                oxe.cow_pool.followers(key, at, count).map(|views| {
                    views
                        .into_iter()
                        .map(|kv| OxeBatchSlot {
                            kv,
                            draft: OxeBatchDraft::new(),
                        })
                        .collect()
                })
            });
        let Some(slots) = pooled.or_else(|| oxe.fork_batch(count)) else {
            return;
        };
        #[cfg(test)]
        if CANCEL_DURING_FORK.replace(false) {
            req.gp.cancel.as_ref().unwrap().store(true, Release);
        }
        if let Some(lg) = logits {
            self.logits.extend_from_slice(lg);
        }
        #[cfg(test)]
        st.batch.forked.fetch_add(slots.len(), Ordering::Relaxed);
        for slot in slots {
            self.ready
                .push((pop_active(st).expect("sole batch consumer"), slot));
        }
    }
}

fn recycle(slot_pool: &mut Vec<OxeBatchSlot>, mut slot: OxeBatchSlot) {
    // Unmap private views directly. Zeroing them would COW the whole prefix.
    if !slot.kv.shares_prefix() {
        slot.release_pages();
        slot_pool.push(slot);
    }
}

fn start_slot<E: Engine>(
    w: &Worker<E>,
    req: PendingReq,
    timings: Timings,
    scoped: bool,
    mut telemetry: Option<Turn<'static>>,
) -> ActiveSlot {
    let n = req.prompt.len();
    let n_ctx = w.engine.n_ctx();
    let Timings {
        queue_ms,
        prompt_n,
        prompt_ms,
        cache_n,
        resume_src,
        resume_ms,
        ..
    } = timings;
    let thinking_budget = match (req.gp.thinking_budget, req.gp.thinking_markers.clone()) {
        (Some(lim), Some(m)) => {
            let room = if req.gp.n_predict >= 0 {
                (req.gp.n_predict as usize).min(n_ctx.saturating_sub(n))
            } else {
                n_ctx.saturating_sub(n)
            };
            Some(Budget::new(m, lim, room))
        }
        _ => None,
    };
    let forced_tool = req
        .gp
        .forced_tool
        .clone()
        .map(crate::forced_tool::ForcedTool::new);
    let sampler = Sampler::new(req.gp.sampling.clone());
    let fast_taint_pos = req.gp.fast_mode.is_fast().then_some(n);
    if let Some(turn) = &mut telemetry {
        turn.finish_prefill(prompt_ms, true);
    }
    ActiveSlot {
        telemetry,
        adaptive: crate::adaptive_drafter::Controller::new(
            w.adaptive_mode,
            w.engine.adaptive_min_width(),
        ),
        ev: crate::ev_depth::Controller::for_request(
            &w.engine,
            &req.gp,
            w.spec_table.is_some(),
            false,
        ),
        extra: None,
        primary_draft: OxeBatchDraft::new(),
        tool_sam: None,
        sibling_hint: None,
        all_tokens: req.prompt.clone(),
        affinity: Affinity::new(&req.prompt),
        prompt: req.prompt,
        gp: req.gp,
        _lease: req.lease,
        on_partial: req.on_partial,
        done_tx: req.done_tx,
        sampler,
        guard: w.mtp_guard.clone(),
        thinking_budget,
        forced_tool,
        dec: StreamDecoder::default(),
        generated: String::new(),
        n_sent: 0,
        tokens: Vec::new(),
        probs_all: Vec::new(),
        probs_sent: 0,
        n_decoded: 0,
        stop: StopType::None,
        stopping_word: String::new(),
        truncated: false,
        pending_tok: None,
        fast_taint_pos,
        queue_ms,
        cache_n,
        prompt_n,
        prompt_ms,
        sampled_n: 0,
        t_decode_start: Instant::now(),
        draft_n: 0,
        draft_n_accepted: 0,
        resume_src,
        resume_ms,
        cache_live_synced: !scoped,
    }
}

/// Prefill Slot 0 (primary KV) with `PrefixCache` reuse when enabled and clean.
fn admit_primary_slot<E: Engine>(
    st: &State<E>,
    w: &mut Worker<E>,
    mut req: PendingReq,
    forks: &mut ForkGroup,
) -> Result<Option<ActiveSlot>, ()> {
    if req.gp.cancelled() {
        let _ = req.done_tx.send(Err(GenError::Cancelled));
        return Ok(None);
    }
    let queue_ms = ms_since(req.queued);
    req.gp.queue_ms = queue_ms;
    let n_ctx = w.engine.n_ctx();
    let n = req.prompt.len();
    if n == 0 {
        let _ = req
            .done_tx
            .send(Err(GenError::Engine(EngineError("empty prompt".into()))));
        return Ok(None);
    }
    if n >= n_ctx {
        let _ = req.done_tx.send(Err(GenError::ExceedContext(n, n_ctx)));
        return Ok(None);
    }

    if let Err(e) = w
        .cache
        .prepare_mode(&mut w.engine, req.gp.fast_mode)
        .and_then(|()| w.admit_elastic(n, req.gp.n_predict))
    {
        let _ = req.done_tx.send(Err(GenError::Engine(e)));
        return Ok(None);
    }
    let t0 = Instant::now();
    let mut telemetry = Turn::start(n, t0, &req.gp);
    let reuse = taint_reuse(req.gp.fast_mode);
    let mut cache_n = 0usize;
    let mut resume_src = "cold";
    let mut resume_ms = 0.0f64;

    w.engine.set_cancel(req.gp.cancel.clone());
    w.engine.set_fast_mode(FastMode::Strict);
    w.engine.set_sam_scope(req.gp.sam_scope.clone());

    let fold_tail = !w.strict_t1_tail;
    let untainted = w.cache.strict_taint_pos().is_none();
    let plan = http_splits(w, &req);
    let cow = (&w.engine as &dyn Any)
        .downcast_ref::<OxeEngine>()
        .and_then(|oxe| cow_request(oxe, &req, w.ubatch, w.strict_t1_tail, &plan));
    // A keyed or named workspace must stay out of the unkeyed live cache
    // even for short prompts and when pool retention is disabled.
    let scoped = cow.is_some()
        || req
            .gp
            .sam_scope
            .as_ref()
            .is_some_and(|scope| !scope.local_loopback || req.gp.session.is_some());
    let logits_res: Result<Vec<f32>, GenError> = (|| {
        if let Some(key) = &cow {
            // The legacy live/parked cache has no tenant or call-plan key. Never
            // use it as a fallback for a scoped miss, or publish this view there.
            let t_res = Instant::now();
            let oxe = downcast_oxe_mut(&mut w.engine);
            let growth = crate::cow_pool::resident(oxe.core_engine(), request_limit(&req, n_ctx));
            if let Some((kv, lg)) = oxe.checkout_cow(key, growth) {
                cache_n = kv.pos();
                oxe.adopt_cow(kv);
                w.cache.adopt(&req.prompt[..cache_n], true);
                resume_src = "cow";
                resume_ms = ms_since(t_res);
                if cache_n == n {
                    return Ok(lg.to_vec());
                }
            } else {
                w.cache.reset(&mut w.engine);
            }
        } else if !scoped && req.gp.cache_prompt && !req.gp.ephemeral {
            let t_res = Instant::now();
            if fold_tail {
                if let Some(lg) =
                    w.cache
                        .try_exact_prompt_repeat_with_taint(&mut w.engine, &req.prompt, reuse)?
                {
                    cache_n = n;
                    resume_src = if w.cache.last_src == "live" {
                        "live"
                    } else {
                        "ram"
                    };
                    resume_ms = ms_since(t_res);
                    return Ok(lg);
                }
            }
            cache_n = w
                .cache
                .prepare_with_taint(&mut w.engine, &req.prompt, fold_tail, reuse)?;
            resume_ms = ms_since(t_res);
            resume_src = if cache_n == 0 {
                "cold"
            } else if w.cache.last_src == "live" {
                "live"
            } else {
                "ram"
            };
        } else {
            w.cache.reset(&mut w.engine);
        }

        telemetry.set_cached(cache_n);
        let step = w
            .ubatch
            .max(1)
            .saturating_mul(crate::generate::CANCEL_UBATCHES.max(1));
        let splits = &plan[plan.partition_point(|&end| end <= cache_n)..];
        let last_quiet = cow.as_ref().and_then(|_| {
            prefill_plan(0, &plan, n, step)
                .filter(|c| !c.1)
                .last()
                .map(|c| c.0)
        });
        // A pool checkout has already verified the call grid up to cache_n.
        // The queued cohort may share more messages beyond that image.
        let can_plan = untainted && (cache_n == 0 || cow.is_some()) && w.engine.n_past() == cache_n;
        let mut pos = cache_n;
        let plan_steps: Vec<(usize, bool)> = prefill_plan(cache_n, splits, n, step).collect();
        let mut pacer = sched::thermal::PrefillPacer::default();
        for (idx, &(end, last)) in plan_steps.iter().enumerate() {
            pacer.before_chunk(|| req.gp.cancelled());
            telemetry.prefill.pause_ns += pacer.take_pause_ns();
            if req.gp.cancelled() {
                w.engine.clear_prefill_lookahead();
                return Err(GenError::Cancelled);
            }
            let seg = &req.prompt[pos..end];
            if !last {
                if let Some(&(next_end, _)) = plan_steps.get(idx + 1) {
                    w.engine
                        .hint_next_prefill_chunk(seg, &req.prompt[end..next_end]);
                }
            }
            let lg = if last {
                match w.engine.prefill(seg) {
                    Ok(l) => Some(l.to_vec()),
                    Err(e) => {
                        w.engine.clear_prefill_lookahead();
                        return Err(e.into());
                    }
                }
            } else {
                if let Err(e) = w.engine.prefill_quiet(seg) {
                    w.engine.clear_prefill_lookahead();
                    return Err(e.into());
                }
                None
            };
            w.cache.appended(seg);
            telemetry
                .prefill
                .chunk(w.engine.prefill_team_width(seg.len(), 0));
            telemetry.note_prefill(end);
            if w.engine.hot_enabled()
                && !scoped
                && req.gp.cache_prompt
                && !req.gp.ephemeral
                && w.cache.strict_taint_pos().is_none()
                && (last || req.gp.hot_boundary(end))
            {
                w.engine.capture_hot()?;
            }
            if can_plan && forks.max_seqs > 1 {
                forks.boundary(st, w, &req, end, lg.as_deref(), cow.as_ref());
            }
            // Capture complete prompts and natural divergence points. Avoid
            // quadratic copies of every intermediate chunk on long contexts.
            if let Some(key) = &cow {
                // Recapturing a private suffix replaces the live mapping
                // and breaks group_by_image for the shared prefix.
                if forks.ready.is_empty()
                    && !req.gp.cancelled()
                    && untainted
                    && w.cache.strict_taint_pos().is_none()
                    && (last
                        || Some(end) == last_quiet
                        || Some(&end) == plan.last()
                        || Some(end) == req.gp.first_user
                        || Some(&end) == req.gp.msg_starts.last()
                        || end.is_power_of_two()
                        || forks.plan.is_some_and(|(at, _)| at == end))
                {
                    let oxe = downcast_oxe_mut(&mut w.engine);
                    let growth = crate::cow_pool::resident(
                        oxe.core_engine(),
                        request_limit(&req, n_ctx) - end,
                    );
                    oxe.capture_cow(key, lg.as_deref(), growth);
                }
            }
            if let Some(lg) = lg {
                w.cache.prompt_len = n;
                if n - splits.last().copied().unwrap_or(cache_n) < 2 {
                    w.cache.clean = false;
                }
                if !scoped && w.cache.strict_taint_pos().is_none() {
                    w.cache.record_last_prompt(&req.prompt, &lg);
                }
                return Ok(lg);
            }
            pos = end;
        }
        unreachable!()
    })();

    let logits = match logits_res {
        Ok(lg) => lg,
        Err(e) => {
            w.engine.set_cancel(None);
            w.engine.set_sam_scope(None);
            w.cache.reset(&mut w.engine);
            drop(telemetry);
            let _ = req.done_tx.send(Err(e));
            return Ok(None);
        }
    };
    let prompt_ms = ms_since(t0);
    if req.gp.cancelled() {
        w.engine.set_cancel(None);
        w.engine.set_sam_scope(None);
        w.cache.reset(&mut w.engine);
        drop(telemetry);
        let _ = req.done_tx.send(Err(GenError::Cancelled));
        return Ok(None);
    }
    telemetry.set_cached(cache_n);
    let prompt_n = n.saturating_sub(cache_n);

    // Honor prefill-only (`n_predict == 0`) requests cleanly before sampling Token #1.
    if req.gp.n_predict == 0 {
        w.engine.set_cancel(None);
        w.engine.set_sam_scope(None);
        let res = GenResult {
            text: String::new(),
            tokens: Vec::new(),
            stop: StopType::Limit,
            stopping_word: String::new(),
            truncated: false,
            n_prompt: n,
            n_decoded: 0,
            timings: Timings {
                cache_n,
                prompt_n,
                prompt_ms,
                prefill: telemetry.prefill,
                predicted_n: 0,
                predicted_ms: 0.0,
                resume_src,
                resume_ms,
                queue_ms,
                render_ms: req.gp.render_ms,
                tokenize_ms: req.gp.tokenize_ms,
                mode: req.gp.fast_mode.as_str(),
                ..Timings::default()
            },
            probs: Vec::new(),
            reasoning_tokens: 0,
        };
        telemetry.finish(&res.timings);
        let _ = req.done_tx.send(Ok(res));
        return Ok(None);
    }

    let mut slot = start_slot(
        w,
        req,
        Timings {
            queue_ms,
            prompt_n,
            prompt_ms,
            cache_n,
            resume_src,
            resume_ms,
            ..Default::default()
        },
        scoped,
        Some(telemetry),
    );

    // Sample and emit Token #1 directly from the exact prefill logits.
    #[cfg(test)]
    if let Some(trace) = &mut w.trace_logits {
        trace.push(logits.clone());
    }
    let (t1, p1, _, _) = slot.sample_from_logits(&logits);
    match slot.accept_token(&st.tok, t1, p1, n, n_ctx, w.repeat_watchdog, false) {
        Ok(true) => {
            slot.pending_tok = Some(t1);
            Ok(Some(slot))
        }
        Ok(false) => {
            w.engine.set_cancel(None);
            w.engine.set_sam_scope(None);
            if scoped {
                w.cache.reset(&mut w.engine);
            }
            slot.send_ok();
            Ok(None)
        }
        Err(e) => {
            w.engine.set_cancel(None);
            w.engine.set_sam_scope(None);
            if scoped {
                w.cache.reset(&mut w.engine);
            }
            slot.send_error(e);
            Ok(None)
        }
    }
}

/// Prefill an extra concurrent request (`Slot 1..B-1`) into an isolated [`OxeBatchSlot`].
fn admit_extra_slot<E: Engine>(
    st: &State<E>,
    w: &mut Worker<E>,
    mut req: PendingReq,
    slot_pool: &mut Vec<OxeBatchSlot>,
    capture_dspark_kv: bool,
    reserved: usize,
    fork: Option<packed::Resume<'_>>,
) -> Option<ActiveSlot> {
    if req.gp.cancelled() {
        if let Some(resume) = fork {
            recycle(slot_pool, resume.slot);
        }
        let _ = req.done_tx.send(Err(GenError::Cancelled));
        return None;
    }
    let t0 = fork.as_ref().map_or_else(Instant::now, |f| f.start);
    let queue_ms = t0.saturating_duration_since(req.queued).as_secs_f64() * 1000.;
    req.gp.queue_ms = queue_ms;
    let n_ctx = w.engine.n_ctx();
    let n = req.prompt.len();
    if n == 0 {
        let _ = req
            .done_tx
            .send(Err(GenError::Engine(EngineError("empty prompt".into()))));
        return None;
    }
    if n >= n_ctx {
        let _ = req.done_tx.send(Err(GenError::ExceedContext(n, n_ctx)));
        return None;
    }

    let strict_t1_tail = w.strict_t1_tail;
    let oxe = downcast_oxe_mut(&mut w.engine);

    let mut telemetry = Turn::start(n, t0, &req.gp);
    let splits = cold_splits(w.msg_split, strict_t1_tail, &req);
    let key = cow_request(oxe, &req, w.ubatch, strict_t1_tail, &splits);
    let pooled = key.as_ref().filter(|_| fork.is_none()).and_then(|key| {
        let growth = crate::cow_pool::resident(oxe.core_engine(), request_limit(&req, n_ctx));
        oxe.join_cow(key, growth.saturating_add(reserved))
    });
    let resume_ms = ms_since(t0);
    let from_pool = pooled.is_some();
    let forked = fork.is_some() || from_pool;
    let matched = fork.as_ref().map(|f| f.matched);
    let (mut extra, shared_logits) = if let Some(pair) = fork {
        (pair.slot, pair.logits)
    } else if let Some((kv, ref logits)) = pooled {
        (
            OxeBatchSlot {
                kv,
                draft: OxeBatchDraft::new(),
            },
            logits.as_ref(),
        )
    } else {
        (
            match slot_pool.pop() {
                Some(mut s) => {
                    s.reset();
                    s
                }
                None => match oxe.alloc_batch_slot() {
                    Ok(s) => s,
                    Err(e) => {
                        drop(telemetry);
                        let _ = req.done_tx.send(Err(GenError::Engine(e)));
                        return None;
                    }
                },
            },
            &[] as &[f32],
        )
    };
    let shared = matched.unwrap_or_else(|| extra.pos());
    telemetry.set_cached(shared);

    let result = if matched == Some(0) {
        oxe.packed_cold_final(&mut extra, &req.prompt)
            .map_err(GenError::Engine)
            .inspect(|_| telemetry.note_prefill(n))
    } else if forked {
        oxe.set_fast_mode(FastMode::Strict);
        oxe.finish_fork(
            &mut extra,
            &req.prompt,
            &splits,
            shared_logits,
            &req.gp,
            |end| telemetry.note_prefill(end),
        )
    } else {
        oxe.prefill_batch_slot(
            &mut extra,
            &req.prompt,
            &splits,
            strict_t1_tail,
            capture_dspark_kv,
            (req.gp.cancel.as_deref(), |end| telemetry.note_prefill(end)),
        )
    };
    let logits = match result {
        Ok(lg) => lg,
        Err(e) => {
            recycle(slot_pool, extra);
            drop(telemetry);
            let _ = req.done_tx.send(Err(e));
            return None;
        }
    };
    if let Some(key) = key.filter(|_| (!forked || shared == 0) && !req.gp.cancelled()) {
        let growth = crate::cow_pool::resident(oxe.core_engine(), request_limit(&req, n_ctx) - n);
        oxe.capture_extra_cow(
            &mut extra.kv,
            &key,
            &logits,
            growth.saturating_add(reserved),
        );
    }
    let prompt_ms = ms_since(t0);

    // Handle prefill-only (`max_tokens: 0`) cleanly even when admitted concurrently.
    if req.gp.n_predict == 0 {
        recycle(slot_pool, extra);
        let res = GenResult {
            text: String::new(),
            tokens: Vec::new(),
            stop: StopType::Limit,
            stopping_word: String::new(),
            truncated: false,
            n_prompt: n,
            n_decoded: 0,
            timings: Timings {
                cache_n: shared,
                prompt_n: n - shared,
                prompt_ms,
                predicted_n: 0,
                predicted_ms: 0.0,
                resume_src: if from_pool {
                    "cow"
                } else if forked && shared > 0 {
                    "fork"
                } else {
                    "cold"
                },
                resume_ms: if from_pool { resume_ms } else { 0.0 },
                queue_ms,
                render_ms: req.gp.render_ms,
                tokenize_ms: req.gp.tokenize_ms,
                mode: req.gp.fast_mode.as_str(),
                ..Timings::default()
            },
            probs: Vec::new(),
            reasoning_tokens: 0,
        };
        telemetry.finish(&res.timings);
        let _ = req.done_tx.send(Ok(res));
        return None;
    }

    let thinking_budget = match (req.gp.thinking_budget, req.gp.thinking_markers.clone()) {
        (Some(lim), Some(m)) => {
            let room = if req.gp.n_predict >= 0 {
                (req.gp.n_predict as usize).min(n_ctx.saturating_sub(n))
            } else {
                n_ctx.saturating_sub(n)
            };
            Some(Budget::new(m, lim, room))
        }
        _ => None,
    };
    let forced_tool = req
        .gp
        .forced_tool
        .clone()
        .map(crate::forced_tool::ForcedTool::new);
    let sampler = Sampler::new(req.gp.sampling.clone());
    let fast_taint_pos = req.gp.fast_mode.is_fast().then_some(n);
    telemetry.finish_prefill(prompt_ms, true);
    let mut slot = ActiveSlot {
        telemetry: Some(telemetry),
        adaptive: crate::adaptive_drafter::Controller::new(
            w.adaptive_mode,
            w.engine.adaptive_min_width(),
        ),
        ev: crate::ev_depth::Controller::for_request(
            &w.engine,
            &req.gp,
            w.spec_table.is_some(),
            false,
        ),
        extra: Some(extra),
        primary_draft: OxeBatchDraft::new(),
        tool_sam: None,
        sibling_hint: None,
        all_tokens: req.prompt.clone(),
        affinity: Affinity::new(&req.prompt),
        prompt: req.prompt,
        gp: req.gp,
        _lease: req.lease,
        on_partial: req.on_partial,
        done_tx: req.done_tx,
        sampler,
        guard: w.mtp_guard.clone(),
        thinking_budget,
        forced_tool,
        dec: StreamDecoder::default(),
        generated: String::new(),
        n_sent: 0,
        tokens: Vec::new(),
        probs_all: Vec::new(),
        probs_sent: 0,
        n_decoded: 0,
        stop: StopType::None,
        stopping_word: String::new(),
        truncated: false,
        pending_tok: None,
        fast_taint_pos,
        queue_ms,
        cache_n: shared,
        prompt_n: n - shared,
        prompt_ms,
        sampled_n: 0,
        t_decode_start: Instant::now(),
        draft_n: 0,
        draft_n_accepted: 0,
        resume_src: if from_pool {
            "cow"
        } else if forked && shared > 0 {
            "fork"
        } else {
            "cold"
        },
        resume_ms: if from_pool { resume_ms } else { 0.0 },
        cache_live_synced: false,
    };

    if let Some(trace) = &mut w.trace_logits {
        trace.push(logits.clone());
    }
    let (t1, p1, _, _) = slot.sample_from_logits(&logits);
    match slot.accept_token(&st.tok, t1, p1, n, n_ctx, w.repeat_watchdog, false) {
        Ok(true) => {
            slot.pending_tok = Some(t1);
            Some(slot)
        }
        Ok(false) => {
            if let Some(ex) = slot.extra.take() {
                recycle(slot_pool, ex);
            }
            slot.send_ok();
            None
        }
        Err(e) => {
            if let Some(ex) = slot.extra.take() {
                recycle(slot_pool, ex);
            }
            slot.send_error(e);
            None
        }
    }
}

#[path = "quantum.rs"]
pub(crate) mod quantum;

#[path = "qwen4_driver.rs"]
pub(crate) mod qwen4_driver;

/// Main continuous batching loop executed while holding `Worker<E>` for `OxeEngine`.
fn drive_oxe_batch<E: Engine>(st: &Arc<State<E>>, w: &mut Worker<E>) {
    let _qos = sched::CpuDmaLatencyGuard::acquire(sched::CpuDmaLatencyGuard::DEFAULT_US);
    #[cfg(all(
        feature = "flash",
        any(target_os = "linux", target_os = "macos"),
        any(target_arch = "aarch64", feature = "fitq-testkit")
    ))]
    if st.batch.fitq {
        use crate::fitq_engine::Native;
        let state = (st.as_ref() as &dyn Any)
            .downcast_ref::<State<Native>>()
            .expect("FITQ batch state");
        let worker = (w as &mut dyn Any)
            .downcast_mut::<Worker<Native>>()
            .expect("FITQ batch worker");
        return qwen4_driver::drive(state, worker);
    }
    if st.batch.nano {
        use crate::nemo::Nano;
        let state = (st.as_ref() as &dyn Any)
            .downcast_ref::<State<Nano>>()
            .expect("Nano batch state");
        let worker = (w as &mut dyn Any)
            .downcast_mut::<Worker<Nano>>()
            .expect("Nano batch worker");
        return qwen4_driver::drive(state, worker);
    }
    #[cfg(feature = "flash")]
    if st.batch.qwen4 {
        use crate::qwen4_engine::Qwen4Engine;
        let state = (st.as_ref() as &dyn Any)
            .downcast_ref::<State<Qwen4Engine>>()
            .expect("Qwen4 batch state");
        let worker = (w as &mut dyn Any)
            .downcast_mut::<Worker<Qwen4Engine>>()
            .expect("Qwen4 batch worker");
        return qwen4_driver::drive(state, worker);
    }
    let (supports_ms, engine_max_lanes) = {
        let oxe = downcast_oxe_mut(&mut w.engine);
        (
            oxe.supports_multi_slot() && oxe.can_batch(w.ubatch),
            oxe.multi_slot_max_lanes(),
        )
    };
    let max_seqs = st.batch.max_seqs().clamp(1, MAX_BATCH_SEQS);
    let lanes = engine_max_lanes;
    let worker_persistence_active =
        w.states.is_some() || w.store.is_some() || w.sessions.is_some() || w.ledger.is_some();
    let sampled_spec = w.mtp_sampled && w.engine.spec_max_depth() > 0;
    // The grouped prefill policy can change the serial call grid.
    let custom_grid = model::engine::pf_group() == 0 && model::engine::pf_group_thresholds().1 != 0;
    if !supports_ms || max_seqs <= 1 || worker_persistence_active || custom_grid {
        while let Some(mut req) = pop_active(st) {
            if req.gp.cancelled() {
                let _ = req.done_tx.send(Err(GenError::Cancelled));
                continue;
            }
            req.gp.queue_ms = ms_since(req.queued);
            let res = w.generate(&st.tok, &req.prompt, &req.gp, &mut *req.on_partial);
            let _ = req.done_tx.send(res);
        }
        return;
    }

    let n_ctx = w.engine.n_ctx();
    let repeat_watchdog = w.repeat_watchdog;
    let mut slot_pool: Vec<OxeBatchSlot> = Vec::with_capacity(max_seqs - 1);
    let mut active: Vec<ActiveSlot> = Vec::with_capacity(max_seqs);
    // Keep decode controls across consecutive B=1 steps. Re-select only
    // after admission or after restoring a survivor from a packed batch.
    let guard = crate::generate::DecodeGuard(w);
    let w = &mut *guard.0;
    let mut single_selected = false;
    let mut in_multi_slot_mode = false;
    let mut serial = false;
    let mut peak_rows = 0;
    let mut peak_slots = 0;
    let spec = if downcast_oxe_mut(&mut w.engine)
        .core_engine()
        .recurrent_lens()
        == (0, 0)
    {
        st.batch.spec
    } else {
        BatchSpec::Off
    };
    let mut draft_buf: Vec<u32> = Vec::with_capacity(model::engine::MAX_LANES);

    let mut feedback = st.batch.adaptive.then(|| adaptive::Driver::new(max_seqs));
    loop {
        if let Some(driver) = feedback.as_mut() {
            driver.tick_at(&mut active, st.batch.has_pending(), Instant::now());
        }
        let max_seqs = feedback.as_ref().map_or(max_seqs, adaptive::Driver::limit);
        // 1. If no active slot exists, pull the first pending request.
        if active.is_empty() {
            let Some(mut req) = pop_active(st) else {
                downcast_oxe_mut(&mut w.engine).replenish_cow();
                break;
            };
            if req.gp.cancelled() {
                let _ = req.done_tx.send(Err(GenError::Cancelled));
                continue;
            }
            // Yield retained RAM before an unrelated cold prompt (including
            // delegated work) can fault in a new full-length arena.
            let oxe = downcast_oxe_mut(&mut w.engine);
            if !oxe.cow_pool.is_empty() {
                let growth =
                    crate::cow_pool::resident(oxe.core_engine(), request_limit(&req, n_ctx));
                oxe.cow_pool.trim_for(growth);
            }
            if let Some(driver) = feedback.as_mut() {
                let target = request_limit(&req, n_ctx);
                let extra_pos = target.saturating_sub(oxe.core_engine().private_kv_positions());
                let need = crate::cow_pool::resident(oxe.core_engine(), extra_pos)
                    .saturating_add(history_bytes(target, req.gp.n_probs))
                    .saturating_add(oxe.additional_scratch_bytes(1));
                if !driver.fits(0, 0, need) {
                    slot_pool.clear();
                    if !oxe.cow_pool.is_empty() {
                        oxe.cow_pool.clear();
                    }
                    if !driver.fits(0, 0, need) {
                        let _ = req.done_tx.send(Err(GenError::Engine(EngineError(
                            "adaptive batch memory ceiling".into(),
                        ))));
                        continue;
                    }
                }
            }
            // Serial-only policies apply just as much when peers are queued.
            if !compatible(&req.gp, sampled_spec) {
                req.gp.queue_ms = ms_since(req.queued);
                let res = w.generate(&st.tok, &req.prompt, &req.gp, &mut *req.on_partial);
                let _ = req.done_tx.send(res);
                continue;
            }
            // A fork replaces the extra arenas. Release idle resident pages
            // before copying so the peak stays within the admitted lane budget.
            if st.batch.has_pending() && fork_scope(&req, n_ctx).is_some() {
                slot_pool.clear();
            }
            let mut forks = ForkGroup {
                max_seqs,
                ..Default::default()
            };
            if let Ok(Some(slot0)) = admit_primary_slot(st, w, req, &mut forks) {
                active.push(slot0);
                in_multi_slot_mode = false;
            }
            serial = forks.serial;
            if !forks.ready.is_empty() {
                let oxe = downcast_oxe_mut(&mut w.engine);
                oxe.set_cancel(None);
                oxe.set_sam_scope(None);
                if let Some(first) = active.first_mut() {
                    oxe.capture_primary_draft(&first.all_tokens, &mut first.primary_draft);
                }
                let reserved = max_seqs
                    .saturating_mul(crate::cow_pool::resident(oxe.core_engine(), forks.longest))
                    .saturating_add(oxe.additional_scratch_bytes(max_seqs));
                let fork_neural = oxe.has_dspark_drafter()
                    && spec.budgets(engine_max_lanes, 1 + forks.ready.len()).1 > 0;
                if st.batch.packed && !fork_neural {
                    let logits: Arc<[f32]> = std::mem::take(&mut forks.logits).into();
                    let lanes = std::mem::take(&mut forks.ready)
                        .into_iter()
                        .map(|(req, slot)| packed::Lane {
                            req,
                            slot,
                            logits: logits.clone(),
                        })
                        .collect();
                    packed::run(st, w, lanes, &mut active, &mut slot_pool, reserved);
                }
                for (peer, mut slot) in forks.ready {
                    if fork_neural && slot.pos() == peer.prompt.len() {
                        if let Some(first) = active
                            .first()
                            .filter(|s| s.extra.is_none() && s.prompt == peer.prompt)
                        {
                            slot.draft
                                .fork_dspark(&first.primary_draft, peer.prompt.len());
                        }
                    }
                    if let Some(s) = admit_extra_slot(
                        st,
                        w,
                        peer,
                        &mut slot_pool,
                        false,
                        reserved,
                        Some(packed::Resume {
                            matched: slot.pos(),
                            slot,
                            logits: &forks.logits,
                            start: Instant::now(),
                        }),
                    ) {
                        active.push(s);
                    }
                }
                if active.first().is_some_and(|s| s.extra.is_some()) {
                    promote(w, &mut active[0], &mut slot_pool);
                }
                in_multi_slot_mode = !active.is_empty();
            }
            continue;
        }

        if !serial && active.len() < max_seqs && st.batch.has_pending() {
            st.batch.coalesce(max_seqs - active.len());
        }
        // 2. Admit newly arrived strict pending requests up to `max_seqs` (dynamic join!),
        //    gating each extra slot against physical/cgroup KV memory headroom minus aggregate
        //    remaining KV commitments of all already-active demand-paged slots so concurrent
        //    requests reserve future growth before their pages fault in under `MemorySwapMax=0`.
        let mut staged = Vec::new();
        let mut charge = 0usize;
        let mut reservation = 0usize;
        while !serial && active.len() + staged.len() < max_seqs && st.batch.has_pending() {
            let Some((next_target_toks, next_probs)) = st.batch.next_budget(n_ctx, sampled_spec)
            else {
                break;
            };
            let (needed_kv_bytes, already_reserved_kv_bytes) = {
                let oxe = downcast_oxe_mut(&mut w.engine);
                let needed = crate::cow_pool::resident(oxe.core_engine(), next_target_toks)
                    .max(oxe.estimate_batch_slot_bytes(next_target_toks))
                    .saturating_add(history_bytes(next_target_toks, next_probs));
                let reserved: usize = active
                    .iter()
                    .map(|s| {
                        let pred_rem = if s.gp.n_predict >= 0 {
                            (s.gp.n_predict as usize).saturating_sub(s.n_decoded)
                        } else {
                            n_ctx.saturating_sub(s.kv_pos(oxe))
                        };
                        let cur_pos = s.kv_pos(oxe).max(1);
                        let target_pos = cur_pos.saturating_add(pred_rem).min(n_ctx);
                        crate::cow_pool::resident(
                            oxe.core_engine(),
                            target_pos.saturating_sub(cur_pos),
                        )
                        .saturating_add(history_bytes(target_pos, s.gp.n_probs))
                    })
                    .fold(0usize, usize::saturating_add);
                (
                    needed,
                    reserved.saturating_add(charge).saturating_add(
                        oxe.additional_scratch_bytes(active.len() + staged.len() + 1),
                    ),
                )
            };
            if w.elastic_mode == "on" {
                let growth = already_reserved_kv_bytes.saturating_add(needed_kv_bytes);
                if !fits(
                    crate::cow_pool::headroom(),
                    n_ctx,
                    already_reserved_kv_bytes,
                    needed_kv_bytes,
                ) {
                    slot_pool.clear();
                }
                w.rebalance(growth);
            }
            if feedback.as_mut().is_some_and(|driver| {
                !driver.fits(
                    active.len() + staged.len(),
                    already_reserved_kv_bytes,
                    needed_kv_bytes,
                )
            }) {
                break;
            }
            if !fits(
                crate::cow_pool::headroom(),
                n_ctx,
                already_reserved_kv_bytes,
                needed_kv_bytes,
            ) {
                break;
            }
            let Some(req) = pop_active(st) else {
                break;
            };
            let target_b =
                (active.len() + 1 + st.batch.pending_count.load(Ordering::Acquire)).min(max_seqs);
            // Transitioning `B=1 -> B>=2`: capture Slot 0's live draft state first so
            // prefilling Slot 1..B-1 never clobbers Slot 0's DSpark/SAM state.
            if !in_multi_slot_mode {
                if single_selected {
                    w.reset_decode();
                    single_selected = false;
                }
                let slot0 = &mut active[0];
                let oxe = downcast_oxe_mut(&mut w.engine);
                oxe.set_fast_mode(FastMode::Strict);
                oxe.set_cancel(None);
                oxe.set_sam_scope(None);
                oxe.capture_primary_draft(&slot0.all_tokens, &mut slot0.primary_draft);
                in_multi_slot_mode = true;
            }
            let capture_dspark_kv = {
                let oxe = downcast_oxe_mut(&mut w.engine);
                oxe.has_dspark_drafter() && spec.budgets(engine_max_lanes, target_b).1 > 0
            };
            let oxe = downcast_oxe_mut(&mut w.engine);
            if st.batch.packed
                && !w.strict_t1_tail
                && oxe.can_fork(w.ubatch)
                && !oxe.has_dspark_drafter()
                && req.gp.fast_mode == FastMode::Strict
                && !req.prompt.is_empty()
                && req.prompt.len() < n_ctx
                && !req.gp.cancelled()
            {
                let splits = cold_splits(w.msg_split, false, &req);
                let pooled = cow_request(oxe, &req, w.ubatch, false, &splits).and_then(|key| {
                    oxe.join_cow(
                        &key,
                        already_reserved_kv_bytes.saturating_add(needed_kv_bytes),
                    )
                });
                let (slot, logits) = if let Some((kv, lg)) = pooled {
                    (
                        OxeBatchSlot {
                            kv,
                            draft: OxeBatchDraft::new(),
                        },
                        lg,
                    )
                } else {
                    let slot = match slot_pool.pop() {
                        Some(mut s) => {
                            s.reset();
                            s
                        }
                        None => match oxe.alloc_batch_slot() {
                            Ok(s) => s,
                            Err(e) => {
                                let _ = req.done_tx.send(Err(GenError::Engine(e)));
                                continue;
                            }
                        },
                    };
                    (slot, Arc::from([]))
                };
                charge = charge.saturating_add(needed_kv_bytes);
                reservation = already_reserved_kv_bytes.saturating_add(needed_kv_bytes);
                staged.push(packed::Lane { req, slot, logits });
                continue;
            }
            if let Some(slot_s) = admit_extra_slot(
                st,
                w,
                req,
                &mut slot_pool,
                capture_dspark_kv,
                already_reserved_kv_bytes,
                None,
            ) {
                active.push(slot_s);
            }
        }

        if !staged.is_empty() {
            packed::run(st, w, staged, &mut active, &mut slot_pool, reservation);
        }

        // 3. Reap any active slot whose client cancelled between steps.
        let mut idx = 0usize;
        while idx < active.len() {
            if active[idx].gp.cancelled() {
                let mut dead = active.remove(idx);
                retire_slot(w, &mut dead, &mut active, &mut slot_pool, true);
                dead.send_error(GenError::Cancelled);
            } else {
                idx += 1;
            }
        }
        if active.is_empty() {
            if single_selected {
                w.reset_decode();
                single_selected = false;
            }
            in_multi_slot_mode = false;
            continue;
        }

        peak_slots = peak_slots.max(active.len());
        // 4. Single-slot (`B = 1`) zero-overhead fast path!
        let _batch = crate::telemetry::batch(active.len());
        if active.len() == 1 {
            if in_multi_slot_mode {
                // Seamlessly return from multi-slot back to full-width B=1 fast path.
                let slot0 = &mut active[0];
                debug_assert!(slot0.extra.is_none());
                let oxe = downcast_oxe_mut(&mut w.engine);
                oxe.restore_primary_draft(&mut slot0.primary_draft);
                oxe.set_sam_scope(slot0.gp.sam_scope.clone());
                in_multi_slot_mode = false;
            }
            // Always ensure the surviving single slot runs in its own requested FastMode.
            let survivor_mode = active[0].gp.fast_mode;

            if survivor_mode.is_fast() && active[0].fast_taint_pos.is_none() {
                active[0].fast_taint_pos = Some(w.engine.n_past());
            }
            let step_res = (|| {
                if !single_selected {
                    w.select_request_decode(&active[0].gp, false)?;
                    single_selected = true;
                }
                step_single_slot_fast(&st.tok, w, &mut active[0], n_ctx, repeat_watchdog)
            })();
            match step_res {
                Ok(true) => {}
                Ok(false) | Err(_) => {
                    let done = active.remove(0);
                    #[cfg(test)]
                    if step_res.is_ok() {
                        downcast_oxe_mut(&mut w.engine)
                            .record_http_state(done.gp.sampling.seed, None);
                    }
                    // Keep PrefixCache synced only on clean completion when Slot 0 stayed untouched.
                    if step_res.is_ok() && done.cache_live_synced && done.extra.is_none() {
                        if let Some(tp) = done.fast_taint_pos {
                            w.cache.mark_fast_taint(tp);
                        }
                        let committed_gen = w.engine.n_past().saturating_sub(w.cache.tokens.len());
                        if committed_gen > 0 && committed_gen <= done.tokens.len() {
                            let start = w.cache.tokens.len().saturating_sub(done.prompt.len());
                            let end = (start + committed_gen).min(done.tokens.len());
                            if end > start {
                                w.cache.appended(&done.tokens[start..end]);
                            }
                        }
                        if w.cache.tokens.len() != w.engine.n_past() {
                            w.cache.reset(&mut w.engine);
                        }
                    } else {
                        w.cache.reset(&mut w.engine);
                    }
                    w.reset_decode();
                    single_selected = false;
                    w.engine.set_cancel(None);
                    w.engine.set_sam_scope(None);
                    match step_res {
                        Err(err) => {
                            done.send_error(err);
                        }
                        Ok(false) if done.gp.cancelled() && done.stop == StopType::None => {
                            done.send_error(GenError::Cancelled);
                        }
                        Ok(_) => {
                            done.send_ok();
                        }
                    }
                }
            }
            continue;
        }

        // 5. Multi-slot packed step (`B = 2..=MAX_BATCH_SEQS`)!
        debug_assert!(in_multi_slot_mode);
        let total = active.len();
        let oxe = downcast_oxe_mut(&mut w.engine);
        // Conservative mode invariant: resolve the strictest FastMode across all active slots
        // (`Strict` > `Fast` > `Turbo`) so no peer receives more aggressive approximation.
        let batch_mode = resolve_conservative_batch_mode(&active);
        oxe.set_decode_mode(batch_mode);
        if batch_mode.is_fast() {
            for s in &mut active {
                if s.fast_taint_pos.is_none() {
                    s.fast_taint_pos = Some(s.kv_pos(oxe));
                }
            }
        }

        st.batch.peak_active.fetch_max(total, Ordering::Relaxed);
        let sweeps = total.div_ceil(lanes.min(MAX_BATCH_SLOTS));
        let width = total.div_ceil(sweeps);
        let collect_routes =
            (sweeps > 1 || (total <= 16 && spec != BatchSpec::Off)) && oxe.is_moe();
        group_round(&mut active, width);
        let mut status = [SlotStep::Continue; MAX_BATCH_SEQS];
        for (active, slot_status) in active.chunks_mut(width).zip(status.chunks_mut(width)) {
            let b = active.len();
            let mut from_sam = [false; MAX_BATCH_SLOTS];
            let (sam_cap, neural_cap) = spec.budgets(engine_max_lanes, b);
            let grants = (st.batch.shared_verify
                && batch_mode == FastMode::Strict
                && spec != BatchSpec::Off)
                .then(|| shared_verify::plan(active, oxe, lanes, n_ctx));
            // Use remainder rows for verified SAM proposals. Always reserve
            // the anchors and base budgets of all later slots in this sweep.
            let mut spare = if spec == BatchSpec::Off { 0 } else { lanes % b };
            // All chains share a single bounded token buffer.
            let mut packed = [0u32; MAX_BATCH_ROWS];
            let mut ends = [0usize; MAX_BATCH_SLOTS + 1];
            for (i, slot) in active.iter_mut().enumerate() {
                let anchor = slot.pending_tok.expect("active slot missing pending_tok");
                let pos = slot.kv_pos(oxe);
                let remaining = usize::try_from(slot.gp.n_predict)
                    .unwrap_or(usize::MAX)
                    .saturating_sub(slot.n_decoded + 1);
                let cap = grants
                    .as_ref()
                    .map_or(sam_cap + usize::from(spare > 0), |g| g[i])
                    .min(model::engine::MAX_LANES - 1)
                    .min(slot.gp.spec_depth.unwrap_or(usize::MAX))
                    .min(n_ctx.saturating_sub(pos + 1))
                    .min(remaining);
                let start = ends[i];
                packed[start] = anchor;
                ends[i + 1] = start + 1;
                let hint = slot.sibling_hint.take();
                if slot.greedy_spec_ok() && cap > 0 {
                    from_sam[i] = oxe.propose_bounded_drafts(
                        slot.draft_mut(),
                        anchor,
                        pos,
                        cap,
                        neural_cap.min(cap),
                        &mut draft_buf,
                    );
                    if draft_buf.is_empty() && oxe.core_engine().speculative_lanes_at(pos, 2) == 2 {
                        draft_buf.extend(hint);
                    }
                    if grants.is_none() {
                        spare -= draft_buf.len().saturating_sub(sam_cap);
                    }
                    ends[i + 1] += draft_buf.len();
                    packed[start + 1..ends[i + 1]].copy_from_slice(&draft_buf);
                }
            }
            peak_rows = peak_rows.max(ends[b]);
            let chain_at = |i: usize| &packed[ends[i]..ends[i + 1]];

            let mut forest = if b <= 16 && ends[b] > b {
                packed::Forest::build(active, &packed, &ends)
            } else {
                None
            };
            // Pack all `b` active sequences into ONE `verify_multi_slot` call!
            let verify_out = {
                let mut seqs: Vec<MultiSlotSeq<'_>> = active
                    .iter_mut()
                    .zip((0..b).map(chain_at))
                    .map(|(slot, chain)| MultiSlotSeq {
                        slot: slot.extra.as_mut().map(|ex| &mut ex.kv),
                        tokens: chain,
                    })
                    .collect();
                oxe.multi_slot_verify_with_routes(&mut seqs, collect_routes)
            };

            #[cfg(test)]
            {
                st.batch.peak_verified.fetch_max(b, Ordering::Relaxed);
                st.batch.peak_rows.fetch_max(ends[b], Ordering::Relaxed);
            }
            // Independently verify / sample each slot and collect exact commit counts!
            let mut keep_counts = [1usize; MAX_BATCH_SLOTS];

            for s in 0..b {
                let ln0 = verify_out.lane_starts[s];
                let chain = chain_at(s);
                let slot = &mut active[s];
                slot.affinity.routes = verify_out.routes[s];
                let pos0 = slot.kv_pos(oxe);
                slot.draft_n += chain.len().saturating_sub(1) as u64;

                if !slot.needs_logits() {
                    let winners = &verify_out.argmax[ln0..ln0 + chain.len()];
                    let (limit, hint) = forest
                        .as_mut()
                        .and_then(|f| f.walk(s, slot.all_tokens.len() as u64, winners))
                        .unwrap_or((chain.len(), None));
                    slot.sibling_hint = hint;
                    (keep_counts[s], slot_status[s]) = slot.verify_greedy(
                        &st.tok,
                        chain,
                        &winners[..limit],
                        pos0,
                        n_ctx,
                        repeat_watchdog,
                    );
                } else {
                    // Sampled (`T > 0`) / `n_probs` / penalties / `thinking_budget` path:
                    // reads the exact full f32 logits slice for lane `ln0` (0-ULP identical to B=1).
                    let logits = oxe.multi_slot_logits_lane(ln0);
                    let (g, probs, _, _) = slot.sample_from_logits(logits);
                    keep_counts[s] = 1;
                    let kv_after = pos0 + 1;
                    match slot.accept_token(
                        &st.tok,
                        g,
                        probs,
                        kv_after,
                        n_ctx,
                        repeat_watchdog,
                        false,
                    ) {
                        Ok(true) => {
                            slot.pending_tok = Some(g);
                            slot_status[s] = SlotStep::Continue;
                        }
                        Ok(false) => {
                            slot.pending_tok = None;
                            slot_status[s] = SlotStep::Done;
                        }
                        Err(_) => {
                            slot.pending_tok = None;
                            slot_status[s] = SlotStep::Cancelled;
                        }
                    }
                }
                if from_sam[s] {
                    crate::telemetry::sam((chain.len() - 1) as u64, (keep_counts[s] - 1) as u64);
                }
                slot.all_tokens.extend_from_slice(&chain[..keep_counts[s]]);
            }

            // Commit accepted tokens into each slot's isolated KV + SAM + pending DSpark taps.
            {
                let mut seqs: Vec<MultiSlotSeq<'_>> = Vec::with_capacity(b);
                let mut drafts: Vec<&mut OxeBatchDraft> = Vec::with_capacity(b);
                for (slot, chain) in active.iter_mut().zip((0..b).map(chain_at)) {
                    match slot.extra.as_mut() {
                        Some(ex) => {
                            seqs.push(MultiSlotSeq {
                                slot: Some(&mut ex.kv),
                                tokens: chain,
                            });
                            drafts.push(&mut ex.draft);
                        }
                        None => {
                            seqs.push(MultiSlotSeq {
                                slot: None,
                                tokens: chain,
                            });
                            drafts.push(&mut slot.primary_draft);
                        }
                    }
                }
                oxe.multi_slot_commit(&mut seqs, &mut drafts, &verify_out, &keep_counts[..b]);
            }
        }
        #[cfg(test)]
        if collect_routes && total == 32 && oxe.core_engine().plan.desc.n_expert == 8 {
            // The testkit's eight IDs have distinct hash positions. Compare
            // current anchor touches against the same rows in seed/FIFO order.
            let mut rows: Vec<_> = active
                .iter()
                .map(|s| (s.gp.sampling.seed, s.affinity.routes))
                .collect();
            let count = |rows: &[(u64, [u64; 4])]| {
                rows.chunks(width)
                    .map(|group| {
                        (0..4)
                            .map(|l| group.iter().fold(0, |m, r| m | r.1[l]).count_ones())
                            .sum::<u32>()
                    })
                    .sum::<u32>()
            };
            let grouped = count(&rows);
            rows.sort_by_key(|row| row.0);
            eprintln!(
                "B=32 anchor expert touches FIFO={} grouped={grouped}",
                count(&rows)
            );
            assert!(grouped > 0);
        }
        // Retire any finished or cancelled slots immediately (reverse order preserves indices).
        for s in (0..total).rev() {
            match status[s] {
                SlotStep::Continue => {}
                SlotStep::Done => {
                    let mut done = active.remove(s);
                    retire_slot(w, &mut done, &mut active, &mut slot_pool, false);
                    done.send_ok();
                }
                SlotStep::Cancelled => {
                    let mut dead = active.remove(s);
                    retire_slot(w, &mut dead, &mut active, &mut slot_pool, true);
                    dead.send_error(GenError::Cancelled);
                }
            }
        }
    }

    let core = downcast_oxe_mut(&mut w.engine).core_engine();
    if core.cfg.profile && peak_slots > 0 {
        let workers = core.profile_sum();
        let mut work = [0u64; model::plan::PhaseKind::ALL.len()];
        let mut wait = 0u64;
        for worker in workers {
            for (sum, ticks) in work.iter_mut().zip(worker.phase_work) {
                *sum += ticks;
            }
            wait += worker.phase_wait.iter().sum::<u64>();
        }
        #[cfg(feature = "npu-prefill")]
        let hmx = core.npu_prefill_stats().map_or(0, |s| s.verify_calls);
        #[cfg(not(feature = "npu-prefill"))]
        let hmx = 0;
        eprintln!("oxe batch profile slots={peak_slots} peak_packed_rows={peak_rows} work={work:?} wait={wait} cumulative_hmx_verify_calls={hmx}");
        core.reset_profile();
    }
    // Batch drained: release physical pages of extra slots back to OS (0 B idle RSS bloat).
    for ex in &mut slot_pool {
        ex.release_pages();
    }
    w.engine.set_fast_mode(FastMode::Strict);
    w.engine.set_cancel(None);
    w.engine.set_sam_scope(None);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SlotStep {
    Continue,
    Done,
    Cancelled,
}

/// Cleanly retire a finished or cancelled slot, guaranteeing zero cross-tenant KV leakage and
/// maintaining the invariant that Slot 0 owns primary KV (`extra == None`) whenever `active` is non-empty.
fn retire_slot<E: Engine>(
    w: &mut Worker<E>,
    dead: &mut ActiveSlot,
    remaining: &mut [ActiveSlot],
    slot_pool: &mut Vec<OxeBatchSlot>,
    cancelled: bool,
) {
    #[cfg(test)]
    if !cancelled {
        downcast_oxe_mut(&mut w.engine)
            .record_http_state(dead.gp.sampling.seed, dead.extra.as_mut());
    }
    if let Some(ex) = dead.extra.take() {
        recycle(slot_pool, ex);
        return;
    }
    // `dead` owned primary KV!
    if remaining.is_empty() {
        if !cancelled && dead.cache_live_synced {
            if let Some(tp) = dead.fast_taint_pos {
                w.cache.mark_fast_taint(tp);
            }
            if w.cache.tokens.len() != w.engine.n_past() {
                w.cache.reset(&mut w.engine);
            }
        } else {
            w.cache.reset(&mut w.engine);
        }
        return;
    }
    // Other slots remain active: zero primary KV completely, reset PrefixCache, and O(1)-swap
    // `remaining[0]` into primary KV so its `OxeBatchSlot` returns clean to `slot_pool`.
    promote(w, &mut remaining[0], slot_pool);
}

fn promote<E: Engine>(w: &mut Worker<E>, next: &mut ActiveSlot, slot_pool: &mut Vec<OxeBatchSlot>) {
    w.cache.reset(&mut w.engine);
    let oxe = downcast_oxe_mut(&mut w.engine);
    if let Some(mut promoted) = next.extra.take() {
        oxe.swap_primary_with_slot(&mut promoted.kv);
        std::mem::swap(&mut next.primary_draft, &mut promoted.draft);
        next.cache_live_synced = false;
        recycle(slot_pool, promoted);
    }
}

/// Execute ONE zero-overhead `B=1` decode/spec step on Slot 0 (identical engine calls to `Worker::generate`).
/// Returns `Ok(true)` to continue, `Ok(false)` on clean stop, or `Err(e)` on cancel/engine error.
fn step_single_slot_fast<E: Engine>(
    tok: &Tokenizer,
    w: &mut Worker<E>,
    slot: &mut ActiveSlot,
    n_ctx: usize,
    repeat_watchdog: usize,
) -> Result<bool, GenError> {
    let Some(t) = slot.pending_tok.take() else {
        return Ok(false);
    };
    let pos0 = w.engine.n_past();
    let spec_before = w.engine.spec_counters();
    let checkpoint = w.engine.cascade_checkpoint();

    let adaptive = slot.adaptive.report.mode != "off";
    let costs = adaptive.then(|| w.engine.spec_times());
    // Use the same request and context limits for solo tool, neural and
    // sampled verification. A zero limit always falls through to plain decode.
    let cap = w.engine.spec_max_depth();
    let depth = if w.mtp_max_ctx.is_some_and(|m| pos0 >= m) {
        0
    } else {
        slot.gp
            .spec_depth
            .or_else(|| w.spec_table.as_ref().map(|s| s.depth_for(pos0)))
            .unwrap_or(cap)
            .min(cap)
    };
    if slot.greedy_spec_ok() && depth > 0 {
        let depth = slot
            .ev
            .as_ref()
            .map_or(depth, |ev| ev.choose(depth, pos0))
            .min(w.engine.spec_budget(slot.gp.n_predict, slot.n_decoded));
        let depth = slot.adaptive.cap(depth);
        if adaptive {
            w.engine.adaptive_limit(depth);
        }
        let adjust = depth > 0 && (depth != cap || adaptive || slot.ev.is_some());
        if adjust {
            w.engine.spec_set_depth(depth);
        }
        let measurement = slot
            .ev
            .as_ref()
            .map(|_| (depth, w.engine.neural_copy_rounds(), Instant::now()));
        let mut tool_round = false;
        let result = (|| {
            if depth == 0 {
                return Ok(None);
            }
            if let Some(tool) = &mut slot.tool_sam {
                let remaining = usize::try_from(slot.gp.n_predict)
                    .unwrap_or(usize::MAX)
                    .saturating_sub(slot.n_decoded);
                if let Some(block) = tool.verify(
                    &mut w.engine,
                    &slot.tokens,
                    depth,
                    remaining,
                    FastMode::Strict,
                    false,
                )? {
                    tool_round = true;
                    return Ok(Some((block.extra, block.winners)));
                }
            }
            w.engine.decode_spec_argmax(t)
        })();
        // A peer may arrive on the very next step, including on error.
        if adaptive {
            w.engine.adaptive_limit(usize::MAX);
        }
        if adjust {
            w.engine.spec_set_depth(cap);
        }
        match result {
            Ok(Some((extra, g_vec))) => {
                if !tool_round {
                    checkpoint.record(w.engine.cascade_checkpoint());
                }
                let spec_after = w.engine.spec_counters();
                if let Some((d, v)) = costs {
                    let (draft, verify) = w.engine.spec_times();
                    slot.adaptive.cost = Some((draft - d, verify - v));
                }
                let drafted = spec_after.0.saturating_sub(spec_before.0);
                if let (Some(ev), Some((depth, before, start))) = (&mut slot.ev, measurement) {
                    ev.observe(
                        pos0,
                        before != w.engine.neural_copy_rounds(),
                        depth,
                        spec_after.0.saturating_sub(spec_before.0).min(32) as usize,
                        extra.len(),
                        start.elapsed().as_secs_f64() * 1000.,
                    );
                }
                slot.draft_n += spec_after.0.saturating_sub(spec_before.0);
                slot.draft_n_accepted += spec_after.1.saturating_sub(spec_before.1);
                let total = g_vec.len();
                for (i, &g) in g_vec.iter().enumerate() {
                    let has_more_in_burst = i + 1 < total;
                    let kv_after = pos0 + i + 1;
                    match slot.accept_token(
                        tok,
                        g,
                        None,
                        kv_after,
                        n_ctx,
                        repeat_watchdog,
                        has_more_in_burst,
                    ) {
                        Ok(true) => {
                            if has_more_in_burst {
                                w.engine.consume_spec_token(g);
                            } else {
                                slot.all_tokens.push(t);
                                slot.adaptive.observe(
                                    drafted,
                                    extra.len(),
                                    slot.gp.spec_depth.unwrap_or(cap).min(cap),
                                );
                                slot.all_tokens.extend_from_slice(&extra);
                                slot.pending_tok = Some(g);
                                return Ok(true);
                            }
                        }
                        Ok(false) => {
                            if i + 1 < total {
                                w.engine.spec_rewind(1 + i)?;
                            }
                            slot.all_tokens.push(t);
                            slot.adaptive.observe(drafted, i, 0);
                            slot.all_tokens
                                .extend_from_slice(&extra[..i.min(extra.len())]);
                            return Ok(false);
                        }
                        Err(e) => {
                            if i + 1 < total {
                                w.engine.spec_rewind(1 + i)?;
                            }
                            slot.stop = StopType::None;
                            return Err(e);
                        }
                    }
                }
                return Ok(false);
            }
            Ok(None) => {}
            Err(e) => {
                slot.stop = StopType::None;
                return Err(GenError::Engine(e));
            }
        }
    }

    // Explicitly disabling speculation still permits the same top-one
    // decode as a missing drafter. Avoid copying the full vocabulary for
    // each solo step, including the tail after the last peer retires.
    if slot.gp.sampling.temperature == 0.0 && !slot.needs_logits() && w.trace_logits.is_none() {
        let g = w.engine.decode_argmax(t).map_err(|e| {
            slot.stop = StopType::None;
            GenError::Engine(e)
        })?;
        slot.all_tokens.push(t);
        let more = slot
            .accept_token(tok, g, None, pos0 + 1, n_ctx, repeat_watchdog, false)
            .inspect_err(|_| slot.stop = StopType::None)?;
        if more {
            slot.pending_tok = Some(g);
        }
        return Ok(more);
    }

    // A solo HTTP slot can use the same sampled walk as Worker::gen_steps.
    // Drain one burst before checking for joining peers so a new slot never
    // captures speculative KV or borrows the previous slot's sampler history.
    if slot.gp.sampling.temperature > 0.0
        && w.mtp_sampled
        && slot.gp.fast_mode == FastMode::Strict
        && slot.gp.json_schema.is_none()
        && slot.thinking_budget.is_none()
        && slot.forced_tool.is_none()
    {
        let limit = slot.adaptive.cap(depth);
        if limit > 0 && slot.guard.as_mut().is_none_or(|g| g.allow()) {
            if adaptive {
                w.engine.adaptive_limit(limit);
            }
            w.engine.spec_set_depth(limit);
            let tree = crate::generate::sample_tree(
                &mut w.engine,
                &mut slot.sampler,
                t,
                slot.gp.n_probs > 0 || w.trace_logits.is_some(),
            );
            w.engine.spec_set_depth(cap);
            if adaptive {
                w.engine.adaptive_limit(usize::MAX);
            }
            if let Some((out, rows)) = tree? {
                checkpoint.record(w.engine.cascade_checkpoint());
                let after = w.engine.spec_counters();
                if let Some((d, v)) = costs {
                    let (draft, verify) = w.engine.spec_times();
                    slot.adaptive.cost = Some((draft - d, verify - v));
                }
                let drafted = after.0.saturating_sub(spec_before.0);
                slot.draft_n += drafted;
                slot.draft_n_accepted += after.1.saturating_sub(spec_before.1);
                slot.all_tokens.push(t);
                for (i, (&g, row)) in out.iter().zip(&rows).enumerate() {
                    if let Some(trace) = w.trace_logits.as_mut() {
                        trace.push(row.clone());
                    }
                    if slot.gp.n_probs > 0 && slot.gp.sampling.adjusts_logits() {
                        slot.sampler.adjust(row);
                    }
                    let probs = slot.probs_for(g, row);
                    let more = i + 1 < out.len();
                    let result = slot.accept_token(
                        tok,
                        g,
                        probs,
                        pos0 + i + 1,
                        n_ctx,
                        repeat_watchdog,
                        more && slot.gp.n_probs == 0,
                    );
                    if !matches!(result, Ok(true)) {
                        slot.adaptive.observe(drafted, i, 0);
                        if more {
                            w.engine.spec_rewind(i + 1)?;
                        }
                        return result;
                    }
                    if more {
                        slot.all_tokens.push(g);
                    } else {
                        slot.pending_tok = Some(g);
                    }
                }
                slot.adaptive
                    .observe(drafted, out.len().saturating_sub(1), depth);
                if let Some(guard) = &mut slot.guard {
                    let trips = guard.trips();
                    guard.record(drafted as usize, out.len() - 1);
                    w.mtp_guard_trips += guard.trips() - trips;
                }
                return Ok(true);
            }
        }
    }

    // Sampled (`T > 0`) / `n_probs` / penalties / `thinking_budget` single-slot decode.
    match w.engine.decode(t) {
        Ok(logits_ref) => {
            let logits = logits_ref.to_vec();
            #[cfg(test)]
            if let Some(trace) = &mut w.trace_logits {
                trace.push(logits.clone());
            }
            slot.all_tokens.push(t);
            let (g, probs, _, _) = slot.sample_from_logits(&logits);
            let kv_after = pos0 + 1;
            match slot.accept_token(tok, g, probs, kv_after, n_ctx, repeat_watchdog, false) {
                Ok(true) => {
                    slot.pending_tok = Some(g);
                    Ok(true)
                }
                Ok(false) => Ok(false),
                Err(e) => {
                    slot.stop = StopType::None;
                    Err(e)
                }
            }
        }
        Err(e) => {
            slot.stop = StopType::None;
            Err(GenError::Engine(e))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_arch = "aarch64")]
    use crate::sampling::SamplingParams;
    #[cfg(target_arch = "aarch64")]
    use crate::service::Config;
    #[cfg(target_arch = "aarch64")]
    use std::sync::Barrier;

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn shared_verify_four_sessions() {
        let (mut st, dir) = make_minicpm5_state("shared-verify", false, 4);
        Arc::get_mut(&mut st).unwrap().batch.shared_verify = true;
        let prompts: Vec<_> = (0..4).map(|i| spec_prompt(i, false, false)).collect();
        let params = |i: usize| GenParams {
            n_predict: 24,
            ignore_eos: true,
            cache_prompt: false,
            spec_depth: Some([4, 2, 1, 5][i]),
            sampling: SamplingParams {
                temperature: 0.,
                seed: i as u64,
                ..Default::default()
            },
            ..Default::default()
        };
        let start = Instant::now();
        let serial: Vec<_> = prompts
            .iter()
            .enumerate()
            .map(|(i, p)| run_isolated_b1(&st, p, params(i)).tokens)
            .collect();
        let elapsed = start.elapsed();
        for cancel in [None, Some(2)] {
            let mut w = st.lock_worker();
            let mut clients = vec![];
            for (i, p) in prompts.iter().enumerate() {
                let (done_tx, rx) = std::sync::mpsc::sync_channel(1);
                let flag = Arc::new(AtomicBool::new(false));
                let mut gp = params(i);
                gp.cancel = Some(flag.clone());
                st.batch.q.lock().unwrap().pending.push_back(PendingReq {
                    lease: st.metrics.enter(&gp, true),
                    prompt: p.clone(),
                    gp,
                    hashes: None,
                    queued: Instant::now(),
                    done_tx,
                    on_partial: Box::new(move |part| {
                        if cancel == Some(i) && part.n_decoded >= 5 {
                            flag.store(true, Ordering::Release);
                            return false;
                        }
                        true
                    }),
                });
                clients.push(rx);
            }
            st.batch.pending_count.store(4, Ordering::Release);
            let start = Instant::now();
            drive_oxe_batch(&st, &mut w);
            let packed = start.elapsed();
            assert_eq!(st.batch.peak_verified.load(Ordering::Relaxed), 4);
            if cancel.is_none() {
                eprintln!(
                    "serial={elapsed:?} packed={packed:?} speedup={} peak_rows={}",
                    elapsed.as_secs_f64() / packed.as_secs_f64(),
                    st.batch.peak_rows.load(Ordering::Relaxed)
                );
            }
            for (i, rx) in clients.into_iter().enumerate() {
                let result = rx.recv().unwrap();
                if cancel == Some(i) {
                    assert!(matches!(result, Err(GenError::Cancelled)));
                } else {
                    assert_eq!(result.unwrap().tokens, serial[i]);
                }
            }
        }
        drop(st);
        std::fs::remove_dir_all(dir).unwrap();
    }

    pub(super) fn test_tokenizer(n_vocab: usize, chat: bool) -> Tokenizer {
        use tokenizer::gguf_meta::Meta;
        let mut toks = Vec::with_capacity(n_vocab);
        let mut types = Vec::with_capacity(n_vocab);
        toks.push(Meta::Str("<s>".into()));
        types.push(Meta::Int(3));
        toks.push(Meta::Str("</s>".into()));
        types.push(Meta::Int(3));
        if chat {
            for special in ["<|im_start|>", "<|im_end|>"] {
                toks.push(Meta::Str(special.into()));
                types.push(Meta::Int(3));
            }
            for c in "abcdefghijklmnopqrstuvwxyz0123456789ĊĠ?".chars() {
                toks.push(Meta::Str(c.to_string()));
                types.push(Meta::Int(1));
            }
        }
        for i in toks.len()..n_vocab {
            toks.push(Meta::Str(format!("t{i}")));
            types.push(Meta::Int(1));
        }
        let mut md = std::collections::HashMap::from([
            ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Meta::Str("minicpm5".into())),
            ("tokenizer.ggml.tokens".into(), Meta::Array(toks)),
            ("tokenizer.ggml.token_type".into(), Meta::Array(types)),
            ("tokenizer.ggml.merges".into(), Meta::Array(Vec::new())),
            ("tokenizer.ggml.bos_token_id".into(), Meta::UInt(0)),
            ("tokenizer.ggml.eos_token_id".into(), Meta::UInt(1)),
            ("tokenizer.ggml.add_bos_token".into(), Meta::Bool(false)),
        ]);
        if chat {
            let template = concat!(
                "{%- for m in messages %}",
                "{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' }}",
                "{%- endfor %}",
                "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}",
            );
            md.insert("tokenizer.chat_template".into(), Meta::Str(template.into()));
        }
        Tokenizer::from_metadata(&md).unwrap()
    }

    #[cfg(target_arch = "aarch64")]
    fn make_minicpm5_state(
        tag: &str,
        with_dspark: bool,
        max_seqs: usize,
    ) -> (Arc<State<OxeEngine>>, std::path::PathBuf) {
        let (eng, dir) = make_minicpm5_engine(tag, with_dspark);
        let st = batch_test_state(eng, &dir.join("minicpm5.gguf"), max_seqs, false);
        (st, dir)
    }

    #[cfg(target_arch = "aarch64")]
    fn make_minicpm5_engine(tag: &str, with_dspark: bool) -> (OxeEngine, std::path::PathBuf) {
        minicpm5_with_ubatch(tag, with_dspark, 64)
    }

    #[cfg(target_arch = "aarch64")]
    pub(super) fn minicpm5_with_ubatch(
        tag: &str,
        with_dspark: bool,
        ubatch: usize,
    ) -> (OxeEngine, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "oxe-batch-test-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(dir.join("cache")).unwrap();
        let target = dir.join("minicpm5.gguf");
        model::testkit::mini_minicpm5_model(&target);
        let draft = if with_dspark {
            let dp = dir.join("dspark.gguf");
            model::testkit::mini_dspark_model(&dp);
            Some(dp)
        } else {
            None
        };
        let eng = OxeEngine::open_cache(
            &target,
            draft.as_deref(),
            &[0, 1],
            None,
            ubatch,
            1024.max(ubatch),
            if with_dspark { 4 } else { 0 },
            Some(dir.join("cache")),
        )
        .unwrap();
        (eng, dir)
    }

    #[cfg(target_arch = "aarch64")]
    fn batch_test_state(
        eng: OxeEngine,
        target: &std::path::Path,
        max_seqs: usize,
        chat: bool,
    ) -> Arc<State<OxeEngine>> {
        let n_vocab = eng.n_vocab();
        let tok = test_tokenizer(n_vocab, chat);
        let cfg = Config {
            model_name: "minicpm5-test".into(),
            fast_alias: None,
            model_path: target.display().to_string(),
            chat_opts: chat::ServerChatOptions::default(),
            fingerprint: "oxe-batch-test".into(),
            slots: false,
            idle_reprefill: false,
            engine_status: None,
        };
        let mut w = Worker::new(eng, 64);
        w.ubatch = 64; // Match open_cache, as the server does after Worker::new.
        w.cache = crate::cache::PrefixCache::new(4);
        let st = Arc::new(State::new(cfg, tok, w).unwrap());
        st.batch.set_max_seqs(max_seqs);
        st
    }

    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn http_local_shared_system_prefix() {
        check_http_shared_prefix(false).await;
    }

    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn http_dspark_shared_system_prefix() {
        check_http_shared_prefix(true).await;
    }

    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    async fn check_http_shared_prefix(dspark: bool) {
        use serde_json::{json, Value};
        use std::io::{Read, Write};
        let (eng, dir) = make_minicpm5_engine("http-local", dspark);
        assert!(eng.is_moe());
        assert_eq!(eng.has_dspark_drafter(), dspark);
        let st = batch_test_state(
            eng,
            &dir.join("minicpm5.gguf"),
            http_limit("off", None),
            true,
        );
        {
            let mut w = st.lock_worker();
            w.msg_split = true;
            w.engine.cow_pool.limit = 64 << 20;
        }
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(crate::http::serve(st.clone(), listener));
        // The byte-level template adds ten system framing tokens and a
        // 30-token user/generation suffix, matching the 886 + 30 split.
        let post = move |i: usize| {
            let body = json!({
                "messages": [
                    {"role":"system","content":"ab".repeat(438)},
                    {"role":"user","content":format!("{i} plus one?")}
                ],
                "temperature":0, "seed":123+i, "max_tokens":if i == 1 { 12 } else { 6 }, "ignore_eos":true, "cache_prompt":true
            })
            .to_string();
            let mut sock = std::net::TcpStream::connect(addr).unwrap();
            sock.set_read_timeout(Some(Duration::from_secs(120)))
                .unwrap();
            write!(sock, "POST /v1/chat/completions HTTP/1.0\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
            let mut response = String::new();
            sock.read_to_string(&mut response).unwrap();
            let (headers, data) = response.split_once("\r\n\r\n").unwrap();
            assert!(headers.contains(" 200 "), "{response}");
            let v: Value = serde_json::from_str(data).unwrap();
            assert_eq!(v["usage"]["prompt_tokens"], 916, "{v}");
            assert!(v["usage"]["completion_tokens"].as_u64().unwrap() > 0, "{v}");
            v
        };
        // Use the same off/on parser as startup without changing process-wide
        // environment variables in parallel tests.
        post(9);
        let mut serial = Vec::new();
        let mut states = Vec::new();
        for i in 0..8 {
            {
                let w = &mut *st.lock_worker();
                w.cache.reset(&mut w.engine);
            }
            serial.push(post(i));
            let mut bytes = Vec::new();
            st.lock_worker()
                .engine
                .core_engine()
                .write_state(&mut bytes)
                .unwrap();
            states.push(bytes);
        }
        st.lock_worker().engine.reset_http_test();
        st.batch.set_max_seqs(http_limit("on", None));
        assert_eq!(post(9)["timings"]["cache_n"], 0);
        for (b, cold) in [(2, false), (4, false), (8, false), (4, true)] {
            // Hold admission until all HTTP requests have reached the driver.
            let mut guard = st.lock_worker();
            guard.engine.http_states.as_mut().unwrap().clear();
            st.batch.peak_verified.store(0, Ordering::Relaxed);
            if cold {
                guard.engine.cow_pool.clear();
            }
            let clients: Vec<_> = (0..b)
                .map(|i| std::thread::spawn(move || post(i)))
                .collect();
            let start = Instant::now();
            while st.batch.pending_len() < b {
                assert!(start.elapsed() < Duration::from_secs(15), "B={b}");
                std::thread::sleep(Duration::from_millis(1));
            }
            drop(guard);
            let mut misses = 0;
            for (i, client) in clients.into_iter().enumerate() {
                let got = client.join().unwrap();
                let t = &got["timings"];
                if t["cache_n"] == 0 {
                    misses += 1;
                } else {
                    assert!(
                        matches!(t["cache_n"].as_u64(), Some(886 | 916)),
                        "B={b} lane={i}: {t}"
                    );
                    if cold {
                        assert_eq!(t["resume_src"], "fork");
                    } else {
                        assert!(
                            matches!(t["resume_src"].as_str(), Some("cow" | "fork")),
                            "{t}"
                        );
                    }
                }
                assert_eq!(got["choices"], serial[i]["choices"], "B={b} lane={i}");
                assert_eq!(
                    got["usage"]["completion_tokens"],
                    serial[i]["usage"]["completion_tokens"]
                );
            }
            assert_eq!(misses, usize::from(cold), "B={b}");
            assert_eq!(st.batch.peak_verified.load(Ordering::Relaxed), b);
            let guard = st.lock_worker();
            let actual = guard.engine.http_states.as_ref().unwrap();
            assert_eq!(actual.len(), b);
            for (i, expected) in states.iter().take(b).enumerate() {
                let got = &actual[&(123 + i as u64)];
                assert!(
                    got == expected,
                    "B={b} lane={i} KV bytes {} vs {}",
                    got.len(),
                    expected.len()
                );
            }
        }
        if dspark {
            let solo = post(1);
            assert_eq!(solo["choices"], serial[1]["choices"]);
            assert!(
                solo["timings"]["draft_n"].as_u64().unwrap_or(0) > 0,
                "{solo}"
            );
        }
        server.abort();
        let _ = server.await;
        drop(st);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    #[test]
    #[ignore = "local MiniCPM5 GGUF, eight CPU workers"]
    fn batch_live_cow_decode() {
        let path = std::path::PathBuf::from(std::env::var("MOON_MODEL").unwrap());
        let eng = OxeEngine::open_cache(
            &path,
            None,
            &[0, 1, 2, 3, 4, 5, 6, 7],
            None,
            64,
            1280,
            0,
            None,
        )
        .unwrap();
        assert!(eng.multi_slot_max_lanes() >= 8);
        let st = batch_test_state(eng, &path, 8, false);
        let prompt: Vec<u32> = (0..1024).map(|i| 2 + i % 57).collect();
        for b in [2, 4, 8] {
            let mut receivers = Vec::new();
            for i in 0..b {
                let (tx, rx) = std::sync::mpsc::sync_channel(1);
                receivers.push(rx);
                st.batch.q.lock().unwrap().pending.push_back(PendingReq {
                    lease: None,
                    hashes: None,
                    prompt: prompt.clone(),
                    gp: GenParams {
                        session: Some("live".into()),
                        sam_scope: st.sam_scope(7, Some("live"), false),
                        n_predict: 33,
                        ignore_eos: true,
                        spec_depth: Some(0),
                        sampling: SamplingParams {
                            temperature: 0.8,
                            seed: 123 + i as u64,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                    queued: Instant::now(),
                    done_tx: tx,
                    on_partial: Box::new(|_| true),
                });
            }
            st.batch.pending_count.store(b, Release);
            let mut worker = st.lock_worker();
            let w = &mut *worker;
            w.cache = crate::cache::PrefixCache::new(4);
            w.cache.reset(&mut w.engine);
            drive_oxe_batch(&st, w);
            let mut hash = 0xcbf29ce484222325u64;
            let mut ms = 0f64;
            for (i, rx) in receivers.into_iter().enumerate() {
                let got = rx.recv().unwrap().unwrap();
                if i > 0 {
                    assert_eq!(got.timings.resume_src, "fork");
                    assert_eq!(got.timings.cache_n, prompt.len());
                }
                assert_eq!(got.tokens.len(), 33);
                for tok in got.tokens {
                    hash = (hash ^ tok as u64).wrapping_mul(0x100000001b3);
                }
                ms = ms.max(got.timings.predicted_ms);
            }
            eprintln!(
                "server B={b} decode_ms={ms:.3} tok_s={:.2} token_hash={hash:016x}",
                b as f64 * 32000. / ms
            );
        }
    }

    #[cfg(target_arch = "aarch64")]
    fn run_isolated_b1(st: &Arc<State<OxeEngine>>, prompt: &[u32], gp: GenParams) -> GenResult {
        let mut g = st.lock_worker();
        let w = &mut *g;
        w.cache.reset(&mut w.engine);
        w.generate(&st.tok, prompt, &gp, &mut |_| true).unwrap()
    }

    #[test]
    fn fork_plan_keeps_quiet_and_final_calls_distinct() {
        assert_eq!(
            prefill_plan(0, &[3, 12], 16, 4).collect::<Vec<_>>(),
            [(3, false), (7, false), (11, false), (12, false), (16, true)]
        );
        assert_ne!(
            prefill_plan(0, &[], 4, 4).next(),
            prefill_plan(0, &[], 5, 4).next()
        );
    }

    #[test]
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    fn prefix_897_serial_parity() {
        let (eng, dir) = minicpm5_with_ubatch("prefix897", false, 2048);
        let tok = test_tokenizer(eng.n_vocab(), false);
        let mut w = Worker::new(eng, 64);
        w.ubatch = 2048;
        w.msg_split = true;
        w.cache = crate::cache::PrefixCache::new(4);
        let mut a: Vec<u32> = (0..919).map(|i| 2 + (i * 13) % 59).collect();
        let mut b = a.clone();
        b[897] += 1;
        // The last embedding hits a Q8_K rounding tie in the first layer.
        b.push(43);
        a[918] = 7;
        let mut gp = GenParams {
            cache_prompt: false,
            msg_starts: vec![1, 892],
            first_user: Some(892),
            n_predict: 0,
            ignore_eos: true,
            spec_depth: Some(0),
            ..Default::default()
        };
        let state = |e: &OxeEngine| {
            let mut v = vec![];
            e.core_engine().write_state(&mut v).unwrap();
            v
        };
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let cold = w.generate(&tok, &b, &gp, &mut |_| true).unwrap();
        assert_eq!(cold.timings.cache_n, 0);
        let expected = state(&w.engine);
        let logits = bits(w.cache.cached_prompt_logits(&b).unwrap());
        w.cache.clear_last_prompt();
        // Fork a fresh prefix. A rewound arena still has a higher KV high-water mark.
        w.generate(&tok, &b[..892], &gp, &mut |_| true).unwrap();
        let mut branch = w.engine.fork_batch(1).unwrap().pop().unwrap();
        gp.cache_prompt = true;
        let seed = w.generate(&tok, &a, &gp, &mut |_| true).unwrap();
        assert_eq!(seed.timings.cache_n, 892);
        let warm = w.generate(&tok, &b, &gp, &mut |_| true).unwrap();
        assert_eq!(warm.timings.cache_n, 896);
        assert!(state(&w.engine) == expected);
        assert_eq!(bits(w.cache.cached_prompt_logits(&b).unwrap()), logits);
        let splits = compute_prefill_splits(true, &gp, 0, b.len());
        let fork = w
            .engine
            .finish_fork(&mut branch, &b, &splits, &[], &gp, |_| {})
            .unwrap();
        assert_eq!(bits(&fork), logits);
        w.engine.adopt_cow(branch.kv);
        assert!(state(&w.engine) == expected);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    fn batch_fork_strict_cohorts() {
        for dspark in [false, true] {
            let (st, dir) = make_minicpm5_state("fork", dspark, 8);
            let prompt: Vec<u32> = (0..143).map(|i| 2 + (i * 13) % 59).collect();
            for (b, tail, temp, cap) in [
                (2, false, 0.0, 6),
                (3, true, 0.8, 6),
                (4, false, 0.8, 6),
                (4, true, 0.0, 1),
                (8, false, 0.0, 4),
            ] {
                let mut refs = vec![];
                let mut receivers = vec![];
                let mut serial = 0.0;
                for i in 0..b {
                    let mut p = prompt.clone();
                    if tail && i > 0 {
                        p[131] += i as u32;
                    }
                    let gp = GenParams {
                        session: Some("fork".into()),
                        sam_scope: st.sam_scope(7, Some("fork"), false),
                        n_predict: cap,
                        ignore_eos: true,
                        spec_depth: Some(0),
                        sampling: SamplingParams {
                            temperature: temp,
                            seed: 123 + i as u64,
                            frequency_penalty: if temp > 0.0 { 0.15 } else { 0.0 },
                            ..Default::default()
                        },
                        ..Default::default()
                    };
                    let start = Instant::now();
                    refs.push(run_isolated_b1(&st, &p, gp.clone()));
                    serial += ms_since(start);
                    let (tx, rx) = std::sync::mpsc::sync_channel(1);
                    receivers.push(rx);
                    st.batch.q.lock().unwrap().pending.push_back(PendingReq {
                        lease: None,
                        hashes: None,
                        prompt: p,
                        gp,
                        queued: Instant::now(),
                        done_tx: tx,
                        on_partial: Box::new(|_| true),
                    });
                }
                st.batch.pending_count.store(b, Release);
                let mut worker = st.lock_worker();
                let w = &mut *worker;
                w.cache = crate::cache::PrefixCache::new(4);
                w.cache.reset(&mut w.engine);
                let start = Instant::now();
                drive_oxe_batch(&st, w);
                let elapsed = ms_since(start);
                eprintln!("fork B={b} tail={tail} T={temp} cap={cap} isolated_ms={serial:.2} cohort_ms={elapsed:.2} ratio={:.2}",serial/elapsed);
                for (i, (rx, r)) in receivers.into_iter().zip(refs).enumerate() {
                    let got = rx.recv().unwrap().unwrap();
                    assert_eq!(got.tokens, r.tokens);
                    assert_eq!(got.text, r.text);
                    if i > 0 {
                        assert_eq!(got.timings.resume_src, "fork");
                        assert_eq!(got.timings.cache_n, if tail { 128 } else { 143 });
                    }
                }
            }
            drop(st);
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[test]
    fn fork_requires_trusted_loopback_or_authenticated_workspace_and_clean_policy() {
        use crate::workspace_sam::{WorkspaceSamKey, WorkspaceSamScope, WorkspaceSamStore};
        let store = Arc::new(WorkspaceSamStore::with_limits(true, 2, 1024));
        let scope =
            |tenant| WorkspaceSamScope::new(WorkspaceSamKey::new(tenant, "team"), store.clone());
        let mut r = PendingReq {
            lease: None,
            hashes: None,
            prompt: vec![3, 4],
            queued: Instant::now(),
            done_tx: std::sync::mpsc::sync_channel(1).0,
            on_partial: Box::new(|_| true),
            gp: GenParams {
                session: Some("team".into()),
                ..Default::default()
            },
        };
        assert!(fork_scope(&r, 10).is_none());
        r.gp.sam_scope = Some(scope(0));
        assert!(fork_scope(&r, 10).is_none());
        r.gp.sam_scope.as_mut().unwrap().local_loopback = true;
        assert!(fork_scope(&r, 10).is_some());
        r.gp.session = None;
        assert!(fork_scope(&r, 10).is_none());
        let mut default = scope(0);
        default.key.scope_key = crate::workspace_sam::DEFAULT_SCOPE_KEY.into();
        r.gp.sam_scope = Some(default);
        assert!(fork_scope(&r, 10).is_none());
        r.gp.sam_scope.as_mut().unwrap().local_loopback = true;
        assert!(fork_scope(&r, 10).is_some());
        r.gp.session = Some("team".into());
        assert!(fork_scope(&r, 10).is_none());
        r.gp.sam_scope = Some(scope(1));
        assert!(fork_scope(&r, 10).is_some());
        assert!(fork_scope(&r, 2).is_none());
        let clean = r.gp.clone();
        for gp in [
            GenParams {
                session: None,
                ..clean.clone()
            },
            GenParams {
                session: Some("other".into()),
                ..clean.clone()
            },
            GenParams {
                ephemeral: true,
                ..clean.clone()
            },
            GenParams {
                cache_prompt: false,
                ..clean.clone()
            },
            GenParams {
                snap_keep: true,
                ..clean.clone()
            },
            GenParams {
                cancel: Some(Arc::new(AtomicBool::new(true))),
                ..clean.clone()
            },
            GenParams {
                fast_mode: FastMode::Turbo(crate::engine::FastConfig::default_turbo()),
                ..clean.clone()
            },
        ] {
            r.gp = gp;
            assert!(fork_scope(&r, 10).is_none());
        }
    }

    #[test]
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    fn batch_fork_fallback_cancel_and_reuse() {
        let (st, dir) = make_minicpm5_state("fork-reuse", false, 2);
        for case in [
            "mid-copy", "cancel", "tenant", "taint", "short", "bad", "split", "reuse",
        ] {
            let prompt = vec![3, 4, 5, 6, 7, 8, 9, 10, 11];
            let gp = GenParams {
                session: Some("team".into()),
                sam_scope: st.sam_scope(1, Some("team"), false),
                sampling: SamplingParams {
                    seed: 113,
                    ..Default::default()
                },
                n_predict: 5,
                ignore_eos: true,
                spec_depth: Some(0),
                ..Default::default()
            };
            let mut p = prompt.clone();
            let mut other = gp.clone();
            match case {
                "tenant" => other.sam_scope = st.sam_scope(2, Some("team"), false),
                "short" => p.truncate(4),
                "bad" => p[8] = u32::MAX,
                "split" => other.msg_starts = vec![3],
                _ => {}
            }
            let reference = if case != "bad" {
                Some(run_isolated_b1(&st, &p, other.clone()))
            } else {
                None
            };
            let mut receivers = vec![];
            for (i, (prompt, mut gp)) in [(prompt, gp), (p, other)].into_iter().enumerate() {
                if case == "mid-copy" && i == 0 {
                    gp.cancel = Some(Arc::new(AtomicBool::new(false)));
                    CANCEL_DURING_FORK.set(true);
                }
                let (done_tx, rx) = std::sync::mpsc::sync_channel(1);
                receivers.push(rx);
                st.batch.q.lock().unwrap().pending.push_back(PendingReq {
                    lease: None,
                    hashes: None,
                    prompt,
                    gp,
                    done_tx,
                    queued: Instant::now(),
                    on_partial: Box::new(move |_| i != 0 || case != "cancel"),
                });
            }
            st.batch.pending_count.store(2, Release);
            let mut worker = st.lock_worker();
            let w = &mut *worker;
            w.msg_split = true;
            w.cache = crate::cache::PrefixCache::new(4);
            w.cache.reset(&mut w.engine);
            if case == "taint" {
                w.cache.mark_fast_taint(0);
            }
            drive_oxe_batch(&st, w);
            let first = receivers[0].recv().unwrap();
            assert_eq!(
                matches!(first, Err(GenError::Cancelled)),
                matches!(case, "mid-copy" | "cancel")
            );
            let second = receivers[1].recv().unwrap();
            if let Some(r) = reference {
                let got = second.unwrap();
                assert_eq!(got.tokens, r.tokens, "{case}");
                assert_eq!(
                    got.timings.resume_src == "fork",
                    matches!(case, "mid-copy" | "cancel" | "reuse"),
                    "{case}"
                );
            } else {
                assert!(second.is_err());
            }
        }
        drop(st);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn cow_staggered_tenants_and_private_tails() {
        check_staggered_tenants(false);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn dspark_cow_staggered_tenants_and_private_tails() {
        check_staggered_tenants(true);
    }

    #[cfg(target_arch = "aarch64")]
    fn check_staggered_tenants(dspark: bool) {
        let (st, dir) = make_minicpm5_state("cow", dspark, 4);
        let p: Vec<u32> = (0..529).map(|i| 2 + i % 57).collect();
        let mut g = st.lock_worker();
        let w = &mut *g;
        w.engine.cow_pool.limit = 64 << 20;
        w.strict_t1_tail = false;
        let enqueue = |prompt: &[u32], tenant, ephemeral, cancelled| {
            let (done_tx, rx) = std::sync::mpsc::sync_channel(1);
            let gp = GenParams {
                session: Some("team".into()),
                sam_scope: st.sam_scope(tenant, Some("team"), ephemeral),
                ephemeral,
                sampling: SamplingParams {
                    seed: 1234,
                    ..Default::default()
                },
                n_predict: 3,
                ignore_eos: true,
                spec_depth: Some(0),
                cancel: Some(Arc::new(AtomicBool::new(cancelled))),
                ..Default::default()
            };
            st.batch.q.lock().unwrap().pending.push_back(PendingReq {
                lease: None,
                hashes: None,
                prompt: prompt.to_vec(),
                gp,
                queued: Instant::now(),
                done_tx,
                on_partial: Box::new(|_| true),
            });
            st.batch.pending_count.fetch_add(1, Release);
            rx
        };
        let run = |w: &mut Worker<OxeEngine>, prompt: &[u32], tenant, ephemeral, cancelled| {
            w.trace_logits = Some(Vec::new());
            let rx = enqueue(prompt, tenant, ephemeral, cancelled);
            drive_oxe_batch(&st, w);
            rx.recv().unwrap()
        };
        let bits = |w: &Worker<OxeEngine>| {
            let rows = w.trace_logits.as_ref().unwrap();
            assert_eq!(rows.len(), 3);
            assert!(rows.iter().all(|v| v.len() == w.engine.n_vocab()));
            rows.iter()
                .flatten()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>()
        };
        let a = run(w, &p, 7, false, false).unwrap();
        let reference = bits(w);
        assert_eq!(a.timings.cache_n, 0);
        let b = run(w, &p, 8, false, false).unwrap();
        assert_eq!(b.timings.cache_n, 0);
        assert_eq!(a.tokens, b.tokens);
        assert_eq!(bits(w), reference);
        assert_eq!(run(w, &p, 7, true, false).unwrap().timings.cache_n, 0);
        assert!(matches!(
            run(w, &p, 7, false, true),
            Err(GenError::Cancelled)
        ));
        for _ in 0..6 {
            let hit = run(w, &p, 7, false, false).unwrap();
            assert_eq!(hit.timings.resume_src, "cow");
            assert_eq!(hit.timings.cache_n, p.len());
            assert_eq!(hit.timings.prompt_n, 0);
            assert_eq!(hit.tokens, a.tokens);
            assert_eq!(bits(w), reference);
            eprintln!("COW resume_ms={}", hit.timings.resume_ms);
        }
        let peers: Vec<_> = (0..4).map(|_| enqueue(&p, 7, false, false)).collect();
        drive_oxe_batch(&st, w);
        for rx in peers {
            let hit = rx.recv().unwrap().unwrap();
            assert_eq!((hit.timings.resume_src, hit.timings.prompt_n), ("cow", 0));
            assert_eq!(hit.tokens, a.tokens);
        }
        let mut tail = p.clone();
        tail[515] += 1;
        let hit = run(w, &tail, 7, false, false).unwrap();
        assert_eq!(hit.timings.cache_n, 512);
        assert_eq!(hit.timings.prompt_n, 17);
        let partial = bits(w);
        // A divergent request arrives *after* prefill. The first token
        // callback publishes it for the next boundary with no timing race.
        w.engine.reset_http_test();
        let first = enqueue(&p, 7, false, false);
        let late = enqueue(&tail, 7, false, false);
        {
            let mut q = st.batch.q.lock().unwrap();
            let mut follower = q.pending.pop_back();
            st.batch.pending_count.store(1, Release);
            let state = Arc::clone(&st);
            q.pending.front_mut().unwrap().on_partial = Box::new(move |_| {
                if let Some(req) = follower.take() {
                    state.batch.q.lock().unwrap().pending.push_back(req);
                    state.batch.pending_count.store(1, Release);
                }
                true
            });
        }
        drive_oxe_batch(&st, w);
        assert_eq!(first.recv().unwrap().unwrap().tokens, a.tokens);
        let joined = late.recv().unwrap().unwrap();
        assert_eq!(joined.timings.cache_n, 512);
        assert_eq!(joined.tokens, hit.tokens);
        assert!(w.engine.reset_http_test() > 0);
        w.engine.cow_pool.limit = 0;
        let cold = run(w, &tail, 7, false, false).unwrap();
        assert_eq!(cold.timings.cache_n, 0);
        assert_eq!(cold.tokens, hit.tokens);
        assert_eq!(bits(w), partial);
        drop(g);
        drop(st);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn packed_cancel_recycles_private_slot() {
        let (st, dir) = make_minicpm5_state("packed-cancel", false, 2);
        let mut w = st.lock_worker();
        let slot = w.engine.alloc_batch_slot().unwrap();
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let req = PendingReq {
            lease: None,
            hashes: None,
            prompt: vec![2; 768],
            gp: GenParams {
                cancel: Some(Arc::new(AtomicBool::new(true))),
                ..Default::default()
            },
            queued: Instant::now(),
            on_partial: Box::new(|_| true),
            done_tx: tx,
        };
        let mut pool = Vec::new();
        packed::run(
            &st,
            &mut w,
            vec![packed::Lane {
                req,
                slot,
                logits: Arc::from([]),
            }],
            &mut Vec::new(),
            &mut pool,
            0,
        );
        assert!(matches!(rx.recv(), Ok(Err(GenError::Cancelled))));
        assert_eq!(pool.len(), 1);
        drop(w);
        drop(st);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn cow_sealed_state_and_logits_zero_ulp() {
        use crate::cow_pool::Request;
        let (st, dir) = make_minicpm5_state("cow-bits", false, 4);
        let mut guard = st.lock_worker();
        let e = &mut guard.engine;
        e.cow_pool.limit = 64 << 20;
        #[cfg(all(feature = "npu-prefill", target_os = "linux"))]
        e.enable_test_attention(&dir.join("minicpm5.gguf"));
        let p: Vec<u32> = (0..544).map(|i| 2 + i % 55).collect();
        let scope = st.sam_scope(7, Some("bits"), false).unwrap();
        let other = st.sam_scope(8, Some("bits"), false).unwrap();
        let hashes = std::sync::OnceLock::from(oxe_core::prefix_hash::Digests::compute(&p));
        let key = Request {
            hashes: Some(&hashes),
            scope: &scope,
            tokens: &p,
            ubatch: 64,
            strict_tail: false,
            splits: &[],
        };
        let state = |e: &OxeEngine| {
            let mut v = vec![];
            e.core_engine().write_state(&mut v).unwrap();
            v
        };
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for chunk in p[..384].chunks(128) {
            e.prefill_quiet(chunk).unwrap();
        }
        assert!(e.can_fork(64));
        let branch = e.fork_batch(1).unwrap().pop().unwrap();
        e.prefill_quiet(&p[384..512]).unwrap();
        #[cfg(all(feature = "npu-prefill", target_os = "linux"))]
        {
            let stats = e.core_engine().npu_prefill_stats().unwrap();
            assert!(stats.calls > 0 && stats.attn_calls > 0 && stats.first_error.is_none());
            eprintln!("NPU calls={} attn={}", stats.calls, stats.attn_calls);
        }
        let prefix = state(e);
        let logits = e.prefill(&p[512..]).unwrap().to_vec();
        let lg = bits(&logits);
        let full = state(e);
        // With only a full image in the pool, a divergent question must
        // resume at the last common quiet call and discard the old logits.
        e.capture_cow(&key, Some(&logits), 0);
        let mut question = p.clone();
        question[520] += 1;
        let divergent = Request {
            hashes: None,
            tokens: &question,
            ..key
        };
        assert!(e
            .checkout_cow(
                &Request {
                    scope: &other,
                    ..divergent
                },
                0
            )
            .is_none());
        let (kv, saved) = e.checkout_cow(&divergent, 0).unwrap();
        assert_eq!(kv.pos(), 512);
        assert!(saved.is_empty());
        e.adopt_cow(kv);
        assert!(prefix == state(e));
        assert_eq!(lg, bits(e.prefill(&p[512..]).unwrap()));
        assert!(full == state(e));
        e.clear_cow_pool();
        assert!(e.cow_pool.is_empty());
        assert!(e.checkout_cow(&divergent, 0).is_none());
        let next = bits(e.decode(17).unwrap());
        // The last FFN row and output head must not change KV. Exercise
        // the final-to-quiet direction with actual host state and logits.
        e.adopt_cow(branch.kv);
        let final_logits = e.prefill(&p[384..512]).unwrap().to_vec();
        assert!(prefix == state(e));
        let exact = Request {
            tokens: &p[..512],
            ..key
        };
        e.capture_cow(&exact, Some(&final_logits), 0);
        let (_, saved) = e.checkout_cow(&exact, 0).unwrap();
        assert_eq!(bits(&saved), bits(&final_logits));
        assert!(e
            .checkout_cow(
                &Request {
                    scope: &other,
                    ..key
                },
                0
            )
            .is_none());
        assert!(e
            .checkout_cow(
                &Request {
                    strict_tail: true,
                    ..key
                },
                0
            )
            .is_none());
        assert!(e.checkout_cow(&Request { ubatch: 32, ..key }, 0).is_none());
        assert!(e
            .checkout_cow(
                &Request {
                    splits: &[13],
                    ..key
                },
                0
            )
            .is_none());
        e.reset();
        e.prefill(&[2, 3, 4]).unwrap();
        let (kv, _) = e.checkout_cow(&key, 0).unwrap();
        e.adopt_cow(kv);
        assert!(prefix == state(e));
        assert_eq!(lg, bits(e.prefill(&p[512..]).unwrap()));
        assert!(full == state(e));
        assert_eq!(next, bits(e.decode(17).unwrap()));
        // Replace the LRU under a one-image budget using the same pristine KV.
        let (kv, _) = e.checkout_cow(&key, 0).unwrap();
        e.adopt_cow(kv);
        e.cow_pool.limit = crate::cow_pool::resident(e.core_engine(), 512) + 32768;
        let foreign = Request {
            scope: &other,
            ..key
        };
        e.capture_cow(&foreign, None, 0);
        assert!(e.checkout_cow(&key, 0).is_none());
        assert!(e
            .checkout_cow(
                &Request {
                    tokens: &p[..512],
                    ..foreign
                },
                0
            )
            .is_none());
        assert!(e.checkout_cow(&foreign, 0).is_some());
        drop(guard);
        drop(st);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn strict_fifo_does_not_skip_serial_requests() {
        use crate::engine::FastConfig;
        let batch = BatchCoordinator::new(8);
        for mode in [
            FastMode::NearLossless(FastConfig::default_near_lossless()),
            FastMode::Turbo(FastConfig::default_turbo()),
            FastMode::Strict,
        ] {
            let (done_tx, _) = std::sync::mpsc::sync_channel(1);
            batch.q.lock().unwrap().pending.push_back(PendingReq {
                lease: None,
                hashes: None,
                prompt: vec![1, 2],
                gp: GenParams {
                    fast_mode: mode,
                    n_predict: 3,
                    ..Default::default()
                },
                queued: Instant::now(),
                done_tx,
                on_partial: Box::new(|_| true),
            });
        }
        for _ in 0..2 {
            assert!(batch.next_budget(32, false).is_none());
            assert!(batch.pop_pending().unwrap().gp.fast_mode.is_fast());
        }
        assert_eq!(batch.next_budget(32, false), Some((5, 0)));
    }

    #[test]
    fn cohort_overlap_and_fair_rounds() {
        for b in 2usize..=32 {
            let mut slots: Vec<_> = (0..b)
                .map(|i| {
                    let mut slot = make_slot(FastMode::Strict);
                    slot.prompt = vec![i as u32];
                    slot.affinity.routes = [0xff << (8 * (i % 2)); 4];
                    slot
                })
                .collect();
            let width = b.div_ceil(b.div_ceil(16));
            let touches = |slots: &[ActiveSlot]| {
                slots
                    .chunks(width)
                    .map(|c| {
                        c.iter()
                            .fold(0, |mask, s| mask | s.affinity.routes[0])
                            .count_ones()
                    })
                    .sum::<u32>()
            };
            let before = touches(&slots);
            group_round(&mut slots, width);
            if b == 32 {
                assert_eq!((before, touches(&slots)), (32, 16));
            }
            assert_eq!(slots[0].prompt, [0]);
            let mut seen = vec![0; b];
            for slot in slots.chunks(width).flatten() {
                seen[slot.prompt[0] as usize] += 1;
            }
            assert_eq!(seen, vec![1; b]);
        }
        let a = Affinity::new(&[1; 65]);
        assert!(a.score(Affinity::new(&[1; 70])) > a.score(Affinity::new(&[2; 70])));
    }

    #[test]
    fn wide_admission_caps_and_overflow() {
        let ctx = 8192;
        let slot = (128 << 20) + history_bytes(ctx, 0);
        for width in [16, 32] {
            let free = crate::cow_pool::reserve(ctx) + width * slot;
            for n in 1..=33 {
                assert_eq!(fits(Some(free), ctx, (n - 1) * slot, slot), n <= width);
            }
            assert!(!fits(Some(free - 1), ctx, (width - 1) * slot, slot));
        }
        assert!(!fits(None, ctx, 0, 0));
        assert!(!fits(Some(usize::MAX), ctx, usize::MAX, 1));
    }

    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    #[test]
    fn wide_cold_parity() {
        let (st, dir) = make_minicpm5_state("wide", false, 32);
        let mut worker = st.lock_worker();
        let w = &mut *worker;
        let mut refs = vec![];
        for i in 0..32 {
            let mut prompt = vec![2, 3, 4, 5, 6, 7, 8, 9];
            prompt.extend(std::iter::repeat_n(10 + i, 1 + i as usize % 5));
            let gp = GenParams {
                n_predict: 4 + i as i64 % 3,
                ignore_eos: true,
                cache_prompt: true,
                sampling: SamplingParams {
                    temperature: 0.,
                    seed: i as u64,
                    ..Default::default()
                },
                ..Default::default()
            };
            w.cache.reset(&mut w.engine);
            let mut cold = gp.clone();
            cold.spec_depth = Some(0);
            let result = w.generate(&st.tok, &prompt, &cold, &mut |_| true).unwrap();
            let mut kv = vec![];
            w.engine.core_engine().write_state(&mut kv).unwrap();
            refs.push((prompt, gp, result, kv));
        }
        for b in 1..=32 {
            w.cache.reset(&mut w.engine);
            w.engine.reset_http_test();
            st.batch.peak_active.store(0, Release);
            let mut clients = vec![];
            for (prompt, gp, ..) in refs.iter().take(b) {
                let (done_tx, rx) = std::sync::mpsc::sync_channel(1);
                st.batch.q.lock().unwrap().pending.push_back(PendingReq {
                    lease: None,
                    hashes: None,
                    prompt: prompt.clone(),
                    gp: gp.clone(),
                    queued: Instant::now(),
                    done_tx,
                    on_partial: Box::new(|_| true),
                });
                clients.push(rx);
            }
            st.batch.pending_count.store(b, Release);
            drive_oxe_batch(&st, w);
            if b > 1 {
                assert_eq!(st.batch.peak_active.load(Ordering::Relaxed), b);
            }
            for (i, rx) in clients.into_iter().enumerate() {
                let got = rx.recv().unwrap().unwrap();
                let (_, _, cold, kv) = &refs[i];
                assert_eq!(got.tokens, cold.tokens, "B={b} slot={i}");
                assert_eq!(got.text, cold.text, "B={b} slot={i}");
                assert!(
                    &w.engine.http_states.as_ref().unwrap()[&(i as u64)] == kv,
                    "KV B={b} slot={i}"
                );
            }
            eprintln!("cold parity B={b}");
        }
        drop(worker);
        drop(st);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn wide_cow_cancel_and_late_join() {
        let (st, dir) = make_minicpm5_state("wide-cow", false, 32);
        let prompt = spec_prompt(0, false, false);
        let mut gp = GenParams {
            session: Some("wide".into()),
            sam_scope: st.sam_scope(7, Some("wide"), false),
            n_predict: 6,
            ignore_eos: true,
            spec_depth: Some(0),
            sampling: SamplingParams {
                temperature: 0.,
                ..Default::default()
            },
            ..Default::default()
        };
        let cold = run_isolated_b1(&st, &prompt, gp.clone());
        gp.spec_depth = None;
        let mut worker = st.lock_worker();
        let w = &mut *worker;
        for b in [4, 8, 12, 16, 32] {
            w.cache.reset(&mut w.engine);
            st.batch.peak_active.store(0, Release);
            st.batch.forked.store(0, Release);
            let mut clients = vec![];
            let mut late = None;
            for i in (0..=b).rev() {
                let (done_tx, rx) = std::sync::mpsc::sync_channel(1);
                clients.push((i, rx));
                let mut join = if i == 0 { late.take() } else { None };
                let owner = Arc::downgrade(&st);
                let pending = PendingReq {
                    lease: None,
                    hashes: None,
                    prompt: prompt.clone(),
                    gp: gp.clone(),
                    queued: Instant::now(),
                    done_tx,
                    on_partial: Box::new(move |p| {
                        if i == 0 && p.n_decoded == 2 {
                            let owner = owner.upgrade().unwrap();
                            owner
                                .batch
                                .q
                                .lock()
                                .unwrap()
                                .pending
                                .push_back(join.take().unwrap());
                            owner.batch.pending_count.fetch_add(1, Release);
                            return false;
                        }
                        true
                    }),
                };
                if i == b {
                    late = Some(pending);
                } else {
                    st.batch.q.lock().unwrap().pending.push_front(pending);
                }
            }
            st.batch.pending_count.store(b, Release);
            drive_oxe_batch(&st, w);
            let peak = st.batch.peak_active.load(Ordering::Relaxed);
            let forks = st.batch.forked.load(Ordering::Relaxed);
            eprintln!("queued={b} peak={peak} forks={forks}");
            if crate::cow_pool::headroom().is_some_and(|n| n > 1 << 30) {
                assert_eq!(peak, b);
                assert_eq!(forks, b - 1);
            }
            for (i, rx) in clients {
                let result = rx.recv().unwrap();
                if i == 0 {
                    assert!(matches!(result, Err(GenError::Cancelled)));
                    continue;
                }
                let got = result.unwrap();
                assert_eq!(got.tokens, cold.tokens);
                assert_eq!(got.text, cold.text);
            }
        }
        drop(worker);
        drop(st);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn qwen4_auto_and_explicit_opt_out() {
        assert!(qwen4_multi_batch(None));
        assert!(qwen4_multi_batch(Some("1".as_ref())));
        for value in ["0", "", "true", "2"] {
            assert!(!qwen4_multi_batch(Some(value.as_ref())));
        }
    }

    #[test]
    fn batch_env_parser_and_startup_check() {
        for key in ["OXE_PACKED_PREFILL", "OXE_ADAPTIVE_BATCH"] {
            for value in ["0", "1", "2"] {
                let env = crate::startup_check::check_env(&[(key.into(), value.into())]);
                assert_eq!(env.errors.is_empty(), value != "2");
            }
        }
        assert_eq!(http_limit("off", Some("8")), 1);
        assert_eq!(http_limit("on", None), 32);
        assert_eq!(http_limit("auto", None), 4);
        assert_eq!(http_limit("on", Some("off")), 1);
        assert_eq!(http_limit("on", Some("2")), 2);
        for (mode, us, valid) in [
            ("on", "250", true),
            ("auto", "0", true),
            ("off", "1", true),
            ("yes", "0", false),
            ("on", "251", false),
        ] {
            let result = crate::startup_check::check_env(&[
                ("OXE_HTTP_BATCH".into(), mode.into()),
                ("OXE_HTTP_BATCH_US".into(), us.into()),
            ]);
            assert_eq!(result.errors.is_empty(), valid);
        }
        assert_eq!(parse_batch_max_seqs("auto").unwrap(), 4);
        assert_eq!(parse_batch_max_seqs("").unwrap(), 4);
        assert_eq!(parse_batch_max_seqs("off").unwrap(), 1);
        assert_eq!(parse_batch_max_seqs("0").unwrap(), 1);
        assert_eq!(parse_batch_max_seqs("1").unwrap(), 1);
        assert_eq!(parse_batch_max_seqs("2").unwrap(), 2);
        assert_eq!(parse_batch_max_seqs("3").unwrap(), 3);
        assert_eq!(parse_batch_max_seqs("4").unwrap(), 4);
        assert_eq!(parse_batch_max_seqs("8").unwrap(), 8);
        assert_eq!(parse_batch_max_seqs("32").unwrap(), 32);
        assert!(parse_batch_max_seqs("33").is_err());
        assert!(parse_batch_max_seqs("bogus").is_err());

        let rep = crate::startup_check::check_env(&[("OXE_BATCH_MAX_SEQS".into(), "4".into())]);
        assert!(rep.errors.is_empty(), "unexpected errors: {:?}", rep.errors);
        let bad = crate::startup_check::check_env(&[("OXE_BATCH_MAX_SEQS".into(), "33".into())]);
        assert!(!bad.errors.is_empty());
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    #[cfg_attr(
        not(target_arch = "aarch64"),
        ignore = "requires the ARM64 model engine"
    )]
    fn batch_b2_and_b4_greedy_bit_exact_mixed_lengths() {
        let prompts: [Vec<u32>; 4] = [
            vec![2, 5, 9, 13],
            vec![3, 7, 11, 15, 19, 23, 27, 31, 35],
            vec![
                4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 6, 10,
            ],
            vec![
                5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 3, 6, 9, 12, 18, 21, 24, 27, 33, 36,
                39, 42, 48, 51, 54, 57, 61,
            ],
        ];
        for with_dspark in [false, true] {
            let (st_ref, dir_ref) = make_minicpm5_state(
                if with_dspark { "ref-ds" } else { "ref-plain" },
                with_dspark,
                1,
            );
            st_ref.lock_worker().msg_split = true;
            let make_gp = |p: &[u32]| {
                let mid = (p.len() / 2).max(1);
                GenParams {
                    n_predict: 18,
                    ignore_eos: true,
                    cache_prompt: false,
                    msg_starts: vec![0, mid],
                    first_user: Some(mid),
                    sampling: SamplingParams {
                        temperature: 0.0,
                        ..SamplingParams::default()
                    },
                    ..GenParams::default()
                }
            };
            let mut ref_res = Vec::new();
            for p in &prompts {
                ref_res.push(run_isolated_b1(&st_ref, p, make_gp(p)));
            }
            drop(st_ref);
            std::fs::remove_dir_all(&dir_ref).ok();

            for (batch_n, packed) in [(2usize, false), (4, false), (4, true)] {
                let (mut st, dir) = make_minicpm5_state(
                    &format!("b{batch_n}-ds{}", with_dspark as u8),
                    with_dspark,
                    batch_n,
                );
                Arc::get_mut(&mut st).unwrap().batch.packed = packed;
                st.lock_worker().msg_split = true;
                let bar = Arc::new(Barrier::new(batch_n));
                let mut handles = Vec::new();
                for p in prompts.iter().take(batch_n) {
                    let st_c = st.clone();
                    let bar_c = bar.clone();
                    let prompt = p.clone();
                    let gp = make_gp(p);
                    handles.push(std::thread::spawn(move || {
                        bar_c.wait();
                        run_batched(&st_c, prompt, gp, Instant::now(), |_| true).unwrap()
                    }));
                }
                for (s, h) in handles.into_iter().enumerate() {
                    let got = h.join().unwrap();
                    assert_eq!(
                        got.tokens, ref_res[s].tokens,
                        "B={batch_n} dspark={with_dspark} slot {s} token mismatch"
                    );
                    assert_eq!(
                        got.text, ref_res[s].text,
                        "B={batch_n} dspark={with_dspark} slot {s} text mismatch"
                    );
                }
                drop(st);
                std::fs::remove_dir_all(&dir).ok();
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    #[cfg_attr(
        not(target_arch = "aarch64"),
        ignore = "requires the ARM64 model engine"
    )]
    fn batch_mixed_cancellation_slot0_leaves_slot1_bit_exact() {
        let p0 = vec![2u32, 6, 10, 14, 18, 22, 26];
        let p1 = vec![3u32, 9, 15, 21, 27, 33, 39, 45, 51, 57, 4, 8];

        let (st, dir) = make_minicpm5_state("cancel", true, 2);
        let gp_ref = GenParams {
            n_predict: 24,
            ignore_eos: true,
            cache_prompt: false,
            sampling: SamplingParams {
                temperature: 0.0,
                ..SamplingParams::default()
            },
            ..GenParams::default()
        };
        let ref1 = run_isolated_b1(&st, &p1, gp_ref);

        let bar = Arc::new(Barrier::new(2));
        let st0 = st.clone();
        let b0 = bar.clone();
        let p0_c = p0.clone();
        let h0 = std::thread::spawn(move || {
            let cancel = Arc::new(AtomicBool::new(false));
            let cancel_cb = cancel.clone();
            let gp = GenParams {
                n_predict: 40,
                ignore_eos: true,
                cache_prompt: false,
                cancel: Some(cancel),
                sampling: SamplingParams {
                    temperature: 0.0,
                    ..SamplingParams::default()
                },
                ..GenParams::default()
            };
            b0.wait();
            run_batched(&st0, p0_c, gp, Instant::now(), move |part| {
                if part.n_decoded >= 5 {
                    cancel_cb.store(true, Ordering::SeqCst);
                    return false;
                }
                true
            })
        });

        let st1 = st.clone();
        let b1 = bar.clone();
        let p1_c = p1.clone();
        let h1 = std::thread::spawn(move || {
            let gp = GenParams {
                n_predict: 24,
                ignore_eos: true,
                cache_prompt: false,
                sampling: SamplingParams {
                    temperature: 0.0,
                    ..SamplingParams::default()
                },
                ..GenParams::default()
            };
            b1.wait();
            run_batched(&st1, p1_c, gp, Instant::now(), |_| true)
        });

        let r0 = h0.join().unwrap();
        let r1 = h1.join().unwrap().unwrap();
        assert!(
            matches!(r0, Err(GenError::Cancelled)),
            "slot 0 must report Cancelled, got {r0:?}"
        );
        assert_eq!(
            r1.tokens, ref1.tokens,
            "slot 1 must remain 100% bit-exact after slot 0 cancels mid-generation"
        );
        assert_eq!(r1.text, ref1.text);
        drop(st);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    #[cfg_attr(
        not(target_arch = "aarch64"),
        ignore = "requires the ARM64 model engine"
    )]
    fn batch_slot_recycling_and_zero_cross_tenant_leakage() {
        let prompts: [Vec<u32>; 6] = [
            vec![2, 4, 6, 8, 10],
            vec![3, 6, 9, 12, 15, 18, 21],
            vec![5, 10, 15, 20, 25, 30, 35, 40],
            vec![7, 14, 21, 28, 35, 42, 49, 56, 63],
            vec![11, 22, 33, 44, 55, 12],
            vec![13, 26, 39, 52, 17, 34, 51, 19, 38, 57],
        ];
        let (st, dir) = make_minicpm5_state("recycle", true, 2);
        let mut refs = Vec::new();
        for p in &prompts {
            let gp = GenParams {
                n_predict: 14,
                ignore_eos: true,
                cache_prompt: false,
                sampling: SamplingParams {
                    temperature: 0.0,
                    ..SamplingParams::default()
                },
                ..GenParams::default()
            };
            refs.push(run_isolated_b1(&st, p, gp));
        }

        // Run 3 consecutive B=2 waves (including uneven n_predict so slots recycle mid-flight)
        // on the SAME State<OxeEngine> and verify zero cross-tenant leakage!
        for wave in 0..3 {
            let i0 = wave * 2;
            let i1 = wave * 2 + 1;
            let bar = Arc::new(Barrier::new(2));
            let mut hs = Vec::new();
            for &idx in &[i0, i1] {
                let st_c = st.clone();
                let bar_c = bar.clone();
                let pr = prompts[idx].clone();
                hs.push((
                    idx,
                    std::thread::spawn(move || {
                        let gp = GenParams {
                            n_predict: 14,
                            ignore_eos: true,
                            cache_prompt: false,
                            sampling: SamplingParams {
                                temperature: 0.0,
                                ..SamplingParams::default()
                            },
                            ..GenParams::default()
                        };
                        bar_c.wait();
                        run_batched(&st_c, pr, gp, Instant::now(), |_| true).unwrap()
                    }),
                ));
            }
            for (idx, h) in hs {
                let got = h.join().unwrap();
                assert_eq!(
                    got.tokens, refs[idx].tokens,
                    "wave {wave} prompt {idx} leaked or diverged after slot recycling"
                );
            }
        }
        drop(st);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    #[cfg_attr(
        not(target_arch = "aarch64"),
        ignore = "requires the ARM64 model engine"
    )]
    fn batch_seeded_temperature_gt_zero_parity() {
        let prompts: [Vec<u32>; 4] = [
            vec![2, 8, 14, 20, 26],
            vec![3, 11, 19, 27, 35, 43, 51],
            vec![4, 12, 20, 28, 36, 44, 52, 60, 5],
            vec![6, 13, 21, 29, 37, 45, 53, 61, 7, 15, 23],
        ];
        let seeds = [101u32, 202, 303, 404];
        let (st, dir) = make_minicpm5_state("seeded-temp", false, 4);

        let make_gp = |seed: u32| GenParams {
            n_predict: 16,
            ignore_eos: true,
            cache_prompt: false,
            n_probs: 3,
            sampling: SamplingParams {
                temperature: 0.85,
                top_k: 16,
                top_p: 0.9,
                min_p: 0.05,
                seed: seed as u64,
                ..SamplingParams::default()
            },
            ..GenParams::default()
        };

        let refs: Vec<GenResult> = (0..4)
            .map(|s| run_isolated_b1(&st, &prompts[s], make_gp(seeds[s])))
            .collect();

        let bar = Arc::new(Barrier::new(4));
        let mut hs = Vec::new();
        for s in 0..4 {
            let st_c = st.clone();
            let bar_c = bar.clone();
            let pr = prompts[s].clone();
            let gp = make_gp(seeds[s]);
            hs.push(std::thread::spawn(move || {
                bar_c.wait();
                run_batched(&st_c, pr, gp, Instant::now(), |_| true).unwrap()
            }));
        }
        for (s, h) in hs.into_iter().enumerate() {
            let got = h.join().unwrap();
            assert_eq!(
                got.tokens, refs[s].tokens,
                "seeded T>0 slot {s} token mismatch vs isolated B=1"
            );
            assert_eq!(got.probs.len(), refs[s].probs.len());
            for (a, b) in got.probs.iter().zip(refs[s].probs.iter()) {
                assert_eq!(a.id, b.id);
                assert_eq!(a.prob.to_bits(), b.prob.to_bits());
            }
        }
        drop(st);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[cfg(target_arch = "aarch64")]
    fn spec_prompt(i: u32, shared: bool, dspark: bool) -> Vec<u32> {
        let mut prompt = if shared {
            (0..143).map(|j| 2 + (j * 13) % 59).collect::<Vec<u32>>()
        } else {
            vec![8 + i, 2, 5, 9, 13, 6, 11, 15, 19]
        };
        if !dspark {
            // The fixture predicts 27 after this suffix. The earlier
            // occurrence offers seven rows with mixed acceptance.
            prompt.extend([6, 11, 15, 19, 27, 31, 52, 54, 33, 17, 61, 59, 6, 11, 15, 19]);
        }
        prompt
    }

    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    #[test]
    fn batch_spec_cold_parity() {
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for dspark in [true, false] {
            let (mut st, dir) = make_minicpm5_state("batch-spec", dspark, 16);
            Arc::get_mut(&mut st).unwrap().batch.spec = if dspark {
                BatchSpec::On
            } else {
                BatchSpec::Auto
            };
            for shared in [false, true] {
                let mut refs = Vec::new();
                let mut w = st.lock_worker();
                let w = &mut *w;
                for i in 0..16 {
                    let prompt = spec_prompt(i, shared, dspark);
                    let gp = GenParams {
                        session: Some("parity".into()),
                        sam_scope: shared.then(|| st.sam_scope(7, Some("parity"), false).unwrap()),
                        n_predict: 9,
                        ignore_eos: true,
                        cache_prompt: true,
                        sampling: SamplingParams {
                            temperature: 0.0,
                            seed: i as u64,
                            ..Default::default()
                        },
                        ..Default::default()
                    };
                    let mut cold = gp.clone();
                    cold.spec_depth = Some(0);
                    cold.sam_scope = None;
                    w.cache = crate::cache::PrefixCache::new(4);
                    w.cache.reset(&mut w.engine);
                    let mut stream = vec![];
                    let result = w
                        .generate(&st.tok, &prompt, &cold, &mut |p| {
                            stream.push((p.token, p.n_decoded, p.text));
                            true
                        })
                        .unwrap();
                    let first = bits(w.cache.cached_prompt_logits(&prompt).unwrap());
                    let mut kv = vec![];
                    w.engine.core_engine().write_state(&mut kv).unwrap();
                    assert_eq!(result.timings.cache_n, 0);
                    refs.push((prompt, gp, result, stream, first, kv));
                }
                for b in 2..=16 {
                    w.cache = crate::cache::PrefixCache::new(4);
                    w.cache.reset(&mut w.engine);
                    w.engine.reset_http_test();
                    w.trace_logits = Some(vec![]);
                    st.batch.peak_verified.store(0, Release);
                    st.batch.peak_rows.store(0, Release);
                    let mut clients = vec![];
                    for (prompt, gp, ..) in refs.iter().take(b) {
                        let (done_tx, rx) = std::sync::mpsc::sync_channel(1);
                        let (tx, stream) = std::sync::mpsc::channel();
                        st.batch.q.lock().unwrap().pending.push_back(PendingReq {
                            lease: None,
                            hashes: None,
                            prompt: prompt.clone(),
                            gp: gp.clone(),
                            queued: Instant::now(),
                            done_tx,
                            on_partial: Box::new(move |p| {
                                tx.send((p.token, p.n_decoded, p.text)).is_ok()
                            }),
                        });
                        clients.push((rx, stream));
                    }
                    st.batch.pending_count.store(b, Release);
                    drive_oxe_batch(&st, w);
                    assert_eq!(st.batch.peak_verified.load(Ordering::Relaxed), b);
                    let peak = st.batch.peak_rows.load(Ordering::Relaxed);
                    assert!(peak >= b && peak <= w.engine.multi_slot_max_lanes());
                    if !dspark {
                        assert!(peak >= 16.min(w.engine.multi_slot_max_lanes()));
                    }
                    let rows = w.trace_logits.take().unwrap();
                    let states = w.engine.http_states.as_ref().unwrap();
                    for (i, (rx, stream)) in clients.into_iter().enumerate() {
                        let got = rx.recv().unwrap().unwrap();
                        let (_, _, cold, events, first, kv) = &refs[i];
                        assert_eq!(got.tokens, cold.tokens);
                        assert_eq!(got.text, cold.text);
                        assert_eq!(stream.try_iter().collect::<Vec<_>>(), *events);
                        assert_eq!(bits(&rows[i]), *first);
                        assert!(&states[&(i as u64)] == kv, "KV B={b} slot={i}");
                        if shared && i > 0 {
                            assert_eq!(got.timings.resume_src, "fork");
                        }
                        assert!(
                            b >= w.engine.multi_slot_max_lanes() || got.timings.draft_n > 0,
                            "B={b} slot={i}"
                        );
                        if !dspark && i == 0 && b < w.engine.multi_slot_max_lanes() {
                            assert!(got.timings.draft_n_accepted > 0);
                        }
                    }
                }
            }
            drop(st);
            std::fs::remove_dir_all(dir).unwrap();
        }
    }

    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    #[test]
    fn batch_spec_sse() {
        use crate::service::{handle_hints_with_key, Reply};
        use serde_json::{json, Value};
        async fn stream(
            st: Arc<State<OxeEngine>>,
            prompt: Vec<u32>,
            shared: bool,
            packed: bool,
        ) -> (Vec<Value>, u64) {
            let body = json!({"prompt":prompt, "max_tokens":9,
                    "ignore_eos":true,"temperature":0,"stream":true,"cache_prompt":shared && packed,
                    "speculative":packed})
            .to_string();
            let Reply::Stream(mut rx) = handle_hints_with_key(
                st,
                "POST",
                "/v1/completions",
                "",
                body.as_bytes(),
                shared.then(|| "sse".to_owned()),
                None,
                false,
                Default::default(),
                7,
            )
            .await
            else {
                panic!("expected SSE")
            };
            let mut choices = vec![];
            let mut drafted = 0;
            while let Some(frame) = rx.recv().await {
                for data in frame.lines().filter_map(|s| s.strip_prefix("data: ")) {
                    if data == "[DONE]" {
                        assert!(!choices.is_empty());
                        return (choices, drafted);
                    }
                    let v: Value = serde_json::from_str(data).unwrap();
                    assert!(v["choices"].is_array(), "{v}");
                    choices.push(v["choices"].clone());
                    drafted += v["timings"]["draft_n"].as_u64().unwrap_or(0);
                }
            }
            panic!("missing DONE")
        }
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        for dspark in [false, true] {
            let (mut st, dir) = make_minicpm5_state("batch-sse", dspark, 1);
            // Default auto-batch with default 250 ms fair slicing keeps solo
            // OxeEngine traffic on the zero-overhead fair/Worker::generate path.
            assert!(!st.uses_native_batch());
            assert_eq!(st.partial_stall(), st.stream_stall);
            Arc::get_mut(&mut st).unwrap().batch.spec = BatchSpec::On;
            for shared in [false, true] {
                st.batch.set_max_seqs(1);
                assert!(!st.uses_native_batch());
                assert_eq!(st.partial_stall(), st.stream_stall);
                let request = |i: usize, packed: bool| {
                    rt.spawn(stream(
                        st.clone(),
                        spec_prompt(i as u32, shared, dspark),
                        shared,
                        packed,
                    ))
                };
                let serial: Vec<_> = (0..8)
                    .map(|i| rt.block_on(request(i, false)).unwrap().0)
                    .collect();
                st.batch.set_max_seqs(8);
                assert!(st.uses_native_batch());
                assert_eq!(
                    st.partial_stall(),
                    Duration::ZERO,
                    "native batching must use nonblocking partial delivery even with default fair quantum"
                );
                for b in [2, 4, 8] {
                    let mut guard = st.lock_worker();
                    let w = &mut *guard;
                    w.cache = crate::cache::PrefixCache::new(4);
                    w.cache.reset(&mut w.engine);
                    w.engine.cow_pool.clear();
                    st.batch.forked.store(0, Release);
                    st.batch.peak_verified.store(0, Release);
                    let requests: Vec<_> = (0..b).map(|i| request(i, true)).collect();
                    let start = Instant::now();
                    while st.batch.pending_len() < b {
                        assert!(start.elapsed() < Duration::from_secs(30));
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    drop(guard);
                    for (i, req) in requests.into_iter().enumerate() {
                        let (choices, drafts) = rt.block_on(req).unwrap();
                        assert_eq!(choices, serial[i]);
                        assert!(drafts > 0);
                    }
                    assert_eq!(st.batch.peak_verified.load(Ordering::Relaxed), b);
                    assert_eq!(
                        st.batch.forked.load(Ordering::Relaxed),
                        if shared { b - 1 } else { 0 }
                    );
                }
            }
            drop(st);
            std::fs::remove_dir_all(dir).unwrap();
        }
        drop(rt);
    }

    fn make_slot(mode: FastMode) -> ActiveSlot {
        let (tx, _rx) = std::sync::mpsc::sync_channel(1);
        let gp = GenParams {
            fast_mode: mode,
            ..Default::default()
        };
        ActiveSlot {
            _lease: None,
            telemetry: None,
            adaptive: crate::adaptive_drafter::Controller::new("off", 1),
            ev: None,
            affinity: Affinity::default(),
            extra: None,
            primary_draft: OxeBatchDraft::new(),
            tool_sam: None,
            prompt: vec![2],
            sibling_hint: None,
            all_tokens: vec![2],
            gp,
            on_partial: Box::new(|_| true),
            done_tx: tx,
            sampler: Sampler::new(crate::sampling::SamplingParams::default()),
            guard: None,
            thinking_budget: None,
            forced_tool: None,
            dec: StreamDecoder::default(),
            generated: String::new(),
            n_sent: 0,
            tokens: Vec::new(),
            probs_all: Vec::new(),
            probs_sent: 0,
            n_decoded: 0,
            stop: StopType::None,
            stopping_word: String::new(),
            truncated: false,
            pending_tok: Some(2),
            fast_taint_pos: None,
            queue_ms: 0.0,
            cache_n: 0,
            prompt_n: 1,
            prompt_ms: 0.0,
            sampled_n: 0,
            t_decode_start: Instant::now(),
            draft_n: 0,
            draft_n_accepted: 0,
            resume_src: "cold",
            resume_ms: 0.0,
            cache_live_synced: false,
        }
    }

    #[test]
    fn adaptive_batch_respects_tail_and_defaults() {
        let batch = BatchCoordinator::new(8);
        assert!(!batch.adaptive && !batch.packed && batch.hasher.is_none());
        let mut driver = adaptive::Driver::new(8);
        let mut slots = [make_slot(FastMode::Strict)];
        let now = Instant::now();
        slots[0].n_decoded = 1;
        driver.tick_at(&mut slots, true, now);
        slots[0].n_decoded = 2;
        driver.tick_at(&mut slots, true, now + Duration::from_millis(1));
        assert_eq!(driver.limit(), 2);
        slots[0].sampled_n = 0;
        slots[0].prompt_ms = 3000.;
        driver.tick_at(&mut slots, true, now + Duration::from_millis(2));
        assert_eq!(driver.limit(), 1);
    }

    #[test]
    fn mixed_sweep_preserves_greedy_copy() {
        let mut slots = std::array::from_fn::<_, 4, _>(|_| {
            let mut slot = make_slot(FastMode::Strict);
            slot.gp = crate::tests::greedy();
            slot.gp.n_predict = 24;
            slot.gp.spec_depth = None;
            slot.prompt = vec![2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 2, 3, 4, 5, 6];
            slot.pending_tok = Some(7);
            slot.tokens = vec![7];
            slot.n_decoded = 1;
            slot
        });
        slots[1].gp.sampling.temperature = 0.7;
        slots[2].gp.n_probs = 1;
        slots[3].gp.spec_depth = Some(0);
        let limits = BatchSpec::Auto.budgets(64, slots.len());
        let chains = slots
            .each_mut()
            .map(|s| qwen4_driver::propose(s, 15, 64, limits, false));
        assert!(chains[0].tokens.starts_with(&[7, 8, 9, 10, 11]));
        for c in &chains[1..] {
            assert_eq!(c.tokens, [7]);
            assert_eq!(c.neural, 0);
        }
    }

    #[test]
    fn mixed_sweep_scopes_native_workspace_and_tool_proposals() {
        use crate::workspace_sam::{WorkspaceSamKey, WorkspaceSamScope, WorkspaceSamStore};
        let store = Arc::new(WorkspaceSamStore::new());
        let scope =
            |tenant| WorkspaceSamScope::new(WorkspaceSamKey::new(tenant, "test"), store.clone());
        scope(1).observe_tokens(&(1..=32).collect::<Vec<_>>());
        let mut slot = make_slot(FastMode::Strict);
        slot.gp = crate::tests::greedy();
        slot.gp.n_predict = 32;
        slot.gp.spec_depth = None;
        slot.prompt = (1..6).collect();
        slot.pending_tok = Some(6);
        slot.tokens = vec![6];
        slot.n_decoded = 1;
        for (tenant, ephemeral, expected) in [(1, false, 16), (2, false, 1), (1, true, 1)] {
            slot.gp.sam_scope = Some(scope(tenant));
            slot.gp.ephemeral = ephemeral;
            let c = qwen4_driver::propose(&mut slot, 5, 128, (16, 5), true);
            assert!(!c.tool);
            assert_eq!(c.tokens, (6..6 + expected).collect::<Vec<_>>());
        }

        let tok = crate::tests_hotfix::synthetic_tokenizer();
        slot.gp = crate::tool_sam::tests::schema();
        slot.gp.spec_depth = None;
        slot.tokens = tok.encode("<tool_call>\n", false, false);
        slot.pending_tok = slot.tokens.last().copied();
        let mut tool = crate::tool_sam::ToolSam::new(&tok, &[], &slot.gp);
        for &id in &slot.tokens {
            tool.commit(&tok, id);
        }
        slot.tool_sam = Some(Box::new(tool));
        let c = qwen4_driver::propose(&mut slot, 16, 128, (16, 5), true);
        assert!(c.tool);
        assert_eq!(c.neural, 0);
        assert_eq!(c.tokens.first().copied(), slot.pending_tok);
        assert_eq!(tok.decode(&c.tokens[1..], true), r#"{"name":"Edit","#);
    }

    #[test]
    fn batch_spec_budgets() {
        assert_eq!(BatchSpec::parse(" OFF "), BatchSpec::Off);
        assert_eq!(BatchSpec::parse(""), BatchSpec::Auto);
        assert_eq!(BatchSpec::parse("3,2,1"), BatchSpec::Auto);
        let custom = BatchSpec::parse("4,3,1,0");
        assert_eq!(custom.budgets(64, 1), (31, 4));
        assert_eq!(custom.budgets(64, 4), (15, 0));
        assert_eq!(custom.budgets(64, 12), (4, 0));
        for b in 2..=MAX_BATCH_SLOTS {
            for lanes in b..=MAX_BATCH_ROWS {
                let (k, neural) = BatchSpec::On.budgets(lanes, b);
                assert_eq!(neural, k);
                assert!(b * (k + 1) <= lanes);
                assert_eq!(BatchSpec::Off.budgets(lanes, b), (0, 0));
            }
        }
        for (i, expected) in [3, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1].into_iter().enumerate() {
            let (copy, neural) = BatchSpec::Auto.budgets(64, i + 1);
            assert_eq!(neural, expected);
            assert_eq!(copy, (64 / (i + 1) - 1).min(31));
        }
    }

    #[test]
    fn forest_serial_walk_and_sibling_rollback() {
        let tok = test_tokenizer(64, false);
        for b in 1..=16 {
            let mut slots: Vec<_> = (0..b)
                .map(|i| {
                    let mut s = make_slot(FastMode::Strict);
                    s.all_tokens = vec![2, 7, 10 + i as u32];
                    s.gp.n_predict = 10;
                    s
                })
                .collect();
            let ends: Vec<_> = (0..=b).map(|i| 3 * i).collect();
            let mut f = packed::Forest::build(&slots, &[2, 3, 4].repeat(b), &ends).unwrap();
            for (i, s) in slots.iter_mut().enumerate() {
                assert!(f.walk(i, 4, &[7, 4, 5]).is_none());
                assert_eq!(f.walk(i, 3, &[7, 4, 5]), Some((1, Some(10 + i as u32))));
                assert_eq!(f.walk(i, 3, &[9, 4, 5]), Some((1, None)));
                let winners = if i % 2 == 0 { [3, 4, 5] } else { [7, 4, 5] };
                let (n, _) = f.walk(i, 3, &winners).unwrap();
                let (keep, _) = s.verify_greedy(&tok, &[2, 3, 4], &winners[..n], 3, 128, 0);
                assert_eq!(keep, n);
                assert_eq!(s.tokens, winners[..n]);
                assert_eq!(s.pending_tok, Some(winners[n - 1]));
            }
        }
    }

    #[test]
    fn batch_spec_mixed_walk() {
        let tok = test_tokenizer(64, false);
        let mut slots = std::array::from_fn::<_, 4, _>(|_| make_slot(FastMode::Strict));
        slots[3].on_partial = Box::new(|p| p.n_decoded < 2);
        let cases = [
            ([2, 3, 4, 5], [3, 4, 5, 6], 4, SlotStep::Continue, Some(6)),
            ([2, 3, 4, 5], [7, 4, 5, 6], 1, SlotStep::Continue, Some(7)),
            ([2, 3, 1, 5], [3, 1, 5, 6], 2, SlotStep::Done, None),
            ([2, 3, 4, 5], [3, 4, 5, 6], 2, SlotStep::Cancelled, None),
        ];
        for (slot, (chain, winners, keep, status, pending)) in slots.iter_mut().zip(cases) {
            slot.gp.n_predict = 10;
            let (rows, result) = slot.verify_greedy(&tok, &chain, &winners, 10, 128, 0);
            assert_eq!(rows, keep);
            assert!(result == status);
            assert_eq!(slot.pending_tok, pending);
            assert_eq!(slot.tokens, winners[..keep]);
        }
        assert_eq!(slots[0].draft_n_accepted, 3);
        assert_eq!(slots[1].draft_n_accepted, 0);
        assert_eq!(slots[2].stop, StopType::Eos);
    }

    #[test]
    fn conservative_batch_mode_respects_strict_over_fast_over_turbo() {
        use crate::engine::FastConfig;
        let fast = FastMode::NearLossless(FastConfig::default_near_lossless());
        let turbo = FastMode::Turbo(FastConfig::default_turbo());
        // Turbo + Fast -> must NOT stay turbo; picks Fast's conservative thresholds.
        let mixed = [make_slot(turbo), make_slot(fast)];
        let got = resolve_conservative_batch_mode(&mixed);
        assert!(!got.is_turbo(), "turbo+fast must not run in turbo mode");
        assert!(got.is_fast());
        let cfg = got.config().unwrap();
        assert_eq!(cfg.moe_min_k, 0);
        assert_eq!(cfg.fast_vocab_cap, 0);
        assert_eq!(
            cfg.relax_delta,
            FastConfig::default_near_lossless().relax_delta
        );
        assert_eq!(
            cfg.fattn_mid_chunks,
            FastConfig::default_near_lossless().fattn_mid_chunks
        );

        // Turbo + Strict -> must run Strict.
        let with_strict = [make_slot(turbo), make_slot(FastMode::Strict)];
        assert_eq!(
            resolve_conservative_batch_mode(&with_strict),
            FastMode::Strict
        );
    }
}
