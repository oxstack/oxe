//! Resident text-generation counters shared by serial, sliced and batched workers.
use crate::generate::{GenParams, Timings};
use arc_swap::ArcSwapOption;
use oxe_control::status::{Acceptance, BatchWidth, Cascade, Latency, RuntimeTelemetry};
use oxe_control::status::{LastThroughput, ThroughputPhase, ThroughputTelemetry};
use std::sync::atomic::{
    AtomicU64, AtomicUsize,
    Ordering::{AcqRel, Acquire, Relaxed},
};
use std::sync::Mutex;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

static CLOCK: OnceLock<Instant> = OnceLock::new();
static LIVE: Counters = Counters::new();

fn now_us() -> u64 {
    CLOCK.get_or_init(Instant::now).elapsed().as_micros() as u64
}

fn rate(tokens: u64, elapsed_ms: f64) -> Option<f64> {
    if tokens == 0 || !elapsed_ms.is_finite() || elapsed_ms < 0.1 {
        return None;
    }
    let rounded = (tokens as f64 * 10_000.0 / elapsed_ms).round() / 10.0;
    rounded.is_finite().then_some(rounded)
}

#[derive(Default)]
struct MovingLatency {
    #[cfg(test)]
    observations: usize,
    last: f64,
    ema: f64,
    measured: bool,
}
impl MovingLatency {
    const fn new() -> Self {
        Self {
            #[cfg(test)]
            observations: 0,
            last: 0.,
            ema: 0.,
            measured: false,
        }
    }

    fn observe(&mut self, ms: f64) {
        #[cfg(test)]
        {
            self.observations += 1;
        }
        self.last = ms;
        self.ema = if self.measured {
            self.ema + (ms - self.ema) / 5.
        } else {
            ms
        };
        self.measured = true;
    }

    fn snapshot(&self) -> Option<Latency> {
        self.measured.then(|| Latency {
            last_ms: self.last.round() as u64,
            ema_ms: self.ema.round() as u64,
        })
    }
}

#[cfg(test)]
pub(crate) fn tool_observations() -> usize {
    LIVE.tool.lock().unwrap().observations
}

pub(crate) fn first_tool_call(started: Instant) {
    LIVE.tool
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .observe(started.elapsed().as_secs_f64() * 1000.);
}

// Exactly one batch driver holds the worker. Exclude waiting requests, parked
// fair-scheduler turns and speculative rows. Unwinding retires the width too.
pub(crate) struct Batch<'a>(&'a Counters);
impl Drop for Batch<'_> {
    fn drop(&mut self) {
        self.0.width.store(0, Relaxed);
    }
}

pub(crate) fn batch(width: usize) -> Batch<'static> {
    LIVE.batch(width)
}

#[derive(Default)]
struct Stage {
    proposed: AtomicU64,
    accepted: AtomicU64,
}

impl Stage {
    const fn new() -> Self {
        Self {
            proposed: AtomicU64::new(0),
            accepted: AtomicU64::new(0),
        }
    }
    fn record(&self, proposed: u64, accepted: u64) {
        if proposed != 0 {
            self.proposed.fetch_add(proposed, Relaxed);
            self.accepted.fetch_add(accepted, AcqRel);
        }
    }
    fn snapshot(&self) -> Option<Acceptance> {
        let accepted = self.accepted.load(Acquire);
        let proposed = self.proposed.load(Relaxed);
        (proposed > 0).then_some(Acceptance { accepted, proposed })
    }
}

/// Charge the selected verify tree once, excluding the anchor. External
/// tool blocks are already recorded by the generation loop.
#[cfg(feature = "flash")]
pub(crate) enum CascadeStage {
    Sam,
    ToolSam,
    DFlash2,
    Mtp,
}

#[cfg(feature = "flash")]
impl CascadeStage {
    pub fn record(self, proposed: usize, accepted: usize) {
        let record = match self {
            Self::Sam => sam,
            Self::ToolSam => tool_sam,
            Self::DFlash2 => dflash2,
            Self::Mtp => mtp,
        };
        record(proposed as u64, accepted as u64);
    }
}

pub(crate) fn sam(proposed: u64, accepted: u64) {
    LIVE.sam.record(proposed, accepted);
}
pub(crate) fn tool_sam(proposed: u64, accepted: u64) {
    LIVE.tool_sam.record(proposed, accepted);
}
pub(crate) fn dflash2(proposed: u64, accepted: u64) {
    LIVE.dflash2.record(proposed, accepted);
}
pub(crate) fn mtp(proposed: u64, accepted: u64) {
    LIVE.mtp.record(proposed, accepted);
}

struct Prefill {
    tokens: AtomicU64,
    elapsed_us: AtomicU64,
    measured: AtomicU64,
}

impl Prefill {
    const fn new() -> Self {
        Self {
            tokens: AtomicU64::new(0),
            elapsed_us: AtomicU64::new(0),
            measured: AtomicU64::new(0),
        }
    }

    fn rate(&self) -> Option<f64> {
        let elapsed_ms = self.elapsed_us.load(Relaxed) as f64 / 1000.0;
        let measured = self.measured.load(Relaxed).max(1);
        rate(
            self.tokens.load(Relaxed).saturating_mul(measured),
            elapsed_ms,
        )
    }
}

struct Counters {
    width: AtomicUsize,
    peak: AtomicUsize,
    ttft: Mutex<MovingLatency>,
    tool: Mutex<MovingLatency>,
    sam: Stage,
    tool_sam: Stage,
    dflash2: Stage,
    mtp: Stage,
    active: AtomicUsize,
    prefill: AtomicUsize,
    decode: AtomicUsize,
    prompt_tokens: AtomicU64,
    prompt_total: AtomicU64,
    cached_tokens: AtomicU64,
    generated_tokens: AtomicU64,
    decode_started_us: AtomicU64,
    ongoing_prefill: Prefill,
    completed_prefill: Prefill,
    last: ArcSwapOption<LastThroughput>,
}

impl Counters {
    const fn new() -> Self {
        Self {
            width: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            ttft: Mutex::new(MovingLatency::new()),
            tool: Mutex::new(MovingLatency::new()),
            sam: Stage::new(),
            tool_sam: Stage::new(),
            dflash2: Stage::new(),
            mtp: Stage::new(),
            active: AtomicUsize::new(0),
            prefill: AtomicUsize::new(0),
            decode: AtomicUsize::new(0),
            prompt_tokens: AtomicU64::new(0),
            prompt_total: AtomicU64::new(0),
            cached_tokens: AtomicU64::new(0),
            generated_tokens: AtomicU64::new(0),
            decode_started_us: AtomicU64::new(0),
            ongoing_prefill: Prefill::new(),
            completed_prefill: Prefill::new(),
            last: ArcSwapOption::const_empty(),
        }
    }

    fn batch(&self, width: usize) -> Batch<'_> {
        self.peak.fetch_max(width, Relaxed);
        self.width
            .store(width, std::sync::atomic::Ordering::Release);
        Batch(self)
    }

    fn runtime(&self) -> RuntimeTelemetry {
        let cascade = Cascade {
            sam: self.sam.snapshot(),
            tool_sam: self.tool_sam.snapshot(),
            dflash2: self.dflash2.snapshot(),
            mtp: self.mtp.snapshot(),
        };
        RuntimeTelemetry {
            cascade: (cascade != Cascade::default()).then_some(cascade),
            batch: Some(BatchWidth {
                active: self.width.load(Acquire),
                peak: self.peak.load(Relaxed),
            }),
            ttft: self
                .ttft
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .snapshot(),
            first_tool_call: self
                .tool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .snapshot(),
            ..Default::default()
        }
    }

    fn snapshot(&self) -> ThroughputTelemetry {
        let active_requests = self.active.load(Acquire);
        let last = self.last.load().as_deref().cloned();
        if active_requests == 0 {
            return ThroughputTelemetry {
                last,
                ..Default::default()
            };
        }
        let decoding = self.decode.load(Relaxed);
        let (phase, prefill_tok_s) = if self.prefill.load(Relaxed) > 0 || decoding == 0 {
            (ThroughputPhase::Prefill, self.ongoing_prefill.rate())
        } else {
            (ThroughputPhase::Decode, self.completed_prefill.rate())
        };
        let prompt_total = self.prompt_total.load(Relaxed);
        let generated_tokens = self.generated_tokens.load(Relaxed);
        // Estimate aggregate throughput from tokens over mean elapsed time,
        // so a cohort sharing a decode clock reports its combined tok/s.
        let decode_tok_s = if decoding > 0 {
            let elapsed_us = CLOCK
                .get()
                .map_or(0, |clock| clock.elapsed().as_micros() as u64)
                .saturating_mul(decoding as u64)
                .saturating_sub(self.decode_started_us.load(Relaxed));
            rate(
                generated_tokens,
                elapsed_us as f64 / (1000.0 * decoding as f64),
            )
        } else {
            None
        };
        ThroughputTelemetry {
            phase,
            silicon: None,
            runtime: None,
            active_requests,
            prompt_tokens: self.prompt_tokens.load(Relaxed).min(prompt_total),
            prompt_total,
            cached_tokens: self.cached_tokens.load(Relaxed),
            generated_tokens,
            prefill_tok_s,
            decode_tok_s,
            last,
        }
    }
}

pub(crate) fn snapshot() -> ThroughputTelemetry {
    let mut live = LIVE.snapshot();
    live.runtime = Some(LIVE.runtime());
    live.silicon = Some(crate::routing::status(
        live.phase == ThroughputPhase::Decode,
    ));
    live
}

pub(crate) struct Turn<'a> {
    pub(crate) prefill: crate::generate::PrefillStats,
    live: &'a Counters,
    started: Instant,
    prompt_total: u64,
    cached: u64,
    prompt_done: u64,
    prefill_us: u64,
    wait_ms: f64,
    request: Option<Arc<crate::generate::RequestTiming>>,
    decode_started: Option<u64>,
    generated: u64,
}

impl Turn<'static> {
    pub(crate) fn start(prompt_len: usize, started: Instant, params: &GenParams) -> Self {
        let mut turn = Self::new(&LIVE, prompt_len, started);
        turn.request = params.request_timing.clone();
        turn
    }
}

impl<'a> Turn<'a> {
    fn new(live: &'a Counters, prompt_len: usize, started: Instant) -> Self {
        live.prompt_total.fetch_add(prompt_len as u64, Relaxed);
        live.prefill.fetch_add(1, Relaxed);
        live.active.fetch_add(1, AcqRel);
        Self {
            live,
            prefill: Default::default(),
            started,
            prompt_total: prompt_len as u64,
            cached: 0,
            prompt_done: 0,
            prefill_us: 0,
            wait_ms: 0.0,
            request: None,
            decode_started: None,
            generated: 0,
        }
    }

    pub(crate) fn set_cached(&mut self, cached: usize) {
        let cached = cached as u64;
        let delta = cached - self.cached;
        self.cached = cached;
        self.prompt_total -= delta;
        self.live.cached_tokens.fetch_add(delta, Relaxed);
        self.live.prompt_total.fetch_sub(delta, Relaxed);
    }

    pub(crate) fn set_wait_ms(&mut self, wait_ms: f64) {
        self.wait_ms = wait_ms;
    }

    pub(crate) fn note_prefill(&mut self, position: usize) {
        let elapsed_ms = self.started.elapsed().as_secs_f64() * 1000.0 - self.wait_ms;
        self.update_prefill(position, elapsed_ms);
    }

    fn update_prefill(&mut self, position: usize, elapsed_ms: f64) {
        let done = (position as u64)
            .saturating_sub(self.cached)
            .min(self.prompt_total);
        let elapsed_us = if done == 0 {
            0
        } else {
            ((elapsed_ms * 1000.0) as u64).max(self.prefill_us)
        };
        let live = self.live;
        live.prompt_tokens
            .fetch_add(done - self.prompt_done, Relaxed);
        live.ongoing_prefill
            .tokens
            .fetch_add(done - self.prompt_done, Relaxed);
        live.ongoing_prefill
            .elapsed_us
            .fetch_add(elapsed_us - self.prefill_us, Relaxed);
        if self.prompt_done == 0 && done > 0 {
            live.ongoing_prefill.measured.fetch_add(1, Relaxed);
        }
        self.prompt_done = done;
        self.prefill_us = elapsed_us;
    }

    pub(crate) fn finish_prefill(&mut self, prompt_ms: f64, decode: bool) {
        self.update_prefill((self.cached + self.prompt_total) as usize, prompt_ms);
        if decode {
            let started = now_us();
            self.live.decode_started_us.fetch_add(started, Relaxed);
            if self.live.decode.fetch_add(1, Relaxed) == 0 && std::ptr::eq(self.live, &LIVE) {
                crate::routing::reset_samples();
            }
            self.remove_prefill(&self.live.ongoing_prefill);
            let completed = &self.live.completed_prefill;
            completed.tokens.fetch_add(self.prompt_done, Relaxed);
            completed.elapsed_us.fetch_add(self.prefill_us, Relaxed);
            completed
                .measured
                .fetch_add(u64::from(self.prompt_done > 0), Relaxed);
            self.decode_started = Some(started);
            self.live.prefill.fetch_sub(1, Relaxed);
        }
    }

    #[inline]
    pub(crate) fn record_decode_token(&mut self) {
        if self.generated == 0 {
            if let Some(request) = &self.request {
                request.first_token.call_once(|| {
                    let ms = request.started.elapsed().as_secs_f64() * 1000.;
                    self.live
                        .ttft
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .observe(ms);
                });
            }
        }
        self.generated += 1;
        self.live.generated_tokens.fetch_add(1, Relaxed);
    }

    pub(crate) fn finish(self, timings: &Timings) {
        self.live.last.store(Some(Arc::new(LastThroughput {
            prompt_tokens: timings.prompt_n as u64,
            cached_tokens: timings.cache_n as u64,
            generated_tokens: timings.predicted_n as u64,
            prefill_tok_s: rate(timings.prompt_n as u64, timings.prompt_ms),
            decode_tok_s: rate(timings.predicted_n as u64, timings.predicted_ms),
        })));
    }

    fn remove_prefill(&self, prefill: &Prefill) {
        prefill.tokens.fetch_sub(self.prompt_done, Relaxed);
        prefill.elapsed_us.fetch_sub(self.prefill_us, Relaxed);
        prefill
            .measured
            .fetch_sub(u64::from(self.prompt_done > 0), Relaxed);
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        let live = self.live;
        live.prompt_tokens.fetch_sub(self.prompt_done, Relaxed);
        live.prompt_total.fetch_sub(self.prompt_total, Relaxed);
        live.cached_tokens.fetch_sub(self.cached, Relaxed);
        if let Some(started) = self.decode_started {
            self.remove_prefill(&live.completed_prefill);
            live.decode_started_us.fetch_sub(started, Relaxed);
            live.generated_tokens.fetch_sub(self.generated, Relaxed);
            live.decode.fetch_sub(1, Relaxed);
        } else {
            self.remove_prefill(&live.ongoing_prefill);
            live.prefill.fetch_sub(1, Relaxed);
        }
        live.active.fetch_sub(1, AcqRel);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_tracks_measured_width_latency_and_proposals_only() {
        let live = Counters::new();
        assert!(live.runtime().cascade.is_none());
        assert!(live.runtime().ttft.is_none());
        assert!(live.runtime().first_tool_call.is_none());
        {
            let _round = live.batch(4);
            assert_eq!(
                live.runtime().batch,
                Some(BatchWidth { active: 4, peak: 4 })
            );
        }
        {
            let _round = live.batch(2);
            assert_eq!(
                live.runtime().batch,
                Some(BatchWidth { active: 2, peak: 4 })
            );
        }
        assert_eq!(
            live.runtime().batch,
            Some(BatchWidth { active: 0, peak: 4 })
        );
        live.sam.record(3, 2);
        live.sam.record(1, 1);
        live.tool_sam.record(5, 0);
        live.dflash2.record(8, 2);
        live.mtp.record(1, 1);
        let json = serde_json::to_value(live.runtime()).unwrap();
        let cascade = &json["cascade"];
        assert_eq!(
            cascade["sam"],
            serde_json::json!({"accepted":3,"proposed":4,"rate":0.75})
        );
        assert_eq!(cascade["tool_sam"]["rate"], 0.0);
        assert_eq!(cascade["dflash2"]["rate"], 0.25);
        assert_eq!(cascade["mtp"]["rate"], 1.0);
        assert_eq!(
            serde_json::from_value::<RuntimeTelemetry>(json).unwrap(),
            live.runtime()
        );
        live.tool.lock().unwrap().observe(100.);
        live.tool.lock().unwrap().observe(250.);
        assert_eq!(
            live.runtime().first_tool_call,
            Some(Latency {
                last_ms: 250,
                ema_ms: 130
            })
        );
        let mut turn = Turn::new(&live, 10, Instant::now());
        let mut timing = crate::generate::RequestTiming::start();
        timing.started -= std::time::Duration::from_millis(123);
        turn.request = Some(Arc::new(timing));
        turn.finish_prefill(0., true);
        turn.record_decode_token();
        let first = live.runtime().ttft.unwrap();
        assert!(first.last_ms >= 123);
        assert_eq!(first.ema_ms, first.last_ms);
        turn.record_decode_token();
        let mut replay = Turn::new(&live, 10, Instant::now());
        replay.request = turn.request.clone();
        replay.finish_prefill(0., true);
        replay.record_decode_token();
        assert_eq!(live.runtime().ttft, Some(first));
    }

    #[test]
    fn aggregate_prefill_decode_and_completed_turn() {
        let live = Counters::new();
        let mut first = Turn::new(&live, 2000, Instant::now());
        first.set_cached(1000);
        first.update_prefill(1500, 500.0);
        let prefill = live.snapshot();
        assert_eq!(prefill.phase, ThroughputPhase::Prefill);
        assert_eq!(prefill.prompt_tokens, 500);
        assert_eq!(prefill.prompt_total, 1000);
        assert_eq!(prefill.cached_tokens, 1000);
        assert_eq!(prefill.prefill_tok_s, Some(1000.0));

        first.finish_prefill(1000.0, true);
        first.record_decode_token();
        let mut second = Turn::new(&live, 500, Instant::now());
        second.update_prefill(100, 100.0);
        let mixed = live.snapshot();
        assert_eq!(mixed.phase, ThroughputPhase::Prefill);
        assert_eq!(mixed.active_requests, 2);
        assert_eq!(mixed.prompt_tokens, 1100);
        assert_eq!(mixed.prompt_total, 1500);
        assert_eq!(mixed.prefill_tok_s, Some(1000.0));
        assert_eq!(mixed.generated_tokens, 1);

        second.finish_prefill(500.0, true);
        second.record_decode_token();
        second.record_decode_token();
        let decode = live.snapshot();
        assert_eq!(decode.phase, ThroughputPhase::Decode);
        assert_eq!(decode.prefill_tok_s, Some(2000.0));
        assert_eq!(decode.generated_tokens, 3);

        drop(second);
        assert_eq!(live.snapshot().generated_tokens, 1);
        first.finish(&Timings {
            prompt_n: 1000,
            cache_n: 1000,
            predicted_n: 1,
            prompt_ms: 1000.0,
            predicted_ms: 4.0,
            ..Default::default()
        });
        let idle = live.snapshot();
        assert_eq!(idle.phase, ThroughputPhase::Idle);
        assert_eq!(idle.active_requests, 0);
        assert_eq!(idle.last.unwrap().decode_tok_s, Some(250.0));
    }

    #[test]
    fn unwind_clears_inflight_state_and_prefill_only_never_decodes() {
        let live = Counters::new();
        let mut prefill_only = Turn::new(&live, 500, Instant::now());
        prefill_only.finish_prefill(100.0, false);
        assert_eq!(live.snapshot().phase, ThroughputPhase::Prefill);
        prefill_only.finish(&Timings {
            prompt_n: 500,
            prompt_ms: 100.0,
            ..Default::default()
        });
        assert!(live.runtime().ttft.is_none());
        let last = live.snapshot().last.unwrap();
        assert_eq!(last.decode_tok_s, None);

        let cancelled = std::panic::catch_unwind(|| {
            let mut turn = Turn::new(&live, 100, Instant::now());
            turn.finish_prefill(100.0, true);
            turn.record_decode_token();
            panic!("test unwind");
        });
        assert!(cancelled.is_err());
        let idle = live.snapshot();
        assert_eq!(idle.active_requests, 0);
        assert_eq!(idle.last, Some(last));
        assert!(rate(1, 0.09).is_none());
        assert!(rate(0, 500.0).is_none());
        assert!(rate(100, f64::NAN).is_none());
        assert!(rate(100, f64::INFINITY).is_none());
    }
}
