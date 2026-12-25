//! Fixed-size status for admitted requests. Scraping never takes the worker lock.
use crate::{
    batch::MAX_BATCH_SEQS,
    generate::{GenParams, Timings},
};
use std::fmt::Write;
use std::sync::{
    atomic::{AtomicU64, AtomicU8, Ordering::Relaxed},
    Arc,
};
const SPEC: u8 = 4;

pub(crate) struct Metrics {
    slots: Arc<[AtomicU8; MAX_BATCH_SEQS]>,
    row_bytes: u64,
    requests: AtomicU64,
    accepted: AtomicU64,
    drafted: AtomicU64,
    rounds: AtomicU64,
    verified: AtomicU64,
    hits: AtomicU64,
    bytes: AtomicU64,
    prefill_compute_ns: AtomicU64,
    prefill_chunks: AtomicU64,
    prefill_tokens: AtomicU64,
    prefill_team_width: AtomicU64,
}
pub(crate) struct Lease(Arc<[AtomicU8; MAX_BATCH_SEQS]>, usize);
impl Drop for Lease {
    fn drop(&mut self) {
        self.0[self.1].store(0, Relaxed);
    }
}
impl Metrics {
    pub fn new(row_bytes: usize) -> Self {
        Self {
            slots: Arc::new(std::array::from_fn(|_| AtomicU8::new(0))),
            row_bytes: row_bytes as u64,
            requests: 0.into(),
            accepted: 0.into(),
            drafted: 0.into(),
            rounds: 0.into(),
            verified: 0.into(),
            hits: 0.into(),
            bytes: 0.into(),
            prefill_compute_ns: 0.into(),
            prefill_chunks: 0.into(),
            prefill_tokens: 0.into(),
            prefill_team_width: 0.into(),
        }
    }
    pub fn enter(&self, gp: &GenParams, spec: bool) -> Option<Lease> {
        let mode = if gp.fast_mode.is_turbo() {
            3
        } else if gp.fast_mode.is_fast() {
            2
        } else {
            1
        };
        let flags = mode
            | if spec && gp.spec_depth != Some(0) {
                SPEC
            } else {
                0
            };
        self.slots
            .iter()
            .position(|slot| slot.compare_exchange(0, flags, Relaxed, Relaxed).is_ok())
            .map(|i| Lease(self.slots.clone(), i))
    }
    pub fn record(&self, t: &Timings, memo: bool) {
        self.requests.fetch_add(1, Relaxed);
        if memo {
            return;
        }
        if t.prompt_n > 0 {
            let wall_ns = (t.prompt_ms * 1e6).round() as u64;
            self.prefill_compute_ns
                .fetch_add(wall_ns.saturating_sub(t.prefill.pause_ns), Relaxed);
            self.prefill_tokens.fetch_add(t.prompt_n as u64, Relaxed);
            self.prefill_chunks.fetch_add(t.prefill.chunks, Relaxed);
            // Cumulative worker-chunks. Divide by chunks for mean team width.
            self.prefill_team_width
                .fetch_add(t.prefill.team_width_sum, Relaxed);
        }
        self.accepted.fetch_add(t.draft_n_accepted, Relaxed);
        self.drafted.fetch_add(t.draft_n, Relaxed);
        self.rounds.fetch_add(t.adaptive.rounds, Relaxed);
        self.verified.fetch_add(t.adaptive.accepted, Relaxed);
        if t.cache_n > 0 {
            self.hits.fetch_add(1, Relaxed);
            self.bytes
                .fetch_add(self.row_bytes.saturating_mul(t.cache_n as u64), Relaxed);
        }
    }
    pub fn slots(&self, n: usize, ctx: usize, spec: bool) -> serde_json::Value {
        let mut slots = Vec::with_capacity(n.min(MAX_BATCH_SEQS));
        for (id, slot) in self.slots.iter().take(n).enumerate() {
            let flags = slot.load(Relaxed);
            let mode = match flags & 3 {
                2 => "fast",
                3 => "turbo",
                _ => "strict",
            };
            let speculative = if flags == 0 { spec } else { flags & SPEC != 0 };
            slots.push(serde_json::json!({
                "id":id,"n_ctx":ctx,"mode":mode,
                "speculative":speculative,"is_processing":flags!=0
            }));
        }
        slots.into()
    }

    pub fn render_with_memory(&self, memory: &serde_json::Value) -> String {
        let mut out = self.render();
        for field in [
            "active_bytes",
            "parked_bytes",
            "expert_slab_bytes",
            "growth_bytes",
            "headroom_bytes",
            "free_before_bytes",
            "parked_reclaimed_bytes",
        ] {
            if let Some(bytes) = memory[field].as_u64() {
                writeln!(
                    out,
                    "# TYPE oxe_elastic_{field} gauge\noxe_elastic_{field} {bytes}"
                )
                .unwrap();
            }
        }
        writeln!(
            out,
            "# TYPE oxe_thermal_pacing gauge\noxe_thermal_pacing {}",
            sched::thermal::pacing_workers()
        )
        .unwrap();
        out
    }
    pub fn render(&self) -> String {
        let active = self.slots.iter().filter(|s| s.load(Relaxed) != 0).count();
        let mut out = format!("# TYPE oxe_active_slots gauge\noxe_active_slots {active}\n");
        for (name, value) in [
            ("requests", self.requests.load(Relaxed)),
            ("speculative_accepted", self.accepted.load(Relaxed)),
            ("speculative_drafted", self.drafted.load(Relaxed)),
            ("verification_rounds", self.rounds.load(Relaxed)),
            ("verification_accepted", self.verified.load(Relaxed)),
            ("kv_cache_hits", self.hits.load(Relaxed)),
            ("kv_cache_reused_bytes", self.bytes.load(Relaxed)),
            ("thermal_pauses", sched::thermal::thermal_pauses()),
            ("thermal_pause_count", sched::thermal::thermal_pauses()),
            ("thermal_pause_ns", sched::thermal::thermal_pause_ns()),
            (
                "thermal_team_step_count",
                sched::thermal::thermal_team_step_count(),
            ),
            ("prefill_compute_ns", self.prefill_compute_ns.load(Relaxed)),
            ("prefill_tokens", self.prefill_tokens.load(Relaxed)),
            ("prefill_chunks", self.prefill_chunks.load(Relaxed)),
            ("prefill_team_width", self.prefill_team_width.load(Relaxed)),
        ] {
            writeln!(
                out,
                "# TYPE oxe_{name}_total counter\noxe_{name}_total {value}"
            )
            .unwrap();
        }
        out
    }
}
#[test]
fn prometheus_and_slot_lifetimes() {
    let m = Metrics::new(32);
    let gp = GenParams {
        fast_mode: crate::engine::FastMode::Turbo(crate::engine::FastConfig::default_turbo()),
        ..Default::default()
    };
    let lease = m.enter(&gp, true).unwrap();
    let slots = m.slots(2, 128, true);
    assert_eq!(slots[0]["mode"], "turbo");
    assert_eq!(slots[0]["speculative"], true);
    assert_eq!(slots[1]["is_processing"], false);
    m.record(
        &Timings {
            draft_n: 4,
            draft_n_accepted: 3,
            cache_n: 8,
            ..Default::default()
        },
        false,
    );
    let body = m.render_with_memory(&serde_json::json!({"parked_bytes":4096}));
    for line in [
        "oxe_elastic_parked_bytes 4096",
        "oxe_active_slots 1",
        "oxe_requests_total 1",
        "oxe_speculative_drafted_total 4",
        "oxe_speculative_accepted_total 3",
        "oxe_kv_cache_hits_total 1",
        "oxe_kv_cache_reused_bytes_total 256",
    ] {
        assert!(body.lines().any(|l| l == line));
    }
    drop(lease);
    assert!(m.render().contains("oxe_active_slots 0\n"));
}

#[test]
fn prefill_rates_exclude_only_request_local_thermal_wait() {
    let m = Metrics::new(0);
    let mut t = Timings {
        prompt_n: 120,
        prompt_ms: 1500.0,
        prefill: crate::generate::PrefillStats {
            pause_ns: 500_000_000,
            chunks: 2,
            team_width_sum: 14,
            peak_width: 8,
        },
        ..Default::default()
    };
    let timings = crate::api::timings_json(&t);
    assert_eq!(timings["wall_prefill_tps"], 80.0);
    assert_eq!(timings["compute_prefill_tps"], 120.0);
    assert_eq!(timings["prefill_team_width"], 8);
    m.record(&t, false);
    m.record(&t, true);
    t.prompt_n = 0;
    m.record(&t, false);
    for line in [
        "oxe_prefill_tokens_total 120",
        "oxe_prefill_chunks_total 2",
        "oxe_prefill_compute_ns_total 1000000000",
        "oxe_prefill_team_width_total 14",
    ] {
        assert!(m.render().lines().any(|l| l == line));
    }
    t.prefill.pause_ns = 1_500_000_000;
    assert_eq!(crate::api::timings_json(&t)["compute_prefill_tps"], 0.0);
}
