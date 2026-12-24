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
