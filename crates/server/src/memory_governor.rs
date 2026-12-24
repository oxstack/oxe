//! Request-boundary reclaim. Physical headroom already excludes resident
//! weights and active allocations. Never credit swap or pending disk writes.
use crate::{engine::Engine, generate::Worker};
use arc_swap::ArcSwap;
use serde_json::{json, Value};

pub(crate) type Report = std::sync::Arc<ArcSwap<Value>>;

pub(crate) fn report(mode: &str) -> Report {
    std::sync::Arc::new(ArcSwap::from_pointee(json!({"mode":mode})))
}

#[derive(Clone, Copy)]
pub(crate) struct Entry {
    pub id: Option<u64>,
    pub bytes: usize,
    pub reuse: f64,
    pub saved_ms: f64,
}
impl Entry {
    fn density(self) -> f64 {
        self.reuse * self.saved_ms / self.bytes.max(1) as f64
    }
}

const LIMIT: usize = 256;
fn victims(entries: &mut [Entry], mut deficit: usize) -> &[Entry] {
    entries.sort_unstable_by(rank);
    let mut count = 0;
    for e in entries.iter().take(LIMIT) {
        if deficit == 0 {
            break;
        }
        deficit = deficit.saturating_sub(e.bytes);
        count += 1;
    }
    &entries[..count]
}

impl<E: Engine> Worker<E> {
    pub(crate) fn admit_elastic(
        &mut self,
        prompt: usize,
        predict: i64,
    ) -> crate::engine::Result<()> {
        if self.elastic_mode == "on" {
            let ctx = self.engine.n_ctx();
            // A different prompt can invalidate the entire resident prefix.
            let rows = target_rows(prompt, predict, ctx);
            let growth = self.engine.elastic_growth(rows);
            self.rebalance(growth);
            // Re-read physical headroom after reclamation. Queued disk I/O,
            // allocator retention and pinned pages cannot pay for new KV.
            crate::cow_pool::require(
                crate::cow_pool::headroom(),
                &[crate::cow_pool::reserve(ctx), growth],
            )
            .map_err(crate::engine::EngineError)?;
        }
        self.engine.admit_request(prompt, predict)
    }

    pub(crate) fn rebalance(&mut self, growth: usize) {
        if self.elastic_mode != "on" {
            return;
        }
        let Some(free) = crate::cow_pool::headroom() else {
            return;
        };
        let reserve = crate::cow_pool::reserve(self.engine.n_ctx());
        let needed = growth.saturating_add(reserve);
        // Refill suspended banks only from spare memory above admission
        // and an extra 256 MiB to avoid oscillation around the threshold.
        let spare = free.saturating_sub(needed).saturating_sub(256 << 20);
        let mut slabs = self.engine.elastic_slabs((spare > 0).then_some(spare));
        let active = self
            .engine
            .elastic_active()
            .saturating_add(self.cache.reserved);
        let before = self.cache.parked_bytes();
        let mut deficit = needed.saturating_sub(free);
        if deficit > 0 {
            let orphan = self.cache.reclaim_orphans(deficit, LIMIT);
            deficit = deficit.saturating_sub(orphan);
            let mut entries = self.cache.elastic_entries(LIMIT);
            if slabs > 0 {
                // Aggregate SLRU allocation, priced at 2 GiB/s cold read.
                entries.push(Entry {
                    id: None,
                    bytes: slabs,
                    reuse: 0.25,
                    saved_ms: slabs as f64 * 1000. / (2u64 << 30) as f64,
                });
            }
            for e in victims(&mut entries, deficit) {
                if let Some(id) = e.id {
                    self.cache.reclaim_session(id);
                } else {
                    slabs = self.engine.elastic_slabs(Some(0));
                }
            }
            self.spill_sessions();
        }
        let parked = self.cache.parked_bytes();
        self.elastic_report.store(std::sync::Arc::new(
            json!({"mode":"on","active_bytes":active,"parked_bytes":parked,
            "prefix_bytes_within_parked":self.cache.prefix_bytes(),"expert_slab_bytes":slabs,
            "headroom_bytes":reserve,"free_before_bytes":free,"growth_bytes":growth,
            "swap_budget_bytes":0,"parked_reclaimed_bytes":before.saturating_sub(parked)}),
        ));
    }
}

#[test]
fn memory_governor_pressure() {
    let mut seed = 41u32;
    let mut rand = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed as usize
    };
    for gib in [16usize, 32, 48] {
        let mut total = 0.;
        let mut isolated = 0.;
        for _ in 0..1000 {
            let unit = 128 << 20;
            let admitted = gib << 30;
            let weights = admitted / 2;
            let active = (1 + rand() % 16) * unit;
            let capacity = (admitted - weights - (2 << 30) - active) / unit;
            let mut entries: Vec<_> = (0..192)
                .map(|i| Entry {
                    id: Some(i),
                    bytes: unit,
                    reuse: (1 + rand() % 100) as f64 / 100.,
                    saved_ms: if i % 3 == 0 {
                        6000.
                    } else {
                        1. + (rand() % 250) as f64
                    },
                })
                .collect();
            for class in 0..3 {
                let mut group: Vec<_> = entries.iter().copied().skip(class).step_by(3).collect();
                group.sort_by(|a, b| b.density().total_cmp(&a.density()));
                isolated += group
                    .iter()
                    .take(capacity / 3 + usize::from(class < capacity % 3))
                    .map(|e| e.reuse * e.saved_ms)
                    .sum::<f64>();
            }
            let deficit = (entries.len() - capacity) * unit;
            let count = victims(&mut entries, deficit).len();
            assert!(count <= LIMIT);
            assert!((entries.len() - count) * unit + weights + active + (2 << 30) <= admitted);
            total += entries[count..]
                .iter()
                .map(|e| e.reuse * e.saved_ms)
                .sum::<f64>();
        }
        eprintln!(
            "{gib} GiB expected saved latency ratio {}",
            total / isolated
        );
        assert!(total > isolated);
    }
}

#[test]
fn memory_governor_taint_safe_spill() {
    use crate::{cache::PrefixCache, engine::StubEngine};
    for tainted in [true, false] {
        let mut engine = StubEngine::new(1024, 64, 1, vec![]);
        let mut cache = PrefixCache::new(4);
        cache.park_budget = 1 << 20;
        cache.spill = true;
        let tokens = vec![2; 128];
        engine.prefill(&tokens).unwrap();
        cache.appended(&tokens);
        if tainted {
            cache.mark_fast_taint(64);
        }
        cache.park_whole(&mut engine).unwrap();
        let entries = cache.elastic_entries(16);
        assert_eq!(entries.len(), 1);
        cache.reclaim_session(entries[0].id.unwrap());
        assert_eq!(cache.parked_bytes(), 0);
        assert_eq!(cache.spilled.len(), usize::from(!tainted));
    }
}

fn target_rows(prompt: usize, predict: i64, ctx: usize) -> usize {
    prompt
        .saturating_add(usize::try_from(predict).unwrap_or(ctx))
        .min(ctx)
}
fn rank(a: &Entry, b: &Entry) -> std::cmp::Ordering {
    a.density().total_cmp(&b.density()).then(a.id.cmp(&b.id))
}
/// Keep the globally cheapest candidates with at most two batches of scratch.
pub(crate) fn cheapest(entries: impl Iterator<Item = Entry>, limit: usize) -> Vec<Entry> {
    let n = limit.min(LIMIT);
    let mut batch = Vec::with_capacity(2 * n);
    if n == 0 {
        return batch;
    }
    for e in entries.filter(|e| e.bytes > 0) {
        batch.push(e);
        if batch.len() == 2 * n {
            batch.select_nth_unstable_by(n, rank);
            batch.truncate(n);
        }
    }
    if batch.len() > n {
        batch.select_nth_unstable_by(n, rank);
        batch.truncate(n);
    }
    batch
}
#[test]
fn admission_and_late_victims() {
    assert_eq!(target_rows(50000, 4000, 200000), 54000);
    assert_eq!(target_rows(usize::MAX, -1, 4096), 4096);
    let mut set = cheapest(
        (0..1025).map(|i| Entry {
            id: Some(i),
            bytes: usize::from(i >= 300),
            reuse: 1.,
            saved_ms: (1025 - i) as f64,
        }),
        LIMIT,
    );
    assert_eq!(set.len(), LIMIT);
    assert_eq!(victims(&mut set, 1)[0].id, Some(1024));
    assert!(set.iter().all(|e| e.id.unwrap() >= 769));
}
