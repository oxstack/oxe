//! Lossy overwrite ring. Readers never delay a producer.
use crate::receipt::StepPhases;
use std::sync::atomic::{
    AtomicU64,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};

const N: usize = 64;
#[repr(align(64))]
struct Slot {
    stamp: AtomicU64,
    words: [AtomicU64; 10],
}
#[repr(align(64))]
pub struct TelemetryRing {
    next: AtomicU64,
    slots: [Slot; N],
}

#[derive(Debug, serde::Serialize)]
pub struct Sample {
    #[serde(flatten)]
    pub phases: StepPhases,
    pub unexplained: u64,
    pub wall_ns: u64,
    pub achieved_gbps: f64,
    pub roof_gbps: Option<f64>,
    pub roof_pct: Option<f64>,
}
impl Default for TelemetryRing {
    fn default() -> Self {
        Self::new()
    }
}
impl TelemetryRing {
    pub const fn new() -> Self {
        Self {
            next: AtomicU64::new(0),
            slots: [const {
                Slot {
                    stamp: AtomicU64::new(0),
                    words: [const { AtomicU64::new(0) }; 10],
                }
            }; N],
        }
    }
    /// GB/s equals bytes/ns. Defer floating-point conversion to the reader.
    pub fn record_step(&self, wall_ns: u64, bytes: u64, p: StepPhases) {
        let seq = self.next.fetch_add(1, Relaxed) + 1;
        let s = &self.slots[seq as usize % N];
        let old = s.stamp.load(Relaxed);
        // Odd stamps are busy. Drop a colliding sample rather than waiting.
        if old & 1 != 0
            || old >= seq * 2
            || s.stamp
                .compare_exchange(old, seq * 2 - 1, AcqRel, Relaxed)
                .is_err()
        {
            return;
        }
        for (word, value) in s.words.iter().zip([
            wall_ns,
            bytes,
            p.weight_read,
            p.attn,
            p.moe_route,
            p.moe_ffn,
            p.lm_head,
            p.draft,
            p.dispatch,
            p.sync,
        ]) {
            word.store(value, Release)
        }
        s.stamp.store(seq * 2, Release);
    }
    pub fn recent(&self, age: usize, roof: Option<f64>) -> Option<Sample> {
        if age >= N {
            return None;
        }
        let seq = self.next.load(Acquire).checked_sub(age as u64)?;
        if seq == 0 {
            return None;
        }
        let s = &self.slots[seq as usize % N];
        if s.stamp.load(Acquire) != seq * 2 {
            return None;
        }
        // Acquiring any newer word also observes its writer's odd stamp.
        let [wall_ns, bytes, weight_read, attn, moe_route, moe_ffn, lm_head, draft, dispatch, sync] =
            s.words.each_ref().map(|w| w.load(Acquire));
        if s.stamp.load(Acquire) != seq * 2 || wall_ns == 0 {
            return None;
        }
        let phases = StepPhases {
            weight_read,
            attn,
            moe_route,
            moe_ffn,
            lm_head,
            draft,
            dispatch,
            sync,
        };
        let achieved_gbps = bytes as f64 / wall_ns as f64;
        let roof_gbps = roof.filter(|v| v.is_finite() && *v > 0.);
        Some(Sample {
            phases,
            wall_ns,
            unexplained: phases.ledger(wall_ns).unexplained_ns(),
            achieved_gbps,
            roof_gbps,
            roof_pct: roof_gbps.map(|r| 100. * achieved_gbps / r),
        })
    }
}
#[test]
fn wrap_and_accounting() {
    let ring = TelemetryRing::new();
    assert!(ring.recent(0, None).is_none());
    for i in 1..=200 {
        ring.record_step(
            1000,
            i * 1000,
            StepPhases {
                weight_read: 100,
                attn: 200,
                moe_route: 100,
                moe_ffn: 200,
                lm_head: 150,
                draft: 100,
                dispatch: 100,
                sync: 46,
            },
        );
    }
    for age in 0..64 {
        let s = ring.recent(age, Some(200.)).unwrap();
        assert_eq!(s.unexplained, 4);
        assert!(s.phases.ledger(s.wall_ns).unexplained_pct() < 0.5);
        assert_eq!(s.achieved_gbps, (200 - age) as f64);
    }
    assert_eq!(ring.recent(0, Some(200.)).unwrap().roof_pct, Some(100.));
    assert!(ring.recent(64, None).is_none());
}

#[test]
fn snapshots_never_mix_generations() {
    let ring = TelemetryRing::new();
    std::thread::scope(|scope| {
        let writer = scope.spawn(|| {
            for i in 1..=50_000 {
                ring.record_step(
                    i,
                    2 * i,
                    StepPhases {
                        attn: i,
                        ..Default::default()
                    },
                );
            }
        });
        while !writer.is_finished() {
            if let Some(s) = ring.recent(0, Some(4.)) {
                assert_eq!(s.phases.attn, s.wall_ns);
                assert_eq!(s.roof_pct, Some(50.));
            }
        }
    });
    assert_eq!(ring.recent(0, None).unwrap().wall_ns, 50_000);
}
