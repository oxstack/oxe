// SPDX-License-Identifier: MIT
//! Only aggregate counters survive paired, ephemeral greedy probes.
use std::sync::Mutex;
#[derive(Default)]
struct Stats {
    rows: u64,
    matches: u64,
    kl: f64,
    trips: u64,
}
static TOTAL: Mutex<Stats> = Mutex::new(Stats {
    rows: 0,
    matches: 0,
    kl: 0.,
    trips: 0,
});
pub fn status() -> serde_json::Value {
    let s = TOTAL.lock().unwrap_or_else(|e| e.into_inner());
    serde_json::json!({"rows":s.rows,"matches":s.matches,"agreement":s.matches as f64/s.rows.max(1) as f64,"mean_kl":s.kl/s.rows.max(1) as f64,"fallbacks":s.trips})
}
fn divergence(a: &[f32], b: &[f32]) -> Option<f64> {
    if a.is_empty() || a.len() != b.len() || a.iter().chain(b).any(|x| !x.is_finite()) {
        return None;
    }
    let z = |x: &[f32]| {
        let m = x.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        m + x.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln()
    };
    let (p, q) = (z(a), z(b));
    Some(
        a.iter()
            .zip(b)
            .map(|(&x, &y)| {
                let log = x as f64 - p;
                log.exp() * (log - (y as f64 - q))
            })
            .sum::<f64>()
            .max(0.),
    )
}
#[derive(Default)]
pub(crate) struct Monitor {
    pub stopped: bool,
    pub mode: &'static str,
    requests: u64,
    slow: u8,
}
pub(crate) struct Probe {
    pub tokens: Vec<u32>,
    pub rows: Vec<Vec<f32>>,
    pub ms: f64,
}
impl Monitor {
    pub fn new() -> Self {
        Self {
            mode: crate::adaptive_drafter::mode("OXE_SHADOW_STRICT"),
            ..Default::default()
        }
    }
    pub fn due(&mut self) -> bool {
        let every = match self.mode {
            "on" => 1,
            "auto" => 32,
            _ => return false,
        };
        self.requests = self.requests.wrapping_add(1);
        self.requests.is_multiple_of(every)
    }
    pub fn observe(&mut self, a: &Probe, b: &Probe) {
        let mut stats = Stats::default();
        let mut failed = false;
        for (i, (x, y)) in a.tokens.iter().zip(&b.tokens).enumerate() {
            let Some(kl) = a
                .rows
                .get(i)
                .zip(b.rows.get(i))
                .and_then(|(p, q)| divergence(p, q))
            else {
                failed = true;
                break;
            };
            stats.rows += 1;
            stats.kl += kl;
            stats.matches += u64::from(x == y);
            if x != y || kl > 0.01 {
                failed = true;
                break;
            }
        }
        if a.ms > 0. && b.ms > a.ms && a.tokens.len() == b.tokens.len() {
            self.slow = self.slow.saturating_add(1);
        } else {
            self.slow = 0;
        }
        self.stopped = failed || a.tokens != b.tokens || self.slow >= 3;
        let mut s = TOTAL.lock().unwrap_or_else(|e| e.into_inner());
        s.rows += stats.rows;
        s.matches += stats.matches;
        s.kl += stats.kl;
        s.trips += u64::from(self.stopped);
    }
}
#[test]
fn shadow_strict_budget() {
    let mut m = Monitor::default();
    let probe = |v, ms| Probe {
        tokens: vec![0],
        rows: vec![vec![v, 0.]],
        ms,
    };
    let a = probe(2., 1.);
    m.observe(&a, &a);
    assert!(!m.stopped);
    m.observe(&a, &probe(0.1, 0.5));
    assert!(m.stopped);
    let mut m = Monitor::default();
    for _ in 0..3 {
        m.observe(&a, &probe(2., 1.2));
    }
    assert!(m.stopped);
    assert_eq!(divergence(&[f32::NAN], &[0.]), None);
}
