// SPDX-License-Identifier: MIT
//! Compare expected committed tokens per wall millisecond. A measured
//! round includes draft, cold weight traffic and head work. The engine's
//! marginal estimate is a floor, never an extra charge for the same work.
#[derive(Default)]
pub(crate) struct Planner {
    plain_ms: f64,
    pub(super) rounds: usize,
}
impl Planner {
    pub fn observe_plain(&mut self, ms: f64) {
        if ms > 0. && ms.is_finite() {
            self.plain_ms = if self.plain_ms == 0. {
                ms
            } else {
                self.plain_ms * 0.75 + ms * 0.25
            };
            self.rounds += 1;
        }
    }
    pub fn choose(&self, options: impl Iterator<Item = (usize, f64, f64, f64)>) -> usize {
        let mut winner = 0;
        if self.plain_ms == 0. {
            return 0;
        }
        let mut rate = 1. / self.plain_ms;
        for (depth, commits, wall, marginal) in options {
            let cost = wall.max(self.plain_ms + marginal);
            if wall > 0. && wall.is_finite() && commits.is_finite() && commits / cost > rate {
                winner = depth;
                rate = commits / cost;
            }
        }
        winner
    }
    pub fn probe(&self) -> bool {
        self.rounds > 0 && self.rounds.is_multiple_of(12)
    }
}
#[test]
fn spec_cost_prefers_throughput() {
    let mut p = Planner::default();
    p.observe_plain(10.);
    let a = (7, 4.2, 35., 24.);
    let b = (4, 3.8, 21., 10.);
    assert_eq!(p.choose([a, b].into_iter()), 4);
    assert!((b.1 / b.2) / (a.1 / a.2) > 1.5);
    assert_eq!(p.choose([(4, 3.8, 21., 31.)].into_iter()), 0);
}
