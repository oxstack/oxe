//! Request-local chain specialization of HYDRA. The target cost model owns
//! per-width verification EWMAs and the calibrated expert-union curve.
use crate::dflash::{SpecCostModel, SPEC_TREE_MAX_VERIFY as N};
use hydra::Curve;

#[derive(Clone, Debug, Default)]
pub(crate) struct HydraController {
    survival: [f64; N],
    trials: [u32; N],
    full: bool,
    limited_rounds: u8,
    pub capped_rounds: u64,
    pub plain_fallbacks: u64,
    pub reprobes: u64,
}

impl HydraController {
    pub fn observe(&mut self, depth: usize, accepted: usize) {
        if depth == 0 || depth >= N || accepted > depth {
            return;
        }
        // Right censoring: a short verify says nothing about deeper edges.
        for i in 0..depth {
            let weight = 1. / f64::from(self.trials[i].min(7) + 1);
            self.survival[i] += weight * (f64::from(accepted > i) - self.survival[i]);
            self.trials[i] = self.trials[i].saturating_add(1);
        }
        // A saturated narrow window can also be ordinary prose. Avoid
        // bouncing back to M=8 on every two-token success after a long
        // sequence of measured failures at the next depth.
        self.full = accepted == depth
            && (depth >= 3 || self.trials[depth] < 4 || self.survival[depth] > 0.5);
    }

    pub fn tree(&mut self, parents: &[i32], path: &[usize]) {
        if parents.len() > N || path.is_empty() {
            return;
        }
        let mut depths = [0usize; N];
        for (i, &p) in parents.iter().enumerate().skip(1) {
            if p < 0 || p as usize >= i {
                return;
            }
            depths[i] = depths[p as usize] + 1;
        }
        self.observe(*depths.iter().max().unwrap(), path.len() - 1);
    }

    fn best(&self, curve: &Curve, max_k: usize) -> usize {
        let mut best = 0;
        let mut commits = 1.;
        let mut best_commits = 1.;
        let mut survival = 1_f64;
        for k in 1..=max_k {
            if self.trials[k - 1] > 0 {
                survival = survival.min(self.survival[k - 1]);
            }
            commits += survival;
            // Compare whole extensions against the incumbent. This also
            // handles the fixed draft launch cost and flat verify tiles.
            let dt = curve.width[k] - curve.width[best];
            if (commits - best_commits) * curve.width[best] > dt * best_commits {
                best = k;
                best_commits = commits;
            }
        }
        best
    }

    #[cfg(test)]
    pub fn depth(&self, cost: &SpecCostModel, max_k: usize) -> usize {
        self.calibrated_depth(cost, max_k, None)
    }
    pub fn calibrated_depth(
        &self,
        cost: &SpecCostModel,
        max_k: usize,
        marginal_us: Option<f64>,
    ) -> usize {
        if !cost.is_moe() || self.full || self.trials[0] < 4 || max_k >= N {
            return max_k;
        }
        if !cost.has_plain_obs() {
            // Request a measured baseline after low-yield exploration.
            return if self.survival[2] < 0.5 && self.trials[2] >= 4 {
                0
            } else {
                max_k
            };
        }
        let mut curve = Curve {
            width: [0.; 65],
            expert: 0.,
            fork: 0.,
            kv: 0.,
        };
        curve.width[0] = 1000. * cost.plain_verify_ms();
        for (k, width) in curve.width.iter_mut().enumerate().take(max_k + 1).skip(1) {
            // predict_verify_ms already prices the unique expert union for
            // sparse widths. Never charge it twice on measured widths.
            *width = 1000. * (cost.draft_ms + cost.predict_verify_ms(k + 1));
            if let Some(slope) = marginal_us.filter(|_| !cost.measured_width(k + 1)) {
                // Blend two estimates of the same incremental work. The
                // measured width always wins once it has been observed.
                let measured = 1000. * (cost.draft_ms + cost.plain_verify_ms()) + slope * k as f64;
                *width = (*width + measured) * 0.5;
            }
        }
        self.best(&curve, max_k)
    }

    pub fn probe(&mut self, k: usize, limit: usize) -> usize {
        if k == limit {
            self.limited_rounds = 0;
            return k;
        }
        self.limited_rounds += 1;
        if self.limited_rounds == 32 {
            self.limited_rounds = 0;
            self.reprobes = self.reprobes.saturating_add(1);
            limit
        } else {
            self.capped_rounds = self.capped_rounds.saturating_add(1);
            if k == 0 {
                self.plain_fallbacks = self.plain_fallbacks.saturating_add(1);
            }
            k
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn marginal_prose_and_warm_edits() {
        let mut h = HydraController::default();
        let mut cost = SpecCostModel::new();
        for m in 1..=N {
            for _ in 0..4 {
                cost.observe_verify(m, 10. + (m - 1) as f64 * 3.57);
            }
        }
        cost.draft_ms = 2.;
        for _ in 0..16 {
            h.observe(7, 2);
        }
        assert_eq!(h.depth(&cost, 7), 2);
        for _ in 0..32 {
            h.observe(7, 0);
        }
        assert_eq!(h.depth(&cost, 7), 0);
        for _ in 0..31 {
            assert_eq!(h.probe(0, 7), 0);
        }
        assert_eq!(h.probe(0, 7), 7);
        for k in 3..N {
            h.observe(k, k);
            assert_eq!(h.depth(&cost, N - 1), N - 1);
        }
    }
    #[test]
    fn trace_beats_plain_including_exploration() {
        for plain_tps in [84.74, 54.36] {
            let plain = 1000. / plain_tps;
            let mut h = HydraController::default();
            let mut cost = SpecCostModel::new();
            let mut elapsed = 0.;
            let mut tokens = 0;
            for i in 0..256 {
                let k = h.probe(h.depth(&cost, 7), 7);
                let ms = plain * (1. + 2.5 * k as f64 / 7.);
                cost.observe_verify(k + 1, ms);
                elapsed += ms;
                tokens += 1;
                if k > 0 {
                    let accepted = k.min(1 + i % 2);
                    h.observe(k, accepted);
                    cost.observe_draft(plain * 0.2);
                    tokens += accepted;
                    elapsed += plain * 0.2;
                }
            }
            eprintln!(
                "plain={plain_tps} trace={} tokens={tokens}",
                1000. * tokens as f64 / elapsed
            );
            assert!(tokens as f64 * plain >= elapsed, "{tokens} {elapsed}");
            assert!((1..=2).contains(&h.depth(&cost, 7)));
            let mut warm = HydraController::default();
            for _ in 0..100 {
                assert_eq!(warm.depth(&cost, 7), 7);
                warm.observe(7, 7);
            }
        }
    }
    #[test]
    fn route_pressure_changes_unmeasured_width_price() {
        let mut cost = SpecCostModel::new();
        cost.observe_verify(1, cost.predict_verify_ms(1));
        cost.observe_draft(0.1);
        let mut h = HydraController::default();
        for i in 0..8 {
            h.observe(7, usize::from(i % 4 == 0));
        }
        let mut overlap = cost.clone();
        for _ in 0..16 {
            cost.observe_unique_experts(2, 0, 32.);
            overlap.observe_unique_experts(2, 0, 16.);
        }
        assert_eq!(h.depth(&cost, 7), 0);
        assert_eq!(h.depth(&overlap, 7), 1);
    }

    #[test]
    fn tree_censor_and_plateau() {
        let mut h = HydraController::default();
        h.tree(&[-1, 0, 0, 1], &[0, 1]);
        h.observe(1, 1);
        assert_eq!(&h.trials[..3], &[2, 1, 0]);
        let mut c = Curve {
            width: [2.5; 65],
            expert: 0.,
            fork: 0.,
            kv: 0.,
        };
        c.width[0] = 1.;
        assert_eq!(h.best(&c, 2), 0);
        for _ in 0..8 {
            h.observe(2, 2);
        }
        assert_eq!(h.best(&c, 2), 2);
    }
}
