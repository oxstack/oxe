//! Request-local greedy proposal budgets. No logits, KV or verifier decisions
//! cross this boundary. The last proposer predicts the next one. Charge a
//! switched round to the proposer that actually ran.
const MAX: usize = 32;

#[derive(Default)]
struct Curve {
    probability: [f64; MAX],
    observed: [bool; MAX],
    ms: [f64; MAX],
    offered: [f64; MAX],
    rounds: usize,
}

impl Curve {
    fn observe(&mut self, k: usize, attempted: usize, accepted: usize, ms: f64) {
        if !ms.is_finite() || ms <= 0. {
            return;
        }
        let cost = &mut self.ms[k - 1];
        // A driver may choose plain decode even with a positive budget.
        // Charge it to K so an empty proposal cannot stall exploration.
        let weight = if *cost == 0. { 1. } else { 0.25 };
        *cost += weight * (ms - *cost);
        let offered = &mut self.offered[k - 1];
        *offered += weight * (f64::from(attempted != 0) - *offered);
        // A rejection censors all later positions. A short proposal with
        // every position accepted supplies no negative observation.
        for i in 0..k.min(attempted).min(accepted + 1) {
            let old = if self.observed[i] {
                self.probability[i]
            } else {
                0.6
            };
            self.probability[i] = old * 0.75 + 0.25 * f64::from(i < accepted);
            self.observed[i] = true;
        }
        self.rounds += 1;
    }

    fn choose(&self, cap: usize) -> usize {
        // At seven the drivers unlock extended SAM/tree proposals. Do
        // not spend exploration rounds on aliases of this same budget.
        let widths = [cap, 3, 1, 5, 2, 4, 6];
        if self.rounds > 0 && self.rounds.is_multiple_of(12) {
            return cap;
        }
        for k in widths {
            if k <= cap && self.ms[k - 1] == 0. {
                return k;
            }
        }
        let (mut survival, mut expected) = (1., 1.);
        let (mut best, mut rate) = (cap, 0.);
        for i in 0..cap {
            survival *= if self.observed[i] {
                self.probability[i]
            } else {
                0.6
            };
            expected += survival;
            if self.ms[i] > 0. {
                let tokens = 1. + self.offered[i] * (expected - 1.);
                if tokens / self.ms[i] > rate {
                    best = i + 1;
                    rate = tokens / self.ms[i];
                }
            }
        }
        best
    }
}

#[derive(Default)]
pub(crate) struct Controller {
    // Neural and copy curves are separate at short and long context.
    curves: [[Curve; 2]; 2],
    copy: bool,
    short_dspark: bool,
    copy_only: bool,
    relaxed: bool,
    full_hit: bool,
    planner: crate::spec_cost::Planner,
}

impl Controller {
    pub fn for_request<E: crate::engine::Engine>(
        engine: &E,
        params: &crate::generate::GenParams,
        tuned: bool,
        allow_relaxed: bool,
    ) -> Option<Box<Self>> {
        let short_dspark = allow_relaxed && engine.relaxed_ev_depth();
        let setting = std::env::var_os("OXE_EV_DEPTH");
        (!tuned
            && (!params.fast_mode.is_fast() || short_dspark)
            && params.sampling.temperature <= 0.
            && params.spec_depth.is_none()
            && (2..=MAX).contains(&engine.spec_max_depth())
            && setting.as_ref().map_or(short_dspark, |v| v == "1")
            && engine.neural_copy_rounds().is_some())
        .then(|| {
            Box::new(Self {
                relaxed: params.fast_mode.is_fast(),
                short_dspark,
                copy_only: setting.is_none() && !params.fast_mode.is_turbo(),
                ..Self::default()
            })
        })
    }
    pub fn plain(&mut self, ms: f64) {
        self.planner.observe_plain(ms);
    }
    pub fn priced<E: crate::engine::Engine>(
        &mut self,
        cap: usize,
        past: usize,
        engine: &E,
    ) -> usize {
        // Automatic short strict and fast requests keep their first neural
        // block. Only bound the probe immediately following a local copy.
        if self.copy_only {
            return if self.copy && past < 256 {
                cap.min(if self.relaxed && self.full_hit { 4 } else { 5 })
            } else {
                cap
            };
        }
        // A depth of six unlocks a full-width DSpark tree. Bound short
        // relaxed probes and the first strict probe after a local copy.
        let cap = if self.short_dspark && (self.copy || self.relaxed) && past < 256 {
            cap.min(5)
        } else {
            cap.min(MAX)
        };
        if cap == 0 {
            return 0;
        }
        // Keep productive relaxed blocks below the wide tree threshold.
        // A miss immediately returns control to the measured cost curve.
        if self.short_dspark && self.relaxed && self.full_hit && past < 256 {
            return cap.min(4);
        }
        if self.planner.probe() {
            self.planner.rounds += 1;
            return cap;
        }
        let curve = &self.curves[usize::from(past >= 4096)][usize::from(self.copy)];
        let explore = self.choose(cap, past);
        if curve.rounds == 0 && self.planner.rounds == 0 {
            return 0;
        }
        if curve.ms[explore - 1] == 0. || curve.rounds.is_multiple_of(12) {
            return explore;
        }
        let mut survival = 1.;
        let mut expected = 1.;
        self.planner.choose((0..cap).map(|i| {
            survival *= if curve.observed[i] {
                curve.probability[i]
            } else {
                0.6
            };
            expected += survival;
            (
                i + 1,
                1. + curve.offered[i] * (expected - 1.),
                curve.ms[i],
                engine.spec_marginal_ms(i + 1),
            )
        }))
    }
    pub fn choose(&self, cap: usize, past: usize) -> usize {
        self.curves[usize::from(past >= 4096)][usize::from(self.copy)].choose(cap)
    }
    pub fn observe(
        &mut self,
        past: usize,
        copy: bool,
        k: usize,
        attempted: usize,
        accepted: usize,
        ms: f64,
    ) {
        self.full_hit = attempted >= 3 && attempted == accepted;
        self.copy = copy;
        self.curves[usize::from(past >= 4096)][usize::from(copy)]
            .observe(k, attempted, accepted, ms);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn short_automatic_probe_preserves_neural_depth_and_recovers() {
        let engine = crate::engine::StubEngine::new(4096, 32, 1, vec![2, 3]);
        for relaxed in [false, true] {
            let mut c = Controller {
                short_dspark: true,
                copy_only: true,
                relaxed,
                ..Default::default()
            };
            assert_eq!(c.priced(7, 42, &engine), 7);
            c.observe(42, true, 7, 7, 7, 10.);
            assert_eq!(c.priced(7, 50, &engine), if relaxed { 4 } else { 5 });
            assert_eq!(c.priced(2, 50, &engine), 2);
            assert_eq!(c.priced(7, 256, &engine), 7);
            c.observe(50, false, 4, 4, 1, 10.);
            assert_eq!(c.priced(7, 52, &engine), 7);
        }
    }
    #[test]
    fn short_dspark_copy_bounds_the_next_probe() {
        let engine = crate::engine::StubEngine::new(4096, 32, 1, vec![2, 3]);
        for (relaxed, copy, past, expected) in [
            (true, true, 255, 5),
            (true, false, 255, 7),
            (false, true, 255, 7),
            (true, true, 256, 7),
        ] {
            let mut c = Controller {
                short_dspark: relaxed,
                ..Controller::default()
            };
            c.plain(10.);
            c.observe(50, copy, 3, 3, 3, 10.);
            assert_eq!(c.priced(7, past, &engine), expected);
        }
    }
    #[test]
    fn short_relaxed_retains_productive_depth_until_a_miss() {
        let engine = crate::engine::StubEngine::new(4096, 32, 1, vec![2, 3]);
        let mut c = Controller {
            short_dspark: true,
            relaxed: true,
            ..Controller::default()
        };
        c.plain(10.);
        c.observe(50, false, 3, 3, 3, 10.);
        assert_eq!(c.priced(7, 54, &engine), 4);
        assert_eq!(c.priced(2, 54, &engine), 2);
        c.observe(54, false, 5, 5, 4, 10.);
        assert_eq!(c.priced(7, 59, &engine), 1);
    }

    #[test]
    fn spec_cost_engine_prefers_lower_wall_time() {
        let engine = crate::engine::StubEngine::new(4096, 32, 1, vec![2, 3]);
        let mut c = Controller::default();
        assert_eq!(c.priced(7, 0, &engine), 0);
        c.plain(10.);
        let curve = &mut c.curves[0][0];
        curve.rounds = 11;
        curve.ms[..7].fill(100.);
        curve.ms[6] = 35.;
        curve.ms[3] = 21.;
        curve.observed.fill(true);
        curve.probability[..7].copy_from_slice(&[1., 1., 0.5, 0.6, 2. / 3., 1., 0.]);
        curve.offered.fill(1.);
        assert_eq!(c.priced(7, 0, &engine), 4);
        c.curves[0][0].ms.fill(100.);
        assert_eq!(c.priced(7, 0, &engine), 0);
    }
    #[test]
    fn rejection_censors_suffix_and_short_success_is_not_failure() {
        let mut c = Curve::default();
        c.observe(7, 7, 1, 10.);
        assert_eq!(&c.observed[..3], &[true, true, false]);
        let p = c.probability[1];
        c.observe(7, 1, 1, 10.);
        assert_eq!(p, c.probability[1]);
    }
    #[test]
    fn plain_rounds_cost_time_but_do_not_count_as_rejections() {
        let mut c = Curve::default();
        c.observe(7, 0, 0, 4.);
        assert_eq!(c.choose(7), 3);
        assert_eq!(c.ms[6], 4.);
        assert_eq!(c.offered[6], 0.);
        assert!(!c.observed[0]);
    }
    #[test]
    fn cost_and_survival_drive_depth_and_recovery() {
        let mut c = Controller::default();
        for accepted in [0, 7] {
            for _ in 0..47 {
                for k in 1..=7 {
                    c.observe(0, false, k, k, k.min(accepted), 10. + k as f64);
                }
            }
            assert_eq!(c.choose(7, 0), if accepted == 0 { 1 } else { 7 });
            assert_eq!(c.choose(7, 5000), 7);
        }
        c.observe(0, true, 7, 7, 7, 4.);
        assert_eq!(c.choose(7, 0), 3);
    }
}
