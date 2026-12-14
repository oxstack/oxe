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
}

impl Controller {
    pub fn for_request<E: crate::engine::Engine>(
        engine: &E,
        params: &crate::generate::GenParams,
        tuned: bool,
    ) -> Option<Box<Self>> {
        (!tuned
            && !params.fast_mode.is_fast()
            && params.sampling.temperature <= 0.
            && params.spec_depth.is_none()
            && (2..=MAX).contains(&engine.spec_max_depth())
            && std::env::var("OXE_EV_DEPTH").as_deref() == Ok("1")
            && engine.neural_copy_rounds().is_some())
        .then(Box::default)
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
        self.copy = copy;
        self.curves[usize::from(past >= 4096)][usize::from(copy)]
            .observe(k, attempted, accepted, ms);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
