//! Wall times include the output head and teacher catch-up. Unmeasured widths
//! use a linear marginal cost until the corresponding burst has been seen.
#[derive(Default, Clone, Copy)]
pub(super) struct Controller {
    verify: [f64; super::MAX_VERIFY_ROWS],
    copy_survival: Option<f64>,
    draft: f64,
    hits: f64,
    trials: f64,
    skipped: usize,
}

fn update(slot: &mut f64, sample: f64) {
    *slot = if *slot == 0.0 {
        sample
    } else {
        0.8 * *slot + 0.2 * sample
    };
}

impl Controller {
    // Only strong SAM spans train this estimate. A seven-token probe
    // continues to train it after a miss, independently of MTP confidence.
    pub fn observe_copy(&mut self, proposed: usize, accepted: usize) {
        let fraction = accepted as f64 / proposed as f64;
        self.copy_survival = Some(
            self.copy_survival
                .map_or(fraction, |p| (p + fraction) * 0.5),
        );
    }

    pub fn copy_cap(&self) -> usize {
        let p = self.copy_survival.unwrap_or(1.);
        if p < 0.75 {
            7
        } else if p < 0.95 {
            11
        } else {
            super::MAX_VERIFY_ROWS - 1
        }
    }

    pub fn observe(
        &mut self,
        rows: usize,
        verify: f64,
        attempts: usize,
        draft: f64,
        proposed: usize,
        accepted: usize,
    ) {
        update(&mut self.verify[rows - 1], verify);
        if attempts > 0 {
            update(&mut self.draft, draft / attempts as f64);
        }
        // Rows beyond the first miss never had a conditional trial.
        if proposed > 0 {
            self.hits = 0.8 * self.hits + accepted as f64;
            self.trials = 0.8 * self.trials + proposed.min(accepted + 1) as f64;
        }
    }

    fn cost(&self, d: usize) -> f64 {
        let measured = self.verify[d];
        if measured > 0. {
            return measured;
        }
        let Some(i) = self.verify.iter().position(|&v| v > 0.) else {
            return 1.;
        };
        let base = self.verify[i];
        let slope = (i + 1..self.verify.len())
            .find(|&j| self.verify[j] > 0.)
            .map_or(base / (6. + i as f64), |j| {
                ((self.verify[j] - base) / (j - i) as f64).clamp(0., base / (1. + i as f64))
            });
        base + (d as f64 - i as f64) * slope
    }

    pub fn acceptance(&self) -> Option<f64> {
        (self.trials > 0.).then(|| self.hits / self.trials)
    }

    pub fn next(&mut self) -> usize {
        let Some(p) = self.acceptance() else { return 3 };
        if p >= 0.65 {
            return 3;
        }
        let mut best = 0;
        let mut rate = 1. / self.cost(0);
        let mut expected = 1.;
        for d in 1..=if p < 0.35 { 1 } else { 3 } {
            expected += p.powi(d as i32);
            let candidate = expected / (self.cost(d) + self.draft * d as f64);
            if candidate > rate {
                best = d;
                rate = candidate;
            }
        }
        // Probe periodically so a hard span cannot disable MTP permanently.
        if best == 0 && self.skipped < 3 {
            self.skipped += 1;
            return 0;
        }
        self.skipped = 0;
        best.max(1)
    }

    pub fn profitable(&self, d: usize, expected: f64, probability: f64) -> bool {
        self.verify.iter().all(|&v| v == 0.)
            || (expected + probability) * self.cost(d) > expected * self.cost(d + 1)
    }
}

#[test]
fn conditional_depth_and_recovery() {
    let mut c = Controller::default();
    for i in 0..4 {
        c.observe(i + 1, 33. + 5. * i as f64, i, i as f64, i, 0);
    }
    assert_eq!([c.next(), c.next(), c.next(), c.next()], [0, 0, 0, 1]);
    for _ in 0..10 {
        c.observe(4, 48., 3, 3., 3, 3);
    }
    assert_eq!(c.next(), 3);
    let mut c = Controller::default();
    c.observe(4, 48., 3, 3., 3, 1);
    assert_eq!(c.acceptance(), Some(0.5));
    assert_eq!(c.next(), 2);
    c.observe(1, 20., 0, 0., 0, 0);
    c.observe(2, 40., 1, 1., 0, 0);
    c.observe(3, 47., 2, 2., 0, 0);
    assert_eq!(c.next(), 0);
}

#[test]
fn copy_backoff_and_recovery() {
    let mut c = Controller::default();
    assert_eq!(c.copy_cap(), 23);
    c.observe_copy(23, 1);
    assert_eq!(c.copy_cap(), 7);
    for _ in 0..2 {
        c.observe_copy(7, 7);
    }
    assert_eq!(c.copy_cap(), 11);
    for _ in 0..3 {
        c.observe_copy(11, 11);
    }
    assert_eq!(c.copy_cap(), 23);
    assert_eq!(c.next(), 3);
}
