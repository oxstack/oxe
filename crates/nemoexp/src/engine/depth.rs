//! Width costs exclude replay and teacher work, which depend on the kept prefix.
#[derive(Default, Clone, Copy)]
struct Position {
    attempted: f64,
    passed_gate: f64,
    verified: f64,
    accepted: f64,
    confidence: f64,
    draft: f64,
}

#[derive(Default, Clone, Copy)]
pub(super) struct Controller {
    verify: [f64; super::MAX_VERIFY_ROWS],
    copy_survival: Option<f64>,
    positions: [Position; 7],
    teacher: f64,
    replay: f64,
    skipped: usize,
    probes: usize,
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

    fn cost(&self, d: usize) -> f64 {
        let measured = self.verify[d];
        if measured > 0. {
            return measured;
        }
        let Some(i) = self.verify.iter().position(|&v| v > 0.) else {
            return 1. + d as f64 / 6.;
        };
        let base = self.verify[i];
        let slope = (i + 1..self.verify.len())
            .find(|&j| self.verify[j] > 0.)
            .map_or(base / (6. + i as f64), |j| {
                ((self.verify[j] - base) / (j - i) as f64).clamp(0., base / (1. + i as f64))
            });
        base + (d as f64 - i as f64) * slope
    }

    pub fn attempt(&mut self, i: usize, ms: f64, passed: bool) {
        let p = &mut self.positions[i];
        update(&mut p.draft, ms);
        p.attempted = 0.9 * p.attempted + 1.;
        p.passed_gate = 0.9 * p.passed_gate + f64::from(passed);
    }

    pub fn observe(&mut self, width: usize, ms: f64, confidence: &[f64], hits: usize) {
        // A copy suffix changes expert overlap and verify width. Its
        // latency cannot price the neural prefix alone. Still learn the
        // observed neural outcomes, including a rejection before the tail.
        if width == confidence.len() + 1 {
            update(&mut self.verify[width - 1], ms);
        }
        // A miss censors all later proposals, even though we paid for them.
        for (i, &prob) in confidence.iter().take(hits + 1).enumerate() {
            let p = &mut self.positions[i];
            p.verified = 0.9 * p.verified + 1.;
            p.accepted = 0.9 * p.accepted + f64::from(i < hits);
            p.confidence = 0.9 * p.confidence + prob;
        }
    }

    pub fn teacher(&mut self, ms_per_row: f64) {
        update(&mut self.teacher, ms_per_row);
    }
    pub fn replay(&mut self, ms: f64) {
        update(&mut self.replay, ms);
    }

    pub fn calibrated(&self, i: usize, prob: f64) -> f64 {
        let p = self.positions[i];
        // Shrink the observed calibration error toward zero on sparse trials.
        (prob + (p.accepted - p.confidence) / (4. + p.verified)).clamp(0., 1.)
    }

    pub fn worth_verifying(&self, i: usize, survival: f64) -> bool {
        survival > ((self.cost(i + 1) - self.cost(i)) / self.cost(0)).clamp(0., 1.)
    }

    pub fn next(&mut self, max: usize, initial: usize) -> usize {
        if self.positions[0].verified == 0. && self.verify.iter().all(|&v| v == 0.) {
            return initial.min(max);
        }
        // Sample plain verification once before relying on extrapolated
        // widths. A confidence veto may already have supplied this sample.
        if self.verify[0] == 0. {
            return 0;
        }
        let mut best = 0;
        let mut rate = 1. / (self.cost(0) + self.teacher);
        let mut commits = 1.;
        let mut cost = self.cost(0);
        let mut reached = 1.;
        let mut matched = 1.;
        for (i, p) in self.positions.iter().take(max).enumerate() {
            // Drafting only depends on earlier gates. Each passed gate
            // replaces the preceding width in the verifier cost mixture.
            let draft = if p.draft > 0. {
                p.draft
            } else {
                self.positions[0].draft
            };
            cost += reached * draft;
            reached *= if p.attempted > 0. {
                p.passed_gate / p.attempted
            } else {
                1.
            };
            cost += reached * (self.cost(i + 1) - self.cost(i));
            let a = if p.verified > 0. {
                p.accepted / p.verified
            } else {
                0.5
            };
            cost += reached * matched * (1. - a) * self.replay;
            matched *= a;
            let extra = reached * matched;
            commits += extra;
            // The anchor teacher row is already paid for by the first draft.
            cost += extra * self.teacher;
            let candidate = commits / cost;
            if candidate > rate {
                best = i + 1;
                rate = candidate;
            }
        }
        if best > 0 {
            self.probes = 0;
        }
        if best == max {
            self.skipped = 0;
            return best;
        }
        self.skipped += 1;
        // Revisit a losing region after eight skipped bursts, even if a
        // long run of misses preceded a change in the text.
        if self.skipped <= 8 {
            return best;
        }
        self.skipped = 0;
        if best == 0 {
            self.probes = (self.probes + 1) % 4;
            if max >= 2 && self.positions[0].accepted > 0. && self.probes == 0 {
                return 2;
            }
        }
        best + 1
    }
    pub fn profitable(&self, d: usize, expected: f64, probability: f64) -> bool {
        self.verify.iter().all(|&v| v == 0.)
            || (expected + probability) * self.cost(d) > expected * self.cost(d + 1)
    }
}

#[test]
fn measured_economics() {
    let mut c = Controller {
        verify: std::array::from_fn(|i| if i < 4 { 50. + 8. * i as f64 } else { 0. }),
        ..Default::default()
    };
    for i in 0..20 {
        c.attempt(0, 12., i % 4 == 0);
        if i % 4 == 0 {
            c.observe(2, 58., &[0.3], usize::from(i == 0));
        }
    }
    assert!(c.worth_verifying(0, 0.25));
    assert!(!c.worth_verifying(0, 0.15));
    assert_eq!(c.next(3, 3), 0);
    let probes: Vec<_> = (0..45).map(|_| c.next(3, 3)).filter(|&d| d > 0).collect();
    assert_eq!(probes, [1, 1, 1, 2, 1]);
    c.verify[..4].copy_from_slice(&[76., 82., 88., 94.]);
    for p in &mut c.positions {
        *p = Position {
            attempted: 10.,
            passed_gate: 10.,
            verified: 10.,
            accepted: 9.,
            draft: 12.,
            ..Default::default()
        };
    }
    assert_eq!(c.next(3, 3), 3);
    assert_eq!(c.next(1, 3), 1);
    c.verify[3] = 500.;
    for p in &mut c.positions {
        p.accepted = 6.5;
    }
    assert_eq!(c.next(3, 3), 2);
    assert_eq!(c.probes, 0);
    c.positions[1].accepted = 0.;
    assert_eq!(c.next(3, 3), 1);
}

#[test]
fn copy_latency_cannot_price_neural_widths() {
    let mut c = Controller::default();
    c.observe(8, 500., &[], 0);
    assert_eq!(c.next(3, 3), 3);
    c.attempt(0, 1., true);
    c.observe(5, 900., &[0.8], 1);
    assert_eq!(c.next(3, 3), 0); // Still collect a plain baseline after a fused probe.
    let mut c = Controller::default();
    c.observe(1, 50., &[], 0);
    c.observe(3, 60., &[0.8; 2], 2);
    let before = c.verify;
    c.observe(3, 800., &[], 0);
    c.observe(5, 900., &[0.8; 2], 1);
    assert_eq!(c.verify, before);
    assert_eq!(c.positions[0].accepted, 1.9);
    assert_eq!(c.positions[1].accepted, 0.9);
}

#[test]
fn censor_after_miss() {
    let mut c = Controller::default();
    c.observe(4, 50., &[0.9; 3], 1);
    assert_eq!(c.positions.map(|p| p.verified)[..3], [1., 1., 0.]);
    assert_eq!(c.positions.map(|p| p.accepted)[..3], [1., 0., 0.]);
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
    assert_eq!(c.next(3, 3), 3);
}
pub(super) fn parse_max(value: Option<&str>, coarse: bool) -> crate::Result<usize> {
    match value {
        None => Ok(if coarse { 7 } else { super::INITIAL_DEPTH }),
        Some(v) => v
            .parse()
            .ok()
            .filter(|d| (1..=7).contains(d))
            .ok_or_else(|| "invalid OXE_NEMO_MTP_MAX_DEPTH (expected 1..=7)".into()),
    }
}

#[test]
fn depth_bounds() {
    assert_eq!(parse_max(None, false).unwrap(), 3);
    assert_eq!(parse_max(None, true).unwrap(), 7);
    for d in 1..=7 {
        assert_eq!(parse_max(Some(&d.to_string()), true).unwrap(), d);
        let mut c = Controller::default();
        assert_eq!(c.next(d, d), d);
        c.observe(d + 1, 20., &vec![1.; d], d);
        assert_eq!(c.next(d, d), 0);
    }
    for invalid in ["0", "8", "bad"] {
        assert!(parse_max(Some(invalid), true).is_err());
    }
}
