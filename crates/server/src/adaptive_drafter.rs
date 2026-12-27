//! A per-generation ceiling on proposals. Only the existing target verifier
//! can commit a token. The controller never reads logits or draws randomness.
pub(crate) fn mode(key: &str) -> &'static str {
    match std::env::var(key).ok().as_deref().map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("on") => "on",
        Some(v) if v.eq_ignore_ascii_case("auto") => "auto",
        _ => "off",
    }
}

#[derive(Clone, Debug, Default)]
pub struct Report {
    pub mode: &'static str,
    pub escalations: u64,
    pub throttles: u64,
    pub rounds: u64,
    pub accepted: u64,
}

static TOTALS: std::sync::LazyLock<std::sync::Mutex<Report>> =
    std::sync::LazyLock::new(Default::default);

pub fn totals() -> Report {
    TOTALS.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

impl Report {
    pub fn add(&mut self, other: &Self) {
        self.rounds += other.rounds;
        self.accepted += other.accepted;
        self.escalations += other.escalations;
        self.throttles += other.throttles;
    }
    pub fn publish(&self) {
        if self.rounds > 0 && self.mode != "off" {
            TOTALS.lock().unwrap_or_else(|e| e.into_inner()).add(self);
        }
    }
    pub fn mean(&self) -> f64 {
        self.accepted as f64 / self.rounds.max(1) as f64
    }
}

pub(crate) struct Controller {
    pub report: Report,
    width: usize,
    min_width: usize,
    acceptance: Option<f64>,
    ratio: Option<f64>,
    streak: usize,
    pub cost: Option<(f64, f64)>,
}

impl Controller {
    pub fn new(mode: &'static str, min_width: usize) -> Self {
        Self {
            report: Report {
                mode,
                ..Default::default()
            },
            width: if mode == "off" { usize::MAX } else { min_width },
            min_width,
            acceptance: None,
            ratio: None,
            streak: 0,
            cost: None,
        }
    }

    pub fn cap(&self, limit: usize) -> usize {
        limit.min(self.width)
    }

    pub fn observe(&mut self, drafted: u64, used: usize, limit: usize) {
        if drafted == 0 {
            return;
        }
        let accepted = drafted.min(used as u64);
        self.report.rounds += 1;
        self.report.accepted += accepted;
        if self.report.mode == "off" {
            return;
        }
        let sample = accepted as f64 / drafted as f64;
        let ewma = self
            .acceptance
            .map_or(sample, |old| 0.65 * old + 0.35 * sample);
        self.acceptance = Some(ewma);
        if let Some((d, v)) = self.cost.take().filter(|&(d, v)| d > 0. && v > 0.) {
            self.ratio = Some(self.ratio.map_or(v / d, |old| 0.75 * old + 0.25 * v / d));
        }
        // Expensive verification needs stronger evidence before widening.
        let costly = self.ratio.is_some_and(|r| r > 4.);
        if sample < 0.25 || ewma < 0.5 {
            self.streak = 0;
            self.report.throttles += u64::from(self.width > self.min_width);
            self.width = self.min_width;
        } else if ewma > 0.75 && sample >= 0.75 {
            self.streak += 1;
            let required = if self.report.mode == "auto" { 3 } else { 2 };
            if self.streak >= required + 2 * usize::from(costly) && self.width < limit.min(8) {
                self.width = (if self.width == 1 { 4 } else { 8 }).min(limit);
                self.report.escalations += 1;
                self.streak = 0;
            }
        } else {
            self.streak = 0;
        }
    }
}

#[test]
fn adaptive_spans() {
    let mut c = Controller::new("on", 1);
    let mut widths = Vec::new();
    let mut output = Vec::new();
    for i in 0..24 {
        let width = c.cap(16);
        widths.push(width);
        let target = (i * 10..i * 10 + width).collect::<Vec<_>>();
        let draft = if (8..14).contains(&i) {
            vec![999; width]
        } else {
            target.clone()
        };
        let hits = target
            .iter()
            .zip(&draft)
            .take_while(|(a, b)| a == b)
            .count();
        output.extend_from_slice(&draft[..hits]);
        output.extend_from_slice(&target[hits..]);
        assert!(output.ends_with(&target));
        c.cost = Some((1., 2.));
        c.observe(width as u64, hits, 16);
    }
    eprintln!(
        "widths={widths:?} {:?} mean={:.3}",
        c.report,
        c.report.mean()
    );
    assert_eq!(&widths[..5], &[1, 1, 4, 4, 8]);
    assert_eq!(&widths[9..15], &[1; 6]);
    assert_eq!((c.report.escalations, c.report.throttles), (4, 1));
    let mut costly = Controller::new("auto", 1);
    for _ in 0..4 {
        costly.cost = Some((1., 10.));
        costly.observe(1, 1, 8);
    }
    assert_eq!(costly.cap(8), 1);
    costly.observe(1, 1, 8);
    assert_eq!(costly.cap(3), 3);
    assert_eq!(Controller::new("off", 1).cap(23), 23);
}

/// Short, request-local MTP runs. A copy never consumes a neural turn.
/// After a miss, give blk.40 one chance, then stay only while it accepts.
/// Periodically probe DFlash2 even after a perfect MTP streak.
#[cfg(feature = "flash")]
#[derive(Default)]
pub(crate) struct Cascade {
    remaining: u8,
}

#[cfg(feature = "flash")]
impl Cascade {
    pub fn prefer_mtp(&self) -> bool {
        self.remaining != 0
    }

    pub fn fallback(proposals: usize, confidence: f32, floor: f32) -> bool {
        proposals == 0 || !confidence.is_finite() || confidence < floor.max(0.35)
    }

    pub fn observe_dflash(&mut self, path: &[i32], active_parents: &[i32], missed_vocab: bool) {
        // At a leaf the next token is a bonus anchor, not a failed prediction.
        // Siblings can remain even when every edge on this path was accepted.
        let rejected_child =
            missed_vocab && path.last().is_some_and(|p| active_parents.contains(p));
        self.remaining = if path.len() == 1 || rejected_child {
            3
        } else {
            0
        };
    }

    pub fn observe_mtp(&mut self, accepted: usize) {
        self.remaining = if accepted == 0 {
            0
        } else if self.remaining == 0 {
            2
        } else {
            self.remaining - 1
        };
    }
}

#[cfg(feature = "flash")]
#[test]
fn cascade_abstention_miss_confidence_and_reprobe() {
    assert!(Cascade::fallback(0, 1., 0.));
    assert!(Cascade::fallback(3, 0.3, 0.));
    assert!(Cascade::fallback(1, f32::NAN, 0.));
    assert!(Cascade::fallback(2, 0.6, 0.7));
    assert!(!Cascade::fallback(1, 0.6, 0.));
    let mut c = Cascade::default();
    for (miss, path) in [(true, &[0, 1, 2][..]), (false, &[0][..])] {
        c.observe_dflash(path, &[-1, 0, 1, 2], miss);
        for k in [3, 1, 2] {
            assert!(c.prefer_mtp());
            c.observe_mtp(k);
        }
        assert!(!c.prefer_mtp());
    }
    c.observe_mtp(1);
    assert!(c.prefer_mtp());
    c.observe_mtp(0);
    assert!(!c.prefer_mtp());
}

#[cfg(feature = "flash")]
#[test]
fn cascade_ignores_unseen_bonus_anchor_at_linear_and_tree_leaves() {
    let mut c = Cascade::default();
    c.observe_dflash(&[0, 1, 2], &[-1, 0, 1], true);
    assert!(!c.prefer_mtp());
    let tree = [-1, 0, 0, 2, 1];
    c.observe_dflash(&[0, 2, 3], &tree, true);
    assert!(!c.prefer_mtp());
    c.observe_dflash(&[0, 2], &tree, true);
    assert!(c.prefer_mtp());
    c.observe_dflash(&[0, 2], &tree, false);
    assert!(!c.prefer_mtp());
}
