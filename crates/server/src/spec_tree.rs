//! Request-local native MTP planning. Scores never enter the target sampler.
use model::dflash::{CandidateTree, TREE_DP_MAX_CAND};
use model::spec_tree::Tree;

pub(super) const LINUX_ARM: bool = cfg!(all(target_os = "linux", target_arch = "aarch64"));

fn configured_width(value: Option<&str>, linux_arm: bool) -> Option<usize> {
    match value {
        None => linux_arm.then_some(10),
        Some(v) => v.trim().parse().ok().filter(|n| (6..=16).contains(n)),
    }
}

pub(super) fn budget() -> Option<usize> {
    let value = std::env::var_os("OXE_MTP_TREE");
    configured_width(value.as_ref().map(|v| v.to_str().unwrap_or("")), LINUX_ARM)
}

pub(super) fn depth(pin: Option<usize>, calibrated: bool) -> usize {
    pin.unwrap_or(if calibrated { 5 } else { 3 }).min(5)
}

/// A selected copy has already beaten the linear MTP rate estimate.
/// Budget about 40 ms for extra verify rows beyond the six-row spine.
pub(super) fn cpu_width(
    requested: usize,
    resident: bool,
    greedy: bool,
    copy: Option<usize>,
    marginal_ms: f32,
    expensive: bool,
) -> Option<usize> {
    if !resident || !greedy || copy.is_some_and(|k| k >= 2) {
        return None;
    }
    if expensive {
        // The six-row spine alone is over budget. Keep the anchor and
        // four proposals, or take even a short winning copy.
        return copy.is_none().then_some(requested.min(5));
    }
    let extra = (40.0 / marginal_ms.max(0.1)) as usize;
    Some(requested.min(6 + extra.min(4)))
}

#[derive(Default)]
pub(super) struct Calibration {
    // Measure only full spines. A smaller width amortizes fixed work
    // across fewer rows and would bias its own cost estimate upward.
    wide_ms_per_row: Option<f64>,
    narrow_windows: u8,
    lane_ms: [Option<f64>; 3],
    rounds: u32,
    pub bypassed: u64,
    pub skipped_depths: u64,
    pub high_hits: u64,
    // Separate by sampling mode, rank and confidence quintile.
    bins: [[(u32, u32); 15]; 2],
}

impl Calibration {
    pub fn observe_batch(&mut self, lanes: usize, ms: f64) {
        let v = &mut self.lane_ms[lanes - 1];
        *v = Some(v.map_or(ms, |old| old * 0.8 + ms * 0.2));
    }
    pub fn explore(&mut self) -> bool {
        self.rounds = self.rounds.wrapping_add(1);
        self.rounds.is_multiple_of(16)
    }

    pub fn observe_verify(&mut self, rows: usize, ms: f64) {
        if rows >= 6 {
            self.narrow_windows = 0;
            let sample = ms / rows as f64;
            self.wide_ms_per_row =
                Some(self.wide_ms_per_row.map_or(sample, |v| (v + sample) * 0.5));
        } else if self.expensive_verify() {
            self.narrow_windows += 1;
            if self.narrow_windows == 8 {
                // Forget a cold outlier and measure the next eligible full spine.
                self.wide_ms_per_row = None;
            }
        }
    }

    pub fn expensive_verify(&self) -> bool {
        self.wide_ms_per_row.is_some_and(|ms| ms >= 16.)
    }
}

#[test]
fn retry_wide_after_cold_spine() {
    let mut c = Calibration::default();
    c.observe_verify(6, 600.);
    for _ in 0..8 {
        assert!(c.expensive_verify());
        c.observe_verify(5, 90.);
    }
    assert!(!c.expensive_verify());
    c.observe_verify(6, 30.);
    assert!(!c.expensive_verify());
}

pub(super) struct Plan {
    c: CandidateTree,
    bin: [Option<usize>; TREE_DP_MAX_CAND],
    sampled: bool,
    narrow: bool,
}

impl Plan {
    pub fn new(root: u32, sampled: bool) -> Self {
        Self {
            c: CandidateTree::root_only(root),
            bin: [None; TREE_DP_MAX_CAND],
            sampled,
            narrow: false,
        }
    }
    pub fn allow_narrow(&mut self) {
        self.narrow = true;
    }
    pub fn expand(&mut self, cal: &Calibration, parent: usize, tokens: &[i32], probs: &[f32]) {
        let mut remaining = 1.;
        for (rank, (&token, &p)) in tokens.iter().zip(probs).take(3).enumerate() {
            if token < 0 || !p.is_finite() || p <= 0. {
                continue;
            }
            let b = rank * 5 + ((p * 5.) as usize).min(4);
            let (hit, n) = cal.bins[self.sampled as usize][b];
            let q = ((hit as f32 + 8. * p) / (n as f32 + 8.)).min(remaining);
            if q <= 0. {
                break;
            }
            if let Some(i) = self
                .c
                .push(parent, token as u32, self.c.raw_survivals[parent] * q)
            {
                self.bin[i] = Some(b);
                remaining -= q;
            }
        }
    }
    pub fn hint(&mut self, chain: &[u32], confidence: f32, depth: usize) {
        let mut parent = 0;
        for &t in chain.iter().take(depth) {
            if let Some(i) = self.child(parent, t) {
                parent = i
            } else if let Some(i) =
                self.c
                    .push(parent, t, self.c.raw_survivals[parent] * confidence)
            {
                parent = i
            } else {
                break;
            }
        }
    }
    fn child(&self, p: usize, t: u32) -> Option<usize> {
        (1..self.c.len).find(|&i| self.parent(i) == p && self.token(i) == t)
    }
    pub fn parent(&self, i: usize) -> usize {
        self.c.parents[i] as usize
    }
    pub fn token(&self, i: usize) -> u32 {
        self.c.tokens[i]
    }
    pub fn beam(&self, depth: usize, cap: usize) -> Vec<usize> {
        let mut nodes: Vec<_> = (1..self.c.len)
            .filter(|&i| self.c.depth[i] as usize == depth && self.bin[i].is_some())
            .collect();
        let scores = &self.c.raw_survivals;
        nodes.sort_by(|&i, &j| scores[j].total_cmp(&scores[i]));
        if let Some(&best) = nodes.first() {
            // Spend parallel work on competitive alternatives at ambiguous prefixes.
            nodes.retain(|&i| scores[i] * 4. >= scores[best]);
        }
        nodes.truncate(cap.min(if depth == 1 { 3 } else { 2 }));
        nodes
    }
    /// Project a single continuation per lane using the calibrated conditional
    /// probability of its incoming edge. Repack to charge for displaced rows
    /// and changed sibling counts even when the verify budget is already full.
    pub fn trim_beam(
        &self,
        beam: &mut Vec<usize>,
        cal: &Calibration,
        width: usize,
        spent: f64,
        prior: f64,
        verify: impl Fn(usize, usize) -> f64,
    ) {
        let Some((_, mut best)) = Self::priced(&self.c, width, 5, 2, |n, s| spent + verify(n, s))
        else {
            beam.clear();
            return;
        };
        let mut keep = 0;
        let mut projected = self.c;
        for (j, &i) in beam.iter().enumerate() {
            let reach = self.c.raw_survivals[i];
            let conditional = reach / self.c.raw_survivals[self.parent(i)];
            if j == 0 && conditional < 0.6 {
                break;
            }
            if projected.push(i, u32::MAX, reach * conditional).is_none() {
                break;
            }
            let extra = cal.lane_ms[j].unwrap_or(prior * (1. + 0.25 * j as f64));
            // R_next > R_current iff delta_expected > R_current * delta_ms.
            if let Some((_, rate)) =
                Self::priced(&projected, width, 5, 2, |n, s| spent + extra + verify(n, s))
            {
                if rate > best {
                    best = rate;
                    keep = j + 1;
                }
            }
        }
        beam.truncate(keep);
    }
    pub fn pack(
        &self,
        width: usize,
        depth: usize,
        cost: impl Fn(usize, usize) -> f64,
    ) -> Option<Tree> {
        let floor = if self.narrow { 2 } else { 6 };
        let (n, _) = Self::priced(&self.c, width, depth, floor, cost)?;
        Tree::pack(&self.c, n, depth)
    }
    fn priced(
        c: &CandidateTree,
        width: usize,
        depth: usize,
        floor: usize,
        cost: impl Fn(usize, usize) -> f64,
    ) -> Option<(usize, f64)> {
        let (tree, src) = Tree::pack_ordered(c, width, depth)?;
        let mut children = 0u16;
        let mut siblings = 0;
        let mut expected = 1.;
        let mut best = (tree.tokens().len(), 0.);
        for (i, &node) in src.iter().enumerate().take(tree.tokens().len()).skip(1) {
            let p = tree.parents()[i] as usize;
            siblings += usize::from(children & (1 << p) != 0);
            children |= 1 << p;
            expected += f64::from(c.raw_survivals[node]);
            if i + 1 >= floor {
                let rate = expected / cost(i + 1, siblings).max(0.001);
                if rate > best.1 {
                    best = (i + 1, rate)
                }
            }
        }
        Some(best)
    }
    // Only visited parents have an observed target. Include unselected alternatives
    // at those parents, never count an unreachable descendant as a rejection.
    pub fn observe(&self, cal: &mut Calibration, output: &[u32]) -> [i8; 5] {
        let mut curve = [-1; 5];
        let mut p = 0;
        for (&token, result) in output.iter().zip(&mut curve) {
            for i in 1..self.c.len {
                if self.parent(i) != p {
                    continue;
                }
                if let Some(b) = self.bin[i] {
                    let (hit, n) = &mut cal.bins[self.sampled as usize][b];
                    *hit += u32::from(self.token(i) == token);
                    *n += 1;
                    if b < 5 {
                        *result = i8::from(self.token(i) == token)
                    }
                }
            }
            let Some(next) = self.child(p, token) else {
                break;
            };
            p = next;
        }
        curve
    }
}

#[test]
fn adaptive_mtp_lane_prices_and_calibration() {
    let mut cal = Calibration::default();
    let mut plan = Plan::new(0, false);
    plan.expand(&cal, 0, &[1, 2, 3], &[0.62, 0.20, 0.18]);
    for lanes in 1..=3 {
        cal.observe_batch(lanes, 1.);
    }
    let pick = |cal: &Calibration| {
        let mut beam = plan.beam(1, 3);
        plan.trim_beam(&mut beam, cal, 10, 1., 1., |_, siblings| {
            40. + siblings as f64
        });
        beam.len()
    };
    assert_eq!(pick(&cal), 3);
    cal.observe_batch(3, 100.);
    assert_eq!(pick(&cal), 2);
    cal.observe_batch(2, 100.);
    assert_eq!(pick(&cal), 1);
    for _ in 0..8 {
        plan.observe(&mut cal, &[4]);
    }
    let mut calibrated = Plan::new(0, false);
    calibrated.expand(&cal, 0, &[1], &[0.62]);
    let mut b = calibrated.beam(1, 3);
    calibrated.trim_beam(&mut b, &cal, 10, 1., 1., |_, _| 40.);
    assert!(b.is_empty());
}

#[test]
fn adaptive_mtp_margins() {
    let mut cal = Calibration::default();
    for _ in 0..15 {
        assert!(!cal.explore())
    }
    assert!(cal.explore());
    for (p, expected) in [(0.55, 1), (0.98, 5)] {
        let mut plan = Plan::new(0, false);
        plan.allow_narrow();
        for d in 1..=5 {
            plan.expand(&cal, d - 1, &[d as i32], &[p]);
            let mut b = plan.beam(d, 3);
            plan.trim_beam(&mut b, &cal, 10, 2. * d as f64, 2., |n, _| {
                40. + n as f64 * 3.
            });
            if b.is_empty() {
                break;
            }
        }
        assert_eq!(plan.c.len, expected + 1);
    }
    let mut plan = Plan::new(0, false);
    plan.expand(&cal, 0, &[1, 2], &[0.7, 0.3]);
    cal.observe_batch(1, 100.);
    cal.observe_batch(2, 120.);
    let mut b = plan.beam(1, 3);
    plan.trim_beam(&mut b, &cal, 10, 2., 2., |_, _| 40.);
    assert!(b.is_empty());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::{sample_distribution, Sampler, SamplingParams};

    #[test]
    fn resident_cost_limits_branches_and_allows_narrow_verification() {
        let mut plan = Plan::new(0, true);
        plan.expand(&Calibration::default(), 0, &[1, 2, 3], &[0.5, 0.3, 0.2]);
        plan.allow_narrow();
        let mut beam = plan.beam(1, 3);
        plan.trim_beam(&mut beam, &Calibration::default(), 10, 2., 2., |_, _| 40.);
        assert!(beam.is_empty());
        let narrow = plan.pack(10, 5, |n, _| n as f64).unwrap();
        assert_eq!(narrow.tokens(), &[0, 1]);
        assert_eq!(plan.beam(1, 3), [1, 2, 3]);
        assert_eq!(plan.pack(10, 5, |_, _| 1.).unwrap().tokens().len(), 4);
    }

    #[test]
    fn linux_arm_defaults_require_resident_strict_greedy() {
        let plan = |value, slots, temperature, strict| {
            let width = configured_width(value, true)?;
            cpu_width(
                width,
                slots == 256,
                temperature == 0.0 && strict,
                None,
                4.,
                false,
            )
        };
        assert_eq!(plan(None, 256, 0., true), Some(10));
        assert_eq!(plan(None, 255, 0., true), None);
        assert_eq!(plan(None, 256, 0.7, true), None);
        assert_eq!(plan(None, 256, 0., false), None);
        assert_eq!(plan(Some("0"), 256, 0., true), None);
        assert_eq!(plan(Some("7"), 256, 0., true), Some(7));
        assert_eq!(configured_width(None, false), None);
        assert_eq!(depth(None, true), 5);
        assert_eq!(depth(Some(3), true), 3);
        assert_eq!(depth(None, false), 3);
    }

    #[test]
    fn cpu_tree_requires_resident_greedy_and_defers_to_copy() {
        assert_eq!(cpu_width(10, false, true, None, 5., false), None);
        assert_eq!(cpu_width(10, true, false, None, 5., false), None);
        assert_eq!(cpu_width(10, true, true, Some(2), 5., false), None);
        assert_eq!(cpu_width(10, true, true, None, 5., false), Some(10));
        assert_eq!(cpu_width(10, true, true, None, 18., false), Some(8));
        assert_eq!(cpu_width(6, true, true, None, 5., false), Some(6));
    }

    #[test]
    fn expensive_spine_limits_drafting_until_calibration_reset() {
        let mut cal = Calibration::default();
        cal.observe_verify(6, 72.);
        assert!(!cal.expensive_verify());
        cal.observe_verify(6, 120.);
        cal.observe_verify(5, 40.);
        assert!(cal.expensive_verify());
        assert_eq!(cpu_width(10, true, true, None, 6., true), Some(5));
        assert_eq!(cpu_width(10, true, true, Some(1), 6., true), None);
        assert!(!Calibration::default().expensive_verify());
    }

    #[test]
    fn branching_and_stall_recovery() {
        let mut cal = Calibration::default();
        let mut p = Plan::new(0, false);
        p.expand(&cal, 0, &[1, 2, 3], &[0.4, 0.35, 0.25]);
        assert_eq!(p.beam(1, 3), [1, 2, 3]);
        for i in 1..=3 {
            p.expand(&cal, i, &[4, 5, 6], &[0.95, 0.04, 0.01]);
        }
        p.hint(&[2, 4, 7, 8, 9], 0.9, 5);
        let narrow = p.pack(12, 5, |n, _| if n > 6 { 1e6 } else { 1. }).unwrap();
        assert_eq!(narrow.tokens().len(), 6);
        let wide = p.pack(12, 5, |_, _| 1.).unwrap();
        assert_eq!(wide.tokens().len(), 12);
        assert_eq!(
            wide.walk(|i, _| match wide.tokens()[i] {
                0 => 2,
                2 => 4,
                4 => 7,
                7 => 8,
                8 => 9,
                _ => 0,
            })
            .lanes()
            .len(),
            6
        );
        assert_eq!(p.observe(&mut cal, &[2, 4, 7]), [0, 1, -1, -1, -1]);
        assert_eq!(cal.bins[0][4], (1, 1));
        assert_eq!(cal.bins[1], [(0, 0); 15]);
    }

    #[test]
    fn target_cdf_reuses_siblings_and_preserves_rng() {
        let rows = [
            [1., 0.9, 0.8, 0.7],
            [0., 1., -1., 0.],
            [1., 2., 3., 4.],
            [1., 0., 0., 1.],
        ];
        let p = SamplingParams {
            temperature: 0.6,
            seed: 42,
            top_k: 4,
            top_p: 1.,
            min_p: 0.,
            ..Default::default()
        };
        let mut serial = Sampler::new(p.clone());
        let mut spec = Sampler::new(p.clone());
        let tree = Tree::from_graph(&[3, 0, 1, 2], &[-1, 0, 0, 2]).unwrap();
        let mut hist = [0; 4];
        let mut deep = 0;
        for _ in 0..50000 {
            let path = tree.walk(|i, point| {
                let t = spec.tree_draw(&rows[i], point);
                assert_eq!(t, serial.sample(&rows[i]));
                serial.accept(t);
                t
            });
            hist[path.output()[0] as usize] += 1;
            deep += usize::from(path.lanes().len() == 3);
        }
        assert!(deep > 100);
        let tv = sample_distribution(&rows[0], &p)
            .into_iter()
            .map(|(i, q)| (f64::from(hist[i as usize]) / 50000. - q).abs())
            .sum::<f64>()
            / 2.;
        eprintln!("synthetic TV={tv}");
        assert!(tv < 0.01, "TV={tv}");
    }

    #[test]
    fn measured_prose_top_eight() {
        // IQ3_S lighthouse prompt, first plain target row. Log probabilities
        // differ from logits by a constant. Renumber the eight retained IDs.
        let row = [
            -0.7689679, -1.8261254, -2.4465954, -3.1392834, -3.1835225, -3.8456185, -3.993501,
            -4.605368,
        ];
        let params = SamplingParams {
            temperature: 0.6,
            seed: 42,
            top_k: 8,
            top_p: 1.,
            min_p: 0.,
            ..Default::default()
        };
        let mut serial = Sampler::new(params.clone());
        let mut spec = Sampler::new(params.clone());
        let tree = Tree::from_graph(&[7, 2, 1, 0], &[-1, 0, 0, 0]).unwrap();
        let mut counts = [0_u32; 8];
        for _ in 0..50000 {
            let path = tree.walk(|_, point| {
                let t = spec.tree_draw(&row, point);
                assert_eq!(t, serial.sample(&row));
                serial.accept(t);
                t
            });
            counts[path.output()[0] as usize] += 1;
        }
        let tv = sample_distribution(&row, &params)
            .into_iter()
            .map(|(i, q)| (f64::from(counts[i as usize]) / 50000. - q).abs())
            .sum::<f64>()
            / 2.;
        eprintln!("measured TV={tv}");
        assert!(tv < 0.01);
    }
}
