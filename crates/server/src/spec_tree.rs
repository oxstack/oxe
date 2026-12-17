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
    // Separate by sampling mode, rank and confidence quintile.
    bins: [[(u32, u32); 15]; 2],
}

impl Calibration {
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
    min_reach: Option<f32>,
}

impl Plan {
    pub fn new(root: u32, sampled: bool) -> Self {
        Self {
            c: CandidateTree::root_only(root),
            bin: [None; TREE_DP_MAX_CAND],
            sampled,
            min_reach: None,
        }
    }
    // Spending another draft call only pays when the branch saves enough
    // target work. Use the root verify price as an optimistic saving, with
    // two tokens per step as a conservative estimate of current throughput.
    pub fn price_draft(&mut self, draft_ms: f32, verify_ms: f32) {
        self.min_reach = Some((2. * draft_ms / verify_ms.max(0.01)).clamp(0.05, 0.5));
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
            nodes.retain(|&i| {
                scores[i] * 4. >= scores[best] && scores[i] >= self.min_reach.unwrap_or(0.)
            });
        }
        nodes.truncate(cap.min(if depth == 1 { 3 } else { 2 }));
        nodes
    }
    pub fn pack(
        &self,
        width: usize,
        depth: usize,
        cost: impl Fn(usize, usize) -> f64,
    ) -> Option<Tree> {
        let tree = Tree::pack(&self.c, width, depth)?;
        // Resident verification can be cheaper at small widths. Always
        // explore one child when available. Keep the original floor elsewhere.
        let floor = if self.min_reach.is_some() { 2 } else { 6 };
        let mut src = [0; model::spec_tree::LANES];
        let mut children = 0u16;
        let mut siblings = 0;
        let mut expected = 1.;
        let mut best = (0., tree.tokens().len());
        for i in 1..tree.tokens().len() {
            let p = tree.parents()[i] as usize;
            src[i] = self.child(src[p], tree.tokens()[i])?;
            siblings += usize::from(children & (1 << p) != 0);
            children |= 1 << p;
            expected += f64::from(self.c.raw_survivals[src[i]]);
            if i + 1 >= floor {
                let rate = expected / cost(i + 1, siblings).max(0.001);
                if rate > best.0 {
                    best = (rate, i + 1)
                }
            }
        }
        Tree::pack(&self.c, best.1, depth)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::{sample_distribution, Sampler, SamplingParams};

    #[test]
    fn resident_cost_limits_branches_and_allows_narrow_verification() {
        let mut plan = Plan::new(0, true);
        plan.expand(&Calibration::default(), 0, &[1, 2, 3], &[0.5, 0.3, 0.2]);
        plan.price_draft(5., 40.);
        assert_eq!(plan.beam(1, 3), [1, 2]);
        let narrow = plan.pack(10, 5, |n, _| n as f64).unwrap();
        assert_eq!(narrow.tokens(), &[0, 1]);
        plan.price_draft(1., 40.);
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
