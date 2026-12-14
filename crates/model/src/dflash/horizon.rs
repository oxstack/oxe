//! Strict proposal scheduling. All scores are draft probabilities, never target logits.
use super::{CandidateTree, SelectedTree, SPEC_TREE_MAX_VERIFY, TREE_DP_MAX_CAND};

pub fn enabled() -> bool {
    std::env::var("OXE_SPEC_HORIZON").is_ok_and(|v| v.trim() == "1")
}

/// Read once per driver. Auto follows the request's existing Horizon gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreeMode {
    Off,
    Auto,
    On,
}

impl TreeMode {
    pub fn from_env() -> Self {
        match std::env::var("OXE_SPEC_TREE").as_deref().map(str::trim) {
            Ok(v) if v.eq_ignore_ascii_case("auto") => Self::Auto,
            Ok(v) if v.eq_ignore_ascii_case("on") => Self::On,
            _ => Self::Off,
        }
    }

    pub fn enabled(self, adaptive: bool) -> bool {
        self == Self::On || (self == Self::Auto && adaptive)
    }
}

/// A live SAM occurrence may overlap the anchor, leaving no stored
/// continuation to copy. Project a short period only after three full
/// repeats (at least six tokens), then verify the entire proposal normally.
/// The caller applies the same rejected-edge filter as for any live copy.
pub fn periodic_copy(
    history: &[u32],
    anchor: u32,
    limit: usize,
    out: &mut Vec<u32>,
) -> Option<usize> {
    let limit = limit.min(SPEC_TREE_MAX_VERIFY - 1);
    if limit < 4 || history.len() < 5 {
        return None;
    }
    // Index backwards from the anchor without allocating or changing SAM.
    let back = |i: usize| {
        if i == 0 {
            anchor
        } else {
            history[history.len() - i]
        }
    };
    for period in 1..=8.min((history.len() + 1) / 3) {
        let evidence = (3 * period).max(6);
        if (0..evidence - period).all(|i| back(i) == back(i + period)) {
            out.clear();
            out.extend((0..limit).map(|i| back(period - 1 - i % period)));
            return Some(evidence);
        }
    }
    None
}

/// Reserve enough slots for the second pass even after merging cheap hints.
pub fn capacity(budget: usize, block: usize) -> usize {
    (budget * 2)
        .clamp(16, TREE_DP_MAX_CAND)
        .min(TREE_DP_MAX_CAND - block.min(7))
}

pub fn chain(budget: usize, survival: f32) -> bool {
    budget >= 12 && (0.55..=1.).contains(&survival)
}

/// Keep space for a full workspace continuation and the episodic injector.
pub const FUSION_NEURAL_CAP: usize = TREE_DP_MAX_CAND - 15 - 3;
pub const FUSION_HINT_CAP: usize = TREE_DP_MAX_CAND - 3;

/// Track provenance before noisy-OR boosts can reorder neural siblings.
#[derive(Default)]
pub struct FusionSources {
    confident_root: bool,
    primary: u32,
    history: u32,
    long_copy: u32,
}

impl FusionSources {
    pub fn neural(c: &CandidateTree) -> Self {
        let mut best = [0; TREE_DP_MAX_CAND];
        for i in 1..c.len {
            let b = &mut best[c.parents[i] as usize];
            if *b == 0 || c.raw_survivals[i] > c.raw_survivals[*b] {
                *b = i;
            }
        }
        Self {
            confident_root: best[0] != 0 && c.raw_survivals[best[0]] >= 0.85,
            primary: best.into_iter().fold(0, |m, i| m | (1 << i)),
            history: 0,
            long_copy: 0,
        }
    }

    pub fn workspace(&mut self, c: &mut CandidateTree, hints: &[(usize, &[u32])]) {
        // A lone identifier piece or short signature is weak evidence. Reserve
        // the candidate budget for neural continuations on confident roots.
        for hint in hints {
            if hint.0 < 4 && self.confident_root {
                continue;
            }
            super::merge_hints(
                std::slice::from_ref(hint),
                FUSION_HINT_CAP,
                c,
                |i, matched| {
                    self.history |= 1 << i;
                    if matched >= 8 {
                        self.long_copy |= 1 << i;
                    }
                },
            );
        }
    }

    pub fn episodic(&mut self, touched: u32) {
        self.history |= touched;
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AdaptiveTreeBudget {
    acceptance: f32,
    fork_hits: f32,
}

impl Default for AdaptiveTreeBudget {
    fn default() -> Self {
        Self {
            acceptance: 0.25,
            fork_hits: 0.0,
        }
    }
}

impl AdaptiveTreeBudget {
    /// Only forks reached by the committed walk are trials. A correction
    /// at such a parent counts as a miss. Ignore unvisited subtrees.
    pub fn observe(&mut self, t: &SelectedTree, path: &[usize]) {
        if path.is_empty() || t.len < 2 {
            return;
        }
        let rate = (path.len() - 1) as f32 / t.max_depth().max(1) as f32;
        self.acceptance += 0.25 * (rate - self.acceptance);
        for (k, &p) in path.iter().enumerate() {
            let mut children = (p + 1..t.len).filter(|&i| t.parents[i] == p as i32);
            let first = children.next();
            if children.next().is_some() {
                let hit = path.get(k + 1).is_some_and(|&i| Some(i) != first);
                self.fork_hits += 0.25 * (u8::from(hit) as f32 - self.fork_hits);
            }
        }
    }

    fn threshold(&self) -> f32 {
        (0.45 + 0.53 * self.acceptance.powi(2) - 0.50 * self.fork_hits).clamp(0.45, 0.98)
    }

    /// Convert overlapping proposal scores to mutually exclusive path
    /// masses. Leave missing probability for an unproposed target token.
    pub fn select(
        &self,
        c: &CandidateTree,
        budget: usize,
        sources: &FusionSources,
        cost: impl Fn(usize, usize) -> f64,
    ) -> SelectedTree {
        let mut t = SelectedTree::default();
        if budget == 0 || c.len == 0 {
            return t;
        }
        let mut sum = [0.; TREE_DP_MAX_CAND];
        let mut mass = [0.; TREE_DP_MAX_CAND];
        let mut copies = [0u8; TREE_DP_MAX_CAND];
        mass[0] = 1.;
        for i in 1..c.len {
            let p = c.parents[i] as usize;
            let s = c.raw_survivals[i];
            if p < i && s.is_finite() && s > 0. {
                sum[p] += s;
                copies[p] += u8::from(sources.long_copy & (1 << i) != 0);
            }
        }
        for i in 1..c.len {
            let p = c.parents[i] as usize;
            let s = c.raw_survivals[i];
            if p < i && s.is_finite() && s > 0. && c.raw_survivals[p] > 0. {
                let mut conditional = s / sum[p].max(c.raw_survivals[p]);
                // Long verbatim runs are correlated. Mix the edge model with
                // a copy model, splitting its mass across competing continuations.
                if copies[p] > 0 {
                    let copy = if sources.long_copy & (1 << i) != 0 {
                        1. / f32::from(copies[p])
                    } else {
                        0.
                    };
                    conditional += self.acceptance.min(0.95) * (copy - conditional);
                }
                mass[i] = mass[p] * conditional;
            }
        }
        let mut lane = [usize::MAX; TREE_DP_MAX_CAND];
        let mut count = [0; SPEC_TREE_MAX_VERIFY];
        let mut first = [0.; SPEC_TREE_MAX_VERIFY];
        lane[0] = 0;
        t.tokens[0] = c.tokens[0];
        t.len = 1;
        t.expected_ms = cost(1, 0);
        t.tps = 1000. / t.expected_ms;
        let ratio = self.threshold();
        while t.len < budget.min(SPEC_TREE_MAX_VERIFY) {
            let mut best = None;
            let mut rate = t.tps;
            let costs = [
                cost(t.len + 1, t.n_siblings),
                cost(t.len + 1, t.n_siblings + 1),
            ];
            for i in 1..c.len {
                if lane[i] != usize::MAX || mass[i] <= 0. {
                    continue;
                }
                let p = lane[c.parents[i] as usize];
                if p == usize::MAX {
                    continue;
                }
                let early = t.depth[p] < 3;
                let supported = (sources.primary | sources.history) & (1 << i) != 0;
                let wide = early && (ratio <= 0.75 || supported);
                if count[p] >= if wide { 3 } else { 2 } {
                    continue;
                }
                let floor = if early { ratio } else { ratio.max(0.8) };
                if !supported && mass[i] < first[p] * floor {
                    continue;
                }
                let ms = costs[usize::from(count[p] != 0)];
                let next = 1000. * (t.expected_tokens + f64::from(mass[i])) / ms;
                if next > rate {
                    best = Some((i, p, ms));
                    rate = next;
                }
            }
            let Some((i, p, ms)) = best else { break };
            let j = t.len;
            lane[i] = j;
            t.tokens[j] = c.tokens[i];
            t.depth[j] = t.depth[p] + 1;
            t.parents[j] = p as i32;
            t.survivals[j] = mass[i];
            t.raw_survivals[j] = mass[i];
            t.expected_tokens += f64::from(mass[i]);
            t.expected_ms = ms;
            t.tps = rate;
            if count[p] == 0 {
                first[p] = mass[i];
            } else {
                t.n_siblings += 1;
            }
            count[p] += 1;
            t.len += 1;
        }
        t
    }
}

/// Best-first traversal of the reachable frontier. Cumulative survival is
/// monotone along a path, so low-confidence stems yield to earlier siblings.
/// A sibling shares a prefix with an existing child. Give it a lower
/// threshold than an additional sequential step, especially on weak stems.
pub fn select(c: &CandidateTree, budget: usize) -> SelectedTree {
    select_frontier(c, budget, false)
}

/// Admit at most two children per parent. For neural siblings the common
/// parent mass, confidence and softmax denominator cancel in s2/s1. A
/// ratio >= 0.8 means a temperature-scaled logit gap <= ln(1.25).
/// After hint merging this compares the combined proposal scores.
/// Rank by joint survival so a close sibling can displace a weaker tail.
pub fn select_binary(c: &CandidateTree, budget: usize) -> SelectedTree {
    select_frontier(c, budget, true)
}

fn select_frontier(c: &CandidateTree, budget: usize, binary: bool) -> SelectedTree {
    let mut out = SelectedTree::default();
    if c.len == 0 || budget == 0 {
        return out;
    }
    out.tokens[0] = c.tokens[0];
    out.len = 1;
    let mut lane = [usize::MAX; TREE_DP_MAX_CAND];
    lane[0] = 0;
    let mut children = [0u8; SPEC_TREE_MAX_VERIFY];
    let mut first = [0.0; SPEC_TREE_MAX_VERIFY];
    while out.len < budget.min(SPEC_TREE_MAX_VERIFY) {
        let mut best = None;
        let mut high = 0.;
        for i in 1..c.len {
            let parent = c.parents[i] as usize;
            if lane[i] != usize::MAX || parent >= i || lane[parent] == usize::MAX {
                continue;
            }
            let p = lane[parent];
            let mut s = c.raw_survivals[i];
            let floor = if binary {
                if children[p] == 2 || !s.is_finite() {
                    continue;
                }
                s = s.min(out.raw_survivals[p]);
                // Ignore very unlikely prefixes even if spare lanes remain.
                (0.8_f32 * first[p]).max(0.05)
            } else if children[p] != 0 {
                0.15
            } else {
                0.32
            };
            if (floor..=1.).contains(&s) && s > high {
                best = Some((i, lane[parent]));
                high = s;
            }
        }
        let Some((i, p)) = best else { break };
        let j = out.len;
        lane[i] = j;
        out.tokens[j] = c.tokens[i];
        out.parents[j] = p as i32;
        out.depth[j] = out.depth[p] + 1;
        out.survivals[j] = high;
        out.raw_survivals[j] = high;
        out.expected_tokens += f64::from(high);
        if children[p] == 0 {
            first[p] = high;
        } else {
            out.n_siblings += 1;
        }
        children[p] += 1;
        out.len += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dflash::SpecCostModel;

    // Portable scalar attention oracle for hosts where kernels-sys is a stub.
    // Compare the actual mask and walk with serial prefix evaluation, including
    // a non-contiguous gather and the first prediction after the bonus token.
    #[test]
    fn adaptive_scalar_parity() {
        use crate::engine::fattn::TreeSpec;
        let kv = |tok: u32, depth: usize| ((1 + depth) as f32, (tok + 1) as f32);
        let head = |rows: &[(f32, f32)]| {
            let sum: f32 = rows.iter().map(|&(k, v)| k * v).sum();
            let denom: f32 = rows.iter().map(|&(k, _)| k).sum();
            let center = (sum / denom + 3.25) % 17.;
            std::array::from_fn::<_, 17, _>(|i| -(i as f32 - center).abs())
        };
        let winner = |logits: &[f32; 17]| {
            (0..17)
                .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
                .unwrap() as u32
        };
        for width in 1..=16 {
            for arity in 1..=3 {
                for seed in 0..17 {
                    let mut c = CandidateTree::root_only(seed);
                    let mut serial = vec![kv(seed, 0)];
                    let mut parent = 0;
                    while c.len < width {
                        let tok = winner(&head(&serial));
                        let n = if serial.len() <= 3 {
                            arity.min(width - c.len)
                        } else {
                            1
                        };
                        let win = (seed as usize + serial.len()) % n;
                        let start = c.len;
                        for j in 0..n {
                            c.push(parent, (tok + ((j + n - win) % n) as u32) % 17, 0.95)
                                .unwrap();
                        }
                        parent = start + win;
                        serial.push(kv(tok, serial.len()));
                    }
                    let t = AdaptiveTreeBudget::default().select(
                        &c,
                        width,
                        &FusionSources::neural(&c),
                        |_, _| 1.,
                    );
                    assert_eq!(t.len, width);
                    let spec = TreeSpec::from_parents(&t.parents[..width]).unwrap();
                    let graph = crate::spec_tree::Tree::from_graph(
                        &t.tokens[..width]
                            .iter()
                            .map(|&x| x as i32)
                            .collect::<Vec<_>>(),
                        &t.parents[..width],
                    )
                    .unwrap();
                    let mut rows: Vec<_> = (0..width)
                        .map(|i| kv(t.tokens[i], spec.depth[i] as usize))
                        .collect();
                    let path = graph.walk(|i, _| {
                        let prefix: Vec<_> = (0..width)
                            .filter(|j| spec.mask[i] & (1 << j) != 0)
                            .map(|j| rows[j])
                            .collect();
                        let logits = head(&prefix);
                        assert_eq!(
                            logits.map(f32::to_bits),
                            head(&serial[..prefix.len()]).map(f32::to_bits)
                        );
                        winner(&logits)
                    });
                    assert_eq!(path.lanes().len(), serial.len());
                    for (j, &src) in path.lanes().iter().enumerate() {
                        rows[j] = rows[src];
                    }
                    rows.truncate(serial.len());
                    assert_eq!(rows, serial);
                    rows.push(kv(*path.output().last().unwrap(), rows.len()));
                    serial.push(kv(winner(&head(&serial)), serial.len()));
                    assert_eq!(
                        head(&rows).map(f32::to_bits),
                        head(&serial).map(f32::to_bits)
                    );
                }
            }
        }
    }

    #[test]
    fn adaptive_pricing_ignores_timing_jitter() {
        let mut cost = SpecCostModel::new();
        for width in 1..=16 {
            for siblings in 0..width {
                let fixed = cost.horizon_verify_ms(width, siblings);
                assert!(
                    (fixed - SpecCostModel::new().concave_verify_ms(width, siblings)).abs() < 1e-10
                );
                cost.observe_verify_tree(width, siblings, if width % 2 == 0 { 0.1 } else { 1000. });
                assert_eq!(fixed, cost.horizon_verify_ms(width, siblings));
            }
        }
    }

    #[test]
    fn adaptive_depth_width_and_marginal_cost() {
        let mut c = CandidateTree::root_only(0);
        for i in 1..16 {
            c.push(i - 1, i as u32, 0.5).unwrap();
        }
        c.push(0, 20, 0.30).unwrap();
        c.push(0, 21, 0.25).unwrap();
        c.push(0, 22, 0.20).unwrap();
        let sources = FusionSources::neural(&c);
        let mut ctl = AdaptiveTreeBudget::default();
        let chain = ctl.select(&c, 16, &sources, |_, _| 1.);
        assert_eq!(chain.max_depth(), 15);
        for _ in 0..10 {
            ctl.observe(&chain, &[0]);
        }
        // Restrict the stem to expose the two early alternatives.
        c.raw_survivals[2..16].fill(0.1);
        let wide = ctl.select(&c, 16, &sources, |_, _| 1.);
        assert_eq!(wide.n_siblings, 2);
        assert_eq!(&wide.tokens[..4], &[0, 1, 20, 21]);
        assert!(
            (wide.expected_tokens - (1. + (0.50 + 0.30 + 0.25 + 12. * 0.1) / 1.25)).abs() < 1e-6
        );
        ctl.observe(&wide, &[0, 2]);
        assert_eq!(ctl.fork_hits, 0.25);
        for _ in 0..16 {
            ctl.observe(&chain, &std::array::from_fn::<_, 16, _>(|i| i));
        }
        assert_eq!(ctl.select(&c, 16, &sources, |_, _| 1.).max_depth(), 15);
        let priced = ctl.select(&c, 16, &sources, |n, _| if n <= 2 { 1. } else { 2. });
        assert_eq!(priced.len, 2);
        assert_eq!(
            priced.tps,
            1000. * priced.expected_tokens / priced.expected_ms
        );
        c.raw_survivals[1] = f32::NAN;
        assert!(!ctl.select(&c, 16, &sources, |_, _| 1.).tokens.contains(&1));
    }

    #[test]
    fn adaptive_fusion_replay() {
        use crate::dflash::SuffixAutomaton;
        let old = include_bytes!("../../../server/src/proposal_spans.rs");
        let edit = String::from_utf8_lossy(old).replace("token", "target_id");
        let forks: Vec<u8> = (0..256)
            .flat_map(|i| [1, 2, if i % 3 == 0 { 3 } else { 4 }, 5, 6, 7, 8, 9])
            .collect();
        for (name, bytes) in [
            ("prose", include_bytes!("../../../../README.md").as_slice()),
            (
                "rust",
                include_bytes!("../../../server/src/workspace_sam.rs").as_slice(),
            ),
            ("edit", edit.as_bytes()),
            ("fork", forks.as_slice()),
            ("disagree", forks.as_slice()),
        ] {
            let output: Vec<u32> = bytes[..2048].iter().copied().map(u32::from).collect();
            let mut results = Vec::new();
            let cost = SpecCostModel::new();
            for policy in ["linear", "binary", "adaptive", "priced"] {
                let mut ctl = AdaptiveTreeBudget::default();
                let mut history = vec![256];
                let mut sam = SuffixAutomaton::new();
                if name == "edit" {
                    sam.extend_slice(
                        &old[..2048]
                            .iter()
                            .copied()
                            .map(u32::from)
                            .collect::<Vec<_>>(),
                    );
                }
                let mut rows = 0;
                let mut steps = 0;
                let mut pos = 0;
                let mut hint = Vec::new();
                while pos < output.len() {
                    let anchor = *history.last().unwrap();
                    let mut c = CandidateTree::root_only(anchor);
                    hint.clear();
                    let mut matched = 0;
                    let mut alt = Vec::new();
                    if matches!(name, "fork" | "disagree") {
                        let start = pos % 8;
                        for (i, &tok) in [1, 2, 3, 5, 6, 7, 8][start..].iter().enumerate() {
                            c.push(i, tok, if start + i < 2 { 0.99 } else { 0.6 })
                                .unwrap();
                        }
                        if start <= 2 {
                            if name == "fork" {
                                let mut p = 2 - start;
                                for tok in [4, 5, 6, 7, 8] {
                                    p = c.push(p, tok, 0.39).unwrap();
                                }
                            } else {
                                hint.extend_from_slice(&[1, 2, 4, 5, 6, 7, 8][start..]);
                                matched = 8;
                            }
                        }
                    } else {
                        // A short-context proxy can only see previous output.
                        let k = history.len().min(2);
                        let key = &history[history.len() - k..];
                        for (idx, w) in history.windows(k).enumerate().rev().skip(1) {
                            if w != key {
                                continue;
                            }
                            let rest = &history[idx + k..];
                            if c.len == 1 {
                                for (j, &tok) in rest.iter().take(7).enumerate() {
                                    c.push(j, tok, 0.58 * 0.9f32.powi(j as i32)).unwrap();
                                }
                            } else if rest[0] != c.tokens[1] {
                                alt.extend_from_slice(&rest[..rest.len().min(5)]);
                                break;
                            }
                        }
                        matched = sam
                            .try_draft_with_match_len(anchor, 4, 1, 15, &mut hint)
                            .unwrap_or(0);
                    }
                    if policy != "linear" {
                        let mut p = 0;
                        for (j, &tok) in alt.iter().enumerate() {
                            p = c.push(p, tok, 0.39 * 0.9f32.powi(j as i32)).unwrap();
                        }
                    } else if name == "fork" {
                        c.len = 1 + 7 - pos % 8;
                    }
                    let mut src = FusionSources::neural(&c);
                    if policy != "linear" && matched > 0 {
                        src.workspace(&mut c, &[(matched, &hint)]);
                    }
                    let budget = (output.len() - pos).min(16);
                    let t = if policy == "adaptive" {
                        ctl.select(&c, budget, &src, |_, _| 1.)
                    } else if policy == "priced" {
                        ctl.select(&c, budget, &src, |n, s| cost.horizon_verify_ms(n, s))
                    } else {
                        select_binary(&c, budget)
                    };
                    let graph = crate::spec_tree::Tree::from_graph(
                        &t.tokens[..t.len]
                            .iter()
                            .map(|&i| i as i32)
                            .collect::<Vec<_>>(),
                        &t.parents[..t.len],
                    )
                    .unwrap();
                    let path = graph.walk(|i, _| output[pos + t.depth[i] as usize]);
                    let n = path.lanes().len();
                    assert_eq!(path.output(), &output[pos..pos + n]);
                    ctl.observe(&t, path.lanes());
                    history.extend_from_slice(path.output());
                    sam.extend_slice(&history[pos..pos + n]);
                    pos += n;
                    rows += t.len;
                    steps += 1;
                }
                println!(
                    "{name} {policy} steps={steps} accepted={} rows={rows}",
                    pos - steps
                );
                results.push(steps);
            }
            if matches!(name, "fork" | "disagree") {
                assert!(results[2] < results[1]);
            }
        }
    }

    #[test]
    #[expect(clippy::needless_range_loop)]
    fn binary_margin_budget_and_tail() {
        assert!(!TreeMode::Off.enabled(true));
        assert!(!TreeMode::Auto.enabled(false));
        assert!(TreeMode::Auto.enabled(true));
        assert!(TreeMode::On.enabled(false));
        let mut c = CandidateTree::root_only(42);
        c.push(0, 1, 0.5).unwrap();
        c.push(1, 2, 0.25).unwrap();
        c.push(0, 3, 0.4).unwrap();
        c.push(0, 4, 0.4).unwrap();
        assert_eq!(select_binary(&c, 0).len, 0);
        assert_eq!(select_binary(&c, 1).len, 1);
        assert_eq!(&select_binary(&c, 3).tokens[..3], &[42, 1, 3]);
        assert_eq!(&select_binary(&c, 16).tokens[..4], &[42, 1, 3, 2]);
        assert_eq!(select_binary(&c, 16).len, 4);
        c.raw_survivals[3] = 0.399;
        c.raw_survivals[4] = f32::NAN;
        assert_eq!(select_binary(&c, 16).n_siblings, 0);

        let mut full = CandidateTree::root_only(0);
        for i in 1..32 {
            full.push((i - 1) / 2, i as u32, 0.5f32.powi((i + 1).ilog2() as i32))
                .unwrap();
        }
        for budget in 1..=32 {
            let t = select_binary(&full, budget);
            assert_eq!(t.len, budget.min(16));
            for lane in 1..t.len {
                assert_eq!(t.parents[lane] as usize, (lane - 1) / 2);
            }
        }
    }

    #[test]
    fn ambiguous_branch_replay() {
        // Same seven top-1 proposals, one ambiguous position per round.
        // The synthetic verifier prefers either child equally often.
        for binary in [false, true] {
            let mut rounds = 0;
            let mut accepted = 0;
            let mut rows = 0;
            for fork in 1..=7 {
                let mut c = CandidateTree::root_only(0);
                for i in 1..=7 {
                    c.push(i - 1, i as u32, if i < fork { 0.98 } else { 0.50 })
                        .unwrap();
                }
                if binary {
                    let mut p = fork - 1;
                    for i in fork..=7 {
                        p = c.push(p, 100 + i as u32, 0.48).unwrap();
                    }
                }
                let t = select_binary(&c, 16);
                let graph = crate::spec_tree::Tree::from_graph(
                    &t.tokens[..t.len]
                        .iter()
                        .map(|&x| x as i32)
                        .collect::<Vec<_>>(),
                    &t.parents[..t.len],
                )
                .unwrap();
                for alternate in [false, true] {
                    let path = graph.walk(|lane, _| {
                        let next = t.depth[lane] as usize + 1;
                        next as u32 + if alternate && next >= fork { 100 } else { 0 }
                    });
                    accepted += path.lanes().len() - 1;
                    rows += t.len;
                    rounds += 1;
                }
            }
            assert_eq!(accepted, if binary { 98 } else { 70 });
            eprintln!("binary={binary} rounds={rounds} rows={rows} accepted={accepted}/{} tokens/verify={:.2}", rounds*7, 1. + accepted as f64 / rounds as f64);
        }
    }

    #[test]
    fn cooldown_ignores_clock_jitter() {
        use crate::dflash::{DsparkGuard, GuardDecision};
        for elapsed in [f64::NAN, 0.01, 1000.] {
            let mut g = DsparkGuard::new();
            for _ in 0..3 {
                assert_eq!(g.decide_horizon(), GuardDecision::RunNeural);
                g.observe_neural_step_with_plain_obs(1, elapsed, 50., true);
            }
            for _ in 0..3 {
                assert_eq!(g.decide_horizon(), GuardDecision::Cooldown);
            }
            assert_eq!(g.decide_horizon(), GuardDecision::RunNeural);
        }
    }

    #[test]
    fn deep_or_wide_in_one_tile() {
        let mut c = CandidateTree::root_only(3);
        for i in 0..7 {
            c.push(i, i as u32 + 4, 0.95).unwrap();
        }
        assert!(chain(16, c.raw_survivals[7]));
        assert!(!chain(11, 1.));
        assert!(!chain(16, f32::NAN));
        assert_eq!(c.chain_linear_block2(7, &[19; 7], &[0.9; 7]), 7);
        for t in 20..25 {
            c.push(0, t, 0.16).unwrap();
        }
        let deep = select(&c, 32);
        assert_eq!((deep.len, deep.max_depth()), (16, 14));
        c.raw_survivals[2..15].fill(0.04);
        let wide = select(&c, 16);
        assert_eq!((wide.len, wide.max_depth(), wide.n_siblings), (7, 1, 5));
        for n in 1..=16 {
            let t = select(&c, n);
            assert!(t.len <= n);
            assert_eq!(t.tokens, select(&c, n).tokens);
            for (j, &parent) in t.parents.iter().enumerate().take(t.len).skip(1) {
                assert!((parent as usize) < j);
            }
        }
    }

    #[test]
    fn overlapping_copies_require_three_cycles_and_respect_budget() {
        let mut out = Vec::new();
        assert_eq!(periodic_copy(&[7; 4], 7, 16, &mut out), None);
        assert_eq!(periodic_copy(&[7; 5], 7, 32, &mut out), Some(6));
        assert_eq!(out, [7; 15]);
        let history = [99, 1, 2, 3, 1, 2, 3, 1, 2];
        assert_eq!(periodic_copy(&history, 4, 8, &mut out), None);
        assert_eq!(periodic_copy(&history, 3, 3, &mut out), None);
        assert_eq!(periodic_copy(&history, 3, 8, &mut out), Some(9));
        assert_eq!(out, [1, 2, 3, 1, 2, 3, 1, 2]);
    }

    #[test]
    fn second_block_continues_past_shared_hints() {
        let mut c = CandidateTree::root_only(0);
        for i in 0..7 {
            c.push(i, i as u32 + 1, 0.96).unwrap();
        }
        c.push(7, 8, 0.4).unwrap();
        c.push(8, 9, 0.2).unwrap();
        c.push(8, 99, 0.18).unwrap();
        let b2 = [8, 9, 10, 11, 12, 13, 14];
        let rel = [0.9; 7];
        let mut original = c;
        assert_eq!(original.chain_linear_block2(7, &b2, &rel), 0);
        assert_eq!(select(&original, 16).max_depth(), 8);
        let mut filtered = c;
        filtered.raw_survivals[8] = 0.;
        assert_eq!(filtered.chain_block2(7, &b2, &rel, true), 0);
        assert_eq!(select(&filtered, 16).max_depth(), 7);
        let start = c.len;
        assert_eq!(c.chain_block2(7, &b2, &rel, true), 5);
        assert_eq!(c.block2_start, start);
        let tree = select(&c, 16);
        assert_eq!((tree.len, tree.max_depth()), (16, 14));
        assert_eq!(&tree.tokens[8..15], &b2);
        assert_eq!((tree.parents[15], tree.tokens[15]), (8, 99));
    }

    // Causal suffix-copy proxy. Only previously available tokens enter the
    // proposal, including an older revision for the edit workload.
    fn replay(prompt: &[u32], output: &[u32], adaptive: bool) -> (usize, usize, usize) {
        let cost = SpecCostModel::new();
        let mut history = prompt.to_vec();
        let mut rounds = 0;
        let mut rows = 0;
        let mut pos = 0;
        while pos < output.len() {
            let mut c = CandidateTree::root_only(*history.last().unwrap());
            let mut continuations = Vec::new();
            for length in (3..=history.len().min(24)).rev() {
                let key = &history[history.len() - length..];
                for (start, _) in history
                    .windows(length)
                    .enumerate()
                    .rev()
                    .filter(|(_, w)| *w == key)
                    .skip(1)
                {
                    let rest = &history[start + length..];
                    if continuations
                        .iter()
                        .all(|&(_, r): &(usize, &[u32])| r[0] != rest[0])
                    {
                        continuations.push((length, rest));
                    }
                    if continuations.len() == 3 {
                        break;
                    }
                }
                if continuations.len() == 3 {
                    break;
                }
            }
            let mut extra = 0.;
            if let Some(&(len, primary)) = continuations.first() {
                let p: f32 = match len {
                    3..=4 => 0.65,
                    5..=8 => 0.85,
                    _ => 0.97,
                };
                let mut s = 1.;
                for (i, &t) in primary.iter().take(7).enumerate() {
                    s *= p;
                    c.push(i, t, s).unwrap();
                }
                for &(_, alt) in continuations.iter().skip(1) {
                    c.push(0, alt[0], (1. - p) / 2.);
                }
                if primary.len() > 7
                    && if adaptive {
                        chain(16, s)
                    } else {
                        cost.should_chain_second_block_cost(
                            true,
                            false,
                            false,
                            16,
                            s,
                            c.raw_survivals[..8].iter().map(|&v| f64::from(v)).sum(),
                            8,
                            false,
                        )
                    }
                {
                    let b2: Vec<_> = primary.iter().skip(7).take(7).copied().collect();
                    c.chain_block2(
                        7,
                        &b2,
                        &std::array::from_fn::<_, 7, _>(|i| p.powi(i as i32 + 1)),
                        adaptive,
                    );
                    extra = cost.draft_ms;
                }
            }
            let tree = if adaptive {
                select(&c, 16)
            } else {
                cost.select_optimal_subtree_2d(&c, 16, 1., extra)
            };
            let mut lane = 0;
            loop {
                let t = output[pos];
                history.push(output[pos]);
                pos += 1;
                let Some(next) =
                    (1..tree.len).find(|&j| tree.parents[j] == lane && tree.tokens[j] == t)
                else {
                    break;
                };
                if pos == output.len() {
                    break;
                }
                lane = next as i32;
            }
            rounds += 1;
            rows += tree.len;
        }
        (rounds, output.len() - rounds, rows)
    }

    // Isolate the direct-copy arm on the same stream. Misses are ordinary
    // single-token steps. The target stream becomes visible only after drafting.
    fn copy_replay(
        prompt: &[u32],
        output: &[u32],
        periodic: bool,
        repair: bool,
    ) -> (usize, usize, usize) {
        use crate::dflash::{SuffixAutomaton, SAM_MIN_AVAIL, SAM_MIN_MATCH};
        use crate::episodic::EpisodicDraftMemory;
        let (&first, history) = prompt.split_last().unwrap();
        let mut anchor = first;
        let mut sam = SuffixAutomaton::new();
        sam.extend_slice(history);
        let mut memory = EpisodicDraftMemory::new_with_enabled(repair);
        let mut draft = Vec::with_capacity(15);
        let mut steps = 0;
        let mut rows = 0;
        let mut pos = 0;
        while pos < output.len() {
            let cap = 15.min(output.len() - pos - 1);
            draft.clear();
            if !sam.try_draft(anchor, SAM_MIN_MATCH, SAM_MIN_AVAIL, cap, &mut draft) && periodic {
                periodic_copy(sam.tokens(), anchor, cap, &mut draft);
            }
            memory.filter_copy(sam.tokens(), anchor, &mut draft);
            let accepted = draft
                .iter()
                .zip(&output[pos..])
                .take_while(|(a, b)| a == b)
                .count();
            let bonus = output[pos + accepted];
            let mut lanes = [anchor; 16];
            lanes[1..1 + draft.len()].copy_from_slice(&draft);
            memory.observe_verify_linear(
                sam.tokens(),
                &lanes[..1 + draft.len()],
                accepted,
                bonus,
                sam.len(),
                None,
            );
            sam.extend_slice(&lanes[..1 + accepted]);
            anchor = bonus;
            pos += 1 + accepted;
            rows += 1 + draft.len();
            steps += 1;
        }
        assert_eq!(pos, output.len());
        (steps, pos - steps, rows)
    }

    #[test]
    fn causal_corpus_replay() {
        run_corpus(2048, |s| s.iter().copied().map(u32::from).collect());
    }

    #[test]
    #[ignore = "requires OXE_TEST_MODEL for its tokenizer"]
    fn tokenized_corpus_replay() {
        let tok =
            tokenizer::Tokenizer::from_gguf(std::env::var("OXE_TEST_MODEL").unwrap()).unwrap();
        run_corpus(2048, |s| {
            tok.encode(std::str::from_utf8(s).unwrap(), false, false)
        });
    }

    #[test]
    #[ignore = "requires OXE_TEST_MODEL for its tokenizer"]
    fn tokenized_copy_ablation() {
        let tok =
            tokenizer::Tokenizer::from_gguf(std::env::var("OXE_TEST_MODEL").unwrap()).unwrap();
        let encode = |text: &str| tok.encode(text, false, false);
        let original = include_str!("../../../server/src/proposal_spans.rs");
        let other = include_str!("../../../server/src/extent_tree.rs");
        let readme = encode(include_str!("../../../../README.md"));
        let newline = encode("\n");
        // Same edit that exposed the regression, followed by fresh inputs.
        // Construct both revisions independently before cutting token windows.
        for (name, prompt, output) in [
            (
                "edit",
                encode(original),
                encode(&original.replace("token", "target_id")),
            ),
            (
                "code2",
                newline.clone(),
                encode(include_str!("../../../server/src/generate.rs")),
            ),
            (
                "json2",
                newline.clone(),
                encode(include_str!("../../../../tests/fixtures/ornith.json")),
            ),
            ("prose2", newline, readme[2048..].to_vec()),
            (
                "edit2",
                encode(other),
                encode(&other.replace("token", "target_id")),
            ),
        ] {
            let prompt = &prompt[..prompt.len().min(2048)];
            let output = &output[..2048];
            for (periodic, repair) in [(false, false), (true, false), (false, true), (true, true)] {
                let counts = copy_replay(prompt, output, periodic, repair);
                assert_eq!(counts, copy_replay(prompt, output, periodic, repair));
                println!(
                    "{name} periodic={periodic} repair={repair} (steps, accepted, rows) {counts:?}"
                );
            }
        }
    }

    fn run_corpus(n: usize, encode: impl Fn(&[u8]) -> Vec<u32>) {
        let code = include_bytes!("../../../server/src/workspace_sam.rs");
        let old = include_bytes!("../../../server/src/proposal_spans.rs");
        let edited = String::from_utf8_lossy(old).replace("token", "target_id");
        for (name, prompt, output) in [
            ("code", &b"\n"[..], &code[..]),
            (
                "json",
                b"\n",
                include_bytes!("../../../../tests/fixtures/qwen36.json").as_slice(),
            ),
            (
                "prose",
                b"\n",
                include_bytes!("../../../../README.md").as_slice(),
            ),
            ("edit", old.as_slice(), edited.as_bytes()),
        ] {
            let output = &encode(output)[..n];
            let prompt = encode(prompt);
            let prompt = &prompt[..prompt.len().min(n)];
            let old_copy = copy_replay(prompt, output, false, false);
            let new_copy = copy_replay(prompt, output, true, true);
            assert_eq!(new_copy, copy_replay(prompt, output, true, true));
            println!("{name} direct copy (steps, accepted, rows) {old_copy:?} -> {new_copy:?}");
            let before = replay(prompt, output, false);
            let after = replay(prompt, output, true);
            assert_eq!(after, replay(prompt, output, true));
            println!("{name} (rounds, accepted, rows) {before:?} -> {after:?}");
        }
    }
}
