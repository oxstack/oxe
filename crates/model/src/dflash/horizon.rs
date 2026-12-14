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
