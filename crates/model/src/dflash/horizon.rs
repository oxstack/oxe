//! Strict proposal scheduling. All scores are draft probabilities, never target logits.
use super::{CandidateTree, SelectedTree, SPEC_TREE_MAX_VERIFY, TREE_DP_MAX_CAND};

pub fn enabled() -> bool {
    std::env::var("OXE_SPEC_HORIZON").is_ok_and(|v| v.trim() == "1")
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
    let mut out = SelectedTree::default();
    if c.len == 0 || budget == 0 {
        return out;
    }
    out.tokens[0] = c.tokens[0];
    out.len = 1;
    let mut lane = [usize::MAX; TREE_DP_MAX_CAND];
    lane[0] = 0;
    let mut has_child = [false; SPEC_TREE_MAX_VERIFY];
    while out.len < budget.min(SPEC_TREE_MAX_VERIFY) {
        let mut best = None;
        let mut high = 0.;
        for i in 1..c.len {
            let parent = c.parents[i] as usize;
            if lane[i] != usize::MAX || parent >= i || lane[parent] == usize::MAX {
                continue;
            }
            let s = c.raw_survivals[i];
            let floor = if has_child[lane[parent]] { 0.15 } else { 0.32 };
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
        out.n_siblings += usize::from(has_child[p]);
        has_child[p] = true;
        out.len += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dflash::SpecCostModel;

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

    // Causal suffix-copy proxy. Only previously available bytes enter the
    // proposal, including an older revision for the edit workload.
    fn replay(prompt: &[u8], output: &[u8], adaptive: bool) -> (usize, usize, usize) {
        let cost = SpecCostModel::new();
        let mut history = prompt.to_vec();
        let mut rounds = 0;
        let mut rows = 0;
        let mut pos = 0;
        while pos < output.len() {
            let mut c = CandidateTree::root_only(u32::from(*history.last().unwrap()));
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
                        .all(|&(_, r): &(usize, &[u8])| r[0] != rest[0])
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
                    c.push(i, u32::from(t), s).unwrap();
                }
                for &(_, alt) in continuations.iter().skip(1) {
                    c.push(0, u32::from(alt[0]), (1. - p) / 2.);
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
                    let b2: Vec<_> = primary
                        .iter()
                        .skip(7)
                        .take(7)
                        .copied()
                        .map(u32::from)
                        .collect();
                    c.chain_linear_block2(
                        7,
                        &b2,
                        &std::array::from_fn::<_, 7, _>(|i| p.powi(i as i32 + 1)),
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
                let t = u32::from(output[pos]);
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

    #[test]
    fn causal_corpus_replay() {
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
            let output = &output[..2048];
            let prompt = &prompt[..prompt.len().min(2048)];
            let before = replay(prompt, output, false);
            let after = replay(prompt, output, true);
            assert_eq!(after, replay(prompt, output, true));
            println!("{name} (rounds, accepted, rows) {before:?} -> {after:?}");
        }
    }
}
