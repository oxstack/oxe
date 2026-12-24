//! Request-local calibration. No history tokens survive a round here.
use super::{Qwen4SpecCost, PL_MAX_DEPTH};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Agreement {
    Reject,
    Normal,
    Tiny,
}

pub(super) fn agreement(matched: usize, first: u32, head: Option<(u32, f32)>) -> Agreement {
    match head {
        Some((id, _)) if matched < 8 && first != id => Agreement::Reject,
        Some((_, p)) if (3..=5).contains(&matched) && p >= 0.50 => Agreement::Tiny,
        _ => Agreement::Normal,
    }
}

#[derive(Default)]
pub(super) struct Race {
    evidence: [(u32, u32); 2],
    last: Option<usize>,
    streak: usize,
}

pub(super) struct Copy {
    pub matched: usize,
    pub tokens: Vec<u32>,
    pub confidence: f32,
    pub tiny: bool,
}

impl Race {
    pub fn candidate(&self, source: usize, matched: usize, tokens: Vec<u32>) -> Copy {
        self.proposal(source, matched, tokens, false)
    }

    pub fn workspace(&self, matched: usize, tokens: Vec<u32>, wide_greedy: bool) -> Copy {
        self.proposal(1, matched, tokens, wide_greedy)
    }

    fn proposal(
        &self,
        source: usize,
        matched: usize,
        mut tokens: Vec<u32>,
        wide_greedy: bool,
    ) -> Copy {
        let (h, m) = self.evidence[source];
        let boost = matched.saturating_sub(8) as f32;
        let confidence =
            ((h as f32 + 1. + boost) / ((h + m) as f32 + 5. + boost)).clamp(0.01, 0.97);
        if source == 1 {
            let stage = if self.last == Some(source) {
                self.streak
            } else {
                0
            };
            let limit = if matched < 8 {
                7
            } else if matched < 32 {
                15
            } else {
                24
            };
            // A full greedy match can skip the ramp until the first miss.
            // The target still verifies every row.
            let full_match =
                wide_greedy && matched == crate::workspace_sam::SAM_QUERY_WINDOW && m == 0;
            let confirmed = if full_match {
                24
            } else {
                [4, 8, 16, 24][stage]
            };
            tokens.truncate(limit.min(confirmed));
        }
        Copy {
            matched,
            tokens,
            confidence,
            tiny: false,
        }
    }

    // Apply before either price comparison. A rejected copy must also stay
    // out of shadow feedback when the neural path wins.
    pub fn gate(copies: &mut [Option<Copy>; 2], head: Option<(u32, f32)>) {
        for (source, slot) in copies.iter_mut().enumerate() {
            let Some(copy) = slot else { continue };
            let Some(&first) = copy.tokens.first() else {
                continue;
            };
            match agreement(copy.matched, first, head) {
                Agreement::Reject => *slot = None,
                Agreement::Tiny => {
                    copy.tokens.truncate(PL_MAX_DEPTH);
                    copy.tiny = true;
                }
                // Keep the original local 4-gram cap without the boost.
                Agreement::Normal if source == 0 && copy.matched == 4 => copy.tokens.truncate(4),
                Agreement::Normal => {}
            }
        }
    }

    // A cold cost model sees only short MTP windows. Let confident
    // greedy copies exercise wider windows, subject to the source's
    // existing streak, match length and context limits.
    pub fn confident_copy(copies: &[Option<Copy>; 2]) -> Option<(usize, usize)> {
        copies
            .iter()
            .enumerate()
            .filter_map(|(source, copy)| {
                let copy = copy.as_ref()?;
                (copy.confidence >= 0.9 && copy.tokens.len() >= 4).then_some((source, copy))
            })
            .max_by(|a, b| {
                a.1.confidence
                    .total_cmp(&b.1.confidence)
                    .then_with(|| a.1.tokens.len().cmp(&b.1.tokens.len()))
            })
            .map(|(source, copy)| (source, copy.tokens.len()))
    }

    pub fn select(
        copies: &[Option<Copy>; 2],
        cost: &Qwen4SpecCost,
        mtp: Option<(usize, f32)>,
    ) -> Option<(usize, usize)> {
        let mut best = mtp.map_or(0., |(_, rate)| rate);
        let mut choice = None;
        for (source, copy) in copies.iter().enumerate() {
            let Some(copy) = copy else { continue };
            let mut expected = 1.;
            let mut reach = 1.;
            for k in 1..=copy.tokens.len() {
                reach *= copy.confidence;
                expected += reach;
                if k < 2 {
                    continue;
                }
                let deferred = if mtp.is_some() {
                    expected * cost.catchup_ms()
                } else {
                    0.
                };
                let rate = expected / (cost.predict_verify_ms(1 + k) as f32 + deferred).max(0.001);
                if rate > best {
                    choice = Some((source, k));
                    best = rate;
                }
            }
        }
        choice.or_else(|| {
            copies
                .iter()
                .enumerate()
                .filter_map(|(source, c)| {
                    let c = c.as_ref()?;
                    (c.tiny && c.tokens.len() >= 2).then_some((source, c.tokens.len()))
                })
                .max_by_key(|&(_, k)| k)
        })
    }

    pub fn observe(
        &mut self,
        copies: &[Option<Copy>; 2],
        selected: Option<(usize, usize)>,
        output: &[u32],
    ) {
        // A short verified path censors the remaining suffix. Only count
        // the first disagreement, never the unobserved tail.
        for (i, c) in copies.iter().enumerate() {
            let Some(c) = c else { continue };
            if c.tiny {
                continue;
            }
            let (h, m) = &mut self.evidence[i];
            for (a, b) in c.tokens.iter().zip(output) {
                if *h + *m >= 256 {
                    *h /= 2;
                    *m /= 2;
                }
                if a != b {
                    *m += 1;
                    break;
                }
                *h += 1;
            }
        }
        if selected.is_some_and(|(i, _)| copies[i].as_ref().is_some_and(|c| c.tiny)) {
            return;
        }
        let full =
            selected.filter(|&(s, k)| output.starts_with(&copies[s].as_ref().unwrap().tokens[..k]));
        let source = full.map(|(s, _)| s);
        self.streak = if source.is_none() {
            0
        } else if source == self.last {
            (self.streak + 1).min(3)
        } else {
            1
        };
        self.last = source;
    }
}

#[test]
fn workspace_wins_shadow_and_confirmation_resets() {
    let mut race = Race::default();
    let copies = |r: &Race| {
        [
            Some(r.candidate(0, 5, vec![0; 7])),
            Some(r.candidate(1, 96, vec![1; 24])),
        ]
    };
    assert_eq!(Race::confident_copy(&copies(&race)), Some((1, 4)));
    assert_eq!(
        Race::confident_copy(&[Some(race.candidate(0, 4, vec![1; 4])), None]),
        None
    );
    let cost = Qwen4SpecCost::new();
    assert!(Race::select(&copies(&race), &cost, Some((1, 1e6))).is_none());
    race.observe(&copies(&race), None, &[1, 1, 1]);
    assert_eq!(race.evidence, [(0, 1), (3, 0)]);
    assert_eq!(
        Race::select(&copies(&race), &cost, Some((1, 0.001)))
            .unwrap()
            .0,
        1
    );
    for k in [4, 8, 16, 24] {
        let c = copies(&race);
        assert_eq!(c[1].as_ref().unwrap().tokens.len(), k);
        race.observe(&c, Some((1, k)), &[1; 24]);
    }
    race.observe(&copies(&race), Some((1, 24)), &[1, 0]);
    assert_eq!(copies(&race)[1].as_ref().unwrap().tokens.len(), 4);
    race.observe(&copies(&race), Some((1, 4)), &[1; 4]);
    race.observe(&copies(&race), Some((0, 4)), &[0; 4]);
    assert_eq!(copies(&race)[1].as_ref().unwrap().tokens.len(), 4);
}

#[test]
fn sampled_overlap_and_causal_width() {
    use super::{collision_reach, draft_law};
    use crate::sampling::{sample_distribution, Sampler, SamplingParams};
    use model::spec_tree::Proposal;
    for (row, weights) in [
        (vec![0., 1., -2.], [0.85, 0.14, 0.01]),
        (vec![0.; 41], [0.5, 0.5, 0.]),
        (vec![-100., -100., 1.], [1., 0., 0.]),
    ] {
        let params = SamplingParams {
            temperature: 0.6,
            top_k: 0,
            top_p: 1.,
            min_p: 0.,
            ..Default::default()
        };
        let q = draft_law(&[0, 1, 2], &weights, 0.6).unwrap();
        let p = sample_distribution(&row, &params);
        let overlap: f64 = q
            .iter()
            .map(|&(id, w)| w.min(p.iter().find(|x| x.0 == id).map_or(0., |x| x.1)))
            .sum();
        let mut counts = vec![0; row.len()];
        let mut hits = 0;
        let width = collision_reach(0.8, &q) >= super::MTP_CUM_PROB_FLOOR;
        for seed in 0..60000 {
            let mut rng = Sampler::new(SamplingParams {
                seed,
                ..params.clone()
            });
            let draft = super::draw_if_reachable(&mut rng, 1, 0.8, &q);
            assert_eq!(width, draft.is_some());
            let token = draft.unwrap_or_else(|| rng.sample_sparse(&q));
            let d = rng.verify(&row, Proposal::Sparse { token, probs: &q });
            counts[d.token as usize] += 1;
            hits += u32::from(d.accepted);
        }
        let tv: f64 = p
            .iter()
            .map(|&(id, w)| (counts[id as usize] as f64 / 60000. - w).abs())
            .sum::<f64>()
            / 2.;
        assert!(tv < 0.024, "{tv}");
        assert!((hits as f64 / 60000. - overlap).abs() < 0.01);
    }
}

// Enumerate every draw, acceptance and residual interval for dyadic laws.
// Here q=(1/2,1/4,1/4,0), p=(1/4,1/4,0,1/2). The last token is
// unreachable by the draft. Conditioning on a high-mass draw would bias p.
#[test]
fn exact_zero_tv_with_disjoint_tail() {
    use model::spec_tree::{leviathan_verify, Proposal};
    let q = [(0, 0.5), (1, 0.25), (2, 0.25)];
    let target = [(0, 1.), (1, 1.), (2, 0.), (3, 2.)];
    let mut hist = [0; 4];
    let mut hits = 0;
    for token in [0, 0, 1, 2] {
        for a in [0.25, 0.75] {
            let mut draws = [a, 0.5].into_iter();
            let d = leviathan_verify(
                target.into_iter(),
                Proposal::Sparse { token, probs: &q },
                || draws.next().unwrap(),
            );
            hist[d.token as usize] += 1;
            hits += usize::from(d.accepted);
        }
    }
    assert_eq!(hist, [2, 2, 0, 4]);
    assert_eq!(hits, 4);
}

#[test]
fn simultaneous_scoped_copies_and_prefix_probe() {
    use crate::workspace_sam::{WorkspaceSamKey, WorkspaceSamScope, WorkspaceSamStore};
    let mut lookup = super::PromptLookup::new();
    lookup.native_sam = Some(model::dflash::SuffixAutomaton::new());
    let scope = WorkspaceSamScope::new(
        WorkspaceSamKey::new(7, "edit"),
        std::sync::Arc::new(WorkspaceSamStore::new()),
    );
    let history: Vec<_> = (1..=100).collect();
    scope.observe_tokens(&history);
    lookup.extend(&[60, 61, 62, 63, 64, 90, 91, 92, 93]);
    lookup.extend(&history[..63]);
    let get = |scope| {
        lookup.native_copies(
            lookup.toks.len(),
            64,
            24,
            scope,
            &Default::default(),
            super::CopyWidth::Standard,
        )
    };
    let both = get(Some(&scope));
    assert_eq!(both[0].as_ref().unwrap().tokens[0], 90);
    assert_eq!(both[1].as_ref().unwrap().tokens, [65, 66, 67, 68]);
    assert!(get(None)[1].is_none());
    assert_eq!(
        Race::select(&both, &Qwen4SpecCost::new(), None).unwrap().0,
        1
    );
    // No anchor hit. Two neural tokens expose a suffix from the earlier turn.
    let mut tail = vec![500, 501, 50, 51];
    assert!(scope.query_tree_branches(&tail, 4, 2, 4).is_empty());
    tail.extend([52, 53]);
    assert_eq!(
        scope.query_tree_branches(&tail, 4, 2, 4)[0].1,
        [54, 55, 56, 57]
    );
}

#[test]
fn full_workspace_match_widens_only_until_a_miss() {
    let mut race = Race::default();
    let n = crate::workspace_sam::SAM_QUERY_WINDOW;
    let draft = |race: &Race, matched, wide| race.workspace(matched, vec![1; 26], wide);
    assert_eq!(draft(&race, n, false).tokens.len(), 4);
    assert_eq!(draft(&race, n - 1, true).tokens.len(), 4);
    let copies = [None, Some(draft(&race, n, true))];
    let selected = Race::confident_copy(&copies);
    assert_eq!(selected, Some((1, 24)));
    race.observe(&copies, selected, &[1, 0]);
    assert_eq!(draft(&race, n, true).tokens.len(), 4);
}

#[test]
fn short_gate_precedes_both_copy_selectors() {
    let race = Race {
        evidence: [(100, 0); 2],
        ..Default::default()
    };
    let cost = Qwen4SpecCost::new();
    for matched in 3..=8 {
        for head in [None, Some((9, 0.49)), Some((10, 0.99))] {
            let mut copies = [Some(race.candidate(0, matched, vec![9; 7])), None];
            Race::gate(&mut copies, head);
            let allowed = matched == 8 || head.is_none_or(|(id, _)| id == 9);
            assert_eq!(Race::confident_copy(&copies).is_some(), allowed);
            assert_eq!(
                Race::select(&copies, &cost, Some((1, 0.001))).is_some(),
                allowed
            );
            assert!(copies[0].as_ref().is_none_or(|c| !c.tiny));
        }
    }
}

#[test]
fn tiny_agreement_beats_rate_floor_without_training_long_copies() {
    let cost = Qwen4SpecCost::new();
    for matched in 3..=5 {
        let mut race = Race {
            evidence: [(10, 1), (20, 0)],
            last: Some(1),
            streak: 2,
        };
        for p in [0.499, 0.50, 1.] {
            let mut copies = [Some(race.candidate(0, matched, vec![9; 24])), None];
            Race::gate(&mut copies, Some((9, p)));
            let pick = Race::select(&copies, &cost, Some((1, 1e6)));
            assert_eq!(pick, (p >= 0.50).then_some((0, PL_MAX_DEPTH)));
            if pick.is_some() {
                race.observe(&copies, pick, &[9, 8]);
                assert_eq!(race.evidence, [(10, 1), (20, 0)]);
                assert_eq!((race.last, race.streak), (Some(1), 2));
            }
        }
    }
}

#[test]
fn short_disagreement_keeps_long_workspace_candidate() {
    let race = Race::default();
    let mut copies = [
        Some(race.candidate(0, 7, vec![4; 7])),
        Some(race.workspace(crate::workspace_sam::SAM_QUERY_WINDOW, vec![5; 25], true)),
    ];
    Race::gate(&mut copies, Some((6, 0.8)));
    assert!(copies[0].is_none());
    assert_eq!(Race::confident_copy(&copies), Some((1, 24)));
}
