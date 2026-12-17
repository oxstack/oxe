//! Fixed-width speculative verification with residual branch reuse.
//!
//! Draft scores schedule work only. A verified target draw (including a draw
//! after rejection) can use *any* matching child, without a second acceptance
//! test. No RNG, logits copy or state snapshot is needed for unvisited nodes.

use crate::dflash::{CandidateTree, TREE_DP_MAX_CAND};

pub const LANES: usize = crate::dflash::SPEC_TREE_MAX_VERIFY;
const _: () = assert!(LANES == u16::BITS as usize);

/// Compact topological inputs to Engine::verify_tree or GraphCtx::verify_tree.
#[derive(Debug)]
pub struct Tree {
    tokens: [u32; LANES],
    parents: [i32; LANES],
    children: [u16; LANES],
    len: usize,
}

impl Tree {
    /// Maximize expected output at fixed width by taking the highest joint
    /// prefix masses, breaking ties in original topological order. Cap scores
    /// by parent mass (merged hints can be overconfident). Recompute depth.
    /// Width must already account for available context and scratch lanes.
    pub fn pack(c: &CandidateTree, width: usize, max_depth: usize) -> Option<Self> {
        Self::pack_ordered(c, width, max_depth).map(|(tree, _)| tree)
    }

    /// Return original candidate indices alongside lanes for marginal pricing.
    pub fn pack_ordered(
        c: &CandidateTree,
        width: usize,
        max_depth: usize,
    ) -> Option<(Self, [usize; LANES])> {
        if !(1..=TREE_DP_MAX_CAND).contains(&c.len) || width == 0 || c.parents[0] != -1 {
            return None;
        }
        let mut score = [0.0f32; TREE_DP_MAX_CAND];
        let mut depth = [0u8; TREE_DP_MAX_CAND];
        score[0] = 1.0;
        let mut order = [0usize; LANES];
        let mut len = 1;
        let limit = width.min(LANES);
        for i in 1..c.len {
            let p = c.parents[i] as usize;
            if p >= i || !c.raw_survivals[i].is_finite() {
                return None;
            }
            depth[i] = depth[p] + 1;
            score[i] = c.raw_survivals[i].min(score[p]);
            if depth[i] as usize > max_depth || score[i] <= 0.0 {
                continue;
            }
            let at = order[..len].partition_point(|&j| score[j] >= score[i]);
            if at < limit {
                len = (len + 1).min(limit);
                order.copy_within(at..len - 1, at + 1);
                order[at] = i;
            }
        }
        let mut tree = Self {
            tokens: [0; LANES],
            parents: [-1; LANES],
            children: [0; LANES],
            len,
        };
        let mut lane = [0usize; TREE_DP_MAX_CAND];
        for (i, &src) in order[..len].iter().enumerate() {
            lane[src] = i;
            tree.tokens[i] = c.tokens[src];
            if i > 0 {
                let p = lane[c.parents[src] as usize];
                if tree.child(p, c.tokens[src]).is_some() {
                    return None;
                }
                tree.parents[i] = p as i32;
                tree.children[p] |= 1 << i;
            }
        }
        Some((tree, order))
    }

    /// Import the topology already chosen by the Qwen4 graph cost model.
    /// Equal priorities preserve the exact graph row order, including ties.
    pub fn from_graph(tokens: &[i32], parents: &[i32]) -> Option<Self> {
        if tokens.len() != parents.len() || tokens.len() > LANES || *parents.first()? != -1 {
            return None;
        }
        let mut c = CandidateTree::root_only(u32::try_from(tokens[0]).ok()?);
        for i in 1..tokens.len() {
            c.push(parents[i] as usize, u32::try_from(tokens[i]).ok()?, 1.0)?;
        }
        Self::pack(&c, LANES, LANES - 1)
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens[..self.len]
    }

    pub fn parents(&self) -> &[i32] {
        &self.parents[..self.len]
    }

    fn child(&self, lane: usize, token: u32) -> Option<usize> {
        let mut mask = self.children[lane];
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            if self.tokens[i] == token {
                return Some(i);
            }
            mask &= mask - 1;
        }
        None
    }

    /// Call once per reached row, in causal order. The optional token is
    /// the highest-scoring child (a deterministic point proposal). Return
    /// the actual target winner/draw. A miss or leaf contributes the bonus.
    pub fn walk(&self, choose: impl FnMut(usize, Option<u32>) -> u32) -> Path {
        self.walk_active(self.len, choose)
    }

    /// Like [Self::walk] for a backend that dropped trailing lanes during
    /// verification. Pass the actual live count, never the planned width.
    pub fn walk_active(
        &self,
        active: usize,
        mut choose: impl FnMut(usize, Option<u32>) -> u32,
    ) -> Path {
        assert!((1..=self.len).contains(&active));
        let mut path = Path {
            lanes: [0; LANES],
            output: [0; LANES],
            len: 0,
        };
        let mut lane = 0;
        loop {
            let first = self.children[lane].trailing_zeros() as usize;
            let token = choose(lane, self.tokens[..active].get(first).copied());
            path.lanes[path.len] = lane;
            path.output[path.len] = token;
            path.len += 1;
            match self.child(lane, token) {
                Some(next) if next < active => lane = next,
                _ => return path,
            }
        }
    }
}

#[derive(Debug)]
pub struct Path {
    lanes: [usize; LANES],
    output: [u32; LANES],
    len: usize,
}

impl Path {
    /// Pass to Engine::commit_tree. Tap and logit rows retain these IDs.
    pub fn lanes(&self) -> &[usize] {
        &self.lanes[..self.len]
    }

    /// Accepted continuations followed by one token outside committed state.
    pub fn output(&self) -> &[u32] {
        &self.output[..self.len]
    }
}

/// Only use Sparse or Dense for a genuine draw from the supplied normalized
/// conditional law (unique IDs). Greedy drafts are always point masses.
#[derive(Clone, Copy, Debug)]
pub enum Proposal<'a> {
    None,
    Point { token: u32 },
    Sparse { token: u32, probs: &'a [(u32, f64)] },
    Dense { token: u32, probs: &'a [f64] },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decision {
    pub token: u32,
    pub accepted: bool,
}

/// Verify against unique, nonnegative target weights with finite positive sum.
/// Uniforms must be independent of the draft and in [0, 1).
pub fn leviathan_verify(
    target: impl Iterator<Item = (u32, f64)> + Clone,
    proposal: Proposal<'_>,
    mut uniform: impl FnMut() -> f64,
) -> Decision {
    match proposal {
        Proposal::None | Proposal::Point { .. } => {
            // Couple the acceptance and residual draws using the ordinary target
            // CDF. The draft interval has length p_d. Conditional on missing it,
            // every other interval has probability p_i / (1 - p_d). This keeps
            // even seeded speculative runs aligned with serial target draws.
            let total = target.clone().map(|(_, w)| w).sum();
            let token = categorical(target, total, uniform());
            Decision {
                token,
                accepted: matches!(proposal, Proposal::Point {token: d} if d == token),
            }
        }
        Proposal::Sparse { token, probs } => verify_draw(
            target,
            Some(token),
            |id| {
                probs
                    .iter()
                    .find(|&&(t, _)| t == id)
                    .map_or(0., |&(_, p)| p)
            },
            uniform,
        ),
        Proposal::Dense { token, probs } => verify_draw(
            target,
            Some(token),
            |id| probs.get(id as usize).copied().unwrap_or_default(),
            uniform,
        ),
    }
}

/// One Leviathan draw. Target entries must have unique token IDs and finite
/// nonnegative weights with positive finite sum. For a stochastic proposal,
/// supply a genuine draw and its normalized conditional PMF (zero off support).
/// The draw must be independent of the acceptance/residual uniforms. Never
/// substitute a top-1 token for a random draw from a non-degenerate PMF.
/// For deterministic top-1 use q(t) = 1[t == draft]. None samples a leaf.
/// Uniforms are in [0,1). No vocabulary scratch is allocated.
pub fn leviathan(
    target: impl Iterator<Item = (u32, f64)> + Clone,
    draft: Option<u32>,
    q: impl Fn(u32) -> f64,
    mut uniform: impl FnMut() -> f64,
) -> u32 {
    verify_draw(target, draft, q, &mut uniform).token
}

fn verify_draw(
    target: impl Iterator<Item = (u32, f64)> + Clone,
    draft: Option<u32>,
    q: impl Fn(u32) -> f64,
    mut uniform: impl FnMut() -> f64,
) -> Decision {
    let mut total = 0.0;
    let mut hit = 0.0;
    for (id, w) in target.clone() {
        total += w;
        if Some(id) == draft {
            hit = w;
        }
    }
    assert!(total > 0.0 && total.is_finite());
    if let Some(token) = draft {
        let qx = q(token);
        if qx > 0.0 && qx <= 1.0 {
            if uniform() < (hit / total / qx).min(1.0) {
                return Decision {
                    token,
                    accepted: true,
                };
            }
            // Sum positive differences directly, including for near-equal laws.
            let residual = target
                .clone()
                .map(|(id, w)| (id, (w - total * q(id)).max(0.)));
            let mass = residual.clone().map(|(_, w)| w).sum::<f64>();
            if mass.is_finite() && mass > 0. {
                return Decision {
                    token: categorical(residual, mass, uniform()),
                    accepted: false,
                };
            }
        }
    }
    Decision {
        token: categorical(target, total, uniform()),
        accepted: false,
    }
}

fn categorical(weights: impl Iterator<Item = (u32, f64)>, total: f64, uniform: f64) -> u32 {
    let mut r = uniform * total;
    let mut last = None;
    for (id, w) in weights {
        if w > 0. {
            if r < w {
                return id;
            }
            last = Some(id);
            r -= w;
        }
    }
    last.expect("empty categorical distribution")
}

#[test]
fn adaptive_mtp_strict_target_bits() {
    // A single ULP separates the winner from the repeated high-ID proposal.
    let logits = [1.0f32, f32::from_bits(1.0f32.to_bits() + 1)];
    let bits = logits.map(f32::to_bits);
    for proposed in [49152, 49153] {
        let mut candidates = CandidateTree::root_only(3);
        candidates.push(0, proposed, 0.99).unwrap();
        let tree = Tree::pack(&candidates, 2, 1).unwrap();
        let path = tree.walk(|lane, _| {
            if lane == 0 {
                49152 + u32::from(logits[1] > logits[0])
            } else {
                7
            }
        });
        assert_eq!(path.output()[0], 49153);
        assert_eq!(path.lanes().len(), if proposed == 49153 { 2 } else { 1 });
        assert_eq!(logits.map(f32::to_bits), bits);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::fattn::TreeSpec;

    #[test]
    fn rejection_reuses_sibling_and_samples_only_visited_rows() {
        let mut c = CandidateTree::root_only(9);
        c.push(0, 1, 0.6);
        c.push(0, 2, 0.4);
        c.push(2, 3, 0.3);
        let tree = Tree::pack(&c, 16, 15).unwrap();
        let mut rng = [0.9, 0.0, 0.1, 0.0].into_iter();
        let path = tree.walk(|i, x| {
            let row = match i {
                0 => [(1, 0.5), (2, 0.5)],
                2 => [(3, 1.0), (4, 0.0)],
                3 => [(4, 0.0), (5, 1.0)],
                _ => panic!("unused row"),
            };
            leviathan(
                row.into_iter(),
                x,
                |t| f64::from(Some(t) == x),
                || rng.next().unwrap(),
            )
        });
        assert_eq!(path.lanes(), [0, 2, 3]);
        assert_eq!(path.output(), [2, 3, 5]);
        assert!(rng.next().is_none());
    }

    #[test]
    fn graph_import_preserves_noncontiguous_gdn_path() {
        let t = Tree::from_graph(&[10, 11, 12, 13, 14], &[-1, 0, 0, 1, 2]).unwrap();
        let path = t.walk_active(5, |i, _| [12, 0, 14, 0, 99][i]);
        assert_eq!(path.lanes(), [0, 2, 4]);
        assert_eq!(path.output(), [12, 14, 99]);
        assert!(Tree::from_graph(&[1, -1], &[-1, 0]).is_none());
        assert!(Tree::from_graph(&[1, 1], &[-1, 1]).is_none());
        assert!(Tree::from_graph(&[1, 2, 2], &[-1, 0, 0]).is_none());
    }

    #[test]
    fn dropped_rows_are_never_sampled_or_committed() {
        let mut c = CandidateTree::root_only(0);
        c.push(0, 1, 0.6);
        c.push(1, 2, 0.4);
        let tree = Tree::pack(&c, LANES, 15).unwrap();
        let path = tree.walk_active(2, |i, draft| {
            assert_eq!(draft, (i == 0).then_some(1));
            i as u32 + 1
        });
        assert_eq!(path.lanes(), [0, 1]);
        assert_eq!(path.output(), [1, 2]);
    }

    #[test]
    fn exact_stochastic_marginal_on_uniform_grid() {
        // q = (1/2,1/4,1/4,0), p = (1/4,0,1/2,1/4).
        // Conditional accept and residual probabilities are multiples of 1/2.
        let mut counts = [0; 4];
        for x in [0, 0, 1, 2] {
            for a in [0.0, 0.5] {
                for b in [0.0, 0.5] {
                    let mut uniforms = [a, b].into_iter();
                    let t = leviathan(
                        [(0, 1.), (2, 2.), (3, 1.)].into_iter(),
                        Some(x),
                        |i| [0.5, 0.25, 0.25, 0.][i as usize],
                        || uniforms.next().unwrap(),
                    );
                    counts[t as usize] += 1;
                }
            }
        }
        assert_eq!(counts, [4, 0, 8, 4]);
    }

    #[test]
    fn identical_laws_at_the_last_uniform_bin() {
        let mut rng = [1.0 - f64::EPSILON / 2.0, 0.0].into_iter();
        let t = leviathan(
            (0..20).map(|id| (id, 0.05)),
            Some(7),
            |_| 0.05,
            || rng.next().unwrap(),
        );
        assert_eq!(t, 0); // rounded rejection with no residual falls back to p
    }

    #[test]
    fn stochastic_laws_match_target_and_expected_acceptance() {
        // Independent uniforms for proposal, acceptance and residual.
        let mut state = 47_u64;
        let mut uniform = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let p = [(0, 0.65), (1, 0.25), (2, 0.1), (3, 0.)];
        for q in [
            [0.1, 0., 0.4, 0.5],
            [0.65 - 1e-9, 0.25 + 1e-9, 0.1, 0.],
            [0., 0., 0., 1.],
            [0.05, 0.85, 0.1, 0.],
        ] {
            let sparse: Vec<_> = q
                .iter()
                .enumerate()
                .filter(|&(_, &x)| x > 0.)
                .map(|(i, &x)| (i as u32, x))
                .collect();
            let overlap: f64 = p.iter().zip(q).map(|(&(_, pi), qi)| f64::min(pi, qi)).sum();
            let mut counts = [[0_u32; 4]; 3];
            let mut accepts = [0_u32; 3];
            const N: u32 = 50_000;
            for _ in 0..N {
                let token = categorical(sparse.iter().copied(), 1., uniform());
                for (i, proposal) in [
                    Proposal::None,
                    Proposal::Sparse {
                        token,
                        probs: &sparse,
                    },
                    Proposal::Dense { token, probs: &q },
                ]
                .into_iter()
                .enumerate()
                {
                    let d = leviathan_verify(p.into_iter(), proposal, &mut uniform);
                    counts[i][d.token as usize] += 1;
                    accepts[i] += u32::from(d.accepted);
                    if d.accepted {
                        assert_eq!(d.token, token);
                    }
                }
            }
            for (i, hist) in counts.iter().enumerate() {
                let tv = hist
                    .iter()
                    .zip(p)
                    .map(|(&n, (_, pi))| (f64::from(n) / f64::from(N) - pi).abs())
                    .sum::<f64>()
                    / 2.;
                assert!(tv < 0.011, "q={q:?}, arm={i}, TV={tv}");
                assert_eq!(hist[3], 0);
                let expected = if i == 0 { 0. } else { overlap };
                assert!((f64::from(accepts[i]) / f64::from(N) - expected).abs() < 0.011);
            }
        }
    }

    #[test]
    fn invalid_draft_mass_falls_back_to_target() {
        for q in [0., -1., f64::NAN] {
            let d = leviathan_verify(
                [(0, 1.), (1, 3.)].into_iter(),
                Proposal::Dense {
                    token: 0,
                    probs: &[q, 1.],
                },
                || 0.5,
            );
            assert_eq!(
                d,
                Decision {
                    token: 1,
                    accepted: false
                }
            );
        }
    }

    #[test]
    fn topology_and_greedy_property() {
        let mut state = 7u32;
        let mut rand = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state
        };
        for _ in 0..512 {
            let mut c = CandidateTree::root_only(0);
            for i in 1..TREE_DP_MAX_CAND {
                let parent = (rand() >> 8) as usize % i;
                c.push(parent, i as u32, (1 + rand() % 8) as f32 / 8.);
            }
            let width = 1 + rand() as usize % LANES;
            let depth = rand() as usize % LANES;
            let t = Tree::pack(&c, width, depth).unwrap();
            let spec = TreeSpec::from_parents(t.parents()).unwrap();
            let mut best: Vec<_> = (0..c.len)
                .filter(|&i| c.depth[i] as usize <= depth)
                .collect();
            best.sort_by(|&a, &b| c.raw_survivals[b].total_cmp(&c.raw_survivals[a]));
            best.truncate(width);
            assert_eq!(best.len(), t.len);
            for (i, &src) in best.iter().enumerate() {
                assert_eq!(t.tokens[i], src as u32);
                assert_eq!(spec.depth[i], c.depth[src]);
                let mut mask = 0u16;
                let mut at = src;
                loop {
                    mask |= 1 << best.iter().position(|&j| j == at).unwrap();
                    if at == 0 {
                        break;
                    }
                    at = c.parents[at] as usize;
                }
                assert_eq!(spec.mask[i], mask);
                let mut chain = (0..t.len).filter(|&j| mask & (1 << j) != 0);
                let expected: Vec<_> = chain.clone().collect();
                chain.next();
                let path = t.walk(|_, _| chain.next().map_or(99, |j| t.tokens[j]));
                assert_eq!(path.lanes(), expected);
                assert_eq!(path.output().last(), Some(&99));
            }
        }
    }

    #[test]
    fn invalid_or_empty_plan() {
        let mut c = CandidateTree::root_only(0);
        assert!(Tree::pack(&c, 0, 1).is_none());
        c.push(0, 1, 1.);
        c.parents[1] = -1;
        assert!(Tree::pack(&c, 16, 1).is_none());
        c.parents[1] = 0;
        c.raw_survivals[1] = f32::NAN;
        assert!(Tree::pack(&c, 16, 1).is_none());
        c.len = usize::MAX;
        assert!(Tree::pack(&c, 16, 1).is_none());
    }
}

#[cfg(test)]
mod replay;
