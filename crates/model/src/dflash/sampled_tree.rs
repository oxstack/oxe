//! DSpark adapter for sampled decoding. Keep speculative state changes in the
//! driver so rewind, feature injection and sampler row indices agree.
use super::*;
use crate::spec_tree::{Tree, LANES};

impl DsparkDriver {
    /// One strict tree forward. On false nothing was consumed, including RNG.
    /// On true, `out` contains committed continuations and the final bonus.
    /// The callback gets (original lane, verified logits, deterministic proposal).
    /// Use the request's target distribution and a point proposal with
    /// [crate::spec_tree::leviathan], or the exact seeded target sampler.
    pub fn try_sampled_tree<P: Team + ?Sized>(
        &mut self,
        eng: &Engine,
        pool: &P,
        x: u32,
        out: &mut Vec<u32>,
        mut sample: impl FnMut(usize, &[f32], Option<u32>) -> u32,
    ) -> bool {
        let p = eng.pos();
        let width = LANES
            .min(eng.verify_lanes())
            .min(eng.n_ctx.saturating_sub(p))
            .min(self.model.kv.n_ctx.saturating_sub(p));
        let depth = self.depth.min(self.model.cfg.max_draft_tokens());
        if !self.tree_enabled
            || eng.is_fast_mode()
            || eng.plan.desc.n_recurrent() != 0
            || self.model.markov_mode != MarkovMode::Top64
            || self.model.kv_len() != p
            || width < 2
            || depth == 0
            || eng.logits().is_empty()
        {
            return false;
        }

        self.model.set_fast_vocab_cap(0);
        self.model.observe_tokens(&[x]);
        let start = Instant::now();
        // Separate the number of alternatives from the number of mask
        // positions. A wide tree near the context limit can be very shallow.
        let mut cand = CandidateTree::root_only(x);
        self.model.draft_block_impl(
            pool,
            eng,
            x,
            p,
            depth.min(width - 1),
            0.0,
            ConfMode::PerToken,
            &[],
            Some((&mut cand, width * 2, DEFAULT_DSPARK_TREE_TAU_STOP)),
            None,
        );
        if self.sam_enabled && self.sam_tree_min_match >= 2 && self.sam.len() == p {
            merge_sam_into_candidate_tree(
                &self.sam,
                x,
                self.sam_tree_min_match,
                TREE_DP_MAX_CAND,
                &mut cand,
            );
        }
        let tree = Tree::pack(&cand, width, depth)
            .unwrap_or_else(|| Tree::pack(&CandidateTree::root_only(x), 1, 0).unwrap());
        let drafted = Instant::now();
        eng.verify_tree(pool, tree.tokens(), tree.parents());
        let verified = Instant::now();
        let path = tree.walk(|lane, proposal| sample(lane, eng.logits_lane(lane), proposal));
        let lanes = path.lanes();
        let m = lanes.len();
        eng.commit_tree(lanes);

        out.clear();
        out.extend_from_slice(path.output());
        self.commit_taps.clear();
        for &lane in lanes {
            self.commit_taps.extend_from_slice(eng.tapped_lane(lane));
        }
        self.model.queue_target_features(&self.commit_taps, p, m);
        if self.sam.len() == p {
            let hist = self.sam.tokens();
            self.episodic.observe_verify_tree(
                &hist[hist.len().saturating_sub(2)..],
                tree.tokens(),
                tree.parents(),
                tree.tokens().len(),
                lanes,
                out[m - 1],
                p,
                None,
            );
            self.sam.extend(x);
            for &tok in &out[..m - 1] {
                self.sam.extend(tok);
            }
        }
        self.model.observe_tokens(out);
        self.last = Some((p, m));
        self.last_path[..m].copy_from_slice(lanes);
        self.last_path_len = m;

        let n = tree.tokens().len();
        let draft_s = (drafted - start).as_secs_f64();
        let verify_s = (verified - drafted).as_secs_f64();
        self.cost_model.observe_draft(draft_s * 1e3);
        self.cost_model.observe_verify_tree(
            n,
            SpecCostModel::count_tree_siblings(tree.parents()),
            verify_s * 1e3,
        );
        // Sampled matches are not greedy confidence calibration data.
        let stats = &mut self.stats;
        stats.steps += 1;
        stats.drafted += (n - 1) as u64;
        stats.accepted += (m - 1) as u64;
        for count in &mut stats.accepted_at[..m - 1] {
            *count += 1;
        }
        stats.tokens_out += m as u64;
        stats.draft_s += draft_s;
        stats.verify_s += verify_s;
        stats.inject_s += verified.elapsed().as_secs_f64();
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_tree_softmax_ties_subnormal_and_row_reuse() {
        let mut weights = Vec::new();
        softmax_weights(&[1., 4., 8., 8.], f32::from_bits(1), &mut weights);
        assert_eq!(weights, [0., 0., 1., 1.]);
        let allocation = weights.as_ptr();
        softmax_weights(&[3., 2.], 0.5, &mut weights);
        assert_eq!(weights.as_ptr(), allocation);
        assert_eq!(weights, [1., (-2.0f32).exp()]);
        let probs = softmax_probs(&[3., 2.], 0.5);
        assert_eq!(probs[0], (1. / (1. + f64::from(weights[1]))) as f32);
    }
}
