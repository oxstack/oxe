//! One-sided rejection proofs over at most four packed groups per parent.
use super::*;

use kernels_sys::witness::reachable_relaxed;

pub(super) fn beats_draft((score, row): (f32, u32), token: u32, draft: f32) -> bool {
    score > f32::NEG_INFINITY
        && (score > draft || (score == draft && row < token) || draft.is_nan())
}

impl Engine<'_> {
    pub(super) fn witness_enabled(&self, run: &Run, active: usize) -> bool {
        // Both exact-argmax and relaxed-acceptance fast/turbo modes use sound one-sided
        // rejection proofs: tree `witness_mask` kills a child only when `(best - v) > relax_delta`,
        // and `LinearDrop` kills trailing lanes only when `(best - draft) > relax_delta`.
        let fast_ok = self.head_rows.is_empty() && !self.fast_loop1_cascade;
        if !self.reject_witness
            || active < 2
            || run.survivals.is_none()
            || (self.is_fast_mode() && !fast_ok)
            || self.argmax_scopes.load(Relaxed) == 0
            || self.trace.is_some()
            || run.mtp
            || run.lane_offset != 0
            || run.stop_after_layer.is_some()
        {
            return false;
        }
        #[cfg(feature = "hyperdrive")]
        if self.gpu.enabled {
            return false;
        }
        let w = self.w(self.plan.output);
        #[cfg(feature = "npu-prefill")]
        if self
            .npu_prefill
            .as_ref()
            .is_some_and(|p| p.cpu_f32_selected(w.ptr, true))
        {
            return false;
        }
        matches!(
            w.layout,
            crate::weights::Layout::Packed(QType::Q6K | QType::Q4K | QType::Q8_0)
        ) && w.rows.is_multiple_of(8)
            && w.rows == self.plan.desc.n_vocab
            && !self.ws.streams(w, self.n_slots)
            && run.toks[..active].iter().all(|&t| (t as usize) < w.rows)
    }

    // The packed CPU head has identical reductions for one and many lanes.
    // Publish the child's score in the existing watched-candidate slot.
    pub(super) fn linear_thresholds(&self, run: &Run, tss: &mut [ThreadState], xin_ready: bool) {
        let w = self.w(self.plan.output);
        let n = tss.len();
        for (p, ts) in tss[..n - 1].iter_mut().enumerate() {
            if !xin_ready {
                // SAFETY: same completed final-layer rows as head(), worker zero only.
                ts.xin
                    .copy_from_slice(unsafe { self.scratch.x2.at(p, 0..w.k) });
            }
            self.norm(ts, None, run.head_norm);
            let id = run.toks[p + 1] as usize;
            let base = id & !7;
            let mut out = [0.; 8];
            let act = ts.acts.get(w.qtype(), &ts.xn);
            self.mv(w, 0, base..base + 8, out.as_mut_ptr(), ts.xn.as_ptr(), act);
            self.plan.desc.cap_logits(&mut out);
            self.cand_val[p + 1].store(out[id & 7].to_bits(), Relaxed);
        }
    }

    pub(super) fn witness_mask(&self, run: &Run, tss: &mut [ThreadState], xin_ready: bool) -> u32 {
        let w = self.w(self.plan.output);
        let mut last = None;
        let relax_delta = if run.relaxed_head {
            self.relax_delta
        } else {
            0.0
        };
        reachable_relaxed(
            &run.toks[..tss.len()],
            run.tree.as_ref().map(|s| s.parents.as_slice()),
            relax_delta,
            |p, base| {
                let ts = &mut tss[p];
                if last != Some(p) {
                    if !xin_ready {
                        // SAFETY: same completed final-layer rows as head(), worker zero only.
                        ts.xin
                            .copy_from_slice(unsafe { self.scratch.x2.at(p, 0..w.k) });
                    }
                    self.norm(ts, None, run.head_norm);
                    last = Some(p);
                }
                let mut out = [0.; 8];
                let act = ts.acts.get(w.qtype(), &ts.xn);
                self.mv(w, 0, base..base + 8, out.as_mut_ptr(), ts.xn.as_ptr(), act);
                self.plan.desc.cap_logits(&mut out);
                out
            },
        )
    }
}

#[test]
fn linear_threshold_matches_ordered_top_one() {
    // Exhaust every four-row vocabulary over ties, negative scores, signed
    // zero, non-finite values and adjacent floats. Simulate two ordered strips.
    let scores = [
        f32::NAN,
        f32::NEG_INFINITY,
        -2.,
        -0.,
        0.,
        1.,
        1f32.next_up(),
        f32::INFINITY,
    ];
    for mut n in 0..scores.len().pow(4) {
        let row: [f32; 4] = std::array::from_fn(|_| {
            let v = scores[n % scores.len()];
            n /= scores.len();
            v
        });
        let seed = (f32::NEG_INFINITY, u32::MAX);
        let mut expected = seed;
        for (i, &v) in row.iter().enumerate() {
            if v > expected.0 {
                expected = (v, i as u32);
            }
        }
        for (i, &draft) in row.iter().enumerate() {
            let mut best = seed;
            let mut second = seed;
            let mut reject = false;
            for base in [0, 2] {
                head_top2(&row[base..base + 2], base, &mut best, &mut second);
                reject |= beats_draft(best, i as u32, draft);
            }
            assert_eq!(best.1, expected.1);
            assert_eq!(best.0.to_bits(), expected.0.to_bits());
            assert_eq!(reject, expected.1 != u32::MAX && expected.1 != i as u32);
        }
    }
}
