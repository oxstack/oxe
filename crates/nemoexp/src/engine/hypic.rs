//! Exact Nano stitch with suffix alignment. Never edit live state before the guard succeeds.
use super::*;

fn identical(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits())
}

impl NemoSession {
    /// Re-evaluate up to a saved seam in an arena-charged session. The caller
    /// supplies live checkpoints (not deserialized state from another session).
    /// Returns the number of rows evaluated on success.
    pub fn stitch_at(
        &mut self,
        prompt: &[u32],
        anchor: Option<&Snapshot>,
        seam: &Snapshot,
        end: Option<&Snapshot>,
    ) -> Option<usize> {
        let n = prompt.len();
        // A checkpoint may precede generated tokens in the live session.
        // Align from the prompt ends, never from the end of that decode tail.
        let old_n = end.map_or(self.tokens.len(), |s| s.tokens.len());
        let old_cut = seam.tokens.len();
        let body = old_n.checked_sub(old_cut)?;
        let cut = n.checked_sub(body)?;
        let start = anchor.map_or(0, |s| s.tokens.len());
        let shared = self.shared();
        if self.graph.remote.is_some()
            || shared.plan.fleet
            || start >= cut
            || cut >= n
            || !self.tokens.starts_with(&seam.tokens)
            || prompt.get(cut..) != self.tokens.get(old_cut..old_n)
            || seam.fingerprint != shared.plan.fingerprint
            || seam.kv_mode != shared.kv_mode
            || (end.is_none() && self.window.is_some())
            || end.is_some_and(|s| !self.tokens.starts_with(&s.tokens))
        {
            return None;
        }
        // DriftGuard first checks DSA history cardinality. Nano has global
        // attention without RoPE. Even one extra identical key changes the
        // softmax denominator and potentially the index selection. Reject
        // before allocating a probe so normal prefill can reuse the anchor.
        if cut != old_cut || !shared.session_fits(0) {
            return None;
        }
        #[cfg(feature = "npu-prefill")]
        if shared.drafter.is_some() {
            return None;
        }
        let mut probe = shared.new_session().ok()?;
        probe.graph.cancel = self.graph.cancel.clone();
        if let Some(point) = anchor {
            if !prompt.starts_with(&point.tokens) || !self.tokens.starts_with(&point.tokens) {
                return None;
            }
            // Copy in fixed-size blocks, including the one-row MTP lag.
            let mut block = Vec::new();
            for i in (0..start).step_by(256) {
                let j = (i + 256).min(start);
                block.clear();
                self.save_rows(i, j, &mut block).ok()?;
                probe.load_rows(i, j, &mut block.as_slice()).ok()?;
            }
            probe.tokens.extend_from_slice(&point.tokens);
            probe.restore(point).ok()?;
        }
        for chunk in prompt[start..cut].chunks(shared.batch) {
            let logits = probe.prefill(chunk).ok()?;
            if !finite_logits(&logits) {
                return None;
            }
        }
        // DriftGuard: zero L2 (also check signed zero) over the entire hidden
        // row, convolution histories and recurrent banks. For a fixed body
        // M' = M + (M_seam' - M_seam) A_body. Only a bit-identical seam
        // permits eliding the product and preserving sequential rounding.
        if !identical(&probe.last, &seam.last)
            || probe.bank.len() != seam.gdp.len()
            || !probe.bank.iter().zip(&seam.gdp).all(|(a, b)| {
                a.oldest == b.oldest && identical(&a.conv, &b.conv) && identical(&a.state, &b.state)
            })
        {
            return None;
        }
        // DSA has no rotary pairs. A future global query can still select
        // ANY edited row, even if the hidden seam and GDP have converged.
        let s = self.graph.s;
        if probe.graph.kv.len() != self.graph.kv.len() {
            return None;
        }
        for (new, old) in probe.graph.kv.iter().zip(&self.graph.kv) {
            if new.shared != 0 || new.len(s) > old.len(s) {
                return None;
            }
            for (a, index, stride) in [
                (&new.rows, false, 2 * old.words(s.att)),
                (&new.index, true, old.index_words(s.idx)),
            ] {
                let (head, tail) = old.parts(index, stride);
                let prefix = &head[..head.len().min(a.len())];
                let rest = tail.get(..a.len() - prefix.len())?;
                if !a
                    .iter()
                    .zip(prefix.iter().chain(rest))
                    .all(|(x, y)| x.to_bits() == y.to_bits())
                {
                    return None;
                }
            }
        }
        if let Some(point) = end {
            self.restore(point).ok()?;
        }
        self.tokens.copy_from_slice(prompt);
        if let Some(list) = &mut self.adaptive {
            list.reset(prompt);
        }
        Some(cut - start)
    }
}

#[test]
fn drift_guard_rejects_one_ulp_and_nonfinite_rows() {
    assert!(identical(&[1., 0.], &[1., 0.]));
    assert!(!identical(&[1.], &[1.0f32.next_up()]));
    assert!(!identical(&[0.], &[-0.]));
    assert!(!identical(&[f32::NAN], &[f32::NAN]));
    assert!(!identical(&[f32::INFINITY], &[f32::INFINITY]));
    assert!(!identical(&[1.], &[]));
}
