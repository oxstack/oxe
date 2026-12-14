//! One-sided rejection proofs over at most four packed groups per parent.
use super::*;

use kernels_sys::witness::reachable;

impl Engine<'_> {
    pub(super) fn witness_enabled(&self, run: &Run, active: usize) -> bool {
        if !self.reject_witness
            || active < 2
            || run.survivals.is_none()
            || self.is_fast_mode()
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

    pub(super) fn witness_mask(&self, run: &Run, tss: &mut [ThreadState], xin_ready: bool) -> u32 {
        let w = self.w(self.plan.output);
        let mut last = None;
        reachable(
            &run.toks[..tss.len()],
            run.tree.as_ref().map(|s| s.parents.as_slice()),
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
                out
            },
        )
    }
}
