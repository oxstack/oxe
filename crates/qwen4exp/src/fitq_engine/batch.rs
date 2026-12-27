//! Private causal banks. The owner keeps weights, expert caches, temporary
//! projections and accelerator handles in one engine for the entire batch.
use super::*;
use std::mem::swap;

enum Bank {
    Gdn(Vec<f32>, Vec<f32>),
    Qsa(Box<qsa::Bank>),
}

impl Bank {
    fn exchange(&mut self, attn: &mut Attention<'_>) {
        match (attn, self) {
            (Attention::Qsa(q), Bank::Qsa(b)) => q.exchange(b),
            (Attention::Gdn(g), Bank::Gdn(state, history)) => {
                swap(&mut g.state, state);
                swap(&mut g.conv.history, history);
            }
            _ => unreachable!("slot architecture changed"),
        }
    }
}

pub struct Slot {
    owner: std::sync::Arc<()>,
    banks: Vec<Bank>,
    history: Vec<f32>,
    prev: [u32; 2],
    pos: usize,
    broken: bool,
    identity: Option<PrefillIdentity>,
    last: Vec<f32>,
    copy: Option<context_copy::ContextCopy>,
    checkpoint: Option<(usize, [u32; 2])>,
    rollback: Vec<(Vec<f32>, Vec<f32>)>,
    saved_history: Vec<f32>,
    saved_last: Vec<f32>,
    pending: Vec<[f32; 128]>,
}

pub struct Chain {
    pub slot: Option<Box<Slot>>,
    pub ids: Vec<u32>,
    pub neural: usize,
    pub rows: Vec<Vec<f32>>,
}

impl FitqQwen4Engine<'_> {
    pub fn new_slot(&self) -> Box<Slot> {
        let banks = self
            .layers
            .iter()
            .chain(self.mtp.iter().map(|m| &m.layer))
            .map(|l| match &l.attention {
                Attention::Qsa(_) => Bank::Qsa(Default::default()),
                Attention::Gdn(g) => {
                    Bank::Gdn(vec![0.; g.state.len()], vec![0.; g.conv.history.len()])
                }
            })
            .collect();
        Box::new(Slot {
            owner: self.owner.clone(),
            banks,
            history: vec![0.; self.ple.conv.history.len()],
            prev: [self.ple.eos; 2],
            pos: 0,
            broken: false,
            identity: None,
            last: vec![],
            copy: self.copy.as_ref().map(|_| Default::default()),
            checkpoint: None,
            rollback: vec![],
            saved_history: vec![],
            saved_last: vec![],
            pending: vec![],
        })
    }

    fn exchange(&mut self, slot: &mut Slot) {
        for (l, bank) in self
            .layers
            .iter_mut()
            .chain(self.mtp.iter_mut().map(|m| &mut m.layer))
            .zip(&mut slot.banks)
        {
            bank.exchange(&mut l.attention);
        }
        swap(&mut self.ple.prev, &mut slot.prev);
        swap(&mut self.ple.conv.history, &mut slot.history);
        swap(&mut self.last, &mut slot.last);
        swap(&mut self.pos, &mut slot.pos);
        swap(&mut self.broken, &mut slot.broken);
        swap(&mut self.identity, &mut slot.identity);
        swap(&mut self.copy, &mut slot.copy);
        swap(&mut self.checkpoint, &mut slot.checkpoint);
        swap(&mut self.rollback, &mut slot.rollback);
        swap(&mut self.saved_history, &mut slot.saved_history);
        swap(&mut self.saved_last, &mut slot.saved_last);
        swap(&mut self.pending, &mut slot.pending);
    }

    fn with_bank<T>(
        &mut self,
        mut slot: Option<&mut Slot>,
        f: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        if let Some(s) = slot.as_deref_mut() {
            if !std::sync::Arc::ptr_eq(&s.owner, &self.owner) {
                return Err(invalid());
            }
            self.exchange(s);
        }
        let out = f(self);
        if let Some(s) = slot {
            self.exchange(s);
        }
        out
    }

    pub fn prefill_slot(
        &mut self,
        slot: &mut Slot,
        exec: &mut Executor<'_, '_>,
        ids: &[u32],
    ) -> Result<Vec<f32>> {
        self.with_bank(Some(slot), |e| e.prefill(exec, ids))
    }

    /// One shared FFN, router and expert sweep per layer. PLE, causal
    /// attention and MTP catch-up never span two independent histories.
    pub fn verify_chats(
        &mut self,
        exec: &mut Executor<'_, '_>,
        chains: &mut [Chain],
    ) -> Result<()> {
        if !(1..=4).contains(&chains.len())
            || chains.iter().any(|c| {
                c.slot
                    .as_ref()
                    .is_some_and(|s| !std::sync::Arc::ptr_eq(&s.owner, &self.owner))
            })
            || chains.iter().filter(|c| c.slot.is_none()).count() > 1
            || chains.iter().any(|c| {
                !(1..=17).contains(&c.ids.len())
                    || c.neural > 8
                    || (c.neural > 0 && c.ids.len() != 1)
            })
            || chains.iter().map(|c| c.ids.len() + c.neural).sum::<usize>() > 64
        {
            return Err(invalid());
        }
        #[cfg(feature = "npu-prefill")]
        if matches!(exec, Executor::HybridQFloat(..)) {
            return Err(invalid());
        }
        // Check every bank before drafting or arming any rollback journal.
        let backend = Some(self.backend(exec));
        for c in chains.iter() {
            let (broken, last, identity, pos) = match c.slot.as_deref() {
                Some(s) => (s.broken, &s.last, s.identity, s.pos),
                None => (self.broken, &self.last, self.identity, self.pos),
            };
            if broken
                || last.is_empty()
                || identity != backend
                || c.ids.len() + c.neural > self.capacity.saturating_sub(pos)
                || c.ids.iter().any(|&id| id as usize >= self.s.vocab)
            {
                return Err(invalid());
            }
        }
        let width = 4 * self.s.d;
        let mut x = Vec::new();
        for c in chains.iter_mut() {
            self.with_bank(c.slot.as_deref_mut(), |e| {
                if c.neural > 0 && e.mtp.is_some() {
                    c.ids = e.draft_ids(exec, c.ids[0], c.neural)?;
                    e.broken = false;
                }
                e.broken = true;
                if c.ids.len() > 1 {
                    e.mark_spec();
                } else {
                    e.checkpoint = None;
                }
                for &id in &c.ids {
                    let start = x.len();
                    x.resize(start + width, 0.);
                    e.embed
                        .expand(id as usize * e.s.d, &mut x[start..start + e.s.d]);
                    for i in 1..4 {
                        x.copy_within(start..start + e.s.d, start + i * e.s.d);
                    }
                }
                Ok(())
            })?;
        }
        // Preserve the single-token target arithmetic even above the
        // fused prompt threshold. Keep the original executor for teacher KV.
        #[cfg(feature = "npu-prefill")]
        let mut cpu;
        #[cfg(feature = "npu-prefill")]
        let trunk = match &mut *exec {
            Executor::Hybrid(team, _) => {
                cpu = Executor::CpuTeam(team);
                &mut cpu
            }
            _ => &mut *exec,
        };
        #[cfg(not(feature = "npu-prefill"))]
        let trunk = &mut *exec;
        for l in 0..self.layers.len() {
            let mut start = 0;
            for c in chains.iter_mut() {
                let end = start + width * c.ids.len();
                // Only the current layer needs to switch attention state.
                let layer = &mut self.layers[l];
                let (peer, journal) = match c.slot.as_deref_mut() {
                    Some(slot) => (Some(&mut slot.banks[l]), &mut slot.rollback),
                    None => (None, &mut self.rollback),
                };
                let rollback = (c.ids.len() > 1).then(|| &mut journal[l]);
                if let Some(bank) = peer {
                    bank.exchange(&mut layer.attention);
                    let result = layer.mix_attention(trunk, &mut x[start..end], rollback);
                    bank.exchange(&mut layer.attention);
                    result?;
                } else {
                    layer.mix_attention(trunk, &mut x[start..end], rollback)?;
                }
                start = end;
            }
            self.layers[l].feed_forward(trunk, &mut x, &mut self.experts, l, None)?;
            if l == 0 {
                let mut start = 0;
                for c in chains.iter_mut() {
                    let end = start + width * c.ids.len();
                    self.with_bank(c.slot.as_deref_mut(), |e| {
                        let indices = e.ple.indices(&c.ids);
                        e.ple.io.gather_during(
                            trunk.team().map(|team| team.pool),
                            &indices,
                            e.ple.scale,
                            &mut e.ple.scratch[0],
                            || Ok(()),
                        )?;
                        e.ple.run(trunk, &mut x[start..end])
                    })?;
                    start = end;
                }
            }
        }
        let y = self.head.mix(exec, &x)?.0;
        let logits = self.logits(exec, &y)?;
        if logits.len() != x.len() / width * self.s.vocab {
            return Err(invalid());
        }
        let mut scores = logits.chunks_exact(self.s.vocab);
        let mut start = 0;
        for c in chains {
            let end = start + width * c.ids.len();
            self.with_bank(c.slot.as_deref_mut(), |e| {
                if let Some(mtp) = &mut e.mtp {
                    mtp.prime(exec, &e.embed, &c.ids, &e.last, &x[start..end])?;
                }
                e.last.clear();
                e.last.extend_from_slice(&x[end - width..end]);
                e.pos += c.ids.len();
                c.rows.clear();
                for (i, row) in scores.by_ref().take(c.ids.len()).enumerate() {
                    if i > 0 && (c.rows.len() != i || greedy(&c.rows[i - 1])? as u32 != c.ids[i]) {
                        continue;
                    }
                    validate_forward(row, false)?;
                    c.rows.push(row.to_vec());
                }
                e.broken = false;
                if c.rows.len() < c.ids.len() {
                    e.restore_spec()?;
                    e.replay_verified(exec, &c.ids[..c.rows.len()])?;
                } else if let Some(copy) = &mut e.copy {
                    copy.history.extend_from_slice(&c.ids);
                }
                e.checkpoint = None;
                Ok(())
            })?;
            start = end;
        }
        self.recycle_logits(logits);
        Ok(())
    }
}
