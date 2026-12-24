//! The backend owns one target team. Interleave exact calls across private
//! slots and emit each final row immediately, in completion order.
use super::*;
use oxe_core::prefill_batch::PrefillBatchPlanner;

pub(super) struct Lane {
    pub req: PendingReq,
    pub slot: OxeBatchSlot,
    pub logits: Arc<[f32]>,
}
pub(super) struct Resume<'a> {
    pub slot: OxeBatchSlot,
    pub logits: &'a [f32],
    pub matched: usize,
    pub start: Instant,
}

// The next split is all we need, even at million-token contexts.
fn next_end(splits: &[usize], pos: usize, step: usize) -> usize {
    let next = splits.partition_point(|&s| s <= pos);
    splits[next].min(pos.saturating_add(step))
}

pub(super) fn run<E: Engine>(
    st: &State<E>,
    w: &mut Worker<E>,
    lanes: Vec<Lane>,
    active: &mut Vec<ActiveSlot>,
    pool: &mut Vec<OxeBatchSlot>,
    reserved: usize,
) {
    let step = w
        .ubatch
        .max(1)
        .saturating_mul(crate::generate::CANCEL_UBATCHES.max(1));
    let mut planner = PrefillBatchPlanner::new(8192.max(step));
    let start = Instant::now();
    let mut plans = Vec::new();
    let mut pending = Vec::new();
    let mut complete = Vec::new();
    for (id, lane) in lanes.into_iter().enumerate() {
        let mut splits = cold_splits(w.msg_split, w.strict_t1_tail, &lane.req);
        let n = lane.req.prompt.len();
        let matched = lane.slot.pos();
        splits.push(n);
        plans.push(splits);
        if matched == n {
            complete.push(id);
        }
        assert!(planner.admit(id, matched, n));
        pending.push(Some((lane, matched)));
    }
    let oxe = downcast_oxe_mut(&mut w.engine);
    oxe.set_fast_mode(FastMode::Strict);
    loop {
        let chunks = planner.strict_batch(|id, pos| next_end(&plans[id], pos, step));
        if chunks.is_empty() && complete.is_empty() {
            break;
        }
        for c in chunks {
            let i = c.slot_id;
            let end = c.base_pos + c.chunk_len;
            let Some((lane, matched)) = &mut pending[i] else {
                continue;
            };
            if c.is_final_chunk {
                complete.push(i);
                continue;
            }
            let result = if lane.req.gp.cancelled() {
                Err(GenError::Cancelled)
            } else {
                downcast_oxe_mut(&mut w.engine)
                    .packed_quiet(
                        &mut lane.slot,
                        c.base_pos,
                        &lane.req.prompt[c.base_pos..end],
                        *matched == 0,
                    )
                    .map_err(GenError::Engine)
            };
            if let Err(e) = result {
                planner.cancel(i);
                let (lane, _) = pending[i].take().unwrap();
                recycle(pool, lane.slot);
                let _ = lane.req.done_tx.send(Err(e));
            }
        }
        for i in complete.drain(..) {
            let (lane, matched) = pending[i].take().unwrap();
            let resume = Resume {
                slot: lane.slot,
                logits: &lane.logits,
                matched,
                start,
            };
            if let Some(s) = admit_extra_slot(st, w, lane.req, pool, false, reserved, Some(resume))
            {
                active.push(s);
            }
        }
    }
}

/// Scratch indices are local to one synchronous sweep. The linear backend
/// evaluates the spine. Alternative history continuations stay proposal-only.
pub(super) struct Forest {
    dag: oxe_core::verify_forest::VerifyForest,
    roots: Vec<usize>,
    alternatives: Vec<(usize, Token)>,
}
impl Forest {
    pub(super) fn build(slots: &[ActiveSlot], tokens: &[Token], ends: &[usize]) -> Option<Self> {
        use oxe_core::verify_forest::*;
        let generations: Vec<_> = slots.iter().map(|s| s.all_tokens.len() as u64).collect();
        let mut dag = VerifyForest::new(&generations)?;
        let mut roots = Vec::with_capacity(slots.len());
        let mut alternatives = Vec::new();
        for (slot_id, slot) in slots.iter().enumerate() {
            let chain = &tokens[ends[slot_id]..ends[slot_id + 1]];
            let mut parent_row = None;
            roots.push(dag.rows().len());
            for (depth, &token_id) in chain.iter().enumerate() {
                parent_row = Some(dag.push(VerifyRow {
                    slot_id,
                    slot_generation: generations[slot_id],
                    parent_row,
                    token_id,
                    depth,
                    proposal_prob: 1.,
                    source: DraftSource::Sam,
                    state_destination: depth,
                })?);
            }
            // One bounded, independent bigram alternative per proposed edge.
            for depth in 1..chain.len() {
                if let Some(w) = slot
                    .all_tokens
                    .windows(3)
                    .rev()
                    .take(128)
                    .find(|w| w[0] == chain[depth - 1] && w[1] != chain[depth])
                {
                    let row = dag.push(VerifyRow {
                        slot_id,
                        slot_generation: generations[slot_id],
                        parent_row: Some(roots[slot_id] + depth - 1),
                        token_id: w[1],
                        depth,
                        proposal_prob: 1.,
                        source: DraftSource::Series,
                        state_destination: chain.len() + depth,
                    })?;
                    alternatives.push((row, w[2]));
                }
            }
        }
        Some(Self {
            dag,
            roots,
            alternatives,
        })
    }

    pub(super) fn walk(
        &mut self,
        slot: usize,
        generation: u64,
        winners: &[Token],
    ) -> Option<(usize, Option<Token>)> {
        let root = *self.roots.get(slot)?;
        for (j, &winner) in winners.iter().enumerate().take(winners.len() - 1) {
            let child = root + j + 1;
            let row = self.dag.resolve(child, slot, generation)?;
            if row.parent_row != Some(child - 1) {
                return None;
            }
            if row.token_id != winner {
                let hint = self
                    .dag
                    .residual_sibling(child, slot, generation, winner)
                    .and_then(|hit| self.alternatives.iter().find(|p| p.0 == hit).map(|p| p.1));
                return Some((j + 1, hint));
            }
        }
        Some((winners.len(), None))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packed_strict_suffix_grid() {
        let mut planner = PrefillBatchPlanner::new(256);
        let mut grids = Vec::new();
        let mut expected = Vec::new();
        for id in 0..32 {
            let n = 1000 + id;
            let splits = [128, 239, 513];
            let matched = if id % 2 == 0 { 128 } else { 0 };
            planner.admit(id, matched, n);
            grids.push([128, 239, 513, n]);
            expected.push(
                prefill_plan(0, &splits, n, 128)
                    .filter(|c| c.0 > matched)
                    .collect::<VecDeque<_>>(),
            );
        }
        loop {
            let batch = planner.strict_batch(|id, pos| next_end(&grids[id], pos, 128));
            if batch.is_empty() {
                break;
            }
            assert!(batch.iter().map(|c| c.chunk_len).sum::<usize>() <= 256);
            for c in batch {
                assert_eq!(
                    expected[c.slot_id].pop_front(),
                    Some((c.base_pos + c.chunk_len, c.is_final_chunk))
                );
            }
        }
        assert!(expected.iter().all(VecDeque::is_empty));
    }
}
