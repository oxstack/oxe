//! One driver owns the primary cache and every private peer until retirement.
//! A joining prompt gets one normal prefill call between decode rounds.
use super::*;
use crate::engine::Result as EngineResult;

pub(crate) trait ChatState {
    fn set_prefill_cancel(&mut self, _flag: Option<Arc<AtomicBool>>) {}
    fn cohort_credit(&self) -> usize {
        0
    }
    fn pos(&self) -> usize;
    fn logits(&self) -> &[f32];
}

pub(crate) struct Chain {
    pub tokens: Vec<u32>,
    pub neural: usize,
    pub tool: bool,
}

pub(super) fn propose(
    slot: &mut ActiveSlot,
    pos: usize,
    ctx: usize,
    limits: (usize, usize),
    scoped: bool,
) -> Chain {
    let anchor = slot.pending_tok.expect("active slot");
    let cap = limits
        .0
        .min(16)
        .min(slot.gp.spec_depth.unwrap_or(usize::MAX))
        .min(ctx.saturating_sub(pos + 1))
        .min(
            usize::try_from(slot.gp.n_predict)
                .unwrap_or(usize::MAX)
                .saturating_sub(slot.n_decoded + 1),
        );
    let mut tokens = vec![];
    if cap > 0 && slot.greedy_spec_ok() {
        if scoped {
            if let Some(block) = slot
                .tool_sam
                .as_mut()
                .and_then(|tool| tool.propose(&slot.tokens, cap.min(15)))
            {
                return Chain {
                    tokens: block.to_vec(),
                    neural: 0,
                    tool: true,
                };
            }
        }
        let sam = &mut slot.primary_draft.sam;
        // A primary may have stepped alone before a peer arrived.
        if sam.len() < slot.prompt.len() {
            sam.extend_slice(&slot.prompt);
        }
        let start = sam.len().saturating_sub(slot.prompt.len());
        let end = slot.tokens.len().saturating_sub(1);
        if start < end {
            sam.extend_slice(&slot.tokens[start..end]);
        }
        let hit = if scoped {
            sam.try_draft(anchor, 5, 4, cap.min(15), &mut tokens)
        } else {
            sam.try_draft(anchor, 6, 1, cap, &mut tokens)
        };
        if !hit && scoped && !slot.gp.ephemeral {
            if let Some(scope) = &slot.gp.sam_scope {
                let mut tail = [0; crate::workspace_sam::SAM_QUERY_WINDOW];
                let suffix = &sam.tokens()[sam.len().saturating_sub(tail.len() - 1)..];
                tail[..suffix.len()].copy_from_slice(suffix);
                tail[suffix.len()] = anchor;
                scope.try_draft_min_avail(&tail[..=suffix.len()], 6, 4, cap.min(15), &mut tokens);
            }
        }
        tokens.insert(0, anchor);
        let neural = if tokens.len() == 1 {
            limits.1.min(cap)
        } else {
            0
        };
        return Chain {
            tokens,
            neural,
            tool: false,
        };
    }
    Chain {
        tokens: vec![anchor],
        neural: 0,
        tool: false,
    }
}

type Scores = Vec<Vec<Vec<f32>>>;

pub(crate) trait BatchEngine: Engine {
    type Chat: ChatState + 'static;
    fn continuous_cpu(&self) -> bool;
    fn continuous_http(&self) -> bool {
        self.continuous_cpu()
    }
    fn chat_fits(&self, count: usize, history: usize, shared: usize) -> bool;
    fn fork_chats(&self, count: usize, _limit: usize) -> EngineResult<Vec<Self::Chat>>;
    fn new_chat(&self) -> EngineResult<Self::Chat>;
    /// A joining prompt yields after one backend pass, preserving the
    /// boundaries of the original (possibly multi-pass) prefill call.
    fn chat_pass_width(&self) -> usize {
        usize::MAX
    }
    fn chat_prefill_fits(&self, _prompt: usize, _step: usize) -> bool {
        true
    }
    fn chat_prefill(&self, chat: &mut Self::Chat, tokens: &[u32], last: bool) -> EngineResult<()>;
    fn reset_after_batch(&self) -> bool {
        false
    }
    fn neural_depth(&self) -> usize {
        0
    }
    fn row_limit(&self) -> usize {
        64
    }
    fn ragged(&self) -> bool {
        false
    }
    /// Opt in to request-local tool and workspace drafts on packed ticks.
    fn scoped_copies(&self) -> bool {
        false
    }
    /// Return one full target row per committed input. Include the first
    /// correction, excluding every speculative row after it.
    fn chat_step(
        &mut self,
        _primary: bool,
        _peers: &mut [&mut Self::Chat],
        _chains: &mut [Chain],
    ) -> EngineResult<Scores> {
        Err(EngineError("ragged verification unavailable".into()))
    }
    fn chat_decode_output<'a>(
        &mut self,
        primary: Option<u32>,
        peers: impl Iterator<Item = (&'a mut Self::Chat, u32)>,
        _winners: Option<&mut Vec<u32>>,
    ) -> EngineResult<&[f32]> {
        self.chat_decode(primary, peers)
    }
    fn chat_decode<'a>(
        &mut self,
        primary: Option<u32>,
        peers: impl Iterator<Item = (&'a mut Self::Chat, u32)>,
    ) -> EngineResult<&[f32]>;
}

fn supported(req: &PendingReq, ctx: usize) -> bool {
    eligible(&req.gp)
        && req.gp.fast_mode == FastMode::Strict
        && req.gp.session.is_none()
        && !req.prompt.is_empty()
        && req.prompt.len() < ctx
}

struct Joining<Chat> {
    req: PendingReq,
    chat: Chat,
    splits: Vec<usize>,
    call_end: usize,
    start: Instant,
    telemetry: Turn<'static>,
}

pub(super) fn emit(
    slot: &mut ActiveSlot,
    tok: &Tokenizer,
    logits: &[f32],
    pos: usize,
    ctx: usize,
    watchdog: usize,
) -> Result<bool, GenError> {
    if slot.gp.cancelled() {
        return Err(GenError::Cancelled);
    }
    let (t, probs, _, _) = slot.sample_from_logits(logits);
    slot.pending_tok = Some(t);
    slot.accept_token(tok, t, probs, pos, ctx, watchdog, false)
}

fn emit_verified(
    slot: &mut ActiveSlot,
    tok: &Tokenizer,
    chain: &Chain,
    rows: &[Vec<f32>],
    ctx: usize,
    watchdog: usize,
) -> Result<bool, GenError> {
    let pos = slot.prompt.len() + slot.tokens.len() - 1;
    let proposed = chain.tokens.len().saturating_sub(1) as u64;
    let accepted = rows.len().saturating_sub(1) as u64;
    if chain.tool {
        crate::telemetry::tool_sam(proposed, accepted);
    } else if chain.neural == 0 {
        crate::telemetry::sam(proposed, accepted);
    } else {
        crate::telemetry::mtp(proposed, accepted);
    }
    slot.draft_n += proposed;
    for (i, row) in rows.iter().enumerate() {
        if !emit(slot, tok, row, pos + i + 1, ctx, watchdog)? {
            return Ok(false);
        }
        if i + 1 < rows.len() {
            if slot.pending_tok != chain.tokens.get(i + 1).copied() {
                return Err(GenError::Engine(EngineError(
                    "inconsistent batch winner".into(),
                )));
            }
            slot.draft_n_accepted += 1;
        }
    }
    Ok(true)
}

fn finish(slot: ActiveSlot, result: Result<bool, GenError>) {
    match result {
        Ok(_) => slot.send_ok(),
        Err(e) => slot.send_error(e),
    }
}

// A cancelled primary may have verified rows beyond what was emitted.
// The cache still describes its prompt. Restore that exact cursor or reset.
fn cancel_primary<E: Engine>(w: &mut Worker<E>, slot: &ActiveSlot) {
    if slot.cache_live_synced
        && slot.gp.cache_prompt
        && !slot.gp.ephemeral
        && w.cache.tokens == slot.prompt
        && w.cache.strict_taint_pos().is_none()
        && w.engine.hot_position(&slot.prompt) == slot.prompt.len()
        && w.cache.rewind_to(&mut w.engine, slot.prompt.len()).is_ok()
    {
        return;
    }
    w.cache.reset(&mut w.engine);
}

pub(super) fn requires_serial<E: Engine>(w: &Worker<E>) -> bool {
    w.states.is_some()
        || w.store.is_some()
        || w.sessions.is_some()
        || w.ledger.is_some()
        || (model::engine::pf_group() == 0 && model::engine::pf_group_thresholds().1 != 0)
}

pub(super) fn drive<E: BatchEngine>(st: &State<E>, w: &mut Worker<E>) {
    let ctx = w.engine.n_ctx();
    let cap = st.batch.max_seqs().min(8);
    #[cfg(all(feature = "flash", target_os = "macos", target_arch = "aarch64"))]
    let cap = if st.batch.qwen4 {
        st.batch.max_seqs().min(16)
    } else {
        cap
    };
    let watchdog = w.repeat_watchdog;
    let step = w
        .ubatch
        .max(1)
        .saturating_mul(crate::generate::CANCEL_UBATCHES);
    let serial = requires_serial(w);
    let scoped = w.engine.scoped_copies();
    while let Some(mut first) = pop_active(st) {
        if first.gp.cancelled() {
            let _ = first.done_tx.send(Err(GenError::Cancelled));
            continue;
        }
        if serial
            || !supported(&first, ctx)
            || !w.engine.continuous_http()
            || !w.engine.chat_prefill_fits(first.prompt.len(), step)
        {
            first.gp.queue_ms = ms_since(first.queued);
            let result = w.generate(&st.tok, &first.prompt, &first.gp, &mut *first.on_partial);
            let _ = first.done_tx.send(result);
            continue;
        }
        let Ok(Some(mut slot)) = admit_primary_slot(st, w, first, &mut ForkGroup::default()) else {
            continue;
        };
        if slot.greedy_spec_ok()
            && (slot.gp.tool_escape_sam || slot.gp.tool_templates.is_some())
            && w.engine.spec_max_depth() > 0
            && w.engine.linear_capable()
        {
            let mut tool = crate::tool_sam::ToolSam::new(&st.tok, &slot.prompt, &slot.gp);
            // Primary admission already emitted the first target winner.
            tool.commit(&st.tok, slot.tokens[0]);
            slot.tool_sam = Some(Box::new(tool));
        }
        let mut primary = Some(slot);
        let mut solo_greedy = false;
        let pass = w.engine.chat_pass_width();
        let mut reset_primary = false;
        let mut peers: Vec<(ActiveSlot, E::Chat)> = Vec::new();
        let mut joining: Option<Joining<E::Chat>> = None;
        let mut blocked = false;
        while primary.is_some() || !peers.is_empty() || joining.is_some() {
            // A cancelled queue head must not hold a live lane behind an
            // incompatible or memory-blocked request until the batch drains.
            if st.batch.has_pending() && st.batch.reap_cancelled() {
                blocked = false;
            }
            let active = usize::from(primary.is_some()) + peers.len();
            if active > 0 && active < cap && joining.is_none() && !blocked && st.batch.has_pending()
            {
                let next = {
                    let q = st.batch.q.lock().unwrap_or_else(|e| e.into_inner());
                    q.pending
                        .front()
                        .filter(|r| supported(r, ctx))
                        .filter(|r| w.engine.chat_prefill_fits(r.prompt.len(), step))
                        .map(|r| r.gp.n_probs)
                };
                let fits = next.is_some_and(|probs| {
                    let history = primary
                        .iter()
                        .chain(peers.iter().map(|p| &p.0))
                        .fold(history_bytes(ctx, probs), |bytes, s| {
                            bytes.saturating_add(history_bytes(ctx, s.gp.n_probs))
                        });
                    let shared = peers
                        .iter()
                        .fold(0usize, |n, (_, c)| n.saturating_add(c.cohort_credit()));
                    if w.elastic_mode == "on"
                        && !w.engine.chat_fits(2 + peers.len(), history, shared)
                    {
                        w.rebalance(
                            history.saturating_add(
                                w.engine
                                    .elastic_peer_bytes()
                                    .saturating_mul(2 + peers.len()),
                            ),
                        );
                    }
                    w.engine.chat_fits(2 + peers.len(), history, shared)
                });
                if fits {
                    let mut req = pop_active(st).expect("single queue consumer");
                    req.gp.queue_ms = ms_since(req.queued);
                    let splits = http_splits(w, &req);
                    match w.engine.new_chat() {
                        Ok(mut chat) => {
                            chat.set_prefill_cancel(req.gp.cancel.clone());
                            let start = Instant::now();
                            let telemetry = Turn::start(req.prompt.len(), start, &req.gp);
                            joining = Some(Joining {
                                req,
                                chat,
                                splits,
                                call_end: 0,
                                start,
                                telemetry,
                            })
                        }
                        Err(e) => {
                            let _ = req.done_tx.send(Err(GenError::Engine(e)));
                        }
                    }
                } else {
                    blocked = true;
                }
            }

            if let Some(mut j) = joining.take() {
                let pos = j.chat.pos();
                let n = j.req.prompt.len();
                if pos == j.call_end {
                    let splits = &j.splits[j.splits.partition_point(|&end| end <= pos)..];
                    j.call_end = prefill_plan(pos, splits, n, step)
                        .next()
                        .expect("unfinished prompt")
                        .0;
                }
                let end = pos.saturating_add(pass).min(j.call_end);
                let last = end == n;
                let chunk = &j.req.prompt[pos..end];
                if j.req.gp.cancelled() {
                    drop(j.telemetry);
                    let _ = j.req.done_tx.send(Err(GenError::Cancelled));
                } else if chunk.iter().any(|&t| t as usize >= w.engine.n_vocab()) {
                    drop(j.telemetry);
                    let _ = j.req.done_tx.send(Err(GenError::Engine(EngineError(
                        "invalid batch token".into(),
                    ))));
                } else if let Err(e) = w.engine.chat_prefill(&mut j.chat, chunk, last) {
                    let error = if j.req.gp.cancelled() {
                        GenError::Cancelled
                    } else {
                        GenError::Engine(e)
                    };
                    drop(j.telemetry);
                    let _ = j.req.done_tx.send(Err(error));
                } else if last {
                    j.telemetry.note_prefill(end);
                    j.chat.set_prefill_cancel(None);
                    let timing = Timings {
                        prompt_n: n,
                        prompt_ms: ms_since(j.start),
                        queue_ms: j.req.gp.queue_ms,
                        resume_src: "cold",
                        ..Default::default()
                    };
                    let mut slot = start_slot(w, j.req, timing, true, Some(j.telemetry));
                    if scoped && slot.greedy_spec_ok() {
                        if !slot.gp.ephemeral {
                            if let Some(scope) = &slot.gp.sam_scope {
                                scope.observe_tokens(&slot.prompt);
                            }
                        }
                        if slot.gp.tool_escape_sam || slot.gp.tool_templates.is_some() {
                            slot.tool_sam = Some(Box::new(crate::tool_sam::ToolSam::new(
                                &st.tok,
                                &slot.prompt,
                                &slot.gp,
                            )));
                        }
                    }
                    #[cfg(test)]
                    if let Some(trace) = &mut w.trace_logits {
                        trace.push(j.chat.logits().to_vec());
                    }
                    match emit(&mut slot, &st.tok, j.chat.logits(), n, ctx, watchdog) {
                        Ok(true) => peers.push((slot, j.chat)),
                        result => finish(slot, result),
                    }
                } else {
                    j.telemetry.note_prefill(end);
                    joining = Some(j);
                }
            }

            if primary.as_ref().is_some_and(|s| s.gp.cancelled()) {
                blocked = false;
                let slot = primary.take().unwrap();
                w.engine.set_cancel(None);
                w.engine.set_sam_scope(None);
                if reset_primary {
                    w.cache.reset(&mut w.engine);
                } else {
                    cancel_primary(w, &slot);
                }
                finish(slot, Err(GenError::Cancelled));
            }
            for (slot, _) in peers.extract_if(.., |(s, _)| s.gp.cancelled()) {
                blocked = false;
                finish(slot, Err(GenError::Cancelled));
            }
            let _batch = crate::telemetry::batch(peers.len() + usize::from(primary.is_some()));
            // Strict greedy shortcuts belong only to the solo primary. A
            // packed tick can include sampled peers requiring complete rows.
            let solo = peers.is_empty() && (!reset_primary || primary.is_none());
            let greedy = solo
                && primary
                    .as_ref()
                    .is_some_and(|s| s.gp.sampling.temperature == 0.);
            if greedy != solo_greedy {
                w.engine.set_greedy_request(greedy, FastMode::Strict);
                solo_greedy = greedy;
            }
            let result = if solo {
                let Some(slot) = primary.as_mut() else {
                    continue;
                };
                step_single_slot_fast(&st.tok, w, slot, ctx, watchdog)
            } else {
                w.engine.set_cancel(None);
                w.engine.set_decode_mode(FastMode::Strict);
                // Packed verification skips single-stream DFlash taps. Keep
                // the remaining tail on the target and retire the stale draft.
                reset_primary |= primary.is_some() && w.engine.reset_after_batch();
                let token = primary.as_ref().and_then(|s| s.pending_tok);
                let pos = w.engine.n_past();
                st.batch.peak_active.fetch_max(
                    peers.len() + usize::from(token.is_some()),
                    Ordering::Relaxed,
                );
                let b = peers.len() + usize::from(token.is_some());
                let limit = w.engine.row_limit();
                let mut limits = st.batch.spec.budgets(limit, b);
                if w.engine.ragged() && limits.0 > 0 {
                    let greedy = primary
                        .iter()
                        .chain(peers.iter().map(|(s, _)| s))
                        .filter(|s| s.greedy_spec_ok())
                        .count();
                    limits.0 = limit.saturating_sub(b) / greedy.max(1);
                }
                limits.1 = limits.1.min(w.engine.neural_depth());
                let share = shared_rows(st.batch.shared_verify, st.batch.spec, limit, b);
                let mut chains: Vec<_> = if w.engine.ragged() && (limits.0 > 0 || share) {
                    let grants = share.then(|| {
                        let demand: Vec<_> = primary
                            .iter()
                            .map(|s| (s, pos))
                            .chain(peers.iter().map(|(s, c)| (s, c.pos())))
                            .map(|(s, p)| {
                                if s.greedy_spec_ok() && !s.gp.cancelled() {
                                    s.gp.spec_depth
                                        .unwrap_or(16)
                                        .min(16)
                                        .min(ctx.saturating_sub(p + 1))
                                        .min(
                                            usize::try_from(s.gp.n_predict)
                                                .unwrap_or(usize::MAX)
                                                .saturating_sub(s.n_decoded + 1),
                                        )
                                } else {
                                    0
                                }
                            })
                            .collect();
                        shared_verify::distribute(&demand, limit)
                    });
                    primary
                        .iter_mut()
                        .map(|s| (s, pos))
                        .chain(peers.iter_mut().map(|(s, c)| (s, c.pos())))
                        .enumerate()
                        .map(|(i, (s, p))| {
                            propose(
                                s,
                                p,
                                ctx,
                                (grants.as_ref().map_or(limits.0, |g| g[i]), limits.1),
                                scoped,
                            )
                        })
                        .collect()
                } else {
                    vec![]
                };
                if chains.iter().any(|c| c.tokens.len() > 1 || c.neural > 0) {
                    let mut chats: Vec<_> = peers.iter_mut().map(|(_, c)| c).collect();
                    let scores = match w.engine.chat_step(token.is_some(), &mut chats, &mut chains)
                    {
                        Ok(scores) => scores,
                        Err(e) => {
                            for (s, _) in peers.drain(..) {
                                finish(s, Err(GenError::Engine(EngineError(e.0.clone()))));
                            }
                            if let Some(s) = primary.take() {
                                finish(s, Err(GenError::Engine(e)));
                            }
                            w.engine.set_sam_scope(None);
                            w.cache.reset(&mut w.engine);
                            continue;
                        }
                    };
                    #[cfg(test)]
                    if let Some(trace) = &mut w.trace_logits {
                        trace.extend(scores.iter().flatten().cloned());
                    }
                    let primary_result = primary.as_mut().map_or(Ok(true), |s| {
                        emit_verified(s, &st.tok, &chains[0], &scores[0], ctx, watchdog)
                    });
                    for i in (0..peers.len()).rev() {
                        let j = i + usize::from(token.is_some());
                        match emit_verified(
                            &mut peers[i].0,
                            &st.tok,
                            &chains[j],
                            &scores[j],
                            ctx,
                            watchdog,
                        ) {
                            Ok(true) => (),
                            done => {
                                finish(peers.remove(i).0, done);
                                blocked = false;
                            }
                        }
                    }
                    primary_result
                } else {
                    let compact = b > 1
                        && primary
                            .iter()
                            .chain(peers.iter().map(|(s, _)| s))
                            .all(|s| s.gp.sampling.temperature == 0.0 && !s.needs_logits());
                    #[cfg(test)]
                    let compact = compact && w.trace_logits.is_none();
                    let mut winners = Vec::new();
                    let rows = peers.iter_mut().map(|(s, c)| (c, s.pending_tok.unwrap()));
                    let logits = match w.engine.chat_decode_output(
                        token,
                        rows,
                        compact.then_some(&mut winners),
                    ) {
                        Ok(row) => row,
                        Err(e) => {
                            for (s, _) in peers.drain(..) {
                                finish(s, Err(GenError::Engine(EngineError(e.0.clone()))));
                            }
                            if let Some(s) = primary.take() {
                                finish(s, Err(GenError::Engine(e)));
                            }
                            w.engine.set_sam_scope(None);
                            w.cache.reset(&mut w.engine);
                            continue;
                        }
                    };
                    #[cfg(test)]
                    if let Some(trace) = &mut w.trace_logits {
                        if primary.is_some() {
                            trace.push(logits.to_vec());
                        }
                        for (_, chat) in &peers {
                            trace.push(chat.logits().to_vec());
                        }
                    }
                    // A compact tick has no reusable full primary score row.
                    reset_primary |= primary.is_some() && !winners.is_empty();
                    let emit_row = |s: &mut ActiveSlot, row: &[f32], pos, index: usize| {
                        if let Some(&t) = winners.get(index) {
                            if s.gp.cancelled() {
                                return Err(GenError::Cancelled);
                            }
                            s.pending_tok = Some(t);
                            s.accept_token(&st.tok, t, None, pos, ctx, watchdog, false)
                        } else {
                            emit(s, &st.tok, row, pos, ctx, watchdog)
                        }
                    };
                    let primary_result = primary
                        .as_mut()
                        .map_or(Ok(true), |s| emit_row(s, logits, pos + 1, 0));
                    for i in (0..peers.len()).rev() {
                        let (s, c) = &mut peers[i];
                        match emit_row(s, c.logits(), c.pos(), i + usize::from(token.is_some())) {
                            Ok(true) => (),
                            done => {
                                finish(peers.remove(i).0, done);
                                blocked = false;
                            }
                        }
                    }
                    primary_result
                }
            };
            if !matches!(result, Ok(true)) {
                let done = primary.take().unwrap();
                w.engine.set_cancel(None);
                w.engine.set_sam_scope(None);
                let committed = w.engine.n_past().saturating_sub(done.prompt.len());
                if reset_primary {
                    w.cache.reset(&mut w.engine);
                } else if done.cache_live_synced && result.is_ok() && committed <= done.tokens.len()
                {
                    w.cache.appended(&done.tokens[..committed]);
                } else if matches!(result, Err(GenError::Cancelled)) {
                    cancel_primary(w, &done);
                } else {
                    w.cache.reset(&mut w.engine);
                }
                finish(done, result);
                blocked = false;
            }
        }
        if solo_greedy {
            w.engine.set_greedy_request(false, FastMode::Strict);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::StubEngine;
    use crate::service::Config;
    use sha2::{Digest, Sha256};

    pub(crate) struct Peer(StubEngine, Vec<f32>, Option<Arc<AtomicBool>>);
    impl ChatState for Peer {
        fn set_prefill_cancel(&mut self, flag: Option<Arc<AtomicBool>>) {
            self.2 = flag;
        }
        fn pos(&self) -> usize {
            self.0.n_past()
        }
        fn logits(&self) -> &[f32] {
            &self.1
        }
    }
    fn fixture() -> StubEngine {
        let mut e = StubEngine::new(256, 64, 1, vec![]);
        e.scripts_by_first = (2..10)
            .map(|id| (id, (0..32).map(|i| 8 + (id - 2) * 7 + (i % 7)).collect()))
            .collect();
        e
    }

    // Use the same scripted engine for the solo oracle and every peer. This
    // tests the HTTP driver on stub builds. Native graph arithmetic has a
    // separate full-vocabulary fixture in qwen4exp.
    impl BatchEngine for StubEngine {
        fn fork_chats(&self, _: usize, _: usize) -> EngineResult<Vec<Peer>> {
            unreachable!()
        }
        type Chat = Peer;
        fn continuous_cpu(&self) -> bool {
            true
        }
        fn chat_fits(&self, _: usize, _: usize, _: usize) -> bool {
            true
        }
        fn new_chat(&self) -> EngineResult<Peer> {
            Ok(Peer(fixture(), vec![], None))
        }
        fn chat_pass_width(&self) -> usize {
            7
        }
        fn chat_prefill(&self, c: &mut Peer, t: &[u32], _: bool) -> EngineResult<()> {
            // A 16-row call with a 7-row backend pass must yield at 7,
            // 14 and 16, then resume the original grid.
            let offset = c.pos() % 16;
            assert!(t.len() <= 7.min(16 - offset));
            c.1 = c.0.prefill(t)?.to_vec();
            Ok(())
        }
        fn chat_decode<'a>(
            &mut self,
            primary: Option<u32>,
            peers: impl Iterator<Item = (&'a mut Peer, u32)>,
        ) -> EngineResult<&[f32]> {
            let mut count = usize::from(primary.is_some());
            for (c, t) in peers {
                assert!(c.2.is_none(), "packed graph inherited a private abort");
                count += 1;
                c.1 = c.0.decode(t)?.to_vec();
            }
            self.calls.push(("multi", self.n_past(), count));
            match primary {
                Some(t) => self.decode(t),
                None => Ok(&[]),
            }
        }
    }

    impl BatchEngine for crate::tool_sam::tests::Target {
        type Chat = Peer;
        fn continuous_cpu(&self) -> bool {
            true
        }
        fn chat_fits(&self, _: usize, _: usize, _: usize) -> bool {
            true
        }
        fn fork_chats(&self, _: usize, _: usize) -> EngineResult<Vec<Peer>> {
            unreachable!()
        }
        fn new_chat(&self) -> EngineResult<Peer> {
            self.inner.new_chat()
        }
        fn chat_prefill(&self, chat: &mut Peer, t: &[u32], last: bool) -> EngineResult<()> {
            self.inner.chat_prefill(chat, t, last)
        }
        fn chat_decode<'a>(
            &mut self,
            primary: Option<u32>,
            peers: impl Iterator<Item = (&'a mut Peer, u32)>,
        ) -> EngineResult<&[f32]> {
            assert!(!self.inner.greedy);
            self.inner.chat_decode(primary, peers)
        }
    }

    #[test]
    fn strict_solo_tool_verification_survives_a_joining_peer() {
        use crate::tool_sam::tests::{schema, target};
        let tok = crate::tests_hotfix::synthetic_tokenizer();
        let script = tok.encode(
            r#"<tool_call>
{"name":"Editor","arguments":{"file_path":"foo.rs","old_string":"hi"}}"#,
            false,
            false,
        );
        let engine = target(StubEngine::new(
            512,
            tok.n_vocab(),
            tok.eos.unwrap(),
            script.clone(),
        ));
        let cfg = Config {
            model_name: "fixture".into(),
            fast_alias: None,
            model_path: String::new(),
            chat_opts: Default::default(),
            fingerprint: "fixture".into(),
            slots: false,
            idle_reprefill: false,
            engine_status: None,
        };
        let st = Arc::new(State::new(cfg, tok, Worker::new(engine, 8)).unwrap());
        st.batch.set_max_seqs(2);
        let mut gp = schema();
        gp.sampling.repetition_penalty = 1.;
        let (done_tx, primary) = std::sync::mpsc::sync_channel(1);
        let (peer_tx, peer) = std::sync::mpsc::sync_channel(1);
        let mut join = Some(PendingReq {
            lease: None,
            hashes: None,
            prompt: vec![2; 3],
            gp: GenParams {
                n_predict: 3,
                spec_depth: Some(0),
                ..gp.clone()
            },
            queued: Instant::now(),
            on_partial: Box::new(|_| true),
            done_tx: peer_tx,
        });
        let queue = st.clone();
        let before = crate::telemetry::snapshot()
            .runtime
            .unwrap()
            .cascade
            .unwrap_or_default()
            .tool_sam
            .unwrap_or_default();
        st.batch.q.lock().unwrap().pending.push_back(PendingReq {
            lease: None,
            hashes: None,
            prompt: st.tok.encode("edit", false, false),
            gp,
            queued: Instant::now(),
            on_partial: Box::new(move |p| {
                if p.n_decoded >= 32 {
                    if let Some(req) = join.take() {
                        queue.batch.q.lock().unwrap().pending.push_back(req);
                        queue.batch.pending_count.fetch_add(1, Release);
                    }
                }
                true
            }),
            done_tx,
        });
        st.batch.pending_count.store(1, Release);
        let mut w = st.lock_worker();
        drive(&st, &mut w);
        let result = primary.try_recv().unwrap().unwrap();
        assert_eq!(
            result.tokens.strip_suffix(&[st.tok.eos.unwrap()]),
            Some(script.as_slice())
        );
        assert_eq!(peer.try_recv().unwrap().unwrap().tokens, [8, 9, 10]);
        assert_eq!(st.batch.peak_active.load(Ordering::Relaxed), 2);
        assert!(!w.engine.inner.greedy);
        assert!(w.engine.accepted > 10 && w.engine.rejected > 0);
        let after = crate::telemetry::snapshot()
            .runtime
            .unwrap()
            .cascade
            .unwrap()
            .tool_sam
            .unwrap();
        assert_eq!(after.accepted - before.accepted, w.engine.accepted as u64);
        assert!(after.proposed - before.proposed > after.accepted - before.accepted);
    }

    fn hash(row: &[f32]) -> [u8; 32] {
        let mut h = Sha256::new();
        for v in row {
            h.update(v.to_le_bytes());
        }
        h.finalize().into()
    }

    #[cfg(all(feature = "flash", target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "resident Qwen4 with Metal swarm, multi batch and OXE_BATCH_MAX_SEQS=8"]
    fn metal_swarm_queue() {
        let model = std::env::var("OXE_MODEL_QWEN4").unwrap();
        let engine =
            crate::qwen4_engine::Qwen4Engine::open(std::path::Path::new(&model), 512, 8, 8)
                .unwrap();
        assert!(engine.continuous_http());
        let cfg = Config {
            model_name: "qwen4".into(),
            fast_alias: None,
            model_path: String::new(),
            chat_opts: Default::default(),
            fingerprint: "qwen4".into(),
            slots: false,
            idle_reprefill: false,
            engine_status: None,
        };
        let tok = Tokenizer::from_gguf(&model).unwrap();
        let prompts: Vec<_> = [
            "map",
            "filter",
            "reduce",
            "zip",
            "enumerate",
            "flatten",
            "take",
            "skip",
        ]
        .iter()
        .map(|op| {
            tok.encode(
                &format!("Explain the Rust iterator method {op} with an example. The method {op}"),
                true,
                true,
            )
        })
        .collect();
        let st = Arc::new(State::new(cfg, tok, Worker::new(engine, 64)).unwrap());
        assert!(st.uses_native_batch() && st.batch.max_seqs() == 8);
        let mut gp = crate::tests::greedy();
        gp.n_predict = 16;
        gp.cache_prompt = false;
        gp.ignore_eos = true;
        gp.sampling.repetition_penalty = 1.;
        gp.spec_depth = Some(0);
        let request = |st: &Arc<State<_>>, i: usize, gp| {
            run_batched(st, prompts[i].clone(), gp, Instant::now(), |_| true)
                .unwrap()
                .tokens
        };
        let solo: Vec<_> = (0..8).map(|i| request(&st, i, gp.clone())).collect();
        assert!(solo.iter().all(|row| row.len() == 16));
        for row in &solo {
            for period in 1..=4 {
                assert!(
                    !row.windows(4 * period)
                        .any(|w| w[period..] == w[..3 * period]),
                    "repetition loop"
                );
            }
        }
        assert!(solo.windows(2).all(|w| w[0] != w[1]));
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        for width in [1, 4, 8, 4] {
            st.batch.peak_active.store(0, Ordering::Relaxed);
            let guard = st.lock_worker();
            let jobs: Vec<_> = (0..width)
                .map(|i| {
                    let st = st.clone();
                    let gp = gp.clone();
                    let prompt = prompts[i].clone();
                    std::thread::spawn(move || {
                        run_batched(&st, prompt, gp, Instant::now(), |_| true)
                            .unwrap()
                            .tokens
                    })
                })
                .collect();
            let deadline = Instant::now() + Duration::from_secs(10);
            while st.batch.pending_len() != width {
                assert!(Instant::now() < deadline);
                std::thread::yield_now();
            }
            let start = Instant::now();
            drop(guard);
            let mut probes = 0;
            while jobs.iter().any(|job| !job.is_finished()) {
                assert!(start.elapsed() < Duration::from_secs(60));
                let reply = runtime.block_on(crate::service::handle(
                    st.clone(),
                    "GET",
                    "/health",
                    "",
                    &[],
                ));
                assert!(matches!(reply, crate::service::Reply::Json(200, body)
                    if body["status"]=="ok" && body["multi_stream"]==true));
                probes += 1;
                std::thread::sleep(Duration::from_millis(5));
            }
            assert!(probes > 0);
            println!("B={width} health checks={probes}");
            for (job, expected) in jobs.into_iter().zip(&solo) {
                assert_eq!(&job.join().unwrap(), expected);
            }
            let elapsed = start.elapsed();
            assert_eq!(st.batch.peak_active.load(Ordering::Relaxed).max(1), width);
            println!(
                "queued B={width} exact {:.3} aggregate tok/s including prefill",
                (16 * width) as f64 / elapsed.as_secs_f64()
            );
        }
    }

    #[test]
    fn nano_concurrent_streams_cancel_one() {
        use crate::nemo::Nano;
        let cfg = Config {
            model_name: "nano".into(),
            fast_alias: None,
            model_path: String::new(),
            chat_opts: Default::default(),
            fingerprint: "nano".into(),
            slots: false,
            idle_reprefill: false,
            engine_status: None,
        };
        let tok = super::super::tests::test_tokenizer(16, false);
        let mut nano = Nano::fixture(nemoexp::mini_engine());
        nano.enable_fixture_ring();
        let mut worker = Worker::new(nano, 4);
        worker.adaptive_mode = "on";
        let mut state = State::new(cfg, tok, worker).unwrap();
        state.batch.nano = true;
        state.batch.set_max_seqs(4);
        assert!(state.uses_native_batch());
        let st = Arc::new(state);
        let guard = st.lock_worker();
        let mut jobs = vec![];
        for i in 0..4 {
            let state = st.clone();
            jobs.push(std::thread::spawn(move || {
                let mut gp = GenParams {
                    n_predict: 8,
                    ignore_eos: true,
                    cache_prompt: false,
                    spec_depth: Some(0),
                    ..Default::default()
                };
                gp.sampling.temperature = 0.;
                gp.sampling.repetition_penalty = 1.;
                let flag = Arc::new(AtomicBool::new(false));
                gp.cancel = Some(flag.clone());
                run_batched(
                    &state,
                    vec![i as u32 + 2; 3 + i],
                    gp,
                    Instant::now(),
                    move |partial| {
                        if i == 1 && partial.n_decoded == 4 {
                            flag.store(true, Release);
                        }
                        true
                    },
                )
            }));
        }
        // Hold the worker until every client has entered the HTTP queue.
        let deadline = Instant::now() + Duration::from_secs(10);
        while st.batch.pending_len() != 4 {
            assert!(Instant::now() < deadline);
            std::thread::yield_now();
        }
        drop(guard);
        for (i, job) in jobs.into_iter().enumerate() {
            let result = job.join().unwrap();
            if i == 1 {
                assert!(matches!(result, Err(GenError::Cancelled)));
                continue;
            }
            let mut solo = nemoexp::mini_engine();
            let mut row = solo.prefill(&vec![i as u32 + 2; 3 + i]).unwrap();
            let mut expected = vec![];
            for _ in 0..8 {
                let t = crate::sampling::argmax(&row);
                expected.push(t);
                row = solo.decode(t).unwrap();
            }
            assert_eq!(result.unwrap().tokens, expected);
        }
        assert_eq!(st.batch.peak_active.load(Ordering::Relaxed), 4);

        // Cancel the resident primary after decode has advanced past its prompt.
        let prompt = vec![5, 4, 3, 2, 1, 4, 3, 2];
        let mut gp = crate::tests::greedy();
        gp.cache_prompt = true;
        gp.ignore_eos = true;
        gp.n_predict = 8;
        let cancelled = run_batched(&st, prompt.clone(), gp.clone(), Instant::now(), |part| {
            part.n_decoded < 3
        });
        assert!(matches!(cancelled, Err(GenError::Cancelled)));
        let retry = run_batched(&st, prompt.clone(), gp, Instant::now(), |_| true).unwrap();
        assert_eq!(retry.timings.cache_n, prompt.len());
        assert_eq!(retry.timings.adaptive.mode, "on");
    }

    #[test]
    fn stalled_sse_and_cancelled_join_recycle_before_long_peer_finishes() {
        let cfg = Config {
            model_name: "fixture".into(),
            fast_alias: None,
            model_path: String::new(),
            chat_opts: Default::default(),
            fingerprint: "fixture".into(),
            slots: false,
            idle_reprefill: false,
            engine_status: None,
        };
        let mut worker = Worker::new(fixture(), 8);
        worker.ubatch = 8;
        worker.strict_t1_tail = false;
        let st = State::new(cfg, super::super::tests::test_tokenizer(64, false), worker).unwrap();
        st.batch.set_max_seqs(2);
        let joining = Arc::new(AtomicBool::new(false));
        let progress = Arc::new(AtomicUsize::new(0));
        let (tx, _unread) = tokio::sync::mpsc::channel(2);
        let mut replies = Vec::new();
        for (i, n) in [24, 20, 16, 9, 3, 8].into_iter().enumerate() {
            let (done_tx, rx) = std::sync::mpsc::sync_channel(1);
            let mut gp = GenParams {
                n_predict: n,
                cache_prompt: false,
                // Exercise plain greedy steps before admission and after
                // retirement. The cancelled serial request must not block
                // the two short requests queued behind it.
                spec_depth: Some(0),
                session: (i == 3).then(|| "cancelled".into()),
                cancel: Some(if i == 1 {
                    joining.clone()
                } else {
                    Arc::new(AtomicBool::new(i == 3))
                }),
                ..Default::default()
            };
            gp.sampling.temperature = 0.;
            gp.sampling.repetition_penalty = 1.;
            let tx = tx.clone();
            let flag = joining.clone();
            let observed = progress.clone();
            st.batch.q.lock().unwrap().pending.push_back(PendingReq {
                lease: None,
                hashes: None,
                prompt: vec![2 + i as u32; if i == 1 { 35 } else { 3 }],
                gp,
                queued: Instant::now(),
                on_partial: Box::new(move |part| {
                    if i == 0 {
                        observed.store(part.n_decoded, Release);
                        if part.n_decoded == 2 {
                            flag.store(true, Release);
                        }
                    } else if i == 2 {
                        return crate::service::send_frame(&tx, part.text, Duration::ZERO);
                    } else {
                        assert!(observed.load(Ordering::Acquire) < 24);
                    }
                    true
                }),
                done_tx,
            });
            replies.push(rx);
        }
        st.batch.pending_count.store(replies.len(), Release);
        drive(&st, &mut st.lock_worker());
        assert_eq!(st.batch.peak_active.load(Ordering::Relaxed), 2);
        for (i, rx) in replies.into_iter().enumerate() {
            let result = rx.try_recv().unwrap();
            if matches!(i, 1..=3) {
                assert!(matches!(result, Err(GenError::Cancelled)));
            } else {
                let n = [24, 0, 0, 0, 3, 8][i];
                let expected: Vec<_> = (0..n).map(|j| 8 + i as u32 * 7 + j % 7).collect();
                assert_eq!(result.unwrap().tokens, expected);
            }
        }
    }

    #[test]
    fn solo_and_staggered_chats_match_independent_runs() {
        for width in [1, 2, 4, 8] {
            let cfg = Config {
                model_name: "fixture".into(),
                fast_alias: None,
                model_path: String::new(),
                chat_opts: Default::default(),
                fingerprint: "fixture".into(),
                slots: false,
                idle_reprefill: false,
                engine_status: None,
            };
            let tok = super::super::tests::test_tokenizer(64, false);
            let mut w = Worker::new(fixture(), 8);
            w.ubatch = 8;
            w.strict_t1_tail = false;
            let st = State::new(cfg, tok, w).unwrap();
            st.batch.set_max_seqs(8);
            let mut expected = vec![];
            for i in 0..width {
                let prompt = vec![i as u32 + 2; if i == 1 { 35 } else { 3 + i }];
                let mut solo = fixture();
                let mut row = solo.prefill(&prompt).unwrap().to_vec();
                let mut tokens = vec![];
                let mut hashes = vec![];
                for _ in 0..(18 + i) {
                    hashes.push(hash(&row));
                    let token = crate::sampling::argmax(&row);
                    tokens.push(token);
                    row = solo.decode(token).unwrap().to_vec();
                }
                let (done_tx, rx) = std::sync::mpsc::sync_channel(1);
                let mut gp = GenParams {
                    n_predict: tokens.len() as i64,
                    cache_prompt: false,
                    ..Default::default()
                };
                gp.sampling.temperature = 0.;
                gp.sampling.repetition_penalty = 1.;
                gp.n_probs = 1;
                st.batch.q.lock().unwrap().pending.push_back(PendingReq {
                    lease: None,
                    hashes: None,
                    prompt,
                    gp,
                    queued: Instant::now(),
                    on_partial: Box::new(|_| true),
                    done_tx,
                });
                expected.push((rx, tokens, hashes));
            }
            st.batch.pending_count.store(width, Release);
            let mut w = st.lock_worker();
            w.trace_logits = Some(vec![]);
            drive(&st, &mut w);
            let peak = w
                .engine
                .calls
                .iter()
                .filter(|c| c.0 == "multi")
                .map(|c| c.2)
                .max();
            assert_eq!(peak, (width > 1).then_some(width));
            // Each script occupies a disjoint seven-token range. Preserve row
            // order within each chat even when the active set shrinks.
            let mut got = vec![Vec::new(); width];
            for row in w.trace_logits.take().unwrap() {
                let i = (crate::sampling::argmax(&row) as usize - 8) / 7;
                got[i].push(hash(&row));
            }
            for ((rx, tokens, hashes), actual) in expected.into_iter().zip(got) {
                let result = rx.try_recv().unwrap().unwrap();
                assert_eq!(result.tokens, tokens);
                assert_eq!(actual, hashes);
            }
        }
    }
}

fn shared_rows(enabled: bool, spec: BatchSpec, limit: usize, b: usize) -> bool {
    enabled && spec != BatchSpec::Off && limit > b
}
#[test]
fn ragged_spare_rows() {
    for b in 13..=16 {
        assert!(shared_rows(true, BatchSpec::On, 25, b));
        assert!(!shared_rows(true, BatchSpec::Off, 25, b));
        assert!(!shared_rows(false, BatchSpec::On, 25, b));
        assert!(!shared_rows(true, BatchSpec::On, b, b));
        assert_eq!(
            shared_verify::distribute(&vec![16; b], 25)
                .iter()
                .sum::<usize>(),
            25 - b
        );
    }
}
