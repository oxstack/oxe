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

pub(crate) trait BatchEngine: Engine {
    type Chat: ChatState + 'static;
    fn continuous_cpu(&self) -> bool;
    fn continuous_http(&self) -> bool {
        self.continuous_cpu()
    }
    fn chat_fits(&self, count: usize, history: usize, shared: usize) -> bool;
    fn fork_chats(&self, count: usize, _limit: usize) -> EngineResult<Vec<Self::Chat>>;
    fn new_chat(&self) -> EngineResult<Self::Chat>;
    fn chat_prefill(&self, chat: &mut Self::Chat, tokens: &[u32], last: bool) -> EngineResult<()>;
    fn chat_step<'a>(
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

pub(super) fn drive<E: BatchEngine>(st: &State<E>, w: &mut Worker<E>) {
    let ctx = w.engine.n_ctx();
    let cap = st.batch.max_seqs().min(8);
    let watchdog = w.repeat_watchdog;
    let step = w
        .ubatch
        .max(1)
        .saturating_mul(crate::generate::CANCEL_UBATCHES);
    let serial = w.states.is_some()
        || w.store.is_some()
        || w.sessions.is_some()
        || w.ledger.is_some()
        || (model::engine::pf_group() == 0 && model::engine::pf_group_thresholds().1 != 0);
    while let Some(mut first) = st.batch.pop_pending() {
        if serial || !supported(&first, ctx) || !w.engine.continuous_http() {
            first.gp.queue_ms = ms_since(first.queued);
            let result = w.generate(&st.tok, &first.prompt, &first.gp, &mut *first.on_partial);
            let _ = first.done_tx.send(result);
            continue;
        }
        let Ok(Some(slot)) = admit_primary_slot(st, w, first, &mut ForkGroup::default()) else {
            continue;
        };
        let mut primary = Some(slot);
        let mut peers: Vec<(ActiveSlot, E::Chat)> = Vec::new();
        let mut joining: Option<Joining<E::Chat>> = None;
        let mut blocked = false;
        while primary.is_some() || !peers.is_empty() || joining.is_some() {
            let active = usize::from(primary.is_some()) + peers.len();
            if active > 0 && active < cap && joining.is_none() && !blocked && st.batch.has_pending()
            {
                let next = {
                    let q = st.batch.q.lock().unwrap_or_else(|e| e.into_inner());
                    q.pending
                        .front()
                        .filter(|r| supported(r, ctx))
                        .map(|r| r.gp.n_probs)
                };
                let fits = next.is_some_and(|probs| {
                    let history = primary
                        .iter()
                        .chain(peers.iter().map(|p| &p.0))
                        .fold(history_bytes(ctx, probs), |bytes, s| {
                            bytes.saturating_add(history_bytes(ctx, s.gp.n_probs))
                        });
                    let shared = peers.iter().map(|(_, c)| c.cohort_credit()).sum();
                    w.engine.chat_fits(2 + peers.len(), history, shared)
                });
                if fits {
                    let mut req = st.batch.pop_pending().expect("single queue consumer");
                    req.gp.queue_ms = ms_since(req.queued);
                    let splits = cold_splits(w.msg_split, w.strict_t1_tail, &req);
                    match w.engine.new_chat() {
                        Ok(mut chat) => {
                            chat.set_prefill_cancel(req.gp.cancel.clone());
                            let start = Instant::now();
                            let telemetry = Turn::start(req.prompt.len(), start);
                            joining = Some(Joining {
                                req,
                                chat,
                                splits,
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
                let splits = &j.splits[j.splits.partition_point(|&end| end <= pos)..];
                let (end, last) = prefill_plan(pos, splits, n, step)
                    .next()
                    .expect("unfinished prompt");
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
                cancel_primary(w, &slot);
                finish(slot, Err(GenError::Cancelled));
            }
            for (slot, _) in peers.extract_if(.., |(s, _)| s.gp.cancelled()) {
                blocked = false;
                finish(slot, Err(GenError::Cancelled));
            }
            let result = if peers.is_empty() {
                let Some(slot) = primary.as_mut() else {
                    continue;
                };
                step_single_slot_fast(&st.tok, w, slot, ctx, watchdog)
            } else {
                w.engine.set_cancel(None);
                w.engine.set_decode_mode(FastMode::Strict);
                let token = primary.as_ref().and_then(|s| s.pending_tok);
                let pos = w.engine.n_past();
                #[cfg(test)]
                st.batch.peak_active.fetch_max(
                    peers.len() + usize::from(token.is_some()),
                    Ordering::Relaxed,
                );
                let rows = peers.iter_mut().map(|(s, c)| (c, s.pending_tok.unwrap()));
                let logits = match w.engine.chat_step(token, rows) {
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
                let primary_result = primary.as_mut().map_or(Ok(true), |s| {
                    emit(s, &st.tok, logits, pos + 1, ctx, watchdog)
                });
                for i in (0..peers.len()).rev() {
                    let (s, c) = &mut peers[i];
                    match emit(s, &st.tok, c.logits(), c.pos(), ctx, watchdog) {
                        Ok(true) => (),
                        done => {
                            finish(peers.remove(i).0, done);
                            blocked = false;
                        }
                    }
                }
                primary_result
            };
            if !matches!(result, Ok(true)) {
                let done = primary.take().unwrap();
                w.engine.set_cancel(None);
                w.engine.set_sam_scope(None);
                let committed = w.engine.n_past().saturating_sub(done.prompt.len());
                if done.cache_live_synced && result.is_ok() && committed <= done.tokens.len() {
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
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::StubEngine;
    use crate::service::Config;
    use sha2::{Digest, Sha256};

    pub(crate) struct Peer(StubEngine, Vec<f32>);
    impl ChatState for Peer {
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
            Ok(Peer(fixture(), vec![]))
        }
        fn chat_prefill(&self, c: &mut Peer, t: &[u32], _: bool) -> EngineResult<()> {
            c.1 = c.0.prefill(t)?.to_vec();
            Ok(())
        }
        fn chat_step<'a>(
            &mut self,
            primary: Option<u32>,
            peers: impl Iterator<Item = (&'a mut Peer, u32)>,
        ) -> EngineResult<&[f32]> {
            let mut count = usize::from(primary.is_some());
            for (c, t) in peers {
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
        let st = Arc::new(State::new(cfg, tok, Worker::new(engine, 64)).unwrap());
        assert!(st.uses_native_batch() && st.batch.max_seqs() == 8);
        let mut gp = crate::tests::greedy();
        gp.n_predict = 16;
        gp.cache_prompt = false;
        gp.ignore_eos = true;
        gp.sampling.repetition_penalty = 1.;
        gp.spec_depth = Some(0);
        let request = |st: &Arc<State<_>>, i: usize, gp| {
            let prompt = (1..=16 + i).map(|t| (t + 100 * i) as u32).collect();
            run_batched(st, prompt, gp, Instant::now(), |_| true)
                .unwrap()
                .tokens
        };
        let solo: Vec<_> = (0..8).map(|i| request(&st, i, gp.clone())).collect();
        assert!(solo.iter().all(|row| row.len() == 16));
        for width in [1, 4, 8] {
            st.batch.peak_active.store(0, Ordering::Relaxed);
            let guard = st.lock_worker();
            let jobs: Vec<_> = (0..width)
                .map(|i| {
                    let st = st.clone();
                    let gp = gp.clone();
                    std::thread::spawn(move || request(&st, i, gp))
                })
                .collect();
            let deadline = Instant::now() + Duration::from_secs(10);
            while st.batch.pending_len() != width {
                assert!(Instant::now() < deadline);
                std::thread::yield_now();
            }
            let start = Instant::now();
            drop(guard);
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
