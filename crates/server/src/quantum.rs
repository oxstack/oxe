//! A single, private strict prompt with independently sampled continuations.
//! The worker owns every peer until the last lane retires.
use super::*;
use qwen4_driver::{BatchEngine, ChatState};

#[derive(Default)]
pub(crate) struct Counters {
    pub requests: AtomicUsize,
    pub branches: AtomicUsize,
    pub saved: AtomicUsize,
    pub steps: AtomicUsize,
}

pub(crate) fn params(base: &GenParams, n: usize) -> Vec<GenParams> {
    let mut branch = GenParams {
        ephemeral: true,
        cache_prompt: false,
        session: None,
        turn_kind: None,
        echo: None,
        future_prefix: None,
        snap_at: None,
        snap_keep: false,
        sam_scope: None,
        ..base.clone()
    };
    (0..n)
        .map(|i| {
            if i > 0 && branch.sampling.has_fixed_seed() {
                loop {
                    branch.sampling.seed = branch.sampling.seed.wrapping_add(1);
                    if branch.sampling.has_fixed_seed() {
                        break;
                    }
                }
            }
            branch.clone()
        })
        .collect()
}

pub(crate) fn admit<E: Engine>(
    engine: &E,
    prompt: usize,
    gp: &GenParams,
    n: usize,
) -> Result<(), GenError> {
    let ctx = engine.n_ctx();
    let generated = usize::try_from(gp.n_predict)
        .unwrap_or(ctx)
        .min(ctx.saturating_sub(prompt));
    let retained = history_bytes(generated, gp.n_probs)
        .saturating_mul(4)
        .saturating_add(prompt.saturating_mul(16))
        .saturating_add(engine.n_vocab().saturating_mul(64));
    crate::cow_pool::require(
        crate::cow_pool::headroom(),
        &[
            crate::cow_pool::reserve(ctx),
            retained.saturating_mul(n),
            engine.snapshot_size_hint().saturating_mul(2),
            // Existing live state may need parking for the isolated run.
            if engine.n_past() == 0 {
                0
            } else {
                engine.state_size_hint()
            },
            engine
                .kv_row_bytes()
                .saturating_mul(prompt.saturating_add(generated)),
        ],
    )
    .map_err(EngineError)?;
    Ok(())
}

struct Lane<P> {
    index: usize,
    slot: ActiveSlot,
    peer: Option<P>,
}

impl<P> Lane<P> {
    fn token(&self) -> u32 {
        self.slot.pending_tok.unwrap()
    }
}

struct Round<'a> {
    tok: &'a Tokenizer,
    ctx: usize,
    watchdog: usize,
    counters: &'a Counters,
}

impl Round<'_> {
    fn emit(
        &self,
        slot: &mut ActiveSlot,
        row: &[f32],
        telemetry: Option<&mut Turn<'static>>,
    ) -> Result<(), GenError> {
        let before = slot.n_decoded;
        let pos = slot.prompt.len() + before;
        let result = qwen4_driver::emit(slot, self.tok, row, pos, self.ctx, self.watchdog);
        if let Some(turn) = telemetry.filter(|_| slot.n_decoded > before) {
            turn.record_decode_token();
        }
        result.map(|_| ())
    }

    fn drive<P>(
        &self,
        slots: Vec<ActiveSlot>,
        peers: Vec<P>,
        width: usize,
        telemetry: &mut Turn<'static>,
        mut step: impl FnMut(&mut [Lane<P>], &mut Turn<'static>) -> Result<(), GenError>,
    ) -> Result<Vec<GenResult>, GenError> {
        let mut results: Vec<_> = (0..slots.len()).map(|_| None).collect();
        // The initial samples were buffered before committing to a fork.
        for slot in &slots {
            if slot.n_decoded > 0 {
                telemetry.record_decode_token();
            }
        }
        let mut live: Vec<_> = slots
            .into_iter()
            .zip(std::iter::once(None).chain(peers.into_iter().map(Some)))
            .enumerate()
            .map(|(index, (slot, peer))| Lane { index, slot, peer })
            .collect();
        loop {
            for i in (0..live.len()).rev() {
                if live[i].slot.stop != StopType::None {
                    let lane = live.remove(i);
                    results[lane.index] = Some(lane.slot.into_result().1);
                }
            }
            if live.is_empty() {
                break;
            }
            for group in live.chunks_mut(width) {
                if group[0].slot.gp.cancelled() {
                    return Err(GenError::Cancelled);
                }
                let _batch = crate::telemetry::batch(group.len());
                step(group, telemetry)?;
                if group.len() > 1 {
                    self.counters.steps.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        Ok(results.into_iter().map(Option::unwrap).collect())
    }

    fn chats<E: BatchEngine>(
        &self,
        engine: &mut E,
        slots: Vec<ActiveSlot>,
        width: usize,
        telemetry: &mut Turn<'static>,
    ) -> Result<Option<Vec<GenResult>>, GenError> {
        let n = slots.len();
        if !engine.continuous_cpu()
            || !engine.chat_fits(
                n.min(width),
                history_bytes(self.ctx, slots[0].gp.n_probs).saturating_mul(n),
                0, // Forked chats have no verified shared pages at admission.
            )
        {
            return Ok(None);
        }
        let limit = slots[0]
            .prompt
            .len()
            .saturating_add(usize::try_from(slots[0].gp.n_predict).unwrap_or(self.ctx))
            .min(self.ctx);
        let Ok(peers) = engine.fork_chats(n - 1, limit) else {
            return Ok(None);
        };
        self.drive(slots, peers, width, telemetry, |group, turn| {
            let primary = group[0].peer.is_none().then(|| group[0].token());
            let row = engine.chat_decode(
                primary,
                group.iter_mut().filter_map(|lane| {
                    let t = lane.token();
                    lane.peer.as_mut().map(|p| (p, t))
                }),
            )?;
            for lane in group {
                self.emit(
                    &mut lane.slot,
                    lane.peer.as_ref().map_or(row, ChatState::logits),
                    Some(turn),
                )?;
            }
            Ok(())
        })
        .map(Some)
    }
}

pub(crate) fn try_batch<E: Engine>(
    w: &mut Worker<E>,
    tok: &Tokenizer,
    prompt: &[Token],
    params: &[GenParams],
    logits: &[f32],
    (prompt_ms, telemetry): (f64, &mut Turn<'static>),
    counters: &Counters,
) -> Result<Option<Vec<GenResult>>, GenError> {
    let gp = &params[0];
    if gp.json_schema.is_some()
        || gp.exactness
        || gp.n_predict == 0
        || (w.mtp_sampled && gp.sampling.temperature > 0.0 && gp.spec_depth != Some(0))
    {
        return Ok(None);
    }
    let engine = &w.engine as &dyn Any;
    #[cfg(feature = "flash")]
    let qwen = engine.is::<crate::qwen4_engine::Qwen4Engine>();
    #[cfg(not(feature = "flash"))]
    let qwen = false;
    if !qwen && !engine.is::<crate::nemo::Nano>() && !engine.is::<OxeEngine>() {
        return Ok(None);
    }
    let guard = crate::generate::DecodeGuard(w);
    debug_assert_eq!(gp.fast_mode, FastMode::Strict);
    guard.0.select_request_decode(gp, false)?;
    let w = &mut *guard.0;
    let round = Round {
        tok,
        ctx: w.engine.n_ctx(),
        watchdog: w.repeat_watchdog,
        counters,
    };
    let mut slots = Vec::with_capacity(params.len());
    for (i, p) in params.iter().enumerate() {
        let req = PendingReq {
            lease: None,
            hashes: None,
            prompt: prompt.to_vec(),
            gp: p.clone(),
            queued: Instant::now(),
            on_partial: Box::new(|_| true),
            done_tx: std::sync::mpsc::sync_channel(1).0,
        };
        let mut slot = start_slot(
            w,
            req,
            Timings {
                prompt_n: if i == 0 { prompt.len() } else { 0 },
                prompt_ms: if i == 0 { prompt_ms } else { 0. },
                resume_src: "cold",
                queue_ms: gp.queue_ms,
                ..Default::default()
            },
            true,
            None,
        );
        slot.sampler = Sampler::with_prompt(p.sampling.clone(), prompt);
        round.emit(&mut slot, logits, None)?;
        slots.push(slot);
    }
    let engine = &mut w.engine as &mut dyn Any;
    if let Some(nano) = engine.downcast_mut::<crate::nemo::Nano>() {
        return round.chats(nano, slots, 4, telemetry);
    }
    #[cfg(feature = "flash")]
    if let Some(qwen) = engine.downcast_mut::<crate::qwen4_engine::Qwen4Engine>() {
        return round.chats(qwen, slots, 8, telemetry);
    }
    let Some(oxe) = engine.downcast_mut::<OxeEngine>() else {
        return Ok(None);
    };
    let width = oxe.multi_slot_max_lanes().min(MAX_BATCH_SLOTS);
    let longest = prompt
        .len()
        .saturating_add(usize::try_from(gp.n_predict).unwrap_or(round.ctx))
        .min(round.ctx);
    if width < 2
        || !oxe.can_fork(w.ubatch)
        || !fork_fits(
            oxe,
            crate::cow_pool::headroom(),
            slots.len(),
            prompt.len(),
            longest,
            gp.n_probs,
        )
    {
        return Ok(None);
    }
    let Some(peers) = oxe.fork_batch(slots.len() - 1) else {
        return Ok(None);
    };
    round
        .drive(slots, peers, width, telemetry, |group, turn| {
            let len = group.len();
            let mut seqs = Vec::with_capacity(len);
            let mut drafts = Vec::with_capacity(len);
            for lane in group.iter_mut() {
                let kv = if let Some(peer) = &mut lane.peer {
                    drafts.push(&mut peer.draft);
                    Some(&mut peer.kv)
                } else {
                    drafts.push(&mut lane.slot.primary_draft);
                    None
                };
                seqs.push(MultiSlotSeq {
                    slot: kv,
                    tokens: std::slice::from_ref(lane.slot.pending_tok.as_ref().unwrap()),
                });
            }
            let out = oxe.multi_slot_verify(&mut seqs);
            oxe.multi_slot_commit(&mut seqs, &mut drafts, &out, &[1; 8][..len]);
            for (i, lane) in group.iter_mut().enumerate() {
                round.emit(
                    &mut lane.slot,
                    oxe.multi_slot_logits_lane(out.lane_starts[i]),
                    Some(turn),
                )?;
            }
            Ok(())
        })
        .map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sampled() -> GenParams {
        let mut gp = GenParams {
            n_predict: 32,
            ignore_eos: true,
            special: true,
            spec_depth: Some(0),
            ..Default::default()
        };
        gp.sampling.temperature = 1.2;
        gp.sampling.top_p = 1.;
        gp.sampling.min_p = 0.;
        gp.sampling.seed = 42;
        gp
    }

    fn check<E: Engine>(eng: E) {
        let tok = super::super::tests::test_tokenizer(eng.n_vocab().min(64), false);
        let mut w = Worker::new(eng, 4);
        w.ubatch = 64;
        let prompt: Vec<_> = (0..64).map(|i| i % 13 + 2).collect();
        // Flatten the miniature Oxe head enough for the first five pieces to distinguish lanes.
        for temp in [8.0, 0.] {
            let counters = Counters::default();
            let mut p = sampled();
            p.sampling.temperature = temp;
            let actual = w
                .generate_choices(&tok, &prompt, &p, 4, true, &counters)
                .unwrap();
            assert_eq!(counters.saved.load(Ordering::Relaxed), 3 * prompt.len());
            assert_eq!(
                actual.iter().map(|r| r.timings.prompt_n).sum::<usize>(),
                prompt.len()
            );
            assert_eq!(counters.steps.load(Ordering::Relaxed), 31);
            for (i, r) in actual.iter().enumerate() {
                let mut single = p.clone();
                single.sampling.seed += i as u64;
                single.ephemeral = true;
                let reference = w.generate(&tok, &prompt, &single, &mut |_| true).unwrap();
                assert_eq!(r.tokens, reference.tokens, "branch {i}, temp={temp}");
                if temp == 0. {
                    assert_eq!(r.tokens, actual[0].tokens);
                }
            }
            if temp > 0. {
                assert_ne!(actual[0].tokens, actual[1].tokens);
                let word = actual[0].tokens[..5]
                    .iter()
                    .flat_map(|&t| tok.piece(t, true))
                    .collect::<Vec<_>>();
                p.stop.push(String::from_utf8(word).unwrap());
                let stopped = w
                    .generate_choices(&tok, &prompt, &p, 4, true, &counters)
                    .unwrap();
                assert_eq!(stopped[0].tokens, actual[0].tokens[..5]);
                assert_eq!(stopped[0].stop, StopType::Word);
                for i in 1..4 {
                    assert_eq!(stopped[i].tokens, actual[i].tokens);
                }
            }
            assert_eq!(w.engine.n_past(), 0);
            assert!(w.cache.tokens.is_empty());
        }
    }

    #[test]
    fn quantum_seed_wrap_skips_random_sentinels() {
        let mut p = sampled();
        for sentinel in [u32::MAX as u64, u64::MAX] {
            p.sampling.seed = sentinel - 1;
            let branches = params(&p, 8);
            assert_eq!(branches[0].sampling.seed, sentinel - 1);
            assert_eq!(branches[1].sampling.seed, sentinel.wrapping_add(1));
            assert!(branches.iter().all(|b| b.sampling.has_fixed_seed()));
        }
    }

    #[test]
    fn quantum_restores_snapshot_for_sampled_speculation() {
        let mut w = Worker::new(crate::nemo::Nano::fixture(nemoexp::mini_batch_engine()), 4);
        w.mtp_sampled = true;
        let tok = super::super::tests::test_tokenizer(16, false);
        let mut p = sampled();
        p.spec_depth = None;
        p.n_predict = 8;
        let prompt = [2, 3, 5, 8, 13, 2];
        let counters = Counters::default();
        let actual = w
            .generate_choices(&tok, &prompt, &p, 4, true, &counters)
            .unwrap();
        let reference = w
            .generate_choices(&tok, &prompt, &p, 4, false, &counters)
            .unwrap();
        assert_eq!(counters.steps.load(Ordering::Relaxed), 0);
        assert_eq!(counters.requests.load(Ordering::Relaxed), 1);
        assert_eq!(
            actual.iter().map(|r| r.timings.prompt_n).sum::<usize>(),
            prompt.len()
        );
        assert_eq!(
            reference.iter().map(|r| r.timings.prompt_n).sum::<usize>(),
            4 * prompt.len()
        );
        for (r, s) in actual.iter().zip(reference) {
            assert_eq!(r.tokens, s.tokens);
        }
    }

    #[test]
    fn quantum_nano() {
        check(crate::nemo::Nano::fixture(nemoexp::mini_batch_engine()));
    }

    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    #[test]
    fn quantum_oxe() {
        let (e, dir) = super::super::tests::minicpm5_with_ubatch("quantum", false, 64);
        check(e);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    #[ignore = "wall-clock benchmark"]
    fn quantum_bench() {
        let eng = crate::nemo::Nano::fixture(nemoexp::mini_batch_engine());
        let tok = super::super::tests::test_tokenizer(eng.n_vocab().min(64), false);
        let mut w = Worker::new(eng, 4);
        let prompt: Vec<_> = (0..128).map(|i| i % 13 + 2).collect();
        let p = sampled();
        for n in [2, 4, 8] {
            let mut times = [Vec::new(), Vec::new()];
            for trial in 0..6 {
                let mut reference = None;
                for enabled in [trial % 2 == 0, trial % 2 != 0] {
                    let counters = Counters::default();
                    let start = Instant::now();
                    let res = w
                        .generate_choices(&tok, &prompt, &p, n, enabled, &counters)
                        .unwrap();
                    let elapsed = start.elapsed().as_micros();
                    if trial > 0 {
                        times[usize::from(enabled)].push(elapsed);
                    }
                    let tokens: Vec<_> = res.into_iter().map(|r| r.tokens).collect();
                    if let Some(previous) = reference.take() {
                        assert_eq!(tokens, previous);
                    }
                    reference = Some(tokens);
                    if enabled {
                        assert!(counters.steps.load(Ordering::Relaxed) > 0);
                    }
                }
            }
            for t in &mut times {
                t.sort_unstable();
            }
            eprintln!(
                "n={n} off={}us auto={}us {:.5}x",
                times[0][2],
                times[1][2],
                times[0][2] as f64 / times[1][2] as f64
            );
        }
    }
}
