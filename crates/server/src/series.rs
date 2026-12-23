//! Greedy-only proposal state, owned by one generation including across yields.
use oxe_core::spec_policy::{
    propose_series_into, replaces_launch, DraftPolicy, Shortlist, SuffixIndex, MAX_DRAFT,
};
use tokenizer::Tokenizer;

pub struct Round {
    policy: DraftPolicy,
    pub(crate) ran_mtp: bool,
    ids: Vec<u32>,
    chances: Vec<f64>,
}

impl Default for Round {
    fn default() -> Self {
        Self {
            policy: DraftPolicy::default(),
            ran_mtp: false,
            ids: Vec::with_capacity(MAX_DRAFT),
            chances: Vec::with_capacity(MAX_DRAFT),
        }
    }
}

impl Round {
    pub fn offer(&mut self, id: u32, p: f64, n: usize) -> bool {
        if self.ids.len() >= n.min(MAX_DRAFT) {
            return false;
        }
        self.chances.push(p);
        if !self.policy.may_verify(&self.chances, self.ids.len(), n) {
            self.chances.pop();
            return false;
        }
        self.ids.push(id);
        true
    }
}

pub(crate) enum Trial {
    Plain,
    Draft,
    Copy,
}

pub(crate) struct Series {
    prompt_len: usize,
    index: Option<SuffixIndex>,
    vocab: Option<Shortlist>,
    block: [u32; MAX_DRAFT + 1],
    pub round: Option<Box<Round>>,
    skip_copy: bool,
}
impl Series {
    pub fn new(prompt: &[u32]) -> Self {
        Self {
            prompt_len: prompt.len(),
            index: (prompt.len() > 16).then(|| SuffixIndex::new(prompt)),
            vocab: None,
            block: [0; MAX_DRAFT + 1],
            round: Some(Box::default()),
            skip_copy: false,
        }
    }
    pub fn begin_round(&mut self) {
        let r = self.round.as_mut().unwrap();
        r.ran_mtp = false;
        r.ids.clear();
        r.chances.clear();
    }
    pub fn propose(
        &mut self,
        tok: &Tokenizer,
        cache: &[u32],
        output: &[u32],
        window: usize,
    ) -> Option<&[u32]> {
        if !(1..=MAX_DRAFT).contains(&window) || std::mem::take(&mut self.skip_copy) {
            return None;
        }
        self.block[0] = *output.last()?;
        let vocab = self.vocab.get_or_insert_with(|| {
            Shortlist(["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"].map(|s| tok.token_id(s)))
        });
        let dst = &mut self.block[1..=window];
        if propose_series_into(output, vocab, dst) != window {
            let (len, copy) =
                self.index
                    .as_mut()?
                    .lookup(cache.get(..self.prompt_len)?, output, window);
            if !replaces_launch(len, copy.len(), window, true, false) {
                return None;
            }
            dst.copy_from_slice(copy);
        }
        Some(&self.block[..=window])
    }
    pub fn neural(&mut self) -> bool {
        self.round.as_mut().unwrap().policy.draft_next()
    }
    pub fn observe(
        &mut self,
        attempts: usize,
        extra: impl ExactSizeIterator<Item = u32>,
        elapsed: std::time::Duration,
        trial: Trial,
    ) {
        let r = self.round.as_mut().unwrap();
        let ms = elapsed.as_secs_f64() * 1000.;
        match trial {
            Trial::Copy => self.skip_copy = extra.len() == 0,
            Trial::Plain => r.policy.observe(0, 0, ms, &[]),
            Trial::Draft => {
                // The engine may have chosen a copy, tree or accelerator instead.
                if !r.ran_mtp {
                    return;
                }
                // A sibling may win after the first rejected backbone edge.
                // Count it for throughput but never credit it to that edge.
                let accepted = extra.len();
                let verified = attempts.max(accepted);
                let hits = extra.zip(&r.ids).take_while(|(a, b)| a == *b).count();
                r.policy
                    .calibrate(&r.chances[..verified.min(r.chances.len())], hits);
                r.policy.observe_draft(verified, accepted, ms);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{
        Engine, FastConfig, FastMode, Result, StubEngine, StubSnapshot, VerifiedBlock,
    };
    use crate::generate::{GenParams, Worker};
    use std::time::Duration;

    #[test]
    fn vetoed_rows_and_copies_do_not_train_plain_cost_or_confidence() {
        let mut s = Series::new(&[]);
        let ms = Duration::from_millis;
        s.observe(0, [].into_iter(), ms(4), Trial::Plain);
        s.begin_round();
        let r = s.round.as_mut().unwrap();
        r.ran_mtp = true;
        assert!(r.offer(10, 0.9, 3));
        assert!(r.offer(11, 0.8, 3));
        assert!(!r.offer(12, 0.01, 3));
        s.observe(2, [10, 42].into_iter(), ms(8), Trial::Draft);
        s.begin_round();
        s.round.as_mut().unwrap().ran_mtp = true;
        s.observe(0, [].into_iter(), ms(6), Trial::Draft);
        s.begin_round();
        s.observe(5, [].into_iter(), ms(80), Trial::Copy);
        let r = s.round.as_ref().unwrap();
        assert!(r.ids.is_empty() && r.chances.is_empty());
        assert_eq!(r.policy.plain_rate(), 0.25);
        assert_eq!(r.policy.drafting_rate(), 4. / 14.);
        assert!(r.policy.chance_rate(0.9) > 0.9);
        assert!(r.policy.chance_rate(0.8) < 0.8);
        assert_eq!(r.policy.chance_rate(0.01), 0.01);
        let tok = crate::tests_hotfix::synthetic_tokenizer();
        assert!(s.propose(&tok, &[], &[7; 3], 2).is_none());
        assert_eq!(s.propose(&tok, &[], &[7; 4], 2), Some(&[7; 3][..]));
    }

    #[test]
    fn non_mtp_rounds_do_not_change_draft_cost_or_trigger_pause() {
        let mut s = Series::new(&[]);
        let ms = Duration::from_millis;
        s.observe(0, [].into_iter(), ms(4), Trial::Plain);
        s.begin_round();
        let r = s.round.as_mut().unwrap();
        r.ran_mtp = true;
        assert!(r.offer(10, 0.9, 1));
        s.observe(1, [10].into_iter(), ms(6), Trial::Draft);

        // Three expensive misses would normally pause drafting.
        for _ in 0..3 {
            s.begin_round();
            assert!(s.neural());
            s.observe(1, [].into_iter(), ms(80), Trial::Draft);
        }
        let policy = &s.round.as_ref().unwrap().policy;
        assert_eq!(policy.cost_ms(1), 6.);
        assert_eq!(policy.drafting_rate(), 2. / 6.);
        assert_eq!(policy.plain_rate(), 0.25);
        assert!(policy.chance_rate(0.9) > 0.9);
        assert!(s.neural());
    }

    struct Target {
        inner: StubEngine,
        linear: Vec<usize>,
        neural: Vec<usize>,
        rejected: usize,
        decline: bool,
    }

    impl Engine for Target {
        type Snapshot = StubSnapshot;
        fn n_ctx(&self) -> usize {
            self.inner.n_ctx()
        }
        fn n_vocab(&self) -> usize {
            self.inner.n_vocab()
        }
        fn n_past(&self) -> usize {
            self.inner.n_past()
        }
        fn reset(&mut self) {
            self.inner.reset()
        }
        fn prefill(&mut self, ids: &[u32]) -> Result<&[f32]> {
            self.inner.prefill(ids)
        }
        fn decode(&mut self, id: u32) -> Result<&[f32]> {
            self.inner.decode(id)
        }
        fn snapshot(&mut self) -> Result<StubSnapshot> {
            self.inner.snapshot()
        }
        fn restore(&mut self, s: &StubSnapshot) -> Result<()> {
            self.inner.restore(s)
        }
        fn spec_max_depth(&self) -> usize {
            4
        }
        fn linear_capable(&self) -> bool {
            true
        }
        fn decode_spec_argmax(&mut self, _: u32) -> Result<Option<(Vec<u32>, Vec<u32>)>> {
            self.neural.push(self.n_past());
            Ok(None)
        }
        fn decode_linear(&mut self, block: &[u32], retain: bool) -> Result<Option<VerifiedBlock>> {
            assert!(!retain);
            self.linear.push(self.n_past());
            if self.decline {
                return Ok(None);
            }
            let mut winners = vec![crate::sampling::argmax(self.decode(block[0])?)];
            let mut extra = Vec::new();
            for &id in &block[1..] {
                if Some(&id) != winners.last() {
                    self.rejected += 1;
                    break;
                }
                extra.push(id);
                winners.push(crate::sampling::argmax(self.decode(id)?));
            }
            Ok(Some(VerifiedBlock {
                extra,
                winners,
                rows: Vec::new(),
            }))
        }
    }

    fn run(script: &str, mut p: GenParams, decline: bool) -> Target {
        let tok = crate::tests_hotfix::synthetic_tokenizer();
        let prompt = tok.encode("abcdefghijklmnopqrstuvwxy", false, false);
        let script = tok.encode(script, false, false);
        p.n_predict = script.len() as i64;
        let stub = || StubEngine::new(128, tok.n_vocab(), tok.eos.unwrap(), script.clone());
        let target = Target {
            inner: stub(),
            linear: vec![],
            neural: vec![],
            rejected: 0,
            decline,
        };
        let mut worker = Worker::new(target, 4);
        worker.spec_series = true;
        let plain = Worker::new(stub(), 4)
            .generate(&tok, &prompt, &p, &mut |_| true)
            .unwrap();
        let spec = worker.generate(&tok, &prompt, &p, &mut |_| true).unwrap();
        assert_eq!(spec.tokens, plain.tokens);
        assert_eq!(spec.text, plain.text);
        assert_eq!(worker.cache.tokens.len(), worker.engine.n_past());
        worker.engine
    }

    #[test]
    fn strict_series_and_prompt_copy_skip_neural_and_keep_target_mismatch() {
        for script in ["1,2,3,4,X!", "abcdefghijklmnopqrX!!"] {
            let e = run(script, crate::tests::greedy(), false);
            assert!(!e.linear.is_empty() && e.rejected > 0);
            assert!(e.linear.iter().all(|pos| !e.neural.contains(pos)));
        }
        let e = run("aaaab!", crate::tests::greedy(), true);
        assert!(e.linear.iter().any(|pos| e.neural.contains(pos)));
    }

    #[test]
    fn series_never_overrides_sampling_precision_or_request_constraints() {
        let cfg = FastConfig::default_near_lossless();
        for i in 0..6 {
            let mut p = crate::tests::greedy();
            match i {
                0 => p.fast_mode = FastMode::NearLossless(cfg),
                1 => p.fast_mode = FastMode::Turbo(cfg),
                2 => p.n_probs = 1,
                3 => p.spec_depth = Some(0),
                4 => p.thinking_budget = Some(1),
                _ => {
                    p.sampling.temperature = 0.7;
                    p.sampling.top_k = 1;
                }
            }
            let e = run("1,2,3,4,5,", p, false);
            assert!(e.linear.is_empty());
        }
    }
}
