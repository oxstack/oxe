//! #462 MTP speculation under sampled decoding (`--mtp-sampled`, default off): a speculated token
//! is used only when the seeded sampler draws that same token from the row, so at a fixed seed the
//! output and the engine state equal decoding without speculation. Model-free: a stub engine with
//! a two-peak row (the sampler leaves the draft path often at a high temperature).

use crate::engine::{Engine, StubEngine, StubSnapshot};
use crate::generate::{GenParams, Worker};
use crate::sampling::SamplingParams;
use crate::tests_hotfix::synthetic_tokenizer;

/// Speculates like the MTP adapter: `decode_spec` appends the token and up to `depth` argmax
/// drafts with their rows; `spec_rewind` drops the unused tail.
struct Spec {
    inner: StubEngine,
    depth: usize,
    tree: bool,
    before: Option<StubSnapshot>,
    appended: Vec<u32>,
    calls: usize,
    rewinds: usize,
}

impl Engine for Spec {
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
    fn prefill(&mut self, t: &[u32]) -> crate::engine::Result<&[f32]> {
        self.inner.prefill(t)
    }
    fn decode(&mut self, t: u32) -> crate::engine::Result<&[f32]> {
        self.inner.decode(t)
    }
    fn snapshot(&mut self) -> crate::engine::Result<StubSnapshot> {
        self.inner.snapshot()
    }
    fn restore(&mut self, s: &StubSnapshot) -> crate::engine::Result<()> {
        self.inner.restore(s)
    }
    fn decode_sampled_tree(
        &mut self,
        anchor: u32,
        retain_logits: bool,
        choose: &mut dyn FnMut(usize, &[f32], Option<u32>) -> u32,
    ) -> crate::engine::Result<Option<(Vec<u32>, Vec<Vec<f32>>)>> {
        if !self.tree {
            return Ok(None);
        }
        self.calls += 1;
        self.before = Some(self.inner.snapshot()?);
        self.appended = vec![anchor];
        let root = self.inner.decode(anchor)?.to_vec();
        let peak = crate::sampling::argmax(&root);
        let second = (peak + 1) % self.n_vocab() as u32;
        // Propose the weaker peak first to exercise residual sibling hits.
        let tree = model::spec_tree::Tree::from_graph(
            &[anchor as i32, second as i32, peak as i32],
            &[-1, 0, 0],
        )
        .unwrap();
        let mut rows = Vec::new();
        let path = tree.walk(|lane, proposal| {
            let row = if lane == 0 {
                &root[..]
            } else {
                let child = tree.tokens()[lane];
                self.appended.push(child);
                self.inner.decode(child).unwrap()
            };
            rows.push(if retain_logits {
                row.to_vec()
            } else {
                Vec::new()
            });
            choose(lane, row, proposal)
        });
        Ok(Some((path.output().to_vec(), rows)))
    }
    fn decode_linear(
        &mut self,
        block: &[u32],
        _: bool,
    ) -> crate::engine::Result<Option<crate::engine::VerifiedBlock>> {
        self.before = Some(self.inner.snapshot()?);
        self.appended.clear();
        let mut winners = Vec::new();
        let mut rows = Vec::new();
        for &t in block {
            if winners.last().is_some_and(|&want| want != t) {
                break;
            }
            self.appended.push(t);
            let row = self.inner.decode(t)?;
            winners.push(crate::sampling::argmax(row));
            rows.push(row.to_vec());
        }
        Ok(Some(crate::engine::VerifiedBlock {
            extra: self.appended[1..].to_vec(),
            winners,
            rows,
        }))
    }
    fn decode_spec(&mut self, t: u32) -> crate::engine::Result<Option<(Vec<u32>, Vec<Vec<f32>>)>> {
        self.calls += 1;
        self.before = Some(self.inner.snapshot()?);
        let mut rows = vec![self.inner.decode(t)?.to_vec()];
        let mut extra = Vec::new();
        self.appended = vec![t];
        while extra.len() < self.depth && self.inner.n_past() + 1 < self.inner.n_ctx {
            let d = crate::sampling::argmax(rows.last().unwrap());
            rows.push(self.inner.decode(d)?.to_vec());
            extra.push(d);
            self.appended.push(d);
        }
        Ok(Some((extra, rows)))
    }
    fn spec_rewind(&mut self, keep: usize) -> crate::engine::Result<()> {
        self.rewinds += 1;
        let s = self.before.take().unwrap();
        self.inner.restore(&s)?;
        for &t in &self.appended[..keep] {
            self.inner.decode(t)?;
        }
        Ok(())
    }
}

fn sampled(seed: u64) -> GenParams {
    GenParams {
        n_predict: 48,
        ignore_eos: true,
        sampling: SamplingParams {
            // the stub's rows are 10 / 5 logits: at 4.0 the second peak wins about a fifth of
            // the draws, so drafts are both used and rejected
            temperature: 4.0,
            top_k: 2,
            top_p: 1.0,
            min_p: 0.0,
            seed,
            ..Default::default()
        },
        ..Default::default()
    }
}

#[test]
fn sampled_speculation_matches_plain_at_fixed_seed() {
    let tok = synthetic_tokenizer();
    let script = tok.encode("abcdefghijklmnopqrstuvwxyz0123456789", false, false);
    let prompt = tok.encode("hello", false, false);
    let mk = || StubEngine::new(1024, tok.n_vocab(), tok.eos.unwrap(), script.clone());
    let (mut total_calls, mut total_rewinds) = (0, 0);
    for seed in [1u64, 7, 42, 1234] {
        let gp = sampled(seed);
        let mut plain = Worker::new(mk(), 4);
        let want = plain.generate(&tok, &prompt, &gp, &mut |_| true).unwrap();
        for depth in 1..=3 {
            let mut w = Worker::new(
                Spec {
                    inner: mk(),
                    depth,
                    tree: false,
                    before: None,
                    appended: vec![],
                    calls: 0,
                    rewinds: 0,
                },
                4,
            );
            w.mtp_sampled = true;
            let got = w.generate(&tok, &prompt, &gp, &mut |_| true).unwrap();
            assert_eq!(got.tokens, want.tokens, "seed {seed}, depth {depth}");
            assert_eq!(got.text, want.text, "seed {seed}, depth {depth}");
            assert_eq!(got.stop, want.stop);
            assert_eq!(
                w.engine.inner.tokens, plain.engine.tokens,
                "seed {seed}, depth {depth}: engine state"
            );
            assert!(
                w.engine.calls > 0,
                "seed {seed}, depth {depth}: no speculation"
            );
            total_calls += w.engine.calls;
            total_rewinds += w.engine.rewinds;
        }
    }
    assert!(total_calls > 0 && total_rewinds > 0, "both paths exercised");
}

/// Default off: a sampled request does not speculate unless `--mtp-sampled` is given.
#[test]
fn sampled_speculation_is_off_by_default() {
    let tok = synthetic_tokenizer();
    let script = tok.encode("abcdefghij", false, false);
    let prompt = tok.encode("hello", false, false);
    let inner = StubEngine::new(1024, tok.n_vocab(), tok.eos.unwrap(), script);
    let mut w = Worker::new(
        Spec {
            inner,
            depth: 2,
            tree: false,
            before: None,
            appended: vec![],
            calls: 0,
            rewinds: 0,
        },
        4,
    );
    w.generate(&tok, &prompt, &sampled(3), &mut |_| true)
        .unwrap();
    assert_eq!(
        w.engine.calls, 0,
        "decode_spec was called for a sampled request"
    );
}

#[test]
fn sampled_tree_sibling_marginals_watchdog_and_eog() {
    let tok = synthetic_tokenizer();
    let eos = tok.eos.unwrap();
    let worker = |script| {
        let mut w = Worker::new(
            Spec {
                inner: StubEngine::new(1024, tok.n_vocab(), eos, script),
                depth: 1,
                tree: true,
                before: None,
                appended: vec![],
                calls: 0,
                rewinds: 0,
            },
            4,
        );
        w.mtp_sampled = true;
        w
    };
    let prompt = [65, 66];
    let mut w = worker(vec![88; 501]);
    let mut p = sampled(u64::MAX);
    p.n_predict = 501;
    // Check the verified proposal rows and their following bonus rows
    // separately. Averaging them could hide a biased rejection step.
    let mut hits = [0usize; 2];
    for _ in 0..200 {
        w.cache.reset(&mut w.engine);
        let got = w.generate(&tok, &prompt, &p, &mut |_| true).unwrap();
        for (i, &t) in got.tokens[1..].iter().enumerate() {
            assert!(matches!(t, 88 | 89));
            hits[i % 2] += usize::from(t == 89);
        }
    }
    assert_eq!(w.engine.calls, 50_000);
    let expected = 1. / (1. + (5.0f64 / 4.).exp());
    for count in hits {
        assert!((count as f64 / 50_000. - expected).abs() < 0.014);
    }

    p.sampling.top_k = 1;
    p.ignore_eos = false;
    let mut w = worker(vec![88; 501]);
    w.repeat_watchdog = 16;
    let got = w.generate(&tok, &prompt, &p, &mut |_| true).unwrap();
    assert_eq!(got.tokens.len(), 16);
    assert_eq!(w.engine.rewinds, 1);
    assert_eq!(w.engine.inner.tokens, w.cache.tokens);

    let mut w = worker(vec![88, eos]);
    let got = w.generate(&tok, &prompt, &p, &mut |_| true).unwrap();
    assert_eq!(got.stop, crate::generate::StopType::Eos);
    assert_eq!(got.tokens, [88, eos]);
    assert_eq!(w.engine.rewinds, 1);
    assert_eq!(w.engine.inner.tokens, w.cache.tokens);
}

#[test]
fn compiler_oracle_preserves_serial_draws_and_state() {
    let tok = crate::tests_echo::synth_tokenizer();
    let prompt = tok.encode("struct Pair { first: usize, second: usize }", false, false);
    let script = tok.encode("Pair {\n    first: 1,\n    second: 2,\n}", false, false);
    let mk = || StubEngine::new(1024, tok.n_vocab(), tok.eos.unwrap(), script.clone());
    for temp in [0., 0.5, 1.] {
        let mut gp = sampled(42);
        gp.sampling.temperature = temp;
        gp.n_predict = script.len() as i64;
        gp.spec_depth = Some(12);
        let mut plain = Worker::new(mk(), 4);
        plain.compiler_oracle = false;
        let mut w = Worker::new(
            Spec {
                inner: mk(),
                depth: 0,
                tree: false,
                before: None,
                appended: vec![],
                calls: 0,
                rewinds: 0,
            },
            4,
        );
        w.compiler_oracle = true;
        w.mtp_sampled = true;
        let before = crate::compiler_oracle::counters();
        let want = plain.generate(&tok, &prompt, &gp, &mut |_| true).unwrap();
        let got = w.generate(&tok, &prompt, &gp, &mut |_| true).unwrap();
        assert_eq!(got.tokens, want.tokens);
        assert_eq!(w.engine.inner.tokens, plain.engine.tokens);
        let after = crate::compiler_oracle::counters();
        for key in [
            "compiler_oracle_proposals",
            "compiler_oracle_hits",
            "compiler_oracle_tokens_accepted",
        ] {
            assert!(
                after[key].as_u64() > before[key].as_u64(),
                "{key} temp={temp}"
            );
        }
    }
}
