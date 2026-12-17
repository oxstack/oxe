//! Live request path with tiny, deterministic target and draft weights.
use super::*;
use crate::generate::{GenError, GenParams, StopType, Worker};
use crate::sampling::SamplingParams;
use crate::service::{handle, Config, Reply, State};
use crate::tests_hotfix::synthetic_tokenizer;
use serde_json::json;
use std::sync::Arc;

#[tokio::test]
async fn sampled_tree_http_and_partial_rewind() {
    let dir = std::env::temp_dir().join(format!("oxe-server-sampled-tree-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let target = dir.join("target.gguf");
    let draft = dir.join("draft.gguf");
    model::testkit::mini_minicpm5_model(&target);
    model::testkit::mini_dspark_model(&draft);
    let open = || {
        let engine = OxeEngine::open_cache(
            &target,
            Some(&draft),
            &[0],
            None,
            8,
            256,
            7,
            Some(dir.join("cache")),
        )
        .unwrap();
        let mut w = Worker::new(engine, 4);
        w.ubatch = 8;
        w.mtp_sampled = true;
        w.trace_logits = Some(Vec::new());
        w
    };
    let prompt = [1, 7, 13, 19, 23, 31, 41, 11];
    let tok = synthetic_tokenizer();
    let mut w = open();
    let mut serial = open();
    serial.mtp_sampled = false;
    let mut p = GenParams {
        n_predict: 9,
        n_probs: 4,
        cache_prompt: false,
        sampling: SamplingParams {
            temperature: 0.85,
            top_k: 9,
            top_p: 0.82,
            min_p: 0.1,
            seed: 17,
            repetition_penalty: 1.0,
            frequency_penalty: 0.5,
            presence_penalty: 0.4,
            logit_bias: vec![(39, 1.25)],
        },
        ..Default::default()
    };
    let want = serial.generate(&tok, &prompt, &p, &mut |_| true).unwrap();
    let got = w.generate(&tok, &prompt, &p, &mut |_| true).unwrap();
    assert!(w.engine.sampled_tree_steps > 0);
    assert_eq!(got.tokens.len(), 9);
    assert_eq!(got.tokens, want.tokens);
    assert_eq!(w.trace_logits, serial.trace_logits);
    let state = |engine: &OxeEngine| {
        let mut bytes = Vec::new();
        engine.eng.write_state(&mut bytes).unwrap();
        bytes
    };
    assert!(state(&w.engine) == state(&serial.engine));
    assert_eq!(got.probs.len(), 9);
    for (a, b) in got.probs.iter().zip(&want.probs) {
        assert_eq!(a.prob.to_bits(), b.prob.to_bits());
        assert_eq!(a.top.len(), 4);
        for (l, r) in a.top.iter().zip(&b.top) {
            assert_eq!((l.id, l.prob.to_bits()), (r.id, r.prob.to_bits()));
        }
    }

    // Probe the actual draft for an anchor, then force its first child
    // through the request sampler. Every early exit below has KV to rewind.
    let mut probe = open();
    probe.engine.prefill(&prompt).unwrap();
    let anchor = 42;
    let (out, verified) = probe
        .engine
        .decode_sampled_tree(anchor, true, &mut |_, _, d| d.unwrap_or(7))
        .unwrap()
        .unwrap();
    assert!(out.len() > 1);
    let child = out[0];
    // Replay the actual point proposal and root logits with fresh Leviathan
    // draws. Check every marginal, including target mass outside the draft.
    let params = SamplingParams {
        temperature: 1.2,
        top_k: 7,
        top_p: 0.95,
        min_p: 0.02,
        ..Default::default()
    };
    let expected = crate::sampling::sample_distribution(&verified[0], &params);
    assert!(expected.len() >= 2);
    let mut sampler = crate::sampling::Sampler::new(params);
    let mut counts = vec![0; verified[0].len()];
    for _ in 0..50_000 {
        counts[sampler.tree_draw(&verified[0], Some(child)) as usize] += 1;
    }
    for (id, prob) in expected {
        let count = std::mem::take(&mut counts[id as usize]);
        assert!((f64::from(count) / 50_000. - prob).abs() < 0.015);
    }
    assert_eq!(counts.iter().sum::<i32>(), 0);

    p.sampling.logit_bias = vec![(anchor, 100.)];
    if child != anchor {
        p.sampling.logit_bias.push((child, 80.));
        p.sampling.presence_penalty = 100.;
    }
    p.n_predict = 2;
    let limited = w.generate(&tok, &prompt, &p, &mut |_| true).unwrap();
    assert_eq!(limited.tokens, [anchor, child]);
    assert!(limited.timings.draft_n_accepted > 0);
    assert_eq!(w.engine.n_past(), prompt.len() + 1);
    p.stop = vec![limited.text.clone()];
    p.n_predict = 8;
    let stopped = w.generate(&tok, &prompt, &p, &mut |_| true).unwrap();
    assert_eq!(stopped.stop, StopType::Word);
    assert!(stopped.text.is_empty());
    assert_eq!(w.engine.n_past(), prompt.len() + 1);
    p.stop.clear();
    assert!(matches!(
        w.generate(&tok, &prompt, &p, &mut |part| part.n_decoded < 2),
        Err(GenError::Cancelled)
    ));
    assert_eq!(w.engine.n_past(), prompt.len() + 1);
    assert_eq!(w.engine.n_past(), w.cache.tokens.len());

    let before = w.engine.sampled_tree_steps;
    let cfg = Config {
        model_name: "mini".into(),
        fast_alias: None,
        model_path: target.display().to_string(),
        chat_opts: Default::default(),
        fingerprint: "tree-test".into(),
        slots: true,
        idle_reprefill: false,
        engine_status: None,
    };
    let state = Arc::new(State::new(cfg, tok, w).unwrap());
    let body = json!({"prompt":prompt,"temperature":0.8,"max_tokens":5,"logprobs":3,"seed":42});
    let Reply::Json(status, response) = handle(
        state.clone(),
        "POST",
        "/v1/completions",
        "",
        &serde_json::to_vec(&body).unwrap(),
    )
    .await
    else {
        panic!("expected JSON")
    };
    assert_eq!(status, 200, "{response}");
    assert_eq!(response["usage"]["completion_tokens"], 5);
    assert_eq!(
        response["choices"][0]["logprobs"]["token_logprobs"]
            .as_array()
            .unwrap()
            .len(),
        5
    );
    assert!(state.worker.lock().unwrap().engine.sampled_tree_steps > before);
    // The same HTTP request with speculation disabled must reproduce every
    // seeded logprob and leave the dispatch count unchanged.
    let steps = state.worker.lock().unwrap().engine.sampled_tree_steps;
    let mut plain = body;
    plain["speculative"] = json!(false);
    let Reply::Json(200, baseline) = handle(
        state.clone(),
        "POST",
        "/v1/completions",
        "",
        &serde_json::to_vec(&plain).unwrap(),
    )
    .await
    else {
        panic!("expected plain completion")
    };
    assert_eq!(response["choices"], baseline["choices"]);
    assert_eq!(
        state.worker.lock().unwrap().engine.sampled_tree_steps,
        steps
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn strict_horizon_multi_turn_logits_and_counts() {
    let dir = std::env::temp_dir().join(format!("oxe-horizon-turns-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let target = dir.join("target.gguf");
    let draft = dir.join("draft.gguf");
    model::testkit::mini_minicpm5_model(&target);
    model::testkit::mini_dspark_model(&draft);
    let tok = synthetic_tokenizer();
    let run = |depth| {
        let mut engine = OxeEngine::open_cache(
            &target,
            Some(&draft),
            &[0],
            None,
            8,
            256,
            7,
            Some(dir.join("cache")),
        )
        .unwrap();
        let driver = engine.dspark.as_mut().unwrap();
        driver.horizon = true;
        driver.tree_enabled = true;
        driver.episodic.set_enabled(true);
        let mut w = Worker::new(engine, 4);
        w.ubatch = 8;
        w.trace_logits = Some(Vec::new());
        let p = GenParams {
            n_predict: 12,
            n_probs: 4,
            cache_prompt: true,
            spec_depth: Some(depth),
            sampling: SamplingParams {
                temperature: 0.,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut prompt = vec![1, 7, 13, 19, 23, 31, 41, 11];
        let mut turns = Vec::new();
        for tail in [[3, 7, 11], [3, 7, 15]] {
            prompt.extend(tail);
            let result = w.generate(&tok, &prompt, &p, &mut |_| true).unwrap();
            prompt.extend_from_slice(&result.tokens);
            turns.push((result.tokens, w.engine.n_past()));
        }
        let bits: Vec<_> = w
            .trace_logits
            .take()
            .unwrap()
            .into_iter()
            .flatten()
            .map(f32::to_bits)
            .collect();
        assert!(!bits.is_empty());
        (turns, bits, w.engine.spec_counters())
    };
    let serial = run(0);
    let planned = run(7);
    assert_eq!(planned.0, serial.0);
    assert_eq!(planned.1, serial.1);
    assert_eq!(planned, run(7));
    eprintln!("multi-turn (drafted,accepted) {:?}", planned.2);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn strict_horizon_workspace_rejection() {
    use crate::workspace_sam::{WorkspaceSamKey, WorkspaceSamScope, WorkspaceSamStore};
    let dir = std::env::temp_dir().join(format!("oxe-horizon-copy-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let target = dir.join("target.gguf");
    let draft = dir.join("draft.gguf");
    model::testkit::mini_minicpm5_model(&target);
    model::testkit::mini_dspark_model(&draft);
    let open = |draft| {
        OxeEngine::open_cache(
            &target,
            draft,
            &[0],
            None,
            8,
            256,
            7,
            Some(dir.join("cache")),
        )
        .unwrap()
    };
    let prompt = [1, 7, 13, 19, 23, 31, 41, 11];
    let anchor = 42;
    let mut plain = open(None);
    plain.prefill(&prompt).unwrap();
    let logits = plain.prefill(&[anchor]).unwrap();
    let winner = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32;
    let wrong = (winner + 1) % 64;

    let mut engine = open(Some(&draft));
    let driver = engine.dspark.as_mut().unwrap();
    driver.horizon = true;
    driver.sam_enabled = true;
    driver.episodic.set_enabled(true);
    engine.prefill(&prompt).unwrap();
    let scope = WorkspaceSamScope::new(
        WorkspaceSamKey::new(1, "copy"),
        Arc::new(WorkspaceSamStore::with_limits(true, 2, 512)),
    );
    let mut tail = prompt.to_vec();
    tail.push(anchor);
    let mut history = tail.clone();
    history.push(wrong);
    history.extend(1..30);
    scope.observe_tokens(&history);
    engine.set_sam_scope(Some(scope.clone()));
    let (accepted, rows) = engine.decode_spec(anchor).unwrap().unwrap();
    assert!(accepted.is_empty());
    assert_eq!(rows.len(), 1);
    assert!(rows[0]
        .iter()
        .map(|x| x.to_bits())
        .eq(logits.iter().map(|x| x.to_bits())));
    let driver = engine.dspark.as_ref().unwrap();
    assert_eq!(driver.stats.sam_drafted, 15);
    assert_eq!(driver.sam.tokens(), tail);
    let mut retry = vec![wrong, 1, 2, 3];
    driver.episodic.filter_copy(&prompt, anchor, &mut retry);
    assert!(retry.is_empty());
    assert!(scope.query_tree_branches(&tail, 6, 2, 15).is_empty());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn magic3_signature_argmax_and_state() {
    use crate::workspace_sam::{Lexicon, WorkspaceSamKey, WorkspaceSamScope, WorkspaceSamStore};
    use sha2::{Digest, Sha256};
    let dir = std::env::temp_dir().join(format!("oxe-signature-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let target = dir.join("target.gguf");
    let draft = dir.join("draft.gguf");
    model::testkit::mini_minicpm5_model(&target);
    model::testkit::mini_dspark_model(&draft);
    let open = |d| {
        OxeEngine::open_cache(&target, d, &[0], None, 8, 256, 7, Some(dir.join("cache"))).unwrap()
    };
    let mut serial = open(None);
    let mut spec = open(Some(&draft));
    let driver = spec.dspark.as_mut().unwrap();
    driver.sam_enabled = true;
    driver.tree_enabled = true;
    driver.spec_tree = model::dflash::horizon::TreeMode::On;
    spec.lexicon = Lexicon::build(&synthetic_tokenizer());
    let prompt = [7, 13, 19, 23, 49, 40, 50];
    serial.prefill(&prompt).unwrap();
    spec.prefill(&prompt).unwrap();
    let scope = WorkspaceSamScope::new(
        WorkspaceSamKey::new(7, "signature"),
        Arc::new(WorkspaceSamStore::with_limits(true, 1, 256)),
    );
    let anchor = 41;
    // Construct a matching history for a renamed argument with a wrong second edge.
    let first = serial.decode_argmax(anchor).unwrap();
    let second = serial.decode_argmax(first).unwrap();
    scope.observe_tokens(&[49, 40, 51, 41, first, second ^ 1]);
    assert_eq!(
        scope.fusion_hints(&spec.lexicon, &[49, 40, 50, 41], 15)[0].1,
        [first, second ^ 1]
    );
    spec.set_sam_scope(Some(scope));
    let (accepted, output) = spec.decode_spec_argmax(anchor).unwrap().unwrap();
    assert_eq!(accepted.first(), Some(&first));
    let mut reference = vec![first, second];
    for &token in &accepted[1..] {
        reference.push(serial.decode_argmax(token).unwrap());
    }
    assert_eq!(output, reference);
    let hash =
        |t: &[u32]| Sha256::digest(t.iter().flat_map(|id| id.to_le_bytes()).collect::<Vec<_>>());
    assert_eq!(hash(&output), hash(&reference));
    eprintln!("signature greedy sha={:x}", hash(&output));
    let state = |e: &OxeEngine| {
        let mut bytes = Vec::new();
        e.eng.write_state(&mut bytes).unwrap();
        bytes
    };
    assert!(state(&spec) == state(&serial));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn sampled_partition_hits_preserve_distribution_and_tree_draws() {
    use crate::sampling::{sample_distribution, Sampler};
    // Deliberate ties across partitions. Every partition has unique local scores.
    let full: Vec<_> = (0..512).map(|i| ((i * 71) % 128) as f32 / 16.).collect();
    for k in 8..=64usize {
        let mut screened = full.clone();
        for part in screened.chunks_mut(128) {
            let mut order = part.to_vec();
            order.sort_by(|a, b| b.total_cmp(a));
            for v in part {
                if *v < order[k - 1] {
                    *v = f32::NEG_INFINITY;
                }
            }
        }
        let p = SamplingParams {
            top_k: k as i32,
            seed: 12345,
            ..Default::default()
        };
        assert_eq!(
            sample_distribution(&full, &p),
            sample_distribution(&screened, &p)
        );
        let mut a = Sampler::new(p.clone());
        let mut b = Sampler::new(p);
        for proposal in [None, Some(0), Some(9), Some(110), None] {
            assert_eq!(
                a.tree_draw(&full, proposal),
                b.tree_draw(&screened, proposal)
            );
        }
    }
}
