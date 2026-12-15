use super::super::extent_tree::{Budget, Snapshot, Table};
use super::*;
use crate::sampling::{Sampler, SamplingParams};
use model::spec_tree::Tree;
use std::time::Instant;

fn binding() -> Binding {
    Binding {
        epoch: 3,
        tokenizer: 5,
        neural: Source::DFlash2,
        checkpoint: 11,
        vocab: 1024,
    }
}
fn routes(label: u8) -> Routes {
    std::array::from_fn(|l| std::array::from_fn(|i| label * 32 + (l * 8 + i) as u8))
}
fn new(mode: Mode) -> Repair {
    Repair::new(binding(), mode, 1 << 20).unwrap()
}
fn teach(r: &mut Repair, suffix: Suffix, failed: u32, truth: &[u32], sig: Routes) {
    r.observe(suffix, Some(failed), truth[0], Some(sig), 3);
    for &t in truth {
        r.observe([0, 0, t], None, 0, Some(sig), 3);
    }
    r.close();
}
#[test]
fn causal_and_bounded() {
    assert!(Repair::new(binding(), Mode::Both, 524287).is_none());
    let mut r = new(Mode::Both);
    let suffix = [1, 2, 3];
    let b = binding();
    r.observe(suffix, Some(4), 5, Some(routes(0)), 3);
    r.close();
    assert!(r.propose(b, suffix, 4).is_none());
    r.observe(suffix, Some(4), 5, Some(routes(0)), 3);
    r.observe([1, 2, 6], None, 0, Some(routes(0)), 3);
    r.close();
    assert!(r.propose(b, suffix, 4).is_none());
    teach(&mut r, suffix, 4, &[5, 6, 7], routes(0));
    teach(&mut r, suffix, 4, &[8, 9], routes(1));
    let mut noisy = routes(0);
    noisy[0].rotate_right(1);
    noisy[3] = routes(1)[3];
    r.frontier = Some(noisy);
    assert_eq!(r.propose(b, suffix, 4).unwrap().0, [5, 6, 7]);
    assert!(r.propose(b, suffix, 9).is_none());
    assert!(r.propose(Binding { epoch: 4, ..b }, suffix, 4).is_none());
    assert!(r
        .propose(Binding { checkpoint: 4, ..b }, suffix, 4)
        .is_none());
    r.observe(suffix, Some(4), 7, Some(routes(1)), 4);
    assert_eq!(r.frontier, Some(noisy));
    let collision = (4..1024)
        .map(|i| [1, 2, i])
        .find(|&s| r.key(s, 4) % 64 == r.key(suffix, 4) % 64)
        .unwrap();
    assert!(r.propose(b, collision, 4).is_none());
    for _ in 0..WAYS {
        teach(&mut r, collision, 4, &[9; 20], routes(0));
    }
    assert!(r.propose(b, suffix, 4).is_none());
    assert_eq!(r.propose(b, collision, 4).unwrap().0.len(), 16);
    assert_eq!(r.records.capacity(), 4096);
    r.observe(suffix, Some(1), 2, Some([[0; 8]; 4]), 3);
    assert!(r.frontier.is_none());
}

#[test]
fn committed_path_only_and_miss_identity() {
    let mut r = new(Mode::Both);
    let b = binding();
    let mut sig = [None; 16];
    sig[0] = Some(routes(0));
    sig[1] = Some(routes(1));
    sig[2] = Some(routes(2));
    r.record_commit(1, &[1], &[2], &[-1], &[0], &[3], &sig);
    r.record_commit(2, &[1, 2], &[3, 4, 5], &[-1, 0, 0], &[0, 2], &[5, 7], &sig);
    r.close();
    assert_eq!(r.frontier, Some(routes(2)));
    assert_eq!(r.learned, 1);
    let mut t = Trie::new(b, &[1, 2], 3).unwrap();
    t.chain(b, Source::Sam, &[4], 0.55);
    let key = t.trace_key();
    r.graft(&mut t, 4, 4, false);
    assert_eq!(t.trace_key(), key);
    r.frontier = sig[0];
    r.graft(&mut t, 4, 4, true);
    r.graft(&mut t, 4, 3, false);
    assert_eq!(t.trace_key(), key);
    r.graft(&mut t, 4, 4, false);
    assert_eq!(t.nodes[2].token, 5);
    assert_eq!(t.nodes[2].sources, Source::History.bit());
    r.record_commit(2, &[1, 2], &[3], &[-1], &[0], &[4], &sig);
    assert!(r.propose(b, [1, 2, 3], 4).is_none());
}

#[test]
fn delayed_bonus_through_planner() {
    let b = binding();
    let mut r = new(Mode::Both);
    let sig = [Some(routes(0)); 16];
    let mut trie = Trie::new(b, &[1, 2], 3).unwrap();
    trie.chain(b, Source::DFlash2, &[4], 0.1);
    // Full rejection at the root. The winner is still only a bonus.
    r.record_commit(1, &[1], &[2], &[-1], &[0], &[3], &sig);
    r.record_commit(2, &[1, 2], &[3, 4], &[-1, 0], &[0], &[5], &sig);
    r.graft(&mut trie, 4, 3, false);
    assert_eq!(r.hits, 0);
    // Only the committed path of the following round supplies the
    // continuation. End the span on a different failed proposal.
    r.record_commit(
        3,
        &[2, 3],
        &[5, 6, 1, 2, 7],
        &[-1, 0, 1, 2, 3],
        &[0, 1, 2, 3],
        &[6, 1, 2, 3],
        &sig,
    );
    r.graft(&mut trie, 4, 7, false);
    assert_eq!(r.hits, 1);
    assert_eq!(schedule(&trie, 4).tokens(), [3, 5, 6, 1]);
    // Cancellation, malformed paths and stale offsets fail closed.
    r.record_commit(7, &[1, 2], &[3], &[-1], &[-1], &[4], &sig);
    assert!(r.propose(b, [1, 2, 3], 4).is_none());
}

fn schedule(trie: &Trie, width: usize) -> Tree {
    let b = trie.binding;
    Table::new(b)
        .plan(
            false,
            trie,
            &Snapshot {
                epoch: b.epoch,
                ready: Box::default(),
                bytes_ms: 0.,
                ops_ms: 0.,
                overlap_ms: 0.,
            },
            Budget {
                rows: width,
                outputs: 16,
                stops: &[],
                draft_ms: 0.,
                planner_ms: 0.,
            },
            1,
            |n, _| 40. + 0.1 * n as f64,
            false,
        )
        .unwrap()
        .pack(trie)
        .unwrap()
}

#[test]
fn strict_tree_all_cuts() {
    // An independent recurrent target. Only selected states may advance.
    fn step(state: u32, id: u32) -> (u32, [f32; 12]) {
        let s = state.wrapping_mul(13).wrapping_add(id);
        let mut row = [-2.; 12];
        row[0] = -0.;
        row[1] = 0.;
        row[2 + s as usize % 8] = 3.;
        (s, row)
    }
    for temperature in [0., 0.85] {
        for width in 1..=16 {
            for cut in 1..=width {
                let params = SamplingParams {
                    temperature,
                    seed: 19,
                    top_k: 7,
                    frequency_penalty: 0.3,
                    ..Default::default()
                };
                let mut reference = Sampler::new(params.clone());
                let mut actual = Sampler::new(params);
                let mut ids = vec![3u32];
                let mut rows = Vec::new();
                let mut state = 0;
                for i in 0..=width {
                    let (s, row) = step(state, ids[i]);
                    state = s;
                    let tok = reference.sample(&row);
                    reference.accept(tok);
                    ids.push(tok);
                    rows.push((s, row.map(f32::to_bits)));
                }
                let mut r = new(Mode::Both);
                let mut learned = ids[1..=width].to_vec();
                learned[cut - 1] = 11;
                teach(&mut r, [1, 2, 3], 10, &learned, routes(0));
                let mut t = Trie::new(binding(), &[1, 2], 3).unwrap();
                t.chain(binding(), Source::DFlash2, &[10], 0.01);
                r.end = Some(2);
                r.graft(&mut t, 10, 2, temperature > 0.);
                if temperature > 0. {
                    assert_eq!(r.hits, 0);
                    // Existing target-only sampled tree may still reuse branches.
                    t.chain(binding(), Source::Sam, &learned, 0.99);
                }
                let tree = schedule(&t, width);
                assert_eq!(tree.tokens().len(), width);
                let mut states = Vec::new();
                for (i, &tok) in tree.tokens().iter().enumerate() {
                    let prev = if i == 0 {
                        0
                    } else {
                        let (s, _) = states[tree.parents()[i] as usize];
                        s
                    };
                    states.push(step(prev, tok));
                }
                let path = tree.walk(|lane, point| actual.tree_draw(&states[lane].1, point));
                assert_eq!(path.output(), &ids[1..=cut]);
                for (i, &lane) in path.lanes().iter().enumerate() {
                    let (s, row) = states[lane];
                    assert_eq!((s, row.map(f32::to_bits)), rows[i]);
                }
                let mut s = states[*path.lanes().last().unwrap()].0;
                for i in cut..=width {
                    let (next, row) = step(s, ids[i]);
                    s = next;
                    assert_eq!((s, row.map(f32::to_bits)), rows[i]);
                    assert_eq!(actual.tree_draw(&row, None), ids[i + 1]);
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn target_weights_rows_kv_and_continuation() {
    use model::{
        engine::{Engine, EngineConfig, EngineOptions},
        weights::LoadOptions,
    };
    #[cfg(not(target_os = "macos"))]
    assert!(std::arch::is_aarch64_feature_detected!("i8mm"));
    assert!(std::arch::is_aarch64_feature_detected!("dotprod"));
    let dir = std::env::temp_dir().join(format!("oxe-repair-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let file = dir.join("target.gguf");
    model::testkit::mini_minicpm5_model(&file);
    let load = LoadOptions {
        threads: 1,
        cache_dir: Some(dir.join("cache")),
        progress: false,
        ..Default::default()
    };
    let loaded = model::load::open(&file, 1, 256, &load).unwrap();
    let pool = sched::Pool::new(&[0], std::time::Duration::from_micros(50)).unwrap();
    let cfg = EngineConfig {
        n_ctx: 256,
        logits: true,
        trace: false,
        profile: false,
    };
    let plain = Engine::new(&loaded.plan, &loaded.ws, cfg.clone()).unwrap();
    let fork = Engine::with_options(
        &loaded.plan,
        &loaded.ws,
        cfg,
        EngineOptions {
            verify_lanes: 16,
            ..Default::default()
        },
    )
    .unwrap();
    let b = Binding {
        neural: Source::DSpark,
        vocab: loaded.plan.desc.n_vocab,
        ..binding()
    };
    let prompt = [1, 7, 13, 19, 23, 31, 41, 11];
    let bits = |row: &[f32]| row.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let kv = |e: &Engine| {
        let mut out = Vec::new();
        e.write_kv_rows(0, e.pos(), &mut out).unwrap();
        out
    };
    for temperature in [0., 0.8] {
        let params = SamplingParams {
            temperature,
            seed: 17,
            top_k: 9,
            frequency_penalty: 0.5,
            ..Default::default()
        };
        let mut sampler = Sampler::new(params.clone());
        plain.reset();
        plain.prefill(&pool, &prompt, 8).unwrap();
        let mut ids = vec![sampler.sample(plain.logits())];
        let mut rows = Vec::new();
        let mut states = Vec::new();
        for i in 0..17 {
            sampler.accept(ids[i]);
            plain.step(&pool, ids[i]);
            rows.push(bits(plain.logits()));
            states.push(kv(&plain));
            ids.push(sampler.sample(plain.logits()));
        }
        // Deliberately wrong historical correction. The test never trains
        // the table on the reference answers it is about to verify.
        let mut r = Repair::new(b, Mode::Both, 1 << 20).unwrap();
        teach(&mut r, [41, 11, ids[0]], 1, &[2, 3, 4, 5], routes(0));
        r.end = Some(prompt.len() as u32);
        for width in 1..=16 {
            let mut t = Trie::new(b, &prompt, ids[0]).unwrap();
            t.chain(b, Source::DSpark, &[1; 15], 0.65);
            r.graft(&mut t, 1, prompt.len(), temperature > 0.);
            let tree = schedule(&t, width);
            fork.reset();
            fork.prefill(&pool, &prompt, 8).unwrap();
            let mut draw = Sampler::new(params.clone());
            assert_eq!(draw.tree_draw(fork.logits(), None), ids[0]);
            fork.verify_tree(&pool, tree.tokens(), tree.parents());
            let path = tree.walk(|lane, p| draw.tree_draw(fork.logits_lane(lane), p));
            let n = path.lanes().len();
            assert_eq!(path.output(), &ids[1..=n]);
            for (j, &lane) in path.lanes().iter().enumerate() {
                assert_eq!(bits(fork.logits_lane(lane)), rows[j]);
            }
            fork.commit_tree(path.lanes());
            assert_eq!(kv(&fork), states[n - 1]);
            fork.step(&pool, ids[n]);
            assert_eq!(bits(fork.logits()), rows[n]);
            assert_eq!(draw.sample(fork.logits()), ids[n + 1]);
        }
        assert_eq!(r.hits, if temperature == 0. { 16 } else { 0 });
    }
    std::fs::remove_dir_all(dir).unwrap();
}

// Version 1 deterministic out-of-time fixture. Two independent suffixes,
// each with the balanced latent contexts from paths.py. One delayed update
// after scoring each event. Payload is a synthetic fixed expert union.
#[test]
fn causal_replay() {
    for noise in [0, 25, 50] {
        for (name, mode) in [
            ("suffix", Mode::Suffix),
            ("routes", Mode::Routes),
            ("both", Mode::Both),
        ] {
            let mut r = new(mode);
            let mut seed = 7u32;
            let mut next = || {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed
            };
            let mut times = Vec::with_capacity(2048);
            let mut correct = 0;
            for i in 0..2112 {
                let context = next() % 2;
                let id = next() % 2;
                let suffix = [1, 2, 3 + id];
                let label = context ^ u32::from(next() % 100 < noise);
                let signature = routes(label as u8);
                let truth = [20 + id * 2 + context, 30, 31, 32, 33, 34, 35];
                let start = Instant::now();
                r.frontier = Some(signature);
                let hit = r
                    .propose(binding(), suffix, 9)
                    .is_some_and(|(ids, _)| ids == truth);
                teach(&mut r, suffix, 9, &truth, signature);
                if i >= 64 {
                    times.push(start.elapsed().as_nanos());
                    correct += usize::from(hit);
                }
            }
            times.sort_unstable();
            println!(
                "B1 {}",
                serde_json::json!({"version":1,"mode":name,"noise":noise,"correct":correct,"events":times.len(),"p95_ns":times[times.len()*95/100]})
            );
            if noise == 0 && mode == Mode::Both {
                assert_eq!(correct, times.len());
            }
            if noise == 50 {
                assert!(correct < 1200);
            }
        }
    }
}

#[test]
fn repaired_horizon_uses_only_committed_routes() {
    let mut r = new(Mode::Both);
    let sig = [Some(routes(0)); 16];
    r.record_commit(1, &[1], &[2], &[-1], &[0], &[3], &sig);
    r.record_commit(
        2,
        &[1, 2],
        &[3, 4, 5, 6, 7],
        &[-1, 0, 0, 2, 3],
        &[0, 2, 3],
        &[5, 6, 8],
        &sig,
    );
    let mut c = model::dflash::CandidateTree::root_only(3);
    c.push(0, 4, 0.99);
    c.push(1, 7, 0.98);
    r.augment(&mut c, &[1, 2], 5, 16);
    let t = model::dflash::horizon::select(&c, 16);
    assert_eq!(&t.tokens[..t.len], &[3, 5, 6]);
    assert_eq!(r.hits, 1);
}

#[test]
fn predecessor_routes_retrieve_an_open_committed_span() {
    let mut r = new(Mode::Both);
    let mut sig = [Some(routes(0)); 16];
    r.record_commit(1, &[1], &[2], &[-1], &[0], &[3], &sig);
    sig[0] = Some(routes(1));
    r.record_commit(2, &[1, 2], &[3, 4], &[-1, 0], &[0], &[5], &sig);
    assert!(r.propose(binding(), [1, 2, 3], 4).is_none());
    sig[1] = Some(routes(2));
    sig[2] = Some(routes(3));
    r.record_commit(
        3,
        &[2, 3],
        &[5, 6, 1, 2],
        &[-1, 0, 1, 2],
        &[0, 1, 2, 3],
        &[6, 1, 2, 3],
        &sig,
    );
    assert_eq!(r.learned, 0);
    assert_eq!(r.propose(binding(), [1, 2, 3], 4).unwrap().0, &[5, 6, 1, 2]);
}
