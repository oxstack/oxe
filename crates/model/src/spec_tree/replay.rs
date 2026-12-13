//! Reproducible, model-free replay on held-out Qwen BPE tokens.
//! All heap-backed indexes here are test-only.
use super::*;
use std::{collections::HashMap, hint::black_box, process::Command, time::Instant};
use tokenizer::{gguf_meta::Meta, Tokenizer};

fn corpus() -> Vec<u32> {
    let data = Command::new("gzip")
        .args(["-dc", "../../tests/fixtures/qwen36-tokenizer.json.gz"])
        .output()
        .unwrap();
    assert!(data.status.success());
    let fixture: serde_json::Value = serde_json::from_slice(&data.stdout).unwrap();
    let mut meta = HashMap::new();
    for (k, v) in fixture["tokenizer"].as_object().unwrap() {
        fn convert(v: &serde_json::Value) -> Meta {
            match v {
                serde_json::Value::Array(a) => Meta::Array(a.iter().map(convert).collect()),
                serde_json::Value::String(s) => Meta::Str(s.clone()),
                serde_json::Value::Bool(b) => Meta::Bool(*b),
                _ => Meta::Int(v.as_i64().unwrap()),
            }
        }
        meta.insert(format!("tokenizer.ggml.{k}"), convert(v));
    }
    let src = std::fs::read_to_string("src/engine.rs").unwrap();
    Tokenizer::from_metadata(&meta)
        .unwrap()
        .encode(&src, false, false)
}

fn shared(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

#[test]
#[ignore = "corpus replay and host timing; requires gzip"]
fn held_out_code() {
    let ids = corpus();
    for depth in [7, 15] {
        measure(&ids, depth);
    }
}

fn measure(ids: &[u32], depth: usize) {
    let split = ids.len() * 3 / 4;
    let mut history: HashMap<&[u32], Vec<&[u32]>> = HashMap::new();
    for end in 6..=split - 15 {
        for n in 1..=6 {
            history
                .entry(&ids[end - n..end])
                .or_default()
                .push(&ids[end..end + depth]);
        }
    }
    let mut samples = Vec::new();
    let mut expected = [0.0; 2];
    let mut observed = [0usize; 2];
    let mut next = [split; 2];
    let mut passes = [0usize; 2];
    let mut rows = [0usize; 2];
    let mut entropy = 0.0;
    let end = ids.len() - LANES + 1;
    for pos in split..end {
        let truth = &ids[pos..pos + LANES];
        let continuations = (1..=6)
            .rev()
            .filter_map(|n| history.get(&ids[pos - n..pos]))
            .find(|v| v.len() >= 2)
            .map_or(&[][..], |v| &v[v.len().saturating_sub(32)..]);
        let mut counts = HashMap::<&[u32], usize>::new();
        for &seq in continuations {
            for d in 1..=depth {
                *counts.entry(&seq[..d]).or_default() += 1;
            }
        }
        let denom = continuations.len().max(1) as f64;
        // Best single chain over ALL observed continuations by expected length.
        let mut best = &[][..];
        let mut value = 0;
        for &seq in continuations {
            let score = (1..=depth).map(|d| counts[&seq[..d]]).sum::<usize>();
            if score > value || (score == value && seq < best) {
                best = seq;
                value = score;
            }
        }
        let mut prefixes: Vec<_> = counts.into_iter().collect();
        prefixes.sort_unstable_by_key(|&(s, n)| (std::cmp::Reverse(n), s.len(), s));
        for &(s, n) in &prefixes {
            if s.len() == 1 {
                let p = n as f64 / denom;
                entropy -= p * p.log2();
            }
        }
        let mut c = CandidateTree::root_only(ids[pos - 1]);
        let mut index = HashMap::from([(&[][..], 0)]);
        for &(s, n) in prefixes.iter().take(TREE_DP_MAX_CAND - 1) {
            let i = c
                .push(
                    index[&s[..s.len() - 1]],
                    s[s.len() - 1],
                    (n as f64 / denom) as f32,
                )
                .unwrap();
            index.insert(s, i);
        }
        let t = Tree::pack(&c, LANES, depth).unwrap();
        let replay = |seq: &[u32]| {
            let mut tokens = seq.iter().copied();
            t.walk(|_, _| tokens.next().unwrap_or(u32::MAX))
                .lanes()
                .len()
        };
        expected[0] += value as f64 / denom;
        expected[1] += continuations
            .iter()
            .map(|seq| replay(seq) - 1)
            .sum::<usize>() as f64
            / denom;
        let lengths = [1 + shared(best, truth), replay(truth)];
        for j in 0..2 {
            observed[j] += lengths[j] - 1;
            if pos == next[j] {
                passes[j] += 1;
                rows[j] += [1 + best.len(), t.len][j];
                next[j] += lengths[j];
            }
        }
        if samples.len() < 4096 {
            samples.push((c, truth));
        }
    }
    let n = (end - split) as f64;
    println!(
        "depth={depth} tokens={} anchors={n} entropy={:.5} bits",
        ids.len(),
        entropy / n
    );
    println!(
        "chain/tree expected accepted={:?} held-out accepted={:?} passes={passes:?} rows={rows:?}",
        expected.map(|x| x / n),
        observed.map(|x| x as f64 / n)
    );
    assert!(observed[1] > observed[0] && passes[1] < passes[0]);
    let mut times = [0.; 9];
    for time in &mut times {
        let start = Instant::now();
        for _ in 0..32 {
            for (c, truth) in &samples {
                let tree = Tree::pack(black_box(c), LANES, depth).unwrap();
                let mut iter = truth.iter();
                black_box(tree.walk(|_, _| *iter.next().unwrap()));
            }
        }
        *time = start.elapsed().as_secs_f64() * 1e9 / (samples.len() * 32) as f64;
    }
    times.sort_by(f64::total_cmp);
    println!("median pack + walk {:.1} ns", times[4]);
}
