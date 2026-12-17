//! Strict paired decode. Keep the full-row correctness audit outside timed argmax runs.
use super::OxeEngine;
use crate::engine::{Engine, FastMode};
use crate::sampling::argmax;
use std::path::Path;
use std::time::Instant;

fn dspark(engine: &mut OxeEngine, on: bool) {
    let d = engine.dspark.as_mut().expect("requires DSpark");
    assert!(d.tree_enabled);
    d.horizon = on;
    d.episodic.set_enabled(on);
}

fn paired<E: Engine>(
    e: &mut E,
    configure: fn(&mut E, bool),
    name: &str,
    prompt: &[u32],
    count: usize,
) {
    // Bound the reference to 96 MiB. Each input produces one next-token row.
    assert!(count <= 96 && e.n_vocab() <= 262144);
    assert!(prompt.len() + count + 32 <= e.n_ctx());
    e.set_fast_mode(FastMode::Strict);
    e.reset();
    configure(e, false);
    let mut tokens = vec![argmax(e.prefill(prompt).unwrap())];
    let mut reference = Vec::with_capacity(count);
    for i in 0..count {
        let row = e.decode(tokens[i]).unwrap();
        tokens.push(argmax(row));
        reference.push(row.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    }

    let mut schedule = None;
    // Warm both arms with the parity pass. Reverse the order on the second pair.
    for (audit, on) in [
        (true, false),
        (true, true),
        (false, false),
        (false, true),
        (false, true),
        (false, false),
    ] {
        e.reset();
        configure(e, on);
        assert_eq!(argmax(e.prefill(prompt).unwrap()), tokens[0]);
        let mut pos = 0;
        let mut rounds = Vec::with_capacity(count);
        let mut accepted = 0;
        let start = Instant::now();
        while pos < count {
            let before = e.spec_counters();
            let (extra, winners) = if audit {
                let (extra, rows) = e.decode_spec(tokens[pos]).unwrap().unwrap();
                for (i, row) in rows.iter().take(count - pos).enumerate() {
                    assert!(
                        row.iter()
                            .map(|x| x.to_bits())
                            .eq(reference[pos + i].iter().copied()),
                        "{name} horizon={on} row {}",
                        pos + i
                    );
                }
                (extra, rows.iter().map(|r| argmax(r)).collect::<Vec<_>>())
            } else {
                e.decode_spec_argmax(tokens[pos]).unwrap().unwrap()
            };
            let after = e.spec_counters();
            let drafted = after.0 - before.0;
            assert_eq!(after.1 - before.1, extra.len() as u64);
            assert!(!on || drafted <= 15);
            assert_eq!(winners.len(), extra.len() + 1);
            assert_eq!(extra, winners[..extra.len()]);
            let take = winners.len().min(count - pos);
            assert_eq!(&winners[..take], &tokens[pos + 1..=pos + take]);
            if take < winners.len() {
                e.spec_rewind(take).unwrap();
            }
            pos += take;
            accepted += take - 1;
            assert_eq!(e.n_past(), prompt.len() + pos);
            rounds.push((drafted, extra.len()));
        }
        let elapsed = start.elapsed().as_secs_f64();
        let drafted = rounds.iter().map(|r| r.0).sum::<u64>();
        assert!(drafted > 0);
        if !audit {
            let n = rounds.len() as f64;
            eprintln!("{name} horizon={on} steps={} drafted={drafted} accepted={accepted} accepted/step={:.4} tokens/step={:.4} tok/s={:.3}",
                rounds.len(), accepted as f64/n, count as f64/n, count as f64/elapsed);
            if on {
                if let Some(previous) = schedule.replace(rounds.clone()) {
                    assert_eq!(previous, rounds, "{name} non-repeatable schedule");
                }
            }
        }
    }
}

#[test]
fn horizon_paired_mini() {
    let dir = std::env::temp_dir().join(format!("oxe-horizon-pair-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let target = dir.join("mini.gguf");
    let draft = dir.join("draft.gguf");
    model::testkit::mini_minicpm5_model(&target);
    model::testkit::mini_dspark_model(&draft);
    let mut e = OxeEngine::open_cache(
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
    paired(&mut e, dspark, "mini", &[1, 7, 13, 19, 23, 31, 41, 11], 24);
    drop(e);
    std::fs::remove_dir_all(dir).unwrap();
}

fn live<E: Engine>(e: &mut E, configure: fn(&mut E, bool), target: &Path) {
    let tok = tokenizer::Tokenizer::from_gguf(target).unwrap();
    for (name, text) in [
        ("code", "Write a Rust function to find the longest common prefix of UTF-8 strings. Include unit tests."),
        ("json", "Return a JSON array of twelve weather stations with keys id, city, latitude, longitude and elevation."),
        ("prose", "Explain to a new gardener how soil, shade and rainfall affect the choice of trees for a small yard."),
        ("edit", "Rewrite this function replacing token with target_id. Keep formatting.\nfn find(token: u32, entries: &[u32]) -> Option<usize> {\n    entries.iter().position(|&id| id == token)\n}\n"),
    ] {
        let prompt = tok.encode(&format!("<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"), true,true);
        paired(e,configure,name,&prompt,96);
    }
}

#[test]
#[ignore = "requires MiniCPM5 and DSpark"]
fn horizon_paired_minicpm5() {
    let target = std::env::var("OXE_TEST_MODEL").unwrap();
    let draft = std::env::var("OXE_TEST_DRAFT").unwrap();
    let mut e = OxeEngine::open_cache(
        Path::new(&target),
        Some(Path::new(&draft)),
        &(0..8).collect::<Vec<_>>(),
        None,
        256,
        2048,
        7,
        None,
    )
    .unwrap();
    live(&mut e, dspark, Path::new(&target));
}

#[cfg(feature = "flash")]
#[test]
#[ignore = "requires Qwen4 and DFlash2"]
fn horizon_paired_qwen4() {
    use crate::qwen4_engine::Qwen4Engine;
    let target = std::env::var("OXE_TEST_MODEL").unwrap();
    let draft = std::env::var("OXE_TEST_DRAFT").unwrap();
    let mut e = Qwen4Engine::open_with_dflash(
        Path::new(&target),
        2048,
        8,
        8,
        7,
        &[],
        None,
        None,
        false,
        Some(Path::new(&draft)),
    )
    .unwrap();
    live(&mut e, Qwen4Engine::set_test_horizon, Path::new(&target));
}

/// Audit the active DSpark or DFlash2 policy against plain target steps.
#[test]
#[ignore = "requires OXE_TEST_MODEL and OXE_TEST_DRAFT"]
fn strict_companion_full_row_replay() {
    let target = std::env::var("OXE_TEST_MODEL").unwrap();
    let draft = std::env::var("OXE_TEST_DRAFT").unwrap();
    let (decode, batch) = crate::cpu_pools::default_oxe_cpu_pools();
    let mut e = OxeEngine::open_cache(
        Path::new(&target),
        Some(Path::new(&draft)),
        &decode,
        batch.as_deref(),
        256,
        2048,
        7,
        None,
    )
    .unwrap();
    let tok = tokenizer::Tokenizer::from_gguf(&target).unwrap();
    let prompt = tok.encode("fn gcd(mut a: u64, mut b: u64) -> u64 {\n", false, false);
    e.set_fast_mode(FastMode::Strict);
    let vocab = e.n_vocab();
    assert!(vocab <= 262144);
    let mut token = argmax(e.prefill(&prompt).unwrap());
    let mut reference = Vec::with_capacity(96);
    for _ in 0..96 {
        let row = e.decode(token).unwrap();
        assert_eq!(row.len(), vocab);
        assert!(row.iter().all(|x| x.is_finite()));
        token = argmax(row);
        reference.push(row.to_vec());
    }
    e.reset();
    token = argmax(e.prefill(&prompt).unwrap());
    let mut pos = 0;
    while pos < reference.len() {
        let (extra, rows) = e.decode_spec(token).unwrap().unwrap();
        assert_eq!(rows.len(), extra.len() + 1);
        for row in rows.iter().take(reference.len() - pos) {
            assert!(
                row.iter()
                    .map(|x| x.to_bits())
                    .eq(reference[pos].iter().map(|x| x.to_bits())),
                "row {pos}"
            );
            token = argmax(row);
            pos += 1;
        }
    }
    println!("{pos} rows x {vocab} logits identical");
}
