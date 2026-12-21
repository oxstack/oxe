//! For tsunami runs use strict or fast with seven workers. In parity mode the draft argument is a new logits output file.
//! Use 8f for CPUs 4 through 11 on Snapdragon X Elite. Profile reports mean worker wait in ms per token.
//! Pass target GGUF, DSpark GGUF, worker count and mode. Quality mode checks the active fast layout and strict replay.
//! Run each sample in a fresh process. Decode timing excludes prefill and charges
//! the entire last speculative block, even if it passes the 64-token limit.
//! For head parity set OXE_PLANE_HEAD=on. Audit executes one plain step for tracing.

use model::{
    dflash::{DsparkDriver, DsparkModel},
    engine::{Engine, EngineConfig, EngineOptions, KvType},
};
use std::{
    path::PathBuf,
    time::{Duration, Instant},
};
fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [target, draft, count, mode] = args.as_slice() else {
        return Err("expected TARGET DRAFT WORKERS MODE".into());
    };
    let (target, draft) = (PathBuf::from(target), PathBuf::from(draft));
    let fast_cluster = count == "8f";
    let count = if fast_cluster { "8" } else { count.as_str() };
    let nt = count.parse::<usize>().map_err(|e| e.to_string())?;
    if !(1..=12).contains(&nt)
        || !matches!(
            mode.as_str(),
            "profile" | "att" | "head" | "audit" | "run" | "strict" | "fast" | "parity" | "quality"
        )
    {
        return Err(
            "expected 1–12 workers and profile, att, head, audit, run, strict, fast, quality or parity"
                .into(),
        );
    }
    let tsunami = matches!(
        mode.as_str(),
        "profile" | "strict" | "fast" | "parity" | "quality"
    );
    let cpus = if tsunami && nt == 7 {
        &[4, 1, 5, 2, 6, 3, 7][..]
    } else if nt > 8 {
        &[4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11, 0][..nt]
    } else if fast_cluster {
        &[4, 5, 6, 7, 8, 9, 10, 11]
    } else {
        &[0, 4, 1, 5, 2, 6, 3, 7][..nt]
    };
    let tok = tokenizer::Tokenizer::from_gguf(&target).map_err(|e| e.to_string())?;
    let pool = sched::Pool::new(cpus, Duration::from_micros(100)).map_err(|e| e.to_string())?;
    let n_ctx = if mode == "att" { 4352 } else { 1280 };
    let loaded = model::load::open(&target, nt, n_ctx, &Default::default())?;
    let mut e = Engine::with_options(
        &loaded.plan,
        &loaded.ws,
        EngineConfig {
            n_ctx,
            logits: !matches!(mode.as_str(), "run" | "profile" | "strict" | "fast"),
            trace: false,
            profile: mode == "profile",
        },
        EngineOptions {
            verify_lanes: 16,
            kv_type: Some(KvType::F16),
            ..Default::default()
        },
    )?;
    println!(
        "ready {nt} {:?} cutoff {} vl {}",
        e.kv_type(),
        e.attn_tiled_min_kv(),
        e.verify_lane_kernels()
    );
    println!("dynamic rows {}", e.dynamic_tile_rows());
    let enc = |s: &str| tok.encode(s, true, true);
    let code = enc("<|im_start|>user\nWrite a Python function to compute the first n Fibonacci numbers. Include an example.<|im_end|>\n<|im_start|>assistant\n");
    let code = if tsunami {
        enc("<|im_start|>user\nWrite a Rust function to compute the first n Fibonacci numbers. Include an example.<|im_end|>\n<|im_start|>assistant\n")
    } else {
        code
    };
    let prose = enc("<|im_start|>user\nExplain why sunsets are red and the daytime sky is blue in simple terms.<|im_end|>\n<|im_start|>assistant\n");
    let mut edit = enc("<|im_start|>user\nRewrite the following Python module replacing item with value. Return only code.\n");
    let tail = enc("\n<|im_end|>\n<|im_start|>assistant\n");
    for i in 0..400 {
        edit.extend(enc(&format!(
            "def add_{i}(item):\n    return item + {i}\n\n"
        )));
    }
    edit.truncate(983 - tail.len());
    edit.extend(tail);
    if mode == "quality" {
        use model::engine::FastModeV2Config;
        let prompts = [
            "Explain the color of the sunset in one sentence.",
            "Return only Rust code for fn fib(n: usize) -> Vec<u64> giving the first n Fibonacci numbers starting at zero.",
            "Replace item with value. Return only code.\ndef add_0(item):\n    return item + 0",
        ];
        for request in prompts {
            e.reset();
            e.set_fast_config_v2(FastModeV2Config::strict());
            let prompt = enc(&format!(
                "<|im_start|>user\n{request}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            ));
            let seed = e.prefill(&pool, &prompt, 64).unwrap();
            let snap = e.save_recurrent();
            e.step(&pool, seed);
            let gold = e.logits().to_vec();
            e.restore_recurrent(&snap);
            e.set_fast_config_v2(FastModeV2Config::fast());
            assert_eq!(
                e.oxq3p_active(),
                std::env::var_os("OXE_CPM5_OXQ3P_PATH").is_some()
            );
            let mut out = vec![seed];
            while out.len() < 256 && !tok.is_eog(*out.last().unwrap()) {
                out.push(e.step(&pool, *out.last().unwrap()));
            }
            println!("quality {:?}", tok.decode(&out, true));
            for cfg in [FastModeV2Config::turbo(), FastModeV2Config::strict()] {
                e.set_fast_config_v2(cfg);
                assert!(!e.oxq3p_active());
            }
            e.restore_recurrent(&snap);
            e.step(&pool, seed);
            assert_eq!(gold.len(), loaded.plan.desc.n_vocab);
            assert!(gold
                .iter()
                .zip(e.logits())
                .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
        }
        return Ok(());
    }
    if mode == "parity" {
        use std::io::Write;
        let mut file =
            std::io::BufWriter::new(std::fs::File::create_new(&draft).map_err(|e| e.to_string())?);
        e.prefill(&pool, &code, 64);
        let snap = e.save_recurrent();
        for n in 1..=16 {
            e.restore_recurrent(&snap);
            e.verify(&pool, &edit[..n]);
            for i in 0..n {
                assert_eq!(e.logits_lane(i).len(), loaded.plan.desc.n_vocab);
                for x in e.logits_lane(i) {
                    assert!(x.is_finite());
                    file.write_all(&x.to_le_bytes()).unwrap();
                }
            }
        }
        return file.flush().map_err(|e| e.to_string());
    }
    if mode == "audit" {
        let next = e.step(&pool, code[0]);
        println!("audit {next}");
        return Ok(());
    }
    if mode == "att" {
        // Replay exactly one position with the same K/V prefix. Zero forces
        // fused attention and is a numerical comparison only.
        e.set_attn_fused(false);
        e.set_attn_tiled_min_kv(4096);
        for ctx in [32, 400, 983, 4096] {
            let prompt: Vec<_> = edit.iter().copied().cycle().take(ctx - e.pos()).collect();
            let x = e.prefill(&pool, &prompt, 128).unwrap();
            let snap = e.save_recurrent();
            let mut gold = vec![];
            for round in 0..2 {
                for j in 0..5 {
                    let cut = [4096, 256, 512, 1024, 0][if round == 0 { j } else { 4 - j }];
                    e.set_attn_fused(cut == 0);
                    e.set_attn_fused_min_kv(0, 0);
                    e.set_attn_tiled_min_kv(cut);
                    let mut t = Duration::ZERO;
                    for _ in 0..12 {
                        e.restore_recurrent(&snap);
                        let now = Instant::now();
                        e.step(&pool, x);
                        t += now.elapsed();
                    }
                    if gold.is_empty() {
                        gold = e.logits().to_vec();
                    }
                    assert_eq!(gold.len(), loaded.plan.desc.n_vocab);
                    assert!(e.logits().iter().all(|v| v.is_finite()));
                    let diff = e
                        .logits()
                        .iter()
                        .zip(&gold)
                        .filter(|(x, y)| x.to_bits() != y.to_bits())
                        .count();
                    if cut != 0 {
                        assert_eq!(diff, 0);
                    }
                    println!("att {ctx} {cut} {diff} {:.3}", 12. / t.as_secs_f64());
                }
            }
            e.restore_recurrent(&snap);
            e.set_attn_fused(false);
            e.set_attn_tiled_min_kv(4096);
        }
        return Ok(());
    }
    if mode == "head" {
        if !kernels_sys::plane_head_joint() {
            return Err("head mode requires OXE_PLANE_HEAD=on on Linux ARM64".into());
        }
        e.prefill(&pool, &code, 64);
        let s = e.save_recurrent();
        // Generate reference logits one position at a time with ordinary
        // GEMV, including both unfused attention projections.
        let mask = e.verify_lane_kernels();
        e.set_verify_lane_kernels(0);
        let reference: Vec<_> = edit[..16]
            .iter()
            .map(|&id| {
                e.step(&pool, id);
                e.logits().to_vec()
            })
            .collect();
        e.restore_recurrent(&s);
        e.set_verify_lane_kernels(mask);
        for n in 1..=16 {
            let z = e.verify(&pool, &edit[..n]);
            for (lane, expected) in reference.iter().take(n).enumerate() {
                let actual = e.logits_lane(lane);
                assert_eq!(actual.len(), loaded.plan.desc.n_vocab);
                assert_eq!(expected.len(), loaded.plan.desc.n_vocab);
                assert!(
                    expected
                        .iter()
                        .zip(actual)
                        .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()),
                    "logits differ for width {n}, lane {lane}"
                );
            }
            let top: Vec<_> = (0..n).map(|i| e.gather_argmax_top2(i)).collect();
            e.restore_recurrent(&s);
            let _scope = e.argmax_head_scope();
            let y = e.verify(&pool, &edit[..n]);
            assert_eq!(z[..n], y[..n]);
            for (i, (id, v, w)) in top.iter().enumerate() {
                let r = e.gather_argmax_top2(i);
                assert_eq!(
                    (*id, v.to_bits(), w.to_bits()),
                    (r.0, r.1.to_bits(), r.2.to_bits())
                );
            }
            e.restore_recurrent(&s);
            drop(_scope);
            let mut survival = vec![0.1; n];
            survival[0] = 1.;
            let (full, count) = e.verify_with_survivals(&pool, &edit[..n], None, &survival);
            e.restore_recurrent(&s);
            let _guard = e.argmax_head_scope();
            let (joint, kept) = e.verify_with_survivals(&pool, &edit[..n], None, &survival);
            assert_eq!(count, kept);
            assert_eq!(full[..count], joint[..kept]);
            e.restore_recurrent(&s);
            println!("head {n} ok, {kept} survivors");
        }
        return Ok(());
    }
    let d = &loaded.plan.desc;
    let mut m = DsparkModel::load(&draft, d.n_layer, d.n_embd, d.n_vocab, n_ctx, nt)?;
    m.apply_draft_vocab_from_env(&target)?;
    let depth = m.cfg.max_draft_tokens();
    let mut drv = DsparkDriver::new(&mut e, m, depth)?;
    let mut short = code.clone();
    short.resize(32, 10);
    for (label, p) in [
        ("short", short),
        ("prose", prose),
        ("code", code),
        ("edit", edit),
    ] {
        if mode == "fast" {
            e.set_fast_config_v2(model::engine::FastModeV2Config::strict());
            assert!(!e.oxq3p_active());
        }
        e.reset();
        drv.reset();
        let now = Instant::now();
        let seed = drv.prefill_batched(&e, &pool, &pool, &p, 128);
        let pp = now.elapsed();
        let snap = e.save_recurrent();
        if mode == "fast" {
            e.set_fast_config_v2(model::engine::FastModeV2Config::fast());
            assert_eq!(
                e.oxq3p_active(),
                std::env::var_os("OXE_CPM5_OXQ3P_PATH").is_some()
            );
        }
        let mut x = seed;
        e.reset_profile();
        let mut ids = vec![seed];
        let now = Instant::now();
        for _ in 0..64 {
            x = e.step(&pool, x);
            ids.push(x);
        }
        println!(
            "plain {nt} {label} {} {:.3} {:.3} {:?}",
            p.len(),
            64. / now.elapsed().as_secs_f64(),
            pp.as_secs_f64(),
            ids
        );
        if mode == "profile" {
            let waits: u64 = e.profile_sum().iter().flat_map(|p| p.phase_wait).sum();
            println!(
                "wait {:.6}",
                waits as f64 * 1000.0 / model::engine::tick_hz() as f64 / nt as f64 / 64.
            );
            return Ok(());
        }
        if label == "short" {
            continue;
        }
        for rep in 0..if label == "edit" { 2 } else { 1 } {
            e.restore_recurrent(&snap);
            // Rewind both models to the same 983-token prefix on warm replay.
            if rep > 0 {
                drv.sync(p.len());
            }
            let before = (drv.stats.steps, drv.stats.accepted, drv.stats.drafted);
            let mut out = vec![seed];
            let mut b = vec![];
            let now = Instant::now();
            while out.len() < 65 {
                b.clear();
                drv.step(&e, &pool, *out.last().unwrap(), &mut b);
                assert!(!b.is_empty());
                out.extend(&b);
            }
            println!(
                "spec {nt} {label} {rep} {:.3} {} {}",
                64. / now.elapsed().as_secs_f64(),
                ids == out[..65],
                drv.stats.steps
            );
            if tsunami {
                println!(
                    "passes {} accepted {} drafted {} text {:?}",
                    drv.stats.steps - before.0,
                    drv.stats.accepted - before.1,
                    drv.stats.drafted - before.2,
                    tok.decode(&out[..65], true)
                );
            }
            if mode != "fast" {
                assert_eq!(ids, out[..65]);
            }
        }
        if mode == "fast" && label == "edit" {
            // Charge only the 64 plain steps, as in the initial decode.
            // Replay after both DSpark samples to preserve their ordering.
            e.restore_recurrent(&snap);
            let mut next = seed;
            let now = Instant::now();
            for _ in 0..64 {
                next = e.step(&pool, next);
            }
            println!(
                "plain {nt} warm-edit {} {:.3} final {next}",
                p.len(),
                64. / now.elapsed().as_secs_f64()
            );
        }
    }
    if tsunami {
        println!("memory {:?}", model::load::memory_report());
        if let Ok(s) = std::fs::read_to_string("/proc/self/smaps_rollup") {
            println!("{:?}", s.lines().find(|s| s.starts_with("AnonHugePages")));
        }
    }
    Ok(())
}
