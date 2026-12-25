//! Real-weight replay and ABBA driver for the opt-in MiniCPM5 target.
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() {}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() -> Result<(), String> {
    use model::engine::{Engine, EngineConfig, EngineOptions, KvType};
    use std::{path::PathBuf, time::Duration};
    let mut args = std::env::args_os().skip(1).peekable();
    let target = PathBuf::from(args.next().ok_or("expected GGUF")?);
    let pool = sched::Pool::new(&[7, 6, 5, 4, 3, 2, 1, 0], Duration::from_micros(50))
        .map_err(|e| e.to_string())?;
    let long = args.peek().is_some_and(|a| a == "--long");
    let ctx = if long { 8448 } else { 4352 };
    let model = model::load::open(&target, 8, ctx, &Default::default())?;
    let make = || {
        Engine::with_options(
            &model.plan,
            &model.ws,
            EngineConfig {
                n_ctx: ctx,
                logits: true,
                trace: false,
                profile: false,
            },
            EngineOptions {
                verify_lanes: 16,
                kv_type: Some(KvType::F16),
                ..Default::default()
            },
        )
    };
    let mut eng = make()?;
    let chain = args.peek().is_some_and(|arg| arg == "--chain");
    if !chain && !long {
        eng.set_hidden_tap(&[1, 7, 13, 19, 25]);
    }
    oxe_metal::moe::attach(&mut eng)?;
    assert_ne!(
        eng.state_layout(),
        make()?.state_layout(),
        "enable Metal decode"
    );
    let ids: Vec<_> = (1..=16).map(|i| i * 731).collect();
    unsafe extern "C" {
        fn oxe_mlx_allocated_bytes() -> usize;
    }
    // SAFETY: process-wide read-only Metal counter with no arguments.
    let allocated = || unsafe { oxe_mlx_allocated_bytes() };
    if long {
        use sha2::{Digest, Sha256};
        for n in [4096, 8192, 8192, 4096] {
            eng.reset();
            let input: Vec<_> = (0..n).map(|i| ids[i % 16]).collect();
            let before = allocated();
            let start = std::time::Instant::now();
            let token = oxe_metal::resident_prompt(&mut eng, &input)
                .ok_or("long resident prefill unavailable")?;
            let ms = start.elapsed().as_secs_f64() * 1000.;
            let mut hash = Sha256::new();
            for v in eng.logits() {
                assert!(v.is_finite());
                hash.update(v.to_le_bytes());
            }
            eng.write_state(&mut hash).unwrap();
            println!(
                "rows={n} token={token} ms={ms:.3} bytes={} sha256={:x}",
                allocated() as i64 - before as i64,
                hash.finalize()
            );
        }
        return Ok(());
    }
    if chain {
        eng.mini_chain(ids[0], 8, &[])?.ok_or("chain unavailable")?;
        let baseline = allocated();
        for &seed in &ids[1..=5] {
            let mut reference = None;
            for width in [1, 8, 8, 1] {
                eng.reset();
                let mut winners = Vec::with_capacity(64);
                let now = std::time::Instant::now();
                while winners.len() < 64 {
                    let token = winners.last().copied().unwrap_or(seed);
                    if width == 1 {
                        let _head = eng.argmax_head_scope();
                        winners.push(eng.step(&pool, token));
                    } else {
                        winners.extend(
                            eng.mini_chain(token, width, &[])?
                                .ok_or("chain unavailable")?,
                        );
                    }
                }
                let ms = now.elapsed().as_secs_f64() * 1000.;
                let mut state = vec![];
                eng.write_state(&mut state).unwrap();
                if let Some((tokens, kv)) = &reference {
                    assert_eq!(&winners, tokens);
                    assert!(&state == kv);
                } else {
                    reference = Some((winners, state));
                }
                assert_eq!(baseline, allocated());
                println!("seed={seed} width={width} ms={ms:.3} growth=0");
            }
            let (tokens, _) = reference.unwrap();
            eng.reset();
            assert_eq!(
                eng.mini_chain(seed, 8, &[tokens[0]])?
                    .ok_or("chain unavailable")?,
                tokens[..1]
            );
            assert_eq!(eng.pos(), 1);
            assert_eq!(
                eng.mini_chain(tokens[0], 8, &[])?
                    .ok_or("chain unavailable")?,
                tokens[1..9]
            );
            eng.commit(2);
            assert_eq!(
                eng.mini_chain(tokens[2], 8, &[])?
                    .ok_or("chain unavailable")?,
                tokens[3..11]
            );
        }
        return Ok(());
    }
    // Replay generated continuations at every verify width. Keep only
    // one sequence of full logits live and compare the committed KV too.
    if args.peek().is_some_and(|arg| arg == "--strict-widths") {
        use sha2::{Digest, Sha256};
        let mut hash = Sha256::new();
        for &seed in &ids[1..=5] {
            eng.reset();
            let mut token = seed;
            let mut tokens = vec![];
            let mut plain = vec![];
            for _ in 0..64 {
                tokens.push(token);
                token = eng.step(&pool, token);
                hash.update(token.to_le_bytes());
                plain.push((token, eng.logits().to_vec()));
            }
            let mut reference = vec![];
            eng.write_state(&mut reference).unwrap();
            for width in 1..=16 {
                eng.reset();
                for (block, input) in tokens.chunks(width).enumerate() {
                    let winners = eng.verify(&pool, input);
                    for (lane, &actual) in winners[..input.len()].iter().enumerate() {
                        let (winner, row) = &plain[block * width + lane];
                        assert_eq!(actual, *winner);
                        assert_eq!(row.len(), eng.logits_lane(lane).len());
                        assert!(eng
                            .logits_lane(lane)
                            .iter()
                            .zip(row)
                            .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
                    }
                    eng.commit(input.len());
                }
                let mut replay = vec![];
                eng.write_state(&mut replay).unwrap();
                assert!(replay == reference);
            }
        }
        println!(
            "widths 1..=16 each 320/320 logits and KV {:x}",
            hash.finalize()
        );
        return Ok(());
    }
    if args.peek().is_some_and(|arg| arg == "--copy-abba") {
        use model::{dflash::SuffixAutomaton, engine::FastModeV2Config};
        use std::time::Instant;
        let tok = tokenizer::Tokenizer::from_gguf(&target).map_err(|e| e.to_string())?;
        assert!(!matches!(
            std::env::var("OXE_MINI_METAL_VERIFY").as_deref(),
            Ok("off" | "0")
        ));
        let source = (0..32)
            .map(|i| format!("fn offset_{i}(x: i32) -> i32 {{ x + {i} }}\n"))
            .collect::<String>();
        let mut prefix = tok.encode(
            &format!("Refactor to use checked addition.\n{source}"),
            true,
            true,
        );
        prefix.truncate(512);
        assert_eq!(prefix.len(), 512);
        for block in prefix.chunks(16) {
            eng.verify(&pool, block);
            eng.commit(block.len());
        }
        let mut anchor = Vec::new();
        eng.write_state(&mut anchor).map_err(|e| e.to_string())?;
        let cases = [
            ("warm", "\nRewrite offset_7."),
            (
                "copy",
                concat!(
                    "\nCopy the original functions verbatim.\n",
                    "fn offset_0(x: i32) -> i32 { x + 0 }\nfn offset_1"
                ),
            ),
        ];
        for (label, tail) in cases {
            let suffix = tok.encode(tail, false, true);
            let mut strict = None;
            for (mode, cfg) in [
                ("strict", FastModeV2Config::strict()),
                ("fast", FastModeV2Config::fast()),
                ("turbo", FastModeV2Config::turbo()),
                ("replay", FastModeV2Config::strict()),
            ] {
                let mut reference = None;
                for width in [1, 16, 16, 1] {
                    eng.set_fast_config_v2(FastModeV2Config::strict());
                    eng.reset();
                    eng.read_state(&mut anchor.as_slice(), prefix.len())
                        .map_err(|e| e.to_string())?;
                    let mut token = 0;
                    for block in suffix.chunks(16) {
                        token = eng.verify(&pool, block)[block.len() - 1];
                        eng.commit(block.len());
                    }
                    eng.set_fast_config_v2(cfg);
                    let mut sam = SuffixAutomaton::new();
                    sam.extend_slice(&prefix);
                    sam.extend_slice(&suffix);
                    let mut out = Vec::with_capacity(64);
                    let mut draft = Vec::with_capacity(15);
                    let mut block = [0; 16];
                    let (mut calls, mut proposed, mut full) = (0, 0, 0);
                    let before = allocated();
                    let start = Instant::now();
                    while out.len() < 64 {
                        let cap = width.min(64 - out.len());
                        block[0] = token;
                        let n = if cap >= 5
                            && sam.try_draft(
                                token,
                                if mode == "turbo" { 4 } else { 6 },
                                4,
                                cap - 1,
                                &mut draft,
                            ) {
                            block[1..=draft.len()].copy_from_slice(&draft);
                            draft.len() + 1
                        } else {
                            1
                        };
                        let (winners, active) = eng.verify_copy(&pool, &block[..n], &[1.; 16][..n]);
                        assert_eq!(active, n);
                        let keep = 1 + winners
                            .iter()
                            .zip(&block[1..n])
                            .take_while(|(a, b)| a == b)
                            .count();
                        eng.commit(keep);
                        sam.extend_slice(&block[..keep]);
                        out.extend_from_slice(&winners[..keep]);
                        token = winners[keep - 1];
                        calls += 1;
                        proposed += n - 1;
                        full += usize::from(n == 16);
                    }
                    let ms = start.elapsed().as_secs_f64() * 1000.;
                    assert_eq!(before, allocated());
                    assert!(eng.mini_metal_active());
                    let mut state = Vec::new();
                    eng.write_state(&mut state).map_err(|e| e.to_string())?;
                    println!("{label} {mode} M={width} ms={ms:.3} calls={calls} proposed={proposed} full={full} growth=0 {:?}",tok.decode(&out,true));
                    if mode == "strict" && width == 1 {
                        strict = Some((out.clone(), state.clone()));
                    }
                    if mode == "replay" {
                        let (ids, kv) = strict.as_ref().unwrap();
                        assert_eq!(ids, &out);
                        assert!(*kv == state);
                    }
                    if let Some((ids, kv)) = &reference {
                        assert_eq!(ids, &out);
                        assert!(*kv == state);
                    } else {
                        reference = Some((out, state));
                    }
                }
            }
        }
        return Ok(());
    }
    // Use separate processes to compare the session-level pruning switch.
    let route_once = args.peek().is_some_and(|arg| arg == "--route-once");
    if route_once || args.peek().is_some_and(|arg| arg == "--route-abba") {
        use model::engine::FastModeV2Config;
        use std::time::Instant;
        let tok = tokenizer::Tokenizer::from_gguf(&target).map_err(|e| e.to_string())?;
        let edit = (0..32)
            .map(|i| format!("fn offset_{i}(x: i32) -> i32 {{ x + {i} }}\n"))
            .collect::<String>();
        let mut prefix = tok.encode(
            &format!("Refactor to use checked addition.\n{edit}"),
            true,
            true,
        );
        prefix.truncate(512);
        assert_eq!(prefix.len(), 512);
        let mut anchor = Vec::new();
        let rust = concat!(
            "/// Return the index of the first duplicate value.\n",
            "pub fn first_duplicate(values: &[u32]) -> Option<usize> {\n    "
        );
        let prose = "A small boat drifted through the morning fog. At the far end of the lake,";
        let cases = [
            ("tool", "Return only a JSON tool call for adding 17 and 25.\n{\"name\":\"add\",\"arguments\":"),
            ("prose", prose),
            ("rust", rust),
            ("cold", "\nRewrite offset_3."),
            ("warm", "\nRewrite offset_7."),
            (
                "json",
                "Return JSON only for the three primary colors.\n{\"colors\":",
            ),
        ];
        for (label, prompt) in cases {
            let editing = matches!(label, "cold" | "warm");
            let suffix = tok.encode(prompt, !editing, true);
            for (mode, cfg) in [
                ("fast", FastModeV2Config::fast()),
                ("turbo", FastModeV2Config::turbo()),
            ] {
                let mut reference = [None, None];
                let arms: &[bool] = if route_once {
                    &[true]
                } else {
                    &[false, true, true, false]
                };
                for &relaxed in arms {
                    eng.set_fast_config_v2(FastModeV2Config::strict());
                    eng.reset();
                    let start = Instant::now();
                    if label == "warm" {
                        eng.read_state(&mut anchor.as_slice(), prefix.len())
                            .map_err(|e| e.to_string())?;
                    } else if editing {
                        for block in prefix.chunks(16) {
                            eng.verify(&pool, block);
                            eng.commit(block.len());
                        }
                        if anchor.is_empty() {
                            eng.write_state(&mut anchor).map_err(|e| e.to_string())?;
                        }
                    }
                    let mut token = 0;
                    for block in suffix.chunks(16) {
                        token = eng.verify(&pool, block)[block.len() - 1];
                        eng.commit(block.len());
                    }
                    let prefill = start.elapsed();
                    if relaxed {
                        eng.set_fast_config_v2(cfg);
                    }
                    let mut out = vec![token];
                    let before = allocated();
                    let begin = Instant::now();
                    for _ in 0..64 {
                        token = eng.step(&pool, token);
                        out.push(token);
                    }
                    let ms = begin.elapsed().as_secs_f64() * 1000.;
                    assert_eq!(before, allocated());
                    let slot = &mut reference[usize::from(relaxed)];
                    if let Some(prev) = slot {
                        assert_eq!(*prev, out);
                    } else {
                        *slot = Some(out.clone());
                    }
                    println!("{label} {mode} relaxed={relaxed} prefill_ms={:.3} decode_ms={ms:.3} growth=0 {:?}",prefill.as_secs_f64()*1000.,tok.decode(&out,true));
                }
            }
        }
        return Ok(());
    }
    let mut reference = Vec::new();
    let state = |engine: &Engine| {
        let mut bytes = Vec::new();
        engine.write_state(&mut bytes).unwrap();
        bytes
    };
    for &id in &ids {
        let g = eng.step(&pool, id);
        reference.push((
            g,
            eng.logits().to_vec(),
            eng.tapped_lane(0).to_vec(),
            state(&eng),
        ));
    }
    eng.reset();
    let check = |eng: &Engine, lane: usize, i: usize, g: u32| {
        let (winner, row, taps, _) = &reference[i];
        assert_eq!(g, *winner);
        for (a, b) in [
            (row.as_slice(), eng.logits_lane(lane)),
            (taps.as_slice(), eng.tapped_lane(lane)),
        ] {
            assert!(
                a.iter()
                    .zip(b)
                    .all(|(x, y)| x.to_bits() == y.to_bits() && y.is_finite()),
                "lane {lane} vs {i}"
            );
        }
    };
    if args.len() == 0 {
        use model::engine::MultiSlotSeq;
        assert!(eng.mini_metal_active());
        for n in [1, 2, 3, 4, 5, 6, 7, 8, 16] {
            let expected = eng.verify(&pool, &ids[..n]);
            let before = allocated();
            let start = std::time::Instant::now();
            let ticks = if n == 8 { 64 } else { 8 };
            for _ in 0..ticks {
                assert_eq!(expected, eng.verify(&pool, &ids[..n]));
            }
            let ms = start.elapsed().as_secs_f64() * 1000. / f64::from(ticks);
            let after = allocated();
            println!(
                "verify B={n} ms={ms:.3} growth={}",
                after as i64 - before as i64
            );
            assert_eq!(before, after);
        }
        // Distinct tokens make a bank or output permutation observable.
        let solo: Vec<_> = ids
            .iter()
            .map(|id| {
                let g = eng.verify(&pool, std::slice::from_ref(id))[0];
                (g, eng.logits_lane(0).to_vec())
            })
            .collect();
        let mut slots = (0..16)
            .map(|_| eng.alloc_slot_kv())
            .collect::<Result<Vec<_>, _>>()?;
        for n in [1, 2, 3, 4, 5, 6, 7, 8, 16] {
            let mut seqs: Vec<_> = slots
                .iter_mut()
                .zip(&ids)
                .take(n)
                .map(|(slot, id)| MultiSlotSeq {
                    slot: Some(slot),
                    tokens: std::slice::from_ref(id),
                })
                .collect();
            eng.verify_multi_slot(&pool, &mut seqs);
            let before = allocated();
            let start = std::time::Instant::now();
            let mut out = [0; model::engine::MAX_BATCH_ROWS];
            for _ in 0..8 {
                out = eng.verify_multi_slot(&pool, &mut seqs).argmax;
            }
            let ms = start.elapsed().as_secs_f64() * 125.;
            let after = allocated();
            for (lane, (g, row)) in solo.iter().take(n).enumerate() {
                assert_eq!(out[lane], *g);
                assert!(row
                    .iter()
                    .zip(eng.logits_lane(lane))
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            }
            println!(
                "decode B={n} ms={ms:.3} growth={}",
                after as i64 - before as i64
            );
            assert_eq!(before, after);
        }
        // Reuse the same session across request modes. No provisional row
        // may influence the strict replay or its subsequent committed state.
        use model::engine::FastModeV2Config;
        for config in [FastModeV2Config::fast(), FastModeV2Config::turbo()] {
            eng.set_fast_config_v2(config);
            // Below the relaxed MMA cutoff, the grouped router must
            // reproduce each direct step with the same routing policy.
            let mut direct = Vec::new();
            eng.reset();
            for &id in &ids[..5] {
                let winner = eng.step(&pool, id);
                direct.push((winner, eng.logits().to_vec(), eng.tapped_lane(0).to_vec()));
            }
            eng.reset();
            let pruned = direct.iter().zip(&reference).any(|(a, b)| a.1 != b.1);
            match std::env::var("OXE_MINI_METAL_PRUNE").as_deref() {
                Ok("on") => assert!(pruned),
                Ok(_) => assert!(!pruned),
                Err(_) => println!("default pruned={pruned}"),
            }
            let mut max_kl = 0.0_f64;
            let mut matched = 0;
            for n in 1..=16 {
                let out = eng.verify(&pool, &ids[..n]);
                for (i, &winner) in out[..n].iter().enumerate() {
                    let row = eng.logits_lane(i);
                    if n < 6 {
                        if pruned {
                            let (id, logits, taps) = &direct[i];
                            assert_eq!(winner, *id);
                            for (actual, expected) in [(row, logits), (eng.tapped_lane(i), taps)] {
                                assert_eq!(actual.len(), expected.len());
                                assert!(actual
                                    .iter()
                                    .zip(expected)
                                    .all(|(x, y)| x.to_bits() == y.to_bits()));
                            }
                        } else {
                            check(&eng, i, i, winner);
                        }
                    }
                    assert!(row.iter().all(|v| v.is_finite()));
                    assert!(eng.tapped_lane(i).iter().all(|v| v.is_finite()));
                    let (id, strict, _, _) = &reference[i];
                    matched += usize::from(*id == winner);
                    let log_z = |v: &[f32]| {
                        let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                        m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
                    };
                    let a = log_z(strict);
                    let b = log_z(row);
                    let kl = strict
                        .iter()
                        .zip(row)
                        .map(|(&p, &q)| {
                            let log_p = p as f64 - a;
                            log_p.exp() * (log_p - (q as f64 - b))
                        })
                        .sum::<f64>();
                    assert!(kl.is_finite());
                    max_kl = max_kl.max(kl);
                }
            }
            println!("relaxed winners={matched}/136 worst KL={max_kl:.6}");
            for n in [6, 7, 8, 9, 16] {
                let expected = eng.verify(&pool, &ids[..n]);
                let before = allocated();
                let start = std::time::Instant::now();
                let ticks = if (6..=8).contains(&n) { 64 } else { 12 };
                for _ in 0..ticks {
                    assert_eq!(expected, eng.verify(&pool, &ids[..n]));
                }
                let ms = start.elapsed().as_secs_f64() * 1000. / ticks as f64;
                let after = allocated();
                println!(
                    "relaxed B={n} ms={ms:.3} growth={}",
                    after as i64 - before as i64
                );
                assert_eq!(before, after);
            }
            eng.set_fast_config_v2(FastModeV2Config::strict());
            let out = eng.verify(&pool, &ids);
            for (i, &winner) in out[..16].iter().enumerate() {
                check(&eng, i, i, winner);
            }
        }
    }
    for n in 1..=16 {
        let out = eng.verify(&pool, &ids[..n]);
        for (i, &g) in out[..n].iter().enumerate() {
            check(&eng, i, i, g);
        }
        let expected: Vec<_> = (0..n).map(|i| eng.gather_argmax_top2(i)).collect();
        // Greedy scope must leave the same confidence values and winners.
        let scope = eng.argmax_head_scope();
        let greedy = eng.verify(&pool, &ids[..n]);
        drop(scope);
        assert_eq!(out, greedy);
        for (i, &(id, best, second)) in expected.iter().enumerate() {
            let (winner, a, b) = eng.gather_argmax_top2(i);
            assert_eq!(
                (winner, a.to_bits(), b.to_bits()),
                (id, best.to_bits(), second.to_bits())
            );
        }
        eng.commit(n);
        assert!(state(&eng) == reference[n - 1].3);
        eng.reset();
        println!("width={n} bitwise logits, taps and KV passed");
    }
    let mut slot = eng.alloc_slot_kv()?;
    {
        use model::engine::MultiSlotSeq;
        let mut seqs = [
            MultiSlotSeq {
                slot: None,
                tokens: &ids[..5],
            },
            MultiSlotSeq {
                slot: Some(&mut slot),
                tokens: &ids[..3],
            },
        ];
        let result = eng.verify_multi_slot(&pool, &mut seqs);
        for (lane, i) in (0..5).chain(0..3).enumerate() {
            check(&eng, lane, i, result.argmax[lane]);
        }
        println!("multi-span replay passed");
    }
    eng.swap_slot_kv(&mut slot);
    assert_eq!(eng.step(&pool, ids[0]), reference[0].0);
    eng.swap_slot_kv(&mut slot);
    drop(slot);
    eng.read_state(&mut reference[2].3.as_slice(), 3).unwrap();
    let snap = eng.save_recurrent();
    let tree = eng.verify_tree(
        &pool,
        &[ids[3], 123, ids[4], 456, ids[5]],
        &[-1, 0, 0, 1, 2],
    );
    for (i, lane) in [0, 2, 4].into_iter().enumerate() {
        check(&eng, lane, i + 3, tree[lane]);
    }
    eng.commit_tree(&[0, 2, 4]);
    assert!(state(&eng) == reference[5].3);
    eng.restore_recurrent(&snap);
    let (copy, n) = eng.verify_copy(&pool, &ids[3..], &[1.; 13]);
    assert_eq!(n, 13);
    for (i, &g) in copy[..n].iter().enumerate() {
        check(&eng, i, i + 3, g);
    }
    eng.commit(2);
    assert!(state(&eng) == reference[4].3);
    println!("tree, restore, copy and partial commit passed");
    // Cross a softmax workgroup and an unaligned vector boundary. This
    // compares the prefix vector loads to the provisional path gathers.
    eng.reset();
    let prefix: Vec<_> = (1..=255).collect();
    oxe_metal::resident_prompt(&mut eng, &prefix).ok_or("resident replay prefix")?;
    let start = eng.save_recurrent();
    let mut expected = Vec::new();
    for &id in &ids {
        eng.step(&pool, id);
        expected.push(eng.logits().to_vec());
    }
    let committed = state(&eng);
    eng.restore_recurrent(&start);
    let (_, active) = eng.verify_with_survivals(&pool, &ids, None, &[1.; 16]);
    assert_eq!(active, 16);
    for (i, want) in expected.iter().enumerate() {
        assert!(want
            .iter()
            .zip(eng.logits_lane(i))
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    eng.commit(active);
    assert!(state(&eng) == committed);
    println!("resident prefix continuation passed");
    let Some(sidecar) = args.next().map(PathBuf::from) else {
        return Ok(());
    };
    use model::dflash::{DsparkDriver, DsparkModel};
    use std::time::Instant;
    drop(eng);
    let tokenizer = tokenizer::Tokenizer::from_gguf(&target).map_err(|e| e.to_string())?;
    let encode = |text: &str| tokenizer.encode(text, true, true);
    let prose = encode("A small boat drifted through the morning fog. At the far end of the lake,");
    let code = encode(concat!(
        "/// Return the index of the first duplicate value.\n",
        "pub fn first_duplicate(values: &[u32]) -> Option<usize> {\n    "
    ));
    let mut long = Vec::new();
    for i in 0..256 {
        long.extend(encode(&format!(
            "pub fn offset_{i}(x: i32) -> i32 {{ x + {i} }}\n"
        )));
    }
    long.truncate(4096);
    assert_eq!(long.len(), 4096);
    if matches!(
        sidecar.to_str(),
        Some("--profile-widths" | "--profile128" | "--profile" | "--profile512" | "--profile2048")
    ) {
        if matches!(sidecar.to_str(), Some("--profile512" | "--profile128")) {
            long.truncate(512);
        } else if sidecar.as_os_str() == "--profile2048" {
            long.truncate(2048);
        }
        let mut e = make()?;
        oxe_metal::moe::attach(&mut e)?;
        let begin = Instant::now();
        let mut t = oxe_metal::resident_prompt(&mut e, &long).ok_or("resident 4096")?;
        println!(
            "prefill_ms={} first={t}",
            begin.elapsed().as_secs_f64() * 1000.
        );
        use sha2::{Digest, Sha256};
        println!(
            "logits={:x}",
            Sha256::digest(
                e.logits()
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>()
            )
        );
        let _head = e.argmax_head_scope();
        if sidecar.as_os_str() == "--profile-widths" {
            for width in [1, 5, 6, 7, 8] {
                eprintln!("profile_width={width}");
                let expected = e.verify(&pool, &ids[..width]);
                for _ in 0..8 {
                    assert_eq!(e.verify(&pool, &ids[..width]), expected);
                }
            }
            return Ok(());
        }
        let steps = if sidecar.as_os_str() == "--profile128" {
            128
        } else {
            32
        };
        for step in 0..steps {
            let start = Instant::now();
            t = e.step(&pool, t);
            println!(
                "step={} token={t} wall_ms={:.5}",
                step,
                start.elapsed().as_secs_f64() * 1000.
            );
        }
        return Ok(());
    }
    let mut plain = std::collections::HashMap::new();
    for (case, workload) in [
        ("prose", "prose"),
        ("rust", "rust"),
        ("warm", "warm"),
        ("linear", "rust"),
        ("tree", "rust"),
        ("tree_prose", "prose"),
        ("tree_warm", "warm"),
        ("cold", "cold"),
    ] {
        let tree = case.starts_with("tree");
        let speculative = tree || case == "linear";
        let mut cpu = Vec::new();
        let mut metal = Vec::new();
        for gpu in [false, true, true, false] {
            let mut e = make()?;
            let mut draft = if speculative {
                let mut d = DsparkModel::load(&sidecar, 28, 2048, 130560, 4352, 8)?;
                if !matches!(
                    std::env::var("OXE_MINI_METAL_DSPARK").as_deref(),
                    Ok("0" | "off")
                ) {
                    d.apply_draft_vocab_from_env(&target)?;
                }
                let mut driver = DsparkDriver::new(&mut e, d, 0)?;
                driver.sam_enabled = false;
                driver.tree_enabled = tree;
                driver.horizon = driver.tree_enabled;
                Some(driver)
            } else {
                None
            };
            if gpu {
                oxe_metal::moe::attach(&mut e)?;
                if let Some(d) = &mut draft {
                    // Exercise server startup twice. Preparing an empty prefix
                    // must reuse the lease and never count as a real proposal.
                    d.model.prepare_metal_draft(&e)?;
                    let before = allocated();
                    d.model.prepare_metal_draft(&e)?;
                    assert_eq!(allocated(), before);
                    assert_eq!(d.model.metal_rounds, 0);
                }
            }
            let prompt = match workload {
                "prose" => &prose,
                "cold" => &long,
                _ => &code,
            };
            if workload == "warm" {
                oxe_metal::resident_prompt(&mut e, &long[..512]).ok_or("resident warm prefix")?;
                // The discarded edit must never enter the draft prefix.
                if let Some(d) = &mut draft {
                    d.model
                        .queue_prefill_features(&pool, e.tapped_prefill(), 0, 512);
                }
                let saved = e.save_recurrent();
                e.prefill(&pool, &prose, 256);
                e.restore_recurrent(&saved);
            }
            let start = Instant::now();
            let mut next = if case == "cold" && gpu {
                oxe_metal::resident_prompt(&mut e, prompt).ok_or("resident 4096")?
            } else if let Some(d) = &mut draft {
                d.prefill_batched(&e, &pool, &pool, prompt, 256)
            } else {
                e.prefill(&pool, prompt, 256).unwrap()
            };
            let pp = start.elapsed().as_secs_f64();
            let mut ids = Vec::with_capacity(80);
            let mut block = Vec::new();
            let _head = e.argmax_head_scope();
            let start = Instant::now();
            while ids.len() < 64 {
                if let Some(d) = &mut draft {
                    if tree {
                        d.step_tree(&e, &pool, next, &mut block);
                    } else {
                        d.step(&e, &pool, next, &mut block);
                    }
                    assert!(!block.is_empty());
                    ids.extend_from_slice(&block);
                    next = *block.last().unwrap();
                } else {
                    next = e.step(&pool, next);
                    ids.push(next);
                }
            }
            let sec = start.elapsed().as_secs_f64();
            if gpu
                && !matches!(
                    std::env::var("OXE_MINI_METAL_DSPARK").as_deref(),
                    Ok("0" | "off")
                )
            {
                if let Some(d) = &draft {
                    eprintln!("Metal draft rounds={}", d.model.metal_rounds);
                    assert!(d.model.metal_rounds > 0);
                }
            }
            let (accepted, drafted) = draft.map_or((0, 0), |d| (d.stats.accepted, d.stats.drafted));
            if speculative {
                assert_eq!(plain[&(workload, gpu)], ids[..64], "{case} gpu={gpu}");
            } else {
                plain.insert((workload, gpu), ids[..64].to_vec());
            }
            let reference = if gpu { &mut metal } else { &mut cpu };
            if reference.is_empty() {
                reference.extend_from_slice(&ids[..64]);
            } else {
                assert_eq!(reference.as_slice(), &ids[..64]);
            }
            println!("{case} gpu={gpu} input={} pp={pp:.6} n={} sec={sec:.6} tps={:.2} accepted={accepted} drafted={drafted}",prompt.len(),ids.len(),ids.len() as f64/sec);
        }
        println!(
            "{case} CPU vs Metal equal IDs={} first_difference={:?}",
            cpu.iter().zip(&metal).filter(|(a, b)| a == b).count(),
            cpu.iter().zip(&metal).position(|(a, b)| a != b)
        );
    }
    Ok(())
}
