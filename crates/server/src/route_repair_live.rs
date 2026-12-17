/// Isolated live audit. The target-only pass supplies comparison bits, never
/// training data. Payload counts logical distinct packed experts per layer.
#[test]
#[ignore = "requires Snapdragon, Qwen4 and matching DFlash2"]
fn live_pairs() {
    use super::super::{extent_tree::Request, Qwen4Engine};
    use crate::{engine::Engine, sampling::argmax};
    use std::{
        io::{BufRead, Read},
        path::Path,
        time::Duration,
    };
    const STEPS: usize = 64;
    let mut input = std::io::stdin().lock();
    let mut next = || {
        let mut line = String::new();
        let n = (&mut input).take(1 << 20).read_line(&mut line).unwrap();
        assert!(n < 1 << 20);
        (n > 0).then(|| serde_json::from_str::<serde_json::Value>(&line).unwrap())
    };
    let config = next().unwrap();
    let model = Path::new(config["model"].as_str().unwrap());
    let draft = Path::new(config["draft"].as_str().unwrap());
    let tokenizer = tokenizer::Tokenizer::from_gguf(model).unwrap();
    let stops = tokenizer.eog_tokens();
    let mut engine =
        Qwen4Engine::open_with_dflash(model, 4096, 12, 12, 7, &[], None, None, false, Some(draft))
            .unwrap();
    let vocab = engine.n_vocab();
    assert!(vocab <= 262144 && engine.verify_cap() >= 16);
    let mut pair = 0;
    while let Some(row) = next() {
        let tokens = tokenizer.encode(row["prompt"].as_str().unwrap(), false, true);
        assert!((24..=4016).contains(&tokens.len()));
        let mut reference = Vec::with_capacity(STEPS);
        let mut state = None;
        let mut future = None;
        let mut first = None;
        for name in row["order"].as_array().unwrap() {
            let arm = name.as_str().unwrap();
            engine.reset();
            let df = engine.dflash2.as_mut().unwrap();
            df.sam_enabled = arm != "dflash";
            df.hybrid_tree_enabled = arm != "dflash";
            let setup = Instant::now();
            let mut anchor = argmax(engine.prefill(&tokens).unwrap());
            let prefill = setup.elapsed();
            assert_eq!(*first.get_or_insert(anchor), anchor);
            if matches!(arm, "extent" | "repair") {
                let b = engine.extent_binding(pair + 1).unwrap();
                let mut req = Request::new(b, STEPS);
                req.stops = stops.into();
                req.rows = 16;
                if arm == "repair" {
                    req.repair = Some(
                        Repair::new(b, Mode::Both, config["reserved"].as_u64().unwrap() as usize)
                            .unwrap(),
                    );
                }
                engine.install_extent_request(req).unwrap();
            }
            let mut inputs = tokens.clone();
            let mut elapsed = Duration::ZERO;
            let mut committed = 0;
            let mut passes = 0;
            let mut payload = 0;
            let mut physical = 0;
            let mut hits = 0;
            let mut learned = 0;
            let mut probes = 0;
            let mut ns = Vec::new();
            let mut rounds = Vec::new();
            let mut keys = Vec::new();
            let mut last_buf = vec![0.; 16 * vocab];
            let mut last_h = vec![0.; 16 * engine.ctx.h_dim()];
            while committed < STEPS && !stops.contains(&anchor) {
                if let Some(req) = engine.extent_request() {
                    req.proposal_ns = 0;
                    if let Some(profile) = row["profiles"][arm].get(committed.to_string()) {
                        assert!(req.stage(&serde_json::to_vec(profile).unwrap()));
                    }
                }
                let start = Instant::now();
                let result = match arm {
                    "plain" => None,
                    "last" => {
                        let tail = &inputs[inputs.len() - 8..];
                        let at = tokens
                            .windows(24)
                            .rposition(|s| &s[..8] == tail)
                            .unwrap_or(0)
                            + 8;
                        let n = 16.min(STEPS - committed);
                        let mut block = [0i32; 16];
                        for i in 0..n {
                            block[i] = tokens[at + i] as i32;
                        }
                        block[0] = anchor as i32;
                        engine.ctx.set_verify_survival(&[]);
                        engine
                            .ctx
                            .verify(&block[..n], 12, &mut last_buf[..n * vocab], &mut last_h)
                            .unwrap();
                        let mut count = 1;
                        while count < engine.ctx.active_lanes().clamp(1, n)
                            && block[count] as u32
                                == argmax(&last_buf[(count - 1) * vocab..count * vocab])
                            && !stops.contains(&(block[count] as u32))
                        {
                            count += 1;
                        }
                        engine.ctx.commit(count).unwrap();
                        Some((
                            block[1..count].iter().map(|&x| x as u32).collect(),
                            last_buf[..count * vocab]
                                .chunks_exact(vocab)
                                .map(<[f32]>::to_vec)
                                .collect(),
                        ))
                    }
                    _ => engine.decode_spec(anchor).unwrap(),
                };
                let (extra, rows) = result
                    .unwrap_or_else(|| (vec![], vec![engine.decode(anchor).unwrap().to_vec()]));
                let mut keep = 0;
                for logits in &rows {
                    inputs.push(anchor);
                    anchor = argmax(logits);
                    keep += 1;
                    if committed + keep == STEPS || stops.contains(&anchor) {
                        break;
                    }
                }
                let took = start.elapsed();
                elapsed += took;
                rounds.push((keep, took.as_micros() as u64));
                if let Some(req) = engine.extent_request() {
                    payload = req.payload;
                    physical = req.physical_plans;
                    keys.push((committed, req.last_key));
                    if let Some(r) = &req.repair {
                        hits = r.hits;
                        learned = r.learned;
                        probes = r.probes;
                        if req.proposal_ns > 0 {
                            ns.push(req.proposal_ns);
                        }
                    }
                }
                if keep < rows.len() {
                    engine.spec_rewind(keep).unwrap();
                }
                for (j, logits) in rows.into_iter().take(keep).enumerate() {
                    if j < extra.len() {
                        assert_eq!(extra[j], argmax(&logits));
                    }
                    let bits = logits.into_iter().map(f32::to_bits).collect::<Vec<_>>();
                    if arm == "plain" {
                        reference.push(bits)
                    } else {
                        assert!(reference[committed + j] == bits, "{arm} logit mismatch");
                    }
                }
                passes += 1;
                committed += keep;
            }
            assert!(committed > 0 && committed == reference.len());
            assert_eq!(engine.n_past(), tokens.len() + committed);
            let saved = engine.ctx.save_compact().unwrap();
            let after = engine
                .decode(anchor)
                .unwrap()
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<_>>();
            if arm == "plain" {
                state = Some(saved);
                future = Some(after);
            } else {
                assert!(
                    state.as_ref() == Some(&saved) && future.as_ref() == Some(&after),
                    "{arm} state or continuation mismatch"
                );
            }
            println!(
                "B1 {}",
                serde_json::json!({
                    "pair":pair, "workload":row["workload"], "arm":arm,
                    "prompt_tokens":tokens.len(), "outputs":committed, "passes":passes,
                    "seconds":elapsed.as_secs_f64(), "prefill_s":prefill.as_secs_f64(),
                    "payload":payload, "physical":physical, "hits":hits,
                    "probes":probes, "learned":learned, "ns":ns, "keys":keys,
                    "rounds":rounds
                })
            );
        }
        pair += 1;
    }
    assert!(pair > 0);
}
