//! Attended differential for resident v73 projections. Includes strict greedy rejection and rewind.
use super::*;
use crate::npu_prefill::{default_device_session_probe, estimate_dense_weight_bytes, Config};
use sha2::{Digest, Sha256};
use std::time::{Duration, Instant};

fn digest(values: impl IntoIterator<Item = u32>) -> [u8; 32] {
    let mut h = Sha256::new();
    for value in values {
        h.update(value.to_le_bytes());
    }
    h.finalize().into()
}
fn row(logits: &[f32]) -> [u8; 32] {
    digest(logits.iter().map(|x| x.to_bits()))
}

// Softmax KL in nats. Only retain the first CPU row per stream so the
// diagnostic stays bounded even with a large vocabulary.
fn kl(reference: &[f32], trial: &[f32]) -> f64 {
    assert_eq!(reference.len(), trial.len());
    let log_z = |xs: &[f32]| {
        let max = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        max + xs.iter().map(|&x| (x as f64 - max).exp()).sum::<f64>().ln()
    };
    let (a, b) = (log_z(reference), log_z(trial));
    let result = reference
        .iter()
        .zip(trial)
        .map(|(&x, &y)| {
            let log_p = x as f64 - a;
            log_p.exp() * (log_p - (y as f64 - b))
        })
        .sum::<f64>();
    assert!(result.is_finite());
    result
}

#[test]
#[ignore = "requires MOON_MODEL, attended v73 and 12 Oryon cores"]
fn wide_device_parity() {
    assert_eq!(std::env::var("OXN_ATTENDED").as_deref(), Ok("1"));
    let path = std::path::PathBuf::from(std::env::var_os("MOON_MODEL").unwrap());
    let cpus: Vec<_> = (0..12).collect();
    let pool = sched::Pool::new(&cpus, Duration::from_micros(200)).unwrap();
    let g = gguf::Gguf::open(&path).unwrap();
    let d = crate::desc::ModelDesc::from_header(&g.header).unwrap();
    assert!(matches!(d.arch.as_str(), "nanbeige" | "minicpm5_moe"));
    let plan = crate::plan::Plan::build(&g.header, &d, 12, 256).unwrap();
    let ws = crate::weights::WeightStore::load(
        g,
        &plan,
        &crate::weights::LoadOptions {
            threads: 12,
            ..Default::default()
        },
    )
    .unwrap();
    let make_engine = || {
        Engine::with_batch_rows(
            &plan,
            &ws,
            EngineConfig {
                n_ctx: 256,
                logits: true,
                trace: false,
                profile: false,
            },
            EngineOptions {
                verify_lanes: 8,
                mtp: None,
                kv_type: Some(KvType::F16),
            },
            12,
            128,
        )
        .unwrap()
    };
    let mut eng = make_engine();
    let starts: Vec<u32> = (1000..1032).collect();
    let mut ids = vec![vec![]; 32];
    let mut rows = vec![vec![]; 32];
    let mut first_rows = Vec::new();
    let mut serial = Duration::ZERO;
    for (s, &start) in starts.iter().enumerate() {
        eng.reset();
        let mut token = start;
        for _ in 0..8 {
            let now = Instant::now();
            token = eng.step(&pool, token);
            serial += now.elapsed();
            if ids[s].is_empty() {
                assert!(eng.logits().len() <= 262_144);
                first_rows.push(eng.logits().to_vec());
            }
            ids[s].push(token);
            rows[s].push(row(eng.logits()));
        }
    }
    eprintln!("serial rate={:.2}", 256. / serial.as_secs_f64());
    eng.reset();
    let g = gguf::Gguf::open(&path).unwrap();
    let sha =
        crate::weights::model_sha256_opt(&path, &crate::weights::cache_dir(None).unwrap(), false)
            .unwrap();
    // Stream original GGUF rows through the FP32 reference before opening
    // FastRPC. Bound retained reference logits to one row per stream.
    #[cfg(feature = "f32-reference")]
    let fp32 = {
        let mut reference = make_engine();
        reference
            .enable_f32_reference(gguf::Gguf::open(&path).unwrap(), &sha)
            .unwrap();
        starts
            .iter()
            .map(|&start| {
                reference.reset();
                reference.step(&pool, start);
                reference.logits().to_vec()
            })
            .collect::<Vec<_>>()
    };
    let cfg = Config::default();
    let ns = default_device_session_probe(
        d.has_moe_ffn(),
        estimate_dense_weight_bytes(&plan, &g, cfg.weights),
    )[0];
    let device = oxn::device::Device::open(ns).unwrap();
    eng.enable_npu_prefill(&g, &sha, Box::new(device), cfg, &cpus)
        .unwrap();
    eng.batch_npu = true;
    eng.batch_probe_quarter_tile = true;
    let mut singles = std::collections::HashMap::new();
    for (b, width) in [
        (1, 1),
        (8, 1),
        (16, 1),
        (32, 1),
        (4, 4),
        (8, 4),
        (16, 4),
        (32, 4),
    ] {
        for hmx in [false, true] {
            eng.set_fast_config(0., 0., 0, hmx);
            let mut slots: Vec<_> = (0..b).map(|_| eng.alloc_slot_kv().unwrap()).collect();
            let mut got = vec![vec![]; b];
            let mut hashes = vec![vec![]; b];
            let mut max_kl = 0_f64;
            #[cfg(feature = "f32-reference")]
            let mut fp32_kl = Vec::new();
            let mut elapsed = Duration::ZERO;
            let before = eng.npu_prefill_stats().unwrap().verify_calls;
            for i in (0..8).step_by(width) {
                // Teacher-force both widths so a changed winner cannot alter later inputs.
                let inputs: Vec<_> = (0..b)
                    .map(|s| {
                        let first = if i == 0 { starts[s] } else { ids[s][i - 1] };
                        std::iter::once(first)
                            .chain(ids[s][i..i + width - 1].iter().copied())
                            .collect::<Vec<_>>()
                    })
                    .collect();
                let mut seqs: Vec<_> = slots
                    .iter_mut()
                    .zip(&inputs)
                    .map(|(slot, tokens)| MultiSlotSeq {
                        slot: Some(slot),
                        tokens,
                    })
                    .collect();
                let now = Instant::now();
                let out = eng.verify_multi_slot(&pool, &mut seqs);
                eng.commit_multi_slot(&mut seqs, &vec![width; b]);
                elapsed += now.elapsed();
                for s in 0..b {
                    let lanes = s * width..(s + 1) * width;
                    if i == 0 {
                        #[cfg(feature = "f32-reference")]
                        fp32_kl.push(kl(&fp32[s], eng.logits_lane(lanes.start)));
                        let divergence = kl(&first_rows[s], eng.logits_lane(lanes.start));
                        if divergence > 0.05 {
                            eprintln!("KL outlier B={b} width={width} slot={s} token={} kl={divergence:.8}",starts[s]);
                        }
                        max_kl = max_kl.max(divergence);
                    }
                    got[s].extend_from_slice(&out.argmax[lanes.clone()]);
                    for j in lanes {
                        hashes[s].push(row(eng.logits_lane(j)));
                    }
                }
            }
            #[cfg(feature = "f32-reference")]
            if b == 32 && width == 4 {
                eprintln!(
                    "FP32 B=32 hmx={hmx} mean={} max={}",
                    fp32_kl.iter().sum::<f64>() / 32.,
                    fp32_kl.into_iter().fold(0., f64::max)
                );
            }
            let st = eng.npu_prefill_stats().unwrap();
            assert!(st.first_error.is_none(), "{:?}", st.first_error);
            let calls = st.verify_calls - before;
            let matched = (0..b)
                .filter(|&s| {
                    let same_hash =
                        digest(got[s].iter().copied()) == digest(ids[s].iter().copied());
                    got[s] == ids[s] && same_hash
                })
                .count();
            let equal = hashes
                .iter()
                .flatten()
                .zip(rows.iter().flatten())
                .filter(|(a, b)| a == b)
                .count();
            let id_hash =
                sha2::digest::Output::<Sha256>::from(digest(got.iter().flatten().copied()));
            let logit_hash = Sha256::digest(
                hashes
                    .iter()
                    .flatten()
                    .flatten()
                    .copied()
                    .collect::<Vec<_>>(),
            );
            let rate = (8 * b) as f64 / elapsed.as_secs_f64();
            eprintln!(
                "B={b} w={width} hmx={hmx} calls={calls} rate={rate:.2} streams={matched} \
                 rows={equal} ids={id_hash:x} logits={logit_hash:x}"
            );
            assert_eq!(calls > 0, hmx && b * width >= 8);
            if calls > 0 && b >= 8 {
                if width == 1 {
                    singles.insert(b, (got, hashes));
                } else {
                    let (one, bits) = &singles[&b];
                    let winners = got
                        .iter()
                        .flatten()
                        .zip(one.iter().flatten())
                        .filter(|(x, y)| x == y)
                        .count();
                    let exact = hashes
                        .iter()
                        .flatten()
                        .zip(bits.iter().flatten())
                        .filter(|(x, y)| x == y)
                        .count();
                    assert_eq!(
                        (winners, exact),
                        (8 * b, 8 * b),
                        "HMX changed across widths at B={b}"
                    );
                    eprintln!("resident B={b} matched_ids={winners} matched_rows={exact} total={} max_first_kl={max_kl:.8}", 8*b);
                }
            }
            if calls == 0 {
                assert_eq!(matched, b);
                assert_eq!(equal, 8 * b);
            }
        }
    }

    // Return to strict on the same resident engine. Deliberately corrupt
    // different proposals in adjacent slots, then verify past every rewind.
    eng.set_fast_config(0., 0., 0, false);
    let before = eng.npu_prefill_stats().unwrap().verify_calls;
    let mut slots: Vec<_> = starts
        .iter()
        .map(|_| eng.alloc_slot_kv().unwrap())
        .collect();
    let mut generated = vec![Vec::new(); starts.len()];
    for (round, width) in [4, 4, 3].into_iter().enumerate() {
        let mut inputs = Vec::new();
        for (s, stream) in generated.iter().enumerate() {
            let i = stream.len();
            let mut chain = vec![stream.last().copied().unwrap_or(starts[s])];
            chain.extend_from_slice(&ids[s][i..i + width - 1]);
            let keep = match round {
                0 => 1 + s % 4,
                1 => 4 - s % 4,
                _ => width,
            };
            if keep < width {
                chain[keep] = u32::from(chain[keep] == 0);
            }
            inputs.push(chain);
        }
        let mut seqs: Vec<_> = slots
            .iter_mut()
            .zip(&inputs)
            .map(|(slot, tokens)| MultiSlotSeq {
                slot: Some(slot),
                tokens,
            })
            .collect();
        let out = eng.verify_multi_slot(&pool, &mut seqs);
        let mut counts = Vec::new();
        for (s, stream) in generated.iter_mut().enumerate() {
            let old = stream.len();
            for j in 0..width {
                let lane = s * width + j;
                let winner = out.argmax[lane];
                assert_eq!(row(eng.logits_lane(lane)), rows[s][stream.len()]);
                stream.push(winner);
                if inputs[s].get(j + 1) != Some(&winner) {
                    break;
                }
            }
            counts.push(stream.len() - old);
        }
        eng.commit_multi_slot(&mut seqs, &counts);
    }
    assert_eq!(generated, ids);
    assert_eq!(before, eng.npu_prefill_stats().unwrap().verify_calls);
    eprintln!(
        "strict rewind B=32 ids={:x}",
        sha2::digest::Output::<Sha256>::from(digest(generated.into_iter().flatten()))
    );
}
