//! Fresh processes keep expert arenas, prewarm state and prefix caches independent.
//! Run serially so only one CDSP session and one model are live at a time.
use super::*;
use crate::{prefix_store::sha256_hex, sampling::argmax};
use std::process::{Command, Stdio};

const N: usize = 65;
const PROMPT: &str = "ffeb241560cb4df5a70c3a4281a4a636f35db176211a7c5d772879a31d8d90c8";
const MARKER: &str = "qwen4-gate-result ";
// One winner and, when available, a SHA-256 of the entire little-endian FP32 row.
type Row = (u32, Option<String>);

fn digest(words: impl Iterator<Item = u32>) -> String {
    sha256_hex(&words.flat_map(u32::to_le_bytes).collect::<Vec<_>>())
}

fn fingerprint(logits: &[f32]) -> Row {
    assert!(!logits.is_empty() && logits.iter().all(|v| v.is_finite()));
    (
        argmax(logits),
        Some(digest(logits.iter().map(|v| v.to_bits()))),
    )
}

fn first_difference(reference: &[Row], actual: &[Row], full: bool) -> Option<usize> {
    assert_eq!(reference.len(), N);
    assert_eq!(actual.len(), N);
    reference
        .iter()
        .zip(actual)
        .position(|(a, b)| a.0 != b.0 || (full && (a.1.is_none() || a.1 != b.1)))
        .map(|i| i + 1)
}

fn run(ub: usize, spec: bool, full: bool) -> (usize, Vec<Row>) {
    let model = std::env::var("OXE_MODEL_QWEN4").expect("set target GGUF");
    let draft = std::env::var("OXE_DFLASH2_MODEL").expect("set BF16 draft GGUF");
    let prompt = {
        // Match tools/lab/wave3_http.py. Refuse drift if service.rs or the tokenizer changes.
        let source: String = include_str!("service.rs").chars().take(32000).collect();
        let text = format!("Example 5504 from a Rust HTTP server. Continue the source.\n{source}");
        let tokenizer = tokenizer::Tokenizer::from_gguf(&model).unwrap();
        let mut ids = tokenizer.encode(&text, true, true);
        ids.truncate(5504);
        assert_eq!(ids.len(), 5504);
        assert_eq!(digest(ids.iter().copied()), PROMPT);
        ids
    };
    let mut engine = Qwen4Engine::open_with_dflash(
        Path::new(&model),
        16384,
        12,
        12,
        if spec { 7 } else { 0 },
        &[],
        Some("device"),
        None,
        false,
        spec.then_some(Path::new(&draft)),
    )
    .unwrap();
    engine.set_decode_mode(FastMode::Strict);
    assert!(!engine.is_fast_mode_active());
    assert_eq!(engine.dflash2.is_some(), spec);
    let (slots, total) = engine.expert_residency().expect("R4 required");
    assert_eq!(total, 256);
    let mut chunks = prompt.chunks(ub * crate::generate::CANCEL_UBATCHES);
    let tail = chunks.next_back().unwrap();
    for chunk in chunks {
        engine.prefill_quiet(chunk).unwrap();
    }
    let mut rows = vec![fingerprint(engine.prefill(tail).unwrap())];
    let npu = engine._npu.as_ref().expect("device prefill required");
    assert_eq!(npu.fmt, oxn::wfmt::WFmt::W8);
    assert_eq!(npu.num_linears(), 331);
    assert!(npu.calls() > 0 && npu.moe_experts() > 0);
    assert_eq!(engine.n_past(), 5504);
    let mut verified = false;
    while rows.len() < N {
        let token = rows.last().unwrap().0;
        if spec {
            if full {
                if let Some((extra, logits)) = engine.decode_spec(token).unwrap() {
                    assert_eq!(logits.len(), extra.len() + 1);
                    for (i, row) in logits.iter().enumerate() {
                        let next = fingerprint(row);
                        if let Some(&accepted) = extra.get(i) {
                            assert_eq!(accepted, next.0);
                        }
                        rows.push(next);
                    }
                    verified = true;
                    continue;
                }
            } else if let Some((extra, winners)) = engine.decode_spec_argmax(token).unwrap() {
                assert_eq!(winners.len(), extra.len() + 1);
                assert!(winners.starts_with(&extra));
                rows.extend(winners.into_iter().map(|id| (id, None)));
                verified = true;
                continue;
            }
        }
        rows.push(if full {
            fingerprint(engine.decode(token).unwrap())
        } else {
            (engine.decode_argmax(token).unwrap(), None)
        });
    }
    assert_eq!(verified, spec);
    rows.truncate(N);
    (slots, rows)
}

fn child(test: &str, case: (usize, bool, bool)) -> (usize, Vec<Row>) {
    let output = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--include-ignored", "--nocapture"])
        .env(
            "OXE_TEST_QWEN4_REPLAY",
            serde_json::to_string(&case).unwrap(),
        )
        .env("OXE_NPU_STRICT", "1")
        .env_remove("OXE_QSA_UNION")
        .stderr(Stdio::inherit())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "child {case:?} failed: {}",
        output.status
    );
    let stdout = String::from_utf8(output.stdout).unwrap();
    let line = stdout
        .lines()
        .find_map(|l| l.strip_prefix(MARKER))
        .expect("missing child result");
    serde_json::from_str(line).unwrap()
}

fn emit(result: (usize, Vec<Row>)) {
    println!("\n{MARKER}{}", serde_json::to_string(&result).unwrap());
}

#[test]
fn fresh_process_preserves_all_rows() {
    let rows = vec![fingerprint(&[1., -0., 2.]); N];
    if let Ok(case) = std::env::var("OXE_TEST_QWEN4_REPLAY") {
        assert_eq!(case, "[2048,true,true]");
        emit((235, rows));
    } else {
        let result = child(
            "qwen4_engine::qwen4_strict_gate::fresh_process_preserves_all_rows",
            (2048, true, true),
        );
        assert_eq!(result, (235, rows));
    }
}

#[test]
#[ignore = "internal device replay worker"]
fn device_case() {
    let case = std::env::var("OXE_TEST_QWEN4_REPLAY").expect("use device_replay");
    let (ub, spec, full) = serde_json::from_str(&case).unwrap();
    assert!(matches!(ub, 2048 | 4096));
    emit(run(ub, spec, full));
}

#[test]
#[ignore = "needs X Elite, device build and both Qwen4 GGUFs"]
fn device_replay() {
    let test = "qwen4_engine::qwen4_strict_gate::device_case";
    let mut reference = None;
    let mut quotas = HashSet::new();
    let mut failures = Vec::new();
    for full in [true, false] {
        for ub in [2048, 4096] {
            for spec in [false, true] {
                let case = (ub, spec, full);
                let (slots, rows) = child(test, case);
                let hash = digest(rows.iter().map(|r| r.0));
                eprintln!("ub={ub} spec={spec} full={full} slots={slots} ids={hash}");
                if full && slots < 256 {
                    quotas.insert(slots);
                }
                let baseline = reference.get_or_insert_with(|| rows.clone());
                if let Some(pos) = first_difference(baseline, &rows, full) {
                    failures.push((
                        case,
                        slots,
                        pos,
                        baseline[pos - 1].clone(),
                        rows[pos - 1].clone(),
                    ));
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "first differences (1-based): {failures:?}"
    );
    assert!(
        quotas.len() >= 2,
        "insufficient partial-residency coverage: {quotas:?}"
    );
}

#[test]
fn detects_single_ulp_before_greedy_divergence() {
    let baseline = vec![fingerprint(&[2., 1., 0.]); N];
    let mut changed = baseline.clone();
    changed[50] = fingerprint(&[2., f32::from_bits(1f32.to_bits() + 1), 0.]);
    changed[51] = fingerprint(&[1., 2., 0.]);
    assert_eq!(first_difference(&baseline, &changed, true), Some(51));
    assert_eq!(first_difference(&baseline, &changed, false), Some(52));
    changed[50] = fingerprint(&[2., 1., -0.]);
    assert_eq!(first_difference(&baseline, &changed, true), Some(51));
    assert_eq!(first_difference(&baseline, &baseline, true), None);
}

/// Repeat the same native verification windows from one compact checkpoint.
/// Compare every row, including lanes discarded by the partial commit.
#[test]
#[ignore = "requires OXE_MODEL_QWEN4 and Snapdragon device prefill"]
fn native_mtp_full_row_replay() {
    use crate::sampling::{sample_distribution, SamplingParams};
    let model = std::env::var("OXE_MODEL_QWEN4").unwrap();
    let mut engine = Qwen4Engine::open_with_dflash(
        Path::new(&model),
        4608,
        12,
        12,
        3,
        &[],
        Some("device"),
        None,
        false,
        None,
    )
    .unwrap();
    let prompt: Vec<u32> = (42..298).cycle().take(4096).collect();
    let first = fingerprint(engine.prefill(&prompt).unwrap());
    assert!(engine._npu.as_ref().unwrap().calls() > 0);
    engine.reset();
    assert_eq!(first, fingerprint(engine.prefill(&prompt).unwrap()));
    println!("prefill {first:?} experts {:?}", engine.expert_residency());
    assert_eq!(engine.n_vocab(), 248_320);
    let vocab = engine.n_vocab();
    let mut row = vec![0.0; vocab];
    let params = SamplingParams {
        temperature: 0.6,
        top_k: 32,
        top_p: 0.9,
        ..Default::default()
    };
    for width in [2, 4, 8, 25] {
        let ids: Vec<_> = (300..).take(width).collect();
        let mut hidden = vec![0.0; width * engine.ctx.h_dim()];
        let mut logits = vec![f32::NAN; width * vocab];
        let (prefix, checkpoint) = engine.ctx.save_compact().unwrap();
        engine
            .ctx
            .verify(&ids, 12, &mut logits, &mut hidden)
            .unwrap();
        engine.ctx.commit(width - 1).unwrap();
        engine.ctx.load_compact(&prefix, &checkpoint).unwrap();
        let mut winners = vec![-1; width];
        engine
            .ctx
            .verify_argmax(&ids, 12, &mut winners, &mut hidden)
            .unwrap();
        let mut hashes = String::new();
        for (i, scores) in logits.chunks_exact(vocab).enumerate() {
            let (best, hash) = fingerprint(scores);
            hashes.push_str(&hash.unwrap());
            engine.ctx.verify_copy_logits_row(i, &mut row).unwrap();
            if let Some(j) = scores
                .iter()
                .zip(&row)
                .position(|(a, b)| a.to_bits() != b.to_bits())
            {
                panic!(
                    "width {width} row {i} token {j} dense {} replay {}",
                    scores[j], row[j]
                );
            }
            assert_eq!(best, winners[i] as u32);
            assert_eq!(
                sample_distribution(scores, &params),
                sample_distribution(&row, &params)
            );
        }
        if width == 2 {
            println!("state {}", sha256_hex(&checkpoint));
        }
        println!("width {width} {}", sha256_hex(hashes.as_bytes()));
        engine.ctx.commit(width - 1).unwrap();
    }
}
/// Run each chunk cap in a fresh process. Compare the reported prefill and
/// exhaustive verify hashes across processes as well as checking replay here.
#[test]
#[ignore = "requires the live Qwen4 target, device prefill and OXE_PLANE_V2=1"]
fn wave2b_full_rows() {
    check_full_rows(true);
}

#[test]
#[ignore = "requires the live Qwen4 target and device prefill in a fresh default process"]
fn wave3b_exhaustive_full_rows() {
    check_full_rows(false);
}

fn check_full_rows(check_candidates: bool) {
    use crate::sampling::{sample_distribution, SamplingParams};
    let model = std::env::var("OXE_MODEL_QWEN4").unwrap();
    let mut engine = Qwen4Engine::open_with_dflash(
        Path::new(&model),
        4608,
        12,
        12,
        3,
        &[],
        Some("device"),
        None,
        false,
        None,
    )
    .unwrap();
    let prompt: Vec<u32> = (42..298).cycle().take(4096).collect();
    let first = fingerprint(engine.prefill(&prompt).unwrap());
    assert!(engine._npu.as_ref().unwrap().calls() > 0);
    engine.reset();
    assert_eq!(first, fingerprint(engine.prefill(&prompt).unwrap()));
    println!("prefill {first:?} experts {:?}", engine.expert_residency());
    let mut row = vec![0.0; engine.n_vocab()];
    assert_eq!(row.len(), 248_320);
    let mut sparse = row.clone();
    for (k, n) in [(8, 2), (16, 4), (32, 8), (64, 25)] {
        let ids: Vec<_> = (300..).take(n).collect();
        let mut hidden = vec![0.0; n * engine.ctx.h_dim()];
        let mut hashes = String::new();
        if !check_candidates {
            // Use the ordinary dense verify path as an independent reference
            // for the lazy full rows reconstructed by the plane test.
            let mut logits = vec![0.0; n * row.len()];
            engine
                .ctx
                .verify(&ids, 12, &mut logits, &mut hidden)
                .unwrap();
            for scores in logits.chunks_exact(row.len()) {
                hashes.push_str(&fingerprint(scores).1.unwrap());
            }
            println!("rank {k} width {n} {}", sha256_hex(hashes.as_bytes()));
            engine.ctx.commit(n - 1).unwrap();
            continue;
        }
        let winners = engine
            .ctx
            .verify_topk(&ids, None, 12, k, &mut hidden)
            .unwrap();
        let params = SamplingParams {
            temperature: 0.6,
            top_k: k,
            top_p: 0.9,
            ..Default::default()
        };
        for (i, &winner) in winners[..n].iter().enumerate() {
            engine.ctx.verify_copy_logits_row(i, &mut row).unwrap();
            engine.ctx.verify_candidate_row(i, &mut sparse).unwrap();
            let (id, hash) = fingerprint(&row);
            hashes.push_str(&hash.unwrap());
            assert_eq!(id, winner as u32);
            assert!(sparse.iter().filter(|v| v.is_finite()).count() <= 64 * k as usize);
            assert_eq!(
                sample_distribution(&row, &params),
                sample_distribution(&sparse, &params)
            );
        }
        println!("rank {k} width {n} {}", sha256_hex(hashes.as_bytes()));
        engine.ctx.commit(n - 1).unwrap();
    }
}
