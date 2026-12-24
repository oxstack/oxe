//! Isolated GPU benchmark. Never attaches approximate state to a strict Engine.
use model::dflash::DFlash2Model;
use model::engine::{Engine, EngineConfig, EngineOptions};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    path::Path,
    time::{Duration, Instant},
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn hash(ids: &[u32]) -> String {
    let mut h = Sha256::new();
    for id in ids {
        h.update(id.to_le_bytes());
    }
    format!("{:x}", h.finalize())
}
fn record(digest: &mut Sha256, row: &[f32]) {
    for x in row {
        digest.update(x.to_le_bytes());
    }
}
fn best(x: &[f32]) -> u32 {
    x.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
        .unwrap()
        .0 as u32
}
fn cpu(
    path: &Path,
    prompt: &[u32],
    steps: usize,
    fully_warm: bool,
) -> Result<(Vec<u32>, Vec<Vec<f32>>)> {
    let pool =
        sched::Pool::new(&[7, 6, 5, 4], Duration::from_micros(50)).map_err(|e| e.to_string())?;
    let mut options = model::weights::LoadOptions::default();
    if fully_warm {
        options.fault_in = Some(model::weights::FaultIn::new(4, 4 << 20));
    }
    let loaded = model::load::open(path, 4, 2560, &options)?;
    let eng = Engine::with_options(
        &loaded.plan,
        &loaded.ws,
        EngineConfig {
            n_ctx: 2560,
            logits: true,
            trace: false,
            profile: false,
        },
        EngineOptions::default(),
    )?;
    let mut warm = eng.prefill(&pool, prompt, 64).ok_or("warm")?;
    for _ in 0..if fully_warm { steps } else { steps.min(1) } {
        warm = eng.step(&pool, warm);
    }
    eng.reset();
    let now = Instant::now();
    let mut t = eng.prefill(&pool, prompt, 64).ok_or("prefill")?;
    let pp = now.elapsed();
    let mut ids = vec![t];
    let mut logits = vec![eng.logits().to_vec()];
    let mut tg = Duration::ZERO;
    for _ in 0..steps {
        let now = Instant::now();
        t = eng.step(&pool, t);
        tg += now.elapsed();
        ids.push(t);
        logits.push(eng.logits().to_vec());
    }
    println!(
        "CPU pp={} tg={} first={} sha={}",
        prompt.len() as f64 / pp.as_secs_f64(),
        if steps == 0 {
            0.
        } else {
            steps as f64 / tg.as_secs_f64()
        },
        ids[0],
        hash(&ids)
    );
    Ok((ids, logits))
}
struct Embedding<'a> {
    ty: kernels_sys::QType,
    data: &'a [u8],
}
impl Embedding<'_> {
    fn decode(&self, id: u32, out: &mut [f32]) -> std::result::Result<(), String> {
        if id >= 166144 || out.len() != 3072 {
            return Err("invalid embedding".into());
        }
        let bytes = self.ty.row_bytes(3072);
        let start = id as usize * bytes;
        kernels_sys::dequantize_row(
            self.ty,
            self.data
                .get(start..start + bytes)
                .ok_or("short embedding")?,
            out,
        );
        Ok(())
    }
}
fn load_draft<'a>(
    file: &'a gguf::Gguf,
    path: &Path,
    draft_path: &Path,
    ctx: usize,
) -> Result<(sched::Pool, DFlash2Model, Embedding<'a>)> {
    use kernels_sys::QType;
    let t = file
        .header
        .tensor("token_embd.weight")
        .ok_or("missing embedding")?;
    if file.header.architecture() != Some("nanbeige") || t.shape != [3072, 166144] {
        return Err("expected Nanbeige".into());
    }
    let ty = match t.ty.0 {
        8 => QType::Q8_0,
        14 => QType::Q6K,
        12 => QType::Q4K,
        _ => return Err("unsupported embedding".into()),
    };
    let embed = Embedding {
        ty,
        data: file.tensor_data(t),
    };
    let pool =
        sched::Pool::new(&[7, 6, 5, 4], Duration::from_micros(50)).map_err(|e| e.to_string())?;
    let draft = DFlash2Model::load_with_ctx(
        draft_path,
        path,
        44,
        3072,
        166144,
        Some(ctx),
        4,
        false,
        |id, out| embed.decode(id, out),
    )?;
    if !matches!(draft.vocab_mode,model::dflash::DFlash2Vocab::Static(n) if (1..166144).contains(&n))
    {
        return Err("the resident experiment requires the hot vocabulary draft head".into());
    }
    if draft.cfg.tap_hc_mixed || draft.tap_dim() != draft.cfg.tap_layers.len() * 3072 {
        return Err("unsupported draft taps".into());
    }
    Ok((pool, draft, embed))
}

// Benchmark only. Greedy decisions use the approximate GPU target and
// never advance an Engine or export a prefix.
fn speculative(path: &Path, draft_path: &Path, prompt: &[u32], steps: usize) -> Result<()> {
    if prompt.len() > 64 || steps == 0 {
        return Err("expected up to 64 prompt IDs and nonzero steps".into());
    }
    let file = gguf::Gguf::open(path)?;
    let (pool, mut draft, embed) = load_draft(&file, path, draft_path, 512)?;
    let mut gpu = model::resident_target(path, false)?;
    gpu.tap_layers(&draft.cfg.tap_layers)?;
    let mut pos = prompt.len();
    let mut anchor = best(&gpu.forward(prompt, false)?);
    draft.push_target_features(&pool, gpu.taps(), 0, pos);
    draft.observe_tokens(prompt);
    draft.observe_tokens(&[anchor]);
    let mut ids = vec![anchor];
    let mut embedding = vec![0.; 3072];
    let mut blocks = 0;
    let mut proposed = 0;
    let start = Instant::now();
    while ids.len() <= steps {
        embed.decode(anchor, &mut embedding)?;
        let proposal = draft.draft_block(&pool, anchor, &embedding, pos, 7, None);
        let mut block = vec![anchor];
        // Keep the eight-row cooperative kernel on the final partial
        // block. Discard unconsumed inputs along with any rejected suffix.
        block.extend_from_slice(&proposal.tokens[..proposal.len.min(511 - pos)]);
        let logits = gpu.forward(&block, true)?;
        proposed += block.len() - 1;
        blocks += 1;
        let mut committed = 0;
        for row in logits.as_chunks::<166144>().0 {
            anchor = best(row);
            ids.push(anchor);
            committed += 1;
            if ids.len() > steps || block.get(committed) != Some(&anchor) {
                break;
            }
        }
        gpu.truncate((pos + committed) as u32);
        draft.push_target_features(
            &pool,
            &gpu.taps()[..committed * draft.tap_dim()],
            pos,
            committed,
        );
        draft.observe_tokens(&ids[ids.len() - committed..]);
        pos += committed;
    }
    let elapsed = start.elapsed();
    println!(
        "approximate DFlash2 tg={} blocks={blocks} accepted={}/{proposed} sha={}",
        steps as f64 / elapsed.as_secs_f64(),
        steps - blocks,
        hash(&ids)
    );
    Ok(())
}
#[cfg(feature = "f32-reference")]
fn proof(path: &Path, prompt: &[u32]) -> Result<()> {
    if prompt.len() > 64 {
        return Err("reference limited to 64 rows".into());
    }
    let mut rows = vec![];
    {
        let pool = sched::Pool::new(&[7, 6, 5, 4], Duration::from_micros(50))
            .map_err(|e| e.to_string())?;
        let loaded = model::load::open(path, 4, 512, &model::weights::LoadOptions::default())?;
        let mut engine = Engine::new(
            &loaded.plan,
            &loaded.ws,
            EngineConfig {
                n_ctx: 512,
                logits: true,
                trace: false,
                profile: false,
            },
        )?;
        let sha = model::weights::model_sha256_opt(path, &model::weights::cache_dir(None)?, false)?;
        engine.enable_f32_reference(gguf::Gguf::open(path)?, &sha)?;
        for &token in prompt {
            engine.step(&pool, token);
            rows.push(engine.logits().to_vec());
        }
    }
    let file = gguf::Gguf::open(path)?;
    let mut gpu = if file.header.architecture() == Some("minicpm5_moe") {
        let budget = model::weights::mem_available_bytes()
            .ok_or("memory budget unavailable")?
            .saturating_sub(1536 << 20);
        oxe_gpu::resident::Resident::streamed(file, budget)?
    } else {
        model::resident_target(path, false)?
    };
    let y = gpu.forward(prompt, true)?;
    let mut max_kl = 0f64;
    let mut agree = 0;
    for (x, y) in rows.iter().zip(y.chunks_exact(rows[0].len())) {
        agree += usize::from(best(x) == best(y));
        let log_z = |v: &[f32]| {
            let m = f64::from(v[best(v) as usize]);
            m + v
                .iter()
                .map(|&a| (f64::from(a) - m).exp())
                .sum::<f64>()
                .ln()
        };
        let (a, b) = (log_z(x), log_z(y));
        let kl = x
            .iter()
            .zip(y)
            .map(|(&u, &v)| {
                let p = f64::from(u) - a;
                p.exp() * (p - (f64::from(v) - b))
            })
            .sum::<f64>();
        assert!(kl.is_finite());
        max_kl = max_kl.max(kl);
    }
    println!("FP32 top1={agree}/{} max_kl={max_kl}", rows.len());
    Ok(())
}

// Cool outside the timed sections. Check the die sensor before each
// submission because the host cannot suspend work already on the queue.
fn cool(limit: u32) -> Result<()> {
    let zone = std::fs::read_dir("/sys/class/thermal")?
        .flatten()
        .map(|entry| entry.path())
        .find(|p| {
            std::fs::read_to_string(p.join("type")).is_ok_and(|v| v.trim() == "macsmc_soc_die")
        })
        .ok_or("missing Apple Silicon die sensor")?;
    let start = Instant::now();
    loop {
        let temp = std::fs::read_to_string(zone.join("temp"))?
            .trim()
            .parse::<u32>()?;
        if temp < limit {
            return Ok(());
        }
        if start.elapsed() > Duration::from_secs(90) {
            return Err("cooldown timeout".into());
        }
        std::thread::sleep(Duration::from_millis(250));
    }
}

fn relaxed(row: &[f32], pred: u32, cand: u32, tiers: &[u8], delta: f32, lock: f32) -> bool {
    use tokenizer::locks::{token_lock_tier, TOKEN_LOCK_HARD, TOKEN_LOCK_TIGHT};
    if pred == cand {
        return false;
    }
    let scale = match token_lock_tier(tiers, pred).min(token_lock_tier(tiers, cand)) {
        TOKEN_LOCK_HARD => return false,
        TOKEN_LOCK_TIGHT => 0.35,
        _ => 1.0,
    };
    let winner = row[pred as usize];
    let score = row[cand as usize];
    if score < winner - delta * scale {
        return false;
    }
    let second = row
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != pred as usize)
        .map(|(_, v)| *v)
        .fold(f32::NEG_INFINITY, f32::max);
    let eff = delta * scale * (1. - (winner - second).max(0.) / lock).clamp(0., 1.);
    eff > 0. && score >= winner - eff
}

#[test]
fn two_sided_locks() {
    let scores = [1., 0.6];
    for table in [2, 8, 6, 9] {
        assert!(!relaxed(&scores, 0, 1, &[table], 0.8, 3.));
    }
    assert!(relaxed(&scores, 0, 1, &[10], 0.8, 3.));
}

/// Replay the single-user, thinking-disabled Wave 5 requests with Nanbeige's
/// native chat framing. Supply workspace_sam.rs from v0.5.18 as the source.
fn wave(
    path: &Path,
    draft_path: &Path,
    source: &Path,
    mode: &str,
    probe_only: bool,
    width: Option<usize>,
) -> Result<()> {
    use model::dflash::SuffixAutomaton;
    let half = mode == "packed-half";
    let live = mode.starts_with("live-");
    // Apply only the dense verifier margins. The target graph, KV and
    // prefill stay FP32 for every arm. No speculative state is persisted.
    let margin = match mode {
        "live-fast" => Some((0.80, 3.0)),
        "live-turbo" => Some((1.9, 4.5)),
        _ => None,
    };
    let fused = live || mode == "packed-fused";
    use oxe_gpu::resident::{PackedOptions, Resident};

    // All slices end before 7200 characters. Bound input even for an unrelated file.
    use std::io::Read;
    let mut source_text = String::new();
    std::fs::File::open(source)?
        .take(4 * 7200)
        .read_to_string(&mut source_text)?;
    let source = source_text;
    let manifest: serde_json::Value = serde_json::from_str(include_str!(
        "../../../docs/lab-notes/V070-APPLE-M4-PRO-VS-LLAMACPP.json"
    ))?;
    let tok = tokenizer::Tokenizer::from_gguf(path)?;
    let mut cases = vec![];
    for (case, n) in [
        ("prefill2k", 2414),
        ("prose", 54),
        ("code", 65),
        ("edit", 1066),
    ] {
        if live && case == "prefill2k" {
            continue;
        }
        let t = &manifest["prompts"][case];
        let slice = source
            .chars()
            .take(t["slice_chars"].as_u64().unwrap() as usize)
            .collect::<String>();
        let content = t["template"].as_str().unwrap().replace("{slice}", &slice);
        if format!("{:x}", Sha256::digest(content.as_bytes())) != t["sha256"] {
            return Err("Wave 5 prompt digest mismatch".into());
        }
        let content = if live && case == "edit" {
            let edit: serde_json::Value = serde_json::from_str(include_str!(
                "../../../docs/lab-notes/V091-APPLE-M2-LINUX-FINAL.json"
            ))?;
            edit["inputs"]["cold"]["prompt"]
                .as_str()
                .ok_or("missing edit")?
                .to_owned()
        } else {
            content
        };
        let text = format!(
            "<|im_start|>system\n你是南北阁，一款由BOSS直聘自主研发并训练的专业大语言模型。<|im_end|>\n\
             <|im_start|>user\n{content}<|im_end|>\n\
             <|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        let ids = tok.encode(&text, false, true);
        let limit = t["max_tokens"].as_u64().unwrap() as usize;
        if (!(live && case == "edit") && ids.len() != n)
            || ids.len() > 2048 && live
            || !(2..=2560 - n).contains(&limit)
        {
            return Err(format!("{case}: {} prompt IDs, expected {n}", ids.len()).into());
        }
        cases.push((case, ids, if live { 16 } else { limit }));
    }
    let eog = tok.eog_tokens().to_vec();
    let tiers = margin.map(|_| tokenizer::locks::build_token_lock_tiers(&tok));
    drop(tok);
    let file = gguf::Gguf::open(path)?;
    let (pool, mut draft, embed) = load_draft(&file, path, draft_path, 2560)?;
    if mode == "live-turbo" {
        draft.set_fast_vocab_cap(24576);
    }
    let budget = model::weights::mem_available_bytes()
        .ok_or("memory budget unavailable")?
        .saturating_sub(1536 << 20);
    let mut gpu = Resident::packed_with(
        &file,
        budget,
        PackedOptions {
            fp16_kv: !live,
            fp16_prompt: half,
        },
    )?;
    gpu.tap_layers(&draft.cfg.tap_layers)?;
    if fused {
        gpu.fuse_verification()?;
    }
    let mut embedding = vec![0.; 3072];
    if !live {
        probe_widths(&mut gpu, half)?;
    }
    if probe_only {
        return Ok(());
    }

    let mut references = std::collections::HashMap::new();
    for pass in 1..=if live || width.is_some() { 1 } else { 3 } {
        for &(case, ref prompt, limit) in &cases {
            let widths: &[usize] = match width {
                _ if live => &[0, 7, 7, 0],
                Some(0) => &[0, 7, 6, 5, 4, 3, 2, 1],
                _ => &[0, width.unwrap_or(7)],
            };
            for &k in widths {
                let spec = k != 0;
                gpu.truncate(0);
                draft.reset();
                if live {
                    cool(73000)?;
                }
                let now = Instant::now();
                let mut first = vec![];
                // Keep full cooperative tiles when a ragged prompt tail
                // would otherwise force hundreds of independent row dots.
                let mut offset = 0;
                while offset < prompt.len() {
                    let left = (prompt.len() - offset).min(if live { 128 } else { 512 });
                    let count = if left >= 64 {
                        left / 64 * 64
                    } else if left >= 8 {
                        left / 8 * 8
                    } else {
                        left
                    };
                    let chunk = &prompt[offset..offset + count];
                    first = gpu.forward(chunk, false)?;
                    if spec {
                        draft.push_target_features(&pool, gpu.taps(), offset, count);
                    }
                    offset += count;
                }
                let pp = prompt.len() as f64 / now.elapsed().as_secs_f64();
                for warm in [false, true] {
                    if warm && case != "edit" {
                        break;
                    }
                    let mut pos = prompt.len();
                    gpu.truncate(pos as u32);
                    if warm && spec {
                        draft.rewind(pos);
                    }
                    let mut anchor = best(&first);
                    let mut ids = vec![anchor];
                    let mut digest = Sha256::new();
                    record(&mut digest, &first);
                    let mut sam = SuffixAutomaton::new();
                    if spec {
                        sam.extend_slice(prompt);
                        draft.observe_tokens(prompt);
                        draft.observe_tokens(&ids);
                    }
                    let mut hist = [0usize; 8];
                    let mut copies = 0;
                    if live {
                        cool(74500)?;
                    }
                    let start = Instant::now();
                    while ids.len() < limit && !eog.contains(&anchor) {
                        let cap = k.min(2560 - pos - 1).min(limit - ids.len() - 1);
                        let mut proposal = vec![];
                        if spec && cap > 0 {
                            if cap >= 2 && sam.try_draft(anchor, 6, 2, cap, &mut proposal) {
                                copies += 1;
                            } else {
                                embed.decode(anchor, &mut embedding)?;
                                let d =
                                    draft.draft_block(&pool, anchor, &embedding, pos, cap, None);
                                proposal.clear();
                                proposal.extend_from_slice(&d.tokens[..d.len.min(cap)]);
                            }
                        }
                        let mut block = vec![anchor];
                        block.extend(proposal.into_iter().take(cap));
                        let before = gpu.stats().1;
                        let winners = if live && spec && margin.is_none() {
                            gpu.greedy_ids(&block)?
                        } else {
                            let logits = gpu.greedy(&block)?;
                            let mut winners = Vec::new();
                            for (i, row) in logits.as_chunks::<166144>().0.iter().enumerate() {
                                let mut id = best(row);
                                if let (Some((delta, lock)), Some(table), Some(&cand)) =
                                    (margin, &tiers, block.get(i + 1))
                                {
                                    if relaxed(row, id, cand, table, delta, lock) {
                                        id = cand;
                                    }
                                }
                                winners.push(id);
                                if !live {
                                    record(&mut digest, row);
                                }
                                if eog.contains(&id) || block.get(i + 1) != Some(&id) {
                                    break;
                                }
                            }
                            winners
                        };
                        assert_eq!(gpu.stats().1 - before, 1);
                        let mut committed = 0;
                        for id in winners {
                            anchor = id;
                            ids.push(anchor);
                            committed += 1;
                            if eog.contains(&anchor) || block.get(committed) != Some(&anchor) {
                                break;
                            }
                        }
                        // Only consumed inputs enter the histories. The last winner is pending.
                        gpu.truncate((pos + committed) as u32);
                        if spec {
                            draft.push_target_features(
                                &pool,
                                &gpu.taps()[..committed * draft.tap_dim()],
                                pos,
                                committed,
                            );
                            sam.extend_slice(&block[..committed]);
                            draft.observe_tokens(&ids[ids.len() - committed..]);
                        }
                        pos += committed;
                        hist[committed - 1] += 1;
                    }
                    let tg = (ids.len() - 1) as f64 / start.elapsed().as_secs_f64();
                    let hashes = (
                        hash(&ids),
                        (!live).then(|| format!("{:x}", digest.finalize())),
                    );
                    let name = if warm {
                        "edit_warm"
                    } else if case == "edit" {
                        "edit_cold"
                    } else {
                        case
                    };
                    println!(
                        "{}",
                        json!({"k":k,"pass":pass,"case":name,"spec":spec,"n":prompt.len(),"out":ids.len(),"pp":(!warm).then_some(pp),"tg":tg,"ids":hashes.0,"logits":hashes.1,"hist":hist,"sam":copies})
                    );
                    let key = (case, margin.is_some() && spec);
                    if let Some(expected) = references.get(&key) {
                        if expected != &hashes {
                            return Err(format!("parity failure: {name}").into());
                        }
                    } else {
                        references.insert(key, hashes);
                    }
                }
            }
        }
    }
    Ok(())
}

/// Check every packed greedy width against the same sequential GPU history.
/// A fixed prompt and full-logit digest allow comparisons across builds.
fn packed_widths(path: &Path, vector: bool, cache: Option<&String>) -> Result<()> {
    use oxe_gpu::resident::Resident;
    let budget = model::weights::mem_available_bytes()
        .ok_or("memory budget unavailable")?
        .saturating_sub(1536 << 20);
    let file = gguf::Gguf::open(path)?;
    let start = Instant::now();
    let mut gpu = if vector {
        Resident::open(&file, budget, false)?
    } else {
        Resident::packed(&file, budget)?
    };
    #[cfg(target_os = "linux")]
    if let Some(dir) = cache {
        gpu.pipeline_cache(Path::new(dir))?;
    }
    #[cfg(not(target_os = "linux"))]
    if cache.is_some() {
        return Err("pipeline persistence requires Linux".into());
    }
    println!("open_s={}", start.elapsed().as_secs_f64());
    let prompt: Vec<_> = (1024..1088).collect();
    let first = gpu.forward(&prompt, false)?;
    println!(
        "startup_s={} bytes={}",
        start.elapsed().as_secs_f64(),
        gpu.stats().4
    );
    if !first.iter().all(|x| x.is_finite()) {
        return Err("nonfinite prompt logits".into());
    }
    println!("pipeline={:?}", gpu.pipeline_stats());
    if cache.is_some() {
        return Ok(());
    }
    let mut tokens = vec![best(&first)];
    let mut oracle = Vec::with_capacity(16 * first.len());
    let mut digest = Sha256::new();
    for i in 0..16 {
        let profiled = i == 1 && gpu.profile_next().is_ok();
        let t = Instant::now();
        let row = gpu.greedy(&tokens[i..=i])?;
        if profiled {
            println!("profile_wall_us={}", t.elapsed().as_micros());
        }
        if row.len() != first.len() || !row.iter().all(|x| x.is_finite()) {
            return Err(format!("invalid oracle row {i}").into());
        }
        tokens.push(best(&row));
        record(&mut digest, &row);
        oracle.extend(row);
    }
    println!("ids={tokens:?} logits_sha256={:x}", digest.finalize());
    let history = (1..=8)
        .map(|n| gpu.kv_digest(64, n))
        .collect::<Result<Vec<_>>>()?;
    for width in 1..=8 {
        let expected = &oracle[..width * first.len()];
        gpu.truncate(prompt.len() as u32);
        if gpu.stats().0 == 32 {
            if gpu.greedy_ids(&tokens[..width])? != tokens[1..=width] {
                return Err(format!("winner mismatch at width {width}").into());
            }
            if gpu.kv_digest(64, width)? != history[width - 1] {
                return Err(format!("winner KV mismatch at width {width}").into());
            }
        }
        let runs = if width == 1 { 16 } else { 3 };
        let mut elapsed = Duration::ZERO;
        for rep in 0..=runs {
            gpu.truncate(prompt.len() as u32);
            let before = gpu.stats().1;
            let start = Instant::now();
            let rows = gpu.greedy(&tokens[..width])?;
            let dt = start.elapsed();
            if rep != 0 {
                elapsed += dt;
            }
            if rep == 0 && gpu.kv_digest(64, width)? != history[width - 1] {
                return Err(format!("KV mismatch at width {width}").into());
            }
            if gpu.stats().1 != before + 1 {
                return Err("expected one GPU submission".into());
            }
            if rows.len() != expected.len()
                || !rows
                    .iter()
                    .zip(expected)
                    .all(|(x, y)| x.to_bits() == y.to_bits())
            {
                return Err(
                    format!("full-logit mismatch at width {width} repetition {rep}").into(),
                );
            }
        }
        println!(
            "M={width} rows_s={:.3}",
            (width * runs) as f64 / elapsed.as_secs_f64()
        );
    }
    // Replay the cached eight-row recording at a different absolute
    // position after the timed rewind loops, including compact readback.
    if gpu.stats().0 == 32 {
        let suffix = &tokens[8..16];
        let actual = gpu.greedy(suffix)?;
        if !actual
            .iter()
            .map(|x| x.to_bits())
            .eq(oracle[8 * first.len()..].iter().map(|x| x.to_bits()))
        {
            return Err("shifted eight-row replay changed logits".into());
        }
        gpu.truncate(72);
        if gpu.greedy_ids(suffix)? != tokens[9..=16] {
            return Err("shifted winner replay changed tokens".into());
        }
    }
    // Profile separately so timestamp queries do not disable cached replay during timing.
    for width in 3..=8 {
        gpu.truncate(prompt.len() as u32);
        if gpu.profile_next().is_err() {
            break;
        }
        let start = Instant::now();
        let rows = gpu.greedy(&tokens[..width])?;
        println!("M={width} profile_wall_us={}", start.elapsed().as_micros());
        if !rows
            .iter()
            .map(|x| x.to_bits())
            .eq(oracle[..width * first.len()].iter().map(|x| x.to_bits()))
        {
            return Err("profiled replay changed logits".into());
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let path = Path::new(args.get(1).ok_or(
        "expected GGUF [prompt length] [decode steps] [gpu|warm-cpu] [packed|compact|stream] [profile] [q8-act] [q8-attn] or GGUF N STEPS dflash2 DRAFT or GGUF packed-widths|vector-widths [STARTUP_CACHE_DIR] or GGUF thermal-4k or GGUF paced-4k DELAY_MS or GGUF live-fp32|live-fast|live-turbo DRAFT SOURCE or GGUF packed-spec|packed-half|packed-fused DRAFT SOURCE [probe-only|sweep|K]",
    )?);
    if (3..=4).contains(&args.len())
        && matches!(args[2].as_str(), "packed-widths" | "vector-widths")
    {
        return packed_widths(path, args[2] == "vector-widths", args.get(3));
    }
    if (5..=6).contains(&args.len())
        && !(args.len() == 6 && args[2].starts_with("live-"))
        && matches!(
            args[2].as_str(),
            "live-fp32"
                | "live-fast"
                | "live-turbo"
                | "packed-spec"
                | "packed-half"
                | "packed-fused"
        )
    {
        return wave(
            path,
            Path::new(&args[3]),
            Path::new(&args[4]),
            &args[2],
            args.get(5).is_some_and(|v| v == "probe-only"),
            match args.get(5).map(String::as_str) {
                None | Some("probe-only") => None,
                Some("sweep") => Some(0),
                Some(k) => Some(
                    k.parse()
                        .ok()
                        .filter(|n| (1..=7).contains(n))
                        .ok_or("expected K=1..7")?,
                ),
            },
        );
    }
    let thermal = args.len() == 3 && args[2] == "thermal-4k";
    if thermal || (args.len() == 4 && args[2] == "paced-4k") {
        if oxe_gpu::resident::CONTEXT_ROWS < 4096 {
            return Err("build with oxe-gpu/jit-4k".into());
        }
        let delay = if thermal {
            Duration::ZERO
        } else {
            Duration::from_millis(args[3].parse::<u64>()?)
        };
        let file = gguf::Gguf::open(path)?;
        let budget = model::weights::mem_available_bytes()
            .ok_or("unknown budget")?
            .saturating_sub(1536 << 20);
        let mut gpu = oxe_gpu::resident::Resident::packed(&file, budget)?;
        let ids: Vec<u32> = (1024..5120).collect();
        let start = Instant::now();
        let mut pacer = sched::thermal::PrefillPacer::default();
        for (i, chunk) in ids.chunks(if thermal { 32 } else { 256 }).enumerate() {
            if i > 0 {
                std::thread::sleep(delay);
            }
            if thermal {
                pacer.before_chunk(|| false);
            } else {
                cool(64000)?;
            }
            let t = Instant::now();
            let logits = gpu.forward(chunk, false)?;
            println!(
                "chunk={i} seconds={} id={} elapsed={}",
                t.elapsed().as_secs_f64(),
                best(&logits),
                start.elapsed().as_secs_f64()
            );
        }
        return Ok(());
    }
    let n = args.get(2).map_or(Ok(64), |v| v.parse::<usize>())?;
    let steps = args.get(3).map_or(Ok(64), |v| v.parse::<usize>())?;
    if !(1..=2560).contains(&n) || steps > 256 || steps + n > 2560 {
        return Err("invalid workload".into());
    }
    #[cfg(feature = "f32-reference")]
    if args.len() == 5 && args[4] == "proof" && steps == 0 {
        return proof(path, &(1024..1024 + n as u32).collect::<Vec<_>>());
    }
    if args.len() == 6 && args[4] == "dflash2" {
        return speculative(
            path,
            Path::new(&args[5]),
            &(1024..1024 + n as u32).collect::<Vec<_>>(),
            steps,
        );
    }
    if args.iter().skip(4).any(|s| {
        !matches!(
            s.as_str(),
            "packed" | "q8-act" | "q8-attn" | "stream" | "profile" | "gpu" | "compact" | "warm-cpu"
        )
    }) {
        return Err("unknown option".into());
    }
    let compact = args.iter().skip(4).any(|s| s == "compact");
    let prompt: Vec<_> = (1024..1024 + n as u32).collect();
    if args.iter().skip(4).any(|s| s == "warm-cpu") {
        if args.len() != 5 {
            return Err("warm-cpu must run alone".into());
        }
        cpu(path, &prompt, steps, true)?;
        return Ok(());
    }
    if compact {
        println!("Approximate MiniCPM5 routed Q4_K weights reduced to 3-bit midpoints");
    }
    let reference = if !args.iter().skip(4).any(|s| s == "gpu") {
        Some(cpu(path, &prompt, steps, false)?)
    } else {
        None
    };
    let stream = args.iter().skip(4).any(|s| s == "stream");
    let packed = args.iter().skip(4).any(|s| s == "packed");
    let mut gpu = if stream || packed {
        if compact || (stream && packed) {
            return Err("choose one weight layout".into());
        }
        let budget = model::weights::mem_available_bytes()
            .ok_or("memory budget unavailable")?
            .saturating_sub(1536 << 20);
        let file = gguf::Gguf::open(path)?;
        if packed {
            oxe_gpu::resident::Resident::packed(&file, budget)?
        } else {
            oxe_gpu::resident::Resident::streamed(file, budget)?
        }
    } else {
        model::resident_target(path, compact)?
    };
    let act = args.iter().skip(4).any(|s| s == "q8-act");
    let attn = args.iter().skip(4).any(|s| s == "q8-attn");
    if act || attn {
        gpu.round_inputs(act, attn)?;
    }
    println!("loaded {:?}", gpu.stats());
    if args.iter().skip(4).any(|s| s == "profile") {
        gpu.profile_next()?;
        let prompt_logits = gpu.forward(&prompt, false)?;
        if steps > 0 {
            gpu.profile_next()?;
            gpu.forward(&[best(&prompt_logits)], false)?;
        }
        gpu.truncate(0);
    }
    let warm = gpu.forward(&prompt, false)?;
    if steps > 0 {
        gpu.forward(&[best(&warm)], false)?;
    }
    gpu.truncate(0);
    if stream && n > 512 {
        // Single-batch calls use router readback instead of the multi-batch
        // checkpoint schedule. Compare every logit before timing either path.
        for (i, chunk) in prompt.chunks(512).enumerate() {
            let row = gpu.forward(chunk, false)?;
            if (i + 1) * 512 >= n {
                assert_eq!(warm, row, "streaming schedule changed final logits");
            }
        }
        gpu.truncate(0);
    }
    let before = gpu.stats().1;
    let start = Instant::now();
    let first = gpu.forward(&prompt, false)?;
    let pp = start.elapsed();
    assert_eq!(warm, first, "GPU prefill was not repeatable");
    let mut ids = vec![best(&first)];
    let start = Instant::now();
    for i in 0..steps {
        let v = gpu.forward(&[ids[i]], false)?;
        ids.push(best(&v));
    }
    let tg = start.elapsed();
    assert_eq!(
        gpu.stats().1 - before,
        gpu.submissions_for(n) + steps * gpu.submissions_for(1)
    );
    println!(
        "GPU pp={} tg={} first={} sha={} stats={:?}",
        n as f64 / pp.as_secs_f64(),
        if steps == 0 {
            0.
        } else {
            steps as f64 / tg.as_secs_f64()
        },
        ids[0],
        hash(&ids),
        gpu.stats()
    );
    if let Some((tokens, logits)) = reference {
        let mut max = 0f32;
        let mut agree = 0;
        let mut cosine = 1f64;
        gpu.truncate(n as u32);
        for (i, x) in logits.iter().enumerate() {
            let y = if i == 0 {
                first.clone()
            } else {
                gpu.forward(&[tokens[i - 1]], false)?
            };
            assert_eq!(x.len(), y.len());
            agree += usize::from(best(&y) == tokens[i]);
            let (mut xx, mut xy, mut yy) = (0., 0., 0.);
            for (&a, &b) in x.iter().zip(&y) {
                assert!(a.is_finite());
                max = max.max((a - b).abs());
                let (a, b) = (f64::from(a), f64::from(b));
                xx += a * a;
                xy += a * b;
                yy += b * b;
            }
            assert!(xx * yy > 0.);
            cosine = cosine.min(xy / (xx * yy).sqrt());
        }
        println!(
            "same history max_abs={max} min_cos={cosine} top1={agree}/{} greedy_equal={}",
            tokens.len(),
            tokens == ids
        );
        for width in [8, 16] {
            if steps < width {
                continue;
            }
            let mut check = || -> Result<Vec<f32>> {
                gpu.truncate(n as u32);
                gpu.forward(&tokens[..width], true)
            };
            check()?;
            let start = Instant::now();
            let v = check()?;
            let elapsed = start.elapsed();
            let matches = v
                .chunks_exact(first.len())
                .zip(&tokens[1..])
                .filter(|(row, id)| best(row) == **id)
                .count();
            println!(
                "verify{width} rows/s={} top1={matches}/{width}",
                width as f64 / elapsed.as_secs_f64()
            );
        }
    }
    Ok(())
}

fn probe_widths(gpu: &mut oxe_gpu::resident::Resident, half: bool) -> Result<()> {
    // Exercise every width with identical forced histories, including a
    // changed future suffix. Truncation must mask all earlier surplus writes.
    let probe: Vec<_> = (1024..1280).collect();
    gpu.forward(&probe, false)?;
    let forced = &probe[..8];
    for width in [1, 8] {
        gpu.truncate(256);
        gpu.profile_next()?;
        let before = gpu.stats().1;
        gpu.greedy(&forced[..width])?;
        assert_eq!(gpu.stats().1 - before, 1);
    }
    gpu.truncate(256);
    let mut oracle = vec![];
    let mut taps = vec![];
    for &id in forced {
        oracle.extend(gpu.greedy(&[id])?);
        taps.extend_from_slice(gpu.taps());
    }
    for width in 2..=8 {
        gpu.truncate(256);
        let rows = gpu.greedy(&forced[..width])?;
        if !gpu
            .taps()
            .iter()
            .zip(&taps)
            .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits())
        {
            return Err(format!("forced tap mismatch at {width}").into());
        }
        if !rows
            .iter()
            .zip(&oracle)
            .all(|(x, y)| x.to_bits() == y.to_bits())
        {
            return Err(format!("forced history mismatch at {width}").into());
        }
        gpu.truncate(256);
        let mut changed = forced[..width].to_vec();
        changed[width - 1] += 1;
        if !gpu.greedy(&changed)?[..(width - 1) * 166144]
            .iter()
            .zip(&oracle)
            .all(|(x, y)| x.to_bits() == y.to_bits())
        {
            return Err("future input changed causal prefix".into());
        }
    }
    for pass in 1..=3 {
        gpu.truncate(0);
        let start = Instant::now();
        let row = gpu.forward(&probe, false)?;
        println!(
            "{}",
            json!({"probe":256,"pass":pass,"fp16_prompt":half,"pp":256./start.elapsed().as_secs_f64(),"first":best(&row),"forced_widths":7,"gpu_bytes":gpu.stats().4})
        );
    }
    Ok(())
}
