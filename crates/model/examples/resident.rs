//! Isolated GPU benchmark. Never attaches approximate state to a strict Engine.
use model::engine::{Engine, EngineConfig, EngineOptions};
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
// Benchmark only. Greedy decisions use the approximate GPU target and
// never advance an Engine or export a prefix.
fn speculative(path: &Path, draft_path: &Path, prompt: &[u32], steps: usize) -> Result<()> {
    use kernels_sys::QType;
    use model::dflash::DFlash2Model;
    if prompt.len() > 64 || steps == 0 {
        return Err("expected up to 64 prompt IDs and nonzero steps".into());
    }
    let file = gguf::Gguf::open(path)?;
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
    let data = file.tensor_data(t);
    let embed = |id: u32, out: &mut [f32]| -> std::result::Result<(), String> {
        if id >= 166144 || out.len() != 3072 {
            return Err("invalid embedding".into());
        }
        let bytes = ty.row_bytes(3072);
        let start = id as usize * bytes;
        kernels_sys::dequantize_row(
            ty,
            data.get(start..start + bytes).ok_or("short embedding")?,
            out,
        );
        Ok(())
    };
    let pool =
        sched::Pool::new(&[7, 6, 5, 4], Duration::from_micros(50)).map_err(|e| e.to_string())?;
    let mut draft = DFlash2Model::load_with_ctx(
        draft_path,
        path,
        44,
        3072,
        166144,
        Some(512),
        4,
        false,
        embed,
    )?;
    if !matches!(draft.vocab_mode,model::dflash::DFlash2Vocab::Static(n) if n<166144) {
        return Err("the resident experiment requires the hot vocabulary draft head".into());
    }
    if draft.cfg.tap_hc_mixed || draft.tap_dim() != draft.cfg.tap_layers.len() * 3072 {
        return Err("unsupported draft taps".into());
    }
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
        embed(anchor, &mut embedding)?;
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

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let path = Path::new(args.get(1).ok_or(
        "expected GGUF [prompt length] [decode steps] [gpu|warm-cpu] [packed|compact|stream] [profile] [q8-act] [q8-attn] or GGUF N STEPS dflash2 DRAFT",
    )?);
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
