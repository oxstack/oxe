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
    let loaded = model::load::open(path, 4, 512, &options)?;
    let eng = Engine::with_options(
        &loaded.plan,
        &loaded.ws,
        EngineConfig {
            n_ctx: 512,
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
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let path = Path::new(
        args.get(1)
            .ok_or("expected GGUF [prompt length] [decode steps] [gpu|warm-cpu] [compact]")?,
    );
    let n = args.get(2).map_or(Ok(64), |v| v.parse::<usize>())?;
    let steps = args.get(3).map_or(Ok(64), |v| v.parse::<usize>())?;
    if !(1..=512).contains(&n) || steps > 256 || steps + n > 512 {
        return Err("invalid workload".into());
    }
    if args
        .iter()
        .skip(4)
        .any(|s| !matches!(s.as_str(), "gpu" | "compact" | "warm-cpu"))
    {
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
    let mut gpu = model::resident_target(path, compact)?;
    println!("loaded {:?}", gpu.stats());
    let warm = gpu.forward(&prompt, false)?;
    if steps > 0 {
        gpu.forward(&[best(&warm)], false)?;
    }
    gpu.truncate(0);
    let before = gpu.stats().1;
    let start = Instant::now();
    let first = gpu.forward(&prompt, false)?;
    let pp = start.elapsed();
    let mut ids = vec![best(&first)];
    let start = Instant::now();
    for i in 0..steps {
        let v = gpu.forward(&[ids[i]], false)?;
        ids.push(best(&v));
    }
    let tg = start.elapsed();
    assert_eq!(gpu.stats().1 - before, steps + 1);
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
        if steps >= 8 {
            let mut check = || -> Result<Vec<f32>> {
                gpu.truncate(n as u32);
                gpu.forward(&tokens[..8], true)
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
                "verify8 rows/s={} top1={matches}/8",
                8. / elapsed.as_secs_f64()
            );
        }
    }
    Ok(())
}
