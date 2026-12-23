//! Local Nano replay probe. Usage: nano_spectral MODEL fixture|text [:fast]
//! Both prompts prefill strictly. Replay the greedy inputs from that snapshot
//! to compare complete logit rows at identical positions, including after fast.
use std::{
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

static STOP: AtomicBool = AtomicBool::new(false);

#[cfg(target_os = "linux")]
extern "C" fn terminate(_: i32) {
    STOP.store(true, Ordering::Relaxed);
}

fn check() -> Result<(), String> {
    if STOP.load(Ordering::Relaxed) {
        Err("termination requested".into())
    } else {
        Ok(())
    }
}

fn prompt(model: &Path, kind: &str) -> Result<Vec<u32>, String> {
    match kind {
        "fixture" => Ok((0..268).map(|i| 1000 + (i * 73) % 2400).collect()),
        "text" => {
            let tok = tokenizer::Tokenizer::from_tekken(model.join("tekken.json"))
                .map_err(|e| e.to_string())?;
            let mut text = String::from(
                r#"<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]Compare the following measurements of a storage cache. Each row lists a working set in MiB, the number of requests and the hit count."#,
            );
            for i in 0..14 {
                text.push_str(&format!(
                    "\n{} MiB, 1000 requests, {} hits",
                    64 * (i + 1),
                    990 - 3 * i * i
                ));
            }
            text.push_str("\nExplain the trend in two sentences and identify the first working set with a hit rate below 80 percent.[/INST]");
            Ok(tok.encode(&text, false, true))
        }
        _ => Err("expected fixture or text".into()),
    }
}

fn best(x: &[f32]) -> u32 {
    x.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32
}

fn top5(row: &[f32]) -> Vec<usize> {
    let mut rank: Vec<_> = (0..row.len()).collect();
    if row.len() > 5 {
        rank.select_nth_unstable_by(4, |&i, &j| row[j].total_cmp(&row[i]).then(i.cmp(&j)));
        rank.truncate(5);
    }
    rank
}

fn log_normalizer(x: &[f32]) -> f64 {
    let m = f64::from(x[best(x) as usize]);
    m + x
        .iter()
        .map(|&v| (f64::from(v) - m).exp())
        .sum::<f64>()
        .ln()
}

fn quality(phase: &str, reference: &[Vec<f32>], scores: &[Vec<f32>]) -> Result<(), String> {
    assert_eq!(reference.len(), scores.len());
    let mut different = 0;
    let mut kl = 0.;
    let mut max_kl = 0f64;
    let mut overlap = 0;
    let mut matches = 0;
    for (a, b) in reference.iter().zip(scores) {
        assert_eq!(a.len(), b.len());
        different += a
            .iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        let tb = top5(b);
        matches += usize::from(best(a) == best(b));
        overlap += top5(a).iter().filter(|i| tb.contains(i)).count();
        let za = log_normalizer(a);
        let zb = log_normalizer(b);
        let k = a
            .iter()
            .zip(b)
            .map(|(&x, &y)| {
                let lp = f64::from(x) - za;
                lp.exp() * (lp - (f64::from(y) - zb))
            })
            .sum::<f64>();
        if !k.is_finite() {
            return Err("nonfinite KL".into());
        }
        kl += k;
        max_kl = max_kl.max(k);
    }
    let n = reference.len();
    println!("quality={phase} diff={different} mean_kl={:e} max_kl={max_kl:e} top5={overlap}/{} top1={matches}/{n}",kl/n as f64,5*n);
    if !phase.starts_with("fast") && different != 0 {
        return Err("strict mismatch".into());
    }
    Ok(())
}

fn main() -> Result<(), String> {
    #[cfg(target_os = "linux")]
    // SAFETY: install a flag-only handler before opening FastRPC.
    if unsafe { libc::signal(libc::SIGTERM, terminate as *const () as usize) } == libc::SIG_ERR {
        return Err("cannot install termination handler".into());
    }
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("expected MODEL fixture|text [:fast]")?;
    let path = Path::new(&path);
    let kind = args.next().ok_or("missing prompt kind")?;
    let fast = match args.next().as_deref() {
        None => false,
        Some(":fast") => true,
        _ => return Err("expected :fast".into()),
    };
    let prompt = prompt(path, &kind)?;
    let length = if kind == "fixture" { 16 } else { 24 };
    let start = Instant::now();
    let mut s = nemoexp::NemoSession::open(path, 512, 20 << 30)?;
    println!("load_s={:.3} {}", start.elapsed().as_secs_f64(), s.stats());
    check()?;
    let start = Instant::now();
    let pre = s.prefill(&prompt)?;
    let sec = start.elapsed().as_secs_f64();
    if !pre.iter().all(|v| v.is_finite()) {
        return Err("nonfinite prompt logits".into());
    }
    println!(
        "pp={:.5} n={} pre={} {}",
        prompt.len() as f64 / sec,
        prompt.len(),
        blake3::hash(bytemuck::cast_slice(&pre)),
        s.stats()
    );
    let snap = s.snapshot();
    let mut reference = Vec::new();
    let mut ids = Vec::new();
    // For text, pay first-use sketch construction before timing the
    // strict / fast / fast / strict warm comparison.
    let phases: &[&str] = match (fast, kind.as_str()) {
        (false, _) => &["strict", "warm"],
        (true, "text") => &[
            "strict",
            "fast_setup",
            "warm",
            "fast",
            "fast_warm",
            "restore",
        ],
        (true, _) => &["strict", "warm", "fast", "fast_warm", "restore"],
    };
    for &phase in phases {
        check()?;
        s.restore(&snap)?;
        s.set_spectral_decode(phase.starts_with("fast"));
        let before = s.expert_counters();
        let mut token = best(&pre);
        let mut scores = Vec::new();
        let start = Instant::now();
        for t in 0..length {
            check()?;
            if phase == "strict" {
                ids.push(token);
            }
            let row = s.decode(ids[t])?;
            token = best(&row);
            scores.push(row);
        }
        let sec = start.elapsed().as_secs_f64();
        let diff = s.expert_counters()[0] - before[0];
        let mut hash = blake3::Hasher::new();
        for row in &scores {
            if !row.iter().all(|v| v.is_finite()) {
                return Err("nonfinite decode logits".into());
            }
            hash.update(bytemuck::cast_slice(row));
        }
        println!(
            "phase={phase} tps={:.5} misses={diff} hash={} {}",
            length as f64 / sec,
            hash.finalize(),
            s.stats()
        );
        if phase == "strict" {
            reference = scores;
            println!("greedy={ids:?}");
        } else {
            quality(phase, &reference, &scores)?;
        }
    }
    drop(s);
    println!("closed");
    Ok(())
}
