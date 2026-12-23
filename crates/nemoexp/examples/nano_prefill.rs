//! Local Nano prefill and greedy replay measurement. Pass a checkpoint directory,
//! an available memory budget in GiB and optional prompt lengths. Repeated
//! lengths reuse the expert cache after resetting sequence state. Session
//! counters are cumulative and include any preceding decode steps.
use std::{path::Path, time::Instant};

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let model = args
        .next()
        .ok_or("expected MODEL BUDGET_GIB [LENGTH ...]")?;
    let budget = args
        .next()
        .and_then(|v| v.parse::<u64>().ok())
        .and_then(|v| v.checked_mul(1 << 30))
        .ok_or("invalid memory budget")?;
    let mut lengths = args
        .map(|v| {
            v.parse::<u32>()
                .ok()
                .filter(|n| (1..=2016).contains(n))
                .ok_or("expected prompt length 1..2016")
        })
        .collect::<Result<Vec<_>, _>>()?;
    if lengths.is_empty() {
        lengths.extend([256, 256, 1024, 1024]);
    }
    let mut session = nemoexp::NemoSession::open(Path::new(&model), 2048, budget)?;
    for n in lengths {
        session.reset();
        let prompt: Vec<_> = (0..n).map(|i| 1000 + (i * 73) % 2400).collect();
        let start = Instant::now();
        let logits = session.prefill(&prompt)?;
        let elapsed = start.elapsed();
        if !logits.iter().all(|v| v.is_finite()) {
            return Err("nonfinite prefill logits".into());
        }
        println!(
            "n={n} pp={} {}",
            f64::from(n) / elapsed.as_secs_f64(),
            session.stats()
        );
        let mut token = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .and_then(|(i, _)| u32::try_from(i).ok())
            .ok_or("invalid output vocabulary")?;
        let before = session.expert_counters();
        let mut ids = Vec::with_capacity(32);
        let start = Instant::now();
        for _ in 0..32 {
            ids.push(token);
            token = session.decode_top1(token)?.0;
        }
        let rate = 32. / start.elapsed().as_secs_f64();
        let after = session.expert_counters();
        let [misses, hits, cold, us]: [u64; 4] = std::array::from_fn(|i| after[i] - before[i]);
        println!(
            "decode={rate} misses={misses} hits={hits} cold={cold} hmx_gdp_dsp_ms={} {ids:?} {}",
            us as f64 / 1000.,
            session.stats()
        );
    }
    Ok(())
}
