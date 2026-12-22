//! Inspect admission without mapping payloads, or time strict CPU prefill/steps.
//! cargo run -p qwen4exp --release --example fitq-qwen4 -- MODEL resident 24 [TOKEN ...]
#[cfg(target_os = "linux")]
fn main() -> std::io::Result<()> {
    use qwen4exp::{
        fitq_admission::{FitqAdmissionEstimate, FitqExpertResidency},
        fitq_draft::greedy,
        fitq_experts::Executor,
        fitq_model::FitqModel,
        FitqQwen4Engine,
    };
    use std::{io::Error, path::Path, time::Instant};
    let usage = || Error::other("usage: fitq-qwen4 MODEL resident|streamed BUDGET_GiB [TOKEN ...]");
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or_else(usage)?;
    let mode = match args.next().as_deref() {
        Some("resident") => FitqExpertResidency::Resident,
        Some("streamed") => FitqExpertResidency::Streamed { hot_bytes: 4 << 30 },
        _ => return Err(usage()),
    };
    let budget = args
        .next()
        .and_then(|s| s.parse::<u64>().ok())
        .and_then(|n| n.checked_mul(1 << 30))
        .ok_or_else(usage)?;
    let tokens = args
        .take(2049)
        .map(|s| s.parse::<u32>().map_err(|_| usage()))
        .collect::<Result<Vec<_>, _>>()?;
    if tokens.len() > 2040 {
        return Err(usage());
    }
    let model = FitqModel::open(Path::new(&path), false)?;
    let plan = FitqAdmissionEstimate::new(model.active_weights()?, mode, 2048, 2 << 30, false)?;
    println!("{plan:?}");
    plan.admit(budget)?;
    if tokens.is_empty() {
        return Ok(());
    }
    let views = model.load()?;
    let prior = model.reply_prior()?;
    let mut session = FitqQwen4Engine::new(&views, mode, prior.as_deref(), false)?;
    let start = Instant::now();
    let mut logits = session.prefill(&mut Executor::Cpu, &tokens)?;
    println!("prefill: {} tokens in {:?}", tokens.len(), start.elapsed());
    let start = Instant::now();
    for _ in 0..8 {
        let tok = greedy(&logits)?;
        println!("{tok}");
        logits = session.step(tok as u32)?;
    }
    println!("8 steps in {:?}", start.elapsed());
    assert_eq!(fitq::counters::scalar_fallbacks(), 0);
    Ok(())
}
#[cfg(not(target_os = "linux"))]
fn main() {
    panic!("FITQ direct I/O requires Linux")
}
