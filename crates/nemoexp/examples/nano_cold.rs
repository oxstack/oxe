//! Fresh-session Nano benchmark. Run once per ABBA leg with the checkpoint
//! directory as the only argument. Hash every raw logit, including prefill.
use std::{path::PathBuf, time::Instant};

fn main() -> Result<(), String> {
    let path = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("expected checkpoint directory")?,
    );
    let mut session = nemoexp::NemoSession::open(&path, 2048, 16 << 30)?;
    let prompt: Vec<_> = (0..16).map(|i| 1000 + i * 73).collect();
    let start = Instant::now();
    let mut row = session.prefill(&prompt)?;
    println!("prefill={:?} {}", start.elapsed(), session.stats());
    let mut hash = blake3::Hasher::new();
    let before = session.expert_counters();
    let start = Instant::now();
    for step in 0..=8 {
        if !row.iter().all(|x| x.is_finite()) {
            return Err("nonfinite logits".into());
        }
        for x in row.iter() {
            hash.update(&x.to_le_bytes());
        }
        if step < 8 {
            let token = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .and_then(|(i, _)| u32::try_from(i).ok())
                .ok_or("invalid vocabulary")?;
            row = session.decode(token)?;
        }
    }
    println!(
        "decode={:?} misses={} logits={} {}",
        start.elapsed(),
        session.expert_counters()[0] - before[0],
        hash.finalize(),
        session.stats()
    );
    Ok(())
}
