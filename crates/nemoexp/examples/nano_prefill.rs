//! Local Nano prefill and greedy replay measurement. Pass a checkpoint directory,
//! an available memory budget in GiB and optional prompt lengths. Repeated
//! lengths reuse the expert cache after resetting sequence state. Session
//! counters are cumulative and include any preceding decode steps.
use std::{path::Path, time::Instant};

use std::sync::atomic::{AtomicBool, Ordering};

static STOP: AtomicBool = AtomicBool::new(false);

#[cfg(target_os = "linux")]
extern "C" fn terminate(_: i32) {
    STOP.store(true, Ordering::Relaxed);
}

fn read_bytes() -> Option<u64> {
    std::fs::read_to_string("/proc/self/io")
        .ok()?
        .lines()
        .find_map(|l| l.strip_prefix("read_bytes: ")?.parse().ok())
}

fn report_decode(phase: &str, io: Option<u64>, before: [u64; 4], after: [u64; 4], rounds: usize) {
    let hits = after[1] - before[1];
    let routes = hits + after[0] - before[0];
    let bytes = read_bytes().zip(io).and_then(|(a, b)| a.checked_sub(b));
    let traffic = bytes.map_or_else(
        || "unavailable".to_string(),
        |n| format!("{:.3}", n as f64 / 32e6),
    );
    println!(
        "{phase} A={:.3} hit_pct={:.3} read_MB_per_tok={traffic}",
        32. / rounds as f64,
        hits as f64 * 100. / routes.max(1) as f64
    );
}

fn main() -> Result<(), String> {
    #[cfg(target_os = "linux")]
    // SAFETY: this standalone process installs a lock-free flag before opening FastRPC.
    if unsafe { libc::signal(libc::SIGTERM, terminate as *const () as usize) } == libc::SIG_ERR {
        return Err("cannot install termination handler".into());
    }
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
        if STOP.load(Ordering::Relaxed) {
            break;
        }
        session.reset();
        let io = read_bytes();
        let prompt: Vec<_> = (0..n).map(|i| 1000 + (i * 73) % 2400).collect();
        let start = Instant::now();
        let logits = session.prefill(&prompt)?;
        let elapsed = start.elapsed();
        if let Some(bytes) = read_bytes().zip(io).and_then(|(a, b)| a.checked_sub(b)) {
            println!(
                "read_bytes={bytes} read_MBps={:.2} nvme_gbps={:.3}",
                bytes as f64 / elapsed.as_secs_f64() / 1e6,
                bytes as f64 / elapsed.as_secs_f64() / 1e9
            );
        }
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
        let snapshot = session.snapshot();
        let before = session.expert_counters();
        let io = read_bytes();
        let mut ids = Vec::with_capacity(32);
        let start = Instant::now();
        for _ in 0..32 {
            if STOP.load(Ordering::Relaxed) {
                return Ok(());
            }
            ids.push(token);
            token = session.decode_top1(token)?.0;
        }
        let rate = 32. / start.elapsed().as_secs_f64();
        let after = session.expert_counters();
        report_decode("plain", io, before, after, 32);
        let [misses, hits, cold, us]: [u64; 4] = std::array::from_fn(|i| after[i] - before[i]);
        println!(
            "decode={rate} misses={misses} hits={hits} cold={cold} hmx_gdp_dsp_ms={} {ids:?} {}",
            us as f64 / 1000.,
            session.stats()
        );
        session.restore(&snapshot)?;
        let mut replay = Vec::with_capacity(32);
        let mut next = ids[0];
        let before = session.expert_counters();
        let io = read_bytes();
        let mut rounds = 0;
        let start = Instant::now();
        while replay.len() < 32 {
            if STOP.load(Ordering::Relaxed) {
                return Ok(());
            }
            let history = session.tokens();
            let remaining = 31 - replay.len();
            let cycle = session.cycle_draft(next, remaining);
            let limit = remaining.min(if cycle.is_some() { 11 } else { 7 });
            // Propose continuations only from committed history.
            let copy = cycle.unwrap_or_else(|| {
                history
                    .windows(4)
                    .rposition(|w| w[..3] == history[history.len() - 3..] && w[3] == next)
                    .map(|i| {
                        history[i + 4..]
                            .iter()
                            .take(limit)
                            .copied()
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default()
            });
            let (extra, rows) = session.burst(next, &copy, limit)?;
            replay.push(next);
            replay.extend(extra);
            rounds += 1;
            next = rows
                .last()
                .ok_or("empty verification")?
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .ok_or("empty logits")?
                .0 as u32;
        }
        let spec = 32. / start.elapsed().as_secs_f64();
        report_decode("replay", io, before, session.expert_counters(), rounds);
        if replay != ids {
            return Err(format!("strict mismatch {replay:?}"));
        }
        println!("spec={spec} rounds={rounds} strict=32/32");
    }
    drop(session);
    println!("session closed stop={}", STOP.load(Ordering::Relaxed));
    Ok(())
}
