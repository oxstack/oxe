use audio_realtime::s2::{Depth, Model};
use std::{path::Path, time::Instant};

/// S2-Pro research runner allocates ~4.6 GB of resident Q8 weights plus scratch.
const S2_HEADROOM_BYTES: u64 = 5_500_000_000;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let root = args
        .next()
        .ok_or("s2 <shard directory|--synthetic> <frame count> <token IDs...>")?;
    let frames = args.next().ok_or("expected frame count")?.parse()?;
    let prompt = args.map(|s| s.parse()).collect::<Result<Vec<_>, _>>()?;
    let headroom = oxe_supervisor::memory::image_headroom()?;
    if headroom < S2_HEADROOM_BYTES {
        return Err(format!(
            "insufficient memory headroom for S2-Pro research model: {} MiB available, need at least {} MiB",
            headroom >> 20,
            S2_HEADROOM_BYTES >> 20,
        )
        .into());
    }
    let load = Instant::now();
    let model = if root == "--synthetic" {
        Model::synthetic()
    } else {
        Model::open(Path::new(&root))?
    };
    eprintln!(
        "synthetic={} load_s={:.3}",
        root == "--synthetic",
        load.elapsed().as_secs_f64()
    );
    let mut cpus = sched::online_allowed_cpus();
    cpus.truncate(8);
    let pool = sched::Pool::new(&cpus, std::time::Duration::from_micros(200))?;
    let mut reference = None;
    for mode in [Depth::Serial, Depth::Paired, Depth::Verify] {
        let mut output = Vec::new();
        let start = Instant::now();
        let mut last = start;
        model.generate(&pool, &prompt, frames, mode, |codes| {
            output.push(codes);
            let now = Instant::now();
            println!(
                "{mode:?} frame_ms={:.3} codes={codes:?}",
                (now - last).as_secs_f64() * 1000.
            );
            last = now;
            true
        })?;
        if let Some(v) = &reference {
            if v != &output {
                return Err("Q8 parity failure".into());
            }
        } else if output.is_empty() {
            return Err("no frames before end token".into());
        } else {
            reference = Some(output);
        }
    }
    Ok(())
}
