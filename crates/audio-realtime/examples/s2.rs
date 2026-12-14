use audio_realtime::s2::Model;
use std::{path::Path, time::Instant};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let root = args
        .next()
        .ok_or("s2 <shard directory|--synthetic> <frame count> <token IDs...>")?;
    let frames = args.next().ok_or("expected frame count")?.parse()?;
    let prompt = args.map(|s| s.parse()).collect::<Result<Vec<_>, _>>()?;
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
    let start = Instant::now();
    let mut last = start;
    model.generate(&pool, &prompt, frames, |codes| {
        let now = Instant::now();
        println!(
            "frame_ms={:.3} codes={codes:?}",
            (now - last).as_secs_f64() * 1000.
        );
        last = now;
        true
    })?;
    Ok(())
}
