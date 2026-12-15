//! Isolated GPU-prefill + strict CPU decode proof. Never serves or persists KV.
use server::{engine::Engine, oxe_engine::OxeEngine, sampling::argmax};
use sha2::{Digest, Sha256};
use std::{path::Path, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let path = Path::new(args.get(1).ok_or("expected model [draft]")?);
    let draft = args.get(2).map(Path::new);
    let mut e = OxeEngine::open_head(
        path,
        draft,
        &[7, 6, 5, 4],
        None,
        512,
        1024,
        if draft.is_some() { 7 } else { 0 },
    )?;
    let prompt: Vec<_> = (1024..1536).collect();
    if !e.resident_prompt(prompt.len()) {
        return Err("resident graph is not active".into());
    }
    let mut previous = None;
    for _ in 0..2 {
        e.reset();
        let start = Instant::now();
        let mut token = argmax(e.prefill_resident(&prompt)?);
        let pp = start.elapsed();
        let mut ids = vec![token];
        let start = Instant::now();
        while ids.len() < 65 {
            if draft.is_some() {
                let (extra, winners) = e.decode_spec_argmax(token)?.ok_or("inactive draft")?;
                assert_eq!(extra, winners[..winners.len() - 1]);
                ids.extend_from_slice(&winners);
                token = *winners.last().unwrap();
            } else {
                token = e.decode_argmax(token)?;
                ids.push(token);
            }
        }
        let elapsed = start.elapsed();
        let mut hash = Sha256::new();
        for &id in &ids[..65] {
            hash.update(id.to_le_bytes());
        }
        println!(
            "pp={} tg={} first={} sha={:x}",
            512. / pp.as_secs_f64(),
            (ids.len() - 1) as f64 / elapsed.as_secs_f64(),
            ids[0],
            hash.finalize()
        );
        ids.truncate(65);
        if let Some(last) = previous {
            assert_eq!(last, ids);
        }
        previous = Some(ids);
    }
    Ok(())
}
