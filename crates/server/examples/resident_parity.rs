//! Isolated GPU-prefill + strict CPU decode proof. Never serves or persists KV.
use server::{engine::Engine, oxe_engine::OxeEngine, sampling::argmax};
use sha2::{Digest, Sha256};
use std::{path::Path, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    let path = Path::new(args.get(1).ok_or("expected model [draft] [--rows N]")?);
    let (draft, rows) = match &args[2..] {
        [] => (None, 512),
        [draft] => (Some(Path::new(draft)), 512),
        [flag, n] if flag == "--rows" => (None, n.parse::<usize>()?),
        [draft, flag, n] if flag == "--rows" => (Some(Path::new(draft)), n.parse()?),
        _ => return Err("expected model [draft] [--rows N]".into()),
    };
    if !(128..=2560).contains(&rows) {
        return Err("expected 128..=2560 prompt rows".into());
    }
    let mut e = OxeEngine::open_head(
        path,
        draft,
        &[7, 6, 5, 4],
        None,
        512,
        (rows + 128).max(1024).next_multiple_of(64),
        if draft.is_some() { 7 } else { 0 },
    )?;
    let prompt: Vec<_> = (1024..1024 + rows as u32).collect();
    if !e.resident_prompt(prompt.len()) {
        return Err("resident graph is not active".into());
    }
    let identity = e.state_id().ok_or("missing resident state identity")?;
    assert!(identity.ends_with(" spirv-v5"));
    let mut previous = None;
    for _ in 0..2 {
        e.reset();
        let start = Instant::now();
        let mut token = argmax(e.prefill_resident(&prompt)?);
        let pp = start.elapsed();
        assert_eq!(e.state_id().as_ref(), Some(&identity));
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
            rows as f64 / pp.as_secs_f64(),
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
