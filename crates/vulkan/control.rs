#![allow(dead_code)]
#[path = "../gpu/src/resident.rs"]
mod resident;
#[path = "../gpu/src/spirv_jit.rs"]
mod spirv_jit;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let f = gguf::Gguf::open(
        std::env::args_os()
            .nth(1)
            .ok_or("expected Nanbeige Q6_K GGUF")?,
    )?;
    let mem = std::fs::read_to_string("/proc/meminfo")?
        .lines()
        .find(|s| s.starts_with("MemAvailable:"))
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse::<u64>()?
        * 1024;
    let mut g = resident::Resident::packed_with(
        &f,
        mem.saturating_sub(1536 << 20),
        resident::PackedOptions {
            fp16_kv: true,
            fp16_prompt: false,
        },
    )?;
    let prompt: Vec<_> = (1024..1088).collect();
    let mut ids = vec![];
    let mut oracle = vec![];
    let start = std::time::Instant::now();
    let mut row = g.forward(&prompt, false)?;
    let pp = start.elapsed().as_secs_f64();
    let start = std::time::Instant::now();
    for _ in 0..8 {
        assert!(row.iter().all(|v| v.is_finite()));
        let id = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        ids.push(id);
        row = g.greedy(&[id])?;
        oracle.extend_from_slice(&row);
    }
    let tg = start.elapsed().as_secs_f64();
    println!(
        "plain {:?} pp {} tg {} gpu {}",
        ids,
        64. / pp,
        8. / tg,
        g.stats().4
    );
    for n in 2..=8 {
        g.truncate(64);
        let rows = g.greedy(&ids[..n])?;
        assert_eq!(rows.len() * 8, oracle.len() * n);
        assert!(rows
            .iter()
            .zip(&oracle)
            .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
    }
    println!("matched 2..8");
    Ok(())
}
