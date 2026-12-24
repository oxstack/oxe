//! Stream a local GGUF. Count partial tiles as native and include tile stride headers.
use oxez::{census::directory, luth, Kind};
use std::io::{Read, Seek, SeekFrom};
fn main() -> std::io::Result<()> {
    let mut file = std::io::BufReader::new(std::fs::File::open(
        std::env::args_os().nth(1).expect("GGUF"),
    )?);
    let entries = directory(&mut file)?;

    for kind in [Kind::Q4K, Kind::Q6K, Kind::Q8, Kind::BF16] {
        let width = if kind == Kind::BF16 {
            512
        } else {
            kind.bytes()
        };
        let mut block = vec![0; 32 * width];
        let (mut raw, mut coded, mut decoded) = (0u64, 0u64, 0u64);
        let mut elapsed = std::time::Duration::ZERO;
        for t in entries.iter().filter(|t| t.id == kind as u32) {
            file.seek(SeekFrom::Start(t.offset))?;
            raw += t.size;
            coded += t.size % block.len() as u64;
            for _ in 0..t.size / block.len() as u64 {
                file.read_exact(&mut block)?;
                let tile = luth::encode(&block).unwrap();
                coded += tile.streams().len() as u64 + 4;
                let start = std::time::Instant::now();
                let out = tile.decode();
                elapsed += start.elapsed();
                assert_eq!(out, block);
                decoded += out.len() as u64;
            }
        }
        if decoded > 0 {
            println!(
                "{kind:?} {coded}/{raw} {:.4}% saved {:.4} GB/s",
                100. * (1. - coded as f64 / raw as f64),
                decoded as f64 * 1e-9 / elapsed.as_secs_f64()
            )
        }
    }
    Ok(())
}
