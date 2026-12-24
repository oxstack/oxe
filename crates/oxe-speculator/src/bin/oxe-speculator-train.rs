//! Read a target digest, then fixed-size teacher records from standard input.
use oxe_speculator::oxs2::*;
use std::io::{Read, Write};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let vocab: usize = args.next().ok_or("expected VOCAB OUTPUT")?.parse()?;
    let output = args.next().ok_or("missing OUTPUT")?;
    let mut input = std::io::stdin().lock();
    let mut digest = [0; 32];
    input.read_exact(&mut digest)?;
    if let Some(mode) = args.next() {
        if mode != "--heads" || !(1..=1_048_576).contains(&vocab) {
            return Err("expected VOCAB OUTPUT [--heads K]".into());
        }
        let heads = args.next().ok_or("missing K")?.parse()?;
        let mut rows = Vec::new();
        let mut record = vec![0u8; 8 * WIDTH + 4 * vocab];
        let mut start = [0u8; 1];
        while input.read(&mut start)? != 0 {
            if start[0] > 1 || rows.len() >= 8192.min((128 << 20) / record.len()) {
                return Err("invalid trace or trace budget exceeded".into());
            }
            input.read_exact(&mut record)?;
            let taps = std::array::from_fn(|t| {
                std::array::from_fn(|l| {
                    std::array::from_fn(|i| record[(t * 2 + l) * WIDTH + i] as i8)
                })
            });
            let logits = record[8 * WIDTH..]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect();
            rows.push(Trace {
                taps,
                logits,
                start: start[0] != 0,
            });
        }
        let bytes = distill(digest, &rows, heads)?;
        std::fs::File::create_new(output)?.write_all(&bytes)?;
        return Ok(());
    }
    let mut b = initialize(digest, vocab)?;
    let mut record = [0; 8 * WIDTH + 20];
    let mut trained = false;
    while input.read(&mut record[..1])? != 0 {
        input.read_exact(&mut record[1..])?;
        let taps: Taps = std::array::from_fn(|t| {
            std::array::from_fn(|l| std::array::from_fn(|i| record[(t * 2 + l) * WIDTH + i] as i8))
        });
        let y = &record[8 * WIDTH..];
        let token = u32::from_le_bytes(y[..4].try_into()?);
        let experts = std::array::from_fn(|l| {
            std::array::from_fn(|j| {
                let i = 4 + 8 * l + 2 * j;
                u16::from_le_bytes([y[i], y[i + 1]])
            })
        });
        fit(&mut b, &digest, &taps, &Forecast { token, experts })?;
        trained = true;
    }
    if !trained {
        return Err("empty teacher stream".into());
    }
    std::fs::File::create_new(output)?.write_all(&b)?;
    Ok(())
}
