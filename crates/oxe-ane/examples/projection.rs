//! Deterministic integer-valued FP16 inputs and weights keep every sum exact.
use oxe_ane::{emu::Emu, f16, AneBackend, Chip, Program};
use std::{io, time::Instant};

fn main() -> io::Result<()> {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "emu".into());
    let chip = if mode == "h13" { Chip::H13 } else { Chip::H14 };
    let mut backend: Box<dyn AneBackend> = match mode.as_str() {
        "emu" => Box::new(Emu),
        #[cfg(target_os = "linux")]
        "h13" | "h14" => Box::new(oxe_ane::drm::Device::open(chip)?),
        _ => return Err(io::Error::other("expected emu, h13 or h14")),
    };
    let d = chip.width();
    let mut seed = 739u32;
    let mut value = |_| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        f16::from_f32((seed >> 30) as f32 - 1.)
    };
    let x: Vec<_> = (0..8 * d).map(&mut value).collect();
    let b: Vec<_> = (0..d * d).map(&mut value).collect();
    let p = Program::new(chip, d, d, &b)?;
    let expected: Vec<_> = x
        .chunks_exact(d)
        .flat_map(|row| {
            (0..d)
                .map(|j| {
                    let sum: f32 = row
                        .iter()
                        .zip(b.chunks_exact(d))
                        .map(|(a, w)| a.to_f32() * w[j].to_f32())
                        .sum();
                    f16::from_f32(sum)
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let mut y = vec![f16::NAN; x.len()];
    backend.gemm(&p, &x, &mut y)?;
    assert_eq!(
        y.iter()
            .zip(&expected)
            .position(|(a, b)| a.to_bits() != b.to_bits()),
        None,
        "first FP16 mismatch"
    );
    let start = Instant::now();
    for _ in 0..100 {
        backend.gemm(&p, &x, &mut y)?;
        std::hint::black_box(&y);
    }
    let seconds = start.elapsed().as_secs_f64();
    assert_eq!(y, expected);
    println!(
        "{mode} FP16 8x{d}x{d}, bit-exact smoke, 100 warm GEMMs: {:.3} ms/GEMM, {:.3} GFLOP/s",
        seconds * 10.,
        (2 * 8 * d * d * 100) as f64 / seconds / 1e9
    );
    Ok(())
}
