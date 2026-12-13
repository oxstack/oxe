//! Run with cargo run --release -p gguf --example oxe2_tiles
use gguf::oxe2::tiles::{encode, Tiles};
use std::{hint::black_box, time::Instant};

fn rate(bytes: usize, mut f: impl FnMut() -> u128) -> f64 {
    black_box(f());
    let mut samples = [0.; 7];
    for t in &mut samples {
        let start = Instant::now();
        black_box(f());
        *t = start.elapsed().as_secs_f64();
    }
    samples.sort_by(f64::total_cmp);
    bytes as f64 / samples[3] / 1e9
}

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[derive(Clone, Copy)]
struct Sum {
    #[cfg(target_arch = "aarch64")]
    v: uint8x16_t,
    #[cfg(not(target_arch = "aarch64"))]
    v: u128,
}
impl Sum {
    fn zero() -> Self {
        // SAFETY: all zero is a valid SIMD vector and integer.
        unsafe { std::mem::zeroed() }
    }
    #[inline(always)]
    fn add(&mut self, tile: [u8; 16]) {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: baseline NEON with 16 readable bytes.
        unsafe {
            self.v = veorq_u8(self.v, vld1q_u8(tile.as_ptr()));
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            self.v ^= u128::from_ne_bytes(tile);
        }
    }
    fn finish(self) -> u128 {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: both types have 128 bits with no invalid bit patterns.
        unsafe {
            std::mem::transmute::<uint8x16_t, u128>(self.v)
        }
        #[cfg(not(target_arch = "aarch64"))]
        self.v
    }
}
fn main() {
    for ty in [12, 14] {
        for pattern in ["dense", "half", "runs"] {
            model(ty, pattern).unwrap();
        }
    }
    let mut seed = 123456789u32;
    let mut raw = vec![0u8; 256 << 20];
    for profile in ["dense", "half", "runs", "mixed"] {
        for (i, w) in raw.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let zero = match profile {
                "half" => i % 4 >= 2,
                "runs" => i / 1024 % 4 != 0,
                "mixed" => seed & 1 == 0,
                _ => false,
            };
            w.copy_from_slice(&if zero { 0 } else { seed }.to_le_bytes());
        }
        let packed = encode(&raw);
        let tiles = Tiles::parse(&packed, raw.len()).unwrap();
        let read = || {
            let mut sum = Sum::zero();
            for tile in black_box(&raw).as_chunks::<16>().0 {
                sum.add(*tile);
            }
            sum.finish()
        };
        let decode = || {
            let mut sum = Sum::zero();
            black_box(tiles).visit(|w| sum.add(w));
            sum.finish()
        };
        assert_eq!(read(), decode());
        let r = rate(raw.len(), read);
        let d = rate(raw.len(), decode);
        println!(
            "{profile}: packed/raw {:.4}, raw {r:.2} GB/s, expanded {d:.2} GB/s",
            packed.len() as f64 / raw.len() as f64
        );
    }
}

// Exercise full GGUF -> OXE2, including the index, cold bytes, and alignment cost.
fn model(ty: u32, pattern: &str) -> Result<(), Box<dyn std::error::Error>> {
    use gguf::{
        oxe2::{Archive, Source},
        Gguf,
    };
    use std::{
        fs::{self, File},
        io::{BufWriter, Write},
    };
    let dir = std::env::temp_dir().join(format!("oxe2-bench-{}", std::process::id()));
    fs::create_dir(&dir)?;
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(dir.clone());
    let raw = dir.join("m.gguf");
    let compiled = dir.join("m.oxe2");
    let n = 1u64 << 20;
    let mut header = b"GGUF".to_vec();
    header.extend(3u32.to_le_bytes());
    header.extend(1u64.to_le_bytes());
    header.extend(0u64.to_le_bytes());
    header.extend(13u64.to_le_bytes());
    header.extend(b"output.weight");
    header.extend(2u32.to_le_bytes());
    header.extend(2048u64.to_le_bytes());
    header.extend((n / 8).to_le_bytes());
    header.extend(ty.to_le_bytes());
    header.extend(0u64.to_le_bytes());
    header.resize(header.len().next_multiple_of(32), 0);
    let mut file = BufWriter::new(File::create(&raw)?);
    file.write_all(&header)?;
    let size = if ty == 12 { 144 } else { 210 };
    let mut block = vec![0u8; size];
    for i in 0..n {
        if pattern == "runs" && i / 256 % 4 != 0 {
            block.fill(0);
        } else {
            for (j, b) in block.iter_mut().enumerate() {
                *b = (i * 113 + j as u64 * 43) as u8;
            }
            if ty == 12 {
                block[..4].copy_from_slice(&[0, 60, 0, 56]);
            } else {
                block[208..].copy_from_slice(&[0, 60]);
            }
            if pattern == "half" {
                // Force the second pair of words in each packed low tile to zero.
                if ty == 12 {
                    block[4..16].fill(0x11);
                    for part in block[16..].chunks_mut(16) {
                        part[8..].fill(0);
                    }
                } else {
                    block[192..208].fill(1);
                    for part in block[..128].chunks_mut(32) {
                        part[16..].fill(0);
                    }
                    for b in &mut block[128..192] {
                        *b &= 0x33;
                    }
                }
            }
        }
        file.write_all(&block)?;
    }
    file.flush()?;
    Source::open(&raw)?.compile(BufWriter::new(File::create(&compiled)?))?;
    let gguf = Gguf::open(raw)?;
    let bytes = gguf.tensor_data(&gguf.header.tensors[0]);
    let archive = Archive::open(compiled)?;
    let mut planes = Vec::new();
    archive.visit(|c| planes.extend([c.index, c.low, c.high, c.cold]))?;
    let raw_rate = rate(bytes.len(), || {
        let mut sum = Sum::zero();
        for tile in black_box(bytes).as_chunks::<16>().0 {
            sum.add(*tile);
        }
        sum.finish()
    });
    let decode_rate = rate(bytes.len(), || {
        let mut sum = Sum::zero();
        for plane in black_box(&planes) {
            plane.visit(|tile| sum.add(tile));
        }
        sum.finish()
    });
    let stats = archive.stats();
    println!("{} {pattern} archive/GGUF {:.4}, raw {raw_rate:.2} GB/s, planes {decode_rate:.2} GGUF GB/s",gguf.header.tensors[0].ty.name(),stats.compiled_bytes as f64/stats.source_bytes as f64);
    Ok(())
}
