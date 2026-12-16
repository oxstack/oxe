//! Little-endian activation codecs. Only lossless variants are admitted to target stages.
use crate::Result;
use serde::{Deserialize, Serialize};

#[derive(Debug, Copy, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum Codec {
    Fp32Raw,
    Fp32ByteShuffleZstd,
    Fp32XorDeltaZstd,
    Bf16Raw,
    Q8Block,
}
use Codec::*;
pub const ALL: [Codec; 5] = [
    Fp32Raw,
    Fp32ByteShuffleZstd,
    Fp32XorDeltaZstd,
    Bf16Raw,
    Q8Block,
];
const MAX: usize = 1 << 20;

impl Codec {
    pub fn strict(self) -> bool {
        matches!(self, Fp32Raw | Fp32ByteShuffleZstd | Fp32XorDeltaZstd)
    }
    pub fn encode(self, x: &[f32], width: usize) -> Result<Vec<u8>> {
        if x.is_empty() || x.len() > MAX || width == 0 || !x.len().is_multiple_of(width) {
            return Err("invalid tensor".into());
        }
        let n = x.len();
        let mut bytes = Vec::with_capacity(n * 4);
        match self {
            Fp32Raw => {
                for v in x {
                    bytes.extend(v.to_le_bytes())
                }
            }
            Bf16Raw => {
                for v in x {
                    bytes.extend(((v.to_bits() >> 16) as u16).to_le_bytes())
                }
            }
            Q8Block => {
                for block in x.chunks(32) {
                    let scale = block.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.;
                    bytes.extend(scale.to_le_bytes());
                    bytes.extend(block.iter().map(|v| {
                        if scale == 0. {
                            0
                        } else {
                            (v / scale).round() as i8 as u8
                        }
                    }));
                }
            }
            _ => {
                bytes.resize(4 * n, 0);
                for (i, v) in x.iter().enumerate() {
                    let mut u = v.to_bits();
                    if self == Fp32XorDeltaZstd && i >= width {
                        u ^= x[i - width].to_bits()
                    }
                    for (j, b) in u.to_le_bytes().into_iter().enumerate() {
                        bytes[j * n + i] = b
                    }
                }
                return Ok(zstd::bulk::compress(&bytes, 1)?);
            }
        }
        Ok(bytes)
    }
    pub fn decode(self, b: &[u8], n: usize, width: usize) -> Result<Vec<f32>> {
        if n == 0
            || n > MAX
            || width == 0
            || !n.is_multiple_of(width)
            || b.len() > zstd::zstd_safe::compress_bound(n * 4)
        {
            return Err("invalid payload".into());
        }
        let mut out: Vec<f32> = Vec::with_capacity(n);
        match self {
            Fp32Raw if b.len() == n * 4 => {
                out.extend(b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)))
            }
            Bf16Raw if b.len() == n * 2 => out.extend(
                b.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16)),
            ),
            Q8Block if b.len() == n + 4 * n.div_ceil(32) => {
                for block in b.chunks(36) {
                    let scale = f32::from_le_bytes(block[..4].try_into().unwrap());
                    out.extend(block[4..].iter().map(|&v| scale * f32::from(v as i8)));
                }
            }
            Fp32ByteShuffleZstd | Fp32XorDeltaZstd => {
                let mut decoder = zstd::bulk::Decompressor::new()?;
                decoder.window_log_max(22)?;
                let bytes = decoder.decompress(b, 4 * n)?;
                if bytes.len() != 4 * n {
                    return Err("short tensor".into());
                }
                for i in 0..n {
                    let mut u = u32::from_le_bytes(std::array::from_fn(|j| bytes[j * n + i]));
                    if self == Fp32XorDeltaZstd && i >= width {
                        u ^= out[i - width].to_bits()
                    }
                    out.push(f32::from_bits(u))
                }
            }
            _ => return Err("byte count mismatch".into()),
        }
        Ok(out)
    }
}
/// Measurements are per tensor at the intended shape.
pub fn select(raw: usize, mbps: f64, samples: &[(Codec, usize, f64)]) -> Codec {
    let mut best = (0., Fp32Raw);
    for &(c, size, cpu_us) in samples {
        let gain = raw.saturating_sub(size) as f64 * 8. / mbps - cpu_us;
        if mbps > 0. && cpu_us >= 0. && c.strict() && gain > best.0 {
            best = (gain, c)
        }
    }
    best.1
}
