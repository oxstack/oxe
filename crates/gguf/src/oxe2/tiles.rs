//! Runs of up to 256 tiles with the same four-word presence mask.
//! A trailing 16-byte guard makes the last overlapping vector load legal.
use super::{invalid, take, Result};

const fn tables() -> [[u8; 16]; 16] {
    let mut lut = [[255; 16]; 16];
    let mut mask = 0;
    while mask < 16 {
        let mut src = 0;
        let mut i = 0;
        while i < 16 {
            if mask & (1 << (i / 4)) != 0 {
                lut[mask][i] = src;
                src += 1;
            }
            i += 1;
        }
        mask += 1;
    }
    lut
}
const LUT: [[u8; 16]; 16] = tables();

pub fn encode(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut last = None;
    let mut runs = 0usize;
    for chunk in bytes.chunks(16) {
        let mut tile = [0; 16];
        tile[..chunk.len()].copy_from_slice(chunk);
        let mut mask = 0;
        for (i, w) in tile.as_chunks::<4>().0.iter().enumerate() {
            if *w != [0; 4] {
                mask |= 1 << i;
            }
        }
        match last {
            Some(i) if out[i] == mask && out[i + 1] < 255 => out[i + 1] += 1,
            _ => {
                runs += 1;
                last = Some(out.len());
                out.extend([mask, 0]);
            }
        }
        for w in tile.as_chunks::<4>().0.iter().filter(|w| **w != [0; 4]) {
            out.extend(w);
        }
    }
    out.extend([0; 16]);
    // Random mask changes cost more than the bandwidth saved. Prefer
    // the borrowed dense path below eight tiles per run on average.
    if out.len() >= bytes.len() || runs > bytes.len().div_ceil(128) {
        bytes.to_vec()
    } else {
        out
    }
}

#[derive(Clone, Copy)]
pub struct Tiles<'a> {
    data: &'a [u8],
    len: usize,
}

impl<'a> Tiles<'a> {
    pub fn parse(data: &'a [u8], len: usize) -> Result<Self> {
        if len > 512 << 20 || data.len() > len {
            return Err(invalid());
        }
        if data.len() == len {
            return Ok(Self { data, len });
        }
        let mut rest = data;
        let mut left = len.div_ceil(16);
        while left > 0 {
            let h = take(&mut rest, 2)?;
            let count = h[1] as usize + 1;
            if h[0] > 15 || count > left {
                return Err(invalid());
            }
            let step = 4 * h[0].count_ones() as usize;
            let payload = take(&mut rest, count * step)?;
            if count == left && !len.is_multiple_of(16) {
                let last = &payload[(count - 1) * step..];
                for &src in &LUT[h[0] as usize][len % 16..] {
                    if src != 255 && last[src as usize] != 0 {
                        return Err(invalid());
                    }
                }
            }
            left -= count;
        }
        if rest != [0; 16] {
            return Err(invalid());
        }
        Ok(Self { data, len })
    }
    pub fn raw(&self) -> Option<&'a [u8]> {
        (self.len == self.data.len()).then_some(self.data)
    }
    pub fn encoded(&self) -> &'a [u8] {
        self.data
    }
    pub fn decoded_len(&self) -> usize {
        self.len
    }

    /// Each callback gets a register-sized tile. Final padding is zero.
    #[inline]
    pub fn visit(&self, mut consume: impl FnMut([u8; 16])) {
        if let Some(raw) = self.raw() {
            let (full, tail) = raw.as_chunks::<16>();
            for tile in full {
                consume(*tile);
            }
            if !tail.is_empty() {
                let mut tile = [0; 16];
                tile[..tail.len()].copy_from_slice(tail);
                consume(tile);
            }
            return;
        }
        let mut data = self.data;
        while data.len() > 16 {
            let mask = data[0] as usize;
            let count = 1 + data[1] as usize;
            let step = 4 * mask.count_ones() as usize;
            data = &data[2..];
            let index = LUT[mask];
            if mask == 0 {
                for _ in 0..count {
                    consume([0; 16]);
                }
            } else if mask == 15 {
                for tile in data[..count * 16].as_chunks::<16>().0 {
                    consume(*tile);
                }
            } else {
                // Validate once per run. The guard permits the last load even at stride 4.
                let run = &data[..count * step + 16];
                let mut expand = |i: usize| {
                    #[cfg(target_arch = "aarch64")]
                    // SAFETY: AArch64 baseline NEON. Both arrays span 16 readable bytes,
                    // including the checked guard on the final partial tile.
                    // Both loops below pass i < count (<=256), step <=12.
                    let tile = unsafe {
                        use std::arch::aarch64::*;
                        let mut out = [0; 16];
                        vst1q_u8(
                            out.as_mut_ptr(),
                            vqtbl1q_u8(
                                vld1q_u8(run.as_ptr().add(i * step)),
                                vld1q_u8(index.as_ptr()),
                            ),
                        );
                        out
                    };
                    #[cfg(not(target_arch = "aarch64"))]
                    let input = &run[i * step..][..16];
                    #[cfg(not(target_arch = "aarch64"))]
                    let tile = index.map(|i| input.get(i as usize).copied().unwrap_or(0));
                    consume(tile);
                };
                let mut i = 0;
                while i + 4 <= count {
                    expand(i);
                    expand(i + 1);
                    expand(i + 2);
                    expand(i + 3);
                    i += 4;
                }
                for j in i..count {
                    expand(j);
                }
            }
            data = &data[count * step..];
        }
    }
    pub fn decode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.len.next_multiple_of(16));
        self.visit(|x| out.extend_from_slice(&x));
        out.truncate(self.len);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn masks_boundaries_and_guard() {
        for mask in 0..16 {
            for tail in 0..16 {
                let mut bytes = vec![0u8; 16 * 515 + tail];
                for (i, b) in bytes.iter_mut().enumerate() {
                    if mask & (1 << ((i / 4) % 4)) != 0 {
                        *b = (i % 251 + 1) as u8;
                    }
                }
                let enc = encode(&bytes);
                let t = Tiles::parse(&enc, bytes.len()).unwrap();
                assert_eq!(t.decode(), bytes);
                assert_eq!(t.raw().is_some(), mask == 15);
                if mask != 15 {
                    assert!(Tiles::parse(&enc[..enc.len() - 1], bytes.len()).is_err());
                }
            }
        }
        let mixed: Vec<_> = (0..512).map(|i| if i % 32 < 8 { 1 } else { 0 }).collect();
        assert_eq!(encode(&mixed), mixed);
        let mut bytes = encode(&[0; 64]);
        bytes[1] = 4;
        assert!(Tiles::parse(&bytes, 64).is_err());
        bytes[1] = 3;
        bytes[0] = 16;
        assert!(Tiles::parse(&bytes, 64).is_err());
    }
}
