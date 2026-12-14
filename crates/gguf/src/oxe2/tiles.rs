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
    pub(super) fn verified_raw(data: &'a [u8]) -> Self {
        Self {
            data,
            len: data.len(),
        }
    }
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

/// Independent forward cursor for consumers interleaving the four planes.
/// Retains at most one partially consumed tile across reads.
#[derive(Clone, Copy)]
pub struct Reader<'a> {
    data: &'a [u8],
    left: usize,
    dense: bool,
    run: usize,
    mask: usize,
    tail: [u8; 16],
    used: usize,
}
impl<'a> Tiles<'a> {
    /// Prove bytewise zero from run headers only. Semantic silence
    /// alone is insufficient for an affine dot with rounded products.
    pub fn zero_runs(self) -> bool {
        if self.raw().is_some() {
            return self.len == 0;
        }
        let mut rest = self.data;
        while rest.len() > 16 {
            if rest[0] != 0 {
                return false;
            }
            rest = &rest[2..];
        }
        true
    }
    pub fn reader(self) -> Reader<'a> {
        Reader {
            data: self.data,
            left: self.len,
            dense: self.raw().is_some(),
            run: 0,
            mask: 0,
            tail: [0; 16],
            used: 16,
        }
    }
}
impl<'a> Reader<'a> {
    #[inline(always)]
    fn ensure_run(&mut self) {
        if self.run == 0 {
            self.mask = self.data[0] as usize;
            self.run = 1 + self.data[1] as usize;
            self.data = &self.data[2..];
        }
    }

    /// Borrow consecutive full tiles with one presence mask. The returned
    /// slice spans the final 16-byte load even when the stride is zero.
    /// A run boundary leaves the cursor available for smaller reads.
    #[inline]
    pub fn run(&mut self, tiles: usize) -> Option<(&'a [u8], usize, &'static [u8; 16])> {
        if tiles == 0 || self.used != 16 || tiles > self.left / 16 {
            return None;
        }
        if self.dense {
            let (head, tail) = self.data.split_at(tiles * 16);
            self.data = tail;
            self.left -= tiles * 16;
            return Some((head, 16, &LUT[15]));
        }
        self.ensure_run();
        if tiles > self.run {
            return None;
        }
        let stride = 4 * self.mask.count_ones() as usize;
        let head = &self.data[..(tiles - 1) * stride + 16];
        self.data = &self.data[tiles * stride..];
        self.run -= tiles;
        self.left -= tiles * 16;
        Some((head, stride, &LUT[self.mask]))
    }

    pub fn remaining(&self) -> usize {
        self.left
    }

    #[inline(always)]
    fn expand(&mut self) -> [u8; 16] {
        self.ensure_run();
        self.run -= 1;
        let p = &self.data[..16];
        self.data = &self.data[4 * self.mask.count_ones() as usize..];
        let index = LUT[self.mask];
        #[cfg(target_arch = "aarch64")]
        // SAFETY: parse validated every run, guard and mask. Both p and
        // index span a full NEON register, even for a zero-length payload.
        unsafe {
            use std::arch::aarch64::*;
            let mut dst = [0; 16];
            vst1q_u8(
                dst.as_mut_ptr(),
                vqtbl1q_u8(vld1q_u8(p.as_ptr()), vld1q_u8(index.as_ptr())),
            );
            dst
        }
        #[cfg(not(target_arch = "aarch64"))]
        index.map(|i| p.get(i as usize).copied().unwrap_or(0))
    }

    #[inline(always)]
    pub fn read<const N: usize>(&mut self) -> Option<[u8; N]> {
        const { assert!(N > 0 && N <= 16) };
        self.left = self.left.checked_sub(N)?;
        if self.dense {
            let (a, b) = self.data.split_at(N);
            self.data = b;
            return a.try_into().ok();
        }
        if N == 16 && self.used == 16 {
            return self.expand().as_slice().try_into().ok();
        }
        let mut value = [0; N];
        let count = N.min(16 - self.used);
        value[..count].copy_from_slice(&self.tail[self.used..self.used + count]);
        self.used += count;
        if count < N {
            self.tail = self.expand();
            self.used = N - count;
            value[count..].copy_from_slice(&self.tail[..self.used]);
        }
        Some(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn masks_boundaries_and_guard() {
        for (mask, expected) in LUT.iter().enumerate() {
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
                assert_eq!(t.zero_runs(), mask == 0);
                let mut runs = t.reader();
                if mask != 15 {
                    assert!(runs.run(257).is_none());
                    for _ in 0..2 {
                        let (payload, stride, index) = runs.run(256).unwrap();
                        assert_eq!(index, expected);
                        assert_eq!(payload.len(), 255 * stride + 16);
                    }
                    assert_eq!(runs.remaining(), bytes.len() - 512 * 16);
                }

                let mut reader = t.reader();
                for chunk in bytes.as_chunks::<13>().0 {
                    assert_eq!(reader.read::<13>().unwrap(), *chunk);
                }
                for &b in &bytes[bytes.len() - reader.remaining()..] {
                    assert_eq!(reader.read::<1>(), Some([b]));
                }
                assert!(reader.read::<1>().is_none());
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
