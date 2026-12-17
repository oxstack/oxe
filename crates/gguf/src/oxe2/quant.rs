//! GGML K-block coordinates. Never requantize, including signed zero and NaN payloads.
use super::{invalid, take, Result};
use crate::GgmlType;

#[derive(Clone, Copy, Debug)]
pub enum Kind {
    Q4,
    Q6,
}
impl Kind {
    pub fn of(ty: GgmlType) -> Option<Self> {
        match ty {
            GgmlType::Q4_K => Some(Self::Q4),
            GgmlType::Q6_K => Some(Self::Q6),
            _ => None,
        }
    }
    pub fn size(self) -> usize {
        match self {
            Self::Q4 => 144,
            Self::Q6 => 210,
        }
    }
    fn groups(self) -> usize {
        match self {
            Self::Q4 => 8,
            Self::Q6 => 16,
        }
    }
    fn meta(self) -> std::ops::Range<usize> {
        match self {
            Self::Q4 => 0..16,
            Self::Q6 => 192..210,
        }
    }
    // Return the first low byte, nibble shift, first high byte and bit shift.
    pub(super) fn coords(self, g: usize) -> (usize, usize, usize, usize) {
        match self {
            Self::Q4 => (16 + 32 * (g / 2), 4 * (g % 2), 0, 0),
            Self::Q6 => (
                64 * (g / 8) + 16 * (g % 4),
                4 * (g / 4 % 2),
                128 + 32 * (g / 8) + 16 * (g % 2),
                2 * (g / 2 % 4),
            ),
        }
    }
    fn silent(self, b: &[u8], g: usize) -> bool {
        let (lo, s, hi, t) = self.coords(g);
        match self {
            Self::Q6 => {
                let d = u16::from_le_bytes([b[208], b[209]]) & 0x7fff;
                d < 0x7c00
                    && (d == 0
                        || b[192 + g] == 0
                        || (0..16).all(|i| (b[lo + i] >> s) & 15 == 0 && (b[hi + i] >> t) & 3 == 2))
            }
            Self::Q4 => {
                let a = &b[4..16];
                let (scale, min) = if g < 4 {
                    (a[g] & 63, a[g + 4] & 63)
                } else {
                    (
                        (a[g + 4] & 15) | ((a[g - 4] >> 6) << 4),
                        (a[g + 4] >> 4) | ((a[g] >> 6) << 4),
                    )
                };
                // Finite binary16 * 63 * 15 is exact in binary32. A zero
                // nibble alone doesn't cancel the affine minimum.
                let d = half(b[0], b[1]) * scale as f32;
                let m = half(b[2], b[3]) * min as f32;
                d.is_finite()
                    && m.is_finite()
                    && (0..32).all(|i| d * ((b[lo + i] >> s) & 15) as f32 == m)
            }
        }
    }
    pub(super) fn silent_row(self, row: &[u8]) -> bool {
        row.chunks_exact(self.size())
            .all(|b| (0..self.groups()).all(|g| self.silent(b, g)))
    }
    pub(super) fn pack(self, b: &[u8], p: &mut Planes) {
        p.index.extend(&b[self.meta()]);
        let mut mask = 0u16;
        for g in 0..self.groups() {
            let cold = self.silent(b, g);
            if cold {
                mask |= 1 << g;
            }
            let (lo, s, hi, t) = self.coords(g);
            let n = 256 / self.groups();
            let dst = if cold { &mut p.cold } else { &mut p.low };
            for i in 0..n / 2 {
                dst.push(((b[lo + i] >> s) & 15) | ((b[lo + i + n / 2] >> s) << 4));
            }
            if hi != 0 {
                let dst = if cold { &mut p.cold } else { &mut p.high };
                for i in 0..4 {
                    let mut q = 0;
                    for j in 0..4 {
                        q |= ((b[hi + i + j * 4] >> t) & 3) << (2 * j);
                    }
                    dst.push(q);
                }
            }
        }
        p.index.extend(mask.to_le_bytes());
    }
    pub(super) fn unpack(self, b: &mut [u8], p: &mut Streams) -> Result<()> {
        let meta = self.meta();
        b[meta.clone()].copy_from_slice(take(&mut p.index, meta.len())?);
        let mask = u16::from_le_bytes(take(&mut p.index, 2)?.try_into().unwrap());
        if mask as usize >= 1 << self.groups() {
            return Err(invalid());
        }
        for g in 0..self.groups() {
            let cold = mask & (1 << g) != 0;
            let (lo, s, hi, t) = self.coords(g);
            let n = 256 / self.groups();
            let low = take(if cold { &mut p.cold } else { &mut p.low }, n / 2)?;
            for i in 0..n {
                b[lo + i] |= ((low[i % (n / 2)] >> (4 * (i / (n / 2)))) & 15) << s;
            }
            if hi != 0 {
                let high = take(if cold { &mut p.cold } else { &mut p.high }, 4)?;
                for i in 0..16 {
                    b[hi + i] |= ((high[i % 4] >> (2 * (i / 4))) & 3) << t;
                }
            }
            if cold != self.silent(b, g) {
                return Err(invalid());
            }
            p.silent_groups += cold as u64;
        }
        Ok(())
    }
}

fn half(lo: u8, hi: u8) -> f32 {
    let h = u16::from_le_bytes([lo, hi]);
    let sign = if h & 0x8000 == 0 { 1.0 } else { -1.0 };
    let frac = (h & 1023) as u32;
    sign * match (h >> 10) & 31 {
        0 => frac as f32 / 16777216.0,
        31 => f32::NAN,
        e => f32::from_bits(((e as u32 + 112) << 23) | (frac << 13)),
    }
}

#[derive(Default)]
pub(super) struct Planes {
    pub index: Vec<u8>,
    pub low: Vec<u8>,
    pub high: Vec<u8>,
    pub cold: Vec<u8>,
}
pub(super) struct Streams<'a> {
    pub index: &'a [u8],
    pub low: &'a [u8],
    pub high: &'a [u8],
    pub cold: &'a [u8],
    pub silent_groups: u64,
}

impl Kind {
    /// Reference GGML row order for one complete K superblock.
    pub fn dequant_block(self, b: &[u8]) -> Option<[f32; 256]> {
        if b.len() != self.size() {
            return None;
        }
        let mut out = [0.; 256];
        for g in 0..self.groups() {
            let (lo, s, hi, t) = self.coords(g);
            match self {
                Self::Q4 => {
                    let a = &b[4..16];
                    let (sc, m) = if g < 4 {
                        (a[g] & 63, a[g + 4] & 63)
                    } else {
                        (
                            (a[g + 4] & 15) | ((a[g - 4] >> 6) << 4),
                            (a[g + 4] >> 4) | ((a[g] >> 6) << 4),
                        )
                    };
                    for i in 0..32 {
                        out[32 * g + i] =
                            half(b[0], b[1]) * sc as f32 * ((b[lo + i] >> s) & 15) as f32
                                - half(b[2], b[3]) * m as f32;
                    }
                }
                Self::Q6 => {
                    for i in 0..16 {
                        let q = ((b[lo + i] >> s) & 15) | (((b[hi + i] >> t) & 3) << 4);
                        out[16 * g + i] =
                            half(b[208], b[209]) * b[192 + g] as i8 as f32 * (q as f32 - 32.);
                    }
                }
            }
        }
        Some(out)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn affine_and_centered_zero() {
        let mut q4 = [0; 144];
        q4[..4].copy_from_slice(&[0, 60, 0, 60]);
        q4[8] = 1;
        assert!(!Kind::Q4.silent(&q4, 0));
        q4[4] = 1;
        q4[16..48].fill(1);
        assert!(Kind::Q4.silent(&q4, 0));
        q4[4] = 0x40;
        q4[8] = 0x40;
        q4[80..112].fill(1);
        assert!(Kind::Q4.silent(&q4, 4));
        q4[81] = 0;
        assert!(!Kind::Q4.silent(&q4, 4));
        let mut q6 = [0; 210];
        q6[209] = 60;
        q6[192..208].fill(1);
        assert!(!Kind::Q6.silent_row(&q6));
        q6[128..192].fill(0xaa);
        assert!(Kind::Q6.silent_row(&q6));
        q6[209] = 0x7c;
        assert!(!Kind::Q6.silent_row(&q6));
    }

    #[test]
    fn arbitrary_payloads() {
        let mut seed = 17u32;
        for kind in [Kind::Q4, Kind::Q6] {
            for _ in 0..1024 {
                let mut bytes = vec![0; kind.size()];
                for b in &mut bytes {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    *b = (seed >> 24) as u8;
                }
                let mut p = Planes::default();
                kind.pack(&bytes, &mut p);
                let mut streams = Streams {
                    index: &p.index,
                    low: &p.low,
                    high: &p.high,
                    cold: &p.cold,
                    silent_groups: 0,
                };
                let mut restored = vec![0; kind.size()];
                kind.unpack(&mut restored, &mut streams).unwrap();
                assert_eq!(bytes, restored);
            }
        }
    }
}
