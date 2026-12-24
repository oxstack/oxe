//! Independent bounded pages of GGML blocks. All integers are little endian.
//! No floating-point conversions, including for NaNs, padding bits or signed zero.
mod ans;
pub mod census;
use std::io::{self, ErrorKind, Read};
fn invalid() -> io::Error {
    io::Error::new(ErrorKind::InvalidData, "invalid oxe-z page")
}
pub const MAX_BLOCKS: usize = 2048;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    Q4K = 12,
    Q6K = 14,
    Q8 = 8,
    BF16 = 30,
}
impl Kind {
    pub fn from_ggml(id: u32) -> Option<Self> {
        Some(match id {
            12 => Self::Q4K,
            14 => Self::Q6K,
            8 => Self::Q8,
            30 => Self::BF16,
            _ => return None,
        })
    }
    pub fn bytes(self) -> usize {
        match self {
            Self::Q4K => 144,
            Self::Q6K => 210,
            Self::Q8 => 34,
            Self::BF16 => 2,
        }
    }
    pub fn weights(self) -> usize {
        if self == Self::BF16 {
            1
        } else if self == Self::Q8 {
            32
        } else {
            256
        }
    }
    // Amortize the rANS header over scalar blocks. Count is a u16 on wire.
    pub fn page_blocks(self) -> usize {
        if self == Self::BF16 {
            32768
        } else {
            MAX_BLOCKS
        }
    }
    // Physical byte groups. A width of zero is an opaque scale stream.
    fn layout(self) -> &'static [(usize, usize)] {
        match self {
            Self::Q4K => &[(4, 0), (12, 0), (128, 4)],
            Self::Q6K => &[(128, 4), (64, 2), (16, 0), (2, 0)],
            Self::BF16 => &[],
            Self::Q8 => &[(2, 0), (32, 8)],
        }
    }
}

// Gray code each packed nibble or two-bit symbol independently. The two
// central codes then differ only in their sign plane. Signed Q8 uses zigzag.
#[inline]
fn fold(b: u8, bits: usize) -> u8 {
    match bits {
        2 => b ^ ((b >> 1) & 0x55),
        4 => b ^ ((b >> 1) & 0x77),
        8 => (b << 1) ^ ((b as i8 >> 7) as u8),
        _ => unreachable!(),
    }
}
#[inline]
fn unfold(b: u8, bits: usize) -> u8 {
    match bits {
        2 => fold(b, 2),
        4 => {
            let x = fold(b, 4);
            x ^ ((x >> 2) & 0x33)
        }
        8 => (b >> 1) ^ 0u8.wrapping_sub(b & 1),
        _ => unreachable!(),
    }
}
fn split(src: &[u8], bits: usize, planes: &mut [Vec<u8>]) {
    if bits == 0 {
        planes[0].extend_from_slice(src);
        return;
    }
    for group in src.chunks_exact(bits) {
        let mut word = 0u64;
        for (i, &b) in group.iter().enumerate() {
            let b = fold(b, bits);
            word |= (b as u64) << (8 * i);
        }
        for (p, out) in planes.iter_mut().enumerate() {
            let mut byte = 0;
            for i in 0..8 {
                byte |= (((word >> (i * bits + p)) & 1) as u8) << i
            }
            out.push(byte);
        }
    }
}
// Spread the eight bits of one plane to the corresponding symbol slots.
// Three 2 KiB tables replace a variable-shift loop in the decoder.
const fn spread(width: usize) -> [u64; 256] {
    let mut table = [0; 256];
    let mut byte = 0;
    while byte < 256 {
        let mut i = 0;
        while i < 8 {
            table[byte] |= (((byte >> i) & 1) as u64) << (width * i);
            i += 1;
        }
        byte += 1;
    }
    table
}
const TABLES: [[u64; 256]; 3] = [spread(2), spread(4), spread(8)];
fn join(dst: &mut [u8], bits: usize, planes: &[Vec<u8>], block: usize) {
    if bits == 0 {
        dst.copy_from_slice(&planes[0][block * dst.len()..][..dst.len()]);
        return;
    }
    let table = &TABLES[bits.ilog2() as usize - 1];
    let start = block * (dst.len() / bits);
    for (j, group) in dst.chunks_exact_mut(bits).enumerate() {
        let mut word = 0u64;
        for (p, plane) in planes.iter().enumerate() {
            let byte = plane[start + j];
            word |= table[byte as usize] << p;
        }
        for (i, b) in group.iter_mut().enumerate() {
            let v = (word >> (8 * i)) as u8;
            *b = unfold(v, bits);
        }
    }
}
/// Encode one page of 1..=kind.page_blocks() complete blocks. Concatenate pages
/// without padding and use decode_next to consume them in order.
pub fn encode(kind: Kind, data: &[u8]) -> io::Result<Vec<u8>> {
    let count = data.len() / kind.bytes();
    if !(1..=kind.page_blocks()).contains(&count) || data.len() != count * kind.bytes() {
        return Err(invalid());
    }
    let mut out = b"OXEZ\x01".to_vec();
    out.push(kind as u8);
    out.extend((count as u16).to_le_bytes());
    if kind == Kind::BF16 {
        // LE bytes Efffffff sEEEEEEE. Keep all sign and fraction bits opaque.
        let mut exponent = Vec::with_capacity(count);
        let mut payload = Vec::with_capacity(count);
        for &[lo, hi] in data.as_chunks::<2>().0 {
            exponent.push((hi << 1) | (lo >> 7));
            payload.push((hi & 128) | (lo & 127));
        }
        ans::encode(&exponent, &mut out);
        out.extend(payload);
    }
    let mut offset = 0;
    for &(size, bits) in kind.layout() {
        let mut planes = (0..bits.max(1))
            .map(|_| Vec::with_capacity(count * size / bits.max(1)))
            .collect::<Vec<_>>();
        for b in data.chunks_exact(kind.bytes()) {
            split(&b[offset..offset + size], bits, &mut planes)
        }
        for stream in planes {
            ans::encode(&stream, &mut out)
        }
        offset += size;
    }
    Ok(out)
}
pub fn decode(mut page: &[u8]) -> io::Result<(Kind, Vec<u8>)> {
    let result = decode_next(&mut page)?;
    if !page.is_empty() {
        return Err(invalid());
    }
    Ok(result)
}
/// Consume exactly one page. On malformed input the cursor is unchanged.
pub fn decode_next(input: &mut &[u8]) -> io::Result<(Kind, Vec<u8>)> {
    let mut page = *input;
    let mut h = [0; 8];
    page.read_exact(&mut h)?;
    if &h[..5] != b"OXEZ\x01" {
        return Err(invalid());
    }
    let kind = Kind::from_ggml(h[5] as u32).ok_or_else(invalid)?;
    let count = u16::from_le_bytes([h[6], h[7]]) as usize;
    if !(1..=kind.page_blocks()).contains(&count) {
        return Err(invalid());
    }
    let mut out = vec![0; count * kind.bytes()];
    if kind == Kind::BF16 {
        let exponent = ans::decode(&mut page, count)?;
        let (payload, rest) = page.split_at_checked(count).ok_or_else(invalid)?;
        for ((dst, e), &p) in out
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(exponent)
            .zip(payload)
        {
            dst.copy_from_slice(&[(e << 7) | (p & 127), (e >> 1) | (p & 128)]);
        }
        page = rest;
    }
    let mut offset = 0;
    for &(size, bits) in kind.layout() {
        let n = bits.max(1);
        let planes = (0..n)
            .map(|_| ans::decode(&mut page, count * size / n))
            .collect::<io::Result<Vec<_>>>()?;
        for (i, b) in out.chunks_exact_mut(kind.bytes()).enumerate() {
            join(&mut b[offset..offset + size], bits, &planes, i)
        }
        offset += size;
    }
    *input = page;
    Ok((kind, out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::Write,
        process::{Command, Stdio},
    };
    fn digest(bytes: &[u8]) -> Vec<u8> {
        let mut cmd = if cfg!(target_os = "macos") {
            let mut c = Command::new("shasum");
            c.args(["-a", "256"]);
            c
        } else {
            Command::new("sha256sum")
        };
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(bytes).unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success());
        out.stdout[..64].to_vec()
    }
    #[test]
    fn bf16_rans_odd_lane_tail() {
        let mut state = 19u32;
        let raw: Vec<_> = (0..32761)
            .flat_map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let exp = 118 + (state >> 28) as u16;
                ((state as u16 & 0x807f) | (exp << 7)).to_le_bytes()
            })
            .collect();
        let page = encode(Kind::BF16, &raw).unwrap();
        assert_eq!(page[8], 2);
        let (_, out) = decode(&page).unwrap();
        assert_eq!(digest(&raw), digest(&out));
        assert_eq!(raw, out);
        assert!(page.len() * 4 < raw.len() * 3 + 1024);
        for i in [8, 9, 15, page.len() / 2, page.len() - 1] {
            let mut input = &page[..i];
            assert!(decode_next(&mut input).is_err());
            assert_eq!(input.len(), i);
        }
    }
    #[test]
    fn every_bf16_pattern() {
        let raw: Vec<_> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
        let mut result = vec![];
        for chunk in raw.chunks(2 * Kind::BF16.page_blocks()) {
            let page = encode(Kind::BF16, chunk).unwrap();
            let (kind, bytes) = decode(&page).unwrap();
            assert_eq!(kind, Kind::BF16);
            result.extend(bytes);
        }
        assert_eq!(digest(&raw), digest(&result));
        assert_eq!(raw, result);
        for n in 1..=65 {
            let page = encode(Kind::BF16, &raw[..2 * n]).unwrap();
            assert_eq!(decode(&page).unwrap().1, &raw[..2 * n]);
            for i in 0..page.len() {
                assert!(decode(&page[..i]).is_err());
            }
        }
        assert!(encode(Kind::BF16, &raw[..3]).is_err());
    }
}
pub mod luth;
pub mod trellis;
