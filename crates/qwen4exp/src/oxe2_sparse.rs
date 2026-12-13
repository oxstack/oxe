//! OXE2 v2. Portable, bias-free SwiGLU reference. Never substitute this arithmetic
//! for a backend's activation quantizer, fused dot, or reduction tree.
//! The GGUF is the cold archive. Every image byte is checked against it before use.

use gguf::GgmlType;
use std::io::{Error, ErrorKind, Result};
use std::sync::OnceLock;

pub const PAGE: usize = 4096;
pub const MAX_MATRIX: usize = 256 << 20;
const PREFIX: usize = 64;

fn invalid(msg: &str) -> Error {
    Error::new(ErrorKind::InvalidData, msg)
}

fn word(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}

fn half(b: &[u8]) -> f32 {
    let h = word(b) as u32;
    let e = (h >> 10) & 31;
    let m = h & 1023;
    let abs = match e {
        0 => m as f32 * (1.0 / 16777216.0),
        31 => f32::from_bits(0x7f800000 | m << 13),
        _ => f32::from_bits((e + 112) << 23 | m << 13),
    };
    if h & 32768 != 0 {
        -abs
    } else {
        abs
    }
}

// GGML quantizer layout, in logical element order. No dot-product
// reassociation. The scanner also checks zero codes and affine cancellation.
fn weight(t: u32, b: &[u8], i: usize) -> f32 {
    const IQ4: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    let group = i / 32;
    let lane = i % 32;
    let nibble = |v: u8, high: usize| (v >> (4 * high)) & 15;
    match t {
        0 => f32::from_le_bytes(b.try_into().unwrap()),
        1 => half(b),
        30 => f32::from_bits((word(b) as u32) << 16),
        2 | 3 | 6 | 7 => {
            let affine = t == 3 || t == 7;
            let mut q = nibble(b[b.len() - 16 + i % 16], i / 16);
            if t >= 6 {
                q |= ((b[b.len() - 20 + i / 8] >> (i % 8)) & 1) << 4;
            }
            if affine {
                half(b) * q as f32 + half(&b[2..])
            } else {
                half(b) * (q as f32 - if t >= 6 { 16.0 } else { 8.0 })
            }
        }
        8 => half(b) * b[2 + i] as i8 as f32,
        10 | 11 => {
            let j = i / 16;
            let index = i / 128 * 32 + lane;
            let code = |off: usize| ((b[off + index] >> (group % 4 * 2)) & 3) as f32;
            if t == 10 {
                half(&b[80..]) * (b[j] & 15) as f32 * code(16) - half(&b[82..]) * (b[j] >> 4) as f32
            } else {
                let s = nibble(b[96 + j % 8], j / 8) | (((b[104 + j % 4] >> (j / 4 * 2)) & 3) << 4);
                let q = code(32)
                    - if b[lane] & (1 << group) == 0 {
                        4.0
                    } else {
                        0.0
                    };
                half(&b[108..]) * (s as f32 - 32.0) * q
            }
        }
        12 | 13 => {
            let s = &b[4..16];
            let j = group % 4;
            let (d, m) = if group < 4 {
                (s[j] & 63, s[j + 4] & 63)
            } else {
                (
                    (s[j + 8] & 15) | ((s[j] >> 6) << 4),
                    (s[j + 8] >> 4) | ((s[j + 4] >> 6) << 4),
                )
            };
            let mut q = nibble(b[b.len() - 128 + group / 2 * 32 + lane], group % 2);
            if t == 13 {
                q |= ((b[16 + lane] >> group) & 1) << 4;
            }
            half(b) * d as f32 * q as f32 - half(&b[2..]) * m as f32
        }
        14 => {
            let lo = nibble(b[i / 128 * 64 + i % 64], group / 2 % 2);
            let hi = (b[128 + i / 128 * 32 + lane] >> (group % 4 * 2)) & 3;
            half(&b[208..]) * b[192 + i / 16] as i8 as f32 * ((lo | (hi << 4)) as f32 - 32.0)
        }
        15 => f32::from_le_bytes(b[..4].try_into().unwrap()) * b[4 + i] as i8 as f32,
        20 | 23 => {
            let scale = if t == 23 {
                let hi = ((word(&b[2..]) >> (group * 2)) & 3) as u8;
                (nibble(b[4 + group / 2], group % 2) | (hi << 4)) as f32 - 32.0
            } else {
                1.0
            };
            let q = nibble(
                b[if t == 23 { 8 } else { 2 } + group * 16 + lane % 16],
                lane / 16,
            );
            half(b) * scale * IQ4[q as usize] as f32
        }
        _ => unreachable!("checked quantizer"),
    }
}

#[derive(Clone, Copy)]
struct Layout {
    ty: u32,
    elements: usize,
    bytes: usize,
    stride: usize,
}

impl Layout {
    fn new(ty: u32, width: usize) -> Result<Self> {
        let (_, n, b) = GgmlType(ty)
            .info()
            .ok_or_else(|| invalid("unknown GGML type"))?;
        let elements = n as usize;
        let bytes = b as usize;
        if width == 0 || width > 131072 || !width.is_multiple_of(elements) {
            return Err(invalid("invalid row width or partial quant block"));
        }
        Ok(Self {
            ty,
            elements,
            bytes,
            stride: width / elements * bytes,
        })
    }

    fn evaluable(self) -> bool {
        matches!(self.ty, 0..=3 | 6..=8 | 10..=15 | 20 | 23 | 30)
    }

    fn silent(self, row: &[u8]) -> bool {
        row.chunks_exact(self.bytes).all(|b| {
            // IQ grids have no zero entry and a nonzero odd local scale.
            // No table lookup is necessary for this certificate.
            if matches!(self.ty, 16..=18 | 21 | 22) {
                return word(b) & 0x7fff == 0;
            }
            if matches!(self.ty, 12 | 13) && word(b) & 0x7fff == 0 && word(&b[2..]) & 0x7fff == 0 {
                return true;
            }
            (0..self.elements).all(|i| weight(self.ty, b, i) == 0.0)
        })
    }

    fn dot(self, row: &[u8], x: &[f32], skip: &[bool]) -> f32 {
        let mut acc = 0.0;
        for (k, b) in row.chunks_exact(self.bytes).enumerate() {
            if skip.get(k) == Some(&true) {
                continue;
            }
            for i in 0..self.elements {
                acc += weight(self.ty, b, i) * x[k * self.elements + i];
            }
        }
        acc
    }
}

/// Expand one GGML row in logical order for activation replay.
pub fn decode_row(ty: u32, width: usize, row: &[u8]) -> Result<Vec<f32>> {
    let layout = Layout::new(ty, width)?;
    if !layout.evaluable() || row.len() != layout.stride {
        return Err(invalid("unsupported or malformed replay row"));
    }
    let mut out = Vec::with_capacity(width);
    for block in row.chunks_exact(layout.bytes) {
        out.extend((0..layout.elements).map(|i| weight(ty, block, i)));
    }
    Ok(out)
}

/// One expert in GGML order. Dense and shared FFNs use expert zero.
pub struct Expert<'a> {
    width: usize,
    rows: usize,
    layout: [Layout; 3],
    data: [&'a [u8]; 3],
    plan: OnceLock<Plan>,
}

impl<'a> Expert<'a> {
    pub fn new(width: usize, rows: usize, types: [u32; 3], data: [&'a [u8]; 3]) -> Result<Self> {
        let layout = [
            Layout::new(types[0], width)?,
            Layout::new(types[1], width)?,
            Layout::new(types[2], rows)?,
        ];
        for (j, l) in layout.iter().enumerate() {
            let count = if j == 2 { width } else { rows };
            if data[j].len() > MAX_MATRIX || l.stride.checked_mul(count) != Some(data[j].len()) {
                return Err(invalid("matrix length or budget"));
            }
            if j != 2 && !(l.evaluable() || matches!(l.ty, 16..=18 | 21 | 22)) {
                return Err(invalid("unsupported gate/up quantizer"));
            }
        }
        Ok(Self {
            width,
            rows,
            layout,
            data,
            plan: OnceLock::new(),
        })
    }

    fn row(&self, j: usize, r: usize) -> &'a [u8] {
        let n = self.layout[j].stride;
        &self.data[j][r * n..(r + 1) * n]
    }

    pub fn scan(&self) -> &Plan {
        self.plan.get_or_init(|| self.classify())
    }

    fn classify(&self) -> Plan {
        let mut mask = vec![0u8; self.rows.div_ceil(8)];
        let mut silent = 0;
        for r in 0..self.rows {
            if (0..2).all(|j| self.layout[j].silent(self.row(j, r))) {
                mask[r / 8] |= 1 << (r % 8);
                silent += 1;
            }
        }
        let pair = self.layout[0].stride + self.layout[1].stride;
        let raw = pair * self.rows;
        let header = (PREFIX + mask.len()).next_multiple_of(PAGE);
        let size = (header + pair * (self.rows - silent)).next_multiple_of(PAGE);
        Plan {
            mask,
            silent,
            raw,
            header,
            size,
        }
    }

    /// Canonical record. A raw fallback has no record or alignment cost.
    pub fn pack(&self, id: [u32; 3]) -> Vec<u8> {
        let p = self.scan();
        if !p.profitable() {
            return Vec::new();
        }
        let mut out = self.record_header(id);
        out.reserve_exact(p.size - out.len());
        for r in 0..self.rows {
            if !p.omit(r) {
                out.extend(self.row(0, r));
                out.extend(self.row(1, r));
            }
        }
        out.resize(p.size, 0);
        out
    }

    fn record_header(&self, id: [u32; 3]) -> Vec<u8> {
        let p = self.scan();
        let mut out = Vec::with_capacity(p.header);
        out.extend_from_slice(b"PAIR");
        for n in id
            .into_iter()
            .chain([self.width as u32, self.rows as u32, p.silent as u32])
            .chain(self.layout.map(|l| l.ty))
        {
            out.extend(n.to_le_bytes());
        }
        out.extend((p.size as u64).to_le_bytes());
        out.resize(PREFIX, 0);
        out.extend(&p.mask);
        out.resize(p.header, 0);
        out
    }

    /// Re-derive the complete record from trusted source extents. No image
    /// field is ever used as a length, allocation size, offset or selector.
    pub fn verify<'b>(&'b self, id: [u32; 3], record: &'b [u8]) -> Result<Verified<'b>> {
        let p = self.scan();
        if record.len() != p.record_len()
            || (!record.is_empty() && !record.starts_with(&self.record_header(id)))
        {
            return Err(invalid("noncanonical OXE2 record"));
        }
        let down = self.layout[2];
        let mut skip = vec![false; self.rows / down.elements];
        if !record.is_empty() && down.evaluable() {
            for (k, flag) in skip.iter_mut().enumerate() {
                // Only whole quant blocks. Validate finite coefficients once,
                // before admitting this block to the no-read path.
                *flag = (0..down.elements).all(|i| p.omit(k * down.elements + i))
                    && (0..self.width).all(|r| {
                        let b = &self.row(2, r)[k * down.bytes..(k + 1) * down.bytes];
                        (0..down.elements).all(|i| weight(down.ty, b, i).is_finite())
                    });
            }
        }
        let view = Verified {
            source: self,
            record,
            plan: p,
            skip,
        };
        view.check_reconstruction()?;
        Ok(view)
    }
}

pub struct Plan {
    mask: Vec<u8>,
    pub silent: usize,
    pub raw: usize,
    header: usize,
    size: usize,
}
impl Plan {
    fn omit(&self, r: usize) -> bool {
        self.mask[r / 8] & (1 << (r % 8)) != 0
    }
    fn profitable(&self) -> bool {
        self.size < self.raw
    }
    pub fn record_len(&self) -> usize {
        if self.profitable() {
            self.size
        } else {
            0
        }
    }
}

pub struct Verified<'a> {
    source: &'a Expert<'a>,
    record: &'a [u8],
    plan: &'a Plan,
    skip: Vec<bool>,
}
impl Verified<'_> {
    pub fn down_bytes_skipped(&self) -> usize {
        self.skip.iter().filter(|&&b| b).count() * self.source.layout[2].bytes * self.source.width
    }

    fn pair(&self, r: usize, offset: &mut usize) -> [&[u8]; 2] {
        if self.record.is_empty() || self.plan.omit(r) {
            return [self.source.row(0, r), self.source.row(1, r)];
        }
        [0, 1].map(|j| {
            let start = *offset;
            *offset += self.source.layout[j].stride;
            &self.record[start..*offset]
        })
    }

    /// Invert the interleave one pair at a time, including arbitrary cold codes.
    pub fn check_reconstruction(&self) -> Result<()> {
        let mut pos = self.plan.header;
        for r in 0..self.source.rows {
            for (j, row) in self.pair(r, &mut pos).iter().enumerate() {
                if *row != self.source.row(j, r) {
                    return Err(invalid("reconstruction mismatch"));
                }
            }
        }
        if !self.record.is_empty() && self.record[pos..].iter().any(|&v| v != 0) {
            return Err(invalid("nonzero OXE2 padding"));
        }
        Ok(())
    }

    /// Returns both the full intermediate and the down projection for shadow comparisons.
    pub fn evaluate(&self, x: &[f32], packed: bool) -> Result<(Vec<f32>, Vec<f32>)> {
        let e = self.source;
        if x.len() != e.width
            || !x.iter().all(|v| v.is_finite())
            || !e.layout.iter().all(|l| l.evaluable())
        {
            return Err(invalid("unsupported reference input or quantizer"));
        }
        let mut h = vec![0.0; e.rows];
        let mut pos = self.plan.header;
        let packed = packed && !self.record.is_empty();
        for (r, v) in h.iter_mut().enumerate() {
            if packed && self.plan.omit(r) {
                continue;
            }
            let [g, u] = if packed {
                self.pair(r, &mut pos)
            } else {
                [e.row(0, r), e.row(1, r)]
            };
            let a = e.layout[0].dot(g, x, &[]);
            *v = (a / (1.0 + (-a).exp())) * e.layout[1].dot(u, x, &[]);
        }
        if packed && !h.iter().all(|v| v.is_finite()) {
            return self.evaluate(x, false);
        }
        let skip = if packed { self.skip.as_slice() } else { &[] };
        let y: Vec<f32> = (0..e.width)
            .map(|r| e.layout[2].dot(e.row(2, r), &h, skip))
            .collect();
        if packed && !y.iter().all(|v| v.is_finite()) {
            return self.evaluate(x, false);
        }
        Ok((h, y))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn strict_10032_states() {
        // Mixed positive/negative zero scales with nonzero codes. Five whole
        // down blocks are silent. Partial blocks retain the original dots.
        let mut seed = 0x726f7773u32;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let mut tensor = |n: usize| -> Vec<u8> {
            let mut v = vec![0; 34 * n];
            for b in v.chunks_mut(34) {
                b[1] = 0x20;
                for q in &mut b[2..] {
                    *q = random() as u8;
                }
            }
            v
        };
        let mut gate = tensor(256);
        let mut up = tensor(256);
        let down = tensor(256);
        for i in 0..256 {
            if i < 192 || i % 7 == 0 {
                gate[i * 34 + 1] = 128;
                up[i * 34 + 1] = 0;
            }
        }
        up[34 * 160 + 1] = 0x20; // one-sided zero must remain live
        let e = Expert::new(32, 256, [8; 3], [&gate, &up, &down]).unwrap();
        let id = [2, 1, 9];
        let mut image = e.pack(id);
        assert!(!image.is_empty());
        let v = e.verify(id, &image).unwrap();
        assert_eq!(v.down_bytes_skipped(), 5 * 32 * 34);
        v.check_reconstruction().unwrap();
        for n in 0..10032 {
            let mut x = [0.0; 32];
            for (k, a) in x.iter_mut().enumerate() {
                let uniform = |u: u32| (u as i32 as f32) / 2147483648.0;
                *a = match n {
                    0 => -0.0,
                    1 => f32::MAX,
                    2 => f32::from_bits(1),
                    3..=34 => {
                        if k == n - 3 {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    _ if n % 2 == 0 => uniform(random()) * 8.0,
                    _ => (0..12).map(|_| uniform(random())).sum::<f32>() * 0.5,
                };
            }
            if n > 34 && n % 2 == 1 {
                x[n % 32] *= 8.0;
                let rms = (x.iter().map(|a| a * a).sum::<f32>() / 32.0 + 1e-6).sqrt();
                for a in &mut x {
                    *a /= rms;
                }
            }
            let (h, y) = v.evaluate(&x, false).unwrap();
            let (hp, yp) = v.evaluate(&x, true).unwrap();
            assert_eq!(bits(&h), bits(&hp), "hidden {n}");
            assert_eq!(bits(&y), bits(&yp), "down {n}");
        }
        assert!(v.evaluate(&[f32::NAN; 32], true).is_err());
        assert!(e.verify([2, 1, 8], &image).is_err());
        assert!(e.verify(id, &image[1..]).is_err());
        for i in [0, 40, 64, 100, 4096, image.len() - 1] {
            image[i] ^= 1;
            assert!(e.verify(id, &image).is_err());
            image[i] ^= 1;
        }
    }

    #[test]
    fn affine_and_partial_rows() {
        let mut b = [0xff; 144];
        b[..4].fill(0);
        let l = Layout::new(12, 256).unwrap();
        assert!(l.silent(&b));
        b[3] = 0x3c;
        assert!(!l.silent(&b));
        b[1] = 0x3c;
        b[16..].fill(0x11);
        assert!(l.silent(&b));
        b[143] = 0x21;
        assert!(!l.silent(&b));
        b[1] = 0x7c;
        assert!(!l.silent(&b));
        assert!(Layout::new(12, 257).is_err());
        assert!(Expert::new(usize::MAX, 1, [0; 3], [&[]; 3]).is_err());
        assert!(Expert::new(32, 32, [8; 3], [&[]; 3]).is_err());
    }

    #[test]
    fn quantizer_boundaries() {
        assert_eq!(half(&[1, 0]), 2.0f32.powi(-24));
        assert_eq!(half(&[0, 128]).to_bits(), (-0.0f32).to_bits());
        assert_eq!(decode_row(30, 1, &[128, 63]).unwrap(), [1.0]);

        // Last group uses both the high scale bits and the high code plane.
        let mut q5 = [0; 176];
        q5[1] = 0x3c;
        q5[7] = 0x40;
        q5[15] = 1;
        q5[47] = 0x80;
        q5[175] = 0x30;
        let values = decode_row(13, 256, &q5).unwrap();
        assert_eq!(values[255], 17.0 * 19.0);
        assert!(values[..255].iter().all(|&x| x == 0.0));

        let mut q6 = [0; 210];
        q6[209] = 0x3c;
        q6[207] = 255;
        q6[191] = 0xc0;
        q6[127] = 0xf0;
        let values = decode_row(14, 256, &q6).unwrap();
        assert_eq!(values[255], -31.0);
        assert_eq!(values[254], 32.0);
        assert!(values[..240].iter().all(|&x| x == 0.0));
        for ty in [
            0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 21, 22, 23, 30,
        ] {
            let layout = Layout::new(ty, 256).unwrap();
            assert!(layout.silent(&vec![0; layout.stride]), "type {ty}");
        }
    }

    #[test]
    fn nonfinite_down_block_is_never_skipped() {
        let gate = vec![0; 144 * 32];
        let mut down = vec![0; 256 * 32 * 4];
        down[..4].copy_from_slice(&f32::INFINITY.to_le_bytes());
        let e = Expert::new(256, 32, [12, 12, 0], [&gate, &gate, &down]).unwrap();
        let image = e.pack([0; 3]);
        let v = e.verify([0; 3], &image).unwrap();
        assert_eq!(v.down_bytes_skipped(), 31 * 256 * 4);
        let (_, y) = v.evaluate(&[1.0; 256], true).unwrap();
        assert!(y[0].is_nan());
    }

    #[test]
    fn q4_k_layout_and_down_order() {
        let mut g = vec![0x12; 144 * 256];
        for (r, b) in g.chunks_mut(144).enumerate() {
            b[..4].fill(0);
            if r % 3 == 0 {
                b[1] = 0x20;
            }
        }
        let e = Expert::new(256, 256, [12; 3], [&g, &g, &g]).unwrap();
        let record = e.pack([0; 3]);
        let v = e.verify([0; 3], &record).unwrap();
        assert_eq!(v.plan.silent, 170);
        v.check_reconstruction().unwrap();
        for k in 0..16 {
            let x: Vec<_> = (0..256).map(|i| ((i + k) % 17) as f32 - 7.0).collect();
            let (a, b) = v.evaluate(&x, false).unwrap();
            let (c, d) = v.evaluate(&x, true).unwrap();
            assert_eq!(bits(&a), bits(&c));
            assert_eq!(bits(&b), bits(&d));
        }
    }
}
