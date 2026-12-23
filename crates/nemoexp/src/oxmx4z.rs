//! Private, in-memory expert records. W1 is block-major, packed W2 is
//! scales-first. A clear tag means the original image follows verbatim.
use memmap2::MmapMut;

// Canonical codes in MSB order. Both signed zeros share the first leaf.
const CODE: [(u32, u32); 16] = [
    (0, 2),
    (2, 3),
    (4, 3),
    (12, 4),
    (56, 6),
    (58, 6),
    (60, 6),
    (62, 6),
    (0, 2),
    (3, 3),
    (5, 3),
    (13, 4),
    (57, 6),
    (59, 6),
    (61, 6),
    (63, 6),
];

const fn leaf(bits: usize) -> (usize, usize) {
    let mut i = 0;
    while i < 16 {
        let (code, len) = CODE[i];
        if bits >> (8 - len) == code as usize {
            return (i, len as usize);
        }
        i += 1;
    }
    unreachable!()
}
// Low byte is the packed pair. A single leaf has a zero length in
// the upper nibble and requires another lookup.
pub(crate) const TABLE: [u16; 256] = {
    let mut t = [0; 256];
    let mut i = 0;
    while i < 256 {
        let (a, l) = leaf(i);
        let (b, m) = leaf((i << l) & 255);
        t[i] = (a
            | (l << 8)
            | if l + m <= 8 {
                (b << 4) | ((l + m) << 12)
            } else {
                0
            }) as u16;
        i += 1;
    }
    t
};

pub(crate) struct Record {
    #[cfg(target_os = "macos")]
    pub(crate) registration: crate::metal::Registration,
    #[cfg(target_os = "macos")]
    pub(crate) finite_down: bool,
    payload: MmapMut,
    offsets: Vec<[u32; 4]>,
    len: usize,
}
impl Record {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn charge(&self) -> usize {
        self.len().next_multiple_of(rustix::param::page_size()) + self.offsets.capacity() * 16
    }
    pub fn encode(raw: &[u8]) -> Result<Self, String> {
        #[cfg(target_os = "macos")]
        let indexed = crate::metal::compressed();
        #[cfg(not(target_os = "macos"))]
        let indexed = false;
        Self::encode_indexed(raw, indexed)
    }
    #[cfg(target_os = "macos")]
    pub(crate) fn indexed(&self) -> Option<(&[u8], &[[u32; 4]])> {
        (!self.offsets.is_empty()).then_some((&self.payload, &self.offsets))
    }
    fn encode_indexed(raw: &[u8], indexed: bool) -> Result<Self, String> {
        // Absolute bit cursors for each W1 row and each transposed W2 neuron.
        let mut index = if indexed && raw.len() == crate::NANO.hidden * crate::NANO.latent / 32 * 34
        {
            vec![[0; 4]; 2 * crate::NANO.hidden]
        } else {
            vec![]
        };
        let blocks = raw.len() / 34;
        assert_eq!(blocks * 34, raw.len());
        let (up, down) = raw.split_at(raw.len() / 2);
        let (scales, codes) = down.split_at(blocks);
        let mut buf = Vec::with_capacity(raw.len() + 32);
        buf.push(1);
        buf.extend(up.as_chunks::<17>().0.iter().map(|b| b[0]));
        buf.extend_from_slice(scales);
        // Each lane produces four bytes per block. Pad the last word so
        // lookahead never crosses the allocation.
        for lane in 0..4 {
            let header = buf.len();
            buf.extend_from_slice(&[0; 4]);
            let mut bits = 0u32;
            let mut n = 0;
            for (i, chunk) in up
                .as_chunks::<17>()
                .0
                .iter()
                .map(|b| &b[1..])
                .chain(codes.as_chunks::<16>().0.iter().map(|c| c.as_slice()))
                .enumerate()
            {
                let stride = crate::NANO.latent / 32;
                if !index.is_empty() && i % stride == 0 {
                    index[i / stride][lane] = (buf.len() * 8 + n as usize) as u32;
                }
                for &v in chunk[lane * 4..][..4].iter() {
                    for c in [v & 15, v >> 4] {
                        let (code, l) = CODE[c as usize];
                        bits = (bits << l) | code;
                        n += l;
                        if n >= 8 {
                            n -= 8;
                            buf.push((bits >> n) as u8)
                        }
                    }
                }
                if buf.len() + 9 >= raw.len() {
                    buf.clear();
                    buf.push(0);
                    buf.extend_from_slice(raw);
                    return Self::copy(&buf);
                }
            }
            buf.push((bits << (8 - n)) as u8);
            buf.extend_from_slice(&[0; 8]);
            let size = (buf.len() - header - 4) as u32;
            buf[header..header + 4].copy_from_slice(&size.to_le_bytes());
        }
        if buf.len() > raw.len() {
            buf.clear();
            buf.push(0);
            buf.extend_from_slice(raw)
        }
        let mut record = Self::copy(&buf)?;
        if buf[0] == 1 {
            #[cfg(target_os = "macos")]
            if !index.is_empty() {
                // A larger exponent can overflow before multiplication by zero.
                record.finite_down = scales.iter().all(|&e| e <= 252);
            }
            record.offsets = index;
        }
        Ok(record)
    }
    fn copy(buf: &[u8]) -> Result<Self, String> {
        let mut map = MmapMut::map_anon(buf.len().next_multiple_of(rustix::param::page_size()))
            .map_err(|e| e.to_string())?;
        map[..buf.len()].copy_from_slice(buf);
        Ok(Self {
            #[cfg(target_os = "macos")]
            registration: Default::default(),
            #[cfg(target_os = "macos")]
            finite_down: false,
            payload: map,
            offsets: vec![],
            len: buf.len(),
        })
    }
    pub fn decode(&self, out: &mut [u8]) {
        let src = &self.payload[1..self.len()];
        if self.payload[0] == 0 {
            return out.copy_from_slice(src);
        }
        let blocks = out.len() / 34;
        let (up, down) = out.split_at_mut(blocks * 17);
        let (scales, codes) = down.split_at_mut(blocks);
        scales.copy_from_slice(&src[blocks..2 * blocks]);
        let mut rest = &src[2 * blocks..];
        let streams: [&[u8]; 4] = std::array::from_fn(|_| {
            let n = u32::from_le_bytes(rest[..4].try_into().unwrap()) as usize;
            let (stream, next) = rest[4..].split_at(n);
            rest = next;
            stream
        });
        let mut pos = [0usize; 4];
        for chunk in up
            .as_chunks_mut::<17>()
            .0
            .iter_mut()
            .enumerate()
            .map(|(i, b)| {
                b[0] = src[i];
                &mut b[1..]
            })
            .chain(
                codes
                    .as_chunks_mut::<16>()
                    .0
                    .iter_mut()
                    .map(|c| c.as_mut_slice()),
            )
        {
            // Four pairs consume at most 48 bits per lane. One unaligned
            // window covers all four plus the starting bit offset.
            let mut words: [u64; 4] = std::array::from_fn(|lane| {
                let p = pos[lane];
                u64::from_be_bytes(streams[lane][p / 8..][..8].try_into().unwrap()) << (p % 8)
            });
            for j in 0..4 {
                for lane in 0..4 {
                    let word = words[lane];
                    let t = TABLE[(word >> 56) as usize];
                    let (value, len) = if t >> 12 != 0 {
                        (t as u8, t >> 12)
                    } else {
                        let l = t >> 8;
                        let second = TABLE[((word << l) >> 56) as usize];
                        (t as u8 | ((second as u8) << 4), l + ((second >> 8) & 15))
                    };
                    chunk[lane * 4 + j] = value;
                    words[lane] <<= len;
                    pos[lane] += len as usize;
                }
            }
        }
    }
}

#[derive(Default)]
pub(crate) struct Tier {
    pub hot: Option<usize>,
    pub records: std::collections::HashMap<usize, Record>,
    pub bytes: usize,
    pub hits: std::sync::atomic::AtomicU64,
}
impl Tier {
    pub fn remove(&mut self, k: usize) -> Option<Record> {
        let r = self.records.remove(&k)?;
        self.bytes -= r.charge();
        Some(r)
    }
    pub fn trim(&mut self, budget: usize, count: &[u32], age: &[u64]) {
        while self.bytes > budget {
            let k = *self
                .records
                .keys()
                .min_by_key(|&&k| (count[k], age[k], k))
                .unwrap();
            self.remove(k);
        }
    }
    pub fn insert(
        &mut self,
        k: usize,
        raw: &[u8],
        budget: usize,
        count: &[u32],
        age: &[u64],
    ) -> Result<(), String> {
        if budget == 0 {
            return Ok(());
        }
        let record = Record::encode(raw)?;
        if record.charge() <= budget {
            self.remove(k);
            self.bytes += record.charge();
            self.records.insert(k, record);
            self.trim(budget, count, age);
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::mxfp4;
    pub fn random(seed: &mut u32) -> u8 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 17;
        *seed ^= *seed << 5;
        *seed as u8
    }
    // Sum of twelve uniforms, quantized to the nearest E2M1 level.
    pub fn fixture(k: usize, h: usize) -> Vec<u8> {
        let mut seed = 731;
        let mut code = || {
            let x = (0..12)
                .map(|_| f32::from(random(&mut seed)) / 255.)
                .sum::<f32>()
                - 6.;
            let v = x.abs() * 1.6;
            let c = [0.5, 1.5, 2.5, 3.5, 5., 7., 10.].partition_point(|&t| t < v);
            c as u8 | if x < 0. { 8 } else { 0 }
        };
        let n = k * h / 32;
        let mut raw = vec![121; n * 34];
        for b in raw[..n * 17].as_chunks_mut::<17>().0 {
            for v in &mut b[1..] {
                *v = code() | (code() << 4)
            }
        }
        for v in &mut raw[n * 18..] {
            *v = code() | (code() << 4)
        }
        raw
    }
    fn canonical(v: u8) -> u8 {
        let f = |n| if n == 8 { 0 } else { n };
        f(v & 15) | (f(v >> 4) << 4)
    }
    #[test]
    fn all_codes_scales_and_raw_fallback() {
        let mut raw = vec![0; 34 * 1024];
        for i in 0..1024 {
            raw[17 * i] = i as u8;
            raw[17 * i + 1] = i as u8;
            raw[17 * 1024 + i] = i as u8;
            raw[18 * 1024 + i] = i as u8;
        }
        let mut dst = vec![0; raw.len()];
        let r = Record::encode(&raw).unwrap();
        assert_eq!(r.payload[0], 1);
        r.decode(&mut dst);
        for i in 0..1024 {
            raw[17 * i + 1] = canonical(i as u8);
            raw[18 * 1024 + i] = canonical(i as u8)
        }
        assert_eq!(raw, dst);
        let mut seed = 95;
        raw.fill_with(|| random(&mut seed));
        let r = Record::encode(&raw).unwrap();
        assert_eq!(r.payload[0], 0);
        assert!(r.len() * 1000 < raw.len() * 1001);
        r.decode(&mut dst);
        assert_eq!(raw, dst);
    }
    pub fn parity(raw: &[u8], dst: &[u8], k: usize, h: usize) {
        let mut seed = 13;
        let x: Vec<_> = (0..k)
            .map(|_| f32::from(random(&mut seed)) - 128.)
            .collect();
        let apply = |data: &[u8]| {
            let (up, down) = data.split_at(data.len() / 2);
            let mut a = vec![0.; h];
            mxfp4::gemv(up, &x, &mut a).unwrap();
            let (scales, codes) = down.split_at(h * k / 32);
            let mut y = vec![0.; k];
            mxfp4::apply(h, k, scales, codes, &a, &mut y).unwrap();
            a.extend(y);
            a.into_iter().map(f32::to_bits).collect::<Vec<_>>()
        };
        assert_eq!(apply(raw), apply(dst));
    }
    #[test]
    fn both_projections_bitwise() {
        let mut raw = fixture(128, 512);
        for adversarial in [false, true] {
            if adversarial {
                for b in raw[..128 * 512 / 32 * 17].as_chunks_mut::<17>().0 {
                    b[1..].fill(0x88);
                    b[1] = 0xf7
                }
                raw[128 * 512 / 32 * 18..].fill(0x80);
            }
            let mut dst = vec![0; raw.len()];
            let r = Record::encode(&raw).unwrap();
            assert_eq!(r.payload[0], 1);
            r.decode(&mut dst);
            parity(&raw, &dst, 128, 512);
        }
    }
}
