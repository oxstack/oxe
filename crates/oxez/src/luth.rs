//! OXEZ-LUTH. Each tile has 32 equal-stride, independently addressable
//! streams. Four bytes become eight 4-bit planes, least significant first.
//! Canonical alphabet 0,15,1,2,3..14 with lengths 2,2,4,4,5..5.
fn code(s: u8) -> (u32, usize) {
    let (v, n): (u32, _) = match s {
        0 => (0, 2),
        15 => (1, 2),
        1 | 2 => (7 + s as u32, 4),
        _ => (17 + s as u32, 5),
    };
    (v.reverse_bits() >> (32 - n), n)
}
pub fn table() -> [u16; 1024] {
    let mut t = [0; 1024];
    for s in 0..16 {
        let (v, n) = code(s);
        for i in (v as usize..1024).step_by(1 << n) {
            t[i] = s as u16 | (n as u16) << 8
        }
    }
    t
}
pub struct Tile {
    stride: usize,
    data: Vec<u8>,
    width: usize,
}
impl Tile {
    pub fn stride(&self) -> usize {
        self.stride
    }
    pub fn streams(&self) -> &[u8] {
        &self.data
    }
    /// Little-endian byte width and stride followed by 32 padded streams.
    pub fn serialize(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(4 + self.data.len());
        v.extend_from_slice(&(self.width as u16).to_le_bytes());
        v.extend_from_slice(&(self.stride as u16).to_le_bytes());
        v.extend_from_slice(&self.data);
        v
    }
    pub fn parse(wire: &[u8]) -> Option<Self> {
        let ([a, b, c, d], data) = wire.split_first_chunk::<4>()?;
        let width = u16::from_le_bytes([*a, *b]) as usize;
        let stride = u16::from_le_bytes([*c, *d]) as usize;
        if !matches!(width, 34 | 144 | 210 | 512)
            || !(2..=width.div_ceil(4) * 5 + 2).contains(&stride)
            || data.len() != stride * 32
        {
            return None;
        }
        // Validate every lane before the SIMD loop can read its guard.
        let lut = table();
        for row in data.chunks_exact(stride) {
            let mut p = 0;
            for _ in 0..width.div_ceil(4) * 8 {
                let word = u16::from_le_bytes(*row.get(p / 8..)?.first_chunk()?);
                p += (lut[((word >> (p % 8)) & 31) as usize] >> 8) as usize;
            }
            if p.div_ceil(8) + 2 > stride {
                return None;
            }
        }
        Some(Self {
            width,
            stride,
            data: data.to_vec(),
        })
    }
    pub fn decode(&self) -> Vec<u8> {
        static LUT: std::sync::OnceLock<[u16; 1024]> = std::sync::OnceLock::new();
        self.decode_with(LUT.get_or_init(table))
    }
}
pub fn encode(input: &[u8]) -> Option<Tile> {
    if !matches!(input.len(), 1088 | 4608 | 6720 | 16384) {
        return None;
    }
    let width = input.len() / 32;
    let mut data = Vec::new();
    let mut stride = 0;
    let mut lanes = Vec::new();
    for row in input.chunks_exact(width) {
        let mut lane = vec![0; width * 5 / 2 + 4];
        let mut pos = 0;
        for chunk in row.chunks(4) {
            for bit in 0..8 {
                let s = chunk
                    .iter()
                    .enumerate()
                    .fold(0, |a, (j, b)| a | (((b >> bit) & 1) << j));
                let (v, n) = code(s);
                let bits = (v << (pos % 8)) as u16;
                lane[pos / 8] |= bits as u8;
                lane[pos / 8 + 1] |= (bits >> 8) as u8;
                pos += n;
            }
        }
        stride = stride.max(pos.div_ceil(8) + 2);
        lanes.push(lane);
    }
    for lane in lanes {
        data.extend_from_slice(&lane[..stride])
    }
    Some(Tile {
        width,
        stride,
        data,
    })
}
#[cfg(not(target_arch = "aarch64"))]
fn word(row: &[u8], pos: usize) -> u32 {
    let b = &row[pos / 8..];
    u32::from_le_bytes([b[0], b[1], b[2], 0])
}
#[cfg(target_arch = "aarch64")]
impl Tile {
    /// The 1024-entry table repeats every 32 indices since no code is
    /// longer than five bits. Fold aliases into a pair of vector registers
    /// and pack the length into the upper nibble for one TBL per 16 symbols.
    fn decode_with(&self, t: &[u16; 1024]) -> Vec<u8> {
        use std::arch::aarch64::*;
        let book: [u8; 32] = std::array::from_fn(|i| ((t[i] & 15) | (t[i] >> 4)) as u8);
        let mut out = vec![0; 32 * self.width];
        // SAFETY: NEON is baseline on the supported AArch64 targets.
        // Vector loads and stores below cover fixed-size local arrays only.
        // Stream gathers use checked slices, including the final guard.
        unsafe {
            let lut = vld1q_u8_x2(book.as_ptr());
            for base in [0, 16] {
                let mut pos = [0usize; 16];
                for i in (0..self.width).step_by(4) {
                    let mut bytes = [vdupq_n_u8(0); 4];
                    for bit in 0..8 {
                        let mut words = [0u16; 16];
                        let mut shifts = [0i16; 16];
                        for (j, &p) in pos.iter().enumerate() {
                            let offset = (base + j) * self.stride + p / 8;
                            words[j] =
                                u16::from_le_bytes([self.data[offset], self.data[offset + 1]]);
                            shifts[j] = -((p % 8) as i16);
                        }
                        let w = vld1q_u16_x2(words.as_ptr());
                        let s = vld1q_s16_x2(shifts.as_ptr());
                        let idx = vcombine_u8(
                            vmovn_u16(vshlq_u16(w.0, s.0)),
                            vmovn_u16(vshlq_u16(w.1, s.1)),
                        );
                        let entries = vqtbl2q_u8(lut, vandq_u8(idx, vdupq_n_u8(31)));
                        let mut lengths = [0u8; 16];
                        vst1q_u8(lengths.as_mut_ptr(), vshrq_n_u8::<4>(entries));
                        for (p, n) in pos.iter_mut().zip(lengths) {
                            *p += n as usize
                        }
                        for (j, v) in bytes.iter_mut().enumerate() {
                            let plane = vandq_u8(entries, vdupq_n_u8(1 << j));
                            *v = vorrq_u8(*v, vshlq_u8(plane, vdupq_n_s8(bit - j as i8)));
                        }
                    }
                    for (b, v) in bytes.into_iter().take(4.min(self.width - i)).enumerate() {
                        let mut row = [0u8; 16];
                        vst1q_u8(row.as_mut_ptr(), v);
                        for (lane, x) in row.into_iter().enumerate() {
                            out[(base + lane) * self.width + i + b] = x
                        }
                    }
                }
            }
        }
        out
    }
}
#[cfg(not(target_arch = "aarch64"))]
fn indices(words: [u32; 4], shift: [i32; 4]) -> [u32; 4] {
    std::array::from_fn(|i| (words[i] >> -shift[i]) & 1023)
}
#[cfg(not(target_arch = "aarch64"))]
impl Tile {
    fn decode_with(&self, t: &[u16; 1024]) -> Vec<u8> {
        let mut out = vec![0; self.width * 32];
        for base in (0..32).step_by(4) {
            let mut p = [0usize; 4];
            for i in (0..self.width).step_by(4) {
                let mut packed = [0u32; 4];
                for bit in 0..8 {
                    let idx = indices(
                        std::array::from_fn(|j| word(&self.data[(base + j) * self.stride..], p[j])),
                        p.map(|x| -((x % 8) as i32)),
                    );
                    for j in 0..4 {
                        let entry = t[idx[j] as usize];
                        p[j] += (entry >> 8) as usize;
                        packed[j] |= (((entry as u32 & 15) * 0x204081) & 0x01010101) << bit;
                    }
                }
                for (j, x) in packed.iter().enumerate() {
                    let start = (base + j) * self.width + i;
                    let n = 4.min(self.width - i);
                    out[start..start + n].copy_from_slice(&x.to_le_bytes()[..n])
                }
            }
        }
        out
    }
}
#[test]
fn exact() {
    let mut seed = 9u32;

    for (name, n) in [("Q4_K", 144), ("Q6_K", 210), ("Q8_0", 34), ("BF16", 512)] {
        for mask in [255, 7] {
            let src: Vec<_> = (0..32 * n)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 24) as u8 & mask
                })
                .collect();
            let tile = encode(&src).unwrap();
            let wire = tile.serialize();
            assert!(Tile::parse(&wire[1..]).is_none());
            assert_eq!(Tile::parse(&wire).unwrap().decode(), src);
            assert_eq!(tile.decode(), src);
            let start = std::time::Instant::now();
            for _ in 0..200 {
                std::hint::black_box(tile.decode());
            }
            eprintln!(
                "{name} mask={mask} {}/{} {:.4} GB/s",
                tile.data.len() + 4,
                src.len(),
                src.len() as f64 * 200e-9 / start.elapsed().as_secs_f64()
            );
        }
    }
}
