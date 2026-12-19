//! OXVD01 ABI. All offsets are implied by fixed dimensions, never input sizes.
use super::*;
const HEADER: usize = 128 + V * 4;
const SIZE: usize = 6_926_464;
const DIMS: [u32; 14] = [
    1,
    HEADER as u32,
    3072,
    384,
    2,
    6,
    2,
    64,
    1024,
    8192,
    32,
    4,
    6885888,
    6893568,
];

fn checksum(data: &[u8]) -> u32 {
    data.iter()
        .fold(2166136261, |h, &b| (h ^ b as u32).wrapping_mul(16777619))
}
fn word(data: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(data[i..i + 4].try_into().unwrap())
}
fn prefix() -> [u8; 128] {
    let mut p = [0; 128];
    p[..8].copy_from_slice(b"OXVD01\0\0");
    for (dst, x) in p[8..].as_chunks_mut::<4>().0.iter_mut().zip(DIMS) {
        dst.copy_from_slice(&x.to_le_bytes())
    }
    p
}
fn offset(r: usize, c: usize, k: usize) -> usize {
    r / 32 * 32 * k + c / 4 * 128 + r % 32 * 4 + c % 4
}
pub(super) fn scale(row: &[f32]) -> f32 {
    // Independent lanes avoid a serial max dependency across long rows.
    let mut lanes = [0u32; 8];
    let (blocks, tail) = row.as_chunks::<8>();
    for x in blocks {
        for (m, v) in lanes.iter_mut().zip(x) {
            *m = (*m).max(v.abs().to_bits())
        }
    }
    let max = f32::from_bits(lanes.into_iter().max().unwrap());
    let s = tail.iter().fold(max, |s, x| s.max(x.abs())) / 127.;
    if s == 0. {
        1.
    } else {
        s
    }
}
pub(super) fn byte(x: f32, scale: f32) -> i8 {
    (x / scale).round_ties_even().clamp(-127., 127.) as i8
}
impl Trainer {
    pub fn export(&self) -> Result<Vec<u8>, String> {
        let mut data = Vec::with_capacity(SIZE);
        data.extend(prefix());
        for id in &self.ids {
            data.extend(id.to_le_bytes())
        }
        for a in &self.layers {
            let start = data.len();
            let k = a.cols;
            data.resize(start + a.param.w.len(), 0);
            for (r, row) in a.param.w.chunks_exact(k).enumerate() {
                let scale = scale(row);
                data.extend(scale.to_le_bytes());
                for (c, &x) in row.iter().enumerate() {
                    if !x.is_finite() {
                        return Err("nonfinite weight".into());
                    }
                    data[start + offset(r, c, k)] = (byte(x, scale) as u8).wrapping_add(128);
                }
            }
        }
        for x in &self.norm.w {
            if !x.is_finite() {
                return Err("nonfinite norm".into());
            }
            data.extend(x.to_le_bytes())
        }
        assert_eq!(data.len(), SIZE);
        let hash = checksum(&data[HEADER..]);
        data[64..68].copy_from_slice(&hash.to_le_bytes());
        Ok(data)
    }
    pub fn load(data: &[u8]) -> Result<Self, String> {
        let mut expected = prefix();
        if data.len() != SIZE {
            return Err("wrong OXVD01 size".into());
        }
        expected[64..68].copy_from_slice(&checksum(&data[HEADER..]).to_le_bytes());
        if data[..128] != expected {
            return Err("bad OXVD01 header/checksum".into());
        }
        let mut model = Self::allocate((0..V).map(|i| word(data, 128 + i * 4)).collect(), true)?;
        let mut pos = HEADER;
        for a in &mut model.layers {
            let k = a.cols;
            let scales = pos + a.param.w.len();
            let mut quant = Quantized {
                weights: Vec::with_capacity(a.param.w.len()),
                scales: Vec::with_capacity(a.rows),
            };
            for (r, row) in a.param.w.chunks_exact_mut(k).enumerate() {
                let s = f32::from_bits(word(data, scales + 4 * r));
                quant.scales.push(s);
                if !s.is_finite() || s <= 0. {
                    return Err("bad row scale".into());
                }
                for (c, x) in row.iter_mut().enumerate() {
                    let q = data[pos + offset(r, c, k)];
                    quant.weights.push(q.wrapping_sub(128) as i8);
                    *x = (q as f32 - 128.) * s;
                    if q == 0 || !x.is_finite() {
                        return Err("bad quantized weight".into());
                    }
                }
            }
            a.quantized = Some(quant);
            pos = scales + a.rows * 4;
        }
        for x in &mut model.norm.w {
            *x = f32::from_bits(word(data, pos));
            pos += 4;
            if !x.is_finite() {
                return Err("bad norm".into());
            }
        }
        Ok(model)
    }
    pub fn verify(&self, other: &Self) -> Result<f64, String> {
        if self.ids != other.ids || self.norm.w != other.norm.w {
            return Err("map or norm mismatch".into());
        }
        let mut min = 1f64;
        for (a, b) in self.layers.iter().zip(&other.layers) {
            let (mut xy, mut xx, mut yy) = (0., 0., 0.);
            for (&x, &y) in a.param.w.iter().zip(&b.param.w) {
                let (x, y) = (x as f64, y as f64);
                xy += x * y;
                xx += x * x;
                yy += y * y;
            }
            let cos = xy / (xx * yy).sqrt();
            if !cos.is_finite() || cos < 0.9995 {
                return Err("poor reconstruction".into());
            }
            min = min.min(cos)
        }
        Ok(min)
    }
}
