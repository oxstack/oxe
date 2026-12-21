//! Integer admission is independent of quantization. Never change group
//! boundaries, requantize the operands, or infer safety from cancellation.
pub const LIMIT: u64 = (1 << 23) - 1;
pub const SIGNED_K_MAX: u32 = (LIMIT / (127 * 127) / 64 * 64) as u32;
pub const MAX_BLOCKS: usize = 64;
pub const RECORD: usize = 3200;
pub const DOTS: usize = 64 * 32;

#[derive(Clone, Copy, Default, Debug)]
pub struct Bounds {
    pub peak: u64,
    pub l1: u64,
}
impl Bounds {
    pub fn add(&mut self, x: i8) {
        let x = u64::from(x.unsigned_abs());
        self.peak = self.peak.max(x);
        self.l1 = self.l1.saturating_add(x);
    }
    pub fn product(self, other: Self) -> u64 {
        self.peak
            .saturating_mul(other.l1)
            .min(self.l1.saturating_mul(other.peak))
    }
    pub fn admits_peak(self, peak: u64, limit: u64) -> bool {
        self.l1.saturating_mul(peak) <= limit.min(LIMIT)
    }
}

/// Tighten the norm bound with the actual absolute products when necessary.
pub fn admits(x: &[i8], w: &[i8], sx: f32, sw: f32) -> bool {
    if x.is_empty() || x.len() != w.len() || !sx.is_finite() || !sw.is_finite() {
        return false;
    }
    let (mut a, mut b) = (Bounds::default(), Bounds::default());
    for (&v, &q) in x.iter().zip(w) {
        a.add(v);
        b.add(q);
    }
    a.product(b) <= LIMIT
        || x.iter()
            .zip(w)
            .try_fold(0u64, |sum, (&v, &q)| {
                let n = sum + u64::from(v.unsigned_abs()) * u64::from(q.unsigned_abs());
                (n <= LIMIT).then_some(n)
            })
            .is_some()
}

/// One K32 group for 64 activation rows and 32 output columns. The unsigned
/// hardware dot and the corrected signed result both fit, even at -128.
const _: () = assert!(32 * 255 * 128 <= LIMIT);
pub fn pack_tile(dst: &mut [u8], x: impl Fn(usize, usize) -> i8, w: impl Fn(usize, usize) -> i8) {
    assert_eq!(dst.len(), RECORD);
    for r in 0..64 {
        for k in 0..32 {
            dst[r / 4 * 128 + k * 4 + r % 4] = (x(r, k) as u8) ^ 128;
        }
    }
    for c in 0..32 {
        let mut sum = 0i32;
        for k in 0..32 {
            let v = w(c, k);
            dst[2048 + crate::wfmt::w8a8_wt_byte_idx(k, c)] = v as u8;
            sum += i32::from(v);
        }
        let off = 3072 + 4 * c;
        dst[off..off + 4].copy_from_slice(&(-128 * sum).to_le_bytes());
    }
}

pub(crate) fn emulate(input: &[u8], out: &mut [i32]) {
    for (rec, tile) in input
        .as_chunks::<RECORD>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<DOTS>().0)
    {
        for (i, d) in tile.iter_mut().enumerate() {
            let (r, c) = (i / 32, i % 32);
            let off = 3072 + c * 4;
            *d = i32::from_le_bytes(rec[off..off + 4].try_into().unwrap());
            for k in 0..32 {
                let a = rec[r / 4 * 128 + k * 4 + r % 4];
                let w = rec[2048 + crate::wfmt::w8a8_wt_byte_idx(k, c)] as i8;
                *d = d.wrapping_add(i32::from(a) * i32::from(w));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_limit_and_cancellation() {
        let mut x = vec![-128; 512];
        let mut w = x.clone();
        assert!(!admits(&x, &w, 1., 1.));
        x[511] = 127;
        w[511] = 127;
        x.extend([127, 1]);
        w.extend([2, 0]);
        assert_eq!(
            x.iter()
                .zip(&w)
                .map(|(&a, &b)| i32::from(a) * i32::from(b))
                .sum::<i32>(),
            LIMIT as i32
        );
        assert!(admits(&x, &w, 1., 1.));
        w[513] = 1;
        assert!(!admits(&x, &w, 1., 1.));
        w[..256].fill(127);
        x.extend([-128; 3]);
        w.extend([-128; 3]);
        assert!(!admits(&x, &w, 1., 1.));
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(!admits(&[1], &[1], 1., bad));
            assert!(!admits(&[1], &[1], bad, 1.));
        }
    }
    #[test]
    fn biased_tile_matches_signed_reference() {
        let mut input = vec![0; RECORD];
        let mut out = vec![0; DOTS];
        let a = |r, k| (r * 83usize + k * 19usize + 128usize) as i8;
        let w = |c, k| (c * 17usize + k * 53usize + 128usize) as i8;
        pack_tile(&mut input, a, w);
        emulate(&input, &mut out);
        for (i, d) in out.iter().enumerate() {
            let dot: i32 = (0..32)
                .map(|k| i32::from(a(i / 32, k)) * i32::from(w(i % 32, k)))
                .sum();
            assert_eq!(*d, dot);
        }
    }
}
