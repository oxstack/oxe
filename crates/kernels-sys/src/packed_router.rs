//! Lossless router projection for F32 tensors exported from BF16 checkpoints.
//! The upper word holds sign, exponent and seven fraction bits. The low-word
//! dictionary has one implicit entry (zero). Exceptional rows escape to F32.

#[cfg(target_arch = "aarch64")]
use crate::ops::dot_f32 as reference;

// Other architectures have no ggml backend here. Mirror the NEON lanes
// and pairwise reduction explicitly so the portable codec remains usable.
#[cfg(not(target_arch = "aarch64"))]
fn reference(w: &[f32], x: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    for (i, (&a, &b)) in w.iter().zip(x).enumerate() {
        acc[i % 16] = a.mul_add(b, acc[i % 16]);
    }
    let sum = |i: usize| (acc[i] + acc[i + 8]) + (acc[i + 4] + acc[i + 12]);
    (sum(0) + sum(1)) + (sum(2) + sum(3))
}

pub struct PackedF32Router {
    high: std::sync::Arc<Vec<u16>>,
    escapes: Vec<(usize, Box<[f32]>)>,
    k: usize,
}

impl PackedF32Router {
    /// Keep raw dispatch when the format would exceed 65% of the source.
    pub fn pack(w: &[f32], k: usize) -> Option<Self> {
        if k == 0
            || k > i32::MAX as usize
            || !k.is_multiple_of(16)
            || w.is_empty()
            || !w.len().is_multiple_of(k)
        {
            return None;
        }
        let limit = (std::mem::size_of_val(w) as u128 * 65 / 100) as usize;
        let mut bytes = w.len() * 2;
        let mut escapes = Vec::new();
        for (i, row) in w.chunks_exact(k).enumerate() {
            if row.iter().any(|v| v.to_bits() as u16 != 0) {
                bytes = bytes.checked_add(k * 4 + std::mem::size_of::<(usize, Box<[f32]>)>())?;
                if bytes > limit {
                    return None;
                }
                escapes.push((i, Box::from(row)));
            }
        }
        let packed = Self {
            high: std::sync::Arc::new(w.iter().map(|v| (v.to_bits() >> 16) as u16).collect()),
            escapes,
            k,
        };
        let x: Vec<_> = (0..k).map(|i| ((i % 31) as f32 - 15.) / 17.).collect();
        let mut y = vec![0.; w.len() / k];
        packed.project(0, &x, &mut y);
        for (i, row) in w.chunks_exact(k).enumerate() {
            let decoded = packed.decode(i);
            if !decoded
                .iter()
                .zip(row)
                .all(|(a, b)| a.to_bits() == b.to_bits())
                || y[i].to_bits() != reference(row, &x).to_bits()
            {
                return None;
            }
        }
        Some(packed)
    }

    /// Share with ordered prefill only if high words alone reconstruct every row.
    pub fn exact_high_words(&self) -> Option<std::sync::Arc<Vec<u16>>> {
        self.escapes.is_empty().then(|| self.high.clone())
    }

    pub fn bytes(&self) -> usize {
        self.high.len() * 2
            + self.escapes.len() * (4 * self.k + std::mem::size_of::<(usize, Box<[f32]>)>())
    }

    fn decode(&self, row: usize) -> Vec<f32> {
        if let Ok(i) = self.escapes.binary_search_by_key(&row, |e| e.0) {
            return self.escapes[i].1.to_vec();
        }
        self.high[row * self.k..][..self.k]
            .iter()
            .map(|&h| f32::from_bits((h as u32) << 16))
            .collect()
    }

    pub fn project(&self, start: usize, x: &[f32], out: &mut [f32]) {
        assert_eq!(x.len(), self.k);
        assert!(start <= self.high.len() / self.k && out.len() <= self.high.len() / self.k - start);
        #[cfg(target_arch = "aarch64")]
        {
            let w = &self.high[start * self.k..][..out.len() * self.k];
            for (rows, dst) in w.chunks(4 * self.k).zip(out.chunks_mut(4)) {
                if dst.len() == 4 {
                    neon::<4>(rows, x, dst);
                } else {
                    for (row, y) in rows.chunks_exact(self.k).zip(dst) {
                        neon::<1>(row, x, std::slice::from_mut(y));
                    }
                }
            }
            for (row, raw) in &self.escapes {
                if let Some(y) = out.get_mut(row.wrapping_sub(start)) {
                    *y = reference(raw, x);
                }
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        for (i, y) in out.iter_mut().enumerate() {
            *y = reference(&self.decode(start + i), x);
        }
    }
}

#[cfg(target_arch = "aarch64")]
fn neon<const N: usize>(w: &[u16], x: &[f32], out: &mut [f32]) {
    use std::arch::aarch64::*;
    debug_assert_eq!(w.len(), N * x.len());
    debug_assert_eq!(out.len(), N);
    // SAFETY: project validates complete rows, k is a multiple of 16.
    // USHLL #16 widens the stored bits without FP conversion or rounding.
    unsafe {
        let mut acc = [[vdupq_n_f32(0.); 4]; N];
        for i in (0..x.len()).step_by(16) {
            for j in 0..4 {
                let v = vld1q_f32(x.as_ptr().add(i + 4 * j));
                for (r, a) in acc.iter_mut().enumerate() {
                    let h = vld1_u16(w.as_ptr().add(r * x.len() + i + 4 * j));
                    let f = vreinterpretq_f32_u32(vshll_n_u16::<16>(h));
                    a[j] = vfmaq_f32(a[j], f, v);
                }
            }
        }
        for (a, y) in acc.iter().zip(out) {
            *y = vaddvq_f32(vaddq_f32(vaddq_f32(a[0], a[2]), vaddq_f32(a[1], a[3])));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lossless_projection() {
        let mut w: Vec<_> = (0..32 * 256)
            .map(|i| f32::from_bits(((i as f32 - 4000.) / 137.).to_bits() & 0xffff0000))
            .collect();
        w[0] = -0.;
        let exact = PackedF32Router::pack(&w, 256).unwrap();
        let high = exact.exact_high_words().unwrap();
        assert!(std::sync::Arc::ptr_eq(&high, &exact.high));
        assert_eq!(high[0], 0x8000);
        w[258] = f32::from_bits(1);
        let packed = PackedF32Router::pack(&w, 256).unwrap();
        assert!(packed.exact_high_words().is_none());
        for (i, row) in w.as_chunks::<256>().0.iter().enumerate() {
            assert!(packed
                .decode(i)
                .iter()
                .zip(row)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
        for seed in 1..=8 {
            let x: Vec<_> = (0..256)
                .map(|i| ((seed * i % 97) as f32 - 48.) / 23.)
                .collect();
            let mut out = [0.; 23];
            packed.project(1, &x, &mut out);
            for (y, row) in out.iter().zip(w[256..].as_chunks::<256>().0) {
                assert_eq!(y.to_bits(), reference(row, &x).to_bits());
            }
        }
        assert!(PackedF32Router::pack(&[0.1; 256], 256).is_none());
    }
}
