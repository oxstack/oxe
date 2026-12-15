//! Row-major MLX affine matrices. Keep the same four FP32 reduction lanes
//! across prefill, decode and reference. Factoring out scale changes rounding.
use crate::{Dtype, Result, Tensor};
#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    w: Tensor<'a>,
    params: Option<(Tensor<'a>, Tensor<'a>)>,
    rows: usize,
    cols: usize,
    bits: usize,
    group: usize,
}
impl<'a> Matrix<'a> {
    pub fn new(
        w: Tensor<'a>,
        params: Option<(Tensor<'a>, Tensor<'a>)>,
        rows: usize,
        cols: usize,
        bits: usize,
        group: usize,
    ) -> Result<Self> {
        let valid = |t: Tensor, r: usize, c: usize| {
            t.shape == [r, c]
                && r.checked_mul(c).and_then(|n| n.checked_mul(t.dtype.size()))
                    == Some(t.data.len())
        };
        if rows == 0 || cols == 0 {
            return Err("empty matrix".into());
        }
        if let Some((s, b)) = params {
            if !matches!(bits, 4 | 8)
                || !matches!(group, 32 | 64 | 128)
                || !cols.is_multiple_of(group)
                || w.dtype != Dtype::U32
                || !valid(w, rows, cols / (32 / bits))
                || ![s, b].iter().all(|&p| {
                    matches!(p.dtype, Dtype::F16 | Dtype::BF16) && valid(p, rows, cols / group)
                })
            {
                return Err("invalid affine matrix".into());
            }
        } else if !w.dtype.float() || !valid(w, rows, cols) {
            return Err("invalid dense matrix".into());
        }
        Ok(Self {
            w,
            params,
            rows,
            cols,
            bits,
            group,
        })
    }
    fn value(&self, r: usize, c: usize) -> f32 {
        let i = r * self.cols + c;
        if let Some((s, b)) = self.params {
            let n = 8 / self.bits;
            let q = (self.w.data[i / n] >> ((i % n) * self.bits)) & (255 >> (8 - self.bits));
            let j = i / self.group;
            q as f32 * s.value(j) + b.value(j)
        } else {
            self.w.value(i)
        }
    }
    pub fn row(&self, r: usize) -> Vec<f32> {
        (0..self.cols).map(|c| self.value(r, c)).collect()
    }
    pub fn mul(&self, x: &[f32]) -> Vec<f32> {
        self.dispatch::<false>(x)
    }
    /// Factor scale and bias outside the dot product on NEON. For benchmarking
    /// only: the group reduction changes rounding, so strict execution uses mul.
    pub fn mul_grouped(&self, x: &[f32]) -> Vec<f32> {
        self.dispatch::<true>(x)
    }
    fn dispatch<const GROUPED: bool>(&self, x: &[f32]) -> Vec<f32> {
        #[cfg(target_arch = "aarch64")]
        if self.params.is_some() {
            assert!(x.len().is_multiple_of(self.cols));
            // SAFETY: AArch64 targets supported by oxe require NEON. Matrix::new
            // validates packed and parameter lengths, group divisibility and shapes.
            return unsafe {
                match (self.bits, x.len() / self.cols) {
                    (4, 1) => self.neon::<GROUPED, 4, 1>(x),
                    (8, 1) => self.neon::<GROUPED, 8, 1>(x),
                    (4, m) if m.is_multiple_of(8) => self.neon::<GROUPED, 4, 8>(x),
                    (8, m) if m.is_multiple_of(8) => self.neon::<GROUPED, 8, 8>(x),
                    (4, 4) => self.neon::<GROUPED, 4, 4>(x),
                    (8, 4) => self.neon::<GROUPED, 8, 4>(x),
                    (4, _) => self.neon::<GROUPED, 4, 0>(x),
                    _ => self.neon::<GROUPED, 8, 0>(x),
                }
            };
        }
        mlx_affine_matmul_ref(self, x)
    }
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn neon<const GROUPED: bool, const BITS: usize, const ROWS: usize>(
        &self,
        x: &[f32],
    ) -> Vec<f32> {
        use std::arch::aarch64::*;
        let (s, b) = self.params.unwrap();
        let m = x.len() / self.cols;
        let mut y = vec![0.; m.checked_mul(self.rows).expect("matrix output size")];
        let sums: Vec<f32> = if GROUPED {
            x.chunks_exact(self.group)
                .map(|chunk| {
                    let mut a = vdupq_n_f32(0.);
                    for v in chunk.as_chunks::<4>().0 {
                        // SAFETY: each chunk holds four contiguous FP32 activations.
                        a = vaddq_f32(a, vld1q_f32(v.as_ptr()));
                    }
                    vaddvq_f32(a)
                })
                .collect()
        } else {
            Vec::new()
        };
        let shifts = if BITS == 4 {
            [0, -4, -8, -12]
        } else {
            [0, -8, -16, -24]
        };
        let shifts = vld1q_s32(shifts.as_ptr());
        let mask = vdupq_n_u32(if BITS == 4 { 15 } else { 255 });
        for base in (0..m).step_by(if ROWS == 0 { 8 } else { ROWS }) {
            let count = if ROWS == 0 { (m - base).min(8) } else { ROWS };
            for r in 0..self.rows {
                let mut acc = [vdupq_n_f32(0.); 8];
                for c in (0..self.cols).step_by(self.group) {
                    let i = (r * self.cols + c) / self.group;
                    let mut dot = [vdupq_n_f32(0.); 8];
                    let scale = vdupq_n_f32(s.value(i));
                    let bias = vdupq_n_f32(b.value(i));
                    for j in (c..c + self.group).step_by(4) {
                        let p = (r * self.cols + j) / (8 / BITS);
                        let bytes = &self.w.data[p..];
                        let packed = if BITS == 4 {
                            u16::from_le_bytes(bytes[..2].try_into().unwrap()) as u32
                        } else {
                            u32::from_le_bytes(bytes[..4].try_into().unwrap())
                        };
                        let q =
                            vcvtq_f32_u32(vandq_u32(mask, vshlq_u32(vdupq_n_u32(packed), shifts)));
                        let w = if GROUPED {
                            q
                        } else {
                            vaddq_f32(vmulq_f32(q, scale), bias)
                        };
                        let lanes = if GROUPED { &mut dot } else { &mut acc };
                        for (k, a) in lanes[..count].iter_mut().enumerate() {
                            // SAFETY: j+4 <= cols and base+k < m.
                            let v = vld1q_f32(x.as_ptr().add((base + k) * self.cols + j));
                            *a = vaddq_f32(*a, vmulq_f32(w, v));
                        }
                    }
                    if GROUPED {
                        for (k, a) in dot[..count].iter().enumerate() {
                            let sum = sums[((base + k) * self.cols + c) / self.group];
                            y[(base + k) * self.rows + r] +=
                                vaddvq_f32(*a).mul_add(s.value(i), sum * b.value(i));
                        }
                    }
                }
                if GROUPED {
                    continue;
                }
                for (k, a) in acc[..count].iter().enumerate() {
                    y[(base + k) * self.rows + r] = vaddvq_f32(*a);
                }
            }
        }
        y
    }
}
pub fn mlx_affine_matvec_ref(w: &Matrix, x: &[f32]) -> Vec<f32> {
    assert_eq!(x.len(), w.cols);
    (0..w.rows)
        .map(|r| {
            let mut a = [0.; 4];
            for (j, &v) in x.iter().enumerate() {
                a[j % 4] += v * w.value(r, j);
            }
            (a[0] + a[1]) + (a[2] + a[3])
        })
        .collect()
}
pub fn mlx_affine_matmul_ref(w: &Matrix, x: &[f32]) -> Vec<f32> {
    assert!(x.len().is_multiple_of(w.cols));
    x.chunks_exact(w.cols)
        .flat_map(|v| mlx_affine_matvec_ref(w, v))
        .collect()
}
