//! Internal block-32 format. BF16 weight peaks reconstruct exact FP32 scales.
use crate::{Batch, Result};
use half::bf16;
use rayon::prelude::*;

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct Block {
    pub values: [i8; 32],
    pub scale: f32,
}

impl Block {
    pub fn quant(x: &[f32; 32]) -> Self {
        let peak = x.iter().fold(0f32, |a, b| a.max(b.abs()));
        let scale = peak / 127.;
        let inv = if scale == 0. { 0. } else { scale.recip() };
        let values = if inv.is_finite() {
            x.map(|v| (v * inv).round_ties_even() as i8)
        } else {
            x.map(|v| ((v / peak) * 127.).round_ties_even() as i8)
        };
        Self {
            values,
            scale: if x.iter().all(|v| v.is_finite()) {
                scale
            } else {
                f32::NAN
            },
        }
    }
}
#[derive(Default)]
pub(crate) struct Packed {
    pub codes: Vec<[i8; 32]>,
    pub peaks: Vec<u16>,
}
pub fn pack(bytes: &[u8]) -> Result<Packed> {
    let (blocks, tail) = bytes.as_chunks::<64>();
    if !tail.is_empty() {
        return Err("partial BF16 block".into());
    }
    let (codes, peaks): (Vec<_>, Vec<_>) = blocks
        .par_iter()
        .with_min_len(1024)
        .map(|b| {
            let x = std::array::from_fn(|j| bf16::from_le_bytes([b[2 * j], b[2 * j + 1]]).to_f32());
            let block = Block::quant(&x);
            let peak = if block.scale.is_finite() {
                x.iter()
                    .map(|v| (v.abs().to_bits() >> 16) as u16)
                    .max()
                    .unwrap()
            } else {
                u16::MAX
            };
            (block.values, peak)
        })
        .unzip();
    if peaks.contains(&u16::MAX) {
        return Err("nonfinite BF16 projection".into());
    }
    Ok(Packed { codes, peaks })
}

pub fn pack_row(x: &mut [f32], out: &mut [Block]) -> Result<()> {
    for (b, v) in out.iter_mut().zip(x.as_chunks::<32>().0) {
        *b = Block::quant(v);
        if !b.scale.is_finite() {
            return Err("nonfinite projection".into());
        }
    }
    Ok(())
}

// Mixed projections can originate from FP32, FP16 or scaled FP8. Keep
// their FP32 scales while specializing the same dot kernels for BF16 peaks.
pub(crate) trait Weights: Sync {
    const DIVISOR: f32;
    fn numerator(&self, i: usize) -> f32;
    fn codes(&self, i: usize) -> &[i8; 32];
    fn scale(&self, i: usize) -> f32 {
        self.numerator(i) / Self::DIVISOR
    }
}
impl Weights for Packed {
    const DIVISOR: f32 = 127.;
    fn numerator(&self, i: usize) -> f32 {
        f32::from_bits(u32::from(self.peaks[i]) << 16)
    }
    fn codes(&self, i: usize) -> &[i8; 32] {
        &self.codes[i]
    }
}
impl Weights for [Block] {
    const DIVISOR: f32 = 1.;
    fn numerator(&self, i: usize) -> f32 {
        self[i].scale
    }
    fn codes(&self, i: usize) -> &[i8; 32] {
        &self[i].values
    }
}

// Lazy so mixed BF16/Q8 groups never quantize the reference-only path.
pub(crate) struct Shared<'a> {
    pub rows: &'a Batch,
    blocks: std::sync::OnceLock<Vec<Block>>,
}
impl<'a> Shared<'a> {
    pub fn new(rows: &'a Batch) -> Self {
        Self {
            rows,
            blocks: Default::default(),
        }
    }
    pub fn apply<W: Weights + ?Sized>(&self, w: &W, rows: usize) -> Batch {
        if self.rows.is_empty() {
            return vec![];
        }
        let k = self.rows[0].len() / 32;
        let blocks = self.blocks.get_or_init(|| {
            self.rows
                .iter()
                .flat_map(|row| row.as_chunks::<32>().0.iter().map(Block::quant))
                .collect()
        });
        blocks
            .chunks(k * 8)
            .flat_map(|x| {
                macro_rules! run {
                    ($b:literal) => {
                        QuantizedBatch::<$b>(std::array::from_fn(|i| &x[i * k..][..k]))
                            .multiply(w, rows)
                    };
                }
                match x.len() / k {
                    1 => run!(1),
                    2 => run!(2),
                    3 => run!(3),
                    4 => run!(4),
                    5 => run!(5),
                    6 => run!(6),
                    7 => run!(7),
                    8 => run!(8),
                    _ => unreachable!(),
                }
            })
            .collect()
    }
}
struct QuantizedBatch<'a, const B: usize>([&'a [Block]; B]);
impl<const B: usize> QuantizedBatch<'_, B> {
    fn scalar<W: Weights + ?Sized>(&self, w: &W, row: usize) -> [f32; B] {
        let mut sum = [0.; B];
        let k = self.0[0].len();
        for j in 0..k {
            let idx = row * k + j;
            let ws = w.scale(idx);
            for (a, x) in sum.iter_mut().zip(self.0) {
                let v = &x[j];
                let dot: i32 = w
                    .codes(idx)
                    .iter()
                    .zip(v.values)
                    .map(|(&l, r)| i32::from(l) * i32::from(r))
                    .sum();
                *a += dot as f32 * (ws * v.scale);
            }
        }
        sum
    }
    fn multiply<W: Weights + ?Sized>(&self, w: &W, rows: usize) -> Batch {
        #[cfg(target_arch = "aarch64")]
        let neon = std::arch::is_aarch64_feature_detected!("dotprod");
        let mut out = vec![[0.; B]; rows];
        out.par_chunks_mut(4)
            .with_min_len(4)
            .enumerate()
            .for_each(|(i, dst)| {
                #[cfg(target_arch = "aarch64")]
                if neon && dst.len() == 4 {
                    // SAFETY: dotprod detected and four complete rows available.
                    unsafe { self.sdot(w, 4 * i, dst) };
                    return;
                }
                for (j, row) in dst.iter_mut().enumerate() {
                    *row = self.scalar(w, 4 * i + j)
                }
            });
        (0..B).map(|i| out.iter().map(|a| a[i]).collect()).collect()
    }
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "dotprod")]
    unsafe fn sdot<W: Weights + ?Sized>(&self, w: &W, row: usize, dst: &mut [[f32; B]]) {
        use std::arch::aarch64::*;
        let mut sums = [vdupq_n_f32(0.); B];
        let k = self.0[0].len();
        for j in 0..k {
            let idx: [_; 4] = std::array::from_fn(|i| (row + i) * k + j);
            let peaks = idx.map(|i| w.numerator(i));
            // SAFETY: peaks has four lanes and each code/activation has two full halves.
            let ws = vdivq_f32(vld1q_f32(peaks.as_ptr()), vdupq_n_f32(W::DIVISOR));
            let weights = idx.map(|i| {
                let a = w.codes(i);
                (vld1q_s8(a.as_ptr()), vld1q_s8(a[16..].as_ptr()))
            });
            for (sum, x) in sums.iter_mut().zip(self.0) {
                let v = &x[j];
                let a = vld1q_s8(v.values.as_ptr());
                let b = vld1q_s8(v.values[16..].as_ptr());
                let [p, q, r, s] =
                    weights.map(|(lo, hi)| vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, a), hi, b));
                let d = vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(p, q), vpaddq_s32(r, s)));
                *sum = vaddq_f32(*sum, vmulq_f32(d, vmulq_n_f32(ws, v.scale)));
            }
        }
        for (i, sum) in sums.into_iter().enumerate() {
            let mut lanes = [0.; 4];
            vst1q_f32(lanes.as_mut_ptr(), sum);
            for (row, v) in dst.iter_mut().zip(lanes) {
                row[i] = v
            }
        }
    }
}

#[test]
fn bf16_peak_reconstructs_exact_q8_scale() {
    let weights = Packed {
        codes: vec![],
        peaks: (0..=0x7f7f).collect(),
    };
    for p in 0..=0x7f7fu16 {
        let v = bf16::from_bits(p).to_f32();
        assert_eq!(
            weights.scale(usize::from(p)).to_bits(),
            Block::quant(&[-v; 32]).scale.to_bits()
        );
    }
}

#[test]
fn accuracy_and_width() {
    // Full magnitude lanes hit the largest positive and negative dots.
    // The fifth output row exercises the scalar tail of a draft prefix.
    let extreme: Batch = (0..8)
        .map(|i| vec![if i % 2 == 0 { 127. } else { -127. }; 32])
        .collect();
    let bytes: Vec<_> = extreme[..5]
        .iter()
        .flatten()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect();
    let matrix = pack(&bytes).unwrap();
    let mut mixed = [Block::quant(&[0.; 32]); 5];
    pack_row(&mut extreme[..5].concat(), &mut mixed).unwrap();
    for width in 1..=8 {
        let lanes = extreme[..width].to_vec();
        let input = Shared::new(&lanes);
        let out = input.apply(&matrix, 5);
        assert_eq!(out, input.apply(mixed.as_slice(), 5));
        for (i, row) in out.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                let expected = extreme[i]
                    .iter()
                    .zip(&extreme[j])
                    .map(|(a, b)| a * b)
                    .sum::<f32>();
                assert_eq!(v.to_bits(), expected.to_bits());
            }
        }
    }
    let mut seed = 12u32;
    let mut value = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed as i32 as f32) / 2147483648.
    };
    let w: Vec<_> = (0..128 * 3072)
        .map(|_| bf16::from_f32(value() / 64.))
        .collect();
    let bytes: Vec<_> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
    let packed = pack(&bytes).unwrap();
    let x: Batch = (0..32)
        .map(|_| (0..3072).map(|_| value()).collect())
        .collect();
    let full: Batch = x
        .iter()
        .map(|row| {
            let blocks: Vec<_> = row.as_chunks::<32>().0.iter().map(Block::quant).collect();
            let batch = QuantizedBatch([blocks.as_slice()]);
            (0..128).map(|i| batch.scalar(&packed, i)[0]).collect()
        })
        .collect();
    assert!(packed.codes.iter().flatten().any(|&v| v == 127));
    assert!(packed.codes.iter().flatten().any(|&v| v == -127));
    for b in 1..=32 {
        let y = Shared::new(&x[..b].to_vec()).apply(&packed, 128);
        assert_eq!(y.len(), b);
        assert!(y
            .iter()
            .flatten()
            .zip(full.iter().flatten())
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    let (mut aa, mut ab, mut bb, mut max) = (0f64, 0f64, 0f64, 0f64);
    for (input, output) in x.iter().zip(full) {
        for (row, y) in w.as_chunks::<3072>().0.iter().zip(output) {
            let a: f64 = row
                .iter()
                .zip(input)
                .map(|(w, x)| w.to_f32() as f64 * *x as f64)
                .sum();
            let b = y as f64;
            aa += a * a;
            ab += a * b;
            bb += b * b;
            max = max.max((a - b).abs());
        }
    }
    let cos = ab / (aa * bb).sqrt();
    println!("BF16 128x3072 B=32 max_abs={max:.8} cosine={cos:.9}");
    assert!(cos > 0.9999 && max < 0.015);
    assert_eq!(Block::quant(&[0.; 32]).values, [0; 32]);
    assert!(pack(&[255; 64]).is_err());
    assert!(pack_row(&mut [f32::NAN; 32], &mut mixed[..1]).is_err());
}

#[test]
fn subnormal_peak() {
    let mut x = [0.; 32];
    x[..3].copy_from_slice(&[1e-38, -5e-39, 1e-40]);
    let b = Block::quant(&x);
    assert!(b.scale > 0.);
    assert_eq!(b.values[0], 127);
    assert!((-64..=-63).contains(&b.values[1]));
    assert_eq!(b.values[2], 1);
    assert_eq!(Block::quant(&[f32::from_bits(1); 32]).values, [0; 32]);
}
