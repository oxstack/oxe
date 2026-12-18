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
fn scale(peak: u16) -> f32 {
    f32::from_bits(u32::from(peak) << 16) / 127.
}
pub(crate) fn use_dotprod() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("dotprod")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

// Store four output rows together. Each SDOT lane consumes four consecutive
// columns from its own row. Leave incomplete final groups in row order.
impl Packed {
    pub fn interleave(mut self, cols: usize) -> Self {
        if !use_dotprod() {
            return self;
        }
        let k = cols / 32;
        // Keep the four scale indices adjacent too, so the hot loop
        // streams one peak vector per code tile.
        self.peaks.par_chunks_exact_mut(4 * k).for_each_init(
            || vec![0; 4 * k],
            |tmp, rows| {
                tmp.copy_from_slice(rows);
                for (j, peaks) in rows.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    *peaks = std::array::from_fn(|i| tmp[i * k + j]);
                }
            },
        );
        self.codes.par_chunks_exact_mut(4 * k).for_each_init(
            || vec![[0; 32]; 4 * k],
            |tmp, rows| {
                tmp.copy_from_slice(rows);
                for (j, tile) in rows.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    for (i, word) in tile
                        .as_flattened_mut()
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .enumerate()
                    {
                        let offset = i / 4 * 4;
                        word.copy_from_slice(&tmp[i % 4 * k + j][offset..offset + 4]);
                    }
                }
            },
        );
        self
    }
}

#[cfg(target_arch = "aarch64")]
static SCALES: [f32; 65536] = {
    let mut table = [0.; 65536];
    let mut i = 0;
    while i < 65536 {
        table[i] = f32::from_bits((i as u32) << 16) / 127.;
        i += 1;
    }
    table
};

pub fn pack(bytes: &[u8], cols: usize) -> Result<Packed> {
    let (blocks, tail) = bytes.as_chunks::<64>();
    if cols == 0 || !cols.is_multiple_of(32) || !tail.is_empty() {
        return Err("partial BF16 block".into());
    }
    // Reserve and advise before Rayon faults in the packed weights.
    let mut codes = Vec::with_capacity(blocks.len());
    let mut peaks = Vec::with_capacity(blocks.len());
    crate::advise_hugepage(codes.spare_capacity_mut());
    crate::advise_hugepage(peaks.spare_capacity_mut());
    blocks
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
        .unzip_into_vecs(&mut codes, &mut peaks);
    if peaks.contains(&u16::MAX) {
        return Err("nonfinite BF16 projection".into());
    }
    Ok(Packed { codes, peaks }.interleave(cols))
}

// Lazy so mixed BF16/Q8 groups never quantize the reference-only path.
pub(crate) struct Shared<'a> {
    pub rows: &'a Batch,
    rotated: std::sync::OnceLock<Vec<Block>>,
    blocks: std::sync::OnceLock<Vec<Block>>,
}
impl<'a> Shared<'a> {
    pub fn new(rows: &'a Batch) -> Self {
        Self {
            rows,
            rotated: Default::default(),
            blocks: Default::default(),
        }
    }
    pub fn rotated(&self) -> &[Block] {
        self.rotated.get_or_init(|| {
            let mut tmp = Vec::new();
            let mut result = Vec::new();
            for row in self.rows {
                tmp.clone_from(row);
                crate::rotation::rotate(&mut tmp);
                result.extend(tmp.as_chunks::<32>().0.iter().map(Block::quant));
            }
            result
        })
    }
    #[cfg(test)]
    pub fn apply(&self, w: &Packed, rows: usize) -> Batch {
        self.project(w, rows, &mut Default::default())
    }
    pub fn project(&self, w: &Packed, rows: usize, buffers: &mut crate::weights::Buffers) -> Batch {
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
                            .multiply(w, rows, buffers)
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
    fn scalar(&self, w: &Packed, row: usize) -> [f32; B] {
        let mut sum = [0.; B];
        let k = self.0[0].len();
        for j in 0..k {
            let idx = row * k + j;

            let base = row / 4 * 4 * k;
            let (codes, peak) = if use_dotprod() && base + 4 * k <= w.codes.len() {
                let tile = w.codes[base + j * 4..][..4].as_flattened();
                (
                    std::array::from_fn(|i| tile[i / 4 * 16 + row % 4 * 4 + i % 4]),
                    w.peaks[base + 4 * j + row % 4],
                )
            } else {
                (w.codes[idx], w.peaks[idx])
            };
            let ws = scale(peak);

            for (a, x) in sum.iter_mut().zip(self.0) {
                let v = &x[j];
                let dot: i32 = codes
                    .iter()
                    .zip(v.values)
                    .map(|(&l, r)| i32::from(l) * i32::from(r))
                    .sum();
                *a += dot as f32 * (ws * v.scale);
            }
        }
        sum
    }
    fn multiply(&self, w: &Packed, rows: usize, buffers: &mut crate::weights::Buffers) -> Batch {
        #[cfg(target_arch = "aarch64")]
        let neon = use_dotprod();
        let mut flat = buffers.output(B, rows);
        let out = flat.as_chunks_mut::<B>().0;
        crate::spin::par_for(out, 4, 4, |i, dst| {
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
        buffers.finish(flat, B)
    }
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "dotprod")]
    unsafe fn sdot(&self, w: &Packed, row: usize, dst: &mut [[f32; B]]) {
        use std::arch::aarch64::*;
        let mut sums = [vdupq_n_f32(0.); B];
        let k = self.0[0].len();
        let tiles = w.codes[row * k..][..4 * k].as_chunks::<4>().0;
        let peaks = w.peaks[row * k..][..4 * k].as_chunks::<4>().0;
        for (j, tile) in tiles.iter().enumerate() {
            let scales = peaks[j].map(|p| SCALES[p as usize]);
            // SAFETY: each tile contains eight vectors, each activation two.
            let ws = vld1q_f32(scales.as_ptr());
            let weights = tile
                .as_flattened()
                .as_chunks::<16>()
                .0
                .first_chunk::<8>()
                .unwrap()
                .map(|a| vld1q_s8(a.as_ptr()));
            for (sum, x) in sums.iter_mut().zip(self.0) {
                let block = &x[j];
                let a = vld1q_s8(block.values.as_ptr());
                let b = vld1q_s8(block.values[16..].as_ptr());
                let mut lo = vdotq_laneq_s32::<0>(vdupq_n_s32(0), weights[0], a);
                let mut hi = vdotq_laneq_s32::<0>(vdupq_n_s32(0), weights[4], b);
                lo = vdotq_laneq_s32::<1>(lo, weights[1], a);
                hi = vdotq_laneq_s32::<1>(hi, weights[5], b);
                lo = vdotq_laneq_s32::<2>(lo, weights[2], a);
                hi = vdotq_laneq_s32::<2>(hi, weights[6], b);
                lo = vdotq_laneq_s32::<3>(lo, weights[3], a);
                hi = vdotq_laneq_s32::<3>(hi, weights[7], b);
                let d = vcvtq_f32_s32(vaddq_s32(lo, hi));
                *sum = vaddq_f32(*sum, vmulq_f32(d, vmulq_n_f32(ws, block.scale)));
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
    for p in 0..=0x7f7fu16 {
        #[cfg(target_arch = "aarch64")]
        assert_eq!(SCALES[p as usize].to_bits(), scale(p).to_bits());
        let v = bf16::from_bits(p).to_f32();
        assert_eq!(scale(p).to_bits(), Block::quant(&[-v; 32]).scale.to_bits());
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
    let matrix = pack(&bytes, 32).unwrap();
    for width in 1..=8 {
        let out = Shared::new(&extreme[..width].to_vec()).apply(&matrix, 5);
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
    let packed = pack(&bytes, 3072).unwrap();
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
    // Prefix cuts through an interleaved tile, forcing scalar extraction.
    let prefix = Shared::new(&x[..4].to_vec()).apply(&packed, 7);
    for (row, reference) in prefix.iter().zip(&full) {
        assert!(row
            .iter()
            .zip(reference)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    assert!(packed.codes.iter().flatten().any(|&v| v == 127));
    assert!(packed.codes.iter().flatten().any(|&v| v == -127));
    let spin = crate::spin::test_pool(1000);
    for b in 1..=32 {
        let y = Shared::new(&x[..b].to_vec()).apply(&packed, 128);
        let other = spin.install(|| Shared::new(&x[..b].to_vec()).apply(&packed, 128));
        assert!(y
            .iter()
            .flatten()
            .map(|v| v.to_bits())
            .eq(other.iter().flatten().map(|v| v.to_bits())));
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
    assert!(pack(&[255; 64], 32).is_err());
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
