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
        #[cfg(nemo_block_asm)]
        {
            unsafe extern "C" {
                fn nemo_quant32(src: *const f32, dst: *mut Block) -> u32;
            }
            let mut dst = std::mem::MaybeUninit::uninit();
            // SAFETY: x contains 32 floats. Success initializes all 32
            // values and the trailing scale in the repr(C) block.
            unsafe {
                if nemo_quant32(x.as_ptr(), dst.as_mut_ptr()) != 0 {
                    return dst.assume_init();
                }
            }
        }
        Self::quant_ref(x)
    }

    fn quant_ref(x: &[f32; 32]) -> Self {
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
    pub(crate) fn block(&self, row: usize, k: usize, j: usize) -> ([i8; 32], u16) {
        let idx = row * k + j;

        let base = row / 4 * 4 * k;
        if use_dotprod() && base + 4 * k <= self.codes.len() {
            let tile = self.codes[base + j * 4..][..4].as_flattened();
            (
                std::array::from_fn(|i| tile[i / 4 * 16 + row % 4 * 4 + i % 4]),
                self.peaks[base + 4 * j + row % 4],
            )
        } else {
            (self.codes[idx], self.peaks[idx])
        }
    }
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
    Ok(Packed { codes, peaks }.interleave(cols))
}

// Lazy so mixed BF16/Q8 groups never quantize the reference-only path.
pub(crate) struct Shared<'a> {
    pub rows: &'a [crate::Row],
    rotated: std::sync::OnceLock<Vec<Block>>,
    blocks: std::sync::OnceLock<Vec<Block>>,
}
impl<'a> Shared<'a> {
    pub fn new(rows: &'a [crate::Row]) -> Self {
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
    pub(crate) fn blocks(&self) -> &[Block] {
        self.blocks.get_or_init(|| {
            self.rows
                .iter()
                .flat_map(|row| row.as_chunks::<32>().0.iter().map(Block::quant))
                .collect()
        })
    }
    pub fn project(&self, w: &Packed, rows: usize, buffers: &mut crate::weights::Buffers) -> Batch {
        if self.rows.is_empty() {
            return vec![];
        }
        let k = self.rows[0].len() / 32;
        let blocks = self.blocks();
        #[cfg(target_arch = "aarch64")]
        if self.rows.len() >= 16 && std::arch::is_aarch64_feature_detected!("i8mm") {
            return blocked(blocks, k, w, rows);
        }
        if self.rows.len() > 8 {
            return panels(blocks, k, rows, |x, row, dst| {
                QuantizedBatch(x).tile(w, row, dst)
            });
        }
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
// Assign a panel to one worker, then visit every token group while its
// packed weights are hot. Only the final group may need duplicate lanes.
const PANEL: usize = 128;
pub(crate) fn panels(
    blocks: &[Block],
    k: usize,
    rows: usize,
    tile: impl Fn([&[Block]; 8], usize, &mut [[f32; 8]]) + Sync,
) -> Batch {
    let width = blocks.len() / k;
    let mut flat = vec![0.; rows * width];
    crate::dispatch::chunks(&mut flat, PANEL * width, 1, |p, out| {
        for (t, x) in blocks.chunks(8 * k).enumerate() {
            let n = x.len() / k;
            let lanes = std::array::from_fn(|i| &x[i.min(n - 1) * k..][..k]);
            for (j, chunk) in out.chunks_mut(4 * width).enumerate() {
                let mut dst = [[0.; 8]; 4];
                tile(lanes, p * PANEL + j * 4, &mut dst[..chunk.len() / width]);
                for (row, values) in chunk.chunks_mut(width).zip(dst) {
                    row[8 * t..][..n].copy_from_slice(&values[..n]);
                }
            }
        }
    });
    crate::weights::Buffers::default().finish(flat, width)
}

// PeakQ8 uses ties-to-even codes and BF16 peaks. Transfer the codes and
// reconstructed scales directly, without a second quantization or a second
// resident copy of the matrix. Only one panel per worker is repacked.
#[cfg(any(test, target_arch = "aarch64"))]
fn blocked(blocks: &[Block], k: usize, w: &Packed, rows: usize) -> Batch {
    use int8_gemm::{Order, Packed as Operand};
    let width = blocks.len() / k;
    let mut x = Operand::zeroed(width, k * 32, 32);
    for (t, row) in blocks.chunks_exact(k).enumerate() {
        for (j, b) in row.iter().enumerate() {
            x.set_codes(t, j * 32, &b.values, &[b.scale]);
        }
    }
    let mut flat = vec![0.; rows * width];
    crate::dispatch::chunks(&mut flat, PANEL * width, 1, |p, out| {
        let n = out.len() / width;
        let mut panel = Operand::zeroed(n, k * 32, 32);
        for i in 0..n {
            for j in 0..k {
                let (codes, peak) = w.block(p * PANEL + i, k, j);
                panel.set_codes(i, j * 32, &codes, &[scale(peak)]);
            }
        }
        let stride = panel.groups() * 8;
        let sink = |first: usize, _: usize, data: &[f32]| {
            for (t, row) in data.chunks_exact(stride).take(width - first).enumerate() {
                for (dst, v) in out.chunks_exact_mut(width).zip(row) {
                    dst[first + t] = *v;
                }
            }
        };
        #[cfg(target_arch = "aarch64")]
        int8_gemm::gemm_blocked(
            &x,
            &panel,
            0..x.groups(),
            0..panel.groups(),
            1,
            Order::MulAdd,
            &mut Vec::new(),
            sink,
        );
        // Hosted builds deliberately stub the native entry points.
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut data = vec![0.; x.groups() * 8 * stride];
            int8_gemm::gemm_ref(
                &x,
                &panel,
                0..x.groups(),
                0..panel.groups(),
                &mut data,
                stride,
                Order::MulAdd,
                false,
            );
            let mut sink = sink;
            sink(0, width, &data);
        }
    });
    crate::weights::Buffers::default().finish(flat, width)
}
pub(crate) struct QuantizedBatch<'a, const B: usize>(pub(crate) [&'a [Block]; B]);
impl<const B: usize> QuantizedBatch<'_, B> {
    fn scalar(&self, w: &Packed, row: usize) -> [f32; B] {
        let mut sum = [0.; B];
        let k = self.0[0].len();
        for j in 0..k {
            let (codes, peak) = w.block(row, k, j);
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
        let mut flat = buffers.output(B, rows);
        let out = flat.as_chunks_mut::<B>().0;
        let grain = (192 / self.0[0].len().max(1)).max(4);
        crate::dispatch::chunks(out, 4, grain, |i, dst| self.tile(w, 4 * i, dst));
        buffers.finish(flat, B)
    }
    pub(crate) fn tile(&self, w: &Packed, offset: usize, dst: &mut [[f32; B]]) {
        #[cfg(target_arch = "aarch64")]
        let neon = use_dotprod();

        #[cfg(target_arch = "aarch64")]
        if neon && dst.len() == 4 {
            // SAFETY: dotprod detected and four complete rows available.
            unsafe { self.sdot::<true>(w, offset, dst) };
            return;
        }
        for (j, row) in dst.iter_mut().enumerate() {
            *row = self.scalar(w, offset + j)
        }
    }
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "dotprod")]
    unsafe fn sdot<const ASM: bool>(&self, w: &Packed, row: usize, dst: &mut [[f32; B]]) {
        use std::arch::aarch64::*;
        let k = self.0[0].len();
        let tiles = w.codes[row * k..][..4 * k].as_chunks::<4>().0;
        let peaks = w.peaks[row * k..][..4 * k].as_chunks::<4>().0;
        // M1 and M2 approach parity with the original kernel once weights stream from DRAM.
        // Limit them to the measured 3072 x 3072 code footprint.
        #[cfg(nemo_asm)]
        if ASM && k > 0 && matches!(B, 1 | 2 | 4..=8) && (B > 2 || w.codes.len() <= 3072 * 96) {
            macro_rules! declare_tiles {
                ($($name:ident),*) => {
                    unsafe extern "C" {
                        $(fn $name(w:*const [i8;32], peaks:*const u16, x:*const *const Block, k:usize, dst:*mut f32);)*
                    }
                };
            }
            declare_tiles!(
                nemo_q8_1, nemo_q8_2, nemo_q8_4, nemo_q8_5, nemo_q8_6, nemo_q8_7, nemo_q8_8
            );
            let kernel = match B {
                1 => nemo_q8_1,
                2 => nemo_q8_2,
                4 => nemo_q8_4,
                5 => nemo_q8_5,
                6 => nemo_q8_6,
                7 => nemo_q8_7,
                8 => nemo_q8_8,
                _ => unreachable!(),
            };
            let inputs = self.0.map(|x| x[..k].as_ptr());
            // SAFETY: caller detected dotprod. The slices above cover 4*k
            // codes and peaks, each repr(C) input spans k blocks, and the
            // checked output contains four rows of the selected width.
            kernel(
                tiles.as_ptr().cast(),
                peaks.as_ptr().cast(),
                inputs.as_ptr(),
                k,
                dst[..4].as_mut_ptr().cast(),
            );
            return;
        }
        let mut sums = [vdupq_n_f32(0.); B];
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
        let out = Shared::new(&extreme[..width]).apply(&matrix, 5);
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
    let prefix = Shared::new(&x[..4]).apply(&packed, 7);
    for (row, reference) in prefix.iter().zip(&full) {
        assert!(row
            .iter()
            .zip(reference)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    assert!(packed.codes.iter().flatten().any(|&v| v == 127));
    assert!(packed.codes.iter().flatten().any(|&v| v == -127));
    for b in 1..=32 {
        let y = Shared::new(&x[..b]).apply(&packed, 128);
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

#[test]
fn blocked_panel_and_token_tails_match_scalar_bits() {
    let (rows, k, width) = (PANEL + 5, 7, 19);
    let data: Vec<_> = (0..rows * k * 32)
        .flat_map(|i| bf16::from_f32(((i * 53 % 379) as f32 - 187.) / 319.).to_le_bytes())
        .collect();
    let w = pack(&data, k * 32).unwrap();
    let x: Batch = (0..width)
        .map(|t| {
            (0..k * 32)
                .map(|i| ((i * 11 + t * 13) % 239) as f32 / 79. - 1.)
                .collect()
        })
        .collect();
    let blocks: Vec<_> = x
        .iter()
        .flat_map(|r| r.as_chunks::<32>().0.iter().map(Block::quant))
        .collect();
    let mut outputs = vec![Shared::new(&x).apply(&w, rows)];
    #[cfg(target_arch = "aarch64")]
    let native = std::arch::is_aarch64_feature_detected!("i8mm");
    #[cfg(not(target_arch = "aarch64"))]
    let native = true;
    if native {
        outputs.push(blocked(&blocks, k, &w, rows));
    }
    for (t, lane) in blocks.chunks_exact(k).enumerate() {
        for i in 0..rows {
            let expected = QuantizedBatch([lane]).scalar(&w, i)[0].to_bits();
            for y in &outputs {
                assert_eq!(y[t][i].to_bits(), expected);
            }
        }
    }
}

#[cfg(nemo_asm)]
#[test]
fn exact_asm_tiles() {
    if !use_dotprod() {
        return;
    }
    fn check<const B: usize>(k: usize) {
        let codes = |i: usize| std::array::from_fn(|j| (i * 41 + j * 17) as i8);
        let blocks: Vec<_> = (0..k * B)
            .map(|i| Block {
                values: codes(i),
                scale: [-0., 0., f32::from_bits(1), 0.0123, 0.43][i % 5],
            })
            .collect();
        let x = QuantizedBatch::<B>(std::array::from_fn(|i| &blocks[i * k..][..k]));
        let packed = Packed {
            codes: (0..4 * k).map(codes).collect(),
            peaks: (0..4 * k)
                .map(|i| [0, 1, 0x8000, 0x3f11, 0x42ab][i % 5])
                .collect(),
        };
        let mut a = [[0.; B]; 4];
        let mut b = a;
        // SAFETY: runtime dotprod check, four rows and k complete blocks.
        unsafe {
            x.sdot::<false>(&packed, 0, &mut a);
            x.sdot::<true>(&packed, 0, &mut b);
        }
        assert_eq!(
            a.map(|r| r.map(f32::to_bits)),
            b.map(|r| r.map(f32::to_bits))
        );
        if matches!(B, 1 | 4 | 8) {
            let mut data = vec![0; 88 * k];
            for (i, tile) in data.as_chunks_mut::<88>().0.iter_mut().enumerate() {
                tile[..8].copy_from_slice(&[0, 0, 1, 0, 0, 128, 42, 57]);
                for (j, v) in tile[8..].iter_mut().enumerate() {
                    *v = (i * 19 + j * 31) as u8;
                }
            }
            let inputs = crate::q4::Inputs(x.0);
            // SAFETY: same activation extents, four Q5 rows with k tiles.
            unsafe {
                crate::q5::sdot::<B, false>(&inputs, &data, 0, &mut a);
                crate::q5::sdot::<B, true>(&inputs, &data, 0, &mut b);
            }
            assert_eq!(
                a.map(|r| r.map(f32::to_bits)),
                b.map(|r| r.map(f32::to_bits))
            );
        }
    }
    for k in [0, 1, 3, 32, 96, 97, 384] {
        check::<1>(k);
        check::<2>(k);
        check::<4>(k);
        check::<5>(k);
        check::<6>(k);
        check::<7>(k);
        check::<8>(k);
    }
    // Verify nemo_q8_1 f64 *(1/127.0) matches exact f32 /127.0f across all finite BF16 peaks.
    let one = Block {
        values: [1; 32],
        scale: 1.0,
    };
    let x = QuantizedBatch::<1>([std::slice::from_ref(&one)]);
    for base in (0..=0x7f7fu16).step_by(4) {
        let peaks: [u16; 4] = std::array::from_fn(|i| (base + i as u16).min(0x7f7f));
        let packed = Packed {
            codes: vec![[1; 32]; 4],
            peaks: peaks.to_vec(),
        };
        let mut a = [[0.; 1]; 4];
        let mut b = a;
        // SAFETY: runtime dotprod check, four rows and one complete block.
        unsafe {
            x.sdot::<false>(&packed, 0, &mut a);
            x.sdot::<true>(&packed, 0, &mut b);
        }
        assert_eq!(
            a.map(|r| r.map(f32::to_bits)),
            b.map(|r| r.map(f32::to_bits)),
            "peak base {base:#x}"
        );
    }
}

#[test]
fn quant32_bits() {
    let mut seed = 937u32;
    for i in 0..4096 {
        let mut x = std::array::from_fn(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            if i % 2 == 0 {
                f32::from_bits(seed)
            } else {
                (seed as i32 as f32) * 1e-7
            }
        });
        match i {
            0..=255 => x.fill(f32::from_bits(i << 23)),
            256 => x = std::array::from_fn(|j| if j == 31 { 127. } else { j as f32 - 15.5 }),
            257 => x.fill(-0.),
            258 => x.fill(f32::from_bits(1)),
            _ => {}
        }
        let want = Block::quant_ref(&x);
        let got = Block::quant(&x);
        assert_eq!(got.values, want.values);
        assert_eq!(got.scale.to_bits(), want.scale.to_bits());
    }
}
