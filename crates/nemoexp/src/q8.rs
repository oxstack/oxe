//! Internal block-32 format. Keep FP32 scales for BF16 dynamic range.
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
pub fn pack(bytes: &[u8]) -> Result<Vec<Block>> {
    let blocks: Vec<_> = bytes
        .as_chunks::<64>()
        .0
        .par_iter()
        .with_min_len(1024)
        .map(|b| {
            let x = std::array::from_fn(|j| bf16::from_le_bytes([b[2 * j], b[2 * j + 1]]).to_f32());
            Block::quant(&x)
        })
        .collect();
    if blocks.par_iter().any(|b| !b.scale.is_finite()) {
        return Err("nonfinite BF16 projection".into());
    }
    Ok(blocks)
}

fn scalar<const B: usize>(row: &[Block], x: &[[Block; B]]) -> [f32; B] {
    let mut sum = [0.; B];
    for (w, lanes) in row.iter().zip(x) {
        for (a, v) in sum.iter_mut().zip(lanes) {
            let dot: i32 = w
                .values
                .iter()
                .zip(v.values)
                .map(|(&l, r)| i32::from(l) * i32::from(r))
                .sum();
            *a += dot as f32 * (w.scale * v.scale);
        }
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn sdot<const B: usize>(row: &[Block], x: &[[Block; B]]) -> [f32; B] {
    use std::arch::aarch64::*;
    let mut sum = [0.; B];
    for (w, lanes) in row.iter().zip(x) {
        // Both halves are complete 16-byte loads from a fixed 32-byte block.
        let lo = vld1q_s8(w.values.as_ptr());
        let hi = vld1q_s8(w.values[16..].as_ptr());
        for (a, v) in sum.iter_mut().zip(lanes) {
            let d = vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(v.values.as_ptr()));
            let dot = vaddvq_s32(vdotq_s32(d, hi, vld1q_s8(v.values[16..].as_ptr())));
            *a += dot as f32 * (w.scale * v.scale);
        }
    }
    sum
}

fn multiply<const B: usize>(w: &[Block], x: &[crate::Row]) -> Batch {
    let k = x[0].len() / 32;
    let lanes: Vec<[Block; B]> = (0..k)
        .map(|j| std::array::from_fn(|i| Block::quant(&x[i].as_chunks::<32>().0[j])))
        .collect();
    #[cfg(target_arch = "aarch64")]
    let neon = std::arch::is_aarch64_feature_detected!("dotprod");
    let out: Vec<_> = w
        .par_chunks_exact(k)
        .with_min_len(16)
        .map(|row| {
            #[cfg(target_arch = "aarch64")]
            if neon {
                // SAFETY: dotprod checked once per projection.
                return unsafe { sdot(row, &lanes) };
            }
            scalar(row, &lanes)
        })
        .collect();
    (0..B).map(|i| out.iter().map(|a| a[i]).collect()).collect()
}
pub fn apply(w: &[Block], x: &[crate::Row]) -> Batch {
    match x.len() {
        1 => multiply::<1>(w, x),
        2 => multiply::<2>(w, x),
        3 => multiply::<3>(w, x),
        4 => multiply::<4>(w, x),
        5 => multiply::<5>(w, x),
        6 => multiply::<6>(w, x),
        7 => multiply::<7>(w, x),
        8 => multiply::<8>(w, x),
        _ => x.chunks(8).flat_map(|rows| apply(w, rows)).collect(),
    }
}

#[test]
fn accuracy_and_width() {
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
    let full: Batch = x.chunks(1).flat_map(|row| apply(&packed, row)).collect();
    for b in 1..=32 {
        let y = apply(&packed, &x[..b]);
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
