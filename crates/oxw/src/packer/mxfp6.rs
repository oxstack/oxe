//! Canonical MXFP6 E2M3 block. The lossy conversion is separate from the
//! byte-reversible OXF-3 transform. No inference path selects this layout.
use crate::{ensure, Result};

fn value(code: u8) -> f32 {
    let mag = code & 31;
    let v = match mag {
        0..=15 => mag as f32 / 8.,
        16..=23 => (mag - 8) as f32 / 4.,
        _ => (mag - 16) as f32 / 2.,
    };
    if code & 32 == 0 {
        v
    } else {
        -v
    }
}

fn nearest(x: f32) -> u8 {
    let a = x.abs();
    let m = if a < 2. {
        (a * 8.).round_ties_even()
    } else if a < 4. {
        (a * 4.).round_ties_even() + 8.
    } else {
        (a * 2.).round_ties_even() + 16.
    };
    (m.min(31.) as u8) | (u8::from(x.is_sign_negative()) << 5)
}

/// E8M0 scale followed by 32 six-bit codes, least significant bits first.
pub fn quantize(x: &[f32; 32]) -> Result<[u8; 25]> {
    ensure(x.iter().all(|v| v.is_finite()))?;
    let peak = x.iter().map(|v| v.abs()).fold(0., f32::max);
    let exp = ((peak.to_bits() >> 23) as i32 - 127 - 2).max(-127);
    let scale = 2f64.powi(exp);
    let mut block = [0; 25];
    block[0] = (exp + 127) as u8;
    for (i, &v) in x.iter().enumerate() {
        let code = nearest((v as f64 / scale) as f32);
        let pos = 1 + i * 6 / 8;
        let shift = i * 6 % 8;
        block[pos] |= code << shift;
        if shift > 2 {
            block[pos + 1] |= code >> (8 - shift);
        }
    }
    dequantize(&block)?;
    Ok(block)
}

pub fn dequantize(block: &[u8; 25]) -> Result<[f32; 32]> {
    ensure(block[0] != 255)?;
    let scale = 2f64.powi(block[0] as i32 - 127) as f32;
    let mut y = [0.; 32];
    for (src, dst) in block[1..]
        .as_chunks::<3>()
        .0
        .iter()
        .zip(y.as_chunks_mut::<4>().0)
    {
        let bits = u32::from_le_bytes([src[0], src[1], src[2], 0]);
        for (j, d) in dst.iter_mut().enumerate() {
            *d = value(((bits >> (j * 6)) & 63) as u8) * scale;
        }
    }
    ensure(y.iter().all(|v| v.is_finite()))?;
    Ok(y)
}

pub fn dot_scalar(block: &[u8; 25], x: &[f32; 32]) -> Result<f32> {
    Ok(dequantize(block)?.iter().zip(x).map(|(w, a)| w * a).sum())
}

#[cfg(target_arch = "aarch64")]
pub fn dot_neon(block: &[u8; 25], x: &[f32; 32]) -> Result<f32> {
    use std::arch::aarch64::*;
    let y = dequantize(block)?;
    // SAFETY: NEON is baseline on the supported AArch64 targets. Each load
    // is bounded by an exact four-element chunk in a 32-element array.
    unsafe {
        let mut sum = vdupq_n_f32(0.);
        for (w, a) in y.as_chunks::<4>().0.iter().zip(x.as_chunks::<4>().0) {
            sum = vaddq_f32(sum, vmulq_f32(vld1q_f32(w.as_ptr()), vld1q_f32(a.as_ptr())));
        }
        Ok(vaddvq_f32(sum))
    }
}
