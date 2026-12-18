//! E4M3FN bytes and one UE8M0 scale per 32 input columns per row.
fn scale(e: u8) -> f32 {
    match e {
        0 => f32::from_bits(1 << 22),
        255 => f32::NAN,
        _ => f32::from_bits(u32::from(e) << 23),
    }
}
pub fn dequant(byte: u8, e: u8) -> f32 {
    let mag = byte & 127;
    let value = match mag {
        127 => f32::NAN,
        0..=7 => mag as f32 / 512.,
        _ => (8 + (mag & 7)) as f32 * 2f32.powi(i32::from(mag >> 3) - 10),
    };
    (if byte & 128 != 0 { -value } else { value }) * scale(e)
}

fn run<const FAST: bool>(
    w: &[u8],
    scales: &[u8],
    x: &[f32],
    y: &mut [f32],
) -> Result<(), &'static str> {
    let k = x.len();
    let blocks = k.div_ceil(32);
    if k == 0
        || k.checked_mul(y.len()) != Some(w.len())
        || blocks.checked_mul(y.len()) != Some(scales.len())
    {
        return Err("invalid FP8 shape");
    }
    for ((row, s), out) in w.chunks_exact(k).zip(scales.chunks_exact(blocks)).zip(y) {
        #[cfg(target_arch = "aarch64")]
        if FAST && k.is_multiple_of(32) {
            *out = neon(row, s, x);
            continue;
        }
        *out = crate::mxfp4::dot(x, |j| dequant(row[j], s[j / 32]));
    }
    Ok(())
}
pub fn gemv_ref(w: &[u8], scales: &[u8], x: &[f32], y: &mut [f32]) -> Result<(), &'static str> {
    run::<false>(w, scales, x, y)
}
pub fn gemv(w: &[u8], scales: &[u8], x: &[f32], y: &mut [f32]) -> Result<(), &'static str> {
    run::<true>(w, scales, x, y)
}

#[cfg(target_arch = "aarch64")]
fn neon(row: &[u8], scales: &[u8], x: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    // SAFETY: each vector load is confined to an exact 16-byte or 4-float chunk.
    unsafe {
        let mut acc = vdupq_n_f32(0.);
        for ((bytes, inputs), &e) in row
            .as_chunks::<32>()
            .0
            .iter()
            .zip(x.as_chunks::<32>().0.iter())
            .zip(scales)
        {
            let factor = scale(e);
            for (b, part) in bytes
                .as_chunks::<16>()
                .0
                .iter()
                .zip(inputs.as_chunks::<16>().0.iter())
            {
                let raw = vld1q_u8(b.as_ptr());
                for (h, eight) in [vmovl_u8(vget_low_u8(raw)), vmovl_high_u8(raw)]
                    .into_iter()
                    .zip(part.as_chunks::<8>().0.iter())
                {
                    for (u, v) in [vmovl_u16(vget_low_u16(h)), vmovl_high_u16(h)]
                        .into_iter()
                        .zip(eight.as_chunks::<4>().0.iter())
                    {
                        let m = vandq_u32(u, vdupq_n_u32(127));
                        let sign = vshlq_n_u32::<24>(vandq_u32(u, vdupq_n_u32(128)));
                        let normal = vreinterpretq_f32_u32(vaddq_u32(
                            vshlq_n_u32::<20>(m),
                            vdupq_n_u32(120 << 23),
                        ));
                        let sub = vmulq_n_f32(vcvtq_f32_u32(m), 1. / 512.);
                        let val = vbslq_f32(vcltq_u32(m, vdupq_n_u32(8)), sub, normal);
                        let val =
                            vbslq_f32(vceqq_u32(m, vdupq_n_u32(127)), vdupq_n_f32(f32::NAN), val);
                        let signed =
                            vreinterpretq_f32_u32(vorrq_u32(sign, vreinterpretq_u32_f32(val)));
                        acc = vaddq_f32(
                            acc,
                            vmulq_f32(vmulq_n_f32(signed, factor), vld1q_f32(v.as_ptr())),
                        );
                    }
                }
            }
        }
        vaddvq_f32(acc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn formats() {
        assert_eq!(dequant(128, 127).to_bits(), (-0f32).to_bits());
        assert_eq!(dequant(1, 127), 1. / 512.);
        assert_eq!(dequant(126, 127), 448.);
        assert_eq!(dequant(56, 0).to_bits(), 1 << 22);
        assert!(dequant(126, 254).is_infinite());
        assert!(
            dequant(127, 127).is_nan() && dequant(255, 127).is_nan() && dequant(0, 255).is_nan()
        );
        assert!(gemv(&[0; 32], &[], &[0.; 32], &mut [0.]).is_err());
    }
    #[test]
    fn mixed_blocks() {
        let w: Vec<_> = (0..768 * 2)
            .map(|i| ((i * 37) % 127) as u8 | if i % 3 == 0 { 128 } else { 0 })
            .collect();
        let x: Vec<_> = (0..768).map(|i| (i % 11) as f32 / 7. - 0.6).collect();
        let scales: Vec<_> = (0..48).map(|i| 120 + i % 15).collect();
        let mut expected = [0.; 2];
        let mut y = expected;
        gemv_ref(&w, &scales, &x, &mut expected).unwrap();
        gemv(&w, &scales, &x, &mut y).unwrap();
        assert_eq!(expected.map(f32::to_bits), y.map(f32::to_bits));
    }
    #[test]
    fn all_codes() {
        for k in [31usize, 32, 768, 4096] {
            let inputs: Vec<_> = (0..k).map(|i| (i % 7 + 1) as f32 / 13.).collect();
            let w: Vec<_> = (0..=255u8)
                .flat_map(|v| std::iter::repeat_n(v, k))
                .collect();
            for e in [0, 1, 126, 127, 254, 255] {
                let s = vec![e; 256 * k.div_ceil(32)];
                let mut a = [0.; 256];
                let mut b = a;
                gemv_ref(&w, &s, &inputs, &mut a).unwrap();
                gemv(&w, &s, &inputs, &mut b).unwrap();
                for (x, y) in a.into_iter().zip(b) {
                    assert!(x.to_bits() == y.to_bits() || x.is_nan() && y.is_nan());
                }
            }
        }
    }
}
