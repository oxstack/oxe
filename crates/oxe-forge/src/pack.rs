//! Checked conversion from little-endian GGUF rows into
//! the ARM panel layout. The caller owns and budgets both buffers.
use super::*;

fn scale(b: &[u8]) -> Result<f32, &'static str> {
    let v = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
    if v.is_finite() {
        Ok(v)
    } else {
        Err("nonfinite scale")
    }
}
fn groups(s: KernelSpec) -> Result<usize, &'static str> {
    if !matches!(synthesize(s)?.op, Op::Sdot | Op::Smmla) {
        return Err("expected ARM target");
    }
    Ok(s.k as usize / 32)
}

/// Input is M rows of Q8_0. Output requires 40 bytes per group of 32.
pub fn pack_activations(s: KernelSpec, x: &[u8], out: &mut [u8]) -> Result<(), &'static str> {
    let g = groups(s)?;
    let total = g * s.m as usize;
    if x.len() != 34 * total || out.len() != 40 * total {
        return Err("activation panel size");
    }
    for (i, block) in x.as_chunks::<34>().0.iter().enumerate() {
        let offset = 40 * ((i % g) * s.m as usize + i / g);
        let dst = &mut out[offset..offset + 40];
        dst[..32].copy_from_slice(&block[2..]);
        dst[32..36].copy_from_slice(&scale(block)?.to_le_bytes());
        let sum: i32 = block[2..].iter().map(|&v| v as i8 as i32).sum();
        dst[36..].copy_from_slice(&(sum as f32).to_le_bytes());
    }
    Ok(())
}

/// Input is N complete rows. Output requires 48 (Q4_K) or 80 (Q6_K or Q8_0)
/// bytes per column pair per 32 values. Discard output on error.
pub fn pack_weights(s: KernelSpec, w: &[u8], out: &mut [u8]) -> Result<(), &'static str> {
    let g = groups(s)?;
    let q4 = s.quant == QuantFmt::Q4K;
    if q4 && !g.is_multiple_of(8) {
        return Err("partial Q4_K block");
    }
    let width = if q4 { 16 } else { 32 };
    let row = match s.quant {
        QuantFmt::Q4K => g / 8 * 144,
        QuantFmt::Q6K => g / 8 * 210,
        _ => g * 34,
    };
    let pitch = width * 2 + 16;
    let n = s.n as usize;
    if w.len() != row * n || out.len() != pitch * g * (n / 2) {
        return Err("weight panel size");
    }
    for (c, src) in w.chunks_exact(row).enumerate() {
        let lane = c % 2;
        for j in 0..g {
            let offset = (c / 2 * g + j) * pitch;
            let dst = &mut out[offset..offset + pitch];
            let values = &mut dst[lane * width..(lane + 1) * width];
            if s.quant == QuantFmt::Q6K {
                let block = &src[j / 8 * 210..][..210];
                let group = j % 8;
                for (i, value) in values.iter_mut().enumerate() {
                    let low = block[group / 4 * 64 + group % 2 * 32 + i] >> (4 * ((group / 2) % 2));
                    let high = block[128 + group / 4 * 32 + i] >> (2 * (group % 4));
                    *value = ((low & 15) | ((high & 3) << 4)).wrapping_sub(32);
                }
                dst[64 + lane * 4..][..4].copy_from_slice(&scale(&block[208..])?.to_le_bytes());
                for half in 0..2 {
                    let sc = block[192 + group * 2 + half] as i8;
                    dst[72 + lane * 4 + half * 2..][..2]
                        .copy_from_slice(&i16::from(sc).to_le_bytes());
                }
                continue;
            }
            let (d, min) = if q4 {
                let block = &src[j / 8 * 144..][..144];
                let scales = &block[4..16];
                let t = j % 4;
                let (d, m) = if j % 8 < 4 {
                    (scales[t] & 63, scales[t + 4] & 63)
                } else {
                    (
                        (scales[8 + t] & 15) | ((scales[t] >> 6) << 4),
                        (scales[8 + t] >> 4) | ((scales[t + 4] >> 6) << 4),
                    )
                };
                let q = &block[16 + 32 * (j % 8 / 2)..];
                let shift = (j % 2) * 4;
                for i in 0..16 {
                    values[i] = ((q[i] >> shift) & 15) | ((q[i + 16] >> shift) << 4);
                }
                (scale(block)? * d as f32, scale(&block[2..])? * m as f32)
            } else {
                let block = &src[j * 34..][..34];
                values.copy_from_slice(&block[2..]);
                (scale(block)?, 0.)
            };
            let idx = 2 * width + lane * 4;
            dst[idx..idx + 4].copy_from_slice(&d.to_le_bytes());
            dst[idx + 8..idx + 12].copy_from_slice(&min.to_le_bytes());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    const S: KernelSpec = KernelSpec {
        m: 2,
        n: 2,
        k: 256,
        target: SiliconTarget::AppleM2Avalanche,
        quant: QuantFmt::Q4K,
        activation_stationary: true,
        has_bias: false,
        fused_epilogue: false,
    };
    #[test]
    fn subscales_and_nibbles() {
        let mut w = [0u8; 288];
        w[1] = 60;
        w[3] = 56;
        w[4] = 0xc1;
        w[8] = 0x82;
        w[12] = 0x45;
        w[16] = 0x12;
        w[32] = 0x34;
        let mut p = [0; 384];
        pack_weights(S, &w, &mut p).unwrap();
        assert_eq!((p[0], p[48]), (0x42, 0x31));
        assert_eq!(&p[32..36], &1f32.to_le_bytes());
        assert_eq!(&p[224..228], &53f32.to_le_bytes());
        assert_eq!(&p[232..236], &18f32.to_le_bytes());
        assert!(pack_weights(S, &w[1..], &mut p).is_err());
        w[1] = 124;
        assert!(pack_weights(S, &w, &mut p).is_err());
    }
    #[test]
    fn signed_sum_and_transpose() {
        let s = KernelSpec {
            quant: QuantFmt::Q8_0,
            ..S
        };
        let mut x = [0; 34 * 16];
        x[34 * 8 + 1] = 60;
        x[34 * 8 + 2] = 255;
        let mut a = [0; 40 * 16];
        pack_activations(s, &x, &mut a).unwrap();
        assert_eq!(a[40], 255);
        assert_eq!(&a[76..80], &(-1f32).to_le_bytes());
        pack_weights(s, &x, &mut a).unwrap();
        assert_eq!(a[32], 255);
        assert_eq!(&a[68..72], &1f32.to_le_bytes());
        assert!(pack_activations(s, &x, &mut a[1..]).is_err());
    }
}

#[test]
fn q6_subgroups() {
    let mut w = [0u8; 420];
    for block in w.as_chunks_mut::<210>().0 {
        block[..128].fill(0x21);
        block[128..192].fill(0b11_10_01_00);
        block[192..208].fill(0xfe);
        block[208..].copy_from_slice(&0x3c00u16.to_le_bytes());
    }
    let mut out = [0; 640];
    pack_weights(
        KernelSpec {
            quant: QuantFmt::Q6K,
            target: SiliconTarget::SnapdragonOryon,
            m: 1,
            n: 2,
            k: 256,
            has_bias: false,
            fused_epilogue: false,
            activation_stationary: true,
        },
        &w,
        &mut out,
    )
    .unwrap();
    for (j, p) in out.as_chunks::<80>().0.iter().enumerate() {
        assert_eq!(p[0] as i8, [-31, -15, 2, 18][j % 4]);
        assert_eq!(&p[72..74], &(-2i16).to_le_bytes());
    }
}
