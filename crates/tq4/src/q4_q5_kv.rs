//! Portable 32-channel quantized KV reference. Each block has an FP16
//! scale, paired low nibbles and (Q5 only) a separate high bit plane.
//! These in-memory blocks do not share a disk identity with TQ4.
use half::f16;

#[derive(Clone, Copy)]
pub struct Block<const N: usize>([u8; N]);
pub type Q4Kv = Block<18>;
pub type Q5Kv = Block<22>;

impl<const N: usize> Block<N> {
    pub fn pack(x: &[f32; 32]) -> Option<Self> {
        if !matches!(N, 18 | 22) || x.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let bias = if N == 18 { 8 } else { 16 };
        let max = x.iter().fold(0f32, |a, v| a.max(v.abs()));
        let scale = f16::from_f32(max / (bias - 1) as f32);
        if !scale.is_finite() {
            return None;
        }
        let mut bytes = [0u8; N];
        bytes[..2].copy_from_slice(&scale.to_le_bytes());
        for (i, &v) in x.iter().enumerate() {
            let q = if scale == f16::ZERO {
                0
            } else {
                (v / scale.to_f32()).round() as i32
            };
            let code = (q.clamp(-bias, bias - 1) + bias) as u8;
            bytes[2 + i % 16] |= (code & 15) << (4 * (i / 16));
            if N == 22 {
                bytes[18 + i / 8] |= (code >> 4) << (i % 8);
            }
        }
        Some(Self(bytes))
    }
    pub fn unpack(&self) -> [f32; 32] {
        let scale = f16::from_le_bytes([self.0[0], self.0[1]]).to_f32();
        #[cfg(target_arch = "aarch64")]
        if matches!(N, 18 | 22) {
            // SAFETY: both layouts have a full 16-byte nibble plane after
            // the scale, and Q5 has four additional bytes of high bits.
            unsafe {
                use std::arch::aarch64::*;
                let plane = vld1q_u8(self.0[2..].as_ptr());
                let mut out = [0.; 32];
                for (half, mut codes) in [vandq_u8(plane, vdupq_n_u8(15)), vshrq_n_u8::<4>(plane)]
                    .into_iter()
                    .enumerate()
                {
                    if N == 22 {
                        let bits = vcombine_u8(
                            vdup_n_u8(self.0[18 + half * 2]),
                            vdup_n_u8(self.0[19 + half * 2]),
                        );
                        let mask = vcreate_u8(0x8040201008040201);
                        codes = vorrq_u8(
                            codes,
                            vandq_u8(vtstq_u8(bits, vcombine_u8(mask, mask)), vdupq_n_u8(16)),
                        );
                    }
                    let signed = vreinterpretq_s8_u8(vsubq_u8(
                        codes,
                        vdupq_n_u8(if N == 22 { 16 } else { 8 }),
                    ));
                    for (i, bytes) in [vget_low_s8(signed), vget_high_s8(signed)]
                        .into_iter()
                        .enumerate()
                    {
                        let q = vmovl_s8(bytes);
                        let ptr = out.as_mut_ptr().add(half * 16 + i * 8);
                        vst1q_f32(
                            ptr,
                            vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q))), scale),
                        );
                        vst1q_f32(
                            ptr.add(4),
                            vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q))), scale),
                        );
                    }
                }
                return out;
            }
        }
        std::array::from_fn(|i| {
            let low = (self.0[2 + i % 16] >> (4 * (i / 16))) & 15;
            let q = if N == 22 {
                low | (((self.0[18 + i / 8] >> (i % 8)) & 1) << 4)
            } else {
                low
            };
            (q as f32 - if N == 22 { 16. } else { 8. }) * scale
        })
    }
}

/// One head, with one key/value pair per position. Queries cover the
/// final M positions. Visit each pair once, masking future draft rows.
pub fn causal_window<const N: usize>(
    kv: &[(Block<N>, Block<N>)],
    queries: &[[f32; 32]],
) -> Option<Vec<[f32; 32]>> {
    if !(1..=16).contains(&queries.len()) || !queries.iter().flatten().all(|v| v.is_finite()) {
        return None;
    }
    let first = kv.len().checked_sub(queries.len())?;
    let mut out = vec![[0.; 32]; queries.len()];
    let mut max = [f32::NEG_INFINITY; 16];
    let mut mass = [0f32; 16];
    for (pos, (k, v)) in kv.iter().enumerate() {
        let k = k.unpack();
        let v = v.unpack();
        for (i, q) in queries.iter().enumerate().skip(pos.saturating_sub(first)) {
            let dot = q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() / 32f32.sqrt();
            if !dot.is_finite() {
                return None;
            }
            let peak = max[i].max(dot);
            let old = (max[i] - peak).exp();
            let add = (dot - peak).exp();
            mass[i] = old * mass[i] + add;
            max[i] = peak;
            #[cfg(target_arch = "aarch64")]
            for (dst, values) in out[i]
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(v.as_chunks::<4>().0)
            {
                // SAFETY: each chunk has four floats. Keep the two multiplies
                // separate to preserve the scalar recurrence.
                unsafe {
                    use std::arch::aarch64::*;
                    let a = vmulq_n_f32(vld1q_f32(dst.as_ptr()), old);
                    let b = vmulq_n_f32(vld1q_f32(values.as_ptr()), add);
                    vst1q_f32(dst.as_mut_ptr(), vaddq_f32(a, b));
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            for (dst, x) in out[i].iter_mut().zip(v) {
                *dst = *dst * old + x * add;
            }
        }
    }
    for (row, sum) in out.iter_mut().zip(mass) {
        for v in row {
            *v /= sum;
        }
    }
    Some(out)
}

#[test]
fn q4_q5_kv_speculative_parity() {
    fn check<const N: usize>() {
        let mut seed = 7329u32;
        let mut row = || {
            std::array::from_fn(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed as i32 as f32 / 1073741824.
            })
        };
        let kv: Vec<_> = (0..32768 + 8)
            .map(|_| {
                (
                    Block::<N>::pack(&row()).unwrap(),
                    Block::pack(&row()).unwrap(),
                )
            })
            .collect();
        let q: [[f32; 32]; 8] = std::array::from_fn(|_| row());
        let greedy = |a: &[f32; 32]| (0..32).max_by(|&i, &j| a[i].total_cmp(&a[j])).unwrap();
        for len in [4096, 8192, 16384, 32768] {
            let window = causal_window(&kv[..len + 8], &q).unwrap();
            for i in 0..8 {
                let serial = causal_window(&kv[..len + i + 1], &q[i..=i]).unwrap();
                assert_eq!(greedy(&serial[0]), greedy(&window[i]));
                assert_eq!(serial[0].map(f32::to_bits), window[i].map(f32::to_bits));
            }
        }
        // A synthetic decoder uses the previous winner as the next
        // embedding. Force a rejected third draft, roll back its suffix,
        // then replay from the target correction.
        let embeddings: [[f32; 32]; 32] = std::array::from_fn(|_| row());
        let mut plain = kv[..32768].to_vec();
        let mut expected = vec![7usize];
        for _ in 0..8 {
            let token = *expected.last().unwrap();
            plain.push(kv[token]);
            let scores = causal_window(&plain, &embeddings[token..=token]).unwrap();
            expected.push(greedy(&scores[0]));
        }
        let mut speculative = kv[..32768].to_vec();
        let mut actual = vec![7usize];
        let mut drafts = expected[..8].to_vec();
        drafts[3] = (drafts[3] + 1) % 32;
        for start in [0, 3] {
            drafts[start] = actual[start];
            let inputs = &drafts[start..];
            speculative.extend(inputs.iter().map(|&id| kv[id]));
            let queries: Vec<_> = inputs.iter().map(|&id| embeddings[id]).collect();
            let scores = causal_window(&speculative, &queries).unwrap();
            for (i, row) in scores.iter().enumerate() {
                let target = greedy(row);
                actual.push(target);
                if inputs.get(i + 1) != Some(&target) {
                    break;
                }
            }
            speculative.truncate(32768 + actual.len() - 1);
        }
        assert_eq!(actual, expected);
        for (a, b) in plain.iter().zip(speculative) {
            assert_eq!(a.0 .0, b.0 .0);
            assert_eq!(a.1 .0, b.1 .0);
        }
        let x = std::array::from_fn(|i| i as f32 / 16. - 1.);
        let packed = Block::<N>::pack(&x).unwrap();
        for (a, b) in packed.unpack().into_iter().zip(x) {
            assert!((a - b).abs() < if N == 18 { 0.073 } else { 0.034 });
        }
        assert!(Block::<N>::pack(&[f32::NAN; 32]).is_none());
    }
    check::<18>();
    check::<22>();
}
