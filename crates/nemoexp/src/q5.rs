//! Signed Q5 tiles share Q4's rotated inputs and four-row SDOT lanes.
//! Each row starts with an FP16 scale and four sign bytes. Byte i holds
//! the signs for columns i + 4*j in bit j. This lets one 16-byte load
//! supply all eight SDOT sign masks without a table shuffle.
use crate::{q4::Inputs, Result};
use half::f16;
use rayon::prelude::*;

pub const BYTES: usize = 22;

pub fn pack_row(row: &mut [f32], dst: &mut [u8]) -> Result<()> {
    if row.is_empty() || !row.len().is_multiple_of(32) || dst.len() != row.len() / 32 * BYTES {
        return Err("partial Q5 row".into());
    }
    crate::rotation::rotate(row);
    for (x, b) in row
        .as_chunks::<32>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<BYTES>().0.iter_mut())
    {
        let peak = x.iter().fold(0f32, |a, v| a.max(v.abs()));
        let scale = f16::from_f32(peak / 15.);
        if !scale.is_finite() || !x.iter().all(|v| v.is_finite()) {
            return Err("nonfinite Q5 projection or scale".into());
        }
        b.fill(0);
        b[..2].copy_from_slice(&scale.to_le_bytes());
        let d = scale.to_f32();
        if d == 0. {
            continue;
        }
        for (i, &v) in x.iter().enumerate() {
            let q = (v / d).round_ties_even().clamp(-15., 15.) as i8;
            b[2 + i % 4] |= u8::from(q < 0) << (i / 4);
            b[6 + i % 16] |= (q as u8 & 15) << (4 * (i / 16));
        }
    }
    Ok(())
}

pub fn interleave(data: &mut [u8], cols: usize) {
    let stride = cols / 32 * BYTES;
    data.par_chunks_exact_mut(4 * stride).for_each_init(
        || vec![0; 4 * stride],
        |tmp, group| {
            tmp.copy_from_slice(group);
            for (j, tile) in group
                .as_chunks_mut::<{ 4 * BYTES }>()
                .0
                .iter_mut()
                .enumerate()
            {
                for r in 0..4 {
                    let src = &tmp[r * stride + j * BYTES..][..BYTES];
                    tile[2 * r..][..2].copy_from_slice(&src[..2]);
                    tile[8 + 4 * r..][..4].copy_from_slice(&src[2..6]);
                    for i in 0..4 {
                        tile[24 + 16 * i + 4 * r..][..4].copy_from_slice(&src[6 + 4 * i..][..4]);
                    }
                }
            }
        },
    );
}

pub(crate) fn scalar<const B: usize>(input: &Inputs<B>, w: &[u8], row: usize) -> [f32; B] {
    let k = input.0[0].len();
    let r = row % 4;
    let base = (row - r) * k * BYTES;
    let tiled = w.len() - base >= 4 * k * BYTES;
    let mut sums = [0.; B];
    for j in 0..k {
        let (scale, signs, codes, step) = if tiled {
            let t = &w[base + j * 4 * BYTES..][..4 * BYTES];
            (&t[2 * r..], &t[8 + 4 * r..], &t[24 + 4 * r..], 16)
        } else {
            let b = &w[(row * k + j) * BYTES..][..BYTES];
            (b, &b[2..], &b[6..], 4)
        };
        let d = f16::from_le_bytes([scale[0], scale[1]]).to_f32();
        for (sum, x) in sums.iter_mut().zip(input.0) {
            let mut dot = 0;
            for (i, &a) in x[j].values.iter().enumerate() {
                let lo = (codes[i % 16 / 4 * step + i % 4] >> (4 * (i / 16))) & 15;
                let sign = signs[i % 4] >> (i / 4) & 1;
                dot += (i32::from(lo) - 16 * i32::from(sign)) * i32::from(a);
            }
            *sum += dot as f32 * (d * x[j].scale);
        }
    }
    sums
}
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
pub(crate) unsafe fn sdot<const B: usize, const ASM: bool>(
    input: &Inputs<B>,
    w: &[u8],
    row: usize,
    dst: &mut [[f32; B]],
) {
    use std::arch::aarch64::*;
    let mut sums = [vdupq_n_f32(0.); B];
    let k = input.0[0].len();
    let tiles = w[row * k * BYTES..][..4 * k * BYTES].as_chunks::<88>().0;
    // Check all activation lengths once, outside the K loop.
    let inputs = input.0.map(|x| &x[..tiles.len()]);
    #[cfg(nemo_block_asm)]
    if ASM && matches!(B, 4 | 8) && k > 0 {
        unsafe extern "C" {
            fn nemo_q5_4(
                w: *const u8,
                unused: *const u16,
                x: *const *const crate::q8::Block,
                k: usize,
                dst: *mut f32,
            );
            fn nemo_q5_8(
                w: *const u8,
                unused: *const u16,
                x: *const *const crate::q8::Block,
                k: usize,
                dst: *mut f32,
            );
        }
        let kernel = if B == 4 { nemo_q5_4 } else { nemo_q5_8 };
        let ptrs = inputs.map(|x| x.as_ptr());
        // SAFETY: caller checked dotprod. Each of B inputs contains k
        // blocks, the weights span k complete tiles, and dst has 4*B floats.
        kernel(
            tiles.as_ptr().cast(),
            std::ptr::null(),
            ptrs.as_ptr(),
            k,
            dst[..4].as_mut_ptr().cast(),
        );
        return;
    }
    #[cfg(nemo_asm)]
    if ASM && B == 1 && k > 0 {
        unsafe extern "C" {
            fn nemo_q5_1(
                w: *const u8,
                unused: *const u16,
                x: *const *const crate::q8::Block,
                k: usize,
                dst: *mut f32,
            );
        }
        // SAFETY: dotprod was detected by the caller. Each of the k
        // checked 88-byte tiles consumes one complete repr(C) input block
        // and the kernel stores four floats. Q5 has inline scales.
        nemo_q5_1(
            tiles.as_ptr().cast(),
            std::ptr::null(),
            &inputs[0].as_ptr(),
            k,
            dst[..4].as_mut_ptr().cast(),
        );
        return;
    }
    for (j, tile) in tiles.iter().enumerate() {
        // SAFETY: 88-byte tile holds 8 scale, 16 sign and 64 nibble bytes.
        // Activation blocks have 32 lanes and the caller checked dotprod.
        let ws = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(tile.as_ptr().cast())));
        let signs = vld1q_u8(tile[8..].as_ptr());
        let mask = vdupq_n_u8(15);
        let packed = std::array::from_fn::<_, 4, _>(|i| vld1q_u8(tile[24 + 16 * i..].as_ptr()));
        let extend =
            |v, bit| vreinterpretq_s8_u8(vbslq_u8(mask, v, vtstq_u8(signs, vdupq_n_u8(bit))));
        let low = std::array::from_fn::<_, 4, _>(|i| extend(packed[i], 1 << i));
        let high = std::array::from_fn::<_, 4, _>(|i| extend(vshrq_n_u8::<4>(packed[i]), 16 << i));
        for (sum, x) in sums.iter_mut().zip(inputs) {
            let block = &x[j];
            let a = vld1q_s8(block.values.as_ptr());
            let b = vld1q_s8(block.values[16..].as_ptr());
            // One integer chain avoids a second zero and a vector add.
            // Every partial sum is bounded by 32 * 16 * 128.
            let mut dot = vdupq_n_s32(0);
            dot = vdotq_laneq_s32::<0>(dot, low[0], a);
            dot = vdotq_laneq_s32::<1>(dot, low[1], a);
            dot = vdotq_laneq_s32::<2>(dot, low[2], a);
            dot = vdotq_laneq_s32::<3>(dot, low[3], a);
            dot = vdotq_laneq_s32::<0>(dot, high[0], b);
            dot = vdotq_laneq_s32::<1>(dot, high[1], b);
            dot = vdotq_laneq_s32::<2>(dot, high[2], b);
            dot = vdotq_laneq_s32::<3>(dot, high[3], b);
            let d = vcvtq_f32_s32(dot);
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
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        q4,
        q8::{self, Shared},
        Batch,
    };
    use half::bf16;
    const D: usize = 3072;

    #[test]
    fn packing_edges() {
        let mut b = [255; BYTES];
        assert!(pack_row(&mut [0.; 31], &mut b).is_err());
        assert!(pack_row(&mut [f32::NAN; 32], &mut b).is_err());
        assert!(pack_row(&mut [1e8; 32], &mut b).is_err());
        pack_row(&mut [0.; 32], &mut b).unwrap();
        assert_eq!(b, [0; BYTES]);
    }

    #[test]
    fn scalar_parity() {
        check_parity::<4>();
        check_parity::<96>();
    }

    fn check_parity<const K: usize>() {
        let mut data = vec![0; 11 * K * BYTES];
        for (j, b) in data.as_chunks_mut::<BYTES>().0.iter_mut().enumerate() {
            b[..2].copy_from_slice(&f16::from_f32((j + 1) as f32 / 31.).to_le_bytes());
            for (i, v) in b[2..].iter_mut().enumerate() {
                *v = (j * 17 + i * 31) as u8;
            }
        }
        if K == 96 {
            // Include all sign bits set (even -16), alternating signs,
            // signed zero, the smallest FP16 subnormal and largest finite scale.
            for (row, (bits, signs)) in [
                (0u16, 0),
                (0x8000, 255),
                (1, 0x55),
                (0x7bff, 0xaa),
                (0x3c00, 255),
                (0xbc00, 0),
            ]
            .into_iter()
            .enumerate()
            {
                for block in data[row * K * BYTES..][..K * BYTES]
                    .as_chunks_mut::<BYTES>()
                    .0
                {
                    block[..2].copy_from_slice(&bits.to_le_bytes());
                    block[2..6].fill(signs);
                    if row == 4 {
                        block[6..].fill(0);
                    }
                }
            }
        }
        // Columns 0..16 are positive and 16..32 have the sign bit set.
        data[2..6].fill(0xf0);
        for (i, byte) in data[6..22].iter_mut().enumerate() {
            *byte = (i as u8) * 17;
        }
        data[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        let original = data.clone();
        interleave(&mut data, K * 32);
        let x: Batch = (0..16)
            .map(|r| (0..K * 32).map(|j| ((r * 37 + j) as f32).cos()).collect())
            .collect();
        for b in 1..=16 {
            let batch = x[..b].to_vec();
            let input = Shared::new(&batch);
            for rows in [7, 11] {
                let y = q4::project::<true>(&input, &data, rows, &mut Default::default());
                for (i, a) in input.rotated().chunks(K).enumerate() {
                    for (r, row) in original.chunks(K * BYTES).take(rows).enumerate() {
                        let expected = scalar(&Inputs([a]), row, 0)[0].to_bits();
                        assert_eq!(scalar(&Inputs([a]), &data, r)[0].to_bits(), expected);
                        assert_eq!(y[i][r].to_bits(), expected, "K={K} B={b} input={i} row={r}");
                    }
                }
            }
        }
    }

    // Deterministic Box-Muller samples rounded to checkpoint precision.
    fn sample(seed: &mut u32, outliers: bool) -> Vec<f32> {
        let mut uniform = || {
            *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (*seed as f64 + 0.5) / 4294967296.
        };
        (0..D)
            .map(|i| {
                let z = (-2. * uniform().ln()).sqrt() * (std::f64::consts::TAU * uniform()).cos();
                bf16::from_f64(if outliers && i % 128 == 17 {
                    32. * z
                } else {
                    z
                })
                .to_f32()
            })
            .collect()
    }

    #[test]
    fn reconstruction_mse() {
        // Orthogonality preserves squared error, so compare rotated weights
        // directly, without a second floating-point transform.
        for outliers in [false, true] {
            let mut seed = 7;
            let mut err = [0f64; 3];
            for _ in 0..256 {
                let mut x = sample(&mut seed, outliers);
                let mut y = x.clone();
                let mut a = [0; D / 32 * q4::BYTES];
                let mut b = [0; D / 32 * BYTES];
                for block in x.as_chunks::<32>().0 {
                    let q = q8::Block::quant(block);
                    for (&v, c) in block.iter().zip(q.values) {
                        err[0] += (v as f64 - c as f64 * q.scale as f64).powi(2);
                    }
                }
                q4::pack_row(&mut x, &mut a).unwrap();
                pack_row(&mut y, &mut b).unwrap();
                for ((values, p), q) in x
                    .as_chunks::<32>()
                    .0
                    .iter()
                    .zip(a.as_chunks::<{ q4::BYTES }>().0)
                    .zip(b.as_chunks::<BYTES>().0)
                {
                    let d4 = bf16::from_le_bytes([p[0], p[1]]).to_f64();
                    let d5 = f16::from_le_bytes([q[0], q[1]]).to_f64();
                    for (i, &v) in values.iter().enumerate() {
                        let nibble = |c: u8| ((c >> (4 * (i / 16))) & 15) as i8;
                        let c4 = nibble(p[2 + i % 16]) - 8;
                        let c5 = nibble(q[6 + i % 16]) - 16 * ((q[2 + i % 4] >> (i / 4)) & 1) as i8;
                        err[1] += (v as f64 - d5 * c5 as f64).powi(2);
                        err[2] += (v as f64 - d4 * c4 as f64).powi(2);
                    }
                }
            }
            let [q8, q5, q4] = err.map(|e| e / (256 * D) as f64);
            println!("256x{D} outliers={outliers} MSE Q8={q8:.12e} Q5={q5:.12e} Q4={q4:.12e} ratio={:.4}",q4/q5);
            assert!(q8 < q5 && q5 * 3. < q4);
        }
    }

    #[test]
    #[ignore = "native dense benchmark"]
    fn bench_dense() {
        use std::{hint::black_box, time::Instant};
        println!("dotprod={}", q8::use_dotprod());
        reconstruction_mse();
        for rows in [3072, 32768] {
            let mut seed = 7;
            let x = vec![sample(&mut seed, true)];
            let mut src = Vec::with_capacity(rows * D * 2);
            let mut q4 = vec![0; rows * D / 32 * q4::BYTES];
            let mut q5 = vec![0; rows * D / 32 * BYTES];
            for (a, b) in q4
                .as_chunks_mut::<{ D / 32 * q4::BYTES }>()
                .0
                .iter_mut()
                .zip(q5.as_chunks_mut::<{ D / 32 * BYTES }>().0)
            {
                let mut w = sample(&mut seed, true);
                src.extend(w.iter().flat_map(|v| bf16::from_f32(*v).to_le_bytes()));
                q4::pack_row(&mut w.clone(), a).unwrap();
                pack_row(&mut w, b).unwrap();
            }
            q4::interleave(&mut q4, D);
            interleave(&mut q5, D);
            let q8 = q8::pack(&src, D).unwrap();
            drop(src);
            for n in [1, 8] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(n)
                    .build()
                    .unwrap();
                #[cfg(target_os = "linux")]
                if n == 1 {
                    let allowed = rustix::thread::sched_getaffinity(None).unwrap();
                    let cpu = (0..rustix::thread::CpuSet::MAX_CPU)
                        .rev()
                        .find(|&i| allowed.is_set(i))
                        .unwrap();
                    crate::affinity::Mask::parse(&cpu.to_string())
                        .unwrap()
                        .bind(&pool)
                        .unwrap();
                    println!("1T cpu={cpu}");
                }
                pool.install(|| {
                    let measure = |name: &str, f: &dyn Fn() -> Batch| {
                        for _ in 0..5 {
                            black_box(f());
                        }
                        let mut ns: Vec<_> = (0..31)
                            .map(|_| {
                                let t = Instant::now();
                                black_box(f());
                                t.elapsed().as_nanos()
                            })
                            .collect();
                        ns.sort_unstable();
                        println!("{rows}x{D} {n}T {name} median {} ns", ns[15]);
                    };
                    measure("Q8_0", &|| Shared::new(&x).apply(&q8, rows));
                    measure("Q5_had", &|| {
                        q4::project::<true>(&Shared::new(&x), &q5, rows, &mut Default::default())
                    });
                    measure("Q4_had", &|| {
                        q4::project::<false>(&Shared::new(&x), &q4, rows, &mut Default::default())
                    });
                });
            }
        }
    }
}
