//! Four output rows by P token pairs from the native SDOT layout.
//! Each activation panel is reused across all rows. Weights stay compressed.
use super::{correction, Batch, Block, Inputs};

use std::arch::aarch64::*;

#[repr(C)]
struct Pair {
    x: [[i8; 16]; 4],
    scales: [f32; 2],
    bias: [i32; 2],
}
const _: () = assert!(size_of::<Pair>() == 80);

// vmmlaq_s32 is unstable. SAFETY: only called from the i8mm kernel.
#[inline(always)]
unsafe fn mma(mut d: int32x4_t, x: int8x16_t, w: int8x16_t) -> int32x4_t {
    std::arch::asm!(
        "smmla {d:v}.4s, {x:v}.16b, {w:v}.16b",
        d = inout(vreg) d, x = in(vreg) x, w = in(vreg) w,
        options(pure, nomem, nostack)
    );
    d
}

#[inline(never)]
#[target_feature(enable = "i8mm")]
unsafe fn kernel<const Q5: bool, const P: usize>(
    a: &[[Pair; P]],
    w: &[u8],
    out: &mut [f32],
    stride: usize,
    start: usize,
) {
    #[cfg(nemo_q4_asm)]
    if !a.is_empty() && (1..=4).contains(&P) {
        unsafe extern "C" {
            fn nemo_q5_i8mm_p1(w: *const u8, a: *const Pair, k: usize, sums: *mut f32);
            fn nemo_q5_i8mm_p2(w: *const u8, a: *const Pair, k: usize, sums: *mut f32);
            fn nemo_q5_i8mm_p3(w: *const u8, a: *const Pair, k: usize, sums: *mut f32);
            fn nemo_q5_i8mm_p4(w: *const u8, a: *const Pair, k: usize, sums: *mut f32);
            fn nemo_q4_i8mm_p1(w: *const u8, a: *const Pair, k: usize, sums: *mut f32);
            fn nemo_q4_i8mm_p2(w: *const u8, a: *const Pair, k: usize, sums: *mut f32);
            fn nemo_q4_i8mm_p3(w: *const u8, a: *const Pair, k: usize, sums: *mut f32);
            fn nemo_q4_i8mm_p4(w: *const u8, a: *const Pair, k: usize, sums: *mut f32);
        }
        let mut sums = [[[0.0f32; 4]; 2]; P];
        let k = a.len();
        assert_eq!(w.len(), k * if Q5 { 88 } else { 72 });
        // SAFETY: caller verified i8mm, w spans k complete tiles, a spans k*P repr(C) 80-byte
        // pairs, and sums has room for P*2*4 floats.
        unsafe {
            let run = match (Q5, P) {
                (false, 1) => nemo_q4_i8mm_p1,
                (false, 2) => nemo_q4_i8mm_p2,
                (false, 3) => nemo_q4_i8mm_p3,
                (false, 4) => nemo_q4_i8mm_p4,
                (true, 1) => nemo_q5_i8mm_p1,
                (true, 2) => nemo_q5_i8mm_p2,
                (true, 3) => nemo_q5_i8mm_p3,
                (true, 4) => nemo_q5_i8mm_p4,
                _ => unreachable!(),
            };
            // The single-pair entry interleaves both lanes at the store.
            if P == 1 && stride == 2 && start == 0 && out.len() >= 8 {
                run(w.as_ptr(), a.as_ptr().cast(), k, out.as_mut_ptr());
                return;
            }
            run(w.as_ptr(), a.as_ptr().cast(), k, sums.as_mut_ptr().cast());
        }
        if P == 1 {
            for (row, pair) in out
                .chunks_mut(stride)
                .zip(sums[0].as_flattened().as_chunks::<2>().0)
            {
                for (dst, &value) in row.iter_mut().skip(start).zip(pair) {
                    *dst = value;
                }
            }
            return;
        }
        for (i, lanes) in sums.as_flattened().iter().enumerate() {
            for (row, &x) in out.chunks_mut(stride).zip(lanes) {
                if let Some(y) = row.get_mut(start + i) {
                    *y = x;
                }
            }
        }
        return;
    }
    kernel_rust::<Q5, P>(a, w, out, stride, start)
}

#[target_feature(enable = "i8mm")]
unsafe fn kernel_rust<const Q5: bool, const P: usize>(
    a: &[[Pair; P]],
    w: &[u8],
    out: &mut [f32],
    stride: usize,
    start: usize,
) {
    let mut sums = [[vdupq_n_f32(0.); 2]; P];
    for (block, t) in a.iter().zip(w.chunks_exact(if Q5 { 88 } else { 72 })) {
        // SAFETY: chunks_exact gives eight scale bytes, an optional
        // 16-byte sign plane and four complete 16-byte nibble vectors.
        // All activation loads use fixed-size arrays of the load width.
        let bits = vld1_u16(t.as_ptr().cast());
        let ws = if Q5 {
            vcvt_f32_f16(vreinterpret_f16_u16(bits))
        } else {
            vreinterpretq_f32_u32(vshll_n_u16::<16>(bits))
        };
        let signs = vld1q_u8(t[8..].as_ptr());
        let dots = std::array::from_fn::<_, P, _>(|i| {
            if Q5 {
                return vdupq_n_s32(0);
            }
            let bias = vcombine_s32(vld1_s32(block[i].bias.as_ptr()), vdup_n_s32(0));
            vzip1q_s32(bias, bias)
        });
        let mut dots = dots.map(|v| [v, v]);
        for j in 0..2 {
            let base = if Q5 { 24 } else { 8 };
            let u = vld1q_u8(t[base + 32 * j..].as_ptr());
            let v = vld1q_u8(t[base + 32 * j + 16..].as_ptr());
            let mask = vdupq_n_u8(15);
            // Adjacent SDOT vectors have four bytes per row each.
            // Zip their 32-bit lanes to form two rows of eight bytes.
            let zip = |x, y| {
                let a = vreinterpretq_s32_u8(x);
                let b = vreinterpretq_s32_u8(y);
                [
                    vreinterpretq_s8_s32(vzip1q_s32(a, b)),
                    vreinterpretq_s8_s32(vzip2q_s32(a, b)),
                ]
            };
            let (low, high) = if Q5 {
                // The two source vectors use different bits of the sign plane.
                let extend = |x, bit| vbslq_u8(mask, x, vtstq_u8(signs, vdupq_n_u8(bit)));
                let shift = 2 * j;
                (
                    zip(extend(u, 1 << shift), extend(v, 2 << shift)),
                    zip(
                        extend(vshrq_n_u8::<4>(u), 16 << shift),
                        extend(vshrq_n_u8::<4>(v), 32 << shift),
                    ),
                )
            } else if P == 4 {
                // Unpack before zipping to shorten live ranges at eight tokens.
                (
                    zip(vandq_u8(u, mask), vandq_u8(v, mask)),
                    zip(vshrq_n_u8::<4>(u), vshrq_n_u8::<4>(v)),
                )
            } else {
                let packed = zip(u, v);
                let packed = packed.map(|v| vreinterpretq_u8_s8(v));
                (
                    packed.map(|v| vreinterpretq_s8_u8(vandq_u8(v, mask))),
                    packed.map(|v| vreinterpretq_s8_u8(vshrq_n_u8::<4>(v))),
                )
            };
            for p in 0..P {
                let x = vld1q_s8(block[p].x[j].as_ptr());
                let y = vld1q_s8(block[p].x[j + 2].as_ptr());
                for r in 0..2 {
                    dots[p][r] = mma(mma(dots[p][r], x, low[r]), y, high[r]);
                }
            }
        }
        for p in 0..P {
            // SMMLA lanes are (token 0 rows 0/1, token 1 rows 0/1)
            // and likewise for 2/3. Restore row order before scaling.
            let [a, b] = dots[p].map(|x| vreinterpretq_s64_s32(x));
            let d = [vzip1q_s64(a, b), vzip2q_s64(a, b)];
            for (i, dot) in d.into_iter().enumerate() {
                let f = vcvtq_f32_s32(vreinterpretq_s32_s64(dot));
                sums[p][i] = vaddq_f32(
                    sums[p][i],
                    vmulq_f32(f, vmulq_n_f32(ws, block[p].scales[i])),
                );
            }
        }
    }
    for (i, v) in sums.into_iter().flatten().enumerate() {
        let mut lanes = [0.; 4];
        vst1q_f32(lanes.as_mut_ptr(), v);
        for (row, x) in out.chunks_mut(stride).zip(lanes) {
            if let Some(y) = row.get_mut(start + i) {
                *y = x;
            }
        }
    }
}

fn pack<const Q5: bool, const P: usize>(x: &[Block], k: usize) -> Vec<[Pair; P]> {
    x.chunks(2 * P * k)
        .flat_map(|panel| {
            (0..k).map(move |j| {
                std::array::from_fn::<_, P, _>(|p| {
                    // Repeat the last valid token for a partial panel.
                    // Stores below are bounded by the actual batch width.
                    let pair =
                        [2 * p, 2 * p + 1].map(|i| &panel[i.min(panel.len() / k - 1) * k + j]);
                    Pair {
                        x: std::array::from_fn(|l| {
                            let mut x = [0; 16];
                            for (part, token) in x.as_chunks_mut::<8>().0.iter_mut().zip(pair) {
                                part.copy_from_slice(&token.values[l * 8..][..8]);
                            }
                            x
                        }),
                        scales: pair.map(|v| v.scale),
                        bias: if Q5 { [0; 2] } else { pair.map(correction) },
                    }
                })
            })
        })
        .collect()
}

#[cfg(nemo_q4_asm)]
pub(crate) fn planes8(x: &[Block], k: usize, hi: &[u8], bits: &[u8], flat: &mut [f32]) {
    unsafe extern "C" {
        fn nemo_q5_planes_i8mm_p4(
            w: *const u8,
            a: *const Pair,
            k: usize,
            sums: *mut f32,
            bits: *const u8,
        );
    }
    assert!(std::arch::is_aarch64_feature_detected!("i8mm"));
    assert!(k > 0 && x.len().is_multiple_of(k));
    let width = x.len() / k;
    assert!(width >= 4);
    let mut packed = pack::<false, 4>(x, k);
    for p in packed.iter_mut().flatten() {
        p.bias = p.bias.map(|v| 2 * v);
    }
    crate::dispatch::chunks(flat, 4 * width, 64, |t, dst| {
        let w = &hi[t * k * 72..][..k * 72];
        let b = &bits[t * k * 16..][..k * 16];
        for (panel, inputs) in packed.chunks_exact(k).enumerate() {
            let mut sums = [[0.; 4]; 8];
            // SAFETY: checked CPU, k complete four-row tiles in both planes,
            // four pairs per K block and 32 writable floats.
            unsafe {
                nemo_q5_planes_i8mm_p4(
                    w.as_ptr(),
                    inputs.as_ptr().cast(),
                    k,
                    sums.as_mut_ptr().cast(),
                    b.as_ptr(),
                )
            }
            for (i, lane) in sums.iter().take(width - panel * 8).enumerate() {
                for (row, &v) in dst.chunks_exact_mut(width).zip(lane) {
                    row[panel * 8 + i] = v;
                }
            }
        }
    });
}

pub(super) fn run<const Q5: bool, const P: usize>(
    x: &[Block],
    k: usize,
    w: &[u8],
    rows: usize,
    buffers: &mut crate::weights::Buffers,
) -> Batch {
    let b = x.len() / k;
    let size = k * if Q5 { crate::q5::BYTES } else { super::BYTES };
    let mut flat = buffers.output(b, rows);
    let packed = pack::<Q5, P>(x, k);
    // Amortize the launch across at least 64 four-row K tiles.
    let grain = (64 / k).max(4);
    crate::dispatch::chunks(&mut flat, 4 * b, grain, |i, dst| {
        let row = i * 4;
        if dst.len() == 4 * b {
            for (t, panel) in packed.chunks(k).enumerate() {
                // SAFETY: project checked i8mm before selecting this path.
                unsafe { kernel::<Q5, P>(panel, &w[row * size..][..4 * size], dst, b, t * 2 * P) }
            }
        } else {
            for (r, y) in dst.chunks_mut(b).enumerate() {
                for (z, v) in y.iter_mut().zip(x.chunks(k)) {
                    let a = Inputs([v]);
                    *z = if Q5 {
                        crate::q5::scalar(&a, w, row + r)[0]
                    } else {
                        a.scalar(w, row + r)[0]
                    };
                }
            }
        }
    });
    buffers.finish(flat, b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{q4, q8};

    #[test]
    fn i8mm_asm_matches_scalar_bits() {
        if !std::arch::is_aarch64_feature_detected!("i8mm") {
            return;
        }
        for k in [4, 24, 96] {
            let rows = 12;
            let mut w = vec![0u8; rows * k * q4::BYTES];
            for (j, tile) in w.as_chunks_mut::<72>().0.iter_mut().enumerate() {
                for (i, byte) in tile.iter_mut().enumerate() {
                    *byte = (j * 29 + i * 73) as u8;
                }
                for (i, bits) in [0x3f80u16, 0xbf80, 0x0001, 0x8000].into_iter().enumerate() {
                    tile[2 * i..2 * i + 2].copy_from_slice(&bits.to_le_bytes());
                }
            }
            let x: Batch = (0..16)
                .map(|r| {
                    (0..k * 32)
                        .map(|j| ((r * 31 + j * 13) as f32).sin())
                        .collect()
                })
                .collect();
            for b in 1..=16 {
                let shared = q8::Shared::new(&x[..b]);
                let got = q4::project::<false>(&shared, &w, rows, &mut Default::default());
                let blocks = shared.rotated();
                for (lane, a) in blocks.chunks(k).enumerate() {
                    for (r, &val) in got[lane].iter().enumerate().take(rows) {
                        let want = Inputs([a]).scalar(&w, r)[0];
                        assert_eq!(
                            val.to_bits(),
                            want.to_bits(),
                            "k={k} b={b} lane={lane} r={r}"
                        );
                    }
                }
            }
        }
    }

    #[cfg(nemo_q4_asm)]
    fn check_q5<const P: usize>(k: usize, rows: usize, reps: usize) {
        if !std::arch::is_aarch64_feature_detected!("i8mm") {
            return;
        }
        let a: Vec<[Pair; P]> = (0..k)
            .map(|j| {
                std::array::from_fn(|p| Pair {
                    x: std::array::from_fn(|l| {
                        std::array::from_fn(|i| (j * 79 + p * 53 + l * 29 + i * 13) as i8)
                    }),
                    scales: [0.0123 + p as f32, -0.017],
                    bias: [0; 2],
                })
            })
            .collect();
        let mut w = vec![0u8; rows * k * 22];
        for (j, tile) in w.as_chunks_mut::<88>().0.iter_mut().enumerate() {
            tile[..8].copy_from_slice(&[0, 60, 1, 0, 42, 188, 12, 47]);
            for (i, b) in tile[8..].iter_mut().enumerate() {
                *b = (j * 31 + i * 97) as u8;
            }
        }
        let mut out = [vec![0.; 2 * P * rows], vec![0.; 2 * P * rows]];
        let mut times = [Vec::new(), Vec::new()];
        for i in 0..reps {
            for j in [i % 2, 1 - i % 2] {
                let run = if j == 0 {
                    kernel_rust::<true, P>
                } else {
                    kernel::<true, P>
                };
                let t = std::time::Instant::now();
                for (tile, dst) in w.chunks_exact(k * 88).zip(out[j].chunks_exact_mut(8 * P)) {
                    // SAFETY: feature checked, four rows per complete Q5 tile.
                    unsafe { run(&a, tile, dst, 2 * P, 0) }
                }
                times[j].push(t.elapsed().as_secs_f64() * 1e6);
                std::hint::black_box(&out[j]);
            }
        }
        for (x, y) in out[0].iter().zip(&out[1]) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
        if reps > 1 {
            println!(
                "Q5 rows={rows} us={:.2?}",
                times.map(|mut v| {
                    v.sort_by(f64::total_cmp);
                    v[reps / 2]
                })
            );
        }
    }
    #[cfg(nemo_q4_asm)]
    #[test]
    fn q5_matches_rust() {
        for k in [1, 3, 24, 96] {
            check_q5::<1>(k, 12, 1);
            check_q5::<2>(k, 12, 1);
            check_q5::<3>(k, 12, 1);
            check_q5::<4>(k, 12, 1);
        }
    }

    #[cfg(nemo_q4_asm)]
    #[test]
    #[ignore = "single-worker Q5 head"]
    fn bench_q5_pairs() {
        for rows in [3072, 262144] {
            check_q5::<4>(96, rows, 15);
        }
    }

    #[test]
    #[ignore = "native Oryon I8MM Q4 benchmark"]
    fn bench_i8mm_q4() {
        use std::{hint::black_box, time::Instant};
        if !std::arch::is_aarch64_feature_detected!("i8mm") {
            return;
        }
        // Reference Rust intrinsics kernel (copied formula from above) for true A/B comparison.
        #[target_feature(enable = "i8mm")]
        unsafe fn kernel_ref<const P: usize>(
            a: &[[Pair; P]],
            w: &[u8],
            out: &mut [f32],
            stride: usize,
            start: usize,
        ) {
            let mut sums = [[vdupq_n_f32(0.); 2]; P];
            for (block, t) in a.iter().zip(w.as_chunks::<72>().0) {
                let ws = vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(t.as_ptr().cast())));
                let dots = std::array::from_fn::<_, P, _>(|i| {
                    let bias = vcombine_s32(vld1_s32(block[i].bias.as_ptr()), vdup_n_s32(0));
                    vzip1q_s32(bias, bias)
                });
                let mut dots = dots.map(|v| [v, v]);
                for j in 0..2 {
                    let u = vld1q_u8(t[8 + 32 * j..].as_ptr());
                    let v = vld1q_u8(t[8 + 32 * j + 16..].as_ptr());
                    let mask = vdupq_n_u8(15);
                    let zip = |x, y| {
                        let a = vreinterpretq_s32_u8(x);
                        let b = vreinterpretq_s32_u8(y);
                        [
                            vreinterpretq_s8_s32(vzip1q_s32(a, b)),
                            vreinterpretq_s8_s32(vzip2q_s32(a, b)),
                        ]
                    };
                    let (low, high) = if P == 4 {
                        (
                            zip(vandq_u8(u, mask), vandq_u8(v, mask)),
                            zip(vshrq_n_u8::<4>(u), vshrq_n_u8::<4>(v)),
                        )
                    } else {
                        let packed = zip(u, v).map(|v| vreinterpretq_u8_s8(v));
                        (
                            packed.map(|v| vreinterpretq_s8_u8(vandq_u8(v, mask))),
                            packed.map(|v| vreinterpretq_s8_u8(vshrq_n_u8::<4>(v))),
                        )
                    };
                    for p in 0..P {
                        let x = vld1q_s8(block[p].x[j].as_ptr());
                        let y = vld1q_s8(block[p].x[j + 2].as_ptr());
                        for r in 0..2 {
                            dots[p][r] = mma(mma(dots[p][r], x, low[r]), y, high[r]);
                        }
                    }
                }
                for p in 0..P {
                    let [a, b] = dots[p].map(|x| vreinterpretq_s64_s32(x));
                    let d = [vzip1q_s64(a, b), vzip2q_s64(a, b)];
                    for (i, dot) in d.into_iter().enumerate() {
                        let f = vcvtq_f32_s32(vreinterpretq_s32_s64(dot));
                        sums[p][i] = vaddq_f32(
                            sums[p][i],
                            vmulq_f32(f, vmulq_n_f32(ws, block[p].scales[i])),
                        );
                    }
                }
            }
            for (i, v) in sums.into_iter().flatten().enumerate() {
                let mut lanes = [0.; 4];
                vst1q_f32(lanes.as_mut_ptr(), v);
                for (row, x) in out.chunks_mut(stride).zip(lanes) {
                    if let Some(y) = row.get_mut(start + i) {
                        *y = x;
                    }
                }
            }
        }
        let k = 96; // D=3072
        for rows in [3072usize, 9216usize] {
            let w = vec![0x55u8; rows * k * q4::BYTES];
            let x: Batch = (0..8)
                .map(|r| (0..k * 32).map(|j| ((r + j) as f32).cos()).collect())
                .collect();
            let shared = q8::Shared::new(&x);
            let blocks = shared.rotated();
            macro_rules! bench_p {
                ($p:literal) => {{
                    let b = 2 * $p;
                    let packed: Vec<[Pair; $p]> = (0..k).map(|j| std::array::from_fn(|p| {
                        let pair = [&blocks[2 * p * k + j], &blocks[(2 * p + 1) * k + j]];
                        Pair {
                            x: std::array::from_fn(|l| {
                                let mut arr = [0; 16];
                                arr[..8].copy_from_slice(&pair[0].values[l * 8..][..8]);
                                arr[8..].copy_from_slice(&pair[1].values[l * 8..][..8]);
                                arr
                            }),
                            scales: pair.map(|v| v.scale),
                            bias: pair.map(correction),
                        }
                    })).collect();
                    let size = k * q4::BYTES;
                    let mut flat = vec![0.0f32; rows * b];
                    // Interleaved 1T pure kernel A/B (eliminates Rayon & background load noise).
                    let mut r1 = Vec::new();
                    let mut a1 = Vec::new();
                    for _ in 0..7 {
                        let t = Instant::now();
                        for i in 0..rows / 4 {
                            unsafe { kernel_ref::<$p>(&packed, &w[i * 4 * size..][..4 * size], &mut flat[i * 4 * b..][..4 * b], b, 0) }
                        }
                        black_box(&flat);
                        r1.push(t.elapsed().as_secs_f64() * 1000.0);
                        let t = Instant::now();
                        for i in 0..rows / 4 {
                            unsafe { kernel::<false, $p>(&packed, &w[i * 4 * size..][..4 * size], &mut flat[i * 4 * b..][..4 * b], b, 0) }
                        }
                        black_box(&flat);
                        a1.push(t.elapsed().as_secs_f64() * 1000.0);
                    }
                    r1.sort_by(f64::total_cmp);
                    a1.sort_by(f64::total_cmp);
                    println!("Q4_HAD {rows}x3072 M={b} 1T: rust_i8mm={:.3} ms | asm_q4_i8mm={:.3} ms | speedup={:.3}x", r1[3], a1[3], r1[3] / a1[3]);
                }};
            }
            bench_p!(1);
            bench_p!(2);
            bench_p!(3);
            bench_p!(4);
        }
    }
}
