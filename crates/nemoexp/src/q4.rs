//! Four interleaved rows per tile. The first eight bytes hold BF16 scales,
//! followed by four vectors pairing columns i and i+16 in each byte.
use crate::{
    q8::{Block, Shared},
    Batch, Result,
};
use half::bf16;
use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "aarch64")]
mod i8mm;

// For each K=32 block, sum((q-8)*x) = sum(q*x) - 8*sum(x).
// At any point a lane's coefficient is -8 or q-8, hence |dot| <= 32*8*128.
fn correction(x: &Block) -> i32 {
    -8 * x.values.iter().map(|&v| i32::from(v)).sum::<i32>()
}

pub const BYTES: usize = 18;

pub fn pack_row(row: &mut [f32], dst: &mut [u8]) -> Result<()> {
    if row.is_empty() || !row.len().is_multiple_of(32) || dst.len() != row.len() / 32 * BYTES {
        return Err("partial Q4 row".into());
    }
    crate::rotation::rotate(row);
    for (x, b) in row
        .as_chunks::<32>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<BYTES>().0)
    {
        if !x.iter().all(|v| v.is_finite()) {
            return Err("nonfinite Q4 projection".into());
        }
        let peak = x
            .iter()
            .copied()
            .fold(0f32, |a, b| if b.abs() > a.abs() { b } else { a });
        let scale = bf16::from_f32(peak / -8.);
        b[..2].copy_from_slice(&scale.to_le_bytes());
        let d = scale.to_f32();
        let code = |v: f32| {
            if d == 0. {
                8
            } else {
                ((v / d).round_ties_even().clamp(-8., 7.) as i8 + 8) as u8
            }
        };
        for j in 0..16 {
            b[2 + j] = code(x[j]) | code(x[j + 16]) << 4;
        }
    }
    Ok(())
}

// Incomplete groups stay row-major, including on scalar-only hosts.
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
                    for i in 0..4 {
                        tile[8 + 16 * i + 4 * r..][..4].copy_from_slice(&src[2 + 4 * i..][..4]);
                    }
                }
            }
        },
    );
}

#[cfg(test)]
fn apply(input: &Shared<'_>, w: &[u8], rows: usize) -> Batch {
    project::<false>(input, w, rows, &mut Default::default())
}

// Keep the measured split-SDOT projections separate from the I8MM
// crossover for other shapes.
#[cfg(target_arch = "aarch64")]
fn split_sdot(rows: usize, blocks: usize) -> bool {
    cfg!(nemo_q4_asm) && matches!((rows, blocks), (768 | 3072 | 12288, 96) | (3072, 24))
}

pub fn project<const Q5: bool>(
    input: &Shared<'_>,
    w: &[u8],
    rows: usize,
    buffers: &mut crate::weights::Buffers,
) -> Batch {
    let Some(first) = input.rows.first() else {
        return vec![];
    };
    let k = first.len() / 32;
    #[cfg(target_arch = "aarch64")]
    // At width two, packing costs outweigh the gain for Q5 and small Q4
    // projections. Keep SDOT for narrow odd batches to avoid padding.
    if std::arch::is_aarch64_feature_detected!("i8mm") {
        match input.rows.len() {
            2 if !Q5 && rows > 4096 && !split_sdot(rows, k) => {
                return i8mm::run::<Q5, 1>(input.rotated(), k, w, rows, buffers)
            }
            4 => return i8mm::run::<Q5, 2>(input.rotated(), k, w, rows, buffers),
            5 if !Q5 => return i8mm::run::<Q5, 3>(input.rotated(), k, w, rows, buffers),
            6 => return i8mm::run::<Q5, 3>(input.rotated(), k, w, rows, buffers),
            7 if !Q5 => return i8mm::run::<Q5, 4>(input.rotated(), k, w, rows, buffers),
            8..=16 => return i8mm::run::<Q5, 4>(input.rotated(), k, w, rows, buffers),
            _ => {}
        }
    }
    if input.rows.len() > 8 {
        return crate::q8::panels(input.rotated(), k, rows, |x, row, dst| {
            Inputs(x).tile::<Q5>(w, row, dst, &[])
        });
    }
    input
        .rotated()
        .chunks(8 * k)
        .flat_map(|x| {
            macro_rules! run {
                ($b:literal) => {
                    Inputs::<$b>(std::array::from_fn(|i| &x[i * k..][..k]))
                        .multiply::<Q5>(w, rows, buffers)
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

pub(crate) struct Inputs<'a, const B: usize>(pub(crate) [&'a [Block]; B]);
impl<const B: usize> Inputs<'_, B> {
    fn scalar(&self, w: &[u8], row: usize) -> [f32; B] {
        let k = self.0[0].len();
        let base = row / 4 * 4 * k * BYTES;
        let tiled = w.len() - base >= 4 * k * BYTES;
        let mut sums = [0.; B];
        for j in 0..k {
            let (s, codes) = if tiled {
                let t = &w[base + j * 4 * BYTES..][..4 * BYTES];
                (
                    &t[2 * (row % 4)..],
                    std::array::from_fn::<_, 16, _>(|i| t[8 + i / 4 * 16 + row % 4 * 4 + i % 4]),
                )
            } else {
                let b = &w[(row * k + j) * BYTES..][..BYTES];
                (b, b[2..].try_into().unwrap())
            };
            let d = bf16::from_le_bytes([s[0], s[1]]).to_f32();
            for (sum, x) in sums.iter_mut().zip(self.0) {
                let mut dot = 0;
                for (i, &b) in codes.iter().enumerate() {
                    dot += (i32::from(b & 15) - 8) * i32::from(x[j].values[i])
                        + (i32::from(b >> 4) - 8) * i32::from(x[j].values[i + 16]);
                }
                *sum += dot as f32 * (d * x[j].scale);
            }
        }
        sums
    }
    fn multiply<const Q5: bool>(
        &self,
        w: &[u8],
        rows: usize,
        buffers: &mut crate::weights::Buffers,
    ) -> Batch {
        let mut flat = buffers.output(B, rows);
        // Only the small SDOT specializations use an activation correction.
        let bias: Vec<_> = if crate::q8::use_dotprod() && !Q5 && B <= 3 {
            (0..self.0[0].len())
                .map(|j| self.0.map(|x| correction(&x[j])))
                .collect()
        } else {
            vec![]
        };
        let out = flat.as_chunks_mut::<B>().0;
        crate::dispatch::chunks(out, 4, 4, |i, dst| self.tile::<Q5>(w, 4 * i, dst, &bias));
        buffers.finish(flat, B)
    }
    pub(crate) fn tile<const Q5: bool>(
        &self,
        w: &[u8],
        offset: usize,
        dst: &mut [[f32; B]],
        bias: &[[i32; B]],
    ) {
        #[cfg(not(target_arch = "aarch64"))]
        let _ = bias;
        #[cfg(target_arch = "aarch64")]
        let neon = crate::q8::use_dotprod();

        #[cfg(target_arch = "aarch64")]
        if neon && dst.len() == 4 {
            // SAFETY: dotprod detected and four complete rows available.
            unsafe {
                if Q5 {
                    crate::q5::sdot::<B, true>(self, w, offset, dst)
                } else {
                    self.sdot(w, offset, dst, bias)
                }
            };
            return;
        }
        for (j, row) in dst.iter_mut().enumerate() {
            *row = if Q5 {
                crate::q5::scalar(self, w, offset + j)
            } else {
                self.scalar(w, offset + j)
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "dotprod")]
    unsafe fn sdot(&self, w: &[u8], row: usize, dst: &mut [[f32; B]], bias: &[[i32; B]]) {
        use std::arch::aarch64::*;
        let mut sums = [vdupq_n_f32(0.); B];
        let k = self.0[0].len();
        let tiles = w[row * k * BYTES..][..4 * k * BYTES].as_chunks::<72>().0;
        // Check all activation lengths once, outside the K loop.
        let inputs = self.0.map(|x| &x[..tiles.len()]);
        #[cfg(nemo_q4_asm)]
        if matches!(B, 1 | 2)
            && bias.len() >= k
            && matches!(k, 24 | 96)
            && split_sdot(w.len() / (k * BYTES), k)
        {
            const { assert!(size_of::<Block>() == 36 && std::mem::offset_of!(Block, scale) == 32) };
            unsafe extern "C" {
                fn nemo_q4_b1(
                    w: *const u8,
                    x: *const Block,
                    bias: *const i32,
                    k: usize,
                    dst: *mut f32,
                );
                fn nemo_q4_b2(
                    w: *const u8,
                    x: *const Block,
                    bias: *const i32,
                    k: usize,
                    dst: *mut f32,
                    x2: *const Block,
                );
            }
            // SAFETY: dotprod and four output rows checked by tile. Slices
            // above cover k complete tiles and k repr(C) blocks per input.
            // Bias and output arrays are contiguous in token order.
            let w = tiles.as_ptr().cast();
            let bias = bias.as_ptr().cast();
            let out = dst.as_mut_ptr().cast();
            unsafe {
                if B == 1 {
                    nemo_q4_b1(w, inputs[0].as_ptr(), bias, k, out);
                } else {
                    nemo_q4_b2(w, inputs[0].as_ptr(), bias, k, out, inputs[1].as_ptr());
                }
            }
            return;
        }
        for (j, tile) in tiles.iter().enumerate() {
            // SAFETY: fixed 72-byte tile contains four unaligned BF16s
            // and four 16-byte vectors. Each activation has 32 bytes.
            let ws = vreinterpretq_f32_u32(vshll_n_u16::<16>(vld1_u16(tile.as_ptr().cast())));
            let packed = std::array::from_fn::<_, 4, _>(|i| vld1q_u8(tile[8 + 16 * i..].as_ptr()));
            // Direct tile callers can omit the bias.
            let corrected = B <= 3 && !bias.is_empty();
            let center = |v| {
                vreinterpretq_s8_u8(if corrected {
                    v
                } else {
                    vsubq_u8(v, vdupq_n_u8(8))
                })
            };
            let low = packed.map(|v| center(vandq_u8(v, vdupq_n_u8(15))));
            let high = packed.map(|v| center(vshrq_n_u8::<4>(v)));
            for (i, (sum, x)) in sums.iter_mut().zip(inputs).enumerate() {
                let block = &x[j];
                let a = vld1q_s8(block.values.as_ptr());
                let b = vld1q_s8(block.values[16..].as_ptr());
                // One integer chain avoids a second zero and a vector add.
                // Every partial sum is bounded by 32 * 8 * 128.
                let mut dot = vdupq_n_s32(if corrected { bias[j][i] } else { 0 });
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
}

// Reuse rotated inputs across sibling draft projections and retain the
// largest activation panel and transpose scratch across all five layers.
#[derive(Default)]
pub(crate) struct DraftPanels {
    tmp: crate::Row,
    blocks: Vec<Block>,
    flat: crate::Row,
    #[cfg(target_arch = "aarch64")]
    pairs: Vec<[i8mm::Pair; 4]>,
    #[cfg(target_arch = "aarch64")]
    two: Vec<[i8mm::Pair; 2]>,
    #[cfg(target_arch = "aarch64")]
    three: Vec<[i8mm::Pair; 3]>,
}
impl DraftPanels {
    pub fn prepare(&mut self, rows: &[crate::Row]) {
        self.blocks.clear();
        for row in rows {
            self.tmp.clone_from(row);
            crate::rotation::rotate(&mut self.tmp);
            self.blocks
                .extend(self.tmp.as_chunks::<32>().0.iter().map(Block::quant));
        }
    }

    pub fn project(&mut self, w: &[u8], rows: usize, out: &mut [crate::Row]) {
        let b = out.len();
        let k = w.len() / (BYTES * rows);
        let x = &self.blocks[..b * k];
        self.flat.resize(b * rows, 0.);
        #[cfg(target_arch = "x86_64")]
        if avx2::project(x, k, w, &mut self.flat) {
            return self.transpose(out);
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("i8mm") {
            match b {
                1..=4 => i8mm::project_into::<false, 2>(x, k, w, &mut self.flat, &mut self.two),
                5..=6 => i8mm::project_into::<false, 3>(x, k, w, &mut self.flat, &mut self.three),
                _ => i8mm::project_into::<false, 4>(x, k, w, &mut self.flat, &mut self.pairs),
            }
            return self.transpose(out);
        }
        if b <= 4 {
            let lanes = std::array::from_fn::<_, 4, _>(|i| &x[i.min(b - 1) * k..][..k]);
            self.flat
                .par_chunks_mut(4 * b)
                .enumerate()
                .for_each(|(i, dst)| {
                    let mut tile = [[0.; 4]; 4];
                    Inputs(lanes).tile::<false>(w, i * 4, &mut tile[..dst.len() / b], &[]);
                    for (row, src) in dst.chunks_mut(b).zip(tile) {
                        row.copy_from_slice(&src[..b]);
                    }
                });
        } else {
            crate::q8::panels_into(x, k, &mut self.flat, |x, row, dst| {
                Inputs(x).tile::<false>(w, row, dst, &[])
            });
        }
        self.transpose(out);
    }
    fn transpose(&self, out: &mut [crate::Row]) {
        let b = out.len();
        for (i, row) in out.iter_mut().enumerate() {
            row.clear();
            row.extend(self.flat[i..].iter().step_by(b).copied());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{mxfp4, q8};
    #[cfg(nemo_q4_asm)]
    #[test]
    fn split_sdot_bits() {
        for (rows, k) in [(768, 96), (3072, 24)] {
            let mut weights = vec![0; rows * k * BYTES];
            for (j, tile) in weights.as_chunks_mut::<72>().0.iter_mut().enumerate() {
                for (i, byte) in tile.iter_mut().enumerate() {
                    *byte = (j * 13 + i * 79) as u8;
                }
                for (i, bits) in [0x3f80u16, 0xbf80, 1, 0x8000].into_iter().enumerate() {
                    tile[2 * i..2 * i + 2].copy_from_slice(&bits.to_le_bytes());
                }
            }
            let blocks: Vec<_> = (0..2 * k)
                .map(|j| Block {
                    values: std::array::from_fn(|i| (j * 11 + i * 67) as i8),
                    scale: 0.003 * (j + 1) as f32,
                })
                .collect();
            let check = |x: &[Block], y: &[f32]| {
                for (r, v) in y.iter().enumerate() {
                    assert_eq!(v.to_bits(), Inputs([x]).scalar(&weights, r)[0].to_bits());
                }
            };
            let a = &blocks[..k];
            let b = &blocks[k..];
            let mut buffers = Default::default();
            check(
                a,
                &Inputs([a]).multiply::<false>(&weights, rows, &mut buffers)[0],
            );
            let y = Inputs([a, b]).multiply::<false>(&weights, rows, &mut buffers);
            check(a, &y[0]);
            check(b, &y[1]);
        }
    }

    #[test]
    fn packing_edges() {
        let mut bytes = [0; BYTES];
        assert!(pack_row(&mut [0.; 31], &mut bytes).is_err());
        assert!(pack_row(&mut [f32::NAN; 32], &mut bytes).is_err());
        pack_row(&mut [0.; 32], &mut bytes).unwrap();
        assert_eq!(&bytes[2..], &[0x88; 16]);
    }
    #[test]
    fn scalar_parity() {
        check_parity::<4>();
        check_parity::<96>();
    }

    fn check_parity<const K: usize>() {
        // Cover both width-two dispatch paths and incomplete row groups.
        let rows = if K == 4 { 4099 } else { 11 };
        let mut data = vec![0; rows * K * BYTES];
        for (j, b) in data.as_chunks_mut::<BYTES>().0.iter_mut().enumerate() {
            b[..2].copy_from_slice(&bf16::from_f32((j as f32 - 22.) / 31.).to_le_bytes());
            for (i, v) in b[2..].iter_mut().enumerate() {
                *v = (j * 17 + i * 31) as u8;
            }
        }
        data[2..18].fill(0xf0);
        data[20..36].fill(0x0f);
        // Exercise every nibble in both halves of a complete tile.
        for (i, byte) in data[38..54].iter_mut().enumerate() {
            *byte = (i as u8) * 17;
        }
        if K == 96 {
            // Signed zeros, smallest BF16 subnormals and opposite scales.
            for (row, bits) in [0u16, 0x8000, 1, 0x8001, 0x3f80, 0xbf80]
                .into_iter()
                .enumerate()
            {
                for block in data[row * K * BYTES..][..K * BYTES]
                    .as_chunks_mut::<BYTES>()
                    .0
                {
                    block[..2].copy_from_slice(&bits.to_le_bytes());
                }
            }
        }
        data[36..38].copy_from_slice(&0x3f80u16.to_le_bytes());
        let original = data.clone();
        interleave(&mut data, K * 32);
        let x: Batch = (0..16)
            .map(|r| (0..K * 32).map(|j| ((r * 37 + j) as f32).cos()).collect())
            .collect();
        for b in 1..=16 {
            let batch = x[..b].to_vec();
            let input = Shared::new(&batch);
            let y = apply(&input, &data, rows);
            let prefix = apply(&input, &data, 7);
            for (i, a) in input.rotated().chunks(K).enumerate() {
                for (r, row) in original.chunks(K * BYTES).enumerate() {
                    let expected = Inputs([a]).scalar(row, 0)[0].to_bits();
                    assert_eq!(y[i][r].to_bits(), expected, "K={K} B={b} input={i} row={r}");
                    if r < 7 {
                        assert_eq!(prefix[i][r].to_bits(), expected);
                    }
                }
            }
        }
    }

    const D: usize = 3072;
    struct Corpus {
        x: Batch,
        q: Vec<u8>,
        mx: Vec<u8>,
        packed: q8::Packed,
        src: Vec<u8>,
    }

    fn corpus(rows: usize) -> Corpus {
        let mut seed = 7u32;
        let mut row = || {
            (0..D)
                .map(|i| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let z = seed as i32 as f32 / 2147483648.;
                    bf16::from_f32(if i % 128 == 17 { 32. * z } else { z }).to_f32()
                })
                .collect::<Vec<_>>()
        };
        let x = vec![row()];
        let mut src = Vec::with_capacity(rows * D * 2);
        let mut q = vec![0; rows * D / 32 * BYTES];
        let mut mx = vec![0; rows * D / 32 * 17];
        for (a, b) in q.chunks_mut(D / 32 * BYTES).zip(mx.chunks_mut(D / 32 * 17)) {
            let mut w = row();
            src.extend(w.iter().flat_map(|v| bf16::from_f32(*v).to_le_bytes()));
            pack_row(&mut w, a).unwrap();
            mxfp4::pack_row(&w, b).unwrap();
        }
        interleave(&mut q, D);
        let packed = q8::pack(&src, D).unwrap();
        Corpus {
            x,
            q,
            mx,
            packed,
            src,
        }
    }

    #[test]
    fn outlier_mse() {
        let rows = 256;
        let Corpus {
            x,
            q,
            mx,
            packed,
            src,
        } = corpus(rows);
        let y8 = Shared::new(&x).apply(&packed, rows);
        let y4 = apply(&Shared::new(&x), &q, rows);
        let ym = mxfp4::Rotated::new(&x).apply(&mx, D / 32 * 17);
        let [q8_error, q4_error, mx_error] =
            [("Q8", y8), ("Q4_had", y4), ("MXFP4_had", ym)].map(|(name, y)| {
                let mse = src
                    .chunks(2 * D)
                    .zip(&y[0])
                    .map(|(w, &y)| {
                        let dot: f64 = w
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .zip(&x[0])
                            .map(|(&a, &b)| bf16::from_le_bytes(a).to_f64() * b as f64)
                            .sum();
                        (dot - y as f64).powi(2)
                    })
                    .sum::<f64>()
                    / rows as f64;
                assert!(mse.is_finite());
                println!("{name} outlier projection MSE {mse:.8}");
                mse
            });
        assert!(q8_error < q4_error && q4_error < mx_error);
    }
    #[test]
    #[ignore = "native dense benchmark"]
    fn bench_dense() {
        use std::{hint::black_box, time::Instant};
        println!("dotprod={}", crate::q8::use_dotprod());
        outlier_mse();
        for rows in [3072, 32768] {
            let Corpus {
                x,
                q,
                mx,
                packed: q8,
                ..
            } = corpus(rows);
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
                    measure("Q4_had", &|| apply(&Shared::new(&x), &q, rows));
                    measure("MXFP4_had", &|| {
                        mxfp4::Rotated::new(&x).apply(&mx, D / 32 * 17)
                    });
                });
            }
        }
    }
}
