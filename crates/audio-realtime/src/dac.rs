//! Fish S2-Pro causal DAC. All tensors are time-major after loading.
//! Storage numbers are specific to the SHA-pinned PyTorch ZIP. Read only
//! uncompressed numeric arrays, never execute or deserialize data.pkl.
use int8_gemm::Packed;
use sched::Pool;
use std::{io, path::Path, sync::Mutex};
type Row = Vec<f32>;
const D: usize = 1024;
// One-token transformer projections use SDOT. Long convolution
// batches use the shared SMMLA kernel with a single scale per row.
enum Weight {
    Rows(Vec<i8>, Row),
    Tiles(Packed),
}
pub(crate) struct Dac(Vec<Row>, std::collections::HashMap<usize, Weight>);
#[derive(Default)]
pub(crate) struct State {
    history: std::collections::HashMap<usize, Row>,
    pos: usize,
}

// matrixmultiply dispatches to its 8x8 NEON microkernel on ARM64.
#[allow(unsafe_code)]
fn linear(pool: &Pool, x: &[f32], w: &[f32], k: usize) -> Row {
    let (m, n) = (x.len() / k, w.len() / k);
    assert_eq!(m * k, x.len());
    assert_eq!(n * k, w.len());
    let mut y = vec![0.; m * n];
    let run = |input: &[f32], out: &mut [f32]| {
        let rows = input.len() / k;
        assert_eq!(out.len(), rows * n);
        // SAFETY: contiguous [rows,k] and [n,k] with transposed RHS.
        // Output chunks are disjoint, exactly rows*n, and never alias inputs.
        unsafe {
            matrixmultiply::sgemm(
                rows,
                k,
                n,
                1.,
                input.as_ptr(),
                k as isize,
                1,
                w.as_ptr(),
                1,
                k as isize,
                0.,
                out.as_mut_ptr(),
                n as isize,
                1,
            )
        }
    };
    if m == 1 && k >= D {
        // The RVQ post-transformer sees a single frame. Avoid packing its
        // entire FP32 matrix for a one-row GEMM. Independent lane sums let
        // LLVM vectorize the inner loop without reassociating additions.
        assert!(k.is_multiple_of(16));
        let step = n.div_ceil(pool.nthreads());
        let parts: Vec<_> = y.chunks_mut(step).map(Mutex::new).collect();
        pool.run(|ctx| {
            if let Some(part) = parts.get(ctx.tid) {
                let mut dst = part.lock().unwrap();
                for (v, row) in dst.iter_mut().zip(w[ctx.tid * step * k..].chunks_exact(k)) {
                    let mut sums = [0.; 16];
                    for (a, b) in x.as_chunks::<16>().0.iter().zip(row.as_chunks::<16>().0) {
                        for lane in 0..16 {
                            sums[lane] += a[lane] * b[lane];
                        }
                    }
                    *v = sums.iter().sum();
                }
            }
        });
    } else if m < 32 || n < 8 {
        run(x, &mut y)
    } else {
        let step = m.div_ceil(pool.nthreads()).next_multiple_of(8);
        let parts: Vec<_> = y.chunks_mut(step * n).map(Mutex::new).collect();
        pool.run(|ctx| {
            if let Some(dst) = parts.get(ctx.tid) {
                let start = ctx.tid * step;
                run(
                    &x[start * k..m.min(start + step) * k],
                    &mut dst.lock().unwrap(),
                );
            }
        });
    }
    y
}

fn add(x: &mut [f32], bias: &[f32]) {
    for (a, b) in x.iter_mut().zip(bias.iter().cycle()) {
        *a += b;
    }
}
fn norm(x: &[f32], g: &[f32], center: bool) -> Row {
    let mean = if center {
        x.iter().sum::<f32>() / D as f32
    } else {
        0.
    };
    let var = x.iter().map(|a| (a - mean).powi(2)).sum::<f32>() / D as f32;
    let r = (var + if center { 1e-6 } else { 1e-5 }).sqrt().recip();
    x.iter().zip(g).map(|(a, b)| (a - mean) * r * b).collect()
}
fn snake(mut x: Row, a: &[f32]) -> Row {
    for (v, alpha) in x.iter_mut().zip(a.iter().cycle()) {
        *v += (*v * alpha).sin().powi(2) / (alpha + 1e-9);
    }
    x
}

impl Dac {
    pub(crate) fn open(root: &Path) -> io::Result<Self> {
        let data = crate::fish::pinned(
            &root.join("codec.pth"),
            1871099728,
            "74fc41c5a7151c6f350af8bd7e5d6e3accfcc7f3dfbfac23afd35af07052bb2f",
        )?;
        let u16at = |p| u16::from_le_bytes(data[p..p + 2].try_into().unwrap()) as usize;
        let u32at = |p| u32::from_le_bytes(data[p..p + 4].try_into().unwrap()) as usize;
        // Fixed digest above authenticates the central directory and shapes
        // before using any offsets. No variable model geometry is accepted.
        let mut p = u32at(data.len() - 6);
        let mut t = vec![Row::new(); 541];
        for _ in 0..u16at(data.len() - 12) {
            let name = &data[p + 46..p + 46 + u16at(p + 28)];
            if let Some(i) = std::str::from_utf8(name)
                .ok()
                .and_then(|n| n.split_once("/data/"))
                .and_then(|(_, id)| id.parse::<usize>().ok())
                .filter(|i| matches!(i,161..=227|250..=271|347|349..=540))
            {
                let h = u32at(p + 42);
                let start = h + 30 + u16at(h + 26) + u16at(h + 28);
                let bytes = &data[start..start + u32at(p + 24)];
                t[i] = if i == 347 {
                    bytes
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&b| f32::from_bits((u16::from_le_bytes(b) as u32) << 16))
                        .collect()
                } else {
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&b| f32::from_le_bytes(b))
                        .collect()
                };
            }
            p += 46 + u16at(p + 28) + u16at(p + 30) + u16at(p + 32);
        }
        drop(data);
        // Fold weight normalization across each output (input for transposed conv).
        for i in (161..=224)
            .step_by(7)
            .chain(std::iter::once(422))
            .chain((426..=538).step_by(4))
        {
            let g = std::mem::take(&mut t[i + 1]);
            let w = &mut t[i + 2];
            let stride = w.len() / g.len();
            for (row, gain) in w.chunks_exact_mut(stride).zip(g) {
                let scale = gain / row.iter().map(|x| x * x).sum::<f32>().sqrt();
                for x in row {
                    *x *= scale;
                }
            }
        }
        // Convert [in,out,k] -> [k,out,in] and [out,in,k] -> [out,k,in].
        for (i, k) in [(250, 2), (261, 2), (428, 16), (456, 16), (484, 8), (512, 4)] {
            let outputs = t[if i < 422 { i + 1 } else { i - 2 }].len();
            let w = &mut t[i];
            let inputs = w.len() / outputs / k;
            let mut packed = vec![0.; w.len()];
            for (j, v) in w.iter().enumerate() {
                let (input, output, tap) = (j / (outputs * k), j / k % outputs, j % k);
                packed[(tap * outputs + output) * inputs + input] = *v;
            }
            *w = packed;
        }
        for i in [424, 540]
            .into_iter()
            .chain((0..4).flat_map(|s| (0..3).map(move |j| 432 + 28 * s + 8 * j)))
        {
            let m = t[i - 2].len();
            let w = &mut t[i];
            let n = w.len() / m / 7;
            let mut packed = vec![0.; w.len()];
            for (j, v) in w.iter().enumerate() {
                packed[j / (7 * n) * 7 * n + j % 7 * n + j / 7 % n] = *v;
            }
            *w = packed;
        }
        Ok(Self(t, Default::default()))
    }

    pub(crate) fn accelerate(&mut self) {
        let widths = [426, 454, 482, 510].map(|i| self.0[i].len());
        let mut pack = |i: usize, k: usize, tiles: bool| {
            let w = std::mem::take(&mut self.0[i]);
            let n = w.len() / k;
            let weight = if tiles {
                assert!(n.is_multiple_of(8));
                Weight::Tiles(Packed::from_f32(&w, n, k, k))
            } else {
                let mut bytes = vec![0; w.len()];
                let scales = w
                    .chunks_exact(k)
                    .zip(bytes.chunks_exact_mut(k))
                    .map(|(x, q)| crate::s2::quantize(x, q))
                    .collect();
                Weight::Rows(bytes, scales)
            };
            self.1.insert(i, weight);
        };
        for i in (349..421).step_by(9) {
            for j in 0..5 {
                pack(i + j, if j == 4 { 3 * D } else { D }, false);
            }
        }
        for i in [250, 261] {
            pack(i, D, false);
            pack(i + 7, D, false);
            pack(i + 9, 4 * D, false);
        }
        pack(424, 7 * D, false);
        for (s, width) in widths.into_iter().enumerate() {
            pack(428 + s * 28, width * 2, s != 0);
            for j in 0..3 {
                let i = 432 + s * 28 + j * 8;
                pack(i, 7 * width, true);
                pack(i + 4, width, true);
            }
        }
    }
    fn project(&self, pool: &Pool, x: &[f32], i: usize, k: usize) -> Row {
        let Some(w) = self.1.get(&i) else {
            return linear(pool, x, &self.0[i], k);
        };
        assert!(x.len().is_multiple_of(k));
        let m = x.len() / k;
        match w {
            Weight::Rows(bytes, scales) => {
                let n = scales.len();
                assert_eq!(bytes.len(), n * k);
                let mut y = vec![0.; m * n];
                let mut q = vec![0; k];
                for (input, out) in x.chunks_exact(k).zip(y.chunks_exact_mut(n)) {
                    let scale = crate::s2::quantize(input, &mut q);
                    let step = n.div_ceil(pool.nthreads());
                    let parts: Vec<_> = out.chunks_mut(step).map(Mutex::new).collect();
                    pool.run(|ctx| {
                        if let Some(part) = parts.get(ctx.tid) {
                            let start = step * ctx.tid;
                            for (j, a) in part.lock().unwrap().iter_mut().enumerate() {
                                let r = start + j;
                                *a = crate::s2::dot(&q, &bytes[r * k..(r + 1) * k]) as f32
                                    * scale
                                    * scales[r];
                            }
                        }
                    });
                }
                y
            }
            Weight::Tiles(w) => {
                assert_eq!(k, w.k());
                assert!(m.is_multiple_of(8));
                let n = w.n();
                let mut y = vec![0.; m * n];
                let step = m.div_ceil(pool.nthreads()).next_multiple_of(8);
                let parts: Vec<_> = y.chunks_mut(step * n).map(Mutex::new).collect();
                pool.run(|ctx| {
                    if let Some(part) = parts.get(ctx.tid) {
                        let start = ctx.tid * step;
                        let end = m.min(start + step);
                        let a = Packed::from_f32(&x[start * k..end * k], end - start, k, k);
                        let mut dst = part.lock().unwrap();
                        for (g, out) in dst.chunks_exact_mut(8 * n).enumerate() {
                            int8_gemm::gemm_rows1(&a, w, g, 0..w.groups(), out, n);
                        }
                    }
                });
                y
            }
        }
    }

    fn post(&self, pool: &Pool, state: &mut State, mut x: Row) -> Row {
        let t = &self.0;
        for i in (349..421).step_by(9) {
            let mut qkv = self.project(pool, &norm(&x, &t[i + 6], false), i, D);
            for head in qkv[..2 * D].as_chunks_mut::<64>().0 {
                for (pair, cs) in head
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(t[347][state.pos * 64..].as_chunks::<2>().0)
                {
                    (pair[0], pair[1]) = (
                        pair[0] * cs[0] - pair[1] * cs[1],
                        pair[1] * cs[0] + pair[0] * cs[1],
                    );
                }
            }
            let history = state.history.entry(i).or_default();
            history.extend_from_slice(&qkv[D..]);
            let mut y = vec![0.; D];
            for h in (0..D).step_by(64) {
                let mut scores: Row = history
                    .as_chunks::<{ 2 * D }>()
                    .0
                    .iter()
                    .map(|kv| {
                        kv[h..h + 64]
                            .iter()
                            .zip(&qkv[h..])
                            .map(|(k, q)| k * q)
                            .sum::<f32>()
                            / 8.
                    })
                    .collect();
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                for a in &mut scores {
                    *a = (*a - max).exp();
                }
                let sum = scores.iter().sum::<f32>();
                for (kv, a) in history.as_chunks::<{ 2 * D }>().0.iter().zip(scores) {
                    for (v, b) in y[h..h + 64].iter_mut().zip(&kv[D + h..]) {
                        *v += a / sum * b;
                    }
                }
            }
            for ((a, v), g) in x
                .iter_mut()
                .zip(self.project(pool, &y, i + 1, D))
                .zip(&t[i + 7])
            {
                *a += v * g;
            }
            let z = norm(&x, &t[i + 5], false);
            let mut gate = self.project(pool, &z, i + 2, D);
            for (v, b) in gate.iter_mut().zip(self.project(pool, &z, i + 3, D)) {
                *v = *v / (1. + (-*v).exp()) * b;
            }
            for ((a, v), g) in x
                .iter_mut()
                .zip(self.project(pool, &gate, i + 4, 3 * D))
                .zip(&t[i + 8])
            {
                *a += v * g;
            }
        }
        state.pos += 1;
        norm(&x, &t[421], false)
    }
    fn upsample(&self, pool: &Pool, state: &mut State, x: &[f32], i: usize, stride: usize) -> Row {
        let t = &self.0;
        let residual = i >= 422;
        let bias = &t[if residual { i - 2 } else { i + 1 }];
        let width = bias.len();
        let k = if residual { 2 * width } else { width };
        let step = stride * width;
        let raw = self.project(pool, x, i, k);
        let mut y = if residual {
            let tail = state.history.entry(i).or_insert_with(|| vec![0.; step]);
            let mut y = Vec::with_capacity(raw.len() / 2);
            for row in raw.chunks_exact(step * 2) {
                y.extend(row.iter().zip(tail.iter()).map(|(a, b)| a + b));
                tail.copy_from_slice(&row[step..]);
            }
            y
        } else {
            raw
        };
        add(&mut y, bias);
        y
    }

    fn conv(&self, pool: &Pool, state: &mut State, x: &[f32], i: usize, dilation: usize) -> Row {
        let t = &self.0;
        let width = match self.1.get(&(i + 2)) {
            Some(Weight::Tiles(w)) => w.k() / 7,
            Some(Weight::Rows(w, _)) => w.len() / t[i].len() / 7,
            None => t[i + 2].len() / t[i].len() / 7,
        };
        let pad = 6 * dilation * width;
        let buf = state.history.entry(i).or_insert_with(|| vec![0.; pad]);
        buf.extend_from_slice(x);
        let mut cols = Vec::with_capacity(x.len() * 7);
        for start in (0..x.len()).step_by(width) {
            for j in 0..7 {
                let a = start + j * dilation * width;
                cols.extend_from_slice(&buf[a..a + width]);
            }
        }
        buf.copy_within(x.len().., 0);
        buf.truncate(pad);
        let mut y = self.project(pool, &cols, i + 2, 7 * width);
        add(&mut y, &t[i]);
        y
    }

    pub(crate) fn frame(&self, pool: &Pool, state: &mut State, codes: [usize; 10]) -> Row {
        let t = &self.0;
        let mut x = vec![0.; D];
        for (b, c) in codes
            .into_iter()
            .take(if self.1.is_empty() {
                10
            } else {
                crate::s2::Q4_BOOKS
            })
            .enumerate()
        {
            let i = 161 + 7 * b;
            let start = c.min(t[i + 3].len() / 8 - 1) * 8;
            let mut e = self.project(pool, &t[i + 3][start..start + 8], i + 2, 8);
            add(&mut e, &t[i]);
            add(&mut x, &e);
        }
        x = self.post(pool, state, x);
        for i in [250, 261] {
            x = self.upsample(pool, state, &x, i, 2);
            let buf = state
                .history
                .entry(i + 3)
                .or_insert_with(|| vec![0.; 6 * D]);
            buf.extend_from_slice(&x);
            for (r, row) in x.as_chunks_mut::<D>().0.iter_mut().enumerate() {
                let mut z = t[i + 4].clone();
                for (j, v) in z.iter_mut().enumerate() {
                    for l in 0..7 {
                        *v += buf[(r + l) * D + j] * t[i + 3][7 * j + l];
                    }
                }
                z = norm(&z, &t[i + 5], true);
                add(&mut z, &t[i + 6]);
                z = self.project(pool, &z, i + 7, D);
                add(&mut z, &t[i + 8]);
                for v in &mut z {
                    *v *= 0.5 * (1. + libm::erff(*v * std::f32::consts::FRAC_1_SQRT_2));
                }
                z = self.project(pool, &z, i + 9, 4 * D);
                add(&mut z, &t[i + 10]);
                for ((v, b), g) in row.iter_mut().zip(z).zip(&t[i + 2]) {
                    *v += b * g;
                }
            }
            buf.copy_within(x.len().., 0);
            buf.truncate(6 * D);
        }
        x = self.conv(pool, state, &x, 422, 1);
        for (s, stride) in [8, 8, 4, 2].into_iter().enumerate() {
            let i = 425 + s * 28;
            x = self.upsample(pool, state, &snake(x, &t[i]), i + 3, stride);
            for (j, dilation) in [1, 3, 9].into_iter().enumerate() {
                let a = i + 4 + j * 8;
                let z = self.conv(pool, state, &snake(x.clone(), &t[a]), a + 1, dilation);
                let mut y = self.project(pool, &snake(z, &t[a + 4]), a + 7, t[a + 5].len());
                add(&mut y, &t[a + 5]);
                add(&mut x, &y);
            }
        }
        self.conv(pool, state, &snake(x, &t[537]), 538, 1)
            .into_iter()
            .map(f32::tanh)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn packed_convolution() {
        #[cfg(not(target_os = "macos"))]
        if !std::arch::is_aarch64_feature_detected!("i8mm") {
            return;
        }
        let cpus = sched::online_allowed_cpus();
        let pool = Pool::new(&cpus[..cpus.len().min(3)], std::time::Duration::ZERO).unwrap();
        let w: Row = (0..16 * 64).map(|i| (i % 7) as f32 - 3.).collect();
        let x: Row = (0..40 * 64).map(|i| (i % 5) as f32 - 2.).collect();
        let expected = linear(&pool, &x, &w, 64);
        let dac = Dac(
            vec![vec![]],
            [(0, Weight::Tiles(Packed::from_f32(&w, 16, 64, 64)))].into(),
        );
        let actual = dac.project(&pool, &x, 0, 64);
        assert_eq!(actual.len(), expected.len());
        for (a, b) in actual.iter().zip(expected) {
            assert!((a - b).abs() < 0.3);
        }
    }
    #[test]
    fn split_matches_contiguous() {
        // Two-tap overlap and a dilated causal convolution across boundaries.
        let pool = Pool::new(
            &sched::online_allowed_cpus()[..1],
            std::time::Duration::ZERO,
        )
        .unwrap();
        let mut t = vec![vec![]; 429];
        t[426] = vec![0.25];
        t[428] = vec![1., 0., 0., 1., 2., 0., 0., 2.];
        t[422] = vec![0.];
        t[424] = vec![1.; 7];
        let dac = Dac(t, Default::default());
        let decode = |state: &mut State, x: &[f32]| {
            let up = dac.upsample(&pool, state, x, 428, 2);
            dac.conv(&pool, state, &up, 422, 3)
        };
        let x: Row = (0..48).map(|i| i as f32).collect();
        let all = decode(&mut State::default(), &x);
        let mut state = State::default();
        let split: Row = x
            .chunks(6)
            .flat_map(|part| decode(&mut state, part))
            .collect();
        assert_eq!(all, split);
        assert_eq!(&all[..3], &[0.25, 1.25, 2.25]);
    }

    #[test]
    #[ignore = "run the release test binary in a pinned Fish asset directory"]
    fn learned_split_matches_contiguous() {
        assert!(oxe_supervisor::memory::image_headroom().unwrap() >= 4 << 30);
        let dac = Dac::open(Path::new(".")).unwrap();
        let mut cpus = sched::online_allowed_cpus();
        cpus.truncate(8);
        let pool = Pool::new(&cpus, std::time::Duration::from_micros(200)).unwrap();
        let mut state = State::default();
        let mut pcm = dac.frame(&pool, &mut state, [0; 10]);
        pcm.extend(dac.frame(&pool, &mut state, [1; 10]));
        assert_eq!(pcm.len(), 4096);
        assert!(pcm.iter().all(|x| x.is_finite()));
        // Every 257th sample from independent contiguous FP32 NumPy inference.
        let reference = [
            0.00015776,
            0.00052967,
            -0.00035211,
            -0.00015383,
            0.00065630,
            -0.00232177,
            -0.00435196,
            -0.00360326,
            -0.00211388,
            -0.00175178,
            -0.03237839,
            0.0348729,
            0.03581075,
            -0.10540377,
            -0.03452245,
            0.03228602,
        ];
        let error = pcm
            .iter()
            .step_by(257)
            .zip(reference)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!("maximum sampled error {error}");
        assert!(error < 0.0001);
    }
}
