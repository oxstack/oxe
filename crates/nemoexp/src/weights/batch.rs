#[cfg(any(
    test,
    nemo_batch_asm,
    all(
        target_arch = "aarch64",
        target_endian = "little",
        any(target_os = "linux", target_os = "macos")
    )
))]
use super::Kind;
use super::{Matrix, Row};

impl Matrix {
    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        any(target_os = "linux", target_os = "macos")
    ))]
    pub(super) fn half_rows_eligible(&self, x: &[Row], out: &[f32]) -> bool {
        let k = self.cols;
        self.kind == Kind::Half
            && x.len() == 1
            && x[0].len() == k
            && k != 0
            && k.is_multiple_of(8)
            && !out.is_empty()
            && out.len().is_multiple_of(4)
    }

    #[cfg(nemo_batch_asm)]
    pub(super) fn half_rows(&self, x: &[Row], out: &mut [f32]) -> bool {
        use rayon::prelude::*;
        unsafe extern "C" {
            fn nemo_half_rows(w: *const u8, x: *const f32, groups: usize, y: *mut f32);
        }
        if !self.half_rows_eligible(x, out) {
            return false;
        }
        let k = self.cols;
        let stride = k.checked_mul(8).expect("four F16 rows");
        let weights = &self.data[..(out.len() / 4).checked_mul(stride).expect("F16 projection")];
        let min = if out.len() <= 72 { out.len() / 4 } else { 4 };
        out.par_chunks_mut(4)
            .with_min_len(min)
            .zip(weights.par_chunks(stride))
            .all(|(y, w)| {
                // SAFETY: four complete contiguous rows of k halves, k input floats,
                // and four exclusive outputs. A NaN reruns the original projection.
                unsafe { nemo_half_rows(w.as_ptr(), x[0].as_ptr(), k / 8, y.as_mut_ptr()) };
                !y.iter().any(|v| v.is_nan())
            })
    }

    pub(super) fn batch_row(&self, i: usize, w: &mut [f32], x: &[Row], y: &mut [f32]) {
        #[cfg(nemo_batch_asm)]
        if w.len() == self.cols
            && y.len() >= x.len()
            && x.len() >= 4
            && x.len()
                .is_multiple_of(if self.kind == Kind::Fp8 { 4 } else { 8 })
            && x.chunks(8)
                .zip(y.chunks_mut(8))
                .all(|(lanes, dst)| self.try_batch(i, lanes, dst))
        {
            return;
        }
        self.native_row(i, w, x, y);
    }

    #[cfg(nemo_batch_asm)]
    fn try_batch(&self, i: usize, x: &[Row], y: &mut [f32]) -> bool {
        unsafe extern "C" {
            fn nemo_batch_fp8_4(
                w: *const u8,
                scales: *const u8,
                x: *const *const f32,
                blocks: usize,
                out: *mut f32,
            );
            fn nemo_batch_fp8_8(
                w: *const u8,
                scales: *const u8,
                x: *const *const f32,
                blocks: usize,
                out: *mut f32,
            );
            fn nemo_batch_f16_8(
                w: *const u8,
                scales: *const u8,
                x: *const *const f32,
                blocks: usize,
                out: *mut f32,
            );
            fn nemo_batch_bf16_8(
                w: *const u8,
                scales: *const u8,
                x: *const *const f32,
                blocks: usize,
                out: *mut f32,
            );
        }
        type Kernel =
            unsafe extern "C" fn(*const u8, *const u8, *const *const f32, usize, *mut f32);
        let (kernel, block, bytes): (Kernel, usize, usize) = match (self.kind, x.len()) {
            (Kind::Fp8, 4) => (nemo_batch_fp8_4, 32, 1),
            (Kind::Fp8, 8) => (nemo_batch_fp8_8, 32, 1),
            (Kind::Half, 8) => (nemo_batch_f16_8, 8, 2),
            (Kind::Bfloat, 8) => (nemo_batch_bf16_8, 8, 2),
            _ => return false,
        };
        let k = self.cols;
        if k == 0 || !k.is_multiple_of(block) || y.len() < x.len() || x.iter().any(|v| v.len() != k)
        {
            return false;
        }
        let stride = k.checked_mul(bytes).expect("batch row stride");
        let row = &self.data[i.checked_mul(stride).expect("batch row offset")..][..stride];
        let scales = if self.kind == Kind::Fp8 {
            self.scales[i * (k / 32)..][..k / 32].as_ptr()
        } else {
            std::ptr::null()
        };
        let mut ptrs = [std::ptr::null(); 8];
        for (p, v) in ptrs.iter_mut().zip(x) {
            *p = v.as_ptr();
        }
        let out = &mut y[..x.len()];
        // SAFETY: each nonempty row covers k/block whole groups and each
        // input has k floats. Only FP8 reads scales, one per group. The
        // selected entry writes exactly x.len() disjoint output floats.
        unsafe {
            kernel(
                row.as_ptr(),
                scales,
                ptrs.as_ptr(),
                k / block,
                out.as_mut_ptr(),
            )
        };
        // Preserve the original handling of exceptional NaN payloads.
        !out.iter().any(|v| v.is_nan())
    }
}

#[cfg(test)]
fn fixture(kind: Kind, k: usize) -> (Matrix, Vec<Row>) {
    let mut seed = 1234u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let mut m = super::bench_decay(6, k);
    m.kind = kind;
    if kind == Kind::Fp8 {
        m.data = (0..6 * k)
            .map(|j| {
                let u = (next() >> 24) as u8;
                match j / k {
                    0 | 1 => {
                        if u & 127 == 127 {
                            u - 1
                        } else {
                            u
                        }
                    }
                    2 => [0, 128, 1, 129, 7, 8, 126, 254][j % 8],
                    3 => j as u8,
                    _ => u,
                }
            })
            .collect();
        m.scales = (0..6 * k / 32)
            .map(|i| {
                if i < 2 * k / 32 {
                    119 + (next() % 16) as u8
                } else {
                    [0, 1, 127, 254, 255][i % 5]
                }
            })
            .collect();
    } else {
        for (i, b) in m.data.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let u = match i / k {
                0 | 1 => (next() as u16 & 0x83ff) | 0x3800,
                2 => [0, 1, 0x8000, 0x8001, 0x7bff, 0x400, 0x80, 0x3c00][i % 8],
                _ => next() as u16,
            };
            *b = u.to_le_bytes();
        }
    }
    let x = (0..24)
        .map(|_| (0..k).map(|_| next() as i32 as f32 * 1e-9).collect())
        .collect();
    (m, x)
}
#[test]
fn batch_bits() {
    for k in [32, 96, 512, 3072] {
        for kind in [Kind::Fp8, Kind::Half, Kind::Bfloat] {
            let (m, mut x) = fixture(kind, k);
            let mut w = vec![0.; k];
            if kind == Kind::Half {
                let mut h = super::bench_decay(8, k);
                h.kind = Kind::Half;
                for (i, b) in h.data.chunks_exact_mut(k * 2).enumerate() {
                    let start = i % 3 * 2 * k;
                    b.copy_from_slice(&m.data[start..start + 2 * k]);
                }
                for exceptional in [false, true] {
                    if exceptional {
                        h.data[..2].copy_from_slice(&0x7e11u16.to_le_bytes());
                    }
                    let got = h.apply(&vec![x[0].clone()]);
                    for (r, &v) in got[0].iter().enumerate() {
                        h.row(r, &mut w);
                        assert_eq!(v.to_bits(), Matrix::native_dot(&w, &x[0]).to_bits());
                    }
                }
            }
            for r in 0..6 {
                if r == 5 {
                    x[1][3] = f32::NAN;
                    x[5][7] = f32::INFINITY;
                }
                m.row(r, &mut w);
                if kind == Kind::Fp8 {
                    for (j, v) in w.iter_mut().enumerate() {
                        *v =
                            crate::fp8_e4m3::dequant(m.data[r * k + j], m.scales[(r * k + j) / 32]);
                    }
                }
                let want: Vec<_> = x
                    .iter()
                    .map(|v| Matrix::native_dot(&w, v).to_bits())
                    .collect();
                for n in [3, 4, 8, 16, 24] {
                    let mut y = [-1.; 25];
                    m.batch_row(r, &mut w, &x[..n], &mut y);
                    assert_eq!(y.map(f32::to_bits)[..n], want[..n]);
                    assert_eq!(y[n], -1.);
                }
            }
        }
    }
}
#[test]
#[ignore = "pin to one core and run optimized"]
fn measure_batch() {
    use std::{hint::black_box, time::Instant};
    for (kind, n) in [
        (Kind::Fp8, 4),
        (Kind::Fp8, 8),
        (Kind::Half, 8),
        (Kind::Bfloat, 8),
    ] {
        let (m, x) = fixture(kind, 3072);
        let mut w = vec![0.; 3072];
        let mut y = [0.; 8];
        let mut times = [Vec::with_capacity(21), Vec::with_capacity(21)];
        for i in 0..21 {
            for j in [i % 2, 1 - i % 2] {
                let start = Instant::now();
                for r in 0..512 {
                    let run = if j == 0 {
                        Matrix::native_row
                    } else {
                        Matrix::batch_row
                    };
                    run(black_box(&m), r % 2, &mut w, &x[..n], black_box(&mut y));
                    black_box(&y);
                }
                times[j].push(start.elapsed().as_secs_f64() * 1e9 / 512.);
            }
        }
        for t in &mut times {
            t.sort_by(f64::total_cmp);
        }
        let kind = match kind {
            Kind::Fp8 => "fp8",
            Kind::Half => "f16",
            _ => "bf16",
        };
        eprintln!("{kind} M{n} {:.1} -> {:.1} ns", times[0][10], times[1][10]);
    }
}
