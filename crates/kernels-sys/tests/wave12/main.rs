// Cargo compares the installed dispatch with ggml. tests/wave12.sh
// independently compares all three trials with the frozen v0.6.0 shim.
#![cfg(target_arch = "aarch64")]
use std::time::Instant;

type Kernel = unsafe extern "C" fn(i32, *mut f32, *const u8, *const u8, i32);
#[cfg(not(test))]
unsafe extern "C" {
    fn oxe_vl_q4k_1lane(k: i32, out: *mut f32, w: *const u8, x: *const u8, n: i32);
    fn oxe_vl_q6k_1lane(k: i32, out: *mut f32, w: *const u8, x: *const u8, n: i32);
    fn oxe_vl_q80_1lane(k: i32, out: *mut f32, w: *const u8, x: *const u8, n: i32);
    fn trial_q4(k: i32, out: *mut f32, w: *const u8, x: *const u8, n: i32);
    fn trial_q6(k: i32, out: *mut f32, w: *const u8, x: *const u8, n: i32);
    fn trial_q8(k: i32, out: *mut f32, w: *const u8, x: *const u8, n: i32);
}

#[cfg(test)]
mod installed {
    pub use ffi::{
        oxe_vl_q4k_1lane as trial_q4, oxe_vl_q6k_1lane as trial_q6, oxe_vl_q80_1lane as trial_q8,
    };
    use kernels_sys::ffi;
    macro_rules! oracle {
        ($name:ident,$gemv:ident,$width:expr,$rows:expr) => {
            pub unsafe extern "C" fn $name(
                k: i32,
                out: *mut f32,
                w: *const u8,
                x: *const u8,
                n: i32,
            ) {
                let k = k / $width * $width;
                let n = n / $rows * $rows;
                // SAFETY: the harness supplies complete packed panels. Only
                // call ggml with positive dimensions rounded to its contract.
                if k == 0 {
                    unsafe { out.write_bytes(0, n as usize) }
                } else if n > 0 {
                    unsafe { ffi::$gemv(k, out, 0, w, x, 1, n) }
                }
            }
        };
    }
    oracle!(oxe_vl_q4k_1lane, ggml_gemv_q4_K_8x8_q8_K, 256, 8);
    oracle!(oxe_vl_q6k_1lane, ggml_gemv_q6_K_8x8_q8_K, 256, 8);
    oracle!(oxe_vl_q80_1lane, ggml_gemv_q8_0_4x8_q8_0, 32, 4);
}
#[cfg(test)]
use installed::*;

#[derive(Clone, Copy)]
struct Format {
    ty: usize,
    width: usize,
    rows: usize,
    record: usize,
    kernels: [Kernel; 2],
}

impl Format {
    fn run(self, k: usize, n: usize, pattern: usize, stream: Option<bool>) {
        let nb = k / self.width;
        let size = nb * self.record * (n / self.rows);
        let copies = if stream == Some(true) {
            (128usize << 20).div_ceil(size)
        } else {
            1
        };
        let mut seed = 123456789u32;
        let mut gen = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            match pattern {
                1 => 0x80,
                2 => 127,
                3 => 0,
                4 => 255,
                _ => seed as u8,
            }
        };
        let mut w = vec![0u8; (size * copies).max(16)];
        let act = if self.ty == 8 { 34 } else { 292 };
        let mut x = vec![0u8; (nb * act).max(16)];
        for v in w.iter_mut().chain(&mut x) {
            *v = gen();
        }
        let scales = [0x0001u16, 0x8000, 0x7bff, 0xfbff, 0x0400, 0, 0x3555, 0xbc00];
        for (i, b) in w.chunks_exact_mut(self.record).enumerate() {
            let count = if self.ty == 4 { 16 } else { self.rows };
            for (j, h) in b[..2 * count].as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let bits = if pattern == 0 {
                    0x2800 | u16::from(h[0])
                } else if pattern == 6 {
                    [0x7c00, 0xfc00, 0x7e21, 0x7c01][(i + j) % 4]
                } else {
                    scales[(i + j + pattern) % 8]
                };
                h.copy_from_slice(&bits.to_le_bytes());
            }
        }
        for (i, b) in x.chunks_exact_mut(act).enumerate() {
            if self.ty == 8 {
                b[..2].copy_from_slice(&scales[(i + pattern) % 8].to_le_bytes());
            } else {
                let d = [
                    0.03125f32,
                    1.0,
                    -1.0,
                    -0.0,
                    f32::MIN_POSITIVE,
                    f32::MAX,
                    1.0,
                ][pattern];
                b[..4].copy_from_slice(&d.to_le_bytes());
                for j in 0..16 {
                    let sum: i16 = b[4 + j * 16..20 + j * 16]
                        .iter()
                        .map(|&a| a as i8 as i16)
                        .sum();
                    b[260 + j * 2..262 + j * 2].copy_from_slice(&sum.to_le_bytes());
                }
            }
        }
        let mut out = [
            vec![f32::from_bits(0x7fc01234); n + 8],
            vec![f32::from_bits(0x7fc01234); n + 8],
        ];
        let call = |id: usize, weights: &[u8], dst: &mut [f32]| {
            // SAFETY: fixed small shapes, complete panel and block storage as
            // computed above. The output covers n rows plus trailing canaries.
            unsafe {
                (self.kernels[id])(
                    k as i32,
                    dst.as_mut_ptr(),
                    weights.as_ptr(),
                    x.as_ptr(),
                    n as i32,
                )
            }
        };
        for (id, dst) in out.iter_mut().enumerate() {
            call(id, &w, dst);
        }
        for (i, (&a, &b)) in out[0].iter().zip(&out[1]).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "Q{} {k}x{n} pattern {pattern} row {i} {a} vs {b}",
                self.ty
            );
            if i >= n / self.rows * self.rows {
                assert_eq!(b.to_bits(), 0x7fc01234);
            }
        }
        let Some(cold) = stream else { return };
        let reps = if cold {
            1
        } else {
            (32usize << 20).div_ceil(size)
        };
        let mut rates = [vec![], vec![]];
        for round in 0..10 {
            for id in [round % 2, 1 - round % 2] {
                let start = Instant::now();
                for _ in 0..reps {
                    for weights in w.chunks_exact(size) {
                        call(id, weights, &mut out[id]);
                    }
                }
                let gbps = (size * copies * reps) as f64 / start.elapsed().as_secs_f64() / 1e9;
                if round > 0 {
                    rates[id].push(gbps);
                }
            }
        }
        let [a, b] = rates.map(|mut r| {
            r.sort_by(f64::total_cmp);
            r[4]
        });
        println!(
            "Q{} {k} {n} {} {a:.3} {b:.3} {:.4}",
            self.ty,
            if cold { "stream" } else { "hot" },
            b / a
        );
    }
}
#[cfg(not(test))]
fn main() {
    decode_bitwise();
}

#[cfg_attr(test, test)]
fn decode_bitwise() {
    for fmt in [
        Format {
            ty: 4,
            width: 256,
            rows: 8,
            record: 1152,
            kernels: [oxe_vl_q4k_1lane, trial_q4],
        },
        Format {
            ty: 6,
            width: 256,
            rows: 8,
            record: 1680,
            kernels: [oxe_vl_q6k_1lane, trial_q6],
        },
        Format {
            ty: 8,
            width: 32,
            rows: 4,
            record: 136,
            kernels: [oxe_vl_q80_1lane, trial_q8],
        },
    ] {
        for nb in [
            0, 1, 2, 3, 4, 7, 8, 16, 31, 32, 33, 48, 49, 63, 64, 65, 127, 128, 129,
        ] {
            for n in [0, 1, 3, 4, 7, 8, 9, 12, 15, 16, 17, 24, 31, 32, 33, 67] {
                for p in 0..7 {
                    fmt.run(nb * fmt.width, n, p, None);
                }
            }
        }
        // A partial last block is ignored by these internal entry points.
        for k in [1, fmt.width - 1, fmt.width + 1, 3 * fmt.width - 1] {
            fmt.run(k, 3 * fmt.rows + 1, 0, None);
        }
        let shapes: &[(usize, usize)] = if fmt.ty == 8 {
            &[(2048, 512), (2048, 2048), (2048, 4096), (2048, 6144)]
        } else {
            &[
                (512, 2048),
                (2560, 2040),
                (2560, 2056),
                (2048, 256),
                (2048, 512),
                (2048, 1024),
                (2048, 2048),
                (2048, 4096),
                (2048, 4608),
                (2048, 8192),
                (4096, 2048),
            ]
        };
        for &(k, n) in shapes {
            for p in 0..7 {
                fmt.run(k, n, p, None);
            }
        }
        if !cfg!(test) && fmt.ty != 8 {
            for n in [40960, 73448, 128256] {
                fmt.run(2048, n, 0, None);
            }
        }
        println!("Q{} parity passed", fmt.ty);
        if !cfg!(test) && std::env::args().any(|x| x == "--bench") {
            for &(k, n) in shapes {
                for cold in [false, true] {
                    fmt.run(k, n, 0, Some(cold));
                }
            }
        }
    }
}
