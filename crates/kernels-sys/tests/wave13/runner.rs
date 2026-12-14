// Standalone differential test. Run tests/wave13.sh on Linux AArch64.
use std::time::Instant;

type Kernel = unsafe extern "C" fn(i32, *mut f32, *const u8, *const u8, i32);
unsafe extern "C" {
    fn oxe_vl_q4k_1lane(k: i32, out: *mut f32, w: *const u8, x: *const u8, n: i32);
    fn oxe_w13_q4_0(k: i32, out: *mut f32, w: *const u8, x: *const u8, n: i32);
    fn oxe_w13_q4_2(k: i32, out: *mut f32, w: *const u8, x: *const u8, n: i32);
    fn oxe_w13_q4_4(k: i32, out: *mut f32, w: *const u8, x: *const u8, n: i32);
    fn oxe_vl_q5k_1lane(k: i32, out: *mut f32, w: *const u8, x: *const u8, n: i32);
    fn oxe_w13_q5_0(k: i32, out: *mut f32, w: *const u8, x: *const u8, n: i32);
    fn oxe_w13_q5_2(k: i32, out: *mut f32, w: *const u8, x: *const u8, n: i32);
    fn oxe_w13_q5_4(k: i32, out: *mut f32, w: *const u8, x: *const u8, n: i32);
    fn oxe_vl_q6k_1lane(k: i32, out: *mut f32, w: *const u8, x: *const u8, n: i32);
    fn oxe_w13_q6_0(k: i32, out: *mut f32, w: *const u8, x: *const u8, n: i32);
    fn oxe_w13_q6_2(k: i32, out: *mut f32, w: *const u8, x: *const u8, n: i32);
    fn oxe_w13_q6_4(k: i32, out: *mut f32, w: *const u8, x: *const u8, n: i32);
}
#[derive(Clone, Copy)]
struct Format {
    ty: usize,
    record: usize,
    kernels: [Kernel; 4],
}

impl Format {
    fn run(self, k: usize, n: usize, pattern: usize, stream: Option<bool>) {
        let nb = k / 256;
        let size = nb * self.record * (n / 8);
        let copies = if stream == Some(true) {
            (256usize << 20).div_ceil(size)
        } else {
            1
        };
        let mut seed = 123456789u32;
        let mut next_byte = || {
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
        let len = (size * copies).max(16);
        // Align benchmark matrices. Also exercise naturally aligned blocks
        // beginning inside a cache line in the extreme-value cases.
        let mut weights = vec![0u8; len + 256];
        let offset = weights.as_ptr().align_offset(128) + 4 * pattern;
        let w = &mut weights[offset..offset + len];
        let act = 292;
        let mut x = vec![0u8; (nb * act).max(16)];
        for v in w.iter_mut().chain(&mut x) {
            *v = next_byte();
        }
        let scales = [0x0001u16, 0x8000, 0x7bff, 0xfbff, 0x0400, 0, 0x3555, 0xbc00];
        for (i, b) in w.chunks_exact_mut(self.record).enumerate() {
            let count = if self.ty != 6 { 16 } else { 8 };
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
        for b in x.chunks_exact_mut(act) {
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
        let mut out = std::array::from_fn::<_, 4, _>(|_| vec![f32::from_bits(0x7fc01234); n + 8]);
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
            call(id, w, dst);
        }
        for id in 1..4 {
            for (i, (&a, &b)) in out[0].iter().zip(&out[id]).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "Q{} {k}x{n} kernel {id} pattern {pattern} row {i} {a} vs {b}",
                    self.ty
                );
                if i >= n / 8 * 8 {
                    assert_eq!(b.to_bits(), 0x7fc01234);
                }
            }
        }
        let Some(cold) = stream else { return };
        let reps = if cold {
            1
        } else {
            (32usize << 20).div_ceil(size)
        };
        let mut rates = [[0.0; 9]; 4];
        for round in 0..10 {
            for slot in 0..4 {
                let id = (slot + round) % 4;
                let start = Instant::now();
                for _ in 0..reps {
                    for weights in w.chunks_exact(size) {
                        call(id, weights, &mut out[id]);
                    }
                }
                let gbps = (size * copies * reps) as f64 / start.elapsed().as_secs_f64() / 1e9;
                if round > 0 {
                    rates[id][round - 1] = gbps;
                }
            }
        }

        let [a, b, c, d] = rates.map(|mut r| {
            r.sort_by(f64::total_cmp);
            r[4]
        });
        println!(
            "Q{} {k} {n} {} {a:.3} {b:.3} {c:.3} {d:.3}",
            self.ty,
            if cold { "stream" } else { "hot" }
        );
    }
}
fn main() {
    let bench = std::env::args().any(|arg| arg == "--bench");
    if bench {
        println!("format K N mode release LDP LDNP2 LDNP4 (GB/s)");
    }
    for fmt in [
        Format {
            ty: 4,
            record: 1152,
            kernels: [oxe_vl_q4k_1lane, oxe_w13_q4_0, oxe_w13_q4_2, oxe_w13_q4_4],
        },
        Format {
            ty: 5,
            record: 1408,
            kernels: [oxe_vl_q5k_1lane, oxe_w13_q5_0, oxe_w13_q5_2, oxe_w13_q5_4],
        },
        Format {
            ty: 6,
            record: 1680,
            kernels: [oxe_vl_q6k_1lane, oxe_w13_q6_0, oxe_w13_q6_2, oxe_w13_q6_4],
        },
    ] {
        for k in [
            0, 1, 255, 256, 257, 512, 767, 768, 1024, 1792, 2048, 2560, 3072, 4096, 8192, 8448,
            16640,
        ] {
            for n in [0, 1, 3, 4, 7, 8, 9, 12, 15, 16, 17, 24, 31, 32, 33, 67] {
                for p in 0..7 {
                    fmt.run(k, n, p, None);
                }
            }
        }
        for k in [2048, 2560, 3072, 4096] {
            for n in [64, 256, 2048] {
                for pattern in 0..7 {
                    fmt.run(k, n, pattern, None);
                }
            }
            for n in [
                512, 1024, 2560, 3072, 4096, 4608, 6144, 8192, 8193, 40960, 73448, 128256,
            ] {
                fmt.run(k, n, 0, None);
            }
        }
        println!("Q{} parity passed", fmt.ty);
        if bench {
            for k in [2048, 2560, 3072, 4096] {
                for n in [64, 256, 2048] {
                    for cold in [false, true] {
                        fmt.run(k, n, 0, Some(cold));
                    }
                }
            }
        }
    }
}
