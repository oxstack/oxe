// Standalone differential and bandwidth harness. See ../wave14.sh.
use std::time::Instant;
type Decode = unsafe extern "C" fn(i32, *mut f32, *const u8, *const u8, i32);
type Leaf = unsafe extern "C" fn(i32, *const *mut f32, *const u8, *const *const u8, i32, i32);
unsafe extern "C" {
    fn oxe_vl_gemv(
        t: i32,
        k: i32,
        y: *const *mut f32,
        w: *const u8,
        x: *const *const u8,
        m: i32,
        n: i32,
    ) -> i32;
    fn oxe_w14_q4(k: i32, y: *mut f32, w: *const u8, x: *const u8, n: i32);
    fn wide_oxe_w14_q4(
        k: i32,
        y: *const *mut f32,
        w: *const u8,
        x: *const *const u8,
        n: i32,
        m: i32,
    );
    fn oxe_w14_q5(k: i32, y: *mut f32, w: *const u8, x: *const u8, n: i32);
    fn wide_oxe_w14_q5(
        k: i32,
        y: *const *mut f32,
        w: *const u8,
        x: *const *const u8,
        n: i32,
        m: i32,
    );
    fn oxe_w14_q6(k: i32, y: *mut f32, w: *const u8, x: *const u8, n: i32);
    fn wide_oxe_w14_q6(
        k: i32,
        y: *const *mut f32,
        w: *const u8,
        x: *const *const u8,
        n: i32,
        m: i32,
    );
    fn oxe_w14_q80(k: i32, y: *mut f32, w: *const u8, x: *const u8, n: i32);
    fn wide_oxe_w14_q80_packed(
        k: i32,
        y: *const *mut f32,
        w: *const u8,
        x: *const *const u8,
        n: i32,
        scratch: *mut u8,
    );
    fn wide_oxe_w14_q80_pairs(
        k: i32,
        y: *const *mut f32,
        w: *const u8,
        x: *const *const u8,
        n: i32,
        m: i32,
    );
}
fn run(t: i32, k: usize, n: usize, pattern: usize, bench: bool) {
    let (decode, leaf, record, rows, width, act): (Decode, Leaf, usize, usize, usize, usize) =
        match t {
            4 => (oxe_w14_q4, wide_oxe_w14_q4, 1152, 8, 256, 292),
            5 => (oxe_w14_q5, wide_oxe_w14_q5, 1408, 8, 256, 292),
            6 => (oxe_w14_q6, wide_oxe_w14_q6, 1680, 8, 256, 292),
            _ => (oxe_w14_q80, wide_oxe_w14_q80_pairs, 136, 4, 32, 34),
        };
    let nb = k / width;
    let size = nb * record * (n / rows);
    let copies = if bench {
        (256usize << 20).div_ceil(size)
    } else {
        1
    };
    let mut w = vec![0u8; size * copies];
    let mut x = vec![0u8; nb * act * 8];
    let mut seed = 934575u32;
    for v in w.iter_mut().chain(&mut x) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        *v = match pattern {
            1 => 128,
            2 => 127,
            3 => 0,
            4 => 255,
            _ => seed as u8,
        };
    }
    let scales = [0x0001u16, 0x8000, 0x7bff, 0xfbff, 0x0400, 0, 0x3555, 0xbc00];
    for (i, b) in w.chunks_exact_mut(record).enumerate() {
        // Embed one panel per stress pattern at every full matrix size.
        // The rest of the matrix keeps independent random finite weights.
        let pattern = if !bench && n >= 2048 && i < 6 * nb {
            let p = i / nb + 1;
            if p <= 4 {
                b.fill([128, 127, 0, 255][p - 1]);
            }
            p
        } else {
            pattern
        };
        let count = if t <= 5 { 16 } else { rows };
        for (j, h) in b[..2 * count].chunks_exact_mut(2).enumerate() {
            let bits = match pattern {
                0 => 0x2800 | u16::from(h[0]),
                6 => [0x7c00, 0xfc00, 0x7e21, 0x7c01][(i + j) % 4],
                _ => scales[(i + j + pattern) % 8],
            };
            h.copy_from_slice(&bits.to_le_bytes());
        }
    }
    for (i, b) in x.chunks_exact_mut(act).enumerate() {
        if t == 80 {
            let d = if pattern == 0 {
                0x3000 | u16::from(b[0])
            } else {
                scales[(i + pattern) % 8]
            };
            b[..2].copy_from_slice(&d.to_le_bytes());
        } else {
            let d = [0.03125f32, 1., -1., -0., f32::MIN_POSITIVE, f32::MAX, 1.][pattern];
            b[..4].copy_from_slice(&d.to_le_bytes());
            for j in 0..16 {
                let sum: i16 = b[4 + 16 * j..20 + 16 * j]
                    .iter()
                    .map(|&a| a as i8 as i16)
                    .sum();
                b[260 + j * 2..262 + j * 2].copy_from_slice(&sum.to_le_bytes());
            }
        }
    }
    let acts: Vec<_> = x.chunks_exact(nb * act).map(|a| a.as_ptr()).collect();
    let guard = f32::from_bits(0x7fc01234);
    let mut out = vec![vec![guard; (n + 8) * 8]; 2];
    for m in 1..=8 {
        if bench && m > 1 && (n != 2048 || std::env::args().any(|a| a == "--decode")) {
            continue;
        }
        let call = |id: usize, idx: usize, dst: &mut [f32]| {
            let mut chunks = dst.chunks_exact_mut(n + 8);
            let y: [_; 8] = std::array::from_fn(|_| chunks.next().unwrap().as_mut_ptr());
            let weights = w[idx * size..].as_ptr();
            // SAFETY: fixed sizes, complete packed panels and blocks. Eight
            // separate output ranges, each with room for n rows and guards.
            unsafe {
                if id == 0 {
                    assert_eq!(
                        oxe_vl_gemv(t, k as i32, y.as_ptr(), weights, acts.as_ptr(), m, n as i32),
                        1
                    );
                } else if m == 1 {
                    decode(k as i32, y[0], weights, acts[0], n as i32);
                } else if t == 80 && m == 2 && k <= 4096 {
                    let mut scratch = std::mem::MaybeUninit::<[u128; 576]>::uninit();
                    wide_oxe_w14_q80_packed(
                        k as i32,
                        y.as_ptr(),
                        weights,
                        acts.as_ptr(),
                        n as i32,
                        scratch.as_mut_ptr().cast(),
                    );
                } else {
                    leaf(k as i32, y.as_ptr(), weights, acts.as_ptr(), n as i32, m);
                }
            }
        };
        for (id, dst) in out.iter_mut().enumerate() {
            dst.fill(guard);
            call(id, 0, dst);
        }
        for (i, (a, b)) in out[0].iter().zip(&out[1]).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "Q{t} K{k} N{n} M{m} pattern {pattern} index {i}"
            );
            if i % (n + 8) >= n / rows * rows || i / (n + 8) >= m as usize {
                assert_eq!(b.to_bits(), guard.to_bits());
            }
        }
        if !bench {
            continue;
        }
        for cold in [false, true] {
            if !cold && size > (10 << 20) {
                continue;
            }
            let panels = if cold {
                copies
            } else {
                (32usize << 20).div_ceil(size)
            };
            let mut times = [vec![], vec![]];
            for pass in 0..7 {
                for id in [pass % 2, 1 - pass % 2] {
                    let start = Instant::now();
                    for i in 0..panels {
                        call(id, if cold { i } else { 0 }, &mut out[id]);
                    }
                    times[id].push((panels * size) as f64 / start.elapsed().as_secs_f64() / 1e9);
                }
            }
            let [a, b] = times.map(|mut v| {
                v.sort_by(f64::total_cmp);
                v[3]
            });
            println!(
                "{t} {k} {n} {m} {cold} {a:.3} {b:.3} {:+.2}",
                100. * (b / a - 1.)
            );
        }
    }
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    for t in [4, 5, 6, 80] {
        if !args.iter().any(|s| s == "--bench" || s == "--decode") {
            // Odd block counts and partial row groups.
            for blocks in [1, 3, 9, 15] {
                run(t, blocks * if t == 80 { 32 } else { 256 }, 17, 0, false);
            }
        }
        for k in [2048, 2560, 3072, 4096] {
            if args.iter().any(|s| s == "--decode") {
                for n in [256, 512, 2048, 4096, 6144] {
                    run(t, k, n, 0, true);
                }
                if matches!(t, 4 | 6) && k == 2048 {
                    for n in [151936, 248320] {
                        run(t, k, n, 0, true);
                    }
                }
            } else if args.iter().any(|s| s == "--bench") {
                run(t, k, 2048, 0, true);
            } else {
                for n in [3, 9, 23, 65] {
                    for p in 0..7 {
                        run(t, k, n, p, false);
                    }
                }
                if !args.iter().any(|s| s == "--quick") {
                    for n in [2048, 4096, 6144, 151936, 248320] {
                        run(t, k, n, 0, false);
                    }
                }
                println!("Q{t} K{k} passed");
            }
        }
    }
}
