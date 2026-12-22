use oxn::bf16::{Mode, Plan, Shape};

fn data(n: usize, seed: u32) -> Vec<u16> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            ((state as u16) & 0x807f) | (((state >> 16) % 9 + 116) as u16) << 7
        })
        .collect()
}
fn activations(n: usize) -> Vec<f32> {
    data(n, 12345)
        .into_iter()
        .map(|v| f32::from_bits(u32::from(v) << 16) * 1.012345)
        .collect()
}
fn dot(a: &[f32], b: &[u16]) -> f32 {
    let f = |x: u16| f32::from_bits(u32::from(x) << 16);
    a.iter().zip(b).fold(0., |s, (&x, &y)| s + x * f(y))
}
macro_rules! parity {
    ($device:expr) => {{
        let (m, k, n) = (64, 256, 96);
        let mut x = activations(m * k);
        let w = data(n * k, 54321);
        let mut plan = Plan::new($device, Shape { m, k, n }, &w).unwrap();
        let mut out = vec![0.; m * n];
        for mode in [Mode::Hmx, Mode::QFloat, Mode::Exact] {
            if mode == Mode::Exact {
                x[0] = f32::from_bits(1);
            }
            let stats = plan.run(&x, &mut out, mode).unwrap();
            eprintln!("{mode:?} {stats:?}");
            assert!(stats.replayed <= n);
            for (i, &v) in out.iter().enumerate() {
                let expected = dot(&x[i / n * k..][..k], &w[i % n * k..][..k]);
                if mode == Mode::Exact {
                    assert_eq!(v.to_bits(), expected.to_bits(), "{i}: {v} vs {expected}");
                } else {
                    assert!(
                        (expected - v).abs() <= if mode == Mode::Hmx { 0.0002 } else { 0.000001 },
                        "{mode:?} {i}: {v} vs {expected}"
                    );
                }
            }
        }
    }};
}
#[test]
fn emulator() {
    let mut d = oxn::emu::Emu::new(8 << 20, 1);
    assert!(Plan::new(
        &mut d,
        Shape {
            m: usize::MAX,
            k: 128,
            n: 128
        },
        &[]
    )
    .is_err());
    parity!(&mut d);
}
#[cfg(feature = "device")]
#[test]
#[ignore = "requires Hexagon v73"]
fn live_parity() {
    let mut d = oxn::device::Device::open(1).unwrap();
    parity!(&mut d);
}
#[cfg(feature = "device")]
#[test]
#[ignore = "requires Hexagon v73"]
fn live_hc() {
    let mut d = oxn::device::Device::open(1).unwrap();
    for (m, k, n) in [
        (256, 2048, 8192),
        (256, 8192, 256),
        (1024, 2048, 8192),
        (2048, 2048, 8192),
    ] {
        let x = activations(m * k);
        let w = data(n * k, 54321);
        let mut plan = Plan::new(&mut d, Shape { m, k, n }, &w).unwrap();
        let mut out = vec![0.; m * n];
        let mut times = [0; 5];
        let mut walls = [0; 5];
        for (t, wall) in times.iter_mut().zip(&mut walls) {
            let start = std::time::Instant::now();
            *t = plan.run(&x, &mut out, Mode::Hmx).unwrap().us;
            *wall = start.elapsed().as_micros();
        }
        times.sort();
        walls.sort();
        eprintln!("HMX wall {} us", walls[2]);
        eprintln!(
            "{m}x{k}x{n} HMX {} us, {:.3} us/token",
            times[2],
            times[2] as f64 / m as f64
        );
        assert!(out.iter().all(|x| x.is_finite()));
        #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
        {
            let expected = cpu::bench(&x, &w, Shape { m, k, n });
            let max = expected
                .iter()
                .zip(&out)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
            eprintln!("HMX full output max error {max}");
            assert!(max < 0.002);
        }
        for i in (0..m * n).step_by(1543) {
            let expected = dot(&x[i / n * k..][..k], &w[i % n * k..][..k]);
            assert!(
                (out[i] - expected).abs() < 0.002,
                "{i} {} vs {expected}",
                out[i]
            );
        }
    }
}

// Link the same ordered 8x8 microkernel used by the Qwen CPU path.
#[cfg(all(feature = "device", target_arch = "aarch64", target_os = "linux"))]
mod cpu {
    core::arch::global_asm!(include_str!("../../qwen4exp/src/fitq_engine/fitq_bf16.S"));
    unsafe extern "C" {
        fn fitq_bf16_ordered(
            w: *const u16,
            x: *const f32,
            out: *mut f32,
            k: usize,
            stride: usize,
            t: usize,
        );
    }
    pub(super) fn bench(x: &[f32], w: &[u16], s: super::Shape) -> Vec<f32> {
        let super::Shape { m, k, n } = s;
        assert_eq!((m % 64, k % 32, n % 8), (0, 0, 0));
        assert!(k > 0 && m > 0 && n > 0);
        assert_eq!((x.len(), w.len()), (m * k, n * k));
        let mut panels = vec![0u16; n * k];
        for c in 0..n {
            for i in 0..k {
                panels[(c / 8 * k + i) * 8 + c % 8] = w[c * k + i];
            }
        }
        let mut out = vec![0.; m * n];
        let mut times = [0; 3];
        for elapsed in &mut times {
            let start = std::time::Instant::now();
            std::thread::scope(|scope| {
                for (a, y) in x
                    .chunks_exact(m / 8 * k)
                    .zip(out.chunks_exact_mut(m / 8 * n))
                {
                    let weights = &panels;
                    scope.spawn(move || {
                        for (src, dst) in a.chunks_exact(k * 8).zip(y.chunks_exact_mut(n * 8)) {
                            for (c, panel) in weights.chunks_exact(k * 8).enumerate() {
                                // SAFETY: complete K-by-8 panels, eight K-wide input
                                // rows, and eight output rows with stride N floats.
                                unsafe {
                                    fitq_bf16_ordered(
                                        panel.as_ptr(),
                                        src.as_ptr(),
                                        dst[c * 8..].as_mut_ptr(),
                                        k,
                                        n * 4,
                                        8,
                                    )
                                };
                            }
                        }
                    });
                }
            });
            *elapsed = start.elapsed().as_micros();
        }
        times.sort();
        eprintln!("CPU eight workers {} us", times[1]);
        out
    }
}

#[cfg(all(feature = "device", target_arch = "aarch64", target_os = "linux"))]
#[test]
#[ignore = "full ordered projection sweep on Hexagon v73"]
fn live_ordered_hc() {
    let mut d = oxn::device::Device::open(1).unwrap();
    for (m, k, n) in [
        (256, 2048, 8192),
        (256, 8192, 256),
        (1024, 2048, 8192),
        (2048, 2048, 8192),
    ] {
        let x = activations(m * k);
        let w = data(n * k, 54321);
        let expected = cpu::bench(&x, &w, Shape { m, k, n });
        // Bound the duration of individual synchronous calls for HVX-only modes.
        let mut plan = Plan::new(&mut d, Shape { m: 32, k, n }, &w).unwrap();
        let mut y = vec![0.; 32 * n];
        for mode in [Mode::Exact, Mode::QFloat] {
            let (mut us, mut replayed, mut mismatches, mut rows, mut peak) = (0u64, 0, 0, 0, 0f32);
            for (a, b) in x.chunks_exact(32 * k).zip(expected.chunks_exact(32 * n)) {
                let stats = plan.run(a, &mut y, mode).unwrap();
                us += u64::from(stats.us);
                replayed += stats.replayed;
                for (got, want) in y.chunks_exact(n).zip(b.chunks_exact(n)) {
                    let mut equal = true;
                    for (&v, &e) in got.iter().zip(want) {
                        assert!(v.is_finite());
                        peak = peak.max((v - e).abs());
                        if v.to_bits() != e.to_bits() {
                            equal = false;
                            mismatches += 1;
                        }
                    }
                    rows += usize::from(equal);
                }
            }
            eprintln!("{m}x{k}x{n} {mode:?} {us} us, {mismatches} mismatches, {rows}/{m} exact rows, {replayed} replayed lanes, peak {peak}");
            if mode == Mode::Exact {
                assert_eq!((mismatches, replayed), (0, 0));
            } else {
                assert!(peak < 1e-4);
            }
        }
    }
}

#[test]
fn chunk16_ordering_counterexample() {
    // Each 16-product chunk fits exactly in f64 for these bounded exponents.
    // Rounding once per chunk changes ordered FP32, even before half staging.
    let x = activations(256 * 2048);
    let w = data(32 * 2048, 54321);
    let equal = x
        .as_chunks::<2048>()
        .0
        .iter()
        .filter(|row| {
            w.as_chunks::<2048>().0.iter().all(|col| {
                let chunked = row
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .zip(col.as_chunks::<16>().0.iter())
                    .fold(0f32, |sum, (a, b)| {
                        let exact = a.iter().zip(b).fold(f64::from(sum), |s, (&x, &w)| {
                            s + f64::from(x) * f64::from(f32::from_bits(u32::from(w) << 16))
                        });
                        exact as f32
                    });
                chunked.to_bits() == dot(*row, col).to_bits()
            })
        })
        .count();
    eprintln!("chunk16 ordered rows {equal}/256");
    assert!(equal < 256);
}
