use super::*;

#[test]
fn gu7_matches_separate_projections() {
    if !minicpm5::expert_supported() {
        return;
    }
    let (k, n, ty) = (2048, 256, QType::Q4K);
    let mut rng = Rng::new(712);
    let mut pack = || {
        let source = random_rows(ty, n, k, &mut rng);
        let mut packed = vec![0; source.len()];
        repack(ty, &source, &mut packed, n, k);
        packed
    };
    let (gate, up) = (pack(), pack());
    let input: Vec<_> = (0..7)
        .flat_map(|_| random_act(ty.act(), k, &mut rng))
        .collect();
    let mut actual = vec![0x77; 7 * 9344];
    let mut expected = actual.clone();
    for (lane, a) in input.as_chunks::<2336>().0.iter().enumerate() {
        let mut g = [0.; 256];
        let mut u = g;
        let mut h = g;
        gemv(ty, k, &mut g, &gate, a);
        gemv(ty, k, &mut u, &up, a);
        draft::swiglu(&g, &u, &mut h);
        quantize_act(ActType::Q8K, &h, &mut expected[lane * 9344..][..292]);
    }
    let mut packed = [0.; 1280];
    let mut tmp = [0.; 1280];
    // SAFETY: seven complete rows and full 256-row panels, disjoint workspaces.
    unsafe {
        draft::gu7(
            gate.as_ptr(),
            up.as_ptr(),
            input.as_ptr(),
            actual.as_mut_ptr(),
            packed.as_mut_ptr(),
            tmp.as_mut_ptr(),
        )
    };
    for (i, (a, b)) in actual.iter().zip(&expected).enumerate() {
        assert_eq!(a, b, "byte {i}");
    }

    // Compact staging writes exactly seven adjacent blocks.
    let mut compact = [0x77; 7 * 292 + 4];
    // SAFETY: same input and scratch spans and seven complete output blocks.
    unsafe {
        draft::gu7_strided(
            gate.as_ptr(),
            up.as_ptr(),
            input.as_ptr(),
            compact.as_mut_ptr(),
            packed.as_mut_ptr(),
            tmp.as_mut_ptr(),
            292,
        );
    }
    for (lane, block) in compact[..7 * 292].as_chunks::<292>().0.iter().enumerate() {
        assert_eq!(block, &expected[lane * 9344..][..292], "lane {lane}");
    }
    assert_eq!(compact[7 * 292..], [0x77; 4]);
}

#[test]
fn sigmoid_error_and_half_strides() {
    let mut x: Vec<_> = (-200000..=200000).map(|i| i as f32 / 10000.).collect();
    x.extend([
        0.,
        -0.,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::from_bits(1),
        -f32::from_bits(1),
    ]);
    let mut y = vec![0.; x.len()];
    let mut fast = y.clone();
    ops::sigmoid(&x, &mut y);
    ops::fast_sigmoid(&x, &mut fast);
    let mut different = 0;
    let mut max = 0;
    for ((&v, &s), &f) in x.iter().zip(&y).zip(&fast) {
        let reference = 1. / (1. + (-v).exp());
        if reference.is_nan() {
            assert!(s.is_nan() && f.is_nan());
            continue;
        }
        assert_eq!(s.to_bits(), reference.to_bits());
        let delta = s.to_bits().abs_diff(f.to_bits());
        max = max.max(delta);
        different += usize::from(delta != 0);
    }
    eprintln!("sigmoid n={} different={different} max_ulp={max}", x.len());
    if cfg!(all(target_os = "linux", target_env = "gnu")) {
        assert_eq!(max, 0);
    } else {
        // Apple libm expf can differ by up to 4 ULP from fast_sigmoid's polynomial (strict sigmoid stays 0-ULP above).
        assert!(max <= 4, "max_ulp={max}");
    }
    let mut half = vec![0; x.len()];
    let mut expected = half.clone();
    f32_to_f16(&x, &mut expected);
    ops::fp32_to_fp16(&x, &mut half);
    assert_eq!(half, expected);
    for n in 0..=65 {
        let mut dst = [0xa55a; 65 * 5];
        // SAFETY: each addressed cell belongs to dst.
        unsafe { ops::half_strided(&x[..n], dst.as_mut_ptr(), 5) };
        for (i, &v) in dst.iter().enumerate() {
            assert_eq!(
                v,
                if i % 5 == 0 && i / 5 < n {
                    half[i / 5]
                } else {
                    0xa55a
                }
            );
        }
    }
}

#[test]
fn top64_order_and_ties() {
    let mut rng = Rng::new(773);
    let row: Vec<_> = (0..16409).map(|_| (rng.next_u64() % 509) as f32).collect();
    for ranges in [
        [2..23, 45..16409],
        [0..65, 70..79],
        [0..16384, 16384..16409],
        [3..9, 11..28],
    ] {
        let mut expected = [(u32::MAX, f32::NEG_INFINITY); 64];
        for (n, i) in ranges.clone().into_iter().flatten().enumerate() {
            let pos = if n < 64 {
                n
            } else {
                (0..64)
                    .min_by(|&a, &b| expected[a].1.total_cmp(&expected[b].1))
                    .unwrap()
            };
            if n < 64 || row[i] > expected[pos].1 {
                expected[pos] = (i as u32, row[i]);
            }
        }
        let mut actual = [(0, 0.); 64];
        assert!(draft::try_top64(&row, ranges, &mut actual));
        assert_eq!(actual, expected);
    }
}

#[test]
fn bidir_mixed_precision() {
    let mut rng = Rng::new(123);
    let mut max = 0;
    let mut mismatch = 0;
    for n in [0usize, 4, 128, 2048] {
        let mut x: Vec<_> = (0..n + 7).map(|_| rng.f32() * 20. - 10.).collect();
        x.push(f32::NEG_INFINITY);
        let scale = 0.37;
        let mx = x
            .iter()
            .map(|v| v * scale)
            .fold(f32::NEG_INFINITY, f32::max);
        let mut expected: Vec<_> = x.iter().map(|v| (v * scale - mx).exp()).collect();
        let inv = 1. / expected.iter().sum::<f32>();
        for v in &mut expected {
            *v *= inv;
        }
        let mut reference = vec![0; n];
        ops::fp32_to_fp16(&expected[..n], &mut reference);
        let mut half = vec![0; n];
        draft::bidir(&mut x, &mut half, scale);
        for (a, b) in half.iter().zip(reference) {
            mismatch += usize::from(*a != b);
            assert!(a.abs_diff(b) <= 1);
        }
        for (a, b) in x[n..].iter().zip(&expected[n..]) {
            max = max.max(a.to_bits().abs_diff(b.to_bits()));
        }
    }
    eprintln!("bidir half differences={mismatch} max float ULP={max}");
    if cfg!(all(target_os = "linux", target_env = "gnu")) {
        assert_eq!((max, mismatch), (0, 0));
    } else {
        assert!(max <= 4);
    }
}

#[test]
fn wide_column_tails() {
    let mut rng = Rng::new(855);
    for k in [128, 2048] {
        let mut a = vec![0; 28 * k];
        let x: Vec<_> = (0..a.len()).map(|_| rng.f32() - 0.5).collect();
        ops::fp32_to_fp16(&x, &mut a);
        for nx in 1..=7 {
            for ny in [1, 2, 3, 7, 14, 21] {
                let mut got = vec![42.; ny * 8];
                let mut expected = got.clone();
                for (dst, stride) in [(&mut got, 1), (&mut expected, 2)] {
                    let mut tmp = vec![42.; ny * 8 * stride];
                    // SAFETY: nx rows, ny complete columns and padded output.
                    unsafe {
                        ffi::oxe_dot_f16_tile_f32(
                            k as i32,
                            a.as_ptr(),
                            k as i64,
                            nx,
                            a[7 * k..].as_ptr(),
                            k as i64,
                            ny as i32,
                            tmp.as_mut_ptr(),
                            stride as i64,
                            (8 * stride) as i64,
                            std::ptr::null(),
                        )
                    };
                    for (v, &s) in dst.iter_mut().zip(tmp.iter().step_by(stride)) {
                        *v = s;
                    }
                }
                assert_eq!(got, expected);
            }
        }
    }
}

#[test]
#[ignore = "single-thread ARM64 timings"]
fn dspark_bench() {
    use std::hint::black_box;
    fn time(name: &str, reps: u32, mut f: impl FnMut()) {
        f();
        let mut runs = [0u128; 9];
        for t in &mut runs {
            let start = std::time::Instant::now();
            for _ in 0..reps {
                f();
            }
            *t = start.elapsed().as_nanos() / u128::from(reps);
        }
        runs.sort();
        eprintln!("{name} {} ns", runs[4]);
    }
    if !minicpm5::expert_supported() {
        return;
    }
    unsafe extern "C" {
        fn oxe_w6_merge(
            n: i32,
            x: *const f32,
            stride: i64,
            w: *const f32,
            g: *const f32,
            y: *mut f32,
            count: i32,
            inv: f32,
        );
        fn oxe_w6_pv_16(
            v: *const u8,
            stride: i64,
            p: *const f32,
            out: *mut f32,
            hd: i64,
            off: i64,
            n: i32,
        );
    }
    let mut rng = Rng::new(12345);
    let x: Vec<_> = (0..16384).map(|_| rng.f32() * 8. - 4.).collect();
    let mut y = vec![0.; 7 * 16384];
    let mut h = vec![0u16; 2048];
    let mut a = vec![0; 2048 * 128];
    for chunk in a.chunks_mut(16384) {
        ops::fp32_to_fp16(&x, chunk);
    }
    let mut scores = vec![0.; 2056];
    let mut top = [(0, 0.); 64];
    let mut tmp = vec![0.; 1280];
    let mut pack = vec![0.; 1280];
    let input: Vec<_> = (0..7)
        .flat_map(|_| random_act(ActType::Q8K, 2048, &mut rng))
        .collect();
    let mut out = vec![0; 7 * 9344];
    let gate = vec![0x21; 8192 * 1152];
    let up = vec![0x22; 8192 * 1152];
    let q2 = vec![0x25; 16384 * 672];
    let acts: Vec<_> = (0..7)
        .map(|_| random_act(ActType::Q8_0, 10240, &mut rng))
        .collect();
    let xp: Vec<_> = acts.iter().map(|a| a.as_ptr()).collect();
    let fc = vec![0x23; 2048 * 320 * 34];
    let yp: Vec<_> = y.chunks_mut(16384).map(|row| row.as_mut_ptr()).collect();
    // SAFETY: complete panels and rows for each shape, all outputs disjoint.
    unsafe {
        time("Q2_K 16384x2048 T7", 2, || {
            draft::q2_head(
                q2.as_ptr(),
                input.as_ptr(),
                y.as_mut_ptr(),
                16384,
                8,
                2048,
                7,
            )
        });
        time("wide 2048x128 T7", 40, || {
            ffi::oxe_dot_f16_tile_f32(
                128,
                a.as_ptr(),
                128,
                2048,
                a.as_ptr(),
                128,
                7,
                y.as_mut_ptr(),
                1,
                2048,
                std::ptr::null(),
            )
        });
        time("bidir 2048+7 including reset", 500, || {
            scores.copy_from_slice(&x[..2056]);
            scores[2055] = f32::NEG_INFINITY;
            draft::bidir(&mut scores, &mut h, 0.125);
        });
        time("Q8_0 2048x10240 T7", 3, || {
            assert!(gemv_q80_lanes_raw(10240, &yp, fc.as_ptr(), &xp, 2048))
        });
        time("GU 8192x2048 T7", 2, || {
            for i in 0..32 {
                draft::gu7(
                    gate.as_ptr().add(i * 256 * 1152),
                    up.as_ptr().add(i * 256 * 1152),
                    input.as_ptr(),
                    out.as_mut_ptr().add(i * 292),
                    pack.as_mut_ptr(),
                    tmp.as_mut_ptr(),
                );
            }
        });
        time("top64 16384", 300, || {
            assert!(draft::try_top64(&x, [0..16384, 0..0], black_box(&mut top)))
        });
        time("half 2048", 10000, || ops::fp32_to_fp16(&x[..2048], &mut h));
        time("strided half 128", 10000, || {
            ops::half_strided(&x[..128], h.as_mut_ptr(), 16)
        });
        time("merge 16x64 chunks", 10000, || {
            oxe_w6_merge(
                64,
                x.as_ptr(),
                128,
                x.as_ptr(),
                x.as_ptr(),
                y.as_mut_ptr(),
                16,
                0.5,
            )
        });
        time("PV16 128x256", 100, || {
            for d in (0..128).step_by(4) {
                oxe_w6_pv_16(
                    gate.as_ptr().add(d / 32 * 34),
                    136,
                    x.as_ptr(),
                    y.as_mut_ptr().add(d),
                    128,
                    (2 + d % 32) as i64,
                    256,
                );
            }
        });
        time("fast sigmoid 2048", 1000, || {
            ops::fast_sigmoid(&x[..2048], &mut y)
        });
        time("strict sigmoid 2048", 1000, || {
            ops::sigmoid(&x[..2048], &mut y)
        });
    }
}
