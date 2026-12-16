#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() {}
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() {
    use oxe_ane::{
        f16,
        macos::{ImageCache, ImageKey, Precision, Resident},
    };
    use std::time::Instant;
    extern "C" {
        fn baseline(
            m: i32,
            k: i32,
            count: i32,
            w: *const *const f16,
            x: *const f32,
            r: *mut f32,
            y: *mut f32,
            setup: *mut f64,
        ) -> f64;
        fn resources(values: *mut i64);
    }
    fn stats() -> [i64; 3] {
        let mut v = [0; 3];
        // SAFETY: resources writes three i64s synchronously.
        unsafe { resources(v.as_mut_ptr()) }
        v
    }
    println!("m,k,count,mode,setup_ms,first_ms,warm_ms,speedup,max_abs,rel_l2,cosine,peak_bytes,ports,fds");
    for k in [4096, 4608] {
        let mut seed = 1234567u32;
        let mut random = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32 / 8388608.) - 1.
        };
        let n = 12288;
        let weights: Vec<Vec<_>> = (0..3)
            .map(|i| {
                let a = if i == 2 { n } else { k };
                let scale = (3. / a as f32).sqrt();
                (0..k * n)
                    .map(|j| f16::from_f32(random() * scale * (0.5 + ((j / a) % 16) as f32 / 16.)))
                    .collect()
            })
            .collect();
        let data: Vec<_> = (0..1024 * k).map(|_| random()).collect();
        for m in [256, 512, 1024] {
            let x = &data[..m * k];
            for count in [1, 3] {
                let w: Vec<_> = weights[..count].iter().map(Vec::as_slice).collect();
                let ptrs: Vec<_> = w.iter().map(|v| v.as_ptr()).collect();
                let mut reference = vec![0.; m * if count == 1 { n } else { k }];
                let mut y = reference.clone();
                let mut setup = [0.; 2];
                // SAFETY: fixed shapes, count pointers to K*N FP16 values, M*K floats in,
                // M*N (single) or M*K (FFN) disjoint outputs. No pointers escape.
                let metal = unsafe {
                    baseline(
                        m as i32,
                        k as i32,
                        count as i32,
                        ptrs.as_ptr(),
                        x.as_ptr(),
                        reference.as_mut_ptr(),
                        y.as_mut_ptr(),
                        setup.as_mut_ptr(),
                    )
                };
                let report = |mode: &str, setup: f64, first: f64, ms: f64, y: &[f32]| {
                    let (mut peak, mut err, mut a, mut b, mut dot) = (0f64, 0., 0., 0., 0.);
                    for (&v, &r) in y.iter().zip(&reference) {
                        let (v, r) = (v as f64, r as f64);
                        assert!(v.is_finite() && r.is_finite());
                        peak = peak.max((v - r).abs());
                        err += (v - r).powi(2);
                        a += v * v;
                        b += r * r;
                        dot += v * r;
                    }
                    let [rss, ports, fds] = stats();
                    println!("{m},{k},{count},{mode},{setup:.3},{first:.3},{ms:.3},{:.4},{peak:.7},{:.7},{:.9},{rss},{ports},{fds}",metal/ms,(err/b).sqrt(),dot/(a*b).sqrt());
                };
                report("Metal", setup[0], setup[1], metal, &y);
                for p in [Precision::W8, Precision::Channel8, Precision::Palette4] {
                    let key = ImageKey {
                        weights: [0; 32],
                        m,
                        k,
                        ffn: count == 3,
                        precision: p,
                    };
                    let mut cache = ImageCache::default();
                    let start = Instant::now();
                    cache
                        .get(key, || Resident::image(m, k, &w, p).ok())
                        .expect("placement");
                    let cold = start.elapsed().as_secs_f64() * 1000.;
                    let mut times = vec![];
                    let mut first = 0.;
                    for i in 0..9 {
                        let start = Instant::now();
                        cache
                            .get(key, || panic!("miss"))
                            .unwrap()
                            .run(x, &mut y)
                            .unwrap();
                        if i == 0 {
                            first = start.elapsed().as_secs_f64() * 1000.;
                        }
                        if i >= 2 {
                            times.push(start.elapsed().as_secs_f64() * 1000.);
                        }
                    }
                    times.sort_by(f64::total_cmp);
                    report(&format!("{p:?}"), cold, first, times[3], &y);
                }
            }
        }
        if k == 4096 {
            let mut gate = Resident::image(256, k, &[&weights[0]], Precision::Channel8).unwrap();
            let mut down = Resident::image_down(256, k, &weights[2], Precision::Channel8).unwrap();
            let x = &data[..256 * k];
            let mut hidden = vec![0.; 256 * n];
            let mut expected = vec![0.; x.len()];
            let mut y = expected.clone();
            gate.run(x, &mut hidden).unwrap();
            down.run(&hidden, &mut expected).unwrap();
            gate.run_pair(&mut down, x, &mut y).unwrap();
            assert_eq!(y, expected);
            eprintln!("paired projections match separate readback");
        } else {
            stress(&weights[0][..4096 * n], &data[..256 * 4096]);
        }
    }

    fn stress(single: &[f16], x: &[f32]) {
        let mut y = vec![0.; 256 * 12288];
        for cycle in 0..5 {
            let mut cache = ImageCache::default();
            let key = |i| ImageKey {
                weights: [i; 32],
                m: 256,
                k: 4096,
                ffn: false,
                precision: Precision::Channel8,
            };
            for i in 0..6 {
                if i == 4 {
                    cache.get(key(0), || panic!("unexpected eviction")).unwrap();
                }
                cache
                    .get(key(i), || {
                        Resident::image(256, 4096, &[single], Precision::Channel8).ok()
                    })
                    .unwrap();
                for _ in 0..8 {
                    cache
                        .get(key(i), || panic!("miss"))
                        .unwrap()
                        .run(x, &mut y)
                        .unwrap();
                }
            }
            // Touching 0 before the fifth insertion protects it. 1 and 2 lose.
            for i in [0, 3, 4, 5] {
                cache.get(key(i), || panic!("wrong LRU order")).unwrap();
            }
            assert!(cache.get(key(1), || None).is_none());
            assert!(cache.get(key(2), || None).is_none());
            drop(cache);
            std::thread::sleep(std::time::Duration::from_millis(250));
            eprintln!("drop {cycle} {:?}", stats());
        }
    }
}
