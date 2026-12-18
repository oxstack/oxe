#![cfg(all(target_arch = "aarch64", any(target_os = "linux", target_os = "macos")))]
use kernels_sys::{ffi, fused, ops, wave5::*};
use std::{hint::black_box, time::Instant};
fn data(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (i as f32 * 0.319 + 0.21).sin() * 2.3)
        .collect()
}
fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}
fn measure(name: &str, a: impl FnMut(), b: impl FnMut()) {
    timed(name, 500, a, b)
}
fn timed(name: &str, reps: usize, mut a: impl FnMut(), mut b: impl FnMut()) {
    // An assembly-off build can time the same fixtures independently.
    let enabled = fused::enabled();
    let mut times = [[0.; 2]; 9];
    for (j, pair) in times.iter_mut().enumerate() {
        for i in [j % 2, 1 - j % 2] {
            if i == 1 && !enabled {
                continue;
            }
            let f: &mut dyn FnMut() = if i == 0 { &mut a } else { &mut b };
            let t = Instant::now();
            for _ in 0..reps {
                f()
            }
            pair[i] = t.elapsed().as_secs_f64() * 1e9 / reps as f64;
        }
    }
    let [a, b] = [0, 1].map(|i| {
        let mut t = times.map(|pair| pair[i]);
        t.sort_by(f64::total_cmp);
        t[4]
    });
    if enabled {
        println!("{name} {a:.1} -> {b:.1} ns {:.3}x", a / b);
    } else {
        println!("{name} reference {a:.1} ns");
    }
}
fn recurrent(n: usize, bench: bool, record: &mut Vec<u8>) {
    let input = data(n * 4);
    let weights = data(n * 16);
    let norm = data(n);
    let z = data(n);
    let old = data(n * n);
    let mut history = data(n * 12);
    let mut mixed = vec![0.; 4 * n];
    let mut state = old.clone();
    let mut out = vec![0.; n];
    let (mut h, mut m, mut s, mut y) = (history.clone(), mixed.clone(), state.clone(), out.clone());
    let mut tmp = vec![0.; n * 4];
    let mut delta = vec![0.; n];
    let mut attn = vec![0.; n];
    let mut reference =
        |h: &mut [f32], m: &mut [f32], s: &mut [f32], y: &mut [f32], reuse: bool, from: bool| {
            let start = if reuse { 3 * n } else { 0 };
            let end = if reuse { 4 * n } else { 3 * n };
            // SAFETY: four history rows per head with three saved taps and four coefficients per channel.
            unsafe {
                ffi::oxe_ssm_conv_step_f32(
                    h[3 * start..].as_mut_ptr(),
                    input[start..].as_ptr(),
                    weights[4 * start..].as_ptr(),
                    (end - start) as i32,
                    4,
                    m[start..].as_mut_ptr(),
                )
            };
            ops::silu(&m[start..end], &mut tmp[start..end]);
            m[start..end].copy_from_slice(&tmp[start..end]);
            if !reuse {
                ops::gdn_l2_norm(&mut m[..n], 1e-5);
                ops::gdn_l2_norm(&mut m[n..2 * n], 1e-5);
            }
            let src = if from { old.as_ptr() } else { s.as_ptr() };
            // SAFETY: one square state, three full vectors and two disjoint scratch vectors.
            unsafe {
                ffi::oxe_gated_delta_net_step_f32_x4_from(
                    s.as_mut_ptr(),
                    src,
                    m.as_ptr(),
                    m[n..].as_ptr(),
                    m[end - n..].as_ptr(),
                    -0.3,
                    0.02,
                    n as i64,
                    delta.as_mut_ptr(),
                    attn.as_mut_ptr(),
                )
            }
            if !fused::gdn_gate(&attn, &norm, &z, y, 1e-5) {
                ops::rms_norm_mul(&attn, &norm, y, 1e-5);
                ops::silu(&z, &mut tmp[..n]);
                for i in 0..n {
                    y[i] *= tmp[i]
                }
            }
        };
    let mega = |history: &mut [f32],
                mixed: &mut [f32],
                dst: &mut [f32],
                out: &mut [f32],
                reuse: bool,
                from: bool| {
        let (qh, rest) = history.split_at_mut(3 * n);
        let (kh, rest) = rest.split_at_mut(3 * n);
        let vh = if reuse {
            &mut rest[3 * n..]
        } else {
            &mut rest[..3 * n]
        };
        assert!(GdnHead {
            history: [qh, kh, vh],
            input: &input,
            weights: &weights,
            mixed,
            offsets: [0, n, if reuse { 3 * n } else { 2 * n }],
            reuse_qk: reuse,
            dst,
            src: from.then_some(&old),
            norm: &norm,
            z: &z,
            out
        }
        .run(-0.3, 0.02, 1e-5));
    };
    for i in 0..8 {
        reference(&mut h, &mut m, &mut s, &mut y, i % 2 == 1, i % 3 == 0);
        record.extend(
            h.iter()
                .chain(&m)
                .chain(&s)
                .chain(&y)
                .flat_map(|v| v.to_le_bytes()),
        );
        if !fused::enabled() {
            continue;
        }
        mega(
            &mut history,
            &mut mixed,
            &mut state,
            &mut out,
            i % 2 == 1,
            i % 3 == 0,
        );
        assert_eq!(bits(&history), bits(&h));
        assert_eq!(bits(&mixed), bits(&m));
        assert_eq!(bits(&state), bits(&s));
        assert_eq!(bits(&out), bits(&y));
    }
    if bench {
        measure(
            &format!("GDN {n}"),
            || reference(&mut h, &mut m, &mut s, black_box(&mut y), false, false),
            || {
                mega(
                    &mut history,
                    &mut mixed,
                    &mut state,
                    black_box(&mut out),
                    false,
                    false,
                )
            },
        );
    }
}
#[test]
fn gdn_parity() {
    if fused::enabled() {
        for n in [16, 64, 128, 256] {
            recurrent(n, false, &mut vec![])
        }
    }
}
#[test]
#[ignore]
fn speed() {
    for n in [64, 128] {
        recurrent(n, true, &mut vec![])
    }
}

use kernels_sys::{quantize_act, ActType};
fn staging(n: usize, t: usize, bench: bool, record: &mut Vec<u8>) {
    let w = data(n);
    let x = data(n * t);
    let a = data(n * t);
    let bytes = ActType::Q8K.bytes(n);
    let mut q = vec![0; bytes * t];
    let mut reference = q.clone();
    let mut tile = [0.; 256];
    let mut tmp = vec![0.; n];
    let mut input = x.clone();
    let mut original = x.clone();
    let mut old_tile = tile;
    let old = |x: &mut [f32], q: &mut [u8], tile: &mut [f32; 256], add: bool| {
        if add {
            for (v, b) in x.iter_mut().zip(&a) {
                *v += b;
            }
        }
        let mut i = 0;
        while fused::enabled() && i + 4 <= t {
            let mut dst = q[i * bytes..].chunks_exact_mut(bytes);
            assert!(fused::lanes(
                std::array::from_fn(|j| &x[(i + j) * n..(i + j + 1) * n]),
                &w,
                std::array::from_fn(|_| dst.next().unwrap()),
                tile,
                1e-5
            ));
            i += 4;
        }
        for j in i..t {
            ops::rms_norm_mul_q8k(&x[j * n..(j + 1) * n], &w, &mut q[j * bytes..], tile, 1e-5)
        }
    };
    let new = |x: &mut [f32], q: &mut [u8], tile: &mut [f32; 256], add: bool| {
        let mut xs = x.chunks_exact_mut(n);
        let mut qs = q.chunks_exact_mut(bytes);
        let mut lane = |i: usize| Lane {
            x: xs.next().unwrap_or_default(),
            add: (i < t && add).then(|| &a[i * n..(i + 1) * n]),
            packed: qs.next().unwrap_or_default(),
        };
        // Include the engine's descriptor setup at each width.
        let (mut one, mut four, mut eight, mut wide);
        let rows: &mut [_] = match t {
            1 => {
                one = [lane(0)];
                &mut one
            }
            2..=4 => {
                four = std::array::from_fn::<_, 4, _>(lane);
                &mut four[..t]
            }
            5..=8 => {
                eight = std::array::from_fn::<_, 8, _>(lane);
                &mut eight[..t]
            }
            _ => {
                wide = std::array::from_fn::<_, 16, _>(lane);
                &mut wide[..t]
            }
        };
        assert!(norm(rows, &w, tile, [w.as_ptr() as usize; 3], 1e-5));
    };
    for add in [false, true] {
        old(&mut original, &mut reference, &mut old_tile, add);
        record.extend_from_slice(&reference);
        if fused::enabled() {
            new(&mut input, &mut q, &mut tile, add);
            assert_eq!(bits(&input), bits(&original));
            assert_eq!(q, reference);
        }
        if bench {
            measure(
                &format!("norm {n} T={t} add={add}"),
                || old(&mut original, &mut reference, &mut old_tile, add),
                || new(&mut input, &mut q, &mut tile, add),
            );
        }
    }
    ops::swiglu(&x[..n], &w, &mut tmp);
    quantize_act(ActType::Q8K, &tmp, &mut reference[..bytes]);
    record.extend_from_slice(&reference[..bytes]);
    if fused::enabled() {
        assert!(gate(&x[..n], &w, &mut q, &mut tile));
        assert_eq!(&q[..bytes], &reference[..bytes]);
    }
    if bench && t == 1 && fused::enabled() {
        measure(
            &format!("gate {n} W4"),
            || {
                assert!(fused::gate(
                    &x[..n],
                    &w,
                    &mut reference,
                    &mut old_tile,
                    false
                ))
            },
            || assert!(gate(&x[..n], &w, &mut q, &mut tile)),
        );
    }
    if bench && t == 1 {
        measure(
            &format!("gate {n} separate"),
            || {
                ops::swiglu(&x[..n], &w, &mut tmp);
                quantize_act(ActType::Q8K, &tmp, &mut reference[..bytes])
            },
            || assert!(gate(&x[..n], &w, &mut q, &mut tile)),
        );
    }
}
#[test]
fn staging_parity() {
    if fused::enabled() {
        for n in [256, 768, 2048] {
            for t in 1..=16 {
                staging(n, t, false, &mut vec![])
            }
        }
    }
}
#[test]
#[ignore]
fn staging_speed() {
    for n in [256, 512] {
        staging(n, 1, true, &mut vec![])
    }
    for t in 1..=16 {
        staging(2048, t, true, &mut vec![])
    }
}

fn streaming(q6: bool, pattern: u8, rows: usize, bench: bool, record: &mut Vec<u8>) {
    streaming_at(q6, pattern, rows, bench, record, 2048)
}
fn streaming_at(q6: bool, pattern: u8, rows: usize, bench: bool, record: &mut Vec<u8>, k: usize) {
    use gguf::{
        oxe2::{Archive, Source},
        GgmlType,
    };
    use kernels_sys::{repack, QType};
    let ty = if q6 { QType::Q6K } else { QType::Q4K };
    let id = if q6 { GgmlType::Q6_K } else { GgmlType::Q4_K };
    // The two dense v2 runs reuse v1 distributions 4 and 0.
    let wide = pattern == 11;
    let dense = pattern >= 9;
    let pattern = match pattern {
        9 => 4,
        10 | 11 => 0,
        p => p,
    };
    let mut seed = 65791u32;
    let mut raw: Vec<u8> = (0..rows * ty.row_bytes(k))
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as u8
        })
        .collect();
    for (i, b) in raw.chunks_exact_mut(ty.block_bytes()).enumerate() {
        if q6 {
            b[209] = 0x20 + (i % 6) as u8;
            if pattern == 3 || pattern == 4 {
                b[192..208].iter_mut().for_each(|s| *s |= 1);
            }
            if pattern == 1 {
                b[128..192].fill(0);
                b[192..208].fill(3)
            }
            if pattern >= 5 {
                b[128..192].fill(0);
                b[192..208].iter_mut().for_each(|s| *s |= 1);
            }
            if pattern == 2 && i % 3 == 0 {
                b[192..199].fill(0)
            }
        } else {
            b[1] = 0x21;
            b[3] = 0x24;
            if pattern == 3 || pattern == 4 {
                b[4..16].iter_mut().for_each(|s| *s |= 1);
            }
            if pattern == 1 {
                b[4..16].fill(1);
                for q in b[16..].chunks_mut(16) {
                    q[4..].fill(0);
                }
            }
            if pattern >= 5 {
                b[4..16].iter_mut().for_each(|s| *s |= 1);
                for tile in b[16..].chunks_mut(16) {
                    let pos = 4 * (pattern - 5) as usize;
                    let word: [u8; 4] = tile[pos..pos + 4].try_into().unwrap();
                    tile.fill(0);
                    tile[pos..pos + 4].copy_from_slice(&word);
                }
            }
            if pattern == 2 && i % 3 == 0 {
                b[4] = 0;
                b[8] = 0
            }
        }
        if (pattern == 2 && i < k / 256) || (pattern == 3 && !(i / (k / 256)).is_multiple_of(8)) {
            b.fill(0)
        }
    }
    if dense && pattern == 4 {
        // Exclude actual zero weights, including affine cancellation.
        // Keep the separate random fixture unconstrained.
        for b in raw.chunks_exact_mut(ty.block_bytes()) {
            let codes = if q6 {
                &mut b[..128]
            } else {
                // 1031 is prime. The minimum mantissa differs from 1031,
                // and neither the six-bit minima nor codes contain this factor.
                b[0] = 7;
                b[1] = 0x20;
                if b[2] == 7 {
                    b[2] = 8;
                }
                &mut b[16..]
            };
            for x in codes {
                if *x & 15 == 0 {
                    *x |= 1;
                }
                if *x >> 4 == 0 {
                    *x |= 16;
                }
            }
        }
        let mut values = vec![0.; k];
        for row in raw.chunks_exact(ty.row_bytes(k)) {
            kernels_sys::dequantize_row(ty, row, &mut values);
            assert!(values.iter().all(|v| v.is_finite() && *v != 0.));
        }
    }
    let mut file = b"GGUF".to_vec();
    file.extend(3u32.to_le_bytes());
    file.extend(1u64.to_le_bytes());
    file.extend(0u64.to_le_bytes());
    file.extend(13u64.to_le_bytes());
    file.extend(b"output.weight");
    file.extend(2u32.to_le_bytes());
    file.extend((k as u64).to_le_bytes());
    file.extend((rows as u64).to_le_bytes());
    file.extend(id.0.to_le_bytes());
    file.extend(0u64.to_le_bytes());
    file.resize(file.len().next_multiple_of(32), 0);
    file.extend(&raw);
    let path = std::env::temp_dir().join(format!(
        "wave5-{}-{:?}-{dense}-{k}-{rows}-{bench}-{q6}-{pattern}.gguf",
        std::process::id(),
        std::thread::current().id()
    ));
    let encoded = path.with_extension("oxe2");
    use std::io::Write;
    std::fs::File::create_new(&path)
        .unwrap()
        .write_all(&file)
        .unwrap();
    drop(file);
    let source = Source::open(&path).unwrap();
    let writer = std::fs::File::create_new(&encoded).unwrap();
    if dense {
        source.compile_dense(writer).unwrap();
    } else {
        source.compile(writer).unwrap();
    }
    drop(source);
    std::fs::remove_file(path).unwrap();
    let archive = Archive::open(&encoded).unwrap();
    std::fs::remove_file(encoded).unwrap();
    let mut packed = vec![0; raw.len()];
    repack(ty, &raw, &mut packed, rows, k);
    let mut act = vec![0; ActType::Q8K.bytes(k)];
    let mut input = data(k);
    if dense && !bench {
        input[0] = -4.;
        input[1] = 4.;
    }
    quantize_act(ActType::Q8K, &input, &mut act);
    let mut reference = vec![0.; rows];
    let mut y = reference.clone();
    let mut chunks = Vec::new();
    archive.visit(|c| chunks.push(c)).unwrap();
    assert_eq!(chunks.iter().map(|c| c.rows.len()).sum::<usize>(), rows);
    if wide {
        let lanes: Vec<_> = (0..16)
            .map(|i| {
                let mut a = vec![0; act.len()];
                let mut x = data(k + i);
                if !bench {
                    match i {
                        0 => x.fill(-1.),
                        1 => {
                            x[i] = -4.;
                            x[i + 1] = 4.;
                        }
                        // Exercise all three SDOT accumulators before the zero lane.
                        3 => x.fill(0.),
                        _ => {}
                    }
                }
                quantize_act(ActType::Q8K, &x[i..], &mut a);
                a
            })
            .collect();
        let mut storage = vec![0];
        for m in (if bench { 1 } else { 2 })..=16usize {
            let a: Vec<_> = lanes[..m].iter().map(Vec::as_slice).collect();
            let ap: Vec<_> = a.iter().map(|v| v.as_ptr()).collect();
            let mut expected = vec![0.; rows * m];
            let mut actual = vec![42.; rows * m + 2];
            let resident = |expected: &mut [f32]| {
                let mut yp = [std::ptr::null_mut(); 16];
                for (p, y) in yp.iter_mut().zip(expected.chunks_exact_mut(rows)) {
                    *p = y.as_mut_ptr();
                }
                let f = if q6 {
                    kernels_sys::gemv_q6k_lanes_raw
                } else {
                    kernels_sys::gemv_q4k_lanes_raw
                };
                // SAFETY: full native rows and m disjoint destinations.
                assert!(unsafe { f(k, &yp[..m], packed.as_ptr(), &ap, rows) });
            };
            resident(&mut expected);
            if !bench {
                record.extend(expected.iter().flat_map(|x| x.to_le_bytes()));
            }
            if !fused::enabled() {
                continue;
            }
            let reference = bits(&expected);
            let shifted: Vec<_> = a.iter().map(|v| [&[0][..], *v].concat()).collect();
            let a: Vec<_> = if bench {
                a
            } else {
                shifted.iter().map(|v| &v[1..]).collect()
            };
            // Run the fused projection against a real v2 archive. Using
            // identical gate and up panels here isolates the lane order;
            // tools/wave9 also exercises independent randomized panels.
            if !bench && m == 2 && k == 2048 && kernels_sys::split_quant_supported() {
                let count = if q6 { 1 } else { 2 };
                let mut post = vec![0.; rows * count];
                let mut result = vec![42.; rows * count + 2];
                let x = &expected[..rows * count];
                ops::swiglu(x, x, &mut post);
                for c in &chunks {
                    let mut dst: Vec<_> = result[1..=rows * count]
                        .chunks_exact_mut(rows)
                        .map(|v| &mut v[c.rows.clone()])
                        .collect();
                    let mut short = a[..count].to_vec();
                    short[0] = &short[0][1..];
                    assert!(!kernels_sys::wave9::dense(c, c, &short, &mut dst));
                    assert!(!kernels_sys::wave9::dense(c, c, &a[..count - 1], &mut dst));
                    assert!(kernels_sys::wave9::dense(c, c, &a[..count], &mut dst));
                }
                assert_eq!(bits(&result[1..=rows * count]), bits(&post));
                assert_eq!((result[0], result[rows * count + 1]), (42., 42.));
            }
            for mm in [true, false] {
                if (!mm && m == 1) || (bench && mm && q6 && !matches!(m, 1 | 2 | 4 | 8)) {
                    continue;
                }
                let mut run = |out: &mut [f32]| {
                    for c in &chunks {
                        let mut ys = out.chunks_exact_mut(rows).map(|y| &mut y[c.rows.clone()]);
                        let mut y: [&mut [f32]; 16] =
                            std::array::from_fn(|_| ys.next().unwrap_or_default());
                        if m == 1 {
                            assert!(stream_gemv(c, a[0], y[0]));
                        } else if bench {
                            assert!(stream_lanes(c, &a, &mut y[..m], mm));
                        } else {
                            use gguf::oxe2::{tiles::Tiles, Chunk};
                            storage.truncate(1);
                            storage.extend(c.low.raw().unwrap());
                            let shifted = Chunk {
                                rows: c.rows.clone(),
                                low: Tiles::parse(&storage[1..], storage.len() - 1).unwrap(),
                                ..*c
                            };
                            assert!(stream_lanes(&shifted, &a, &mut y[..m], mm));
                            if m == 3 {
                                let mut single = vec![0.; c.rows.len()];
                                for (input, lane) in a.iter().zip(&y[..m]) {
                                    assert!(stream_gemv(c, input, &mut single));
                                    assert_eq!(bits(&single), bits(lane));
                                }
                            }
                            assert!(!stream_lanes(c, &a[1..], &mut y[..m], mm));
                            let mut short = a.clone();
                            short[0] = &short[0][1..];
                            assert!(!stream_lanes(c, &short, &mut y[..m], mm));
                            let truncated = Chunk {
                                rows: c.rows.clone(),
                                low: Tiles::parse(&storage[2..], storage.len() - 2).unwrap(),
                                ..*c
                            };
                            assert!(!stream_lanes(&truncated, &a, &mut y[..m], mm));
                        }
                    }
                };
                actual[1..=rows * m].fill(f32::NAN);
                run(&mut actual[1..=rows * m]);
                for (i, (v, w)) in actual[1..=rows * m].iter().zip(&reference).enumerate() {
                    assert_eq!(v.to_bits(), *w, "{ty:?} K={k} M={m} mm={mm} i={i}");
                }
                assert_eq!((actual[0], actual[rows * m + 1]), (42., 42.));
                if bench {
                    timed(
                        &format!("{ty:?} K={k} R={rows} M={m} mm={mm}"),
                        (32000000 / (k * rows * m)).max(2),
                        || resident(&mut expected),
                        || run(&mut actual[1..=rows * m]),
                    );
                }
            }
        }
        return;
    }
    let baseline = |out: &mut [f32]| {
        // SAFETY: interleaved groups of eight complete rows and a full Q8_K vector.
        unsafe {
            kernels_sys::gemv_1lane_raw(
                ty,
                k,
                out.as_mut_ptr(),
                packed.as_ptr(),
                act.as_ptr(),
                rows,
            )
        }
    };
    baseline(&mut reference);
    record.extend(reference.iter().flat_map(|v| v.to_le_bytes()));
    let name = format!("{ty:?} rows={rows} pattern={pattern} dense={dense}");
    let reps = if rows == 64 { 500 } else { 3 };
    if !fused::enabled() {
        if bench {
            timed(&name, reps, || baseline(&mut reference), || unreachable!());
        }
        return;
    }
    if !bench && pattern == 4 {
        // A live gate row whose paired up row is silent still contributes
        // its exact GGUF dot. Exercise all native coordinates in cold.
        use gguf::oxe2::{tiles::Tiles, Chunk};
        let flags = vec![2; rows];
        let empty = Tiles::parse(&[], 0).unwrap();
        let mut c = Chunk {
            name: "paired",
            paired: true,
            kind: chunks[0].kind,
            rows: 0..rows,
            blocks_per_row: k / 256,
            index: Tiles::parse(&flags, rows).unwrap(),
            low: empty,
            high: empty,
            cold: Tiles::parse(&raw, raw.len()).unwrap(),
        };
        assert!(stream_gemv(&c, &act, &mut y));
        assert_eq!(bits(&y), bits(&reference));
        assert!(!stream_gemv(&c, &act[1..], &mut y));
        c.cold = Tiles::parse(&raw[1..], raw.len() - 1).unwrap();
        assert!(!stream_gemv(&c, &act, &mut y));
        y.fill(f32::NAN);
    }
    for c in &chunks {
        if dense {
            assert_eq!(c.panel_bytes(), Some(c.kind.dense_bytes()));
            if !bench {
                use gguf::oxe2::{tiles::Tiles, Chunk};
                let mut bytes = vec![0];
                bytes.extend(c.low.raw().unwrap());
                let mut a = vec![0];
                a.extend(&act);
                let mut shifted = Chunk {
                    rows: c.rows.clone(),
                    low: Tiles::parse(&bytes[1..], bytes.len() - 1).unwrap(),
                    ..*c
                };
                let mut result = vec![42.; c.rows.len() + 2];
                let end = result.len() - 1;
                assert!(stream_gemv(&shifted, &a[1..], &mut result[1..end]));
                assert_eq!(bits(&result[1..end]), bits(&reference[c.rows.clone()]));
                assert_eq!((result[0], result[end]), (42., 42.));
                shifted.low = Tiles::parse(&bytes[2..], bytes.len() - 2).unwrap();
                assert!(!stream_gemv(&shifted, &a[1..], &mut result[1..end]));
            }
        }
        if pattern == 1 {
            assert!(c.low.raw().is_none() || c.high.raw().is_none())
        }
        let out = &mut y[c.rows.clone()];
        let selected = gemv(c, &act, out);
        assert_eq!(
            selected,
            (dense && k == 2048 && matches!(out.len(), 64 | 1024))
                || pattern == 3
                || ((pattern == 1 || pattern >= 5) && k == 2048 && out.len() >= 64)
        );
        if !selected {
            assert!(stream_gemv(c, &act, out));
        }
    }
    for (i, (a, b)) in y.iter().zip(&reference).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{ty:?} pattern={pattern} row={i}: {a} vs {b}"
        );
    }
    if bench {
        timed(
            &name,
            reps,
            || baseline(&mut reference),
            || {
                for c in &chunks {
                    let out = &mut y[c.rows.clone()];
                    assert!(if dense || pattern == 3 || pattern == 1 {
                        gemv(c, &act, out)
                    } else {
                        stream_gemv(c, &act, out)
                    });
                }
            },
        );
    }
}
#[test]
#[ignore]
fn archive_sweep() {
    for q6 in [false, true] {
        for p in [1, 3, 4] {
            streaming(q6, p, 32768, true, &mut vec![]);
        }
    }
}
#[test]
fn structured_planes() {
    if fused::enabled() {
        for k in [256, 768, 2048, 2304] {
            for p in 5..=8 {
                streaming_at(false, p, 72, false, &mut vec![], k)
            }
            for p in [4, 5] {
                streaming_at(true, p, 72, false, &mut vec![], k)
            }
        }
    }
}
#[test]
fn stream_parity() {
    if fused::enabled() {
        for q6 in [false, true] {
            for p in 0..5 {
                streaming(q6, p, 64, false, &mut vec![])
            }
        }
    }
}
#[test]
#[ignore]
fn stream_speed() {
    for q6 in [false, true] {
        for p in 0..5 {
            streaming(q6, p, 64, true, &mut vec![])
        }
    }
}

// Compare the full deterministic reference bytes across two builds. Every
// enabled run also asserts that the Wave 5 buffers equal these bytes.
#[test]
#[ignore]
fn cross_build() {
    let mut record = Vec::new();
    for n in [16, 64, 128, 256] {
        recurrent(n, false, &mut record);
    }
    for n in [256, 768, 2048] {
        for t in 1..=16 {
            staging(n, t, false, &mut record);
        }
    }
    for q6 in [false, true] {
        for p in 0..5 {
            streaming(q6, p, 64, false, &mut record)
        }
    }
    for q6 in [false, true] {
        for k in [256, 512, 768, 2048, 2304] {
            for pattern in [9, 10] {
                streaming_at(q6, pattern, 72, false, &mut record, k);
            }
        }
    }
    for q6 in [false, true] {
        for k in [256, 768, 2048, 3072] {
            streaming_at(q6, 11, 72, false, &mut record, k);
        }
    }
    use std::io::Write;
    if let Some(path) = std::env::var_os("WAVE5_SNAPSHOT") {
        for q6 in [false, true] {
            for rows in [64, 8192, 32768] {
                for pattern in [9, 10] {
                    streaming(q6, pattern, rows, false, &mut record);
                }
            }
        }
        std::fs::File::create_new(path)
            .unwrap()
            .write_all(&record)
            .unwrap();
    }
    println!(
        "{} reference bytes, assembly={}",
        record.len(),
        fused::enabled()
    );
}
#[test]
fn replay_extreme_gate() {
    if !fused::enabled() {
        return;
    }
    let mut g = data(768);
    let u = data(768);
    let mut tmp = vec![0.; 768];
    let mut reference = vec![0; ActType::Q8K.bytes(768)];
    let mut actual = reference.clone();
    for i in [0, 255, 256, 511, 767] {
        g[i] = if i % 2 == 0 { 99. } else { -120. };
        ops::swiglu(&g, &u, &mut tmp);
        quantize_act(ActType::Q8K, &tmp, &mut reference);
        assert!(gate(&g, &u, &mut actual, &mut [0.; 256]));
        assert_eq!(actual, reference);
        g[i] = 0.;
    }
}

#[test]
fn signed_ties_and_zero_blocks() {
    if !fused::enabled() {
        return;
    }
    let mut x = [0.; 768];
    x[255] = -4.;
    x[1] = 4.;
    x[512] = -2.;
    x[680] = 2.;
    let mut w = [1.; 768];
    w[8] = -0.;
    let mut y = [0.; 768];
    ops::rms_norm_mul(&x, &w, &mut y, 1e-6);
    let mut reference = [0u8; 3 * 292];
    quantize_act(ActType::Q8K, &y, &mut reference);
    let mut actual = [0xab; 3 * 292];
    assert!(norm(
        &mut [Lane {
            x: &mut x,
            add: None,
            packed: &mut actual
        }],
        &w,
        &mut [0.; 256],
        [w.as_ptr() as usize; 3],
        1e-6
    ));
    assert_eq!(actual, reference);
}

#[test]
fn dense6_parity() {
    for q6 in [false, true] {
        for k in [256, 512, 768, 2048, 2304] {
            for pattern in [9, 10] {
                streaming_at(q6, pattern, 72, false, &mut vec![], k);
            }
        }
    }
}
#[test]
#[ignore]
fn dense6_speed() {
    for q6 in [false, true] {
        for rows in [64, 8192, 32768] {
            for pattern in [9, 10] {
                streaming(q6, pattern, rows, true, &mut vec![]);
            }
        }
    }
}
#[test]
fn wide7_parity() {
    for q6 in [false, true] {
        for (k, rows) in [(256, 8), (768, 72), (2048, 1032), (3072, 64), (4352, 8)] {
            streaming_at(q6, 11, rows, false, &mut vec![], k);
        }
    }
}
#[test]
#[ignore]
fn wide7_speed() {
    for (k, rows) in [(2048, 8192), (2048, 512), (3072, 512), (3072, 10752)] {
        for q6 in [false, true] {
            streaming_at(q6, 11, rows, true, &mut vec![], k);
        }
    }
}

#[test]
#[ignore]
fn wide7_dram() {
    for (k, rows) in [(2048, 40960), (3072, 28672)] {
        for q6 in [false, true] {
            streaming_at(q6, 11, rows, true, &mut vec![], k);
        }
    }
}
