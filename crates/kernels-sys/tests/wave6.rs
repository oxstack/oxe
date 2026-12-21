#![cfg(target_arch = "aarch64")]
use kernels_sys::{gemv_lanes_raw, repack, QType};
use std::time::Instant;

#[cfg(draft_asm)]
unsafe extern "C" {
    fn oxe_w6_q4k(
        n: i32,
        s: *const *mut f32,
        w: *const u8,
        a: *const *const u8,
        nl: i32,
        nc: i32,
    ) -> bool;
    fn oxe_w6_q80(
        n: i32,
        s: *const *mut f32,
        w: *const u8,
        a: *const *const u8,
        nl: i32,
        nc: i32,
    ) -> bool;
}

fn single(mut run: impl FnMut(), reps: usize) {
    let mut times = [0.; 11];
    for sample in &mut times {
        let start = Instant::now();
        for _ in 0..reps {
            run();
        }
        *sample = start.elapsed().as_secs_f64() * 1e9 / reps as f64;
    }
    times.sort_by(f64::total_cmp);
    eprintln!("{:.1} ns", times[5]);
}

#[expect(clippy::needless_range_loop)]
fn measure(mut run: impl FnMut(bool), reps: usize) {
    if !cfg!(draft_asm) {
        eprint!("reference ");
        single(|| run(false), reps);
        return;
    }
    let mut times = [[0.; 11]; 2];
    for i in 0..11 {
        for arm in [i % 2, 1 - i % 2] {
            let start = Instant::now();
            for _ in 0..reps {
                run(arm == 1);
            }
            times[arm][i] = start.elapsed().as_secs_f64() * 1e9 / reps as f64;
        }
    }
    let [a, b] = times.map(|mut t| {
        t.sort_by(f64::total_cmp);
        t[5]
    });
    eprintln!("{a:.1} -> {b:.1} ns {:.3}x", a / b);
}

#[expect(clippy::chunks_exact_to_as_chunks, clippy::manual_is_multiple_of)]
fn check(
    ty: QType,
    k: usize,
    nc: usize,
    nl: usize,
    offset: usize,
    bench: bool,
    snapshot: &mut Vec<u8>,
) {
    let mut seed = 178923u32;
    let mut bytes = |n| {
        (0..n)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed as u8
            })
            .collect::<Vec<_>>()
    };
    let mut raw = bytes(nc * (k / ty.qk()) * ty.block_bytes());
    for b in raw.chunks_exact_mut(ty.block_bytes()) {
        b[1] = (b[1] & 0x83) | 0x28;
        if ty == QType::Q6K {
            b[209] = (b[209] & 0x83) | 0x20;
        }
        if ty == QType::Q4K {
            b[3] = (b[3] & 0x83) | 0x24;
        }
    }
    let mut w = vec![0; raw.len() + offset];
    repack(ty, &raw, &mut w[offset..], nc, k);
    let acts: Vec<_> = (0..nl)
        .map(|_| {
            let mut a = bytes(offset + ty.act().bytes(k));
            if ty != QType::Q8_0 {
                let mut x: Vec<_> = a[offset..offset + k]
                    .iter()
                    .map(|b| *b as f32 - 128.)
                    .collect();
                x[0] = 128.;
                x[1] = -128.;
                kernels_sys::quantize_act(ty.act(), &x, &mut a[offset..]);
                return a;
            }
            for b in a[offset..].chunks_exact_mut(34) {
                b[1] = (b[1] & 0x83) | 0x20;
                b[2] = 127;
                b[3] = 129;
            }
            a
        })
        .collect();
    let ap: Vec<_> = acts.iter().map(|a| a[offset..].as_ptr()).collect();
    let mut output = vec![vec![42.; nc + offset + 1]; nl];
    let op: Vec<_> = output
        .iter_mut()
        .map(|s| s[offset..].as_mut_ptr())
        .collect();
    let wp = w[offset..].as_ptr();
    // SAFETY: complete repacked panels, disjoint output rows and one full
    // activation per lane. Offsets preserve half alignment.
    let run = |candidate: bool| unsafe {
        #[cfg(draft_asm)]
        if candidate {
            let kernel = if ty == QType::Q4K {
                oxe_w6_q4k
            } else {
                oxe_w6_q80
            };
            return kernel(k as _, op.as_ptr(), wp, ap.as_ptr(), nl as _, nc as _);
        }
        !candidate
            && kernels_sys::ffi::oxe_vl_gemv(
                match ty {
                    QType::Q4K => 4,
                    QType::Q6K => 6,
                    _ => 80,
                },
                k as _,
                op.as_ptr(),
                wp,
                ap.as_ptr(),
                nl as _,
                nc as _,
            ) != 0
    };
    assert!(run(false));
    let bits = |o: &[Vec<f32>]| {
        o.iter()
            .flatten()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>()
    };
    let expected = bits(&output);
    snapshot.extend(&expected);
    if cfg!(draft_asm) {
        // SAFETY: same disjoint output spans as the reference call.
        unsafe {
            assert!(gemv_lanes_raw(ty, k, &op, wp, &ap, nc));
        }
        assert!(expected == bits(&output));
        if nl == 16 {
            return;
        }
        for ptr in &op {
            unsafe {
                ptr.write_bytes(255, nc);
            }
        }
        assert_eq!(run(true), k % (2 * ty.qk()) == 0 && k <= 2048);
        if k % (2 * ty.qk()) != 0 || k > 2048 {
            return;
        }
        assert!(expected == bits(&output), "{ty:?} {k} {nc} {nl}");
    }
    if bench {
        eprint!("{ty:?} k={k} rows={nc} lanes={nl} ");
        measure(|c| assert!(run(c)), (100000000 / (k * nc)).max(3));
    }
}

#[test]
fn parity() {
    let mut snapshot = vec![];
    for k in [32, 64, 96, 512, 2048, 2112] {
        for nl in [1, 4] {
            for (nc, offset) in [(4, 0), (12, 2), (64, 0)] {
                check(QType::Q8_0, k, nc, nl, offset, false, &mut snapshot);
            }
        }
    }
    for k in [256, 512, 768, 2048, 2560] {
        for nl in [1, 4] {
            for (nc, offset) in [(8, 0), (24, 4), (64, 0)] {
                check(QType::Q4K, k, nc, nl, offset, false, &mut snapshot);
            }
        }
    }
    // The 16-lane verify path shares the packing and dispatch code.
    for ty in [QType::Q8_0, QType::Q4K, QType::Q6K] {
        check(ty, 2048, 64, 16, 4, false, &mut snapshot);
    }
    // Include the production dispatch shapes and the near-parity large
    // Q8_0 panel in the binary cross-build comparison.
    if std::env::var_os("WAVE6_SNAPSHOT").is_some() {
        for (k, nc) in [(512, 256), (2048, 8192), (2048, 32768)] {
            for nl in [1, 4] {
                for ty in [QType::Q8_0, QType::Q4K] {
                    check(ty, k, nc, nl, 0, false, &mut snapshot);
                }
            }
        }
    }
    attention(false, &mut snapshot);
    if let Some(path) = std::env::var_os("WAVE6_SNAPSHOT") {
        std::fs::write(path, snapshot).unwrap();
    }
}
#[test]
#[ignore]
fn bench() {
    attention(true, &mut vec![]);
    for (k, nc) in [(512, 256), (2048, 64), (2048, 8192), (2048, 32768)] {
        for nl in [1, 4] {
            check(QType::Q8_0, k, nc, nl, 0, true, &mut vec![]);
            check(QType::Q4K, k, nc, nl, 0, true, &mut vec![]);
        }
    }
}

#[cfg(draft_asm)]
unsafe extern "C" {
    fn oxe_chunk_weights(
        s: *const f32,
        ss: i64,
        nc: i32,
        valid: *const i32,
        len: i32,
        scale: f32,
        p: *mut u16,
        ml: *mut f32,
    );
    fn oxe_w6_attention(
        s: *const f32,
        ss: i64,
        nc: i32,
        valid: *const i32,
        scale: f32,
        v: *const u8,
        vs: i64,
        hd: i32,
        p: *mut u16,
        pf: *mut f32,
        out: *mut f32,
        ml: *mut f32,
        q8: bool,
        len: i32,
    ) -> bool;
    fn oxe_w6_merge(
        n: i32,
        part: *const f32,
        ps: i64,
        w: *const f32,
        gate: *const f32,
        out: *mut f32,
        d: i32,
        inv: f32,
    );
}
fn attention(bench: bool, snapshot: &mut Vec<u8>) {
    use kernels_sys::ffi::*;
    for hd in [128usize, 256] {
        for len in [32usize, 256] {
            for nc in [4usize, 8, 16] {
                for q8 in [false, true] {
                    for offset in 0..=if bench { 0 } else { 2 } {
                        let ss = len + offset;
                        let mut scores: Vec<_> = (0..ss * nc + offset)
                            .map(|i| ((i * 381 % 73) as f32 - 36.) * 0.374)
                            .collect();
                        if offset > 0 {
                            scores[1..5].copy_from_slice(&[-0., 0., -1024., -f32::INFINITY]);
                        }
                        // An underflow at the same position in every head
                        // exercises the sparse PV fallback.
                        if offset == 1 && nc == 4 && q8 {
                            for h in 0..nc {
                                scores[offset + h * ss + 7] = -1000.;
                            }
                        }
                        let vs = if q8 { hd / 32 * 34 + offset * 2 } else { ss };
                        let mut v: Vec<_> = (0..hd * ss + offset)
                            .map(|j| 0x3000 | ((j * 239) as u16 & 0x83ff))
                            .collect();
                        if q8 {
                            for i in 0..len {
                                for b in 0..hd / 32 {
                                    v[offset + i * vs / 2 + b * 17] =
                                        0x2000 | ((i * 32773 + b) as u16 & 0x83ff);
                                }
                            }
                        }
                        let mut valid = vec![len as i32; nc];
                        let mut weights = vec![0u16; len * nc + offset];
                        let mut out = vec![0.; hd * nc + offset];
                        let mut ml = vec![0.; 2 * nc];
                        let mut pf = vec![0.; 2 * len * nc];
                        let sp = scores[offset..].as_mut_ptr();
                        let vp = v[offset..].as_ptr();
                        let pp = weights[offset..].as_mut_ptr();
                        let op = out[offset..].as_mut_ptr();
                        let mp = ml.as_mut_ptr();
                        let fp = pf.as_mut_ptr();
                        let scale = 0.173214;
                        let run = |arm: u8, mask: &[i32]| unsafe {
                            // SAFETY: full strided score, V and output spans above.
                            // Scratch covers both len x nc float matrices. No local rows.
                            #[cfg(draft_asm)]
                            if arm == 1 {
                                return oxe_w6_attention(
                                    sp,
                                    ss as _,
                                    nc as _,
                                    mask.as_ptr(),
                                    scale,
                                    vp.cast(),
                                    vs as _,
                                    hd as _,
                                    pp,
                                    fp,
                                    op,
                                    mp,
                                    q8,
                                    len as _,
                                );
                            }
                            #[cfg(draft_asm)]
                            if arm == 0 {
                                oxe_chunk_weights(
                                    sp,
                                    ss as _,
                                    nc as _,
                                    mask.as_ptr(),
                                    len as _,
                                    scale,
                                    pp,
                                    mp,
                                );
                                if q8 {
                                    oxe_pv_q8_fast(
                                        hd as _,
                                        vp.cast(),
                                        vs as _,
                                        0,
                                        len as _,
                                        pp,
                                        len as _,
                                        nc as _,
                                        op,
                                        fp,
                                    );
                                } else {
                                    oxe_dot_f16_tile(
                                        len as _,
                                        vp,
                                        vs as _,
                                        hd as _,
                                        pp,
                                        len as _,
                                        nc as _,
                                        op,
                                        1,
                                        hd as _,
                                        std::ptr::null(),
                                    );
                                }
                                return true;
                            }
                            if q8 {
                                oxe_attn_fchunk_q8(
                                    sp,
                                    ss as _,
                                    nc as _,
                                    mask.as_ptr(),
                                    len as _,
                                    scale,
                                    vp.cast(),
                                    len as _,
                                    std::ptr::null(),
                                    0,
                                    0,
                                    vs as _,
                                    hd as _,
                                    pp,
                                    fp,
                                    op,
                                    mp,
                                );
                            } else {
                                oxe_attn_fchunk_f16(
                                    sp,
                                    ss as _,
                                    nc as _,
                                    mask.as_ptr(),
                                    len as _,
                                    len as _,
                                    scale,
                                    vp,
                                    vs as _,
                                    hd as _,
                                    pp,
                                    op,
                                    mp,
                                );
                            }
                            arm != 1
                        };
                        let bits = |p: &[u16], o: &[f32], m: &[f32]| {
                            p.iter()
                                .flat_map(|x| x.to_le_bytes())
                                .chain(o.iter().chain(m).flat_map(|x| x.to_le_bytes()))
                                .collect::<Vec<_>>()
                        };
                        assert!(run(0, &valid));
                        let expected = bits(&weights, &out, &ml);
                        snapshot.extend(&expected);
                        if cfg!(draft_asm) {
                            assert!(run(2, &valid));
                            assert!(expected == bits(&weights, &out, &ml));
                            // SAFETY: poison only the writable output spans.
                            unsafe {
                                op.write_bytes(255, hd * nc);
                                pp.write_bytes(1, len * nc);
                                mp.write_bytes(255, 2 * nc);
                            }
                            assert!(run(1, &valid));
                            let got = bits(&weights, &out, &ml);
                            assert_eq!(
                                expected.iter().zip(got).position(|(a, b)| *a != b),
                                None,
                                "q8={q8} hd={hd} nc={nc}"
                            );
                            valid[nc - 1] = len as i32 - 1;
                            assert!(!run(1, &valid));
                            valid[nc - 1] = len as i32;
                        }
                        if bench {
                            eprint!("attention len={len} q8={q8} hd={hd} nc={nc} ");
                            measure(|c| assert!(run(u8::from(c), &valid)), 250);
                        }
                    }
                }
            }
        }
        for n in [1usize, 4, 17, 64] {
            let part: Vec<_> = (0..n * (hd + 1)).map(|j| (j as f32).sin()).collect();
            let gate = &part[..hd];
            let m: Vec<_> = (0..n).map(|j| j as f32 * 0.125).collect();
            let l: Vec<_> = (0..n)
                .map(|j| if j % 3 == 2 { 0. } else { 1. + j as f32 })
                .collect();
            let mut w = vec![0.; n.next_multiple_of(4)];
            let mut out = vec![0.; hd];
            // SAFETY: n complete strided partials and four-aligned scratch length.
            let mut merge = || unsafe {
                oxe_attn_fmerge_f32(
                    n as _,
                    part.as_ptr(),
                    (hd + 1) as _,
                    m.as_ptr(),
                    l.as_ptr(),
                    1,
                    0,
                    hd as _,
                    gate.as_ptr(),
                    out.as_mut_ptr(),
                    w.as_mut_ptr(),
                )
            };
            merge();
            if bench {
                eprint!("full merge hd={hd} n={n} ");
                single(merge, 5000);
            }
            snapshot.extend(out.iter().flat_map(|x| x.to_le_bytes()));
            #[cfg(draft_asm)]
            {
                unsafe extern "C" {
                    fn oxe_w4_merge(
                        n: i32,
                        part: *const f32,
                        ps: i64,
                        w: *const f32,
                        gate: *const f32,
                        out: *mut f32,
                        d: i32,
                        inv: f32,
                    );
                }
                let inv = 1. / w.iter().zip(&l).fold(0f32, |s, (a, b)| a.mul_add(*b, s));
                let expected: Vec<_> = out.iter().map(|x| x.to_bits()).collect();
                let op = out.as_mut_ptr();
                let run = |candidate: bool| unsafe {
                    // SAFETY: same spans as fmerge above, hd is a multiple of 64.
                    let kernel = if candidate {
                        oxe_w6_merge
                    } else {
                        oxe_w4_merge
                    };
                    kernel(
                        n as _,
                        part.as_ptr(),
                        (hd + 1) as _,
                        w.as_ptr(),
                        gate.as_ptr(),
                        op,
                        hd as _,
                        inv,
                    );
                };
                unsafe {
                    op.write_bytes(255, hd);
                }
                run(false);
                assert!(expected.iter().zip(&out).all(|(a, b)| *a == b.to_bits()));
                run(true);
                assert!(expected.iter().zip(&out).all(|(a, b)| *a == b.to_bits()));
                for count in (16..=hd).step_by(16) {
                    out.fill(f32::NAN);
                    // SAFETY: every partial and the gate cover hd channels.
                    unsafe {
                        oxe_w6_merge(
                            n as _,
                            part.as_ptr(),
                            (hd + 1) as _,
                            w.as_ptr(),
                            gate.as_ptr(),
                            out.as_mut_ptr(),
                            count as _,
                            inv,
                        );
                    }
                    assert!(expected[..count]
                        .iter()
                        .zip(&out)
                        .all(|(a, b)| *a == b.to_bits()));
                    assert!(out[count..].iter().all(|v| v.is_nan()));
                }
                if bench {
                    eprint!("merge hd={hd} n={n} ");
                    measure(run, 5000);
                }
            }
        }
    }
}
