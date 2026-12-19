use super::*;
use crate::{
    CAPS_ALL, W8A8_F_2PASS, W8A8_F_FWHT64, W8A8_F_RELU2T16, W8A8_F_X_NONNEG, W8A8_LUT_BYTES,
};

fn squared_relu(bits: u16) -> u16 {
    let x = half_to_f32(bits);
    if x <= 0.0 {
        return 0;
    }
    let u = (16.0 * (x / 16.0).tanh()).max(0.0);
    f32_to_half(u * u)
}

fn hard_clamp(bits: u16) -> u16 {
    let x = half_to_f32(bits);
    let u = if x > 0.0 { x.min(16.0) } else { 0.0 };
    f32_to_half(u * u)
}

fn relu2_lookup(table: &[u8], bits: u16) -> u16 {
    u16_at(table, 2 * (bits as i16).max(0) as usize)
}

#[test]
fn tables_cover_every_half_pattern() {
    let soft = crate::w8a8_relu2t16_lut();
    let hard = crate::w8a8_clamp16_squared_lut();
    assert_eq!(soft.len(), W8A8_LUT_BYTES);
    assert_eq!(hard.len(), W8A8_LUT_BYTES);
    for bits in 0..=u16::MAX {
        assert_eq!(relu2_lookup(&soft, bits), squared_relu(bits), "{bits:04x}");
        assert_eq!(relu2_lookup(&hard, bits), hard_clamp(bits), "{bits:04x}");
    }
}

#[test]
fn arithmetic_relu2_covers_every_half_pattern() {
    let mut max_ulp = 0i32;
    let mut diffs = 0usize;
    for bits in 0..=u16::MAX {
        let x = half_to_f32(bits);
        let got = relu2_f32_approx(x);
        let want = squared_relu(bits);
        if x.is_nan() || x <= 0.0 {
            assert_eq!(got, 0, "expected 0 for {bits:04x} ({x})");
        } else if x > 80.0 {
            assert_eq!(got, 0x5c00, "expected 256.0 for {bits:04x} ({x})");
        } else if got != want {
            diffs += 1;
            let ulp = (got as i32 - want as i32).abs();
            max_ulp = max_ulp.max(ulp);
            assert!(
                ulp <= 1,
                "bits={bits:04x} ({x}): got={got:04x} want={want:04x} ulp={ulp}"
            );
        }
    }
    eprintln!("arithmetic_relu2: diffs={diffs}/65536 max_ulp={max_ulp}");
    assert!(max_ulp <= 1);
}

#[test]
fn reject_bad_flags_spans_caps_and_edges() {
    let mut emu = Emu::with_moe_caps(8 << 20, 1, CAPS_ALL);
    let x = emu.alloc(0, 16384).unwrap();
    let w = emu.alloc(0, 32768 + W8A8_LUT_BYTES).unwrap();
    let y = emu.alloc(0, 4096).unwrap();
    let a = GemmW8a8Args {
        x_slot: x.slot,
        w_slot: w.slot,
        y_slot: y.slot,
        t: 32,
        k: 256,
        o: 64,
        k_blk: 256,
        flags: W8A8_F_RELU2T16,
        ..Default::default()
    };
    let aux = 32768;
    let min = crate::w8a8_vtcm_min(a.k, a.k_blk, a.flags) as u32;
    for (extra, offset, cap, reason) in [
        (W8A8_F_SWIGLU, aux, 0, "FLAGS"),
        (0x100, aux, 0, "FLAGS"),
        (0, aux - 1, 0, "ALIGN"),
        (0, aux + 128, 0, "BOUNDS_W"),
        (0, 0xffff_ff80, 0, "BOUNDS_W"),
        (0, aux, min - 1, "VTCM_CAP"),
    ] {
        let bad = GemmW8a8Args {
            flags: a.flags | extra,
            vtcm_cap: cap,
            ..a
        };
        let err = emu.gemm_w8a8_with_aux(0, &bad, offset).unwrap_err();
        assert!(err.contains(reason), "{err}");
    }
    for (flags, k_blk, sh1) in [
        (0, 256, 0),
        (W8A8_F_X_TILES | W8A8_F_FWHT64, 256, 0),
        (W8A8_F_X_TILES, 512, 0),
        (W8A8_F_X_TILES | W8A8_F_2PASS, 512, 4), // shift 3 < 4
        (W8A8_F_X_TILES | W8A8_F_2PASS, 1024, 5), // shift 4 < 5
        (W8A8_F_X_TILES | W8A8_F_2PASS, 2048, 0),
    ] {
        let bad = GemmW8a8Args {
            flags: flags | W8A8_F_X_NONNEG,
            k: k_blk,
            k_blk,
            shift_plus_1: sh1,
            ..a
        };
        assert!(emu.gemm_w8a8(0, &bad).unwrap_err().contains("FLAGS"));
    }
    // RELU2T16 | 2PASS | FWHT64 and X_NONNEG | 2PASS (Kb=512 sh>=4, Kb=1024 sh>=5) are now accepted.
    assert_eq!(
        crate::w8a8_eff_shift(512, W8A8_F_X_TILES | W8A8_F_X_NONNEG | W8A8_F_2PASS, 0),
        4
    );
    assert_eq!(
        crate::w8a8_eff_shift(1024, W8A8_F_X_TILES | W8A8_F_X_NONNEG | W8A8_F_2PASS, 0),
        5
    );
    assert_eq!(crate::w8a8_eff_shift(512, W8A8_F_2PASS, 0), 3);
    assert_eq!(crate::w8a8_eff_shift(1024, W8A8_F_2PASS, 0), 4);
    let r2_2p = GemmW8a8Args {
        flags: W8A8_F_RELU2T16 | W8A8_F_2PASS | W8A8_F_FWHT64,
        ..a
    };
    emu.gemm_w8a8_with_aux(0, &r2_2p, aux).unwrap();
    for (k_blk, sh1) in [(256, 0), (512, 0), (512, 5), (1024, 0), (1024, 6)] {
        let ok = GemmW8a8Args {
            flags: W8A8_F_X_TILES | W8A8_F_X_NONNEG | W8A8_F_2PASS,
            k: k_blk,
            k_blk,
            shift_plus_1: sh1,
            ..a
        };
        assert!(
            emu.gemm_w8a8(0, &ok).is_ok() || emu.gemm_w8a8(0, &ok).unwrap_err().contains("BOUNDS"),
            "k_blk={k_blk} sh1={sh1}"
        );
    }
    let unsigned = GemmW8a8Args {
        flags: W8A8_F_X_TILES | W8A8_F_X_NONNEG,
        ..a
    };
    let packed = BatchCmd::gemm_w8a8(&unsigned);
    let mut signed = packed;
    signed.a[10] &= !W8A8_F_X_NONNEG;
    assert!(shared_activation(&packed, &packed));
    assert!(!shared_activation(&packed, &signed));
    emu.moe_caps &= !crate::CAP_W8A8_XU8;
    assert!(emu.gemm_w8a8(0, &unsigned).unwrap_err().contains("FLAGS"));
    emu.moe_caps |= crate::CAP_W8A8_XU8;
    let alias = GemmW8a8Args {
        y_slot: w.slot,
        y_off: aux,
        ..a
    };
    assert!(emu
        .gemm_w8a8_with_aux(0, &alias, aux)
        .unwrap_err()
        .contains("OVERLAP"));
    // Poisoning W-slot AUX_OFF proves arithmetic RELU2T16 ignores the LUT bytes.
    write_u16(&w, aux as usize, &[0x3c00]);
    emu.gemm_w8a8_with_aux(0, &GemmW8a8Args { vtcm_cap: min, ..a }, aux)
        .unwrap();
    assert_eq!(read_u16(&y, 0, 2048), vec![0; 2048]);
    emu.moe_caps &= !crate::CAP_W8A8_RELU2;
    assert!(!emu.supports_w8a8_relu2());
    assert!(emu.gemm_w8a8_with_aux(0, &a, aux).is_err());

    let g = BatchCmd::gemm_w8a8_relu2(
        &GemmW8a8Args {
            t: 256,
            k: 768,
            o: 4096,
            ..a
        },
        aux,
    );
    let d = BatchCmd::gemm_w8a8(&GemmW8a8Args {
        x_slot: y.slot,
        t: 256,
        k: 4096,
        o: 768,
        flags: W8A8_F_X_TILES,
        ..a
    });
    assert_eq!(crate::ffn_edge_bytes(&[g, d], 8 << 20), Some(2 << 20));
    for (i, word, val) in [
        (0, 10, a.flags | W8A8_F_YCOL),
        (1, 10, W8A8_F_X_TILES | a.flags),
        (1, 7, 2048),
    ] {
        let mut pair = [g, d];
        pair[i].a[word] = val;
        assert!(crate::ffn_edge_bytes(&pair, 8 << 20).is_none());
    }
    let mut swiglu = [g, d];
    swiglu[0].a[10] = W8A8_F_SWIGLU;
    swiglu[1].a[7] = 2048;
    assert!(crate::ffn_edge_bytes(&swiglu, 8 << 20).is_some());
    swiglu[1].a[10] |= W8A8_F_X_NONNEG;
    assert!(crate::ffn_edge_bytes(&swiglu, 8 << 20).is_none());
    let mut pair = [g, d];
    for cmd in &mut pair {
        cmd.a[6] = 288;
    }
    assert!(crate::ffn_edge_bytes(&pair, 8 << 20).is_none());
}

#[test]
fn resident_pair_matches_standalone_w1_squared_relu_w2() {
    check_pair(
        crate::w8a8_relu2t16_lut(),
        Some(|bits| relu2_f32_approx(half_to_f32(bits))),
    );
}

const K: usize = 768;
const O: usize = 4096;

// Deterministic synthetic fixture. Use original weights for the FP32 reference
// so both weight and activation quantization contribute to the measured error.
#[test]
fn signed_vs_unsigned_fp32_cosine() {
    check_pair(crate::w8a8_relu2t16_lut(), None);
}

fn check_pair(lut: Vec<u8>, activate: Option<fn(u16) -> u16>) {
    const B: usize = 256;
    let mut emu = Emu::with_moe_caps(8 << 20, 1, CAPS_ALL);
    let mut seed = 145;
    let mut weights = |o: usize, k: usize| {
        let weights: Vec<_> = (0..o * k).map(|_| rand_f(&mut seed, 0.25)).collect();
        let mut bytes = vec![0; w8a8_weight_bytes(o as u32, k as u32, B as u32)];
        crate::wfmt::pack_w8a8_from_f32(&mut bytes, &weights, o, k, B, false);
        (bytes, weights)
    };
    let (mut first, up) = weights(O, K);
    let (second, down) = weights(K, O);
    let aux = first.len() as u32;
    first.extend(lut);
    let mut upload = |data: &[u8]| {
        let buf = emu.alloc(0, round_up(data.len())).unwrap();
        // SAFETY: this fresh allocation covers the source byte count.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), buf.ptr, data.len()) };
        buf
    };
    let w1 = upload(&first);
    let w2 = upload(&second);
    let x = emu.alloc(0, 256 * K * 2).unwrap();
    let mid = emu.alloc(0, 256 * O * 2).unwrap();
    let y = emu.alloc(0, 256 * K * 2).unwrap();
    let cmd = emu.alloc(0, 4096).unwrap();
    let input: Vec<_> = (0..256 * K)
        .map(|_| f32_to_half(rand_f(&mut seed, 3.0)))
        .collect();
    write_u16(&x, 0, &input);
    let sizes: &[usize] = if activate.is_some() {
        &[64, 128, 256]
    } else {
        &[256]
    };
    for &t in sizes {
        let g = GemmW8a8Args {
            x_slot: x.slot,
            w_slot: w1.slot,
            y_slot: mid.slot,
            t: t as u32,
            k: K as u32,
            o: O as u32,
            k_blk: B as u32,
            ..Default::default()
        };
        let d = GemmW8a8Args {
            x_slot: mid.slot,
            w_slot: w2.slot,
            y_slot: y.slot,
            k: O as u32,
            o: K as u32,
            flags: W8A8_F_X_TILES,
            ..g
        };
        let run = |emu: &mut Emu, d: &GemmW8a8Args| {
            let pair = [BatchCmd::gemm_w8a8_relu2(&g, aux), BatchCmd::gemm_w8a8(d)];
            assert_eq!(crate::ffn_edge_bytes(&pair, 8 << 20), Some(2 * t * O));
            // SAFETY: two aligned 64-byte wire records fit the 4 KiB command slot.
            unsafe { std::ptr::copy_nonoverlapping(pair.as_ptr(), cmd.ptr.cast(), 2) };
            let poison = vec![0x7e01; t * O];
            write_u16(&mid, 0, &poison);
            write_u16(&y, 0, &vec![0; t * K]);
            emu.batch(
                0,
                &BatchArgs {
                    cmd_slot: cmd.slot,
                    cmd_off: 0,
                    count: 2,
                    flags: crate::BATCH_F_VTCM_FFN,
                },
            )
            .unwrap();
            assert_eq!(read_u16(&mid, 0, t * O), poison);
            assert!(emu.ffn_edge.is_none());
            read_u16(&y, 0, t * K)
        };
        let Some(activate) = activate else {
            let signed = run(&mut emu, &d);
            let unsigned = run(
                &mut emu,
                &GemmW8a8Args {
                    flags: d.flags | W8A8_F_X_NONNEG,
                    ..d
                },
            );
            check_cosines(&input, &up, &down, &signed, &unsigned);
            return;
        };
        emu.gemm_w8a8(0, &g).unwrap();
        let reference: Vec<_> = read_u16(&mid, 0, t * O).into_iter().map(activate).collect();
        emu.gemm_w8a8_with_aux(
            0,
            &GemmW8a8Args {
                flags: W8A8_F_RELU2T16,
                ..g
            },
            aux,
        )
        .unwrap();
        let standalone_mid = read_u16(&mid, 0, t * O);
        assert!(standalone_mid.contains(&0) && standalone_mid.iter().any(|&v| v != 0));
        // Standalone W1 (FP16-rounded) -> relu2 agrees within 1-2 ULP (no double-round in fused/RELU2T16).
        let max_mid_diff = standalone_mid
            .iter()
            .zip(&reference)
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max()
            .unwrap();
        assert!(max_mid_diff <= 2, "max_mid_diff={max_mid_diff}");
        emu.gemm_w8a8(0, &d).unwrap();
        let expected = read_u16(&y, 0, t * K);
        assert!(expected.iter().any(|&v| v != 0));
        assert_eq!(run(&mut emu, &d), expected);
    }
}

fn check_cosines(input: &[u16], up: &[f32], down: &[f32], signed: &[u16], unsigned: &[u16]) {
    assert_eq!(input.len(), 256 * K);
    let dot = |x: &[f32], w: &[f32]| x.iter().zip(w).map(|(a, b)| a * b).sum::<f32>();
    let mut scores = [Vec::new(), Vec::new()];
    for (m, row) in input.as_chunks::<K>().0.iter().enumerate() {
        let x: Vec<_> = row.iter().copied().map(half_to_f32).collect();
        let hidden: Vec<_> = up
            .as_chunks::<K>()
            .0
            .iter()
            .map(|w| {
                let u = (16.0 * (dot(&x, w) / 16.0).tanh()).max(0.0);
                u * u
            })
            .collect();
        let reference: Vec<_> = down
            .as_chunks::<O>()
            .0
            .iter()
            .map(|w| dot(&hidden, w))
            .collect();
        for (values, rows) in [signed, unsigned].into_iter().zip(&mut scores) {
            let (mut xy, mut xx, mut yy) = (0.0, 0.0, 0.0);
            for (n, &v) in reference.iter().enumerate() {
                let tile = (m / 32) * (K / 32) + n / 32;
                let a = f64::from(half_to_f32(values[tile * TILE_ELMS + tile_idx(m, n)]));
                let b = f64::from(v);
                xy += a * b;
                xx += a * a;
                yy += b * b;
            }
            rows.push(xy / (xx * yy).sqrt());
        }
    }
    let stats = scores.map(|rows| {
        assert!(rows.iter().all(|s| s.is_finite()));
        (
            rows.iter().copied().fold(1.0, f64::min),
            rows.iter().sum::<f64>() / rows.len() as f64,
        )
    });
    for (mode, (min, mean)) in ["signed", "X_NONNEG"].into_iter().zip(stats) {
        eprintln!("{mode} min={min:.9} mean={mean:.9}");
    }
    assert!(stats[1].0 >= 0.9999 && stats[1].1 > stats[0].1);
}

fn check_single_cosine(input: &[u16], up: &[f32], down: &[f32], output: &[u16], label: &str) {
    let dot = |x: &[f32], w: &[f32]| x.iter().zip(w).map(|(a, b)| a * b).sum::<f32>();
    let mut rows = Vec::with_capacity(256);
    for (m, row) in input.as_chunks::<K>().0.iter().enumerate() {
        let x: Vec<_> = row.iter().copied().map(half_to_f32).collect();
        let hidden: Vec<_> = up
            .as_chunks::<K>()
            .0
            .iter()
            .map(|w| {
                let u = (16.0 * (dot(&x, w) / 16.0).tanh()).max(0.0);
                u * u
            })
            .collect();
        let reference: Vec<_> = down
            .as_chunks::<O>()
            .0
            .iter()
            .map(|w| dot(&hidden, w))
            .collect();
        let (mut xy, mut xx, mut yy) = (0.0, 0.0, 0.0);
        for (n, &v) in reference.iter().enumerate() {
            let tile = (m / 32) * (K / 32) + n / 32;
            let a = f64::from(half_to_f32(output[tile * TILE_ELMS + tile_idx(m, n)]));
            let b = f64::from(v);
            xy += a * b;
            xx += a * a;
            yy += b * b;
        }
        rows.push(xy / (xx * yy).sqrt());
    }
    assert!(rows.iter().all(|s| s.is_finite()));
    let min = rows.iter().copied().fold(1.0, f64::min);
    let mean = rows.iter().sum::<f64>() / rows.len() as f64;
    eprintln!("{label} min={min:.9} mean={mean:.9}");
    assert!(min >= 0.9999, "{label}: min={min:.9} < 0.9999");
}

#[test]
fn fused_2pass_relu2_and_2pass_nonneg_cosine() {
    const T: usize = 256;
    for (b1, fl1, b2, label) in [
        (768, 0, 512, "w1_768_3p_w2_512_2p_xu8"),
        (768, 0, 1024, "w1_768_3p_w2_1024_2p_xu8"),
        (
            256,
            W8A8_F_2PASS | W8A8_F_FWHT64,
            512,
            "w1_256_2p_fwht_w2_512_2p_xu8",
        ),
    ] {
        let fwht1 = fl1 & W8A8_F_FWHT64 != 0;
        let mut emu = Emu::with_moe_caps(8 << 20, 1, CAPS_ALL);
        let mut seed = 145;
        let mut weights = |o: usize, k: usize, kb: usize, fwht: bool| {
            let w: Vec<_> = (0..o * k).map(|_| rand_f(&mut seed, 0.25)).collect();
            let mut bytes = vec![0; w8a8_weight_bytes(o as u32, k as u32, kb as u32)];
            crate::wfmt::pack_w8a8_from_f32(&mut bytes, &w, o, k, kb, fwht);
            (bytes, w)
        };
        let (mut first, up) = weights(O, K, b1, fwht1);
        let (second, down) = weights(K, O, b2, false);
        let aux = first.len() as u32;
        first.extend(vec![0u8; W8A8_LUT_BYTES]);
        let mut upload = |data: &[u8]| {
            let buf = emu.alloc(0, round_up(data.len())).unwrap();
            // SAFETY: fresh allocation covers the source byte count.
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), buf.ptr, data.len()) };
            buf
        };
        let w1 = upload(&first);
        let w2 = upload(&second);
        let x = emu.alloc(0, T * K * 2).unwrap();
        let mid = emu.alloc(0, T * O * 2).unwrap();
        let y = emu.alloc(0, T * K * 2).unwrap();
        let cmd = emu.alloc(0, 4096).unwrap();
        let input: Vec<_> = (0..T * K)
            .map(|_| f32_to_half(rand_f(&mut seed, 3.0)))
            .collect();
        write_u16(&x, 0, &input);
        let g = GemmW8a8Args {
            x_slot: x.slot,
            w_slot: w1.slot,
            y_slot: mid.slot,
            t: T as u32,
            k: K as u32,
            o: O as u32,
            k_blk: b1 as u32,
            flags: fl1,
            ..Default::default()
        };
        let d = GemmW8a8Args {
            x_slot: mid.slot,
            w_slot: w2.slot,
            y_slot: y.slot,
            t: T as u32,
            k: O as u32,
            o: K as u32,
            k_blk: b2 as u32,
            flags: W8A8_F_X_TILES | W8A8_F_X_NONNEG | W8A8_F_2PASS,
            ..Default::default()
        };
        let pair = [BatchCmd::gemm_w8a8_relu2(&g, aux), BatchCmd::gemm_w8a8(&d)];
        assert_eq!(crate::ffn_edge_bytes(&pair, 8 << 20), Some(2 * T * O));
        // SAFETY: two 64-byte commands fit the 4 KiB command buffer.
        unsafe { std::ptr::copy_nonoverlapping(pair.as_ptr(), cmd.ptr.cast(), 2) };
        let poison = vec![0x7e01; T * O];
        write_u16(&mid, 0, &poison);
        write_u16(&y, 0, &vec![0; T * K]);
        emu.batch(
            0,
            &BatchArgs {
                cmd_slot: cmd.slot,
                cmd_off: 0,
                count: 2,
                flags: crate::BATCH_F_VTCM_FFN,
            },
        )
        .unwrap();
        assert_eq!(read_u16(&mid, 0, T * O), poison);
        let fused = read_u16(&y, 0, T * K);
        check_single_cosine(&input, &up, &down, &fused, label);
    }
}
