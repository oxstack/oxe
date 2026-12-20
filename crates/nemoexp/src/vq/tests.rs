use super::*;

fn xorshift32(seed: &mut u32) -> u32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 17;
    *seed ^= *seed << 5;
    *seed
}

fn rand_f32(seed: &mut u32) -> f32 {
    (xorshift32(seed) as i32) as f32 / (i32::MAX as f32)
}

#[test]
fn codebooks_valid_and_antipodal_prenegated() {
    let raw: [u8; CODEBOOKS_BYTES] = std::array::from_fn(|i| DEFAULT_CODEBOOKS[i] as u8);
    let cb = validate_codebooks(&raw).unwrap();
    assert_eq!(cb, DEFAULT_CODEBOOKS);
    // Reject -128
    let mut bad = raw;
    bad[0] = (-128i8) as u8;
    assert!(validate_codebooks(&bad).is_err());
    // Reject broken preneg invariant
    let mut bad2 = raw;
    let off = VqRate::Vq3Anti4.cb_offset() + 16;
    bad2[off] = bad2[off].wrapping_add(1);
    assert!(validate_codebooks(&bad2).is_err());
}

#[test]
fn dead_neuron_compaction_strips_pos_and_neg_zero() {
    let mut seed = 101u32;
    let mut raw = vec![0u8; RAW_EXPERT_BYTES];
    let (up, down) = raw.split_at_mut(RAW_EXPERT_BYTES / 2);
    let up_rb = NANO.latent / 32 * 17;
    let dn_rb = NANO.hidden / 32 * 17;
    // Fill every entry with non-zero code 1 (+1.0) and exponent 127 (2^0)
    for row in up.chunks_exact_mut(up_rb) {
        for blk in row.as_chunks_mut::<17>().0 {
            blk[0] = 127;
            blk[1..].fill(0x11);
        }
    }
    for row in down.chunks_exact_mut(dn_rb) {
        for blk in row.as_chunks_mut::<17>().0 {
            blk[0] = 127;
            blk[1..].fill(0x11);
        }
    }
    // Make neuron 0 dead via W1 all +0.0 (code 0)
    for blk in up[..up_rb].as_chunks_mut::<17>().0 {
        blk[1..].fill(0x00);
    }
    // Make neuron 7 dead via W1 all mixed +0.0 / -0.0 (codes 0 and 8!)
    for blk in up[7 * up_rb..8 * up_rb].as_chunks_mut::<17>().0 {
        blk[1..].fill(0x80);
    }
    // Make neuron 15 dead via W2 column all -0.0 (code 8!)
    for row in down.chunks_exact_mut(dn_rb) {
        let blk = &mut row[..17]; // c=15 -> nibble 15 (low nibble of byte 1+15)
        blk[1 + 15] = (blk[1 + 15] & 0xf0) | 0x08;
    }
    // Make neuron 19 dead via W2 column all +0.0 (code 0)
    for row in down.chunks_exact_mut(dn_rb) {
        let blk = &mut row[..17]; // c=19 -> high nibble of byte 1+3
        blk[1 + 3] &= 0x0f;
    }
    // Make neuron 4095 dead via W1 all -0.0
    for blk in up[4095 * up_rb..4096 * up_rb].as_chunks_mut::<17>().0 {
        blk[1..].fill(0x88);
    }

    let (live, dead) = compact_dead_neurons(&raw, None);
    assert_eq!(dead, 5);
    assert_eq!(live.len(), NANO.hidden - 5);
    for d in [0, 7, 15, 19, 4095] {
        assert!(!live.contains(&d), "dead neuron {d} was not stripped");
    }
    // Also verify all-zero expert gives n_live_g == 0 and empty blob
    let all_neg_zero = {
        let mut r = vec![0u8; RAW_EXPERT_BYTES];
        for b in &mut r {
            *b = if xorshift32(&mut seed) & 1 == 0 {
                0x88
            } else {
                0x00
            };
        }
        // Keep exponents arbitrary (zero nibble ignores exponent!)
        r
    };
    let (blob, n_live_g, dead_all) = pack_expert(
        &all_neg_zero,
        VqRate::Vq4Anti6,
        VqRate::Vq4Anti6,
        &DEFAULT_CODEBOOKS,
        None,
    )
    .unwrap();
    assert!(blob.is_empty());
    assert_eq!(n_live_g, 0);
    assert_eq!(dead_all, NANO.hidden);
}

#[test]
fn w1_arm64_zero_ulp_parity_all_rates_and_widths() {
    let mut seed = 0x1234_5678u32;
    let mut prepared = PreparedX::new();
    let mut rot = vec![0.0f32; 8 * NANO.latent];
    for v in &mut rot {
        *v = rand_f32(&mut seed) * 3.0;
    }
    #[cfg(all(
        nemo_stq_asm,
        not(feature = "portable-stq"),
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    ))]
    let before = NATIVE_W1_CALLS.load(Ordering::Relaxed);

    for rate in ALL_RATES {
        for &n_live_g in &[0usize, 1, 3, 17] {
            let w_pay: Vec<u8> = (0..n_live_g * rate.group_bytes())
                .map(|_| xorshift32(&mut seed) as u8)
                .collect();
            let w_sc: Vec<u8> = (0..n_live_g * 4)
                .flat_map(|i| {
                    let v = match i % 11 {
                        0 => f16::ZERO,
                        1 => f16::NEG_ZERO,
                        2 => f16::from_bits(1), // subnormal
                        _ => f16::from_f32(rand_f32(&mut seed) * 0.25),
                    };
                    v.to_le_bytes()
                })
                .collect();
            for m in 1..=8 {
                prepared.prepare(rate, &rot, m);
                let stride = n_live_g * 4 + 3; // test non-trivial row stride!
                let mut got = vec![42.0f32; m * stride.max(1)];
                let mut expected = got.clone();
                call_w1(
                    rate,
                    &w_pay,
                    &prepared,
                    &mut got,
                    &DEFAULT_CODEBOOKS,
                    &w_sc,
                    n_live_g,
                    stride,
                );
                w1_ref(
                    rate,
                    &w_pay,
                    &prepared,
                    &mut expected,
                    &DEFAULT_CODEBOOKS,
                    &w_sc,
                    n_live_g,
                    stride,
                );
                assert_eq!(
                    bytemuck::cast_slice::<f32, u32>(&got),
                    bytemuck::cast_slice::<f32, u32>(&expected),
                    "W1 0-ULP mismatch rate={} m={m} n_live_g={n_live_g}",
                    rate.name()
                );
            }
        }
    }
    #[cfg(all(
        nemo_stq_asm,
        not(feature = "portable-stq"),
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    ))]
    assert!(
        NATIVE_W1_CALLS.load(Ordering::Relaxed) > before,
        "expected handwritten ARM64 W1 kernel calls"
    );
}

#[test]
fn w2_arm64_zero_ulp_parity_all_rates_and_widths() {
    let mut seed = 0x8765_4321u32;
    let n_cols = 80usize;
    #[cfg(all(
        nemo_stq_asm,
        not(feature = "portable-stq"),
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    ))]
    let before = NATIVE_W2_CALLS.load(Ordering::Relaxed);

    for rate in ALL_RATES {
        let p768 = rate.payload768();
        let w_pay: Vec<u8> = (0..n_cols * p768)
            .map(|_| xorshift32(&mut seed) as u8)
            .collect();
        let w2_sc: Vec<u8> = (0..n_cols)
            .flat_map(|i| {
                let v = match i % 13 {
                    0 => f16::ZERO,
                    1 => f16::NEG_ZERO,
                    2 => f16::from_bits(3),
                    _ => f16::from_f32(rand_f32(&mut seed) * 0.2),
                };
                v.to_le_bytes()
            })
            .collect();

        // 1) M=1 register-resident path (empty, 1, 17, 64 cols)
        for &count in &[0usize, 1, 17, 64] {
            let cols: Vec<u32> = (0..count).map(|i| ((i * 7 + 3) % n_cols) as u32).collect();
            let vals: Vec<f32> = (0..count)
                .map(|i| match i % 7 {
                    0 => 0.0,
                    1 => -0.0,
                    _ => (rand_f32(&mut seed) + 1.0) * 0.5,
                })
                .collect();
            let mut got: Vec<f32> = (0..NANO.latent)
                .map(|_| rand_f32(&mut seed) * 0.01)
                .collect();
            let mut expected = got.clone();
            flush_w2_m1(
                rate,
                &w_pay,
                &cols,
                &vals,
                &mut got,
                &DEFAULT_CODEBOOKS,
                &w2_sc,
            );
            for (&c, &h) in cols.iter().zip(&vals) {
                let ci = c as usize;
                let sc = f16::from_le_bytes([w2_sc[ci * 2], w2_sc[ci * 2 + 1]]).to_f32();
                w2_col_ref(
                    rate,
                    &w_pay[ci * p768..][..p768],
                    sc,
                    &DEFAULT_CODEBOOKS,
                    &[0],
                    &[h],
                    &mut expected,
                );
            }
            assert_eq!(
                bytemuck::cast_slice::<f32, u32>(&got),
                bytemuck::cast_slice::<f32, u32>(&expected),
                "W2 M1 0-ULP mismatch rate={} count={count}",
                rate.name()
            );
        }

        // 2) M=2..=4 SparseCol batch
        {
            let mut batch = Vec::new();
            for i in 0..32usize {
                let ci = (i * 5 + 1) % n_cols;
                let n = (i % 4) + 1;
                let mut off = [0u16; 4];
                let mut val = [0.0f32; 4];
                for r in 0..n {
                    off[r] = (((i + r) % 4) * NANO.latent * 4) as u16;
                    val[r] = (rand_f32(&mut seed) + 1.0) * 0.3;
                }
                batch.push(SparseCol {
                    col_idx: ci as u32,
                    n: n as u32,
                    off,
                    val,
                });
            }
            let mut got: Vec<f32> = (0..4 * NANO.latent)
                .map(|_| rand_f32(&mut seed) * 0.01)
                .collect();
            let mut expected = got.clone();
            flush_w2_batch(rate, &w_pay, &batch, &mut got, &DEFAULT_CODEBOOKS, &w2_sc);
            for col in &batch {
                let ci = col.col_idx as usize;
                let n = col.n as usize;
                let sc = f16::from_le_bytes([w2_sc[ci * 2], w2_sc[ci * 2 + 1]]).to_f32();
                let offs: [usize; 4] = std::array::from_fn(|i| col.off[i] as usize);
                w2_col_ref(
                    rate,
                    &w_pay[ci * p768..][..p768],
                    sc,
                    &DEFAULT_CODEBOOKS,
                    &offs[..n],
                    &col.val[..n],
                    &mut expected,
                );
            }
            assert_eq!(
                bytemuck::cast_slice::<f32, u32>(&got),
                bytemuck::cast_slice::<f32, u32>(&expected),
                "W2 batch4 0-ULP mismatch rate={}",
                rate.name()
            );
        }

        // 3) M=5..=8 SparseCol8 batch
        {
            let mut batch = Vec::new();
            for i in 0..24usize {
                let ci = (i * 3 + 2) % n_cols;
                let n = (i % 8) + 1;
                let mut off = [0u16; 8];
                let mut val = [0.0f32; 8];
                for r in 0..n {
                    off[r] = (((i + r) % 8) * NANO.latent * 4) as u16;
                    val[r] = (rand_f32(&mut seed) + 1.0) * 0.25;
                }
                batch.push(SparseCol8 {
                    col_idx: ci as u32,
                    n: n as u32,
                    off,
                    val,
                });
            }
            let mut got: Vec<f32> = (0..8 * NANO.latent)
                .map(|_| rand_f32(&mut seed) * 0.01)
                .collect();
            let mut expected = got.clone();
            flush_w2_batch8(rate, &w_pay, &batch, &mut got, &DEFAULT_CODEBOOKS, &w2_sc);
            for col in &batch {
                let ci = col.col_idx as usize;
                let n = col.n as usize;
                let sc = f16::from_le_bytes([w2_sc[ci * 2], w2_sc[ci * 2 + 1]]).to_f32();
                let offs: [usize; 8] = std::array::from_fn(|i| col.off[i] as usize);
                w2_col_ref(
                    rate,
                    &w_pay[ci * p768..][..p768],
                    sc,
                    &DEFAULT_CODEBOOKS,
                    &offs[..n],
                    &col.val[..n],
                    &mut expected,
                );
            }
            assert_eq!(
                bytemuck::cast_slice::<f32, u32>(&got),
                bytemuck::cast_slice::<f32, u32>(&expected),
                "W2 batch8 0-ULP mismatch rate={}",
                rate.name()
            );
        }
    }
    #[cfg(all(
        nemo_stq_asm,
        not(feature = "portable-stq"),
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    ))]
    assert!(
        NATIVE_W2_CALLS.load(Ordering::Relaxed) > before,
        "expected handwritten ARM64 W2 kernel calls"
    );
}

#[test]
fn pack_roundtrip_full_resident_ring_fallback_and_corruption() {
    let tmp = tempfile::tempdir().unwrap();
    let mut plan = crate::engine::mini::stq_plan();
    for (_, w) in &mut plan.blocks {
        w.experts.truncate(10);
    }
    let block = keys(&plan).next().unwrap() / NANO.experts;
    let mut seed = 77u32;
    let mut raw_experts = Vec::new();
    for _ in 0..10 {
        let mut raw = vec![0u8; RAW_EXPERT_BYTES];
        let (up, down) = raw.split_at_mut(RAW_EXPERT_BYTES / 2);
        for mat in [&mut *up, &mut *down] {
            for blk in mat.as_chunks_mut::<17>().0 {
                blk[0] = 124;
                for b in &mut blk[1..] {
                    *b = xorshift32(&mut seed) as u8;
                }
            }
        }
        // Zero out 12 rows in W1 to exercise live compaction
        let up_rb = NANO.latent / 32 * 17;
        for blk in up[..12 * up_rb].as_chunks_mut::<17>().0 {
            blk[1..].fill(0x80);
        }
        raw_experts.push(raw);
    }
    let path = tmp.path().join("model.oxq2h");
    // Asymmetric W1/W2 rates exercised directly!
    write_records(
        &plan,
        &path,
        &DEFAULT_CODEBOOKS,
        0.0,
        |k| {
            Ok(match k % 3 {
                0 => (VqRate::Vq2_4, VqRate::Vq3Anti4),
                1 => (VqRate::Vq3_6, VqRate::Vq4Anti6),
                _ => (VqRate::Vq4Anti6, VqRate::Vq4_6),
            })
        },
        |k| Ok(raw_experts[k % 10].clone()),
    )
    .unwrap();
    assert!(is_oxq2h(&path));

    let (mut store, _) = VqStore::validated(&path, &plan, 4, 8).unwrap();
    let mut arena = vec![0u8; store.payload_bytes()];
    let latent = vec![vec![0.1f32; NANO.latent]; 4];
    let ids: Vec<usize> = (0..10).cycle().take(40).collect();
    let weights = vec![0.1f32; 40];
    let mut sum_full = vec![vec![0.0f32; NANO.latent]; 4];
    let mut stats = crate::stats::Stats::default();
    store
        .run(
            &mut arena,
            block,
            &ids,
            &weights,
            &latent,
            &mut sum_full,
            &mut stats,
            None,
        )
        .unwrap();
    assert!(store.full_resident);
    assert_eq!(stats.stq_misses, 0);
    assert!(sum_full.iter().flatten().all(|v| v.is_finite()));
    assert!(store.stats(arena.len()).contains("oxq2h_full_resident=1"));

    // Ring fallback (arena holds only 3 experts) produces bit-identical output!
    let (mut ring_store, _) = VqStore::validated(&path, &plan, 4, 8).unwrap();
    let max_one = ring_store
        .entries
        .iter()
        .flatten()
        .map(|e| e.byte_len)
        .max()
        .unwrap();
    let mut small = vec![0u8; max_one * 3];
    let mut sum_ring = vec![vec![0.0f32; NANO.latent]; 4];
    let mut stats_r = crate::stats::Stats::default();
    ring_store
        .run(
            &mut small,
            block,
            &ids,
            &weights,
            &latent,
            &mut sum_ring,
            &mut stats_r,
            None,
        )
        .unwrap();
    assert!(!ring_store.full_resident);
    assert_eq!(stats_r.stq_misses, 10);
    assert_eq!(sum_full, sum_ring);

    // Shrinking a full-resident store below total_payload must invalidate every offset
    // before dropping full_resident, so subsequent fetch/run refills via ring safely.
    store.resize(arena.len());
    assert!(store.full_resident);
    let shrunk_len = max_one * 3;
    store.resize(shrunk_len);
    assert!(!store.full_resident);
    assert!(!store.preload_attempted);
    assert!(store.entries.iter().flatten().all(|e| e.resident.is_none()));
    for id in 0..10 {
        assert!(!store.is_resident(block, id));
    }
    let mut sum_shrunk = vec![vec![0.0f32; NANO.latent]; 4];
    let mut stats_s = crate::stats::Stats::default();
    store
        .run(
            &mut arena[..shrunk_len],
            block,
            &ids,
            &weights,
            &latent,
            &mut sum_shrunk,
            &mut stats_s,
            None,
        )
        .unwrap();
    assert!(!store.full_resident);
    assert_eq!(stats_s.stq_misses, 10);
    assert_eq!(sum_full, sum_shrunk);

    // Reject invalid n_salient_g > n_live_g cleanly
    let bad_path = tmp.path().join("bad_salient.oxq2h");
    let mut bytes = std::fs::read(&path).unwrap();
    let salient_off = HEADER_PREFIX_BYTES + CODEBOOKS_BYTES + 10;
    bytes[salient_off..salient_off + 2].copy_from_slice(&2000u16.to_le_bytes());
    let h_end = header_total_bytes(10) - 32;
    let new_hash = blake3::hash(&bytes[..h_end]);
    bytes[h_end..h_end + 32].copy_from_slice(new_hash.as_bytes());
    std::fs::write(&bad_path, &bytes).unwrap();
    assert!(VqStore::validated(&bad_path, &plan, 4, 8).is_err());

    // OXQ2H-TITAN (14% Q4_HAD block-256 head + 86% OXVQ4-6 body) full roundtrip & zero-miss!
    let titan_path = tmp.path().join("titan.oxq2h");
    write_records(
        &plan,
        &titan_path,
        &DEFAULT_CODEBOOKS,
        0.14,
        |_| Ok((VqRate::Vq4_6, VqRate::Vq4_6)),
        |k| Ok(raw_experts[k % 10].clone()),
    )
    .unwrap();
    let (mut tstore, _) = VqStore::validated(&titan_path, &plan, 4, 8).unwrap();
    let mut tarena = vec![0u8; tstore.payload_bytes()];
    let mut tsum_m1 = vec![vec![0.0f32; NANO.latent]; 1];
    let mut tsum_m4 = vec![vec![0.0f32; NANO.latent]; 4];
    let mut tstats = crate::stats::Stats::default();
    tstore
        .run(
            &mut tarena,
            block,
            &ids[..10],
            &weights[..10],
            &latent[..1],
            &mut tsum_m1,
            &mut tstats,
            None,
        )
        .unwrap();
    assert!(tstore.full_resident);
    assert_eq!(tstats.stq_misses, 0);
    assert!(tsum_m1.iter().flatten().all(|v| v.is_finite()));
    tstore
        .run(
            &mut tarena,
            block,
            &ids,
            &weights,
            &latent,
            &mut tsum_m4,
            &mut tstats,
            None,
        )
        .unwrap();
    assert_eq!(tstats.stq_misses, 0);
    assert!(tsum_m4.iter().flatten().all(|v| v.is_finite()));

    // Reject flipped payload byte
    let corrupt_path = tmp.path().join("corrupt.oxq2h");
    let mut bytes2 = std::fs::read(&path).unwrap();
    let last = bytes2.len() - 1;
    bytes2[last] ^= 0x01;
    std::fs::write(&corrupt_path, &bytes2).unwrap();
    let (mut cstore, _) = VqStore::validated(&corrupt_path, &plan, 4, 8).unwrap();
    let mut carena = vec![0u8; cstore.payload_bytes()];
    assert!(cstore
        .run(
            &mut carena,
            block,
            &ids,
            &weights,
            &latent,
            &mut sum_full,
            &mut stats,
            None,
        )
        .is_err());
}

#[test]
fn q4h_head_arm64_zero_ulp_parity_all_widths() {
    let mut seed = 0xfeed_faceu32;
    let mut prepared = PreparedX::new();
    let mut rot = vec![0.0f32; 8 * NANO.latent];
    for v in &mut rot {
        *v = rand_f32(&mut seed) * 2.5;
    }
    for &n_hi_g in &[0usize, 1, 5, 16] {
        let w_pay: Vec<u8> = (0..n_hi_g * Q4H_GROUP_BYTES)
            .map(|_| xorshift32(&mut seed) as u8)
            .collect();
        let w_sc: Vec<u8> = (0..n_hi_g * 12)
            .flat_map(|i| {
                let v = match i % 11 {
                    0 => f16::ZERO,
                    1 => f16::NEG_ZERO,
                    _ => f16::from_f32(rand_f32(&mut seed) * 0.2),
                };
                v.to_le_bytes()
            })
            .collect();
        for m in 1..=8 {
            prepared.prepare(VqRate::Vq4_6, &rot, m);
            let stride = n_hi_g * 4 + 3;
            let mut got = vec![7.0f32; m * stride.max(1)];
            let mut expected = got.clone();
            call_q4h_w1(&w_pay, &prepared, &mut got, &w_sc, n_hi_g, stride);
            q4h_w1_ref(&w_pay, &prepared, &mut expected, &w_sc, n_hi_g, stride);
            assert_eq!(
                bytemuck::cast_slice::<f32, u32>(&got),
                bytemuck::cast_slice::<f32, u32>(&expected),
                "Q4H W1 0-ULP mismatch m={m} n_hi_g={n_hi_g}"
            );
        }
    }
    let n_cols = 70usize;
    let w2_pay: Vec<u8> = (0..n_cols * Q4H_COL_BYTES)
        .map(|_| xorshift32(&mut seed) as u8)
        .collect();
    let w2_sc: Vec<u8> = (0..n_cols * 3)
        .flat_map(|i| {
            let v = match i % 9 {
                0 => f16::ZERO,
                1 => f16::NEG_ZERO,
                _ => f16::from_f32(rand_f32(&mut seed) * 0.15),
            };
            v.to_le_bytes()
        })
        .collect();
    let cols: Vec<u32> = (0..64).map(|i| (i * 3 % n_cols) as u32).collect();
    let vals: Vec<f32> = (0..64).map(|_| (rand_f32(&mut seed) + 1.0) * 0.4).collect();
    let mut got: Vec<f32> = (0..NANO.latent)
        .map(|_| rand_f32(&mut seed) * 0.01)
        .collect();
    let mut expected = got.clone();
    flush_q4h_w2_m1(&w2_pay, &cols, &vals, &mut got, &w2_sc);
    for (&c, &h) in cols.iter().zip(&vals) {
        let ci = c as usize;
        let sc: [f32; 3] = std::array::from_fn(|b| {
            f16::from_le_bytes([w2_sc[ci * 6 + b * 2], w2_sc[ci * 6 + b * 2 + 1]]).to_f32()
        });
        q4h_w2_col_ref(
            &w2_pay[ci * Q4H_COL_BYTES..][..Q4H_COL_BYTES],
            &sc,
            &[0],
            &[h],
            &mut expected,
        );
    }
    assert_eq!(
        bytemuck::cast_slice::<f32, u32>(&got),
        bytemuck::cast_slice::<f32, u32>(&expected),
        "Q4H W2 M1 0-ULP mismatch"
    );
    let batch4: Vec<SparseCol> = (0..20)
        .map(|i| {
            let n = (i % 4) + 1;
            let mut off = [0u16; 4];
            let mut val = [0.0f32; 4];
            for r in 0..n {
                off[r] = (((i + r) % 4) * NANO.latent * 4) as u16;
                val[r] = (rand_f32(&mut seed) + 1.0) * 0.3;
            }
            SparseCol {
                col_idx: (i * 3 % n_cols) as u32,
                n: n as u32,
                off,
                val,
            }
        })
        .collect();
    let mut got4: Vec<f32> = (0..4 * NANO.latent)
        .map(|_| rand_f32(&mut seed) * 0.01)
        .collect();
    let mut exp4 = got4.clone();
    flush_q4h_w2_batch(&w2_pay, &batch4, &mut got4, &w2_sc);
    for col in &batch4 {
        let ci = col.col_idx as usize;
        let n = col.n as usize;
        let sc: [f32; 3] = std::array::from_fn(|b| {
            f16::from_le_bytes([w2_sc[ci * 6 + b * 2], w2_sc[ci * 6 + b * 2 + 1]]).to_f32()
        });
        let offs: [usize; 4] = std::array::from_fn(|i| col.off[i] as usize);
        q4h_w2_col_ref(
            &w2_pay[ci * Q4H_COL_BYTES..][..Q4H_COL_BYTES],
            &sc,
            &offs[..n],
            &col.val[..n],
            &mut exp4,
        );
    }
    assert_eq!(
        bytemuck::cast_slice::<f32, u32>(&got4),
        bytemuck::cast_slice::<f32, u32>(&exp4),
        "Q4H W2 batch4 0-ULP mismatch"
    );
    let batch8: Vec<SparseCol8> = (0..20)
        .map(|i| {
            let n = (i % 8) + 1;
            let mut off = [0u16; 8];
            let mut val = [0.0f32; 8];
            for r in 0..n {
                off[r] = (((i + r) % 8) * NANO.latent * 4) as u16;
                val[r] = (rand_f32(&mut seed) + 1.0) * 0.25;
            }
            SparseCol8 {
                col_idx: (i * 3 % n_cols) as u32,
                n: n as u32,
                off,
                val,
            }
        })
        .collect();
    let mut got8: Vec<f32> = (0..8 * NANO.latent)
        .map(|_| rand_f32(&mut seed) * 0.01)
        .collect();
    let mut exp8 = got8.clone();
    flush_q4h_w2_batch8(&w2_pay, &batch8, &mut got8, &w2_sc);
    for col in &batch8 {
        let ci = col.col_idx as usize;
        let n = col.n as usize;
        let sc: [f32; 3] = std::array::from_fn(|b| {
            f16::from_le_bytes([w2_sc[ci * 6 + b * 2], w2_sc[ci * 6 + b * 2 + 1]]).to_f32()
        });
        let offs: [usize; 8] = std::array::from_fn(|i| col.off[i] as usize);
        q4h_w2_col_ref(
            &w2_pay[ci * Q4H_COL_BYTES..][..Q4H_COL_BYTES],
            &sc,
            &offs[..n],
            &col.val[..n],
            &mut exp8,
        );
    }
    assert_eq!(
        bytemuck::cast_slice::<f32, u32>(&got8),
        bytemuck::cast_slice::<f32, u32>(&exp8),
        "Q4H W2 batch8 0-ULP mismatch"
    );
}

#[test]
#[ignore = "native Oryon OXQ2H SQNR & M=1..8 latency receipt"]
fn bench_oxq2h_vs_mxfp4() {
    use std::time::Instant;
    let mut seed = 73u32;
    let base: Vec<f32> = (0..NANO.latent)
        .map(|_| (xorshift32(&mut seed) as u8 as f32 - 127.5) / 74.0)
        .collect();
    let latent: Vec<crate::Row> = (0..8)
        .map(|_| {
            base.iter()
                .map(|x| x + (xorshift32(&mut seed) as u8 as f32 - 127.5) / 370.0)
                .collect()
        })
        .collect();
    let mut raw_experts = Vec::new();
    for _ in 0..4 {
        let mut raw = vec![0u8; RAW_EXPERT_BYTES];
        let (up, down) = raw.split_at_mut(RAW_EXPERT_BYTES / 2);
        for (mat, n) in [(up, NANO.latent), (down, NANO.hidden)] {
            let mut x = vec![0.0f32; n];
            for row in mat.chunks_exact_mut(n / 32 * 17) {
                for v in &mut x {
                    let g = (xorshift32(&mut seed) as u8 as f32
                        + xorshift32(&mut seed) as u8 as f32
                        + xorshift32(&mut seed) as u8 as f32
                        - 382.5)
                        / (128.0 * (n as f32).sqrt());
                    *v = g;
                }
                if n == NANO.latent {
                    for (v, &a) in x.iter_mut().zip(&base) {
                        *v -= 0.85 * a / n as f32;
                    }
                }
                mxfp4::pack_row(&x, row).unwrap();
            }
        }
        raw_experts.push(raw);
    }

    for rate in ALL_RATES {
        let tmp = tempfile::tempdir().unwrap();
        let mut plan = crate::engine::mini::stq_plan();
        for (_, w) in &mut plan.blocks {
            w.experts.truncate(4);
        }
        let block = keys(&plan).next().unwrap() / NANO.experts;
        let path = tmp.path().join("bench.oxq2h");
        write_records(
            &plan,
            &path,
            &DEFAULT_CODEBOOKS,
            0.0,
            |_| Ok((rate, rate)),
            |k| Ok(raw_experts[k % 4].clone()),
        )
        .unwrap();
        let (mut store, _) = VqStore::validated(&path, &plan, 8, 8).unwrap();
        let mut arena = vec![0u8; store.payload_bytes()];
        store.ensure_full_resident(&mut arena).unwrap();

        // Measure W1+W2 reconstructed SQNR on expert 0
        let mut sig = 0.0f64;
        let mut err = 0.0f64;
        let blob = &arena[..store.entries[block * NANO.experts]
            .as_ref()
            .unwrap()
            .byte_len];
        let e = store.entries[block * NANO.experts].as_ref().unwrap();
        let n_live4 = e.n_live_g as usize * 4;
        let (w1_sc, rest) = blob.split_at(n_live4 * 2);
        let (_w2_sc, rest) = rest.split_at(n_live4 * 2);
        let (w1_pay, _w2_pay) = rest.split_at(e.n_live_g as usize * rate.group_bytes());
        let (live, _) = compact_dead_neurons(&raw_experts[0], None);
        let (up, _) = raw_experts[0].split_at(RAW_EXPERT_BYTES / 2);
        let up_rb = NANO.latent / 32 * 17;
        let cb = cb_slice(&DEFAULT_CODEBOOKS, rate);
        let cb_st = rate.cb_entries();
        let dim = rate.dim();
        for (pos, &c) in live.iter().enumerate() {
            let mut x = [0.0f32; NANO.latent];
            expand_mxfp4(&up[c * up_rb..(c + 1) * up_rb], &mut x);
            rotation::rotate(&mut x);
            let sc = f16::from_le_bytes([w1_sc[pos * 2], w1_sc[pos * 2 + 1]]).to_f32();
            let g = pos / 4;
            let r = pos % 4;
            let g_w = &w1_pay[g * rate.group_bytes()..][..rate.group_bytes()];
            for ch in 0..rate.n_chunks() {
                for b in 0..4 {
                    let blk_idx = ch * 4 + b;
                    let blk = &g_w[blk_idx * rate.block_bytes()..][..rate.block_bytes()];
                    for st in 0..4 {
                        for v_in in 0..4 {
                            let v = blk_idx * 16 + st * 4 + v_in;
                            let (mut idx, sgn) = decode_idx_at(rate, blk, st, r * 4 + v_in);
                            if rate == VqRate::Vq3Anti4 && sgn {
                                idx += 16;
                            }
                            let flip = rate == VqRate::Vq4Anti6 && sgn;
                            for d in 0..dim {
                                let mut wv = cb[d * cb_st + idx];
                                if flip {
                                    wv = wv.wrapping_neg();
                                }
                                let orig = x[v * dim + d] as f64;
                                let diff = orig - wv as f64 * sc as f64;
                                sig += orig * orig;
                                err += diff * diff;
                            }
                        }
                    }
                }
            }
        }
        let sqnr = 10.0 * (sig / err.max(1e-30)).log10();

        for &m in &[1usize, 4, 8] {
            let ids: Vec<usize> = (0..10 * m).map(|i| i % 4).collect();
            let weights = vec![0.1f32; ids.len()];
            let mut sum = vec![vec![0.0f32; NANO.latent]; m];
            let mut times = [0u128; 11];
            for r in 0..13 {
                let mut stats = crate::stats::Stats::default();
                for row in &mut sum {
                    row.fill(0.0);
                }
                let t0 = Instant::now();
                store
                    .run(
                        &mut arena,
                        block,
                        &ids,
                        &weights,
                        &latent[..m],
                        &mut sum,
                        &mut stats,
                        None,
                    )
                    .unwrap();
                if r >= 2 {
                    times[r - 2] = t0.elapsed().as_nanos();
                }
            }
            times.sort_unstable();
            println!(
                "OXQ2H {:<9} ({:.3} bpw) W1_SQNR={:.2}dB M={m} median={:.3}ms",
                rate.name(),
                rate.effective_bpw(),
                sqnr,
                times[5] as f64 / 1e6
            );
        }
    }
}
