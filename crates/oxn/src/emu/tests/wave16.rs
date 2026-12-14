use super::*;

// Keep the live and CPU fixtures identical. Compare each backend to its
// own standalone calls, since CPU FP rounding need not match HMX.
trait PassProbe: Backend {
    fn invokes(&self) -> Option<u64> {
        None
    }
    fn check_pass(&self, _stats: GemmStats, _hits: u32) {}
}

impl PassProbe for Emu {
    fn check_pass(&self, _: GemmStats, hits: u32) {
        assert_eq!(self.batch_reuses, hits);
        assert!(self.packed.is_none());
    }
}

#[cfg(feature = "device")]
impl PassProbe for crate::device::Device {
    fn invokes(&self) -> Option<u64> {
        Some(self.invoke_count())
    }
    fn check_pass(&self, stats: GemmStats, _: u32) {
        let peak = self.last_batch_vtcm().unwrap();
        assert!((1..=self.vtcm_bytes()).contains(&peak));
        assert!(stats.pcycles > 0);
        eprintln!(
            "Wave16 commands={} invokes=1 peak_kernel_vtcm_bytes={peak} {stats:?}",
            stats.r
        );
    }
}

fn verify_submit(be: &mut impl PassProbe, args: &BatchArgs, hits: u32) -> GemmStats {
    let before = be.invokes();
    let stats = be.batch(0, args).unwrap();
    assert_eq!(stats.r, args.count);
    if let Some(start) = before {
        assert_eq!(be.invokes().unwrap() - start, 1);
    }
    be.check_pass(stats, hits);
    stats
}

#[cfg(feature = "device")]
#[test]
#[ignore = "requires attended v73 device with Wave 16 skeleton"]
fn wave16_live_differential() {
    let mut device = crate::device::Device::open(1).unwrap();
    assert!(device.supports_full_pass());
    dependent_pass(&mut device);
    mixed_pass(&mut device, Shape::Small);
    mixed_pass(&mut device, Shape::Throughput);
    device.close().unwrap();
}

#[test]
fn wave16_all_256_dependent_projections_match_each_intermediate() {
    dependent_pass(&mut Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL));
}

#[expect(clippy::chunks_exact_to_as_chunks)]
fn dependent_pass(be: &mut impl PassProbe) {
    use crate::{BATCH_F_FULL_PASS, FULL_PASS_MAX};
    let store = be.alloc(0, FULL_PASS_MAX * 64).unwrap();
    let weights = be.alloc(0, 4096).unwrap();
    let arena = be.alloc(0, round_up((FULL_PASS_MAX + 1) * 2048)).unwrap();
    // Cyclic permutation keeps every layer finite and gives adjacent layers distinct outputs.
    let x: Vec<_> = (0..1024).map(|i| f32_to_half(i as f32)).collect();
    let mut w = [0; 1024];
    for n in 0..32 {
        w[32 * n + (n + 1) % 32] = f32_to_half(1.0);
    }
    write_u16(&arena, 0, &pack_x(&x, 32, 32));
    write_u16(&weights, 0, &pack_w(&w, 32, 32));
    let before = be.invokes();
    let mut reference_wall = 0.;
    let mut reference_cycles = 0;
    for i in 0..FULL_PASS_MAX {
        let op = GemmArgs {
            x_slot: arena.slot,
            x_off: i as u32 * 2048,
            w_slot: weights.slot,
            y_slot: arena.slot,
            y_off: (i + 1) as u32 * 2048,
            t: 32,
            k: 32,
            o: 32,
            ..Default::default()
        };
        let stats = be.gemm(0, &op).unwrap();
        reference_wall += stats.wall_s;
        reference_cycles += stats.pcycles;
        // SAFETY: fixed-size aligned store holds exactly FULL_PASS_MAX records.
        unsafe {
            store
                .ptr
                .cast::<BatchCmd>()
                .add(i)
                .write(BatchCmd::gemm(&op));
        }
    }
    if let Some(start) = before {
        assert_eq!(be.invokes().unwrap() - start, FULL_PASS_MAX as u64);
        eprintln!("Wave16 separate commands={FULL_PASS_MAX} invoke_wall_s={reference_wall} pcycles={reference_cycles}");
    }
    let reference = read_u16(&arena, 2048, FULL_PASS_MAX * 1024);
    assert_eq!(&reference[reference.len() - 1024..], pack_x(&x, 32, 32));
    write_u16(&arena, 2048, &vec![0; reference.len()]);
    let args = BatchArgs {
        cmd_slot: store.slot,
        count: FULL_PASS_MAX as u32,
        flags: BATCH_F_FULL_PASS,
        ..Default::default()
    };
    verify_submit(be, &args, 0);
    for (i, expected) in reference.chunks_exact(1024).enumerate() {
        assert_eq!(
            read_u16(&arena, 2048 * (i + 1), 1024),
            expected,
            "projection {i}"
        );
    }
}

#[test]
fn wave16_resident_siblings_dense_and_two_experts() {
    let mut emu = Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL);
    mixed_pass(&mut emu, Shape::Small);
    mixed_pass(&mut emu, Shape::MultiBlock);
}

#[test]
#[ignore = "full 1024-row CPU differential, hundreds of billions of scalar MACs"]
fn wave16_full_size_cpu_differential() {
    mixed_pass(
        &mut Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL),
        Shape::Throughput,
    );
}

#[test]
fn wave18_private_edge_multiblock() {
    mixed_pass(
        &mut Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL),
        Shape::Resident,
    );
}

#[cfg(feature = "device")]
#[test]
#[ignore = "requires attended v73 device with Wave 18 skeleton"]
fn wave18_live_differential() {
    let mut device = crate::device::Device::open(1).unwrap();
    assert!(device.supports_vtcm_ffn());
    mixed_pass(&mut device, Shape::Resident);
    device.close().unwrap();
}

enum Shape {
    Resident,
    Small,
    MultiBlock,
    Throughput,
}

// Fixed fixtures, no external dimensions. Even the live case packs one
// K-block of 32 output columns at a time (<= 256 KiB of f32 scratch).
fn mixed_pass(be: &mut impl PassProbe, shape: Shape) {
    use crate::BATCH_F_FULL_PASS;
    let (rows, width, ff, expert_ff, nexp): (usize, usize, usize, usize, usize) = match shape {
        // Odd final row tile, five down K-blocks and a short final column strip.
        Shape::Resident => (96, 128, 640, 64, 3),
        Shape::Small => (64, 64, 64, 64, 2),
        Shape::MultiBlock => (128, 128, 512, 64, 2),
        Shape::Throughput => (1024, 2048, 8192, 512, 16),
    };
    let (t, d, hidden, short) = (rows as u32, width as u32, ff as u32, expert_ff as u32);
    let gate_bytes = w8a8_weight_bytes(2 * hidden, d, d);
    let down_bytes = w8a8_weight_bytes(d, hidden, d);
    let gate_mat = moe_matrix_bytes(MOE_KIND_W4A8, short, d);
    let down_mat = moe_matrix_bytes(MOE_KIND_W4A8, d, short);
    let expert_bytes = 2 * gate_mat + down_mat;
    let elements = rows * width;
    let mut alloc = |bytes| be.alloc(0, round_up(bytes)).unwrap();
    let commands = alloc(16384);
    let input = alloc(2 * elements);
    let dense = alloc(gate_bytes + down_bytes);
    let experts = alloc(nexp * expert_bytes);
    let descriptors = alloc(4096);
    let lengths = [elements, elements, rows * ff, elements, elements];
    let outputs = lengths.map(|n| alloc(n * 2));
    let mut seed = 1625;
    let x: Vec<_> = (0..elements)
        .map(|_| f32_to_half(rand_f(&mut seed, 0.5)))
        .collect();
    write_u16(&input, 0, &x);
    let mut fill = |dst: &mut [u8], cols: usize, input_width: usize, dense: bool| {
        let scale = 1.5 / (input_width as f32).sqrt();
        let block = if dense { width } else { input_width };
        let record = if dense {
            w8a8_kblk_col_bytes(d)
        } else {
            crate::moe_strip32_bytes(MOE_KIND_W4A8, block as u32) as usize
        };
        assert_eq!(dst.len(), cols / 32 * (input_width / block) * record);
        let mut raw = vec![0.; 32 * block];
        for strip in dst.chunks_exact_mut(record) {
            for value in &mut raw {
                *value = rand_f(&mut seed, scale);
            }
            if dense {
                crate::wfmt::pack_w8a8_from_f32(strip, &raw, 32, block, block, false);
            } else {
                crate::wfmt::pack_moe_w4a8_from_f32(strip, &raw, 32, block);
            }
        }
    };
    // SAFETY: each mapping was rounded up from the lengths below, all slots
    // are distinct, and initialization finishes before the first submission.
    assert!(nexp * std::mem::size_of::<MoeDesc>() <= descriptors.len);
    unsafe {
        let weights = std::slice::from_raw_parts_mut(dense.ptr, gate_bytes + down_bytes);
        fill(&mut weights[..gate_bytes], 2 * ff, width, true);
        fill(&mut weights[gate_bytes..], width, ff, true);
        let moe = std::slice::from_raw_parts_mut(experts.ptr, nexp * expert_bytes);
        for (e, chunk) in moe.chunks_exact_mut(expert_bytes).enumerate() {
            fill(&mut chunk[..gate_mat], expert_ff, width, false);
            fill(&mut chunk[gate_mat..2 * gate_mat], expert_ff, width, false);
            fill(&mut chunk[2 * gate_mat..], width, expert_ff, false);
            let off = u32::try_from(e * 2 * elements / nexp).unwrap();
            descriptors.ptr.cast::<MoeDesc>().add(e).write(MoeDesc::new(
                off,
                u32::try_from(e * expert_bytes).unwrap(),
                off,
                t / nexp as u32 / 32,
            ));
        }
    }
    // Q and K deliberately share a weight prefix, with different readouts.
    let q = GemmW8a8Args {
        x_slot: input.slot,
        w_slot: dense.slot,
        y_slot: outputs[0].slot,
        t,
        k: d,
        o: d,
        k_blk: d,
        ..Default::default()
    };
    let k = GemmW8a8Args {
        flags: W8A8_F_YCOL | W8A8_F_2PASS,
        y_slot: outputs[1].slot,
        ..q
    };
    let readout = if matches!(shape, Shape::Resident) {
        0
    } else {
        W8A8_F_2PASS
    };
    let gu = GemmW8a8Args {
        flags: W8A8_F_SWIGLU | readout,
        o: 2 * hidden,
        y_slot: outputs[2].slot,
        ..q
    };
    let down = GemmW8a8Args {
        x_slot: outputs[2].slot,
        k: hidden,
        w_off: u32::try_from(gate_bytes).unwrap(),
        flags: W8A8_F_X_TILES | readout,
        y_slot: outputs[3].slot,
        ..q
    };
    let routed = MoeFfnArgs {
        x_slot: outputs[3].slot,
        w_slot: experts.slot,
        d_slot: descriptors.slot,
        y_slot: outputs[4].slot,
        k: d,
        ff: short,
        experts: nexp as u32,
        gate_kind: MOE_KIND_W4A8,
        down_kind: MOE_KIND_W4A8,
        ..Default::default()
    };
    let before = be.invokes();
    for a in [q, k, gu, down] {
        be.gemm_w8a8(0, &a).unwrap();
    }
    be.moe_ffn(0, &routed).unwrap();
    if let Some(start) = before {
        assert_eq!(be.invokes().unwrap() - start, 5);
    }
    let expected: [Vec<u16>; 5] = std::array::from_fn(|i| read_u16(&outputs[i], 0, lengths[i]));
    for (b, reference) in outputs.iter().zip(&expected) {
        assert!(reference.iter().all(|&v| v & 0x7c00 != 0x7c00));
        assert!(reference.iter().any(|&v| v & 0x7fff != 0));
        write_u16(b, 0, &vec![0x7e00; reference.len()]);
    }
    let mut cmds = [
        BatchCmd::gemm_w8a8(&q),
        BatchCmd::gemm_w8a8(&k),
        BatchCmd::gemm_w8a8(&gu),
        BatchCmd::gemm_w8a8(&down),
        BatchCmd::moe_ffn(&routed),
    ];
    let args = BatchArgs {
        cmd_slot: commands.slot,
        cmd_off: 128,
        count: 5,
        flags: BATCH_F_FULL_PASS,
    };
    let upload = |list: &[BatchCmd]| {
        assert!(128 + std::mem::size_of_val(list) <= commands.len);
        // SAFETY: byte length checked above, DMA slot is 4096-aligned.
        unsafe {
            std::ptr::copy_nonoverlapping(list.as_ptr(), commands.ptr.add(128).cast(), list.len())
        }
    };
    // The C host latches failures, so only inject faults on the emulator.
    if be.invokes().is_none() {
        for bad in [
            BatchArgs { count: 257, ..args },
            BatchArgs {
                count: 65,
                flags: 0,
                ..args
            },
            BatchArgs {
                cmd_off: u32::MAX - 127,
                ..args
            },
            BatchArgs {
                cmd_off: 16256,
                ..args
            },
            BatchArgs { flags: 2, ..args },
        ] {
            assert!(be.batch(0, &bad).is_err());
        }
        let valid = cmds[4];
        for (field, value) in [(4, commands.slot), (7, u32::MAX - 127), (10, 257)] {
            cmds[4].a[field] = value;
            upload(&cmds);
            assert!(be.batch(0, &args).unwrap_err().contains("BATCH[4]"));
            assert!(read_u16(&outputs[0], 0, elements)
                .iter()
                .all(|&v| v == 0x7e00));
            cmds[4] = valid;
        }
    }
    let check_output = |i: usize| {
        let actual = read_u16(&outputs[i], 0, lengths[i]);
        if let Some(j) = actual.iter().zip(&expected[i]).position(|(a, b)| a != b) {
            panic!(
                "command {i} element {j}: {:#06x} versus reference {:#06x}",
                actual[j], expected[i][j]
            );
        }
    };
    upload(&cmds);
    for _ in 0..2 {
        verify_submit(be, &args, 2);
        for i in 0..outputs.len() {
            check_output(i);
            write_u16(&outputs[i], 0, &vec![0x7e00; lengths[i]]);
        }
    }

    if matches!(shape, Shape::Resident) {
        upload(&cmds[2..4]);
        let pair = BatchArgs {
            count: 2,
            flags: crate::BATCH_F_VTCM_FFN,
            ..args
        };
        for _ in 0..2 {
            verify_submit(be, &pair, 0);
            check_output(3);
            assert!(read_u16(&outputs[2], 0, lengths[2])
                .iter()
                .all(|&v| v == 0x7e00));
            write_u16(&outputs[3], 0, &vec![0x7e00; lengths[3]]);
        }
    }

    // Replay dense then routed so the latter consumes verified dense Y.
    // CPU runs one check per stage. Device warms once before five samples.
    for (name, range, hidden_width) in [("dense", 2..4, ff), ("routed", 4..5, expert_ff)] {
        upload(&cmds[range.clone()]);
        let stage = BatchArgs {
            count: range.len() as u32,
            ..args
        };
        verify_submit(be, &stage, 0);
        for i in range.clone() {
            check_output(i);
        }
        if be.invokes().is_some() {
            let samples: [GemmStats; 5] = std::array::from_fn(|_| verify_submit(be, &stage, 0));
            let mut dsp = samples.map(|s| s.dsp_us);
            let mut wall = samples.map(|s| s.wall_s);
            dsp.sort_unstable();
            wall.sort_by(f64::total_cmp);
            assert!(dsp[2] > 0 && wall[2] > 0.);
            let ops = 6.0 * rows as f64 * width as f64 * hidden_width as f64;
            eprintln!("Wave16 {name} T={rows} K={width} FF={hidden_width} median_dsp_us={} median_rpc_us={:.1} dsp_TOPS={:.3} rpc_TOPS={:.3}",dsp[2],wall[2]*1e6,ops/(dsp[2] as f64*1e6),ops/(wall[2]*1e12));
            for i in range {
                check_output(i);
            }
        }
    }
}
