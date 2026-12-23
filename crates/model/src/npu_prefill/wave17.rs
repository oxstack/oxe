//! Small layer projections with real tiling and split K. The reference invokes
//! the same arithmetic kernels individually, without OXN_OP_BATCH.
use super::*;
use oxn::linear::WeightRows;

struct Matrix(usize, usize, usize);
impl WeightRows for Matrix {
    fn shape(&self) -> (usize, usize) {
        (self.0, self.1)
    }
    fn read_row(&self, row: usize, dst: &mut [f32]) -> Result<(), String> {
        for (i, v) in dst.iter_mut().enumerate() {
            *v = ((row * 13 + i * 7 + self.2) % 31) as f32 / 128. - 0.1171875;
        }
        Ok(())
    }
}

fn snapshot(buf: oxn::Buf, bytes: usize) -> Vec<u8> {
    assert!(bytes <= buf.len);
    // SAFETY: the synchronous submission has finished and the context owns buf.
    unsafe { std::slice::from_raw_parts(buf.ptr, bytes).to_vec() }
}

fn layer(inner: Box<dyn Backend>, routed: bool) {
    let usage = Arc::new(PdUsage::new(1));
    let mut ctx = NpuCtx::new(
        Box::new(BoundedBackend {
            inner,
            usage: usage.clone(),
            #[cfg(feature = "npu-device")]
            guarded_dma: false,
        }),
        NpuConfig {
            budget_bytes: 128 << 20,
            kc_max: 64,
            ycol: true,
            pack_threads: 1,
            cpu_rows_pct: 0,
            weights: WFmt::W8,
            max_blob_bytes: oxn::w8a8_weight_bytes(128, 64, 64),
            audit: false,
            act_bytes: 65536,
            out_bytes: 65536,
        },
    )
    .unwrap();
    let chunks = if routed { 4 } else { 3 };
    let ff = chunks * 64;
    let mut linear = |name, o, k, seed| {
        ctx.add_linear_w8a8_rows(name, &Matrix(o, k, seed), 64, true, false)
            .unwrap()
            .unwrap()
    };
    let qkv = [
        linear("q", 64, 64, 0),
        linear("k", 32, 64, 1),
        linear("v", 32, 64, 2),
    ];
    let o = linear("o", 64, 64, 3);
    let gu = linear("gate_up", 2 * ff, 64, 4);
    let down = linear("down", 64, ff, 5);
    assert_eq!(gu.blobs.len(), chunks);
    assert_eq!(down.blobs.len(), chunks);
    let store = ctx.alloc_batch_cmd_buf(0).unwrap();
    let x = ctx.act_zero_pad(0, 0, 32, 64, 64).unwrap();
    let mid = ctx.act_zero_pad(0, 1, 32, ff, 64).unwrap();
    for t in 0..32 {
        let row: [f32; 64] = std::array::from_fn(|i| ((i * 17 + t) % 37) as f32 / 32. - 0.5);
        // SAFETY: exactly one complete row of the exclusive 32 x 64 activation.
        unsafe { x.put(t, 0, &row) };
    }
    let out = ctx.out_buf_info(0).unwrap();
    let mid_buf = ctx.act_buf_info(0, 1).unwrap();
    let moe = routed.then(|| {
        let d = ctx.alloc_aux_buf(0, 4096).unwrap();
        let bytes = oxn::moe_matrix_bytes(oxn::MOE_KIND_W4A8, 64, 64);
        let w = ctx
            .alloc_aux_buf(0, (12 * bytes).div_ceil(4096) * 4096)
            .unwrap();
        // SAFETY: twelve contiguous packed matrices and four aligned descriptors
        // fit in these dedicated mappings. No command is in flight.
        unsafe {
            for (n, mat) in std::slice::from_raw_parts_mut(w.ptr, 12 * bytes)
                .chunks_exact_mut(bytes)
                .enumerate()
            {
                let raw: Vec<_> = (0..4096)
                    .map(|i| ((i * 7 + n * 5) % 29) as f32 / 128. - 0.109375)
                    .collect();
                oxn::wfmt::pack_moe_w4a8_from_f32(mat, &raw, 64, 64);
            }
            [0u32, 1, 2, 3].map(|i| {
                let d_off = i * 128;
                d.ptr
                    .add(d_off as usize)
                    .cast::<oxn::MoeDesc>()
                    .write(oxn::MoeDesc::new(
                        0,
                        i * u32::try_from(3 * bytes).unwrap(),
                        i * 4096,
                        1,
                    ));
                oxn::MoeFfnArgs {
                    x_slot: x.slot,
                    w_slot: w.slot,
                    d_slot: d.slot,
                    d_off,
                    y_slot: out.slot,
                    k: 64,
                    ff: 64,
                    experts: 1,
                    gate_kind: oxn::MOE_KIND_W4A8,
                    down_kind: oxn::MOE_KIND_W4A8,
                    ..Default::default()
                }
            })
        }
    });
    let ctx = Arc::new(ctx);
    let prefill = super::tests::with_test_worker(ctx.clone(), usage.clone(), Some(store));
    let run = |batched: bool| {
        let mut results = Vec::new();
        if batched {
            execute_batch_gemms(&ctx, 8 << 20, out, store, qkv.iter(), &x).unwrap();
            results.extend(snapshot(out, 8192));
        } else {
            for lin in &qkv {
                let y = ctx.run(lin, &x).unwrap();
                results.extend(snapshot(out, y.lay.bytes()));
            }
        }
        // Host attention is a real submission boundary. Use the same fixed
        // attention output and normalized FFN input for both dispatch paths.
        ctx.run(&o, &x).unwrap();
        results.extend(snapshot(out, 4096));
        if batched {
            ctx.run_swiglu_and_down(&gu, &down, &x, &mid).unwrap();
        } else {
            for (i, b) in gu.blobs.iter().enumerate() {
                ctx.run_w8a8(
                    0,
                    &oxn::GemmW8a8Args {
                        x_slot: x.slot,
                        w_slot: b.slot,
                        w_off: b.off,
                        y_slot: mid.slot,
                        y_off: u32::try_from(i * 4096).unwrap(),
                        t: 32,
                        k: 64,
                        o: 128,
                        k_blk: 64,
                        flags: oxn::W8A8_F_X_TILES | oxn::W8A8_F_FWHT64 | oxn::W8A8_F_SWIGLU,
                        ..Default::default()
                    },
                )
                .unwrap();
            }
            for b in &down.blobs {
                ctx.run_w8a8(
                    0,
                    &oxn::GemmW8a8Args {
                        x_slot: mid.slot,
                        x_off: b.chunk * 4096,
                        w_slot: b.slot,
                        w_off: b.off,
                        y_slot: out.slot,
                        y_off: b.chunk * 4096,
                        t: 32,
                        k: 64,
                        o: 64,
                        k_blk: 64,
                        flags: oxn::W8A8_F_X_TILES | oxn::W8A8_F_FWHT64 | oxn::W8A8_F_YCOL,
                        ..Default::default()
                    },
                )
                .unwrap();
            }
        }
        results.extend(snapshot(mid_buf, 4096 * chunks));
        results.extend(snapshot(out, 4096 * chunks));
        if let Some([a, b, c, d]) = moe {
            if batched {
                let mut banks = [a, c].map(|args_a| MoeBatchPlan {
                    args_a,
                    ..Default::default()
                });
                banks[0].args_b = Some(b);
                banks[1].args_b = Some(d);
                let mut counts = [1, 1];
                if prefill.moe_pass_enabled(0) {
                    let launch = prefill.launch_bank_pair(0, &banks[0], &banks[1]);
                    assert!(launch.complete);
                    assert_eq!(launch.pending, 1);
                } else {
                    counts = banks
                        .each_ref()
                        .map(|wave| prefill.launch_staged_wave(0, wave).pending);
                }
                assert_eq!(
                    counts,
                    if ctx.full_pass_enabled() {
                        [1, 1]
                    } else {
                        [2, 2]
                    }
                );
                for _ in 0..counts.iter().sum::<usize>() {
                    prefill.wait_moe_ffn().unwrap();
                }
                assert_eq!(
                    prefill.moe_calls.load(Ordering::Relaxed),
                    if ctx.full_pass_enabled() { 1 } else { 4 }
                );
                assert!(prefill.wait_moe_ffn().is_err());
            } else {
                ctx.run_moe_ffn(0, &a).unwrap();
                ctx.run_moe_ffn(0, &b).unwrap();
                ctx.run_moe_ffn(0, &c).unwrap();
                ctx.run_moe_ffn(0, &d).unwrap();
            }
            results.extend(snapshot(out, 16384));
        }
        (results, usage.invocations.swap(0, Ordering::Relaxed))
    };
    let (reference, standalone) = run(false);
    assert!(reference.iter().any(|&x| x != 0));
    // SAFETY: dedicated output and intermediate buffers, no outstanding jobs.
    unsafe {
        out.ptr.write_bytes(0xa5, out.len);
        mid_buf.ptr.write_bytes(0xa5, mid_buf.len);
    }
    let (actual, calls) = run(true);
    assert_eq!(actual.len(), reference.len());
    assert_eq!(
        actual.iter().zip(&reference).position(|(x, y)| x != y),
        None
    );
    assert_eq!(standalone, if routed { 16 } else { 10 });
    assert_eq!(
        calls,
        if routed {
            if ctx.full_pass_enabled() {
                4
            } else {
                7
            }
        } else {
            3
        }
    );
    if ctx.full_pass_enabled() {
        assert!(standalone >= calls * 3);
        assert_eq!(
            usage.full_submissions.load(Ordering::Relaxed),
            if routed { 3 } else { 2 }
        );
    } else {
        assert_eq!(usage.full_submissions.load(Ordering::Relaxed), 0);
    }
    if let Some([a, b, _, _]) = moe.filter(|_| prefill.moe_pass_enabled(0)) {
        let expected = snapshot(out, 8192);
        // Overwrite both outputs with QKV before testing the two-bank job.
        execute_batch_gemms(&ctx, 8 << 20, out, store, qkv.iter(), &x).unwrap();
        assert_ne!(snapshot(out, 8192), expected);
        let before = usage.full_submissions.load(Ordering::Relaxed);
        let banks = [a, b].map(|args_a| MoeBatchPlan {
            args_a,
            ..Default::default()
        });
        let launch = prefill.launch_bank_pair(0, &banks[0], &banks[1]);
        assert!(launch.complete);
        assert_eq!(launch.pending, 1);
        for _ in 0..2 {
            prefill.wait_moe_ffn().unwrap();
        }
        assert!(prefill.wait_moe_ffn().is_err());
        assert_eq!(usage.full_submissions.load(Ordering::Relaxed), before + 1);
        assert_eq!(snapshot(out, 8192), expected);
    }
    eprintln!(
        "routed={routed} standalone={standalone} calls={calls} fp16={} mismatches=0",
        actual.len() / 2
    );
}

#[test]
fn wave17_minicpm5() {
    for caps in [oxn::CAPS_ALL, oxn::CAPS_ALL & !oxn::CAP_FULL_PASS] {
        layer(
            Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, caps)),
            true,
        );
    }
}

#[test]
fn wave17_nanbeige() {
    layer(
        Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL)),
        false,
    );
}

#[cfg(feature = "npu-device")]
#[test]
#[ignore = "requires an attended device with Wave 16 DSP skeleton"]
fn wave17_live_layers() {
    for routed in [false, true] {
        let mut device = oxn::device::Device::open(1).unwrap();
        assert!(device.supports_full_pass());
        layer(Box::new(device), routed);
    }
}

#[test]
fn partial_launch_requires_drain_and_cpu_recovery() {
    let partial = WaveLaunch::new(1, 2);
    assert_eq!(partial.pending, 1);
    assert!(!partial.complete);
    assert!(WaveLaunch::new(2, 2).complete);
    assert!(WaveLaunch::new(1, 1).complete);
}
