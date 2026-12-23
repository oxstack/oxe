#![cfg(all(feature = "device", target_arch = "aarch64"))]
use oxn::{device::Device, Backend, NemoGdpParams, NemoMxfp4Args, NemoMxfp4Desc, NemoMxfp4Route};

// Process-local DMA-BUF descriptors, including the ring. Check the live
// footprint too so an unavailable accounting interface cannot pass as zero.
fn tracked_bytes() -> u64 {
    std::fs::read_dir("/proc/self/fdinfo")
        .unwrap()
        .map(|entry| {
            let info = std::fs::read_to_string(entry.unwrap().path()).unwrap();
            if !info.lines().any(|line| line.starts_with("exp_name:")) {
                return 0;
            }
            info.lines()
                .find_map(|line| line.strip_prefix("size:"))
                .unwrap()
                .trim()
                .parse::<u64>()
                .unwrap()
        })
        .sum()
}

#[test]
#[ignore = "attended Hexagon v73 with automatic doorbell"]
fn nemo_ring_abba() -> Result<(), String> {
    let baseline = tracked_bytes();
    let mut dev = Device::open(1)?;
    let w = dev.alloc(0, 8192)?;
    let x = dev.alloc(0, 4096)?;
    let y = dev.alloc(0, 4096)?;
    let d = dev.alloc(0, 4096)?;
    let r = dev.alloc(0, 4096)?;
    let g = dev.alloc(0, 32768)?;
    // SAFETY: page-aligned mapped slots, initialized before any submission.
    // Two 64x64 MXFP4 matrices use 4352 bytes. GDP uses 5 disjoint pages
    // plus a second page for each 64x32 FP32 state.
    unsafe {
        for i in 0..4352 {
            w.ptr.add(i).write(if i % 17 == 0 { 123 } else { 0x22 });
        }
        x.ptr.cast::<[f32; 64]>().write([0.125; 64]);
        d.ptr.cast::<NemoMxfp4Desc>().write(NemoMxfp4Desc {
            w1_slot: w.slot,
            w1_off: 0,
            w2_slot: w.slot,
            w2_off: 2176,
            route_off: 0,
            m_rows: 1,
            reserved: [0; 2],
        });
        r.ptr.cast::<NemoMxfp4Route>().write(NemoMxfp4Route {
            src_idx: 0,
            dst_idx: 0,
            weight: 0.75,
            reserved: 0,
        });
        for i in 0..8192 {
            g.ptr.cast::<f32>().add(i).write(0.03125);
        }
    }
    let moe = NemoMxfp4Args {
        x_slot: x.slot,
        x_off: 0,
        y_slot: y.slot,
        y_off: 0,
        d_slot: d.slot,
        d_off: 0,
        r_slot: r.slot,
        r_off: 0,
        n_x: 1,
        n_y: 1,
        k: 64,
        ff: 64,
        e: 1,
        flags: 0,
        total_r: 1,
    };
    let gdp = NemoGdpParams {
        mixed_slot: g.slot,
        mixed_off: 0,
        ab_slot: g.slot,
        alpha_off: 4096,
        beta_off: 8192,
        state_in_slot: g.slot,
        state_in_off: 12288,
        state_out_slot: g.slot,
        state_out_off: 20480,
        out_slot: g.slot,
        out_off: 28672,
        t: 2,
        h: 1,
        dk: 64,
        dv: 32,
        flags: 0,
    };
    for op in [27, 28] {
        let mut reference = None;
        let (ptr, len) = if op == 27 {
            (y.ptr, 64)
        } else {
            (g.ptr.wrapping_add(20480), 2048 + 64)
        };
        for ring in [false, true, true, false] {
            dev.prefill_stream(ring);
            assert_eq!(dev.stream_ready(0), ring);
            let run = |dev: &mut Device| -> Result<(), String> {
                if op == 27 {
                    dev.nemo_mxfp4_moe(0, &moe)?;
                } else {
                    dev.nemo_gdp(0, &gdp)?;
                }
                Ok(())
            };
            run(&mut dev)?;
            // SAFETY: synchronous completion, output-only regions in mapped slots above.
            unsafe {
                ptr.write_bytes(0xff, len * 4);
            }
            let before = dev.invoke_count();
            let start = std::time::Instant::now();
            for _ in 0..256 {
                run(&mut dev)?;
            }
            let us = start.elapsed().as_secs_f64() * 1e6 / 256.;
            let calls = dev.invoke_count() - before;
            dev.prefill_stream(false);
            eprintln!("op={op} ring={ring} us={us:.3} invokes={calls}");
            assert_eq!(calls, if ring { 0 } else { 256 });
            // SAFETY: same bounds as the output poison, after the final join.
            let bits = unsafe { std::slice::from_raw_parts(ptr.cast::<u32>(), len) };
            assert!(bits.iter().all(|&v| f32::from_bits(v).is_finite()));
            assert!(bits.iter().any(|&v| v != 0));
            assert_eq!(reference.get_or_insert_with(|| bits.to_vec()), bits);
        }
    }
    let live = tracked_bytes();
    let mapped = dev.window_bytes(0)?;
    dev.close()?;
    let after = tracked_bytes();
    eprintln!("DMA-BUF bytes baseline={baseline} live={live} mapped={mapped} after={after}");
    assert!(live >= baseline + mapped as u64);
    assert_eq!(after, baseline);
    Ok(())
}
