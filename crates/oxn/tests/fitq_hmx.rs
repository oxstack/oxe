use oxn::{
    emu::Emu,
    fitq::{Code::*, *},
};
const CODES: [Code; 7] = [Fq2, Fq2p5, Fq3, Fq3p5, Fq4, Fq6, Plain8];
fn inputs(s: Shape) -> (Vec<i8>, Vec<u8>) {
    let mut state = 0x34129481u32;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state as u8
    };
    (
        (0..s.m * s.k).map(|_| next() as i8).collect(),
        (0..s.sizes(false).unwrap()[1]).map(|_| next()).collect(),
    )
}
fn parity(s: Shape, stage: &mut Staging) -> Stats {
    let (a, w) = inputs(s);
    let Shape { m, k, n, code } = s;
    let mut dst = vec![0; m * n];
    let stats = stage.run(s, &a, &w, Output::Probe(&mut dst)).unwrap();
    eprintln!("{s:?} {stats:?}");
    let sums: Vec<i32> = a
        .chunks_exact(k)
        .map(|r| r.iter().map(|&x| x as i32).sum())
        .collect();
    for col in 0..n {
        let weights: Vec<i8> = (0..k)
            .step_by(4)
            .flat_map(|l| reference_step(s, &w, col, l))
            .collect();
        for (r, row) in a.chunks_exact(k).enumerate() {
            let dot: i32 = row
                .iter()
                .zip(&weights)
                .map(|(&x, &y)| x as i32 * y as i32)
                .sum();
            assert_eq!(
                dst[r * n + col],
                dot * 2 + sums[r] * code.centre_delta2(),
                "{s:?} {r} {col}"
            );
        }
    }
    stats
}
#[test]
fn emulator() {
    let mut e = Emu::new(1 << 20, 1);
    for code in CODES {
        let s = Shape {
            m: 64,
            k: 128,
            n: 32,
            code,
        };
        parity(s, &mut Staging::new(&mut e, s).unwrap());
    }
}
#[cfg(feature = "device")]
#[test]
#[ignore = "requires Hexagon v73"]
fn live_smoke() {
    let mut d = oxn::device::Device::open(1).unwrap();
    for code in CODES {
        let s = Shape {
            m: 64,
            k: 128,
            n: 32,
            code,
        };
        parity(s, &mut Staging::new(&mut d, s).unwrap());
    }
    // Non-power-of-two rows and a partial final N panel exercise both DMA strides.
    for code in [Fq2p5, Fq3p5, Fq6, Plain8] {
        let s = Shape {
            m: 192,
            k: 384,
            n: 288,
            code,
        };
        parity(s, &mut Staging::new(&mut d, s).unwrap());
    }
    d.close().unwrap();
}

#[test]
fn validation() {
    let s = Shape {
        m: 64,
        k: 128,
        n: 32,
        code: Fq2,
    };
    assert!(s.sizes(true).is_err());
    for bad in [
        Shape { m: 0, ..s },
        Shape { k: usize::MAX, ..s },
        Shape { n: 33, ..s },
    ] {
        assert!(bad.sizes(false).is_err());
    }
    let mut e = Emu::new(1 << 20, 1);
    let mut stage = Staging::new(&mut e, s).unwrap();
    assert!(stage
        .run(s, &[0; 8192], &[], Output::Raw(&mut [0; 2048]))
        .is_err());
}
#[cfg(feature = "device")]
fn scaled(stage: &mut Staging, s: Shape) -> Vec<f32> {
    let (a, w) = inputs(s);
    let mut dst = vec![0.; s.m * s.n];
    let alpha: Vec<_> = (0..s.m * s.k / 128)
        .map(|i| (1 + i % 4) as f32 / 128.)
        .collect();
    let row: Vec<_> = (0..s.n).map(|i| (1 + i % 8) as f32 / 8.).collect();
    stage
        .run(
            s,
            &a,
            &w,
            Output::Scaled(
                Scale {
                    alpha: &alpha,
                    row: &row,
                    unit: 0.125,
                    signs: &vec![0x5a; s.n / 8],
                },
                &mut dst,
            ),
        )
        .unwrap();
    dst
}
#[test]
fn rotation() {
    // Use a constant plain8 matrix with an analytic signed Walsh transform.
    // Dots per block are +128 and -128, alphas 1 and 1/2; after row scale
    // and unit the DC coefficient is -(32 * 128) / sqrt(128).
    let s = Shape {
        m: 64,
        k: 256,
        n: 128,
        code: Plain8,
    };
    let mut e = Emu::new(1 << 20, 1);
    let mut stage = Staging::new(&mut e, s).unwrap();
    let mut dst = vec![0.; s.m * s.n];
    let mut a = vec![1; s.m * s.k];
    for row in a.as_chunks_mut::<256>().0 {
        row[128..].fill(-1);
    }
    stage
        .run(
            s,
            &a,
            &vec![129; s.k * s.n],
            Output::Scaled(
                Scale {
                    alpha: &[1., 0.5].repeat(s.m),
                    row: &[2.; 128],
                    unit: 0.25,
                    signs: &[1; 16],
                },
                &mut dst,
            ),
        )
        .unwrap();
    for row in dst.as_chunks::<128>().0 {
        assert_eq!(row[0], -4096. / 128f32.sqrt());
        assert!(row[1..].iter().all(|&x| x == 0.));
    }
}
#[cfg(feature = "device")]
#[test]
#[ignore = "requires Hexagon v73"]
fn live_scaled() {
    let s = Shape {
        m: 64,
        k: 512,
        n: 384,
        code: Fq3p5,
    };
    let mut e = Emu::new(1 << 20, 1);
    let mut d = oxn::device::Device::open(1).unwrap();
    let want = scaled(&mut Staging::new(&mut e, s).unwrap(), s);
    let got = scaled(&mut Staging::new(&mut d, s).unwrap(), s);
    d.close().unwrap();
    for (i, (x, y)) in got.iter().zip(want).enumerate() {
        assert_eq!(*x, y, "{i}")
    }
}
#[cfg(feature = "device")]
#[test]
#[ignore = "full Hexagon v73 parity sweep"]
fn live_sweep() {
    let mut d = oxn::device::Device::open(1).unwrap();
    for m in [64, 512, 2048] {
        for (k, n) in [(2048, 512), (512, 2048), (2048, 2048)] {
            for code in [Fq2p5, Fq3, Fq3p5, Fq4, Fq6] {
                let s = Shape { m, k, n, code };
                parity(s, &mut Staging::new(&mut d, s).unwrap());
            }
        }
    }
    d.close().unwrap();
}
#[cfg(feature = "device")]
#[test]
#[ignore = "Hexagon v73 DSP kernel timings; excludes RPC and host packing"]
fn live_benchmark() {
    use oxn::{w8a8_weight_bytes, Backend, GemmW8a8Args};
    let mut d = oxn::device::Device::open(1).unwrap();
    for (code, n) in [(Fq2p5, 512), (Fq3p5, 512), (Fq6, 2048)] {
        let (m, k) = (2048, 2048);
        let s = Shape { m, k, n, code };
        let (a, w) = inputs(s);
        let mut dst = vec![0; m * n];
        let mut stage = Staging::new(&mut d, s).unwrap();
        let probe = stage.run(s, &a, &w, Output::Probe(&mut dst)).unwrap();
        let mut times: Vec<_> = (0..7)
            .map(|_| stage.run(s, &a, &w, Output::Raw(&mut dst)).unwrap())
            .collect();
        times.sort_by_key(|t| t.us);
        let t = times[3];
        drop(stage);
        let bytes = w8a8_weight_bytes(n as _, k as _, 128);
        let x = d.alloc(0, m * k * 2).unwrap();
        let b = d.alloc(0, bytes).unwrap();
        let y = d.alloc(0, m * n * 2).unwrap();
        // SAFETY: fresh exclusive test mappings, lengths equal the allocated bytes.
        unsafe {
            std::slice::from_raw_parts_mut(x.ptr.cast::<u16>(), m * k).fill(0x3c00);
            for rec in std::slice::from_raw_parts_mut(b.ptr, bytes)
                .as_chunks_mut::<4352>()
                .0
            {
                for v in rec[..4096].as_chunks_mut::<4>().0 {
                    *v = [1, 255, 1, 255];
                }
                for v in rec[4096..4224].as_chunks_mut::<4>().0 {
                    *v = 1f32.to_le_bytes();
                }
                rec[4224..].fill(0);
            }
        }
        let args = GemmW8a8Args {
            x_slot: x.slot,
            w_slot: b.slot,
            y_slot: y.slot,
            t: m as _,
            k: k as _,
            o: n as _,
            k_blk: 128,
            ..Default::default()
        };
        d.gemm_w8a8(0, &args).unwrap();
        let mut baseline: Vec<_> = (0..7)
            .map(|_| d.gemm_w8a8(0, &args).unwrap().dsp_us)
            .collect();
        baseline.sort();
        let us = baseline[3] as f64;
        for buf in [y, b, x] {
            d.free_last(buf).unwrap();
        }
        let ops = (2 * m * n * k) as f64 / 1e6;
        eprintln!("{s:?} {probe:?} median {t:?} decode {:.4} panel {:.4} cycles/vector; FITQ {:.4} TOPS {:.4} GB/s; W8A8 {us} us {:.4} TOPS {:.4} GB/s; {:.3}x (unique packed weight bytes)",probe.probe_cycles as f64/probe.probe_vectors as f64,t.cycles as f64/t.vectors as f64,ops/t.us as f64,w.len() as f64/1e3/t.us as f64,ops/us,bytes as f64/1e3/us,us/t.us as f64);
    }
    d.close().unwrap();
}
