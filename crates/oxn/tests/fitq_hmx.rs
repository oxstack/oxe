use oxn::{
    emu::Emu,
    fitq::{Code::*, *},
};
const CODES: [Code; 8] = [T1p5, Fq2, Fq2p5, Fq3, Fq3p5, Fq4, Fq6, Plain8];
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
fn scaled(stage: &mut Staging, s: Shape, qfloat: bool, fractional: bool) -> Vec<f32> {
    let (a, w) = inputs(s);
    let mut dst = vec![0.; s.m * s.n];
    let alpha: Vec<_> = (0..s.m * s.k / 128)
        .map(|i| (1 + i % 4) as f32 / if fractional { 133. } else { 128. })
        .collect();
    let row: Vec<_> = (0..s.n).map(|i| (1 + i % 8) as f32 / 8.).collect();
    let output = if qfloat {
        Output::ScaledQFloat
    } else {
        Output::Scaled
    };
    stage
        .run(
            s,
            &a,
            &w,
            output(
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
    let mut e = Emu::new(8 << 20, 1);
    let mut d = oxn::device::Device::open(1).unwrap();
    for (m, k, n, fractional) in [64, 128, 256, 512, 1024, 2048]
        .map(|m| (m, 512, 384, false))
        .into_iter()
        .chain([
            (64, 128, 128, true),
            (64, 256, 8192, true),
            (192, 8192, 128, true),
        ])
    {
        for code in CODES {
            let s = Shape { m, k, n, code };
            let want = scaled(&mut Staging::new(&mut e, s).unwrap(), s, false, fractional);
            let mut stage = Staging::new(&mut d, s).unwrap();
            let got = scaled(&mut stage, s, false, fractional);
            let fast = scaled(&mut stage, s, true, fractional);
            check_scaled(s, &want, &got, &fast);
        }
    }
    d.close().unwrap();
}
#[cfg(feature = "device")]
fn check_scaled(s: Shape, want: &[f32], got: &[f32], fast: &[f32]) {
    for (i, (x, y)) in got.iter().zip(want).enumerate() {
        assert_eq!(*x, *y, "{s:?} lane {i}");
    }
    let peak = want.iter().map(|v| v.abs()).fold(0., f32::max);
    let mut worst = 0f32;
    for (i, (x, y)) in fast.iter().zip(want).enumerate() {
        let err = (x - y).abs() / peak;
        assert!(err <= 1e-5, "{s:?} lane {i} normalized error {err}");
        worst = worst.max(err);
    }
    eprintln!("{s:?} QFloat normalized max error {worst:e}");
}
#[cfg(feature = "device")]
#[test]
#[ignore = "full Hexagon v73 parity sweep"]
fn live_sweep() {
    let mut d = oxn::device::Device::open(1).unwrap();
    for m in [64, 128, 256, 512, 1024, 2048] {
        for (k, n) in [(2048, 512), (512, 2048), (2048, 2048)] {
            for code in CODES {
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
    for (code, n) in [(T1p5, 512), (Fq2p5, 512), (Fq3p5, 512), (Fq6, 2048)] {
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

struct Fixture {
    k: usize,
    ff: usize,
    a: Vec<i8>,
    alpha: Vec<f32>,
    row: Vec<f32>,
    sign: Vec<u8>,
    w: [Vec<u8>; 3],
    codes: [Code; 3],
}
impl Fixture {
    fn new(m: usize, k: usize, ff: usize, codes: [Code; 3]) -> Self {
        let mut state = 0x4ed95ea1u32;
        let mut byte = || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as u8
        };
        Self {
            k,
            ff,
            a: (0..m * k).map(|_| byte() as i8).collect(),
            alpha: (0..m * k / 128)
                .map(|i| (i % 7 + 1) as f32 / 512.)
                .collect(),
            row: (0..k.max(ff)).map(|i| (i % 5 + 2) as f32 / 8.).collect(),
            sign: (0..k.max(ff) / 8).map(|_| byte()).collect(),
            w: codes.map(|c| (0..k * ff / 16 * c as usize).map(|_| byte()).collect()),
            codes,
        }
    }
    fn expert(&self, m: usize) -> Expert<'_> {
        let p = |i: usize, n: usize| Projection {
            code: self.codes[i],
            weights: &self.w[i],
            unit: if matches!(self.codes[i], Fq6 | Plain8) {
                1. / 512.
            } else {
                1. / 128.
            },
            row: &self.row[..n],
            out_signs: Some(&self.sign[..n / 8]),
        };
        Expert {
            act: &self.a[..m * self.k],
            alpha: &self.alpha[..m * self.k / 128],
            gate: p(0, self.ff),
            up: p(1, self.ff),
            down: p(2, self.k),
            down_signs: Some(&self.sign[..self.ff / 8]),
        }
    }
}
#[test]
fn moe_ragged() {
    let f = Fixture::new(65, 128, 128, [Fq2p5, Fq3p5, Fq2p5]);
    let mut e = Emu::new(1 << 20, 1);
    let mut first = f.expert(1);
    first.down.out_signs = None;
    first.down_signs = None;
    let experts = [first, f.expert(65)];
    let mut stage = Staging::for_moe(&mut e, 128, 128, &experts).unwrap();
    let mut y = vec![0.; 128 * 66];
    stage.moe(128, 128, &experts, &mut y).unwrap();
    assert!(y.iter().all(|v| v.is_finite()));
    assert_ne!(&y[..128], &y[128..256]);
    let mut one = vec![0.; 128];
    stage.moe(128, 128, &[first], &mut one).unwrap();
    assert_eq!(one, y[..128]);
    assert!(stage.moe(128, 128, &experts, &mut one).is_err());
    assert!(stage.prepare_moe(128, 128, &experts, 3).is_err());
    assert!(stage
        .prepare_moe(128, 128, &experts, usize::MAX - 3)
        .is_err());
    {
        let mut resident = stage.prepare_moe(128, 128, &experts, 4).unwrap();
        let mut replay = vec![0.; y.len()];
        resident.run(&mut replay).unwrap();
        assert_eq!(replay, y);
        let mut half = vec![0; y.len()];
        resident.run_half(&mut half).unwrap();
        assert!(half
            .iter()
            .zip(&y)
            .all(|(&h, &v)| h == oxn::tiles::f32_to_half(v)));
        assert!(resident.run_half(&mut half[1..]).is_err());
        assert!(resident.update(&[]).is_err());
        let zeros = vec![0i8; 128];
        resident
            .update(&[(&zeros, first.alpha), (experts[1].act, experts[1].alpha)])
            .unwrap();
        resident.run(&mut replay).unwrap();
        assert_eq!(replay[..128], [0.; 128]);
        assert_eq!(replay[128..], y[128..]);
    }
    first.down_signs = Some(&[]);
    assert!(stage.moe(128, 128, &[first], &mut one).is_err());
}
#[cfg(feature = "device")]
#[test]
#[ignore = "Hexagon v73 fused MoE parity"]
fn live_moe() {
    let mut d = oxn::device::Device::open(1).unwrap();
    let mut e = Emu::new(8 << 20, 1);
    let (k, ff) = (2048, 512);
    let mut bad = 0;
    for codes in [[Fq2p5, Fq3p5, Fq2p5], [Fq3p5, Fq2p5, Fq3p5], [Fq6; 3]] {
        let f = Fixture::new(256, k, ff, codes);
        let mut dev = Staging::for_moe(&mut d, k, ff, &[f.expert(256)]).unwrap();
        let mut cpu = Staging::for_moe(&mut e, k, ff, &[f.expert(256)]).unwrap();
        let mut want = vec![0.; 256 * k];
        cpu.moe(k, ff, &[f.expert(256)], &mut want).unwrap();
        for m in [16, 64, 128, 256] {
            let mut got = vec![0.; m * k];
            let st = dev
                .prepare_moe(k, ff, &[f.expert(m)], 4)
                .unwrap()
                .run(&mut got)
                .unwrap();
            let (mut abs, mut rel, mut peak) = (0f32, 0f32, 0f32);
            assert_eq!(st.vectors, (24576 * m.div_ceil(64)) as u32);
            for (&x, &y) in got.iter().zip(&want) {
                let err = (x - y).abs();
                abs = abs.max(err);
                peak = peak.max(y.abs());
                rel = rel.max(err / y.abs().max(1e-6));
                if !err.is_finite() || err >= 1e-5 {
                    bad += 1
                }
            }
            eprintln!(
                "{codes:?} m={m} {st:?} abs={abs:e} rel={rel:e} normalized={:e} bad={bad}",
                abs / peak
            );
        }
        // Make every down-input integer observable without a firmware debug
        // path or intermediate DDR stores. An identity projection returns
        // H128(q * alpha); undo H128 then recover q using max |q| = 127.
        drop(dev);
        drop(cpu);
        let mut eye = vec![128; ff * k];
        for i in 0..ff {
            eye[i * ff + i] = 129;
        }
        let ones = vec![1.; k];
        let mut probe = f.expert(256);
        probe.down = Projection {
            code: Plain8,
            weights: &eye,
            unit: 1.,
            row: &ones,
            out_signs: None,
        };
        let mut got = vec![0.; 256 * k];
        Staging::for_moe(&mut e, k, ff, &[probe])
            .unwrap()
            .moe(k, ff, &[probe], &mut want)
            .unwrap();
        let recover = |data: &mut [f32]| {
            let mut q = Vec::with_capacity(256 * ff);
            for row in data.chunks_exact_mut(k) {
                for block in row[..ff].as_chunks_mut::<128>().0 {
                    for d in [1, 2, 4, 8, 16, 32, 64] {
                        for pair in block.chunks_exact_mut(2 * d) {
                            let (a, b) = pair.split_at_mut(d);
                            for (x, y) in a.iter_mut().zip(b) {
                                (*x, *y) = (*x + *y, *x - *y)
                            }
                        }
                    }
                    let peak = block.iter().map(|x| x.abs()).fold(0., f32::max);
                    for x in block {
                        let v = if peak == 0. { 0. } else { *x * 127. / peak };
                        assert!((v - v.round()).abs() < 0.001);
                        q.push(v.round() as i8);
                    }
                }
            }
            q
        };
        let expected = recover(&mut want);
        // Partition the same 256 input rows to exercise eight independent
        // ragged experts against the same CPU down-input integers.
        for count in [1, 8] {
            let rows = 256 / count;
            let probes: Vec<_> = (0..count)
                .map(|i| {
                    let start = i * rows * k;
                    let end = start + rows * k;
                    Expert {
                        act: &probe.act[start..end],
                        alpha: &probe.alpha[start / 128..end / 128],
                        ..probe
                    }
                })
                .collect();
            Staging::for_moe(&mut d, k, ff, &probes)
                .unwrap()
                .prepare_moe(k, ff, &probes, 0)
                .unwrap()
                .run(&mut got)
                .unwrap();
            let actual = recover(&mut got);
            let diffs = actual.iter().zip(&expected).filter(|(a, b)| a != b).count();
            eprintln!(
                "{codes:?} experts={count} A8 mismatches: {diffs}/{}",
                actual.len()
            );
            bad += diffs;
        }
    }
    d.close().unwrap();
    assert_eq!(bad, 0);
}

#[cfg(feature = "device")]
mod moe_bench {
    use super::*;
    use oxn::{
        device::Device,
        moe_matrix_bytes, w8a8_weight_bytes,
        wfmt::{pack_moe_w4a8_from_f32, pack_w8a8_from_f32},
        Backend, BatchArgs, BatchCmd, GemmW8a8Args, MoeDesc, MoeFfnArgs, MOE_KIND_W4A8 as W4,
        W8A8_F_SWIGLU, W8A8_F_X_TILES,
    };
    const K: usize = 2048;
    const I: usize = 512;
    const M: usize = 64;
    fn median(label: &str, mut run: impl FnMut() -> u32) {
        run();
        let mut wall = Vec::new();
        let mut dsp = Vec::new();
        for _ in 0..9 {
            let t = std::time::Instant::now();
            dsp.push(run());
            wall.push(t.elapsed().as_micros());
        }
        wall.sort();
        dsp.sort();
        eprintln!("{label}: wall={} us DSP={} us", wall[4], dsp[4]);
    }
    fn separate(s: &mut Staging, e: Expert, y: &mut [f32]) -> u32 {
        let mut g = vec![0.; M * I];
        let mut u = g.clone();
        let mut project =
            |p: Projection, k: usize, n: usize, a: &[i8], alpha: &[f32], out: &mut [f32]| {
                s.run(
                    Shape {
                        m: M,
                        k,
                        n,
                        code: p.code,
                    },
                    a,
                    p.weights,
                    Output::Scaled(
                        Scale {
                            alpha,
                            unit: p.unit,
                            row: p.row,
                            signs: p.out_signs.unwrap(),
                        },
                        out,
                    ),
                )
                .unwrap()
                .us
            };
        let gu = project(e.gate, K, I, e.act, e.alpha, &mut g)
            + project(e.up, K, I, e.act, e.alpha, &mut u);
        let mut q = vec![0; M * I];
        let mut alpha = vec![0.; M * I / 128];
        for (i, (v, w)) in g.iter_mut().zip(u).enumerate() {
            *v = *v / (1. + (-*v).exp()) * w;
            if e.down_signs.unwrap()[i % I / 8] >> (i % 8) & 1 != 0 {
                *v = -*v;
            }
        }
        for (b, row) in g.as_chunks_mut::<128>().0.iter_mut().enumerate() {
            for d in [1, 2, 4, 8, 16, 32, 64] {
                for pair in row.chunks_exact_mut(2 * d) {
                    let (a, b) = pair.split_at_mut(d);
                    for (x, y) in a.iter_mut().zip(b) {
                        (*x, *y) = (*x + *y, *x - *y)
                    }
                }
            }
            for x in row.iter_mut() {
                *x *= 0.088388346;
            }
            alpha[b] = row.iter().map(|v| v.abs()).fold(0., f32::max) / 127.;
            let inv = if alpha[b] > 0. { alpha[b].recip() } else { 0. };
            for (l, v) in row.iter().enumerate() {
                q[128 * b + l] = (v * inv).round() as i8;
            }
        }
        gu + project(e.down, I, K, &q, &alpha, y)
    }
    fn baselines(d: &mut Device, count: usize) {
        let mut alloc = |n: usize| d.alloc(0, n.next_multiple_of(4096)).unwrap();
        let x = alloc(count * M * K * 2);
        let y = alloc(x.len);
        let mid = alloc(count * M * I * 2);
        let cmd = alloc(4096);
        let gu = w8a8_weight_bytes((2 * I) as _, K as _, 128);
        let down = w8a8_weight_bytes(K as _, I as _, 128);
        let w = alloc(count * (gu + down));
        let src: Vec<_> = (0..2 * I * K)
            .map(|i| ((i * 107 % 251) as f32 - 125.) / 8192.)
            .collect();
        // SAFETY: exclusive newly allocated mappings, sized for count complete records.
        unsafe {
            std::slice::from_raw_parts_mut(x.ptr.cast::<u16>(), x.len / 2).fill(0x3800);
        }
        let mut cmds = Vec::new();
        for e in 0..count {
            let off = e * (gu + down);
            // SAFETY: disjoint per-expert weight ranges inside w.
            unsafe {
                pack_w8a8_from_f32(
                    std::slice::from_raw_parts_mut(w.ptr.add(off), gu),
                    &src,
                    2 * I,
                    K,
                    128,
                    false,
                );
                pack_w8a8_from_f32(
                    std::slice::from_raw_parts_mut(w.ptr.add(off + gu), down),
                    &src[..K * I],
                    K,
                    I,
                    128,
                    false,
                );
            }
            cmds.push(BatchCmd::gemm_w8a8(&GemmW8a8Args {
                x_slot: x.slot,
                x_off: (e * M * K * 2) as _,
                w_slot: w.slot,
                w_off: off as _,
                y_slot: mid.slot,
                y_off: (e * M * I * 2) as _,
                t: M as _,
                k: K as _,
                o: (2 * I) as _,
                k_blk: 128,
                flags: W8A8_F_SWIGLU,
                ..Default::default()
            }));
            cmds.push(BatchCmd::gemm_w8a8(&GemmW8a8Args {
                x_slot: mid.slot,
                x_off: (e * M * I * 2) as _,
                w_slot: w.slot,
                w_off: (off + gu) as _,
                y_slot: y.slot,
                y_off: (e * M * K * 2) as _,
                t: M as _,
                k: I as _,
                o: K as _,
                k_blk: 128,
                flags: W8A8_F_X_TILES,
                ..Default::default()
            }));
        }
        // SAFETY: at most 16 commands in a 4 KiB page.
        unsafe {
            cmd.ptr
                .cast::<BatchCmd>()
                .copy_from_nonoverlapping(cmds.as_ptr(), cmds.len());
        }
        median("W8A8 batch", || {
            d.batch(
                0,
                &BatchArgs {
                    cmd_slot: cmd.slot,
                    count: cmds.len() as _,
                    ..Default::default()
                },
            )
            .unwrap()
            .dsp_us
        });
        let g = moe_matrix_bytes(W4, I as _, K as _);
        let dn = moe_matrix_bytes(W4, K as _, I as _);
        let stride = 2 * g + dn;
        assert!(stride * count <= w.len);
        for e in 0..count {
            // SAFETY: previous synchronous batch finished. Sizes checked against both mappings.
            unsafe {
                let wt = std::slice::from_raw_parts_mut(w.ptr.add(e * stride), stride);
                for proj in wt[..2 * g].chunks_exact_mut(g) {
                    pack_moe_w4a8_from_f32(proj, &src[..I * K], I, K)
                }
                pack_moe_w4a8_from_f32(&mut wt[2 * g..], &src[..K * I], K, I);
                let off = (e * M * K * 2) as u32;
                cmd.ptr.cast::<MoeDesc>().add(e).write(MoeDesc::new(
                    off,
                    (e * stride) as _,
                    off,
                    2,
                ));
            }
        }
        median("W4A8 MoE", || {
            d.moe_ffn(
                0,
                &MoeFfnArgs {
                    x_slot: x.slot,
                    w_slot: w.slot,
                    y_slot: y.slot,
                    d_slot: cmd.slot,
                    k: K as _,
                    ff: I as _,
                    experts: count as _,
                    gate_kind: W4,
                    down_kind: W4,
                    ..Default::default()
                },
            )
            .unwrap()
            .dsp_us
        });
        for buf in [w, cmd, mid, y, x] {
            d.free_last(buf).unwrap();
        }
    }
    #[test]
    #[ignore = "Hexagon v73, FQ6 down projection"]
    fn live_mixed_bench() {
        let mut d = Device::open(1).unwrap();
        let f = Fixture::new(M, K, I, [Fq2p5, Fq3p5, Fq6]);
        for count in [1, 8] {
            let experts = vec![f.expert(M); count];
            let mut stage = Staging::for_moe(&mut d, K, I, &experts).unwrap();
            let mut batch = stage.prepare_moe(K, I, &experts, 0).unwrap();
            let mut y = vec![0.; count * M * K];
            batch.run(&mut y).unwrap();
            let mut profiles: Vec<_> = (0..9).map(|_| batch.profile(&mut y).unwrap()).collect();
            profiles.sort_by_key(|p| p.cycles);
            eprintln!("FQ6 down experts={count} {:?}", profiles[4]);
        }
        d.close().unwrap();
    }

    #[test]
    #[ignore = "Hexagon v73, M64 per expert, median of nine warm iterations"]
    fn live_relaxed_bench() {
        let mut d = Device::open(1).unwrap();
        for codes in [[Fq2p5, Fq3p5, Fq2p5], [T1p5; 3]] {
            let f = Fixture::new(M, K, I, codes);
            for count in [1, 8, 32] {
                let experts = vec![f.expert(M); count];
                let mut stage = Staging::for_moe(&mut d, K, I, &experts).unwrap();
                let mut batch = stage.prepare_moe(K, I, &experts, 0).unwrap();
                let mut y = vec![0.; count * M * K];
                eprintln!("{codes:?} experts={count}");
                median("resident", || batch.run(&mut y).unwrap().us);
                let reference = y.clone();
                median("relaxed", || batch.run_qfloat(&mut y).unwrap().us);
                assert_eq!(batch.run_qfloat(&mut y).unwrap().vtcm, 925_696);
                assert!(y.iter().all(|x| x.is_finite()));
                let err: f64 = y
                    .iter()
                    .zip(&reference)
                    .map(|(x, y)| f64::from(x - y).powi(2))
                    .sum();
                let norm: f64 = reference.iter().map(|x| f64::from(*x).powi(2)).sum();
                let relative = (err / norm).sqrt();
                eprintln!(
                    "different={} relative_rmse={relative}",
                    y.iter().zip(&reference).filter(|(x, y)| x != y).count()
                );
                assert!(relative < 0.01);
                batch.run(&mut y).unwrap();
                assert_eq!(y, reference);
            }
        }
    }
    #[test]
    #[ignore = "requires Hexagon v73"]
    fn live_ffn_bench() {
        let mut d = Device::open(1).unwrap();
        let f = Fixture::new(M, K, I, [Fq2p5, Fq3p5, Fq2p5]);
        for count in [1, 8] {
            eprintln!("experts={count}");
            let experts = vec![f.expert(M); count];
            let mut stage = Staging::for_moe(&mut d, K, I, &experts).unwrap();
            let mut y = vec![0.; count * M * K];
            let mut ref_y = y.clone();
            median("fused", || stage.moe(K, I, &experts, &mut y).unwrap().us);
            {
                eprintln!(
                    "native stream upload {:?}",
                    stage.prepare_moe_native(K, I, &experts, 0).unwrap().upload
                );
                let mut resident = stage.prepare_moe(K, I, &experts, 0).unwrap();
                median("resident", || resident.run(&mut y).unwrap().us);
                let mut half = vec![0u16; y.len()];
                median("resident FP16 output", || {
                    resident.run_half(&mut half).unwrap().us
                });
                assert!(half.iter().zip(&y).all(
                    |(&h, &v)| (oxn::tiles::half_to_f32(h) - v).abs() <= 0.001 * v.abs() + 1e-6
                ));
                let inputs: Vec<_> = experts.iter().map(|e| (e.act, e.alpha)).collect();
                median("resident including activation pack", || {
                    resident.update(&inputs).unwrap();
                    resident.run(&mut y).unwrap().us
                });
                let mut profiles: Vec<_> =
                    (0..9).map(|_| resident.profile(&mut y).unwrap()).collect();
                profiles.sort_by_key(|p| p.cycles);
                let profile = &profiles[4];
                eprintln!("upload {:?} {:?}", resident.upload, profile);
            }
            median("separate", || {
                experts
                    .iter()
                    .zip(ref_y.as_chunks_mut::<{ K * M }>().0.iter_mut())
                    .map(|(&e, out)| separate(&mut stage, e, out))
                    .sum()
            });
            drop(stage);
            let max = y
                .iter()
                .zip(ref_y)
                .map(|(&a, b)| (a - b).abs())
                .fold(0., f32::max);
            eprintln!("vs separate max abs {max:e}");
            baselines(&mut d, count);
            assert!(max < 1e-5);
        }
        d.close().unwrap();
    }
}
#[test]
fn moe_analytic_dc_and_zero_block() {
    // Each gate/up dot is one in row 0 and zero in row 1. H128 leaves
    // sqrt(128) in the DC lane. Down is identity with no sign flips, so
    // its two transforms cancel and every nonzero A8 value is exactly 127.
    let row = [1.; 128];
    let weights = vec![129; 128 * 128];
    let p = Projection {
        code: Plain8,
        weights: &weights,
        unit: 1.,
        row: &row,
        out_signs: None,
    };
    let mut eye = vec![128; 128 * 128];
    for i in 0..128 {
        eye[129 * i] = 129;
    }
    let mut a = [0; 256];
    a[0] = 1;
    let expert = Expert {
        act: &a,
        alpha: &[1., 1.],
        gate: p,
        up: p,
        down: Projection { weights: &eye, ..p },
        down_signs: None,
    };
    let mut e = Emu::new(8 << 20, 1);
    let mut y = [0.; 256];
    Staging::for_moe(&mut e, 128, 128, &[expert])
        .unwrap()
        .moe(128, 128, &[expert], &mut y)
        .unwrap();
    assert!((y[0] - 128. / (1. + (-128f32.sqrt()).exp())).abs() < 5e-5);
    assert!(y[1..].iter().all(|v| *v == 0.));
    let mut small = Emu::new(512 << 10, 1);
    assert!(Staging::for_moe(&mut small, 128, 128, &[expert]).is_err());
}
#[cfg(feature = "device")]
#[test]
#[ignore = "Hexagon v73 ragged expert batch and non-square tail panels"]
fn live_ragged_moe() {
    let mut d = oxn::device::Device::open(1).unwrap();
    let mut e = Emu::new(8 << 20, 1);
    for (k, ff) in [(512, 384), (128, 384)] {
        let a = Fixture::new(65, k, ff, [Fq2, Fq3, Fq4]);
        let b = Fixture::new(33, k, ff, [Fq6, Fq2p5, Fq3p5]);
        let mut first = b.expert(33);
        first.gate.out_signs = None;
        first.down_signs = None;
        let experts = [first, a.expert(65), b.expert(1)];
        let mut got = vec![0.; 99 * k];
        let mut want = got.clone();
        Staging::for_moe(&mut e, k, ff, &experts)
            .unwrap()
            .moe(k, ff, &experts, &mut want)
            .unwrap();
        Staging::for_moe(&mut d, k, ff, &experts)
            .unwrap()
            .moe(k, ff, &experts, &mut got)
            .unwrap();
        let mut replay = vec![0.; got.len()];
        let mut half = vec![0u16; got.len()];
        let mut stage = Staging::for_moe(&mut d, k, ff, &experts).unwrap();
        let mut batch = stage.prepare_moe(k, ff, &experts, 0).unwrap();
        batch.run(&mut replay).unwrap();
        assert_eq!(replay, got);
        batch.run_half(&mut half).unwrap();
        assert!(half
            .iter()
            .zip(&got)
            .all(|(&h, &v)| (oxn::tiles::half_to_f32(h) - v).abs() <= 0.001 * v.abs() + 1e-6));
        for (a, b) in got.iter().zip(want) {
            assert!((a - b).abs() < 1e-5 + 1e-5 * b.abs());
        }
    }
    d.close().unwrap();
}

#[cfg(feature = "device")]
#[test]
#[ignore = "Hexagon v73 resident MoE output sweep"]
fn live_moe_outputs() {
    let mut device = oxn::device::Device::open(1).unwrap();
    let mut cpu = Emu::new(8 << 20, 1);
    let (k, ff) = (512, 384);
    for code in CODES {
        let f = Fixture::new(2048, k, ff, [code; 3]);
        let all = [f.expert(2048)];
        let mut want = vec![0.; 2048 * k];
        Staging::for_moe(&mut cpu, k, ff, &all)
            .unwrap()
            .moe(k, ff, &all, &mut want)
            .unwrap();
        let mut stage = Staging::for_moe(&mut device, k, ff, &all).unwrap();
        for m in [64, 128, 256, 512, 1024, 2048] {
            let mut batch = stage.prepare_moe(k, ff, &[f.expert(m)], 0).unwrap();
            let mut got = vec![0.; m * k];
            let mut half = vec![0; m * k];
            batch.run(&mut got).unwrap();
            batch.run_half(&mut half).unwrap();
            for (i, ((&x, &h), &y)) in got.iter().zip(&half).zip(&want).enumerate() {
                assert!(
                    (x - y).abs() < 1e-5 + 1e-5 * y.abs(),
                    "{code:?} m={m} i={i} {x} vs {y}"
                );
                assert!(
                    (oxn::tiles::half_to_f32(h) - x).abs() <= 0.001 * x.abs() + 1e-6,
                    "{code:?} m={m} i={i}"
                );
            }
        }
    }
    device.close().unwrap();
}

#[cfg(feature = "device")]
#[test]
#[ignore = "Hexagon v73 high dynamic range Plain8 and non-dyadic scales"]
fn live_moe_range() {
    let mut device = oxn::device::Device::open(1).unwrap();
    let mut cpu = Emu::new(8 << 20, 1);
    let (m, k, ff) = (2048, 512, 384);
    for (unit, non_dyadic) in [(1. / 128., false), (1. / 517., true)] {
        let mut f = Fixture::new(m, k, ff, [Plain8; 3]);
        if non_dyadic {
            f.alpha.iter_mut().for_each(|a| *a *= 0.93713);
            f.row.iter_mut().for_each(|s| *s *= 1.0017);
        }
        let mut expert = f.expert(m);
        expert.gate.unit = unit;
        expert.up.unit = unit;
        expert.down.unit = unit;
        let batch = [expert];
        let mut want = vec![0.; m * k];
        let mut got = vec![0.; m * k];
        let mut half = vec![0; m * k];
        Staging::for_moe(&mut cpu, k, ff, &batch)
            .unwrap()
            .moe(k, ff, &batch, &mut want)
            .unwrap();
        let mut stage = Staging::for_moe(&mut device, k, ff, &batch).unwrap();
        let mut resident = stage.prepare_moe(k, ff, &batch, 0).unwrap();
        resident.run(&mut got).unwrap();
        resident.run_half(&mut half).unwrap();
        // A large unit amplifies cancellation. Measure the absolute error
        // relative to the peak reference amplitude of each individual row.
        for (a, b) in got.chunks_exact(k).zip(want.chunks_exact(k)) {
            let peak = b.iter().map(|x| x.abs()).fold(0., f32::max);
            assert!(a.iter().zip(b).all(|(x, y)| (x - y).abs() <= peak * 2e-6));
        }
        assert!(half
            .iter()
            .zip(&got)
            .all(|(&h, &x)| (oxn::tiles::half_to_f32(h) - x).abs() <= 0.001 * x.abs() + 1e-6));
    }
    device.close().unwrap();
}

// A DC gate yields a constant multiplier. The two transforms around
// SwiGLU cancel, placing up[1] on either side of an A8 half step.
fn edge_block(
    mut run: impl FnMut(Expert, &mut [f32]),
    gate: f32,
    unit: f32,
    ratio: f32,
) -> Vec<f32> {
    let mut weights = vec![128; 128 * 128];
    weights[0] = 129;
    let mut pair = weights.clone();
    pair[128] = 129;
    let mut eye = vec![128; 128 * 128];
    for i in 0..128 {
        eye[129 * i] = 129;
    }
    let row = [1.; 128];
    let mut up = row;
    up[1] = ratio;
    let mut act = [0; 128];
    act[0] = 1;
    let p = Projection {
        code: Plain8,
        weights: &weights,
        unit: gate,
        row: &row,
        out_signs: None,
    };
    let e = Expert {
        act: &act,
        alpha: &[1.],
        gate: p,
        up: Projection {
            weights: &pair,
            unit,
            row: &up,
            ..p
        },
        down: Projection {
            weights: &eye,
            unit: 1.,
            ..p
        },
        down_signs: None,
    };
    let mut y = vec![0.; 128];
    run(e, &mut y);
    y
}

macro_rules! edge_runner {
    ($device:expr) => {
        |e, y| {
            Staging::for_moe(&mut $device, 128, 128, &[e])
                .unwrap()
                .moe(128, 128, &[e], y)
                .map(|_| ())
                .unwrap()
        }
    };
}

#[test]
fn moe_edge_blocks() {
    let mut cpu = Emu::new(8 << 20, 1);
    for (g, u) in [(16., 1e-38), (-1132., 1e36), (f32::MAX, 1e30)] {
        assert_eq!(edge_block(edge_runner!(cpu), g, u, 0.25), vec![0.; 128]);
    }
    // Gate -995.606 yields post-FWHT gate -88.0 where exp(88) is still finite in FP32.
    let finite = edge_block(edge_runner!(cpu), -995.606, 1e36, 0.25);
    assert!(finite[0].is_finite() && finite[0] != 0.);
    let a = edge_block(edge_runner!(cpu), 16., 1., 63.49994 / 127.);
    let b = edge_block(edge_runner!(cpu), 16., 1., 63.50006 / 127.);
    assert!(b[0] - a[0] > 0.0005);
}

#[cfg(feature = "device")]
#[test]
#[ignore = "Hexagon v73 tiny scales and half-step replay"]
fn live_moe_edge_blocks() {
    let mut d = oxn::device::Device::open(1).unwrap();
    let mut cpu = Emu::new(8 << 20, 1);
    for (g, u) in [
        (16., 1e-38),
        (-995.606, 1e36),
        (-1132., 1e36),
        (f32::MAX, 1e30),
        (16., 1.),
    ] {
        for x in [63.49994, 63.50006] {
            let got = edge_block(edge_runner!(d), g, u, x / 127.);
            let want = edge_block(edge_runner!(cpu), g, u, x / 127.);
            for (a, b) in got.iter().zip(want) {
                assert!(
                    (a - b).abs() <= 2e-6 * b.abs(),
                    "g={g} u={u} x={x} {a} vs {b}"
                );
            }
        }
    }
    d.close().unwrap();
}

// 30 linear attention layers and 10 full attention layers (including K/V and indexer).
#[cfg(feature = "device")]
const DENSE: [(usize, usize, usize, usize); 7] = [
    (256, 2048, 8192, 40),
    (256, 2048, 4096, 30),
    (256, 4096, 2048, 40),
    (256, 2048, 512, 20),
    (256, 2048, 640, 10),
    (1024, 2048, 8192, 3),
    (2048, 2048, 8192, 3),
];

#[cfg(feature = "device")]
#[test]
#[ignore = "Hexagon v73 full dense FQ6 output comparison with CPU FP32"]
fn live_dense_parity() {
    let mut d = oxn::device::Device::open(1).unwrap();
    for (m, k, n, _) in DENSE {
        let s = Shape { m, k, n, code: Fq6 };
        let (a, w) = inputs(s);
        let mut stage = Staging::new(&mut d, s).unwrap();
        let exact = scaled(&mut stage, s, false, true);
        let fast = scaled(&mut stage, s, true, true);
        // Decode each column once. The scalar emulator repeats the same
        // weight decode for every row, which is costly at M=2048.
        let mut want = vec![0f32; m * n];
        for col in 0..n {
            let weights: Vec<_> = (0..k)
                .step_by(4)
                .flat_map(|l| reference_step(s, &w, col, l))
                .collect();
            for (r, row) in a.chunks_exact(k).enumerate() {
                let mut v = 0f32;
                for (b, (x, y)) in row
                    .as_chunks::<128>()
                    .0
                    .iter()
                    .zip(weights.as_chunks::<128>().0)
                    .enumerate()
                {
                    let dot: i32 = x
                        .iter()
                        .zip(y)
                        .map(|(&x, &y)| i32::from(x) * i32::from(y))
                        .sum();
                    let alpha = (1 + (r * (k / 128) + b) % 4) as f32 / 133.;
                    v += dot as f32 * alpha;
                }
                want[r * n + col] = (v * 0.125) * ((1 + col % 8) as f32 / 8.);
            }
        }
        for block in want.as_chunks_mut::<128>().0 {
            for distance in [1, 2, 4, 8, 16, 32, 64] {
                for pair in block.chunks_exact_mut(2 * distance) {
                    let (lo, hi) = pair.split_at_mut(distance);
                    for (x, y) in lo.iter_mut().zip(hi) {
                        (*x, *y) = (*x + *y, *x - *y);
                    }
                }
            }
            for (i, v) in block.iter_mut().enumerate() {
                *v *= if 0x5a & (1 << (i % 8)) == 0 {
                    0.088388346
                } else {
                    -0.088388346
                };
            }
        }
        check_scaled(s, &want, &exact, &fast);
    }
    d.close().unwrap();
}

#[cfg(feature = "device")]
#[test]
#[ignore = "Hexagon v73 scaled FQ6 DSP timings, excluding RPC and packing"]
fn live_dense_benchmark() {
    let mut d = oxn::device::Device::open(1).unwrap();
    for qfloat in [false, true] {
        eprintln!("QFloat={qfloat}");
        let mut total = 0u64;
        for (m, k, n, count) in DENSE {
            let s = Shape { m, k, n, code: Fq6 };
            let (a, w) = inputs(s);
            let mut stage = Staging::new(&mut d, s).unwrap();
            let alpha = vec![0.007; m * k / 128];
            let row = vec![0.013; n];
            let signs = vec![0x5a; n / 8];
            let mut dst = vec![0.; m * n];
            let mut times = Vec::new();
            for _ in 0..count {
                let output = if qfloat {
                    Output::ScaledQFloat
                } else {
                    Output::Scaled
                };
                let t = stage
                    .run(
                        s,
                        &a,
                        &w,
                        output(
                            Scale {
                                alpha: &alpha,
                                row: &row,
                                unit: 0.125,
                                signs: &signs,
                            },
                            &mut dst,
                        ),
                    )
                    .unwrap();
                times.push(u64::from(t.us));
            }
            assert!(dst.iter().all(|x| x.is_finite()));
            times.sort_unstable();
            let sum = times.iter().sum::<u64>();
            if m == 256 {
                total += sum;
            }
            eprintln!(
                "{s:?} calls={count} median_us={} sum_us={sum}",
                times[count / 2]
            );
        }
        eprintln!("140 dense DSP calls total_us={total}");
    }
    d.close().unwrap();
}

#[test]
fn t1p5_circular_history() {
    // Independent one-bit-at-a-time implementation of the 384-bit ring.
    let s = Shape {
        m: 64,
        k: 128,
        n: 32,
        code: T1p5,
    };
    let w: Vec<_> = (0..s.sizes(false).unwrap()[1])
        .map(|i| (i * 73 + 25) as u8)
        .collect();
    for t in 0..64 {
        let mut state = 0u32;
        for i in 360 + 6 * (t + 1)..384 + 6 * (t + 1) {
            let b = i % 384;
            state = state * 2 + u32::from(w[(b / 8) ^ 3] >> (7 - b % 8) & 1);
        }
        let r = state.wrapping_mul([0x229c08b7, 0x1721c301, 0x1cbe79b1, 0xef93fded][t % 4]);
        let expected = r
            .wrapping_add((r & 0x87878787).wrapping_mul(17))
            .to_le_bytes();
        assert_eq!(
            reference_step(s, &w, t / 4, t % 4 * 4).map(|q| q as u8 ^ 128),
            expected
        );
    }
}

#[test]
fn qfloat_workspace() {
    let mut d = Emu::new(925_696, 1);
    let f = Fixture::new(1, 2048, 512, [T1p5; 3]);
    let experts = [f.expert(1)];
    let mut stage = Staging::for_moe(&mut d, 2048, 512, &experts).unwrap();
    let mut batch = stage.prepare_moe(2048, 512, &experts, 0).unwrap();
    let mut y = vec![0.; 2048];
    assert!(batch.run(&mut y).is_err());
    assert_eq!(batch.run_qfloat(&mut y).unwrap().vtcm, 925_696);
}

#[cfg(feature = "device")]
#[test]
#[ignore = "requires Hexagon v73"]
fn live_qfloat_tail() {
    let mut d = oxn::device::Device::open(1).unwrap();
    for gate in [-80., -88., -96., -104., -105.] {
        let y = edge_block(
            |e, y| {
                let mut stage = Staging::for_moe(&mut d, 128, 128, &[e]).unwrap();
                let mut batch = stage.prepare_moe(128, 128, &[e], 0).unwrap();
                let stats = batch.run_qfloat(y).unwrap();
                assert_eq!(stats.refined, 0);
                assert_eq!(stats.vtcm, (512 << 10) + 20_480 + 512 * 128);
            },
            gate * 128f32.sqrt(),
            1e36,
            0.25,
        );
        assert!(y.iter().all(|v| v.is_finite()));
        if gate < -104. {
            assert!(y.iter().all(|&v| v == 0.));
        }
        if gate > -104. {
            assert!(y.iter().any(|&v| v != 0.));
        }
    }
    // Force a large product through the history-backed exceptional retry.
    let retried = edge_block(
        |e, y| {
            let mut stage = Staging::for_moe(&mut d, 128, 128, &[e]).unwrap();
            let mut batch = stage.prepare_moe(128, 128, &[e], 0).unwrap();
            let stats = batch.run_qfloat(y).unwrap();
            assert!(stats.refined > 0);
            assert_eq!(stats.vtcm, (512 << 10) + 20_480 + 512 * 128 + 3 * 128 * 128);
        },
        f32::MAX,
        1e30,
        0.25,
    );
    assert!(retried.iter().all(|&v| v == 0.));
}

fn direct_projection(mut stage: Staging<'_>, shape: Shape, iters: usize) {
    use std::time::Instant;
    let Shape { m, k, n, .. } = shape;
    let (a, w) = inputs(shape);

    let mut expected = vec![0; m * n];
    let mut out = vec![0; m * n];
    let blocks: Vec<_> = (0..k / 128 * m)
        .map(|i| {
            let q: [i8; 128] = a[(i % m) * k + i / m * 128..][..128].try_into().unwrap();
            BlockAct {
                q,
                sum: q.iter().map(|&v| i32::from(v)).sum(),
                scale: 1.,
            }
        })
        .collect();
    assert!(stage.prepare_buffers(shape, false, true).is_err());
    for _ in 0..iters {
        let start = Instant::now();
        stage
            .run(shape, &a, &w, Output::Raw(&mut expected))
            .unwrap();
        let sync = start.elapsed();
        for reuse in [false, true] {
            let start = Instant::now();
            let slot = stage.prepare_buffers(shape, false, reuse).unwrap();
            for ((src, c), s) in blocks
                .chunks_exact(m)
                .zip(slot.croutons.chunks_exact_mut(128 * m))
                .zip(slot.sums.chunks_exact_mut(m))
            {
                pack_crouton_k_block(c, s, &mut [], src, m).unwrap();
            }
            let pack = start.elapsed();
            slot.weights.copy_from_slice(&w);
            let begin = Instant::now();
            stage.submit_prepared().unwrap();
            let submit = begin.elapsed();
            assert!(stage.prepare_buffers(shape, false, false).is_err());
            std::hint::black_box(a.iter().take(4096).map(|&v| i32::from(v)).sum::<i32>());
            let stats = stage.wait_prepared(PreparedOutput::Raw(&mut out)).unwrap();
            eprintln!("FITQ reuse={reuse} sync={sync:?} pack={pack:?} submit={submit:?} total={:?} dsp={}us",start.elapsed(),stats.us);
            assert_eq!(out, expected);
        }
    }
    let mut want = vec![0.; m * n];
    let mut got = vec![0.; m * n];
    let row = vec![0.5; n];
    let signs = vec![0x5a; n / 8];
    stage
        .run(
            shape,
            &a,
            &w,
            Output::Scaled(
                Scale {
                    unit: 0.125,
                    row: &row,
                    signs: &signs,
                    alpha: &vec![1.; m * k / 128],
                },
                &mut want,
            ),
        )
        .unwrap();
    for reuse in [false, true] {
        let slot = stage.prepare_buffers(shape, true, reuse).unwrap();
        if !reuse {
            std::thread::scope(|scope| {
                for (((src, c), s), alpha) in blocks
                    .chunks_exact(m)
                    .zip(slot.croutons.chunks_exact_mut(128 * m))
                    .zip(slot.sums.chunks_exact_mut(m))
                    .zip(slot.alphas.chunks_exact_mut(m))
                {
                    scope.spawn(move || pack_crouton_k_block(c, s, alpha, src, m).unwrap());
                }
            });
        }
        slot.tail[..4].copy_from_slice(&0.125f32.to_le_bytes());
        for dst in slot.tail[4..4 + n * 4].as_chunks_mut::<4>().0 {
            dst.copy_from_slice(&0.5f32.to_le_bytes())
        }
        slot.tail[4 + 4 * n..].copy_from_slice(&signs);
        slot.weights.copy_from_slice(&w);
        stage.dispatch(PreparedOutput::Scaled(&mut got)).unwrap();
        assert!(got
            .iter()
            .zip(&want)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}
fn direct_experts(mut stage: Staging<'_>, experts: &[Expert], iters: usize) {
    use std::time::Instant;
    let mut expected = vec![0.; 64 * 512];
    let mut out = expected.clone();
    for _ in 0..iters {
        let t = Instant::now();
        stage.moe(512, 256, experts, &mut expected).unwrap();
        let sync = t.elapsed();
        let t = Instant::now();
        stage.submit_moe(512, 256, experts).unwrap();
        let submit = t.elapsed();
        std::hint::black_box(expected.iter().sum::<f32>());
        let stats = stage
            .wait_prepared(PreparedOutput::Scaled(&mut out))
            .unwrap();
        eprintln!(
            "MoE sync={sync:?} submit={submit:?} total={:?} dsp={}us",
            t.elapsed(),
            stats.us
        );
        assert_eq!(out, expected);
    }
}
macro_rules! direct_pack {
    ($d:ident, $iters:expr) => {{
        for slot in 0..3 {
            let mut args = [0; 8];
            args[slot] = 31;
            assert!($d.stream_submit_bf16(args).is_err());
            assert!($d.stream_submit_fitq(args).is_err());
            assert!($d.stream_submit_moe(args).is_err());
        }
        let shape = Shape {
            m: 256,
            k: 2048,
            n: 128,
            code: Fq6,
        };
        direct_projection(Staging::new(&mut $d, shape).unwrap(), shape, $iters);
        let f = Fixture::new(64, 512, 256, [Fq2p5; 3]);
        let experts = [f.expert(64)];
        direct_experts(
            Staging::for_moe(&mut $d, 512, 256, &experts).unwrap(),
            &experts,
            $iters,
        );
    }};
}
#[test]
fn direct_emulator() {
    let mut d = Emu::new(8 << 20, 1);
    direct_pack!(d, 1);
}
#[cfg(feature = "device")]
#[test]
#[ignore = "Hexagon v73"]
fn direct_live() {
    use oxn::Backend;
    let mut d = oxn::device::Device::open(1).unwrap();
    eprintln!("FastRPC baseline");
    direct_pack!(d, 11);
    d.prefill_stream(true);
    assert!(d.stream_ready(0));
    eprintln!("Doorbell");
    direct_pack!(d, 11);
    d.prefill_stream(false);
    d.close().unwrap();
}

#[cfg(feature = "device")]
#[test]
#[ignore = "requires Hexagon v73"]
fn live_qfloat_panels() {
    check_panels(true);
}

#[cfg(feature = "device")]
#[test]
#[ignore = "requires Hexagon v73"]
fn live_strict_panels() {
    check_panels(false);
}

#[cfg(feature = "device")]
fn check_panels(qfloat: bool) {
    let mut d = oxn::device::Device::open(1).unwrap();
    let (k, ff) = (2048, 512);
    for codes in [[T1p5; 3], [Fq2p5, Fq3p5, Fq2p5], [Fq6; 3]] {
        let f = Fixture::new(1025, k, ff, codes);
        let mut stage = Staging::for_moe(&mut d, k, ff, &[f.expert(1025)]).unwrap();
        let mut want = vec![0.0f32; 1025 * k];
        for (i, dst) in want.chunks_mut(64 * k).enumerate() {
            let mut e = f.expert(dst.len() / k);
            e.act = &f.a[i * 64 * k..][..dst.len()];
            e.alpha = &f.alpha[i * 64 * k / 128..][..dst.len() / 128];
            let mut single = stage.prepare_moe_native(k, ff, &[e], 0).unwrap();
            if qfloat {
                single.run_qfloat(dst)
            } else {
                single.run(dst)
            }
            .unwrap();
        }
        for m in [65, 192, 511, 512, 1025] {
            let mut got = vec![0.0f32; m * k];
            let experts = [f.expert(m)];
            for packed in [false, true] {
                let mut batch = if packed {
                    stage.prepare_moe(k, ff, &experts, 0)
                } else {
                    stage.prepare_moe_native(k, ff, &experts, 0)
                }
                .unwrap();
                let view = batch.run_view(qfloat).unwrap();
                assert_eq!(view.len(), got.len());
                got.copy_from_slice(view);
                assert!(got
                    .iter()
                    .zip(&want)
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            }
        }
    }
    d.close().unwrap();
}

#[cfg(feature = "device")]
#[test]
#[ignore = "requires Hexagon v73 with FITQ batch support"]
fn live_fitq_batch() {
    use oxn::{
        Backend, BatchArgs, BatchCmd, OP_BF16_GEMM, OP_FITQ2_GEMM, OP_FITQ2_MOE, OXN_PROTO_VER,
    };
    let mut d = oxn::device::Device::open(1).unwrap();
    let [x, w, y, cmd] = std::array::from_fn(|_| d.alloc(0, 32768).unwrap());
    let make = |op, m, code, mode| BatchCmd {
        op,
        ver: OXN_PROTO_VER,
        a: [
            x.slot, w.slot, y.slot, m, 128, 128, code, mode, 0, 0, 0, 0, 0, 0,
        ],
    };
    let list = [
        make(OP_FITQ2_GEMM, 64, 4, 0),
        make(OP_FITQ2_MOE, 1, 0, 8),
        make(OP_BF16_GEMM, 64, 0, 2),
    ];
    let args = BatchArgs {
        cmd_slot: cmd.slot,
        cmd_off: 0,
        count: 3,
        flags: 0,
    };
    // SAFETY: exclusive, page-aligned 32 KiB mappings. The descriptor and
    // three wire commands fit, and no operation is outstanding during writes.
    unsafe {
        x.ptr.write_bytes(0, x.len);
        w.ptr.write_bytes(0, w.len);
        x.ptr.cast::<u32>().write(64);
        x.ptr.cast::<u32>().add(1).write(0x040404);
    }
    for (field, value) in [(2, cmd.slot), (2, x.slot), (3, 0), (8, 1)] {
        let mut invalid = list;
        invalid[2].a[field] = value;
        // SAFETY: as above. BatchCmd is the 64-byte wire representation.
        unsafe {
            cmd.ptr
                .cast::<BatchCmd>()
                .copy_from_nonoverlapping(invalid.as_ptr(), invalid.len())
        };
        assert!(d.batch(0, &args).is_err());
    }
    for count in 1..=3 {
        // SAFETY: the preceding synchronous call returned before buffer reuse.
        unsafe {
            y.ptr.write_bytes(0xff, y.len);
            cmd.ptr
                .cast::<BatchCmd>()
                .copy_from_nonoverlapping(list.as_ptr(), list.len());
        }
        let stats = d.batch(0, &BatchArgs { count, ..args }).unwrap();
        assert_eq!(stats.steps, count);
        if count >= 2 {
            // SAFETY: the final operation writes zeros throughout its output.
            let bytes = if count == 2 { 32768 } else { 16384 };
            assert!(unsafe { std::slice::from_raw_parts(y.ptr, bytes) }
                .iter()
                .all(|&v| v == 0));
        }
    }
    d.close().unwrap();
}
