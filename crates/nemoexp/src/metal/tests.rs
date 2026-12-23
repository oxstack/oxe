use super::*;
use crate::{mxfp4, oxmx4z::tests::fixture};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

pub(crate) static OVERLAP_NS: AtomicU64 = AtomicU64::new(0);
pub(crate) static OVERLAP_CALLS: AtomicU64 = AtomicU64::new(0);

pub(super) fn uptime() -> f64 {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: writable timespec on the Metal GPU timestamp timebase.
    assert_eq!(
        unsafe { libc::clock_gettime(libc::CLOCK_UPTIME_RAW, &mut t) },
        0
    );
    t.tv_sec as f64 + t.tv_nsec as f64 * 1e-9
}

thread_local! {
    static LAST: std::cell::Cell<[f64; 3]> = const { std::cell::Cell::new([0.;3]) };
}

pub(super) fn record_overlap(before: f64, start: f64, end: f64, gpu: [f64; 3]) {
    LAST.set([start - before, gpu[1] - gpu[0], gpu[2]]);
    let seconds = (end.min(gpu[1]) - start.max(gpu[0])).max(0.);
    OVERLAP_NS.fetch_add((seconds * 1e9) as u64, Relaxed);
    OVERLAP_CALLS.fetch_add(1, Relaxed);
}

pub(crate) fn metrics(label: &str, a: &[Row], b: &[Row]) -> (f32, u32, f64) {
    assert_eq!(a.len(), b.len());
    let (mut aa, mut bb, mut ab) = (0., 0., 0.);
    let (mut abs, mut ulp) = (0f32, 0);
    for (x, y) in a.iter().zip(b) {
        assert_eq!(x.len(), y.len());
        for (&u, &v) in x.iter().zip(y) {
            assert!(u.is_finite() && v.is_finite());
            abs = abs.max((u - v).abs());
            let key = |v: f32| {
                if v.is_sign_negative() {
                    !v.to_bits()
                } else {
                    v.to_bits() | 0x80000000
                }
            };
            ulp = ulp.max(key(u).abs_diff(key(v)));
            aa += f64::from(u).powi(2);
            bb += f64::from(v).powi(2);
            ab += f64::from(u) * f64::from(v);
        }
    }
    println!(
        "{label} abs={abs:e} ulp={ulp} cos={:.15}",
        ab / (aa * bb).sqrt()
    );
    (abs, ulp, ab / (aa * bb).sqrt())
}

fn timed<T>(mut run: impl FnMut() -> T) -> (T, f64) {
    let mut result = run();
    let mut times = [0.; 7];
    for t in &mut times {
        let start = Instant::now();
        result = std::hint::black_box(run());
        *t = start.elapsed().as_secs_f64() * 1e3;
    }
    times.sort_by(f64::total_cmp);
    (result, times[3])
}

fn inputs(m: usize, d: usize) -> Batch {
    (0..m)
        .map(|t| {
            (0..d)
                .map(|i| ((i * 137 + t * 71) % 503) as f32 / 251. - 1.)
                .collect()
        })
        .collect()
}
fn unpack(record: &Record) {
    let image = Expert::Zip(record).image(768, 4096, 1.).unwrap();
    let mut cpu = vec![0u8; 768 * 4096 / 32 * 34];
    let mut gpu = vec![0u8; cpu.len()];
    record.decode(&mut cpu);
    // SAFETY: private full Nano image and exactly one raw output image.
    assert!(unsafe {
        nemo_metal_run(
            &Run {
                op: 2,
                shape: [768, 4096, 1, 1],
                images: &image,
                x: ptr::null(),
                nx: 0,
                y: gpu.as_mut_ptr().cast(),
                ny: gpu.len(),
                aux: TABLE.as_ptr().cast(),
                na: 512,
                ids: ptr::null_mut(),
                sparse: 0,
                rank: 0,
                trace: ptr::null_mut(),
            },
            1,
        )
    });
    assert!(
        cpu == gpu,
        "first mismatch {:?}",
        cpu.iter().zip(gpu).position(|(&u, v)| u != v)
    );
}

#[test]
#[ignore = "physical Apple GPU, OXE_NEMO_METAL=on OXE_NEMO_METAL_OXMX4Z=1"]
fn wave_n1() {
    assert!(compressed());
    let (d, h) = (NANO.latent, NANO.hidden);
    let seed = fixture(d, h);
    // A uniform-nibble stress case alongside the compressible codec fixture.
    for uniform in [true, false] {
        let mut rng = 123456789;
        let mut raw: Vec<_> = (0..10)
            .map(|i| {
                let mut v = memmap2::MmapMut::map_anon(seed.len()).unwrap();
                v.copy_from_slice(&seed);
                for (j, b) in v[..seed.len() / 2]
                    .as_chunks_mut::<17>()
                    .0
                    .iter_mut()
                    .enumerate()
                {
                    b[0] = 119 + ((j + i) % 5) as u8;
                    b[1..].rotate_left(i);
                }
                if uniform {
                    for block in v.as_chunks_mut::<17>().0 {
                        block[0] = 119 + crate::oxmx4z::tests::random(&mut rng) % 5;
                        for c in &mut block[1..] {
                            *c = crate::oxmx4z::tests::random(&mut rng);
                        }
                    }
                }
                // The first 32 hidden rows vanish exactly. Compare both
                // W2 layouts with a real zero tile and a nonzero tail.
                v[..32 * (d / 32) * 17].fill(0);
                v
            })
            .collect();
        let mut ggml = Vec::new();
        if uniform {
            for image in &mut raw {
                let mut original = memmap2::MmapMut::map_anon(image.len()).unwrap();
                original.copy_from_slice(image);
                let n = image.len() / 2;
                mxfp4::PackedW2::pack(&original[n..], h, d)
                    .unwrap()
                    .store(&mut image[n..]);
                ggml.push(original);
            }
        }
        println!("uniform={uniform}");
        let zip: Vec<_> = raw
            .iter()
            .filter(|_| !uniform)
            .map(|v| Record::encode(v).unwrap())
            .collect();
        for r in &zip {
            unpack(r)
        }
        if !uniform {
            // Every lane can use a different expert order and a mix of
            // compressed and raw slots, including partial MTP routes.
            let x = inputs(3, d);
            for k in 1..=10 {
                let mut routes = Vec::new();
                let mut plain = Vec::new();
                for i in 0..3 * k {
                    let id = (i + i / k) % 10;
                    plain.push(Expert::Raw(&raw[id]));
                    routes.push(if i % 2 == 0 {
                        Expert::Zip(&zip[id])
                    } else {
                        Expert::Raw(&raw[id])
                    });
                }
                let w = vec![1. / k as f32; 3 * k];
                assert_eq!(
                    moe(&routes, &w, &x, h).unwrap(),
                    moe(&plain, &w, &x, h).unwrap()
                );
            }
        }
        let regs: Vec<Registration> = (0..10).map(|_| Default::default()).collect();
        let bytes = seed.len() * 10;
        let zbytes = zip
            .iter()
            .map(|r| r.len() + r.indexed().unwrap().1.len() * 16)
            .sum::<usize>();
        println!(
            "threads={} raw={bytes} zip={zbytes}",
            rayon::current_num_threads()
        );
        for m in [1, 2, 4, 8, 16, 32] {
            let x = inputs(m, d);
            let weights: Vec<_> = (0..10 * m).map(|i| ((i % 10 + 1) as f32) / 55.).collect();
            let images: Vec<_> = raw
                .iter()
                .zip(&regs)
                .map(|(v, reg)| Expert::Resident(v, reg))
                .cycle()
                .take(m * 10)
                .collect();
            let records: Vec<_> = zip.iter().map(Expert::Zip).cycle().take(m * 10).collect();
            let (cpu, tc) = timed(|| {
                let input = mxfp4::Input::batch(&x, false);
                let mut jobs = vec![];
                for chunk in input.chunks(mxfp4::GROUP) {
                    for v in &raw {
                        let (up, down) = v.split_at(v.len() / 2);
                        jobs.push(mxfp4::Expert {
                            up,
                            down,
                            inputs: chunk.iter().collect(),
                        });
                    }
                }
                let (rows, _) = mxfp4::evaluate(
                    &mut Default::default(),
                    &jobs,
                    NANO,
                    &mut Default::default(),
                );
                let mut out = vec![vec![0.; d]; m];
                for (i, batch) in rows.iter().enumerate() {
                    for (j, row) in batch.iter().enumerate() {
                        let t = i / 10 * mxfp4::GROUP + j;
                        for (y, &v) in out[t].iter_mut().zip(row) {
                            *y += v * weights[t * 10 + i % 10]
                        }
                    }
                }
                out
            });
            let (gpu, tg) = timed(|| moe(&images, &weights, &x, h).unwrap());
            if uniform && m == 1 {
                assert!(regs.iter().all(|reg| reg.0.get().unwrap().0 != 0));
                let mut layers = [Layer {
                    experts: &images,
                    weights: &weights,
                    x: &x,
                    h,
                }; 28];
                let reversed: Vec<_> = weights.iter().copied().rev().collect();
                layers[1].weights = &reversed;
                let other = moe(&images, &reversed, &x, h).unwrap();
                assert_ne!(other, gpu);
                let (sweep, ts) = timed(|| moe_sweep(&layers).unwrap());
                for (i, row) in sweep.iter().enumerate() {
                    assert_eq!(row, if i == 1 { &other } else { &gpu });
                }
                println!("28 independent sweeps {ts:.6} ms");
            }
            if uniform {
                let routes: Vec<_> = ggml.iter().map(|v| &v[..]).cycle().take(m * 10).collect();
                let (direct, td) = timed(|| mxfp4::metal_moe(&routes, &weights, &x).unwrap());
                println!("M={m} cpu={tc:.6} raw={tg:.6} direct={td:.6}");
                assert!(metrics("cpu/raw", &cpu, &gpu).0 < 1e-5);
                assert_eq!(metrics("raw/direct", &gpu, &direct).1, 0);
                continue;
            }
            let (compressed, tz) = timed(|| moe(&records, &weights, &x, h).unwrap());
            println!("M={m} cpu={tc:.6} raw={tg:.6} zip={tz:.6}");
            assert!(metrics("cpu/raw", &cpu, &gpu).0 < 1e-5);
            assert_eq!(metrics("raw/zip", &gpu, &compressed).1, 0);
        }
    }
    let head = crate::weights::bench_matrix(NANO.vocab, NANO.d);
    for m in [1, 4] {
        let x = inputs(m, NANO.d);
        let ((cpu, expected), tc) = timed(|| {
            let y = q8::Shared::new(&x).apply(&head.packed, NANO.vocab);
            let ids = crate::engine::head_winners(&y);
            (y, ids)
        });
        let ((gpu, ids), tg) = timed(|| {
            dense(
                &head.registration,
                Dense::Q8(&head.packed),
                &q8::Shared::new(&x),
                NANO.d,
                NANO.vocab,
            )
            .unwrap()
        });
        println!("head M={m} cpu={tc:.6} gpu={tg:.6} ids={ids:?}");
        assert_eq!(ids, expected);
        assert_eq!(metrics("head", &cpu, &gpu).1, 0);
    }
    drop(head);
    let mut head = crate::weights::bench_decay(NANO.vocab, NANO.d);
    for (i, w) in head.data.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        *w = half::bf16::from_f32(((i as u32).wrapping_mul(2654435761) as i32) as f32 * 1e-11)
            .to_le_bytes();
    }
    for m in [1, 4] {
        let x = inputs(m, NANO.d);
        let ((cpu, expected), tc) = timed(|| {
            let y = head.project_cpu(&q8::Shared::new(&x), NANO.vocab, &mut Default::default());
            let ids = crate::engine::head_winners(&y);
            (y, ids)
        });
        let ((gpu, ids), tg) = timed(|| {
            dense(
                &head.registration,
                Dense::Bf16(&head.data),
                &q8::Shared::new(&x),
                NANO.d,
                NANO.vocab,
            )
            .unwrap()
        });
        println!("bf16 M={m} cpu={tc:.6} gpu={tg:.6} ids={ids:?}");
        assert_eq!(ids, expected);
        assert_eq!(metrics("bf16", &cpu, &gpu).1, 0);
    }
}

#[test]
#[ignore = "physical Apple GPU, OXE_NEMO_METAL=on"]
fn dense_formats() {
    let (d, rows) = (256, 128);
    let x = inputs(4, d);
    let input = q8::Shared::new(&x);
    let w = inputs(rows, d);
    for half in [true, false] {
        let bits: Vec<u16> = w
            .iter()
            .flatten()
            .map(|&v| {
                if half {
                    half::f16::from_f32(v).to_bits()
                } else {
                    half::bf16::from_f32(v).to_bits()
                }
            })
            .collect();
        let bytes = bytemuck::cast_slice(&bits);
        let weights = if half {
            Dense::F16(bytes)
        } else {
            Dense::Bf16(bytes)
        };
        let cpu: Batch = x
            .iter()
            .map(|x| {
                bits.chunks_exact(d)
                    .map(|row| {
                        let mut a = [0.; 8];
                        for (i, &b) in row.iter().enumerate() {
                            let v = if half {
                                half::f16::from_bits(b).to_f32()
                            } else {
                                half::bf16::from_bits(b).to_f32()
                            };
                            a[i % 8] += v * x[i];
                        }
                        a.iter().sum()
                    })
                    .collect()
            })
            .collect();
        let gpu = dense(&Registration::default(), weights, &input, d, rows)
            .unwrap()
            .0;
        assert_eq!(metrics(if half { "F16" } else { "BF16" }, &cpu, &gpu).1, 0);
    }
    let mut q = vec![0; rows * d / 32 * 18];
    for (mut row, dst) in w.into_iter().zip(q.chunks_exact_mut(d / 32 * 18)) {
        crate::q4::pack_row(&mut row, dst).unwrap();
    }
    crate::q4::interleave(&mut q, d);
    let cpu = crate::q4::project::<false>(&input, &q, rows, &mut Default::default());
    let gpu = dense(&Registration::default(), Dense::Q4(&q), &input, d, rows)
        .unwrap()
        .0;
    assert_eq!(metrics("Q4", &cpu, &gpu).1, 0);
    let head = crate::weights::bench_matrix(rows, d);
    let cpu = input.apply(&head.packed, rows);
    let gpu = dense(&head.registration, Dense::Q8(&head.packed), &input, d, rows)
        .unwrap()
        .0;
    assert!(metrics("Q8", &cpu, &gpu).0 < 1e-5);
}

#[test]
fn invalid_shapes() {
    assert!(Expert::Raw(&[0; 16]).image(32, 32, 1.).is_none());
    assert!(moe(&[], &[], &[], 32).is_none());
    assert!(moe(&[Expert::Raw(&[])], &[1.], &[vec![0.; 32]], 4096).is_none());
}

#[test]
#[ignore = "physical Apple GPU, OXE_NEMO_METAL=on"]
fn trellis() {
    use crate::stq::Rate;
    assert!(enabled());
    for rate in [Rate::Two, Rate::TwoAndHalf, Rate::Three] {
        for sparse in [false, true] {
            for m in 1usize..=8 {
                let bench = sparse && m.is_power_of_two();
                let count = if bench { 10 } else { 1 };
                let x = inputs(m, NANO.latent);
                let records = vec![(rate, m); count];
                let mut run = crate::stq::tests::metal_fixture(&records, sparse, &x);
                let ((cpu, cpu_zeros), a) = if bench {
                    timed(|| run(false, false))
                } else {
                    (run(false, false), 0.)
                };
                let ((gpu, gpu_zeros), b) = if bench {
                    timed(|| run(true, false))
                } else {
                    (run(true, false), 0.)
                };
                assert_eq!(cpu_zeros, gpu_zeros);
                if bench {
                    let mb =
                        (count * 2 * NANO.latent * NANO.hidden / 512 * rate.tile()) as f64 / 1e6;
                    println!("{rate:?} M={m} CPU={:.2} GPU={:.2} GB/s", mb / a, mb / b);
                }
                let (abs, _, cos) = metrics(&format!("{rate:?} sparse={sparse} M={m}"), &cpu, &gpu);
                assert!(abs <= 5e-5 && cos >= 0.999999);
            }
        }
    }
}

#[test]
#[ignore = "physical Apple GPU, OXE_NEMO_METAL=on"]
fn trellis_mixed_ring() {
    use crate::stq::Rate::*;
    let x = inputs(8, NANO.latent);
    let records = [(Three, 1), (TwoAndHalf, 8), (Two, 3)];
    for sparse in [false, true] {
        let mut run = crate::stq::tests::metal_fixture(&records, sparse, &x);
        let (cpu, zeros) = run(false, false);
        let (gpu, count) = run(true, false);
        assert_eq!(zeros, count);
        let (abs, _, cos) = metrics("mixed", &cpu, &gpu);
        assert!(abs <= 5e-5 && cos >= 0.999999);
        assert_eq!(gpu, run(true, false).0);
        // Overwrite the same complete pages immediately after a joined
        // submission. Previously resident weights must no longer contribute.
        let (cleared, count) = run(true, true);
        assert_eq!(count, 12 * NANO.hidden as u64);
        assert!(cleared.iter().flatten().all(|&v| v == 0.));
    }
}

#[test]
#[ignore = "physical Apple GPU, OXE_NEMO_METAL=on"]
fn gdp_wy_parity() {
    use crate::graph::{
        mixer_tests::{data, gdp_inputs},
        scan,
    };
    assert!(enabled());
    for t in [1, 9, 16, 64, 256, 1024, 4096] {
        let (x, a, b) = gdp_inputs(t, NANO);
        for seeded in [false, true] {
            let mut state = if seeded {
                data(24 * 8192, 313)
            } else {
                vec![0.; 24 * 8192]
            };
            let mut expected = state.clone();
            let mut y = vec![0.; 24 * 64 * t];
            let mut reference = y.clone();
            scan(NANO, &mut expected, &mut reference, &x, &a, &b);
            assert!(gdp_wy(&mut state, &mut y, &x, &a, &b));
            for (name, got, want) in [("output", y, reference), ("state", state, expected)] {
                let mut max = 0f32;
                let (mut aa, mut ab, mut bb) = (0., 0., 0.);
                for (u, v) in got.into_iter().zip(want) {
                    assert!(u.is_finite() && v.is_finite());
                    max = max.max((u - v).abs());
                    let (u, v) = (f64::from(u), f64::from(v));
                    aa += u * u;
                    ab += u * v;
                    bb += v * v;
                }
                let cos = ab / (aa * bb).sqrt();
                println!("T={t} seeded={seeded} {name} abs={max:e} cos={cos:.15}");
                assert!(max <= 1e-5 && cos >= 0.999999);
            }
        }
    }
}

#[test]
#[ignore = "physical Apple GPU, OXE_NEMO_METAL=on, release"]
fn gdp_wy_bench() {
    use crate::graph::{
        mixer_tests::{data, gdp_inputs},
        scan,
    };
    assert!(enabled());
    for t in [64, 256, 1024, 4096] {
        let (x, a, b) = gdp_inputs(t, NANO);
        let initial = data(24 * 8192, 313);
        let mut state = initial.clone();
        let mut y = vec![0.; 24 * 64 * t];
        let mut times = [[0.; 7]; 2];
        for round in 0..8 {
            for i in 0..2 {
                let gpu = (i + round) % 2;
                state.copy_from_slice(&initial);
                let start = Instant::now();
                if gpu == 1 {
                    assert!(gdp_wy(&mut state, &mut y, &x, &a, &b));
                } else {
                    scan(NANO, &mut state, &mut y, &x, &a, &b);
                }
                if round > 0 {
                    times[gpu][round - 1] = start.elapsed().as_secs_f64() * 1e3;
                }
            }
        }
        for arm in &mut times {
            arm.sort_by(f64::total_cmp);
        }
        let [cpu, gpu] = times.map(|arm| arm[3]);
        println!("T={t} CPU={cpu:.4} GPU={gpu:.4} speedup={:.3}x", cpu / gpu);
    }
}

#[test]
fn w2_nonfinite() {
    for bf in [true, false] {
        let inf: u16 = if bf { 0x7f80 } else { 0x7c00 };
        for bits in [inf, inf | 0x8000, inf + 1, 0xffff] {
            assert!(!finite_weights(&bits.to_le_bytes(), bf));
        }
        assert!(finite_weights(&(inf - 1).to_le_bytes(), bf));
    }
}

#[test]
#[ignore = "physical Apple GPU, OXE_NEMO_METAL=on"]
fn sparse_w2() {
    for (cols, zero) in [(4096, 5227), (12288, 7055)] {
        let rows = 3072;
        let bits: Vec<u16> = (0..rows * cols)
            .map(|i| ((i * 337) % 65536) as u16 & 0x9fff | 0x2000)
            .collect();
        for bf in [true, false] {
            let mut reg = Registration::default();
            reg.prepare_w2(bytemuck::cast_slice(&bits), bf);
            assert!(reg.sparse_w2());
            let weights = || {
                if bf {
                    Dense::Bf16(bytemuck::cast_slice(&bits))
                } else {
                    Dense::F16(bytemuck::cast_slice(&bits))
                }
            };
            for threshold in [0, zero, 10000] {
                let mut x = inputs(1, cols);
                for (i, v) in x[0].iter_mut().enumerate() {
                    *v = if (i * 7919) % 10000 < threshold {
                        0.
                    } else {
                        v.abs() + 0.01
                    };
                }
                let input = q8::Shared::new(&x);
                let run = |sparse| {
                    project(&reg, weights(), &input, cols, rows, sparse)
                        .unwrap()
                        .0
                };
                let (a, ms) = timed(|| run(false));
                let (b, nz) = timed(|| run(true));
                assert_eq!(metrics("W2", &a, &b).1, 0);
                // Independent CPU reference for the native eight-lane fold.
                for (row, &score) in bits.chunks_exact(cols).zip(&b[0]).take(32) {
                    let mut sums = [0f32; 8];
                    for (j, &v) in row.iter().enumerate() {
                        let w = if bf {
                            half::bf16::from_bits(v).to_f32()
                        } else {
                            half::f16::from_bits(v).to_f32()
                        };
                        sums[j % 8] += w * x[0][j];
                    }
                    assert_eq!(score.to_bits(), sums.into_iter().sum::<f32>().to_bits());
                }
                println!(
                    "cols={cols} bf16={bf} zeros={} dense_ms={ms:.4} sparse_ms={nz:.4}",
                    x[0].iter().filter(|&&v| v == 0.).count()
                );
            }
        }
    }
}

#[test]
#[ignore = "physical Apple GPU, OXE_NEMO_METAL=on, optimized"]
fn gdp_recurrent() {
    use crate::gdp_ref::{self, Step};
    use crate::graph::{
        mixer_tests::{data, gdp_inputs},
        scan,
    };
    assert!(enabled());
    for m in [1, 4, 32, 256] {
        let (x, a, b) = gdp_inputs(m, NANO);
        let initial = data(24 * 8192, 313);
        let mut state = initial.clone();
        let mut y = vec![0.; m * 24 * 64];
        let mut first = vec![0.; state.len()];
        assert!(gdp_scan(
            &mut state,
            &mut y,
            &x,
            &a,
            &b,
            true,
            Some(&mut first),
            None
        ));
        let mut one = initial.clone();
        let mut out = vec![0.; 24 * 64];
        assert!(gdp_scan(
            &mut one,
            &mut out,
            &x[..16896],
            &a[..1].to_vec(),
            &b[..1].to_vec(),
            true,
            None,
            None
        ));
        assert_eq!(first, one);
        let mut errors = [0f32; 2];
        let check = |max: &mut f32, u: f32, v: f32| {
            assert!(u.is_finite() && v.is_finite());
            *max = max.max((u - v).abs());
        };
        let scalar = |state: &mut [f32], y: &mut [f32]| {
            for h in 0..24 {
                let index = |i: usize, k: usize| h * 8192 + k * 64 + i;
                let mut s: gdp_ref::State =
                    std::array::from_fn(|i| std::array::from_fn(|k| state[index(i, k)]));
                for (t, row) in x.as_chunks::<16896>().0.iter().enumerate() {
                    let normalized = |j: usize| {
                        let z = &row[(j * 24 + h) * 128..][..128];
                        let r = (z.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt().recip();
                        std::array::from_fn(|k| z[k] * r)
                    };
                    let mut o = [0.; 64];
                    gdp_ref::step(
                        &mut s,
                        &Step {
                            decay: a[t][h],
                            beta: std::array::from_fn(|j| b[t][j * 24 + h]),
                            query: &normalized(0),
                            keys: &std::array::from_fn(|j| normalized(j + 1)),
                            values: &std::array::from_fn(|j| {
                                row[12288 + (j * 24 + h) * 64..][..64].try_into().unwrap()
                            }),
                        },
                        &mut o,
                    );
                    for (i, v) in o.into_iter().enumerate() {
                        y[(h * m + t) * 64 + i] = v;
                    }
                }
                for (i, row) in s.iter().enumerate() {
                    for (k, &v) in row.iter().enumerate() {
                        state[index(i, k)] = v;
                    }
                }
            }
        };
        let mut reference = initial.clone();
        let mut output = vec![0.; y.len()];
        scalar(&mut reference, &mut output);
        for (&u, v) in y.iter().zip(output) {
            check(&mut errors[0], u, v);
        }
        for (&u, v) in state.iter().zip(reference) {
            check(&mut errors[1], u, v);
        }
        println!("M={m} abs={errors:?}");
        assert!(errors.iter().all(|&v| v < 1e-5));
        let mut times = [[0.; 15]; 7];
        for round in 0..17 {
            for i in 0..4 {
                let arm = (round + i) % 4;
                state.copy_from_slice(&initial);
                let mut timing = [0.; 3];
                let start = Instant::now();
                if arm == 3 {
                    scalar(&mut state, &mut y);
                } else if arm == 0 {
                    scan(NANO, &mut state, &mut y, &x, &a, &b);
                } else {
                    assert!(gdp_scan(
                        &mut state,
                        &mut y,
                        &x,
                        &a,
                        &b,
                        arm == 2,
                        None,
                        Some(&mut timing)
                    ));
                }
                let elapsed = start.elapsed().as_secs_f64();
                if round >= 2 {
                    times[arm][round - 2] = elapsed;
                    if arm == 2 {
                        for (k, v) in timing.into_iter().enumerate() {
                            times[4 + k][round - 2] = v;
                        }
                    }
                }
            }
        }
        let medians = times.map(|mut row| {
            row.sort_by(f64::total_cmp);
            row[7] * 1e6
        });
        println!("M={m} median_us [cpu,wy,recurrent,scalar,encode,gpu,wait]={medians:.3?}");
    }
}

#[test]
#[ignore = "physical Apple GPU, OXE_NEMO_METAL=on"]
fn trellis_batched() {
    use crate::stq::Rate::*;
    for records in [
        [(Three, 1), (TwoAndHalf, 2), (Two, 3)].repeat(7),
        vec![(Three, 8); 10], // count * max_m fills all 80 scratch slots.
    ] {
        let x = inputs(records.iter().map(|r| r.1).max().unwrap(), NANO.latent);
        for sparse in [false, true] {
            let mut run = crate::stq::tests::metal_fixture(&records, sparse, &x);
            let (cpu, zeros) = run(false, false);
            let (gpu, count) = run(true, false);
            assert_eq!(zeros, count);
            let mut separate = crate::stq::tests::metal_fixture_grouped(&records, sparse, &x, 10);
            assert_eq!((gpu.clone(), count), separate(true, false));
            let (_, _, cos) = metrics("batched", &cpu, &gpu);
            assert!(cos >= 0.999999);
            assert_eq!(gpu, run(true, false).0);
        }
    }
}

#[test]
#[ignore = "physical Apple GPU, OXE_NEMO_METAL=on, run in isolation"]
fn scoped_completion() {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    unsafe extern "C" {
        fn nemo_metal_allocated() -> usize;
    }
    assert!(enabled());
    // SAFETY: only reads the initialized singleton device's allocation count.
    let allocated = || unsafe { nemo_metal_allocated() };
    let (d, h) = (NANO.latent, NANO.hidden);
    let seed = fixture(d, h);
    let mut arena = memmap2::MmapMut::map_anon(seed.len() * 10).unwrap();
    for record in arena.chunks_exact_mut(seed.len()) {
        record.copy_from_slice(&seed);
    }
    // Force the native staging cap after encoding several valid layers.
    // No partially encoded command should submit or invoke overlap work.
    let unaligned = [Expert::Raw(&arena[1..=seed.len()])];
    let input = inputs(1, d);
    let oversized = [Layer {
        experts: &unaligned,
        weights: &[1.],
        x: &input,
        h,
    }; 21];
    let mut invoked = false;
    assert!(scoped_sweep(&oversized, Some(&mut || invoked = true)).is_none());
    assert!(!invoked);
    let regs: Vec<Registration> = (0..10).map(|_| Default::default()).collect();
    for m in [1, 2, 4, 8, 16, 32] {
        let x = inputs(m, d);
        let images: Vec<_> = arena
            .chunks_exact(seed.len())
            .zip(&regs)
            .map(|(v, r)| Expert::Resident(v, r))
            .cycle()
            .take(m * 10)
            .collect();
        let weights = vec![0.1; images.len()];
        let layers = [Layer {
            experts: &images,
            weights: &weights,
            x: &x,
            h,
        }];
        let expected = moe_sweep(&layers).unwrap();
        for (i, row) in x.iter().enumerate() {
            let solo = moe(
                &images[i * 10..i * 10 + 10],
                &weights[i * 10..i * 10 + 10],
                std::slice::from_ref(row),
                h,
            )
            .unwrap();
            assert!(solo[0]
                .iter()
                .zip(&expected[0][i])
                .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
        }
        let mut times = [[0.; 15]; 3];
        let mut before = 0;
        for i in 0..18 {
            let got = scoped_sweep(&layers, Some(&mut || {})).unwrap();
            assert_eq!(expected, got);
            if i == 2 {
                before = allocated();
            }
            if i >= 3 {
                for (row, v) in times.iter_mut().zip(LAST.get()) {
                    row[i - 3] = v;
                }
            }
        }
        let medians = times.map(|mut row| {
            row.sort_by(f64::total_cmp);
            row[7] * 1e6
        });
        println!(
            "M={m} async_us [encode,gpu,wait]={medians:.3?} allocated={before} -> {}",
            allocated()
        );
        assert!(catch_unwind(AssertUnwindSafe(|| {
            scoped_sweep(&layers, Some(&mut || panic!("cancel after submit")))
        }))
        .is_err());
        assert_eq!(expected, moe_sweep(&layers).unwrap());
        assert!(scoped_sweep(&layers, Some(&mut || {})).is_some());
        std::thread::sleep(std::time::Duration::from_millis(10));
        assert!(allocated() <= before);
    }
}

#[test]
#[ignore = "physical Apple GPU, OXE_NEMO_METAL=experimental, run in isolation"]
fn resident_abba() {
    unsafe extern "C" {
        fn nemo_metal_allocated() -> usize;
        fn nemo_metal_commits() -> usize;
        fn nemo_metal_growths() -> usize;
    }
    assert!(experimental());
    // SAFETY: reads the initialized device's allocation counter only.
    let allocated = || unsafe { nemo_metal_allocated() };
    // SAFETY: read-only counters on the benchmark thread.
    let commits = || unsafe { nemo_metal_commits() };
    let growths = || unsafe { nemo_metal_growths() };
    for (d, l, n, k) in [(2688, 1024, 128, 6), (3072, 768, 512, 10)] {
        let h = 4096;
        let mut seed = 99u32;
        let mut matrix = |rows, cols| {
            let mut w = crate::weights::bench_decay(rows, cols);
            for b in w.data.as_chunks_mut::<2>().0 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *b = half::bf16::from_f32((seed as i32 as f32) * 1e-11).to_le_bytes();
            }
            w
        };
        let layers: Vec<_> = (0..40)
            .map(|_| (matrix(l, d), matrix(h, d), matrix(d, h), matrix(d, l)))
            .collect();
        // Distinct mappings for every expert. Reuse the bank across layers.
        let record = fixture(l, h);
        let mut bank = memmap2::MmapMut::map_anon(record.len() * n).unwrap();
        for (i, chunk) in bank.chunks_exact_mut(record.len()).enumerate() {
            chunk.copy_from_slice(&record);
            chunk[1] = i as u8;
        }
        let regs: Vec<Registration> = (0..n).map(|_| Default::default()).collect();
        let experts: Vec<_> = bank
            .chunks_exact(record.len())
            .zip(&regs)
            .map(|(b, r)| Expert::Resident(b, r))
            .collect();
        for m in [1, 4, 5, 6, 7, 8] {
            let x = inputs(m, d);
            let mut p = inputs(n, m).concat();
            kernels_sys::router::sigmoid_in_place(&mut p);
            let bias = vec![0.; n];
            // Equal scores span several SIMD lanes and expert stripes.
            let tied = vec![0.5; n * m];
            let (_, ties) = stage::route_down(&layers[0].0, &x, &tied, &bias, k).unwrap();
            assert!(ties
                .chunks_exact(k)
                .all(|row| row.iter().copied().eq(0..k as u32)));
            let norm = vec![1.; l];
            let mut ranks = vec![];
            for t in 0..m {
                let mut order: Vec<_> = (0..n).collect();
                order.sort_by(|&i, &j| p[j * m + t].total_cmp(&p[i * m + t]));
                ranks.extend(order[..k].iter().map(|&i| i as u32));
            }
            let images: Vec<_> = ranks.iter().map(|&id| experts[id as usize]).collect();
            let weights = vec![1. / k as f32; m * k];
            let run = |trial: bool| {
                let mut times = [0.; 3];
                let mut outputs = vec![];
                let initial = commits();
                for (down, shared, back, up) in &layers {
                    let start = Instant::now();
                    let latent = if trial && (5..=7).contains(&m) {
                        let (y, ids) = stage::route_down(down, &x, &p, &bias, k).unwrap();
                        assert_eq!(ids, ranks);
                        y
                    } else {
                        down.apply(&x)
                    };
                    times[0] += start.elapsed().as_secs_f64();
                    let start = Instant::now();
                    let layer = Layer {
                        experts: &images,
                        weights: &weights,
                        x: &latent,
                        h,
                    };
                    let mut a = vec![];
                    let sum = if trial {
                        let projection = stage::Projection::new(shared, &x).unwrap();
                        sweep(&[layer], None, Some((&projection, &mut a)))
                            .unwrap()
                            .pop()
                            .unwrap()
                    } else {
                        let y = moe_sweep(&[layer]).unwrap().pop().unwrap();
                        a = shared.apply(&x);
                        y
                    };
                    for v in a.iter_mut().flatten() {
                        *v = mxfp4::squared_relu(*v);
                    }
                    let r = crate::graph::normalized(sum, &norm);
                    times[1] += start.elapsed().as_secs_f64();
                    let start = Instant::now();
                    let y = if trial && m >= 4 {
                        stage::merge(back, &a, up, &r).unwrap()
                    } else {
                        let mut y = back.apply(&a);
                        crate::graph::add(&mut y, up.apply(&r));
                        y
                    };
                    times[2] += start.elapsed().as_secs_f64();
                    outputs.extend(latent.into_iter().chain(y).flatten().map(f32::to_bits));
                }
                (outputs, times.map(|t| t * 25.), commits() - initial)
            };
            let expected = run(false).0;
            assert!(run(true).0 == expected, "parity m={m}");
            let before = allocated();
            let warmed = growths();
            for trial in [false, true, true, false].into_iter().cycle().take(12) {
                let (got, ms, sync) = run(trial);
                assert!(got == expected);
                assert_eq!(growths(), warmed);
                let total = ms.iter().sum::<f64>();
                let gb = (4 * d * (h + l) + record.len() * m * k) as f64 / 1e6 / total;
                println!("d={d} m={m} trial={trial} stages={ms:.4?} ms={total:.4} GB/s={gb:.2} CB={sync} delta={}",allocated() as i64-before as i64);
            }
            assert_eq!(allocated(), before);
        }
    }
}

pub(super) fn abba(mut run: impl FnMut(bool, usize) -> Batch) {
    for i in 0..8 {
        std::hint::black_box(run(i % 2 == 1, i));
    }
    let mut times = Vec::new();
    for b in [false, true, true, false] {
        let mut samples = Vec::new();
        for i in 0..48 {
            let start = Instant::now();
            std::hint::black_box(run(b, i));
            samples.push(start.elapsed().as_secs_f64() * 1e6);
        }
        samples.sort_by(f64::total_cmp);
        times.push((samples[23] + samples[24]) / 2.);
    }
    println!(
        "ABBA wall us {times:.2?} speedup {:.4}x",
        (times[0] + times[3]) / (times[1] + times[2])
    );
}

#[test]
#[ignore = "Apple Silicon, enable Nano Metal and OXMX4Z"]
fn w4c_zip() {
    assert!(compressed());
    let mut raw = fixture(768, 4096);
    let x = inputs(1, 768);
    let weights = vec![0.1; 10];
    for zero in [0, 3072] {
        raw[..zero * 408].fill(0);
        let records: Vec<_> = (0..10).map(|_| Record::encode(&raw).unwrap()).collect();
        let experts: Vec<_> = records.iter().map(Expert::Zip).collect();
        let layer = Layer {
            experts: &experts,
            weights: &weights,
            x: &x,
            h: 4096,
        };
        let run = |sparse| {
            dispatch(&[layer], None, sparse, None, None)
                .unwrap()
                .pop()
                .unwrap()
        };
        assert!(records
            .iter()
            .all(|r| r.finite_down && r.indexed().is_some()));
        assert_eq!(metrics("compressed", &run(false), &run(true)).1, 0);
        println!("forced zero rows {zero}");
        abba(|b, _| run(b));
    }
    raw[4096 * 408] = 255;
    // Force an overflow in the first (zero activation) W2 row. The
    // nonfinite result must be rejected even with sparse dispatch requested.
    raw[4096 * 408 + 4096 * 24] = 7;
    let extreme = Record::encode(&raw).unwrap();
    assert!(!extreme.finite_down && extreme.indexed().is_some());
    let layer = Layer {
        experts: &[Expert::Zip(&extreme)],
        weights: &[1.],
        x: &x,
        h: 4096,
    };
    for sparse in [false, true] {
        assert!(dispatch(&[layer], None, sparse, None, None).is_none());
    }
}
