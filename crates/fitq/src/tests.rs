// SPDX-License-Identifier: MIT
use super::{code::CodeId, reference};
#[test]
fn frozen_v1() {
    let hex = |s: &str| u32::from_str_radix(s, 16).unwrap();
    let mut count = 0;
    for case in include_str!("vectors.txt").split("code ").skip(1) {
        let mut lines = case.lines();
        let mut head = lines.next().unwrap().split_whitespace();
        let code: CodeId = head.next().unwrap().parse().unwrap();
        let n = head.nth(1).map_or(256, |s| s.parse().unwrap());
        let mut data = vec![];
        let mut expected = vec![];
        let mut unit = 0.;
        let mut scale = 0.;
        let mut sum = 0;
        let mut checksum = 0;
        let mut weights = vec![];
        for l in lines {
            let mut fields = l.split_whitespace();
            match fields.next() {
                None => (),
                Some("words") => data.extend(fields.flat_map(|s| hex(s).to_le_bytes())),
                Some("unit") => unit = f32::from_bits(hex(&fields.next().unwrap()[4..])),
                Some("srow") => {
                    scale = half::f16::from_bits(hex(fields.next().unwrap()) as u16).to_f32()
                }
                Some("sum") => sum = fields.next().unwrap().parse::<u32>().unwrap(),
                Some("check") => checksum = hex(fields.next().unwrap()),
                Some("w[0:8]") => weights.extend(fields.map(hex)),
                Some("q[0:32]" | "q[0:64]") => {
                    expected.extend(fields.map(|s| s.parse::<u8>().unwrap()))
                }
                _ => panic!("{l}"),
            }
        }
        let q = reference::decode(code, &data, n).unwrap();
        assert_eq!(&q[..n.min(64)], expected);
        assert_eq!(q.iter().map(|&x| u32::from(x)).sum::<u32>(), sum);
        assert_eq!(
            q.iter()
                .zip(1..)
                .map(|(&x, i)| u32::from(x) * i)
                .sum::<u32>(),
            checksum
        );
        if n == 256 {
            assert_eq!(weights.len(), 8);
            assert_eq!(unit, code.spec().unit);
            for (&x, w) in q.iter().zip(weights) {
                assert_eq!(reference::weight(code, x, unit, scale).to_bits(), w);
            }
        }
        count += 1;
    }
    assert_eq!(count, 19);
}
#[cfg(target_arch = "aarch64")]
mod arm {
    use super::*;
    use crate::{
        activation::Activation128,
        cpu::{self, Backend, Projection},
        descriptor::{MatrixPlan, TileOrder},
    };
    fn bytes(n: usize) -> Vec<u8> {
        let mut x = 0xdeadbeefu32;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                x as u8
            })
            .collect()
    }
    fn acts(n: usize) -> Vec<Activation128> {
        bytes(n * 128)
            .as_chunks::<128>()
            .0
            .iter()
            .map(|a| {
                let q = std::array::from_fn(|i| a[i] as i8);
                Activation128 {
                    sum: q.iter().map(|&x| i32::from(x)).sum(),
                    scale: 0.125,
                    q,
                }
            })
            .collect()
    }
    fn backends() -> Vec<Backend> {
        let mut v = vec![Backend::Sdot];
        if std::arch::is_aarch64_feature_detected!("i8mm") {
            v.push(Backend::I8mm);
        }
        v
    }
    #[test]
    fn guard_tiles() {
        // SAFETY: only middle page is made writable and no references outlive mapping.
        unsafe {
            let page = libc::sysconf(libc::_SC_PAGESIZE) as usize;
            let base = libc::mmap(
                std::ptr::null_mut(),
                page * 3,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            );
            assert_ne!(base, libc::MAP_FAILED);
            let mid = base.add(page);
            assert_eq!(
                libc::mprotect(mid, page, libc::PROT_WRITE | libc::PROT_READ),
                0
            );
            let mut a = acts(16);
            a[0].q.fill(i8::MIN);
            a[1].q.fill(i8::MAX);
            for &id in CodeId::ALL {
                let c = id.spec();
                let len = c.tile_bytes;
                for off in [0, page - len] {
                    let w = std::slice::from_raw_parts_mut(mid.add(off).cast(), len);
                    w.copy_from_slice(&bytes(len));
                    let q = reference::decode(id, w, 256).unwrap();
                    for backend in backends().into_iter().chain([Backend::Auto]) {
                        for t in 1..=16 {
                            let y = cpu::one(id, w, &a[..t], backend).unwrap();
                            for j in 0..t {
                                for r in 0..16 {
                                    let expected = (0..16)
                                        .map(|i| {
                                            (i32::from(q[r * 16 + i]) - c.offset)
                                                * i32::from(a[j].q[i])
                                        })
                                        .sum::<i32>();
                                    assert_eq!(y[j][r], expected, "{id:?} {backend:?} {t} {r}");
                                }
                            }
                        }
                    }
                }
            }
            assert_eq!(libc::munmap(base, page * 3), 0);
        }
    }
    fn plan(code: CodeId, n: usize, k: usize) -> MatrixPlan {
        MatrixPlan {
            code,
            n,
            k,
            unit: code.spec().unit,
            order: if code.name().starts_with('t') {
                TileOrder::OutputMajor
            } else {
                TileOrder::InputMajor
            },
        }
    }
    #[test]
    fn fq35_verify_shapes() {
        let code = CodeId::Fq3p5;
        let c = code.spec();
        // Production projections from V011-MESH-AND-FORGE-BURST-1 plus down projections.
        for (n, k) in [
            (512, 2048),
            (1024, 2048),
            (2048, 2048),
            (4096, 2048),
            (8192, 2048),
            (10240, 2560),
            (2048, 512),
            (2048, 8192),
            (2560, 10240),
            (10752, 3072),
            (3072, 10752),
        ] {
            let p = plan(code, n, k);
            let w = bytes(p.bytes().unwrap());
            let a = acts(k / 128 * 16);
            let scales = vec![1.; n];
            let m = Projection {
                plan: p,
                weights: &w,
                scales: &scales,
                out_signs: None,
            };
            let mut expected = vec![0f32; n * 16];
            for r in 0..n / 16 {
                for b in 0..k / 128 {
                    let mut dot = [[0i32; 16]; 16];
                    for phase in 0..8 {
                        let off = ((8 * b + phase) * (n / 16) + r) * c.tile_bytes;
                        let q = reference::decode(code, &w[off..][..c.tile_bytes], 256).unwrap();
                        for (j, row) in dot.iter_mut().enumerate() {
                            let x = &a[b * 16 + j].q[phase * 16..];
                            for (d, y) in row.iter_mut().zip(q.as_chunks::<16>().0.iter()) {
                                *d += y
                                    .iter()
                                    .zip(x)
                                    .map(|(&v, &u)| (i32::from(v) - 21) * i32::from(u))
                                    .sum::<i32>();
                            }
                        }
                    }
                    for (j, row) in dot.iter().enumerate() {
                        for (i, &d) in row.iter().enumerate() {
                            expected[j * n + 16 * r + i] += d as f32 * a[b * 16 + j].scale;
                        }
                    }
                }
            }
            for t in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16] {
                let batch: Vec<_> = a
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .flat_map(|x| x[..t].iter().copied())
                    .collect();
                let mut out = vec![0.; t * n];
                m.project(&batch, &mut out, Backend::Sdot).unwrap();
                for (&y, &x) in out.iter().zip(&expected) {
                    assert_eq!(y.to_bits(), (x * p.unit).to_bits(), "N={n} K={k} M={t}");
                }
                assert_eq!(crate::counters::scalar_fallbacks(), 0);
            }
        }
    }
    #[test]
    fn shapes() {
        for &code in CodeId::ALL {
            for (n, k) in [(48, 384), (2048, 512), (512, 2048), (2048, 2048)] {
                let p = plan(code, n, k);
                let c = code.spec();
                let w = bytes(p.bytes().unwrap());
                let mut a = acts(k / 128 * 16);
                // A logical 47 x 383 uses complete physical tiles. The last
                // input lane is zero and the last output lane is discarded.
                if n == 48 {
                    for x in &mut a[32..] {
                        x.sum -= i32::from(x.q[127]);
                        x.q[127] = 0;
                    }
                    assert!(plan(code, 47, 383).bytes().is_err());
                }
                let mut expected = vec![0i32; k / 128 * 16 * n];
                for r in 0..n / 16 {
                    for col in 0..k / 16 {
                        let off = if code == CodeId::Plain8 {
                            16 * r * k + 16 * col
                        } else if p.order == TileOrder::InputMajor {
                            (col * (n / 16) + r) * c.tile_bytes
                        } else {
                            (r * (k / 16) + col) * c.tile_bytes
                        };
                        let q = if code == CodeId::Plain8 {
                            (0..16)
                                .flat_map(|j| w[off + j * k..][..16].iter().copied())
                                .collect()
                        } else {
                            reference::decode(code, &w[off..][..c.tile_bytes], 256).unwrap()
                        };
                        for (row, x) in q.as_chunks::<16>().0.iter().enumerate() {
                            for j in 0..16 {
                                let idx = col / 8 * 16 + j;
                                let act = &a[idx].q[col % 8 * 16..];
                                expected[idx * n + r * 16 + row] += x
                                    .iter()
                                    .zip(act)
                                    .map(|(&v, &u)| (i32::from(v) - c.offset) * i32::from(u))
                                    .sum::<i32>();
                            }
                        }
                    }
                }
                for t in 1..=16 {
                    let batch: Vec<_> = a
                        .as_chunks::<16>()
                        .0
                        .iter()
                        .flat_map(|x| x[..t].iter().copied())
                        .collect();
                    for backend in backends() {
                        if n == 48 {
                            let m = Projection {
                                plan: p,
                                weights: &w,
                                scales: &[1.; 48],
                                out_signs: None,
                            };
                            let mut y = vec![0.; n * t];
                            m.project(&batch, &mut y, backend).unwrap();
                            for token in 0..t {
                                for lane in 0..47 {
                                    let mut value = 0.;
                                    for b in 0..3 {
                                        let x = &batch[b * t + token];
                                        let dot = expected[(b * 16 + token) * n + lane];
                                        value += (dot as f32
                                            + (c.offset as f32 - c.centre) * x.sum as f32)
                                            * x.scale;
                                    }
                                    assert_eq!(
                                        y[token * n + lane],
                                        value * p.unit,
                                        "{code:?} {backend:?} T={t}"
                                    );
                                }
                            }
                        }
                        cpu::blocks(p, &w, &batch, backend, |b, j, r, part| {
                            assert_eq!(
                                part,
                                &expected[(b * 16 + j) * n + r..][..16],
                                "{code:?} {n} {k} {t} {backend:?}"
                            );
                        })
                        .unwrap();
                    }
                }
            }
        }
        assert_eq!(crate::counters::scalar_fallbacks(), 0);
    }
    #[test]
    fn compact_shards_match_full_projection() {
        for &code in CodeId::ALL {
            let plan = plan(code, 384, 256);
            let w = bytes(plan.bytes().unwrap());
            let scales: Vec<_> = (1..=384).map(|i| i as f32 / 512.).collect();
            let signs = bytes(48);
            let m = Projection {
                plan,
                weights: &w,
                scales: &scales,
                out_signs: Some(&signs),
            };
            for t in [1, 3, 4, 5, 8, 16] {
                let a = acts(2 * t);
                let mut full = vec![0.; 384 * t];
                let mut part = vec![0.; 128 * t];
                m.project(&a, &mut full, Backend::Auto).unwrap();
                m.project_range(128, 128, &a, &mut part, Backend::Auto)
                    .unwrap();
                for (x, y) in full
                    .as_chunks::<384>()
                    .0
                    .iter()
                    .zip(part.as_chunks::<128>().0)
                {
                    assert_eq!(&x[128..256], y);
                }
                for start in [16, 384, usize::MAX] {
                    assert!(m
                        .project_range(start, 128, &a, &mut part, Backend::Auto)
                        .is_err());
                }
            }
        }
    }
    #[test]
    fn block_scaling_and_rejection() {
        // Independently accumulate the centred numerator q*256 - c256.
        // Distinct token/block scales catch transposed and delayed corrections.
        for &code in CodeId::ALL {
            let p = plan(code, 16, 256);
            let w = bytes(p.bytes().unwrap());
            let c = code.spec();
            let decoded: Vec<_> = if code == CodeId::Plain8 {
                w.clone()
            } else {
                let mut q = vec![0; 4096];
                for (i, tile) in w.chunks_exact(c.tile_bytes).enumerate() {
                    let values = reference::decode(code, tile, 256).unwrap();
                    for (row, chunk) in values.as_chunks::<16>().0.iter().enumerate() {
                        q[row * 256 + i * 16..][..16].copy_from_slice(chunk);
                    }
                }
                q
            };
            let mut a = acts(34);
            for (j, x) in a.iter_mut().enumerate() {
                x.scale = (j + 1) as f32 / 256.;
            }
            let m = Projection {
                plan: p,
                weights: &w,
                scales: &[1.; 16],
                out_signs: None,
            };
            for t in 1..=16 {
                let mut out = vec![0.; 16 * t];
                m.project(&a[..2 * t], &mut out, Backend::Auto).unwrap();
                for backend in backends() {
                    let mut actual = vec![0.; 16 * t];
                    m.project(&a[..2 * t], &mut actual, backend).unwrap();
                    assert_eq!(actual, out, "{code:?} T={t} {backend:?}");
                }
                for (j, &got) in out.iter().enumerate() {
                    let mut y = 0.;
                    for b in 0..2 {
                        let x = &a[b * t + j / 16];
                        let start = (j % 16) * 256 + b * 128;
                        let numerator: i32 = decoded[start..start + 128]
                            .iter()
                            .zip(x.q)
                            .map(|(&q, v)| {
                                (i32::from(q) * 256 - (c.centre * 256.) as i32) * i32::from(v)
                            })
                            .sum();
                        y += numerator as f32 * (x.scale / 256.);
                    }
                    assert_eq!(got, y * p.unit, "{code:?} T={t} lane={j}");
                }
            }
            assert!(m.project(&a, &mut [0.; 272], Backend::Auto).is_err());
            assert!(m.project(&[], &mut [], Backend::Auto).is_err());
            let short = Projection {
                weights: &w[1..],
                ..m
            };
            assert!(short
                .project(&a[..2], &mut [0.; 16], Backend::Auto)
                .is_err());
        }
    }
    #[test]
    fn register_fwht_matches_ordered_fp32() {
        unsafe extern "C" {
            fn fitq_inverse(x: *mut f32, signs: *const u8);
        }
        let mut seed = 2562u32;
        let mut random = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };
        for i in 0..512 {
            let signs: [u8; 16] = std::array::from_fn(|_| random() as u8);
            let input: [f32; 128] = std::array::from_fn(|_| match i {
                0 => 0.,
                1 => -0.,
                _ => (random() as i32) as f32 * 2f32.powi(-30),
            });
            let flip = |x: &mut [f32; 128]| {
                for (j, v) in x.iter_mut().enumerate() {
                    if signs[j / 8] & (1 << (j % 8)) != 0 {
                        *v = -*v;
                    }
                }
            };
            let transform = |x: &mut [f32; 128]| {
                for stage in 0..7 {
                    let n = 1 << stage;
                    for group in x.chunks_exact_mut(2 * n) {
                        for j in 0..n {
                            let (a, b) = (group[j], group[j + n]);
                            group[j] = a + b;
                            group[j + n] = a - b;
                        }
                    }
                }
                for v in x {
                    *v *= 0.088388346;
                }
            };
            let mut expected = input;
            transform(&mut expected);
            flip(&mut expected);
            let mut actual = input;
            // SAFETY: complete mutable output and distinct sign block.
            unsafe { fitq_inverse(actual.as_mut_ptr(), signs.as_ptr()) };
            assert_eq!(expected.map(f32::to_bits), actual.map(f32::to_bits));
            for s in [None, Some(&signs)] {
                let mut x = input;
                if s.is_some() {
                    flip(&mut x);
                    transform(&mut x);
                }
                let peak = x.iter().fold(1e-8f32, |p, v| p.max(v.abs()));
                let q = x.map(|v| (v * (127. / peak)).round_ties_even() as i8);
                let actual = Activation128::prepare(&input, s).unwrap();
                assert_eq!(actual.scale.to_bits(), (peak / 127.).to_bits());
                assert_eq!(actual.q, q);
                assert_eq!(actual.sum, q.iter().map(|&v| i32::from(v)).sum::<i32>());
            }
        }
    }
    #[test]
    fn transform_and_epilogue() {
        let x = std::array::from_fn(|i| i as f32 - 64.);
        let s: [u8; 16] = bytes(16).try_into().unwrap();
        let a = Activation128::prepare(&x, Some(&s)).unwrap();
        let mut z = std::array::from_fn::<_, 128, _>(|i| {
            f64::from(x[i])
                * if s[i / 8] >> (i % 8) & 1 != 0 {
                    -1.
                } else {
                    1.
                }
        });
        crate::rotation::hadamard(&mut z, 128).unwrap();
        let z = z.map(|v| (v * 128f64.sqrt()) as f32 * 0.088388346f32);
        let peak = z.iter().map(|v| v.abs()).fold(0., f32::max);
        assert_eq!(a.scale, peak / 127.);
        assert_eq!(a.q, z.map(|v| (v * (127. / peak)).round_ties_even() as i8));
        assert_eq!(a.sum, a.q.iter().map(|&v| i32::from(v)).sum::<i32>());
        for &id in CodeId::ALL {
            let mut p = plan(id, 128, 128);
            if id != CodeId::Plain8 {
                p.unit = 0.125;
            }
            let w = bytes(p.bytes().unwrap());
            let mut out = [0.; 128];
            let scales = std::array::from_fn::<_, 128, _>(|i| 1. + i as f32 / 128.);
            Projection {
                plan: p,
                weights: &w,
                scales: &scales,
                out_signs: Some(&s),
            }
            .project(&[a], &mut out, Backend::Auto)
            .unwrap();
            let mut want = [0.; 128];
            cpu::blocks(p, &w, &[a], Backend::Sdot, |_, _, r, v| {
                for i in 0..16 {
                    let y = v[i] as f64
                        + (id.spec().offset as f64 - id.spec().centre as f64) * a.sum as f64;
                    want[r + i] = y * a.scale as f64 * p.unit as f64 * scales[r + i] as f64;
                }
            })
            .unwrap();
            crate::rotation::inverse(&mut want, 128, &s).unwrap();
            for (v, y) in out.iter().zip(want) {
                assert!((*v as f64 - y).abs() < 0.05, "{id:?} {v} {y}");
            }
        }
    }
    #[cfg(target_os = "linux")]
    fn cycle_reader() -> impl FnMut() -> u64 {
        use std::{io::Read, os::fd::FromRawFd};
        // perf_event_attr: PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES,
        // exclude_kernel + exclude_hv. Thread-local count, not the timer frequency.
        let mut attr = [0u64; 16];
        attr[0] = 128 << 32;
        attr[5] = 0x60;
        // SAFETY: kernel reads the declared 128-byte attribute and returns a new fd.
        let fd = unsafe { libc::syscall(libc::SYS_perf_event_open, attr.as_ptr(), 0, -1, -1, 0) };
        assert!(fd >= 0, "{}", std::io::Error::last_os_error());
        // SAFETY: unique ownership of the successful perf_event_open result.
        let mut file = unsafe { std::fs::File::from_raw_fd(fd as i32) };
        move || {
            let mut data = [0; 8];
            file.read_exact(&mut data).unwrap();
            u64::from_ne_bytes(data)
        }
    }
    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires Linux userspace cycle PMU access"]
    fn microbench() {
        use std::{hint::black_box, time::Instant};
        let mut cycles = cycle_reader();
        for &id in CodeId::ALL {
            let p = plan(id, 2048, 512);
            let w = bytes(p.bytes().unwrap());
            for t in [1, 4, 8, 16] {
                let a = acts(t * 4);
                for b in backends() {
                    let run = || {
                        cpu::blocks(p, &w, &a, b, |_, _, _, part| {
                            black_box(part);
                        })
                        .unwrap()
                    };
                    for _ in 0..8 {
                        run();
                    }
                    let mut trials = Vec::new();
                    for _ in 0..7 {
                        let start = Instant::now();
                        let before = cycles();
                        for _ in 0..32 {
                            run();
                        }
                        let elapsed = cycles() - before;
                        trials.push((start.elapsed(), elapsed));
                    }
                    trials.sort();
                    let (time, cy) = trials[3];
                    assert!(cy > 0);
                    println!(
                        "{id:?} T={t:2} {b:?}: {:.2} cycles/tile {:.3} GB/s",
                        cy as f64 / (4096. * 32.),
                        w.len() as f64 * 32. / time.as_secs_f64() / 1e9
                    );
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires eight available cores and Linux userspace cycle PMU access"]
    fn expert_scaling() {
        use std::{hint::black_box, sync::Barrier, thread, time::Instant};
        // Keep the single-thread counter on one PMU even on heterogeneous CPUs.
        let size = size_of::<libc::cpu_set_t>();
        // SAFETY: the Linux CPU mask is a bitset; syscall buffer size matches
        // its type, and all CPU indices are bounded by CPU_SETSIZE.
        let cpus: Vec<_> = unsafe {
            let mut mask: libc::cpu_set_t = std::mem::zeroed();
            assert_eq!(libc::sched_getaffinity(0, size, &mut mask), 0);
            (0..libc::CPU_SETSIZE as usize)
                .rev()
                .filter(|&i| libc::CPU_ISSET(i, &mask))
                .take(8)
                .collect()
        };
        assert_eq!(cpus.len(), 8);
        // SAFETY: only called with indices from the bounded mask above.
        let pin = |cpu| unsafe {
            let mut mask: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_SET(cpu, &mut mask);
            libc::sched_setaffinity(0, size, &mask)
        };
        const PASSES: usize = 32;
        for id in [CodeId::Fq2p5, CodeId::Fq3p5, CodeId::Fq6] {
            let k = if id == CodeId::Fq6 { 2048 } else { 512 };
            let p = plan(id, 2048, k);
            let len = p.bytes().unwrap();
            // Independent experts, not eight readers of one shared cache line.
            let weights: Vec<_> = (0..8).map(|_| bytes(len)).collect();
            for t in [1, 4, 8, 16] {
                let a = acts(t * k / 128);
                let run = |w: &[u8]| {
                    cpu::blocks(p, w, &a, Backend::Auto, |_, _, _, part| {
                        black_box(part);
                    })
                    .unwrap();
                };
                let (cy, single) = thread::scope(|scope| {
                    scope
                        .spawn(|| {
                            assert_eq!(pin(cpus[0]), 0);
                            let mut cycles = cycle_reader();
                            run(&weights[0]);
                            let start = Instant::now();
                            let before = cycles();
                            for _ in 0..PASSES {
                                run(&weights[0]);
                            }
                            let cy = cycles() - before;
                            let single = start.elapsed();
                            (cy, single)
                        })
                        .join()
                        .unwrap()
                });
                assert!(cy > 0);
                let ready = Barrier::new(9);
                let go = Barrier::new(9);
                let done = Barrier::new(9);
                let multi = thread::scope(|scope| {
                    let worker = |(w, cpu): (&[u8], usize)| {
                        let status = pin(cpu);
                        run(w);
                        ready.wait();
                        for _ in 0..7 {
                            go.wait();
                            for _ in 0..PASSES {
                                run(w);
                            }
                            done.wait();
                        }
                        assert_eq!(status, 0);
                    };
                    for pair in weights.iter().map(Vec::as_slice).zip(cpus.iter().copied()) {
                        scope.spawn(move || worker(pair));
                    }
                    ready.wait();
                    let mut times = std::array::from_fn::<_, 7, _>(|_| {
                        let start = Instant::now();
                        go.wait();
                        done.wait();
                        start.elapsed()
                    });
                    times.sort();
                    times[3]
                });
                let gb = (len * PASSES) as f64 / 1e9;
                println!("{id:?} 2048x{k} T={t:2} Auto: {:.2} cycles/tile, 1 thread {:.3} GB/s, 8 threads {:.3} GB/s",
                    cy as f64 / (PASSES * p.n * k / 256) as f64, gb / single.as_secs_f64(), 8. * gb / multi.as_secs_f64());
            }
        }
    }
}
#[test]
fn v2_vectors() {
    // Independent whole-ring big-integer oracle, including the wrap at step zero.
    let mut count = 0;
    for l in include_str!("v2.sha256").lines() {
        let (name, digest) = l.split_once(' ').unwrap();
        let code: CodeId = name.parse().unwrap();
        let w: Vec<_> = (0..code.spec().tile_bytes)
            .map(|i| (i * i * 7 + i * 31 + 211) as u8)
            .collect();
        let q = reference::decode(code, &w, 256).unwrap();
        assert_eq!(crate::validate::sha(&q), digest, "{name}");
        count += 1;
    }
    assert_eq!(count, 11);
    for code in [CodeId::T2p5, CodeId::T3p5] {
        let mut ring = vec![0; code.spec().tile_bytes.div_ceil(32) * 4];
        let last = (code.spec().b * 8).div_ceil(32) - 1;
        ring[last * 4] = 1;
        assert!(reference::decode(code, &ring, 32).is_err());
    }
}
#[cfg(target_arch = "aarch64")]
#[test]
fn shared_cache_and_rejection() {
    use crate::activation::{ActivationCache, ActivationKey};
    let mut cache = ActivationCache::default();
    let mut key = ActivationKey {
        activation_id: 10,
        dim: 128,
        rot: 128,
        block_size: 128,
        sign_group_id: 17,
    };
    for _ in 0..9 {
        assert_eq!(
            cache.prepare(key, &[1.; 128], &[0; 16]).unwrap()[0].sum,
            127
        );
    }
    assert_eq!(cache.transforms, 1);
    key.sign_group_id += 1;
    assert_eq!(
        cache.prepare(key, &[1.; 128], &[255; 16]).unwrap()[0].sum,
        -127
    );
    key.activation_id += 1;
    assert_eq!(
        cache.prepare(key, &[0.; 128], &[255; 16]).unwrap()[0].sum,
        0
    );
    assert_eq!(cache.transforms, 3);
    key.rot = 1;
    assert_eq!(
        cache.prepare(key, &[1.; 128], &[]).unwrap()[0].sum,
        127 * 128
    );
    key.rot = 64;
    assert!(cache.prepare(key, &[1.; 128], &[0; 16]).is_err());
}

#[cfg(target_arch = "aarch64")]
#[test]
fn disjoint_activation_blocks() {
    use crate::activation::Activation128;
    let x: Vec<_> = (0..384 * 3).map(|i| (i % 87) as f32 - 42.).collect();
    let signs = [67; 48];
    let mut out = [Activation128::prepare(&[0.; 128], None).unwrap(); 9];
    let (left, right) = out.split_at_mut(3);
    Activation128::prepare_blocks(&x, 384, Some(&signs), 1, right).unwrap();
    Activation128::prepare_blocks(&x, 384, Some(&signs), 0, left).unwrap();
    for (i, b) in out.iter().enumerate() {
        let start = (i % 3) * 384 + (i / 3) * 128;
        let a =
            Activation128::prepare(x[start..][..128].try_into().unwrap(), Some(&[67; 16])).unwrap();
        assert_eq!((a.q, a.scale, a.sum), (b.q, b.scale, b.sum));
    }
    assert!(Activation128::prepare_blocks(&x, 384, None, usize::MAX, &mut out).is_err());
    assert!(Activation128::prepare_rows(&x, 384, None, &mut out[..6]).is_err());
}
#[cfg(target_arch = "aarch64")]
#[test]
fn incomplete_activation_leaves_output_untouched() {
    use crate::{
        activation::Activation128,
        cpu::{Backend, Projection},
        descriptor::{MatrixPlan, TileOrder},
    };
    let plan = MatrixPlan {
        code: CodeId::Fq6,
        k: 256,
        n: 16,
        order: TileOrder::InputMajor,
        unit: 1.,
    };
    let weights = vec![0; plan.bytes().unwrap()];
    let mut p = Projection {
        plan,
        weights: &weights,
        scales: &[1.; 16],
        out_signs: None,
    };
    let a = [Activation128::prepare(&[1.; 128], None).unwrap(); 3];
    let mut out = [42.; 16];
    assert!(p.project(&a, &mut out, Backend::Sdot).is_err());
    assert_eq!(out, [42.; 16]);
    p.weights = &weights[1..];
    assert!(p.project(&a[..2], &mut out, Backend::Auto).is_err());
    assert_eq!(out, [42.; 16]);
}
