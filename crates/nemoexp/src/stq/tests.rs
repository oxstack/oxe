use super::*;
use crate::test_alloc::local_count;
use std::time::Instant;

const RATES: [Rate; 3] = [Rate::Two, Rate::TwoAndHalf, Rate::Three];
fn random(seed: &mut u32) -> u8 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 17;
    *seed ^= *seed << 5;
    *seed as u8
}
#[test]
fn optimal_survivor() {
    let x: [f32; 32] = std::array::from_fn(|i| (i * 37 % 150) as f32 - 75.);
    let mut w = [0; 32];
    search(Rate::Two, &x, 1., &mut w, 0);
    let lut = Rate::Two.levels();
    let score = |path: usize| {
        let mut state = 0;
        let mut cost = 0.;
        for t in 0..8 {
            let q = (path >> (2 * t)) & 3;
            cost += (x[t * 4] - lut[2 * q + state] as f32).powi(2);
            state = q & 1;
        }
        cost
    };
    let path = w[0] as usize + 256 * w[16] as usize;
    assert_eq!(
        score(path),
        (0..65536).map(score).fold(f32::INFINITY, f32::min)
    );
}

fn synthetic(seed: &mut u32, cols: usize, hidden: usize, gain: f32) -> Vec<u8> {
    biased(seed, cols, hidden, gain, &[])
}

fn biased(seed: &mut u32, cols: usize, hidden: usize, gain: f32, input: &[f32]) -> Vec<u8> {
    let mut raw = vec![0; WEIGHTS / 32 * 17];
    let half = raw.len() / 2;
    for (matrix, n) in raw.chunks_exact_mut(half).zip([cols, hidden]) {
        let mut x = vec![0.; n];
        for row in matrix.chunks_exact_mut(n / 32 * 17) {
            for v in &mut x {
                *v = (random(seed) as f32 + random(seed) as f32 + random(seed) as f32 - 382.5)
                    * gain
                    / (128. * (n as f32).sqrt());
            }
            if n == cols {
                // Shift the up logits by about -0.85 standard deviations.
                for (v, &a) in x.iter_mut().zip(input) {
                    *v -= 0.85 * a / cols as f32;
                }
            }
            mxfp4::pack_row(&x, row).unwrap();
        }
    }
    raw
}

fn error(rate: Rate, raw: &[u8], packed: &[u8], cols: usize, hidden: usize) -> f64 {
    let mut err = 0.;
    for ((src, bytes), n) in raw
        .chunks_exact(raw.len() / 2)
        .zip(packed.chunks_exact(packed.len() / 2))
        .zip([cols, hidden])
    {
        let mut x = vec![0.; n];
        for (i, row) in src.chunks_exact(n / 32 * 17).enumerate() {
            expand(row, &mut x);
            rotation::rotate(&mut x);
            let r = i % 4;
            for (j, chunk) in x.as_chunks::<128>().0.iter().enumerate() {
                let t = &bytes[(i / 4 * (n / 128) + j) * rate.tile()..][..rate.tile()];
                let scale = f16::from_le_bytes([t[r * 2], t[r * 2 + 1]]).to_f32();
                for (b, w) in t[8..].chunks_exact(rate.bytes()).enumerate() {
                    decode(rate, w, |a, k, q| {
                        if a == r {
                            err += ((chunk[b * 32 + k] - scale * q as f32) as f64).powi(2)
                        }
                    });
                }
            }
        }
    }
    err
}

fn metrics(y: &[f32], z: &[f32]) -> [f64; 3] {
    let dot = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| x as f64 * y as f64)
            .sum::<f64>()
    };
    let top = |v: &[f32]| (0..v.len()).max_by(|&i, &j| v[i].total_cmp(&v[j])).unwrap();
    let softmax = |v: &[f32]| {
        let mut p: Vec<_> = v.iter().map(|&x| (x as f64).exp()).collect();
        let s = p.iter().sum::<f64>();
        for x in &mut p {
            *x /= s;
        }
        p
    };
    let kl = softmax(y)
        .iter()
        .zip(softmax(z))
        .map(|(a, b)| a * (a / b).ln())
        .sum();
    [
        dot(y, z) / (dot(y, y) * dot(z, z)).sqrt(),
        f64::from(top(y) == top(z)),
        kl,
    ]
}

#[test]
#[ignore = "full-shape synthetic benchmark"]
fn full_shape() {
    for (cols, hidden) in [(768, 4096), (3072, 1024)] {
        let mut seed = 17;
        let mut scores: Vec<_> = (0..4).map(|k| (k, k as f64)).collect();
        let mixed = allocation(Target::MixedQuarter, &mut scores);
        let mut totals = [[0f64; 9]; 4];
        let mut scratch = Scratch::new();
        for (key, &selected) in mixed[..4].iter().enumerate() {
            let raw = synthetic(&mut seed, cols, hidden, 0.8 + key as f32 * 0.1);
            let inputs: Vec<f32> = (0..8 * cols)
                .map(|_| (random(&mut seed) as f32 - 127.5) / 74.)
                .collect();
            let mut baseline = vec![0.; 8 * cols];
            let mut h = vec![0.; hidden];
            let mut first = vec![0.; cols];
            for (x, y) in inputs
                .chunks_exact(cols)
                .zip(baseline.chunks_exact_mut(cols))
            {
                mxfp4::gemv_ref(&raw[..raw.len() / 2], x, &mut h).unwrap();
                for v in &mut h {
                    *v = mxfp4::squared_relu(*v);
                }
                mxfp4::gemv_ref(&raw[raw.len() / 2..], &h, y).unwrap();
            }
            for (i, rate) in [Rate::Two, selected, Rate::TwoAndHalf, Rate::Three]
                .into_iter()
                .enumerate()
            {
                let packed = encode(&raw, rate, cols, hidden).unwrap();
                assert_eq!(packed.len(), length(rate));
                let t = &mut totals[i];
                t[0] += packed.len() as f64;
                t[1] += energy(&raw);
                t[2] += error(rate, &raw, &packed, cols, hidden);
                for (j, m) in [1, 4, 8].into_iter().enumerate() {
                    scratch.rows[..m * cols].copy_from_slice(&inputs[..m * cols]);
                    let start = Instant::now();
                    let before = local_count();
                    scratch.expert(rate, &packed, cols, hidden, m);
                    assert_eq!(before, local_count());
                    t[6 + j] += start.elapsed().as_secs_f64();
                    if m == 1 {
                        first.copy_from_slice(&scratch.rows[..cols]);
                    } else {
                        assert_eq!(&first, &scratch.rows[..cols]);
                    }
                }
                for (y, z) in baseline
                    .chunks_exact(cols)
                    .zip(scratch.rows.chunks_exact(cols))
                {
                    for (a, v) in t[3..6].iter_mut().zip(metrics(y, z)) {
                        *a += v;
                    }
                }
            }
        }
        for (name, t) in ["2", "2.25", "2.5", "3"].into_iter().zip(totals) {
            println!("cols={cols} rate={name} bytes={} SNR={:.3} RMSE={:.6} cos={:.4} top={}/32 KL={:.5} M1/4/8 rows/s={:.2}/{:.2}/{:.2}",t[0]/4.,10.*(t[1]/t[2]).log10(),(t[2]/(4*WEIGHTS) as f64).sqrt(),t[3]/32.,t[4],t[5]/32.,4./t[6],16./t[7],32./t[8]);
        }
    }
}

#[test]
fn checked_store_and_resident_routes() {
    check_routes(Format::Stq1);
    check_routes(Format::Stq2);
}
fn check_routes(format: Format) {
    let mut plan = crate::engine::mini::stq_plan();
    let keys: Vec<_> = keys(&plan).collect();
    assert_eq!(keys.len(), 12);
    let original = plan.fingerprint;
    let (h, payload) = fixture(&plan, format);
    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(&h).unwrap();
    assert!(Store::open(file.path(), &mut plan).is_err());
    file.write_all(&payload).unwrap();
    for index in [0, 7, 8, 40, h.len() - 1] {
        file.as_file()
            .write_all_at(&[h[index] ^ 1], index as u64)
            .unwrap();
        assert!(Store::open(file.path(), &mut plan).is_err());
        file.as_file()
            .write_all_at(&[h[index]], index as u64)
            .unwrap();
    }
    let mut store = Store::open(file.path(), &mut plan).unwrap();
    assert_ne!(original, plan.fingerprint);
    let mut arena = vec![0; length(Rate::Three) * 2];
    for i in (0..12).cycle().take(36) {
        let (r, pos) = store.fetch(keys[i], &mut arena).unwrap();
        assert_eq!(arena[pos + 8], i as u8);
        assert_eq!(r, RATES[i % 3]);
        assert!(store.used <= arena.len());
    }
    store.clear();
    file.as_file()
        .write_all_at(&[1], h.len() as u64 + 8)
        .unwrap();
    assert!(store.fetch(keys[0], &mut arena).is_err());
    file.as_file()
        .write_all_at(&[0], h.len() as u64 + 8)
        .unwrap();
    store.resize(0); // Switching to a fresh mapping in this test.
    let mut arena = vec![0; payload.len()];
    let latent = vec![vec![0.1; NANO.latent]];
    let mut sum = vec![vec![0.; NANO.latent]];
    let ids = [7, 0, 2, 4, 3, 9, 8, 1, 6, 5];
    let block = keys[0] / NANO.experts;
    if format == Format::Stq1 {
        store
            .grouped(&mut arena, block, &ids, &latent, &mut Default::default())
            .unwrap();
    } else {
        let mut batch = vec![vec![0.; NANO.latent]; 3];
        let mut stats = crate::stats::Stats::default();
        store
            .run(
                &mut arena,
                block,
                &ids.repeat(3),
                &[0.1; 30],
                &vec![latent[0].clone(); 3],
                &mut batch,
                &mut stats,
                None,
            )
            .unwrap();
        assert_eq!((stats.routes, stats.misses), (30, 10));
        assert_eq!(batch[0], batch[1]);
        assert_eq!(batch[0], batch[2]);
        sum[0].copy_from_slice(&batch[0]);
    }
    let grouped_sum = sum[0].clone();
    let expected = store.scratch.outputs[..10 * NANO.latent].to_vec();
    store.clear();
    let mut stats = crate::stats::Stats::default();
    // Match Engine::decode. Injecting work from outside the Rayon
    // pool can grow its injector independently of the routed hot loop.
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            for pass in 0..3 {
                if pass == 2 {
                    // Force wrap and eviction between ranks.
                    arena.truncate(2 * length(Rate::Three));
                    store.resize(arena.len());
                }
                sum[0].fill(0.);
                let before = local_count();
                store
                    .run(
                        &mut arena,
                        keys[0] / NANO.experts,
                        &ids,
                        &[0.1; 10],
                        &latent,
                        &mut sum,
                        &mut stats,
                        None,
                    )
                    .unwrap();
                assert_eq!(before, local_count());
                assert_eq!(&store.scratch.outputs[..expected.len()], expected);
                assert_eq!(
                    (stats.hits, stats.decode_misses),
                    [(0, 10), (10, 10), (10, 20)][pass]
                );
                assert!(sum[0].iter().all(|v| v.is_finite()));
                if format == Format::Stq2 {
                    assert_eq!(sum[0], grouped_sum);
                }
            }
        });
}

#[test]
fn streamed_round_trip() {
    let mut plan = crate::engine::mini::stq_plan();
    for (_, w) in &mut plan.blocks {
        w.experts.truncate(1);
    }
    let key = keys(&plan).next().unwrap();
    let directory = tempfile::tempdir().unwrap();
    let output = directory.path().join("expert.stq");
    let source = |k| {
        assert_eq!(k, key);
        Ok(synthetic(&mut 42, NANO.latent, NANO.hidden, 1.))
    };
    write_pack(
        &plan,
        &output,
        Target::Uniform(Rate::Two),
        Format::Stq1,
        source,
    )
    .unwrap();
    let mut store = Store::open(&output, &mut plan).unwrap();
    let mut arena = vec![0; length(Rate::Two)];
    assert_eq!(store.fetch(key, &mut arena).unwrap(), (Rate::Two, 0));
    let mut s = Scratch::new();
    s.rows[..NANO.latent].fill(1.);
    s.expert(Rate::Two, &arena, NANO.latent, NANO.hidden, 1);
    assert!(s.rows[..NANO.latent].iter().all(|x| x.is_finite()));
    assert!(s.rows[..NANO.latent].iter().any(|x| x.abs() > 0.01));
}

#[test]
#[ignore = "native single-core projection timings"]
fn bench_projection() {
    use std::hint::black_box;
    let mut seed = 42;
    let mut scratch = Scratch::new();
    for (cols, rows) in [(1024, 3072), (3072, 1024)] {
        let raw = synthetic(&mut seed, cols, rows, 1.);
        let w = &raw[..raw.len() / 2];
        let input: Vec<_> = (0..8 * cols)
            .map(|_| (random(&mut seed) as f32 - 127.5) / 74.)
            .collect();
        for rate in RATES {
            let packed = pack_matrix(rate, w, cols).unwrap();
            for m in [1, 4, 8] {
                let x = &input[..cols * m];
                let mut mx = vec![0.; rows * m];
                let mut dst: Vec<_> = mx.chunks_exact_mut(rows).collect();
                let mut times = [[0u128; 31]; 2];
                for i in 0..35 {
                    for k in [i % 2, 1 - i % 2] {
                        scratch.rows[..x.len()].copy_from_slice(x);
                        let start = Instant::now();
                        if k == 0 {
                            scratch.project(rate, black_box(&packed), cols, m);
                            for v in &mut scratch.rows[..rows * m] {
                                *v = mxfp4::squared_relu(*v);
                            }
                            black_box(&scratch.rows);
                        } else {
                            let inputs: Vec<_> = x
                                .chunks_exact(cols)
                                .map(|v| mxfp4::Input::new(v, true))
                                .collect();
                            let refs: Vec<_> = inputs.iter().collect();
                            mxfp4::up_rows(
                                black_box(w),
                                cols / 32 * 17,
                                &refs,
                                black_box(&mut dst),
                            );
                        }
                        if i >= 4 {
                            times[k][i - 4] = start.elapsed().as_nanos();
                        }
                    }
                }
                let [stq, mx] = times.map(|mut t| {
                    t.sort_unstable();
                    t[15]
                });
                // Check raw FP32 results before the activation can hide differences.
                scratch.rows[..x.len()].copy_from_slice(x);
                scratch.project(rate, &packed, cols, m);
                assert!(scratch.rows[..rows * m].iter().all(|x| x.is_finite()));
                let hash = blake3::hash(bytemuck::cast_slice(&scratch.rows[..rows * m]));
                println!("PROJ {cols} {rows} {rate:?} {m} {stq} {mx} {hash}");
            }
        }
    }
}

#[cfg(target_os = "linux")]
impl Store {
    // Every key aliases the same file record, two records per Nano slot.
    pub(crate) fn test_ring() -> Self {
        Self::test_ring_with_count(200)
    }
    pub(crate) fn test_ring_with_count(count: usize) -> Self {
        let rate = Rate::Two;
        let bytes = vec![1; length(rate)];
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(&bytes).unwrap();
        let hash = *blake3::hash(&bytes).as_bytes();
        Self {
            file,
            direct: None,
            entries: (0..count)
                .map(|_| {
                    Some(Entry {
                        offset: 0,
                        rate,
                        hash,
                        resident: None,
                    })
                })
                .collect(),
            scratch: Scratch::new(),
            sparse: false,
            workers: Vec::new(),
            order: Vec::new(),
            ring: std::collections::VecDeque::with_capacity(count),
            refs: vec![0; count],
            cursor: 0,
            used: 0,
            written: 0,
            mean: bytes.len(),
            count,
        }
    }

    pub(crate) fn fill_test_ring(&mut self, arena: &mut [u8]) {
        for k in 0..self.count {
            let (_, pos) = self.fetch(k, arena).unwrap();
            assert_eq!(pos, k * self.mean % arena.len());
        }
    }
}

#[test]
fn trellis_windows_preserve_each_step() {
    // One-hot inputs expose every reconstruction level independently, including
    // the state transfer from bit 6 of the first byte into step four.
    for rate in RATES {
        let mut record = [0u8; 49];
        let w = &mut record[1..=rate.bytes()];
        for first in 0..=u8::MAX {
            w[..16].fill(first);
            w[16..32].fill(first.rotate_left(3));
            for high in [0, 0x5a, 0xa5, 0xff] {
                w[32..].fill(high);
                for lane in 0..4 {
                    let mut x = [[0; 32]; 8];
                    for (step, row) in x.iter_mut().enumerate() {
                        row[4 * step + lane] = 1;
                    }
                    let mut expected = [[0; 4]; 8];
                    decode(rate, w, |r, c, value| {
                        if c % 4 == lane {
                            expected[c / 4][r] = i32::from(value);
                        }
                    });
                    let mut actual = [[0; 4]; 8];
                    dot(rate, w, &x, &mut actual);
                    assert_eq!(actual, expected, "{rate:?} {first} {high} {lane}");
                }
            }
        }
    }
}

#[test]
fn projection_preserves_block_rounding_and_lane_order() {
    fn check<const M: usize>(rate: Rate, cols: usize) {
        let mut seed = 42;
        let mut weights = vec![0; 3 * (cols / 128) * rate.tile()];
        for tile in weights.chunks_exact_mut(rate.tile()) {
            for b in &mut *tile {
                *b = random(&mut seed);
            }
            for scale in tile[..8].as_chunks_mut::<2>().0 {
                scale[1] &= 0xbb; // finite, including negative and subnormal
            }
        }
        let q: Vec<[i8; 32]> = (0..cols / 32 * M)
            .map(|_| std::array::from_fn(|_| random(&mut seed) as i8))
            .collect();
        let factors: Vec<_> = (0..q.len())
            .map(|_| random(&mut seed) as f32 / 3579.)
            .collect();
        let mut actual = [0.; 12 * 8];
        let mut expected = actual;
        Scratch::multiply::<M>(rate, &weights, cols, &q, &factors, &mut actual[..12 * M]);
        for (i, tile) in weights.chunks_exact(rate.tile()).enumerate() {
            let group = i / (cols / 128);
            for (j, block) in tile[8..].chunks_exact(rate.bytes()).enumerate() {
                let base = ((i % (cols / 128)) * 4 + j) * M;
                let mut dots = [[0_i32; 4]; M];
                decode(rate, block, |r, c, value| {
                    for a in 0..M {
                        dots[a][r] += i32::from(q[base + a][c]) * i32::from(value);
                    }
                });
                for a in 0..M {
                    for r in 0..4 {
                        let scale = f16::from_le_bytes([tile[2 * r], tile[2 * r + 1]]).to_f32();
                        expected[a * 12 + group * 4 + r] +=
                            (dots[a][r] as f32 * scale) * factors[base + a];
                    }
                }
            }
        }
        assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits));
    }
    for rate in RATES {
        for cols in [128, 768, 1024, 3072, 4096] {
            check::<1>(rate, cols);
            check::<4>(rate, cols);
            check::<8>(rate, cols);
        }
    }
}

#[test]
fn scaling_preserves_rounded_products() {
    let mut seed = 42;
    let mut sum = [0.; 4];
    let mut expected = [0f32; 4];
    for _ in 0..1024 {
        let dots = std::array::from_fn(|_| (random(&mut seed) as i32 - 128) * 2137);
        let scales =
            std::array::from_fn(|_| f16::from_f32(random(&mut seed) as f32 / 12345.).to_f32());
        let factor = random(&mut seed) as f32 / 3579.;
        accumulate(&mut sum, &dots, &scales, factor);
        for r in 0..4 {
            expected[r] += (dots[r] as f32 * scales[r]) * factor;
        }
        assert_eq!(sum.map(f32::to_bits), expected.map(f32::to_bits));
    }
}

#[test]
#[ignore = "full Nano warm routed layer, run alone for allocation counting"]
fn bench_routed_decode() {
    rayon::ThreadPoolBuilder::new()
        .build()
        .unwrap()
        .install(routed_decode_timings);
}

fn routed_decode_timings() {
    use crate::test_alloc::{ACTIVE, COUNT};
    use std::{hint::black_box, sync::atomic::Ordering::Relaxed};
    let mut seed = 73;
    let latent = vec![(0..NANO.latent)
        .map(|_| (random(&mut seed) as f32 - 127.5) / 74.)
        .collect::<Vec<_>>()];
    let ids = [7, 0, 2, 4, 3, 9, 8, 1, 6, 5];
    let weights = std::array::from_fn::<_, 10, _>(|i| (i + 1) as f32 / 55.);
    let mut cache = crate::cache::Cache::new(NANO, 10).unwrap();
    let raw: Vec<_> = (0..10)
        .map(|id| {
            let bytes = biased(&mut seed, NANO.latent, NANO.hidden, 1., &latent[0]);
            let mut packed = bytes.clone();
            let half = bytes.len() / 2;
            mxfp4::PackedW2::pack(&bytes[half..], NANO.hidden, NANO.latent)
                .unwrap()
                .store(&mut packed[half..]);
            cache.admit_hint(id, &packed);
            bytes
        })
        .collect();
    let mut mx = mxfp4::DecodeScratch::new(NANO);
    for rate in [Rate::TwoAndHalf, Rate::Three] {
        let mut plan = crate::engine::mini::stq_plan();
        for (_, w) in &mut plan.blocks {
            w.experts.truncate(10);
        }
        let block = keys(&plan).next().unwrap() / NANO.experts;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("bench.stq");
        write_pack(&plan, &path, Target::Uniform(rate), Format::Stq1, |k| {
            Ok(raw[k % NANO.experts].clone())
        })
        .unwrap();
        let mut store = Store::open(&path, &mut plan).unwrap();
        let mut arena = vec![0; store.payload_bytes()];
        let mut sum = vec![vec![0.; NANO.latent]];
        let mut reference = vec![0f32; NANO.latent];
        let mut times = [[0u128; 11]; 3];
        let mut zeros = [0; 3];
        for round in 0..14 {
            for index in 0..3 {
                let k = (round + index) % 3;
                let mut stats = crate::stats::Stats::default();
                let start = Instant::now();
                match k {
                    0 => {
                        reference.fill(0.);
                        store
                            .grouped(&mut arena, block, &ids, &latent, &mut stats)
                            .unwrap();
                        for (&weight, row) in weights.iter().zip(
                            store
                                .scratch
                                .outputs
                                .as_chunks::<{ NANO.latent }>()
                                .0
                                .iter(),
                        ) {
                            for (dst, v) in reference.iter_mut().zip(row) {
                                *dst += weight * v;
                            }
                        }
                        black_box(&reference);
                    }
                    1 => {
                        sum[0].fill(0.);
                        store
                            .run(
                                &mut arena, block, &ids, &weights, &latent, &mut sum, &mut stats,
                                None,
                            )
                            .unwrap();
                        black_box(&sum);
                    }
                    _ => {
                        mx.reset_sum(1);
                        mx.run(&cache, 0, &ids, &latent, true, !0, 0, &mut stats);
                        for (i, &w) in weights.iter().enumerate() {
                            mx.accumulate(0, i, w);
                        }
                        black_box(&mx.sum);
                    }
                }
                if round >= 3 {
                    times[k][round - 3] = start.elapsed().as_micros();
                    assert_eq!(stats.misses, 0);
                    zeros[k] = stats.zeros;
                }
            }
            assert_eq!(
                bytemuck::cast_slice::<_, u32>(&reference),
                bytemuck::cast_slice::<_, u32>(&sum[0])
            );
        }
        COUNT.store(0, Relaxed);
        ACTIVE.store(true, Relaxed);
        sum[0].fill(0.);
        let result = store.run(
            &mut arena,
            block,
            &ids,
            &weights,
            &latent,
            &mut sum,
            &mut Default::default(),
            None,
        );
        ACTIVE.store(false, Relaxed);
        result.unwrap();
        assert_eq!(COUNT.load(Relaxed), 0);
        let us = times.map(|mut t| {
            t.sort_unstable();
            t[5]
        });
        let pct = zeros.map(|z| 100. * z as f64 / (10 * NANO.hidden) as f64);
        println!(
            "{rate:?} workers={} serial/parallel/MXFP4 us={us:?} zero%={pct:.2?} speedup={:.2}x",
            crate::dispatch::workers(),
            us[0] as f64 / us[1] as f64
        );
        println!(
            "weighted sum hash={}",
            blake3::hash(bytemuck::cast_slice(&sum[0]))
        );
        assert!(pct.iter().all(|p| (75.0..85.0).contains(p)));
    }
}

fn column_error(rate: Rate, raw: &[u8], bytes: &[u8], bias: &mut [f64]) -> f64 {
    let mut err = 0.;
    for (c, col) in bytes.chunks_exact(bytes.len() / NANO.hidden).enumerate() {
        let mut y = [0.; NANO.latent];
        for (tile, dst) in col
            .chunks_exact(rate.bytes() + 2)
            .zip(y.as_chunks_mut::<128>().0.iter_mut())
        {
            let scale = f16::from_le_bytes([tile[0], tile[1]]).to_f32();
            decode(rate, &tile[2..], |r, i, q| {
                dst[i / 4 * 16 + r * 4 + i % 4] = scale * q as f32
            });
        }
        rotation::inverse(&mut y);
        for ((v, mean), row) in y
            .iter()
            .zip(&mut *bias)
            .zip(raw.as_chunks::<{ NANO.hidden / 32 * 17 }>().0.iter())
        {
            let mut x = [0.; 32];
            expand(&row[c / 32 * 17..][..17], &mut x);
            let residual = (v - x[c % 32]) as f64;
            *mean += residual;
            err += residual * residual;
        }
    }
    err
}

#[test]
#[ignore = "synthetic sparse routed layer, run alone for allocation counting"]
fn bench_sparse_layer() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(std::thread::available_parallelism().unwrap().get().min(12))
        .build()
        .unwrap()
        .install(sparse_timings);
}

fn sparse_timings() {
    use crate::test_alloc::{ACTIVE, COUNT};
    use std::sync::atomic::Ordering::Relaxed;
    let mut seed = 73;
    let base: Vec<_> = (0..NANO.latent)
        .map(|_| (random(&mut seed) as f32 - 127.5) / 74.)
        .collect();
    let latent: Vec<crate::Row> = (0..8)
        .map(|_| {
            base.iter()
                .map(|x| x + (random(&mut seed) as f32 - 127.5) / 370.)
                .collect()
        })
        .collect();
    let ids = [7, 0, 2, 4, 3, 9, 8, 1, 6, 5].repeat(8);
    let weights: Vec<_> = (0..80).map(|i| (i % 10 + 1) as f32 / 55.).collect();
    let mut cache = crate::cache::Cache::new(NANO, 10).unwrap();
    let mut raw = Vec::new();
    let mut exact = vec![vec![0.; NANO.latent]; 8];
    for id in 0..10 {
        let bytes = biased(&mut seed, NANO.latent, NANO.hidden, 1., &base);
        let (up, down) = bytes.split_at(bytes.len() / 2);
        let mut packed = bytes.clone();
        mxfp4::PackedW2::pack(down, NANO.hidden, NANO.latent)
            .unwrap()
            .store(&mut packed[up.len()..]);
        cache.admit_hint(id, &packed);
        let weight = weights[ids.iter().position(|&i| i == id).unwrap()];
        for (x, sum) in latent.iter().zip(&mut exact) {
            let mut h = vec![0.; NANO.hidden];
            let mut y = vec![0.; NANO.latent];
            mxfp4::gemv_ref(up, x, &mut h).unwrap();
            for v in &mut h {
                *v = mxfp4::squared_relu(*v);
            }
            mxfp4::gemv_ref(down, &h, &mut y).unwrap();
            for (a, b) in sum.iter_mut().zip(y) {
                *a += weight * b;
            }
        }
        raw.push(bytes);
    }
    let mut mx = mxfp4::DecodeScratch::new(NANO);
    let energy: f64 = raw.iter().map(|x| energy(x)).sum();
    let cosine = |ys: &[crate::Row]| {
        exact
            .iter()
            .zip(ys)
            .map(|(a, b)| metrics(a, b)[0])
            .sum::<f64>()
            / ys.len() as f64
    };
    for rate in RATES {
        let tmp = tempfile::tempdir().unwrap();
        let mut stores = [Format::Stq1, Format::Stq2].map(|format| {
            let mut plan = crate::engine::mini::stq_plan();
            for (_, w) in &mut plan.blocks {
                w.experts.truncate(10);
            }
            let block = keys(&plan).next().unwrap() / NANO.experts;
            let path = tmp.path().join(format!("{format:?}"));
            write_pack(&plan, &path, Target::Uniform(rate), format, |k| {
                Ok(raw[k % NANO.experts].clone())
            })
            .unwrap();
            let mut store = Store::open(&path, &mut plan).unwrap();
            let mut arena = vec![0; store.payload_bytes()];
            let mut err = 0.;
            let mut bias = vec![0.; NANO.latent];
            for (id, bytes) in raw.iter().enumerate() {
                let (_, pos) = store.fetch(block * NANO.experts + id, &mut arena).unwrap();
                let packed = &arena[pos..][..length(rate)];
                if format == Format::Stq1 {
                    err += error(rate, bytes, packed, NANO.latent, NANO.hidden);
                } else {
                    let (up, down) = bytes.split_at(bytes.len() / 2);
                    let (a, b) = packed.split_at(packed.len() / 2);
                    err += error(rate, up, a, NANO.latent, NANO.latent);
                    err += column_error(rate, down, b, &mut bias);
                }
            }
            println!(
                "{rate:?} {format:?} SNR={:.4} RMSE={:.7}",
                10. * (energy / err).log10(),
                (err / (10 * WEIGHTS) as f64).sqrt()
            );
            if format == Format::Stq2 {
                let rms = (bias.iter().map(|v| v * v).sum::<f64>() / NANO.latent as f64).sqrt()
                    / (raw.len() * NANO.hidden) as f64;
                println!("down column mean residual RMS={rms:.9}");
            }
            (store, arena, block)
        });
        for m in [1, 4, 8] {
            let mut sums = [
                vec![vec![0.; NANO.latent]; m],
                vec![vec![0.; NANO.latent]; m],
            ];
            let mut times = [[0u128; 7]; 3];
            let mut zeros = [0; 3];
            let ids = &ids[..10 * m];
            for round in 0..9 {
                for j in 0..3 {
                    let k = (round + j) % 3;
                    let mut stats = crate::stats::Stats::default();
                    COUNT.store(0, Relaxed);
                    ACTIVE.store(round == 1 && k == 1, Relaxed);
                    let start = Instant::now();
                    if k == 2 {
                        mx.reset_sum(m);
                        mx.run(&cache, 0, ids, &latent[..m], true, !0, 0, &mut stats);
                        for (i, &w) in weights[..ids.len()].iter().enumerate() {
                            mx.accumulate(i / 10, i, w);
                        }
                        std::hint::black_box(&mx.sum);
                    } else {
                        let (store, arena, block) = &mut stores[k];
                        for row in &mut sums[k] {
                            row.fill(0.);
                        }
                        store
                            .run(
                                arena,
                                *block,
                                ids,
                                &weights,
                                &latent[..m],
                                &mut sums[k],
                                &mut stats,
                                None,
                            )
                            .unwrap();
                        std::hint::black_box(&sums[k]);
                    }
                    let elapsed = start.elapsed().as_micros();
                    ACTIVE.store(false, Relaxed);
                    if round == 1 && k == 1 {
                        assert_eq!(COUNT.load(Relaxed), 0);
                    }
                    assert_eq!(stats.misses, 0);
                    if round >= 2 {
                        times[k][round - 2] = elapsed;
                    }
                    zeros[k] = stats.zeros;
                }
            }
            let us = times.map(|mut t| {
                t.sort_unstable();
                t[3]
            });
            let pct = zeros.map(|v| 100. * v as f64 / (m * 10 * NANO.hidden) as f64);
            println!(
                "{rate:?} M{m} STQ1/STQ2/MX us={us:?} zeros={pct:.2?} cosine={:.5}/{:.5}/{:.5}",
                cosine(&sums[0]),
                cosine(&sums[1]),
                cosine(&mx.sum)
            );
        }
    }
}

#[test]
fn sparse_union_skips_inactive_columns() {
    for rate in RATES {
        let stride = 6 * (rate.bytes() + 2);
        let mut w = vec![0xff; NANO.hidden * stride]; // NaN scales on unused columns
        let channels = [0, 17, NANO.hidden - 1];
        for c in channels {
            for tile in w[c * stride..][..stride].chunks_exact_mut(2 + rate.bytes()) {
                tile[..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
                tile[2..].fill(c as u8);
            }
        }
        for m in 1..=8 {
            let mut h = vec![0.; m * NANO.hidden];
            let mut expected = vec![0.; m * NANO.latent];
            for (i, row) in h
                .as_chunks_mut::<{ NANO.hidden }>()
                .0
                .iter_mut()
                .enumerate()
            {
                row[channels[i % 3]] = i as f32 + 1.;
                row[17] = 0.25;
                let mut single = [0.; NANO.latent];
                sparse::project(rate, &w, row, &mut single);
                expected[i * NANO.latent..][..NANO.latent].copy_from_slice(&single);
            }
            let mut out = vec![0.; expected.len()];
            let zeros = sparse::project(rate, &w, &h, &mut out);
            assert_eq!(zeros, h.iter().filter(|&&v| v == 0.).count() as u64);
            assert_eq!(out, expected);
            assert!(out.iter().all(|v| v.is_finite()));
            assert!(out.iter().any(|&v| v != 0.));
        }
    }
}

#[test]
fn cancellation_stops_before_next_stq_group() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let cancel = AtomicBool::new(false);
    let latent = vec![vec![]; 17];
    let mut completed = 0;
    let result = for_each_group(&latent, Some(&cancel), |_, rows| {
        completed += rows.len();
        cancel.store(true, Ordering::Relaxed);
        Ok(())
    });
    assert_eq!(result.unwrap_err(), "[cancelled] Nano prefill");
    assert_eq!(completed, 8);
}

#[test]
fn xray_round_trip() {
    use serde_json::json;
    let (mut plan, mut doc) = crate::engine::mini::stq_survey();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("xray.json");
    let read = |plan: &Plan, value: &serde_json::Value| {
        std::fs::write(&path, serde_json::to_vec(value).unwrap()).unwrap();
        profile_rates(plan, &path, None)
    };
    let rates = read(&plan, &doc).unwrap();
    let mut examples = Vec::new();
    for layer in doc["layers"].as_array().unwrap() {
        let block = layer["layer"].as_u64().unwrap() as usize;
        for row in layer["experts"].as_array().unwrap() {
            let id = row["expert_id"].as_u64().unwrap() as usize;
            let rate = rates[block * NANO.experts + id];
            assert_eq!(rate as u8 as f64, row["bpw"].as_f64().unwrap() * 2.);
            if !examples.iter().any(|(r, _)| *r == rate) {
                examples.push((rate, row.clone()));
            }
        }
    }
    assert_eq!(examples.len(), 3);
    for (pointer, bad) in [
        ("/version", json!(2)),
        ("/checkpoint", json!("other")),
        ("/layers", json!([])),
        ("/layers/0/layer", json!(40)),
        ("/layers/0/experts", json!([])),
        ("/layers/0/experts/0/expert_id", json!(1)),
        ("/layers/0/experts/0/bucket", json!("Delete")),
        ("/layers/0/experts/0/bpw", json!(2.25)),
    ] {
        let field = doc.pointer_mut(pointer).unwrap();
        let original = std::mem::replace(field, bad);
        assert!(read(&plan, &doc).is_err(), "{pointer}");
        *doc.pointer_mut(pointer).unwrap() = original;
    }
    std::fs::write(&path, b"{").unwrap();
    assert!(profile_rates(&plan, &path, None).is_err());

    // Mini has small tensors. Pack one real-width route with examples
    // of each surveyed bucket and synthetic MXFP4 source matrices.
    let block = keys(&plan).next().unwrap() / NANO.experts;
    for (i, (_, w)) in plan.blocks.iter_mut().enumerate() {
        w.experts.truncate(if i == block { 10 } else { 0 });
    }
    let rows: Vec<_> = (0..10)
        .rev()
        .map(|id| {
            let mut row = examples[id % 3].1.clone();
            row["expert_id"] = json!(id);
            // Strongest High comes first by ID. Later Highs tie.
            row["keep_mass"] = json!(if id < 3 { 10. } else { 1. });
            row
        })
        .collect();
    doc["layers"] = json!([{"layer":block, "experts":rows}]);
    std::fs::write(&path, serde_json::to_vec(&doc).unwrap()).unwrap();
    let pack = dir.path().join("mixed.oxstq");
    let initial = profile_rates(&plan, &path, None).unwrap();
    let full = index_bytes(10) + keys(&plan).map(|k| length(initial[k])).sum::<usize>();
    let saving = length(Rate::Three) - length(Rate::TwoAndHalf);
    let budget = |bytes: usize| Some(bytes as f64 / 1e9);
    let fit = |bytes| profile_rates(&plan, &path, budget(bytes));
    assert_eq!(fit(full + 1).unwrap(), initial);
    assert_eq!(fit(full).unwrap(), initial);
    let high: Vec<_> = keys(&plan).filter(|&k| initial[k] == Rate::Three).collect();
    let floor = full - high.len() * saving;
    assert!(fit(floor - 1).unwrap_err().contains("minimum"));
    let minimum = fit(floor).unwrap();
    for k in keys(&plan) {
        assert_eq!(
            minimum[k],
            if initial[k] == Rate::Two {
                Rate::Two
            } else {
                Rate::TwoAndHalf
            }
        );
    }
    let target = full - saving;
    let mut expected = initial;
    expected[high[1]] = Rate::TwoAndHalf;
    assert_eq!(fit(target).unwrap(), expected);
    assert_eq!(fit(full - 1).unwrap(), expected);
    write_profile(&plan, &pack, Format::Stq2, &path, budget(target), |k| {
        Ok(synthetic(
            &mut (k as u32 + 1),
            NANO.latent,
            NANO.hidden,
            0.25,
        ))
    })
    .unwrap();
    let mut store = Store::open(&pack, &mut plan).unwrap();
    assert_eq!(pack.metadata().unwrap().len(), target as u64);
    for k in keys(&plan) {
        assert_eq!(store.entries[k].as_ref().unwrap().rate, expected[k]);
    }
    let file = File::options().write(true).open(&pack).unwrap();
    let index = examples.iter().position(|(r, _)| *r == Rate::Two).unwrap();
    file.write_all_at(&[Rate::TwoAndHalf as u8], 40 + 33 * index as u64)
        .unwrap();
    assert!(matches!(Store::open(&pack,&mut plan),Err(e) if e.contains("header")));
    file.write_all_at(&[Rate::Two as u8], 40 + 33 * index as u64)
        .unwrap();
    let mut arena = vec![0; store.payload_bytes()];
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| check_batch(&mut store, &mut arena, block, 5, false));
}

fn check_batch(store: &mut Store, arena: &mut [u8], block: usize, n: usize, sliced: bool) {
    use std::sync::atomic::{AtomicBool, Ordering};
    let mut ids = [7, 0, 2, 4, 3, 9, 8, 1, 6, 5].repeat(n);
    for (i, route) in ids.as_chunks_mut::<10>().0.iter_mut().enumerate() {
        route.rotate_left(i % 7);
    }
    let weights: Vec<_> = (0..10 * n)
        .map(|i| (1 + i % 70 % 13) as f32 / 17.)
        .collect();
    let x: Vec<crate::Row> = (0..n)
        .map(|i| {
            (0..NANO.latent)
                .map(|j| ((i + j) % 7) as f32 / 10.)
                .collect()
        })
        .collect();
    let mut actual = vec![vec![0.; NANO.latent]; n];
    let mut reference = actual.clone();
    let mut stats = crate::stats::Stats {
        prefilling: true,
        ..Default::default()
    };
    let cancel = AtomicBool::new(true);
    store.clear();
    assert!(store
        .run(
            arena,
            block,
            &ids,
            &weights,
            &x,
            &mut actual,
            &mut stats,
            Some(&cancel)
        )
        .is_err());
    assert_eq!(stats.routes, 0);
    cancel.store(false, Ordering::Relaxed);
    let before = local_count();
    store
        .run(
            arena,
            block,
            &ids,
            &weights,
            &x,
            &mut actual,
            &mut stats,
            Some(&cancel),
        )
        .unwrap();
    assert_eq!(before, local_count());
    assert_eq!(stats.prefill_misses, 10);
    assert_eq!(stats.routes, n as u64 * 10);
    store.clear();
    let mut baseline = crate::stats::Stats {
        prefilling: true,
        ..Default::default()
    };
    let width = if sliced { 8 } else { 1 };
    let serial = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    serial.install(|| {
        for i in (0..n).step_by(width) {
            store
                .run(
                    arena,
                    block,
                    &ids[i * 10..],
                    &weights[i * 10..],
                    &x[i..i + width],
                    &mut reference[i..i + width],
                    &mut baseline,
                    None,
                )
                .unwrap();
        }
    });
    if sliced {
        assert_eq!(baseline.prefill_misses, 10 * (n as u64 / 8));
        println!(
            "STQ sparse={} M={n} misses sliced={} grouped={}",
            store.sparse, baseline.prefill_misses, stats.prefill_misses
        );
    }
    // Reuse the resident payloads for a warm pass at verifier width.
    if !sliced {
        let mut warm = vec![vec![0.; NANO.latent]; n];
        let before = local_count();
        store
            .run(
                arena, block, &ids, &weights, &x, &mut warm, &mut stats, None,
            )
            .unwrap();
        assert_eq!(before, local_count());
        assert_eq!(stats.hits, n as u64 * 10);
        assert_eq!(warm, actual);

        // Hits on 0 and 1 redirect the first miss toward cold key 9.
        let preload = [0, 1, 9].map(|id| block * NANO.experts + id);
        let capacity = preload
            .iter()
            .map(|&k| length(store.entries[k].as_ref().unwrap().rate))
            .sum::<usize>();
        let small = &mut arena[..capacity];
        store.resize(capacity);
        for k in preload {
            store.fetch(k, small).unwrap();
        }
        for row in &mut warm {
            row.fill(0.);
        }
        let before = local_count();
        store
            .run(
                small, block, &ids, &weights, &x, &mut warm, &mut stats, None,
            )
            .unwrap();
        assert_eq!(before, local_count());
        for (a, b) in actual.iter().flatten().zip(warm.iter().flatten()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
    for (a, b) in actual.iter().flatten().zip(reference.iter().flatten()) {
        assert!(a.is_finite());
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

fn fixture(plan: &Plan, format: Format) -> (Vec<u8>, Vec<u8>) {
    let mut h = header(plan);
    if format == Format::Stq2 {
        h[..8].copy_from_slice(MAGIC2);
    }
    let mut payload = Vec::new();
    for i in 0..12 {
        let r = RATES[i % 3];
        let mut bytes = vec![0; length(r)];
        for tile in bytes.chunks_exact_mut(r.tile()) {
            tile[..8].copy_from_slice(&f16::from_f32(0.0001).to_le_bytes().repeat(4));
            tile[8..].fill(i as u8);
        }
        if format == Format::Stq2 {
            for tile in bytes[length(r) / 2..].chunks_exact_mut(r.bytes() + 2) {
                tile[..2].copy_from_slice(&f16::from_f32(0.0001).to_le_bytes());
                tile[2..].fill(i as u8);
            }
        }
        h.push(r as u8);
        h.extend(blake3::hash(&bytes).as_bytes());
        payload.extend(bytes);
    }
    h.extend(blake3::hash(&h).as_bytes());
    (h, payload)
}

fn fixture_store(format: Format) -> (Store, usize) {
    let mut plan = crate::engine::mini::stq_plan();
    let block = keys(&plan).next().unwrap() / NANO.experts;
    let (h, payload) = fixture(&plan, format);
    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(&h).unwrap();
    file.write_all(&payload).unwrap();
    let store = Store::open(file.path(), &mut plan).unwrap();
    (store, block)
}

#[test]
fn wide_routes() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            for format in [Format::Stq1, Format::Stq2] {
                let (mut store, block) = fixture_store(format);
                let mut arena = vec![0; length(Rate::Three) * 3];
                for n in [24, 64] {
                    check_batch(&mut store, &mut arena, block, n, true);
                }
            }
        });
}

#[test]
#[ignore = "run alone for process-wide allocation counts"]
fn warm_wide_allocations() {
    use crate::test_alloc::{ACTIVE, COUNT};
    use std::sync::atomic::Ordering::Relaxed;
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            for format in [Format::Stq1, Format::Stq2] {
                let (mut store, block) = fixture_store(format);
                let mut arena = vec![0; store.payload_bytes()];
                let ids = [7, 0, 2, 4, 3, 9, 8, 1, 6, 5].repeat(25);
                let latent = vec![vec![0.1; NANO.latent]; 25];
                let mut sum = vec![vec![0.; NANO.latent]; 25];
                for n in [1, 24, 25] {
                    let mut stats = crate::stats::Stats::default();
                    COUNT.store(0, Relaxed);
                    ACTIVE.store(n > 1, Relaxed);
                    store
                        .run(
                            &mut arena,
                            block,
                            &ids,
                            &[0.1; 250],
                            &latent[..n],
                            &mut sum[..n],
                            &mut stats,
                            None,
                        )
                        .unwrap();
                    ACTIVE.store(false, Relaxed);
                    if n > 1 {
                        assert_eq!(stats.misses, 0);
                        assert_eq!(COUNT.load(Relaxed), 0);
                    }
                }
            }
        });
}

#[cfg(target_os = "linux")]
#[test]
fn clock_all_hot_and_blocked_span() {
    let mut store = Store::test_ring_with_count(5);
    let n = store.mean;
    let mut arena = vec![0; 4 * n];
    for k in 0..4 {
        store.fetch(k, &mut arena).unwrap();
    }
    store.fetch(1, &mut arena).unwrap();
    // Cold 0 cannot fit the request alone. Keep it and skip hot 1.
    assert_eq!(store.prepare_span(arena.len(), length(Rate::Three)), 2);
    assert_eq!(store.cursor, 2 * n);
    assert_eq!(store.ring.len(), 4);
    for k in 0..4 {
        for _ in 0..5 {
            store.fetch(k, &mut arena).unwrap();
        }
    }
    let before = local_count();
    assert!(store.overlaps(4, arena.len(), &[(Rate::Two, 2 * n, &[])]));
    assert_eq!(store.fetch(4, &mut arena).unwrap().1, 2 * n);
    assert_eq!(before, local_count());
    assert_eq!(store.refs, [0; 5]);
    assert_eq!(store.used, arena.len());
}

#[cfg(target_os = "linux")]
#[test]
fn clock_skewed_mixed_trace() {
    use std::collections::VecDeque;
    let mut store = Store::test_ring_with_count(128);
    // Distinct payload marker per key. Use sparse file holes for zero tiles.
    let mut bytes = vec![0; length(Rate::Three)];
    for (k, entry) in store.entries.iter_mut().enumerate() {
        let e = entry.as_mut().unwrap();
        e.rate = RATES[k % 3];
        e.offset = ((k + 1) * bytes.len()) as u64;
        bytes[8] = k as u8;
        e.hash = *blake3::hash(&bytes[..length(e.rate)]).as_bytes();
        store.file.write_all_at(&bytes[8..9], e.offset + 8).unwrap();
    }
    store.file.set_len((129 * bytes.len()) as u64).unwrap();
    let mut cumulative = 0.;
    let zipf: [f64; 128] = std::array::from_fn(|i| {
        cumulative += ((i + 1) as f64).powf(-1.2);
        cumulative
    });
    for power_law in [false, true] {
        store.resize(0);
        let mut arena = vec![0; 64 * length(Rate::TwoAndHalf)];
        let mut fifo = VecDeque::with_capacity(128);
        let (mut cursor, mut baseline, mut misses) = (0, 0, 0);
        let mut seed = 42;
        let before = local_count();
        for step in 0..4000 {
            if step == 2000 {
                arena.truncate(48 * length(Rate::TwoAndHalf));
                store.resize(arena.len());
                cursor = 0;
                fifo.clear();
            }
            // Two popularity tiers: 80% of requests go to 26 of 128 keys.
            let hot = random(&mut seed) < 205;
            random(&mut seed);
            let k = if power_law {
                let draw = cumulative * f64::from(seed) / 4294967296.;
                zipf.partition_point(|&p| p <= draw)
            } else if hot {
                seed as usize % 26
            } else {
                26 + seed as usize % 102
            };
            let size = length(RATES[k % 3]);
            if !fifo.iter().any(|&(id, _)| id == k) {
                baseline += 1;
                let remaining = arena.len() - cursor % arena.len();
                if remaining < size {
                    cursor += remaining;
                }
                while fifo
                    .front()
                    .is_some_and(|&(_, at)| cursor + size - at > arena.len())
                {
                    fifo.pop_front();
                }
                fifo.push_back((k, cursor));
                cursor += size;
            }
            misses += usize::from(store.entries[k].as_ref().unwrap().resident.is_none());
            let (_, pos) = store.fetch(k, &mut arena).unwrap();
            assert_eq!(arena[pos + 8], k as u8);
            let mut end = 0;
            let mut used = 0;
            let mut seen = [false; 128];
            for &(key, at) in &store.ring {
                let e = store.entries[key].as_ref().unwrap();
                assert_eq!(e.resident, Some(at));
                assert!(!seen[key]);
                seen[key] = true;
                let start = (at + arena.len() - store.cursor) % arena.len();
                assert!(start >= end && at + length(e.rate) <= arena.len());
                end = start + length(e.rate);
                used += length(e.rate);
            }
            assert_eq!(used, store.used);
            assert!(end <= arena.len());
            for (key, e) in store.entries.iter().enumerate() {
                assert_eq!(seen[key], e.as_ref().unwrap().resident.is_some());
            }
        }
        assert_eq!(before, local_count());
        println!("Zipf={power_law}, 4000 routes: FIFO {baseline}, CLOCK {misses} misses");
        assert!(misses * 100 <= baseline * if power_law { 85 } else { 70 });
    }
}

#[test]
fn clamped_fisher_reconstruction() {
    let mut seed = 7921;
    let mut up = vec![0; 64 * 4 * 17];
    for block in up.as_chunks_mut::<17>().0 {
        block[0] = 124;
        for byte in &mut block[1..] {
            *byte = random(&mut seed);
        }
    }
    let rows = up
        .as_chunks::<{ 4 * 17 }>()
        .0
        .iter()
        .map(|bytes| {
            let mut row = [0.; 128];
            expand(bytes, &mut row);
            rotation::rotate(&mut row);
            row
        })
        .collect::<Vec<_>>();
    fisher::reconstruction(&rows, false, |rate, importance| {
        pack_weighted(rate, &up, 128, importance).unwrap()
    });
}
