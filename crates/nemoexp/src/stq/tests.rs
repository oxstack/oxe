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
    let mut plan = crate::engine::mini::stq_plan();
    let keys: Vec<_> = keys(&plan).collect();
    assert_eq!(keys.len(), 12);
    let original = plan.fingerprint;
    let mut h = header(&plan);
    let mut payload = Vec::new();
    for i in 0..12 {
        let r = RATES[i % 3];
        let mut bytes = vec![0; length(r)];
        for tile in bytes.chunks_exact_mut(r.tile()) {
            tile[..8].copy_from_slice(&f16::from_f32(0.0001).to_le_bytes().repeat(4));
            tile[8..].fill(i as u8);
        }
        h.push(r as u8);
        h.extend(blake3::hash(&bytes).as_bytes());
        payload.extend(bytes);
    }
    h.extend(blake3::hash(&h).as_bytes());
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
    store
        .grouped(&mut arena, block, &ids, &latent, &mut Default::default())
        .unwrap();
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
                    )
                    .unwrap();
                assert_eq!(before, local_count());
                assert_eq!(&store.scratch.outputs[..expected.len()], expected);
                assert_eq!(
                    (stats.hits, stats.decode_misses),
                    [(0, 10), (10, 10), (10, 20)][pass]
                );
                assert!(sum[0].iter().all(|v| v.is_finite()));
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
    write_pack(&plan, &output, Target::Uniform(Rate::Two), source).unwrap();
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
            fifo: Default::default(),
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
        write_pack(&plan, &path, Target::Uniform(rate), |k| {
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
