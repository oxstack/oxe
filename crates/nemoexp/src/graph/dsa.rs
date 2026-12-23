use super::*;

// Unsigned order equivalent to total_cmp, including signed zero and NaN payloads.
#[inline]
fn key(x: f32) -> u32 {
    let b = x.to_bits();
    b ^ (0x8000_0000 | ((b as i32 >> 31) as u32))
}

pub(super) fn select(scores: &[f32], top: usize) -> Vec<usize> {
    if scores.len() <= top {
        return (0..scores.len()).collect();
    }
    if scores.len() < 8192 || top == 0 {
        return top_ids(
            scores.iter().enumerate().map(|(i, &v)| (v, i)).collect(),
            top,
        );
    }
    // Resolve the leading twelve bits in one streaming pass. Only scores
    // in the cutoff bin need full precision comparisons.
    let mut bins = vec![0usize; 4096];
    for &x in scores {
        bins[(key(x) >> 20) as usize] += 1;
    }
    let mut needed = top;
    let bin = bins
        .iter()
        .rposition(|&n| {
            if n >= needed {
                true
            } else {
                needed -= n;
                false
            }
        })
        .unwrap();
    // One spare slot lets rejects overwrite the same location without
    // a data-dependent branch, even after the last match.
    let mut candidates = vec![0; bins[bin] + 1];
    let mut count = 0;
    for &x in scores {
        let k = key(x);
        candidates[count] = k;
        count += usize::from((k >> 20) as usize == bin);
    }
    candidates.truncate(count);
    let (higher, &mut cutoff, _) = candidates.select_nth_unstable_by(needed - 1, |a, b| b.cmp(a));
    let mut ties = 1 + higher.iter().filter(|&&x| x == cutoff).count();
    // Resolve equal scores by increasing position. Preserve that order
    // for the subsequent softmax and value accumulation as well.
    let mut ids = Vec::with_capacity(top);
    for (i, &x) in scores.iter().enumerate() {
        let k = key(x);
        if k > cutoff {
            ids.push(i)
        } else if k == cutoff && ties > 0 {
            ties -= 1;
            ids.push(i)
        }
    }
    ids
}

// SIMD across independent heads keeps every dot in channel order. The
// transposed query stays hot while workers stream disjoint key ranges.
#[inline]
fn dots<const H: usize>(queries: &[[f32; H]], key: &[f32]) -> [f32; H] {
    let mut sums = [-0.; H];
    for (q, &k) in queries.iter().zip(key) {
        for j in 0..H {
            sums[j] += q[j] * k;
        }
    }
    sums
}

fn index<const M: usize, const H: usize>(
    kv: &Kv,
    iq: &[Row],
    proj: &[Row],
    first: usize,
    top: usize,
) -> Vec<Vec<usize>> {
    let queries: Vec<[f32; H]> = (0..128)
        .map(|i| std::array::from_fn(|j| iq[j / 4][j % 4 * 128 + i]))
        .collect();
    let scales: [f32; H] = std::array::from_fn(|j| proj[j / 4][j % 4] / 512f32.sqrt());
    let words = kv.index_words(128);
    let (prefix, tail) = kv.parts(true, words);
    let end = first + M - 1;
    let mut scores = vec![[0.; M]; end];
    crate::dispatch::chunks(&mut scores, 1, 128, |i, dst| {
        let packed = if i < kv.shared {
            &prefix[i * words..][..words]
        } else {
            &tail[(i - kv.shared) * words..][..words]
        };
        let mut k = [0.; 128];
        if kv.mode == crate::KvMode::Fp8 {
            unpack_index(packed, &mut k)
        } else {
            widen(packed, &mut k)
        }
        let sums = dots(&queries, &k);
        dst[0] = std::array::from_fn(|m| {
            (4 * m..4 * m + 4)
                .map(|j| sums[j].max(0.) * scales[j])
                .sum()
        })
    });
    let mut ids = vec![Vec::new(); M];
    crate::dispatch::chunks(&mut ids, 1, 1, |m, out| {
        let x: Row = scores[..first + m].iter().map(|r| r[m]).collect();
        out[0] = select(&x, top);
    });
    ids
}

pub(super) fn batch(
    kv: &Kv,
    iq: &[Row],
    proj: &[Row],
    first: usize,
    top: usize,
) -> Vec<Vec<usize>> {
    match iq.len() {
        1 => index::<1, 4>(kv, iq, proj, first, top),
        2 => index::<2, 8>(kv, iq, proj, first, top),
        3 => index::<3, 12>(kv, iq, proj, first, top),
        4 => index::<4, 16>(kv, iq, proj, first, top),
        5 => index::<5, 20>(kv, iq, proj, first, top),
        6 => index::<6, 24>(kv, iq, proj, first, top),
        7 => index::<7, 28>(kv, iq, proj, first, top),
        8 => index::<8, 32>(kv, iq, proj, first, top),
        _ => unreachable!(),
    }
}

pub(super) fn attention(row: &mut [f32], selected: &[f32]) {
    let pairs = selected.as_chunks::<512>().0;
    let queries: Vec<[f32; 16]> = (0..256)
        .map(|i| std::array::from_fn(|h| row[h * 256 + i]))
        .collect();
    let mut scores = vec![[0.; 16]; pairs.len()];
    crate::dispatch::chunks(&mut scores, 1, 32, |i, dst| {
        dst[0] = dots(&queries, &pairs[i][..256])
    });
    let mut weights: Batch = vec![Vec::new(); 16];
    crate::dispatch::chunks(&mut weights, 1, 1, |h, out| {
        let mut p: Row = scores.iter().map(|v| v[h] / 16.).collect();
        softmax(&mut p);
        out[0] = p;
    });
    // Each task owns eight heads and a strip of eight channels. Each
    // value load feeds eight ordered accumulations, without a partial sum.
    let mut strips = vec![[[0.; 8]; 8]; 64];
    crate::dispatch::chunks(&mut strips, 1, 1, |i, out| {
        let start = 256 + i % 32 * 8;
        let heads = &weights[i / 32 * 8..][..8];
        let mut sums = [[0.; 8]; 8];
        for (t, pair) in pairs.iter().enumerate() {
            let value: &[f32; 8] = pair[start..][..8].try_into().unwrap();
            for (sum, p) in sums.iter_mut().zip(heads) {
                for j in 0..8 {
                    sum[j] += p[t] * value[j];
                }
            }
        }
        out[0] = sums;
    });
    for (i, strip) in strips.iter().enumerate() {
        for (j, v) in strip.iter().enumerate() {
            let offset = (i / 32 * 8 + j) * 256 + i % 32 * 8;
            row[offset..][..8].copy_from_slice(v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn samples(n: usize) -> Row {
        let mut seed = 37u32;
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 8) as f32 / 8388608. - 1.
            })
            .collect()
    }
    fn baseline(x: &[f32]) -> Vec<usize> {
        top_ids(x.iter().enumerate().map(|(i, &v)| (v, i)).collect(), 2048)
    }
    #[test]
    fn long_top_ids() {
        for n in [16384, 65536, 131072, 262144, 524288] {
            let x = samples(n);
            assert_eq!(select(&x, 2048), baseline(&x));
            let edge = [
                0.,
                -0.,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::from_bits(0xffc00001),
                f32::from_bits(0x7fc00002),
                f32::from_bits(0x7fa00001),
            ];
            let mut x = vec![-0.; n];
            x[..7000]
                .iter_mut()
                .enumerate()
                .for_each(|(i, v)| *v = edge[i % edge.len()]);
            for k in [1024, 2048, 4096, 8192, n - 500] {
                assert_eq!(
                    select(&x, k),
                    top_ids(x.iter().enumerate().map(|(i, &v)| (v, i)).collect(), k)
                );
            }
        }
    }
    #[test]
    #[ignore = "release selector timing"]
    fn radix_bench() {
        for n in [16384, 65536, 131072, 262144, 524288] {
            let x = samples(n);
            let time = |f: fn(&[f32]) -> Vec<usize>| {
                let mut times = [0; 31];
                for t in &mut times {
                    let start = Instant::now();
                    std::hint::black_box(f(std::hint::black_box(&x)));
                    *t = start.elapsed().as_nanos();
                }
                times.sort_unstable();
                times[15]
            };
            eprintln!(
                "N={n} median ns old={} new={}",
                time(baseline),
                time(|x| select(x, 2048))
            );
        }
    }
    #[test]
    fn causal_batches_match_scalar() {
        let iq: Batch = samples(8 * 512).chunks(512).map(|x| x.to_vec()).collect();
        let proj: Batch = samples(32).chunks(4).map(|x| x.to_vec()).collect();
        let first = 257;
        for mode in [crate::KvMode::Fp8, crate::KvMode::F16] {
            let mut kv = Kv::new(mode);
            let mut keys = vec![];
            for x in samples((first + 7) * 128).chunks(128) {
                let mut key = [0.; 128];
                let offset = kv.index.len();
                if mode == crate::KvMode::Fp8 {
                    pack_index(&mut kv.index, x);
                    unpack_index(&kv.index[offset..], &mut key)
                } else {
                    kv.index.extend(x.iter().copied().map(f16::from_f32));
                    widen(&kv.index[offset..], &mut key)
                }
                keys.push(key);
            }
            kv.shared = 123;
            let tail = kv.index.split_off(kv.shared * kv.index_words(128));
            kv.prefix = Some(std::sync::Arc::new(SharedPrefixKv {
                rows: Box::default(),
                index: std::mem::replace(&mut kv.index, tail).into_boxed_slice(),
            }));
            let expected: Vec<_> = (0..8)
                .map(|m| {
                    let ranked = keys[..first + m]
                        .iter()
                        .enumerate()
                        .map(|(i, k)| {
                            let score = iq[m]
                                .as_chunks::<128>()
                                .0
                                .iter()
                                .zip(&proj[m])
                                .map(|(q, p)| dot(q, k).max(0.) * (p / 512f32.sqrt()))
                                .sum();
                            (score, i)
                        })
                        .collect();
                    top_ids(ranked, 73)
                })
                .collect();
            for m in 1..=8 {
                assert_eq!(batch(&kv, &iq[..m], &proj[..m], first, 73), expected[..m]);
            }
        }
    }

    fn reference_attention(row: &mut [f32], selected: &[f32]) {
        row.par_chunks_mut(256).for_each(|q| {
            let mut p: Row = selected
                .as_chunks::<512>()
                .0
                .iter()
                .map(|k| dot(q, k) / 16.)
                .collect();
            softmax(&mut p);
            q.fill(0.);
            for (pair, w) in selected.as_chunks::<512>().0.iter().zip(p) {
                add_value(q, w, &pair[256..]);
            }
        });
    }

    #[test]
    fn shared_attention_bits() {
        #[cfg(target_os = "linux")]
        {
            let cpus = sched::online_allowed_cpus();
            if cpus.len() > 1 {
                crate::dispatch::start(&cpus[..cpus.len().min(8)]).unwrap();
            }
        }
        let selected = samples(2048 * 512);
        let mut q = samples(4096);
        let mut expected = q.clone();
        reference_attention(&mut expected, &selected);
        attention(&mut q, &selected);
        assert!(q
            .iter()
            .zip(expected)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    #[ignore = "release attention timing"]
    fn radix_bench_attention() {
        let selected = samples(2048 * 512);
        let q = samples(4096);
        for f in [reference_attention, attention] {
            let mut times = [0; 31];
            for t in &mut times {
                let mut row = q.clone();
                let start = Instant::now();
                f(&mut row, &selected);
                *t = start.elapsed().as_nanos();
                std::hint::black_box(row);
            }
            times.sort_unstable();
            eprintln!("attention median ns {}", times[15]);
        }
    }
}
