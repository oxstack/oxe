use super::*;

// Unsigned order equivalent to total_cmp, including signed zero and NaN payloads.
#[inline]
fn key(x: f32) -> u32 {
    let b = x.to_bits();
    b ^ (0x8000_0000 | ((b as i32 >> 31) as u32))
}

#[derive(Default)]
struct Selection {
    bins: Vec<usize>,
    candidates: Vec<u32>,
    ids: Vec<usize>,
}

#[derive(Default)]
pub(super) struct Index {
    queries: Row,
    scores: Row,
    lanes: [Selection; 8],
    #[cfg(nemo_graph_asm)]
    tiles: Row,
}

#[derive(Default)]
pub(super) struct Attention {
    queries: Vec<[f32; 16]>,
    scores: Vec<[f32; 16]>,
    weights: [Row; 16],
    strips: Vec<[[f32; 16]; 8]>,
}

#[derive(Default)]
pub(super) struct Scratch {
    pub index: Index,
    pub attention: Attention,
    pub selected: Row,
    pub all: Vec<usize>,
}

pub(super) fn select(scores: &[f32], top: usize) -> Vec<usize> {
    let mut selection = Selection::default();
    selection.rank(scores.iter().copied(), top);
    selection.ids
}

impl Selection {
    fn rank(&mut self, scores: impl ExactSizeIterator<Item = f32> + Clone, top: usize) {
        let Self {
            bins,
            candidates,
            ids,
        } = self;
        ids.clear();
        if scores.len() <= top || top == 0 {
            ids.extend(0..scores.len().min(top));
            return;
        }
        // For small inputs select directly. Larger inputs first narrow the
        // cutoff to one radix bin, retaining the same deterministic tie rule.
        candidates.clear();
        let mut needed = top;
        if scores.len() < 8192 {
            candidates.extend(scores.clone().map(key));
        } else {
            bins.resize(4096, 0);
            bins.fill(0);
            for x in scores.clone() {
                bins[(key(x) >> 20) as usize] += 1;
            }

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
            candidates.extend(
                scores
                    .clone()
                    .map(key)
                    .filter(|&k| (k >> 20) as usize == bin),
            );
        }
        let (higher, &mut cutoff, _) =
            candidates.select_nth_unstable_by(needed - 1, |a, b| b.cmp(a));
        let mut ties = 1 + higher.iter().filter(|&&x| x == cutoff).count();
        // Resolve equal scores by increasing position. Preserve that order
        // for the subsequent softmax and value accumulation as well.
        for (i, x) in scores.enumerate() {
            let k = key(x);
            if k > cutoff {
                ids.push(i)
            } else if k == cutoff && ties > 0 {
                ties -= 1;
                ids.push(i)
            }
        }
    }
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

impl Index {
    fn index<const M: usize, const H: usize>(
        &mut self,
        kv: &Kv,
        iq: &[Row],
        proj: &[Row],
        first: usize,
        top: usize,
    ) {
        self.queries.resize(128 * H, 0.);
        let queries = self.queries.as_chunks_mut::<H>().0;
        for (i, q) in queries.iter_mut().enumerate() {
            *q = std::array::from_fn(|j| iq[j / 4][j % 4 * 128 + i]);
        }
        let scales: [f32; H] = std::array::from_fn(|j| proj[j / 4][j % 4] / 512f32.sqrt());
        let words = kv.index_words(128);
        let (prefix, tail) = kv.parts(true, words);
        let end = first + M - 1;
        self.scores.resize(end * M, 0.);
        let scores = self.scores.as_chunks_mut::<M>().0;
        crate::dispatch::chunks(scores, 1, 128, |i, dst| {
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
            let sums = dots(queries, &k);
            dst[0] = std::array::from_fn(|m| {
                (4 * m..4 * m + 4)
                    .map(|j| sums[j].max(0.) * scales[j])
                    .sum()
            })
        });
        crate::dispatch::chunks(&mut self.lanes[..M], 1, 1, |m, out| {
            out[0].rank(scores[..first + m].iter().map(|r| r[m]), top);
        });
    }

    pub(super) fn ids(&self, lane: usize) -> &[usize] {
        &self.lanes[lane].ids
    }

    pub(super) fn batch(&mut self, kv: &Kv, iq: &[Row], proj: &[Row], first: usize, top: usize) {
        match iq.len() {
            #[cfg(nemo_graph_asm)]
            1 if kv.mode == crate::KvMode::F16 => {
                let (prefix, tail) = kv.parts(true, 128);
                let tail = &tail[..(first - kv.shared) * 128];
                self.scores.resize(first, 0.);
                let (left, right) = self.scores.split_at_mut(kv.shared);
                neon::rank_into(&iq[0], &proj[0], prefix, left, &mut self.tiles);
                neon::rank_into(&iq[0], &proj[0], tail, right, &mut self.tiles);
                self.lanes[0].rank(self.scores.iter().copied(), top);
            }
            1 => self.index::<1, 4>(kv, iq, proj, first, top),
            2 => self.index::<2, 8>(kv, iq, proj, first, top),
            3 => self.index::<3, 12>(kv, iq, proj, first, top),
            4 => self.index::<4, 16>(kv, iq, proj, first, top),
            5 => self.index::<5, 20>(kv, iq, proj, first, top),
            6 => self.index::<6, 24>(kv, iq, proj, first, top),
            7 => self.index::<7, 28>(kv, iq, proj, first, top),
            8 => self.index::<8, 32>(kv, iq, proj, first, top),
            _ => unreachable!(),
        }
    }
}
impl Attention {
    pub(super) fn attention(&mut self, row: &mut [f32], selected: &[f32]) {
        let Self {
            queries,
            scores,
            weights,
            strips,
        } = self;
        let pairs = selected.as_chunks::<512>().0;
        queries.resize(256, [0.; 16]);
        for (i, q) in queries.iter_mut().enumerate() {
            *q = std::array::from_fn(|h| row[h * 256 + i]);
        }
        scores.resize(pairs.len(), [0.; 16]);
        crate::dispatch::chunks(scores, 1, 32, |i, dst| {
            dst[0] = dots(queries, &pairs[i][..256])
        });
        crate::dispatch::chunks(weights, 1, 1, |h, out| {
            let p = &mut out[0];
            p.clear();
            p.extend(scores.iter().map(|v| v[h] / 16.));
            softmax(p);
        });
        // Each 16-channel strip uses add_value's separate NEON multiply and
        // add. Every channel still visits selected positions in order.
        strips.resize(32, [[0.; 16]; 8]);
        crate::dispatch::chunks(strips, 1, 1, |i, out| {
            let start = 256 + i % 16 * 16;
            let heads = &weights[i / 16 * 8..][..8];
            let mut sums = [[0.; 16]; 8];
            for (t, pair) in pairs.iter().enumerate() {
                let value = &pair[start..][..16];
                for (sum, p) in sums.iter_mut().zip(heads) {
                    add_value(sum, p[t], value);
                }
            }
            out[0] = sums;
        });
        for (i, strip) in strips.iter().enumerate() {
            for (j, v) in strip.iter().enumerate() {
                let offset = (i / 16 * 8 + j) * 256 + i % 16 * 16;
                row[offset..][..16].copy_from_slice(v);
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn attention(row: &mut [f32], selected: &[f32]) {
        Attention::default().attention(row, selected);
    }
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
            let mut index = Index::default();
            for m in (1..=8).rev() {
                index.batch(&kv, &iq[..m], &proj[..m], first, 73);
                for (i, want) in expected[..m].iter().enumerate() {
                    assert_eq!(index.ids(i), want);
                }
            }
        }
    }

    #[test]
    fn f16_sessions_stop_at_each_causal_boundary() {
        let s = Shape {
            top: 9,
            att: 16,
            ..crate::NANO
        };
        let make = |n: usize, sign: f32| {
            let mut kv = Kv::new(crate::KvMode::F16);
            kv.index = samples(n * 128)
                .into_iter()
                .map(|x| f16::from_f32(x * sign))
                .collect();
            kv.rows = samples(n * 32)
                .into_iter()
                .map(|x| f16::from_f32(x * sign))
                .collect();
            kv
        };
        let rows = |width| {
            samples(16 * width)
                .chunks(width)
                .map(|v| v.to_vec())
                .collect::<Batch>()
        };
        let iq = rows(512);
        let proj = rows(4);
        let mut q = rows(32);
        let first = make(22, 1.);
        let mut second = make(15, -1.);
        let mut expected = q.clone();
        for t in 0..16 {
            let kv = if t < 10 {
                make(13 + t, 1.)
            } else {
                make(t, -1.)
            };
            let mut solo = vec![expected[t].clone()];
            kv.decode_attention(
                s,
                &mut solo,
                &vec![iq[t].clone()],
                &vec![proj[t].clone()],
                &mut Stats::default(),
                &[],
            );
            expected[t] = solo.pop().unwrap();
        }
        first.decode_attention(
            s,
            &mut q,
            &iq,
            &proj,
            &mut Stats::default(),
            &[(&mut second, 6)],
        );
        assert!(q
            .iter()
            .flatten()
            .zip(expected.iter().flatten())
            .all(|(a, b)| a.to_bits() == b.to_bits()));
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
        let mut scratch = Attention::default();
        let mut warm = q.clone();
        scratch.attention(&mut warm, &selected);
        let before = crate::test_alloc::local_count();
        scratch.attention(&mut q, &selected);
        #[cfg(target_os = "linux")]
        if crate::dispatch::has_team() {
            assert_eq!(crate::test_alloc::local_count(), before);
        }
        let _ = before;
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
