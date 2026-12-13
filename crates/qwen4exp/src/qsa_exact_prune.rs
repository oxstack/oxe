//! Certified selection over immutable, complete prefix pools. The directory
//! borrows its source so it cannot outlive a prefix or survive a key rewrite.
//! Build once, amortize over decode steps. Suffixes never enter the directory.
use super::*;

const BLOCK: usize = 128;
const MAX_BLOCKS: usize = 8192;

// Same layout as FgQsaEnvelope in flash_graph.cpp. Zero means invalidated.
#[repr(C)]
pub(super) struct Envelope {
    lo: Row,
    hi: Row,
    state: u32,
}

impl Envelope {
    fn build(keys: &[PoolKey]) -> Self {
        // Binary16 is sign-magnitude. Flip the magnitude bits of negative
        // values to get signed integer order (-0 below +0). This is its own
        // inverse. NaNs sort beyond the infinities, so testing both extrema
        // catches every nonfinite input. Only widen the two endpoint rows.
        let flip = |x: i16| x ^ ((x >> 15) & 0x7fff);
        let mut low = [i16::MAX; D];
        let mut high = [i16::MIN; D];
        for row in keys {
            for i in 0..D {
                let x = flip(row[i] as i16);
                low[i] = low[i].min(x);
                high[i] = high[i].max(x);
            }
        }
        let ends = [low, high].map(|row| row.map(|x| flip(x) as u16));
        let finite = ends.iter().flatten().all(|x| x & 0x7fff < 0x7c00);
        let mut rows = [[0.; D]; 2];
        widen(&ends, &mut rows);
        let [lo, hi] = rows;
        Self {
            lo,
            hi,
            state: if finite { 1 } else { 2 },
        }
    }

    // For each head, substitute the coordinate maximizing q_i * x_i.
    // IEEE rounding is monotone. By induction, every rounded product and
    // partial sum (or NEON fused multiply-add) dominates the corresponding
    // value for every real key. The identical pairwise reductions, ReLU,
    // positive scale and head sum preserve this order. No reassociation,
    // analytic error estimate or nextafter needed, even for cancellation.
    // Queries are checked once: |q| <= 2^100, |x| < 2^16, so even summing
    // 512 products cannot overflow f32. Other inputs force exact scoring.
    fn upper(&self, query: &Heads) -> f32 {
        if self.state != 1 {
            return f32::INFINITY;
        }
        let corners: Heads = std::array::from_fn(|h| {
            std::array::from_fn(|i| {
                if query[h][i] < 0. {
                    self.lo[i]
                } else {
                    self.hi[i]
                }
            })
        });
        score_heads(corners.each_ref(), query)
    }
}

/// Up to 4M tokens, about 2 MiB of bounds per million tokens per layer.
pub struct ExactPrefix<'a> {
    keys: &'a [PoolKey],
    blocks: Vec<Envelope>,
}

impl<'a> ExactPrefix<'a> {
    pub fn new(keys: &'a [PoolKey]) -> Result<Self, ScanError> {
        if keys.len() > BLOCK * MAX_BLOCKS {
            return Err(ScanError::PoolCount);
        }
        Ok(Self {
            keys,
            blocks: keys.chunks(BLOCK).map(Envelope::build).collect(),
        })
    }

    /// Traffic counts fine key reads only. The bounds are read separately.
    pub fn scan(
        &self,
        scan: &mut QsaSharedIndexScan,
        branches: &[Branch<'_>],
    ) -> Result<Traffic, ScanError> {
        scan.run(self.keys, branches, Some(&self.blocks), MAX_BRANCHES)
    }
}

impl QsaSharedIndexScan {
    pub(super) fn prune(&mut self, keys: &[PoolKey], blocks: &[Envelope], traffic: &mut Traffic) {
        let n = self.lanes.len();
        // Comparing unsigned magnitudes also rejects both infinities and NaNs.
        if self.lanes.iter().any(|l| {
            l.query
                .iter()
                .flatten()
                .any(|x| x.to_bits() & 0x7fff_ffff > (127 + 100) << 23)
        }) {
            self.stream(keys, 0, 0..n, traffic);
            return;
        }
        // Visit promising blocks first. Priority affects efficiency only.
        let mut bounds = Vec::with_capacity(n * blocks.len());
        let mut order = Vec::with_capacity(blocks.len());
        for (i, block) in blocks.iter().enumerate() {
            let mut priority = 0.0_f32;
            for lane in &self.lanes {
                let ub = block.upper(&lane.query);
                bounds.push(ub);
                priority = priority.max(ub);
            }
            order.push((priority, i));
        }
        order.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        for (_, i) in order {
            // Each tau is backed by k distinct exact witnesses. It can only
            // increase as more blocks, worker stripes or suffixes are merged.
            // Strict inequality keeps ties for the final ascending-ID rule.
            if self
                .lanes
                .iter()
                .enumerate()
                .all(|(b, l)| bounds[i * n + b] < l.tau)
            {
                continue;
            }
            let base = i * BLOCK;
            self.stream(
                &keys[base..keys.len().min(base + BLOCK)],
                base,
                0..n,
                traffic,
            );
            for lane in &mut self.lanes {
                if lane.tau == f32::NEG_INFINITY && lane.best.len() >= lane.k {
                    lane.reduce();
                }
            }
        }
    }
}

#[no_mangle]
extern "C" fn fg_qsa_exact_enabled() -> bool {
    std::env::var("OXE_QSA_EXACT_PRUNE").as_deref() == Ok("1")
}

thread_local! {
    static SCAN: std::cell::RefCell<QsaSharedIndexScan> = std::cell::RefCell::default();
}

// Safety: see fg_qsa_shared_scores. Each worker returns its local k winners.
// A nonwinner cannot enter the global k even after adding masked/private
// candidates. Local ties use the same ID order as the global merge.
pub(super) unsafe fn graph(
    keys: &[PoolKey],
    queries: &[*const std::ffi::c_void],
    half: bool,
    scores: &[*mut f32],
    directory: *mut Envelope,
    k: usize,
) -> bool {
    if keys.len() % BLOCK != 0 || keys.len() / BLOCK > MAX_BLOCKS || !(1..=MAX_K).contains(&k) {
        return false;
    }
    // SAFETY: complete disjoint blocks from one context-owned layer.
    let blocks = unsafe { std::slice::from_raw_parts_mut(directory, keys.len() / BLOCK) };
    for (block, rows) in blocks.iter_mut().zip(keys.chunks_exact(BLOCK)) {
        if block.state == 0 {
            *block = Envelope::build(rows);
        }
    }
    let branches: Vec<_> = queries
        .iter()
        .map(|&q| Branch {
            // SAFETY: graph passes contiguous rounded qh or four float rows.
            query: unsafe {
                if half {
                    Query::F16(&*q.cast())
                } else {
                    Query::F32(&*q.cast())
                }
            },
            suffix: &[],
            top_k: k,
        })
        .collect();
    SCAN.with(|scratch| {
        let mut scan = scratch.borrow_mut();
        if scan
            .run(keys, &branches, Some(blocks), GRAPH_SLOTS)
            .is_err()
        {
            return false;
        }
        for (lane, &ptr) in scan.lanes.iter().zip(scores) {
            // SAFETY: disjoint writable stripes of exactly keys.len() scores.
            let out = unsafe { std::slice::from_raw_parts_mut(ptr, keys.len()) };
            out.fill(f32::NEG_INFINITY);
            for winner in &lane.best {
                out[winner.id as usize] = winner.score;
            }
        }
        true
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    struct Rng(u32);
    impl Rng {
        fn next(&mut self) -> u32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            self.0 = x;
            x
        }
    }

    fn fixture(n: usize, kind: &str, rng: &mut Rng) -> Vec<PoolKey> {
        let needle = rng.next() as usize % n;
        let mut center = [0u16; D];
        (0..n)
            .map(|i| {
                if i % BLOCK == 0 {
                    center = center.map(|_| (rng.next() as u16 & 0x87ff) | 0x3800);
                }
                std::array::from_fn(|d| {
                    let r = rng.next() as u16;
                    let sign = ((d & 1) as u16) << 15;
                    match kind {
                        "random" => (r & 0x8fff) | 0x3000,
                        "cluster" => center[d] + (r & 31),
                        "ties" => sign | 0x3c00,
                        "needle" if i == needle => sign | 0x4800,
                        "edge" if i % 521 == 0 => r,
                        "edge" => [0, 1, 0x8001, 0x7bff, 0xfbff, 0x8000][r as usize % 6],
                        // Four contiguous high-alignment regions amid distractors.
                        _ if (i / BLOCK) % (n / BLOCK / 4).max(1) == 2 => {
                            sign | 0x3c00 | (r & 1023)
                        }
                        _ => (r & 0x83ff) | 0x3800,
                    }
                })
            })
            .collect()
    }

    fn queries(n: usize, kind: &str, rng: &mut Rng) -> Vec<Heads> {
        (0..n)
            .map(|_| {
                std::array::from_fn(|_| {
                    std::array::from_fn(|d| {
                        let x = rng.next() as f32 / u32::MAX as f32;
                        match kind {
                            "random" | "cluster" => x * 2. - 1.,
                            "edge" => -x,
                            _ if d % 2 == 0 => x,
                            _ => -x,
                        }
                    })
                })
            })
            .collect()
    }

    fn compare(index: &ExactPrefix, branches: &[Branch]) -> u64 {
        let mut exhaustive = QsaSharedIndexScan::default();
        let mut pruned = QsaSharedIndexScan::default();
        exhaustive.scan(index.keys, branches).unwrap();
        let traffic = index.scan(&mut pruned, branches).unwrap();
        for b in 0..branches.len() {
            let bits = |scan: &QsaSharedIndexScan| {
                scan.selected(b)
                    .unwrap()
                    .iter()
                    .map(|p| (p.id, p.score.to_bits()))
                    .collect::<Vec<_>>()
            };
            assert_eq!(bits(&exhaustive), bits(&pruned));
        }
        traffic.shared_bytes
    }

    #[test]
    fn every_half_encoding_is_enclosed_or_fails_open() {
        for first in (0..=u16::MAX).step_by(D) {
            let row = std::array::from_fn(|i| first + i as u16);
            let keys = [[0; D], row, [0x8000; D]];
            let block = Envelope::build(&keys);
            if row.iter().any(|x| x & 0x7fff >= 0x7c00) {
                assert_eq!(block.upper(&[[0.; D]; HEADS]), f32::INFINITY);
            } else {
                assert_eq!(block.state, 1);
                for (d, x) in row.map(crate::ffi::f16_to_f32).into_iter().enumerate() {
                    assert_eq!(block.lo[d], x.min(0.));
                    assert_eq!(block.hi[d], x.max(0.));
                }
            }
        }
    }

    #[test]
    fn graph_cached_winners_and_rewrites() {
        let mut rng = Rng(531);
        let mut keys = fixture(16 * BLOCK, "peaked", &mut rng);
        let q = queries(GRAPH_SLOTS, "peaked", &mut rng);
        let mut blocks: Vec<_> = (0..16)
            .map(|_| Envelope {
                lo: [0.; D],
                hi: [0.; D],
                state: 0,
            })
            .collect();
        let half = [[0x3c00u16; D]; HEADS];
        for (n, rounded) in [(1, false), (4, true), (GRAPH_SLOTS, false)] {
            let mut out = vec![vec![0.; keys.len()]; n];
            let ptrs: Vec<_> = out.iter_mut().map(|row| row.as_mut_ptr()).collect();
            let queries: Vec<_> = q[..n]
                .iter()
                .map(|h| {
                    if rounded {
                        half.as_ptr().cast()
                    } else {
                        h.as_ptr().cast()
                    }
                })
                .collect();
            let branches: Vec<_> = q[..n]
                .iter()
                .map(|h| Branch {
                    query: if rounded {
                        Query::F16(&half)
                    } else {
                        Query::F32(h)
                    },
                    top_k: 64,
                    suffix: &[],
                })
                .collect();
            let mut reference = QsaSharedIndexScan::default();
            for step in 0..3 {
                if step == 2 {
                    keys[n] = [0x5000; D];
                    blocks[0].state = 0;
                }
                // SAFETY: the worker exclusively owns all blocks and the n
                // disjoint output rows. Query and key storage lives through the call.
                assert!(unsafe {
                    fg_qsa_shared_scores(
                        keys.as_ptr(),
                        keys.len(),
                        queries.as_ptr(),
                        rounded,
                        ptrs.as_ptr(),
                        n,
                        blocks.as_mut_ptr(),
                        64,
                    )
                });
                for (b, row) in out.iter().enumerate() {
                    reference.scan(&keys, &branches[b..=b]).unwrap();
                    let mut want = vec![f32::NEG_INFINITY.to_bits(); keys.len()];
                    for p in reference.selected(0).unwrap() {
                        want[p.id as usize] = p.score.to_bits();
                    }
                    assert!(row.iter().zip(want).all(|(x, y)| x.to_bits() == y));
                }
            }
        }
    }

    #[test]
    fn extremes_ties_and_partial_blocks() {
        let mut rng = Rng(721);
        for kind in ["edge", "ties", "random", "cluster", "needle"] {
            let keys = fixture(4099, kind, &mut rng);
            let index = ExactPrefix::new(&keys).unwrap();
            let q = queries(1, kind, &mut rng);
            let half = keys[..HEADS].try_into().unwrap();
            let branch = Branch {
                query: Query::F32(&q[0]),
                top_k: 64,
                suffix: &[],
            };
            let read = compare(&index, &[branch]);
            if kind == "ties" {
                assert_eq!(read, std::mem::size_of_val(&keys[..]) as u64);
            }
            if kind == "needle" {
                assert!(read < (keys.len() * 256 / 2) as u64);
            }
            compare(
                &index,
                &[
                    branch,
                    Branch {
                        query: Query::F16(half),
                        top_k: 512,
                        suffix: &keys[..7],
                    },
                ],
            );
            for x in [
                f32::MAX,
                f32::MIN,
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::from_bits(1),
                -0.,
                f32::from_bits(227 << 23),
            ] {
                let mut bad = q[0];
                bad[2][7] = x;
                compare(
                    &index,
                    &[Branch {
                        query: Query::F32(&bad),
                        ..branch
                    }],
                );
            }
        }
    }

    #[test]
    #[ignore = "10,240 exhaustive long-context queries, run optimized"]
    fn certification() {
        std::thread::scope(|scope| {
            for worker in 0..16 {
                scope.spawn(move || {
                    let mut rng = Rng(121 + worker);
                    for kind in ["random", "cluster", "needle", "peaked", "edge", "ties"] {
                        for (n, count) in [
                            (16384, 72),
                            (65536, 24),
                            (
                                262144,
                                if kind == "needle" || kind == "cluster" {
                                    16
                                } else {
                                    8
                                },
                            ),
                        ] {
                            let keys = fixture(n, kind, &mut rng);
                            let index = ExactPrefix::new(&keys).unwrap();
                            let mut left = count;
                            while left > 0 {
                                let b = [1, 2, 4, 8][rng.next() as usize % 4].min(left);
                                let q = queries(b, kind, &mut rng);
                                let branches: Vec<_> = q
                                    .iter()
                                    .map(|query| {
                                        let i = rng.next() as usize % (n - 16);
                                        let query = if rng.next() % 5 == 0 {
                                            Query::F16(keys[i..i + 4].try_into().unwrap())
                                        } else {
                                            Query::F32(query)
                                        };
                                        Branch {
                                            query,
                                            top_k: 64 << (rng.next() % 4),
                                            suffix: &keys[i..i + (rng.next() % 16) as usize],
                                        }
                                    })
                                    .collect();
                                compare(&index, &branches);
                                left -= b;
                            }
                        }
                    }
                });
            }
        });
    }

    #[test]
    #[ignore = "wall clock microbenchmark, run optimized with --nocapture"]
    fn benchmark() {
        let mut rng = Rng(12345);
        for n in [16384, 65536, 262144] {
            for kind in ["peaked", "cluster", "random"] {
                let keys = fixture(n, kind, &mut rng);
                let start = Instant::now();
                let index = ExactPrefix::new(&keys).unwrap();
                let build = start.elapsed().as_secs_f64() * 1000.;
                for b in [1, 4] {
                    let q = queries(b, kind, &mut rng);
                    let branches: Vec<_> = q
                        .iter()
                        .map(|query| Branch {
                            query: Query::F32(query),
                            top_k: 512,
                            suffix: &[],
                        })
                        .collect();
                    let bytes = compare(&index, &branches);
                    let mut scan = QsaSharedIndexScan::default();
                    let mut time = |indexed| {
                        let mut times = Vec::new();
                        for _ in 0..if cfg!(target_arch = "aarch64") { 3 } else { 7 } {
                            let start = Instant::now();
                            if indexed {
                                index.scan(&mut scan, &branches).unwrap();
                            } else {
                                scan.scan(&keys, &branches).unwrap();
                            }
                            std::hint::black_box(&scan);
                            times.push(start.elapsed().as_secs_f64() * 1000.);
                        }
                        times.sort_by(f64::total_cmp);
                        times[times.len() / 2]
                    };
                    let baseline = time(false);
                    let actual = time(true);
                    let skipped = 100. - 100. * bytes as f64 / (n * 256) as f64;
                    eprintln!(
                        "{}K {kind} B={b} build={build:.2}ms skipped={skipped:.2}% {baseline:.3}->{actual:.3}ms {:.2}x",
                        n/256, baseline/actual
                    );
                }
            }
        }
    }
}
