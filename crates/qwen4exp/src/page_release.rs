//! Exact prefix selection and asynchronous paging for a whole visible scan.
//! Never call on a graph worker's local stripe. The context, prefix epoch,
//! layer and DMA generation are scoped borrows, not reusable ticket numbers.
//! No queue or outstanding read can escape to a rewind, copy or later layer.
use super::*;
use crate::qsa_shared_scan::{
    qsa_exact_prune::ExactPrefix, Branch, QsaSharedIndexScan, Traffic, MAX_BRANCHES, MAX_K,
};
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{sync_channel, Receiver};
use std::time::Duration;

/// The caller can reduce the credit limit under pressure (zero disables
/// prefetch) and subtract service slack from its next expert deadline.
#[derive(Clone, Copy)]
pub struct PageAdmission {
    pub credits: usize,
    pub latest_start: Option<Instant>,
}

impl PageAdmission {
    fn allowed(self) -> bool {
        self.credits != 0 && self.latest_start.is_none_or(|t| Instant::now() < t)
    }
}

#[derive(Debug)]
pub struct PageRelease {
    pub traffic: Traffic,
    /// Resident bounds for this immutable prefix.
    pub directory_bytes: usize,
    /// Exclusive cumulative row ends in the caller's K and V buffers.
    pub lane_ends: Vec<usize>,
    pub staged_pages: usize,
    /// Pages in read batches completed before selection returned.
    pub completed_early: usize,
    /// Wall time inside pager reads concurrent with selection, including
    /// submission and completion processing. Not a device service counter.
    pub overlap: Duration,
    pub scan_time: Duration,
}

#[derive(Default)]
struct Staged {
    pages: Vec<(u32, usize)>,
    batches: Vec<(Instant, Instant, usize)>,
}

impl QsaKvPager {
    /// Select and gather the shared portion of each lane in ascending ID
    /// order, concatenated by lane. Pass all visible private competitors as
    /// suffixes. Their selected IDs remain in scan.selected(lane) and their
    /// KV (and any incomplete tail) stays with the caller. Reserve four
    /// output rows per requested pool. No lossy or fast acceptance path.
    #[expect(clippy::too_many_arguments)]
    pub fn gather_certified(
        &mut self,
        layer: usize,
        prefix: &ExactPrefix<'_>,
        scan: &mut QsaSharedIndexScan,
        branches: &[Branch<'_>],
        admission: PageAdmission,
        k_out: &mut [u8],
        v_out: &mut [u8],
    ) -> io::Result<PageRelease> {
        let invalid = || io::Error::new(io::ErrorKind::InvalidInput, "invalid certified gather");
        let count = prefix.pool_count();
        if layer >= self.cfg.n_layers
            || count > self.cfg.n_ctx / QWEN4_KPOOL
            || !(1..=MAX_BRANCHES).contains(&branches.len())
            || branches.iter().any(|b| !(1..=MAX_K).contains(&b.top_k))
        {
            return Err(invalid());
        }
        let limit = branches.iter().map(|b| b.top_k).sum::<usize>();
        let rows = limit * QWEN4_KPOOL;
        if rows > k_out.len() / self.cfg.k_row_bytes || rows > v_out.len() / self.cfg.v_row_bytes {
            return Err(invalid());
        }
        let start = Instant::now();
        let (traffic, mut staged, done) = if admission.allowed()
            && count != 0
            && self.cfg.tokens_per_page == QWEN4_KPOOL
            && self.page_bytes == PAGE_ALIGN
        {
            // At most sum(k) distinct tickets, even with repeated publications.
            // A full queue falls back to canonical demand without stalling scan.
            let (tx, rx) = sync_channel(64);
            let scanning = AtomicBool::new(true);
            std::thread::scope(|scope| -> io::Result<_> {
                let Ok(worker) = std::thread::Builder::new()
                    .stack_size(256 << 10)
                    .spawn_scoped(scope, || self.stage_pages(layer, admission, rx, &scanning))
                else {
                    return Ok((
                        prefix.scan(scan, branches).map_err(|_| invalid())?,
                        Staged::default(),
                        Instant::now(),
                    ));
                };
                let mut sent = std::collections::HashSet::with_capacity(limit);
                let traffic = prefix.scan_releasing(scan, branches, &mut |_, winners| {
                    let mut ids: Vec<_> = winners
                        .iter()
                        .map(|p| p.id)
                        .filter(|&id| (id as usize) < count && sent.insert(id))
                        .collect();
                    if !ids.is_empty() {
                        ids.sort_unstable();
                        let _ = tx.try_send(ids);
                    }
                });
                // Once the scan finishes, leave queued work to the larger
                // demand gather. Only drain reads already in progress.
                scanning.store(false, Ordering::Release);
                let done = Instant::now();
                drop(tx);
                let staged = worker
                    .join()
                    .map_err(|_| io::Error::other("page worker panicked"))??;
                Ok((traffic.map_err(|_| invalid())?, staged, done))
            })?
        } else {
            (
                prefix.scan(scan, branches).map_err(|_| invalid())?,
                Staged::default(),
                Instant::now(),
            )
        };

        let mut positions = Vec::with_capacity(rows);
        let mut lane_ends = Vec::with_capacity(branches.len());
        for lane in 0..branches.len() {
            for pool in scan.selected(lane).unwrap() {
                if pool.id as usize >= count {
                    break;
                }
                // ExactPrefix caps count at 2^20, so row indices fit u32.
                let first = pool.id * QWEN4_KPOOL as u32;
                positions.extend(first..first + QWEN4_KPOOL as u32);
            }
            lane_ends.push(positions.len());
        }
        staged.pages.sort_unstable();
        self.gather_staged(layer, &positions, k_out, v_out, &staged.pages)?;
        let mut completed_early = 0;
        let mut overlap = Duration::ZERO;
        for (begin, end, pages) in staged.batches {
            overlap += end.min(done).saturating_duration_since(begin);
            if end <= done {
                completed_early += pages;
            }
        }
        Ok(PageRelease {
            directory_bytes: prefix.directory_bytes(),
            traffic,
            lane_ends,
            staged_pages: staged.pages.len(),
            completed_early,
            overlap,
            scan_time: done - start,
        })
    }

    fn stage_pages(
        &mut self,
        layer: usize,
        admission: PageAdmission,
        rx: Receiver<Vec<u32>>,
        scanning: &AtomicBool,
    ) -> io::Result<Staged> {
        let mut staged = Staged::default();
        // Reserve at least 16 of 64 credits. Each sector costs at most one
        // SQE. Do not overwrite a completed DMA slot until canonical scatter.
        let depth = admission.credits.min(48);
        for ids in rx {
            for group in ids.chunks(depth) {
                let first = staged.pages.len();
                if first == self.dma_batch_pages
                    || !admission.allowed()
                    || !scanning.load(Ordering::Acquire)
                {
                    return Ok(staged);
                }
                self.scratch_unique_pages.clear();
                for &id in group {
                    if self.on_disk.contains(layer, id)
                        && self.cache.lookup(pack_key(layer, id)).is_none()
                    {
                        self.scratch_unique_pages.push(id);
                        if first + self.scratch_unique_pages.len() == self.dma_batch_pages {
                            break;
                        }
                    }
                }
                let n = self.scratch_unique_pages.len();
                if n != 0 {
                    let begin = Instant::now();
                    self.read_batch_into_dma(layer, 0, n, first)?;
                    staged.batches.push((begin, Instant::now(), n));
                    staged
                        .pages
                        .extend(self.scratch_unique_pages.iter().copied().zip(first..));
                }
            }
        }
        Ok(staged)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qsa_shared_scan::{PoolKey, Query};

    const KB: usize = QWEN4_K_ROW_Q8_0;
    const VB: usize = QWEN4_V_ROW_Q4_0;
    const OPEN: PageAdmission = PageAdmission {
        credits: 48,
        latest_start: None,
    };

    fn pager(tokens: usize, dma: usize, ring: bool) -> QsaKvPager {
        let mut cfg = QsaKvPagerConfig::qwen4_35b(tokens, true);
        cfg.n_layers = 1;
        cfg.max_cached_pages = Some(2);
        cfg.dma_batch_pages = dma;
        cfg.use_io_uring = ring;
        cfg.page_dir = Some(std::env::temp_dir());
        QsaKvPager::open(cfg).unwrap()
    }

    #[test]
    fn partial_dma_and_deadline_fallback() {
        for ring in [false, true] {
            let mut p = pager(128, 3, ring);
            let positions: Vec<u32> = (0..32).collect();
            let k: Vec<_> = (0..32 * KB).map(|i| (i / KB) as u8).collect();
            let v: Vec<_> = (0..32 * VB).map(|i| (i / VB) as u8).collect();
            p.write_rows(0, &positions, &k, &v).unwrap();
            p.flush_and_drop_cache().unwrap();
            let stage = |p: &mut QsaKvPager, admission, active| {
                let (tx, rx) = sync_channel(2);
                tx.send(vec![5, 6]).unwrap();
                tx.send(vec![0, 1, 2]).unwrap();
                drop(tx);
                p.stage_pages(0, admission, rx, &AtomicBool::new(active))
                    .unwrap()
            };
            assert!(stage(&mut p, OPEN, false).pages.is_empty());
            assert!(stage(
                &mut p,
                PageAdmission {
                    latest_start: Some(Instant::now()),
                    ..OPEN
                },
                true
            )
            .pages
            .is_empty());
            let mut staged = stage(&mut p, OPEN, true);
            assert_eq!(staged.pages, [(5, 0), (6, 1), (0, 2)]);
            staged.pages.sort_unstable();
            let mut actual_k = vec![0; k.len()];
            let mut actual_v = vec![0; v.len()];
            p.gather_staged(0, &positions, &mut actual_k, &mut actual_v, &staged.pages)
                .unwrap();
            assert_eq!(p.stats().nvme_pages_read, 8);
            assert!(actual_k == k && actual_v == v);
        }
    }

    #[test]
    fn shared_dirty_private_rewind_and_short_read() {
        for ring in [false, true] {
            let mut p = pager(4096, 3, ring);
            let keys = vec![[0x3c00; 128]; 1024];
            let prefix = ExactPrefix::from_completed(keys.iter().copied()).unwrap();
            let branch = Branch {
                query: Query::F16(&[[0x3c00; 128]; 4]),
                suffix: &[[0x4000; 128]],
                top_k: 9,
            };
            let mut scan = QsaSharedIndexScan::default();
            let mut k = vec![0; 72 * KB];
            let mut v = vec![0; 72 * VB];
            p.write_rows(
                0,
                &(0..32).collect::<Vec<_>>(),
                &vec![1; 32 * KB],
                &vec![2; 32 * VB],
            )
            .unwrap();
            p.flush_and_drop_cache().unwrap();
            p.write_rows(0, &[0, 1, 2, 3], &vec![3; 4 * KB], &vec![4; 4 * VB])
                .unwrap();
            let before = p.stats().nvme_pages_read;
            let r = p
                .gather_certified(0, &prefix, &mut scan, &[branch; 2], OPEN, &mut k, &mut v)
                .unwrap();
            assert_eq!(r.lane_ends, [32, 64]);
            assert!(r.staged_pages <= 3);
            assert_eq!(p.stats().nvme_pages_read - before, 7);
            for i in 0..64 {
                let dirty = i % 32 < 4;
                assert!(k[i * KB..(i + 1) * KB]
                    .iter()
                    .all(|&x| x == if dirty { 3 } else { 1 }));
                assert!(v[i * VB..(i + 1) * VB]
                    .iter()
                    .all(|&x| x == if dirty { 4 } else { 2 }));
            }
            p.truncate_to(5).unwrap();
            p.flush_and_drop_cache().unwrap();
            for admission in [
                OPEN,
                PageAdmission { credits: 0, ..OPEN },
                PageAdmission {
                    latest_start: Some(Instant::now()),
                    ..OPEN
                },
            ] {
                let r = p
                    .gather_certified(0, &prefix, &mut scan, &[branch], admission, &mut k, &mut v)
                    .unwrap();
                assert!(r.staged_pages <= if admission.allowed() { 2 } else { 0 });
                assert_eq!(k[4 * KB], 1);
                assert!(k[5 * KB..32 * KB].iter().all(|&x| x == 0));
                p.flush_and_drop_cache().unwrap();
            }
            p.file.truncate_bytes(PAGE_ALIGN as u64).unwrap();
            assert_eq!(
                p.gather_certified(0, &prefix, &mut scan, &[branch], OPEN, &mut k, &mut v)
                    .unwrap_err()
                    .kind(),
                io::ErrorKind::UnexpectedEof
            );
            assert!(p.cache.lookup(pack_key(0, 1)).is_none());
        }
    }

    // Fill every sector, including distractors, with a valid Q8_0/Q4_0
    // payload. Bulk writes keep fixture construction out of the timings.
    #[expect(clippy::chunks_exact_to_as_chunks)]
    fn fill(p: &mut QsaKvPager) {
        let mut buf = AlignedBuf::new(256 * PAGE_ALIGN).unwrap();
        let mut x = 123456789u32;
        for first in (0..p.cfg.n_ctx / 4).step_by(256) {
            for (i, page) in buf.as_mut_slice().chunks_exact_mut(PAGE_ALIGN).enumerate() {
                let (k, v) = page.split_at_mut(4 * KB);
                for block in k
                    .chunks_exact_mut(34)
                    .chain(v[..4 * VB].chunks_exact_mut(18))
                {
                    block[..2].copy_from_slice(&0x2000u16.to_le_bytes());
                    for part in block[2..].chunks_exact_mut(4) {
                        x ^= x << 13;
                        x ^= x >> 17;
                        x ^= x << 5;
                        part.copy_from_slice(&x.to_le_bytes());
                    }
                }
                p.on_disk.set(0, (first + i) as u32);
            }
            pwrite_all(p.file.fd, buf.ptr, buf.len, (first * PAGE_ALIGN) as u64).unwrap();
        }
        p.active_tokens = p.cfg.n_ctx;
        p.nvme_file_bytes = (p.cfg.n_ctx / 4 * PAGE_ALIGN) as u64;
    }

    // Scalar grouped-query attention oracle, 16 heads over two KV heads.
    #[expect(clippy::chunks_exact_to_as_chunks)]
    fn attention(k: &[u8], v: &[u8]) -> Vec<u32> {
        let scale = |b: &[u8]| crate::ffi::f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let mut bits = Vec::new();
        for h in 0..16 {
            let mut logits = Vec::new();
            for row in k.chunks_exact(KB) {
                let mut dot = 0.;
                for (i, block) in row[h / 8 * 272..].chunks_exact(34).take(8).enumerate() {
                    for (j, &q) in block[2..].iter().enumerate() {
                        let query = ((h * 5 + i * 32 + j) % 31) as f32 / 16. - 1.;
                        dot += query * (q as i8 as f32 * scale(block));
                    }
                }
                logits.push(dot / 16.);
            }
            bits.extend(logits.iter().map(|x| x.to_bits()));
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut out = [0f32; 256];
            let mut sum = 0.;
            for (logit, row) in logits.iter().zip(v.chunks_exact(VB)) {
                let weight = (logit - max).exp();
                sum += weight;
                for (i, block) in row[h / 8 * 144..].chunks_exact(18).take(8).enumerate() {
                    for j in 0..32 {
                        let q = (block[2 + j % 16] >> (4 * (j / 16))) & 15;
                        out[i * 32 + j] += weight * (q as f32 - 8.) * scale(block);
                    }
                }
            }
            bits.extend(out.map(|x| (x / sum).to_bits()));
        }
        bits
    }

    // Two distinct winner sets repeated across lanes, with a private
    // winner displacing the last prefix pool. Check cold union traffic even
    // when the union is larger than both the DMA and Clock capacities.
    #[expect(clippy::needless_range_loop)]
    fn fork_union(p: &mut QsaKvPager) {
        let mut keys = vec![[0; 128]; p.cfg.n_ctx / 4];
        for (i, row) in keys.iter_mut().take(1024).enumerate() {
            row[i / 512] = 0x3c00;
        }
        let prefix = ExactPrefix::from_completed(keys.iter().copied()).unwrap();
        let q = [0, 1].map(|i| {
            let mut row = [0; 128];
            row[i] = 0x3c00;
            [row; 4]
        });
        let branches: Vec<_> = (0..16)
            .map(|b| Branch {
                query: Query::F16(&q[b % 2]),
                suffix: &[[0x4000; 128]],
                top_k: 512,
            })
            .collect();
        let mut reference = QsaSharedIndexScan::default();
        reference.scan(&keys, &branches[..2]).unwrap();
        let pos: Vec<_> = (0..2)
            .flat_map(|b| reference.selected(b).unwrap())
            .filter(|x| (x.id as usize) < keys.len())
            .flat_map(|x| x.id * 4..x.id * 4 + 4)
            .collect();
        let mut k = vec![0; pos.len() * KB];
        let mut v = vec![0; pos.len() * VB];
        p.gather_selected_positions(0, &pos, &mut k, &mut v)
            .unwrap();
        for n in [8, 16] {
            p.flush_and_drop_cache().unwrap();
            let before = p.stats().nvme_pages_read;
            let mut scan = QsaSharedIndexScan::default();
            let mut actual_k = vec![0; n * 2048 * KB];
            let mut actual_v = vec![0; n * 2048 * VB];
            let result = p
                .gather_certified(
                    0,
                    &prefix,
                    &mut scan,
                    &branches[..n],
                    OPEN,
                    &mut actual_k,
                    &mut actual_v,
                )
                .unwrap();
            assert_eq!(p.stats().nvme_pages_read - before, 1022);
            for b in 0..n {
                assert_eq!(result.lane_ends[b], (b + 1) * 2044);
                assert_eq!(scan.selected(b), reference.selected(b % 2));
            }
            for (out, want) in [(&actual_k, &k), (&actual_v, &v)] {
                assert!(out
                    .chunks_exact(want.len())
                    .take(n / 2)
                    .all(|chunk| chunk == want));
            }
            eprintln!(
                "T5-C fork lanes={n} cold_union=1022 staged={} bytes={} saved_vs_independent={}",
                result.staged_pages,
                1022 * PAGE_ALIGN,
                (n - 2) * 511 * PAGE_ALIGN
            );
        }
    }

    #[test]
    #[ignore = "writes up to 1 GiB on TMPDIR, run optimized on SSD"]
    fn filled_context_overlap() {
        for tokens in [65536, 262144, 1048576] {
            let mut p = pager(tokens, 512, true);
            assert!(
                !is_ram_backed_fs(p.backing_dir()),
                "set TMPDIR to an SSD directory"
            );
            fill(&mut p);
            // 128 unambiguous high scores, 384 medium scores. Alternating
            // half-rows have loose corner bounds but lose on exact score.
            let stride = tokens / 4 / 512;
            let keys: Vec<PoolKey> = (0..tokens / 4)
                .map(|i| {
                    if i % stride == 0 {
                        [if i / stride < 128 { 0x4400 } else { 0x3e00 }; 128]
                    } else {
                        std::array::from_fn(|j| if j / 64 == i % 2 { 0x4000 } else { 0 })
                    }
                })
                .collect();
            let prefix = ExactPrefix::from_completed(keys.iter().copied()).unwrap();
            let branches = [Branch {
                query: Query::F32(&[[1.; 128]; 4]),
                suffix: &[],
                top_k: 512,
            }];
            let mut reference = QsaSharedIndexScan::default();
            let mut scan = QsaSharedIndexScan::default();
            let mut k = vec![0; 2048 * KB];
            let mut v = vec![0; 2048 * VB];
            let mut rk = k.clone();
            let mut rv = v.clone();
            let start = Instant::now();
            reference.scan(&keys, &branches).unwrap();
            let pos: Vec<_> = reference
                .selected(0)
                .unwrap()
                .iter()
                .flat_map(|x| x.id * 4..x.id * 4 + 4)
                .collect();
            p.gather_selected_positions(0, &pos, &mut rk, &mut rv)
                .unwrap();
            let exhaustive = start.elapsed();
            assert_eq!(p.stats().nvme_bytes_read, 512 * 4096);
            let expected = attention(&rk, &rv);
            for credits in [0, 48] {
                p.flush_and_drop_cache().unwrap();
                let before = p.stats();
                let start = Instant::now();
                let r = p
                    .gather_certified(
                        0,
                        &prefix,
                        &mut scan,
                        &branches,
                        PageAdmission { credits, ..OPEN },
                        &mut k,
                        &mut v,
                    )
                    .unwrap();
                let elapsed = start.elapsed();
                let bits = |s: &QsaSharedIndexScan| {
                    s.selected(0)
                        .unwrap()
                        .iter()
                        .map(|x| (x.id, x.score.to_bits()))
                        .collect::<Vec<_>>()
                };
                assert_eq!(bits(&scan), bits(&reference));
                assert!(k == rk && v == rv);
                assert_eq!(attention(&k, &v), expected);
                let stats = p.stats();
                let bytes = stats.nvme_bytes_read - before.nvme_bytes_read;
                assert_eq!(bytes, 512 * 4096);
                eprintln!(
                    "T5-C {}",
                    serde_json::json!({
                        "tokens": tokens, "credits": credits, "bytes": bytes,
                        "direct": p.is_direct_io(), "ring": p.has_io_uring(),
                        "fixed_ops": stats.uring_read_fixed_ops - before.uring_read_fixed_ops,
                        "exhaustive_ns": exhaustive.as_nanos(), "total_ns": elapsed.as_nanos(),
                        "scan_ns": r.scan_time.as_nanos(), "overlap_ns": r.overlap.as_nanos(),
                        "staged": r.staged_pages, "completed_early": r.completed_early,
                        "index_bytes": r.traffic.shared_bytes, "attention_ulp": 0, "logit_ulp": 0
                    })
                );
                if credits != 0 {
                    assert!(r.overlap > Duration::ZERO);
                    assert!(r.staged_pages > 0);
                }
            }
            drop(prefix);
            drop(keys);
            fork_union(&mut p);
        }
    }
}
