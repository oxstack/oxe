//! Async `O_DIRECT` + `io_uring` + bounded Clock row-cache loader for `per_layer_token_embd.weight`.
//!
//! Why a row cache instead of a 4 KiB page cache:
//! `per_layer_token_embd.weight` is ~11.5 GiB (Qwen4-35B: `IQ4_NL [128, 160_003_584]`, 72 B/row)
//! or ~28.8 GiB (Flash: `IQ4_NL [160, 320_001_536]`, 90 B/row), addressed by pseudo-random n-gram
//! hashes across 16 heads. Two hot n-grams almost never share a 4 KiB page, so a 64 MiB page cache
//! holds only 16K n-grams, whereas a 64 MiB row cache holds ~690K hot n-grams (~42x more) while
//! still deduplicating and sorting all missed 4 KiB pages into a QD=128 `O_DIRECT` `io_uring` batch
//! using only a 512 KiB aligned DMA ring (zero OS page-cache pollution).
//!
//! Execution overlaps with Layer 0:
//! 1. `FG_PLE_LAUNCH` (graph start, before Layer 0) copies `ple_rows` and wakes the background I/O
//!    worker in a few microseconds.
//! 2. While Layer 0 computes, the worker probes the row cache, deduplicates misses and 4 KiB pages,
//!    sorts missed pages by file offset, and pumps `io_uring` `O_DIRECT` reads at QD=128.
//! 3. `FG_PLE_WAIT` (Layer 1, right before `build_ple`) awaits completion (lock-free atomic load
//!    when I/O finished during Layer 0) and hands the contiguous raw quantized rows to all graph
//!    threads for parallel `ggml_get_type_traits(type)->to_float` dequantization.

mod snapshot;
use crate::uring::{open_direct, Arena, Ring};
use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

const PAGE_SIZE: u64 = 4096;
const PAGE_USIZE: usize = 4096;
const DMA_QD: usize = 128;
const RING_ENTRIES: u32 = 256;
const EMPTY_SLOT: u32 = u32::MAX;
/// Max rows eligible for the inline decode/verify cache-hit fast path (`T = 1..=16` × 16 PLE heads).
/// Larger batches (prefill) always go to the background worker so `O_DIRECT` `io_uring` overlaps Layer 0.
const INLINE_HIT_MAX_ROWS: usize = 256;

/// Default row-cache memory budget (64 MiB; override via `OXE_PLE_CACHE_MB`).
pub const DEFAULT_CACHE_BYTES: usize = 64 << 20;

/// C phase enum matching `FG_PLE_LAUNCH` / `FG_PLE_WAIT` in `flash_graph.h`.
pub const FG_PLE_LAUNCH: c_int = 0;
pub const FG_PLE_WAIT: c_int = 1;

/// C callback signature matching `fg_ple_io_fn` in `flash_graph.h`.
pub type PleIoFn = unsafe extern "C" fn(
    phase: c_int,
    rows: *const i32,
    n_rows: i64,
    raw_out: *mut *const u8,
    ith: c_int,
    nth: c_int,
    ud: *mut c_void,
) -> c_int;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PleStats {
    pub lookups: u64,
    pub hits: u64,
    pub unique_misses: u64,
    pub pages_read: u64,
    pub inline_batches: u64,
    pub worker_wakeups: u64,
    pub cache_cap_rows: usize,
    pub cache_bytes: usize,
}

#[inline]
fn hash_u32(mut x: u32, mask: usize) -> usize {
    x ^= x >> 16;
    x = x.wrapping_mul(0x85eb_ca6b);
    x ^= x >> 13;
    x = x.wrapping_mul(0xc2b2_ae35);
    x ^= x >> 16;
    (x as usize) & mask
}

/// Fixed-memory Clock row cache backed by an open-addressed hash table with backward-shift deletion
/// (Knuth Algorithm R — zero tombstones, zero per-lookup allocations).
pub(crate) struct RowCache {
    row_bytes: usize,
    cap: usize,
    mask: usize,
    hand: usize,
    data: Vec<u8>,
    owner: Vec<u32>,
    refb: Vec<u8>,
    buckets: Vec<u32>,
}

impl RowCache {
    pub(crate) fn new(row_bytes: usize, cache_bytes: usize) -> Self {
        assert!(row_bytes > 0);
        if cache_bytes == 0 {
            return Self {
                row_bytes,
                cap: 0,
                mask: 0,
                hand: 0,
                data: Vec::new(),
                owner: Vec::new(),
                refb: Vec::new(),
                buckets: Vec::new(),
            };
        }
        let per_slot = row_bytes + 5; // row_bytes data + 4B owner + 1B refb
        let mut cap = (cache_bytes / (per_slot + 8)).max(16);
        let mut buckets_len = (cap * 2).max(32).next_power_of_two();
        while cap > 16 && cap * per_slot + buckets_len * 4 > cache_bytes {
            cap = (cap * 7) / 8;
            buckets_len = (cap * 3 / 2).max(32).next_power_of_two();
        }
        // Guarantee load factor <= 0.75 so probing stays fast and always terminates.
        cap = cap.min((buckets_len * 3) / 4).max(1);
        Self {
            row_bytes,
            cap,
            mask: buckets_len - 1,
            hand: 0,
            data: vec![0u8; cap * row_bytes],
            owner: vec![EMPTY_SLOT; cap],
            refb: vec![0u8; cap],
            buckets: vec![EMPTY_SLOT; buckets_len],
        }
    }

    pub(crate) fn capacity(&self) -> usize {
        self.cap
    }

    pub(crate) fn approx_bytes(&self) -> usize {
        self.data.len() + self.owner.len() * 4 + self.refb.len() + self.buckets.len() * 4
    }

    #[inline]
    pub(crate) fn get(&mut self, row_id: u32) -> Option<&[u8]> {
        if self.cap == 0 {
            return None;
        }
        let mut pos = hash_u32(row_id, self.mask);
        loop {
            let slot = self.buckets[pos];
            if slot == EMPTY_SLOT {
                return None;
            }
            let s = slot as usize;
            if self.owner[s] == row_id {
                self.refb[s] = 1;
                let off = s * self.row_bytes;
                return Some(&self.data[off..off + self.row_bytes]);
            }
            pos = (pos + 1) & self.mask;
        }
    }

    fn remove_bucket(&mut self, row_id: u32) {
        let mask = self.mask;
        let mut pos = hash_u32(row_id, mask);
        loop {
            let slot = self.buckets[pos];
            debug_assert_ne!(slot, EMPTY_SLOT, "evicting key missing from bucket table");
            if slot == EMPTY_SLOT {
                return;
            }
            if self.owner[slot as usize] == row_id {
                break;
            }
            pos = (pos + 1) & mask;
        }
        // Backward-shift deletion (Knuth Vol. 3, 6.4 Algorithm R).
        let mut hole = pos;
        let mut scan = (hole + 1) & mask;
        loop {
            let s = self.buckets[scan];
            if s == EMPTY_SLOT {
                self.buckets[hole] = EMPTY_SLOT;
                return;
            }
            let ideal = hash_u32(self.owner[s as usize], mask);
            if hole.wrapping_sub(ideal) & mask < scan.wrapping_sub(ideal) & mask {
                self.buckets[hole] = s;
                hole = scan;
            }
            scan = (scan + 1) & mask;
        }
    }

    pub(crate) fn insert(&mut self, row_id: u32, row_data: &[u8]) {
        debug_assert_eq!(row_data.len(), self.row_bytes);
        if self.cap == 0 {
            return;
        }
        // Check if already present (update in place).
        let mut pos = hash_u32(row_id, self.mask);
        loop {
            let slot = self.buckets[pos];
            if slot == EMPTY_SLOT {
                break;
            }
            let s = slot as usize;
            if self.owner[s] == row_id {
                self.refb[s] = 1;
                let off = s * self.row_bytes;
                self.data[off..off + self.row_bytes].copy_from_slice(row_data);
                return;
            }
            pos = (pos + 1) & self.mask;
        }
        // Clock eviction.
        let victim = loop {
            let h = self.hand;
            self.hand = if h + 1 == self.cap { 0 } else { h + 1 };
            if self.refb[h] != 0 {
                self.refb[h] = 0;
            } else {
                break h;
            }
        };
        let old = self.owner[victim];
        if old != EMPTY_SLOT {
            self.remove_bucket(old);
        }
        self.owner[victim] = row_id;
        self.refb[victim] = 1;
        let off = victim * self.row_bytes;
        self.data[off..off + self.row_bytes].copy_from_slice(row_data);
        let mut ins = hash_u32(row_id, self.mask);
        while self.buckets[ins] != EMPTY_SLOT {
            ins = (ins + 1) & self.mask;
        }
        self.buckets[ins] = victim as u32;
    }
}

struct BatchState {
    route: Option<Box<crate::silicon_router::PleRoute>>,
    req_gen: u64,
    done_gen: u64,
    stop: bool,
    batch_err: bool,
    req_rows: Vec<i32>,
    raw_buf: Vec<u8>,
    /// Shared Clock row cache: resident here whenever the worker is idle (`done_gen == req_gen`),
    /// taken by the worker during background `io_uring` batches and returned on completion.
    cache: Option<RowCache>,
}

struct PleShared {
    cur_gen_atomic: AtomicU64,
    done_gen_atomic: AtomicU64,
    batch_err_atomic: AtomicBool,
    raw_ptr_atomic: AtomicUsize,
    mu: Mutex<BatchState>,
    cv_worker: Condvar,
    cv_done: Condvar,
    lookups: AtomicU64,
    hits: AtomicU64,
    unique_misses: AtomicU64,
    pages_read: AtomicU64,
    inline_batches: AtomicU64,
    worker_wakeups: AtomicU64,
}

struct MissRow {
    row_id: u32,
    first_out: u32,
    rem_pages: u16,
}

struct UniquePage {
    page_idx: u64,
    ref_start: u32,
    ref_end: u32,
    needed_end: u32,
}

/// Reusable worker-local state for batch execution (zero steady-state heap allocations).
struct WorkerScratch {
    miss_map: HashMap<u32, u32>,
    miss_rows: Vec<MissRow>,
    dup_next: Vec<u32>,
    page_refs: Vec<(u64, u32)>,
    unique_pages: Vec<UniquePage>,
    #[cfg(target_os = "macos")]
    read_rows: Vec<u8>,
    #[cfg(target_os = "macos")]
    parallel_pages: usize,
    free_slots: Vec<u16>,
    inflight_page: [u32; DMA_QD],
    inflight_retried: [bool; DMA_QD],
}

impl WorkerScratch {
    fn new() -> Self {
        Self {
            miss_map: HashMap::with_capacity(4096),
            miss_rows: Vec::with_capacity(4096),
            dup_next: Vec::with_capacity(16384),
            page_refs: Vec::with_capacity(16384),
            unique_pages: Vec::with_capacity(16384),
            #[cfg(target_os = "macos")]
            read_rows: Vec::new(),
            #[cfg(all(target_os = "macos", not(target_arch = "aarch64")))]
            parallel_pages: 512,
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            parallel_pages: if crate::qwen4_experts::metal_step_enabled() {
                8
            } else {
                512
            },
            free_slots: (0..DMA_QD as u16).rev().collect(),
            inflight_page: [0; DMA_QD],
            inflight_retried: [false; DMA_QD],
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn process_batch(
        &mut self,
        fd: i32,
        base_offset: u64,
        row_bytes: usize,
        ring: &mut Ring,
        dma: &Arena,
        cache: &mut RowCache,
        rows: &[i32],
        raw_buf: &mut [u8],
        shared: &PleShared,
    ) -> bool {
        let n_rows = rows.len();
        if n_rows == 0 {
            return false;
        }
        self.miss_map.clear();
        self.miss_rows.clear();
        self.dup_next.clear();
        self.dup_next.resize(n_rows, EMPTY_SLOT);
        self.page_refs.clear();
        self.unique_pages.clear();

        let mut hit_count = 0u64;
        for (out_idx, &r_i32) in rows.iter().enumerate() {
            let row_id = r_i32 as u32;
            let dst_base = out_idx * row_bytes;
            if let Some(cached) = cache.get(row_id) {
                raw_buf[dst_base..dst_base + row_bytes].copy_from_slice(cached);
                hit_count += 1;
                continue;
            }
            if let Some(&mi) = self.miss_map.get(&row_id) {
                let mr = &mut self.miss_rows[mi as usize];
                self.dup_next[out_idx] = mr.first_out;
                mr.first_out = out_idx as u32;
            } else {
                let mi = self.miss_rows.len() as u32;
                let off = base_offset + (row_id as u64) * (row_bytes as u64);
                let p0 = off / PAGE_SIZE;
                let p1 = (off + row_bytes as u64 - 1) / PAGE_SIZE;
                let n_pages = (p1 - p0 + 1) as u16;
                self.miss_map.insert(row_id, mi);
                self.miss_rows.push(MissRow {
                    row_id,
                    first_out: out_idx as u32,
                    rem_pages: n_pages,
                });
                for p in p0..=p1 {
                    self.page_refs.push((p, mi));
                }
            }
        }

        shared.lookups.fetch_add(n_rows as u64, Relaxed);
        shared.hits.fetch_add(hit_count, Relaxed);
        shared
            .unique_misses
            .fetch_add(self.miss_rows.len() as u64, Relaxed);

        if self.page_refs.is_empty() {
            return false;
        }

        // Sort by file offset so NVMe gets monotonic LBA ordering and shared pages deduplicate.
        self.page_refs.sort_unstable_by_key(|&(p, _)| p);
        let mut i = 0usize;
        while i < self.page_refs.len() {
            let p = self.page_refs[i].0;
            let page_start = p * PAGE_SIZE;
            let page_end = page_start + PAGE_SIZE;
            let start = i;
            let mut needed_end = 0u32;
            while i < self.page_refs.len() && self.page_refs[i].0 == p {
                let mi = self.page_refs[i].1 as usize;
                let row_id = self.miss_rows[mi].row_id;
                let row_end = base_offset + (row_id as u64 + 1) * (row_bytes as u64);
                let end_in_page = (row_end.min(page_end) - page_start) as u32;
                if end_in_page > needed_end {
                    needed_end = end_in_page;
                }
                i += 1;
            }
            self.unique_pages.push(UniquePage {
                page_idx: p,
                ref_start: start as u32,
                ref_end: i as u32,
                needed_end,
            });
        }

        shared
            .pages_read
            .fetch_add(self.unique_pages.len() as u64, Relaxed);

        // Darwin's compatibility ring executes each pread synchronously.
        // Decode misses are scattered across the n-gram table too. Read
        // them concurrently while the caller encodes the Metal step. Keep
        // the inline all-hit path and avoid spawning for just a few misses.
        // Scratch is reused and capped at 8 MiB per worker.
        #[cfg(target_os = "macos")]
        if self.unique_pages.len() >= self.parallel_pages
            && self.miss_rows.len() <= (8 << 20) / row_bytes
        {
            let data = &mut self.read_rows;
            data.resize(self.miss_rows.len() * row_bytes, 0);
            let block = self.miss_rows.len().div_ceil(16);
            self.miss_rows.sort_unstable_by_key(|r| r.row_id);
            let failed = AtomicBool::new(false);
            std::thread::scope(|scope| {
                for (batch, bytes) in self
                    .miss_rows
                    .chunks(block)
                    .zip(data.chunks_mut(block * row_bytes))
                {
                    let err = &failed;
                    let worker = std::thread::Builder::new().spawn_scoped(scope, move || {
                        for (r, dst) in batch.iter().zip(bytes.chunks_exact_mut(row_bytes)) {
                            let off = base_offset + u64::from(r.row_id) * row_bytes as u64;
                            // SAFETY: the worker owns the descriptor until all
                            // scoped reads join. launch checked row bounds and
                            // each thread has disjoint, full-size output rows.
                            let n = unsafe {
                                libc::pread(fd, dst.as_mut_ptr().cast(), row_bytes, off as i64)
                            };
                            if n != row_bytes as isize {
                                err.store(true, Relaxed);
                                break;
                            }
                        }
                    });
                    if worker.is_err() {
                        failed.store(true, Relaxed);
                        break;
                    }
                }
            });
            if failed.load(Relaxed) {
                return true;
            }
            for (r, src) in self.miss_rows.iter().zip(data.chunks_exact(row_bytes)) {
                cache.insert(r.row_id, src);
                let mut out = r.first_out;
                while out != EMPTY_SLOT {
                    let dst = out as usize * row_bytes;
                    raw_buf[dst..dst + row_bytes].copy_from_slice(src);
                    out = self.dup_next[out as usize];
                }
            }
            return false;
        }

        self.free_slots.clear();
        for s in (0..DMA_QD as u16).rev() {
            self.free_slots.push(s);
        }

        let mut next_page = 0usize;
        let mut batch_err = false;
        let mut enter_errs = 0u32;
        let mut retry_queue: Vec<u32> = Vec::new();

        while (!batch_err && (next_page < self.unique_pages.len() || !retry_queue.is_empty()))
            || ring.inflight > 0
        {
            // Submit retries first, then fresh offset-sorted pages up to DMA_QD.
            if !batch_err {
                while let Some(up_idx) = retry_queue.pop() {
                    if self.free_slots.is_empty() || ring.sq_space() == 0 {
                        retry_queue.push(up_idx);
                        break;
                    }
                    let slot = self.free_slots.pop().unwrap() as usize;
                    self.inflight_page[slot] = up_idx;
                    self.inflight_retried[slot] = true;
                    let off = self.unique_pages[up_idx as usize].page_idx * PAGE_SIZE;
                    // SAFETY: slot * 4096 is 4 KiB-aligned inside the prefaulted DMA arena and
                    // untouched until its CQE is reaped.
                    let pushed = unsafe {
                        ring.push_read(
                            fd,
                            dma.ptr.add(slot * PAGE_USIZE),
                            PAGE_SIZE as u32,
                            off,
                            slot as u64,
                        )
                    };
                    debug_assert!(pushed);
                }
            }
            while !batch_err
                && next_page < self.unique_pages.len()
                && !self.free_slots.is_empty()
                && ring.sq_space() > 0
            {
                let slot = self.free_slots.pop().unwrap() as usize;
                let up_idx = next_page;
                next_page += 1;
                self.inflight_page[slot] = up_idx as u32;
                self.inflight_retried[slot] = false;
                let off = self.unique_pages[up_idx].page_idx * PAGE_SIZE;
                // SAFETY: slot * 4096 is 4 KiB-aligned inside the prefaulted DMA arena.
                let pushed = unsafe {
                    ring.push_read(
                        fd,
                        dma.ptr.add(slot * PAGE_USIZE),
                        PAGE_SIZE as u32,
                        off,
                        slot as u64,
                    )
                };
                debug_assert!(pushed);
            }

            if ring.enter(ring.inflight > 0).is_err() {
                batch_err = true;
                enter_errs += 1;
                if ring.inflight == 0 || enter_errs >= 4 {
                    break;
                }
            } else {
                enter_errs = 0;
            }

            let miss_rows = &mut self.miss_rows;
            let page_refs = &self.page_refs;
            let unique_pages = &self.unique_pages;
            let dup_next = &self.dup_next;
            let free_slots = &mut self.free_slots;
            let inflight_page = &self.inflight_page;
            let inflight_retried = &self.inflight_retried;

            ring.reap(|cqe| {
                let slot = cqe.user_data as usize;
                let up_idx = inflight_page[slot] as usize;
                let up = &unique_pages[up_idx];
                if cqe.res < up.needed_end as i32 {
                    if !inflight_retried[slot] && !batch_err {
                        retry_queue.push(up_idx as u32);
                    } else {
                        batch_err = true;
                    }
                    free_slots.push(slot as u16);
                    return;
                }
                if !batch_err {
                    // SAFETY: completed read of >= up.needed_end bytes into slot * 4096.
                    let page_slice = unsafe {
                        std::slice::from_raw_parts(dma.ptr.add(slot * PAGE_USIZE), PAGE_USIZE)
                    };
                    let page_start = up.page_idx * PAGE_SIZE;
                    let page_end = page_start + PAGE_SIZE;
                    for &(_, mi_u32) in &page_refs[up.ref_start as usize..up.ref_end as usize] {
                        let mr = &mut miss_rows[mi_u32 as usize];
                        let row_start = base_offset + (mr.row_id as u64) * (row_bytes as u64);
                        let row_end = row_start + (row_bytes as u64);
                        let copy_start = row_start.max(page_start);
                        let copy_end = row_end.min(page_end);
                        let src_off = (copy_start - page_start) as usize;
                        let dst_off = (copy_start - row_start) as usize;
                        let len = (copy_end - copy_start) as usize;
                        let dst_base = (mr.first_out as usize) * row_bytes;
                        raw_buf[dst_base + dst_off..dst_base + dst_off + len]
                            .copy_from_slice(&page_slice[src_off..src_off + len]);
                        mr.rem_pages -= 1;
                        if mr.rem_pages == 0 {
                            cache.insert(mr.row_id, &raw_buf[dst_base..dst_base + row_bytes]);
                            let mut dup = dup_next[mr.first_out as usize];
                            while dup != EMPTY_SLOT {
                                let d_base = (dup as usize) * row_bytes;
                                raw_buf.copy_within(dst_base..dst_base + row_bytes, d_base);
                                dup = dup_next[dup as usize];
                            }
                        }
                    }
                }
                free_slots.push(slot as u16);
            });
        }

        batch_err
    }
}

/// Async `O_DIRECT` + `io_uring` + bounded Clock row-cache loader for `per_layer_token_embd.weight`.
pub struct PleIo {
    shared: Arc<PleShared>,
    row_bytes: usize,
    n_rows_total: u64,
    cache_cap_rows: usize,
    cache_bytes: usize,
    fd: i32,
    worker: Option<JoinHandle<()>>,
    snapshot: Option<snapshot::Snapshot>,
    persistent: bool,
}

impl PleIo {
    /// Open `path` with `O_DIRECT`, create an `io_uring` ring, allocate the bounded Clock row
    /// cache, and start the background I/O thread.
    ///
    /// Returns `Err` cleanly if `OXE_PLE_IO=0`, `O_DIRECT` is unsupported (e.g. tmpfs), or
    /// `io_uring_setup` fails — callers fall back to `ggml_get_rows` via mmap.
    pub fn open(
        path: &Path,
        base_offset: u64,
        file_len: u64,
        row_bytes: usize,
        n_rows_total: u64,
        cache_bytes: usize,
    ) -> Result<Box<Self>, String> {
        if std::env::var("OXE_PLE_IO").ok().as_deref() == Some("0") {
            return Err("disabled via OXE_PLE_IO=0".into());
        }
        if row_bytes == 0 || n_rows_total == 0 {
            return Err("invalid PLE geometry".into());
        }
        let tensor_bytes = n_rows_total
            .checked_mul(row_bytes as u64)
            .ok_or_else(|| "PLE byte size overflow".to_string())?;
        let end_off = base_offset
            .checked_add(tensor_bytes)
            .ok_or_else(|| "PLE offset overflow".to_string())?;
        if end_off > file_len {
            return Err(format!(
                "PLE tensor [{base_offset}, +{tensor_bytes}) outside {file_len}-byte file"
            ));
        }

        let cache_bytes = match std::env::var("OXE_PLE_CACHE_MB") {
            Ok(v) => v
                .trim()
                .parse::<usize>()
                .map(|mb| mb << 20)
                .unwrap_or(cache_bytes),
            Err(_) => cache_bytes,
        };

        let budget = std::env::var("OXE_QWEN4_PLE_PERSIST_CACHE_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .unwrap_or(0)
            .min(512) as usize
            * (1 << 20);
        let persistent = budget != 0 && row_bytes == 72 && n_rows_total <= i32::MAX as u64;
        let cache_bytes = if persistent { budget } else { cache_bytes };
        let fd = open_direct(path).map_err(|e| format!("open_direct {}: {e}", path.display()))?;
        // Drop any pre-existing OS page-cache pages for the 11.5 GiB PLE byte range so they
        // never compete with the resident MoE expert arena under memory pressure.
        // SAFETY: valid open fd and non-negative file range validated against file_len above.
        #[cfg(target_os = "linux")]
        unsafe {
            libc::posix_fadvise(
                fd,
                base_offset as libc::off_t,
                tensor_bytes as libc::off_t,
                libc::POSIX_FADV_DONTNEED,
            );
        }
        let dma = match Arena::new(DMA_QD * PAGE_USIZE, true) {
            Ok(a) => a,
            Err(e) => {
                // SAFETY: closing our newly opened fd on error.
                unsafe { libc::close(fd) };
                return Err(format!("PLE DMA arena: {e}"));
            }
        };

        let mut cache = RowCache::new(row_bytes, cache_bytes);
        let snapshot = if persistent {
            snapshot::Snapshot::new(path, base_offset, n_rows_total)
        } else {
            None
        };
        if let Some(file) = &snapshot {
            eprintln!(
                "ple_cache loaded={} bytes={}",
                file.load(&mut cache),
                cache.approx_bytes()
            );
        }
        let cache_cap_rows = cache.capacity();
        let actual_cache_bytes = cache.approx_bytes();

        let shared = Arc::new(PleShared {
            cur_gen_atomic: AtomicU64::new(0),
            done_gen_atomic: AtomicU64::new(0),
            batch_err_atomic: AtomicBool::new(false),
            raw_ptr_atomic: AtomicUsize::new(0),
            mu: Mutex::new(BatchState {
                route: crate::silicon_router::PleRoute::from_env(),
                req_gen: 0,
                done_gen: 0,
                stop: false,
                batch_err: false,
                req_rows: Vec::new(),
                raw_buf: Vec::new(),
                cache: Some(cache),
            }),
            cv_worker: Condvar::new(),
            cv_done: Condvar::new(),
            lookups: AtomicU64::new(0),
            hits: AtomicU64::new(0),
            unique_misses: AtomicU64::new(0),
            pages_read: AtomicU64::new(0),
            inline_batches: AtomicU64::new(0),
            worker_wakeups: AtomicU64::new(0),
        });

        // Open the Rocket Mode ring (SQPOLL auto-probe -> DEFER_TASKRUN fallback + fixed_file +
        // READ_FIXED over the 2 MiB DMA arena) inside the worker thread so SINGLE_ISSUER binds to
        // the submitter thread cleanly.
        let (init_tx, init_rx) = std::sync::mpsc::sync_channel::<Result<(), String>>(1);
        let w_shared = shared.clone();
        let worker = std::thread::Builder::new()
            .name("oxe-ple-io".into())
            .spawn(move || {
                let dma = dma;
                // SAFETY: `dma` lives in this thread until after `ring` is dropped on exit.
                let mut ring =
                    match unsafe { Ring::open_rocket(RING_ENTRIES, fd, dma.ptr, dma.len, None) } {
                        Ok(r) => {
                            let _ = init_tx.send(Ok(()));
                            r
                        }
                        Err(e) => {
                            let _ = init_tx.send(Err(format!("io_uring_setup: {e}")));
                            return;
                        }
                    };
                let mut scratch = WorkerScratch::new();
                loop {
                    let (gen, req_rows, mut raw_buf, mut cache) = {
                        let mut st = w_shared.mu.lock().unwrap();
                        while !st.stop && st.req_gen == st.done_gen {
                            st = w_shared.cv_worker.wait(st).unwrap();
                        }
                        if st.stop {
                            break;
                        }
                        let gen = st.req_gen;
                        let req_rows = std::mem::take(&mut st.req_rows);
                        let raw_buf = std::mem::take(&mut st.raw_buf);
                        let cache = st.cache.take().expect("PLE RowCache missing in worker");
                        (gen, req_rows, raw_buf, cache)
                    };

                    let err = scratch.process_batch(
                        fd,
                        base_offset,
                        row_bytes,
                        &mut ring,
                        &dma,
                        &mut cache,
                        &req_rows,
                        &mut raw_buf,
                        &w_shared,
                    );

                    let mut st = w_shared.mu.lock().unwrap();
                    if let Some(route) = &mut st.route {
                        route.finish(scratch.miss_rows.is_empty(), err);
                    }
                    st.req_rows = req_rows;
                    st.raw_buf = raw_buf;
                    st.cache = Some(cache);
                    st.batch_err = err;
                    st.done_gen = gen;
                    let ptr = st.raw_buf.as_ptr() as usize;
                    w_shared.raw_ptr_atomic.store(ptr, Relaxed);
                    w_shared.batch_err_atomic.store(err, Relaxed);
                    w_shared.done_gen_atomic.store(gen, Release);
                    w_shared.cv_done.notify_all();
                }
                drop(ring);
                drop(dma);
            })
            .map_err(|e| {
                // SAFETY: closing our newly opened fd on thread-spawn failure.
                unsafe { libc::close(fd) };
                format!("spawn oxe-ple-io: {e}")
            })?;

        match init_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                let _ = worker.join();
                // SAFETY: worker exited without keeping fd; close our fd on error.
                unsafe { libc::close(fd) };
                return Err(e);
            }
            Err(_) => {
                let _ = worker.join();
                // SAFETY: worker exited abnormally; close our fd on error.
                unsafe { libc::close(fd) };
                return Err("io_uring_setup: worker exited before init".into());
            }
        }

        Ok(Box::new(Self {
            shared,
            row_bytes,
            n_rows_total,
            cache_cap_rows,
            cache_bytes: actual_cache_bytes,
            fd,
            worker: Some(worker),
            snapshot,
            persistent,
        }))
    }

    pub fn gather_measurements(&self) -> Option<crate::silicon_router::Measurements> {
        self.shared
            .mu
            .lock()
            .unwrap()
            .route
            .as_ref()
            .map(|r| r.measurements())
    }

    // Called at quiescent boundaries only. If an abandoned worker batch
    // still owns the cache, leave the last complete snapshot in place.
    pub(crate) fn save_snapshot(&self) {
        if let Some(file) = &self.snapshot {
            if let Ok(st) = self.shared.mu.lock() {
                if let Some(cache) = &st.cache {
                    if file.save(cache).is_err() {
                        eprintln!("ple_cache snapshot save skipped");
                    }
                }
            }
        }
    }

    pub fn report_cache(&self) {
        if self.persistent {
            let st = self.stats();
            eprintln!(
                "ple_cache hits={} misses={}",
                st.hits,
                st.lookups.saturating_sub(st.hits)
            );
        }
    }

    pub fn stats(&self) -> PleStats {
        PleStats {
            lookups: self.shared.lookups.load(Relaxed),
            hits: self.shared.hits.load(Relaxed),
            unique_misses: self.shared.unique_misses.load(Relaxed),
            pages_read: self.shared.pages_read.load(Relaxed),
            inline_batches: self.shared.inline_batches.load(Relaxed),
            worker_wakeups: self.shared.worker_wakeups.load(Relaxed),
            cache_cap_rows: self.cache_cap_rows,
            cache_bytes: self.cache_bytes,
        }
    }

    /// Submit `rows` for async prefetch (called by `ith == 0` before Layer 0).
    ///
    /// For small decode/verify batches (`rows.len() <= INLINE_HIT_MAX_ROWS`, i.e., `T <= 6` × 16
    /// PLE heads) when no prior I/O is in flight, probes the Clock row cache inline on the calling
    /// thread. If 100% of rows hit cache, copies directly into `raw_buf` and publishes completion
    /// atomically with zero futex wake / zero background worker wakeup. On any miss (or larger
    /// prefill batches), hands off to the `oxe-ple-io` worker to overlap `io_uring` with Layer 0.
    pub fn launch(&self, rows: &[i32]) -> c_int {
        if rows.is_empty() {
            return 0;
        }
        for &r in rows {
            if r < 0 || (r as u64) >= self.n_rows_total {
                return -1;
            }
        }
        let need_bytes = match rows.len().checked_mul(self.row_bytes) {
            Some(b) => b,
            None => return -1,
        };
        let mut st = self.shared.mu.lock().unwrap();
        // If a previous graph aborted mid-Layer 0, finish draining its I/O before reusing buffers.
        while st.done_gen < st.req_gen {
            st = self.shared.cv_done.wait(st).unwrap();
        }
        let bs = &mut *st;
        if bs.raw_buf.len() < need_bytes {
            bs.raw_buf.resize(need_bytes, 0);
        }
        let probe = bs.route.as_mut().is_none_or(|r| r.begin(rows.len()));
        if rows.len() <= INLINE_HIT_MAX_ROWS && probe {
            let mut all_hit = false;
            if let Some(cache) = bs.cache.as_mut() {
                if cache.capacity() > 0 {
                    all_hit = true;
                    for (out_idx, &r_i32) in rows.iter().enumerate() {
                        if let Some(cached) = cache.get(r_i32 as u32) {
                            let dst = out_idx * self.row_bytes;
                            bs.raw_buf[dst..dst + self.row_bytes].copy_from_slice(cached);
                        } else {
                            all_hit = false;
                            break;
                        }
                    }
                }
            }
            if all_hit {
                if let Some(route) = &mut bs.route {
                    route.finish(true, false);
                }
                let n = rows.len() as u64;
                self.shared.lookups.fetch_add(n, Relaxed);
                self.shared.hits.fetch_add(n, Relaxed);
                self.shared.inline_batches.fetch_add(1, Relaxed);
                bs.req_gen += 1;
                let gen = bs.req_gen;
                bs.done_gen = gen;
                bs.batch_err = false;
                let ptr = bs.raw_buf.as_ptr() as usize;
                self.shared.raw_ptr_atomic.store(ptr, Relaxed);
                self.shared.batch_err_atomic.store(false, Relaxed);
                self.shared.done_gen_atomic.store(gen, Release);
                self.shared.cur_gen_atomic.store(gen, Release);
                return 0;
            }
        }
        bs.req_rows.clear();
        bs.req_rows.extend_from_slice(rows);
        bs.req_gen += 1;
        let gen = bs.req_gen;
        self.shared.cur_gen_atomic.store(gen, Release);
        self.shared.worker_wakeups.fetch_add(1, Relaxed);
        self.shared.cv_worker.notify_one();
        0
    }

    /// Await completion of the active batch (called by all graph threads at Layer 1).
    ///
    /// # Safety
    /// `raw_out` must be a valid non-null writable pointer. The returned pointer stays valid
    /// until the next `launch` call.
    pub unsafe fn wait_ready(&self, n_rows: usize, raw_out: *mut *const u8) -> c_int {
        if n_rows == 0 {
            *raw_out = std::ptr::null();
            return 0;
        }
        let target = self.shared.cur_gen_atomic.load(Acquire);
        if self.shared.done_gen_atomic.load(Acquire) >= target {
            if self.shared.batch_err_atomic.load(Relaxed) {
                return -1;
            }
            *raw_out = self.shared.raw_ptr_atomic.load(Relaxed) as *const u8;
            return 0;
        }
        let mut st = self.shared.mu.lock().unwrap();
        while st.done_gen < target {
            st = self.shared.cv_done.wait(st).unwrap();
        }
        if st.batch_err {
            return -1;
        }
        *raw_out = st.raw_buf.as_ptr();
        0
    }

    /// C callback trampoline for `fg_model_set_ple_fn`.
    pub fn callback() -> PleIoFn {
        ple_io_trampoline
    }
}

impl Drop for PleIo {
    fn drop(&mut self) {
        {
            let mut st = self.shared.mu.lock().unwrap();
            st.stop = true;
            self.shared.cv_worker.notify_one();
        }
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
        self.report_cache();
        self.save_snapshot();
        // SAFETY: worker has exited so no ring operations reference `self.fd`.
        unsafe { libc::close(self.fd) };
    }
}

unsafe extern "C" fn ple_io_trampoline(
    phase: c_int,
    rows: *const i32,
    n_rows: i64,
    raw_out: *mut *const u8,
    ith: c_int,
    _nth: c_int,
    ud: *mut c_void,
) -> c_int {
    if ud.is_null() || n_rows < 0 {
        return -1;
    }
    let ple = &*(ud as *const PleIo);
    let n = n_rows as usize;
    match phase {
        FG_PLE_LAUNCH => {
            if ith != 0 {
                return 0;
            }
            if n == 0 {
                return 0;
            }
            if rows.is_null() {
                return -1;
            }
            let slice = std::slice::from_raw_parts(rows, n);
            ple.launch(slice)
        }
        FG_PLE_WAIT => {
            if raw_out.is_null() {
                return -1;
            }
            ple.wait_ready(n, raw_out)
        }
        _ => -1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::PathBuf;

    fn direct_scratch_dir(tag: &str) -> PathBuf {
        // /tmp is often tmpfs (no O_DIRECT); prefer /var/tmp, falling back to temp_dir.
        let base = if Path::new("/var/tmp").is_dir() {
            PathBuf::from("/var/tmp")
        } else {
            std::env::temp_dir()
        };
        let dir = base.join(format!("oxe-ple-io-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn row_cache_clock_eviction_and_backward_shift_invariants() {
        let mut cache = RowCache::new(16, 4096);
        assert!(cache.capacity() >= 16);
        let cap = cache.capacity();
        // Insert 20x capacity keys and verify every present entry returns exact bytes.
        for k in 0..(cap as u32 * 20) {
            let mut row = [0u8; 16];
            row[0..4].copy_from_slice(&k.to_le_bytes());
            row[4..8].copy_from_slice(&k.wrapping_mul(2654435761).to_le_bytes());
            row[8..16].copy_from_slice(&(k as u64 ^ 0x55aa_55aa_55aa_55aa).to_le_bytes());
            cache.insert(k, &row);
            // Immediately present.
            assert_eq!(cache.get(k), Some(&row[..]));
            // Re-pin key 0 occasionally so Clock keeps it hot.
            if k > 0 && k % 17 == 0 {
                let _ = cache.get(0);
            }
        }
        // Verify every occupied slot in owner[] is findable via buckets[] with matching payload.
        let mut live = 0usize;
        for s in 0..cap {
            let k = cache.owner[s];
            if k != EMPTY_SLOT {
                live += 1;
                let got = cache.get(k).expect("owner key must be findable in buckets");
                assert_eq!(&got[0..4], &k.to_le_bytes());
                assert_eq!(&got[4..8], &k.wrapping_mul(2654435761).to_le_bytes());
            }
        }
        assert_eq!(live, cap);
    }

    #[test]
    fn ple_io_reads_straddling_duplicates_cache_hits_and_eof_tail() {
        let dir = direct_scratch_dir("basic");
        let path = dir.join("ple_test.bin");
        // Non-4096 base offset (137 B) + 72 B/row + unaligned EOF file length!
        let base_offset = 137u64;
        let row_bytes = 72usize;
        let n_rows_total = 4096u64; // ~295 KiB, spans ~73 4 KiB pages, many straddling rows!
        let total_len = base_offset as usize + (n_rows_total as usize) * row_bytes;
        assert_ne!(total_len % 4096, 0, "intentionally unaligned EOF tail");
        let mut file_data = vec![0u8; total_len];
        for (i, b) in file_data.iter_mut().enumerate() {
            *b = ((i as u64).wrapping_mul(6364136223846793005) >> 56) as u8;
        }
        std::fs::File::create(&path)
            .unwrap()
            .write_all(&file_data)
            .unwrap();

        // Tiny cache (~8 KiB -> ~70 rows) to exercise hits, misses, and Clock evictions.
        let ple = match PleIo::open(
            &path,
            base_offset,
            total_len as u64,
            row_bytes,
            n_rows_total,
            8192,
        ) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("O_DIRECT/io_uring unsupported here ({e}); skipping");
                let _ = std::fs::remove_dir_all(&dir);
                return;
            }
        };

        // Pick rows including:
        // - row 0, last row (EOF tail!),
        // - rows guaranteed to straddle a 4 KiB page boundary,
        // - duplicates within the same batch.
        let mut batch1: Vec<i32> = Vec::new();
        let mut straddlers = 0usize;
        for r in 0..n_rows_total as i32 {
            let off = base_offset + (r as u64) * (row_bytes as u64);
            if off / 4096 != (off + row_bytes as u64 - 1) / 4096 {
                batch1.push(r);
                straddlers += 1;
            }
        }
        assert!(straddlers > 50, "expected many straddling rows");
        // Add duplicates, row 0, last row (EOF unaligned page), and scattered rows.
        batch1.push(0);
        batch1.push((n_rows_total - 1) as i32);
        batch1.push(batch1[0]); // duplicate straddling row
        batch1.push((n_rows_total - 1) as i32); // duplicate EOF row
        for r in (0..500).step_by(3) {
            batch1.push(r);
            batch1.push(r); // duplicate in-batch
        }

        // Batch 1 (mostly misses + in-batch dedup).
        assert_eq!(ple.launch(&batch1), 0);
        let mut raw_ptr: *const u8 = std::ptr::null();
        assert_eq!(unsafe { ple.wait_ready(batch1.len(), &mut raw_ptr) }, 0);
        let got = unsafe { std::slice::from_raw_parts(raw_ptr, batch1.len() * row_bytes) };
        for (i, &r) in batch1.iter().enumerate() {
            let exp_off = base_offset as usize + (r as usize) * row_bytes;
            assert_eq!(
                &got[i * row_bytes..(i + 1) * row_bytes],
                &file_data[exp_off..exp_off + row_bytes],
                "mismatch at batch1 idx={i} row={r}"
            );
        }

        // Batch 2: two unseen rows (1001, 1002) each repeated twice -> guaranteed 2 unique misses
        // (deduplicated from 4 lookups), regardless of async io_uring completion order in batch1.
        let s1 = ple.stats();
        let batch2 = vec![
            1001i32,
            1002i32,
            1001i32,
            1002i32,
            (n_rows_total - 1) as i32,
        ];
        assert_eq!(ple.launch(&batch2), 0);
        assert_eq!(unsafe { ple.wait_ready(batch2.len(), &mut raw_ptr) }, 0);
        let got2 = unsafe { std::slice::from_raw_parts(raw_ptr, batch2.len() * row_bytes) };
        for (i, &r) in batch2.iter().enumerate() {
            let exp_off = base_offset as usize + (r as usize) * row_bytes;
            assert_eq!(
                &got2[i * row_bytes..(i + 1) * row_bytes],
                &file_data[exp_off..exp_off + row_bytes],
                "mismatch at batch2 idx={i} row={r}"
            );
        }
        let s2 = ple.stats();
        assert!(
            s2.unique_misses - s1.unique_misses <= 3 && s2.unique_misses - s1.unique_misses >= 2,
            "duplicate unseen rows (1001, 1002) must be deduplicated (got {})",
            s2.unique_misses - s1.unique_misses
        );

        // Batch 3: re-reading batch2 must be 100% cache hits with 0 NVMe page reads!
        assert_eq!(ple.launch(&batch2), 0);
        assert_eq!(unsafe { ple.wait_ready(batch2.len(), &mut raw_ptr) }, 0);
        let got3 = unsafe { std::slice::from_raw_parts(raw_ptr, batch2.len() * row_bytes) };
        for (i, &r) in batch2.iter().enumerate() {
            let exp_off = base_offset as usize + (r as usize) * row_bytes;
            assert_eq!(
                &got3[i * row_bytes..(i + 1) * row_bytes],
                &file_data[exp_off..exp_off + row_bytes],
                "mismatch at batch3 idx={i} row={r}"
            );
        }
        let s3 = ple.stats();
        assert_eq!(
            s3.hits - s2.hits,
            batch2.len() as u64,
            "all rows in batch3 should be cache hits"
        );
        assert_eq!(s3.pages_read, s2.pages_read, "zero NVMe reads on cache hit");

        // Abort-safety check: launch without wait_ready, then immediately launch another batch.
        assert_eq!(ple.launch(&batch1), 0);
        assert_eq!(ple.launch(&batch2), 0);
        assert_eq!(unsafe { ple.wait_ready(batch2.len(), &mut raw_ptr) }, 0);

        drop(ple);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ple_io_returns_err_on_tmpfs_for_clean_fallback() {
        // On tmpfs (/tmp on Linux), O_DIRECT fails with EINVAL and PleIo::open must return Err
        // cleanly without leaking an fd or panicking.
        let p = Path::new("/tmp").join(format!("oxe-ple-tmpfs-{}.bin", std::process::id()));
        let mut f = std::fs::File::create(&p).unwrap();
        f.write_all(&[0u8; 8192]).unwrap();
        let res = PleIo::open(&p, 0, 8192, 72, 100, 4096);
        let _ = std::fs::remove_file(&p);
        // If /tmp happens to be ext4/btrfs on some host, Ok is also valid; on tmpfs it's Err.
        if let Err(e) = res {
            assert!(
                e.contains("open_direct") || e.contains("io_uring"),
                "unexpected error: {e}"
            );
        }
    }

    #[test]
    fn ple_io_inline_decode_hit_zero_wakeups_and_mixed_parity() {
        let dir = direct_scratch_dir("inline-fastpath");
        let path = dir.join("ple_inline.bin");
        let base_offset = 137u64;
        let row_bytes = 72usize;
        let n_rows_total = 1024u64;
        let total_len = base_offset as usize + (n_rows_total as usize) * row_bytes;
        let mut file_data = vec![0u8; total_len];
        for (i, b) in file_data.iter_mut().enumerate() {
            *b = ((i as u64).wrapping_mul(2862933555777941757) >> 56) as u8;
        }
        std::fs::File::create(&path)
            .unwrap()
            .write_all(&file_data)
            .unwrap();

        // 256 KiB cache easily holds all 256+ warmed rows without evicting them.
        let ple = match PleIo::open(
            &path,
            base_offset,
            total_len as u64,
            row_bytes,
            n_rows_total,
            256 << 10,
        ) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("O_DIRECT/io_uring unsupported here ({e}); skipping");
                let _ = std::fs::remove_dir_all(&dir);
                return;
            }
        };

        let check_parity = |ple: &PleIo, batch: &[i32], label: &str| {
            assert_eq!(ple.launch(batch), 0, "{label}: launch failed");
            let mut raw_ptr: *const u8 = std::ptr::null();
            assert_eq!(
                unsafe { ple.wait_ready(batch.len(), &mut raw_ptr) },
                0,
                "{label}: wait_ready failed"
            );
            let got = unsafe { std::slice::from_raw_parts(raw_ptr, batch.len() * row_bytes) };
            for (i, &r) in batch.iter().enumerate() {
                let exp_off = base_offset as usize + (r as usize) * row_bytes;
                assert_eq!(
                    &got[i * row_bytes..(i + 1) * row_bytes],
                    &file_data[exp_off..exp_off + row_bytes],
                    "{label}: bitwise mismatch at idx={i} row={r}"
                );
            }
        };

        // 1. Warm rows 0..320 via a prefill-sized batch (> INLINE_HIT_MAX_ROWS).
        let warm_n = (INLINE_HIT_MAX_ROWS + 64) as i32;
        let warm_batch: Vec<i32> = (0..warm_n).collect();
        check_parity(&ple, &warm_batch, "warm_prefill");
        let s0 = ple.stats();
        assert_eq!(s0.worker_wakeups, 1);
        assert_eq!(s0.inline_batches, 0);

        // 2. Warm small decode/verify batches (T=1 -> 16 rows, T=3 -> 48 rows, T=16 -> 256 rows):
        //    must hit 100% inline with ZERO worker wakeups and ZERO NVMe page reads!
        for &len in &[1usize, 16, 48, INLINE_HIT_MAX_ROWS] {
            let before = ple.stats();
            let batch: Vec<i32> = (0..len as i32).map(|i| (i * 3) % warm_n).collect();
            check_parity(&ple, &batch, &format!("warm_inline_{len}"));
            let after = ple.stats();
            assert_eq!(
                after.worker_wakeups, before.worker_wakeups,
                "warm small batch len={len} must not wake background worker"
            );
            assert_eq!(
                after.inline_batches,
                before.inline_batches + 1,
                "warm small batch len={len} must take inline fast path"
            );
            assert_eq!(
                after.pages_read, before.pages_read,
                "warm small batch len={len} must do 0 NVMe reads"
            );
            assert_eq!(after.lookups - before.lookups, len as u64);
            assert_eq!(after.hits - before.hits, len as u64);
        }

        // 3. Mixed hit/miss small decode batch (15 warm hits + 1 cold miss at index 10):
        //    must hand off to background worker (1 wakeup), preserve exact stats & bitwise parity,
        //    and warm the missed row so the immediately following repeat hits inline with 0 wakeups.
        let s_before_mixed = ple.stats();
        let mut mixed: Vec<i32> = (0..16).collect();
        mixed[10] = 777; // cold miss straddling/distant row
        check_parity(&ple, &mixed, "mixed_decode");
        let s_after_mixed = ple.stats();
        assert_eq!(
            s_after_mixed.worker_wakeups,
            s_before_mixed.worker_wakeups + 1,
            "mixed hit/miss batch must wake background worker"
        );
        assert_eq!(s_after_mixed.inline_batches, s_before_mixed.inline_batches);
        assert_eq!(s_after_mixed.lookups - s_before_mixed.lookups, 16);
        assert_eq!(s_after_mixed.hits - s_before_mixed.hits, 15);
        assert_eq!(
            s_after_mixed.unique_misses - s_before_mixed.unique_misses,
            1
        );

        // Repeat same mixed batch -> now 100% warm -> 0 worker wakeups!
        check_parity(&ple, &mixed, "mixed_repeat_inline");
        let s_after_repeat = ple.stats();
        assert_eq!(s_after_repeat.worker_wakeups, s_after_mixed.worker_wakeups);
        assert_eq!(
            s_after_repeat.inline_batches,
            s_after_mixed.inline_batches + 1
        );

        // 4. Warm prefill batch (> INLINE_HIT_MAX_ROWS, e.g. 97 rows): stays on worker path, 0 NVMe reads.
        let s_before_pf = ple.stats();
        let pf_warm: Vec<i32> = (0..(INLINE_HIT_MAX_ROWS + 1) as i32).collect();
        check_parity(&ple, &pf_warm, "warm_prefill_97");
        let s_after_pf = ple.stats();
        assert_eq!(s_after_pf.worker_wakeups, s_before_pf.worker_wakeups + 1);
        assert_eq!(s_after_pf.inline_batches, s_before_pf.inline_batches);
        assert_eq!(s_after_pf.pages_read, s_before_pf.pages_read);

        drop(ple);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
