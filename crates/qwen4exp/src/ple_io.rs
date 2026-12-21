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

/// C phase enum matching `FG_PLE_*` in `flash_graph.h`.
pub const FG_PLE_LAUNCH: c_int = 0;
pub const FG_PLE_WAIT: c_int = 1;
pub const FG_PLE_WAIT_PACKED: c_int = 2;
pub const FG_PLE_ARM_LOOKAHEAD: c_int = 3;
pub const FG_PLE_CANCEL_LOOKAHEAD: c_int = 4;
pub const FG_PLE_RELEASE_PACKED: c_int = 5;

/// Max bytes allocated for a single packed FP32 PLE output buffer (128 MiB:
/// covers up to 16,384 tokens x 16 heads x 128 F32 on Qwen4-35B).
pub const MAX_PACKED_BYTES: usize = 128 << 20;

/// C dequantization callback matching `fg_ple_dequant_rows` in `flash_graph.h`.
pub type PleDequantFn = unsafe extern "C" fn(
    ggml_ty: c_int,
    ne0: i64,
    src: *const u8,
    dst: *mut f32,
    n_rows: i64,
) -> c_int;

#[derive(Clone, Copy, Debug)]
pub struct PlePackFormat {
    pub ggml_ty: i32,
    pub ne0: i64,
    pub dequant_fn: PleDequantFn,
}

/// Mode controlling `OXE_QWEN4_PLE_PACKED=auto|on|off`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum PlePackedMode {
    /// Automatic: enable lookahead + background FP32 packing only when chunk N+1 is hinted
    /// during multi-chunk prefill; single-chunk and decode keep the zero-overhead raw path.
    #[default]
    Auto = 0,
    /// Enable lookahead + background FP32 packing for all prefill batches (`> INLINE_HIT_MAX_ROWS`).
    On = 1,
    /// Disable chunk lookahead and background FP32 packing entirely.
    Off = 2,
}

impl PlePackedMode {
    pub fn from_env() -> Self {
        match std::env::var("OXE_QWEN4_PLE_PACKED")
            .ok()
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("on") => Self::On,
            Some("off") => Self::Off,
            _ => Self::Auto,
        }
    }

    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::On,
            2 => Self::Off,
            _ => Self::Auto,
        }
    }
}

#[inline]
fn hash_rows(rows: &[i32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (rows.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut i = 0usize;
    while i + 2 <= rows.len() {
        let pair = (rows[i] as u32 as u64) | ((rows[i + 1] as u32 as u64) << 32);
        h = (h ^ pair).wrapping_mul(0x0100_0000_01b3);
        h ^= h >> 29;
        i += 2;
    }
    if i < rows.len() {
        h = (h ^ (rows[i] as u32 as u64)).wrapping_mul(0x0100_0000_01b3);
        h ^= h >> 29;
    }
    h
}

#[inline]
fn packed_elems_checked(n_rows: usize, ne0: i64) -> Option<usize> {
    let width = usize::try_from(ne0).ok().filter(|&w| w > 0)?;
    let elems = n_rows.checked_mul(width)?;
    let bytes = elems.checked_mul(std::mem::size_of::<f32>())?;
    (bytes <= MAX_PACKED_BYTES).then_some(elems)
}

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
    pub lookahead_hits: u64,
    pub lookahead_misses: u64,
    pub lookahead_cancelled: u64,
    pub lookahead_discarded: u64,
    pub packed_batches: u64,
    pub packed_rows: u64,
    pub packed_mode: PlePackedMode,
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

#[derive(Default)]
struct SlotBuf {
    raw: Vec<u8>,
    packed: Vec<f32>,
    raw_valid_bytes: usize,
    packed_valid_elems: usize,
    is_packed: bool,
}

struct LookaheadReq {
    rows: Vec<i32>,
    rows_hash: u64,
}

impl LookaheadReq {
    #[inline]
    fn matches(&self, rows: &[i32], hash: u64) -> bool {
        self.rows_hash == hash && self.rows.as_slice() == rows
    }
}

enum ActiveJob {
    None,
    Foreground { gen: u64, pack: bool },
    Lookahead { pack: bool },
}

struct BatchState {
    route: Option<Box<crate::silicon_router::PleRoute>>,
    pack_format: Option<PlePackFormat>,
    fg_req_gen: u64,
    fg_done_gen: u64,
    fg_err: bool,
    fg_is_packed: bool,
    fg_buf: SlotBuf,
    la_buf: SlotBuf,
    la_ready: Option<LookaheadReq>,
    la_inflight: Option<LookaheadReq>,
    la_promoted_gen: Option<u64>,
    la_queued: Option<LookaheadReq>,
    la_queued_wake: bool,
    worker_job: ActiveJob,
    worker_rows: Vec<i32>,
    worker_busy: bool,
    stop: bool,
    shrink_scratch: bool,
    /// Reusable staging buffer for assembled missed rows during packed dequant.
    miss_raw: Vec<u8>,
    /// Shared Clock row cache: resident here whenever the worker is idle,
    /// taken by the worker during background `io_uring` batches and returned on completion.
    cache: Option<RowCache>,
}

struct PleShared {
    cur_gen_atomic: AtomicU64,
    done_gen_atomic: AtomicU64,
    batch_err_atomic: AtomicBool,
    packed_flag_atomic: AtomicBool,
    raw_ptr_atomic: AtomicUsize,
    raw_len_atomic: AtomicUsize,
    packed_ptr_atomic: AtomicUsize,
    packed_len_atomic: AtomicUsize,
    la_cancel_atomic: AtomicBool,
    packed_dirty: AtomicBool,
    #[cfg(target_os = "linux")]
    worker_tid: std::sync::atomic::AtomicI32,
    packed_mode: std::sync::atomic::AtomicU8,
    mu: Mutex<BatchState>,
    cv_worker: Condvar,
    cv_done: Condvar,
    lookups: AtomicU64,
    hits: AtomicU64,
    unique_misses: AtomicU64,
    pages_read: AtomicU64,
    inline_batches: AtomicU64,
    worker_wakeups: AtomicU64,
    lookahead_hits: AtomicU64,
    lookahead_misses: AtomicU64,
    lookahead_cancelled: AtomicU64,
    lookahead_discarded: AtomicU64,
    packed_batches: AtomicU64,
    packed_rows: AtomicU64,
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
    seen_map: HashMap<u32, u32>,
    dup_of: Vec<u32>,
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
            seen_map: HashMap::with_capacity(4096),
            dup_of: Vec::with_capacity(16384),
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

    fn shrink_packed(&mut self) {
        self.seen_map = HashMap::new();
        self.dup_of = Vec::new();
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

    /// Deduplicate distinct PLE rows, read misses via `O_DIRECT` `io_uring` (or parallel `pread`
    /// on macOS), and dequantize each unique row once into the contiguous `[ne0 * n_rows]` FP32
    /// `packed_buf`, then copy duplicates in place. Honors `cancel` between read waves and row
    /// chunks while always draining in-flight `io_uring` CQEs cleanly.
    #[allow(clippy::too_many_arguments)]
    fn process_batch_packed(
        &mut self,
        fd: i32,
        base_offset: u64,
        row_bytes: usize,
        fmt: PlePackFormat,
        ring: &mut Ring,
        dma: &Arena,
        cache: &mut RowCache,
        rows: &[i32],
        packed_buf: &mut [f32],
        miss_raw: &mut Vec<u8>,
        cancel: Option<&AtomicBool>,
        shared: &PleShared,
    ) -> (bool, bool) {
        let n_rows = rows.len();
        if n_rows == 0 {
            return (false, false);
        }
        let ne0 = fmt.ne0 as usize;
        if packed_buf.len() < n_rows.saturating_mul(ne0) {
            return (true, false);
        }
        let is_cancelled = || cancel.is_some_and(|c| c.load(Acquire));

        self.seen_map.clear();
        if self.seen_map.capacity() < n_rows {
            self.seen_map.reserve(n_rows - self.seen_map.capacity());
        }
        self.dup_of.clear();
        self.dup_of.resize(n_rows, EMPTY_SLOT);
        self.miss_rows.clear();
        self.page_refs.clear();
        self.unique_pages.clear();

        let mut hit_count = 0u64;
        let mut unique_lookups = 0u64;
        let mut cancelled = false;
        let mut deq_err = false;
        for (out_idx, &r_i32) in rows.iter().enumerate() {
            if (out_idx & 63) == 0 && is_cancelled() {
                cancelled = true;
                break;
            }
            let row_id = r_i32 as u32;
            if let Some(&first_out) = self.seen_map.get(&row_id) {
                self.dup_of[out_idx] = first_out;
                continue;
            }
            self.seen_map.insert(row_id, out_idx as u32);
            unique_lookups += 1;
            if let Some(cached) = cache.get(row_id) {
                // SAFETY: `cached` has length `row_bytes`, `out_idx * ne0 + ne0 <= packed_buf.len()`.
                let rc = unsafe {
                    (fmt.dequant_fn)(
                        fmt.ggml_ty,
                        fmt.ne0,
                        cached.as_ptr(),
                        packed_buf.as_mut_ptr().add(out_idx * ne0),
                        1,
                    )
                };
                if rc != 0 {
                    deq_err = true;
                    break;
                }
                hit_count += 1;
            } else {
                let mi = self.miss_rows.len() as u32;
                let off = base_offset + (row_id as u64) * (row_bytes as u64);
                let p0 = off / PAGE_SIZE;
                let p1 = (off + row_bytes as u64 - 1) / PAGE_SIZE;
                let n_pages = (p1 - p0 + 1) as u16;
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

        shared.lookups.fetch_add(unique_lookups, Relaxed);
        shared.hits.fetch_add(hit_count, Relaxed);
        shared
            .unique_misses
            .fetch_add(self.miss_rows.len() as u64, Relaxed);

        if cancelled || deq_err {
            return (true, cancelled);
        }

        if !self.page_refs.is_empty() {
            let need_raw = match self.miss_rows.len().checked_mul(row_bytes) {
                Some(b) => b,
                None => return (true, false),
            };
            if miss_raw.len() < need_raw {
                miss_raw.resize(need_raw, 0);
            }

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

            #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
            let mut handled_macos = false;
            #[cfg(target_os = "macos")]
            if self.unique_pages.len() >= self.parallel_pages
                && self.miss_rows.len() <= (8 << 20) / row_bytes
            {
                handled_macos = true;
                let data = &mut miss_raw[..need_raw];
                let block = self.miss_rows.len().div_ceil(16);
                self.miss_rows.sort_unstable_by_key(|r| r.row_id);
                let failed = AtomicBool::new(false);
                let cancelled_flag = AtomicBool::new(false);
                std::thread::scope(|scope| {
                    for (batch, bytes) in self
                        .miss_rows
                        .chunks(block)
                        .zip(data.chunks_mut(block * row_bytes))
                    {
                        let err = &failed;
                        let cf = &cancelled_flag;
                        let worker = std::thread::Builder::new().spawn_scoped(scope, move || {
                            for (r, dst) in batch.iter().zip(bytes.chunks_exact_mut(row_bytes)) {
                                if is_cancelled() {
                                    cf.store(true, Relaxed);
                                    err.store(true, Relaxed);
                                    break;
                                }
                                let off = base_offset + u64::from(r.row_id) * row_bytes as u64;
                                // SAFETY: worker owns fd until scoped reads join; disjoint buffers.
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
                    return (true, cancelled_flag.load(Relaxed));
                }
                for (idx, (r, src)) in self
                    .miss_rows
                    .iter()
                    .zip(data.chunks_exact(row_bytes))
                    .enumerate()
                {
                    if (idx & 63) == 0 && is_cancelled() {
                        return (true, true);
                    }
                    cache.insert(r.row_id, src);
                    // SAFETY: `src` is `row_bytes`, `r.first_out * ne0 + ne0 <= packed_buf.len()`.
                    let rc = unsafe {
                        (fmt.dequant_fn)(
                            fmt.ggml_ty,
                            fmt.ne0,
                            src.as_ptr(),
                            packed_buf.as_mut_ptr().add(r.first_out as usize * ne0),
                            1,
                        )
                    };
                    if rc != 0 {
                        return (true, false);
                    }
                }
            }

            if !handled_macos {
                self.free_slots.clear();
                for s in (0..DMA_QD as u16).rev() {
                    self.free_slots.push(s);
                }

                let mut next_page = 0usize;
                let mut batch_err = false;
                let mut enter_errs = 0u32;
                let mut retry_queue: Vec<u32> = Vec::new();

                while (!batch_err
                    && (next_page < self.unique_pages.len() || !retry_queue.is_empty()))
                    || ring.inflight > 0
                {
                    if !batch_err && is_cancelled() {
                        cancelled = true;
                        batch_err = true;
                    }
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
                                std::slice::from_raw_parts(
                                    dma.ptr.add(slot * PAGE_USIZE),
                                    PAGE_USIZE,
                                )
                            };
                            let page_start = up.page_idx * PAGE_SIZE;
                            let page_end = page_start + PAGE_SIZE;
                            for &(_, mi_u32) in
                                &page_refs[up.ref_start as usize..up.ref_end as usize]
                            {
                                let mr = &mut miss_rows[mi_u32 as usize];
                                let row_start =
                                    base_offset + (mr.row_id as u64) * (row_bytes as u64);
                                let row_end = row_start + (row_bytes as u64);
                                let copy_start = row_start.max(page_start);
                                let copy_end = row_end.min(page_end);
                                let src_off = (copy_start - page_start) as usize;
                                let dst_off = (copy_start - row_start) as usize;
                                let len = (copy_end - copy_start) as usize;
                                let dst_base = (mi_u32 as usize) * row_bytes;
                                miss_raw[dst_base + dst_off..dst_base + dst_off + len]
                                    .copy_from_slice(&page_slice[src_off..src_off + len]);
                                mr.rem_pages -= 1;
                                if mr.rem_pages == 0 {
                                    let raw_row = &miss_raw[dst_base..dst_base + row_bytes];
                                    cache.insert(mr.row_id, raw_row);
                                    // SAFETY: `raw_row` is `row_bytes`, `mr.first_out * ne0 + ne0 <= packed_buf.len()`.
                                    let rc = unsafe {
                                        (fmt.dequant_fn)(
                                            fmt.ggml_ty,
                                            fmt.ne0,
                                            raw_row.as_ptr(),
                                            packed_buf
                                                .as_mut_ptr()
                                                .add(mr.first_out as usize * ne0),
                                            1,
                                        )
                                    };
                                    if rc != 0 {
                                        batch_err = true;
                                    }
                                }
                            }
                        }
                        free_slots.push(slot as u16);
                    });
                }

                if batch_err {
                    return (true, cancelled);
                }
            }
        }

        // Fill duplicate row slots from their already-dequantized first occurrence.
        for (out_idx, &src_out) in self.dup_of.iter().enumerate() {
            if (out_idx & 255) == 0 && is_cancelled() {
                return (true, true);
            }
            if src_out != EMPTY_SLOT {
                let s0 = (src_out as usize) * ne0;
                packed_buf.copy_within(s0..s0 + ne0, out_idx * ne0);
            }
        }

        shared.packed_batches.fetch_add(1, Relaxed);
        shared.packed_rows.fetch_add(n_rows as u64, Relaxed);
        (false, false)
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

        let packed_mode = PlePackedMode::from_env();
        let shared = Arc::new(PleShared {
            cur_gen_atomic: AtomicU64::new(0),
            done_gen_atomic: AtomicU64::new(0),
            batch_err_atomic: AtomicBool::new(false),
            packed_flag_atomic: AtomicBool::new(false),
            raw_ptr_atomic: AtomicUsize::new(0),
            raw_len_atomic: AtomicUsize::new(0),
            packed_ptr_atomic: AtomicUsize::new(0),
            packed_len_atomic: AtomicUsize::new(0),
            la_cancel_atomic: AtomicBool::new(false),
            packed_dirty: AtomicBool::new(false),
            #[cfg(target_os = "linux")]
            worker_tid: std::sync::atomic::AtomicI32::new(0),
            packed_mode: std::sync::atomic::AtomicU8::new(packed_mode as u8),
            mu: Mutex::new(BatchState {
                route: crate::silicon_router::PleRoute::from_env(),
                pack_format: None,
                fg_req_gen: 0,
                fg_done_gen: 0,
                fg_err: false,
                fg_is_packed: false,
                fg_buf: SlotBuf::default(),
                la_buf: SlotBuf::default(),
                la_ready: None,
                la_inflight: None,
                la_promoted_gen: None,
                la_queued: None,
                la_queued_wake: false,
                worker_job: ActiveJob::None,
                worker_rows: Vec::new(),
                worker_busy: false,
                stop: false,
                shrink_scratch: false,
                miss_raw: Vec::new(),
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
            lookahead_hits: AtomicU64::new(0),
            lookahead_misses: AtomicU64::new(0),
            lookahead_cancelled: AtomicU64::new(0),
            lookahead_discarded: AtomicU64::new(0),
            packed_batches: AtomicU64::new(0),
            packed_rows: AtomicU64::new(0),
        });

        // Open the Rocket Mode ring (SQPOLL auto-probe -> DEFER_TASKRUN fallback + fixed_file +
        // READ_FIXED over the 2 MiB DMA arena) inside the worker thread so SINGLE_ISSUER binds to
        // the submitter thread cleanly.
        let (init_tx, init_rx) = std::sync::mpsc::sync_channel::<Result<(), String>>(1);
        let w_shared = shared.clone();
        let worker =
            std::thread::Builder::new()
                .name("oxe-ple-io".into())
                .spawn(move || {
                    #[cfg(target_os = "linux")]
                    {
                        // SAFETY: SYS_gettid takes no arguments and returns this thread's kernel tid.
                        let tid = unsafe { libc::syscall(libc::SYS_gettid) as i32 };
                        w_shared.worker_tid.store(tid, Release);
                    }
                    let dma = dma;
                    // SAFETY: `dma` lives in this thread until after `ring` is dropped on exit.
                    let mut ring = match unsafe {
                        Ring::open_rocket(RING_ENTRIES, fd, dma.ptr, dma.len, None)
                    } {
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
                        let (
                            job,
                            req_rows,
                            mut raw_buf,
                            mut packed_buf,
                            mut miss_raw,
                            mut cache,
                            fmt,
                        ) = {
                            let mut st = w_shared.mu.lock().unwrap();
                            loop {
                                if st.shrink_scratch {
                                    st.shrink_scratch = false;
                                    scratch.shrink_packed();
                                }
                                if st.stop {
                                    return;
                                }
                                if !matches!(st.worker_job, ActiveJob::None) {
                                    break;
                                }
                                if st.la_queued.is_some() && st.la_queued_wake {
                                    let la = st.la_queued.take().unwrap();
                                    st.la_queued_wake = false;
                                    let pack_ok = st
                                        .pack_format
                                        .and_then(|f| packed_elems_checked(la.rows.len(), f.ne0));
                                    if let Some(need_elems) = pack_ok {
                                        if st.la_buf.packed.len() < need_elems {
                                            st.la_buf.packed.resize(need_elems, 0.0);
                                        }
                                        st.la_buf.is_packed = false;
                                        st.la_buf.packed_valid_elems = need_elems;
                                        st.worker_rows.clear();
                                        st.worker_rows.extend_from_slice(&la.rows);
                                        st.la_inflight = Some(la);
                                        st.la_promoted_gen = None;
                                        st.worker_job = ActiveJob::Lookahead { pack: true };
                                        st.worker_busy = true;
                                        break;
                                    }
                                    st.la_ready = None;
                                    st.la_buf.is_packed = false;
                                    w_shared.lookahead_discarded.fetch_add(1, Relaxed);
                                    continue;
                                }
                                st = w_shared.cv_worker.wait(st).unwrap();
                            }
                            let job = std::mem::replace(&mut st.worker_job, ActiveJob::None);
                            let req_rows = std::mem::take(&mut st.worker_rows);
                            let (raw_buf, packed_buf) = match &job {
                                ActiveJob::Foreground { .. } => (
                                    std::mem::take(&mut st.fg_buf.raw),
                                    std::mem::take(&mut st.fg_buf.packed),
                                ),
                                ActiveJob::Lookahead { .. } => {
                                    (Vec::new(), std::mem::take(&mut st.la_buf.packed))
                                }
                                ActiveJob::None => unreachable!(),
                            };
                            let miss_raw = std::mem::take(&mut st.miss_raw);
                            let cache = st.cache.take().expect("PLE RowCache missing in worker");
                            let fmt = st.pack_format;
                            (job, req_rows, raw_buf, packed_buf, miss_raw, cache, fmt)
                        };

                        let (err, cancelled, did_pack) = match job {
                            ActiveJob::Foreground { pack: true, .. } => {
                                if let Some(f) = fmt {
                                    let (e, c) = scratch.process_batch_packed(
                                        fd,
                                        base_offset,
                                        row_bytes,
                                        f,
                                        &mut ring,
                                        &dma,
                                        &mut cache,
                                        &req_rows,
                                        &mut packed_buf,
                                        &mut miss_raw,
                                        None,
                                        &w_shared,
                                    );
                                    (e, c, !e)
                                } else {
                                    (true, false, false)
                                }
                            }
                            ActiveJob::Foreground { pack: false, .. } => {
                                let e = scratch.process_batch(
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
                                (e, false, false)
                            }
                            ActiveJob::Lookahead { pack: true } => {
                                if let Some(f) = fmt {
                                    let (e, c) = scratch.process_batch_packed(
                                        fd,
                                        base_offset,
                                        row_bytes,
                                        f,
                                        &mut ring,
                                        &dma,
                                        &mut cache,
                                        &req_rows,
                                        &mut packed_buf,
                                        &mut miss_raw,
                                        Some(&w_shared.la_cancel_atomic),
                                        &w_shared,
                                    );
                                    (e, c, !e)
                                } else {
                                    (true, false, false)
                                }
                            }
                            ActiveJob::Lookahead { pack: false } | ActiveJob::None => {
                                (true, false, false)
                            }
                        };

                        let mut st = w_shared.mu.lock().unwrap();
                        st.cache = Some(cache);
                        st.miss_raw = miss_raw;
                        match job {
                            ActiveJob::Foreground { gen, .. } => {
                                if let Some(route) = &mut st.route {
                                    route.finish(scratch.miss_rows.is_empty(), err);
                                }
                                st.worker_rows = req_rows;
                                st.fg_buf.raw = raw_buf;
                                st.fg_buf.packed = packed_buf;
                                st.fg_buf.is_packed = did_pack;
                                st.fg_err = err;
                                st.fg_is_packed = did_pack;
                                st.fg_done_gen = gen;
                                st.worker_busy = false;
                                if did_pack {
                                    w_shared
                                        .packed_ptr_atomic
                                        .store(st.fg_buf.packed.as_ptr() as usize, Relaxed);
                                    w_shared
                                        .packed_len_atomic
                                        .store(st.fg_buf.packed_valid_elems, Relaxed);
                                    w_shared.raw_ptr_atomic.store(0, Relaxed);
                                    w_shared.raw_len_atomic.store(0, Relaxed);
                                    w_shared.packed_flag_atomic.store(true, Relaxed);
                                } else {
                                    w_shared
                                        .raw_ptr_atomic
                                        .store(st.fg_buf.raw.as_ptr() as usize, Relaxed);
                                    w_shared
                                        .raw_len_atomic
                                        .store(st.fg_buf.raw_valid_bytes, Relaxed);
                                    w_shared.packed_ptr_atomic.store(0, Relaxed);
                                    w_shared.packed_len_atomic.store(0, Relaxed);
                                    w_shared.packed_flag_atomic.store(false, Relaxed);
                                }
                                w_shared.batch_err_atomic.store(err, Relaxed);
                                w_shared.done_gen_atomic.store(gen, Release);
                                w_shared.cv_done.notify_all();
                            }
                            ActiveJob::Lookahead { .. } => {
                                st.worker_rows = req_rows;
                                st.la_buf.packed = packed_buf;
                                st.worker_busy = false;
                                let was_cancelled =
                                    cancelled || w_shared.la_cancel_atomic.load(Acquire);
                                if let Some(pgen) = st.la_promoted_gen.take() {
                                    st.la_inflight = None;
                                    st.la_buf.is_packed = did_pack;
                                    if !err && did_pack {
                                        let bs = &mut *st;
                                        std::mem::swap(&mut bs.fg_buf, &mut bs.la_buf);
                                        st.la_buf.is_packed = false;
                                        st.fg_err = false;
                                        st.fg_is_packed = true;
                                        w_shared
                                            .packed_ptr_atomic
                                            .store(st.fg_buf.packed.as_ptr() as usize, Relaxed);
                                        w_shared
                                            .packed_len_atomic
                                            .store(st.fg_buf.packed_valid_elems, Relaxed);
                                        w_shared.raw_ptr_atomic.store(0, Relaxed);
                                        w_shared.raw_len_atomic.store(0, Relaxed);
                                        w_shared.packed_flag_atomic.store(true, Relaxed);
                                        w_shared.batch_err_atomic.store(false, Relaxed);
                                        w_shared.lookahead_hits.fetch_add(1, Relaxed);
                                    } else {
                                        st.fg_err = true;
                                        st.fg_is_packed = false;
                                        w_shared.packed_ptr_atomic.store(0, Relaxed);
                                        w_shared.packed_len_atomic.store(0, Relaxed);
                                        w_shared.packed_flag_atomic.store(false, Relaxed);
                                        w_shared.batch_err_atomic.store(true, Relaxed);
                                    }
                                    st.fg_done_gen = pgen;
                                    w_shared.done_gen_atomic.store(pgen, Release);
                                } else if was_cancelled {
                                    st.la_inflight = None;
                                    st.la_buf.is_packed = false;
                                    w_shared.lookahead_cancelled.fetch_add(1, Relaxed);
                                } else if !err && did_pack {
                                    st.la_buf.is_packed = true;
                                    st.la_ready = st.la_inflight.take();
                                } else {
                                    st.la_inflight = None;
                                    st.la_buf.is_packed = false;
                                    w_shared.lookahead_discarded.fetch_add(1, Relaxed);
                                }
                                w_shared.cv_done.notify_all();
                            }
                            ActiveJob::None => {}
                        }
                    }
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

    pub fn set_pack_format(&self, fmt: PlePackFormat) {
        let mut st = self.shared.mu.lock().unwrap();
        st.pack_format = Some(fmt);
    }

    pub fn set_packed_mode(&self, mode: PlePackedMode) {
        self.shared.packed_mode.store(mode as u8, Release);
    }

    pub fn packed_mode(&self) -> PlePackedMode {
        PlePackedMode::from_u8(self.shared.packed_mode.load(Acquire))
    }

    /// Pin the `oxe-ple-io` worker thread to spare I/O CPUs disjoint from compute/DFlash2 teams
    /// (Linux `#512` policy). No-op on macOS or when `cpus` is empty.
    #[cfg(target_os = "linux")]
    pub fn set_io_cpus(&self, cpus: &[usize]) -> bool {
        if cpus.is_empty() {
            return false;
        }
        let tid = self.shared.worker_tid.load(Acquire);
        if tid <= 0 {
            return false;
        }
        // SAFETY: cpu_set_t is plain zero-initialized data; tid is this process's PLE worker thread.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            let mut any = false;
            for &c in cpus {
                if c < libc::CPU_SETSIZE as usize {
                    libc::CPU_SET(c, &mut set);
                    any = true;
                }
            }
            if !any {
                return false;
            }
            libc::sched_setaffinity(tid, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
        }
    }

    #[cfg(not(target_os = "linux"))]
    pub fn set_io_cpus(&self, _cpus: &[usize]) -> bool {
        false
    }

    pub fn stats(&self) -> PleStats {
        PleStats {
            lookups: self.shared.lookups.load(Relaxed),
            hits: self.shared.hits.load(Relaxed),
            unique_misses: self.shared.unique_misses.load(Relaxed),
            pages_read: self.shared.pages_read.load(Relaxed),
            inline_batches: self.shared.inline_batches.load(Relaxed),
            worker_wakeups: self.shared.worker_wakeups.load(Relaxed),
            lookahead_hits: self.shared.lookahead_hits.load(Relaxed),
            lookahead_misses: self.shared.lookahead_misses.load(Relaxed),
            lookahead_cancelled: self.shared.lookahead_cancelled.load(Relaxed),
            lookahead_discarded: self.shared.lookahead_discarded.load(Relaxed),
            packed_batches: self.shared.packed_batches.load(Relaxed),
            packed_rows: self.shared.packed_rows.load(Relaxed),
            packed_mode: self.packed_mode(),
            cache_cap_rows: self.cache_cap_rows,
            cache_bytes: self.cache_bytes,
        }
    }

    fn validate_rows(&self, rows: &[i32]) -> bool {
        rows.iter()
            .all(|&r| r >= 0 && (r as u64) < self.n_rows_total)
    }

    /// Stage chunk `N+1`'s PLE row IDs to prefetch and pack into FP32 on the background worker
    /// without preempting chunk `N`'s Layer 0 I/O. Starts immediately on chunk `N`'s lookahead
    /// hit, or right after chunk `N`'s foreground I/O finishes (hiding reads behind layers 1..39).
    /// Returns `0` if staged/already present, `1` if skipped (disabled/too large/no format), `-1` on invalid rows.
    pub fn arm_lookahead(&self, rows: &[i32]) -> c_int {
        self.enqueue_lookahead(rows, false)
    }

    /// Same as `arm_lookahead`, but wakes the worker immediately when idle (useful for explicit
    /// lookahead outside a preceding `launch` call, e.g. benchmarks/tests).
    pub fn prefetch_lookahead(&self, rows: &[i32]) -> c_int {
        self.enqueue_lookahead(rows, true)
    }

    fn enqueue_lookahead(&self, rows: &[i32], wake_now: bool) -> c_int {
        if rows.is_empty() {
            return 1;
        }
        if !self.validate_rows(rows) {
            return -1;
        }
        if self.packed_mode() == PlePackedMode::Off {
            return 1;
        }
        let h = hash_rows(rows);
        let mut st = self.shared.mu.lock().unwrap();
        let Some(fmt) = st.pack_format else {
            return 1;
        };
        if packed_elems_checked(rows.len(), fmt.ne0).is_none() {
            return 1;
        }
        if wake_now {
            if st.la_ready.as_ref().is_some_and(|r| r.matches(rows, h)) {
                return 0;
            }
            if st.la_inflight.as_ref().is_some_and(|r| r.matches(rows, h))
                && st.la_promoted_gen.is_none()
            {
                return 0;
            }
            if st.la_ready.take().is_some() {
                st.la_buf.is_packed = false;
                self.shared.lookahead_discarded.fetch_add(1, Relaxed);
            }
            if st.la_inflight.is_some() && st.la_promoted_gen.is_none() {
                self.shared.la_cancel_atomic.store(true, Release);
            }
        }
        st.la_queued = Some(LookaheadReq {
            rows: rows.to_vec(),
            rows_hash: h,
        });
        st.la_queued_wake = wake_now;
        self.shared.packed_dirty.store(true, Release);
        if wake_now && !st.worker_busy {
            self.shared.la_cancel_atomic.store(false, Release);
            self.shared.worker_wakeups.fetch_add(1, Relaxed);
            self.shared.cv_worker.notify_one();
        }
        0
    }

    /// Cancel any queued, completed-unconsumed, or unpromoted in-flight lookahead batch.
    pub fn cancel_lookahead(&self) {
        let mut st = self.shared.mu.lock().unwrap();
        st.la_queued = None;
        st.la_queued_wake = false;
        if st.la_ready.take().is_some() {
            st.la_buf.is_packed = false;
            self.shared.lookahead_discarded.fetch_add(1, Relaxed);
        }
        if st.worker_busy && st.la_inflight.is_some() && st.la_promoted_gen.is_none() {
            self.shared.la_cancel_atomic.store(true, Release);
            while st.worker_busy && st.la_inflight.is_some() && st.la_promoted_gen.is_none() {
                st = self.shared.cv_done.wait(st).unwrap();
            }
            self.shared.la_cancel_atomic.store(false, Release);
        }
    }

    /// True if any lookahead state or packed FP32 / miss-staging buffer may be allocated.
    pub fn packed_dirty(&self) -> bool {
        self.shared.packed_dirty.load(Acquire)
    }

    #[cfg(test)]
    fn packed_buffer_capacities(&self) -> (usize, usize, usize) {
        let st = self.shared.mu.lock().unwrap();
        (
            st.fg_buf.packed.capacity() * std::mem::size_of::<f32>(),
            st.la_buf.packed.capacity() * std::mem::size_of::<f32>(),
            st.miss_raw.capacity(),
        )
    }

    /// Cancel pending lookahead, wait for any active batch to drain, and release temporary packed
    /// FP32 and miss-staging buffers back to the OS (`MemorySwapMax=0` friendly).
    pub fn release_packed(&self) {
        if !self.shared.packed_dirty.load(Acquire) {
            return;
        }
        self.cancel_lookahead();
        let mut st = self.shared.mu.lock().unwrap();
        while st.worker_busy {
            st = self.shared.cv_done.wait(st).unwrap();
        }
        st.fg_buf.packed = Vec::new();
        st.fg_buf.packed_valid_elems = 0;
        st.fg_buf.is_packed = false;
        st.la_buf.packed = Vec::new();
        st.la_buf.packed_valid_elems = 0;
        st.la_buf.is_packed = false;
        st.miss_raw = Vec::new();
        st.fg_is_packed = false;
        st.shrink_scratch = true;
        self.shared.packed_flag_atomic.store(false, Relaxed);
        self.shared.packed_ptr_atomic.store(0, Relaxed);
        self.shared.packed_len_atomic.store(0, Relaxed);
        if st.la_queued.is_none() && st.la_ready.is_none() && st.la_inflight.is_none() {
            self.shared.packed_dirty.store(false, Release);
        }
    }

    /// Submit `rows` for async prefetch (called by `ith == 0` before Layer 0).
    ///
    /// Priority order:
    /// 1. Exact match against in-flight lookahead -> promote to foreground (zero restart).
    /// 2. Exact match against ready packed lookahead -> zero-copy buffer swap + immediately wake
    ///    any queued chunk `N+2` lookahead so it overlaps ALL 40 layers of chunk `N+1`.
    /// 3. Inline all-hit fast path for small decode/verify batches (`<= INLINE_HIT_MAX_ROWS`).
    /// 4. Background worker (`oxe-ple-io`): `io_uring` `O_DIRECT` + Clock row cache, packed into
    ///    FP32 directly when `OXE_QWEN4_PLE_PACKED=on` and format is configured.
    pub fn launch(&self, rows: &[i32]) -> c_int {
        if rows.is_empty() {
            return 0;
        }
        if !self.validate_rows(rows) {
            return -1;
        }
        let need_bytes = match rows.len().checked_mul(self.row_bytes) {
            Some(b) => b,
            None => return -1,
        };
        let h = hash_rows(rows);
        let mode = self.packed_mode();
        let mut st = self.shared.mu.lock().unwrap();
        // If a previous foreground graph aborted mid-Layer 0, finish draining it before reusing buffers.
        while st.fg_done_gen < st.fg_req_gen {
            st = self.shared.cv_done.wait(st).unwrap();
        }
        // Check if an unpromoted lookahead is running on the worker.
        if st.worker_busy && st.la_inflight.is_some() && st.la_promoted_gen.is_none() {
            if st
                .la_inflight
                .as_ref()
                .is_some_and(|la| la.matches(rows, h))
            {
                st.fg_req_gen += 1;
                let gen = st.fg_req_gen;
                st.la_promoted_gen = Some(gen);
                if st.la_queued.is_some() {
                    st.la_queued_wake = true;
                }
                self.shared.la_cancel_atomic.store(false, Release);
                self.shared.cur_gen_atomic.store(gen, Release);
                return 0;
            }
            // Sequence diverged: cancel stale lookahead and wait for clean CQE drain.
            self.shared.la_cancel_atomic.store(true, Release);
            while st.worker_busy {
                st = self.shared.cv_done.wait(st).unwrap();
            }
            self.shared.la_cancel_atomic.store(false, Release);
            self.shared.lookahead_misses.fetch_add(1, Relaxed);
        } else if st.worker_busy {
            // Defensive: wait for any unexpected lingering worker job.
            while st.worker_busy {
                st = self.shared.cv_done.wait(st).unwrap();
            }
        }

        // Exact match against an already-completed packed lookahead buffer: zero-copy swap!
        if st.la_ready.as_ref().is_some_and(|la| la.matches(rows, h)) {
            st.la_ready = None;
            let bs = &mut *st;
            std::mem::swap(&mut bs.fg_buf, &mut bs.la_buf);
            st.la_buf.is_packed = false;
            st.fg_req_gen += 1;
            let gen = st.fg_req_gen;
            st.fg_done_gen = gen;
            st.fg_err = false;
            st.fg_is_packed = true;
            self.shared.lookahead_hits.fetch_add(1, Relaxed);
            self.shared
                .packed_ptr_atomic
                .store(st.fg_buf.packed.as_ptr() as usize, Relaxed);
            self.shared
                .packed_len_atomic
                .store(st.fg_buf.packed_valid_elems, Relaxed);
            self.shared.raw_ptr_atomic.store(0, Relaxed);
            self.shared.raw_len_atomic.store(0, Relaxed);
            self.shared.packed_flag_atomic.store(true, Relaxed);
            self.shared.batch_err_atomic.store(false, Relaxed);
            self.shared.done_gen_atomic.store(gen, Release);
            self.shared.cur_gen_atomic.store(gen, Release);
            // Start chunk N+2 right now so it overlaps ALL 40 layers (0..39) of chunk N+1!
            if st.la_queued.is_some() {
                st.la_queued_wake = true;
                self.shared.la_cancel_atomic.store(false, Release);
                self.shared.worker_wakeups.fetch_add(1, Relaxed);
                self.shared.cv_worker.notify_one();
            }
            return 0;
        }
        if st.la_ready.take().is_some() {
            st.la_buf.is_packed = false;
            self.shared.lookahead_misses.fetch_add(1, Relaxed);
        }

        let bs = &mut *st;
        let probe = bs.route.as_mut().is_none_or(|r| r.begin(rows.len()));
        if rows.len() <= INLINE_HIT_MAX_ROWS && probe {
            if bs.fg_buf.raw.len() < need_bytes {
                bs.fg_buf.raw.resize(need_bytes, 0);
            }
            let mut all_hit = false;
            if let Some(cache) = bs.cache.as_mut() {
                if cache.capacity() > 0 {
                    all_hit = true;
                    for (out_idx, &r_i32) in rows.iter().enumerate() {
                        if let Some(cached) = cache.get(r_i32 as u32) {
                            let dst = out_idx * self.row_bytes;
                            bs.fg_buf.raw[dst..dst + self.row_bytes].copy_from_slice(cached);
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
                bs.fg_req_gen += 1;
                let gen = bs.fg_req_gen;
                bs.fg_done_gen = gen;
                bs.fg_err = false;
                bs.fg_is_packed = false;
                bs.fg_buf.is_packed = false;
                bs.fg_buf.raw_valid_bytes = need_bytes;
                self.shared
                    .raw_ptr_atomic
                    .store(bs.fg_buf.raw.as_ptr() as usize, Relaxed);
                self.shared.raw_len_atomic.store(need_bytes, Relaxed);
                self.shared.packed_ptr_atomic.store(0, Relaxed);
                self.shared.packed_len_atomic.store(0, Relaxed);
                self.shared.packed_flag_atomic.store(false, Relaxed);
                self.shared.batch_err_atomic.store(false, Relaxed);
                self.shared.done_gen_atomic.store(gen, Release);
                self.shared.cur_gen_atomic.store(gen, Release);
                if bs.la_queued.is_some() {
                    bs.la_queued_wake = true;
                    self.shared.la_cancel_atomic.store(false, Release);
                    self.shared.worker_wakeups.fetch_add(1, Relaxed);
                    self.shared.cv_worker.notify_one();
                }
                return 0;
            }
        }

        let pack_elems = if mode == PlePackedMode::On && rows.len() > INLINE_HIT_MAX_ROWS {
            bs.pack_format
                .and_then(|f| packed_elems_checked(rows.len(), f.ne0))
        } else {
            None
        };
        let pack = if let Some(need_elems) = pack_elems {
            if bs.fg_buf.packed.len() < need_elems {
                bs.fg_buf.packed.resize(need_elems, 0.0);
            }
            bs.fg_buf.packed_valid_elems = need_elems;
            bs.fg_buf.is_packed = false;
            self.shared.packed_dirty.store(true, Release);
            true
        } else {
            if bs.fg_buf.raw.len() < need_bytes {
                bs.fg_buf.raw.resize(need_bytes, 0);
            }
            bs.fg_buf.raw_valid_bytes = need_bytes;
            bs.fg_buf.is_packed = false;
            false
        };
        bs.worker_rows.clear();
        bs.worker_rows.extend_from_slice(rows);
        bs.fg_req_gen += 1;
        let gen = bs.fg_req_gen;
        bs.worker_job = ActiveJob::Foreground { gen, pack };
        bs.worker_busy = true;
        if bs.la_queued.is_some() {
            bs.la_queued_wake = true;
            self.shared.la_cancel_atomic.store(false, Release);
        }
        self.shared.cur_gen_atomic.store(gen, Release);
        self.shared.worker_wakeups.fetch_add(1, Relaxed);
        self.shared.cv_worker.notify_one();
        0
    }

    /// Await completion of the active batch and return the packed FP32 buffer if packed.
    ///
    /// Returns:
    /// - `0` with `*packed_out` set to contiguous FP32 `[n_rows * ne0]` rows (valid until next `launch` / `release_packed`).
    /// - `1` with `*packed_out = null` if the batch succeeded in raw mode (caller should call `wait_ready`).
    /// - `-1` on I/O, dequant, or bounds error (caller should fall back to mmap).
    ///
    /// # Safety
    /// `packed_out` must be a valid non-null writable pointer.
    pub unsafe fn wait_packed(&self, n_rows: usize, packed_out: *mut *const f32) -> c_int {
        if n_rows == 0 {
            *packed_out = std::ptr::null();
            return 1;
        }
        let target = self.shared.cur_gen_atomic.load(Acquire);
        if self.shared.done_gen_atomic.load(Acquire) >= target {
            if self.shared.batch_err_atomic.load(Relaxed) {
                *packed_out = std::ptr::null();
                return -1;
            }
            if !self.shared.packed_flag_atomic.load(Relaxed) {
                *packed_out = std::ptr::null();
                return 1;
            }
            let ptr = self.shared.packed_ptr_atomic.load(Relaxed) as *const f32;
            let len = self.shared.packed_len_atomic.load(Relaxed);
            if ptr.is_null() {
                *packed_out = std::ptr::null();
                return -1;
            }
            let st_ok = {
                // Only valid if caller asks for <= packed_valid_elems. We validate against `len`.
                let ne0 = self
                    .shared
                    .mu
                    .try_lock()
                    .ok()
                    .and_then(|st| st.pack_format.map(|f| f.ne0));
                if let Some(ne0) = ne0 {
                    packed_elems_checked(n_rows, ne0).is_some_and(|need| len >= need)
                } else {
                    len >= n_rows
                }
            };
            if !st_ok {
                *packed_out = std::ptr::null();
                return -1;
            }
            *packed_out = ptr;
            return 0;
        }
        let mut st = self.shared.mu.lock().unwrap();
        while st.fg_done_gen < target {
            st = self.shared.cv_done.wait(st).unwrap();
        }
        if st.fg_err {
            *packed_out = std::ptr::null();
            return -1;
        }
        if !st.fg_is_packed {
            *packed_out = std::ptr::null();
            return 1;
        }
        let Some(fmt) = st.pack_format else {
            *packed_out = std::ptr::null();
            return -1;
        };
        let Some(need) = packed_elems_checked(n_rows, fmt.ne0) else {
            *packed_out = std::ptr::null();
            return -1;
        };
        if st.fg_buf.packed_valid_elems < need || st.fg_buf.packed.len() < need {
            *packed_out = std::ptr::null();
            return -1;
        }
        *packed_out = st.fg_buf.packed.as_ptr();
        0
    }

    /// Await completion of the active raw batch (called by all graph threads at Layer 1).
    ///
    /// # Safety
    /// `raw_out` must be a valid non-null writable pointer. The returned pointer stays valid
    /// until the next `launch` call.
    pub unsafe fn wait_ready(&self, n_rows: usize, raw_out: *mut *const u8) -> c_int {
        if n_rows == 0 {
            *raw_out = std::ptr::null();
            return 0;
        }
        let Some(need_bytes) = n_rows.checked_mul(self.row_bytes) else {
            *raw_out = std::ptr::null();
            return -1;
        };
        let target = self.shared.cur_gen_atomic.load(Acquire);
        if self.shared.done_gen_atomic.load(Acquire) >= target {
            if self.shared.batch_err_atomic.load(Relaxed)
                || self.shared.packed_flag_atomic.load(Relaxed)
            {
                *raw_out = std::ptr::null();
                return -1;
            }
            if self.shared.raw_len_atomic.load(Relaxed) < need_bytes {
                *raw_out = std::ptr::null();
                return -1;
            }
            *raw_out = self.shared.raw_ptr_atomic.load(Relaxed) as *const u8;
            return 0;
        }
        let mut st = self.shared.mu.lock().unwrap();
        while st.fg_done_gen < target {
            st = self.shared.cv_done.wait(st).unwrap();
        }
        if st.fg_err || st.fg_is_packed || st.fg_buf.raw_valid_bytes < need_bytes {
            *raw_out = std::ptr::null();
            return -1;
        }
        *raw_out = st.fg_buf.raw.as_ptr();
        0
    }

    /// C callback trampoline for `fg_model_set_ple_fn`.
    pub fn callback() -> PleIoFn {
        ple_io_trampoline
    }
}

impl Drop for PleIo {
    fn drop(&mut self) {
        self.shared.la_cancel_atomic.store(true, Release);
        {
            let mut st = self.shared.mu.lock().unwrap();
            st.stop = true;
            st.la_queued = None;
            st.la_queued_wake = false;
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
        FG_PLE_WAIT_PACKED => {
            if raw_out.is_null() {
                return -1;
            }
            let mut fptr: *const f32 = std::ptr::null();
            let rc = ple.wait_packed(n, &mut fptr);
            *raw_out = fptr.cast();
            rc
        }
        FG_PLE_ARM_LOOKAHEAD => {
            if ith != 0 {
                return 0;
            }
            if n == 0 {
                return 1;
            }
            if rows.is_null() {
                return -1;
            }
            let slice = std::slice::from_raw_parts(rows, n);
            ple.arm_lookahead(slice)
        }
        FG_PLE_CANCEL_LOOKAHEAD => {
            if ith == 0 {
                ple.cancel_lookahead();
            }
            0
        }
        FG_PLE_RELEASE_PACKED => {
            if ith == 0 {
                ple.release_packed();
            }
            0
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

    #[test]
    fn ple_io_packed_lookahead_dedup_divergence_cancel_and_release() {
        unsafe extern "C" fn test_f32_dequant(
            ggml_ty: c_int,
            ne0: i64,
            src: *const u8,
            dst: *mut f32,
            n_rows: i64,
        ) -> c_int {
            if ggml_ty != 0 || ne0 <= 0 || n_rows < 0 || src.is_null() || dst.is_null() {
                return -1;
            }
            let bytes = (ne0 as usize) * (n_rows as usize) * std::mem::size_of::<f32>();
            std::ptr::copy_nonoverlapping(src, dst.cast::<u8>(), bytes);
            0
        }

        let dir = direct_scratch_dir("packed-la");
        let path = dir.join("ple_f32.bin");
        let base_offset = 193u64;
        let ne0 = 32i64;
        let row_bytes = (ne0 as usize) * 4;
        let n_rows_total = 4096u64;
        let total_len = base_offset as usize + (n_rows_total as usize) * row_bytes;
        let mut file_data = vec![0u8; total_len];
        for r in 0..n_rows_total as usize {
            let off = base_offset as usize + r * row_bytes;
            for k in 0..ne0 as usize {
                let v = (r as f32) * 0.25 + (k as f32) * 0.001 - 1.5;
                file_data[off + k * 4..off + k * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::File::create(&path)
            .unwrap()
            .write_all(&file_data)
            .unwrap();

        let ple = match PleIo::open(
            &path,
            base_offset,
            total_len as u64,
            row_bytes,
            n_rows_total,
            32 << 10,
        ) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("O_DIRECT/io_uring unsupported here ({e}); skipping");
                let _ = std::fs::remove_dir_all(&dir);
                return;
            }
        };
        ple.set_pack_format(PlePackFormat {
            ggml_ty: 0,
            ne0,
            dequant_fn: test_f32_dequant,
        });
        ple.set_packed_mode(PlePackedMode::Auto);

        let check_packed = |batch: &[i32], expect_packed: bool, label: &str| {
            let mut pp: *const f32 = std::ptr::null();
            let prc = unsafe { ple.wait_packed(batch.len(), &mut pp) };
            if expect_packed {
                assert_eq!(prc, 0, "{label}: expected packed hit");
                assert!(!pp.is_null(), "{label}: null packed ptr");
                let got = unsafe { std::slice::from_raw_parts(pp, batch.len() * ne0 as usize) };
                for (i, &r) in batch.iter().enumerate() {
                    let off = base_offset as usize + (r as usize) * row_bytes;
                    let exp = &file_data[off..off + row_bytes];
                    let got_bytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(
                            got.as_ptr().add(i * ne0 as usize).cast(),
                            row_bytes,
                        )
                    };
                    assert_eq!(got_bytes, exp, "{label}: mismatch at i={i} row={r}");
                }
            } else {
                assert_eq!(prc, 1, "{label}: expected non-packed fallback");
                let mut rp: *const u8 = std::ptr::null();
                assert_eq!(unsafe { ple.wait_ready(batch.len(), &mut rp) }, 0);
                let got = unsafe { std::slice::from_raw_parts(rp, batch.len() * row_bytes) };
                for (i, &r) in batch.iter().enumerate() {
                    let off = base_offset as usize + (r as usize) * row_bytes;
                    assert_eq!(
                        &got[i * row_bytes..(i + 1) * row_bytes],
                        &file_data[off..off + row_bytes]
                    );
                }
            }
        };

        let make_batch = |seed: i32, len: usize| -> Vec<i32> {
            (0..len)
                .map(|i| {
                    if i % 4 == 0 {
                        (seed + (i as i32 / 4) % 16) % n_rows_total as i32
                    } else if i % 7 == 0 {
                        (n_rows_total - 1) as i32
                    } else {
                        (seed * 31 + i as i32 * 17) % n_rows_total as i32
                    }
                })
                .collect()
        };

        let c0 = make_batch(1, 320);
        let c1 = make_batch(5, 320);
        let c2 = make_batch(9, 320);

        // 1. Multi-chunk Auto pipeline: arm C1 before C0, arm C2 before C1.
        assert_eq!(ple.arm_lookahead(&c1), 0);
        assert_eq!(ple.launch(&c0), 0);
        check_packed(&c0, false, "c0_raw");
        std::thread::sleep(std::time::Duration::from_millis(15));
        assert_eq!(ple.arm_lookahead(&c2), 0);
        assert_eq!(ple.launch(&c1), 0);
        check_packed(&c1, true, "c1_packed");
        std::thread::sleep(std::time::Duration::from_millis(15));
        assert_eq!(ple.launch(&c2), 0);
        check_packed(&c2, true, "c2_packed");
        let s = ple.stats();
        assert_eq!(s.lookahead_hits, 2, "expected 2 lookahead hits: {s:?}");
        assert_eq!(s.packed_batches, 2, "expected 2 packed batches: {s:?}");

        // 2. Diverged sequence mid-prefetch: falls back cleanly without stale bytes.
        let c_stale = make_batch(13, 1500);
        let c_actual = make_batch(21, 300);
        assert_eq!(ple.prefetch_lookahead(&c_stale), 0);
        assert_eq!(ple.launch(&c_actual), 0);
        check_packed(&c_actual, false, "diverged_actual");

        // 3. Cancellation mid-prefetch drains cleanly and leaves zero stale ready state.
        let c_cancel = make_batch(33, 2048);
        assert_eq!(ple.prefetch_lookahead(&c_cancel), 0);
        ple.cancel_lookahead();
        assert_eq!(ple.launch(&c_cancel), 0);
        check_packed(&c_cancel, false, "after_cancel");

        // 4. Off mode refuses lookahead and keeps raw path.
        ple.set_packed_mode(PlePackedMode::Off);
        assert_eq!(ple.arm_lookahead(&c1), 1);
        assert_eq!(ple.launch(&c1), 0);
        check_packed(&c1, false, "off_mode");

        // 5. Release packed buffers frees memory cleanly and subsequent raw batch works.
        ple.release_packed();
        assert_eq!(ple.launch(&c0[..16]), 0);
        check_packed(&c0[..16], false, "post_release_decode");

        // 6. Test set_io_cpus empty/valid path does not panic or fail unexpectedly.
        assert!(!ple.set_io_cpus(&[]));

        drop(ple);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ple_io_mode_on_single_chunk_marks_dirty_and_releases_packed_buffers() {
        unsafe extern "C" fn test_f32_dequant(
            ggml_ty: c_int,
            ne0: i64,
            src: *const u8,
            dst: *mut f32,
            n_rows: i64,
        ) -> c_int {
            if ggml_ty != 0 || ne0 <= 0 || n_rows < 0 || src.is_null() || dst.is_null() {
                return -1;
            }
            let bytes = (ne0 as usize) * (n_rows as usize) * std::mem::size_of::<f32>();
            std::ptr::copy_nonoverlapping(src, dst.cast::<u8>(), bytes);
            0
        }

        let dir = direct_scratch_dir("single-chunk-release");
        let path = dir.join("ple_f32.bin");
        let ne0 = 32i64;
        let row_bytes = (ne0 as usize) * 4;
        let n_rows_total = 1024u64;
        let total_len = (n_rows_total as usize) * row_bytes;
        let mut file_data = vec![0u8; total_len];
        for r in 0..n_rows_total as usize {
            for k in 0..ne0 as usize {
                let v = (r as f32) * 0.5 + (k as f32) * 0.01;
                let off = r * row_bytes + k * 4;
                file_data[off..off + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        std::fs::File::create(&path)
            .unwrap()
            .write_all(&file_data)
            .unwrap();

        let ple = match PleIo::open(&path, 0, total_len as u64, row_bytes, n_rows_total, 4096) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("O_DIRECT/io_uring unsupported here ({e}); skipping");
                let _ = std::fs::remove_dir_all(&dir);
                return;
            }
        };
        ple.set_pack_format(PlePackFormat {
            ggml_ty: 0,
            ne0,
            dequant_fn: test_f32_dequant,
        });

        // Auto single-chunk keeps packed_dirty false and allocates zero packed buffers.
        ple.set_packed_mode(PlePackedMode::Auto);
        let batch: Vec<i32> = (0..(INLINE_HIT_MAX_ROWS + 64) as i32).collect();
        assert_eq!(ple.launch(&batch), 0);
        let mut rp: *const u8 = std::ptr::null();
        assert_eq!(unsafe { ple.wait_ready(batch.len(), &mut rp) }, 0);
        assert!(!ple.packed_dirty());
        assert_eq!(ple.packed_buffer_capacities(), (0, 0, 0));

        // On single-chunk (NO arm_lookahead call!) allocates foreground packed + miss_raw
        // buffers and MUST mark packed_dirty so release_packed frees them cleanly.
        ple.set_packed_mode(PlePackedMode::On);
        let cold_batch: Vec<i32> = (500..(500 + INLINE_HIT_MAX_ROWS + 64) as i32).collect();
        assert_eq!(ple.launch(&cold_batch), 0);
        let mut pp: *const f32 = std::ptr::null();
        assert_eq!(unsafe { ple.wait_packed(cold_batch.len(), &mut pp) }, 0);
        assert!(!pp.is_null());
        assert!(ple.packed_dirty());
        let (fg_cap, _la_cap, miss_cap) = ple.packed_buffer_capacities();
        assert!(fg_cap >= cold_batch.len() * row_bytes);
        assert!(miss_cap > 0);

        ple.release_packed();
        assert!(!ple.packed_dirty());
        assert_eq!(ple.packed_buffer_capacities(), (0, 0, 0));

        drop(ple);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
