//! 100% Bit-Exact NVMe-Paged QSA KV Cache for 1M-Context Qwen4-35B-A3B.
//!
//! # Architecture
//! Qwen4-35B-A3B has 30 `O(1)` Gated DeltaNet recurrent layers and only 10 QSA attention layers
//! (`H_kv = 2, D = 256`). Each QSA layer's pooled-4 Indexer-K (`pk_l`, `IDX_D = 128` F16) costs
//! `64 B/tok/layer` (`640 B/tok` across all 10 layers = `~610 MiB` at `1,000,000` tokens or
//! `640 MiB` at `1,048,576` tokens), and at every step QSA attends ONLY to the exact `top-2048`
//! positions selected by `pk_l`.
//!
//! Keeping `pk_l` 100% in RAM while paging cold `Q8_0` K + `Q4_0`/`Q8_0` V pages to an unlinked
//! 4 KiB-aligned NVMe backing file (`O_DIRECT` + `io_uring` `IORING_OP_READ_FIXED` + bounded
//! RAM hot-page Clock cache) is **mathematically 100% bit-exact (0-ULP)** to keeping all `1M`
//! tokens of K/V in `8–19 GiB` RAM.
//!
//! # Sector Layout (Pool-Aligned 4 KiB Sectors + Contiguous Extent Striping)
//! `fg_qsa_select_op` selects scattered `KPOOL = 4`-token pools across up to 1M-token contexts.
//! Each QSA layer stores fixed-size sectors of `tokens_per_page` (default `4` = `QWEN4_KPOOL`)
//! tokens in a single 4 KiB-aligned `O_DIRECT` sector:
//! - `[0 .. tokens_per_page * k_row_bytes)`: contiguous K rows (exact `k_l` row format)
//! - `[tokens_per_page * k_row_bytes .. + tokens_per_page * v_row_bytes)`: contiguous V rows
//! - trailing zero padding up to `page_bytes = payload.next_multiple_of(4096)`
//!   (e.g. `4` tokens × `(544 B Q8_0 K + 288 B Q4_0 V) = 3,328 B -> 4,096 B = 4 KiB`, cutting
//!   scattered 1M-context NVMe read traffic `~4×` vs 16-token / 16 KiB pages while fitting `4×`
//!   more distinct selected pools in the same bounded RAM Clock cache!).
//!
//! File offsets use contiguous per-layer extent stripes of `STRIPE_SECTORS` (`32` sectors = `128`
//! tokens = `128 KiB` per layer per stripe):
//! `stripe = page_id / STRIPE_SECTORS; in_stripe = page_id % STRIPE_SECTORS;`
//! `file_off = ((stripe * n_layers + layer) * STRIPE_SECTORS + in_stripe) * page_bytes`.
//! Adjacent sector misses in the same layer coalesce into a single contiguous `io_uring READ_FIXED`
//! op while still growing linearly with active context length and allowing atomic `truncate_to(pos)`
//! to reclaim NVMe space via `ftruncate`.

#[path = "page_release.rs"]
mod page_release;
pub use page_release::{PageAdmission, PageRelease};

use crate::uring::Ring;
use std::ffi::{c_int, c_void, CString};
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// Page alignment required for `O_DIRECT` and `io_uring` `READ_FIXED`.
pub const PAGE_ALIGN: usize = 4096;
/// Default number of tokens packed per 4 KiB-aligned K+V sector (`4` tokens = `QWEN4_KPOOL`,
/// `3,328 B -> 4,096 B` single 4 KiB `O_DIRECT` sector for `Q8_0` K / `Q4_0` V).
pub const DEFAULT_TOKENS_PER_PAGE: usize = QWEN4_KPOOL;
/// Default `io_uring` gather batch depth (`512` sectors × `4 KiB` = `2 MiB` = one full `top-2048`
/// QSA gather in a single batch, while leaving generous headroom inside default `8 MiB RLIMIT_MEMLOCK`).
pub const DEFAULT_DMA_BATCH_PAGES: usize = 512;
/// Number of consecutive sectors stored contiguously per layer inside each extent stripe
/// (`32` sectors × `4` tokens = `128` tokens = `128 KiB` contiguous extent per layer).
pub const STRIPE_SECTORS: u64 = 32;
/// Maximum contiguous bytes merged into one coalesced `io_uring READ_FIXED` op (`256 KiB`).
const MAX_COALESCE_BYTES: usize = 256 << 10;
/// Qwen4-35B-A3B QSA constants (used for RAM budget estimates and defaults).
pub const QWEN4_35B_QSA_LAYERS: usize = 10;
pub const QWEN4_K_ROW_Q8_0: usize = 544; // 512 vals / 32 * 34 B
pub const QWEN4_V_ROW_Q4_0: usize = 288; // 512 vals / 32 * 18 B
pub const QWEN4_V_ROW_Q8_0: usize = 544; // 512 vals / 32 * 34 B
pub const QWEN4_IDX_D: usize = 128;
pub const QWEN4_KPOOL: usize = 4;
pub const QWEN4_IK_RING: usize = 32;

const EMPTY_KEY: u64 = u64::MAX;
const EMPTY_SLOT: u32 = u32::MAX;
const MAX_DMA_BUF_BYTES: usize = 2 << 20;

static NEXT_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

pub use gguf::qwen4::{parse_nvme_kv_mode, NvmeKvMode, AUTO_ACTIVATE_MIN_CTX, DEFAULT_CACHE_BYTES};

/// Configuration for [`QsaKvPager`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QsaKvPagerConfig {
    /// Number of QSA attention layers (e.g. `10` for Qwen4-35B-A3B).
    pub n_layers: usize,
    /// Logical maximum context length (for RAM budget accounting and bounds checking).
    pub n_ctx: usize,
    /// Quantized K row size in bytes per token (`HEAD_D * N_HEAD_KV`, e.g. `544` for `Q8_0`).
    pub k_row_bytes: usize,
    /// Quantized V row size in bytes per token (`HEAD_D * N_HEAD_KV`, e.g. `288` for `Q4_0`, `544` for `Q8_0`).
    pub v_row_bytes: usize,
    /// Tokens stored per 4 KiB-aligned page (must be `>= 1`, default `16`).
    pub tokens_per_page: usize,
    /// Bounded RAM hot-page Clock cache budget in bytes (default `256 MiB`).
    pub cache_bytes: usize,
    /// Optional explicit cap on cached pages (overrides `cache_bytes / page_bytes` when `Some`,
    /// useful for deterministic stress tests such as a 2-page RAM cache).
    pub max_cached_pages: Option<usize>,
    /// Directory for the unlinked NVMe backing file (`None` -> `std::env::temp_dir()`).
    pub page_dir: Option<PathBuf>,
    /// Attempt `O_DIRECT` on the backing file (falls back cleanly to buffered `pread`/`pwrite` if unsupported).
    pub use_direct_io: bool,
    /// Attempt `io_uring` `Ring::open_rocket` with `IORING_OP_READ_FIXED` (falls back cleanly to `pread`).
    pub use_io_uring: bool,
    /// Maximum pages gathered in one `io_uring` batch (default `128`, capped to `4 MiB` DMA buffer).
    pub dma_batch_pages: usize,
}

impl QsaKvPagerConfig {
    /// Standard Qwen4-35B-A3B configuration (`10` QSA layers, `Q8_0` K + `Q4_0` or `Q8_0` V).
    pub fn qwen4_35b(n_ctx: usize, kv_v_q4: bool) -> Self {
        Self {
            n_layers: QWEN4_35B_QSA_LAYERS,
            n_ctx,
            k_row_bytes: QWEN4_K_ROW_Q8_0,
            v_row_bytes: if kv_v_q4 {
                QWEN4_V_ROW_Q4_0
            } else {
                QWEN4_V_ROW_Q8_0
            },
            tokens_per_page: DEFAULT_TOKENS_PER_PAGE,
            cache_bytes: DEFAULT_CACHE_BYTES,
            max_cached_pages: None,
            page_dir: None,
            use_direct_io: true,
            use_io_uring: true,
            dma_batch_pages: DEFAULT_DMA_BATCH_PAGES,
        }
    }

    /// Bytes of K payload inside one page.
    #[inline]
    pub fn k_page_bytes(&self) -> usize {
        self.tokens_per_page * self.k_row_bytes
    }

    /// Bytes of V payload inside one page.
    #[inline]
    pub fn v_page_bytes(&self) -> usize {
        self.tokens_per_page * self.v_row_bytes
    }

    /// Unpadded K + V payload bytes per page.
    #[inline]
    pub fn payload_bytes(&self) -> usize {
        self.k_page_bytes() + self.v_page_bytes()
    }

    /// 4 KiB-aligned page size on NVMe and in the hot-page Clock cache.
    #[inline]
    pub fn page_bytes(&self) -> usize {
        self.payload_bytes().max(1).next_multiple_of(PAGE_ALIGN)
    }

    /// Effective number of cached pages in the bounded RAM Clock cache.
    #[inline]
    pub fn effective_cached_pages(&self) -> usize {
        if let Some(n) = self.max_cached_pages {
            return n.max(1);
        }
        let pb = self.page_bytes();
        (self.cache_bytes / pb).max(2)
    }

    /// Effective `io_uring` gather batch depth in pages (bounded to `<= 4 MiB` so `READ_FIXED`
    /// succeeds inside default `8 MiB` `RLIMIT_MEMLOCK`).
    #[inline]
    pub fn effective_dma_batch_pages(&self) -> usize {
        let pb = self.page_bytes();
        let max_by_memlock = (MAX_DMA_BUF_BYTES / pb).max(1);
        self.dma_batch_pages.clamp(1, max_by_memlock)
    }
}

/// Check the nearest existing ancestor to avoid putting the backing file in RAM.
pub(crate) fn is_ram_backed_fs(path: &Path) -> bool {
    #[cfg(target_os = "linux")]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        const TMPFS_MAGIC: i64 = 0x0102_1994;
        const RAMFS_MAGIC: i64 = 0x8584_58f6;
        let mut cur = path;
        while !cur.exists() {
            let Some(parent) = cur.parent() else {
                return false;
            };
            if parent == cur {
                return false;
            }
            cur = parent;
        }
        let Ok(cpath) = CString::new(cur.as_os_str().as_bytes()) else {
            return false;
        };
        let mut st: libc::statfs = unsafe { std::mem::zeroed() };
        // SAFETY: `cpath` is a NUL-terminated path and `st` is valid writable memory.
        if unsafe { libc::statfs(cpath.as_ptr(), &mut st) } != 0 {
            return false;
        }
        let ftype = st.f_type as i64;
        ftype == TMPFS_MAGIC || ftype == RAMFS_MAGIC
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        false
    }
}

/// Select a disk-backed default directory for QSA KV paging, never choosing a RAM-backed `tmpfs`.
fn resolve_default_disk_page_dir() -> Option<PathBuf> {
    let mut candidates: Vec<(PathBuf, bool)> = Vec::new();
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
        candidates.push((PathBuf::from(xdg).join("oxe").join("qsa-kv"), true));
    } else if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        candidates.push((
            PathBuf::from(home)
                .join(".cache")
                .join("oxe")
                .join("qsa-kv"),
            true,
        ));
    }
    candidates.push((PathBuf::from("/var/tmp"), false));
    candidates.push((std::env::temp_dir(), false));
    for (dir, create) in candidates {
        if is_ram_backed_fs(&dir) {
            continue;
        }
        if create {
            if std::fs::create_dir_all(&dir).is_err() || is_ram_backed_fs(&dir) {
                continue;
            }
        } else if !dir.is_dir() {
            continue;
        }
        return Some(dir);
    }
    None
}

pub fn config_from_env(
    n_layers: usize,
    n_ctx: usize,
    k_row_bytes: usize,
    v_row_bytes: usize,
    page_dir_override: Option<PathBuf>,
) -> Result<Option<QsaKvPagerConfig>, String> {
    let mode_val = std::env::var("OXE_QWEN4_NVME_KV").ok();
    if !parse_nvme_kv_mode(mode_val.as_deref()).active(n_ctx) {
        return Ok(None);
    }
    let env_dir = std::env::var("OXE_QWEN4_KV_PAGE_DIR")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let explicit_dir = page_dir_override.or(env_dir);
    let page_dir = match explicit_dir {
        Some(dir) if is_ram_backed_fs(&dir) => {
            return Err(format!(
                "{} is RAM-backed, set OXE_QWEN4_KV_PAGE_DIR to a disk-backed directory",
                dir.display()
            ))
        }
        Some(dir) => dir,
        None => resolve_default_disk_page_dir()
            .ok_or("no disk-backed QSA directory, set OXE_QWEN4_KV_PAGE_DIR")?,
    };
    let cache_bytes =
        gguf::qwen4::nvme_cache_bytes(std::env::var("OXE_QWEN4_NVME_KV_CACHE_MB").ok().as_deref());
    Ok(Some(QsaKvPagerConfig {
        n_layers,
        n_ctx,
        k_row_bytes,
        v_row_bytes,
        tokens_per_page: DEFAULT_TOKENS_PER_PAGE,
        cache_bytes,
        max_cached_pages: None,
        page_dir: Some(page_dir),
        use_direct_io: true,
        use_io_uring: true,
        dma_batch_pages: DEFAULT_DMA_BATCH_PAGES,
    }))
}

/// Live operational counters for [`QsaKvPager`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QsaPagerStats {
    pub write_calls: u64,
    pub rows_written: u64,
    pub gather_calls: u64,
    pub positions_requested: u64,
    pub page_hits: u64,
    pub page_misses: u64,
    pub nvme_pages_read: u64,
    pub nvme_pages_written: u64,
    pub nvme_bytes_read: u64,
    pub nvme_bytes_written: u64,
    pub nvme_evictions: u64,
    pub miss_io_ns: u64,
    pub uring_read_fixed_ops: u64,
    pub uring_read_plain_ops: u64,
    pub pread_fallback_ops: u64,
    /// Number of physical read ops issued by `read_batch_into_dma` after adjacent-sector coalescing.
    pub coalesced_read_ops: u64,
    /// Number of additional adjacent sectors absorbed into coalesced contiguous read ops.
    pub coalesced_pages_merged: u64,
    pub gap_pages: u64,
    pub prefetch_ops: u64,
    pub prefetch_hits: u64,
    pub truncate_calls: u64,
    pub copy_row_calls: u64,
}

impl QsaPagerStats {
    /// Hot-page RAM cache hit rate in `[0.0, 1.0]`.
    pub fn hit_rate(&self) -> f64 {
        let total = self.page_hits + self.page_misses;
        if total == 0 {
            1.0
        } else {
            self.page_hits as f64 / total as f64
        }
    }

    /// Average NVMe I/O latency per cold page read in microseconds.
    pub fn avg_miss_latency_us(&self) -> f64 {
        if self.nvme_pages_read == 0 {
            0.0
        } else {
            (self.miss_io_ns as f64 / self.nvme_pages_read as f64) / 1_000.0
        }
    }
}

/// Explicit RAM and NVMe budget accounting for QSA NVMe-paged KV.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QsaRamBudget {
    pub n_layers: usize,
    pub n_ctx: usize,
    pub active_tokens: usize,
    /// Exact RAM bytes for Indexer-K (`pk_l` F16 pooled-4 keys + `ik_tail` ring across all QSA layers).
    pub indexer_k_bytes: usize,
    /// Exact RAM bytes occupied by the bounded hot-page Clock cache (data arena + metadata tables).
    pub hot_cache_bytes: usize,
    /// Exact RAM bytes occupied by the `io_uring` `READ_FIXED` DMA gather staging buffer + bitmaps.
    pub dma_and_meta_bytes: usize,
    /// Total RAM footprint (`indexer_k_bytes + hot_cache_bytes + dma_and_meta_bytes`).
    pub total_ram_bytes: usize,
    /// RAM that full unpaged K+V (`k_l` + `v_l`) would have consumed at `n_ctx`.
    pub unpaged_kv_ram_bytes: usize,
    /// Net RAM saved compared to RAM-resident K+V + Indexer-K.
    pub ram_saved_bytes: usize,
    /// Exact bytes currently allocated on the NVMe backing file.
    pub nvme_paged_bytes: u64,
    /// Exact bytes required on NVMe if all `n_ctx` positions are populated.
    pub nvme_max_bytes: u64,
    /// Average cold-page NVMe read latency (µs).
    pub avg_miss_latency_us: f64,
    /// RAM hot-page cache hit rate (`0.0..=1.0`).
    pub hit_rate: f64,
}

impl QsaRamBudget {
    /// Add one immutable, borrowed-key directory per QSA layer. The
    /// underlying keys are already included in the pager's indexer cost.
    pub fn with_exact_directories(&self) -> Option<usize> {
        let per_layer = crate::qsa_shared_scan::qsa_exact_prune::ExactPrefix::directory_charge(
            self.n_ctx / QWEN4_KPOOL,
        )?;
        self.total_ram_bytes
            .checked_add(per_layer.checked_mul(self.n_layers)?)
    }

    /// Exact Indexer-K RAM bytes (`pk_l` `[IDX_D, n_ctx/KPOOL + 1]` F16 + `ik_tail` `[IDX_D, IK_RING]` F16).
    pub fn exact_indexer_k_bytes(n_layers: usize, n_ctx: usize) -> usize {
        let pk_rows = (n_ctx / QWEN4_KPOOL) + 1;
        let pk_bytes_per_layer = pk_rows * QWEN4_IDX_D * 2;
        let tail_bytes_per_layer = QWEN4_IK_RING * QWEN4_IDX_D * 2;
        n_layers * (pk_bytes_per_layer + tail_bytes_per_layer)
    }

    /// Estimate the exact RAM & NVMe budget for a given configuration without allocating a file.
    pub fn estimate(cfg: &QsaKvPagerConfig) -> Self {
        let indexer_k_bytes = Self::exact_indexer_k_bytes(cfg.n_layers, cfg.n_ctx);
        let page_bytes = cfg.page_bytes();
        let cap_pages = cfg.effective_cached_pages();
        let buckets_len = (cap_pages * 2).max(16).next_power_of_two();
        let hot_cache_bytes = cap_pages * page_bytes + cap_pages * (8 + 1 + 1) + buckets_len * 4;
        let dma_pages = cfg.effective_dma_batch_pages();
        let max_pages_per_layer = cfg.n_ctx.div_ceil(cfg.tokens_per_page);
        let bitmap_bytes = cfg.n_layers * max_pages_per_layer.div_ceil(64) * 8;
        let dma_and_meta_bytes = dma_pages * page_bytes + bitmap_bytes + lookahead_bytes(cfg);
        let total_ram_bytes = indexer_k_bytes + hot_cache_bytes + dma_and_meta_bytes;
        let unpaged_kv_ram_bytes = cfg.n_layers * cfg.n_ctx * (cfg.k_row_bytes + cfg.v_row_bytes);
        let unpaged_total = unpaged_kv_ram_bytes + indexer_k_bytes;
        let ram_saved_bytes = unpaged_total.saturating_sub(total_ram_bytes);
        let nvme_max_bytes = striped_file_bytes(cfg.n_layers, max_pages_per_layer, page_bytes);
        Self {
            n_layers: cfg.n_layers,
            n_ctx: cfg.n_ctx,
            active_tokens: 0,
            indexer_k_bytes,
            hot_cache_bytes,
            dma_and_meta_bytes,
            total_ram_bytes,
            unpaged_kv_ram_bytes,
            ram_saved_bytes,
            nvme_paged_bytes: 0,
            nvme_max_bytes,
            avg_miss_latency_us: 0.0,
            hit_rate: 1.0,
        }
    }
}

/// 4 KiB-aligned anonymous memory buffer (`mmap`/`munmap`), suitable for `O_DIRECT` and
/// `io_uring` `IORING_REGISTER_BUFFERS` without 2 MiB rounding inflation on small buffers.
struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: `AlignedBuf` uniquely owns its anonymous mapping until `Drop`.
unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    fn new(bytes: usize) -> io::Result<Self> {
        let len = bytes.max(PAGE_ALIGN).next_multiple_of(PAGE_ALIGN);
        // SAFETY: anonymous private mmap with valid length.
        let raw = unsafe {
            libc::mmap(
                ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        #[cfg(target_os = "linux")]
        if len >= (2 << 20) {
            // SAFETY: advisory hint on our own mapping.
            unsafe { libc::madvise(raw, len, libc::MADV_HUGEPAGE) };
        }
        Ok(Self {
            ptr: raw as *mut u8,
            len,
        })
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        // SAFETY: `[self.ptr, self.ptr + self.len)` is valid for `self`'s lifetime.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `&mut self` grants exclusive access to the mapping.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            // SAFETY: unmapping our own allocation.
            unsafe {
                libc::munmap(self.ptr as *mut libc::c_void, self.len);
            }
        }
    }
}

/// Owned file descriptor for the unlinked NVMe backing file; closes automatically on drop.
struct BackingFile {
    fd: i32,
    direct_io: bool,
    dir: PathBuf,
}

fn open_with_fallback<T>(
    want_direct: bool,
    open: impl Fn(bool) -> io::Result<T>,
    warn: impl FnOnce(io::Error),
) -> io::Result<T> {
    if want_direct {
        let direct = if crate::uring::DIRECT_FLAG == 0 {
            Err(io::ErrorKind::Unsupported.into())
        } else {
            open(true)
        };
        match direct {
            Ok(file) => return Ok(file),
            Err(error) => warn(error),
        }
    }
    open(false)
}

#[test]
fn direct_probe_reports_buffered_fallback_only_when_requested() {
    let open = |direct| {
        if direct {
            Err(io::ErrorKind::InvalidInput.into())
        } else {
            Ok(false)
        }
    };
    let mut failure = None;
    assert!(!open_with_fallback(true, open, |e| failure = Some(e.kind())).unwrap());
    assert!(matches!(
        failure,
        Some(io::ErrorKind::InvalidInput | io::ErrorKind::Unsupported)
    ));
    assert!(!open_with_fallback(false, open, |_| panic!("no direct probe requested")).unwrap());
    if crate::uring::DIRECT_FLAG != 0 {
        assert!(open_with_fallback(true, Ok, |_| panic!("probe succeeded")).unwrap());
    }
}

impl BackingFile {
    fn open(dir: &Path, want_direct: bool) -> io::Result<Self> {
        std::fs::create_dir_all(dir)?;
        let try_open = |direct: bool| -> io::Result<i32> {
            let pid = std::process::id();
            let seq = NEXT_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
            let name = format!(".oxe-qsa-kv-{pid}-{seq}.page");
            let path = dir.join(name);
            let cpath = CString::new(path.as_os_str().as_bytes())
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL in page_dir path"))?;
            let mut flags = libc::O_RDWR | libc::O_CREAT | libc::O_EXCL | libc::O_CLOEXEC;
            if direct {
                flags |= crate::uring::DIRECT_FLAG;
            }
            // SAFETY: valid NUL-terminated path and flags.
            let fd = unsafe { libc::open(cpath.as_ptr(), flags, 0o600 as libc::c_uint) };
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            // Immediately unlink so even SIGKILL leaves zero leaked backing files on NVMe.
            // SAFETY: `cpath` was just created by us; open fd keeps the inode alive until close.
            unsafe {
                libc::unlink(cpath.as_ptr());
            }
            Ok(fd)
        };

        let open = |direct| -> io::Result<Self> {
            let file = Self {
                fd: try_open(direct)?,
                direct_io: direct,
                dir: dir.to_path_buf(),
            };
            if direct {
                // Some filesystems accept O_DIRECT but fail on the first
                // aligned transfer. Drop closes the unlinked file on error.
                let probe = AlignedBuf::new(PAGE_ALIGN)?;
                pwrite_all(file.fd, probe.ptr, PAGE_ALIGN, 0)?;
                pread_all(file.fd, probe.ptr, PAGE_ALIGN, 0)?;
                file.truncate_bytes(0)?;
            }
            Ok(file)
        };
        open_with_fallback(want_direct, open, |err| {
            eprintln!("qwen4: QSA KV O_DIRECT probe failed ({err}), falling back to buffered I/O");
        })
    }

    fn truncate_bytes(&self, bytes: u64) -> io::Result<()> {
        // SAFETY: valid open fd.
        let r = unsafe { libc::ftruncate(self.fd, bytes as libc::off_t) };
        if r < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
}

impl Drop for BackingFile {
    fn drop(&mut self) {
        if self.fd >= 0 {
            // SAFETY: closing our owned fd (inode already unlinked -> blocks reclaimed immediately).
            unsafe {
                libc::close(self.fd);
            }
            self.fd = -1;
        }
    }
}

fn pwrite_all(fd: i32, mut ptr: *const u8, mut len: usize, mut off: u64) -> io::Result<()> {
    while len > 0 {
        // SAFETY: caller provides a valid buffer of `len` bytes and open `fd`.
        let n = unsafe { libc::pwrite(fd, ptr as *const libc::c_void, len, off as libc::off_t) };
        if n < 0 {
            let e = io::Error::last_os_error();
            if e.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(e);
        }
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::WriteZero, "short pwrite"));
        }
        let nu = n as usize;
        // SAFETY: `nu <= len`.
        ptr = unsafe { ptr.add(nu) };
        len -= nu;
        off += nu as u64;
    }
    Ok(())
}

fn pread_all(fd: i32, mut ptr: *mut u8, mut len: usize, mut off: u64) -> io::Result<()> {
    while len > 0 {
        // SAFETY: caller provides a valid mutable buffer of `len` bytes and open `fd`.
        let n = unsafe { libc::pread(fd, ptr as *mut libc::c_void, len, off as libc::off_t) };
        if n < 0 {
            let e = io::Error::last_os_error();
            if e.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(e);
        }
        if n == 0 {
            // Unwritten pages are handled by the disk bitset. An EOF
            // here means a known page is incomplete, never a zero row.
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "short KV page",
            ));
        }
        let nu = n as usize;
        // SAFETY: `nu <= len`.
        ptr = unsafe { ptr.add(nu) };
        len -= nu;
        off += nu as u64;
    }
    Ok(())
}

#[inline]
fn pack_key(layer: usize, page_id: u32) -> u64 {
    ((layer as u64) << 32) | (page_id as u64)
}

#[inline]
fn unpack_key(key: u64) -> (usize, u32) {
    ((key >> 32) as usize, key as u32)
}

#[inline]
fn hash_key(mut x: u64, mask: usize) -> usize {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    (x as usize) & mask
}

/// Bounded RAM hot-page Clock cache backed by a 4 KiB-aligned anonymous buffer and an
/// open-addressed hash table with Knuth Algorithm R backward-shift deletion (zero tombstones).
struct PageClockCache {
    page_bytes: usize,
    cap: usize,
    mask: usize,
    hand: usize,
    arena: AlignedBuf,
    owner: Vec<u64>,
    ref_bit: Vec<u8>,
    dirty: Vec<u8>,
    buckets: Vec<u32>,
}

impl PageClockCache {
    fn new(page_bytes: usize, cap_pages: usize) -> io::Result<Self> {
        let cap = cap_pages.max(1);
        let buckets_len = (cap * 2).max(16).next_power_of_two();
        let arena = AlignedBuf::new(cap * page_bytes)?;
        Ok(Self {
            page_bytes,
            cap,
            mask: buckets_len - 1,
            hand: 0,
            arena,
            owner: vec![EMPTY_KEY; cap],
            ref_bit: vec![0; cap],
            dirty: vec![0; cap],
            buckets: vec![EMPTY_SLOT; buckets_len],
        })
    }

    #[inline]
    fn approx_bytes(&self) -> usize {
        self.arena.len
            + self.owner.len() * 8
            + self.ref_bit.len()
            + self.dirty.len()
            + self.buckets.len() * 4
    }

    #[inline]
    fn lookup(&mut self, key: u64) -> Option<usize> {
        let slot = self.find_slot(key)?;
        self.ref_bit[slot] = 1;
        Some(slot)
    }

    #[inline]
    fn contains(&self, key: u64) -> bool {
        self.find_slot(key).is_some()
    }

    #[inline]
    fn find_slot(&self, key: u64) -> Option<usize> {
        let mut pos = hash_key(key, self.mask);
        loop {
            let slot = self.buckets[pos];
            if slot == EMPTY_SLOT {
                return None;
            }
            let s = slot as usize;
            if self.owner[s] == key {
                return Some(s);
            }
            pos = (pos + 1) & self.mask;
        }
    }

    #[inline]
    fn slot_slice(&self, slot: usize) -> &[u8] {
        let off = slot * self.page_bytes;
        &self.arena.as_slice()[off..off + self.page_bytes]
    }

    #[inline]
    fn slot_mut_slice(&mut self, slot: usize) -> &mut [u8] {
        let off = slot * self.page_bytes;
        &mut self.arena.as_mut_slice()[off..off + self.page_bytes]
    }

    #[inline]
    fn slot_ptr(&self, slot: usize) -> *const u8 {
        // SAFETY: `slot < self.cap` and `cap * page_bytes <= arena.len`.
        unsafe { self.arena.ptr.add(slot * self.page_bytes) }
    }

    fn insert_bucket(&mut self, key: u64, slot: usize) {
        let mut pos = hash_key(key, self.mask);
        loop {
            if self.buckets[pos] == EMPTY_SLOT {
                self.buckets[pos] = slot as u32;
                return;
            }
            pos = (pos + 1) & self.mask;
        }
    }

    fn remove_bucket(&mut self, key: u64) {
        let mask = self.mask;
        let mut pos = hash_key(key, mask);
        loop {
            let slot = self.buckets[pos];
            debug_assert_ne!(slot, EMPTY_SLOT, "evicting key missing from bucket table");
            if slot == EMPTY_SLOT {
                return;
            }
            if self.owner[slot as usize] == key {
                break;
            }
            pos = (pos + 1) & mask;
        }
        // Knuth Algorithm R backward-shift deletion (keeps probe chains compact, zero tombstones).
        let mut hole = pos;
        let mut cur = (hole + 1) & mask;
        loop {
            let slot = self.buckets[cur];
            if slot == EMPTY_SLOT {
                self.buckets[hole] = EMPTY_SLOT;
                return;
            }
            let natural = hash_key(self.owner[slot as usize], mask);
            let dist_cur = cur.wrapping_sub(natural) & mask;
            let dist_hole = hole.wrapping_sub(natural) & mask;
            if dist_hole < dist_cur {
                self.buckets[hole] = slot;
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
    }

    /// Pick a free or Clock-evicted slot. Returns `(slot, Option<(evicted_key, was_dirty)>)`.
    /// Note: caller MUST flush `slot_ptr(slot)` to disk BEFORE overwriting if `was_dirty == true`.
    fn select_victim_slot(&mut self) -> (usize, Option<(u64, bool)>) {
        loop {
            let s = self.hand;
            self.hand += 1;
            if self.hand == self.cap {
                self.hand = 0;
            }
            let old_key = self.owner[s];
            if old_key == EMPTY_KEY {
                return (s, None);
            }
            if self.ref_bit[s] != 0 {
                self.ref_bit[s] = 0;
                continue;
            }
            let was_dirty = self.dirty[s] != 0;
            self.remove_bucket(old_key);
            self.owner[s] = EMPTY_KEY;
            self.dirty[s] = 0;
            self.ref_bit[s] = 0;
            return (s, Some((old_key, was_dirty)));
        }
    }

    fn bind_slot(&mut self, slot: usize, key: u64, dirty: bool) {
        self.owner[slot] = key;
        self.dirty[slot] = u8::from(dirty);
        self.ref_bit[slot] = 1;
        self.insert_bucket(key, slot);
    }

    /// Remove all cached pages with `page_id >= keep_pages` across all layers without writeback.
    fn drop_pages_from(&mut self, keep_pages: u32) {
        for s in 0..self.cap {
            let k = self.owner[s];
            if k == EMPTY_KEY {
                continue;
            }
            let (_, pid) = unpack_key(k);
            if pid >= keep_pages {
                self.remove_bucket(k);
                self.owner[s] = EMPTY_KEY;
                self.dirty[s] = 0;
                self.ref_bit[s] = 0;
            }
        }
    }
}

/// Per-layer bitset recording which pages have been flushed to the NVMe backing file.
struct DiskBitset {
    words: Vec<Vec<u64>>,
}

impl DiskBitset {
    fn new(n_layers: usize) -> Self {
        Self {
            words: (0..n_layers).map(|_| Vec::new()).collect(),
        }
    }

    #[inline]
    fn contains(&self, layer: usize, page_id: u32) -> bool {
        let w = (page_id as usize) >> 6;
        let b = (page_id as usize) & 63;
        self.words
            .get(layer)
            .and_then(|v| v.get(w))
            .is_some_and(|word| (word & (1u64 << b)) != 0)
    }

    #[inline]
    fn set(&mut self, layer: usize, page_id: u32) {
        let w = (page_id as usize) >> 6;
        let b = (page_id as usize) & 63;
        let v = &mut self.words[layer];
        if w >= v.len() {
            v.resize(w + 1, 0);
        }
        v[w] |= 1u64 << b;
    }

    fn truncate_pages(&mut self, keep_pages: u32) {
        let kp = keep_pages as usize;
        let full_words = kp >> 6;
        let rem_bits = kp & 63;
        for v in &mut self.words {
            if rem_bits == 0 {
                if v.len() > full_words {
                    v.truncate(full_words);
                }
            } else {
                if v.len() > full_words + 1 {
                    v.truncate(full_words + 1);
                }
                if v.len() == full_words + 1 {
                    let mask = (1u64 << rem_bits) - 1;
                    v[full_words] &= mask;
                }
            }
        }
    }

    fn approx_bytes(&self) -> usize {
        self.words.iter().map(|v| v.capacity() * 8).sum()
    }
}

/// Compute the exact file offset for `(layer, page_id)` under `STRIPE_SECTORS` extent striping.
#[inline]
fn striped_file_offset(n_layers: usize, layer: usize, page_id: u32, page_bytes: usize) -> u64 {
    let pid = page_id as u64;
    let stripe = pid / STRIPE_SECTORS;
    let in_stripe = pid % STRIPE_SECTORS;
    let slot_idx = (stripe * (n_layers as u64) + (layer as u64)) * STRIPE_SECTORS + in_stripe;
    slot_idx * (page_bytes as u64)
}

/// Tight upper bound (in bytes) covering all valid `(layer, pid)` with `layer < n_layers` and
/// `pid < keep_pages`. Returns `0` when `keep_pages == 0` and exact `keep_pages * page_bytes`
/// when `n_layers == 1`.
#[inline]
fn striped_file_bytes(n_layers: usize, keep_pages: usize, page_bytes: usize) -> u64 {
    if keep_pages == 0 || n_layers == 0 {
        return 0;
    }
    striped_file_offset(n_layers, n_layers - 1, (keep_pages - 1) as u32, page_bytes)
        + page_bytes as u64
}

/// Reference to a single missed position during [`QsaKvPager::gather_selected_positions`].
#[derive(Clone, Copy)]
struct MissRef {
    page_id: u32,
    out_idx: usize,
    in_page: usize,
}

/// Contiguous run of adjacent missed sectors merged into a single `READ_FIXED` / `pread` op.
#[derive(Clone, Copy)]
struct CoalescedRun {
    start_bi: usize,
    count: usize,
    file_off: u64,
}

// A single owned buffer moves between the reader and the pager. No
// borrowed DMA slots, outstanding writes, or unbounded work queue.
const WINDOW: usize = 32;
fn lookahead_bytes(cfg: &QsaKvPagerConfig) -> usize {
    if cfg.page_bytes() == PAGE_ALIGN && cfg.n_layers > 1 {
        (256 << 10)
            + WINDOW * PAGE_ALIGN
            + cfg.n_layers * (WINDOW * 4 + std::mem::size_of::<Vec<u32>>())
    } else {
        0
    }
}
type Window = (usize, u32, usize);
struct Lookahead {
    history: Vec<Vec<u32>>,
    pending: Option<Window>,
    submit: std::sync::mpsc::SyncSender<(AlignedBuf, u64, usize)>,
    done: std::sync::mpsc::Receiver<(AlignedBuf, bool)>,
    idle: Option<AlignedBuf>,
}

impl Lookahead {
    fn new(fd: i32, layers: usize) -> io::Result<Self> {
        use std::os::fd::BorrowedFd;
        use std::os::unix::fs::FileExt;
        // SAFETY: the backing file is live through this duplication.
        let file = std::fs::File::from(unsafe { BorrowedFd::borrow_raw(fd) }.try_clone_to_owned()?);
        let buf = AlignedBuf::new(WINDOW * PAGE_ALIGN)?;
        let (submit, requests) = std::sync::mpsc::sync_channel::<(AlignedBuf, u64, usize)>(1);
        let (results, done) = std::sync::mpsc::sync_channel(1);
        std::thread::Builder::new()
            .stack_size(256 << 10)
            .spawn(move || {
                // The inherited mask may contain only the spawning compute worker.
                #[cfg(target_os = "linux")]
                sched::pin_helper(2);
                for (mut buf, off, len) in requests {
                    let ok = file
                        .read_exact_at(&mut buf.as_mut_slice()[..len], off)
                        .is_ok();
                    if results.send((buf, ok)).is_err() {
                        break;
                    }
                }
            })?;
        Ok(Self {
            history: vec![vec![]; layers],
            pending: None,
            submit,
            done,
            idle: Some(buf),
        })
    }

    fn finish(&mut self) -> Option<Window> {
        let window = self.pending.take()?;
        let (buf, ok) = self.done.recv().ok()?;
        self.idle = Some(buf);
        ok.then_some(window)
    }
}

/// Bit-exact NVMe-paged QSA KV cache with bounded RAM hot-page Clock cache and batched
/// `io_uring` `IORING_OP_READ_FIXED` cold-page gather.
pub struct QsaKvPager {
    cfg: QsaKvPagerConfig,
    k_page_bytes: usize,
    v_page_bytes: usize,
    page_bytes: usize,
    dma_batch_pages: usize,
    file: BackingFile,
    /// `io_uring` ring with registered fixed file + registered `dma_buf` (`READ_FIXED`).
    /// Dropped BEFORE `dma_buf` and `file` (Rust drops fields in declaration order!).
    ring: Option<Ring>,
    dma_failed: bool,
    dma_buf: AlignedBuf,
    cache: PageClockCache,
    on_disk: DiskBitset,
    /// Highest valid logical token count (`max(pos + 1)` written since last truncate/clear).
    active_tokens: usize,
    /// Current NVMe file size in bytes (tracked to report exact `nvme_paged_bytes`).
    nvme_file_bytes: u64,
    /// Reusable scratch buffers for zero-allocation `gather_selected_positions`.
    scratch_misses: Vec<MissRef>,
    scratch_unique_pages: Vec<u32>,
    scratch_runs: Vec<CoalescedRun>,
    ahead: Option<Lookahead>,
    bridge_gaps: bool,
    history_enabled: bool,
    stats: QsaPagerStats,
}

// SAFETY: `QsaKvPager` owns all raw buffers, its `Ring`, and its file descriptor exclusively.
unsafe impl Send for QsaKvPager {}

impl QsaKvPager {
    /// Open a new NVMe-backed QSA KV pager with bounded RAM hot-page cache.
    pub fn open(cfg: QsaKvPagerConfig) -> io::Result<Self> {
        if cfg.n_layers == 0
            || cfg.tokens_per_page == 0
            || cfg.k_row_bytes == 0
            || cfg.v_row_bytes == 0
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "QsaKvPagerConfig: n_layers, tokens_per_page, k_row_bytes, v_row_bytes must be > 0",
            ));
        }
        let k_page_bytes = cfg.k_page_bytes();
        let v_page_bytes = cfg.v_page_bytes();
        let page_bytes = cfg.page_bytes();
        let cap_pages = cfg.effective_cached_pages();
        let dma_batch_pages = cfg.effective_dma_batch_pages();
        let dir = match cfg.page_dir.clone() {
            Some(d) => d,
            None => resolve_default_disk_page_dir().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::Unsupported,
                    "QsaKvPager: no disk-backed default directory available (all defaults are tmpfs/ramfs); set page_dir explicitly",
                )
            })?,
        };

        let file = BackingFile::open(&dir, cfg.use_direct_io)?;
        let dma_buf = AlignedBuf::new(dma_batch_pages * page_bytes)?;
        let cache = PageClockCache::new(page_bytes, cap_pages)?;

        let ring = if cfg.use_io_uring {
            let entries = (dma_batch_pages as u32).clamp(64, 512).next_power_of_two();
            // Use a thread-independent ring (`RingOpts::default()`, no `SINGLE_ISSUER | DEFER_TASKRUN`)
            // so a pager opened on the model-init thread can safely submit/reap from any Tokio
            // blocking thread under its mutex, while still registering fixed file + DMA buffer.
            match Ring::with_opts(entries, crate::uring::RingOpts::default()) {
                Ok(mut r) => {
                    let _ = r.register_files(&[file.fd]);
                    // SAFETY: `dma_buf` lives in `Self` AFTER `ring` in field order so `ring` is
                    // dropped (closing ring fd & unregistering buffers) BEFORE `dma_buf` is unmapped.
                    let _ = unsafe { r.register_buffer(dma_buf.ptr, dma_buf.len) };
                    Some(r)
                }
                Err(_) => None,
            }
        } else {
            None
        };

        Ok(Self {
            cfg,
            k_page_bytes,
            v_page_bytes,
            page_bytes,
            dma_batch_pages,
            file,
            // Bridging trades extra bytes for fewer submissions. It helps
            // serial pread, but can reduce queue parallelism on io_uring.
            bridge_gaps: ring.is_none(),
            ring,
            dma_failed: false,
            dma_buf,
            cache,
            on_disk: DiskBitset::new(0),
            active_tokens: 0,
            nvme_file_bytes: 0,
            scratch_misses: Vec::with_capacity(2048),
            scratch_unique_pages: Vec::with_capacity(512),
            scratch_runs: Vec::with_capacity(512),
            ahead: None,
            history_enabled: true,
            stats: QsaPagerStats::default(),
        })
        .map(|mut p| {
            p.on_disk = DiskBitset::new(p.cfg.n_layers);
            p
        })
    }

    /// Compare against adjacent-only reads or disable speculative I/O
    /// on a bandwidth-limited device. Neither changes the backing layout.
    pub fn set_read_policy(&mut self, bridge_gaps: bool, history: bool) {
        self.bridge_gaps = bridge_gaps;
        self.history_enabled = history;
        if !history {
            if let Some(mut a) = self.ahead.take() {
                a.finish();
            }
        }
    }

    pub fn config(&self) -> &QsaKvPagerConfig {
        &self.cfg
    }

    pub fn page_bytes(&self) -> usize {
        self.page_bytes
    }

    pub fn cache_cap_pages(&self) -> usize {
        self.cache.cap
    }

    pub fn is_direct_io(&self) -> bool {
        self.file.direct_io
    }

    pub fn has_io_uring(&self) -> bool {
        self.ring.is_some()
    }

    pub fn has_read_fixed(&self) -> bool {
        self.ring
            .as_ref()
            .is_some_and(|r| r.is_fixed_buf_range(self.dma_buf.ptr, self.page_bytes as u32))
    }

    pub fn has_fixed_file(&self) -> bool {
        self.ring.as_ref().is_some_and(|r| r.has_fixed_file())
    }

    pub fn backing_dir(&self) -> &Path {
        &self.file.dir
    }

    pub fn stats(&self) -> QsaPagerStats {
        self.stats
    }

    pub fn active_tokens(&self) -> usize {
        self.active_tokens
    }

    /// Explicit live RAM & NVMe budget report.
    pub fn ram_budget(&self) -> QsaRamBudget {
        let indexer_k_bytes =
            QsaRamBudget::exact_indexer_k_bytes(self.cfg.n_layers, self.cfg.n_ctx);
        let hot_cache_bytes = self.cache.approx_bytes();
        let dma_and_meta_bytes =
            self.dma_buf.len + self.on_disk.approx_bytes() + lookahead_bytes(&self.cfg);
        let total_ram_bytes = indexer_k_bytes + hot_cache_bytes + dma_and_meta_bytes;
        let unpaged_kv_ram_bytes =
            self.cfg.n_layers * self.cfg.n_ctx * (self.cfg.k_row_bytes + self.cfg.v_row_bytes);
        let unpaged_total = unpaged_kv_ram_bytes + indexer_k_bytes;
        let ram_saved_bytes = unpaged_total.saturating_sub(total_ram_bytes);
        let max_pages_per_layer = self.cfg.n_ctx.div_ceil(self.cfg.tokens_per_page);
        let nvme_max_bytes =
            striped_file_bytes(self.cfg.n_layers, max_pages_per_layer, self.page_bytes);
        QsaRamBudget {
            n_layers: self.cfg.n_layers,
            n_ctx: self.cfg.n_ctx,
            active_tokens: self.active_tokens,
            indexer_k_bytes,
            hot_cache_bytes,
            dma_and_meta_bytes,
            total_ram_bytes,
            unpaged_kv_ram_bytes,
            ram_saved_bytes,
            nvme_paged_bytes: self.nvme_file_bytes,
            nvme_max_bytes,
            avg_miss_latency_us: self.stats.avg_miss_latency_us(),
            hit_rate: self.stats.hit_rate(),
        }
    }

    #[inline]
    fn file_offset(&self, layer: usize, page_id: u32) -> u64 {
        striped_file_offset(self.cfg.n_layers, layer, page_id, self.page_bytes)
    }

    fn write_page_to_disk(
        &mut self,
        layer: usize,
        page_id: u32,
        buf_ptr: *const u8,
    ) -> io::Result<()> {
        let off = self.file_offset(layer, page_id);
        pwrite_all(self.file.fd, buf_ptr, self.page_bytes, off)?;
        self.on_disk.set(layer, page_id);
        let end = off + self.page_bytes as u64;
        if end > self.nvme_file_bytes {
            self.nvme_file_bytes = end;
        }
        self.stats.nvme_pages_written += 1;
        self.stats.nvme_bytes_written += self.page_bytes as u64;
        Ok(())
    }

    fn read_single_page_from_disk(
        &mut self,
        layer: usize,
        page_id: u32,
        dst_ptr: *mut u8,
    ) -> io::Result<()> {
        let off = self.file_offset(layer, page_id);
        let t0 = Instant::now();
        pread_all(self.file.fd, dst_ptr, self.page_bytes, off)?;
        self.stats.miss_io_ns += t0.elapsed().as_nanos() as u64;
        self.stats.nvme_pages_read += 1;
        self.stats.nvme_bytes_read += self.page_bytes as u64;
        self.stats.pread_fallback_ops += 1;
        Ok(())
    }

    /// Evict a victim slot from the Clock cache, flushing it zero-copy to NVMe if dirty.
    fn acquire_slot_with_eviction(&mut self) -> io::Result<usize> {
        let (slot, evicted) = self.cache.select_victim_slot();
        if let Some((old_key, was_dirty)) = evicted {
            if was_dirty {
                let (old_layer, old_pid) = unpack_key(old_key);
                let ptr = self.cache.slot_ptr(slot);
                self.write_page_to_disk(old_layer, old_pid, ptr)?;
                self.stats.nvme_evictions += 1;
            }
        }
        Ok(slot)
    }

    /// Flush every dirty hot page in the Clock cache to the NVMe backing file (useful for
    /// deterministic cold-read benchmarking and clean checkpoint persistence).
    pub fn flush_all_dirty(&mut self) -> io::Result<()> {
        for s in 0..self.cache.cap {
            let k = self.cache.owner[s];
            if k != EMPTY_KEY && self.cache.dirty[s] != 0 {
                let (layer, pid) = unpack_key(k);
                let ptr = self.cache.slot_ptr(s);
                self.write_page_to_disk(layer, pid, ptr)?;
                self.cache.dirty[s] = 0;
            }
        }
        Ok(())
    }

    /// Flush dirty pages and evict all cached pages from RAM (forcing 100% NVMe misses on the
    /// next gather — ideal for NVMe benchmark measurements).
    pub fn flush_and_drop_cache(&mut self) -> io::Result<()> {
        if let Some(a) = &mut self.ahead {
            a.finish();
        }
        self.flush_all_dirty()?;
        self.cache.drop_pages_from(0);
        Ok(())
    }

    /// Write `positions.len()` quantized K and V rows into `layer`.
    ///
    /// - `k_src` must have length `positions.len() * k_row_bytes`.
    /// - `v_src` must have length `positions.len() * v_row_bytes`.
    pub fn write_rows(
        &mut self,
        layer: usize,
        positions: &[u32],
        k_src: &[u8],
        v_src: &[u8],
    ) -> io::Result<()> {
        if layer >= self.cfg.n_layers {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "QSA layer {layer} out of range (n_layers={})",
                    self.cfg.n_layers
                ),
            ));
        }
        let n = positions.len();
        if n == 0 {
            return Ok(());
        }
        // An overlapping rewrite invalidates the whole speculative read,
        // even if the dirty replacement is evicted before the next gather.
        if let Some(a) = &mut self.ahead {
            if a.pending.is_some_and(|(l, first, count)| {
                l == layer
                    && positions.iter().any(|&p| {
                        (first as usize..first as usize + count)
                            .contains(&(p as usize / self.cfg.tokens_per_page))
                    })
            }) {
                a.finish();
            }
        }
        let kb = self.cfg.k_row_bytes;
        let vb = self.cfg.v_row_bytes;
        if k_src.len() < n * kb || v_src.len() < n * vb {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "write_rows buffer too small",
            ));
        }
        self.stats.write_calls += 1;
        self.stats.rows_written += n as u64;

        let tpp = self.cfg.tokens_per_page;
        let k_page_bytes = self.k_page_bytes;
        let mut i = 0usize;
        while i < n {
            let pos0 = positions[i] as usize;
            if pos0 >= self.cfg.n_ctx {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("position {pos0} >= n_ctx {}", self.cfg.n_ctx),
                ));
            }
            let pid = (pos0 / tpp) as u32;
            // Batch consecutive entries landing on the same page so we do one cache lookup per page.
            let mut j = i + 1;
            let mut max_pos = pos0;
            while j < n {
                let p = positions[j] as usize;
                if p >= self.cfg.n_ctx {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("position {p} >= n_ctx {}", self.cfg.n_ctx),
                    ));
                }
                if (p / tpp) as u32 != pid {
                    break;
                }
                if p > max_pos {
                    max_pos = p;
                }
                j += 1;
            }
            if max_pos + 1 > self.active_tokens {
                self.active_tokens = max_pos + 1;
            }

            let key = pack_key(layer, pid);
            let slot = if let Some(s) = self.cache.lookup(key) {
                self.cache.dirty[s] = 1;
                s
            } else {
                let s = self.acquire_slot_with_eviction()?;
                let full_overwrite = (j - i) == tpp && {
                    // Fast check for full contiguous overwrite 0..tpp (common during prefill!).
                    let base = (pid as usize) * tpp;
                    (0..tpp).all(|k| positions[i + k] as usize == base + k)
                };
                if !full_overwrite && self.on_disk.contains(layer, pid) {
                    // Read-Modify-Write so earlier tokens in this page stay bit-exact!
                    let dst_ptr = self.cache.slot_mut_slice(s).as_mut_ptr();
                    self.read_single_page_from_disk(layer, pid, dst_ptr)?;
                } else {
                    self.cache.slot_mut_slice(s).fill(0);
                }
                self.cache.bind_slot(s, key, true);
                s
            };

            let page = self.cache.slot_mut_slice(slot);
            for idx in i..j {
                let in_page = (positions[idx] as usize) % tpp;
                let k_dst_off = in_page * kb;
                let v_dst_off = k_page_bytes + in_page * vb;
                page[k_dst_off..k_dst_off + kb].copy_from_slice(&k_src[idx * kb..(idx + 1) * kb]);
                page[v_dst_off..v_dst_off + vb].copy_from_slice(&v_src[idx * vb..(idx + 1) * vb]);
            }
            i = j;
        }
        Ok(())
    }

    /// Gather quantized K and V rows for `positions` (e.g. `top-2048` QSA selected positions)
    /// into contiguous `k_out` and `v_out`.
    ///
    /// Hot pages are served directly from RAM; all cold NVMe misses are deduplicated, sorted by
    /// file offset, and fetched in batched `io_uring` `IORING_OP_READ_FIXED` submissions (with
    /// automatic `pread` fallback when `io_uring` is unavailable).
    pub fn gather_selected_positions(
        &mut self,
        layer: usize,
        positions: &[u32],
        k_out: &mut [u8],
        v_out: &mut [u8],
    ) -> io::Result<()> {
        if self.dma_failed {
            return Err(io::Error::other("KV DMA unavailable after ring failure"));
        }
        let mut staged = [(0, 0); WINDOW];
        let mut used = 0;
        if let Some(a) = &mut self.ahead {
            if let Some((_, first, count)) = a.finish().filter(|w| w.0 == layer) {
                let buf = a.idle.as_ref().unwrap().as_slice();
                let mut requested = 0u32;
                for &pos in positions {
                    let index =
                        (pos as usize / self.cfg.tokens_per_page).wrapping_sub(first as usize);
                    if index < count {
                        requested |= 1 << index;
                    }
                }
                while requested != 0 {
                    let i = requested.trailing_zeros() as usize;
                    requested &= requested - 1;
                    let pid = first + i as u32;
                    if self.cache.lookup(pack_key(layer, pid)).is_none() {
                        let off = i * self.page_bytes;
                        self.dma_buf.as_mut_slice()[off..off + self.page_bytes]
                            .copy_from_slice(&buf[off..off + self.page_bytes]);
                        staged[used] = (pid, i);
                        used += 1;
                        self.stats.prefetch_hits += 1;
                    }
                }
            }
        }
        self.gather_staged(layer, positions, k_out, v_out, &staged[..used])?;
        if !positions.is_empty() {
            self.predict(layer, positions);
        }
        Ok(())
    }

    // Remember a bounded sample of each layer's selected pages. Predict
    // the next layer from its own last step, only reading a dense cold run.
    fn predict(&mut self, layer: usize, positions: &[u32]) {
        if !self.history_enabled
            || self.page_bytes != PAGE_ALIGN
            || self.cfg.n_layers < 2
            || self.dma_batch_pages < 2
        {
            return;
        }
        // A disconnected result channel can also lose the owned buffer.
        if self
            .ahead
            .as_ref()
            .is_none_or(|a| a.idle.is_none() && a.pending.is_none())
        {
            self.ahead = Lookahead::new(self.file.fd, self.cfg.n_layers).ok();
        }
        let Some(a) = &mut self.ahead else { return };
        let pages = &mut a.history[layer];
        pages.clear();
        for &p in positions {
            let pid = (p as usize / self.cfg.tokens_per_page) as u32;
            if !pages.contains(&pid) {
                pages.push(pid);
            }
            if pages.len() == WINDOW.min(self.dma_batch_pages) {
                break;
            }
        }
        pages.sort_unstable();
        let next = (layer + 1) % self.cfg.n_layers;
        let mut best = (0, 0);
        let mut run = 0;
        let mut prev = None;
        for &pid in &a.history[next] {
            if !self.on_disk.contains(next, pid) || self.cache.contains(pack_key(next, pid)) {
                run = 0;
                continue;
            }
            if prev != pid.checked_sub(1) || (pid as u64).is_multiple_of(STRIPE_SECTORS) {
                run = 0;
            }
            prev = Some(pid);
            run += 1;
            if run > best.1 {
                best = (pid - (run - 1) as u32, run);
            }
        }
        let (first, count) = best;
        if count >= 2 {
            let Some(buf) = a.idle.take() else { return };
            let off = striped_file_offset(self.cfg.n_layers, next, first, self.page_bytes);
            if a.submit.send((buf, off, count * self.page_bytes)).is_ok() {
                a.pending = Some((next, first, count));
                self.stats.prefetch_ops += 1;
                self.stats.nvme_pages_read += count as u64;
                self.stats.nvme_bytes_read += (count * self.page_bytes) as u64;
            } else {
                self.ahead = None;
            }
        }
    }

    // Staged pages are sorted (page id, completed DMA slot) pairs. Consume
    // every hot/dirty hit before publishing any clean page to the Clock.
    fn gather_staged(
        &mut self,
        layer: usize,
        positions: &[u32],
        k_out: &mut [u8],
        v_out: &mut [u8],
        staged: &[(u32, usize)],
    ) -> io::Result<()> {
        if layer >= self.cfg.n_layers {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "QSA layer {layer} out of range (n_layers={})",
                    self.cfg.n_layers
                ),
            ));
        }
        let n = positions.len();
        if n == 0 {
            return Ok(());
        }
        let kb = self.cfg.k_row_bytes;
        let vb = self.cfg.v_row_bytes;
        if k_out.len() < n * kb || v_out.len() < n * vb {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "gather_selected_positions output buffer too small",
            ));
        }

        self.stats.gather_calls += 1;
        self.stats.positions_requested += n as u64;

        let tpp = self.cfg.tokens_per_page;
        let k_page_bytes = self.k_page_bytes;
        self.scratch_misses.clear();

        // Pass 1: serve all RAM hits directly; collect cold misses.
        for (out_idx, &pos_u32) in positions.iter().enumerate() {
            let pos = pos_u32 as usize;
            if pos >= self.cfg.n_ctx {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("gather position {pos} >= n_ctx {}", self.cfg.n_ctx),
                ));
            }
            let pid = (pos / tpp) as u32;
            let in_page = pos % tpp;
            let key = pack_key(layer, pid);
            let page = if let Some(slot) = self.cache.lookup(key) {
                self.stats.page_hits += 1;
                Some(self.cache.slot_slice(slot))
            } else if let Ok(i) = staged.binary_search_by_key(&pid, |p| p.0) {
                self.stats.page_misses += 1;
                let start = staged[i].1 * self.page_bytes;
                Some(&self.dma_buf.as_slice()[start..start + self.page_bytes])
            } else {
                None
            };
            if let Some(page) = page {
                let ks = in_page * kb;
                let vs = k_page_bytes + in_page * vb;
                k_out[out_idx * kb..(out_idx + 1) * kb].copy_from_slice(&page[ks..ks + kb]);
                v_out[out_idx * vb..(out_idx + 1) * vb].copy_from_slice(&page[vs..vs + vb]);
            } else if !self.on_disk.contains(layer, pid) {
                // Never written -> defined zero row (no NVMe I/O needed).
                self.stats.page_hits += 1;
                k_out[out_idx * kb..(out_idx + 1) * kb].fill(0);
                v_out[out_idx * vb..(out_idx + 1) * vb].fill(0);
            } else {
                self.stats.page_misses += 1;
                self.scratch_misses.push(MissRef {
                    page_id: pid,
                    out_idx,
                    in_page,
                });
            }
        }

        for &(pid, bi) in staged {
            self.cache_dma_page(layer, pid, bi)?;
        }
        if self.scratch_misses.is_empty() {
            return Ok(());
        }

        // Pass 2: sort misses by page_id so NVMe reads are strictly ascending by LBA and
        // scattering into k_out/v_out visits each loaded page once!
        self.scratch_misses.sort_unstable_by_key(|m| m.page_id);
        self.scratch_unique_pages.clear();
        let mut prev_pid = u32::MAX;
        for m in &self.scratch_misses {
            if m.page_id != prev_pid {
                // Bridge a single 4 KiB hole within a stripe if both
                // sectors fit this DMA batch. Never publish the gap bytes.
                if self.bridge_gaps
                    && self.page_bytes == PAGE_ALIGN
                    && prev_pid.checked_add(2) == Some(m.page_id)
                    // Unwritten holes may split the read inside the filesystem.
                    && self.on_disk.contains(layer,prev_pid+1)
                    && prev_pid as u64 / STRIPE_SECTORS == m.page_id as u64 / STRIPE_SECTORS
                    && self.scratch_unique_pages.len() % self.dma_batch_pages + 2
                        <= self.dma_batch_pages
                {
                    self.scratch_unique_pages.push(prev_pid + 1);
                    self.stats.gap_pages += 1;
                }
                self.scratch_unique_pages.push(m.page_id);
                prev_pid = m.page_id;
            }
        }

        // Pass 3: batched `io_uring` `READ_FIXED` gather in chunks of `dma_batch_pages`.
        let n_unique = self.scratch_unique_pages.len();
        let batch_cap = self.dma_batch_pages;
        let mut miss_cursor = 0usize;
        let mut u_off = 0usize;
        while u_off < n_unique {
            let batch_len = (n_unique - u_off).min(batch_cap);
            self.read_batch_into_dma(layer, u_off, batch_len, 0)?;

            // Scatter every requested position from the loaded DMA slots into `k_out` / `v_out`,
            // then populate the hot-page Clock cache for subsequent decode steps.
            for bi in 0..batch_len {
                let pid = self.scratch_unique_pages[u_off + bi];
                if self.scratch_misses[miss_cursor].page_id != pid {
                    continue;
                }
                let dma_off = bi * self.page_bytes;
                let dma_page = &self.dma_buf.as_slice()[dma_off..dma_off + self.page_bytes];

                while miss_cursor < self.scratch_misses.len()
                    && self.scratch_misses[miss_cursor].page_id == pid
                {
                    let mr = self.scratch_misses[miss_cursor];
                    let ks = mr.in_page * kb;
                    let vs = k_page_bytes + mr.in_page * vb;
                    k_out[mr.out_idx * kb..(mr.out_idx + 1) * kb]
                        .copy_from_slice(&dma_page[ks..ks + kb]);
                    v_out[mr.out_idx * vb..(mr.out_idx + 1) * vb]
                        .copy_from_slice(&dma_page[vs..vs + vb]);
                    miss_cursor += 1;
                }

                self.cache_dma_page(layer, pid, bi)?;
            }
            u_off += batch_len;
        }
        Ok(())
    }

    fn cache_dma_page(&mut self, layer: usize, pid: u32, bi: usize) -> io::Result<()> {
        let slot = self.acquire_slot_with_eviction()?;
        let off = bi * self.page_bytes;
        let src = &self.dma_buf.as_slice()[off..off + self.page_bytes];
        self.cache.slot_mut_slice(slot).copy_from_slice(src);
        self.cache.bind_slot(slot, pack_key(layer, pid), false);
        Ok(())
    }

    /// Submit a single batched `io_uring` `READ_FIXED` transfer for
    /// `scratch_unique_pages[u_off .. u_off + batch_len]` starting at DMA page `first_slot`,
    /// coalescing physically adjacent sector misses into single contiguous reads.
    fn read_batch_into_dma(
        &mut self,
        layer: usize,
        u_off: usize,
        batch_len: usize,
        first_slot: usize,
    ) -> io::Result<()> {
        assert!(
            first_slot <= self.dma_batch_pages && batch_len <= self.dma_batch_pages - first_slot
        );
        if self.dma_failed {
            return Err(io::Error::other("KV DMA unavailable after ring failure"));
        }
        let t0 = Instant::now();
        let pb = self.page_bytes;
        let fd = self.file.fd;
        let max_run_pages = (MAX_COALESCE_BYTES / pb).max(1);

        // Coalesce physically contiguous sector misses into contiguous DMA runs.
        // Because `scratch_unique_pages` is strictly ascending and `bi` maps linearly to
        // `dma_buf[(first_slot + bi) * pb]`, every contiguous file extent lands directly in its exact DMA slots!
        self.scratch_runs.clear();
        let mut bi = 0usize;
        while bi < batch_len {
            let pid0 = self.scratch_unique_pages[u_off + bi];
            let off0 = self.file_offset(layer, pid0);
            let mut count = 1usize;
            while bi + count < batch_len && count < max_run_pages {
                let next_pid = self.scratch_unique_pages[u_off + bi + count];
                let next_off = self.file_offset(layer, next_pid);
                if next_off != off0 + (count * pb) as u64 {
                    break;
                }
                count += 1;
            }
            self.scratch_runs.push(CoalescedRun {
                start_bi: first_slot + bi,
                count,
                file_off: off0,
            });
            bi += count;
        }
        let n_runs = self.scratch_runs.len();

        if let Some(ref mut ring) = self.ring {
            let mut failed_or_short: Vec<usize> = Vec::new();
            let mut queued = 0usize;
            let mut completed = 0usize;
            while completed < n_runs {
                while queued < n_runs && ring.sq_space() > 0 {
                    let run = self.scratch_runs[queued];
                    let len_bytes = (run.count * pb) as u32;
                    // SAFETY: `run.start_bi + run.count <= first_slot + batch_len <= dma_batch_pages`, so
                    // `[dst, dst + len_bytes)` lies strictly inside `dma_buf` and stays untouched
                    // until CQE reap.
                    let dst = unsafe { self.dma_buf.ptr.add(run.start_bi * pb) };
                    let is_fixed = ring.is_fixed_buf_range(dst, len_bytes);
                    let pushed =
                        unsafe { ring.push_read(fd, dst, len_bytes, run.file_off, queued as u64) };
                    if !pushed {
                        break;
                    }
                    if is_fixed {
                        self.stats.uring_read_fixed_ops += 1;
                    } else {
                        self.stats.uring_read_plain_ops += 1;
                    }
                    queued += 1;
                }
                if let Err(err) = ring.enter(true) {
                    // An unrecoverable submit error can leave pending reads.
                    // Retire this ring and never recycle its DMA mapping.
                    self.dma_failed = true;
                    self.ring = None;
                    return Err(err);
                }
                ring.reap(|cqe| {
                    completed += 1;
                    let ri = cqe.user_data as usize;
                    let expected = (self.scratch_runs[ri].count * pb) as i32;
                    if cqe.res != expected {
                        failed_or_short.push(ri);
                    }
                });
            }
            // Retry any short or interrupted CQE via synchronous `pread_all` (zero silent corruption).
            for ri in failed_or_short {
                let run = self.scratch_runs[ri];
                // SAFETY: `run.start_bi + run.count <= first_slot + batch_len <= dma_batch_pages`.
                let dst = unsafe { self.dma_buf.ptr.add(run.start_bi * pb) };
                pread_all(fd, dst, run.count * pb, run.file_off)?;
                self.stats.pread_fallback_ops += 1;
            }
        } else {
            for ri in 0..n_runs {
                let run = self.scratch_runs[ri];
                // SAFETY: `run.start_bi + run.count <= first_slot + batch_len <= dma_batch_pages`.
                let dst = unsafe { self.dma_buf.ptr.add(run.start_bi * pb) };
                pread_all(fd, dst, run.count * pb, run.file_off)?;
                self.stats.pread_fallback_ops += 1;
            }
        }

        self.stats.miss_io_ns += t0.elapsed().as_nanos() as u64;
        self.stats.nvme_pages_read += batch_len as u64;
        self.stats.nvme_bytes_read += (batch_len * pb) as u64;
        self.stats.coalesced_read_ops += n_runs as u64;
        self.stats.coalesced_pages_merged += (batch_len - n_runs) as u64;
        Ok(())
    }

    /// Read a contiguous range `[start_pos .. start_pos + count)` from `layer` (for checkpoint
    /// persistence `save_compact` / `copy_state`).
    pub fn read_range(
        &mut self,
        layer: usize,
        start_pos: u32,
        count: usize,
        k_out: &mut [u8],
        v_out: &mut [u8],
    ) -> io::Result<()> {
        if count == 0 {
            return Ok(());
        }
        let kb = self.cfg.k_row_bytes;
        let vb = self.cfg.v_row_bytes;
        if count > k_out.len() / kb
            || count > v_out.len() / vb
            || count > self.cfg.n_ctx.saturating_sub(start_pos as usize)
            || count - 1 > (u32::MAX - start_pos) as usize
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid KV range",
            ));
        }
        if let Some(a) = &mut self.ahead {
            a.finish();
        }
        // A persistence scan should neither allocate a context-sized
        // position list nor replace the attention predictor's history.
        let mut positions = Vec::with_capacity(count.min(2048));
        for first in (0..count).step_by(2048) {
            positions.clear();
            positions.extend((first..count.min(first + 2048)).map(|i| start_pos + i as u32));
            self.gather_staged(
                layer,
                &positions,
                &mut k_out[first * kb..],
                &mut v_out[first * vb..],
                &[],
            )?;
        }
        Ok(())
    }

    /// Copy one KV row from `src_pos` to `dst_pos` within `layer` (used by `fg_commit_tree`).
    pub fn copy_row(&mut self, layer: usize, src_pos: u32, dst_pos: u32) -> io::Result<()> {
        if src_pos == dst_pos {
            return Ok(());
        }
        self.stats.copy_row_calls += 1;
        let mut k_tmp = vec![0u8; self.cfg.k_row_bytes];
        let mut v_tmp = vec![0u8; self.cfg.v_row_bytes];
        self.gather_selected_positions(layer, &[src_pos], &mut k_tmp, &mut v_tmp)?;
        self.write_rows(layer, &[dst_pos], &k_tmp, &v_tmp)
    }

    /// Atomically truncate all QSA layers to `new_pos` (discards every position `>= new_pos` in
    /// both RAM cache and NVMe backing file — used for rewind / checkpoint restore / clear).
    pub fn truncate_to(&mut self, new_pos: usize) -> io::Result<()> {
        if let Some(a) = &mut self.ahead {
            a.finish();
            a.history.iter_mut().for_each(Vec::clear);
        }
        self.stats.truncate_calls += 1;
        let tpp = self.cfg.tokens_per_page;
        let full_pages = new_pos / tpp;
        let tail = new_pos % tpp;
        let keep_pages = if tail > 0 { full_pages + 1 } else { full_pages };

        // 1. Discard all cached pages at `page_id >= keep_pages` without writeback.
        self.cache.drop_pages_from(keep_pages as u32);
        // 2. Discard disk bitset entries at `page_id >= keep_pages`.
        self.on_disk.truncate_pages(keep_pages as u32);

        // 3. If `new_pos` lands mid-page, zero out the discarded tail `[tail .. tpp)` in the
        //    partial tail page of every QSA layer so future reads/writes see a 100% clean tail.
        if tail > 0 {
            let pid = full_pages as u32;
            let kb = self.cfg.k_row_bytes;
            let vb = self.cfg.v_row_bytes;
            let k_page_bytes = self.k_page_bytes;
            for layer in 0..self.cfg.n_layers {
                let key = pack_key(layer, pid);
                if let Some(slot) = self.cache.lookup(key) {
                    let page = self.cache.slot_mut_slice(slot);
                    page[tail * kb..k_page_bytes].fill(0);
                    page[k_page_bytes + tail * vb..k_page_bytes + self.v_page_bytes].fill(0);
                    self.cache.dirty[slot] = 1;
                } else if self.on_disk.contains(layer, pid) {
                    let slot = self.acquire_slot_with_eviction()?;
                    let dst_ptr = self.cache.slot_mut_slice(slot).as_mut_ptr();
                    self.read_single_page_from_disk(layer, pid, dst_ptr)?;
                    let page = self.cache.slot_mut_slice(slot);
                    page[tail * kb..k_page_bytes].fill(0);
                    page[k_page_bytes + tail * vb..k_page_bytes + self.v_page_bytes].fill(0);
                    self.cache.bind_slot(slot, key, true);
                }
            }
        }

        // 4. Shrink the NVMe backing file to exact `keep_pages` boundary.
        let new_file_bytes = striped_file_bytes(self.cfg.n_layers, keep_pages, self.page_bytes);
        if new_file_bytes < self.nvme_file_bytes || new_pos == 0 {
            self.file.truncate_bytes(new_file_bytes)?;
            self.nvme_file_bytes = new_file_bytes;
        }
        self.active_tokens = self.active_tokens.min(new_pos);
        Ok(())
    }
}

// ============================================================================
// C FFI Bridge (`fg_kv_pager_ops` in `crates/qwen4exp/csrc/flash_graph.h`)
// ============================================================================

/// C FFI callback table matching `struct fg_kv_pager_ops` in `flash_graph.h`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FgKvPagerOps {
    pub write_rows: Option<
        unsafe extern "C" fn(
            qsa_layer: c_int,
            positions: *const u32,
            k_data: *const u8,
            v_data: *const u8,
            n_rows: usize,
            userdata: *mut c_void,
        ) -> c_int,
    >,
    pub gather_rows: Option<
        unsafe extern "C" fn(
            qsa_layer: c_int,
            positions: *const u32,
            n_rows: usize,
            k_out: *mut u8,
            v_out: *mut u8,
            userdata: *mut c_void,
        ) -> c_int,
    >,
    pub read_range: Option<
        unsafe extern "C" fn(
            qsa_layer: c_int,
            start_pos: u32,
            n_rows: usize,
            k_out: *mut u8,
            v_out: *mut u8,
            userdata: *mut c_void,
        ) -> c_int,
    >,
    pub copy_row: Option<
        unsafe extern "C" fn(
            qsa_layer: c_int,
            src_pos: u32,
            dst_pos: u32,
            userdata: *mut c_void,
        ) -> c_int,
    >,
    pub truncate_to: Option<unsafe extern "C" fn(new_pos: u32, userdata: *mut c_void) -> c_int>,
    pub userdata: *mut c_void,
}

/// Heap-pinned C FFI bridge owning a `Mutex<QsaKvPager>` with stable pointer address for `fg_ctx`.
pub struct QsaKvPagerBridge {
    inner: Box<Mutex<QsaKvPager>>,
}

// SAFETY: `Mutex<QsaKvPager>` is `Send + Sync`.
unsafe impl Send for QsaKvPagerBridge {}
unsafe impl Sync for QsaKvPagerBridge {}

impl QsaKvPagerBridge {
    pub fn new(pager: QsaKvPager) -> Self {
        Self {
            inner: Box::new(Mutex::new(pager)),
        }
    }

    pub fn open(cfg: QsaKvPagerConfig) -> io::Result<Self> {
        Ok(Self::new(QsaKvPager::open(cfg)?))
    }

    /// Build the C FFI ops table pointing at this heap-pinned bridge.
    ///
    /// # Safety
    /// `self` must stay alive and unmoved (e.g. stored inside `GraphCtx` and dropped after
    /// `fg_ctx_free`) for as long as the C context holds the returned `FgKvPagerOps`.
    pub fn c_ops(&self) -> FgKvPagerOps {
        let ud = (&*self.inner as *const Mutex<QsaKvPager>) as *mut c_void;
        FgKvPagerOps {
            write_rows: Some(c_kv_pager_write_rows),
            gather_rows: Some(c_kv_pager_gather_rows),
            read_range: Some(c_kv_pager_read_range),
            copy_row: Some(c_kv_pager_copy_row),
            truncate_to: Some(c_kv_pager_truncate_to),
            userdata: ud,
        }
    }

    pub fn stats(&self) -> QsaPagerStats {
        self.inner.lock().unwrap().stats()
    }

    pub fn ram_budget(&self) -> QsaRamBudget {
        self.inner.lock().unwrap().ram_budget()
    }

    pub fn flush_all_dirty(&self) -> io::Result<()> {
        self.inner.lock().unwrap().flush_all_dirty()
    }

    pub fn with_pager<R>(&self, f: impl FnOnce(&mut QsaKvPager) -> R) -> R {
        let mut g = self.inner.lock().unwrap();
        f(&mut g)
    }
}

unsafe extern "C" fn c_kv_pager_write_rows(
    qsa_layer: c_int,
    positions: *const u32,
    k_data: *const u8,
    v_data: *const u8,
    n_rows: usize,
    userdata: *mut c_void,
) -> c_int {
    if userdata.is_null() || qsa_layer < 0 {
        return -1;
    }
    if n_rows == 0 {
        return 0;
    }
    if positions.is_null() || k_data.is_null() || v_data.is_null() {
        return -2;
    }
    let mtx = &*(userdata as *const Mutex<QsaKvPager>);
    let Ok(mut pager) = mtx.lock() else {
        return -3;
    };
    let kb = pager.cfg.k_row_bytes;
    let vb = pager.cfg.v_row_bytes;
    let pos_sl = std::slice::from_raw_parts(positions, n_rows);
    let k_sl = std::slice::from_raw_parts(k_data, n_rows * kb);
    let v_sl = std::slice::from_raw_parts(v_data, n_rows * vb);
    match pager.write_rows(qsa_layer as usize, pos_sl, k_sl, v_sl) {
        Ok(()) => 0,
        Err(_) => -4,
    }
}

unsafe extern "C" fn c_kv_pager_gather_rows(
    qsa_layer: c_int,
    positions: *const u32,
    n_rows: usize,
    k_out: *mut u8,
    v_out: *mut u8,
    userdata: *mut c_void,
) -> c_int {
    if userdata.is_null() || qsa_layer < 0 {
        return -1;
    }
    if n_rows == 0 {
        return 0;
    }
    if positions.is_null() || k_out.is_null() || v_out.is_null() {
        return -2;
    }
    let mtx = &*(userdata as *const Mutex<QsaKvPager>);
    let Ok(mut pager) = mtx.lock() else {
        return -3;
    };
    let kb = pager.cfg.k_row_bytes;
    let vb = pager.cfg.v_row_bytes;
    let pos_sl = std::slice::from_raw_parts(positions, n_rows);
    let k_sl = std::slice::from_raw_parts_mut(k_out, n_rows * kb);
    let v_sl = std::slice::from_raw_parts_mut(v_out, n_rows * vb);
    match pager.gather_selected_positions(qsa_layer as usize, pos_sl, k_sl, v_sl) {
        Ok(()) => 0,
        Err(_) => -4,
    }
}

unsafe extern "C" fn c_kv_pager_read_range(
    qsa_layer: c_int,
    start_pos: u32,
    n_rows: usize,
    k_out: *mut u8,
    v_out: *mut u8,
    userdata: *mut c_void,
) -> c_int {
    if userdata.is_null() || qsa_layer < 0 {
        return -1;
    }
    if n_rows == 0 {
        return 0;
    }
    if k_out.is_null() || v_out.is_null() {
        return -2;
    }
    let mtx = &*(userdata as *const Mutex<QsaKvPager>);
    let Ok(mut pager) = mtx.lock() else {
        return -3;
    };
    let kb = pager.cfg.k_row_bytes;
    let vb = pager.cfg.v_row_bytes;
    let k_sl = std::slice::from_raw_parts_mut(k_out, n_rows * kb);
    let v_sl = std::slice::from_raw_parts_mut(v_out, n_rows * vb);
    match pager.read_range(qsa_layer as usize, start_pos, n_rows, k_sl, v_sl) {
        Ok(()) => 0,
        Err(_) => -4,
    }
}

unsafe extern "C" fn c_kv_pager_copy_row(
    qsa_layer: c_int,
    src_pos: u32,
    dst_pos: u32,
    userdata: *mut c_void,
) -> c_int {
    if userdata.is_null() || qsa_layer < 0 {
        return -1;
    }
    let mtx = &*(userdata as *const Mutex<QsaKvPager>);
    let Ok(mut pager) = mtx.lock() else {
        return -3;
    };
    match pager.copy_row(qsa_layer as usize, src_pos, dst_pos) {
        Ok(()) => 0,
        Err(_) => -4,
    }
}

unsafe extern "C" fn c_kv_pager_truncate_to(new_pos: u32, userdata: *mut c_void) -> c_int {
    if userdata.is_null() {
        return -1;
    }
    let mtx = &*(userdata as *const Mutex<QsaKvPager>);
    let Ok(mut pager) = mtx.lock() else {
        return -3;
    };
    match pager.truncate_to(new_pos as usize) {
        Ok(()) => 0,
        Err(_) => -4,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_kv_row(layer: usize, pos: u32, is_v: bool, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        let mut s = ((layer as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            ^ ((pos as u64 + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9))
            ^ (if is_v { 0x94d0_49bb_1331_11eb } else { 0 });
        for chunk in out.chunks_mut(8) {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let b = s.to_le_bytes();
            chunk.copy_from_slice(&b[..chunk.len()]);
        }
        out
    }

    fn preferred_nvme_test_dir() -> PathBuf {
        let mnt = Path::new("/mnt/data");
        if mnt.is_dir() {
            let probe = mnt.join(format!(".oxe-probe-{}", std::process::id()));
            if std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&probe)
                .is_ok()
            {
                let _ = std::fs::remove_file(&probe);
                return mnt.to_path_buf();
            }
        }
        std::env::temp_dir()
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn v0516_qsa_nvme_pager_0ulp_parity_end_to_end() {
        let dir = preferred_nvme_test_dir();
        for &(kv_v_q4, nth) in &[(true, 1usize), (true, 4usize), (false, 4usize)] {
            let v_row_bytes = if kv_v_q4 {
                QWEN4_V_ROW_Q4_0
            } else {
                QWEN4_V_ROW_Q8_0
            };
            // Synthetic selftest model has 8 layers -> 2 QSA layers (il = 3, 7), N_CTX = 512.
            // Tiny 2-page RAM cache forces >90% NVMe misses across 180 tokens (~12 pages x 2 layers = 24 pages)!
            let make_cfg = || QsaKvPagerConfig {
                n_layers: 2,
                n_ctx: 512,
                k_row_bytes: QWEN4_K_ROW_Q8_0,
                v_row_bytes,
                tokens_per_page: 16,
                cache_bytes: 0,
                max_cached_pages: Some(2),
                page_dir: Some(dir.clone()),
                use_direct_io: true,
                use_io_uring: true,
                dma_batch_pages: 32,
            };
            let pager = QsaKvPagerBridge::open(make_cfg()).expect("open primary QsaKvPager");
            let pager_load =
                QsaKvPagerBridge::open(make_cfg()).expect("open checkpoint-load QsaKvPager");

            let passed = crate::graph::selftest_qsa_nvme_pager(nth, &pager, &pager_load, kv_v_q4);
            assert!(
                passed,
                "0-ULP bit-exact parity failed for kv_v_q4={kv_v_q4}, nth={nth}"
            );

            let st = pager.stats();
            let miss_rate = if st.page_hits + st.page_misses > 0 {
                st.page_misses as f64 / (st.page_hits + st.page_misses) as f64
            } else {
                0.0
            };
            eprintln!(
                "v0516_qsa_nvme_pager_0ulp_parity(kv_v_q4={kv_v_q4}, nth={nth}): \
                 PASS 0-ULP | direct={} uring={} read_fixed={} | evictions={} misses={} hits={} (miss_rate={:.1}%) truncates={} avg_miss={:.1}us",
                pager.with_pager(|p| p.is_direct_io()),
                pager.with_pager(|p| p.has_io_uring()),
                st.uring_read_fixed_ops,
                st.nvme_evictions,
                st.page_misses,
                st.page_hits,
                miss_rate * 100.0,
                st.truncate_calls,
                st.avg_miss_latency_us(),
            );
            assert!(
                st.nvme_evictions > 0,
                "expected dirty page evictions to NVMe with 2-page RAM cache"
            );
            assert!(
                miss_rate > 0.85,
                "expected >85% NVMe miss rate with 2-page RAM cache, got {:.1}%",
                miss_rate * 100.0
            );
            assert!(st.truncate_calls >= 1, "expected rewind truncate_to call");
            assert!(
                pager_load.stats().nvme_pages_read > 0 || pager_load.stats().rows_written > 0,
                "expected checkpoint restore pager activity"
            );
        }
    }

    #[test]
    fn v0516_qsa_nvme_pager_unit_roundtrip_truncate_and_fallback() {
        assert!(!parse_nvme_kv_mode(None).active(65536));
        assert_eq!(
            parse_nvme_kv_mode(None).active(65537),
            cfg!(target_os = "linux")
        );
        assert!(!parse_nvme_kv_mode(Some("off")).active(1048576));
        assert_eq!(parse_nvme_kv_mode(Some("0")), NvmeKvMode::Off);
        assert_eq!(parse_nvme_kv_mode(Some("1")), NvmeKvMode::On);
        assert_eq!(parse_nvme_kv_mode(Some("auto")), NvmeKvMode::Auto);

        let dir = preferred_nvme_test_dir();
        for &(use_direct, use_uring) in &[(true, true), (false, false)] {
            let cfg = QsaKvPagerConfig {
                n_layers: 3,
                n_ctx: 2048,
                k_row_bytes: QWEN4_K_ROW_Q8_0,
                v_row_bytes: QWEN4_V_ROW_Q4_0,
                tokens_per_page: 16,
                cache_bytes: 0,
                max_cached_pages: Some(2),
                page_dir: Some(dir.clone()),
                use_direct_io: use_direct,
                use_io_uring: use_uring,
                dma_batch_pages: 32,
            };
            let mut pager = QsaKvPager::open(cfg).expect("open pager");
            assert_eq!(pager.page_bytes(), 16 * 1024);
            assert_eq!(pager.page_bytes() % PAGE_ALIGN, 0);

            // Prefill 200 positions across 3 layers in awkward chunk sizes (crossing page boundaries)
            // plus single-token appends triggering Read-Modify-Write after eviction!
            let total_pos = 200u32;
            for layer in 0..3 {
                let mut pos = 0u32;
                let chunks = [19u32, 1, 1, 35, 1, 73, 1, 69];
                for &c in &chunks {
                    let positions: Vec<u32> = (pos..pos + c).collect();
                    let mut k_buf = Vec::with_capacity(c as usize * QWEN4_K_ROW_Q8_0);
                    let mut v_buf = Vec::with_capacity(c as usize * QWEN4_V_ROW_Q4_0);
                    for &p in &positions {
                        k_buf.extend_from_slice(&synthetic_kv_row(
                            layer,
                            p,
                            false,
                            QWEN4_K_ROW_Q8_0,
                        ));
                        v_buf.extend_from_slice(&synthetic_kv_row(
                            layer,
                            p,
                            true,
                            QWEN4_V_ROW_Q4_0,
                        ));
                    }
                    pager
                        .write_rows(layer, &positions, &k_buf, &v_buf)
                        .expect("write_rows");
                    pos += c;
                }
                assert_eq!(pos, total_pos);
            }

            // Scattered gather in non-monotonic order across all 3 layers: 100% bit-exact!
            let query: Vec<u32> = vec![199, 0, 17, 15, 16, 131, 64, 128, 3, 195, 100, 42];
            let mut k_out = vec![0u8; query.len() * QWEN4_K_ROW_Q8_0];
            let mut v_out = vec![0u8; query.len() * QWEN4_V_ROW_Q4_0];
            for layer in 0..3 {
                pager
                    .gather_selected_positions(layer, &query, &mut k_out, &mut v_out)
                    .expect("gather");
                for (i, &p) in query.iter().enumerate() {
                    let ek = synthetic_kv_row(layer, p, false, QWEN4_K_ROW_Q8_0);
                    let ev = synthetic_kv_row(layer, p, true, QWEN4_V_ROW_Q4_0);
                    assert_eq!(
                        &k_out[i * QWEN4_K_ROW_Q8_0..(i + 1) * QWEN4_K_ROW_Q8_0],
                        ek.as_slice(),
                        "K mismatch layer={layer} pos={p}"
                    );
                    assert_eq!(
                        &v_out[i * QWEN4_V_ROW_Q4_0..(i + 1) * QWEN4_V_ROW_Q4_0],
                        ev.as_slice(),
                        "V mismatch layer={layer} pos={p}"
                    );
                }
            }

            // Test copy_row (speculative tree commit).
            pager.copy_row(1, 137, 132).expect("copy_row");
            let mut k1 = vec![0u8; QWEN4_K_ROW_Q8_0];
            let mut v1 = vec![0u8; QWEN4_V_ROW_Q4_0];
            pager
                .gather_selected_positions(1, &[132], &mut k1, &mut v1)
                .expect("gather copied");
            assert_eq!(k1, synthetic_kv_row(1, 137, false, QWEN4_K_ROW_Q8_0));
            assert_eq!(v1, synthetic_kv_row(1, 137, true, QWEN4_V_ROW_Q4_0));

            // Test atomic mid-page truncate_to(131) (131 % 16 == 3):
            // positions < 131 stay bit-exact; positions >= 131 become zeroed!
            pager.truncate_to(131).expect("truncate_to 131");
            assert_eq!(pager.active_tokens(), 131);
            let check_pos: Vec<u32> = vec![0, 15, 16, 128, 129, 130, 131, 132, 143, 144, 199];
            let mut kt = vec![0u8; check_pos.len() * QWEN4_K_ROW_Q8_0];
            let mut vt = vec![0u8; check_pos.len() * QWEN4_V_ROW_Q4_0];
            for layer in 0..3 {
                pager
                    .gather_selected_positions(layer, &check_pos, &mut kt, &mut vt)
                    .expect("gather after truncate");
                for (i, &p) in check_pos.iter().enumerate() {
                    let got_k = &kt[i * QWEN4_K_ROW_Q8_0..(i + 1) * QWEN4_K_ROW_Q8_0];
                    let got_v = &vt[i * QWEN4_V_ROW_Q4_0..(i + 1) * QWEN4_V_ROW_Q4_0];
                    if p < 131 {
                        assert_eq!(
                            got_k,
                            synthetic_kv_row(layer, p, false, QWEN4_K_ROW_Q8_0).as_slice()
                        );
                        assert_eq!(
                            got_v,
                            synthetic_kv_row(layer, p, true, QWEN4_V_ROW_Q4_0).as_slice()
                        );
                    } else {
                        assert!(
                            got_k.iter().all(|&b| b == 0),
                            "expected zeroed K at truncated pos {p}"
                        );
                        assert!(
                            got_v.iter().all(|&b| b == 0),
                            "expected zeroed V at truncated pos {p}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn v0516_qsa_nvme_pager_1m_context_ram_budget() {
        let dir = preferred_nvme_test_dir();
        // 1,000,000-token Qwen4-35B-A3B (10 QSA layers, Q8_0 K + Q4_0 V) with 256 MiB hot-page cache!
        let cfg_1m = QsaKvPagerConfig {
            page_dir: Some(dir.clone()),
            ..QsaKvPagerConfig::qwen4_35b(1_000_000, true)
        };
        let est_1m = QsaRamBudget::estimate(&cfg_1m);

        // Open a real pager configured for 1,000,000 context (uses 256 MiB bounded cache + 2 MiB DMA).
        let pager_1m = QsaKvPager::open(cfg_1m).expect("open 1M QsaKvPager");
        let live_1m = pager_1m.ram_budget();

        let idx_mib = live_1m.indexer_k_bytes as f64 / (1024.0 * 1024.0);
        let cache_mib = live_1m.hot_cache_bytes as f64 / (1024.0 * 1024.0);
        let dma_mib = live_1m.dma_and_meta_bytes as f64 / (1024.0 * 1024.0);
        let total_mib = live_1m.total_ram_bytes as f64 / (1024.0 * 1024.0);
        let unpaged_gib = (live_1m.unpaged_kv_ram_bytes + live_1m.indexer_k_bytes) as f64
            / (1024.0 * 1024.0 * 1024.0);
        let saved_gib = live_1m.ram_saved_bytes as f64 / (1024.0 * 1024.0 * 1024.0);

        eprintln!(
            "v0516_qsa_nvme_pager_1m_context_ram_budget (n_ctx=1,000,000 Q8_0 K / Q4_0 V): \
             Indexer-K={idx_mib:.2} MiB | hot_cache={cache_mib:.2} MiB | dma+meta={dma_mib:.2} MiB | \
             TOTAL_RAM={total_mib:.2} MiB ({:.3} GiB) vs unpaged={unpaged_gib:.2} GiB (saved={saved_gib:.2} GiB) | \
             nvme_max={:.2} GiB",
            total_mib / 1024.0,
            live_1m.nvme_max_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        // Exact Indexer-K at 1,000,000 tokens: 10 layers * ((250_000 + 1) * 256 + 32 * 256) = 610.43 MiB
        assert!(
            idx_mib > 600.0 && idx_mib < 645.0,
            "unexpected Indexer-K MiB at 1M tokens: {idx_mib:.2}"
        );
        // Total RAM (Indexer-K + 256 MiB bounded hot cache + 2 MiB DMA) MUST stay <= 1.2 GiB!
        assert!(
            live_1m.total_ram_bytes <= (1228 << 20),
            "1M-context RAM budget exceeded 1.2 GiB: {total_mib:.2} MiB"
        );
        assert!(
            live_1m.ram_saved_bytes > (7usize << 30),
            "expected > 7 GiB RAM saved at 1M context, got {saved_gib:.2} GiB"
        );
        // Estimate matches live accounting within < 1 MiB (exact bitmap growth difference).
        assert!(est_1m.total_ram_bytes.abs_diff(live_1m.total_ram_bytes) < (1 << 20));

        // Also check 1,048,576 (1 Mi) tokens: Indexer-K = 640.08 MiB, total <= 1.2 GiB!
        let est_1mi = QsaRamBudget::estimate(&QsaKvPagerConfig::qwen4_35b(1_048_576, true));
        let idx_1mi_mib = est_1mi.indexer_k_bytes as f64 / (1024.0 * 1024.0);
        let tot_1mi_mib = est_1mi.total_ram_bytes as f64 / (1024.0 * 1024.0);
        eprintln!(
            "v0516_qsa_nvme_pager_1m_context_ram_budget (n_ctx=1,048,576): \
             Indexer-K={idx_1mi_mib:.2} MiB | TOTAL_RAM={tot_1mi_mib:.2} MiB ({:.3} GiB)",
            tot_1mi_mib / 1024.0
        );
        assert!(est_1mi.total_ram_bytes <= (1228 << 20));
    }

    #[test]
    fn v0516_qsa_nvme_pager_bench_128k_mnt_data() {
        let dir = preferred_nvme_test_dir();
        const N_CTX: usize = 131_072; // 128K tokens
        const TOP_K: usize = 2048; // 512 KPOOL=4 groups
        const KPOOL: usize = 4;
        const N_POOLS: usize = TOP_K / KPOOL;

        // 1 QSA layer x 128K tokens = 8,192 pages x 16 KiB = 128 MiB NVMe backing file.
        let cfg = QsaKvPagerConfig {
            n_layers: 1,
            n_ctx: N_CTX,
            k_row_bytes: QWEN4_K_ROW_Q8_0,
            v_row_bytes: QWEN4_V_ROW_Q4_0,
            tokens_per_page: 16,
            cache_bytes: 16 << 20, // 16 MiB bounded hot-page Clock cache (1,024 pages)
            max_cached_pages: None,
            page_dir: Some(dir.clone()),
            use_direct_io: true,
            use_io_uring: true,
            dma_batch_pages: DEFAULT_DMA_BATCH_PAGES,
        };
        let mut pager = QsaKvPager::open(cfg).expect("open 128K NVMe pager");

        // Populate all 128K tokens in 2,048-token prefill chunks (realistic prefill stream).
        let t_write = Instant::now();
        let chunk = 2048usize;
        let mut k_chunk = vec![0u8; chunk * QWEN4_K_ROW_Q8_0];
        let mut v_chunk = vec![0u8; chunk * QWEN4_V_ROW_Q4_0];
        let mut pos_chunk = vec![0u32; chunk];
        for base in (0..N_CTX).step_by(chunk) {
            for i in 0..chunk {
                let p = (base + i) as u32;
                pos_chunk[i] = p;
                // Fast deterministic per-token stamp at start & end of each row (verifies exactness!).
                let k_row = &mut k_chunk[i * QWEN4_K_ROW_Q8_0..(i + 1) * QWEN4_K_ROW_Q8_0];
                let v_row = &mut v_chunk[i * QWEN4_V_ROW_Q4_0..(i + 1) * QWEN4_V_ROW_Q4_0];
                let k_tag = (p as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).to_le_bytes();
                let v_tag = (p as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9).to_le_bytes();
                k_row[..8].copy_from_slice(&k_tag);
                k_row[QWEN4_K_ROW_Q8_0 - 8..].copy_from_slice(&k_tag);
                v_row[..8].copy_from_slice(&v_tag);
                v_row[QWEN4_V_ROW_Q4_0 - 8..].copy_from_slice(&v_tag);
            }
            pager
                .write_rows(0, &pos_chunk, &k_chunk, &v_chunk)
                .expect("write 128K chunk");
        }
        pager.flush_and_drop_cache().expect("flush_and_drop_cache");
        let write_ms = t_write.elapsed().as_secs_f64() * 1e3;

        // Build 512 scattered KPOOL=4 groups (= 2,048 positions) spanning the entire 128K context.
        let mut scattered_pos = Vec::with_capacity(TOP_K);
        let stride_pools = (N_CTX / KPOOL) / N_POOLS; // 64 pools = 256 tokens apart -> 512 distinct 16 KiB pages!
        for g in 0..N_POOLS {
            let base_tok = (g * stride_pools * KPOOL) as u32;
            for k in 0..KPOOL as u32 {
                scattered_pos.push(base_tok + k);
            }
        }
        assert_eq!(scattered_pos.len(), TOP_K);

        let mut k_out = vec![0u8; TOP_K * QWEN4_K_ROW_Q8_0];
        let mut v_out = vec![0u8; TOP_K * QWEN4_V_ROW_Q4_0];

        // 1. Cold 100%-miss NVMe gather (all 512 distinct 16 KiB pages = 8.0 MiB scattered across 128 MiB NVMe file).
        let mut cold_ms_runs = Vec::new();
        for _ in 0..3 {
            pager.flush_and_drop_cache().expect("drop cache");
            let t0 = Instant::now();
            pager
                .gather_selected_positions(0, &scattered_pos, &mut k_out, &mut v_out)
                .expect("cold NVMe gather");
            cold_ms_runs.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        cold_ms_runs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let cold_median_ms = cold_ms_runs[1];
        let cold_gbps = (512.0 * 16384.0) / (cold_median_ms * 1e-3) / 1e9;

        // Verify 100% bit-exactness of all 2,048 gathered K & V rows!
        for (i, &p) in scattered_pos.iter().enumerate() {
            let k_tag = (p as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).to_le_bytes();
            let v_tag = (p as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9).to_le_bytes();
            let k_row = &k_out[i * QWEN4_K_ROW_Q8_0..(i + 1) * QWEN4_K_ROW_Q8_0];
            let v_row = &v_out[i * QWEN4_V_ROW_Q4_0..(i + 1) * QWEN4_V_ROW_Q4_0];
            assert_eq!(&k_row[..8], &k_tag, "K head mismatch at pos {p}");
            assert_eq!(
                &k_row[QWEN4_K_ROW_Q8_0 - 8..],
                &k_tag,
                "K tail mismatch at pos {p}"
            );
            assert_eq!(&v_row[..8], &v_tag, "V head mismatch at pos {p}");
            assert_eq!(
                &v_row[QWEN4_V_ROW_Q4_0 - 8..],
                &v_tag,
                "V tail mismatch at pos {p}"
            );
        }

        // 2. Warm RAM Clock-cache gather (100% hit rate).
        let t_warm = Instant::now();
        pager
            .gather_selected_positions(0, &scattered_pos, &mut k_out, &mut v_out)
            .expect("warm gather");
        let warm_ms = t_warm.elapsed().as_secs_f64() * 1e3;

        // 3. Steady-state decode gather (75% temporal hit rate: 384 warm pools + 128 newly activated cold pools).
        let mut steady_pos = scattered_pos.clone();
        for g in 0..(N_POOLS / 4) {
            let idx = g * 4;
            let new_base = (idx * stride_pools * KPOOL + 16) as u32; // next 16-token page (cold!)
            for k in 0..KPOOL as u32 {
                steady_pos[idx * KPOOL + k as usize] = new_base + k;
            }
        }
        let t_steady = Instant::now();
        pager
            .gather_selected_positions(0, &steady_pos, &mut k_out, &mut v_out)
            .expect("steady gather");
        let steady_ms = t_steady.elapsed().as_secs_f64() * 1e3;

        let st = pager.stats();
        let budget = pager.ram_budget();
        eprintln!(
            "v0516_qsa_nvme_pager_bench_128k_mnt_data [dir={}]: \
             direct_io={} io_uring={} read_fixed={} fixed_file={} | \
             nvme_file={:.1} MiB (write={write_ms:.1} ms) | \
             2048-pos COLD(100% miss, 512x16KiB=8MiB)={cold_median_ms:.3} ms ({cold_gbps:.2} GB/s) | \
             STEADY(75% hit, 128x16KiB=2MiB)={steady_ms:.3} ms | \
             WARM(100% hit)={warm_ms:.3} ms | read_fixed_ops={} pread_ops={}",
            pager.backing_dir().display(),
            pager.is_direct_io(),
            pager.has_io_uring(),
            pager.has_read_fixed(),
            pager.has_fixed_file(),
            budget.nvme_paged_bytes as f64 / (1024.0 * 1024.0),
            st.uring_read_fixed_ops,
            st.pread_fallback_ops,
        );

        assert_eq!(budget.nvme_paged_bytes, (N_CTX / 16) as u64 * 16384);
        if pager.has_io_uring() && pager.has_read_fixed() {
            assert!(
                st.uring_read_fixed_ops >= 512 * 3,
                "expected READ_FIXED ops across 3 cold gathers, got {}",
                st.uring_read_fixed_ops
            );
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn v0519_qsa_4k_pool_aligned_0ulp_parity_end_to_end() {
        assert_eq!(DEFAULT_TOKENS_PER_PAGE, QWEN4_KPOOL);
        assert_eq!(
            QsaKvPagerConfig::qwen4_35b(1_000_000, true).page_bytes(),
            4096
        );
        assert_eq!(
            QsaKvPagerConfig::qwen4_35b(1_000_000, false).page_bytes(),
            8192
        );

        let dir = preferred_nvme_test_dir();
        for &(kv_v_q4, nth) in &[(true, 1usize), (true, 4usize), (false, 4usize)] {
            let v_row_bytes = if kv_v_q4 {
                QWEN4_V_ROW_Q4_0
            } else {
                QWEN4_V_ROW_Q8_0
            };
            // Pool-aligned 4 KiB sectors (`tokens_per_page = 4`) with tiny 2-sector RAM cache
            // forces >95% NVMe misses across 180 tokens (45 sectors x 2 layers = 90 sectors),
            // exercising virtual tree tails, copy_row, checkpoint save/load, and mid-sector rewind.
            let make_cfg = || QsaKvPagerConfig {
                n_layers: 2,
                n_ctx: 512,
                k_row_bytes: QWEN4_K_ROW_Q8_0,
                v_row_bytes,
                tokens_per_page: DEFAULT_TOKENS_PER_PAGE,
                cache_bytes: 0,
                max_cached_pages: Some(2),
                page_dir: Some(dir.clone()),
                use_direct_io: true,
                use_io_uring: true,
                dma_batch_pages: DEFAULT_DMA_BATCH_PAGES,
            };
            let pager = QsaKvPagerBridge::open(make_cfg()).expect("open 4 KiB primary QsaKvPager");
            let pager_load =
                QsaKvPagerBridge::open(make_cfg()).expect("open 4 KiB load QsaKvPager");

            let passed = crate::graph::selftest_qsa_nvme_pager(nth, &pager, &pager_load, kv_v_q4);
            assert!(
                passed,
                "4 KiB pool-aligned 0-ULP parity failed for kv_v_q4={kv_v_q4}, nth={nth}"
            );

            let st = pager.stats();
            eprintln!(
                "v0519_qsa_4k_pool_aligned_0ulp_parity(kv_v_q4={kv_v_q4}, nth={nth}): \
                 PASS 0-ULP | page_bytes={} direct={} uring={} read_fixed={} coalesced_ops={} merged={} | \
                 evictions={} misses={} hits={} truncates={}",
                pager.with_pager(|p| p.page_bytes()),
                pager.with_pager(|p| p.is_direct_io()),
                pager.with_pager(|p| p.has_io_uring()),
                st.uring_read_fixed_ops,
                st.coalesced_read_ops,
                st.coalesced_pages_merged,
                st.nvme_evictions,
                st.page_misses,
                st.page_hits,
                st.truncate_calls,
            );
            assert!(st.nvme_evictions > 0);
            assert!(st.truncate_calls >= 1);
            assert!(
                st.coalesced_pages_merged > 0,
                "expected adjacent 4 KiB sectors to coalesce during selftest gathers"
            );
        }
    }

    #[test]
    fn prediction_does_not_refresh_clock_and_restarts_disconnected_reader() {
        let mut p = QsaKvPager::open(QsaKvPagerConfig {
            page_dir: Some(preferred_nvme_test_dir()),
            n_layers: 2,
            max_cached_pages: Some(4),
            ..QsaKvPagerConfig::qwen4_35b(128, true)
        })
        .unwrap();
        p.write_rows(1, &[0, 4], &[1; 1088], &[2; 576]).unwrap();
        p.flush_all_dirty().unwrap();
        p.predict(1, &[0, 4]);
        p.cache.ref_bit.fill(0);
        p.predict(0, &[0]);
        assert!(p.cache.ref_bit.iter().all(|&b| b == 0));
        let slot = p.cache.lookup(pack_key(1, 0)).unwrap();
        assert_eq!(p.cache.ref_bit[slot], 1);
        p.flush_and_drop_cache().unwrap();
        p.ahead.as_mut().unwrap().submit = std::sync::mpsc::sync_channel(1).0;
        p.predict(0, &[0]);
        assert!(p.ahead.is_none());
        p.predict(1, &[0, 4]);
        p.predict(0, &[0]);
        assert_eq!(p.ahead.as_mut().unwrap().finish(), Some((1, 0, 2)));
    }

    #[test]
    fn long_context_sparse_sweep_read_counts() {
        for use_io_uring in [false, true] {
            for n in [262144, 1048576] {
                let mut pager = QsaKvPager::open(QsaKvPagerConfig {
                    page_dir: Some(preferred_nvme_test_dir()),
                    max_cached_pages: Some(32),
                    dma_batch_pages: 31,
                    use_io_uring,
                    ..QsaKvPagerConfig::qwen4_35b(n, true)
                })
                .unwrap();
                // 64 disjoint stripes across the entire ten-layer address space.
                let populated: Vec<_> = (0..64)
                    .flat_map(|stripe| (0..32).map(move |j| (stripe * (n / 64) + 4 * j) as u32))
                    .collect();
                let positions: Vec<_> = populated.iter().copied().step_by(2).rev().collect();
                for rows in populated.chunks(32) {
                    let keys: Vec<_> = rows
                        .iter()
                        .flat_map(|&p| synthetic_kv_row(9, p, false, 544))
                        .collect();
                    let values: Vec<_> = rows
                        .iter()
                        .flat_map(|&p| synthetic_kv_row(9, p, true, 288))
                        .collect();
                    pager.write_rows(9, rows, &keys, &values).unwrap();
                }
                let k: Vec<_> = positions
                    .iter()
                    .flat_map(|&p| synthetic_kv_row(9, p, false, 544))
                    .collect();
                let v: Vec<_> = positions
                    .iter()
                    .flat_map(|&p| synthetic_kv_row(9, p, true, 288))
                    .collect();
                for (merge, ops) in [(false, 1024), (true, 64)] {
                    pager.flush_and_drop_cache().unwrap();
                    pager.set_read_policy(merge, false);
                    let mut ko = vec![0; k.len()];
                    let mut vo = vec![0; v.len()];
                    let before = pager.stats();
                    pager
                        .gather_selected_positions(9, &positions, &mut ko, &mut vo)
                        .unwrap();
                    let after = pager.stats();
                    assert_eq!(after.coalesced_read_ops - before.coalesced_read_ops, ops);
                    assert_eq!(ko, k);
                    assert_eq!(vo, v);
                    assert!(pager.ram_budget().total_ram_bytes < 960 << 20);
                    eprintln!(
                        "ring={} context={n} bridge={merge} reads={ops} miss_ns={}",
                        pager.has_io_uring(),
                        after.miss_io_ns - before.miss_io_ns
                    );
                }
            }
        }
    }
    #[test]
    fn long_context_gap_and_history_exact() {
        for n in [262144, 1048576] {
            let mut pager = QsaKvPager::open(QsaKvPagerConfig {
                page_dir: Some(preferred_nvme_test_dir()),
                max_cached_pages: Some(8),
                n_layers: 2,
                ..QsaKvPagerConfig::qwen4_35b(n, true)
            })
            .unwrap();
            pager.set_read_policy(true, true);
            let positions: Vec<_> = (0..32).map(|i| n as u32 - 128 + i * 4).collect();
            let keys: Vec<_> = positions
                .iter()
                .flat_map(|&p| synthetic_kv_row(1, p, false, 544))
                .collect();
            let vals: Vec<_> = positions
                .iter()
                .flat_map(|&p| synthetic_kv_row(1, p, true, 288))
                .collect();
            pager.write_rows(1, &positions, &keys, &vals).unwrap();
            pager.flush_and_drop_cache().unwrap();
            let mut k = vec![0; keys.len()];
            let mut v = vec![0; vals.len()];
            let sparse: Vec<_> = positions.iter().copied().step_by(2).rev().collect();
            pager
                .gather_selected_positions(1, &sparse, &mut k, &mut v)
                .unwrap();
            assert_eq!(pager.stats().coalesced_read_ops, 1);
            assert_eq!(pager.stats().gap_pages, 15);
            for (i, &p) in sparse.iter().enumerate() {
                assert_eq!(k[i * 544..][..544], synthetic_kv_row(1, p, false, 544));
                assert_eq!(v[i * 288..][..288], synthetic_kv_row(1, p, true, 288));
            }
            pager
                .gather_selected_positions(1, &positions, &mut k, &mut v)
                .unwrap();
            pager.flush_and_drop_cache().unwrap();
            pager
                .gather_selected_positions(0, &positions, &mut k, &mut v)
                .unwrap();
            let before = pager.stats();
            pager
                .gather_selected_positions(1, &positions, &mut k, &mut v)
                .unwrap();
            assert_eq!(before.prefetch_ops, 1);
            assert_eq!(pager.stats().prefetch_hits, 32);
            assert_eq!(pager.stats().coalesced_read_ops, before.coalesced_read_ops);
            assert_eq!(k, keys);
            assert_eq!(v, vals);
            assert!(pager.ram_budget().dma_and_meta_bytes < 4 << 20);
            pager.flush_and_drop_cache().unwrap();
            pager
                .gather_selected_positions(0, &positions, &mut k, &mut v)
                .unwrap();
            pager
                .write_rows(1, &positions[..1], &[7; 544], &[3; 288])
                .unwrap();
            pager
                .gather_selected_positions(1, &positions, &mut k, &mut v)
                .unwrap();
            assert_eq!(k[..544], [7; 544]);
            assert_eq!(v[..288], [3; 288]);
            pager.write_rows(0, &[0, 8], &[4; 1088], &[5; 576]).unwrap();
            pager.flush_and_drop_cache().unwrap();
            let gaps = pager.stats().gap_pages;
            pager
                .gather_selected_positions(0, &[0, 8], &mut k, &mut v)
                .unwrap();
            assert_eq!(pager.stats().gap_pages, gaps);
            assert_eq!(k[..1088], [4; 1088]);
        }
    }

    #[test]
    fn v0519_qsa_4k_adjacent_sector_coalescing() {
        let dir = preferred_nvme_test_dir();
        // Multi-layer (10 QSA layers) 4 KiB pool-aligned pager to verify striped extent coalescing!
        let cfg = QsaKvPagerConfig {
            n_layers: QWEN4_35B_QSA_LAYERS,
            n_ctx: 4096,
            k_row_bytes: QWEN4_K_ROW_Q8_0,
            v_row_bytes: QWEN4_V_ROW_Q4_0,
            tokens_per_page: DEFAULT_TOKENS_PER_PAGE,
            cache_bytes: 0,
            max_cached_pages: Some(128),
            page_dir: Some(dir),
            use_direct_io: true,
            use_io_uring: true,
            dma_batch_pages: DEFAULT_DMA_BATCH_PAGES,
        };
        let mut pager = QsaKvPager::open(cfg).expect("open 10-layer 4 KiB pager");
        assert_eq!(pager.page_bytes(), 4096);

        // Populate 512 tokens across all 10 layers (128 sectors/layer = 4 stripes of 32 sectors).
        let n_tok = 512usize;
        let positions: Vec<u32> = (0..n_tok as u32).collect();
        for layer in 0..QWEN4_35B_QSA_LAYERS {
            let mut k_buf = Vec::with_capacity(n_tok * QWEN4_K_ROW_Q8_0);
            let mut v_buf = Vec::with_capacity(n_tok * QWEN4_V_ROW_Q4_0);
            for &p in &positions {
                k_buf.extend_from_slice(&synthetic_kv_row(layer, p, false, QWEN4_K_ROW_Q8_0));
                v_buf.extend_from_slice(&synthetic_kv_row(layer, p, true, QWEN4_V_ROW_Q4_0));
            }
            pager
                .write_rows(layer, &positions, &k_buf, &v_buf)
                .expect("write_rows");
        }
        pager.flush_and_drop_cache().expect("flush_and_drop_cache");

        // 1) Contiguous 16-sector run (64 tokens inside stripe 0, sectors 4..20) on layer 7:
        //    MUST coalesce into exactly 1 single physical READ_FIXED (or pread) op!
        let run16: Vec<u32> = (16..80).rev().collect(); // reversed order tests sorting + exact scatter!
        let mut k_out = vec![0u8; run16.len() * QWEN4_K_ROW_Q8_0];
        let mut v_out = vec![0u8; run16.len() * QWEN4_V_ROW_Q4_0];
        let st0 = pager.stats();
        pager
            .gather_selected_positions(7, &run16, &mut k_out, &mut v_out)
            .expect("coalesced gather");
        let st1 = pager.stats();
        assert_eq!(st1.nvme_pages_read - st0.nvme_pages_read, 16);
        assert_eq!(
            st1.coalesced_read_ops - st0.coalesced_read_ops,
            1,
            "16 adjacent sectors inside a stripe must coalesce into 1 single read op"
        );
        assert_eq!(st1.coalesced_pages_merged - st0.coalesced_pages_merged, 15);
        if pager.has_io_uring() && pager.has_read_fixed() {
            assert_eq!(
                st1.uring_read_fixed_ops - st0.uring_read_fixed_ops,
                1,
                "expected exactly 1 io_uring READ_FIXED SQE for 16 adjacent sectors"
            );
        }
        for (i, &p) in run16.iter().enumerate() {
            assert_eq!(
                &k_out[i * QWEN4_K_ROW_Q8_0..(i + 1) * QWEN4_K_ROW_Q8_0],
                synthetic_kv_row(7, p, false, QWEN4_K_ROW_Q8_0).as_slice()
            );
            assert_eq!(
                &v_out[i * QWEN4_V_ROW_Q4_0..(i + 1) * QWEN4_V_ROW_Q4_0],
                synthetic_kv_row(7, p, true, QWEN4_V_ROW_Q4_0).as_slice()
            );
        }

        // 2) Cross-stripe contiguous run (sectors 30, 31 in stripe 0 + sectors 32, 33 in stripe 1)
        //    plus a scattered sector 90 on layer 3 -> exactly 3 physical ops (2 + 2 + 1), 100% bit-exact!
        pager.flush_and_drop_cache().expect("drop cache");
        let mixed: Vec<u32> = [
            360u32, 361, 362, 363, // sector 90
            120, 121, 122, 123, // sector 30
            124, 125, 126, 127, // sector 31
            128, 129, 130, 131, // sector 32 (stripe 1)
            132, 133, 134, 135, // sector 33 (stripe 1)
        ]
        .to_vec();
        let mut km = vec![0u8; mixed.len() * QWEN4_K_ROW_Q8_0];
        let mut vm = vec![0u8; mixed.len() * QWEN4_V_ROW_Q4_0];
        let s2 = pager.stats();
        pager
            .gather_selected_positions(3, &mixed, &mut km, &mut vm)
            .expect("mixed gather");
        let s3 = pager.stats();
        assert_eq!(s3.nvme_pages_read - s2.nvme_pages_read, 5);
        assert_eq!(s3.coalesced_read_ops - s2.coalesced_read_ops, 3);
        assert_eq!(s3.coalesced_pages_merged - s2.coalesced_pages_merged, 2);
        for (i, &p) in mixed.iter().enumerate() {
            assert_eq!(
                &km[i * QWEN4_K_ROW_Q8_0..(i + 1) * QWEN4_K_ROW_Q8_0],
                synthetic_kv_row(3, p, false, QWEN4_K_ROW_Q8_0).as_slice()
            );
            assert_eq!(
                &vm[i * QWEN4_V_ROW_Q4_0..(i + 1) * QWEN4_V_ROW_Q4_0],
                synthetic_kv_row(3, p, true, QWEN4_V_ROW_Q4_0).as_slice()
            );
        }
    }

    #[test]
    fn v0519_qsa_4k_vs_16k_scattered_traffic_reduction() {
        let dir = preferred_nvme_test_dir();
        const N_CTX: usize = 131_072; // 128K tokens
        const TOP_K: usize = 2048; // 512 KPOOL=4 pools
        const KPOOL: usize = 4;
        const N_POOLS: usize = TOP_K / KPOOL;
        const CACHE_BYTES: usize = 4 << 20; // 4 MiB RAM cache: holds 256 x 16 KiB OR 1,024 x 4 KiB pools!

        let make_pager = |tpp: usize| {
            QsaKvPager::open(QsaKvPagerConfig {
                n_layers: 1,
                n_ctx: N_CTX,
                k_row_bytes: QWEN4_K_ROW_Q8_0,
                v_row_bytes: QWEN4_V_ROW_Q4_0,
                tokens_per_page: tpp,
                cache_bytes: CACHE_BYTES,
                max_cached_pages: None,
                page_dir: Some(dir.clone()),
                use_direct_io: true,
                use_io_uring: true,
                dma_batch_pages: DEFAULT_DMA_BATCH_PAGES,
            })
            .expect("open pager")
        };

        let mut p16 = make_pager(16);
        let mut p4 = make_pager(DEFAULT_TOKENS_PER_PAGE);
        assert_eq!(p16.page_bytes(), 16_384);
        assert_eq!(p4.page_bytes(), 4_096);
        assert_eq!(p4.cache_cap_pages(), p16.cache_cap_pages() * 4);

        // Populate identical 128K context into both pagers.
        let chunk = 2048usize;
        let mut k_chunk = vec![0u8; chunk * QWEN4_K_ROW_Q8_0];
        let mut v_chunk = vec![0u8; chunk * QWEN4_V_ROW_Q4_0];
        let mut pos_chunk = vec![0u32; chunk];
        for base in (0..N_CTX).step_by(chunk) {
            for i in 0..chunk {
                let p = (base + i) as u32;
                pos_chunk[i] = p;
                let k_row = &mut k_chunk[i * QWEN4_K_ROW_Q8_0..(i + 1) * QWEN4_K_ROW_Q8_0];
                let v_row = &mut v_chunk[i * QWEN4_V_ROW_Q4_0..(i + 1) * QWEN4_V_ROW_Q4_0];
                let kt = (p as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).to_le_bytes();
                let vt = (p as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9).to_le_bytes();
                k_row[..8].copy_from_slice(&kt);
                k_row[QWEN4_K_ROW_Q8_0 - 8..].copy_from_slice(&kt);
                v_row[..8].copy_from_slice(&vt);
                v_row[QWEN4_V_ROW_Q4_0 - 8..].copy_from_slice(&vt);
            }
            p16.write_rows(0, &pos_chunk, &k_chunk, &v_chunk).unwrap();
            p4.write_rows(0, &pos_chunk, &k_chunk, &v_chunk).unwrap();
        }
        p16.flush_and_drop_cache().unwrap();
        p4.flush_and_drop_cache().unwrap();

        // 512 scattered KPOOL=4 pools spanning 128K context (1 pool per 256 tokens).
        let mut scattered = Vec::with_capacity(TOP_K);
        let stride = (N_CTX / KPOOL) / N_POOLS;
        for g in 0..N_POOLS {
            let base_tok = (g * stride * KPOOL) as u32;
            for k in 0..KPOOL as u32 {
                scattered.push(base_tok + k);
            }
        }

        let mut k16 = vec![0u8; TOP_K * QWEN4_K_ROW_Q8_0];
        let mut v16 = vec![0u8; TOP_K * QWEN4_V_ROW_Q4_0];
        let mut k4 = vec![0u8; TOP_K * QWEN4_K_ROW_Q8_0];
        let mut v4 = vec![0u8; TOP_K * QWEN4_V_ROW_Q4_0];

        // Cold 100%-miss scattered gather benchmark (median of 3 runs).
        let mut cold16_ms = Vec::new();
        let mut cold4_ms = Vec::new();
        let mut bytes16 = 0u64;
        let mut bytes4 = 0u64;
        for _ in 0..3 {
            p16.flush_and_drop_cache().unwrap();
            let b0 = p16.stats().nvme_bytes_read;
            let t0 = Instant::now();
            p16.gather_selected_positions(0, &scattered, &mut k16, &mut v16)
                .unwrap();
            cold16_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            bytes16 = p16.stats().nvme_bytes_read - b0;

            p4.flush_and_drop_cache().unwrap();
            let b1 = p4.stats().nvme_bytes_read;
            let t1 = Instant::now();
            p4.gather_selected_positions(0, &scattered, &mut k4, &mut v4)
                .unwrap();
            cold4_ms.push(t1.elapsed().as_secs_f64() * 1e3);
            bytes4 = p4.stats().nvme_bytes_read - b1;
        }
        // 0-ULP memcmp == 0 bit-exactness between 4 KiB and 16 KiB pagers!
        assert_eq!(k4, k16, "4 KiB vs 16 KiB K gather mismatch!");
        assert_eq!(v4, v16, "4 KiB vs 16 KiB V gather mismatch!");

        cold16_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        cold4_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let byte_ratio = bytes16 as f64 / bytes4 as f64;
        assert!(
            byte_ratio >= 3.95,
            "expected >=3.95x scattered NVMe read byte reduction, got {byte_ratio:.3}x ({bytes16} vs {bytes4})"
        );

        // Repeat the same 512-pool working set with identical 4 MiB RAM cache:
        // 16 KiB holds only 256 pools -> thrashing (0% hit rate / 8 MiB re-read)!
        // 4 KiB holds 1,024 pools -> 100% RAM hit rate (0 bytes read from NVMe)!
        let rb16_0 = p16.stats().nvme_bytes_read;
        let t_w16 = Instant::now();
        p16.gather_selected_positions(0, &scattered, &mut k16, &mut v16)
            .unwrap();
        let w16_ms = t_w16.elapsed().as_secs_f64() * 1e3;
        let rb16 = p16.stats().nvme_bytes_read - rb16_0;

        let rb4_0 = p4.stats().nvme_bytes_read;
        let t_w4 = Instant::now();
        p4.gather_selected_positions(0, &scattered, &mut k4, &mut v4)
            .unwrap();
        let w4_ms = t_w4.elapsed().as_secs_f64() * 1e3;
        let rb4 = p4.stats().nvme_bytes_read - rb4_0;

        assert_eq!(k4, k16);
        assert_eq!(v4, v16);
        assert_eq!(
            rb4, 0,
            "4 KiB cache (1024 pools) must keep all 512 pools hot in RAM!"
        );
        assert!(
            rb16 > 0,
            "16 KiB cache (256 pools) thrashes on 512 scattered pools"
        );

        // Contiguous 256-token gather (64 adjacent 4 KiB sectors = 256 KiB -> 1 single coalesced READ_FIXED!).
        p4.flush_and_drop_cache().unwrap();
        let contig: Vec<u32> = (4096..4096 + 256).collect();
        let mut kc = vec![0u8; contig.len() * QWEN4_K_ROW_Q8_0];
        let mut vc = vec![0u8; contig.len() * QWEN4_V_ROW_Q4_0];
        let sc0 = p4.stats();
        p4.gather_selected_positions(0, &contig, &mut kc, &mut vc)
            .unwrap();
        let sc1 = p4.stats();
        assert_eq!(sc1.nvme_pages_read - sc0.nvme_pages_read, 64);
        assert_eq!(sc1.coalesced_read_ops - sc0.coalesced_read_ops, 1);

        eprintln!(
            "v0519_qsa_4k_vs_16k_scattered_traffic_reduction [dir={}]:\n\
             \tCOLD 512-pool gather: 16KiB={:.2} MiB ({:.3} ms) vs 4KiB={:.2} MiB ({:.3} ms) -> {:.2}x fewer NVMe bytes ({:.2}x faster)\n\
             \tREPEAT 512-pool (4 MiB RAM cache): 16KiB re-read {:.2} MiB ({:.3} ms) vs 4KiB re-read {:.2} MiB ({:.3} ms, 100% RAM hit!)\n\
             \tCONTIGUOUS 256-tok gather (4KiB): 64 sectors coalesced into {} READ_FIXED op(s) | memcmp=0 EXACT",
            p4.backing_dir().display(),
            bytes16 as f64 / (1024.0 * 1024.0),
            cold16_ms[1],
            bytes4 as f64 / (1024.0 * 1024.0),
            cold4_ms[1],
            byte_ratio,
            cold16_ms[1] / cold4_ms[1].max(1e-6),
            rb16 as f64 / (1024.0 * 1024.0),
            w16_ms,
            rb4 as f64 / (1024.0 * 1024.0),
            w4_ms,
            sc1.coalesced_read_ops - sc0.coalesced_read_ops,
        );
    }
}
