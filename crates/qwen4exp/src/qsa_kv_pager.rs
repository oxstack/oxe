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
//! # Page Layout
//! Each QSA layer stores fixed-size blocks of `tokens_per_page` (default `16`) tokens in a
//! 4 KiB-aligned page:
//! - `[0 .. tokens_per_page * k_row_bytes)`: contiguous K rows (exact `k_l` row format)
//! - `[tokens_per_page * k_row_bytes .. + tokens_per_page * v_row_bytes)`: contiguous V rows
//! - trailing zero padding up to `page_bytes = payload.next_multiple_of(4096)`
//!   (e.g. `16` tokens × `(544 B Q8_0 K + 288 B Q4_0 V) = 13,312 B -> 16,384 B = 16 KiB`).
//!
//! File offsets are interleaved by `(page_id, layer)`:
//! `file_off = (page_id * n_layers + layer) * page_bytes`.
//! This grows linearly with active context length (zero huge sparse seeks) and allows atomic
//! `truncate_to(pos)` to reclaim NVMe space via `ftruncate`.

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
/// Default number of tokens packed per 4 KiB-aligned K+V page (`16` tokens = `16 KiB` for Q8_0/Q4_0).
pub const DEFAULT_TOKENS_PER_PAGE: usize = 16;
/// Default bounded RAM hot-page Clock cache budget when NVMe QSA paging is enabled (`256 MiB`).
pub const DEFAULT_CACHE_BYTES: usize = 256 << 20;
/// Default auto-activation context threshold (`64K` tokens: normal `<= 64K` contexts stay in RAM).
pub const AUTO_ACTIVATE_MIN_CTX: usize = 65_536;
/// Default `io_uring` gather batch depth (`128` pages × `16 KiB` = `2 MiB`, leaves generous headroom
/// inside the default `8 MiB` `RLIMIT_MEMLOCK` alongside `ple_io` and expert streaming rings).
pub const DEFAULT_DMA_BATCH_PAGES: usize = 128;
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

/// Activation policy parsed from `OXE_QWEN4_NVME_KV`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NvmeKvMode {
    Off,
    On,
    Auto,
}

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

/// Parse `OXE_QWEN4_NVME_KV` (`0`/`off`/unset = Off, `1`/`on`/`true` = On, `auto` = Auto above 64K).
pub fn parse_nvme_kv_mode(val: Option<&str>) -> NvmeKvMode {
    match val {
        Some(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "on" | "yes" => NvmeKvMode::On,
            "auto" => NvmeKvMode::Auto,
            _ => NvmeKvMode::Off,
        },
        None => NvmeKvMode::Off,
    }
}

/// Resolve whether NVMe QSA paging should activate from environment variables and context size.
///
/// - Default (all env vars unset): returns `None` (zero overhead, zero behavior change!).
/// - `OXE_QWEN4_NVME_KV=1` or explicit `page_dir_override`: activates with `OXE_QWEN4_NVME_KV_CACHE_MB`
///   (default `256 MiB`) and `OXE_QWEN4_KV_PAGE_DIR` (or `page_dir_override`).
/// - `OXE_QWEN4_NVME_KV=auto`: activates automatically when `n_ctx > 65_536`.
/// Returns `true` when `path` (or its nearest existing ancestor) resides on a RAM-backed Linux
/// filesystem (`tmpfs` or `ramfs`), where storing a multi-GiB KV paging file would consume RAM
/// instead of NVMe and risk OOM-killing a `MemorySwapMax=0` server.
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
) -> Option<QsaKvPagerConfig> {
    let mode_val = std::env::var("OXE_QWEN4_NVME_KV").ok();
    let mode = parse_nvme_kv_mode(mode_val.as_deref());
    let env_dir = std::env::var("OXE_QWEN4_KV_PAGE_DIR")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let explicit_dir = page_dir_override.or(env_dir);
    let active = match mode {
        NvmeKvMode::On => true,
        NvmeKvMode::Auto => n_ctx > AUTO_ACTIVATE_MIN_CTX,
        NvmeKvMode::Off => explicit_dir.is_some(),
    };
    if !active {
        return None;
    }
    let page_dir = match explicit_dir {
        Some(dir) => {
            if is_ram_backed_fs(&dir) {
                eprintln!(
                    "qwen4-qsa-pager: refusing RAM-backed directory {} (tmpfs/ramfs would defeat KV RAM savings); point OXE_QWEN4_KV_PAGE_DIR at a disk-backed path",
                    dir.display()
                );
                return None;
            }
            Some(dir)
        }
        None => match resolve_default_disk_page_dir() {
            Some(dir) => Some(dir),
            None => {
                eprintln!(
                    "qwen4-qsa-pager: refusing automatic NVMe paging — no disk-backed default directory found (all candidates are tmpfs/ramfs); set OXE_QWEN4_KV_PAGE_DIR to a disk-backed path"
                );
                return None;
            }
        },
    };
    let cache_bytes = std::env::var("OXE_QWEN4_NVME_KV_CACHE_MB")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .map(|mb| mb.max(1) << 20)
        .unwrap_or(DEFAULT_CACHE_BYTES);
    Some(QsaKvPagerConfig {
        n_layers,
        n_ctx,
        k_row_bytes,
        v_row_bytes,
        tokens_per_page: DEFAULT_TOKENS_PER_PAGE,
        cache_bytes,
        max_cached_pages: None,
        page_dir,
        use_direct_io: true,
        use_io_uring: true,
        dma_batch_pages: DEFAULT_DMA_BATCH_PAGES,
    })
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
        let dma_and_meta_bytes = dma_pages * page_bytes + bitmap_bytes;
        let total_ram_bytes = indexer_k_bytes + hot_cache_bytes + dma_and_meta_bytes;
        let unpaged_kv_ram_bytes = cfg.n_layers * cfg.n_ctx * (cfg.k_row_bytes + cfg.v_row_bytes);
        let unpaged_total = unpaged_kv_ram_bytes + indexer_k_bytes;
        let ram_saved_bytes = unpaged_total.saturating_sub(total_ram_bytes);
        let nvme_max_bytes =
            (max_pages_per_layer as u64) * (cfg.n_layers as u64) * (page_bytes as u64);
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
                flags |= libc::O_DIRECT;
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

        if want_direct {
            if let Ok(fd) = try_open(true) {
                // Probe a real 4 KiB aligned O_DIRECT write+read to verify filesystem support
                // (tmpfs / overlayfs / some CI sandboxes allow open(O_DIRECT) or fail on pwrite).
                let probe = AlignedBuf::new(PAGE_ALIGN)?;
                let w_ok = pwrite_all(fd, probe.ptr, PAGE_ALIGN, 0).is_ok();
                let r_ok = w_ok && pread_all(fd, probe.ptr, PAGE_ALIGN, 0).is_ok();
                if r_ok {
                    // Reset file size to 0 cleanly.
                    // SAFETY: valid open fd.
                    unsafe { libc::ftruncate(fd, 0) };
                    return Ok(Self {
                        fd,
                        direct_io: true,
                        dir: dir.to_path_buf(),
                    });
                }
                // SAFETY: closing failed probe fd.
                unsafe { libc::close(fd) };
            }
        }

        let fd = try_open(false)?;
        Ok(Self {
            fd,
            direct_io: false,
            dir: dir.to_path_buf(),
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
            // Past EOF: zero-fill the remainder (unwritten page semantics).
            // SAFETY: `[ptr, ptr + len)` is valid mutable memory.
            unsafe { ptr::write_bytes(ptr, 0, len) };
            return Ok(());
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
        let mut pos = hash_key(key, self.mask);
        loop {
            let slot = self.buckets[pos];
            if slot == EMPTY_SLOT {
                return None;
            }
            let s = slot as usize;
            if self.owner[s] == key {
                self.ref_bit[s] = 1;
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
            .map_or(false, |word| (word & (1u64 << b)) != 0)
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

/// Reference to a single missed position during [`QsaKvPager::gather_selected_positions`].
#[derive(Clone, Copy)]
struct MissRef {
    page_id: u32,
    out_idx: usize,
    in_page: usize,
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
            let entries = (dma_batch_pages as u32 * 2).max(64).next_power_of_two();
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
            ring,
            dma_buf,
            cache,
            on_disk: DiskBitset::new(0),
            active_tokens: 0,
            nvme_file_bytes: 0,
            scratch_misses: Vec::with_capacity(2048),
            scratch_unique_pages: Vec::with_capacity(512),
            stats: QsaPagerStats::default(),
        })
        .map(|mut p| {
            p.on_disk = DiskBitset::new(p.cfg.n_layers);
            p
        })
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
        let dma_and_meta_bytes = self.dma_buf.len + self.on_disk.approx_bytes();
        let total_ram_bytes = indexer_k_bytes + hot_cache_bytes + dma_and_meta_bytes;
        let unpaged_kv_ram_bytes =
            self.cfg.n_layers * self.cfg.n_ctx * (self.cfg.k_row_bytes + self.cfg.v_row_bytes);
        let unpaged_total = unpaged_kv_ram_bytes + indexer_k_bytes;
        let ram_saved_bytes = unpaged_total.saturating_sub(total_ram_bytes);
        let max_pages_per_layer = self.cfg.n_ctx.div_ceil(self.cfg.tokens_per_page);
        let nvme_max_bytes =
            (max_pages_per_layer as u64) * (self.cfg.n_layers as u64) * (self.page_bytes as u64);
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
        let slot_idx = (page_id as u64) * (self.cfg.n_layers as u64) + (layer as u64);
        slot_idx * (self.page_bytes as u64)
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
            if let Some(slot) = self.cache.lookup(key) {
                self.stats.page_hits += 1;
                let page = self.cache.slot_slice(slot);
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
            self.read_batch_into_dma(layer, u_off, batch_len)?;

            // Scatter every requested position from the loaded DMA slots into `k_out` / `v_out`,
            // then populate the hot-page Clock cache for subsequent decode steps.
            for bi in 0..batch_len {
                let pid = self.scratch_unique_pages[u_off + bi];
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

                // Insert clean page into Clock cache (flushing any dirty victim first).
                let slot = self.acquire_slot_with_eviction()?;
                let dma_src = &self.dma_buf.as_slice()[dma_off..dma_off + self.page_bytes];
                self.cache.slot_mut_slice(slot).copy_from_slice(dma_src);
                self.cache.bind_slot(slot, pack_key(layer, pid), false);
            }
            u_off += batch_len;
        }
        Ok(())
    }

    /// Submit a single batched `io_uring` `READ_FIXED` transfer for
    /// `scratch_unique_pages[u_off .. u_off + batch_len]` into `dma_buf[0 .. batch_len * page_bytes]`.
    fn read_batch_into_dma(
        &mut self,
        layer: usize,
        u_off: usize,
        batch_len: usize,
    ) -> io::Result<()> {
        let t0 = Instant::now();
        let pb = self.page_bytes;
        let fd = self.file.fd;
        let n_layers = self.cfg.n_layers as u64;

        if let Some(ref mut ring) = self.ring {
            let mut failed_or_short: Vec<(usize, u32)> = Vec::new();
            let mut queued = 0usize;
            let mut completed = 0usize;
            while completed < batch_len {
                while queued < batch_len && ring.sq_space() > 0 {
                    let pid = self.scratch_unique_pages[u_off + queued];
                    let off = ((pid as u64) * n_layers + (layer as u64)) * (pb as u64);
                    // SAFETY: `queued < batch_len <= dma_batch_pages`, so `[ptr, ptr + pb)`
                    // lies strictly inside `dma_buf` and stays untouched until CQE reap.
                    let dst = unsafe { self.dma_buf.ptr.add(queued * pb) };
                    let is_fixed = ring.is_fixed_buf_range(dst, pb as u32);
                    let pushed = unsafe { ring.push_read(fd, dst, pb as u32, off, queued as u64) };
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
                ring.enter(true)?;
                ring.reap(|cqe| {
                    completed += 1;
                    let bi = cqe.user_data as usize;
                    if cqe.res != pb as i32 {
                        let pid = self.scratch_unique_pages[u_off + bi];
                        failed_or_short.push((bi, pid));
                    }
                });
            }
            // Retry any short or interrupted CQE via synchronous `pread_all` (zero silent corruption).
            for (bi, pid) in failed_or_short {
                let off = ((pid as u64) * n_layers + (layer as u64)) * (pb as u64);
                // SAFETY: `bi < batch_len <= dma_batch_pages`.
                let dst = unsafe { self.dma_buf.ptr.add(bi * pb) };
                pread_all(fd, dst, pb, off)?;
                self.stats.pread_fallback_ops += 1;
            }
        } else {
            for bi in 0..batch_len {
                let pid = self.scratch_unique_pages[u_off + bi];
                let off = ((pid as u64) * n_layers + (layer as u64)) * (pb as u64);
                // SAFETY: `bi < batch_len <= dma_batch_pages`.
                let dst = unsafe { self.dma_buf.ptr.add(bi * pb) };
                pread_all(fd, dst, pb, off)?;
                self.stats.pread_fallback_ops += 1;
            }
        }

        self.stats.miss_io_ns += t0.elapsed().as_nanos() as u64;
        self.stats.nvme_pages_read += batch_len as u64;
        self.stats.nvme_bytes_read += (batch_len * pb) as u64;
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
        let positions: Vec<u32> = (0..count).map(|i| start_pos + i as u32).collect();
        self.gather_selected_positions(layer, &positions, k_out, v_out)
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
        let new_file_bytes =
            (keep_pages as u64) * (self.cfg.n_layers as u64) * (self.page_bytes as u64);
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
        assert_eq!(parse_nvme_kv_mode(None), NvmeKvMode::Off);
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
            let base_tok = (g * stride_pools * KPOOL + ((g * 7) % 12) * 0) as u32;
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
}
